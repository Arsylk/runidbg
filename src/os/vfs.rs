use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use crate::crash::BreadcrumbRing;
use crate::diag::EnvDiag;
use crate::memory::MemoryManager;
use crate::os::device::{DeviceProfile, ProcessIdentity};
use crate::os::net::NetManager;

/// 标准 Linux 负错误码
pub const ENOENT: i64 = -2;
pub const EBADF: i64 = -9;
pub const ENOMEM: i64 = -12;
pub const EEXIST: i64 = -17;
pub const ENOTDIR: i64 = -20;
pub const EINVAL: i64 = -22;
pub const ENOSYS: i64 = -38;

/// Linux AArch64 `open`/`openat` 常用标志位
pub const O_CREAT: u32 = 0o100;
pub const O_TRUNC: u32 = 0o1000;

/// 打开的文件描述符状态
#[derive(Debug, Clone)]
pub(crate) enum OpenFileKind {
    /// 内存缓冲（合成文件或只读宿主机文件快照）
    Buffer { data: Vec<u8>, cursor: usize },
    /// 直接关联到 `overlay_files` 的可读写虚拟文件
    Overlay { cursor: usize },
    /// `/dev/urandom` / `/dev/random` 伪随机设备流
    Urandom,
    /// 标准输出 / 标准错误
    StdStream { is_stderr: bool },
    /// 虚拟/宿主机目录（供 `getdents64` 与 `opendir`/`readdir` 使用）
    Directory {
        entries: Vec<(String, u8)>,
        cursor: usize,
    },
    /// `/dev/zero` and `/dev/full`.
    Zero,
    /// `/proc/<pid>/mem`: the cursor is a guest address.
    Mem { cursor: u64 },
    /// A system file whose bytes are not modelled: reading it fails.
    Opaque { size: u64, cursor: u64 },
}

/// VFS 打开文件描述符表与虚拟时钟状态的轻量快照（供 `EmuSnapshot` 同步回滚）
#[derive(Debug, Clone)]
pub(crate) struct VfsFdSnapshot {
    fds: BTreeMap<i32, OpenFile>,
    next_fd: i32,
    mono_clock_ns: u64,
    boot_clock_ns: u64,
    clock_step_ns: u64,
    realtime_offset_ns: i64,
    real_clock_advance_ns: u64,
    boot_clock_explicit: bool,
    use_real_clock: bool,
    process: super::process::ProcessState,
    process_start_ns: u64,
    dumpable: u32,
    io: [u64; 4],
}

#[derive(Debug, Clone)]
pub(crate) struct OpenFile {
    pub path: String,
    pub kind: OpenFileKind,
    /// The flags of `open`.
    pub flags: u32,
}

/// Identity of the process and attributes of its files, in the trailing block `"PROC"` of a tape.
#[derive(Debug, Clone, Default)]
pub(crate) struct VfsTapeExtra {
    pub process_name: Option<String>,
    pub native_lib_dir: Option<String>,
    pub apk_path: Option<String>,
    pub environment: Option<Vec<String>>,
    pub process_start_ns: Option<u64>,
    pub dumpable: u32,
    pub io: [u64; 4],
    pub whiteouts: Vec<String>,
    pub modes: Vec<(String, u32)>,
    pub mtimes: Vec<(String, u64)>,
}

/// `VirtualFs` 可序列化状态（供 `.rtape` 磁带持久化）
#[derive(Debug, Clone)]
pub(crate) struct VfsTapeState {
    pub package_name: String,
    pub pid: u32,
    pub ppid: u32,
    pub uid: u32,
    pub tid: u32,
    pub properties: Vec<(String, String)>,
    pub device: DeviceProfile,
    pub sysroot_mounts: Vec<(String, String)>,
    pub overlay_files: Vec<(String, Vec<u8>)>,
    pub overlay_dirs: Vec<String>,
    pub fds: Vec<(i32, OpenFile)>,
    pub next_fd: i32,
    pub rng_state: u64,
    /// libc `rand()`/`random()`/`srand()`/`srandom()` 独立用户态 PRNG 状态（与 OS 熵源 `rng_state` 严格隔离）
    pub libc_rand_state: u64,
    pub mono_clock_ns: u64,
    /// 可选虚拟开机时间戳（纳秒，由 `.rtape` 尾部块 `"BCLK"` 持久化；旧版磁带解码为 `None`）
    pub boot_clock_ns: Option<u64>,
    /// 可选每次虚拟时钟读取步进纳秒（由 `.rtape` 尾部块 `"NCLK"` 持久化；默认 `1_000_000`）
    pub clock_step_ns: Option<u64>,
    /// 可选 `CLOCK_REALTIME` 相对单调时钟的有符号纳秒偏移（由 `.rtape` 尾部块 `"NCLK"` 持久化；默认 `0`）
    pub realtime_offset_ns: Option<i64>,
    /// 是否由用户显式设置过 `boot_clock_ns`（由 `.rtape` 尾部块 `"XCLK"` 持久化；默认 `false`）
    pub boot_clock_explicit: bool,
    /// `use_real_clock == true` 期间通过 `sleep`/`advance_clock_nanos` 累积的快进偏移（由 `"XCLK"` 持久化）
    pub real_clock_advance_ns: u64,
    pub use_real_clock: bool,
    pub net: crate::os::net::NetTapeState,
    pub popen_outputs: Vec<(String, Vec<u8>)>,
    pub auxv_overrides: Vec<(u64, u64)>,
    pub extra: VfsTapeExtra,
    /// `struct sigaction` of the kernel, by signal number.
    pub sigactions: Vec<(i32, [u8; 32])>,
    pub sigmask: u64,
    /// Shared file mappings, by address.
    pub mmap_backings: Vec<(u64, super::syscall::MmapFileBacking)>,
}

/// Overlay 虚拟文件系统与进程/设备属性上下文
///
/// 设计要点：
/// 1. 自动动态合成 `/proc/self/maps`（实时读取 `MemoryManager`）、`/proc/self/status`（默认 `TracerPid: 0`）、`/proc/self/cmdline`。
/// 2. 支持只读挂载宿主机 Sysroot 目录（如 Android `/system/lib64`），任何写操作仅落入内存 Overlay，不污染宿主机。
/// 3. 支持可读写内存 Overlay 文件与虚拟目录（供 MMKV / SQLite 等 NDK SDK 执行 `open(O_CREAT)`/`ftruncate`/`mmap`/`msync`）。
/// 4. 内置确定性 XorShift64 PRNG，便于加密算法与反调试逻辑的确定性复现。
pub struct VirtualFs {
    pub package_name: String,
    pub pid: u32,
    pub ppid: u32,
    pub uid: u32,
    pub tid: u32,
    /// Android 系统属性表（供 `__system_property_get` 与反调试查询）
    pub properties: HashMap<String, String>,
    /// 当前设备参数画像（与系统属性、`/proc/*`、`uname` 保持同步）
    device: DeviceProfile,
    /// Name of the process when it differs from the package name (`android:process`).
    process_name: Option<String>,
    /// `ApplicationInfo.nativeLibraryDir` and `sourceDir` of the app, when the host set them.
    native_lib_dir: Option<String>,
    apk_path: Option<String>,
    environment: Option<Vec<String>>,
    /// When the process started, on the scale of `mono_clock_ns`.
    process_start_ns: u64,
    /// 只读宿主机目录挂载点：(虚拟前缀, 宿主机路径)
    pub(crate) sysroot_mounts: Vec<(String, PathBuf)>,
    /// 可读写统一根挂载目录（如与 dexrs-vm 共享的 0700 tmpfs rootfs）
    rw_root: Option<PathBuf>,
    /// 负项白名单（whiteouts）：命中时隐藏内置/sysroot 路径直到被重新创建
    pub(crate) whiteouts: HashSet<String>,
    /// 内存 Overlay 文件表：虚拟绝对路径 -> 字节内容
    pub(crate) overlay_files: HashMap<String, Vec<u8>>,
    /// 虚拟目录集合
    pub(crate) overlay_dirs: HashSet<String>,
    /// Permission bits set by `open`, `mkdir` or `chmod`, and modification times, by path.
    pub(crate) modes: HashMap<String, u32>,
    pub(crate) mtimes: HashMap<String, u64>,
    /// `PR_GET_DUMPABLE`. Zygote's `setresuid` clears it; `/proc/<pid>` belongs to root until the app
    /// sets it to 1.
    pub dumpable: u32,
    /// `rchar`, `wchar`, `syscr` and `syscw` of `/proc/<pid>/io`.
    io: [u64; 4],
    /// 进程 FD 表
    pub(crate) fds: BTreeMap<i32, OpenFile>,
    next_fd: i32,
    /// OS 熵源确定性伪随机数状态（专供 `/dev/urandom`、`getrandom`、`arc4random*`，不受 `srand`/`rand` 干扰）
    rng_state: u64,
    /// libc 用户态 PRNG 状态（专供 `rand`/`random`/`srand`/`srandom`，POSIX 默认初值 1）
    libc_rand_state: u64,
    /// 虚拟单调时钟（纳秒），默认每次调用递增 `clock_step_ns`（默认 1ms），支持设置任意 ns 步进或冻结（0ns）
    pub mono_clock_ns: u64,
    /// 虚拟开机时间戳（纳秒），用于 `SYS_sysinfo` 与 `SystemClock.elapsedRealtimeNanos()` 计算相对运行时间
    pub boot_clock_ns: u64,
    /// 确定性虚拟时钟每次读取递增的纳秒数（默认 `1_000_000` = 1ms；设为 `0` 可精确冻结时间到纳秒）
    pub clock_step_ns: u64,
    /// `CLOCK_REALTIME` 相对 `mono_clock_ns` 的有符号纳秒偏移（默认 `0`，两者同步）
    pub realtime_offset_ns: i64,
    /// `use_real_clock == true` 模式下由 `nanosleep`/`sleep`/`advance_clock_nanos` 累积的虚拟快进纳秒偏移
    real_clock_advance_ns: u64,
    /// 用户是否通过 `set_boot_clock_nanos` 显式设置了 `boot_clock_ns`（防止后续 `set_clock_*`/`set_use_real_clock` 静默覆盖）
    boot_clock_explicit: bool,
    /// 为 true 时直接读取宿主机真实时间（适用于需要当前 Unix 时间戳的实签场景）
    pub use_real_clock: bool,
    /// 缺环境自动诊断器（关闭时零开销）
    diag: EnvDiag,
    /// 最近外部事件环形缓冲（供崩溃现场报告使用）
    breadcrumbs: BreadcrumbRing,
    /// 宿主机 Socket 透传 + Epoll/EventFD/Pipe + 虚拟网卡子系统
    pub net: NetManager,
    /// 可选 `popen(cmd, mode)` 自定义命令输出覆写表（未配置命令默认返回空输出流）
    popen_outputs: HashMap<String, Vec<u8>>,
    /// 可选 `getauxval(type)` 覆写表（如 `AT_HWCAP=16`, `AT_HWCAP2=26`）
    auxv_overrides: HashMap<u64, u64>,
    /// 可选二期时间旅行确定性事件总线（关闭时为 `None`，零开销）
    pub(crate) tt_bus: Option<std::sync::Arc<crate::timetravel::EventLogBus>>,
    /// 二期时间旅行离线回放专用只读宿主机文件映射（与 `overlay_files` 隔离，保持只读语义）
    pub(crate) replay_host_files: HashMap<String, Vec<u8>>,
    /// Thread names, limits, affinity and signal state.
    pub process: super::process::ProcessState,
    /// Deterministic M:1 cooperative thread scheduler state (active under `ThreadMode::Cooperative`).
    pub coop: super::coop::CoopKernel,
}

impl Default for VirtualFs {
    fn default() -> Self {
        Self::new("com.example.app")
    }
}

impl VirtualFs {
    pub fn new(package_name: impl Into<String>) -> Self {
        let pkg = package_name.into();
        let device = DeviceProfile::default();
        let properties = device.to_properties();

        let mut overlay_dirs = HashSet::new();
        overlay_dirs.insert(format!("/data/user/0/{pkg}"));
        overlay_dirs.insert(format!("/data/user/0/{pkg}/files"));
        overlay_dirs.insert(format!("/data/user/0/{pkg}/cache"));
        overlay_dirs.insert(format!("/data/user/0/{pkg}/code_cache"));
        overlay_dirs.insert(format!("/data/user_de/0/{pkg}"));

        let mut fds = BTreeMap::new();
        fds.insert(
            0,
            OpenFile {
                path: "/dev/null".into(),
                kind: OpenFileKind::Buffer {
                    data: Vec::new(),
                    cursor: 0,
                },
                flags: 2,
            },
        );
        fds.insert(
            1,
            OpenFile {
                path: "/dev/stdout".into(),
                kind: OpenFileKind::StdStream { is_stderr: false },
                flags: 2,
            },
        );
        fds.insert(
            2,
            OpenFile {
                path: "/dev/stderr".into(),
                kind: OpenFileKind::StdStream { is_stderr: true },
                flags: 2,
            },
        );

        Self {
            package_name: pkg,
            pid: 10420,
            ppid: 1000,
            uid: 10123,
            tid: 10420,
            properties,
            device,
            process_name: None,
            native_lib_dir: None,
            apk_path: None,
            environment: None,
            process_start_ns: 1_700_000_000_000_000_000,
            sysroot_mounts: Vec::new(),
            rw_root: None,
            whiteouts: HashSet::new(),
            overlay_files: HashMap::new(),
            overlay_dirs,
            modes: HashMap::new(),
            mtimes: HashMap::new(),
            dumpable: 0,
            io: [0; 4],
            fds,
            next_fd: 3,
            rng_state: 0x2026_1119_CAFE_BABE,
            libc_rand_state: 1,
            mono_clock_ns: 1_700_000_000_000_000_000,
            boot_clock_ns: 1_700_000_000_000_000_000 - 3600 * 1_000_000_000,
            clock_step_ns: 1_000_000,
            realtime_offset_ns: 0,
            real_clock_advance_ns: 0,
            boot_clock_explicit: false,
            use_real_clock: false,
            diag: EnvDiag::new(),
            breadcrumbs: BreadcrumbRing::new(),
            net: NetManager::new(),
            popen_outputs: HashMap::new(),
            auxv_overrides: HashMap::new(),
            tt_bus: None,
            replay_host_files: HashMap::new(),
            process: Default::default(),
            coop: Default::default(),
        }
    }

    /// 注册 `popen(cmd, ...)` 的自定义命令输出（用于按需模拟 shell 命令返回）
    pub fn set_popen_output(&mut self, cmd: impl Into<String>, output: impl Into<Vec<u8>>) {
        self.popen_outputs.insert(cmd.into(), output.into());
    }

    /// 查询 `popen(cmd, ...)` 覆写输出（优先精确匹配，其次按首尾去空白匹配）
    pub fn get_popen_output(&self, cmd: &str) -> Option<&[u8]> {
        self.popen_outputs
            .get(cmd)
            .or_else(|| self.popen_outputs.get(cmd.trim()))
            .map(Vec::as_slice)
    }

    /// 按 `AT_*` 类型覆写 `getauxval(type)` 返回值（如 `16 = AT_HWCAP`, `26 = AT_HWCAP2`）
    pub fn set_auxv(&mut self, at_type: u64, value: u64) {
        self.auxv_overrides.insert(at_type, value);
    }

    /// The auxiliary vector of the process, as `getauxval`, the initial stack and
    /// `/proc/self/auxv` show it: `(type, value)` without the closing `AT_NULL`.
    pub fn auxv(&self) -> Vec<(u64, u64)> {
        let cpu = self.cpu_spec();
        let mut out = crate::loader::process_image::auxv(cpu.hwcap, cpu.hwcap2, &self.initial_stack());
        for (&kind, &value) in &self.auxv_overrides {
            match out.iter_mut().find(|(k, _)| *k == kind) {
                Some(entry) => entry.1 = value,
                None => out.push((kind, value)),
            }
        }
        out
    }

    /// 查询用户覆写的 `getauxval(type)` 值
    pub fn get_auxv(&self, at_type: u64) -> Option<u64> {
        self.auxv_overrides.get(&at_type).copied()
    }

    /// 分配一个内存缓冲只读/读写虚拟 FD（供 `popen` 等 HLE 管道流使用）
    pub fn open_memory_buffer(&mut self, virtual_path: impl Into<String>, data: Vec<u8>) -> i32 {
        self.alloc_fd(
            virtual_path.into(),
            OpenFileKind::Buffer { data, cursor: 0 },
        ) as i32
    }

    pub(crate) fn set_tt_bus(&mut self, bus: Option<std::sync::Arc<crate::timetravel::EventLogBus>>) {
        self.tt_bus = bus;
    }

    pub(crate) fn set_replay_host_files(&mut self, files: HashMap<String, Vec<u8>>) {
        self.replay_host_files = files;
    }

    #[inline]
    pub(crate) fn is_tt_replaying(&self) -> bool {
        self.tt_bus.as_ref().is_some_and(|b| b.is_replaying())
    }

    /// 分配一个未占用的 Guest FD 号（供 Socket / Epoll / EventFD / Pipe 与文件共享 FD 空间）
    pub fn alloc_raw_fd(&mut self) -> i32 {
        let fd = self.next_fd;
        self.next_fd += 1;
        fd
    }

    pub fn set_diag(&mut self, diag: EnvDiag) {
        self.diag = diag;
    }

    pub fn diag(&self) -> &EnvDiag {
        &self.diag
    }

    /// 捕获当前打开 FD 表与虚拟时钟状态快照（供 `EmuSnapshot` 恢复时同步复位 FD 与时钟）
    pub(crate) fn capture_fd_snapshot(&self) -> VfsFdSnapshot {
        VfsFdSnapshot {
            fds: self.fds.clone(),
            next_fd: self.next_fd,
            mono_clock_ns: self.mono_clock_ns,
            boot_clock_ns: self.boot_clock_ns,
            clock_step_ns: self.clock_step_ns,
            realtime_offset_ns: self.realtime_offset_ns,
            real_clock_advance_ns: self.real_clock_advance_ns,
            boot_clock_explicit: self.boot_clock_explicit,
            use_real_clock: self.use_real_clock,
            process: self.process.clone(),
            process_start_ns: self.process_start_ns,
            dumpable: self.dumpable,
            io: self.io,
        }
    }

    /// 恢复打开 FD 表与虚拟时钟状态快照
    pub(crate) fn restore_fd_snapshot(&mut self, snap: &VfsFdSnapshot) {
        self.fds = snap.fds.clone();
        self.next_fd = snap.next_fd;
        self.mono_clock_ns = snap.mono_clock_ns;
        self.boot_clock_ns = snap.boot_clock_ns;
        self.clock_step_ns = snap.clock_step_ns;
        self.realtime_offset_ns = snap.realtime_offset_ns;
        self.real_clock_advance_ns = snap.real_clock_advance_ns;
        self.boot_clock_explicit = snap.boot_clock_explicit;
        self.use_real_clock = snap.use_real_clock;
        self.process = snap.process.clone();
        self.process_start_ns = snap.process_start_ns;
        self.dumpable = snap.dumpable;
        self.io = snap.io;
    }

    /// Back to the parent's descriptors after a forked child ran. Its time has passed.
    pub(crate) fn restore_after_child(&mut self, snap: &VfsFdSnapshot) {
        let clocks = (self.mono_clock_ns, self.boot_clock_ns, self.real_clock_advance_ns);
        self.restore_fd_snapshot(snap);
        (self.mono_clock_ns, self.boot_clock_ns, self.real_clock_advance_ns) = clocks;
        self.net.end_child();
    }

    pub(crate) fn export_tape_state(&self) -> VfsTapeState {
        VfsTapeState {
            package_name: self.package_name.clone(),
            pid: self.pid,
            ppid: self.ppid,
            uid: self.uid,
            tid: self.tid,
            properties: self
                .properties
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
            device: self.device.clone(),
            sysroot_mounts: self
                .sysroot_mounts
                .iter()
                .map(|(prefix, path)| (prefix.clone(), path.to_string_lossy().into_owned()))
                .collect(),
            overlay_files: self
                .overlay_files
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
            overlay_dirs: self.overlay_dirs.iter().cloned().collect(),
            fds: self.fds.iter().map(|(&fd, f)| (fd, f.clone())).collect(),
            next_fd: self.next_fd,
            rng_state: self.rng_state,
            libc_rand_state: self.libc_rand_state,
            mono_clock_ns: self.mono_clock_ns,
            boot_clock_ns: Some(self.boot_clock_ns),
            clock_step_ns: Some(self.clock_step_ns),
            realtime_offset_ns: Some(self.realtime_offset_ns),
            boot_clock_explicit: self.boot_clock_explicit,
            real_clock_advance_ns: self.real_clock_advance_ns,
            use_real_clock: self.use_real_clock,
            net: self.net.export_tape_state(),
            popen_outputs: self
                .popen_outputs
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
            auxv_overrides: self.auxv_overrides.iter().map(|(&k, &v)| (k, v)).collect(),
            extra: VfsTapeExtra {
                process_name: self.process_name.clone(),
                native_lib_dir: self.native_lib_dir.clone(),
                apk_path: self.apk_path.clone(),
                environment: self.environment.clone(),
                process_start_ns: Some(self.process_start_ns),
                dumpable: self.dumpable,
                io: self.io,
                whiteouts: self.whiteouts.iter().cloned().collect(),
                modes: self.modes.iter().map(|(k, v)| (k.clone(), *v)).collect(),
                mtimes: self.mtimes.iter().map(|(k, v)| (k.clone(), *v)).collect(),
            },
            sigactions: self.process.sigactions.iter().map(|(&k, v)| (k, v.to_bytes())).collect(),
            sigmask: self.process.sigmask,
            mmap_backings: self.process.mmap_backings.iter().map(|(&a, b)| (a, b.clone())).collect(),
        }
    }

    pub(crate) fn restore_tape_state(&mut self, state: VfsTapeState) {
        self.package_name = state.package_name;
        self.pid = state.pid;
        self.ppid = state.ppid;
        self.uid = state.uid;
        self.tid = state.tid;
        self.properties = state.properties.into_iter().collect();
        self.device = state.device;
        // 离线时间旅行回放模式不接触宿主机 sysroot_mounts（统一走 replay_host_files）；
        // 普通磁带恢复则清零旧挂载后按磁带记录重建存在目录，防止重复 seek 累积重复项。
        if self.is_tt_replaying() {
            self.sysroot_mounts.clear();
        } else {
            self.sysroot_mounts.clear();
            for (prefix, host_str) in state.sysroot_mounts {
                let pb = PathBuf::from(host_str);
                if pb.exists()
                    && !self
                        .sysroot_mounts
                        .iter()
                        .any(|(p, h)| p == &prefix && h == &pb)
                {
                    self.sysroot_mounts.push((prefix, pb));
                }
            }
        }
        let own_key = |path: String| if Self::is_nameless(&path) { path } else { self.normalize_path(&path) };
        self.overlay_files = state.overlay_files.into_iter().map(|(k, v)| (own_key(k), v)).collect();
        let own_key = |path: String| self.normalize_path(&path);
        self.overlay_dirs = state.overlay_dirs.into_iter().map(own_key).collect();
        self.whiteouts = state.extra.whiteouts.into_iter().collect();
        self.modes = state.extra.modes.into_iter().collect();
        self.mtimes = state.extra.mtimes.into_iter().collect();
        self.process_name = state.extra.process_name;
        self.native_lib_dir = state.extra.native_lib_dir;
        self.apk_path = state.extra.apk_path;
        self.environment = state.extra.environment;
        self.dumpable = state.extra.dumpable;
        self.io = state.extra.io;
        self.fds = state.fds.into_iter().collect();
        self.next_fd = state.next_fd.max(3);
        self.rng_state = state.rng_state;
        self.libc_rand_state = if state.libc_rand_state == 0 {
            1
        } else {
            state.libc_rand_state
        };
        self.mono_clock_ns = state.mono_clock_ns;
        self.clock_step_ns = state.clock_step_ns.unwrap_or(1_000_000);
        self.realtime_offset_ns = state.realtime_offset_ns.unwrap_or(0);
        self.real_clock_advance_ns = if self.is_tt_replaying() {
            0
        } else {
            state.real_clock_advance_ns
        };
        self.boot_clock_explicit = state.boot_clock_explicit;
        self.use_real_clock = state.use_real_clock;
        if state.use_real_clock && !self.is_tt_replaying() && !state.boot_clock_explicit {
            let boot_anchor_ns = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
                .unwrap_or(state.mono_clock_ns);
            self.boot_clock_ns = boot_anchor_ns.saturating_sub(3600 * 1_000_000_000);
            self.boot_clock_explicit = false;
        } else {
            self.boot_clock_ns = state
                .boot_clock_ns
                .unwrap_or_else(|| state.mono_clock_ns.saturating_sub(3600 * 1_000_000_000));
        }
        self.process_start_ns = state.extra.process_start_ns.unwrap_or(self.mono_clock_ns);
        self.net.restore_tape_state(state.net);
        self.popen_outputs = state.popen_outputs.into_iter().collect();
        self.auxv_overrides = state.auxv_overrides.into_iter().collect();
        self.process = super::process::ProcessState::from_tape(
            &state.sigactions,
            state.sigmask,
            state.mmap_backings,
        );
        self.coop = Default::default();
    }

    pub fn breadcrumbs(&self) -> &BreadcrumbRing {
        &self.breadcrumbs
    }

    /// 获取当前设备参数画像
    pub fn device_profile(&self) -> &DeviceProfile {
        &self.device
    }

    /// 应用新的设备参数画像，并同步更新系统属性表
    pub fn apply_device_profile(&mut self, profile: DeviceProfile) {
        let new = profile.to_properties();
        // Properties only the previous device has; those the user set stay.
        for (k, v) in self.device.to_properties() {
            if !new.contains_key(&k) && self.properties.get(&k) == Some(&v) {
                self.properties.remove(&k);
            }
        }
        self.properties.extend(new);
        self.device = profile;
    }

    /// Takes over the ids, paths and clocks of the emulated process.
    pub fn apply_process_identity(&mut self, id: &ProcessIdentity) {
        if let Some(pid) = id.pid {
            if self.tid == self.pid {
                self.tid = pid;
            }
            self.pid = pid;
        }
        self.ppid = id.ppid.unwrap_or(self.ppid);
        self.uid = id.uid.unwrap_or(self.uid);
        for (value, slot) in [
            (&id.process_name, &mut self.process_name),
            (&id.native_lib_dir, &mut self.native_lib_dir),
            (&id.apk_path, &mut self.apk_path),
        ] {
            if value.is_some() {
                *slot = value.clone();
            }
        }
        if id.environment.is_some() {
            self.environment = id.environment.clone();
        }
        // The installer made these directories.
        for path in [self.native_lib_dir.clone().map(|d| d + "/"), self.apk_path.clone()] {
            if let Some(path) = path {
                self.ensure_parent_dirs(&path);
            }
        }
        if let Some(ms) = id.time_ms {
            let wall = i128::from(ms) * 1_000_000 - i128::from(self.realtime_offset_ns);
            let up = self.uptime_nanos();
            self.set_clock_nanos(wall.clamp(0, i128::from(u64::MAX)) as u64);
            self.boot_clock_ns = self.mono_clock_ns.saturating_sub(up);
        }
        if let Some(ms) = id.uptime_ms {
            let now = self.clock_nanos();
            self.set_boot_clock_nanos(now.saturating_sub(ms.saturating_mul(1_000_000)));
        }
        if id.time_ms.is_some() || id.uptime_ms.is_some() {
            self.process_start_ns = self.clock_nanos();
        }
    }

    /// Name of the process: `argv[0]`, the package name unless `android:process` says otherwise.
    pub fn process_name(&self) -> &str {
        self.process_name.as_deref().unwrap_or(&self.package_name)
    }

    /// Directory of the app's native libraries, when the host set it.
    pub fn native_lib_dir(&self) -> Option<&str> {
        self.native_lib_dir.as_deref()
    }

    /// Path of the app's `base.apk`, when the host set it.
    pub fn apk_path(&self) -> Option<&str> {
        self.apk_path.as_deref()
    }

    /// The environment of the process, `NAME=value`.
    pub fn environment(&self) -> Vec<String> {
        match &self.environment {
            Some(env) => env.clone(),
            None => crate::loader::process_image::initial_env().iter().map(|s| s.to_string()).collect(),
        }
    }

    /// The part of the environment that was there when the process started. `TMPDIR` is not:
    /// `ActivityThread` sets it later.
    pub fn initial_environment(&self) -> Vec<String> {
        let mut env = self.environment();
        env.retain(|e| !e.starts_with("TMPDIR="));
        crate::loader::process_image::fitting_environment(env)
    }

    /// Where the kernel put arguments, environment and auxiliary vector.
    pub fn initial_stack(&self) -> crate::loader::process_image::InitialStack {
        crate::loader::process_image::initial_stack(&self.initial_environment())
    }

    /// Time since boot at which the process started, in nanoseconds.
    pub fn process_start_uptime_nanos(&self) -> u64 {
        self.process_start_ns.saturating_sub(self.boot_clock_ns)
    }

    /// Re-anchors the start of the process after the clocks were set.
    fn clamp_process_start(&mut self) {
        let now = self.clock_nanos();
        if self.boot_clock_explicit && (self.boot_clock_ns..=now).contains(&self.process_start_ns) {
            return;
        }
        self.process_start_ns = now;
    }

    fn host_now_ns(&self) -> u64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
            .unwrap_or(self.mono_clock_ns)
            .saturating_add(self.real_clock_advance_ns)
            .max(self.mono_clock_ns)
    }

    /// 切换是否使用宿主机真实时间戳（默认关闭，使用确定性虚拟时钟）
    pub fn set_use_real_clock(&mut self, enabled: bool) {
        if self.is_tt_replaying() {
            self.use_real_clock = enabled;
            return;
        }
        if self.use_real_clock == enabled {
            return;
        }
        if !enabled {
            // true -> false 切回确定性时钟时先快照当前真实时间（含累积 advance），保留已有 boot_clock_ns 避免 uptime 倒退
            self.mono_clock_ns = self.host_now_ns();
            self.real_clock_advance_ns = 0;
            self.use_real_clock = false;
            if self.boot_clock_ns > self.mono_clock_ns {
                self.boot_clock_ns = self.mono_clock_ns.saturating_sub(3600 * 1_000_000_000);
            }
        } else {
            // false -> true 切入宿主机真实纳秒时钟
            self.use_real_clock = true;
            self.real_clock_advance_ns = 0;
            let now_ns = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
                .unwrap_or(self.mono_clock_ns);
            self.mono_clock_ns = now_ns;
            if !self.boot_clock_explicit || self.boot_clock_ns > self.mono_clock_ns {
                self.boot_clock_ns = now_ns.saturating_sub(3600 * 1_000_000_000);
            }
            self.clamp_process_start();
        }
    }

    /// 手动设置虚拟时钟基准（Unix 秒），同时切回确定性虚拟时钟模式
    pub fn set_clock_secs(&mut self, unix_secs: u64) {
        self.set_clock_nanos(unix_secs.saturating_mul(1_000_000_000));
    }

    /// 手动设置虚拟时钟基准（Unix 毫秒），同时切回确定性虚拟时钟模式
    pub fn set_clock_millis(&mut self, unix_ms: u64) {
        self.set_clock_nanos(unix_ms.saturating_mul(1_000_000));
    }

    /// 手动设置虚拟时钟基准（Unix 纳秒），支持精确纳秒对齐并切回确定性虚拟时钟模式
    pub fn set_clock_nanos(&mut self, unix_ns: u64) {
        self.use_real_clock = false;
        self.real_clock_advance_ns = 0;
        self.mono_clock_ns = unix_ns;
        if !self.boot_clock_explicit || self.boot_clock_ns > self.mono_clock_ns {
            self.boot_clock_ns = self.mono_clock_ns.saturating_sub(3600 * 1_000_000_000);
        }
        self.clamp_process_start();
    }

    /// 按 `(secs, nanos)` 精确设置虚拟时钟基准（`nanos >= 1e9` 自动向秒进位，不丢弃进位秒）
    pub fn set_clock_timespec(&mut self, secs: u64, nanos: u32) {
        let total = secs
            .saturating_mul(1_000_000_000)
            .saturating_add(u64::from(nanos));
        self.set_clock_nanos(total);
    }

    /// 设置确定性虚拟时钟每次读取的纳秒步进（默认 `1_000_000` = 1ms；设为 `0` 冻结为精确设定值，`1` 为每读递增 1ns）
    pub fn set_clock_step_nanos(&mut self, step_ns: u64) {
        self.clock_step_ns = step_ns;
    }

    /// 查询当前确定性虚拟时钟步进（纳秒）
    pub fn clock_step_nanos(&self) -> u64 {
        self.clock_step_ns
    }

    /// 单独设置虚拟开机时间戳（纳秒），用于精确控制 `sysinfo().uptime`、`CLOCK_BOOTTIME` 与 `SystemClock.elapsedRealtimeNanos()`
    pub fn set_boot_clock_nanos(&mut self, boot_ns: u64) {
        self.boot_clock_ns = boot_ns;
        self.boot_clock_explicit = true;
        self.clamp_process_start();
    }

    /// 设置 `CLOCK_REALTIME` 相对单调时钟的有符号纳秒偏移（默认 0）
    pub fn set_realtime_offset_nanos(&mut self, offset_ns: i64) {
        self.realtime_offset_ns = offset_ns;
    }

    /// 将虚拟时钟向前推进精确 `delta_ns` 纳秒（真实时钟模式下同步累计到 `real_clock_advance_ns`，保证不丢推进且绝不倒退）
    pub fn advance_clock_nanos(&mut self, delta_ns: u64) -> u64 {
        if self.use_real_clock && !self.is_tt_replaying() {
            self.real_clock_advance_ns = self.real_clock_advance_ns.saturating_add(delta_ns);
            let now = self.host_now_ns();
            self.mono_clock_ns = now;
            now
        } else {
            self.mono_clock_ns = self.mono_clock_ns.saturating_add(delta_ns);
            self.mono_clock_ns
        }
    }

    #[inline]
    fn apply_realtime_offset(&self, base_ns: u64) -> u64 {
        let shifted = (base_ns as i128).saturating_add(i128::from(self.realtime_offset_ns));
        shifted.clamp(0, i128::from(u64::MAX)) as u64
    }

    /// 非破坏性查看当前单调仿真时钟（纳秒，不触发自增也不写入 TT 事件流）
    pub fn clock_nanos(&self) -> u64 {
        if self.use_real_clock && !self.is_tt_replaying() {
            self.host_now_ns()
        } else {
            self.mono_clock_ns
        }
    }

    /// 非破坏性查看当前 `CLOCK_REALTIME`（纳秒，含 `realtime_offset_ns`）
    pub fn realtime_clock_nanos(&self) -> u64 {
        self.apply_realtime_offset(self.clock_nanos())
    }

    /// 原子快照当前 `(mono_ns, realtime_ns, uptime_ns)`（仅读取一次宿主机时钟，避免两次 `SystemTime::now()` 竞态）
    pub fn clock_snapshot(&self) -> (u64, u64, u64) {
        let mono_ns = self.clock_nanos();
        let realtime_ns = self.apply_realtime_offset(mono_ns);
        let uptime_ns = mono_ns.saturating_sub(self.boot_clock_ns).max(1);
        (mono_ns, realtime_ns, uptime_ns)
    }

    /// 供内置 JNI 时钟方法使用的录制/步进感知快照 `(mono_ns, realtime_ns, uptime_ns)`（走 `current_clock_ns()` 与 `tt_bus` 严格锁步）
    pub fn sample_clock_snapshot_for_jni(&mut self) -> (u64, u64, u64) {
        let mono_ns = self.current_clock_ns();
        let realtime_ns = self.apply_realtime_offset(mono_ns);
        let uptime_ns = mono_ns.saturating_sub(self.boot_clock_ns).max(1);
        // `System.nanoTime()` is CLOCK_MONOTONIC.
        (uptime_ns, realtime_ns, uptime_ns)
    }

    /// 返回相对虚拟开机时刻的运行纳秒数（只读查询）
    pub fn uptime_nanos(&self) -> u64 {
        self.clock_nanos().saturating_sub(self.boot_clock_ns).max(1)
    }

    /// 返回相对虚拟开机时刻的运行秒数（只读查询）
    pub fn uptime_secs(&self) -> i64 {
        (self.uptime_nanos() / 1_000_000_000).max(1) as i64
    }

    /// 返回相对虚拟开机时刻的运行秒数，并在 `use_real_clock` 开启时经由 `current_clock_ns()` 走 `tt_bus` 记录/回放以保证时间旅行确定性
    pub fn uptime_secs_recorded(&mut self) -> i64 {
        let cur_ns = if self.use_real_clock {
            self.current_clock_ns()
        } else {
            self.mono_clock_ns
        };
        (cur_ns.saturating_sub(self.boot_clock_ns) / 1_000_000_000).max(1) as i64
    }

    /// 获取当前仿真时钟（纳秒）：时间旅行回放时严格按 `use_real_clock` 返回录制时间戳且绝不回退宿主机实时时钟；否则按 `use_real_clock` 读取实时（含累积快进偏移并保证单调）或按 `clock_step_ns` 确定性递增
    pub fn current_clock_ns(&mut self) -> u64 {
        if self.use_real_clock {
            if let Some(bus) = &self.tt_bus {
                if bus.is_replaying() {
                    if let Some(replayed) = bus.replay_clock_read() {
                        self.mono_clock_ns = replayed;
                        return replayed;
                    }
                    // 确定性回放模式下若事件流缺失，绝不读取宿主机 SystemTime::now()
                    self.mono_clock_ns = self.mono_clock_ns.saturating_add(self.clock_step_ns);
                    return self.mono_clock_ns;
                }
            }
            let now = self.host_now_ns();
            self.mono_clock_ns = now;
            if let Some(bus) = &self.tt_bus {
                bus.record_clock_read(now);
            }
            now
        } else {
            self.mono_clock_ns = self.mono_clock_ns.saturating_add(self.clock_step_ns);
            self.mono_clock_ns
        }
    }

    /// Reads a Linux `clockid_t` in nanoseconds:
    /// - `0` REALTIME, `5` REALTIME_COARSE, `8` REALTIME_ALARM, `11` TAI: Unix time;
    /// - `1` MONOTONIC, `4` MONOTONIC_RAW, `6` MONOTONIC_COARSE, `7` BOOTTIME, `9` BOOTTIME_ALARM:
    ///   time since boot (the device never slept);
    /// - `2` PROCESS_CPUTIME_ID, `3` THREAD_CPUTIME_ID: time since the process started.
    pub fn current_clock_ns_for_id(&mut self, clk_id: i32) -> Result<u64, i64> {
        if !matches!(clk_id, 0..=9 | 11) {
            return Err(EINVAL);
        }
        let now = self.current_clock_ns();
        Ok(match clk_id {
            0 | 5 | 8 | 11 => self.apply_realtime_offset(now),
            2 | 3 => now.saturating_sub(self.process_start_ns),
            _ => now.saturating_sub(self.boot_clock_ns),
        })
    }

    /// CPU time the process has used, in nanoseconds: it runs all the time since its start.
    pub fn process_cpu_nanos(&self) -> u64 {
        self.clock_nanos().saturating_sub(self.process_start_ns)
    }

    /// 校验 `clock_nanosleep` 的 `clk_id` 合法性（与 Linux `clockid_to_kclock` 顺序一致，先于读取 `req`）
    pub fn validate_clock_nanosleep_id(&self, clk_id: i32) -> Result<(), i64> {
        const EOPNOTSUPP: i64 = -95;
        match clk_id {
            0 | 1 | 2 | 7 | 8 | 9 | 11 => Ok(()),
            4..=6 => Err(EOPNOTSUPP),
            _ => Err(EINVAL),
        }
    }

    /// 统一实现 Linux `clock_nanosleep(clk_id, flags, req)` 语义：
    /// - 仅支持 `CLOCK_REALTIME (0)`、`CLOCK_MONOTONIC (1)`、`CLOCK_PROCESS_CPUTIME_ID (2)`、`CLOCK_BOOTTIME (7)`、`CLOCK_REALTIME_ALARM (8)`、`CLOCK_BOOTTIME_ALARM (9)`、`CLOCK_TAI (11)`；
    /// - `CLOCK_MONOTONIC_RAW (4)` / `CLOCK_REALTIME_COARSE (5)` / `CLOCK_MONOTONIC_COARSE (6)` 返回 `-EOPNOTSUPP (-95)`；
    /// - `CLOCK_THREAD_CPUTIME_ID (3)` 及未知 `clk_id` 返回 `-EINVAL (-22)`；
    /// - `abs_time == true` (`TIMER_ABSTIME`) 在对应 `clk_id` 的无截断 `i128` 域内计算差值并快进虚拟时钟。
    pub fn clock_nanosleep(&mut self, clk_id: i32, abs_time: bool, req_ns: u64) -> Result<(), i64> {
        self.validate_clock_nanosleep_id(clk_id)?;
        if abs_time {
            let base = i128::from(self.clock_nanos());
            let cur_i128: i128 = match clk_id {
                0 | 8 | 11 => base + i128::from(self.realtime_offset_ns),
                2 => base - i128::from(self.process_start_ns),
                1 | 7 | 9 => base - i128::from(self.boot_clock_ns),
                _ => return Err(EINVAL),
            };
            let diff = i128::from(req_ns) - cur_i128;
            if diff > 0 {
                let delta = diff.min(i128::from(u64::MAX)) as u64;
                self.advance_clock_nanos(delta);
            }
        } else {
            self.advance_clock_nanos(req_ns);
        }
        Ok(())
    }

    /// 返回指定 Linux `clockid_t` 的时钟分辨率（纳秒）：高精度时钟为 `1ns`，`_COARSE` 时钟为 `1_000_000ns` (1ms)
    pub fn clock_resolution_ns(&self, clk_id: i32) -> Result<u64, i64> {
        match clk_id {
            0 | 1 | 2 | 3 | 4 | 7 | 8 | 9 | 11 => Ok(1),
            5 | 6 => Ok(1_000_000),
            _ => Err(EINVAL),
        }
    }

    /// 挂载宿主机只读目录到虚拟路径（例如 `/system` -> `./sysroot/system`）
    pub fn mount_readonly(&mut self, guest_prefix: impl Into<String>, host_dir: impl AsRef<Path>) {
        let cleaned = Self::clean_path(&guest_prefix.into());
        self.sysroot_mounts
            .push((cleaned, host_dir.as_ref().to_path_buf()));
    }

    /// 挂载共享可读写根目录（如 `dexrs-vm` 共享的 `0700` `tmpfs` rootfs），使常规文件读写与目录操作实时共享。
    pub fn mount_rw_root(&mut self, host_dir: impl AsRef<Path>) {
        let root = host_dir.as_ref().to_path_buf();
        let _ = fs::create_dir_all(&root);
        let pkg = self.package_name.clone();
        for rel in [
            "data/user/0",
            "data/app",
            "data/local/tmp",
            "sdcard",
            "tmp",
        ] {
            let _ = fs::create_dir_all(root.join(rel));
        }
        for rel in [
            format!("data/user/0/{pkg}/files"),
            format!("data/user/0/{pkg}/cache"),
            format!("data/user/0/{pkg}/code_cache"),
        ] {
            // 不预建 `data/app/<pkg>`：安装目录（API 30+ 为 `/data/app/~~<A>/<pkg>-<B>`）由写入
            // `base.apk` 等文件的一方按需创建，避免共享 rootfs 中出现真机不存在的旧式空目录
            let _ = fs::create_dir_all(root.join(rel));
        }
        self.rw_root = Some(root);
        // 将挂载前已写入的 overlay_files 迁移进共享 rootfs，避免丢失预置文件
        let pending: Vec<(String, Vec<u8>)> = self.overlay_files.drain().collect();
        for (p, data) in pending {
            self.add_overlay_file(p, data);
        }
    }

    /// 返回当前挂载的共享可读写根目录（若有）
    pub fn rw_root(&self) -> Option<&Path> {
        self.rw_root.as_deref()
    }

    /// 动态更新包名并确保对应的 `/data/user/0/<pkg>` 目录存在（`/data/app` 安装目录由写入 APK 的一方创建）
    pub fn set_package_name(&mut self, pkg: impl Into<String>) {
        let pkg = pkg.into();
        self.package_name = pkg.clone();
        for d in [
            format!("/data/user/0/{pkg}"),
            format!("/data/user/0/{pkg}/files"),
            format!("/data/user/0/{pkg}/cache"),
            format!("/data/user/0/{pkg}/code_cache"),
        ] {
            self.overlay_dirs.insert(d.clone());
            if let Some(hp) = self.resolve_rw_host(&d) {
                let _ = fs::create_dir_all(&hp);
            }
        }
    }

    /// 隐藏（whiteout）指定虚拟路径：从 overlay / rw_root 删除并遮蔽 sysroot / 内置条目
    pub fn hide_path(&mut self, raw_path: &str) {
        let path = self.normalize_path(raw_path);
        if path.is_empty() || path == "/" {
            return;
        }
        self.overlay_files.remove(&path);
        if let Some(hp) = self.resolve_rw_host(&path) {
            if let Ok(meta) = fs::symlink_metadata(&hp) {
                if meta.is_dir() {
                    let _ = fs::remove_dir(&hp);
                } else {
                    let _ = fs::remove_file(&hp);
                }
            }
        }
        self.whiteouts.insert(path);
    }

    pub(crate) fn is_whiteout(&self, norm_path: &str) -> bool {
        if self.whiteouts.is_empty() {
            return false;
        }
        if self.whiteouts.contains(norm_path) {
            return true;
        }
        let mut cur = norm_path;
        while let Some(pos) = cur.rfind('/') {
            if pos == 0 {
                break;
            }
            cur = &cur[..pos];
            if self.whiteouts.contains(cur) {
                return true;
            }
        }
        false
    }

    /// Host path of a normalized guest path below `rw_root`. The shared storage lies in `sdcard`
    /// there. `None` for `..`, NUL, symbolic links on the way, and content without a name.
    pub(crate) fn resolve_rw_host(&self, norm_path: &str) -> Option<PathBuf> {
        if Self::is_nameless(norm_path) {
            return None;
        }
        match norm_path.strip_prefix("/storage/emulated/0") {
            Some(rest) if rest.is_empty() || rest.starts_with('/') => {
                self.rw_host_literal(&format!("/sdcard{rest}"))
            }
            _ if norm_path == "/sdcard" => None,
            _ => self.rw_host_literal(norm_path),
        }
    }

    pub(crate) fn rw_host_literal(&self, norm_path: &str) -> Option<PathBuf> {
        if self.is_tt_replaying() {
            return None;
        }
        let root = self.rw_root.as_ref()?;
        if !norm_path.starts_with('/') || norm_path.contains('\0') {
            return None;
        }
        if norm_path == "/" {
            return Some(root.clone());
        }
        let mut out = root.clone();
        for seg in norm_path.trim_start_matches('/').split('/') {
            if seg.is_empty() || seg == "." || seg == ".." {
                return None;
            }
            out.push(seg);
            if let Ok(meta) = fs::symlink_metadata(&out) {
                if meta.file_type().is_symlink() {
                    return None;
                }
            }
        }
        Some(out)
    }

    fn rw_write_at_file(host_path: &Path, offset: usize, bytes: &[u8]) -> std::io::Result<()> {
        use std::io::{Seek, SeekFrom, Write};
        if let Some(parent) = host_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut f = fs::OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .open(host_path)?;
        f.seek(SeekFrom::Start(offset as u64))?;
        f.write_all(bytes)?;
        Ok(())
    }

    fn rw_read_at_file(host_path: &Path, offset: usize, count: usize) -> std::io::Result<Vec<u8>> {
        use std::io::{Read, Seek, SeekFrom};
        let mut f = fs::File::open(host_path)?;
        let len = f.metadata()?.len() as usize;
        if offset >= len {
            return Ok(Vec::new());
        }
        let avail = (len - offset).min(count);
        f.seek(SeekFrom::Start(offset as u64))?;
        let mut buf = vec![0u8; avail];
        let n = f.read(&mut buf)?;
        buf.truncate(n);
        Ok(buf)
    }

    /// 记录路径的所有父目录到虚拟目录集合
    pub(crate) fn ensure_parent_dirs(&mut self, path: &str) {
        let mut cur = path;
        while let Some(pos) = cur.rfind('/') {
            if pos == 0 {
                self.overlay_dirs.insert("/".to_string());
                break;
            }
            cur = &cur[..pos];
            self.overlay_dirs.insert(cur.to_string());
        }
    }

    /// 写入内存 Overlay 或共享 `rw_root` 文件（优先级高于宿主机只读挂载）
    pub fn add_overlay_file(&mut self, guest_path: impl Into<String>, data: Vec<u8>) {
        let path = self.normalize_path(&guest_path.into());
        self.whiteouts.remove(&path);
        self.ensure_parent_dirs(&path);
        if let Some(hp) = self.resolve_rw_host(&path) {
            if let Some(parent) = hp.parent() {
                let _ = fs::create_dir_all(parent);
            }
            let _ = fs::write(&hp, &data);
            return;
        }
        self.overlay_files.insert(path, data);
    }

    /// 读取内存 Overlay 或共享 `rw_root` 文件（返回拥有所有权的字节）
    pub fn read_overlay_or_rw(&self, guest_path: &str) -> Option<Vec<u8>> {
        let path = self.normalize_path(guest_path);
        if self.is_whiteout(&path) {
            return None;
        }
        if let Some(hp) = self.resolve_rw_host(&path) {
            if let Ok(meta) = fs::symlink_metadata(&hp) {
                if meta.is_file() {
                    return fs::read(&hp).ok();
                }
            }
            return None;
        }
        self.overlay_files.get(&path).cloned()
    }

    /// 读取内存 Overlay 文件
    pub fn get_overlay_file(&self, guest_path: &str) -> Option<&[u8]> {
        let path = self.normalize_path(guest_path);
        if self.is_whiteout(&path) {
            return None;
        }
        self.overlay_files.get(&path).map(Vec::as_slice)
    }

    /// 设置 Android 系统属性
    pub fn set_property(&mut self, key: impl Into<String>, value: impl Into<String>) {
        self.properties.insert(key.into(), value.into());
    }

    /// 读取 Android 系统属性（未命中时自动记入缺环境诊断器）
    pub fn get_property(&self, key: &str) -> Option<&str> {
        match self.properties.get(key) {
            // Known not to exist for an app.
            Some(v) if v.is_empty() => None,
            Some(v) => Some(v),
            None => {
                self.diag.record_missing_property(key);
                None
            }
        }
    }

    /// 重置 libc `rand()`/`random()` 用户态 PRNG 种子（与 `/dev/urandom`/`getrandom` 完全隔离）
    pub fn seed_libc_rand(&mut self, seed: u64) {
        self.libc_rand_state = if seed == 0 { 1 } else { seed };
    }

    /// `seed_libc_rand` 的兼容别名
    pub fn seed_random(&mut self, seed: u64) {
        self.seed_libc_rand(seed);
    }

    /// 从独立的 libc 用户态 PRNG 流生成 31-bit 非负整数（供 `rand()`/`random()` HLE 使用，不影响 `/dev/urandom`）
    pub fn next_libc_rand(&mut self) -> u32 {
        let mut b = [0u8; 4];
        for byte in &mut b {
            let mut x = self.libc_rand_state;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.libc_rand_state = x;
            *byte = (x & 0xFF) as u8;
        }
        u32::from_le_bytes(b) & 0x7FFF_FFFF
    }

    /// The next 16 bytes of [`Self::fill_random`], without taking them.
    pub(crate) fn peek_random(&self) -> [u8; 16] {
        let mut x = self.rng_state;
        std::array::from_fn(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x & 0xff) as u8
        })
    }

    /// 生成确定性 OS 熵源随机字节（专供 `/dev/urandom`、`getrandom`、`arc4random*`，不受 `srand`/`rand` 影响）
    pub fn fill_random(&mut self, dst: &mut [u8]) {
        for byte in dst.iter_mut() {
            let mut x = self.rng_state;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.rng_state = x;
            *byte = (x & 0xFF) as u8;
        }
    }

    /// 词法规范化路径：折叠重复斜杠、消除 `.` 与 `..`（绝对路径 `..` 钳位在 `/`）并去除非根末尾斜杠
    fn clean_path(raw: &str) -> String {
        let is_abs = raw.starts_with('/');
        let mut stack: Vec<&str> = Vec::new();
        for comp in raw.split('/') {
            match comp {
                "" | "." => {}
                ".." => {
                    if is_abs || stack.last().is_some_and(|&c| c != "..") {
                        stack.pop();
                    } else {
                        stack.push("..");
                    }
                }
                other => stack.push(other),
            }
        }
        if is_abs {
            if stack.is_empty() {
                "/".to_string()
            } else {
                format!("/{}", stack.join("/"))
            }
        } else if stack.is_empty() {
            ".".to_string()
        } else {
            stack.join("/")
        }
    }

    /// 严格按路径组件边界剥离只读挂载前缀（要求绝对路径、禁止 `..` 组件、避免 `/system` 误匹配 `/system2`）
    pub(crate) fn strip_mount_prefix<'a>(path: &'a str, prefix: &str) -> Option<&'a str> {
        if !path.starts_with('/') {
            return None;
        }
        let norm = Self::clean_path(prefix);
        let rel = if norm == "/" {
            path.trim_start_matches('/')
        } else if path == norm {
            ""
        } else {
            path.strip_prefix(&norm)
                .and_then(|rest| rest.strip_prefix('/'))?
        };
        if rel.split('/').any(|c| c == "..") {
            return None;
        }
        Some(rel)
    }

    /// The internal form of a path: no `.`, `..` or double slashes, the process directory as
    /// `/proc/self`, the app's data as `/data/user/0/<package>` and the shared storage as
    /// `/storage/emulated/0`. Works on the text alone; [`Self::resolve`] walks the file system.
    pub(crate) fn normalize_path(&self, raw: &str) -> String {
        if raw.is_empty() {
            return String::new();
        }
        let cleaned = self.proc_key(raw);
        for (link, target) in [
            ("/sdcard", "/storage/emulated/0"),
            ("/storage/self/primary", "/storage/emulated/0"),
            ("/mnt/sdcard", "/storage/emulated/0"),
            ("/etc", "/system/etc"),
        ] {
            if let Some(rest) = cleaned.strip_prefix(link) {
                if rest.is_empty() || rest.starts_with('/') {
                    return format!("{target}{rest}");
                }
            }
        }
        // `/data/user/0` is a bind mount of `/data/data`.
        match cleaned.strip_prefix("/data/data/") {
            Some(rest) if super::procfs::is_below(rest, &self.package_name) => {
                format!("/data/user/0/{rest}")
            }
            _ => cleaned,
        }
    }

    /// [`Self::normalize_path`] without following links: only the process directory gets one name.
    pub(crate) fn proc_key(&self, raw: &str) -> String {
        let cleaned = if raw.starts_with('/') {
            Self::clean_path(raw)
        } else {
            Self::clean_path(&format!("/{raw}"))
        };
        let own = format!("/proc/{}", self.pid);
        let cleaned = match cleaned.strip_prefix(&own) {
            Some(rest) if rest.is_empty() || rest.starts_with('/') => format!("/proc/self{rest}"),
            _ => cleaned,
        };
        // Threads share the descriptor table.
        if let Some((tid, rest)) = cleaned
            .strip_prefix("/proc/self/task/")
            .and_then(|rest| rest.split_once('/'))
        {
            let in_table = ["fd", "fdinfo"].iter().any(|d| super::procfs::is_below(rest, d));
            if in_table && tid.parse().is_ok_and(|t| self.thread_ids().contains(&t)) {
                return format!("/proc/self/{rest}");
            }
        }
        cleaned
    }

    /// The absolute path that `*at(dirfd, path)` means.
    pub fn resolve_at_path(&self, dirfd: i32, raw_path: &str) -> Result<String, i64> {
        self.join_at(dirfd, raw_path)
    }

    pub(crate) fn join_at(&self, dirfd: i32, raw_path: &str) -> Result<String, i64> {
        const AT_FDCWD: i32 = -100;
        if raw_path.is_empty() {
            return Err(ENOENT);
        }
        if raw_path.starts_with('/') {
            return Ok(raw_path.to_string());
        }
        if dirfd == AT_FDCWD {
            return Ok(format!("/{raw_path}"));
        }
        if self.net.contains_fd(dirfd) {
            return Err(ENOTDIR);
        }
        let base = self.fds.get(&dirfd).ok_or(EBADF)?;
        if !matches!(base.kind, OpenFileKind::Directory { .. }) {
            return Err(ENOTDIR);
        }
        Ok(format!("{}/{raw_path}", base.path.trim_end_matches('/')))
    }

    /// `rchar`, `wchar`, `syscr` and `syscw` so far.
    pub fn io_counters(&self) -> [u64; 4] {
        self.io
    }

    /// 返回符合 Linux `TASK_COMM_LEN=16`（最多 15 字节）的线程名（Android 按包名尾 15 字节截断）
    pub(crate) fn task_comm(&self) -> &str {
        const MAX_COMM: usize = 15;
        let s = self.process_name();
        if s.len() <= MAX_COMM {
            return s;
        }
        let mut start = s.len() - MAX_COMM;
        while start < s.len() && !s.is_char_boundary(start) {
            start += 1;
        }
        &s[start..]
    }

    /// 公开只读快照：合成当前进程 `/proc/<pid>/status` 内容（供外部工具与测试读取，不改变任何状态）。
    pub fn proc_status(&self, mem: &MemoryManager) -> String {
        self.render_proc_status(mem, self.pid)
    }

    /// `/proc/<pid>/status` of thread `tid`, as `proc_pid_status` of `fs/proc/array.c` prints it for the
    /// kernel version of the device. GKI kernels have no PID namespaces, so there are no `NS*` lines.
    pub(crate) fn render_proc_status(&self, mem: &MemoryManager, tid: u32) -> String {
        use std::fmt::Write as _;
        let kernel = self.device.kernel();
        let uid = self.uid;
        let vm = super::procfs::vm_stats(mem);
        let kb = |b: u64| b >> 10;
        let rss = kb(vm.rss_anon + vm.rss_file);
        // Page tables: a page per 2 MB in use, and the levels above.
        let tables = (vm.rss_anon + vm.rss_file).div_ceil(2 << 20) + 3;
        // The table of descriptors grows in powers of two.
        let highest = self.fds.keys().copied().chain(self.net.active_fds()).max().unwrap_or(0);
        let fd_size = (highest.max(self.next_fd - 1).max(0) as u32 + 1).next_power_of_two().max(64);
        let groups: String = self.groups().iter().map(|g| format!("{g} ")).collect();
        let (blocked, ignored, caught) = self.process.signal_masks();
        let cores = self.cpu_spec().cores.len() as u32;
        let affinity = self.affinity(tid);
        let sleeps = self.process_cpu_nanos() / 4_000_000;

        let mut s = String::new();
        let state = if tid == self.tid { "R (running)" } else { "S (sleeping)" };
        let _ = write!(
            s,
            "Name:\t{}\nUmask:\t{:04o}\nState:\t{state}\nTgid:\t{}\nNgid:\t0\nPid:\t{tid}\nPPid:\t{}\n\
             TracerPid:\t0\nUid:\t{uid}\t{uid}\t{uid}\t{uid}\nGid:\t{uid}\t{uid}\t{uid}\t{uid}\n\
             FDSize:\t{fd_size}\nGroups:\t{groups}\n",
            self.thread_comm(tid),
            self.process.umask,
            self.pid,
            self.ppid,
        );
        for (name, value) in [
            ("VmPeak", kb(vm.total)),
            ("VmSize", kb(vm.total)),
            ("VmLck", 0),
            ("VmPin", 0),
            ("VmHWM", rss),
            ("VmRSS", rss),
            ("RssAnon", kb(vm.rss_anon)),
            ("RssFile", rss - kb(vm.rss_anon)),
            ("RssShmem", 0),
            ("VmData", kb(vm.data)),
            ("VmStk", kb(vm.stack)),
            ("VmExe", kb(vm.text)),
            ("VmLib", kb(vm.exec - vm.text)),
            ("VmPTE", tables * 4),
            ("VmSwap", 0),
        ] {
            let _ = writeln!(s, "{name}:\t{value:>8} kB");
        }
        let _ = write!(
            s,
            "CoreDumping:\t0\n{}Threads:\t{}\nSigQ:\t0/{}\n",
            if kernel >= (5, 0) { "THP_enabled:\t1\n" } else { "" },
            self.thread_ids().len(),
            self.rlimit(11).map_or(0, |(soft, _)| soft),
        );
        // Zygote drops every capability.
        for (name, mask) in [
            ("SigPnd", 0),
            ("ShdPnd", 0),
            ("SigBlk", blocked),
            ("SigIgn", ignored),
            ("SigCgt", caught),
            ("CapInh", 0),
            ("CapPrm", 0),
            ("CapEff", 0),
            ("CapBnd", 0),
            ("CapAmb", 0),
        ] {
            let _ = writeln!(s, "{name}:\t{mask:016x}");
        }
        // Zygote installs its filter with CAP_SYS_ADMIN, so it needs no no_new_privs.
        let _ = write!(s, "NoNewPrivs:\t{}\nSeccomp:\t2\n", u32::from(self.process.no_new_privs));
        if kernel >= (5, 9) {
            let _ = writeln!(s, "Seccomp_filters:\t{}", 1 + self.process.seccomp.app.len());
        }
        s.push_str("Speculation_Store_Bypass:\tthread vulnerable\n");
        if kernel >= (5, 15) {
            s.push_str("SpeculationIndirectBranch:\tunknown\n");
        }
        let _ = write!(
            s,
            "Cpus_allowed:\t{}\nCpus_allowed_list:\t{}\nMems_allowed:\t1\nMems_allowed_list:\t0\n\
             voluntary_ctxt_switches:\t{}\nnonvoluntary_ctxt_switches:\t{}\n",
            Self::format_cpu_mask(cores, affinity),
            Self::format_cpu_list(affinity),
            4 * sleeps / 5 + 1,
            sleeps / 5,
        );
        s
    }

    /// `%*pb` of the first `cores` bits.
    fn format_cpu_mask(cores: u32, mask: u64) -> String {
        if cores <= 32 {
            return format!("{:0width$x}", mask as u32, width = (cores as usize).div_ceil(4));
        }
        let width = (cores as usize - 32).div_ceil(4);
        format!("{:0width$x},{:08x}", mask >> 32, mask as u32)
    }

    /// `%*pbl`: runs of set bits.
    fn format_cpu_list(mask: u64) -> String {
        let mut runs: Vec<String> = Vec::new();
        let mut bit = 0;
        while bit < 64 {
            if mask >> bit & 1 == 0 {
                bit += 1;
                continue;
            }
            let first = bit;
            while bit < 64 && mask >> bit & 1 == 1 {
                bit += 1;
            }
            runs.push(if bit - first == 1 { first.to_string() } else { format!("{first}-{}", bit - 1) });
        }
        runs.join(",")
    }

    fn alloc_fd(&mut self, path: String, kind: OpenFileKind) -> i64 {
        self.alloc_fd_with(path, kind, 2)
    }

    pub(crate) fn alloc_fd_with(&mut self, path: String, kind: OpenFileKind, flags: u32) -> i64 {
        let fd = self.next_fd;
        self.next_fd += 1;
        self.fds.insert(fd, OpenFile { path, kind, flags });
        fd as i64
    }

    /// The flags a descriptor was opened with.
    pub fn fd_flags(&self, fd: i32) -> Option<u32> {
        self.fds.get(&fd).map(|f| f.flags)
    }

    /// Position of a descriptor on `/proc/<pid>/mem`.
    pub fn mem_cursor(&self, fd: i32) -> Option<u64> {
        match self.fds.get(&fd)?.kind {
            OpenFileKind::Mem { cursor } => Some(cursor),
            _ => None,
        }
    }

    pub fn advance_mem_cursor(&mut self, fd: i32, by: u64) {
        if let Some(OpenFile { kind: OpenFileKind::Mem { cursor }, .. }) = self.fds.get_mut(&fd) {
            *cursor = cursor.wrapping_add(by);
        }
    }

    /// Whether a descriptor may be read (`false`) or written (`true`).
    pub(crate) fn check_access_mode(&self, fd: i32, write: bool) -> Result<(), i64> {
        let flags = self.fds.get(&fd).ok_or(EBADF)?.flags;
        let refused = if write { flags & 3 == 0 } else { flags & 3 == 1 };
        // O_PATH allows neither.
        if refused || flags & super::files::O_PATH != 0 {
            return Err(EBADF);
        }
        Ok(())
    }

    /// Cuts or extends a file of the app.
    pub(crate) fn set_len(&mut self, key: &str, len: u64) {
        match self.resolve_rw_host(key) {
            Some(hp) => {
                if let Ok(f) = fs::OpenOptions::new().write(true).open(hp) {
                    let _ = f.set_len(len);
                }
            }
            None => {
                if let Some(data) = self.overlay_files.get_mut(key) {
                    data.resize(len as usize, 0);
                }
            }
        }
        self.touch(key);
    }

    /// 从 FD 读取最多 `count` 字节（支持普通文件、Socket、Pipe、EventFD）
    pub fn read(&mut self, fd: i32, count: usize) -> Result<Vec<u8>, i64> {
        if self.net.contains_fd(fd) {
            return self.net.recv(fd, count).map(|(data, _)| data);
        }
        self.check_access_mode(fd, false)?;
        self.io[2] += 1;
        let data = self.read_open(fd, count)?;
        self.io[0] += data.len() as u64;
        Ok(data)
    }

    fn read_open(&mut self, fd: i32, count: usize) -> Result<Vec<u8>, i64> {
        let is_urandom = matches!(
            self.fds.get(&fd).map(|f| &f.kind),
            Some(OpenFileKind::Urandom)
        );
        if is_urandom {
            let mut out = vec![0u8; count];
            self.fill_random(&mut out);
            return Ok(out);
        }

        let overlay_info = match self.fds.get(&fd) {
            Some(OpenFile {
                path,
                kind: OpenFileKind::Overlay { cursor },
                ..
            }) => Some((path.clone(), *cursor)),
            _ => None,
        };
        if let Some((path, cursor)) = overlay_info {
            let slice = if let Some(hp) = self.resolve_rw_host(&path) {
                Self::rw_read_at_file(&hp, cursor, count).map_err(|_| EBADF)?
            } else {
                let data = self.overlay_files.get(&path).ok_or(EBADF)?;
                if cursor >= data.len() {
                    return Ok(Vec::new());
                }
                let avail = (data.len() - cursor).min(count);
                data[cursor..cursor + avail].to_vec()
            };
            let avail = slice.len();
            if let Some(OpenFile {
                kind: OpenFileKind::Overlay { cursor: c },
                ..
            }) = self.fds.get_mut(&fd)
            {
                *c += avail;
            }
            return Ok(slice);
        }

        let file = self.fds.get_mut(&fd).ok_or(EBADF)?;
        match &mut file.kind {
            OpenFileKind::Buffer { data, cursor } => {
                if *cursor >= data.len() {
                    return Ok(Vec::new());
                }
                let avail = (data.len() - *cursor).min(count);
                let slice = data[*cursor..*cursor + avail].to_vec();
                *cursor += avail;
                Ok(slice)
            }
            OpenFileKind::Overlay { .. } | OpenFileKind::Urandom => unreachable!(),
            OpenFileKind::StdStream { .. } => Ok(Vec::new()),
            OpenFileKind::Zero => Ok(vec![0; count]),
            OpenFileKind::Directory { .. } => Err(super::files::EISDIR),
            OpenFileKind::Mem { .. } => Err(super::procfs::EIO),
            OpenFileKind::Opaque { .. } => {
                let path = file.path.clone();
                self.report_unmodelled(&path);
                Err(super::procfs::EIO)
            }
        }
    }

    /// 向 FD 写入字节（支持标准输出、Overlay 文件、Socket、Pipe、EventFD）
    pub fn write(&mut self, fd: i32, bytes: &[u8]) -> i64 {
        if self.net.contains_fd(fd) {
            return self.net.send(fd, bytes, None);
        }
        if let Err(e) = self.check_access_mode(fd, true) {
            return e;
        }
        self.io[3] += 1;
        let written = self.write_open(fd, bytes);
        self.io[1] += written.max(0) as u64;
        written
    }

    fn write_open(&mut self, fd: i32, bytes: &[u8]) -> i64 {
        if self.fd_flags(fd).is_some_and(|f| f & super::files::O_APPEND != 0) {
            self.lseek(fd, 0, 2);
        }
        let overlay_info = match self.fds.get(&fd) {
            Some(OpenFile {
                path,
                kind: OpenFileKind::Overlay { cursor },
                ..
            }) => Some((path.clone(), *cursor)),
            _ => None,
        };
        if let Some((path, cursor)) = overlay_info {
            self.touch(&path);
            let end = cursor + bytes.len();
            if let Some(hp) = self.resolve_rw_host(&path) {
                if Self::rw_write_at_file(&hp, cursor, bytes).is_err() {
                    return EBADF;
                }
            } else {
                let data = self.overlay_files.entry(path).or_default();
                if end > data.len() {
                    data.resize(end, 0);
                }
                data[cursor..end].copy_from_slice(bytes);
            }
            if let Some(OpenFile {
                kind: OpenFileKind::Overlay { cursor: c },
                ..
            }) = self.fds.get_mut(&fd)
            {
                *c = end;
            }
            return bytes.len() as i64;
        }

        let Some(file) = self.fds.get_mut(&fd) else {
            return EBADF;
        };
        match &mut file.kind {
            OpenFileKind::StdStream { is_stderr } => {
                let text = String::from_utf8_lossy(bytes);
                if *is_stderr {
                    eprint!("[guest stderr] {text}");
                } else {
                    print!("[guest stdout] {text}");
                }
                bytes.len() as i64
            }
            // A thread is renamed by writing its `comm`.
            OpenFileKind::Buffer { .. } if file.path.ends_with("/comm") => {
                let tid = file.path.split('/').nth(4).and_then(|t| t.parse().ok()).unwrap_or(self.pid);
                let name = bytes.split(|b| *b == b'\n').next().unwrap_or(&[]).to_vec();
                self.set_thread_comm(tid, &name);
                bytes.len() as i64
            }
            OpenFileKind::Buffer { data, cursor } => {
                let end = *cursor + bytes.len();
                if end > data.len() {
                    data.resize(end, 0);
                }
                data[*cursor..end].copy_from_slice(bytes);
                *cursor = end;
                bytes.len() as i64
            }
            OpenFileKind::Overlay { .. } => unreachable!(),
            OpenFileKind::Urandom | OpenFileKind::Zero => bytes.len() as i64,
            OpenFileKind::Directory { .. } => EBADF,
            OpenFileKind::Mem { .. } | OpenFileKind::Opaque { .. } => super::procfs::EIO,
        }
    }

    /// 移动文件游标 (`SEEK_SET=0`, `SEEK_CUR=1`, `SEEK_END=2`)
    pub fn lseek(&mut self, fd: i32, offset: i64, whence: i32) -> i64 {
        let overlay_len = match self.fds.get(&fd) {
            Some(OpenFile {
                path,
                kind: OpenFileKind::Overlay { .. },
                ..
            }) => {
                if let Some(hp) = self.resolve_rw_host(path) {
                    Some(fs::symlink_metadata(&hp).map_or(0, |m| m.len() as usize))
                } else {
                    Some(self.overlay_files.get(path).map_or(0, Vec::len))
                }
            }
            _ => None,
        };

        let Some(file) = self.fds.get_mut(&fd) else {
            return EBADF;
        };
        match &mut file.kind {
            OpenFileKind::Buffer { data, cursor } => {
                let base = match whence {
                    0 => 0i64,
                    1 => *cursor as i64,
                    2 => data.len() as i64,
                    _ => return EINVAL,
                };
                let new_pos = base.saturating_add(offset);
                if new_pos < 0 {
                    return EINVAL;
                }
                *cursor = new_pos as usize;
                new_pos
            }
            OpenFileKind::Overlay { cursor } => {
                let file_len = overlay_len.unwrap_or(0);
                let base = match whence {
                    0 => 0i64,
                    1 => *cursor as i64,
                    2 => file_len as i64,
                    _ => return EINVAL,
                };
                let new_pos = base.saturating_add(offset);
                if new_pos < 0 {
                    return EINVAL;
                }
                *cursor = new_pos as usize;
                new_pos
            }
            OpenFileKind::Mem { cursor } | OpenFileKind::Opaque { cursor, .. } => {
                let base = match whence {
                    0 => 0,
                    1 => *cursor,
                    _ => return EINVAL,
                };
                *cursor = base.wrapping_add_signed(offset);
                *cursor as i64
            }
            OpenFileKind::Directory { entries, cursor } if whence == 0 => {
                *cursor = (offset.max(0) as usize).min(entries.len());
                *cursor as i64
            }
            _ => 0,
        }
    }

    /// 调整打开文件的大小（供 `ftruncate` 使用，MMKV 扩容核心依赖）
    pub fn ftruncate(&mut self, fd: i32, length: u64) -> i64 {
        let Some(file) = self.fds.get_mut(&fd) else {
            return EBADF;
        };
        if file.flags & 3 == 0 {
            return EINVAL;
        }
        match &mut file.kind {
            OpenFileKind::Overlay { .. } => {
                let path = file.path.clone();
                self.set_len(&path, length);
                0
            }
            OpenFileKind::Buffer { data, .. } => {
                data.resize(length as usize, 0);
                0
            }
            _ => EINVAL,
        }
    }

    /// 获取已打开 FD 的文件长度（供 `fstat` 填充 `st_size`）
    pub fn file_size(&self, fd: i32) -> Result<u64, i64> {
        let file = self.fds.get(&fd).ok_or(EBADF)?;
        match &file.kind {
            OpenFileKind::Buffer { data, .. } => Ok(data.len() as u64),
            OpenFileKind::Overlay { .. } => {
                if let Some(hp) = self.resolve_rw_host(&file.path) {
                    Ok(fs::symlink_metadata(&hp).map_or(0, |m| m.len()))
                } else {
                    Ok(self
                        .overlay_files
                        .get(&file.path)
                        .map_or(0, |v| v.len() as u64))
                }
            }
            OpenFileKind::Opaque { size, .. } => Ok(*size),
            _ => Ok(0),
        }
    }

    /// 创建匿名内存文件描述符（支持 `memfd_create` / `SYS_memfd_create`）
    pub fn create_memfd(&mut self, name: &str) -> i64 {
        let key = Self::memfd_key(self.next_fd, name);
        self.overlay_files.insert(key.clone(), Vec::new());
        self.alloc_fd(key, OpenFileKind::Overlay { cursor: 0 })
    }

    /// 复制文件描述符（支持 `dup` / `dup2` / `dup3`）
    pub fn dup_fd(&mut self, oldfd: i32, newfd: Option<i32>) -> i64 {
        if self.net.is_pipe(oldfd) {
            let target = match newfd {
                None => self.alloc_raw_fd(),
                Some(target) if target < 0 => return EBADF,
                Some(target) => target,
            };
            if target != oldfd {
                self.close(target);
                self.net.dup_pipe(oldfd, target);
                self.next_fd = self.next_fd.max(target + 1);
            }
            return target.into();
        }
        let Some(cloned) = self.fds.get(&oldfd).cloned() else {
            return EBADF;
        };
        match newfd {
            None => self.alloc_fd_with(cloned.path, cloned.kind, cloned.flags),
            Some(target) => {
                if target < 0 {
                    return EBADF;
                }
                if target == oldfd {
                    return target as i64;
                }
                self.net.close_fd(target);
                self.fds.insert(target, cloned);
                if target >= self.next_fd {
                    self.next_fd = target + 1;
                }
                target as i64
            }
        }
    }

    /// 按偏移读取 FD 内容（供 `mmap` / `pread` 使用，不改变当前文件游标）
    pub fn read_at(&self, fd: i32, offset: usize, len: usize) -> Option<Vec<u8>> {
        let file = self.fds.get(&fd)?;
        match &file.kind {
            OpenFileKind::Buffer { data, .. } => {
                if offset >= data.len() {
                    return Some(Vec::new());
                }
                let end = offset.saturating_add(len).min(data.len());
                Some(data[offset..end].to_vec())
            }
            OpenFileKind::Overlay { .. } => {
                if let Some(hp) = self.resolve_rw_host(&file.path) {
                    return Self::rw_read_at_file(&hp, offset, len).ok();
                }
                let src = self.overlay_files.get(&file.path)?.as_slice();
                if offset >= src.len() {
                    return Some(Vec::new());
                }
                let end = offset.saturating_add(len).min(src.len());
                Some(src[offset..end].to_vec())
            }
            OpenFileKind::Opaque { .. } => {
                self.report_unmodelled(&file.path);
                None
            }
            _ => None,
        }
    }

    /// 按偏移写入 FD 内容（供 `pwrite` 使用，不改变当前文件游标）
    pub fn write_at(&mut self, fd: i32, offset: usize, bytes: &[u8]) -> i64 {
        let overlay_path = match self.fds.get(&fd) {
            Some(OpenFile {
                path,
                kind: OpenFileKind::Overlay { .. },
                ..
            }) => Some(path.clone()),
            _ => None,
        };
        if let Err(e) = self.check_access_mode(fd, true) {
            return e;
        }
        if let Some(path) = overlay_path {
            self.touch(&path);
            if let Some(hp) = self.resolve_rw_host(&path) {
                return if Self::rw_write_at_file(&hp, offset, bytes).is_ok() {
                    bytes.len() as i64
                } else {
                    EBADF
                };
            }
            let data = self.overlay_files.entry(path).or_default();
            let end = offset + bytes.len();
            if end > data.len() {
                data.resize(end, 0);
            }
            data[offset..end].copy_from_slice(bytes);
            return bytes.len() as i64;
        }
        let Some(file) = self.fds.get_mut(&fd) else {
            return EBADF;
        };
        if let OpenFileKind::Buffer { data, .. } = &mut file.kind {
            let end = offset + bytes.len();
            if end > data.len() {
                data.resize(end, 0);
            }
            data[offset..end].copy_from_slice(bytes);
            return bytes.len() as i64;
        }
        EBADF
    }

    /// 将 `mmap` 脏页写回 Overlay 或共享 `rw_root` 文件（即使原 FD 已关闭也能按路径写回）
    pub fn write_at_path(&mut self, raw_path: &str, offset: usize, bytes: &[u8]) {
        let path = self.normalize_path(raw_path);
        if let Some(hp) = self.resolve_rw_host(&path) {
            if hp.exists() {
                let _ = Self::rw_write_at_file(&hp, offset, bytes);
                return;
            }
        }
        if let Some(data) = self.overlay_files.get_mut(&path) {
            let end = offset + bytes.len();
            if end > data.len() {
                data.resize(end, 0);
            }
            data[offset..end].copy_from_slice(bytes);
        }
    }

    /// Reads bytes at `offset` from Overlay or shared `rw_root` by path (for `MAP_SHARED` reload).
    pub fn read_at_path(&self, raw_path: &str, offset: usize, len: usize) -> Option<Vec<u8>> {
        let path = self.normalize_path(raw_path);
        if let Some(hp) = self.resolve_rw_host(&path) {
            if hp.exists() {
                return Self::rw_read_at_file(&hp, offset, len).ok();
            }
        }
        let data = self.overlay_files.get(&path)?;
        if offset >= data.len() {
            return Some(Vec::new());
        }
        let end = offset.saturating_add(len).min(data.len());
        Some(data[offset..end].to_vec())
    }

    /// 关闭 FD
    pub fn close(&mut self, fd: i32) -> i64 {
        if fd <= 2 {
            return 0;
        }
        if self.net.close_fd(fd) || self.fds.remove(&fd).is_some() {
            0
        } else {
            EBADF
        }
    }

    /// `d_ino` of an entry: what `stat` reports for the path.
    pub fn dirent_inode(dir: &str, name: &str) -> u64 {
        let path = match name {
            "." => dir.to_string(),
            ".." => dir.rsplit_once('/').map_or("/", |(p, _)| if p.is_empty() { "/" } else { p }).to_string(),
            _ => format!("{}/{name}", dir.trim_end_matches('/')),
        };
        crate::memory::guest_file_identity(&path).2
    }

    /// 供 `SYS_GETDENTS64` 批量序列化目录项到 Linux `linux_dirent64` 缓冲区
    pub fn read_getdents64(&mut self, fd: i32, max_bytes: usize) -> Result<Vec<u8>, i64> {
        let OpenFile {
            path,
            kind: OpenFileKind::Directory { entries, cursor },
            ..
        } = self.fds.get_mut(&fd).ok_or(EBADF)?
        else {
            return Err(ENOTDIR);
        };
        let mut out = Vec::new();
        while *cursor < entries.len() {
            let (ref name, d_type) = entries[*cursor];
            let name_bytes = name.as_bytes();
            let raw_len = 19 + name_bytes.len() + 1; // u64 ino + i64 off + u16 reclen + u8 type + name + NUL
            let reclen = (raw_len + 7) & !7;
            if out.len() + reclen > max_bytes {
                if out.is_empty() {
                    return Err(EINVAL);
                }
                break;
            }
            let ino = Self::dirent_inode(path, name);
            let next_off = (*cursor as i64) + 1;
            out.extend_from_slice(&ino.to_le_bytes());
            out.extend_from_slice(&next_off.to_le_bytes());
            out.extend_from_slice(&(reclen as u16).to_le_bytes());
            out.push(d_type);
            out.extend_from_slice(name_bytes);
            out.push(0);
            let pad = reclen - raw_len;
            out.resize(out.len() + pad, 0);
            *cursor += 1;
        }
        Ok(out)
    }

    /// 按指定偏移读取文件（不改变当前游标，供 `SYS_PREAD64`）
    pub fn pread(&self, fd: i32, offset: usize, count: usize) -> Result<Vec<u8>, i64> {
        self.check_access_mode(fd, false)?;
        match self.fds.get(&fd).ok_or(EBADF)?.kind {
            OpenFileKind::Directory { .. } => Err(super::files::EISDIR),
            OpenFileKind::Zero => Ok(vec![0; count]),
            _ => self.read_at(fd, offset, count).ok_or(super::procfs::EIO),
        }
    }

    /// 查询 FD 关联路径（调试日志与 `mmap` 写回用）
    pub fn fd_path(&self, fd: i32) -> Option<&str> {
        self.fds.get(&fd).map(|f| f.path.as_str())
    }
}
