use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use unicorn_engine::unicorn_const::{Arch, Mode};
use unicorn_engine::{RegisterARM64, UcHookId, Unicorn};

#[cfg(feature = "dynarmic")]
use crate::backend::dynarmic_backend::DynarmicCpu;
#[cfg(all(feature = "hypervisor", target_os = "macos"))]
use crate::backend::hypervisor_backend::HypervisorCpu;
#[cfg(all(feature = "kvm", target_os = "linux"))]
use crate::backend::kvm_backend::KvmCpu;
#[cfg(any(
    feature = "dynarmic",
    all(feature = "kvm", target_os = "linux"),
    all(feature = "hypervisor", target_os = "macos")
))]
use crate::backend::ExternalBackend;
use crate::backend::{
    capture_generic_context, restore_generic_context, BackendKind, BackendWithData, CpuBackend,
    CpuEngine, RunStopReason, SVC_IMM_HLE_BY_INDEX, SVC_IMM_HLE_TRAMPOLINE, SVC_IMM_JNI_TRAMPOLINE, SVC_IMM_THREAD_END,
    SVC_IMM_RET_MAGIC, SVC_IMM_SYSCALL,
};
use crate::calllog::{self, CallLog};
use crate::cpu::{CpuContext, CpuSnapshot, RET_MAGIC_ADDR};
use crate::crash::{BreadcrumbRing, CrashReport};
use crate::diag::EnvDiag;
use crate::error::{EmuError, EmuResult};
use crate::jni::env::{JNI_TRAMPOLINE_BASE, JNI_TRAMPOLINE_SIZE};
use crate::jni::{DefaultJniHandler, JObjectRef, JniHandler, JniVm};
#[cfg(feature = "apk")]
use crate::loader::ApkPackage;
use crate::loader::trampoline::{commit, PendingDlopen, TRAMPOLINE_BASE, TRAMPOLINE_SIZE};
use crate::loader::{DynamicLinker, LoadedModule, TrampolineTable};
use crate::memory::MemoryManager;
use crate::os::{
    attach_syscall_hook_with_interceptor, syscall::end_joined_thread, handle_svc, DeviceProfile, VirtualFs,
};
use crate::snapshot::EmuSnapshot;
use crate::tape::{
    is_zero_page, Tape, TapeCheckpointInfo, TapeFullState, TapeMeta, TapeSelector, TapeSummary,
};
use crate::tracer::{BinaryTracer, TraceLevel};
use crate::os::threads::{default_thread_mode_for, ThreadBudget, ThreadMode};

mod child;
mod thread_run;

/// 默认模拟堆基址与大小（32MB）
pub use crate::loader::layout::HEAP_BASE as DEFAULT_HEAP_BASE;
pub const DEFAULT_HEAP_SIZE: u64 = 0x0200_0000;

/// 可选的自定义 Syscall 前置拦截回调
pub type SyscallInterceptor =
    Box<dyn FnMut(&mut Unicorn<'_, EmuState>, u64, &[u64; 6]) -> Option<u64>>;

/// 挂载在 Unicorn UserData 中的统一运行时状态
pub struct EmuState {
    pub mem: MemoryManager,
    pub vfs: VirtualFs,
    pub trampolines: TrampolineTable,
    pub jni: JniVm,
    pub tracer: BinaryTracer,
    /// Log of the guest's library, JNI and system calls.
    pub calls: CallLog,
    pub syscall_interceptor: Option<SyscallInterceptor>,
    pub manual_stop: bool,
    /// 二期时间旅行 Hook 触发 `emu_stop()` 时置位，防止同一 PC 后续的 HLE/JNI Code Hook 二次执行
    pub(crate) tt_stopped_at_pc: bool,
    /// 脚本层启用后，可能触发 JS `JniHandler` 的 JNI 跳板槽位会在 Unicorn Hook 中暂停并交由外层循环在释放借用后分发（支持可重入 `emu.call` / `emu.load`）
    pub(crate) jni_defer_handler_slots: bool,
    /// 最近一次因延迟 JNI 分发而暂停的跳板地址
    pub(crate) pending_jni_slot: Option<u64>,
    /// Breakpoints of a live gdb session.
    pub(crate) gdb: crate::debug::live::BreakState,
}

impl EmuState {
    /// Holds the place of the real state while a CPU is being set up.
    fn empty(package_name: &str) -> Self {
        Self {
            mem: MemoryManager::new(0, 0),
            vfs: VirtualFs::new(package_name),
            trampolines: TrampolineTable::new(),
            jni: JniVm::default(),
            tracer: BinaryTracer::new_in_memory(0),
            calls: CallLog::default(),
            syscall_interceptor: None,
            manual_stop: false,
            tt_stopped_at_pc: false,
            jni_defer_handler_slots: false,
            pending_jni_slot: None,
            gdb: Default::default(),
        }
    }
}

/// Outcome of one bounded CPU execution slice (shared by single-thread and cooperative modes).
pub(super) enum SliceStop {
    Returned(u64),
    PendingJniSlot(u64),
    CoopYield(crate::os::coop::CoopYield),
    QuantumExpired(u64),
    /// A worker thread called `exit`, `abort` or the like.
    Exit {
        pc: u64,
        request: String,
    },
}

/// 单步推进 `AndroidEmulator::step_call_until_stop` 的返回状态
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CallStep {
    /// 目标函数执行完毕（到达 `RET_MAGIC_ADDR` 或触发 `manual_stop`），携带 `X0`
    Returned(u64),
    /// Unicorn 在可能触发 `JniHandler` 的 JNI 跳板槽位 `slot_addr` 处安全暂停，等待外层循环分发并从 `LR` 恢复执行
    PendingJniSlot(u64),
}

/// 消费 `TrampolineTable` 中最近一次 HLE 跳板产生的追踪事件并写入 `BinaryTracer`（供前置跳板 Hook 与延后 `attach` 分发共用）
pub(crate) fn flush_trampoline_hle_trace_events(uc: &mut Unicorn<'_, EmuState>) {
    let (evs, len) = uc.get_data_mut().trampolines.drain_hle_events();
    if len > 0 && uc.get_data().tracer.is_active() {
        let record_payload = uc.get_data().tracer.level() == TraceLevel::Full;
        for ev in evs.into_iter().take(len).flatten() {
            if record_payload
                && ev.kind == crate::tracer::ExtKind::HleMemcpy
                && ev.dst != 0
                && ev.len > 0
            {
                let mut copy_buf = [0u8; crate::tracer::MAX_HLE_MEM_WRITE_PAYLOAD_BYTES];
                let n = (ev.len as usize).min(crate::tracer::MAX_HLE_MEM_WRITE_PAYLOAD_BYTES);
                let copy_len = if uc.mem_read(ev.dst, &mut copy_buf[..n]).is_ok() {
                    n
                } else {
                    0
                };
                let tracer = &mut uc.get_data_mut().tracer;
                tracer.record_hle_event(ev);
                if copy_len > 0 {
                    tracer.record_mem_write_slice(ev.dst, &copy_buf[..copy_len], ev.caller_pc);
                }
            } else {
                let tracer = &mut uc.get_data_mut().tracer;
                tracer.record_hle_event(ev);
                if record_payload
                    && ev.kind == crate::tracer::ExtKind::HleMemset
                    && ev.dst != 0
                    && ev.len > 0
                {
                    tracer.record_mem_fill_bytes(
                        ev.dst,
                        ev.subop_or_byte,
                        ev.len as usize,
                        ev.caller_pc,
                    );
                }
            }
        }
    }
}

fn attach_builtin_code_hooks(uc: &mut Unicorn<'static, EmuState>) -> EmuResult<(UcHookId, UcHookId)> {
    let tramp_id = uc.add_code_hook(
        TRAMPOLINE_BASE,
        TRAMPOLINE_BASE + TRAMPOLINE_SIZE,
        |uc, addr, _size| {
            if uc.get_data().tt_stopped_at_pc {
                return;
            }
            if calllog::dispatch_trampoline(uc, addr) {
                flush_trampoline_hle_trace_events(uc);
            }
        },
    )?;
    let jni_id = uc.add_code_hook(
        JNI_TRAMPOLINE_BASE,
        JNI_TRAMPOLINE_BASE + JNI_TRAMPOLINE_SIZE,
        |uc, addr, _size| {
            if uc.get_data().tt_stopped_at_pc {
                return;
            }
            if uc.get_data().jni_defer_handler_slots
                && crate::jni::env::is_handler_jni_slot(addr)
            {
                uc.get_data_mut().pending_jni_slot = Some(addr);
                let _ = uc.emu_stop();
                return;
            }
            calllog::dispatch_jni(uc, addr);
        },
    )?;
    Ok((tramp_id, jni_id))
}

/// A Unicorn CPU for guests, still without memory.
fn new_unicorn(state: EmuState) -> EmuResult<Unicorn<'static, EmuState>> {
    let mut uc = Unicorn::new_with_data(Arch::ARM64, Mode::LITTLE_ENDIAN, state)?;
    // The default model, a Cortex-A72, lacks everything after ARMv8.0.
    uc.ctl_set_cpu_model(unicorn_engine::Arm64CpuModel::MAX as i32)?;
    Ok(uc)
}

/// The hooks a Unicorn CPU serves its guest with; those of the HLE and the JNI slots are returned.
fn attach_unicorn_hooks(uc: &mut Unicorn<'static, EmuState>) -> EmuResult<(UcHookId, UcHookId)> {
    crate::cpu::hook_system_registers(uc, |s: &mut EmuState| &mut s.vfs)?;
    attach_syscall_hook_with_interceptor(
        uc,
        |s| (&mut s.mem, &mut s.vfs),
        |uc, nr, args| {
            let custom = uc.get_data_mut().syscall_interceptor.take().and_then(|mut cb| {
                let res = cb(uc, nr, args);
                if uc.get_data().syscall_interceptor.is_none() {
                    uc.get_data_mut().syscall_interceptor = Some(cb);
                }
                res
            });
            if !uc.get_data().calls.is_active() {
                return custom;
            }
            let pc = uc.reg_read(RegisterARM64::PC).unwrap_or(0).wrapping_sub(4);
            Some(calllog::dispatch_svc(uc, nr, pc, |uc| match custom {
                Some(ret) => ret,
                None => handle_svc(uc, nr, *args, &mut |s: &mut EmuState| (&mut s.mem, &mut s.vfs)) as u64,
            }))
        },
    )?;
    let ids = attach_builtin_code_hooks(uc)?;
    // Memory of a mapping without any yet: give it some and go on.
    uc.add_mem_hook(unicorn_engine::unicorn_const::HookType::MEM_UNMAPPED, 1, 0, |uc, _, addr, size, _| {
        commit(uc, &mut |s: &mut EmuState| (&mut s.mem, &mut s.vfs), addr, size as u64)
    })?;
    Ok(ids)
}

/// 开箱即用的 Android ARM64 模拟器构建器
pub struct AndroidEmulatorBuilder {
    backend: BackendKind,
    package_name: String,
    heap_base: u64,
    heap_size: u64,
    sysroot_dirs: Vec<PathBuf>,
    enable_hle_accel: bool,
    jni_handler: Box<dyn JniHandler>,
    device_profile: Option<DeviceProfile>,
    initial_time_ns: Option<u64>,
    clock_step_ns: Option<u64>,
    realtime_offset_ns: Option<i64>,
    boot_time_ns: Option<u64>,
    use_real_clock: Option<bool>,
    trace_capacity: usize,
    trace_level: TraceLevel,
    auto_attach_trace: bool,
    thread_mode: Option<ThreadMode>,
    thread_budget: ThreadBudget,
}

impl Default for AndroidEmulatorBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl AndroidEmulatorBuilder {
    pub fn new() -> Self {
        Self {
            backend: BackendKind::Unicorn,
            package_name: "com.example.app".to_string(),
            heap_base: DEFAULT_HEAP_BASE,
            heap_size: DEFAULT_HEAP_SIZE,
            sysroot_dirs: Vec::new(),
            enable_hle_accel: true,
            jni_handler: Box::new(DefaultJniHandler),
            device_profile: None,
            initial_time_ns: None,
            clock_step_ns: None,
            realtime_offset_ns: None,
            boot_time_ns: None,
            use_real_clock: None,
            trace_capacity: 65_536,
            trace_level: TraceLevel::RegDelta,
            auto_attach_trace: false,
            thread_mode: None,
            thread_budget: ThreadBudget::default(),
        }
    }

    /// 指定底层 CPU 执行后端（默认 `BackendKind::Unicorn`，可选 `Dynarmic` / `Kvm` / `Hypervisor`）
    pub fn backend(mut self, kind: BackendKind) -> Self {
        self.backend = kind;
        self
    }

    /// 设置模拟进程包名（同步生效于 `/proc/self/cmdline` 与 `JniVm`）
    pub fn package_name(mut self, pkg: impl Into<String>) -> Self {
        self.package_name = pkg.into();
        self
    }

    /// 配置模拟堆基址与容量
    pub fn heap(mut self, base: u64, size: u64) -> Self {
        self.heap_base = base;
        self.heap_size = size;
        self
    }

    /// 添加 Android ARM64 Sysroot / `.so` 搜索目录（如 `/system/lib64`）
    pub fn add_search_path(mut self, dir: impl AsRef<Path>) -> Self {
        self.sysroot_dirs.push(dir.as_ref().to_path_buf());
        self
    }

    /// 是否启用高频 libc 热点函数原生 Rust HLE 加速（默认开启）
    pub fn hle_accel(mut self, enabled: bool) -> Self {
        self.enable_hle_accel = enabled;
        self
    }

    /// 注入自定义业务 `JniHandler`
    pub fn jni_handler(mut self, handler: Box<dyn JniHandler>) -> Self {
        self.jni_handler = handler;
        self
    }

    /// 配置模拟设备参数画像（自动同步系统属性、`/proc/*` 与 `uname`）
    pub fn device_profile(mut self, profile: DeviceProfile) -> Self {
        self.device_profile = Some(profile);
        self
    }

    /// 设置初始虚拟时间（Unix 纳秒），并切回确定性虚拟时钟模式
    pub fn time_nanos(mut self, unix_ns: u64) -> Self {
        self.initial_time_ns = Some(unix_ns);
        self.use_real_clock = Some(false);
        self
    }

    /// 设置初始虚拟时间（Unix 秒），并切回确定性虚拟时钟模式
    pub fn time_secs(self, unix_secs: u64) -> Self {
        self.time_nanos(unix_secs.saturating_mul(1_000_000_000))
    }

    /// 设置确定性虚拟时钟每次读取的纳秒步进（`0` 为冻结精确时间，`1` 为每读 +1ns，默认 `1_000_000`）
    pub fn clock_step_nanos(mut self, step_ns: u64) -> Self {
        self.clock_step_ns = Some(step_ns);
        self
    }

    /// 设置 `CLOCK_REALTIME` 相对单调时钟的有符号纳秒偏移
    pub fn realtime_offset_nanos(mut self, offset_ns: i64) -> Self {
        self.realtime_offset_ns = Some(offset_ns);
        self
    }

    /// 单独设置虚拟开机时间戳（Unix 纳秒）
    pub fn boot_time_nanos(mut self, boot_ns: u64) -> Self {
        self.boot_time_ns = Some(boot_ns);
        self
    }

    /// 切换是否使用宿主机真实纳秒时钟
    pub fn use_real_clock(mut self, enabled: bool) -> Self {
        self.use_real_clock = Some(enabled);
        if enabled {
            self.initial_time_ns = None;
        }
        self
    }

    /// 启用内存模式 Trace（指定预分配条数与分层级别）
    pub fn with_memory_trace(mut self, capacity: usize, level: TraceLevel) -> Self {
        self.trace_capacity = capacity;
        self.trace_level = level;
        self.auto_attach_trace = true;
        self
    }

    /// 构建并初始化完整的 `AndroidEmulator` 实例
    /// When created guest threads run (default: [`crate::os::threads::default_thread_mode`],
    /// i.e. CLI `--threads` / `RUNIDBG_THREADS` / built-in default).
    pub fn thread_mode(mut self, mode: ThreadMode) -> Self {
        self.thread_mode = Some(mode);
        self
    }

    /// Budget for threads run at safe points.
    pub fn thread_budget(mut self, budget: ThreadBudget) -> Self {
        self.thread_budget = budget;
        self
    }

    pub fn build(mut self) -> EmuResult<AndroidEmulator> {
        let is_auto = self.backend == BackendKind::Auto;
        if is_auto {
            self.backend = match cfg!(all(feature = "dynarmic", target_os = "linux", target_arch = "x86_64")) {
                true if !self.auto_attach_trace => BackendKind::Dynarmic,
                _ => BackendKind::Unicorn,
            };
        }
        if self.auto_attach_trace && !self.backend.supports_trace() {
            return Err(EmuError::Backend(format!(
                "当前后端 `{}` 仅支持仿真模式，不支持 Trace 模式（Trace 仅支持 `unicorn` 后端）",
                self.backend
            )));
        }
        let mut mem = MemoryManager::new(self.heap_base, self.heap_size);
        let mut vfs = VirtualFs::new(&self.package_name);
        let mut trampolines = TrampolineTable::new();
        let mut jni = JniVm::new(self.jni_handler).with_package_name(&self.package_name);
        jni.diag = vfs.diag().clone();
        jni.breadcrumbs = vfs.breadcrumbs().clone();
        // Captured before the profile is consumed below; pins the synthetic libart.so OAT version.
        let oat_version = self.device_profile.as_ref().and_then(|p| p.oat_version());
        if let Some(profile) = self.device_profile {
            vfs.apply_device_profile(profile.clone());
            jni.set_device_profile(profile);
        }
        if let Some(real) = self.use_real_clock {
            vfs.set_use_real_clock(real);
        }
        if let Some(ns) = self.initial_time_ns {
            vfs.set_clock_nanos(ns);
        }
        if let Some(step) = self.clock_step_ns {
            vfs.set_clock_step_nanos(step);
        }
        if let Some(off) = self.realtime_offset_ns {
            vfs.set_realtime_offset_nanos(off);
        }
        if let Some(boot_ns) = self.boot_time_ns {
            vfs.set_boot_clock_nanos(boot_ns);
        }
        let tracer = BinaryTracer::new_in_memory_with_level(self.trace_capacity, self.trace_level);

        // Only a copy of a system directory belongs into the file system; other directories hold
        // the libraries of the app.
        for dir in &self.sysroot_dirs {
            if let Some(point) = ["/system/lib64", "/system"].iter().find(|p| dir.ends_with(&p[1..])) {
                vfs.mount_readonly(*point, dir);
            }
        }

        let placeholder = EmuState::empty(&self.package_name);
        let mut engine: CpuEngine<EmuState> = match self.backend {
            BackendKind::Unicorn | BackendKind::Auto => CpuEngine::Unicorn(new_unicorn(placeholder)?),
            BackendKind::Dynarmic => {
                #[cfg(feature = "dynarmic")]
                {
                    CpuEngine::Dynarmic(Box::new(ExternalBackend::new(
                        DynarmicCpu::new()?,
                        placeholder,
                    )))
                }
                #[cfg(not(feature = "dynarmic"))]
                {
                    return Err(EmuError::Backend(
                        "当前构建未启用 `dynarmic` feature".to_string(),
                    ));
                }
            }
            BackendKind::Kvm => {
                #[cfg(all(feature = "kvm", target_os = "linux"))]
                {
                    CpuEngine::Kvm(Box::new(ExternalBackend::new(KvmCpu::new()?, placeholder)))
                }
                #[cfg(not(all(feature = "kvm", target_os = "linux")))]
                {
                    #[cfg(not(target_os = "linux"))]
                    return Err(EmuError::Backend(format!(
                        "KVM 后端仅在 Linux 平台编译与支持（当前平台已编译后端: {}）",
                        BackendKind::compiled_names()
                    )));
                    #[cfg(target_os = "linux")]
                    return Err(EmuError::Backend("当前构建未启用 `kvm` feature".to_string()));
                }
            }
            BackendKind::Hypervisor => {
                #[cfg(all(feature = "hypervisor", target_os = "macos"))]
                {
                    CpuEngine::Hypervisor(Box::new(ExternalBackend::new(
                        HypervisorCpu::new()?,
                        placeholder,
                    )))
                }
                #[cfg(not(all(feature = "hypervisor", target_os = "macos")))]
                {
                    #[cfg(not(target_os = "macos"))]
                    return Err(EmuError::Backend(format!(
                        "Hypervisor.framework 后端仅在 macOS 平台编译与支持（当前平台已编译后端: {}）",
                        BackendKind::compiled_names()
                    )));
                    #[cfg(target_os = "macos")]
                    return Err(EmuError::Backend(
                        "当前构建未启用 `hypervisor` feature".to_string(),
                    ));
                }
            }
        };

        // 1. 初始化堆、CPU(NEON + TLS)、HLE 跳板区、JNI 虚函数表与系统库 ELF64 桩镜像
        mem.init_heap(&mut engine)?;
        let mut cpu = CpuContext::init(&mut engine, &mut mem)?;
        cpu.stack_top = crate::loader::process_image::first_frame();
        engine.reg_write(RegisterARM64::SP, cpu.stack_top)?;
        trampolines.errno_addr = cpu.errno_addr;
        crate::loader::pthread::name_main_thread(&mut engine, vfs.pid);
        trampolines.init(&mut engine, &mut mem)?;
        jni.init(&mut engine, &mut mem)?;
        crate::loader::sys_stubs::install_system_stub_elfs(
            &mut engine,
            &mut mem,
            &mut trampolines,
            &mut vfs,
            &self.sysroot_dirs,
            oat_version,
        )?;

        // 2. 注入完整状态到后端 UserData
        let state = engine.get_data_mut();
        state.mem = mem;
        state.vfs = vfs;
        state.trampolines = trampolines;
        state.jni = jni;
        state.tracer = tracer;
        state.syscall_interceptor = None;
        state.manual_stop = false;
        state.tt_stopped_at_pc = false;

        #[cfg(feature = "dynarmic")]
        if let CpuEngine::Dynarmic(ext) = &mut engine {
            let data: *mut EmuState = &mut *ext.data;
            // SAFETY: the box with the data lives as long as the CPU beside it, and the CPU asks only
            // while it runs guest code.
            if is_auto {
                ext.cpu.allow_hand_over();
            }
            ext.cpu.set_sysreg_reader(Box::new(move |reg| unsafe { &mut *data }.vfs.read_sysreg(reg)));
        }

        // 3. Unicorn 后端挂载 Syscall / HLE / JNI Hook；非 Unicorn 后端通过 SVC #imm16 统一外部循环分派
        let (trampoline_hook_id, jni_hook_id) = match engine.as_unicorn_mut() {
            Some(uc) => attach_unicorn_hooks(uc).map(|(t, j)| (Some(t), Some(j)))?,
            None => (None, None),
        };

        let mut linker = DynamicLinker::new(self.enable_hle_accel);
        for dir in &self.sysroot_dirs {
            linker.add_search_path(dir);
        }
        // A guest `dlopen` of a library not loaded yet searches the same directories.
        engine
            .get_data_mut()
            .trampolines
            .dlopen_search_paths
            .extend(self.sysroot_dirs.iter().cloned());

        let mut emu = AndroidEmulator {
            engine,
            cpu,
            linker,
            is_auto,
            trampoline_hook_id,
            jni_hook_id,
            trace_code_hook: None,
            trace_mem_hook: None,
            tt_recorder: None,
            exec_timeout_us: 0,
            max_instructions: 0,
            last_crash: None,
            threads: thread_run::ThreadRunState::new(
                self.thread_mode
                    .unwrap_or_else(|| default_thread_mode_for(self.backend)),
                self.thread_budget,
            ),
            gdb: None,
        };
        let mode = emu.threads.mode;
        emu.set_thread_mode(mode);

        if self.auto_attach_trace {
            emu.attach_tracer(0, u64::MAX)?;
        }

        Ok(emu)
    }
}

/// 统一高层 Android ARM64 模拟器门面
///
/// 封装了多执行后端（Unicorn / Dynarmic / KVM / Hypervisor）、MMU、Overlay VFS、动态链接器、
/// HLE 跳板、JNI 桥接与 Trace 引擎，提供开箱即用的 `.so` 加载、`JNI_OnLoad` 引导、函数调用与快照回放接口。
pub struct AndroidEmulator {
    engine: CpuEngine<EmuState>,
    cpu: CpuContext,
    linker: DynamicLinker,
    /// Built as [`BackendKind::Auto`]: may move from Dynarmic to Unicorn.
    is_auto: bool,
    trampoline_hook_id: Option<UcHookId>,
    jni_hook_id: Option<UcHookId>,
    trace_code_hook: Option<UcHookId>,
    trace_mem_hook: Option<UcHookId>,
    tt_recorder: Option<crate::timetravel::ActiveTimeTravelRecorder>,
    exec_timeout_us: u64,
    max_instructions: usize,
    last_crash: Option<CrashReport>,
    /// Safe-point guest thread execution state (see [`crate::os::threads`]).
    threads: thread_run::ThreadRunState,
    /// gdb on the running emulator (`emu.gdb.listen`).
    pub(crate) gdb: Option<Box<crate::debug::live::LiveGdb>>,
}

impl AndroidEmulator {
    /// Goes on with Unicorn, if this emulator was built as [`BackendKind::Auto`]. Memory, registers
    /// and the state of the process stay as they are. `true` if the backend is Unicorn now.
    ///
    /// Not for use while guest code runs, but fine between two steps of a call.
    pub fn use_unicorn(&mut self) -> EmuResult<bool> {
        if !self.is_auto || self.backend_kind() == BackendKind::Unicorn {
            return Ok(self.backend_kind() == BackendKind::Unicorn);
        }
        let regs = capture_generic_context(&self.engine)?;
        let mut uc = new_unicorn(EmuState::empty(""))?;
        CpuContext::enable_neon_fp_alone(&mut uc)?;

        #[cfg(feature = "dynarmic")]
        if let CpuEngine::Dynarmic(ext) = &self.engine {
            for (start, end, prot) in ext.cpu.regions() {
                uc.mem_map(start, end - start, prot)?;
                uc.mem_write(start, &ext.cpu.mem_read_as_vec(start, (end - start) as usize)?)?;
            }
        }

        let state = std::mem::replace(self.engine.get_data_mut(), EmuState::empty(""));
        *uc.get_data_mut() = state;
        let (trampolines, jni) = attach_unicorn_hooks(&mut uc)?;
        restore_generic_context(&mut uc, &regs)?;
        self.engine = CpuEngine::Unicorn(uc);
        (self.trampoline_hook_id, self.jni_hook_id) = (Some(trampolines), Some(jni));
        tracing::debug!(target: "runidbg::backend", "went on with unicorn at 0x{:x}", regs.pc);
        Ok(true)
    }

    /// 将内建 HLE/JNI 跳板 `UC_HOOK_CODE` 移至 Unicorn FIFO 链表尾部，确保时间旅行 Hook 严格先于跳板分派执行
    pub(crate) fn move_builtin_code_hooks_to_tail(&mut self) -> EmuResult<()> {
        let old_tramp = self.trampoline_hook_id.take();
        let old_jni = self.jni_hook_id.take();
        if let Some(uc) = self.engine.as_unicorn_mut() {
            if let Some(id) = old_tramp {
                let _ = uc.remove_hook(id);
            }
            if let Some(id) = old_jni {
                let _ = uc.remove_hook(id);
            }
            let (t_id, j_id) = attach_builtin_code_hooks(uc)?;
            self.trampoline_hook_id = Some(t_id);
            self.jni_hook_id = Some(j_id);
        }
        Ok(())
    }
    pub fn builder() -> AndroidEmulatorBuilder {
        AndroidEmulatorBuilder::new()
    }

    /// 从文件路径加载目标 `.so`（自动解析 `DT_NEEDED`、执行重定位与 `.init_array`）
    pub fn load_library(&mut self, path: impl AsRef<Path>) -> EmuResult<LoadedModule> {
        self.load_library_with_init(path, true)
    }

    /// 从文件路径加载目标 `.so`（可选是否立即执行 `.init_array`，便于在构造器运行前挂 Hook）
    pub fn load_library_with_init(
        &mut self,
        path: impl AsRef<Path>,
        run_init_array: bool,
    ) -> EmuResult<LoadedModule> {
        let path_ref = path.as_ref();
        let name = path_ref
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "target.so".to_string());
        let bytes = match std::fs::read(path_ref) {
            Ok(bytes) => bytes,
            // Not a host file: a path of the guest's file system, or of a library that is loaded
            // already and whose file the emulator never had (packers load their engine again by
            // its path on the device).
            Err(e) => {
                let guest = path_ref.to_string_lossy();
                if let Some(bytes) = self
                    .engine
                    .get_data()
                    .vfs
                    .read_overlay_or_rw(&guest)
                    .filter(|b| b.starts_with(b"\x7fELF"))
                {
                    return self.load_guest_library(&guest, &bytes, run_init_array);
                }
                return self.linker.get_module(&guest).cloned().ok_or(e.into());
            }
        };
        self.load_library_bytes(&name, &bytes, run_init_array)
    }

    /// Loads a library from its content and its path in the guest's file system.
    fn load_guest_library(
        &mut self,
        guest_path: &str,
        bytes: &[u8],
        run_init_array: bool,
    ) -> EmuResult<LoadedModule> {
        let name = guest_path.rsplit('/').next().unwrap_or(guest_path);
        self.expect_library(guest_path);
        let prev_loaded = self.linker.load_order().len();
        let module = self.load_library_bytes(name, bytes, false)?;
        self.set_module_guest_path(&module, guest_path);
        if run_init_array {
            let init_fns = self.init_functions_since(prev_loaded);
            for init_fn in init_fns {
                let _ = self.call_address(init_fn, &[]);
            }
        }
        Ok(module)
    }

    /// The constructors of the modules loaded after the first `prev_loaded`, dependencies first.
    fn init_functions_since(&self, prev_loaded: usize) -> Vec<u64> {
        self.linker.load_order()[prev_loaded..]
            .iter()
            .filter_map(|m| self.linker.get_module(m))
            .flat_map(|m| m.init_array.iter().copied())
            .filter(|&addr| addr != 0)
            .collect()
    }

    /// Announces the path on the device of the library that is loaded next, so that its mappings
    /// carry it from the start.
    pub fn expect_library(&mut self, guest_path: &str) {
        let path = self.engine.get_data().vfs.normalize_path(guest_path);
        let start = self.start_in_file(&path);
        self.linker.expect_library(path, start);
    }

    /// Where the library at `path` starts in the file that is mapped for it: not 0 for one that lies
    /// uncompressed in an APK.
    fn start_in_file(&self, path: &str) -> u64 {
        let Some((apk, entry)) = path.split_once("!/") else { return 0 };
        let apk = self.engine.get_data().vfs.read_overlay_or_rw(apk);
        apk.and_then(|zip| crate::loader::linker::stored_entry_offset(&zip, entry)).unwrap_or(0)
    }

    /// Records where `module` lies on the device (the path given to `System.load`), which decides
    /// whether a guest `dlopen` finds it by file name. The first path recorded wins.
    pub fn set_module_guest_path(&mut self, module: &LoadedModule, guest_path: &str) {
        let path = self.engine.get_data().vfs.normalize_path(guest_path);
        if let Some(old) = self.linker.set_module_guest_path(&module.name, &path) {
            let end = module.base_addr + module.image_size;
            let start = self.start_in_file(&path);
            let mem = &mut self.engine.get_data_mut().mem;
            mem.rename_file(module.base_addr, end, &old, crate::loader::linker::mapped_file(&path), start);
        }
        if let Some(id) = self.linker.module_identity(&module.name).cloned() {
            self.engine
                .get_data_mut()
                .trampolines
                .set_module_identity(module.base_addr, id);
        }
        self.sync_link_map();
    }

    /// Brings what lies in guest memory in line with the identity of the process after that changed:
    /// name and auxiliary vector on the initial stack, the mapping of `base.apk`.
    pub fn refresh_process_image(&mut self) -> EmuResult<()> {
        let mut mem = std::mem::replace(&mut self.engine.get_data_mut().mem, MemoryManager::new(0, 0));
        let vfs = &self.engine.get_data().vfs;
        let apk = vfs.apk_path().and_then(|p| Some((p.to_string(), vfs.read_overlay_or_rw(p)?.len() as u64)));
        if let Some((path, size)) = apk {
            mem.map_apk(&path, size);
        }
        let mut res = Ok(());
        if mem.page_perms(crate::loader::layout::VDSO_BASE).is_some() {
            let state = self.engine.get_data_mut();
            let mut table = std::mem::take(&mut state.trampolines);
            let vfs = std::mem::replace(&mut state.vfs, crate::os::VirtualFs::new(""));
            res = table.set_environment(&mut self.engine, &mut mem, &vfs).and_then(|()| {
                crate::loader::process_image::write_initial_stack(&mut self.engine, &mem, &vfs)
            });
            let state = self.engine.get_data_mut();
            (state.trampolines, state.vfs) = (table, vfs);
        }
        // libart.so of another build has another OAT version.
        let state = self.engine.get_data_mut();
        let libart = crate::loader::sys_stubs::libart_image(state.vfs.device_profile().oat_version());
        let content = state.trampolines.module_content(libart.base);
        if res.is_ok() && content.is_some_and(|c| c != libart.content) {
            let mut table = std::mem::take(&mut state.trampolines);
            res = crate::loader::sys_stubs::install_image(&mut self.engine, &mut mem, &mut table, libart);
            self.engine.get_data_mut().trampolines = table;
        }
        self.engine.get_data_mut().mem = mem;
        res
    }

    /// A library that is mapped also has a file: puts it there for those nobody provided.
    fn provide_library_files(&mut self, prev_loaded: usize, root: &LoadedModule, bytes: &[u8]) {
        for name in self.linker.load_order()[prev_loaded..].to_vec() {
            let path = self.linker.module_identity(&name).map(|id| id.shown_path.clone());
            let file = if name == root.name { Some(bytes) } else { self.linker.get_memory_library(&name) };
            let (Some(path), Some(file)) = (path.filter(|p| !p.contains("!/")), file) else { continue };
            let vfs = &mut self.engine.get_data_mut().vfs;
            if vfs.stat(&path, true).is_err() {
                vfs.add_overlay_file(path, file.to_vec());
            }
        }
    }

    /// Gives the pages of `[addr, addr + len)` memory that are mapped but do not have any yet, for a
    /// host that reads them directly.
    pub fn touch(&mut self, addr: u64, len: u64) {
        commit(&mut self.engine, &mut |s: &mut EmuState| (&mut s.mem, &mut s.vfs), addr, len);
    }

    /// Shows debuggers and `dl_iterate_phdr` the libraries that are loaded now.
    fn sync_link_map(&mut self) {
        let mut table = std::mem::take(&mut self.engine.get_data_mut().trampolines);
        let _ = crate::loader::process_image::sync_link_map(&mut self.engine, &mut table);
        self.engine.get_data_mut().trampolines = table;
    }

    /// 手动执行指定模块的 `DT_INIT` / `.init_array` 构造器（配合 `load_library_with_init(..., false)` 使用）
    pub fn run_module_init_array(&mut self, module: &LoadedModule) -> EmuResult<()> {
        for &init_fn in &module.init_array {
            if init_fn != 0 {
                let _ = self.call_address(init_fn, &[]);
            }
        }
        Ok(())
    }

    /// 从内存字节流加载目标 `.so`（可选是否立即执行 `.init_array`）
    pub fn load_library_bytes(
        &mut self,
        name: &str,
        bytes: &[u8],
        run_init_array: bool,
    ) -> EmuResult<LoadedModule> {
        if self.tt_recorder.is_some() {
            return Err(EmuError::Backend(
                "时间旅行录制进行中禁止调用 load_library（请在开始录制前完成 .so 加载）".to_string(),
            ));
        }
        let prev_loaded = self.linker.load_order().len();
        let vfs = &self.engine.get_data().vfs;
        let app_library_dir = vfs.native_lib_dir().map_or_else(
            || crate::loader::process_image::default_native_library_dir(&vfs.package_name),
            str::to_string,
        );
        self.linker.set_app_library_dir(app_library_dir);

        // 暂移 mem 与 trampolines 进行静态映射与重定位（避免同时借用 &mut engine 与 UserData）
        let mut mem = std::mem::replace(
            &mut self.engine.get_data_mut().mem,
            MemoryManager::new(0, 0),
        );
        let mut trampolines = std::mem::take(&mut self.engine.get_data_mut().trampolines);

        let load_res = self.linker.load_bytes(
            &mut self.engine,
            &mut mem,
            &self.cpu,
            &mut trampolines,
            bytes,
            name.to_string(),
            false,
            false,
        );

        // 归还 mem 与 trampolines，确保后续执行 .init_array 时 Syscall/HLE Hook 可正常访问
        self.engine.get_data_mut().mem = mem;
        self.engine.get_data_mut().trampolines = trampolines;

        let module = load_res?;

        // 将所有新加载模块元数据同步到 TrampolineTable（供 dlopen/dlsym/dladdr/dl_iterate_phdr 使用）
        {
            let new_mods: Vec<crate::loader::trampoline::DlModuleEntry> = self.linker.load_order()
                [prev_loaded..]
                .iter()
                .filter_map(|m| self.linker.get_module(m))
                .map(|m| crate::loader::trampoline::DlModuleEntry {
                    name: m.name.clone(),
                    base_addr: m.base_addr,
                    image_size: m.image_size,
                    phdr_addr: m.phdr_addr,
                    phnum: m.phnum,
                    symbols: m.symbols.clone(),
                })
                .collect();
            let tramp = &mut self.engine.get_data_mut().trampolines;
            for entry in new_mods {
                if let Some(id) = self.linker.module_identity(&entry.name) {
                    tramp.set_module_identity(entry.base_addr, id.clone());
                }
                tramp.register_loaded_module(entry);
            }
        }
        self.sync_link_map();
        self.provide_library_files(prev_loaded, &module, bytes);

        if run_init_array {
            // 按依赖拓扑顺序依次执行所有新加载模块（含 DT_NEEDED 依赖）的 .init_array
            let init_fns = self.init_functions_since(prev_loaded);
            for init_fn in init_fns {
                let _ = self.call_address(init_fn, &[]);
            }
        }

        Ok(module)
    }

    /// 若模块导出了 `JNI_OnLoad`，自动传入 `(JavaVM*, NULL)` 执行并返回 JNI 版本号
    pub fn call_jni_onload(&mut self, module: &LoadedModule) -> EmuResult<Option<i32>> {
        let Ok(addr) = module.find_symbol("JNI_OnLoad") else {
            return Ok(None);
        };
        let vm_ptr = self.engine.get_data().jni.java_vm_ptr();
        let ret = self.call_address(addr, &[vm_ptr, 0])?;
        Ok(Some(ret as i32))
    }

    /// 按导出符号名调用目标函数（最多 8 个寄存器参数 `X0..X7`），返回 `X0`
    pub fn call_symbol(
        &mut self,
        module: &LoadedModule,
        symbol: &str,
        args: &[u64],
    ) -> EmuResult<u64> {
        let addr = module.find_symbol(symbol)?;
        self.call_address(addr, args)
    }

    /// 调用通过 `RegisterNatives` 动态注册的 JNI 本地方法
    ///
    /// 自动在参数列表前拼装 `(JNIEnv*, jclass)`，`extra_args` 从 `X2` 开始传入。
    pub fn call_registered_native(
        &mut self,
        class_name: &str,
        method_name: &str,
        extra_args: &[u64],
    ) -> EmuResult<u64> {
        self.call_registered_native_with_this(class_name, method_name, None, extra_args)
    }

    /// 调用通过 `RegisterNatives` 动态注册的 JNI 本地方法，支持显式传入实例 `this`（`jobject`）
    ///
    /// - `this_obj = Some(obj)` 时，`X1` 传入 `obj`（用于实例方法 `GetObjectField(this, ...)`）；
    /// - `this_obj = None` 时，`X1` 传入 `FindClass(class_name)`（用于静态方法）。
    pub fn call_registered_native_with_this(
        &mut self,
        class_name: &str,
        method_name: &str,
        this_obj: Option<JObjectRef>,
        extra_args: &[u64],
    ) -> EmuResult<u64> {
        let fn_ptr = self
            .engine
            .get_data()
            .jni
            .find_registered_native(class_name, method_name)
            .map(|r| r.fn_ptr)
            .ok_or_else(|| {
                EmuError::SymbolNotFound(format!("{class_name}.{method_name} (RegisterNatives)"))
            })?;

        let env_ptr = self.engine.get_data().jni.jni_env_ptr();
        let second_arg = match this_obj {
            Some(obj) if !obj.is_null() => obj.0,
            _ => self
                .engine
                .get_data_mut()
                .jni
                .objects
                .find_or_create_class(class_name)
                .0,
        };

        let mut all_args = Vec::with_capacity(2 + extra_args.len());
        all_args.push(env_ptr);
        all_args.push(second_arg);
        all_args.extend_from_slice(extra_args);

        self.call_address(fn_ptr, &all_args)
    }

    /// 设置单次执行的硬超时（微秒，0 表示不限）与最大指令数（0 表示不限）
    pub fn set_execution_limits(&mut self, timeout_us: u64, max_instructions: usize) {
        self.exec_timeout_us = timeout_us;
        self.max_instructions = max_instructions;
    }

    /// 获取当前执行限制 `(timeout_us, max_instructions)`
    pub fn execution_limits(&self) -> (u64, usize) {
        (self.exec_timeout_us, self.max_instructions)
    }

    /// 主动请求中止当前执行（与超时强杀区分）
    pub fn request_stop(&mut self) -> EmuResult<()> {
        self.engine.get_data_mut().manual_stop = true;
        self.engine.stop()?;
        Ok(())
    }

    /// 获取最近一次 Guest 崩溃或超时的完整现场报告
    pub fn last_crash(&self) -> Option<&CrashReport> {
        self.last_crash.as_ref()
    }

    /// 获取最近外部事件环形缓冲（供 HLE/JNI/Syscall 写入前因轨迹）
    pub fn breadcrumbs(&self) -> &BreadcrumbRing {
        self.engine.get_data().vfs.breadcrumbs()
    }

    /// Loads the library a guest `dlopen` asked for (its `.init_array`, and `JNI_OnLoad` for a host
    /// library, run on the emulator's call stack, below the interrupted frame), restores the
    /// interrupted registers, and returns the caller's resume PC with the handle in `X0`
    /// (`0` and `dlerror` set when the load fails).
    fn service_pending_dlopen(&mut self, wanted: &PendingDlopen) -> EmuResult<u64> {
        if self.in_forked_child() {
            // The list of libraries is the parent's.
            self.engine
                .get_data_mut()
                .trampolines
                .set_last_dlerror("dlopen failed: not in a forked child".to_string());
            self.engine.reg_write(RegisterARM64::X0, 0)?;
            calllog::finish_dlopen(&mut self.engine);
            return self.engine.reg_read(RegisterARM64::LR);
        }
        let snap = CpuSnapshot::capture(&self.engine)?;
        let saved_cpu = self.cpu;
        let saved_timeout = (self.exec_timeout_us, self.max_instructions);
        // Run the nested load on a fresh stack window below the interrupted frame so the
        // caller's frame survives.
        let sp = self.engine.reg_read(RegisterARM64::SP)?;
        self.cpu.stack_top = (sp.saturating_sub(0x4000)) & !0xF;
        // Nested inside a running guest call: not a safe point for thread runs.
        self.threads.host_call_nesting += 1;
        let result = match wanted {
            PendingDlopen::Host(host) => self.load_library(host).inspect(|module| {
                let _ = self.call_jni_onload(module);
            }),
            PendingDlopen::Guest { path, bytes } => self.load_guest_library(path, bytes, true),
        };
        self.threads.host_call_nesting -= 1;
        self.cpu = saved_cpu;
        (self.exec_timeout_us, self.max_instructions) = saved_timeout;
        snap.restore(&mut self.engine)?;
        {
            let st = self.engine.get_data_mut();
            st.manual_stop = false;
            st.tt_stopped_at_pc = false;
        }
        let handle = match result {
            Ok(module) => self
                .engine
                .get_data()
                .trampolines
                .dlopen_handle_of(&module.name)
                .unwrap_or(0),
            Err(e) => {
                let path = match wanted {
                    PendingDlopen::Host(host) => host.display().to_string(),
                    PendingDlopen::Guest { path, .. } => path.clone(),
                };
                self.engine
                    .get_data_mut()
                    .trampolines
                    .set_last_dlerror(format!("dlopen failed: \"{path}\": {e}"));
                0
            }
        };
        self.engine.reg_write(RegisterARM64::X0, handle)?;
        calllog::finish_dlopen(&mut self.engine);
        self.engine.reg_read(RegisterARM64::LR)
    }

    /// 启用或禁用延迟 JNI 处理器跳板分发（供脚本宿主在释放借用与 Unicorn 停机后安全支持可重入 `emu.call` / `emu.load`）
    pub fn enable_deferred_jni_slots(&mut self, enabled: bool) {
        self.engine.get_data_mut().jni_defer_handler_slots = enabled;
    }

    /// 映射目标 `.so`（含 `DT_NEEDED` 依赖）但不执行 `.init_array`，同时返回所有新增模块的初始化函数列表（供可重入脚本加载器逐个调度）
    pub fn load_library_collect_inits(
        &mut self,
        path: impl AsRef<Path>,
    ) -> EmuResult<(LoadedModule, Vec<u64>)> {
        let prev_loaded = self.linker.load_order().len();
        let module = self.load_library_with_init(path, false)?;
        let init_fns = self.init_functions_since(prev_loaded);
        Ok((module, init_fns))
    }

    /// 捕获当前 CPU 寄存器上下文与栈顶指针快照（供可重入嵌套调用保存外层现场）
    pub fn capture_reentrant_frame(&mut self) -> EmuResult<(CpuSnapshot, CpuContext, u64, usize)> {
        let snap = CpuSnapshot::capture(&self.engine)?;
        let saved_cpu = self.cpu;
        let saved_timeout = self.exec_timeout_us;
        let saved_max_insns = self.max_instructions;
        let sp = self.engine.reg_read(RegisterARM64::SP)?;
        let new_top = sp.saturating_sub(0x4000) & !0xF;
        if new_top < self.cpu.stack_base + 0x10000 {
            return Err(EmuError::Backend(
                "可重入调用栈空间不足（嵌套深度过大或 SP 异常）".to_string(),
            ));
        }
        self.threads.host_call_nesting += 1;
        self.cpu.stack_top = new_top;
        Ok((snap, saved_cpu, saved_timeout, saved_max_insns))
    }

    /// 恢复 `capture_reentrant_frame` 保存的外层 CPU 现场
    pub fn restore_reentrant_frame(
        &mut self,
        snap: CpuSnapshot,
        saved_cpu: CpuContext,
        saved_timeout: u64,
        saved_max_insns: usize,
    ) -> EmuResult<()> {
        self.threads.host_call_nesting = self.threads.host_call_nesting.saturating_sub(1);
        self.cpu = saved_cpu;
        self.exec_timeout_us = saved_timeout;
        self.max_instructions = saved_max_insns;
        snap.restore(&mut self.engine)?;
        let st = self.engine.get_data_mut();
        st.manual_stop = false;
        st.tt_stopped_at_pc = false;
        st.pending_jni_slot = None;
        Ok(())
    }

    /// 按完整 AAPCS64 约定准备一次函数调用（不立即启动执行，配合 [`Self::step_call_until_stop`] 使用）
    pub fn prepare_call_address_aapcs(
        &mut self,
        pc: u64,
        int_args: &[u64],
        fp_args: &[u64],
        stack_args: &[u64],
    ) -> EmuResult<()> {
        self.cpu
            .prepare_call_aapcs(&mut self.engine, int_args, fp_args, stack_args)?;
        {
            let st = self.engine.get_data_mut();
            st.manual_stop = false;
            st.tt_stopped_at_pc = false;
            st.pending_jni_slot = None;
            st.calls.entry = pc;
            if self.threads.mode == ThreadMode::Cooperative && self.threads.host_call_nesting == 0 {
                let pid = st.vfs.pid;
                let errno_addr = st.trampolines.errno_addr;
                st.vfs.tid = pid;
                st.vfs.coop.ensure_main_thread(
                    pid,
                    crate::loader::pthread::MAIN,
                    self.cpu.stack_base,
                    self.cpu.stack_top,
                    self.cpu.tls_base,
                    errno_addr,
                );
                st.vfs.coop.yield_req = None;
                st.vfs.coop.exit_req = None;
            }
        }
        self.last_crash = None;

        // 若处于时间旅行录制且已执行过先前调用，为本次新调用入口打边界关键帧（无缝支持多调用录制回放）
        if let Some(ref rec) = self.tt_recorder {
            if rec.recorded_insns() > 0 {
                self.engine.reg_write(RegisterARM64::PC, pc)?;
                rec.record_call_boundary(&self.engine, &self.cpu, &self.linker)?;
            }
        }
        Ok(())
    }

    /// 推进当前已准备好的调用直到到达 `RET_MAGIC_ADDR`、`manual_stop` 或触发延迟 JNI 处理器跳板。
    pub fn step_call_until_stop(&mut self, start_pc: u64) -> EmuResult<CallStep> {
        if self.threads.mode == ThreadMode::Cooperative
            && self.threads.active.is_none()
            && self.threads.host_call_nesting == 0
        {
            return self.step_coop_until_stop(start_pc);
        }
        match self.run_one_slice(
            start_pc,
            self.max_instructions,
            self.exec_timeout_us,
            false,
        )? {
            SliceStop::Returned(x0) => Ok(CallStep::Returned(x0)),
            SliceStop::PendingJniSlot(slot) => Ok(CallStep::PendingJniSlot(slot)),
            SliceStop::CoopYield(_) | SliceStop::QuantumExpired(_) | SliceStop::Exit { .. } => {
                Ok(CallStep::Returned(self.engine.reg_read(RegisterARM64::X0)?))
            }
        }
    }

    /// Executes one bounded slice on the active CPU backend (Unicorn or Dynarmic/KVM/HVF, with
    /// live `auto` handover).
    pub(super) fn run_one_slice(
        &mut self,
        mut start_pc: u64,
        slice_insns: usize,
        slice_timeout_us: u64,
        slice_is_quantum: bool,
    ) -> EmuResult<SliceStop> {
        if self.engine.uses_svc_trampolines() {
            match self.run_external_trap_loop(
                start_pc,
                slice_insns,
                slice_timeout_us,
                slice_is_quantum,
            )? {
                Some(step) => return Ok(step),
                None => start_pc = self.engine.reg_read(RegisterARM64::PC)?,
            }
        }

        let slice_deadline =
            (slice_timeout_us > 0).then(|| Instant::now() + Duration::from_micros(slice_timeout_us));

        let exec_res = loop {
            let res = if let Some(mut gdb) = self.gdb.take() {
                let res = gdb.run(self, start_pc, slice_timeout_us, slice_insns);
                self.gdb = Some(gdb);
                res
            } else {
                let uc = self.engine.as_unicorn_mut().expect("Unicorn backend");
                uc.emu_start(start_pc, RET_MAGIC_ADDR, slice_timeout_us, slice_insns)
            };
            // A guest `dlopen` of a library not loaded yet stopped the run: load it here (outside the
            // hook, with this call's registers saved), then resume the caller with the handle.
            let pending_dlopen = self.engine.get_data_mut().trampolines.pending_dlopen.take();
            if let (Ok(()), Some(wanted)) = (&res, pending_dlopen) {
                start_pc = self.service_pending_dlopen(&wanted)?;
                continue;
            }
            if res.is_ok() {
                if let Some(pc) = self.after_fork()? {
                    start_pc = pc;
                    continue;
                }
            }
            let pending_jni = self.engine.get_data_mut().pending_jni_slot.take();
            if let (Ok(()), Some(slot_addr)) = (&res, pending_jni) {
                return Ok(SliceStop::PendingJniSlot(slot_addr));
            }
            self.check_killed()?;
            if let Ok(()) = &res {
                if let Some(y) = self.engine.get_data_mut().vfs.coop.yield_req.take() {
                    return Ok(SliceStop::CoopYield(y));
                }
            }
            break res;
        };
        if let Err(uc_err) = exec_res {
            if let Some(ref rec) = self.tt_recorder {
                rec.on_guest_crash();
            }
            let report = CrashReport::capture(
                &self.engine,
                &self.linker,
                &self.engine.get_data().mem,
                self.engine.get_data().vfs.breadcrumbs(),
                format!("Unicorn({uc_err:?})"),
            );
            if self.threads.active.is_none()
                && !self.in_forked_child()
                && (self.threads.mode != ThreadMode::Cooperative
                    || self.engine.get_data().vfs.tid == self.engine.get_data().vfs.pid)
            {
                tracing::error!(
                    target: "runidbg::crash",
                    pc = format_args!("0x{:016x}", report.pc),
                    location = %report.pc_location,
                    reason = %report.reason,
                    "\n{report}"
                );
            }
            self.last_crash = Some(report.clone());
            return Err(EmuError::GuestCrash(Box::new(report)));
        }

        let end_pc = self.engine.reg_read(RegisterARM64::PC)?;
        let manual_stop = self.engine.get_data().manual_stop;
        if (slice_timeout_us > 0 || slice_insns > 0) && !manual_stop && end_pc != RET_MAGIC_ADDR {
            let timed_out_wall = slice_deadline.is_some_and(|dl| Instant::now() >= dl);
            if slice_is_quantum && slice_insns > 0 && !timed_out_wall {
                return Ok(SliceStop::QuantumExpired(end_pc));
            }
            let report = CrashReport::capture(
                &self.engine,
                &self.linker,
                &self.engine.get_data().mem,
                self.engine.get_data().vfs.breadcrumbs(),
                format!(
                    "ExecutionTimeout(timeout_us={}, max_instructions={})",
                    slice_timeout_us, slice_insns
                ),
            );
            if self.threads.active.is_none()
                && !self.in_forked_child()
                && (self.threads.mode != ThreadMode::Cooperative
                    || self.engine.get_data().vfs.tid == self.engine.get_data().vfs.pid)
            {
                tracing::warn!(
                    target: "runidbg::crash",
                    pc = format_args!("0x{:016x}", report.pc),
                    location = %report.pc_location,
                    reason = %report.reason,
                    "\n{report}"
                );
            }
            self.last_crash = Some(report);
            return Err(EmuError::ExecutionTimeout {
                pc: end_pc,
                timeout_us: slice_timeout_us,
                max_instructions: slice_insns,
            });
        }
        Ok(SliceStop::Returned(self.engine.reg_read(RegisterARM64::X0)?))
    }

    /// Reports the end of the process by the kernel, if a signal killed it.
    fn check_killed(&mut self) -> EmuResult<()> {
        let Some(reason) = self.engine.get_data_mut().vfs.process.fatal.take() else {
            return Ok(());
        };
        let data = self.engine.get_data();
        let report =
            CrashReport::capture(&self.engine, &self.linker, &data.mem, data.vfs.breadcrumbs(), reason);
        self.last_crash = Some(report.clone());
        Err(EmuError::GuestCrash(Box::new(report)))
    }

    /// 按完整 AAPCS64 约定调用指定地址，返回 `(X0, D0)`
    pub fn call_address_aapcs(
        &mut self,
        pc: u64,
        int_args: &[u64],
        fp_args: &[u64],
        stack_args: &[u64],
    ) -> EmuResult<(u64, u64)> {
        self.prepare_call_address_aapcs(pc, int_args, fp_args, stack_args)?;
        let mut start_pc = pc;
        loop {
            match self.step_call_until_stop(start_pc)? {
                CallStep::Returned(x0) => {
                    let d0 = self.engine.reg_read(RegisterARM64::D0).unwrap_or(0);
                    // Safe point: a top-level host call returned; run pending guest threads
                    // (registers are restored afterwards, so X0/D0 stay intact).
                    self.run_safe_point_threads();
                    return Ok((x0, d0));
                }
                CallStep::PendingJniSlot(slot_addr) => {
                    calllog::dispatch_jni(&mut self.engine, slot_addr);
                    start_pc = self.engine.reg_read(RegisterARM64::LR)?;
                }
            }
        }
    }

    /// 调用任意指定地址的函数（重置 `LR = RET_MAGIC_ADDR`），返回 `X0`
    pub fn call_address(&mut self, pc: u64, args: &[u64]) -> EmuResult<u64> {
        let (reg_args, stack_args) = if args.len() > 8 {
            (&args[..8], &args[8..])
        } else {
            (args, &[][..])
        };
        let (x0, _) = self.call_address_aapcs(pc, reg_args, &[], stack_args)?;
        Ok(x0)
    }

    /// 非 Unicorn 后端（Dynarmic / KVM / Hypervisor）统一的 `SVC #imm16` 外部调度循环
    ///
    /// `None`: the call goes on at `PC` with Unicorn.
    fn run_external_trap_loop(
        &mut self,
        start_pc: u64,
        slice_insns: usize,
        slice_timeout_us: u64,
        slice_is_quantum: bool,
    ) -> EmuResult<Option<SliceStop>> {
        let mut cur_pc = start_pc;
        let mut instructions = slice_insns;
        let deadline = if slice_timeout_us > 0 {
            Some(Instant::now() + Duration::from_micros(slice_timeout_us))
        } else {
            None
        };

        loop {
            let remaining_us = match deadline {
                Some(dl) => {
                    let now = Instant::now();
                    if now >= dl {
                        let pc = self.engine.reg_read(RegisterARM64::PC).unwrap_or(cur_pc);
                        let report = CrashReport::capture(
                            &self.engine,
                            &self.linker,
                            &self.engine.get_data().mem,
                            self.engine.get_data().vfs.breadcrumbs(),
                            format!(
                                "ExecutionTimeout(timeout_us={}, max_instructions={})",
                                slice_timeout_us, slice_insns
                            ),
                        );
                        self.last_crash = Some(report);
                        return Err(EmuError::ExecutionTimeout {
                            pc,
                            timeout_us: slice_timeout_us,
                            max_instructions: slice_insns,
                        });
                    }
                    dl.duration_since(now).as_micros().max(1) as u64
                }
                None => 0,
            };

            let mut stop = self.engine.run_external_step(cur_pc, remaining_us, instructions)?;
            // The limit is for all of the call.
            if let (true, Some(left)) = (instructions > 0, self.engine.instructions_left()) {
                instructions = left;
                if let (0, RunStopReason::Svc { imm, next_pc }) = (left, &stop) {
                    if *imm != SVC_IMM_RET_MAGIC {
                        // The call has not run yet: a thread that goes on later makes it then.
                        stop = RunStopReason::Timeout { pc: next_pc.wrapping_sub(4) };
                    }
                }
            }
            match stop {
                RunStopReason::Svc { imm, next_pc } => match imm {
                    SVC_IMM_RET_MAGIC => {
                        // Where a call that returned ends on Unicorn; an abandoned one ends elsewhere.
                        self.engine.reg_write(RegisterARM64::PC, RET_MAGIC_ADDR)?;
                        return Ok(Some(SliceStop::Returned(self.engine.reg_read(RegisterARM64::X0)?)));
                    }
                    SVC_IMM_HLE_BY_INDEX => {
                        // Synthetic system-library function body: continue at the HLE trampoline
                        // slot `X16`, whose `svc #0x1001` then dispatches and returns to LR.
                        let idx = self.engine.reg_read(RegisterARM64::X16)?;
                        cur_pc = TRAMPOLINE_BASE.wrapping_add(idx.wrapping_mul(4));
                    }
                    SVC_IMM_SYSCALL => {
                        // A synthetic libc syscall-wrapper's in-image `svc #0` dispatches to its
                        // HLE slot (identical result to the dispatcher body), returning to the
                        // untouched LR. `svc #0` anywhere else is a real Linux syscall (so a
                        // copied/relocated wrapper executes faithfully).
                        let svc_addr = next_pc.wrapping_sub(4);
                        if let Some(idx) = self.engine.get_data().mem.stub_svc_slot(svc_addr) {
                            cur_pc = TRAMPOLINE_BASE.wrapping_add(idx.wrapping_mul(4));
                            continue;
                        }
                        let nr = self.engine.reg_read(RegisterARM64::X8)?;
                        let args = [
                            self.engine.reg_read(RegisterARM64::X0)?,
                            self.engine.reg_read(RegisterARM64::X1)?,
                            self.engine.reg_read(RegisterARM64::X2)?,
                            self.engine.reg_read(RegisterARM64::X3)?,
                            self.engine.reg_read(RegisterARM64::X4)?,
                            self.engine.reg_read(RegisterARM64::X5)?,
                        ];
                        self.engine.reg_write(RegisterARM64::PC, next_pc)?;
                        let ret = calllog::dispatch_svc(&mut self.engine, nr, svc_addr, |uc| {
                            handle_svc(uc, nr, args, &mut |s: &mut EmuState| {
                                (&mut s.mem, &mut s.vfs)
                            }) as u64
                        });
                        self.engine.reg_write(RegisterARM64::X0, ret)?;
                        self.check_killed()?;
                        if let Some(pc) = self.after_fork()? {
                            if !self.engine.uses_svc_trampolines() {
                                // The child needed Unicorn.
                                return Ok(None);
                            }
                            cur_pc = pc;
                            continue;
                        }
                        if let Some(y) = self.engine.get_data_mut().vfs.coop.yield_req.take() {
                            return Ok(Some(SliceStop::CoopYield(y)));
                        }
                        if self.engine.get_data().manual_stop || self.engine.is_stop_requested() {
                            return Ok(Some(SliceStop::Returned(self.engine.reg_read(RegisterARM64::X0)?)));
                        }
                        // A signal, or the return from one, goes on elsewhere.
                        cur_pc = self.engine.reg_read(RegisterARM64::PC)?;
                    }
                    SVC_IMM_THREAD_END => {
                        end_joined_thread(&mut self.engine, &mut |s: &mut EmuState| {
                            (&mut s.mem, &mut s.vfs)
                        });
                        cur_pc = next_pc;
                    }
                    SVC_IMM_HLE_TRAMPOLINE => {
                        let slot_addr = next_pc.wrapping_sub(4);
                        // 将 PC 置于槽位地址，以便检测 HLE 是否显式重定向了 PC
                        // （如 pthread_once / pthread_join / longjmp / dl_iterate_phdr / __system_property_read_callback）
                        self.engine.reg_write(RegisterARM64::PC, slot_addr)?;
                        calllog::dispatch_trampoline(&mut self.engine, slot_addr);
                        // 非 Unicorn 后端无 Trace Hook，立即清空 pending_hle_events 防止槽位累积
                        let _ = self.engine.get_data_mut().trampolines.drain_hle_events();
                        self.check_killed()?;
                        if let Some(pc) = self.after_fork()? {
                            if !self.engine.uses_svc_trampolines() {
                                // The child needed Unicorn.
                                return Ok(None);
                            }
                            cur_pc = pc;
                            continue;
                        }
                        if let Some(wanted) =
                            self.engine.get_data_mut().trampolines.pending_dlopen.take()
                        {
                            cur_pc = self.service_pending_dlopen(&wanted)?;
                            continue;
                        }
                        if let Some(y) = self.engine.get_data_mut().vfs.coop.yield_req.take() {
                            return Ok(Some(SliceStop::CoopYield(y)));
                        }
                        if self.engine.get_data().manual_stop || self.engine.is_stop_requested() {
                            return Ok(Some(SliceStop::Returned(self.engine.reg_read(RegisterARM64::X0)?)));
                        }
                        let pc_after = self.engine.reg_read(RegisterARM64::PC)?;
                        cur_pc = if pc_after != slot_addr && pc_after != next_pc {
                            pc_after
                        } else {
                            self.engine.reg_read(RegisterARM64::LR)?
                        };
                    }
                    SVC_IMM_JNI_TRAMPOLINE => {
                        let slot_addr = next_pc.wrapping_sub(4);
                        if self.engine.get_data().jni_defer_handler_slots
                            && crate::jni::env::is_handler_jni_slot(slot_addr)
                        {
                            self.engine.reg_write(RegisterARM64::PC, slot_addr)?;
                            return Ok(Some(SliceStop::PendingJniSlot(slot_addr)));
                        }
                        calllog::dispatch_jni(&mut self.engine, slot_addr);
                        if self.engine.get_data().manual_stop || self.engine.is_stop_requested() {
                            return Ok(Some(SliceStop::Returned(self.engine.reg_read(RegisterARM64::X0)?)));
                        }
                        cur_pc = self.engine.reg_read(RegisterARM64::LR)?;
                    }
                    other => {
                        let fault_pc = next_pc.wrapping_sub(4);
                        let _ = self.engine.reg_write(RegisterARM64::PC, fault_pc);
                        let report = CrashReport::capture(
                            &self.engine,
                            &self.linker,
                            &self.engine.get_data().mem,
                            self.engine.get_data().vfs.breadcrumbs(),
                            format!("UnknownSvc(imm=0x{other:04x})"),
                        );
                        self.last_crash = Some(report.clone());
                        return Err(EmuError::GuestCrash(Box::new(report)));
                    }
                },
                RunStopReason::MemoryFault { pc, addr, .. }
                    if commit(&mut self.engine, &mut |s| (&mut s.mem, &mut s.vfs), addr, 1) =>
                {
                    cur_pc = pc;
                }
                // Dynarmic reports a fetch from unmapped memory this way.
                RunStopReason::IllegalInstruction { pc, .. }
                    if commit(&mut self.engine, &mut |s| (&mut s.mem, &mut s.vfs), pc, 4) =>
                {
                    cur_pc = pc;
                }
                RunStopReason::MemoryFault { pc, detail, .. }
                | RunStopReason::IllegalInstruction { pc, detail } => {
                    let _ = self.engine.reg_write(RegisterARM64::PC, pc);
                    let report = CrashReport::capture(
                        &self.engine,
                        &self.linker,
                        &self.engine.get_data().mem,
                        self.engine.get_data().vfs.breadcrumbs(),
                        detail,
                    );
                    if self.threads.active.is_none()
                        && (self.threads.mode != ThreadMode::Cooperative
                            || self.engine.get_data().vfs.tid == self.engine.get_data().vfs.pid)
                    {
                        tracing::error!(
                            target: "runidbg::crash",
                            pc = format_args!("0x{:016x}", report.pc),
                            location = %report.pc_location,
                            reason = %report.reason,
                            "\n{report}"
                        );
                    }
                    self.last_crash = Some(report.clone());
                    return Err(EmuError::GuestCrash(Box::new(report)));
                }
                RunStopReason::Timeout { pc } => {
                    let _ = self.engine.reg_write(RegisterARM64::PC, pc);
                    let timed_out_wall = deadline.is_some_and(|dl| Instant::now() >= dl);
                    if slice_is_quantum && slice_insns > 0 && !timed_out_wall {
                        return Ok(Some(SliceStop::QuantumExpired(pc)));
                    }
                    let report = CrashReport::capture(
                        &self.engine,
                        &self.linker,
                        &self.engine.get_data().mem,
                        self.engine.get_data().vfs.breadcrumbs(),
                        format!(
                            "ExecutionTimeout(timeout_us={}, max_instructions={})",
                            slice_timeout_us, slice_insns
                        ),
                    );
                    self.last_crash = Some(report);
                    return Err(EmuError::ExecutionTimeout {
                        pc,
                        timeout_us: slice_timeout_us,
                        max_instructions: slice_insns,
                    });
                }
                RunStopReason::HandOver { pc } => {
                    self.engine.reg_write(RegisterARM64::PC, pc)?;
                    self.use_unicorn()?;
                    return Ok(None);
                }
                RunStopReason::Stopped => {
                    if let Some(y) = self.engine.get_data_mut().vfs.coop.yield_req.take() {
                        return Ok(Some(SliceStop::CoopYield(y)));
                    }
                    return Ok(Some(SliceStop::Returned(self.engine.reg_read(RegisterARM64::X0)?)));
                }
            }
        }
    }

    /// 注册一个内置 HLE 跳板符号并返回其可调用地址（适用于无 ELF 重定位的裸代码片段测试与定制 Harness）
    pub fn register_hle_builtin(
        &mut self,
        name: &str,
        action: crate::loader::trampoline::HleBuiltin,
    ) -> EmuResult<u64> {
        let mut mem = std::mem::replace(
            &mut self.engine.get_data_mut().mem,
            MemoryManager::new(0, 0),
        );
        let mut trampolines = std::mem::take(&mut self.engine.get_data_mut().trampolines);
        let res = trampolines.register(&mut self.engine, &mut mem, name, action);
        self.engine.get_data_mut().mem = mem;
        self.engine.get_data_mut().trampolines = trampolines;
        res
    }

    /// 挂载指令级（及 `Full` 模式下的内存级）Trace Hook（仅 Unicorn 后端支持）
    pub fn attach_tracer(&mut self, begin: u64, end: u64) -> EmuResult<()> {
        self.attach_tracer_with_active(begin, end, true)
    }

    fn attach_tracer_with_active(
        &mut self,
        begin: u64,
        end: u64,
        initial_active: bool,
    ) -> EmuResult<()> {
        if !self.use_unicorn()? {
            return Err(EmuError::Backend(format!(
                "当前后端 `{}` 仅支持仿真模式，不支持 Trace 模式（Trace 仅支持 `unicorn` 后端）",
                self.backend_kind()
            )));
        }
        let uc = self.engine.as_unicorn_mut().expect("Unicorn backend");
        let mods: Vec<crate::tracer::TraceModuleInfo> = self
            .linker
            .all_modules()
            .into_iter()
            .map(|m| crate::tracer::TraceModuleInfo {
                name: m.name,
                base: m.base_addr,
                size: m.image_size,
            })
            .collect();
        if !mods.is_empty() {
            let mut merged = uc.get_data().tracer.modules().to_vec();
            for m in mods {
                if !merged.iter().any(|e| e.base == m.base) {
                    merged.push(m);
                }
            }
            uc.get_data_mut().tracer.set_modules(merged);
        }
        if let Some(old_h) = self.trace_code_hook.take() {
            let _ = uc.remove_hook(old_h);
        }
        let h = crate::tracer::engine::attach_code_hook_with_active(
            uc,
            begin,
            end,
            initial_active,
            |s| &mut s.tracer,
        )?;
        self.trace_code_hook = Some(h);
        for name in self.linker.load_order() {
            if let Some(m) = self.linker.get_module(name) {
                let _ = uc.ctl_remove_cache(m.base_addr, m.base_addr.saturating_add(m.image_size));
            }
        }
        if uc.get_data().tracer.level() == TraceLevel::Full {
            if self.trace_mem_hook.is_none() {
                let mh = crate::tracer::engine::attach_mem_trace_hook_with_active(
                    uc,
                    0,
                    u64::MAX,
                    initial_active,
                    |s| &mut s.tracer,
                )?;
                self.trace_mem_hook = Some(mh);
            }
        } else if let Some(mh) = self.trace_mem_hook.take() {
            let _ = uc.remove_hook(mh);
        }
        Ok(())
    }

    /// 替换底层 Tracer（例如切换为双流 `memmap2` 落盘）并自动挂载 Hook（仅 Unicorn 后端支持）
    pub fn set_tracer(&mut self, tracer: BinaryTracer) -> EmuResult<()> {
        self.set_tracer_with_active(tracer, true)
    }

    /// 替换底层 Tracer、自动挂载 Hook 并设置初始录制开关状态（`initial_active = false` 表示以暂停态待命）
    pub fn set_tracer_with_active(
        &mut self,
        tracer: BinaryTracer,
        initial_active: bool,
    ) -> EmuResult<()> {
        if !self.use_unicorn()? {
            return Err(EmuError::Backend(format!(
                "当前后端 `{}` 仅支持仿真模式，不支持 Trace 模式（Trace 仅支持 `unicorn` 后端）",
                self.backend_kind()
            )));
        }
        // 先卸载并 finalize 旧 Tracer，防止重复挂载同一 mmap 文件时旧 Drop 截断新映射触发 SIGBUS
        self.detach_tracer()?;
        self.engine.get_data_mut().tracer = tracer;
        self.attach_tracer_with_active(0, u64::MAX, initial_active)
    }

    /// 暂停当前 Trace 录制（保留已录数据与 Hook，可随时 `resume_tracing()` 继续）
    pub fn pause_tracing(&mut self) {
        self.engine.get_data_mut().tracer.pause();
    }

    /// 恢复当前 Trace 录制（自动重置寄存器基线，不产生暂停期间假 delta）
    pub fn resume_tracing(&mut self) {
        self.engine.get_data_mut().tracer.resume();
    }

    /// 显式设置当前 Trace 录制开关
    pub fn set_tracing_active(&mut self, active: bool) {
        self.engine.get_data_mut().tracer.set_active(active);
    }

    /// 查询当前 Trace 是否处于录制开启状态
    pub fn is_tracing_active(&self) -> bool {
        self.engine.get_data().tracer.is_active()
    }

    /// 获取当前 Tracer 的无锁启停开关句柄（支持在回调或跨线程中实时开关录制）
    pub fn tracer_switch(&self) -> crate::tracer::TraceSwitch {
        self.engine.get_data().tracer.switch_handle()
    }

    /// 卸载 Trace Hook 并刷盘
    pub fn detach_tracer(&mut self) -> EmuResult<()> {
        if let Some(uc) = self.engine.as_unicorn_mut() {
            if let Some(h) = self.trace_code_hook.take() {
                let _ = uc.remove_hook(h);
            }
            if let Some(mh) = self.trace_mem_hook.take() {
                let _ = uc.remove_hook(mh);
            }
        }
        let mods: Vec<crate::tracer::TraceModuleInfo> = self
            .linker
            .all_modules()
            .into_iter()
            .map(|m| crate::tracer::TraceModuleInfo {
                name: m.name,
                base: m.base_addr,
                size: m.image_size,
            })
            .collect();
        let tracer = &mut self.engine.get_data_mut().tracer;
        if !mods.is_empty() {
            let mut merged = tracer.modules().to_vec();
            for m in mods {
                if !merged.iter().any(|e| e.base == m.base) {
                    merged.push(m);
                }
            }
            tracer.set_modules(merged);
        }
        tracer.set_active(false);
        tracer.finalize()
    }

    /// 捕获完整 CPU + 可写内存 + 模拟堆分配器 + JNI 引用表 + HLE 句柄表 + VFS FD 表快照（供批量回放或常驻重置）
    pub fn capture_snapshot(&self) -> EmuResult<EmuSnapshot> {
        let data = self.engine.get_data();
        EmuSnapshot::capture_full_with_trampolines(
            &self.engine,
            &data.mem,
            &data.jni,
            &data.trampolines,
            &data.vfs,
        )
    }

    /// 完整回滚至指定快照状态（同步恢复 CPU、可写内存、堆指针/空闲链表、JNI 引用表、HLE 句柄表与 VFS FD 表）
    pub fn restore_snapshot(&mut self, snapshot: &EmuSnapshot) -> EmuResult<()> {
        if self.tt_recorder.is_some() {
            return Err(EmuError::Backend(
                "时间旅行录制进行中禁止调用 restore_snapshot".to_string(),
            ));
        }
        snapshot.restore_full_with_trampolines(&mut self.engine, |d| {
            (&mut d.mem, &mut d.jni, &mut d.trampolines, &mut d.vfs)
        })
    }

    /// 捕获完整可持久化磁带状态（稀疏 4KB 非零页 + 通用 ARM64 寄存器 + 全子系统元数据）
    pub(crate) fn capture_tape_state(&self) -> EmuResult<TapeFullState> {
        let regs = capture_generic_context(&self.engine)?;
        let data = self.engine.get_data();
        let vmas = data.mem.regions().cloned().collect();
        let mut nonzero_pages = BTreeMap::new();
        let mut page_buf = [0u8; 4096];
        for &page_addr in data.mem.mapped_pages() {
            self.engine.mem_read(page_addr, &mut page_buf)?;
            if !is_zero_page(&page_buf) {
                nonzero_pages.insert(page_addr, page_buf);
            }
        }
        Ok(TapeFullState {
            regs,
            cpu_layout: self.cpu,
            vmas,
            heap: data.mem.heap_ref().clone(),
            brk_cursor: data.mem.brk_cursor(),
            mmap_cursor: data.mem.mmap_cursor(),
            host_scratch: Some(data.mem.host_scratch_ref().clone()),
            freeze_layout: Some(data.mem.is_layout_frozen()),
            nonzero_pages,
            linker: self.linker.export_tape_state(),
            trampolines: data.trampolines.export_tape_state(),
            jni: data.jni.export_tape_state(),
            vfs: data.vfs.export_tape_state(),
        })
    }

    /// 将物化后的磁带检查点完整应用到当前模拟器实例（自动按目标后端重写 HLE/JNI/RET 跳板并刷清缓存）
    pub(crate) fn apply_tape_state(&mut self, state: TapeFullState) -> EmuResult<()> {
        let target_vmas = state.vmas;
        let target_pages = state.nonzero_pages;
        let target_heap = state.heap;
        let brk_cursor = state.brk_cursor;
        let mmap_cursor = state.mmap_cursor;
        let target_host_scratch = state.host_scratch;
        let target_freeze_layout = state.freeze_layout;
        let regs = state.regs;
        let cpu_layout = state.cpu_layout;
        let linker_state = state.linker;
        let tramp_state = state.trampolines;
        let jni_state = state.jni;
        let vfs_state = state.vfs;

        // 1. 取出 EmuState 中需要与 self.engine 同时可变借用的子系统
        let (mut mem, mut trampolines, mut jni) = {
            let d = self.engine.get_data_mut();
            let mem = std::mem::replace(&mut d.mem, MemoryManager::new(0, 0));
            let trampolines = std::mem::take(&mut d.trampolines);
            let jni = std::mem::take(&mut d.jni);
            (mem, trampolines, jni)
        };

        // 2. 恢复全部 VMA、4KB 内存页镜像与堆分配器元数据
        let res = (|| -> EmuResult<()> {
            mem.restore_from_tape(
                &mut self.engine,
                &target_vmas,
                &target_pages,
                target_heap,
                brk_cursor,
                mmap_cursor,
                target_host_scratch,
                target_freeze_layout,
            )?;
            // 3. 跨后端跳板重写：RET_MAGIC + HLE 槽位 + JNI 槽位
            CpuContext::rewrite_ret_magic(&mut self.engine, &mem)?;
            trampolines.restore_tape_state_and_rewrite(&mut self.engine, &mem, tramp_state)?;
            jni.restore_tape_state_and_rewrite(&mut self.engine, &mem, jni_state)?;
            Ok(())
        })();

        // 4. 归还子系统；仅当上述步骤全部成功时才提交 VFS/Linker/CPU 状态，防止半失败状态撕裂
        {
            let d = self.engine.get_data_mut();
            d.mem = mem;
            d.trampolines = trampolines;
            d.jni = jni;
            if res.is_ok() {
                d.vfs.restore_tape_state(vfs_state);
                d.manual_stop = false;
            }
        }
        res?;

        self.linker.restore_tape_state(linker_state);
        self.cpu = cpu_layout;
        self.last_crash = None;

        // 5. 刷清指令缓存 / JIT 翻译块缓存（Unicorn 按区间刷 TB；非 Unicorn 一次全局刷清含独占监视器）
        if self.engine.uses_svc_trampolines() {
            let _ = self.engine.flush_cache(0, 0);
        } else {
            for vma in &target_vmas {
                let _ = self.engine.flush_cache(vma.start, vma.end);
            }
        }

        // 6. 恢复完整通用 ARM64 寄存器（含 TPIDR_EL0 / NZCV / FPCR / FPSR / X0..X30 / Q0..Q31）
        restore_generic_context(&mut self.engine, &regs)?;
        Ok(())
    }

    /// 创建并保存新的 `.rtape` 磁盘运行快照磁带（首个全量稀疏基线检查点）
    pub fn save_tape(
        &self,
        path: impl AsRef<Path>,
        label: impl Into<String>,
    ) -> EmuResult<TapeSummary> {
        let state = self.capture_tape_state()?;
        let label_str = label.into();
        let mut meta = TapeMeta::new(
            0,
            if label_str.is_empty() {
                "base".to_string()
            } else {
                label_str
            },
            self.backend_kind().as_str(),
        );
        meta.insn_count = self.tracer().stats.recorded_insns;
        let mut tape = Tape::from_base(meta, state);
        tape.save_file(path)
    }

    /// 向已有 `.rtape` 磁带追加一个 4KB 增量脏页检查点（若文件不存在或为空文件则自动创建基线磁带）
    pub fn append_tape_checkpoint(
        &self,
        path: impl AsRef<Path>,
        label: impl Into<String>,
    ) -> EmuResult<TapeCheckpointInfo> {
        let path = path.as_ref();
        let state = self.capture_tape_state()?;
        let label_str = label.into();
        let has_existing_tape = std::fs::metadata(path).map(|m| m.len() > 0).unwrap_or(false);
        let mut tape = if has_existing_tape {
            Tape::load_file(path)?
        } else {
            let mut meta = TapeMeta::new(
                0,
                if label_str.is_empty() {
                    "base".to_string()
                } else {
                    label_str
                },
                self.backend_kind().as_str(),
            );
            meta.insn_count = self.tracer().stats.recorded_insns;
            let mut t = Tape::from_base(meta, state);
            let summary = t.save_file(path)?;
            return Ok(summary.checkpoints.into_iter().next().unwrap());
        };
        let next_idx = tape.len() as u32;
        let final_label = if label_str.is_empty() {
            format!("cp_{next_idx}")
        } else {
            label_str
        };
        let mut meta = TapeMeta::new(next_idx, final_label, self.backend_kind().as_str());
        meta.insn_count = self.tracer().stats.recorded_insns;
        tape.push_delta(meta, state)?;
        let summary = tape.save_file(path)?;
        Ok(summary.checkpoints.into_iter().last().unwrap())
    }

    /// 将当前模拟器实例快进或倒带到内存磁带 `tape` 中的指定检查点（支持序号、书签名或 Latest）
    pub fn seek_tape(
        &mut self,
        tape: &Tape,
        selector: &TapeSelector,
    ) -> EmuResult<TapeCheckpointInfo> {
        if self.tt_recorder.is_some() {
            return Err(EmuError::Backend(
                "时间旅行录制进行中禁止调用 seek_tape".to_string(),
            ));
        }
        let (info, state) = tape.materialize(selector)?;
        self.apply_tape_state(state)?;
        Ok(info)
    }

    /// 从磁盘 `.rtape` 文件快进或倒带当前模拟器实例到指定检查点
    pub fn seek_tape_file(
        &mut self,
        path: impl AsRef<Path>,
        selector: &TapeSelector,
    ) -> EmuResult<TapeCheckpointInfo> {
        if self.tt_recorder.is_some() {
            return Err(EmuError::Backend(
                "时间旅行录制进行中禁止调用 seek_tape_file".to_string(),
            ));
        }
        let tape = Tape::load_file(path)?;
        self.seek_tape(&tape, selector)
    }

    /// 从磁盘 `.rtape` 磁带直接拉起一个新模拟器实例（支持跨后端无缝接力，默认恢复最新检查点）
    pub fn from_tape(
        path: impl AsRef<Path>,
        backend: BackendKind,
    ) -> EmuResult<(Self, TapeCheckpointInfo)> {
        Self::from_tape_with_builder(
            path,
            &TapeSelector::Latest,
            AndroidEmulatorBuilder::new().backend(backend),
        )
    }

    /// 使用自定义 Builder（可指定目标后端、`JniHandler` 等）从 `.rtape` 指定检查点拉起新实例
    pub fn from_tape_with_builder(
        path: impl AsRef<Path>,
        selector: &TapeSelector,
        builder: AndroidEmulatorBuilder,
    ) -> EmuResult<(Self, TapeCheckpointInfo)> {
        let tape = Tape::load_file(path)?;
        Self::from_loaded_tape_with_builder(&tape, selector, builder)
    }

    /// 从已加载到内存的 `Tape` 指定检查点拉起新实例（避免重复磁盘解析）
    pub fn from_loaded_tape_with_builder(
        tape: &Tape,
        selector: &TapeSelector,
        builder: AndroidEmulatorBuilder,
    ) -> EmuResult<(Self, TapeCheckpointInfo)> {
        let (info, state) = tape.materialize(selector)?;
        let mut emu = builder.build()?;
        emu.apply_tape_state(state)?;
        Ok((emu, info))
    }

    pub(crate) fn cpu_layout(&self) -> &CpuContext {
        &self.cpu
    }

    /// 开启二期时间旅行确定性录制（仅 Unicorn 后端支持；自动在首条指令捕获 BASE、周期打增量关键帧并记录外部时钟/JNI/宿主文件事件）
    pub fn start_time_travel_record(
        &mut self,
        config: crate::timetravel::RecordConfig,
    ) -> EmuResult<()> {
        if self.tt_recorder.is_some() {
            return Err(EmuError::Backend(
                "当前模拟器已在时间旅行录制中，请先调用 stop_time_travel_record 完成落盘".to_string(),
            ));
        }
        self.use_unicorn()?;
        let rec = crate::timetravel::ActiveTimeTravelRecorder::start(self, config)?;
        self.tt_recorder = Some(rec);
        Ok(())
    }

    /// 在活跃时间旅行录制会话中打一个命名书签，返回当前指令计数
    pub fn record_bookmark(&self, label: impl Into<String>) -> EmuResult<u64> {
        let rec = self.tt_recorder.as_ref().ok_or_else(|| {
            EmuError::Backend("当前未处于时间旅行录制状态".to_string())
        })?;
        Ok(rec.bookmark(label))
    }

    /// 查询当前是否处于时间旅行录制中
    pub fn is_time_travel_recording(&self) -> bool {
        self.tt_recorder.is_some()
    }

    /// 查询当前时间旅行录制已累计记录的指令数
    pub fn recorded_insns(&self) -> u64 {
        self.tt_recorder
            .as_ref()
            .map(crate::timetravel::ActiveTimeTravelRecorder::recorded_insns)
            .unwrap_or(0)
    }

    /// 结束时间旅行录制并将完整 `.rtape`（含周期增量关键帧与 `CHUNK_EVENT_LOG`）写入磁盘
    pub fn stop_time_travel_record(&mut self, path: impl AsRef<Path>) -> EmuResult<TapeSummary> {
        let rec = self.tt_recorder.take().ok_or_else(|| {
            EmuError::Backend("当前未处于时间旅行录制状态".to_string())
        })?;
        rec.refresh_linker(&self.linker.export_tape_state());
        rec.finish(self, path)
    }

    /// 便捷创建 `jstring`
    pub fn new_jstring(&mut self, s: impl Into<String>) -> JObjectRef {
        self.engine.get_data_mut().jni.objects.add_string(s)
    }

    /// 便捷读取 `jstring` 内容
    pub fn read_jstring(&self, r: JObjectRef) -> Option<&str> {
        self.engine.get_data().jni.objects.get_string(r)
    }

    /// 便捷创建 `jbyteArray`
    pub fn new_jbyte_array(&mut self, bytes: impl Into<Vec<u8>>) -> JObjectRef {
        self.engine.get_data_mut().jni.objects.add_byte_array(bytes)
    }

    pub fn jni(&self) -> &JniVm {
        &self.engine.get_data().jni
    }

    pub fn jni_mut(&mut self) -> &mut JniVm {
        &mut self.engine.get_data_mut().jni
    }

    pub fn vfs(&self) -> &VirtualFs {
        &self.engine.get_data().vfs
    }

    pub fn vfs_mut(&mut self) -> &mut VirtualFs {
        &mut self.engine.get_data_mut().vfs
    }

    /// 设置虚拟时钟基准（Unix 纳秒），自动关闭 `use_real_clock`
    pub fn set_time_nanos(&mut self, unix_ns: u64) {
        self.vfs_mut().set_clock_nanos(unix_ns);
    }

    /// 设置虚拟时钟基准（Unix 毫秒），自动关闭 `use_real_clock`
    pub fn set_time_millis(&mut self, unix_ms: u64) {
        self.vfs_mut().set_clock_millis(unix_ms);
    }

    /// 设置虚拟时钟基准（Unix 秒），自动关闭 `use_real_clock`
    pub fn set_time_secs(&mut self, unix_secs: u64) {
        self.vfs_mut().set_clock_secs(unix_secs);
    }

    /// 按 `(secs, nanos)` 精确设置虚拟时钟基准（无浮点精度损失）
    pub fn set_time_spec(&mut self, secs: u64, nanos: u32) {
        self.vfs_mut().set_clock_timespec(secs, nanos);
    }

    /// 设置确定性虚拟时钟每次读取的纳秒步进（`0` = 冻结精确纳秒，`1` = +1ns，默认 `1_000_000`）
    pub fn set_clock_step_nanos(&mut self, step_ns: u64) {
        self.vfs_mut().set_clock_step_nanos(step_ns);
    }

    /// 单独设置虚拟开机时间戳（纳秒）
    pub fn set_boot_time_nanos(&mut self, boot_ns: u64) {
        self.vfs_mut().set_boot_clock_nanos(boot_ns);
    }

    /// 设置 `CLOCK_REALTIME` 相对单调时钟的有符号纳秒偏移
    pub fn set_realtime_offset_nanos(&mut self, offset_ns: i64) {
        self.vfs_mut().set_realtime_offset_nanos(offset_ns);
    }

    /// 切换是否使用宿主机真实纳秒时钟
    pub fn set_use_real_clock(&mut self, enabled: bool) {
        self.vfs_mut().set_use_real_clock(enabled);
    }

    /// 将虚拟时钟向前推进精确 `delta_ns` 纳秒，返回推进后的当前时间戳（纳秒）
    pub fn advance_time_nanos(&mut self, delta_ns: u64) -> u64 {
        self.vfs_mut().advance_clock_nanos(delta_ns)
    }

    /// 非破坏性查看当前虚拟/真实时间戳（纳秒）
    pub fn time_nanos(&self) -> u64 {
        self.vfs().clock_nanos()
    }

    /// 统一应用设备画像，同步更新 VFS（系统属性、`/proc/*`、`uname`）与 JNI（`android/os/Build`）
    pub fn apply_device_profile(&mut self, profile: DeviceProfile) {
        let data = self.engine.get_data_mut();
        data.vfs.apply_device_profile(profile.clone());
        data.jni.set_device_profile(profile);
        data.trampolines.clear_transient_caches();
    }

    /// 获取缺环境自动诊断器（共享引用，可动态开启/关闭/导出补环境脚本）
    pub fn diag(&self) -> &EnvDiag {
        self.engine.get_data().vfs.diag()
    }

    /// 从磁盘加载单个 `.dex` 文件（或 `.apk`/`.zip` 内全部 `classes*.dex`）到轻量元数据索引并挂载到 VFS，返回解析出的类数量
    pub fn load_dex(&mut self, path: impl AsRef<Path>) -> EmuResult<usize> {
        let path_ref = path.as_ref();
        let bytes = std::fs::read(path_ref)?;
        let is_zip = bytes.starts_with(b"PK\x03\x04")
            || bytes.starts_with(b"PK\x05\x06")
            || path_ref
                .extension()
                .and_then(|s| s.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("apk") || e.eq_ignore_ascii_case("zip"));
        if is_zip {
            #[cfg(feature = "apk")]
            {
                let entries = crate::loader::extract_dex_entries_from_apk_bytes(&bytes)?;
                if entries.is_empty() {
                    return Err(EmuError::Backend(format!(
                        "APK/ZIP 中未找到任何 classes*.dex: {}",
                        path_ref.display()
                    )));
                }
                let mut total = 0usize;
                for (dex_name, dex_bytes) in entries {
                    total += self.load_dex_bytes(&dex_name, &dex_bytes)?;
                }
                return Ok(total);
            }
            #[cfg(not(feature = "apk"))]
            {
                return Err(EmuError::Backend(format!(
                    "当前构建未启用 apk 特性，无法直接从 APK/ZIP 解压 classes*.dex: {}",
                    path_ref.display()
                )));
            }
        }
        let name = path_ref
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "classes.dex".to_string());
        self.load_dex_bytes(&name, &bytes)
    }

    /// 从字节流加载 `.dex` 到轻量元数据索引并挂载到 VFS，返回解析出的类数量
    pub fn load_dex_bytes(&mut self, name: &str, bytes: &[u8]) -> EmuResult<usize> {
        let data = self.engine.get_data_mut();
        let pkg = data.vfs.package_name.clone();
        data.vfs
            .add_overlay_file(format!("/data/app/{pkg}/{name}"), bytes.to_vec());
        data.jni.dex_index.add_dex_bytes(bytes)
    }

    /// 一键加载 Android APK
    #[cfg(feature = "apk")]
    pub fn load_apk(&mut self, path: impl AsRef<Path>) -> EmuResult<ApkPackage> {
        let apk = ApkPackage::from_path(path)?;
        self.install_apk(&apk);
        Ok(apk)
    }

    /// 从已解析的 `ApkPackage` 注入运行环境（包名、内存 `.so` 库、VFS `assets/`、`classes*.dex` 与 `base.apk`）
    #[cfg(feature = "apk")]
    pub fn install_apk(&mut self, apk: &ApkPackage) {
        let pkg_name = apk
            .package_name
            .clone()
            .unwrap_or_else(|| self.engine.get_data().vfs.package_name.clone());
        {
            let data = self.engine.get_data_mut();
            data.vfs.set_package_name(pkg_name.clone());
            data.vfs
                .add_overlay_file(format!("/data/app/{pkg_name}/base.apk"), apk.raw_apk.clone());
            for (rel, bytes) in &apk.assets {
                data.vfs
                    .add_overlay_file(format!("/assets/{rel}"), bytes.clone());
                data.vfs
                    .add_overlay_file(format!("/data/app/{pkg_name}/assets/{rel}"), bytes.clone());
            }
            for (dex_name, dex_bytes) in &apk.dex_files {
                data.vfs.add_overlay_file(
                    format!("/data/app/{pkg_name}/{dex_name}"),
                    dex_bytes.clone(),
                );
                if let Err(e) = data.jni.dex_index.add_dex_bytes(dex_bytes) {
                    tracing::warn!(target: "runidbg::dex", "解析 APK 内 {dex_name} 失败（已跳过）: {e}");
                }
            }
            if let Some(cert) = &apk.signature_cert {
                data.vfs.add_overlay_file(
                    format!("/data/app/{pkg_name}/META-INF/CERT.RSA"),
                    cert.clone(),
                );
            }
        }
        for (lib_name, bytes) in &apk.native_libs {
            self.linker.add_memory_library(lib_name.clone(), bytes.clone());
        }
    }

    /// 加载先前通过 `load_apk` 注册到内存中的 `lib/arm64-v8a/<lib_name>`
    #[cfg(feature = "apk")]
    pub fn load_apk_library(&mut self, lib_name: &str) -> EmuResult<LoadedModule> {
        self.load_apk_library_with_init(lib_name, true)
    }

    pub fn load_apk_library_with_init(
        &mut self,
        lib_name: &str,
        run_init_array: bool,
    ) -> EmuResult<LoadedModule> {
        let bytes = self
            .linker
            .get_memory_library(lib_name)
            .ok_or_else(|| EmuError::InvalidElf(format!("APK 中未找到 arm64-v8a 库: {lib_name}")))?
            .to_vec();
        self.load_library_bytes(lib_name, &bytes, run_init_array)
    }

    /// 修改已映射内存页的读写执行权限，同步更新 VMA 区间并刷新后端 TLB / JIT 缓存
    pub fn mprotect(
        &mut self,
        addr: u64,
        size: u64,
        perms: unicorn_engine::unicorn_const::Prot,
    ) -> EmuResult<()> {
        let mut mem = std::mem::replace(
            &mut self.engine.get_data_mut().mem,
            MemoryManager::new(0, 0),
        );
        let res = mem.mprotect(&mut self.engine, addr, size, perms);
        self.engine.get_data_mut().mem = mem;
        res
    }

    pub fn tracer(&self) -> &BinaryTracer {
        &self.engine.get_data().tracer
    }

    pub fn tracer_mut(&mut self) -> &mut BinaryTracer {
        &mut self.engine.get_data_mut().tracer
    }

    /// 返回当前使用的底层 CPU 执行后端类型
    pub fn backend_kind(&self) -> BackendKind {
        self.engine.kind()
    }

    /// 获取跨后端统一的 `CpuEngine` 只读引用（实现 `CpuBackend + BackendWithData<EmuState>`）
    pub fn cpu(&self) -> &CpuEngine<EmuState> {
        &self.engine
    }

    /// 获取跨后端统一的 `CpuEngine` 可变引用（实现 `CpuBackend + BackendWithData<EmuState>`）
    pub fn cpu_mut(&mut self) -> &mut CpuEngine<EmuState> {
        &mut self.engine
    }

    /// 若当前为 Unicorn 后端，返回底层 `Unicorn` 引用；否则返回 `None`
    pub fn try_uc(&self) -> Option<&Unicorn<'static, EmuState>> {
        self.engine.as_unicorn()
    }

    /// 若当前为 Unicorn 后端，返回底层 `Unicorn` 可变引用；否则返回 `None`
    pub fn try_uc_mut(&mut self) -> Option<&mut Unicorn<'static, EmuState>> {
        self.engine.as_unicorn_mut()
    }

    /// 获取底层 `Unicorn` 只读引用（仅 Unicorn 后端可用；非 Unicorn 后端请改用 `cpu()` / `try_uc()`）
    pub fn uc(&self) -> &Unicorn<'static, EmuState> {
        self.engine.as_unicorn().unwrap_or_else(|| {
            panic!(
                "当前后端 `{}` 不是 Unicorn，请改用 `emu.cpu()` 或 `emu.try_uc()`",
                self.engine.kind()
            )
        })
    }

    /// 获取底层 `Unicorn` 可变引用（仅 Unicorn 后端可用；非 Unicorn 后端请改用 `cpu_mut()` / `try_uc_mut()`）
    pub fn uc_mut(&mut self) -> &mut Unicorn<'static, EmuState> {
        if let Err(e) = self.use_unicorn() {
            tracing::error!(target: "runidbg::backend", "cannot go on with unicorn: {e}");
        }
        let kind = self.engine.kind();
        self.engine.as_unicorn_mut().unwrap_or_else(|| {
            panic!("当前后端 `{kind}` 不是 Unicorn，请改用 `emu.cpu_mut()` 或 `emu.try_uc_mut()`")
        })
    }

    pub fn linker(&self) -> &DynamicLinker {
        &self.linker
    }
}
