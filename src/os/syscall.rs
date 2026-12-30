use unicorn_engine::unicorn_const::Prot;
use unicorn_engine::{RegisterARM64, UcHookId, Unicorn};

use crate::backend::{
    capture_generic_context, decode_arm64_svc_imm, BackendWithData, CpuBackend, SVC_IMM_HLE_BY_INDEX,
    SVC_IMM_THREAD_END,
};
use crate::loader::trampoline::TRAMPOLINE_BASE;

use crate::error::EmuResult;
use crate::memory::{read_guest_cstr as read_guest_c_string, MemoryManager};
use crate::os::coop::CoopYieldKind;
use crate::os::net::{
    parse_sockaddr, serialize_sockaddr, AF_INET, FIONBIO, O_NONBLOCK, SIOCGIFADDR, SIOCGIFCONF,
    SIOCGIFFLAGS, SIOCGIFHWADDR, SIOCGIFNETMASK,
};
use crate::os::process::SignalCause;
use crate::os::signal::{deliver_pending, SIGSYS};
use crate::os::usermem::{accessible, read_prefix, read_user, write_user};
use crate::os::vfs::{VirtualFs, EBADF, EINVAL, ENOMEM, ENOSYS};

pub use super::process_calls::set_sigaction;

/// ARM64 Unicorn SVC #0 中断号 (`EXCP_SWI`)
pub const ARM64_EXCP_SWI: u32 = 2;

/// Linux AArch64 常用系统调用号 (asm-generic/unistd.h)
pub const SYS_GETCWD: u64 = 17;
pub const SYS_EVENTFD2: u64 = 19;
pub const SYS_EPOLL_CREATE1: u64 = 20;
pub const SYS_EPOLL_CTL: u64 = 21;
pub const SYS_EPOLL_PWAIT: u64 = 22;
pub const SYS_DUP: u64 = 23;
pub const SYS_DUP3: u64 = 24;
pub const SYS_FCNTL: u64 = 25;
pub const SYS_IOCTL: u64 = 29;
pub const SYS_RENAMEAT: u64 = 38;
pub const SYS_OPENAT: u64 = 56;
pub const SYS_CLOSE: u64 = 57;
pub const SYS_PIPE2: u64 = 59;
pub const SYS_LSEEK: u64 = 62;
pub const SYS_READ: u64 = 63;
pub const SYS_WRITE: u64 = 64;
pub const SYS_READV: u64 = 65;
pub const SYS_WRITEV: u64 = 66;
pub const SYS_PPOLL: u64 = 73;
pub const SYS_READLINKAT: u64 = 78;
pub const SYS_NEWFSTATAT: u64 = 79;
pub const SYS_FSTAT: u64 = 80;
pub const SYS_EXIT: u64 = 93;
pub const SYS_EXIT_GROUP: u64 = 94;
pub const SYS_SET_TID_ADDRESS: u64 = 96;
pub const SYS_FUTEX: u64 = 98;
pub const SYS_NANOSLEEP: u64 = 101;
pub const SYS_CLOCK_GETTIME: u64 = 113;
pub const SYS_CLOCK_GETRES: u64 = 114;
pub const SYS_CLOCK_NANOSLEEP: u64 = 115;
pub const SYS_PTRACE: u64 = 117;
pub const SYS_SCHED_YIELD: u64 = 124;
pub const SYS_TKILL: u64 = 130;
pub const SYS_TGKILL: u64 = 131;
pub const SYS_RT_SIGACTION: u64 = 134;
pub const SYS_RT_SIGPROCMASK: u64 = 135;
pub const SYS_UNAME: u64 = 160;
pub const SYS_PRCTL: u64 = 167;
pub const SYS_GETTIMEOFDAY: u64 = 169;
pub const SYS_GETPID: u64 = 172;
pub const SYS_GETPPID: u64 = 173;
pub const SYS_GETUID: u64 = 174;
pub const SYS_GETEUID: u64 = 175;
pub const SYS_GETGID: u64 = 176;
pub const SYS_GETEGID: u64 = 177;
pub const SYS_GETTID: u64 = 178;
pub const SYS_SOCKET: u64 = 198;
pub const SYS_SOCKETPAIR: u64 = 199;
pub const SYS_BIND: u64 = 200;
pub const SYS_LISTEN: u64 = 201;
pub const SYS_ACCEPT: u64 = 202;
pub const SYS_CONNECT: u64 = 203;
pub const SYS_GETSOCKNAME: u64 = 204;
pub const SYS_GETPEERNAME: u64 = 205;
pub const SYS_SENDTO: u64 = 206;
pub const SYS_RECVFROM: u64 = 207;
pub const SYS_SETSOCKOPT: u64 = 208;
pub const SYS_GETSOCKOPT: u64 = 209;
pub const SYS_SHUTDOWN: u64 = 210;
pub const SYS_BRK: u64 = 214;
pub const SYS_MUNMAP: u64 = 215;
pub const SYS_MMAP: u64 = 222;
pub const SYS_MPROTECT: u64 = 226;
pub const SYS_MSYNC: u64 = 227;
pub const SYS_MINCORE: u64 = 232;
pub const SYS_MADVISE: u64 = 233;
pub const SYS_ACCEPT4: u64 = 242;
pub const SYS_PRLIMIT64: u64 = 261;
pub const SYS_RENAMEAT2: u64 = 276;
pub const SYS_SECCOMP: u64 = 277;
pub const SYS_GETRANDOM: u64 = 278;
pub const SYS_MEMFD_CREATE: u64 = 279;
pub const SYS_PKEY_MPROTECT: u64 = 288;
pub const SYS_STATX: u64 = 291;
pub const SYS_MKDIRAT: u64 = 34;
pub const SYS_UNLINKAT: u64 = 35;
pub const SYS_STATFS: u64 = 43;
pub const SYS_FSTATFS: u64 = 44;
pub const SYS_FTRUNCATE: u64 = 46;
pub const SYS_FACCESSAT: u64 = 48;
pub const SYS_FCHMOD: u64 = 52;
pub const SYS_FCHMODAT: u64 = 53;
pub const SYS_FCHOWNAT: u64 = 54;
pub const SYS_FCHOWN: u64 = 55;
pub const SYS_SETITIMER: u64 = 103;
pub const SYS_GETDENTS64: u64 = 61;
pub const SYS_PREAD64: u64 = 67;
pub const SYS_PREADV: u64 = 69;
pub const SYS_PWRITEV: u64 = 70;
pub const SYS_PWRITE64: u64 = 68;
pub const SYS_SYSINFO: u64 = 179;
pub const SYS_FACCESSAT2: u64 = 439;
pub const SYS_FLOCK: u64 = 32;
pub const SYS_FSYNC: u64 = 82;
pub const SYS_FDATASYNC: u64 = 83;
pub const SYS_CAPGET: u64 = 90;
pub const SYS_PERSONALITY: u64 = 92;
pub const SYS_SCHED_SETPARAM: u64 = 118;
pub const SYS_SCHED_SETSCHEDULER: u64 = 119;
pub const SYS_SCHED_GETSCHEDULER: u64 = 120;
pub const SYS_SCHED_GETPARAM: u64 = 121;
pub const SYS_SCHED_SETAFFINITY: u64 = 122;
pub const SYS_SCHED_GETAFFINITY: u64 = 123;
pub const SYS_SCHED_GET_PRIORITY_MAX: u64 = 125;
pub const SYS_SCHED_GET_PRIORITY_MIN: u64 = 126;
pub const SYS_KILL: u64 = 129;
pub const SYS_SIGALTSTACK: u64 = 132;
pub const SYS_RT_SIGPENDING: u64 = 136;
pub const SYS_RT_SIGRETURN: u64 = 139;
pub const SYS_SETPRIORITY: u64 = 140;
pub const SYS_GETPRIORITY: u64 = 141;
pub const SYS_SETUID: u64 = 146;
pub const SYS_SETGID: u64 = 144;
pub const SYS_SETRESUID: u64 = 147;
pub const SYS_GETRESUID: u64 = 148;
pub const SYS_GETRESGID: u64 = 150;
pub const SYS_TIMES: u64 = 153;
pub const SYS_SETPGID: u64 = 154;
pub const SYS_GETPGID: u64 = 155;
pub const SYS_GETSID: u64 = 156;
pub const SYS_SETSID: u64 = 157;
pub const SYS_GETGROUPS: u64 = 158;
pub const SYS_GETRLIMIT: u64 = 163;
pub const SYS_SETRLIMIT: u64 = 164;
pub const SYS_GETRUSAGE: u64 = 165;
pub const SYS_UMASK: u64 = 166;
pub const SYS_GETCPU: u64 = 168;
pub const SYS_MREMAP: u64 = 216;
pub const SYS_CLONE: u64 = 220;
pub const SYS_EXECVE: u64 = 221;
pub const SYS_EXECVEAT: u64 = 281;
pub const SYS_CLONE3: u64 = 435;
pub const SYS_MLOCK: u64 = 228;
pub const SYS_MUNLOCK: u64 = 229;
pub const SYS_PERF_EVENT_OPEN: u64 = 241;
pub const SYS_WAIT4: u64 = 260;
pub const SYS_PROCESS_VM_READV: u64 = 270;
pub const SYS_PROCESS_VM_WRITEV: u64 = 271;
pub const SYS_BPF: u64 = 280;
pub const SYS_USERFAULTFD: u64 = 282;
pub const SYS_MLOCK2: u64 = 284;

pub const EPERM: i64 = -1;
pub const ESRCH: i64 = -3;
pub const EACCES: i64 = -13;
pub const EFAULT: i64 = -14;
pub const ENODEV: i64 = -19;

/// Longest path the kernel takes, with its NUL (`PATH_MAX`).
pub const PATH_MAX: usize = 4096;
pub const ENAMETOOLONG: i64 = -36;

/// glibc `gnu_dev_makedev` 编码：将 `(major, minor)` 编码为 64 位 `st_dev`，使访客 `major()`/`minor()` 宏可还原。
#[inline]
pub fn makedev(major: u32, minor: u32) -> u64 {
    let (major, minor) = (u64::from(major), u64::from(minor));
    ((major & 0xffff_f000) << 32)
        | ((major & 0x0000_0fff) << 8)
        | ((minor & 0xffff_ff00) << 12)
        | (minor & 0xff)
}

/// 构造 Linux AArch64 64-bit `struct sysinfo`（112 字节，`mem_unit = 1`），供 `SYS_sysinfo` 与 libc `sysinfo()` 共用
pub fn build_linux_sysinfo(vfs: &mut VirtualFs) -> [u8; 112] {
    let mut buf = [0u8; 112];
    let uptime_sec: i64 = vfs.uptime_secs_recorded();
    let loads: [u64; 3] = [98_304, 81_920, 65_536]; // ~1.50, 1.25, 1.00 (SI_LOAD_SHIFT = 16)
    let mem = vfs.device_profile().mem_info();
    let [totalram, freeram, sharedram, bufferram, totalswap, freeswap] =
        [mem.total, mem.free, mem.shmem, mem.buffers, mem.swap_total, mem.swap_free].map(|kb| kb * 1024);
    let procs: u16 = 342;
    let mem_unit: u32 = 1;

    buf[0x00..0x08].copy_from_slice(&uptime_sec.to_le_bytes());
    buf[0x08..0x10].copy_from_slice(&loads[0].to_le_bytes());
    buf[0x10..0x18].copy_from_slice(&loads[1].to_le_bytes());
    buf[0x18..0x20].copy_from_slice(&loads[2].to_le_bytes());
    buf[0x20..0x28].copy_from_slice(&totalram.to_le_bytes());
    buf[0x28..0x30].copy_from_slice(&freeram.to_le_bytes());
    buf[0x30..0x38].copy_from_slice(&sharedram.to_le_bytes());
    buf[0x38..0x40].copy_from_slice(&bufferram.to_le_bytes());
    buf[0x40..0x48].copy_from_slice(&totalswap.to_le_bytes());
    buf[0x48..0x50].copy_from_slice(&freeswap.to_le_bytes());
    buf[0x50..0x52].copy_from_slice(&procs.to_le_bytes());
    // +0x52..0x58: pad (u16) + 4B LP64 对齐填充
    // +0x58..0x68: totalhigh (u64=0), freehigh (u64=0)
    buf[0x68..0x6c].copy_from_slice(&mem_unit.to_le_bytes());
    buf
}

/// 统一执行 Linux AArch64 `mprotect(addr, len, prot)` 语义
/// （供 `SVC #0` `SYS_mprotect`/`SYS_pkey_mprotect`、libc `mprotect`/`pkey_mprotect` 与 `syscall(226/288)` 共用）
pub fn execute_linux_mprotect<B, D, F>(
    uc: &mut B,
    addr: u64,
    len: u64,
    prot: u64,
    get_mem: &mut F,
) -> i64
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> &mut MemoryManager,
{
    if (addr & (crate::memory::PAGE_SIZE - 1)) != 0 {
        return EINVAL;
    }
    let perms = match crate::memory::parse_linux_prot(prot) {
        Ok(p) => p,
        Err(e) => return e,
    };
    if len == 0 {
        return 0;
    }
    let Some(raw_end) = addr.checked_add(len) else {
        return ENOMEM;
    };
    let Some(aligned_end) = crate::memory::align_up_checked(raw_end, crate::memory::PAGE_SIZE)
    else {
        return ENOMEM;
    };
    let aligned_len = aligned_end - addr;

    let mut tmp_mem = std::mem::replace(get_mem(uc.get_data_mut()), MemoryManager::new(0, 0));
    let res = tmp_mem.mprotect(uc, addr, aligned_len, perms);
    *get_mem(uc.get_data_mut()) = tmp_mem;

    match res {
        Ok(()) => {
            tracing::debug!(
                target: "runidbg::syscall",
                addr = format_args!("0x{addr:x}"),
                len = format_args!("0x{aligned_len:x}"),
                prot = format_args!("0x{prot:x}"),
                "mprotect 成功"
            );
            0
        }
        Err(
            crate::error::EmuError::Unicorn(unicorn_engine::unicorn_const::uc_error::NOMEM)
            | crate::error::EmuError::UnmappedMemory { .. },
        ) => {
            tracing::debug!(
                target: "runidbg::syscall",
                addr = format_args!("0x{addr:x}"),
                len = format_args!("0x{aligned_len:x}"),
                prot = format_args!("0x{prot:x}"),
                "mprotect 失败: ENOMEM"
            );
            ENOMEM
        }
        Err(err) => {
            tracing::debug!(
                target: "runidbg::syscall",
                addr = format_args!("0x{addr:x}"),
                len = format_args!("0x{aligned_len:x}"),
                prot = format_args!("0x{prot:x}"),
                error = %err,
                "mprotect 失败: EINVAL"
            );
            EINVAL
        }
    }
}

/// 挂载 ARM64 `SVC #0` 系统调用拦截 Hook
///
/// 通过泛型闭包 `get_state` 从 Unicorn UserData (`D`) 中取出 `(&mut MemoryManager, &mut VirtualFs)`，
/// 实现与宿主状态的完全解耦。
pub fn attach_syscall_hook<'a, D, F>(
    uc: &mut Unicorn<'a, D>,
    get_state: F,
) -> EmuResult<UcHookId>
where
    F: FnMut(&mut D) -> (&mut MemoryManager, &mut VirtualFs) + 'a,
{
    attach_syscall_hook_with_interceptor(uc, get_state, |_, _, _| None)
}

/// 挂载带前置拦截器的 ARM64 `SVC #0` 系统调用 Hook
///
/// 每次触发 `SVC #0` 时先调用 `interceptor(uc, nr, &args)`：
/// - 返回 `Some(ret)`：跳过内置分发，直接将 `ret` 写入 `X0`；
/// - 返回 `None`：放行给内置 SVC 分发器处理。
pub fn attach_syscall_hook_with_interceptor<'a, D, F, I>(
    uc: &mut Unicorn<'a, D>,
    mut get_state: F,
    mut interceptor: I,
) -> EmuResult<UcHookId>
where
    F: FnMut(&mut D) -> (&mut MemoryManager, &mut VirtualFs) + 'a,
    I: FnMut(&mut Unicorn<'_, D>, u64, &[u64; 6]) -> Option<u64> + 'a,
{
    let hook_id = uc.add_intr_hook(move |uc, intno| {
        if intno != ARM64_EXCP_SWI {
            // Unicorn takes it for handled and would run the same instruction forever.
            let what = match intno {
                1 => "SIGILL: undefined instruction".to_string(),
                4 => "SIGBUS: unaligned access".to_string(),
                7 => "SIGTRAP: breakpoint instruction".to_string(),
                other => format!("CPU exception {other}"),
            };
            get_state(uc.get_data_mut()).1.process.fatal = Some(what);
            let _ = uc.emu_stop();
            return;
        }

        // `SVC #0x1004` (synthetic system-library function body): HLE dispatch by slot index in
        // X16. Redirect to the trampoline slot; its code hook runs the HLE and its `ret` returns
        // to the untouched LR. PC is past the SVC here, so the trapping word is at PC - 4.
        let pc = uc.reg_read(RegisterARM64::PC).unwrap_or(0);
        let mut word = [0u8; 4];
        if pc >= 4 && uc.mem_read(pc - 4, &mut word).is_ok() {
            if decode_arm64_svc_imm(u32::from_le_bytes(word)) == Some(SVC_IMM_THREAD_END) {
                end_joined_thread(uc, &mut get_state);
                return;
            }
            if decode_arm64_svc_imm(u32::from_le_bytes(word)) == Some(SVC_IMM_HLE_BY_INDEX) {
                let idx = uc.reg_read(RegisterARM64::X16).unwrap_or(0);
                let _ = uc.reg_write(
                    RegisterARM64::PC,
                    TRAMPOLINE_BASE.wrapping_add(idx.wrapping_mul(4)),
                );
                return;
            }
        }

        // Synthetic libc syscall-wrapper `svc #0` (`sys_stubs`): dispatch to the function's HLE
        // slot (identical result to the dispatcher body), returning to the untouched LR. `svc #0`
        // anywhere else falls through to the real Linux-syscall path below.
        if pc >= 4 {
            let slot = {
                let (mem, _vfs) = get_state(uc.get_data_mut());
                mem.stub_svc_slot(pc - 4)
            };
            if let Some(idx) = slot {
                let _ = uc.reg_write(
                    RegisterARM64::PC,
                    TRAMPOLINE_BASE.wrapping_add(idx.wrapping_mul(4)),
                );
                return;
            }
        }

        // AArch64 Linux ABI: X8 = syscall 号, X0..X5 = 6 个参数, 返回值写回 X0
        let nr = uc.reg_read(RegisterARM64::X8).unwrap_or(0);
        let a0 = uc.reg_read(RegisterARM64::X0).unwrap_or(0);
        let a1 = uc.reg_read(RegisterARM64::X1).unwrap_or(0);
        let a2 = uc.reg_read(RegisterARM64::X2).unwrap_or(0);
        let a3 = uc.reg_read(RegisterARM64::X3).unwrap_or(0);
        let a4 = uc.reg_read(RegisterARM64::X4).unwrap_or(0);
        let a5 = uc.reg_read(RegisterARM64::X5).unwrap_or(0);
        let args = [a0, a1, a2, a3, a4, a5];

        if let Some(custom_ret) = interceptor(uc, nr, &args) {
            let _ = uc.reg_write(RegisterARM64::X0, custom_ret);
            return;
        }

        let ret = handle_svc(uc, nr, args, &mut get_state);
        let _ = uc.reg_write(RegisterARM64::X0, ret as u64);
    })?;

    Ok(hook_id)
}

/// Most bytes one read or write call moves (`MAX_RW_COUNT`).
const MAX_IO: usize = 0x7fff_f000;

/// A file mapped with `MAP_SHARED`: written back by `msync`, `munmap` and before the next `mmap`.
#[derive(Debug, Clone)]
pub(crate) struct MmapFileBacking {
    pub path: String,
    pub offset: usize,
    pub len: usize,
}

/// A system call as the app makes it with `svc #0`: past its seccomp filter, and with the signals
/// it caused delivered. Returns `x0`; `PC` is where the app goes on.
pub fn handle_svc<B, D, F>(uc: &mut B, nr: u64, args: [u64; 6], get_state: &mut F) -> i64
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (&mut MemoryManager, &mut VirtualFs),
{
    let pc = uc.reg_read(RegisterARM64::PC).unwrap_or(0);
    let ret = match ask_seccomp(get_state(uc.get_data_mut()).1, nr, pc, args) {
        None => dispatch_syscall(uc, nr, args, get_state),
        Some(Refusal::Errno(e)) => e,
        Some(Refusal::Trap) => args[0] as i64,
        Some(Refusal::Killed) => {
            let _ = CpuBackend::stop(uc);
            args[0] as i64
        }
    };
    if get_state(uc.get_data_mut()).1.coop.maybe_request_reslice(false) {
        let _ = CpuBackend::stop(uc);
    }
    if get_state(uc.get_data_mut()).1.process.pending_signals.is_empty() {
        return ret;
    }
    let pc = uc.reg_read(RegisterARM64::PC).unwrap_or(0);
    let mut process = std::mem::take(&mut get_state(uc.get_data_mut()).1.process);
    let delivered = deliver_pending(uc, &mut process, (pc, ret as u64));
    get_state(uc.get_data_mut()).1.process = process;
    if delivered {
        uc.reg_read(RegisterARM64::X0).unwrap_or(0) as i64
    } else {
        ret
    }
}

/// Why a system call does not run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Refusal {
    /// It fails with this negative errno.
    Errno(i64),
    /// `SIGSYS` is on its way. `x0` keeps the first argument.
    Trap,
    /// The process, or the forked child that runs, is dead; `process.fatal` says why.
    Killed,
}

/// Asks the seccomp filters of the process about a system call. `ip` is the address after its `svc`.
/// `None`: it runs.
pub(crate) fn ask_seccomp(vfs: &mut VirtualFs, nr: u64, ip: u64, args: [u64; 6]) -> Option<Refusal> {
    use super::seccomp as sc;
    let ret = vfs.process.seccomp.decide(vfs.device_profile().sdk_int, nr, ip, args);
    let data = (ret & 0xffff) as u16;
    match ret & sc::ACTION {
        sc::RET_ALLOW | sc::RET_LOG => None,
        sc::RET_ERRNO => Some(Refusal::Errno(-i64::from(data.min(4095)))),
        // Nothing traces the process or listens for notifications.
        sc::RET_TRACE | sc::RET_USER_NOTIF => Some(Refusal::Errno(ENOSYS)),
        sc::RET_TRAP => {
            vfs.breadcrumbs().push(format!("[seccomp] system call {nr} refused: SIGSYS"));
            vfs.process.send(SIGSYS, 1, SignalCause::Seccomp { nr, ip, args, data }); // SYS_SECCOMP
            Some(Refusal::Trap)
        }
        _ => {
            vfs.process.child_is_killed(SIGSYS);
            vfs.process.fatal = Some(format!("SIGSYS: a seccomp filter kills the process at system call {nr}"));
            Some(Refusal::Killed)
        }
    }
}

/// The start stub of a thread has ended: its frame goes, and when `pthread_join` ran it, the caller
/// goes on with its own stack, TLS and thread id.
pub fn end_joined_thread<B, D, F>(uc: &mut B, get_state: &mut F)
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (&mut MemoryManager, &mut VirtualFs),
{
    let sp = uc.reg_read(RegisterARM64::SP).unwrap_or(0);
    let (_, vfs) = get_state(uc.get_data_mut());
    let Some(at) = vfs.process.joined_threads.iter().rposition(|t| t.frame == sp) else {
        // Run at a safe point: the emulator cleans up after it.
        let _ = uc.reg_write(
            RegisterARM64::SP,
            sp + crate::loader::trampoline::PTHREAD_CREATE_FRAME_SIZE,
        );
        return;
    };
    let thread = vfs.process.joined_threads[at];
    vfs.process.joined_threads.truncate(at);
    vfs.tid = thread.caller_tid;
    vfs.end_thread_state(thread.tid);
    let _ = uc.reg_write(RegisterARM64::SP, thread.caller_sp);
    let _ = uc.reg_write(RegisterARM64::TPIDR_EL0, thread.caller_tls);
    with_mem(uc, get_state, |uc, mem| {
        crate::loader::pthread::release(uc, mem, thread.handle);
    });
}

/// `read`, or `pread` when `at` is given.
fn read_file<B, D, F>(
    uc: &mut B,
    get_state: &mut F,
    fd: i32,
    buf: u64,
    len: usize,
    at: Option<u64>,
) -> Result<i64, i64>
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (&mut MemoryManager, &mut VirtualFs),
{
    let room = accessible(uc, &mut |d| get_state(d).0, buf, len, Prot::WRITE);
    let vfs = get_state(uc.get_data_mut()).1;
    let get = |vfs: &mut VirtualFs, n: usize| match at {
        Some(off) => vfs.pread(fd, off as usize, n),
        None => vfs.read(fd, n),
    };
    if room == 0 && len > 0 {
        get(vfs, 0)?;
        return Err(EFAULT);
    }
    let data = get(vfs, room)?;
    write_user(uc, |d| get_state(d).0, buf, &data)?;
    Ok(data.len() as i64)
}

/// `write`, or `pwrite` when `at` is given.
fn write_file<B, D, F>(
    uc: &mut B,
    get_state: &mut F,
    fd: i32,
    buf: u64,
    len: usize,
    at: Option<u64>,
) -> Result<i64, i64>
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (&mut MemoryManager, &mut VirtualFs),
{
    let known = |vfs: &VirtualFs| vfs.fd_path(fd).is_some() || vfs.net.contains_fd(fd);
    if !known(get_state(uc.get_data_mut()).1) {
        return Err(EBADF);
    }
    let data = read_prefix(uc, |d| get_state(d).0, buf, len)?;
    let (_, vfs) = get_state(uc.get_data_mut());
    match at {
        Some(off) => Ok(vfs.write_at(fd, off as usize, &data)),
        None => Ok(vfs.write(fd, &data)),
    }
}

/// Runs `f` with the memory manager taken out of the state, so that it can work on the CPU too.
fn with_mem<B, D, F, R>(
    uc: &mut B,
    get_state: &mut F,
    f: impl FnOnce(&mut B, &mut MemoryManager) -> R,
) -> R
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (&mut MemoryManager, &mut VirtualFs),
{
    let mut mem = std::mem::replace(get_state(uc.get_data_mut()).0, MemoryManager::new(0, 0));
    let res = f(uc, &mut mem);
    *get_state(uc.get_data_mut()).0 = mem;
    res
}

/// Writes the pages of a shared file mapping back to the file.
fn write_back<B, D, F>(uc: &mut B, get_state: &mut F, addr: u64, b: &MmapFileBacking, len: usize)
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (&mut MemoryManager, &mut VirtualFs),
{
    let mut buf = vec![0u8; len.min(b.len)];
    if !buf.is_empty() && uc.mem_read(addr, &mut buf).is_ok() {
        get_state(uc.get_data_mut()).1.write_at_path(&b.path, b.offset, &buf);
    }
}

/// Flushes all writable `MAP_SHARED` file mappings back to the VFS / shared `rw_root`.
/// O(1) no-op when no shared file mappings are active.
pub fn flush_shared_mmap_backings<B, D, F>(uc: &mut B, get_state: &mut F)
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (&mut MemoryManager, &mut VirtualFs),
{
    if get_state(uc.get_data_mut()).1.process.mmap_backings.is_empty() {
        return;
    }
    let writable: Vec<(u64, MmapFileBacking)> = {
        let (mem, vfs) = get_state(uc.get_data_mut());
        vfs.process
            .mmap_backings
            .iter()
            .filter(|(&addr, _)| {
                mem.region_at(addr)
                    .is_some_and(|r| r.perms.0 & Prot::WRITE.0 != 0)
            })
            .map(|(&addr, b)| (addr, b.clone()))
            .collect()
    };
    for (addr, b) in writable {
        write_back(uc, get_state, addr, &b, b.len);
    }
}

/// Reloads all `MAP_SHARED` file mappings from the VFS / shared `rw_root` into guest memory.
/// O(1) no-op when no shared file mappings are active.
pub fn reload_shared_mmap_backings<B, D, F>(uc: &mut B, get_state: &mut F)
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (&mut MemoryManager, &mut VirtualFs),
{
    if get_state(uc.get_data_mut()).1.process.mmap_backings.is_empty() {
        return;
    }
    let entries: Vec<(u64, MmapFileBacking)> = get_state(uc.get_data_mut())
        .1
        .process
        .mmap_backings
        .iter()
        .map(|(&addr, b)| (addr, b.clone()))
        .collect();
    for (addr, b) in entries {
        let bytes = get_state(uc.get_data_mut())
            .1
            .read_at_path(&b.path, b.offset, b.len);
        if let Some(bytes) = bytes {
            if !bytes.is_empty() {
                let _ = uc.mem_write(addr, &bytes);
            }
        }
    }
}

/// Why the kernel does not map the generated files of procfs and sysfs. Files of a process, of
/// `/proc/sys` and of sysfs have no `mmap` operation; the other files of `/proc` share one that
/// fails. `path` is the opened file, so `/proc/self/exe` is already the program.
fn unmappable(path: &str) -> Option<i64> {
    use super::procfs::{is_below, EIO};
    // selinuxfs lets libselinux map its status page.
    if is_below(path, "/sys") && !is_below(path, "/sys/fs/selinux") {
        return Some(ENODEV);
    }
    let rest = path.strip_prefix("/proc/")?;
    let (first, inner) = rest.split_once('/').unwrap_or((rest, ""));
    let of_process = matches!(first, "self" | "thread-self") || first.parse::<u32>().is_ok();
    let inner = match inner.strip_prefix("task/").and_then(|t| t.split_once('/')) {
        Some((_, inner)) => inner,
        None => inner,
    };
    let net = first == "net" || (of_process && is_below(inner, "net"));
    Some(if (of_process || first == "sys") && !net { ENODEV } else { EIO })
}

/// `mmap(addr, length, prot, flags, fd, offset)`.
fn map_memory<B, D, F>(uc: &mut B, get_state: &mut F, args: [u64; 6]) -> Result<i64, i64>
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (&mut MemoryManager, &mut VirtualFs),
{
    use crate::memory::{align_up_checked, PAGE_SIZE};
    const MAP_SHARED: u64 = 1;
    const MAP_PRIVATE: u64 = 2;
    const MAP_FIXED: u64 = 0x10;
    const MAP_ANONYMOUS: u64 = 0x20;
    const MAP_FIXED_NOREPLACE: u64 = 0x10_0000;
    let [hint, len, prot, flags, fd, offset] = args;
    let fd = fd as i32;
    let perms = crate::memory::parse_linux_prot(prot)?;
    let anon = flags & MAP_ANONYMOUS != 0;
    let noreplace = flags & MAP_FIXED_NOREPLACE != 0;
    let fixed = flags & MAP_FIXED != 0 || noreplace;
    // MAP_SHARED_VALIDATE is both bits.
    if len == 0 || flags & 3 == 0 || offset % PAGE_SIZE != 0 || (fixed && hint % PAGE_SIZE != 0) {
        return Err(EINVAL);
    }
    let size = align_up_checked(len, PAGE_SIZE).ok_or(ENOMEM)?;
    let end = hint.checked_add(size).ok_or(ENOMEM)?;

    let path = if anon {
        None
    } else {
        let (_, vfs) = get_state(uc.get_data_mut());
        Some(vfs.fd_path(fd).ok_or(EBADF)?.to_string())
    };
    let mut bytes = Vec::new();
    if let Some(path) = &path {
        // What another shared mapping of the file holds is part of the file.
        let shared: Vec<(u64, MmapFileBacking)> = get_state(uc.get_data_mut())
            .1
            .process
            .mmap_backings
            .iter()
            .filter(|(_, b)| b.path == *path)
            .map(|(&a, b)| (a, b.clone()))
            .collect();
        for (addr, b) in shared {
            write_back(uc, get_state, addr, &b, b.len);
        }
        if let Some(e) = unmappable(path) {
            return Err(e);
        }
        let (_, vfs) = get_state(uc.get_data_mut());
        // Directories and the like cannot be mapped.
        bytes = vfs.read_at(fd, offset as usize, len as usize).ok_or(ENODEV)?;
    }

    let label = match &path {
        Some(path) => get_state(uc.get_data_mut()).1.display_path(path),
        None => "[anon]".to_string(),
    };
    let addr = with_mem(uc, get_state, |uc, mem| {
        let free = hint != 0 && hint % PAGE_SIZE == 0 && !mem.has_any_mapped_page_in(hint, end - 1);
        if fixed {
            if noreplace && !free {
                return Err(-17); // EEXIST
            }
            let _ = mem.munmap(uc, hint, size);
            return mem.map_labeled(uc, hint, size, perms, label, offset).map(|(a, _)| a).map_err(|_| ENOMEM);
        }
        let at = if free { hint } else { 0 };
        mem.mmap(uc, at, size, perms, label, offset).map_err(|e| match e {
            crate::error::EmuError::OutOfMemory { .. } => ENOMEM,
            _ => EINVAL,
        })
    })?;
    if !bytes.is_empty() && uc.mem_write(addr, &bytes).is_ok() && perms.0 & Prot::EXEC.0 != 0 {
        let _ = uc.flush_cache(addr, addr + size);
    }
    if flags & MAP_SHARED != 0 {
        get_state(uc.get_data_mut()).0.set_shared(addr, addr + size);
    }
    if let Some(path) = path.filter(|_| flags & (MAP_SHARED | MAP_PRIVATE) != MAP_PRIVATE) {
        let backing = MmapFileBacking { path, offset: offset as usize, len: len as usize };
        get_state(uc.get_data_mut()).1.process.mmap_backings.insert(addr, backing);
    }
    Ok(addr as i64)
}

/// `munmap`. A range without mappings is no error.
fn unmap_memory<B, D, F>(uc: &mut B, get_state: &mut F, addr: u64, len: u64) -> Result<i64, i64>
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (&mut MemoryManager, &mut VirtualFs),
{
    if addr % crate::memory::PAGE_SIZE != 0 || len == 0 {
        return Err(EINVAL);
    }
    if let Some(b) = get_state(uc.get_data_mut()).1.process.mmap_backings.remove(&addr) {
        write_back(uc, get_state, addr, &b, b.len);
    }
    with_mem(uc, get_state, |uc, mem| mem.munmap(uc, addr, len)).map_err(|_| EINVAL)?;
    Ok(0)
}

/// `mremap(old, old_size, new_size, flags, new)`.
fn remap_memory<B, D, F>(uc: &mut B, get_state: &mut F, args: [u64; 6]) -> Result<i64, i64>
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (&mut MemoryManager, &mut VirtualFs),
{
    use crate::memory::{align_up_checked, PAGE_SIZE};
    const MAYMOVE: u64 = 1;
    const FIXED: u64 = 2;
    let [old, old_size, new_size, flags, target, _] = args;
    if old % PAGE_SIZE != 0 || new_size == 0 || flags & !3 != 0 || flags & 3 == FIXED {
        return Err(EINVAL);
    }
    let old_size = align_up_checked(old_size, PAGE_SIZE).ok_or(EINVAL)?;
    let new_size = align_up_checked(new_size, PAGE_SIZE).ok_or(EINVAL)?;
    let fixed = flags & FIXED != 0;
    if fixed && (target % PAGE_SIZE != 0 || (target < old + old_size && old < target + new_size)) {
        return Err(EINVAL);
    }
    with_mem(uc, get_state, |uc, mem| {
        let region = mem.region_at(old).filter(|r| r.end >= old + old_size).cloned().ok_or(EFAULT)?;
        if !fixed && new_size <= old_size {
            mem.munmap(uc, old + new_size, old_size - new_size).map_err(|_| EINVAL)?;
            return Ok(old as i64);
        }
        let offset = region.file_offset + if region.is_file_backed() { old - region.start } else { 0 };
        let tail_free = old
            .checked_add(new_size)
            .is_some_and(|end| !mem.has_any_mapped_page_in(old + old_size, end - 1));
        if !fixed && tail_free && !region.is_file_backed() {
            let extra = new_size - old_size;
            mem.map_labeled(uc, old + old_size, extra, region.perms, region.label, 0)
                .map_err(|_| ENOMEM)?;
            return Ok(old as i64);
        }
        if flags & MAYMOVE == 0 {
            return Err(ENOMEM);
        }
        let mut data = vec![0u8; old_size.min(new_size) as usize];
        uc.mem_read(old, &mut data).map_err(|_| EFAULT)?;
        let new = if fixed {
            let _ = mem.munmap(uc, target, new_size);
            mem.map_labeled(uc, target, new_size, region.perms, region.label, offset).map(|(a, _)| a)
        } else {
            mem.mmap(uc, 0, new_size, region.perms, region.label, offset)
        }
        .map_err(|_| ENOMEM)?;
        uc.mem_write(new, &data).map_err(|_| EFAULT)?;
        mem.munmap(uc, old, old_size).map_err(|_| EINVAL)?;
        Ok(new as i64)
    })
}

/// 核心 Syscall 分发逻辑（供 Unicorn `SVC #0` Hook 与非 Unicorn 外部陷阱循环共用）
pub fn dispatch_syscall<B, D, F>(
    uc: &mut B,
    nr: u64,
    args: [u64; 6],
    get_state: &mut F,
) -> i64
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (&mut MemoryManager, &mut VirtualFs),
{
    if !matches!(nr, SYS_MMAP | SYS_MUNMAP | SYS_MADVISE | SYS_MINCORE) {
        crate::loader::trampoline::commit_arguments(uc, get_state, &args, || {
            crate::calllog::ArgRegisters::of_syscall(nr)
        });
    }
    if let Some(result) = super::file_calls::file_call(uc, nr, args, get_state) {
        return result;
    }
    match nr {
        SYS_GETCWD => {
            let buf_addr = args[0];
            let size = args[1] as usize;
            let cwd = b"/\0";
            if buf_addr == 0 || size < cwd.len() {
                return -34; // -ERANGE
            }
            if uc.mem_write(buf_addr, cwd).is_err() {
                return -14; // -EFAULT
            }
            cwd.len() as i64
        }
        SYS_DUP => {
            let (_, vfs) = get_state(uc.get_data_mut());
            vfs.dup_fd(args[0] as i32, None)
        }
        SYS_DUP3 => {
            let oldfd = args[0] as i32;
            let newfd = args[1] as i32;
            if oldfd == newfd {
                return EINVAL;
            }
            let (_, vfs) = get_state(uc.get_data_mut());
            vfs.dup_fd(oldfd, Some(newfd))
        }
        SYS_MEMFD_CREATE => {
            let name = read_guest_c_string(uc, args[0], 256);
            let (_, vfs) = get_state(uc.get_data_mut());
            vfs.create_memfd(&name)
        }
        SYS_CLOSE => {
            let (_, vfs) = get_state(uc.get_data_mut());
            vfs.close(args[0] as i32)
        }
        SYS_LSEEK => {
            let (_, vfs) = get_state(uc.get_data_mut());
            vfs.lseek(args[0] as i32, args[1] as i64, args[2] as i32)
        }
        SYS_READ | SYS_PREAD64 => {
            let at = (nr == SYS_PREAD64).then_some(args[3]);
            let len = (args[2] as usize).min(MAX_IO);
            read_file(uc, get_state, args[0] as i32, args[1], len, at).unwrap_or_else(|e| e)
        }
        SYS_WRITE | SYS_PWRITE64 => {
            let at = (nr == SYS_PWRITE64).then_some(args[3]);
            let len = (args[2] as usize).min(MAX_IO);
            write_file(uc, get_state, args[0] as i32, args[1], len, at).unwrap_or_else(|e| e)
        }
        SYS_READV | SYS_WRITEV | SYS_PREADV | SYS_PWRITEV => {
            let (fd, count) = (args[0] as i32, args[2]);
            if count > 1024 {
                return EINVAL;
            }
            let iov = match read_user(uc, |d| get_state(d).0, args[1], count as usize * 16) {
                Ok(v) => v,
                Err(e) => return e,
            };
            let mut at = matches!(nr, SYS_PREADV | SYS_PWRITEV).then_some(args[3]);
            let mut total = 0i64;
            for v in iov.chunks_exact(16) {
                let base = u64::from_le_bytes(v[..8].try_into().unwrap());
                let len = u64::from_le_bytes(v[8..].try_into().unwrap());
                if len > i64::MAX as u64 {
                    return EINVAL;
                }
                let len = (len as usize).min(MAX_IO);
                if len == 0 {
                    continue;
                }
                let done = match nr {
                    SYS_READV | SYS_PREADV => read_file(uc, get_state, fd, base, len, at),
                    _ => write_file(uc, get_state, fd, base, len, at),
                };
                match done {
                    Ok(n) => {
                        total += n;
                        at = at.map(|o| o + n as u64);
                        if n < len as i64 {
                            break;
                        }
                    }
                    Err(e) => return if total > 0 { total } else { e },
                }
            }
            total
        }
        SYS_FTRUNCATE => {
            let fd = args[0] as i32;
            let len = args[1];
            let (_, vfs) = get_state(uc.get_data_mut());
            vfs.ftruncate(fd, len)
        }
        SYS_BRK => {
            let (mem, _) = get_state(uc.get_data_mut());
            mem.brk(args[0]) as i64
        }
        SYS_MMAP => map_memory(uc, get_state, args).unwrap_or_else(|e| e),
        SYS_MUNMAP => unmap_memory(uc, get_state, args[0], args[1]).unwrap_or_else(|e| e),
        SYS_MREMAP => remap_memory(uc, get_state, args).unwrap_or_else(|e| e),
        SYS_MPROTECT | SYS_PKEY_MPROTECT => {
            execute_linux_mprotect(uc, args[0], args[1], args[2], &mut |d| get_state(d).0)
        }
        SYS_IOCTL => {
            let fd = args[0] as i32;
            let req = args[1];
            let argp = args[2];
            match req {
                FIONBIO => {
                    let mut val_buf = [0u8; 4];
                    if argp != 0 && uc.mem_read(argp, &mut val_buf).is_ok() {
                        let nb = u32::from_le_bytes(val_buf) != 0;
                        let (_, vfs) = get_state(uc.get_data_mut());
                        let _ = vfs.net.set_nonblocking(fd, nb);
                    }
                    0
                }
                SIOCGIFFLAGS => {
                    // IFF_UP (0x1) | IFF_BROADCAST (0x2) | IFF_RUNNING (0x40) | IFF_MULTICAST (0x1000)
                    if argp != 0 {
                        let flags: u16 = 0x1043;
                        let _ = uc.mem_write(argp + 16, &flags.to_le_bytes());
                    }
                    0
                }
                SIOCGIFADDR => {
                    if argp != 0 {
                        let ipv4 = get_state(uc.get_data_mut()).1.net.config.nic.ipv4;
                        let mut sa = [0u8; 16];
                        sa[0..2].copy_from_slice(&(AF_INET as u16).to_le_bytes());
                        sa[4..8].copy_from_slice(&ipv4);
                        let _ = uc.mem_write(argp + 16, &sa);
                    }
                    0
                }
                SIOCGIFNETMASK => {
                    if argp != 0 {
                        let mask = get_state(uc.get_data_mut()).1.net.config.nic.netmask;
                        let mut sa = [0u8; 16];
                        sa[0..2].copy_from_slice(&(AF_INET as u16).to_le_bytes());
                        sa[4..8].copy_from_slice(&mask);
                        let _ = uc.mem_write(argp + 16, &sa);
                    }
                    0
                }
                SIOCGIFHWADDR => {
                    if argp != 0 {
                        let mac = get_state(uc.get_data_mut()).1.net.config.nic.mac;
                        let mut sa = [0u8; 16];
                        sa[0..2].copy_from_slice(&1u16.to_le_bytes()); // ARPHRD_ETHER
                        sa[2..8].copy_from_slice(&mac);
                        let _ = uc.mem_write(argp + 16, &sa);
                    }
                    0
                }
                SIOCGIFCONF => {
                    // struct ifconf { int ifc_len; pad(4); void *ifc_buf; } (AArch64 = 16 bytes)
                    if argp != 0 {
                        let mut hdr = [0u8; 16];
                        if uc.mem_read(argp, &mut hdr).is_ok() {
                            let cap = i32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]).max(0) as usize;
                            let buf_ptr = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
                            let nic = get_state(uc.get_data_mut()).1.net.config.nic.clone();
                            // struct ifreq on AArch64 = 40 bytes (16B name + 24B union)
                            if buf_ptr != 0 && cap >= 40 {
                                let mut ifreq = [0u8; 40];
                                let nbytes = nic.name.as_bytes();
                                let nlen = nbytes.len().min(15);
                                ifreq[..nlen].copy_from_slice(&nbytes[..nlen]);
                                ifreq[16..18].copy_from_slice(&(AF_INET as u16).to_le_bytes());
                                ifreq[20..24].copy_from_slice(&nic.ipv4);
                                let _ = uc.mem_write(buf_ptr, &ifreq);
                                let _ = uc.mem_write(argp, &40i32.to_le_bytes());
                            } else {
                                let _ = uc.mem_write(argp, &40i32.to_le_bytes());
                            }
                        }
                    }
                    0
                }
                _ => {
                    const ENOTTY: i64 = -25;
                    let (_, vfs) = get_state(uc.get_data_mut());
                    match vfs.fd_path(fd) {
                        // Drivers are not modelled; ashmem is set up this way.
                        Some(path) if path.starts_with("/dev/") => 0,
                        Some(_) => ENOTTY,
                        None if vfs.net.contains_fd(fd) => 0,
                        None => EBADF,
                    }
                }
            }
        }
        SYS_FCNTL => {
            const O_CLOEXEC: u32 = 0x8_0000;
            const O_LARGEFILE: u32 = 0x2_0000;
            // O_CREAT, O_EXCL, O_NOCTTY, O_TRUNC and O_CLOEXEC are not kept as status flags.
            const NOT_STATUS: u32 = 0o1700 | O_CLOEXEC;
            let (fd, cmd, arg) = (args[0] as i32, args[1] as i32, args[2]);
            let (_, vfs) = get_state(uc.get_data_mut());
            let socket = vfs.net.contains_fd(fd);
            let flags = match vfs.fd_flags(fd) {
                Some(f) => f,
                None if socket => 2,
                None => return EBADF,
            };
            match cmd {
                0 | 1030 => vfs.dup_fd(fd, None), // F_DUPFD, F_DUPFD_CLOEXEC
                1 => i64::from(flags & O_CLOEXEC != 0), // F_GETFD
                3 if socket => (flags | if vfs.net.is_nonblocking(fd) { O_NONBLOCK } else { 0 }).into(),
                3 => (flags & !NOT_STATUS | O_LARGEFILE).into(), // F_GETFL
                4 => {
                    // F_SETFL
                    if socket {
                        vfs.net.set_nonblocking(fd, (arg as u32 & O_NONBLOCK) != 0);
                    }
                    0
                }
                5 => {
                    // F_GETLK: nobody holds a lock (F_UNLCK).
                    match write_user(uc, |d| get_state(d).0, arg, &2u16.to_le_bytes()) {
                        Ok(()) => 0,
                        Err(e) => e,
                    }
                }
                2 | 6 | 7 | 8 | 10 | 36..=38 | 1024 | 1033 => 0,
                9 | 11 => 0,
                1032 => 65536, // F_GETPIPE_SZ
                1031 => arg as i64,
                1034 => EINVAL, // F_GET_SEALS: only memfd has any
                _ => EINVAL,
            }
        }
        SYS_EVENTFD2 => {
            let initval = args[0];
            let flags = args[1] as u32;
            let (_, vfs) = get_state(uc.get_data_mut());
            let fd = vfs.alloc_raw_fd();
            vfs.net.create_eventfd(fd, initval, flags)
        }
        SYS_EPOLL_CREATE1 => {
            let (_, vfs) = get_state(uc.get_data_mut());
            let fd = vfs.alloc_raw_fd();
            vfs.net.create_epoll(fd)
        }
        SYS_EPOLL_CTL => {
            let epfd = args[0] as i32;
            let op = args[1] as i32;
            let fd = args[2] as i32;
            let ev_ptr = args[3];
            let (events, data) = if ev_ptr != 0 {
                // struct epoll_event on AArch64: u32 events (0..4) + u32 pad (4..8) + u64 data (8..16)
                let mut buf = [0u8; 16];
                if uc.mem_read(ev_ptr, &mut buf).is_ok() {
                    let ev = u32::from_le_bytes(buf[0..4].try_into().unwrap());
                    let dt = u64::from_le_bytes(buf[8..16].try_into().unwrap());
                    (ev, dt)
                } else {
                    (0, 0)
                }
            } else {
                (0, 0)
            };
            get_state(uc.get_data_mut())
                .1
                .net
                .epoll_ctl(epfd, op, fd, events, data)
        }
        SYS_EPOLL_PWAIT => {
            let epfd = args[0] as i32;
            let ev_ptr = args[1];
            let max_events = (args[2] as i32).max(0) as usize;
            let timeout_ms = args[3] as i32;
            let res = get_state(uc.get_data_mut())
                .1
                .net
                .epoll_wait(epfd, max_events, timeout_ms);
            match res {
                Ok(ready) => {
                    for (i, (ev, dt)) in ready.iter().enumerate() {
                        let mut buf = [0u8; 16];
                        buf[0..4].copy_from_slice(&ev.to_le_bytes());
                        buf[8..16].copy_from_slice(&dt.to_le_bytes());
                        let _ = uc.mem_write(ev_ptr + (i as u64) * 16, &buf);
                    }
                    ready.len() as i64
                }
                Err(e) => e,
            }
        }
        SYS_PIPE2 => {
            let fds_ptr = args[0];
            let flags = args[1] as u32;
            let (rfd, wfd, ret) = {
                let (_, vfs) = get_state(uc.get_data_mut());
                let rfd = vfs.alloc_raw_fd();
                let wfd = vfs.alloc_raw_fd();
                let ret = vfs.net.create_pipe(rfd, wfd, flags);
                (rfd, wfd, ret)
            };
            if ret == 0 && fds_ptr != 0 {
                let mut pair = [0u8; 8];
                pair[0..4].copy_from_slice(&rfd.to_le_bytes());
                pair[4..8].copy_from_slice(&wfd.to_le_bytes());
                if uc.mem_write(fds_ptr, &pair).is_err() {
                    return EFAULT;
                }
            }
            ret
        }
        SYS_PPOLL => {
            // ppoll(struct pollfd *fds, nfds_t nfds, const struct timespec *tmo_p, ...)
            let fds_ptr = args[0];
            let nfds = (args[1] as usize).min(1024);
            let tmo_ptr = args[2];
            let timeout_ms = if tmo_ptr != 0 {
                let mut ts = [0u8; 16];
                if uc.mem_read(tmo_ptr, &mut ts).is_ok() {
                    let secs = i64::from_le_bytes(ts[0..8].try_into().unwrap()).max(0);
                    let nsecs = i64::from_le_bytes(ts[8..16].try_into().unwrap()).max(0);
                    (secs.saturating_mul(1000) + nsecs / 1_000_000).min(i32::MAX as i64) as i32
                } else {
                    0
                }
            } else {
                -1
            };
            let mut items = Vec::with_capacity(nfds);
            for i in 0..nfds {
                let mut pfd = [0u8; 8];
                if uc.mem_read(fds_ptr + (i as u64) * 8, &mut pfd).is_ok() {
                    let fd = i32::from_le_bytes(pfd[0..4].try_into().unwrap());
                    let ev = u16::from_le_bytes(pfd[4..6].try_into().unwrap());
                    items.push((fd, ev));
                }
            }
            let vfs = get_state(uc.get_data_mut()).1;
            if timeout_ms != 0 && vfs.net.waits_for_other_process(&items) && vfs.process.child_waits() {
                let _ = CpuBackend::stop(uc);
                return 0;
            }
            let revents = vfs.net.poll_fds(&items, timeout_ms);
            let mut count = 0i64;
            for (i, &rev) in revents.iter().enumerate() {
                if rev != 0 {
                    count += 1;
                }
                let _ = uc.mem_write(fds_ptr + (i as u64) * 8 + 6, &rev.to_le_bytes());
            }
            count
        }
        SYS_SOCKET => {
            let domain = args[0] as i32;
            let sock_type = args[1] as i32;
            let protocol = args[2] as i32;
            let (_, vfs) = get_state(uc.get_data_mut());
            let fd = vfs.alloc_raw_fd();
            vfs.net.create_socket(fd, domain, sock_type, protocol)
        }
        SYS_SOCKETPAIR => {
            let sv_ptr = args[3];
            let (fd0, fd1, ret) = {
                let (_, vfs) = get_state(uc.get_data_mut());
                let fd0 = vfs.alloc_raw_fd();
                let fd1 = vfs.alloc_raw_fd();
                let ret = vfs.net.create_pipe(fd0, fd1, 0);
                (fd0, fd1, ret)
            };
            if ret == 0 && sv_ptr != 0 {
                let mut pair = [0u8; 8];
                pair[0..4].copy_from_slice(&fd0.to_le_bytes());
                pair[4..8].copy_from_slice(&fd1.to_le_bytes());
                let _ = uc.mem_write(sv_ptr, &pair);
            }
            ret
        }
        SYS_BIND => {
            let fd = args[0] as i32;
            let addr_ptr = args[1];
            let addr_len = (args[2] as usize).min(128);
            let mut sa = vec![0u8; addr_len];
            if uc.mem_read(addr_ptr, &mut sa).is_err() {
                return EFAULT;
            }
            let Some(sock_addr) = parse_sockaddr(&sa) else {
                return EINVAL;
            };
            get_state(uc.get_data_mut()).1.net.bind(fd, sock_addr)
        }
        SYS_LISTEN => {
            let fd = args[0] as i32;
            get_state(uc.get_data_mut()).1.net.listen(fd)
        }
        SYS_ACCEPT | SYS_ACCEPT4 => {
            let fd = args[0] as i32;
            let addr_ptr = args[1];
            let addrlen_ptr = args[2];
            let flags = if nr == SYS_ACCEPT4 { args[3] as i32 } else { 0 };
            let (new_fd, res) = {
                let (_, vfs) = get_state(uc.get_data_mut());
                let new_fd = vfs.alloc_raw_fd();
                let res = vfs.net.accept(fd, new_fd, flags);
                (new_fd, res)
            };
            match res {
                Ok(peer) => {
                    if addr_ptr != 0 {
                        let bytes = serialize_sockaddr(peer);
                        let _ = uc.mem_write(addr_ptr, &bytes);
                        if addrlen_ptr != 0 {
                            let _ = uc.mem_write(addrlen_ptr, &(bytes.len() as u32).to_le_bytes());
                        }
                    }
                    new_fd as i64
                }
                Err(e) => e,
            }
        }
        SYS_CONNECT => {
            let fd = args[0] as i32;
            let addr_ptr = args[1];
            let addr_len = (args[2] as usize).min(128);
            let mut sa = vec![0u8; addr_len];
            if uc.mem_read(addr_ptr, &mut sa).is_err() {
                return EFAULT;
            }
            let Some(sock_addr) = parse_sockaddr(&sa) else {
                return EINVAL;
            };
            get_state(uc.get_data_mut()).1.net.connect(fd, sock_addr)
        }
        SYS_GETSOCKNAME | SYS_GETPEERNAME => {
            let fd = args[0] as i32;
            let addr_ptr = args[1];
            let addrlen_ptr = args[2];
            let addr_opt = {
                let (_, vfs) = get_state(uc.get_data_mut());
                if nr == SYS_GETSOCKNAME {
                    vfs.net.local_addr(fd)
                } else {
                    vfs.net.peer_addr(fd)
                }
            };
            let Some(addr) = addr_opt else {
                return EINVAL;
            };
            let bytes = serialize_sockaddr(addr);
            if addr_ptr != 0 {
                let _ = uc.mem_write(addr_ptr, &bytes);
            }
            if addrlen_ptr != 0 {
                let _ = uc.mem_write(addrlen_ptr, &(bytes.len() as u32).to_le_bytes());
            }
            0
        }
        SYS_SENDTO => {
            let fd = args[0] as i32;
            let buf_ptr = args[1];
            let len = (args[2] as usize).min(1024 * 1024);
            let dest_ptr = args[4];
            let dest_len = (args[5] as usize).min(128);
            let mut data = vec![0u8; len];
            if len > 0 && uc.mem_read(buf_ptr, &mut data).is_err() {
                return EFAULT;
            }
            let dest = if dest_ptr != 0 && dest_len >= 8 {
                let mut sa = vec![0u8; dest_len];
                if uc.mem_read(dest_ptr, &mut sa).is_ok() {
                    parse_sockaddr(&sa)
                } else {
                    None
                }
            } else {
                None
            };
            get_state(uc.get_data_mut()).1.net.send(fd, &data, dest)
        }
        SYS_RECVFROM => {
            let fd = args[0] as i32;
            let buf_ptr = args[1];
            let len = (args[2] as usize).min(1024 * 1024);
            let src_ptr = args[4];
            let srclen_ptr = args[5];
            match get_state(uc.get_data_mut()).1.net.recv(fd, len) {
                Ok((data, peer)) => {
                    if !data.is_empty() && uc.mem_write(buf_ptr, &data).is_err() {
                        return EFAULT;
                    }
                    if let Some(peer_addr) = peer {
                        if src_ptr != 0 {
                            let bytes = serialize_sockaddr(peer_addr);
                            let _ = uc.mem_write(src_ptr, &bytes);
                            if srclen_ptr != 0 {
                                let _ =
                                    uc.mem_write(srclen_ptr, &(bytes.len() as u32).to_le_bytes());
                            }
                        }
                    }
                    data.len() as i64
                }
                Err(e) => e,
            }
        }
        SYS_SETSOCKOPT => 0,
        SYS_GETSOCKOPT => {
            // SO_ERROR 等默认返回 0（无错误）
            let optval_ptr = args[3];
            let optlen_ptr = args[4];
            if optval_ptr != 0 {
                let _ = uc.mem_write(optval_ptr, &0i32.to_le_bytes());
            }
            if optlen_ptr != 0 {
                let _ = uc.mem_write(optlen_ptr, &4u32.to_le_bytes());
            }
            0
        }
        SYS_SHUTDOWN => {
            let fd = args[0] as i32;
            let how = args[1] as i32;
            get_state(uc.get_data_mut()).1.net.shutdown(fd, how)
        }
        // The parent becomes the tracer, which works once. Nobody traces for real, and
        // `/proc/self/status` does not say so either: apps look there for a debugger.
        SYS_PTRACE => {
            const PTRACE_TRACEME: u64 = 0;
            let process = &mut get_state(uc.get_data_mut()).1.process;
            if args[0] == PTRACE_TRACEME && std::mem::replace(&mut process.traceme, true) {
                return EPERM;
            }
            0
        }
        // 虚拟时钟加速：`nanosleep(req, rem)` 不做真实宿主睡眠，直接将虚拟单调时钟快进对应纳秒；
        // 在协作式多线程模式下存在其他活跃线程时挂起当前线程，让其他线程先运行。
        SYS_NANOSLEEP => {
            let req_addr = args[0];
            let rem_addr = args[1];
            let mut ts = [0u8; 16];
            if req_addr == 0 || uc.mem_read(req_addr, &mut ts).is_err() {
                return -14; // -EFAULT
            }
            let sec = i64::from_le_bytes(ts[0..8].try_into().unwrap_or([0; 8]));
            let nsec = i64::from_le_bytes(ts[8..16].try_into().unwrap_or([0; 8]));
            if sec < 0 || !(0..1_000_000_000).contains(&nsec) {
                return EINVAL;
            }
            let delta_ns = (sec as u64)
                .saturating_mul(1_000_000_000)
                .saturating_add(nsec as u64);
            let park = {
                let (_, vfs) = get_state(uc.get_data_mut());
                if vfs.coop.should_park_sleep() {
                    let wake_ns = vfs.clock_nanos().saturating_add(delta_ns);
                    vfs.coop
                        .request_yield(CoopYieldKind::Sleep { wake_ns, rem_addr }, false);
                    true
                } else {
                    vfs.advance_clock_nanos(delta_ns);
                    false
                }
            };
            if rem_addr != 0 && rem_addr != req_addr {
                let _ = uc.mem_write(rem_addr, &[0u8; 16]);
            }
            if park {
                let _ = CpuBackend::stop(uc);
            }
            0
        }
        // 单线程/协作式 futex
        SYS_FUTEX => {
            // futex(uaddr, op, val, timeout/val2, uaddr2, val3)
            let uaddr = args[0];
            let raw_op = args[1] as u32;
            let op = raw_op & 0x7F; // 去除 FUTEX_PRIVATE_FLAG (128) 与 FUTEX_CLOCK_REALTIME (256)
            let clock_realtime = (raw_op & 256) != 0;
            let val = args[2] as u32;
            let coop_enabled = get_state(uc.get_data_mut()).1.coop.enabled;
            if !coop_enabled {
                match op {
                    // FUTEX_WAIT (0) / FUTEX_WAIT_BITSET (9)
                    0 | 9 => {
                        let mut cur = [0u8; 4];
                        if uc.mem_read(uaddr, &mut cur).is_err() {
                            return EFAULT;
                        }
                        if u32::from_le_bytes(cur) != val {
                            return -11; // -EAGAIN
                        }
                        0
                    }
                    // FUTEX_WAKE (1) / FUTEX_WAKE_BITSET (10)
                    1 | 10 => 1,
                    _ => 0,
                }
            } else {
                match op {
                    // FUTEX_WAIT (0) / FUTEX_WAIT_BITSET (9)
                    0 | 9 => {
                        let mut cur = [0u8; 4];
                        if uc.mem_read(uaddr, &mut cur).is_err() {
                            return EFAULT;
                        }
                        if u32::from_le_bytes(cur) != val {
                            return -11; // -EAGAIN
                        }
                        let bitset = if op == 9 { args[5] as u32 } else { u32::MAX };
                        if bitset == 0 {
                            return EINVAL;
                        }
                        let timeout_ptr = args[3];
                        let deadline_ns = if timeout_ptr != 0 {
                            let mut ts = [0u8; 16];
                            if uc.mem_read(timeout_ptr, &mut ts).is_err() {
                                return EFAULT;
                            }
                            let sec = i64::from_le_bytes(ts[0..8].try_into().unwrap_or([0; 8]));
                            let nsec = i64::from_le_bytes(ts[8..16].try_into().unwrap_or([0; 8]));
                            if sec < 0 || !(0..1_000_000_000).contains(&nsec) {
                                return EINVAL;
                            }
                            let ts_ns = (sec as u64)
                                .saturating_mul(1_000_000_000)
                                .saturating_add(nsec as u64);
                            let (_, vfs) = get_state(uc.get_data_mut());
                            let mono = vfs.clock_nanos();
                            let dl = if op == 0 {
                                mono.saturating_add(ts_ns)
                            } else if clock_realtime {
                                let rt = vfs.realtime_clock_nanos();
                                mono.saturating_add(ts_ns.saturating_sub(rt))
                            } else {
                                ts_ns
                            };
                            if dl <= mono {
                                return -110; // -ETIMEDOUT
                            }
                            Some(dl)
                        } else {
                            None
                        };
                        {
                            let (_, vfs) = get_state(uc.get_data_mut());
                            let tid = vfs.tid;
                            vfs.coop.futex_enqueue(uaddr, tid, bitset);
                            vfs.coop.request_yield(
                                CoopYieldKind::BlockFutex {
                                    uaddr,
                                    bitset,
                                    deadline_ns,
                                },
                                false,
                            );
                        }
                        let _ = CpuBackend::stop(uc);
                        0
                    }
                    // FUTEX_WAKE (1) / FUTEX_WAKE_BITSET (10)
                    1 | 10 => {
                        let bitset = if op == 10 { args[5] as u32 } else { u32::MAX };
                        if bitset == 0 {
                            return EINVAL;
                        }
                        let (_, vfs) = get_state(uc.get_data_mut());
                        vfs.coop.futex_wake(uaddr, val as usize, bitset) as i64
                    }
                    // FUTEX_REQUEUE (3) / FUTEX_CMP_REQUEUE (4)
                    3 | 4 => {
                        if op == 4 {
                            let mut cur = [0u8; 4];
                            if uc.mem_read(uaddr, &mut cur).is_err() {
                                return EFAULT;
                            }
                            if u32::from_le_bytes(cur) != args[5] as u32 {
                                return -11; // -EAGAIN
                            }
                        }
                        let (_, vfs) = get_state(uc.get_data_mut());
                        let (woken, requeued) =
                            vfs.coop
                                .futex_requeue(uaddr, args[4], val as usize, args[3] as usize);
                        if op == 4 {
                            (woken + requeued) as i64
                        } else {
                            woken as i64
                        }
                    }
                    _ => 0,
                }
            }
        }
        SYS_SYSINFO => {
            // sysinfo(struct sysinfo *info)
            let info_ptr = args[0];
            if info_ptr == 0 {
                return -14; // -EFAULT
            }
            let info_buf = {
                let (_, vfs) = get_state(uc.get_data_mut());
                build_linux_sysinfo(vfs)
            };
            if uc.mem_write(info_ptr, &info_buf).is_err() {
                return -14; // -EFAULT
            }
            0
        }
        SYS_CLOCK_GETTIME => {
            // clock_gettime(clk_id, struct timespec *tp) -> { tv_sec: i64, tv_nsec: i64 }
            let clk_id = args[0] as i32;
            let tp_addr = args[1];
            {
                let (_, vfs) = get_state(uc.get_data_mut());
                if let Err(e) = vfs.clock_resolution_ns(clk_id) {
                    return e;
                }
            }
            if tp_addr == 0 {
                return -14; // -EFAULT
            }
            let ns = {
                let (_, vfs) = get_state(uc.get_data_mut());
                match vfs.current_clock_ns_for_id(clk_id) {
                    Ok(v) => v,
                    Err(e) => return e,
                }
            };
            let sec = (ns / 1_000_000_000) as i64;
            let nsec = (ns % 1_000_000_000) as i64;
            let mut buf = [0u8; 16];
            buf[0..8].copy_from_slice(&sec.to_le_bytes());
            buf[8..16].copy_from_slice(&nsec.to_le_bytes());
            if uc.mem_write(tp_addr, &buf).is_err() {
                return -14; // -EFAULT
            }
            0
        }
        SYS_CLOCK_GETRES => {
            // clock_getres(clk_id, struct timespec *res) -> 1ns 分辨率（_COARSE 为 1ms）
            let clk_id = args[0] as i32;
            let res_addr = args[1];
            let res_ns = {
                let (_, vfs) = get_state(uc.get_data_mut());
                match vfs.clock_resolution_ns(clk_id) {
                    Ok(v) => v,
                    Err(e) => return e,
                }
            };
            if res_addr != 0 {
                let mut buf = [0u8; 16];
                buf[0..8].copy_from_slice(&0i64.to_le_bytes());
                buf[8..16].copy_from_slice(&(res_ns as i64).to_le_bytes());
                if uc.mem_write(res_addr, &buf).is_err() {
                    return -14; // -EFAULT
                }
            }
            0
        }
        SYS_CLOCK_NANOSLEEP => {
            // clock_nanosleep(clk_id, flags, const struct timespec *req, struct timespec *rem)
            let clk_id = args[0] as i32;
            let flags = args[1] as u32;
            let req_addr = args[2];
            let rem_addr = args[3];
            {
                let (_, vfs) = get_state(uc.get_data_mut());
                if let Err(e) = vfs.validate_clock_nanosleep_id(clk_id) {
                    return e;
                }
            }
            let mut ts = [0u8; 16];
            if req_addr == 0 || uc.mem_read(req_addr, &mut ts).is_err() {
                return -14; // -EFAULT
            }
            let sec = i64::from_le_bytes(ts[0..8].try_into().unwrap_or([0; 8]));
            let nsec = i64::from_le_bytes(ts[8..16].try_into().unwrap_or([0; 8]));
            if sec < 0 || !(0..1_000_000_000).contains(&nsec) {
                return EINVAL;
            }
            let req_ns = (sec as u64)
                .saturating_mul(1_000_000_000)
                .saturating_add(nsec as u64);
            let abs_time = (flags & 1) != 0;
            let park = {
                let (_, vfs) = get_state(uc.get_data_mut());
                if vfs.coop.should_park_sleep() {
                    let now_clk = match vfs.current_clock_ns_for_id(clk_id) {
                        Ok(v) => v,
                        Err(e) => return e,
                    };
                    let delta = if abs_time {
                        req_ns.saturating_sub(now_clk)
                    } else {
                        req_ns
                    };
                    if delta > 0 {
                        let wake_ns = vfs.clock_nanos().saturating_add(delta);
                        vfs.coop
                            .request_yield(CoopYieldKind::Sleep { wake_ns, rem_addr }, false);
                        true
                    } else {
                        false
                    }
                } else {
                    if let Err(e) = vfs.clock_nanosleep(clk_id, abs_time, req_ns) {
                        return e;
                    }
                    false
                }
            };
            if !abs_time && rem_addr != 0 && rem_addr != req_addr {
                let _ = uc.mem_write(rem_addr, &[0u8; 16]);
            }
            if park {
                let _ = CpuBackend::stop(uc);
            }
            0
        }
        SYS_GETTIMEOFDAY => {
            let tv_addr = args[0];
            let tz_addr = args[1];
            let ns = {
                let (_, vfs) = get_state(uc.get_data_mut());
                vfs.current_clock_ns_for_id(0).unwrap_or(vfs.mono_clock_ns)
            };
            let sec = (ns / 1_000_000_000) as i64;
            let usec = ((ns % 1_000_000_000) / 1_000) as i64;
            let mut buf = [0u8; 16];
            buf[0..8].copy_from_slice(&sec.to_le_bytes());
            buf[8..16].copy_from_slice(&usec.to_le_bytes());
            if tv_addr != 0 && uc.mem_write(tv_addr, &buf).is_err() {
                return -14; // -EFAULT
            }
            if tz_addr != 0 && uc.mem_write(tz_addr, &[0u8; 8]).is_err() {
                return -14; // -EFAULT
            }
            0
        }
        SYS_GETRANDOM => {
            let buf_addr = args[0];
            let count = (args[1] as usize).min(1024 * 1024);
            let mut out = vec![0u8; count];
            {
                let (_, vfs) = get_state(uc.get_data_mut());
                vfs.fill_random(&mut out);
            }
            if let Err(e) = write_user(uc, |d| get_state(d).0, buf_addr, &out) {
                return e;
            }
            count as i64
        }
        SYS_UNAME => {
            // struct utsname: 6 个 65 字节字段 (sysname, nodename, release, version, machine, domainname)
            let buf_addr = args[0];
            let (release, version) = {
                let (_, vfs) = get_state(uc.get_data_mut());
                let dp = vfs.device_profile();
                (dp.kernel_release.clone(), dp.kernel_version.clone())
            };
            let mut uts = [0u8; 65 * 6];
            let fields = [
                "Linux",
                "localhost",
                release.as_str(),
                version.as_str(),
                "aarch64",
                "localdomain", // init.rc
            ];
            for (i, f) in fields.iter().enumerate() {
                let off = i * 65;
                let copy_len = f.len().min(64);
                uts[off..off + copy_len].copy_from_slice(&f.as_bytes()[..copy_len]);
            }
            if let Err(e) = write_user(uc, |d| get_state(d).0, buf_addr, &uts) {
                return e;
            }
            0
        }
        SYS_CLONE if (args[0] & 0x100 != 0) && (args[0] & 0x4000 == 0) => {
            // Raw thread creation: clone(flags, child_stack, ptid, tls, ctid) with CLONE_VM.
            let coop_enabled = get_state(uc.get_data_mut()).1.coop.enabled;
            if !coop_enabled {
                return ENOSYS;
            }
            const CLONE_SETTLS: u64 = 0x0008_0000;
            const CLONE_PARENT_SETTID: u64 = 0x0010_0000;
            const CLONE_CHILD_CLEARTID: u64 = 0x0020_0000;
            const CLONE_CHILD_SETTID: u64 = 0x0100_0000;
            let (flags, child_stack, ptid_ptr, tls, ctid_ptr) =
                (args[0], args[1], args[2], args[3], args[4]);
            let Ok(mut child_ctx) = capture_generic_context(uc) else {
                return EINVAL;
            };
            let (tid, parent_errno_addr) = {
                let (_, vfs) = get_state(uc.get_data_mut());
                let tid = vfs.coop.alloc_tid(vfs.pid);
                vfs.inherit_thread_state(vfs.tid, tid);
                let eaddr = vfs
                    .coop
                    .threads
                    .get(&vfs.tid)
                    .map_or(crate::cpu::TLS_BASE + 0x2000, |t| t.errno_addr);
                (tid, eaddr)
            };
            if (flags & CLONE_PARENT_SETTID) != 0 && ptid_ptr != 0 {
                let _ = uc.mem_write(ptid_ptr, &tid.to_le_bytes());
            }
            if (flags & CLONE_CHILD_SETTID) != 0 && ctid_ptr != 0 {
                let _ = uc.mem_write(ctid_ptr, &tid.to_le_bytes());
            }
            child_ctx.x[0] = 0; // Child sees return value 0.
            if child_stack != 0 {
                child_ctx.sp = child_stack;
            }
            if (flags & CLONE_SETTLS) != 0 {
                child_ctx.tpidr_el0 = tls;
            }
            let clear_child_tid = if (flags & CLONE_CHILD_CLEARTID) != 0 {
                ctid_ptr
            } else {
                0
            };
            let child_tls = child_ctx.tpidr_el0;
            let child_sp = child_ctx.sp;
            {
                let (_, vfs) = get_state(uc.get_data_mut());
                vfs.coop.spawn_raw_clone(
                    tid,
                    child_ctx,
                    clear_child_tid,
                    child_sp,
                    child_tls,
                    parent_errno_addr,
                );
            }
            tid as i64
        }
        SYS_CLONE3 => {
            // clone3(struct clone_args *cl_args, size_t size)
            let coop_enabled = get_state(uc.get_data_mut()).1.coop.enabled;
            let (cl_args_ptr, size) = (args[0], args[1] as usize);
            if cl_args_ptr == 0 || size < 64 {
                return EINVAL;
            }
            let mut raw = [0u8; 64];
            if uc.mem_read(cl_args_ptr, &mut raw).is_err() {
                return EFAULT;
            }
            let u64_at = |off: usize| u64::from_le_bytes(raw[off..off + 8].try_into().unwrap());
            let flags = u64_at(0);
            let child_tid_ptr = u64_at(16);
            let parent_tid_ptr = u64_at(24);
            let stack = u64_at(40);
            let stack_size = u64_at(48);
            let tls = u64_at(56);
            if (flags & 0x100) == 0 || (flags & 0x4000) != 0 {
                // Fork-style clone3
                return i64::from(get_state(uc.get_data_mut()).1.pid) + 1;
            }
            if !coop_enabled {
                return ENOSYS;
            }
            const CLONE_SETTLS: u64 = 0x0008_0000;
            const CLONE_PARENT_SETTID: u64 = 0x0010_0000;
            const CLONE_CHILD_CLEARTID: u64 = 0x0020_0000;
            const CLONE_CHILD_SETTID: u64 = 0x0100_0000;
            let Ok(mut child_ctx) = capture_generic_context(uc) else {
                return EINVAL;
            };
            let (tid, parent_errno_addr) = {
                let (_, vfs) = get_state(uc.get_data_mut());
                let tid = vfs.coop.alloc_tid(vfs.pid);
                vfs.inherit_thread_state(vfs.tid, tid);
                let eaddr = vfs
                    .coop
                    .threads
                    .get(&vfs.tid)
                    .map_or(crate::cpu::TLS_BASE + 0x2000, |t| t.errno_addr);
                (tid, eaddr)
            };
            if (flags & CLONE_PARENT_SETTID) != 0 && parent_tid_ptr != 0 {
                let _ = uc.mem_write(parent_tid_ptr, &tid.to_le_bytes());
            }
            if (flags & CLONE_CHILD_SETTID) != 0 && child_tid_ptr != 0 {
                let _ = uc.mem_write(child_tid_ptr, &tid.to_le_bytes());
            }
            child_ctx.x[0] = 0;
            if stack != 0 {
                child_ctx.sp = stack.wrapping_add(stack_size) & !0xf;
            }
            if (flags & CLONE_SETTLS) != 0 {
                child_ctx.tpidr_el0 = tls;
            }
            let clear_child_tid = if (flags & CLONE_CHILD_CLEARTID) != 0 {
                child_tid_ptr
            } else {
                0
            };
            let child_tls = child_ctx.tpidr_el0;
            let child_sp = child_ctx.sp;
            {
                let (_, vfs) = get_state(uc.get_data_mut());
                vfs.coop.spawn_raw_clone(
                    tid,
                    child_ctx,
                    clear_child_tid,
                    child_sp,
                    child_tls,
                    parent_errno_addr,
                );
            }
            tid as i64
        }
        SYS_EXIT => {
            let thread_exit = {
                let (_, vfs) = get_state(uc.get_data_mut());
                if vfs.coop.enabled {
                    let is_worker = vfs.coop.threads.get(&vfs.tid).is_some_and(|t| !t.is_main);
                    if is_worker || vfs.coop.has_other_live_threads() {
                        vfs.coop.request_yield(
                            CoopYieldKind::ThreadExit {
                                retval: args[0],
                                is_raw_exit: true,
                            },
                            false,
                        );
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            };
            if !thread_exit {
                get_state(uc.get_data_mut()).1.process.child_exits(args[0] as i32);
            }
            let _ = CpuBackend::stop(uc);
            0
        }
        SYS_EXIT_GROUP => {
            let vfs = get_state(uc.get_data_mut()).1;
            if !vfs.process.child_exits(args[0] as i32) {
                vfs.coop.exit_req = Some(format!("exit_group({})", args[0] as i32));
            }
            let _ = CpuBackend::stop(uc);
            0
        }
        _ => {
            if let Some(ret) = super::process_calls::process_syscall(uc, nr, args, get_state) {
                return ret;
            }
            let (_, vfs) = get_state(uc.get_data_mut());
            vfs.diag().record_missing_syscall(nr);
            vfs.breadcrumbs()
                .push(format!("[SVC ENOSYS] nr={nr} (x0=0x{:x})", args[0]));
            tracing::warn!(target: "runidbg::syscall", nr, x0 = format_args!("0x{:x}", args[0]), "未实现的 ARM64 Syscall");
            ENOSYS
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emulator::AndroidEmulator;

    #[test]
    fn shared_mmap_flush_and_reload_respect_write_prot() {
        let mut emu = AndroidEmulator::builder()
            .package_name("com.example.test")
            .build()
            .unwrap();
        let cpu = emu.cpu_mut();
        let path_rw = "/data/data/com.example.test/rw.bin".to_string();
        let path_ro = "/data/data/com.example.test/ro.bin".to_string();
        cpu.get_data_mut().vfs.add_overlay_file(&path_rw, b"AAAA".to_vec());
        cpu.get_data_mut().vfs.add_overlay_file(&path_ro, b"BBBB".to_vec());
        let (addr_rw, addr_ro) = {
            let mut mem = std::mem::replace(&mut cpu.get_data_mut().mem, MemoryManager::new(0, 0));
            let (addr_rw, _) = mem
                .map_labeled(cpu, 0x0072_b000_0000, 4096, Prot::READ | Prot::WRITE, "[rw]", 0)
                .unwrap();
            let (addr_ro, _) = mem
                .map_labeled(cpu, 0x0072_b000_1000, 4096, Prot::READ, "[ro]", 0)
                .unwrap();
            cpu.get_data_mut().mem = mem;
            (addr_rw, addr_ro)
        };
        cpu.mem_write(addr_rw, b"WXYZ").unwrap();
        cpu.mem_write(addr_ro, b"NOPE").unwrap();
        cpu.get_data_mut().vfs.process.mmap_backings.insert(
            addr_rw,
            MmapFileBacking { path: path_rw.clone(), offset: 0, len: 4 },
        );
        cpu.get_data_mut().vfs.process.mmap_backings.insert(
            addr_ro,
            MmapFileBacking { path: path_ro.clone(), offset: 0, len: 4 },
        );

        flush_shared_mmap_backings(cpu, &mut |d| (&mut d.mem, &mut d.vfs));
        assert_eq!(
            cpu.get_data().vfs.read_at_path(&path_rw, 0, 4).as_deref(),
            Some(b"WXYZ".as_slice())
        );
        // Read-only mapping must NOT overwrite the backing file.
        assert_eq!(
            cpu.get_data().vfs.read_at_path(&path_ro, 0, 4).as_deref(),
            Some(b"BBBB".as_slice())
        );

        cpu.get_data_mut().vfs.write_at_path(&path_rw, 0, b"1234");
        reload_shared_mmap_backings(cpu, &mut |d| (&mut d.mem, &mut d.vfs));
        let mut out = [0u8; 4];
        cpu.mem_read(addr_rw, &mut out).unwrap();
        assert_eq!(&out, b"1234");
    }
}
