use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use unicorn_engine::unicorn_const::Prot;
use unicorn_engine::{RegisterARM64, UcHookId, Unicorn};

use crate::calllog::ArgRegisters;
use crate::backend::{BackendWithData, CpuBackend, ARM64_SVC_HLE_INSN};

use crate::error::EmuResult;
use crate::loader::linker::ModuleIdentity;
use crate::loader::pthread::{self, PendingThread};
pub use crate::loader::pthread::PthreadAttrOp;
use crate::memory::{
    align_up, read_guest_cstr, read_guest_cstr_bytes, read_guest_u64, MemoryManager,
    PAGE_SIZE,
};
use crate::os::syscall as sys;
use crate::os::vfs::VirtualFs;
use crate::loader::{layout, process_image, sys_stubs};

/// HLE 跳板区基址与大小（64KB，每槽 4 字节，位于 `libc.so` 代码段内）
pub const TRAMPOLINE_BASE: u64 = layout::LIBC_BASE + layout::LIBC_SLOTS;
pub const TRAMPOLINE_SIZE: u64 = layout::LIBC_SLOTS_SIZE;

/// HLE 数据符号区基址与大小（1MB，可读可写，专供 libc 数据符号与未实现 `STT_OBJECT` 兜底，与 RX 跳板区严格隔离）
/// 即 `libc.so` 的 `.bss`
pub const HLE_DATA_BASE: u64 = layout::LIBC_BASE + layout::LIBC_BSS;
pub const HLE_DATA_SIZE: u64 = layout::LIBC_BSS_SIZE;

/// ARM64 `RET` 指令机器码（所有跳板槽位均填充此指令，Hook 执行完原生逻辑后直接返回调用方）
const ARM64_RET_INSN: u32 = 0xD65F_03C0;

/// 内置高频 libc / Bionic / pthread / zlib HLE 劫持动作
#[derive(Debug, Clone)]
pub enum HleBuiltin {
    // 堆分配
    Malloc,
    Calloc,
    Realloc,
    PosixMemalign,
    AlignedNew,
    MallocUsableSize,
    Free,
    // 内存操作
    Memcpy,
    Memmove,
    Memset,
    Memcmp,
    Memchr,
    Memrchr,
    Memmem,
    Bzero,
    // 字符串操作
    Strlen,
    Strnlen,
    Strcmp,
    Strncmp,
    Strcasecmp,
    Strncasecmp,
    Strcpy,
    Strncpy,
    Strcat,
    Strncat,
    Strlcpy,
    Strlcat,
    Stpcpy,
    Stpncpy,
    Strchr,
    Strrchr,
    Strstr,
    Strcasestr,
    Strspn,
    Strcspn,
    Strdup,
    Strndup,
    Strtok,
    StrtokR,
    Regcomp,
    Regexec,
    Regerror,
    Regfree,
    Strerror,
    // 格式化与转换
    Snprintf,
    SnprintfChk,
    Sprintf,
    SprintfChk,
    Asprintf,
    Vasprintf,
    Sscanf,
    Vsnprintf,
    VsnprintfChk,
    Vsprintf,
    VsprintfChk,
    Atoi,
    Atol,
    Strtol,
    Strtoul,
    Strtod,
    Strtof,
    // POSIX 文件与内存映射（由 VirtualFs 支撑）
    Open,
    Close,
    Lseek,
    Fstat,
    Stat,
    Lstat,
    Ftruncate,
    Access,
    Mkdir,
    Unlink,
    Rename,
    Readlink,
    Readlinkat,
    Realpath,
    Getcwd,
    Uname,
    Getrandom,
    Statfs,
    Fstatfs,
    Dup,
    Dup2,
    MemfdCreate,
    ClearCache,
    // Android / 系统 / zlib 杂项
    SystemPropertyGet,
    AndroidLogPrint,
    Errno,
    Getauxval,
    JniGetCreatedJavaVms,
    AndroidRuntimeGetJavaVm,
    AndroidRuntimeGetJniEnv,
    Getpagesize,
    Sysconf,
    Crc32,
    Arc4Random,
    Arc4RandomBuf,
    Rand,
    Srand,
    Getpid,
    Getppid,
    Gettid,
    Getuid,
    /// The function is this system call, with the same arguments.
    Sys(u64),
    /// This system call with these arguments, whatever the caller passed.
    SysWith(u64, [u64; 2]),
    Chmod,
    /// Changes nothing, but its system calls can be refused.
    Chown,
    Fchown,
    Alarm,
    Getpriority,
    SchedGetaffinity,
    SchedGetcpu,
    SchedCpucount,
    Raise,
    Killpg,
    Clock,
    Faccessat,
    /// The value `sysconf` has under this number.
    SysconfValue(i32),
    Getenv,
    Setenv,
    Unsetenv,
    Time,
    ClockGettime,
    ClockGetres,
    ClockNanosleep,
    TimespecGet,
    Gettimeofday,
    LocaltimeR,
    GmtimeR,
    Localtime,
    Gmtime,
    Mktime,
    Timegm,
    Tzset,
    Sleep,
    Usleep,
    Nanosleep,
    Syscall,
    CxaAtexit,
    CxaGuardAcquire,
    CxaGuardRelease,
    CxaGuardAbort,
    NoopZero,
    Localeconv,
    StackChkFail,
    Abort,
    Exit,
    // Process-control libc calls. A single-process deterministic emulator cannot
    // fork/exec/wait; these model the device-faithful benign outcome so packer
    // anti-debug/launcher code takes the normal (undebugged, parent) branch.
    Fork,
    /// libc's `clone`, whose child calls a function: only the parent goes on.
    CloneParent,
    WaitpidStub,
    ExecFail,
    // Integer absolute value (pure).
    Abs,
    Llabs,
    Memalign,
    Printf,
    Fprintf,
    Ctype(&'static str),
    MathUnaryF64(&'static str),
    MathBinaryF64(&'static str),
    // Pthread 协作式线程与 TLS
    PthreadSelf,
    PthreadOnce,
    PthreadKeyCreate,
    PthreadKeyDelete,
    PthreadSetSpecific,
    PthreadGetSpecific,
    PthreadCreate,
    PthreadJoin,
    PthreadDetach,
    PthreadExit,
    PthreadEqual,
    PthreadGettid,
    PthreadKill,
    PthreadSetname,
    PthreadGetname,
    PthreadGetattr,
    PthreadAttr(PthreadAttrOp),
    PthreadMutexInit,
    PthreadMutexLock,
    PthreadMutexTrylock,
    PthreadMutexUnlock,
    PthreadMutexDestroy,
    PthreadMutexattrInit,
    PthreadMutexattrSettype,
    PthreadMutexattrDestroy,
    PthreadCondInit,
    PthreadCondWait,
    PthreadCondTimedwait,
    PthreadCondSignal,
    PthreadCondBroadcast,
    PthreadCondDestroy,
    PthreadCondattrInit,
    PthreadCondattrSetclock,
    PthreadCondattrGetclock,
    PthreadCondattrDestroy,
    PthreadRwlockInit,
    PthreadRwlockRdlock,
    PthreadRwlockTryrdlock,
    PthreadRwlockWrlock,
    PthreadRwlockTrywrlock,
    PthreadRwlockUnlock,
    PthreadRwlockDestroy,
    SemInit,
    SemDestroy,
    SemWait,
    SemTrywait,
    SemTimedwait,
    SemPost,
    SemGetvalue,
    // 非局部跳转与信号处理
    Setjmp,
    Longjmp,
    Sigaction,
    Signal,
    Sigprocmask,
    Sigemptyset,
    Sigfillset,
    Sigaddset,
    Sigdelset,
    Sigismember,
    // Android NDK AAssetManager (libandroid.so)
    AAssetManagerFromJava,
    AAssetManagerOpen,
    AAssetManagerOpenDir,
    AAssetRead,
    AAssetSeek,
    AAssetGetLength,
    AAssetGetRemainingLength,
    AAssetGetBuffer,
    AAssetClose,
    AAssetDirGetNextFileName,
    AAssetDirRewind,
    AAssetDirClose,
    // zlib (libz.so)
    Adler32,
    CompressBound,
    Compress,
    Compress2,
    Uncompress,
    Uncompress2,
    DeflateInit,
    DeflateInit2,
    Deflate,
    DeflateEnd,
    DeflateReset,
    DeflateBound,
    InflateInit,
    InflateInit2,
    Inflate,
    InflateEnd,
    InflateReset,
    InflateReset2,
    // POSIX Socket / EventLoop / DNS / 虚拟网卡 HLE
    Socket,
    Bind,
    Listen,
    Accept,
    Connect,
    Send,
    Sendto,
    Recv,
    Recvfrom,
    Shutdown,
    Setsockopt,
    Getsockopt,
    Getsockname,
    Getpeername,
    Poll,
    EpollCreate1,
    EpollCtl,
    EpollWait,
    Eventfd,
    Pipe,
    Getaddrinfo,
    Freeaddrinfo,
    InetPton,
    InetNtop,
    Htons,
    Htonl,
    Getifaddrs,
    Freeifaddrs,
    // C stdio (FILE*) 完整 HLE（直连 VirtualFs FD 表）
    Fopen,
    Fdopen,
    Freopen,
    Fclose,
    Fread,
    Fwrite,
    Fgets,
    FgetsChk,
    Fputs,
    Puts,
    Putchar,
    Fgetc,
    Fputc,
    Ungetc,
    Fseek,
    Ftell,
    Rewind,
    Feof,
    Ferror,
    Clearerr,
    Fflush,
    Fileno,
    Fscanf,
    Getline,
    Getdelim,
    Lrand48,
    Mrand48,
    Srand48,
    Drand48,
    // 动态链接器运行时 API
    Dlopen,
    Dlsym,
    Dlclose,
    Dlerror,
    Dladdr,
    DlIteratePhdr,
    // 目录遍历 API
    Opendir,
    Readdir,
    Closedir,
    Rewinddir,
    // Bionic 新版系统属性 API
    SystemPropertyFind,
    SystemPropertyRead,
    SystemPropertyReadCallback,
    // 进程管道 stdio API
    Popen,
    Pclose,
    // 轻量 libEGL / libGLESv2 桩（关联 DeviceProfile 返回真实 GPU 指纹）
    EglGetDisplay,
    EglInitialize,
    EglChooseConfig,
    EglCreateContext,
    EglCreatePbufferSurface,
    EglMakeCurrent,
    EglSimpleTrue,
    EglGetError,
    EglQueryString,
    GlGetString,
    GlGetIntegerv,
    // 未实现的外部符号占位桩（触发时打印告警并返回 0，避免直接跳空指针崩溃）
    UnimplementedStub(String),
}

impl HleBuiltin {
    /// 按标准 C / Bionic 符号名匹配内置 HLE 实现
    pub fn from_symbol(name: &str) -> Option<Self> {
        match name {
            "malloc" | "_Znwm" | "_Znam" | "_ZnwmRKSt9nothrow_t" | "_ZnamRKSt9nothrow_t" => Some(Self::Malloc),
            "calloc" => Some(Self::Calloc),
            "realloc" => Some(Self::Realloc),
            "posix_memalign" => Some(Self::PosixMemalign),
            "_ZnwmSt11align_val_t"
            | "_ZnamSt11align_val_t"
            | "_ZnwmSt11align_val_tRKSt9nothrow_t"
            | "_ZnamSt11align_val_tRKSt9nothrow_t" => Some(Self::AlignedNew),
            "malloc_usable_size" => Some(Self::MallocUsableSize),
            "free"
            | "_ZdlPv"
            | "_ZdaPv"
            | "_ZdlPvm"
            | "_ZdaPvm"
            | "_ZdlPvSt11align_val_t"
            | "_ZdaPvSt11align_val_t"
            | "_ZdlPvmSt11align_val_t"
            | "_ZdaPvmSt11align_val_t"
            | "_ZdlPvRKSt9nothrow_t"
            | "_ZdaPvRKSt9nothrow_t" => Some(Self::Free),
            "memcpy" | "__memcpy_chk" => Some(Self::Memcpy),
            "memmove" | "__memmove_chk" => Some(Self::Memmove),
            "memset" | "__memset_chk" => Some(Self::Memset),
            "memcmp" => Some(Self::Memcmp),
            "memchr" | "__memchr_chk" => Some(Self::Memchr),
            "memrchr" | "__memrchr_chk" => Some(Self::Memrchr),
            "memmem" => Some(Self::Memmem),
            "bzero" => Some(Self::Bzero),
            "strlen" | "__strlen_chk" => Some(Self::Strlen),
            "strnlen" => Some(Self::Strnlen),
            "strcmp" => Some(Self::Strcmp),
            "strncmp" => Some(Self::Strncmp),
            "strcasecmp" => Some(Self::Strcasecmp),
            "strncasecmp" => Some(Self::Strncasecmp),
            "strcpy" | "__strcpy_chk" => Some(Self::Strcpy),
            "strncpy" | "__strncpy_chk" | "__strncpy_chk2" => Some(Self::Strncpy),
            "strcat" | "__strcat_chk" => Some(Self::Strcat),
            "strncat" | "__strncat_chk" => Some(Self::Strncat),
            "strlcpy" | "__strlcpy_chk" => Some(Self::Strlcpy),
            "strlcat" | "__strlcat_chk" => Some(Self::Strlcat),
            "stpcpy" | "__stpcpy_chk" => Some(Self::Stpcpy),
            "stpncpy" | "__stpncpy_chk" | "__stpncpy_chk2" => Some(Self::Stpncpy),
            "strchr" | "__strchr_chk" => Some(Self::Strchr),
            "strrchr" | "__strrchr_chk" => Some(Self::Strrchr),
            "strstr" => Some(Self::Strstr),
            "strcasestr" => Some(Self::Strcasestr),
            "strspn" => Some(Self::Strspn),
            "strcspn" => Some(Self::Strcspn),
            "strdup" => Some(Self::Strdup),
            "strndup" => Some(Self::Strndup),
            "strtok" => Some(Self::Strtok),
            "strtok_r" => Some(Self::StrtokR),
            "regcomp" => Some(Self::Regcomp),
            "regexec" => Some(Self::Regexec),
            "regerror" => Some(Self::Regerror),
            "regfree" => Some(Self::Regfree),
            "strerror" => Some(Self::Strerror),
            "snprintf" => Some(Self::Snprintf),
            "__snprintf_chk" => Some(Self::SnprintfChk),
            "sprintf" => Some(Self::Sprintf),
            "__sprintf_chk" => Some(Self::SprintfChk),
            "asprintf" => Some(Self::Asprintf),
            "vasprintf" => Some(Self::Vasprintf),
            "sscanf" | "__isoc99_sscanf" => Some(Self::Sscanf),
            "vsnprintf" => Some(Self::Vsnprintf),
            "__vsnprintf_chk" => Some(Self::VsnprintfChk),
            "vsprintf" => Some(Self::Vsprintf),
            "__vsprintf_chk" => Some(Self::VsprintfChk),
            "atoi" => Some(Self::Atoi),
            "atol" | "atoll" => Some(Self::Atol),
            "strtol" | "strtoll" => Some(Self::Strtol),
            "strtoul" | "strtoull" => Some(Self::Strtoul),
            "strtod" | "atof" => Some(Self::Strtod),
            "strtof" => Some(Self::Strtof),
            "open" | "__open_2" => Some(Self::Open),
            "close" => Some(Self::Close),
            "read" | "__read_chk" => Some(Self::Sys(sys::SYS_READ)),
            "write" | "__write_chk" => Some(Self::Sys(sys::SYS_WRITE)),
            "pread" | "pread64" | "__pread_chk" | "__pread64_chk" => Some(Self::Sys(sys::SYS_PREAD64)),
            "pwrite" | "pwrite64" | "__pwrite_chk" | "__pwrite64_chk" => Some(Self::Sys(sys::SYS_PWRITE64)),
            "lseek" | "lseek64" => Some(Self::Lseek),
            "fstat" | "fstat64" => Some(Self::Fstat),
            "stat" | "stat64" => Some(Self::Stat),
            "lstat" | "lstat64" => Some(Self::Lstat),
            "ftruncate" | "ftruncate64" => Some(Self::Ftruncate),
            "access" => Some(Self::Access),
            "faccessat" => Some(Self::Faccessat),
            "sysinfo" => Some(Self::Sys(sys::SYS_SYSINFO)),
            "getenv" => Some(Self::Getenv),
            "setenv" => Some(Self::Setenv),
            "unsetenv" => Some(Self::Unsetenv),
            "mkdir" => Some(Self::Mkdir),
            "chmod" => Some(Self::Chmod),
            "fchmod" => Some(Self::Sys(sys::SYS_FCHMOD)),
            "chown" => Some(Self::Chown),
            "fchown" => Some(Self::Fchown),
            "alarm" => Some(Self::Alarm),
            "unlink" => Some(Self::Unlink),
            "rename" => Some(Self::Rename),
            "readlink" | "__readlink_chk" => Some(Self::Readlink),
            "readlinkat" | "__readlinkat_chk" => Some(Self::Readlinkat),
            "realpath" => Some(Self::Realpath),
            "getcwd" | "__getcwd_chk" => Some(Self::Getcwd),
            "uname" => Some(Self::Uname),
            "getrandom" => Some(Self::Getrandom),
            "statfs" | "statfs64" => Some(Self::Statfs),
            "fstatfs" | "fstatfs64" => Some(Self::Fstatfs),
            "dup" => Some(Self::Dup),
            "dup2" => Some(Self::Dup2),
            "dup3" => Some(Self::Sys(sys::SYS_DUP3)),
            "memfd_create" => Some(Self::MemfdCreate),
            "mmap" | "mmap64" => Some(Self::Sys(sys::SYS_MMAP)),
            "munmap" => Some(Self::Sys(sys::SYS_MUNMAP)),
            "msync" => Some(Self::Sys(sys::SYS_MSYNC)),
            "mprotect" | "pkey_mprotect" => Some(Self::Sys(sys::SYS_MPROTECT)),
            "__clear_cache" | "__builtin___clear_cache" | "cacheflush" => Some(Self::ClearCache),
            "__system_property_get" => Some(Self::SystemPropertyGet),
            "__android_log_print"
            | "__android_log_write"
            | "__android_log_vprint"
            | "__android_log_buf_print"
            | "__android_log_buf_write" => Some(Self::AndroidLogPrint),
            "__errno" => Some(Self::Errno),
            "getauxval" => Some(Self::Getauxval),
            "JNI_GetCreatedJavaVMs" => Some(Self::JniGetCreatedJavaVms),
            "AndroidRuntimeGetJavaVM" | "_ZN7android14AndroidRuntime9getJavaVMEv" => {
                Some(Self::AndroidRuntimeGetJavaVm)
            }
            "_ZN7android14AndroidRuntime9getJNIEnvEv" => Some(Self::AndroidRuntimeGetJniEnv),
            "getpagesize" => Some(Self::Getpagesize),
            "sysconf" => Some(Self::Sysconf),
            "crc32" => Some(Self::Crc32),
            "arc4random" => Some(Self::Arc4Random),
            "arc4random_buf" => Some(Self::Arc4RandomBuf),
            "rand" | "random" => Some(Self::Rand),
            "srand" | "srandom" => Some(Self::Srand),
            "getpid" => Some(Self::Getpid),
            "getppid" => Some(Self::Getppid),
            "gettid" => Some(Self::Gettid),
            "flock" => Some(Self::Sys(sys::SYS_FLOCK)),
            "fsync" => Some(Self::Sys(sys::SYS_FSYNC)),
            "fdatasync" => Some(Self::Sys(sys::SYS_FDATASYNC)),
            "fcntl" => Some(Self::Sys(sys::SYS_FCNTL)),
            "ioctl" => Some(Self::Sys(sys::SYS_IOCTL)),
            "madvise" => Some(Self::Sys(sys::SYS_MADVISE)),
            "prctl" => Some(Self::Sys(sys::SYS_PRCTL)),
            "kill" => Some(Self::Sys(sys::SYS_KILL)),
            "tgkill" => Some(Self::Sys(sys::SYS_TGKILL)),
            "setpgid" => Some(Self::Sys(sys::SYS_SETPGID)),
            "getpgid" => Some(Self::Sys(sys::SYS_GETPGID)),
            "getsid" => Some(Self::Sys(sys::SYS_GETSID)),
            "setsid" => Some(Self::Sys(sys::SYS_SETSID)),
            "getrlimit" | "getrlimit64" => Some(Self::Sys(sys::SYS_GETRLIMIT)),
            "setrlimit" | "setrlimit64" => Some(Self::Sys(sys::SYS_SETRLIMIT)),
            "prlimit" | "prlimit64" => Some(Self::Sys(sys::SYS_PRLIMIT64)),
            "getgroups" => Some(Self::Sys(sys::SYS_GETGROUPS)),
            "getresuid" => Some(Self::Sys(sys::SYS_GETRESUID)),
            "getresgid" => Some(Self::Sys(sys::SYS_GETRESGID)),
            "setresuid" => Some(Self::Sys(sys::SYS_SETRESUID)),
            "setuid" => Some(Self::Sys(sys::SYS_SETUID)),
            "setgid" => Some(Self::Sys(sys::SYS_SETGID)),
            "umask" => Some(Self::Sys(sys::SYS_UMASK)),
            "personality" => Some(Self::Sys(sys::SYS_PERSONALITY)),
            "times" => Some(Self::Sys(sys::SYS_TIMES)),
            "getrusage" => Some(Self::Sys(sys::SYS_GETRUSAGE)),
            "setpriority" => Some(Self::Sys(sys::SYS_SETPRIORITY)),
            "sched_setaffinity" => Some(Self::Sys(sys::SYS_SCHED_SETAFFINITY)),
            "sched_getscheduler" => Some(Self::Sys(sys::SYS_SCHED_GETSCHEDULER)),
            "sched_setscheduler" => Some(Self::Sys(sys::SYS_SCHED_SETSCHEDULER)),
            "sched_getparam" => Some(Self::Sys(sys::SYS_SCHED_GETPARAM)),
            "sched_setparam" => Some(Self::Sys(sys::SYS_SCHED_SETPARAM)),
            "sched_get_priority_max" => Some(Self::Sys(sys::SYS_SCHED_GET_PRIORITY_MAX)),
            "sched_get_priority_min" => Some(Self::Sys(sys::SYS_SCHED_GET_PRIORITY_MIN)),
            "sched_yield" => Some(Self::Sys(sys::SYS_SCHED_YIELD)),
            "sigaltstack" => Some(Self::Sys(sys::SYS_SIGALTSTACK)),
            "mincore" => Some(Self::Sys(sys::SYS_MINCORE)),
            "mremap" => Some(Self::Sys(sys::SYS_MREMAP)),
            "mlock" => Some(Self::Sys(sys::SYS_MLOCK)),
            "mlock2" => Some(Self::Sys(sys::SYS_MLOCK2)),
            "munlock" => Some(Self::Sys(sys::SYS_MUNLOCK)),
            "process_vm_readv" => Some(Self::Sys(sys::SYS_PROCESS_VM_READV)),
            "process_vm_writev" => Some(Self::Sys(sys::SYS_PROCESS_VM_WRITEV)),
            "capget" => Some(Self::Sys(sys::SYS_CAPGET)),
            "readv" => Some(Self::Sys(sys::SYS_READV)),
            "writev" => Some(Self::Sys(sys::SYS_WRITEV)),
            "preadv" | "preadv64" => Some(Self::Sys(sys::SYS_PREADV)),
            "pwritev" | "pwritev64" => Some(Self::Sys(sys::SYS_PWRITEV)),
            // Process control — faithful benign outcomes (no real child/exec).
            "fork" | "vfork" | "__fork" => Some(Self::Fork),
            "clone" => Some(Self::CloneParent),
            "waitpid" | "wait4" => Some(Self::WaitpidStub),
            "execve" | "execv" | "execvp" | "execvpe" | "execl" | "execlp" | "execle"
            | "fexecve" => Some(Self::ExecFail),
            "ptrace" => Some(Self::Sys(sys::SYS_PTRACE)),
            "flockfile" | "funlockfile" | "ftrylockfile" | "vsyslog" => {
                Some(Self::NoopZero)
            }
            "remove" => Some(Self::Unlink),
            "__assert" | "__assert2" => Some(Self::Abort),
            "abs" => Some(Self::Abs),
            "labs" | "llabs" | "imaxabs" => Some(Self::Llabs),
            "getuid" => Some(Self::Getuid),
            "geteuid" => Some(Self::Sys(sys::SYS_GETEUID)),
            "getgid" => Some(Self::Sys(sys::SYS_GETGID)),
            "getegid" => Some(Self::Sys(sys::SYS_GETEGID)),
            "time" => Some(Self::Time),
            "clock_gettime" => Some(Self::ClockGettime),
            "clock_getres" => Some(Self::ClockGetres),
            "clock_nanosleep" => Some(Self::ClockNanosleep),
            "timespec_get" => Some(Self::TimespecGet),
            "gettimeofday" => Some(Self::Gettimeofday),
            "localtime_r" => Some(Self::LocaltimeR),
            "gmtime_r" => Some(Self::GmtimeR),
            "localtime" => Some(Self::Localtime),
            "gmtime" => Some(Self::Gmtime),
            "mktime" | "timelocal" => Some(Self::Mktime),
            "timegm" => Some(Self::Timegm),
            "tzset" => Some(Self::Tzset),
            "clock" => Some(Self::Clock),
            "sleep" => Some(Self::Sleep),
            "usleep" => Some(Self::Usleep),
            "nanosleep" => Some(Self::Nanosleep),
            "syscall" => Some(Self::Syscall),
            "__cxa_atexit" | "__cxa_finalize" | "atexit" => Some(Self::CxaAtexit),
            "__cxa_guard_acquire" => Some(Self::CxaGuardAcquire),
            "__cxa_guard_release" => Some(Self::CxaGuardRelease),
            "__cxa_guard_abort" => Some(Self::CxaGuardAbort),
            "__cxa_pure_virtual" | "__cxa_deleted_virtual" => Some(Self::Abort),
            "__stack_chk_fail" => Some(Self::StackChkFail),
            "abort" => Some(Self::Abort),
            "exit" | "_exit" | "_Exit" => Some(Self::Exit),
            "memalign" | "aligned_alloc" => Some(Self::Memalign),
            "printf" => Some(Self::Printf),
            "fprintf" => Some(Self::Fprintf),
            "isalpha" => Some(Self::Ctype("isalpha")),
            "isdigit" => Some(Self::Ctype("isdigit")),
            "isalnum" => Some(Self::Ctype("isalnum")),
            "isspace" => Some(Self::Ctype("isspace")),
            "isupper" => Some(Self::Ctype("isupper")),
            "islower" => Some(Self::Ctype("islower")),
            "isxdigit" => Some(Self::Ctype("isxdigit")),
            "isprint" => Some(Self::Ctype("isprint")),
            "toupper" => Some(Self::Ctype("toupper")),
            "tolower" => Some(Self::Ctype("tolower")),
            "sin" => Some(Self::MathUnaryF64("sin")),
            "cos" => Some(Self::MathUnaryF64("cos")),
            "tan" => Some(Self::MathUnaryF64("tan")),
            "asin" => Some(Self::MathUnaryF64("asin")),
            "acos" => Some(Self::MathUnaryF64("acos")),
            "atan" => Some(Self::MathUnaryF64("atan")),
            "sinh" => Some(Self::MathUnaryF64("sinh")),
            "cosh" => Some(Self::MathUnaryF64("cosh")),
            "tanh" => Some(Self::MathUnaryF64("tanh")),
            "exp" => Some(Self::MathUnaryF64("exp")),
            "exp2" => Some(Self::MathUnaryF64("exp2")),
            "log" => Some(Self::MathUnaryF64("log")),
            "log2" => Some(Self::MathUnaryF64("log2")),
            "log10" => Some(Self::MathUnaryF64("log10")),
            "sqrt" => Some(Self::MathUnaryF64("sqrt")),
            "floor" => Some(Self::MathUnaryF64("floor")),
            "ceil" => Some(Self::MathUnaryF64("ceil")),
            "round" => Some(Self::MathUnaryF64("round")),
            "fabs" => Some(Self::MathUnaryF64("fabs")),
            "pow" => Some(Self::MathBinaryF64("pow")),
            "fmod" => Some(Self::MathBinaryF64("fmod")),
            "atan2" => Some(Self::MathBinaryF64("atan2")),
            "hypot" => Some(Self::MathBinaryF64("hypot")),
            "pthread_self" => Some(Self::PthreadSelf),
            "pthread_equal" => Some(Self::PthreadEqual),
            "pthread_gettid_np" => Some(Self::PthreadGettid),
            "pthread_kill" => Some(Self::PthreadKill),
            "pthread_setname_np" => Some(Self::PthreadSetname),
            "pthread_getname_np" => Some(Self::PthreadGetname),
            "pthread_getattr_np" => Some(Self::PthreadGetattr),
            "pthread_attr_init" => Some(Self::PthreadAttr(PthreadAttrOp::Init)),
            "pthread_attr_destroy" => Some(Self::PthreadAttr(PthreadAttrOp::Destroy)),
            "pthread_attr_getstack" => Some(Self::PthreadAttr(PthreadAttrOp::GetStack)),
            "pthread_attr_setstack" => Some(Self::PthreadAttr(PthreadAttrOp::SetStack)),
            "pthread_attr_getstacksize" => Some(Self::PthreadAttr(PthreadAttrOp::GetStackSize)),
            "pthread_attr_setstacksize" => Some(Self::PthreadAttr(PthreadAttrOp::SetStackSize)),
            "pthread_attr_getguardsize" => Some(Self::PthreadAttr(PthreadAttrOp::GetGuardSize)),
            "pthread_attr_setguardsize" => Some(Self::PthreadAttr(PthreadAttrOp::SetGuardSize)),
            "pthread_attr_getdetachstate" => Some(Self::PthreadAttr(PthreadAttrOp::GetDetachState)),
            "pthread_attr_setdetachstate" => Some(Self::PthreadAttr(PthreadAttrOp::SetDetachState)),
            "getpgrp" => Some(Self::SysWith(sys::SYS_GETPGID, [0, 0])),
            "setpgrp" => Some(Self::SysWith(sys::SYS_SETPGID, [0, 0])),
            "getpriority" => Some(Self::Getpriority),
            "sched_getaffinity" => Some(Self::SchedGetaffinity),
            "__sched_cpucount" => Some(Self::SchedCpucount),
            "sched_getcpu" => Some(Self::SchedGetcpu),
            "raise" => Some(Self::Raise),
            "killpg" => Some(Self::Killpg),
            "get_nprocs_conf" => Some(Self::SysconfValue(0x60)),
            "get_nprocs" => Some(Self::SysconfValue(0x61)),
            "get_phys_pages" => Some(Self::SysconfValue(0x62)),
            "get_avphys_pages" => Some(Self::SysconfValue(0x63)),
            "pthread_once" => Some(Self::PthreadOnce),
            "pthread_key_create" => Some(Self::PthreadKeyCreate),
            "pthread_key_delete" => Some(Self::PthreadKeyDelete),
            "pthread_setspecific" => Some(Self::PthreadSetSpecific),
            "pthread_getspecific" => Some(Self::PthreadGetSpecific),
            "pthread_create" => Some(Self::PthreadCreate),
            "pthread_join" => Some(Self::PthreadJoin),
            "pthread_detach" => Some(Self::PthreadDetach),
            "pthread_exit" => Some(Self::PthreadExit),
            "pthread_mutex_init" => Some(Self::PthreadMutexInit),
            "pthread_mutex_lock" => Some(Self::PthreadMutexLock),
            "pthread_mutex_trylock" => Some(Self::PthreadMutexTrylock),
            "pthread_mutex_unlock" => Some(Self::PthreadMutexUnlock),
            "pthread_mutex_destroy" => Some(Self::PthreadMutexDestroy),
            "pthread_mutexattr_init" => Some(Self::PthreadMutexattrInit),
            "pthread_mutexattr_settype" => Some(Self::PthreadMutexattrSettype),
            "pthread_mutexattr_destroy" => Some(Self::PthreadMutexattrDestroy),
            "pthread_cond_init" => Some(Self::PthreadCondInit),
            "pthread_cond_wait" => Some(Self::PthreadCondWait),
            "pthread_cond_timedwait" => Some(Self::PthreadCondTimedwait),
            "pthread_cond_signal" => Some(Self::PthreadCondSignal),
            "pthread_cond_broadcast" => Some(Self::PthreadCondBroadcast),
            "pthread_cond_destroy" => Some(Self::PthreadCondDestroy),
            "pthread_condattr_init" => Some(Self::PthreadCondattrInit),
            "pthread_condattr_setclock" => Some(Self::PthreadCondattrSetclock),
            "pthread_condattr_getclock" => Some(Self::PthreadCondattrGetclock),
            "pthread_condattr_destroy" => Some(Self::PthreadCondattrDestroy),
            "pthread_rwlock_init" => Some(Self::PthreadRwlockInit),
            "pthread_rwlock_rdlock" => Some(Self::PthreadRwlockRdlock),
            "pthread_rwlock_tryrdlock" => Some(Self::PthreadRwlockTryrdlock),
            "pthread_rwlock_wrlock" => Some(Self::PthreadRwlockWrlock),
            "pthread_rwlock_trywrlock" => Some(Self::PthreadRwlockTrywrlock),
            "pthread_rwlock_unlock" => Some(Self::PthreadRwlockUnlock),
            "pthread_rwlock_destroy" => Some(Self::PthreadRwlockDestroy),
            "sem_init" => Some(Self::SemInit),
            "sem_destroy" => Some(Self::SemDestroy),
            "sem_wait" => Some(Self::SemWait),
            "sem_trywait" => Some(Self::SemTrywait),
            "sem_timedwait" => Some(Self::SemTimedwait),
            "sem_post" => Some(Self::SemPost),
            "sem_getvalue" => Some(Self::SemGetvalue),
            "setjmp" | "_setjmp" | "sigsetjmp" => Some(Self::Setjmp),
            "longjmp" | "_longjmp" | "siglongjmp" => Some(Self::Longjmp),
            "sigaction" | "sigaction64" => Some(Self::Sigaction),
            "signal" | "bsd_signal" => Some(Self::Signal),
            "sigprocmask" | "pthread_sigmask" | "sigprocmask64" | "pthread_sigmask64" => Some(Self::Sigprocmask),
            "sigemptyset" => Some(Self::Sigemptyset),
            "sigfillset" => Some(Self::Sigfillset),
            "sigaddset" => Some(Self::Sigaddset),
            "sigdelset" => Some(Self::Sigdelset),
            "sigismember" => Some(Self::Sigismember),
            "AAssetManager_fromJava" => Some(Self::AAssetManagerFromJava),
            "AAssetManager_open" => Some(Self::AAssetManagerOpen),
            "AAssetManager_openDir" => Some(Self::AAssetManagerOpenDir),
            "AAsset_read" => Some(Self::AAssetRead),
            "AAsset_seek" | "AAsset_seek64" => Some(Self::AAssetSeek),
            "AAsset_getLength" | "AAsset_getLength64" => Some(Self::AAssetGetLength),
            "AAsset_getRemainingLength" | "AAsset_getRemainingLength64" => {
                Some(Self::AAssetGetRemainingLength)
            }
            "AAsset_getBuffer" => Some(Self::AAssetGetBuffer),
            "AAsset_close" => Some(Self::AAssetClose),
            "AAssetDir_getNextFileName" => Some(Self::AAssetDirGetNextFileName),
            "AAssetDir_rewind" => Some(Self::AAssetDirRewind),
            "AAssetDir_close" => Some(Self::AAssetDirClose),
            "adler32" => Some(Self::Adler32),
            "compressBound" => Some(Self::CompressBound),
            "compress" => Some(Self::Compress),
            "compress2" => Some(Self::Compress2),
            "uncompress" => Some(Self::Uncompress),
            "uncompress2" => Some(Self::Uncompress2),
            "deflateInit_" => Some(Self::DeflateInit),
            "deflateInit2_" => Some(Self::DeflateInit2),
            "deflate" => Some(Self::Deflate),
            "deflateEnd" => Some(Self::DeflateEnd),
            "deflateReset" => Some(Self::DeflateReset),
            "deflateBound" => Some(Self::DeflateBound),
            "inflateInit_" => Some(Self::InflateInit),
            "inflateInit2_" => Some(Self::InflateInit2),
            "inflate" => Some(Self::Inflate),
            "inflateEnd" => Some(Self::InflateEnd),
            "inflateReset" => Some(Self::InflateReset),
            "inflateReset2" => Some(Self::InflateReset2),
            "socket" => Some(Self::Socket),
            "bind" => Some(Self::Bind),
            "listen" => Some(Self::Listen),
            "accept" | "accept4" => Some(Self::Accept),
            "connect" => Some(Self::Connect),
            "send" => Some(Self::Send),
            "sendto" => Some(Self::Sendto),
            "recv" => Some(Self::Recv),
            "recvfrom" => Some(Self::Recvfrom),
            "shutdown" => Some(Self::Shutdown),
            "setsockopt" => Some(Self::Setsockopt),
            "getsockopt" => Some(Self::Getsockopt),
            "getsockname" => Some(Self::Getsockname),
            "getpeername" => Some(Self::Getpeername),
            "poll" => Some(Self::Poll),
            "epoll_create" | "epoll_create1" => Some(Self::EpollCreate1),
            "epoll_ctl" => Some(Self::EpollCtl),
            "epoll_wait" | "epoll_pwait" => Some(Self::EpollWait),
            "eventfd" => Some(Self::Eventfd),
            "pipe" | "pipe2" => Some(Self::Pipe),
            "getaddrinfo" => Some(Self::Getaddrinfo),
            "freeaddrinfo" => Some(Self::Freeaddrinfo),
            "inet_pton" => Some(Self::InetPton),
            "inet_ntop" => Some(Self::InetNtop),
            "htons" | "ntohs" => Some(Self::Htons),
            "htonl" | "ntohl" => Some(Self::Htonl),
            "getifaddrs" => Some(Self::Getifaddrs),
            "freeifaddrs" => Some(Self::Freeifaddrs),
            "fopen" | "fopen64" => Some(Self::Fopen),
            "fdopen" => Some(Self::Fdopen),
            "freopen" | "freopen64" => Some(Self::Freopen),
            "fclose" => Some(Self::Fclose),
            "popen" => Some(Self::Popen),
            "pclose" => Some(Self::Pclose),
            "fread" | "__fread_chk" | "fread_unlocked" => Some(Self::Fread),
            "fwrite" | "__fwrite_chk" | "fwrite_unlocked" => Some(Self::Fwrite),
            "fgets" | "fgets_unlocked" => Some(Self::Fgets),
            "__fgets_chk" => Some(Self::FgetsChk),
            "fputs" | "fputs_unlocked" => Some(Self::Fputs),
            "puts" => Some(Self::Puts),
            "putchar" | "putchar_unlocked" => Some(Self::Putchar),
            "fgetc" | "getc" | "fgetc_unlocked" | "getc_unlocked" => Some(Self::Fgetc),
            "fputc" | "putc" | "fputc_unlocked" | "putc_unlocked" => Some(Self::Fputc),
            "ungetc" => Some(Self::Ungetc),
            "fseek" | "fseeko" | "fseeko64" => Some(Self::Fseek),
            "ftell" | "ftello" | "ftello64" => Some(Self::Ftell),
            "rewind" => Some(Self::Rewind),
            "feof" | "feof_unlocked" => Some(Self::Feof),
            "ferror" | "ferror_unlocked" => Some(Self::Ferror),
            "clearerr" | "clearerr_unlocked" => Some(Self::Clearerr),
            "fflush" | "fflush_unlocked" | "setvbuf" | "setbuf" => Some(Self::Fflush),
            "fileno" => Some(Self::Fileno),
            "fscanf" | "__isoc99_fscanf" => Some(Self::Fscanf),
            "getline" => Some(Self::Getline),
            "getdelim" => Some(Self::Getdelim),
            "lrand48" => Some(Self::Lrand48),
            "mrand48" => Some(Self::Mrand48),
            "srand48" => Some(Self::Srand48),
            "drand48" => Some(Self::Drand48),
            "dlopen" | "android_dlopen_ext" | "__loader_dlopen" | "__loader_android_dlopen_ext" => {
                Some(Self::Dlopen)
            }
            "dlsym" | "__loader_dlsym" => Some(Self::Dlsym),
            "dlclose" | "__loader_dlclose" => Some(Self::Dlclose),
            "dlerror" | "__loader_dlerror" => Some(Self::Dlerror),
            "dladdr" | "__loader_dladdr" => Some(Self::Dladdr),
            "dl_iterate_phdr" | "__loader_dl_iterate_phdr" => Some(Self::DlIteratePhdr),
            "opendir" => Some(Self::Opendir),
            "readdir" | "readdir64" => Some(Self::Readdir),
            "closedir" => Some(Self::Closedir),
            "rewinddir" => Some(Self::Rewinddir),
            "__system_property_find" => Some(Self::SystemPropertyFind),
            "__system_property_read" => Some(Self::SystemPropertyRead),
            "__system_property_read_callback" => Some(Self::SystemPropertyReadCallback),
            "localeconv" => Some(Self::Localeconv),
            "newlocale"
            | "uselocale"
            | "freelocale"
            | "mbtowc"
            | "eglGetProcAddress"
            | "android_set_abort_message"
            | "__android_log_is_loggable"
            | "__android_log_assert"
            | "openlog"
            | "closelog"
            | "syslog" => Some(Self::NoopZero),
            "eglGetDisplay" | "eglGetPlatformDisplay" | "eglGetPlatformDisplayEXT" => {
                Some(Self::EglGetDisplay)
            }
            "eglInitialize" => Some(Self::EglInitialize),
            "eglChooseConfig" => Some(Self::EglChooseConfig),
            "eglCreateContext" => Some(Self::EglCreateContext),
            "eglCreatePbufferSurface" | "eglCreateWindowSurface" => {
                Some(Self::EglCreatePbufferSurface)
            }
            "eglMakeCurrent" => Some(Self::EglMakeCurrent),
            "eglDestroySurface" | "eglDestroyContext" | "eglTerminate" | "eglBindAPI"
            | "eglReleaseThread" => Some(Self::EglSimpleTrue),
            "eglGetError" => Some(Self::EglGetError),
            "eglQueryString" => Some(Self::EglQueryString),
            "glGetString" => Some(Self::GlGetString),
            "glGetIntegerv" => Some(Self::GlGetIntegerv),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct StdioStream {
    pub fd: i32,
    pub eof: bool,
    pub err: bool,
    pub ungetc_buf: Option<u8>,
    pub is_popen: bool,
    pub exit_status: i32,
}

#[derive(Debug, Clone)]
pub(crate) struct DirStream {
    pub entries: Vec<(String, u8)>,
    pub cursor: usize,
    pub dirent_buf: u64,
    /// Path of the directory, for the inode numbers. Tapes do not keep it.
    pub path: String,
}

#[derive(Debug, Clone)]
pub(crate) struct PropInfoEntry {
    pub name: String,
    pub value: String,
    pub name_ptr: u64,
    pub value_ptr: u64,
}

#[derive(Debug, Clone)]
pub(crate) struct AssetStream {
    pub data: Vec<u8>,
    pub pos: usize,
    pub guest_buf: Option<u64>,
}

#[derive(Debug, Clone)]
pub(crate) struct AssetDirStream {
    pub files: Vec<String>,
    pub cursor: usize,
    pub name_buf: u64,
}

/// 基于随仓静态编译标准 C `zlib 1.4`（`-DZ_PREFIX`）的流式 `z_stream` RAII 封装，
/// 保证 `deflate*`/`inflate*` 全平台（含 macOS/Windows/Linux）与 Android 标准 `libz` 字节级一致、
/// 零 `crc32` 符号冲突且自动释放底层状态。
pub(crate) struct ZlibStreamState {
    raw: Box<crate::loader::stock_zlib::z_stream>,
    /// gzip 模式（`window_bits > 15`）下显式绑定 `os = 3` (Unix/Linux/Android)，
    /// 避免 macOS (`0x13`) / Windows (`0x0a`) 宿主机 `OS_CODE` 泄漏到模拟输出。
    gz_head: Option<Box<crate::loader::stock_zlib::gz_header>>,
    /// 64 位独立累计输入/输出字节数，避免 Windows LLP64 下 32 位 `c_ulong` 在 >4 GiB 流中回绕。
    total_in: u64,
    total_out: u64,
    is_deflate: bool,
    finished: bool,
}

// `z_stream` 与 `gz_header` 内部状态仅归本句柄独占且 `next_in`/`next_out` 在每次调用结束后即清零，跨线程移动安全。
unsafe impl Send for ZlibStreamState {}

impl ZlibStreamState {
    fn new_deflate(
        level: i32,
        method: i32,
        window_bits: i32,
        mem_level: i32,
        strategy: i32,
    ) -> Result<Self, i32> {
        use crate::loader::stock_zlib as sz;
        // SAFETY: `sz::z_stream` 的函数指针字段均为 `Option<extern "C" fn(...)>`，全零初始化完全合法。
        let mut raw: Box<sz::z_stream> = Box::new(unsafe { std::mem::zeroed() });
        let rc = unsafe {
            sz::z_deflateInit2_(
                raw.as_mut(),
                level,
                method,
                window_bits,
                mem_level,
                strategy,
                sz::z_zlibVersion(),
                std::mem::size_of::<sz::z_stream>() as std::ffi::c_int,
            )
        };
        if rc == sz::Z_OK {
            let gz_head = if window_bits > 15 {
                let mut head: Box<sz::gz_header> = Box::new(unsafe { std::mem::zeroed() });
                head.os = sz::GZIP_OS_UNIX;
                let hrc = unsafe { sz::z_deflateSetHeader(raw.as_mut(), head.as_mut()) };
                if hrc != sz::Z_OK {
                    unsafe {
                        sz::z_deflateEnd(raw.as_mut());
                    }
                    return Err(hrc);
                }
                Some(head)
            } else {
                None
            };
            Ok(Self {
                raw,
                gz_head,
                total_in: 0,
                total_out: 0,
                is_deflate: true,
                finished: false,
            })
        } else {
            Err(rc)
        }
    }

    fn new_inflate(window_bits: i32) -> Result<Self, i32> {
        use crate::loader::stock_zlib as sz;
        // SAFETY: `sz::z_stream` 的函数指针字段均为 `Option<extern "C" fn(...)>`，全零初始化完全合法。
        let mut raw: Box<sz::z_stream> = Box::new(unsafe { std::mem::zeroed() });
        let rc = unsafe {
            sz::z_inflateInit2_(
                raw.as_mut(),
                window_bits,
                sz::z_zlibVersion(),
                std::mem::size_of::<sz::z_stream>() as std::ffi::c_int,
            )
        };
        if rc == sz::Z_OK {
            Ok(Self {
                raw,
                gz_head: None,
                total_in: 0,
                total_out: 0,
                is_deflate: false,
                finished: false,
            })
        } else {
            Err(rc)
        }
    }

    fn step(
        &mut self,
        input: &[u8],
        output: &mut [u8],
        flush: i32,
    ) -> (usize, usize, i32, u64, u64, i32, u64) {
        use crate::loader::stock_zlib as sz;
        let before_in = self.raw.total_in;
        let before_out = self.raw.total_out;
        let dummy_in: u8 = 0;
        let mut dummy_out: u8 = 0;
        // 合法非空 Guest 指针搭配 `avail_out == 0` 时，必须传入非空宿主哨兵指针（`avail_out = 0`），
        // 避免标准 zlib 因 `next_out == NULL` 误返 `Z_STREAM_ERROR` 而非 `Z_BUF_ERROR`/`Z_OK`/`Z_STREAM_END`。
        self.raw.next_in = if input.is_empty() {
            &dummy_in as *const u8 as *mut u8
        } else {
            input.as_ptr() as *mut u8
        };
        self.raw.avail_in = input.len() as std::ffi::c_uint;
        self.raw.next_out = if output.is_empty() {
            &mut dummy_out as *mut u8
        } else {
            output.as_mut_ptr()
        };
        self.raw.avail_out = output.len() as std::ffi::c_uint;
        let rc = unsafe {
            if self.is_deflate {
                sz::z_deflate(self.raw.as_mut(), flush)
            } else {
                sz::z_inflate(self.raw.as_mut(), flush)
            }
        };
        let consumed = (self.raw.total_in.wrapping_sub(before_in) as usize).min(input.len());
        let produced = (self.raw.total_out.wrapping_sub(before_out) as usize).min(output.len());
        self.total_in = self.total_in.wrapping_add(consumed as u64);
        self.total_out = self.total_out.wrapping_add(produced as u64);
        let data_type = self.raw.data_type;
        let adler = sz::ulong_to_u64(self.raw.adler);
        self.raw.next_in = std::ptr::null_mut();
        self.raw.avail_in = 0;
        self.raw.next_out = std::ptr::null_mut();
        self.raw.avail_out = 0;
        (
            consumed,
            produced,
            rc,
            self.total_in,
            self.total_out,
            data_type,
            adler,
        )
    }

    fn reset(&mut self) -> (i32, i32, u64) {
        use crate::loader::stock_zlib as sz;
        let rc = unsafe {
            if self.is_deflate {
                sz::z_deflateReset(self.raw.as_mut())
            } else {
                sz::z_inflateReset(self.raw.as_mut())
            }
        };
        if rc == sz::Z_OK {
            self.total_in = 0;
            self.total_out = 0;
            if let Some(ref mut head) = self.gz_head {
                let _ = unsafe { sz::z_deflateSetHeader(self.raw.as_mut(), head.as_mut()) };
            }
        }
        (rc, self.raw.data_type, sz::ulong_to_u64(self.raw.adler))
    }

    fn reset_inflate2(&mut self, window_bits: i32) -> (i32, i32, u64) {
        use crate::loader::stock_zlib as sz;
        if self.is_deflate {
            return (
                sz::Z_STREAM_ERROR,
                self.raw.data_type,
                sz::ulong_to_u64(self.raw.adler),
            );
        }
        let rc = unsafe { sz::z_inflateReset2(self.raw.as_mut(), window_bits) };
        if rc == sz::Z_OK {
            self.total_in = 0;
            self.total_out = 0;
        }
        (rc, self.raw.data_type, sz::ulong_to_u64(self.raw.adler))
    }

    fn deflate_bound(&mut self, source_len: u64) -> u64 {
        use crate::loader::stock_zlib as sz;
        let Ok(len) = usize::try_from(source_len) else {
            return u64::MAX;
        };
        let strm_ptr = if self.is_deflate {
            self.raw.as_mut()
        } else {
            std::ptr::null_mut()
        };
        unsafe { sz::z_deflateBound_z(strm_ptr, len) as u64 }
    }

    fn end(mut self) -> i32 {
        use crate::loader::stock_zlib as sz;
        self.finished = true;
        unsafe {
            if self.is_deflate {
                sz::z_deflateEnd(self.raw.as_mut())
            } else {
                sz::z_inflateEnd(self.raw.as_mut())
            }
        }
    }
}

impl Drop for ZlibStreamState {
    fn drop(&mut self) {
        use crate::loader::stock_zlib as sz;
        if !self.finished {
            self.finished = true;
            unsafe {
                if self.is_deflate {
                    sz::z_deflateEnd(self.raw.as_mut());
                } else {
                    sz::z_inflateEnd(self.raw.as_mut());
                }
            }
        }
    }
}

/// 供 `dlopen`/`dlsym`/`dladdr`/`dl_iterate_phdr` 使用的已加载模块镜像信息
#[derive(Debug, Clone)]
pub struct DlModuleEntry {
    pub name: String,
    pub base_addr: u64,
    pub image_size: u64,
    pub phdr_addr: u64,
    pub phnum: u16,
    pub symbols: HashMap<String, u64>,
}

/// `dlopen(NULL)`; the handles of the loaded libraries follow it, in load order.
const DL_HANDLE_MAIN: u64 = 0xD100_0000;

/// The library a guest `dlopen` asked the emulator to load.
#[derive(Debug, Clone)]
pub enum PendingDlopen {
    /// A file in one of the host search directories; its `JNI_OnLoad` runs too.
    Host(std::path::PathBuf),
    /// A file of the guest's own file system. As on a device, only its init array runs: a packer
    /// that opens its engine with `dlopen` calls `JNI_OnLoad` itself.
    Guest { path: String, bytes: Vec<u8> },
}

/// Per-thread bookkeeping for safe-point thread execution (`pthread_create` / `pthread_join` /
/// `pthread_detach` / `pthread_exit` semantics beyond legacy join-on-demand).
#[derive(Debug, Clone, Default)]
pub(crate) struct ThreadRuntime {
    /// Set when the owning emulator runs pending threads at safe points
    /// ([`crate::os::ThreadMode::SafePoint`]). Changes `pthread_detach`/`pthread_join` semantics
    /// from the legacy model (detach drops the thread) to the POSIX one.
    pub auto_run: bool,
    /// Threads that already ran to completion and are still joinable: `tid -> retval`.
    pub finished: BTreeMap<u64, u64>,
    /// Detached threads (pending, running or abandoned); never joinable.
    pub detached: BTreeSet<u64>,
    /// Threads abandoned after exhausting their budget / crashing / stopping the emulator.
    pub abandoned: BTreeSet<u64>,
    /// Thread currently executing at a safe point (`gettid()` of the running thread).
    pub running: Option<u64>,
    /// Set by `exit()` / `abort()` HLE: why the guest asked the emulator to stop.
    pub stop_request: Option<String>,
}

/// HLE 跳板表：将外部符号或热点函数映射到 `TRAMPOLINE_BASE + slot * 4`
///
/// The first slots belong to the functions the system libraries export and are the same in every
/// table (`sys_stubs::catalogue`); `slots` and `name_to_addr` hold what a run adds.
pub struct TrampolineTable {
    slots: Vec<HleBuiltin>,
    name_to_addr: HashMap<String, u64>,
    /// The slots lie in a mapped libc: guests call functions, not slots.
    in_libc: bool,
    /// 已分配的 HLE 数据符号：`name -> (addr, alloc_size)`（内置 libc 数据符号 + 未实现 `STT_OBJECT` RW 零内存）
    data_symbols: HashMap<String, (u64, u64)>,
    next_data_addr: u64,
    data_mapped_end: u64,
    pthread_keys: HashMap<u32, u64>,
    /// Per-thread `pthread_setspecific` values keyed by `(tid, key)`.
    pthread_key_values: HashMap<(u32, u32), u64>,
    next_pthread_key: u32,
    next_pthread_tid: u64,
    /// Created threads that have not run yet, by `pthread_t`.
    pending_threads: HashMap<u64, PendingThread>,
    pthread_exit_stack: Vec<(u64, u64)>,
    /// Thread runtime state for [`crate::os::ThreadMode::SafePoint`] (see [`ThreadRuntime`]).
    pub(crate) threads: ThreadRuntime,
    stdio_streams: HashMap<u64, StdioStream>,
    dir_streams: HashMap<u64, DirStream>,
    asset_streams: HashMap<u64, AssetStream>,
    asset_dirs: HashMap<u64, AssetDirStream>,
    zlib_streams: HashMap<u64, ZlibStreamState>,
    prop_infos: HashMap<u64, PropInfoEntry>,
    loaded_modules: Vec<DlModuleEntry>,
    last_dlerror: Option<String>,
    /// Host directories `dlopen` searches for a library not loaded yet (by canonical name).
    pub dlopen_search_paths: Vec<std::path::PathBuf>,
    /// A guest `dlopen` of a library that must be loaded outside the hook. The emulator loads it,
    /// then resumes the caller with the new handle in `X0`.
    pub pending_dlopen: Option<PendingDlopen>,
    /// Identity of the entries of `loaded_modules`, by base address. An entry without one is matched
    /// by name only.
    module_identities: HashMap<u64, ModuleIdentity>,
    lcg48_state: u64,
    unimplemented_hits: HashMap<String, u64>,
    pub errno_addr: u64,
    initialized: bool,
    /// 最近一次 HLE 跳板产生的内存/分配追踪事件（最多 3 条，如 `realloc` = `malloc` + `memcpy` + `free`），供 `BinaryTracer` 零分配消费
    pending_hle_events: [Option<crate::tracer::HleOpEvent>; 3],
    pending_hle_len: usize,
    /// 是否已输出过 `rand()/srand()` 确定性桩告警（每个实例仅提示一次，避免刷屏）
    rand_stub_warned: bool,
    /// `eglQueryString` / `glGetString` 常驻 Guest C 字符串缓存（避免重复调用泄漏堆）
    egl_str_cache: HashMap<String, u64>,
    /// Strings in the linker's memory (`[anon:linker_alloc]`): library names, `dlerror` messages.
    linker_strings: HashMap<String, u64>,
    /// 最近一次 EGL 错误码（默认 `0x3000 = EGL_SUCCESS`，`eglGetError()` 读取后复位）
    last_egl_error: u32,
    /// `strtok()` 内部游标指针（供单线程 Guest `strtok(NULL, delim)` 延续）
    strtok_cursor: u64,
    /// 被用户 `hook.replace` / `hook.importReplace` 覆盖的 HLE 跳板槽位（引用计数，抑制内置 HLE 执行）
    suppressed_slots: HashMap<u64, usize>,
    /// 挂载了用户 `hook.attach` / `hook.import` 的 HLE 跳板槽位（引用计数，将内置 HLE 延后至所有 `onEnter` 之后执行）
    deferred_attach_counts: HashMap<u64, usize>,
    /// 本次访问已由前置跳板 Hook 延后的槽位集合（确保即使 `onEnter` 卸载自身，本次内置 HLE 仍正常补执行）
    deferred_attach_pending: HashSet<u64>,
    /// 本次访问已执行完 `onEnter` 的 `attach` 回调计数
    deferred_attach_progress: HashMap<u64, usize>,
}

impl Default for TrampolineTable {
    fn default() -> Self {
        Self::new()
    }
}

/// 协作式 `pthread_create` 跳板地址（执行 `start_routine(arg)` 并把返回值写入 `*retval_slot`）
/// 入口约定：X0 = arg, X1 = start_routine, X2 = retval_slot, X30 = caller LR
/// 栈帧 0xA0 字节完整保存/恢复所有 AAPCS64 callee-saved 寄存器 (`x19..x28`, `d8..d15`, `x29`, `x30`)，
/// 偏移 +0x30 (`str x0, [x19]`) 作为 `pthread_exit(retval)` 退栈恢复点，确保 `pthread_exit` 不破坏调用方寄存器。
pub(crate) const PTHREAD_CREATE_STUB_ADDR: u64 = TRAMPOLINE_BASE + PAGE_SIZE * 16 - 0x180;
const PTHREAD_EXIT_RESUME_ADDR: u64 = PTHREAD_CREATE_STUB_ADDR + 0x30;
pub(crate) const PTHREAD_CREATE_FRAME_SIZE: u64 = 0xA0;
/// `pthread_once` 回调执行跳板地址（位于 64KB 跳板区末尾，不占用符号槽位）
/// 指令序列：
/// ```asm
/// STP X29, X30, [SP, #-16]!   ; 0xA9BF7BFD
/// BLR X1                      ; 0xD63F0020 (调用 init_routine)
/// MOV X0, #0                  ; 0xD2800000 (返回 0)
/// LDP X29, X30, [SP], #16     ; 0xA8C17BFD
/// RET                         ; 0xD65F03C0
/// ```
const PTHREAD_ONCE_STUB_ADDR: u64 = TRAMPOLINE_BASE + PAGE_SIZE * 16 - 0x100;
const PROP_CALLBACK_STUB_ADDR: u64 = TRAMPOLINE_BASE + PAGE_SIZE * 16 - 0xE0;
const DL_ITERATE_STUB_ADDR: u64 = TRAMPOLINE_BASE + PAGE_SIZE * 16 - 0xC0;
/// Where a signal handler returns to: `mov x8, #139; svc #0` (`rt_sigreturn`).
pub(crate) const SIGRETURN_STUB_ADDR: u64 = TRAMPOLINE_BASE + PAGE_SIZE * 16 - 0x50;
/// AArch64 静态 `R_AARCH64_TLSDESC` 解析跳板：`ldr x0, [x0, #8]; ret`
pub const TLSDESC_RESOLVER_STUB_ADDR: u64 = TRAMPOLINE_BASE + PAGE_SIZE * 16 - 0x60;

const BSS_LABEL: &str = "[anon:.bss]";

const PTHREAD_CREATE_CODE: [u32; 26] = [
    0xA9B6_7BFD, // [ 0] +0x00: stp x29, x30, [sp, #-0xa0]!
    0xA901_53F3, // [ 1] +0x04: stp x19, x20, [sp, #0x10]
    0xA902_5BF5, // [ 2] +0x08: stp x21, x22, [sp, #0x20]
    0xA903_63F7, // [ 3] +0x0c: stp x23, x24, [sp, #0x30]
    0xA904_6BF9, // [ 4] +0x10: stp x25, x26, [sp, #0x40]
    0xA905_73FB, // [ 5] +0x14: stp x27, x28, [sp, #0x50]
    0x6D06_27E8, // [ 6] +0x18: stp d8, d9, [sp, #0x60]
    0x6D07_2FEA, // [ 7] +0x1c: stp d10, d11, [sp, #0x70]
    0x6D08_37EC, // [ 8] +0x20: stp d12, d13, [sp, #0x80]
    0x6D09_3FEE, // [ 9] +0x24: stp d14, d15, [sp, #0x90]
    0xAA02_03F3, // [10] +0x28: mov x19, x2 (retval_slot)
    0xD63F_0020, // [11] +0x2c: blr x1 (start_routine(x0=arg))
    0xF900_0260, // [12] +0x30: str x0, [x19]  <-- PTHREAD_EXIT_RESUME_ADDR
    0xD280_0000, // [13] +0x34: mov x0, #0
    0x6D49_3FEE, // [14] +0x38: ldp d14, d15, [sp, #0x90]
    0x6D48_37EC, // [15] +0x3c: ldp d12, d13, [sp, #0x80]
    0x6D47_2FEA, // [16] +0x40: ldp d10, d11, [sp, #0x70]
    0x6D46_27E8, // [17] +0x44: ldp d8, d9, [sp, #0x60]
    0xA945_73FB, // [18] +0x48: ldp x27, x28, [sp, #0x50]
    0xA944_6BF9, // [19] +0x4c: ldp x25, x26, [sp, #0x40]
    0xA943_63F7, // [20] +0x50: ldp x23, x24, [sp, #0x30]
    0xA942_5BF5, // [21] +0x54: ldp x21, x22, [sp, #0x20]
    0xA941_53F3, // [22] +0x58: ldp x19, x20, [sp, #0x10]
    0xA940_7BFD, // [23] +0x5c: ldp x29, x30, [sp]
    // Frees the frame; after a `pthread_join`, back to the stack, TLS and id of the caller.
    crate::backend::encode_arm64_svc(crate::backend::SVC_IMM_THREAD_END),
    ARM64_RET_INSN,
];
const PTHREAD_ONCE_CODE: [u32; 5] = [
    0xA9BF_7BFD, // stp x29, x30, [sp, #-16]!
    0xD63F_0020, // blr x1
    0xD280_0000, // mov x0, #0
    0xA8C1_7BFD, // ldp x29, x30, [sp], #16
    ARM64_RET_INSN,
];
const PROP_CALLBACK_CODE: [u32; 4] = [
    0xA9BF_7BFD, // stp x29, x30, [sp, #-16]!
    0xD63F_0120, // blr x9
    0xA8C1_7BFD, // ldp x29, x30, [sp], #16
    ARM64_RET_INSN,
];
const DL_ITERATE_CODE: [u32; 21] = [
    0xA9BD_7BFD, // [0]  stp x29, x30, [sp, #-48]!
    0xA901_53F3, // [1]  stp x19, x20, [sp, #16]
    0xA902_5BF5, // [2]  stp x21, x22, [sp, #32]
    0xAA00_03F3, // [3]  mov x19, x0 (cb)
    0xAA01_03F4, // [4]  mov x20, x1 (data)
    0xAA02_03F5, // [5]  mov x21, x2 (info ptr)
    0xAA03_03F6, // [6]  mov x22, x3 (count)
    0xD280_0000, // [7]  mov x0, #0
    0xB400_0136, // [8]  cbz x22, [17] (done)
    0xAA15_03E0, // [9]  mov x0, x21
    0xD280_0801, // [10] mov x1, #64
    0xAA14_03E2, // [11] mov x2, x20
    0xD63F_0260, // [12] blr x19
    0x3500_0080, // [13] cbnz w0, [17] (done; callback returns 32-bit int)
    0x9101_02B5, // [14] add x21, x21, #64
    0xD100_06D6, // [15] sub x22, x22, #1
    0x17FF_FFF8, // [16] b [8] (loop)
    0xA942_5BF5, // [17] ldp x21, x22, [sp, #32]
    0xA941_53F3, // [18] ldp x19, x20, [sp, #16]
    0xA8C3_7BFD, // [19] ldp x29, x30, [sp], #48
    ARM64_RET_INSN,
];
const TLSDESC_CODE: [u32; 2] = [
    0xF940_0400, // ldr x0, [x0, #8]
    ARM64_RET_INSN,
];

/// Code that calls back into the guest, and where it lies among the slots.
pub(crate) fn stub_code() -> [(u64, &'static [u32]); 6] {
    [
        (PTHREAD_CREATE_STUB_ADDR, &PTHREAD_CREATE_CODE),
        (PTHREAD_ONCE_STUB_ADDR, &PTHREAD_ONCE_CODE),
        (PROP_CALLBACK_STUB_ADDR, &PROP_CALLBACK_CODE),
        (DL_ITERATE_STUB_ADDR, &DL_ITERATE_CODE),
        (TLSDESC_RESOLVER_STUB_ADDR, &TLSDESC_CODE),
        (SIGRETURN_STUB_ADDR, &crate::os::signal::SIGRETURN_CODE),
    ]
}

impl TrampolineTable {
    pub fn new() -> Self {
        Self {
            slots: Vec::new(),
            name_to_addr: HashMap::new(),
            in_libc: false,
            data_symbols: HashMap::new(),
            next_data_addr: HLE_DATA_BASE,
            data_mapped_end: HLE_DATA_BASE,
            pthread_keys: HashMap::new(),
            pthread_key_values: HashMap::new(),
            next_pthread_key: 1,
            next_pthread_tid: 0x1001,
            pending_threads: HashMap::new(),
            pthread_exit_stack: Vec::new(),
            threads: ThreadRuntime::default(),
            stdio_streams: HashMap::new(),
            dir_streams: HashMap::new(),
            asset_streams: HashMap::new(),
            asset_dirs: HashMap::new(),
            zlib_streams: HashMap::new(),
            prop_infos: HashMap::new(),
            loaded_modules: Vec::new(),
            last_dlerror: None,
            dlopen_search_paths: Vec::new(),
            pending_dlopen: None,
            module_identities: HashMap::new(),
            lcg48_state: 0x0000_1234_ABCD_330E,
            unimplemented_hits: HashMap::new(),
            errno_addr: crate::cpu::TLS_BASE + 0x100,
            initialized: false,
            pending_hle_events: [None, None, None],
            pending_hle_len: 0,
            rand_stub_warned: false,
            egl_str_cache: HashMap::new(),
            linker_strings: HashMap::new(),
            last_egl_error: 0x3000,
            strtok_cursor: 0,
            suppressed_slots: HashMap::new(),
            deferred_attach_counts: HashMap::new(),
            deferred_attach_pending: HashSet::new(),
            deferred_attach_progress: HashMap::new(),
        }
    }

    /// 判断地址是否落入 HLE 跳板槽位区（4 字节对齐）
    #[inline]
    pub fn is_trampoline_slot_addr(addr: u64) -> bool {
        addr >= TRAMPOLINE_BASE
            && addr < TRAMPOLINE_BASE + TRAMPOLINE_SIZE
            && (addr - TRAMPOLINE_BASE).is_multiple_of(4)
    }

    /// 抑制指定跳板槽位的内置 HLE 分发（由 `hook.replace` / `hook.importReplace` 调用）
    pub fn suppress_slot(&mut self, addr: u64) {
        if Self::is_trampoline_slot_addr(addr) {
            *self.suppressed_slots.entry(addr).or_insert(0) += 1;
        }
    }

    /// 解除指定跳板槽位的一次内置 HLE 抑制（由 `remove_hook` / `clear_all` 调用）
    pub fn unsuppress_slot(&mut self, addr: u64) {
        if let Some(cnt) = self.suppressed_slots.get_mut(&addr) {
            if *cnt <= 1 {
                self.suppressed_slots.remove(&addr);
            } else {
                *cnt -= 1;
            }
        }
    }

    /// 查询指定跳板槽位是否已被用户 `replace` Hook 覆盖
    #[inline]
    pub fn is_slot_suppressed(&self, addr: u64) -> bool {
        self.suppressed_slots.contains_key(&addr)
    }

    /// 登记指定跳板槽位上的 `hook.attach`（将内置 HLE 延后至所有 `onEnter` 之后执行）
    pub fn register_deferred_attach(&mut self, addr: u64) {
        if Self::is_trampoline_slot_addr(addr) {
            *self.deferred_attach_counts.entry(addr).or_insert(0) += 1;
        }
    }

    /// 注销指定跳板槽位上的一次 `hook.attach` 登记
    pub fn unregister_deferred_attach(&mut self, addr: u64) {
        if let Some(cnt) = self.deferred_attach_counts.get_mut(&addr) {
            if *cnt <= 1 {
                self.deferred_attach_counts.remove(&addr);
            } else {
                *cnt -= 1;
            }
        }
    }

    /// 查询指定跳板槽位是否需要延后内置 HLE 以配合 `hook.attach`
    #[inline]
    pub fn has_deferred_attach(&self, addr: u64) -> bool {
        self.deferred_attach_counts.contains_key(&addr)
    }

    /// 在前置跳板 Hook 决定延后执行时标记本轮访问
    #[inline]
    pub fn begin_deferred_attach(&mut self, addr: u64) {
        self.deferred_attach_pending.insert(addr);
        self.deferred_attach_progress.insert(addr, 0);
    }

    /// 推进一次 `attach` `onEnter` 计数；若全部 `onEnter` 已完成则返回 `true` 并清理本轮状态
    pub fn advance_deferred_attach(&mut self, addr: u64) -> bool {
        if !self.deferred_attach_pending.contains(&addr) {
            return false;
        }
        let target = self.deferred_attach_counts.get(&addr).copied().unwrap_or(0);
        let entry = self.deferred_attach_progress.entry(addr).or_insert(0);
        *entry += 1;
        if *entry >= target {
            self.deferred_attach_pending.remove(&addr);
            self.deferred_attach_progress.remove(&addr);
            true
        } else {
            false
        }
    }

    /// 清理所有绑定到 Guest 堆指针或瞬态设备状态的缓存（供快照回滚 / 磁带恢复 / 设备画像切换调用，防 UAF）
    pub(crate) fn clear_transient_caches(&mut self) {
        self.egl_str_cache.clear();
        self.last_egl_error = 0x3000;
        self.deferred_attach_pending.clear();
        self.deferred_attach_progress.clear();
    }

    /// 捕获与 Guest 堆地址强绑定的 HLE 运行时句柄/状态快照（供 `EmuSnapshot` 恢复，避免回滚后出现悬空 Guest 堆指针）
    pub(crate) fn capture_snapshot(&self) -> TrampolineSnapshot {
        TrampolineSnapshot {
            pthread_keys: self.pthread_keys.clone(),
            pthread_key_values: self.pthread_key_values.clone(),
            next_pthread_key: self.next_pthread_key,
            next_pthread_tid: self.next_pthread_tid,
            pending_threads: self.pending_threads.clone(),
            pthread_exit_stack: self.pthread_exit_stack.clone(),
            threads: self.threads.clone(),
            stdio_streams: self.stdio_streams.clone(),
            dir_streams: self.dir_streams.clone(),
            asset_streams: self.asset_streams.clone(),
            asset_dirs: self.asset_dirs.clone(),
            prop_infos: self.prop_infos.clone(),
            last_dlerror: self.last_dlerror.clone(),
            lcg48_state: self.lcg48_state,
            data_symbols: self.data_symbols.clone(),
            next_data_addr: self.next_data_addr,
            strtok_cursor: self.strtok_cursor,
        }
    }

    /// 恢复 HLE 运行时句柄/状态快照，并清理不可克隆的宿主机流与瞬态 Guest 指针缓存
    pub(crate) fn restore_snapshot(&mut self, snap: &TrampolineSnapshot) {
        self.pthread_keys = snap.pthread_keys.clone();
        self.pthread_key_values = snap.pthread_key_values.clone();
        self.next_pthread_key = snap.next_pthread_key;
        self.next_pthread_tid = snap.next_pthread_tid;
        self.pending_threads = snap.pending_threads.clone();
        self.pthread_exit_stack = snap.pthread_exit_stack.clone();
        let auto_run = self.threads.auto_run;
        self.threads = snap.threads.clone();
        self.threads.auto_run = auto_run;
        self.stdio_streams = snap.stdio_streams.clone();
        self.dir_streams = snap.dir_streams.clone();
        self.asset_streams = snap.asset_streams.clone();
        self.asset_dirs = snap.asset_dirs.clone();
        self.prop_infos = snap.prop_infos.clone();
        self.zlib_streams.clear();
        self.last_dlerror = snap.last_dlerror.clone();
        self.lcg48_state = snap.lcg48_state;
        self.data_symbols = snap.data_symbols.clone();
        self.next_data_addr = snap.next_data_addr;
        self.strtok_cursor = snap.strtok_cursor;
        self.clear_transient_caches();
    }

    /// The open streams, which no snapshot keeps.
    pub(crate) fn swap_zlib_streams(
        &mut self,
        streams: HashMap<u64, ZlibStreamState>,
    ) -> HashMap<u64, ZlibStreamState> {
        std::mem::replace(&mut self.zlib_streams, streams)
    }

    pub(crate) fn clear_zlib_streams(&mut self) {
        self.zlib_streams.clear();
    }

    #[inline]
    pub(crate) fn push_hle_event(&mut self, ev: crate::tracer::HleOpEvent) {
        if self.pending_hle_len < self.pending_hle_events.len() {
            self.pending_hle_events[self.pending_hle_len] = Some(ev);
            self.pending_hle_len += 1;
        }
    }

    #[inline]
    pub(crate) fn drain_hle_events(&mut self) -> ([Option<crate::tracer::HleOpEvent>; 3], usize) {
        let out = self.pending_hle_events;
        let len = self.pending_hle_len;
        self.pending_hle_events = [None, None, None];
        self.pending_hle_len = 0;
        (out, len)
    }

    /// 同步已加载 ELF 模块元数据（供 `dlopen`/`dlsym`/`dladdr`/`dl_iterate_phdr` 查询）
    /// Records the message the next `dlerror()` returns.
    pub fn set_last_dlerror(&mut self, msg: String) {
        self.last_dlerror = Some(msg);
    }

    /// The `dlopen` handle of the loaded module named `name`, if any.
    pub fn dlopen_handle_of(&self, name: &str) -> Option<u64> {
        self.loaded_modules
            .iter()
            .position(|m| m.name == name)
            .map(|idx| DL_HANDLE_MAIN + 1 + idx as u64)
    }

    /// The library a `dlopen` handle stands for.
    pub fn module_of_handle(&self, handle: u64) -> Option<&DlModuleEntry> {
        self.loaded_modules.get(handle.checked_sub(DL_HANDLE_MAIN + 1)? as usize)
    }

    /// The loaded library whose image holds `addr`.
    pub fn module_at(&self, addr: u64) -> Option<&DlModuleEntry> {
        self.loaded_modules
            .iter()
            .find(|m| addr.checked_sub(m.base_addr).is_some_and(|off| off < m.image_size))
    }

    /// The descriptor behind a guest `FILE*`.
    pub fn stdio_fd(&self, stream: u64) -> Option<i32> {
        self.stdio_streams.get(&stream).map(|s| s.fd)
    }

    pub(crate) fn slot_index(&self, addr: u64) -> Option<usize> {
        let off = addr.checked_sub(TRAMPOLINE_BASE)?;
        let idx = (off / 4) as usize;
        (off % 4 == 0 && idx < self.slot_count()).then_some(idx)
    }

    /// The symbol registered at slot `addr`. Searches the table: callers keep the answer.
    pub(crate) fn slot_name(&self, addr: u64) -> Option<&str> {
        let known = &sys_stubs::catalogue().names;
        let mut all = self.name_to_addr.iter().chain(known.iter());
        all.find(|(_, &a)| a == addr).map(|(n, _)| n.as_str())
    }

    /// Records what tells the module at `base_addr` apart from others of its name.
    pub fn set_module_identity(&mut self, base_addr: u64, identity: ModuleIdentity) {
        self.module_identities.insert(base_addr, identity);
    }

    /// Index in `loaded_modules` of the library `dlopen(raw)` gives an existing handle for.
    ///
    /// As in bionic, a bare name is a `DT_SONAME`; the file name counts only where the linker would
    /// find that file ([`ModuleIdentity::found_by_file_name`]). A path (normalised) means that very
    /// file: `file` is its content when the guest file system has it. Modules without an identity,
    /// and paths to files the emulator does not have, are matched by file name.
    ///
    /// Of the system libraries only the public ones count: the others are in namespaces an app's
    /// libraries have no access to.
    fn find_dlopen_module(&self, raw: &str, file: Option<&[u8]>) -> Option<usize> {
        let is_path = raw.contains('/');
        let base = raw.rsplit('/').next().unwrap_or(raw);
        // Android extracts packed libraries to `<cache>/libfoo.so_<pid>` (or `.so.<n>`): match the
        // module by its canonical `libfoo.so` name too.
        let canon = canonical_so_name(base);
        let identity = |m: &DlModuleEntry| self.module_identities.get(&m.base_addr);
        let named = |m: &DlModuleEntry| {
            let m_base = m.name.rsplit('/').next().unwrap_or(&m.name);
            m.name == raw || m_base == base || m_base == canon
        };
        // 优先匹配真实已加载模块，其次匹配合成系统库 ELF64 桩
        let is_stub = |m: &DlModuleEntry| crate::loader::sys_stubs::is_sys_stub_addr(m.base_addr);
        let find = |pred: &dyn Fn(&DlModuleEntry) -> bool| {
            self.loaded_modules
                .iter()
                .position(|m| !is_stub(m) && pred(m))
                .or_else(|| self.loaded_modules.iter().position(|m| app_may_open(m) && pred(m)))
        };
        if is_path {
            // Loaded from this path: the same handle, also after the guest changed or removed the file.
            if let Some(i) =
                find(&|m| identity(m).is_some_and(|id| id.guest_path.as_deref() == Some(raw)))
            {
                return Some(i);
            }
            let content = file.map(ModuleIdentity::content_of);
            return find(&|m| {
                // A file the guest wrote is never one of the synthetic system libraries.
                named(m)
                    && content.is_none_or(|c| match identity(m) {
                        Some(id) => id.content == c,
                        None => !is_stub(m),
                    })
            });
        }
        find(&|m| identity(m).is_some_and(|id| id.soname.as_deref() == Some(raw))).or_else(|| {
            find(&|m| {
                named(m)
                    && identity(m).is_none_or(|id| {
                        id.soname.as_deref().is_none_or(|s| s == canon) || id.found_by_file_name()
                    })
            })
        })
    }

    /// `dlsym`, called from the code before `caller`. The error is the text `dlerror` gives.
    fn find_symbol(&self, handle: u64, name: &str, caller: u64) -> Result<u64, String> {
        const RTLD_NEXT: u64 = u64::MAX;
        let undefined = || format!("undefined symbol: {name}");
        let stub = |m: &DlModuleEntry| sys_stubs::is_sys_stub_addr(m.base_addr);
        let get = |m: &DlModuleEntry| m.symbols.get(name).copied();
        let system = || self.loaded_modules.iter().filter(|m| app_may_open(m)).find_map(get);
        // A name a script took over exists for the guest, whoever would export it.
        let hooked = || {
            let slot = self.get_addr(name)?;
            (self.is_slot_suppressed(slot) || self.has_deferred_attach(slot))
                .then(|| self.guest_address(name, slot, std::iter::empty()))
        };
        // Without the images (a sysroot of real libraries) libc's variables are ours.
        let variable = || self.get_data_symbol(name).filter(|_| Self::is_builtin_data_symbol(name));
        if handle == 0 || handle == RTLD_NEXT || handle == DL_HANDLE_MAIN {
            let own = (handle == RTLD_NEXT).then(|| self.module_at(caller).map(|m| m.base_addr)).flatten();
            return self
                .loaded_modules
                .iter()
                .filter(|m| !stub(m) && Some(m.base_addr) != own)
                .find_map(get)
                .or_else(system)
                .or_else(variable)
                .or_else(hooked)
                .ok_or_else(undefined);
        }
        let m = self
            .module_of_handle(handle)
            .ok_or_else(|| format!("dlsym failed: invalid handle: 0x{handle:x}"))?;
        let below = || {
            if stub(m) {
                // The libraries it needs, as far as they are more than the linker.
                let needed: &[&str] = match m.name.rsplit('/').next() {
                    Some("libdl.so") => &[],
                    Some("libc.so") => &["libdl.so"],
                    _ => &["libc.so", "libdl.so"],
                };
                needed.iter().find_map(|lib| {
                    let is = |m: &&DlModuleEntry| m.name.rsplit('/').next() == Some(*lib);
                    self.loaded_modules.iter().find(is).and_then(get)
                })
            } else {
                system()
            }
        };
        get(m).or_else(below).or_else(variable).or_else(hooked).ok_or_else(undefined)
    }

    /// Whether host file `host`, found for `dlopen(raw)`, is a loaded library that the device's
    /// linker would not find by that name: a host may keep libraries the app extracted beside the
    /// ones of its library directory.
    fn is_hidden_library(&self, raw: &str, host: &std::path::Path) -> bool {
        let hidden = |id: &&ModuleIdentity| {
            !id.found_by_file_name() && id.soname.as_deref().is_some_and(|s| s != raw)
        };
        let mut known = self.module_identities.values().filter(hidden).peekable();
        if raw.contains('/') || known.peek().is_none() {
            return false;
        }
        std::fs::read(host).is_ok_and(|bytes| {
            let content = ModuleIdentity::content_of(&bytes);
            known.any(|id| id.content == content)
        })
    }

    pub fn register_loaded_module(&mut self, entry: DlModuleEntry) {
        let entry_base = entry.name.rsplit('/').next().unwrap_or(&entry.name);
        let entry_is_stub = crate::loader::sys_stubs::is_sys_stub_addr(entry.base_addr);
        if let Some(existing) = self.loaded_modules.iter_mut().find(|m| {
            m.base_addr == entry.base_addr
                || m.name == entry.name
                || (!entry_is_stub
                    && crate::loader::sys_stubs::is_sys_stub_addr(m.base_addr)
                    && m.name.rsplit('/').next().unwrap_or(&m.name) == entry_base)
        }) {
            *existing = entry;
        } else {
            self.loaded_modules.push(entry);
        }
    }

    /// 推进标准 POSIX 48-bit LCG (`X_{n+1} = (0x5DEECE66D * X_n + 0xB) mod 2^48`)
    fn next_lcg48(&mut self) -> u64 {
        self.lcg48_state = self
            .lcg48_state
            .wrapping_mul(0x5DEE_CE66D)
            .wrapping_add(0xB)
            & 0xFFFF_FFFF_FFFF;
        self.lcg48_state
    }

    /// 按符号名获取或预注册导入跳板地址（支持在 `emu.load` 之前或之后挂符号级 Hook）
    pub fn resolve_or_register_import<B: CpuBackend + ?Sized>(
        &mut self,
        uc: &mut B,
        mem: &mut MemoryManager,
        name: &str,
    ) -> EmuResult<u64> {
        if let Some(addr) = self.get_addr(name) {
            return Ok(addr);
        }
        let action = HleBuiltin::from_symbol(name)
            .unwrap_or_else(|| HleBuiltin::UnimplementedStub(name.to_string()));
        self.register(uc, mem, name, action)
    }

    /// 映射跳板区内存（初始映射 64KB，按需使用）
    pub fn init<B: CpuBackend + ?Sized>(
        &mut self,
        uc: &mut B,
        mem: &mut MemoryManager,
    ) -> EmuResult<()> {
        if self.initialized {
            return Ok(());
        }
        mem.map_labeled(
            uc,
            TRAMPOLINE_BASE,
            PAGE_SIZE * 16,
            Prot::READ | Prot::EXEC,
            "[emu:hle_trampoline]",
            0,
        )?;
        self.write_slots(uc, mem)?;
        for (at, code) in stub_code() {
            for (i, insn) in code.iter().enumerate() {
                mem.write_u32(uc, at + (i as u64) * 4, *insn)?;
            }
        }
        self.init_builtin_data_symbols(uc, mem)?;
        self.initialized = true;
        Ok(())
    }

    /// Writes the instruction all slots in use consist of.
    fn write_slots<B: CpuBackend + ?Sized>(&self, uc: &mut B, mem: &MemoryManager) -> EmuResult<()> {
        let insn = if uc.kind().writes_svc_trampolines() { ARM64_SVC_HLE_INSN } else { ARM64_RET_INSN };
        mem.write(uc, TRAMPOLINE_BASE, &insn.to_le_bytes().repeat(self.slot_count()))
    }

    /// The table now lies in the libc image: guests get the address of the function in front of a
    /// slot, and the variables are libc's `.bss`.
    pub(crate) fn enter_libc<B: CpuBackend + ?Sized>(
        &mut self,
        uc: &mut B,
        mem: &mut MemoryManager,
    ) -> EmuResult<()> {
        self.in_libc = true;
        self.write_slots(uc, mem)?;
        let rw = Prot::READ | Prot::WRITE;
        mem.map_over(uc, HLE_DATA_BASE, self.data_mapped_end, rw, BSS_LABEL, 0)?;
        mem.add_sparse(crate::memory::SparseRegion {
            start: self.data_mapped_end,
            end: HLE_DATA_BASE + HLE_DATA_SIZE,
            perms: rw,
            label: BSS_LABEL.to_string(),
            file_offset: 0,
            shared: false,
            unmodelled: false,
            content: None,
        });
        Ok(())
    }

    fn slot_count(&self) -> usize {
        sys_stubs::catalogue().slots.len() + self.slots.len()
    }

    /// The address a guest gets for the function `name`, whose slot is `slot`: as the first of the
    /// `needed` libraries exports it.
    pub(crate) fn guest_address<'a>(
        &self,
        name: &str,
        slot: u64,
        needed: impl Iterator<Item = &'a str>,
    ) -> u64 {
        if !self.in_libc {
            return slot;
        }
        let known = sys_stubs::catalogue();
        let entry = known.exported_by(name, needed).unwrap_or_else(|| known.entry(name, slot));
        if self.module_at(entry).is_some() { entry } else { slot }
    }

    /// Length and hash of the file of the library at `base`.
    pub(crate) fn module_content(&self, base: u64) -> Option<(usize, u64)> {
        self.module_identities.get(&base).map(|id| id.content)
    }

    pub(crate) fn modules(&self) -> &[DlModuleEntry] {
        &self.loaded_modules
    }

    /// Where a library lies on the device.
    pub(crate) fn module_path(&self, m: &DlModuleEntry) -> String {
        self.module_identities
            .get(&m.base_addr)
            .map(|id| id.shown_path.clone())
            .filter(|path| !path.is_empty())
            .unwrap_or_else(|| m.name.clone())
    }

    /// A string in the linker's memory; the same one gets the same address.
    pub(crate) fn linker_name<B: CpuBackend + ?Sized>(&mut self, uc: &mut B, s: &str) -> u64 {
        if let Some(&at) = self.linker_strings.get(s) {
            return at;
        }
        let at = process_image::linker_string(uc, s);
        if at != 0 {
            self.linker_strings.insert(s.to_string(), at);
        }
        at
    }

    /// 判断符号名是否属于内置 libc/Bionic 全局数据符号（即使 `.dynsym` 为 `STT_NOTYPE` 也不得落入可执行跳板）
    pub fn is_builtin_data_symbol(name: &str) -> bool {
        matches!(
            name,
            "environ"
                | "__environ"
                | "_environ"
                | "__sF"
                | "stdin"
                | "stdout"
                | "stderr"
                | "__stack_chk_guard"
                | "optind"
                | "opterr"
                | "optopt"
                | "optarg"
                | "optreset"
                | "tzname"
                | "timezone"
                | "daylight"
                | "__progname"
                | "program_invocation_name"
                | "program_invocation_short_name"
                | "_ctype_"
        )
    }

    /// 在 `HLE_DATA_BASE` 可读可写区按对齐分配一段清零内存（按页增量映射，避免与 RX 跳板区混用）
    fn alloc_hle_data<B: CpuBackend + ?Sized>(
        &mut self,
        uc: &mut B,
        mem: &mut MemoryManager,
        size: u64,
        align: u64,
    ) -> EmuResult<u64> {
        let eff_align = align.max(8);
        let addr = align_up(self.next_data_addr, eff_align);
        let alloc_len = align_up(size.max(8), 8);
        let end = addr
            .checked_add(alloc_len)
            .ok_or_else(|| crate::error::EmuError::Backend("HLE 数据区地址溢出".into()))?;
        let limit = HLE_DATA_BASE + HLE_DATA_SIZE;
        if end > limit {
            return Err(crate::error::EmuError::Backend(format!(
                "HLE 数据区容量不足: need {end:#x} > limit {limit:#x}"
            )));
        }
        let prev_mapped_end = self.data_mapped_end;
        if end > self.data_mapped_end {
            let map_start = self.data_mapped_end;
            let min_chunk = if map_start == HLE_DATA_BASE {
                PAGE_SIZE * 4
            } else {
                PAGE_SIZE
            };
            let map_end = align_up(end.max(map_start + min_chunk), PAGE_SIZE).min(limit);
            let map_size = map_end - map_start;
            mem.map_labeled(
                uc,
                map_start,
                map_size,
                Prot::READ | Prot::WRITE,
                if self.in_libc { BSS_LABEL } else { "[emu:hle_data]" },
                0,
            )?;
            self.data_mapped_end = map_end;
        }
        // 若复用了已映射页（如 EmuSnapshot 回滚后重用尾部区域），显式清零新切分字节以确保零初始化语义
        if addr < prev_mapped_end {
            let zero_len = (end.min(prev_mapped_end) - addr) as usize;
            if zero_len > 0 {
                let zeros = vec![0u8; zero_len];
                uc.mem_write(addr, &zeros)?;
            }
        }
        self.next_data_addr = end;
        Ok(addr)
    }

    /// Address of a variable libc exports; they lie at the start of its `.bss`.
    fn libc_object<B: CpuBackend + ?Sized>(
        &mut self,
        uc: &mut B,
        mem: &mut MemoryManager,
        name: &str,
    ) -> EmuResult<u64> {
        if self.next_data_addr == HLE_DATA_BASE {
            self.alloc_hle_data(uc, mem, sys_stubs::libc_objects_size(), 16)?;
        }
        let (at, _) = sys_stubs::libc_object(name)
            .ok_or_else(|| crate::error::EmuError::SymbolNotFound(name.to_string()))?;
        Ok(HLE_DATA_BASE + at)
    }

    /// A copy of `env` in libc's data, as an array for `environ`.
    fn environment_array<B: CpuBackend + ?Sized>(
        &mut self,
        uc: &mut B,
        mem: &mut MemoryManager,
        env: &[impl AsRef<str>],
    ) -> EmuResult<u64> {
        let mut words = Vec::with_capacity(env.len() + 1);
        for entry in env {
            words.push(self.alloc_hle_cstr(uc, mem, entry.as_ref())?);
        }
        words.push(0u64);
        self.pointer_array(uc, mem, &words)
    }

    fn pointer_array<B: CpuBackend + ?Sized>(
        &mut self,
        uc: &mut B,
        mem: &mut MemoryManager,
        words: &[u64],
    ) -> EmuResult<u64> {
        let at = self.alloc_hle_data(uc, mem, (words.len() as u64) * 8, 16)?;
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        mem.write(uc, at, &bytes)?;
        Ok(at)
    }

    /// Lets `environ` show the environment of the process: the array on the initial stack, or
    /// another one if variables were added since.
    pub(crate) fn set_environment<B: CpuBackend + ?Sized>(
        &mut self,
        uc: &mut B,
        mem: &mut MemoryManager,
        vfs: &VirtualFs,
    ) -> EmuResult<()> {
        let (env, initial) = (vfs.environment(), vfs.initial_environment());
        let stack = vfs.initial_stack();
        let array = if env == initial {
            stack.envp
        } else {
            // As `setenv` leaves it: the first variables stay on the stack, where the path of the
            // executable follows them.
            let mut on_stack = HashMap::new();
            let mut at = stack.environment.0;
            for entry in &initial {
                on_stack.insert(entry.as_str(), at);
                at += entry.len() as u64 + 1;
            }
            let mut words = Vec::with_capacity(env.len() + 1);
            for entry in &env {
                words.push(match on_stack.get(entry.as_str()) {
                    Some(&at) => at,
                    None => self.alloc_hle_cstr(uc, mem, entry)?,
                });
            }
            words.push(0);
            self.pointer_array(uc, mem, &words)?
        };
        let variable = self.libc_object(uc, mem, "environ")?;
        mem.write_u64(uc, variable, array)
    }

    /// 写入 NUL 结尾的常量 C 字符串到 HLE 数据区并返回其地址
    fn alloc_hle_cstr<B: CpuBackend + ?Sized>(
        &mut self,
        uc: &mut B,
        mem: &mut MemoryManager,
        s: &str,
    ) -> EmuResult<u64> {
        let mut bytes = s.as_bytes().to_vec();
        bytes.push(0);
        let addr = self.alloc_hle_data(uc, mem, bytes.len() as u64, 8)?;
        uc.mem_write(addr, &bytes)?;
        Ok(addr)
    }

    /// 预初始化常用 libc / Bionic 全局数据符号（`environ` / `__sF` / `stdin`/`stdout`/`stderr` / `__stack_chk_guard` / `getopt` / `tzname` / `__progname` / `_ctype_`）
    /// 按符号及别名逐项幂等补齐：复用同组任一已有符号地址，绝不覆盖既有槽位，兼容旧版 `.rtape` 增量补初始化。
    fn init_builtin_data_symbols<B: CpuBackend + ?Sized>(
        &mut self,
        uc: &mut B,
        mem: &mut MemoryManager,
    ) -> EmuResult<()> {
        // The variables come first in `.bss`.
        self.libc_object(uc, mem, "environ")?;

        // 1. environ / __environ / _environ (`char **environ`)：复用同组任一已有别名，缺失别名增量补齐
        const ENV_ALIASES: [&str; 3] = ["environ", "__environ", "_environ"];
        let environ_entry = if let Some(existing) = ENV_ALIASES
            .iter()
            .find_map(|&alias| self.data_symbols.get(alias).copied())
        {
            existing
        } else {
            // [`Self::set_environment`] moves it to the initial stack where there is one.
            let env_array_addr = self.environment_array(uc, mem, process_image::initial_env())?;
            let environ_var_addr = self.libc_object(uc, mem, "environ")?;
            mem.write_u64(uc, environ_var_addr, env_array_addr)?;
            (environ_var_addr, 8)
        };
        for alias in ENV_ALIASES {
            self.data_symbols
                .entry(alias.to_string())
                .or_insert(environ_entry);
        }

        // 2. __sF (`FILE __sF[3]`) 与 `stdin` / `stdout` / `stderr` (`FILE *`)：基表与各标准流指针各自独立幂等补齐
        const BIONIC_FILE_SIZE: u64 = 152;
        let sf_base = if let Some(&(existing_sf, _)) = self.data_symbols.get("__sF") {
            existing_sf
        } else {
            let sf_base = self.libc_object(uc, mem, "__sF")?;
            for fd in 0..3i32 {
                let fp = sf_base + (fd as u64) * BIONIC_FILE_SIZE;
                write_bionic_file_struct(uc, fp, fd);
                self.stdio_streams.entry(fp).or_insert(StdioStream {
                    fd,
                    eof: false,
                    err: false,
                    ungetc_buf: None,
                    is_popen: false,
                    exit_status: 0,
                });
            }
            self.data_symbols
                .insert("__sF".to_string(), (sf_base, BIONIC_FILE_SIZE * 3));
            sf_base
        };
        for (i, name) in ["stdin", "stdout", "stderr"].iter().enumerate() {
            if !self.data_symbols.contains_key(*name) {
                let var_addr = self.libc_object(uc, mem, name)?;
                mem.write_u64(uc, var_addr, sf_base + (i as u64) * BIONIC_FILE_SIZE)?;
                self.data_symbols.insert((*name).to_string(), (var_addr, 8));
            }
        }

        // 3. __stack_chk_guard（与 TLS_SLOT_STACK_GUARD 保持一致）
        if !self.data_symbols.contains_key("__stack_chk_guard") {
            let guard_addr = self.libc_object(uc, mem, "__stack_chk_guard")?;
            mem.write_u64(uc, guard_addr, crate::cpu::DEFAULT_STACK_GUARD)?;
            self.data_symbols
                .insert("__stack_chk_guard".to_string(), (guard_addr, 8));
        }

        // 4. getopt / 时区 / __progname 等高频 libc 数据符号
        for name in ["optind", "opterr"] {
            if !self.data_symbols.contains_key(name) {
                let addr = self.libc_object(uc, mem, name)?;
                mem.write_u32(uc, addr, 1)?;
                self.data_symbols.insert(name.to_string(), (addr, 8));
            }
        }
        for name in ["optopt", "optarg", "optreset", "timezone", "daylight"] {
            if !self.data_symbols.contains_key(name) {
                let addr = self.libc_object(uc, mem, name)?;
                self.data_symbols.insert(name.to_string(), (addr, 8));
            }
        }
        if !self.data_symbols.contains_key("tzname") {
            let utc_str = self.alloc_hle_cstr(uc, mem, "UTC")?;
            let tzname_addr = self.libc_object(uc, mem, "tzname")?;
            mem.write_u64(uc, tzname_addr, utc_str)?;
            mem.write_u64(uc, tzname_addr + 8, utc_str)?;
            self.data_symbols
                .insert("tzname".to_string(), (tzname_addr, 16));
        }

        const PROGNAME_ALIASES: [&str; 3] = [
            "__progname",
            "program_invocation_name",
            "program_invocation_short_name",
        ];
        let prog_entry = if let Some(existing) = PROGNAME_ALIASES
            .iter()
            .find_map(|&alias| self.data_symbols.get(alias).copied())
        {
            existing
        } else {
            let prog_str = self.alloc_hle_cstr(uc, mem, "app_process64")?;
            let prog_var = self.libc_object(uc, mem, "__progname")?;
            mem.write_u64(uc, prog_var, prog_str)?;
            (prog_var, 8)
        };
        for alias in PROGNAME_ALIASES {
            self.data_symbols
                .entry(alias.to_string())
                .or_insert(prog_entry);
        }

        // 5. Android Bionic `_ctype_` (`extern const char* _ctype_`)：
        // GOT 存 `&_ctype_`（8B 全局指针），解引用一次得到 257B 分类表基址（下标 0 对应 EOF=-1，下标 1+c 对应 ASCII c）
        if !self.data_symbols.contains_key("_ctype_") {
            let ctype_table = build_bionic_ctype_table();
            let ctype_table_addr = self.alloc_hle_data(uc, mem, ctype_table.len() as u64, 16)?;
            uc.mem_write(ctype_table_addr, &ctype_table)?;
            let ctype_var_addr = self.libc_object(uc, mem, "_ctype_")?;
            mem.write_u64(uc, ctype_var_addr, ctype_table_addr)?;
            self.data_symbols
                .insert("_ctype_".to_string(), (ctype_var_addr, 8));
        }
        Ok(())
    }

    /// 解析内置 libc 数据符号（仅处理内置数据符号；必要时自动初始化或按旧 `.rtape` 延迟补齐缺失项）
    pub fn resolve_builtin_data_symbol<B: CpuBackend + ?Sized>(
        &mut self,
        uc: &mut B,
        mem: &mut MemoryManager,
        name: &str,
    ) -> EmuResult<Option<u64>> {
        if !Self::is_builtin_data_symbol(name) {
            return Ok(None);
        }
        if !self.initialized {
            self.init(uc, mem)?;
        } else if self.data_mapped_end == HLE_DATA_BASE || !self.data_symbols.contains_key(name) {
            self.init_builtin_data_symbols(uc, mem)?;
        }
        Ok(self.data_symbols.get(name).map(|&(addr, _)| addr))
    }

    /// 通用 `STT_OBJECT` 兜底：为未实现的外部数据符号分配一段可读可写零内存并打 WARN，绝不填入可执行跳板地址
    pub fn alloc_unimplemented_data_symbol<B: CpuBackend + ?Sized>(
        &mut self,
        uc: &mut B,
        mem: &mut MemoryManager,
        name: &str,
        sym_size: u64,
    ) -> EmuResult<u64> {
        if !self.initialized {
            self.init(uc, mem)?;
        } else if self.data_mapped_end == HLE_DATA_BASE {
            self.init_builtin_data_symbols(uc, mem)?;
        }
        if let Some(&(addr, alloc_size)) = self.data_symbols.get(name) {
            if sym_size > alloc_size {
                tracing::warn!(
                    target: "runidbg::linker",
                    symbol = name,
                    requested_size = sym_size,
                    allocated_size = alloc_size,
                    addr = format_args!("{addr:#x}"),
                    "跨模块复用同名未实现数据符号 (STT_OBJECT)，新请求尺寸大于已分配槽位"
                );
            }
            return Ok(addr);
        }
        let alloc_size = sym_size.clamp(64, 64 * 1024);
        let addr = self.alloc_hle_data(uc, mem, alloc_size, 16)?;
        tracing::warn!(
            target: "runidbg::linker",
            symbol = name,
            sym_size,
            alloc_size,
            addr = format_args!("{addr:#x}"),
            "未实现的数据符号 (STT_OBJECT)，已分配 RW 零内存替代可执行 HLE 跳板"
        );
        self.data_symbols
            .insert(name.to_string(), (addr, alloc_size));
        Ok(addr)
    }

    /// 查询已分配的 HLE 数据符号地址（供 `dlsym` / 跨模块 `STT_NOTYPE` 共享调用）
    pub fn get_data_symbol(&self, name: &str) -> Option<u64> {
        self.data_symbols.get(name).map(|&(addr, _)| addr)
    }

    /// 查询已分配的 HLE 数据符号地址并在新请求尺寸超出已分配槽位时发出 WARN
    pub fn get_data_symbol_checked(&self, name: &str, requested_size: u64) -> Option<u64> {
        let &(addr, alloc_size) = self.data_symbols.get(name)?;
        if requested_size > alloc_size {
            tracing::warn!(
                target: "runidbg::linker",
                symbol = name,
                requested_size,
                allocated_size = alloc_size,
                addr = format_args!("{addr:#x}"),
                "跨模块复用同名数据符号 (STT_OBJECT/STT_NOTYPE)，新请求尺寸大于已分配槽位"
            );
        }
        Some(addr)
    }

    /// 注册一个符号到跳板槽位，并写入 `RET`（Unicorn）或 `SVC #0x1001`（非 Unicorn）
    pub fn register<B: CpuBackend + ?Sized>(
        &mut self,
        uc: &mut B,
        mem: &mut MemoryManager,
        name: &str,
        action: HleBuiltin,
    ) -> EmuResult<u64> {
        if !self.initialized {
            self.init(uc, mem)?;
        }
        if let Some(addr) = self.get_addr(name) {
            return Ok(addr);
        }

        let slot_idx = self.slot_count() as u64;
        let addr = TRAMPOLINE_BASE + slot_idx * 4;
        if addr >= PTHREAD_CREATE_STUB_ADDR {
            return Err(crate::error::EmuError::Backend(format!("no slot left for `{name}`")));
        }
        let slot_insn = if uc.kind().writes_svc_trampolines() {
            ARM64_SVC_HLE_INSN
        } else {
            ARM64_RET_INSN
        };
        mem.write_u32(uc, addr, slot_insn)?;
        self.slots.push(action);
        self.name_to_addr.insert(name.to_string(), addr);
        Ok(addr)
    }

    /// O(1) 按 PC 地址查找跳板动作
    #[inline]
    pub fn lookup(&self, pc: u64) -> Option<HleBuiltin> {
        if pc < TRAMPOLINE_BASE || !(pc - TRAMPOLINE_BASE).is_multiple_of(4) {
            return None;
        }
        let idx = ((pc - TRAMPOLINE_BASE) / 4) as usize;
        let known = &sys_stubs::catalogue().slots;
        known.get(idx).or_else(|| self.slots.get(idx - known.len())).cloned()
    }

    pub fn get_addr(&self, name: &str) -> Option<u64> {
        let known = &sys_stubs::catalogue().names;
        known.get(name).or_else(|| self.name_to_addr.get(name)).copied()
    }

    /// Enables/disables POSIX detach/join semantics for safe-point thread execution.
    pub(crate) fn set_thread_auto_run(&mut self, enabled: bool) {
        self.threads.auto_run = enabled;
    }

    /// Number of created threads that have not run yet.
    pub fn pending_thread_count(&self) -> usize {
        self.pending_threads.len()
    }

    /// Removes and returns the oldest pending thread: `(pthread_t, thread, detached)`.
    pub(crate) fn take_next_pending_thread(&mut self) -> Option<(u64, PendingThread, bool)> {
        let handle = *self.pending_threads.iter().min_by_key(|(_, t)| t.tid)?.0;
        let thread = self.pending_threads.remove(&handle)?;
        Some((handle, thread, self.threads.detached.contains(&handle)))
    }

    /// Records the end of a safe-point thread run: `Some(retval)` = finished, `None` = abandoned.
    pub(crate) fn record_thread_end(&mut self, tid: u64, retval: Option<u64>) {
        match retval {
            Some(v) => {
                if self.threads.detached.remove(&tid) {
                    // Detached thread finished: its resources are released, nothing to join.
                } else {
                    self.threads.finished.insert(tid, v);
                }
            }
            None => {
                self.threads.abandoned.insert(tid);
            }
        }
    }

    /// Swaps the `pthread_exit` unwind frame stack (used to isolate a safe-point thread run).
    pub(crate) fn swap_pthread_exit_stack(&mut self, frames: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
        std::mem::replace(&mut self.pthread_exit_stack, frames)
    }

    /// Whether the `pthread_exit` frame `(frame_sp, retval_slot)` is still on the unwind stack.
    pub(crate) fn has_pthread_exit_frame(&self, frame: (u64, u64)) -> bool {
        self.pthread_exit_stack.contains(&frame)
    }

    pub(crate) fn export_tape_state(&self) -> TrampolineTapeState {
        // Which exported functions the first slots stand for, then the names of the others.
        let known = sys_stubs::catalogue();
        let mut slot_names = vec![String::new(); self.slots.len() + 1];
        slot_names[0].clone_from(&known.fingerprint);
        for (name, &addr) in &self.name_to_addr {
            let idx = ((addr - TRAMPOLINE_BASE) / 4) as usize;
            if let Some(entry) = (idx + 1).checked_sub(known.slots.len()).and_then(|i| slot_names.get_mut(i)) {
                entry.clone_from(name);
            }
        }
        TrampolineTapeState {
            slot_names,
            pthread_keys: self.pthread_keys.iter().map(|(&k, &v)| (k, v)).collect(),
            next_pthread_key: self.next_pthread_key,
            next_pthread_tid: self.next_pthread_tid,
            pending_threads: self
                .pending_threads
                .iter()
                .map(|(&handle, t)| (handle, t.start, t.arg))
                .collect(),
            pthread_exit_stack: self.pthread_exit_stack.clone(),
            stdio_streams: self
                .stdio_streams
                .iter()
                .map(|(&k, v)| (k, v.clone()))
                .collect(),
            dir_streams: self
                .dir_streams
                .iter()
                .map(|(&k, v)| (k, v.clone()))
                .collect(),
            asset_streams: self
                .asset_streams
                .iter()
                .map(|(&k, v)| (k, v.clone()))
                .collect(),
            asset_dirs: self
                .asset_dirs
                .iter()
                .map(|(&k, v)| (k, v.clone()))
                .collect(),
            prop_infos: self
                .prop_infos
                .iter()
                .map(|(&k, v)| (k, v.clone()))
                .collect(),
            last_dlerror: self.last_dlerror.clone(),
            loaded_modules: self
                .loaded_modules
                .iter()
                .filter(|m| !sys_stubs::is_sys_stub_addr(m.base_addr))
                .cloned()
                .collect(),
            lcg48_state: self.lcg48_state,
            errno_addr: self.errno_addr,
            hle_data: (self.data_mapped_end > HLE_DATA_BASE).then(|| HleDataTapeState {
                data_symbols: self
                    .data_symbols
                    .iter()
                    .map(|(k, &(a, sz))| (k.clone(), a, sz))
                    .collect(),
                next_data_addr: self.next_data_addr,
                data_mapped_end: self.data_mapped_end,
            }),
        }
    }

    /// 从 `.rtape` 恢复 HLE 跳板表元数据，并按目标后端重写全部 HLE 槽位指令（`RET` 或 `SVC #0x1001`）
    pub(crate) fn restore_tape_state_and_rewrite<B: CpuBackend + ?Sized>(
        &mut self,
        uc: &mut B,
        mem: &MemoryManager,
        state: TrampolineTapeState,
    ) -> EmuResult<()> {
        let known = sys_stubs::catalogue();
        let mut names = state.slot_names.into_iter();
        if names.next().as_deref() != Some(known.fingerprint.as_str()) {
            return Err(crate::error::EmuError::Backend(
                "the tape was recorded by a version of runidbg with other system libraries".into(),
            ));
        }
        self.slots.clear();
        self.name_to_addr.clear();
        self.clear_transient_caches();
        self.linker_strings.clear();
        for name in names {
            let addr = TRAMPOLINE_BASE + self.slot_count() as u64 * 4;
            let action = HleBuiltin::from_symbol(&name)
                .unwrap_or_else(|| HleBuiltin::UnimplementedStub(name.clone()));
            self.slots.push(action);
            if !name.is_empty() {
                self.name_to_addr.insert(name, addr);
            }
        }
        self.write_slots(uc, mem)?;
        self.pthread_keys = state.pthread_keys.into_iter().collect();
        self.next_pthread_key = state.next_pthread_key;
        self.next_pthread_tid = state.next_pthread_tid;
        self.pending_threads = state
            .pending_threads
            .into_iter()
            .map(|(handle, start, arg)| {
                let tid = read_guest_u64(uc, handle + pthread::PTHREAD_TID) as u32;
                (handle, PendingThread { start, arg, tid })
            })
            .collect();
        self.pthread_exit_stack = state.pthread_exit_stack;
        // Finished/detached/abandoned records are not persisted in `.rtape` (pending threads are).
        let auto_run = self.threads.auto_run;
        self.threads = ThreadRuntime {
            auto_run,
            ..ThreadRuntime::default()
        };
        self.stdio_streams = state.stdio_streams.into_iter().collect();
        self.dir_streams = state.dir_streams.into_iter().collect();
        self.asset_streams = state.asset_streams.into_iter().collect();
        self.asset_dirs = state.asset_dirs.into_iter().collect();
        self.prop_infos = state.prop_infos.into_iter().collect();
        self.zlib_streams.clear();
        self.unimplemented_hits.clear();
        self.last_dlerror = state.last_dlerror;
        self.loaded_modules.retain(|m| sys_stubs::is_sys_stub_addr(m.base_addr));
        self.loaded_modules.extend(state.loaded_modules);
        let loaded = &self.loaded_modules;
        self.module_identities
            .retain(|base, _| loaded.iter().any(|m| m.base_addr == *base));
        self.lcg48_state = state.lcg48_state;
        self.errno_addr = state.errno_addr;
        if let Some(hd) = state.hle_data {
            let mapped = mem.mapped_pages();
            let mut page = HLE_DATA_BASE;
            while page < hd.data_mapped_end {
                if !mapped.contains(&page) {
                    return Err(crate::error::EmuError::Backend(format!(
                        "磁带 HLE 数据区页 0x{page:x} 缺失（data_mapped_end=0x{:x}）",
                        hd.data_mapped_end
                    )));
                }
                page += PAGE_SIZE;
            }
            self.data_symbols = hd
                .data_symbols
                .into_iter()
                .map(|(k, a, sz)| (k, (a, sz)))
                .collect();
            self.next_data_addr = hd.next_data_addr;
            self.data_mapped_end = hd.data_mapped_end;
        } else {
            // 兼容旧版未含 [emu:hle_data] 的 .rtape：清空旧元数据，后续按需延迟重建映射
            self.data_symbols.clear();
            self.next_data_addr = HLE_DATA_BASE;
            self.data_mapped_end = HLE_DATA_BASE;
        }
        self.strtok_cursor = 0;
        self.initialized = true;
        Ok(())
    }
}

/// HLE 跳板表内存快照（供 `EmuSnapshot` 轻量回滚，保护 Guest 堆地址关联表不发生 UAF/错位）
#[derive(Debug, Clone)]
pub(crate) struct TrampolineSnapshot {
    pthread_keys: HashMap<u32, u64>,
    /// Per-thread `pthread_setspecific` values keyed by `(tid, key)`.
    pthread_key_values: HashMap<(u32, u32), u64>,
    next_pthread_key: u32,
    next_pthread_tid: u64,
    /// Created threads that have not run yet, by `pthread_t`.
    pending_threads: HashMap<u64, PendingThread>,
    pthread_exit_stack: Vec<(u64, u64)>,
    threads: ThreadRuntime,
    stdio_streams: HashMap<u64, StdioStream>,
    dir_streams: HashMap<u64, DirStream>,
    asset_streams: HashMap<u64, AssetStream>,
    asset_dirs: HashMap<u64, AssetDirStream>,
    prop_infos: HashMap<u64, PropInfoEntry>,
    last_dlerror: Option<String>,
    lcg48_state: u64,
    data_symbols: HashMap<String, (u64, u64)>,
    next_data_addr: u64,
    strtok_cursor: u64,
}

/// HLE 数据符号区可序列化状态（供 `.rtape` 尾部扩展块 `"HLED"` 持久化，向后兼容旧磁带）
#[derive(Debug, Clone)]
pub(crate) struct HleDataTapeState {
    pub data_symbols: Vec<(String, u64, u64)>,
    pub next_data_addr: u64,
    pub data_mapped_end: u64,
}

/// HLE 跳板表可序列化状态（供 `.rtape` 磁带持久化与跨后端重写）
#[derive(Debug, Clone)]
pub(crate) struct TrampolineTapeState {
    pub slot_names: Vec<String>,
    pub pthread_keys: Vec<(u32, u64)>,
    pub next_pthread_key: u32,
    pub next_pthread_tid: u64,
    pub pending_threads: Vec<(u64, u64, u64)>,
    pub pthread_exit_stack: Vec<(u64, u64)>,
    pub stdio_streams: Vec<(u64, StdioStream)>,
    pub dir_streams: Vec<(u64, DirStream)>,
    pub asset_streams: Vec<(u64, AssetStream)>,
    pub asset_dirs: Vec<(u64, AssetDirStream)>,
    pub prop_infos: Vec<(u64, PropInfoEntry)>,
    pub last_dlerror: Option<String>,
    pub loaded_modules: Vec<DlModuleEntry>,
    pub lcg48_state: u64,
    pub errno_addr: u64,
    pub hle_data: Option<HleDataTapeState>,
}

/// 清零 152 字节 Guest `FILE` 结构体并同步写入 Bionic/简化偏移的 `_file` fd 字段（`+0x00` 与 `+0x12`）
fn write_bionic_file_struct<B: CpuBackend + ?Sized>(uc: &mut B, fp: u64, fd: i32) {
    let mut buf = [0u8; 152];
    buf[0..4].copy_from_slice(&fd.to_le_bytes());
    buf[0x12..0x14].copy_from_slice(&(fd as i16).to_le_bytes());
    let _ = uc.mem_write(fp, &buf);
}

/// 构造标准 Android Bionic `_ctype_` 257 字节 ASCII 分类表（下标 `0` 对应 `EOF=-1`，下标 `1 + c` 对应字符 `c`）。
///
/// 位掩码严格对齐 AOSP Bionic `<ctype.h>` / `/apex/com.android.runtime/lib64/bionic/libc.so`：
/// `_CTYPE_U=0x01`, `_CTYPE_L=0x02`, `_CTYPE_D=0x04`, `_CTYPE_S=0x08`,
/// `_CTYPE_P=0x10`, `_CTYPE_C=0x20`, `_CTYPE_X=0x40`, `_CTYPE_B=0x80`。
fn build_bionic_ctype_table() -> [u8; 257] {
    const U: u8 = 0x01;
    const L: u8 = 0x02;
    const D: u8 = 0x04;
    const S: u8 = 0x08;
    const P: u8 = 0x10;
    const C: u8 = 0x20;
    const X: u8 = 0x40;
    const B: u8 = 0x80;

    let mut table = [0u8; 257];
    // table[0] = 0 (EOF = -1)
    for ch in 0u8..=127u8 {
        table[1 + ch as usize] = match ch {
            0x00..=0x08 | 0x0e..=0x1f | 0x7f => C,
            0x09..=0x0d => C | S,
            0x20 => B | S,
            b'0'..=b'9' => D,
            b'A'..=b'F' => U | X,
            b'G'..=b'Z' => U,
            b'a'..=b'f' => L | X,
            b'g'..=b'z' => L,
            _ => P,
        };
    }
    table
}

/// 解析 C 风格十进制有符号整数前缀（兼容 `atoi` / `atol` / `atoll`）
fn parse_c_i64(s: &str) -> i64 {
    let bytes = s.trim_start().as_bytes();
    if bytes.is_empty() {
        return 0;
    }
    let (neg, start) = match bytes[0] {
        b'-' => (true, 1),
        b'+' => (false, 1),
        _ => (false, 0),
    };
    let mut end = start;
    while end < bytes.len() && bytes[end].is_ascii_digit() {
        end += 1;
    }
    if end == start {
        return 0;
    }
    let digits = &s.trim_start()[start..end];
    let val = digits.parse::<i64>().unwrap_or(0);
    if neg {
        val.wrapping_neg()
    } else {
        val
    }
}

#[inline]
fn is_c_space(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)
}

#[inline]
fn c_digit_val(b: u8) -> Option<u32> {
    match b {
        b'0'..=b'9' => Some(u32::from(b - b'0')),
        b'a'..=b'z' => Some(u32::from(b - b'a') + 10),
        b'A'..=b'Z' => Some(u32::from(b - b'A') + 10),
        _ => None,
    }
}

/// 严格按 C99/POSIX 语义解析前缀整数（支持 `strtol`/`strtoll`/`strtoul`/`strtoull`）
/// 返回 `(value_bits, end_byte_offset, errno_opt)`
fn parse_c_int_prefix(bytes: &[u8], base_raw: i32, is_signed: bool) -> (u64, usize, Option<i32>) {
    if base_raw != 0 && !(2..=36).contains(&base_raw) {
        return (0, 0, Some(22)); // EINVAL
    }
    let mut i = 0usize;
    while i < bytes.len() && is_c_space(bytes[i]) {
        i += 1;
    }
    let mut neg = false;
    if i < bytes.len() {
        if bytes[i] == b'-' {
            neg = true;
            i += 1;
        } else if bytes[i] == b'+' {
            i += 1;
        }
    }
    let base: u32 = if base_raw == 0 {
        if i + 2 < bytes.len()
            && bytes[i] == b'0'
            && matches!(bytes[i + 1], b'x' | b'X')
            && c_digit_val(bytes[i + 2]).is_some_and(|d| d < 16)
        {
            i += 2;
            16
        } else if i < bytes.len() && bytes[i] == b'0' {
            8
        } else {
            10
        }
    } else {
        let b = base_raw as u32;
        if b == 16
            && i + 2 < bytes.len()
            && bytes[i] == b'0'
            && matches!(bytes[i + 1], b'x' | b'X')
            && c_digit_val(bytes[i + 2]).is_some_and(|d| d < 16)
        {
            i += 2;
        }
        b
    };

    let digit_start = i;
    let mut acc: u64 = 0;
    let mut overflow = false;
    let base64 = u64::from(base);
    while i < bytes.len() {
        let Some(d) = c_digit_val(bytes[i]).filter(|&d| d < base) else {
            break;
        };
        i += 1;
        if !overflow {
            match acc
                .checked_mul(base64)
                .and_then(|v| v.checked_add(u64::from(d)))
            {
                Some(next) => acc = next,
                None => overflow = true,
            }
        }
    }

    if i == digit_start {
        return (0, 0, None);
    }

    if is_signed {
        const I64_MIN_MAG: u64 = 0x8000_0000_0000_0000;
        if neg {
            if overflow || acc > I64_MIN_MAG {
                (i64::MIN as u64, i, Some(34)) // ERANGE
            } else {
                (acc.wrapping_neg(), i, None)
            }
        } else if overflow || acc > i64::MAX as u64 {
            (i64::MAX as u64, i, Some(34)) // ERANGE
        } else {
            (acc, i, None)
        }
    } else if overflow {
        (u64::MAX, i, Some(34)) // ERANGE
    } else if neg {
        (acc.wrapping_neg(), i, None)
    } else {
        (acc, i, None)
    }
}

/// 按 C99/POSIX 语义解析前缀浮点数（支持 `strtod`/`strtof`/`atof`）
/// 返回 `(value, end_byte_offset)`
fn parse_c_float_prefix(bytes: &[u8]) -> (f64, usize) {
    let mut i = 0usize;
    while i < bytes.len() && is_c_space(bytes[i]) {
        i += 1;
    }
    let sign_start = i;
    let mut neg = false;
    if i < bytes.len() {
        if bytes[i] == b'-' {
            neg = true;
            i += 1;
        } else if bytes[i] == b'+' {
            i += 1;
        }
    }
    let rem = &bytes[i..];
    if rem.len() >= 3 && rem[..3].eq_ignore_ascii_case(b"inf") {
        let len = if rem.len() >= 8 && rem[..8].eq_ignore_ascii_case(b"infinity") {
            8
        } else {
            3
        };
        return (if neg { f64::NEG_INFINITY } else { f64::INFINITY }, i + len);
    }
    if rem.len() >= 3 && rem[..3].eq_ignore_ascii_case(b"nan") {
        let mut end = i + 3;
        if end < bytes.len() && bytes[end] == b'(' {
            let mut j = end + 1;
            while j < bytes.len()
                && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_')
            {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b')' {
                end = j + 1;
            }
        }
        return (if neg { -f64::NAN } else { f64::NAN }, end);
    }

    let mut has_digits = false;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        has_digits = true;
        i += 1;
    }
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            has_digits = true;
            i += 1;
        }
    }
    if !has_digits {
        return (0.0, 0);
    }
    if i < bytes.len() && matches!(bytes[i], b'e' | b'E') {
        let exp_save = i;
        i += 1;
        if i < bytes.len() && matches!(bytes[i], b'+' | b'-') {
            i += 1;
        }
        let exp_digits = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == exp_digits {
            i = exp_save;
        }
    }
    let slice = std::str::from_utf8(&bytes[sign_start..i]).unwrap_or("0");
    let val = slice.parse::<f64>().unwrap_or(0.0);
    (val, i)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ScanIntWidth {
    Char,  // hh (1B)
    Short, // h  (2B)
    Int,   // default (4B)
    Long,  // l / ll / z / j / t (8B on LP64 AArch64)
}

/// 精简版 AAPCS64 `sscanf(input, fmt, ...)`（按原始字节解析，严格遵循 `%hh`/`%h`/`%l`/`%ll`/`%z`/`%j`/`%t` 写入位宽）
fn run_guest_sscanf<B: CpuBackend + ?Sized>(uc: &mut B, input: &[u8], fmt: &str) -> i32 {
    run_guest_scanf_core(uc, input, fmt).0
}

fn run_guest_scanf_core<B: CpuBackend + ?Sized>(
    uc: &mut B,
    in_bytes: &[u8],
    fmt: &str,
) -> (i32, usize) {
    let mut in_pos = 0usize;
    let fmt_bytes = fmt.as_bytes();
    let mut fi = 0usize;
    let mut arg_idx = 2usize; // x2..x7, 然后栈参
    let mut matched = 0i32;

    let read_arg_ptr = |uc: &B, idx: usize| -> u64 {
        const REGS: [RegisterARM64; 8] = [
            RegisterARM64::X0,
            RegisterARM64::X1,
            RegisterARM64::X2,
            RegisterARM64::X3,
            RegisterARM64::X4,
            RegisterARM64::X5,
            RegisterARM64::X6,
            RegisterARM64::X7,
        ];
        if idx < 8 {
            uc.reg_read(REGS[idx]).unwrap_or(0)
        } else {
            let sp = uc.reg_read(RegisterARM64::SP).unwrap_or(0);
            let mut b = [0u8; 8];
            let _ = uc.mem_read(sp + ((idx - 8) as u64) * 8, &mut b);
            u64::from_le_bytes(b)
        }
    };

    let write_scanned_int = |uc: &mut B, dst: u64, val: u64, width: ScanIntWidth| {
        if dst == 0 {
            return;
        }
        match width {
            ScanIntWidth::Char => {
                let _ = uc.mem_write(dst, &[val as u8]);
            }
            ScanIntWidth::Short => {
                let _ = uc.mem_write(dst, &(val as u16).to_le_bytes());
            }
            ScanIntWidth::Int => {
                let _ = uc.mem_write(dst, &(val as u32).to_le_bytes());
            }
            ScanIntWidth::Long => {
                let _ = uc.mem_write(dst, &val.to_le_bytes());
            }
        }
    };

    while fi < fmt_bytes.len() {
        if is_c_space(fmt_bytes[fi]) {
            while fi < fmt_bytes.len() && is_c_space(fmt_bytes[fi]) {
                fi += 1;
            }
            while in_pos < in_bytes.len() && is_c_space(in_bytes[in_pos]) {
                in_pos += 1;
            }
            continue;
        }
        if fmt_bytes[fi] != b'%' {
            if in_pos < in_bytes.len() && in_bytes[in_pos] == fmt_bytes[fi] {
                in_pos += 1;
                fi += 1;
                continue;
            }
            break;
        }
        fi += 1;
        if fi < fmt_bytes.len() && fmt_bytes[fi] == b'%' {
            if in_pos < in_bytes.len() && in_bytes[in_pos] == b'%' {
                in_pos += 1;
                fi += 1;
                continue;
            }
            break;
        }
        let suppress = if fi < fmt_bytes.len() && fmt_bytes[fi] == b'*' {
            fi += 1;
            true
        } else {
            false
        };
        let mut width: Option<usize> = None;
        while fi < fmt_bytes.len() && fmt_bytes[fi].is_ascii_digit() {
            width = Some(
                width
                    .unwrap_or(0)
                    .saturating_mul(10)
                    .saturating_add((fmt_bytes[fi] - b'0') as usize),
            );
            fi += 1;
        }
        let mut int_width = ScanIntWidth::Int;
        if fi + 1 < fmt_bytes.len() && fmt_bytes[fi] == b'h' && fmt_bytes[fi + 1] == b'h' {
            int_width = ScanIntWidth::Char;
            fi += 2;
        } else if fi < fmt_bytes.len() && fmt_bytes[fi] == b'h' {
            int_width = ScanIntWidth::Short;
            fi += 1;
        } else if fi + 1 < fmt_bytes.len() && fmt_bytes[fi] == b'l' && fmt_bytes[fi + 1] == b'l' {
            int_width = ScanIntWidth::Long;
            fi += 2;
        } else if fi < fmt_bytes.len()
            && matches!(fmt_bytes[fi], b'l' | b'z' | b'j' | b't' | b'L')
        {
            int_width = ScanIntWidth::Long;
            fi += 1;
        }
        if fi >= fmt_bytes.len() {
            break;
        }
        let spec = fmt_bytes[fi];
        fi += 1;

        match spec {
            b'd' | b'i' | b'u' | b'o' | b'x' | b'X' | b'p' => {
                while in_pos < in_bytes.len() && is_c_space(in_bytes[in_pos]) {
                    in_pos += 1;
                }
                let max_end = width
                    .map(|w| in_pos.saturating_add(w).min(in_bytes.len()))
                    .unwrap_or(in_bytes.len());
                let mut neg = false;
                if in_pos < max_end && matches!(in_bytes[in_pos], b'-' | b'+') {
                    neg = in_bytes[in_pos] == b'-';
                    in_pos += 1;
                }
                let mut radix = match spec {
                    b'x' | b'X' | b'p' => 16u32,
                    b'o' => 8u32,
                    _ => 10u32,
                };
                if matches!(spec, b'i' | b'x' | b'X' | b'p')
                    && in_pos + 2 < max_end
                    && in_bytes[in_pos] == b'0'
                    && matches!(in_bytes[in_pos + 1], b'x' | b'X')
                    && c_digit_val(in_bytes[in_pos + 2]).is_some_and(|d| d < 16)
                {
                    radix = 16;
                    in_pos += 2;
                } else if spec == b'i' && in_pos < max_end && in_bytes[in_pos] == b'0' {
                    radix = 8;
                }
                let dstart = in_pos;
                let mut acc: u64 = 0;
                while in_pos < max_end {
                    let Some(d) = c_digit_val(in_bytes[in_pos]).filter(|&d| d < radix) else {
                        break;
                    };
                    acc = acc.wrapping_mul(u64::from(radix)).wrapping_add(u64::from(d));
                    in_pos += 1;
                }
                if in_pos == dstart {
                    break;
                }
                let val = if neg { acc.wrapping_neg() } else { acc };
                if !suppress {
                    let dst = read_arg_ptr(uc, arg_idx);
                    arg_idx += 1;
                    let w = if spec == b'p' {
                        ScanIntWidth::Long
                    } else {
                        int_width
                    };
                    write_scanned_int(uc, dst, val, w);
                    matched += 1;
                }
            }
            b's' => {
                while in_pos < in_bytes.len() && is_c_space(in_bytes[in_pos]) {
                    in_pos += 1;
                }
                let max_end = width
                    .map(|w| in_pos.saturating_add(w).min(in_bytes.len()))
                    .unwrap_or(in_bytes.len());
                let start = in_pos;
                while in_pos < max_end && !is_c_space(in_bytes[in_pos]) {
                    in_pos += 1;
                }
                if in_pos == start {
                    break;
                }
                if !suppress {
                    let dst = read_arg_ptr(uc, arg_idx);
                    arg_idx += 1;
                    if dst != 0 {
                        let mut out = in_bytes[start..in_pos].to_vec();
                        out.push(0);
                        let _ = uc.mem_write(dst, &out);
                    }
                    matched += 1;
                }
            }
            b'c' => {
                let count = width.unwrap_or(1);
                if in_pos + count > in_bytes.len() {
                    break;
                }
                if !suppress {
                    let dst = read_arg_ptr(uc, arg_idx);
                    arg_idx += 1;
                    if dst != 0 {
                        let _ = uc.mem_write(dst, &in_bytes[in_pos..in_pos + count]);
                    }
                    matched += 1;
                }
                in_pos += count;
            }
            b'[' => {
                // 解析 scanset `%[...]` 或 `%[^...]`（常用于解析 `/proc/self/maps`、`/proc/cpuinfo` 等）
                let negate = if fi < fmt_bytes.len() && fmt_bytes[fi] == b'^' {
                    fi += 1;
                    true
                } else {
                    false
                };
                let mut set = [false; 256];
                let mut first = true;
                while fi < fmt_bytes.len() {
                    let b = fmt_bytes[fi];
                    fi += 1;
                    if b == b']' && !first {
                        break;
                    }
                    first = false;
                    if fi + 1 < fmt_bytes.len()
                        && fmt_bytes[fi] == b'-'
                        && fmt_bytes[fi + 1] != b']'
                    {
                        let end_b = fmt_bytes[fi + 1];
                        fi += 2;
                        for c in b..=end_b {
                            set[c as usize] = true;
                        }
                    } else {
                        set[b as usize] = true;
                    }
                }
                let max_end = width
                    .map(|w| in_pos.saturating_add(w).min(in_bytes.len()))
                    .unwrap_or(in_bytes.len());
                let start = in_pos;
                while in_pos < max_end {
                    let in_set = set[in_bytes[in_pos] as usize];
                    if (negate && in_set) || (!negate && !in_set) {
                        break;
                    }
                    in_pos += 1;
                }
                if in_pos == start {
                    break;
                }
                if !suppress {
                    let dst = read_arg_ptr(uc, arg_idx);
                    arg_idx += 1;
                    if dst != 0 {
                        let mut out = in_bytes[start..in_pos].to_vec();
                        out.push(0);
                        let _ = uc.mem_write(dst, &out);
                    }
                    matched += 1;
                }
            }
            b'f' | b'F' | b'g' | b'G' | b'e' | b'E' => {
                while in_pos < in_bytes.len() && is_c_space(in_bytes[in_pos]) {
                    in_pos += 1;
                }
                let max_end = width
                    .map(|w| in_pos.saturating_add(w).min(in_bytes.len()))
                    .unwrap_or(in_bytes.len());
                let (val, consumed) = parse_c_float_prefix(&in_bytes[in_pos..max_end]);
                if consumed == 0 {
                    break;
                }
                in_pos += consumed;
                if !suppress {
                    let dst = read_arg_ptr(uc, arg_idx);
                    arg_idx += 1;
                    if dst != 0 {
                        if int_width == ScanIntWidth::Long {
                            let _ = uc.mem_write(dst, &val.to_le_bytes());
                        } else {
                            let _ = uc.mem_write(dst, &(val as f32).to_le_bytes());
                        }
                    }
                    matched += 1;
                }
            }
            b'n' => {
                if !suppress {
                    let dst = read_arg_ptr(uc, arg_idx);
                    arg_idx += 1;
                    write_scanned_int(uc, dst, in_pos as u64, int_width);
                }
            }
            _ => break,
        }
    }
    (matched, in_pos)
}

/// 按 AAPCS64 规则解析 `snprintf`/`sprintf` 变参格式化字符串
/// 完整支持 `-`/`+`/` `/ `#`/`0` 标志、静态与 `*` 宽度、静态与 `.*` 精度、`hh`/`h`/`l`/`ll`/`z`/`j`/`t` 长度与 `%s`/`%d`/`%i`/`%u`/`%o`/`%x`/`%X`/`%p`/`%c`/`%f`/`%e`/`%g`/`%n`/`%%`
fn format_guest_printf<B: CpuBackend + ?Sized>(
    uc: &mut B,
    fmt: &str,
    first_gpr_idx: usize,
) -> String {
    const GPRS: [RegisterARM64; 8] = [
        RegisterARM64::X0,
        RegisterARM64::X1,
        RegisterARM64::X2,
        RegisterARM64::X3,
        RegisterARM64::X4,
        RegisterARM64::X5,
        RegisterARM64::X6,
        RegisterARM64::X7,
    ];
    const FPRS: [RegisterARM64; 8] = [
        RegisterARM64::D0,
        RegisterARM64::D1,
        RegisterARM64::D2,
        RegisterARM64::D3,
        RegisterARM64::D4,
        RegisterARM64::D5,
        RegisterARM64::D6,
        RegisterARM64::D7,
    ];
    let sp = uc.reg_read(RegisterARM64::SP).unwrap_or(0);
    let mut gpr = first_gpr_idx;
    let mut fpr = 0usize;
    let mut stack_off = 0u64;

    let read_stack_u64 = |uc: &B, off: &mut u64| -> u64 {
        let mut buf = [0u8; 8];
        let v = if uc.mem_read(sp.wrapping_add(*off), &mut buf).is_ok() {
            u64::from_le_bytes(buf)
        } else {
            0
        };
        *off = off.wrapping_add(8);
        v
    };

    format_guest_printf_with_reader(uc, fmt, |uc, is_fp| {
        if is_fp {
            if fpr < FPRS.len() {
                let v = uc.reg_read(FPRS[fpr]).unwrap_or(0);
                fpr += 1;
                v
            } else {
                read_stack_u64(uc, &mut stack_off)
            }
        } else if gpr < GPRS.len() {
            let v = uc.reg_read(GPRS[gpr]).unwrap_or(0);
            gpr += 1;
            v
        } else {
            read_stack_u64(uc, &mut stack_off)
        }
    })
}

/// 按 AAPCS64 `va_list` 结构解析 `vsnprintf`/`__vsnprintf_chk`/`vasprintf`
/// AAPCS64 `va_list` (32B): `{ __stack: u64, __gr_top: u64, __vr_top: u64, __gr_offs: i32, __vr_offs: i32 }`
fn format_guest_vprintf<B: CpuBackend + ?Sized>(
    uc: &mut B,
    fmt: &str,
    va_list_ptr: u64,
) -> String {
    if va_list_ptr == 0 {
        return fmt.to_string();
    }
    let mut raw = [0u8; 32];
    if uc.mem_read(va_list_ptr, &mut raw).is_err() {
        return fmt.to_string();
    }
    let mut stack_ptr = u64::from_le_bytes(raw[0..8].try_into().unwrap());
    let gr_top = u64::from_le_bytes(raw[8..16].try_into().unwrap());
    let vr_top = u64::from_le_bytes(raw[16..24].try_into().unwrap());
    let mut gr_offs = i32::from_le_bytes(raw[24..28].try_into().unwrap());
    let mut vr_offs = i32::from_le_bytes(raw[28..32].try_into().unwrap());

    format_guest_printf_with_reader(uc, fmt, |uc, is_fp| {
        let addr = if is_fp {
            if vr_offs < 0 {
                let a = (vr_top as i64).wrapping_add(vr_offs as i64) as u64;
                vr_offs = vr_offs.saturating_add(16);
                a
            } else {
                let a = stack_ptr;
                stack_ptr = stack_ptr.wrapping_add(8);
                a
            }
        } else if gr_offs < 0 {
            let a = (gr_top as i64).wrapping_add(gr_offs as i64) as u64;
            gr_offs = gr_offs.saturating_add(8);
            a
        } else {
            let a = stack_ptr;
            stack_ptr = stack_ptr.wrapping_add(8);
            a
        };
        let mut buf = [0u8; 8];
        if uc.mem_read(addr, &mut buf).is_ok() {
            u64::from_le_bytes(buf)
        } else {
            0
        }
    })
}

fn format_guest_printf_with_reader<B: CpuBackend + ?Sized, F>(
    uc: &mut B,
    fmt: &str,
    mut next_arg: F,
) -> String
where
    F: FnMut(&B, bool) -> u64,
{
    let bytes = fmt.as_bytes();
    let mut out = String::with_capacity(fmt.len() + 32);
    let mut i = 0;

    while i < bytes.len() {
        if bytes[i] != b'%' {
            out.push(bytes[i] as char);
            i += 1;
            continue;
        }
        i += 1;
        if i >= bytes.len() {
            break;
        }
        if bytes[i] == b'%' {
            out.push('%');
            i += 1;
            continue;
        }

        // 1. Flags: '-', '+', ' ', '#', '0'
        let mut left_align = false;
        let mut plus_sign = false;
        let mut space_sign = false;
        let mut alt_form = false;
        let mut zero_pad = false;
        while i < bytes.len() {
            match bytes[i] {
                b'-' => left_align = true,
                b'+' => plus_sign = true,
                b' ' => space_sign = true,
                b'#' => alt_form = true,
                b'0' => zero_pad = true,
                _ => break,
            }
            i += 1;
        }

        // 2. Field width (digits or '*')
        let mut width: usize = 0;
        if i < bytes.len() && bytes[i] == b'*' {
            i += 1;
            let w = next_arg(uc, false) as i32;
            if w < 0 {
                left_align = true;
                width = w.unsigned_abs() as usize;
            } else {
                width = w as usize;
            }
        } else {
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                width = width
                    .saturating_mul(10)
                    .saturating_add((bytes[i] - b'0') as usize);
                i += 1;
            }
        }

        // 3. Precision ('.digits' or '.*')
        let mut prec: Option<usize> = None;
        if i < bytes.len() && bytes[i] == b'.' {
            i += 1;
            if i < bytes.len() && bytes[i] == b'*' {
                i += 1;
                let p = next_arg(uc, false) as i32;
                if p >= 0 {
                    prec = Some(p as usize);
                }
            } else {
                let mut p = 0usize;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    p = p
                        .saturating_mul(10)
                        .saturating_add((bytes[i] - b'0') as usize);
                    i += 1;
                }
                prec = Some(p);
            }
        }

        // 4. Length modifier: hh, h, l, ll, z, j, t, L
        let mut int_width = ScanIntWidth::Int;
        if i + 1 < bytes.len() && bytes[i] == b'h' && bytes[i + 1] == b'h' {
            int_width = ScanIntWidth::Char;
            i += 2;
        } else if i < bytes.len() && bytes[i] == b'h' {
            int_width = ScanIntWidth::Short;
            i += 1;
        } else if i + 1 < bytes.len() && bytes[i] == b'l' && bytes[i + 1] == b'l' {
            int_width = ScanIntWidth::Long;
            i += 2;
        } else if i < bytes.len() && matches!(bytes[i], b'l' | b'z' | b'j' | b't' | b'L') {
            int_width = ScanIntWidth::Long;
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }

        let spec = bytes[i] as char;
        i += 1;

        if spec == 'n' {
            let dst = next_arg(uc, false);
            if dst != 0 {
                let n = out.len() as u64;
                match int_width {
                    ScanIntWidth::Char => {
                        let _ = uc.mem_write(dst, &[n as u8]);
                    }
                    ScanIntWidth::Short => {
                        let _ = uc.mem_write(dst, &(n as u16).to_le_bytes());
                    }
                    ScanIntWidth::Int => {
                        let _ = uc.mem_write(dst, &(n as u32).to_le_bytes());
                    }
                    ScanIntWidth::Long => {
                        let _ = uc.mem_write(dst, &n.to_le_bytes());
                    }
                }
            }
            continue;
        }

        let mut prefix = String::new();
        let mut body = String::new();
        let mut is_numeric = false;

        match spec {
            's' => {
                let val = next_arg(uc, false);
                let mut s = if val == 0 {
                    "(null)".to_string()
                } else {
                    let max_read = prec.unwrap_or(4096).min(65536);
                    String::from_utf8_lossy(&read_guest_cstr_bytes(uc, val, max_read)).into_owned()
                };
                if let Some(p) = prec {
                    if s.len() > p {
                        let mut cut = p;
                        while cut > 0 && !s.is_char_boundary(cut) {
                            cut -= 1;
                        }
                        s.truncate(cut);
                    }
                }
                body = s;
            }
            'd' | 'i' => {
                is_numeric = true;
                let val = next_arg(uc, false);
                let sval: i64 = match int_width {
                    ScanIntWidth::Char => i64::from(val as i8),
                    ScanIntWidth::Short => i64::from(val as i16),
                    ScanIntWidth::Int => i64::from(val as i32),
                    ScanIntWidth::Long => val as i64,
                };
                let mag: u64 = if sval < 0 {
                    prefix.push('-');
                    sval.unsigned_abs()
                } else {
                    if plus_sign {
                        prefix.push('+');
                    } else if space_sign {
                        prefix.push(' ');
                    }
                    sval as u64
                };
                body = if mag == 0 && prec == Some(0) {
                    String::new()
                } else {
                    format!("{mag}")
                };
            }
            'u' | 'o' | 'x' | 'X' => {
                is_numeric = true;
                let val = next_arg(uc, false);
                let uval: u64 = match int_width {
                    ScanIntWidth::Char => u64::from(val as u8),
                    ScanIntWidth::Short => u64::from(val as u16),
                    ScanIntWidth::Int => u64::from(val as u32),
                    ScanIntWidth::Long => val,
                };
                body = if uval == 0 && prec == Some(0) {
                    String::new()
                } else {
                    match spec {
                        'u' => format!("{uval}"),
                        'o' => format!("{uval:o}"),
                        'x' => format!("{uval:x}"),
                        _ => format!("{uval:X}"),
                    }
                };
                if alt_form && uval != 0 {
                    match spec {
                        'x' => prefix.push_str("0x"),
                        'X' => prefix.push_str("0X"),
                        'o' if !body.starts_with('0') => prefix.push('0'),
                        _ => {}
                    }
                } else if alt_form && spec == 'o' && body.is_empty() {
                    body.push('0');
                }
            }
            'p' => {
                let val = next_arg(uc, false);
                if val == 0 {
                    body = "0x0".to_string();
                } else {
                    prefix.push_str("0x");
                    body = format!("{val:x}");
                }
            }
            'c' => {
                let val = next_arg(uc, false);
                body.push((val as u8) as char);
            }
            'f' | 'F' | 'e' | 'E' | 'g' | 'G' => {
                is_numeric = true;
                let mut v = f64::from_bits(next_arg(uc, true));
                if v.is_sign_negative() && !v.is_nan() {
                    prefix.push('-');
                    v = -v;
                } else if plus_sign {
                    prefix.push('+');
                } else if space_sign {
                    prefix.push(' ');
                }
                let p = prec.unwrap_or(6);
                body = if v.is_nan() {
                    if spec.is_ascii_uppercase() { "NAN" } else { "nan" }.to_string()
                } else if v.is_infinite() {
                    if spec.is_ascii_uppercase() { "INF" } else { "inf" }.to_string()
                } else {
                    match spec {
                        'f' | 'F' => format!("{v:.p$}"),
                        'e' => format!("{v:.p$e}"),
                        'E' => format!("{v:.p$E}"),
                        _ => format!("{v:.p$}"),
                    }
                };
            }
            _ => {
                body = format!("%{spec}");
            }
        }

        // Integer precision zero-padding (before field width padding)
        if is_numeric && matches!(spec, 'd' | 'i' | 'u' | 'o' | 'x' | 'X') {
            if let Some(p) = prec {
                if p > body.len() {
                    let mut padded = String::with_capacity(p);
                    for _ in 0..(p - body.len()) {
                        padded.push('0');
                    }
                    padded.push_str(&body);
                    body = padded;
                }
            }
        }

        let total_len = prefix.len() + body.len();
        let effective_zero = zero_pad
            && !left_align
            && is_numeric
            && !(matches!(spec, 'd' | 'i' | 'u' | 'o' | 'x' | 'X') && prec.is_some());

        if width > total_len {
            let pad = width - total_len;
            if left_align {
                out.push_str(&prefix);
                out.push_str(&body);
                for _ in 0..pad {
                    out.push(' ');
                }
            } else if effective_zero {
                out.push_str(&prefix);
                for _ in 0..pad {
                    out.push('0');
                }
                out.push_str(&body);
            } else {
                for _ in 0..pad {
                    out.push(' ');
                }
                out.push_str(&prefix);
                out.push_str(&body);
            }
        } else {
            out.push_str(&prefix);
            out.push_str(&body);
        }
    }

    out
}

/// The text of a `printf`-like call: arguments from general register `first_gpr` on, or from
/// `va_list`.
pub(crate) fn format_guest_message<B: CpuBackend + ?Sized>(
    uc: &mut B,
    fmt: &str,
    va_list: Option<u64>,
    first_gpr: usize,
) -> String {
    match va_list {
        Some(list) => format_guest_vprintf(uc, fmt, list),
        None => format_guest_printf(uc, fmt, first_gpr),
    }
}

/// The canonical `libfoo.so` name of an extracted or versioned shared-object file name:
/// `libfoo.so_30166` and `libfoo.so.1` both give `libfoo.so`; anything else is unchanged.
pub fn canonical_so_name(base: &str) -> &str {
    if let Some(i) = base.rfind(".so") {
        let rest = &base[i + 3..];
        let suffix_ok = rest.is_empty()
            || ((rest.starts_with('_') || rest.starts_with('.'))
                && rest.len() > 1
                && rest[1..].bytes().all(|b| b.is_ascii_digit() || b == b'.'));
        if suffix_ok {
            return &base[..i + 3];
        }
    }
    base
}

/// 按槽位地址分发 HLE 跳板（供 Unicorn Code Hook 与非 Unicorn `SVC #0x1001` 外部陷阱循环共用）
pub fn dispatch_trampoline_slot<B, D, F>(uc: &mut B, slot_addr: u64, get_state: &mut F) -> bool
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (&mut TrampolineTable, &mut MemoryManager, &mut VirtualFs),
{
    let action = {
        let (table, _, _) = get_state(uc.get_data_mut());
        if table.is_slot_suppressed(slot_addr) {
            return false;
        }
        if table.has_deferred_attach(slot_addr) {
            table.begin_deferred_attach(slot_addr);
            return false;
        }
        table.lookup(slot_addr)
    };
    let Some(builtin) = action else {
        return false;
    };
    let pc_before = uc.reg_read(RegisterARM64::PC).unwrap_or(0);
    execute_hle_builtin(uc, builtin, get_state);
    let pc_after = uc.reg_read(RegisterARM64::PC).unwrap_or(0);
    if pc_after == pc_before && get_state(uc.get_data_mut()).2.coop.maybe_request_reslice(true) {
        let _ = uc.stop();
    }
    true
}

/// 在用户 `hook.attach` / `hook.import` 的 `onEnter` 全部执行完毕后补分发该跳板槽位的内置 HLE
pub fn dispatch_trampoline_slot_after_attach<B, D, F>(
    uc: &mut B,
    slot_addr: u64,
    get_state: &mut F,
) -> bool
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (&mut TrampolineTable, &mut MemoryManager, &mut VirtualFs),
{
    let action = {
        let (table, _, _) = get_state(uc.get_data_mut());
        if table.is_slot_suppressed(slot_addr) {
            return false;
        }
        table.lookup(slot_addr)
    };
    let Some(builtin) = action else {
        return false;
    };
    let pc_before = uc.reg_read(RegisterARM64::PC).unwrap_or(0);
    execute_hle_builtin(uc, builtin, get_state);
    let pc_after = uc.reg_read(RegisterARM64::PC).unwrap_or(0);
    if pc_after == pc_before && get_state(uc.get_data_mut()).2.coop.maybe_request_reslice(true) {
        let _ = uc.stop();
    }
    true
}

/// 挂载 HLE 跳板区 Code Hook
///
/// 当 Guest 执行 `BLR` / `BR` 跳转到 `TRAMPOLINE_BASE..TRAMPOLINE_BASE + TRAMPOLINE_SIZE` 时，
/// 在执行该槽位的 `RET` 指令前拦截并运行对应的原生 Rust 实现，将结果写入 `X0`。
pub fn attach_trampoline_hook<'a, D, F>(
    uc: &mut Unicorn<'a, D>,
    mut get_state: F,
) -> EmuResult<UcHookId>
where
    F: FnMut(&mut D) -> (&mut TrampolineTable, &mut MemoryManager, &mut VirtualFs) + 'a,
{
    let hook_id = uc.add_code_hook(
        TRAMPOLINE_BASE,
        TRAMPOLINE_BASE + TRAMPOLINE_SIZE,
        move |uc, addr, _size| {
            dispatch_trampoline_slot(uc, addr, &mut get_state);
        },
    )?;

    Ok(hook_id)
}

/// Whether an app's library can open `m` by name: every library of the app, of the system the
/// public ones.
fn app_may_open(m: &DlModuleEntry) -> bool {
    !sys_stubs::is_sys_stub_addr(m.base_addr)
        || sys_stubs::is_public_library(m.name.rsplit('/').next().unwrap_or(&m.name))
}

/// A string the linker hands out; on the heap when the linker has no memory of its own.
fn linker_cstr<B, D, F>(uc: &mut B, get_state: &mut F, s: &str) -> u64
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (&mut TrampolineTable, &mut MemoryManager, &mut VirtualFs),
{
    let mut table = std::mem::take(get_state(uc.get_data_mut()).0);
    let mut at = table.linker_name(uc, s);
    *get_state(uc.get_data_mut()).0 = table;
    if at == 0 {
        at = get_state(uc.get_data_mut()).1.alloc_heap(s.len() as u64 + 1).unwrap_or(0);
        let _ = uc.mem_write(at, &[s.as_bytes(), &[0]].concat());
    }
    at
}

/// Gives memory to the mappings without memory that the pointers among the arguments of a call lead
/// into, before the emulator reads or writes there: up to the largest length among the arguments.
/// `regs` is `x0`..`x5`; `known` says what they hold and is asked only when one could matter.
pub(crate) fn commit_arguments<B, D>(
    uc: &mut B,
    get_state: &mut impl FnMut(&mut D) -> (&mut MemoryManager, &mut VirtualFs),
    regs: &[u64; 6],
    known: impl FnOnce() -> ArgRegisters,
) where
    B: BackendWithData<D> + ?Sized,
{
    const MAX_LENGTH: u64 = 1 << 26;
    if !regs.iter().any(|&v| layout::may_be_sparse(v)) {
        return;
    }
    let known = known();
    let len = known.arguments(regs).filter(|&v| v < MAX_LENGTH).max().unwrap_or(0).max(8);
    for p in known.pointers(regs).filter(|&p| layout::may_be_sparse(p)) {
        commit(uc, get_state, p, len);
    }
}

/// [`MemoryManager::commit`] with the report of unknown content. `true` if there is memory now.
pub(crate) fn commit<B, D>(
    uc: &mut B,
    get_state: &mut impl FnMut(&mut D) -> (&mut MemoryManager, &mut VirtualFs),
    addr: u64,
    len: u64,
) -> bool
where
    B: BackendWithData<D> + ?Sized,
{
    if !get_state(uc.get_data_mut()).0.lacks_memory(addr, len) {
        return false;
    }
    let mut mem = std::mem::replace(get_state(uc.get_data_mut()).0, MemoryManager::new(0, 0));
    let done = mem.commit(uc, addr, len);
    let (slot, vfs) = get_state(uc.get_data_mut());
    *slot = mem;
    let mut contents = Vec::new();
    for part in done.iter().filter(|p| p.unmodelled) {
        // The file may be there after all (`base.apk`).
        let whole = part.label.starts_with('/').then(|| vfs.read_overlay_or_rw(&part.label)).flatten();
        match whole {
            Some(file) => {
                let from = (part.file_offset as usize).min(file.len());
                let to = (from + (part.end - part.start) as usize).min(file.len());
                contents.push((part.start, file[from..to].to_vec()));
            }
            None => vfs.diag().record_unmodelled_memory(&part.label),
        }
    }
    for (at, bytes) in contents {
        let _ = uc.mem_write(at, &bytes);
    }
    !done.is_empty()
}

/// 将标准 Linux 负错误码转换为 C 库约定（设置 `*__errno() = -res` 并返回 `-1`）
#[inline]
fn c_errno_ret<B: CpuBackend + ?Sized>(uc: &mut B, errno_addr: u64, res: i64) -> u64 {
    if (-4095..0).contains(&res) {
        let err = (-res) as i32;
        if errno_addr != 0 {
            let _ = uc.mem_write(errno_addr, &err.to_le_bytes());
        }
        u64::MAX
    } else {
        res as u64
    }
}

/// `AT_FDCWD`.
const AT_FDCWD: u64 = -100i64 as u64;

/// How a libc function tells its caller that its system call failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Failure {
    /// `-1` and `errno`.
    MinusOne,
    /// The error number as the result; `errno` stays.
    ErrorNumber,
    /// This value and `errno`.
    Value(u64),
    /// `NULL` and `errno`. The function makes something else from the result of the call.
    Null,
    /// The error number, and there is no new thread.
    NoThread,
    /// It cannot fail.
    Never,
}

impl Failure {
    /// Whether `x0` after the system call is not yet what the function returns.
    fn works_on(self) -> bool {
        matches!(self, Self::Null | Self::NoThread | Self::Never)
    }
}

/// The system call bionic makes, or makes first, in a function that is answered here without
/// [`libc_syscall`]. Not in it: streams, which bionic buffers, and what the vDSO answers.
fn direct_syscall<B: CpuBackend + ?Sized>(
    uc: &B,
    builtin: &HleBuiltin,
    [x0, x1, x2, x3, x4, x5]: [u64; 6],
) -> Option<(u64, [u64; 6], Failure)> {
    use Failure::{ErrorNumber, MinusOne, Never, NoThread, Null, Value};
    const O_LARGEFILE: u64 = 0o400000;
    const O_CLOEXEC: u64 = 0o2000000;
    const O_DIRECTORY: u64 = 0o40000;
    const O_PATH: u64 = 0o10000000;
    // CLONE_VM, FS, FILES, SIGHAND, THREAD, SYSVSEM, SETTLS, PARENT_SETTID and CHILD_CLEARTID.
    const THREAD_FLAGS: u64 = 0x3d_0f00;
    let by_vdso = |clock: u64| matches!(clock as i32, 0 | 1 | 4..=7 | 11);
    let open = |path: u64, flags: u64, mode: u64| {
        (path != 0).then_some((sys::SYS_OPENAT, [AT_FDCWD, path, flags | O_LARGEFILE, mode, 0, 0], Null))
    };
    let call = match builtin {
        HleBuiltin::Syscall => {
            let x6 = uc.reg_read(RegisterARM64::X6).unwrap_or(0);
            (x0, [x1, x2, x3, x4, x5, x6], MinusOne)
        }
        HleBuiltin::Faccessat => (sys::SYS_FACCESSAT, [x0, x1, x2, x3, 0, 0], MinusOne),
        // F_GETFD tells whether the descriptor is open.
        HleBuiltin::Dup2 if x0 as i32 == x1 as i32 => (sys::SYS_FCNTL, [x0, 1, 0, 0, 0, 0], MinusOne),
        HleBuiltin::Dup2 => (sys::SYS_DUP3, [x0, x1, 0, 0, 0, 0], MinusOne),
        HleBuiltin::Chown => (sys::SYS_FCHOWNAT, [AT_FDCWD, x0, x1, x2, 0, 0], MinusOne),
        HleBuiltin::Fchown => (sys::SYS_FCHOWN, [x0, x1, x2, 0, 0, 0], MinusOne),
        HleBuiltin::Alarm => (sys::SYS_SETITIMER, [0; 6], Value(0)),
        HleBuiltin::Getcwd => (sys::SYS_GETCWD, [x0, x1, 0, 0, 0, 0], Null),
        HleBuiltin::Realpath => return open(x0, O_PATH | O_CLOEXEC, 0),
        HleBuiltin::Opendir => return open(x0, O_DIRECTORY | O_CLOEXEC, 0),
        HleBuiltin::Fopen | HleBuiltin::Freopen => {
            let (flags, _) = stdio_mode_to_flags(&read_guest_cstr(uc, x1, 32));
            return open(x0, flags.into(), 0o666);
        }
        HleBuiltin::Popen => (sys::SYS_PIPE2, [0, O_CLOEXEC, 0, 0, 0, 0], Null),
        HleBuiltin::Getrandom => (sys::SYS_GETRANDOM, [x0, x1, x2, 0, 0, 0], MinusOne),
        HleBuiltin::Getpriority => (sys::SYS_GETPRIORITY, [x0, x1, 0, 0, 0, 0], MinusOne),
        HleBuiltin::SchedGetaffinity => (sys::SYS_SCHED_GETAFFINITY, [x0, x1, x2, 0, 0, 0], MinusOne),
        HleBuiltin::SchedGetcpu => (sys::SYS_GETCPU, [0; 6], MinusOne),
        HleBuiltin::ClockGettime if !by_vdso(x0) => (sys::SYS_CLOCK_GETTIME, [x0, x1, 0, 0, 0, 0], MinusOne),
        HleBuiltin::ClockGetres if !by_vdso(x0) => (sys::SYS_CLOCK_GETRES, [x0, x1, 0, 0, 0, 0], MinusOne),
        // CLOCK_PROCESS_CPUTIME_ID
        HleBuiltin::Clock => (sys::SYS_CLOCK_GETTIME, [2, 0, 0, 0, 0, 0], MinusOne),
        HleBuiltin::Nanosleep => (sys::SYS_NANOSLEEP, [x0, x1, 0, 0, 0, 0], MinusOne),
        HleBuiltin::Usleep => (sys::SYS_NANOSLEEP, [0; 6], MinusOne),
        // The seconds left.
        HleBuiltin::Sleep => (sys::SYS_NANOSLEEP, [0; 6], Value((x0 as u32).into())),
        HleBuiltin::ClockNanosleep => (sys::SYS_CLOCK_NANOSLEEP, [x0, x1, x2, x3, 0, 0], ErrorNumber),
        HleBuiltin::Sigaction => (sys::SYS_RT_SIGACTION, [x0, x1, x2, 8, 0, 0], MinusOne),
        HleBuiltin::Signal => (sys::SYS_RT_SIGACTION, [x0, x1, 0, 8, 0, 0], MinusOne),
        HleBuiltin::CloneParent => (sys::SYS_CLONE, [x2, x1, 0, 0, 0, 0], MinusOne),
        HleBuiltin::PthreadCreate => (sys::SYS_CLONE, [THREAD_FLAGS, 0, 0, 0, 0, 0], NoThread),
        HleBuiltin::ExecFail => (sys::SYS_EXECVE, [x0, x1, x2, 0, 0, 0], MinusOne),
        HleBuiltin::Exit => (sys::SYS_EXIT_GROUP, [x0, 0, 0, 0, 0, 0], Never),
        HleBuiltin::Socket => (sys::SYS_SOCKET, [x0, x1, x2, 0, 0, 0], MinusOne),
        HleBuiltin::Bind => (sys::SYS_BIND, [x0, x1, x2, 0, 0, 0], MinusOne),
        HleBuiltin::Listen => (sys::SYS_LISTEN, [x0, x1, 0, 0, 0, 0], MinusOne),
        HleBuiltin::Accept => (sys::SYS_ACCEPT4, [x0, x1, x2, x3, 0, 0], MinusOne),
        HleBuiltin::Connect => (sys::SYS_CONNECT, [x0, x1, x2, 0, 0, 0], MinusOne),
        HleBuiltin::Send => (sys::SYS_SENDTO, [x0, x1, x2, x3, 0, 0], MinusOne),
        HleBuiltin::Sendto => (sys::SYS_SENDTO, [x0, x1, x2, x3, x4, x5], MinusOne),
        HleBuiltin::Recv => (sys::SYS_RECVFROM, [x0, x1, x2, x3, 0, 0], MinusOne),
        HleBuiltin::Recvfrom => (sys::SYS_RECVFROM, [x0, x1, x2, x3, x4, x5], MinusOne),
        HleBuiltin::Shutdown => (sys::SYS_SHUTDOWN, [x0, x1, 0, 0, 0, 0], MinusOne),
        HleBuiltin::Setsockopt => (sys::SYS_SETSOCKOPT, [x0, x1, x2, x3, x4, 0], MinusOne),
        HleBuiltin::Getsockopt => (sys::SYS_GETSOCKOPT, [x0, x1, x2, x3, x4, 0], MinusOne),
        HleBuiltin::Getsockname => (sys::SYS_GETSOCKNAME, [x0, x1, x2, 0, 0, 0], MinusOne),
        HleBuiltin::Getpeername => (sys::SYS_GETPEERNAME, [x0, x1, x2, 0, 0, 0], MinusOne),
        HleBuiltin::Poll => (sys::SYS_PPOLL, [x0, x1, 0, 0, 0, 0], MinusOne),
        HleBuiltin::EpollCreate1 => (sys::SYS_EPOLL_CREATE1, [x0, 0, 0, 0, 0, 0], MinusOne),
        HleBuiltin::EpollCtl => (sys::SYS_EPOLL_CTL, [x0, x1, x2, x3, 0, 0], MinusOne),
        HleBuiltin::EpollWait => (sys::SYS_EPOLL_PWAIT, [x0, x1, x2, x3, 0, 8], MinusOne),
        HleBuiltin::Eventfd => (sys::SYS_EVENTFD2, [x0, x1, 0, 0, 0, 0], MinusOne),
        HleBuiltin::Pipe => (sys::SYS_PIPE2, [x0, x1, 0, 0, 0, 0], MinusOne),
        // The netlink socket: AF_NETLINK, SOCK_RAW | SOCK_CLOEXEC.
        HleBuiltin::Getifaddrs => (sys::SYS_SOCKET, [16, 3 | O_CLOEXEC, 0, 0, 0, 0], MinusOne),
        _ => return None,
    };
    Some(call)
}

/// Asks the seccomp filters about system call `nr` of a libc function: `None`, it may run;
/// otherwise what the function returns. An errno action fails as `failure` says. `SIGSYS` leaves
/// `x0` as it is in the kernel, the first argument, and a filter that kills stops the CPU.
fn refused_by_seccomp<B, D, F>(
    uc: &mut B,
    get_state: &mut F,
    nr: u64,
    args: [u64; 6],
    failure: Failure,
) -> Option<u64>
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (&mut TrampolineTable, &mut MemoryManager, &mut VirtualFs),
{
    let slot = uc.reg_read(RegisterARM64::PC).unwrap_or(0);
    let (table, mem, vfs) = get_state(uc.get_data_mut());
    let errno_addr = table.errno_addr;
    // bionic's stubs have their `svc` in front of the slot; the kernel sees the address behind it.
    let ip = match vfs.process.seccomp.app.is_empty() {
        true => slot,
        false => mem.stub_svc_of(slot.wrapping_sub(TRAMPOLINE_BASE) / 4).map_or(slot, |svc| svc + 4),
    };
    match sys::ask_seccomp(vfs, nr, ip, args)? {
        // The function would go on with what the handler answers. It is emulated as a whole.
        sys::Refusal::Trap if failure.works_on() && vfs.process.has_handler(crate::os::signal::SIGSYS) => {
            vfs.process.pending_signals.pop();
            vfs.breadcrumbs().push(format!("[seccomp] system call {nr} runs: no SIGSYS inside a libc function"));
            None
        }
        sys::Refusal::Trap => Some(args[0]),
        sys::Refusal::Killed => {
            let _ = CpuBackend::stop(uc);
            Some(args[0])
        }
        sys::Refusal::Errno(e) => match failure {
            Failure::Never => None,
            Failure::ErrorNumber | Failure::NoThread => Some(e.unsigned_abs()),
            Failure::MinusOne => Some(c_errno_ret(uc, errno_addr, e)),
            // A filter may let the call "succeed" with 0.
            Failure::Value(_) if e == 0 => Some(0),
            Failure::Value(v) => {
                c_errno_ret(uc, errno_addr, e);
                Some(v)
            }
            Failure::Null => {
                c_errno_ret(uc, errno_addr, e);
                Some(0)
            }
        },
    }
}

/// Asks the filters about `prctl(op, buffer)`, with which a thread gets (16) or sets (15) its own
/// name. For another thread bionic uses a file in `/proc`.
fn own_name<B, D, F>(uc: &mut B, get_state: &mut F, tid: u32, op: u64, buffer: u64) -> Option<u64>
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (&mut TrampolineTable, &mut MemoryManager, &mut VirtualFs),
{
    if get_state(uc.get_data_mut()).2.tid != tid {
        return None;
    }
    let args = [op, buffer, 0, 0, 0, 0];
    refused_by_seccomp(uc, get_state, sys::SYS_PRCTL, args, Failure::ErrorNumber)
}

/// A libc function that is a system call: the kernel's answer, with a negative errno turned into
/// `-1` and `errno`.
fn libc_syscall<B, D, F>(uc: &mut B, get_state: &mut F, nr: u64, args: [u64; 6]) -> u64
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (&mut TrampolineTable, &mut MemoryManager, &mut VirtualFs),
{
    match refused_by_seccomp(uc, get_state, nr, args, Failure::MinusOne) {
        Some(ret) => ret,
        None => run_syscall(uc, get_state, nr, args),
    }
}

/// [`libc_syscall`] for a function of [`direct_syscall`], whose call may run.
fn run_syscall<B, D, F>(uc: &mut B, get_state: &mut F, nr: u64, args: [u64; 6]) -> u64
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (&mut TrampolineTable, &mut MemoryManager, &mut VirtualFs),
{
    let errno_addr = get_state(uc.get_data_mut()).0.errno_addr;
    let res = crate::os::syscall::dispatch_syscall(uc, nr, args, &mut |d| {
        let (_, mem, vfs) = get_state(d);
        (mem, vfs)
    });
    if let Some(req) = get_state(uc.get_data_mut()).2.coop.yield_req.as_mut() {
        req.resume_at_lr = true;
    }
    if let Some(req) = &mut get_state(uc.get_data_mut()).2.process.fork_request {
        req.at_lr = true;
    }
    c_errno_ret(uc, errno_addr, res)
}

/// 标准 IEEE 802.3 zlib `crc32` 计算（多项式 `0xEDB88320`）
fn zlib_crc32(crc: u32, data: &[u8]) -> u32 {
    let mut hasher = crc32fast::Hasher::new_with_initial(crc);
    hasher.update(data);
    hasher.finalize()
}

/// 在 HLE 回调上下文中查询已分配数据符号；若为内置数据符号且尚未延迟重建（例如从旧版 `.rtape` 恢复），按需触发初始化
fn lookup_or_init_data_symbol<B, D, F>(uc: &mut B, get_state: &mut F, name: &str) -> Option<u64>
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (&mut TrampolineTable, &mut MemoryManager, &mut VirtualFs),
{
    if let Some(addr) = get_state(uc.get_data_mut()).0.get_data_symbol(name) {
        return Some(addr);
    }
    if !TrampolineTable::is_builtin_data_symbol(name) {
        return None;
    }
    let mut tmp_table = std::mem::take(get_state(uc.get_data_mut()).0);
    let mut tmp_mem = std::mem::replace(get_state(uc.get_data_mut()).1, MemoryManager::new(0, 0));
    let res = tmp_table
        .resolve_builtin_data_symbol(uc, &mut tmp_mem, name)
        .ok()
        .flatten();
    let (table_ref, mem_ref, _) = get_state(uc.get_data_mut());
    *table_ref = tmp_table;
    *mem_ref = tmp_mem;
    res
}

/// 执行具体的原生 Rust HLE 逻辑，并按 AAPCS64 将返回值写入 X0
fn execute_hle_builtin<B, D, F>(uc: &mut B, builtin: HleBuiltin, get_state: &mut F)
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (&mut TrampolineTable, &mut MemoryManager, &mut VirtualFs),
{
    let x0 = uc.reg_read(RegisterARM64::X0).unwrap_or(0);
    let x1 = uc.reg_read(RegisterARM64::X1).unwrap_or(0);
    let x2 = uc.reg_read(RegisterARM64::X2).unwrap_or(0);
    let x3 = uc.reg_read(RegisterARM64::X3).unwrap_or(0);
    let x4 = uc.reg_read(RegisterARM64::X4).unwrap_or(0);
    let x5 = uc.reg_read(RegisterARM64::X5).unwrap_or(0);
    let lr = uc.reg_read(RegisterARM64::LR).unwrap_or(0);
    commit_arguments(
        uc,
        &mut |d| {
            let (_, mem, vfs) = get_state(d);
            (mem, vfs)
        },
        &[x0, x1, x2, x3, x4, x5],
        || ArgRegisters::of_builtin(&builtin),
    );
    let caller_pc = if lr == crate::cpu::RET_MAGIC_ADDR || lr < 4 {
        0
    } else {
        lr - 4
    };
    // 防御性清空上次可能未消费的 HLE 事件（避免独立调用 dispatch_trampoline_slot 时累积）
    {
        let (tramp, _, _) = get_state(uc.get_data_mut());
        let _ = tramp.drain_hle_events();
    }

    let wanted = match builtin {
        HleBuiltin::Malloc => Some(x0),
        HleBuiltin::Calloc => x0.checked_mul(x1),
        HleBuiltin::Realloc => Some(x1),
        HleBuiltin::AlignedNew => x0.checked_add(x1),
        HleBuiltin::PosixMemalign => x1.checked_add(x2),
        _ => None,
    };
    let wanted = wanted.filter(|s| *s < 1 << 32).map(|s| s + 64);
    if let Some(size) = wanted.filter(|s| get_state(uc.get_data_mut()).1.heap_is_short(*s)) {
        let mut mem = std::mem::replace(get_state(uc.get_data_mut()).1, MemoryManager::new(0, 0));
        if let Err(e) = mem.grow_heap(uc, size) {
            tracing::warn!(target: "runidbg::hle", error = %e, "the heap cannot grow");
        }
        *get_state(uc.get_data_mut()).1 = mem;
    }
    let refused = direct_syscall(uc, &builtin, [x0, x1, x2, x3, x4, x5])
        .and_then(|(nr, args, failure)| refused_by_seccomp(uc, get_state, nr, args, failure));

    let ret: u64 = match builtin {
        _ if refused.is_some() => refused.unwrap_or(0),
        HleBuiltin::Malloc => {
            let alloc_sz = x0.max(1);
            let total_req = alloc_sz.checked_add(16);
            let raw = match total_req {
                Some(total) => {
                    let (_, mem, _) = get_state(uc.get_data_mut());
                    mem.alloc_heap(total).unwrap_or(0)
                }
                None => 0,
            };
            if raw != 0 {
                let _ = uc.mem_write(raw, &0x4845_4150_424C_4B31u64.to_le_bytes());
                let _ = uc.mem_write(raw + 8, &alloc_sz.to_le_bytes());
                let ptr = raw + 16;
                let (tramp, mem, _) = get_state(uc.get_data_mut());
                mem.record_heap_alloc(ptr, alloc_sz, caller_pc, "malloc");
                tramp.push_hle_event(crate::tracer::HleOpEvent {
                    kind: crate::tracer::ExtKind::HleMalloc,
                    subop_or_byte: 0,
                    aux_subop: 0,
                    dst: ptr,
                    src: 0,
                    len: alloc_sz,
                    caller_pc,
                });
                ptr
            } else {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                let eaddr = table.errno_addr;
                vfs.breadcrumbs().push(format!(
                    "[HLE OOM] malloc/new(size=0x{x0:x}, caller=0x{caller_pc:x}) -> NULL"
                ));
                tracing::warn!(
                    target: "runidbg::hle",
                    size = format_args!("0x{x0:x}"),
                    caller = format_args!("0x{caller_pc:x}"),
                    "malloc/operator new 分配失败返回 NULL"
                );
                if eaddr != 0 {
                    let _ = uc.mem_write(eaddr, &12i32.to_le_bytes()); // ENOMEM
                }
                0
            }
        }
        HleBuiltin::Calloc => {
            let total_opt = x0.checked_mul(x1).and_then(|t| t.max(1).checked_add(16));
            let (total, raw) = match total_opt {
                Some(with_hdr) => {
                    let t = with_hdr - 16;
                    let (_, mem, _) = get_state(uc.get_data_mut());
                    (t, mem.alloc_heap(with_hdr).unwrap_or(0))
                }
                None => (0, 0),
            };
            if raw != 0 {
                let _ = uc.mem_write(raw, &0x4845_4150_424C_4B31u64.to_le_bytes());
                let _ = uc.mem_write(raw + 8, &total.to_le_bytes());
                let ptr = raw + 16;
                let zero_chunk = [0u8; 4096];
                let mut rem = total as usize;
                let mut dst = ptr;
                while rem > 0 {
                    let n = rem.min(zero_chunk.len());
                    let _ = uc.mem_write(dst, &zero_chunk[..n]);
                    dst += n as u64;
                    rem -= n;
                }
                let (tramp, mem, _) = get_state(uc.get_data_mut());
                mem.record_heap_alloc(ptr, total, caller_pc, "calloc");
                tramp.push_hle_event(crate::tracer::HleOpEvent {
                    kind: crate::tracer::ExtKind::HleMalloc,
                    subop_or_byte: 1,
                    aux_subop: 0,
                    dst: ptr,
                    src: 0,
                    len: total,
                    caller_pc,
                });
                tramp.push_hle_event(crate::tracer::HleOpEvent {
                    kind: crate::tracer::ExtKind::HleMemset,
                    subop_or_byte: 0,
                    aux_subop: 2,
                    dst: ptr,
                    src: 0,
                    len: total,
                    caller_pc,
                });
                ptr
            } else {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                let eaddr = table.errno_addr;
                vfs.breadcrumbs().push(format!(
                    "[HLE OOM] calloc(nmemb=0x{x0:x}, size=0x{x1:x}, caller=0x{caller_pc:x}) -> NULL"
                ));
                if eaddr != 0 {
                    let _ = uc.mem_write(eaddr, &12i32.to_le_bytes());
                }
                0
            }
        }
        HleBuiltin::Realloc => {
            let old_ptr = x0;
            if x1 == 0 {
                if old_ptr != 0 {
                    let (tramp, mem, _) = get_state(uc.get_data_mut());
                    mem.hle_free(old_ptr);
                    mem.record_heap_free(old_ptr, caller_pc);
                    tramp.push_hle_event(crate::tracer::HleOpEvent {
                        kind: crate::tracer::ExtKind::HleFree,
                        subop_or_byte: 0,
                        aux_subop: 0,
                        dst: old_ptr,
                        src: 0,
                        len: 0,
                        caller_pc,
                    });
                }
                0
            } else {
                let new_size = x1;
                let raw = match new_size.checked_add(16) {
                    Some(total) => {
                        let (_, mem, _) = get_state(uc.get_data_mut());
                        mem.alloc_heap(total).unwrap_or(0)
                    }
                    None => 0,
                };
                if raw != 0 {
                    let _ = uc.mem_write(raw, &0x4845_4150_424C_4B31u64.to_le_bytes());
                    let _ = uc.mem_write(raw + 8, &new_size.to_le_bytes());
                    let new_ptr = raw + 16;
                    let mut copied_len = 0u64;
                    if old_ptr >= 16 {
                        let mut hdr = [0u8; 16];
                        if uc.mem_read(old_ptr - 16, &mut hdr).is_ok() {
                            let magic = u64::from_le_bytes(hdr[0..8].try_into().unwrap());
                            let old_sz = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
                            if magic == 0x4845_4150_424C_4B31 {
                                let copy_len = old_sz.min(new_size) as usize;
                                let mut chunk = vec![0u8; copy_len.min(65536)];
                                let mut done = 0usize;
                                let mut ok = true;
                                while done < copy_len {
                                    let n = (copy_len - done).min(chunk.len());
                                    if uc.mem_read(old_ptr + done as u64, &mut chunk[..n]).is_err()
                                        || uc.mem_write(new_ptr + done as u64, &chunk[..n]).is_err()
                                    {
                                        ok = false;
                                        break;
                                    }
                                    done += n;
                                }
                                if ok {
                                    copied_len = copy_len as u64;
                                }
                            }
                        }
                    }
                    let (tramp, mem, _) = get_state(uc.get_data_mut());
                    mem.record_heap_alloc(new_ptr, new_size, caller_pc, "realloc");
                    tramp.push_hle_event(crate::tracer::HleOpEvent {
                        kind: crate::tracer::ExtKind::HleMalloc,
                        subop_or_byte: 2,
                        aux_subop: 0,
                        dst: new_ptr,
                        src: old_ptr,
                        len: new_size,
                        caller_pc,
                    });
                    if copied_len > 0 {
                        tramp.push_hle_event(crate::tracer::HleOpEvent {
                            kind: crate::tracer::ExtKind::HleMemcpy,
                            subop_or_byte: 2,
                            aux_subop: 0,
                            dst: new_ptr,
                            src: old_ptr,
                            len: copied_len,
                            caller_pc,
                        });
                    }
                    if old_ptr != 0 {
                        mem.hle_free(old_ptr);
                        mem.record_heap_free(old_ptr, caller_pc);
                        tramp.push_hle_event(crate::tracer::HleOpEvent {
                            kind: crate::tracer::ExtKind::HleFree,
                            subop_or_byte: 0,
                            aux_subop: 0,
                            dst: old_ptr,
                            src: 0,
                            len: 0,
                            caller_pc,
                        });
                    }
                    new_ptr
                } else {
                    let (table, _, vfs) = get_state(uc.get_data_mut());
                    let eaddr = table.errno_addr;
                    vfs.breadcrumbs().push(format!(
                        "[HLE OOM] realloc(ptr=0x{old_ptr:x}, size=0x{new_size:x}, caller=0x{caller_pc:x}) -> NULL"
                    ));
                    if eaddr != 0 {
                        let _ = uc.mem_write(eaddr, &12i32.to_le_bytes());
                    }
                    0
                }
            }
        }
        HleBuiltin::AlignedNew => {
            // C++17 aligned operator new(size_t size, std::align_val_t align)
            let alloc_sz = x0.max(1);
            let alignment = x1.max(16);
            let raw = {
                let (_, mem, _) = get_state(uc.get_data_mut());
                mem.alloc_heap_aligned_with_header(alloc_sz, alignment)
                    .unwrap_or(0)
            };
            if raw != 0 {
                let aligned = raw + 16;
                let _ = uc.mem_write(raw, &0x4845_4150_424C_4B31u64.to_le_bytes());
                let _ = uc.mem_write(raw + 8, &alloc_sz.to_le_bytes());
                let (tramp, mem, _) = get_state(uc.get_data_mut());
                mem.record_heap_alloc(aligned, alloc_sz, caller_pc, "aligned_new");
                tramp.push_hle_event(crate::tracer::HleOpEvent {
                    kind: crate::tracer::ExtKind::HleMalloc,
                    subop_or_byte: 3,
                    aux_subop: 0,
                    dst: aligned,
                    src: 0,
                    len: alloc_sz,
                    caller_pc,
                });
                aligned
            } else {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                let eaddr = table.errno_addr;
                vfs.breadcrumbs().push(format!(
                    "[HLE OOM] aligned_new(size=0x{x0:x}, align=0x{x1:x}, caller=0x{caller_pc:x}) -> NULL"
                ));
                if eaddr != 0 {
                    let _ = uc.mem_write(eaddr, &12i32.to_le_bytes());
                }
                0
            }
        }
        HleBuiltin::MallocUsableSize => {
            if x0 >= 16 {
                let mut hdr = [0u8; 16];
                if uc.mem_read(x0 - 16, &mut hdr).is_ok()
                    && u64::from_le_bytes(hdr[0..8].try_into().unwrap()) == 0x4845_4150_424C_4B31
                {
                    u64::from_le_bytes(hdr[8..16].try_into().unwrap())
                } else {
                    0
                }
            } else {
                0
            }
        }
        HleBuiltin::PosixMemalign => {
            // int posix_memalign(void **memptr, size_t alignment, size_t size)
            let alignment = x1.max(16);
            let alloc_sz = x2.max(1);
            let raw = {
                let (_, mem, _) = get_state(uc.get_data_mut());
                mem.alloc_heap_aligned_with_header(alloc_sz, alignment)
                    .unwrap_or(0)
            };
            if raw != 0 && x0 != 0 {
                let aligned = raw + 16;
                let _ = uc.mem_write(raw, &0x4845_4150_424C_4B31u64.to_le_bytes());
                let _ = uc.mem_write(raw + 8, &alloc_sz.to_le_bytes());
                let _ = uc.mem_write(x0, &aligned.to_le_bytes());
                let (tramp, mem, _) = get_state(uc.get_data_mut());
                mem.record_heap_alloc(aligned, alloc_sz, caller_pc, "posix_memalign");
                tramp.push_hle_event(crate::tracer::HleOpEvent {
                    kind: crate::tracer::ExtKind::HleMalloc,
                    subop_or_byte: 3,
                    aux_subop: 0,
                    dst: aligned,
                    src: 0,
                    len: alloc_sz,
                    caller_pc,
                });
                0
            } else {
                if raw != 0 {
                    let (_, mem, _) = get_state(uc.get_data_mut());
                    mem.free_heap(raw);
                }
                12 // ENOMEM
            }
        }
        HleBuiltin::Free => {
            if x0 != 0 {
                let (tramp, mem, _) = get_state(uc.get_data_mut());
                mem.hle_free(x0);
                mem.record_heap_free(x0, caller_pc);
                tramp.push_hle_event(crate::tracer::HleOpEvent {
                    kind: crate::tracer::ExtKind::HleFree,
                    subop_or_byte: 0,
                    aux_subop: 0,
                    dst: x0,
                    src: 0,
                    len: 0,
                    caller_pc,
                });
            }
            0
        }
        HleBuiltin::CxaAtexit | HleBuiltin::NoopZero => 0,
        HleBuiltin::Localeconv => {
            // Bionic has the C locale only: `.`, nine empty strings, and `CHAR_MAX` for the rest.
            let (point, empty) = (
                static_string(uc, get_state, "."),
                static_string(uc, get_state, ""),
            );
            let lconv = static_buffer(uc, get_state, "lconv", 96);
            let mut bytes = [0u8; 96];
            for (i, word) in bytes[..80].chunks_exact_mut(8).enumerate() {
                word.copy_from_slice(&if i == 0 { point } else { empty }.to_le_bytes());
            }
            bytes[80..94].fill(0xff);
            let _ = uc.mem_write(lconv, &bytes);
            lconv
        }
        HleBuiltin::CxaGuardAcquire => {
            // Itanium C++ ABI / ARM64 Bionic: int __cxa_guard_acquire(uint64_t *guard_object)
            // Returns 1 if initialization is needed (low bit == 0), 0 if already initialized.
            if x0 == 0 {
                0
            } else {
                let mut b = [0u8; 1];
                if uc.mem_read(x0, &mut b).is_ok() && (b[0] & 1) == 0 {
                    let _ = uc.mem_write(x0, &[b[0] | 2]);
                    1
                } else {
                    0
                }
            }
        }
        HleBuiltin::CxaGuardRelease => {
            // void __cxa_guard_release(uint64_t *guard_object): mark initialized (bit 0 = 1)
            if x0 != 0 {
                let _ = uc.mem_write(x0, &1u64.to_le_bytes());
            }
            0
        }
        HleBuiltin::CxaGuardAbort => {
            // void __cxa_guard_abort(uint64_t *guard_object): clear guard so retry is allowed
            if x0 != 0 {
                let _ = uc.mem_write(x0, &0u64.to_le_bytes());
            }
            0
        }
        HleBuiltin::Memcpy | HleBuiltin::Memmove => {
            let total = x2;
            if total > 0 && x0 != x1 {
                const CHUNK: u64 = 65536;
                let mut buf = vec![0u8; total.min(CHUNK) as usize];
                let mut copied = 0u64;
                let backward = matches!(builtin, HleBuiltin::Memmove)
                    && x0 > x1
                    && x0 < x1.saturating_add(total);
                if backward {
                    let mut rem = total;
                    while rem > 0 {
                        let n = rem.min(CHUNK);
                        rem -= n;
                        let s = &mut buf[..n as usize];
                        if uc.mem_read(x1.wrapping_add(rem), s).is_err()
                            || uc.mem_write(x0.wrapping_add(rem), s).is_err()
                        {
                            break;
                        }
                        copied += n;
                    }
                } else {
                    while copied < total {
                        let n = (total - copied).min(CHUNK);
                        let s = &mut buf[..n as usize];
                        if uc.mem_read(x1.wrapping_add(copied), s).is_err()
                            || uc.mem_write(x0.wrapping_add(copied), s).is_err()
                        {
                            break;
                        }
                        copied += n;
                    }
                }
                if copied > 0 {
                    let subop = if matches!(builtin, HleBuiltin::Memmove) {
                        1
                    } else {
                        0
                    };
                    let touches_exec = {
                        let (tramp, mem, _) = get_state(uc.get_data_mut());
                        tramp.push_hle_event(crate::tracer::HleOpEvent {
                            kind: crate::tracer::ExtKind::HleMemcpy,
                            subop_or_byte: subop,
                            aux_subop: 0,
                            dst: x0,
                            src: x1,
                            len: copied,
                            caller_pc,
                        });
                        mem.has_exec_overlap(x0, copied)
                    };
                    if touches_exec {
                        let _ = uc.flush_cache(x0, x0.saturating_add(copied));
                    }
                }
            }
            x0
        }
        HleBuiltin::Memset => {
            let total = x2;
            if total > 0 {
                let byte = (x1 & 0xFF) as u8;
                const CHUNK: u64 = 65536;
                let buf = vec![byte; total.min(CHUNK) as usize];
                let mut written = 0u64;
                while written < total {
                    let n = (total - written).min(CHUNK);
                    if uc.mem_write(x0.wrapping_add(written), &buf[..n as usize]).is_err() {
                        break;
                    }
                    written += n;
                }
                if written > 0 {
                    let touches_exec = {
                        let (tramp, mem, _) = get_state(uc.get_data_mut());
                        tramp.push_hle_event(crate::tracer::HleOpEvent {
                            kind: crate::tracer::ExtKind::HleMemset,
                            subop_or_byte: byte,
                            aux_subop: 0,
                            dst: x0,
                            src: byte as u64,
                            len: written,
                            caller_pc,
                        });
                        mem.has_exec_overlap(x0, written)
                    };
                    if touches_exec {
                        let _ = uc.flush_cache(x0, x0.saturating_add(written));
                    }
                }
            }
            x0
        }
        HleBuiltin::Bzero => {
            let total = x1;
            if total > 0 {
                const CHUNK: u64 = 65536;
                let buf = vec![0u8; total.min(CHUNK) as usize];
                let mut written = 0u64;
                while written < total {
                    let n = (total - written).min(CHUNK);
                    if uc.mem_write(x0.wrapping_add(written), &buf[..n as usize]).is_err() {
                        break;
                    }
                    written += n;
                }
                if written > 0 {
                    let touches_exec = {
                        let (tramp, mem, _) = get_state(uc.get_data_mut());
                        tramp.push_hle_event(crate::tracer::HleOpEvent {
                            kind: crate::tracer::ExtKind::HleMemset,
                            subop_or_byte: 0,
                            aux_subop: 1,
                            dst: x0,
                            src: 0,
                            len: written,
                            caller_pc,
                        });
                        mem.has_exec_overlap(x0, written)
                    };
                    if touches_exec {
                        let _ = uc.flush_cache(x0, x0.saturating_add(written));
                    }
                }
            }
            0
        }
        HleBuiltin::Memcmp => {
            let total = x2;
            const CHUNK: u64 = 65536;
            let mut a = vec![0u8; total.min(CHUNK) as usize];
            let mut b = vec![0u8; total.min(CHUNK) as usize];
            let mut off = 0u64;
            let mut cmp_res = 0u64;
            while off < total {
                let n = (total - off).min(CHUNK) as usize;
                if uc.mem_read(x0.wrapping_add(off), &mut a[..n]).is_err()
                    || uc.mem_read(x1.wrapping_add(off), &mut b[..n]).is_err()
                {
                    break;
                }
                match a[..n].cmp(&b[..n]) {
                    std::cmp::Ordering::Less => {
                        cmp_res = (-1i64) as u64;
                        break;
                    }
                    std::cmp::Ordering::Greater => {
                        cmp_res = 1;
                        break;
                    }
                    std::cmp::Ordering::Equal => off += n as u64,
                }
            }
            cmp_res
        }
        HleBuiltin::Memchr => {
            let needle = (x1 & 0xFF) as u8;
            let len = (x2 as usize).min(16 * 1024 * 1024);
            let mut buf = vec![0u8; len];
            if len > 0 && uc.mem_read(x0, &mut buf).is_ok() {
                buf.iter()
                    .position(|&b| b == needle)
                    .map(|p| x0 + p as u64)
                    .unwrap_or(0)
            } else {
                0
            }
        }
        HleBuiltin::Memrchr => {
            let needle = (x1 & 0xFF) as u8;
            let len = (x2 as usize).min(16 * 1024 * 1024);
            let mut buf = vec![0u8; len];
            if len > 0 && uc.mem_read(x0, &mut buf).is_ok() {
                buf.iter()
                    .rposition(|&b| b == needle)
                    .map(|p| x0 + p as u64)
                    .unwrap_or(0)
            } else {
                0
            }
        }
        HleBuiltin::Memmem => {
            // void *memmem(const void *haystack, size_t haystacklen, const void *needle, size_t needlelen)
            let hay_len = (x1 as usize).min(32 * 1024 * 1024);
            let needle_len = (x3 as usize).min(1024 * 1024);
            if needle_len == 0 {
                x0
            } else if needle_len > hay_len || x0 == 0 || x2 == 0 {
                0
            } else {
                let mut hay = vec![0u8; hay_len];
                let mut needle = vec![0u8; needle_len];
                if uc.mem_read(x0, &mut hay).is_ok() && uc.mem_read(x2, &mut needle).is_ok() {
                    hay.windows(needle_len)
                        .position(|w| w == needle.as_slice())
                        .map(|p| x0 + p as u64)
                        .unwrap_or(0)
                } else {
                    0
                }
            }
        }
        HleBuiltin::Strlen => read_guest_cstr_bytes(uc, x0, 1024 * 1024).len() as u64,
        HleBuiltin::Strnlen => {
            let max_len = (x1 as usize).min(1024 * 1024);
            read_guest_cstr_bytes(uc, x0, max_len).len() as u64
        }
        HleBuiltin::Strcmp => {
            let a = read_guest_cstr_bytes(uc, x0, 1024 * 1024);
            let b = read_guest_cstr_bytes(uc, x1, 1024 * 1024);
            match a.cmp(&b) {
                std::cmp::Ordering::Less => (-1i64) as u64,
                std::cmp::Ordering::Equal => 0,
                std::cmp::Ordering::Greater => 1,
            }
        }
        HleBuiltin::Strncmp => {
            let n = (x2 as usize).min(1024 * 1024);
            let a = read_guest_cstr_bytes(uc, x0, n);
            let b = read_guest_cstr_bytes(uc, x1, n);
            match a.cmp(&b) {
                std::cmp::Ordering::Less => (-1i64) as u64,
                std::cmp::Ordering::Equal => 0,
                std::cmp::Ordering::Greater => 1,
            }
        }
        HleBuiltin::Strcasecmp => {
            let a: Vec<u8> = read_guest_cstr_bytes(uc, x0, 1024 * 1024)
                .into_iter()
                .map(|c| c.to_ascii_lowercase())
                .collect();
            let b: Vec<u8> = read_guest_cstr_bytes(uc, x1, 1024 * 1024)
                .into_iter()
                .map(|c| c.to_ascii_lowercase())
                .collect();
            match a.cmp(&b) {
                std::cmp::Ordering::Less => (-1i64) as u64,
                std::cmp::Ordering::Equal => 0,
                std::cmp::Ordering::Greater => 1,
            }
        }
        HleBuiltin::Strncasecmp => {
            let n = (x2 as usize).min(1024 * 1024);
            let a: Vec<u8> = read_guest_cstr_bytes(uc, x0, n)
                .into_iter()
                .map(|c| c.to_ascii_lowercase())
                .collect();
            let b: Vec<u8> = read_guest_cstr_bytes(uc, x1, n)
                .into_iter()
                .map(|c| c.to_ascii_lowercase())
                .collect();
            match a.cmp(&b) {
                std::cmp::Ordering::Less => (-1i64) as u64,
                std::cmp::Ordering::Equal => 0,
                std::cmp::Ordering::Greater => 1,
            }
        }
        HleBuiltin::Strcpy => {
            let mut src = read_guest_cstr_bytes(uc, x1, 1024 * 1024);
            src.push(0);
            let _ = uc.mem_write(x0, &src);
            x0
        }
        HleBuiltin::Strncpy => {
            let n = (x2 as usize).min(1024 * 1024);
            let src = read_guest_cstr_bytes(uc, x1, n);
            let mut dst = vec![0u8; n];
            let copy_len = src.len().min(n);
            dst[..copy_len].copy_from_slice(&src[..copy_len]);
            let _ = uc.mem_write(x0, &dst);
            x0
        }
        HleBuiltin::Strcat => {
            let dst_len = read_guest_cstr_bytes(uc, x0, 1024 * 1024).len();
            let mut src = read_guest_cstr_bytes(uc, x1, 1024 * 1024);
            src.push(0);
            let _ = uc.mem_write(x0 + dst_len as u64, &src);
            x0
        }
        HleBuiltin::Strncat => {
            let n = (x2 as usize).min(1024 * 1024);
            let dst_len = read_guest_cstr_bytes(uc, x0, 1024 * 1024).len();
            let mut src = read_guest_cstr_bytes(uc, x1, n);
            src.push(0);
            let _ = uc.mem_write(x0 + dst_len as u64, &src);
            x0
        }
        HleBuiltin::Strlcpy => {
            // size_t strlcpy(char *dst, const char *src, size_t size)
            let size = x2 as usize;
            let src = read_guest_cstr_bytes(uc, x1, 1024 * 1024);
            if size > 0 && x0 != 0 {
                let copy_len = src.len().min(size - 1);
                let mut out = Vec::with_capacity(copy_len + 1);
                out.extend_from_slice(&src[..copy_len]);
                out.push(0);
                let _ = uc.mem_write(x0, &out);
            }
            src.len() as u64
        }
        HleBuiltin::Strlcat => {
            // size_t strlcat(char *dst, const char *src, size_t size)
            let size = x2 as usize;
            let src = read_guest_cstr_bytes(uc, x1, 1024 * 1024);
            let dst_len = if x0 != 0 && size > 0 {
                read_guest_cstr_bytes(uc, x0, size).len()
            } else {
                0
            };
            if dst_len >= size {
                (size + src.len()) as u64
            } else {
                let copy_len = src.len().min(size - dst_len - 1);
                let mut out = Vec::with_capacity(copy_len + 1);
                out.extend_from_slice(&src[..copy_len]);
                out.push(0);
                let _ = uc.mem_write(x0 + dst_len as u64, &out);
                (dst_len + src.len()) as u64
            }
        }
        HleBuiltin::Stpcpy => {
            let mut src = read_guest_cstr_bytes(uc, x1, 1024 * 1024);
            let len = src.len();
            src.push(0);
            let _ = uc.mem_write(x0, &src);
            x0 + len as u64
        }
        HleBuiltin::Stpncpy => {
            let n = (x2 as usize).min(1024 * 1024);
            let src = read_guest_cstr_bytes(uc, x1, n);
            let copy_len = src.len().min(n);
            let mut dst = vec![0u8; n];
            dst[..copy_len].copy_from_slice(&src[..copy_len]);
            let _ = uc.mem_write(x0, &dst);
            x0 + copy_len as u64
        }
        HleBuiltin::Strchr => {
            let needle = (x1 & 0xFF) as u8;
            let bytes = read_guest_cstr_bytes(uc, x0, 1024 * 1024);
            if needle == 0 {
                x0 + bytes.len() as u64
            } else {
                bytes
                    .iter()
                    .position(|&b| b == needle)
                    .map(|p| x0 + p as u64)
                    .unwrap_or(0)
            }
        }
        HleBuiltin::Strrchr => {
            let needle = (x1 & 0xFF) as u8;
            let bytes = read_guest_cstr_bytes(uc, x0, 1024 * 1024);
            if needle == 0 {
                x0 + bytes.len() as u64
            } else {
                bytes
                    .iter()
                    .rposition(|&b| b == needle)
                    .map(|p| x0 + p as u64)
                    .unwrap_or(0)
            }
        }
        HleBuiltin::Strstr => {
            let hay = read_guest_cstr_bytes(uc, x0, 1024 * 1024);
            let needle = read_guest_cstr_bytes(uc, x1, 1024 * 1024);
            if needle.is_empty() {
                x0
            } else {
                hay.windows(needle.len())
                    .position(|w| w == needle.as_slice())
                    .map(|p| x0 + p as u64)
                    .unwrap_or(0)
            }
        }
        HleBuiltin::Strcasestr => {
            let hay: Vec<u8> = read_guest_cstr_bytes(uc, x0, 1024 * 1024)
                .into_iter()
                .map(|b| b.to_ascii_lowercase())
                .collect();
            let needle: Vec<u8> = read_guest_cstr_bytes(uc, x1, 1024 * 1024)
                .into_iter()
                .map(|b| b.to_ascii_lowercase())
                .collect();
            if needle.is_empty() {
                x0
            } else {
                hay.windows(needle.len())
                    .position(|w| w == needle.as_slice())
                    .map(|p| x0 + p as u64)
                    .unwrap_or(0)
            }
        }
        HleBuiltin::Strspn => {
            let s = read_guest_cstr_bytes(uc, x0, 1024 * 1024);
            let accept = read_guest_cstr_bytes(uc, x1, 1024);
            s.iter().take_while(|b| accept.contains(b)).count() as u64
        }
        HleBuiltin::Strcspn => {
            let s = read_guest_cstr_bytes(uc, x0, 1024 * 1024);
            let reject = read_guest_cstr_bytes(uc, x1, 1024);
            s.iter().take_while(|b| !reject.contains(b)).count() as u64
        }
        HleBuiltin::Strdup | HleBuiltin::Strndup => {
            let max_len = if matches!(builtin, HleBuiltin::Strndup) {
                (x1 as usize).min(1024 * 1024)
            } else {
                1024 * 1024
            };
            let mut bytes = read_guest_cstr_bytes(uc, x0, max_len);
            bytes.push(0);
            let alloc_sz = bytes.len() as u64;
            let raw = {
                let (_, mem, _) = get_state(uc.get_data_mut());
                mem.alloc_heap(16 + alloc_sz).unwrap_or(0)
            };
            if raw != 0 {
                let _ = uc.mem_write(raw, &0x4845_4150_424C_4B31u64.to_le_bytes());
                let _ = uc.mem_write(raw + 8, &alloc_sz.to_le_bytes());
                let _ = uc.mem_write(raw + 16, &bytes);
                let ptr = raw + 16;
                let (tramp, mem, _) = get_state(uc.get_data_mut());
                mem.record_heap_alloc(
                    ptr,
                    alloc_sz,
                    caller_pc,
                    if matches!(builtin, HleBuiltin::Strndup) {
                        "strndup"
                    } else {
                        "strdup"
                    },
                );
                tramp.push_hle_event(crate::tracer::HleOpEvent {
                    kind: crate::tracer::ExtKind::HleMalloc,
                    subop_or_byte: 0,
                    aux_subop: 0,
                    dst: ptr,
                    src: 0,
                    len: alloc_sz,
                    caller_pc,
                });
                ptr
            } else {
                0
            }
        }
        // `regex_t` is { int re_magic; size_t re_nsub; const char *re_endp; struct re_guts *re_g }.
        // `re_g` leads to the flags, the length and the text of the expression.
        HleBuiltin::Regcomp => {
            use crate::os::regex::{self, Regex};
            let flags = x2 as u32;
            let pattern = if flags & regex::PEND != 0 {
                let end = read_guest_u64(uc, x0 + 16);
                let mut bytes = vec![0; end.saturating_sub(x1).min(1024 * 1024) as usize];
                let _ = uc.mem_read(x1, &mut bytes);
                bytes
            } else {
                read_guest_cstr_bytes(uc, x1, 1024 * 1024)
            };
            match Regex::new(&pattern, flags) {
                Err(e) => u64::from(e),
                Ok(re) => {
                    let mut block = 0x4845_4150_424C_4B31u64.to_le_bytes().to_vec();
                    let size = 16 + pattern.len() as u64;
                    block.extend(size.to_le_bytes());
                    block.extend(u64::from(flags).to_le_bytes());
                    block.extend((pattern.len() as u64).to_le_bytes());
                    block.extend(&pattern);
                    let (_, mem, _) = get_state(uc.get_data_mut());
                    match mem.alloc_heap(block.len() as u64) {
                        Ok(raw) => {
                            mem.record_heap_alloc(raw + 16, size, caller_pc, "regcomp");
                            let _ = uc.mem_write(raw, &block);
                            let _ = uc.mem_write(x0, &0xf265u32.to_le_bytes());
                            let _ = uc.mem_write(x0 + 8, &(re.groups as u64).to_le_bytes());
                            let _ = uc.mem_write(x0 + 24, &(raw + 16).to_le_bytes());
                            0
                        }
                        Err(_) => u64::from(regex::ESPACE),
                    }
                }
            }
        }
        HleBuiltin::Regexec => {
            use crate::os::regex::{self, Regex};
            let (text_at, count, matches, eflags) = (x1, x2, x3, uc.reg_read(RegisterARM64::X4).unwrap_or(0) as u32);
            let guts = read_guest_u64(uc, x0 + 24);
            let flags = read_guest_u64(uc, guts) as u32;
            let mut pattern = vec![0; read_guest_u64(uc, guts + 8).min(1024 * 1024) as usize];
            let _ = uc.mem_read(guts + 16, &mut pattern);
            let mut magic = [0; 4];
            let _ = uc.mem_read(x0, &mut magic);
            let compiled = if u32::from_le_bytes(magic) == 0xf265 && guts != 0 {
                Regex::new(&pattern, flags)
            } else {
                Err(regex::BADPAT)
            };
            let from = if eflags & regex::STARTEND != 0 { read_guest_u64(uc, matches) } else { 0 };
            let text = if eflags & regex::STARTEND != 0 {
                let end = read_guest_u64(uc, matches + 8);
                let mut bytes = vec![0; end.saturating_sub(from).min(16 * 1024 * 1024) as usize];
                let _ = uc.mem_read(text_at + from, &mut bytes);
                bytes
            } else {
                read_guest_cstr_bytes(uc, text_at, 16 * 1024 * 1024)
            };
            match compiled.and_then(|re| re.exec(&text, eflags)) {
                Err(e) => u64::from(e),
                Ok(found) => {
                    if flags & regex::NOSUB == 0 {
                        for i in 0..count.min(4096) {
                            // `regoff_t` is 8 bytes wide.
                            let (a, b) = found
                                .get(i as usize)
                                .copied()
                                .flatten()
                                .map_or((-1, -1), |(a, b)| ((from + a as u64) as i64, (from + b as u64) as i64));
                            let _ = uc.mem_write(matches + i * 16, &a.to_le_bytes());
                            let _ = uc.mem_write(matches + i * 16 + 8, &b.to_le_bytes());
                        }
                    }
                    0
                }
            }
        }
        HleBuiltin::Regerror => {
            // size_t regerror(int errcode, const regex_t *preg, char *buf, size_t size)
            let text = crate::os::regex::message(x0 as u32).as_bytes();
            if x3 > 0 {
                let kept = text.len().min(x3 as usize - 1);
                let _ = uc.mem_write(x2, &[&text[..kept], &[0]].concat());
            }
            text.len() as u64 + 1
        }
        HleBuiltin::Regfree => {
            let guts = read_guest_u64(uc, x0 + 24);
            if guts != 0 {
                let (_, mem, _) = get_state(uc.get_data_mut());
                mem.hle_free(guts);
                mem.record_heap_free(guts, caller_pc);
                let _ = uc.mem_write(x0, &[0; 4]);
                let _ = uc.mem_write(x0 + 24, &[0; 8]);
            }
            0
        }
        HleBuiltin::Strtok | HleBuiltin::StrtokR => {
            // char *strtok(char *str, const char *delim)
            // char *strtok_r(char *str, const char *delim, char **saveptr)
            let is_r = matches!(builtin, HleBuiltin::StrtokR);
            let cur = if x0 != 0 {
                x0
            } else if is_r {
                if x2 != 0 {
                    read_guest_u64(uc, x2)
                } else {
                    0
                }
            } else {
                get_state(uc.get_data_mut()).0.strtok_cursor
            };
            if cur == 0 {
                0
            } else {
                let delim = read_guest_cstr_bytes(uc, x1, 256);
                let bytes = read_guest_cstr_bytes(uc, cur, 1024 * 1024);
                let mut i = 0usize;
                while i < bytes.len() && delim.contains(&bytes[i]) {
                    i += 1;
                }
                if i >= bytes.len() {
                    if is_r {
                        if x2 != 0 {
                            let _ = uc.mem_write(x2, &0u64.to_le_bytes());
                        }
                    } else {
                        get_state(uc.get_data_mut()).0.strtok_cursor = 0;
                    }
                    0
                } else {
                    let tok_start = cur + i as u64;
                    let mut j = i;
                    while j < bytes.len() && !delim.contains(&bytes[j]) {
                        j += 1;
                    }
                    let next_cur = if j < bytes.len() {
                        let _ = uc.mem_write(cur + j as u64, &[0u8]);
                        cur + (j + 1) as u64
                    } else {
                        0
                    };
                    if is_r {
                        if x2 != 0 {
                            let _ = uc.mem_write(x2, &next_cur.to_le_bytes());
                        }
                    } else {
                        get_state(uc.get_data_mut()).0.strtok_cursor = next_cur;
                    }
                    tok_start
                }
            }
        }
        HleBuiltin::Snprintf => {
            // int snprintf(char *str, size_t size, const char *format, ...)
            let max_sz = x1 as usize;
            let fmt = read_guest_cstr(uc, x2, 4096);
            let formatted = format_guest_printf(uc, &fmt, 3);
            if max_sz > 0 && x0 != 0 {
                let bytes = formatted.as_bytes();
                let copy_len = bytes.len().min(max_sz - 1);
                let mut out = Vec::with_capacity(copy_len + 1);
                out.extend_from_slice(&bytes[..copy_len]);
                out.push(0);
                let _ = uc.mem_write(x0, &out);
            }
            formatted.len() as u64
        }
        HleBuiltin::SnprintfChk => {
            // int __snprintf_chk(char *dst, size_t size, int flags, size_t destlen, const char *fmt, ...)
            let max_sz = x1 as usize;
            let fmt_ptr = uc.reg_read(RegisterARM64::X4).unwrap_or(0);
            let fmt = read_guest_cstr(uc, fmt_ptr, 4096);
            let formatted = format_guest_printf(uc, &fmt, 5);
            if max_sz > 0 && x0 != 0 {
                let bytes = formatted.as_bytes();
                let copy_len = bytes.len().min(max_sz - 1);
                let mut out = Vec::with_capacity(copy_len + 1);
                out.extend_from_slice(&bytes[..copy_len]);
                out.push(0);
                let _ = uc.mem_write(x0, &out);
            }
            formatted.len() as u64
        }
        HleBuiltin::Sprintf => {
            // int sprintf(char *str, const char *format, ...)
            let fmt = read_guest_cstr(uc, x1, 4096);
            let formatted = format_guest_printf(uc, &fmt, 2);
            if x0 != 0 {
                let mut out = formatted.as_bytes().to_vec();
                out.push(0);
                let _ = uc.mem_write(x0, &out);
            }
            formatted.len() as u64
        }
        HleBuiltin::SprintfChk => {
            // int __sprintf_chk(char *dst, int flags, size_t destlen, const char *fmt, ...)
            let fmt_ptr = uc.reg_read(RegisterARM64::X3).unwrap_or(0);
            let fmt = read_guest_cstr(uc, fmt_ptr, 4096);
            let formatted = format_guest_printf(uc, &fmt, 4);
            if x0 != 0 {
                let mut out = formatted.as_bytes().to_vec();
                out.push(0);
                let _ = uc.mem_write(x0, &out);
            }
            formatted.len() as u64
        }
        HleBuiltin::Asprintf => {
            // int asprintf(char **strp, const char *format, ...)
            let fmt = read_guest_cstr(uc, x1, 4096);
            let formatted = format_guest_printf(uc, &fmt, 2);
            let mut out = formatted.as_bytes().to_vec();
            out.push(0);
            let alloc_sz = out.len() as u64;
            let raw = {
                let (_, mem, _) = get_state(uc.get_data_mut());
                mem.alloc_heap(16 + alloc_sz).unwrap_or(0)
            };
            if raw != 0 {
                let _ = uc.mem_write(raw, &0x4845_4150_424C_4B31u64.to_le_bytes());
                let _ = uc.mem_write(raw + 8, &alloc_sz.to_le_bytes());
                let ptr = raw + 16;
                let _ = uc.mem_write(ptr, &out);
                if x0 != 0 {
                    let _ = uc.mem_write(x0, &ptr.to_le_bytes());
                }
                let (tramp, mem, _) = get_state(uc.get_data_mut());
                mem.record_heap_alloc(ptr, alloc_sz, caller_pc, "asprintf");
                tramp.push_hle_event(crate::tracer::HleOpEvent {
                    kind: crate::tracer::ExtKind::HleMalloc,
                    subop_or_byte: 0,
                    aux_subop: 0,
                    dst: ptr,
                    src: 0,
                    len: alloc_sz,
                    caller_pc,
                });
                formatted.len() as u64
            } else {
                (-1i64) as u64
            }
        }
        HleBuiltin::Vasprintf => {
            // int vasprintf(char **strp, const char *format, va_list ap)
            let fmt = read_guest_cstr(uc, x1, 4096);
            let formatted = format_guest_vprintf(uc, &fmt, x2);
            let mut out = formatted.as_bytes().to_vec();
            out.push(0);
            let alloc_sz = out.len() as u64;
            let raw = {
                let (_, mem, _) = get_state(uc.get_data_mut());
                mem.alloc_heap(16 + alloc_sz).unwrap_or(0)
            };
            if raw != 0 {
                let _ = uc.mem_write(raw, &0x4845_4150_424C_4B31u64.to_le_bytes());
                let _ = uc.mem_write(raw + 8, &alloc_sz.to_le_bytes());
                let ptr = raw + 16;
                let _ = uc.mem_write(ptr, &out);
                if x0 != 0 {
                    let _ = uc.mem_write(x0, &ptr.to_le_bytes());
                }
                let (tramp, mem, _) = get_state(uc.get_data_mut());
                mem.record_heap_alloc(ptr, alloc_sz, caller_pc, "vasprintf");
                tramp.push_hle_event(crate::tracer::HleOpEvent {
                    kind: crate::tracer::ExtKind::HleMalloc,
                    subop_or_byte: 0,
                    aux_subop: 0,
                    dst: ptr,
                    src: 0,
                    len: alloc_sz,
                    caller_pc,
                });
                formatted.len() as u64
            } else {
                (-1i64) as u64
            }
        }
        HleBuiltin::Vsnprintf => {
            // int vsnprintf(char *str, size_t size, const char *fmt, va_list ap)
            let max_sz = x1 as usize;
            let fmt = read_guest_cstr(uc, x2, 4096);
            let ap_ptr = uc.reg_read(RegisterARM64::X3).unwrap_or(0);
            let formatted = format_guest_vprintf(uc, &fmt, ap_ptr);
            if max_sz > 0 && x0 != 0 {
                let bytes = formatted.as_bytes();
                let copy_len = bytes.len().min(max_sz - 1);
                let mut out = Vec::with_capacity(copy_len + 1);
                out.extend_from_slice(&bytes[..copy_len]);
                out.push(0);
                let _ = uc.mem_write(x0, &out);
            }
            formatted.len() as u64
        }
        HleBuiltin::VsnprintfChk => {
            // int __vsnprintf_chk(char *dst, size_t size, int flags, size_t destlen, const char *fmt, va_list ap)
            let max_sz = x1 as usize;
            let fmt_ptr = uc.reg_read(RegisterARM64::X4).unwrap_or(0);
            let ap_ptr = uc.reg_read(RegisterARM64::X5).unwrap_or(0);
            let fmt = read_guest_cstr(uc, fmt_ptr, 4096);
            let formatted = format_guest_vprintf(uc, &fmt, ap_ptr);
            if max_sz > 0 && x0 != 0 {
                let bytes = formatted.as_bytes();
                let copy_len = bytes.len().min(max_sz - 1);
                let mut out = Vec::with_capacity(copy_len + 1);
                out.extend_from_slice(&bytes[..copy_len]);
                out.push(0);
                let _ = uc.mem_write(x0, &out);
            }
            formatted.len() as u64
        }
        HleBuiltin::Vsprintf => {
            // int vsprintf(char *dst, const char *fmt, va_list ap)
            let fmt = read_guest_cstr(uc, x1, 4096);
            let ap_ptr = uc.reg_read(RegisterARM64::X2).unwrap_or(0);
            let formatted = format_guest_vprintf(uc, &fmt, ap_ptr);
            if x0 != 0 {
                let mut out = formatted.as_bytes().to_vec();
                out.push(0);
                let _ = uc.mem_write(x0, &out);
            }
            formatted.len() as u64
        }
        HleBuiltin::VsprintfChk => {
            // int __vsprintf_chk(char *dst, int flags, size_t destlen, const char *fmt, va_list ap)
            let dest_len = x2 as usize;
            let fmt_ptr = uc.reg_read(RegisterARM64::X3).unwrap_or(0);
            let ap_ptr = uc.reg_read(RegisterARM64::X4).unwrap_or(0);
            let fmt = read_guest_cstr(uc, fmt_ptr, 4096);
            let formatted = format_guest_vprintf(uc, &fmt, ap_ptr);
            if x0 != 0 && dest_len > 0 {
                let bytes = formatted.as_bytes();
                let copy_len = bytes.len().min(dest_len - 1);
                let mut out = Vec::with_capacity(copy_len + 1);
                out.extend_from_slice(&bytes[..copy_len]);
                out.push(0);
                let _ = uc.mem_write(x0, &out);
            }
            formatted.len() as u64
        }
        HleBuiltin::Strerror => {
            let msg_addr = {
                let (table, _, _) = get_state(uc.get_data_mut());
                table.errno_addr + 8
            };
            let msg = format!("errno {}\0", x0 as i32);
            let _ = uc.mem_write(msg_addr, msg.as_bytes());
            msg_addr
        }
        HleBuiltin::Open => {
            // open(path, flags, mode); bionic adds O_LARGEFILE.
            let args = [(-100i64) as u64, x0, x1 | 0o400000, x2, 0, 0];
            libc_syscall(uc, get_state, crate::os::syscall::SYS_OPENAT, args)
        }
        HleBuiltin::Close => libc_syscall(uc, get_state, sys::SYS_CLOSE, [x0, 0, 0, 0, 0, 0]),
        HleBuiltin::Lseek => libc_syscall(uc, get_state, sys::SYS_LSEEK, [x0, x1, x2, 0, 0, 0]),
        HleBuiltin::Fstat => {
            libc_syscall(uc, get_state, crate::os::syscall::SYS_FSTAT, [x0, x1, 0, 0, 0, 0])
        }
        builtin @ (HleBuiltin::Stat | HleBuiltin::Lstat) => {
            let flags = if matches!(builtin, HleBuiltin::Stat) { 0 } else { 0x100 }; // AT_SYMLINK_NOFOLLOW
            libc_syscall(uc, get_state, crate::os::syscall::SYS_NEWFSTATAT, [(-100i64) as u64, x0, x1, flags, 0, 0])
        }
        HleBuiltin::Ftruncate => libc_syscall(uc, get_state, sys::SYS_FTRUNCATE, [x0, x1, 0, 0, 0, 0]),
        HleBuiltin::Access => {
            libc_syscall(uc, get_state, crate::os::syscall::SYS_FACCESSAT, [(-100i64) as u64, x0, x1, 0, 0, 0])
        }
        HleBuiltin::Faccessat => {
            // int faccessat(int dirfd, const char *pathname, int mode, int flags)
            let dirfd = x0 as i32;
            let mode = x2 as u32;
            let flags = x3 as u32;
            let mut probe = [0u8; 1];
            let valid_ptr = x1 != 0 && uc.mem_read(x1, &mut probe).is_ok();
            let raw_path = if valid_ptr {
                read_guest_cstr(uc, x1, 1024)
            } else {
                String::new()
            };
            let (errno_addr, res) = {
                let (table, mem, vfs) = get_state(uc.get_data_mut());
                let r = if !valid_ptr {
                    -14 // -EFAULT
                } else {
                    vfs.faccessat(dirfd, &raw_path, mode, flags, mem)
                };
                (table.errno_addr, r)
            };
            c_errno_ret(uc, errno_addr, res)
        }
        HleBuiltin::Getenv => {
            // char *getenv(const char *name) — 从 Guest 内存 `*environ` 数组按原始字节检索 `<name>=<value>` 并返回指向 `<value>` 的指针
            let name = if x0 == 0 {
                Vec::new()
            } else {
                read_guest_cstr_bytes(uc, x0, 256)
            };
            if name.is_empty() || name.contains(&b'=') {
                0
            } else {
                let env_var_addr = lookup_or_init_data_symbol(uc, get_state, "environ");
                let mut found = 0u64;
                if let Some(var_addr) = env_var_addr {
                    let envp = read_guest_u64(uc, var_addr);
                    if envp != 0 {
                        for idx in 0..256u64 {
                            let entry_ptr = read_guest_u64(uc, envp.wrapping_add(idx * 8));
                            if entry_ptr == 0 {
                                break;
                            }
                            let entry_bytes = read_guest_cstr_bytes(uc, entry_ptr, 1024);
                            if entry_bytes.len() > name.len()
                                && entry_bytes[..name.len()] == name[..]
                                && entry_bytes[name.len()] == b'='
                            {
                                found = entry_ptr.wrapping_add((name.len() + 1) as u64);
                                break;
                            }
                        }
                    }
                }
                found
            }
        }
        HleBuiltin::Setenv => {
            // int setenv(const char *name, const char *value, int overwrite)
            let name = if x0 == 0 {
                Vec::new()
            } else {
                read_guest_cstr_bytes(uc, x0, 256)
            };
            let errno_addr = get_state(uc.get_data_mut()).0.errno_addr;
            if name.is_empty() || name.contains(&b'=') {
                c_errno_ret(uc, errno_addr, -22) // EINVAL
            } else {
                let value = if x1 == 0 {
                    Vec::new()
                } else {
                    read_guest_cstr_bytes(uc, x1, 4096)
                };
                let overwrite = (x2 as i32) != 0;
                if let Some(var_addr) = lookup_or_init_data_symbol(uc, get_state, "environ") {
                    let envp = read_guest_u64(uc, var_addr);
                    let mut entries = Vec::new();
                    let mut existing_idx = None;
                    if envp != 0 {
                        for idx in 0..1024u64 {
                            let entry_ptr = read_guest_u64(uc, envp.wrapping_add(idx * 8));
                            if entry_ptr == 0 {
                                break;
                            }
                            if existing_idx.is_none() {
                                let eb = read_guest_cstr_bytes(uc, entry_ptr, 1024);
                                if eb.len() > name.len()
                                    && eb[..name.len()] == name[..]
                                    && eb[name.len()] == b'='
                                {
                                    existing_idx = Some(idx as usize);
                                }
                            }
                            entries.push(entry_ptr);
                        }
                    }
                    if existing_idx.is_some() && !overwrite {
                        0
                    } else {
                        let mut kv = Vec::with_capacity(name.len() + 1 + value.len() + 1);
                        kv.extend_from_slice(&name);
                        kv.push(b'=');
                        kv.extend_from_slice(&value);
                        kv.push(0);
                        let kv_ptr = get_state(uc.get_data_mut())
                            .1
                            .alloc_heap(kv.len() as u64)
                            .ok();
                        if let Some(ptr) = kv_ptr {
                            let _ = uc.mem_write(ptr, &kv);
                            if let Some(idx) = existing_idx {
                                let _ = uc.mem_write(
                                    envp.wrapping_add((idx as u64) * 8),
                                    &ptr.to_le_bytes(),
                                );
                                0
                            } else {
                                entries.push(ptr);
                                let new_sz = ((entries.len() + 1) as u64) * 8;
                                if let Ok(new_envp) =
                                    get_state(uc.get_data_mut()).1.alloc_heap(new_sz)
                                {
                                    for (i, p) in entries.iter().enumerate() {
                                        let _ = uc.mem_write(
                                            new_envp.wrapping_add((i as u64) * 8),
                                            &p.to_le_bytes(),
                                        );
                                    }
                                    let _ = uc.mem_write(
                                        new_envp.wrapping_add((entries.len() as u64) * 8),
                                        &0u64.to_le_bytes(),
                                    );
                                    let _ = uc.mem_write(var_addr, &new_envp.to_le_bytes());
                                    0
                                } else {
                                    c_errno_ret(uc, errno_addr, -12) // ENOMEM
                                }
                            }
                        } else {
                            c_errno_ret(uc, errno_addr, -12) // ENOMEM
                        }
                    }
                } else {
                    c_errno_ret(uc, errno_addr, -12)
                }
            }
        }
        HleBuiltin::Unsetenv => {
            // int unsetenv(const char *name)
            let name = if x0 == 0 {
                Vec::new()
            } else {
                read_guest_cstr_bytes(uc, x0, 256)
            };
            let errno_addr = get_state(uc.get_data_mut()).0.errno_addr;
            if name.is_empty() || name.contains(&b'=') {
                c_errno_ret(uc, errno_addr, -22) // EINVAL
            } else {
                if let Some(var_addr) = lookup_or_init_data_symbol(uc, get_state, "environ") {
                    let envp = read_guest_u64(uc, var_addr);
                    if envp != 0 {
                        let mut kept = Vec::new();
                        for idx in 0..1024u64 {
                            let entry_ptr = read_guest_u64(uc, envp.wrapping_add(idx * 8));
                            if entry_ptr == 0 {
                                break;
                            }
                            let eb = read_guest_cstr_bytes(uc, entry_ptr, 1024);
                            let matches_name = eb.len() > name.len()
                                && eb[..name.len()] == name[..]
                                && eb[name.len()] == b'=';
                            if !matches_name {
                                kept.push(entry_ptr);
                            }
                        }
                        for (i, p) in kept.iter().enumerate() {
                            let _ = uc.mem_write(envp.wrapping_add((i as u64) * 8), &p.to_le_bytes());
                        }
                        let _ = uc.mem_write(
                            envp.wrapping_add((kept.len() as u64) * 8),
                            &0u64.to_le_bytes(),
                        );
                    }
                }
                0
            }
        }
        HleBuiltin::Mkdir => {
            libc_syscall(uc, get_state, crate::os::syscall::SYS_MKDIRAT, [(-100i64) as u64, x0, x1, 0, 0, 0])
        }
        HleBuiltin::Chmod => {
            libc_syscall(uc, get_state, sys::SYS_FCHMODAT, [AT_FDCWD, x0, x1, 0, 0, 0])
        }
        HleBuiltin::Chown | HleBuiltin::Fchown | HleBuiltin::Alarm => 0,
        HleBuiltin::Unlink => {
            libc_syscall(uc, get_state, crate::os::syscall::SYS_UNLINKAT, [(-100i64) as u64, x0, 0, 0, 0, 0])
        }
        HleBuiltin::Rename => {
            libc_syscall(uc, get_state, crate::os::syscall::SYS_RENAMEAT, [(-100i64) as u64, x0, (-100i64) as u64, x1, 0, 0])
        }
        HleBuiltin::Readlink => {
            libc_syscall(uc, get_state, sys::SYS_READLINKAT, [AT_FDCWD, x0, x1, x2, 0, 0])
        }
        HleBuiltin::Readlinkat => libc_syscall(uc, get_state, sys::SYS_READLINKAT, [x0, x1, x2, x3, 0, 0]),
        HleBuiltin::Realpath => {
            // char *realpath(const char *path, char *resolved_path)
            let errno_addr = get_state(uc.get_data_mut()).0.errno_addr;
            if x0 == 0 {
                if errno_addr != 0 {
                    let _ = uc.mem_write(errno_addr, &22i32.to_le_bytes()); // EINVAL
                }
                0
            } else {
                let raw = read_guest_cstr(uc, x0, 1024);
                let resolved_res = {
                    let (_, _, vfs) = get_state(uc.get_data_mut());
                    vfs.realpath(&raw)
                };
                match resolved_res {
                    Ok(path) => {
                        let mut bytes = path.into_bytes();
                        bytes.push(0);
                        if x1 != 0 {
                            if uc.mem_write(x1, &bytes).is_ok() {
                                x1
                            } else {
                                if errno_addr != 0 {
                                    let _ = uc.mem_write(errno_addr, &14i32.to_le_bytes());
                                }
                                0
                            }
                        } else {
                            let alloc_sz = bytes.len() as u64;
                            let raw_alloc = {
                                let (_, mem, _) = get_state(uc.get_data_mut());
                                mem.alloc_heap(16 + alloc_sz).unwrap_or(0)
                            };
                            if raw_alloc != 0 {
                                let _ = uc.mem_write(
                                    raw_alloc,
                                    &0x4845_4150_424C_4B31u64.to_le_bytes(),
                                );
                                let _ = uc.mem_write(raw_alloc + 8, &alloc_sz.to_le_bytes());
                                let ptr = raw_alloc + 16;
                                let _ = uc.mem_write(ptr, &bytes);
                                get_state(uc.get_data_mut()).1.record_heap_alloc(
                                    ptr,
                                    alloc_sz,
                                    caller_pc,
                                    "realpath",
                                );
                                ptr
                            } else {
                                if errno_addr != 0 {
                                    let _ = uc.mem_write(errno_addr, &12i32.to_le_bytes());
                                }
                                0
                            }
                        }
                    }
                    Err(e) => {
                        if errno_addr != 0 {
                            let _ = uc.mem_write(errno_addr, &((-e) as i32).to_le_bytes());
                        }
                        0
                    }
                }
            }
        }
        HleBuiltin::Getcwd => {
            // char *getcwd(char *buf, size_t size)
            let errno_addr = get_state(uc.get_data_mut()).0.errno_addr;
            let cwd = b"/\0";
            if x0 == 0 {
                let alloc_sz = (x1 as usize).max(cwd.len()) as u64;
                let raw_alloc = match alloc_sz.checked_add(16) {
                    Some(total) => get_state(uc.get_data_mut())
                        .1
                        .alloc_heap(total)
                        .unwrap_or(0),
                    None => 0,
                };
                if raw_alloc != 0 {
                    let _ = uc.mem_write(raw_alloc, &0x4845_4150_424C_4B31u64.to_le_bytes());
                    let _ = uc.mem_write(raw_alloc + 8, &alloc_sz.to_le_bytes());
                    let ptr = raw_alloc + 16;
                    let _ = uc.mem_write(ptr, cwd);
                    get_state(uc.get_data_mut()).1.record_heap_alloc(
                        ptr,
                        alloc_sz,
                        caller_pc,
                        "getcwd",
                    );
                    ptr
                } else {
                    if errno_addr != 0 {
                        let _ = uc.mem_write(errno_addr, &12i32.to_le_bytes());
                    }
                    0
                }
            } else if (x1 as usize) < cwd.len() {
                if errno_addr != 0 {
                    let _ = uc.mem_write(errno_addr, &34i32.to_le_bytes()); // ERANGE
                }
                0
            } else if uc.mem_write(x0, cwd).is_ok() {
                x0
            } else {
                if errno_addr != 0 {
                    let _ = uc.mem_write(errno_addr, &14i32.to_le_bytes()); // EFAULT
                }
                0
            }
        }
        HleBuiltin::Uname => libc_syscall(uc, get_state, sys::SYS_UNAME, [x0, 0, 0, 0, 0, 0]),
        HleBuiltin::Getrandom => {
            // ssize_t getrandom(void *buf, size_t buflen, unsigned int flags)
            let errno_addr = get_state(uc.get_data_mut()).0.errno_addr;
            let len = (x1 as usize).min(1024 * 1024);
            let mut buf = vec![0u8; len];
            {
                let (tramp, _, vfs) = get_state(uc.get_data_mut());
                vfs.fill_random(&mut buf);
                if x0 != 0 && !buf.is_empty() {
                    let mut f8 = [0u8; 8];
                    let n = buf.len().min(8);
                    f8[..n].copy_from_slice(&buf[..n]);
                    tramp.push_hle_event(crate::tracer::HleOpEvent {
                        kind: crate::tracer::ExtKind::HleSource,
                        subop_or_byte: 4,
                        aux_subop: 0,
                        dst: x0,
                        src: u64::from_le_bytes(f8),
                        len: buf.len() as u64,
                        caller_pc,
                    });
                }
            }
            if !buf.is_empty() && (x0 == 0 || uc.mem_write(x0, &buf).is_err()) {
                c_errno_ret(uc, errno_addr, -14)
            } else {
                len as u64
            }
        }
        HleBuiltin::Statfs => libc_syscall(uc, get_state, sys::SYS_STATFS, [x0, x1, 0, 0, 0, 0]),
        HleBuiltin::Fstatfs => libc_syscall(uc, get_state, sys::SYS_FSTATFS, [x0, x1, 0, 0, 0, 0]),
        HleBuiltin::Dup => libc_syscall(uc, get_state, sys::SYS_DUP, [x0, 0, 0, 0, 0, 0]),
        HleBuiltin::Dup2 => {
            let (errno_addr, res) = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                (table.errno_addr, vfs.dup_fd(x0 as i32, Some(x1 as i32)))
            };
            c_errno_ret(uc, errno_addr, res)
        }
        HleBuiltin::MemfdCreate => libc_syscall(uc, get_state, sys::SYS_MEMFD_CREATE, [x0, x1, 0, 0, 0, 0]),
        HleBuiltin::ClearCache => {
            // void __clear_cache(void *begin, void *end) / int cacheflush(void *start, void *end, int flags)
            if x1 > x0 {
                let _ = uc.flush_cache(x0, x1);
            }
            0
        }
        HleBuiltin::Atoi => {
            let s = read_guest_cstr(uc, x0, 64);
            parse_c_i64(&s) as i32 as i64 as u64
        }
        HleBuiltin::Atol => {
            let s = read_guest_cstr(uc, x0, 128);
            parse_c_i64(&s) as u64
        }
        HleBuiltin::Sscanf => {
            // int sscanf(const char *str, const char *format, ...)
            let input = read_guest_cstr_bytes(uc, x0, 4096);
            let fmt = read_guest_cstr(uc, x1, 1024);
            run_guest_sscanf(uc, &input, &fmt) as i64 as u64
        }
        HleBuiltin::Strtol | HleBuiltin::Strtoul => {
            let is_signed = matches!(builtin, HleBuiltin::Strtol);
            let bytes = read_guest_cstr_bytes(uc, x0, 512);
            let (val, end_off, errno_opt) = parse_c_int_prefix(&bytes, x2 as i32, is_signed);
            if let Some(err) = errno_opt {
                let eaddr = get_state(uc.get_data_mut()).0.errno_addr;
                if eaddr != 0 {
                    let _ = uc.mem_write(eaddr, &err.to_le_bytes());
                }
            }
            if x1 != 0 {
                let end_ptr = x0.wrapping_add(end_off as u64);
                let _ = uc.mem_write(x1, &end_ptr.to_le_bytes());
            }
            val
        }
        HleBuiltin::Strtod | HleBuiltin::Strtof => {
            let is_f32 = matches!(builtin, HleBuiltin::Strtof);
            let bytes = read_guest_cstr_bytes(uc, x0, 512);
            let (val, end_off) = parse_c_float_prefix(&bytes);
            if x1 != 0 {
                let end_ptr = x0.wrapping_add(end_off as u64);
                let _ = uc.mem_write(x1, &end_ptr.to_le_bytes());
            }
            if is_f32 {
                let f = val as f32;
                let _ = uc.reg_write(RegisterARM64::S0, u64::from(f.to_bits()));
                u64::from(f.to_bits())
            } else {
                let bits = val.to_bits();
                let _ = uc.reg_write(RegisterARM64::D0, bits);
                bits
            }
        }
        HleBuiltin::SystemPropertyGet => {
            let key = read_guest_cstr(uc, x0, 256);
            let val = {
                let (_, _, vfs) = get_state(uc.get_data_mut());
                vfs.get_property(&key).unwrap_or("").to_string()
            };
            let mut bytes = val.as_bytes().to_vec();
            bytes.push(0);
            let _ = uc.mem_write(x1, &bytes);
            val.len() as u64
        }
        HleBuiltin::AndroidLogPrint => {
            let tag = read_guest_cstr(uc, x1, 128);
            let fmt = read_guest_cstr(uc, x2, 512);
            let (_, _, vfs) = get_state(uc.get_data_mut());
            vfs.breadcrumbs()
                .push(format!("[android_log/{tag}] {fmt}"));
            tracing::info!(target: "runidbg::hle", tag = %tag, "{fmt}");
            fmt.len() as u64
        }
        HleBuiltin::Errno => {
            let (table, _, _) = get_state(uc.get_data_mut());
            table.errno_addr
        }
        HleBuiltin::JniGetCreatedJavaVms => {
            // jint JNI_GetCreatedJavaVMs(JavaVM** vms, jsize size, jsize* count)
            if x2 != 0 {
                let _ = uc.mem_write(x2, &1i32.to_le_bytes());
            }
            if x1 as i32 > 0 {
                let _ = uc.mem_write(x0, &layout::JNI_VM_BASE.to_le_bytes());
            }
            0
        }
        HleBuiltin::AndroidRuntimeGetJavaVm => layout::JNI_VM_BASE,
        HleBuiltin::AndroidRuntimeGetJniEnv => layout::JNI_ENV_BASE,
        HleBuiltin::Getauxval => {
            let (table, _, vfs) = get_state(uc.get_data_mut());
            let errno_addr = table.errno_addr;
            match vfs.auxv().iter().find(|(kind, _)| *kind == x0) {
                Some(&(_, value)) => value,
                None => {
                    vfs.diag().record_missing_auxv(x0);
                    let _ = uc.mem_write(errno_addr, &2i32.to_le_bytes()); // ENOENT
                    0
                }
            }
        }
        HleBuiltin::Getpagesize => PAGE_SIZE,
        HleBuiltin::Sysconf => {
            let (table, _, vfs) = get_state(uc.get_data_mut());
            let errno_addr = table.errno_addr;
            match crate::os::sysconf::sysconf(vfs, x0 as i32) {
                Some(v) => v as u64,
                None => c_errno_ret(uc, errno_addr, crate::os::vfs::EINVAL),
            }
        }
        // get_nprocs, get_nprocs_conf, get_phys_pages, get_avphys_pages
        HleBuiltin::SysconfValue(name) => {
            crate::os::sysconf::sysconf(get_state(uc.get_data_mut()).2, name).unwrap_or(0) as u64
        }
        HleBuiltin::Crc32 => {
            // uLong crc32(uLong crc, const Bytef *buf, uInt len)
            if x1 == 0 {
                0
            } else {
                let len = (x2 as u32 as usize).min(16 * 1024 * 1024);
                let mut buf = vec![0u8; len];
                if len > 0 && uc.mem_read(x1, &mut buf).is_ok() {
                    zlib_crc32(x0 as u32, &buf) as u64
                } else {
                    x0 as u32 as u64
                }
            }
        }
        HleBuiltin::Arc4Random => {
            let (tramp, _, vfs) = get_state(uc.get_data_mut());
            let mut b = [0u8; 4];
            vfs.fill_random(&mut b);
            let val = u32::from_le_bytes(b) as u64;
            tramp.push_hle_event(crate::tracer::HleOpEvent {
                kind: crate::tracer::ExtKind::HleSource,
                subop_or_byte: 1, // arc4random
                aux_subop: 0,
                dst: 0,
                src: val,
                len: 4,
                caller_pc,
            });
            val
        }
        HleBuiltin::Rand => {
            let (tramp, _, vfs) = get_state(uc.get_data_mut());
            if !tramp.rand_stub_warned {
                tramp.rand_stub_warned = true;
                tracing::warn!(
                    target: "runidbg::hle",
                    "rand()/random() 当前使用独立确定性 PRNG 桩实现（xorshift64，与 /dev/urandom 隔离，非真 glibc TYPE_3 状态机）；如需特定序列请用 emu.hook.importReplace(\"rand\", ...) 替换"
                );
            }
            let val = vfs.next_libc_rand() as u64;
            tramp.push_hle_event(crate::tracer::HleOpEvent {
                kind: crate::tracer::ExtKind::HleSource,
                subop_or_byte: 0, // rand
                aux_subop: 0,
                dst: 0,
                src: val,
                len: 4,
                caller_pc,
            });
            val
        }
        HleBuiltin::Srand => {
            let (tramp, _, vfs) = get_state(uc.get_data_mut());
            if !tramp.rand_stub_warned {
                tramp.rand_stub_warned = true;
                tracing::warn!(
                    target: "runidbg::hle",
                    "srand()/srandom() 当前作用于独立确定性 PRNG 桩实现（xorshift64，与 /dev/urandom 隔离，非真 glibc TYPE_3 状态机）；如需特定序列请用 emu.hook.importReplace(\"rand\", ...) 替换"
                );
            }
            let seed = (x0 as u32) as u64;
            vfs.seed_libc_rand(seed);
            let caller_pc = uc.reg_read(RegisterARM64::LR).unwrap_or(0);
            let (tramp, _, _) = get_state(uc.get_data_mut());
            tramp.push_hle_event(crate::tracer::HleOpEvent {
                kind: crate::tracer::ExtKind::HleSource,
                subop_or_byte: 7, // srand
                aux_subop: 0,
                dst: 0,
                src: seed,
                len: 4,
                caller_pc,
            });
            0
        }
        HleBuiltin::Arc4RandomBuf => {
            let len = (x1 as usize).min(1024 * 1024);
            let mut buf = vec![0u8; len];
            let first8 = {
                let (tramp, _, vfs) = get_state(uc.get_data_mut());
                vfs.fill_random(&mut buf);
                let mut f8 = [0u8; 8];
                let n = buf.len().min(8);
                f8[..n].copy_from_slice(&buf[..n]);
                let f8_val = u64::from_le_bytes(f8);
                if x0 != 0 && !buf.is_empty() {
                    tramp.push_hle_event(crate::tracer::HleOpEvent {
                        kind: crate::tracer::ExtKind::HleSource,
                        subop_or_byte: 4, // getrandom/arc4random_buf
                        aux_subop: 0,
                        dst: x0,
                        src: f8_val,
                        len: buf.len() as u64,
                        caller_pc,
                    });
                }
                f8_val
            };
            let _ = first8;
            if x0 != 0 && !buf.is_empty() {
                let _ = uc.mem_write(x0, &buf);
            }
            0
        }
        HleBuiltin::Getpid => libc_syscall(uc, get_state, sys::SYS_GETPID, [x0, x1, x2, x3, x4, x5]),
        HleBuiltin::Getppid => libc_syscall(uc, get_state, sys::SYS_GETPPID, [x0, x1, x2, x3, x4, x5]),
        HleBuiltin::Gettid => libc_syscall(uc, get_state, sys::SYS_GETTID, [x0, x1, x2, x3, x4, x5]),
        HleBuiltin::PthreadSelf => {
            let handle = pthread::current(uc);
            if handle == pthread::MAIN {
                // The host may have given the process another id since.
                let pid = get_state(uc.get_data_mut()).2.pid;
                pthread::name_main_thread(uc, pid);
            }
            handle
        }
        HleBuiltin::SchedCpucount => {
            let mut set = vec![0u8; (x0 as usize).min(4096)];
            let _ = uc.mem_read(x1, &mut set);
            set.iter().map(|b| u64::from(b.count_ones())).sum()
        }
        HleBuiltin::Sys(nr) => libc_syscall(uc, get_state, nr, [x0, x1, x2, x3, x4, x5]),
        HleBuiltin::SysWith(nr, [a, b]) => libc_syscall(uc, get_state, nr, [a, b, 0, 0, 0, 0]),
        HleBuiltin::Getpriority => {
            // The kernel gives 20 - nice, so that no value looks like an error.
            match run_syscall(uc, get_state, sys::SYS_GETPRIORITY, [x0, x1, 0, 0, 0, 0]) {
                u64::MAX => u64::MAX,
                v => (20 - v as i64) as u64,
            }
        }
        HleBuiltin::SchedGetaffinity => {
            let r = run_syscall(uc, get_state, sys::SYS_SCHED_GETAFFINITY, [x0, x1, x2, 0, 0, 0]);
            if r == u64::MAX {
                r
            } else {
                // The kernel writes its own mask only; bionic clears the rest.
                let rest = vec![0u8; (x1 as usize).saturating_sub(r as usize).min(4096)];
                let _ = uc.mem_write(x2 + r, &rest);
                0
            }
        }
        HleBuiltin::SchedGetcpu => get_state(uc.get_data_mut()).2.current_cpu().into(),
        HleBuiltin::Raise => {
            let (_, _, vfs) = get_state(uc.get_data_mut());
            let args = [vfs.pid.into(), vfs.tid.into(), x0, 0, 0, 0];
            libc_syscall(uc, get_state, sys::SYS_TGKILL, args)
        }
        HleBuiltin::Killpg => {
            let args = [(x0 as i32).wrapping_neg() as u64, x1, 0, 0, 0, 0];
            libc_syscall(uc, get_state, sys::SYS_KILL, args)
        }
        HleBuiltin::Clock => {
            let ns = get_state(uc.get_data_mut()).2.current_clock_ns_for_id(2).unwrap_or(0);
            ns / 1000 // CLOCKS_PER_SEC is 1,000,000
        }
        HleBuiltin::Getuid => libc_syscall(uc, get_state, sys::SYS_GETUID, [x0, x1, x2, x3, x4, x5]),
        HleBuiltin::Time => {
            let (errno_addr, sec) = {
                let (tramp, _, vfs) = get_state(uc.get_data_mut());
                let ns = vfs.current_clock_ns_for_id(0).unwrap_or(vfs.mono_clock_ns);
                (tramp.errno_addr, ns / 1_000_000_000)
            };
            if x0 != 0 && uc.mem_write(x0, &(sec as i64).to_le_bytes()).is_err() {
                c_errno_ret(uc, errno_addr, -14)
            } else {
                get_state(uc.get_data_mut()).0.push_hle_event(crate::tracer::HleOpEvent {
                    kind: crate::tracer::ExtKind::HleSource,
                    subop_or_byte: 3, // time
                    aux_subop: 0,
                    dst: x0,
                    src: sec,
                    len: if x0 != 0 { 8 } else { 0 },
                    caller_pc,
                });
                sec
            }
        }
        HleBuiltin::ClockGettime => {
            // int clock_gettime(clockid_t clk_id, struct timespec *tp)
            let clk_id = x0 as i32;
            let (errno_addr, clk_valid) = {
                let (tramp, _, vfs) = get_state(uc.get_data_mut());
                (tramp.errno_addr, vfs.clock_resolution_ns(clk_id))
            };
            match clk_valid {
                Err(e) => c_errno_ret(uc, errno_addr, e),
                Ok(_) if x1 == 0 => c_errno_ret(uc, errno_addr, -14),
                Ok(_) => {
                    let ns_res = get_state(uc.get_data_mut()).2.current_clock_ns_for_id(clk_id);
                    match ns_res {
                        Ok(ns) => {
                            let sec = (ns / 1_000_000_000) as i64;
                            let nsec = (ns % 1_000_000_000) as i64;
                            let mut buf = [0u8; 16];
                            buf[0..8].copy_from_slice(&sec.to_le_bytes());
                            buf[8..16].copy_from_slice(&nsec.to_le_bytes());
                            if uc.mem_write(x1, &buf).is_err() {
                                c_errno_ret(uc, errno_addr, -14)
                            } else {
                                get_state(uc.get_data_mut()).0.push_hle_event(
                                    crate::tracer::HleOpEvent {
                                        kind: crate::tracer::ExtKind::HleSource,
                                        subop_or_byte: 6, // clock_gettime
                                        aux_subop: 0,
                                        dst: x1,
                                        src: ns / 1_000_000_000,
                                        len: 16,
                                        caller_pc,
                                    },
                                );
                                0
                            }
                        }
                        Err(e) => c_errno_ret(uc, errno_addr, e),
                    }
                }
            }
        }
        HleBuiltin::ClockGetres => {
            // int clock_getres(clockid_t clk_id, struct timespec *res)
            let clk_id = x0 as i32;
            let (errno_addr, res_ns) = {
                let (tramp, _, vfs) = get_state(uc.get_data_mut());
                (tramp.errno_addr, vfs.clock_resolution_ns(clk_id))
            };
            match res_ns {
                Ok(ns) => {
                    if x1 != 0 {
                        let mut buf = [0u8; 16];
                        buf[0..8].copy_from_slice(&0i64.to_le_bytes());
                        buf[8..16].copy_from_slice(&(ns as i64).to_le_bytes());
                        if uc.mem_write(x1, &buf).is_err() {
                            c_errno_ret(uc, errno_addr, -14)
                        } else {
                            0
                        }
                    } else {
                        0
                    }
                }
                Err(e) => c_errno_ret(uc, errno_addr, e),
            }
        }
        HleBuiltin::ClockNanosleep => {
            // int clock_nanosleep(clockid_t clk_id, int flags, const struct timespec *req, struct timespec *rem)
            // 注意 POSIX clock_nanosleep 直接返回正数错误码而非设置 errno；先按 Linux 顺序校验 clk_id 再读取 req
            let clk_id = x0 as i32;
            let flags = x1 as u32;
            let req_addr = x2;
            let rem_addr = x3;
            let clk_check = get_state(uc.get_data_mut())
                .2
                .validate_clock_nanosleep_id(clk_id);
            if let Err(e) = clk_check {
                (-e) as u64
            } else {
                let mut ts = [0u8; 16];
                if req_addr == 0 || uc.mem_read(req_addr, &mut ts).is_err() {
                    14 // EFAULT
                } else {
                    let sec = i64::from_le_bytes(ts[0..8].try_into().unwrap_or([0; 8]));
                    let nsec = i64::from_le_bytes(ts[8..16].try_into().unwrap_or([0; 8]));
                    if sec < 0 || !(0..1_000_000_000).contains(&nsec) {
                        22 // EINVAL
                    } else {
                        let req_ns = (sec as u64)
                            .saturating_mul(1_000_000_000)
                            .saturating_add(nsec as u64);
                        let abs_time = (flags & 1) != 0;
                        let res = get_state(uc.get_data_mut())
                            .2
                            .clock_nanosleep(clk_id, abs_time, req_ns);
                        match res {
                            Err(e) => (-e) as u64,
                            Ok(()) => {
                                if !abs_time && rem_addr != 0 && rem_addr != req_addr {
                                    let _ = uc.mem_write(rem_addr, &[0u8; 16]);
                                }
                                0
                            }
                        }
                    }
                }
            }
        }
        HleBuiltin::TimespecGet => {
            // int timespec_get(struct timespec *ts, int base) — C11 TIME_UTC == 1
            let base = x1 as i32;
            if base != 1 || x0 == 0 {
                0
            } else {
                let ns = {
                    let (_, _, vfs) = get_state(uc.get_data_mut());
                    vfs.current_clock_ns_for_id(0).unwrap_or(vfs.mono_clock_ns)
                };
                let sec = (ns / 1_000_000_000) as i64;
                let nsec = (ns % 1_000_000_000) as i64;
                let mut buf = [0u8; 16];
                buf[0..8].copy_from_slice(&sec.to_le_bytes());
                buf[8..16].copy_from_slice(&nsec.to_le_bytes());
                if uc.mem_write(x0, &buf).is_err() {
                    0
                } else {
                    get_state(uc.get_data_mut()).0.push_hle_event(crate::tracer::HleOpEvent {
                        kind: crate::tracer::ExtKind::HleSource,
                        subop_or_byte: 6, // clock_gettime
                        aux_subop: 0,
                        dst: x0,
                        src: ns / 1_000_000_000,
                        len: 16,
                        caller_pc,
                    });
                    base as u64
                }
            }
        }
        HleBuiltin::Gettimeofday => {
            // int gettimeofday(struct timeval *tv, struct timezone *tz)
            let (errno_addr, ns) = {
                let (tramp, _, vfs) = get_state(uc.get_data_mut());
                (
                    tramp.errno_addr,
                    vfs.current_clock_ns_for_id(0).unwrap_or(vfs.mono_clock_ns),
                )
            };
            let mut fault = false;
            if x0 != 0 {
                let sec = (ns / 1_000_000_000) as i64;
                let usec = ((ns % 1_000_000_000) / 1_000) as i64;
                let mut buf = [0u8; 16];
                buf[0..8].copy_from_slice(&sec.to_le_bytes());
                buf[8..16].copy_from_slice(&usec.to_le_bytes());
                if uc.mem_write(x0, &buf).is_err() {
                    fault = true;
                }
            }
            if !fault && x1 != 0 && uc.mem_write(x1, &[0u8; 8]).is_err() {
                fault = true;
            }
            if fault {
                c_errno_ret(uc, errno_addr, -14)
            } else {
                if x0 != 0 {
                    get_state(uc.get_data_mut()).0.push_hle_event(crate::tracer::HleOpEvent {
                        kind: crate::tracer::ExtKind::HleSource,
                        subop_or_byte: 5, // gettimeofday
                        aux_subop: 0,
                        dst: x0,
                        src: ns / 1_000_000_000,
                        len: 16,
                        caller_pc,
                    });
                }
                0
            }
        }
        ref which @ (HleBuiltin::LocaltimeR
        | HleBuiltin::GmtimeR
        | HleBuiltin::Localtime
        | HleBuiltin::Gmtime) => {
            let errno_addr = get_state(uc.get_data_mut()).0.errno_addr;
            let local = matches!(which, HleBuiltin::LocaltimeR | HleBuiltin::Localtime);
            // Without `_r` the result lies in a buffer of libc.
            let out = match which {
                HleBuiltin::LocaltimeR | HleBuiltin::GmtimeR => x1,
                _ => static_buffer(uc, get_state, "struct tm", 56),
            };
            let mut t = [0u8; 8];
            let fields = if out == 0 || x0 == 0 || uc.mem_read(x0, &mut t).is_err() {
                Err(sys::EFAULT)
            } else {
                let utc = i64::from_le_bytes(t);
                let zone = if local { guest_zone(uc, get_state) } else { crate::os::tz::Zone::named("UTC") };
                let (name, off, dst) = zone.at(utc);
                let name = name.to_string();
                if local {
                    publish_zone(uc, get_state, &zone);
                }
                crate::os::tz::civil(utc.saturating_add(off)).map(|tm| (tm, name, off, dst)).ok_or(-75)
            };
            match fields {
                Ok((tm, name, off, dst)) => {
                    let name = static_string(uc, get_state, &name);
                    if uc.mem_write(out, &tm_bytes(&tm, dst, off, name)).is_ok() {
                        out
                    } else {
                        c_errno_ret(uc, errno_addr, sys::EFAULT);
                        0
                    }
                }
                Err(e) => {
                    c_errno_ret(uc, errno_addr, e);
                    0
                }
            }
        }
        ref which @ (HleBuiltin::Mktime | HleBuiltin::Timegm) => {
            use crate::os::tz::{civil, seconds, Tm, Zone};
            let mut raw = [0u8; 56];
            if x0 == 0 || uc.mem_read(x0, &mut raw).is_err() {
                u64::MAX
            } else {
                let f = |i: usize| i32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap());
                let tm = Tm {
                    sec: f(0),
                    min: f(1),
                    hour: f(2),
                    mday: f(3),
                    mon: f(4),
                    year: f(5).into(),
                    ..Default::default()
                };
                let (zone, utc) = if matches!(which, HleBuiltin::Mktime) {
                    let zone = guest_zone(uc, get_state);
                    publish_zone(uc, get_state, &zone);
                    let utc = zone.to_utc(&tm, f(8));
                    (zone, utc)
                } else {
                    (Zone::named("UTC"), seconds(&tm))
                };
                let (name, off, dst) = zone.at(utc);
                let name = static_string(uc, get_state, &name.to_string());
                if let Some(tm) = civil(utc.saturating_add(off)) {
                    let _ = uc.mem_write(x0, &tm_bytes(&tm, dst, off, name));
                }
                utc as u64
            }
        }
        HleBuiltin::Tzset => {
            let zone = guest_zone(uc, get_state);
            publish_zone(uc, get_state, &zone);
            0
        }
        HleBuiltin::Sleep => {
            let secs = u64::from(x0 as u32);
            let delta_ns = secs.saturating_mul(1_000_000_000);
            let park = {
                let (_, _, vfs) = get_state(uc.get_data_mut());
                if vfs.coop.should_park_sleep() && delta_ns > 0 {
                    let wake_ns = vfs.clock_nanos().saturating_add(delta_ns);
                    vfs.coop.request_yield(
                        crate::os::coop::CoopYieldKind::Sleep {
                            wake_ns,
                            rem_addr: 0,
                        },
                        true,
                    );
                    true
                } else {
                    vfs.advance_clock_nanos(delta_ns);
                    false
                }
            };
            if park {
                let _ = uc.stop();
            }
            0
        }
        HleBuiltin::Usleep => {
            let usecs = u64::from(x0 as u32);
            let delta_ns = usecs.saturating_mul(1_000);
            let park = {
                let (_, _, vfs) = get_state(uc.get_data_mut());
                if vfs.coop.should_park_sleep() && delta_ns > 0 {
                    let wake_ns = vfs.clock_nanos().saturating_add(delta_ns);
                    vfs.coop.request_yield(
                        crate::os::coop::CoopYieldKind::Sleep {
                            wake_ns,
                            rem_addr: 0,
                        },
                        true,
                    );
                    true
                } else {
                    vfs.advance_clock_nanos(delta_ns);
                    false
                }
            };
            if park {
                let _ = uc.stop();
            }
            0
        }
        HleBuiltin::Nanosleep => {
            // int nanosleep(const struct timespec *req, struct timespec *rem)
            let errno_addr = get_state(uc.get_data_mut()).0.errno_addr;
            let mut ts = [0u8; 16];
            if x0 == 0 || uc.mem_read(x0, &mut ts).is_err() {
                c_errno_ret(uc, errno_addr, -14)
            } else {
                let sec = i64::from_le_bytes(ts[0..8].try_into().unwrap_or([0; 8]));
                let nsec = i64::from_le_bytes(ts[8..16].try_into().unwrap_or([0; 8]));
                if sec < 0 || !(0..1_000_000_000).contains(&nsec) {
                    c_errno_ret(uc, errno_addr, -22)
                } else {
                    let delta_ns = (sec as u64)
                        .saturating_mul(1_000_000_000)
                        .saturating_add(nsec as u64);
                    let park = {
                        let (_, _, vfs) = get_state(uc.get_data_mut());
                        if vfs.coop.should_park_sleep() && delta_ns > 0 {
                            let wake_ns = vfs.clock_nanos().saturating_add(delta_ns);
                            vfs.coop.request_yield(
                                crate::os::coop::CoopYieldKind::Sleep {
                                    wake_ns,
                                    rem_addr: x1,
                                },
                                true,
                            );
                            true
                        } else {
                            vfs.advance_clock_nanos(delta_ns);
                            false
                        }
                    };
                    if x1 != 0 && x1 != x0 {
                        let _ = uc.mem_write(x1, &[0u8; 16]);
                    }
                    if park {
                        let _ = uc.stop();
                    }
                    0
                }
            }
        }
        HleBuiltin::Syscall => {
            // long syscall(long number, ...)
            let x6 = uc.reg_read(RegisterARM64::X6).unwrap_or(0);
            let args = [x1, x2, x3, x4, x5, x6];
            let ret = run_syscall(uc, get_state, x0, args);
            // The data these calls bring in is a source for the taint tracer.
            let source = match x0 {
                sys::SYS_GETRANDOM => Some((4, x1, ret)),
                sys::SYS_GETTIMEOFDAY => Some((5, x1, 16)),
                sys::SYS_CLOCK_GETTIME => Some((6, x2, 16)),
                _ => None,
            };
            if let Some((subop, dst, len)) = source.filter(|s| ret != u64::MAX && s.1 != 0) {
                let src = read_guest_u64(uc, dst);
                get_state(uc.get_data_mut()).0.push_hle_event(crate::tracer::HleOpEvent {
                    kind: crate::tracer::ExtKind::HleSource,
                    subop_or_byte: subop,
                    aux_subop: 0,
                    dst,
                    src,
                    len,
                    caller_pc,
                });
            }
            ret
        }
        HleBuiltin::StackChkFail => {
            let (_, _, vfs) = get_state(uc.get_data_mut());
            vfs.breadcrumbs().push("[HLE WARN] __stack_chk_fail");
            tracing::warn!(target: "runidbg::hle", "触发 __stack_chk_fail (已拦截并安全返回)");
            0
        }
        HleBuiltin::Abort => {
            let (_, _, vfs) = get_state(uc.get_data_mut());
            if !vfs.process.child_gets_signal(6) {
                vfs.breadcrumbs().push("[HLE FATAL] abort()");
                tracing::error!(target: "runidbg::hle", "Guest 调用 abort()，终止仿真");
                let (table, _, vfs) = get_state(uc.get_data_mut());
                table.threads.stop_request = Some("abort()".to_string());
                vfs.coop.exit_req = Some("abort()".to_string());
            }
            let _ = CpuBackend::stop(uc);
            0
        }
        HleBuiltin::Exit => {
            let (table, _, vfs) = get_state(uc.get_data_mut());
            if !vfs.process.child_exits(x0 as i32) {
                let request = format!("exit({})", x0 as i32);
                table.threads.stop_request = Some(request.clone());
                vfs.coop.exit_req = Some(request);
            }
            let _ = CpuBackend::stop(uc);
            x0
        }
        HleBuiltin::CloneParent => {
            crate::os::process_calls::add_child(get_state(uc.get_data_mut()).2).into()
        }
        HleBuiltin::Fork => {
            // SIGCHLD
            libc_syscall(uc, get_state, sys::SYS_CLONE, [17, 0, 0, 0, 0, 0])
        }
        HleBuiltin::WaitpidStub => {
            libc_syscall(uc, get_state, sys::SYS_WAIT4, [x0, x1, x2, 0, 0, 0])
        }
        HleBuiltin::ExecFail => {
            // execve/execl*: cannot replace the process image; behave as a failed
            // exec (returns -1, errno=ENOENT) so the guest follows its error path
            // rather than vanishing into an un-emulated new program.
            if crate::os::process_calls::exec_child(uc, x0, &mut |d| {
                let (_, mem, vfs) = get_state(d);
                (mem, vfs)
            }) {
                0
            } else {
                let errno_addr = get_state(uc.get_data_mut()).0.errno_addr;
                c_errno_ret(uc, errno_addr, -2)
            }
        }
        HleBuiltin::Abs => (x0 as i32).unsigned_abs() as u64,
        HleBuiltin::Llabs => (x0 as i64).unsigned_abs(),
        HleBuiltin::Memalign => {
            // void *memalign(size_t alignment, size_t size)
            let align = x0.max(16);
            let size = x1.max(1);
            let raw = {
                let (_, mem, _) = get_state(uc.get_data_mut());
                mem.alloc_heap_aligned_with_header(size, align).unwrap_or(0)
            };
            if raw == 0 {
                0
            } else {
                let _ = uc.mem_write(raw, &0x4845_4150_424C_4B31u64.to_le_bytes());
                let _ = uc.mem_write(raw + 8, &size.to_le_bytes());
                let aligned = raw + 16;
                let (tramp, mem, _) = get_state(uc.get_data_mut());
                mem.record_heap_alloc(aligned, size, caller_pc, "memalign");
                tramp.push_hle_event(crate::tracer::HleOpEvent {
                    kind: crate::tracer::ExtKind::HleMalloc,
                    subop_or_byte: 3,
                    aux_subop: 0,
                    dst: aligned,
                    src: 0,
                    len: size,
                    caller_pc,
                });
                aligned
            }
        }
        HleBuiltin::Printf => {
            let fmt = read_guest_cstr(uc, x0, 512);
            fmt.len() as u64
        }
        HleBuiltin::Fprintf => {
            let fmt = read_guest_cstr(uc, x1, 512);
            let rendered = format_guest_printf(uc, &fmt, 2);
            let bytes = rendered.as_bytes();
            let (table, _, vfs) = get_state(uc.get_data_mut());
            if let Some(stream) = table.stdio_streams.get_mut(&x0) {
                stream.ungetc_buf = None;
                let fd = stream.fd;
                let written = vfs.write(fd, bytes);
                if written < 0 {
                    if let Some(s) = table.stdio_streams.get_mut(&x0) {
                        s.err = true;
                    }
                    (-1i64) as u64
                } else {
                    written as u64
                }
            } else {
                bytes.len() as u64
            }
        }
        HleBuiltin::Ctype(op) => {
            let c = (x0 & 0xFF) as u8;
            match op {
                "isalpha" => u64::from(c.is_ascii_alphabetic()),
                "isdigit" => u64::from(c.is_ascii_digit()),
                "isalnum" => u64::from(c.is_ascii_alphanumeric()),
                "isspace" => u64::from(c.is_ascii_whitespace()),
                "isupper" => u64::from(c.is_ascii_uppercase()),
                "islower" => u64::from(c.is_ascii_lowercase()),
                "isxdigit" => u64::from(c.is_ascii_hexdigit()),
                "isprint" => u64::from(c.is_ascii_graphic() || c == b' '),
                "toupper" => c.to_ascii_uppercase() as u64,
                "tolower" => c.to_ascii_lowercase() as u64,
                _ => 0,
            }
        }
        HleBuiltin::MathUnaryF64(op) => {
            let v = f64::from_bits(uc.reg_read(RegisterARM64::D0).unwrap_or(0));
            let res = match op {
                "sin" => v.sin(),
                "cos" => v.cos(),
                "tan" => v.tan(),
                "asin" => v.asin(),
                "acos" => v.acos(),
                "atan" => v.atan(),
                "sinh" => v.sinh(),
                "cosh" => v.cosh(),
                "tanh" => v.tanh(),
                "exp" => v.exp(),
                "exp2" => v.exp2(),
                "log" => v.ln(),
                "log2" => v.log2(),
                "log10" => v.log10(),
                "sqrt" => v.sqrt(),
                "floor" => v.floor(),
                "ceil" => v.ceil(),
                "round" => v.round(),
                "fabs" => v.abs(),
                _ => 0.0,
            };
            let _ = uc.reg_write(RegisterARM64::D0, res.to_bits());
            0
        }
        HleBuiltin::MathBinaryF64(op) => {
            let a = f64::from_bits(uc.reg_read(RegisterARM64::D0).unwrap_or(0));
            let b = f64::from_bits(uc.reg_read(RegisterARM64::D1).unwrap_or(0));
            let res = match op {
                "pow" => a.powf(b),
                "fmod" => a % b,
                "atan2" => a.atan2(b),
                "hypot" => a.hypot(b),
                _ => 0.0,
            };
            let _ = uc.reg_write(RegisterARM64::D0, res.to_bits());
            0
        }
        HleBuiltin::PthreadOnce => {
            // int pthread_once(pthread_once_t *once_control, void (*init_routine)(void))
            let mut cur = [0u8; 4];
            if x0 != 0
                && x1 != 0
                && uc.mem_read(x0, &mut cur).is_ok()
                && u32::from_le_bytes(cur) == 0
            {
                let _ = uc.mem_write(x0, &1u32.to_le_bytes());
                let _ = uc.reg_write(RegisterARM64::PC, PTHREAD_ONCE_STUB_ADDR);
                return;
            }
            0
        }
        HleBuiltin::PthreadKeyCreate => {
            let key = {
                let (table, _, _) = get_state(uc.get_data_mut());
                let k = table.next_pthread_key;
                table.next_pthread_key += 1;
                table.pthread_keys.insert(k, 0);
                k
            };
            if x0 != 0 {
                let _ = uc.mem_write(x0, &key.to_le_bytes());
            }
            0
        }
        HleBuiltin::PthreadKeyDelete => {
            let key = x0 as u32;
            let (table, _, _) = get_state(uc.get_data_mut());
            table.pthread_keys.remove(&key);
            table.pthread_key_values.retain(|&(_, k), _| k != key);
            0
        }
        HleBuiltin::PthreadSetSpecific => {
            let (table, _, vfs) = get_state(uc.get_data_mut());
            let tid = vfs.tid;
            let key = x0 as u32;
            table.pthread_key_values.insert((tid, key), x1);
            if tid == vfs.pid {
                table.pthread_keys.insert(key, x1);
            }
            0
        }
        HleBuiltin::PthreadGetSpecific => {
            let (table, _, vfs) = get_state(uc.get_data_mut());
            let tid = vfs.tid;
            let key = x0 as u32;
            if let Some(&v) = table.pthread_key_values.get(&(tid, key)) {
                v
            } else if tid == vfs.pid {
                table.pthread_keys.get(&key).copied().unwrap_or(0)
            } else {
                0
            }
        }
        HleBuiltin::Socket => {
            let (_, _, vfs) = get_state(uc.get_data_mut());
            let fd = vfs.alloc_raw_fd();
            let r = vfs.net.create_socket(fd, x0 as i32, x1 as i32, x2 as i32);
            if r < 0 { (-1i64) as u64 } else { r as u64 }
        }
        HleBuiltin::Bind => {
            let mut sa = vec![0u8; (x2 as usize).min(128)];
            if uc.mem_read(x1, &mut sa).is_err() {
                (-1i64) as u64
            } else if let Some(addr) = crate::os::net::parse_sockaddr(&sa) {
                let r = get_state(uc.get_data_mut()).2.net.bind(x0 as i32, addr);
                if r < 0 { (-1i64) as u64 } else { r as u64 }
            } else {
                (-1i64) as u64
            }
        }
        HleBuiltin::Listen => {
            let r = get_state(uc.get_data_mut()).2.net.listen(x0 as i32);
            if r < 0 { (-1i64) as u64 } else { r as u64 }
        }
        HleBuiltin::Accept => {
            let (new_fd, res) = {
                let (_, _, vfs) = get_state(uc.get_data_mut());
                let nfd = vfs.alloc_raw_fd();
                let r = vfs.net.accept(x0 as i32, nfd, x3 as i32);
                (nfd, r)
            };
            match res {
                Ok(peer) => {
                    if x1 != 0 {
                        let bytes = crate::os::net::serialize_sockaddr(peer);
                        let _ = uc.mem_write(x1, &bytes);
                        if x2 != 0 {
                            let _ = uc.mem_write(x2, &(bytes.len() as u32).to_le_bytes());
                        }
                    }
                    new_fd as u64
                }
                Err(_) => (-1i64) as u64,
            }
        }
        HleBuiltin::Connect => {
            let mut sa = vec![0u8; (x2 as usize).min(128)];
            if uc.mem_read(x1, &mut sa).is_err() {
                (-1i64) as u64
            } else if let Some(addr) = crate::os::net::parse_sockaddr(&sa) {
                let r = get_state(uc.get_data_mut()).2.net.connect(x0 as i32, addr);
                if r < 0 { (-1i64) as u64 } else { r as u64 }
            } else {
                (-1i64) as u64
            }
        }
        HleBuiltin::Send => {
            let len = (x2 as usize).min(1024 * 1024);
            let mut data = vec![0u8; len];
            if len > 0 && uc.mem_read(x1, &mut data).is_err() {
                (-1i64) as u64
            } else {
                let r = get_state(uc.get_data_mut()).2.net.send(x0 as i32, &data, None);
                if r < 0 { (-1i64) as u64 } else { r as u64 }
            }
        }
        HleBuiltin::Sendto => {
            let len = (x2 as usize).min(1024 * 1024);
            let mut data = vec![0u8; len];
            if len > 0 && uc.mem_read(x1, &mut data).is_err() {
                (-1i64) as u64
            } else {
                let dest = if x4 != 0 && x5 >= 8 {
                    let mut sa = vec![0u8; (x5 as usize).min(128)];
                    if uc.mem_read(x4, &mut sa).is_ok() {
                        crate::os::net::parse_sockaddr(&sa)
                    } else {
                        None
                    }
                } else {
                    None
                };
                let r = get_state(uc.get_data_mut()).2.net.send(x0 as i32, &data, dest);
                if r < 0 { (-1i64) as u64 } else { r as u64 }
            }
        }
        HleBuiltin::Recv => {
            let len = (x2 as usize).min(1024 * 1024);
            match get_state(uc.get_data_mut()).2.net.recv(x0 as i32, len) {
                Ok((data, _)) => {
                    if !data.is_empty() && uc.mem_write(x1, &data).is_err() {
                        (-1i64) as u64
                    } else {
                        data.len() as u64
                    }
                }
                Err(_) => (-1i64) as u64,
            }
        }
        HleBuiltin::Recvfrom => {
            let len = (x2 as usize).min(1024 * 1024);
            match get_state(uc.get_data_mut()).2.net.recv(x0 as i32, len) {
                Ok((data, peer)) => {
                    if !data.is_empty() && uc.mem_write(x1, &data).is_err() {
                        return;
                    }
                    if let Some(p) = peer {
                        if x4 != 0 {
                            let bytes = crate::os::net::serialize_sockaddr(p);
                            let _ = uc.mem_write(x4, &bytes);
                            if x5 != 0 {
                                let _ = uc.mem_write(x5, &(bytes.len() as u32).to_le_bytes());
                            }
                        }
                    }
                    data.len() as u64
                }
                Err(_) => (-1i64) as u64,
            }
        }
        HleBuiltin::Shutdown => {
            let r = get_state(uc.get_data_mut()).2.net.shutdown(x0 as i32, x1 as i32);
            if r < 0 { (-1i64) as u64 } else { r as u64 }
        }
        HleBuiltin::Setsockopt => 0,
        HleBuiltin::Getsockopt => {
            if x3 != 0 {
                let _ = uc.mem_write(x3, &0i32.to_le_bytes());
            }
            if x4 != 0 {
                let _ = uc.mem_write(x4, &4u32.to_le_bytes());
            }
            0
        }
        HleBuiltin::Getsockname | HleBuiltin::Getpeername => {
            let addr_opt = {
                let (_, _, vfs) = get_state(uc.get_data_mut());
                if matches!(builtin, HleBuiltin::Getsockname) {
                    vfs.net.local_addr(x0 as i32)
                } else {
                    vfs.net.peer_addr(x0 as i32)
                }
            };
            if let Some(addr) = addr_opt {
                let bytes = crate::os::net::serialize_sockaddr(addr);
                if x1 != 0 {
                    let _ = uc.mem_write(x1, &bytes);
                }
                if x2 != 0 {
                    let _ = uc.mem_write(x2, &(bytes.len() as u32).to_le_bytes());
                }
                0
            } else {
                (-1i64) as u64
            }
        }
        HleBuiltin::Poll => {
            let nfds = (x1 as usize).min(1024);
            let timeout_ms = x2 as i32;
            let mut items = Vec::with_capacity(nfds);
            for i in 0..nfds {
                let mut pfd = [0u8; 8];
                if uc.mem_read(x0 + (i as u64) * 8, &mut pfd).is_ok() {
                    items.push((
                        i32::from_le_bytes(pfd[0..4].try_into().unwrap()),
                        u16::from_le_bytes(pfd[4..6].try_into().unwrap()),
                    ));
                }
            }
            let vfs = get_state(uc.get_data_mut()).2;
            let waits = timeout_ms != 0
                && vfs.net.waits_for_other_process(&items)
                && vfs.process.child_waits();
            let revents = vfs.net.poll_fds(&items, if waits { 0 } else { timeout_ms });
            if waits {
                let _ = CpuBackend::stop(uc);
            }
            let mut count = 0u64;
            for (i, &rev) in revents.iter().enumerate() {
                if rev != 0 {
                    count += 1;
                }
                let _ = uc.mem_write(x0 + (i as u64) * 8 + 6, &rev.to_le_bytes());
            }
            count
        }
        HleBuiltin::EpollCreate1 => {
            let (_, _, vfs) = get_state(uc.get_data_mut());
            let fd = vfs.alloc_raw_fd();
            vfs.net.create_epoll(fd) as u64
        }
        HleBuiltin::EpollCtl => {
            let (ev, dt) = if x3 != 0 {
                let mut buf = [0u8; 16];
                if uc.mem_read(x3, &mut buf).is_ok() {
                    (
                        u32::from_le_bytes(buf[0..4].try_into().unwrap()),
                        u64::from_le_bytes(buf[8..16].try_into().unwrap()),
                    )
                } else {
                    (0, 0)
                }
            } else {
                (0, 0)
            };
            let r = get_state(uc.get_data_mut())
                .2
                .net
                .epoll_ctl(x0 as i32, x1 as i32, x2 as i32, ev, dt);
            if r < 0 { (-1i64) as u64 } else { r as u64 }
        }
        HleBuiltin::EpollWait => {
            let max_ev = (x2 as i32).max(0) as usize;
            let timeout_ms = x3 as i32;
            match get_state(uc.get_data_mut())
                .2
                .net
                .epoll_wait(x0 as i32, max_ev, timeout_ms)
            {
                Ok(ready) => {
                    for (i, (ev, dt)) in ready.iter().enumerate() {
                        let mut buf = [0u8; 16];
                        buf[0..4].copy_from_slice(&ev.to_le_bytes());
                        buf[8..16].copy_from_slice(&dt.to_le_bytes());
                        let _ = uc.mem_write(x1 + (i as u64) * 16, &buf);
                    }
                    ready.len() as u64
                }
                Err(_) => (-1i64) as u64,
            }
        }
        HleBuiltin::Eventfd => {
            let (_, _, vfs) = get_state(uc.get_data_mut());
            let fd = vfs.alloc_raw_fd();
            vfs.net.create_eventfd(fd, x0, x1 as u32) as u64
        }
        HleBuiltin::Pipe => {
            let (rfd, wfd, ret) = {
                let (_, _, vfs) = get_state(uc.get_data_mut());
                let rfd = vfs.alloc_raw_fd();
                let wfd = vfs.alloc_raw_fd();
                let ret = vfs.net.create_pipe(rfd, wfd, x1 as u32);
                (rfd, wfd, ret)
            };
            if ret == 0 && x0 != 0 {
                let mut pair = [0u8; 8];
                pair[0..4].copy_from_slice(&rfd.to_le_bytes());
                pair[4..8].copy_from_slice(&wfd.to_le_bytes());
                let _ = uc.mem_write(x0, &pair);
            }
            if ret < 0 { (-1i64) as u64 } else { 0 }
        }
        HleBuiltin::Getaddrinfo => {
            // int getaddrinfo(const char *node, const char *service, const struct addrinfo *hints, struct addrinfo **res)
            let node = if x0 != 0 { read_guest_cstr(uc, x0, 256) } else { "127.0.0.1".to_string() };
            let service = if x1 != 0 { read_guest_cstr(uc, x1, 64) } else { String::new() };
            let port: u16 = service.parse().unwrap_or(match service.as_str() {
                "http" => 80,
                "https" => 443,
                _ => 0,
            });
            let resolved = get_state(uc.get_data_mut()).2.net.resolve_host(&node, port);
            match resolved {
                Ok(addrs) if !addrs.is_empty() => {
                    let first = addrs[0];
                    let sa_bytes = crate::os::net::serialize_sockaddr(first);
                    let family: i32 = match first {
                        std::net::SocketAddr::V4(_) => crate::os::net::AF_INET,
                        std::net::SocketAddr::V6(_) => crate::os::net::AF_INET6,
                    };
                    // struct addrinfo on AArch64 = 48 bytes:
                    // 0: ai_flags(i32), 4: ai_family(i32), 8: ai_socktype(i32), 12: ai_protocol(i32),
                    // 16: ai_addrlen(u32), 20: pad(4), 24: ai_addr(*mut sockaddr), 32: ai_canonname, 40: ai_next
                    let (ai_ptr, sa_ptr) = {
                        let (_, mem, _) = get_state(uc.get_data_mut());
                        let ai = mem.alloc_heap(48).unwrap_or(0);
                        let sa = mem.alloc_heap(sa_bytes.len() as u64).unwrap_or(0);
                        (ai, sa)
                    };
                    if ai_ptr != 0 && sa_ptr != 0 && x3 != 0 {
                        let _ = uc.mem_write(sa_ptr, &sa_bytes);
                        let mut ai = [0u8; 48];
                        ai[4..8].copy_from_slice(&family.to_le_bytes());
                        ai[8..12].copy_from_slice(&crate::os::net::SOCK_STREAM.to_le_bytes());
                        ai[16..20].copy_from_slice(&(sa_bytes.len() as u32).to_le_bytes());
                        ai[24..32].copy_from_slice(&sa_ptr.to_le_bytes());
                        let _ = uc.mem_write(ai_ptr, &ai);
                        let _ = uc.mem_write(x3, &ai_ptr.to_le_bytes());
                        0
                    } else {
                        (-10i64) as u64 // EAI_MEMORY
                    }
                }
                _ => (-2i64) as u64, // EAI_NONAME
            }
        }
        HleBuiltin::Freeaddrinfo => {
            if x0 != 0 {
                let sa_ptr = read_guest_u64(uc, x0 + 24);
                let (_, mem, _) = get_state(uc.get_data_mut());
                if sa_ptr != 0 {
                    mem.free_heap(sa_ptr);
                }
                mem.free_heap(x0);
            }
            0
        }
        HleBuiltin::InetPton => {
            let af = x0 as i32;
            let src = read_guest_cstr(uc, x1, 64);
            match af {
                crate::os::net::AF_INET => {
                    if let Ok(ip) = src.parse::<std::net::Ipv4Addr>() {
                        let _ = uc.mem_write(x2, &ip.octets());
                        1
                    } else {
                        0
                    }
                }
                crate::os::net::AF_INET6 => {
                    if let Ok(ip) = src.parse::<std::net::Ipv6Addr>() {
                        let _ = uc.mem_write(x2, &ip.octets());
                        1
                    } else {
                        0
                    }
                }
                _ => (-1i64) as u64,
            }
        }
        HleBuiltin::InetNtop => {
            let af = x0 as i32;
            let size = x3 as usize;
            let formatted = match af {
                crate::os::net::AF_INET => {
                    let mut oct = [0u8; 4];
                    if uc.mem_read(x1, &mut oct).is_ok() {
                        Some(std::net::Ipv4Addr::from(oct).to_string())
                    } else {
                        None
                    }
                }
                crate::os::net::AF_INET6 => {
                    let mut oct = [0u8; 16];
                    if uc.mem_read(x1, &mut oct).is_ok() {
                        Some(std::net::Ipv6Addr::from(oct).to_string())
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some(s) = formatted {
                let mut bytes = s.into_bytes();
                bytes.push(0);
                if bytes.len() <= size && x2 != 0 && uc.mem_write(x2, &bytes).is_ok() {
                    x2
                } else {
                    0
                }
            } else {
                0
            }
        }
        HleBuiltin::Htons => (x0 as u16).to_be() as u64,
        HleBuiltin::Htonl => (x0 as u32).to_be() as u64,
        HleBuiltin::Getifaddrs => {
            // 返回单节点 struct ifaddrs (AArch64 = 56 bytes) 对应虚拟网卡 nic
            let nic = get_state(uc.get_data_mut()).2.net.config.nic.clone();
            let mut name_bytes = nic.name.into_bytes();
            name_bytes.push(0);
            let mut sa = [0u8; 16];
            sa[0..2].copy_from_slice(&(crate::os::net::AF_INET as u16).to_le_bytes());
            sa[4..8].copy_from_slice(&nic.ipv4);
            let mut nm = [0u8; 16];
            nm[0..2].copy_from_slice(&(crate::os::net::AF_INET as u16).to_le_bytes());
            nm[4..8].copy_from_slice(&nic.netmask);

            let (ifa_ptr, name_ptr, sa_ptr, nm_ptr) = {
                let (_, mem, _) = get_state(uc.get_data_mut());
                (
                    mem.alloc_heap(56).unwrap_or(0),
                    mem.alloc_heap(name_bytes.len() as u64).unwrap_or(0),
                    mem.alloc_heap(16).unwrap_or(0),
                    mem.alloc_heap(16).unwrap_or(0),
                )
            };
            if ifa_ptr != 0 && name_ptr != 0 && sa_ptr != 0 && nm_ptr != 0 && x0 != 0 {
                let _ = uc.mem_write(name_ptr, &name_bytes);
                let _ = uc.mem_write(sa_ptr, &sa);
                let _ = uc.mem_write(nm_ptr, &nm);
                let mut ifa = [0u8; 56];
                ifa[8..16].copy_from_slice(&name_ptr.to_le_bytes());
                ifa[16..20].copy_from_slice(&0x1043u32.to_le_bytes()); // IFF_UP|BROADCAST|RUNNING|MULTICAST
                ifa[24..32].copy_from_slice(&sa_ptr.to_le_bytes());
                ifa[32..40].copy_from_slice(&nm_ptr.to_le_bytes());
                let _ = uc.mem_write(ifa_ptr, &ifa);
                let _ = uc.mem_write(x0, &ifa_ptr.to_le_bytes());
                0
            } else {
                (-1i64) as u64
            }
        }
        HleBuiltin::Freeifaddrs => {
            if x0 != 0 {
                let name_ptr = read_guest_u64(uc, x0 + 8);
                let sa_ptr = read_guest_u64(uc, x0 + 24);
                let nm_ptr = read_guest_u64(uc, x0 + 32);
                let (_, mem, _) = get_state(uc.get_data_mut());
                for p in [name_ptr, sa_ptr, nm_ptr, x0] {
                    if p != 0 {
                        mem.free_heap(p);
                    }
                }
            }
            0
        }
        HleBuiltin::Fopen => {
            let path = read_guest_cstr(uc, x0, 1024);
            let mode = read_guest_cstr(uc, x1, 32);
            let (flags, append) = stdio_mode_to_flags(&mode);
            let opened;
            let (fp, fd_val) = {
                let (table, mem, vfs) = get_state(uc.get_data_mut());
                let fd = vfs.open_with_flags(&path, flags, mem);
                opened = fd;
                tracing::debug!(target: "runidbg::hle", path = %path, mode = %mode, fd, "fopen");
                if fd < 0 {
                    (0u64, -1i32)
                } else {
                    if append {
                        let _ = vfs.lseek(fd as i32, 0, 2);
                    }
                    let handle = mem.alloc_heap(152).unwrap_or(0);
                    if handle != 0 {
                        table.stdio_streams.insert(
                            handle,
                            StdioStream {
                                fd: fd as i32,
                                eof: false,
                                err: false,
                                ungetc_buf: None,
                                is_popen: false,
                                exit_status: 0,
                            },
                        );
                        (handle, fd as i32)
                    } else {
                        let _ = vfs.close(fd as i32);
                        (0u64, -1i32)
                    }
                }
            };
            if fp != 0 {
                write_bionic_file_struct(uc, fp, fd_val);
            } else if opened < 0 {
                let errno_addr = get_state(uc.get_data_mut()).0.errno_addr;
                c_errno_ret(uc, errno_addr, opened);
            }
            fp
        }
        HleBuiltin::Fdopen => {
            let fd = x0 as i32;
            let fp = {
                let (table, mem, _) = get_state(uc.get_data_mut());
                if fd < 0 {
                    0
                } else {
                    let handle = mem.alloc_heap(152).unwrap_or(0);
                    if handle != 0 {
                        table.stdio_streams.insert(
                            handle,
                            StdioStream {
                                fd,
                                eof: false,
                                err: false,
                                ungetc_buf: None,
                                is_popen: false,
                                exit_status: 0,
                            },
                        );
                    }
                    handle
                }
            };
            if fp != 0 {
                write_bionic_file_struct(uc, fp, fd);
            }
            fp
        }
        HleBuiltin::Freopen => {
            let path = read_guest_cstr(uc, x0, 1024);
            let mode = read_guest_cstr(uc, x1, 32);
            let fp = x2;
            let (flags, append) = stdio_mode_to_flags(&mode);
            let (target, new_fd) = {
                let (table, mem, vfs) = get_state(uc.get_data_mut());
                let had_old = if let Some(old) = table.stdio_streams.remove(&fp) {
                    let _ = vfs.close(old.fd);
                    true
                } else {
                    false
                };
                // 拒绝向未注册/已失效的非空 fp 写入 152 字节 FILE 结构体，防止破坏已释放或重分配的 Guest 堆块
                if fp != 0 && !had_old {
                    (0u64, -1i32)
                } else {
                    let fd = vfs.open_with_flags(&path, flags, mem);
                    if fd < 0 {
                        if had_old && fp != 0 {
                            mem.free_heap(fp);
                        }
                        (0u64, -1i32)
                    } else {
                        if append {
                            let _ = vfs.lseek(fd as i32, 0, 2);
                        }
                        let target = if fp != 0 {
                            fp
                        } else {
                            mem.alloc_heap(152).unwrap_or(0)
                        };
                        if target != 0 {
                            table.stdio_streams.insert(
                                target,
                                StdioStream {
                                    fd: fd as i32,
                                    eof: false,
                                    err: false,
                                    ungetc_buf: None,
                                    is_popen: false,
                                    exit_status: 0,
                                },
                            );
                            (target, fd as i32)
                        } else {
                            let _ = vfs.close(fd as i32);
                            (0u64, -1i32)
                        }
                    }
                }
            };
            if target != 0 {
                write_bionic_file_struct(uc, target, new_fd);
            }
            target
        }
        HleBuiltin::Fclose => {
            let (table, mem, vfs) = get_state(uc.get_data_mut());
            if let Some(st) = table.stdio_streams.remove(&x0) {
                let _ = vfs.close(st.fd);
                mem.free_heap(x0);
                0
            } else {
                0
            }
        }
        HleBuiltin::Popen => {
            // FILE *popen(const char *command, const char *type)
            if x0 == 0 || x1 == 0 {
                let eaddr = get_state(uc.get_data_mut()).0.errno_addr;
                if eaddr != 0 {
                    let _ = uc.mem_write(eaddr, &22i32.to_le_bytes()); // EINVAL
                }
                0
            } else {
                let cmd = read_guest_cstr(uc, x0, 1024);
                let mode = read_guest_cstr(uc, x1, 32);
                if !matches!(mode.as_str(), "r" | "w" | "re" | "we") {
                    let eaddr = get_state(uc.get_data_mut()).0.errno_addr;
                    if eaddr != 0 {
                        let _ = uc.mem_write(eaddr, &22i32.to_le_bytes()); // EINVAL
                    }
                    0
                } else {
                    let is_write = mode.starts_with('w');
                    let (fp, fd_val) = {
                        let (table, mem, vfs) = get_state(uc.get_data_mut());
                        let configured = vfs.get_popen_output(&cmd).map(|b| b.to_vec());
                        let exit_status = if is_write || configured.is_some() {
                            0
                        } else {
                            // 未配置输出的只读命令（如 `which su`）：空输出 + POSIX wait status 退出码 1 (1 << 8)
                            1 << 8
                        };
                        let data = if is_write {
                            Vec::new()
                        } else {
                            configured.unwrap_or_default()
                        };
                        let fd = vfs.open_memory_buffer(format!("<popen:{cmd}>"), data);
                        let handle = mem.alloc_heap(152).unwrap_or(0);
                        if handle != 0 {
                            table.stdio_streams.insert(
                                handle,
                                StdioStream {
                                    fd,
                                    eof: false,
                                    err: false,
                                    ungetc_buf: None,
                                    is_popen: true,
                                    exit_status,
                                },
                            );
                        } else {
                            let _ = vfs.close(fd);
                        }
                        (handle, fd)
                    };
                    if fp != 0 {
                        write_bionic_file_struct(uc, fp, fd_val);
                    }
                    fp
                }
            }
        }
        HleBuiltin::Pclose => {
            let (ret_val, errno_addr) = {
                let (table, mem, vfs) = get_state(uc.get_data_mut());
                let is_valid_popen = table.stdio_streams.get(&x0).is_some_and(|st| st.is_popen);
                if is_valid_popen {
                    if let Some(st) = table.stdio_streams.remove(&x0) {
                        let _ = vfs.close(st.fd);
                        mem.free_heap(x0);
                        (st.exit_status as i64 as u64, 0u64)
                    } else {
                        ((-1i64) as u64, table.errno_addr)
                    }
                } else {
                    ((-1i64) as u64, table.errno_addr)
                }
            };
            if errno_addr != 0 {
                let _ = uc.mem_write(errno_addr, &22i32.to_le_bytes()); // EINVAL
            }
            ret_val
        }
        HleBuiltin::Fread => {
            // size_t fread(void *ptr, size_t size, size_t nmemb, FILE *stream)
            let dst = x0;
            let elem_size = x1 as usize;
            let nmemb = x2 as usize;
            let fp = x3;
            let total = elem_size.saturating_mul(nmemb).min(16 * 1024 * 1024);
            if elem_size == 0 || total == 0 || dst == 0 {
                0
            } else {
                let data = {
                    let (table, _, vfs) = get_state(uc.get_data_mut());
                    stdio_read_chunk(table, vfs, fp, total)
                };
                match data {
                    Some(bytes) => {
                        if !bytes.is_empty() {
                            let _ = uc.mem_write(dst, &bytes);
                        }
                        (bytes.len() / elem_size) as u64
                    }
                    None => 0,
                }
            }
        }
        HleBuiltin::Fwrite => {
            let src = x0;
            let elem_size = x1 as usize;
            let nmemb = x2 as usize;
            let fp = x3;
            let total = elem_size.saturating_mul(nmemb).min(16 * 1024 * 1024);
            if elem_size == 0 || total == 0 || src == 0 {
                0
            } else {
                let mut buf = vec![0u8; total];
                if uc.mem_read(src, &mut buf).is_err() {
                    0
                } else {
                    let (table, _, vfs) = get_state(uc.get_data_mut());
                    let fd = table.stdio_streams.get(&fp).map(|s| s.fd).unwrap_or(1);
                    let written = vfs.write(fd, &buf);
                    if written <= 0 {
                        0
                    } else {
                        (written as usize / elem_size) as u64
                    }
                }
            }
        }
        HleBuiltin::Fgets | HleBuiltin::FgetsChk => {
            // fgets(buf, size, fp)
            // Bionic: __fgets_chk(buf, size, fp, dst_len)
            // glibc:  __fgets_chk(buf, dst_len, size, fp)
            let dst = x0;
            let (max_size, fp) = if matches!(builtin, HleBuiltin::FgetsChk) {
                let (table, _, _) = get_state(uc.get_data_mut());
                if table.stdio_streams.contains_key(&x2) {
                    ((x1 as i32).max(0) as usize, x2)
                } else {
                    ((x2 as i32).max(0) as usize, x3)
                }
            } else {
                ((x1 as i32).max(0) as usize, x2)
            };
            if dst == 0 || max_size == 0 {
                0
            } else if max_size == 1 {
                let _ = uc.mem_write(dst, &[0u8]);
                dst
            } else {
                let line = {
                    let (table, _, vfs) = get_state(uc.get_data_mut());
                    stdio_read_line(table, vfs, fp, max_size - 1, b'\n')
                };
                match line {
                    Some(mut bytes) if !bytes.is_empty() => {
                        bytes.push(0);
                        let _ = uc.mem_write(dst, &bytes);
                        dst
                    }
                    _ => 0,
                }
            }
        }
        HleBuiltin::Getline | HleBuiltin::Getdelim => {
            // ssize_t getline(char **lineptr, size_t *n, FILE *stream)
            // ssize_t getdelim(char **lineptr, size_t *n, int delim, FILE *stream)
            let lineptr_ptr = x0;
            let n_ptr = x1;
            let (delim, fp) = if matches!(builtin, HleBuiltin::Getdelim) {
                (x2 as u8, x3)
            } else {
                (b'\n', x2)
            };
            let line = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                stdio_read_line(table, vfs, fp, 64 * 1024, delim)
            };
            match line {
                Some(mut bytes) if !bytes.is_empty() => {
                    let len = bytes.len();
                    bytes.push(0);
                    let cur_buf = if lineptr_ptr != 0 {
                        read_guest_u64(uc, lineptr_ptr)
                    } else {
                        0
                    };
                    let cur_cap = if n_ptr != 0 {
                        read_guest_u64(uc, n_ptr) as usize
                    } else {
                        0
                    };
                    let buf_ptr = if cur_buf != 0 && cur_cap >= bytes.len() {
                        cur_buf
                    } else {
                        let new_cap = bytes.len().max(128) as u64;
                        let raw_alloc = {
                            let (_, mem, _) = get_state(uc.get_data_mut());
                            mem.alloc_heap(16 + new_cap).unwrap_or(0)
                        };
                        if raw_alloc != 0 {
                            let _ = uc.mem_write(raw_alloc, &0x4845_4150_424C_4B31u64.to_le_bytes());
                            let _ = uc.mem_write(raw_alloc + 8, &new_cap.to_le_bytes());
                            let new_ptr = raw_alloc + 16;
                            {
                                let (_, mem, _) = get_state(uc.get_data_mut());
                                if cur_buf != 0 {
                                    mem.hle_free(cur_buf);
                                    mem.record_heap_free(cur_buf, caller_pc);
                                }
                                mem.record_heap_alloc(new_ptr, new_cap, caller_pc, "getline");
                            }
                            if lineptr_ptr != 0 {
                                let _ = uc.mem_write(lineptr_ptr, &new_ptr.to_le_bytes());
                            }
                            if n_ptr != 0 {
                                let _ = uc.mem_write(n_ptr, &new_cap.to_le_bytes());
                            }
                            new_ptr
                        } else {
                            0
                        }
                    };
                    if buf_ptr != 0 {
                        let _ = uc.mem_write(buf_ptr, &bytes);
                        len as u64
                    } else {
                        (-1i64) as u64
                    }
                }
                _ => (-1i64) as u64,
            }
        }
        HleBuiltin::Fputs => {
            let s = read_guest_cstr(uc, x0, 65536);
            let fp = x1;
            let (table, _, vfs) = get_state(uc.get_data_mut());
            let fd = table.stdio_streams.get(&fp).map(|st| st.fd).unwrap_or(1);
            let w = vfs.write(fd, s.as_bytes());
            if w < 0 { (-1i64) as u64 } else { w as u64 }
        }
        HleBuiltin::Puts => {
            if x0 == 0 {
                (-1i64) as u64
            } else {
                let mut bytes = read_guest_cstr_bytes(uc, x0, 65536);
                bytes.push(b'\n');
                let (_, _, vfs) = get_state(uc.get_data_mut());
                let w = vfs.write(1, &bytes);
                if w < 0 { (-1i64) as u64 } else { w as u64 }
            }
        }
        HleBuiltin::Putchar => {
            let ch = x0 as u8;
            let (_, _, vfs) = get_state(uc.get_data_mut());
            if vfs.write(1, &[ch]) == 1 {
                ch as u64
            } else {
                (-1i64) as u64
            }
        }
        HleBuiltin::Fgetc => {
            let (table, _, vfs) = get_state(uc.get_data_mut());
            match stdio_read_chunk(table, vfs, x0, 1) {
                Some(b) if !b.is_empty() => b[0] as u64,
                _ => (-1i64) as u64,
            }
        }
        HleBuiltin::Fputc => {
            let ch = x0 as u8;
            let fp = x1;
            let (table, _, vfs) = get_state(uc.get_data_mut());
            let fd = table.stdio_streams.get(&fp).map(|st| st.fd).unwrap_or(1);
            if vfs.write(fd, &[ch]) == 1 {
                ch as u64
            } else {
                (-1i64) as u64
            }
        }
        HleBuiltin::Ungetc => {
            let ch = x0 as i32;
            let fp = x1;
            if ch < 0 {
                (-1i64) as u64
            } else {
                let (table, _, _) = get_state(uc.get_data_mut());
                if let Some(st) = table.stdio_streams.get_mut(&fp) {
                    st.ungetc_buf = Some(ch as u8);
                    st.eof = false;
                    (ch as u8) as u64
                } else {
                    (-1i64) as u64
                }
            }
        }
        HleBuiltin::Fseek => {
            let fp = x0;
            let offset = x1 as i64;
            let whence = x2 as i32;
            let (table, _, vfs) = get_state(uc.get_data_mut());
            if let Some(st) = table.stdio_streams.get_mut(&fp) {
                st.ungetc_buf = None;
                st.eof = false;
                if vfs.lseek(st.fd, offset, whence) >= 0 {
                    0
                } else {
                    (-1i64) as u64
                }
            } else {
                (-1i64) as u64
            }
        }
        HleBuiltin::Ftell => {
            let (table, _, vfs) = get_state(uc.get_data_mut());
            if let Some(st) = table.stdio_streams.get(&x0) {
                let pos = vfs.lseek(st.fd, 0, 1);
                if pos < 0 {
                    (-1i64) as u64
                } else if st.ungetc_buf.is_some() && pos > 0 {
                    (pos - 1) as u64
                } else {
                    pos as u64
                }
            } else {
                (-1i64) as u64
            }
        }
        HleBuiltin::Rewind => {
            let (table, _, vfs) = get_state(uc.get_data_mut());
            if let Some(st) = table.stdio_streams.get_mut(&x0) {
                st.ungetc_buf = None;
                st.eof = false;
                st.err = false;
                let _ = vfs.lseek(st.fd, 0, 0);
            }
            0
        }
        HleBuiltin::Feof => {
            let (table, _, _) = get_state(uc.get_data_mut());
            u64::from(table.stdio_streams.get(&x0).is_some_and(|s| s.eof))
        }
        HleBuiltin::Ferror => {
            let (table, _, _) = get_state(uc.get_data_mut());
            u64::from(table.stdio_streams.get(&x0).is_some_and(|s| s.err))
        }
        HleBuiltin::Clearerr => {
            let (table, _, _) = get_state(uc.get_data_mut());
            if let Some(st) = table.stdio_streams.get_mut(&x0) {
                st.eof = false;
                st.err = false;
            }
            0
        }
        HleBuiltin::Fflush => 0,
        HleBuiltin::Fileno => {
            let (table, _, _) = get_state(uc.get_data_mut());
            table
                .stdio_streams
                .get(&x0)
                .map(|s| s.fd as i64 as u64)
                .unwrap_or((-1i64) as u64)
        }
        HleBuiltin::Fscanf => {
            // int fscanf(FILE *stream, const char *format, ...)
            let fp = x0;
            let fmt = read_guest_cstr(uc, x1, 1024);
            let chunk = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                stdio_read_chunk(table, vfs, fp, 4096)
            };
            match chunk {
                Some(bytes) if !bytes.is_empty() => {
                    let (matched, consumed) = run_guest_scanf_core(uc, &bytes, &fmt);
                    let excess = bytes.len().saturating_sub(consumed);
                    if excess > 0 {
                        let (table, _, vfs) = get_state(uc.get_data_mut());
                        stdio_seek_back(table, vfs, fp, excess);
                    }
                    matched as i64 as u64
                }
                _ => (-1i64) as u64, // EOF
            }
        }
        HleBuiltin::Lrand48 => {
            let (table, _, _) = get_state(uc.get_data_mut());
            let val = (table.next_lcg48() >> 17) & 0x7FFF_FFFF;
            table.push_hle_event(crate::tracer::HleOpEvent {
                kind: crate::tracer::ExtKind::HleSource,
                subop_or_byte: 2, // lrand48
                aux_subop: 0,
                dst: 0,
                src: val,
                len: 4,
                caller_pc,
            });
            val
        }
        HleBuiltin::Mrand48 => {
            let (table, _, _) = get_state(uc.get_data_mut());
            ((table.next_lcg48() >> 16) as u32 as i32) as i64 as u64
        }
        HleBuiltin::Srand48 => {
            let (table, _, _) = get_state(uc.get_data_mut());
            table.lcg48_state = ((x0 & 0xFFFF_FFFF) << 16) | 0x330E;
            0
        }
        HleBuiltin::Drand48 => {
            let (table, _, _) = get_state(uc.get_data_mut());
            let val = (table.next_lcg48() as f64) / ((1u64 << 48) as f64);
            let bits = val.to_bits();
            let _ = uc.reg_write(RegisterARM64::D0, bits);
            bits
        }
        // ---- 动态链接器运行时 API (dlopen / dlsym / dlclose / dlerror / dladdr / dl_iterate_phdr) ----
        HleBuiltin::Dlopen => {
            // void* dlopen(const char* filename, int flags)
            const RTLD_NOLOAD: u64 = 4;
            if x0 == 0 {
                DL_HANDLE_MAIN
            } else {
                let raw = read_guest_cstr(uc, x0, 512);
                let base = raw.rsplit('/').next().unwrap_or(&raw);
                let canon = canonical_so_name(base);
                let (table, _, vfs) = get_state(uc.get_data_mut());
                // The very file a path names, when the guest file system has it.
                let system = sys_stubs::system_file(&raw);
                let (wanted, file) = if let Some(file) = system {
                    (file.path.clone(), file.content.map(<[u8]>::to_vec))
                } else if raw.contains('/') {
                    let elf = vfs
                        .read_overlay_or_rw(&raw)
                        .filter(|b| b.starts_with(b"\x7fELF"));
                    (vfs.normalize_path(&raw), elf)
                } else {
                    (raw.clone(), None)
                };
                let system_path = ["/system/", "/system_ext/", "/vendor/", "/product/", "/apex/", "/odm/"]
                    .iter()
                    .any(|d| wanted.starts_with(d));
                if let Some(idx) = table.find_dlopen_module(&wanted, file.as_deref()) {
                    DL_HANDLE_MAIN + 1 + (idx as u64)
                } else if system_path && file.is_some() {
                    let caller = table.module_at(lr).map(|m| table.module_path(m));
                    table.last_dlerror = Some(format!(
                        "dlopen failed: library \"{raw}\" needed or dlopened by \"{}\" is not accessible for the namespace \"clns-4\"",
                        caller.as_deref().unwrap_or("(unknown)")
                    ));
                    0
                } else if x1 & RTLD_NOLOAD != 0 && file.is_some() {
                    table.last_dlerror = Some(format!(
                        "dlopen failed: library \"{raw}\" wasn't loaded and RTLD_NOLOAD prevented it"
                    ));
                    0
                } else if let Some(bytes) = file {
                    // A library the guest wrote itself: loaded outside the hook, as below.
                    table.pending_dlopen = Some(PendingDlopen::Guest {
                        path: wanted,
                        bytes,
                    });
                    let _ = uc.stop();
                    return;
                } else if let Some(host) = table
                    .dlopen_search_paths
                    .iter()
                    .map(|d| d.join(canon))
                    .find(|p| p.is_file() && !table.is_hidden_library(&wanted, p))
                {
                    // Load outside the hook: stop here with the request recorded; the emulator
                    // loads the library and resumes the caller (`LR`) with the handle in `X0`.
                    table.pending_dlopen = Some(PendingDlopen::Host(host));
                    let _ = uc.stop();
                    return;
                } else {
                    if sys_stubs::is_public_library(base) {
                        // A phone has it.
                        vfs.diag().record_missing_file(&format!("/system/lib64/{base}"));
                    }
                    table.last_dlerror = Some(format!("dlopen failed: library \"{raw}\" not found"));
                    0
                }
            }
        }
        HleBuiltin::Dlsym => {
            // void* dlsym(void* handle, const char* symbol)
            let sym = read_guest_cstr(uc, x1, 512);
            let (table, _, vfs) = get_state(uc.get_data_mut());
            let found = if x1 == 0 {
                Err("dlsym failed: symbol name is null".to_string())
            } else {
                table.find_symbol(x0, &sym, lr)
            };
            match found {
                Ok(addr) => addr,
                Err(message) => {
                    vfs.breadcrumbs().push(format!("[HLE] dlsym(0x{x0:x}, \"{sym}\") -> NULL"));
                    table.last_dlerror = Some(message);
                    0
                }
            }
        }
        HleBuiltin::Dlclose => {
            let (table, _, _) = get_state(uc.get_data_mut());
            if x0 == DL_HANDLE_MAIN || table.module_of_handle(x0).is_some() {
                0
            } else {
                table.last_dlerror = Some(format!("dlclose failed: invalid handle: 0x{x0:x}"));
                (-1i64) as u64
            }
        }
        HleBuiltin::Dlerror => match get_state(uc.get_data_mut()).0.last_dlerror.take() {
            Some(message) => linker_cstr(uc, get_state, &message),
            None => 0,
        },
        HleBuiltin::Dladdr => {
            // int dladdr(const void* addr, Dl_info* info)
            // ARM64 Dl_info (32 bytes): dli_fname(0), dli_fbase(8), dli_sname(16), dli_saddr(24)
            let (table, _, _) = get_state(uc.get_data_mut());
            let found = table.module_at(x0).cloned().map(|m| (table.module_path(&m), m));
            match found.filter(|_| x1 != 0) {
                Some((path, m)) => {
                    commit(
                        uc,
                        &mut |d| {
                            let (_, mem, vfs) = get_state(d);
                            (mem, vfs)
                        },
                        m.base_addr,
                        m.image_size,
                    );
                    let symbol = match process_image::symbol_at(uc, &m, x0) {
                        Some(symbol) => symbol,
                        // The library destroyed its tables: the nearest symbol known from the file.
                        None => {
                            let near = m.symbols.iter().filter(|(_, &a)| a <= x0).max_by_key(|(_, &a)| a);
                            near.map(|(name, &a)| (linker_cstr(uc, get_state, name), a))
                        }
                    };
                    let (name, address) = symbol.unwrap_or((0, 0));
                    let path = linker_cstr(uc, get_state, &path);
                    let info: Vec<u8> = [path, m.base_addr, name, address]
                        .iter()
                        .flat_map(|w| w.to_le_bytes())
                        .collect();
                    let _ = uc.mem_write(x1, &info);
                    1
                }
                None => 0,
            }
        }
        HleBuiltin::DlIteratePhdr => {
            // int dl_iterate_phdr(int (*cb)(struct dl_phdr_info*, size_t, void*), void* data)
            let (table, mem, _) = get_state(uc.get_data_mut());
            let modules = table.modules().to_vec();
            let array = if mem.is_page_mapped(process_image::PHDR_INFOS) {
                process_image::PHDR_INFOS
            } else {
                mem.alloc_heap((modules.len().max(1) * 64) as u64).unwrap_or(0)
            };
            if x0 == 0 || array == 0 || modules.is_empty() {
                0
            } else {
                if array != process_image::PHDR_INFOS {
                    for (i, m) in modules.iter().enumerate() {
                        let name = linker_cstr(uc, get_state, &m.name);
                        let words = [m.base_addr, name, m.phdr_addr, u64::from(m.phnum), 0, 0, 0, 0];
                        let entry: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                        let _ = uc.mem_write(array + (i as u64) * 64, &entry);
                    }
                }
                let _ = uc.reg_write(RegisterARM64::X2, array);
                let _ = uc.reg_write(RegisterARM64::X3, modules.len() as u64);
                let _ = uc.reg_write(RegisterARM64::PC, DL_ITERATE_STUB_ADDR);
                return;
            }
        }
        // ---- 目录遍历 API (opendir / readdir / closedir / rewinddir) ----
        HleBuiltin::Opendir => {
            let path = read_guest_cstr(uc, x0, 512);
            let entries = {
                let (_, _, vfs) = get_state(uc.get_data_mut());
                vfs.read_dir(&path)
            };
            if let Ok(entries) = entries {
                let (dir_ptr, dirent_buf) = {
                    let (table, mem, _) = get_state(uc.get_data_mut());
                    let dp = mem.alloc_heap(32).unwrap_or(0);
                    let db = mem.alloc_heap(304).unwrap_or(0);
                    if dp != 0 && db != 0 {
                        table.dir_streams.insert(
                            dp,
                            DirStream {
                                entries,
                                cursor: 0,
                                dirent_buf: db,
                                path: path.clone(),
                            },
                        );
                    }
                    (dp, db)
                };
                if dir_ptr != 0 && dirent_buf != 0 {
                    dir_ptr
                } else {
                    0
                }
            } else {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                let errno_addr = table.errno_addr;
                let errno = entries.err().unwrap_or(crate::os::vfs::ENOENT);
                if errno == crate::os::vfs::ENOENT {
                    vfs.diag().record_missing_file(&path);
                }
                c_errno_ret(uc, errno_addr, errno);
                0
            }
        }
        HleBuiltin::Readdir => {
            let next_item = {
                let (table, _, _) = get_state(uc.get_data_mut());
                if let Some(ds) = table.dir_streams.get_mut(&x0) {
                    if ds.cursor < ds.entries.len() {
                        let idx = ds.cursor;
                        ds.cursor += 1;
                        let (ref name, dtype) = ds.entries[idx];
                        let ino = VirtualFs::dirent_inode(&ds.path, name);
                        Some((ds.dirent_buf, ino, ds.cursor as i64, dtype, name.clone()))
                    } else {
                        None
                    }
                } else {
                    None
                }
            };
            if let Some((buf, ino, next, dtype, name)) = next_item {
                // ARM64 Bionic struct dirent: u64 d_ino @ 0, i64 d_off @ 8, u16 d_reclen @ 16, u8 d_type @ 18, char d_name[256] @ 19
                let mut raw = [0u8; 280];
                let name_bytes = name.as_bytes();
                let copy_len = name_bytes.len().min(255);
                let reclen = ((19 + copy_len + 1 + 7) & !7) as u16;
                raw[0..8].copy_from_slice(&ino.to_le_bytes());
                raw[8..16].copy_from_slice(&next.to_le_bytes());
                raw[16..18].copy_from_slice(&reclen.to_le_bytes());
                raw[18] = dtype;
                raw[19..19 + copy_len].copy_from_slice(&name_bytes[..copy_len]);
                raw[19 + copy_len] = 0;
                let _ = uc.mem_write(buf, &raw);
                buf
            } else {
                0
            }
        }
        HleBuiltin::Closedir => {
            let removed = {
                let (table, mem, _) = get_state(uc.get_data_mut());
                if let Some(ds) = table.dir_streams.remove(&x0) {
                    mem.free_heap(ds.dirent_buf);
                    mem.free_heap(x0);
                    true
                } else {
                    false
                }
            };
            if removed { 0 } else { (-1i64) as u64 }
        }
        HleBuiltin::Rewinddir => {
            let (table, _, _) = get_state(uc.get_data_mut());
            if let Some(ds) = table.dir_streams.get_mut(&x0) {
                ds.cursor = 0;
            }
            0
        }
        // ---- Bionic 新版属性 API (__system_property_find / read / read_callback) ----
        HleBuiltin::SystemPropertyFind => {
            let key = read_guest_cstr(uc, x0, 256);
            let val = {
                let (_, _, vfs) = get_state(uc.get_data_mut());
                let v = vfs.get_property(&key).map(str::to_string);
                if v.is_none() {
                    vfs.diag().record_missing_property(&key);
                }
                v
            };
            if let Some(value) = val {
                let (pi, nptr, vptr) = {
                    let (table, mem, _) = get_state(uc.get_data_mut());
                    let pi = mem.alloc_heap(16).unwrap_or(0);
                    let np = mem.alloc_heap((key.len() + 1) as u64).unwrap_or(0);
                    let vp = mem.alloc_heap((value.len() + 1) as u64).unwrap_or(0);
                    if pi != 0 {
                        table.prop_infos.insert(
                            pi,
                            PropInfoEntry {
                                name: key.clone(),
                                value: value.clone(),
                                name_ptr: np,
                                value_ptr: vp,
                            },
                        );
                    }
                    (pi, np, vp)
                };
                if nptr != 0 {
                    let mut nb = key.into_bytes();
                    nb.push(0);
                    let _ = uc.mem_write(nptr, &nb);
                }
                if vptr != 0 {
                    let mut vb = value.into_bytes();
                    vb.push(0);
                    let _ = uc.mem_write(vptr, &vb);
                }
                pi
            } else {
                0
            }
        }
        HleBuiltin::SystemPropertyRead => {
            // int __system_property_read(const prop_info* pi, char* name, char* value)
            let entry = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                table.prop_infos.get(&x0).map(|p| {
                    let live_val = vfs
                        .get_property(&p.name)
                        .map(str::to_string)
                        .unwrap_or_else(|| p.value.clone());
                    (p.name.clone(), live_val)
                })
            };
            if let Some((name, val)) = entry {
                if x1 != 0 {
                    let mut nb = name.into_bytes();
                    nb.push(0);
                    let _ = uc.mem_write(x1, &nb);
                }
                if x2 != 0 {
                    let mut vb = val.as_bytes().to_vec();
                    vb.push(0);
                    let _ = uc.mem_write(x2, &vb);
                }
                val.len() as u64
            } else {
                0
            }
        }
        HleBuiltin::SystemPropertyReadCallback => {
            // void __system_property_read_callback(const prop_info* pi, void (*cb)(void* cookie, const char* name, const char* value, uint32_t serial), void* cookie)
            if x1 == 0 {
                0
            } else {
                let resolved = {
                    let (table, mem, vfs) = get_state(uc.get_data_mut());
                    if let Some(p) = table.prop_infos.get_mut(&x0) {
                        let live_val = vfs.get_property(&p.name).map(str::to_string);
                        let mut write_new: Option<(u64, String)> = None;
                        if let Some(ref lv) = live_val {
                            if lv != &p.value {
                                let alloc_res = if p.value_ptr != 0 && lv.len() <= p.value.len() {
                                    Some(p.value_ptr)
                                } else {
                                    mem.alloc_heap((lv.len() + 1) as u64).ok()
                                };
                                if let Some(new_vp) = alloc_res {
                                    p.value = lv.clone();
                                    p.value_ptr = new_vp;
                                    write_new = Some((new_vp, lv.clone()));
                                }
                            }
                        }
                        Some((p.name_ptr, p.value_ptr, write_new))
                    } else {
                        None
                    }
                };
                if let Some((nptr, vptr, write_new)) = resolved {
                    if let Some((vp, lv)) = write_new {
                        let mut vb = lv.into_bytes();
                        vb.push(0);
                        let _ = uc.mem_write(vp, &vb);
                    }
                    let _ = uc.reg_write(RegisterARM64::X9, x1); // callback
                    let _ = uc.reg_write(RegisterARM64::X0, x2); // cookie
                    let _ = uc.reg_write(RegisterARM64::X1, nptr); // name
                    let _ = uc.reg_write(RegisterARM64::X2, vptr); // value
                    let _ = uc.reg_write(RegisterARM64::X3, 1); // serial
                    let _ = uc.reg_write(RegisterARM64::PC, PROP_CALLBACK_STUB_ADDR);
                    return;
                }
                0
            }
        }
        HleBuiltin::PthreadCreate => {
            // int pthread_create(pthread_t *thread, const pthread_attr_t *attr, void *(*start)(void *), void *arg)
            let mut attr = pthread::ATTR_DEFAULT;
            if x1 != 0 && uc.mem_read(x1, &mut attr).is_err() {
                attr = pthread::ATTR_DEFAULT;
            }
            let detached = (u32::from(attr[0]) & pthread::FLAG_DETACHED) != 0;
            let coop_enabled = get_state(uc.get_data_mut()).2.coop.enabled;
            if coop_enabled {
                let (pid, tid, parent_tid) = {
                    let (_, _, vfs) = get_state(uc.get_data_mut());
                    let tid = vfs.coop.alloc_tid(vfs.pid);
                    (vfs.pid, tid, vfs.tid)
                };
                let mem = std::mem::replace(get_state(uc.get_data_mut()).1, MemoryManager::new(0, 0));
                let mut mem = mem;
                let handle = pthread::create(uc, &mut mem, (pid, tid), &attr);
                *get_state(uc.get_data_mut()).1 = mem;
                match handle {
                    Some(handle) => {
                        let from_tls = match uc.reg_read(RegisterARM64::TPIDR_EL0).unwrap_or(0) {
                            0 => crate::cpu::TLS_BASE,
                            v => v,
                        };
                        let stack_top = pthread::activate(uc, handle, from_tls);
                        let stack_base = read_guest_u64(uc, handle + pthread::PTHREAD_ATTR + 8);
                        let tls = pthread::tls_of(handle);
                        let errno_addr = tls + 0x2000;
                        let retval_slot = stack_top + 0x10;
                        let _ = uc.mem_write(retval_slot, &0u64.to_le_bytes());
                        let stub_frame = (stack_top - PTHREAD_CREATE_FRAME_SIZE, retval_slot);
                        let mut ctx = crate::backend::GenericCpuContext {
                            x: [0; 31],
                            sp: stack_top,
                            pc: PTHREAD_CREATE_STUB_ADDR,
                            pstate: 0,
                            tpidr_el0: tls,
                            q: [0; 32],
                            fpcr: 0,
                            fpsr: 0,
                        };
                        ctx.x[0] = x3; // arg
                        ctx.x[1] = x2; // start_routine
                        ctx.x[2] = retval_slot;
                        ctx.x[30] = crate::cpu::RET_MAGIC_ADDR;
                        {
                            let (_, _, vfs) = get_state(uc.get_data_mut());
                            vfs.inherit_thread_state(parent_tid, tid);
                            vfs.coop.spawn_pthread(
                                tid,
                                handle,
                                x2,
                                x3,
                                stack_base,
                                stack_top,
                                tls,
                                errno_addr,
                                retval_slot,
                                stub_frame,
                                detached,
                                ctx,
                            );
                        }
                        if x0 != 0 {
                            let _ = uc.mem_write(x0, &handle.to_le_bytes());
                        }
                        0
                    }
                    None => 11, // EAGAIN
                }
            } else {
                // The thread runs at a safe point, or when somebody joins it.
                let (table, mem, vfs) = get_state(uc.get_data_mut());
                let tid = vfs.pid + (table.next_pthread_tid - 0x1000) as u32;
                table.next_pthread_tid += 1;
                let pid = vfs.pid;
                let mut mem = std::mem::replace(mem, MemoryManager::new(0, 0));
                let handle = pthread::create(uc, &mut mem, (pid, tid), &attr);
                let (table, mem_slot, vfs) = get_state(uc.get_data_mut());
                *mem_slot = mem;
                match handle {
                    Some(handle) => {
                        vfs.inherit_thread_state(vfs.tid, tid);
                        if x2 != 0 {
                            table.pending_threads.insert(handle, PendingThread { start: x2, arg: x3, tid });
                        }
                        if detached {
                            table.threads.detached.insert(handle);
                        }
                        if x0 != 0 {
                            let _ = uc.mem_write(x0, &handle.to_le_bytes());
                        }
                        0
                    }
                    None => 11, // EAGAIN
                }
            }
        }
        HleBuiltin::PthreadEqual => u64::from(x0 == x1),
        HleBuiltin::PthreadAttr(op) => pthread::attr_call(uc, op, [x0, x1, x2]),
        ref which @ (HleBuiltin::PthreadGettid
        | HleBuiltin::PthreadKill
        | HleBuiltin::PthreadSetname
        | HleBuiltin::PthreadGetname
        | HleBuiltin::PthreadGetattr) => {
            let (_, _, vfs) = get_state(uc.get_data_mut());
            let vfs = vfs as *const VirtualFs;
            // SAFETY: `tid_of` only reads registers and guest memory, which leaves `vfs` alone.
            let tid = pthread::tid_of(uc, unsafe { &*vfs }, x0);
            // A thread that has ended keeps its attributes until it is joined.
            let ended = get_state(uc.get_data_mut()).0.threads.finished.contains_key(&x0);
            let tid = match which {
                HleBuiltin::PthreadGetattr if ended => Some(0),
                _ => tid,
            };
            match (which, tid) {
                (HleBuiltin::PthreadGettid, None) => u64::MAX,
                (HleBuiltin::PthreadGettid, Some(tid)) => tid.into(),
                (HleBuiltin::PthreadKill | HleBuiltin::PthreadGetattr, None) => 3, // ESRCH
                (_, None) => 2, // ENOENT: no /proc/self/task/<tid>
                (HleBuiltin::PthreadKill, Some(tid)) => {
                    let pid = get_state(uc.get_data_mut()).2.pid;
                    let args = [pid.into(), tid.into(), x1, 0, 0, 0];
                    match refused_by_seccomp(uc, get_state, sys::SYS_TGKILL, args, Failure::ErrorNumber) {
                        Some(ret) => ret,
                        None => {
                            let r = sys::dispatch_syscall(uc, sys::SYS_TGKILL, args, &mut |d| {
                                let (_, mem, vfs) = get_state(d);
                                (mem, vfs)
                            });
                            (-r) as u64
                        }
                    }
                }
                (HleBuiltin::PthreadSetname, Some(tid)) => {
                    let name = read_guest_cstr_bytes(uc, x1, 64);
                    let refused = if name.len() < 16 { own_name(uc, get_state, tid, 15, x1) } else { None };
                    if name.len() >= 16 {
                        34 // ERANGE
                    } else if let Some(ret) = refused {
                        ret
                    } else {
                        get_state(uc.get_data_mut()).2.set_thread_comm(tid, &name);
                        0
                    }
                }
                (HleBuiltin::PthreadGetname, Some(_)) if x2 < 16 => 34,
                (HleBuiltin::PthreadGetname, Some(tid)) => match own_name(uc, get_state, tid, 16, x1) {
                    Some(ret) => ret,
                    None => {
                        let vfs = &get_state(uc.get_data_mut()).2;
                        let mut name = vfs.thread_comm(tid).as_bytes().to_vec();
                        name.push(0);
                        let _ = uc.mem_write(x1, &name);
                        0
                    }
                },
                (_, Some(tid)) => {
                    let (table, mem, vfs) = get_state(uc.get_data_mut());
                    let detached = table.threads.detached.contains(&x0);
                    let (mem, vfs) = (mem as *const MemoryManager, vfs as *const VirtualFs);
                    // SAFETY: as above.
                    let mut attr = pthread::attr_of(uc, unsafe { &*mem }, unsafe { &*vfs }, x0, tid);
                    attr[0] |= u8::from(detached);
                    let _ = uc.mem_write(x1, &attr);
                    0
                }
            }
        }
        HleBuiltin::PthreadJoin => {
            // int pthread_join(pthread_t thread, void **retval)
            if get_state(uc.get_data_mut()).2.coop.enabled {
                enum CoopJoinOutcome {
                    Block,
                    Finished(u64, bool),
                    Error(u64),
                    Unknown,
                }
                let outcome = {
                    let (_, _, vfs) = get_state(uc.get_data_mut());
                    if let Some(&target_tid) = vfs.coop.handle_to_tid.get(&x0) {
                        if target_tid == vfs.tid {
                            CoopJoinOutcome::Error(35) // EDEADLK
                        } else if let Some(t) = vfs.coop.threads.get_mut(&target_tid) {
                            if t.detached || t.joined {
                                CoopJoinOutcome::Error(22) // EINVAL
                            } else {
                                match &t.state {
                                    crate::os::coop::CoopThreadState::Exited { retval } => {
                                        let rv = *retval;
                                        let is_main = t.is_main;
                                        t.joined = true;
                                        CoopJoinOutcome::Finished(rv, !is_main)
                                    }
                                    crate::os::coop::CoopThreadState::Abandoned { .. } => {
                                        let is_main = t.is_main;
                                        t.joined = true;
                                        CoopJoinOutcome::Finished(0, !is_main)
                                    }
                                    _ => {
                                        vfs.coop.request_yield(
                                            crate::os::coop::CoopYieldKind::BlockJoin {
                                                target_handle: x0,
                                                retval_out: x1,
                                            },
                                            true,
                                        );
                                        CoopJoinOutcome::Block
                                    }
                                }
                            }
                        } else {
                            CoopJoinOutcome::Unknown
                        }
                    } else {
                        CoopJoinOutcome::Unknown
                    }
                };
                match outcome {
                    CoopJoinOutcome::Block => {
                        let _ = uc.stop();
                        0
                    }
                    CoopJoinOutcome::Finished(retval, release) => {
                        if release {
                            let mem = std::mem::replace(
                                get_state(uc.get_data_mut()).1,
                                MemoryManager::new(0, 0),
                            );
                            let mut mem = mem;
                            pthread::release(uc, &mut mem, x0);
                            *get_state(uc.get_data_mut()).1 = mem;
                        }
                        if x1 != 0 {
                            let _ = uc.mem_write(x1, &retval.to_le_bytes());
                        }
                        0
                    }
                    CoopJoinOutcome::Error(e) => e,
                    CoopJoinOutcome::Unknown => {
                        if x1 != 0 {
                            let _ = uc.mem_write(x1, &0u64.to_le_bytes());
                        }
                        0
                    }
                }
            } else {
            enum JoinAction {
                /// Run the still-pending thread now on the caller's stack (join-on-demand).
                RunNow(PendingThread),
                /// Thread already finished at a safe point: return its stored retval.
                Finished(u64),
                /// Error code (EINVAL for detached threads).
                Error(u64),
                /// Unknown / abandoned thread: legacy non-blocking `*retval = NULL`, rc 0.
                Legacy,
            }
            let cur_sp = uc.reg_read(RegisterARM64::SP).unwrap_or(0);
            let action = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                while let Some(&(frame_sp, _)) = table.pthread_exit_stack.last() {
                    let live = vfs.process.joined_threads.iter().any(|j| j.frame == frame_sp);
                    if !live && frame_sp < cur_sp {
                        table.pthread_exit_stack.pop();
                    } else {
                        break;
                    }
                }
                if table.threads.auto_run && table.threads.detached.contains(&x0) {
                    JoinAction::Error(22) // EINVAL: thread is detached
                } else if let Some(thread) = table.pending_threads.remove(&x0) {
                    JoinAction::RunNow(thread)
                } else if let Some(retval) = table.threads.finished.remove(&x0) {
                    JoinAction::Finished(retval)
                } else {
                    // An abandoned thread would block a real join forever; keep the legacy
                    // non-blocking result instead.
                    table.threads.abandoned.remove(&x0);
                    JoinAction::Legacy
                }
            };
            match action {
                JoinAction::RunNow(thread) => {
                    // The thread runs here, on its own stack and TLS, until the `svc` at the end of
                    // the stub switches back ([`sys::end_joined_thread`]).
                    let from_tls = uc.reg_read(RegisterARM64::TPIDR_EL0).unwrap_or(0);
                    let stack = pthread::activate(uc, x0, from_tls);
                    let frame = stack - PTHREAD_CREATE_FRAME_SIZE;
                    let retval_slot = if x1 != 0 { x1 } else { stack + 0x10 };
                    let (table, _, vfs) = get_state(uc.get_data_mut());
                    vfs.process.joined_threads.push(crate::os::process::JoinedThread {
                        frame,
                        handle: x0,
                        tid: thread.tid,
                        caller_tid: vfs.tid,
                        caller_sp: cur_sp,
                        caller_tls: from_tls,
                    });
                    vfs.tid = thread.tid;
                    table.pthread_exit_stack.push((frame, retval_slot));
                    for (reg, value) in [
                        (RegisterARM64::X0, thread.arg),
                        (RegisterARM64::X1, thread.start),
                        (RegisterARM64::X2, retval_slot),
                        (RegisterARM64::SP, stack),
                        (RegisterARM64::TPIDR_EL0, pthread::tls_of(x0)),
                        (RegisterARM64::PC, PTHREAD_CREATE_STUB_ADDR),
                    ] {
                        let _ = uc.reg_write(reg, value);
                    }
                    return;
                }
                JoinAction::Finished(retval) => {
                    let mem = get_state(uc.get_data_mut()).1;
                    let mut mem = std::mem::replace(mem, MemoryManager::new(0, 0));
                    pthread::release(uc, &mut mem, x0);
                    *get_state(uc.get_data_mut()).1 = mem;
                    if x1 != 0 {
                        let _ = uc.mem_write(x1, &retval.to_le_bytes());
                    }
                    0
                }
                JoinAction::Error(rc) => rc,
                JoinAction::Legacy => {
                    if x1 != 0 {
                        let _ = uc.mem_write(x1, &0u64.to_le_bytes());
                    }
                    0
                }
            }
            }
        }
        HleBuiltin::PthreadDetach => {
            let (table, _, vfs) = get_state(uc.get_data_mut());
            if vfs.coop.enabled {
                vfs.coop.detach_handle(x0)
            } else if table.threads.auto_run {
                // POSIX: the thread still runs; it just can no longer be joined.
                if table.pending_threads.contains_key(&x0) || table.threads.running == Some(x0) {
                    table.threads.detached.insert(x0);
                    0
                } else if table.threads.finished.remove(&x0).is_some()
                    || table.threads.abandoned.remove(&x0)
                {
                    0
                } else {
                    3 // ESRCH
                }
            } else {
                // Legacy join-only model: a detached thread is never joined, so drop it.
                table.pending_threads.remove(&x0);
                0
            }
        }
        HleBuiltin::PthreadMutexattrInit => {
            if x0 != 0 {
                let _ = uc.mem_write(x0, &0i32.to_le_bytes());
            }
            0
        }
        HleBuiltin::PthreadMutexattrSettype => {
            if x0 == 0 || crate::os::coop::MutexKind::from_bionic(x1 as i32).is_none() {
                22 // EINVAL
            } else {
                let _ = uc.mem_write(x0, &(x1 as i32).to_le_bytes());
                0
            }
        }
        HleBuiltin::PthreadMutexattrDestroy => 0,
        HleBuiltin::PthreadMutexInit => {
            let kind = if x1 != 0 {
                let mut raw = [0u8; 4];
                if uc.mem_read(x1, &mut raw).is_ok() {
                    crate::os::coop::MutexKind::from_bionic(i32::from_le_bytes(raw))
                        .unwrap_or_default()
                } else {
                    Default::default()
                }
            } else {
                Default::default()
            };
            let (_, _, vfs) = get_state(uc.get_data_mut());
            if vfs.coop.enabled && x0 != 0 {
                vfs.coop.mutex_init(x0, kind);
            }
            0
        }
        HleBuiltin::PthreadMutexLock => {
            let mut block = false;
            let ret = {
                let (_, _, vfs) = get_state(uc.get_data_mut());
                if !vfs.coop.enabled || x0 == 0 {
                    0
                } else {
                    let tid = vfs.tid;
                    match vfs.coop.mutex_lock(x0, tid) {
                        crate::os::coop::LockResult::Acquired => 0,
                        crate::os::coop::LockResult::WouldBlock => {
                            vfs.coop.request_yield(
                                crate::os::coop::CoopYieldKind::BlockMutex { mutex_addr: x0 },
                                true,
                            );
                            block = true;
                            0
                        }
                        crate::os::coop::LockResult::Error(e) => e,
                    }
                }
            };
            if block {
                let _ = uc.stop();
            }
            ret
        }
        HleBuiltin::PthreadMutexTrylock => {
            let (_, _, vfs) = get_state(uc.get_data_mut());
            if !vfs.coop.enabled || x0 == 0 {
                0
            } else {
                let tid = vfs.tid;
                vfs.coop.mutex_trylock(x0, tid)
            }
        }
        HleBuiltin::PthreadMutexUnlock => {
            let (_, _, vfs) = get_state(uc.get_data_mut());
            if !vfs.coop.enabled || x0 == 0 {
                0
            } else {
                let tid = vfs.tid;
                vfs.coop.mutex_unlock(x0, tid)
            }
        }
        HleBuiltin::PthreadMutexDestroy => {
            let (_, _, vfs) = get_state(uc.get_data_mut());
            if !vfs.coop.enabled || x0 == 0 {
                0
            } else {
                vfs.coop.mutex_destroy(x0)
            }
        }
        HleBuiltin::PthreadCondattrInit => {
            if x0 != 0 {
                let _ = uc.mem_write(x0, &0i32.to_le_bytes()); // CLOCK_REALTIME
            }
            0
        }
        HleBuiltin::PthreadCondattrSetclock => {
            let clk = x1 as i32;
            if x0 == 0 || !matches!(clk, 0 | 1) {
                22 // EINVAL
            } else {
                let _ = uc.mem_write(x0, &clk.to_le_bytes());
                0
            }
        }
        HleBuiltin::PthreadCondattrGetclock => {
            if x0 == 0 || x1 == 0 {
                22
            } else {
                let mut raw = [0u8; 4];
                let clk = if uc.mem_read(x0, &mut raw).is_ok() {
                    i32::from_le_bytes(raw)
                } else {
                    0
                };
                let _ = uc.mem_write(x1, &clk.to_le_bytes());
                0
            }
        }
        HleBuiltin::PthreadCondattrDestroy => 0,
        HleBuiltin::PthreadCondInit => {
            let clk = if x1 != 0 {
                let mut raw = [0u8; 4];
                if uc.mem_read(x1, &mut raw).is_ok() {
                    i32::from_le_bytes(raw)
                } else {
                    0
                }
            } else {
                0
            };
            let (_, _, vfs) = get_state(uc.get_data_mut());
            if vfs.coop.enabled && x0 != 0 {
                vfs.coop.cond_init(x0, clk);
            }
            0
        }
        which @ (HleBuiltin::PthreadCondWait | HleBuiltin::PthreadCondTimedwait) => {
            let is_timed = matches!(which, HleBuiltin::PthreadCondTimedwait);
            let coop_enabled = get_state(uc.get_data_mut()).2.coop.enabled;
            if !coop_enabled || x0 == 0 || x1 == 0 {
                0
            } else {
                let mut deadline_ns = None;
                let mut immediate_timeout = false;
                if is_timed {
                    let mut ts = [0u8; 16];
                    if x2 == 0 || uc.mem_read(x2, &mut ts).is_err() {
                        return {
                            let _ = uc.reg_write(RegisterARM64::X0, 22);
                        };
                    }
                    let sec = i64::from_le_bytes(ts[0..8].try_into().unwrap_or([0; 8]));
                    let nsec = i64::from_le_bytes(ts[8..16].try_into().unwrap_or([0; 8]));
                    if sec < 0 || !(0..1_000_000_000).contains(&nsec) {
                        let _ = uc.reg_write(RegisterARM64::X0, 22);
                        return;
                    }
                    let abs_ns = (sec as u64)
                        .saturating_mul(1_000_000_000)
                        .saturating_add(nsec as u64);
                    let (_, _, vfs) = get_state(uc.get_data_mut());
                    let clk = vfs.coop.cond_clock_id(x0);
                    let now_clk = vfs.current_clock_ns_for_id(clk).unwrap_or_else(|_| vfs.clock_nanos());
                    let delta = abs_ns.saturating_sub(now_clk);
                    if delta == 0 {
                        immediate_timeout = true;
                    } else {
                        deadline_ns = Some(vfs.clock_nanos().saturating_add(delta));
                    }
                }
                if immediate_timeout {
                    110 // ETIMEDOUT
                } else {
                    {
                        let (_, _, vfs) = get_state(uc.get_data_mut());
                        let tid = vfs.tid;
                        vfs.coop.cond_wait(x0, x1, tid, deadline_ns);
                    }
                    let _ = uc.stop();
                    0
                }
            }
        }
        HleBuiltin::PthreadCondSignal => {
            let (_, _, vfs) = get_state(uc.get_data_mut());
            if vfs.coop.enabled && x0 != 0 {
                vfs.coop.cond_signal(x0, false);
            }
            0
        }
        HleBuiltin::PthreadCondBroadcast => {
            let (_, _, vfs) = get_state(uc.get_data_mut());
            if vfs.coop.enabled && x0 != 0 {
                vfs.coop.cond_signal(x0, true);
            }
            0
        }
        HleBuiltin::PthreadCondDestroy => {
            let (_, _, vfs) = get_state(uc.get_data_mut());
            if vfs.coop.enabled && x0 != 0 {
                vfs.coop.cond_destroy(x0)
            } else {
                0
            }
        }
        HleBuiltin::PthreadRwlockInit => {
            let (_, _, vfs) = get_state(uc.get_data_mut());
            if vfs.coop.enabled && x0 != 0 {
                vfs.coop.rwlock_init(x0);
            }
            0
        }
        HleBuiltin::PthreadRwlockRdlock => {
            let mut block = false;
            {
                let (_, _, vfs) = get_state(uc.get_data_mut());
                if vfs.coop.enabled && x0 != 0 {
                    let tid = vfs.tid;
                    if vfs.coop.rwlock_rdlock(x0, tid) == crate::os::coop::LockResult::WouldBlock {
                        vfs.coop.request_yield(
                            crate::os::coop::CoopYieldKind::BlockRwLock {
                                rwlock_addr: x0,
                                writer: false,
                            },
                            true,
                        );
                        block = true;
                    }
                }
            }
            if block {
                let _ = uc.stop();
            }
            0
        }
        HleBuiltin::PthreadRwlockTryrdlock => {
            let (_, _, vfs) = get_state(uc.get_data_mut());
            if vfs.coop.enabled && x0 != 0 {
                vfs.coop.rwlock_tryrdlock(x0)
            } else {
                0
            }
        }
        HleBuiltin::PthreadRwlockWrlock => {
            let mut block = false;
            {
                let (_, _, vfs) = get_state(uc.get_data_mut());
                if vfs.coop.enabled && x0 != 0 {
                    let tid = vfs.tid;
                    if vfs.coop.rwlock_wrlock(x0, tid) == crate::os::coop::LockResult::WouldBlock {
                        vfs.coop.request_yield(
                            crate::os::coop::CoopYieldKind::BlockRwLock {
                                rwlock_addr: x0,
                                writer: true,
                            },
                            true,
                        );
                        block = true;
                    }
                }
            }
            if block {
                let _ = uc.stop();
            }
            0
        }
        HleBuiltin::PthreadRwlockTrywrlock => {
            let (_, _, vfs) = get_state(uc.get_data_mut());
            if vfs.coop.enabled && x0 != 0 {
                let tid = vfs.tid;
                vfs.coop.rwlock_trywrlock(x0, tid)
            } else {
                0
            }
        }
        HleBuiltin::PthreadRwlockUnlock => {
            let (_, _, vfs) = get_state(uc.get_data_mut());
            if vfs.coop.enabled && x0 != 0 {
                let tid = vfs.tid;
                vfs.coop.rwlock_unlock(x0, tid)
            } else {
                0
            }
        }
        HleBuiltin::PthreadRwlockDestroy => {
            let (_, _, vfs) = get_state(uc.get_data_mut());
            if vfs.coop.enabled && x0 != 0 {
                vfs.coop.rwlock_destroy(x0)
            } else {
                0
            }
        }
        HleBuiltin::SemInit => {
            // int sem_init(sem_t *sem, int pshared, unsigned int value)
            let (_, _, vfs) = get_state(uc.get_data_mut());
            if x0 != 0 {
                vfs.coop.sem_init(x0, x2 as u32);
            }
            0
        }
        HleBuiltin::SemDestroy => {
            let (_, _, vfs) = get_state(uc.get_data_mut());
            if x0 != 0 {
                vfs.coop.sem_destroy(x0)
            } else {
                0
            }
        }
        which @ (HleBuiltin::SemWait | HleBuiltin::SemTimedwait) => {
            let is_timed = matches!(which, HleBuiltin::SemTimedwait);
            let (errno_addr, coop_enabled) = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                (table.errno_addr, vfs.coop.enabled)
            };
            if x0 == 0 {
                c_errno_ret(uc, errno_addr, -22)
            } else if !coop_enabled {
                let (_, _, vfs) = get_state(uc.get_data_mut());
                let _ = vfs.coop.sem_trywait(x0);
                0
            } else {
                let mut deadline_ns = None;
                if is_timed {
                    let mut ts = [0u8; 16];
                    if x1 == 0 || uc.mem_read(x1, &mut ts).is_err() {
                        return {
                            let r = c_errno_ret(uc, errno_addr, -22);
                            let _ = uc.reg_write(RegisterARM64::X0, r);
                        };
                    }
                    let sec = i64::from_le_bytes(ts[0..8].try_into().unwrap_or([0; 8]));
                    let nsec = i64::from_le_bytes(ts[8..16].try_into().unwrap_or([0; 8]));
                    if sec < 0 || !(0..1_000_000_000).contains(&nsec) {
                        let r = c_errno_ret(uc, errno_addr, -22);
                        let _ = uc.reg_write(RegisterARM64::X0, r);
                        return;
                    }
                    let abs_ns = (sec as u64)
                        .saturating_mul(1_000_000_000)
                        .saturating_add(nsec as u64);
                    let (_, _, vfs) = get_state(uc.get_data_mut());
                    let rt = vfs.realtime_clock_nanos();
                    let delta = abs_ns.saturating_sub(rt);
                    if delta == 0 {
                        if vfs.coop.sem_trywait(x0) {
                            let _ = uc.reg_write(RegisterARM64::X0, 0);
                            return;
                        }
                        let r = c_errno_ret(uc, errno_addr, -110); // ETIMEDOUT
                        let _ = uc.reg_write(RegisterARM64::X0, r);
                        return;
                    }
                    deadline_ns = Some(vfs.clock_nanos().saturating_add(delta));
                }
                let acquired = {
                    let (_, _, vfs) = get_state(uc.get_data_mut());
                    let tid = vfs.tid;
                    vfs.coop.sem_wait(x0, tid, deadline_ns)
                };
                if !acquired {
                    let _ = uc.stop();
                }
                0
            }
        }
        HleBuiltin::SemTrywait => {
            let (errno_addr, ok) = {
                let (table, _, vfs) = get_state(uc.get_data_mut());
                (table.errno_addr, x0 != 0 && vfs.coop.sem_trywait(x0))
            };
            if ok {
                0
            } else {
                c_errno_ret(uc, errno_addr, -11) // EAGAIN
            }
        }
        HleBuiltin::SemPost => {
            let (_, _, vfs) = get_state(uc.get_data_mut());
            if x0 != 0 {
                vfs.coop.sem_post(x0);
            }
            0
        }
        HleBuiltin::SemGetvalue => {
            let v = {
                let (_, _, vfs) = get_state(uc.get_data_mut());
                if x0 != 0 { vfs.coop.sem_getvalue(x0) } else { 0 }
            };
            if x1 != 0 {
                let _ = uc.mem_write(x1, &v.to_le_bytes());
            }
            0
        }
        HleBuiltin::PthreadExit => {
            // void pthread_exit(void *retval)
            let cur_sp = uc.reg_read(RegisterARM64::SP).unwrap_or(0);
            let frame = {
                let (table, _, _) = get_state(uc.get_data_mut());
                if let Some(&(frame_sp, _)) = table.pthread_exit_stack.last() {
                    if cur_sp <= frame_sp {
                        table.pthread_exit_stack.pop()
                    } else {
                        None
                    }
                } else {
                    None
                }
            };
            if let Some((frame_sp, retval_slot)) = frame {
                let _ = uc.reg_write(RegisterARM64::SP, frame_sp);
                let _ = uc.reg_write(RegisterARM64::X19, retval_slot);
                let _ = uc.reg_write(RegisterARM64::X0, x0);
                let _ = uc.reg_write(RegisterARM64::PC, PTHREAD_EXIT_RESUME_ADDR);
                return;
            }
            // No join/thread frame (e.g. a thread routine invoked directly through the host
            // API, or the main thread exiting): end the current host-initiated call cleanly
            // with `retval` in X0 instead of stopping mid-flight (which surfaced as a timeout).
            let _ = uc.reg_write(RegisterARM64::X0, x0);
            let _ = uc.reg_write(RegisterARM64::PC, crate::cpu::RET_MAGIC_ADDR);
            return;
        }
        HleBuiltin::Setjmp => {
            // int setjmp(jmp_buf env) / int sigsetjmp(sigjmp_buf env, int savesigs)
            if x0 != 0 {
                let mut buf = [0u8; 21 * 8];
                for (i, &reg) in JMPBUF_REGS.iter().enumerate() {
                    let v = uc.reg_read(reg).unwrap_or(0);
                    buf[i * 8..(i + 1) * 8].copy_from_slice(&v.to_le_bytes());
                }
                let _ = uc.mem_write(x0, &buf);
            }
            0
        }
        HleBuiltin::Longjmp => {
            // void longjmp(jmp_buf env, int val) / void siglongjmp(sigjmp_buf env, int val)
            if x0 != 0 {
                let mut buf = [0u8; 21 * 8];
                if uc.mem_read(x0, &mut buf).is_ok() {
                    for (i, &reg) in JMPBUF_REGS.iter().enumerate() {
                        let v = u64::from_le_bytes(buf[i * 8..(i + 1) * 8].try_into().unwrap());
                        let _ = uc.reg_write(reg, v);
                    }
                    let target_pc = u64::from_le_bytes(buf[11 * 8..12 * 8].try_into().unwrap());
                    let val = if (x1 as i32) == 0 {
                        1u64
                    } else {
                        (x1 as i32) as i64 as u64
                    };
                    let _ = uc.reg_write(RegisterARM64::X0, val);
                    let _ = uc.reg_write(RegisterARM64::PC, target_pc);
                    return;
                }
            }
            0
        }
        HleBuiltin::Sigaction => {
            // bionic's LP64 `struct sigaction` is { int sa_flags; handler; mask; restorer }, the
            // kernel's { handler; flags; restorer; mask }.
            let errno_addr = get_state(uc.get_data_mut()).0.errno_addr;
            let mut raw = [0u8; 32];
            if x1 != 0 && uc.mem_read(x1, &mut raw).is_err() {
                c_errno_ret(uc, errno_addr, -14)
            } else {
                let word = |i: usize| u64::from_le_bytes(raw[i * 8..i * 8 + 8].try_into().unwrap());
                let new = (x1 != 0).then(|| crate::os::process::SigAction {
                    handler: word(1),
                    flags: word(0) & 0xffff_ffff,
                    restorer: word(3),
                    mask: word(2),
                });
                let (_, _, vfs) = get_state(uc.get_data_mut());
                match crate::os::syscall::set_sigaction(vfs, x0 as i32, new) {
                    Ok(old) => {
                        let mut out = [0u8; 32];
                        for (i, v) in [old.flags, old.handler, old.mask, old.restorer].iter().enumerate() {
                            out[i * 8..i * 8 + 8].copy_from_slice(&v.to_le_bytes());
                        }
                        if x2 != 0 && uc.mem_write(x2, &out).is_err() {
                            c_errno_ret(uc, errno_addr, -14)
                        } else {
                            0
                        }
                    }
                    Err(e) => c_errno_ret(uc, errno_addr, e),
                }
            }
        }
        HleBuiltin::Signal => {
            // sighandler_t signal(int signum, sighandler_t handler)
            let (table, _, vfs) = get_state(uc.get_data_mut());
            let errno_addr = table.errno_addr;
            const SA_RESTART: u64 = 0x1000_0000;
            let new = crate::os::process::SigAction {
                handler: x1,
                flags: SA_RESTART,
                ..Default::default()
            };
            match crate::os::syscall::set_sigaction(vfs, x0 as i32, Some(new)) {
                Ok(old) => old.handler,
                Err(e) => c_errno_ret(uc, errno_addr, e), // SIG_ERR is -1
            }
        }
        HleBuiltin::Sigprocmask => {
            // sigset_t is 8 bytes on LP64, the size the kernel takes.
            let args = [x0, x1, x2, 8, 0, 0];
            libc_syscall(uc, get_state, crate::os::syscall::SYS_RT_SIGPROCMASK, args)
        }
        HleBuiltin::Sigemptyset => {
            if x0 != 0 {
                let _ = uc.mem_write(x0, &0u64.to_le_bytes());
            }
            0
        }
        HleBuiltin::Sigfillset => {
            if x0 != 0 {
                let _ = uc.mem_write(x0, &(!0u64).to_le_bytes());
            }
            0
        }
        HleBuiltin::Sigaddset => {
            let sig = x1 as i32;
            if x0 != 0 && (1..=64).contains(&sig) {
                let cur = read_guest_u64(uc, x0);
                let _ = uc.mem_write(x0, &(cur | (1u64 << (sig - 1))).to_le_bytes());
            }
            0
        }
        HleBuiltin::Sigdelset => {
            let sig = x1 as i32;
            if x0 != 0 && (1..=64).contains(&sig) {
                let cur = read_guest_u64(uc, x0);
                let _ = uc.mem_write(x0, &(cur & !(1u64 << (sig - 1))).to_le_bytes());
            }
            0
        }
        HleBuiltin::Sigismember => {
            let sig = x1 as i32;
            if x0 != 0 && (1..=64).contains(&sig) {
                let cur = read_guest_u64(uc, x0);
                u64::from((cur & (1u64 << (sig - 1))) != 0)
            } else {
                0
            }
        }
        HleBuiltin::AAssetManagerFromJava => {
            // AAssetManager* AAssetManager_fromJava(JNIEnv* env, jobject assetManager)
            0xAA55_0001
        }
        HleBuiltin::AAssetManagerOpen => {
            // AAsset* AAssetManager_open(AAssetManager* mgr, const char* filename, int mode)
            let name = read_guest_cstr(uc, x1, 512);
            let trimmed = name.trim_start_matches('/');
            let candidates = [
                format!("/assets/{trimmed}"),
                format!("/{trimmed}"),
                name.clone(),
            ];
            let (table, mem, vfs) = get_state(uc.get_data_mut());
            let mut found = None;
            for cand in &candidates {
                let fd = vfs.open(cand, mem);
                if fd >= 0 {
                    let fd = fd as i32;
                    let mut all = Vec::new();
                    loop {
                        match vfs.read(fd, 65536) {
                            Ok(chunk) if !chunk.is_empty() => all.extend_from_slice(&chunk),
                            _ => break,
                        }
                    }
                    let _ = vfs.close(fd);
                    found = Some(all);
                    break;
                }
            }
            if let Some(data) = found {
                if let Ok(handle) = mem.alloc_heap(8) {
                    table.asset_streams.insert(
                        handle,
                        AssetStream {
                            data,
                            pos: 0,
                            guest_buf: None,
                        },
                    );
                    handle
                } else {
                    0
                }
            } else {
                0
            }
        }
        HleBuiltin::AAssetManagerOpenDir => {
            // AAssetDir* AAssetManager_openDir(AAssetManager* mgr, const char* dirName)
            let dir_name = read_guest_cstr(uc, x1, 512);
            let trimmed = dir_name.trim_matches('/');
            let vfs_dir = if trimmed.is_empty() {
                "/assets".to_string()
            } else {
                format!("/assets/{trimmed}")
            };
            let (table, mem, vfs) = get_state(uc.get_data_mut());
            let files: Vec<String> = vfs
                .list_dir(&vfs_dir)
                .unwrap_or_default()
                .into_iter()
                .filter(|(n, d_type)| n != "." && n != ".." && *d_type != 4)
                .map(|(n, _)| n)
                .collect();
            if let (Ok(handle), Ok(name_buf)) = (mem.alloc_heap(8), mem.alloc_heap(512)) {
                table.asset_dirs.insert(
                    handle,
                    AssetDirStream {
                        files,
                        cursor: 0,
                        name_buf,
                    },
                );
                handle
            } else {
                0
            }
        }
        HleBuiltin::AAssetRead => {
            // int AAsset_read(AAsset* asset, void* buf, size_t count)
            let chunk = {
                let (table, _, _) = get_state(uc.get_data_mut());
                if let Some(st) = table.asset_streams.get_mut(&x0) {
                    let avail = st.data.len().saturating_sub(st.pos);
                    let n = (x2 as usize).min(avail);
                    let slice = st.data[st.pos..st.pos + n].to_vec();
                    st.pos += n;
                    Some(slice)
                } else {
                    None
                }
            };
            if let Some(bytes) = chunk {
                if !bytes.is_empty() && x1 != 0 {
                    let _ = uc.mem_write(x1, &bytes);
                }
                bytes.len() as u64
            } else {
                (-1i64) as u64
            }
        }
        HleBuiltin::AAssetSeek => {
            // off_t AAsset_seek(AAsset* asset, off_t offset, int whence)
            let (table, _, _) = get_state(uc.get_data_mut());
            if let Some(st) = table.asset_streams.get_mut(&x0) {
                let off = x1 as i64;
                let base = match x2 as i32 {
                    0 => 0i64,
                    1 => st.pos as i64,
                    2 => st.data.len() as i64,
                    _ => return,
                };
                let next = base.saturating_add(off).clamp(0, st.data.len() as i64) as usize;
                st.pos = next;
                next as u64
            } else {
                (-1i64) as u64
            }
        }
        HleBuiltin::AAssetGetLength => {
            let (table, _, _) = get_state(uc.get_data_mut());
            table
                .asset_streams
                .get(&x0)
                .map(|st| st.data.len() as u64)
                .unwrap_or(0)
        }
        HleBuiltin::AAssetGetRemainingLength => {
            let (table, _, _) = get_state(uc.get_data_mut());
            table
                .asset_streams
                .get(&x0)
                .map(|st| st.data.len().saturating_sub(st.pos) as u64)
                .unwrap_or(0)
        }
        HleBuiltin::AAssetGetBuffer => {
            let existing_or_alloc = {
                let (table, mem, _) = get_state(uc.get_data_mut());
                if let Some(st) = table.asset_streams.get_mut(&x0) {
                    if let Some(ptr) = st.guest_buf {
                        Some((ptr, None))
                    } else if let Ok(ptr) = mem.alloc_heap(st.data.len().max(1) as u64) {
                        st.guest_buf = Some(ptr);
                        Some((ptr, Some(st.data.clone())))
                    } else {
                        None
                    }
                } else {
                    None
                }
            };
            match existing_or_alloc {
                Some((ptr, Some(bytes))) => {
                    if !bytes.is_empty() {
                        let _ = uc.mem_write(ptr, &bytes);
                    }
                    ptr
                }
                Some((ptr, None)) => ptr,
                None => 0,
            }
        }
        HleBuiltin::AAssetClose => {
            let (table, mem, _) = get_state(uc.get_data_mut());
            if let Some(st) = table.asset_streams.remove(&x0) {
                if let Some(ptr) = st.guest_buf {
                    mem.free_heap(ptr);
                }
            }
            mem.free_heap(x0);
            0
        }
        HleBuiltin::AAssetDirGetNextFileName => {
            let next = {
                let (table, _, _) = get_state(uc.get_data_mut());
                if let Some(dir) = table.asset_dirs.get_mut(&x0) {
                    if dir.cursor < dir.files.len() {
                        let name = dir.files[dir.cursor].clone();
                        dir.cursor += 1;
                        Some((dir.name_buf, name))
                    } else {
                        None
                    }
                } else {
                    None
                }
            };
            if let Some((buf, name)) = next {
                let mut bytes = name.into_bytes();
                bytes.truncate(511);
                bytes.push(0);
                let _ = uc.mem_write(buf, &bytes);
                buf
            } else {
                0
            }
        }
        HleBuiltin::AAssetDirRewind => {
            let (table, _, _) = get_state(uc.get_data_mut());
            if let Some(dir) = table.asset_dirs.get_mut(&x0) {
                dir.cursor = 0;
            }
            0
        }
        HleBuiltin::AAssetDirClose => {
            let (table, mem, _) = get_state(uc.get_data_mut());
            if let Some(dir) = table.asset_dirs.remove(&x0) {
                mem.free_heap(dir.name_buf);
            }
            mem.free_heap(x0);
            0
        }
        HleBuiltin::Adler32 => {
            // uLong adler32(uLong adler, const Bytef *buf, uInt len)
            if x1 == 0 {
                1
            } else {
                let len = (x2 as u32 as usize).min(64 * 1024 * 1024);
                let mut buf = vec![0u8; len];
                if uc.mem_read(x1, &mut buf).is_ok() {
                    zlib_adler32(x0 as u32, &buf) as u64
                } else {
                    x0 as u32 as u64
                }
            }
        }
        HleBuiltin::CompressBound => {
            // uLong compressBound(uLong sourceLen)
            use crate::loader::stock_zlib as sz;
            match usize::try_from(x0) {
                Ok(len) => unsafe { sz::z_compressBound_z(len) as u64 },
                Err(_) => u64::MAX,
            }
        }
        b @ (HleBuiltin::Compress | HleBuiltin::Compress2) => {
            // int compress2(Bytef *dest, uLongf *destLen, const Bytef *source, uLong sourceLen, int level)
            use crate::loader::stock_zlib as sz;
            let level = if matches!(b, HleBuiltin::Compress2) {
                x4 as i32
            } else {
                sz::Z_DEFAULT_COMPRESSION
            };
            let mut dest_cap_bytes = [0u8; 8];
            if x0 == 0 || x1 == 0 || uc.mem_read(x1, &mut dest_cap_bytes).is_err() {
                (sz::Z_STREAM_ERROR as i64) as u64
            } else {
                let dest_cap = u64::from_le_bytes(dest_cap_bytes) as usize;
                let src_len = (x3 as usize).min(64 * 1024 * 1024);
                let mut src = vec![0u8; src_len];
                if src_len > 0 && (x2 == 0 || uc.mem_read(x2, &mut src).is_err()) {
                    (sz::Z_STREAM_ERROR as i64) as u64
                } else {
                    let bound = unsafe { sz::z_compressBound_z(src.len()) };
                    let work_cap = dest_cap.min(bound.max(64));
                    let mut out = vec![0u8; work_cap];
                    let mut dummy_out: u8 = 0;
                    let out_ptr = if out.is_empty() {
                        &mut dummy_out as *mut u8
                    } else {
                        out.as_mut_ptr()
                    };
                    let mut out_len = work_cap as std::ffi::c_ulong;
                    let rc = unsafe {
                        sz::z_compress2(
                            out_ptr,
                            &mut out_len,
                            src.as_ptr(),
                            src.len() as std::ffi::c_ulong,
                            level,
                        )
                    };
                    if rc == sz::Z_OK {
                        let written = (sz::ulong_to_u64(out_len) as usize).min(out.len());
                        if written > 0 && uc.mem_write(x0, &out[..written]).is_err() {
                            (sz::Z_STREAM_ERROR as i64) as u64
                        } else {
                            let _ = uc.mem_write(x1, &(written as u64).to_le_bytes());
                            0
                        }
                    } else {
                        (rc as i64) as u64
                    }
                }
            }
        }
        b @ (HleBuiltin::Uncompress | HleBuiltin::Uncompress2) => {
            // int uncompress(Bytef *dest, uLongf *destLen, const Bytef *source, uLong sourceLen)
            // int uncompress2(Bytef *dest, uLongf *destLen, const Bytef *source, uLong *sourceLen)
            use crate::loader::stock_zlib as sz;
            let is_v2 = matches!(b, HleBuiltin::Uncompress2);
            let mut dest_cap_bytes = [0u8; 8];
            let mut src_len_bytes = [0u8; 8];
            let ptrs_valid = x1 != 0
                && uc.mem_read(x1, &mut dest_cap_bytes).is_ok()
                && (!is_v2 || (x3 != 0 && uc.mem_read(x3, &mut src_len_bytes).is_ok()));
            if !ptrs_valid {
                (sz::Z_STREAM_ERROR as i64) as u64
            } else {
                let dest_cap = u64::from_le_bytes(dest_cap_bytes) as usize;
                let src_len = if is_v2 {
                    (u64::from_le_bytes(src_len_bytes) as usize).min(64 * 1024 * 1024)
                } else {
                    (x3 as usize).min(64 * 1024 * 1024)
                };
                if dest_cap > 0 && x0 == 0 {
                    (sz::Z_STREAM_ERROR as i64) as u64
                } else {
                    let mut src = vec![0u8; src_len];
                    if src_len > 0 && (x2 == 0 || uc.mem_read(x2, &mut src).is_err()) {
                        (sz::Z_STREAM_ERROR as i64) as u64
                    } else {
                        let work_cap = dest_cap.min(64 * 1024 * 1024);
                        let mut out = vec![0u8; work_cap];
                        let mut dummy_out: u8 = 0;
                        let out_ptr = if out.is_empty() {
                            &mut dummy_out as *mut u8
                        } else {
                            out.as_mut_ptr()
                        };
                        let mut out_len = work_cap as std::ffi::c_ulong;
                        let mut in_len = src.len() as std::ffi::c_ulong;
                        let rc = unsafe {
                            sz::z_uncompress2(out_ptr, &mut out_len, src.as_ptr(), &mut in_len)
                        };
                        let written = (sz::ulong_to_u64(out_len) as usize).min(out.len());
                        if written > 0 && uc.mem_write(x0, &out[..written]).is_err() {
                            (sz::Z_STREAM_ERROR as i64) as u64
                        } else {
                            let _ = uc.mem_write(x1, &(written as u64).to_le_bytes());
                            if is_v2 {
                                let _ =
                                    uc.mem_write(x3, &sz::ulong_to_u64(in_len).to_le_bytes());
                            }
                            (rc as i64) as u64
                        }
                    }
                }
            }
        }
        b @ (HleBuiltin::DeflateInit | HleBuiltin::DeflateInit2) => {
            // deflateInit_(strm, level, version, stream_size)
            // deflateInit2_(strm, level, method, windowBits, memLevel, strategy, version, stream_size)
            use crate::loader::stock_zlib as sz;
            if x0 == 0 {
                (sz::Z_STREAM_ERROR as i64) as u64
            } else {
                let level = x1 as i32;
                let (method, window_bits, mem_level, strategy) =
                    if matches!(b, HleBuiltin::DeflateInit2) {
                        (x2 as i32, x3 as i32, x4 as i32, x5 as i32)
                    } else {
                        (sz::Z_DEFLATED, 15, 8, sz::Z_DEFAULT_STRATEGY)
                    };
                match ZlibStreamState::new_deflate(level, method, window_bits, mem_level, strategy)
                {
                    Ok(stream) => {
                        let data_type = stream.raw.data_type;
                        let adler = sz::ulong_to_u64(stream.raw.adler);
                        let _ = uc.mem_write(x0 + 0x10, &0u64.to_le_bytes()); // total_in
                        let _ = uc.mem_write(x0 + 0x28, &0u64.to_le_bytes()); // total_out
                        let _ = uc.mem_write(x0 + 0x30, &0u64.to_le_bytes()); // msg
                        let _ = uc.mem_write(x0 + 0x38, &x0.to_le_bytes()); // state
                        let _ = uc.mem_write(x0 + 0x58, &data_type.to_le_bytes()); // data_type
                        let _ = uc.mem_write(x0 + 0x60, &adler.to_le_bytes()); // adler
                        get_state(uc.get_data_mut()).0.zlib_streams.insert(x0, stream);
                        0
                    }
                    Err(rc) => (rc as i64) as u64,
                }
            }
        }
        b @ (HleBuiltin::Deflate | HleBuiltin::Inflate) => {
            // int deflate(z_streamp strm, int flush) / int inflate(z_streamp strm, int flush)
            use crate::loader::stock_zlib as sz;
            let expect_deflate = matches!(b, HleBuiltin::Deflate);
            if x0 == 0 {
                (sz::Z_STREAM_ERROR as i64) as u64
            } else {
                let mut cur_in = read_guest_u64(uc, x0);
                let mut a_in = [0u8; 4];
                let mut rem_in = if uc.mem_read(x0 + 0x08, &mut a_in).is_ok() {
                    u32::from_le_bytes(a_in) as usize
                } else {
                    0
                };
                let mut cur_out = read_guest_u64(uc, x0 + 0x18);
                let mut a_out = [0u8; 4];
                let mut rem_out = if uc.mem_read(x0 + 0x20, &mut a_out).is_ok() {
                    u32::from_le_bytes(a_out) as usize
                } else {
                    0
                };
                let flush = x1 as i32;
                if cur_out == 0
                    || (rem_in > 0 && cur_in == 0)
                    || (expect_deflate && !(sz::Z_NO_FLUSH..=sz::Z_BLOCK).contains(&flush))
                {
                    (sz::Z_STREAM_ERROR as i64) as u64
                } else {
                    const CHUNK_CAP: usize = 4 * 1024 * 1024;
                    let mut last_meta: Option<(u64, u64, i32, u64)> = None;
                    let mut in_buf: Vec<u8> = Vec::new();
                    let mut out_buf: Vec<u8> = Vec::new();
                    let last_rc = loop {
                        let in_len = rem_in.min(CHUNK_CAP);
                        let out_len = rem_out.min(CHUNK_CAP);
                        in_buf.resize(in_len, 0);
                        if in_len > 0 && uc.mem_read(cur_in, &mut in_buf).is_err() {
                            break sz::Z_STREAM_ERROR;
                        }
                        out_buf.resize(out_len, 0);
                        let step_flush = if expect_deflate {
                            if in_len < rem_in {
                                sz::Z_NO_FLUSH
                            } else {
                                flush
                            }
                        } else if flush == sz::Z_FINISH && (in_len < rem_in || out_len < rem_out) {
                            sz::Z_NO_FLUSH
                        } else {
                            flush
                        };
                        let step_res = {
                            let (table, _, _) = get_state(uc.get_data_mut());
                            match table.zlib_streams.get_mut(&x0) {
                                Some(stream) if stream.is_deflate == expect_deflate => {
                                    Some(stream.step(&in_buf, &mut out_buf, step_flush))
                                }
                                _ => None,
                            }
                        };
                        let Some((consumed, produced, rc, total_in, total_out, data_type, adler)) =
                            step_res
                        else {
                            last_meta = None;
                            break sz::Z_STREAM_ERROR;
                        };
                        if produced > 0 && uc.mem_write(cur_out, &out_buf[..produced]).is_err() {
                            break sz::Z_STREAM_ERROR;
                        }
                        let had_more_in = in_len < rem_in;
                        let had_more_out = out_len < rem_out;
                        cur_in = cur_in.wrapping_add(consumed as u64);
                        rem_in = rem_in.saturating_sub(consumed);
                        cur_out = cur_out.wrapping_add(produced as u64);
                        rem_out = rem_out.saturating_sub(produced);
                        last_meta = Some((total_in, total_out, data_type, adler));
                        let finalize_rc = |code: i32| {
                            if !expect_deflate && flush == sz::Z_FINISH && code == sz::Z_OK {
                                sz::Z_BUF_ERROR
                            } else {
                                code
                            }
                        };
                        if rc != sz::Z_OK || rem_out == 0 {
                            break finalize_rc(rc);
                        }
                        if !expect_deflate
                            && ((flush == sz::Z_BLOCK && (data_type & 128) != 0)
                                || (flush == sz::Z_TREES && (data_type & (128 | 256)) != 0))
                        {
                            break sz::Z_OK;
                        }
                        if had_more_in || (produced == out_len && had_more_out) {
                            if consumed == 0 && produced == 0 {
                                break finalize_rc(rc);
                            }
                            continue;
                        }
                        break finalize_rc(rc);
                    };
                    if let Some((total_in, total_out, data_type, adler)) = last_meta {
                        let _ = uc.mem_write(x0, &cur_in.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x08, &(rem_in as u32).to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x10, &total_in.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x18, &cur_out.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x20, &(rem_out as u32).to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x28, &total_out.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x58, &data_type.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x60, &adler.to_le_bytes());
                    }
                    (last_rc as i64) as u64
                }
            }
        }
        HleBuiltin::DeflateEnd => {
            use crate::loader::stock_zlib as sz;
            if x0 == 0 {
                (sz::Z_STREAM_ERROR as i64) as u64
            } else {
                let removed = {
                    let (table, _, _) = get_state(uc.get_data_mut());
                    if table.zlib_streams.get(&x0).is_some_and(|s| s.is_deflate) {
                        table.zlib_streams.remove(&x0)
                    } else {
                        None
                    }
                };
                if let Some(stream) = removed {
                    let rc = stream.end();
                    let _ = uc.mem_write(x0 + 0x38, &0u64.to_le_bytes());
                    (rc as i64) as u64
                } else {
                    (sz::Z_STREAM_ERROR as i64) as u64
                }
            }
        }
        HleBuiltin::DeflateReset => {
            use crate::loader::stock_zlib as sz;
            if x0 == 0 {
                (sz::Z_STREAM_ERROR as i64) as u64
            } else {
                let res = {
                    let (table, _, _) = get_state(uc.get_data_mut());
                    match table.zlib_streams.get_mut(&x0) {
                        Some(stream) if stream.is_deflate => Some(stream.reset()),
                        _ => None,
                    }
                };
                if let Some((rc, data_type, adler)) = res {
                    if rc == sz::Z_OK {
                        let _ = uc.mem_write(x0 + 0x10, &0u64.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x28, &0u64.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x30, &0u64.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x58, &data_type.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x60, &adler.to_le_bytes());
                    }
                    (rc as i64) as u64
                } else {
                    (sz::Z_STREAM_ERROR as i64) as u64
                }
            }
        }
        HleBuiltin::DeflateBound => {
            // uLong deflateBound(z_streamp strm, uLong sourceLen)
            use crate::loader::stock_zlib as sz;
            let (table, _, _) = get_state(uc.get_data_mut());
            if let Some(stream) = table.zlib_streams.get_mut(&x0) {
                stream.deflate_bound(x1)
            } else {
                match usize::try_from(x1) {
                    Ok(len) => unsafe { sz::z_deflateBound_z(std::ptr::null_mut(), len) as u64 },
                    Err(_) => u64::MAX,
                }
            }
        }
        b @ (HleBuiltin::InflateInit | HleBuiltin::InflateInit2) => {
            // inflateInit_(strm, version, stream_size)
            // inflateInit2_(strm, windowBits, version, stream_size)
            use crate::loader::stock_zlib as sz;
            if x0 == 0 {
                (sz::Z_STREAM_ERROR as i64) as u64
            } else {
                let window_bits = if matches!(b, HleBuiltin::InflateInit2) {
                    x1 as i32
                } else {
                    15
                };
                match ZlibStreamState::new_inflate(window_bits) {
                    Ok(stream) => {
                        let data_type = stream.raw.data_type;
                        let adler = sz::ulong_to_u64(stream.raw.adler);
                        let _ = uc.mem_write(x0 + 0x10, &0u64.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x28, &0u64.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x30, &0u64.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x38, &x0.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x58, &data_type.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x60, &adler.to_le_bytes());
                        get_state(uc.get_data_mut()).0.zlib_streams.insert(x0, stream);
                        0
                    }
                    Err(rc) => (rc as i64) as u64,
                }
            }
        }
        HleBuiltin::InflateEnd => {
            use crate::loader::stock_zlib as sz;
            if x0 == 0 {
                (sz::Z_STREAM_ERROR as i64) as u64
            } else {
                let removed = {
                    let (table, _, _) = get_state(uc.get_data_mut());
                    if table.zlib_streams.get(&x0).is_some_and(|s| !s.is_deflate) {
                        table.zlib_streams.remove(&x0)
                    } else {
                        None
                    }
                };
                if let Some(stream) = removed {
                    let rc = stream.end();
                    let _ = uc.mem_write(x0 + 0x38, &0u64.to_le_bytes());
                    (rc as i64) as u64
                } else {
                    (sz::Z_STREAM_ERROR as i64) as u64
                }
            }
        }
        b @ (HleBuiltin::InflateReset | HleBuiltin::InflateReset2) => {
            use crate::loader::stock_zlib as sz;
            if x0 == 0 {
                (sz::Z_STREAM_ERROR as i64) as u64
            } else {
                let res = {
                    let (table, _, _) = get_state(uc.get_data_mut());
                    match table.zlib_streams.get_mut(&x0) {
                        Some(stream) if !stream.is_deflate => {
                            if matches!(b, HleBuiltin::InflateReset2) {
                                Some(stream.reset_inflate2(x1 as i32))
                            } else {
                                Some(stream.reset())
                            }
                        }
                        _ => None,
                    }
                };
                if let Some((rc, data_type, adler)) = res {
                    if rc == sz::Z_OK {
                        let _ = uc.mem_write(x0 + 0x10, &0u64.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x28, &0u64.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x30, &0u64.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x58, &data_type.to_le_bytes());
                        let _ = uc.mem_write(x0 + 0x60, &adler.to_le_bytes());
                    }
                    (rc as i64) as u64
                } else {
                    (sz::Z_STREAM_ERROR as i64) as u64
                }
            }
        }
        // ---- 轻量 libEGL / libGLESv2 桩（关联 DeviceProfile 输出设备匹配 GPU 指纹） ----
        HleBuiltin::EglGetDisplay => {
            get_state(uc.get_data_mut()).0.last_egl_error = 0x3000; // EGL_SUCCESS
            0x1
        }
        HleBuiltin::EglInitialize => {
            // EGLBoolean eglInitialize(EGLDisplay dpy, EGLint *major, EGLint *minor)
            if x0 == 0 {
                get_state(uc.get_data_mut()).0.last_egl_error = 0x3008; // EGL_BAD_DISPLAY
                0
            } else {
                get_state(uc.get_data_mut()).0.last_egl_error = 0x3000;
                if x1 != 0 {
                    let _ = uc.mem_write(x1, &1i32.to_le_bytes());
                }
                if x2 != 0 {
                    let _ = uc.mem_write(x2, &5i32.to_le_bytes());
                }
                1
            }
        }
        HleBuiltin::EglChooseConfig => {
            // EGLBoolean eglChooseConfig(dpy, attrib_list, EGLConfig *configs, EGLint config_size, EGLint *num_config)
            if x0 == 0 {
                get_state(uc.get_data_mut()).0.last_egl_error = 0x3008; // EGL_BAD_DISPLAY
                0
            } else if x4 == 0 {
                get_state(uc.get_data_mut()).0.last_egl_error = 0x300C; // EGL_BAD_PARAMETER
                0
            } else {
                get_state(uc.get_data_mut()).0.last_egl_error = 0x3000;
                if x2 != 0 && (x3 as i32) > 0 {
                    let _ = uc.mem_write(x2, &1u64.to_le_bytes());
                }
                let _ = uc.mem_write(x4, &1i32.to_le_bytes());
                1
            }
        }
        HleBuiltin::EglCreateContext => {
            if x0 == 0 {
                get_state(uc.get_data_mut()).0.last_egl_error = 0x3008;
                0
            } else {
                get_state(uc.get_data_mut()).0.last_egl_error = 0x3000;
                0x2
            }
        }
        HleBuiltin::EglCreatePbufferSurface => {
            if x0 == 0 {
                get_state(uc.get_data_mut()).0.last_egl_error = 0x3008;
                0
            } else {
                get_state(uc.get_data_mut()).0.last_egl_error = 0x3000;
                0x3
            }
        }
        HleBuiltin::EglMakeCurrent => {
            if x0 == 0 {
                get_state(uc.get_data_mut()).0.last_egl_error = 0x3008;
                0
            } else {
                get_state(uc.get_data_mut()).0.last_egl_error = 0x3000;
                1
            }
        }
        HleBuiltin::EglSimpleTrue => {
            get_state(uc.get_data_mut()).0.last_egl_error = 0x3000;
            1
        }
        HleBuiltin::EglGetError => {
            let table = get_state(uc.get_data_mut()).0;
            let err = table.last_egl_error;
            table.last_egl_error = 0x3000; // EGL_SUCCESS
            u64::from(err)
        }
        HleBuiltin::EglQueryString => {
            // const char *eglQueryString(EGLDisplay dpy, EGLint name)
            let name_id = x1 as u32;
            if x0 == 0 && name_id != 0x3055 {
                get_state(uc.get_data_mut()).0.last_egl_error = 0x3008; // EGL_BAD_DISPLAY
                0
            } else {
                let text_opt: Option<String> = {
                    let (table, _, vfs) = get_state(uc.get_data_mut());
                    let dev = vfs.device_profile();
                    match name_id {
                        0x3053 => Some(dev.egl_vendor().to_string()),     // EGL_VENDOR
                        0x3054 => Some(dev.egl_version().to_string()),    // EGL_VERSION
                        0x3055 => Some(dev.egl_extensions().to_string()), // EGL_EXTENSIONS
                        0x308D => Some("OpenGL_ES".to_string()),          // EGL_CLIENT_APIS
                        _ => {
                            table.last_egl_error = 0x300C; // EGL_BAD_PARAMETER
                            None
                        }
                    }
                };
                if let Some(text) = text_opt {
                    let (ptr, need_write) = {
                        let (table, mem, _) = get_state(uc.get_data_mut());
                        if let Some(&cached) = table.egl_str_cache.get(&text) {
                            table.last_egl_error = 0x3000;
                            (cached, false)
                        } else {
                            let p = mem.alloc_heap((text.len() + 1) as u64).unwrap_or(0);
                            if p != 0 {
                                table.egl_str_cache.insert(text.clone(), p);
                                table.last_egl_error = 0x3000;
                            } else {
                                table.last_egl_error = 0x3003; // EGL_BAD_ALLOC
                            }
                            (p, p != 0)
                        }
                    };
                    if need_write {
                        let mut bytes = text.into_bytes();
                        bytes.push(0);
                        let _ = uc.mem_write(ptr, &bytes);
                    }
                    ptr
                } else {
                    0
                }
            }
        }
        HleBuiltin::GlGetString => {
            // const GLubyte *glGetString(GLenum name)
            let name_id = x0 as u32;
            let text_opt: Option<String> = {
                let (_, _, vfs) = get_state(uc.get_data_mut());
                let dev = vfs.device_profile();
                match name_id {
                    0x1F00 => Some(dev.gl_vendor().to_string()),                   // GL_VENDOR
                    0x1F01 => Some(dev.gl_renderer().to_string()),                 // GL_RENDERER
                    0x1F02 => Some(dev.gl_version().to_string()),                  // GL_VERSION
                    0x1F03 => Some(dev.gl_extensions().to_string()),               // GL_EXTENSIONS
                    0x8B8C => Some(dev.gl_shading_language_version().to_string()), // GL_SHADING_LANGUAGE_VERSION
                    _ => None,
                }
            };
            if let Some(text) = text_opt {
                let (ptr, need_write) = {
                    let (table, mem, _) = get_state(uc.get_data_mut());
                    if let Some(&cached) = table.egl_str_cache.get(&text) {
                        (cached, false)
                    } else {
                        let p = mem.alloc_heap((text.len() + 1) as u64).unwrap_or(0);
                        if p != 0 {
                            table.egl_str_cache.insert(text.clone(), p);
                        }
                        (p, p != 0)
                    }
                };
                if need_write {
                    let mut bytes = text.into_bytes();
                    bytes.push(0);
                    let _ = uc.mem_write(ptr, &bytes);
                }
                ptr
            } else {
                0
            }
        }
        HleBuiltin::GlGetIntegerv => {
            // void glGetIntegerv(GLenum pname, GLint *data)
            if x1 != 0 {
                let (num_ext, screen_w, screen_h) = {
                    let (_, _, vfs) = get_state(uc.get_data_mut());
                    let dev = vfs.device_profile();
                    (
                        dev.gl_extensions().split_whitespace().count() as i32,
                        dev.screen_width as i32,
                        dev.screen_height as i32,
                    )
                };
                match x0 as u32 {
                    0x0D33 => {
                        let _ = uc.mem_write(x1, &16384i32.to_le_bytes()); // GL_MAX_TEXTURE_SIZE
                    }
                    0x8869 => {
                        let _ = uc.mem_write(x1, &16i32.to_le_bytes()); // GL_MAX_VERTEX_ATTRIBS
                    }
                    0x8872 => {
                        let _ = uc.mem_write(x1, &16i32.to_le_bytes()); // GL_MAX_TEXTURE_IMAGE_UNITS
                    }
                    0x821B => {
                        let _ = uc.mem_write(x1, &3i32.to_le_bytes()); // GL_MAJOR_VERSION
                    }
                    0x821C => {
                        let _ = uc.mem_write(x1, &2i32.to_le_bytes()); // GL_MINOR_VERSION
                    }
                    0x821D => {
                        let _ = uc.mem_write(x1, &num_ext.to_le_bytes()); // GL_NUM_EXTENSIONS
                    }
                    0x0D3A => {
                        // GL_MAX_VIEWPORT_DIMS (2 ints)
                        let mut out = [0u8; 8];
                        out[0..4].copy_from_slice(&16384i32.to_le_bytes());
                        out[4..8].copy_from_slice(&16384i32.to_le_bytes());
                        let _ = uc.mem_write(x1, &out);
                    }
                    0x0BA2 => {
                        // GL_VIEWPORT (4 ints: x, y, width, height)
                        let mut out = [0u8; 16];
                        out[8..12].copy_from_slice(&screen_w.to_le_bytes());
                        out[12..16].copy_from_slice(&screen_h.to_le_bytes());
                        let _ = uc.mem_write(x1, &out);
                    }
                    _ => {} // 未知 pname 保持 *data 原值不覆写
                }
            }
            0
        }
        HleBuiltin::UnimplementedStub(sym) => {
            let (table, _, vfs) = get_state(uc.get_data_mut());
            vfs.diag().record_missing_hle(&sym);
            let count = {
                let entry = table.unimplemented_hits.entry(sym.clone()).or_insert(0);
                *entry += 1;
                *entry
            };
            if count == 1 {
                vfs.breadcrumbs()
                    .push(format!("[HLE UNIMPL] {sym}(x0=0x{x0:x}, x1=0x{x1:x}) -> 0"));
                tracing::warn!(
                    target: "runidbg::hle",
                    symbol = %sym,
                    x0 = format_args!("0x{x0:x}"),
                    x1 = format_args!("0x{x1:x}"),
                    "调用未实现的外部符号（同符号后续命中自动聚合计数，可在 EnvDiag.missingHle 查看）"
                );
            }
            0
        }
    };

    // A signal the call caused interrupts the caller where the call returns to.
    if !get_state(uc.get_data_mut()).2.process.pending_signals.is_empty() {
        let mut process = std::mem::take(&mut get_state(uc.get_data_mut()).2.process);
        let delivered = crate::os::signal::deliver_pending(uc, &mut process, (lr, ret));
        get_state(uc.get_data_mut()).2.process = process;
        if delivered {
            return;
        }
    }
    let _ = uc.reg_write(RegisterARM64::X0, ret);
}

/// Seconds since 1970 as `struct tm` (LP64: nine ints, `tm_gmtoff`, `tm_zone`).
fn tm_bytes(tm: &crate::os::tz::Tm, dst: bool, off: i64, name: u64) -> [u8; 56] {
    let mut b = [0u8; 56];
    let ints =
        [tm.sec, tm.min, tm.hour, tm.mday, tm.mon, tm.year as i32, tm.wday, tm.yday, i32::from(dst)];
    for (i, v) in ints.iter().enumerate() {
        b[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    b[40..48].copy_from_slice(&off.to_le_bytes());
    b[48..56].copy_from_slice(&name.to_le_bytes());
    b
}

/// A buffer of libc that lives as long as the process, one per `key`.
fn static_buffer<B, D, F>(uc: &mut B, get_state: &mut F, key: &str, size: u64) -> u64
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (&mut TrampolineTable, &mut MemoryManager, &mut VirtualFs),
{
    let (table, mem, _) = get_state(uc.get_data_mut());
    if let Some(&ptr) = table.egl_str_cache.get(key) {
        return ptr;
    }
    let ptr = mem.alloc_heap(size).unwrap_or(0);
    if ptr != 0 {
        table.egl_str_cache.insert(key.to_string(), ptr);
    }
    ptr
}

fn static_string<B, D, F>(uc: &mut B, get_state: &mut F, text: &str) -> u64
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (&mut TrampolineTable, &mut MemoryManager, &mut VirtualFs),
{
    let ptr = static_buffer(uc, get_state, &format!("string {text}"), text.len() as u64 + 1);
    let _ = uc.mem_write(ptr, &[text.as_bytes(), &[0]].concat());
    ptr
}

/// The time zone libc uses: `TZ`, else the property `persist.sys.timezone`.
fn guest_zone<B, D, F>(uc: &mut B, get_state: &mut F) -> crate::os::tz::Zone
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (&mut TrampolineTable, &mut MemoryManager, &mut VirtualFs),
{
    let environ = lookup_or_init_data_symbol(uc, get_state, "environ").map_or(0, |a| read_guest_u64(uc, a));
    let mut entry = environ;
    while entry != 0 {
        let var = read_guest_u64(uc, entry);
        if var == 0 {
            break;
        }
        if let Some(id) = read_guest_cstr(uc, var, 256).strip_prefix("TZ=") {
            return crate::os::tz::Zone::named(id.trim_start_matches(':'));
        }
        entry += 8;
    }
    let (_, _, vfs) = get_state(uc.get_data_mut());
    crate::os::tz::Zone::named(vfs.get_property("persist.sys.timezone").unwrap_or("GMT"))
}

/// Sets `tzname`, `timezone` and `daylight`.
fn publish_zone<B, D, F>(uc: &mut B, get_state: &mut F, zone: &crate::os::tz::Zone)
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (&mut TrampolineTable, &mut MemoryManager, &mut VirtualFs),
{
    if let Some(tzname) = lookup_or_init_data_symbol(uc, get_state, "tzname") {
        let summer = zone.dst.as_ref().map_or(&zone.std.0, |d| &d.0);
        for (i, name) in [&zone.std.0, summer].into_iter().enumerate() {
            let ptr = static_string(uc, get_state, name);
            let _ = uc.mem_write(tzname + i as u64 * 8, &ptr.to_le_bytes());
        }
    }
    if let Some(timezone) = lookup_or_init_data_symbol(uc, get_state, "timezone") {
        let _ = uc.mem_write(timezone, &(-zone.std.1).to_le_bytes());
    }
    if let Some(daylight) = lookup_or_init_data_symbol(uc, get_state, "daylight") {
        let _ = uc.mem_write(daylight, &i32::from(zone.dst.is_some()).to_le_bytes());
    }
}

/// Flags of `open` for a mode of `fopen`, and whether it appends.
fn stdio_mode_to_flags(mode: &str) -> (u32, bool) {
    use crate::os::files::{O_APPEND, O_EXCL};
    use crate::os::vfs::{O_CREAT, O_TRUNC};
    let m = mode.trim();
    let write = if m.contains('+') { 2 } else { 1 };
    let exclusive = if m.contains('x') { O_EXCL } else { 0 };
    match m.as_bytes().first() {
        Some(b'w') => (write | O_CREAT | O_TRUNC | exclusive, false),
        Some(b'a') => (write | O_CREAT | O_APPEND | exclusive, true),
        _ => (if write == 2 { 2 } else { 0 }, false),
    }
}

fn stdio_read_chunk(
    table: &mut TrampolineTable,
    vfs: &mut VirtualFs,
    fp: u64,
    max_len: usize,
) -> Option<Vec<u8>> {
    let st = table.stdio_streams.get_mut(&fp)?;
    if max_len == 0 {
        return Some(Vec::new());
    }
    let mut out = Vec::with_capacity(max_len.min(4096));
    if let Some(b) = st.ungetc_buf.take() {
        out.push(b);
    }
    let rem = max_len.saturating_sub(out.len());
    if rem > 0 {
        match vfs.read(st.fd, rem) {
            Ok(bytes) => {
                if bytes.len() < rem {
                    st.eof = true;
                }
                out.extend_from_slice(&bytes);
            }
            Err(_) => {
                st.err = true;
                return None;
            }
        }
    }
    Some(out)
}

fn stdio_seek_back(table: &mut TrampolineTable, vfs: &mut VirtualFs, fp: u64, back_bytes: usize) {
    if back_bytes == 0 {
        return;
    }
    if let Some(st) = table.stdio_streams.get_mut(&fp) {
        let _ = vfs.lseek(st.fd, -(back_bytes as i64), 1);
        st.eof = false;
    }
}

fn stdio_read_line(
    table: &mut TrampolineTable,
    vfs: &mut VirtualFs,
    fp: u64,
    max_bytes: usize,
    delim: u8,
) -> Option<Vec<u8>> {
    let chunk = stdio_read_chunk(table, vfs, fp, max_bytes)?;
    if chunk.is_empty() {
        return None;
    }
    if let Some(pos) = chunk.iter().position(|&b| b == delim) {
        let keep = pos + 1;
        let excess = chunk.len() - keep;
        if excess > 0 {
            stdio_seek_back(table, vfs, fp, excess);
        }
        Some(chunk[..keep].to_vec())
    } else {
        Some(chunk)
    }
}

/// ARM64 `setjmp`/`longjmp` 保存的 21 个 callee-saved 寄存器（共 168 字节，兼容 Bionic 256 字节 `jmp_buf`）
const JMPBUF_REGS: [RegisterARM64; 21] = [
    RegisterARM64::X19,
    RegisterARM64::X20,
    RegisterARM64::X21,
    RegisterARM64::X22,
    RegisterARM64::X23,
    RegisterARM64::X24,
    RegisterARM64::X25,
    RegisterARM64::X26,
    RegisterARM64::X27,
    RegisterARM64::X28,
    RegisterARM64::X29,
    RegisterARM64::X30,
    RegisterARM64::SP,
    RegisterARM64::D8,
    RegisterARM64::D9,
    RegisterARM64::D10,
    RegisterARM64::D11,
    RegisterARM64::D12,
    RegisterARM64::D13,
    RegisterARM64::D14,
    RegisterARM64::D15,
];

/// 标准 RFC 1950 `adler32` 校验和
fn zlib_adler32(adler: u32, data: &[u8]) -> u32 {
    const MOD_ADLER: u32 = 65521;
    let mut s1 = adler & 0xFFFF;
    let mut s2 = (adler >> 16) & 0xFFFF;
    for &b in data {
        s1 = (s1 + u32::from(b)) % MOD_ADLER;
        s2 = (s2 + s1) % MOD_ADLER;
    }
    (s2 << 16) | s1
}

#[cfg(test)]
mod tests {
    use super::*;
    use unicorn_engine::unicorn_const::{Arch, Mode};
    use unicorn_engine::Unicorn;

    #[test]
    fn test_legacy_rtape_backfills_missing_ctype_without_clobbering_environ() {
        let mut uc = Unicorn::new_with_data(Arch::ARM64, Mode::LITTLE_ENDIAN, ())
            .expect("create unicorn");
        let mut mem = MemoryManager::new(0x5000_0000, 0x0100_0000);
        let mut table = TrampolineTable::new();
        table.init(&mut uc, &mut mem).expect("init trampoline");

        let orig_environ = table.get_data_symbol("environ").expect("environ present");
        let mut legacy_state = table.export_tape_state();
        let hle_data = legacy_state
            .hle_data
            .as_mut()
            .expect("hle_data must be exported");
        hle_data.data_symbols.retain(|(name, _, _)| name != "_ctype_");
        assert!(
            hle_data.data_mapped_end > HLE_DATA_BASE,
            "旧版 HLED 已有已映射数据区"
        );

        table
            .restore_tape_state_and_rewrite(&mut uc, &mem, legacy_state)
            .expect("restore legacy HLED");
        assert_eq!(table.get_data_symbol("_ctype_"), None);
        assert_eq!(table.get_data_symbol("environ"), Some(orig_environ));

        // 触发增量补初始化：应仅补齐缺失的 `_ctype_`，不改写既有 `environ` 地址
        let ctype_var_addr = table
            .resolve_builtin_data_symbol(&mut uc, &mut mem, "_ctype_")
            .expect("resolve _ctype_")
            .expect("_ctype_ must be backfilled");
        assert_eq!(table.get_data_symbol("environ"), Some(orig_environ));
        assert!((HLE_DATA_BASE..HLE_DATA_BASE + HLE_DATA_SIZE).contains(&ctype_var_addr));

        let table_ptr = mem
            .read_u64(&uc, ctype_var_addr)
            .expect("read *_ctype_ pointer");
        let mut buf = [0u8; 257];
        uc.mem_read(table_ptr, &mut buf)
            .expect("read 257B _ctype_ table");
        assert_eq!(buf[0], 0x00);
        assert_eq!(buf[1 + b'A' as usize], 0x41);
        assert_eq!(buf[1 + b'0' as usize], 0x04);
        assert_eq!(buf[1 + b' ' as usize], 0x88);
    }

    #[test]
    fn test_builtin_alias_groups_page_growth_and_snapshot_rollback() {
        let mut uc = Unicorn::new_with_data(Arch::ARM64, Mode::LITTLE_ENDIAN, ())
            .expect("create unicorn");
        let mut mem = MemoryManager::new(0x5000_0000, 0x0100_0000);
        let mut table = TrampolineTable::new();
        table.init(&mut uc, &mut mem).expect("init trampoline");

        let orig_environ = table.get_data_symbol("environ").unwrap();
        let orig_sf = table.get_data_symbol("__sF").unwrap();
        let orig_stdin = table.get_data_symbol("stdin").unwrap();
        let orig_progname = table.get_data_symbol("__progname").unwrap();

        // 1. 双向别名部分缺失 + 贴近 data_mapped_end 触发跨页扩容（alloc_hle_data -> mem.map_labeled）
        let mut state = table.export_tape_state();
        let hd = state.hle_data.as_mut().unwrap();
        let old_mapped_end = hd.data_mapped_end;
        // 保留主 key 但删除别名/子 key，同时保留别名删除主 key（测试双向复用不覆盖）
        hd.data_symbols.retain(|(name, _, _)| {
            !matches!(
                name.as_str(),
                "__environ" | "stderr" | "__progname" | "_ctype_"
            )
        });
        hd.next_data_addr = old_mapped_end - 16;

        table
            .restore_tape_state_and_rewrite(&mut uc, &mem, state)
            .expect("restore partial HLED");

        // 捕获回滚前快照（此时缺 _ctype_ 与部分别名）
        let snap = table.capture_snapshot();

        // 1a. 主 key 存在、别名缺失 -> 复用原地址不重新分配
        assert_eq!(
            table
                .resolve_builtin_data_symbol(&mut uc, &mut mem, "__environ")
                .unwrap(),
            Some(orig_environ)
        );
        // 1b. 别名存在、主 key 缺失 -> 复用已有别名地址且绝不覆盖
        assert_eq!(
            table
                .resolve_builtin_data_symbol(&mut uc, &mut mem, "__progname")
                .unwrap(),
            Some(orig_progname)
        );
        // 1c. __sF 存在、stderr 缺失 -> 仅补齐 stderr（指向 __sF + 2 * 152），不改写 stdin
        let stderr_addr = table
            .resolve_builtin_data_symbol(&mut uc, &mut mem, "stderr")
            .unwrap()
            .expect("stderr backfilled");
        assert_eq!(table.get_data_symbol("stdin"), Some(orig_stdin));
        assert_eq!(mem.read_u64(&uc, stderr_addr).unwrap(), orig_sf + 2 * 152);
        // 1d. _ctype_ 257B 跨越 old_mapped_end 触发自动页扩容
        let ctype_addr = table
            .resolve_builtin_data_symbol(&mut uc, &mut mem, "_ctype_")
            .unwrap()
            .expect("_ctype_ backfilled across page boundary");
        assert!(
            table.data_mapped_end > old_mapped_end,
            "跨页补齐 _ctype_ 应自动扩展 data_mapped_end"
        );
        let ctype_tbl_before = mem.read_u64(&uc, ctype_addr).unwrap();
        assert_ne!(ctype_tbl_before, 0);

        // 2. 非内置符号查询应返回 Ok(None)（不泄露未实现 STT_OBJECT 槽位）
        let _ = table
            .alloc_unimplemented_data_symbol(&mut uc, &mut mem, "custom_unimpl_sym", 16)
            .unwrap();
        assert_eq!(
            table
                .resolve_builtin_data_symbol(&mut uc, &mut mem, "custom_unimpl_sym")
                .unwrap(),
            None
        );

        // 3. 模拟 EmuSnapshot 回滚（先清零新页再恢复 TrampolineSnapshot）-> 再次解析 _ctype_ 必须重新初始化有效指针与表
        uc.mem_write(ctype_addr, &0u64.to_le_bytes()).unwrap();
        table.restore_snapshot(&snap);
        assert_eq!(table.get_data_symbol("_ctype_"), None);
        let ctype_addr_after = table
            .resolve_builtin_data_symbol(&mut uc, &mut mem, "_ctype_")
            .unwrap()
            .expect("_ctype_ re-backfilled after snapshot rollback");
        let ctype_tbl_after = mem.read_u64(&uc, ctype_addr_after).unwrap();
        assert_ne!(ctype_tbl_after, 0, "回滚后重新补齐的 *_ctype_ 不得为 NULL");
        let mut ch_a = [0u8; 1];
        uc.mem_read(ctype_tbl_after + 1 + b'F' as u64, &mut ch_a)
            .unwrap();
        assert_eq!(ch_a[0], 0x41);

        // 4. 验证 dlsym 路径 lookup_or_init_data_symbol 的 mem::take/replace 同步回写
        let mut uc_state = Unicorn::new_with_data(
            Arch::ARM64,
            Mode::LITTLE_ENDIAN,
            (
                TrampolineTable::new(),
                MemoryManager::new(0x5000_0000, 0x0100_0000),
                crate::os::vfs::VirtualFs::new("com.test.dlsym"),
            ),
        )
        .expect("create unicorn with state");
        {
            let mut tbl = TrampolineTable::new();
            let mut m = MemoryManager::new(0x5000_0000, 0x0100_0000);
            tbl.init(&mut uc_state, &mut m).unwrap();
            let mut st = tbl.export_tape_state();
            st.hle_data
                .as_mut()
                .unwrap()
                .data_symbols
                .retain(|(n, _, _)| n != "_ctype_");
            tbl.restore_tape_state_and_rewrite(&mut uc_state, &m, st)
                .unwrap();
            let d = uc_state.get_data_mut();
            d.0 = tbl;
            d.1 = m;
        }
        let looked_up = lookup_or_init_data_symbol(
            &mut uc_state,
            &mut |d: &mut (TrampolineTable, MemoryManager, crate::os::vfs::VirtualFs)| {
                (&mut d.0, &mut d.1, &mut d.2)
            },
            "_ctype_",
        )
        .expect("lookup_or_init_data_symbol must backfill _ctype_");
        assert!((HLE_DATA_BASE..HLE_DATA_BASE + HLE_DATA_SIZE).contains(&looked_up));
        assert_eq!(uc_state.get_data().0.get_data_symbol("_ctype_"), Some(looked_up));
    }
}
