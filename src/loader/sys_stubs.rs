//! Synthetic in-memory AArch64 ELF64 stub images for HLE-emulated Android system libraries.
//!
//! Many Android native libraries and packers perform manual anti-`dlsym` symbol resolution by
//! reading `/proc/self/maps` or calling `dl_iterate_phdr`, locating system libraries such as
//! `/system/lib64/libc.so`, `liblog.so`, `libdl.so`, `libz.so`, `libm.so`, `libandroid.so`, and
//! `libc++.so`, and walking their in-memory ELF64 `PT_DYNAMIC` / `DT_GNU_HASH` / `DT_HASH` /
//! `DT_SYMTAB` / `DT_STRTAB` tables directly.
//!
//! This module synthesizes compact, spec-compliant ELF64 images (with valid `Ehdr`, `Phdr`,
//! `Shdr`, `DT_HASH`, `DT_GNU_HASH`, `DT_SYMTAB`, `DT_STRTAB`, and executable 16-byte ARM64
//! function bodies) so manual ELF resolvers obtain real callable addresses that dispatch into
//! `runidbg`'s native Rust HLE trampolines.
//!
//! Each exported function has one of two bodies, both position-independent (no PC-relative data,
//! so a copied/relocated prologue still behaves correctly) and neither the absolute-jump veneer
//! (`ldr x16, #8; br x16; .quad <target>`) that is the byte-for-byte Frida / Dobby / And64InlineHook
//! inline-hook signature packer anti-hook checks flag:
//!
//! - **Direct-syscall wrappers.** For the libc functions bionic generates as arm64 syscall stubs
//!   (see `LIBC_SYSCALL_WRAPPERS`), the body is byte-for-byte the real `gensyscalls.py` arm64
//!   template `mov x8,#__NR; svc #0; cmn x0,#(MAX_ERRNO+1); cneg x0,x0,hi; b.hi __set_errno_internal;
//!   ret`. At run time the in-image `svc #0` is short-circuited to the function's HLE slot (so a
//!   resolved call returns the same result as the dispatcher body); a *copied* prologue's `svc #0`
//!   instead runs as a real Linux syscall — faithful.
//! - **HLE dispatcher.** Every other symbol (libc C wrappers like `open`→`__openat`, and all of
//!   liblog/libdl/libz/libm/libandroid/libc++) keeps `movz x16,#idx; movk x16,#idx_hi,lsl#16;
//!   svc #0x1004; ret`, whose `svc #0x1004` trap redirects to `TRAMPOLINE_BASE + x16 * 4`.
//!
//! Exported `STT_OBJECT` data symbols (e.g. libart's `_ZN3art9OatHeader11kOatVersionE`) are backed
//! by real bytes in the image's `.rodata`, so `dlsym` / manual ELF-hash lookup returns the data
//! address, not a code trampoline.

use std::collections::HashMap;
use std::path::PathBuf;

use unicorn_engine::unicorn_const::Prot;

use crate::backend::CpuBackend;
use crate::error::EmuResult;
use crate::backend::ARM64_SVC_HLE_BY_INDEX_INSN;
use crate::loader::trampoline::{DlModuleEntry, HleBuiltin, TrampolineTable, TRAMPOLINE_BASE};
use crate::memory::{align_up, MemoryManager, PAGE_SIZE};
use crate::os::VirtualFs;

/// Base virtual address range reserved for synthetic HLE system stub ELF64 images.
/// Lies cleanly between `SYS_MODULE_BASE` (`0x2000_0000`) and `APP_MODULE_BASE` (`0x4000_0000`).
pub const SYS_STUB_BASE: u64 = 0x3000_0000;
pub const SYS_STUB_LIMIT: u64 = 0x3800_0000;
const SYS_STUB_STRIDE: u64 = 0x0010_0000; // 1 MiB per stub library

/// Returns `true` if `base_addr` falls within the synthetic system stub ELF range.
#[inline]
pub const fn is_sys_stub_addr(base_addr: u64) -> bool {
    base_addr >= SYS_STUB_BASE && base_addr < SYS_STUB_LIMIT
}

struct StubLibSpec {
    soname: &'static str,
    guest_path: &'static str,
    symbols: &'static [&'static str],
}

const LIBC_SYMBOLS: &[&str] = &[
    // Memory, protection, heap
    "mprotect",
    "pkey_mprotect",
    "mmap",
    "mmap64",
    "munmap",
    "msync",
    "madvise",
    "malloc",
    "calloc",
    "realloc",
    "free",
    "memalign",
    "aligned_alloc",
    "posix_memalign",
    "malloc_usable_size",
    "getpagesize",
    "sysconf",
    "getauxval",
    "__clear_cache",
    "cacheflush",
    // String & memory operations
    "memcpy",
    "__memcpy_chk",
    "memmove",
    "__memmove_chk",
    "memset",
    "__memset_chk",
    "bzero",
    "memcmp",
    "memchr",
    "__memchr_chk",
    "memrchr",
    "__memrchr_chk",
    "memmem",
    "strlen",
    "__strlen_chk",
    "strnlen",
    "strcmp",
    "strncmp",
    "strcasecmp",
    "strncasecmp",
    "strcpy",
    "__strcpy_chk",
    "strncpy",
    "__strncpy_chk",
    "__strncpy_chk2",
    "strcat",
    "__strcat_chk",
    "strncat",
    "__strncat_chk",
    "strlcpy",
    "__strlcpy_chk",
    "strlcat",
    "__strlcat_chk",
    "stpcpy",
    "__stpcpy_chk",
    "stpncpy",
    "__stpncpy_chk",
    "__stpncpy_chk2",
    "strchr",
    "__strchr_chk",
    "strrchr",
    "__strrchr_chk",
    "strstr",
    "strcasestr",
    "strspn",
    "strcspn",
    "strdup",
    "strndup",
    "strtok",
    "strtok_r",
    "strerror",
    "snprintf",
    "__snprintf_chk",
    "sprintf",
    "__sprintf_chk",
    "asprintf",
    "vasprintf",
    "vsnprintf",
    "__vsnprintf_chk",
    "vsprintf",
    "__vsprintf_chk",
    "sscanf",
    "__isoc99_sscanf",
    "printf",
    "fprintf",
    "atoi",
    "atol",
    "atoll",
    "strtol",
    "strtoul",
    "strtoll",
    "strtoull",
    "strtod",
    "strtof",
    "atof",
    // POSIX file, stdio & directory I/O
    "open",
    "__open_2",
    "close",
    "read",
    "__read_chk",
    "write",
    "pread",
    "pread64",
    "pwrite",
    "pwrite64",
    "lseek",
    "lseek64",
    "fstat",
    "fstat64",
    "stat",
    "stat64",
    "lstat",
    "lstat64",
    "ftruncate",
    "ftruncate64",
    "access",
    "faccessat",
    "mkdir",
    "unlink",
    "rename",
    "readlink",
    "__readlink_chk",
    "readlinkat",
    "__readlinkat_chk",
    "realpath",
    "getcwd",
    "__getcwd_chk",
    "uname",
    "getrandom",
    "statfs",
    "statfs64",
    "fstatfs",
    "fstatfs64",
    "dup",
    "dup2",
    "dup3",
    "memfd_create",
    "fcntl",
    "ioctl",
    "flock",
    "fopen",
    "fopen64",
    "fdopen",
    "freopen",
    "freopen64",
    "fclose",
    "popen",
    "pclose",
    "fread",
    "__fread_chk",
    "fwrite",
    "__fwrite_chk",
    "fgets",
    "__fgets_chk",
    "fputs",
    "puts",
    "putchar",
    "putchar_unlocked",
    "fgetc",
    "getc",
    "fputc",
    "putc",
    "ungetc",
    "fseek",
    "fseeko",
    "ftell",
    "ftello",
    "rewind",
    "feof",
    "ferror",
    "clearerr",
    "fflush",
    "fileno",
    "fscanf",
    "getline",
    "getdelim",
    "opendir",
    "readdir",
    "readdir64",
    "closedir",
    "rewinddir",
    // System, process, time, properties, random
    "syscall",
    "__errno",
    "__system_property_get",
    "__system_property_find",
    "__system_property_read",
    "__system_property_read_callback",
    "getenv",
    "setenv",
    "unsetenv",
    "sysinfo",
    "getpid",
    "getppid",
    "gettid",
    // Process control (faithful benign HLE: no real child/exec).
    "fork",
    "vfork",
    "__fork",
    "clone",
    "waitpid",
    "wait4",
    "execve",
    "execv",
    "execvp",
    "execl",
    "execlp",
    "ptrace",
    "kill",
    "tkill",
    "tgkill",
    "raise",
    "setpgid",
    "flockfile",
    "funlockfile",
    "ftrylockfile",
    "remove",
    "__assert",
    "__assert2",
    "abs",
    "labs",
    "llabs",
    "getuid",
    "geteuid",
    "getgid",
    "getegid",
    "time",
    "clock_gettime",
    "clock_getres",
    "clock_nanosleep",
    "timespec_get",
    "gettimeofday",
    "localtime_r",
    "gmtime_r",
    "sleep",
    "usleep",
    "nanosleep",
    "arc4random",
    "arc4random_buf",
    "rand",
    "random",
    "srand",
    "srandom",
    "lrand48",
    "mrand48",
    "srand48",
    "drand48",
    "prctl",
    "abort",
    "exit",
    "_exit",
    "_Exit",
    "__stack_chk_fail",
    "__cxa_atexit",
    "__cxa_finalize",
    "atexit",
    // Pthread & signals
    "pthread_self",
    "pthread_once",
    "pthread_key_create",
    "pthread_key_delete",
    "pthread_setspecific",
    "pthread_getspecific",
    "pthread_create",
    "pthread_join",
    "pthread_detach",
    "pthread_exit",
    "pthread_attr_init",
    "pthread_attr_destroy",
    "pthread_mutex_init",
    "pthread_mutex_lock",
    "pthread_mutex_trylock",
    "pthread_mutex_unlock",
    "pthread_mutex_destroy",
    "pthread_mutexattr_init",
    "pthread_mutexattr_settype",
    "pthread_mutexattr_destroy",
    "pthread_rwlock_init",
    "pthread_rwlock_rdlock",
    "pthread_rwlock_wrlock",
    "pthread_rwlock_unlock",
    "pthread_rwlock_destroy",
    "pthread_cond_init",
    "pthread_cond_wait",
    "pthread_cond_timedwait",
    "pthread_cond_signal",
    "pthread_cond_broadcast",
    "pthread_cond_destroy",
    "setjmp",
    "longjmp",
    "sigaction",
    "signal",
    "sigprocmask",
    "pthread_sigmask",
    "sigemptyset",
    "sigfillset",
    "sigaddset",
    "sigdelset",
    "sigismember",
    // Networking & IPC
    "socket",
    "bind",
    "listen",
    "accept",
    "accept4",
    "connect",
    "send",
    "sendto",
    "recv",
    "recvfrom",
    "shutdown",
    "setsockopt",
    "getsockopt",
    "getsockname",
    "getpeername",
    "poll",
    "epoll_create",
    "epoll_create1",
    "epoll_ctl",
    "epoll_wait",
    "epoll_pwait",
    "eventfd",
    "pipe",
    "pipe2",
    "getaddrinfo",
    "freeaddrinfo",
    "inet_pton",
    "inet_ntop",
    "htons",
    "ntohs",
    "htonl",
    "ntohl",
    "getifaddrs",
    "freeifaddrs",
    // Ctype
    "isalpha",
    "isdigit",
    "isalnum",
    "isspace",
    "isupper",
    "islower",
    "isxdigit",
    "isprint",
    "toupper",
    "tolower",
];

const LIBLOG_SYMBOLS: &[&str] = &[
    "__android_log_print",
    "__android_log_write",
    "__android_log_vprint",
    "__android_log_buf_print",
    "__android_log_buf_write",
    "__android_log_is_loggable",
    "__android_log_assert",
];

const LIBDL_SYMBOLS: &[&str] = &[
    "dlopen",
    "dlsym",
    "dlclose",
    "dlerror",
    "dladdr",
    "dl_iterate_phdr",
    "android_dlopen_ext",
    "__loader_dlopen",
    "__loader_android_dlopen_ext",
];

const LIBZ_SYMBOLS: &[&str] = &[
    "crc32",
    "adler32",
    "compressBound",
    "compress",
    "compress2",
    "uncompress",
    "uncompress2",
    "deflateInit_",
    "deflateInit2_",
    "deflate",
    "deflateEnd",
    "deflateReset",
    "deflateBound",
    "inflateInit_",
    "inflateInit2_",
    "inflate",
    "inflateEnd",
    "inflateReset",
    "inflateReset2",
];

const LIBM_SYMBOLS: &[&str] = &[
    "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "exp", "exp2", "log",
    "log2", "log10", "sqrt", "floor", "ceil", "round", "fabs", "pow", "fmod", "atan2", "hypot",
];

const LIBANDROID_SYMBOLS: &[&str] = &[
    "AAssetManager_fromJava",
    "AAssetManager_open",
    "AAssetManager_openDir",
    "AAsset_read",
    "AAsset_seek",
    "AAsset_seek64",
    "AAsset_getLength",
    "AAsset_getLength64",
    "AAsset_getRemainingLength",
    "AAsset_getRemainingLength64",
    "AAsset_getBuffer",
    "AAsset_close",
    "AAssetDir_getNextFileName",
    "AAssetDir_rewind",
    "AAssetDir_close",
];

const LIBCPP_SYMBOLS: &[&str] = &[
    "_Znwm",
    "_Znam",
    "_ZnwmRKSt9nothrow_t",
    "_ZnamRKSt9nothrow_t",
    "_ZnwmSt11align_val_t",
    "_ZnamSt11align_val_t",
    "_ZnwmSt11align_val_tRKSt9nothrow_t",
    "_ZnamSt11align_val_tRKSt9nothrow_t",
    "_ZdlPv",
    "_ZdaPv",
    "_ZdlPvm",
    "_ZdaPvm",
    "_ZdlPvSt11align_val_t",
    "_ZdaPvSt11align_val_t",
    "_ZdlPvmSt11align_val_t",
    "_ZdaPvmSt11align_val_t",
    "_ZdlPvRKSt9nothrow_t",
    "_ZdaPvRKSt9nothrow_t",
    "__cxa_guard_acquire",
    "__cxa_guard_release",
    "__cxa_guard_abort",
    "__cxa_pure_virtual",
    "__cxa_deleted_virtual",
];

const STUB_LIBS: &[StubLibSpec] = &[
    StubLibSpec {
        soname: "libc.so",
        guest_path: "/system/lib64/libc.so",
        symbols: LIBC_SYMBOLS,
    },
    StubLibSpec {
        soname: "liblog.so",
        guest_path: "/system/lib64/liblog.so",
        symbols: LIBLOG_SYMBOLS,
    },
    StubLibSpec {
        soname: "libdl.so",
        guest_path: "/system/lib64/libdl.so",
        symbols: LIBDL_SYMBOLS,
    },
    StubLibSpec {
        soname: "libz.so",
        guest_path: "/system/lib64/libz.so",
        symbols: LIBZ_SYMBOLS,
    },
    StubLibSpec {
        soname: "libm.so",
        guest_path: "/system/lib64/libm.so",
        symbols: LIBM_SYMBOLS,
    },
    StubLibSpec {
        soname: "libandroid.so",
        guest_path: "/system/lib64/libandroid.so",
        symbols: LIBANDROID_SYMBOLS,
    },
    StubLibSpec {
        soname: "libc++.so",
        guest_path: "/system/lib64/libc++.so",
        symbols: LIBCPP_SYMBOLS,
    },
];

/// Standard ELF `DT_GNU_HASH` (DJB2) 32-bit hash function.
#[inline]
pub fn gnu_hash(name: &[u8]) -> u32 {
    let mut h: u32 = 5381;
    for &b in name {
        h = h.wrapping_mul(33).wrapping_add(u32::from(b));
    }
    h
}

/// Standard ELF SysV `DT_HASH` 32-bit hash function.
#[inline]
pub fn sysv_hash(name: &[u8]) -> u32 {
    let mut h: u32 = 0;
    for &b in name {
        h = (h << 4).wrapping_add(u32::from(b));
        let g = h & 0xf000_0000;
        if g != 0 {
            h ^= g >> 24;
        }
        h &= !g;
    }
    h
}

/// ARM64 machine-code body emitted for an exported stub function.
#[derive(Clone, Copy, Debug)]
pub enum StubSymBody {
    /// HLE-dispatch-by-index body (`movz/movk x16,#slot; svc #0x1004; ret`), used for libc
    /// C-library wrapper functions (e.g. `open`→`__openat`, `malloc`, `strlen`) and for every
    /// non-libc stub symbol. Identical to the body this module has always emitted.
    Dispatcher,
    /// Real bionic AArch64 direct-syscall wrapper body for the given `__NR_<name>`:
    ///   `mov x8,#nr; svc #0; cmn x0,#(MAX_ERRNO+1); cneg x0,x0,hi; b.hi __set_errno_internal; ret`
    /// Byte-for-byte what `libc/tools/gensyscalls.py` (arm64 template) emits for a `SYSCALLS.TXT`
    /// public (non-`__`) stub. At run time the in-image `svc #0` is short-circuited to this
    /// function's HLE slot (see `install_system_stub_elfs` / the SVC dispatchers), so a resolved
    /// call behaves identically to the dispatcher body; a *copied/relocated* prologue instead runs
    /// `svc #0` as a real Linux syscall (faithful).
    SyscallWrapper(u32),
}

/// libc functions that bionic generates as direct AArch64 syscall stubs, mapped to their `__NR`.
///
/// Derived mechanically from AOSP bionic `libc/SYSCALLS.TXT`: a symbol qualifies iff it is a
/// public (non-`__`-prefixed) generated stub `func` or `ALIAS_SYMBOL` for `arm64`/`lp64`. Numbers
/// come from the kernel generic syscall table and are cross-checked against runidbg's own `SYS_*`
/// constants in `crate::os::syscall`.
///
/// Sources (fetched from public AOSP / kernel trees):
/// - bionic `libc/SYSCALLS.TXT` — <https://android.googlesource.com/platform/bionic/+/refs/tags/android-14.0.0_r1/libc/SYSCALLS.TXT>
/// - bionic `libc/tools/gensyscalls.py` (arm64 template) — <https://android.googlesource.com/platform/bionic/+/refs/tags/android-14.0.0_r1/libc/tools/gensyscalls.py>
/// - kernel `include/uapi/asm-generic/unistd.h` — <https://android.googlesource.com/kernel/common/+/refs/heads/android14-6.1/include/uapi/asm-generic/unistd.h>
///
/// C-wrapper functions whose public symbol is NOT a generated stub (`open`→`__openat`,
/// `close`→`__close`, `getpid`→`__getpid`, `ioctl`→`__ioctl`, `fcntl`→`__fcntl`, `dup`→`__dup`,
/// `socket`/`connect`/`accept`/`accept4`/`sendto`→`__…`, `gettid`, `waitpid`, …) are intentionally
/// absent and keep the dispatcher body.
pub const LIBC_SYSCALL_WRAPPERS: &[(&str, u32)] = &[
    ("mprotect", 226),
    ("mmap", 222),
    ("mmap64", 222),
    ("munmap", 215),
    ("msync", 227),
    ("madvise", 233),
    ("read", 63),
    ("write", 64),
    ("pread", 67),
    ("pread64", 67),
    ("pwrite", 68),
    ("pwrite64", 68),
    ("lseek", 62),
    ("lseek64", 62),
    ("fstat", 80),
    ("fstat64", 80),
    ("ftruncate", 46),
    ("ftruncate64", 46),
    ("readlinkat", 78),
    ("uname", 160),
    ("getrandom", 278),
    ("memfd_create", 279),
    ("flock", 32),
    ("sysinfo", 179),
    ("getppid", 173),
    ("wait4", 260),
    ("kill", 129),
    ("tgkill", 131),
    ("setpgid", 154),
    ("getuid", 174),
    ("geteuid", 175),
    ("getgid", 176),
    ("getegid", 177),
    ("nanosleep", 101),
    ("prctl", 167),
    ("bind", 200),
    ("listen", 201),
    ("recvfrom", 207),
    ("shutdown", 210),
    ("setsockopt", 208),
    ("getsockopt", 209),
    ("getsockname", 204),
    ("getpeername", 205),
    ("epoll_ctl", 21),
];

/// Returns the AArch64 `__NR` for a libc function bionic generates as a direct syscall stub, or
/// `None` if the public symbol is a C wrapper (which keeps the dispatcher body).
#[inline]
pub fn libc_syscall_nr(name: &str) -> Option<u32> {
    LIBC_SYSCALL_WRAPPERS
        .iter()
        .find(|&&(n, _)| n == name)
        .map(|&(_, nr)| nr)
}

// --- AArch64 opcodes (all verified against GNU `as`/`objdump`; no PC-relative data) ---
const RET: u32 = 0xD65F_03C0;
// Dispatcher body (HLE-by-index):
const LDR_X16_PC_PLUS_8: u32 = 0x5800_0050;
const BR_X16: u32 = 0xd61f_0200;
const MOVZ_X16: u32 = 0xD280_0010; // movz x16, #imm16
const MOVK_X16_LSL16: u32 = 0xF2A0_0010; // movk x16, #imm16, lsl #16
// Syscall-wrapper body:
const MOVZ_X8: u32 = 0xD280_0008; // movz x8, #imm16   -> | (nr << 5)
const SVC_0: u32 = 0xD400_0001; // svc #0
const CMN_X0_4096: u32 = 0xB140_041F; // cmn x0, #(MAX_ERRNO+1) == cmn x0, #4096
const CNEG_X0_X0_HI: u32 = 0xDA80_9400; // cneg x0, x0, hi
const BHI_BASE: u32 = 0x5400_0008; // b.hi #0 -> | ((imm19 & 0x7FFFF) << 5)
// __set_errno_internal body:
const MOVZ_X1: u32 = 0xD280_0001; // movz x1, #imm16
const MOVK_X1_LSL16: u32 = 0xF2A0_0001; // movk x1, #imm16, lsl #16
const MOVK_X1_LSL32: u32 = 0xF2C0_0001; // movk x1, #imm16, lsl #32
const MOVK_X1_LSL48: u32 = 0xF2E0_0001; // movk x1, #imm16, lsl #48
const STR_W0_X1: u32 = 0xB900_0020; // str w0, [x1]
const MOVN_X0_0: u32 = 0x9280_0000; // movn x0, #0  (return (long)-1)

const DISPATCHER_SIZE: usize = 16;
const WRAPPER_SIZE: usize = 24;
const SET_ERRNO_SIZE: usize = 28; // 4x movz/movk + str + movn + ret

#[inline]
fn body_size(body: &StubSymBody) -> usize {
    match body {
        StubSymBody::Dispatcher => DISPATCHER_SIZE,
        StubSymBody::SyscallWrapper(_) => WRAPPER_SIZE,
    }
}

/// Synthesizes a valid AArch64 `ET_DYN` ELF64 image with `PT_PHDR` + `PT_LOAD` + `PT_DYNAMIC`,
/// `DT_HASH` + `DT_GNU_HASH`, `DT_SYMTAB` + `DT_STRTAB`, section headers (incl. `.text`/`.rodata`),
/// and ARM64 bodies (see the module docs and `StubSymBody`). `data_syms` are exported as
/// `STT_OBJECT` symbols backed by real bytes placed in the image's `.rodata`, so `dlsym` / manual
/// ELF-hash lookup returns the data address (not a code trampoline).
///
/// Returns `(elf_bytes, phdr_vaddr, phnum, symbol_vaddr_map, wrapper_svc_slots)`, where
/// `wrapper_svc_slots` maps each syscall-wrapper's absolute `svc #0` address to its HLE slot index.
#[allow(clippy::type_complexity)]
pub fn build_stub_elf64(
    soname: &str,
    base_addr: u64,
    func_syms: &[(&str, u64, StubSymBody)],
    data_syms: &[(&str, &[u8])],
    errno_addr: u64,
) -> (Vec<u8>, u64, u16, HashMap<String, u64>, Vec<(u64, u64)>) {
    #[derive(Clone)]
    enum Kind {
        Func { target: u64, body: StubSymBody },
        Data { bytes: Vec<u8> },
    }
    struct Entry {
        name: String,
        kind: Kind,
        h: u32,
        bucket: u32,
    }

    let n = func_syms.len() + data_syms.len();
    let nbuckets: u32 = (n.max(1) / 2).max(1) as u32;
    let bloom_size: u32 = ((n / 16).max(1)).next_power_of_two() as u32;
    let bloom_shift: u32 = 6;
    let symoffset: u32 = 1; // index 0 is STN_UNDEF; all exported symbols are hashed

    // Unified symbol list (functions + data), sorted by GNU hash bucket (DT_GNU_HASH requirement).
    let mut sorted: Vec<Entry> = Vec::with_capacity(n);
    for &(name, target, body) in func_syms {
        let h = gnu_hash(name.as_bytes());
        sorted.push(Entry { name: name.to_string(), kind: Kind::Func { target, body }, h, bucket: h % nbuckets });
    }
    for &(name, bytes) in data_syms {
        let h = gnu_hash(name.as_bytes());
        sorted.push(Entry { name: name.to_string(), kind: Kind::Data { bytes: bytes.to_vec() }, h, bucket: h % nbuckets });
    }
    sorted.sort_by(|a, b| a.bucket.cmp(&b.bucket).then_with(|| a.name.cmp(&b.name)));

    let has_wrapper = sorted
        .iter()
        .any(|e| matches!(e.kind, Kind::Func { body: StubSymBody::SyscallWrapper(_), .. }));

    // Build `.dynstr`: "\0" + soname + "\0" + symbol names
    let mut dynstr: Vec<u8> = vec![0];
    let soname_off = dynstr.len() as u32;
    dynstr.extend_from_slice(soname.as_bytes());
    dynstr.push(0);
    let mut sym_name_offs: Vec<u32> = Vec::with_capacity(n);
    for e in &sorted {
        sym_name_offs.push(dynstr.len() as u32);
        dynstr.extend_from_slice(e.name.as_bytes());
        dynstr.push(0);
    }

    // Build `.shstrtab`
    let mut shstrtab: Vec<u8> = vec![0];
    let mut add_shname = |s: &str| -> u32 {
        let off = shstrtab.len() as u32;
        shstrtab.extend_from_slice(s.as_bytes());
        shstrtab.push(0);
        off
    };
    let sh_text_name = add_shname(".text");
    let sh_rodata_name = add_shname(".rodata");
    let sh_dynsym_name = add_shname(".dynsym");
    let sh_dynstr_name = add_shname(".dynstr");
    let sh_hash_name = add_shname(".hash");
    let sh_gnuhash_name = add_shname(".gnu.hash");
    let sh_dynamic_name = add_shname(".dynamic");
    let sh_shstrtab_name = add_shname(".shstrtab");

    // Layout offsets (single PT_LOAD starting at 0 with p_vaddr == p_offset)
    const EHDR_SIZE: usize = 64;
    const PHDR_SIZE: usize = 56;
    const PHNUM: usize = 3; // PT_PHDR, PT_LOAD, PT_DYNAMIC
    const PHDR_OFF: usize = EHDR_SIZE;

    let align8 = |x: usize| (x + 7) & !7;
    let align16 = |x: usize| (x + 15) & !15;

    let text_off = align16(PHDR_OFF + PHDR_SIZE * PHNUM);

    // Pass 1: assign per-symbol offsets. Functions → `.text` (cumulative, variable size),
    // data → `.rodata` (8-aligned). `__set_errno_internal` follows the function bodies in `.text`.
    let mut text_cursor = text_off;
    let mut func_rel: Vec<usize> = vec![0; sorted.len()]; // relative thunk offset per sorted entry
    for (i, e) in sorted.iter().enumerate() {
        if let Kind::Func { body, .. } = &e.kind {
            func_rel[i] = text_cursor;
            text_cursor += body_size(body);
        }
    }
    let set_errno_off = text_cursor;
    if has_wrapper {
        text_cursor += SET_ERRNO_SIZE;
    }
    let text_size = text_cursor - text_off;

    let rodata_off = align8(text_off + text_size);
    let mut rodata_cursor = rodata_off;
    let mut data_rel: Vec<usize> = vec![0; sorted.len()];
    for (i, e) in sorted.iter().enumerate() {
        if let Kind::Data { bytes } = &e.kind {
            data_rel[i] = rodata_cursor;
            rodata_cursor += align8(bytes.len().max(1));
        }
    }
    let rodata_size = rodata_cursor - rodata_off;

    let dynsym_off = align8(rodata_off + rodata_size);
    let dynsym_size = (1 + n) * 24;

    let dynstr_off = dynsym_off + dynsym_size;
    let dynstr_size = dynstr.len();

    // SysV DT_HASH
    let sysv_nbucket = nbuckets as usize;
    let sysv_nchain = 1 + n;
    let hash_off = align8(dynstr_off + dynstr_size);
    let hash_size = (2 + sysv_nbucket + sysv_nchain) * 4;

    // GNU DT_GNU_HASH (16B header + 8B*bloom_size + 4B*nbuckets + 4B*n)
    let gnuhash_off = align8(hash_off + hash_size);
    let gnuhash_size = 16 + (bloom_size as usize) * 8 + (nbuckets as usize) * 4 + n * 4;

    // PT_DYNAMIC: 8 entries * 16 bytes
    let dyn_off = align8(gnuhash_off + gnuhash_size);
    let dyn_entries: [(u64, u64); 8] = [
        (14, u64::from(soname_off)), // DT_SONAME
        (4, hash_off as u64),        // DT_HASH
        (0x6fff_fef5, gnuhash_off as u64), // DT_GNU_HASH
        (5, dynstr_off as u64),      // DT_STRTAB
        (6, dynsym_off as u64),      // DT_SYMTAB
        (10, dynstr_size as u64),    // DT_STRSZ
        (11, 24),                    // DT_SYMENT
        (0, 0),                      // DT_NULL
    ];
    let dyn_size = dyn_entries.len() * 16;

    let shstrtab_off = dyn_off + dyn_size;
    let shstrtab_size = shstrtab.len();

    let shdr_off = align8(shstrtab_off + shstrtab_size);
    const SHNUM: usize = 9; // NULL,.text,.rodata,.dynsym,.dynstr,.hash,.gnu.hash,.dynamic,.shstrtab
    const SHDR_SIZE: usize = 64;
    const SH_TEXT: usize = 1;
    const SH_RODATA: usize = 2;
    let total_len = shdr_off + SHNUM * SHDR_SIZE;

    let mut img = vec![0u8; total_len];
    let put_u16 = |b: &mut [u8], off: usize, v: u16| b[off..off + 2].copy_from_slice(&v.to_le_bytes());
    let put_u32 = |b: &mut [u8], off: usize, v: u32| b[off..off + 4].copy_from_slice(&v.to_le_bytes());
    let put_u64 = |b: &mut [u8], off: usize, v: u64| b[off..off + 8].copy_from_slice(&v.to_le_bytes());

    // 1. ELF64 header
    img[0..4].copy_from_slice(b"\x7fELF");
    img[4] = 2; // ELFCLASS64
    img[5] = 1; // ELFDATA2LSB
    img[6] = 1; // EV_CURRENT
    put_u16(&mut img, 0x10, 3); // ET_DYN
    put_u16(&mut img, 0x12, 183); // EM_AARCH64
    put_u32(&mut img, 0x14, 1); // EV_CURRENT
    put_u64(&mut img, 0x20, PHDR_OFF as u64); // e_phoff
    put_u64(&mut img, 0x28, shdr_off as u64); // e_shoff
    put_u16(&mut img, 0x34, EHDR_SIZE as u16); // e_ehsize
    put_u16(&mut img, 0x36, PHDR_SIZE as u16); // e_phentsize
    put_u16(&mut img, 0x38, PHNUM as u16); // e_phnum
    put_u16(&mut img, 0x3a, SHDR_SIZE as u16); // e_shentsize
    put_u16(&mut img, 0x3c, SHNUM as u16); // e_shnum
    put_u16(&mut img, 0x3e, (SHNUM - 1) as u16); // e_shstrndx = .shstrtab

    // 2. Program headers: PT_PHDR, PT_LOAD (RX), PT_DYNAMIC
    let write_phdr = |b: &mut [u8], idx: usize, p_type: u32, flags: u32, off: u64, sz: u64, align: u64| {
        let o = PHDR_OFF + idx * PHDR_SIZE;
        put_u32(b, o, p_type);
        put_u32(b, o + 4, flags);
        put_u64(b, o + 8, off);
        put_u64(b, o + 16, off);
        put_u64(b, o + 24, off);
        put_u64(b, o + 32, sz);
        put_u64(b, o + 40, sz);
        put_u64(b, o + 48, align);
    };
    write_phdr(&mut img, 0, 6, 4, PHDR_OFF as u64, (PHNUM * PHDR_SIZE) as u64, 8); // PT_PHDR
    write_phdr(&mut img, 1, 1, 5, 0, total_len as u64, PAGE_SIZE); // PT_LOAD (PF_R | PF_X)
    write_phdr(&mut img, 2, 2, 4, dyn_off as u64, dyn_size as u64, 8); // PT_DYNAMIC

    // 3. `.text` / `.rodata` bodies & `.dynsym` entries
    let mut symbols_map = HashMap::with_capacity(n);
    let mut wrapper_svc_slots: Vec<(u64, u64)> = Vec::new();
    for (i, e) in sorted.iter().enumerate() {
        let sym_idx = 1 + i;
        let sym_off = dynsym_off + sym_idx * 24;
        put_u32(&mut img, sym_off, sym_name_offs[i]); // st_name
        img[sym_off + 5] = 0; // STV_DEFAULT
        match &e.kind {
            Kind::Func { target, body } => {
                let thunk_rel = func_rel[i];
                match body {
                    StubSymBody::Dispatcher => {
                        let slot_idx = target
                            .checked_sub(TRAMPOLINE_BASE)
                            .filter(|off| off % 4 == 0)
                            .map(|off| off / 4)
                            .filter(|&idx| idx <= u64::from(u32::MAX));
                        if let Some(idx) = slot_idx {
                            let (lo, hi) = ((idx & 0xFFFF) as u32, ((idx >> 16) & 0xFFFF) as u32);
                            put_u32(&mut img, thunk_rel, MOVZ_X16 | (lo << 5));
                            put_u32(&mut img, thunk_rel + 4, MOVK_X16_LSL16 | (hi << 5));
                            put_u32(&mut img, thunk_rel + 8, ARM64_SVC_HLE_BY_INDEX_INSN);
                            put_u32(&mut img, thunk_rel + 12, RET);
                        } else {
                            put_u32(&mut img, thunk_rel, LDR_X16_PC_PLUS_8);
                            put_u32(&mut img, thunk_rel + 4, BR_X16);
                            put_u64(&mut img, thunk_rel + 8, *target);
                        }
                    }
                    StubSymBody::SyscallWrapper(nr) => {
                        // Real bionic gensyscalls arm64 body. The in-image `svc #0` is dispatched
                        // to the HLE slot via `wrapper_svc_slots`; the error path (reachable only
                        // for a copied/relocated prologue running a real syscall) branches here to
                        // `__set_errno_internal`.
                        let bhi_imm19 = ((set_errno_off - (thunk_rel + 16)) / 4) as u32;
                        put_u32(&mut img, thunk_rel, MOVZ_X8 | ((*nr & 0xFFFF) << 5));
                        put_u32(&mut img, thunk_rel + 4, SVC_0);
                        put_u32(&mut img, thunk_rel + 8, CMN_X0_4096);
                        put_u32(&mut img, thunk_rel + 12, CNEG_X0_X0_HI);
                        put_u32(&mut img, thunk_rel + 16, BHI_BASE | ((bhi_imm19 & 0x7FFFF) << 5));
                        put_u32(&mut img, thunk_rel + 20, RET);
                        if let Some(off) = target.checked_sub(TRAMPOLINE_BASE) {
                            if off % 4 == 0 {
                                wrapper_svc_slots
                                    .push((base_addr + (thunk_rel + 4) as u64, off / 4));
                            }
                        }
                    }
                }
                img[sym_off + 4] = 0x12; // (STB_GLOBAL << 4) | STT_FUNC
                put_u16(&mut img, sym_off + 6, SH_TEXT as u16); // st_shndx = .text
                put_u64(&mut img, sym_off + 8, thunk_rel as u64); // st_value (relative)
                put_u64(&mut img, sym_off + 16, body_size(body) as u64); // st_size
                symbols_map.insert(e.name.clone(), base_addr + thunk_rel as u64);
            }
            Kind::Data { bytes } => {
                let off = data_rel[i];
                img[off..off + bytes.len()].copy_from_slice(bytes);
                img[sym_off + 4] = 0x11; // (STB_GLOBAL << 4) | STT_OBJECT
                put_u16(&mut img, sym_off + 6, SH_RODATA as u16); // st_shndx = .rodata
                put_u64(&mut img, sym_off + 8, off as u64); // st_value (relative)
                put_u64(&mut img, sym_off + 16, bytes.len() as u64); // st_size
                symbols_map.insert(e.name.clone(), base_addr + off as u64);
            }
        }
    }

    // 3b. `__set_errno_internal`: errno = n; return (long)-1.  (Present only when wrappers exist.)
    if has_wrapper {
        let o = set_errno_off;
        put_u32(&mut img, o, MOVZ_X1 | (((errno_addr & 0xFFFF) as u32) << 5));
        put_u32(&mut img, o + 4, MOVK_X1_LSL16 | ((((errno_addr >> 16) & 0xFFFF) as u32) << 5));
        put_u32(&mut img, o + 8, MOVK_X1_LSL32 | ((((errno_addr >> 32) & 0xFFFF) as u32) << 5));
        put_u32(&mut img, o + 12, MOVK_X1_LSL48 | ((((errno_addr >> 48) & 0xFFFF) as u32) << 5));
        put_u32(&mut img, o + 16, STR_W0_X1);
        put_u32(&mut img, o + 20, MOVN_X0_0);
        put_u32(&mut img, o + 24, RET);
    }

    // 4. `.dynstr`
    img[dynstr_off..dynstr_off + dynstr_size].copy_from_slice(&dynstr);

    // 5. SysV `.hash`
    let mut sysv_buckets = vec![0u32; sysv_nbucket];
    let mut sysv_chains = vec![0u32; sysv_nchain];
    for (i, e) in sorted.iter().enumerate() {
        let sym_idx = (1 + i) as u32;
        let b = (sysv_hash(e.name.as_bytes()) as usize) % sysv_nbucket;
        sysv_chains[sym_idx as usize] = sysv_buckets[b];
        sysv_buckets[b] = sym_idx;
    }
    put_u32(&mut img, hash_off, sysv_nbucket as u32);
    put_u32(&mut img, hash_off + 4, sysv_nchain as u32);
    for (i, &v) in sysv_buckets.iter().enumerate() {
        put_u32(&mut img, hash_off + 8 + i * 4, v);
    }
    let chains_base = hash_off + 8 + sysv_nbucket * 4;
    for (i, &v) in sysv_chains.iter().enumerate() {
        put_u32(&mut img, chains_base + i * 4, v);
    }

    // 6. GNU `.gnu.hash`
    let mut bloom = vec![0u64; bloom_size as usize];
    let mut gnu_buckets = vec![0u32; nbuckets as usize];
    let mut gnu_chains = vec![0u32; n];
    for (i, e) in sorted.iter().enumerate() {
        let h = e.h;
        let bucket = e.bucket;
        let word_idx = ((h as usize) / 64) & ((bloom_size as usize) - 1);
        let bit1 = h & 63;
        let bit2 = (h >> bloom_shift) & 63;
        bloom[word_idx] |= (1u64 << bit1) | (1u64 << bit2);

        let b_idx = bucket as usize;
        if gnu_buckets[b_idx] == 0 {
            gnu_buckets[b_idx] = symoffset + (i as u32);
        }
        let is_last_in_bucket = sorted.get(i + 1).is_none_or(|next| next.bucket != bucket);
        gnu_chains[i] = if is_last_in_bucket { h | 1 } else { h & !1 };
    }
    put_u32(&mut img, gnuhash_off, nbuckets);
    put_u32(&mut img, gnuhash_off + 4, symoffset);
    put_u32(&mut img, gnuhash_off + 8, bloom_size);
    put_u32(&mut img, gnuhash_off + 12, bloom_shift);
    let bloom_off = gnuhash_off + 16;
    for (i, &w) in bloom.iter().enumerate() {
        put_u64(&mut img, bloom_off + i * 8, w);
    }
    let gnu_buckets_off = bloom_off + (bloom_size as usize) * 8;
    for (i, &v) in gnu_buckets.iter().enumerate() {
        put_u32(&mut img, gnu_buckets_off + i * 4, v);
    }
    let gnu_chains_off = gnu_buckets_off + (nbuckets as usize) * 4;
    for (i, &v) in gnu_chains.iter().enumerate() {
        put_u32(&mut img, gnu_chains_off + i * 4, v);
    }

    // 7. `.dynamic`
    for (i, &(tag, val)) in dyn_entries.iter().enumerate() {
        put_u64(&mut img, dyn_off + i * 16, tag);
        put_u64(&mut img, dyn_off + i * 16 + 8, val);
    }

    // 8. `.shstrtab` & Section Headers
    img[shstrtab_off..shstrtab_off + shstrtab_size].copy_from_slice(&shstrtab);
    let write_shdr = |b: &mut [u8],
                      idx: usize,
                      name: u32,
                      sh_type: u32,
                      flags: u64,
                      addr: u64,
                      off: u64,
                      size: u64,
                      link: u32,
                      info: u32,
                      align: u64,
                      entsize: u64| {
        let o = shdr_off + idx * SHDR_SIZE;
        put_u32(b, o, name);
        put_u32(b, o + 4, sh_type);
        put_u64(b, o + 8, flags);
        put_u64(b, o + 16, addr);
        put_u64(b, o + 24, off);
        put_u64(b, o + 32, size);
        put_u32(b, o + 40, link);
        put_u32(b, o + 44, info);
        put_u64(b, o + 48, align);
        put_u64(b, o + 56, entsize);
    };
    // [0] SHT_NULL (already zeroed)
    // [1] .text (SHF_ALLOC | SHF_EXECINSTR)
    write_shdr(&mut img, 1, sh_text_name, 1, 0x6, text_off as u64, text_off as u64, text_size as u64, 0, 0, 16, 0);
    // [2] .rodata (SHT_PROGBITS, SHF_ALLOC)
    write_shdr(&mut img, 2, sh_rodata_name, 1, 0x2, rodata_off as u64, rodata_off as u64, rodata_size as u64, 0, 0, 8, 0);
    // [3] .dynsym (SHT_DYNSYM = 11, link = 4 .dynstr, info = 1)
    write_shdr(&mut img, 3, sh_dynsym_name, 11, 0x2, dynsym_off as u64, dynsym_off as u64, dynsym_size as u64, 4, 1, 8, 24);
    // [4] .dynstr (SHT_STRTAB = 3)
    write_shdr(&mut img, 4, sh_dynstr_name, 3, 0x2, dynstr_off as u64, dynstr_off as u64, dynstr_size as u64, 0, 0, 1, 0);
    // [5] .hash (SHT_HASH = 5, link = 3 .dynsym)
    write_shdr(&mut img, 5, sh_hash_name, 5, 0x2, hash_off as u64, hash_off as u64, hash_size as u64, 3, 0, 4, 4);
    // [6] .gnu.hash (SHT_GNU_HASH = 0x6ffffff6, link = 3 .dynsym)
    write_shdr(&mut img, 6, sh_gnuhash_name, 0x6fff_fff6, 0x2, gnuhash_off as u64, gnuhash_off as u64, gnuhash_size as u64, 3, 0, 8, 0);
    // [7] .dynamic (SHT_DYNAMIC = 6, link = 4 .dynstr)
    write_shdr(&mut img, 7, sh_dynamic_name, 6, 0x3, dyn_off as u64, dyn_off as u64, dyn_size as u64, 4, 0, 8, 16);
    // [8] .shstrtab (SHT_STRTAB = 3)
    write_shdr(&mut img, 8, sh_shstrtab_name, 3, 0x0, 0, shstrtab_off as u64, shstrtab_size as u64, 0, 0, 1, 0);

    (img, base_addr + PHDR_OFF as u64, PHNUM as u16, symbols_map, wrapper_svc_slots)
}

/// Maps synthetic stub ELF64 images for all HLE-emulated Android system libraries that are not
/// already provided as real files in `sysroot_dirs`, registers them in `TrampolineTable` (for
/// `dl_iterate_phdr`, `dladdr`, `dlopen`/`dlsym`), maps them into `MemoryManager` (so
/// `/proc/self/maps` lists them with real readable/executable ELF64 headers), and exposes matching
/// bytes in `VirtualFs` at `/system/lib64/<lib>.so`.
///
/// `errno_addr` backs the synthesized `__set_errno_internal` body in libc-family images.
/// `oat_version`, when present, adds a `libart.so` stub at `/apex/com.android.art/lib64/libart.so`
/// exporting the `STT_OBJECT` data symbol `_ZN3art9OatHeader11kOatVersionE`.
pub fn install_system_stub_elfs<B: CpuBackend + ?Sized>(
    uc: &mut B,
    mem: &mut MemoryManager,
    trampolines: &mut TrampolineTable,
    vfs: &mut VirtualFs,
    sysroot_dirs: &[PathBuf],
    errno_addr: u64,
    oat_version: Option<[u8; 4]>,
) -> EmuResult<()> {
    const NO_FUNC_SYMS: &[&str] = &[];

    struct BuildSpec<'a> {
        soname: &'a str,
        guest_path: &'a str,
        symbols: &'a [&'a str],
        data: Vec<(&'a str, Vec<u8>)>,
    }

    let mut build_specs: Vec<BuildSpec> = STUB_LIBS
        .iter()
        .map(|s| BuildSpec {
            soname: s.soname,
            guest_path: s.guest_path,
            symbols: s.symbols,
            data: Vec::new(),
        })
        .collect();

    // `libart.so` is synthesized only when the active device profile pins a verified OAT version
    // (see `DeviceProfile::oat_version`); otherwise it is omitted rather than guessed.
    if let Some(oat) = oat_version {
        build_specs.push(BuildSpec {
            soname: "libart.so",
            guest_path: "/apex/com.android.art/lib64/libart.so",
            symbols: NO_FUNC_SYMS,
            data: vec![("_ZN3art9OatHeader11kOatVersionE", oat.to_vec())],
        });
    }

    let mut next_base = SYS_STUB_BASE;
    for spec in &build_specs {
        // Respect any real sysroot library provided by the caller.
        if sysroot_dirs.iter().any(|dir| dir.join(spec.soname).is_file()) {
            continue;
        }
        if next_base >= SYS_STUB_LIMIT {
            break;
        }

        let mut func_syms: Vec<(&str, u64, StubSymBody)> = Vec::with_capacity(spec.symbols.len());
        for &sym in spec.symbols {
            if let Some(builtin) = HleBuiltin::from_symbol(sym) {
                let slot_addr = trampolines.register(uc, mem, sym, builtin)?;
                let body = match libc_syscall_nr(sym) {
                    Some(nr) => StubSymBody::SyscallWrapper(nr),
                    None => StubSymBody::Dispatcher,
                };
                func_syms.push((sym, slot_addr, body));
            }
        }
        let data_syms: Vec<(&str, &[u8])> =
            spec.data.iter().map(|(n, b)| (*n, b.as_slice())).collect();
        if func_syms.is_empty() && data_syms.is_empty() {
            continue;
        }

        let (elf_bytes, phdr_addr, phnum, symbols_map, svc_slots) =
            build_stub_elf64(spec.soname, next_base, &func_syms, &data_syms, errno_addr);
        let image_size = align_up((elf_bytes.len() as u64).max(PAGE_SIZE), PAGE_SIZE);

        mem.map_labeled(
            uc,
            next_base,
            image_size,
            Prot::READ | Prot::EXEC,
            spec.guest_path,
            0,
        )?;
        mem.write(uc, next_base, &elf_bytes)?;
        let _ = uc.flush_cache(next_base, next_base + image_size);

        // Each syscall-wrapper's in-image `svc #0` dispatches to its HLE slot (identical result to
        // the dispatcher body); `svc #0` anywhere else stays a real Linux syscall.
        for (svc_addr, slot_idx) in svc_slots {
            mem.record_stub_svc_slot(svc_addr, slot_idx);
        }

        vfs.add_overlay_file(spec.guest_path, elf_bytes);

        trampolines.register_loaded_module(DlModuleEntry {
            name: spec.guest_path.to_string(),
            base_addr: next_base,
            image_size,
            phdr_addr,
            phnum,
            symbols: symbols_map,
        });

        next_base = align_up(next_base + image_size + PAGE_SIZE, SYS_STUB_STRIDE);
    }
    Ok(())
}
