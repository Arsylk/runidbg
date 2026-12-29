//! ELF images of the system files every app process has mapped: bionic, `libart.so`,
//! `libandroid_runtime.so`, the public NDK libraries, `linker64`, `app_process64` and the vDSO.
//!
//! The functions behind them are emulated in Rust, but a guest finds them the way it does on a
//! phone: imports, `dlsym`, `dladdr`, `dl_iterate_phdr`, `r_debug`, `/proc/self/maps`, the ELF tables
//! in memory and the file itself all lead to the same address in the `r-x` segment of the library
//! that exports the function. The export lists are those of Android 14 (`system_exports.txt`).
//!
//! Every emulated function ends in its *slot*, one instruction in libc's text
//! ([`layout::LIBC_SLOTS`](super::layout::LIBC_SLOTS)); hooks by name and the dispatch of the Rust
//! code hang on the slot, so a call is seen once however the guest found the function. In front of
//! the slot stands a body:
//!
//! - **System calls.** For the libc functions bionic generates as arm64 system call stubs (see
//!   [`LIBC_SYSCALL_WRAPPERS`]) it is byte for byte the `gensyscalls.py` template `mov x8,#__NR;
//!   svc #0; cmn x0,#(MAX_ERRNO+1); cneg x0,x0,hi; b.hi __set_errno_internal; ret`. The `svc #0` in
//!   the image continues at the slot; a copy of it elsewhere is a real system call.
//! - **Other libc functions**: four position-independent instructions and a branch to the slot, so
//!   that a prologue moved elsewhere by an inline hook still works.
//! - **Functions of other libraries** reach the slot through the library's GOT, as any call from
//!   one library into another does.
//!
//! `JNIEnv` and `JavaVM` functions have the same shape inside `libart.so`.
//!
//! What a phone maps but the emulator does not model (ART's heaps, the boot image, `[vvar]`) is a
//! [`SparseRegion`](crate::memory::SparseRegion): listed in maps, readable, and reported when read.

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

use unicorn_engine::unicorn_const::Prot;

use crate::backend::CpuBackend;
use crate::error::EmuResult;
use crate::loader::layout;
use crate::loader::linker::ModuleIdentity;
use crate::loader::process_image;
use crate::loader::trampoline::{stub_code, DlModuleEntry, HleBuiltin, TrampolineTable, TRAMPOLINE_BASE};
use crate::memory::{align_up, MemoryManager, SparseRegion, PAGE_SIZE};
use crate::os::VirtualFs;

/// `true` if `addr` lies in an image this module makes.
#[inline]
pub const fn is_sys_stub_addr(addr: u64) -> bool {
    layout::is_system_image_addr(addr)
}

/// Whether `addr` is code in front of a slot. Traces leave it out: they show the slot, as if the
/// guest had called that.
#[inline]
pub(crate) const fn is_function_body(addr: u64) -> bool {
    addr >= layout::SYSTEM_IMAGE_BASE
        && addr < layout::LINKER_BASE
        && !(addr >= TRAMPOLINE_BASE && addr < TRAMPOLINE_BASE + layout::LIBC_SLOTS_SIZE)
        && !(addr >= layout::LIBART_BASE + layout::LIBART_JNI_SLOTS
            && addr < layout::LIBART_BASE + layout::LIBART_JNI_SLOTS + PAGE_SIZE)
}

/// Whether `addr` lies in the text of a synthetic library: code that only leads to the emulator.
pub(crate) fn is_emulated_code(addr: u64) -> bool {
    is_sys_stub_addr(addr)
        && images(None).any(|i| {
            i.base != layout::VDSO_BASE
                && i.segments.iter().any(|s| {
                    s.perms.0 & Prot::EXEC.0 != 0 && (i.base + s.start..i.base + s.end).contains(&addr)
                })
        })
}

const APP_PROCESS: &str = "/system/bin/app_process64";
/// `PT_INTERP` of `app_process64`, a symbolic link; the linker lists itself under this name.
const LINKER_LINK: &str = "/system/bin/linker64";
const LINKER: &str = "/apex/com.android.runtime/bin/linker64";
const LIBART: &str = "/apex/com.android.art/lib64/libart.so";

/// Directory of a system library.
fn system_dir(soname: &str) -> &'static str {
    match soname {
        "libc.so" | "libdl.so" | "libm.so" => "/apex/com.android.runtime/lib64/bionic",
        "libnativehelper.so" => "/apex/com.android.art/lib64",
        "libicu.so" => "/apex/com.android.i18n/lib64",
        "libneuralnetworks.so" => "/apex/com.android.neuralnetworks/lib64",
        _ => "/system/lib64",
    }
}

/// Libraries an app may open by name (`/system/etc/public.libraries.txt` of Android 14).
pub fn is_public_library(soname: &str) -> bool {
    matches!(
        soname,
        "libandroid.so" | "libaaudio.so" | "libamidi.so" | "libbinder_ndk.so" | "libc.so"
            | "libcamera2ndk.so" | "libdl.so" | "libEGL.so" | "libGLESv1_CM.so" | "libGLESv2.so"
            | "libGLESv3.so" | "libicu.so" | "libicui18n.so" | "libicuuc.so" | "libjnigraphics.so"
            | "liblog.so" | "libmediandk.so" | "libm.so" | "libnativehelper.so"
            | "libnativewindow.so" | "libneuralnetworks.so" | "libOpenMAXAL.so" | "libOpenSLES.so"
            | "libRS.so" | "libstdc++.so" | "libsync.so" | "libvulkan.so"
            | "libwebviewchromium_plat_support.so" | "libz.so"
    )
}

/// `library: names`, the functions the system libraries export.
const EXPORTS: &str = include_str!("system_exports.txt");

/// Variables libc exports, in the order they lie at the start of its `.bss`.
pub(crate) const LIBC_OBJECTS: &[(&str, u64)] = &[
    ("environ", 8),
    ("stdin", 8),
    ("stdout", 8),
    ("stderr", 8),
    ("__stack_chk_guard", 8),
    ("optind", 4),
    ("opterr", 4),
    ("optopt", 4),
    ("optreset", 4),
    ("optarg", 8),
    ("timezone", 8),
    ("daylight", 4),
    ("tzname", 16),
    ("__progname", 8),
    ("_ctype_", 8),
    ("in6addr_any", 16),
    ("error_message_count", 4),
    ("error_one_per_line", 4),
    ("error_print_progname", 8),
    ("__sF", 3 * 152),
];

/// Offset of a variable of [`LIBC_OBJECTS`] in libc's `.bss`, and its size.
pub(crate) fn libc_object(name: &str) -> Option<(u64, u64)> {
    let mut at = 0;
    for &(n, size) in LIBC_OBJECTS {
        if n == name {
            return Some((at, size));
        }
        at = align_up(at + size, 16);
    }
    None
}

/// Bytes [`LIBC_OBJECTS`] take.
pub(crate) fn libc_objects_size() -> u64 {
    LIBC_OBJECTS.iter().fold(0, |at, &(_, size)| align_up(at + size, 16))
}

/// What the dynamic linker exports; `libdl.so` forwards to it.
const LINKER_FUNCTIONS: &[&str] = &[
    "__loader_dlopen",
    "__loader_dlclose",
    "__loader_dlsym",
    "__loader_dlerror",
    "__loader_dladdr",
    "__loader_android_update_LD_LIBRARY_PATH",
    "__loader_android_get_LD_LIBRARY_PATH",
    "__loader_dl_iterate_phdr",
    "__loader_android_dlopen_ext",
    "__loader_android_set_application_target_sdk_version",
    "__loader_android_get_application_target_sdk_version",
    "__loader_android_init_anonymous_namespace",
    "__loader_android_create_namespace",
    "__loader_dlvsym",
    "__loader_android_dlwarning",
    "__loader_cfi_fail",
    "__loader_android_link_namespaces",
    "__loader_android_link_namespaces_all_libs",
    "__loader_android_get_exported_namespace",
    "__loader_add_thread_local_dtor",
    "__loader_remove_thread_local_dtor",
    "__loader_shared_globals",
    "__loader_android_handle_signal",
];

/// `DT_NEEDED` of `libandroid_runtime.so`, as far as the process has the libraries.
const ANDROID_RUNTIME_NEEDS: &[&str] = &[
    "liblog.so", "libz.so", "libbinder_ndk.so", "libmediandk.so", "libicu.so", "libEGL.so",
    "libGLESv1_CM.so", "libGLESv2.so", "libGLESv3.so", "libvulkan.so", "libnativehelper.so",
    "libnativewindow.so", "libselinux.so", "libc++.so", "libc.so", "libm.so", "libdl.so",
];

const LIBART_FUNCTIONS: &[&str] =
    &["JNI_CreateJavaVM", "JNI_GetCreatedJavaVMs", "JNI_GetDefaultJavaVMInitArgs"];

/// Slots of the `JavaVM` functions, then of the `JNIEnv` functions.
const JNI_VM_FUNCTIONS: u64 = 8;
const JNI_ENV_FUNCTIONS: u64 = 233;
const JNI_ENV_FIRST_SLOT: u64 = crate::jni::env::ENV_TRAMPOLINE_SLOT_OFFSET as u64;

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

/// The stubs behind the C wrappers, from the same `SYSCALLS.TXT`. Nothing exports them, but bionic's
/// arm64 `libc.so` keeps its `.symtab` (`strip: { keep_symbols: true }`), where hooking code finds
/// them.
const LIBC_HIDDEN_SYSCALLS: &[(&str, u32)] = &[
    ("__brk", 214),
    ("__execve", 221),
    ("__ptrace", 117),
    ("__getpriority", 141),
    ("__preadv64", 69),
    ("__pwritev64", 70),
    ("__preadv64v2", 286),
    ("__pwritev64v2", 287),
    ("__close", 57),
    ("__getpid", 172),
    ("__mremap", 216),
    ("__ioctl", 29),
    ("__fcntl", 25),
    ("__fchmod", 52),
    ("__pipe2", 59),
    ("__dup", 23),
    ("__dup3", 24),
    ("__fsetxattr", 7),
    ("__fgetxattr", 10),
    ("__flistxattr", 13),
    ("__getdents64", 61),
    ("__openat", 56),
    ("__faccessat", 48),
    ("__fchmodat", 53),
    ("__fadvise64", 223),
    ("__fstatfs", 44),
    ("__statfs", 43),
    ("__getcwd", 17),
    ("__clock_nanosleep", 115),
    ("__timer_create", 107),
    ("__timer_settime", 110),
    ("__timer_gettime", 108),
    ("__timer_getoverrun", 109),
    ("__timer_delete", 111),
    ("__rt_sigaction", 134),
    ("__rt_sigpending", 136),
    ("__rt_sigprocmask", 135),
    ("__rt_sigsuspend", 133),
    ("__rt_sigtimedwait", 137),
    ("__rt_sigqueueinfo", 138),
    ("__signalfd4", 74),
    ("__socket", 198),
    ("__socketpair", 199),
    ("__connect", 203),
    ("__accept4", 242),
    ("__sendto", 206),
    ("__recvmsg", 212),
    ("__sendmsg", 211),
    ("__recvmmsg", 243),
    ("__sendmmsg", 269),
    ("__sched_getaffinity", 123),
    ("__getcpu", 168),
    ("__reboot", 142),
    ("__epoll_create1", 20),
    ("__epoll_pwait", 22),
    ("__eventfd", 19),
    ("__exit_group", 94),
    ("__exit", 93),
    ("__pselect6", 72),
    ("__ppoll", 73),
    ("__set_tid_address", 96),
    ("__sync_file_range", 84),
    ("__waitid", 95),
    ("__clock_getres", 114),
    ("__clock_gettime", 113),
    ("__gettimeofday", 169),
    ("__pidfd_open", 434),
    ("__pidfd_getfd", 438),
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

// --- AArch64 code ---
const RET: u32 = 0xD65F_03C0;
const NOP: u32 = 0xD503_201F;
const BTI_C: u32 = 0xD503_245F;
const MRS_X16_TPIDR: u32 = 0xD53B_D050; // mrs x16, tpidr_el0
const MOV_X17_X30: u32 = 0xAA1E_03F1; // mov x17, x30
const BLR_X8: u32 = 0xD63F_0100;
const MOVZ_X8: u32 = 0xD280_0008; // movz x8, #imm16   -> | (nr << 5)
const SVC_0: u32 = 0xD400_0001; // svc #0
const CMN_X0_4096: u32 = 0xB140_041F; // cmn x0, #(MAX_ERRNO+1) == cmn x0, #4096
const CNEG_X0_X0_HI: u32 = 0xDA80_9400; // cneg x0, x0, hi
const BHI: u32 = 0x5400_0008; // b.hi #0 -> | ((imm19 & 0x7FFFF) << 5)
/// `errno = w0; return -1`; the address of `errno` is in the thread's TLS.
const SET_ERRNO_INTERNAL: [u32; 5] = [
    0xD53B_D041, // mrs x1, tpidr_el0
    0xF940_0821, // ldr x1, [x1, #16]
    0xB900_0020, // str w0, [x1]
    0x9280_0000, // mov x0, #-1
    RET,
];

/// Bytes a function takes in the text of an image.
const FUNCTION_STRIDE: u64 = 32;
const PAGE: usize = PAGE_SIZE as usize;

/// `b target` at `pc`.
fn branch(pc: u64, target: u64) -> u32 {
    let words = (target.wrapping_sub(pc) as i64) >> 2;
    debug_assert!((-(1 << 25)..1 << 25).contains(&words));
    0x1400_0000 | (words as u32 & 0x03FF_FFFF)
}

/// Body of a function whose slot lies in the same image.
fn local_body(pc: u64, slot: u64) -> Vec<u32> {
    vec![BTI_C, MRS_X16_TPIDR, MOV_X17_X30, NOP, branch(pc + 16, slot)]
}

/// Body of a function that jumps to the address in the GOT entry at `got`, like a PLT entry.
fn far_body(pc: u64, got: u64) -> Vec<u32> {
    let pages = ((got & !0xFFF).wrapping_sub((pc + 4) & !0xFFF) as i64 >> 12) as u32;
    let low = (got & 0xFFF) as u32;
    vec![
        BTI_C,
        0x9000_0010 | ((pages & 3) << 29) | (((pages >> 2) & 0x7_FFFF) << 5), // adrp x16, got
        0xF940_0211 | ((low / 8) << 10),                                     // ldr x17, [x16, #lo]
        0x9100_0210 | (low << 10),                                           // add x16, x16, #lo
        0xD61F_0220,                                                         // br x17
    ]
}

/// Code of an exported function.
#[derive(Clone, Copy)]
enum Body {
    /// Ends in the slot at this address.
    Slot(u64),
    /// bionic's stub for a system call; continues at the slot from its `svc #0`.
    Syscall(u32, u64),
    /// Real code, run as it is.
    Code(&'static [u32]),
}

/// Where the bytes of an exported variable are.
enum Object<'a> {
    Rodata(&'a [u8]),
    /// Address relative to the image and size, in `.bss`.
    Bss(u64, u64),
}

/// What an image is made of.
#[derive(Default)]
struct ImageSpec<'a> {
    /// The mapped file.
    path: &'a str,
    /// How the linker names it, if not by `path`.
    link_name: Option<&'a str>,
    soname: &'a str,
    base: u64,
    interp: Option<&'a str>,
    needed: &'a [&'a str],
    functions: Vec<(&'a str, Body)>,
    /// System call stubs that are not exported. An image that has some keeps its `.symtab`.
    hidden: &'a [(&'a str, u32)],
    objects: Vec<(&'a str, Object<'a>)>,
    /// Offset of the text segment, 0: right behind the tables.
    text: u64,
    /// Further code at fixed offsets.
    code: Vec<(u64, Vec<u32>)>,
    /// Pointers at the start of `.data.rel.ro`, relocated.
    pointers: Vec<u64>,
    /// Bytes of `.data` (rounded up to a page) and of `.bss`.
    data: u64,
    bss: u64,
    entry: u64,
    /// `DT_DEBUG` points here.
    debug: Option<u64>,
    /// Only a headers-and-text segment, as the kernel's vDSO.
    vdso: bool,
}

/// One `PT_LOAD` segment of an image, page-aligned; file offset and address in the image are equal.
#[derive(Debug, Clone)]
struct Segment {
    start: u64,
    end: u64,
    perms: Prot,
}

/// A system file and how it is mapped.
pub struct SystemImage {
    pub path: String,
    /// Name in `link_map` and `dladdr`.
    pub link_name: String,
    pub soname: String,
    pub base: u64,
    /// Bytes from `base` to the end of `.bss`.
    pub size: u64,
    /// The file.
    pub file: Vec<u8>,
    pub(crate) content: (usize, u64),
    pub phnum: u16,
    /// Address of `PT_DYNAMIC`.
    pub dynamic: u64,
    /// Exported names and their addresses.
    pub symbols: HashMap<String, u64>,
    /// The image as the linker leaves it in memory, up to the end of its `.data`.
    memory: Vec<u8>,
    segments: Vec<Segment>,
    /// `svc #0` of the system call stubs and the slot each stands for.
    svc_slots: Vec<(u64, u64)>,
    /// Start of `.data.rel.ro` in the image.
    pointers: u64,
    entry: u64,
}

/// Offset of the program headers in every image.
const PHDR_OFFSET: u64 = 64;

impl SystemImage {
    /// Address of the program headers.
    pub fn phdr(&self) -> u64 {
        self.base + PHDR_OFFSET
    }

    /// `e_entry`, relocated.
    pub fn entry(&self) -> u64 {
        self.entry
    }

    fn build(spec: ImageSpec) -> Self {
        let n = spec.functions.len() + spec.objects.len();
        let base = spec.base;
        let nbuckets = (n / 2).max(1) as u32;
        let bloom_size = (n / 16).max(1).next_power_of_two();

        // Symbols in the order of their GNU hash bucket, as DT_GNU_HASH wants them.
        enum Kind<'a> {
            Function(usize),
            Object(&'a Object<'a>),
        }
        let mut symbols: Vec<(&str, u32, Kind)> = Vec::with_capacity(n);
        for (i, (name, _)) in spec.functions.iter().enumerate() {
            symbols.push((name, gnu_hash(name.as_bytes()), Kind::Function(i)));
        }
        for (name, object) in &spec.objects {
            symbols.push((name, gnu_hash(name.as_bytes()), Kind::Object(object)));
        }
        symbols.sort_by(|a, b| (a.1 % nbuckets, a.0).cmp(&(b.1 % nbuckets, b.0)));

        let mut dynstr = vec![0u8];
        let add_str = |s: &str, tab: &mut Vec<u8>| -> u32 {
            let at = tab.len() as u32;
            tab.extend_from_slice(s.as_bytes());
            tab.push(0);
            at
        };
        let soname_at = add_str(spec.soname, &mut dynstr);
        let needed: Vec<u32> = spec.needed.iter().map(|s| add_str(s, &mut dynstr)).collect();
        let names: Vec<u32> = symbols.iter().map(|s| add_str(s.0, &mut dynstr)).collect();

        // Read-only segment: headers, symbol tables, .rodata.
        let phnum = if spec.vdso { 2 } else { 8 } + usize::from(spec.interp.is_some());
        let align8 = |x: usize| (x + 7) & !7;
        let interp_at = PHDR_OFFSET as usize + 56 * phnum;
        let interp_len = spec.interp.map_or(0, |s| s.len() + 1);
        let dynsym_at = align8(interp_at + interp_len);
        let dynstr_at = dynsym_at + (n + 1) * 24;
        let hash_at = align8(dynstr_at + dynstr.len());
        let hash_len = (2 + nbuckets as usize + n + 1) * 4;
        let gnuhash_at = align8(hash_at + hash_len);
        let gnuhash_len = 16 + bloom_size * 8 + (nbuckets as usize + n) * 4;
        let rodata_at = align8(gnuhash_at + gnuhash_len);
        let rodata_len: usize = spec
            .objects
            .iter()
            .map(|(_, o)| if let Object::Rodata(b) = o { align8(b.len()) } else { 0 })
            .sum();
        let mut tables_end = rodata_at + rodata_len;

        // The vDSO keeps its dynamic section and code in the same segment.
        let mut dynamic: Vec<(u64, u64)> = needed.iter().map(|&at| (1, u64::from(at))).collect();
        dynamic.extend([
            (14, u64::from(soname_at)),
            (4, hash_at as u64),
            (0x6fff_fef5, gnuhash_at as u64),
            (5, dynstr_at as u64),
            (6, dynsym_at as u64),
            (10, dynstr.len() as u64),
            (11, 24),
        ]);
        if spec.debug.is_some() {
            dynamic.push((21, 0));
        }
        dynamic.push((0, 0));
        let dynamic_len = dynamic.len() * 16;
        let mut dynamic_at = align8(tables_end);
        let text_at = if spec.vdso {
            tables_end = dynamic_at + dynamic_len;
            (tables_end + 31) & !31
        } else {
            (spec.text as usize).max(tables_end.next_multiple_of(PAGE))
        };
        assert!(spec.text == 0 || text_at == spec.text as usize, "{}: tables too long", spec.path);

        // Code: the exported functions, `__set_errno_internal`, the parts at fixed offsets.
        let functions_len = spec.functions.len() * FUNCTION_STRIDE as usize;
        let errno_at = text_at + functions_len;
        let hidden_at = errno_at + FUNCTION_STRIDE as usize;
        let hidden_end = hidden_at + spec.hidden.len() * FUNCTION_STRIDE as usize;
        let mut text_end = hidden_end;
        for (at, words) in &spec.code {
            assert!(*at as usize >= hidden_end, "{}: functions overlap other code", spec.path);
            text_end = text_end.max(*at as usize + words.len() * 4);
        }
        let relro_at = text_end.next_multiple_of(PAGE);
        let pointers_at = relro_at;
        let got_at = pointers_at + spec.pointers.len() * 8;
        let far = !(layout::LIBC_BASE..layout::LIBC_BASE + layout::LIBC_BSS).contains(&base);
        let got_len = if far { spec.functions.len() * 8 } else { 0 };
        if !spec.vdso {
            dynamic_at = (got_at + got_len + 15) & !15;
        }
        let relro_end = (dynamic_at + dynamic_len).next_multiple_of(PAGE);
        let data_at = relro_end;
        let data_end = data_at + (spec.data as usize).next_multiple_of(PAGE);
        let image_len = if spec.vdso { PAGE } else { data_end };
        if spec.vdso {
            assert!(text_end <= PAGE, "vDSO longer than a page");
        }

        let mut file = vec![0u8; image_len];
        let put = |b: &mut [u8], at: usize, v: &[u8]| b[at..at + v.len()].copy_from_slice(v);
        let mut relocations = Vec::new();
        let mut svc_slots = Vec::new();
        let mut addresses = HashMap::with_capacity(n);

        for (i, (_, body)) in spec.functions.iter().enumerate() {
            let at = text_at + i * FUNCTION_STRIDE as usize;
            let pc = base + at as u64;
            let words = match *body {
                Body::Slot(slot) if far => {
                    let got = base + (got_at + i * 8) as u64;
                    relocations.push((got, slot));
                    far_body(pc, got)
                }
                Body::Slot(slot) => local_body(pc, slot),
                Body::Syscall(nr, slot) => {
                    svc_slots.push((pc + 4, (slot - TRAMPOLINE_BASE) / 4));
                    let fail = (errno_at - (at + 16)) as u32 / 4;
                    vec![MOVZ_X8 | (nr << 5), SVC_0, CMN_X0_4096, CNEG_X0_X0_HI, BHI | (fail << 5), RET]
                }
                Body::Code(words) => words.to_vec(),
            };
            for (k, word) in words.iter().enumerate() {
                put(&mut file, at + k * 4, &word.to_le_bytes());
            }
        }
        if !spec.vdso {
            for (k, word) in SET_ERRNO_INTERNAL.iter().enumerate() {
                put(&mut file, errno_at + k * 4, &word.to_le_bytes());
            }
        }
        let syscall_stub = |at: usize, nr: u32| {
            let fail = (errno_at as i64 - (at + 16) as i64) as u32 / 4;
            [MOVZ_X8 | (nr << 5), SVC_0, CMN_X0_4096, CNEG_X0_X0_HI, BHI | ((fail & 0x7_ffff) << 5), RET]
        };
        for (i, (_, nr)) in spec.hidden.iter().enumerate() {
            let at = hidden_at + i * FUNCTION_STRIDE as usize;
            for (k, word) in syscall_stub(at, *nr).iter().enumerate() {
                put(&mut file, at + k * 4, &word.to_le_bytes());
            }
        }
        for (at, words) in &spec.code {
            for (k, word) in words.iter().enumerate() {
                put(&mut file, *at as usize + k * 4, &word.to_le_bytes());
            }
        }
        for (i, &target) in spec.pointers.iter().enumerate() {
            relocations.push((base + (pointers_at + i * 8) as u64, target));
        }

        // Section numbers: 1 .text, 2 .rodata, 3 .bss, 4 .dynsym, 5 .dynstr, ...
        let mut rodata_next = rodata_at;
        for (i, (name, _, kind)) in symbols.iter().enumerate() {
            let sym = dynsym_at + (i + 1) * 24;
            let (info, section, value, size) = match kind {
                Kind::Function(f) => {
                    let len = match spec.functions[*f].1 {
                        Body::Slot(_) => 20,
                        Body::Syscall(..) => 24,
                        Body::Code(words) => words.len() * 4,
                    };
                    (0x12u8, 1u16, (text_at + f * FUNCTION_STRIDE as usize) as u64, len as u64)
                }
                Kind::Object(Object::Rodata(bytes)) => {
                    let at = rodata_next;
                    rodata_next += align8(bytes.len());
                    put(&mut file, at, bytes);
                    (0x11, 2, at as u64, bytes.len() as u64)
                }
                Kind::Object(Object::Bss(at, size)) => (0x11, 3, *at, *size),
            };
            put(&mut file, sym, &names[i].to_le_bytes());
            file[sym + 4] = info;
            put(&mut file, sym + 6, &section.to_le_bytes());
            put(&mut file, sym + 8, &value.to_le_bytes());
            put(&mut file, sym + 16, &size.to_le_bytes());
            addresses.insert(name.to_string(), base + value);
        }
        put(&mut file, dynstr_at, &dynstr);

        // DT_HASH
        let mut buckets = vec![0u32; nbuckets as usize];
        let mut chains = vec![0u32; n + 1];
        for (i, (name, ..)) in symbols.iter().enumerate() {
            let b = (sysv_hash(name.as_bytes()) % nbuckets) as usize;
            chains[i + 1] = std::mem::replace(&mut buckets[b], i as u32 + 1);
        }
        let words = [nbuckets, n as u32 + 1].into_iter().chain(buckets).chain(chains);
        for (k, word) in words.enumerate() {
            put(&mut file, hash_at + k * 4, &word.to_le_bytes());
        }

        // DT_GNU_HASH
        let mut bloom = vec![0u64; bloom_size];
        let mut buckets = vec![0u32; nbuckets as usize];
        let mut chain = vec![0u32; n];
        for (i, &(_, h, _)) in symbols.iter().enumerate() {
            bloom[(h as usize / 64) % bloom_size] |= 1 << (h % 64) | 1 << ((h >> 6) % 64);
            let bucket = &mut buckets[(h % nbuckets) as usize];
            if *bucket == 0 {
                *bucket = i as u32 + 1;
            }
            let last = symbols.get(i + 1).is_none_or(|s| s.1 % nbuckets != h % nbuckets);
            chain[i] = (h & !1) | u32::from(last);
        }
        for (k, word) in [nbuckets, 1, bloom_size as u32, 6].iter().enumerate() {
            put(&mut file, gnuhash_at + k * 4, &word.to_le_bytes());
        }
        for (k, word) in bloom.iter().enumerate() {
            put(&mut file, gnuhash_at + 16 + k * 8, &word.to_le_bytes());
        }
        for (k, word) in buckets.iter().chain(&chain).enumerate() {
            put(&mut file, gnuhash_at + 16 + bloom_size * 8 + k * 4, &word.to_le_bytes());
        }

        for (k, (tag, value)) in dynamic.iter().enumerate() {
            put(&mut file, dynamic_at + k * 16, &tag.to_le_bytes());
            put(&mut file, dynamic_at + k * 16 + 8, &value.to_le_bytes());
            if let (21, Some(debug)) = (*tag, spec.debug) {
                relocations.push((base + (dynamic_at + k * 16 + 8) as u64, debug));
            }
        }
        if let Some(interp) = spec.interp {
            put(&mut file, interp_at, interp.as_bytes());
        }

        // Program headers.
        const R: u32 = 4;
        const RX: u32 = 5;
        const RW: u32 = 6;
        let phdrs_len = phnum * 56;
        let mut phdrs: Vec<(u32, u32, usize, usize, usize, u64)> = Vec::new();
        if spec.vdso {
            phdrs.push((1, RX, 0, text_end, text_end, PAGE_SIZE));
            phdrs.push((2, R, dynamic_at, dynamic_len, dynamic_len, 8));
        } else {
            phdrs.push((6, R, PHDR_OFFSET as usize, phdrs_len, phdrs_len, 8));
            if spec.interp.is_some() {
                phdrs.push((3, R, interp_at, interp_len, interp_len, 1));
            }
            let data_len = data_end - data_at;
            phdrs.push((1, R, 0, tables_end, tables_end, PAGE_SIZE));
            phdrs.push((1, RX, text_at, text_end - text_at, text_end - text_at, PAGE_SIZE));
            phdrs.push((1, RW, relro_at, relro_end - relro_at, relro_end - relro_at, PAGE_SIZE));
            phdrs.push((1, RW, data_at, data_len, data_len + spec.bss as usize, PAGE_SIZE));
            phdrs.push((2, RW, dynamic_at, dynamic_len, dynamic_len, 8));
            phdrs.push((0x6474_e552, R, relro_at, relro_end - relro_at, relro_end - relro_at, 1));
            phdrs.push((0x6474_e551, RW, 0, 0, 0, 0)); // PT_GNU_STACK
        }
        debug_assert_eq!(phdrs.len(), phnum);
        for (k, (kind, flags, at, filesz, memsz, align)) in phdrs.iter().enumerate() {
            let ph = PHDR_OFFSET as usize + k * 56;
            put(&mut file, ph, &kind.to_le_bytes());
            put(&mut file, ph + 4, &flags.to_le_bytes());
            for (field, v) in [*at, *at, *at, *filesz, *memsz].iter().enumerate() {
                put(&mut file, ph + 8 + field * 8, &(*v as u64).to_le_bytes());
            }
            put(&mut file, ph + 48, &align.to_le_bytes());
        }

        // Section headers, behind the loaded part of the file.
        let mut shstrtab = vec![0u8];
        let mut sections = vec![[0u64; 10]];
        let mut section = |name: &str, kind: u64, flags: u64, at: usize, size: usize, link: u64, info: u64, align: u64, entsize: u64| {
            let name = u64::from(add_str(name, &mut shstrtab));
            let addr = if flags & 2 != 0 { at as u64 } else { 0 };
            sections.push([name, kind, flags, addr, at as u64, size as u64, link, info, align, entsize]);
        };
        section(".text", 1, 6, text_at, text_end - text_at, 0, 0, 16, 0);
        section(".rodata", 1, 2, rodata_at, rodata_len, 0, 0, 8, 0);
        section(".bss", 8, 3, data_end, spec.bss as usize, 0, 0, 16, 0);
        section(".dynsym", 11, 2, dynsym_at, (n + 1) * 24, 5, 1, 8, 24);
        section(".dynstr", 3, 2, dynstr_at, dynstr.len(), 0, 0, 1, 0);
        section(".hash", 5, 2, hash_at, hash_len, 4, 0, 4, 4);
        section(".gnu.hash", 0x6fff_fff6, 2, gnuhash_at, gnuhash_len, 4, 0, 8, 0);
        section(".dynamic", 6, 3, dynamic_at, dynamic_len, 5, 0, 8, 16);
        // `.symtab`: the local symbols first, then the exported ones.
        let mut symtab = vec![0u8; 24];
        let mut strtab = vec![0u8];
        if !spec.hidden.is_empty() {
            let local = std::iter::once(("__set_errno_internal", errno_at, SET_ERRNO_INTERNAL.len() * 4)).chain(
                spec.hidden.iter().enumerate().map(|(i, (name, _))| (*name, hidden_at + i * FUNCTION_STRIDE as usize, 24)),
            );
            for (name, at, size) in local {
                symtab.extend(add_str(name, &mut strtab).to_le_bytes());
                // STB_LOCAL and STT_FUNC, STV_HIDDEN, in `.text`
                symtab.extend([0x02, 0x02, 1, 0]);
                symtab.extend((at as u64).to_le_bytes());
                symtab.extend((size as u64).to_le_bytes());
            }
            for (i, (name, ..)) in symbols.iter().enumerate() {
                let sym = dynsym_at + (i + 1) * 24;
                symtab.extend(add_str(name, &mut strtab).to_le_bytes());
                symtab.extend_from_slice(&file[sym + 4..sym + 24]);
            }
            // In lld's order, `.symtab`, `.shstrtab`, `.strtab`: some readers take the last string
            // table for that of the symbols.
            file.resize(align8(image_len), 0);
            section(".symtab", 2, 0, file.len(), symtab.len(), 11, 2 + spec.hidden.len() as u64, 8, 24);
            file.extend_from_slice(&symtab);
        }
        let shstrtab_at = file.len();
        section(".shstrtab", 3, 0, shstrtab_at, 0, 0, 0, 1, 0);
        if !spec.hidden.is_empty() {
            section(".strtab", 3, 0, 0, strtab.len(), 0, 0, 1, 0);
        }
        let names_index = sections.iter().rposition(|s| s[4] == shstrtab_at as u64 && s[1] == 3).unwrap_or(0);
        sections[names_index][5] = shstrtab.len() as u64;
        let strtab_at = shstrtab_at + shstrtab.len();
        if !spec.hidden.is_empty() {
            sections[names_index + 1][4] = strtab_at as u64;
        } else {
            strtab.clear();
        }
        let shoff = align8(strtab_at + strtab.len());
        if !spec.vdso {
            file.extend_from_slice(&shstrtab);
            file.extend_from_slice(&strtab);
            file.resize(shoff, 0);
            for s in &sections {
                for (k, v) in s.iter().enumerate() {
                    if matches!(k, 0 | 1 | 6 | 7) {
                        file.extend_from_slice(&(*v as u32).to_le_bytes());
                    } else {
                        file.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
        }

        // ELF header
        put(&mut file, 0, b"\x7fELF\x02\x01\x01");
        put(&mut file, 0x10, &3u16.to_le_bytes());
        put(&mut file, 0x12, &183u16.to_le_bytes());
        put(&mut file, 0x14, &1u32.to_le_bytes());
        put(&mut file, 0x18, &spec.entry.to_le_bytes());
        put(&mut file, 0x20, &PHDR_OFFSET.to_le_bytes());
        put(&mut file, 0x34, &64u16.to_le_bytes());
        put(&mut file, 0x36, &56u16.to_le_bytes());
        put(&mut file, 0x38, &(phnum as u16).to_le_bytes());
        put(&mut file, 0x3a, &64u16.to_le_bytes());
        if !spec.vdso {
            put(&mut file, 0x28, &(shoff as u64).to_le_bytes());
            put(&mut file, 0x3c, &(sections.len() as u16).to_le_bytes());
            put(&mut file, 0x3e, &(names_index as u16).to_le_bytes());
        }

        let segment = |start: usize, end: usize, perms| Segment {
            start: start as u64,
            end: end as u64,
            perms,
        };
        let segments = if spec.vdso {
            vec![segment(0, PAGE, Prot::READ | Prot::EXEC)]
        } else {
            vec![
                segment(0, text_at, Prot::READ),
                segment(text_at, relro_at, Prot::READ | Prot::EXEC),
                segment(relro_at, relro_end, Prot::READ),
                segment(data_at, data_end, Prot::READ | Prot::WRITE),
            ]
        };
        let mut memory = file[..image_len].to_vec();
        for (at, value) in relocations {
            put(&mut memory, (at - base) as usize, &u64::to_le_bytes(value));
        }
        Self {
            path: spec.path.to_string(),
            link_name: spec.link_name.unwrap_or(spec.path).to_string(),
            soname: spec.soname.to_string(),
            base,
            size: image_len as u64 + spec.bss,
            content: ModuleIdentity::content_of(&file),
            file,
            phnum: phnum as u16,
            dynamic: base + dynamic_at as u64,
            symbols: addresses,
            segments,
            memory,
            svc_slots,
            pointers: pointers_at as u64,
            entry: if spec.entry == 0 { 0 } else { base + spec.entry },
        }
    }
}

/// The slots every emulator starts with: one for each function the system libraries export.
pub(crate) struct Catalogue {
    pub(crate) slots: Arc<Vec<HleBuiltin>>,
    /// Address of the slot of each name.
    pub(crate) names: Arc<HashMap<String, u64>>,
    /// Tells apart catalogues whose slots mean different functions.
    pub(crate) fingerprint: String,
    /// The images except `libart.so`, in the order the linker lists them.
    images: Vec<SystemImage>,
    /// Address of a function by its name: that of the first library that exports it.
    entries: HashMap<String, u64>,
    /// Functions by address.
    by_address: BTreeMap<u64, (usize, String)>,
}

impl Catalogue {
    /// The address a guest calls for the slot at `slot`: the exported function, or for a name no
    /// system library exports the body kept for it in libc.
    pub(crate) fn entry(&self, name: &str, slot: u64) -> u64 {
        if let Some(&entry) = self.entries.get(name) {
            return entry;
        }
        let local = ((slot - TRAMPOLINE_BASE) / 4).wrapping_sub(self.slots.len() as u64);
        if local < LOCAL_FUNCTIONS {
            layout::LIBC_BASE + layout::LIBC_LOCAL_FUNCTIONS + local * FUNCTION_STRIDE
        } else {
            slot
        }
    }

    /// The function `name` as the first of `libraries` that has it exports it.
    pub(crate) fn exported_by<'a>(
        &self,
        name: &str,
        mut libraries: impl Iterator<Item = &'a str>,
    ) -> Option<u64> {
        libraries.find_map(|lib| {
            self.images.iter().find(|i| i.soname == lib)?.symbols.get(name).copied()
        })
    }
}

/// How many functions beyond the exported ones have a body in libc.
const LOCAL_FUNCTIONS: u64 = (layout::LIBC_SLOTS - layout::LIBC_LOCAL_FUNCTIONS) / FUNCTION_STRIDE;

pub(crate) fn catalogue() -> &'static Catalogue {
    static CATALOGUE: OnceLock<Catalogue> = OnceLock::new();
    CATALOGUE.get_or_init(|| {
        let libraries: Vec<(&str, Vec<&str>)> = EXPORTS
            .lines()
            .filter(|l| !l.starts_with('#'))
            .filter_map(|l| l.split_once(": "))
            .map(|(lib, names)| (lib, names.split(' ').collect()))
            .collect();

        let mut slots = Vec::new();
        let mut names: HashMap<String, u64> = HashMap::new();
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        let exported = libraries.iter().flat_map(|(_, names)| names.iter().copied());
        for name in exported
            .chain(LIBART_FUNCTIONS.iter().copied())
            .chain(LINKER_FUNCTIONS.iter().copied())
        {
            if names.contains_key(name) {
                continue;
            }
            names.insert(name.to_string(), TRAMPOLINE_BASE + slots.len() as u64 * 4);
            slots.push(
                HleBuiltin::from_symbol(name)
                    .unwrap_or_else(|| HleBuiltin::UnimplementedStub(name.to_string())),
            );
            for b in name.bytes().chain([b' ']) {
                hash = (hash ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
            }
        }
        let body = |lib: &str, name: &str| {
            let slot = names[name];
            match (lib, libc_syscall_nr(name)) {
                ("libc.so", Some(nr)) => Body::Syscall(nr, slot),
                _ => Body::Slot(slot),
            }
        };

        let mut images = vec![linker_image(&names), app_process_image(), vdso_image()];
        for (i, (lib, exports)) in libraries.iter().enumerate() {
            let path = format!("{}/{lib}", system_dir(lib));
            let functions: Vec<(&str, Body)> = exports.iter().map(|n| (*n, body(lib, n))).collect();
            let spec = if *lib == "libc.so" {
                libc_spec(&path, functions, slots.len() as u64)
            } else {
                // Page-aligned places, a few of them at uneven distances.
                let i = i as u64;
                let base = layout::SYSTEM_IMAGE_BASE + 0x1200_0000 + i * 0x0140_0000 + ((i * 0x35) & 0xff) * PAGE_SIZE;
                let mut spec = ImageSpec {
                    path: &path,
                    soname: lib,
                    base,
                    functions,
                    needed: match *lib {
                        "libdl.so" => &["ld-android.so"],
                        "libandroid_runtime.so" => ANDROID_RUNTIME_NEEDS,
                        _ => &["libc.so", "libdl.so"],
                    },
                    data: PAGE_SIZE,
                    ..ImageSpec::default()
                };
                if *lib == "libm.so" {
                    spec.objects = vec![
                        ("signgam", Object::Rodata(&[0; 4])),
                        ("__fe_dfl_env", Object::Rodata(&[0; 8])),
                    ];
                }
                spec
            };
            images.push(SystemImage::build(spec));
        }

        let mut entries = HashMap::new();
        let mut by_address = BTreeMap::new();
        for (i, image) in images.iter().enumerate() {
            for (name, &address) in image.symbols.iter().filter(|(n, _)| names.contains_key(*n)) {
                by_address.insert(address, (i, name.clone()));
                entries.entry(name.clone()).or_insert(address);
            }
        }
        Catalogue {
            slots: Arc::new(slots),
            names: Arc::new(names),
            fingerprint: format!("exports:{hash:016x}"),
            images,
            entries,
            by_address,
        }
    })
}

fn libc_spec<'a>(path: &'a str, functions: Vec<(&'a str, Body)>, slots: u64) -> ImageSpec<'a> {
    let mut locals = Vec::with_capacity(LOCAL_FUNCTIONS as usize * 8);
    for i in 0..LOCAL_FUNCTIONS {
        let pc = layout::LIBC_BASE + layout::LIBC_LOCAL_FUNCTIONS + i * FUNCTION_STRIDE;
        let mut words = local_body(pc, TRAMPOLINE_BASE + (slots + i) * 4);
        words.resize(FUNCTION_STRIDE as usize / 4, 0);
        locals.extend(words);
    }
    let mut slot_page = vec![RET; layout::LIBC_SLOTS_SIZE as usize / 4];
    for (address, words) in stub_code() {
        let at = ((address - TRAMPOLINE_BASE) / 4) as usize;
        slot_page[at..at + words.len()].copy_from_slice(words);
    }
    ImageSpec {
        path,
        soname: "libc.so",
        hidden: LIBC_HIDDEN_SYSCALLS,
        base: layout::LIBC_BASE,
        functions,
        objects: LIBC_OBJECTS
            .iter()
            .map(|&(name, size)| {
                let at = libc_object(name).map_or(0, |o| o.0);
                (name, Object::Bss(layout::LIBC_BSS + at, size))
            })
            .collect(),
        needed: &["ld-android.so", "libdl.so"],
        text: layout::LIBC_TEXT,
        code: vec![(layout::LIBC_LOCAL_FUNCTIONS, locals), (layout::LIBC_SLOTS, slot_page)],
        data: PAGE_SIZE,
        bss: layout::LIBC_BSS_SIZE,
        ..ImageSpec::default()
    }
}

/// The program: `app_process64`.
pub(crate) fn app_process() -> &'static SystemImage {
    &catalogue().images[1]
}

/// Address of a symbol of the dynamic linker.
pub(crate) fn linker_symbol(name: &str) -> u64 {
    catalogue().images[0].symbols.get(name).copied().unwrap_or(0)
}

/// `struct r_debug` in the linker's `.data`.
pub(crate) fn r_debug_address() -> u64 {
    let linker = &catalogue().images[0];
    linker.base + linker.segments.last().map_or(0, |s| s.start)
}

fn linker_image(names: &HashMap<String, u64>) -> SystemImage {
    let mut functions: Vec<(&str, Body)> =
        LINKER_FUNCTIONS.iter().map(|n| (*n, Body::Slot(names[*n]))).collect();
    // Debuggers stop here when the list of libraries changes.
    functions.push(("rtld_db_dlactivity", Body::Code(&[BTI_C, RET])));
    SystemImage::build(ImageSpec {
        path: LINKER,
        link_name: Some(LINKER_LINK),
        soname: "ld-android.so",
        base: layout::LINKER_BASE,
        functions,
        // The entry point: hands the initial stack to the linker's start-up code.
        code: vec![(LINKER_START, vec![BTI_C, 0x9100_03E0 /* mov x0, sp */, RET])],
        data: PAGE_SIZE,
        entry: LINKER_START,
        ..ImageSpec::default()
    })
}

const LINKER_START: u64 = 0x2000;
const APP_PROCESS_START: u64 = 0x1800;

fn app_process_image() -> SystemImage {
    SystemImage::build(ImageSpec {
        path: APP_PROCESS,
        soname: "",
        base: layout::APP_PROCESS_BASE,
        interp: Some(LINKER_LINK),
        needed: &["libandroid_runtime.so", "liblog.so", "libc++.so", "libc.so", "libm.so", "libdl.so"],
        // `_start`: bti c; mov x29, #0; mov x30, #0; mov x0, sp; brk
        code: vec![(APP_PROCESS_START, vec![BTI_C, 0xD280_001D, 0xD280_001E, 0x9100_03E0, 0xD420_0020])],
        data: PAGE_SIZE,
        entry: APP_PROCESS_START,
        // r_debug is the first thing in the linker's .data, see `r_debug_address`.
        debug: Some(layout::LINKER_BASE + LINKER_DATA),
        ..ImageSpec::default()
    })
}

/// Offset of the linker's `.data`; checked when the images are installed.
const LINKER_DATA: u64 = 0x4000;

fn vdso_image() -> SystemImage {
    // The generic fallback of the kernel's vDSO: the system call itself.
    const fn call(nr: u32) -> [u32; 3] {
        [MOVZ_X8 | (nr << 5), SVC_0, RET]
    }
    const SIGRETURN: [u32; 3] = call(139);
    const GETTIMEOFDAY: [u32; 3] = call(169);
    const CLOCK_GETTIME: [u32; 3] = call(113);
    const CLOCK_GETRES: [u32; 3] = call(114);
    SystemImage::build(ImageSpec {
        path: "[vdso]",
        soname: "linux-vdso.so.1",
        base: layout::VDSO_BASE,
        functions: vec![
            ("__kernel_rt_sigreturn", Body::Code(&SIGRETURN)),
            ("__kernel_gettimeofday", Body::Code(&GETTIMEOFDAY)),
            ("__kernel_clock_gettime", Body::Code(&CLOCK_GETTIME)),
            ("__kernel_clock_getres", Body::Code(&CLOCK_GETRES)),
        ],
        vdso: true,
        ..ImageSpec::default()
    })
}

/// `libart.so`; with `oat_version` it exports `art::OatHeader::kOatVersion`, which is not guessed.
pub(crate) fn libart_image(oat_version: Option<[u8; 4]>) -> &'static SystemImage {
    static IMAGES: Mutex<BTreeMap<Option<[u8; 4]>, &'static SystemImage>> =
        Mutex::new(BTreeMap::new());
    let mut images = IMAGES.lock().unwrap_or_else(|e| e.into_inner());
    images.entry(oat_version).or_insert_with(|| {
        let names = &catalogue().names;
        let entries = layout::LIBART_BASE + LIBART_JNI_FUNCTIONS;
        let slots = layout::LIBART_BASE + layout::LIBART_JNI_SLOTS;
        let count = JNI_ENV_FIRST_SLOT + JNI_ENV_FUNCTIONS;
        let mut functions = Vec::new();
        for i in 0..count {
            let mut words = local_body(entries + i * FUNCTION_STRIDE, slots + i * 4);
            words.resize(FUNCTION_STRIDE as usize / 4, 0);
            functions.extend(words);
        }
        let entry = |i: u64| entries + i * FUNCTION_STRIDE;
        // JNIInvokeInterface, then JNINativeInterface.
        let mut tables: Vec<u64> = (0..JNI_VM_FUNCTIONS)
            .map(|i| if i < 3 { 0 } else { entry(i) })
            .collect();
        tables.extend((0..JNI_ENV_FUNCTIONS).map(|i| if i < 4 { 0 } else { entry(JNI_ENV_FIRST_SLOT + i) }));
        let return_at = layout::RET_MAGIC_ADDR - layout::LIBART_BASE;
        let version = oat_version.unwrap_or_default();
        Box::leak(Box::new(SystemImage::build(ImageSpec {
            path: LIBART,
            soname: "libart.so",
            base: layout::LIBART_BASE,
            functions: LIBART_FUNCTIONS.iter().map(|n| (*n, Body::Slot(names[*n]))).collect(),
            objects: if oat_version.is_some() {
                vec![("_ZN3art9OatHeader11kOatVersionE", Object::Rodata(&version))]
            } else {
                Vec::new()
            },
            needed: &["libc++.so", "liblog.so", "libnativehelper.so", "libc.so", "libm.so", "libdl.so"],
            code: vec![
                (LIBART_JNI_FUNCTIONS, functions),
                (layout::LIBART_JNI_SLOTS, vec![RET; count as usize]),
                (return_at - 4, vec![BLR_X8, RET]),
            ],
            pointers: tables,
            data: PAGE_SIZE,
            ..ImageSpec::default()
        })))
    })
}

const LIBART_JNI_FUNCTIONS: u64 = 0x8000;

/// A file of the system partitions the process has mapped, or a link to one.
#[derive(Debug, Clone)]
pub struct SystemFile {
    pub path: String,
    /// Target, for a symbolic link.
    pub link: Option<String>,
    pub size: u64,
    /// The bytes; `None` for a link and for a file whose content is not modelled.
    pub content: Option<&'static [u8]>,
}

/// The system files the process has mapped and the links that lead to them.
pub fn system_files(oat_version: Option<[u8; 4]>) -> &'static [SystemFile] {
    static LISTS: Mutex<BTreeMap<Option<[u8; 4]>, &'static [SystemFile]>> =
        Mutex::new(BTreeMap::new());
    let mut lists = LISTS.lock().unwrap_or_else(|e| e.into_inner());
    lists.entry(oat_version).or_insert_with(|| {
        let link = |path: &str, target: &str| SystemFile {
            path: path.to_string(),
            link: Some(target.to_string()),
            size: target.len() as u64,
            content: None,
        };
        let mut files = Vec::new();
        for image in images(oat_version).filter(|i| i.path.starts_with('/')) {
            files.push(SystemFile {
                path: image.path.clone(),
                link: None,
                size: image.file.len() as u64,
                content: Some(&image.file),
            });
        }
        files.push(link(LINKER_LINK, LINKER));
        for lib in ["libc.so", "libdl.so", "libm.so"] {
            files.push(link(&format!("/system/lib64/{lib}"), &format!("{}/{lib}", system_dir(lib))));
        }
        files.push(SystemFile {
            path: BOOT_OAT.to_string(),
            link: None,
            size: BOOT_OAT_SIZE,
            content: None,
        });
        Box::leak(files.into_boxed_slice())
    })
}

fn images(oat_version: Option<[u8; 4]>) -> impl Iterator<Item = &'static SystemImage> {
    catalogue().images.iter().chain([libart_image(oat_version)])
}

/// The slot of the emulated function that starts at `addr`: where hooks on the function belong, as
/// every call passes there and the bytes of the library stay as they are.
pub(crate) fn slot_of_function(addr: u64) -> Option<u64> {
    if !is_function_body(addr) {
        return None;
    }
    let cat = catalogue();
    if let Some((_, name)) = cat.by_address.get(&addr) {
        return cat.names.get(name).copied();
    }
    let local = addr.checked_sub(layout::LIBC_BASE + layout::LIBC_LOCAL_FUNCTIONS)?;
    (local % FUNCTION_STRIDE == 0 && local / FUNCTION_STRIDE < LOCAL_FUNCTIONS)
        .then(|| TRAMPOLINE_BASE + (cat.slots.len() as u64 + local / FUNCTION_STRIDE) * 4)
}

/// The system file behind `path`, links followed.
pub(crate) fn system_file(path: &str) -> Option<&'static SystemFile> {
    let find = |path: &str| system_files(None).iter().find(|f| f.path == path);
    let file = find(path)?;
    match &file.link {
        Some(target) => find(target),
        None => Some(file),
    }
}

/// The image at `base`.
pub(crate) fn image_at(base: u64) -> Option<&'static SystemImage> {
    images(None).find(|i| i.base == base)
}

/// Library, offset and nearest function of an address in a system image, for reports.
pub fn describe(addr: u64) -> Option<String> {
    if !is_sys_stub_addr(addr) {
        return None;
    }
    let cat = catalogue();
    if let Some(slot) = addr.checked_sub(TRAMPOLINE_BASE).filter(|o| *o < layout::LIBC_SLOTS_SIZE) {
        let name = cat.names.iter().find(|(_, &a)| a == addr & !3).map(|(n, _)| n.as_str());
        return Some(match name {
            Some(name) => format!("libc.so+0x{:x} ({name})", layout::LIBC_SLOTS + slot),
            None => format!("libc.so+0x{:x}", layout::LIBC_SLOTS + slot),
        });
    }
    let image = images(None).find(|i| (i.base..i.base + i.size).contains(&addr))?;
    let at = addr - image.base;
    let near = cat
        .by_address
        .range(..=addr)
        .next_back()
        .filter(|(&a, (i, _))| addr - a < FUNCTION_STRIDE && cat.images[*i].base == image.base);
    let lib = image.path.rsplit('/').next().unwrap_or(&image.path);
    Some(match near {
        Some((a, (_, name))) => format!("{lib}+0x{at:x} ({name}+0x{:x})", addr - a),
        None => format!("{lib}+0x{at:x}"),
    })
}

const BOOT_OAT: &str = "/system/framework/arm64/boot.oat";
const BOOT_OAT_SIZE: u64 = 0x00cc_a000;

/// What an app process has mapped besides its libraries, and nobody models the content of. Sizes
/// and order follow ART's maps on a Pixel 8.
fn unmodelled_regions() -> Vec<SparseRegion> {
    let rw = Prot::READ | Prot::WRITE;
    let anon = |start: u64, end: u64, perms: Prot, name: &str| {
        SparseRegion::unmodelled(start, end, perms, name, 0, false)
    };
    let file = |start: u64, end: u64, perms: Prot, name: &str, at: u64, shared: bool| {
        SparseRegion::unmodelled(start, end, perms, name, at, shared)
    };
    let jit = "/memfd:jit-cache (deleted)";
    let zygote_jit = "/memfd:jit-zygote-cache (deleted)";
    let non_moving = "[anon:dalvik-non moving space]";
    let r = Prot::READ;
    let rx = Prot::READ | Prot::EXEC;
    vec![
        anon(0x12c0_0000, 0x32c0_0000, rw, "[anon:dalvik-main space (region space)]"),
        anon(0x4200_0000, 0x4202_0000, rw, "[anon:dalvik-Pre-zygote-LinearAlloc]"),
        file(0x4202_0000, 0x4402_0000, r, zygote_jit, 0, true),
        file(0x4402_0000, 0x4602_0000, rx, zygote_jit, 0x0200_0000, true),
        anon(0x4602_0000, 0x4616_0000, rw, "[anon:dalvik-Pre-zygote-LinearAlloc]"),
        anon(0x4620_0000, 0x4820_0000, rw, "[anon:dalvik-LinearAlloc]"),
        file(0x4836_3000, 0x4a36_3000, r, jit, 0, true),
        file(0x4a36_3000, 0x4c36_3000, rx, jit, 0x0200_0000, true),
        anon(0x6ffe_8000, 0x714c_0000, rw, "[anon:dalvik-/system/framework/boot.art]"),
        file(0x714c_0000, 0x717c_0000, r, BOOT_OAT, 0, false),
        file(0x717c_0000, 0x7218_a000, rx, BOOT_OAT, 0x0030_0000, false),
        anon(0x7237_4000, 0x727e_2000, rw, "[anon:dalvik-zygote space]"),
        anon(0x727e_2000, 0x7281_8000, rw, non_moving),
        anon(0x7281_8000, 0x7537_5000, Prot::NONE, non_moving),
        anon(0x7537_5000, 0x7637_4000, rw, non_moving),
        anon(0xebad_6000, 0xebad_7000, Prot::NONE, "[anon:dalvik-Sentinel fault page]"),
        anon(layout::VVAR_BASE, layout::VDSO_BASE, r, "[vvar]"),
    ]
}

/// Maps the system files into the process, as the linker leaves them, and registers them with the
/// library functions. A library found in `sysroot_dirs` is left out: the real
/// one is loaded when needed. Without libc's image the slots keep an unnamed mapping of their own.
pub fn install_system_stub_elfs<B: CpuBackend + ?Sized>(
    uc: &mut B,
    mem: &mut MemoryManager,
    trampolines: &mut TrampolineTable,
    vfs: &VirtualFs,
    sysroot_dirs: &[PathBuf],
    oat_version: Option<[u8; 4]>,
) -> EmuResult<()> {
    debug_assert_eq!(r_debug_address(), layout::LINKER_BASE + LINKER_DATA);
    for image in images(oat_version) {
        if sysroot_dirs.iter().any(|dir| dir.join(&image.soname).is_file()) {
            continue;
        }
        install_image(uc, mem, trampolines, image)?;
    }
    for region in unmodelled_regions() {
        mem.add_sparse(region);
    }
    process_image::map_linker_memory(uc, mem)?;
    process_image::sync_link_map(uc, trampolines)?;
    trampolines.set_environment(uc, mem, vfs)?;
    process_image::write_initial_stack(uc, mem, vfs)
}

/// Maps one image, or maps it again after its content changed.
pub(crate) fn install_image<B: CpuBackend + ?Sized>(
    uc: &mut B,
    mem: &mut MemoryManager,
    trampolines: &mut TrampolineTable,
    image: &'static SystemImage,
) -> EmuResult<()> {
    for s in &image.segments {
        let (start, end) = (image.base + s.start, image.base + s.end);
        let bytes = &image.memory[s.start as usize..s.end as usize];
        // What the emulator itself works with has memory at once, the rest when it is touched.
        let writes = s.perms.0 & Prot::WRITE.0 != 0;
        if matches!(image.soname.as_str(), "libc.so" | "libart.so") || (writes && image.path == LINKER) {
            mem.map_over(uc, start, end, s.perms, &image.path, s.start)?;
            mem.write(uc, start, bytes)?;
        } else {
            mem.add_sparse(SparseRegion {
                start,
                end,
                perms: s.perms,
                label: image.path.clone(),
                file_offset: s.start,
                shared: false,
                unmodelled: false,
                content: Some(bytes),
            });
        }
    }
    if image.soname == "libc.so" {
        trampolines.enter_libc(uc, mem)?;
    } else if image.soname == "libart.so" {
        enter_libart(uc, mem, image)?;
    }
    for &(svc, slot) in &image.svc_slots {
        mem.record_stub_svc_slot(svc, slot);
    }
    trampolines.register_loaded_module(DlModuleEntry {
        name: image.link_name.clone(),
        base_addr: image.base,
        image_size: image.size,
        phdr_addr: image.phdr(),
        phnum: image.phnum,
        symbols: image.symbols.clone(),
    });
    trampolines.set_module_identity(
        image.base,
        ModuleIdentity {
            soname: Some(image.soname.clone()),
            guest_path: Some(image.link_name.clone()),
            shown_path: image.link_name.clone(),
            content: image.content,
        },
    );
    Ok(())
}

/// Lets the `JNIEnv` and `JavaVM` objects use the function tables in `libart.so`.
fn enter_libart<B: CpuBackend + ?Sized>(
    uc: &mut B,
    mem: &mut MemoryManager,
    image: &SystemImage,
) -> EmuResult<()> {
    let tables = image.base + image.pointers;
    for (object, table) in [
        (layout::JNI_VM_BASE, tables),
        (layout::JNI_ENV_BASE, tables + JNI_VM_FUNCTIONS * 8),
    ] {
        mem.write(uc, object, &[0; PAGE])?;
        mem.write_u64(uc, object, table)?;
    }
    crate::jni::env::write_slots(uc, mem)?;
    crate::cpu::CpuContext::rewrite_ret_magic(uc, mem)
}
