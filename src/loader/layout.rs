//! Address map of the emulated process: one fixed, 39-bit layout as the kernel, Zygote and bionic's
//! linker leave it on a 64-bit Android 14 phone. Everything the emulator needs in guest memory lies
//! inside a mapping such a process has.
//!
//! ```text
//! 0000_12c0_0000  ART heaps, boot image, JIT cache (below 4 GB, like ART's 32-bit references)
//! 005c_a3e1_0000  app_process64
//! 0071_8001_0000  scudo heap            0072_e000_0000  buffers of host scripts
//! 0072_f000_0000  thread stacks         0073_0000_0000  mmap()
//! 0073_9640_0000  libraries of the app  0075_0000_0000  libraries of a real sysroot
//! 0076_0000_0000  system libraries      0077_0a00_0000  linker64, [vvar], [vdso]
//! 007f_e4d5_a000  [stack]
//! ```

/// Base of `/system/bin/app_process64`.
pub const APP_PROCESS_BASE: u64 = 0x005c_a3e1_0000;

/// Where `brk` starts: behind the executable.
pub const BRK_BASE: u64 = 0x005c_a5f3_8000;
pub const BRK_LIMIT: u64 = BRK_BASE + 0x0200_0000;

/// Default base of the `malloc` heap; the `JNIEnv` and `JavaVM` objects lie right below it.
pub const HEAP_BASE: u64 = 0x0071_8001_0000;
/// How far the heap may grow.
pub const HEAP_LIMIT: u64 = HEAP_BASE + 0x1_0000_0000;
/// The `JavaVMExt` object.
pub const JNI_VM_BASE: u64 = HEAP_BASE - 0x2000;
/// The `JNIEnvExt` object of the main thread.
pub const JNI_ENV_BASE: u64 = HEAP_BASE - 0x1000;

/// Buffers allocated by host scripts while the layout is frozen.
pub const HOST_SCRATCH_BASE: u64 = 0x0072_e000_0000;
/// Preferred place of the stack and TLS of a guest thread.
pub const THREAD_BASE: u64 = 0x0072_f000_0000;
/// Range `mmap` without a hint allocates from.
pub const MMAP_BASE: u64 = 0x0073_0000_0000;
pub const MMAP_LIMIT: u64 = 0x0073_4000_0000;
/// First library of the app.
pub const APP_MODULE_BASE: u64 = 0x0073_9640_0000;
/// First library loaded from a sysroot directory of the host.
pub const SYS_MODULE_BASE: u64 = 0x0075_0000_0000;

/// Range of the synthetic system libraries, the linker, `[vvar]` and `[vdso]`.
pub const SYSTEM_IMAGE_BASE: u64 = 0x0076_0000_0000;
pub const SYSTEM_IMAGE_LIMIT: u64 = 0x0077_1000_0000;

pub const LIBART_BASE: u64 = 0x0076_0a40_0000;
/// Offset of the page with the slots the `JNIEnv`/`JavaVM` functions end in.
pub const LIBART_JNI_SLOTS: u64 = 0x1_0000;
/// Offset of the page with the return address of calls made by the host.
pub const LIBART_RETURN_PAGE: u64 = 0x1_1000;
/// Return address of calls made by the host: the instruction after a `blr` in libart.
pub const RET_MAGIC_ADDR: u64 = LIBART_BASE + LIBART_RETURN_PAGE + 0x6a4;

pub const LIBC_BASE: u64 = 0x0076_e6c9_1000;
/// Offset of libc's executable segment.
pub const LIBC_TEXT: u64 = 0x2_0000;
/// Offset of the bodies of functions no system library exports (32 bytes each).
pub const LIBC_LOCAL_FUNCTIONS: u64 = 0x3_0000;
/// Offset of the slots every emulated function ends in (4 bytes each).
pub const LIBC_SLOTS: u64 = 0x4_0000;
pub const LIBC_SLOTS_SIZE: u64 = 0x1_0000;
/// Offset and size of libc's `.bss`.
pub const LIBC_BSS: u64 = 0x5_2000;
pub const LIBC_BSS_SIZE: u64 = 0x10_0000;

pub const LINKER_BASE: u64 = 0x0077_0a00_0000;
/// Memory of the linker's own allocator: the `link_map` list and its strings.
pub const LINKER_ALLOC_BASE: u64 = 0x0077_09e0_0000;
pub const LINKER_ALLOC_SIZE: u64 = 0x4_0000;
pub const VVAR_BASE: u64 = 0x0077_0a3c_d000;
pub const VDSO_BASE: u64 = VVAR_BASE + 0x2000;

/// TLS block of the main thread, `[anon:stack_and_tls:main]`.
pub const MAIN_TLS_BASE: u64 = 0x0077_09f4_0000;

/// The main thread's stack.
pub const STACK_BASE: u64 = 0x007f_e4d5_a000;
pub const STACK_SIZE: u64 = 0x0080_0000;

/// Guest virtual address pool for host-owned direct buffers (non-`MAP_SHARED`, outside `[heap]`
/// and `[host-scratch]`).
pub const BRIDGE_REGION_BASE: u64 = 0x0072_c000_0000;
pub const BRIDGE_REGION_SIZE: u64 = 0x0800_0000;

/// Where the central directory of the app's `base.apk` is mapped, as `libandroidfw` does.
pub const APK_BASE: u64 = 0x0072_d100_0000;
pub const APK_LIMIT: u64 = 0x0072_e000_0000;

/// Coarse, cheap test for addresses that can lie in a region without backing memory.
#[inline]
pub const fn may_be_sparse(addr: u64) -> bool {
    (addr >= 0x12c0_0000 && addr < 0x1_0000_0000)
        || is_system_image_addr(addr)
        || (addr >= APK_BASE && addr < APK_LIMIT)
        || (addr >= BRK_BASE && addr < BRK_LIMIT)
}

/// Whether `addr` lies in the synthetic system libraries, the linker or the vDSO.
#[inline]
pub const fn is_system_image_addr(addr: u64) -> bool {
    (addr >= SYSTEM_IMAGE_BASE && addr < SYSTEM_IMAGE_LIMIT)
        || (addr >= APP_PROCESS_BASE && addr < APP_PROCESS_BASE + 0x1_0000)
}
