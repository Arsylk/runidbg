//! `sysconf` of bionic (libc/bionic/sysconf.cpp, android14-release).

use super::process::{RLIMIT_NOFILE, RLIMIT_NPROC, RLIMIT_STACK, RLIM_INFINITY};
use super::vfs::VirtualFs;
use crate::memory::PAGE_SIZE;

/// The value of `_SC_*` constant `name`; `None` is `EINVAL`.
pub fn sysconf(vfs: &VirtualFs, name: i32) -> Option<i64> {
    let limit = |res| match vfs.rlimit(res).map_or(RLIM_INFINITY, |l| l.0) {
        RLIM_INFINITY => -1,
        v => v as i64,
    };
    let profile = vfs.device_profile();
    Some(match name {
        // Those that depend on the device and the process.
        0x00 => (limit(RLIMIT_STACK) / 4).clamp(131_072, 6 << 20), // _SC_ARG_MAX
        0x05 => limit(RLIMIT_NPROC),                               // _SC_CHILD_MAX
        0x06 => vfs.auxv().iter().find(|(k, _)| *k == 17).map_or(100, |(_, v)| *v as i64), // _SC_CLK_TCK
        0x0b => limit(RLIMIT_NOFILE),                              // _SC_OPEN_MAX
        0x27 | 0x28 => PAGE_SIZE as i64,                           // _SC_PAGESIZE, _SC_PAGE_SIZE
        0x60 | 0x61 => profile.cpu_cores.max(1).into(),            // _SC_NPROCESSORS_{CONF,ONLN}
        0x62 => (profile.mem_info().total * 1024 / PAGE_SIZE) as i64, // _SC_PHYS_PAGES
        0x63 => (profile.mem_info().free * 1024 / PAGE_SIZE) as i64, // _SC_AVPHYS_PAGES

        // Fixed ones, from bionic's headers.
        0x0e | 0x11..=0x15 | 0x1d | 0x24 | 0x39 | 0x3f | 0x40 | 0x44 | 0x4d | 0x53 | 0x54
        | 0x65..=0x6a | 0x77 | 0x78 | 0x7c..=0x7e | 0x80..=0x8a | 0x8d | 0x8e => -1,
        0x30 | 0x8f..=0x9d => 0,
        0x18 | 0x1e | 0x1f | 0x22 | 0x23 | 0x29 | 0x2f | 0x73 | 0x74 | 0x8b | 0x8c => 1,
        0x07 | 0x2e => 2,
        0x4a => 4,
        0x1c => 6,
        0x32 | 0x79 => 8,
        0x1b => 20,
        0x08 | 0x33 | 0x34 | 0x37 | 0x38 | 0x4e => 32,
        0x01 | 0x03 => 99,
        0x0c | 0x4b => 128,
        0x1a | 0x6f => 255,
        0x35 | 0x49 => 256,
        0x20 => 700,
        0x04 => 1000,
        0x26 | 0x47 | 0x48 => 1024,
        0x02 | 0x09 => 2048,
        0x4c => 16384,
        0x0a => 65536,
        0x0d | 0x10 | 0x16 | 0x17 | 0x19 | 0x3a..=0x3e | 0x41..=0x43 | 0x45 | 0x46 | 0x4f..=0x52
        | 0x55 | 0x64 | 0x6b..=0x6e | 0x70..=0x72 | 0x75 | 0x76 | 0x7a | 0x7b | 0x7f => 200_809,
        0x36 => 0x3fff_ffff,
        0x31 => i32::MAX.into(),
        0x25 => i64::MAX,
        _ => return None,
    })
}
