//! The files of the system, as an app of an Android 14 phone finds them.
//!
//! [`rows`] is one table: path, kind, mode, owner and what SELinux lets an app do with it. `open`,
//! `stat`, `access`, `readlink`, `opendir` and the script API all look here, so that they agree.
//! [`MOUNTS`] is the second table: device numbers, `statfs`, read-only file systems and
//! `/proc/self/mounts` come from it.
//!
//! Sources: AOSP android-14.0.0_r55 (`system/sepolicy` rules of `untrusted_app`, `fs_config.cpp`,
//! `init.rc`, `ueventd.rc`), Linux 6.1 `fs/proc/{base,array,task_mmu}.c`, and a Pixel 8.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::OnceLock;

use crate::backend::CpuBackend;
use crate::loader::sys_stubs::system_files;
use crate::memory::{MemoryManager, PAGE_SIZE};
use crate::os::vfs::VirtualFs;

pub const EIO: i64 = -5;
pub const EACCES: i64 = -13;
pub const EROFS: i64 = -30;

// What SELinux allows an app: `label` of a row. Where the policy allows nothing, `stat` fails too,
// but `access(F_OK)` works: it only walks the directories.
pub const GETATTR: u8 = 1;
pub const READ: u8 = 2;
pub const SEARCH: u8 = 4;
pub const WRITE: u8 = 8;
/// Without it a file can be used by whoever gets a descriptor, but not opened.
pub const OPEN: u8 = 32;
pub const ALL: u8 = GETATTR | READ | SEARCH | WRITE | OPEN;
/// A directory whose entries can be reached by name but not listed.
const NO_LIST: u8 = GETATTR | SEARCH;
const NONE: u8 = 0;
/// The kernel lets the process itself in, whatever the mode says (`proc_fd_permission`,
/// `proc_tid_comm_permission`).
pub const OWN: u8 = 16;

const ROOT: u32 = 0;
const SYSTEM: u32 = 1000;
const MEDIA_RW: u32 = 1023;
const SHELL: u32 = 2000;
/// Owner of the files of `/proc/<pid>`: the app, or root while the process is not dumpable
/// (`task_dump_owner`).
const TASK: u32 = u32::MAX;

/// What a generator can look at.
pub struct View<'a> {
    pub fs: &'a VirtualFs,
    pub mem: &'a MemoryManager,
}

type Gen = fn(&View<'_>, u32) -> Vec<u8>;

#[derive(Clone, Copy)]
pub enum Kind {
    Dir,
    /// A file whose content is made when it is opened. The number is the one in its path: a thread
    /// id, a CPU or a frequency policy.
    File(Gen),
    /// A regular file whose content is not modelled: its size, and an error when it is read.
    Opaque(u64),
    /// A regular file with known content.
    Bytes(&'static [u8]),
    Link(&'static str),
    LinkTo(fn(&VirtualFs, u32) -> String),
    Char(u32, u32),
    Socket,
    /// `/proc/<pid>/mem`.
    Mem,
}

#[derive(Clone, Copy)]
pub struct Row {
    pub kind: Kind,
    /// Permission bits.
    pub mode: u32,
    pub uid: u32,
    pub gid: u32,
    pub label: u8,
}

/// Mode, owner and label of one path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Attr {
    pub mode: u32,
    pub uid: u32,
    pub gid: u32,
    pub label: u8,
}

// ---------------------------------------------------------------------------------------------
// Mounts
// ---------------------------------------------------------------------------------------------

/// One mounted file system.
pub struct Mount {
    pub point: &'static str,
    source: &'static str,
    fstype: &'static str,
    pub read_only: bool,
    /// Options of the superblock that precede `seclabel`.
    sb: &'static str,
    seclabel: bool,
    /// Options of the mount itself.
    flags: &'static str,
    /// Options of the file system; `%s` and `%i` are the size and inode limits of a tmpfs,
    /// `%h` the way the kernel spells `hidepid=2`.
    extra: &'static str,
    /// Which directory of the file system is mounted.
    root: &'static str,
    major: u32,
    minor: u32,
}

const fn mount(
    point: &'static str,
    source: &'static str,
    fstype: &'static str,
    flags: &'static str,
    extra: &'static str,
    (major, minor): (u32, u32),
) -> Mount {
    Mount {
        point,
        source,
        fstype,
        read_only: false,
        sb: "",
        seclabel: true,
        flags,
        extra,
        root: "/",
        major,
        minor,
    }
}

/// A read-only ext4 image on a device-mapper device.
const fn image(point: &'static str, source: &'static str, dev: (u32, u32)) -> Mount {
    let mut m = mount(point, source, "ext4", "noatime", "", dev);
    m.read_only = true;
    m
}

const fn apex(point: &'static str, source: &'static str, dev: (u32, u32)) -> Mount {
    let mut m = mount(point, source, "ext4", "nodev,noatime", "", dev);
    m.read_only = true;
    m.sb = "dirsync";
    m
}

const fn plain(mut m: Mount) -> Mount {
    m.seclabel = false;
    m
}

const fn bind(mut m: Mount, root: &'static str) -> Mount {
    m.root = root;
    m
}

const NSDEV: &str = "nosuid,nodev,noexec,relatime";
const TMPFS_MNT: &str = "size=%sk,nr_inodes=%i,mode=755,gid=1000";
const F2FS: &str = "background_gc=on,nogc_merge,discard,discard_unit=block,user_xattr,inline_xattr,\
                    acl,inline_data,inline_dentry,flush_merge,barrier,extent_cache,mode=adaptive,\
                    active_logs=6,reserve_root=32768,resuid=0,resgid=1065,inlinecrypt,\
                    alloc_mode=default,checkpoint_merge,fsync_mode=nobarrier";

const fn data(point: &'static str, root: &'static str) -> Mount {
    let mut m = mount(point, "/dev/block/dm-61", "f2fs", "nosuid,nodev,noatime", F2FS, (254, 61));
    m.sb = "lazytime";
    m.root = root;
    m
}

pub const MOUNTS: &[Mount] = &[
    image("/", "/dev/block/dm-7", (254, 7)),
    mount("/dev", "tmpfs", "tmpfs", "nosuid,relatime", "size=%sk,nr_inodes=%i,mode=755", (0, 19)),
    mount("/dev/pts", "devpts", "devpts", "relatime", "mode=600,ptmxmode=000", (0, 20)),
    plain(mount("/dev/blkio", "none", "cgroup", NSDEV, "blkio", (0, 28))),
    plain(mount("/dev/cpuctl", "none", "cgroup", NSDEV, "cpu", (0, 30))),
    plain(mount("/dev/cpuset", "none", "cgroup", NSDEV, "cpuset,noprefix,cpuset_v2_mode", (0, 31))),
    plain(mount("/dev/binderfs", "binder", "binder", "relatime", "max=1048576,stats=global", (0, 33))),
    plain(mount("/proc", "proc", "proc", "relatime", "gid=3009,hidepid=%h", (0, 21))),
    mount("/sys", "sysfs", "sysfs", "relatime", "", (0, 22)),
    plain(mount("/sys/fs/selinux", "selinuxfs", "selinuxfs", "relatime", "", (0, 16))),
    plain(mount("/sys/fs/cgroup", "none", "cgroup2", NSDEV, "memory_recursiveprot", (0, 29))),
    mount("/sys/kernel/tracing", "tracefs", "tracefs", "relatime", "gid=3012", (0, 11)),
    plain(mount("/sys/fs/fuse/connections", "none", "fusectl", "relatime", "", (0, 34))),
    plain(mount("/sys/fs/bpf", "bpf", "bpf", NSDEV, "", (0, 35))),
    mount("/sys/fs/pstore", "pstore", "pstore", NSDEV, "", (0, 36)),
    mount("/mnt", "tmpfs", "tmpfs", NSDEV, TMPFS_MNT, (0, 23)),
    image("/system_dlkm", "/dev/block/dm-8", (254, 8)),
    image("/system_ext", "/dev/block/dm-9", (254, 9)),
    image("/product", "/dev/block/dm-10", (254, 10)),
    image("/vendor", "/dev/block/dm-11", (254, 11)),
    image("/vendor_dlkm", "/dev/block/dm-12", (254, 12)),
    mount("/apex", "tmpfs", "tmpfs", NSDEV, "mode=755", (0, 24)),
    apex("/apex/com.android.conscrypt", "/dev/block/dm-33", (254, 33)),
    apex("/apex/com.android.art", "/dev/block/dm-36", (254, 36)),
    apex("/apex/com.android.tzdata", "/dev/block/dm-18", (254, 18)),
    apex("/apex/com.android.i18n", "/dev/block/loop9", (7, 72)),
    apex("/apex/com.android.runtime", "/dev/block/loop10", (7, 80)),
    mount("/linkerconfig", "tmpfs", "tmpfs", NSDEV, "mode=755", (0, 26)),
    data("/data", "/"),
    data("/data/user/0", "/data"),
    mount("/tmp", "tmpfs", "tmpfs", "relatime", "", (0, 38)),
    bind(mount("/storage", "tmpfs", "tmpfs", NSDEV, TMPFS_MNT, (0, 23)), "/user/0"),
    plain(mount(
        "/storage/emulated",
        "/dev/fuse",
        "fuse",
        "nosuid,nodev,noexec,noatime",
        "user_id=0,group_id=0,allow_other",
        (0, 121),
    )),
];

/// Whether `path` is `base` or lies below it.
pub fn is_below(path: &str, base: &str) -> bool {
    base == "/"
        || path
            .strip_prefix(base)
            .is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
}

/// The mount a path without symbolic links lies on.
pub fn mount_of(path: &str) -> &'static Mount {
    let path = if is_below(path, "/sdcard") { "/storage/emulated/0" } else { path };
    MOUNTS
        .iter()
        .filter(|m| is_below(path, m.point))
        .max_by_key(|m| m.point.len())
        .unwrap_or(&MOUNTS[0])
}

/// `(major, minor)` of the device a path without symbolic links lies on.
pub fn device_of(path: &str) -> (u32, u32) {
    if path.starts_with("/memfd:") {
        return (0, 1); // the kernel's own tmpfs
    }
    let m = mount_of(path);
    (m.major, m.minor)
}

impl Mount {
    /// Whether the files of this mount come and go with the kernel and have no size.
    pub fn is_virtual(&self) -> bool {
        matches!(self.fstype, "proc" | "sysfs" | "selinuxfs" | "tracefs" | "cgroup" | "cgroup2")
    }

    /// FUSE leaves the permission check to its server, which shows an app its own view.
    pub fn is_fuse(&self) -> bool {
        self.fstype == "fuse"
    }

    fn fs_options(&self, fs: &VirtualFs) -> String {
        // Half of the memory init saw, which is a little less than MemTotal.
        let kb = fs.device_profile().mem_info().total * 47 / 100;
        let hidepid = if fs.device_profile().kernel() >= (5, 8) { "invisible" } else { "2" };
        self.extra
            .replace("%h", hidepid)
            .replace("%s", &kb.to_string())
            .replace("%i", &(kb / 4).to_string())
    }

    fn options(&self, fs: &VirtualFs, of_mount: bool, of_super: bool) -> String {
        let extra = self.fs_options(fs);
        let mut out = String::from(if self.read_only { "ro" } else { "rw" });
        for (wanted, part) in [
            (of_super, self.sb),
            (of_super && self.seclabel, "seclabel"),
            (of_mount, self.flags),
            (of_super, extra.as_str()),
        ] {
            if wanted && !part.is_empty() {
                out.push(',');
                out.push_str(part);
            }
        }
        out
    }

    /// `f_type`, `f_blocks`, `f_bfree`, `f_bavail`, `f_files`, `f_ffree` and `f_flags` of
    /// `struct statfs`; the block size is 4096.
    pub fn statfs(&self, fs: &VirtualFs) -> [u64; 7] {
        let ram = fs.device_profile().mem_info().total / 4;
        let (magic, blocks, free, avail, files, files_free) = match self.fstype {
            "ext4" => (0xef53, 229_376, 0, 0, 5_400, 0),
            "f2fs" => (0xf2f5_2010, 28_835_840, 17_301_504, 17_268_736, 10_158_080, 9_830_400),
            "tmpfs" => (0x0102_1994, ram * 47 / 100, ram * 47 / 100 - 8, ram * 47 / 100 - 8, ram * 47 / 100, ram * 47 / 100 - 64),
            "proc" => (0x9fa0, 0, 0, 0, 0, 0),
            "sysfs" => (0x6265_6572, 0, 0, 0, 0, 0),
            "devpts" => (0x1cd1, 0, 0, 0, 0, 0),
            "selinuxfs" => (0xf97c_ff8c, 0, 0, 0, 0, 0),
            "cgroup" => (0x0027_e0eb, 0, 0, 0, 0, 0),
            "cgroup2" => (0x6367_7270, 0, 0, 0, 0, 0),
            "tracefs" => (0x7472_6163, 0, 0, 0, 0, 0),
            "bpf" => (0xcafe_4a11, 0, 0, 0, 0, 0),
            "binder" => (0x6c6f_6f70, 0, 0, 0, 0, 0),
            "pstore" => (0x6165_676c, 0, 0, 0, 0, 0),
            "fusectl" => (0x6573_5543, 0, 0, 0, 0, 0),
            // The FUSE server answers with the numbers of /data.
            _ => (0x6573_5546, 28_835_840, 17_301_504, 17_268_736, 10_158_080, 9_830_400),
        };
        let mut flags = 0x20; // ST_VALID
        for (bit, name) in [(2, "nosuid"), (4, "nodev"), (8, "noexec"), (0x400, "noatime"), (0x1000, "relatime")] {
            if self.flags.split(',').any(|f| f == name) {
                flags |= bit;
            }
        }
        if self.read_only {
            flags |= 1;
        }
        [magic, blocks, free, avail, files, files_free, flags]
    }
}

fn mounts(v: &View<'_>, _: u32) -> Vec<u8> {
    let mut out = String::new();
    for m in MOUNTS {
        let opts = m.options(v.fs, true, true);
        let _ = writeln!(out, "{} {} {} {opts} 0 0", m.source, m.point, m.fstype);
    }
    out.into_bytes()
}

fn mountinfo(v: &View<'_>, _: u32) -> Vec<u8> {
    const FIRST: usize = 834;
    let mut out = String::new();
    for (i, m) in MOUNTS.iter().enumerate() {
        let parent = MOUNTS
            .iter()
            .enumerate()
            .filter(|(j, p)| *j != i && is_below(m.point, p.point))
            .max_by_key(|(_, p)| p.point.len())
            .map_or(FIRST - 1, |(j, _)| FIRST + j);
        let _ = writeln!(
            out,
            "{} {parent} {}:{} {} {} {} master:{} - {} {} {}",
            FIRST + i,
            m.major,
            m.minor,
            m.root,
            m.point,
            m.options(v.fs, true, false),
            i + 1,
            m.fstype,
            m.source,
            m.options(v.fs, false, true),
        );
    }
    out.into_bytes()
}

fn mountstats(_: &View<'_>, _: u32) -> Vec<u8> {
    let mut out = String::new();
    for m in MOUNTS {
        let _ = writeln!(out, "device {} mounted on {} with fstype {}", m.source, m.point, m.fstype);
    }
    out.into_bytes()
}

// ---------------------------------------------------------------------------------------------
// Content of /proc/<pid>
// ---------------------------------------------------------------------------------------------

/// Sizes of the address space in bytes, by the rules of `fs/proc/task_mmu.c`.
#[derive(Default)]
pub struct VmStats {
    pub total: u64,
    pub rss_anon: u64,
    pub rss_file: u64,
    pub data: u64,
    pub stack: u64,
    pub exec: u64,
    /// Code of the main program.
    pub text: u64,
}

pub fn vm_stats(mem: &MemoryManager) -> VmStats {
    let mut s = VmStats::default();
    for r in mem.visible_regions() {
        let size = r.end - r.start;
        let write = r.perms.0 & unicorn_engine::unicorn_const::Prot::WRITE.0 != 0;
        let exec = r.perms.0 & unicorn_engine::unicorn_const::Prot::EXEC.0 != 0;
        s.total += size;
        if r.display_name().starts_with('/') {
            s.rss_file += r.resident;
        } else {
            s.rss_anon += r.resident;
        }
        if r.display_name() == "[stack]" {
            s.stack += size;
        } else if write && !r.shared {
            s.data += size;
        } else if exec {
            s.exec += size;
            if r.display_name().ends_with("/app_process64") {
                s.text += size;
            }
        }
    }
    s
}

fn stat(v: &View<'_>, tid: u32) -> Vec<u8> {
    task_stat(v, tid, true)
}

fn thread_stat(v: &View<'_>, tid: u32) -> Vec<u8> {
    task_stat(v, tid, false)
}

/// `do_task_stat` of `fs/proc/array.c`.
fn task_stat(v: &View<'_>, tid: u32, whole: bool) -> Vec<u8> {
    const TICK_NS: u64 = 10_000_000;
    let fs = v.fs;
    let vm = vm_stats(v.mem);
    let rss = (vm.rss_anon + vm.rss_file) / PAGE_SIZE;
    let (user, system) = fs.cpu_times_ns();
    let running = tid == fs.tid;
    let (blocked, ignored, caught) = fs.process.signal_masks();
    let nice = fs.nice(tid);
    let regions = v.mem.visible_regions();
    let find = |name: &str, exec: bool| {
        regions.iter().find(|r| {
            let x = r.perms.0 & unicorn_engine::unicorn_const::Prot::EXEC.0 != 0;
            r.display_name().ends_with(name) && x == exec
        })
    };
    let (code_start, code_end) = find("/app_process64", true).map_or((0, 0), |r| (r.start, r.end));
    let program = regions.iter().filter(|r| r.display_name().ends_with("/app_process64"));
    let (data_start, data_end) = program.last().map_or((0, 0), |r| (r.start, r.end));
    let heap = find("[heap]", false).map_or(data_end, |r| r.start);
    let stack = fs.initial_stack();
    let sig = |mask: u64| (mask & 0x7fff_ffff).to_string();
    // Fields 4 to 52 of proc(5).
    let fields = [
        fs.ppid.to_string(),
        fs.pgid().to_string(),
        fs.sid().to_string(),
        "0".into(),
        "-1".into(),
        // PF_RANDOMIZE | PF_FORKNOEXEC, as every child of the zygote has.
        "4194368".into(),
        rss.to_string(),
        "0 0 0".into(),
        (user / TICK_NS).to_string(),
        (system / TICK_NS).to_string(),
        "0 0".into(),
        (20 + nice).to_string(),
        nice.to_string(),
        fs.thread_ids().len().to_string(),
        "0".into(),
        (fs.process_start_uptime_nanos() / TICK_NS).to_string(),
        vm.total.to_string(),
        rss.to_string(),
        u64::MAX.to_string(),
        code_start.to_string(),
        code_end.to_string(),
        stack.sp.to_string(),
        "0 0 0".into(),
        sig(blocked),
        sig(ignored),
        sig(caught),
        // wchan, two unused fields
        format!("{} 0 0", u32::from(!running)),
        if whole || tid == fs.pid { "17" } else { "-1" }.into(),
        fs.current_cpu().to_string(),
        // Realtime priority, policy, block I/O and guest times, exit code.
        "0 0 0 0 0".into(),
        format!("{data_start} {data_end} {heap}"),
        format!("{} {}", stack.arguments.0, stack.arguments.1),
        format!("{} {}", stack.environment.0, stack.environment.1),
        "0".into(),
    ];
    let state = if running { 'R' } else { 'S' };
    format!("{tid} ({}) {state} {}\n", fs.thread_comm(tid), fields.join(" ")).into_bytes()
}

fn statm(v: &View<'_>, _: u32) -> Vec<u8> {
    let vm = vm_stats(v.mem);
    format!(
        "{} {} {} {} 0 {} 0\n",
        vm.total / PAGE_SIZE,
        (vm.rss_anon + vm.rss_file) / PAGE_SIZE,
        vm.rss_file / PAGE_SIZE,
        vm.text / PAGE_SIZE,
        (vm.data + vm.stack) / PAGE_SIZE
    )
    .into_bytes()
}

fn smap_block(out: &mut String, kernel: (u32, u32), size: Option<u64>, rss: u64, anon: bool, dirty: bool, rollup: bool) {
    let kb = |b: u64| b >> 10;
    if let Some(size) = size {
        let _ = write!(
            out,
            "Size:           {:>8} kB\nKernelPageSize: {:>8} kB\nMMUPageSize:    {:>8} kB\n",
            kb(size),
            4,
            4
        );
    }
    let (anon_kb, dirty_kb) = (if anon { kb(rss) } else { 0 }, if dirty { kb(rss) } else { 0 });
    let mut line = |name: &str, value: u64| {
        let _ = writeln!(out, "{:<16}{value:>8} kB", format!("{name}:"));
    };
    line("Rss", kb(rss));
    line("Pss", kb(rss));
    if kernel >= (6, 0) {
        line("Pss_Dirty", dirty_kb);
    }
    if rollup {
        line("Pss_Anon", anon_kb);
        line("Pss_File", kb(rss) - anon_kb);
        line("Pss_Shmem", 0);
    }
    line("Shared_Clean", 0);
    line("Shared_Dirty", 0);
    line("Private_Clean", kb(rss) - dirty_kb);
    line("Private_Dirty", dirty_kb);
    line("Referenced", kb(rss));
    line("Anonymous", anon_kb);
    for name in ["LazyFree", "AnonHugePages", "ShmemPmdMapped", "FilePmdMapped", "Shared_Hugetlb"] {
        if name != "FilePmdMapped" || kernel >= (5, 4) {
            line(name, 0);
        }
    }
    out.push_str("Private_Hugetlb:       0 kB\n");
    for name in ["Swap", "SwapPss", "Locked"] {
        let _ = writeln!(out, "{:<16}{:>8} kB", format!("{name}:"), 0);
    }
}

fn smaps(v: &View<'_>, _: u32) -> Vec<u8> {
    let maps = v.mem.format_proc_maps();
    let kernel = v.fs.device_profile().kernel();
    let mut out = String::new();
    for (r, header) in v.mem.visible_regions().iter().zip(maps.lines()) {
        out.push_str(header);
        out.push('\n');
        let bit = |p: unicorn_engine::unicorn_const::Prot| r.perms.0 & p.0 != 0;
        use unicorn_engine::unicorn_const::Prot;
        let anon = !r.display_name().starts_with('/');
        smap_block(&mut out, kernel, Some(r.end - r.start), r.resident, anon, anon && bit(Prot::WRITE), false);
        out.push_str(if kernel >= (5, 0) { "THPeligible:    0\nVmFlags: " } else { "VmFlags: " });
        for (on, flag) in [
            (bit(Prot::READ), "rd"),
            (bit(Prot::WRITE), "wr"),
            (bit(Prot::EXEC), "ex"),
            (r.shared, "sh"),
            (true, "mr"),
            (!r.shared || bit(Prot::WRITE), "mw"),
            (true, "me"),
            (r.shared && bit(Prot::WRITE), "ms"),
            (r.display_name() == "[stack]", "gd"),
            (bit(Prot::WRITE) && !r.shared, "ac"),
        ] {
            if on {
                out.push_str(flag);
                out.push(' ');
            }
        }
        out.push('\n');
    }
    out.into_bytes()
}

fn smaps_rollup(v: &View<'_>, _: u32) -> Vec<u8> {
    let regions = v.mem.visible_regions();
    let (Some(first), Some(last)) = (regions.first(), regions.last()) else {
        return Vec::new();
    };
    let vm = vm_stats(v.mem);
    let mut out = format!("{:08x}-{:08x} ---p 00000000 00:00 0 ", first.start, last.end);
    while out.len() < 73 {
        out.push(' ');
    }
    out.push_str("[rollup]\n");
    let mut block = String::new();
    smap_block(&mut block, v.fs.device_profile().kernel(), None, vm.rss_anon + vm.rss_file, false, false, true);
    let anon = vm.rss_anon >> 10;
    for line in block.lines() {
        let name = line.split(':').next().unwrap_or("");
        let value = match name {
            "Pss_Dirty" | "Pss_Anon" | "Private_Dirty" | "Anonymous" => anon,
            "Pss_File" | "Private_Clean" => vm.rss_file >> 10,
            _ => {
                let _ = writeln!(out, "{line}");
                continue;
            }
        };
        let _ = writeln!(out, "{:<16}{value:>8} kB", format!("{name}:"));
    }
    out.into_bytes()
}

fn maps(v: &View<'_>, _: u32) -> Vec<u8> {
    v.mem.format_proc_maps().into_bytes()
}

fn status(v: &View<'_>, tid: u32) -> Vec<u8> {
    v.fs.render_proc_status(v.mem, tid).into_bytes()
}

fn comm(v: &View<'_>, tid: u32) -> Vec<u8> {
    format!("{}\n", v.fs.thread_comm(tid)).into_bytes()
}

fn cmdline(v: &View<'_>, _: u32) -> Vec<u8> {
    format!("{}\0", v.fs.process_name()).into_bytes()
}

/// The strings on the initial stack.
fn environ(v: &View<'_>, _: u32) -> Vec<u8> {
    let mut out = Vec::new();
    for entry in v.fs.initial_environment() {
        out.extend_from_slice(entry.as_bytes());
        out.push(0);
    }
    out
}

fn auxv(v: &View<'_>, _: u32) -> Vec<u8> {
    let mut out = Vec::new();
    for (kind, value) in v.fs.auxv().into_iter().chain([(0, 0)]) {
        out.extend_from_slice(&kind.to_le_bytes());
        out.extend_from_slice(&value.to_le_bytes());
    }
    out
}

/// Android 14 keeps every app in its own group of the unified hierarchy.
fn cgroup(v: &View<'_>, _: u32) -> Vec<u8> {
    format!(
        "3:cpuset:/top-app\n2:cpu:/top-app\n1:blkio:/\n0::/uid_{}/pid_{}\n",
        v.fs.uid, v.fs.pid
    )
    .into_bytes()
}

fn cpuset(_: &View<'_>, _: u32) -> Vec<u8> {
    b"/top-app\n".to_vec()
}

/// The domain of an app that targets Android 14, with the categories of its uid and user
/// (`levelFrom=all`).
fn selinux_context(v: &View<'_>, _: u32) -> Vec<u8> {
    let app = v.fs.uid % 100_000 % 10_000;
    let user = v.fs.uid / 100_000;
    format!(
        "u:r:untrusted_app:s0:c{},c{},c{},c{}\0",
        app & 0xff,
        256 + (app >> 8),
        512 + (user & 0xff),
        768 + (user >> 8)
    )
    .into_bytes()
}

fn limits(v: &View<'_>, _: u32) -> Vec<u8> {
    const ROWS: [(&str, usize, &str); 16] = [
        ("Max cpu time", 0, "seconds"),
        ("Max file size", 1, "bytes"),
        ("Max data size", 2, "bytes"),
        ("Max stack size", 3, "bytes"),
        ("Max core file size", 4, "bytes"),
        ("Max resident set", 5, "bytes"),
        ("Max processes", 6, "processes"),
        ("Max open files", 7, "files"),
        ("Max locked memory", 8, "bytes"),
        ("Max address space", 9, "bytes"),
        ("Max file locks", 10, "locks"),
        ("Max pending signals", 11, "signals"),
        ("Max msgqueue size", 12, "bytes"),
        ("Max nice priority", 13, ""),
        ("Max realtime priority", 14, ""),
        ("Max realtime timeout", 15, "us"),
    ];
    let text = |n: u64| if n == u64::MAX { "unlimited".to_string() } else { n.to_string() };
    let mut out = format!("{:<25} {:<20} {:<20} {:<10}\n", "Limit", "Soft Limit", "Hard Limit", "Units");
    for (name, resource, unit) in ROWS {
        let (soft, hard) = v.fs.rlimit(resource).unwrap_or((u64::MAX, u64::MAX));
        let _ = write!(out, "{name:<25} {:<20} {:<20} ", text(soft), text(hard));
        if !unit.is_empty() {
            let _ = write!(out, "{unit:<10}");
        }
        out.push('\n');
    }
    out.into_bytes()
}

/// The reader is running, so nothing it waits for has a name.
fn wchan(v: &View<'_>, tid: u32) -> Vec<u8> {
    if tid == v.fs.tid { b"0".to_vec() } else { b"futex_wait_queue".to_vec() }
}

/// `proc_oom_score`: the share of memory in thousandths, shifted by 1000 and scaled by two thirds.
fn oom_score(v: &View<'_>, _: u32) -> Vec<u8> {
    let vm = vm_stats(v.mem);
    let m = v.fs.device_profile().mem_info();
    let points = (vm.rss_anon + vm.rss_file) / 1024;
    format!("{}\n", (1000 + points * 1000 / (m.total + m.swap_total)) * 2 / 3).into_bytes()
}

fn io(v: &View<'_>, _: u32) -> Vec<u8> {
    let c = v.fs.io_counters();
    format!(
        "rchar: {}\nwchar: {}\nsyscr: {}\nsyscw: {}\nread_bytes: 0\nwrite_bytes: {}\n\
         cancelled_write_bytes: 0\n",
        c[0],
        c[1],
        c[2],
        c[3],
        c[1].next_multiple_of(PAGE_SIZE)
    )
    .into_bytes()
}

fn schedstat(v: &View<'_>, _: u32) -> Vec<u8> {
    let ran = v.fs.process_cpu_nanos();
    format!("{ran} {} {}\n", ran / 200, 1 + ran / 4_000_000).into_bytes()
}

fn zero_line(_: &View<'_>, _: u32) -> Vec<u8> {
    b"0\n".to_vec()
}

fn coredump_filter(_: &View<'_>, _: u32) -> Vec<u8> {
    b"00000033\n".to_vec()
}

fn no_session(_: &View<'_>, _: u32) -> Vec<u8> {
    u32::MAX.to_string().into_bytes()
}

fn timerslack(v: &View<'_>, _: u32) -> Vec<u8> {
    format!("{}\n", v.fs.process.timer_slack_ns).into_bytes()
}

fn personality(v: &View<'_>, _: u32) -> Vec<u8> {
    format!("{:08x}\n", v.fs.process.personality).into_bytes()
}

fn timens_offsets(_: &View<'_>, _: u32) -> Vec<u8> {
    b"monotonic           0         0\nboottime            0         0\n".to_vec()
}

fn empty(_: &View<'_>, _: u32) -> Vec<u8> {
    Vec::new()
}

/// Entries of `/proc/<pid>` of a GKI 6.1 kernel; `true` for those every thread has as well.
#[rustfmt::skip]
const PID_FILES: &[(&str, u32, Kind, bool)] = &[
    ("attr/current", 0o666, Kind::File(selinux_context), true),
    ("attr/exec", 0o666, Kind::File(empty), true),
    ("attr/fscreate", 0o666, Kind::File(empty), true),
    ("attr/keycreate", 0o666, Kind::File(empty), true),
    ("attr/prev", 0o444, Kind::File(selinux_context), true),
    ("attr/sockcreate", 0o666, Kind::File(empty), true),
    ("auxv", 0o400, Kind::File(auxv), true),
    ("cgroup", 0o444, Kind::File(cgroup), true),
    ("clear_refs", 0o200, Kind::File(empty), true),
    ("cmdline", 0o444, Kind::File(cmdline), true),
    ("coredump_filter", 0o644, Kind::File(coredump_filter), false),
    ("cpuset", 0o444, Kind::File(cpuset), true),
    ("environ", 0o400, Kind::File(environ), true),
    ("io", 0o400, Kind::File(io), true),
    ("limits", 0o444, Kind::File(limits), true),
    ("loginuid", 0o644, Kind::File(no_session), true),
    ("maps", 0o444, Kind::File(maps), true),
    ("mem", 0o600, Kind::Mem, true),
    ("mountinfo", 0o444, Kind::File(mountinfo), true),
    ("mounts", 0o444, Kind::File(mounts), true),
    ("mountstats", 0o400, Kind::File(mountstats), false),
    ("oom_adj", 0o644, Kind::File(zero_line), true),
    ("oom_score", 0o444, Kind::File(oom_score), true),
    ("oom_score_adj", 0o644, Kind::File(zero_line), true),
    ("pagemap", 0o400, Kind::Opaque(0), true),
    ("personality", 0o400, Kind::File(personality), true),
    ("sched", 0o644, Kind::Opaque(0), true),
    ("schedstat", 0o444, Kind::File(schedstat), true),
    ("sessionid", 0o444, Kind::File(no_session), true),
    ("smaps", 0o444, Kind::File(smaps), true),
    ("smaps_rollup", 0o444, Kind::File(smaps_rollup), true),
    ("stack", 0o400, Kind::File(empty), true),
    ("statm", 0o444, Kind::File(statm), true),
    ("status", 0o444, Kind::File(status), true),
    ("syscall", 0o400, Kind::Opaque(0), true),
    ("timens_offsets", 0o644, Kind::File(timens_offsets), false),
    ("timerslack_ns", 0o666, Kind::File(timerslack), false),
    ("wchan", 0o444, Kind::File(wchan), true),
];

/// `/proc/net`: an app may look files up there but neither list the directory nor read them.
const NET_FILES: &[&str] = &[
    "anycast6", "arp", "dev", "dev_mcast", "dev_snmp6", "fib_trie", "fib_triestat", "icmp", "icmp6",
    "if_inet6", "igmp", "igmp6", "ip6_flowlabel", "ipv6_route", "mcfilter", "netlink", "netstat",
    "packet", "protocols", "psched", "ptype", "raw", "raw6", "route", "rt6_stats", "rt_cache",
    "snmp", "snmp6", "sockstat", "sockstat6", "softnet_stat", "tcp", "tcp6", "udp", "udp6",
    "udplite", "udplite6", "unix", "wireless", "xfrm_stat",
];

// ---------------------------------------------------------------------------------------------
// Content of the rest of /proc and of /sys/devices/system/cpu
// ---------------------------------------------------------------------------------------------

fn cpuinfo(v: &View<'_>, _: u32) -> Vec<u8> {
    crate::os::device::render_cpuinfo(&v.fs.cpu_spec()).into_bytes()
}

fn meminfo(v: &View<'_>, _: u32) -> Vec<u8> {
    v.fs.device_profile().render_proc_meminfo().into_bytes()
}

fn boot_id(v: &View<'_>, _: u32) -> Vec<u8> {
    format!("{}\n", v.fs.device_profile().boot_id).into_bytes()
}

/// A new version 4 UUID each time the file is opened.
fn random_uuid(v: &View<'_>, _: u32) -> Vec<u8> {
    let mut b = v.fs.peek_random();
    b[6] = b[6] & 0x0f | 0x40;
    b[8] = b[8] & 0x3f | 0x80;
    let hex: String = b.iter().map(|x| format!("{x:02x}")).collect();
    format!("{}-{}-{}-{}-{}\n", &hex[..8], &hex[8..12], &hex[12..16], &hex[16..20], &hex[20..]).into_bytes()
}

fn cpu_count(fs: &VirtualFs) -> u32 {
    fs.cpu_spec().cores.len() as u32
}

/// `%*pbl` of the CPUs `from..to`.
fn cpu_list(from: u32, to: u32) -> String {
    if from + 1 == to { from.to_string() } else { format!("{from}-{}", to - 1) }
}

fn cpus_online(v: &View<'_>, _: u32) -> Vec<u8> {
    format!("{}\n", cpu_list(0, cpu_count(v.fs))).into_bytes()
}

fn cpus_offline(v: &View<'_>, _: u32) -> Vec<u8> {
    format!("{}-31\n", cpu_count(v.fs)).into_bytes()
}

fn cpu_kernel_max(_: &View<'_>, _: u32) -> Vec<u8> {
    b"31\n".to_vec()
}

fn newline(_: &View<'_>, _: u32) -> Vec<u8> {
    b"\n".to_vec()
}

fn cpu_is_online(_: &View<'_>, _: u32) -> Vec<u8> {
    b"1\n".to_vec()
}

fn cpu_midr(v: &View<'_>, cpu: u32) -> Vec<u8> {
    let midr = v.fs.cpu_spec().cores.get(cpu as usize).map_or(0, |c| c.midr);
    format!("0x{midr:016x}\n").into_bytes()
}

fn cpu_revidr(_: &View<'_>, _: u32) -> Vec<u8> {
    format!("0x{:016x}\n", 0).into_bytes()
}

/// The CPUs that change frequency together: neighbours of one kind, `(first, end)`.
fn policy_of(fs: &VirtualFs, cpu: u32) -> (u32, u32) {
    let cores = fs.cpu_spec().cores;
    let same = |i: u32| cores.get(i as usize) == cores.get(cpu as usize);
    let mut first = cpu;
    while first > 0 && same(first - 1) {
        first -= 1;
    }
    let mut end = cpu + 1;
    while (end as usize) < cores.len() && same(end) {
        end += 1;
    }
    (first, end)
}

fn policy_link(fs: &VirtualFs, cpu: u32) -> String {
    format!("../cpufreq/policy{}", policy_of(fs, cpu).0)
}

fn policy_cpus(v: &View<'_>, policy: u32) -> Vec<u8> {
    let (first, end) = policy_of(v.fs, policy);
    let all: Vec<String> = (first..end).map(|c| c.to_string()).collect();
    format!("{}\n", all.join(" ")).into_bytes()
}

fn policy_max(v: &View<'_>, policy: u32) -> Vec<u8> {
    let khz = v.fs.cpu_spec().cores.get(policy as usize).map_or(0, |c| c.max_khz);
    format!("{khz}\n").into_bytes()
}

fn policy_min(v: &View<'_>, policy: u32) -> Vec<u8> {
    let khz = match v.fs.cpu_spec().cores.get(policy as usize).map_or(0, |c| c.max_khz) {
        // Tensor G3.
        1_704_000 => 324_000,
        2_367_000 => 402_000,
        2_914_000 => 500_000,
        _ => 300_000,
    };
    format!("{khz}\n").into_bytes()
}

fn governor(v: &View<'_>, _: u32) -> Vec<u8> {
    let name = if v.fs.device_profile().soc_platform == "zuma" { "sched_pixel" } else { "walt" };
    format!("{name}\n").into_bytes()
}

fn own_cpu(_: &View<'_>, cpu: u32) -> Vec<u8> {
    format!("{cpu}\n").into_bytes()
}

// ---------------------------------------------------------------------------------------------
// The table
// ---------------------------------------------------------------------------------------------

const APEX_RUNTIME: &str = "/apex/com.android.runtime/lib64/bionic";

/// Every system file by its path. `#` stands for a thread id, CPU or policy number, and
/// `/proc/self` for the directory of the process.
pub fn rows() -> &'static BTreeMap<String, Row> {
    static ROWS: OnceLock<BTreeMap<String, Row>> = OnceLock::new();
    ROWS.get_or_init(build_rows)
}

struct Table(BTreeMap<String, Row>);

impl Table {
    fn add(&mut self, path: impl Into<String>, kind: Kind, mode: u32, (uid, gid): (u32, u32), label: u8) {
        self.0.insert(path.into(), Row { kind, mode, uid, gid, label });
    }

    fn dir(&mut self, path: &str, mode: u32, owner: (u32, u32), label: u8) {
        self.add(path, Kind::Dir, mode, owner, label);
    }

    fn link(&mut self, path: impl Into<String>, target: &'static str) {
        self.add(path, Kind::Link(target), 0o777, (ROOT, ROOT), ALL);
    }

    /// Files whose existence is all an app can find out.
    fn denied(&mut self, dir: &str, names: &[&str], mode: u32) {
        for name in names {
            self.add(format!("{dir}/{name}"), Kind::Opaque(0), mode, (ROOT, ROOT), NONE);
        }
    }

    fn system_files(&mut self, dir: &str, names: &[(&str, u64)]) {
        for (name, size) in names {
            let path = format!("{dir}/{name}");
            let attr = place(&path, false);
            self.add(path, Kind::Opaque(*size), attr.mode, (attr.uid, attr.gid), attr.label);
        }
    }
}

#[rustfmt::skip]
fn build_rows() -> BTreeMap<String, Row> {
    let mut t = Table(BTreeMap::new());
    const RR: (u32, u32) = (ROOT, ROOT);
    const TT: (u32, u32) = (TASK, TASK);

    // --- / ---
    t.dir("/", 0o755, RR, NO_LIST);
    for (link, target) in [
        ("/bin", "/system/bin"),
        ("/bugreports", "/data/user_de/0/com.android.shell/files/bugreports"),
        ("/d", "/sys/kernel/debug"),
        ("/etc", "/system/etc"),
        ("/sdcard", "/storage/self/primary"),
    ] {
        t.link(link, target);
    }
    t.add("/adb_keys", Kind::Opaque(0), 0o640, (ROOT, SHELL), NONE);
    t.add("/init", Kind::Link("/system/bin/init"), 0o777, RR, NONE);
    for dir in ["/debug_ramdisk", "/odm_dlkm", "/oem", "/postinstall", "/second_stage_resources",
                "/system_dlkm", "/vendor_dlkm"] {
        t.dir(dir, 0o755, RR, NO_LIST);
    }
    t.dir("/config", 0o555, RR, NO_LIST);
    t.dir("/data_mirror", 0o700, RR, NO_LIST);
    t.dir("/linkerconfig", 0o755, RR, NO_LIST);
    t.dir("/lost+found", 0o700, RR, NO_LIST);
    t.dir("/metadata", 0o771, (ROOT, SYSTEM), NONE);
    t.dir("/tmp", 0o771, (SHELL, SHELL), ALL);
    t.add("/linkerconfig/ld.config.txt", Kind::Opaque(68_532), 0o644, RR, ALL);

    // --- /data ---
    t.dir("/data", 0o771, (SYSTEM, SYSTEM), NO_LIST);
    t.dir("/data/app", 0o771, (SYSTEM, SYSTEM), ALL);
    t.dir("/data/data", 0o771, (SYSTEM, SYSTEM), NO_LIST);
    t.dir("/data/user", 0o511, (SYSTEM, SYSTEM), NO_LIST);
    t.dir("/data/user/0", 0o771, (SYSTEM, SYSTEM), NO_LIST);
    t.dir("/data/user_de", 0o511, (SYSTEM, SYSTEM), NO_LIST);
    t.dir("/data/user_de/0", 0o771, (SYSTEM, SYSTEM), NO_LIST);
    t.dir("/data/local", 0o751, RR, NO_LIST);
    t.dir("/data/local/tmp", 0o771, (SHELL, SHELL), ALL);
    t.dir("/data/misc", 0o1771, (SYSTEM, 9998), NO_LIST);
    t.dir("/data/system", 0o775, (SYSTEM, SYSTEM), NO_LIST);
    t.dir("/data/dalvik-cache", 0o771, RR, NO_LIST);
    t.dir("/data/anr", 0o775, (SYSTEM, SYSTEM), SEARCH);
    t.dir("/data/media", 0o770, (MEDIA_RW, MEDIA_RW), ALL);

    // --- /mnt and /storage, as the zygote mounts them for an app ---
    t.dir("/mnt", 0o755, (ROOT, SYSTEM), ALL);
    t.link("/mnt/sdcard", "/storage/self/primary");
    t.dir("/mnt/user", 0o755, RR, ALL);
    t.dir("/mnt/media_rw", 0o750, (ROOT, 1077), NO_LIST);
    t.dir("/storage", 0o755, RR, ALL);
    t.dir("/storage/self", 0o755, RR, ALL);
    t.link("/storage/self/primary", "/storage/emulated/0");
    t.dir("/storage/emulated", 0o771, (MEDIA_RW, MEDIA_RW), NO_LIST);
    t.dir("/storage/emulated/0", 0o2770, (MEDIA_RW, MEDIA_RW), ALL);

    // --- /dev ---
    t.dir("/dev", 0o755, RR, NO_LIST);
    for (name, major, minor, mode, owner, label) in [
        ("null", 1, 3, 0o666, RR, ALL),
        ("zero", 1, 5, 0o666, RR, ALL),
        ("full", 1, 7, 0o666, RR, NONE),
        ("random", 1, 8, 0o666, RR, ALL),
        ("urandom", 1, 9, 0o666, RR, ALL),
        ("kmsg", 1, 11, 0o600, RR, NONE),
        ("tty", 5, 0, 0o666, RR, ALL),
        ("console", 5, 1, 0o600, RR, READ | WRITE),
        ("ptmx", 5, 2, 0o666, RR, ALL),
        ("fuse", 10, 229, 0o666, RR, NONE),
        ("ashmem", 10, 126, 0o666, RR, GETATTR | READ | WRITE),
        ("tun", 10, 200, 0o660, (SYSTEM, 1016), GETATTR | READ | WRITE),
        ("uinput", 10, 223, 0o660, (1011, 1011), NONE),
        ("hw_random", 10, 183, 0o400, RR, NONE),
        ("binderfs/binder", 511, 1, 0o666, RR, ALL),
        ("binderfs/hwbinder", 511, 2, 0o666, RR, ALL),
        ("binderfs/vndbinder", 511, 3, 0o666, RR, NONE),
        ("dma_heap/system", 249, 0, 0o444, (SYSTEM, SYSTEM), ALL),
    ] {
        t.add(format!("/dev/{name}"), Kind::Char(major, minor), mode, owner, label);
    }
    t.link("/dev/binder", "/dev/binderfs/binder");
    t.link("/dev/hwbinder", "/dev/binderfs/hwbinder");
    t.link("/dev/vndbinder", "/dev/binderfs/vndbinder");
    t.link("/dev/fd", "/proc/self/fd");
    t.link("/dev/stdin", "/proc/self/fd/0");
    t.link("/dev/stdout", "/proc/self/fd/1");
    t.link("/dev/stderr", "/proc/self/fd/2");
    t.dir("/dev/binderfs", 0o755, RR, NO_LIST);
    t.dir("/dev/block", 0o755, RR, NONE);
    t.dir("/dev/dma_heap", 0o755, RR, ALL);
    t.dir("/dev/pts", 0o755, RR, NO_LIST);
    t.dir("/dev/input", 0o755, RR, NONE);
    t.dir("/dev/cpuset", 0o755, (SYSTEM, SYSTEM), NO_LIST);
    t.dir("/dev/cpuctl", 0o755, (SYSTEM, SYSTEM), NO_LIST);
    t.dir("/dev/blkio", 0o755, (SYSTEM, SYSTEM), NO_LIST);
    t.dir("/dev/cgroup_info", 0o755, RR, NO_LIST);
    t.dir("/dev/__properties__", 0o711, RR, NO_LIST);
    t.add("/dev/__properties__/property_info", Kind::Opaque(67_620), 0o444, RR, ALL);
    t.add("/dev/__properties__/properties_serial", Kind::Opaque(131_072), 0o444, RR, ALL);
    t.dir("/dev/socket", 0o755, RR, ALL);
    // Everyone may connect to these; the policy says nothing about looking at them.
    for name in ["dnsproxyd", "fwmarkd", "logd", "logdr", "logdw", "property_service", "statsdw",
                 "tombstoned_crash", "tombstoned_java_trace", "traced_producer", "zygote"] {
        t.add(format!("/dev/socket/{name}"), Kind::Socket, 0o666, RR, WRITE);
    }

    // --- /proc ---
    t.dir("/proc", 0o555, RR, ALL);
    t.add("/proc/cpuinfo", Kind::File(cpuinfo), 0o444, RR, ALL);
    t.add("/proc/meminfo", Kind::File(meminfo), 0o444, RR, ALL);
    // `VirtualFs::link_target` has the links `self` and `thread-self`.
    t.add("/proc/mounts", Kind::Link("self/mounts"), 0o777, RR, ALL);
    t.add("/proc/net", Kind::Link("self/net"), 0o777, RR, ALL);
    t.denied("/proc", &["buddyinfo", "config.gz", "consoles", "crypto", "devices", "diskstats",
        "execdomains", "filesystems", "interrupts", "iomem", "ioports", "kallsyms", "key-users", "keys",
        "loadavg", "locks", "misc", "modules", "partitions", "sched_debug", "schedstat", "softirqs",
        "stat", "swaps", "uptime", "version", "vmstat", "zoneinfo"], 0o444);
    t.denied("/proc", &["bootconfig", "cmdline", "kmsg", "pagetypeinfo", "slabinfo", "vmallocinfo"], 0o440);
    t.denied("/proc", &["timer_list"], 0o400);
    t.denied("/proc", &["sysrq-trigger"], 0o220);
    for dir in ["/proc/bus", "/proc/device-tree", "/proc/driver", "/proc/fs", "/proc/irq", "/proc/sys",
                "/proc/sys/fs", "/proc/sys/kernel", "/proc/sys/kernel/random", "/proc/sys/vm", "/proc/tty"] {
        t.dir(dir, 0o555, RR, ALL);
    }
    t.dir("/proc/sys/net", 0o555, RR, NO_LIST);
    t.add("/proc/sys/kernel/random/boot_id", Kind::File(boot_id), 0o444, RR, ALL);
    t.add("/proc/sys/kernel/random/uuid", Kind::File(random_uuid), 0o444, RR, ALL);
    t.add("/proc/sys/kernel/random/entropy_avail", Kind::Bytes(b"256\n"), 0o444, RR, ALL);
    t.add("/proc/sys/kernel/random/poolsize", Kind::Bytes(b"256\n"), 0o444, RR, ALL);
    t.add("/proc/sys/kernel/random/urandom_min_reseed_secs", Kind::Bytes(b"60\n"), 0o644, RR, ALL);
    t.add("/proc/sys/kernel/random/write_wakeup_threshold", Kind::Bytes(b"256\n"), 0o644, RR, ALL);
    // init.rc: security.perf_harden=1 on user builds.
    t.add("/proc/sys/kernel/perf_event_paranoid", Kind::Bytes(b"3\n"), 0o644, RR, ALL);
    t.denied("/proc/sys/kernel", &["osrelease", "ostype", "version"], 0o444);
    t.denied("/proc/sys/kernel", &["core_pattern", "dmesg_restrict", "domainname", "hostname",
        "kptr_restrict", "panic_on_oops", "pid_max", "randomize_va_space", "threads-max",
        "unprivileged_bpf_disabled"], 0o644);
    t.denied("/proc/sys/vm", &["dirty_background_ratio", "dirty_ratio", "extra_free_kbytes",
        "max_map_count", "min_free_kbytes", "mmap_min_addr", "mmap_rnd_bits", "overcommit_memory",
        "overcommit_ratio", "page-cluster", "swappiness", "watermark_scale_factor"], 0o644);
    t.denied("/proc/sys/fs", &["file-max", "file-nr", "nr_open", "pipe-max-size", "protected_hardlinks",
        "protected_symlinks", "suid_dumpable"], 0o644);

    // --- /proc/<pid> and /proc/<pid>/task/<tid> ---
    for (base, thread) in [("/proc/self", false), ("/proc/self/task/#", true)] {
        t.dir(base, 0o555, TT, ALL);
        t.dir(&format!("{base}/attr"), 0o555, TT, ALL);
        t.dir(&format!("{base}/net"), 0o555, RR, NO_LIST);
        t.denied(&format!("{base}/net"), NET_FILES, 0o444);
        t.dir(&format!("{base}/ns"), 0o511, TT, ALL);
        for (name, target) in [
            ("cgroup", "cgroup:[4026531835]"),
            ("ipc", "ipc:[4026531839]"),
            ("mnt", "mnt:[4026534637]"),
            ("net", "net:[4026531840]"),
            ("time", "time:[4026531834]"),
            ("time_for_children", "time:[4026531834]"),
            ("uts", "uts:[4026531838]"),
        ] {
            t.add(format!("{base}/ns/{name}"), Kind::Link(target), 0o777, TT, ALL);
        }
        t.add(format!("{base}/cwd"), Kind::Link("/"), 0o777, TT, ALL);
        t.add(format!("{base}/root"), Kind::Link("/"), 0o777, TT, ALL);
        t.add(format!("{base}/exe"), Kind::Link("/system/bin/app_process64"), 0o777, TT, ALL);
        t.dir(&format!("{base}/fd"), 0o500, TT, ALL | OWN);
        t.dir(&format!("{base}/fdinfo"), 0o555, TT, ALL);
        for &(name, mode, kind, threads) in PID_FILES {
            if threads || !thread {
                t.add(format!("{base}/{name}"), kind, mode, TT, ALL);
            }
        }
        t.add(format!("{base}/stat"), Kind::File(if thread { thread_stat } else { stat }), 0o444, TT, ALL);
        let own = if thread { ALL | OWN } else { ALL };
        t.add(format!("{base}/comm"), Kind::File(comm), 0o644, TT, own);
    }
    t.dir("/proc/self/task", 0o555, TT, ALL);
    t.dir("/proc/self/map_files", 0o500, TT, ALL);

    // --- /sys ---
    for dir in ["/sys", "/sys/block", "/sys/bus", "/sys/class", "/sys/class/power_supply",
                "/sys/class/thermal", "/sys/dev", "/sys/devices", "/sys/devices/platform",
                "/sys/devices/soc0", "/sys/devices/system", "/sys/devices/virtual", "/sys/firmware",
                "/sys/fs", "/sys/fs/bpf", "/sys/fs/selinux", "/sys/kernel", "/sys/kernel/debug",
                "/sys/kernel/mm", "/sys/kernel/tracing", "/sys/module", "/sys/power"] {
        t.dir(dir, 0o755, RR, NO_LIST);
    }
    // `sysfs_net`: neither listed nor searched.
    t.dir("/sys/class/net", 0o755, RR, GETATTR);
    t.dir("/sys/devices/virtual/net", 0o755, RR, GETATTR);
    t.add("/sys/fs/selinux/enforce", Kind::Opaque(0), 0o644, RR, GETATTR);
    t.add("/sys/fs/selinux/policyvers", Kind::Opaque(0), 0o444, RR, GETATTR);
    let cpu = "/sys/devices/system/cpu";
    t.dir(cpu, 0o755, RR, ALL);
    for (name, content, mode) in [
        ("present", cpus_online as Gen, 0o444),
        ("possible", cpus_online, 0o444),
        ("online", cpus_online, 0o444),
        ("offline", cpus_offline, 0o444),
        ("isolated", newline, 0o444),
        ("kernel_max", cpu_kernel_max, 0o444),
        ("cpu#/online", cpu_is_online, 0o644),
        ("cpu#/regs/identification/midr_el1", cpu_midr, 0o444),
        ("cpu#/regs/identification/revidr_el1", cpu_revidr, 0o444),
        ("cpu#/topology/physical_package_id", zero_line, 0o444),
        ("cpu#/topology/core_siblings_list", cpus_online, 0o444),
        ("cpu#/topology/package_cpus_list", cpus_online, 0o444),
        ("cpu#/topology/thread_siblings_list", own_cpu, 0o444),
        ("cpu#/topology/core_cpus_list", own_cpu, 0o444),
        ("cpufreq/policy#/affected_cpus", policy_cpus, 0o444),
        ("cpufreq/policy#/related_cpus", policy_cpus, 0o444),
        ("cpufreq/policy#/cpuinfo_max_freq", policy_max, 0o444),
        ("cpufreq/policy#/cpuinfo_min_freq", policy_min, 0o444),
        ("cpufreq/policy#/scaling_cur_freq", policy_max, 0o444),
        ("cpufreq/policy#/scaling_governor", governor, 0o644),
        ("cpufreq/policy#/scaling_max_freq", policy_max, 0o664),
        ("cpufreq/policy#/scaling_min_freq", policy_min, 0o664),
    ] {
        t.add(format!("{cpu}/{name}"), Kind::File(content), mode, RR, ALL);
    }
    for dir in ["cpu#", "cpu#/regs", "cpu#/regs/identification", "cpu#/topology", "cpufreq",
                "cpufreq/policy#", "cpuidle", "hotplug"] {
        t.dir(&format!("{cpu}/{dir}"), 0o755, RR, ALL);
    }
    t.add(format!("{cpu}/cpu#/cpufreq"), Kind::LinkTo(policy_link), 0o777, RR, ALL);

    // --- /system and the partitions beside it ---
    for dir in ["/system", "/system/apex", "/system/app", "/system/bin", "/system/etc",
                "/system/etc/permissions", "/system/etc/security", "/system/etc/selinux",
                "/system/etc/sysconfig", "/system/fonts", "/system/framework", "/system/framework/arm64",
                "/system/lib64", "/system/priv-app", "/system/usr", "/system/usr/share",
                "/system_ext", "/system_ext/app", "/system_ext/bin", "/system_ext/etc",
                "/system_ext/framework", "/system_ext/lib64", "/system_ext/priv-app",
                "/product", "/product/app", "/product/etc", "/product/fonts", "/product/framework",
                "/product/overlay", "/product/priv-app",
                "/vendor", "/vendor/bin", "/vendor/etc", "/vendor/firmware", "/vendor/lib64",
                "/vendor/lib64/egl", "/vendor/overlay", "/odm", "/apex",
                "/apex/com.android.art", "/apex/com.android.art/bin", "/apex/com.android.art/etc",
                "/apex/com.android.art/javalib", "/apex/com.android.art/lib64",
                "/apex/com.android.conscrypt", "/apex/com.android.conscrypt/javalib",
                "/apex/com.android.conscrypt/lib64",
                "/apex/com.android.i18n", "/apex/com.android.i18n/etc", "/apex/com.android.i18n/javalib",
                "/apex/com.android.i18n/lib64",
                "/apex/com.android.runtime", "/apex/com.android.runtime/bin",
                "/apex/com.android.runtime/lib64", "/apex/com.android.runtime/lib64/bionic",
                "/apex/com.android.tzdata", "/apex/com.android.tzdata/etc"] {
        let a = place(dir, true);
        t.dir(dir, a.mode, (a.uid, a.gid), a.label);
    }
    t.link("/system/product", "/product");
    t.link("/system/system_ext", "/system_ext");
    t.link("/system/vendor", "/vendor");
    t.system_files("/system", &[("build.prop", 5_636)]);
    t.system_files("/system_ext", &[("build.prop", 1_104)]);
    t.system_files("/product", &[("build.prop", 2_311)]);
    t.system_files("/vendor", &[("build.prop", 9_870)]);
    t.add("/system/etc/hosts", Kind::Bytes(b"127.0.0.1       localhost\n::1             ip6-localhost\n"), 0o644, RR, ALL);
    t.system_files("/system/etc", &[("event-log-tags", 25_270), ("fonts.xml", 72_016), ("ld.config.arm64.txt", 0),
        ("public.libraries.txt", 547)]);
    t.system_files("/system/bin", &[("sh", 334_944), ("app_process64", 51_856), ("toybox", 612_616),
        ("toolbox", 121_112), ("am", 27), ("pm", 26), ("cmd", 38_600), ("dumpsys", 46_840), ("logcat", 71_560),
        ("screencap", 25_944), ("service", 34_304), ("servicemanager", 125_560), ("surfaceflinger", 8_421_888),
        ("installd", 624_336), ("vold", 1_352_744), ("netd", 930_104), ("logd", 253_992), ("lmkd", 126_600),
        ("init", 2_763_480), ("keystore2", 5_010_608), ("run-as", 38_328), ("settings", 32), ("svc", 131),
        ("wm", 27), ("content", 175), ("input", 27), ("monkey", 209), ("ping", 65_840)]);
    t.link("/system/bin/app_process", "app_process64");
    t.link("/system/bin/linker64", "/apex/com.android.runtime/bin/linker64");
    t.link("/system/bin/linker_asan64", "/apex/com.android.runtime/bin/linker64");
    t.link("/system/bin/dalvikvm64", "/apex/com.android.art/bin/dalvikvm64");
    t.link("/system/bin/dex2oat64", "/apex/com.android.art/bin/dex2oat64");
    t.link("/system/bin/getprop", "toolbox");
    t.link("/system/bin/getevent", "toolbox");
    t.link("/system/bin/setprop", "toolbox");
    for name in ["cat", "chmod", "cp", "date", "dd", "df", "echo", "env", "find", "getconf", "getenforce",
                 "grep", "gzip", "head", "id", "ifconfig", "kill", "ln", "ls", "lsof", "md5sum", "mkdir",
                 "mount", "mv", "netstat", "nproc", "pidof", "printenv", "ps", "pwd", "readlink", "rm",
                 "sed", "sha256sum", "sleep", "sort", "stat", "tail", "tar", "top", "touch", "true",
                 "uname", "uptime", "vmstat", "wc", "which", "whoami", "xargs"] {
        t.link(format!("/system/bin/{name}"), "toybox");
    }
    t.system_files("/apex/com.android.runtime/bin", &[("linker64", 2_139_864), ("crash_dump64", 1_203_592)]);
    t.system_files("/apex/com.android.art/bin", &[("dalvikvm64", 41_232), ("dex2oat64", 684_536),
        ("dexdump", 219_632), ("oatdump", 560_144), ("profman", 156_016)]);
    for (name, size) in [("libc.so", 1_113_024), ("libm.so", 263_616), ("libdl.so", 13_736),
                         ("libdl_android.so", 13_608)] {
        t.system_files(APEX_RUNTIME, &[(name, size)]);
    }
    t.link("/system/lib64/libc.so", "/apex/com.android.runtime/lib64/bionic/libc.so");
    t.link("/system/lib64/libm.so", "/apex/com.android.runtime/lib64/bionic/libm.so");
    t.link("/system/lib64/libdl.so", "/apex/com.android.runtime/lib64/bionic/libdl.so");
    t.link("/system/lib64/libdl_android.so", "/apex/com.android.runtime/lib64/bionic/libdl_android.so");
    t.system_files("/system/lib64", &[
        ("libEGL.so", 343_104), ("libGLESv1_CM.so", 61_304), ("libGLESv2.so", 105_336), ("libGLESv3.so", 105_336),
        ("libOpenMAXAL.so", 13_360), ("libOpenSLES.so", 26_696), ("libRS.so", 74_240),
        ("libaaudio.so", 113_152), ("libamidi.so", 58_776), ("libandroid.so", 146_808),
        ("libandroid_runtime.so", 2_365_104), ("libandroidfw.so", 543_600), ("libaudioclient.so", 1_156_760),
        ("libbase.so", 257_528), ("libbinder.so", 852_184), ("libbinder_ndk.so", 126_424),
        ("libbpf_bcc.so", 409_072), ("libc++.so", 701_536), ("libcamera2ndk.so", 292_544),
        ("libcrypto.so", 1_354_944), ("libcutils.so", 72_216), ("libexpat.so", 166_208),
        ("libgui.so", 1_754_736), ("libhidlbase.so", 701_600), ("libhwui.so", 11_066_920),
        ("libicu.so", 340_120), ("libinput.so", 517_928), ("libjnigraphics.so", 20_256),
        ("liblog.so", 91_712), ("liblzma.so", 180_592), ("libmedia.so", 733_992), ("libmediandk.so", 199_232),
        ("libnativewindow.so", 31_560), ("libnetd_client.so", 45_680), ("libpng.so", 218_992),
        ("libselinux.so", 145_592), ("libsqlite.so", 1_381_416), ("libssl.so", 367_816),
        ("libstagefright.so", 2_514_608), ("libstdc++.so", 13_488), ("libsync.so", 14_136),
        ("libui.so", 292_592), ("libunwindstack.so", 463_464), ("libutils.so", 135_096),
        ("libvulkan.so", 246_704), ("libwebviewchromium_loader.so", 16_376), ("libz.so", 105_728),
        ("libziparchive.so", 97_536)]);
    t.system_files("/apex/com.android.art/lib64", &[
        ("libadbconnection.so", 87_608), ("libart.so", 9_843_376), ("libart-compiler.so", 3_912_440),
        ("libartbase.so", 419_224), ("libartpalette.so", 13_624), ("libbase.so", 257_528),
        ("libc++.so", 701_536), ("libdexfile.so", 311_536), ("libdt_fd_forward.so", 21_912),
        ("libelffile.so", 90_472), ("libjavacore.so", 229_608), ("libjdwp.so", 253_776),
        ("libnativebridge.so", 29_136), ("libnativehelper.so", 38_928), ("libnativeloader.so", 103_360),
        ("libnpt.so", 13_400), ("libopenjdk.so", 214_616), ("libopenjdkjvm.so", 46_752),
        ("libopenjdkjvmti.so", 562_976), ("libprofile.so", 172_224), ("libsigchain.so", 21_208),
        ("libunwindstack.so", 463_464), ("libvixl.so", 1_172_904), ("libziparchive.so", 97_536)]);
    t.system_files("/apex/com.android.art/javalib", &[("apache-xml.jar", 712_704), ("bouncycastle.jar", 1_056_768),
        ("core-libart.jar", 643_072), ("core-oj.jar", 5_414_912), ("okhttp.jar", 364_544)]);
    t.system_files("/apex/com.android.conscrypt/javalib", &[("conscrypt.jar", 520_192)]);
    t.system_files("/apex/com.android.conscrypt/lib64", &[("libc++.so", 701_536), ("libcrypto.so", 1_354_944),
        ("libjavacrypto.so", 292_808), ("libssl.so", 367_816)]);
    t.system_files("/apex/com.android.i18n/javalib", &[("core-icu4j.jar", 2_617_344)]);
    t.system_files("/apex/com.android.i18n/lib64", &[("libandroidicu.so", 412_008), ("libicu.so", 340_120),
        ("libicu_jni.so", 85_400), ("libicui18n.so", 3_310_352), ("libicuuc.so", 2_012_616)]);
    t.system_files("/system/framework", &[("framework.jar", 41_943_040), ("framework-graphics.jar", 32_768),
        ("framework-res.apk", 38_797_312), ("ext.jar", 2_621_440), ("services.jar", 21_495_808),
        ("telephony-common.jar", 5_242_880), ("ims-common.jar", 49_152), ("voip-common.jar", 90_112),
        ("am.jar", 90_112), ("org.apache.http.legacy.jar", 659_456), ("android.test.base.jar", 32_768)]);
    t.system_files("/system/fonts", &[("AndroidClock.ttf", 6_044), ("CarroisGothicSC-Regular.ttf", 38_888),
        ("ComingSoon.ttf", 57_084), ("CutiveMono.ttf", 88_752), ("DancingScript-Regular.ttf", 123_848),
        ("DroidSansMono.ttf", 119_380), ("NotoColorEmoji.ttf", 23_745_508),
        ("NotoColorEmojiFlags.ttf", 432_404), ("NotoSansCJK-Regular.ttc", 34_125_508),
        ("NotoSansSymbols-Regular-Subsetted.ttf", 218_640), ("NotoSerif-Bold.ttf", 353_440),
        ("NotoSerif-Regular.ttf", 346_336), ("Roboto-Regular.ttf", 2_371_712),
        ("RobotoStatic-Regular.ttf", 326_400), ("SourceSansPro-Regular.ttf", 163_760)]);
    t.link("/system/fonts/DroidSans.ttf", "Roboto-Regular.ttf");
    t.link("/system/fonts/DroidSans-Bold.ttf", "Roboto-Regular.ttf");
    t.0
}

// ---------------------------------------------------------------------------------------------
// Looking a path up
// ---------------------------------------------------------------------------------------------

/// The path as the table spells it, and the number that `#` replaced. `None` when there is no such
/// thread, CPU or policy.
fn template(fs: &VirtualFs, path: &str) -> Option<(String, u32)> {
    const CPU: &str = "/sys/devices/system/cpu/";
    let split = |s: &str, prefix: &str| -> Option<(u32, String)> {
        let rest = s.strip_prefix(prefix)?;
        let end = rest.find('/').unwrap_or(rest.len());
        let digits = &rest[..end];
        // As the kernel does, no leading zeros.
        if digits.is_empty()
            || !digits.bytes().all(|b| b.is_ascii_digit())
            || (digits.len() > 1 && digits.starts_with('0'))
        {
            return None;
        }
        Some((digits.parse().ok()?, rest[end..].to_string()))
    };
    if let Some((tid, rest)) = split(path, "/proc/self/task/") {
        return fs
            .thread_ids()
            .contains(&tid)
            .then(|| (format!("/proc/self/task/#{rest}"), tid));
    }
    if let Some(rest) = path.strip_prefix(CPU) {
        if let Some((cpu, rest)) = split(rest, "cpu") {
            return (cpu < cpu_count(fs)).then(|| (format!("{CPU}cpu#{rest}"), cpu));
        }
        if let Some((policy, rest)) = split(rest, "cpufreq/policy") {
            return (policy < cpu_count(fs) && policy_of(fs, policy).0 == policy)
                .then(|| (format!("{CPU}cpufreq/policy#{rest}"), policy));
        }
    }
    (!path.contains('#')).then(|| (path.to_string(), fs.pid))
}

/// The row of a path in the form of [`VirtualFs::normalize_path`], and its number.
pub fn lookup(fs: &VirtualFs, path: &str) -> Option<(Row, u32)> {
    let (key, num) = template(fs, path)?;
    if let Some(id) = key.strip_prefix("/dev/ashmem").filter(|id| !id.is_empty()) {
        // libcutils opens the device by a name that changes with every boot.
        let row = *rows().get("/dev/ashmem")?;
        return (id == fs.device_profile().boot_id).then_some((Row { label: ALL, ..row }, num));
    }
    // The images of mapped libraries know their exact size and bytes.
    if let Some(f) = system_files(fs.device_profile().oat_version()).iter().find(|f| f.path == key) {
        let a = place(&key, false);
        let kind = match (f.link.as_deref(), f.content) {
            (Some(target), _) => Kind::Link(target),
            (None, Some(bytes)) => Kind::Bytes(bytes),
            (None, None) => Kind::Opaque(f.size),
        };
        let mode = if f.link.is_some() { 0o777 } else { a.mode };
        return Some((Row { kind, mode, uid: a.uid, gid: a.gid, label: a.label }, num));
    }
    if let Some(row) = rows().get(&key) {
        return Some((*row, num));
    }
    // A directory that only the list of images needs.
    system_files(fs.device_profile().oat_version())
        .iter()
        .any(|f| f.path != key && is_below(&f.path, &key))
        .then(|| {
            let a = place(&key, true);
            (Row { kind: Kind::Dir, mode: a.mode, uid: a.uid, gid: a.gid, label: a.label }, num)
        })
}

/// Names and `d_type` of the entries the table has in a directory.
pub fn children(fs: &VirtualFs, dir: &str) -> Vec<(String, u8)> {
    let Some((key, _)) = template(fs, dir) else {
        return Vec::new();
    };
    let prefix = if key == "/" { key } else { format!("{key}/") };
    let mut out = Vec::new();
    for (path, row) in rows().range(prefix.clone()..).take_while(|(p, _)| p.starts_with(&prefix)) {
        let name = &path[prefix.len()..];
        if name.is_empty() || name.contains('/') {
            continue;
        }
        let dtype = d_type(row.kind);
        match name {
            "#" => out.extend(fs.thread_ids().iter().map(|t| (t.to_string(), dtype))),
            "cpu#" => out.extend((0..cpu_count(fs)).map(|c| (format!("cpu{c}"), dtype))),
            "policy#" => out.extend(
                (0..cpu_count(fs))
                    .filter(|c| policy_of(fs, *c).0 == *c)
                    .map(|c| (format!("policy{c}"), dtype)),
            ),
            // procfs shows the process by its number; the two links come on top.
            "self" if prefix == "/proc/" => {
                out.push((fs.pid.to_string(), 4));
                out.push(("self".into(), 10));
                out.push(("thread-self".into(), 10));
            }
            _ => out.push((name.to_string(), dtype)),
        }
    }
    for f in system_files(fs.device_profile().oat_version()) {
        if let Some(rest) = f.path.strip_prefix(&prefix) {
            match rest.split_once('/') {
                Some((name, _)) => out.push((name.to_string(), 4)),
                None => out.push((rest.to_string(), if f.link.is_some() { 10 } else { 8 })),
            }
        }
    }
    out
}

/// `d_type` of a directory entry.
pub fn d_type(kind: Kind) -> u8 {
    match kind {
        Kind::Dir => 4,
        Kind::Char(..) => 2,
        Kind::Link(_) | Kind::LinkTo(_) => 10,
        Kind::Socket => 12,
        _ => 8,
    }
}

impl Row {
    /// Owner and mode, with the owner of `/proc/<pid>` filled in.
    pub fn attr(&self, fs: &VirtualFs) -> Attr {
        let (uid, gid) = if self.uid == TASK {
            // World-readable directories always show the owner of the process.
            let shown = fs.dumpable == 1 || (matches!(self.kind, Kind::Dir) && self.mode == 0o555);
            if shown { (fs.uid, fs.uid) } else { (ROOT, ROOT) }
        } else {
            (self.uid, self.gid)
        };
        Attr { mode: self.mode, uid, gid, label: self.label }
    }
}

/// Mode and owner of a file that is where it is because of its directory: what `fs_config`, `init`,
/// `installd` and the package manager give the files they put there.
pub fn place(path: &str, dir: bool) -> Attr {
    let attr = |mode: u32, uid: u32, gid: u32| Attr { mode, uid, gid, label: ALL };
    let pick = |d: u32, f: u32| if dir { d } else { f };
    let name = path.rsplit('/').next().unwrap_or("");
    let parent_is = |n: &str| path.rsplit('/').nth(1) == Some(n);
    if is_below(path, "/data/app") {
        return if path.split('/').any(|c| c == "lib") {
            attr(0o755, SYSTEM, SYSTEM)
        } else {
            attr(pick(if name.starts_with("~~") { 0o771 } else { 0o755 }, 0o644), SYSTEM, SYSTEM)
        };
    }
    if is_below(path, "/data/local/tmp") || is_below(path, "/tmp") {
        return attr(pick(0o771, 0o644), SHELL, SHELL);
    }
    if is_below(path, "/data") {
        return attr(pick(0o771, 0o644), SYSTEM, SYSTEM);
    }
    if is_below(path, "/storage/emulated") || is_below(path, "/sdcard") {
        return attr(pick(0o2770, 0o660), MEDIA_RW, MEDIA_RW);
    }
    if is_below(path, "/apex") {
        if path == "/apex" {
            return Attr { label: NO_LIST, ..attr(0o755, ROOT, ROOT) };
        }
        return if path.matches('/').count() == 2 {
            attr(0o755, SYSTEM, SYSTEM)
        } else if dir || parent_is("bin") {
            attr(0o755, ROOT, SHELL)
        } else {
            attr(0o644, SYSTEM, SYSTEM)
        };
    }
    if ["/system", "/system_ext", "/product", "/vendor", "/odm"].iter().any(|b| is_below(path, b)) {
        let mut a = match (dir, name) {
            (true, "bin") => attr(0o751, ROOT, SHELL),
            (true, _) if path == "/vendor" => attr(0o755, ROOT, SHELL),
            (true, _) => attr(0o755, ROOT, ROOT),
            (false, "build.prop") => attr(0o600, ROOT, ROOT),
            (false, "run-as") => attr(0o750, ROOT, SHELL),
            (false, "logd") => attr(0o550, 1036, 1036),
            (false, _) if parent_is("bin") => attr(0o755, ROOT, SHELL),
            (false, _) => attr(0o644, ROOT, ROOT),
        };
        // `vendor_file`: an app may walk the directories only.
        if is_below(path, "/vendor") || is_below(path, "/odm") {
            a.label = if dir { ALL } else { NONE };
        }
        return a;
    }
    attr(pick(0o755, 0o644), ROOT, ROOT)
}

// ---------------------------------------------------------------------------------------------
// /proc/<pid>/mem
// ---------------------------------------------------------------------------------------------

/// Reads guest memory as `mem_rw` does: up to the first unmapped page, `EIO` when that is the first.
pub fn mem_read<B: CpuBackend + ?Sized>(uc: &B, addr: u64, count: usize) -> Result<Vec<u8>, i64> {
    let mut out = Vec::new();
    while out.len() < count {
        let Some(at) = addr.checked_add(out.len() as u64) else { break };
        let len = ((PAGE_SIZE - at % PAGE_SIZE) as usize).min(count - out.len());
        let mut page = vec![0u8; len];
        if uc.mem_read(at, &mut page).is_err() {
            break;
        }
        out.extend_from_slice(&page);
    }
    if out.is_empty() && count > 0 { Err(EIO) } else { Ok(out) }
}

/// Writes guest memory likewise; the protection of the pages does not matter (`FOLL_FORCE`).
pub fn mem_write<B: CpuBackend + ?Sized>(uc: &mut B, addr: u64, data: &[u8]) -> i64 {
    let mut done = 0usize;
    while done < data.len() {
        let Some(at) = addr.checked_add(done as u64) else { break };
        let len = ((PAGE_SIZE - at % PAGE_SIZE) as usize).min(data.len() - done);
        if uc.mem_write(at, &data[done..done + len]).is_err() {
            break;
        }
        done += len;
    }
    if done == 0 && !data.is_empty() {
        return EIO;
    }
    let _ = uc.flush_cache(addr, addr.saturating_add(done as u64));
    done as i64
}
