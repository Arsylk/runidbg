//! Paths of the emulated system: walking them, looking files up, permissions, and the calls that
//! open, describe, create and remove files. What the system itself ships is in [`procfs`]; files of
//! the app and files the host put there come on top of it.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use crate::memory::MemoryManager;
use crate::os::procfs::{self, is_below, mount_of, Attr, Kind, Row, View, EACCES, EIO, EROFS};
use crate::os::vfs::{
    OpenFile, OpenFileKind, VirtualFs, EBADF, EEXIST, EINVAL, ENOENT, ENOTDIR, O_CREAT, O_TRUNC,
};

pub const EPERM: i64 = -1;
pub const ENXIO: i64 = -6;
pub const EXDEV: i64 = -18;
pub const EISDIR: i64 = -21;
pub const ENAMETOOLONG: i64 = -36;
pub const ENOTEMPTY: i64 = -39;
pub const ELOOP: i64 = -40;

pub const O_ACCMODE: u32 = 3;
pub const O_EXCL: u32 = 0o200;
pub const O_APPEND: u32 = 0o2000;
// These two differ on arm64 from the generic values.
pub const O_DIRECTORY: u32 = 0o40000;
pub const O_NOFOLLOW: u32 = 0o100000;
pub const O_PATH: u32 = 0o10000000;

const AT_FDCWD: i32 = -100;
pub const AT_SYMLINK_NOFOLLOW: u32 = 0x100;
pub const AT_REMOVEDIR: u32 = 0x200;
const AT_EACCESS: u32 = 0x200;
pub const AT_EMPTY_PATH: u32 = 0x1000;

const S_IFSOCK: u32 = 0o140000;
const S_IFLNK: u32 = 0o120000;
const S_IFREG: u32 = 0o100000;
const S_IFDIR: u32 = 0o040000;
const S_IFCHR: u32 = 0o020000;
const S_IFIFO: u32 = 0o010000;

/// Where the bytes of open files without a name are kept in `overlay_files`.
const MEMFD: &str = "/__memfd__/";
const DELETED: &str = "/__deleted__/";

/// What `stat` reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FileStat {
    /// File type and permission bits.
    pub mode: u32,
    pub uid: u32,
    pub gid: u32,
    pub nlink: u32,
    pub size: u64,
    pub ino: u64,
    /// `(major, minor)`.
    pub dev: (u32, u32),
    pub rdev: (u32, u32),
    /// Unix time in nanoseconds.
    pub mtime_ns: u64,
}

impl FileStat {
    pub fn is_dir(&self) -> bool {
        self.mode & 0o170000 == S_IFDIR
    }
}

/// What lies at a path.
enum Found {
    /// A file or directory of the shared root.
    Host(PathBuf, fs::Metadata),
    /// A file in memory and its size.
    Overlay(u64),
    /// A directory known only by name.
    Dir,
    /// A file a recording read from the host.
    Replay(u64),
    /// A file or directory of a read-only host mount.
    Sysroot(PathBuf, fs::Metadata),
    /// Something the system ships.
    Row(Row, u32),
    /// `/proc/self/fd/<n>` and `/proc/self/fdinfo/<n>`.
    Fd(i32),
    FdInfo(i32),
}

impl Found {
    fn is_dir(&self) -> bool {
        match self {
            Found::Dir => true,
            Found::Host(_, m) | Found::Sysroot(_, m) => m.is_dir(),
            Found::Row(row, _) => matches!(row.kind, Kind::Dir),
            _ => false,
        }
    }
}

impl VirtualFs {
    // --- names ---------------------------------------------------------------------------------

    /// The path a user of the file system sees for a path in internal form.
    pub fn display_path(&self, key: &str) -> String {
        if let Some(rest) = key.strip_prefix("/proc/self") {
            return format!("/proc/{}{rest}", self.pid);
        }
        if let Some(rest) = key.strip_prefix(MEMFD) {
            let name = rest.split_once('_').map_or(rest, |(_, n)| n);
            return format!("/memfd:{name} (deleted)");
        }
        if let Some(rest) = key.strip_prefix(DELETED) {
            let name = rest.find('/').map_or(rest, |i| &rest[i..]);
            return format!("{} (deleted)", self.display_path(name));
        }
        key.to_string()
    }

    /// Whether a path names nameless content of an open file, not a place in the file system.
    pub(crate) fn is_nameless(key: &str) -> bool {
        key.starts_with(MEMFD) || key.starts_with(DELETED)
    }

    pub(crate) fn memfd_key(fd: i32, name: &str) -> String {
        format!("{MEMFD}{fd}_{}", name.replace('/', "_"))
    }

    fn parent_of(key: &str) -> &str {
        match key.rfind('/') {
            Some(0) | None => "/",
            Some(i) => &key[..i],
        }
    }

    /// Own data directories of the app.
    fn is_own_dir(&self, key: &str) -> bool {
        ["/data/user/0/", "/data/user_de/0/"].iter().any(|base| {
            key.strip_prefix(base)
                .is_some_and(|rest| is_below(rest, &self.package_name))
        })
    }

    // --- looking up ----------------------------------------------------------------------------

    /// The target of a symbolic link, by the path the kernel has for it.
    fn link_target(&self, path: &str) -> Option<String> {
        match path {
            "/proc/self" => return Some(self.pid.to_string()),
            "/proc/thread-self" => return Some(format!("{}/task/{}", self.pid, self.tid)),
            _ => {}
        }
        let key = self.proc_key(path);
        if self.is_whiteout(&key) || self.has_own_file(&key) {
            return None;
        }
        match procfs::lookup(self, &key)? {
            (Row { kind: Kind::Link(target), .. }, _) => Some(target.to_string()),
            (Row { kind: Kind::LinkTo(target), .. }, num) => Some(target(self, num)),
            _ => None,
        }
    }

    /// Whether the host or the app put a file at this very path.
    fn has_own_file(&self, key: &str) -> bool {
        self.overlay_files.contains_key(key)
            || self
                .rw_host_literal(key)
                .is_some_and(|hp| fs::symlink_metadata(hp).is_ok_and(|m| m.is_file()))
            || self.sysroot_file(key).is_some_and(|(_, m)| m.is_file())
    }

    /// Host file or directory a read-only mount has for this path.
    fn sysroot_file(&self, key: &str) -> Option<(PathBuf, fs::Metadata)> {
        if self.is_tt_replaying() {
            return None;
        }
        self.sysroot_mounts.iter().find_map(|(prefix, root)| {
            let host = root.join(Self::strip_mount_prefix(key, prefix)?);
            let meta = fs::metadata(&host).ok()?;
            Some((host, meta))
        })
    }

    fn find(&self, key: &str) -> Option<Found> {
        if self.is_whiteout(key) {
            return None;
        }
        for (base, info) in [("/proc/self/fd/", false), ("/proc/self/fdinfo/", true)] {
            if let Some(fd) = key.strip_prefix(base) {
                let fd: i32 = fd.parse().ok()?;
                let open = self.fds.contains_key(&fd) || self.net.contains_fd(fd);
                return open.then_some(if info { Found::FdInfo(fd) } else { Found::Fd(fd) });
            }
        }
        if let Some(data) = self.overlay_files.get(key) {
            return Some(Found::Overlay(data.len() as u64));
        }
        if let Some(host) = self.resolve_rw_host(key) {
            if let Ok(meta) = fs::symlink_metadata(&host) {
                if meta.is_file() || meta.is_dir() {
                    return Some(Found::Host(host, meta));
                }
            }
        }
        if self.overlay_dirs.contains(key) {
            return Some(Found::Dir);
        }
        if let Some(data) = self.replay_host_files.get(key) {
            return Some(Found::Replay(data.len() as u64));
        }
        if let Some((host, meta)) = self.sysroot_file(key) {
            return Some(Found::Sysroot(host, meta));
        }
        if let Some((row, num)) = procfs::lookup(self, key) {
            return Some(Found::Row(row, num));
        }
        let above_mount = self.sysroot_mounts.iter().any(|(p, _)| is_below(p, key));
        let above_replay = self.replay_host_files.keys().any(|p| is_below(p, key));
        (above_mount || above_replay).then_some(Found::Dir)
    }

    fn attr_of(&self, key: &str, found: &Found) -> Attr {
        let dir = found.is_dir();
        let mut attr = match found {
            Found::Row(row, _) => row.attr(self),
            Found::Fd(_) | Found::FdInfo(_) => {
                let row = procfs::rows().get("/proc/self/fd").copied();
                let owner = row.map(|r| r.attr(self));
                let (uid, gid) = owner.map_or((0, 0), |a| (a.uid, a.gid));
                Attr { mode: 0o700, uid, gid, label: procfs::ALL | procfs::OWN }
            }
            _ if self.is_own_dir(key) => self.own_attr(key, dir),
            _ => match procfs::lookup(self, key) {
                Some((row, _)) if dir && matches!(row.kind, Kind::Dir) => row.attr(self),
                // The host put a file over one of the system, for the app to read.
                Some((row, _)) if !dir => {
                    let attr = row.attr(self);
                    Attr { mode: attr.mode | 0o444, label: procfs::ALL, ..attr }
                }
                _ => procfs::place(key, dir),
            },
        };
        if let Some(mode) = self.modes.get(key) {
            attr.mode = *mode;
        } else if let Found::Host(_, meta) = found {
            use std::os::unix::fs::PermissionsExt;
            // The host made the file read-only on purpose (`File.setReadOnly`).
            if meta.is_file() && meta.permissions().mode() & 0o200 == 0 {
                attr.mode &= !0o222;
            }
        }
        attr
    }

    /// `installd` gives the app its directory with mode 0700 and group-owned caches; what the app
    /// creates in there follows its umask.
    fn own_attr(&self, key: &str, dir: bool) -> Attr {
        let app = self.uid % 100_000;
        let cache_gid = if (10_000..20_000).contains(&app) { self.uid + 10_000 } else { self.uid };
        let depth = key.matches('/').count();
        let name = key.rsplit('/').next().unwrap_or("");
        let (mode, gid) = match (dir, depth, name) {
            (true, 5, "cache" | "code_cache") => (0o2771, cache_gid),
            (true, 5, "files" | "databases" | "shared_prefs") => (0o771, self.uid),
            (true, ..) => (0o700, self.uid),
            (false, ..) => (0o600, self.uid),
        };
        Attr { mode, uid: self.uid, gid, label: procfs::ALL }
    }

    /// Checks `want` (4 read, 2 write, 1 execute or search) as `inode_permission` does: read-only file
    /// system, mode bits, then SELinux.
    fn permits(&self, key: &str, found: &Found, want: u32) -> Result<(), i64> {
        let attr = self.attr_of(key, found);
        let mount = mount_of(key);
        let special = matches!(
            found,
            Found::Row(Row { kind: Kind::Char(..) | Kind::Socket, .. }, _) | Found::Fd(_)
        );
        if want & 2 != 0 && mount.read_only && !special {
            return Err(EROFS);
        }
        let class = if attr.uid == self.uid {
            attr.mode >> 6
        } else if attr.gid == self.uid || self.groups().contains(&attr.gid) {
            attr.mode >> 3
        } else {
            attr.mode
        };
        if want & !class & 7 != 0 && attr.label & procfs::OWN == 0 && !mount.is_fuse() {
            return Err(EACCES);
        }
        for (bit, label) in [(4, procfs::READ), (2, procfs::WRITE), (1, procfs::SEARCH)] {
            if want & bit != 0 && attr.label & label == 0 {
                return Err(EACCES);
            }
        }
        Ok(())
    }

    /// Checks that a directory may be searched on the way to something in it.
    fn enter(&self, path: &str) -> Result<(), i64> {
        let key = self.normalize_path(path);
        let found = self.find(&key).ok_or(ENOENT)?;
        if !found.is_dir() {
            return Err(ENOTDIR);
        }
        self.permits(&key, &found, 1)
    }

    /// Walks a path as the kernel does and returns the one without `.`, `..` and symbolic links. The
    /// last component need not exist; a link there is followed when `follow` is set.
    pub fn resolve(&self, raw: &str, follow: bool) -> Result<String, i64> {
        if raw.is_empty() {
            return Err(ENOENT);
        }
        if raw.len() >= 4096 {
            return Err(ENAMETOOLONG);
        }
        let wants_dir = raw.ends_with('/');
        let split = |s: &str| -> Vec<String> {
            s.split('/').rev().filter(|c| !c.is_empty() && *c != ".").map(str::to_string).collect()
        };
        let mut todo = split(raw);
        let mut cur = String::new();
        let mut links = 0;
        while let Some(part) = todo.pop() {
            if part.len() > 255 {
                return Err(ENAMETOOLONG);
            }
            self.enter(if cur.is_empty() { "/" } else { &cur })?;
            if part == ".." {
                cur.truncate(cur.rfind('/').unwrap_or(0));
                continue;
            }
            let next = format!("{cur}/{part}");
            if !todo.is_empty() || follow || wants_dir {
                // `ns:[inode]` and descriptors lead to objects without a path.
                if let Some(target) = self.link_target(&next).filter(|t| !t.contains(":[")) {
                    links += 1;
                    if links > 40 {
                        return Err(ELOOP);
                    }
                    if target.starts_with('/') {
                        cur.clear();
                    }
                    todo.extend(split(&target));
                    continue;
                }
            }
            cur = next;
        }
        if cur.is_empty() {
            cur.push('/');
        }
        if wants_dir && self.find(&self.normalize_path(&cur)).is_some_and(|f| !f.is_dir()) {
            return Err(ENOTDIR);
        }
        Ok(cur)
    }

    /// `realpath(3)`.
    pub fn realpath(&self, raw: &str) -> Result<String, i64> {
        let path = self.resolve(raw, true)?;
        let key = self.normalize_path(&path);
        match self.find(&key).ok_or(ENOENT)? {
            Found::Fd(fd) => self.fd_link(fd).ok_or(ENOENT),
            _ => Ok(self.display_path(&key)),
        }
    }

    // --- content -------------------------------------------------------------------------------

    /// The bytes of a file that is not an open descriptor of its own kind.
    fn content(&mut self, key: &str, found: &Found, mem: &MemoryManager) -> Result<Vec<u8>, i64> {
        match found {
            Found::Overlay(_) => Ok(self.overlay_files.get(key).cloned().unwrap_or_default()),
            Found::Host(host, _) => fs::read(host).map_err(|_| EIO),
            Found::Replay(_) => Ok(self.replay_host_files.get(key).cloned().unwrap_or_default()),
            Found::Sysroot(host, _) => {
                let data = fs::read(host).map_err(|_| EIO)?;
                if let Some(bus) = &self.tt_bus {
                    bus.record_host_file(key, &data);
                }
                Ok(data)
            }
            Found::FdInfo(fd) => Ok(self.fd_info(*fd)),
            Found::Row(row, num) => match row.kind {
                Kind::File(make) => {
                    let data = make(&View { fs: self, mem }, *num);
                    if key == "/proc/sys/kernel/random/uuid" {
                        self.fill_random(&mut [0; 16]);
                    }
                    Ok(data)
                }
                Kind::Bytes(data) => Ok(data.to_vec()),
                Kind::Opaque(0) => Ok(Vec::new()),
                Kind::Opaque(_) => {
                    self.report_unmodelled(key);
                    Err(EIO)
                }
                Kind::Char(..) | Kind::Link(_) | Kind::LinkTo(_) => Ok(Vec::new()),
                Kind::Dir => Err(EISDIR),
                Kind::Socket => Err(ENXIO),
                Kind::Mem => Err(EIO),
            },
            Found::Dir => Err(EISDIR),
            Found::Fd(_) => Err(EINVAL),
        }
    }

    /// Notes that something wants the bytes of a file whose content is not modelled.
    pub(crate) fn report_unmodelled(&self, key: &str) {
        self.diag().record_missing_file(key);
        self.breadcrumbs().push(format!("[VFS EIO] read({key}): content not modelled"));
        tracing::warn!(target: "runidbg::vfs", path = %key, "the content of this system file is not modelled");
    }

    fn fd_info(&self, fd: i32) -> Vec<u8> {
        let (pos, flags) = self.fds.get(&fd).map_or((0, 2), |f| {
            let pos = match f.kind {
                OpenFileKind::Buffer { cursor, .. }
                | OpenFileKind::Overlay { cursor }
                | OpenFileKind::Directory { cursor, .. } => cursor as u64,
                OpenFileKind::Mem { cursor } | OpenFileKind::Opaque { cursor, .. } => cursor,
                _ => 0,
            };
            (pos, f.flags)
        });
        let ino = self.fstat(fd).map_or(0, |s| s.ino);
        format!("pos:\t{pos}\nflags:\t0{:o}\nmnt_id:\t834\nino:\t{ino}\n", flags | 0o400000).into_bytes()
    }

    /// Reads a whole file with the rights of the app.
    pub fn read_file(&mut self, raw: &str, mem: &MemoryManager) -> Result<Vec<u8>, i64> {
        let path = self.resolve(raw, true)?;
        let key = self.normalize_path(&path);
        let found = self.find(&key).ok_or(ENOENT)?;
        if let Found::Fd(fd) = found {
            return self.read_at(fd, 0, usize::MAX).ok_or(EINVAL);
        }
        self.check_open(&key, &found, 4)?;
        self.content(&key, &found, mem)
    }

    fn check_open(&self, key: &str, found: &Found, want: u32) -> Result<(), i64> {
        self.permits(key, found, want)?;
        let label = self.attr_of(key, found).label;
        if !found.is_dir() && label & procfs::OPEN == 0 {
            return Err(EACCES);
        }
        Ok(())
    }

    // --- open ----------------------------------------------------------------------------------

    /// Opens a file for reading.
    pub fn open(&mut self, raw: &str, mem: &MemoryManager) -> i64 {
        self.open_with_mode(raw, 0, 0, mem)
    }

    pub fn open_with_flags(&mut self, raw: &str, flags: u32, mem: &MemoryManager) -> i64 {
        self.open_with_mode(raw, flags, 0o666, mem)
    }

    /// `open(2)`: a descriptor or a negative errno.
    pub fn open_with_mode(&mut self, raw: &str, flags: u32, mode: u32, mem: &MemoryManager) -> i64 {
        match self.try_open(raw, flags, mode, mem) {
            Ok(fd) => fd,
            Err(e) => {
                if e == ENOENT && !raw.is_empty() {
                    let path = self.normalize_path(raw);
                    self.diag().record_missing_file(&path);
                    self.breadcrumbs().push(format!("[VFS ENOENT] open({path})"));
                }
                tracing::debug!(target: "runidbg::syscall", path = %raw, errno = -e, "open failed");
                e
            }
        }
    }

    fn try_open(&mut self, raw: &str, flags: u32, mode: u32, mem: &MemoryManager) -> Result<i64, i64> {
        let create = flags & O_CREAT != 0;
        let exclusive = create && flags & O_EXCL != 0;
        let path = self.resolve(raw, flags & O_NOFOLLOW == 0 && !exclusive)?;
        if (flags & O_NOFOLLOW != 0 || exclusive) && self.link_target(&path).is_some() {
            if exclusive {
                return Err(EEXIST);
            }
            if flags & O_PATH == 0 {
                return Err(ELOOP);
            }
        }
        let key = self.normalize_path(&path);
        let Some(found) = self.find(&key) else {
            if !create {
                return Err(ENOENT);
            }
            self.check_parent(&key)?;
            self.create_file(&key, mode & !self.process.umask & 0o7777);
            return Ok(self.alloc_fd_with(key, OpenFileKind::Overlay { cursor: 0 }, flags));
        };
        if exclusive {
            return Err(EEXIST);
        }
        if flags & O_PATH != 0 {
            return Ok(self.alloc_fd_with(key, OpenFileKind::Buffer { data: Vec::new(), cursor: 0 }, flags));
        }
        let mut want = match flags & O_ACCMODE {
            0 => 4,
            1 => 2,
            _ => 6,
        };
        if flags & O_TRUNC != 0 {
            want |= 2;
        }
        if found.is_dir() {
            if want & 2 != 0 || create {
                return Err(EISDIR);
            }
            self.check_open(&key, &found, want)?;
            let entries = self.entries(&key);
            return Ok(self.alloc_fd_with(key, OpenFileKind::Directory { entries, cursor: 0 }, flags));
        }
        if flags & O_DIRECTORY != 0 {
            return Err(ENOTDIR);
        }
        if let Found::Fd(fd) = found {
            return self.reopen(fd, flags);
        }
        self.check_open(&key, &found, want)?;
        let kind = match &found {
            Found::Overlay(_) | Found::Host(..) => {
                if flags & O_TRUNC != 0 {
                    self.set_len(&key, 0);
                }
                OpenFileKind::Overlay { cursor: 0 }
            }
            Found::Row(Row { kind: Kind::Mem, .. }, _) => OpenFileKind::Mem { cursor: 0 },
            Found::Row(Row { kind: Kind::Opaque(size), .. }, _) if *size > 0 => {
                OpenFileKind::Opaque { size: *size, cursor: 0 }
            }
            Found::Row(Row { kind: Kind::Char(1, 8 | 9), .. }, _) => OpenFileKind::Urandom,
            Found::Row(Row { kind: Kind::Char(1, 5 | 7), .. }, _) => OpenFileKind::Zero,
            _ => OpenFileKind::Buffer { data: self.content(&key, &found, mem)?, cursor: 0 },
        };
        Ok(self.alloc_fd_with(key, kind, flags))
    }

    /// Opening `/proc/self/fd/<n>` opens the file again, from its start.
    fn reopen(&mut self, fd: i32, flags: u32) -> Result<i64, i64> {
        // Sockets and anonymous inodes cannot be opened by name.
        let OpenFile { path, mut kind, .. } = self.fds.get(&fd).cloned().ok_or(ENXIO)?;
        match &mut kind {
            OpenFileKind::Buffer { cursor, .. }
            | OpenFileKind::Overlay { cursor }
            | OpenFileKind::Directory { cursor, .. } => *cursor = 0,
            OpenFileKind::Mem { cursor } | OpenFileKind::Opaque { cursor, .. } => *cursor = 0,
            _ => {}
        }
        if flags & O_TRUNC != 0 {
            self.set_len(&path, 0);
        }
        Ok(self.alloc_fd_with(path, kind, flags))
    }

    fn create_file(&mut self, key: &str, mode: u32) {
        self.whiteouts.remove(key);
        self.modes.insert(key.to_string(), mode);
        self.touch(key);
        match self.resolve_rw_host(key) {
            Some(host) => {
                let _ = fs::File::create(host);
            }
            None => {
                self.overlay_files.insert(key.to_string(), Vec::new());
            }
        }
    }

    /// Whether the app may add, remove or rename an entry of the directory `key` lies in.
    fn check_parent(&self, key: &str) -> Result<(), i64> {
        if mount_of(key).read_only {
            return Err(EROFS);
        }
        let parent = Self::parent_of(key);
        let found = self.find(parent).ok_or(ENOENT)?;
        if !found.is_dir() {
            return Err(ENOTDIR);
        }
        self.permits(parent, &found, 3)
    }

    /// Sets the modification time of a file to now.
    pub(crate) fn touch(&mut self, key: &str) {
        let now = self.realtime_clock_nanos();
        self.mtimes.insert(key.to_string(), now);
    }

    // --- stat ----------------------------------------------------------------------------------

    fn mtime_of(&self, key: &str) -> u64 {
        const SYSTEM_IMAGE: u64 = 1_230_768_000_000_000_000; // 2009-01-01, set by the build
        if let Some(t) = self.mtimes.get(key) {
            return *t;
        }
        let mount = mount_of(key);
        let since_boot = self.realtime_clock_nanos().saturating_sub(self.uptime_nanos());
        if is_below(key, "/proc") {
            since_boot + self.process_start_uptime_nanos()
        } else if is_below(key, "/apex/") || (is_below(key, "/apex") && mount.read_only) {
            0
        } else if mount.read_only {
            SYSTEM_IMAGE
        } else if is_below(key, "/data") {
            since_boot + self.process_start_uptime_nanos()
        } else {
            since_boot
        }
    }

    fn describe(&self, key: &str, found: &Found) -> FileStat {
        let attr = self.attr_of(key, found);
        let mount = mount_of(key);
        let file_size = if is_below(key, "/sys") { 4096 } else { 0 };
        let (kind, size, rdev) = match found {
            f if f.is_dir() => (S_IFDIR, if mount.is_virtual() { 0 } else { 4096 }, (0, 0)),
            Found::Host(_, m) | Found::Sysroot(_, m) => (S_IFREG, m.len(), (0, 0)),
            Found::Overlay(len) | Found::Replay(len) => (S_IFREG, *len, (0, 0)),
            Found::Row(row, num) => match row.kind {
                Kind::Char(major, minor) => (S_IFCHR, 0, (major, minor)),
                Kind::Socket => (S_IFSOCK, 0, (0, 0)),
                Kind::Link(t) if !mount.is_virtual() => (S_IFLNK, t.len() as u64, (0, 0)),
                Kind::Link(_) | Kind::LinkTo(_) => {
                    let _ = num;
                    (S_IFLNK, 0, (0, 0))
                }
                Kind::Bytes(data) if !mount.is_virtual() => (S_IFREG, data.len() as u64, (0, 0)),
                Kind::Opaque(size) if size > 0 => (S_IFREG, size, (0, 0)),
                _ => (S_IFREG, file_size, (0, 0)),
            },
            Found::Fd(_) => (S_IFLNK, 64, (0, 0)),
            _ => (S_IFREG, file_size, (0, 0)),
        };
        FileStat {
            mode: kind | attr.mode,
            uid: attr.uid,
            gid: attr.gid,
            nlink: if kind == S_IFDIR { 2 } else { 1 },
            size,
            ino: self.inode_of(key),
            dev: procfs::device_of(key),
            rdev,
            mtime_ns: self.mtime_of(key),
        }
    }

    /// Inode number of a path in internal form.
    pub fn inode_of(&self, key: &str) -> u64 {
        crate::memory::guest_file_identity(key).2
    }

    /// `stat(2)`, or `lstat(2)` when `follow` is not set.
    pub fn stat(&self, raw: &str, follow: bool) -> Result<FileStat, i64> {
        let path = self.resolve(raw, follow)?;
        if !follow {
            if let Some(target) = self.link_target(&path) {
                return Ok(self.describe_link(&path, &target));
            }
        }
        let key = self.normalize_path(&path);
        let found = self.find(&key).ok_or(ENOENT)?;
        if let (Found::Fd(fd), true) = (&found, follow) {
            return self.fstat(*fd);
        }
        if self.attr_of(&key, &found).label & procfs::GETATTR == 0 {
            return Err(EACCES);
        }
        let mut st = self.describe(&key, &found);
        if follow && st.mode & 0o170000 == S_IFLNK {
            // A namespace: a file of nsfs.
            st = FileStat { mode: S_IFREG | 0o444, uid: 0, gid: 0, dev: (0, 4), ..st };
        }
        Ok(st)
    }

    fn describe_link(&self, path: &str, target: &str) -> FileStat {
        let key = self.proc_key(path);
        let attr = procfs::lookup(self, &key).map(|(row, _)| row.attr(self));
        let (uid, gid) = match path {
            "/proc/self" | "/proc/thread-self" => (0, 0),
            _ => attr.map_or((0, 0), |a| (a.uid, a.gid)),
        };
        let mount = mount_of(&key);
        FileStat {
            mode: S_IFLNK | 0o777,
            uid,
            gid,
            nlink: 1,
            size: if mount.is_virtual() { 0 } else { target.len() as u64 },
            ino: self.inode_of(path),
            dev: (procfs::device_of(path).0, procfs::device_of(path).1),
            rdev: (0, 0),
            mtime_ns: self.mtime_of(&key),
        }
    }

    /// `fstat(2)`.
    pub fn fstat(&self, fd: i32) -> Result<FileStat, i64> {
        let base = FileStat {
            mode: 0,
            uid: self.uid,
            gid: self.uid,
            nlink: 1,
            size: 0,
            ino: self.nameless_inode(fd),
            dev: (0, 0),
            rdev: (0, 0),
            mtime_ns: self.realtime_clock_nanos(),
        };
        if let Some(name) = self.net.link_name(fd) {
            let (mode, dev) = match name {
                "socket" => (S_IFSOCK | 0o777, (0, 8)),
                "pipe" => (S_IFIFO | 0o600, (0, 13)),
                _ => (0o600, (0, 14)),
            };
            return Ok(FileStat { mode, dev, ..base });
        }
        let file = self.fds.get(&fd).ok_or(EBADF)?;
        if matches!(file.kind, OpenFileKind::StdStream { .. }) {
            return self.stat("/dev/null", true);
        }
        if Self::is_nameless(&file.path) {
            let size = self.overlay_files.get(&file.path).map_or(0, |d| d.len() as u64);
            let (mode, dev) = if file.path.starts_with(MEMFD) {
                (S_IFREG | 0o777, (0, 1))
            } else {
                (S_IFREG | 0o600, procfs::device_of("/data"))
            };
            return Ok(FileStat { mode, dev, size, ..base });
        }
        if let Some(found) = self.find(&file.path) {
            return Ok(self.describe(&file.path, &found));
        }
        let size = self.file_size(fd)?;
        Ok(FileStat { mode: S_IFREG | 0o600, size, ..base })
    }

    fn nameless_inode(&self, fd: i32) -> u64 {
        // Counts up from the numbers a phone an hour after boot has.
        180_000 + u64::from(self.pid) + fd.max(0) as u64
    }

    /// `(st_mode, st_size)` of an open descriptor.
    pub fn fstat_fd(&self, fd: i32) -> Result<(u32, u64), i64> {
        self.fstat(fd).map(|s| (s.mode, s.size))
    }

    /// `(st_mode, st_size)` of a path.
    pub fn stat_path(&self, raw: &str, _mem: &MemoryManager) -> Result<(u32, u64), i64> {
        self.stat(raw, true).map(|s| (s.mode, s.size))
    }

    /// `f_type`, `f_blocks`, `f_bfree`, `f_bavail`, `f_files`, `f_ffree` and `f_flags` of the file
    /// system a path is on.
    pub fn statfs(&self, raw: &str) -> Result<[u64; 7], i64> {
        let path = self.resolve(raw, true)?;
        let key = self.normalize_path(&path);
        self.find(&key).ok_or(ENOENT)?;
        Ok(mount_of(&key).statfs(self))
    }

    /// Likewise for an open descriptor.
    pub fn fstatfs(&self, fd: i32) -> Result<[u64; 7], i64> {
        if self.net.contains_fd(fd) {
            return Ok([0x0904_1934, 0, 0, 0, 0, 0, 0x20]);
        }
        let file = self.fds.get(&fd).ok_or(EBADF)?;
        Ok(mount_of(&file.path).statfs(self))
    }

    // --- access --------------------------------------------------------------------------------

    /// `faccessat2(2)`.
    pub fn faccessat(&self, dirfd: i32, raw: &str, mode: u32, flags: u32, _mem: &MemoryManager) -> i64 {
        if mode & !7 != 0 || flags & !(AT_SYMLINK_NOFOLLOW | AT_EACCESS | AT_EMPTY_PATH) != 0 {
            return EINVAL;
        }
        let check = || -> Result<(), i64> {
            let raw = if raw.is_empty() && flags & AT_EMPTY_PATH != 0 {
                if dirfd == AT_FDCWD {
                    "/".to_string()
                } else {
                    if self.net.contains_fd(dirfd) {
                        return Ok(());
                    }
                    self.fds.get(&dirfd).ok_or(EBADF)?.path.clone()
                }
            } else {
                self.join_at(dirfd, raw)?
            };
            let follow = flags & AT_SYMLINK_NOFOLLOW == 0;
            let path = self.resolve(&raw, follow)?;
            if !follow && self.link_target(&path).is_some() {
                return Ok(());
            }
            let key = self.normalize_path(&path);
            let found = self.find(&key).ok_or(ENOENT)?;
            if mode == 0 {
                return Ok(());
            }
            self.permits(&key, &found, mode)
        };
        check().err().unwrap_or(0)
    }

    /// `access(path, F_OK)`.
    pub fn access(&self, raw: &str, mem: &MemoryManager) -> i64 {
        self.faccessat(AT_FDCWD, raw, 0, 0, mem)
    }

    // --- links ---------------------------------------------------------------------------------

    /// What `/proc/self/fd/<fd>` points to.
    pub fn fd_link(&self, fd: i32) -> Option<String> {
        if let Some(name) = self.net.link_name(fd) {
            return Some(match name {
                "socket" | "pipe" => format!("{name}:[{}]", self.nameless_inode(fd)),
                _ => format!("anon_inode:[{name}]"),
            });
        }
        let file = self.fds.get(&fd)?;
        if matches!(file.kind, OpenFileKind::StdStream { .. }) {
            return Some("/dev/null".into());
        }
        Some(self.display_path(&file.path))
    }

    /// `readlink(2)`.
    pub fn readlink(&self, raw: &str) -> Result<String, i64> {
        let path = self.resolve(raw, false)?;
        if let Some(target) = self.link_target(&path) {
            return Ok(target);
        }
        match self.find(&self.normalize_path(&path)).ok_or(ENOENT)? {
            Found::Fd(fd) => self.fd_link(fd).ok_or(ENOENT),
            _ => Err(EINVAL),
        }
    }

    // --- directories ---------------------------------------------------------------------------

    /// Names and `d_type` of a directory, with `.` and `..`, if the app may list it.
    pub fn read_dir(&self, raw: &str) -> Result<Vec<(String, u8)>, i64> {
        let path = self.resolve(raw, true)?;
        let key = self.normalize_path(&path);
        let found = self.find(&key).ok_or(ENOENT)?;
        if !found.is_dir() {
            return Err(ENOTDIR);
        }
        self.permits(&key, &found, 4)?;
        Ok(self.entries(&key))
    }

    /// [`Self::read_dir`] for callers that need no errno.
    pub fn list_dir(&self, raw: &str) -> Option<Vec<(String, u8)>> {
        self.read_dir(raw).ok()
    }

    fn entries(&self, dir: &str) -> Vec<(String, u8)> {
        let prefix = if dir == "/" { "/".to_string() } else { format!("{dir}/") };
        let mut map: BTreeMap<String, u8> = procfs::children(self, dir).into_iter().collect();
        let mut add = |path: &str, dtype: u8| {
            if let Some(rest) = path.strip_prefix(&prefix) {
                match rest.split_once('/') {
                    Some((name, _)) => map.insert(name.to_string(), 4),
                    None if !rest.is_empty() => map.insert(rest.to_string(), dtype),
                    None => None,
                };
            }
        };
        for d in &self.overlay_dirs {
            add(d, 4);
        }
        for f in self.overlay_files.keys().filter(|f| !Self::is_nameless(f)) {
            add(f, 8);
        }
        for f in self.replay_host_files.keys() {
            add(f, 8);
        }
        for (mount, _) in &self.sysroot_mounts {
            add(mount, 4);
        }
        let mut host_dirs: Vec<PathBuf> = self.resolve_rw_host(dir).into_iter().collect();
        host_dirs.extend(self.sysroot_file(dir).map(|(host, _)| host));
        for ent in host_dirs.iter().filter_map(|d| fs::read_dir(d).ok()).flatten().flatten() {
            if let Some(name) = ent.file_name().to_str().filter(|n| !n.starts_with(".dexrs_")) {
                map.insert(name.to_string(), if ent.path().is_dir() { 4 } else { 8 });
            }
        }
        if dir == "/proc/self/fd" || dir == "/proc/self/fdinfo" {
            let dtype = if dir.ends_with("fd") { 10 } else { 8 };
            for fd in self.fds.keys().copied().chain(self.net.active_fds()) {
                map.insert(fd.to_string(), dtype);
            }
        }
        map.retain(|name, _| !self.is_whiteout(&format!("{prefix}{name}")));
        let dots = [(".".to_string(), 4), ("..".to_string(), 4)];
        dots.into_iter().chain(map).collect()
    }

    /// `mkdir(2)`.
    pub fn mkdir_with_mode(&mut self, raw: &str, mode: u32) -> i64 {
        let made = (|| {
            let path = self.resolve(raw.trim_end_matches('/'), false)?;
            let key = self.normalize_path(&path);
            if self.find(&key).is_some() || self.link_target(&path).is_some() {
                return Err(EEXIST);
            }
            self.check_parent(&key)?;
            Ok(key)
        })();
        match made {
            Ok(key) => {
                self.make_dir(&key);
                self.modes.insert(key.clone(), mode & !self.process.umask & 0o7777);
                self.touch(&key);
                0
            }
            Err(e) => e,
        }
    }

    pub fn mkdir(&mut self, raw: &str) -> i64 {
        self.mkdir_with_mode(raw, 0o777)
    }

    fn make_dir(&mut self, key: &str) {
        self.whiteouts.remove(key);
        if let Some(host) = self.resolve_rw_host(key) {
            let _ = fs::create_dir_all(host);
        }
        self.overlay_dirs.insert(key.to_string());
    }

    /// Creates a directory and its parents for the host, wherever it lies. `false` when it exists.
    pub fn host_mkdir(&mut self, raw: &str) -> bool {
        let key = self.normalize_path(raw);
        let known = self.find(&key).is_some_and(|f| !matches!(f, Found::Row(..)));
        self.ensure_parent_dirs(&key);
        self.make_dir(&key);
        !known
    }

    // --- removing and renaming -----------------------------------------------------------------

    /// `unlink(2)`, or `rmdir(2)` with `AT_REMOVEDIR`.
    pub fn unlink_at(&mut self, raw: &str, flags: u32) -> i64 {
        let rmdir = flags & AT_REMOVEDIR != 0;
        let key = (|| {
            let path = self.resolve(raw, false)?;
            let key = self.normalize_path(&path);
            if mount_of(&key).read_only {
                return Err(EROFS);
            }
            let found = self.find(&key).ok_or(ENOENT)?;
            self.check_parent(&key)?;
            match (rmdir, found.is_dir()) {
                (true, false) => Err(ENOTDIR),
                (false, true) => Err(EISDIR),
                (true, true) if self.entries(&key).len() > 2 => Err(ENOTEMPTY),
                _ => Ok(key),
            }
        })();
        match key {
            Ok(key) => {
                self.remove(&key);
                0
            }
            Err(e) => e,
        }
    }

    pub fn unlink(&mut self, raw: &str) -> i64 {
        self.unlink_at(raw, 0)
    }

    /// Removes a file for the host, wherever it lies.
    pub fn host_unlink(&mut self, raw: &str) -> bool {
        let key = self.normalize_path(raw);
        let removable = matches!(
            self.find(&key),
            Some(Found::Overlay(_)) | Some(Found::Host(..))
        );
        if removable {
            self.remove(&key);
        }
        removable
    }

    fn remove(&mut self, key: &str) {
        self.keep_open_content(key);
        self.overlay_files.remove(key);
        self.overlay_dirs.remove(key);
        self.modes.remove(key);
        self.mtimes.remove(key);
        if let Some(host) = self.resolve_rw_host(key) {
            let _ = if host.is_dir() { fs::remove_dir(&host) } else { fs::remove_file(&host) };
        }
        if self.find(key).is_some() {
            self.whiteouts.insert(key.to_string());
        }
    }

    /// A removed file lives on for the descriptors that are open on it.
    fn keep_open_content(&mut self, key: &str) {
        let open = |f: &OpenFile| f.path == key && matches!(f.kind, OpenFileKind::Overlay { .. });
        let Some(fd) = self.fds.iter().find(|(_, f)| open(f)).map(|(fd, _)| *fd) else {
            return;
        };
        let data = self.read_at(fd, 0, usize::MAX).unwrap_or_default();
        let kept = format!("{DELETED}{fd}{key}");
        self.overlay_files.insert(kept.clone(), data);
        for f in self.fds.values_mut().filter(|f| open(f)) {
            f.path = kept.clone();
        }
    }

    /// `rename(2)`.
    pub fn rename(&mut self, old_raw: &str, new_raw: &str) -> i64 {
        let checked = (|| {
            let old = self.normalize_path(&self.resolve(old_raw, false)?);
            let new = self.normalize_path(&self.resolve(new_raw, false)?);
            if !std::ptr::eq(mount_of(&old), mount_of(&new)) {
                return Err(EXDEV);
            }
            if mount_of(&old).read_only {
                return Err(EROFS);
            }
            let from = self.find(&old).ok_or(ENOENT)?;
            self.check_parent(&old)?;
            self.check_parent(&new)?;
            if is_below(&new, &old) && new != old {
                return Err(EINVAL);
            }
            match self.find(&new) {
                Some(to) if from.is_dir() && !to.is_dir() => Err(ENOTDIR),
                Some(to) if !from.is_dir() && to.is_dir() => Err(EISDIR),
                Some(to) if to.is_dir() && new != old && self.entries(&new).len() > 2 => Err(ENOTEMPTY),
                _ => Ok((old, new)),
            }
        })();
        let (old, new) = match checked {
            Ok(paths) => paths,
            Err(e) => return e,
        };
        if old == new {
            return 0;
        }
        if self.find(&new).is_some() {
            self.remove(&new);
        }
        self.whiteouts.remove(&new);
        if let (Some(from), Some(to)) = (self.resolve_rw_host(&old), self.resolve_rw_host(&new)) {
            if from.exists() && fs::rename(&from, &to).is_err() {
                return EIO;
            }
        }
        let moved = |path: &String| {
            is_below(path, &old).then(|| format!("{new}{}", &path[old.len()..]))
        };
        fn rekey<V>(map: &mut std::collections::HashMap<String, V>, moved: &dyn Fn(&String) -> Option<String>) {
            let pairs: Vec<_> = map.keys().filter_map(|k| Some((k.clone(), moved(k)?))).collect();
            for (from, to) in pairs {
                if let Some(v) = map.remove(&from) {
                    map.insert(to, v);
                }
            }
        }
        rekey(&mut self.overlay_files, &moved);
        rekey(&mut self.modes, &moved);
        rekey(&mut self.mtimes, &moved);
        let dirs: Vec<_> = self.overlay_dirs.iter().filter_map(|k| Some((k.clone(), moved(k)?))).collect();
        for (from, to) in dirs {
            self.overlay_dirs.remove(&from);
            self.overlay_dirs.insert(to);
        }
        for f in self.fds.values_mut() {
            if let Some(path) = moved(&f.path) {
                f.path = path;
            }
        }
        0
    }

    // --- mode ----------------------------------------------------------------------------------

    /// `chmod(2)`.
    pub fn chmod(&mut self, raw: &str, mode: u32) -> i64 {
        match self.resolve(raw, true) {
            Ok(path) => {
                let key = self.normalize_path(&path);
                self.chmod_key(&key, mode)
            }
            Err(e) => e,
        }
    }

    /// `fchmod(2)`.
    pub fn fchmod(&mut self, fd: i32, mode: u32) -> i64 {
        match self.fds.get(&fd).map(|f| f.path.clone()) {
            Some(path) if Self::is_nameless(&path) => 0,
            Some(path) => self.chmod_key(&path, mode),
            None => EBADF,
        }
    }

    fn chmod_key(&mut self, key: &str, mode: u32) -> i64 {
        let Some(found) = self.find(key) else {
            return ENOENT;
        };
        if mount_of(key).read_only {
            return EROFS;
        }
        if self.attr_of(key, &found).uid != self.uid || matches!(found, Found::Row(..)) {
            return EPERM;
        }
        self.modes.insert(key.to_string(), mode & 0o7777);
        if let Found::Host(host, _) = found {
            use std::os::unix::fs::PermissionsExt;
            // The other half of the sandbox must stay able to open it.
            let _ = fs::set_permissions(host, fs::Permissions::from_mode(mode & 0o777 | 0o400));
        }
        0
    }
}
