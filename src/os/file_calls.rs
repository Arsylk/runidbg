//! System calls on paths and open files.

use crate::backend::BackendWithData;
use crate::memory::MemoryManager;
use crate::os::files::{FileStat, AT_EMPTY_PATH, AT_REMOVEDIR, AT_SYMLINK_NOFOLLOW, ENAMETOOLONG};
use crate::os::procfs;
use crate::os::syscall::*;
use crate::os::usermem::{read_prefix, read_user_str, write_user};
use crate::os::vfs::{VirtualFs, EINVAL, ENOENT};

pub const SYS_FCHMOD: u64 = 52;
pub const SYS_FCHMODAT: u64 = 53;
const AT_FDCWD: i32 = -100;

/// 128 bytes of `struct stat`.
pub fn encode_stat(s: &FileStat) -> [u8; 128] {
    let mut out = [0u8; 128];
    let mut put = |at: usize, bytes: &[u8]| out[at..at + bytes.len()].copy_from_slice(bytes);
    let (sec, nsec) = (s.mtime_ns / 1_000_000_000, s.mtime_ns % 1_000_000_000);
    put(0, &makedev(s.dev.0, s.dev.1).to_le_bytes());
    put(8, &s.ino.to_le_bytes());
    put(16, &s.mode.to_le_bytes());
    put(20, &s.nlink.to_le_bytes());
    put(24, &s.uid.to_le_bytes());
    put(28, &s.gid.to_le_bytes());
    put(32, &makedev(s.rdev.0, s.rdev.1).to_le_bytes());
    put(48, &s.size.to_le_bytes());
    put(56, &4096u32.to_le_bytes());
    put(64, &blocks(s).to_le_bytes());
    for at in [72, 88, 104] {
        put(at, &sec.to_le_bytes());
        put(at + 8, &nsec.to_le_bytes());
    }
    out
}

/// 256 bytes of `struct statx`, with the basic fields.
pub fn encode_statx(s: &FileStat) -> [u8; 256] {
    let mut out = [0u8; 256];
    let mut put = |at: usize, bytes: &[u8]| out[at..at + bytes.len()].copy_from_slice(bytes);
    put(0x00, &0x07ffu32.to_le_bytes());
    put(0x04, &4096u32.to_le_bytes());
    put(0x10, &s.nlink.to_le_bytes());
    put(0x14, &s.uid.to_le_bytes());
    put(0x18, &s.gid.to_le_bytes());
    put(0x1c, &(s.mode as u16).to_le_bytes());
    put(0x20, &s.ino.to_le_bytes());
    put(0x28, &s.size.to_le_bytes());
    put(0x30, &blocks(s).to_le_bytes());
    // atime, ctime and mtime; btime at 0x50 is not in the mask.
    for at in [0x40, 0x60, 0x70] {
        put(at, &(s.mtime_ns / 1_000_000_000).to_le_bytes());
        put(at + 8, &((s.mtime_ns % 1_000_000_000) as u32).to_le_bytes());
    }
    for (at, n) in [(0x80, s.rdev.0), (0x84, s.rdev.1), (0x88, s.dev.0), (0x8c, s.dev.1)] {
        put(at, &n.to_le_bytes());
    }
    out
}

/// Whole 4096-byte blocks in units of 512; files of the kernel use none.
fn blocks(s: &FileStat) -> u64 {
    if s.dev.0 == 0 { 0 } else { s.size.div_ceil(4096) * 8 }
}

fn encode_statfs(f: [u64; 7], id: u64) -> [u8; 120] {
    let [kind, blocks, free, avail, files, files_free, flags] = f;
    let mut out = [0u8; 120];
    let words = [kind, 4096, blocks, free, avail, files, files_free, id, 255, 4096, flags];
    for (slot, word) in out.chunks_exact_mut(8).zip(words) {
        slot.copy_from_slice(&word.to_le_bytes());
    }
    out
}

/// Answers a call on files, or returns `None` when `nr` is another call.
pub(crate) fn file_call<B, D, F>(uc: &mut B, nr: u64, args: [u64; 6], get_state: &mut F) -> Option<i64>
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (&mut MemoryManager, &mut VirtualFs),
{
    match nr {
        SYS_OPENAT | SYS_READLINKAT | SYS_NEWFSTATAT | SYS_STATX | SYS_FSTAT | SYS_STATFS | SYS_FSTATFS
        | SYS_MKDIRAT | SYS_UNLINKAT | SYS_RENAMEAT | SYS_RENAMEAT2 | SYS_GETDENTS64 | SYS_FACCESSAT
        | SYS_FACCESSAT2 | SYS_FCHMOD | SYS_FCHMODAT => {}
        SYS_READ | SYS_WRITE | SYS_PREAD64 | SYS_PWRITE64 => {
            let at = get_state(uc.get_data_mut()).1.mem_cursor(args[0] as i32)?;
            return Some(memory_file(uc, nr, args, at, get_state).unwrap_or_else(|e| e));
        }
        _ => return None,
    }
    Some(call(uc, nr, args, get_state).unwrap_or_else(|e| e))
}

fn call<B, D, F>(uc: &mut B, nr: u64, args: [u64; 6], get_state: &mut F) -> Result<i64, i64>
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (&mut MemoryManager, &mut VirtualFs),
{
    macro_rules! text {
        ($addr:expr) => {{
            let bytes = read_user_str(uc, |d| get_state(d).0, $addr, PATH_MAX, ENAMETOOLONG)?;
            String::from_utf8_lossy(&bytes).into_owned()
        }};
    }
    macro_rules! vfs {
        () => {
            get_state(uc.get_data_mut()).1
        };
    }
    macro_rules! put {
        ($addr:expr, $data:expr) => {
            write_user(uc, |d| get_state(d).0, $addr, $data)?
        };
    }
    let dirfd = args[0] as i32;
    let done = |result: i64| if result < 0 { Err(result) } else { Ok(result) };
    match nr {
        SYS_OPENAT => {
            let raw = text!(args[1]);
            let (mem, vfs) = get_state(uc.get_data_mut());
            let path = vfs.join_at(dirfd, &raw)?;
            done(vfs.open_with_mode(&path, args[2] as u32, args[3] as u32, mem))
        }
        SYS_READLINKAT => {
            if args[3] as i32 <= 0 {
                return Err(EINVAL);
            }
            let raw = text!(args[1]);
            let vfs = vfs!();
            let target = vfs.readlink(&vfs.join_at(dirfd, &raw)?)?;
            let len = target.len().min(args[3] as usize);
            put!(args[2], &target.as_bytes()[..len]);
            Ok(len as i64)
        }
        SYS_FSTAT => {
            let st = vfs!().fstat(dirfd)?;
            put!(args[1], &encode_stat(&st));
            Ok(0)
        }
        SYS_NEWFSTATAT | SYS_STATX => {
            let flags = if nr == SYS_STATX { args[2] } else { args[3] } as u32;
            let raw = text!(args[1]);
            let vfs = vfs!();
            let st = if !raw.is_empty() || flags & AT_EMPTY_PATH == 0 {
                vfs.stat(&vfs.join_at(dirfd, &raw)?, flags & AT_SYMLINK_NOFOLLOW == 0)?
            } else if dirfd == AT_FDCWD {
                vfs.stat("/", true)?
            } else {
                vfs.fstat(dirfd)?
            };
            if nr == SYS_STATX {
                put!(args[4], &encode_statx(&st));
            } else {
                put!(args[2], &encode_stat(&st));
            }
            Ok(0)
        }
        SYS_STATFS | SYS_FSTATFS => {
            let info = if nr == SYS_STATFS {
                let raw = text!(args[0]);
                let vfs = vfs!();
                vfs.statfs(&vfs.join_at(AT_FDCWD, &raw)?)?
            } else {
                vfs!().fstatfs(dirfd)?
            };
            put!(args[1], &encode_statfs(info, 0));
            Ok(0)
        }
        SYS_MKDIRAT | SYS_UNLINKAT | SYS_FCHMODAT => {
            let raw = text!(args[1]);
            let vfs = vfs!();
            let path = vfs.join_at(dirfd, &raw)?;
            let arg = args[2] as u32;
            done(match nr {
                SYS_MKDIRAT => vfs.mkdir_with_mode(&path, arg),
                SYS_FCHMODAT => vfs.chmod(&path, arg),
                _ if arg & !AT_REMOVEDIR != 0 => EINVAL,
                _ => vfs.unlink_at(&path, arg),
            })
        }
        SYS_FCHMOD => done(vfs!().fchmod(dirfd, args[1] as u32)),
        SYS_RENAMEAT | SYS_RENAMEAT2 => {
            let (old, new) = (text!(args[1]), text!(args[3]));
            let vfs = vfs!();
            let old = vfs.join_at(dirfd, &old)?;
            let new = vfs.join_at(args[2] as i32, &new)?;
            match if nr == SYS_RENAMEAT2 { args[4] } else { 0 } {
                0 => {}
                // RENAME_NOREPLACE
                1 if vfs.stat(&new, false) == Err(ENOENT) => {}
                1 => return Err(crate::os::vfs::EEXIST),
                _ => return Err(EINVAL),
            }
            done(vfs.rename(&old, &new))
        }
        SYS_GETDENTS64 => {
            let data = vfs!().read_getdents64(dirfd, (args[2] as usize).min(1 << 20))?;
            put!(args[1], &data);
            Ok(data.len() as i64)
        }
        _ => {
            let flags = if nr == SYS_FACCESSAT2 { args[3] as u32 } else { 0 };
            let raw = text!(args[1]);
            let (mem, vfs) = get_state(uc.get_data_mut());
            done(vfs.faccessat(dirfd, &raw, args[2] as u32, flags, mem))
        }
    }
}

/// Reading and writing `/proc/<pid>/mem`.
fn memory_file<B, D, F>(
    uc: &mut B,
    nr: u64,
    args: [u64; 6],
    cursor: u64,
    get_state: &mut F,
) -> Result<i64, i64>
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (&mut MemoryManager, &mut VirtualFs),
{
    let fd = args[0] as i32;
    let positioned = matches!(nr, SYS_PREAD64 | SYS_PWRITE64);
    let write = matches!(nr, SYS_WRITE | SYS_PWRITE64);
    let at = if positioned { args[3] } else { cursor };
    let len = (args[2] as usize).min(16 << 20);
    get_state(uc.get_data_mut()).1.check_access_mode(fd, write)?;
    let done = if write {
        let data = read_prefix(uc, |d| get_state(d).0, args[1], len)?;
        procfs::mem_write(uc, at, &data)
    } else {
        let data = procfs::mem_read(uc, at, len)?;
        write_user(uc, |d| get_state(d).0, args[1], &data)?;
        data.len() as i64
    };
    if done < 0 {
        return Err(done);
    }
    if !positioned {
        get_state(uc.get_data_mut()).1.advance_mem_cursor(fd, done as u64);
    }
    Ok(done)
}
