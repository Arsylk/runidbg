//! `copy_from_user` and `copy_to_user`: guest memory as a system call sees it. A page that is not
//! mapped, or not with the needed permission, ends the copy.

use unicorn_engine::unicorn_const::Prot;

use super::syscall::EFAULT;
use crate::backend::BackendWithData;
use crate::memory::{MemoryManager, PAGE_SIZE};

/// How many of the `len` bytes at `addr` can be accessed with `need`, counted from the start.
///
/// Memory a host program mapped past the memory manager counts as mapped with all rights.
pub fn accessible<B, D>(
    uc: &mut B,
    get_mem: &mut impl FnMut(&mut D) -> &mut MemoryManager,
    addr: u64,
    len: usize,
    need: Prot,
) -> usize
where
    B: BackendWithData<D> + ?Sized,
{
    let end = addr.saturating_add(len as u64);
    let mut at = addr;
    while at < end {
        let region = get_mem(uc.get_data_mut()).region_at(at).map(|r| (r.perms.0, r.end));
        at = match region {
            Some((perms, end)) if perms & need.0 == need.0 => end,
            None if uc.mem_read(at, &mut [0u8]).is_ok() => (at | (PAGE_SIZE - 1)) + 1,
            _ => break,
        };
    }
    (at.min(end) - addr) as usize
}

/// Reads up to `len` bytes, less when the memory ends before.
pub fn read_prefix<B, D>(
    uc: &mut B,
    mut get_mem: impl FnMut(&mut D) -> &mut MemoryManager,
    addr: u64,
    len: usize,
) -> Result<Vec<u8>, i64>
where
    B: BackendWithData<D> + ?Sized,
{
    let n = accessible(uc, &mut get_mem, addr, len, Prot::READ);
    let mut buf = vec![0u8; n];
    if (n == 0 && len > 0) || (n > 0 && uc.mem_read(addr, &mut buf).is_err()) {
        return Err(EFAULT);
    }
    Ok(buf)
}

/// Reads `len` bytes or fails with `EFAULT`.
pub fn read_user<B, D>(
    uc: &mut B,
    get_mem: impl FnMut(&mut D) -> &mut MemoryManager,
    addr: u64,
    len: usize,
) -> Result<Vec<u8>, i64>
where
    B: BackendWithData<D> + ?Sized,
{
    read_prefix(uc, get_mem, addr, len).and_then(|b| if b.len() == len { Ok(b) } else { Err(EFAULT) })
}

/// Writes all of `data` or fails with `EFAULT`. Translated code in the way is dropped.
pub fn write_user<B, D>(
    uc: &mut B,
    mut get_mem: impl FnMut(&mut D) -> &mut MemoryManager,
    addr: u64,
    data: &[u8],
) -> Result<(), i64>
where
    B: BackendWithData<D> + ?Sized,
{
    let len = data.len() as u64;
    if accessible(uc, &mut get_mem, addr, data.len(), Prot::WRITE) < data.len() {
        return Err(EFAULT);
    }
    let exec = get_mem(uc.get_data_mut()).has_exec_overlap(addr, len);
    if len > 0 {
        uc.mem_write(addr, data).map_err(|_| EFAULT)?;
    }
    if exec {
        let _ = uc.flush_cache(addr, addr + len);
    }
    Ok(())
}

/// Reads a NUL-terminated string of at most `max` bytes: `EFAULT` when it runs into unmapped
/// memory, `too_long` when there is no NUL.
pub fn read_user_str<B, D>(
    uc: &mut B,
    mut get_mem: impl FnMut(&mut D) -> &mut MemoryManager,
    addr: u64,
    max: usize,
    too_long: i64,
) -> Result<Vec<u8>, i64>
where
    B: BackendWithData<D> + ?Sized,
{
    let mut left = accessible(uc, &mut get_mem, addr, max, Prot::READ);
    let whole = left == max;
    let (mut out, mut at) = (Vec::new(), addr);
    while left > 0 {
        let n = ((PAGE_SIZE - at % PAGE_SIZE) as usize).min(left);
        let mut buf = vec![0u8; n];
        uc.mem_read(at, &mut buf).map_err(|_| EFAULT)?;
        if let Some(nul) = buf.iter().position(|&b| b == 0) {
            out.extend_from_slice(&buf[..nul]);
            return Ok(out);
        }
        out.extend_from_slice(&buf);
        at += n as u64;
        left -= n;
    }
    Err(if whole { too_long } else { EFAULT })
}
