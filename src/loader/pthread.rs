//! Guest threads as bionic lays them out: one mapping with guard, stack and TLS block, and a
//! `pthread_t` that points to the `pthread_internal_t` in the TLS block.

use unicorn_engine::unicorn_const::Prot;
use unicorn_engine::RegisterARM64;

use crate::backend::CpuBackend;
use crate::cpu::{TLS_SIZE, TLS_SLOT_ERRNO, TLS_SLOT_SELF, TLS_SLOT_THREAD_ID};
use crate::memory::{align_up, read_guest_u64, MemoryManager, PAGE_SIZE};
use crate::os::vfs::VirtualFs;

/// Offset of `pthread_internal_t` in a TLS block (see `CpuContext::init_tls`).
const PTHREAD_INTERNAL: u64 = 0x1000;
/// `pthread_t` of the main thread.
pub(crate) const MAIN: u64 = crate::cpu::TLS_BASE + PTHREAD_INTERNAL;
/// Offsets in `pthread_internal_t`.
pub(crate) const PTHREAD_TID: u64 = 0x10;
pub(crate) const PTHREAD_ATTR: u64 = 0x18;
/// `PTHREAD_ATTR_FLAG_DETACHED`.
pub(crate) const FLAG_DETACHED: u32 = 1;

/// `pthread_attr_*`: which field of `pthread_attr_t` a function reads or writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PthreadAttrOp {
    Init,
    Destroy,
    GetStack,
    SetStack,
    GetStackSize,
    SetStackSize,
    GetGuardSize,
    SetGuardSize,
    GetDetachState,
    SetDetachState,
}

/// A thread `pthread_create` made.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PendingThread {
    pub start: u64,
    pub arg: u64,
    pub tid: u32,
}

/// What `pthread_attr_init` sets: `{ flags, stack_base, stack_size, guard_size, policy, priority }`,
/// with a stack of 1 MiB less the 32 KiB bionic takes for signals.
pub(crate) const ATTR_DEFAULT: [u8; 56] = {
    let mut a = [0u8; 56];
    let (stack, guard) = (((1u64 << 20) - (32 << 10)).to_le_bytes(), PAGE_SIZE.to_le_bytes());
    let mut i = 0;
    while i < 8 {
        a[16 + i] = stack[i];
        a[24 + i] = guard[i];
        i += 1;
    }
    a
};

/// Base of the TLS block of thread `handle`.
pub(crate) fn tls_of(handle: u64) -> u64 {
    handle - PTHREAD_INTERNAL
}

/// `pthread_self()`: slot 1 of the TLS block.
pub(crate) fn current<B: CpuBackend + ?Sized>(uc: &B) -> u64 {
    let tls = uc.reg_read(RegisterARM64::TPIDR_EL0).unwrap_or(0);
    read_guest_u64(uc, tls + TLS_SLOT_THREAD_ID * 8)
}

/// Writes the ids of the main thread into its `pthread_internal_t`.
pub(crate) fn name_main_thread<B: CpuBackend + ?Sized>(uc: &mut B, pid: u32) {
    let _ = uc.mem_write(MAIN + PTHREAD_TID, &[pid.to_le_bytes(), pid.to_le_bytes()].concat());
}

/// The thread id behind a `pthread_t`, if it is a live thread.
pub(crate) fn tid_of<B: CpuBackend + ?Sized>(uc: &B, vfs: &VirtualFs, handle: u64) -> Option<u32> {
    if handle == MAIN {
        return Some(vfs.pid);
    }
    let mut tid = [0u8; 4];
    uc.mem_read(handle.checked_add(PTHREAD_TID)?, &mut tid).ok()?;
    let tid = u32::from_le_bytes(tid);
    (tid != 0 && vfs.is_own_thread(tid)).then_some(tid)
}

/// Maps stack and TLS of thread `tid` and fills its `pthread_internal_t`. Returns its `pthread_t`.
pub(crate) fn create<B: CpuBackend + ?Sized>(
    uc: &mut B,
    mem: &mut MemoryManager,
    (pid, tid): (u32, u32),
    attr: &[u8; 56],
) -> Option<u64> {
    let word = |i: usize| u64::from_le_bytes(attr[i..i + 8].try_into().unwrap());
    let guard = align_up(word(24), PAGE_SIZE).clamp(PAGE_SIZE, 1 << 20);
    let stack = align_up(word(16).clamp(16 << 10, 64 << 20), PAGE_SIZE);
    let size = guard + stack + TLS_SIZE;
    let mut base = crate::loader::layout::THREAD_BASE;
    while let Some(r) = mem.regions().find(|r| r.start < base + size && r.end > base) {
        base = r.end;
    }
    let rw = Prot::READ | Prot::WRITE;
    mem.map_labeled(uc, base, size, rw, format!("[anon:stack_and_tls:{tid}]"), 0).ok()?;
    mem.mprotect(uc, base, guard, Prot::NONE).ok()?;
    let handle = base + guard + stack + PTHREAD_INTERNAL;
    let mut attr = *attr;
    if word(8) == 0 {
        attr[8..16].copy_from_slice(&(base + guard).to_le_bytes());
        attr[16..24].copy_from_slice(&stack.to_le_bytes());
    }
    uc.mem_write(handle + PTHREAD_TID, &tid.to_le_bytes()).ok()?;
    uc.mem_write(handle + PTHREAD_TID + 4, &pid.to_le_bytes()).ok()?;
    uc.mem_write(handle + PTHREAD_ATTR, &attr).ok()?;
    Some(handle)
}

/// Unmaps the stack and TLS of thread `handle`.
pub(crate) fn release<B: CpuBackend + ?Sized>(uc: &mut B, mem: &mut MemoryManager, handle: u64) {
    let Some(label) = mem.region_at(handle).map(|r| r.internal_label().to_string()) else {
        return;
    };
    if !label.starts_with("[anon:stack_and_tls:") || label.ends_with(":main]") {
        return;
    }
    let ends = mem.regions().filter(|r| r.internal_label() == label).fold(None, |acc, r| {
        let (s, e) = acc.unwrap_or((r.start, r.end));
        Some((r.start.min(s), r.end.max(e)))
    });
    if let Some((start, end)) = ends {
        let _ = mem.munmap(uc, start, end - start);
    }
}

/// Gives thread `handle` a copy of the TLS block at `from_tls` (static TLS, stack guard) with its
/// own `pthread_internal_t`. Returns the top of its stack.
pub(crate) fn activate<B: CpuBackend + ?Sized>(uc: &mut B, handle: u64, from_tls: u64) -> u64 {
    let tls = tls_of(handle);
    let mut own = [0u8; 0x400];
    let _ = uc.mem_read(handle, &mut own);
    let mut block = vec![0u8; TLS_SIZE as usize];
    if uc.mem_read(from_tls, &mut block).is_ok() {
        block[PTHREAD_INTERNAL as usize..][..own.len()].copy_from_slice(&own);
        let _ = uc.mem_write(tls, &block);
    }
    let _ = uc.mem_write(tls + TLS_SLOT_SELF * 8, &tls.to_le_bytes());
    let _ = uc.mem_write(tls + TLS_SLOT_THREAD_ID * 8, &handle.to_le_bytes());
    // Per-thread errno slot at tls + 0x2000 (mirrors CpuContext::init_tls).
    let errno_addr = tls + 0x2000;
    let _ = uc.mem_write(tls + TLS_SLOT_ERRNO * 8, &errno_addr.to_le_bytes());
    let _ = uc.mem_write(errno_addr, &0u32.to_le_bytes());
    let word = |i: usize| {
        let at = PTHREAD_ATTR as usize + i;
        u64::from_le_bytes(own[at..at + 8].try_into().unwrap())
    };
    (word(8) + word(16) - 0x100) & !0xf
}

/// The attributes `pthread_getattr_np` gives for thread `handle`.
pub(crate) fn attr_of<B: CpuBackend + ?Sized>(
    uc: &B,
    mem: &MemoryManager,
    vfs: &VirtualFs,
    handle: u64,
    tid: u32,
) -> [u8; 56] {
    let mut attr = ATTR_DEFAULT;
    if tid != vfs.pid {
        let _ = uc.mem_read(handle + PTHREAD_ATTR, &mut attr);
        return attr;
    }
    // bionic: the size is the soft limit, the end that of [stack] in maps.
    let limit = vfs.rlimit(crate::os::process::RLIMIT_STACK).map_or(u64::MAX, |l| l.0);
    let size = if limit == u64::MAX { 8 << 20 } else { limit };
    let top = mem
        .regions()
        .find(|r| r.internal_label() == "[stack]")
        .map_or(crate::cpu::STACK_BASE + crate::cpu::STACK_SIZE, |r| r.end);
    attr[8..16].copy_from_slice(&(top - size).to_le_bytes());
    attr[16..24].copy_from_slice(&size.to_le_bytes());
    attr[24..32].copy_from_slice(&0u64.to_le_bytes());
    attr
}

/// `pthread_attr_*`. All of them return 0 or an errno.
pub(crate) fn attr_call<B: CpuBackend + ?Sized>(
    uc: &mut B,
    op: PthreadAttrOp,
    [attr, a, b]: [u64; 3],
) -> u64 {
    use PthreadAttrOp as Op;
    const STACK_BASE: u64 = 8;
    const STACK_SIZE: u64 = 16;
    const GUARD_SIZE: u64 = 24;
    const MIN_STACK: u64 = 16384;
    let get = |uc: &mut B, field: u64, out: u64| {
        let v = read_guest_u64(uc, attr + field);
        uc.mem_write(out, &v.to_le_bytes())
    };
    let done = match op {
        Op::Init => uc.mem_write(attr, &ATTR_DEFAULT),
        Op::Destroy => uc.mem_write(attr, &[0x42; 56]), // As bionic does.
        Op::GetStack => get(uc, STACK_BASE, a).and_then(|()| get(uc, STACK_SIZE, b)),
        Op::GetStackSize => get(uc, STACK_SIZE, a),
        Op::GetGuardSize => get(uc, GUARD_SIZE, a),
        Op::SetStack if b < MIN_STACK || b % PAGE_SIZE != 0 || a % PAGE_SIZE != 0 => return 22,
        Op::SetStack => {
            uc.mem_write(attr + STACK_BASE, &[a.to_le_bytes(), b.to_le_bytes()].concat())
        }
        Op::SetStackSize if a < MIN_STACK => return 22,
        Op::SetStackSize => uc.mem_write(attr + STACK_SIZE, &a.to_le_bytes()),
        Op::SetGuardSize => uc.mem_write(attr + GUARD_SIZE, &a.to_le_bytes()),
        Op::GetDetachState | Op::SetDetachState => {
            let mut flags = [0u8; 4];
            let _ = uc.mem_read(attr, &mut flags);
            let flags = u32::from_le_bytes(flags);
            match (op, a as i32) {
                (Op::GetDetachState, _) => uc.mem_write(a, &(flags & FLAG_DETACHED).to_le_bytes()),
                (_, state @ (0 | 1)) => {
                    uc.mem_write(attr, &(flags & !FLAG_DETACHED | state as u32).to_le_bytes())
                }
                _ => return 22,
            }
        }
    };
    if done.is_ok() { 0 } else { 14 }
}
