//! Guest memory of the Dynarmic backend.
//!
//! On Unix it is one reservation of host address space, which the JIT addresses as `base + address`.
//! With 4 KiB host pages the host's page protection is the guest's, less writing where translated
//! code lies, so that the MMU finds every access that needs a closer look. The JIT also has a page
//! table, for instructions that met such a page before, and for hosts with larger pages.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ffi::c_void;
use std::ptr;

use unicorn_engine::unicorn_const::Prot;

use crate::error::{EmuError, EmuResult};
use crate::memory::PAGE_SIZE;

/// All of Android's 39 bits of user space. Only address space is reserved.
#[cfg(unix)]
pub(super) const ARENA_BITS: usize = 39;
#[cfg(not(unix))]
pub(super) const ARENA_BITS: usize = 32;
const ARENA_PAGES: u64 = 1 << (ARENA_BITS - 12);

const PAGE: usize = PAGE_SIZE as usize;

const READ: u8 = 1;
const WRITE: u8 = 2;
const EXEC: u8 = 4;
const MAPPED: u8 = 8;
/// The JIT read code here: writes have to be noticed.
const CODE: u8 = 16;
/// The emulator wrote to the page while no guest code ran. The host lets everyone do so until
/// [`MemoryArena::seal`], as the next write often is to the same page.
const OPEN: u8 = 32;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Access {
    Read,
    Write,
    Execute,
}

#[cfg(unix)]
mod host {
    use std::ffi::{c_int, c_long, c_void};

    pub const NONE: c_int = 0;
    pub const READ: c_int = 1;
    pub const WRITE: c_int = 2;
    const MAP_PRIVATE: c_int = 0x02;
    const MAP_FIXED: c_int = 0x10;
    #[cfg(target_os = "linux")]
    const MAP_ANON: c_int = 0x20 | 0x4000; // and MAP_NORESERVE
    #[cfg(not(target_os = "linux"))]
    const MAP_ANON: c_int = 0x1000;
    #[cfg(target_os = "linux")]
    const SC_PAGESIZE: c_int = 30;
    #[cfg(not(target_os = "linux"))]
    const SC_PAGESIZE: c_int = 29;

    unsafe extern "C" {
        fn mmap(addr: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, off: i64) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> c_int;
        fn mprotect(addr: *mut c_void, len: usize, prot: c_int) -> c_int;
        fn sysconf(name: c_int) -> c_long;
    }

    pub fn page_size() -> u64 {
        unsafe { sysconf(SC_PAGESIZE) as u64 }
    }

    /// Address space without memory; at `at`, if given, in place of what is there.
    pub unsafe fn reserve(at: Option<*mut u8>, len: usize) -> Option<*mut u8> {
        let fixed = if at.is_some() { MAP_FIXED } else { 0 };
        let addr = at.map_or(std::ptr::null_mut(), |p| p.cast());
        let p = unsafe { mmap(addr, len, NONE, MAP_PRIVATE | MAP_ANON | fixed, -1, 0) };
        (p as usize != usize::MAX && !p.is_null()).then_some(p.cast())
    }

    pub unsafe fn release(at: *mut u8, len: usize) {
        unsafe { munmap(at.cast(), len) };
    }

    pub unsafe fn protect(at: *mut u8, len: usize, prot: c_int) -> bool {
        unsafe { mprotect(at.cast(), len, prot) == 0 }
    }
}

/// Page of an address outside the reservation.
type FarPage = (Box<[u8; PAGE]>, u8);

pub(super) struct MemoryArena {
    #[cfg(unix)]
    base: *mut u8,
    /// The host protects single guest pages.
    protects: bool,
    /// Per page of the reservation.
    flags: Box<[u8]>,
    /// Per page of the reservation: its memory, if the JIT may read and write there at will.
    page_table: Box<[*mut c_void]>,
    far: BTreeMap<u64, FarPage>,
    /// Blocks of 512 pages of the reservation with mapped ones, now or before.
    used: BTreeSet<u64>,
    /// Pages the JIT read code from, with a bit per instruction.
    code: HashMap<u64, Box<[u64; 16]>>,
    /// Pages whose translations are out of date.
    stale: Vec<u64>,
    /// Pages with [`OPEN`].
    open: Vec<u64>,
    guest_runs: bool,
}

fn flags_of(prot: Prot) -> u8 {
    let has = |p: Prot, f: u8| if prot.0 & p.0 != 0 { f } else { 0 };
    MAPPED | has(Prot::READ, READ) | has(Prot::WRITE, WRITE) | has(Prot::EXEC, EXEC)
}

fn pages(addr: u64, size: u64) -> std::ops::Range<u64> {
    if size == 0 {
        return 0..0;
    }
    addr >> 12..(addr.saturating_add(size - 1) >> 12) + 1
}

fn unmapped(addr: u64, size: usize) -> EmuError {
    EmuError::UnmappedMemory { addr, size }
}

impl MemoryArena {
    pub fn new() -> EmuResult<Self> {
        #[cfg(unix)]
        let base = unsafe { host::reserve(None, 1 << ARENA_BITS) }.ok_or_else(|| {
            EmuError::Backend("Dynarmic: cannot reserve 512 GiB of address space".to_string())
        })?;
        Ok(Self {
            #[cfg(unix)]
            base,
            #[cfg(unix)]
            protects: host::page_size() == PAGE_SIZE,
            #[cfg(not(unix))]
            protects: false,
            // Both stay untouched, so without memory, where the guest has none.
            flags: vec![0u8; ARENA_PAGES as usize].into_boxed_slice(),
            page_table: vec![ptr::null_mut(); ARENA_PAGES as usize].into_boxed_slice(),
            far: BTreeMap::new(),
            used: BTreeSet::new(),
            code: HashMap::new(),
            stale: Vec::new(),
            open: Vec::new(),
            guest_runs: false,
        })
    }

    pub fn page_table(&mut self) -> *mut *mut c_void {
        self.page_table.as_mut_ptr()
    }

    /// Where guest address 0 lies, if the JIT may access memory without asking.
    pub fn host_base(&self) -> Option<usize> {
        #[cfg(unix)]
        if self.protects {
            return Some(self.base as usize);
        }
        None
    }

    #[inline]
    fn flags(&self, page: u64) -> u8 {
        if page < ARENA_PAGES {
            self.flags[page as usize]
        } else {
            self.far.get(&page).map_or(0, |p| p.1)
        }
    }

    /// The memory of a mapped page.
    fn page_ptr(&self, page: u64) -> *mut u8 {
        #[cfg(unix)]
        if page < ARENA_PAGES {
            return unsafe { self.base.add(page as usize * PAGE) };
        }
        self.far.get(&page).map_or(ptr::null_mut(), |p| p.0.as_ptr().cast_mut())
    }

    pub fn prot(&self, addr: u64) -> Option<Prot> {
        let f = self.flags(addr >> 12);
        let has = |flag: u8, p: Prot| if f & flag != 0 { p.0 } else { 0 };
        (f & MAPPED != 0)
            .then(|| Prot(has(READ, Prot::READ) | has(WRITE, Prot::WRITE) | has(EXEC, Prot::EXEC)))
    }

    /// Whether the guest may access these bytes; otherwise the first address it may not.
    #[inline]
    pub fn access(&self, addr: u64, size: usize, access: Access) -> Result<(), u64> {
        let need = match access {
            Access::Read => READ,
            Access::Write => WRITE,
            Access::Execute => EXEC,
        };
        let Some(last) = addr.checked_add(size as u64 - 1) else { return Err(addr) };
        for page in addr >> 12..=last >> 12 {
            if self.flags(page) & need == 0 {
                return Err(addr.max(page << 12));
            }
        }
        Ok(())
    }

    /// The instruction at `addr`, for translation.
    pub fn fetch(&mut self, addr: u64) -> Option<u32> {
        let page = addr >> 12;
        let words = self.code.entry(page).or_insert_with(|| Box::new([0; 16]));
        words[(addr as usize & 0xFFF) >> 8] |= 1 << (addr >> 2 & 63);
        let flags = self.flags(page);
        if flags & EXEC == 0 {
            // Remembered above: a later mapping makes the translation stale.
            return None;
        }
        if flags & CODE == 0 {
            self.set_flags(page..page + 1, |f| f | CODE);
        }
        let mut raw = [0u8; 4];
        self.read_bytes(addr, &mut raw).ok()?;
        Some(u32::from_le_bytes(raw))
    }

    /// Called around every run of guest code: with it, the host's page protection has to be right.
    pub fn seal(&mut self, guest_runs: bool) {
        self.guest_runs = guest_runs;
        for page in std::mem::take(&mut self.open) {
            self.set_flags(page..page + 1, |f| f & !OPEN);
        }
    }

    /// Whether the JIT translated any of these bytes.
    pub fn is_translated(&self, addr: u64, size: usize) -> bool {
        (addr >> 2..=(addr + (size as u64 - 1)) >> 2).any(|word| {
            self.flags(word >> 10) & CODE != 0
                && self.code.get(&(word >> 10)).is_some_and(|w| w[(word >> 6 & 15) as usize] >> (word & 63) & 1 != 0)
        })
    }

    /// Calls `invalidate(start, length)` for the code that changed since the last call.
    #[inline]
    pub fn take_stale_code(&mut self, mut invalidate: impl FnMut(u64, u64)) {
        for page in self.stale.drain(..) {
            invalidate(page << 12, PAGE_SIZE);
        }
    }

    #[cfg(unix)]
    fn host_prot(flags: u8) -> std::ffi::c_int {
        if flags & OPEN != 0 {
            return host::READ | host::WRITE;
        }
        match flags & (READ | WRITE | CODE) {
            f if f & READ == 0 => host::NONE,
            f if f == READ | WRITE => host::READ | host::WRITE,
            _ => host::READ,
        }
    }

    /// Changes the flags of `pages`, and with them what the host and the JIT let through.
    fn set_flags(&mut self, pages: std::ops::Range<u64>, change: impl Fn(u8) -> u8) {
        #[cfg(unix)]
        let mut run: Option<(u64, std::ffi::c_int)> = None;
        #[cfg(unix)]
        let (base, protects) = (self.base, self.protects);
        #[cfg(unix)]
        let finish = |run: Option<(u64, std::ffi::c_int)>, end: u64| {
            if let Some((start, prot)) = run {
                let (at, len) = (start as usize * PAGE, (end - start) as usize * PAGE);
                unsafe { host::protect(base.add(at), len, prot) };
            }
        };
        for page in pages.clone() {
            let old = self.flags(page);
            let new = change(old);
            if page >= ARENA_PAGES {
                if let Some(p) = self.far.get_mut(&page) {
                    p.1 = new;
                }
                continue;
            }
            self.flags[page as usize] = new;
            let open = new & (READ | WRITE | CODE) == READ | WRITE;
            let entry = if open { self.page_ptr(page).cast() } else { ptr::null_mut() };
            if self.page_table[page as usize] != entry {
                self.page_table[page as usize] = entry;
            }
            #[cfg(unix)]
            if protects {
                let want = (Self::host_prot(new) != Self::host_prot(old)).then(|| Self::host_prot(new));
                if want != run.map(|r| r.1) {
                    finish(run, page);
                    run = want.map(|prot| (page, prot));
                }
            }
        }
        #[cfg(unix)]
        finish(run, pages.end.min(ARENA_PAGES));
    }

    /// The translations of `pages` no longer hold.
    fn forget_code(&mut self, pages: std::ops::Range<u64>) {
        if self.code.is_empty() {
            return;
        }
        if (self.code.len() as u64) < pages.end - pages.start {
            let hit: Vec<u64> = self.code.keys().copied().filter(|p| pages.contains(p)).collect();
            for page in hit {
                self.code.remove(&page);
                self.stale.push(page);
            }
        } else {
            for page in pages {
                if self.code.remove(&page).is_some() {
                    self.stale.push(page);
                }
            }
        }
    }

    /// Maps zeroed memory where none is yet, as `uc_mem_map`.
    pub fn map(&mut self, addr: u64, size: u64, prot: Prot) -> EmuResult<()> {
        let range = pages(addr, size);
        if range.clone().any(|p| self.flags(p) & MAPPED != 0) {
            return Err(unicorn_engine::uc_error::MAP.into());
        }
        self.forget_code(range.clone());
        #[cfg(unix)]
        if !self.protects {
            // Larger host pages: all of the range is open, the page table has the permissions.
            let host = host::page_size();
            let start = (range.start * PAGE_SIZE) & !(host - 1);
            let end = (range.end.min(ARENA_PAGES) * PAGE_SIZE).next_multiple_of(host);
            if start < end {
                let at = unsafe { self.base.add(start as usize) };
                if !unsafe { host::protect(at, (end - start) as usize, host::READ | host::WRITE) } {
                    return Err(EmuError::Backend(format!("Dynarmic: cannot map 0x{addr:x}")));
                }
            }
        }
        for page in range.clone() {
            if page >= ARENA_PAGES || cfg!(not(unix)) {
                self.far.entry(page).or_insert_with(|| (Box::new([0; PAGE]), 0));
            }
        }
        self.used.extend(range.start >> 9..=range.end.min(ARENA_PAGES).saturating_sub(1) >> 9);
        self.set_flags(range, |_| flags_of(prot));
        Ok(())
    }

    /// Everything mapped, in order: start, end and permissions.
    pub fn regions(&self) -> Vec<(u64, u64, Prot)> {
        let mut out: Vec<(u64, u64, Prot)> = Vec::new();
        let near = self.used.iter().flat_map(|b| b << 9..(b + 1) << 9);
        for page in near.chain(self.far.keys().copied()) {
            let start = page << 12;
            let Some(prot) = self.prot(start) else { continue };
            match out.last_mut() {
                Some(last) if last.1 == start && last.2 == prot => last.1 += PAGE_SIZE,
                _ => out.push((start, start + PAGE_SIZE, prot)),
            }
        }
        out
    }

    pub fn unmap(&mut self, addr: u64, size: u64) -> EmuResult<()> {
        let range = pages(addr, size);
        self.forget_code(range.clone());
        #[cfg(unix)]
        {
            let near = range.start..range.end.min(ARENA_PAGES);
            if near.start < near.end {
                let at = unsafe { self.base.add(near.start as usize * PAGE) };
                let len = (near.end - near.start) as usize * PAGE;
                if self.protects {
                    if unsafe { host::reserve(Some(at), len) }.is_none() {
                        return Err(EmuError::Backend(format!("Dynarmic: cannot unmap 0x{addr:x}")));
                    }
                } else {
                    for page in near.clone().filter(|p| self.flags(*p) & MAPPED != 0) {
                        unsafe { ptr::write_bytes(self.page_ptr(page), 0, PAGE) };
                    }
                }
                // Nothing to protect: `reserve` did.
                self.flags[near.start as usize..near.end as usize].fill(0);
                self.page_table[near.start as usize..near.end as usize].fill(ptr::null_mut());
            }
        }
        #[cfg(not(unix))]
        self.set_flags(range.clone(), |_| 0);
        let gone: Vec<u64> = self.far.range(range).map(|(p, _)| *p).collect();
        for page in gone {
            self.far.remove(&page);
        }
        Ok(())
    }

    pub fn protect(&mut self, addr: u64, size: u64, prot: Prot) -> EmuResult<()> {
        let range = pages(addr, size);
        if let Some(page) = range.clone().find(|p| self.flags(*p) & MAPPED == 0) {
            return Err(unmapped(page << 12, PAGE));
        }
        self.forget_code(range.clone());
        self.set_flags(range, |_| flags_of(prot));
        Ok(())
    }

    /// Runs `f` with each part of `addr..addr + len` that lies in one page: its memory and offset.
    #[inline]
    fn each_page(
        &self,
        addr: u64,
        len: usize,
        #[allow(unused)] write: bool,
        mut f: impl FnMut(*mut u8, std::ops::Range<usize>),
    ) -> EmuResult<()> {
        let mut done = 0;
        while done < len {
            let cur = addr.checked_add(done as u64).ok_or(unmapped(addr, len))?;
            let (page, off) = (cur >> 12, cur as usize & 0xFFF);
            let part = (PAGE - off).min(len - done);
            let flags = self.flags(page);
            if flags & MAPPED == 0 {
                return Err(unmapped(cur, part));
            }
            let at = self.page_ptr(page);
            // The host's protection is for the guest.
            #[cfg(unix)]
            let closed = {
                let need = if write { host::READ | host::WRITE } else { host::READ };
                let prot = Self::host_prot(flags);
                (self.protects && page < ARENA_PAGES && prot & need != need).then_some((prot, need))
            };
            #[cfg(unix)]
            if let Some((_, need)) = closed {
                unsafe { host::protect(at, PAGE, need) };
            }
            f(unsafe { at.add(off) }, done..done + part);
            #[cfg(unix)]
            if let Some((prot, _)) = closed {
                unsafe { host::protect(at, PAGE, prot) };
            }
            done += part;
        }
        Ok(())
    }

    /// Reads mapped memory, whatever its permissions.
    #[inline]
    pub fn read_bytes(&self, addr: u64, buf: &mut [u8]) -> EmuResult<()> {
        self.each_page(addr, buf.len(), false, |at, part| {
            let to = &mut buf[part];
            unsafe { ptr::copy_nonoverlapping(at, to.as_mut_ptr(), to.len()) };
        })
    }

    /// Writes mapped memory, whatever its permissions.
    #[inline]
    pub fn write_bytes(&mut self, addr: u64, data: &[u8]) -> EmuResult<()> {
        let range = pages(addr, data.len() as u64);
        for page in range {
            if self.flags(page) & CODE == 0 {
                continue;
            }
            let start = addr.max(page << 12);
            let end = (addr + data.len() as u64).min((page + 1) << 12);
            if self.is_translated(start, (end - start) as usize) {
                self.forget_code(page..page + 1);
                self.set_flags(page..page + 1, |f| f & !CODE);
            }
        }
        #[cfg(unix)]
        if self.protects && !self.guest_runs {
            for page in pages(addr, data.len() as u64).filter(|p| *p < ARENA_PAGES) {
                let flags = self.flags(page);
                if flags & MAPPED != 0 && Self::host_prot(flags) != host::READ | host::WRITE {
                    self.set_flags(page..page + 1, |f| f | OPEN);
                    self.open.push(page);
                }
            }
        }
        self.each_page(addr, data.len(), true, |at, part| {
            let from = &data[part];
            unsafe { ptr::copy_nonoverlapping(from.as_ptr(), at, from.len()) };
        })
    }
}

#[cfg(unix)]
impl Drop for MemoryArena {
    fn drop(&mut self) {
        unsafe { host::release(self.base, 1 << ARENA_BITS) };
    }
}
