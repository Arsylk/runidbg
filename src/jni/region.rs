//! Session-scoped guest memory region registry backing host-owned and native-created
//! `DirectByteBuffer` instances across the `dexrs` ↔ `runidbg` bridge.
//!
//! VM-owned regions are allocated from [`BRIDGE_REGION_BASE`] (non-`MAP_SHARED`, separate from
//! guest `[heap]` and `[host-scratch]`), so they never perturb guest heap layout, migrate cleanly
//! on `Auto` Dynarmic→Unicorn handover, and roll back via COW on `fork()`.
//!
//! Native→Java synchronization uses eager Rust-side 4 KiB-page 64-bit hash diffing (`collect_dirty_pages`),
//! transferring only modified spans into a shared binary slab file.

use std::collections::BTreeMap;
use std::time::Instant;

use unicorn_engine::unicorn_const::Prot;

use crate::backend::CpuBackend;
use crate::error::{EmuError, EmuResult};
use crate::loader::layout::{BRIDGE_REGION_BASE, BRIDGE_REGION_SIZE};
use crate::memory::{align_down, align_up, MemoryManager, PAGE_SIZE};

pub const MAX_BRIDGE_REGIONS: usize = 256;
pub const NATIVE_REGION_ID_BASE: u32 = 0x8000_0000;
const CHUNK_SIZE: usize = PAGE_SIZE as usize;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegionOwner {
    Vm,
    Native,
}

impl RegionOwner {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Vm => "vm",
            Self::Native => "native",
        }
    }
}

#[derive(Debug, Clone)]
pub struct GuestRegion {
    pub id: u32,
    pub addr: u64,
    pub mapped_len: u64,
    pub len: usize,
    pub owner: RegionOwner,
    pub read_only: bool,
    pub page_hashes: Vec<u64>,
    pub detached: bool,
}

#[derive(Debug, Clone)]
pub struct NativeRegionBind {
    pub id: u32,
    pub owner: RegionOwner,
    pub offset: usize,
    pub len: usize,
    pub is_new: bool,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct RegionDelta {
    pub id: u32,
    pub detached: bool,
    pub spans: Vec<(usize, Vec<u8>)>,
}

#[derive(Debug, Clone)]
pub struct RegionRegistry {
    regions: BTreeMap<u32, GuestRegion>,
    next_vm_cursor: u64,
    next_native_id: u32,
    pub total_scan_ns: u64,
}

impl Default for RegionRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl RegionRegistry {
    pub fn new() -> Self {
        Self {
            regions: BTreeMap::new(),
            next_vm_cursor: BRIDGE_REGION_BASE,
            next_native_id: NATIVE_REGION_ID_BASE,
            total_scan_ns: 0,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.regions.is_empty()
    }

    pub fn get(&self, id: u32) -> Option<&GuestRegion> {
        self.regions.get(&id)
    }

    pub fn region_addr(&self, id: u32) -> Option<(u64, usize)> {
        let reg = self.regions.get(&id)?;
        (!reg.detached).then_some((reg.addr, reg.len))
    }

    /// Allocates and maps a VM-owned region inside [`BRIDGE_REGION_BASE`], or returns the
    /// existing address if `id` is already bound (idempotent).
    pub fn bind_vm_region<B: CpuBackend + ?Sized>(
        &mut self,
        uc: &mut B,
        mem: &mut MemoryManager,
        id: u32,
        len: usize,
        read_only: bool,
        initial: &[u8],
    ) -> EmuResult<u64> {
        if let Some(existing) = self.regions.get(&id) {
            let addr = existing.addr;
            if !initial.is_empty() && initial.len() <= existing.len {
                self.write_region(uc, mem, id, 0, initial)?;
            }
            return Ok(addr);
        }
        if self.regions.len() >= MAX_BRIDGE_REGIONS {
            return Err(EmuError::Backend(format!(
                "bridge region limit ({MAX_BRIDGE_REGIONS}) exceeded"
            )));
        }
        let mapped_len = align_up(len.max(1) as u64, PAGE_SIZE);
        let limit = BRIDGE_REGION_BASE + BRIDGE_REGION_SIZE;
        let end = self
            .next_vm_cursor
            .checked_add(mapped_len)
            .filter(|&e| e <= limit)
            .ok_or_else(|| EmuError::OutOfMemory {
                requested: mapped_len,
                available: limit.saturating_sub(self.next_vm_cursor),
            })?;
        let addr = self.next_vm_cursor;
        mem.map_labeled(
            uc,
            addr,
            mapped_len,
            Prot::READ | Prot::WRITE,
            "[anon:dexrs-bridge]",
            0,
        )?;
        self.next_vm_cursor = end;

        let mut init_full = vec![0u8; len];
        let copy_len = initial.len().min(len);
        if copy_len > 0 {
            init_full[..copy_len].copy_from_slice(&initial[..copy_len]);
            uc.mem_write(addr, &init_full[..copy_len])?;
        }
        let page_hashes = compute_chunk_hashes(&init_full);
        self.regions.insert(
            id,
            GuestRegion {
                id,
                addr,
                mapped_len,
                len,
                owner: RegionOwner::Vm,
                read_only,
                page_hashes,
                detached: false,
            },
        );
        Ok(addr)
    }

    /// Writes `bytes` at `offset` inside an existing bound region and refreshes hashes for all
    /// touched 4 KiB chunks so the host write is not echoed back as a native mutation.
    pub fn write_region<B: CpuBackend + ?Sized>(
        &mut self,
        uc: &mut B,
        mem: &MemoryManager,
        id: u32,
        offset: usize,
        bytes: &[u8],
    ) -> EmuResult<()> {
        let Some(reg) = self.regions.get_mut(&id) else {
            return Err(EmuError::Backend(format!("unknown bridge region {id}")));
        };
        if reg.detached {
            return Err(EmuError::Backend(format!("bridge region {id} is detached")));
        }
        let Some(end) = offset.checked_add(bytes.len()).filter(|&e| e <= reg.len) else {
            return Err(EmuError::Backend(format!(
                "bridge region {id} write out of bounds ({offset}+{} > {})",
                bytes.len(),
                reg.len
            )));
        };
        if bytes.is_empty() {
            return Ok(());
        }
        if !is_range_mapped(mem, reg.addr, reg.len) {
            reg.detached = true;
            return Err(EmuError::UnmappedMemory {
                addr: reg.addr + offset as u64,
                size: bytes.len(),
            });
        }
        uc.mem_write(reg.addr + offset as u64, bytes)?;
        let first_chunk = offset / CHUNK_SIZE;
        let last_chunk = (end - 1) / CHUNK_SIZE;
        let mut chunk_buf = [0u8; CHUNK_SIZE];
        for idx in first_chunk..=last_chunk {
            let c_off = idx * CHUNK_SIZE;
            let c_len = (reg.len - c_off).min(CHUNK_SIZE);
            uc.mem_read(reg.addr + c_off as u64, &mut chunk_buf[..c_len])?;
            if let Some(slot) = reg.page_hashes.get_mut(idx) {
                *slot = fast_hash64(&chunk_buf[..c_len]);
            }
        }
        Ok(())
    }

    /// Resolves a native `NewDirectByteBuffer(addr, len)` to an existing live region if its
    /// range lies inside one, or registers a new `Native` region snapshot.
    pub fn bind_or_lookup_native_region<B: CpuBackend + ?Sized>(
        &mut self,
        uc: &B,
        mem: &MemoryManager,
        addr: u64,
        len: usize,
    ) -> EmuResult<NativeRegionBind> {
        let req_end = addr.checked_add(len as u64).ok_or_else(|| {
            EmuError::Backend("native direct buffer address overflow".to_string())
        })?;
        for reg in self.regions.values() {
            if reg.detached {
                continue;
            }
            let reg_end = reg.addr.saturating_add(reg.len as u64);
            if addr >= reg.addr && req_end <= reg_end {
                return Ok(NativeRegionBind {
                    id: reg.id,
                    owner: reg.owner,
                    offset: (addr - reg.addr) as usize,
                    len,
                    is_new: false,
                    bytes: Vec::new(),
                });
            }
        }
        if self.regions.len() >= MAX_BRIDGE_REGIONS {
            return Err(EmuError::Backend(format!(
                "bridge region limit ({MAX_BRIDGE_REGIONS}) exceeded"
            )));
        }
        if len > 0 && !is_range_mapped(mem, addr, len) {
            return Err(EmuError::UnmappedMemory { addr, size: len });
        }
        let mut bytes = vec![0u8; len];
        if len > 0 {
            uc.mem_read(addr, &mut bytes)?;
        }
        let id = self.next_native_id;
        self.next_native_id = self.next_native_id.wrapping_add(1).max(NATIVE_REGION_ID_BASE);
        let page_hashes = compute_chunk_hashes(&bytes);
        self.regions.insert(
            id,
            GuestRegion {
                id,
                addr,
                mapped_len: 0,
                len,
                owner: RegionOwner::Native,
                read_only: false,
                page_hashes,
                detached: false,
            },
        );
        Ok(NativeRegionBind {
            id,
            owner: RegionOwner::Native,
            offset: 0,
            len,
            is_new: true,
            bytes,
        })
    }

    /// Scans all writable live regions in deterministic `id` order using per-4 KiB-page 64-bit
    /// hashes, coalescing adjacent changed chunks into contiguous spans.
    pub fn collect_dirty_pages<B: CpuBackend + ?Sized>(
        &mut self,
        uc: &B,
        mem: &MemoryManager,
    ) -> Vec<RegionDelta> {
        if self.regions.is_empty() {
            return Vec::new();
        }
        let started = Instant::now();
        let mut out = Vec::new();
        let mut chunk_buf = [0u8; CHUNK_SIZE];
        for (&id, reg) in &mut self.regions {
            if reg.read_only || reg.detached || reg.len == 0 {
                continue;
            }
            if !is_range_mapped(mem, reg.addr, reg.len) {
                reg.detached = true;
                out.push(RegionDelta {
                    id,
                    detached: true,
                    spans: Vec::new(),
                });
                continue;
            }
            let mut spans: Vec<(usize, Vec<u8>)> = Vec::new();
            let chunks = reg.len.div_ceil(CHUNK_SIZE);
            for idx in 0..chunks {
                let c_off = idx * CHUNK_SIZE;
                let c_len = (reg.len - c_off).min(CHUNK_SIZE);
                if uc.mem_read(reg.addr + c_off as u64, &mut chunk_buf[..c_len]).is_err() {
                    reg.detached = true;
                    spans.clear();
                    out.push(RegionDelta {
                        id,
                        detached: true,
                        spans: Vec::new(),
                    });
                    break;
                }
                let h = fast_hash64(&chunk_buf[..c_len]);
                let changed = reg.page_hashes.get(idx).copied() != Some(h);
                if changed {
                    if let Some(slot) = reg.page_hashes.get_mut(idx) {
                        *slot = h;
                    }
                    if let Some((last_off, last_bytes)) = spans.last_mut() {
                        if *last_off + last_bytes.len() == c_off {
                            last_bytes.extend_from_slice(&chunk_buf[..c_len]);
                            continue;
                        }
                    }
                    spans.push((c_off, chunk_buf[..c_len].to_vec()));
                }
            }
            if !reg.detached && !spans.is_empty() {
                out.push(RegionDelta {
                    id,
                    detached: false,
                    spans,
                });
            }
        }
        self.total_scan_ns = self
            .total_scan_ns
            .saturating_add(started.elapsed().as_nanos() as u64);
        out
    }

    /// Unmaps all VM-owned regions inside [`BRIDGE_REGION_BASE`] and resets registry state
    /// (called on `dex.reloadStage2()`).
    pub fn reset_vm_regions<B: CpuBackend + ?Sized>(
        &mut self,
        uc: &mut B,
        mem: &mut MemoryManager,
    ) {
        for reg in self.regions.values() {
            if reg.owner == RegionOwner::Vm && reg.mapped_len > 0 {
                let _ = mem.munmap(uc, reg.addr, reg.mapped_len);
            }
        }
        self.regions.clear();
        self.next_vm_cursor = BRIDGE_REGION_BASE;
        self.next_native_id = NATIVE_REGION_ID_BASE;
    }
}

fn is_range_mapped(mem: &MemoryManager, addr: u64, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    let Some(end) = addr.checked_add((len - 1) as u64) else {
        return false;
    };
    let mut page = align_down(addr, PAGE_SIZE);
    let last_page = align_down(end, PAGE_SIZE);
    while page <= last_page {
        if !mem.is_page_mapped(page) {
            return false;
        }
        match page.checked_add(PAGE_SIZE) {
            Some(next) => page = next,
            None => return false,
        }
    }
    true
}

fn compute_chunk_hashes(bytes: &[u8]) -> Vec<u64> {
    if bytes.is_empty() {
        return Vec::new();
    }
    bytes.chunks(CHUNK_SIZE).map(fast_hash64).collect()
}

/// Fast non-cryptographic 64-bit hash (8-byte word mixing + FNV-1a tail) for 4 KiB page diffs.
#[inline]
fn fast_hash64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ (bytes.len() as u64);
    let mut iter = bytes.chunks_exact(8);
    for word in &mut iter {
        let w = u64::from_le_bytes([
            word[0], word[1], word[2], word[3], word[4], word[5], word[6], word[7],
        ]);
        h = (h ^ w).wrapping_mul(0x0000_0100_0000_01b3);
        h ^= h >> 29;
    }
    for &b in iter.remainder() {
        h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{BackendKind, BackendWithData};
    use crate::emulator::AndroidEmulator;

    fn run_region_roundtrip(backend: BackendKind) {
        let mut emu = AndroidEmulator::builder()
            .package_name("com.example.test")
            .backend(backend)
            .build()
            .unwrap();
        let cpu = emu.cpu_mut();
        let mut mem = std::mem::replace(&mut cpu.get_data_mut().mem, MemoryManager::new(0, 0));
        let mut reg = RegionRegistry::new();
        let addr = reg
            .bind_vm_region(cpu, &mut mem, 1, 8192, false, b"hello")
            .unwrap();
        assert!(reg.collect_dirty_pages(cpu, &mem).is_empty());

        cpu.mem_write(addr + 5000, b"world").unwrap();
        let deltas = reg.collect_dirty_pages(cpu, &mem);
        assert_eq!(deltas.len(), 1);
        assert_eq!(deltas[0].id, 1);
        assert!(!deltas[0].detached);
        assert_eq!(deltas[0].spans.len(), 1);
        assert_eq!(deltas[0].spans[0].0, CHUNK_SIZE);
        assert_eq!(
            &deltas[0].spans[0].1[5000 - CHUNK_SIZE..5005 - CHUNK_SIZE],
            b"world"
        );
        assert!(reg.collect_dirty_pages(cpu, &mem).is_empty());

        // Sub-range NewDirectByteBuffer aliases the VM region.
        let aliased = reg
            .bind_or_lookup_native_region(cpu, &mem, addr + 64, 128)
            .unwrap();
        assert_eq!(aliased.id, 1);
        assert!(!aliased.is_new);
        assert_eq!(aliased.offset, 64);

        cpu.get_data_mut().mem = mem;

        // Auto handover must preserve [anon:dexrs-bridge] bytes and dirty tracking.
        if backend == BackendKind::Auto {
            emu.cpu_mut().mem_write(addr + 12, b"handover").unwrap();
            assert!(emu.use_unicorn().unwrap());
            let cpu = emu.cpu_mut();
            let mut buf = [0u8; 8];
            cpu.mem_read(addr + 12, &mut buf).unwrap();
            assert_eq!(&buf, b"handover");
            let mem = std::mem::replace(&mut cpu.get_data_mut().mem, MemoryManager::new(0, 0));
            let deltas = reg.collect_dirty_pages(cpu, &mem);
            assert_eq!(deltas.len(), 1);
            assert_eq!(deltas[0].id, 1);
            assert_eq!(&deltas[0].spans[0].1[12..20], b"handover");
            cpu.get_data_mut().mem = mem;
        }

        // Reset unmaps VM pages.
        let cpu = emu.cpu_mut();
        let mut mem = std::mem::replace(&mut cpu.get_data_mut().mem, MemoryManager::new(0, 0));
        reg.reset_vm_regions(cpu, &mut mem);
        assert!(!mem.is_page_mapped(addr));
        cpu.get_data_mut().mem = mem;

        assert!(addr >= BRIDGE_REGION_BASE);
    }

    #[test]
    fn region_registry_roundtrip_unicorn() {
        run_region_roundtrip(BackendKind::Unicorn);
    }

    #[cfg(feature = "dynarmic")]
    #[test]
    fn region_registry_roundtrip_dynarmic_and_auto() {
        run_region_roundtrip(BackendKind::Dynarmic);
        run_region_roundtrip(BackendKind::Auto);
    }
}
