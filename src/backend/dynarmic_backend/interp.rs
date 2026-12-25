//! The instructions Dynarmic has no translation for, one at a time.

use std::collections::HashMap;

use dynarmic::a64::Dynarmic;
use unicorn_engine::unicorn_const::{Arch, HookType, MemType, Mode, Prot};
use unicorn_engine::{RegisterARM64, Unicorn};

use super::arena::{Access, MemoryArena};
use super::{memory_fault, DynarmicCb};
use crate::backend::{q_reg_from_index, RunStopReason, GPR_REGS};
use crate::cpu::ENABLE_NEON_INSNS;
use crate::error::EmuResult;
use crate::memory::PAGE_SIZE;

type Jit = Dynarmic<'static, DynarmicCb>;

/// Registers of QEMU's `max` CPU (`target/arm/cpu64.c`) that Dynarmic answers itself.
pub(super) const CTR_EL0: u32 = 0x8444_C004;
pub(super) const DCZID_EL0: u32 = 4;

/// The LSE atomics of ARMv8.1, and `LDAPR`. `None`: not one of them, or not aligned.
pub(super) fn atomic(
    insn: u32,
    pc: u64,
    jit: &mut Jit,
    arena: &mut MemoryArena,
) -> Option<Result<(), RunStopReason>> {
    let (rs, rn, rt) = (insn >> 16 & 31, insn >> 5 & 31, insn & 31);
    let size = 1usize << (insn >> 30);
    let get = |jit: &Jit, r: u32| if r == 31 { 0 } else { jit.get_reg(r as usize) };
    let addr = if rn == 31 { jit.get_sp() } else { jit.get_reg(rn as usize) };
    let mask = |v: u64, size: usize| if size == 8 { v } else { v & ((1 << (size * 8)) - 1) };

    let is_pair = insn & 0xBFA0_7C00 == 0x0820_7C00;
    let is_cas = insn & 0x3FA0_7C00 == 0x08A0_7C00;
    let is_op = insn & 0x3F20_0C00 == 0x3820_0000;
    let is_load = insn & 0x3FFF_FC00 == 0x38BF_C000;
    if !(is_pair || is_cas || is_op) {
        return None;
    }
    let width = if is_pair { 8usize << (insn >> 30 & 1) } else { size };
    let allocated = if is_op { insn >> 12 & 15 <= 8 || is_load } else { !is_pair || (rs | rt) & 1 == 0 };
    if addr & (width as u64 - 1) != 0 || !allocated {
        return None;
    }

    let mut raw = [0u8; 16];
    if let Err(at) = arena.access(addr, width, Access::Read) {
        return Some(Err(memory_fault(arena, pc, at, Access::Read)));
    }
    if !is_load {
        if let Err(at) = arena.access(addr, width, Access::Write) {
            return Some(Err(memory_fault(arena, pc, at, Access::Write)));
        }
    }
    arena.read_bytes(addr, &mut raw[..width]).ok()?;
    let word = |raw: &[u8; 16], i: usize, size: usize| {
        let mut b = [0u8; 8];
        b[..size].copy_from_slice(&raw[i * size..(i + 1) * size]);
        u64::from_le_bytes(b)
    };

    if is_pair {
        let half = width / 2;
        let old = [word(&raw, 0, half), word(&raw, 1, half)];
        let same = (0..2).all(|i| old[i] == mask(get(jit, rs + i as u32), half));
        if same {
            for i in 0..2 {
                let new = get(jit, rt + i as u32).to_le_bytes();
                raw[i * half..(i + 1) * half].copy_from_slice(&new[..half]);
            }
            arena.write_bytes(addr, &raw[..width]).ok()?;
        }
        for i in 0..2 {
            if rs + i != 31 {
                jit.set_reg((rs + i) as usize, old[i as usize]);
            }
        }
    } else {
        let old = word(&raw, 0, size);
        let operand = mask(get(jit, rs), size);
        let signed = |v: u64| ((v << (64 - size * 8)) as i64) >> (64 - size * 8);
        let new = if is_cas {
            (old == operand).then(|| get(jit, rt))
        } else {
            match insn >> 12 & 15 {
                0 => Some(old.wrapping_add(operand)),
                1 => Some(old & !operand),
                2 => Some(old ^ operand),
                3 => Some(old | operand),
                4 => Some(if signed(old) > signed(operand) { old } else { operand }),
                5 => Some(if signed(old) < signed(operand) { old } else { operand }),
                6 => Some(old.max(operand)),
                7 => Some(old.min(operand)),
                8 => Some(operand),
                _ if is_load => None,
                _ => return None,
            }
        };
        if let Some(new) = new {
            arena.write_bytes(addr, &new.to_le_bytes()[..size]).ok()?;
        }
        let target = if is_cas { rs } else { rt };
        if target != 31 {
            jit.set_reg(target as usize, old);
        }
    }
    jit.set_pc(pc + 4);
    Some(Ok(()))
}

/// Unallocated encodings on which QEMU 5 ends the whole process, instead of the guest.
pub fn aborts_qemu(insn: u32) -> bool {
    // Three registers of the same type, FP16.
    let fpop = insn >> 11 & 7 | insn >> 20 & 8 | insn >> 25 & 16;
    let vector = insn & 0x9F60_C400 == 0x0E40_0400;
    if vector && matches!(fpop, 0x05 | 0x0B..=0x0D | 0x11 | 0x19 | 0x1B | 0x1F) {
        return true;
    }
    // Two registers, FP16: `fpop` as in `disas_simd_two_reg_misc_fp16`.
    let fpop = insn >> 12 & 31 | insn >> 18 & 32 | insn >> 23 & 64;
    let known = matches!(
        fpop,
        0x1D | 0x5D | 0x2C..=0x2F | 0x6C | 0x6D | 0x6F | 0x18..=0x1C | 0x38..=0x3B | 0x3D | 0x3F | 0x58..=0x5C
            | 0x79..=0x7B | 0x7D | 0x7F
    );
    // Known, but only for vectors, or only for scalars.
    let misplaced = if insn >> 28 & 1 != 0 { matches!(fpop, 0x2F | 0x7F) } else { fpop == 0x3F };
    insn & 0x8F7E_0C00 == 0x0E78_0800 && (!known || misplaced)
}

/// Code of the [`Interpreter`], outside of what a guest can map or would try to read.
const CODE_BASE: u64 = 0x6B3D_5A92_7C40_0000;
const CODE_SIZE: u64 = 0x1_0000;
/// Room for each instruction: Unicorn goes on past the end of a run where a translation follows.
const PLACE: u64 = 16;

struct State {
    arena: *mut MemoryArena,
    /// Guest pages the instruction accessed.
    pages: Vec<(u64, Vec<u8>)>,
    fault: Option<(u64, bool)>,
}

/// A Unicorn CPU that runs single instructions of the guest.
///
/// Each distinct one gets a place of its own, so that its translation stays valid. Guest memory is
/// copied in on access, and back.
pub(super) struct Interpreter {
    uc: Unicorn<'static, State>,
    places: HashMap<u32, u64>,
}

impl Interpreter {
    pub fn new(arena: *mut MemoryArena) -> EmuResult<Self> {
        let state = State { arena, pages: Vec::new(), fault: None };
        let mut uc = Unicorn::new_with_data(Arch::ARM64, Mode::LITTLE_ENDIAN, state)?;
        uc.ctl_set_cpu_model(unicorn_engine::Arm64CpuModel::MAX as i32)?;
        uc.mem_map(CODE_BASE, CODE_SIZE, Prot::READ | Prot::EXEC)?;
        let code: Vec<u8> = ENABLE_NEON_INSNS.iter().flat_map(|i| i.to_le_bytes()).collect();
        let at = CODE_BASE + CODE_SIZE - PAGE_SIZE;
        uc.mem_write(at, &code)?;
        uc.emu_start(at, at + code.len() as u64, 0, 0)?;
        uc.add_mem_hook(HookType::MEM_INVALID, 1, 0, |uc, kind, addr, size, _| {
            let st = uc.get_data();
            let arena = unsafe { &*st.arena };
            let mut new = Vec::new();
            for page in [addr & !0xFFF, addr.wrapping_add(size.max(1) as u64 - 1) & !0xFFF] {
                if new.contains(&page) || st.pages.iter().any(|p| p.0 == page) {
                    continue;
                }
                new.push(page);
            }
            let mut loaded = false;
            for page in new {
                let mut content = vec![0u8; PAGE_SIZE as usize];
                let Some(prot) = arena.prot(page) else { continue };
                if arena.read_bytes(page, &mut content).is_ok()
                    && uc.mem_map(page, PAGE_SIZE, Prot(prot.0 & !Prot::EXEC.0)).is_ok()
                    && uc.mem_write(page, &content).is_ok()
                {
                    uc.get_data_mut().pages.push((page, content));
                    loaded = true;
                }
            }
            let write = matches!(kind, MemType::WRITE | MemType::WRITE_UNMAPPED | MemType::WRITE_PROT);
            let need = if write { Access::Write } else { Access::Read };
            let ok = arena.access(addr, size.max(1), need);
            let is_fetch = matches!(kind, MemType::FETCH | MemType::FETCH_UNMAPPED | MemType::FETCH_PROT);
            if let (Err(at), false) = (ok, is_fetch) {
                uc.get_data_mut().fault = Some((at, write));
            }
            loaded && ok.is_ok() && !is_fetch
        })?;
        Ok(Self { uc, places: HashMap::new() })
    }

    /// The address of a copy of `insn`.
    fn place(&mut self, insn: u32) -> EmuResult<u64> {
        if let Some(at) = self.places.get(&insn) {
            return Ok(*at);
        }
        let last = CODE_BASE + CODE_SIZE - PAGE_SIZE;
        if self.places.len() as u64 * PLACE >= CODE_SIZE - PAGE_SIZE {
            self.places.clear();
            self.uc.ctl_remove_cache(CODE_BASE, last)?;
        }
        let at = CODE_BASE + self.places.len() as u64 * PLACE;
        self.uc.mem_write(at, &insn.to_le_bytes())?;
        self.places.insert(insn, at);
        Ok(at)
    }

    /// Runs `insn`, which lies at `pc`, on the registers of `jit`.
    pub fn run(
        &mut self,
        insn: u32,
        pc: u64,
        jit: &mut Jit,
        tpidr_el0: &mut u64,
        arena: &mut MemoryArena,
    ) -> Result<(), RunStopReason> {
        let _mode = HostFpMode::default_mode();
        self.try_run(insn, pc, jit, tpidr_el0, arena).unwrap_or_else(|e| {
            Err(RunStopReason::IllegalInstruction { pc, detail: e.to_string() })
        })
    }

    fn try_run(
        &mut self,
        insn: u32,
        pc: u64,
        jit: &mut Jit,
        tpidr_el0: &mut u64,
        arena: &mut MemoryArena,
    ) -> EmuResult<Result<(), RunStopReason>> {
        if aborts_qemu(insn) {
            let detail = format!("Dynarmic(unallocated instruction {insn:08x})");
            return Ok(Err(RunStopReason::IllegalInstruction { pc, detail }));
        }
        let at = self.place(insn)?;
        let uc = &mut self.uc;
        // Data processing with SIMD registers, or a load or store of them.
        let uses_vectors = insn >> 26 & 3 == 3;

        for (reg, val) in GPR_REGS.iter().zip(jit.get_regs()) {
            uc.reg_write(*reg, val)?;
        }
        uc.reg_write(RegisterARM64::SP, jit.get_sp())?;
        uc.reg_write(RegisterARM64::NZCV, u64::from(jit.get_pstate()))?;
        uc.reg_write(RegisterARM64::TPIDR_EL0, *tpidr_el0)?;
        if uses_vectors {
            uc.reg_write(RegisterARM64::FPCR, u64::from(jit.get_fpcr()))?;
            uc.reg_write(RegisterARM64::FPSR, u64::from(jit.get_fpsr()))?;
            for (i, val) in jit.get_vectors().iter().enumerate() {
                uc.reg_write_long(q_reg_from_index(i as u8), &val.to_le_bytes())?;
            }
        }

        let res = uc.emu_start(at, at + 4, 0, 0);
        let end = uc.reg_read(RegisterARM64::PC)?;
        let fault = uc.get_data_mut().fault.take();
        let pages = std::mem::take(&mut uc.get_data_mut().pages);
        // A branch ends with a fetch from its target, which is not mapped here.
        let ok = fault.is_none() && (res.is_ok() || end != at && end != at + 4);
        for (page, before) in pages {
            if ok {
                let after = uc.mem_read_as_vec(page, before.len())?;
                if after != before {
                    let changed = |(a, b): (&u8, &u8)| a != b;
                    let first = after.iter().zip(&before).position(changed).unwrap_or(0);
                    let last = after.iter().zip(&before).rposition(changed).unwrap_or(0);
                    arena.write_bytes(page + first as u64, &after[first..=last])?;
                }
            }
            uc.mem_unmap(page, PAGE_SIZE)?;
        }
        if !ok {
            return Ok(Err(match fault {
                Some((addr, true)) => memory_fault(arena, pc, addr, Access::Write),
                Some((addr, false)) => memory_fault(arena, pc, addr, Access::Read),
                None => RunStopReason::IllegalInstruction {
                    // `HVC` and `SMC` are over when they fail.
                    pc: pc + (end - at),
                    detail: format!("Dynarmic({res:?}, instruction {insn:08x})"),
                },
            }));
        }

        let mut x = [0u64; 31];
        for (val, reg) in x.iter_mut().zip(GPR_REGS) {
            *val = uc.reg_read(reg)?;
        }
        if x[30] == at + 4 {
            x[30] = pc + 4;
        }
        jit.set_regs(&x);
        jit.set_sp(uc.reg_read(RegisterARM64::SP)?);
        jit.set_pstate(uc.reg_read(RegisterARM64::NZCV)? as u32);
        *tpidr_el0 = uc.reg_read(RegisterARM64::TPIDR_EL0)?;
        if uses_vectors {
            jit.set_fpsr(uc.reg_read(RegisterARM64::FPSR)? as u32);
            let mut q = [0u128; 32];
            for (i, val) in q.iter_mut().enumerate() {
                let raw = uc.reg_read_long(q_reg_from_index(i as u8))?;
                *val = u128::from_le_bytes(raw[..16].try_into().expect("a Q register"));
            }
            jit.set_vectors(&q);
        }
        jit.set_pc(if end == at + 4 { pc + 4 } else { end });
        Ok(Ok(()))
    }
}

/// QEMU computes with the host's FPU and expects its default mode; in a callback the guest's is set.
struct HostFpMode(u64);

impl HostFpMode {
    fn default_mode() -> Self {
        let mut old = 0u64;
        #[cfg(target_arch = "x86_64")]
        unsafe {
            let new = 0x1F80u32;
            std::arch::asm!("stmxcsr [{}]", "ldmxcsr [{}]", in(reg) &raw mut old, in(reg) &raw const new);
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            std::arch::asm!("mrs {}, fpcr", "msr fpcr, xzr", out(reg) old);
        }
        Self(old)
    }
}

impl Drop for HostFpMode {
    fn drop(&mut self) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            std::arch::asm!("ldmxcsr [{}]", in(reg) &raw const self.0);
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            std::arch::asm!("msr fpcr, {}", in(reg) self.0);
        }
    }
}
