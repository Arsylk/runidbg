//! The Dynarmic JIT backend: what Unicorn does, only faster.
//!
//! The guest must not be able to tell the two apart:
//! - **Memory** ([`arena`]) lies in one reserved range the JIT addresses directly. The host's page
//!   protection enforces the guest's permissions; what it refuses comes to the callbacks here.
//! - **Faults** stop at the instruction that caused them, with all registers as before it.
//! - **Code that changes** is translated again, also without a cache flush, as in QEMU.
//! - **Instructions the JIT lacks** run on a small Unicorn CPU ([`interp`]), so that the emulated SoC
//!   has the same features. The atomic ones of ARMv8.1 are done here: every C++ library uses them.
//! - **Trampolines** hold the same bytes. Only the translator sees the trap instead ([`trap_at`]).
//!
//! Anything unusual ends [`DynarmicCpu::run_until_trap`] with a precise state.

mod arena;
mod interp;

pub use interp::aborts_qemu;

use std::cell::UnsafeCell;
use std::ffi::c_void;
use std::ptr;
use std::time::{Duration, Instant};

use dynarmic::a64::{Callbacks, Config, Dynarmic, Exception, VAddr};
use dynarmic::{CallbackImpl, ExclusiveMonitor, GuestInt, HaltReason, OptimizationFlag};
use unicorn_engine::unicorn_const::Prot;
use unicorn_engine::RegisterARM64;

use self::arena::{Access, MemoryArena, ARENA_BITS};
use self::interp::Interpreter;
use crate::backend::{
    BackendKind, CpuBackend, CpuContextBlob, GenericCpuContext, RunStopReason,
    ARM64_SVC_HLE_INSN, ARM64_SVC_JNI_INSN, ARM64_SVC_RET_INSN, SVC_IMM_HLE_BY_INDEX,
    SVC_IMM_SYSCALL, SVC_IMM_THREAD_END,
};
use crate::cpu::RET_MAGIC_ADDR;
use crate::error::{EmuError, EmuResult};
use crate::jni::env::{JNI_TRAMPOLINE_BASE, JNI_TRAMPOLINE_SIZE};
use crate::loader::trampoline::{PTHREAD_CREATE_STUB_ADDR, TRAMPOLINE_BASE};
use crate::os::cpu_spec::{decode_mrs, CNTPCT_EL0};

/// The C++ side of `dynarmic` 0.1.3 exports `JitA64_haltexecution`, its Rust side imports this name.
///
/// # Safety
/// Only for the `dynarmic` crate; `this` is a valid `A64::Jit`.
#[no_mangle]
#[allow(non_snake_case)]
pub unsafe extern "C-unwind" fn JitA64_HaltExecution(this: *mut c_void, hr: HaltReason) {
    unsafe extern "C-unwind" {
        fn JitA64_haltexecution(this: *mut c_void, hr: HaltReason);
    }
    unsafe { JitA64_haltexecution(this, hr) };
}

/// The trap the translator gets for the instruction at `addr`, if the emulator handles calls there.
/// Unicorn has code hooks at these addresses, and guests of both read a plain `RET`.
fn trap_at(addr: u64, insn: u32) -> Option<u32> {
    const RET: u32 = 0xD65F_03C0;
    if addr == RET_MAGIC_ADDR {
        Some(ARM64_SVC_RET_INSN)
    } else if insn != RET {
        None
    } else if (TRAMPOLINE_BASE..PTHREAD_CREATE_STUB_ADDR).contains(&addr) {
        Some(ARM64_SVC_HLE_INSN)
    } else if (JNI_TRAMPOLINE_BASE..JNI_TRAMPOLINE_BASE + JNI_TRAMPOLINE_SIZE).contains(&addr) {
        Some(ARM64_SVC_JNI_INSN)
    } else {
        None
    }
}

/// The report of an access the guest may not make, in Unicorn's words.
fn memory_fault(arena: &MemoryArena, pc: u64, addr: u64, access: Access) -> RunStopReason {
    let what = match access {
        Access::Read => "READ",
        Access::Write => "WRITE",
        Access::Execute => "FETCH",
    };
    let why = if arena.prot(addr).is_some() { "PROT" } else { "UNMAPPED" };
    let detail = format!("Dynarmic({what}_{why}, address 0x{addr:x})");
    RunStopReason::MemoryFault { pc, addr, is_write: access == Access::Write, detail }
}

/// Whether the JIT knows `insn` but gets it wrong, or answers for registers that are not its own.
fn needs_interpreter(insn: u32) -> bool {
    const MRS_CNTFRQ_EL0: u32 = 0xD53B_E000;
    insn & !31 == MRS_CNTFRQ_EL0 || loads_nothing(insn)
}

/// `insn` with the unused fields of an exclusive access filled as they should be. CPUs ignore them;
/// the JIT would leave such an access to the interpreter, which knows nothing of its reservation.
fn canonical(mut insn: u32) -> u32 {
    if insn & 0x3F00_0000 == 0x0800_0000 {
        let (is_pair, is_load, is_plain) = (insn >> 21 & 1 != 0, insn >> 22 & 1 != 0, insn >> 23 & 1 != 0);
        if !is_pair {
            insn |= 31 << 10;
        }
        if (is_load || is_plain) && !(is_pair && is_plain) && !(is_pair && insn >> 31 == 0) {
            insn |= 31 << 16;
        }
    }
    insn
}

/// Whether `insn` loads into the zero register. The JIT leaves such an access out, with its fault.
fn loads_nothing(insn: u32) -> bool {
    let (opc, is_byte_pair) = (insn >> 22 & 3, insn & 0x3E00_0000 == 0x2800_0000);
    if is_byte_pair {
        return opc & 1 != 0 && (insn & 31 == 31 || insn >> 10 & 31 == 31);
    }
    let is_prefetch = insn >> 30 == 3 && opc == 2;
    insn & 31 == 31
        && (insn & 0x3F00_0000 == 0x1800_0000 && insn >> 30 != 3
            || insn & 0x3E00_0000 == 0x3800_0000 && opc != 0 && !is_prefetch
            || insn & 0x3FC0_0000 == 0x08C0_0000)
}

/// Whether `insn` reads or writes FPSR, whose exception flags the JIT only approximates.
fn accesses_fpsr(insn: u32) -> bool {
    insn & 0xFFDF_FFE0 == 0xD51B_4420
}

/// An instruction the JIT has no translation for (`MRS X0, MIDR_EL1`).
const UNKNOWN_TO_JIT: u32 = 0xD538_0000;

/// Answers `MRS` of a register (packed as in the instruction).
type SysregReader = Box<dyn FnMut(u32) -> Option<u64>>;

struct SharedState {
    arena: *mut MemoryArena,
    jit: *mut Dynarmic<'static, DynarmicCb>,
    tpidr_el0: *mut u64,
    interp: Option<Interpreter>,
    /// The emulator can go on with Unicorn, after [`RunStopReason::HandOver`].
    may_hand_over: bool,
    invalidations: u32,
    pending_svc: Option<(u16, u64)>,
    /// Why the run ends. `pc` is filled in when the JIT has stopped.
    pending_stop: Option<RunStopReason>,
    /// The current instruction writes to translated code, which has to go first, or its access is not
    /// aligned, which not all allow. Run it alone.
    step_over: bool,
    stepping: bool,
    ticks_remaining: u64,
    deadline: Option<Instant>,
    timed_out: bool,
    stop_requested: bool,
    sysreg_reader: Option<SysregReader>,
}

impl SharedState {
    fn halt(&mut self, hr: HaltReason) {
        unsafe { (*self.jit).halt(hr) };
    }

    /// Ends the run at the current memory access, which does not take place.
    fn fault(&mut self, addr: u64, access: Access) {
        if self.pending_stop.is_none() {
            self.pending_stop = Some(memory_fault(unsafe { &*self.arena }, 0, addr, access));
        }
        self.halt(HaltReason::MemoryAbort);
    }

    /// Drops the translations of the pages the arena reports as changed.
    fn drop_stale_code(&mut self) {
        /// The JIT never shortens its lists of links between blocks, and walks them each time.
        const KEEP: u32 = 2000;
        let (arena, jit) = unsafe { (&mut *self.arena, &mut *self.jit) };
        arena.take_stale_code(|start, len| {
            self.invalidations += 1;
            jit.invalidate_cache_range(start, len as usize);
        });
        if self.invalidations > KEEP {
            self.invalidations = 0;
            jit.clear_cache();
        }
    }

    /// Runs the instruction at `pc` without the JIT, whose registers are all up to date.
    fn interpret(&mut self, pc: u64) -> Result<(), RunStopReason> {
        let (arena, jit) = unsafe { (&mut *self.arena, &mut *self.jit) };
        let mut raw = [0u8; 4];
        if arena.access(pc, 4, Access::Execute).is_err() || arena.read_bytes(pc, &mut raw).is_err() {
            return Err(memory_fault(arena, pc, pc, Access::Execute));
        }
        let insn = u32::from_le_bytes(raw);
        if self.may_hand_over && accesses_fpsr(insn) {
            return Err(RunStopReason::HandOver { pc });
        }
        if let Some((reg, target)) = decode_mrs(insn) {
            if let Some(value) = self.sysreg_reader.as_mut().and_then(|read| read(reg)) {
                if target != 31 {
                    jit.set_reg(target as usize, value);
                }
                jit.set_pc(pc + 4);
                return Ok(());
            }
        }
        if loads_nothing(insn) && insn & 0x3F00_0000 == 0x1800_0000 {
            // From an address relative to `pc`.
            let addr = pc.wrapping_add_signed(i64::from((insn as i32) << 8 >> 13 << 2));
            let size = if insn >> 30 == 1 { 8 } else { 4 };
            return match arena.access(addr, size, Access::Read) {
                Ok(()) => {
                    jit.set_pc(pc + 4);
                    Ok(())
                }
                Err(addr) => Err(memory_fault(arena, pc, addr, Access::Read)),
            };
        }
        let res = match interp::atomic(insn, pc, jit, arena) {
            Some(res) => res,
            None => {
                if self.interp.is_none() {
                    let new = Interpreter::new(self.arena).map_err(|e| {
                        RunStopReason::IllegalInstruction { pc, detail: e.to_string() }
                    })?;
                    self.interp = Some(new);
                }
                let interp = self.interp.as_mut().expect("created above");
                interp.run(insn, pc, jit, unsafe { &mut *self.tpidr_el0 }, arena)
            }
        };
        self.drop_stale_code();
        res
    }

    /// [`Self::interpret`] from a callback at the end of a block.
    fn interpret_block_end(&mut self, pc: u64, count: usize) {
        for i in 0..count as u64 {
            let at = pc + i * 4;
            unsafe { (*self.jit).set_pc(at) };
            if let Err(stop) = self.interpret(at) {
                unsafe { (*self.jit).set_pc(at) };
                self.pending_stop = Some(stop);
                self.halt(HaltReason::UserDefined2);
                return;
            }
            if unsafe { (*self.jit).get_pc() } != at + 4 {
                return;
            }
        }
    }
}

struct DynarmicCb {
    shared: *const UnsafeCell<SharedState>,
}

impl DynarmicCb {
    #[inline]
    #[allow(clippy::mut_from_ref)]
    unsafe fn state(&self) -> &mut SharedState {
        unsafe { &mut *(*self.shared).get() }
    }
}

impl Callbacks for DynarmicCb {
    fn memory_read_code(cb: &CallbackImpl<Self>, addr: VAddr) -> Option<u32> {
        let st = unsafe { cb.state() };
        // Without code here the JIT gets an undefined instruction, which only counts once the guest
        // reaches it: `interpret` finds out why.
        let insn = unsafe { &mut *st.arena }.fetch(addr)?;
        Some(match trap_at(addr, insn) {
            Some(trap) => trap,
            None if needs_interpreter(insn) || st.may_hand_over && accesses_fpsr(insn) => UNKNOWN_TO_JIT,
            None => canonical(insn),
        })
    }

    extern "C" fn memory_read<T: GuestInt>(cb: &CallbackImpl<Self>, addr: VAddr) -> T {
        let st = unsafe { cb.state() };
        let arena = unsafe { &*st.arena };
        let size = std::mem::size_of::<T>();
        if !st.stepping && addr & (size as u64 - 1) != 0 {
            st.step_over = true;
            st.halt(HaltReason::MemoryAbort);
            return T::zero();
        }
        let mut raw = [0u8; 16];
        let res = arena.access(addr, size, Access::Read);
        match res.and_then(|()| arena.read_bytes(addr, &mut raw[..size]).map_err(|_| addr)) {
            Ok(()) => unsafe { ptr::read_unaligned(raw.as_ptr().cast::<T>()) },
            Err(at) => {
                st.fault(at, Access::Read);
                T::zero()
            }
        }
    }

    extern "C" fn memory_write<T: GuestInt>(cb: &mut CallbackImpl<Self>, addr: VAddr, val: T) {
        let st = unsafe { cb.state() };
        let arena = unsafe { &mut *st.arena };
        let size = std::mem::size_of::<T>();
        if let Err(at) = arena.access(addr, size, Access::Write) {
            return st.fault(at, Access::Write);
        }
        if !st.stepping && arena.is_translated(addr, size) {
            st.step_over = true;
            return st.halt(HaltReason::MemoryAbort);
        }
        let mut raw = [0u8; 16];
        unsafe { ptr::write_unaligned(raw.as_mut_ptr().cast::<T>(), val) };
        let _ = arena.write_bytes(addr, &raw[..size]);
        st.drop_stale_code();
    }

    extern "C" fn memory_write_exclusive<T: GuestInt>(
        cb: &mut CallbackImpl<Self>,
        addr: VAddr,
        val: T,
        expected: T,
    ) -> bool {
        let st = unsafe { cb.state() };
        let arena = unsafe { &mut *st.arena };
        let size = std::mem::size_of::<T>();
        if let Err(at) = arena.access(addr, size, Access::Write) {
            st.fault(at, Access::Write);
            return false;
        }
        let mut raw = [0u8; 16];
        let _ = arena.read_bytes(addr, &mut raw[..size]);
        if unsafe { ptr::read_unaligned(raw.as_ptr().cast::<T>()) } != expected {
            return false;
        }
        unsafe { ptr::write_unaligned(raw.as_mut_ptr().cast::<T>(), val) };
        let _ = arena.write_bytes(addr, &raw[..size]);
        st.drop_stale_code();
        true
    }

    extern "C" fn call_svc(cb: &mut CallbackImpl<Self>, swi: u32) {
        let st = unsafe { cb.state() };
        let next_pc = unsafe { (*st.jit).get_pc() };
        st.pending_svc = Some(((swi & 0xFFFF) as u16, next_pc));
        st.halt(HaltReason::UserDefined1);
    }

    extern "C" fn raised_exception(cb: &mut CallbackImpl<Self>, addr: VAddr, _exc: Exception) {
        // What the architecture leaves open or the JIT refuses, QEMU decides.
        unsafe { cb.state() }.interpret_block_end(addr, 1);
    }

    extern "C" fn interpreter_fallback(cb: &mut CallbackImpl<Self>, pc: VAddr, num: usize) {
        unsafe { cb.state() }.interpret_block_end(pc, num);
    }

    extern "C" fn add_ticks(cb: &mut CallbackImpl<Self>, ticks: u64) {
        let st = unsafe { cb.state() };
        if st.ticks_remaining != u64::MAX {
            st.ticks_remaining = st.ticks_remaining.saturating_sub(ticks);
            st.timed_out |= st.ticks_remaining == 0;
        }
        st.timed_out |= st.deadline.is_some_and(|deadline| Instant::now() >= deadline);
        if st.timed_out {
            st.halt(HaltReason::UserDefined3);
        }
    }

    extern "C" fn get_ticks_remaining(cb: &CallbackImpl<Self>) -> u64 {
        const SLICE: u64 = 1_000_000;
        let st = unsafe { cb.state() };
        if st.stop_requested || st.timed_out {
            0
        } else {
            st.ticks_remaining.min(SLICE)
        }
    }

    extern "C" fn get_cntpct(cb: &CallbackImpl<Self>) -> u64 {
        let st = unsafe { cb.state() };
        st.sysreg_reader.as_mut().and_then(|read| read(CNTPCT_EL0)).unwrap_or(0)
    }
}

/// `DynarmicConfig` of the crate, whose fields are private and whose setters for some of them are
/// missing or write to another field.
#[repr(C)]
struct RawConfig {
    callbacks: *mut c_void,
    processor_id: usize,
    global_monitor: *mut ExclusiveMonitor,
    optimizations: u32,
    unsafe_optimizations: bool,
    hook_data_cache_operations: bool,
    hook_isb: bool,
    hook_hint_instructions: bool,
    cntfrq_el0: u32,
    ctr_el0: u32,
    dczid_el0: u32,
    tpidrro_el0: *mut c_void,
    tpidr_el0: *mut c_void,
    page_table: *mut *mut c_void,
    page_table_address_space_bits: usize,
    page_table_pointer_mask_bits: std::ffi::c_int,
    silently_mirror_page_table: bool,
    absolute_offset_page_table: bool,
    detect_misaligned_access_via_page_table: u8,
    only_detect_misalignment_via_page_table_on_page_boundary: bool,
    fastmem_pointer: usize,
    fastmem_pointer_present: bool,
    _padding: [u8; 7],
    recompile_on_fastmem_failure: bool,
    fastmem_address_space_bits: usize,
    silently_mirror_fastmem: bool,
    fastmem_exclusive_access: bool,
    recompile_on_exclusive_fastmem_failure: bool,
    define_unpredictable_behaviour: bool,
    wall_clock_cntpct: bool,
    check_halt_on_memory_access: bool,
    enable_cycle_counting: bool,
    code_cache_size: usize,
    very_verbose_debugging_output: bool,
}

/// As in the crate's own check of the C++ type.
#[cfg(target_pointer_width = "64")]
const _: () = assert!(std::mem::size_of::<RawConfig>() == 144);

/// Finds the [`RawConfig`] in a [`Config`] by two values set through the crate.
fn raw_config<'c, T: Callbacks>(cfg: &'c mut Config<'_, T>) -> EmuResult<&'c mut RawConfig> {
    const CNTFRQ: u32 = 0x5A17_C0DE;
    const CTR: u32 = 0xA538_1234;
    cfg.cntfrq_el0(CNTFRQ).ctr_el0(CTR);

    let base = (cfg as *mut Config<'_, T>).cast::<u8>();
    let room = std::mem::size_of::<Config<'_, T>>().saturating_sub(std::mem::size_of::<RawConfig>());
    for off in (0..=room).step_by(std::mem::align_of::<RawConfig>()) {
        // SAFETY: within `cfg`, aligned like it; every bit pattern of the fields compared is valid.
        let found = unsafe {
            let raw = base.add(off).cast::<RawConfig>();
            (*raw).cntfrq_el0 == CNTFRQ && (*raw).ctr_el0 == CTR && (*raw).dczid_el0 == 4
        };
        if found {
            return Ok(unsafe { &mut *base.add(off).cast::<RawConfig>() });
        }
    }
    Err(EmuError::Backend("the layout of dynarmic's configuration is unknown (0.1.3 expected)".into()))
}

/// CPU of the Dynarmic backend. `jit` comes first: it goes before what it points to.
pub struct DynarmicCpu {
    jit: Box<Dynarmic<'static, DynarmicCb>>,
    arena: Box<MemoryArena>,
    _exclusive_monitor: Box<ExclusiveMonitor>,
    tpidr_el0: Box<u64>,
    shared: Box<UnsafeCell<SharedState>>,
}

impl DynarmicCpu {
    pub fn new() -> EmuResult<Self> {
        let mut arena = Box::new(MemoryArena::new()?);
        let mut exclusive_monitor = Box::new(ExclusiveMonitor::new(1));
        let mut tpidr_el0 = Box::new(0u64);
        let shared = Box::new(UnsafeCell::new(SharedState {
            arena: &mut *arena,
            jit: ptr::null_mut(),
            tpidr_el0: &mut *tpidr_el0,
            interp: None,
            may_hand_over: false,
            invalidations: 0,
            pending_svc: None,
            pending_stop: None,
            step_over: false,
            stepping: false,
            ticks_remaining: u64::MAX,
            deadline: None,
            timed_out: false,
            stop_requested: false,
            sysreg_reader: None,
        }));

        let mut cfg = Dynarmic::<DynarmicCb>::new_config();
        cfg.optimizations(OptimizationFlag::ALL)
            .unsafe_optimization(false)
            .cycle_counting(true)
            .code_cache_size(64 * 1024 * 1024);
        let raw = raw_config(&mut cfg)?;
        raw.cntfrq_el0 = 0;
        // As Unicorn's `max` CPU.
        raw.ctr_el0 = interp::CTR_EL0;
        raw.dczid_el0 = interp::DCZID_EL0;
        raw.global_monitor = &mut *exclusive_monitor;
        raw.tpidr_el0 = (&raw mut *tpidr_el0).cast();
        raw.page_table = arena.page_table();
        raw.page_table_address_space_bits = ARENA_BITS;
        raw.silently_mirror_page_table = false;
        // Also 128-bit accesses: the next page may have other permissions.
        raw.detect_misaligned_access_via_page_table = 16 | 32 | 64 | 128;
        raw.only_detect_misalignment_via_page_table_on_page_boundary = true;
        // The crate's default is a base address of 0.
        raw.fastmem_pointer = arena.host_base().unwrap_or(0);
        raw.fastmem_pointer_present = arena.host_base().is_some();
        raw.fastmem_address_space_bits = ARENA_BITS;
        raw.silently_mirror_fastmem = false;
        raw.recompile_on_fastmem_failure = true;
        // The state is precise at every memory access.
        raw.check_halt_on_memory_access = true;

        let cb = DynarmicCb { shared: &*shared };
        let mut jit = Box::new(cfg.init(cb));
        unsafe { (*shared.get()).jit = &mut *jit };

        Ok(Self { jit, arena, _exclusive_monitor: exclusive_monitor, tpidr_el0, shared })
    }

    #[allow(clippy::mut_from_ref)]
    fn state(&self) -> &mut SharedState {
        // SAFETY: one thread, and no reference is held across a run of the JIT.
        unsafe { &mut *self.shared.get() }
    }

    /// Where the registers the JIT does not know get their values from.
    pub fn set_sysreg_reader(&mut self, reader: SysregReader) {
        self.state().sysreg_reader = Some(reader);
    }

    /// Lets [`Self::run_until_trap`] end with [`RunStopReason::HandOver`].
    pub fn allow_hand_over(&mut self) {
        self.state().may_hand_over = true;
    }

    fn step(&mut self) {
        let pc = self.jit.get_pc();
        let mut raw = [0u8; 4];
        let is_exclusive = self.arena.read_bytes(pc, &mut raw).is_ok()
            && u32::from_le_bytes(raw) & 0x3F00_0000 == 0x0800_0000;
        if is_exclusive {
            self.state().interpret_block_end(pc, 1);
        } else {
            self.jit.step();
        }
    }

    /// Everything mapped, in order: start, end and permissions.
    pub fn regions(&self) -> Vec<(u64, u64, Prot)> {
        self.arena.regions()
    }

    /// What the last run left of its `max_instructions`.
    pub fn instructions_left(&self) -> usize {
        self.state().ticks_remaining.try_into().unwrap_or(usize::MAX)
    }

    /// Runs guest code up to the next `SVC`, fault or limit.
    pub fn run_until_trap(
        &mut self,
        start_pc: u64,
        timeout_us: u64,
        max_instructions: usize,
    ) -> RunStopReason {
        {
            let st = self.state();
            st.pending_svc = None;
            st.pending_stop = None;
            st.step_over = false;
            st.timed_out = false;
            st.stop_requested = false;
            st.ticks_remaining = if max_instructions > 0 { max_instructions as u64 } else { u64::MAX };
            st.deadline = (timeout_us > 0).then(|| Instant::now() + Duration::from_micros(timeout_us));
        }

        self.arena.seal(true);
        self.jit.set_pc(start_pc);
        let stop = self.run_to_stop();
        self.arena.seal(false);
        stop
    }

    fn run_to_stop(&mut self) -> RunStopReason {
        loop {
            self.jit.clear_halt(HaltReason::MemoryAbort);
            self.jit.clear_halt(HaltReason::UserDefined1);
            self.jit.clear_halt(HaltReason::UserDefined2);
            self.jit.clear_halt(HaltReason::UserDefined3);

            let step = std::mem::take(&mut self.state().step_over);
            self.state().stepping = step;
            if step {
                self.step();
            } else {
                unsafe { self.jit.run() };
            }

            let st = self.state();
            st.stepping = false;
            if let Some(stop) = st.pending_stop.take() {
                return match stop {
                    RunStopReason::MemoryFault { addr, is_write, detail, .. } => {
                        RunStopReason::MemoryFault { pc: self.jit.get_pc(), addr, is_write, detail }
                    }
                    other => other,
                };
            }
            if let Some((imm, next_pc)) = st.pending_svc.take() {
                // Linux ignores the number, so only our own count: the traps the translator put in,
                // and the two that lie in stubs.
                let addr = next_pc.wrapping_sub(4);
                let mut raw = [0u8; 4];
                let _ = self.arena.read_bytes(addr, &mut raw);
                let is_ours = matches!(imm, SVC_IMM_HLE_BY_INDEX | SVC_IMM_THREAD_END)
                    || trap_at(addr, u32::from_le_bytes(raw)).is_some();
                return RunStopReason::Svc { imm: if is_ours { imm } else { SVC_IMM_SYSCALL }, next_pc };
            }
            if st.step_over {
                continue;
            }
            if st.stop_requested {
                return RunStopReason::Stopped;
            }
            if st.timed_out {
                return RunStopReason::Timeout { pc: self.jit.get_pc() };
            }
            // The time slice is over, or code changed.
        }
    }
}

fn reg_to_gpr_index(reg: RegisterARM64) -> Option<usize> {
    match reg {
        RegisterARM64::X0 => Some(0),
        RegisterARM64::X1 => Some(1),
        RegisterARM64::X2 => Some(2),
        RegisterARM64::X3 => Some(3),
        RegisterARM64::X4 => Some(4),
        RegisterARM64::X5 => Some(5),
        RegisterARM64::X6 => Some(6),
        RegisterARM64::X7 => Some(7),
        RegisterARM64::X8 => Some(8),
        RegisterARM64::X9 => Some(9),
        RegisterARM64::X10 => Some(10),
        RegisterARM64::X11 => Some(11),
        RegisterARM64::X12 => Some(12),
        RegisterARM64::X13 => Some(13),
        RegisterARM64::X14 => Some(14),
        RegisterARM64::X15 => Some(15),
        RegisterARM64::X16 => Some(16),
        RegisterARM64::X17 => Some(17),
        RegisterARM64::X18 => Some(18),
        RegisterARM64::X19 => Some(19),
        RegisterARM64::X20 => Some(20),
        RegisterARM64::X21 => Some(21),
        RegisterARM64::X22 => Some(22),
        RegisterARM64::X23 => Some(23),
        RegisterARM64::X24 => Some(24),
        RegisterARM64::X25 => Some(25),
        RegisterARM64::X26 => Some(26),
        RegisterARM64::X27 => Some(27),
        RegisterARM64::X28 => Some(28),
        RegisterARM64::X29 => Some(29),
        RegisterARM64::X30 => Some(30),
        _ => None,
    }
}

fn reg_to_d_index(reg: RegisterARM64) -> Option<usize> {
    match reg {
        RegisterARM64::D0 => Some(0),
        RegisterARM64::D1 => Some(1),
        RegisterARM64::D2 => Some(2),
        RegisterARM64::D3 => Some(3),
        RegisterARM64::D4 => Some(4),
        RegisterARM64::D5 => Some(5),
        RegisterARM64::D6 => Some(6),
        RegisterARM64::D7 => Some(7),
        RegisterARM64::D8 => Some(8),
        RegisterARM64::D9 => Some(9),
        RegisterARM64::D10 => Some(10),
        RegisterARM64::D11 => Some(11),
        RegisterARM64::D12 => Some(12),
        RegisterARM64::D13 => Some(13),
        RegisterARM64::D14 => Some(14),
        RegisterARM64::D15 => Some(15),
        RegisterARM64::D16 => Some(16),
        RegisterARM64::D17 => Some(17),
        RegisterARM64::D18 => Some(18),
        RegisterARM64::D19 => Some(19),
        RegisterARM64::D20 => Some(20),
        RegisterARM64::D21 => Some(21),
        RegisterARM64::D22 => Some(22),
        RegisterARM64::D23 => Some(23),
        RegisterARM64::D24 => Some(24),
        RegisterARM64::D25 => Some(25),
        RegisterARM64::D26 => Some(26),
        RegisterARM64::D27 => Some(27),
        RegisterARM64::D28 => Some(28),
        RegisterARM64::D29 => Some(29),
        RegisterARM64::D30 => Some(30),
        RegisterARM64::D31 => Some(31),
        _ => None,
    }
}

impl CpuBackend for DynarmicCpu {
    fn kind(&self) -> BackendKind {
        BackendKind::Dynarmic
    }

    fn reg_read(&self, reg: RegisterARM64) -> EmuResult<u64> {
        if let Some(i) = reg_to_gpr_index(reg) {
            return Ok(self.jit.get_reg(i));
        }
        if let Some(i) = reg_to_d_index(reg) {
            return Ok(self.jit.get_vector(i) as u64);
        }
        match reg {
            RegisterARM64::SP => Ok(self.jit.get_sp()),
            RegisterARM64::PC => Ok(self.jit.get_pc()),
            RegisterARM64::NZCV | RegisterARM64::PSTATE => Ok(u64::from(self.jit.get_pstate())),
            RegisterARM64::TPIDR_EL0 => Ok(*self.tpidr_el0),
            RegisterARM64::FPCR => Ok(u64::from(self.jit.get_fpcr())),
            RegisterARM64::FPSR => Ok(u64::from(self.jit.get_fpsr())),
            _ => Ok(0),
        }
    }

    fn reg_write(&mut self, reg: RegisterARM64, val: u64) -> EmuResult<()> {
        if let Some(i) = reg_to_gpr_index(reg) {
            self.jit.set_reg(i, val);
            return Ok(());
        }
        if let Some(i) = reg_to_d_index(reg) {
            let cur = self.jit.get_vector(i);
            let next = (cur & !0xFFFF_FFFF_FFFF_FFFFu128) | u128::from(val);
            self.jit.set_vector(i, next);
            return Ok(());
        }
        match reg {
            RegisterARM64::SP => self.jit.set_sp(val),
            RegisterARM64::PC => self.jit.set_pc(val),
            RegisterARM64::NZCV | RegisterARM64::PSTATE => self.jit.set_pstate(val as u32),
            RegisterARM64::TPIDR_EL0 => *self.tpidr_el0 = val,
            RegisterARM64::FPCR => self.jit.set_fpcr(val as u32),
            RegisterARM64::FPSR => self.jit.set_fpsr(val as u32),
            _ => {}
        }
        Ok(())
    }

    fn reg_read_q(&self, idx: u8) -> EmuResult<u128> {
        Ok(self.jit.get_vector(usize::from(idx & 31)))
    }

    fn reg_write_q(&mut self, idx: u8, val: u128) -> EmuResult<()> {
        self.jit.set_vector(usize::from(idx & 31), val);
        Ok(())
    }

    fn mem_read(&self, addr: u64, buf: &mut [u8]) -> EmuResult<()> {
        self.arena.read_bytes(addr, buf)
    }

    fn mem_write(&mut self, addr: u64, data: &[u8]) -> EmuResult<()> {
        let res = self.arena.write_bytes(addr, data);
        self.state().drop_stale_code();
        res
    }

    fn mem_map(&mut self, addr: u64, size: u64, prot: Prot) -> EmuResult<()> {
        let res = self.arena.map(addr, size, prot);
        self.state().drop_stale_code();
        res
    }

    fn mem_unmap(&mut self, addr: u64, size: u64) -> EmuResult<()> {
        let res = self.arena.unmap(addr, size);
        self.state().drop_stale_code();
        res
    }

    fn mem_protect(&mut self, addr: u64, size: u64, prot: Prot) -> EmuResult<()> {
        let res = self.arena.protect(addr, size, prot);
        self.state().drop_stale_code();
        res
    }

    fn flush_cache(&mut self, begin: u64, end: u64) -> EmuResult<()> {
        if end > begin {
            self.jit.invalidate_cache_range(begin, (end - begin) as usize);
        } else {
            self.jit.clear_cache();
            self.jit.clear_exclusive_state();
        }
        Ok(())
    }

    fn run_simple(&mut self, begin: u64, until: u64, timeout_us: u64, count: usize) -> EmuResult<()> {
        let mut pc = begin;
        let max_steps = if count > 0 { count } else { usize::MAX };
        for _ in 0..max_steps {
            if pc == until {
                return Ok(());
            }
            self.arena.seal(true);
            self.jit.set_pc(pc);
            let _ = self.jit.step();
            self.arena.seal(false);
            pc = self.jit.get_pc();
            if timeout_us > 0 {
                // run_simple 仅用于短初始化片段
                break;
            }
        }
        Ok(())
    }

    fn stop(&mut self) -> EmuResult<()> {
        self.state().stop_requested = true;
        self.jit.halt(HaltReason::UserDefined3);
        Ok(())
    }

    fn is_stop_requested(&self) -> bool {
        self.state().stop_requested
    }

    fn capture_context(&self) -> EmuResult<CpuContextBlob> {
        Ok(CpuContextBlob::Generic(Box::new(GenericCpuContext {
            x: self.jit.get_regs(),
            sp: self.jit.get_sp(),
            pc: self.jit.get_pc(),
            pstate: u64::from(self.jit.get_pstate()),
            tpidr_el0: *self.tpidr_el0,
            q: self.jit.get_vectors(),
            fpcr: self.jit.get_fpcr(),
            fpsr: self.jit.get_fpsr(),
        })))
    }

    fn restore_context(&mut self, ctx: &CpuContextBlob) -> EmuResult<()> {
        match ctx {
            CpuContextBlob::Generic(g) => {
                self.jit.set_regs(&g.x);
                self.jit.set_sp(g.sp);
                self.jit.set_pc(g.pc);
                self.jit.set_pstate(g.pstate as u32);
                *self.tpidr_el0 = g.tpidr_el0;
                self.jit.set_vectors(&g.q);
                self.jit.set_fpcr(g.fpcr);
                self.jit.set_fpsr(g.fpsr);
                self.jit.clear_exclusive_state();
                Ok(())
            }
            CpuContextBlob::Unicorn(_) => Err(EmuError::Backend(
                "不能将 Unicorn 快照恢复到 Dynarmic 后端".to_string(),
            )),
        }
    }
}
