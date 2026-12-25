//! The Dynarmic backend has to do what the Unicorn backend does.
#![cfg(all(feature = "dynarmic", unix))]

use runidbg_arm64_emu_tracer::backend::dynarmic_backend::{aborts_qemu, DynarmicCpu};
use runidbg_arm64_emu_tracer::backend::{
    capture_generic_context, restore_generic_context, BackendKind, BackendWithData, CpuBackend, GenericCpuContext, RunStopReason,
};
use runidbg_arm64_emu_tracer::error::EmuError;
use runidbg_arm64_emu_tracer::good64::assemble;
use runidbg_arm64_emu_tracer::memory::MemoryManager;
use runidbg_arm64_emu_tracer::AndroidEmulator;
use unicorn_engine::unicorn_const::{Arch, HookType, Mode, Prot};
use unicorn_engine::Unicorn;

const CODE: u64 = 0x10_0000;
const DATA: u64 = 0x20_0000;
const DATA_SIZE: usize = 0x3000;
/// `svc #0`, the end of every run on Dynarmic.
const SVC: u32 = 0xD400_0001;

/// Holds `clrex; svc #0`: an exclusive access must not reach into the next program.
const RESET: u64 = 0x30_0000;
const CLREX: u32 = 0xD503_305F;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        // splitmix64
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    /// A lane of a vector: often a number floating-point code treats in a special way.
    fn lane(&mut self) -> u64 {
        const F64: [u64; 10] = [
            0, 1 << 63, 0x3FF0_0000_0000_0000, 0x7FF0_0000_0000_0000, 0xFFF0_0000_0000_0000,
            0x7FF8_0000_0000_1234, 0x7FF0_0000_0000_0001, 1, 0x7FEF_FFFF_FFFF_FFFF, 0x43E0_0000_0000_0000,
        ];
        const F32: [u32; 10] = [
            0, 1 << 31, 0x3F80_0000, 0x7F80_0000, 0xFF80_0000, 0x7FC0_1234, 0x7F80_0001, 1, 0x7F7F_FFFF,
            0x4F00_0000,
        ];
        match self.below(6) {
            0 | 1 => self.next(),
            2 => F64[self.below(10) as usize],
            3 => u64::from(F32[self.below(10) as usize]) << 32 | u64::from(F32[self.below(10) as usize]),
            4 => (f64::from(self.next() as i32) / 1000.0).to_bits(),
            _ => {
                let f = |r: &mut Self| u64::from((r.next() as i16 as f32 / 8.0).to_bits());
                f(self) << 32 | f(self)
            }
        }
    }
}

struct Pair {
    uc: Unicorn<'static, Option<u64>>,
    jit: DynarmicCpu,
}

#[derive(Debug, PartialEq)]
enum End {
    Done,
    Fault(u64),
    Illegal,
}

impl Pair {
    fn new() -> Self {
        let mut uc = Unicorn::new_with_data(Arch::ARM64, Mode::LITTLE_ENDIAN, None).unwrap();
        uc.ctl_set_cpu_model(unicorn_engine::Arm64CpuModel::MAX as i32).unwrap();
        let mut jit = DynarmicCpu::new().unwrap();
        for cpu in [&mut uc as &mut dyn CpuBackend, &mut jit] {
            cpu.mem_map(CODE, 0x1000, Prot::ALL).unwrap();
            cpu.mem_map(DATA, DATA_SIZE as u64, Prot::READ | Prot::WRITE).unwrap();
            cpu.mem_map(RESET, 0x1000, Prot::ALL).unwrap();
            cpu.mem_write(RESET, &[CLREX, SVC].map(u32::to_le_bytes).concat()).unwrap();
        }
        // Enable the FPU, as `CpuContext::init`.
        let enable: Vec<u8> = [0xD538_1040u32, 0xB26C_0400, 0xD518_1040, 0xD503_3FDF]
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect();
        uc.mem_write(CODE, &enable).unwrap();
        uc.emu_start(CODE, CODE + 16, 0, 0).unwrap();
        uc.add_mem_hook(HookType::MEM_INVALID, 1, 0, |uc, _, addr, _, _| {
            uc.get_data_mut().get_or_insert(addr);
            false
        })
        .unwrap();
        Self { uc, jit }
    }

    fn run(&mut self, insns: &[u32], state: &GenericCpuContext, data: &[u8]) -> [(End, GenericCpuContext, Vec<u8>); 2] {
        // Undefined instructions follow.
        let mut code: Vec<u8> = insns.iter().chain([&SVC]).flat_map(|i| i.to_le_bytes()).collect();
        code.resize(48, 0);
        let end = CODE + insns.len() as u64 * 4;
        self.uc.emu_start(RESET, RESET + 4, 0, 0).unwrap();
        assert!(matches!(self.jit.run_until_trap(RESET, 0, 0), RunStopReason::Svc { .. }));
        for cpu in [&mut self.uc as &mut dyn CpuBackend, &mut self.jit] {
            cpu.mem_write(CODE, &code).unwrap();
            cpu.mem_write(DATA, data).unwrap();
            restore_generic_context(cpu, state).unwrap();
        }
        *self.uc.get_data_mut() = None;
        self.uc.ctl_remove_cache(CODE, end + 4).unwrap();
        let res = self.uc.emu_start(CODE, end, 0, 0);
        let pc = self.uc.pc_read().unwrap();
        let fault = self.uc.get_data_mut().take();
        let uc_end = match (res, fault) {
            (Ok(()), _) => End::Done,
            _ if !(CODE..end).contains(&pc) => End::Done, // Branched to where no code is.
            (_, Some(addr)) => End::Fault(addr),
            _ => End::Illegal,
        };
        let jit_end = match self.jit.run_until_trap(CODE, 0, 0) {
            RunStopReason::Svc { .. } => {
                self.jit.reg_write(unicorn_engine::RegisterARM64::PC, end).unwrap();
                End::Done
            }
            RunStopReason::MemoryFault { pc, .. } | RunStopReason::IllegalInstruction { pc, .. }
                if !(CODE..end).contains(&pc) =>
            {
                End::Done
            }
            RunStopReason::MemoryFault { addr, .. } => End::Fault(addr),
            RunStopReason::IllegalInstruction { .. } => End::Illegal,
            other => panic!("{insns:08x?}: {other:?}"),
        };
        let uc = (uc_end, capture_generic_context(&self.uc).unwrap(), self.uc.mem_read_as_vec(DATA, DATA_SIZE).unwrap());
        let jit = (jit_end, capture_generic_context(&self.jit).unwrap(), CpuBackend::mem_read_as_vec(&self.jit, DATA, DATA_SIZE).unwrap());
        [uc, jit]
    }
}

fn differences([(ue, u, um), (je, j, jm)]: &[(End, GenericCpuContext, Vec<u8>); 2]) -> Vec<String> {
    let mut out = Vec::new();
    match (ue, je) {
        // An access that crosses into missing memory: the engines name either end of it.
        (End::Fault(a), End::Fault(b)) if a.abs_diff(*b) < 64 => {}
        _ if ue == je => {}
        _ => out.push(format!("end {ue:x?} / {je:x?}")),
    }
    for i in 0..31 {
        if u.x[i] != j.x[i] {
            out.push(format!("x{i} {:x} / {:x}", u.x[i], j.x[i]));
        }
    }
    for i in 0..32 {
        if u.q[i] != j.q[i] {
            out.push(format!("q{i} {:032x} / {:032x}", u.q[i], j.q[i]));
        }
    }
    for (name, a, b) in [
        ("sp", u.sp, j.sp),
        ("pc", u.pc, j.pc),
        ("nzcv", u.pstate, j.pstate),
        ("tpidr", u.tpidr_el0, j.tpidr_el0),
        ("fpcr", u.fpcr.into(), j.fpcr.into()),
    ] {
        if a != b {
            out.push(format!("{name} {a:x} / {b:x}"));
        }
    }
    if um != jm {
        let at = um.iter().zip(jm).position(|(a, b)| a != b).unwrap();
        out.push(format!("memory at +{at:x}"));
    }
    out
}

fn random_instruction(rng: &mut Rng) -> u32 {
    loop {
        // The top-level groups of A64, the larger ones more often.
        let op0 = [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 15, 7, 7, 15, 5, 13, 12, 4][rng.below(20) as usize];
        let insn = (rng.next() as u32 & !(15 << 25)) | op0 << 25;
        let is_exception = insn >> 24 == 0xD4;
        // MRS and MSR of what only a kernel or the clock has, and waiting for interrupts.
        let is_system = insn >> 22 == 0x354;
        // QEMU 5 compares the narrow ones without their sign.
        let is_signed_max_or_min = insn & 0x3F20_EC00 == 0x3820_4000 && insn >> 30 != 3;
        // What a store does whose load had another size, or was none, is open.
        let is_exclusive_store = insn & 0x3FC0_0000 == 0x0800_0000 && (insn >> 21 & 1 == 0 || insn >> 31 != 0);
        if !(is_exclusive_store || is_exception || is_system || is_signed_max_or_min || aborts_qemu(insn)) {
            return insn;
        }
    }
}

/// `RUNIDBG_ROUNDS` sets how many programs to try, `RUNIDBG_SEED` which ones.
#[test]
fn random_instructions_do_the_same() {
    let env = |name: &str, or: u64| std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(or);
    let mut rng = Rng(env("RUNIDBG_SEED", 1));
    let show = std::env::var_os("RUNIDBG_SHOW").is_some();
    let mut pair = Pair::new();
    let (mut bad, mut done) = (0u64, 0u64);
    for _ in 0..env("RUNIDBG_ROUNDS", 8_000) {
        let state = GenericCpuContext {
            x: std::array::from_fn(|_| match rng.below(4) {
                0 => rng.next(),
                1 => rng.below(64),
                _ => DATA + rng.below(DATA_SIZE as u64 / 16) * 16,
            }),
            sp: DATA + 0x1800 + rng.below(16) * 16,
            pc: CODE,
            pstate: rng.next() & 0xF000_0000,
            tpidr_el0: 0x1234,
            q: std::array::from_fn(|_| u128::from(rng.lane()) << 64 | u128::from(rng.lane())),
            // DN, FZ, RMode, FZ16.
            fpcr: if rng.below(3) == 0 { rng.next() as u32 & 0x07C8_0000 } else { 0 },
            fpsr: 0,
        };
        let mut data = vec![0u8; DATA_SIZE];
        for chunk in data.chunks_exact_mut(8) {
            chunk.copy_from_slice(&rng.lane().to_le_bytes());
        }
        // One instruction, or more of those that run alone, so that few of them end the program.
        let mut insns = vec![random_instruction(&mut rng)];
        if rng.below(2) == 0 {
            insns.clear();
            for _ in 0..200 {
                let insn = random_instruction(&mut rng);
                let is_branch = insn >> 26 & 7 == 5;
                if !is_branch && pair.run(&[insn], &state, &data)[1].0 == End::Done {
                    insns.push(insn);
                }
                if insns.len() == 6 {
                    break;
                }
            }
        }
        if show {
            eprintln!("TRY {insns:08x?}");
        }
        let res = pair.run(&insns, &state, &data);
        done += u64::from(res[0].0 == End::Done);
        let diff = differences(&res);
        if !diff.is_empty() {
            bad += 1;
            let insns: Vec<String> = insns.iter().map(|i| format!("{i:08x}")).collect();
            eprintln!("DIFF {} fpcr={:x} {}", insns.join("_"), state.fpcr, diff.join(", "));
        }
    }
    eprintln!("{done} programs ran to their end, {bad} differ");
    assert_eq!(bad, 0);
}

#[test]
fn atomic_maximum_of_signed_numbers() {
    let mut cpu = DynarmicCpu::new().unwrap();
    cpu.mem_map(CODE, 0x1000, Prot::ALL).unwrap();
    // ldsmax w1, w2, [x0]; ldsminh w1, w3, [x0]; svc #0
    let code = [0xB821_4002u32, 0x7821_5003, SVC];
    for (i, insn) in code.iter().enumerate() {
        cpu.mem_write(CODE + i as u64 * 4, &insn.to_le_bytes()).unwrap();
    }
    cpu.mem_write(CODE + 0x100, &5i32.to_le_bytes()).unwrap();
    cpu.reg_write(unicorn_engine::RegisterARM64::X0, CODE + 0x100).unwrap();
    cpu.reg_write(unicorn_engine::RegisterARM64::X1, -7i32 as u32 as u64).unwrap();
    assert!(matches!(cpu.run_until_trap(CODE, 0, 0), RunStopReason::Svc { .. }));
    assert_eq!(cpu.reg_read(unicorn_engine::RegisterARM64::X2).unwrap(), 5);
    assert_eq!(cpu.reg_read(unicorn_engine::RegisterARM64::X3).unwrap(), 5);
    assert_eq!(CpuBackend::mem_read_as_vec(&cpu, CODE + 0x100, 4).unwrap(), [0xF9, 0xFF, 0, 0]);
}

/// Runs `source` on a backend with a page of code (writable), one of data and one that is read-only.
fn run_on(backend: BackendKind, source: &str) -> (String, BackendKind) {
    let mut emu = AndroidEmulator::builder().backend(backend).build().unwrap();
    let mut mem = std::mem::replace(&mut emu.cpu_mut().get_data_mut().mem, MemoryManager::new(0, 0));
    for (at, prot) in [
        (CODE, Prot::ALL),
        (DATA, Prot::READ | Prot::WRITE),
        (DATA + 0x1000, Prot::READ),
    ] {
        mem.map_aligned(emu.cpu_mut(), at, 0x1000, prot).unwrap();
    }
    emu.cpu_mut().get_data_mut().mem = mem;
    let code = assemble(source, CODE).unwrap();
    emu.cpu_mut().mem_write(CODE, &code).unwrap();
    let res = match emu.call_address(CODE, &[DATA, 5]) {
        Ok(x0) => format!("{x0:x}"),
        Err(EmuError::GuestCrash(report)) => format!("crash at {:x}, x: {:x?}", report.pc, &report.x[..12]),
        Err(other) => format!("{other}"),
    };
    let data = emu.cpu().mem_read_as_vec(DATA, 0x2000).unwrap();
    (format!("{res} {:x?}", &data[..64]), emu.backend_kind())
}

#[test]
fn whole_programs_do_the_same() {
    // The bytes of `mov x0, #7; ret`.
    let patch = "movz w3, #0x00e0\nmovk w3, #0xd280, lsl #16\n";
    for (what, source, ends_on) in [
        // Both writes count although the third faults, and x4 does not change.
        (
            "a fault within a block",
            "str x1, [x0], #8\nstr x1, [x0], #8\nmov x4, #1\nldr x4, [x4]\nmov x4, #9\nstr x4, [x0]\nret\n".to_string(),
            BackendKind::Dynarmic,
        ),
        ("a write to a read-only page", "str x1, [x0, #8]\nstr x1, [x0, #0x1000]\nret\n".into(), BackendKind::Dynarmic),
        ("a breakpoint", "add x0, x0, #1\nbrk #1\nret\n".into(), BackendKind::Dynarmic),
        ("a system call with a number", "mov x8, #172\nsvc #0x1001\nret\n".into(), BackendKind::Dynarmic),
        // The second store has no reservation any more.
        (
            "an exclusive access",
            "ldxr x2, [x0]\nadd x2, x2, #3\nstxr w3, x2, [x0]\nstxr w4, x1, [x0]\n\
             ldaxr x5, [x0]\nstr x1, [x0]\nstlxr w6, x5, [x0]\nadd x0, x3, x4, lsl #8\nadd x0, x0, x6, lsl #16\nret\n".into(),
            BackendKind::Dynarmic,
        ),
        ("a jump to data", "br x0\n".into(), BackendKind::Dynarmic),
        // Runs `f` (at 0x40), changes its first instruction without any cache maintenance, runs it again.
        (
            "code that changes itself",
            format!(
                "mov x9, x30\nadr x10, #0x3c\nblr x10\nmov x11, x0\n{patch}str w3, [x10]\nblr x10\n\
                 add x0, x0, x11, lsl #8\nmov x30, x9\nret\nnop\nnop\nnop\nnop\nnop\nmov x0, #1\nret\n"
            ),
            BackendKind::Dynarmic,
        ),
    ] {
        let expected = run_on(BackendKind::Unicorn, &source).0;
        for backend in [BackendKind::Dynarmic, BackendKind::Auto] {
            let (got, on) = run_on(backend, &source);
            assert_eq!(got, expected, "{what} on {backend}");
            assert_eq!(on, ends_on, "{what} on {backend}");
        }
        eprintln!("{what}: {expected}");
    }
}

#[test]
fn auto_moves_to_unicorn_within_a_call() {
    let mut emu = AndroidEmulator::builder().backend(BackendKind::Auto).build().unwrap();
    emu.cpu_mut().mem_map(CODE, 0x1000, Prot::ALL).unwrap();
    let code = assemble("mov x9, #100\nadd x9, x9, x0\nnop\nadd x0, x9, x1\nret\n", CODE).unwrap();
    emu.cpu_mut().mem_write(CODE, &code).unwrap();
    assert_eq!(emu.call_address(CODE, &[1, 2]).unwrap(), 103);
    assert_eq!(emu.backend_kind(), BackendKind::Dynarmic);

    // `mrs x2, fpsr` in place of the `nop`. The page is known to the memory manager for the copy.
    let mut mem = std::mem::replace(&mut emu.cpu_mut().get_data_mut().mem, MemoryManager::new(0, 0));
    mem.map_aligned(emu.cpu_mut(), DATA, 0x1000, Prot::ALL).unwrap();
    emu.cpu_mut().get_data_mut().mem = mem;
    emu.cpu_mut().mem_write(DATA, &code).unwrap();
    emu.cpu_mut().mem_write(DATA + 8, &0xD53B_4422u32.to_le_bytes()).unwrap();
    assert_eq!(emu.call_address(DATA, &[1, 2]).unwrap(), 103);
    assert_eq!(emu.backend_kind(), BackendKind::Unicorn);

    let mut emu = AndroidEmulator::builder().backend(BackendKind::Auto).build().unwrap();
    emu.attach_tracer(0, u64::MAX).unwrap();
    assert_eq!(emu.backend_kind(), BackendKind::Unicorn);
}
