//! Delivery of signals to guest handlers, with the stack frame the arm64 kernel builds.

use unicorn_engine::RegisterARM64;

use super::process::{PendingSignal, ProcessState, SignalCause};
use crate::backend::{capture_generic_context, restore_generic_context, CpuBackend};

pub const SIGKILL: i32 = 9;
pub const SIGSTOP: i32 = 19;
pub const SIGSYS: i32 = 31;

const SA_ONSTACK: u64 = 0x0800_0000;
const SA_RESTORER: u64 = 0x0400_0000;
const SA_NODEFER: u64 = 0x4000_0000;
const SA_RESETHAND: u64 = 0x8000_0000;

// `struct rt_sigframe`: siginfo, then ucontext.
const SIGINFO_SIZE: usize = 128;
const UC_SIGMASK: usize = SIGINFO_SIZE + 40;
const UC_MCONTEXT: usize = SIGINFO_SIZE + 176;
const MC_REGS: usize = UC_MCONTEXT + 8;
const MC_FPSIMD: usize = UC_MCONTEXT + 288;
const FRAME_SIZE: usize = MC_FPSIMD + 4096;
const FPSIMD_MAGIC: u32 = 0x4650_8001;

/// Code a handler returns to when its action has no `sa_restorer`: `mov x8, #139; svc #0`.
pub const SIGRETURN_CODE: [u32; 2] = [0xD280_1168, 0xD400_0001];

/// Runs the next deliverable signal, if any: builds its frame and points the CPU at the handler.
/// `resume` is the state the interrupted code continues with, as `(pc, x0)`.
///
/// A signal without a handler is dropped, except `SIGSYS` from seccomp, which kills the process.
pub fn deliver_pending<B: CpuBackend + ?Sized>(
    uc: &mut B,
    state: &mut ProcessState,
    resume: (u64, u64),
) -> bool {
    loop {
        let mask = state.sigmask;
        let blocked = |s: &PendingSignal| {
            mask >> (s.signo - 1) & 1 != 0 && !matches!(s.cause, SignalCause::Seccomp { .. })
        };
        let Some(next) = state.pending_signals.iter().position(|s| !blocked(s)) else {
            return false;
        };
        let sig = state.pending_signals.remove(next);
        let action = state.sigactions.get(&sig.signo).copied().unwrap_or_default();
        let forced = matches!(sig.cause, SignalCause::Seccomp { .. });
        if action.handler > 1 && !(forced && mask >> (sig.signo - 1) & 1 != 0) {
            if push_frame(uc, state, &sig, resume).is_some() {
                return true;
            }
            state.fatal = Some(format!("signal {}: no room for its frame", sig.signo));
        } else if let SignalCause::Seccomp { nr, .. } = sig.cause {
            state.child_gets_signal(sig.signo);
            state.fatal = Some(format!(
                "SIGSYS (SYS_SECCOMP): a seccomp filter refuses system call {nr} and there is no handler"
            ));
        } else if action.handler == 0 && state.child_gets_signal(sig.signo) {
            tracing::debug!(target: "runidbg::signal", signo = sig.signo, "ends the forked child");
        } else {
            tracing::debug!(target: "runidbg::signal", signo = sig.signo, "dropped: no handler");
            continue;
        }
        let _ = uc.stop();
        return false;
    }
}

fn push_frame<B: CpuBackend + ?Sized>(
    uc: &mut B,
    state: &mut ProcessState,
    sig: &PendingSignal,
    (pc, x0): (u64, u64),
) -> Option<()> {
    let mut ctx = capture_generic_context(uc).ok()?;
    ctx.x[0] = x0;
    ctx.pc = pc;
    let action = *state.sigactions.get(&sig.signo)?;

    let mut frame = vec![0u8; FRAME_SIZE];
    let mut put32 = |off: usize, v: u32| frame[off..off + 4].copy_from_slice(&v.to_le_bytes());
    put32(0, sig.signo as u32);
    put32(8, sig.code as u32);
    match &sig.cause {
        SignalCause::Sent { pid, uid } => {
            put32(16, *pid);
            put32(20, *uid);
        }
        SignalCause::Seccomp { nr, ip, args, data } => {
            put32(4, u32::from(*data));
            // The registers are those of the refused call: its handler answers it through `x0`.
            ctx.x[..6].copy_from_slice(args);
            ctx.x[8] = *nr;
            put32(16, *ip as u32);
            put32(20, (ip >> 32) as u32);
            put32(24, *nr as u32);
            put32(28, 0xC000_00B7); // AUDIT_ARCH_AARCH64
        }
    }
    put32(MC_FPSIMD, FPSIMD_MAGIC);
    put32(MC_FPSIMD + 4, 528);
    put32(MC_FPSIMD + 8, ctx.fpsr);
    put32(MC_FPSIMD + 12, ctx.fpcr);
    let (alt_sp, alt_flags, alt_size) = state.altstack;
    put32(SIGINFO_SIZE + 24, alt_flags);
    let mut put64 = |off: usize, v: u64| frame[off..off + 8].copy_from_slice(&v.to_le_bytes());
    put64(SIGINFO_SIZE + 16, alt_sp);
    put64(SIGINFO_SIZE + 32, alt_size);
    put64(UC_SIGMASK, state.sigmask);
    for (i, &v) in ctx.x.iter().enumerate() {
        put64(MC_REGS + i * 8, v);
    }
    put64(MC_REGS + 31 * 8, ctx.sp);
    put64(MC_REGS + 32 * 8, ctx.pc);
    put64(MC_REGS + 33 * 8, ctx.pstate);
    for (i, q) in ctx.q.iter().enumerate() {
        frame[MC_FPSIMD + 16 + i * 16..][..16].copy_from_slice(&q.to_le_bytes());
    }

    let on_alt = alt_size != 0 && (alt_sp..alt_sp.wrapping_add(alt_size)).contains(&ctx.sp);
    let top = if action.flags & SA_ONSTACK != 0 && alt_flags & 2 == 0 && !on_alt {
        alt_sp + alt_size
    } else {
        ctx.sp
    };
    // The frame record (fp, lr) lies above the signal frame, so that unwinders walk through it.
    let record = top.checked_sub(16)? & !15;
    let sp = record.checked_sub(FRAME_SIZE as u64)? & !15;
    let mut link = [0u8; 16];
    link[..8].copy_from_slice(&ctx.x[29].to_le_bytes());
    link[8..].copy_from_slice(&ctx.x[30].to_le_bytes());
    uc.mem_write(record, &link).ok()?;
    uc.mem_write(sp, &frame).ok()?;

    let restorer = match action.flags & SA_RESTORER {
        0 => crate::loader::trampoline::SIGRETURN_STUB_ADDR,
        _ => action.restorer,
    };
    let info = sp;
    for (reg, val) in [
        (RegisterARM64::X0, sig.signo as u64),
        (RegisterARM64::X1, info),
        (RegisterARM64::X2, info + SIGINFO_SIZE as u64),
        (RegisterARM64::X29, record),
        (RegisterARM64::X30, restorer),
        (RegisterARM64::SP, sp),
        (RegisterARM64::PC, action.handler),
    ] {
        uc.reg_write(reg, val).ok()?;
    }

    state.sigmask |= action.mask;
    if action.flags & SA_NODEFER == 0 {
        state.sigmask |= 1 << (sig.signo - 1);
    }
    state.sigmask &= !(1 << (SIGKILL - 1) | 1 << (SIGSTOP - 1));
    if action.flags & SA_RESETHAND != 0 {
        state.sigactions.remove(&sig.signo);
    }
    Some(())
}

/// `rt_sigreturn`: takes the state back from the frame at `SP`, changes by the handler included.
/// Returns `x0`; `None` when there is no frame.
pub fn sigreturn<B: CpuBackend + ?Sized>(uc: &mut B, state: &mut ProcessState) -> Option<u64> {
    let sp = uc.reg_read(RegisterARM64::SP).ok()?;
    let mut frame = vec![0u8; FRAME_SIZE];
    uc.mem_read(sp, &mut frame).ok()?;
    let word = |off: usize| u64::from_le_bytes(frame[off..off + 8].try_into().unwrap());
    let mut ctx = capture_generic_context(uc).ok()?;
    for (i, slot) in ctx.x.iter_mut().enumerate() {
        *slot = word(MC_REGS + i * 8);
    }
    ctx.sp = word(MC_REGS + 31 * 8);
    ctx.pc = word(MC_REGS + 32 * 8);
    ctx.pstate = word(MC_REGS + 33 * 8);
    if word(MC_FPSIMD) as u32 == FPSIMD_MAGIC {
        ctx.fpsr = word(MC_FPSIMD + 8) as u32;
        ctx.fpcr = (word(MC_FPSIMD + 8) >> 32) as u32;
        for (i, q) in ctx.q.iter_mut().enumerate() {
            *q = u128::from_le_bytes(frame[MC_FPSIMD + 16 + i * 16..][..16].try_into().unwrap());
        }
    }
    restore_generic_context(uc, &ctx).ok()?;
    state.sigmask = word(UC_SIGMASK) & !(1 << (SIGKILL - 1) | 1 << (SIGSTOP - 1));
    Some(ctx.x[0])
}
