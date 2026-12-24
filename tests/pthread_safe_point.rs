//! Safe-point execution of never-joined guest threads (`ThreadMode::SafePoint`).

use runidbg_arm64_emu_tracer::good64::assemble;
use runidbg_arm64_emu_tracer::loader::HleBuiltin;
use runidbg_arm64_emu_tracer::memory::MemoryManager;
use runidbg_arm64_emu_tracer::os::{ThreadBudget, ThreadMode, ThreadOutcome};
use runidbg_arm64_emu_tracer::{AndroidEmulator, BackendKind, BackendWithData, CpuBackend};
use unicorn_engine::unicorn_const::Prot;
use unicorn_engine::RegisterARM64;

const CODE_BASE: u64 = 0x4900_0000;

struct Env {
    emu: AndroidEmulator,
    create: u64,
    join: u64,
    detach: u64,
    exit: u64,
    gettid: u64,
    usleep: u64,
    next_code: u64,
}

fn get_hle(emu: &mut AndroidEmulator, sym: &str) -> u64 {
    let builtin = HleBuiltin::from_symbol(sym).expect("known HLE symbol");
    let mut mem = std::mem::replace(
        &mut emu.cpu_mut().get_data_mut().mem,
        MemoryManager::new(0, 0),
    );
    let mut tramp = std::mem::take(&mut emu.cpu_mut().get_data_mut().trampolines);
    let addr = tramp
        .register(emu.cpu_mut(), &mut mem, sym, builtin)
        .expect("register HLE");
    emu.cpu_mut().get_data_mut().mem = mem;
    emu.cpu_mut().get_data_mut().trampolines = tramp;
    addr
}

fn env_with(mode: ThreadMode, backend: BackendKind) -> Env {
    let mut emu = AndroidEmulator::builder()
        .backend(backend)
        .thread_mode(mode)
        .build()
        .unwrap();
    emu.cpu_mut()
        .mem_map(CODE_BASE, 0x10000, Prot::READ | Prot::WRITE | Prot::EXEC)
        .unwrap();
    let create = get_hle(&mut emu, "pthread_create");
    let join = get_hle(&mut emu, "pthread_join");
    let detach = get_hle(&mut emu, "pthread_detach");
    let exit = get_hle(&mut emu, "pthread_exit");
    let gettid = get_hle(&mut emu, "gettid");
    let usleep = get_hle(&mut emu, "usleep");
    Env {
        emu,
        create,
        join,
        detach,
        exit,
        gettid,
        usleep,
        next_code: CODE_BASE,
    }
}

fn env(mode: ThreadMode) -> Env {
    env_with(mode, BackendKind::Unicorn)
}

/// `mov xN, #imm64` as an explicit movz/movk sequence.
fn mov64(reg: &str, v: u64) -> String {
    format!(
        "movz {reg}, #0x{:x}\nmovk {reg}, #0x{:x}, lsl #16\nmovk {reg}, #0x{:x}, lsl #32\nmovk {reg}, #0x{:x}, lsl #48\n",
        v & 0xffff,
        (v >> 16) & 0xffff,
        (v >> 32) & 0xffff,
        (v >> 48) & 0xffff
    )
}

impl Env {
    fn asm(&mut self, src: &str) -> u64 {
        let pc = self.next_code;
        let bytes = assemble(src, pc).expect("assemble");
        self.emu.cpu_mut().mem_write(pc, &bytes).unwrap();
        self.next_code = (pc + bytes.len() as u64 + 0x3f) & !0x3f;
        pc
    }

    fn alloc(&mut self, size: u64) -> u64 {
        let p = self.emu.cpu_mut().get_data_mut().mem.alloc_heap(size).unwrap();
        self.emu.cpu_mut().mem_write(p, &vec![0u8; size as usize]).unwrap();
        p
    }

    fn read_u64(&self, addr: u64) -> u64 {
        let mut b = [0u8; 8];
        self.emu.cpu().mem_read(addr, &mut b).unwrap();
        u64::from_le_bytes(b)
    }

    /// `main(buf)`: `pthread_create(&t, NULL, worker, buf)`; optionally `pthread_detach(t)`;
    /// stores `t` at `buf+0x18`; returns 7.
    fn main_creating(&mut self, worker: u64, detach: bool) -> u64 {
        let mut src = String::new();
        src += "stp x29, x30, [sp, #-32]!\nmov x29, sp\nstr x19, [sp, #16]\nmov x19, x0\n";
        src += "add x0, sp, #24\nmov x1, #0\n";
        src += &mov64("x2", worker);
        src += "mov x3, x19\n";
        src += &mov64("x9", self.create);
        src += "blr x9\n";
        src += "ldr x0, [sp, #24]\nstr x0, [x19, #0x18]\n";
        if detach {
            src += &mov64("x9", self.detach);
            src += "blr x9\n";
        }
        src += "mov x0, #7\nldr x19, [sp, #16]\nldp x29, x30, [sp], #32\nret\n";
        self.asm(&src)
    }

    /// `worker(buf)`: `buf[0] = 0x5a5a; buf[8] = gettid(); return 0x77`.
    fn worker_store(&mut self) -> u64 {
        let mut src = String::new();
        src += "stp x29, x30, [sp, #-32]!\nstr x19, [sp, #16]\nmov x19, x0\n";
        src += "movz x1, #0x5a5a\nstr x1, [x19]\n";
        src += &mov64("x9", self.gettid);
        src += "blr x9\nstr x0, [x19, #8]\n";
        src += "mov x0, #0x77\nldr x19, [sp, #16]\nldp x29, x30, [sp], #32\nret\n";
        self.asm(&src)
    }
}

#[test]
fn detached_thread_runs_at_safe_point_with_own_tid() {
    let mut e = env(ThreadMode::SafePoint);
    let worker = e.worker_store();
    let main = e.main_creating(worker, true);
    let buf = e.alloc(0x40);
    let main_tid = e.emu.vfs().tid as u64;

    let ret = e.emu.call_address(main, &[buf]).unwrap();
    assert_eq!(ret, 7, "outer call result must be preserved");
    assert_eq!(e.read_u64(buf), 0x5a5a, "thread side effect visible after safe point");
    let t = e.read_u64(buf + 0x18);
    let tid = e.read_u64(buf + 8);
    assert_eq!(tid, main_tid + 1, "gettid() inside the thread reports its own tid");
    assert_eq!(e.emu.vfs().tid as u64, main_tid, "main tid restored");

    let reports = e.emu.thread_reports();
    assert_eq!(reports.len(), 1);
    assert_eq!(reports[0].tid, tid);
    assert!(reports[0].detached);
    assert_eq!(reports[0].outcome, ThreadOutcome::Returned { retval: 0x77 });
    assert_eq!(e.emu.pending_thread_count(), 0);

    // The detached thread is gone after it finished: a late join does not block.
    let ret_slot = e.alloc(8);
    assert_eq!(e.emu.call_address(e.join, &[t, ret_slot]).unwrap(), 0);
}

#[test]
fn join_on_detached_pending_thread_is_einval() {
    let mut e = env(ThreadMode::SafePoint);
    let worker = e.worker_store();
    // main(buf): pthread_create(&t, 0, worker, buf); pthread_detach(t); buf[0x28] = pthread_join(t, 0)
    let mut src = String::new();
    src += "stp x29, x30, [sp, #-32]!\nstr x19, [sp, #16]\nmov x19, x0\nadd x0, sp, #24\nmov x1, #0\n";
    src += &mov64("x2", worker);
    src += "mov x3, x19\n";
    src += &mov64("x9", e.create);
    src += "blr x9\nldr x0, [sp, #24]\n";
    src += &mov64("x9", e.detach);
    src += "blr x9\nldr x0, [sp, #24]\nmov x1, #0\n";
    src += &mov64("x9", e.join);
    src += "blr x9\nstr x0, [x19, #0x28]\nmov x0, #7\nldr x19, [sp, #16]\nldp x29, x30, [sp], #32\nret\n";
    let main = e.asm(&src);
    let buf = e.alloc(0x40);
    assert_eq!(e.emu.call_address(main, &[buf]).unwrap(), 7);
    assert_eq!(e.read_u64(buf + 0x28), 22, "EINVAL");
    assert_eq!(e.read_u64(buf), 0x5a5a, "detached thread still ran at the safe point");
}

#[test]
fn join_after_safe_point_run_returns_stored_retval() {
    let mut e = env(ThreadMode::SafePoint);
    let worker = e.worker_store();
    let buf = e.alloc(0x40);
    let tid_ptr = e.alloc(8);
    // pthread_create called directly by the host: the thread runs when that call returns.
    assert_eq!(e.emu.call_address(e.create, &[tid_ptr, 0, worker, buf]).unwrap(), 0);
    assert_eq!(e.read_u64(buf), 0x5a5a);
    let t = e.read_u64(tid_ptr);
    let ret_slot = e.alloc(8);
    assert_eq!(e.emu.call_address(e.join, &[t, ret_slot]).unwrap(), 0);
    assert_eq!(e.read_u64(ret_slot), 0x77);
}

#[test]
fn infinite_loop_thread_is_bounded_by_budget() {
    let mut e = env(ThreadMode::SafePoint);
    e.emu.set_thread_budget(ThreadBudget {
        max_instructions: 200_000,
        timeout_us: 10_000_000,
        ..ThreadBudget::default()
    });
    e.emu.set_execution_limits(20_000_000, 50_000_000);
    // while (1) { usleep(1000); }   (HLE call inside the loop)
    let mut src = String::new();
    src += "loop:\nmov x0, #1000\n";
    src += &mov64("x9", e.usleep);
    src += "blr x9\nb loop\n";
    let spin_hle = e.asm(&src);
    // tight `b .`
    let spin = e.asm("spin:\nb spin\n");
    let main1 = e.main_creating(spin_hle, true);
    let main2 = e.main_creating(spin, false);
    let buf = e.alloc(0x40);

    let t0 = std::time::Instant::now();
    assert_eq!(e.emu.call_address(main1, &[buf]).unwrap(), 7);
    assert_eq!(e.emu.call_address(main2, &[buf]).unwrap(), 7);
    assert!(t0.elapsed().as_secs() < 10, "budget must bound the daemon threads");
    assert_eq!(e.emu.execution_limits(), (20_000_000, 50_000_000), "outer limits restored");
    assert!(e.emu.last_crash().is_none(), "thread timeout must not leak into last_crash");

    let reports = e.emu.thread_reports();
    assert_eq!(reports.len(), 2);
    for r in reports {
        assert!(
            matches!(r.outcome, ThreadOutcome::BudgetExhausted { .. }),
            "{r}"
        );
    }
    // The emulator keeps working afterwards; a join on the abandoned thread does not block.
    let t2 = e.read_u64(buf + 0x18);
    let ret_slot = e.alloc(8);
    assert_eq!(e.emu.call_address(e.join, &[t2, ret_slot]).unwrap(), 0);
    let worker = e.worker_store();
    let main3 = e.main_creating(worker, true);
    let buf2 = e.alloc(0x40);
    assert_eq!(e.emu.call_address(main3, &[buf2]).unwrap(), 7);
    assert_eq!(e.read_u64(buf2), 0x5a5a);
}

#[test]
fn pthread_exit_from_detached_thread_ends_it_cleanly() {
    let mut e = env(ThreadMode::SafePoint);
    // inner(arg): buf[0] = 1; pthread_exit(arg + 0x99)   (called one frame deep)
    let mut inner = String::new();
    inner += "stp x29, x30, [sp, #-16]!\nmov x1, #1\nstr x1, [x0]\nadd x0, x0, #0x99\n";
    inner += &mov64("x9", e.exit);
    inner += "blr x9\nbrk #0\n";
    let inner = e.asm(&inner);
    let mut worker = String::new();
    worker += "stp x29, x30, [sp, #-16]!\n";
    worker += &mov64("x9", inner);
    worker += "blr x9\nbrk #0\n";
    let worker = e.asm(&worker);
    // main keeps a callee-saved value across the thread run.
    let main = e.main_creating(worker, true);
    let buf = e.alloc(0x40);
    e.emu.set_execution_limits(5_000_000, 10_000_000);
    assert_eq!(e.emu.call_address(main, &[buf]).unwrap(), 7);
    assert_eq!(e.read_u64(buf), 1);
    let r = &e.emu.thread_reports()[0];
    assert_eq!(r.outcome, ThreadOutcome::Exited { retval: buf + 0x99 });
    // Registers of the interrupted context are restored.
    assert_eq!(e.emu.cpu().reg_read(RegisterARM64::X0).unwrap(), 7);
}

#[test]
fn pthread_exit_outside_join_frame_returns_from_host_call() {
    let mut e = env(ThreadMode::JoinOnly);
    let mut src = String::new();
    src += "add x0, x0, #0x200\n";
    src += &mov64("x9", e.exit);
    src += "br x9\n";
    let routine = e.asm(&src);
    e.emu.set_execution_limits(5_000_000, 10_000_000);
    // Thread routine invoked directly by the host (no pthread_create frame).
    assert_eq!(e.emu.call_address(routine, &[0x33]).unwrap(), 0x233);
    // The emulator stays usable.
    assert_eq!(e.emu.call_address(routine, &[0x10]).unwrap(), 0x210);
}

#[test]
fn threads_run_in_creation_order_including_nested_creations() {
    let mut e = env(ThreadMode::SafePoint);
    let log = e.alloc(0x100);
    // appender(id): log[count++] = id   (log[0] = count)
    let mut app = String::new();
    app += &mov64("x9", log);
    app += "ldr x1, [x9]\nadd x2, x9, #8\nstr x0, [x2, x1, lsl #3]\nadd x1, x1, #1\nstr x1, [x9]\nmov x0, #0\nret\n";
    let appender = e.asm(&app);
    // spawner(id): pthread_create(&t, 0, appender, id + 100); appender(id)
    let mut sp = String::new();
    sp += "stp x29, x30, [sp, #-32]!\nstr x19, [sp, #16]\nmov x19, x0\nadd x0, sp, #24\nmov x1, #0\n";
    sp += &mov64("x2", appender);
    sp += "add x3, x19, #100\n";
    sp += &mov64("x9", e.create);
    sp += "blr x9\nmov x0, x19\n";
    sp += &mov64("x9", appender);
    sp += "blr x9\nmov x0, #0\nldr x19, [sp, #16]\nldp x29, x30, [sp], #32\nret\n";
    let spawner = e.asm(&sp);
    // main: create spawner(1), appender(2), spawner(3)
    let mut m = String::new();
    m += "stp x29, x30, [sp, #-32]!\n";
    for (routine, arg) in [(spawner, 1u64), (appender, 2), (spawner, 3)] {
        m += "add x0, sp, #24\nmov x1, #0\n";
        m += &mov64("x2", routine);
        m += &format!("mov x3, #{arg}\n");
        m += &mov64("x9", e.create);
        m += "blr x9\n";
    }
    m += "mov x0, #5\nldp x29, x30, [sp], #32\nret\n";
    let main = e.asm(&m);
    assert_eq!(e.emu.call_address(main, &[]).unwrap(), 5);
    let n = e.read_u64(log);
    let seq: Vec<u64> = (0..n).map(|i| e.read_u64(log + 8 + i * 8)).collect();
    // creation (tid) order: spawner(1), appender(2), spawner(3), then the threads they created.
    assert_eq!(seq, vec![1, 2, 3, 101, 103]);
    assert_eq!(e.emu.thread_reports().len(), 5);
}

#[test]
fn join_only_mode_keeps_legacy_semantics() {
    let mut e = env(ThreadMode::JoinOnly);
    let worker = e.worker_store();
    let main = e.main_creating(worker, false);
    let buf = e.alloc(0x40);
    assert_eq!(e.emu.call_address(main, &[buf]).unwrap(), 7);
    assert_eq!(e.read_u64(buf), 0, "join-only: thread has not run yet");
    assert_eq!(e.emu.pending_thread_count(), 1);
    let t = e.read_u64(buf + 0x18);
    let ret_slot = e.alloc(8);
    assert_eq!(e.emu.call_address(e.join, &[t, ret_slot]).unwrap(), 0);
    assert_eq!(e.read_u64(ret_slot), 0x77);
    assert_eq!(e.read_u64(buf), 0x5a5a);
    assert!(e.emu.thread_reports().is_empty());

    // detach drops a pending thread in the legacy model.
    let main_d = e.main_creating(worker, true);
    let buf2 = e.alloc(0x40);
    assert_eq!(e.emu.call_address(main_d, &[buf2]).unwrap(), 7);
    assert_eq!(e.emu.pending_thread_count(), 0);
    assert_eq!(e.read_u64(buf2), 0);
}

#[test]
fn join_inside_thread_runs_pending_thread_on_demand() {
    let mut e = env(ThreadMode::SafePoint);
    let worker = e.worker_store();
    // joiner(buf): pthread_create(&t, 0, worker, buf); pthread_join(t, &ret); buf[0x20] = ret
    let mut j = String::new();
    j += "stp x29, x30, [sp, #-48]!\nstr x19, [sp, #16]\nmov x19, x0\nadd x0, sp, #24\nmov x1, #0\n";
    j += &mov64("x2", worker);
    j += "mov x3, x19\n";
    j += &mov64("x9", e.create);
    j += "blr x9\nldr x0, [sp, #24]\nadd x1, sp, #32\n";
    j += &mov64("x9", e.join);
    j += "blr x9\nldr x1, [sp, #32]\nstr x1, [x19, #0x20]\nmov x0, #0x55\nldr x19, [sp, #16]\nldp x29, x30, [sp], #48\nret\n";
    let joiner = e.asm(&j);
    let main = e.main_creating(joiner, true);
    let buf = e.alloc(0x40);
    assert_eq!(e.emu.call_address(main, &[buf]).unwrap(), 7);
    assert_eq!(e.read_u64(buf), 0x5a5a);
    assert_eq!(e.read_u64(buf + 0x20), 0x77);
    let reports = e.emu.thread_reports();
    assert_eq!(reports.len(), 1, "the joined worker ran inside the joiner");
    assert_eq!(reports[0].outcome, ThreadOutcome::Returned { retval: 0x55 });
}

#[cfg(feature = "dynarmic")]
#[test]
fn safe_point_threads_on_dynarmic() {
    let mut e = env_with(ThreadMode::SafePoint, BackendKind::Dynarmic);
    let worker = e.worker_store();
    let main = e.main_creating(worker, true);
    let buf = e.alloc(0x40);
    assert_eq!(e.emu.call_address(main, &[buf]).unwrap(), 7);
    assert_eq!(e.read_u64(buf), 0x5a5a);
    let spin = e.asm("spin:\nb spin\n");
    e.emu.set_thread_budget(ThreadBudget {
        max_instructions: 200_000,
        timeout_us: 500_000,
        ..ThreadBudget::default()
    });
    let main2 = e.main_creating(spin, true);
    assert_eq!(e.emu.call_address(main2, &[buf]).unwrap(), 7);
    assert!(matches!(
        e.emu.thread_reports()[1].outcome,
        ThreadOutcome::BudgetExhausted { .. }
    ));
}
