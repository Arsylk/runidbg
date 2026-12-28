//! End-to-end tests for `ThreadMode::Cooperative` (deterministic M:1 cooperative scheduler):
//! mutex/condvar producer-consumer, raw `SYS_CLONE` + `SYS_FUTEX` + `CLONE_CHILD_CLEARTID` +
//! `SYS_EXIT`, POSIX semaphores + per-TID `pthread_key_*` isolation, virtual-clock sleeping
//! daemons, quantum preemption on busy-wait spinlocks, and deadlock diagnostics.

use runidbg_arm64_emu_tracer::good64::assemble;
use runidbg_arm64_emu_tracer::loader::HleBuiltin;
use runidbg_arm64_emu_tracer::memory::MemoryManager;
use runidbg_arm64_emu_tracer::os::{ThreadBudget, ThreadMode};
use runidbg_arm64_emu_tracer::{AndroidEmulator, BackendKind, BackendWithData, CpuBackend};
use unicorn_engine::unicorn_const::Prot;

const CODE_BASE: u64 = 0x4900_0000;

struct CoopEnv {
    emu: AndroidEmulator,
    next_code: u64,
}

impl CoopEnv {
    fn new(backend: BackendKind) -> Self {
        let mut emu = AndroidEmulator::builder()
            .backend(backend)
            .thread_mode(ThreadMode::Cooperative)
            .build()
            .unwrap();
        emu.cpu_mut()
            .mem_map(CODE_BASE, 0x20000, Prot::READ | Prot::WRITE | Prot::EXEC)
            .unwrap();
        Self {
            emu,
            next_code: CODE_BASE,
        }
    }

    fn hle(&mut self, sym: &str) -> u64 {
        let builtin = HleBuiltin::from_symbol(sym).unwrap_or_else(|| panic!("unknown HLE {sym}"));
        let mut mem = std::mem::replace(
            &mut self.emu.cpu_mut().get_data_mut().mem,
            MemoryManager::new(0, 0),
        );
        let mut tramp = std::mem::take(&mut self.emu.cpu_mut().get_data_mut().trampolines);
        let addr = tramp
            .register(self.emu.cpu_mut(), &mut mem, sym, builtin)
            .expect("register HLE");
        self.emu.cpu_mut().get_data_mut().mem = mem;
        self.emu.cpu_mut().get_data_mut().trampolines = tramp;
        addr
    }

    fn asm(&mut self, src: &str) -> u64 {
        let pc = self.next_code;
        let bytes = assemble(src, pc).unwrap_or_else(|e| panic!("asm failed: {e}\n{src}"));
        self.emu.cpu_mut().mem_write(pc, &bytes).unwrap();
        self.next_code = (pc + bytes.len() as u64 + 0x3f) & !0x3f;
        pc
    }

    fn alloc(&mut self, size: u64) -> u64 {
        let p = self.emu.cpu_mut().get_data_mut().mem.alloc_heap(size).unwrap();
        self.emu
            .cpu_mut()
            .mem_write(p, &vec![0u8; size as usize])
            .unwrap();
        p
    }

    fn read_u64(&self, addr: u64) -> u64 {
        let mut b = [0u8; 8];
        self.emu.cpu().mem_read(addr, &mut b).unwrap();
        u64::from_le_bytes(b)
    }

    fn read_u32(&self, addr: u64) -> u32 {
        let mut b = [0u8; 4];
        self.emu.cpu().mem_read(addr, &mut b).unwrap();
        u32::from_le_bytes(b)
    }
}

fn mov64(reg: &str, v: u64) -> String {
    format!(
        "movz {reg}, #0x{:x}\nmovk {reg}, #0x{:x}, lsl #16\nmovk {reg}, #0x{:x}, lsl #32\nmovk {reg}, #0x{:x}, lsl #48\n",
        v & 0xffff,
        (v >> 16) & 0xffff,
        (v >> 32) & 0xffff,
        (v >> 48) & 0xffff
    )
}

fn run_producer_consumer(backend: BackendKind) {
    let mut e = CoopEnv::new(backend);
    let p_create = e.hle("pthread_create");
    let p_join = e.hle("pthread_join");
    let m_init = e.hle("pthread_mutex_init");
    let m_lock = e.hle("pthread_mutex_lock");
    let m_unlock = e.hle("pthread_mutex_unlock");
    let c_init = e.hle("pthread_cond_init");
    let c_wait = e.hle("pthread_cond_wait");
    let c_signal = e.hle("pthread_cond_signal");

    // producer(buf): lock(buf); payload=0xcafe1234; ready=1; signal(buf+0x40); unlock(buf); ret 0x99
    let mut prod = String::new();
    prod += "stp x29, x30, [sp, #-32]!\nstr x19, [sp, #16]\nmov x19, x0\n";
    prod += "mov x0, x19\n";
    prod += &mov64("x9", m_lock);
    prod += "blr x9\n";
    prod += "movz x1, #0x1234\nmovk x1, #0xcafe, lsl #16\nstr x1, [x19, #0x88]\n";
    prod += "mov x1, #1\nstr x1, [x19, #0x80]\n";
    prod += "add x0, x19, #0x40\n";
    prod += &mov64("x9", c_signal);
    prod += "blr x9\n";
    prod += "mov x0, x19\n";
    prod += &mov64("x9", m_unlock);
    prod += "blr x9\n";
    prod += "mov x0, #0x99\nldr x19, [sp, #16]\nldp x29, x30, [sp], #32\nret\n";
    let prod_pc = e.asm(&prod);

    // main(buf): init mutex/cond; create(prod, buf); lock; while(!ready) wait(cond, mutex);
    //            unlock; join(t, &buf[0x90]); return buf[0x88]
    let mut main = String::new();
    main += "stp x29, x30, [sp, #-48]!\nstr x19, [sp, #16]\nmov x19, x0\n";
    main += "mov x0, x19\nmov x1, #0\n";
    main += &mov64("x9", m_init);
    main += "blr x9\n";
    main += "add x0, x19, #0x40\nmov x1, #0\n";
    main += &mov64("x9", c_init);
    main += "blr x9\n";
    main += "add x0, sp, #24\nmov x1, #0\n";
    main += &mov64("x2", prod_pc);
    main += "mov x3, x19\n";
    main += &mov64("x9", p_create);
    main += "blr x9\n";
    main += "mov x0, x19\n";
    main += &mov64("x9", m_lock);
    main += "blr x9\n";
    main += "wait_loop:\nldr x1, [x19, #0x80]\ncbnz x1, got_it\n";
    main += "add x0, x19, #0x40\nmov x1, x19\n";
    main += &mov64("x9", c_wait);
    main += "blr x9\nb wait_loop\n";
    main += "got_it:\nmov x0, x19\n";
    main += &mov64("x9", m_unlock);
    main += "blr x9\n";
    main += "ldr x0, [sp, #24]\nadd x1, x19, #0x90\n";
    main += &mov64("x9", p_join);
    main += "blr x9\n";
    main += "ldr x0, [x19, #0x88]\nldr x19, [sp, #16]\nldp x29, x30, [sp], #48\nret\n";
    let main_pc = e.asm(&main);

    let buf = e.alloc(0x100);
    let ret = e.emu.call_address(main_pc, &[buf]).unwrap();
    assert_eq!(ret, 0xcafe_1234, "producer payload must reach consumer via cond_wait");
    assert_eq!(e.read_u64(buf + 0x90), 0x99, "pthread_join must receive producer retval");
}

#[test]
fn producer_consumer_mutex_and_cond_wait_unicorn() {
    run_producer_consumer(BackendKind::Unicorn);
}

#[cfg(feature = "dynarmic")]
#[test]
fn producer_consumer_mutex_and_cond_wait_dynarmic() {
    run_producer_consumer(BackendKind::Dynarmic);
}

#[test]
fn raw_futex_wait_wake_and_clone_cleartid() {
    let mut e = CoopEnv::new(BackendKind::Unicorn);
    let buf = e.alloc(0x100);
    let child_stack_base = e.alloc(0x10000);
    let child_stack_top = (child_stack_base + 0x10000 - 0x40) & !0xf;

    // CLONE_VM | CLONE_SIGHAND | CLONE_THREAD | CLONE_PARENT_SETTID | CLONE_CHILD_CLEARTID | CLONE_CHILD_SETTID
    let flags: u64 = 0x0000_0100 | 0x0000_0800 | 0x0001_0000 | 0x0010_0000 | 0x0020_0000 | 0x0100_0000;

    // main(buf, child_stack_top):
    //   tid = clone(flags, child_stack_top, buf+4, 0, buf+4)
    //   if tid == 0:  // child
    //     *(u64*)(buf+8) = 0xbeef4242
    //     *(u32*)(buf+0) = 1
    //     futex(buf+0, FUTEX_WAKE=1, 1, 0, 0, 0)
    //     exit(0)
    //   else:         // parent
    //     while (*(u32*)(buf+0) == 0) futex(buf+0, FUTEX_WAIT=0, 0, 0, 0, 0)
    //     while ((w = *(u32*)(buf+4)) != 0) futex(buf+4, FUTEX_WAIT=0, w, 0, 0, 0)
    //     return *(u64*)(buf+8)
    let mut src = String::new();
    src += "stp x29, x30, [sp, #-32]!\nstr x19, [sp, #16]\nmov x19, x0\n";
    // x1 already holds child_stack_top
    src += &mov64("x0", flags);
    src += "add x2, x19, #4\nmov x3, #0\nadd x4, x19, #4\n";
    src += "mov x8, #220\nsvc #0\n"; // SYS_CLONE
    src += "cbnz x0, parent\n";
    // child:
    src += "movz x1, #0x4242\nmovk x1, #0xbeef, lsl #16\nstr x1, [x19, #8]\n";
    src += "mov w1, #1\nstr w1, [x19]\n";
    src += "mov x0, x19\nmov x1, #1\nmov x2, #1\nmov x3, #0\nmov x4, #0\nmov x5, #0\n";
    src += "mov x8, #98\nsvc #0\n"; // SYS_FUTEX(WAKE)
    src += "mov x0, #0\nmov x8, #93\nsvc #0\n"; // SYS_EXIT
    // parent:
    src += "parent:\n";
    src += "wait_flag:\nldr w1, [x19]\ncbnz w1, wait_exit\n";
    src += "mov x0, x19\nmov x1, #0\nmov x2, #0\nmov x3, #0\nmov x4, #0\nmov x5, #0\n";
    src += "mov x8, #98\nsvc #0\nb wait_flag\n";
    src += "wait_exit:\nldr w2, [x19, #4]\ncbz w2, done\n";
    src += "add x0, x19, #4\nmov x1, #0\nmov x3, #0\nmov x4, #0\nmov x5, #0\n";
    src += "mov x8, #98\nsvc #0\nb wait_exit\n";
    src += "done:\nldr x0, [x19, #8]\nldr x19, [sp, #16]\nldp x29, x30, [sp], #32\nret\n";
    let pc = e.asm(&src);

    let ret = e.emu.call_address(pc, &[buf, child_stack_top]).unwrap();
    assert_eq!(ret, 0xbeef_4242);
    assert_eq!(e.read_u32(buf + 4), 0, "CLONE_CHILD_CLEARTID must zero *ctid on SYS_EXIT");
}

#[test]
fn semaphore_ping_pong_and_per_tid_tls_keys() {
    let mut e = CoopEnv::new(BackendKind::Unicorn);
    let p_create = e.hle("pthread_create");
    let p_join = e.hle("pthread_join");
    let k_create = e.hle("pthread_key_create");
    let k_set = e.hle("pthread_setspecific");
    let k_get = e.hle("pthread_getspecific");
    let s_init = e.hle("sem_init");
    let s_wait = e.hle("sem_wait");
    let s_post = e.hle("sem_post");

    // Layout at buf:
    // +0x00: sem1, +0x20: sem2, +0x40: u32 key, +0x80: u64 rounds, +0x88: worker_tls, +0x90: main_tls
    let mut worker = String::new();
    worker += "stp x29, x30, [sp, #-32]!\nstp x19, x20, [sp, #16]\nmov x19, x0\n";
    worker += "ldr w0, [x19, #0x40]\nmov x1, #0x2222\n";
    worker += &mov64("x9", k_set);
    worker += "blr x9\nmov x20, #3\n";
    worker += "w_loop:\nmov x0, x19\n";
    worker += &mov64("x9", s_wait);
    worker += "blr x9\n";
    worker += "ldr x1, [x19, #0x80]\nadd x1, x1, #1\nstr x1, [x19, #0x80]\n";
    worker += "add x0, x19, #0x20\n";
    worker += &mov64("x9", s_post);
    worker += "blr x9\nsubs x20, x20, #1\nb.ne w_loop\n";
    worker += "ldr w0, [x19, #0x40]\n";
    worker += &mov64("x9", k_get);
    worker += "blr x9\nstr x0, [x19, #0x88]\n";
    worker += "mov x0, #0\nldp x19, x20, [sp, #16]\nldp x29, x30, [sp], #32\nret\n";
    let worker_pc = e.asm(&worker);

    let mut main = String::new();
    main += "stp x29, x30, [sp, #-48]!\nstp x19, x20, [sp, #16]\nmov x19, x0\n";
    main += "mov x0, x19\nmov x1, #0\nmov x2, #0\n";
    main += &mov64("x9", s_init);
    main += "blr x9\n";
    main += "add x0, x19, #0x20\nmov x1, #0\nmov x2, #0\n";
    main += &mov64("x9", s_init);
    main += "blr x9\n";
    main += "add x0, x19, #0x40\nmov x1, #0\n";
    main += &mov64("x9", k_create);
    main += "blr x9\n";
    main += "ldr w0, [x19, #0x40]\nmov x1, #0x1111\n";
    main += &mov64("x9", k_set);
    main += "blr x9\n";
    main += "add x0, sp, #32\nmov x1, #0\n";
    main += &mov64("x2", worker_pc);
    main += "mov x3, x19\n";
    main += &mov64("x9", p_create);
    main += "blr x9\nmov x20, #3\n";
    main += "m_loop:\nmov x0, x19\n";
    main += &mov64("x9", s_post);
    main += "blr x9\n";
    main += "add x0, x19, #0x20\n";
    main += &mov64("x9", s_wait);
    main += "blr x9\nsubs x20, x20, #1\nb.ne m_loop\n";
    main += "ldr x0, [sp, #32]\nmov x1, #0\n";
    main += &mov64("x9", p_join);
    main += "blr x9\n";
    main += "ldr w0, [x19, #0x40]\n";
    main += &mov64("x9", k_get);
    main += "blr x9\nstr x0, [x19, #0x90]\n";
    main += "ldr x0, [x19, #0x80]\nldp x19, x20, [sp, #16]\nldp x29, x30, [sp], #48\nret\n";
    let main_pc = e.asm(&main);

    let buf = e.alloc(0x100);
    assert_eq!(e.emu.call_address(main_pc, &[buf]).unwrap(), 3);
    assert_eq!(e.read_u64(buf + 0x88), 0x2222, "worker TLS key isolated");
    assert_eq!(e.read_u64(buf + 0x90), 0x1111, "main TLS key isolated");
}

#[test]
fn sleeping_daemon_and_virtual_clock_interleaving() {
    let mut e = CoopEnv::new(BackendKind::Unicorn);
    let p_create = e.hle("pthread_create");
    let p_detach = e.hle("pthread_detach");
    let usleep = e.hle("usleep");

    // daemon(buf): while (1) { usleep(10_000); (*buf)++; }
    let mut daemon = String::new();
    daemon += "stp x29, x30, [sp, #-32]!\nstr x19, [sp, #16]\nmov x19, x0\n";
    daemon += "d_loop:\nmovz x0, #10000\n";
    daemon += &mov64("x9", usleep);
    daemon += "blr x9\n";
    daemon += "ldr x1, [x19]\nadd x1, x1, #1\nstr x1, [x19]\nb d_loop\n";
    let daemon_pc = e.asm(&daemon);

    // main(buf): create(daemon, buf); detach(t); usleep(35_000); return *buf
    let mut main = String::new();
    main += "stp x29, x30, [sp, #-32]!\nstr x19, [sp, #16]\nmov x19, x0\n";
    main += "add x0, sp, #24\nmov x1, #0\n";
    main += &mov64("x2", daemon_pc);
    main += "mov x3, x19\n";
    main += &mov64("x9", p_create);
    main += "blr x9\n";
    main += "ldr x0, [sp, #24]\n";
    main += &mov64("x9", p_detach);
    main += "blr x9\n";
    main += "movz x0, #35000\n";
    main += &mov64("x9", usleep);
    main += "blr x9\n";
    main += "ldr x0, [x19]\nldr x19, [sp, #16]\nldp x29, x30, [sp], #32\nret\n";
    let main_pc = e.asm(&main);

    let buf = e.alloc(0x40);
    let t0 = std::time::Instant::now();
    let ticks = e.emu.call_address(main_pc, &[buf]).unwrap();
    assert_eq!(ticks, 3, "10ms daemon ticks 3 times during 35ms virtual sleep");
    assert!(t0.elapsed().as_secs() < 5, "virtual sleep must not stall host wall clock");
    // Daemon stays cleanly parked (sleeping) rather than budget-exhausted.
    let status = e.emu.coop_status();
    assert_eq!(status.live_worker_count, 1);
    assert!(status.earliest_deadline_ns.is_some());
}

fn run_quantum_spinlock(backend: BackendKind) {
    let mut e = CoopEnv::new(backend);
    e.emu.set_thread_budget(ThreadBudget {
        quantum_instructions: 2_000,
        // The worker needs more slices than this, but never yields one.
        max_segments: 64,
        ..ThreadBudget::default()
    });
    let p_create = e.hle("pthread_create");
    let p_join = e.hle("pthread_join");

    // worker(buf): for (i = 0; i < 60000; i++) buf[8]++; buf[0] = 1; ret 0
    let worker_pc = e.asm(
        "mov x1, #60000\n\
         loop_w:\n\
         ldr x2, [x0, #8]\n\
         add x2, x2, #1\n\
         str x2, [x0, #8]\n\
         subs x1, x1, #1\n\
         b.ne loop_w\n\
         mov x2, #1\n\
         str x2, [x0]\n\
         mov x0, #0\n\
         ret\n",
    );

    // main(buf): create(worker, buf); while (buf[0] == 0) {} join(t, 0); return buf[8]
    let mut main = String::new();
    main += "stp x29, x30, [sp, #-32]!\nstr x19, [sp, #16]\nmov x19, x0\n";
    main += "add x0, sp, #24\nmov x1, #0\n";
    main += &mov64("x2", worker_pc);
    main += "mov x3, x19\n";
    main += &mov64("x9", p_create);
    main += "blr x9\n";
    main += "spin:\nldr x1, [x19]\ncbz x1, spin\n";
    main += "ldr x0, [sp, #24]\nmov x1, #0\n";
    main += &mov64("x9", p_join);
    main += "blr x9\n";
    main += "ldr x0, [x19, #8]\nldr x19, [sp, #16]\nldp x29, x30, [sp], #32\nret\n";
    let main_pc = e.asm(&main);

    let buf = e.alloc(0x40);
    assert_eq!(e.emu.call_address(main_pc, &[buf]).unwrap(), 60_000);
}

#[test]
fn quantum_preemption_atomic_spinlock_unicorn() {
    run_quantum_spinlock(BackendKind::Unicorn);
}

#[cfg(feature = "dynarmic")]
#[test]
fn quantum_preemption_atomic_spinlock_dynarmic() {
    run_quantum_spinlock(BackendKind::Dynarmic);
}

#[test]
fn deadlock_detection_reports_all_threads() {
    let mut e = CoopEnv::new(BackendKind::Unicorn);
    let m_lock = e.hle("pthread_mutex_lock");

    // Lock normal mutex twice -> guaranteed self-deadlock
    let mut src = String::new();
    src += "stp x29, x30, [sp, #-32]!\nstr x19, [sp, #16]\nmov x19, x0\n";
    src += "mov x0, x19\n";
    src += &mov64("x9", m_lock);
    src += "blr x9\n";
    src += "mov x0, x19\n";
    src += &mov64("x9", m_lock);
    src += "blr x9\n";
    src += "mov x0, #0\nldr x19, [sp, #16]\nldp x29, x30, [sp], #32\nret\n";
    let pc = e.asm(&src);

    let mutex = e.alloc(0x40);
    let err = e.emu.call_address(pc, &[mutex]).unwrap_err().to_string();
    assert!(
        err.contains("cooperative thread deadlock") && err.contains("BlockedMutex"),
        "expected detailed deadlock diagnostic, got: {err}"
    );
}

/// A worker that calls `exit` ends alone, and its report says so.
fn run_worker_exit(backend: BackendKind) {
    let mut e = CoopEnv::new(backend);
    let (create, exit, sleep) = (e.hle("pthread_create"), e.hle("exit"), e.hle("usleep"));
    let worker = e.asm(&format!("mov x0, #3\n{}blr x9\nret\n", mov64("x9", exit)));
    let mut main = String::from("stp x29, x30, [sp, #-32]!\nadd x0, sp, #16\nmov x1, #0\nmov x3, #0\n");
    main += &mov64("x2", worker);
    main += &mov64("x9", create);
    main += "blr x9\nmov x0, #1000\n";
    main += &mov64("x9", sleep);
    main += "blr x9\nmov x0, #7\nldp x29, x30, [sp], #32\nret\n";
    let main = e.asm(&main);
    assert_eq!(e.emu.call_address(main, &[]).unwrap(), 7);
    let outcomes: Vec<String> = e.emu.thread_reports().iter().map(|r| format!("{:?}", r.outcome)).collect();
    assert!(outcomes.len() == 1 && outcomes[0].contains("Stopped") && outcomes[0].contains("exit(3)"), "{outcomes:?}");
}

#[test]
fn a_worker_that_calls_exit_is_reported_as_stopped() {
    run_worker_exit(BackendKind::Unicorn);
    #[cfg(feature = "dynarmic")]
    run_worker_exit(BackendKind::Dynarmic);
}

/// A turn that ends at a library call must not lose the call.
#[cfg(feature = "dynarmic")]
#[test]
fn no_call_is_lost_where_a_turn_ends() {
    for quantum in 3..12 {
        let mut e = CoopEnv::new(BackendKind::Dynarmic);
        e.emu.set_thread_budget(ThreadBudget { quantum_instructions: quantum, ..Default::default() });
        let (create, toupper) = (e.hle("pthread_create"), e.hle("toupper"));
        let spin = e.asm("spin:\nldr w1, [x0]\ncbz w1, spin\nret\n");
        let mut src = String::from("stp x29, x30, [sp, #-48]!\nstp x19, x20, [sp, #16]\nstr x21, [sp, #32]\nmov x21, x0\n");
        src += &mov64("x2", spin);
        src += "mov x3, x0\nadd x0, sp, #40\nmov x1, #0\n";
        src += &mov64("x9", create);
        src += "blr x9\nmov x19, #100\nmov x20, #0\nagain:\nmov x0, #97\n";
        src += &mov64("x9", toupper);
        src += "blr x9\nadd x20, x20, x0\nsub x19, x19, #1\ncbnz x19, again\nmov w1, #1\nstr w1, [x21]\n";
        src += "mov x0, x20\nldr x21, [sp, #32]\nldp x19, x20, [sp, #16]\nldp x29, x30, [sp], #48\nret\n";
        let main = e.asm(&src);
        let flag = e.alloc(16);
        assert_eq!(e.emu.call_address(main, &[flag]).unwrap(), 6500, "quantum {quantum}");
    }
}

#[test]
fn localeconv_describes_the_c_locale() {
    let mut e = CoopEnv::new(BackendKind::Unicorn);
    let localeconv = e.hle("localeconv");
    let conv = e.emu.call_address(localeconv, &[]).unwrap();
    assert_eq!(e.read_u32(e.read_u64(conv)) & 0xffff, u32::from(b'.'));
    assert_eq!(e.read_u32(e.read_u64(conv + 72)) & 0xff, 0);
}
