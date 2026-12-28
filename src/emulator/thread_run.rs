//! Safe-point execution of pending guest threads (see [`crate::os::threads`]).
//!
//! A thread run is bracketed by [`AndroidEmulator::begin_thread_run`] and
//! [`AndroidEmulator::finish_thread_run`]: the interrupted CPU context, call-stack window,
//! execution limits, `last_crash`, `gettid()`, `errno` and the `pthread_exit` unwind stack are
//! saved, the thread gets its own stack + TLS block (`TPIDR_EL0`) and runs through the
//! cooperative `pthread_create` stub (so `pthread_exit` unwinds cleanly to it), and everything
//! is restored afterwards whatever the outcome. Callers drive the run with
//! [`AndroidEmulator::step_call_until_stop`] (the Rust API uses [`AndroidEmulator::run_pending_threads`],
//! the script host its own JS-aware loop).

use std::io::Write as _;
use std::time::Instant;

use unicorn_engine::RegisterARM64;

use super::{AndroidEmulator, CallStep, SliceStop};
use crate::backend::{
    capture_generic_context, restore_generic_context, BackendWithData, CpuBackend,
};
use crate::cpu::{CpuContext, CpuSnapshot, RET_MAGIC_ADDR};
use crate::crash::CrashReport;
use crate::error::{EmuError, EmuResult};
use crate::jni::JObjectRef;
use crate::loader::pthread;
use crate::loader::trampoline::{PTHREAD_CREATE_FRAME_SIZE, PTHREAD_CREATE_STUB_ADDR};
use crate::memory::{read_guest_u64, MemoryManager};
use crate::os::coop::{
    CoopStatus, CoopStepOutcome, CoopThreadState, CoopYieldKind, ThreadExitEffects,
};
use crate::os::threads::{ThreadBudget, ThreadMode, ThreadOutcome, ThreadReport, THREAD_TRACE_ENV};

/// State saved while a thread runs, restored by `finish_thread_run`.
pub(super) struct ActiveThreadRun {
    /// Its `pthread_t`.
    handle: u64,
    tid: u32,
    start_routine: u64,
    arg: u64,
    detached: bool,
    snap: CpuSnapshot,
    saved_cpu: CpuContext,
    saved_limits: (u64, usize),
    saved_last_crash: Option<CrashReport>,
    saved_tid: u32,
    saved_errno: Option<(u64, u32)>,
    saved_exit_stack: Vec<(u64, u64)>,
    frame: (u64, u64),
    started: Instant,
    segments: usize,
}

pub(super) struct ThreadRunState {
    pub(super) mode: ThreadMode,
    pub(super) budget: ThreadBudget,
    /// >0 while a nested host load/call runs inside a guest call (not a safe point).
    pub(super) host_call_nesting: u32,
    pub(super) active: Option<Box<ActiveThreadRun>>,
    /// Memory of the thread that runs.
    reports: Vec<ThreadReport>,
    total_runs: usize,
    safe_point_seq: u64,
    runs_this_safe_point: usize,
    limit_warned: bool,
}

impl ThreadRunState {
    pub(super) fn new(mode: ThreadMode, budget: ThreadBudget) -> Self {
        Self {
            mode,
            budget,
            host_call_nesting: 0,
            active: None,
            reports: Vec::new(),
            total_runs: 0,
            safe_point_seq: 0,
            runs_this_safe_point: 0,
            limit_warned: false,
        }
    }
}

impl AndroidEmulator {
    /// Current guest thread execution mode.
    pub fn thread_mode(&self) -> ThreadMode {
        self.threads.mode
    }

    /// Switches the guest thread execution mode (affects `pthread_detach`/`pthread_join`
    /// semantics and whether pending threads run at safe points or cooperatively).
    pub fn set_thread_mode(&mut self, mode: ThreadMode) {
        self.threads.mode = mode;
        let quantum = self.threads.budget.quantum_instructions.max(1);
        let st = self.engine.get_data_mut();
        st.trampolines
            .set_thread_auto_run(mode == ThreadMode::SafePoint);
        st.vfs.coop.enabled = mode == ThreadMode::Cooperative;
        st.vfs.coop.quantum_insns = quantum;
    }

    pub fn thread_budget(&self) -> ThreadBudget {
        self.threads.budget
    }

    pub fn set_thread_budget(&mut self, budget: ThreadBudget) {
        self.threads.budget = budget;
        self.engine.get_data_mut().vfs.coop.quantum_insns = budget.quantum_instructions.max(1);
    }

    /// Enables or disables external co-scheduling (used by `dexrs` via `bridge-v4`).
    pub fn set_external_co_sched(&mut self, enabled: bool) {
        self.engine.get_data_mut().vfs.coop.external_co_sched = enabled;
    }

    /// Snapshot of cooperative scheduler status.
    pub fn coop_status(&self) -> CoopStatus {
        self.engine.get_data().vfs.coop.status()
    }

    /// Human-readable dump of all cooperative threads and their wait states.
    pub fn dump_coop_threads(&self) -> String {
        self.engine.get_data().vfs.coop.dump_threads()
    }

    /// Diagnostics of every safe-point thread run so far (in execution order).
    pub fn thread_reports(&self) -> &[ThreadReport] {
        &self.threads.reports
    }

    /// Number of created-but-not-yet-run guest threads.
    pub fn pending_thread_count(&self) -> usize {
        self.engine.get_data().trampolines.pending_thread_count()
    }

    /// Whether a safe-point thread run is in progress.
    pub fn in_thread_run(&self) -> bool {
        self.threads.active.is_some()
    }

    /// Opens a safe point (a top-level host call just returned). Returns `true` when pending
    /// threads should be run now via [`Self::begin_thread_run`].
    pub fn enter_thread_safe_point(&mut self) -> bool {
        // Time-travel recording replays host calls from call-boundary keyframes; an extra
        // guest run between calls would make the recording non-replayable, so safe-point
        // thread runs are suspended while recording (threads still run on `pthread_join`).
        if self.threads.mode != ThreadMode::SafePoint
            || self.threads.active.is_some()
            || self.threads.host_call_nesting > 0
            || self.tt_recorder.is_some()
            || self.pending_thread_count() == 0
        {
            return false;
        }
        self.threads.safe_point_seq += 1;
        self.threads.runs_this_safe_point = 0;
        true
    }

    /// Starts running the oldest pending thread (after [`Self::enter_thread_safe_point`]).
    ///
    /// Returns the PC to pass to [`Self::step_call_until_stop`], or `None` when nothing (more)
    /// may run at this safe point. Every `Some` must be followed by [`Self::finish_thread_run`].
    pub fn begin_thread_run(&mut self) -> EmuResult<Option<u64>> {
        if self.threads.mode != ThreadMode::SafePoint
            || self.threads.active.is_some()
            || self.threads.host_call_nesting > 0
            || self.tt_recorder.is_some()
            || self.pending_thread_count() == 0
        {
            return Ok(None);
        }
        let budget = self.threads.budget;
        if self.threads.runs_this_safe_point >= budget.max_threads_per_safe_point {
            return Ok(None);
        }
        if self.threads.total_runs >= budget.max_total_runs {
            if !self.threads.limit_warned {
                self.threads.limit_warned = true;
                tracing::warn!(
                    target: "runidbg::thread",
                    "safe-point thread run limit ({}) reached; remaining threads only run on pthread_join",
                    budget.max_total_runs
                );
            }
            return Ok(None);
        }
        let Some((handle, thread, detached)) = self
            .engine
            .get_data_mut()
            .trampolines
            .take_next_pending_thread()
        else {
            return Ok(None);
        };
        let pthread::PendingThread {
            start: start_routine,
            arg,
            tid,
        } = thread;
        self.threads.runs_this_safe_point += 1;
        self.threads.total_runs += 1;

        // --- save the interrupted state ---
        let snap = CpuSnapshot::capture(&self.engine)?;
        let main_tls = match self.engine.reg_read(RegisterARM64::TPIDR_EL0)? {
            0 => self.cpu.tls_base,
            v => v,
        };
        let errno_addr = self.engine.get_data().trampolines.errno_addr;
        let saved_errno = {
            let mut b = [0u8; 4];
            (errno_addr != 0 && self.engine.mem_read(errno_addr, &mut b).is_ok())
                .then(|| (errno_addr, u32::from_le_bytes(b)))
        };
        let saved_tid = self.engine.get_data().vfs.tid;

        // --- the thread's own stack and TLS block, a copy of the creator's (static TLS, guard) ---
        let stack_top = pthread::activate(&mut self.engine, handle, main_tls);
        let retval_slot = stack_top + 0x10;
        self.engine.mem_write(retval_slot, &0u64.to_le_bytes())?;
        let frame = (stack_top - PTHREAD_CREATE_FRAME_SIZE, retval_slot);
        let saved_exit_stack = {
            let st = self.engine.get_data_mut();
            st.vfs.tid = tid;
            st.trampolines.threads.running = Some(handle);
            st.trampolines.threads.stop_request = None;
            st.manual_stop = false;
            st.tt_stopped_at_pc = false;
            st.pending_jni_slot = None;
            st.calls.entry = start_routine;
            st.trampolines.swap_pthread_exit_stack(vec![frame])
        };

        // Cooperative stub: X0 = arg, X1 = start_routine, X2 = retval slot, LR = RET_MAGIC.
        self.engine.reg_write(RegisterARM64::SP, stack_top)?;
        self.engine.reg_write(RegisterARM64::X0, arg)?;
        self.engine.reg_write(RegisterARM64::X1, start_routine)?;
        self.engine.reg_write(RegisterARM64::X2, retval_slot)?;
        self.engine.reg_write(RegisterARM64::X29, 0)?;
        self.engine.reg_write(RegisterARM64::LR, RET_MAGIC_ADDR)?;
        self.engine
            .reg_write(RegisterARM64::TPIDR_EL0, pthread::tls_of(handle))?;
        self.engine
            .reg_write(RegisterARM64::PC, PTHREAD_CREATE_STUB_ADDR)?;

        let saved_cpu = self.cpu;
        self.cpu.stack_base = read_guest_u64(&self.engine, handle + pthread::PTHREAD_ATTR + 8);
        self.cpu.stack_top = stack_top;
        self.cpu.tls_base = pthread::tls_of(handle);
        let saved_limits = (self.exec_timeout_us, self.max_instructions);
        self.exec_timeout_us = budget.timeout_us;
        self.max_instructions = budget.max_instructions;
        let saved_last_crash = self.last_crash.take();

        tracing::debug!(
            target: "runidbg::thread",
            "safe point {}: running thread tid={tid} start=0x{start_routine:x} arg=0x{arg:x}",
            self.threads.safe_point_seq
        );
        self.threads.active = Some(Box::new(ActiveThreadRun {
            handle,
            tid,
            start_routine,
            arg,
            detached,
            snap,
            saved_cpu,
            saved_limits,
            saved_last_crash,
            saved_tid,
            saved_errno,
            saved_exit_stack,
            frame,
            started: Instant::now(),
            segments: 0,
        }));
        Ok(Some(PTHREAD_CREATE_STUB_ADDR))
    }

    /// Accounts one resumption of the running thread (deferred JNI / dlopen round trip).
    /// Returns an `ExecutionTimeout` error when the thread's segment or wall-time budget is spent.
    pub fn charge_thread_segment(&mut self) -> EmuResult<()> {
        let budget = self.threads.budget;
        let Some(active) = self.threads.active.as_mut() else {
            return Ok(());
        };
        active.segments += 1;
        let over_segments = budget.max_segments > 0 && active.segments > budget.max_segments;
        let over_time = budget.timeout_us > 0
            && active.started.elapsed().as_micros() as u64 >= budget.timeout_us;
        if over_segments || over_time {
            let pc = self.engine.reg_read(RegisterARM64::PC).unwrap_or(0);
            return Err(EmuError::ExecutionTimeout {
                pc,
                timeout_us: budget.timeout_us,
                max_instructions: budget.max_instructions,
            });
        }
        // Remaining wall time for the next segment.
        if budget.timeout_us > 0 {
            let used = active.started.elapsed().as_micros() as u64;
            self.exec_timeout_us = budget.timeout_us.saturating_sub(used).max(1);
        }
        Ok(())
    }

    /// Ends the running thread: classifies the outcome, restores the interrupted state and
    /// records a [`ThreadReport`]. Never fails the outer flow because of the thread's own fate.
    pub fn finish_thread_run(&mut self, result: EmuResult<()>) -> EmuResult<ThreadReport> {
        let Some(active) = self.threads.active.take() else {
            return Err(EmuError::Backend(
                "finish_thread_run without an active thread".into(),
            ));
        };
        let active = *active;
        let pc = self.engine.reg_read(RegisterARM64::PC).unwrap_or(0);
        let mut rv = [0u8; 8];
        let retval = self
            .engine
            .mem_read(active.frame.1, &mut rv)
            .map(|_| u64::from_le_bytes(rv))
            .unwrap_or(0);
        let (exited, stop_request) = {
            let t = &mut self.engine.get_data_mut().trampolines;
            (
                !t.has_pthread_exit_frame(active.frame),
                t.threads.stop_request.take(),
            )
        };
        let outcome = match (result, stop_request) {
            (_, Some(req)) => ThreadOutcome::Stopped { pc, detail: req },
            (Ok(()), None) if pc == RET_MAGIC_ADDR => {
                if exited {
                    ThreadOutcome::Exited { retval }
                } else {
                    ThreadOutcome::Returned { retval }
                }
            }
            (Ok(()), None) => ThreadOutcome::Stopped {
                pc,
                detail: "emulation stopped".to_string(),
            },
            (Err(EmuError::ExecutionTimeout { pc, .. }), None) => {
                let detail = if active.segments > self.threads.budget.max_segments
                    && self.threads.budget.max_segments > 0
                {
                    format!(
                        "segment budget ({}) exhausted",
                        self.threads.budget.max_segments
                    )
                } else {
                    format!(
                        "budget exhausted (max_instructions={}, timeout_us={})",
                        self.threads.budget.max_instructions, self.threads.budget.timeout_us
                    )
                };
                ThreadOutcome::BudgetExhausted { pc, detail }
            }
            (Err(EmuError::GuestCrash(report)), None) => ThreadOutcome::Crashed {
                pc: report.pc,
                detail: report.reason.clone(),
            },
            (Err(e), None) => ThreadOutcome::Crashed {
                pc,
                detail: e.to_string(),
            },
        };

        // --- restore the interrupted state ---
        {
            let st = self.engine.get_data_mut();
            st.trampolines
                .swap_pthread_exit_stack(active.saved_exit_stack);
            st.trampolines.threads.running = None;
            st.trampolines
                .record_thread_end(active.handle, outcome.retval());
            if outcome.is_finished() {
                st.vfs.end_thread_state(active.tid);
            }
            st.vfs.process.joined_threads.clear();
            st.trampolines.pending_dlopen = None;
            st.vfs.tid = active.saved_tid;
            st.manual_stop = false;
            st.tt_stopped_at_pc = false;
            st.pending_jni_slot = None;
        }
        if let Some((addr, v)) = active.saved_errno {
            let _ = self.engine.mem_write(addr, &v.to_le_bytes());
        }
        active.snap.restore(&mut self.engine)?;
        self.cpu = active.saved_cpu;
        if active.detached && outcome.is_finished() {
            let mut mem = std::mem::replace(
                &mut self.engine.get_data_mut().mem,
                MemoryManager::new(0, 0),
            );
            pthread::release(&mut self.engine, &mut mem, active.handle);
            self.engine.get_data_mut().mem = mem;
        }
        (self.exec_timeout_us, self.max_instructions) = active.saved_limits;
        self.last_crash = active.saved_last_crash;

        let report = ThreadReport {
            tid: active.tid.into(),
            start_routine: active.start_routine,
            arg: active.arg,
            detached: active.detached,
            safe_point: self.threads.safe_point_seq,
            outcome,
            wall_us: active.started.elapsed().as_micros() as u64,
        };
        self.record_thread(report.clone());
        Ok(report)
    }

    /// Runs pending threads at a safe point (Rust API driver; JNI slots are dispatched
    /// directly). Returns the number of threads run. Thread failures never propagate.
    pub fn run_pending_threads(&mut self) -> EmuResult<usize> {
        if !self.enter_thread_safe_point() {
            return Ok(0);
        }
        let mut ran = 0usize;
        while let Some(start_pc) = self.begin_thread_run()? {
            let res = self.drive_thread(start_pc);
            self.finish_thread_run(res)?;
            ran += 1;
        }
        Ok(ran)
    }

    /// Safe-point hook for host call paths: runs pending threads, logging (never propagating)
    /// internal errors.
    pub(super) fn run_safe_point_threads(&mut self) {
        if self.threads.mode == ThreadMode::Cooperative {
            if !self.engine.get_data().vfs.coop.external_co_sched
                && self.threads.host_call_nesting == 0
                && self.tt_recorder.is_none()
            {
                if let Err(e) = self.drain_coop_workers() {
                    tracing::warn!(target: "runidbg::thread", "coop worker drain failed: {e}");
                }
            }
            return;
        }
        if let Err(e) = self.run_pending_threads() {
            tracing::warn!(target: "runidbg::thread", "safe-point thread run failed: {e}");
        }
    }

    fn flush_coop_releases(&mut self) {
        let handles = std::mem::take(&mut self.engine.get_data_mut().vfs.coop.pending_releases);
        if handles.is_empty() {
            return;
        }
        let mut mem = std::mem::replace(
            &mut self.engine.get_data_mut().mem,
            MemoryManager::new(0, 0),
        );
        for h in handles {
            pthread::release(&mut self.engine, &mut mem, h);
        }
        self.engine.get_data_mut().mem = mem;
    }

    fn save_active_coop_thread(&mut self, resume_at_lr: bool) -> EmuResult<()> {
        let mut ctx = capture_generic_context(&self.engine)?;
        if resume_at_lr {
            ctx.pc = ctx.x[30];
        }
        let errno_addr = self.engine.get_data().trampolines.errno_addr;
        let errno_val = if errno_addr != 0 {
            let mut b = [0u8; 4];
            if self.engine.mem_read(errno_addr, &mut b).is_ok() {
                u32::from_le_bytes(b)
            } else {
                0
            }
        } else {
            0
        };
        let st = self.engine.get_data_mut();
        let active_tid = st.vfs.coop.active_tid;
        let jni_exc = st.jni.swap_pending_exception(JObjectRef::NULL).0;
        let exit_stack = st.trampolines.swap_pthread_exit_stack(Vec::new());
        if let Some(t) = st.vfs.coop.threads.get_mut(&active_tid) {
            t.ctx = Some(ctx);
            t.stack_base = self.cpu.stack_base;
            t.stack_top = self.cpu.stack_top;
            t.tls_base = self.cpu.tls_base;
            t.errno_addr = errno_addr;
            t.errno_val = errno_val;
            t.jni_pending_exception = jni_exc;
            t.exit_stack = exit_stack;
        }
        Ok(())
    }

    fn restore_coop_thread(&mut self, target_tid: u32) -> EmuResult<u64> {
        let (ctx, stack_base, stack_top, tls_base, errno_addr, errno_val) = {
            let st = self.engine.get_data_mut();
            let t = st.vfs.coop.threads.get_mut(&target_tid).ok_or_else(|| {
                EmuError::Backend(format!("coop scheduler: missing thread tid={target_tid}"))
            })?;
            let ctx = t.ctx.take().ok_or_else(|| {
                EmuError::Backend(format!(
                    "coop scheduler: thread tid={target_tid} has no saved context (state={})",
                    t.state
                ))
            })?;
            t.state = CoopThreadState::Running;
            let errno_val = t.pending_errno.take().unwrap_or(t.errno_val);
            let exit_stack = std::mem::take(&mut t.exit_stack);
            let jni_exc = std::mem::take(&mut t.jni_pending_exception);
            let res = (
                ctx,
                t.stack_base,
                t.stack_top,
                t.tls_base,
                t.errno_addr,
                errno_val,
            );
            st.vfs.coop.active_tid = target_tid;
            st.vfs.tid = target_tid;
            st.trampolines.errno_addr = res.4;
            let _ = st.jni.swap_pending_exception(JObjectRef(jni_exc));
            let _ = st.trampolines.swap_pthread_exit_stack(exit_stack);
            res
        };
        let pc = ctx.pc;
        restore_generic_context(&mut self.engine, &ctx)?;
        self.cpu.stack_base = stack_base;
        self.cpu.stack_top = stack_top;
        self.cpu.tls_base = tls_base;
        if errno_addr != 0 {
            let _ = self.engine.mem_write(errno_addr, &errno_val.to_le_bytes());
        }
        Ok(pc)
    }

    fn apply_coop_exit_effects(&mut self, tid: u32, effects: ThreadExitEffects) {
        if effects.clear_child_tid != 0 {
            let _ = self
                .engine
                .mem_write(effects.clear_child_tid, &0u32.to_le_bytes());
            self.engine
                .get_data_mut()
                .vfs
                .coop
                .futex_wake(effects.clear_child_tid, 1, u32::MAX);
        }
        if let Some((ptr, retval)) = effects.join_writeback {
            let _ = self.engine.mem_write(ptr, &retval.to_le_bytes());
        }
        if let Some(handle) = effects.release_handle {
            let mut mem = std::mem::replace(
                &mut self.engine.get_data_mut().mem,
                MemoryManager::new(0, 0),
            );
            pthread::release(&mut self.engine, &mut mem, handle);
            self.engine.get_data_mut().mem = mem;
        }
        self.engine.get_data_mut().vfs.end_thread_state(tid);
    }

    /// Reports how a thread ended: in the log, a crash report and the file of `THREAD_TRACE_ENV`.
    fn record_thread(&mut self, report: ThreadReport) {
        if report.outcome.is_finished() {
            tracing::info!(target: "runidbg::thread", "thread run: {report}");
        } else {
            tracing::warn!(target: "runidbg::thread", "thread abandoned: {report}");
        }
        self.engine.get_data().vfs.breadcrumbs().push(format!("[THREAD] {report}"));
        if let Some(path) = std::env::var_os(THREAD_TRACE_ENV).filter(|p| !p.is_empty()) {
            let file = std::fs::OpenOptions::new().create(true).append(true).open(path);
            if let Ok(mut f) = file {
                let _ = writeln!(f, "{report}");
            }
        }
        self.threads.reports.push(report);
    }

    fn finish_active_coop_worker(
        &mut self,
        tid: u32,
        retval: u64,
        outcome: ThreadOutcome,
        abandoned_reason: Option<String>,
    ) {
        let (start_routine, arg, detached) = {
            let st = self.engine.get_data_mut();
            let _ = st.jni.swap_pending_exception(JObjectRef::NULL);
            let _ = st.trampolines.swap_pthread_exit_stack(Vec::new());
            st.vfs
                .coop
                .threads
                .get(&tid)
                .map_or((0, 0, false), |t| (t.start_routine, t.arg, t.detached))
        };
        let effects = match abandoned_reason {
            Some(reason) => self
                .engine
                .get_data_mut()
                .vfs
                .coop
                .abandon_thread(tid, reason),
            None => self
                .engine
                .get_data_mut()
                .vfs
                .coop
                .finish_thread(tid, retval),
        };
        self.apply_coop_exit_effects(tid, effects);
        self.record_thread(ThreadReport {
            tid: tid.into(),
            start_routine,
            arg,
            detached,
            safe_point: 0,
            outcome,
            wall_us: 0,
        });
    }

    fn apply_yield_state(&mut self, tid: u32, kind: CoopYieldKind) {
        let coop = &mut self.engine.get_data_mut().vfs.coop;
        match kind {
            CoopYieldKind::Yield => coop.make_runnable(tid),
            CoopYieldKind::Reslice => coop.make_runnable_front(tid),
            CoopYieldKind::Sleep { wake_ns, rem_addr } => {
                if let Some(t) = coop.threads.get_mut(&tid) {
                    t.state = CoopThreadState::Sleeping { wake_ns, rem_addr };
                }
            }
            CoopYieldKind::BlockFutex {
                uaddr,
                bitset,
                deadline_ns,
            } => {
                if let Some(t) = coop.threads.get_mut(&tid) {
                    t.state = CoopThreadState::BlockedFutex {
                        uaddr,
                        bitset,
                        deadline_ns,
                    };
                }
            }
            CoopYieldKind::BlockMutex { mutex_addr } => {
                if let Some(t) = coop.threads.get_mut(&tid) {
                    t.state = CoopThreadState::BlockedMutex { mutex_addr };
                }
            }
            CoopYieldKind::BlockCond {
                cond_addr,
                mutex_addr,
                deadline_ns,
            } => {
                if let Some(t) = coop.threads.get_mut(&tid) {
                    t.state = CoopThreadState::BlockedCond {
                        cond_addr,
                        mutex_addr,
                        deadline_ns,
                    };
                }
            }
            CoopYieldKind::BlockRwLock {
                rwlock_addr,
                writer,
            } => {
                if let Some(t) = coop.threads.get_mut(&tid) {
                    t.state = CoopThreadState::BlockedRwLock {
                        rwlock_addr,
                        writer,
                    };
                }
            }
            CoopYieldKind::BlockSem {
                sem_addr,
                deadline_ns,
            } => {
                if let Some(t) = coop.threads.get_mut(&tid) {
                    t.state = CoopThreadState::BlockedSem {
                        sem_addr,
                        deadline_ns,
                    };
                }
            }
            CoopYieldKind::BlockJoin {
                target_handle,
                retval_out,
            } => {
                if let Some(t) = coop.threads.get_mut(&tid) {
                    t.state = CoopThreadState::BlockedJoin {
                        target_handle,
                        retval_out,
                    };
                }
            }
            CoopYieldKind::ThreadExit { .. } => {}
        }
    }

    /// A worker may repeatedly yield before exhausting a single instruction
    /// quantum. Bound those resumptions; `CoopThread::use_up_slice` takes back full quanta,
    /// which the instruction limit counts.
    fn worker_segment_exhausted(&mut self, tid: u32) -> bool {
        let limit = self.threads.budget.max_segments;
        let Some(t) = self.engine.get_data_mut().vfs.coop.threads.get_mut(&tid) else {
            return true;
        };
        t.segments = t.segments.saturating_add(1);
        limit > 0 && t.segments > limit
    }

    /// During a synchronous call runidbg owns the clock. Between host calls
    /// the external scheduler advances it using the deadlines we return.
    fn switch_to_next_coop_thread(&mut self, allow_clock_jump: bool) -> EmuResult<Option<u64>> {
        self.flush_coop_releases();
        loop {
            let now = self.engine.get_data().vfs.clock_nanos();
            self.engine.get_data_mut().vfs.coop.wake_expired_timers(now);
            if let Some(next_tid) = self.engine.get_data_mut().vfs.coop.pop_next_runnable() {
                let pc = self.restore_coop_thread(next_tid)?;
                return Ok(Some(pc));
            }
            if !allow_clock_jump {
                return Ok(None);
            }
            let next_dl = self.engine.get_data().vfs.coop.earliest_deadline_ns();
            let Some(dl) = next_dl else {
                return Ok(None);
            };
            let now = self.engine.get_data().vfs.clock_nanos();
            let delta = dl.saturating_sub(now);
            self.engine.get_data_mut().vfs.advance_clock_nanos(delta);
            let woken = self.engine.get_data_mut().vfs.coop.wake_expired_timers(dl);
            if woken == 0 {
                return Ok(None);
            }
        }
    }

    /// Cooperative execution driver for `step_call_until_stop` when `ThreadMode::Cooperative`.
    pub(super) fn step_coop_until_stop(&mut self, mut cur_pc: u64) -> EmuResult<CallStep> {
        let overall_deadline = (self.exec_timeout_us > 0)
            .then(|| Instant::now() + std::time::Duration::from_micros(self.exec_timeout_us));
        let mut main_insns_left = self.max_instructions;

        loop {
            let (cur_tid, is_main, has_other_runnable, quantum, worker_budget, worker_used) = {
                let st = self.engine.get_data();
                let tid = st.vfs.coop.active_tid;
                let is_main = tid == st.vfs.pid;
                let used = st
                    .vfs
                    .coop
                    .threads
                    .get(&tid)
                    .map_or(0, |t| t.insns_executed);
                (
                    tid,
                    is_main,
                    st.vfs.coop.has_other_runnable(),
                    st.vfs.coop.quantum_insns.max(1),
                    self.threads.budget.max_instructions,
                    used,
                )
            };

            let rem_timeout_us = match overall_deadline {
                Some(dl) => {
                    let now = Instant::now();
                    if now >= dl {
                        let pc = self.engine.reg_read(RegisterARM64::PC).unwrap_or(cur_pc);
                        return Err(EmuError::ExecutionTimeout {
                            pc,
                            timeout_us: self.exec_timeout_us,
                            max_instructions: self.max_instructions,
                        });
                    }
                    dl.duration_since(now).as_micros().max(1) as u64
                }
                None => 0,
            };

            let (slice_insns, slice_is_quantum) = if is_main {
                if has_other_runnable {
                    let s = if main_insns_left > 0 {
                        quantum.min(main_insns_left)
                    } else {
                        quantum
                    };
                    (s, main_insns_left == 0 || s < main_insns_left)
                } else {
                    (main_insns_left, false)
                }
            } else {
                let rem_worker = if worker_budget > 0 {
                    worker_budget.saturating_sub(worker_used as usize)
                } else {
                    0
                };
                if (worker_budget > 0 && rem_worker == 0) || self.worker_segment_exhausted(cur_tid)
                {
                    self.finish_active_coop_worker(
                        cur_tid,
                        0,
                        ThreadOutcome::BudgetExhausted {
                            pc: cur_pc,
                            detail: format!(
                                "cooperative worker budget ({worker_budget}) exhausted"
                            ),
                        },
                        Some("budget exhausted".into()),
                    );
                    match self.switch_to_next_coop_thread(true)? {
                        Some(next_pc) => {
                            cur_pc = next_pc;
                            continue;
                        }
                        None => {
                            let dump = self.dump_coop_threads();
                            return Err(EmuError::Backend(format!(
                                "cooperative thread deadlock:\n{dump}"
                            )));
                        }
                    }
                }
                let s = if has_other_runnable {
                    if rem_worker > 0 {
                        quantum.min(rem_worker)
                    } else {
                        quantum
                    }
                } else if rem_worker > 0 {
                    rem_worker
                } else {
                    quantum
                };
                (s, rem_worker == 0 || s < rem_worker)
            };

            self.engine.get_data_mut().vfs.coop.slice_unbounded = !slice_is_quantum;
            match self.run_thread_slice(cur_pc, slice_insns, rem_timeout_us, slice_is_quantum) {
                Ok(SliceStop::PendingJniSlot(slot_addr)) => {
                    return Ok(CallStep::PendingJniSlot(slot_addr));
                }
                Ok(SliceStop::Returned(x0)) => {
                    self.flush_coop_releases();
                    if is_main {
                        let pid = self.engine.get_data().vfs.pid;
                        if let Some(m) = self.engine.get_data_mut().vfs.coop.threads.get_mut(&pid) {
                            m.state = CoopThreadState::Exited { retval: x0 };
                            m.ctx = None;
                        }
                        return Ok(CallStep::Returned(x0));
                    }
                    let retval = {
                        let slot = self
                            .engine
                            .get_data()
                            .vfs
                            .coop
                            .threads
                            .get(&cur_tid)
                            .map_or(0, |t| t.retval_slot);
                        if slot != 0 {
                            read_guest_u64(&self.engine, slot)
                        } else {
                            x0
                        }
                    };
                    let exited = {
                        let st = self.engine.get_data();
                        st.vfs
                            .coop
                            .threads
                            .get(&cur_tid)
                            .and_then(|t| t.stub_frame)
                            .is_some_and(|frame| !st.trampolines.has_pthread_exit_frame(frame))
                    };
                    let outcome = if exited {
                        ThreadOutcome::Exited { retval }
                    } else {
                        ThreadOutcome::Returned { retval }
                    };
                    self.finish_active_coop_worker(cur_tid, retval, outcome, None);
                    match self.switch_to_next_coop_thread(true)? {
                        Some(next_pc) => cur_pc = next_pc,
                        None => {
                            let dump = self.dump_coop_threads();
                            return Err(EmuError::Backend(format!(
                                "cooperative thread deadlock:\n{dump}"
                            )));
                        }
                    }
                }
                Ok(SliceStop::CoopYield(y)) => {
                    if let CoopYieldKind::ThreadExit { retval, .. } = y.kind {
                        if is_main {
                            return Ok(CallStep::Returned(retval));
                        }
                        self.finish_active_coop_worker(
                            cur_tid,
                            retval,
                            ThreadOutcome::Exited { retval },
                            None,
                        );
                    } else {
                        self.save_active_coop_thread(y.resume_at_lr)?;
                        self.apply_yield_state(cur_tid, y.kind);
                    }
                    match self.switch_to_next_coop_thread(true)? {
                        Some(next_pc) => cur_pc = next_pc,
                        None => {
                            let dump = self.dump_coop_threads();
                            return Err(EmuError::Backend(format!(
                                "cooperative thread deadlock:\n{dump}"
                            )));
                        }
                    }
                }
                Ok(SliceStop::Exit { pc, request }) => {
                    self.finish_active_coop_worker(
                        cur_tid,
                        0,
                        ThreadOutcome::Stopped {
                            pc,
                            detail: request.clone(),
                        },
                        Some(request),
                    );
                    match self.switch_to_next_coop_thread(true)? {
                        Some(next_pc) => cur_pc = next_pc,
                        None => {
                            let dump = self.dump_coop_threads();
                            return Err(EmuError::Backend(format!(
                                "cooperative thread deadlock:\n{dump}"
                            )));
                        }
                    }
                }
                Ok(SliceStop::QuantumExpired(pc)) => {
                    if is_main && main_insns_left > 0 {
                        main_insns_left = main_insns_left.saturating_sub(slice_insns);
                    }
                    if let Some(t) = self
                        .engine
                        .get_data_mut()
                        .vfs
                        .coop
                        .threads
                        .get_mut(&cur_tid)
                    {
                        t.use_up_slice(slice_insns);
                    }
                    if !is_main
                        && worker_budget > 0
                        && self
                            .engine
                            .get_data()
                            .vfs
                            .coop
                            .threads
                            .get(&cur_tid)
                            .is_some_and(|t| t.insns_executed >= worker_budget as u64)
                    {
                        self.finish_active_coop_worker(
                            cur_tid,
                            0,
                            ThreadOutcome::BudgetExhausted {
                                pc,
                                detail: format!(
                                    "cooperative worker budget ({worker_budget}) exhausted"
                                ),
                            },
                            Some("budget exhausted".into()),
                        );
                    } else {
                        self.save_active_coop_thread(false)?;
                        self.engine.get_data_mut().vfs.coop.make_runnable(cur_tid);
                    }
                    match self.switch_to_next_coop_thread(true)? {
                        Some(next_pc) => cur_pc = next_pc,
                        None => {
                            let dump = self.dump_coop_threads();
                            return Err(EmuError::Backend(format!(
                                "cooperative thread deadlock:\n{dump}"
                            )));
                        }
                    }
                }
                Err(e) => {
                    if is_main {
                        return Err(e);
                    }
                    let pc = self.engine.reg_read(RegisterARM64::PC).unwrap_or(cur_pc);
                    let detail = e.to_string();
                    let outcome = match &e {
                        EmuError::ExecutionTimeout { .. } => ThreadOutcome::BudgetExhausted {
                            pc,
                            detail: detail.clone(),
                        },
                        _ => ThreadOutcome::Crashed {
                            pc,
                            detail: detail.clone(),
                        },
                    };
                    self.last_crash = None;
                    self.finish_active_coop_worker(cur_tid, 0, outcome, Some(detail));
                    match self.switch_to_next_coop_thread(true)? {
                        Some(next_pc) => cur_pc = next_pc,
                        None => {
                            let dump = self.dump_coop_threads();
                            return Err(EmuError::Backend(format!(
                                "cooperative thread deadlock:\n{dump}"
                            )));
                        }
                    }
                }
            }
        }
    }

    /// Runs currently-runnable cooperative worker threads after a standalone top-level call
    /// returns (without blocking on sleeping daemons), preserving the main thread's return
    /// registers (`X0`/`D0`).
    fn drain_coop_workers(&mut self) -> EmuResult<usize> {
        let now = self.engine.get_data().vfs.clock_nanos();
        self.engine.get_data_mut().vfs.coop.wake_expired_timers(now);
        if self.engine.get_data().vfs.coop.run_queue.is_empty() {
            return Ok(0);
        }
        let saved_snap = capture_generic_context(&self.engine)?;
        let saved_cpu = self.cpu;
        let saved_tid = self.engine.get_data().vfs.tid;
        let saved_errno_addr = self.engine.get_data().trampolines.errno_addr;
        let saved_jni_exc = self
            .engine
            .get_data_mut()
            .jni
            .swap_pending_exception(JObjectRef::NULL);
        let saved_exit_stack = self
            .engine
            .get_data_mut()
            .trampolines
            .swap_pthread_exit_stack(Vec::new());

        let mut steps = 0usize;
        let max_slices = self.threads.budget.max_segments.max(64);
        let quantum = self.threads.budget.quantum_instructions.max(1);
        let worker_budget = self.threads.budget.max_instructions;

        while steps < max_slices {
            let Some(next_tid) = self.engine.get_data_mut().vfs.coop.pop_next_runnable() else {
                break;
            };
            if next_tid == saved_tid {
                continue;
            }
            let Ok(mut cur_pc) = self.restore_coop_thread(next_tid) else {
                continue;
            };
            steps += 1;
            let used = self
                .engine
                .get_data()
                .vfs
                .coop
                .threads
                .get(&next_tid)
                .map_or(0, |t| t.insns_executed);
            let rem_worker = if worker_budget > 0 {
                worker_budget.saturating_sub(used as usize)
            } else {
                0
            };
            if (worker_budget > 0 && rem_worker == 0) || self.worker_segment_exhausted(next_tid) {
                self.finish_active_coop_worker(
                    next_tid,
                    0,
                    ThreadOutcome::BudgetExhausted {
                        pc: cur_pc,
                        detail: format!("cooperative worker budget ({worker_budget}) exhausted"),
                    },
                    Some("budget exhausted".into()),
                );
                continue;
            }
            let slice_insns = if rem_worker > 0 {
                quantum.min(rem_worker)
            } else {
                quantum
            };
            let slice_is_quantum = rem_worker == 0 || slice_insns < rem_worker;

            loop {
                match self.run_thread_slice(
                    cur_pc,
                    slice_insns,
                    self.threads.budget.timeout_us,
                    slice_is_quantum,
                ) {
                    Ok(SliceStop::PendingJniSlot(slot_addr)) => {
                        crate::calllog::dispatch_jni(&mut self.engine, slot_addr);
                        cur_pc = self.engine.reg_read(RegisterARM64::LR)?;
                    }
                    Ok(SliceStop::Returned(x0)) => {
                        let slot = self
                            .engine
                            .get_data()
                            .vfs
                            .coop
                            .threads
                            .get(&next_tid)
                            .map_or(0, |t| t.retval_slot);
                        let retval = if slot != 0 {
                            read_guest_u64(&self.engine, slot)
                        } else {
                            x0
                        };
                        self.finish_active_coop_worker(
                            next_tid,
                            retval,
                            ThreadOutcome::Returned { retval },
                            None,
                        );
                        break;
                    }
                    Ok(SliceStop::CoopYield(y)) => {
                        if let CoopYieldKind::ThreadExit { retval, .. } = y.kind {
                            self.finish_active_coop_worker(
                                next_tid,
                                retval,
                                ThreadOutcome::Exited { retval },
                                None,
                            );
                        } else {
                            self.save_active_coop_thread(y.resume_at_lr)?;
                            self.apply_yield_state(next_tid, y.kind);
                        }
                        break;
                    }
                    Ok(SliceStop::Exit { pc, request }) => {
                        self.finish_active_coop_worker(
                            next_tid,
                            0,
                            ThreadOutcome::Stopped {
                                pc,
                                detail: request.clone(),
                            },
                            Some(request),
                        );
                        break;
                    }
                    Ok(SliceStop::QuantumExpired(pc)) => {
                        if let Some(t) = self
                            .engine
                            .get_data_mut()
                            .vfs
                            .coop
                            .threads
                            .get_mut(&next_tid)
                        {
                            t.use_up_slice(slice_insns);
                        }
                        if worker_budget > 0
                            && self
                                .engine
                                .get_data()
                                .vfs
                                .coop
                                .threads
                                .get(&next_tid)
                                .is_some_and(|t| t.insns_executed >= worker_budget as u64)
                        {
                            self.finish_active_coop_worker(
                                next_tid,
                                0,
                                ThreadOutcome::BudgetExhausted {
                                    pc,
                                    detail: format!(
                                        "cooperative worker budget ({worker_budget}) exhausted"
                                    ),
                                },
                                Some("budget exhausted".into()),
                            );
                        } else {
                            self.save_active_coop_thread(false)?;
                            self.engine.get_data_mut().vfs.coop.make_runnable(next_tid);
                        }
                        break;
                    }
                    Err(e) => {
                        let pc = self.engine.reg_read(RegisterARM64::PC).unwrap_or(cur_pc);
                        self.last_crash = None;
                        self.finish_active_coop_worker(
                            next_tid,
                            0,
                            ThreadOutcome::Crashed {
                                pc,
                                detail: e.to_string(),
                            },
                            Some(e.to_string()),
                        );
                        break;
                    }
                }
            }
        }

        // Restore main thread state and return registers.
        restore_generic_context(&mut self.engine, &saved_snap)?;
        self.cpu = saved_cpu;
        let st = self.engine.get_data_mut();
        st.vfs.tid = saved_tid;
        st.vfs.coop.active_tid = saved_tid;
        st.trampolines.errno_addr = saved_errno_addr;
        let _ = st.jni.swap_pending_exception(saved_jni_exc);
        let _ = st.trampolines.swap_pthread_exit_stack(saved_exit_stack);
        self.flush_coop_releases();
        Ok(steps)
    }

    /// Runs a single bounded cooperative quantum across background worker threads (for external
    /// co-schedulers like `dexrs` `bridge-v4`). Returns `PendingJni` immediately when a worker
    /// invokes a deferred JNI slot so JS/Java can service it.
    pub fn step_coop_worker_quantum(&mut self, max_insns: usize) -> EmuResult<CoopStepOutcome> {
        let now = self.engine.get_data().vfs.clock_nanos();
        self.engine.get_data_mut().vfs.coop.wake_expired_timers(now);
        let pid = self.engine.get_data().vfs.pid;
        let coop = &self.engine.get_data().vfs.coop;
        if coop.run_queue.is_empty() {
            return Ok(self.external_worker_status(pid));
        }
        // Keep main's CPU, TLS, errno, exception and exit handlers across the whole
        // slice, including any deferred JNI dispatch. Main is between host calls.
        if coop.active_tid != pid
            || !coop
                .threads
                .get(&pid)
                .is_some_and(|t| t.state.is_terminal())
        {
            return Err(EmuError::Backend(
                "cannot step workers during a guest call".into(),
            ));
        }
        self.save_active_coop_thread(false)?;
        let Some(tid) = self.engine.get_data_mut().vfs.coop.pop_next_runnable() else {
            self.restore_external_main()?;
            return Ok(self.external_worker_status(pid));
        };
        let result = self
            .restore_coop_thread(tid)
            .and_then(|pc| self.drive_coop_worker_slice(tid, pc, max_insns.max(1)));
        if !matches!(result, Ok(CoopStepOutcome::PendingJni { .. })) {
            self.restore_external_main()?;
        }
        result
    }

    fn restore_external_main(&mut self) -> EmuResult<()> {
        let pid = self.engine.get_data().vfs.pid;
        self.restore_coop_thread(pid)?;
        let retval = self.engine.reg_read(RegisterARM64::X0)?;
        if let Some(main) = self.engine.get_data_mut().vfs.coop.threads.get_mut(&pid) {
            main.state = CoopThreadState::Exited { retval };
        }
        Ok(())
    }

    /// End the quantum at the JNI boundary. A loop of callbacks must not keep
    /// resetting the instruction budget before Java gets another turn.
    pub fn resume_coop_worker_after_jni(
        &mut self,
        resume_pc: u64,
        stopped: bool,
    ) -> EmuResult<CoopStepOutcome> {
        let tid = self.engine.get_data().vfs.coop.active_tid;
        if tid == self.engine.get_data().vfs.pid {
            return Err(EmuError::Backend("no pending worker JNI callback".into()));
        }
        if stopped {
            self.engine.get_data_mut().manual_stop = false;
            self.finish_active_coop_worker(
                tid,
                0,
                ThreadOutcome::Stopped {
                    pc: resume_pc,
                    detail: "stopped in JNI callback".into(),
                },
                Some("stopped".into()),
            );
            self.restore_external_main()?;
            return Ok(self.external_worker_status(tid));
        }
        let saved = (|| -> EmuResult<()> {
            self.engine.reg_write(RegisterARM64::PC, resume_pc)?;
            self.save_active_coop_thread(false)
        })();
        self.restore_external_main()?;
        saved?;
        self.engine.get_data_mut().vfs.coop.make_runnable(tid);
        Ok(self.external_worker_status(tid))
    }

    fn external_worker_status(&self, tid: u32) -> CoopStepOutcome {
        let st = self.coop_status();
        if st.runnable_tids.is_empty() {
            CoopStepOutcome::Idle {
                live_workers: st.live_worker_count,
                blocked_count: st.blocked_count,
                earliest_deadline_ns: st.earliest_deadline_ns,
                deadlock_report: (st.live_worker_count > 0 && st.earliest_deadline_ns.is_none())
                    .then(|| self.dump_coop_threads()),
            }
        } else {
            CoopStepOutcome::Yielded {
                active_tid: tid,
                runnable_count: st.runnable_tids.len(),
                live_workers: st.live_worker_count,
                earliest_deadline_ns: st.earliest_deadline_ns,
            }
        }
    }

    /// [`Self::run_one_slice`] for the active cooperative thread. `exit` and the like end a worker
    /// only; the main thread returns to the host as without threads.
    fn run_thread_slice(
        &mut self,
        pc: u64,
        insns: usize,
        timeout_us: u64,
        is_quantum: bool,
    ) -> EmuResult<SliceStop> {
        let result = self.run_one_slice(pc, insns, timeout_us, is_quantum);
        let vfs = &mut self.engine.get_data_mut().vfs;
        let is_main = vfs.tid == vfs.pid;
        match vfs.coop.exit_req.take() {
            Some(request) if !is_main => {
                self.last_crash = None;
                let pc = self.engine.reg_read(RegisterARM64::PC)?;
                Ok(SliceStop::Exit { pc, request })
            }
            _ => result,
        }
    }

    fn drive_coop_worker_slice(
        &mut self,
        tid: u32,
        cur_pc: u64,
        max_insns: usize,
    ) -> EmuResult<CoopStepOutcome> {
        let worker_budget = self.threads.budget.max_instructions;
        let used = self
            .engine
            .get_data()
            .vfs
            .coop
            .threads
            .get(&tid)
            .map_or(0, |t| t.insns_executed);
        let rem_worker = if worker_budget > 0 {
            worker_budget.saturating_sub(used as usize)
        } else {
            0
        };
        if (worker_budget > 0 && rem_worker == 0) || self.worker_segment_exhausted(tid) {
            self.finish_active_coop_worker(
                tid,
                0,
                ThreadOutcome::BudgetExhausted {
                    pc: cur_pc,
                    detail: "worker instruction or segment limit reached".into(),
                },
                Some("budget exhausted".into()),
            );
            self.flush_coop_releases();
            return Ok(self.external_worker_status(tid));
        }
        let slice_insns = if rem_worker > 0 {
            max_insns.min(rem_worker)
        } else {
            max_insns
        };
        let slice_is_quantum = rem_worker == 0 || slice_insns < rem_worker;

        self.engine.get_data_mut().vfs.coop.slice_unbounded = !slice_is_quantum;
        match self.run_thread_slice(
            cur_pc,
            slice_insns,
            self.threads.budget.timeout_us,
            slice_is_quantum,
        ) {
            Ok(SliceStop::PendingJniSlot(slot_addr)) => {
                return Ok(CoopStepOutcome::PendingJni { tid, slot_addr })
            }
            Ok(SliceStop::Returned(x0)) => {
                let slot = self
                    .engine
                    .get_data()
                    .vfs
                    .coop
                    .threads
                    .get(&tid)
                    .map_or(0, |t| t.retval_slot);
                let retval = if slot != 0 {
                    read_guest_u64(&self.engine, slot)
                } else {
                    x0
                };
                self.finish_active_coop_worker(
                    tid,
                    retval,
                    ThreadOutcome::Returned { retval },
                    None,
                );
            }
            Ok(SliceStop::CoopYield(y)) => {
                if let CoopYieldKind::ThreadExit { retval, .. } = y.kind {
                    self.finish_active_coop_worker(
                        tid,
                        retval,
                        ThreadOutcome::Exited { retval },
                        None,
                    );
                } else {
                    self.save_active_coop_thread(y.resume_at_lr)?;
                    self.apply_yield_state(tid, y.kind);
                }
            }
            Ok(SliceStop::Exit { pc, request }) => {
                self.finish_active_coop_worker(
                    tid,
                    0,
                    ThreadOutcome::Stopped {
                        pc,
                        detail: request.clone(),
                    },
                    Some(request),
                );
            }
            Ok(SliceStop::QuantumExpired(pc)) => {
                if let Some(t) = self.engine.get_data_mut().vfs.coop.threads.get_mut(&tid) {
                    t.use_up_slice(slice_insns);
                }
                if worker_budget > 0
                    && self
                        .engine
                        .get_data()
                        .vfs
                        .coop
                        .threads
                        .get(&tid)
                        .is_some_and(|t| t.insns_executed >= worker_budget as u64)
                {
                    self.finish_active_coop_worker(
                        tid,
                        0,
                        ThreadOutcome::BudgetExhausted {
                            pc,
                            detail: format!(
                                "cooperative worker budget ({worker_budget}) exhausted"
                            ),
                        },
                        Some("budget exhausted".into()),
                    );
                } else {
                    self.save_active_coop_thread(false)?;
                    self.engine.get_data_mut().vfs.coop.make_runnable(tid);
                }
            }
            Err(e) => {
                let pc = self.engine.reg_read(RegisterARM64::PC).unwrap_or(cur_pc);
                self.last_crash = None;
                self.finish_active_coop_worker(
                    tid,
                    0,
                    ThreadOutcome::Crashed {
                        pc,
                        detail: e.to_string(),
                    },
                    Some(e.to_string()),
                );
            }
        }
        self.flush_coop_releases();
        Ok(self.external_worker_status(tid))
    }

    fn drive_thread(&mut self, start_pc: u64) -> EmuResult<()> {
        let mut pc = start_pc;
        loop {
            match self.step_call_until_stop(pc)? {
                CallStep::Returned(_) => return Ok(()),
                CallStep::PendingJniSlot(slot_addr) => {
                    self.charge_thread_segment()?;
                    crate::calllog::dispatch_jni(&mut self.engine, slot_addr);
                    if self.engine.get_data().manual_stop {
                        return Ok(());
                    }
                    pc = self.engine.reg_read(RegisterARM64::LR)?;
                }
            }
        }
    }
}
