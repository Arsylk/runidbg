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

use super::{AndroidEmulator, CallStep};
use crate::backend::{BackendWithData, CpuBackend};
use crate::cpu::{CpuContext, CpuSnapshot, RET_MAGIC_ADDR};
use crate::crash::CrashReport;
use crate::error::{EmuError, EmuResult};
use crate::loader::trampoline::{PTHREAD_CREATE_FRAME_SIZE, PTHREAD_CREATE_STUB_ADDR};
use crate::loader::pthread;
use crate::memory::{read_guest_u64, MemoryManager};
use crate::os::threads::{
    ThreadBudget, ThreadMode, ThreadOutcome, ThreadReport, THREAD_TRACE_ENV,
};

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
    /// semantics and whether pending threads run at safe points).
    pub fn set_thread_mode(&mut self, mode: ThreadMode) {
        self.threads.mode = mode;
        self.engine
            .get_data_mut()
            .trampolines
            .set_thread_auto_run(mode == ThreadMode::SafePoint);
    }

    pub fn thread_budget(&self) -> ThreadBudget {
        self.threads.budget
    }

    pub fn set_thread_budget(&mut self, budget: ThreadBudget) {
        self.threads.budget = budget;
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
        let pthread::PendingThread { start: start_routine, arg, tid } = thread;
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
        self.engine.reg_write(RegisterARM64::TPIDR_EL0, pthread::tls_of(handle))?;
        self.engine.reg_write(RegisterARM64::PC, PTHREAD_CREATE_STUB_ADDR)?;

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
            return Err(EmuError::Backend("finish_thread_run without an active thread".into()));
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
                    format!("segment budget ({}) exhausted", self.threads.budget.max_segments)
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
            st.trampolines.swap_pthread_exit_stack(active.saved_exit_stack);
            st.trampolines.threads.running = None;
            st.trampolines.record_thread_end(active.handle, outcome.retval());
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
            let mut mem =
                std::mem::replace(&mut self.engine.get_data_mut().mem, MemoryManager::new(0, 0));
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
        if report.outcome.is_finished() {
            tracing::info!(target: "runidbg::thread", "thread run: {report}");
        } else {
            tracing::warn!(target: "runidbg::thread", "thread abandoned: {report}");
        }
        self.engine
            .get_data()
            .vfs
            .breadcrumbs()
            .push(format!("[THREAD] {report}"));
        if let Ok(path) = std::env::var(THREAD_TRACE_ENV) {
            if !path.is_empty() {
                if let Ok(mut f) = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&path)
                {
                    let _ = writeln!(f, "{report}");
                }
            }
        }
        self.threads.reports.push(report.clone());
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
        if let Err(e) = self.run_pending_threads() {
            tracing::warn!(target: "runidbg::thread", "safe-point thread run failed: {e}");
        }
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
