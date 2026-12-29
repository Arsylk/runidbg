//! Children of `fork`.
//!
//! There is one address space, so the child runs first, on a copy of the parent's state that is
//! put back afterwards. It runs until it ends, calls `exec` or is stopped by a signal, which is
//! what the parent learns from `waitpid`. A child that polls a pipe for its parent stays where it is,
//! alive, as a watchdog does. What it did to files, pipes and shared memory stays.

use super::AndroidEmulator;
use crate::backend::{capture_generic_context, restore_generic_context, BackendWithData};
use crate::error::EmuResult;
use crate::os::coop::CoopKernel;
use crate::os::process::{ChildRun, ForkRequest};

const SIGSEGV: i32 = 11;

impl AndroidEmulator {
    /// Runs the child of the `fork` that stopped the guest. Returns where the parent goes on.
    pub(super) fn run_forked_child(&mut self, fork: ForkRequest) -> EmuResult<u64> {
        let mut parent = capture_generic_context(&self.engine)?;
        if fork.at_lr {
            parent.pc = parent.x[30];
        }
        parent.x[0] = fork.pid.into();
        let state = self.engine.get_data();
        // These follow one process.
        if self.tt_recorder.is_some() || self.gdb.is_some() || state.tracer.is_active() {
            return Ok(parent.pc);
        }

        let memory = state.mem.capture_image(&self.engine)?;
        let jni = state.jni.snapshot_state();
        let handles = state.trampolines.capture_snapshot();
        let descriptors = state.vfs.capture_fd_snapshot();
        let ids = (state.vfs.pid, state.vfs.ppid, state.vfs.tid);
        let (cpu, last_crash) = (self.cpu, self.last_crash.take());

        let state = self.engine.get_data_mut();
        let streams = state.trampolines.swap_zlib_streams(Default::default());
        let vfs = &mut state.vfs;
        let threads = std::mem::replace(&mut vfs.coop, CoopKernel::default());
        vfs.net.begin_child();
        (vfs.pid, vfs.ppid, vfs.tid) = (fork.pid, ids.0, fork.pid);
        vfs.process.children.clear();
        vfs.process.child = Some(ChildRun::default());
        vfs.process.traceme = false;

        let mut child = parent.clone();
        child.x[0] = 0;
        if fork.stack != 0 {
            child.sp = fork.stack;
        }
        let limit = self.threads.budget.child_instructions;
        let ran = restore_generic_context(&mut self.engine, &child)
            .and_then(|()| self.run_one_slice(child.pc, limit, 0, true));

        let state = self.engine.get_data_mut();
        let run = state.vfs.process.child.take().unwrap_or_default();
        let waits = run.waits && run.ended.is_none();
        let traced = state.vfs.process.traceme;
        let statuses = match (run.ended, &ran) {
            (Some(statuses), _) => statuses,
            (None, _) if waits => vec![0],
            (None, Err(_)) => vec![SIGSEGV],
            (None, Ok(_)) => {
                tracing::warn!(target: "runidbg::child", pid = fork.pid,
                    "the forked child did not end; the parent goes on as if it had");
                vec![0]
            }
        };

        // The memory manager is part of the engine's state, which it writes to.
        let mut mem = std::mem::replace(&mut state.mem, crate::memory::MemoryManager::new(0, 0));
        let restored = mem.restore_image(&mut self.engine, memory);
        let state = self.engine.get_data_mut();
        state.mem = mem;
        state.jni.restore_state(&jni);
        state.trampolines.restore_snapshot(&handles);
        state.trampolines.swap_zlib_streams(streams);
        state.vfs.restore_after_child(&descriptors);
        state.vfs.coop = threads;
        (state.vfs.pid, state.vfs.ppid, state.vfs.tid) = ids;
        state.manual_stop = false;
        state.tt_stopped_at_pc = false;
        state.pending_jni_slot = None;
        state.vfs.breadcrumbs().push(format!("[fork] child {} gives {statuses:x?}", fork.pid));
        if let Some(c) = state.vfs.process.children.iter_mut().find(|c| c.pid == fork.pid) {
            c.statuses = statuses;
            c.waits = waits;
            c.traced = traced;
        }
        self.cpu = cpu;
        self.last_crash = last_crash;
        restored?;
        restore_generic_context(&mut self.engine, &parent)?;
        Ok(parent.pc)
    }

    fn take_fork(&mut self) -> Option<ForkRequest> {
        self.engine.get_data_mut().vfs.process.fork_request.take()
    }

    /// [`Self::run_forked_child`] if a `fork` stopped the guest.
    pub(super) fn after_fork(&mut self) -> EmuResult<Option<u64>> {
        self.take_fork().map(|fork| self.run_forked_child(fork)).transpose()
    }

    pub(super) fn in_forked_child(&self) -> bool {
        self.engine.get_data().vfs.process.child.is_some()
    }
}
