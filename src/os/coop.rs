//! Deterministic M:1 cooperative thread scheduler kernel for `ThreadMode::Cooperative`.
//!
//! Lives inside [`crate::os::VirtualFs`] so both ARM64 Linux syscalls (`futex`, `nanosleep`,
//! `sched_yield`, `clone`/`clone3`, `set_tid_address`, `exit`) and libc HLE trampolines
//! (`pthread_create`, `pthread_join`, `pthread_detach`, `pthread_mutex_*`, `pthread_cond_*`,
//! `pthread_rwlock_*`, `sem_*`, `sleep`/`usleep`/`nanosleep`) share one deterministic,
//! single-CPU kernel state without changing existing callback signatures.
//!
//! All collections use `BTreeMap` / `VecDeque` for 100% deterministic scheduling order.

use std::collections::{BTreeMap, VecDeque};
use std::fmt;

use crate::backend::GenericCpuContext;

/// Default instruction quantum when multiple native threads are runnable.
pub const DEFAULT_QUANTUM_INSNS: usize = 50_000;

/// POSIX mutex type (`PTHREAD_MUTEX_*` in bionic).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MutexKind {
    #[default]
    Normal,
    Recursive,
    ErrorCheck,
}

impl MutexKind {
    pub fn from_bionic(val: i32) -> Option<Self> {
        match val {
            0 => Some(Self::Normal),
            1 => Some(Self::Recursive),
            2 => Some(Self::ErrorCheck),
            _ => None,
        }
    }

    pub fn to_bionic(self) -> i32 {
        match self {
            Self::Normal => 0,
            Self::Recursive => 1,
            Self::ErrorCheck => 2,
        }
    }
}

/// Lifecycle / blocking state of one cooperative guest thread.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoopThreadState {
    Runnable,
    Running,
    BlockedFutex {
        uaddr: u64,
        bitset: u32,
        deadline_ns: Option<u64>,
    },
    BlockedMutex {
        mutex_addr: u64,
    },
    BlockedCond {
        cond_addr: u64,
        mutex_addr: u64,
        deadline_ns: Option<u64>,
    },
    BlockedRwLock {
        rwlock_addr: u64,
        writer: bool,
    },
    BlockedSem {
        sem_addr: u64,
        deadline_ns: Option<u64>,
    },
    BlockedJoin {
        target_handle: u64,
        retval_out: u64,
    },
    Sleeping {
        wake_ns: u64,
        rem_addr: u64,
    },
    Exited {
        retval: u64,
    },
    Abandoned {
        reason: String,
    },
}

impl CoopThreadState {
    pub fn is_terminal(&self) -> bool {
        matches!(self, Self::Exited { .. } | Self::Abandoned { .. })
    }

    pub fn deadline_ns(&self) -> Option<u64> {
        match *self {
            Self::BlockedFutex { deadline_ns, .. }
            | Self::BlockedCond { deadline_ns, .. }
            | Self::BlockedSem { deadline_ns, .. } => deadline_ns,
            Self::Sleeping { wake_ns, .. } => Some(wake_ns),
            _ => None,
        }
    }
}

impl fmt::Display for CoopThreadState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Runnable => write!(f, "Runnable"),
            Self::Running => write!(f, "Running"),
            Self::BlockedFutex { uaddr, deadline_ns, .. } => {
                write!(f, "BlockedFutex(0x{uaddr:x}, deadline={deadline_ns:?})")
            }
            Self::BlockedMutex { mutex_addr } => write!(f, "BlockedMutex(0x{mutex_addr:x})"),
            Self::BlockedCond { cond_addr, mutex_addr, deadline_ns } => {
                write!(f, "BlockedCond(cond=0x{cond_addr:x}, mutex=0x{mutex_addr:x}, deadline={deadline_ns:?})")
            }
            Self::BlockedRwLock { rwlock_addr, writer } => {
                write!(f, "BlockedRwLock(0x{rwlock_addr:x}, writer={writer})")
            }
            Self::BlockedSem { sem_addr, deadline_ns } => {
                write!(f, "BlockedSem(0x{sem_addr:x}, deadline={deadline_ns:?})")
            }
            Self::BlockedJoin { target_handle, .. } => {
                write!(f, "BlockedJoin(handle=0x{target_handle:x})")
            }
            Self::Sleeping { wake_ns, .. } => write!(f, "Sleeping(wake_ns={wake_ns})"),
            Self::Exited { retval } => write!(f, "Exited(retval=0x{retval:x})"),
            Self::Abandoned { reason } => write!(f, "Abandoned({reason})"),
        }
    }
}

/// Reason a syscall or HLE requested a cooperative yield out of the CPU loop.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoopYieldKind {
    Yield,
    /// Re-enter the scheduler keeping the current thread at the front so a previously unbounded
    /// slice is immediately capped to `quantum_insns` once another thread becomes runnable.
    Reslice,
    Sleep {
        wake_ns: u64,
        rem_addr: u64,
    },
    BlockFutex {
        uaddr: u64,
        bitset: u32,
        deadline_ns: Option<u64>,
    },
    BlockMutex {
        mutex_addr: u64,
    },
    BlockCond {
        cond_addr: u64,
        mutex_addr: u64,
        deadline_ns: Option<u64>,
    },
    BlockRwLock {
        rwlock_addr: u64,
        writer: bool,
    },
    BlockSem {
        sem_addr: u64,
        deadline_ns: Option<u64>,
    },
    BlockJoin {
        target_handle: u64,
        retval_out: u64,
    },
    ThreadExit {
        retval: u64,
        is_raw_exit: bool,
    },
}

/// Pending yield request raised inside an SVC or HLE hook before stopping the CPU backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoopYield {
    pub kind: CoopYieldKind,
    /// `true` for HLE trampoline hooks (where Unicorn stops at the `RET` slot before returning to
    /// `LR`), `false` for `SVC #0` handlers (where `PC` is already `next_pc`).
    pub resume_at_lr: bool,
}

/// Thread control block for one cooperative guest thread.
#[derive(Debug, Clone)]
pub struct CoopThread {
    pub tid: u32,
    /// `pthread_t` handle (`pthread::MAIN` for main, `0` for raw `clone(CLONE_VM)` threads).
    pub handle: u64,
    pub is_main: bool,
    pub detached: bool,
    pub joined: bool,
    pub start_routine: u64,
    pub arg: u64,
    pub ctx: Option<GenericCpuContext>,
    pub stack_base: u64,
    pub stack_top: u64,
    pub tls_base: u64,
    pub errno_addr: u64,
    pub errno_val: u32,
    /// If set (e.g. timed-out `sem_timedwait`), written to `errno_addr` when thread resumes.
    pub pending_errno: Option<u32>,
    /// Per-thread `JniVm::pending_exception` handle (raw `u64` of `JObjectRef`).
    pub jni_pending_exception: u64,
    /// Per-thread `pthread_exit` frame unwind stack.
    pub exit_stack: Vec<(u64, u64)>,
    /// Guest address for `CLONE_CHILD_CLEARTID` / `set_tid_address`: zeroed + `FUTEX_WAKE(1)` on exit.
    pub clear_child_tid: u64,
    /// Stack slot where `PTHREAD_CREATE_STUB_ADDR` writes `start_routine`'s return value.
    pub retval_slot: u64,
    /// Frame SP pushed by `PTHREAD_CREATE_STUB_ADDR` (for classifying `Exited` vs `Returned`).
    pub stub_frame: Option<(u64, u64)>,
    pub state: CoopThreadState,
    pub insns_executed: u64,
    pub segments: usize,
}

impl CoopThread {
    /// The thread ran a whole slice of `insns` without yielding.
    pub(crate) fn use_up_slice(&mut self, insns: usize) {
        self.insns_executed = self.insns_executed.saturating_add(insns as u64);
        self.segments = self.segments.saturating_sub(1);
    }
}

#[derive(Debug, Clone, Default)]
pub struct MutexState {
    pub kind: MutexKind,
    pub owner: Option<u32>,
    pub count: u32,
    pub waiters: VecDeque<u32>,
}

#[derive(Debug, Clone, Default)]
pub struct CondState {
    pub clock_id: i32,
    pub waiters: VecDeque<u32>,
}

#[derive(Debug, Clone, Default)]
pub struct RwLockState {
    pub readers: usize,
    pub writer: Option<u32>,
    /// `(tid, is_writer)`
    pub waiters: VecDeque<(u32, bool)>,
}

#[derive(Debug, Clone, Default)]
pub struct SemState {
    pub count: u32,
    pub waiters: VecDeque<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FutexWaiter {
    pub tid: u32,
    pub bitset: u32,
}

/// Result of `CoopKernel::mutex_lock`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LockResult {
    Acquired,
    WouldBlock,
    Error(u64),
}

/// Actions the emulator must execute in guest memory after a thread exits.
#[derive(Debug, Clone, Default)]
pub struct ThreadExitEffects {
    /// If non-zero, write `0u32` to this address and wake 1 futex waiter.
    pub clear_child_tid: u64,
    /// If a `pthread_join` caller was waiting, write `(retval_out, retval)` to guest memory.
    pub join_writeback: Option<(u64, u64)>,
    /// `pthread_t` handle whose stack/TLS should be released now (detached or already joined).
    pub release_handle: Option<u64>,
}

/// Snapshot summary of cooperative scheduler state (exposed to Rust callers and `bridge-v4`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoopStatus {
    pub active_tid: u32,
    pub runnable_tids: Vec<u32>,
    pub live_worker_count: usize,
    pub blocked_count: usize,
    pub earliest_deadline_ns: Option<u64>,
}

/// Outcome of a bounded `step_coop_quantum` call (used by `bridge-v4` / `emu.sched.step`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoopStepOutcome {
    /// Main thread returned from its current top-level call with `(x0, d0)`.
    MainReturned { x0: u64, d0: u64 },
    /// Bounded quantum completed; more native work remains runnable.
    Yielded {
        active_tid: u32,
        runnable_count: usize,
        live_workers: usize,
        earliest_deadline_ns: Option<u64>,
    },
    /// Active thread hit a deferred JNI handler slot (must be serviced by JS / dexrs).
    PendingJni { tid: u32, slot_addr: u64 },
    /// Zero native threads are currently runnable (either waiting on timers, blocked on a
    /// cross-VM wakeup / mutex / futex, or all workers finished).
    Idle {
        live_workers: usize,
        blocked_count: usize,
        earliest_deadline_ns: Option<u64>,
        deadlock_report: Option<String>,
    },
}

/// Cooperative scheduler kernel state stored inside [`crate::os::VirtualFs`].
#[derive(Debug, Clone)]
pub struct CoopKernel {
    pub enabled: bool,
    /// When `true`, an external co-scheduler (e.g. `dexrs` via `bridge-v4`) drives time
    /// advancement and cross-VM interleaving, so sleeps park even with only 1 native thread.
    pub external_co_sched: bool,
    /// `true` while the currently executing slice has no quantum cap (`!slice_is_quantum`).
    pub slice_unbounded: bool,
    pub quantum_insns: usize,
    /// Offset added to `vfs.pid` to allocate fresh kernel TIDs for `clone(CLONE_VM)` / `pthread_create`.
    pub next_tid_seq: u32,
    pub active_tid: u32,
    pub threads: BTreeMap<u32, CoopThread>,
    pub handle_to_tid: BTreeMap<u64, u32>,
    pub run_queue: VecDeque<u32>,
    pub yield_req: Option<CoopYield>,
    /// The active thread stopped the run with `exit`, `_exit`, `abort` or `exit_group`.
    pub exit_req: Option<String>,
    pub mutexes: BTreeMap<u64, MutexState>,
    pub conds: BTreeMap<u64, CondState>,
    pub rwlocks: BTreeMap<u64, RwLockState>,
    pub sems: BTreeMap<u64, SemState>,
    pub futex_waiters: BTreeMap<u64, VecDeque<FutexWaiter>>,
    /// Detached thread handles ready to unmap on the next safe boundary.
    pub pending_releases: Vec<u64>,
}

impl Default for CoopKernel {
    fn default() -> Self {
        Self {
            enabled: false,
            external_co_sched: false,
            slice_unbounded: false,
            quantum_insns: DEFAULT_QUANTUM_INSNS,
            next_tid_seq: 1,
            active_tid: 0,
            threads: BTreeMap::new(),
            handle_to_tid: BTreeMap::new(),
            run_queue: VecDeque::new(),
            yield_req: None,
            exit_req: None,
            mutexes: BTreeMap::new(),
            conds: BTreeMap::new(),
            rwlocks: BTreeMap::new(),
            sems: BTreeMap::new(),
            futex_waiters: BTreeMap::new(),
            pending_releases: Vec::new(),
        }
    }
}

impl CoopKernel {
    /// Allocates a monotonically increasing TID (`pid + next_tid_seq`), ensuring uniqueness.
    pub fn alloc_tid(&mut self, pid: u32) -> u32 {
        loop {
            let tid = pid.saturating_add(self.next_tid_seq);
            self.next_tid_seq = self.next_tid_seq.saturating_add(1);
            if tid != pid && !self.threads.contains_key(&tid) {
                return tid;
            }
        }
    }

    /// Registers (or refreshes) the main thread TCB before executing a top-level call.
    pub fn ensure_main_thread(
        &mut self,
        pid: u32,
        handle: u64,
        stack_base: u64,
        stack_top: u64,
        tls_base: u64,
        errno_addr: u64,
    ) {
        if let Some(t) = self.threads.get_mut(&pid) {
            t.stack_base = stack_base;
            t.stack_top = stack_top;
            t.tls_base = tls_base;
            t.errno_addr = errno_addr;
            t.state = CoopThreadState::Running;
            self.active_tid = pid;
            return;
        }
        let main = CoopThread {
            tid: pid,
            handle,
            is_main: true,
            detached: false,
            joined: false,
            start_routine: 0,
            arg: 0,
            ctx: None,
            stack_base,
            stack_top,
            tls_base,
            errno_addr,
            errno_val: 0,
            pending_errno: None,
            jni_pending_exception: 0,
            exit_stack: Vec::new(),
            clear_child_tid: 0,
            retval_slot: 0,
            stub_frame: None,
            state: CoopThreadState::Running,
            insns_executed: 0,
            segments: 0,
        };
        self.threads.insert(pid, main);
        if handle != 0 {
            self.handle_to_tid.insert(handle, pid);
        }
        self.active_tid = pid;
    }

    /// Spawns a new `pthread_create` worker thread and pushes it onto `run_queue`.
    #[allow(clippy::too_many_arguments)]
    pub fn spawn_pthread(
        &mut self,
        tid: u32,
        handle: u64,
        start_routine: u64,
        arg: u64,
        stack_base: u64,
        stack_top: u64,
        tls_base: u64,
        errno_addr: u64,
        retval_slot: u64,
        stub_frame: (u64, u64),
        detached: bool,
        init_ctx: GenericCpuContext,
    ) {
        let thread = CoopThread {
            tid,
            handle,
            is_main: false,
            detached,
            joined: false,
            start_routine,
            arg,
            ctx: Some(init_ctx),
            stack_base,
            stack_top,
            tls_base,
            errno_addr,
            errno_val: 0,
            pending_errno: None,
            jni_pending_exception: 0,
            exit_stack: vec![stub_frame],
            clear_child_tid: 0,
            retval_slot,
            stub_frame: Some(stub_frame),
            state: CoopThreadState::Runnable,
            insns_executed: 0,
            segments: 0,
        };
        self.threads.insert(tid, thread);
        if handle != 0 {
            self.handle_to_tid.insert(handle, tid);
        }
        self.run_queue.push_back(tid);
    }

    /// Spawns a raw `clone(CLONE_VM)` / `clone3` thread with a cloned register context.
    pub fn spawn_raw_clone(
        &mut self,
        tid: u32,
        ctx: GenericCpuContext,
        clear_child_tid: u64,
        stack_top: u64,
        tls_base: u64,
        errno_addr: u64,
    ) {
        let start_routine = ctx.pc;
        let thread = CoopThread {
            tid,
            handle: 0,
            is_main: false,
            detached: true,
            joined: false,
            start_routine,
            arg: 0,
            ctx: Some(ctx),
            stack_base: stack_top.saturating_sub(1 << 20),
            stack_top,
            tls_base,
            errno_addr,
            errno_val: 0,
            pending_errno: None,
            jni_pending_exception: 0,
            exit_stack: Vec::new(),
            clear_child_tid,
            retval_slot: 0,
            stub_frame: None,
            state: CoopThreadState::Runnable,
            insns_executed: 0,
            segments: 0,
        };
        self.threads.insert(tid, thread);
        self.run_queue.push_back(tid);
    }

    /// Enqueues a yield request if none is already pending.
    pub fn request_yield(&mut self, kind: CoopYieldKind, resume_at_lr: bool) {
        self.yield_req = Some(CoopYield { kind, resume_at_lr });
    }

    /// Breaks out of an unbounded slice as soon as another runnable thread exists so quantum
    /// preemption immediately takes effect.
    pub fn maybe_request_reslice(&mut self, resume_at_lr: bool) -> bool {
        if self.enabled
            && self.slice_unbounded
            && self.yield_req.is_none()
            && self.has_other_runnable()
        {
            self.request_yield(CoopYieldKind::Reslice, resume_at_lr);
            true
        } else {
            false
        }
    }

    /// Marks `tid` runnable at the front of `run_queue` (used by `Reslice`).
    pub fn make_runnable_front(&mut self, tid: u32) {
        if let Some(t) = self.threads.get_mut(&tid) {
            if !t.state.is_terminal() {
                t.state = CoopThreadState::Runnable;
                self.run_queue.retain(|&q| q != tid);
                self.run_queue.push_front(tid);
            }
        }
    }

    /// Whether at least one other thread (besides `active_tid`) is currently `Runnable`.
    pub fn has_other_runnable(&self) -> bool {
        self.run_queue
            .iter()
            .any(|&tid| tid != self.active_tid && self.is_runnable(tid))
    }

    /// Whether at least one non-terminal thread exists other than `active_tid`.
    pub fn has_other_live_threads(&self) -> bool {
        self.threads
            .iter()
            .any(|(&tid, t)| tid != self.active_tid && !t.state.is_terminal())
    }

    /// Whether `sleep`/`usleep`/`nanosleep` should park instead of immediately advancing the clock.
    pub fn should_park_sleep(&self) -> bool {
        self.enabled && (self.external_co_sched || self.has_other_live_threads())
    }

    /// Whether `tid` is in `CoopThreadState::Runnable`.
    pub fn is_runnable(&self, tid: u32) -> bool {
        self.threads
            .get(&tid)
            .is_some_and(|t| matches!(t.state, CoopThreadState::Runnable))
    }

    /// Marks `tid` runnable and appends it to `run_queue` if not already queued.
    pub fn make_runnable(&mut self, tid: u32) {
        if let Some(t) = self.threads.get_mut(&tid) {
            if !t.state.is_terminal() {
                t.state = CoopThreadState::Runnable;
                if !self.run_queue.contains(&tid) {
                    self.run_queue.push_back(tid);
                }
            }
        }
    }

    /// Pops the next genuinely `Runnable` TID from `run_queue`.
    pub fn pop_next_runnable(&mut self) -> Option<u32> {
        while let Some(tid) = self.run_queue.pop_front() {
            if self.is_runnable(tid) {
                return Some(tid);
            }
        }
        None
    }

    /// Returns the earliest wakeup deadline across all sleeping / timed-blocked threads.
    pub fn earliest_deadline_ns(&self) -> Option<u64> {
        self.threads
            .values()
            .filter_map(|t| t.state.deadline_ns())
            .min()
    }

    /// Wakes every thread whose timer / timeout deadline is `<= now_ns`. Returns count woken.
    pub fn wake_expired_timers(&mut self, now_ns: u64) -> usize {
        let expired: Vec<(u32, CoopThreadState)> = self
            .threads
            .iter()
            .filter_map(|(&tid, t)| {
                t.state
                    .deadline_ns()
                    .filter(|&dl| dl <= now_ns)
                    .map(|_| (tid, t.state.clone()))
            })
            .collect();

        let mut woken = 0usize;
        for (tid, st) in expired {
            match st {
                CoopThreadState::Sleeping { .. } => {
                    if let Some(t) = self.threads.get_mut(&tid) {
                        if let Some(ctx) = t.ctx.as_mut() {
                            ctx.x[0] = 0;
                        }
                    }
                    self.make_runnable(tid);
                    woken += 1;
                }
                CoopThreadState::BlockedFutex { uaddr, .. } => {
                    if let Some(q) = self.futex_waiters.get_mut(&uaddr) {
                        q.retain(|w| w.tid != tid);
                        if q.is_empty() {
                            self.futex_waiters.remove(&uaddr);
                        }
                    }
                    if let Some(t) = self.threads.get_mut(&tid) {
                        if let Some(ctx) = t.ctx.as_mut() {
                            ctx.x[0] = (-110i64) as u64; // -ETIMEDOUT
                        }
                    }
                    self.make_runnable(tid);
                    woken += 1;
                }
                CoopThreadState::BlockedCond {
                    cond_addr,
                    mutex_addr,
                    ..
                } => {
                    if let Some(c) = self.conds.get_mut(&cond_addr) {
                        c.waiters.retain(|&w| w != tid);
                    }
                    self.finish_cond_wake(tid, mutex_addr, 110); // ETIMEDOUT
                    woken += 1;
                }
                CoopThreadState::BlockedSem { sem_addr, .. } => {
                    if let Some(s) = self.sems.get_mut(&sem_addr) {
                        s.waiters.retain(|&w| w != tid);
                    }
                    if let Some(t) = self.threads.get_mut(&tid) {
                        if let Some(ctx) = t.ctx.as_mut() {
                            ctx.x[0] = (-1i64) as u64;
                        }
                        t.pending_errno = Some(110); // ETIMEDOUT
                    }
                    self.make_runnable(tid);
                    woken += 1;
                }
                _ => {}
            }
        }
        woken
    }

    // ---- Futex ----

    pub fn futex_enqueue(&mut self, uaddr: u64, tid: u32, bitset: u32) {
        let q = self.futex_waiters.entry(uaddr).or_default();
        if !q.iter().any(|w| w.tid == tid) {
            q.push_back(FutexWaiter { tid, bitset });
        }
    }

    pub fn futex_wake(&mut self, uaddr: u64, max_wake: usize, bitset: u32) -> usize {
        if max_wake == 0 || bitset == 0 {
            return 0;
        }
        let mut woken_tids = Vec::new();
        if let Some(q) = self.futex_waiters.get_mut(&uaddr) {
            let mut i = 0;
            while i < q.len() && woken_tids.len() < max_wake {
                if (q[i].bitset & bitset) != 0 {
                    if let Some(w) = q.remove(i) {
                        woken_tids.push(w.tid);
                        continue;
                    }
                }
                i += 1;
            }
            if q.is_empty() {
                self.futex_waiters.remove(&uaddr);
            }
        }
        let mut count = 0;
        for tid in woken_tids {
            let is_waiting = self.threads.get(&tid).is_some_and(|t| {
                matches!(t.state, CoopThreadState::BlockedFutex { uaddr: a, .. } if a == uaddr)
            });
            if is_waiting {
                if let Some(t) = self.threads.get_mut(&tid) {
                    if let Some(ctx) = t.ctx.as_mut() {
                        ctx.x[0] = 0;
                    }
                }
                self.make_runnable(tid);
                count += 1;
            }
        }
        count
    }

    /// `FUTEX_REQUEUE` / `FUTEX_CMP_REQUEUE`: wake up to `max_wake` on `uaddr`, then move up to
    /// `max_requeue` remaining waiters from `uaddr` to `uaddr2`. Returns `(woken, requeued)`.
    pub fn futex_requeue(
        &mut self,
        uaddr: u64,
        uaddr2: u64,
        max_wake: usize,
        max_requeue: usize,
    ) -> (usize, usize) {
        let woken = self.futex_wake(uaddr, max_wake, u32::MAX);
        let mut moved = Vec::new();
        if max_requeue > 0 && uaddr != uaddr2 {
            if let Some(q) = self.futex_waiters.get_mut(&uaddr) {
                while moved.len() < max_requeue {
                    match q.pop_front() {
                        Some(w) => moved.push(w),
                        None => break,
                    }
                }
                if q.is_empty() {
                    self.futex_waiters.remove(&uaddr);
                }
            }
            for w in &moved {
                if let Some(t) = self.threads.get_mut(&w.tid) {
                    if let CoopThreadState::BlockedFutex { uaddr: a, .. } = &mut t.state {
                        *a = uaddr2;
                    }
                }
                self.futex_waiters.entry(uaddr2).or_default().push_back(*w);
            }
        }
        (woken, moved.len())
    }

    // ---- pthread_mutex ----

    pub fn mutex_init(&mut self, addr: u64, kind: MutexKind) {
        self.mutexes.insert(
            addr,
            MutexState {
                kind,
                owner: None,
                count: 0,
                waiters: VecDeque::new(),
            },
        );
    }

    pub fn mutex_destroy(&mut self, addr: u64) -> u64 {
        if self
            .mutexes
            .get(&addr)
            .is_some_and(|m| m.owner.is_some() || !m.waiters.is_empty())
        {
            return 16; // EBUSY
        }
        self.mutexes.remove(&addr);
        0
    }

    pub fn mutex_lock(&mut self, addr: u64, tid: u32) -> LockResult {
        let m = self.mutexes.entry(addr).or_default();
        match m.owner {
            None => {
                m.owner = Some(tid);
                m.count = 1;
                LockResult::Acquired
            }
            Some(owner) if owner == tid => match m.kind {
                MutexKind::Recursive => {
                    m.count = m.count.saturating_add(1);
                    LockResult::Acquired
                }
                MutexKind::ErrorCheck => LockResult::Error(35), // EDEADLK
                MutexKind::Normal => {
                    if !m.waiters.contains(&tid) {
                        m.waiters.push_back(tid);
                    }
                    LockResult::WouldBlock
                }
            },
            Some(_) => {
                if !m.waiters.contains(&tid) {
                    m.waiters.push_back(tid);
                }
                LockResult::WouldBlock
            }
        }
    }

    pub fn mutex_trylock(&mut self, addr: u64, tid: u32) -> u64 {
        let m = self.mutexes.entry(addr).or_default();
        match m.owner {
            None => {
                m.owner = Some(tid);
                m.count = 1;
                0
            }
            Some(owner) if owner == tid && m.kind == MutexKind::Recursive => {
                m.count = m.count.saturating_add(1);
                0
            }
            Some(_) => 16, // EBUSY
        }
    }

    pub fn mutex_unlock(&mut self, addr: u64, tid: u32) -> u64 {
        let next_owner = {
            let Some(m) = self.mutexes.get_mut(&addr) else {
                return 0;
            };
            if m.owner != Some(tid) {
                return match m.kind {
                    MutexKind::Normal => 0,
                    MutexKind::Recursive | MutexKind::ErrorCheck => 1, // EPERM
                };
            }
            if m.count > 1 {
                m.count -= 1;
                return 0;
            }
            let mut chosen = None;
            while let Some(w) = m.waiters.pop_front() {
                if self
                    .threads
                    .get(&w)
                    .is_some_and(|t| matches!(t.state, CoopThreadState::BlockedMutex { mutex_addr } if mutex_addr == addr))
                {
                    chosen = Some(w);
                    break;
                }
            }
            if let Some(next) = chosen {
                m.owner = Some(next);
                m.count = 1;
            } else {
                m.owner = None;
                m.count = 0;
            }
            chosen
        };
        if let Some(next) = next_owner {
            // Preserve `ctx.x[0]` (0 for mutex_lock, or ETIMEDOUT for timed-out cond_timedwait).
            self.make_runnable(next);
        }
        0
    }

    // ---- pthread_cond ----

    pub fn cond_init(&mut self, addr: u64, clock_id: i32) {
        self.conds.insert(
            addr,
            CondState {
                clock_id,
                waiters: VecDeque::new(),
            },
        );
    }

    pub fn cond_clock_id(&self, addr: u64) -> i32 {
        self.conds.get(&addr).map_or(0, |c| c.clock_id)
    }

    pub fn cond_destroy(&mut self, addr: u64) -> u64 {
        if self
            .conds
            .get(&addr)
            .is_some_and(|c| !c.waiters.is_empty())
        {
            return 16; // EBUSY
        }
        self.conds.remove(&addr);
        0
    }

    /// Unlocks `mutex_addr`, enqueues `tid` on `cond_addr`, and requests `BlockCond`.
    pub fn cond_wait(
        &mut self,
        cond_addr: u64,
        mutex_addr: u64,
        tid: u32,
        deadline_ns: Option<u64>,
    ) {
        let _ = self.mutex_unlock(mutex_addr, tid);
        let c = self.conds.entry(cond_addr).or_default();
        if !c.waiters.contains(&tid) {
            c.waiters.push_back(tid);
        }
        self.request_yield(
            CoopYieldKind::BlockCond {
                cond_addr,
                mutex_addr,
                deadline_ns,
            },
            true,
        );
    }

    fn finish_cond_wake(&mut self, tid: u32, mutex_addr: u64, ret_code: u64) {
        if let Some(t) = self.threads.get_mut(&tid) {
            if t.state.is_terminal() {
                return;
            }
            if let Some(ctx) = t.ctx.as_mut() {
                ctx.x[0] = ret_code;
            }
        }
        match self.mutex_lock(mutex_addr, tid) {
            LockResult::Acquired => self.make_runnable(tid),
            LockResult::WouldBlock => {
                if let Some(t) = self.threads.get_mut(&tid) {
                    t.state = CoopThreadState::BlockedMutex { mutex_addr };
                }
            }
            LockResult::Error(_) => self.make_runnable(tid),
        }
    }

    pub fn cond_signal(&mut self, cond_addr: u64, broadcast: bool) {
        let mut to_wake = Vec::new();
        if let Some(c) = self.conds.get_mut(&cond_addr) {
            if broadcast {
                while let Some(w) = c.waiters.pop_front() {
                    to_wake.push(w);
                }
            } else {
                while let Some(w) = c.waiters.pop_front() {
                    let active_wait = self.threads.get(&w).is_some_and(|t| {
                        matches!(t.state, CoopThreadState::BlockedCond { cond_addr: ca, .. } if ca == cond_addr)
                    });
                    if active_wait {
                        to_wake.push(w);
                        break;
                    }
                }
            }
        }
        for w in to_wake {
            let mutex_addr = self.threads.get(&w).and_then(|t| match t.state {
                CoopThreadState::BlockedCond {
                    cond_addr: ca,
                    mutex_addr,
                    ..
                } if ca == cond_addr => Some(mutex_addr),
                _ => None,
            });
            if let Some(m) = mutex_addr {
                self.finish_cond_wake(w, m, 0);
            }
        }
    }

    // ---- pthread_rwlock ----

    pub fn rwlock_init(&mut self, addr: u64) {
        self.rwlocks.entry(addr).or_default();
    }

    pub fn rwlock_destroy(&mut self, addr: u64) -> u64 {
        if self
            .rwlocks
            .get(&addr)
            .is_some_and(|r| r.readers > 0 || r.writer.is_some() || !r.waiters.is_empty())
        {
            return 16; // EBUSY
        }
        self.rwlocks.remove(&addr);
        0
    }

    pub fn rwlock_rdlock(&mut self, addr: u64, tid: u32) -> LockResult {
        let r = self.rwlocks.entry(addr).or_default();
        let writer_waiting = r.waiters.iter().any(|&(_, is_w)| is_w);
        if r.writer.is_none() && !writer_waiting {
            r.readers += 1;
            LockResult::Acquired
        } else {
            if !r.waiters.iter().any(|&(t, _)| t == tid) {
                r.waiters.push_back((tid, false));
            }
            LockResult::WouldBlock
        }
    }

    pub fn rwlock_tryrdlock(&mut self, addr: u64) -> u64 {
        let r = self.rwlocks.entry(addr).or_default();
        if r.writer.is_none() {
            r.readers += 1;
            0
        } else {
            16 // EBUSY
        }
    }

    pub fn rwlock_wrlock(&mut self, addr: u64, tid: u32) -> LockResult {
        let r = self.rwlocks.entry(addr).or_default();
        if r.writer.is_none() && r.readers == 0 {
            r.writer = Some(tid);
            LockResult::Acquired
        } else {
            if !r.waiters.iter().any(|&(t, _)| t == tid) {
                r.waiters.push_back((tid, true));
            }
            LockResult::WouldBlock
        }
    }

    pub fn rwlock_trywrlock(&mut self, addr: u64, tid: u32) -> u64 {
        let r = self.rwlocks.entry(addr).or_default();
        if r.writer.is_none() && r.readers == 0 {
            r.writer = Some(tid);
            0
        } else {
            16 // EBUSY
        }
    }

    pub fn rwlock_unlock(&mut self, addr: u64, tid: u32) -> u64 {
        let mut to_wake = Vec::new();
        if let Some(r) = self.rwlocks.get_mut(&addr) {
            if r.writer == Some(tid) {
                r.writer = None;
            } else if r.readers > 0 {
                r.readers -= 1;
            }
            if r.writer.is_none() && r.readers == 0 {
                while let Some(&(w_tid, is_w)) = r.waiters.front() {
                    let valid = self.threads.get(&w_tid).is_some_and(|t| {
                        matches!(t.state, CoopThreadState::BlockedRwLock { rwlock_addr, .. } if rwlock_addr == addr)
                    });
                    if !valid {
                        r.waiters.pop_front();
                        continue;
                    }
                    if is_w {
                        if to_wake.is_empty() {
                            r.waiters.pop_front();
                            r.writer = Some(w_tid);
                            to_wake.push(w_tid);
                        }
                        break;
                    } else {
                        r.waiters.pop_front();
                        r.readers += 1;
                        to_wake.push(w_tid);
                    }
                }
            }
        }
        for w in to_wake {
            if let Some(t) = self.threads.get_mut(&w) {
                if let Some(ctx) = t.ctx.as_mut() {
                    ctx.x[0] = 0;
                }
            }
            self.make_runnable(w);
        }
        0
    }

    // ---- POSIX sem_* ----

    pub fn sem_init(&mut self, addr: u64, value: u32) {
        self.sems.insert(
            addr,
            SemState {
                count: value,
                waiters: VecDeque::new(),
            },
        );
    }

    pub fn sem_destroy(&mut self, addr: u64) -> u64 {
        self.sems.remove(&addr);
        0
    }

    pub fn sem_trywait(&mut self, addr: u64) -> bool {
        let s = self.sems.entry(addr).or_default();
        if s.count > 0 {
            s.count -= 1;
            true
        } else {
            false
        }
    }

    pub fn sem_wait(&mut self, addr: u64, tid: u32, deadline_ns: Option<u64>) -> bool {
        let s = self.sems.entry(addr).or_default();
        if s.count > 0 {
            s.count -= 1;
            true
        } else {
            if !s.waiters.contains(&tid) {
                s.waiters.push_back(tid);
            }
            self.request_yield(
                CoopYieldKind::BlockSem {
                    sem_addr: addr,
                    deadline_ns,
                },
                true,
            );
            false
        }
    }

    pub fn sem_post(&mut self, addr: u64) {
        let mut woken = None;
        let s = self.sems.entry(addr).or_default();
        while let Some(w) = s.waiters.pop_front() {
            if self.threads.get(&w).is_some_and(|t| {
                matches!(t.state, CoopThreadState::BlockedSem { sem_addr, .. } if sem_addr == addr)
            }) {
                woken = Some(w);
                break;
            }
        }
        if let Some(w) = woken {
            if let Some(t) = self.threads.get_mut(&w) {
                if let Some(ctx) = t.ctx.as_mut() {
                    ctx.x[0] = 0;
                }
            }
            self.make_runnable(w);
        } else {
            s.count = s.count.saturating_add(1);
        }
    }

    pub fn sem_getvalue(&self, addr: u64) -> i32 {
        self.sems.get(&addr).map_or(0, |s| s.count as i32)
    }

    // ---- pthread_join / detach / exit ----

    pub fn detach_handle(&mut self, handle: u64) -> u64 {
        let Some(&tid) = self.handle_to_tid.get(&handle) else {
            return 3; // ESRCH
        };
        let Some(t) = self.threads.get_mut(&tid) else {
            return 3;
        };
        if t.detached {
            return 22; // EINVAL
        }
        t.detached = true;
        if t.state.is_terminal() && !t.joined && !t.is_main {
            t.joined = true;
            if handle != 0 {
                self.pending_releases.push(handle);
            }
        }
        0
    }

    /// Handles a thread reaching exit (`start_routine` return, `pthread_exit`, or `SYS_EXIT`).
    pub fn finish_thread(&mut self, tid: u32, retval: u64) -> ThreadExitEffects {
        let mut effects = ThreadExitEffects::default();
        let (handle, detached, clear_child_tid, is_main) = match self.threads.get_mut(&tid) {
            Some(t) => {
                t.state = CoopThreadState::Exited { retval };
                t.ctx = None;
                (t.handle, t.detached, t.clear_child_tid, t.is_main)
            }
            None => return effects,
        };
        effects.clear_child_tid = clear_child_tid;

        // Wake any joiner blocked on this thread handle.
        if handle != 0 {
            let joiner = self.threads.iter().find_map(|(&jtid, jt)| match jt.state {
                CoopThreadState::BlockedJoin {
                    target_handle,
                    retval_out,
                } if target_handle == handle => Some((jtid, retval_out)),
                _ => None,
            });
            if let Some((jtid, retval_out)) = joiner {
                if let Some(t) = self.threads.get_mut(&tid) {
                    t.joined = true;
                }
                if retval_out != 0 {
                    effects.join_writeback = Some((retval_out, retval));
                }
                if !is_main {
                    effects.release_handle = Some(handle);
                }
                if let Some(jt) = self.threads.get_mut(&jtid) {
                    if let Some(ctx) = jt.ctx.as_mut() {
                        ctx.x[0] = 0;
                    }
                }
                self.make_runnable(jtid);
            } else if detached && !is_main {
                if let Some(t) = self.threads.get_mut(&tid) {
                    t.joined = true;
                }
                effects.release_handle = Some(handle);
            }
        }

        self.run_queue.retain(|&q| q != tid);
        effects
    }

    /// Marks a thread abandoned (budget exhaustion / crash) and unblocks any joiner with 0.
    pub fn abandon_thread(&mut self, tid: u32, reason: String) -> ThreadExitEffects {
        let mut effects = ThreadExitEffects::default();
        let (handle, detached, clear_child_tid, is_main) = match self.threads.get_mut(&tid) {
            Some(t) => {
                t.state = CoopThreadState::Abandoned { reason };
                t.ctx = None;
                (t.handle, t.detached, t.clear_child_tid, t.is_main)
            }
            None => return effects,
        };
        effects.clear_child_tid = clear_child_tid;
        if handle != 0 {
            let joiner = self.threads.iter().find_map(|(&jtid, jt)| match jt.state {
                CoopThreadState::BlockedJoin {
                    target_handle,
                    retval_out,
                } if target_handle == handle => Some((jtid, retval_out)),
                _ => None,
            });
            if let Some((jtid, retval_out)) = joiner {
                if let Some(t) = self.threads.get_mut(&tid) {
                    t.joined = true;
                }
                if retval_out != 0 {
                    effects.join_writeback = Some((retval_out, 0));
                }
                if !is_main {
                    effects.release_handle = Some(handle);
                }
                if let Some(jt) = self.threads.get_mut(&jtid) {
                    if let Some(ctx) = jt.ctx.as_mut() {
                        ctx.x[0] = 0;
                    }
                }
                self.make_runnable(jtid);
            } else if detached && !is_main {
                if let Some(t) = self.threads.get_mut(&tid) {
                    t.joined = true;
                }
                effects.release_handle = Some(handle);
            }
        }
        self.run_queue.retain(|&q| q != tid);
        effects
    }

    /// Snapshot summary of live/runnable/blocked threads.
    pub fn status(&self) -> CoopStatus {
        let runnable_tids: Vec<u32> = self
            .threads
            .iter()
            .filter_map(|(&tid, t)| {
                matches!(t.state, CoopThreadState::Runnable | CoopThreadState::Running)
                    .then_some(tid)
            })
            .collect();
        let live_worker_count = self
            .threads
            .values()
            .filter(|t| !t.is_main && !t.state.is_terminal())
            .count();
        let blocked_count = self
            .threads
            .values()
            .filter(|t| {
                !t.state.is_terminal()
                    && !matches!(t.state, CoopThreadState::Runnable | CoopThreadState::Running)
            })
            .count();
        CoopStatus {
            active_tid: self.active_tid,
            runnable_tids,
            live_worker_count,
            blocked_count,
            earliest_deadline_ns: self.earliest_deadline_ns(),
        }
    }

    /// Human-readable dump of all known threads for deadlock & trace diagnostics.
    pub fn dump_threads(&self) -> String {
        let mut out = String::new();
        for (&tid, t) in &self.threads {
            let pc = t.ctx.as_ref().map_or(0, |c| c.pc);
            let role = if t.is_main { "main" } else { "worker" };
            let active = if tid == self.active_tid { "*" } else { " " };
            out.push_str(&format!(
                "{active}tid={tid} ({role}, handle=0x{:x}, detached={}) pc=0x{pc:x} insns={} state={}\n",
                t.handle, t.detached, t.insns_executed, t.state
            ));
        }
        out
    }
}
