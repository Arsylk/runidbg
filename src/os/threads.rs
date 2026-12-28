//! Guest `pthread_create` execution policy.
//!
//! runidbg is a single-CPU, deterministic emulator: guest threads never run concurrently with
//! the main flow. Historically a created thread only ran when the guest called `pthread_join`
//! on it (join-on-demand), so detached / never-joined threads (packer integrity checkers,
//! `/proc/self/maps` scanners, anti-debug watchers) never executed at all.
//!
//! [`ThreadMode::SafePoint`] additionally runs every still-pending thread at a well-defined
//! *safe point*: right after a top-level host-initiated guest call (`.init_array` entry,
//! `JNI_OnLoad`, a registered native, a script `emu.call`) returns successfully. Each thread
//! runs to completion on its own stack/TLS with its own `gettid()`, under a strict
//! per-thread budget ([`ThreadBudget`]); a thread that exhausts its budget (e.g. a
//! `while (1) { sleep(); check(); }` daemon) is abandoned with a diagnostic instead of
//! hanging or failing the outer call. Threads run in creation (tid) order.

use std::sync::atomic::{AtomicU8, Ordering};

/// When created guest threads are executed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThreadMode {
    /// Legacy behaviour: a thread runs only when the guest `pthread_join`s it;
    /// `pthread_detach` drops a pending thread (it never runs).
    JoinOnly,
    /// Pending threads also run at safe points (after top-level host calls return).
    SafePoint,
    /// Deterministic M:1 cooperative scheduler: live threads interleave on blocking sync
    /// primitives (`futex`, `pthread_mutex`, `pthread_cond`, `pthread_rwlock`, `sem_*`,
    /// `pthread_join`, `nanosleep`, `sched_yield`) and deterministic instruction quanta.
    Cooperative,
}

impl ThreadMode {
    pub fn as_str(self) -> &'static str {
        match self {
            ThreadMode::JoinOnly => "join",
            ThreadMode::SafePoint => "safepoint",
            ThreadMode::Cooperative => "cooperative",
        }
    }
}

impl std::str::FromStr for ThreadMode {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "join" | "join-only" | "joinonly" | "off" | "legacy" | "0" | "false" => {
                Ok(ThreadMode::JoinOnly)
            }
            "safepoint" | "safe-point" | "on" | "run" | "1" | "true" => Ok(ThreadMode::SafePoint),
            "coop" | "cooperative" | "sched" | "scheduler" | "2" => Ok(ThreadMode::Cooperative),
            other => Err(format!(
                "unknown thread mode `{other}` (expected `cooperative`, `safepoint` or `join`)"
            )),
        }
    }
}

/// Default thread mode when nothing else (builder / CLI / env) selects one.
pub const BUILTIN_DEFAULT_THREAD_MODE: ThreadMode = ThreadMode::SafePoint;

/// Environment variable overriding the process-wide default thread mode.
pub const THREAD_MODE_ENV: &str = "RUNIDBG_THREADS";
/// Environment variable: when set to a file path, every thread run appends one
/// diagnostic line (tid, start routine, outcome) to it.
pub const THREAD_TRACE_ENV: &str = "RUNIDBG_THREAD_TRACE";

// 0 = unset, 1 = JoinOnly, 2 = SafePoint, 3 = Cooperative
static DEFAULT_THREAD_MODE: AtomicU8 = AtomicU8::new(0);

/// Sets the process-wide default thread mode used by new emulators (CLI `--threads`).
pub fn set_default_thread_mode(mode: ThreadMode) {
    let v = match mode {
        ThreadMode::JoinOnly => 1,
        ThreadMode::SafePoint => 2,
        ThreadMode::Cooperative => 3,
    };
    DEFAULT_THREAD_MODE.store(v, Ordering::Relaxed);
}

/// Explicitly configured process-wide thread mode: CLI `--threads`, then `RUNIDBG_THREADS`.
pub fn configured_thread_mode() -> Option<ThreadMode> {
    match DEFAULT_THREAD_MODE.load(Ordering::Relaxed) {
        1 => return Some(ThreadMode::JoinOnly),
        2 => return Some(ThreadMode::SafePoint),
        3 => return Some(ThreadMode::Cooperative),
        _ => {}
    }
    if let Ok(v) = std::env::var(THREAD_MODE_ENV) {
        match v.parse::<ThreadMode>() {
            Ok(m) => return Some(m),
            Err(e) => tracing::warn!(target: "runidbg::thread", "{THREAD_MODE_ENV}: {e}"),
        }
    }
    None
}

/// Default thread mode for a backend when nothing is configured explicitly.
///
/// KVM / Hypervisor ignore instruction budgets, so a safe-point thread run there is only
/// bounded by wall time (non-deterministic, and every daemon thread costs the full
/// `timeout_us`); they default to [`ThreadMode::JoinOnly`] unless explicitly opted in.
pub fn default_thread_mode_for(backend: crate::backend::BackendKind) -> ThreadMode {
    if let Some(m) = configured_thread_mode() {
        return m;
    }
    match backend {
        crate::backend::BackendKind::Kvm | crate::backend::BackendKind::Hypervisor => {
            ThreadMode::JoinOnly
        }
        _ => BUILTIN_DEFAULT_THREAD_MODE,
    }
}

/// Process-wide default thread mode for the Unicorn backend.
pub fn default_thread_mode() -> ThreadMode {
    default_thread_mode_for(crate::backend::BackendKind::Unicorn)
}

/// Budget limiting each safe-point thread run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThreadBudget {
    /// Instruction budget per thread run segment (deterministic; honoured by Unicorn and
    /// Dynarmic, ignored by KVM/Hypervisor which only honour `timeout_us`).
    pub max_instructions: usize,
    /// Wall-clock safety net per thread run (microseconds, 0 = none).
    pub timeout_us: u64,
    /// Maximum number of resumptions (deferred JNI / `dlopen` round trips) per thread run.
    pub max_segments: usize,
    /// Maximum threads run at a single safe point (threads created by threads included);
    /// the rest stay pending for the next safe point.
    pub max_threads_per_safe_point: usize,
    /// Maximum safe-point thread runs over the emulator's lifetime (guards against
    /// self-respawning daemon threads); afterwards threads only run on `pthread_join`.
    pub max_total_runs: usize,
    /// Instruction quantum per context-switch slice in [`ThreadMode::Cooperative`].
    pub quantum_instructions: usize,
    /// Instructions a forked child may run (0 = no limit). One that has not ended by then works
    /// beside its parent, which goes on as if the child had ended well.
    pub child_instructions: usize,
}

impl Default for ThreadBudget {
    fn default() -> Self {
        Self {
            max_instructions: 2_000_000,
            timeout_us: 2_000_000,
            max_segments: 1024,
            max_threads_per_safe_point: 16,
            max_total_runs: 256,
            quantum_instructions: crate::os::coop::DEFAULT_QUANTUM_INSNS,
            child_instructions: 20_000_000,
        }
    }
}

/// How a safe-point thread run ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ThreadOutcome {
    /// `start_routine` returned `retval`.
    Returned { retval: u64 },
    /// The thread called `pthread_exit(retval)`.
    Exited { retval: u64 },
    /// Budget exhausted (instruction count, wall time or segment count); thread abandoned.
    BudgetExhausted { pc: u64, detail: String },
    /// The thread stopped the emulator (`exit()` / `abort()` / `emu.stop()`); thread abandoned.
    Stopped { pc: u64, detail: String },
    /// Guest fault inside the thread; thread abandoned.
    Crashed { pc: u64, detail: String },
}

impl ThreadOutcome {
    pub fn kind(&self) -> &'static str {
        match self {
            ThreadOutcome::Returned { .. } => "returned",
            ThreadOutcome::Exited { .. } => "exited",
            ThreadOutcome::BudgetExhausted { .. } => "budget_exhausted",
            ThreadOutcome::Stopped { .. } => "stopped",
            ThreadOutcome::Crashed { .. } => "crashed",
        }
    }

    pub fn retval(&self) -> Option<u64> {
        match self {
            ThreadOutcome::Returned { retval } | ThreadOutcome::Exited { retval } => Some(*retval),
            _ => None,
        }
    }

    pub fn is_finished(&self) -> bool {
        self.retval().is_some()
    }
}

/// Diagnostic record of one safe-point thread run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThreadReport {
    /// `gettid()` of the thread.
    pub tid: u64,
    pub start_routine: u64,
    pub arg: u64,
    pub detached: bool,
    /// Sequence number of the safe point (host call) the thread ran at.
    pub safe_point: u64,
    pub outcome: ThreadOutcome,
    pub wall_us: u64,
}

impl std::fmt::Display for ThreadReport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "tid=0x{:x} start=0x{:x} arg=0x{:x} detached={} safe_point={} outcome={}",
            self.tid,
            self.start_routine,
            self.arg,
            self.detached,
            self.safe_point,
            self.outcome.kind()
        )?;
        match &self.outcome {
            ThreadOutcome::Returned { retval } | ThreadOutcome::Exited { retval } => {
                write!(f, " retval=0x{retval:x}")?
            }
            ThreadOutcome::BudgetExhausted { pc, detail }
            | ThreadOutcome::Stopped { pc, detail }
            | ThreadOutcome::Crashed { pc, detail } => write!(f, " pc=0x{pc:x} detail={detail}")?,
        }
        write!(f, " wall_us={}", self.wall_us)
    }
}
