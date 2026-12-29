//! State of the emulated process that the kernel keeps: ids, thread names, limits, affinity and
//! signal dispositions. System calls, the libc functions over them and `/proc` read it from here.

use std::collections::BTreeMap;

use super::vfs::VirtualFs;
use super::CpuSpec;

pub const RLIM_INFINITY: u64 = u64::MAX;
pub const RLIMIT_STACK: usize = 3;
pub const RLIMIT_NPROC: usize = 6;
pub const RLIMIT_NOFILE: usize = 7;
const RLIMIT_SIGPENDING: usize = 11;

/// A signal on its way to the process.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingSignal {
    pub signo: i32,
    /// `si_code`.
    pub code: i32,
    pub cause: SignalCause,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SignalCause {
    /// `kill` and its relatives.
    Sent { pid: u32, uid: u32 },
    /// A seccomp filter refused system call `nr` with these arguments, made at `ip`. `data` is what
    /// the filter gave with `SECCOMP_RET_TRAP`, the `si_errno` of the signal.
    Seccomp { nr: u64, ip: u64, args: [u64; 6], data: u16 },
}

/// `struct sigaction` as the kernel has it on arm64.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SigAction {
    pub handler: u64,
    pub flags: u64,
    pub restorer: u64,
    pub mask: u64,
}

impl SigAction {
    pub fn from_bytes(b: &[u8; 32]) -> Self {
        let word = |i: usize| u64::from_le_bytes(b[i * 8..i * 8 + 8].try_into().unwrap());
        Self { handler: word(0), flags: word(1), restorer: word(2), mask: word(3) }
    }

    pub fn to_bytes(self) -> [u8; 32] {
        let mut b = [0u8; 32];
        for (i, v) in [self.handler, self.flags, self.restorer, self.mask].iter().enumerate() {
            b[i * 8..i * 8 + 8].copy_from_slice(&v.to_le_bytes());
        }
        b
    }
}

/// A thread `pthread_join` runs, and where its caller goes on.
#[derive(Debug, Clone, Copy)]
pub(crate) struct JoinedThread {
    /// `SP` of the frame of its start stub.
    pub frame: u64,
    pub handle: u64,
    pub tid: u32,
    pub caller_tid: u32,
    pub caller_sp: u64,
    pub caller_tls: u64,
}

/// A process `fork` made, until it is waited for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Child {
    pub pid: u32,
    /// The statuses `wait4` gives, in order; the last one is of its end.
    pub statuses: Vec<i32>,
    /// It waits for its parent and will not end by itself. `statuses` is for a parent that insists.
    pub waits: bool,
    /// Its parent traces it, and so sees every stop.
    pub traced: bool,
}

/// `fork` asks the emulator to run the child before the parent goes on.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ForkRequest {
    pub pid: u32,
    /// The child's `SP`, or 0 for the one of the parent.
    pub stack: u64,
    /// The call came from a libc function and goes on at `LR`.
    pub at_lr: bool,
}

/// What the kernel knows of the child while it runs.
#[derive(Debug, Clone, Default)]
pub(crate) struct ChildRun {
    /// Its statuses, once it has ended or stopped for its tracer.
    pub ended: Option<Vec<i32>>,
    /// It polls a pipe that only its parent could write to.
    pub waits: bool,
}

const SIGTRAP: i32 = 5;

/// Signals that by default stop a process, and those that by default do nothing.
const STOPS: [i32; 4] = [19, 20, 21, 22];
const IGNORED: [i32; 4] = [17, 18, 23, 28];

const fn stopped_by(signo: i32) -> i32 {
    signo << 8 | 0x7f
}

#[derive(Debug, Clone)]
pub struct ProcessState {
    /// Names given with `prctl(PR_SET_NAME)` or `pthread_setname_np`, by thread id.
    names: BTreeMap<u32, String>,
    affinity: BTreeMap<u32, u64>,
    nice: BTreeMap<u32, i32>,
    /// Limits the process changed, by `RLIMIT_*`.
    rlimits: BTreeMap<usize, (u64, u64)>,
    pub personality: u64,
    pub umask: u32,
    pub timer_slack_ns: u64,
    pub no_new_privs: bool,
    /// The seccomp filters the app installed.
    pub seccomp: super::seccomp::Filters,
    /// Process group and session, when the process changed them.
    pub pgid: Option<u32>,
    pub sid: Option<u32>,
    /// Signal dispositions, by signal number.
    pub sigactions: BTreeMap<i32, SigAction>,
    /// Blocked signals, bit `n - 1` for signal `n`.
    pub sigmask: u64,
    /// `(ss_sp, ss_flags, ss_size)` of `sigaltstack`.
    pub altstack: (u64, u32, u64),
    pub pending_signals: Vec<PendingSignal>,
    /// Files mapped with `MAP_SHARED`, by address.
    pub(crate) mmap_backings: BTreeMap<u64, super::syscall::MmapFileBacking>,
    /// Threads that run inside a `pthread_join`, innermost last.
    pub(crate) joined_threads: Vec<JoinedThread>,
    /// Why the kernel killed the process. The emulator reports it as a crash.
    pub fatal: Option<String>,
    pub children: Vec<Child>,
    pub(crate) fork_request: Option<ForkRequest>,
    /// Set while the guest code that runs is a forked child.
    pub(crate) child: Option<ChildRun>,
    /// It called `ptrace(PTRACE_TRACEME)`.
    pub(crate) traceme: bool,
}

impl Default for ProcessState {
    fn default() -> Self {
        Self {
            names: BTreeMap::new(),
            affinity: BTreeMap::new(),
            nice: BTreeMap::new(),
            rlimits: BTreeMap::new(),
            personality: 0,
            umask: 0o077,
            timer_slack_ns: 50_000,
            no_new_privs: false,
            seccomp: Default::default(),
            pgid: None,
            sid: None,
            sigactions: BTreeMap::new(),
            sigmask: 0,
            altstack: (0, 2, 0), // SS_DISABLE
            pending_signals: Vec::new(),
            mmap_backings: BTreeMap::new(),
            joined_threads: Vec::new(),
            fatal: None,
            children: Vec::new(),
            fork_request: None,
            child: None,
            traceme: false,
        }
    }
}

impl ProcessState {
    fn end_child(&mut self, statuses: Vec<i32>) -> bool {
        let Some(child) = &mut self.child else {
            return false;
        };
        child.ended.get_or_insert(statuses);
        true
    }

    /// The process that runs would sleep until its parent writes to a pipe. Whether it is a forked
    /// child, which then is left as it is: its parent goes on, and it stays alive.
    pub(crate) fn child_waits(&mut self) -> bool {
        let Some(child) = &mut self.child else {
            return false;
        };
        child.waits = true;
        true
    }

    /// The process that runs calls `_exit`. Whether it is a forked child, which then has ended.
    pub(crate) fn child_exits(&mut self, code: i32) -> bool {
        self.end_child(vec![(code & 0xff) << 8])
    }

    /// The process that runs becomes another program. A traced one stops for its tracer first.
    pub(crate) fn child_execs(&mut self) -> bool {
        let traced = self.traceme;
        self.end_child(if traced { vec![stopped_by(SIGTRAP), 0] } else { vec![0] })
    }

    /// A signal without a handler reaches the process that runs. Whether that ends a forked child.
    /// What a stopped one would do once it is continued is not run.
    pub(crate) fn child_gets_signal(&mut self, signo: i32) -> bool {
        if IGNORED.contains(&signo) {
            return false;
        }
        let traced = self.traceme;
        self.end_child(if (traced && signo != 9) || STOPS.contains(&signo) {
            vec![stopped_by(signo), 0]
        } else {
            vec![signo]
        })
    }

    /// The kernel kills the process that runs, which its tracer cannot stop. Whether it is a forked
    /// child.
    pub(crate) fn child_is_killed(&mut self, signo: i32) -> bool {
        self.end_child(vec![signo])
    }

    /// `kill` of a child from its parent. `None`: there is no such child.
    pub(crate) fn signal_child(&mut self, pid: i64, signo: i32) -> Option<()> {
        let child = self.children.iter_mut().find(|c| i64::from(c.pid) == pid)?;
        if signo != 0 && !IGNORED.contains(&signo) && !STOPS.contains(&signo) {
            child.statuses = vec![signo];
            child.waits = false;
        }
        Some(())
    }

    /// The next status of child `pid`, or of any if that is not positive. Stops of a child that is
    /// not traced count only with `WUNTRACED`. `None`: no such child is left.
    /// Pid 0: there is one, but it runs, and `nohang` is set.
    pub(crate) fn wait_child(&mut self, pid: i32, untraced: bool, nohang: bool) -> Option<(u32, i32)> {
        let of = |c: &Child| pid <= 0 || c.pid == pid as u32;
        let ended = self.children.iter().position(|c| of(c) && !c.waits);
        let at = match ended {
            Some(at) => at,
            None if nohang => return self.children.iter().any(of).then_some((0, 0)),
            None => self.children.iter().position(of)?,
        };
        let child = &mut self.children[at];
        if !untraced && !child.traced && child.statuses.len() > 1 {
            child.statuses.remove(0);
        }
        let status = child.statuses.remove(0);
        let pid = child.pid;
        if child.statuses.is_empty() {
            self.children.remove(at);
        }
        Some((pid, status))
    }

    /// The state a tape keeps; the rest starts anew.
    pub(crate) fn from_tape(
        sigactions: &[(i32, [u8; 32])],
        sigmask: u64,
        mmap_backings: Vec<(u64, super::syscall::MmapFileBacking)>,
    ) -> Self {
        Self {
            sigactions: sigactions.iter().map(|(n, a)| (*n, SigAction::from_bytes(a))).collect(),
            sigmask,
            mmap_backings: mmap_backings.into_iter().collect(),
            ..Self::default()
        }
    }

    /// `(blocked, ignored, caught)`, as in `/proc/<pid>/status`.
    pub fn signal_masks(&self) -> (u64, u64, u64) {
        let (mut ignored, mut caught) = (0, 0);
        for (&sig, act) in &self.sigactions {
            match act.handler {
                0 => {}
                1 => ignored |= 1u64 << (sig - 1),
                _ => caught |= 1u64 << (sig - 1),
            }
        }
        (self.sigmask, ignored, caught)
    }

    /// Whether a handler runs for a signal the kernel forces on the process.
    pub(crate) fn has_handler(&self, signo: i32) -> bool {
        self.sigmask >> (signo - 1) & 1 == 0
            && self.sigactions.get(&signo).is_some_and(|a| a.handler > 1)
    }

    pub fn send(&mut self, signo: i32, code: i32, cause: SignalCause) {
        self.pending_signals.push(PendingSignal { signo, code, cause });
    }
}

impl VirtualFs {
    /// The CPU of the device with the features the emulator runs.
    pub fn cpu_spec(&self) -> CpuSpec {
        self.device_profile().cpu_spec()
    }

    /// `comm` of thread `tid`: its own name, else the one of the process (Zygote keeps the last
    /// 15 characters of the package name).
    pub fn thread_comm(&self, tid: u32) -> &str {
        match self.process.names.get(&tid) {
            Some(name) => name,
            None => self.task_comm(),
        }
    }

    /// Names a thread. The kernel cuts names to 15 bytes.
    pub fn set_thread_comm(&mut self, tid: u32, name: &[u8]) {
        let name = String::from_utf8_lossy(&name[..name.len().min(15)]).into_owned();
        self.process.names.insert(tid, name);
    }

    /// A new thread takes over name, affinity and priority from the one that creates it.
    pub fn inherit_thread_state(&mut self, parent: u32, child: u32) {
        let name = self.thread_comm(parent).to_string();
        let p = &mut self.process;
        p.names.insert(child, name);
        if let Some(&mask) = p.affinity.get(&parent) {
            p.affinity.insert(child, mask);
        }
        if let Some(&nice) = p.nice.get(&parent) {
            p.nice.insert(child, nice);
        }
    }

    /// Forgets a thread that has ended.
    pub fn end_thread_state(&mut self, tid: u32) {
        self.process.names.remove(&tid);
        self.process.affinity.remove(&tid);
        self.process.nice.remove(&tid);
    }

    /// Ids of the live threads, the main one first.
    pub fn thread_ids(&self) -> Vec<u32> {
        let mut ids = vec![self.pid];
        ids.extend(self.process.names.keys().copied().filter(|&t| t != self.pid));
        if !ids.contains(&self.tid) {
            ids.push(self.tid);
        }
        ids
    }

    /// Whether `tid` is a thread of this process (0 is the calling one).
    pub fn is_own_thread(&self, tid: u32) -> bool {
        tid == 0 || tid == self.pid || tid == self.tid || self.process.names.contains_key(&tid)
    }

    /// Bit mask of the cores thread `tid` (0: the calling one) may run on.
    pub fn affinity(&self, tid: u32) -> u64 {
        let all = self.all_cpus();
        let tid = if tid == 0 { self.tid } else { tid };
        self.process.affinity.get(&tid).map_or(all, |m| m & all)
    }

    fn all_cpus(&self) -> u64 {
        u64::MAX >> (64 - self.device_profile().cpu_cores.clamp(1, 64))
    }

    /// `false` when `mask` holds no core of this device.
    pub fn set_affinity(&mut self, tid: u32, mask: u64) -> bool {
        let mask = mask & self.all_cpus();
        let tid = if tid == 0 { self.tid } else { tid };
        if mask != 0 {
            self.process.affinity.insert(tid, mask);
        }
        mask != 0
    }

    /// The core the calling thread runs on: the first one it may use.
    pub fn current_cpu(&self) -> u32 {
        self.affinity(0).trailing_zeros()
    }

    /// Nice value of thread `tid`. The main thread of an app in front has -10.
    pub fn nice(&self, tid: u32) -> i32 {
        let tid = if tid == 0 { self.tid } else { tid };
        self.process.nice.get(&tid).copied().unwrap_or(-10)
    }

    pub fn set_nice(&mut self, tid: u32, nice: i32) {
        let tid = if tid == 0 { self.tid } else { tid };
        self.process.nice.insert(tid, nice.clamp(-20, 19));
    }

    /// `(soft, hard)` limit of an app process: kernel defaults and those of Android's `init.rc`.
    pub fn rlimit(&self, resource: usize) -> Option<(u64, u64)> {
        if let Some(&set) = self.process.rlimits.get(&resource) {
            return Some(set);
        }
        // `max_threads / 2` in kernel/fork.c, with 16 KiB kernel stacks.
        let threads = self.device_profile().ram_total_kb / 256;
        Some(match resource {
            RLIMIT_STACK => (8 << 20, RLIM_INFINITY),
            4 => (0, RLIM_INFINITY), // CORE
            RLIMIT_NPROC | RLIMIT_SIGPENDING => (threads, threads),
            RLIMIT_NOFILE => (32768, 32768),
            8 => (65536, 65536),   // MEMLOCK
            12 => (819_200, 819_200), // MSGQUEUE
            13 => (40, 40),        // NICE
            14 => (0, 0),          // RTPRIO
            0..=15 => (RLIM_INFINITY, RLIM_INFINITY),
            _ => return None,
        })
    }

    /// `setrlimit`: 0 or a negative errno.
    pub fn set_rlimit(&mut self, resource: usize, new: (u64, u64)) -> i64 {
        let Some((_, hard)) = self.rlimit(resource) else {
            return super::vfs::EINVAL;
        };
        if new.0 > new.1 {
            return super::vfs::EINVAL;
        }
        if new.1 > hard {
            return super::syscall::EPERM;
        }
        self.process.rlimits.insert(resource, new);
        0
    }

    /// Supplementary groups: internet access, everybody, and the cache and shared group of the app.
    pub fn groups(&self) -> Vec<u32> {
        match self.uid % 100_000 {
            app @ 10_000..=19_999 => vec![3003, 9997, app + 10_000, app + 40_000],
            _ => Vec::new(),
        }
    }

    /// Process group: the one of Zygote, which forked the process.
    pub fn pgid(&self) -> u32 {
        self.process.pgid.unwrap_or(self.ppid)
    }

    /// Session. Zygote's leader has none visible here, which the kernel shows as 0.
    pub fn sid(&self) -> u32 {
        self.process.sid.unwrap_or(0)
    }

    /// CPU time of the process in user and kernel mode, in ns.
    pub fn cpu_times_ns(&self) -> (u64, u64) {
        let total = self.process_cpu_nanos();
        (total - total / 4, total / 4)
    }
}
