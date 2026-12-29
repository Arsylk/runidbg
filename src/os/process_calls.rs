//! System calls about the process itself: ids, limits, scheduling, signals, `prctl`, CPU time, and
//! those that tell whether memory is mapped. The libc functions of these names call them too.

use unicorn_engine::unicorn_const::Prot;

use super::process::{Child, ForkRequest, SigAction, SignalCause, RLIM_INFINITY};
use super::syscall::*;
use super::usermem::{accessible, read_prefix, read_user, read_user_str, write_user};
use super::vfs::{VirtualFs, EBADF, EINVAL, ENOENT, ENOMEM, ENOSYS};
use crate::backend::BackendWithData;
use crate::memory::{align_up_checked, MemoryManager, PAGE_SIZE};

const PR_SET_VMA: u64 = 0x5356_4d41;
const NSIG: i32 = 64;
const ECHILD: i64 = -10;

/// Changes the disposition of `signum` and returns the old one.
pub fn set_sigaction(
    vfs: &mut VirtualFs,
    signum: i32,
    new: Option<SigAction>,
) -> Result<SigAction, i64> {
    use super::signal::{SIGKILL, SIGSTOP};
    if !(1..=NSIG).contains(&signum) || (new.is_some() && matches!(signum, SIGKILL | SIGSTOP)) {
        return Err(EINVAL);
    }
    let actions = &mut vfs.process.sigactions;
    let old = actions.get(&signum).copied().unwrap_or_default();
    if let Some(new) = new {
        actions.insert(signum, new);
    }
    Ok(old)
}

/// Whether a process this one can know of has the id `pid`: init, kthreadd, its parent.
fn foreign_process(vfs: &VirtualFs, pid: i64) -> bool {
    pid == 1 || pid == 2 || pid == i64::from(vfs.ppid)
}

/// `kill`, `tkill` and `tgkill`.
fn send_signal(vfs: &mut VirtualFs, target: i64, own: bool, signum: i32, code: i32) -> i64 {
    if !(0..=NSIG).contains(&signum) {
        return EINVAL;
    }
    if !own {
        if vfs.process.signal_child(target, signum).is_some() {
            return 0;
        }
        return if foreign_process(vfs, target) || target == -1 { EPERM } else { ESRCH };
    }
    // Without a handler the signal is dropped, also where it would end the process: what a
    // library does after it found something is what one wants to see.
    if signum != 0 {
        let cause = SignalCause::Sent { pid: vfs.pid, uid: vfs.uid };
        vfs.process.send(signum, code, cause);
    }
    0
}

/// `SECCOMP_SET_MODE_FILTER` with the `struct sock_fprog` at `prog`. The order of the checks is the
/// kernel's: apps pass bad pointers to learn which flags it knows.
fn add_seccomp_filter<B, D, F>(uc: &mut B, get_state: &mut F, flags: u64, prog: u64) -> Result<i64, i64>
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (&mut MemoryManager, &mut VirtualFs),
{
    const TSYNC: u64 = 1;
    const NEW_LISTENER: u64 = 8;
    const TSYNC_ESRCH: u64 = 16;
    // The others are LOG and SPEC_ALLOW.
    let both = flags & TSYNC != 0 && flags & NEW_LISTENER != 0;
    if flags & !0x1f != 0 || (both && flags & TSYNC_ESRCH == 0) {
        return Err(EINVAL);
    }
    let head = read_user(uc, |d| get_state(d).0, prog, 16)?;
    let len = usize::from(u16::from_le_bytes([head[0], head[1]]));
    let at = u64::from_le_bytes(head[8..16].try_into().unwrap_or_default());
    if len == 0 || len > 4096 {
        return Err(EINVAL);
    }
    if !get_state(uc.get_data_mut()).1.process.no_new_privs {
        return Err(EACCES);
    }
    let code = read_user(uc, |d| get_state(d).0, at, len * 8)?;
    let filter = super::seccomp::Filter::new(&code)?;
    let vfs = get_state(uc.get_data_mut()).1;
    if flags & NEW_LISTENER != 0 {
        vfs.breadcrumbs().push("[seccomp] a notification listener is not modelled");
        return Err(ENOSYS);
    }
    vfs.process.seccomp.add(filter)?;
    vfs.breadcrumbs().push(format!("[seccomp] the app adds a filter of {len} instructions"));
    Ok(0)
}

/// Registers a new child. Until it has run it counts as one that ended well.
pub(crate) fn add_child(vfs: &mut VirtualFs) -> u32 {
    let pid = vfs.coop.alloc_tid(vfs.pid);
    vfs.process.children.push(Child { pid, statuses: vec![0], waits: false, traced: false });
    pid
}

/// `exec` in a forked child: `path` is a string, or a descriptor for `fexecve`. The program itself
/// does not run. False if there is none.
pub(crate) fn exec_child<B, D, F>(uc: &mut B, path: u64, get_state: &mut F) -> bool
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (&mut MemoryManager, &mut VirtualFs),
{
    let name = read_user_str(uc, |d| get_state(d).0, path, 4096, EINVAL).ok();
    let name = name.map(|n| String::from_utf8_lossy(&n).into_owned());
    let vfs = get_state(uc.get_data_mut()).1;
    let found = match name {
        Some(name) if name.contains('/') => vfs.stat(&name, true).is_ok(),
        Some(name) => vfs.stat(&format!("/system/bin/{name}"), true).is_ok(),
        None => vfs.fd_path(path as i32).is_some(),
    };
    if found && vfs.process.child_execs() {
        let _ = uc.stop();
        return true;
    }
    false
}

/// `struct timeval` of `ns`.
fn timeval(ns: u64) -> [u64; 2] {
    [ns / 1_000_000_000, ns % 1_000_000_000 / 1000]
}

/// Answers `nr` if it is one of the calls here.
pub(super) fn process_syscall<B, D, F>(
    uc: &mut B,
    nr: u64,
    args: [u64; 6],
    get_state: &mut F,
) -> Option<i64>
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (&mut MemoryManager, &mut VirtualFs),
{
    Some(run(uc, nr, args, get_state).unwrap_or_else(|e| e)).filter(|&r| r != NOT_HERE)
}

/// Marks a call this module does not have.
const NOT_HERE: i64 = i64::MIN;

fn run<B, D, F>(uc: &mut B, nr: u64, args: [u64; 6], get_state: &mut F) -> Result<i64, i64>
where
    B: BackendWithData<D> + ?Sized,
    F: FnMut(&mut D) -> (&mut MemoryManager, &mut VirtualFs),
{
    macro_rules! vfs {
        () => {
            get_state(uc.get_data_mut()).1
        };
    }
    macro_rules! mem {
        () => {
            |d| get_state(d).0
        };
    }
    macro_rules! put {
        ($addr:expr, $data:expr) => {
            write_user(uc, mem!(), $addr, $data)
        };
    }
    macro_rules! take {
        ($addr:expr, $len:expr) => {
            read_user(uc, mem!(), $addr, $len)
        };
    }
    fn words(values: &[u64]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }
    fn ints(values: &[u32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }
    fn word(b: &[u8], i: usize) -> u64 {
        u64::from_le_bytes(b[i * 8..i * 8 + 8].try_into().unwrap())
    }

    let ret = match nr {
        // ---- ids ----
        SYS_GETPID => vfs!().pid.into(),
        SYS_GETPPID => vfs!().ppid.into(),
        SYS_GETUID | SYS_GETEUID | SYS_GETGID | SYS_GETEGID => vfs!().uid.into(),
        SYS_GETTID => vfs!().tid.into(),
        SYS_SET_TID_ADDRESS => {
            let vfs = vfs!();
            let tid = vfs.tid;
            if vfs.coop.enabled {
                if let Some(t) = vfs.coop.threads.get_mut(&tid) {
                    t.clear_child_tid = args[0];
                }
            }
            tid.into()
        }
        SYS_GETRESUID | SYS_GETRESGID => {
            let id = vfs!().uid;
            for ptr in &args[..3] {
                put!(*ptr, &id.to_le_bytes())?;
            }
            0
        }
        SYS_SETRESUID => {
            let id = vfs!().uid;
            let same = args[..3].iter().all(|&v| v as u32 == u32::MAX || v as u32 == id);
            if same { 0 } else { EPERM }
        }
        SYS_GETGROUPS => {
            let groups = vfs!().groups();
            let (size, ptr) = (args[0] as i32, args[1]);
            if size < 0 || (size != 0 && (size as usize) < groups.len()) {
                return Err(EINVAL);
            }
            if size != 0 {
                put!(ptr, &ints(&groups))?;
            }
            groups.len() as i64
        }
        SYS_GETPGID | SYS_GETSID => {
            let vfs = vfs!();
            match args[0] as i32 {
                pid if pid == 0 || pid as u32 == vfs.pid => {
                    i64::from(if nr == SYS_GETPGID { vfs.pgid() } else { vfs.sid() })
                }
                _ => ESRCH,
            }
        }
        SYS_SETPGID => {
            let vfs = vfs!();
            let (pid, group) = (args[0] as u32, args[1] as u32);
            if group as i32 >= 0 && (pid == 0 || pid == vfs.pid) {
                if group != 0 && group != vfs.pid && group != vfs.pgid() {
                    return Err(EPERM);
                }
                vfs.process.pgid = Some(if group == 0 { vfs.pid } else { group });
                0
            } else if group as i32 >= 0 {
                ESRCH
            } else {
                EINVAL
            }
        }
        SYS_SETSID => {
            let vfs = vfs!();
            if vfs.pgid() == vfs.pid {
                return Err(EPERM);
            }
            vfs.process.pgid = Some(vfs.pid);
            vfs.process.sid = Some(vfs.pid);
            vfs.pid.into()
        }
        SYS_UMASK => {
            let old = &mut vfs!().process.umask;
            std::mem::replace(old, args[0] as u32 & 0o777).into()
        }
        SYS_PERSONALITY => {
            let old = &mut vfs!().process.personality;
            let was = *old as i64;
            if args[0] as u32 != u32::MAX {
                *old = args[0] & 0xffff_ffff;
            }
            was
        }
        SYS_CAPGET => {
            let head = take!(args[0], 8)?;
            if u32::from_le_bytes(head[..4].try_into().unwrap()) != 0x2008_0522 {
                put!(args[0], &0x2008_0522u32.to_le_bytes())?;
                return if args[1] == 0 { Ok(0) } else { Err(EINVAL) };
            }
            if args[1] != 0 {
                put!(args[1], &[0u8; 24])?; // Zygote drops every capability.
            }
            0
        }

        // ---- limits and scheduling ----
        SYS_GETRLIMIT | SYS_SETRLIMIT | SYS_PRLIMIT64 => {
            let (pid, resource, new, old) = match nr {
                SYS_GETRLIMIT => (0, args[0], 0, args[1]),
                SYS_SETRLIMIT => (0, args[0], args[1], 0),
                _ => (args[0] as i32, args[1], args[2], args[3]),
            };
            if nr == SYS_GETRLIMIT && old == 0 {
                return Err(EFAULT);
            }
            let resource = resource as u32 as usize;
            let wanted = match new {
                0 => None,
                ptr => Some(take!(ptr, 16)?),
            };
            let vfs = vfs!();
            if pid != 0 && !vfs.is_own_thread(pid as u32) {
                return Err(if foreign_process(vfs, pid.into()) { EPERM } else { ESRCH });
            }
            let (soft, hard) = vfs.rlimit(resource).ok_or(EINVAL)?;
            if let Some(b) = wanted {
                match vfs.set_rlimit(resource, (word(&b, 0), word(&b, 1))) {
                    0 => {}
                    e => return Err(e),
                }
            }
            if old != 0 {
                put!(old, &words(&[soft, hard]))?;
            }
            0
        }
        SYS_GETPRIORITY => {
            let vfs = vfs!();
            let who = args[1] as u32;
            match args[0] as i32 {
                0 if vfs.is_own_thread(who) => i64::from(20 - vfs.nice(who)),
                0 if foreign_process(vfs, who.into()) => 20,
                0 => ESRCH,
                1 if who == 0 || who == vfs.pgid() => i64::from(20 - vfs.nice(0)),
                2 if who == 0 || who == vfs.uid => i64::from(20 - vfs.nice(0)),
                1 | 2 => ESRCH,
                _ => EINVAL,
            }
        }
        SYS_SETPRIORITY => {
            let vfs = vfs!();
            let who = args[1] as u32;
            match args[0] as i32 {
                0 if vfs.is_own_thread(who) => {
                    vfs.set_nice(who, args[2] as i32);
                    0
                }
                0 if foreign_process(vfs, who.into()) => EPERM,
                0 => ESRCH,
                1 | 2 => 0,
                _ => EINVAL,
            }
        }
        SYS_SCHED_GETAFFINITY | SYS_SCHED_SETAFFINITY => {
            let (tid, len, ptr) = (args[0] as u32, args[1] as usize, args[2]);
            let vfs = vfs!();
            if !vfs.is_own_thread(tid) {
                // Readable for any process, writable only for its own.
                if !foreign_process(vfs, tid.into()) {
                    return Err(ESRCH);
                } else if nr == SYS_SCHED_SETAFFINITY {
                    return Err(EPERM);
                }
            }
            if nr == SYS_SCHED_GETAFFINITY {
                let mask = vfs.affinity(tid);
                let cores = vfs.device_profile().cpu_cores as usize;
                if len * 8 < cores || !len.is_multiple_of(8) {
                    return Err(EINVAL);
                }
                put!(ptr, &mask.to_le_bytes())?;
                8 // The size of the kernel's own mask.
            } else {
                let mut raw = take!(ptr, len.min(8))?;
                raw.resize(8, 0);
                if vfs!().set_affinity(tid, word(&raw, 0)) { 0 } else { EINVAL }
            }
        }
        SYS_GETCPU => {
            let cpu = vfs!().current_cpu();
            for (ptr, value) in [(args[0], cpu), (args[1], 0)] {
                if ptr != 0 {
                    put!(ptr, &value.to_le_bytes())?;
                }
            }
            0
        }
        SYS_SCHED_YIELD => {
            let do_yield = {
                let vfs = vfs!();
                if vfs.coop.enabled && vfs.coop.has_other_runnable() {
                    vfs.coop.request_yield(crate::os::coop::CoopYieldKind::Yield, false);
                    true
                } else {
                    false
                }
            };
            if do_yield {
                let _ = uc.stop();
            }
            0
        }
        // Every thread of an app starts with SCHED_NORMAL.
        SYS_SCHED_GETSCHEDULER | SYS_SCHED_GETPARAM | SYS_SCHED_SETSCHEDULER
        | SYS_SCHED_SETPARAM => {
            let vfs = vfs!();
            let tid = args[0] as u32;
            if !vfs.is_own_thread(tid) && !foreign_process(vfs, tid.into()) {
                return Err(ESRCH);
            }
            match nr {
                SYS_SCHED_GETSCHEDULER => 0,
                SYS_SCHED_GETPARAM => {
                    put!(args[1], &[0u8; 4])?;
                    0
                }
                // SCHED_NORMAL, SCHED_BATCH, SCHED_IDLE; the real-time ones need RLIMIT_RTPRIO.
                SYS_SCHED_SETSCHEDULER => match args[1] as u32 & 0x3fff_ffff {
                    0 | 3 | 5 => 0,
                    1 | 2 => EPERM,
                    _ => EINVAL,
                },
                _ => {
                    let prio = take!(args[1], 4)?;
                    if prio == [0; 4] { 0 } else { EINVAL }
                }
            }
        }
        SYS_SCHED_GET_PRIORITY_MAX | SYS_SCHED_GET_PRIORITY_MIN => match args[0] as i32 {
            1 | 2 if nr == SYS_SCHED_GET_PRIORITY_MAX => 99,
            1 | 2 => 1,
            0 | 3 | 5 | 6 => 0,
            _ => EINVAL,
        },

        // ---- time and use of resources ----
        SYS_TIMES => {
            let vfs = vfs!();
            let (user, system) = vfs.cpu_times_ns();
            let ticks = (vfs.uptime_nanos() / 10_000_000) as i64;
            if args[0] != 0 {
                put!(args[0], &words(&[user / 10_000_000, system / 10_000_000, 0, 0]))?;
            }
            ticks
        }
        SYS_GETRUSAGE => {
            let who = args[0] as i32;
            if !matches!(who, -1..=1) {
                return Err(EINVAL);
            }
            let mut out = [0u64; 18];
            if who != -1 {
                let (mem, vfs) = get_state(uc.get_data_mut());
                let (user, system) = vfs.cpu_times_ns();
                out[..2].copy_from_slice(&timeval(user));
                out[2..4].copy_from_slice(&timeval(system));
                let rss: u64 =
                    mem.regions().filter(|r| r.perms.0 != 0).map(|r| r.end - r.start).sum();
                out[4] = rss / 1024;
            }
            put!(args[1], &words(&out))?;
            0
        }

        // ---- signals ----
        SYS_KILL => {
            let vfs = vfs!();
            let pid = i64::from(args[0] as i32);
            let own = pid == 0 || pid == i64::from(vfs.pid) || -pid == i64::from(vfs.pgid());
            send_signal(vfs, pid, own, args[1] as i32, 0)
        }
        SYS_TKILL | SYS_TGKILL => {
            let vfs = vfs!();
            let (group, tid, sig) = match nr {
                SYS_TKILL => (None, args[0] as i32, args[1]),
                _ => (Some(args[0] as i32), args[1] as i32, args[2]),
            };
            if tid <= 0 || group.is_some_and(|g| g <= 0) {
                return Err(EINVAL);
            }
            let own = vfs.is_own_thread(tid as u32) && group.is_none_or(|g| g as u32 == vfs.pid);
            // A thread is looked up in the group given: another group is no such thread.
            let target = if group.is_some_and(|g| g != tid) { 0 } else { tid };
            send_signal(vfs, target.into(), own, sig as i32, -6)
        }
        SYS_RT_SIGACTION => {
            if args[3] != 8 {
                return Err(EINVAL);
            }
            let new = match args[1] {
                0 => None,
                ptr => Some(SigAction::from_bytes(&take!(ptr, 32)?.try_into().unwrap())),
            };
            let old = set_sigaction(vfs!(), args[0] as i32, new)?;
            if args[2] != 0 {
                put!(args[2], &old.to_bytes())?;
            }
            0
        }
        SYS_RT_SIGPROCMASK => {
            if args[3] != 8 {
                return Err(EINVAL);
            }
            let set = match args[1] {
                0 => None,
                ptr => Some(word(&take!(ptr, 8)?, 0)),
            };
            let old = vfs!().process.sigmask;
            if let Some(set) = set {
                let new = match args[0] as i32 {
                    0 => old | set,
                    1 => old & !set,
                    2 => set,
                    _ => return Err(EINVAL),
                };
                vfs!().process.sigmask = new & !(1 << 8 | 1 << 18); // SIGKILL, SIGSTOP
            }
            if args[2] != 0 {
                put!(args[2], &old.to_le_bytes())?;
            }
            0
        }
        SYS_RT_SIGPENDING => {
            let set = vfs!().process.pending_signals.iter().fold(0u64, |m, s| m | 1 << (s.signo - 1));
            put!(args[0], &words(&[set])[..args[1].min(8) as usize])?;
            0
        }
        SYS_SIGALTSTACK => {
            const SS_DISABLE: u32 = 2;
            let new = match args[0] {
                0 => None,
                ptr => Some(take!(ptr, 24)?),
            };
            let (sp, flags, size) = vfs!().process.altstack;
            if let Some(b) = new {
                let flags = word(&b, 1) as u32;
                if flags & !(1 | SS_DISABLE | 1 << 31) != 0 {
                    return Err(EINVAL);
                }
                let disable = flags & SS_DISABLE != 0;
                if !disable && word(&b, 2) < 5120 {
                    return Err(ENOMEM); // MINSIGSTKSZ
                }
                vfs!().process.altstack =
                    if disable { (0, SS_DISABLE, 0) } else { (word(&b, 0), 0, word(&b, 2)) };
            }
            if args[1] != 0 {
                put!(args[1], &words(&[sp, flags.into(), size]))?;
            }
            0
        }
        SYS_RT_SIGRETURN => {
            let mut state = std::mem::replace(&mut vfs!().process, Default::default());
            let done = super::signal::sigreturn(uc, &mut state);
            if done.is_none() {
                state.fatal = Some("SIGSEGV: rt_sigreturn without a signal frame".into());
                let _ = uc.stop();
            }
            vfs!().process = state;
            done.unwrap_or(0) as i64
        }

        // ---- prctl ----
        SYS_PRCTL => match args[0] {
            // PR_SET_NAME, PR_GET_NAME
            15 => {
                let raw = read_prefix(uc, mem!(), args[1], 16)?;
                let end = raw.iter().position(|&b| b == 0);
                if end.is_none() && raw.len() < 15 {
                    return Err(EFAULT);
                }
                let vfs = vfs!();
                vfs.set_thread_comm(vfs.tid, &raw[..end.unwrap_or(raw.len())]);
                0
            }
            16 => {
                let mut name = {
                    let vfs = vfs!();
                    vfs.thread_comm(vfs.tid).as_bytes().to_vec()
                };
                name.resize(16, 0);
                put!(args[1], &name)?;
                0
            }
            // PR_GET_DUMPABLE, PR_SET_DUMPABLE
            3 => vfs!().dumpable.into(),
            4 if args[1] > 1 => EINVAL,
            4 => {
                vfs!().dumpable = args[1] as u32;
                0
            }
            // PR_GET_SECCOMP: Zygote's filter is there. PR_SET_SECCOMP with SECCOMP_MODE_FILTER.
            21 => 2,
            22 if args[1] == 2 => add_seccomp_filter(uc, get_state, 0, args[2])?,
            22 => EINVAL,
            // PR_SET_NO_NEW_PRIVS, PR_GET_NO_NEW_PRIVS
            38 | 39 if args[2..5].iter().any(|&a| a != 0) => EINVAL,
            38 if args[1] != 1 => EINVAL,
            38 => {
                vfs!().process.no_new_privs = true;
                0
            }
            39 => vfs!().process.no_new_privs.into(),
            // PR_SET_TIMERSLACK, PR_GET_TIMERSLACK
            29 => {
                vfs!().process.timer_slack_ns = if args[1] == 0 { 50_000 } else { args[1] };
                0
            }
            30 => vfs!().process.timer_slack_ns as i64,
            // PR_GET_PDEATHSIG
            2 => {
                put!(args[1], &[0u8; 4])?;
                0
            }
            // PR_SET_PDEATHSIG, PR_GET_KEEPCAPS, PR_GET_TIMING, PR_GET_SECUREBITS, PR_GET_THP_DISABLE
            1 | 7 | 13 | 27 | 42 => 0,
            // PR_CAPBSET_READ: Zygote empties the bounding set.
            23 => if args[1] <= 40 { 0 } else { EINVAL },
            24 | 28 | 35 => EPERM, // PR_CAPBSET_DROP, PR_SET_SECUREBITS, PR_SET_MM
            // PR_GET_SPECULATION_CTRL: PR_SPEC_PRCTL | PR_SPEC_ENABLE for store bypass.
            52 if args[1] == 0 => 3,
            52 => -19, // ENODEV
            PR_SET_VMA if args[1] == 0 => {
                let (addr, len, name) = (args[2], args[3], args[4]);
                let name = match name {
                    0 => None,
                    ptr => Some(read_user_str(uc, mem!(), ptr, 80, EINVAL)?),
                };
                let bad = |b: &u8| !(0x20..0x7f).contains(b) || b"\\`$[]".contains(b);
                if name.as_ref().is_some_and(|n| n.iter().any(bad)) || addr % PAGE_SIZE != 0 {
                    return Err(EINVAL);
                }
                if len == 0 {
                    return Ok(0);
                }
                addr.checked_add(len).and_then(|e| align_up_checked(e, PAGE_SIZE)).ok_or(EINVAL)?;
                let name = name.map(|n| String::from_utf8_lossy(&n).into_owned());
                get_state(uc.get_data_mut()).0.set_anon_name(addr, len, name.as_deref())
            }
            _ => EINVAL,
        },

        // ---- what is mapped ----
        SYS_MINCORE | SYS_MSYNC | SYS_MADVISE => {
            let (addr, len) = (args[0], args[1]);
            if addr % PAGE_SIZE != 0 {
                return Err(EINVAL);
            }
            let flags = args[2];
            // MS_ASYNC | MS_INVALIDATE | MS_SYNC, not both ways of syncing.
            if nr == SYS_MSYNC && (flags & !7 != 0 || flags & 5 == 5) {
                return Err(EINVAL);
            }
            let known_advice = matches!(flags as i32, 0..=4 | 8..=25);
            if nr == SYS_MADVISE && !known_advice {
                return Err(EINVAL);
            }
            let end = addr.checked_add(len).and_then(|e| align_up_checked(e, PAGE_SIZE));
            let len = end.ok_or(if nr == SYS_MADVISE { EINVAL } else { ENOMEM })? - addr;
            let mapped = accessible(uc, &mut mem!(), addr, len as usize, Prot::NONE) as u64 == len;
            // MADV_DONTNEED, MADV_FREE: private anonymous memory reads as zero again.
            if nr == SYS_MADVISE && matches!(flags, 4 | 8) {
                let parts: Vec<(u64, u64)> = get_state(uc.get_data_mut())
                    .0
                    .regions()
                    .filter(|r| !r.is_file_backed() && r.start < addr + len && r.end > addr)
                    .map(|r| (r.start.max(addr), r.end.min(addr + len)))
                    .collect();
                for (start, end) in parts {
                    let _ = uc.mem_write(start, &vec![0u8; (end - start) as usize]);
                    let _ = uc.flush_cache(start, end);
                }
            }
            if !mapped {
                return Err(ENOMEM);
            }
            if nr == SYS_MINCORE {
                put!(flags, &vec![1u8; (len / PAGE_SIZE) as usize])?;
            }
            0
        }
        SYS_PROCESS_VM_READV | SYS_PROCESS_VM_WRITEV => {
            let (pid, local, nlocal, remote, nremote, flags) =
                (args[0] as u32, args[1], args[2], args[3], args[4], args[5]);
            if flags != 0 || nlocal > 1024 || nremote > 1024 {
                return Err(EINVAL);
            }
            let local = take!(local, nlocal as usize * 16)?;
            let remote = take!(remote, nremote as usize * 16)?;
            {
                let vfs = vfs!();
                if pid == 0 || !vfs.is_own_thread(pid) {
                    return Err(if foreign_process(vfs, pid.into()) { EPERM } else { ESRCH });
                }
            }
            let (from, to) = if nr == SYS_PROCESS_VM_READV { (remote, local) } else { (local, remote) };
            let mut data = Vec::new();
            let mut fault = false;
            for iov in from.chunks_exact(16) {
                let len = (word(iov, 1) as usize).min(16 << 20);
                match read_prefix(uc, mem!(), word(iov, 0), len) {
                    Ok(b) => {
                        fault = b.len() < len;
                        data.extend_from_slice(&b);
                    }
                    Err(_) => fault = true,
                }
                if fault {
                    break;
                }
            }
            let mut done = 0;
            for iov in to.chunks_exact(16) {
                let want = (word(iov, 1) as usize).min(data.len() - done);
                let n = accessible(uc, &mut mem!(), word(iov, 0), want, Prot::WRITE);
                put!(word(iov, 0), &data[done..done + n])?;
                done += n;
                if n < want {
                    fault = true;
                    break;
                }
            }
            if done == 0 && fault { EFAULT } else { done as i64 }
        }
        SYS_MLOCK | SYS_MLOCK2 | SYS_MUNLOCK => {
            let (addr, len) = (args[0], args[1]);
            if nr != SYS_MUNLOCK && len > vfs!().rlimit(8).map_or(RLIM_INFINITY, |l| l.0) {
                return Err(ENOMEM);
            }
            let mapped = accessible(uc, &mut mem!(), addr, len as usize, Prot::NONE) as u64 == len;
            if mapped { 0 } else { ENOMEM }
        }

        // ---- children ----
        // `emulator::child` runs the child as soon as the guest stops, then goes on here.
        SYS_CLONE if args[0] & 0x100 == 0 || args[0] & 0x4000 != 0 => {
            let vfs = vfs!();
            let pid = add_child(vfs);
            if vfs.process.child.is_none() {
                vfs.process.fork_request =
                    Some(ForkRequest { pid, stack: args[1], at_lr: false });
                let _ = uc.stop();
            }
            pid.into()
        }
        // SECCOMP_SET_MODE_STRICT is refused once there is a filter.
        SYS_SECCOMP => match args[0] as u32 {
            1 => add_seccomp_filter(uc, get_state, u64::from(args[1] as u32), args[2])?,
            2 if args[1] as u32 != 0 => EINVAL,
            2 => {
                let action = u32::from_le_bytes(take!(args[2], 4)?.try_into().unwrap_or_default());
                if super::seccomp::action_available(action) { 0 } else { -95 } // EOPNOTSUPP
            }
            3 if args[1] as u32 != 0 => EINVAL,
            3 => {
                // `struct seccomp_notif_sizes`: notif, resp and data.
                put!(args[2], &[80u16, 24, 64].map(u16::to_le_bytes).concat())?;
                0
            }
            _ => EINVAL,
        },
        SYS_WAIT4 => {
            let untraced = args[2] & 2 != 0;
            let (pid, status) =
                vfs!().process.wait_child(args[0] as i32, untraced, args[2] & 1 != 0).ok_or(ECHILD)?;
            if pid != 0 && args[1] != 0 {
                put!(args[1], &status.to_le_bytes())?;
            }
            pid.into()
        }
        SYS_EXECVE | SYS_EXECVEAT if vfs!().process.child.is_some() => {
            let path = if nr == SYS_EXECVE { args[0] } else { args[1] };
            if !exec_child(uc, path, get_state) {
                return Err(ENOENT);
            }
            0
        }

        // ---- closed to apps ----
        SYS_BPF | SYS_USERFAULTFD => EPERM,
        SYS_PERF_EVENT_OPEN => EACCES, // perf_event_paranoid is 3
        SYS_FSYNC | SYS_FDATASYNC | SYS_FLOCK => {
            let vfs = vfs!();
            let fd = args[0] as i32;
            if vfs.fd_path(fd).is_some() || vfs.net.contains_fd(fd) { 0 } else { EBADF }
        }
        _ => NOT_HERE,
    };
    Ok(ret)
}
