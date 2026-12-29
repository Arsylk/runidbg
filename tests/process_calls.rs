//! What the process learns about itself: libc and `svc #0` give one answer, the one of an app on a
//! phone, on every backend.

use runidbg_arm64_emu_tracer::error::EmuError;
use runidbg_arm64_emu_tracer::good64::assemble;
use runidbg_arm64_emu_tracer::loader::HleBuiltin;
use runidbg_arm64_emu_tracer::os::syscall as nr;
use runidbg_arm64_emu_tracer::os::DeviceProfile;
use runidbg_arm64_emu_tracer::{AndroidEmulator, BackendKind, BackendWithData, CpuBackend};
use unicorn_engine::unicorn_const::Prot;

const CODE: u64 = 0x4900_0000;
const UNMAPPED: u64 = 0x12_3456_7000;

struct Guest {
    emu: AndroidEmulator,
    code_end: u64,
    buf: u64,
}

fn guests() -> impl Iterator<Item = Guest> {
    [BackendKind::Unicorn, BackendKind::Dynarmic].into_iter().filter(|b| b.is_compiled()).map(|b| {
        let mut emu = AndroidEmulator::builder()
            .backend(b)
            .package_name("com.example.application")
            .build()
            .unwrap();
        // Set late, as `emu.vfs.setDevice` does: nothing may keep values of the first device.
        emu.vfs_mut().apply_device_profile(DeviceProfile::pixel_8_pro());
        emu.cpu_mut().mem_map(CODE, 0x1000, Prot::READ | Prot::WRITE | Prot::EXEC).unwrap();
        let mut g = Guest { emu, code_end: CODE, buf: 0 };
        g.buf = g.libc("mmap", &[0, 0x3000, 3, 0x22, u64::MAX, 0]) as u64;
        assert_eq!(g.libc("munmap", &[g.buf + 0x1000, 0x1000]), 0, "a hole after the first page");
        g
    })
}

/// Code that loads `v` into register `r`.
fn load(r: &str, v: u64) -> String {
    let part = |i: u64| (v >> (16 * i)) & 0xffff;
    let rest: String = (1..4).map(|i| format!("movk {r}, #{}, lsl #{}\n", part(i), 16 * i)).collect();
    format!("movz {r}, #{}\n{rest}", part(0))
}

/// Code that calls `f` with these arguments.
fn call(f: u64, args: &[u64]) -> String {
    let args: String = args.iter().enumerate().map(|(i, &v)| load(&format!("x{i}"), v)).collect();
    format!("{args}{}blr x16\n", load("x16", f))
}

impl Guest {
    fn code(&mut self, source: &str) -> u64 {
        let at = self.code_end;
        let bytes = assemble(source, at).unwrap();
        self.emu.cpu_mut().mem_write(at, &bytes).unwrap();
        self.code_end += (bytes.len() as u64 + 15) & !15;
        at
    }

    fn function(&mut self, name: &str) -> u64 {
        let builtin = HleBuiltin::from_symbol(name).expect("known libc function");
        self.emu.register_hle_builtin(name, builtin).unwrap()
    }

    /// The function's result and, when it is -1, `-errno`.
    fn libc(&mut self, name: &str, args: &[u64]) -> i64 {
        let addr = self.function(name);
        match self.emu.call_address(addr, args).unwrap() as i64 {
            -1 => {
                let errno = self.emu.cpu().get_data().trampolines.errno_addr;
                -i64::from(self.i32(errno))
            }
            v => v,
        }
    }

    fn svc(&mut self, nr: u64, args: &[u64]) -> i64 {
        let stub = self.code(&format!("mov x8, #{nr}\nsvc #0\nret\n"));
        self.emu.call_address(stub, args).unwrap() as i64
    }

    /// Runs `nr` both ways and returns the one answer.
    fn both(&mut self, name: &str, nr: u64, args: &[u64]) -> i64 {
        let raw = self.svc(nr, args);
        assert_eq!(self.libc(name, args), raw, "{name} and svc {nr} differ");
        raw
    }

    fn bytes(&self, addr: u64, len: usize) -> Vec<u8> {
        self.emu.cpu().mem_read_as_vec(addr, len).unwrap()
    }

    fn i32(&self, addr: u64) -> i32 {
        i32::from_le_bytes(self.bytes(addr, 4).try_into().unwrap())
    }

    fn u64(&self, addr: u64) -> u64 {
        u64::from_le_bytes(self.bytes(addr, 8).try_into().unwrap())
    }

    fn string(&self, addr: u64) -> String {
        let b = self.bytes(addr, 256);
        String::from_utf8(b[..b.iter().position(|&c| c == 0).unwrap()].to_vec()).unwrap()
    }

    fn put(&mut self, addr: u64, data: &[u8]) {
        self.emu.cpu_mut().mem_write(addr, data).unwrap();
    }

    fn file(&mut self, path: &str) -> String {
        let name = self.buf + 0x800;
        self.put(name, format!("{path}\0").as_bytes());
        let fd = self.libc("open", &[name, 0, 0]) as u64;
        let n = self.libc("read", &[fd, self.buf, 0x7ff]);
        String::from_utf8(self.bytes(self.buf, n as usize)).unwrap()
    }
}

#[test]
fn libc_system_calls_and_proc_agree_on_limits_names_and_groups() {
    for mut g in guests() {
        let b = g.buf;
        assert_eq!(g.both("getrlimit", nr::SYS_GETRLIMIT, &[7, b]), 0);
        assert_eq!((g.u64(b), g.u64(b + 8)), (32768, 32768));
        assert_eq!(g.libc("sysconf", &[0x0b]), 32768, "_SC_OPEN_MAX");
        assert_eq!(g.libc("sysconf", &[0x06]), 100, "_SC_CLK_TCK");
        assert_eq!(g.libc("sysconf", &[9999]), -22);
        assert_eq!(g.libc("getauxval", &[999]), 0);

        // The affinity mask names the cores, and the core names the CPU registers.
        assert_eq!(g.svc(nr::SYS_SCHED_GETAFFINITY, &[0, 128, b]), 8);
        assert_eq!(g.libc("sched_getaffinity", &[0, 128, b]), 0);
        assert_eq!(g.u64(b), 0x1ff);
        g.put(b, &0x100u64.to_le_bytes());
        assert_eq!(g.both("sched_setaffinity", nr::SYS_SCHED_SETAFFINITY, &[0, 8, b]), 0);
        assert_eq!(g.libc("sched_getcpu", &[]), 8);
        let midr = g.code("mrs x0, midr_el1\nret\n");
        assert_eq!(g.emu.call_address(midr, &[]).unwrap(), 0x411f_d4e0, "Cortex-X3");

        // PR_SET_NAME cuts to 15 bytes; every way to the name shows it.
        g.put(b + 0x100, b"a-name-that-is-too-long\0");
        assert_eq!(g.both("prctl", nr::SYS_PRCTL, &[15, b + 0x100]), 0);
        let me = g.libc("pthread_self", &[]) as u64;
        assert_eq!(g.libc("pthread_getname_np", &[me, b, 16]), 0);
        assert_eq!(g.string(b), "a-name-that-is-");
        assert_eq!(g.file("/proc/self/comm"), "a-name-that-is-\n");

        let n = g.both("getgroups", nr::SYS_GETGROUPS, &[64, b]);
        let groups: String = (0..n as u64).map(|i| format!("{} ", g.i32(b + i * 4))).collect();
        assert!(g.file("/proc/self/status").contains(&format!("Groups:\t{groups}\n")), "{groups}");

        assert_eq!(g.both("kill", nr::SYS_KILL, &[1, 0]), -1, "EPERM for init");
        assert_eq!(g.both("kill", nr::SYS_KILL, &[4321, 0]), -3, "ESRCH");
        assert_eq!(g.svc(nr::SYS_GETPRIORITY, &[0, 0]), 30, "20 - nice");
    }
}

#[test]
fn every_way_to_probe_memory_tells_whether_it_is_mapped() {
    const EFAULT: i64 = -14;
    const ENOMEM: i64 = -12;
    const EINVAL: i64 = -22;
    for mut g in guests() {
        let b = g.buf;
        assert_eq!(g.libc("pipe", &[b]), 0);
        let (rd, wr) = (g.i32(b) as u64, g.i32(b + 4) as u64);
        assert_eq!(g.both("write", nr::SYS_WRITE, &[wr, UNMAPPED, 1]), EFAULT);
        assert_eq!(g.libc("write", &[wr, b + 0xffa, 100]), 6, "up to the hole");
        assert_eq!(g.both("read", nr::SYS_READ, &[rd, UNMAPPED, 1]), EFAULT);
        assert_eq!(g.both("mprotect", nr::SYS_MPROTECT, &[b, 0x1000, 0]), 0);
        assert_eq!(g.both("write", nr::SYS_WRITE, &[wr, b, 1]), EFAULT, "PROT_NONE");
        assert_eq!(g.both("mprotect", nr::SYS_MPROTECT, &[b, 0x1000, 3]), 0);

        assert_eq!(g.both("mincore", nr::SYS_MINCORE, &[b, 0x1000, b]), 0);
        assert_eq!(g.both("mincore", nr::SYS_MINCORE, &[b, 0x2000, b]), ENOMEM);
        assert_eq!(g.both("msync", nr::SYS_MSYNC, &[b, 0x1000, 1]), 0);
        assert_eq!(g.both("msync", nr::SYS_MSYNC, &[UNMAPPED, 0x1000, 1]), ENOMEM);
        assert_eq!(g.both("madvise", nr::SYS_MADVISE, &[UNMAPPED, 0x1000, 3]), ENOMEM);
        assert_eq!(g.both("munmap", nr::SYS_MUNMAP, &[UNMAPPED, 0x1000]), 0);
        assert_eq!(g.both("munmap", nr::SYS_MUNMAP, &[b + 1, 0x1000]), EINVAL);

        // process_vm_readv(getpid(), local = { b + 0x20, 4 }, remote = { target, 4 })
        let pid = g.libc("getpid", &[]) as u64;
        for (target, expected) in [(b + 0x40, 4), (UNMAPPED, EFAULT)] {
            let iov = [b + 0x20, 4, target, 4].map(u64::to_le_bytes).concat();
            g.put(b, &iov);
            let args = [pid, b, 1, b + 16, 1, 0];
            assert_eq!(g.both("process_vm_readv", nr::SYS_PROCESS_VM_READV, &args), expected);
        }

        // MADV_DONTNEED gives fresh zero pages, PR_SET_VMA a name in maps.
        g.put(b, b"data");
        assert_eq!(g.libc("madvise", &[b, 0x1000, 4]), 0);
        assert_eq!(g.bytes(b, 4), [0; 4]);
        g.put(b, b"probe\0");
        assert_eq!(g.libc("prctl", &[0x5356_4d41, 0, b, 0x1000, b]), 0);
        let maps = g.emu.cpu().get_data().mem.format_proc_maps();
        assert!(maps.lines().any(|l| l.starts_with(&format!("{b:x}-")) && l.ends_with("[anon:probe]")));
    }
}

#[test]
fn counter_runs_with_the_emulated_clock() {
    for mut g in guests() {
        let b = g.buf;
        let counter = g.code("mrs x0, cntvct_el0\nret\n");
        let frequency = g.code("mrs x0, cntfrq_el0\nret\n");
        let hz = g.emu.call_address(frequency, &[]).unwrap();
        assert_eq!(hz, 24_576_000, "Tensor G3");
        let first = g.emu.call_address(counter, &[]).unwrap();
        g.put(b, &[2u64, 0].map(u64::to_le_bytes).concat());
        assert_eq!(g.libc("nanosleep", &[b, 0]), 0);
        let ticks = g.emu.call_address(counter, &[]).unwrap() - first;
        assert!((2 * hz..2 * hz + hz / 100).contains(&ticks), "{ticks} ticks in two seconds");
        // CLOCK_BOOTTIME and the counter are one clock.
        assert_eq!(g.libc("clock_gettime", &[7, b]), 0);
        assert_eq!(g.u64(b), g.emu.call_address(counter, &[]).unwrap() / hz);
    }
}

#[test]
fn seccomp_raises_sigsys_and_the_handler_answers_the_call() {
    for mut g in guests() {
        let b = g.buf;
        let refused = g.code("mov x8, #999\nsvc #0\nret\n");
        match g.emu.call_address(refused, &[1, 2, 3]) {
            Err(EmuError::GuestCrash(report)) => assert!(report.reason.contains("SIGSYS")),
            other => panic!("a refused call without a handler ends the process: {other:?}"),
        }

        // handler(sig, info, context): keeps si_syscall and x1, returns 77 through uc_mcontext.
        let handler = g.code(&format!(
            "movz x9, #0x{:x}\nmovk x9, #0x{:x}, lsl #16\nmovk x9, #0x{:x}, lsl #32\n\
             ldr w10, [x1, #24]\nstr x10, [x9]\nldr x10, [x2, #192]\nstr x10, [x9, #8]\n\
             mov x10, #77\nstr x10, [x2, #184]\nret\n",
            b & 0xffff,
            b >> 16 & 0xffff,
            b >> 32
        ));
        // struct sigaction { int sa_flags = SA_SIGINFO; handler; mask; restorer }
        g.put(b + 0x100, &[4, handler, 0, 0].map(u64::to_le_bytes).concat());
        assert_eq!(g.libc("sigaction", &[31, b + 0x100, 0]), 0);
        assert_eq!(g.svc(999, &[1, 2, 3]), 77);
        assert_eq!((g.u64(b), g.u64(b + 8)), (999, 2));
        assert_eq!(g.libc("syscall", &[nr::SYS_FACCESSAT2, 5, 6]), 77, "not on Android 14's list");
        assert_eq!((g.u64(b), g.u64(b + 8)), (439, 6));
        assert!(g.file("/proc/self/status").contains("SigCgt:\t0000000040000000\n"));
        assert_eq!(g.both("sigprocmask", nr::SYS_RT_SIGPROCMASK, &[0, 0, b, 8]), 0);
        assert_eq!(g.u64(b), 0, "the mask of the handler is gone after it");
    }
}

const LD_NR: Insn = (0x20, 0, 0, 0);
const ALLOW: u32 = 0x7fff_0000;
const ERRNO: u32 = 0x0005_0000;
const TRAP: u32 = 0x0003_0000;
const KILL_PROCESS: u32 = 0x8000_0000;

/// `{ code, jt, jf, k }` of a `struct sock_filter`.
type Insn = (u16, u8, u8, u32);

const fn ret(action: u32) -> Insn {
    (0x06, 0, 0, action)
}

/// A filter that answers these system calls with these actions and lets the others run.
fn refuse(calls: &[(u64, u32)]) -> Vec<Insn> {
    let mut f = vec![LD_NR];
    for &(nr, action) in calls {
        f.extend([(0x15, 0, 1, nr as u32), ret(action)]);
    }
    f.push(ret(ALLOW));
    f
}

impl Guest {
    /// Writes a filter behind `buf + 0x400` and gives the address of its `struct sock_fprog`.
    fn sock_fprog(&mut self, insns: &[Insn]) -> u64 {
        let code: Vec<u8> = insns
            .iter()
            .flat_map(|&(c, t, f, k)| [&c.to_le_bytes()[..], &[t, f], &k.to_le_bytes()].concat())
            .collect();
        let at = self.buf + 0x400;
        self.put(at + 16, &code);
        self.put(at, &[insns.len() as u64, at + 16].map(u64::to_le_bytes).concat());
        at
    }

    fn add_filter(&mut self, insns: &[Insn]) {
        let prog = self.sock_fprog(insns);
        assert_eq!(self.libc("prctl", &[38, 1, 0, 0, 0]), 0);
        assert_eq!(self.svc(nr::SYS_SECCOMP, &[1, 1, prog]), 0);
    }
}

/// An app may add filters of its own once it set `no_new_privs`. The errors come in the kernel's
/// order, so that a probe with a bad pointer learns what it would on a phone.
#[test]
fn a_filter_is_checked_in_the_order_of_the_kernel() {
    const EACCES: i64 = -13;
    const EFAULT: i64 = -14;
    const EINVAL: i64 = -22;
    for by_prctl in [true, false] {
        for mut g in guests() {
            let set = |g: &mut Guest, prog: u64| match by_prctl {
                true => g.both("prctl", nr::SYS_PRCTL, &[22, 2, prog, 0, 0]),
                false => g.svc(nr::SYS_SECCOMP, &[1, 0, prog]),
            };
            let with = |g: &mut Guest, len: u64, code: u64| {
                let at = g.buf + 0x100;
                g.put(at, &[len, code].map(u64::to_le_bytes).concat());
                at
            };
            assert_eq!(set(&mut g, UNMAPPED), EFAULT);
            for len in [0, 4097] {
                let prog = with(&mut g, len, UNMAPPED);
                assert_eq!(set(&mut g, prog), EINVAL, "{len} instructions");
            }
            let unreadable = with(&mut g, 1, UNMAPPED);
            assert_eq!(set(&mut g, unreadable), EACCES, "no_new_privs comes before the program");
            assert_eq!(g.libc("prctl", &[38, 1, 0, 0, 0]), 0);
            assert_eq!(set(&mut g, unreadable), EFAULT);
            // It reads scratch memory it has not written.
            let invalid = g.sock_fprog(&[(0x60, 0, 0, 0), ret(ALLOW)]);
            assert_eq!(set(&mut g, invalid), EINVAL);
            assert_eq!(g.svc(nr::SYS_SECCOMP, &[1, 0x40, UNMAPPED]), EINVAL, "unknown flag");
            assert_eq!(g.svc(nr::SYS_SECCOMP, &[1, 8, UNMAPPED]), EFAULT, "known flag");
            assert_eq!(g.svc(nr::SYS_SECCOMP, &[0, 0, 0]), EINVAL, "no way back to strict mode");
            assert!(g.file("/proc/self/status").contains("Seccomp_filters:\t1\n"));
            let valid = g.sock_fprog(&[ret(ALLOW)]);
            assert_eq!(set(&mut g, valid), 0);
            // Zygote's and this one, which `both` adds twice.
            let count = if by_prctl { 3 } else { 2 };
            assert!(g.file("/proc/self/status").contains(&format!("Seccomp_filters:\t{count}\n")));
        }
    }
}

#[test]
fn libc_and_svc_go_through_the_filters() {
    for mut g in guests() {
        let b = g.buf;
        g.put(b, b"/proc/self/maps\0r\0");
        // Each call fails with an errno of its own.
        let calls: [(&str, u64, &[u64]); 40] = [
            ("getpid", nr::SYS_GETPID, &[]),
            ("getppid", nr::SYS_GETPPID, &[]),
            ("gettid", nr::SYS_GETTID, &[]),
            ("getuid", nr::SYS_GETUID, &[]),
            ("getegid", nr::SYS_GETEGID, &[]),
            ("getpgrp", nr::SYS_GETPGID, &[]),
            ("open", nr::SYS_OPENAT, &[b, 0]),
            ("close", nr::SYS_CLOSE, &[1]),
            ("lseek", nr::SYS_LSEEK, &[1, 0, 1]),
            ("ftruncate", nr::SYS_FTRUNCATE, &[1, 0]),
            ("ioctl", nr::SYS_IOCTL, &[1, 0, 0]),
            ("dup", nr::SYS_DUP, &[1]),
            ("dup2", nr::SYS_DUP3, &[1, 9]),
            ("readlink", nr::SYS_READLINKAT, &[b, b, 1]),
            ("faccessat", nr::SYS_FACCESSAT, &[0, b, 0, 0]),
            ("fchmod", nr::SYS_FCHMOD, &[1, 0]),
            ("fchown", nr::SYS_FCHOWN, &[1, 0, 0]),
            ("uname", nr::SYS_UNAME, &[b + 0x100]),
            ("getrandom", nr::SYS_GETRANDOM, &[b + 0x100, 8, 0]),
            ("memfd_create", nr::SYS_MEMFD_CREATE, &[b, 0]),
            ("getpriority", nr::SYS_GETPRIORITY, &[0, 0]),
            ("sched_getaffinity", nr::SYS_SCHED_GETAFFINITY, &[0, 8, b + 0x100]),
            ("sched_getcpu", nr::SYS_GETCPU, &[]),
            ("raise", nr::SYS_TGKILL, &[0]),
            ("killpg", nr::SYS_KILL, &[0, 0]),
            ("nanosleep", nr::SYS_NANOSLEEP, &[b, 0]),
            ("sigaction", nr::SYS_RT_SIGACTION, &[10, 0, 0]),
            ("fork", nr::SYS_CLONE, &[]),
            ("socket", nr::SYS_SOCKET, &[2, 1, 0]),
            ("connect", nr::SYS_CONNECT, &[1, b, 16]),
            ("accept", nr::SYS_ACCEPT4, &[1, 0, 0, 0]),
            ("send", nr::SYS_SENDTO, &[1, b, 1, 0]),
            ("recv", nr::SYS_RECVFROM, &[1, b, 1, 0]),
            ("setsockopt", nr::SYS_SETSOCKOPT, &[1, 1, 1, b, 4]),
            ("getsockopt", nr::SYS_GETSOCKOPT, &[1, 1, 1, b, b]),
            ("getpeername", nr::SYS_GETPEERNAME, &[1, b, b]),
            ("poll", nr::SYS_PPOLL, &[b, 0, 0]),
            ("epoll_create1", nr::SYS_EPOLL_CREATE1, &[0]),
            ("eventfd", nr::SYS_EVENTFD2, &[0, 0]),
            ("pipe2", nr::SYS_PIPE2, &[b, 0]),
        ];
        let errno = |i: usize| 100 + i as i64;
        let mut refused: Vec<(u64, u32)> =
            calls.iter().enumerate().map(|(i, c)| (c.1, ERRNO | errno(i) as u32)).collect();
        // SECCOMP_RET_USER_NOTIF without a listener.
        refused.extend([(nr::SYS_CLOCK_GETTIME, ERRNO | 1), (nr::SYS_UMASK, 0x7fc0_0000)]);
        g.add_filter(&refuse(&refused));
        for (i, (name, nr, args)) in calls.iter().enumerate() {
            assert_eq!(g.both(name, *nr, args), -errno(i), "{name}");
            let through: Vec<u64> = [&[*nr][..], args].concat();
            assert_eq!(g.libc("syscall", &through), -errno(i), "syscall({name})");
        }
        assert_eq!(g.both("umask", nr::SYS_UMASK, &[0]), -38, "ENOSYS");
        assert_eq!(g.string(b), "/proc/self/maps", "nothing ran");

        // Functions that report the error in another way.
        let of = |name: &str| errno(calls.iter().position(|c| c.0 == name).unwrap());
        let last_errno = |g: &Guest| i64::from(g.i32(g.emu.cpu().get_data().trampolines.errno_addr));
        for name in ["fopen", "opendir", "realpath"] {
            let args = if name == "fopen" { [b, b + 16] } else { [b, 0] };
            assert_eq!((g.libc(name, &args), last_errno(&g)), (0, of("open")), "{name}");
        }
        assert_eq!((g.libc("sleep", &[5]), last_errno(&g)), (5, of("nanosleep")));
        let me = g.libc("pthread_self", &[]) as u64;
        assert_eq!(g.libc("pthread_kill", &[me, 0]), of("raise"));
        assert_eq!(g.libc("pthread_create", &[b + 0x100, 0, me, 0]), of("fork"));
        // The vDSO answers without a system call, except for the clocks of the process.
        assert_eq!(g.libc("clock_gettime", &[1, b + 0x100]), 0);
        assert_eq!(g.libc("clock_gettime", &[2, b + 0x100]), -1);
    }
}

#[test]
fn a_trap_tells_its_handler_what_was_called_and_where() {
    for mut g in guests() {
        let b = g.buf;
        // handler(sig, info, context): keeps si_errno, si_call_addr and si_syscall, adds 1000 to x0.
        let handler = g.code(&format!(
            "{}ldr w10, [x1, #4]\nstr x10, [x9]\nldr x10, [x1, #16]\nstr x10, [x9, #8]\n\
             ldr w10, [x1, #24]\nstr x10, [x9, #16]\nldr x10, [x2, #184]\nadd x10, x10, #1000\n\
             str x10, [x2, #184]\nret\n",
            load("x9", b)
        ));
        g.put(b + 0x100, &[4, handler, 0, 0].map(u64::to_le_bytes).concat());
        assert_eq!(g.libc("sigaction", &[31, b + 0x100, 0]), 0);
        let [getppid, getuid] = ["getppid", "getuid"].map(|name| {
            g.put(b + 0x200, format!("{name}\0").as_bytes());
            g.libc("dlsym", &[0, b + 0x200]) as u64
        });
        // getuid runs only from its stub in libc.
        let mut filter = refuse(&[(nr::SYS_GETPPID, TRAP | 7), (nr::SYS_OPENAT, TRAP | 8)]);
        filter.splice(
            1..1,
            [
                (0x15, 0, 4, nr::SYS_GETUID as u32),
                (0x20, 0, 0, 8), // instruction_pointer
                (0x15, 0, 1, (getuid + 8) as u32),
                ret(ALLOW),
                ret(ERRNO | 1),
            ],
        );
        g.add_filter(&filter);

        let stub = g.code("mov x8, #173\nsvc #0\nret\n");
        // bionic's stub is `mov x8, #nr; svc #0` too.
        for from in [stub, getppid] {
            assert_eq!(g.emu.call_address(from, &[5]).unwrap(), 1005, "the first argument stays in x0");
            assert_eq!([g.u64(b), g.u64(b + 8), g.u64(b + 16)], [7, from + 8, nr::SYS_GETPPID]);
        }
        assert_eq!(g.svc(nr::SYS_GETUID, &[]), -1);
        assert_eq!(g.libc("getuid", &[]), 10123);

        // What `open` returns may come from the handler, a `FILE` may not.
        g.put(b + 0x200, b"/proc/self/maps\0r\0");
        assert_eq!(g.libc("open", &[b + 0x200, 0]), -100 + 1000);
        assert_eq!(g.u64(b), 8);
        g.put(b, &[0; 8]);
        assert!(g.libc("fopen", &[b + 0x200, b + 0x210]) > 1000);
        assert_eq!(g.u64(b), 0);

        // Without the handler both ways end the process.
        g.put(b + 0x100, &[0; 32]);
        assert_eq!(g.libc("sigaction", &[31, b + 0x100, 0]), 0);
        for from in [stub, getppid] {
            match g.emu.call_address(from, &[]) {
                Err(EmuError::GuestCrash(report)) => assert!(report.reason.contains("SIGSYS")),
                other => panic!("SIGSYS without a handler: {other:?}"),
            }
        }
    }
}

/// A forked child dies at the system call a filter refuses, and does nothing after it.
#[test]
fn a_filter_ends_a_forked_child() {
    for mut g in guests() {
        let b = g.buf;
        let [fork, waitpid, write, getuid, ptrace] =
            ["fork", "waitpid", "write", "getuid", "ptrace"].map(|name| g.function(name));
        g.put(b + 0x140, b"alive");
        assert_eq!(g.libc("pipe", &[b + 8]), 0);
        let (r, w) = (g.i32(b + 8) as u64, g.i32(b + 12) as u64);
        // The first argument of getuid chooses the action.
        g.add_filter(&[
            LD_NR,
            (0x15, 0, 6, nr::SYS_GETUID as u32),
            (0x20, 0, 0, 16),
            (0x15, 0, 1, 1),
            ret(KILL_PROCESS),
            (0x15, 0, 1, 2),
            ret(0), // SECCOMP_RET_KILL_THREAD
            (0x15, 1, 0, 3),
            ret(ALLOW),
            ret(TRAP),
        ]);
        for (action, traced, want) in
            [(1, false, 31), (2, false, 31), (3, false, 31), (1, true, 31), (3, true, 31 << 8 | 0x7f)]
        {
            for in_libc in [false, true] {
                let trace = if traced { call(ptrace, &[0, 0, 0, 0]) } else { String::new() };
                let refused = match in_libc {
                    true => call(getuid, &[action]),
                    false => format!("mov x0, #{action}\nmov x8, #174\nsvc #0\n"),
                };
                let source = [
                    "stp x29, x30, [sp, #-32]!\nstr x20, [sp, #16]\n".to_string(),
                    call(fork, &[]),
                    "mov x20, x0\ncbnz x0, parent\n".to_string(),
                    trace,
                    refused,
                    call(write, &[w, b + 0x140, 5]),
                    "parent:\nmov x0, x20\n".to_string(),
                    load("x1", b),
                    "mov x2, #0\n".to_string(),
                    load("x16", waitpid),
                    "blr x16\ncmp x0, x20\ncset x0, eq\n".to_string(),
                    "ldr x20, [sp, #16]\nldp x29, x30, [sp], #32\nret\n".to_string(),
                ]
                .concat();
                let at = g.code(&source);
                let what = format!("action {action}, traced {traced}, in libc {in_libc}");
                assert_eq!(g.emu.call_address(at, &[]).unwrap(), 1, "{what}");
                assert_eq!(g.i32(b), want, "{what}");
                g.put(b + 0x60, &[r | 1 << 32].map(u64::to_le_bytes).concat());
                assert_eq!(g.libc("poll", &[b + 0x60, 1, 0]), 0, "the pipe is empty, {what}");
                if traced && want != 31 {
                    let pid = g.libc("waitpid", &[u64::MAX, b, 0]);
                    assert!(pid > 0, "the stopped child still ends");
                }
            }
        }
    }
}

#[test]
fn threads_have_their_own_id_stack_and_name() {
    for mut g in guests() {
        let b = g.buf;
        // worker(out): out = { gettid(), pthread_self(), sp }
        let (gettid, this) = (g.function("gettid"), g.function("pthread_self"));
        let call = |f: u64| {
            format!(
                "movz x9, #0x{:x}\nmovk x9, #0x{:x}, lsl #16\nmovk x9, #0x{:x}, lsl #32\nblr x9\n",
                f & 0xffff,
                f >> 16 & 0xffff,
                f >> 32
            )
        };
        let worker = g.code(&format!(
            "stp x29, x30, [sp, #-32]!\nstr x19, [sp, #16]\nmov x19, x0\n{}str x0, [x19]\n{}\
             str x0, [x19, #8]\nmov x9, sp\nstr x9, [x19, #16]\nldr x19, [sp, #16]\n\
             ldp x29, x30, [sp], #32\nret\n",
            call(gettid),
            call(this)
        ));
        let main = g.libc("gettid", &[]);
        assert_eq!(g.libc("pthread_create", &[b, 0, worker, b + 16]), 0);
        let thread = g.u64(b);
        assert_eq!(g.libc("pthread_getattr_np", &[thread, b + 0x40]), 0);
        let (stack, size) = (g.u64(b + 0x48), g.u64(b + 0x50));
        assert_eq!(g.libc("pthread_join", &[thread, 0]), 0);
        assert_eq!(g.u64(b + 16), main as u64 + 1);
        assert_eq!(g.u64(b + 24), thread);
        assert!((stack..stack + size).contains(&g.u64(b + 32)), "runs on the stack it reports");
        assert_eq!(g.libc("gettid", &[]), main);

        // The main thread's is [stack], cut to the soft limit.
        let me = g.libc("pthread_self", &[]) as u64;
        assert_eq!(g.libc("pthread_getattr_np", &[me, b]), 0);
        let maps = g.emu.cpu().get_data().mem.format_proc_maps();
        let end = format!("-{:x} ", g.u64(b + 8) + g.u64(b + 16));
        assert!(maps.lines().any(|l| l.ends_with("[stack]") && l.contains(&end)), "{end}");
    }
}

#[test]
fn local_time_is_the_one_of_the_device() {
    for mut g in guests() {
        let b = g.buf;
        g.put(b, &1_735_689_600i64.to_le_bytes()); // 2025-01-01 00:00 UTC
        let tm = g.libc("localtime", &[b]) as u64;
        assert_eq!((g.i32(tm + 8), g.i32(tm + 12), g.i32(tm + 16)), (19, 31, 11));
        assert_eq!((g.u64(tm + 40) as i64, g.string(g.u64(tm + 48))), (-18_000, "EST".into()));
        assert_eq!(g.libc("mktime", &[tm]), 1_735_689_600);
        let tm = g.libc("gmtime", &[b]) as u64;
        assert_eq!((g.i32(tm + 8), g.string(g.u64(tm + 48))), (0, "UTC".into()));
    }
}

/// Generated files cannot be mapped, whatever a caller put into them. Regular files can.
#[test]
fn procfs_and_sysfs_files_cannot_be_mapped() {
    const ENODEV: i64 = -19;
    const EIO: i64 = -5;
    for mut g in guests() {
        for path in ["/proc/self/status", "/proc/cpuinfo", "/data/local/tmp/plain"] {
            g.emu.vfs_mut().add_overlay_file(path, b"mine\n".to_vec());
        }
        let name = g.buf + 0x800;
        for (path, error) in [
            ("/proc/self/status", Some(ENODEV)),
            ("/proc/self/maps", Some(ENODEV)),
            ("/proc/self/task/10420/stat", Some(ENODEV)),
            ("/sys/devices/system/cpu/possible", Some(ENODEV)),
            ("/proc/cpuinfo", Some(EIO)),
            ("/data/local/tmp/plain", None),
        ] {
            g.put(name, format!("{path}\0").as_bytes());
            let fd = g.libc("open", &[name, 0, 0]);
            assert!(fd >= 0, "{path}: {fd}");
            let args = [0, 0x1000, 1, 2, fd as u64, 0];
            match error {
                Some(e) => assert_eq!(g.both("mmap", nr::SYS_MMAP, &args), e, "{path}"),
                None => {
                    let at = g.libc("mmap", &args);
                    assert_eq!(g.bytes(at as u64, 5), b"mine\n", "{path}");
                }
            }
        }
    }
}

/// `fork` runs the child on its own copy of the process, and `waitpid` tells how it ended.
#[test]
fn forked_children_run_and_leave_the_parent_alone() {
    const ECHILD: i64 = -10;
    for mut g in guests() {
        let [fork, waitpid, dup2, close, write, exit, ptrace, execl, raise, getpid, sleep] = [
            "fork", "waitpid", "dup2", "close", "write", "_exit", "ptrace", "execl",
            "raise", "getpid", "sleep",
        ]
        .map(|name| g.function(name));
        let b = g.buf;
        // buf: status, pipe ends, a value the child overwrites, its pid, strings.
        g.put(b + 0x100, b"/system/bin/sh\0");
        g.put(b + 0x140, b"from child\0");
        g.put(b + 0x180, b"/no/such/program\0");
        assert_eq!(g.libc("waitpid", &[u64::MAX, b, 0]), ECHILD);

        // The child's code, and what `waitpid` gives for it.
        let cases = [
            (call(exit, &[3]), 3 << 8),
            (call(ptrace, &[0, 0, 0, 0]) + &call(execl, &[b + 0x100, b + 0x100, 0]), 0x57f),
            (call(execl, &[b + 0x100, b + 0x100, 0]), 0),
            (call(execl, &[b + 0x180, b + 0x180, 0]) + &call(exit, &[127]), 127 << 8),
            (call(raise, &[9]), 9),
            (call(ptrace, &[0, 0, 0, 0]) + &call(raise, &[19]), 0x137f),
            ("mov x0, #0\nldr x0, [x0]\n".to_string(), 11),
            // A watchdog that never ends counts as one that ended well.
            (format!("again:\n{}b again\n", call(sleep, &[1])), 0),
        ];
        for (child, want) in cases {
            g.put(b + 0x20, &7u64.to_le_bytes());
            assert_eq!(g.libc("pipe", &[b + 8]), 0);
            let (r, w) = (g.i32(b + 8) as u64, g.i32(b + 12) as u64);
            let source = [
                "stp x29, x30, [sp, #-32]!\nstp x19, x20, [sp, #16]\nmov x19, #5\n".to_string(),
                call(fork, &[]),
                "mov x20, x0\ncbnz x0, parent\n".to_string(),
                call(getpid, &[]),
                load("x9", b + 0x20),
                "str x0, [x9]\nmov x19, #6\n".to_string(),
                call(close, &[r]),
                call(dup2, &[w, 1]),
                call(close, &[w]),
                call(write, &[1, b + 0x140, 10]),
                child.clone(),
                "parent:\nmov x0, x20\n".to_string(),
                load("x1", b),
                "mov x2, #0\n".to_string(),
                load("x16", waitpid),
                "blr x16\ncmp x0, x20\ncset x0, eq\nadd x0, x0, x19\n".to_string(),
                "ldp x19, x20, [sp, #16]\nldp x29, x30, [sp], #32\nret\n".to_string(),
            ]
            .concat();
            let at = g.code(&source);
            assert_eq!(g.emu.call_address(at, &[]).unwrap(), 6, "x19 and the pid, {child}");
            assert_eq!(g.i32(b), want, "{child}");
            assert_eq!(g.u64(b + 0x20), 7, "the child writes to its own memory");
            // Its output is in the pipe, whose ends are still open here.
            assert_eq!(g.libc("read", &[r, b + 0x40, 64]), 10, "{child}");
            assert_eq!(g.bytes(b + 0x40, 10), b"from child");
            assert_eq!((g.libc("close", &[r]), g.libc("close", &[w])), (0, 0));
        }
        // One that polls a pipe for its parent runs on until it is killed.
        assert_eq!(g.libc("pipe", &[b + 8]), 0);
        g.put(b + 0x60, &g.i32(b + 8).to_le_bytes().into_iter().chain([1, 0, 0, 0]).collect::<Vec<_>>());
        let poll = g.function("poll");
        let source = ["stp x29, x30, [sp, #-16]!\n".to_string(), call(fork, &[]), "cbnz x0, parent\n".to_string(),
            call(poll, &[b + 0x60, 1, 2000]), call(exit, &[1]),
            "parent:\nldp x29, x30, [sp], #16\nret\n".to_string()].concat();
        let at = g.code(&source);
        let pid = g.emu.call_address(at, &[]).unwrap();
        assert_eq!(g.libc("waitpid", &[pid, b, 1]), 0, "WNOHANG");
        assert_eq!((g.libc("kill", &[pid, 9]), g.libc("waitpid", &[pid, b, 1])), (0, pid as i64));
        assert_eq!(g.i32(b), 9);

        // A process can be traced once, whatever its children did.
        assert_eq!(g.both("ptrace", nr::SYS_PTRACE, &[1, 0, 0, 0]), 0);
        assert_eq!(g.libc("ptrace", &[0, 0, 0, 0]), 0);
        assert_eq!(g.both("ptrace", nr::SYS_PTRACE, &[0, 0, 0, 0]), -1);
        // The stopped children still have to end.
        assert!(g.libc("waitpid", &[u64::MAX, b, 0]) > 0);
        assert_eq!(g.i32(b), 0);
    }
}
