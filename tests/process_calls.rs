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

        let set = |r: &str, v: u64| {
            let part = |i: u64| (v >> (16 * i)) & 0xffff;
            let rest: String =
                (1..4).map(|i| format!("movk {r}, #{}, lsl #{}\n", part(i), 16 * i)).collect();
            format!("movz {r}, #{}\n{rest}", part(0))
        };
        let call = |f: u64, args: &[u64]| {
            let args: String =
                args.iter().enumerate().map(|(i, &v)| set(&format!("x{i}"), v)).collect();
            format!("{args}{}blr x16\n", set("x16", f))
        };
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
                set("x9", b + 0x20),
                "str x0, [x9]\nmov x19, #6\n".to_string(),
                call(close, &[r]),
                call(dup2, &[w, 1]),
                call(close, &[w]),
                call(write, &[1, b + 0x140, 10]),
                child.clone(),
                "parent:\nmov x0, x20\n".to_string(),
                set("x1", b),
                "mov x2, #0\n".to_string(),
                set("x16", waitpid),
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
