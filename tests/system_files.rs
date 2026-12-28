//! The files of the system as an app sees them: one answer for every way to ask, the permissions of
//! an untrusted app, and the identity `setDevice` gives the process.

use runidbg_arm64_emu_tracer::backend::BackendKind;
use runidbg_arm64_emu_tracer::emulator::{AndroidEmulator, AndroidEmulatorBuilder};
use runidbg_arm64_emu_tracer::loader::HleBuiltin;
use runidbg_arm64_emu_tracer::os::vfs::{O_CREAT, O_TRUNC};
use runidbg_arm64_emu_tracer::os::{DeviceProfile, ProcessIdentity, VirtualFs};
use unicorn_engine::unicorn_const::Prot;

const EACCES: i64 = -13;
const EROFS: i64 = -30;
const APP: &str = "/data/user/0/com.example.app";

fn phone() -> AndroidEmulator {
    AndroidEmulatorBuilder::new()
        .package_name("com.example.app")
        .device_profile(DeviceProfile::pixel_8_pro())
        .build()
        .expect("build emu")
}

/// Runs `f` with the file system and what `open` wants besides it.
fn read(emu: &mut AndroidEmulator, path: &str) -> Result<String, i64> {
    let d = emu.uc_mut().get_data_mut();
    d.vfs.read_file(path, &d.mem).map(|b| String::from_utf8_lossy(&b).into_owned())
}

fn open(emu: &mut AndroidEmulator, path: &str, flags: u32) -> i64 {
    let d = emu.uc_mut().get_data_mut();
    d.vfs.open_with_mode(path, flags, 0o600, &d.mem)
}

/// Every directory an app may list holds only names that `lstat` knows with the same type.
#[test]
fn listed_names_can_be_looked_up() {
    fn walk(vfs: &VirtualFs, dir: &str, depth: u32, seen: &mut usize) {
        for (name, dtype) in vfs.read_dir(dir).unwrap_or_default() {
            if name == "." || name == ".." {
                continue;
            }
            let path = format!("{}/{name}", dir.trim_end_matches('/'));
            *seen += 1;
            match vfs.stat(&path, false) {
                Ok(st) => assert_eq!(st.mode >> 12, u32::from(dtype), "{path}"),
                // SELinux hides the attributes of some, never the existence.
                Err(e) => assert_eq!(e, EACCES, "{path}"),
            }
            if dtype == 4 && depth > 0 {
                walk(vfs, &path, depth - 1, seen);
            }
        }
    }
    let emu = phone();
    let mut seen = 0;
    for dir in ["/proc", "/sys/devices/system/cpu", "/system", "/product", "/vendor", "/storage", APP,
                "/apex/com.android.runtime", "/apex/com.android.art"] {
        let before = seen;
        walk(emu.vfs(), dir, 4, &mut seen);
        assert!(seen > before, "{dir} is empty");
    }
}

#[test]
fn an_app_gets_what_selinux_and_the_mode_allow() {
    let mut emu = phone();
    for path in ["/proc/version", "/proc/stat", "/proc/uptime", "/proc/net/tcp", "/proc/sys/kernel/osrelease"] {
        assert_eq!(read(&mut emu, path), Err(EACCES), "{path}");
        assert_eq!(emu.vfs().stat(path, true).map(|s| s.mode), Err(EACCES), "{path}");
        let d = emu.uc_mut().get_data_mut();
        assert_eq!(d.vfs.access(path, &d.mem), 0, "{path} exists");
    }
    // What the host puts over a file is for the app to read.
    emu.vfs_mut().add_overlay_file("/proc/version", b"mine\n".to_vec());
    assert_eq!(read(&mut emu, "/proc/version").as_deref(), Ok("mine\n"));
    // Refused by its mode, so `stat` works.
    assert_eq!(read(&mut emu, "/system/build.prop"), Err(EACCES));
    assert_eq!(emu.vfs().stat("/system/build.prop", true).unwrap().mode, 0o100600);
    for dir in ["/", "/data", "/data/app", "/data/data", "/dev", "/sys/class/net", "/system/bin"] {
        assert_eq!(emu.vfs().read_dir(dir), Err(EACCES), "{dir}");
    }
    assert_eq!(emu.vfs().stat("/proc/1/status", true).map(|s| s.mode), Err(-2), "hidepid");

    // Links and devices.
    assert_eq!(emu.vfs().readlink("/proc/self").unwrap(), "10420");
    assert_eq!(emu.vfs().realpath("/sdcard").unwrap(), "/storage/emulated/0");
    assert_eq!(emu.vfs().realpath("/etc/hosts").unwrap(), "/system/etc/hosts");
    let null = emu.vfs().stat("/dev/null", true).unwrap();
    assert_eq!((null.mode, null.rdev), (0o020666, (1, 3)));

    // Files whose bytes nobody knows exist but cannot be read.
    let fd = open(&mut emu, "/system/fonts/Roboto-Regular.ttf", 0) as i32;
    assert!(fd >= 3);
    assert_eq!(emu.vfs_mut().read(fd, 16), Err(-5));
}

#[test]
fn writes_stay_in_the_reach_of_the_app() {
    let mut emu = phone();
    let create = O_CREAT | O_TRUNC | 2;
    assert_eq!(open(&mut emu, "/system/x", create), EROFS);
    assert_eq!(open(&mut emu, "/data/x", create), EACCES);
    assert_eq!(open(&mut emu, "/data/local/tmp/x", create), EACCES);
    assert_eq!(open(&mut emu, &format!("{APP}/no/x"), create), -2);
    let vfs = emu.vfs_mut();
    assert_eq!(vfs.mkdir("/data/data/other"), EACCES);
    assert_eq!(vfs.unlink("/system/bin/sh"), EROFS);
    assert_eq!(vfs.mkdir(&format!("{APP}/files/d")), 0);
    assert_eq!(vfs.mkdir(&format!("{APP}/files/d")), -17);

    let path = format!("{APP}/files/d/a");
    let fd = open(&mut emu, &path, create) as i32;
    assert_eq!(emu.vfs_mut().write(fd, b"kept"), 4);
    let st = emu.vfs().stat("/data/data/com.example.app/files/d/a", true).unwrap();
    assert_eq!((st.mode, st.uid, st.size), (0o100600, 10123, 4));
    assert_eq!(emu.vfs_mut().rename(&path, &format!("{APP}/files/b")), 0);
    assert_eq!(emu.vfs_mut().unlink(&format!("{APP}/files/b")), 0);
    // An open file outlives its name.
    assert_eq!(emu.vfs().fd_link(fd).unwrap(), format!("{APP}/files/b (deleted)"));
    assert_eq!(emu.vfs().pread(fd, 0, 16).unwrap(), b"kept");
    assert_eq!(emu.vfs_mut().unlink_at(&format!("{APP}/files/d"), 0x200), 0);
}

#[test]
fn identity_reaches_proc_and_clocks_and_survives_a_tape() {
    let mut emu = phone();
    let mut profile = DeviceProfile::pixel_8_pro();
    profile.boot_id = "00000000-1111-4222-8333-444444444444".into();
    profile.properties.insert("ro.vendor.test".into(), "1".into());
    emu.apply_device_profile(profile);
    emu.vfs_mut().dumpable = 1;
    emu.vfs_mut().apply_process_identity(&ProcessIdentity {
        pid: Some(4321),
        ppid: Some(999),
        uid: Some(10200),
        time_ms: Some(1_735_689_600_000),
        uptime_ms: Some(120_000),
        native_lib_dir: Some("/data/app/~~x==/com.example.app-y==/lib/arm64".into()),
        apk_path: None,
        process_name: Some("com.example.app:remote".into()),
        environment: Some(vec!["ANDROID_DATA=/data".into(), "TMPDIR=/data/user/0/com.example.app/cache".into()]),
    });

    let check = |emu: &mut AndroidEmulator| {
        assert_eq!(emu.vfs().native_lib_dir(), Some("/data/app/~~x==/com.example.app-y==/lib/arm64"));
        assert_eq!(emu.vfs().get_property("ro.vendor.test"), Some("1"));
        assert_eq!(read(emu, "/proc/4321/cmdline").unwrap(), "com.example.app:remote\0");
        assert_eq!(read(emu, "/proc/sys/kernel/random/boot_id").unwrap(), "00000000-1111-4222-8333-444444444444\n");
        let stat = read(emu, "/proc/self/stat").unwrap();
        let fields: Vec<&str> = stat.rsplit_once(") ").unwrap().1.split(' ').collect();
        assert!(stat.starts_with("4321 (mple.app:remote) R 999 "), "{stat}");
        assert_eq!((fields.len(), fields[19]), (50, "12000"), "{stat}");
        assert_eq!(emu.vfs().realtime_clock_nanos(), 1_735_689_600_000_000_000);
        assert_eq!(emu.vfs().uptime_nanos(), 120_000_000_000);
        assert_eq!(read(emu, "/proc/self/environ").unwrap(), "ANDROID_DATA=/data\0");
        // The strings `environ` points to stay on the stack, before the path of the executable.
        emu.refresh_process_image().unwrap();
        let getenv = emu.register_hle_builtin("getenv", HleBuiltin::Getenv).unwrap();
        let name = emu.uc_mut().get_data_mut().mem.alloc_heap(16).unwrap();
        emu.uc_mut().mem_write(name, b"ANDROID_DATA\0").unwrap();
        let value = emu.call_address(getenv, &[name]).unwrap();
        assert_eq!(emu.uc_mut().mem_read_as_vec(value, 32).unwrap(), b"/data\0/system/bin/app_process64\0");
        let status = read(emu, "/proc/self/status").unwrap();
        assert!(status.contains("Uid:\t10200\t"), "{status}");
        let threads = emu.vfs().read_dir("/proc/self/task").unwrap().len() - 2;
        assert!(status.contains(&format!("Threads:\t{threads}\n")), "{status}");
    };
    check(&mut emu);
    let tape = std::env::temp_dir().join(format!("runidbg-identity-{}.rtape", std::process::id()));
    emu.save_tape(&tape, "identity").expect("save tape");
    let (mut again, _) = AndroidEmulator::from_tape(&tape, BackendKind::Unicorn).expect("load tape");
    let _ = std::fs::remove_file(&tape);
    check(&mut again);
}

/// `/proc/self/mem` belongs to root until the app makes itself dumpable.
#[test]
fn proc_self_mem_reads_and_writes_guest_memory() {
    use runidbg_arm64_emu_tracer::os::dispatch_syscall;
    let mut emu = phone();
    assert_eq!(open(&mut emu, "/proc/self/mem", 2), EACCES);
    emu.vfs_mut().dumpable = 1;
    let fd = open(&mut emu, "/proc/self/mem", 2) as u64;
    let buf = 0x4900_0000u64;
    emu.uc_mut().mem_map(buf, 0x1000, Prot::READ | Prot::WRITE).unwrap();
    emu.uc_mut().mem_write(buf, b"from").unwrap();
    let mut call = |nr: u64, args: [u64; 6]| {
        dispatch_syscall(emu.uc_mut(), nr, args, &mut |d| (&mut d.mem, &mut d.vfs))
    };
    const PREAD: u64 = 67;
    const PWRITE: u64 = 68;
    assert_eq!(call(PWRITE, [fd, buf, 4, buf + 0x100, 0, 0]), 4);
    assert_eq!(call(PREAD, [fd, buf + 0x200, 4, buf + 0x100, 0, 0]), 4);
    assert_eq!(call(PREAD, [fd, buf, 4, 0x1234_5670_0000, 0, 0]), -5);
    let mut got = [0u8; 4];
    emu.uc_mut().mem_read(buf + 0x200, &mut got).unwrap();
    assert_eq!(&got, b"from");
}
