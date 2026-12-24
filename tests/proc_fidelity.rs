//! Device-accuracy tests for the synthesized `/proc/<pid>/status` and `/proc/<pid>/maps`.
//!
//! Field order/set is pinned against Linux `fs/proc/array.c` (v5.4 and v6.1); maps line format
//! against `fs/proc/task_mmu.c:show_vma_header_prefix` + `fs/seq_file.c:seq_pad`.

use runidbg_arm64_emu_tracer::backend::BackendWithData;
use runidbg_arm64_emu_tracer::emulator::AndroidEmulatorBuilder;
use runidbg_arm64_emu_tracer::memory::guest_file_identity;
use runidbg_arm64_emu_tracer::os::process::SigAction;
use runidbg_arm64_emu_tracer::os::DeviceProfile;

/// Parse a `Field:\t<num> kB`-style status line into its integer kB value.
fn status_kb(status: &str, field: &str) -> u64 {
    let line = status
        .lines()
        .find(|l| l.starts_with(&format!("{field}:")))
        .unwrap_or_else(|| panic!("missing status field {field}:\n{status}"));
    line.split_whitespace()
        .nth(1)
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| panic!("bad numeric value for {field}: {line:?}"))
}

/// Status content for a fresh emulator built with the given device profile.
fn status_for(profile: DeviceProfile) -> String {
    let emu = AndroidEmulatorBuilder::new()
        .package_name("com.example.probe")
        .device_profile(profile)
        .build()
        .expect("build emu");
    let data = emu.cpu().get_data();
    data.vfs.proc_status(&data.mem)
}

#[test]
fn status_field_order_matches_kernel_array_c() {
    let status = status_for(DeviceProfile::pixel_8_pro());
    // Exact kernel order (subsequence) through proc_pid_status -> task_state/task_mem/task_sig/
    // task_cap/task_seccomp/task_cpus_allowed/cpuset/task_context_switch_counts.
    let order = [
        "Name:", "Umask:", "State:", "Tgid:", "Ngid:", "Pid:", "PPid:", "TracerPid:", "Uid:",
        "Gid:", "FDSize:", "Groups:", "VmPeak:",
        "VmSize:", "VmLck:", "VmPin:", "VmHWM:", "VmRSS:", "RssAnon:", "RssFile:", "RssShmem:",
        "VmData:", "VmStk:", "VmExe:", "VmLib:", "VmPTE:", "VmSwap:", "CoreDumping:", "THP_enabled:",
        "Threads:", "SigQ:", "SigPnd:", "ShdPnd:", "SigBlk:", "SigIgn:", "SigCgt:", "CapInh:",
        "CapPrm:", "CapEff:", "CapBnd:", "CapAmb:", "NoNewPrivs:", "Seccomp:", "Seccomp_filters:",
        "Speculation_Store_Bypass:", "SpeculationIndirectBranch:", "Cpus_allowed:",
        "Cpus_allowed_list:", "Mems_allowed:", "Mems_allowed_list:", "voluntary_ctxt_switches:",
        "nonvoluntary_ctxt_switches:",
    ];
    let mut last = 0usize;
    for field in order {
        let pos = status
            .find(&format!("{field}\t"))
            .unwrap_or_else(|| panic!("field {field} missing from status:\n{status}"));
        assert!(pos >= last, "field {field} out of kernel order:\n{status}");
        last = pos;
    }
}

#[test]
fn status_kernel_version_gating_5_4_vs_6_1() {
    // Default profile presents kernel 5.4 (Pixel 5): Seccomp_filters (>=5.9) and
    // SpeculationIndirectBranch (>=5.15) must be absent to stay consistent with uname.
    let k54 = status_for(DeviceProfile::pixel_5());
    assert!(k54.contains("Seccomp:\t2\n"), "{k54}");
    assert!(!k54.contains("Seccomp_filters:"), "5.4 must omit Seccomp_filters:\n{k54}");
    assert!(
        !k54.contains("SpeculationIndirectBranch:"),
        "5.4 must omit SpeculationIndirectBranch:\n{k54}"
    );

    // Android 14 profile presents kernel 6.1: both fields present.
    let k61 = status_for(DeviceProfile::pixel_8_pro());
    assert!(k61.contains("Seccomp_filters:\t1\n"), "6.1 must include Seccomp_filters:\n{k61}");
    assert!(
        k61.contains("SpeculationIndirectBranch:\tunknown\n"),
        "6.1 arm64 SpeculationIndirectBranch must be 'unknown':\n{k61}"
    );
}

#[test]
fn status_app_process_values() {
    let status = status_for(DeviceProfile::pixel_8_pro());
    assert!(status.contains("Name:\tm.example.probe\n"), "comm tail-trunc to 15:\n{status}");
    assert!(status.contains("TracerPid:\t0\n"));
    assert!(status.contains("Umask:\t0077\n"));
    // Regular Android apps drop every capability (Zygote DropCapabilitiesBoundingSet + caps=0).
    for cap in ["CapInh", "CapPrm", "CapEff", "CapBnd", "CapAmb"] {
        assert!(
            status.contains(&format!("{cap}:\t0000000000000000\n")),
            "{cap} must be all-zero for an app:\n{status}"
        );
    }
    // Signal/cap masks are 16 hex digits; Mems single node.
    assert!(status.contains("SigPnd:\t0000000000000000\n"));
    assert!(status.contains("Mems_allowed:\t1\n"));
    assert!(status.contains("Mems_allowed_list:\t0\n"));
    // Pixel 8 Pro has 9 cores -> mask 1ff, list 0-8.
    assert!(status.contains("Cpus_allowed:\t1ff\n"), "{status}");
    assert!(status.contains("Cpus_allowed_list:\t0-8\n"), "{status}");
    // uid 10123: internet, everybody, cache gid 20123, shared gid 50123; trailing space.
    assert!(status.contains("Groups:\t3003 9997 20123 50123 \n"), "{status}");
    // GKI kernels are built without PID namespaces.
    assert!(!status.contains("NSpid:"), "{status}");
}

#[test]
fn status_vm_rss_invariants() {
    let status = status_for(DeviceProfile::pixel_8_pro());
    let anon = status_kb(&status, "RssAnon");
    let file = status_kb(&status, "RssFile");
    let shmem = status_kb(&status, "RssShmem");
    let rss = status_kb(&status, "VmRSS");
    let size = status_kb(&status, "VmSize");
    assert_eq!(anon + file + shmem, rss, "RssAnon+RssFile+RssShmem must equal VmRSS:\n{status}");
    assert!(rss <= size, "VmRSS must not exceed VmSize:\n{status}");
    assert_eq!(status_kb(&status, "VmPeak"), size, "VmPeak==VmSize (no shrink history)");
    assert_eq!(status_kb(&status, "VmHWM"), rss, "VmHWM==VmRSS");
}

#[test]
fn status_threads_matches_task_dir() {
    let emu = AndroidEmulatorBuilder::new()
        .package_name("com.example.probe")
        .build()
        .expect("build emu");
    // Count only numeric TID subdirectories (exclude "." / ".." that readdir also returns).
    let tid_dirs = emu
        .vfs()
        .list_dir("/proc/self/task")
        .expect("task dir")
        .into_iter()
        .filter(|(name, _dt)| name.parse::<u32>().is_ok())
        .count();
    let data = emu.cpu().get_data();
    let status = data.vfs.proc_status(&data.mem);
    let threads = status_kb(&status, "Threads");
    assert_eq!(threads as usize, tid_dirs, "Threads must equal task-dir TID count:\n{status}");
}

#[test]
fn status_signal_mirror_reflects_masks() {
    let mut emu = AndroidEmulatorBuilder::new().build().expect("build emu");
    let process = &mut emu.vfs_mut().process;
    process.sigmask = 0xdead_beef;
    let action = |handler| SigAction { handler, ..Default::default() };
    process.sigactions.insert(3, action(1)); // SIG_IGN
    process.sigactions.insert(16, action(0x1000));
    let data = emu.cpu().get_data();
    let status = data.vfs.proc_status(&data.mem);
    assert!(status.contains("SigBlk:\t00000000deadbeef\n"), "{status}");
    assert!(status.contains("SigIgn:\t0000000000000004\n"), "{status}");
    assert!(status.contains("SigCgt:\t0000000000008000\n"), "{status}");
}

#[test]
fn maps_shows_no_emulator_mappings() {
    let emu = AndroidEmulatorBuilder::new().build().expect("build emu");
    let data = emu.cpu().get_data();
    let guest = data.mem.format_proc_maps();
    assert!(!guest.contains("[emu:"), "guest maps must not leak internal tags:\n{guest}");
    assert!(!guest.contains("[anon]"), "guest maps must not show literal [anon]:\n{guest}");
}

#[test]
fn maps_lines_are_page_aligned_and_well_formed() {
    let emu = AndroidEmulatorBuilder::new().build().expect("build emu");
    let maps = emu.cpu().get_data().mem.format_proc_maps();
    for line in maps.lines() {
        let mut it = line.split_whitespace();
        let range = it.next().unwrap();
        let perms = it.next().unwrap();
        let off = it.next().unwrap();
        let (s, e) = range.split_once('-').expect("start-end");
        let start = u64::from_str_radix(s, 16).unwrap();
        let end = u64::from_str_radix(e, 16).unwrap();
        let offset = u64::from_str_radix(off, 16).unwrap();
        assert_eq!(start % 0x1000, 0, "start not page-aligned: {line}");
        assert_eq!(end % 0x1000, 0, "end not page-aligned: {line}");
        assert_eq!(offset % 0x1000, 0, "offset not page-aligned: {line}");
        assert!(end > start, "end must exceed start: {line}");
        assert_eq!(perms.len(), 4, "perms must be 4 chars: {line}");
        assert!(perms.ends_with('p') || perms.ends_with('s'), "bad perms: {line}");
    }
}

#[test]
fn maps_file_backed_entries_share_deterministic_inode() {
    let emu = AndroidEmulatorBuilder::new().build().expect("build emu");
    let maps = emu.cpu().get_data().mem.format_proc_maps();
    let lib = "/apex/com.android.runtime/lib64/bionic/libc.so";
    let (_maj, _min, expected_ino) = guest_file_identity(lib);
    let mut seen = 0usize;
    for line in maps.lines().filter(|l| l.ends_with(lib)) {
        // fields: range perms off dev ino name
        let mut it = line.split_whitespace();
        let dev = it.by_ref().nth(3).unwrap().to_string();
        let ino: u64 = it.next().unwrap().parse().unwrap();
        assert_ne!(dev, "00:00", "file-backed mapping must not use anon dev: {line}");
        assert_ne!(ino, 0, "file-backed mapping must not use inode 0: {line}");
        assert_eq!(ino, expected_ino, "all segments of one file share one inode: {line}");
        seen += 1;
    }
    assert!(seen >= 1, "expected at least one {lib} mapping:\n{maps}");
    // maps inode must agree with what stat() would report for the same path.
    let (maj, min, _) = guest_file_identity(lib);
    let st = emu.vfs().stat("/system/lib64/libc.so", true).expect("the link leads to the library");
    assert_eq!((st.dev, st.ino), ((maj, min), expected_ino), "stat() and maps must agree");
}

#[test]
fn maps_anonymous_entries_use_zero_dev_inode() {
    let emu = AndroidEmulatorBuilder::new().build().expect("build emu");
    let maps = emu.cpu().get_data().mem.format_proc_maps();
    // Any line whose name column is empty (unnamed anon) or a [..] pseudo-name must show 00:00 0.
    for line in maps.lines() {
        let is_file = line.split_whitespace().nth(5).is_some_and(|n| n.starts_with('/'));
        if !is_file && !line.is_empty() {
            assert!(line.contains(" 00:00 0 "), "anon mapping must be 00:00 0: {line:?}");
        }
    }
}
