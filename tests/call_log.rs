//! The call log (`src/calllog`): what a line says, and what the filter leaves out.

use runidbg_arm64_emu_tracer::backend::{BackendKind, BackendWithData};
use runidbg_arm64_emu_tracer::emulator::AndroidEmulatorBuilder;
use runidbg_arm64_emu_tracer::{CallFilter, CallLogOptions};

const LIB: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/samples/libmmkv.so");

/// Loads the sample with the log on and gives what was written.
fn log(backend: BackendKind, include: CallFilter, exclude: CallFilter) -> String {
    let name = format!("runidbg-calls-{}-{:?}.log", std::process::id(), std::thread::current().id());
    let path = std::env::temp_dir().join(name);
    let mut emu = AndroidEmulatorBuilder::new().backend(backend).build().unwrap();
    let options =
        CallLogOptions { include, exclude, output: Some(path.clone()), ..Default::default() };
    // The backends run different instruction sets, and the library asks.
    emu.vfs_mut().set_auxv(16, 0xff);
    emu.cpu_mut().get_data_mut().calls.start(options).unwrap();
    let module = emu.load_library(LIB).unwrap();
    emu.call_jni_onload(&module).unwrap();
    emu.cpu_mut().get_data_mut().calls.stop();
    let text = std::fs::read_to_string(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    text
}

fn names(list: &[&str]) -> Vec<String> {
    list.iter().map(|s| s.to_string()).collect()
}

#[test]
fn lines_give_arguments_result_and_caller_on_every_backend() {
    let text = log(BackendKind::Unicorn, CallFilter::default(), CallFilter::default());
    for line in [
        r#"[__system_property_get] (name="ro.arch", value="") → 0 @ libmmkv.so!0x85b80"#,
        r#"[FindClass] (name="com/tencent/mmkv/MMKV") → com.tencent.mmkv.MMKV @ libmmkv.so!0x36e18"#,
        r#"[GetFieldID] com.tencent.mmkv.MMKV.nativeHandle: long → 0x30000001 @ libmmkv.so!0x36f7c"#,
        r#"com.tencent.mmkv.MMKV::mmkvLogImp(1, "native-bridge.cpp", 115, "JNI_OnLoad", "#,
        "    onExit(): void = 0x7396437940 (libmmkv.so!0x37940)",
    ] {
        assert!(text.contains(line), "missing {line}\n{text}");
    }
    assert!(!text.contains("[malloc]") && !text.contains("[__cxa_atexit]"), "{text}");
    if BackendKind::compiled_names().contains("dynarmic") {
        assert_eq!(text, log(BackendKind::Dynarmic, CallFilter::default(), CallFilter::default()));
    }
}

#[test]
fn filters_by_library_and_function() {
    let only = |f: CallFilter| log(BackendKind::Unicorn, f, CallFilter::default());
    let lib = |names: Vec<String>| CallFilter { libname: names, ..Default::default() };
    assert_eq!(log(BackendKind::Unicorn, CallFilter::default(), lib(names(&["libmmkv.so"]))), "");
    assert_eq!(only(lib(names(&["libother.so"]))), "");
    assert!(only(lib(names(&["libmm*"]))).contains("[FindClass]"));
    // Naming a quiet function brings it back.
    let text = only(CallFilter { functions: names(&["__cxa_atexit"]), ..Default::default() });
    assert!(!text.is_empty() && text.lines().all(|l| l.starts_with("[__cxa_atexit]")), "{text}");
}
