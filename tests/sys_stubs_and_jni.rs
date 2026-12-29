//! Tests for synthetic in-memory system-library stub ELF64 images (`/proc/self/maps` -> `Ehdr`
//! -> `PT_DYNAMIC` -> `DT_GNU_HASH` / `DT_HASH` -> callable HLE thunks) and `RegisterNatives`
//! normalization / re-registration / JNI tracing.

use goblin::elf::Elf;
use runidbg_arm64_emu_tracer::backend::{BackendWithData, CpuBackend};
use runidbg_arm64_emu_tracer::emulator::{AndroidEmulator, AndroidEmulatorBuilder};
use runidbg_arm64_emu_tracer::good64::assemble;
use runidbg_arm64_emu_tracer::loader::sys_stubs::{gnu_hash, system_files, sysv_hash};
use runidbg_arm64_emu_tracer::memory::{read_guest_cstr, read_guest_u64};

use runidbg_arm64_emu_tracer::loader::HleBuiltin;
use runidbg_arm64_emu_tracer::memory::{MemoryManager, PAGE_SIZE};
use unicorn_engine::unicorn_const::Prot;

/// Manually resolves a symbol from an in-memory ELF64 image at `base_addr` using the exact
/// anti-`dlsym` algorithm Android packers use: `Ehdr` -> `PT_DYNAMIC` -> `DT_GNU_HASH` ->
/// bloom filter -> bucket -> hash chain -> `DT_SYMTAB` + `DT_STRTAB`.
fn resolve_via_in_memory_gnu_hash(
    cpu: &impl CpuBackend,
    base_addr: u64,
    target_sym: &str,
) -> Option<u64> {
    let read_u16 = |addr: u64| -> u16 {
        let mut b = [0u8; 2];
        cpu.mem_read(addr, &mut b).unwrap();
        u16::from_le_bytes(b)
    };
    let read_u32 = |addr: u64| -> u32 {
        let mut b = [0u8; 4];
        cpu.mem_read(addr, &mut b).unwrap();
        u32::from_le_bytes(b)
    };
    let read_u64 = |addr: u64| -> u64 {
        let mut b = [0u8; 8];
        cpu.mem_read(addr, &mut b).unwrap();
        u64::from_le_bytes(b)
    };
    let read_cstr = |addr: u64| -> String {
        let mut out = Vec::new();
        let mut cur = addr;
        loop {
            let mut b = [0u8; 1];
            cpu.mem_read(cur, &mut b).unwrap();
            if b[0] == 0 {
                break;
            }
            out.push(b[0]);
            cur += 1;
        }
        String::from_utf8(out).unwrap()
    };

    // 1. Validate ELF64 magic
    let mut magic = [0u8; 4];
    cpu.mem_read(base_addr, &mut magic).ok()?;
    assert_eq!(&magic, b"\x7fELF");

    let e_phoff = read_u64(base_addr + 0x20);
    let e_phentsize = u64::from(read_u16(base_addr + 0x36));
    let e_phnum = u64::from(read_u16(base_addr + 0x38));

    // 2. Locate PT_DYNAMIC (p_type == 2)
    let mut dyn_va = 0u64;
    for i in 0..e_phnum {
        let ph = base_addr + e_phoff + i * e_phentsize;
        if read_u32(ph) == 2 {
            let p_vaddr = read_u64(ph + 16);
            dyn_va = if p_vaddr < base_addr {
                base_addr + p_vaddr
            } else {
                p_vaddr
            };
            break;
        }
    }
    assert_ne!(dyn_va, 0, "PT_DYNAMIC not found");

    // 3. Parse DT_STRTAB, DT_SYMTAB, DT_GNU_HASH
    let mut strtab = 0u64;
    let mut symtab = 0u64;
    let mut gnuhash = 0u64;
    let mut off = 0u64;
    loop {
        let tag = read_u64(dyn_va + off);
        let val = read_u64(dyn_va + off + 8);
        off += 16;
        match tag {
            0 => break,
            5 => strtab = if val < base_addr { base_addr + val } else { val },
            6 => symtab = if val < base_addr { base_addr + val } else { val },
            0x6fff_fef5 => gnuhash = if val < base_addr { base_addr + val } else { val },
            _ => {}
        }
    }
    assert!(strtab != 0 && symtab != 0 && gnuhash != 0);

    // 4. Walk DT_GNU_HASH
    let nbuckets = read_u32(gnuhash);
    let symoffset = read_u32(gnuhash + 4);
    let bloom_size = read_u32(gnuhash + 8);
    let bloom_shift = read_u32(gnuhash + 12);

    let h = gnu_hash(target_sym.as_bytes());
    let bloom_base = gnuhash + 16;
    let word = read_u64(bloom_base + u64::from((h / 64) % bloom_size) * 8);
    let mask = (1u64 << (h & 63)) | (1u64 << ((h >> bloom_shift) & 63));
    if (word & mask) != mask {
        return None;
    }

    let buckets_base = bloom_base + u64::from(bloom_size) * 8;
    let chains_base = buckets_base + u64::from(nbuckets) * 4;
    let mut sym_idx = read_u32(buckets_base + u64::from(h % nbuckets) * 4);
    if sym_idx < symoffset {
        return None;
    }

    loop {
        let chain_val = read_u32(chains_base + u64::from(sym_idx - symoffset) * 4);
        if (chain_val | 1) == (h | 1) {
            let sym_addr = symtab + u64::from(sym_idx) * 24;
            let st_name = u64::from(read_u32(sym_addr));
            let name = read_cstr(strtab + st_name);
            if name == target_sym {
                let st_value = read_u64(sym_addr + 8);
                return Some(base_addr + st_value);
            }
        }
        if (chain_val & 1) != 0 {
            break;
        }
        sym_idx += 1;
    }
    None
}

/// Also resolves via SysV `DT_HASH` to verify both hash tables are spec-compliant.
fn resolve_via_in_memory_sysv_hash(
    cpu: &impl CpuBackend,
    base_addr: u64,
    target_sym: &str,
) -> Option<u64> {
    let read_u32 = |addr: u64| -> u32 {
        let mut b = [0u8; 4];
        cpu.mem_read(addr, &mut b).unwrap();
        u32::from_le_bytes(b)
    };
    let read_u64 = |addr: u64| -> u64 {
        let mut b = [0u8; 8];
        cpu.mem_read(addr, &mut b).unwrap();
        u64::from_le_bytes(b)
    };
    let read_cstr = |addr: u64| -> String {
        let mut out = Vec::new();
        let mut cur = addr;
        loop {
            let mut b = [0u8; 1];
            cpu.mem_read(cur, &mut b).unwrap();
            if b[0] == 0 {
                break;
            }
            out.push(b[0]);
            cur += 1;
        }
        String::from_utf8(out).unwrap()
    };

    let e_phoff = read_u64(base_addr + 0x20);
    let mut dyn_va = 0u64;
    for i in 0..u64::from(read_u32(base_addr + 0x38) as u16) {
        let ph = base_addr + e_phoff + i * 56;
        if read_u32(ph) == 2 {
            dyn_va = base_addr + read_u64(ph + 16);
            break;
        }
    }
    let (mut strtab, mut symtab, mut hash) = (0u64, 0u64, 0u64);
    let mut off = 0u64;
    loop {
        let tag = read_u64(dyn_va + off);
        let val = read_u64(dyn_va + off + 8);
        off += 16;
        match tag {
            0 => break,
            4 => hash = base_addr + val,
            5 => strtab = base_addr + val,
            6 => symtab = base_addr + val,
            _ => {}
        }
    }
    let nbucket = read_u32(hash);
    let buckets = hash + 8;
    let chains = buckets + u64::from(nbucket) * 4;
    let mut idx = read_u32(buckets + u64::from(sysv_hash(target_sym.as_bytes()) % nbucket) * 4);
    while idx != 0 {
        let sym_addr = symtab + u64::from(idx) * 24;
        let name = read_cstr(strtab + u64::from(read_u32(sym_addr)));
        if name == target_sym {
            return Some(base_addr + read_u64(sym_addr + 8));
        }
        idx = read_u32(chains + u64::from(idx) * 4);
    }
    None
}

const LIBC: &str = "/apex/com.android.runtime/lib64/bionic/libc.so";
const LIBDL: &str = "/apex/com.android.runtime/lib64/bionic/libdl.so";
const ANDROID_RUNTIME: &str = "/system/lib64/libandroid_runtime.so";
const LIBSELINUX: &str = "/system/lib64/libselinux.so";

/// Libraries get memory when a guest touches them; these tests read them from outside.
fn touch_libraries(emu: &mut AndroidEmulator) -> String {
    let maps = emu.cpu().get_data().mem.format_proc_maps();
    let libraries = |l: &&str| l.contains("/lib64/") || l.contains("/bin/") || l.ends_with("[vdso]");
    for line in maps.lines().filter(libraries) {
        let (start, end) = line.split_whitespace().next().unwrap().split_once('-').unwrap();
        let hex = |s: &str| u64::from_str_radix(s, 16).unwrap();
        emu.touch(hex(start), hex(end) - hex(start));
    }
    maps
}

fn find_maps_base(maps: &str, needle: &str) -> u64 {
    let line = maps
        .lines()
        .find(|l| l.ends_with(needle) && l.contains(" 00000000 "))
        .unwrap_or_else(|| panic!("expected `{needle}` in /proc/self/maps:\n{maps}"));
    let start_hex = line.split('-').next().unwrap();
    u64::from_str_radix(start_hex, 16).unwrap()
}

#[test]
fn stub_system_elfs_present_in_proc_maps_vfs_goblin_and_callable_via_dt_gnu_hash() {
    let mut emu = AndroidEmulatorBuilder::new()
        .build()
        .expect("build emulator");

    let maps = touch_libraries(&mut emu);
    for lib in [
        "/apex/com.android.runtime/bin/linker64",
        "/apex/com.android.runtime/lib64/bionic/libc.so",
        "/apex/com.android.runtime/lib64/bionic/libdl.so",
        "/apex/com.android.runtime/lib64/bionic/libm.so",
        "/system/lib64/liblog.so",
        "/system/lib64/libz.so",
        "/system/lib64/libandroid.so",
        "/system/lib64/libc++.so",
        ANDROID_RUNTIME,
        LIBSELINUX,
    ] {
        let base = find_maps_base(&maps, lib);
        // The file exists and parses cleanly with `goblin::elf::Elf::parse`
        let vfs_bytes = system_files(None)
            .iter()
            .find(|f| f.path == lib)
            .and_then(|f| f.content)
            .unwrap_or_else(|| panic!("expected a file `{lib}`"));
        let parsed = Elf::parse(vfs_bytes)
            .unwrap_or_else(|e| panic!("goblin failed to parse synthetic stub `{lib}`: {e}"));
        assert!(parsed.is_64 && parsed.is_lib);
        assert!(!parsed.dynsyms.is_empty());

        // Tables and code in memory are those of the file, at the offsets maps gives.
        for line in maps.lines().filter(|l| l.ends_with(lib) && !l.contains("rw-p")) {
            let mut fields = line.split_whitespace();
            let (start, end) = fields.next().unwrap().split_once('-').unwrap();
            let (perms, offset) = (fields.next().unwrap(), fields.next().unwrap());
            let hex = |s: &str| u64::from_str_radix(s, 16).unwrap();
            assert_eq!(hex(start) - base, hex(offset));
            let relro = perms == "r--p" && hex(offset) != 0;
            if !relro {
                let mut bytes = vec![0u8; (hex(end) - hex(start)) as usize];
                emu.cpu().mem_read(hex(start), &mut bytes).unwrap();
                let from = hex(offset) as usize;
                assert_eq!(bytes, vfs_bytes[from..from + bytes.len()], "{line}");
            }
        }
    }

    // 1. Resolve `liblog.so` -> `__android_log_print` via DT_GNU_HASH & DT_HASH and CALL it!
    let liblog_base = find_maps_base(&maps, "/system/lib64/liblog.so");
    let log_print_gnu = resolve_via_in_memory_gnu_hash(emu.cpu(), liblog_base, "__android_log_print")
        .expect("__android_log_print must resolve via DT_GNU_HASH");
    let log_print_sysv =
        resolve_via_in_memory_sysv_hash(emu.cpu(), liblog_base, "__android_log_print")
            .expect("__android_log_print must resolve via DT_HASH");
    assert_eq!(log_print_gnu, log_print_sysv);
    assert!(
        resolve_via_in_memory_gnu_hash(emu.cpu(), liblog_base, "__nonexistent_sym_xyz").is_none()
    );

    let tag_ptr = emu.cpu_mut().get_data_mut().mem.alloc_heap(16).unwrap();
    let msg_ptr = emu.cpu_mut().get_data_mut().mem.alloc_heap(32).unwrap();
    emu.cpu_mut().mem_write(tag_ptr, b"StubTest\0").unwrap();
    emu.cpu_mut().mem_write(msg_ptr, b"hello_from_gnu_hash\0").unwrap();
    let written = emu
        .call_address(log_print_gnu, &[4, tag_ptr, msg_ptr])
        .expect("calling resolved __android_log_print thunk must succeed");
    assert_eq!(written, "hello_from_gnu_hash".len() as u64);

    // 2. Resolve `libc.so` -> `mprotect` and `strlen` via DT_GNU_HASH and CALL BOTH!
    let libc_base = find_maps_base(&maps, LIBC);
    let mprotect_fn = resolve_via_in_memory_gnu_hash(emu.cpu(), libc_base, "mprotect")
        .expect("libc!mprotect must resolve via DT_GNU_HASH");
    let strlen_fn = resolve_via_in_memory_gnu_hash(emu.cpu(), libc_base, "strlen")
        .expect("libc!strlen must resolve via DT_GNU_HASH");

    // `strlen` / `__android_log_print` are no system call stubs: ordinary code, `strlen` a tail
    // call inside libc, `__android_log_print` one through the GOT, as between libraries.
    for (name, f, last) in [
        ("strlen", strlen_fn, 0x1400_0000),
        ("__android_log_print", log_print_gnu, 0xD61F_0220),
    ] {
        let mut body = [0u8; 20];
        emu.cpu().mem_read(f, &mut body).unwrap();
        let w = |i: usize| u32::from_le_bytes(body[i * 4..i * 4 + 4].try_into().unwrap());
        assert_eq!(w(0), 0xD503_245F, "{name}: bti c");
        let mask = if last == 0x1400_0000 { 0xFC00_0000 } else { u32::MAX };
        assert_eq!(w(4) & mask, last, "{name}: tail call");
    }
    // `mprotect` IS a bionic direct-syscall stub (SYS_mprotect == 226): byte-for-byte the real
    // gensyscalls arm64 wrapper `mov x8,#226; svc #0; cmn x0,#4096; cneg x0,x0,hi;
    // b.hi __set_errno_internal; ret`, with no inline-hook veneer and no PC-relative data.
    {
        let mut body = [0u8; 24];
        emu.cpu().mem_read(mprotect_fn, &mut body).unwrap();
        let w = |i: usize| u32::from_le_bytes(body[i * 4..i * 4 + 4].try_into().unwrap());
        assert_eq!(w(0), 0xD280_0008 | (226 << 5), "mprotect: mov x8, #226");
        assert_eq!(w(1), 0xD400_0001, "mprotect: svc #0");
        assert_eq!(w(2), 0xB140_041F, "mprotect: cmn x0, #(MAX_ERRNO+1)");
        assert_eq!(w(3), 0xDA80_9400, "mprotect: cneg x0, x0, hi");
        assert_eq!(w(4) & 0xFF00_001F, 0x5400_0008, "mprotect: b.hi __set_errno_internal");
        assert_eq!(w(5), 0xD65F_03C0, "mprotect: ret");
    }

    let slen = emu.call_address(strlen_fn, &[msg_ptr]).unwrap();
    assert_eq!(slen, "hello_from_gnu_hash".len() as u64);

    // Map a test page RO, call resolved libc!mprotect(RW), verify permissions updated to RW
    let test_page = 0x4140_0000u64;
    {
        let mut mem = std::mem::replace(
            &mut emu.cpu_mut().get_data_mut().mem,
            MemoryManager::new(0, 0),
        );
        mem.map_labeled(emu.cpu_mut(), test_page, PAGE_SIZE, Prot::READ, "[anon:ro]", 0)
            .unwrap();
        emu.cpu_mut().get_data_mut().mem = mem;
    }
    let mp_rc = emu
        .call_address(mprotect_fn, &[test_page, PAGE_SIZE, 3])
        .expect("calling resolved libc!mprotect must succeed");
    assert_eq!(mp_rc, 0);
    assert_eq!(
        emu.cpu().get_data().mem.page_perms(test_page),
        Some(Prot::READ | Prot::WRITE)
    );

    // 3. Resolve `libdl.so` -> `dlopen`/`dlsym` via DT_GNU_HASH and verify dlopen("libc.so") + dlsym("environ") fallback
    let libdl_base = find_maps_base(&maps, LIBDL);
    let dlopen_fn = resolve_via_in_memory_gnu_hash(emu.cpu(), libdl_base, "dlopen").unwrap();
    let dlsym_fn = resolve_via_in_memory_gnu_hash(emu.cpu(), libdl_base, "dlsym").unwrap();

    let name_buf = emu.cpu_mut().get_data_mut().mem.alloc_heap(32).unwrap();
    let sym_buf = emu.cpu_mut().get_data_mut().mem.alloc_heap(32).unwrap();
    emu.cpu_mut().mem_write(name_buf, b"libc.so\0").unwrap();
    emu.cpu_mut().mem_write(sym_buf, b"mprotect\0").unwrap();
    let h_libc = emu.call_address(dlopen_fn, &[name_buf, 1]).unwrap();
    assert_ne!(h_libc, 0);
    let resolved_via_dlsym = emu.call_address(dlsym_fn, &[h_libc, sym_buf]).unwrap();
    assert_eq!(
        resolved_via_dlsym, mprotect_fn,
        "dlsym(dlopen(\"libc.so\"), \"mprotect\") should return the stub ELF thunk"
    );

    // Builtin data symbol fallback (`environ`) still works through the libc.so stub handle!
    emu.cpu_mut().mem_write(sym_buf, b"environ\0").unwrap();
    let environ_ptr = emu.call_address(dlsym_fn, &[h_libc, sym_buf]).unwrap();
    assert_ne!(environ_ptr, 0, "dlsym(libc, \"environ\") data symbol fallback must work");
}

#[test]
fn register_natives_normalizes_descriptor_class_names_and_overwrites_reregistrations() {
    let mut emu = AndroidEmulatorBuilder::new()
        .build()
        .expect("build emulator");

    let code_page = 0x4150_0000u64;
    let data_page = 0x4151_0000u64;
    {
        let mut mem = std::mem::replace(
            &mut emu.cpu_mut().get_data_mut().mem,
            MemoryManager::new(0, 0),
        );
        mem.map_labeled(
            emu.cpu_mut(),
            code_page,
            PAGE_SIZE,
            Prot::READ | Prot::EXEC,
            "[anon:jni_test]",
            0,
        )
        .unwrap();
        mem.map_labeled(
            emu.cpu_mut(),
            data_page,
            PAGE_SIZE,
            Prot::READ | Prot::WRITE,
            "[anon:jni_data]",
            0,
        )
        .unwrap();
        emu.cpu_mut().get_data_mut().mem = mem;
    }

    // Two distinct native implementations for `interface5`: v1 returns 0x11, v2 returns 0x22
    let fn_v1 = code_page;
    let fn_v2 = code_page + 0x20;
    emu.cpu_mut()
        .mem_write(fn_v1, &assemble("mov x0, #0x11\nret", fn_v1).unwrap())
        .unwrap();
    emu.cpu_mut()
        .mem_write(fn_v2, &assemble("mov x0, #0x22\nret", fn_v2).unwrap())
        .unwrap();

    // FindClass with JNI descriptor form `"Lcom/stub/StubApp;"` -> must normalize to `"com/stub/StubApp"`
    let cls_ref = emu
        .jni_mut()
        .objects
        .find_or_create_class("Lcom/stub/StubApp;");
    assert_eq!(
        emu.jni().objects.object_class_name(cls_ref),
        Some("com/stub/StubApp")
    );

    // Prepare JNINativeMethod { const char* name; const char* sig; void* fnPtr; } (24 bytes)
    let name_ptr = data_page;
    let sig_ptr = data_page + 0x40;
    let tbl_ptr = data_page + 0x100;
    emu.cpu_mut().mem_write(name_ptr, b"interface5\0").unwrap();
    emu.cpu_mut()
        .mem_write(sig_ptr, b"(Landroid/app/Application;)V\0")
        .unwrap();

    let mut entry = [0u8; 24];
    entry[0..8].copy_from_slice(&name_ptr.to_le_bytes());
    entry[8..16].copy_from_slice(&sig_ptr.to_le_bytes());
    entry[16..24].copy_from_slice(&fn_v1.to_le_bytes());
    emu.cpu_mut().mem_write(tbl_ptr, &entry).unwrap();

    // Read JNIEnv->RegisterNatives function pointer from JNIEnv vtable slot 215
    let env_ptr = emu.jni().jni_env_ptr();
    let mut vtable_bytes = [0u8; 8];
    emu.cpu().mem_read(env_ptr, &mut vtable_bytes).unwrap();
    let vtable = u64::from_le_bytes(vtable_bytes);
    let mut rn_bytes = [0u8; 8];
    emu.cpu().mem_read(vtable + 215 * 8, &mut rn_bytes).unwrap();
    let register_natives_fn = u64::from_le_bytes(rn_bytes);

    // 1st registration -> fn_v1
    let rc1 = emu
        .call_address(register_natives_fn, &[env_ptr, cls_ref.0, tbl_ptr, 1])
        .unwrap();
    assert_eq!(rc1, 0);
    assert_eq!(emu.jni().registered_natives.len(), 1);
    assert_eq!(
        emu.call_registered_native("com.stub.StubApp", "interface5", &[])
            .unwrap(),
        0x11
    );

    // 2nd registration (re-register same class/name/sig -> fn_v2): must overwrite, NOT shadow!
    entry[16..24].copy_from_slice(&fn_v2.to_le_bytes());
    emu.cpu_mut().mem_write(tbl_ptr, &entry).unwrap();
    let rc2 = emu
        .call_address(register_natives_fn, &[env_ptr, cls_ref.0, tbl_ptr, 1])
        .unwrap();
    assert_eq!(rc2, 0);
    assert_eq!(
        emu.jni().registered_natives.len(),
        1,
        "re-registration must update in place without duplicates"
    );
    assert_eq!(
        emu.call_registered_native("com/stub/StubApp", "interface5", &[])
            .unwrap(),
        0x22
    );

    // Also verify `HleBuiltin::from_symbol` covers newly added liblog symbols
    assert!(HleBuiltin::from_symbol("__android_log_vprint").is_some());
    assert!(HleBuiltin::from_symbol("__android_log_buf_print").is_some());
}

#[cfg(feature = "js")]
#[test]
fn js_reentrant_native_from_jni_aapcs_fp_stack_direct_buffer_and_exceptions() {
    use runidbg_arm64_emu_tracer::script::JsRunner;

    let script = r#"
const emu = Emu.create({ packageName: "com.example.reentry" });

// 1. Allocate executable page for test ARM64 routines:
//    - nativeB (code+0x00): clobbers x19 = 999, returns x0 + 7
//      movz x19, #999   (0xd2807cf3)
//      add  x0, x0, #7  (0x91001c00)
//      ret              (0xd65f03c0)
//    - nativeA (code+0x20): saves fp/lr/x19, sets x19 = 100, invokes JNIEnv->CallStaticIntMethod(env, cls, mid, 16)
//      (slot 129 -> vtable + 129*8 = 0x408), then returns x19 + x0 (= 100 + (16 + 7) = 123).
//      stp  x29, x30, [sp, #-32]! (0xa9be7bfd)
//      str  x19, [sp, #16]        (0xf9000bf3)
//      movz x19, #100             (0xd2800c93)
//      ldr  x8, [x0]              (0xf9400008) // vtable
//      ldr  x8, [x8, #0x408]      (0xf9420508) // slot 129: CallStaticIntMethod
//      movz x3, #16               (0xd2800203) // arg0 = 16
//      blr  x8                    (0xd63f0100)
//      add  x0, x0, x19           (0x8b130000)
//      ldr  x19, [sp, #16]        (0xf9400bf3)
//      ldp  x29, x30, [sp], #32   (0xa8c27bfd)
//      ret                        (0xd65f03c0)
//    - fpAddDouble (code+0x60): fadd d0, d0, d1 (0x1e612800); ret (0xd65f03c0)
//    - stackArgAdd (code+0x70): ldr x9, [sp] (0xf94003e9); add x0, x7, x9 (0x8b0900e0); ret (0xd65f03c0)
const code = emu.mem.alloc(0x1000);
emu.mem.protect(code, 0x1000, "rwx");
function writeInsns(addr, words) {
  const buf = new Uint8Array(words.length * 4);
  const dv = new DataView(buf.buffer);
  for (let i = 0; i < words.length; i++) dv.setUint32(i * 4, words[i], true);
  emu.mem.writeBytes(addr, buf);
}
const nativeB = code + 0x00;
writeInsns(nativeB, [0xd2807cf3, 0x91001c00, 0xd65f03c0]);
const nativeA = code + 0x20;
writeInsns(nativeA, [
  0xa9be7bfd, 0xf9000bf3, 0xd2800c93,
  0xf9400008, 0xf9420508, 0xd2800203, 0xd63f0100,
  0x8b130000, 0xf9400bf3, 0xa8c27bfd, 0xd65f03c0,
]);
const fpAddDouble = code + 0x60;
writeInsns(fpAddDouble, [0x1e612800, 0xd65f03c0]);
const stackArgAdd = code + 0x70;
writeInsns(stackArgAdd, [0xf94003e9, 0x8b0900e0, 0xd65f03c0]);

// Obtain envPtr, clsRef, and GetStaticMethodID(cls, "bounce", "(I)I")
const envPtr = emu.jni.envPtr;
const vtable = Number(emu.mem.readU64(envPtr));
const getStaticMid = Number(emu.mem.readU64(vtable + 113 * 8));
const clsRef = emu.jni.findClass("com/example/Reentry");
const namePtr = emu.mem.alloc(32);
const sigPtr = emu.mem.alloc(32);
emu.mem.writeCString(namePtr, "bounce");
emu.mem.writeCString(sigPtr, "(I)I");
const mid = emu.call(getStaticMid, envPtr, clsRef, namePtr, sigPtr);

let nestedHits = 0;
emu.jni.onUnhandled((info) => {
  if (info.name === "bounce") {
    nestedHits++;
    // TRUE reentrant emu.call() from inside JNI callback!
    return emu.call(nativeB, info.args[0]);
  }
  return 0;
});

const rReentry = emu.call(nativeA, envPtr, clsRef, mid);
if (rReentry !== 123 || nestedHits !== 1) {
  throw new Error("reentry failed: r=" + rReentry + " nestedHits=" + nestedHits);
}

// 2. Full AAPCS64 double args + return via callAapcs
function f64Bits(v) {
  const dv = new DataView(new ArrayBuffer(8));
  dv.setFloat64(0, v, true);
  return (BigInt(dv.getUint32(4, true)) << 32n) | BigInt(dv.getUint32(0, true));
}
function bitsToF64(str) {
  const bi = BigInt(str);
  const dv = new DataView(new ArrayBuffer(8));
  dv.setUint32(0, Number(bi & 0xffffffffn), true);
  dv.setUint32(4, Number((bi >> 32n) & 0xffffffffn), true);
  return dv.getFloat64(0, true);
}
const fpRes = emu.callAapcs(fpAddDouble, [], [f64Bits(1.5), f64Bits(2.25)], []);
const sum = bitsToF64(fpRes.d0);
if (Math.abs(sum - 3.75) > 1e-9) {
  throw new Error("callAapcs double failed: " + sum);
}

// 3. >8 stack arguments via callAapcs
const stkRes = emu.callAapcs(stackArgAdd, [0, 0, 0, 0, 0, 0, 0, 40], [], [2]);
if (Number(BigInt(stkRes.x0)) !== 42) {
  throw new Error("callAapcs stack arg failed: " + stkRes.x0);
}

// 4. short[] / float[] / double[] + DirectByteBuffer + ThrowNew/getException/clearException
const sRef = emu.jni.newShortArray([-5, 1234]);
const sOut = Array.from(emu.jni.getShorts(sRef));
if (sOut[0] !== -5 || sOut[1] !== 1234) throw new Error("shorts mismatch");

const fRef = emu.jni.newFloatArray([1.25, -3.5]);
const fOut = Array.from(emu.jni.getFloats(fRef));
if (Math.abs(fOut[0] - 1.25) > 1e-6 || Math.abs(fOut[1] + 3.5) > 1e-6) throw new Error("floats mismatch");

const dRef = emu.jni.newDoubleArray([3.1415926535]);
const dOut = Array.from(emu.jni.getDoubles(dRef));
if (Math.abs(dOut[0] - 3.1415926535) > 1e-9) throw new Error("doubles mismatch");

const dbMem = emu.mem.alloc(16);
emu.mem.writeBytes(dbMem, new Uint8Array([1, 2, 3, 4]));
const dbRef = emu.jni.newDirectByteBuffer(dbMem, 4);
const dbInfo = emu.jni.getDirectBuffer(dbRef);
if (!dbInfo || dbInfo.addr !== dbMem || dbInfo.capacity !== 4) throw new Error("directBuffer mismatch");

if (emu.jni.getException() !== null) throw new Error("expected null exception");
emu.jni.throwNew("Ljava/io/IOException;", "disk full");
const exc = emu.jni.getException();
if (!exc || exc.className !== "java/io/IOException" || exc.message !== "disk full") {
  throw new Error("exception mismatch: " + JSON.stringify(exc));
}
emu.jni.clearException();
if (emu.jni.getException() !== null) throw new Error("clearException failed");
"ok";
"#;

    JsRunner::run_source(script).unwrap();
}

/// A libc function bionic generates as a direct arm64 syscall stub (`getuid`, `__NR` 174) is
/// emitted byte-for-byte as the real gensyscalls wrapper, resolves via DT_GNU_HASH + DT_HASH, and
/// is callable: its in-image `svc #0` is dispatched to the function's HLE slot (identical result
/// to the dispatcher body). A non-syscall C wrapper (`open`) keeps the dispatcher body.
#[test]
fn syscall_wrapper_body_bytes_and_svc0_hle_dispatch() {
    let mut emu = AndroidEmulatorBuilder::new().build().expect("build emulator");
    let maps = touch_libraries(&mut emu);
    let libc_base = find_maps_base(&maps, LIBC);

    let getuid_fn = resolve_via_in_memory_gnu_hash(emu.cpu(), libc_base, "getuid")
        .expect("libc!getuid via DT_GNU_HASH");
    assert_eq!(
        getuid_fn,
        resolve_via_in_memory_sysv_hash(emu.cpu(), libc_base, "getuid").unwrap(),
        "DT_GNU_HASH and DT_HASH must agree for getuid"
    );

    // Exact bionic arm64 gensyscalls body: mov x8,#174; svc #0; cmn x0,#4096; cneg x0,x0,hi;
    // b.hi __set_errno_internal; ret.
    let mut body = [0u8; 24];
    emu.cpu().mem_read(getuid_fn, &mut body).unwrap();
    let w = |i: usize| u32::from_le_bytes(body[i * 4..i * 4 + 4].try_into().unwrap());
    assert_eq!(w(0), 0xD280_0008 | (174 << 5), "getuid: mov x8, #174");
    assert_eq!(w(1), 0xD400_0001, "getuid: svc #0");
    assert_eq!(w(2), 0xB140_041F, "getuid: cmn x0, #(MAX_ERRNO+1)");
    assert_eq!(w(3), 0xDA80_9400, "getuid: cneg x0, x0, hi");
    assert_eq!(w(4) & 0xFF00_001F, 0x5400_0008, "getuid: b.hi __set_errno_internal");
    assert_eq!(w(5), 0xD65F_03C0, "getuid: ret");

    // The b.hi target (__set_errno_internal) is inside the image and begins with its errno store.
    let imm19 = (w(4) >> 5) & 0x7FFFF;
    let set_errno = getuid_fn + 16 + u64::from(imm19) * 4;
    let mut first = [0u8; 4];
    emu.cpu().mem_read(set_errno, &mut first).unwrap();
    assert_eq!(u32::from_le_bytes(first), 0xD53B_D041, "errno is found through mrs x1, tpidr_el0");

    // Callable: the in-image `svc #0` dispatches to the HLE slot, returning the emulated uid.
    let uid = emu.call_address(getuid_fn, &[]).expect("call resolved getuid wrapper");
    assert_eq!(uid, u64::from(emu.vfs().uid), "getuid wrapper must return emulated uid via HLE");

    // `open` is a C wrapper (-> __openat), not a generated stub.
    let open_fn = resolve_via_in_memory_gnu_hash(emu.cpu(), libc_base, "open")
        .expect("libc!open via DT_GNU_HASH");
    let mut first = [0u8; 4];
    emu.cpu().mem_read(open_fn, &mut first).unwrap();
    assert_eq!(u32::from_le_bytes(first), 0xD503_245F, "open: bti c");
}

/// A copied/relocated syscall-wrapper prologue (its `svc #0` is NOT a registered stub address)
/// executes as a real Linux syscall through the normal dispatcher — faithful to a real device,
/// where a packer that copies a libc prologue elsewhere still issues the underlying syscall.
#[test]
fn copied_syscall_wrapper_runs_as_real_syscall() {
    let mut emu = AndroidEmulatorBuilder::new().build().expect("build emulator");
    let maps = touch_libraries(&mut emu);
    let libc_base = find_maps_base(&maps, LIBC);
    let mprotect_fn = resolve_via_in_memory_gnu_hash(emu.cpu(), libc_base, "mprotect").unwrap();

    // Copy mprotect's 24-byte wrapper body verbatim to a fresh RWX page outside the stub range.
    let mut wrapper = [0u8; 24];
    emu.cpu().mem_read(mprotect_fn, &mut wrapper).unwrap();
    let copied_page = 0x4160_0000u64;
    let ro_page = 0x4170_0000u64;
    {
        let mut mem = std::mem::replace(
            &mut emu.cpu_mut().get_data_mut().mem,
            MemoryManager::new(0, 0),
        );
        mem.map_labeled(
            emu.cpu_mut(),
            copied_page,
            PAGE_SIZE,
            Prot::READ | Prot::WRITE | Prot::EXEC,
            "[anon:copied]",
            0,
        )
        .unwrap();
        mem.map_labeled(emu.cpu_mut(), ro_page, PAGE_SIZE, Prot::READ, "[anon:ro]", 0)
            .unwrap();
        emu.cpu_mut().get_data_mut().mem = mem;
    }
    emu.cpu_mut().mem_write(copied_page, &wrapper).unwrap();
    let _ = emu.cpu_mut().flush_cache(copied_page, copied_page + PAGE_SIZE);

    // The copied `svc #0` is not a registered stub address -> real SYS_mprotect dispatch.
    let rc = emu
        .call_address(copied_page, &[ro_page, PAGE_SIZE, 3])
        .expect("copied mprotect wrapper must run as a real syscall");
    assert_eq!(rc, 0);
    assert_eq!(
        emu.cpu().get_data().mem.page_perms(ro_page),
        Some(Prot::READ | Prot::WRITE),
        "copied wrapper's svc #0 must execute the real mprotect syscall"
    );
}

/// `libart.so` is mapped in every app process, but an app cannot open it by name: packers read its
/// ELF tables in memory. `art::OatHeader::kOatVersion` is there when the device profile pins a
/// verified value (Pixel 8 Pro, AP2A.240805.005 == android-14.0.0_r55 -> "241").
#[test]
fn libart_is_mapped_but_not_in_the_apps_namespace() {
    use runidbg_arm64_emu_tracer::os::DeviceProfile;
    const KSYM: &str = "_ZN3art9OatHeader11kOatVersionE";
    const LIBART: &str = "/apex/com.android.art/lib64/libart.so";

    let mut emu = AndroidEmulatorBuilder::new()
        .device_profile(DeviceProfile::pixel_8_pro())
        .build()
        .expect("build emulator");
    let maps = touch_libraries(&mut emu);
    let version = resolve_via_in_memory_gnu_hash(emu.cpu(), find_maps_base(&maps, LIBART), KSYM)
        .expect("kOatVersion via DT_GNU_HASH");
    let mut oat = [0u8; 4];
    emu.cpu().mem_read(version, &mut oat).unwrap();
    assert_eq!(&oat, b"241\0");

    for (name, error) in [
        ("libart.so", "dlopen failed: library \"libart.so\" not found".to_string()),
        (LIBART, format!("dlopen failed: library \"{LIBART}\" needed or dlopened by")),
        ("libandroid_runtime.so", "dlopen failed: library \"libandroid_runtime.so\" not found".to_string()),
        ("libselinux.so", "dlopen failed: library \"libselinux.so\" not found".to_string()),
    ] {
        let name = cstr(&mut emu, name);
        assert_eq!(call(&mut emu, LIBDL, "dlopen", &[name, 1]), 0);
        let message = call(&mut emu, LIBDL, "dlerror", &[]);
        let message = read_guest_cstr(emu.cpu(), message, 512);
        assert!(message.starts_with(&error), "{message}");
    }

    let mut emu = AndroidEmulatorBuilder::new().build().expect("build emulator");
    let maps = touch_libraries(&mut emu);
    let base = find_maps_base(&maps, LIBART);
    assert_eq!(resolve_via_in_memory_gnu_hash(emu.cpu(), base, KSYM), None, "not guessed");
}

fn cstr(emu: &mut AndroidEmulator, s: &str) -> u64 {
    let at = emu.cpu_mut().get_data_mut().mem.alloc_heap(s.len() as u64 + 1).unwrap();
    emu.cpu_mut().mem_write(at, &[s.as_bytes(), &[0]].concat()).unwrap();
    at
}

/// Calls `name` at the address the ELF tables of `lib` in memory give.
fn call(emu: &mut AndroidEmulator, lib: &str, name: &str, args: &[u64]) -> u64 {
    let maps = touch_libraries(emu);
    let f = resolve_via_in_memory_gnu_hash(emu.cpu(), find_maps_base(&maps, lib), name).unwrap();
    emu.call_address(f, args).unwrap_or_else(|e| panic!("{name}: {e}"))
}

/// Whatever way a guest looks at the process, it finds the same libraries at the same places.
#[test]
fn process_image_is_consistent() {
    let mut emu = AndroidEmulatorBuilder::new()
        .package_name("com.test.image")
        .build()
        .expect("build emulator");
    let module = emu.load_library("samples/libmmkv.so").expect("load libmmkv.so");
    let maps = touch_libraries(&mut emu);
    let region = |addr: u64| {
        maps.lines()
            .find(|l| {
                let (start, end) = l.split_whitespace().next().unwrap().split_once('-').unwrap();
                let hex = |s: &str| u64::from_str_radix(s, 16).unwrap();
                (hex(start)..hex(end)).contains(&addr)
            })
            .unwrap_or("not mapped")
    };
    for name in ["hle", "svc_mmap", "elf_reserve", "[tls]", "[heap]", "/data/local/tmp"] {
        assert!(!maps.contains(name), "{name} in maps:\n{maps}");
    }

    // An import of the library, `dlsym` and the symbol table of libc agree, and it is code of libc.
    let file = std::fs::read("samples/libmmkv.so").unwrap();
    let elf = Elf::parse(&file).unwrap();
    let got = elf
        .pltrelocs
        .iter()
        .find(|r| elf.dynstrtab.get_at(elf.dynsyms.get(r.r_sym).unwrap().st_name) == Some("strlen"))
        .map(|r| read_guest_u64(emu.cpu(), module.base_addr + r.r_offset))
        .expect("libmmkv.so imports strlen");
    let libc = find_maps_base(&maps, LIBC);
    assert_eq!(resolve_via_in_memory_gnu_hash(emu.cpu(), libc, "strlen"), Some(got));
    let strlen = cstr(&mut emu, "strlen");
    assert_eq!(call(&mut emu, LIBDL, "dlsym", &[0, strlen]), got);
    assert!(region(got).contains("r-xp") && region(got).ends_with(LIBC), "{}", region(got));
    let nonsense = cstr(&mut emu, "no_such_function");
    assert_eq!(call(&mut emu, LIBDL, "dlsym", &[0, nonsense]), 0);

    // dladdr
    let info = cstr(&mut emu, &" ".repeat(32));
    assert_eq!(call(&mut emu, LIBDL, "dladdr", &[got + 4, info]), 1);
    let word = |emu: &AndroidEmulator, at: u64| read_guest_u64(emu.cpu(), at);
    let text = |emu: &AndroidEmulator, at: u64| read_guest_cstr(emu.cpu(), at, 300);
    assert_eq!(text(&emu, word(&emu, info)), LIBC);
    assert_eq!(word(&emu, info + 8), libc);
    assert_eq!(text(&emu, word(&emu, info + 16)), "strlen");
    assert_eq!(word(&emu, info + 24), got);

    // The app's library lies in the app's library directory, also in the list of the linker, which
    // DT_DEBUG of the program leads to.
    let auxv = emu.vfs().auxv();
    let aux = |kind: u64| auxv.iter().find(|a| a.0 == kind).unwrap().1;
    let program = aux(3) - 64;
    assert!(region(program).ends_with("/system/bin/app_process64"));
    let mut phdr = aux(3);
    while word(&emu, phdr) as u32 != 2 {
        phdr += aux(4);
    }
    let mut dynamic = program + word(&emu, phdr + 16);
    while word(&emu, dynamic) != 21 {
        dynamic += 16;
    }
    let mut node = word(&emu, word(&emu, dynamic + 8) + 8);
    let mut listed = Vec::new();
    while node != 0 {
        listed.push((word(&emu, node), text(&emu, word(&emu, node + 8))));
        assert!(region(word(&emu, node + 16)).contains("r--p"), "l_ld of {:?}", listed.last());
        node = word(&emu, node + 24);
    }
    assert_eq!(listed[0], (program, "/system/bin/app_process64".to_string()));
    // Every app process has it. Its address follows from its line in system_exports.txt.
    assert!(listed.contains(&(0x0076_3286_2000, ANDROID_RUNTIME.to_string())), "{listed:x?}");
    assert!(listed.iter().any(|(_, p)| p == LIBSELINUX), "{listed:x?}");
    let (base, path) = listed.last().unwrap();
    assert_eq!(*base, module.base_addr);
    assert!(path.starts_with("/data/app/~~") && path.ends_with("==/lib/arm64/libmmkv.so"), "{path}");
    assert_eq!(find_maps_base(&maps, path), *base);
    for (base, path) in listed.iter().filter(|m| m.1 != "/system/bin/linker64") {
        assert_eq!(find_maps_base(&maps, path), *base, "{path}");
    }

    // The stack a program starts with: argc, argv, envp and the auxiliary vector.
    let start = emu.vfs().initial_stack();
    assert!(region(start.sp).ends_with("[stack]"));
    assert_eq!(text(&emu, word(&emu, start.argv)), "com.test.image");
    assert_eq!(word(&emu, start.auxv), 33, "AT_SYSINFO_EHDR comes first");
    assert_eq!(text(&emu, aux(15)), "aarch64");
    let vdso = aux(33);
    assert!(region(vdso).ends_with("[vdso]"));
    let gettime = resolve_via_in_memory_gnu_hash(emu.cpu(), vdso, "__kernel_clock_gettime").unwrap();
    assert_eq!(emu.call_address(gettime, &[0, info]).unwrap(), 0);
    assert!(word(&emu, info) > 1_600_000_000);

    // ART's heap is mapped, takes no memory, and reading it is reported.
    let heap = maps.lines().find(|l| l.contains("dalvik-main space")).unwrap();
    let heap = u64::from_str_radix(heap.split('-').next().unwrap(), 16).unwrap();
    emu.vfs().diag().enable();
    call(&mut emu, LIBC, "memcpy", &[info, heap, 32]);
    let seen = emu.vfs().diag().snapshot().unmodelled_memory;
    assert_eq!(seen.keys().collect::<Vec<_>>(), ["[anon:dalvik-main space (region space)]"]);
}

/// `android:extractNativeLibs="false"`: the APK is what is mapped, from where the library lies in it,
/// and the linker names the library by its place in the APK.
#[test]
fn library_inside_an_apk_maps_the_apk() {
    const APK: &str = "/data/app/~~a==/com.test.image-b==/base.apk";
    let library = std::fs::read("samples/libmmkv.so").unwrap();
    let mut zip = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
    let stored = zip::write::SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Stored)
        .with_alignment(0x1000);
    zip.start_file("lib/arm64-v8a/libmmkv.so", stored).unwrap();
    std::io::Write::write_all(&mut zip, &library).unwrap();
    let apk = zip.finish().unwrap().into_inner();
    let at = apk.windows(library.len()).position(|w| w == library).unwrap();

    let mut emu = AndroidEmulatorBuilder::new().build().expect("build emulator");
    emu.vfs_mut().add_overlay_file(APK, apk);
    let path = format!("{APK}!/lib/arm64-v8a/libmmkv.so");
    emu.expect_library(&path);
    let module = emu.load_library_bytes("libmmkv.so", &library, false).unwrap();
    let maps = emu.cpu().get_data().mem.format_proc_maps();
    let first = maps.lines().find(|l| l.starts_with(&format!("{:x}-", module.base_addr))).unwrap();
    assert!(first.contains(&format!(" {at:08x} ")) && first.ends_with(APK), "{first}");

    let info = cstr(&mut emu, &" ".repeat(32));
    assert_eq!(call(&mut emu, LIBDL, "dladdr", &[module.base_addr, info]), 1);
    let name = read_guest_u64(emu.cpu(), info);
    assert_eq!(read_guest_cstr(emu.cpu(), name, 300), path);
}

/// bionic keeps `.symtab` in `libc.so`: hooking code reads the file for stubs nothing exports.
#[test]
fn libc_file_keeps_its_hidden_syscall_stubs() {
    let file = system_files(None).iter().find(|f| f.path.ends_with("/bionic/libc.so")).unwrap();
    let elf = Elf::parse(file.content.as_ref().unwrap()).unwrap();
    assert_eq!(elf.shdr_strtab.get_at(elf.section_headers.last().unwrap().sh_name), Some(".strtab"), "as lld orders them");
    let find = |name: &str| elf.syms.iter().find(|s| elf.strtab.get_at(s.st_name) == Some(name));
    let close = find("__close").expect("__close in .symtab");
    assert_eq!((close.st_bind(), close.st_visibility()), (0, 2));
    assert!(find("memcpy").is_some() && elf.dynsyms.len() < elf.syms.len());

    let mut emu = AndroidEmulatorBuilder::new().build().expect("build emulator");
    let maps = touch_libraries(&mut emu);
    let at = find_maps_base(&maps, LIBC) + close.st_value;
    assert_eq!(emu.call_address(at, &[999]).unwrap() as i32, -1, "close(999) fails with errno set");
}
