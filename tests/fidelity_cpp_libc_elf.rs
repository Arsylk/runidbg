//! Regression tests for C++ ABI (`__cxa_guard_*`, aligned `operator new`), libc parsing
//! (`strtol`/`strtoul`/`strtod`, `sscanf` widths/`%n`, `snprintf` flags/`*`/`.*`/floats,
//! `strtok_r`, `memmem`, `strlcpy`, `strndup`, `readlink`, `uname`, `memfd_create`, `dup2`),
//! `syscall()` fallback delegation, `mmap` (`MAP_ANONYMOUS`/`MAP_PRIVATE`/`MAP_SHARED`/`MAP_FIXED`),
//! overflow-safe heap allocators, and ELF `DT_RELR` / `DT_ANDROID_RELA` (`APS2`) / `R_AARCH64_TLSDESC` + `PT_TLS`.

use runidbg_arm64_emu_tracer::backend::{BackendWithData, CpuBackend};
use runidbg_arm64_emu_tracer::emulator::{AndroidEmulator, AndroidEmulatorBuilder};
use runidbg_arm64_emu_tracer::good64::assemble;
use runidbg_arm64_emu_tracer::loader::HleBuiltin;
use runidbg_arm64_emu_tracer::memory::MemoryManager;
use unicorn_engine::RegisterARM64;

fn register_builtin(emu: &mut AndroidEmulator, name: &str) -> u64 {
    let builtin = HleBuiltin::from_symbol(name)
        .unwrap_or_else(|| panic!("expected HleBuiltin for symbol `{name}`"));
    let mut mem = std::mem::replace(&mut emu.cpu_mut().get_data_mut().mem, MemoryManager::new(0, 0));
    let mut tramp = std::mem::take(&mut emu.cpu_mut().get_data_mut().trampolines);
    let addr = tramp
        .register(emu.cpu_mut(), &mut mem, name, builtin)
        .expect("register builtin");
    emu.cpu_mut().get_data_mut().mem = mem;
    emu.cpu_mut().get_data_mut().trampolines = tramp;
    addr
}

fn alloc_mem(emu: &mut AndroidEmulator, size: u64) -> u64 {
    emu.cpu_mut()
        .get_data_mut()
        .mem
        .alloc_heap(size)
        .expect("alloc_heap")
}

fn write_mem(emu: &mut AndroidEmulator, addr: u64, bytes: &[u8]) {
    emu.cpu_mut().mem_write(addr, bytes).expect("mem_write");
}

fn read_mem(emu: &AndroidEmulator, addr: u64, size: usize) -> Vec<u8> {
    let mut buf = vec![0u8; size];
    emu.cpu().mem_read(addr, &mut buf).expect("mem_read");
    buf
}

fn write_cstr(emu: &mut AndroidEmulator, s: &str) -> u64 {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    let ptr = alloc_mem(emu, bytes.len() as u64);
    write_mem(emu, ptr, &bytes);
    ptr
}

fn read_cstr(emu: &AndroidEmulator, ptr: u64, max_len: usize) -> String {
    let bytes = read_mem(emu, ptr, max_len);
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

fn encode_sleb128(mut val: i64, out: &mut Vec<u8>) {
    loop {
        let mut byte = (val & 0x7f) as u8;
        val >>= 7;
        let done = (val == 0 && (byte & 0x40) == 0) || (val == -1 && (byte & 0x40) != 0);
        if !done {
            byte |= 0x80;
        }
        out.push(byte);
        if done {
            break;
        }
    }
}

#[test]
fn cxa_guard_and_aligned_new_and_oom_overflow_protection() {
    let mut emu = AndroidEmulatorBuilder::new()
        .package_name("com.test.cpp")
        .build()
        .unwrap();

    let acq = register_builtin(&mut emu, "__cxa_guard_acquire");
    let rel = register_builtin(&mut emu, "__cxa_guard_release");
    let abt = register_builtin(&mut emu, "__cxa_guard_abort");
    let new_op = register_builtin(&mut emu, "_Znwm");
    let aligned_new = register_builtin(&mut emu, "_ZnwmSt11align_val_t");
    let calloc_op = register_builtin(&mut emu, "calloc");
    let usable_sz = register_builtin(&mut emu, "malloc_usable_size");
    let del_aligned = register_builtin(&mut emu, "_ZdlPvSt11align_val_t");

    // 1. __cxa_guard_acquire / abort / acquire / release / acquire
    let guard = alloc_mem(&mut emu, 8);
    write_mem(&mut emu, guard, &0u64.to_le_bytes());
    assert_eq!(emu.call_address(acq, &[guard]).unwrap(), 1, "first acquire must run ctor");
    assert_eq!(emu.call_address(abt, &[guard]).unwrap(), 0);
    assert_eq!(
        emu.call_address(acq, &[guard]).unwrap(),
        1,
        "acquire after abort must retry ctor"
    );
    assert_eq!(emu.call_address(rel, &[guard]).unwrap(), 0);
    assert_eq!(
        read_mem(&emu, guard, 1)[0] & 1,
        1,
        "release must set initialized bit 0"
    );
    assert_eq!(
        emu.call_address(acq, &[guard]).unwrap(),
        0,
        "acquire after release must skip ctor"
    );

    // 2. Overflowing _Znwm(0xffff_ffff_ffff_fff0) must return NULL instead of wrapping 16 + sz
    let huge = u64::MAX - 15;
    assert_eq!(emu.call_address(new_op, &[huge]).unwrap(), 0);
    // Overflowing calloc must return NULL without host panic
    assert_eq!(
        emu.call_address(calloc_op, &[0x1000_0000_0000, 0x1000_0000_0000])
            .unwrap(),
        0
    );

    // 3. C++17 aligned new + malloc_usable_size + aligned delete
    let p = emu.call_address(aligned_new, &[64, 256]).unwrap();
    assert_ne!(p, 0);
    assert_eq!(p % 256, 0, "aligned new must honor 256-byte alignment");
    assert_eq!(emu.call_address(usable_sz, &[p]).unwrap(), 64);
    emu.call_address(del_aligned, &[p, 256]).unwrap();
}

#[test]
fn strtol_strtoul_strtod_prefix_parsing_and_endptr() {
    let mut emu = AndroidEmulatorBuilder::new()
        .package_name("com.test.strto")
        .build()
        .unwrap();
    let strtoul_fn = register_builtin(&mut emu, "strtoul");
    let strtol_fn = register_builtin(&mut emu, "strtol");
    let strtod_fn = register_builtin(&mut emu, "strtod");

    let endptr = alloc_mem(&mut emu, 8);

    // Parse /proc/self/maps range "40000000-400dc000 r-xp 00000000"
    let maps_line = write_cstr(&mut emu, "40000000-400dc000 r-xp 00000000");
    let start = emu.call_address(strtoul_fn, &[maps_line, endptr, 16]).unwrap();
    let ep1 = u64::from_le_bytes(read_mem(&emu, endptr, 8).try_into().unwrap());
    assert_eq!(start, 0x4000_0000);
    assert_eq!(ep1, maps_line + 8, "endptr must point at '-'");

    let stop = emu.call_address(strtoul_fn, &[ep1 + 1, endptr, 16]).unwrap();
    let ep2 = u64::from_le_bytes(read_mem(&emu, endptr, 8).try_into().unwrap());
    assert_eq!(stop, 0x400d_c000);
    assert_eq!(ep2, maps_line + 17, "endptr must point at ' '");

    // Unsigned values > i64::MAX
    let hi_hex = write_cstr(&mut emu, "0xffffffffffffffff tail");
    let hi_val = emu.call_address(strtoul_fn, &[hi_hex, endptr, 0]).unwrap();
    let ep_hi = u64::from_le_bytes(read_mem(&emu, endptr, 8).try_into().unwrap());
    assert_eq!(hi_val, u64::MAX);
    assert_eq!(ep_hi, hi_hex + 18);

    // Backtrack on "0xZZ" -> parses '0' and points endptr at 'x'
    let bad_hex = write_cstr(&mut emu, "0xZZ");
    let v_bad = emu.call_address(strtol_fn, &[bad_hex, endptr, 16]).unwrap();
    let ep_bad = u64::from_le_bytes(read_mem(&emu, endptr, 8).try_into().unwrap());
    assert_eq!(v_bad, 0);
    assert_eq!(ep_bad, bad_hex + 1);

    // Octal auto-detect when base == 0
    let oct = write_cstr(&mut emu, "0755!");
    let v_oct = emu.call_address(strtol_fn, &[oct, endptr, 0]).unwrap();
    let ep_oct = u64::from_le_bytes(read_mem(&emu, endptr, 8).try_into().unwrap());
    assert_eq!(v_oct, 0o755);
    assert_eq!(ep_oct, oct + 4);

    // No digits -> endptr == original input ptr
    let nodigs = write_cstr(&mut emu, "   abc");
    let v_none = emu.call_address(strtol_fn, &[nodigs, endptr, 10]).unwrap();
    let ep_none = u64::from_le_bytes(read_mem(&emu, endptr, 8).try_into().unwrap());
    assert_eq!(v_none, 0);
    assert_eq!(ep_none, nodigs);

    // strtod prefix + D0 return
    let flt = write_cstr(&mut emu, " -12.5e2px");
    let _ = emu.call_address(strtod_fn, &[flt, endptr]).unwrap();
    let d0_bits = emu.cpu().reg_read(RegisterARM64::D0).unwrap();
    let d0 = f64::from_bits(d0_bits);
    let ep_flt = u64::from_le_bytes(read_mem(&emu, endptr, 8).try_into().unwrap());
    assert!((d0 - (-1250.0)).abs() < 1e-9, "got {d0}");
    assert_eq!(ep_flt, flt + 8);
}

#[test]
fn sscanf_width_safety_and_snprintf_flags_precision() {
    let mut emu = AndroidEmulatorBuilder::new()
        .package_name("com.test.fmt")
        .build()
        .unwrap();
    let sscanf_fn = register_builtin(&mut emu, "sscanf");
    let snprintf_fn = register_builtin(&mut emu, "snprintf");

    // 1. %hhx and %hx must NOT clobber adjacent canary bytes
    let inp = write_cstr(&mut emu, "ab 1234 077");
    let fmt = write_cstr(&mut emu, "%hhx %hx %o %n");
    let b_buf = alloc_mem(&mut emu, 8);
    let s_buf = alloc_mem(&mut emu, 8);
    let o_buf = alloc_mem(&mut emu, 8);
    let n_buf = alloc_mem(&mut emu, 8);
    write_mem(&mut emu, b_buf, &[0xAAu8; 8]);
    write_mem(&mut emu, s_buf, &[0xBBu8; 8]);
    write_mem(&mut emu, o_buf, &[0xCCu8; 8]);
    write_mem(&mut emu, n_buf, &[0xDDu8; 8]);

    let matched = emu
        .call_address(sscanf_fn, &[inp, fmt, b_buf, s_buf, o_buf, n_buf])
        .unwrap();
    assert_eq!(matched, 3);
    assert_eq!(read_mem(&emu, b_buf, 4), vec![0xab, 0xAA, 0xAA, 0xAA]);
    assert_eq!(read_mem(&emu, s_buf, 4), vec![0x34, 0x12, 0xBB, 0xBB]);
    assert_eq!(
        u32::from_le_bytes(read_mem(&emu, o_buf, 4).try_into().unwrap()),
        0o77
    );
    assert_eq!(
        i32::from_le_bytes(read_mem(&emu, n_buf, 4).try_into().unwrap()),
        11
    );

    // 2. snprintf with '-', '.*s', '#x', and float (D0)
    let out = alloc_mem(&mut emu, 128);
    let pfmt = write_cstr(&mut emu, "%-6s|%.*s|%#x|%.2f");
    let s1 = write_cstr(&mut emu, "hi");
    let s2 = write_cstr(&mut emu, "abcdef");
    emu.cpu_mut()
        .reg_write(RegisterARM64::D0, 3.5f64.to_bits())
        .unwrap();
    let n = emu
        .call_address(snprintf_fn, &[out, 128, pfmt, s1, 3, s2, 0x2a])
        .unwrap();
    assert_eq!(read_cstr(&emu, out, 64), "hi    |abc|0x2a|3.50");
    assert_eq!(n, 20);
}

#[test]
fn libc_syscall_delegation_and_mmap_semantics_and_posix_helpers() {
    let mut emu = AndroidEmulatorBuilder::new()
        .package_name("com.test.sys")
        .build()
        .unwrap();
    emu.vfs_mut()
        .add_overlay_file("/data/local/tmp/sample.bin", b"0123456789ABCDEF".to_vec());

    let syscall_fn = register_builtin(&mut emu, "syscall");
    let mmap_fn = register_builtin(&mut emu, "mmap");
    let munmap_fn = register_builtin(&mut emu, "munmap");
    let open_fn = register_builtin(&mut emu, "open");
    let close_fn = register_builtin(&mut emu, "close");
    let strtok_r_fn = register_builtin(&mut emu, "strtok_r");
    let memmem_fn = register_builtin(&mut emu, "memmem");
    let readlink_fn = register_builtin(&mut emu, "readlink");
    let memfd_fn = register_builtin(&mut emu, "memfd_create");

    // 1. libc syscall(SYS_openat / SYS_fstat / SYS_read / SYS_close) must NOT fake 0!
    let path_ptr = write_cstr(&mut emu, "/data/local/tmp/sample.bin");
    let fd = emu
        .call_address(syscall_fn, &[56, (-100i64) as u64, path_ptr, 0, 0])
        .unwrap() as i64;
    assert!(fd >= 3, "syscall(SYS_openat) must return valid fd >= 3, got {fd}");

    let st_buf = alloc_mem(&mut emu, 128);
    write_mem(&mut emu, st_buf, &[0xFFu8; 128]);
    assert_eq!(emu.call_address(syscall_fn, &[80, fd as u64, st_buf]).unwrap(), 0);
    let st_size = u64::from_le_bytes(read_mem(&emu, st_buf + 48, 8).try_into().unwrap());
    assert_eq!(st_size, 16, "syscall(SYS_fstat) must write real st_size");

    let rbuf = alloc_mem(&mut emu, 32);
    let nread = emu
        .call_address(syscall_fn, &[63, fd as u64, rbuf, 16])
        .unwrap();
    assert_eq!(nread, 16);
    assert_eq!(read_mem(&emu, rbuf, 16), b"0123456789ABCDEF");
    assert_eq!(emu.call_address(syscall_fn, &[57, fd as u64]).unwrap(), 0);

    // 2. mmap MAP_PRIVATE | MAP_ANONYMOUS with fd=0 ignores fd=0
    let anon = emu
        .call_address(mmap_fn, &[0, 4096, 3, 0x22, 0, 0])
        .unwrap();
    assert_ne!(anon, u64::MAX);
    assert_eq!(read_mem(&emu, anon, 16), vec![0u8; 16]);
    emu.call_address(munmap_fn, &[anon, 4096]).unwrap();

    // 3. mmap MAP_PRIVATE file-backed does NOT corrupt VFS on munmap; MAP_SHARED DOES
    let fd2 = emu.call_address(open_fn, &[path_ptr, 0, 0]).unwrap();
    let priv_map = emu
        .call_address(mmap_fn, &[0, 16, 3, 0x02, fd2, 0])
        .unwrap();
    assert_eq!(read_mem(&emu, priv_map, 16), b"0123456789ABCDEF");
    write_mem(&mut emu, priv_map, b"ZZZZ");
    emu.call_address(munmap_fn, &[priv_map, 4096]).unwrap();
    assert_eq!(
        emu.vfs().read_at(fd2 as i32, 0, 16).unwrap(),
        b"0123456789ABCDEF",
        "MAP_PRIVATE must never write dirty pages back to VFS"
    );

    let shared_map = emu
        .call_address(mmap_fn, &[0, 16, 3, 0x01, fd2, 0])
        .unwrap();
    write_mem(&mut emu, shared_map, b"WXYZ");
    emu.call_address(munmap_fn, &[shared_map, 4096]).unwrap();
    assert_eq!(
        emu.vfs().read_at(fd2 as i32, 0, 4).unwrap(),
        b"WXYZ",
        "MAP_SHARED must flush dirty pages back to VFS"
    );
    emu.call_address(close_fn, &[fd2]).unwrap();

    // 4. PROT_NONE reserve followed by MAP_FIXED overlay succeeds
    let resv = emu
        .call_address(mmap_fn, &[0, 0x4000, 0, 0x22, u64::MAX, 0])
        .unwrap();
    assert_ne!(resv, u64::MAX);
    let fixed = emu
        .call_address(mmap_fn, &[resv + 0x1000, 0x1000, 3, 0x32, u64::MAX, 0])
        .unwrap();
    assert_eq!(fixed, resv + 0x1000);
    write_mem(&mut emu, fixed, b"OK");
    assert_eq!(read_mem(&emu, fixed, 2), b"OK");

    // 5. strtok_r, memmem, readlink, memfd_create + /proc/self/fd/<N>
    let tok_str = write_cstr(&mut emu, "alpha,beta,gamma");
    let delim = write_cstr(&mut emu, ",");
    let saveptr = alloc_mem(&mut emu, 8);
    let t1 = emu.call_address(strtok_r_fn, &[tok_str, delim, saveptr]).unwrap();
    let t2 = emu.call_address(strtok_r_fn, &[0, delim, saveptr]).unwrap();
    let t3 = emu.call_address(strtok_r_fn, &[0, delim, saveptr]).unwrap();
    let t4 = emu.call_address(strtok_r_fn, &[0, delim, saveptr]).unwrap();
    assert_eq!(read_cstr(&emu, t1, 16), "alpha");
    assert_eq!(read_cstr(&emu, t2, 16), "beta");
    assert_eq!(read_cstr(&emu, t3, 16), "gamma");
    assert_eq!(t4, 0);

    let hay = alloc_mem(&mut emu, 16);
    write_mem(&mut emu, hay, b"\x00\x01dex\n035\x00tail");
    let needle = alloc_mem(&mut emu, 8);
    write_mem(&mut emu, needle, b"dex\n");
    let hit = emu.call_address(memmem_fn, &[hay, 14, needle, 4]).unwrap();
    assert_eq!(hit, hay + 2);

    let exe_p = write_cstr(&mut emu, "/proc/self/exe");
    let link_buf = alloc_mem(&mut emu, 64);
    let nlink = emu.call_address(readlink_fn, &[exe_p, link_buf, 64]).unwrap() as usize;
    assert_eq!(&read_mem(&emu, link_buf, nlink), b"/system/bin/app_process64");

    let mname = write_cstr(&mut emu, "stage2");
    let mfd = emu.call_address(memfd_fn, &[mname, 0]).unwrap() as i64;
    assert!(mfd >= 3);
    let mdata = write_cstr(&mut emu, "PAYLOAD");
    assert_eq!(emu.call_address(syscall_fn, &[64, mfd as u64, mdata, 7]).unwrap(), 7);
    let fd_path = write_cstr(&mut emu, &format!("/proc/self/fd/{mfd}"));
    let fd_dup = emu.call_address(open_fn, &[fd_path, 0, 0]).unwrap();
    let out_m = alloc_mem(&mut emu, 16);
    assert_eq!(emu.call_address(syscall_fn, &[63, fd_dup, out_m, 7]).unwrap(), 7);
    assert_eq!(read_mem(&emu, out_m, 7), b"PAYLOAD");
}

#[test]
fn elf_relr_android_aps2_and_tlsdesc_relocations() {
    // Build a synthetic AArch64 ET_DYN ELF64 combining:
    //  1) DT_RELR (even entry + odd bitmap relocating 3 pointers in .data)
    //  2) DT_ANDROID_RELA (APS2 SLEB128 relocating 1 R_AARCH64_RELATIVE slot)
    //  3) PT_TLS (.tdata = 0x1122334455667788) + R_AARCH64_TLSDESC GOT pair + callable getter
    let mut img = vec![0u8; 0x3000];
    let put_u16 = |b: &mut [u8], off: usize, v: u16| b[off..off + 2].copy_from_slice(&v.to_le_bytes());
    let put_u32 = |b: &mut [u8], off: usize, v: u32| b[off..off + 4].copy_from_slice(&v.to_le_bytes());
    let put_u64 = |b: &mut [u8], off: usize, v: u64| b[off..off + 8].copy_from_slice(&v.to_le_bytes());

    let phoff = 0x40usize;
    let phnum = 3usize; // PT_LOAD, PT_DYNAMIC, PT_TLS
    let text_off = 0x200usize;
    let dynsym_off = 0x400usize;
    let dynstr_off = 0x500usize;
    let hash_off = 0x580usize;
    let rela_off = 0x600usize;
    let relr_off = 0x700usize;
    let aps2_off = 0x800usize;
    let dyn_off = 0x900usize;
    let tdata_off = 0xA00usize;
    let data_off = 0x1000usize;
    let tlsdesc_got_off = 0x1100usize;
    let aps2_slot_off = 0x1200usize;

    // Code @ 0x200: read_tls() via AArch64 TLSDESC ABI:
    //   adr x0, .+0xf00    (x0 = base + 0x1100 = &tlsdesc_got)
    //   ldr x1, [x0]
    //   stp x29, x30, [sp, #-16]!
    //   blr x1
    //   mrs x2, tpidr_el0
    //   ldr x0, [x2, x0]
    //   ldp x29, x30, [sp], #16
    //   ret
    let mut code_bytes = Vec::new();
    code_bytes.extend_from_slice(&0x1000_7800u32.to_le_bytes()); // adr x0, .+0xf00
    code_bytes.extend_from_slice(&assemble("ldr x1, [x0]\nstp x29, x30, [sp, #-16]!\nblr x1", 0).unwrap());
    code_bytes.extend_from_slice(&0xD53B_D042u32.to_le_bytes()); // mrs x2, tpidr_el0
    code_bytes.extend_from_slice(&0xF860_6840u32.to_le_bytes()); // ldr x0, [x2, x0]
    code_bytes.extend_from_slice(&assemble("ldp x29, x30, [sp], #16\nret", 0).unwrap());
    img[text_off..text_off + code_bytes.len()].copy_from_slice(&code_bytes);

    // .dynstr: "\0read_tls\0"
    let dynstr = b"\0read_tls\0";
    img[dynstr_off..dynstr_off + dynstr.len()].copy_from_slice(dynstr);

    // .dynsym: [0] undef, [1] read_tls @ text_off
    let sym1 = dynsym_off + 24;
    put_u32(&mut img, sym1, 1);
    img[sym1 + 4] = 0x12; // STB_GLOBAL | STT_FUNC
    put_u16(&mut img, sym1 + 6, 1);
    put_u64(&mut img, sym1 + 8, text_off as u64);
    put_u64(&mut img, sym1 + 16, code_bytes.len() as u64);

    // .rela.dyn: 1 entry -> R_AARCH64_TLSDESC (1031) at tlsdesc_got_off, sym=0, addend=0
    put_u64(&mut img, rela_off, tlsdesc_got_off as u64);
    put_u64(&mut img, rela_off + 8, 1031u64);
    put_u64(&mut img, rela_off + 16, 0);

    // .relr.dyn: relocate data_off+0, data_off+8, data_off+24 (skip +16 via bitmap 0b101)
    put_u64(&mut img, data_off, 0x111);
    put_u64(&mut img, data_off + 8, 0x222);
    put_u64(&mut img, data_off + 16, 0x333);
    put_u64(&mut img, data_off + 24, 0x444);
    put_u64(&mut img, relr_off, data_off as u64);
    put_u64(&mut img, relr_off + 8, (0b101u64 << 1) | 1);

    // DT_ANDROID_RELA (APS2): 1 R_AARCH64_RELATIVE (1027) at aps2_slot_off with addend = 0x555
    let mut aps2 = b"APS2".to_vec();
    encode_sleb128(1, &mut aps2);
    encode_sleb128(aps2_slot_off as i64, &mut aps2);
    encode_sleb128(1, &mut aps2);
    encode_sleb128(1 | 2 | 4 | 8, &mut aps2);
    encode_sleb128(0, &mut aps2);
    encode_sleb128(1027, &mut aps2);
    encode_sleb128(0x555, &mut aps2);
    img[aps2_off..aps2_off + aps2.len()].copy_from_slice(&aps2);

    // PT_TLS initial data (.tdata)
    put_u64(&mut img, tdata_off, 0x1122_3344_5566_7788);

    // SysV DT_HASH: nbucket=1, nchain=2, bucket[0]=1, chain[0]=0, chain[1]=0
    put_u32(&mut img, hash_off, 1);
    put_u32(&mut img, hash_off + 4, 2);
    put_u32(&mut img, hash_off + 8, 1);
    put_u32(&mut img, hash_off + 12, 0);
    put_u32(&mut img, hash_off + 16, 0);

    // .dynamic
    let dyn_entries: [(u64, u64); 14] = [
        (4, hash_off as u64),               // DT_HASH
        (5, dynstr_off as u64),             // DT_STRTAB
        (6, dynsym_off as u64),             // DT_SYMTAB
        (10, dynstr.len() as u64),          // DT_STRSZ
        (11, 24),                           // DT_SYMENT
        (7, rela_off as u64),               // DT_RELA
        (8, 24),                            // DT_RELASZ
        (9, 24),                            // DT_RELAENT
        (36, relr_off as u64),              // DT_RELR
        (35, 16),                           // DT_RELRSZ
        (37, 8),                            // DT_RELRENT
        (0x6000_0011, aps2_off as u64),     // DT_ANDROID_RELA
        (0x6000_0012, aps2.len() as u64),   // DT_ANDROID_RELASZ
        (0, 0),                             // DT_NULL
    ];
    for (i, &(tag, val)) in dyn_entries.iter().enumerate() {
        put_u64(&mut img, dyn_off + i * 16, tag);
        put_u64(&mut img, dyn_off + i * 16 + 8, val);
    }

    // ELF64 header
    img[0..4].copy_from_slice(b"\x7fELF");
    img[4] = 2;
    img[5] = 1;
    img[6] = 1;
    put_u16(&mut img, 0x10, 3);
    put_u16(&mut img, 0x12, 183);
    put_u32(&mut img, 0x14, 1);
    put_u64(&mut img, 0x20, phoff as u64);
    put_u16(&mut img, 0x34, 64);
    put_u16(&mut img, 0x36, 56);
    put_u16(&mut img, 0x38, phnum as u16);

    let write_ph = |b: &mut [u8], idx: usize, ptype: u32, flags: u32, off: u64, vaddr: u64, fsz: u64, msz: u64, align: u64| {
        let o = phoff + idx * 56;
        put_u32(b, o, ptype);
        put_u32(b, o + 4, flags);
        put_u64(b, o + 8, off);
        put_u64(b, o + 16, vaddr);
        put_u64(b, o + 24, vaddr);
        put_u64(b, o + 32, fsz);
        put_u64(b, o + 40, msz);
        put_u64(b, o + 48, align);
    };
    let img_len = img.len() as u64;
    write_ph(&mut img, 0, 1, 7, 0, 0, img_len, img_len, 0x1000);
    write_ph(&mut img, 1, 2, 6, dyn_off as u64, dyn_off as u64, (dyn_entries.len() * 16) as u64, (dyn_entries.len() * 16) as u64, 8);
    write_ph(&mut img, 2, 7, 4, tdata_off as u64, tdata_off as u64, 8, 16, 16);

    let mut emu = AndroidEmulatorBuilder::new()
        .package_name("com.test.relr")
        .build()
        .unwrap();
    let module = emu.load_library_bytes("librelr_test.so", &img, false).unwrap();
    let base = module.base_addr;

    // Verify DT_RELR applied to +0, +8, +24 and skipped +16
    let r0 = u64::from_le_bytes(read_mem(&emu, base + data_off as u64, 8).try_into().unwrap());
    let r1 = u64::from_le_bytes(read_mem(&emu, base + data_off as u64 + 8, 8).try_into().unwrap());
    let r2 = u64::from_le_bytes(read_mem(&emu, base + data_off as u64 + 16, 8).try_into().unwrap());
    let r3 = u64::from_le_bytes(read_mem(&emu, base + data_off as u64 + 24, 8).try_into().unwrap());
    assert_eq!(r0, base + 0x111);
    assert_eq!(r1, base + 0x222);
    assert_eq!(r2, 0x333, "unset RELR bitmap bit must leave slot untouched");
    assert_eq!(r3, base + 0x444);

    // Verify DT_ANDROID_RELA (APS2) applied to aps2_slot_off
    let aps_val = u64::from_le_bytes(read_mem(&emu, base + aps2_slot_off as u64, 8).try_into().unwrap());
    assert_eq!(aps_val, base + 0x555);

    // Verify R_AARCH64_TLSDESC + PT_TLS end-to-end execution
    let tls_val = emu.call_symbol(&module, "read_tls", &[]).unwrap();
    assert_eq!(
        tls_val, 0x1122_3344_5566_7788,
        "TLSDESC resolver must locate initialized PT_TLS .tdata"
    );
}

#[test]
fn all_device_profiles_and_aliases_sync_sysconf_properties_and_jni_build() {
    use runidbg_arm64_emu_tracer::os::DeviceProfile;

    let cases: &[(&[&str], &str, u32, &str)] = &[
        (&["pixel8pro", "pixel-8-pro", "pixel_8_pro", "husky"], "Pixel 8 Pro", 9, "CPU part\t: 0xd4e\n"),
        (&["pixel5", "pixel-5", "pixel_5", "redfin", "default"], "Pixel 5", 8, "CPU part\t: 0x804\n"),
        (&["s24ultra", "s24-ultra", "galaxy-s24-ultra", "galaxys24ultra", "samsung_s24_ultra", "e3q"], "SM-S928B", 8, "CPU part\t: 0xd82\n"),
        (&["xiaomi14", "xiaomi-14", "xiaomi_14", "houji"], "23127PN0CG", 8, "CPU part\t: 0xd82\n"),
    ];

    for &(aliases, expected_model, expected_cores, expected_core) in cases {
        for &alias in aliases {
            let profile = DeviceProfile::from_preset(alias)
                .unwrap_or_else(|| panic!("preset alias `{alias}` must resolve"));
            assert_eq!(profile.model, expected_model, "alias `{alias}`");
            assert_eq!(profile.cpu_cores, expected_cores, "alias `{alias}`");

            let props = profile.to_properties();
            assert_eq!(props.get("ro.debuggable").map(String::as_str), Some(""), "apps cannot read it");
            assert_eq!(
                props.get("ro.product.system.model").map(String::as_str),
                Some(expected_model)
            );
            assert_eq!(
                props.get("ro.system.build.fingerprint").map(String::as_str),
                Some(profile.fingerprint.as_str())
            );
            assert!(
                profile.render_proc_cpuinfo().contains(expected_core),
                "cpuinfo for `{alias}` should contain `{expected_core}`"
            );

            let mut emu = AndroidEmulatorBuilder::new()
                .package_name("com.test.device")
                .device_profile(profile.clone())
                .build()
                .unwrap();

            let sysconf_fn = register_builtin(&mut emu, "sysconf");
            let prop_get = register_builtin(&mut emu, "__system_property_get");

            // sysconf(_SC_NPROCESSORS_ONLN = 97) must reflect profile.cpu_cores
            let nprocs = emu.call_address(sysconf_fn, &[97]).unwrap();
            assert_eq!(nprocs, u64::from(expected_cores), "sysconf nprocs for `{alias}`");

            // __system_property_get("ro.product.system.model")
            let k = write_cstr(&mut emu, "ro.product.system.model");
            let v = alloc_mem(&mut emu, 128);
            let len = emu.call_address(prop_get, &[k, v]).unwrap() as usize;
            assert_eq!(read_cstr(&emu, v, len + 1), expected_model);
        }
    }
}

#[test]
fn hook_import_replace_and_attach_on_hle_trampolines() {
    use runidbg_arm64_emu_tracer::script::JsSession;
    use std::path::Path;

    let session = JsSession::new(&[], Path::new("."), true).unwrap();
    let script = r#"
        const emu = Emu.create({ backend: "unicorn", packageName: "com.test.tramp_hook" });
        // Map an ffi_call_SYSV-style indirect BLR x24 caller thunk
        const CODE = Number(emu.mem.alloc(0x1000));
        emu.mem.protect(CODE - (CODE % 0x1000), 0x2000, "rwx");
        const insns = new Uint32Array([
            0xA9BE7BFD, // stp x29, x30, [sp, #-0x20]!
            0xF9000BF8, // str x24, [sp, #0x10]
            0xAA0103F8, // mov x24, x1
            0xD63F0300, // blr x24
            0xF9400BF8, // ldr x24, [sp, #0x10]
            0xA8C27BFD, // ldp x29, x30, [sp], #0x20
            0xD65F03C0, // ret
        ]);
        emu.mem.writeBytes(CODE, new Uint8Array(insns.buffer));

        // 1. importReplace on _Znam must suppress built-in HLE so ctx.x0 sees raw arg (0x0a), NOT a pre-allocated heap pointer
        const znamTramp = Number(__native.hookImportResolve(0, "_Znam"));
        const seenReplace = [];
        const repHandle = emu.hook.importReplace("_Znam", (ctx) => {
            seenReplace.push(Number(ctx.x0));
            return 0x12345678n;
        });
        const repRet = Number(emu.call(CODE, 0x0an, BigInt(znamTramp)));
        if (seenReplace.length !== 1 || seenReplace[0] !== 10) {
            throw new Error("importReplace saw wrong x0: " + JSON.stringify(seenReplace));
        }
        if (repRet !== 0x12345678) {
            throw new Error("importReplace returned wrong value: 0x" + repRet.toString(16));
        }

        // Removing the replace hook must re-enable built-in HLE _Znam
        repHandle.detach();
        const realPtr = Number(emu.call(CODE, 0x20n, BigInt(znamTramp)));
        if (realPtr < 0x50000000) {
            throw new Error("built-in _Znam did not resume after remove: 0x" + realPtr.toString(16));
        }

        // 2. import attach ({ onEnter, onLeave }) on malloc must run onEnter BEFORE built-in HLE
        //    so onEnter sees original arg0 (0x10), can mutate arg0 -> 0x80, and onLeave sees real heap ptr
        const mallocTramp = Number(__native.hookImportResolve(0, "malloc"));
        const usableTramp = Number(__native.hookImportResolve(0, "malloc_usable_size"));
        const enterArgs = [];
        const leaveRets = [];
        const attHandle = emu.hook.import("malloc", {
            onEnter(ctx) {
                enterArgs.push(Number(ctx.x0));
                ctx.x0 = 0x80n;
            },
            onLeave(ctx) {
                leaveRets.push(Number(ctx.x0));
            },
        });
        const mPtr = Number(emu.call(CODE, 0x10n, BigInt(mallocTramp)));
        attHandle.detach();
        const usable = Number(emu.call(CODE, BigInt(mPtr), BigInt(usableTramp)));
        if (enterArgs.length !== 1 || enterArgs[0] !== 0x10) {
            throw new Error("import attach onEnter saw wrong x0: " + JSON.stringify(enterArgs));
        }
        if (leaveRets.length !== 1 || leaveRets[0] !== mPtr || mPtr < 0x50000000) {
            throw new Error("import attach onLeave saw wrong ptr: " + JSON.stringify(leaveRets) + " mPtr=" + mPtr);
        }
        if (usable < 0x80) {
            throw new Error("mutated x0=0x80 in onEnter did not take effect; usable=" + usable);
        }
        "ok";
    "#;
    let out = session.eval_json_string(script).unwrap();
    assert_eq!(out, "\"ok\"");
}

#[test]
fn pthread_exit_preserves_callee_saved_gprs_and_fp_regs() {
    let mut emu = AndroidEmulatorBuilder::new()
        .package_name("com.test.pthread_exit_regs")
        .build()
        .unwrap();

    let pthread_create = register_builtin(&mut emu, "pthread_create");
    let pthread_join = register_builtin(&mut emu, "pthread_join");
    let pthread_exit = register_builtin(&mut emu, "pthread_exit");

    let code_base = 0x2100_0000u64;
    let worker_addr = code_base;
    let caller_addr = code_base + 0x100;
    emu.cpu_mut()
        .mem_map(code_base, 0x1000, unicorn_engine::unicorn_const::Prot::ALL)
        .unwrap();

    let worker_insns: &[u32] = &[
        0xAA00_03E9, // mov x9, x0 (pthread_exit)
        0xD29B_D5B3, // mov x19, #0xdead
        0xD29B_D5B4, // mov x20, #0xdead
        0xD29B_D5B5, // mov x21, #0xdead
        0xD29B_D5B6, // mov x22, #0xdead
        0xD29B_D5B7, // mov x23, #0xdead
        0xD29B_D5B8, // mov x24, #0xdead
        0xD29B_D5B9, // mov x25, #0xdead
        0xD29B_D5BA, // mov x26, #0xdead
        0xD29B_D5BB, // mov x27, #0xdead
        0xD29B_D5BC, // mov x28, #0xdead
        0x9E67_0268, // fmov d8, x19
        0x9E67_0269, // fmov d9, x19
        0x9E67_026A, // fmov d10, x19
        0x9E67_026B, // fmov d11, x19
        0x9E67_026C, // fmov d12, x19
        0x9E67_026D, // fmov d13, x19
        0x9E67_026E, // fmov d14, x19
        0x9E67_026F, // fmov d15, x19
        0xD299_5FC0, // mov x0, #0xcafe
        0xD63F_0120, // blr x9
        0xD65F_03C0, // ret
    ];
    let caller_insns: &[u32] = &[
        0xA9BF_7BFD, // stp x29, x30, [sp, #-16]!
        0xAA00_03E9, // mov x9, x0 (pthread_join)
        0xAA03_03F3, // mov x19, x3 (out_buf)
        0xD282_2414, // mov x20, #0x1120
        0xD282_2435, // mov x21, #0x1121
        0xD282_2456, // mov x22, #0x1122
        0xD282_2477, // mov x23, #0x1123
        0xD282_2498, // mov x24, #0x1124
        0xD282_24B9, // mov x25, #0x1125
        0xD282_24DA, // mov x26, #0x1126
        0xD282_24FB, // mov x27, #0x1127
        0xD282_251C, // mov x28, #0x1128
        0x9E67_0288, // fmov d8, x20
        0x9E67_02A9, // fmov d9, x21
        0x9E67_02CA, // fmov d10, x22
        0x9E67_02EB, // fmov d11, x23
        0x9E67_030C, // fmov d12, x24
        0x9E67_032D, // fmov d13, x25
        0x9E67_034E, // fmov d14, x26
        0x9E67_036F, // fmov d15, x27
        0xAA01_03E0, // mov x0, x1 (tid)
        0xAA02_03E1, // mov x1, x2 (retval_ptr)
        0xD63F_0120, // blr x9
        0xF900_0273, // str x19, [x19, #0]
        0xF900_0674, // str x20, [x19, #8]
        0xF900_0A75, // str x21, [x19, #16]
        0xF900_0E76, // str x22, [x19, #24]
        0xF900_1277, // str x23, [x19, #32]
        0xF900_1678, // str x24, [x19, #40]
        0xF900_1A79, // str x25, [x19, #48]
        0xF900_1E7A, // str x26, [x19, #56]
        0xF900_227B, // str x27, [x19, #64]
        0xF900_267C, // str x28, [x19, #72]
        0xFD00_2A68, // str d8, [x19, #80]
        0xFD00_2E69, // str d9, [x19, #88]
        0xFD00_326A, // str d10, [x19, #96]
        0xFD00_366B, // str d11, [x19, #104]
        0xFD00_3A6C, // str d12, [x19, #112]
        0xFD00_3E6D, // str d13, [x19, #120]
        0xFD00_426E, // str d14, [x19, #128]
        0xFD00_466F, // str d15, [x19, #136]
        0xA8C1_7BFD, // ldp x29, x30, [sp], #16
        0xD65F_03C0, // ret
    ];
    let mut wbytes = Vec::with_capacity(worker_insns.len() * 4);
    for &w in worker_insns {
        wbytes.extend_from_slice(&w.to_le_bytes());
    }
    let mut cbytes = Vec::with_capacity(caller_insns.len() * 4);
    for &w in caller_insns {
        cbytes.extend_from_slice(&w.to_le_bytes());
    }
    write_mem(&mut emu, worker_addr, &wbytes);
    write_mem(&mut emu, caller_addr, &cbytes);

    let tid_ptr = alloc_mem(&mut emu, 16);
    let retval_ptr = alloc_mem(&mut emu, 16);
    let out_buf = alloc_mem(&mut emu, 18 * 8);

    assert_eq!(
        emu.call_address(pthread_create, &[tid_ptr, 0, worker_addr, pthread_exit])
            .unwrap(),
        0
    );
    let tid = u64::from_le_bytes(read_mem(&emu, tid_ptr, 8).try_into().unwrap());
    emu.call_address(caller_addr, &[pthread_join, tid, retval_ptr, out_buf])
        .unwrap();

    let retval = u64::from_le_bytes(read_mem(&emu, retval_ptr, 8).try_into().unwrap());
    assert_eq!(retval, 0xCAFE);

    let saved = read_mem(&emu, out_buf, 18 * 8);
    let slot = |i: usize| u64::from_le_bytes(saved[i * 8..(i + 1) * 8].try_into().unwrap());
    assert_eq!(slot(0), out_buf, "x19 must survive pthread_exit");
    for i in 0..9 {
        assert_eq!(
            slot(1 + i),
            0x1120 + i as u64,
            "x{} must survive pthread_exit",
            20 + i
        );
    }
    for i in 0..8 {
        assert_eq!(
            slot(10 + i),
            0x1120 + i as u64,
            "d{} must survive pthread_exit",
            8 + i
        );
    }
}

#[test]
fn libc_puts_putchar_strncpy_chk2_and_setenv_unsetenv() {
    let mut emu = AndroidEmulatorBuilder::new()
        .package_name("com.test.libc_extras")
        .build()
        .unwrap();

    let puts_fn = register_builtin(&mut emu, "puts");
    let putchar_fn = register_builtin(&mut emu, "putchar");
    let strncpy_chk2_fn = register_builtin(&mut emu, "__strncpy_chk2");
    let getenv_fn = register_builtin(&mut emu, "getenv");
    let setenv_fn = register_builtin(&mut emu, "setenv");
    let unsetenv_fn = register_builtin(&mut emu, "unsetenv");

    let msg = write_cstr(&mut emu, "hello-puts");
    assert_eq!(emu.call_address(puts_fn, &[msg]).unwrap(), 11);
    assert_eq!(emu.call_address(putchar_fn, &[b'Z' as u64]).unwrap(), b'Z' as u64);

    let dst = alloc_mem(&mut emu, 16);
    let src = write_cstr(&mut emu, "abcdef");
    assert_eq!(
        emu.call_address(strncpy_chk2_fn, &[dst, src, 4, 16, 7])
            .unwrap(),
        dst
    );
    assert_eq!(&read_mem(&emu, dst, 4), b"abcd");

    let k = write_cstr(&mut emu, "RUNIDBG_ENV_TEST");
    let v1 = write_cstr(&mut emu, "first");
    let v2 = write_cstr(&mut emu, "second");
    assert_eq!(emu.call_address(getenv_fn, &[k]).unwrap(), 0);
    assert_eq!(emu.call_address(setenv_fn, &[k, v1, 1]).unwrap(), 0);
    let got1 = emu.call_address(getenv_fn, &[k]).unwrap();
    assert_ne!(got1, 0);
    assert_eq!(read_cstr(&emu, got1, 32), "first");

    // overwrite=0 preserves existing value
    assert_eq!(emu.call_address(setenv_fn, &[k, v2, 0]).unwrap(), 0);
    let got1b = emu.call_address(getenv_fn, &[k]).unwrap();
    assert_eq!(read_cstr(&emu, got1b, 32), "first");

    // overwrite=1 updates value
    assert_eq!(emu.call_address(setenv_fn, &[k, v2, 1]).unwrap(), 0);
    let got2 = emu.call_address(getenv_fn, &[k]).unwrap();
    assert_eq!(read_cstr(&emu, got2, 32), "second");

    // invalid name containing '=' fails with -1
    let bad = write_cstr(&mut emu, "BAD=KEY");
    assert_eq!(emu.call_address(setenv_fn, &[bad, v1, 1]).unwrap(), u64::MAX);

    // unsetenv removes key without breaking default ANDROID_ROOT
    assert_eq!(emu.call_address(unsetenv_fn, &[k]).unwrap(), 0);
    assert_eq!(emu.call_address(getenv_fn, &[k]).unwrap(), 0);
    let ar = write_cstr(&mut emu, "ANDROID_ROOT");
    let ar_val = emu.call_address(getenv_fn, &[ar]).unwrap();
    assert_eq!(read_cstr(&emu, ar_val, 32), "/system");
}



/// A real `malloc` maps memory for large blocks, whatever the size of its arenas.
#[test]
fn malloc_gives_blocks_larger_than_the_first_heap() {
    let mut emu = AndroidEmulatorBuilder::new().build().expect("build emulator");
    let size = 90 << 20;
    let malloc = register_builtin(&mut emu, "malloc");
    let at = emu.call_address(malloc, &[size]).unwrap();
    assert_ne!(at, 0);
    emu.cpu_mut().mem_write(at + size - 8, &[1; 8]).expect("the end is mapped");
    let small = emu.call_address(malloc, &[16]).unwrap();
    assert!(small < at || small >= at + size);
}
