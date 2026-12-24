//! Comprehensive `mprotect` + self-modifying code (SMC) + TLB/TB cache invalidation tests.

use runidbg_arm64_emu_tracer::backend::{BackendWithData, CpuBackend};
use runidbg_arm64_emu_tracer::emulator::AndroidEmulatorBuilder;
use runidbg_arm64_emu_tracer::good64::assemble;
use runidbg_arm64_emu_tracer::loader::HleBuiltin;
use runidbg_arm64_emu_tracer::memory::{MemoryManager, PAGE_SIZE};
use runidbg_arm64_emu_tracer::os::syscall::{execute_linux_mprotect, SYS_MMAP, SYS_MPROTECT};
use runidbg_arm64_emu_tracer::os::vfs::{EINVAL, ENOMEM};
use unicorn_engine::unicorn_const::Prot;

fn map_code_page(
    emu: &mut runidbg_arm64_emu_tracer::emulator::AndroidEmulator,
    addr: u64,
    size: u64,
    perms: Prot,
    label: &str,
) {
    let mut mem = std::mem::replace(
        &mut emu.cpu_mut().get_data_mut().mem,
        MemoryManager::new(0, 0),
    );
    mem.map_labeled(emu.cpu_mut(), addr, size, perms, label, 0)
        .expect("map_labeled failed");
    emu.cpu_mut().get_data_mut().mem = mem;
}

fn alloc_trampoline(
    emu: &mut runidbg_arm64_emu_tracer::emulator::AndroidEmulator,
    symbol: &str,
) -> u64 {
    let builtin = HleBuiltin::from_symbol(symbol)
        .unwrap_or_else(|| panic!("HleBuiltin::from_symbol({symbol:?}) must be Some"));
    let mut mem = std::mem::replace(
        &mut emu.cpu_mut().get_data_mut().mem,
        MemoryManager::new(0, 0),
    );
    let mut tramp = std::mem::take(&mut emu.cpu_mut().get_data_mut().trampolines);
    let addr = tramp
        .register(emu.cpu_mut(), &mut mem, symbol, builtin)
        .expect("register failed");
    emu.cpu_mut().get_data_mut().trampolines = tramp;
    emu.cpu_mut().get_data_mut().mem = mem;
    addr
}

/// Reproduces the classic self-decrypting stub pattern (AppSealing/Jiagu):
/// 1. Stub at `stub_addr` executes (populates Unicorn TB cache + RX TLB entry).
/// 2. Stub calls decryptor helper, which calls HLE `libc!mprotect(RWX)`, overwrites `stub_addr`
///    byte-by-byte via guest `strb` instructions with `mov x0, #0x1337; ret`, calls HLE
///    `libc!mprotect(RX)`, and branches back to `stub_addr`.
/// 3. Must execute the newly decrypted code (`0x1337`) without write-faulting or looping on the
///    stale cached stub TB, and must coalesce `/proc/self/maps` cleanly back to `r-xp`.
#[test]
fn mprotect_smc_guest_strb_in_place_no_stale_tb_loop() {
    let mut emu = AndroidEmulatorBuilder::new()
        .build()
        .expect("build emulator");

    let code_base = 0x4100_0000u64;
    let helper_base = 0x4101_0000u64;
    let payload_base = 0x4102_0000u64;
    map_code_page(
        &mut emu,
        code_base,
        PAGE_SIZE * 2,
        Prot::READ | Prot::EXEC,
        "/data/app/libsmc.so",
    );
    map_code_page(
        &mut emu,
        helper_base,
        PAGE_SIZE,
        Prot::READ | Prot::EXEC,
        "/data/app/libhelper.so",
    );
    map_code_page(
        &mut emu,
        payload_base,
        PAGE_SIZE,
        Prot::READ | Prot::WRITE,
        "[anon:payload]",
    );

    let mprotect_addr = alloc_trampoline(&mut emu, "mprotect");

    // Decrypted replacement payload: `mov x0, #0x1337; ret` (8 bytes)
    let stub_addr = code_base + 0x7c8;
    let decrypted = assemble("mov x0, #0x1337\nret", stub_addr).expect("assemble decrypted");
    assert_eq!(decrypted.len(), 8);
    emu.cpu_mut()
        .mem_write(payload_base, &decrypted)
        .expect("write payload");

    // Initial encrypted stub at `stub_addr`:
    //   mov x10, #helper_base; blr x10; ret
    // Note: helper overwrites `stub_addr` and branches directly back to `stub_addr` (tail jump),
    // mimicking a self-decrypting wrapper re-entering the newly decrypted function body!
    let stub_asm = format!(
        "mov x10, #0x{:x}\nmovk x10, #0x{:x}, lsl #16\nbr x10",
        helper_base & 0xFFFF,
        (helper_base >> 16) & 0xFFFF,
    );
    let stub_code = assemble(&stub_asm, stub_addr).expect("assemble stub");
    emu.cpu_mut()
        .mem_write(stub_addr, &stub_code)
        .expect("write stub");

    // Helper at `helper_base`:
    // - Preserve LR (RET_MAGIC_ADDR) in x19
    // - Call mprotect(code_base, 0x2000, PROT_READ|PROT_WRITE|PROT_EXEC = 7)
    // - Copy 8 bytes from payload_base -> stub_addr using guest `ldrb` + `strb`
    // - Call mprotect(code_base, 0x2000, PROT_READ|PROT_EXEC = 5)
    // - Restore LR from x19 and `br stub_addr`
    let helper_asm = format!(
        "mov x19, x30
         mov x20, #0x{mp_lo:x}
         movk x20, #0x{mp_hi:x}, lsl #16
         mov x0, #0x{cb_lo:x}
         movk x0, #0x{cb_hi:x}, lsl #16
         mov x1, #0x2000
         mov x2, #7
         blr x20
         cbnz x0, fail
         mov x21, #0x{pl_lo:x}
         movk x21, #0x{pl_hi:x}, lsl #16
         mov x22, #0x{st_lo:x}
         movk x22, #0x{st_hi:x}, lsl #16
         mov x23, #0
        loop:
         ldrb w24, [x21, x23]
         strb w24, [x22, x23]
         add x23, x23, #1
         cmp x23, #8
         b.lt loop
         mov x0, #0x{cb_lo:x}
         movk x0, #0x{cb_hi:x}, lsl #16
         mov x1, #0x2000
         mov x2, #5
         blr x20
         cbnz x0, fail
         mov x30, x19
         br x22
        fail:
         mov x0, #0xDEAD
         mov x30, x19
         ret",
        mp_lo = mprotect_addr & 0xFFFF,
        mp_hi = (mprotect_addr >> 16) & 0xFFFF,
        cb_lo = code_base & 0xFFFF,
        cb_hi = (code_base >> 16) & 0xFFFF,
        pl_lo = payload_base & 0xFFFF,
        pl_hi = (payload_base >> 16) & 0xFFFF,
        st_lo = stub_addr & 0xFFFF,
        st_hi = (stub_addr >> 16) & 0xFFFF,
    );
    let helper_code = assemble(&helper_asm, helper_base).expect("assemble helper");
    emu.cpu_mut()
        .mem_write(helper_base, &helper_code)
        .expect("write helper");

    emu.set_execution_limits(0, 10_000);
    let ret = emu
        .call_address(stub_addr, &[])
        .expect("self-modifying stub should decrypt and return without looping");
    assert_eq!(ret, 0x1337, "must execute newly decrypted instructions");

    // Verify VMA permission restored cleanly to r-xp and coalesced into a single region
    let vmas: Vec<_> = emu
        .cpu()
        .get_data()
        .mem
        .regions()
        .filter(|r| r.label == "/data/app/libsmc.so")
        .collect();
    assert_eq!(vmas.len(), 1, "restored VMA should coalesce back into one region");
    assert_eq!(vmas[0].perms, Prot::READ | Prot::EXEC);
}

/// Verifies that HLE `memcpy` writing over an already-executed `RWX` code page flushes Unicorn's
/// TB cache even when the guest does NOT call a second `mprotect` afterwards.
#[test]
fn mprotect_rwx_then_hle_memcpy_over_cached_tb_flushes_cache() {
    let mut emu = AndroidEmulatorBuilder::new()
        .build()
        .expect("build emulator");

    let code_base = 0x4110_0000u64;
    let driver_base = 0x4111_0000u64;
    let payload_base = 0x4112_0000u64;
    map_code_page(&mut emu, code_base, PAGE_SIZE, Prot::READ | Prot::EXEC, "[anon:code]");
    map_code_page(&mut emu, driver_base, PAGE_SIZE, Prot::READ | Prot::EXEC, "[anon:driver]");
    map_code_page(&mut emu, payload_base, PAGE_SIZE, Prot::READ | Prot::WRITE, "[anon:payload]");

    let mprotect_addr = alloc_trampoline(&mut emu, "mprotect");
    let memcpy_addr = alloc_trampoline(&mut emu, "memcpy");

    let target_fn = code_base + 0x100;
    let v1 = assemble("mov x0, #0x1111\nret", target_fn).unwrap();
    let v2 = assemble("mov x0, #0x4242\nret", target_fn).unwrap();
    emu.cpu_mut().mem_write(target_fn, &v1).unwrap();
    emu.cpu_mut().mem_write(payload_base, &v2).unwrap();

    // First call caches TB for v1 (`mov x0, #0x1111; ret`)
    assert_eq!(emu.call_address(target_fn, &[]).unwrap(), 0x1111);

    // Driver: mprotect(code_base, 0x1000, RWX) -> memcpy(target_fn, payload_base, 8) -> blr target_fn
    // (No second mprotect! Relies on HLE memcpy flushing exec overlap!)
    let driver_asm = format!(
        "mov x19, x30
         mov x20, #0x{mp_lo:x}
         movk x20, #0x{mp_hi:x}, lsl #16
         mov x0, #0x{cb_lo:x}
         movk x0, #0x{cb_hi:x}, lsl #16
         mov x1, #0x1000
         mov x2, #7
         blr x20
         mov x20, #0x{mc_lo:x}
         movk x20, #0x{mc_hi:x}, lsl #16
         mov x0, #0x{tf_lo:x}
         movk x0, #0x{tf_hi:x}, lsl #16
         mov x1, #0x{pl_lo:x}
         movk x1, #0x{pl_hi:x}, lsl #16
         mov x2, #8
         blr x20
         mov x20, #0x{tf_lo:x}
         movk x20, #0x{tf_hi:x}, lsl #16
         blr x20
         mov x30, x19
         ret",
        mp_lo = mprotect_addr & 0xFFFF,
        mp_hi = (mprotect_addr >> 16) & 0xFFFF,
        mc_lo = memcpy_addr & 0xFFFF,
        mc_hi = (memcpy_addr >> 16) & 0xFFFF,
        cb_lo = code_base & 0xFFFF,
        cb_hi = (code_base >> 16) & 0xFFFF,
        tf_lo = target_fn & 0xFFFF,
        tf_hi = (target_fn >> 16) & 0xFFFF,
        pl_lo = payload_base & 0xFFFF,
        pl_hi = (payload_base >> 16) & 0xFFFF,
    );
    let driver_code = assemble(&driver_asm, driver_base).unwrap();
    emu.cpu_mut().mem_write(driver_base, &driver_code).unwrap();

    let ret = emu.call_address(driver_base, &[]).unwrap();
    assert_eq!(ret, 0x4242, "HLE memcpy onto RWX page must invalidate cached TB");
}

/// Verifies raw `SVC #0` `SYS_MMAP(RW)` -> guest `str` -> `SVC #0` `SYS_MPROTECT(RWX)` (exact-region
/// transition where Unicorn's `readonly` flag does not change!) -> branch & execute -> `/proc/self/maps`.
#[test]
fn svc_mmap_rw_then_mprotect_rwx_flushes_tlb_and_updates_proc_maps() {
    let mut emu = AndroidEmulatorBuilder::new()
        .build()
        .expect("build emulator");

    let driver_base = 0x4120_0000u64;
    map_code_page(&mut emu, driver_base, PAGE_SIZE, Prot::READ | Prot::EXEC, "[anon:driver]");

    let payload = assemble("mov x0, #0x7777\nret", 0).unwrap();
    let insn0 = u32::from_le_bytes(payload[0..4].try_into().unwrap());
    let insn1 = u32::from_le_bytes(payload[4..8].try_into().unwrap());

    // 1. svc SYS_MMAP(0, 0x1000, PROT_READ|PROT_WRITE=3, MAP_PRIVATE|MAP_ANONYMOUS=0x22, -1, 0)
    // 2. Write two ARM64 instructions with guest `str` (warms softmmu RW non-exec TLB entry!)
    // 3. svc SYS_MPROTECT(addr, 0x1000, PROT_READ|PROT_WRITE|PROT_EXEC=7)
    // 4. Call the newly executable page via `blr x19`
    let driver_asm = format!(
        "mov x20, x30
         mov x0, #0
         mov x1, #0x1000
         mov x2, #3
         mov x3, #0x22
         mov x4, #-1
         mov x5, #0
         mov x8, #{sys_mmap}
         svc #0
         mov x19, x0
         mov w9, #0x{i0_lo:x}
         movk w9, #0x{i0_hi:x}, lsl #16
         str w9, [x19]
         mov w10, #0x{i1_lo:x}
         movk w10, #0x{i1_hi:x}, lsl #16
         str w10, [x19, #4]
         mov x0, x19
         mov x1, #0x1000
         mov x2, #7
         mov x8, #{sys_mprotect}
         svc #0
         cbnz x0, fail
         blr x19
         mov x30, x20
         ret
        fail:
         mov x0, #0xBAD0
         mov x30, x20
         ret",
        sys_mmap = SYS_MMAP,
        sys_mprotect = SYS_MPROTECT,
        i0_lo = insn0 & 0xFFFF,
        i0_hi = (insn0 >> 16) & 0xFFFF,
        i1_lo = insn1 & 0xFFFF,
        i1_hi = (insn1 >> 16) & 0xFFFF,
    );
    let driver_code = assemble(&driver_asm, driver_base).unwrap();
    emu.cpu_mut().mem_write(driver_base, &driver_code).unwrap();

    let ret = emu
        .call_address(driver_base, &[])
        .expect("RW -> RWX mprotect via SVC must flush TLB and execute cleanly");
    assert_eq!(ret, 0x7777);

    let maps = emu.cpu().get_data().mem.format_proc_maps();
    assert!(
        maps.contains("rwxp") && maps.contains("[anon:svc_mmap]"),
        "/proc/self/maps should reflect SVC mmap + mprotect(RWX):\n{maps}"
    );
}

/// Verifies Linux ABI edge cases for `mprotect`, `syscall(226)`, `dlsym("mprotect")`, `PROT_NONE`,
/// `PROT_BTI`, unaligned addresses (`EINVAL`), unmapped pages (`ENOMEM`), and `__clear_cache`.
#[test]
fn mprotect_linux_abi_errno_prot_none_bti_and_dlsym() {
    let mut emu = AndroidEmulatorBuilder::new()
        .build()
        .expect("build emulator");

    let page = 0x4130_0000u64;
    let driver_base = 0x4131_0000u64;
    map_code_page(&mut emu, page, PAGE_SIZE, Prot::READ | Prot::WRITE, "[anon:test]");
    map_code_page(&mut emu, driver_base, PAGE_SIZE, Prot::READ | Prot::EXEC, "[anon:drv]");

    // Direct `execute_linux_mprotect` ABI checks
    let rc_unaligned = execute_linux_mprotect(emu.cpu_mut(), page + 0x10, PAGE_SIZE, 7, &mut |d| &mut d.mem);
    assert_eq!(rc_unaligned, EINVAL, "unaligned addr must return -EINVAL");

    let rc_bad_prot = execute_linux_mprotect(emu.cpu_mut(), page, PAGE_SIZE, 0xdead, &mut |d| &mut d.mem);
    assert_eq!(rc_bad_prot, EINVAL, "unknown prot bits must return -EINVAL");

    let rc_grow_conflict = execute_linux_mprotect(
        emu.cpu_mut(),
        page,
        PAGE_SIZE,
        0x0100_0000 | 0x0200_0000 | 1,
        &mut |d| &mut d.mem,
    );
    assert_eq!(rc_grow_conflict, EINVAL, "GROWSDOWN|GROWSUP conflict must return -EINVAL");

    let rc_zero_len = execute_linux_mprotect(emu.cpu_mut(), page, 0, 5, &mut |d| &mut d.mem);
    assert_eq!(rc_zero_len, 0, "zero length on aligned addr must succeed");

    // Partial unmapped range: atomic ENOMEM, original mapped page keeps RW
    let rc_nomem = execute_linux_mprotect(emu.cpu_mut(), page, PAGE_SIZE * 2, 5, &mut |d| &mut d.mem);
    assert_eq!(rc_nomem, ENOMEM, "range hitting unmapped page must return -ENOMEM");
    assert_eq!(
        emu.cpu().get_data().mem.page_perms(page),
        Some(Prot::READ | Prot::WRITE),
        "failed mprotect must not mutate already-mapped page VMA"
    );

    // ARM64 PROT_BTI (0x10) | PROT_READ (1) | PROT_EXEC (4)
    let rc_bti = execute_linux_mprotect(emu.cpu_mut(), page, 128, 0x15, &mut |d| &mut d.mem);
    assert_eq!(rc_bti, 0, "PROT_BTI|PROT_READ|PROT_EXEC must succeed");
    assert_eq!(
        emu.cpu().get_data().mem.page_perms(page),
        Some(Prot::READ | Prot::EXEC)
    );

    // PROT_NONE (0) must genuinely block guest reads (NOT silently turn into RW)
    let rc_none = execute_linux_mprotect(emu.cpu_mut(), page, PAGE_SIZE, 0, &mut |d| &mut d.mem);
    assert_eq!(rc_none, 0);
    assert_eq!(emu.cpu().get_data().mem.page_perms(page), Some(Prot::NONE));

    let read_probe = assemble(
        &format!(
            "mov x0, #0x{:x}\nmovk x0, #0x{:x}, lsl #16\nldr w1, [x0]\nret",
            page & 0xFFFF,
            (page >> 16) & 0xFFFF,
        ),
        driver_base,
    )
    .unwrap();
    emu.cpu_mut().mem_write(driver_base, &read_probe).unwrap();
    assert!(
        emu.call_address(driver_base, &[]).is_err(),
        "reading a PROT_NONE page must fault"
    );

    // Test libc `syscall(226, page, PAGE_SIZE, PROT_READ|PROT_WRITE)` restores readability + errno check on failure
    let syscall_fn = alloc_trampoline(&mut emu, "syscall");
    let errno_fn = alloc_trampoline(&mut emu, "__errno");
    let dlsym_fn = alloc_trampoline(&mut emu, "dlsym");
    let clear_cache_fn = alloc_trampoline(&mut emu, "__clear_cache");

    // 1. syscall(226, page, 0x1000, 3) -> 0
    let ret = emu.call_address(syscall_fn, &[226, page, PAGE_SIZE, 3]).unwrap();
    assert_eq!(ret, 0);
    assert_eq!(
        emu.cpu().get_data().mem.page_perms(page),
        Some(Prot::READ | Prot::WRITE)
    );

    // 2. syscall(226, 0x7777_0000, 0x1000, 3) -> -1 and *__errno() == ENOMEM (12)
    let bad_ret = emu
        .call_address(syscall_fn, &[226, 0x7777_0000, PAGE_SIZE, 3])
        .unwrap();
    assert_eq!(bad_ret, u64::MAX);
    let errno_ptr = emu.call_address(errno_fn, &[]).unwrap();
    let mut err_bytes = [0u8; 4];
    emu.cpu().mem_read(errno_ptr, &mut err_bytes).unwrap();
    assert_eq!(i32::from_le_bytes(err_bytes), 12, "errno must be ENOMEM (12)");

    // 3. dlsym(RTLD_DEFAULT=0, "mprotect") resolves to a live HLE trampoline
    let sym_buf = emu.cpu_mut().get_data_mut().mem.alloc_heap(32).unwrap();
    emu.cpu_mut().mem_write(sym_buf, b"mprotect\0").unwrap();
    let resolved_mprotect = emu.call_address(dlsym_fn, &[0, sym_buf]).unwrap();
    assert_ne!(resolved_mprotect, 0, "dlsym(\"mprotect\") must resolve");
    let rc_dlsym = emu
        .call_address(resolved_mprotect, &[page, PAGE_SIZE, 5])
        .unwrap();
    assert_eq!(rc_dlsym, 0);
    assert_eq!(
        emu.cpu().get_data().mem.page_perms(page),
        Some(Prot::READ | Prot::EXEC)
    );

    // 4. __clear_cache(page, page + 0x1000) succeeds cleanly
    assert_eq!(
        emu.call_address(clear_cache_fn, &[page, page + PAGE_SIZE])
            .unwrap(),
        0
    );
}

/// Builds a minimal AArch64 shared library with TWO `PT_LOAD` segments separated by a 64KB
/// `p_align = 0x10000` gap (matching real Android NDK `.so` layouts like Jiagu/AppSealing).
fn build_gapped_two_segment_elf() -> Vec<u8> {
    let mut img = vec![0u8; 0x3000];
    let put_u16 = |b: &mut [u8], off: usize, v: u16| b[off..off + 2].copy_from_slice(&v.to_le_bytes());
    let put_u32 = |b: &mut [u8], off: usize, v: u32| b[off..off + 4].copy_from_slice(&v.to_le_bytes());
    let put_u64 = |b: &mut [u8], off: usize, v: u64| b[off..off + 8].copy_from_slice(&v.to_le_bytes());

    // ELF64 header
    img[0..4].copy_from_slice(b"\x7fELF");
    img[4] = 2; // ELFCLASS64
    img[5] = 1; // ELFDATA2LSB
    img[6] = 1; // EV_CURRENT
    put_u16(&mut img, 0x10, 3); // ET_DYN
    put_u16(&mut img, 0x12, 183); // EM_AARCH64
    put_u32(&mut img, 0x14, 1);
    put_u64(&mut img, 0x20, 0x40); // e_phoff
    put_u16(&mut img, 0x34, 64); // e_ehsize
    put_u16(&mut img, 0x36, 56); // e_phentsize
    put_u16(&mut img, 0x38, 2); // e_phnum = 2 PT_LOAD

    // PT_LOAD[0]: off=0x000, vaddr=0x000, filesz=0x1000, memsz=0x1000, PF_R|PF_X (5)
    let ph0 = 0x40;
    put_u32(&mut img, ph0, 1); // PT_LOAD
    put_u32(&mut img, ph0 + 4, 5); // PF_R | PF_X
    put_u64(&mut img, ph0 + 8, 0);
    put_u64(&mut img, ph0 + 16, 0);
    put_u64(&mut img, ph0 + 24, 0);
    put_u64(&mut img, ph0 + 32, 0x1000);
    put_u64(&mut img, ph0 + 40, 0x1000);
    put_u64(&mut img, ph0 + 48, 0x10000);

    // PT_LOAD[1]: off=0x1000, vaddr=0x10000 (60KB gap from 0x1000..0x10000!), filesz=0x1000, memsz=0x1000, PF_R|PF_W (6)
    let ph1 = 0x40 + 56;
    put_u32(&mut img, ph1, 1); // PT_LOAD
    put_u32(&mut img, ph1 + 4, 6); // PF_R | PF_W
    put_u64(&mut img, ph1 + 8, 0x1000);
    put_u64(&mut img, ph1 + 16, 0x10000);
    put_u64(&mut img, ph1 + 24, 0x10000);
    put_u64(&mut img, ph1 + 32, 0x1000);
    put_u64(&mut img, ph1 + 40, 0x1000);
    put_u64(&mut img, ph1 + 48, 0x10000);

    // Put a simple `mov x0, #0x99; ret` at offset 0x400 inside PT_LOAD[0]
    let fn_bytes = assemble("mov x0, #0x99\nret", 0x400).unwrap();
    img[0x400..0x408].copy_from_slice(&fn_bytes);

    img
}

/// Verifies Bionic-compatible `PROT_NONE` reservation of inter-`PT_LOAD` alignment gaps so
/// cross-segment `mprotect(base, total_span, RWX)` succeeds atomically instead of failing `-ENOMEM`.
#[test]
fn elf_pt_load_alignment_gap_reserved_for_cross_segment_mprotect() {
    let mut emu = AndroidEmulatorBuilder::new()
        .build()
        .expect("build emulator");
    let elf = build_gapped_two_segment_elf();
    let loaded = emu
        .load_library_bytes("libgapped.so", &elf, false)
        .expect("load gapped ELF");
    let base = loaded.base_addr;

    // Gap [base+0x1000, base+0x10000) is mapped PROT_NONE (matching Bionic ReserveAddressSpace)
    assert_eq!(
        emu.cpu().get_data().mem.page_perms(base + 0x5000),
        Some(Prot::NONE)
    );

    // Whole-image mprotect spanning PT_LOAD[0] + 60KB gap + PT_LOAD[1] must succeed!
    let rc = execute_linux_mprotect(emu.cpu_mut(), base, 0x11000, 7, &mut |d| &mut d.mem);
    assert_eq!(rc, 0, "cross-segment mprotect over PT_LOAD gap must succeed");
    assert_eq!(emu.cpu().get_data().mem.page_perms(base), Some(Prot::ALL));
    assert_eq!(
        emu.cpu().get_data().mem.page_perms(base + 0x5000),
        Some(Prot::ALL)
    );
    assert_eq!(
        emu.cpu().get_data().mem.page_perms(base + 0x10000),
        Some(Prot::ALL)
    );

    // Ensure execution of base + 0x400 still works cleanly after mprotect
    assert_eq!(emu.call_address(base + 0x400, &[]).unwrap(), 0x99);
}

#[cfg(feature = "js")]
#[test]
fn js_mem_protect_and_write_u32_exec_cache_flush() {
    let script = r#"
        const emu = Emu.create();
        const page = emu.mem.alloc(0x4000);
        const aligned = (page + 0xfff) & ~0xfff;
        // Write `mov x0, #0x1234; ret` then make RX and run
        const v1 = emu.mem.asm("mov x0, #0x1234\nret", aligned);
        emu.mem.writeBytes(aligned, v1);
        emu.mem.protect(aligned, 0x1000, "rx");
        const r1 = emu.call(aligned);
        if (r1 !== 0x1234) throw new Error("expected 0x1234, got " + r1);

        // Upgrade to RWX, overwrite first insn via writeU32 (not mem.patch!) -> must flush TB cache!
        emu.mem.protect(aligned, 0x1000, "rwx");
        const v2 = emu.mem.asm("mov x0, #0x5678", aligned);
        const insn = (v2[0] | (v2[1] << 8) | (v2[2] << 16) | (v2[3] << 24)) >>> 0;
        emu.mem.writeU32(aligned, insn);
        const r2 = emu.call(aligned);
        if (r2 !== 0x5678) throw new Error("expected 0x5678 after writeU32 on RWX, got " + r2);

        // Numeric PROT_READ|PROT_EXEC = 5 also works
        emu.mem.protect(aligned, 0x1000, 5);
        emu.mem.flushCache(aligned, 0x1000);
        const r3 = emu.call(aligned);
        if (r3 !== 0x5678) throw new Error("expected 0x5678 after rx, got " + r3);
    "#;
    runidbg_arm64_emu_tracer::script::JsRunner::run_source_with_args(script, &[])
        .expect("JS mem.protect + writeU32 exec cache flush test failed");
}
