use runidbg_arm64_emu_tracer::emulator::AndroidEmulator;
use runidbg_arm64_emu_tracer::loader::HleBuiltin;
use runidbg_arm64_emu_tracer::os::syscall::{
    SYS_CLOCK_GETRES, SYS_CLOCK_GETTIME, SYS_CLOCK_NANOSLEEP, SYS_NANOSLEEP,
};
use runidbg_arm64_emu_tracer::CpuBackend;

fn mov_imm(reg: u32, imm: u16) -> u32 {
    0xD280_0000 | (u32::from(imm) << 5) | (reg & 0x1F)
}

fn read_timespec(emu: &AndroidEmulator, addr: u64) -> (i64, i64) {
    let mut bytes = [0u8; 16];
    emu.cpu().mem_read(addr, &mut bytes).expect("read timespec");
    let sec = i64::from_le_bytes(bytes[0..8].try_into().unwrap());
    let nsec = i64::from_le_bytes(bytes[8..16].try_into().unwrap());
    (sec, nsec)
}

fn write_timespec(emu: &mut AndroidEmulator, addr: u64, sec: i64, nsec: i64) {
    let mut buf = [0u8; 16];
    buf[0..8].copy_from_slice(&sec.to_le_bytes());
    buf[8..16].copy_from_slice(&nsec.to_le_bytes());
    emu.cpu_mut().mem_write(addr, &buf).expect("write timespec");
}

#[test]
fn test_syscall_nanosecond_clock_freeze_step_res_and_nanosleep() {
    let mut emu = AndroidEmulator::builder()
        .time_nanos(1_735_000_000_123_456_789)
        .clock_step_nanos(0)
        .build()
        .expect("build emu");

    assert_eq!(emu.time_nanos(), 1_735_000_000_123_456_789);

    let code_addr = 0x4000_0000u64;
    let buf_addr = 0x4001_0000u64;
    emu.cpu_mut()
        .mem_map(code_addr, 0x20000, unicorn_engine::unicorn_const::Prot::ALL)
        .expect("map rwx");

    // 1. 测试 clock_gettime(CLOCK_MONOTONIC=1, x0) + clock_getres(CLOCK_MONOTONIC=1, x1) + clock_getres(CLOCK_MONOTONIC_COARSE=6, x2)
    let svc0: u32 = 0xD400_0001;
    let ret: u32 = 0xD65F_03C0;
    let insns: Vec<u32> = vec![
        0xAA00_03F3, // mov x19, x0 (tp_out)
        0xAA01_03F4, // mov x20, x1 (res_fine_out)
        0xAA02_03F5, // mov x21, x2 (res_coarse_out)
        // clock_gettime(1, x19)
        mov_imm(0, 1),
        0xAA13_03E1, // mov x1, x19
        mov_imm(8, SYS_CLOCK_GETTIME as u16),
        svc0,
        // clock_getres(1, x20)
        mov_imm(0, 1),
        0xAA14_03E1, // mov x1, x20
        mov_imm(8, SYS_CLOCK_GETRES as u16),
        svc0,
        // clock_getres(6, x21)
        mov_imm(0, 6),
        0xAA15_03E1, // mov x1, x21
        mov_imm(8, SYS_CLOCK_GETRES as u16),
        svc0,
        // 再次 clock_gettime(0, x19+16) 验证冻结时钟(step=0)读两次完全相等
        mov_imm(0, 0),
        0x9100_4261, // add x1, x19, #16
        mov_imm(8, SYS_CLOCK_GETTIME as u16),
        svc0,
        ret,
    ];
    let code: Vec<u8> = insns.iter().flat_map(|i| i.to_le_bytes()).collect();
    emu.cpu_mut().mem_write(code_addr, &code).unwrap();

    let rc = emu
        .call_address(code_addr, &[buf_addr, buf_addr + 0x40, buf_addr + 0x60])
        .expect("call syscall test");
    assert_eq!(rc, 0);

    // CLOCK_MONOTONIC counts from boot, an hour before.
    assert_eq!(read_timespec(&emu, buf_addr), (3600, 0));
    assert_eq!(
        read_timespec(&emu, buf_addr + 16),
        (1_735_000_000, 123_456_789)
    );
    assert_eq!(read_timespec(&emu, buf_addr + 0x40), (0, 1));
    assert_eq!(read_timespec(&emu, buf_addr + 0x60), (0, 1_000_000));

    // 2. 开启每读 +7ns 步进，并测试 nanosleep(+500ns) 与 clock_nanosleep(TIMER_ABSTIME)
    emu.set_clock_step_nanos(7);
    let sleep_code = code_addr + 0x200;
    let req_rel = buf_addr + 0x100;
    let rem_out = buf_addr + 0x110;
    let req_abs = buf_addr + 0x120;
    write_timespec(&mut emu, req_rel, 0, 500);
    write_timespec(&mut emu, rem_out, 99, 99);
    write_timespec(&mut emu, req_abs, 3600, 3211);

    let insns2: Vec<u32> = vec![
        0xAA00_03F3, // mov x19, x0 (req_rel)
        0xAA01_03F4, // mov x20, x1 (rem_out)
        0xAA02_03F5, // mov x21, x2 (req_abs)
        0xAA03_03F6, // mov x22, x3 (tp_out)
        // nanosleep(req_rel=+500ns, rem_out)
        0xAA13_03E0,
        0xAA14_03E1,
        mov_imm(8, SYS_NANOSLEEP as u16),
        svc0,
        // clock_gettime(1, tp_out) -> 500 + 7
        mov_imm(0, 1),
        0xAA16_03E1,
        mov_imm(8, SYS_CLOCK_GETTIME as u16),
        svc0,
        // clock_nanosleep(CLOCK_MONOTONIC=1, TIMER_ABSTIME=1, req_abs, 0)
        mov_imm(0, 1),
        mov_imm(1, 1),
        0xAA15_03E2,
        mov_imm(3, 0),
        mov_imm(8, SYS_CLOCK_NANOSLEEP as u16),
        svc0,
        // clock_gettime(1, tp_out+16) -> 3211 + 7
        mov_imm(0, 1),
        0x9100_42C1, // add x1, x22, #16
        mov_imm(8, SYS_CLOCK_GETTIME as u16),
        svc0,
        ret,
    ];
    let code2: Vec<u8> = insns2.iter().flat_map(|i| i.to_le_bytes()).collect();
    emu.cpu_mut().mem_write(sleep_code, &code2).unwrap();

    let rc2 = emu
        .call_address(sleep_code, &[req_rel, rem_out, req_abs, buf_addr + 0x200])
        .expect("call nanosleep test");
    assert_eq!(rc2, 0);
    assert_eq!(read_timespec(&emu, rem_out), (0, 0));
    assert_eq!(
        read_timespec(&emu, buf_addr + 0x200),
        (3600, 507)
    );
    assert_eq!(
        read_timespec(&emu, buf_addr + 0x210),
        (3600, 3218)
    );
}

#[test]
fn test_hle_clock_builtins_nanosecond_precision() {
    let mut emu = AndroidEmulator::builder().build().expect("build emu");
    emu.set_time_spec(1_740_000_000, 987_654_321);
    emu.set_clock_step_nanos(0);

    let buf = 0x4001_0000u64;
    emu.cpu_mut()
        .mem_map(buf, 0x1000, unicorn_engine::unicorn_const::Prot::ALL)
        .unwrap();

    let p_gettime = emu
        .register_hle_builtin("clock_gettime", HleBuiltin::ClockGettime)
        .unwrap();
    let p_getres = emu
        .register_hle_builtin("clock_getres", HleBuiltin::ClockGetres)
        .unwrap();
    let p_timespec = emu
        .register_hle_builtin("timespec_get", HleBuiltin::TimespecGet)
        .unwrap();
    let p_nanosleep = emu
        .register_hle_builtin("nanosleep", HleBuiltin::Nanosleep)
        .unwrap();

    assert_eq!(emu.call_address(p_gettime, &[0, buf]).unwrap(), 0);
    assert_eq!(read_timespec(&emu, buf), (1_740_000_000, 987_654_321));

    assert_eq!(emu.call_address(p_getres, &[1, buf + 16]).unwrap(), 0);
    assert_eq!(read_timespec(&emu, buf + 16), (0, 1));

    // nanosleep 123ns -> 987_654_444
    write_timespec(&mut emu, buf + 32, 0, 123);
    assert_eq!(emu.call_address(p_nanosleep, &[buf + 32, 0]).unwrap(), 0);

    // timespec_get(buf+48, TIME_UTC=1) returns 1
    assert_eq!(emu.call_address(p_timespec, &[buf + 48, 1]).unwrap(), 1);
    assert_eq!(read_timespec(&emu, buf + 48), (1_740_000_000, 987_654_444));
}

#[cfg(feature = "js")]
#[test]
fn test_js_lossless_nanosecond_time_and_jni_sync() {
    use runidbg_arm64_emu_tracer::script::JsRunner;

    let script = r#"
        const emu = Emu.create({
            timeNs: 1735000000123456789n,
            clockStepNs: 0n
        });

        if (emu.vfs.getTimeNanos() !== 1735000000123456789n) {
            throw new Error("initial getTimeNanos mismatch: " + emu.vfs.getTimeNanos());
        }

        // 超过 2^53-1 的 JS Number 必须被严格拒绝，防止静默丢纳秒精度
        let rejected = false;
        try {
            emu.vfs.setTimeNanos(1735000000123456789);
        } catch (e) {
            rejected = true;
        }
        if (!rejected) {
            throw new Error("expected unsafe Number to be rejected by setTimeNanos");
        }

        const afterAdv = emu.vfs.advanceTimeNanos(1000n);
        if (afterAdv !== 1735000000123457789n) {
            throw new Error("advanceTimeNanos mismatch: " + afterAdv);
        }

        emu.vfs.setBootTimeNanos(1735000000000000000n);
        const info = emu.vfs.timeInfo();
        if (info.subsecNanos !== 123457789 || info.uptimeNs !== 123457789n || info.clockStepNs !== 0n) {
            throw new Error("timeInfo mismatch: " + JSON.stringify({
                sub: info.subsecNanos,
                up: info.uptimeNs.toString(),
                step: info.clockStepNs.toString()
            }));
        }

        // 验证 JNI System.nanoTime() / System.currentTimeMillis() / SystemClock.elapsedRealtimeNanos() 同步
        const envPtr = emu.jni.envPtr;
        const tbl = emu.mem.readU64(envPtr);
        const fnFindClass = emu.mem.readU64(tbl + 6n * 8n);
        const fnGetStaticMid = emu.mem.readU64(tbl + 113n * 8n);
        const fnCallStaticLong = emu.mem.readU64(tbl + 132n * 8n);
        const ws = (s) => { const p = emu.mem.alloc(s.length + 1); emu.mem.writeCString(p, s); return p; };

        const clsSys = emu.call(fnFindClass, envPtr, ws("java/lang/System"));
        const midNano = emu.call(fnGetStaticMid, envPtr, clsSys, ws("nanoTime"), ws("()J"));
        const midMs = emu.call(fnGetStaticMid, envPtr, clsSys, ws("currentTimeMillis"), ws("()J"));
        emu.call(fnCallStaticLong, envPtr, clsSys, midNano);
        const nanoVal = emu.regs.getBigInt("x0");
        emu.call(fnCallStaticLong, envPtr, clsSys, midMs);
        const msVal = emu.regs.getBigInt("x0");
        if (nanoVal !== 123457789n) {
            throw new Error("System.nanoTime mismatch: " + nanoVal);
        }
        if (msVal !== 1735000000123n) {
            throw new Error("System.currentTimeMillis mismatch: " + msVal);
        }

        const clsClk = emu.call(fnFindClass, envPtr, ws("android/os/SystemClock"));
        const midElapsedNs = emu.call(fnGetStaticMid, envPtr, clsClk, ws("elapsedRealtimeNanos"), ws("()J"));
        emu.call(fnCallStaticLong, envPtr, clsClk, midElapsedNs);
        const elapsedNs = emu.regs.getBigInt("x0");
        if (elapsedNs !== 123457789n) {
            throw new Error("SystemClock.elapsedRealtimeNanos mismatch: " + elapsedNs);
        }

        // 验证显式 bootTimeNs 在后续 setTimeNanos 后保持不变
        emu.vfs.setTimeNanos(1735000001123457789n);
        if (emu.vfs.timeInfo().bootNs !== 1735000000000000000n) {
            throw new Error("explicit bootNs should survive setTimeNanos");
        }

        // 验证 realtimeOffsetNs (支持有符号十六进制字符串) 影响 System.currentTimeMillis 而不影响 System.nanoTime
        emu.vfs.setRealtimeOffsetNs("-0x3b9aca00"); // -1s
        emu.call(fnCallStaticLong, envPtr, clsSys, midNano);
        const nanoAfterOff = emu.regs.getBigInt("x0");
        emu.call(fnCallStaticLong, envPtr, clsSys, midMs);
        const msAfterOff = emu.regs.getBigInt("x0");
        if (nanoAfterOff !== 1123457789n || msAfterOff !== 1735000000123n) {
            throw new Error("realtimeOffsetNs JNI mismatch: nano=" + nanoAfterOff + " ms=" + msAfterOff);
        }

        // 验证非零 clockStepNs 下连续 JNI System.nanoTime() 严格单调递增
        emu.vfs.setClockStepNs(100n);
        emu.call(fnCallStaticLong, envPtr, clsSys, midNano);
        const step1 = emu.regs.getBigInt("x0");
        emu.call(fnCallStaticLong, envPtr, clsSys, midNano);
        const step2 = emu.regs.getBigInt("x0");
        if (step2 - step1 !== 100n) {
            throw new Error("JNI clock step mismatch: " + step1 + " -> " + step2);
        }

        // 边界校验：setTime 进位、溢出拒绝、null/空串拒绝、冲突参数拒绝
        emu.vfs.setTime(0.9999999999);
        if (emu.vfs.getTimeNanos() !== 1000000000n) {
            throw new Error("setTime rounding carry mismatch: " + emu.vfs.getTimeNanos());
        }
        for (const bad of [1e30, null, "", false, []]) {
            let threw = false;
            try { emu.vfs.setTime(bad); } catch (_) { threw = true; }
            if (!threw) throw new Error("expected setTime to reject: " + String(bad));
        }
        for (const badOpts of [
            { timeNs: 1n, realClock: true },
            { timeNs: 1n, timeMs: 2 },
            { realClock: true, useRealClock: false },
            { timeSecs: "" },
            { bootNs: 1n, bootTimeNs: 2n },
            { timeMs: "18446744073710" }
        ]) {
            let threw = false;
            try { Emu.create(badOpts); } catch (_) { threw = true; }
            if (!threw) throw new Error("expected Emu.create to reject conflicting/invalid opts");
        }
        // useRealClock 严格校验 boolean，拒绝 "false"/0/null
        for (const badBool of ["false", 0, null]) {
            let threw = false;
            try { emu.vfs.useRealClock(badBool); } catch (_) { threw = true; }
            if (!threw) throw new Error("expected useRealClock to reject non-boolean: " + String(badBool));
        }
        // setTime({ sec, nsec: null }) 必须与 setTimeSpec(sec, null) 一致报错
        {
            let threw = false;
            try { emu.vfs.setTime({ sec: 1700000000, nsec: null }); } catch (_) { threw = true; }
            if (!threw) throw new Error("expected setTime({ sec, nsec: null }) to throw");
        }
        // Emu.create({ bootNs }) 别名生效 + 有符号 +0x 十六进制偏移
        const emuAlias = Emu.create({
            timeNs: "1735000000500000000",
            bootNs: "1735000000000000000",
            realtimeOffsetNs: "+0x100"
        });
        const aInfo = emuAlias.vfs.timeInfo();
        if (aInfo.bootNs !== 1735000000000000000n || aInfo.uptimeNs !== 500000000n || aInfo.realtimeOffsetNs !== 256n) {
            throw new Error("bootNs / +0x realtimeOffsetNs alias mismatch");
        }
    "#;

    JsRunner::run_source_with_args(script, &[]).expect("JS lossless nanosecond clock test failed");
}

#[test]
fn test_clock_nanosleep_abstime_offset_rem_and_errnos() {
    let mut emu = AndroidEmulator::builder()
        .time_nanos(1_735_000_010_000_000_000)
        .boot_time_nanos(1_735_000_000_000_000_000)
        .realtime_offset_nanos(-5_000_000_000)
        .clock_step_nanos(0)
        .build()
        .expect("build emu");

    let code_addr = 0x4000_0000u64;
    let buf_addr = 0x4001_0000u64;
    emu.cpu_mut()
        .mem_map(code_addr, 0x20000, unicorn_engine::unicorn_const::Prot::ALL)
        .unwrap();

    // 1. HLE clock_nanosleep 错误码 + TIMER_ABSTIME (CLOCK_REALTIME 带负偏移 & rem == req 别名)
    let p_cns = emu
        .register_hle_builtin("clock_nanosleep", HleBuiltin::ClockNanosleep)
        .unwrap();
    let p_cgt = emu
        .register_hle_builtin("clock_gettime", HleBuiltin::ClockGettime)
        .unwrap();

    let req_addr = buf_addr;
    // 目标 realtime = 1_735_000_007.0s (当前 realtime = mono - 5s = 1_735_000_005.0s -> 需快进 +2s)
    write_timespec(&mut emu, req_addr, 1_735_000_007, 0);
    // 无效 / 不支持睡眠的时钟
    assert_eq!(emu.call_address(p_cns, &[3, 0, req_addr, 0]).unwrap(), 22); // EINVAL
    assert_eq!(emu.call_address(p_cns, &[4, 0, req_addr, 0]).unwrap(), 95); // EOPNOTSUPP
    assert_eq!(emu.call_address(p_cns, &[5, 0, req_addr, 0]).unwrap(), 95); // EOPNOTSUPP
    assert_eq!(emu.call_address(p_cns, &[6, 0, req_addr, 0]).unwrap(), 95); // EOPNOTSUPP

    // TIMER_ABSTIME + rem == req 别名：不得清零 req_addr，且 mono 精确推进 +2s
    assert_eq!(
        emu.call_address(p_cns, &[0, 1, req_addr, req_addr]).unwrap(),
        0
    );
    assert_eq!(read_timespec(&emu, req_addr), (1_735_000_007, 0));
    assert_eq!(emu.time_nanos(), 1_735_000_012_000_000_000);

    // CLOCK_BOOTTIME (7) 返回 uptime = mono - boot = 12s
    assert_eq!(emu.call_address(p_cgt, &[7, buf_addr + 0x20]).unwrap(), 0);
    assert_eq!(read_timespec(&emu, buf_addr + 0x20), (12, 0));
    // clock_nanosleep(CLOCK_BOOTTIME=7, TIMER_ABSTIME=1, 15s) -> mono 前进 +3s
    write_timespec(&mut emu, buf_addr + 0x40, 15, 0);
    assert_eq!(
        emu.call_address(p_cns, &[7, 1, buf_addr + 0x40, buf_addr + 0x40])
            .unwrap(),
        0
    );
    assert_eq!(emu.time_nanos(), 1_735_000_015_000_000_000);
    assert_eq!(read_timespec(&emu, buf_addr + 0x40), (15, 0));

    // 2. Syscall: clock_gettime(-1, NULL) -> -EINVAL, clock_gettime(1, NULL) -> -EFAULT (不推进时钟),
    //    nanosleep(&ts, &ts) 别名不破坏 ts
    emu.set_clock_step_nanos(50);
    let before_ns = emu.time_nanos();
    let svc0: u32 = 0xD400_0001;
    let ret: u32 = 0xD65F_03C0;
    // movn x0, #0 (= -1); mov x1, #0; mov x8, #113; svc #0; ret
    let insns_einval = [
        0x9280_0000u32, // movn x0, #0 (-1)
        mov_imm(1, 0),
        mov_imm(8, SYS_CLOCK_GETTIME as u16),
        svc0,
        ret,
    ];
    let code1: Vec<u8> = insns_einval.iter().flat_map(|i| i.to_le_bytes()).collect();
    emu.cpu_mut().mem_write(code_addr, &code1).unwrap();
    assert_eq!(emu.call_address(code_addr, &[]).unwrap() as i64, -22);
    assert_eq!(emu.time_nanos(), before_ns);

    let insns_efault = [
        mov_imm(0, 1),
        mov_imm(1, 0),
        mov_imm(8, SYS_CLOCK_GETTIME as u16),
        svc0,
        ret,
    ];
    let code2: Vec<u8> = insns_efault.iter().flat_map(|i| i.to_le_bytes()).collect();
    emu.cpu_mut().mem_write(code_addr + 0x40, &code2).unwrap();
    assert_eq!(emu.call_address(code_addr + 0x40, &[]).unwrap() as i64, -14);
    assert_eq!(emu.time_nanos(), before_ns);

    // nanosleep(&ts, &ts) 别名：前进 100ns 且不覆盖 ts
    write_timespec(&mut emu, buf_addr + 0x80, 0, 100);
    let insns_alias = [
        0xAA00_03E1, // mov x1, x0
        mov_imm(8, SYS_NANOSLEEP as u16),
        svc0,
        ret,
    ];
    let code3: Vec<u8> = insns_alias.iter().flat_map(|i| i.to_le_bytes()).collect();
    emu.cpu_mut().mem_write(code_addr + 0x80, &code3).unwrap();
    assert_eq!(
        emu.call_address(code_addr + 0x80, &[buf_addr + 0x80]).unwrap(),
        0
    );
    assert_eq!(read_timespec(&emu, buf_addr + 0x80), (0, 100));
    assert_eq!(emu.time_nanos(), before_ns + 100);
}

#[test]
fn test_hle_time_localtime_sleep_and_efault() {
    let mut emu = AndroidEmulator::builder()
        .time_nanos(1_700_000_000_000_000_000)
        .realtime_offset_nanos(3_600_000_000_000) // +1h
        .clock_step_nanos(100)
        .build()
        .expect("build emu");

    let buf = 0x4001_0000u64;
    emu.cpu_mut()
        .mem_map(buf, 0x1000, unicorn_engine::unicorn_const::Prot::ALL)
        .unwrap();

    let p_cgt = emu
        .register_hle_builtin("clock_gettime", HleBuiltin::ClockGettime)
        .unwrap();
    let p_time = emu
        .register_hle_builtin("time", HleBuiltin::Time)
        .unwrap();
    let p_sleep = emu
        .register_hle_builtin("sleep", HleBuiltin::Sleep)
        .unwrap();
    let p_usleep = emu
        .register_hle_builtin("usleep", HleBuiltin::Usleep)
        .unwrap();
    let p_lt = emu
        .register_hle_builtin("localtime_r", HleBuiltin::LocaltimeR)
        .unwrap();

    // NULL tp -> -1 (EFAULT), 不推进时钟
    let t0 = emu.time_nanos();
    assert_eq!(emu.call_address(p_cgt, &[1, 0]).unwrap() as i64, -1);
    assert_eq!(emu.time_nanos(), t0);

    // time() 遵循 realtime_offset_ns (+3600s)
    assert_eq!(emu.call_address(p_time, &[buf]).unwrap(), 1_700_003_600);

    // sleep / usleep 仅取低 32 位 (w0)
    emu.set_clock_step_nanos(0);
    let before_sleep = emu.time_nanos();
    assert_eq!(
        emu.call_address(p_sleep, &[(0xDEAD_BEEFu64 << 32) | 5]).unwrap(),
        0
    );
    assert_eq!(emu.time_nanos(), before_sleep + 5_000_000_000);
    assert_eq!(
        emu.call_address(p_usleep, &[(0xCAFE_BABEu64 << 32) | 250]).unwrap(),
        0
    );
    assert_eq!(emu.time_nanos(), before_sleep + 5_000_250_000);

    // localtime_r: NULL 参数返回 0
    assert_eq!(emu.call_address(p_lt, &[0, buf + 0x40]).unwrap(), 0);
    assert_eq!(emu.call_address(p_lt, &[buf, 0]).unwrap(), 0);

    // 1_700_000_000 -> 2023-11-14 14:13:20 PST on the default device (Tuesday, yday=317)
    emu.cpu_mut()
        .mem_write(buf + 0x10, &1_700_000_000i64.to_le_bytes())
        .unwrap();
    assert_eq!(emu.call_address(p_lt, &[buf + 0x10, buf + 0x40]).unwrap(), buf + 0x40);
    let mut tm = [0u8; 56];
    emu.cpu().mem_read(buf + 0x40, &mut tm).unwrap();
    let rd_i32 = |off: usize| i32::from_le_bytes(tm[off..off + 4].try_into().unwrap());
    assert_eq!(
        (rd_i32(0), rd_i32(4), rd_i32(8), rd_i32(12), rd_i32(16), rd_i32(20), rd_i32(24), rd_i32(28)),
        (20, 13, 14, 14, 10, 123, 2, 317)
    );

    // 闰日 2024-02-29 00:00:00 UTC = 02-28 16:00 PST (1_709_164_800, Wednesday, yday=58)
    emu.cpu_mut()
        .mem_write(buf + 0x10, &1_709_164_800i64.to_le_bytes())
        .unwrap();
    assert_eq!(emu.call_address(p_lt, &[buf + 0x10, buf + 0x40]).unwrap(), buf + 0x40);
    emu.cpu().mem_read(buf + 0x40, &mut tm).unwrap();
    let rd_i32 = |off: usize| i32::from_le_bytes(tm[off..off + 4].try_into().unwrap());
    assert_eq!(
        (rd_i32(0), rd_i32(4), rd_i32(8), rd_i32(12), rd_i32(16), rd_i32(20), rd_i32(24), rd_i32(28)),
        (0, 0, 16, 28, 1, 124, 3, 58)
    );
}

#[test]
fn test_real_clock_advance_tape_nclk_and_tt_jni_determinism() {
    use runidbg_arm64_emu_tracer::backend::BackendKind;
    use runidbg_arm64_emu_tracer::jni::JNI_ENV_BASE;
    use runidbg_arm64_emu_tracer::timetravel::{RecordConfig, TimeTravelPlayer};

    // 1. use_real_clock + advance_time_nanos 保持快进且切回虚拟时钟不回退
    let mut emu = AndroidEmulator::builder()
        .use_real_clock(true)
        .build()
        .expect("build real clock emu");
    let t_real0 = emu.time_nanos();
    let t_real1 = emu.advance_time_nanos(5_000_000_000);
    assert!(t_real1 >= t_real0 + 5_000_000_000);
    assert!(emu.time_nanos() >= t_real1);
    emu.set_use_real_clock(false);
    assert!(emu.time_nanos() >= t_real1);

    // 2. .rtape NCLK 扩展往返（保留非默认 clock_step_ns 与负 realtime_offset_ns）
    let emu2 = AndroidEmulator::builder()
        .time_nanos(1_735_000_100_987_654_321)
        .boot_time_nanos(1_735_000_000_000_000_000)
        .clock_step_nanos(333)
        .realtime_offset_nanos(-12_345_678)
        .build()
        .expect("build tape emu");
    let tmp_tape = std::env::temp_dir().join(format!("runidbg_nclk_test_{}.rtape", std::process::id()));
    emu2.save_tape(&tmp_tape, "nclk_cp").expect("save tape");
    let (restored, _) =
        AndroidEmulator::from_tape(&tmp_tape, BackendKind::Unicorn).expect("from tape");
    assert_eq!(restored.time_nanos(), 1_735_000_100_987_654_321);
    assert_eq!(restored.vfs().boot_clock_ns, 1_735_000_000_000_000_000);
    assert_eq!(restored.vfs().clock_step_nanos(), 333);
    assert_eq!(restored.vfs().realtime_offset_ns, -12_345_678);
    let _ = std::fs::remove_file(&tmp_tape);

    // 3. TimeTravel: capture_jni=false + use_real_clock=true 下 JNI System.nanoTime() 回放 100% 确定性
    //    且 Live Fork 退出回滚关键帧时保留 boot_clock_ns
    let mut tt_emu = AndroidEmulator::builder()
        .use_real_clock(true)
        .boot_time_nanos(1_700_000_000_000_000_000)
        .build()
        .expect("build tt emu");
    let env_ptr = JNI_ENV_BASE;
    let vtable = {
        let mut b = [0u8; 8];
        tt_emu.cpu().mem_read(env_ptr, &mut b).unwrap();
        u64::from_le_bytes(b)
    };
    let read_slot = |emu: &AndroidEmulator, slot: u64| -> u64 {
        let mut b = [0u8; 8];
        emu.cpu().mem_read(vtable + slot * 8, &mut b).unwrap();
        u64::from_le_bytes(b)
    };
    let fn_find_class = read_slot(&tt_emu, 6);
    let fn_get_static_mid = read_slot(&tt_emu, 113);
    let fn_call_static_long = read_slot(&tt_emu, 132);

    let code_addr = 0x4000_0000u64;
    let data_addr = 0x4001_0000u64;
    {
        use runidbg_arm64_emu_tracer::backend::BackendWithData;
        use unicorn_engine::unicorn_const::Prot;
        let mut mem = std::mem::replace(
            &mut tt_emu.cpu_mut().get_data_mut().mem,
            runidbg_arm64_emu_tracer::memory::MemoryManager::new(0, 0),
        );
        mem.map_labeled(
            tt_emu.cpu_mut(),
            code_addr,
            0x1000,
            Prot::READ | Prot::EXEC,
            "[tt_clk:code]",
            0,
        )
        .unwrap();
        mem.map_labeled(
            tt_emu.cpu_mut(),
            data_addr,
            0x1000,
            Prot::READ | Prot::WRITE,
            "[tt_clk:data]",
            0,
        )
        .unwrap();
        tt_emu.cpu_mut().get_data_mut().mem = mem;
    }
    let write_cstr = |emu: &mut AndroidEmulator, addr: u64, s: &str| {
        let mut bytes = s.as_bytes().to_vec();
        bytes.push(0);
        emu.cpu_mut().mem_write(addr, &bytes).unwrap();
    };
    write_cstr(&mut tt_emu, data_addr, "java/lang/System");
    write_cstr(&mut tt_emu, data_addr + 0x40, "nanoTime");
    write_cstr(&mut tt_emu, data_addr + 0x80, "()J");
    let cls_sys = tt_emu
        .call_address(fn_find_class, &[env_ptr, data_addr])
        .unwrap();
    let mid_nano = tt_emu
        .call_address(
            fn_get_static_mid,
            &[env_ptr, cls_sys, data_addr + 0x40, data_addr + 0x80],
        )
        .unwrap();

    // 简单 ARM64 函数：调用一次 System.nanoTime()，结果存入 [x4] 并返回 x0
    // 参数: x0=env, x1=cls, x2=mid, x3=fn_call_static_long, x4=out_ptr
    let insns: [u32; 7] = [
        0xA9BE_7BFD, // stp x29, x30, [sp, #-32]!
        0xF900_0BF3, // str x19, [sp, #16]
        0xAA04_03F3, // mov x19, x4
        0xD63F_0060, // blr x3
        0xF900_0260, // str x0, [x19]
        0xF940_0BF3, // ldr x19, [sp, #16]
        0xA8C2_7BFD, // ldp x29, x30, [sp], #32
    ];
    let mut code: Vec<u8> = insns.iter().flat_map(|i| i.to_le_bytes()).collect();
    code.extend_from_slice(&0xD65F_03C0u32.to_le_bytes()); // ret
    tt_emu.cpu_mut().mem_write(code_addr, &code).unwrap();

    let tmp_tt = std::env::temp_dir().join(format!("runidbg_tt_jni_clk_{}.rtape", std::process::id()));
    tt_emu
        .start_time_travel_record(RecordConfig {
            keyframe_interval: 1000,
            max_insns: 0,
            capture_jni: false,
        })
        .expect("start tt record");
    let recorded_ns = tt_emu
        .call_address(
            code_addr,
            &[env_ptr, cls_sys, mid_nano, fn_call_static_long, data_addr + 0x100],
        )
        .expect("recorded call");
    tt_emu
        .stop_time_travel_record(&tmp_tt)
        .expect("stop tt record");

    let mut player = TimeTravelPlayer::open(&tmp_tt).expect("open tt player");
    let end_insn = player.total_insns();
    player.seek_insn(end_insn).expect("seek end");
    let mut out_bytes = [0u8; 8];
    player
        .emu()
        .cpu()
        .mem_read(data_addr + 0x100, &mut out_bytes)
        .unwrap();
    let replayed_ns = u64::from_le_bytes(out_bytes);
    assert_eq!(replayed_ns, recorded_ns);

    // Live Fork 退出后恢复 keyframe 应保留原始 boot_clock_ns
    let orig_boot = player.emu().vfs().boot_clock_ns;
    assert_eq!(orig_boot, 1_700_000_000_000_000_000);
    player.seek_insn(0).expect("seek 0");
    player.enter_live_fork();
    let _ = player.step_forward(1);
    player.seek_insn(end_insn).expect("seek end after fork");
    assert_eq!(player.emu().vfs().boot_clock_ns, orig_boot);
    let _ = std::fs::remove_file(&tmp_tt);
}

#[test]
fn test_round2_audit_regressions_snapshot_localtime_zone_abstime_and_jni_date() {
    use runidbg_arm64_emu_tracer::backend::BackendKind;
    use runidbg_arm64_emu_tracer::jni::JNI_ENV_BASE;

    // 1. AndroidEmulatorBuilder: time_nanos().use_real_clock(true) 必须保留 real_clock=true
    let emu_real = AndroidEmulator::builder()
        .time_secs(1_700_000_000)
        .use_real_clock(true)
        .build()
        .expect("build real");
    assert!(emu_real.vfs().use_real_clock);

    // 2. set_use_real_clock 幂等与切换不回退单调时钟/uptime
    let mut emu_sw = AndroidEmulator::builder()
        .use_real_clock(true)
        .build()
        .expect("build sw");
    let t_adv = emu_sw.advance_time_nanos(500_000_000_000); // +500s
    let up_before = emu_sw.vfs().uptime_nanos();
    assert!(up_before >= 4_100_000_000_000);
    // true -> true 幂等：不得清零 real_clock_advance_ns 导致回退
    emu_sw.set_use_real_clock(true);
    assert!(emu_sw.time_nanos() >= t_adv);
    // true -> false：不得把 boot_clock_ns 重置回 now - 3600s 导致 uptime 从 4100s 倒退回 3600s
    emu_sw.set_use_real_clock(false);
    assert!(emu_sw.time_nanos() >= t_adv);
    assert!(emu_sw.vfs().uptime_nanos() >= up_before);

    // 3. EmuSnapshot 必须完整快照并回滚全部 VFS 时钟字段
    let mut emu = AndroidEmulator::builder()
        .time_nanos(1_735_000_000_111_222_333)
        .boot_time_nanos(1_735_000_000_000_000_000)
        .clock_step_nanos(42)
        .realtime_offset_nanos(-1_000_000_000)
        .build()
        .expect("build snap emu");
    let snap = emu.capture_snapshot().expect("capture snap");
    emu.advance_time_nanos(9_999_999_999);
    emu.set_clock_step_nanos(999);
    emu.set_realtime_offset_nanos(123_456);
    emu.set_use_real_clock(true);
    emu.restore_snapshot(&snap).expect("restore snap");
    assert_eq!(emu.time_nanos(), 1_735_000_000_111_222_333);
    assert_eq!(emu.vfs().boot_clock_ns, 1_735_000_000_000_000_000);
    assert_eq!(emu.vfs().clock_step_nanos(), 42);
    assert_eq!(emu.vfs().realtime_offset_ns, -1_000_000_000);
    assert!(!emu.vfs().use_real_clock);

    // 4. .rtape 默认磁带还原后不误锁 boot_clock_explicit；实钟 + advance 磁带保留 real_clock_advance_ns 与显式 boot_clock_ns
    let tmp_def = std::env::temp_dir().join(format!("runidbg_def_bclk_{}.rtape", std::process::id()));
    let emu_def = AndroidEmulator::builder().build().expect("def");
    emu_def.save_tape(&tmp_def, "def").expect("save def");
    let (mut rest_def, _) =
        AndroidEmulator::from_tape(&tmp_def, BackendKind::Unicorn).expect("from def");
    rest_def.set_time_secs(1_750_000_000);
    assert_eq!(rest_def.vfs().uptime_nanos(), 3600 * 1_000_000_000);
    let _ = std::fs::remove_file(&tmp_def);

    let tmp_xclk = std::env::temp_dir().join(format!("runidbg_xclk_{}.rtape", std::process::id()));
    let mut emu_x = AndroidEmulator::builder()
        .use_real_clock(true)
        .boot_time_nanos(1_700_000_000_000_000_000)
        .build()
        .expect("build xclk");
    let t_x = emu_x.advance_time_nanos(600_000_000_000);
    emu_x.save_tape(&tmp_xclk, "xclk").expect("save xclk");
    let (rest_x, _) =
        AndroidEmulator::from_tape(&tmp_xclk, BackendKind::Unicorn).expect("from xclk");
    assert_eq!(rest_x.vfs().boot_clock_ns, 1_700_000_000_000_000_000);
    assert!(rest_x.time_nanos() >= t_x);
    let _ = std::fs::remove_file(&tmp_xclk);

    // 5. clock_nanosleep: 先校验 clk_id（CLOCK_MONOTONIC_RAW + NULL req -> EOPNOTSUPP 95），
    //    以及负 realtime_offset 截断为 0 时的 i128 无截断差值推进
    let buf = 0x4001_0000u64;
    emu.cpu_mut()
        .mem_map(buf, 0x2000, unicorn_engine::unicorn_const::Prot::ALL)
        .unwrap();
    let p_cns = emu
        .register_hle_builtin("clock_nanosleep", HleBuiltin::ClockNanosleep)
        .unwrap();
    let p_lt = emu
        .register_hle_builtin("localtime_r", HleBuiltin::LocaltimeR)
        .unwrap();
    assert_eq!(emu.call_address(p_cns, &[4, 0, 0, 0]).unwrap(), 95); // EOPNOTSUPP before EFAULT

    emu.set_time_nanos(10_000_000_000); // 10s
    emu.set_realtime_offset_nanos(-20_000_000_000); // realtime = -10s (clamped to 0)
    write_timespec(&mut emu, buf, 5, 0); // target realtime = 5s -> true delta = 15s -> mono = 25s
    assert_eq!(emu.call_address(p_cns, &[0, 1, buf, 0]).unwrap(), 0);
    assert_eq!(emu.time_nanos(), 25_000_000_000);

    // 6. LocaltimeR: tm_zone 指向设备时区名 "PST\0" + 极端 time_t 返回 NULL(0) (EOVERFLOW)
    emu.cpu_mut()
        .mem_write(buf + 0x20, &1_700_000_000i64.to_le_bytes())
        .unwrap();
    assert_eq!(emu.call_address(p_lt, &[buf + 0x20, buf + 0x40]).unwrap(), buf + 0x40);
    let mut tm = [0u8; 56];
    emu.cpu().mem_read(buf + 0x40, &mut tm).unwrap();
    let zone_ptr = u64::from_le_bytes(tm[48..56].try_into().unwrap());
    assert_ne!(zone_ptr, 0, "tm_zone must not be NULL");
    let mut zone_str = [0u8; 4];
    emu.cpu().mem_read(zone_ptr, &mut zone_str).unwrap();
    assert_eq!(&zone_str, b"PST\0");

    // i64::MAX -> EOVERFLOW, returns NULL
    emu.cpu_mut()
        .mem_write(buf + 0x20, &i64::MAX.to_le_bytes())
        .unwrap();
    assert_eq!(emu.call_address(p_lt, &[buf + 0x20, buf + 0x40]).unwrap(), 0);

    // 7. JNI AllocObject("java/util/Date") + CallVoidMethod("<init>") 正确初始化与缓存
    emu.set_time_nanos(1_735_000_000_000_000_000);
    emu.set_realtime_offset_nanos(0);
    emu.set_clock_step_nanos(10_000_000); // +10ms per read
    let env_ptr = JNI_ENV_BASE;
    let vtable = {
        let mut b = [0u8; 8];
        emu.cpu().mem_read(env_ptr, &mut b).unwrap();
        u64::from_le_bytes(b)
    };
    let slot = |e: &AndroidEmulator, idx: u64| -> u64 {
        let mut b = [0u8; 8];
        e.cpu().mem_read(vtable + idx * 8, &mut b).unwrap();
        u64::from_le_bytes(b)
    };
    let fn_find = slot(&emu, 6);
    let fn_alloc = slot(&emu, 27);
    let fn_get_mid = slot(&emu, 33);
    let fn_call_long = slot(&emu, 52);
    let fn_call_void = slot(&emu, 61);
    let wc = |e: &mut AndroidEmulator, off: u64, s: &str| {
        let mut v = s.as_bytes().to_vec();
        v.push(0);
        e.cpu_mut().mem_write(buf + off, &v).unwrap();
        buf + off
    };
    let s_date = wc(&mut emu, 0x200, "java/util/Date");
    let s_init = wc(&mut emu, 0x240, "<init>");
    let s_sig0 = wc(&mut emu, 0x260, "()V");
    let s_sig_j = wc(&mut emu, 0x280, "(J)V");
    let s_get_time = wc(&mut emu, 0x2A0, "getTime");
    let s_sig_get = wc(&mut emu, 0x2C0, "()J");

    let cls_date = emu.call_address(fn_find, &[env_ptr, s_date]).unwrap();
    let mid_init0 = emu.call_address(fn_get_mid, &[env_ptr, cls_date, s_init, s_sig0]).unwrap();
    let mid_init_j = emu.call_address(fn_get_mid, &[env_ptr, cls_date, s_init, s_sig_j]).unwrap();
    let mid_get = emu.call_address(fn_get_mid, &[env_ptr, cls_date, s_get_time, s_sig_get]).unwrap();

    // AllocObject + <init>(J)V 显式时间戳
    let d1 = emu.call_address(fn_alloc, &[env_ptr, cls_date]).unwrap();
    emu.call_address(fn_call_void, &[env_ptr, d1, mid_init_j, 1_700_123_456_000]).unwrap();
    assert_eq!(emu.call_address(fn_call_long, &[env_ptr, d1, mid_get]).unwrap(), 1_700_123_456_000);

    // AllocObject + <init>()V 采样一次并缓存，连续两次 getTime() 返回同一值
    let d2 = emu.call_address(fn_alloc, &[env_ptr, cls_date]).unwrap();
    emu.call_address(fn_call_void, &[env_ptr, d2, mid_init0]).unwrap();
    let g1 = emu.call_address(fn_call_long, &[env_ptr, d2, mid_get]).unwrap();
    let g2 = emu.call_address(fn_call_long, &[env_ptr, d2, mid_get]).unwrap();
    assert_eq!(g1, 1_735_000_000_010);
    assert_eq!(g2, g1);
}
