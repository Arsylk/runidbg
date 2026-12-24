# TBD: tracing and override variables

Status: parked on 2026-12-23, kept for reference. Not recommended for merging as it is.

Research helpers, all off unless their variable is set:

| Variable | Effect |
|---|---|
| `RUNIDBG_LIBC_TRACE`, `RUNIDBG_LIBC_TRACE_FILTER` | log each library call with arguments, caller and result |
| `RUNIDBG_HLE_DEBUG` | log each dispatched stub |
| `RUNIDBG_MAPS_OVERRIDE`, `RUNIDBG_STATUS_OVERRIDE` | serve a file as `/proc/self/maps` or `/proc/self/status` |
| `RUNIDBG_GUEST_ENV` | extra guest environment entries |
| `RUNIDBG_THREAD_MAX_INSNS`, `RUNIDBG_THREAD_TIMEOUT_US`, `RUNIDBG_THREAD_MAX_TOTAL_RUNS` | thread budgets |

The libc trace is superseded by the call log (`emu.calls`, `runidbg-cli calls`): do not merge that part.

The variables are read on every library call, which is slow. The environment and thread budgets as builder options.

## Patch

Apply from the repository root (extracts the block below):

```sh
sed -n '/^```diff$/,/^```$/p' docs/tbd/DEBUG-HELPERS.md | sed '1d;$d' | git apply --recount -
```

```diff
diff --git a/src/loader/trampoline.rs b/src/loader/trampoline.rs
index 88a8120..7f00bdf 100644
--- a/src/loader/trampoline.rs
+++ b/src/loader/trampoline.rs
@@ -1623,6 +1623,20 @@ impl TrampolineTable {
             for &entry in DEFAULT_ANDROID_ENV {
                 env_ptrs.push(self.alloc_hle_cstr(uc, mem, entry)?);
             }
+            // Extra guest environment entries (general fidelity knob, off by default):
+            // RUNIDBG_GUEST_ENV="KEY=VALUE;KEY2=VALUE2" — appended to the guest `environ` so
+            // getenv() returns them. Needed for packers that read process env set by the launcher
+            // (e.g. Jiagu reads JIAGU_APP_NAME / JIAGU_SO_BASE_NAME, which the zygote/StubApp sets on
+            // a real device but the emulator otherwise lacks).
+            if let Ok(extra) = std::env::var("RUNIDBG_GUEST_ENV") {
+                for entry in extra.split(';') {
+                    let entry = entry.trim();
+                    if entry.is_empty() || !entry.contains('=') {
+                        continue;
+                    }
+                    env_ptrs.push(self.alloc_hle_cstr(uc, mem, entry)?);
+                }
+            }
             env_ptrs.push(0u64);
             let env_array_addr = self.alloc_hle_data(uc, mem, (env_ptrs.len() as u64) * 8, 16)?;
             for (i, ptr) in env_ptrs.iter().enumerate() {
@@ -3115,12 +3129,143 @@ pub fn canonical_so_name(base: &str) -> &str {
     base
 }
 
+/// Best-effort decode a guest pointer as a short printable C string (for the libc tracer).
+fn libc_trace_printable_cstr<B: CpuBackend + ?Sized>(uc: &B, addr: u64) -> Option<String> {
+    if addr == 0 {
+        return None;
+    }
+    let bytes = read_guest_cstr_bytes(uc, addr, 160);
+    if bytes.is_empty() {
+        return None;
+    }
+    if bytes
+        .iter()
+        .all(|&b| b == 0x09 || b == 0x0a || (0x20..0x7f).contains(&b))
+    {
+        Some(String::from_utf8_lossy(&bytes).into_owned())
+    } else {
+        None
+    }
+}
+
+/// Resolve a guest PC to `(module_basename, offset_from_module_base)` using the VMA table, so the
+/// libc tracer can print `libfoo.so+0xoff` like the on-device libclog (module base = lowest start
+/// among the VMAs sharing the PC's region label). Returns `("<unknown>", pc)` when unmapped.
+fn libc_trace_resolve_module(mem: &MemoryManager, pc: u64) -> (String, u64) {
+    let mut label: Option<String> = None;
+    for r in mem.regions() {
+        if r.start <= pc && pc < r.end {
+            let l = r.internal_label();
+            if !l.is_empty() {
+                label = Some(l.to_string());
+            }
+            break;
+        }
+    }
+    let Some(label) = label else {
+        return ("<unknown>".to_string(), pc);
+    };
+    let base = mem
+        .regions()
+        .filter(|r| r.internal_label() == label)
+        .map(|r| r.start)
+        .min()
+        .unwrap_or(0);
+    let short = label.rsplit('/').next().unwrap_or(&label).to_string();
+    (short, pc.saturating_sub(base))
+}
+
+/// libclog-style HLE libc call tracer. Env-gated by `RUNIDBG_LIBC_TRACE=<file>`; writes one line
+/// per dispatched trampoline slot: resolved symbol name, the first four scalar args, any readable
+/// C-string args, and the caller PC resolved to `<module>+0xoff` — mirroring the on-device
+/// `libclog` payload (`fn(args) @ lib!0xoff`). Catches both PLT and `dlsym`-resolved calls because
+/// every libc call lands on its trampoline slot. Optional `RUNIDBG_LIBC_TRACE_FILTER=a,b,c` keeps
+/// only calls whose symbol name contains one of the comma-separated substrings.
+/// Captures the libc-trace line prefix (args, decoded strings, caller) BEFORE the HLE runs, so the
+/// caller can append the return value AFTER `execute_hle_builtin`. Returns `(path, line)` or `None`
+/// when tracing is off / filtered out.
+fn libc_trace_capture<B, D, F>(
+    uc: &mut B,
+    slot_addr: u64,
+    get_state: &mut F,
+) -> Option<(std::ffi::OsString, String)>
+where
+    B: BackendWithData<D> + ?Sized,
+    F: FnMut(&mut D) -> (&mut TrampolineTable, &mut MemoryManager, &mut VirtualFs),
+{
+    let path = std::env::var_os("RUNIDBG_LIBC_TRACE")?;
+    // Read CPU-derived values first (no data borrow held).
+    let x0 = uc.reg_read(RegisterARM64::X0).unwrap_or(0);
+    let x1 = uc.reg_read(RegisterARM64::X1).unwrap_or(0);
+    let x2 = uc.reg_read(RegisterARM64::X2).unwrap_or(0);
+    let x3 = uc.reg_read(RegisterARM64::X3).unwrap_or(0);
+    let lr = uc.reg_read(RegisterARM64::LR).unwrap_or(0);
+    let caller = if lr == crate::cpu::RET_MAGIC_ADDR || lr < 4 {
+        0
+    } else {
+        lr - 4
+    };
+    let s0 = libc_trace_printable_cstr(uc, x0);
+    let s1 = libc_trace_printable_cstr(uc, x1);
+    // Now borrow emulator data for the symbol name + module resolution.
+    let (table, mem, _) = get_state(uc.get_data_mut());
+    let name = table
+        .name_to_addr
+        .iter()
+        .find(|(_, &a)| a == slot_addr)
+        .map(|(n, _)| n.clone())
+        .unwrap_or_else(|| format!("slot_{slot_addr:#x}"));
+    if let Ok(filter) = std::env::var("RUNIDBG_LIBC_TRACE_FILTER") {
+        let keep = filter
+            .split(',')
+            .map(str::trim)
+            .any(|f| !f.is_empty() && name.contains(f));
+        if !keep {
+            return None;
+        }
+    }
+    let handled = table.lookup(slot_addr).is_some();
+    let (modname, modoff) = libc_trace_resolve_module(mem, caller);
+    let mut line = format!("[{name}](x0={x0:#x}, x1={x1:#x}, x2={x2:#x}, x3={x3:#x})");
+    if let Some(s) = s0 {
+        line.push_str(&format!(" a0={s:?}"));
+    }
+    if let Some(s) = s1 {
+        line.push_str(&format!(" a1={s:?}"));
+    }
+    if !handled {
+        line.push_str(" [unimpl]");
+    }
+    line.push_str(&format!(" @ {modname}+{modoff:#x} (pc={caller:#x})"));
+    Some((path, line))
+}
+
+/// Appends the HLE return value (x0) to a captured libc-trace line and writes it.
+fn libc_trace_finish<B: CpuBackend + ?Sized>(
+    uc: &B,
+    captured: Option<(std::ffi::OsString, String)>,
+) {
+    let Some((path, line)) = captured else {
+        return;
+    };
+    use std::io::Write as _;
+    let ret = uc.reg_read(RegisterARM64::X0).unwrap_or(0);
+    if let Ok(mut f) = std::fs::OpenOptions::new()
+        .create(true)
+        .append(true)
+        .open(&path)
+    {
+        let _ = writeln!(f, "{line} -> ret={ret:#x}");
+    }
+}
+
 /// 按槽位地址分发 HLE 跳板（供 Unicorn Code Hook 与非 Unicorn `SVC #0x1001` 外部陷阱循环共用）
 pub fn dispatch_trampoline_slot<B, D, F>(uc: &mut B, slot_addr: u64, get_state: &mut F) -> bool
 where
     B: BackendWithData<D> + ?Sized,
     F: FnMut(&mut D) -> (&mut TrampolineTable, &mut MemoryManager, &mut VirtualFs),
 {
+    let _libc_tc = libc_trace_capture(uc, slot_addr, get_state);
     let action = {
         let (table, _, _) = get_state(uc.get_data_mut());
         if table.is_slot_suppressed(slot_addr) {
@@ -3130,12 +3275,37 @@ where
             table.begin_deferred_attach(slot_addr);
             return false;
         }
-        table.lookup(slot_addr)
+        let r = table.lookup(slot_addr);
+        if let Ok(dbg_path) = std::env::var("RUNIDBG_HLE_DEBUG") {
+            use std::io::Write as _;
+            let nm = table
+                .name_to_addr
+                .iter()
+                .find(|(_, &a)| a == slot_addr)
+                .map(|(n, _)| n.clone())
+                .unwrap_or_default();
+            if let Ok(mut f) = std::fs::OpenOptions::new()
+                .create(true)
+                .append(true)
+                .open(&dbg_path)
+            {
+                let _ = writeln!(
+                    f,
+                    "[HLE] slot={:#x} name={:?} handled={}",
+                    slot_addr,
+                    nm,
+                    r.is_some()
+                );
+            }
+        }
+        r
     };
     let Some(builtin) = action else {
+        libc_trace_finish(uc, _libc_tc);
         return false;
     };
     execute_hle_builtin(uc, builtin, get_state);
+    libc_trace_finish(uc, _libc_tc);
     true
 }
 
@@ -3149,17 +3319,43 @@ where
     B: BackendWithData<D> + ?Sized,
     F: FnMut(&mut D) -> (&mut TrampolineTable, &mut MemoryManager, &mut VirtualFs),
 {
+    let _libc_tc = libc_trace_capture(uc, slot_addr, get_state);
     let action = {
         let (table, _, _) = get_state(uc.get_data_mut());
         if table.is_slot_suppressed(slot_addr) {
             return false;
         }
-        table.lookup(slot_addr)
+        let r = table.lookup(slot_addr);
+        if let Ok(dbg_path) = std::env::var("RUNIDBG_HLE_DEBUG") {
+            use std::io::Write as _;
+            let nm = table
+                .name_to_addr
+                .iter()
+                .find(|(_, &a)| a == slot_addr)
+                .map(|(n, _)| n.clone())
+                .unwrap_or_default();
+            if let Ok(mut f) = std::fs::OpenOptions::new()
+                .create(true)
+                .append(true)
+                .open(&dbg_path)
+            {
+                let _ = writeln!(
+                    f,
+                    "[HLE] slot={:#x} name={:?} handled={}",
+                    slot_addr,
+                    nm,
+                    r.is_some()
+                );
+            }
+        }
+        r
     };
     let Some(builtin) = action else {
+        libc_trace_finish(uc, _libc_tc);
         return false;
     };
     execute_hle_builtin(uc, builtin, get_state);
+    libc_trace_finish(uc, _libc_tc);
     true
 }
 
diff --git a/src/os/threads.rs b/src/os/threads.rs
index 8f92cbf..d23369a 100644
--- a/src/os/threads.rs
+++ b/src/os/threads.rs
@@ -126,14 +126,36 @@ pub struct ThreadBudget {
     pub max_total_runs: usize,
 }
 
+/// Env knob names for raising the per-thread safe-point budget (off by default; general fidelity
+/// control for engines whose init-threads legitimately run long, e.g. staged DEX decryptors).
+pub const THREAD_MAX_INSNS_ENV: &str = "RUNIDBG_THREAD_MAX_INSNS";
+pub const THREAD_TIMEOUT_US_ENV: &str = "RUNIDBG_THREAD_TIMEOUT_US";
+pub const THREAD_MAX_TOTAL_RUNS_ENV: &str = "RUNIDBG_THREAD_MAX_TOTAL_RUNS";
+
+fn env_usize(name: &str, default: usize) -> usize {
+    std::env::var(name)
+        .ok()
+        .and_then(|v| v.trim().parse::<usize>().ok())
+        .filter(|&n| n > 0)
+        .unwrap_or(default)
+}
+
+fn env_u64(name: &str, default: u64) -> u64 {
+    std::env::var(name)
+        .ok()
+        .and_then(|v| v.trim().parse::<u64>().ok())
+        .filter(|&n| n > 0)
+        .unwrap_or(default)
+}
+
 impl Default for ThreadBudget {
     fn default() -> Self {
         Self {
-            max_instructions: 2_000_000,
-            timeout_us: 2_000_000,
+            max_instructions: env_usize(THREAD_MAX_INSNS_ENV, 2_000_000),
+            timeout_us: env_u64(THREAD_TIMEOUT_US_ENV, 2_000_000),
             max_segments: 1024,
             max_threads_per_safe_point: 16,
-            max_total_runs: 256,
+            max_total_runs: env_usize(THREAD_MAX_TOTAL_RUNS_ENV, 256),
         }
     }
 }
diff --git a/src/os/vfs.rs b/src/os/vfs.rs
index a86e528..3fc1440 100644
--- a/src/os/vfs.rs
+++ b/src/os/vfs.rs
@@ -1145,8 +1145,42 @@ impl VirtualFs {
     /// `task_cap`/`task_seccomp`/`cpuset_task_status_allowed`），并按 `kernel_version_tuple()` 裁剪
     /// 随版本引入的字段（`Seccomp_filters` >= 5.9，`SpeculationIndirectBranch` >= 5.15）。
     /// 取值来自模拟器现有状态（pid/uid、FD 表、线程表、信号表、VMA 布局、设备画像），常量均附公开来源。
+    /// Guest-served `/proc/self/maps`. Normally the live emulator VMA layout
+    /// (`MemoryManager::format_proc_maps`). Research override (env-gated, off by default; no effect
+    /// on normal fidelity runs): `RUNIDBG_MAPS_OVERRIDE=<file>` prepends that file's content (a
+    /// real-device Android maps backdrop) ahead of the live guest regions, so environment-keyed
+    /// anti-emulation integrity folds over `/proc/self/maps` see an Android-faithful layout.
+    /// Used only for differential-testing / satisfying such folds; never affects internal
+    /// diagnostics (`format_proc_maps_internal`).
+    fn render_proc_maps_served(&self, mem: &MemoryManager) -> String {
+        let live = mem.format_proc_maps();
+        if let Ok(p) = std::env::var("RUNIDBG_MAPS_OVERRIDE") {
+            if !p.is_empty() {
+                if let Ok(c) = std::fs::read_to_string(&p) {
+                    let mut out = c;
+                    if !out.ends_with('\n') {
+                        out.push('\n');
+                    }
+                    out.push_str(&live);
+                    return out;
+                }
+            }
+        }
+        live
+    }
+
     fn render_proc_status(&self, mem: &MemoryManager, reported_pid: u32) -> String {
         use std::fmt::Write as _;
+        // Research override (env-gated, off by default; no effect on normal fidelity runs):
+        // RUNIDBG_STATUS_OVERRIDE=<file> -> return that file's content verbatim as /proc/self/status.
+        // Used to differential-test / satisfy environment-keyed anti-emulation integrity folds.
+        if let Ok(p) = std::env::var("RUNIDBG_STATUS_OVERRIDE") {
+            if !p.is_empty() {
+                if let Ok(c) = std::fs::read_to_string(&p) {
+                    return c;
+                }
+            }
+        }
         let (kmaj, kmin) = self.kernel_version_tuple();
         let kver = kmaj * 1000 + kmin;
         let uid = self.uid;
@@ -1390,7 +1424,7 @@ impl VirtualFs {
             return ENOENT;
         }
         if path == "/proc/self/maps" {
-            let maps = mem.format_proc_maps().into_bytes();
+            let maps = self.render_proc_maps_served(mem).into_bytes();
             return self.alloc_fd(path, OpenFileKind::Buffer { data: maps, cursor: 0 });
         }
         if path == "/proc/self/status"
@@ -1855,7 +1889,7 @@ impl VirtualFs {
             return Ok((0o100644, data.len() as u64));
         }
         if path == "/proc/self/maps" {
-            return Ok((0o100444, mem.format_proc_maps().len() as u64));
+            return Ok((0o100444, self.render_proc_maps_served(mem).len() as u64));
         }
         if path == "/proc/self/task"
             || path == format!("/proc/self/task/{}", self.pid)
```
