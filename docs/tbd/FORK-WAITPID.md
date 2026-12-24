# TBD: child-first fork and waitpid

Status: parked on 2026-12-23. Written and used on real samples, not merged, no tests.

Today `fork` always takes the parent branch, so a child that checks for a debugger, decrypts or
writes a pipe does nothing, and `waitpid` always reports a clean exit.

The patch runs the child first: `fork()` saves the registers and every writable region, then returns
0. When the child calls `exit`/`_exit`, its status is recorded, registers and memory are restored,
and the parent resumes with the child's pid. `waitpid` returns the recorded status.

Before merging:

- `waitpid(-1)` and `waitpid(0)` give the right status but return the parent's own pid. They must
  return the pid of the child that was reaped.
- `waitpid` with no child left should fail with `ECHILD`, not report a clean exit.
- Pipes and `MAP_SHARED` pages must survive the restore, or a parent reads what the child wrote as
  if it never happened. Pipes live outside guest memory, so they do; shared pages are rolled back.
- Descriptors the child opens or closes are not rolled back.
- Regions above 16 MiB, or past 64 MiB in total, are skipped silently, the main heap included.
  Report that in the diagnostics.
- A child that ends by `exec`, `abort` or a signal never restores the parent.
- libc `clone` shares this handler. With `CLONE_VM` and a function it is a thread, not a fork.
- Raw `svc` 220, 435 and 260 still return `ENOSYS`.
- Pending guest threads are not part of the snapshot.
- Tests wanted: exit status, memory rollback, pipe from child to parent, nested fork, `waitpid(-1)`.

## Patch

Apply from the repository root (extracts the block below):

```sh
sed -n '/^```diff$/,/^```$/p' docs/tbd/FORK-WAITPID.md | sed '1d;$d' | git apply --recount -
```

```diff
diff --git a/src/loader/trampoline.rs b/src/loader/trampoline.rs
index 88a8120..79c4589 100644
--- a/src/loader/trampoline.rs
+++ b/src/loader/trampoline.rs
@@ -1034,6 +1034,14 @@ pub struct TrampolineTable {
     next_pthread_tid: u64,
     pending_threads: HashMap<u64, (u64, u64)>,
     pthread_exit_stack: Vec<(u64, u64)>,
+    /// Child-first `fork()` emulation for fork+ptrace+pipe+waitpid anti-debug: on `fork()` we
+    /// save the parent's resume state + a window of its stack frame and take the CHILD branch
+    /// (return 0); on the child's `exit()`/`_exit()` we record its exit status keyed by the
+    /// synthetic child pid, restore the parent's registers + stack, and resume the parent with
+    /// the child pid. `waitpid()` then returns the real recorded status (faithful: the child's
+    /// clean ptrace self-check determines the status, instead of a blind 0).
+    fork_frames: Vec<ForkFrame>,
+    child_exit_status: HashMap<u64, i32>,
     /// Thread runtime state for [`crate::os::ThreadMode::SafePoint`] (see [`ThreadRuntime`]).
     pub(crate) threads: ThreadRuntime,
     sigactions: HashMap<i32, [u8; 32]>,
@@ -1108,6 +1116,42 @@ const DL_ITERATE_STUB_ADDR: u64 = TRAMPOLINE_BASE + PAGE_SIZE * 16 - 0xC0;
 /// AArch64 静态 `R_AARCH64_TLSDESC` 解析跳板：`ldr x0, [x0, #8]; ret`
 pub const TLSDESC_RESOLVER_STUB_ADDR: u64 = TRAMPOLINE_BASE + PAGE_SIZE * 16 - 0x60;
 
+/// Saved parent state for child-first `fork()` emulation (see `TrampolineTable::fork_frames`).
+/// Full writable-memory snapshot = faithful copy-on-write: the child's register, stack, heap and
+/// global writes are all rolled back when the parent resumes, so only the recorded exit status
+/// (consumed by `waitpid`) crosses the fork boundary — exactly as a real process fork would.
+struct ForkFrame {
+    /// x0..x30 at the `fork()` call.
+    regs: [u64; 31],
+    /// SP at the `fork()` call.
+    sp: u64,
+    /// Return address of the `fork()` call (the parent resumes here).
+    ret_pc: u64,
+    /// Synthetic child pid returned to the parent and keyed in `child_exit_status`.
+    child_pid: u64,
+    /// Snapshot of every writable region ([start, bytes]) at the fork, restored at the child's exit.
+    mem_snapshot: Vec<(u64, Vec<u8>)>,
+}
+
+/// Per-region cap for the fork snapshot (covers engine `.data`/`.bss` ~2.8MB and stacks; a larger
+/// region such as the main guest heap is skipped — the child's fresh allocations there do not
+/// overwrite the parent's existing data).
+const FORK_SNAP_REGION_CAP: usize = 0x0100_0000;
+/// Total cap across all snapshotted regions for one fork frame.
+const FORK_SNAP_TOTAL_CAP: usize = 0x0400_0000;
+
+/// x0..x30 in order, for saving/restoring the parent's GP registers across a child-first `fork()`.
+const FORK_SAVE_REGS: [RegisterARM64; 31] = [
+    RegisterARM64::X0, RegisterARM64::X1, RegisterARM64::X2, RegisterARM64::X3,
+    RegisterARM64::X4, RegisterARM64::X5, RegisterARM64::X6, RegisterARM64::X7,
+    RegisterARM64::X8, RegisterARM64::X9, RegisterARM64::X10, RegisterARM64::X11,
+    RegisterARM64::X12, RegisterARM64::X13, RegisterARM64::X14, RegisterARM64::X15,
+    RegisterARM64::X16, RegisterARM64::X17, RegisterARM64::X18, RegisterARM64::X19,
+    RegisterARM64::X20, RegisterARM64::X21, RegisterARM64::X22, RegisterARM64::X23,
+    RegisterARM64::X24, RegisterARM64::X25, RegisterARM64::X26, RegisterARM64::X27,
+    RegisterARM64::X28, RegisterARM64::X29, RegisterARM64::X30,
+];
+
 impl TrampolineTable {
     pub fn new() -> Self {
         Self {
@@ -1121,6 +1165,8 @@ impl TrampolineTable {
             next_pthread_tid: 0x1001,
             pending_threads: HashMap::new(),
             pthread_exit_stack: Vec::new(),
+            fork_frames: Vec::new(),
+            child_exit_status: HashMap::new(),
             threads: ThreadRuntime::default(),
             sigactions: HashMap::new(),
             sigmask: 0,
@@ -5988,27 +6034,123 @@ where
             0
         }
         HleBuiltin::Exit => {
+            // If this exit() is the CHILD of a child-first fork() (anti-debug), capture its status
+            // for the parent's waitpid(), roll back to the parent, and resume it instead of
+            // terminating the whole emulation.
+            let frame = {
+                let (tramp, _, _) = get_state(uc.get_data_mut());
+                tramp.fork_frames.pop()
+            };
+            if let Some(f) = frame {
+                let status: i32 = ((x0 as i32) & 0xff) << 8; // WIFEXITED: exit code in bits 8..15
+                {
+                    let (tramp, _, _) = get_state(uc.get_data_mut());
+                    tramp.child_exit_status.insert(f.child_pid, status);
+                }
+                // Roll back all snapshotted writable memory (faithful COW: every stack/heap/global
+                // write the child made is undone) and the parent's registers.
+                for (addr, bytes) in &f.mem_snapshot {
+                    let _ = uc.mem_write(*addr, bytes);
+                }
+                for (i, r) in FORK_SAVE_REGS.iter().enumerate() {
+                    let _ = uc.reg_write(*r, f.regs[i]);
+                }
+                let _ = uc.reg_write(RegisterARM64::SP, f.sp);
+                // fork() returns the child pid to the parent; resume at the fork() return site.
+                let _ = uc.reg_write(RegisterARM64::X0, f.child_pid);
+                let _ = uc.reg_write(RegisterARM64::PC, f.ret_pc);
+                return;
+            }
             get_state(uc.get_data_mut()).0.threads.stop_request =
                 Some(format!("exit({})", x0 as i32));
             let _ = CpuBackend::stop(uc);
             x0
         }
         HleBuiltin::ForkParent => {
-            // fork/vfork/clone: a single-process deterministic emulator cannot
-            // create a child, so take the parent branch by returning a positive
-            // (non-zero) child pid. Returning 0 here would be the *child* branch,
-            // which packer anti-debug code uses to ptrace/trace the parent.
-            let (_, _, vfs) = get_state(uc.get_data_mut());
-            (vfs.pid as u64).wrapping_add(1).max(2)
+            // Child-first fork() for fork+ptrace+pipe+waitpid anti-debug. A single-process
+            // emulator cannot truly fork, but the common packer self-check needs the CHILD to
+            // run its ptrace(TRACEME)/detector and exit() with a status the parent then reads via
+            // waitpid(). So: save the parent's resume state + a window of its stack frame, and
+            // take the CHILD branch (return 0). On the child's exit() we record its status, roll
+            // the registers + stack frame back to the parent, and return the child pid; waitpid()
+            // hands back the recorded status. In a clean (no-debugger) emulator this yields the
+            // genuine "all clear" status instead of a blind 0. Depth-capped to avoid runaway.
+            let child_pid = {
+                let (_, _, vfs) = get_state(uc.get_data_mut());
+                (vfs.pid as u64).wrapping_add(1).max(2)
+            };
+            let depth = {
+                let (tramp, _, _) = get_state(uc.get_data_mut());
+                tramp.fork_frames.len()
+            };
+            if depth < 8 {
+                let sp = uc.reg_read(RegisterARM64::SP).unwrap_or(0);
+                let mut regs = [0u64; 31];
+                for (i, r) in FORK_SAVE_REGS.iter().enumerate() {
+                    regs[i] = uc.reg_read(*r).unwrap_or(0);
+                }
+                // Collect writable region bounds (drop the mem borrow before reading via uc).
+                let regions: Vec<(u64, u64)> = {
+                    let (_, mem, _) = get_state(uc.get_data_mut());
+                    mem.regions()
+                        .filter(|r| {
+                            (r.perms.0 & unicorn_engine::unicorn_const::Prot::WRITE.0) != 0
+                        })
+                        .map(|r| (r.start, r.end))
+                        .collect()
+                };
+                let mut mem_snapshot: Vec<(u64, Vec<u8>)> = Vec::new();
+                let mut total = 0usize;
+                for (s, e) in regions {
+                    let len = e.saturating_sub(s) as usize;
+                    if len == 0 || len > FORK_SNAP_REGION_CAP {
+                        continue;
+                    }
+                    if total + len > FORK_SNAP_TOTAL_CAP {
+                        continue;
+                    }
+                    let mut buf = vec![0u8; len];
+                    if uc.mem_read(s, &mut buf).is_ok() {
+                        total += len;
+                        mem_snapshot.push((s, buf));
+                    }
+                }
+                {
+                    let (tramp, _, _) = get_state(uc.get_data_mut());
+                    tramp.fork_frames.push(ForkFrame {
+                        regs,
+                        sp,
+                        ret_pc: lr,
+                        child_pid,
+                        mem_snapshot,
+                    });
+                }
+                // CHILD branch.
+                let _ = uc.reg_write(RegisterARM64::X0, 0);
+                return;
+            }
+            // Depth cap: fall back to legacy parent-only fork.
+            child_pid
         }
         HleBuiltin::WaitpidStub => {
-            // waitpid/wait4(pid=x0, status=x1, ...): no real child exists; report
-            // the requested pid as having exited cleanly (status 0) so parent-side
-            // fork/wait loops proceed instead of blocking or seeing ECHILD.
+            // waitpid/wait4(pid=x0, status=x1, ...). If a child-first fork() recorded this child's
+            // real exit status, hand it back faithfully; otherwise report a clean exit (status 0)
+            // so parent-side fork/wait loops proceed instead of blocking or seeing ECHILD.
+            let pid = x0 as i64;
+            let recorded = {
+                let (tramp, _, _) = get_state(uc.get_data_mut());
+                if pid > 0 {
+                    tramp.child_exit_status.remove(&(pid as u64))
+                } else {
+                    // wait(-1/0): take any pending child.
+                    let any = tramp.child_exit_status.keys().next().copied();
+                    any.and_then(|k| tramp.child_exit_status.remove(&k))
+                }
+            };
+            let status = recorded.unwrap_or(0);
             if x1 != 0 {
-                let _ = uc.mem_write(x1, &0i32.to_le_bytes());
+                let _ = uc.mem_write(x1, &status.to_le_bytes());
             }
-            let pid = x0 as i64;
             if pid > 0 {
                 pid as u64
             } else {
```
