# TBD: bionic paths in /proc/self/maps

Status: parked on 2026-12-23. Small, no tests.

Since Android 10, `libc.so`, `libm.so` and `libdl.so` are mapped from
`/apex/com.android.runtime/lib64/bionic/`. runidbg still shows `/system/lib64/`. Some packers look
for the APEX path in `/proc/self/maps` before they resolve libc.

Before merging:

- Make the path depend on the API level of the device profile: `/system/lib64/` is right below 29.
- Opening the mapped path must work, with the same bytes as the mapping. On a device
  `/system/lib64/libc.so` is a link to the APEX file, so both paths should open.
- `dladdr` and `dl_iterate_phdr` should report the same path as the maps file.

## Patch

Apply from the repository root (extracts the block below):

```sh
sed -n '/^```diff$/,/^```$/p' docs/tbd/APEX-LIBRARY-PATHS.md | sed '1d;$d' | git apply --recount -
```

```diff
diff --git a/src/loader/sys_stubs.rs b/src/loader/sys_stubs.rs
index 0bf6da9..8b56f08 100644
--- a/src/loader/sys_stubs.rs
+++ b/src/loader/sys_stubs.rs
@@ -507,7 +507,10 @@ const LIBCPP_SYMBOLS: &[&str] = &[
 const STUB_LIBS: &[StubLibSpec] = &[
     StubLibSpec {
         soname: "libc.so",
-        guest_path: "/system/lib64/libc.so",
+        // Modern Android maps bionic from the Runtime APEX, not /system/lib64; some packers scan
+        // /proc/self/maps for "/apex/com.android.runtime/lib64/bionic/libc.so" before resolving
+        // libc, so present the real device path here.
+        guest_path: "/apex/com.android.runtime/lib64/bionic/libc.so",
         symbols: LIBC_SYMBOLS,
     },
     StubLibSpec {
@@ -517,7 +520,7 @@ const STUB_LIBS: &[StubLibSpec] = &[
     },
     StubLibSpec {
         soname: "libdl.so",
-        guest_path: "/system/lib64/libdl.so",
+        guest_path: "/apex/com.android.runtime/lib64/bionic/libdl.so",
         symbols: LIBDL_SYMBOLS,
     },
     StubLibSpec {
@@ -527,7 +530,7 @@ const STUB_LIBS: &[StubLibSpec] = &[
     },
     StubLibSpec {
         soname: "libm.so",
-        guest_path: "/system/lib64/libm.so",
+        guest_path: "/apex/com.android.runtime/lib64/bionic/libm.so",
         symbols: LIBM_SYMBOLS,
     },
     StubLibSpec {
diff --git a/src/os/vfs.rs b/src/os/vfs.rs
index a86e528..59621fc 100644
--- a/src/os/vfs.rs
+++ b/src/os/vfs.rs
@@ -1283,10 +1283,7 @@ impl VirtualFs {
         let _ = write!(s, "CapBnd:\t{:016x}\n", 0);
         let _ = write!(s, "CapAmb:\t{:016x}\n", 0);
         // --- task_seccomp ---
-        // An app process running a seccomp-bpf filter (Seccomp:2 = SECCOMP_MODE_FILTER) must have
-        // no_new_privs set: the kernel refuses PR_SET_SECCOMP/seccomp(2) filter installs without it
-        // unless the caller has CAP_SYS_ADMIN, and Zygote drops bounding caps before SetUpSeccompFilter.
-        // So NoNewPrivs:1 is the only value consistent with Seccomp:2 on a real Android app.
+        // NoNewPrivs:1 is required to be consistent with Seccomp:2 (filter needs no_new_privs).
         let _ = write!(s, "NoNewPrivs:\t1\n");
         let _ = write!(s, "Seccomp:\t2\n");
         if kver >= 5009 {
```
