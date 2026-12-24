# TBD: openat, open64 and openat64 as library calls

Status: parked on 2026-12-23. Small, no tests.

Only `open` and `__open_2` are handled as library calls. `open64`, `openat`, `openat64` and
`__openat_2` land on the unimplemented stub, which returns 0. Jiagu opens its files this way.

Before merging:

- The patch ignores `dirfd`, which is right only for absolute paths and `AT_FDCWD`. Use
  `VirtualFs::resolve_at_path(dirfd, path)`, as the raw system call does.
- `stat64`, `lstat64`, `fstatat64` and similar may have the same gap; check them together.
- Test an absolute path, `AT_FDCWD` with a relative path, and a real directory descriptor.

## Patch

Apply from the repository root (extracts the block below):

```sh
sed -n '/^```diff$/,/^```$/p' docs/tbd/OPENAT-ALIASES.md | sed '1d;$d' | git apply --recount -
```

```diff
diff --git a/src/loader/trampoline.rs b/src/loader/trampoline.rs
index 88a8120..80865ed 100644
--- a/src/loader/trampoline.rs
+++ b/src/loader/trampoline.rs
@@ -97,6 +97,7 @@ pub enum HleBuiltin {
     Strtof,
     // POSIX 文件与内存映射（由 VirtualFs 支撑）
     Open,
+    Openat,
     Close,
     Read,
     Write,
@@ -404,7 +405,8 @@ impl HleBuiltin {
             "strtoul" | "strtoull" => Some(Self::Strtoul),
             "strtod" | "atof" => Some(Self::Strtod),
             "strtof" => Some(Self::Strtof),
-            "open" | "__open_2" => Some(Self::Open),
+            "open" | "open64" | "__open_2" => Some(Self::Open),
+            "openat" | "openat64" | "__openat_2" => Some(Self::Openat),
             "close" => Some(Self::Close),
             "read" | "__read_chk" => Some(Self::Read),
             "write" => Some(Self::Write),
@@ -4320,6 +4322,17 @@ where
             };
             c_errno_ret(uc, errno_addr, res)
         }
+        HleBuiltin::Openat => {
+            // int openat(int dirfd, const char *path, int flags, mode_t mode).
+            // Android bionic routes open()/open64() through openat(AT_FDCWD, ...); for absolute
+            // paths (and AT_FDCWD) dirfd is irrelevant, so resolve the path via the VFS as open().
+            let path = read_guest_cstr(uc, x1, 512);
+            let (errno_addr, res) = {
+                let (table, mem, vfs) = get_state(uc.get_data_mut());
+                (table.errno_addr, vfs.open_with_flags(&path, x2 as u32, mem))
+            };
+            c_errno_ret(uc, errno_addr, res)
+        }
         HleBuiltin::Close => {
             let (errno_addr, res) = {
                 let (table, _, vfs) = get_state(uc.get_data_mut());
```
