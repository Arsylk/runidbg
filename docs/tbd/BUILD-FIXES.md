# TBD: build without extra flags

Status: parked on 2026-12-23.

Today a Linux build needs `UNICORN_NO_PKG_CONFIG=1` and `-C link-arg=-latomic`. The patch links
`libatomic` from `build.rs` and points pkg-config at an empty directory, so `unicorn-engine-sys`
builds its bundled Unicorn instead of finding a system one without a static library.

Before merging:

- `.cargo/config.toml` hides pkg-config from the whole workspace. That is fine while
  `unicorn-engine-sys` is its only user; check again when a dependency is added.
- Check a machine without `libatomic`, and the macOS and Android targets.

## Patch

Apply from the repository root (extracts the block below):

```sh
sed -n '/^```diff$/,/^```$/p' docs/tbd/BUILD-FIXES.md | sed '1d;$d' | git apply --recount -
```

```diff
diff --git a/.cargo/config.toml b/.cargo/config.toml
new file mode 100644
index 0000000..e4c5553
--- /dev/null
+++ b/.cargo/config.toml
@@ -0,0 +1,11 @@
+# Build unicorn-engine-sys from its vendored Unicorn 2.1.5 source instead of linking a
+# system libunicorn. Rationale: distros ship libunicorn.so WITHOUT a static libunicorn.a,
+# but unicorn-engine-sys requests `static=unicorn`, so a pkg-config hit makes the link fail
+# with "could not find native static library `unicorn`". It can also be an ABI-mismatched
+# version (e.g. system 2.1.4 vs crate 2.1.5). unicorn-engine-sys is the ONLY pkg-config
+# consumer in this workspace, so scoping pkg-config to an empty dir forces the crate's
+# build.rs down its from-source cmake path and leaves every other build untouched.
+# Result: `cargo build --release` works out of the box, no env vars or RUSTFLAGS needed.
+[env]
+PKG_CONFIG_LIBDIR = { value = ".cargo/empty-pkgconfig", relative = true, force = true }
+PKG_CONFIG_PATH = { value = ".cargo/empty-pkgconfig", relative = true, force = true }
diff --git a/.cargo/empty-pkgconfig/.gitkeep b/.cargo/empty-pkgconfig/.gitkeep
new file mode 100644
index 0000000..e69de29
diff --git a/build.rs b/build.rs
index 263cdcf..0d749cb 100644
--- a/build.rs
+++ b/build.rs
@@ -25,4 +25,13 @@ fn main() {
     }
 
     cfg.compile("runidbg_stock_zlib");
+
+    // unicorn-engine-sys' bundled QEMU TCG core (cputlb.c) emits 128-bit atomic ops
+    // (e.g. `__atomic_compare_exchange_16`) that are provided by libatomic, not libc.
+    // Clang/GCC don't emit the call to libatomic automatically and some linkers (mold)
+    // won't auto-pull it, so link it explicitly on Linux. Keeps `cargo build` working
+    // out of the box regardless of linker; harmless where the symbols resolve elsewhere.
+    if target.contains("linux") && !target.contains("android") {
+        println!("cargo:rustc-link-lib=dylib=atomic");
+    }
 }
```
