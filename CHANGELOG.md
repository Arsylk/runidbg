# Changelog

All notable changes to `runidbg` and `runidbg-zygisk` are documented in this file.

## [Unreleased]

### Fixes after `bridge-v4`
- `dl_iterate_phdr` and the linker's internal aliases (`__loader_dl_iterate_phdr`, `__loader_dlsym`, `__loader_dlerror`, `__loader_dladdr`) are answered by the emulator. A library's own dynamic-linker walk loop no longer spins on `getauxval(AT_BASE)`.
- **Cooperative threads on Dynarmic lost a call** when a thread's turn ended exactly at an `SVC`: the thread went on behind it, in the slot of another function, so that `malloc` could return 0. The call now runs in the thread's next turn.
- `localeconv` returns the C locale. It returned null, which libc++ does not check.
- `environ` keeps the variables the process started with on the initial stack when others are added, as `setenv` does. AppSealing walks from there to the path of the executable.
- A thread that calls `exit`, `_exit`, `abort` or `exit_group` is reported as `stopped` with the call, not as `budget_exhausted` or `returned`.

### What SecNeo needs
- `libc.so` has the `.symtab` bionic keeps, in the file as in lld's order, with the hidden system call stubs (`__close`, `__openat`, ...). Hooking code reads the file to find them.
- `regcomp`, `regexec`, `regerror` and `regfree` work: basic and extended expressions, the leftmost longest match. They answered 0, "matches", to everything. xhook picks the libraries it hooks with them.
- A forked child that polls a pipe for its parent stays alive while the parent goes on, as a watchdog does. It used to wait for real, then gave up on the parent. `waitpid(WNOHANG)` gives 0 for it.
- The heap grows on demand, by up to 4 GB. A `malloc` of more than 32 MB failed.
- One `read` or `write` moves up to 2 GB, as in the kernel, not 16 MB.
- `emu.mem.adler32(addr, len)`.

### Seccomp filters of the app (`src/os/seccomp.rs`)
- **`prctl(PR_SET_SECCOMP)` and `seccomp()` install classic BPF filters, and they run** for every system call, together with Zygote's. They used to be accepted and ignored. `ERRNO`, `TRAP` (with `si_errno` and `si_call_addr`), `KILL`, `LOG` and `ALLOW` work; `TRACE` and `USER_NOTIF` give `ENOSYS`, as without a tracer. The validator, its order of errors and the limit on the size of all filters are the kernel's.
- libc functions ask the filters like `svc #0`, also those the emulator answers without a system call of its own (`socket`, `fopen`, `pthread_create`, ...). Not asked: reads and writes of `FILE` streams, `getaddrinfo`, `dlopen`, and calls the vDSO answers.
- A forked child that a filter kills ends there, and `waitpid` gives signal 31.
- `chmod` and `fchmod` change the mode; they only returned 0.
- **`libandroid_runtime.so`** is mapped, as in every app process: in maps, `link_map`, `dl_iterate_phdr` and as a file. `AndroidRuntimeGetJavaVM`, `AndroidRuntime::getJavaVM` and `AndroidRuntime::getJNIEnv` give the emulator's `JavaVM*` and `JNIEnv*`.

### Threads take turns (`src/os/coop.rs`, `src/emulator/thread_run.rs`, bridge API 4)
- **`emu.threads.setMode("cooperative")`** runs guest threads in turns of 50,000 instructions on one host thread, always in the same order. Mutexes, condition variables, read-write locks, semaphores, `futex`, `pthread_join` and sleeps block and wake threads. `clone(CLONE_VM)`, `clone3` and thread-local `errno` and JNI exceptions work. If all threads are blocked, the error lists them.
- `emu.threads.step()` and `setExternalCoSched(true)` let a host such as dexrs run workers between its calls.
- `RUNIDBG_THREAD_TRACE=<file>` and crash reports tell how each of these threads ended.

### Children of `fork` (`src/emulator/child.rs`)
- The child runs first, on its own copy of the process, until it exits, calls `exec` or gets a signal that ends or stops it. `waitpid` gives its status, also `0x57f` for a child that called `PTRACE_TRACEME` before `exec`, and `ECHILD` without a child. Before, `fork` only had a parent and every child had ended well.
- `emu.threads.setBudget({ childInstructions })` limits it (20 million).
- `dup` and `dup2` work on pipes.

### What packers check
- `mmap` of a file in procfs or sysfs fails with `ENODEV` or `EIO`, as in the kernel.
- `ptrace(PTRACE_TRACEME)` works once, then gives `EPERM`.

### gdb (`src/debug/gdbstub.rs`)
- `runidbg-cli debug` waits for the next client after a disconnect. gdb's `run` starts the function again, and so does `monitor restart`. `monitor info` shows the state and the modules.
- The stub lists its modules, so gdb finds symbols by itself with `solib-search-path`. After the function returns it reports the exit instead of a new thread. Unknown registers and breakpoints in unmapped memory are refused.

### Binder methods by API level (`src/jni/framework.rs`)
- `GetMethodID` and `GetStaticMethodID` of a Binder interface or its `$Stub$Proxy` throw `NoSuchMethodError` and return 0 when the framework of the device's API level has no such method. `IPackageManager.getPackageInfo(String, int, int)` became `(String, long, int)` in API 33, and native code asks for both. The table has every method of the 1,748 AIDL interfaces of Android 12 to 16; a newer device uses the last one, API 30 and below none.
- Lookups of all other classes succeed as before, and so does a method a script hooks by its exact signature.

### The JIT does exactly what Unicorn does (`src/backend/dynarmic_backend/`, `src/emulator.rs`)
- **`backend: "auto"`** runs on `dynarmic` and goes on with `unicorn` by itself when something needs it: a native hook, a trace, gdb, a time-travel recording, or an instruction that reads or writes `FPSR`. This also works in the middle of a call; memory, registers and the process stay as they are. An RC4 loop runs 11 times as fast as on `unicorn`. On Linux x86-64; elsewhere `auto` is `unicorn`. The default stays `unicorn`.
- **`dynarmic` was not exact, and some packers noticed.** Fixed:
  - After a fault in the middle of a block, instructions that had already run ran again. This happened on every first access to memory that is committed on demand.
  - Page permissions had no effect; now the host's MMU enforces them.
  - Code that changed without a cache flush kept running in its old form.
  - The guest saw `svc` instructions in place of library functions, and a CPU with fewer features. Now memory and `AT_HWCAP` are the same as on `unicorn`: LSE atomics run natively, all other instructions the JIT lacks on a small Unicorn CPU.
  - `maxInstructions` started anew after every library call, so that background threads ran until their time was up.
  - A thread that returned counted as stopped, and `pthread_join` lost its result.
  - `svc #n` with another number than 0 is a system call. JNI handlers can call `emu.call`. Mapping memory over other memory fails.
- What remains: with `backend: "dynarmic"`, which cannot move to `unicorn`, the exception flags in `FPSR` are approximate.
- **`brk` and undefined instructions end the call** on `unicorn` with a crash report. Before, they ran again and again until the time limit.
- `crc32` of zlib no longer goes bit by bit.
- `tests/dynarmic_same_as_unicorn.rs` runs random programs on both and compares registers, memory and faults.

### A process image like the phone's (`src/loader/{layout,sys_stubs,process_image}.rs`, `src/memory.rs`)
- **libc functions live in libc.** Imports, `dlsym`, `dladdr` and the symbol table in memory give one address inside the `r-xp` segment of the library that exports the function, with ordinary code there. Before, imports pointed to an unnamed block at `0x10000000`. Hooks by name, call log, gdb, crash reports and traces work as before; a trace still shows one instruction per call.
- **Export lists of Android 14** for bionic, `liblog` and the public NDK libraries. `dlsym` of a name nobody exports gives `NULL` and `undefined symbol: …`; before it gave a function for any name. An exported function the emulator does not model exists and is reported when called.
- **`/proc/self/maps` shows an app process**: `app_process64`, `linker64`, `libart.so`, bionic from its APEX, the NDK libraries, `[vdso]` (a working ELF), `[vvar]`, ART's heaps, boot image and JIT cache, scudo, `[anon:stack_and_tls:…]`, `[anon:.bss]`. No emulator block is listed. ELF segments, `stat` and the bytes `open` gives agree. `PT_GNU_RELRO` is read-only after relocation.
- **Mappings nobody models** (ART's heaps, `boot.oat`, `[vvar]`) take no memory; an access is reported in `emu.diag.report().unmodelledMemory`.
- **`r_debug` and `link_map`**, `dl_iterate_phdr` and maps list the same libraries with the same paths. A library loaded without `guestPath` lies in the app's library directory instead of `/data/local/tmp`; with one, it shows that path everywhere.
- **`dlopen` follows linker namespaces**: public system libraries open, `libart.so` gives bionic's error text.
- **Initial stack** with arguments, environment and a complete auxiliary vector, as the kernel writes it.
- `JNIEnv` and `JavaVM` functions lie in `libart.so`, their tables in its data.
- **Addresses changed** to 39-bit ones such as a phone gives (`src/loader/layout.rs`): the first library of the app is at `0x7396400000` instead of `0x40000000`, the heap at `0x7180010000` instead of `0x50000000`. Scripts should use `module.base`. Tapes of older versions are refused.
- Only the arguments a library function or system call takes give memory to such a mapping (`calllog::ArgRegisters`). Leftover registers used to count too: with the state of a hash in them, `memcpy` mapped ART's heap in pieces of 64 KB, and Unicorn takes longer for each piece the more there are.
- Added `emu.mem.regions()`: the mappings, with name, permissions and how much of each has memory.
- `hypervisor` packs the address space into 36 bits (not tested on a Mac).

### The files of a phone, with an app's rights (`src/os/{procfs,files,file_calls}.rs`)
- **One table of system files** answers `open`, `stat`, `access`, `readlink`, `opendir` and the script API. It has `/proc/self/*` of a GKI 6.1 kernel (`stat`, `statm`, `smaps`, `mounts`, `mountinfo`, `cgroup`, `attr/current`, `limits`, `auxv`, `mem`, `ns/*`, …), the same for every thread under `task/<tid>`, `/proc/thread-self`, `/proc/sys`, `/sys/devices/system/cpu` with frequencies and `midr_el1`, `/dev` with real device nodes, `/system`, `/product`, `/vendor` and `/apex` with their links.
- **What Android 14 refuses an app is refused**, checked against the policy of `android-14.0.0_r55`: `/proc/{version,stat,uptime,loadavg,…}`, `/proc/net/*`, `/proc/sys/vm/*` and `/sys/class/net` give `EACCES`; `/`, `/data`, `/data/data`, `/dev` and `/system/bin` cannot be listed; other processes do not exist. Files of `/proc/self` belong to root until the app calls `prctl(PR_SET_DUMPABLE, 1)`, so `mem`, `auxv` and `environ` need that first.
- **Writes stay where an app may write.** `/system` is read-only (`EROFS`), other places give `EACCES`, a missing parent directory `ENOENT`. New files get their mode and the umask, `chmod` works, an open file outlives `unlink`. **Guest code can no longer create files in `/data/local/tmp`**; `emu.vfs.writeFile` still puts files anywhere.
- **`stat` is complete**: owner, link count, times, device of the mount table that `/proc/self/mounts` and `statfs` show.
- System files whose bytes are not modelled (fonts, `framework.jar`, …) exist; reading one fails with `EIO` and is reported.
- `emu.vfs.setDevice` takes the process as well: `pid`, `ppid`, `uid`, `timeMs`, `uptimeMs`, `processName`, `nativeLibDir`, `apkPath`, and `bootId`, `bootloader`, `radio`, `buildTimeMs`, `buildHost`, `buildUser`, `properties`, `environment`. `deviceProfile()` returns them; tapes keep them.
- **Device presets are dexrs' ones**, from the vendors' published firmware: `pixel5` is Android 13 with kernel 4.19 now, `pixel8pro` runs kernel 5.15. Properties an app cannot read (`ro.debuggable`, `ro.secure`, `ro.serialno`, …) are empty, and `/proc` has the lines of the device's kernel version.
- A search path of `Emu.create` no longer shows up under `/system`, unless it is a copy of `system` or `system/lib64` by its name; `mountOverlay` mounts any other.
- Added `emu.vfs.stat(path, follow)`. `readFile`, `listDir` and `exists` answer for `/proc`, `/sys`, `/dev` and `/system` too, with the rights of the app. A file the host writes over a system path replaces it.
- `CLOCK_MONOTONIC` and `System.nanoTime()` count from boot; they gave Unix time. The CPU time clocks count from the start of the process.

### Calls and registers answer like the kernel (`src/os/{cpu_spec,process,process_calls,signal,seccomp,usermem,sysconf,tz}.rs`, `src/loader/pthread.rs`)
- **libc and `svc #0` are one implementation** for limits, scheduling, ids, groups, `prctl`, signals, `mmap` and its relatives, `read`/`write`, `times`, `getrusage`, `uname`. `/proc` reads the same state (`vfs.process`): `RLIMIT_NOFILE` is 32768, `sched_getaffinity` names all cores, `kill(1, 0)` is `EPERM`. Before, many of them returned 0 and left the result untouched.
- **Bad pointers give `EFAULT`, `ENOMEM` or `EINVAL`.** `write` of unmapped memory succeeded before. `write` to a pipe, `mincore`, `msync`, `madvise`, `process_vm_readv` and `mprotect` all tell the truth about a mapping, `PROT_NONE` included; `MADV_DONTNEED` gives zero pages, `mremap` works.
- **Clock and identity registers**: `CNTVCT_EL0` and `CNTPCT_EL0` follow the emulated clock at the frequency of the SoC. They showed the host's uptime, so that two runs differed. `CNTFRQ_EL0`, `MIDR_EL1`, `MPIDR_EL1`, `REVIDR_EL1` and `ID_AA64*` read as Linux shows them to an app, `MIDR_EL1` for the core `sched_getcpu` names. On `kvm` and `hypervisor` these registers are still the host's.
- **Unicorn runs its `max` CPU model** instead of a Cortex-A72: atomics, half precision, dot product, SHA-3/512, SM3/4, `FJCVTZS`, `FCMLA`, `FRINT32Z` and flag manipulation work, at the same speed. `AT_HWCAP(2)`, `Features` and the `ID_AA64*` registers name exactly the extensions of the device that the emulator executes; SVE, pointer authentication, BTI, i8mm, bf16, DIT and unaligned atomics are left out.
- **The seccomp filter of an app**: a system call outside bionic's list raises `SIGSYS`. A handler gets `siginfo_t` and `ucontext_t` and can answer the call through `uc_mcontext`; without one the run ends with a crash report. `raise`, `kill` and `tgkill` run handlers too. `sigaction` reads bionic's structure (flags first).
- **Threads as in bionic**: each has its own mapping with guard, stack and TLS, also when `pthread_join` runs it; `pthread_t` points to its `pthread_internal_t`; `gettid`, `pthread_getattr_np`, `pthread_attr_*`, names and `/proc/self/task` agree. `ThreadReport.tid` is the kernel's thread id now.
- **Local time** follows the device's zone or `TZ` in `localtime`, `mktime`, `tzset`, `tzname`; it was UTC. Today's rule of a zone is applied to all times. `sysconf` knows bionic's constants and gives `EINVAL` for others.

## [v0.7.1] - 2026-12-17

### Unified RW `mountRoot` VFS & Two-Process Co-Emulation Support (`src/os/vfs.rs`, `src/os/syscalls.rs`, `src/script/*`)
- **Confined Host RW `mountRoot` (`emu.vfs.mountRoot(hostDir)`)**:
  - Mounts a host directory (such as a `0700` `/dev/shm` `tmpfs` rootfs shared with an external process like `dexrs`) with real-time read/write passthrough, `/data/data/<pkg>` → `/data/user/0/<pkg>` canonicalization, path-traversal confinement, and live directory/metadata queries (`exists`, `listDir`, `mkdir`, `unlink`, `stat`, `getdents64`).
  - Added synchronized whiteout hiding (`emu.vfs.hide(path)`) suppressing even built-in `/system` or `/proc` entries consistently across open/stat/access/getdents64.
  - Added `emu.vfs.setPackageName(pkg)` (auto-provisioning `/data/user/0/<pkg>/{files,cache,code_cache,databases,shared_prefs,lib}`).
- **Re-entrant VFS JS Operations & Guest `dlopen` Servicing**:
  - Fixed `emu.vfs.{writeFile,readFile,exists,listDir,mkdir,unlink,hide,setPackageName,mountRoot}` to work safely inside active Unicorn/Dynarmic hooks and JNI callbacks via re-entrant `with_uc` dispatch.
  - Serviced guest `dlopen`/`android_dlopen_ext` from `mountRoot` / VFS paths seamlessly alongside staged libraries.
- **Call log (`src/calllog/`, `runidbg-cli calls <lib.so>`, `emu.calls.start()`)**:
  - One line for each libc function, JNI function and raw `svc #0` the guest calls, with named arguments, result, `errno`, and `library!0xoffset` of the caller. Same output on every backend; the guest is not changed.
  - `runidbg-cli calls lib.so` loads a library, runs its constructors and `JNI_OnLoad`, and prints what it does; no script needed.
  - Filter by calling library (`--include`, `--exclude`, `*` allowed, `[anon]` for unpacked code), function and category. The configuration keys are the ones of libclog, so its `clog.json` works as it is.
  - By default it leaves out the C++ runtime and functions such as `malloc`, `memcpy` and `pthread_mutex_lock`, and counts the calls of one place after 200. Naming a function always shows it.
- **gdb on a running emulator (`src/debug/live.rs`, `emu.gdb.listen(addr, { breakAt })`)**:
  - gdb sits in the normal call loop, so arguments, `JNIEnv` and memory are those of the run, and JNI calls that hooks or a host's Java VM answer are stepped over like any function. Breakpoints also stop native code called back from there.
  - Prints the gdb command to connect with. Libraries and their symbols appear by themselves, also those loaded later. Ctrl-C, crashes, `finish` out of a JNI method and `detach` work.
  - `runidbg-cli debug lib.so JNI_OnLoad` now passes a `JavaVM`.
- **A host with its own Java VM (`src/jni/`, `src/script/jni_bridge.rs`)**:
  - `emu.jni.setHostObject(ref)`: the object belongs to the host. No built-in model answers for it and no field value is cached.
  - `emu.jni.onUnhandled(fn, { first: true })`: the callback also comes before the built-in models for constructors, static methods and static object fields. `undefined` leaves the call to the model. Pure functions, clocks and `Build` stay local.
  - `Emu.bridgeApi`: version of what programs such as dexrs use through a script of their own. Raise it with every change to that.
- **Library identity in loads and `dlopen` (`src/loader/linker.rs`, `src/loader/trampoline.rs`)**:
  - Two different files of one name are two libraries; a second load of the same file, or of a loaded library by a device path the host does not have, gives the loaded one. Before, any library of a known file name returned the first.
  - Guest `dlopen("libfoo.so")` matches `DT_SONAME`, and the file name only where the linker would search. `dlopen("/path/libfoo.so")` means that file, and loads it when the guest wrote it itself.
  - Added `emu.load(path, { guestPath })` / `set_module_guest_path`: where the library lies on the device. Without it, file names keep matching.

## [v0.7.0] - 2026-12-11

### JNI Instance Fields, Complete `[C` & Primitive/Object Array Semantics (`src/jni/*`, `src/script/*`, `src/tape.rs`)
- **`emu.jni.newObject(cls, fields)` & `setField`/`setStaticField` Overhaul**:
  - Fixed `js_field_val_to_jvalue` so `newObject` pre-populated fields preserve JNI object handles, auto-convert JS strings to `jstring` and `TypedArray`s (`Uint8Array`/`Int8Array` → `[B`, `Uint16Array` → `[C`, `Int16Array` → `[S`, `Int32Array` → `[I`, `BigInt64Array` → `[J`, `Float32Array` → `[F`, `Float64Array` → `[D`), and convert plain JS `Array`s when a JNI array `sig` is provided (including MCP `emu_jni_set_field`).
  - Preserves large finite doubles (`|n| > 2^53 - 1`) and `-0.0`, propagates throwing JS property getters with full rollback, throws descriptive `Error` on unsupported untyped JS objects/arrays instead of silently writing `NULL`, and relies on `ObjectTable::is_referenced_by_container` + cascade GC (zero leaked `GlobalRef`s on instance fields).
  - Unified numeric field widening/coercion (`as_*_coerced`) across instance fields, static fields, `on_unhandled_static_field`, and `DefaultJniHandler`.
- **Complete `[C` (`jcharArray`) & JNI Array Spec Compliance**:
  - Implemented `JNI_COMMIT` (`mode == 1`) write-back without freeing guest heap buffer across `Release*ArrayElements`, strict per-type array slot validation (`Get*ArrayElements` returns `NULL` on mismatched array types), `Get/Set*ArrayRegion` `ArrayIndexOutOfBoundsException` checks (allowing valid empty `start == len, len == 0` boundaries), and guest heap cleanup in `ReleaseStringChars` / `ReleaseStringCritical`.
  - Added exact multi-dimensional `ObjectArray` class tracking (e.g., `[[C`, `[[B`, `[Ljava/lang/String;`) via `ObjectTable::object_class_name()` across `GetObjectClass`, `IsInstanceOf`, `IsAssignableFrom`, `JniTracer`, `JsJniHandler`, `describeObject()`, `Object.clone()`, and backward-compatible `.rtape` persistence (optional trailing `"OACN"` block + 2-bit `ReplayEvent::JniCallback` delta bitmask).
  - Added `Cloneable` / `Serializable` interface inheritance for all array classes, automatic JS string → `jcharArray` return coercion when `hookMethod` targets `(...)[C`, and built-in Java methods: `String.valueOf/copyValueOf([C)` / `([CII)`, `String.getChars`, `System.arraycopy` (overlap-safe), `Arrays.copyOf/copyOfRange/equals/fill` (with canonical `NaN` equality), and `array.clone()`.
- **AI Agent Skill & Docs (`skills/runidbg/*`, `src/script/runidbg.d.ts`, `README*.md`)**:
  - Updated `skills/runidbg/` (`SKILL.md`, `references/js-emulation.md`, `references/cli-reference.md`), `runidbg.d.ts`, and READMEs with JNI object/array lifecycle rules, `newObject` / `setField` / `getBytes` / `getCharArray` workflows, nanosecond virtual clock APIs, and accurate `45` MCP tool counts.

## [v0.6.3] - 2026-12-09

### Native macOS Trace GUI, Nanosecond Virtual Clock & Stock C `zlib 1.4` HLE
- **Native macOS Trace GUI (`gui/macos-app`)**: Added native AppKit/SwiftUI trace viewer & debugger (`RunidbgTraceGUI.app`) backed by `runidbg-ffi`, with timeline/register/memory/taint/decompile/VM panes, `gui_get_context`/`gui_annotate` MCP tools, and dark-mode toolbar polish.
- **Nanosecond Virtual Clock (`src/os/vfs.rs`, `src/os/syscalls.rs`, `src/loader/hle_libc.rs`, `src/script/*`)**: Added lossless nanosecond virtual clock control (`emu.vfs.setTimeNs` / `advanceTimeNs` / `timeInfo()`, MCP `emu_set_time` / `emu_get_time`), full `clock_gettime` / `clock_getres` / `clock_nanosleep` (`TIMER_ABSTIME`) / `gettimeofday` / `localtime_r` parity, and `.rtape` `"NCLK"` persistence.
- **Byte-Exact Stock C `zlib 1.4` HLE (`src/loader/hle_zlib.rs`)**: Replaced pure-Rust deflate backend with vendored stock C `zlib 1.4` (`libz-sys`) for byte-exact Android `libz.so` compatibility across `deflate*`/`inflate*`/`compress*`/`uncompress*`/`crc32`/`adler32`/gzip headers and strategies.

## [v0.6.2] - 2026-12-08

### On-Device Frida Integration — Dual Mode (Scheme A & Scheme B, Closes #4)
- **Scheme A: Zygisk + Frida Zero-Export 0ms Control Page (`ctrl.shm`)**:
  - Added an all-atomic 4 KiB `MAP_SHARED` Seqlock control page (`ControlShm`, `<app_cache>/runidbg/ctrl.shm`) with `owner_pid` cross-restart stale cleanup, serialized slow-path directive application, and stale `control` file non-clobbering (`last_control_source` + `st_ino`/`st_ctime` stamp mix).
  - Keeps `librunidbg_zygisk.so` `.dynsym` strictly at 2 Zygisk API v4 exports (`zygisk_module_entry`, `zygisk_companion_entry`) with zero stealth regression while allowing Frida JS (`runidbg.withTrace()`) to toggle `start`/`stop`/`reset`/`probe`/`trace` in <1 ms (bypassing the 200 ms file poll throttle).
- **Scheme B: Standalone No-Zygisk `librunidbg_agent.so` (`--features agent`)**:
  - Added optional `agent` feature in `crates/runidbg-zygisk` + `agent.map` linker script exporting strictly 7 `runidbg_agent_*` C ABI functions (`version`, `init`, `init_with_env`, `control`, `hook_addr`, `scan_hooks`, `status_json`), all `catch_unwind`-guarded, supporting multi-user Android sandboxes (`/data/user/<uid/100000>/<pkg>/cache/runidbg`), `libdl.so` GOT `dlopen` hooks, `JNIEnv->RegisterNatives` vtable hook, and runtime `runidbg_agent_hook_addr()` with automatic `MemoryRouter` RX-range registration.
  - Added `./scripts/build-zygisk.sh --agent [--with-qbdi]` (and Release workflow artifacts `librunidbg_agent-*.so` + `librunidbg_agent-qbdi-*.so`) with exact 7-symbol `.dynsym`, `DT_NEEDED` allowlist, and 16 KB `PT_LOAD` alignment checks.
- **Unified Frida 16 & 17 Bridge & On-Device Helper (`scripts/frida-runidbg.js`, `scripts/zygisk-trace.sh`)**:
  - Added `scripts/frida-runidbg.js` using direct `libdl.so` `dlopen`/`dlsym` (working around Frida 17 `Module.load()` `/data/user/0` vs `/data/data` path mismatch on Android 15), re-attach module reuse, ARM64 Seqlock memory barriers, auto-`JNIEnv*` discovery via `Java.performNow`, async/Promise `withTrace`, and standard `rpc.exports`.
  - Added `frida`, `frida-attach`, `agent`, `agent-attach`, and `-u <user_id>` to `scripts/zygisk-trace.sh`, and switched `pull` to `cp + adb pull` with FD 3 isolation to eliminate Magisk/APatch/KernelSU `su` PTY `\r\n` binary corruption.
  - Verified end-to-end on real Android 15 hardware (`arm64-v8a`, PAC+TBI, Frida 17.15.3) including live `dlopen` + `JNI_OnLoad` + `RegisterNatives` dynamic JNI capture on 8.3 MB commercial `libtiny.so`.

### Offline Trace Analysis & Dumped ELF64 Auto-Repair (`src/tracer/analysis.rs`, `src/loader/elf.rs`, PR #3)
- Improved offline `funcs` JNI vtable detection (`detect_jni_vtable_call`): falls back to concrete `.ext` `MEM_READ` pointer matching (TBI-aware) when compilers reload `JNIEnv*` from stack slots instead of `mov x0, Xenv`, and disambiguates `JavaVM::GetEnv` (`+0x30` with `JNI_VERSION_1_1..1_6`) from `JNIEnv::FindClass`.
- Added automatic in-memory ELF64 repair for dumped/rebuilt `.so` images with zeroed/corrupt `PT_LOAD` `p_offset`/`p_filesz`, missing/unusable `DT_SYMTAB`/`DT_STRTAB`/`DT_HASH`, or corrupt section tables, preserving original guest `e_ehdr` bytes while allowing `goblin` and `runidbg-cli --elf` / `SymbolResolver` to load dumped binaries cleanly.

## [v0.6.1] - 2026-12-04

### Offline Emulation & Dynamic Linker (`src/loader/*`, `src/os/*`, `src/tape.rs`)
- **Built-in libc Data Symbols & `STT_OBJECT` RW Fallback (No More Executable Trampoline Dereference)**:
  - Added a dedicated RW HLE data region (`HLE_DATA_BASE = 0x1020_0000`, `[emu:hle_data]`) pre-populated with Android-realistic `environ`/`__environ`/`_environ` (`char*[]` + `NULL`), `__sF` (3×152B `FILE` synced with `stdio_streams`), `stdin`/`stdout`/`stderr`, `__stack_chk_guard`, `optind`/`opterr`/`optopt`/`optarg`/`optreset`, `tzname`/`timezone`/`daylight`, and `__progname` — exposed to ELF relocations, `dlsym()`, and raw-byte `getenv()`.
  - Unimplemented `STT_OBJECT`/`STT_COMMON` relocations now allocate RW zeroed memory (sized by `max(st_size, addend + 64)`) with a `WARN` instead of filling executable `RET`/`SVC` trampoline addresses; cross-module reuse checks requested size growth and logs a `WARN`.
  - Added backward-compatible `.rtape` trailing extension chunks `"HLED"` (`0x484C_4544`, persisting HLE data symbol metadata with full bounds & VMA page verification plus lazy re-init for legacy `.rtape` on `dlsym()`/`getenv()`) and `"BCLK"` (`0x4243_4C4B`, persisting `boot_clock_ns` for deterministic Time-Travel `sysinfo().uptime`).
- **Anti-Tamper Syscalls & libc HLE (`faccessat` / `faccessat2` / `sysinfo` / `getppid` / `getenv`)**:
  - Implemented `SYS_faccessat` (48), `SYS_faccessat2` (439), `SYS_sysinfo` (179, LP64 AArch64 112B `struct sysinfo` with realistic relative `uptime` and `tt_bus`-recorded clock reads), plus libc HLE `faccessat`, `sysinfo`, `getppid`, `getenv`, and `syscall(48|439|173|179)`.
  - Fixed `VirtualFs::set_use_real_clock(true -> false)` and `restore_tape_state` boot-clock anchoring so `time(NULL) - sysinfo.uptime` always stays realistic.

### Offline Trace Analysis, `decompile`, `strings`, `vm` & JS/MCP Parity
- **Magic-Based `.rtrace` / Raw `.idx` Detection & Unified `triage` Scanning**:
  - `TraceReader` / `resolve_sibling_ext_path` now detects compressed `.rtrace` archives strictly by `RTRC` header magic rather than filename extension, automatically loading `<path>.ext` / `.modules` even when JS `emu.trace.start({ output: "foo.rtrace" })` writes a raw `.idx` stream.
  - `runidbg-cli triage <dir>` and `batch-diff <dir>` now scan `.rtrace`, `.trace`, and `.idx` while automatically deduplicating raw `<stem>.idx`/`.trace` against packed `RTRC` `<stem>.rtrace`.
- **`decompile --fold-rodata` Backfill, `--elf` Folding, Epoch Isolation & Exact Odd-Length Buffers**:
  - Added `--elf <lib.so>[@base]` / `--base` (and JS `Trace.taintToC({ elf, base })` with strict type validation) to fold and verify static ELF `.rodata` segments directly.
  - Sequentialized per-event HLE application and `MEM_READ` / HLE `synth_writes` sample backfill; added per-address write-epoch isolation (`SymMemByte { addr, epoch, sample }`, SMT2 `mem_{addr:x}_v{epoch}`) so repeated writes to the same buffer (e.g. consecutive `gettimeofday`/`getrandom`) never alias (`tv2 - tv1 != 0`).
  - Restricted scalar `TaintSeed::Mem` output to exact `{1, 2, 4, 8}` byte widths so `3/5/6/7`-byte buffers use exact-length buffer mode without phantom unwritten tail bytes (`verify=UNCHECKED`).
- **`strings --final-only` & `--dedup-addr`, `vm` Nested/Re-entrant VMP Annotations & `emu.jni.registeredNatives()`**:
  - Added `--final-only` (preserving pre-`free()` heap strings via `HleFree` force-harvest) and `--dedup-addr` (O(N log N) overlapping-interval subsumption unifying `ascii`/`utf8` to collapse RC4 S-Box swap churn) across CLI, JS `Trace.scanStrings`, and MCP `trace_strings`.
  - Upgraded `vm --merge-by-bcmem` with `[re-entrant VMP]` / `[nested VMP]` annotations on VM-Exit calls, short `[target_pc, target_pc+0x20]` tail-jump trampoline filtering, `initial_reg_snapshot()` seeding, and SP-guarded `reentrant_exit_watch` preserving exact `ret_x0` across shared-`BLR` re-entrant VMP + inner leaf calls.
  - Upgraded JS `emu.jni.registeredNatives()` to include resolved `{ module, offset }` alongside `{ className, name, sig, fnPtr }`.

### AI Agent Skill Package (`skills/runidbg/`)
- Added modular [`skills/runidbg/`](./skills/runidbg/SKILL.md) skill package compatible with `npx skills add tiwe0/runidbg`, Antigravity, Claude Code, Codex, and Cursor (`SKILL.md` + `references/{cli-reference,js-emulation,zygisk-ondevice,reversing-playbooks}.md`).

## [v0.6.0] - 2026-12-02

### Offline Analysis Engine (`runidbg-cli` / `src/tracer/*`)
- **`decompile` Known-Bits Propagation, Byte-Packing & Multi-Sample Verification**:
  - Added bit-level `KnownBits { zero, one }` propagation in `BvArena` to fold zero-extended VMP byte noise (`(uint64_t)(uint8_t)x >> 8 -> 0`) and redundant masks/shifts while preserving strict `verify=PASS` soundness (`Shl` upper-bit bounds, `Clz`/`Rbit` width guards).
  - Added contiguous 2/4/8-byte `Or`-tree packing detection and expansion into clean `out[0..N]` array assignments (`single_packed_bytes` verified byte-by-byte and aligned with `SMT-LIB2`).
  - Added `--verify-trace <ref.rtrace>` (`decompile_slice_with_refs`) to prevent `--fold-rodata` from falsely folding cross-sample dynamic bytes (such as monotonic sequence numbers or dynamic XOR masks) across differing ASLR bases without disturbing static `.rodata` or VMP bytecode constants.
- **Distributed VMP Lifting & VM-Exit Summary (`vm`)**:
  - Added `--merge-by-bcmem` to merge distributed `BR` dispatchers sharing a `bc_mem`/`bc_reg` bytecode pointer into a single unified virtual instruction timeline.
  - Added automatic `--base-reg` and `--layout` inference (scanning ARM64 GPR register-indexed loads/stores and `UBFX`/`LSR` bitfield extractions; `VmWordLayout::parse_spec` now directly accepts `[name:]<lsb>[:<width>]`).
  - Added `--elf` symbol resolution, inline VM-Exit external `BL`/`BLR` (with `ret_x0` pairing), HLE, and `SVC #0` annotations, plus a full-trace **Section 4 VM-Exit Summary Table** covering all `total_vm_steps`.
- **Multi-Trace Protocol Diff (`batch-diff`) & Exact Register Snapshots (`regs`)**:
  - Added `runidbg-cli batch-diff <dir-or-traces...> [--pc +0xoff|lib+0xoff|0xaddr] [--buf x0:x1|x0:64] [--input|--output] [--len N] [--exact-len N] [--json]` to align buffers across N ASLR-randomized traces (bounded to matching function `RET` via return-address stack, supporting read-only input buffers and HLE `memcpy`/`memset`) and classify every offset as `CONST`, `MONO` (signed 8-bit modular step), `ENUM`, or `DYN`.
  - Added `runidbg-cli regs <trace> --at <seq> [--base <hex>] [--elf <so>] [--json]` to reconstruct full pre-exec `X0..X30` / `SP` / `PC` snapshots from initial entry state + register deltas.
- **CLI Ergonomics, Inline `SVC #0`, `crypto-scan`, `strings`, `triage` & `--json`**:
  - Unified module-relative `--pc` / `--stop-at-pc` / `--dispatcher` syntax (`+0x100628` and `libfoo.so+0x100628`).
  - Added `dump --seq-range a..b` and on-demand ARM64 `SVC #0` inline decoding (`SYS_openat("/proc/self/exe", flags=0x0) = 0x3`).
  - Added `HleSource` tracking for `srand` (subop `7`) and linked `rand`/`random` taint origins back to preceding `srand(seed)`.
  - Upgraded `crypto-scan` with short-window 256-entry `CRC32 (Table)` / `CRC32C (Table)` detection (`distinct >= 2` with exact 4-byte table base alignment), ±512 function-bounded I/O buffer inference with `HleMemcpy` tracking (surfacing SHA-256/MD5 input & digest buffers), and `start_seq`/`end_seq` alongside `start_idx`/`end_idx` in `--json`.
  - Raised `strings` default `--max-len` to `2048` with accurate `[truncated]` / `"truncated"` flagging across ASCII, UTF-8, and UTF-16LE.
  - Added built-in `runidbg-cli triage <dir> [--top N] [--json]` and zero-dependency `--json` output across `taint`, `vm`, `calltree`, `crypto-scan`, `strings`, `stats`, `regs`, `batch-diff`, and `triage`.

### On-Device Android Tracer (`runidbg-zygisk` & `scripts/zygisk-trace.sh`)
- **Android 8–15 Seccomp-Safe Memory Reader (`SIGSYS` Fix)**:
  - Replaced `SYS_process_vm_readv` (#270, blocked by `SECCOMP_RET_TRAP` in Android `untrusted_app`) on `target_os = "android"` with seccomp-allowlisted `pipe2(O_CLOEXEC | O_NONBLOCK)` + 4KB page-boundary `write`/`read` kernel copy (MTE/TBI-safe, zero `SIGSYS`/`SIGSEGV`, zero persistent FDs).
- **Hit-Only Probe Mode, Trigger Filters & Live Per-Hook Hot Control**:
  - Added `"mode": "probe"` (`[PROBE]` summary log with `tid`/`LR`/`X0..X3` and safe ASCII C-string preview, zero emulation overhead, independent of trace `max_hits`).
  - Added pre-emulation register filters (`"filter": "w2 != 0x01000003"`), per-register dedup (`"unique_reg": "w2"`), per-hook `"max_hits"`, and fault-safe memory/string trigger filters (`"mem_filter": "[x1+0] != 0x30"`, `"str_reg"` + `"str_contains"` / `"str_filter": "x0 contains /api/order"` up to 2048B) guarded by `ActiveHookGuard` against reentrancy.
  - Extended hot control files (`256B` limit) with live per-hook commands without restarting the app: `probe <pat>`, `trace <pat>`, `enable <pat>`, `disable <pat>` (with `+`/`_` pattern normalization, automatic replay onto late `dlopen`/`RegisterNatives` hooks, and full revert on control file deletion).
- **Nested Hook Absorption Telemetry**:
  - Both Unicorn and QBDI backends now count sibling/inner hooks absorbed inside an outer trace and record `absorbed=inner:2` in `.rtrace` `note`, logcat, and `runidbg-cli triage`.
- **APatch / Zygisk Next Companion Survival & One-Command Helper Script**:
  - Preserved pre-connected Companion FDs on USAP (`fds_to_ignore == NULL`) with `(st_dev, st_ino)` + `S_IFSOCK`/`SOCK_STREAM` + `poll` survival checks in `postAppSpecialize`.
  - Added fixed logcat marker `[RUNIDBG_TRACE_DIR] <dir> (mode=...)` and atomic `latest_dir.txt` on app-cache fallback.
  - Added [`scripts/zygisk-trace.sh`](./scripts/zygisk-trace.sh) (`clean` / `start` / `stop` / `reset` / `probe` / `trace` / `enable` / `disable` / `cmd` / `pull` via binary-safe `adb exec-out` with mtime dedup / `launch` / `status` / `triage`), verified on macOS Bash 3.2 and GNU Bash.

## [v0.5.4] - 2026-12-01
- Replaced unmapped `0xdead0000` sentinel with executable ARM64 landing pad `runidbg_emulation_return_sentinel` + per-thread `ReturnSentinelAnchor`, fixing `SIGSEGV` on native libraries escaping Unicorn/QBDI via `sigaction` + `SVC tgkill` + native `siglongjmp`.
- Added `status=NONLOCAL_NATIVE_RETURN` trace metadata and immediate QBDI VM poisoning on non-local return.

## [v0.5.3] - 2026-12-01
- Dynamic PAC/BTI HWCAP gating via `getauxval(AT_HWCAP/AT_HWCAP2)`, fixing `SIGILL` on ARMv8.0–8.2 devices without hardware PAC.
- Short-function boundary detection and ±127 MiB near-branch-island 4B/8B inline hooks (`good64`), 128-bit dual-hash Bloom pruning in QBDI C++ shim, and 16-slot direct-mapped symbol cache.

## [v0.5.2] - 2026-12-01
- Added optional QBDI AArch64 LLVM MCJIT DBI backend (`runidbg-zygisk-qbdi`, per-hook `"backend": "unicorn" | "qbdi"` override) alongside Unicorn 2.1.
