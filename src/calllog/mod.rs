//! Call log: one line for each library call, JNI call and system call the guest makes, with its
//! arguments, its result and the place it was made from. The emulator's own jnilog and libclog.
//!
//! ```text
//! [openat] (dirfd=AT_FDCWD /* 0xffffff9c */, path="/proc/self/maps", flags=O_RDONLY /* 0x0 */, mode=00) → 5 "/proc/self/maps" @ libfoo.so!0x1c4f8
//! [CallObjectMethodV] this=android.content.Context@a1 android.content.Context::getPackageName() → "com.x" @ libfoo.so!0x3d98d5c
//! ```
//!
//! The filter is applied before anything is read or formatted: by function when a function is first
//! called, then by the library the call comes from. Without a filter the log leaves out what hides
//! everything else ([`tables::QUIET`], [`tables::QUIET_LIBS`]) and counts loops instead of printing
//! them ([`CALLS_PER_SITE`]), so it is useful as it is.
//!
//! Every backend passes the same three places ([`dispatch_hle`], [`dispatch_jni`],
//! [`dispatch_svc`]), so the log does not depend on relocations, `dlsym` or how the guest found the
//! function. Nothing in the guest changes.

mod render;
mod tables;

use std::collections::HashMap;
use std::fs::File;
use std::io::{IsTerminal, LineWriter, Write};
use std::path::PathBuf;

use unicorn_engine::RegisterARM64;

use self::render::{is_output, java_signature, java_type, Cpu, Errors, Phase, Regs, Style};
use crate::cpu::RET_MAGIC_ADDR;
use crate::emulator::EmuState;
use crate::error::{EmuError, EmuResult};
use crate::jni::env::{ENV_TRAMPOLINE_SLOT_OFFSET, JNI_TRAMPOLINE_BASE};
use crate::jni::va_list::{read_varargs_direct, read_varargs_jvalue_array, read_varargs_va_list};
use crate::jni::MethodDesc;
use crate::loader::trampoline::{canonical_so_name, dispatch_trampoline_slot, HleBuiltin};
use crate::tracer::analysis::jni_function_name;

/// Calls shown from one place before only every tenfold is: a loop must not bury the rest. A
/// function the filter names is always shown.
const CALLS_PER_SITE: u64 = 200;

/// Library name of code outside every library: unpacked or generated at run time.
pub const ANON: &str = "[anon]";

/// Which calls to leave in or out. The keys are the ones of libclog's and jnilog's configuration.
#[derive(Debug, Clone, Default)]
pub struct CallFilter {
    /// Calling libraries, by file name or path; `*` matches any text, [`ANON`] code outside every
    /// library.
    pub libname: Vec<String>,
    pub functions: Vec<String>,
    pub categories: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct CallLogOptions {
    /// Empty lists mean everything but the quiet functions and libraries.
    pub include: CallFilter,
    /// Wins over `include`.
    pub exclude: CallFilter,
    /// How much of a buffer to show; `0` shows its address only.
    pub dump_bytes: usize,
    /// A file to write instead of standard error.
    pub output: Option<PathBuf>,
    /// `None`: when standard error is a terminal and `NO_COLOR` is not set.
    pub color: Option<bool>,
    /// Text before each line, for a parent process that reads standard error.
    pub prefix: String,
}

impl Default for CallLogOptions {
    fn default() -> Self {
        Self {
            include: CallFilter::default(),
            exclude: CallFilter::default(),
            dump_bytes: 64,
            output: None,
            color: None,
            prefix: String::new(),
        }
    }
}

/// `pattern` may hold `*`.
fn glob(pattern: &str, text: &str) -> bool {
    let mut parts = pattern.split('*');
    let Some(rest) = parts.next().and_then(|first| text.strip_prefix(first)) else {
        return false;
    };
    let mut parts: Vec<&str> = parts.collect();
    let Some(last) = parts.pop() else {
        return rest.is_empty();
    };
    let mut rest = rest;
    for part in parts {
        match rest.find(part) {
            Some(i) => rest = &rest[i + part.len()..],
            None => return false,
        }
    }
    rest.ends_with(last)
}

/// Name and signature of system call `nr`.
fn syscall_sig(nr: u64) -> (String, Option<(&'static str, &'static str)>) {
    let Some(&(_, name, args, ret)) = tables::SYSCALLS.iter().find(|s| s.0 == nr) else {
        return (nr.to_string(), None);
    };
    if !ret.is_empty() {
        return (name.to_string(), Some((args, ret)));
    }
    let libc = tables::LIBC.iter().find(|s| s.names.split_whitespace().any(|n| n == name));
    (name.to_string(), libc.map(|s| (s.args, s.ret)))
}

/// What the argument registers `x0`..`x5` of a call hold. The ones past the last argument hold
/// whatever the caller left there, such as the state of a hash.
#[derive(Clone, Copy)]
pub(crate) struct ArgRegisters {
    /// Bit `i`: `xi` may be a pointer.
    pointers: u8,
    /// Bit `i`: `xi` is an argument.
    used: u8,
}

impl ArgRegisters {
    const UNKNOWN: Self = Self { pointers: 0x3f, used: 0x3f };

    /// From the arguments of a signature in [`tables`].
    fn of(spec: &str) -> Self {
        let mut regs = Self { pointers: 0, used: 0 };
        let mut bit = 1;
        for item in spec.split_whitespace() {
            let (label, kind) = item.split_once(':').unwrap_or(("", item));
            if label == "fmt" || kind.starts_with("fmt") {
                // The variable arguments follow.
                return Self { pointers: regs.pointers | (0x3f & !(bit - 1)), used: 0x3f };
            }
            if matches!(kind, "f" | "fs") || bit > 0x20 {
                continue;
            }
            regs.used |= bit;
            if !matches!(kind, "d" | "l" | "i" | "n" | "u" | "x" | "c" | "oct" | "fd" | "dfd") {
                regs.pointers |= bit;
            }
            bit <<= 1;
        }
        regs
    }

    /// For the library function `builtin` stands for. Its aliases share it.
    pub(crate) fn of_builtin(builtin: &HleBuiltin) -> Self {
        type Known = HashMap<std::mem::Discriminant<HleBuiltin>, ArgRegisters>;
        static KNOWN: std::sync::OnceLock<Known> = std::sync::OnceLock::new();
        let known = KNOWN.get_or_init(|| {
            let mut known = Known::new();
            for sig in tables::LIBC {
                let regs = Self::of(sig.args);
                for builtin in sig.names.split_whitespace().filter_map(HleBuiltin::from_symbol) {
                    let all = known.entry(std::mem::discriminant(&builtin)).or_insert(regs);
                    all.pointers |= regs.pointers;
                    all.used |= regs.used;
                }
            }
            known
        });
        known.get(&std::mem::discriminant(builtin)).copied().unwrap_or(Self::UNKNOWN)
    }

    /// For system call `nr`.
    pub(crate) fn of_syscall(nr: u64) -> Self {
        syscall_sig(nr).1.map_or(Self::UNKNOWN, |(args, _)| Self::of(args))
    }

    /// The values in `regs` that may be pointers.
    pub(crate) fn pointers(self, regs: &[u64; 6]) -> impl Iterator<Item = u64> + '_ {
        regs.iter().enumerate().filter(move |(i, _)| self.pointers & (1 << i) != 0).map(|(_, &v)| v)
    }

    /// The values in `regs` that are arguments.
    pub(crate) fn arguments(self, regs: &[u64; 6]) -> impl Iterator<Item = u64> + '_ {
        regs.iter().enumerate().filter(move |(i, _)| self.used & (1 << i) != 0).map(|(_, &v)| v)
    }
}

fn lists_library(list: &[String], path: &str) -> bool {
    let base = path.rsplit('/').next().unwrap_or(path);
    let canon = canonical_so_name(base);
    list.iter().any(|p| [path, base, canon].iter().any(|name| glob(p, name)))
}

impl CallLogOptions {
    fn rule(&self, names: &str, category: &str) -> Rule {
        let lists = |f: &CallFilter| names.split_whitespace().any(|n| f.functions.iter().any(|x| x == n));
        let holds = |f: &CallFilter| f.categories.iter().any(|c| c == category);
        let quiet = || names.split_whitespace().any(|n| tables::QUIET.contains(&n));
        let everything = self.include.functions.is_empty() && self.include.categories.is_empty();
        if lists(&self.exclude) || holds(&self.exclude) {
            Rule::Off
        } else if lists(&self.include) {
            Rule::Always
        } else if holds(&self.include) || (everything && !quiet()) {
            Rule::On
        } else {
            Rule::Off
        }
    }

    fn logs_library(&self, path: &str, system: bool) -> bool {
        if lists_library(&self.exclude.libname, path) {
            return false;
        }
        if self.include.libname.is_empty() {
            let base = path.rsplit('/').next().unwrap_or(path);
            return !system && !tables::QUIET_LIBS.contains(&base);
        }
        lists_library(&self.include.libname, path)
    }

    /// A misspelt category would silently log nothing.
    fn check(&self) -> EmuResult<()> {
        for c in self.include.categories.iter().chain(&self.exclude.categories) {
            if !tables::CATEGORIES.contains(&c.as_str()) {
                return Err(EmuError::Backend(format!(
                    "call log: unknown category `{c}` (known: {})",
                    tables::CATEGORIES.join(", ")
                )));
            }
        }
        Ok(())
    }
}

/// The filter's answer for a function.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Rule {
    Off,
    /// At most [`CALLS_PER_SITE`] from one place.
    On,
    Always,
}

/// How a function is shown; `None` in the tables below means the filter leaves it out.
#[derive(Clone)]
struct Shown {
    name: String,
    rule: Rule,
    /// `None`: no signature known, so its first registers are shown.
    sig: Option<(&'static str, &'static str)>,
    unimplemented: bool,
}

struct Active {
    opts: CallLogOptions,
    style: Style,
    sink: Box<dyn Write>,
    /// By trampoline slot: the symbol it was looked up for, and the filter's answer.
    hle: Vec<Option<(String, Option<Shown>)>>,
    jni: HashMap<usize, Rule>,
    svc: HashMap<u64, Option<Shown>>,
    libs: HashMap<String, bool>,
    /// Calls by function and place.
    sites: HashMap<(String, u64), u64>,
    hidden: u64,
    last: String,
    repeats: u64,
    lines: u64,
}

/// The call log of one emulator; off until [`CallLog::start`].
#[derive(Default)]
pub struct CallLog {
    active: Option<Box<Active>>,
    /// Entry of the function the host called last: the caller of a tail call out of it, which
    /// leaves no return address in the guest.
    pub(crate) entry: u64,
    /// A `dlopen` whose library is being loaded.
    dlopen: Vec<Call>,
}

struct Origin {
    lib: String,
    offset: u64,
    pc: u64,
    tail: bool,
}

enum Arg {
    Text(String),
    /// Written by the callee: rendered after the call.
    Later { kind: String, value: u64 },
}

/// A call that passed the filter, between its start and its end.
pub(crate) struct Call {
    head: String,
    /// `None`: `head` holds them already.
    args: Option<Vec<(String, Arg)>>,
    ret: Ret,
    regs: Regs,
    origin: Origin,
    unimplemented: bool,
}

enum Ret {
    Kind(&'static str),
    /// Descriptor of the Java type a JNI call gives.
    Java(String),
}

impl Active {
    fn write(&mut self, line: &str) {
        // A closed terminal or a full disk must not stop the guest.
        for l in line.lines() {
            let _ = writeln!(self.sink, "{}{l}", self.opts.prefix);
        }
        self.lines += 1;
    }

    fn flush_repeats(&mut self) {
        if self.repeats > 0 {
            let times = if self.repeats == 1 { "time" } else { "times" };
            let line = self.style.note(&format!("    ↳ {} more {times}", self.repeats));
            self.write(&line);
            self.repeats = 0;
        }
    }

    /// A call in a loop is one line and a count.
    fn line(&mut self, line: String) {
        if line == self.last {
            self.repeats += 1;
            // Shows that a long loop is still running.
            if self.repeats.is_multiple_of(100_000) {
                self.flush_repeats();
            }
            return;
        }
        self.flush_repeats();
        self.write(&line);
        self.last = line;
    }

    fn hle(&mut self, st: &EmuState, slot: u64) -> Option<Shown> {
        let table = &st.trampolines;
        let idx = table.slot_index(slot)?;
        if let Some(Some((name, shown))) = self.hle.get(idx) {
            // A restored snapshot may have given the slot to another symbol.
            if table.get_addr(name) == Some(slot) {
                return shown.clone();
            }
        }
        let name = table.slot_name(slot)?.to_string();
        let sig = tables::LIBC.iter().find(|s| s.names.split_whitespace().any(|n| n == name));
        let rule = match sig {
            Some(s) => self.opts.rule(s.names, s.category),
            None => self.opts.rule(&name, "misc"),
        };
        let shown = (rule != Rule::Off).then(|| Shown {
            name: name.clone(),
            rule,
            sig: sig.map(|s| (s.args, s.ret)),
            unimplemented: matches!(table.lookup(slot), Some(HleBuiltin::UnimplementedStub(_))),
        });
        if self.hle.len() <= idx {
            self.hle.resize_with(idx + 1, || None);
        }
        self.hle[idx] = Some((name, shown.clone()));
        shown
    }

    fn svc(&mut self, nr: u64) -> Option<Shown> {
        if let Some(shown) = self.svc.get(&nr) {
            return shown.clone();
        }
        let (name, sig) = syscall_sig(nr);
        let rule = self.opts.rule(&name, "syscall");
        let shown = (rule != Rule::Off).then(|| Shown {
            name: format!("svc {name}"),
            rule,
            sig,
            unimplemented: false,
        });
        self.svc.insert(nr, shown.clone());
        shown
    }

    /// Whether to show this call to `name` from `origin`, one of many perhaps.
    fn admits(&mut self, name: &str, rule: Rule, origin: &Origin) -> bool {
        if rule == Rule::Always {
            return true;
        }
        let site = (name.to_string(), origin.pc);
        let calls = self.sites.entry(site).or_insert(0);
        *calls += 1;
        let (n, tenfold) = (*calls, 10u64.pow(calls.ilog10()));
        if n <= CALLS_PER_SITE {
            return true;
        }
        self.hidden += 1;
        if n == CALLS_PER_SITE + 1 || n == tenfold {
            self.flush_repeats();
            let text = format!("    ↳ {name}: {n} calls from {}!0x{:x}", origin.lib, origin.offset);
            let line = self.style.note(&text);
            self.write(&line);
            self.last.clear();
        }
        false
    }

    /// Where the call at `pc` is made from, if the filter lets that library through.
    fn origin(&mut self, st: &EmuState, pc: u64, tail: bool) -> Option<Origin> {
        let mut allowed = |path: &str, system: bool| match self.libs.get(path) {
            Some(&ok) => ok,
            None => {
                let ok = self.opts.logs_library(path, system);
                self.libs.insert(path.to_string(), ok);
                ok
            }
        };
        if let Some(m) = st.trampolines.module_at(pc) {
            let system = crate::loader::sys_stubs::is_sys_stub_addr(m.base_addr);
            let lib = m.name.rsplit('/').next().unwrap_or(&m.name).to_string();
            return allowed(&m.name, system).then(|| Origin { lib, offset: pc - m.base_addr, pc, tail });
        }
        // The emulator's own code: the host or a stub makes the call, not the guest.
        if st.mem.region_at(pc).is_none_or(|r| r.internal_label().starts_with("[emu:")) {
            return None;
        }
        allowed(ANON, false).then(|| Origin { lib: ANON.to_string(), offset: pc, pc, tail })
    }

    fn caller(&mut self, uc: &Cpu<'_>, entry: u64) -> Option<Origin> {
        let lr = uc.reg_read(RegisterARM64::LR).unwrap_or(0);
        if lr == RET_MAGIC_ADDR {
            return self.origin(uc.get_data(), entry, true);
        }
        self.origin(uc.get_data(), lr.checked_sub(4)?, false)
    }

    /// The arguments of `spec`, the first of them in integer register `first`.
    fn args(&self, uc: &mut Cpu<'_>, spec: &str, first: usize, regs: &Regs) -> Vec<(String, Arg)> {
        let (mut int, mut float) = (first, 0);
        let mut out = Vec::new();
        let mut creates = true;
        for item in spec.split_whitespace() {
            let (label, kind) = item.split_once(':').unwrap_or(("", item));
            // `open` without `O_CREAT` or `O_TMPFILE` takes no mode.
            if kind == "oct" && !creates {
                break;
            }
            let (file, next) = if matches!(kind, "f" | "fs") {
                (&regs.d, &mut float)
            } else {
                (&regs.x, &mut int)
            };
            let Some(&value) = file.get(*next) else { break };
            *next += 1;
            creates &= kind != "open" || value & 0o20_000_100 != 0;
            let arg = if is_output(kind) {
                Arg::Later { kind: kind.to_string(), value }
            } else {
                Arg::Text(self.style.arg(uc, kind, value, regs, Phase::Before))
            };
            out.push((label.to_string(), arg));
        }
        out
    }

    fn call(&self, uc: &mut Cpu<'_>, shown: Shown, origin: Origin) -> Call {
        let mut regs = Regs::read(uc);
        let mut name = shown.name;
        let mut sig = shown.sig;
        if name == "syscall" {
            // Shown as the call it makes: its arguments follow the number.
            let (nr_name, nr_sig) = syscall_sig(regs.x[0]);
            name = format!("syscall {nr_name}");
            sig = nr_sig;
            regs.x.rotate_left(1);
        } else if name.ends_with("prctl") && regs.x[0] == 15 {
            sig = Some(("option:prctl name:s", "d"));
        }
        let (spec, ret) = sig.unwrap_or(("x0:x x1:x x2:x x3:x", "x"));
        Call {
            head: self.style.tag(&name),
            args: Some(self.args(uc, spec, 0, &regs)),
            ret: Ret::Kind(ret),
            regs,
            origin,
            unimplemented: shown.unimplemented,
        }
    }

    fn method(&self, vm: &crate::jni::JniVm, id: u64, args: Option<&str>) -> String {
        let s = &self.style;
        let Some(m) = vm.describe_method(id) else {
            return format!("method {}{}", s.ptr(id), args.unwrap_or(""));
        };
        let head = format!("{}{}{}", s.class(&java_type(&m.class_name)), s.sep("::"), s.member(&m.name));
        match args {
            Some(args) => head + args,
            None => {
                let (params, ret) = java_signature(&m.sig);
                format!("{head}({}): {ret}", params.join(", "))
            }
        }
    }

    /// The JNI functions whose arguments depend on a method or field: `(text, result type)`.
    fn member_call(&self, uc: &Cpu<'_>, slot: usize, regs: &Regs) -> Option<(String, Ret)> {
        let s = &self.style;
        let vm = &uc.get_data().jni;
        let x = &regs.x;
        let this = |r: u64| format!("{}{} ", s.label("this"), s.object(vm, r));
        let args = |m: Option<&MethodDesc>, base: usize, first: usize| {
            let sig = m.map_or("()V", |m| m.sig.as_str());
            let values = match (slot - base) % 3 {
                0 => read_varargs_direct(uc, first, sig),
                1 => read_varargs_va_list(uc, x[first], sig),
                _ => read_varargs_jvalue_array(uc, x[first], sig),
            };
            let shown: Vec<String> = values.iter().map(|v| s.jvalue(vm, v)).collect();
            format!("({})", shown.join(", "))
        };
        let result = |m: Option<&MethodDesc>| {
            let ret = m.and_then(|m| m.sig.rsplit(')').next()).unwrap_or("J");
            Ret::Java(ret.to_string())
        };
        let field = |id: u64| match vm.describe_field(id) {
            Some(f) => {
                let class = s.class(&java_type(&f.class_name));
                let text = format!("{class}{}{}", s.sep("."), s.member(&f.name));
                (format!("{text}: {}", java_type(&f.sig)), f.sig.clone())
            }
            None => (format!("field {}", s.ptr(id)), "J".to_string()),
        };
        let set = |id: u64, prefix: String| {
            let (text, sig) = field(id);
            // A float or double is passed in the first floating-point register.
            let value = s.java_result(vm, &sig, x[3], regs.d[0]);
            (format!("{prefix}{text} = {value}"), Ret::Kind("v"))
        };
        Some(match slot {
            28..=30 => {
                let args = args(vm.describe_method(x[2]), 28, 3);
                (self.method(vm, x[2], Some(&args)), Ret::Java("L".into()))
            }
            34..=63 => {
                let m = vm.describe_method(x[2]);
                (this(x[1]) + &self.method(vm, x[2], Some(&args(m, 34, 3))), result(m))
            }
            64..=93 => {
                let m = vm.describe_method(x[3]);
                (this(x[1]) + &self.method(vm, x[3], Some(&args(m, 64, 4))), result(m))
            }
            114..=143 => {
                let m = vm.describe_method(x[2]);
                (self.method(vm, x[2], Some(&args(m, 114, 3))), result(m))
            }
            95..=103 => {
                let (text, sig) = field(x[2]);
                (this(x[1]) + &text, Ret::Java(sig))
            }
            145..=153 => {
                let (text, sig) = field(x[2]);
                (text, Ret::Java(sig))
            }
            104..=112 => set(x[2], this(x[1])),
            154..=162 => set(x[2], String::new()),
            33 | 94 | 113 | 144 => {
                let read = |at| crate::memory::read_guest_cstr(uc, at, 512);
                let (name, sig) = (read(x[2]), read(x[3]));
                let class = s.object(vm, x[1]);
                let text = if matches!(slot, 33 | 113) {
                    let (params, ret) = java_signature(&sig);
                    format!("{}{}({}): {ret}", s.sep("::"), s.member(&name), params.join(", "))
                } else {
                    format!("{}{}: {}", s.sep("."), s.member(&name), java_type(&sig))
                };
                (class + &text, Ret::Kind("p"))
            }
            _ => return None,
        })
    }

    fn jni(&mut self, uc: &mut Cpu<'_>, raw: usize, entry: u64) -> Option<Call> {
        let (name, category, spec, ret) = if raw < ENV_TRAMPOLINE_SLOT_OFFSET {
            let (name, spec) = (*tables::JAVA_VM.get(raw)?)?;
            (name, "jni", spec, "d")
        } else {
            let slot = raw - ENV_TRAMPOLINE_SLOT_OFFSET;
            let (category, spec, ret) = tables::jni_sig(slot);
            let category = match slot {
                28..=30 | 34..=93 | 114..=143 => "methods",
                95..=112 | 145..=162 => "fields",
                33 | 94 | 113 | 144 => "lookups",
                _ => category,
            };
            (jni_function_name(slot)?, category, spec, ret)
        };
        let opts = &self.opts;
        let rule = *self.jni.entry(raw).or_insert_with(|| opts.rule(name, category));
        if rule == Rule::Off {
            return None;
        }
        let origin = self.caller(uc, entry)?;
        if !self.admits(name, rule, &origin) {
            return None;
        }
        let regs = Regs::read(uc);
        let member = raw
            .checked_sub(ENV_TRAMPOLINE_SLOT_OFFSET)
            .and_then(|slot| self.member_call(uc, slot, &regs));
        let (head, args, ret) = match member {
            Some((text, ret)) => (format!("{} {text}", self.style.tag(name)), None, ret),
            None => (self.style.tag(name), Some(self.args(uc, spec, 1, &regs)), Ret::Kind(ret)),
        };
        Some(Call { head, args, ret, regs, origin, unimplemented: false })
    }

    fn origin_text(&self, o: &Origin) -> String {
        let text = self.style.caller(&o.lib, o.offset);
        if o.tail { text + &self.style.note(" (tail call)") } else { text }
    }
}

impl Call {
    fn render(self, uc: &mut Cpu<'_>, style: &Style, outcome: Outcome) -> (String, Origin) {
        let x0 = uc.reg_read(RegisterARM64::X0).unwrap_or(0);
        let d0 = uc.reg_read(RegisterARM64::D0).unwrap_or(0);
        let phase = match (outcome, &self.ret) {
            // Its `X0` means nothing.
            (Outcome::Returned(_), Ret::Kind("v")) => Phase::After { result: 0, failed: false },
            (Outcome::Returned(_), Ret::Kind(kind)) => {
                let failed = match *kind {
                    "d" | "fd" | "i" => (x0 as i32) < 0,
                    "p" | "s" => x0 == 0,
                    _ => (x0 as i64) < 0,
                };
                Phase::After { result: x0, failed }
            }
            _ => Phase::Before,
        };
        let mut line = self.head;
        if let Some(args) = self.args {
            let mut shown = Vec::with_capacity(args.len());
            for (label, arg) in args {
                let text = match (arg, phase) {
                    (Arg::Text(t), _) => t,
                    (Arg::Later { value, .. }, Phase::Before) => style.ptr(value),
                    (Arg::Later { kind, value }, _) => {
                        style.arg(uc, &kind, value, &self.regs, phase)
                    }
                };
                shown.push(style.label(&label) + &text);
            }
            line.push_str(&format!(" ({})", shown.join(", ")));
        }
        if self.unimplemented {
            line.push_str(&style.note(" /* not implemented */"));
        }
        let result = match outcome {
            Outcome::Returned(errors) => match &self.ret {
                Ret::Kind(kind) => style.result(uc, kind, x0, d0, errors),
                Ret::Java(sig) => style.java_result(&uc.get_data().jni, sig, x0, d0),
            },
            Outcome::Text(text) => style.note(text),
        };
        if !result.is_empty() {
            line.push_str(&format!(" {} {result}", style.sep("→")));
        }
        (line, self.origin)
    }
}

#[derive(Clone, Copy)]
enum Outcome {
    Returned(Errors),
    Text(&'static str),
}

impl CallLog {
    /// Starts logging, or replaces the options of a running log.
    pub fn start(&mut self, opts: CallLogOptions) -> EmuResult<()> {
        opts.check()?;
        let to_terminal = opts.output.is_none() && std::io::stderr().is_terminal();
        let no_color = std::env::var_os("NO_COLOR").is_some_and(|v| !v.is_empty());
        let style = Style {
            color: opts.color.unwrap_or(to_terminal && !no_color),
            dump_bytes: opts.dump_bytes.min(4096),
        };
        let sink: Box<dyn Write> = match &opts.output {
            Some(path) => Box::new(LineWriter::new(File::create(path)?)),
            None => Box::new(std::io::stderr()),
        };
        self.stop();
        self.active = Some(Box::new(Active {
            opts,
            style,
            sink,
            hle: Vec::new(),
            jni: HashMap::new(),
            svc: HashMap::new(),
            libs: HashMap::new(),
            sites: HashMap::new(),
            hidden: 0,
            last: String::new(),
            repeats: 0,
            lines: 0,
        }));
        Ok(())
    }

    /// Stops logging and gives the number of lines written.
    pub fn stop(&mut self) -> u64 {
        self.dlopen.clear();
        self.active.take().map_or(0, |mut a| {
            a.flush_repeats();
            if a.hidden > 0 {
                let text = format!("{} calls from busy places not shown", a.hidden);
                let line = a.style.note(&text);
                a.write(&line);
            }
            let _ = a.sink.flush();
            a.lines
        })
    }

    pub fn is_active(&self) -> bool {
        self.active.is_some()
    }
}

impl Drop for CallLog {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Runs `f` with the log taken out of the emulator's state, so that it can read the rest of it.
fn with_log<R>(
    uc: &mut Cpu<'_>,
    f: impl FnOnce(&mut Active, &mut Cpu<'_>, u64) -> Option<R>,
) -> Option<R> {
    let log = &mut uc.get_data_mut().calls;
    let entry = log.entry;
    let mut active = log.active.take()?;
    let out = f(&mut active, uc, entry);
    uc.get_data_mut().calls.active = Some(active);
    out
}

fn finish(uc: &mut Cpu<'_>, call: Call, outcome: Outcome) {
    with_log(uc, |log, uc, _| {
        let (line, origin) = call.render(uc, &log.style, outcome);
        let line = format!("{line} {}", log.origin_text(&origin));
        log.line(line);
        Some(())
    });
}

fn errno(uc: &Cpu<'_>) -> i64 {
    crate::memory::read_guest_i32(uc, uc.get_data().trampolines.errno_addr).into()
}

/// Runs the library function of trampoline `slot` with `run`, and logs the call.
pub(crate) fn dispatch_hle(
    uc: &mut Cpu<'_>,
    slot: u64,
    run: impl FnOnce(&mut Cpu<'_>) -> bool,
) -> bool {
    let call = with_log(uc, |log, uc, entry| {
        let shown = log.hle(uc.get_data(), slot)?;
        let origin = log.caller(uc, entry)?;
        log.admits(&shown.name, shown.rule, &origin).then(|| log.call(uc, shown, origin))
    });
    let ran = run(uc);
    let Some(call) = call else { return ran };
    let st = uc.get_data();
    if !ran {
        // Replaced by a script's hook, which gives the result; or waiting for the script's
        // `onEnter`, after which it comes here again.
        if st.trampolines.is_slot_suppressed(slot) {
            finish(uc, call, Outcome::Text("(replaced by hook)"));
        }
    } else if st.trampolines.pending_dlopen.is_some() {
        // The library's own calls come before the result.
        with_log(uc, |log, _, _| {
            let args = call.args.iter().flatten().filter_map(|(label, a)| match a {
                Arg::Text(t) => Some(log.style.label(label) + t),
                Arg::Later { .. } => None,
            });
            let args: Vec<String> = args.collect();
            let line = format!("{} ({}) …", call.head, args.join(", "));
            let line = format!("{line} {}", log.origin_text(&call.origin));
            log.line(line);
            Some(())
        });
        uc.get_data_mut().calls.dlopen.push(call);
    } else if uc.reg_read(RegisterARM64::PC).unwrap_or(slot) != slot {
        // `pthread_once`, `dl_iterate_phdr`, `longjmp`: goes on in guest code.
        finish(uc, call, Outcome::Text("(continues in guest code)"));
    } else {
        let err = errno(uc);
        finish(uc, call, Outcome::Returned(Errors::Errno(err)));
    }
    ran
}

/// Logs the end of a guest `dlopen` that had to load the library, with the handle in `X0`.
pub(crate) fn finish_dlopen(uc: &mut Cpu<'_>) {
    if let Some(call) = uc.get_data_mut().calls.dlopen.pop() {
        finish(uc, call, Outcome::Returned(Errors::None));
    }
}

/// Runs the library function of trampoline `slot`, and logs the call.
pub(crate) fn dispatch_trampoline(uc: &mut Cpu<'_>, slot: u64) -> bool {
    dispatch_hle(uc, slot, |uc| {
        dispatch_trampoline_slot(uc, slot, &mut |s: &mut EmuState| {
            (&mut s.trampolines, &mut s.mem, &mut s.vfs)
        })
    })
}

/// Starts logging the JNI function at trampoline `slot`; [`finish_jni`] ends it.
pub(crate) fn begin_jni(uc: &mut Cpu<'_>, slot: u64) -> Option<Call> {
    let raw = (slot.checked_sub(JNI_TRAMPOLINE_BASE)? / 4) as usize;
    with_log(uc, |log, uc, entry| log.jni(uc, raw, entry))
}

pub(crate) fn finish_jni(uc: &mut Cpu<'_>, call: Option<Call>) {
    if let Some(call) = call {
        finish(uc, call, Outcome::Returned(Errors::None));
    }
}

/// Runs the JNI function at trampoline `slot`, and logs the call.
pub(crate) fn dispatch_jni(uc: &mut Cpu<'_>, slot: u64) -> bool {
    let call = begin_jni(uc, slot);
    let ran = crate::jni::env::dispatch_jni_slot_with_clock(uc, slot, &mut |s: &mut EmuState| {
        (&mut s.jni, &mut s.mem, &mut s.vfs)
    });
    finish_jni(uc, call);
    ran
}

/// Runs the system call `nr` made at `pc` with `run`, and logs it.
pub(crate) fn dispatch_svc(
    uc: &mut Cpu<'_>,
    nr: u64,
    pc: u64,
    run: impl FnOnce(&mut Cpu<'_>) -> u64,
) -> u64 {
    let call = with_log(uc, |log, uc, _| {
        let shown = log.svc(nr)?;
        let origin = log.origin(uc.get_data(), pc, false)?;
        log.admits(&shown.name, shown.rule, &origin).then(|| log.call(uc, shown, origin))
    });
    let ret = run(uc);
    if let Some(call) = call {
        // The caller writes the result after this returns; the log reads it from there.
        let _ = uc.reg_write(RegisterARM64::X0, ret);
        finish(uc, call, Outcome::Returned(Errors::Negated));
    }
    ret
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leftover_registers_are_no_arguments() {
        let regs = [0x1000, 0x2000, 64, 0x2a1a_d2f8, 0x55d4_6f0e, 0x1790_05d9];
        let pointers = |r: ArgRegisters| r.pointers(&regs).collect::<Vec<_>>();
        let memcpy = ArgRegisters::of_builtin(&HleBuiltin::Memcpy);
        assert_eq!(pointers(memcpy), [0x1000, 0x2000]);
        assert_eq!(memcpy.arguments(&regs).max(), Some(0x2000));
        // `crc32(crc, buf, len)`: the checksum so far is no pointer.
        assert_eq!(pointers(ArgRegisters::of("crc:x buf:in(2) len:u")), [0x2000]);
        // Variable arguments may be pointers.
        assert_eq!(pointers(ArgRegisters::of("buf:os size:u fmt:s")), [0x1000, 64, regs[3], regs[4], regs[5]]);
    }
}
