//! Renders one argument or result as text, by the kind its signature gives it.
//!
//! Kinds: `d` `l` signed (`i` `n` when -1 is no error), `u` unsigned, `x` hex, `oct` file mode, `z` jboolean, `c` character,
//! `f` / `fs` double / float register, `p` pointer, `code` address in a library, `s` C string,
//! `fd` / `dfd` descriptor with its path, `file` `FILE*`, `lib` `dlopen` handle, `obj` JNI
//! reference, `nr` system call number, `sa(n)` `sockaddr` of length argument `n`, `in(e)` buffer of
//! length `e`, `fmt(n)` / `vfmt(n)` `printf` format in argument `n`, `argv`, `tv` `timespec`,
//! `sigact` / `ksigact` `struct sigaction` of libc / the kernel, `utf16(n)`, `natives(n)`, `open` and the kinds of [`tables::constants`].
//!
//! Filled in by the call, so shown after it: `out(e)`, `os` C string, `pstr` `char**`, `*d` `*l`
//! `*p` `*tv`, `fds`, `st` `struct stat`, `uts`, `dli`.
//!
//! A length `e` is a product of argument numbers, `r` (the result) and `'n` (a constant).

use unicorn_engine::RegisterARM64;

use super::tables::{self, errno_name};
use crate::backend::BackendWithData;
use crate::emulator::EmuState;
use crate::jni::{JObject, JObjectRef, JValue, JniVm};
use crate::memory::{read_guest_cstr_bytes, read_guest_i32, read_guest_u64};

pub(super) type Cpu<'a> = dyn BackendWithData<EmuState> + 'a;

const MAX_STR: usize = 256;
/// A hex dump longer than this is unreadable on one line, whatever `dump_bytes` says.
const MAX_HEX: usize = 256;

const RESET: &str = "\x1b[0m";
const RED: &str = "\x1b[38;2;243;139;168m";
const YELLOW: &str = "\x1b[38;2;249;226;175m";
const BLUE: &str = "\x1b[38;2;137;180;250m";
const MAGENTA: &str = "\x1b[35m";
const GRAY: &str = "\x1b[38;2;127;132;156m";
const LAVENDER: &str = "\x1b[38;2;180;190;254m";
const PINK: &str = "\x1b[38;2;245;194;231m";
const ORANGE: &str = "\x1b[38;2;250;179;135m";
const TAG: &str = "\x1b[2;38;2;166;173;200m";

/// Colours and limits of the output; the palette is the one of jnilog and libclog.
#[derive(Debug, Clone, Copy)]
pub(super) struct Style {
    pub color: bool,
    pub dump_bytes: usize,
}

/// The registers a call was made with.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Regs {
    pub x: [u64; 8],
    pub d: [u64; 8],
}

impl Regs {
    pub fn read(uc: &Cpu<'_>) -> Self {
        use RegisterARM64 as R;
        let x = [R::X0, R::X1, R::X2, R::X3, R::X4, R::X5, R::X6, R::X7];
        let d = [R::D0, R::D1, R::D2, R::D3, R::D4, R::D5, R::D6, R::D7];
        Self {
            x: x.map(|r| uc.reg_read(r).unwrap_or(0)),
            d: d.map(|r| uc.reg_read(r).unwrap_or(0)),
        }
    }
}

/// The state of the call an argument is rendered in.
#[derive(Clone, Copy)]
pub(super) enum Phase {
    Before,
    After { result: u64, failed: bool },
}

/// How a call reports an error.
#[derive(Clone, Copy)]
pub(super) enum Errors {
    /// `-1`, with this `errno`.
    Errno(i64),
    /// The negated error number: a system call.
    Negated,
    None,
}

fn readable(uc: &Cpu<'_>, addr: u64) -> bool {
    addr != 0 && uc.mem_read(addr, &mut [0u8; 1]).is_ok()
}

/// `kind(arg)` split into its two parts.
fn split_kind(kind: &str) -> (&str, &str) {
    match kind.split_once('(') {
        Some((name, arg)) => (name, arg.trim_end_matches(')')),
        None => (kind, ""),
    }
}

/// Whether an argument of `kind` is written by the callee.
pub(super) fn is_output(kind: &str) -> bool {
    kind.starts_with('*') || matches!(split_kind(kind).0, "out" | "os" | "pstr" | "fds" | "st" | "uts" | "dli")
}

/// `java/util/Map` and `Ljava/util/Map;` as `java.util.Map`, `[B` as `byte[]`.
pub(super) fn java_type(sig: &str) -> String {
    let elem = sig.trim_start_matches('[');
    let dims = sig.len() - elem.len();
    let primitive = match elem {
        "Z" => "boolean",
        "B" => "byte",
        "C" => "char",
        "S" => "short",
        "I" => "int",
        "J" => "long",
        "F" => "float",
        "D" => "double",
        "V" => "void",
        _ => "",
    };
    let name = if primitive.is_empty() {
        elem.strip_prefix('L').and_then(|s| s.strip_suffix(';')).unwrap_or(elem).replace('/', ".")
    } else {
        primitive.to_string()
    };
    name + &"[]".repeat(dims)
}

/// The parameter types and the result type of a method descriptor.
pub(super) fn java_signature(sig: &str) -> (Vec<String>, String) {
    let (params, ret) = sig.strip_prefix('(').and_then(|s| s.split_once(')')).unwrap_or(("", sig));
    let mut out = Vec::new();
    let mut rest = params;
    while !rest.is_empty() {
        let dims = rest.len() - rest.trim_start_matches('[').len();
        let end = match rest[dims..].chars().next() {
            Some('L') => rest.find(';').map_or(rest.len(), |i| i + 1),
            Some(c) => dims + c.len_utf8(),
            None => rest.len(),
        };
        out.push(java_type(&rest[..end]));
        rest = &rest[end..];
    }
    (out, java_type(ret))
}

impl Style {
    fn paint(&self, color: &str, text: &str) -> String {
        if self.color {
            format!("{color}{text}{RESET}")
        } else {
            text.to_string()
        }
    }

    pub fn tag(&self, name: &str) -> String {
        self.paint(TAG, &format!("[{name}]"))
    }

    pub fn label(&self, name: &str) -> String {
        self.paint(GRAY, &format!("{name}="))
    }

    pub fn note(&self, text: &str) -> String {
        self.paint(GRAY, text)
    }

    pub fn sep(&self, text: &str) -> String {
        self.paint(BLUE, text)
    }

    pub fn class(&self, name: &str) -> String {
        self.paint(PINK, name)
    }

    pub fn member(&self, name: &str) -> String {
        self.paint(ORANGE, name)
    }

    fn num(&self, v: impl std::fmt::Display) -> String {
        self.paint(MAGENTA, &v.to_string())
    }

    pub fn ptr(&self, v: u64) -> String {
        if v == 0 {
            self.paint(MAGENTA, "null")
        } else {
            self.paint(LAVENDER, &format!("0x{v:x}"))
        }
    }

    pub fn caller(&self, lib: &str, offset: u64) -> String {
        format!(
            "{} {}{}{}",
            self.note("@"),
            self.paint(PINK, lib),
            self.note("!"),
            self.paint(ORANGE, &format!("0x{offset:x}"))
        )
    }

    fn text(&self, s: &str) -> String {
        let shown: String = s.chars().take(MAX_STR).collect();
        let more = s.len() - shown.len();
        let mut out = self.paint(YELLOW, &format!("\"{}\"", shown.escape_debug()));
        if more > 0 {
            out.push_str(&self.note(&format!(" +{more} more")));
        }
        out
    }

    /// Text when the bytes read as text, otherwise a hex dump with an ASCII column.
    fn bytes(&self, data: &[u8], total: usize) -> String {
        let is_text = |b: &u8| matches!(b, b'\t' | b'\n' | b'\r' | 0x20..=0x7e);
        let printable = data.iter().filter(|b| is_text(b)).count();
        let (body, shown) = if !data.is_empty() && printable == data.len() {
            let s = String::from_utf8_lossy(data);
            (self.paint(YELLOW, &format!("\"{}\"", s.escape_debug())), data.len())
        } else {
            let part = &data[..data.len().min(MAX_HEX)];
            let hex: Vec<String> = part.iter().map(|b| format!("{b:02x}")).collect();
            let ascii: String = part
                .iter()
                .map(|&b| if (0x20..0x7f).contains(&b) { b as char } else { '.' })
                .collect();
            let text = format!("{} {}", self.num(hex.join(" ")), self.note(&format!("|{ascii}|")));
            (text, part.len())
        };
        if total > shown {
            body + &self.note(&format!(" +{} more", total - shown))
        } else {
            body
        }
    }

    fn buffer(&self, uc: &Cpu<'_>, addr: u64, len: usize) -> String {
        let want = len.min(self.dump_bytes);
        if want == 0 || addr == 0 {
            return self.ptr(addr);
        }
        // The readable start of a buffer that runs into an unmapped page.
        let mut data = vec![0u8; want];
        if uc.mem_read(addr, &mut data).is_err() {
            data.truncate(want.min((0x1000 - (addr & 0xfff)) as usize));
            if uc.mem_read(addr, &mut data).is_err() {
                return self.ptr(addr);
            }
        }
        self.bytes(&data, len)
    }

    fn cstr(&self, uc: &Cpu<'_>, addr: u64) -> String {
        if !readable(uc, addr) {
            return self.ptr(addr);
        }
        let bytes = read_guest_cstr_bytes(uc, addr, MAX_STR);
        match std::str::from_utf8(&bytes) {
            Ok(s) => self.text(s),
            Err(_) => self.bytes(&bytes, bytes.len()),
        }
    }

    fn constant(&self, label: &str, v: u64) -> String {
        format!("{} {}", self.paint(MAGENTA, label), self.note(&format!("/* 0x{v:x} */")))
    }

    fn flags(&self, first: Vec<&str>, v: u64, mut rest: u64, names: tables::Names) -> String {
        let mut parts: Vec<String> = first.into_iter().map(str::to_string).collect();
        for &(bit, name) in names {
            if bit != 0 && rest & bit == bit {
                parts.push(name.to_string());
                rest &= !bit;
            }
        }
        if rest != 0 {
            parts.push(format!("0x{rest:x}"));
        }
        if parts.is_empty() {
            parts.push(names.iter().find(|n| n.0 == 0).map_or("0", |n| n.1).to_string());
        }
        self.constant(&parts.join("|"), v)
    }

    fn fd(&self, st: &EmuState, fd: i32) -> String {
        match st.vfs.fd_path(fd) {
            Some(path) => format!("{} {}", self.num(fd), self.text(path)),
            None => self.num(fd),
        }
    }

    pub fn code(&self, st: &EmuState, addr: u64) -> String {
        match st.trampolines.module_at(addr) {
            Some(m) => {
                let lib = m.name.rsplit('/').next().unwrap_or(&m.name);
                let off = addr - m.base_addr;
                format!("{} {}", self.ptr(addr), self.note(&format!("({lib}!0x{off:x})")))
            }
            None => self.ptr(addr),
        }
    }

    fn sockaddr(&self, uc: &Cpu<'_>, addr: u64, len: u64) -> String {
        let mut raw = vec![0u8; (len as usize).min(110)];
        if raw.len() < 2 || uc.mem_read(addr, &mut raw).is_err() {
            return self.ptr(addr);
        }
        let port = |r: &[u8]| u16::from_be_bytes([r[2], r[3]]);
        let text = match u16::from_le_bytes([raw[0], raw[1]]) {
            1 => {
                let path = &raw[2..];
                let (at, path) = match path.first() {
                    Some(0) => ("@", &path[1..]),
                    _ => ("", path),
                };
                let end = path.iter().position(|&b| b == 0).unwrap_or(path.len());
                format!("AF_UNIX {at}{}", String::from_utf8_lossy(&path[..end]))
            }
            2 if raw.len() >= 8 => {
                format!("AF_INET {}.{}.{}.{}:{}", raw[4], raw[5], raw[6], raw[7], port(&raw))
            }
            10 if raw.len() >= 24 => {
                let ip: [u8; 16] = raw[8..24].try_into().unwrap_or_default();
                format!("AF_INET6 [{}]:{}", std::net::Ipv6Addr::from(ip), port(&raw))
            }
            _ => return self.ptr(addr),
        };
        self.text(&text)
    }

    fn timespec(&self, uc: &Cpu<'_>, addr: u64) -> String {
        if !readable(uc, addr) {
            return self.ptr(addr);
        }
        let (sec, frac) = (read_guest_u64(uc, addr) as i64, read_guest_u64(uc, addr + 8));
        format!("{{{}, {}}}", self.num(sec), self.num(frac))
    }

    pub fn errno(&self, err: i64) -> String {
        let name = errno_name(err).map_or_else(|| format!("errno {err}"), str::to_string);
        self.paint(RED, &format!("({name})"))
    }

    /// A JNI reference: what it holds, or its class.
    pub fn object(&self, vm: &JniVm, r: u64) -> String {
        if r == 0 {
            return self.ptr(0);
        }
        let array = |len: usize, elem: &str, items: Vec<String>| {
            let more = len - items.len();
            let tail = if more > 0 { self.note(&format!(" +{more} more")) } else { String::new() };
            format!("{}[{len}]{{{}}}{tail}", self.class(elem), items.join(", "))
        };
        macro_rules! numbers {
            ($v:expr, $elem:literal) => {
                array($v.len(), $elem, $v.iter().take(8).map(|n| self.num(n)).collect())
            };
        }
        let class = |name: &str| self.class(&java_type(name));
        match vm.objects.get(JObjectRef(r)) {
            None => format!("{} {}", self.ptr(r), self.note("/* unknown reference */")),
            Some(JObject::String(s)) => self.text(s),
            Some(JObject::Class { name }) => class(name),
            Some(JObject::ByteArray(b)) => {
                let shown = &b[..b.len().min(self.dump_bytes)];
                let body = if shown.is_empty() { String::new() } else { self.bytes(shown, b.len()) };
                format!("{}[{}]{{{body}}}", self.class("byte"), b.len())
            }
            Some(JObject::BooleanArray(v)) => numbers!(v, "boolean"),
            Some(JObject::ShortArray(v)) => numbers!(v, "short"),
            Some(JObject::IntArray(v)) => numbers!(v, "int"),
            Some(JObject::LongArray(v)) => numbers!(v, "long"),
            Some(JObject::FloatArray(v)) => numbers!(v, "float"),
            Some(JObject::DoubleArray(v)) => numbers!(v, "double"),
            Some(JObject::CharArray(v)) => {
                let text = String::from_utf16_lossy(&v[..v.len().min(MAX_STR)]);
                format!("{}[{}]{{{}}}", self.class("char"), v.len(), self.text(&text))
            }
            Some(JObject::ObjectArray(v)) => {
                // One level only: an array may hold itself.
                let items = v.iter().take(8).map(|e| match vm.objects.get(*e) {
                    Some(JObject::String(s)) => self.text(s),
                    Some(o) => class(vm.objects.object_class_name(*e).unwrap_or(o.class_name())),
                    None => self.ptr(e.0),
                });
                let name = vm.objects.object_class_name(JObjectRef(r)).unwrap_or("");
                let elem = java_type(name.strip_prefix('[').unwrap_or("Ljava/lang/Object;"));
                array(v.len(), &elem, items.collect())
            }
            Some(o) => {
                let name = vm.objects.object_class_name(JObjectRef(r)).unwrap_or(o.class_name());
                format!("{}{}", class(name), self.note(&format!("@{r:x}")))
            }
        }
    }

    pub fn jvalue(&self, vm: &JniVm, v: &JValue) -> String {
        match *v {
            JValue::Void => String::new(),
            JValue::Boolean(b) => self.num(b),
            JValue::Byte(v) => self.num(v),
            JValue::Char(v) => self.num(format!("{:?}", char::from_u32(v.into()).unwrap_or('?'))),
            JValue::Short(v) => self.num(v),
            JValue::Int(v) => self.num(v),
            JValue::Long(v) => self.num(v),
            JValue::Float(v) => self.num(v),
            JValue::Double(v) => self.num(v),
            JValue::Object(r) => self.object(vm, r.0),
        }
    }

    /// A value of Java type `sig` returned in `x0` / `d0`, or passed in such a pair.
    pub fn java_result(&self, vm: &JniVm, sig: &str, x: u64, d: u64) -> String {
        let value = match sig.as_bytes().first() {
            Some(b'Z') => JValue::Boolean(x & 0xff != 0),
            Some(b'B') => JValue::Byte(x as i8),
            Some(b'C') => JValue::Char(x as u16),
            Some(b'S') => JValue::Short(x as i16),
            Some(b'I') => JValue::Int(x as i32),
            Some(b'J') => JValue::Long(x as i64),
            Some(b'F') => JValue::Float(f32::from_bits(d as u32)),
            Some(b'D') => JValue::Double(f64::from_bits(d)),
            Some(b'V') => JValue::Void,
            _ => JValue::Object(JObjectRef(x)),
        };
        self.jvalue(vm, &value)
    }

    fn natives(&self, uc: &Cpu<'_>, st: &EmuState, table: u64, n: u64) -> String {
        let count = (n as u32).min(64);
        let one = |i: u32| {
            let entry = table + u64::from(i) * 24;
            let read = |at| {
                let bytes = read_guest_cstr_bytes(uc, read_guest_u64(uc, at), MAX_STR);
                String::from_utf8_lossy(&bytes).into_owned()
            };
            let (params, ret) = java_signature(&read(entry + 8));
            format!(
                "{}({}): {ret} = {}",
                self.member(&read(entry)),
                params.join(", "),
                self.code(st, read_guest_u64(uc, entry + 16))
            )
        };
        let items: Vec<String> = (0..count).map(one).collect();
        let more = if n as u32 > count { "\n    …" } else { "" };
        // One line each: this is where a library shows its entry points.
        format!("[\n    {}{more}\n]", items.join("\n    "))
    }

    fn length(expr: &str, regs: &Regs, result: u64) -> usize {
        let factor = |f: &str| -> u64 {
            if f == "r" {
                (result as i64).max(0) as u64
            } else if let Some(n) = f.strip_prefix('\'') {
                n.parse().unwrap_or(0)
            } else {
                f.parse::<usize>().ok().and_then(|i| regs.x.get(i).copied()).unwrap_or(0)
            }
        };
        let len = expr.split('*').map(factor).fold(1u64, u64::saturating_mul);
        // A 32-bit length may leave garbage in the upper half of its register.
        if len > u64::from(u32::MAX) { (len as u32) as usize } else { len as usize }
    }

    /// One argument. `v` is its register; `regs` are the ones of the whole call.
    pub fn arg(&self, uc: &mut Cpu<'_>, kind: &str, v: u64, regs: &Regs, phase: Phase) -> String {
        let (name, param) = split_kind(kind);
        let (result, failed) = match phase {
            Phase::Before => (0, false),
            Phase::After { result, failed } => (result, failed),
        };
        if matches!(name, "fmt" | "vfmt") {
            return self.formatted(uc, name == "vfmt", param.parse().unwrap_or(0), v, regs);
        }
        let uc: &Cpu<'_> = uc;
        let st = uc.get_data();
        // An output buffer of a failed call holds nothing.
        if is_output(kind) && (v == 0 || failed) {
            return self.ptr(v);
        }
        match name {
            "d" | "i" => self.num(v as i32),
            "l" | "n" => self.num(v as i64),
            "u" => self.num(v),
            "x" => self.paint(LAVENDER, &format!("0x{v:x}")),
            "oct" => self.num(format!("0{:o}", v as u32)),
            "z" => self.num(v & 0xff != 0),
            "c" => match char::from_u32(v as u32) {
                Some(c) if !c.is_control() => self.num(format!("{c:?}")),
                _ => self.num(v as i32),
            },
            "f" => self.num(f64::from_bits(v)),
            "fs" => self.num(f32::from_bits(v as u32)),
            "s" => self.cstr(uc, v),
            "os" => self.cstr(uc, v),
            "pstr" => self.cstr(uc, read_guest_u64(uc, v)),
            "fd" => self.fd(st, v as i32),
            "dfd" if v as i32 == -100 => self.paint(MAGENTA, "AT_FDCWD"),
            "dfd" => self.fd(st, v as i32),
            "file" => match st.trampolines.stdio_fd(v) {
                Some(fd) => format!("{} (fd {})", self.ptr(v), self.fd(st, fd)),
                None => self.ptr(v),
            },
            "code" => self.code(st, v),
            "lib" => match v {
                0 => self.paint(MAGENTA, "RTLD_DEFAULT"),
                u64::MAX => self.paint(MAGENTA, "RTLD_NEXT"),
                _ => match st.trampolines.module_of_handle(v) {
                    Some(m) => format!("{} ({})", self.ptr(v), self.text(&m.name)),
                    None => self.ptr(v),
                },
            },
            "obj" => self.object(&st.jni, v),
            "nr" => match tables::SYSCALLS.iter().find(|s| s.0 == v) {
                Some(s) => self.constant(s.1, v),
                None => self.num(v as i64),
            },
            "in" | "out" => self.buffer(uc, v, Self::length(param, regs, result)),
            "utf16" => {
                let n = Self::length(param, regs, result).min(MAX_STR);
                let mut raw = vec![0u8; n * 2];
                if uc.mem_read(v, &mut raw).is_err() {
                    return self.ptr(v);
                }
                let units: Vec<u16> =
                    raw.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
                self.text(&String::from_utf16_lossy(&units))
            }
            "sa" => self.sockaddr(uc, v, Self::length(param, regs, result) as u64),
            "argv" if readable(uc, v) => {
                let args: Vec<String> = (0..16)
                    .map(|i| read_guest_u64(uc, v + i * 8))
                    .take_while(|&p| p != 0)
                    .map(|p| self.cstr(uc, p))
                    .collect();
                format!("[{}]", args.join(", "))
            }
            "tv" | "*tv" => self.timespec(uc, v),
            "sigact" if readable(uc, v) => {
                format!("{{handler={}}}", self.code(st, read_guest_u64(uc, v + 8)))
            }
            "ksigact" if readable(uc, v) => {
                format!("{{handler={}}}", self.code(st, read_guest_u64(uc, v)))
            }
            "*d" => self.num(read_guest_i32(uc, v)),
            "*l" => self.num(read_guest_u64(uc, v) as i64),
            "*p" => self.ptr(read_guest_u64(uc, v)),
            "fds" => {
                let one = |at| self.fd(st, read_guest_i32(uc, at));
                format!("[{}, {}]", one(v), one(v + 4))
            }
            "st" => {
                let (mode, size) = (read_guest_i32(uc, v + 16) as u32, read_guest_u64(uc, v + 48));
                format!("{{mode={}, size={}}}", self.num(format!("0{mode:o}")), self.num(size))
            }
            "uts" => {
                let field = |i: u64| self.cstr(uc, v + i * 65);
                format!("{{{}, release={}, machine={}}}", field(0), field(2), field(4))
            }
            "dli" => {
                let field = |i: u64| self.cstr(uc, read_guest_u64(uc, v + i * 8));
                format!("{{file={}, symbol={}}}", field(0), field(2))
            }
            "natives" => self.natives(uc, st, v, Self::length(param, regs, result) as u64),
            "sock" => {
                let base = match v & 0xf {
                    1 => "SOCK_STREAM",
                    2 => "SOCK_DGRAM",
                    3 => "SOCK_RAW",
                    5 => "SOCK_SEQPACKET",
                    _ => return self.num(v as i32),
                };
                let extra: tables::Names = &[(0o4000, "SOCK_NONBLOCK"), (0o2_000_000, "SOCK_CLOEXEC")];
                self.flags(vec![base], v, v & 0xffff_fff0, extra)
            }
            "open" => {
                let v = v & 0xffff_ffff;
                let access = ["O_RDONLY", "O_WRONLY", "O_RDWR", "O_ACCMODE"][(v & 3) as usize];
                self.flags(vec![access], v, v & !3, tables::OPEN_FLAGS)
            }
            _ => match tables::constants(name) {
                Some((names, true)) => self.flags(Vec::new(), v & 0xffff_ffff, v & 0xffff_ffff, names),
                Some((names, false)) => {
                    match names.iter().find(|n| n.0 == v & 0xffff_ffff) {
                        Some(n) => self.constant(n.1, n.0),
                        None => self.num(v as i32),
                    }
                }
                None => self.ptr(v),
            },
        }
    }

    /// The message a `printf`-like call prints.
    fn formatted(&self, uc: &mut Cpu<'_>, va_list: bool, at: usize, fmt: u64, regs: &Regs) -> String {
        if !readable(uc, fmt) {
            return self.ptr(fmt);
        }
        let text = String::from_utf8_lossy(&read_guest_cstr_bytes(uc, fmt, 4096)).into_owned();
        // `%n` writes to the guest: the log must not.
        if ["%n", "%hn", "%hhn", "%ln", "%lln"].iter().any(|n| text.contains(n)) {
            return self.text(&text);
        }
        self.text(&crate::loader::trampoline::format_guest_message(
            uc,
            &text,
            va_list.then(|| regs.x.get(at + 1).copied().unwrap_or(0)),
            at + 1,
        ))
    }

    /// The result of a call. `d` `fd` `l` `p` report an error as `-1`; `i` and `n` are plain numbers.
    pub fn result(&self, uc: &mut Cpu<'_>, kind: &str, x0: u64, d0: u64, errors: Errors) -> String {
        let no_regs = Regs::default();
        let mut show = |kind: &str, v| self.arg(uc, kind, v, &no_regs, Phase::Before);
        let minus_one = match kind {
            "d" | "fd" => x0 as u32 == u32::MAX,
            "l" | "p" => x0 == u64::MAX,
            _ => false,
        };
        match (kind, errors) {
            ("v", _) => String::new(),
            (_, Errors::Negated) if (-4095..0).contains(&(x0 as i64)) => {
                format!("{} {}", self.num(-1), self.errno(-(x0 as i64)))
            }
            (_, Errors::Errno(e)) if minus_one => format!("{} {}", self.num(-1), self.errno(e)),
            ("file", Errors::Errno(e)) if x0 == 0 => format!("{} {}", self.ptr(0), self.errno(e)),
            ("lib" | "dirent", _) if x0 == 0 => self.ptr(0),
            ("dirent", _) => show("s", x0 + 19),
            ("f" | "fs", _) => show(kind, d0),
            _ => show(kind, x0),
        }
    }
}
