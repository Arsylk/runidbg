//! GDB on a running emulator.
//!
//! [`super::GdbServer`] runs one function by itself. Here gdb sits inside the normal call loop
//! ([`AndroidEmulator::step_call_until_stop`]): the arguments, the `JNIEnv` and everything loaded
//! are the ones of the run, and a call that leaves the guest, such as a JNI method a script or the
//! Java VM behind it answers, goes on as usual while gdb steps over it. A stop blocks the
//! emulator, and with it whatever waits for it, until gdb resumes.

use std::collections::{HashMap, HashSet};
use std::io::{BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{sync_channel, Receiver};
use std::sync::Arc;

use anyhow::{Context, Result};
use unicorn_engine::{uc_error, RegisterARM64, UcHookId};

use super::gdbstub::{
    parse_bp_addr, read_all_regs_hex, read_mem_hex, read_single_reg_hex, send_rsp_packet,
    write_all_regs_hex, write_mem_hex, write_single_reg_hex, xfer_part, AARCH64_TARGET_XML,
};
use crate::cpu::RET_MAGIC_ADDR;
use crate::emulator::AndroidEmulator;

const TRAP: &str = "S05";
const INTERRUPTED: &str = "S02";
const CRASHED: &str = "S0b";
const LIBRARIES_CHANGED: &str = "T05library:;";

/// What the breakpoint hooks and the call loop tell each other.
#[derive(Default)]
pub(crate) struct BreakState {
    /// The breakpoint that stopped the guest.
    hit: Option<u64>,
    /// The breakpoint to run past once: gdb resumes from it.
    skip: Option<u64>,
}

/// Where to stop and wait for gdb.
#[derive(Debug, Clone, Default)]
pub struct GdbOptions {
    /// `libfoo.so!0x1234`, `libfoo.so!symbol` or an address. A library may load later. Empty: the
    /// first guest code that runs.
    pub break_at: Vec<String>,
    /// Put before the line on standard error that says where gdb is awaited.
    pub prefix: String,
}

struct Client {
    stream: TcpStream,
    packets: Receiver<String>,
    interrupt: Arc<AtomicBool>,
    no_ack: bool,
}

pub(crate) struct LiveGdb {
    listener: TcpListener,
    options: GdbOptions,
    client: Option<Client>,
    /// Breakpoint hooks by address: gdb's, and those of `break_at` until gdb is there.
    hooks: HashMap<u64, UcHookId>,
    /// `finish` out of the outermost guest function stops at the return address.
    at_return: bool,
    poll: Option<UcHookId>,
    stop_now: bool,
    step: bool,
    /// Stepping went into a call outside the guest, which returns to this `(pc, sp)`. Guest code
    /// that runs before then was called back from there and is not what gdb steps through.
    outside: Option<(u64, u64)>,
    skip: Option<u64>,
    modules: usize,
    last_stop: String,
}

impl LiveGdb {
    fn listen(addr: &str, options: GdbOptions) -> Result<Self> {
        let listener = TcpListener::bind(addr).with_context(|| format!("cannot listen on {addr}"))?;
        Ok(Self {
            listener,
            stop_now: options.break_at.is_empty(),
            options,
            client: None,
            hooks: HashMap::new(),
            at_return: false,
            poll: None,
            step: false,
            outside: None,
            skip: None,
            modules: 0,
            last_stop: TRAP.to_string(),
        })
    }

    /// Runs guest code from `start_pc` as `emu_start` does, serving gdb whenever it stops. Returns
    /// where that returns: at the end of the call, or for work the call loop does itself.
    pub(crate) fn run(
        &mut self,
        emu: &mut AndroidEmulator,
        start_pc: u64,
        timeout_us: u64,
        max_instructions: usize,
    ) -> std::result::Result<(), uc_error> {
        let mut pc = start_pc;
        self.skip = None;
        let sp = emu.uc().reg_read(RegisterARM64::SP).unwrap_or(0);
        if self.outside == Some((pc, sp)) {
            self.outside = None;
            if self.step {
                pc = self.stop(emu, pc, TRAP);
            }
        }
        loop {
            self.resolve_break_at(emu);
            if std::mem::take(&mut self.stop_now) {
                pc = self.stop(emu, pc, TRAP);
            }
            let modules = emu.linker().load_order().len();
            if self.client.is_some() && self.modules != modules {
                self.modules = modules;
                pc = self.stop(emu, pc, LIBRARIES_CHANGED);
            }

            let stepping = self.step && self.outside.is_none();
            let uc = emu.uc_mut();
            uc.get_data_mut().gdb = BreakState {
                hit: None,
                skip: self.skip.take(),
            };
            let count = if stepping { 1 } else { max_instructions };
            let result = uc.emu_start(pc, RET_MAGIC_ADDR, timeout_us, count);

            let state = uc.get_data_mut();
            let hit = state.gdb.hit.take();
            let leaves =
                state.pending_jni_slot.is_some() || state.trampolines.pending_dlopen.is_some();
            let stopped = state.manual_stop;
            let now = uc.reg_read(RegisterARM64::PC).unwrap_or(0);
            if leaves {
                if stepping {
                    let lr = uc.reg_read(RegisterARM64::LR).unwrap_or(0);
                    let sp = uc.reg_read(RegisterARM64::SP).unwrap_or(0);
                    self.outside = Some((lr, sp));
                }
                return result;
            }
            if self.client.is_none() && hit.is_none() {
                return result;
            }
            if result.is_err() {
                // gdb may move `pc` past the fault; otherwise the crash is reported as usual.
                pc = self.stop(emu, now, CRASHED);
                if pc == now {
                    return result;
                }
            } else if let Some(at) = hit {
                pc = self.stop(emu, at, TRAP);
            } else if self.interrupted() {
                pc = self.stop(emu, now, INTERRUPTED);
            } else if now == RET_MAGIC_ADDR && (stepping || self.at_return) {
                self.stop(emu, now, TRAP);
                return Ok(());
            } else if stepping && !stopped {
                // A step from a libc or `JNIEnv` function goes over the whole of it.
                let emulated = crate::loader::sys_stubs::is_emulated_code;
                if emulated(pc) && emulated(now) {
                    pc = now;
                    continue;
                }
                pc = self.stop(emu, now, TRAP);
            } else {
                return Ok(());
            }
        }
    }

    fn interrupted(&self) -> bool {
        self.client
            .as_ref()
            .is_some_and(|c| c.interrupt.swap(false, Ordering::Relaxed))
    }

    fn resolve_break_at(&mut self, emu: &mut AndroidEmulator) {
        if self.options.break_at.is_empty() || self.client.is_some() {
            return;
        }
        let specs = std::mem::take(&mut self.options.break_at);
        for spec in specs {
            match resolve(emu, &spec) {
                Some(at) => self.insert(emu, at),
                None => self.options.break_at.push(spec),
            }
        }
    }

    fn insert(&mut self, emu: &mut AndroidEmulator, at: u64) {
        if at == RET_MAGIC_ADDR {
            self.at_return = true;
            return;
        }
        if self.hooks.contains_key(&at) {
            return;
        }
        let uc = emu.uc_mut();
        // Code translated before the hook would run past it.
        let _ = uc.ctl_remove_cache(at & !0xfff, (at & !0xfff) + 0x1000);
        let hook = uc.add_code_hook(at, at, move |uc, addr, _| {
            let state = &mut uc.get_data_mut().gdb;
            if state.skip.take() != Some(addr) {
                state.hit = Some(addr);
                let _ = uc.emu_stop();
            }
        });
        if let Ok(hook) = hook {
            self.hooks.insert(at, hook);
        }
    }

    fn remove(&mut self, emu: &mut AndroidEmulator, at: u64) {
        if at == RET_MAGIC_ADDR {
            self.at_return = false;
        } else if let Some(hook) = self.hooks.remove(&at) {
            let _ = emu.uc_mut().remove_hook(hook);
            let page = at & !0xfff;
            let _ = emu.uc_mut().ctl_remove_cache(page, page + 0x1000);
        }
    }

    /// Lets the guest run free: gdb detached, or its connection is gone.
    fn detach(&mut self, emu: &mut AndroidEmulator) {
        for at in self.hooks.keys().copied().collect::<Vec<_>>() {
            self.remove(emu, at);
        }
        if let Some(hook) = self.poll.take() {
            let _ = emu.uc_mut().remove_hook(hook);
            let _ = emu.uc_mut().ctl_flush_tb();
        }
        self.options.break_at.clear();
        self.at_return = false;
        self.client = None;
    }

    /// Stops at `pc`, waits for gdb if it is not there yet, and serves it until it resumes. Gives
    /// the address to go on from.
    fn stop(&mut self, emu: &mut AndroidEmulator, pc: u64, reason: &str) -> u64 {
        let _ = emu.uc_mut().reg_write(RegisterARM64::PC, pc);
        self.step = false;
        self.outside = None;
        self.last_stop = reason.to_string();
        match &mut self.client {
            Some(client) => {
                let _ = send_rsp_packet(&mut client.stream, reason);
            }
            None => self.wait_for_gdb(emu, pc),
        }
        while let Some(client) = &mut self.client {
            let Ok(packet) = client.packets.recv() else {
                self.detach(emu);
                break;
            };
            if !client.no_ack {
                let _ = client.stream.write_all(b"+");
            }
            // `C` and `S` carry a signal to deliver, which the guest does not have.
            match packet.as_bytes().first() {
                Some(b'c' | b'C') => break,
                Some(b's' | b'S') => {
                    self.step = true;
                    break;
                }
                Some(b'D' | b'k') => {
                    let _ = send_rsp_packet(&mut client.stream, "OK");
                    self.detach(emu);
                    break;
                }
                _ => {}
            }
            let reply = self.answer(emu, &packet);
            if let Some(client) = &mut self.client {
                let _ = send_rsp_packet(&mut client.stream, &reply);
                client.no_ack |= packet == "QStartNoAckMode";
            }
        }
        let pc = emu.uc().reg_read(RegisterARM64::PC).unwrap_or(pc);
        self.skip = Some(pc);
        pc
    }

    fn answer(&mut self, emu: &mut AndroidEmulator, packet: &str) -> String {
        let done = |ok: bool| if ok { "OK" } else { "E01" }.to_string();
        if let Some(at) = strip_any(packet, &["Z0,", "Z1,"]).and_then(parse_bp_addr) {
            self.insert(emu, at);
            return done(at == RET_MAGIC_ADDR || self.hooks.contains_key(&at));
        }
        if let Some(at) = strip_any(packet, &["z0,", "z1,"]).and_then(parse_bp_addr) {
            self.remove(emu, at);
            return done(true);
        }
        if let Some(part) = packet.strip_prefix("qXfer:features:read:target.xml:") {
            // Without an OS, gdb asks the target for its libraries instead of a Linux `link_map`.
            let xml = AARCH64_TARGET_XML.replace("</architecture>", "</architecture><osabi>none</osabi>");
            return xfer_part(&xml, part);
        }
        if let Some(part) = packet.strip_prefix("qXfer:libraries:read::") {
            return xfer_part(&library_list(emu), part);
        }
        if packet.starts_with("qSupported") {
            return "PacketSize=4000;QStartNoAckMode+;qXfer:features:read+;qXfer:libraries:read+"
                .to_string();
        }
        match (packet, packet.chars().next()) {
            ("?", _) => self.last_stop.clone(),
            ("QStartNoAckMode", _) => "OK".to_string(),
            ("qC", _) => "QC1".to_string(),
            ("qAttached", _) => "1".to_string(),
            ("qfThreadInfo", _) => "m1".to_string(),
            ("qsThreadInfo", _) => "l".to_string(),
            ("g", _) => read_all_regs_hex(emu).unwrap_or_else(|_| "E01".to_string()),
            (_, Some('H' | 'T')) => "OK".to_string(),
            (_, Some('G')) => done(write_all_regs_hex(emu, &packet[1..]).is_ok()),
            (_, Some('p')) => read_single_reg_hex(emu, &packet[1..]),
            (_, Some('P')) => write_single_reg_hex(emu, &packet[1..]),
            (_, Some('m')) if in_trampoline(&packet[1..]) => "E01".to_string(),
            (_, Some('m')) => read_mem_hex(emu, &packet[1..]),
            (_, Some('M')) => write_mem_hex(emu, &packet[1..]),
            _ => String::new(),
        }
    }

    fn wait_for_gdb(&mut self, emu: &mut AndroidEmulator, pc: u64) {
        let addr = self
            .listener
            .local_addr()
            .map_or_else(|_| "?".to_string(), |a| a.to_string());
        let dirs: Vec<_> = emu
            .linker()
            .search_paths()
            .iter()
            .map(|p| p.display().to_string())
            .collect();
        let symbols = if dirs.is_empty() {
            String::new()
        } else {
            format!(" -iex 'set solib-search-path {}'", dirs.join(":"))
        };
        eprintln!(
            "{}stopped at {}, waiting for: gdb{symbols} -ex 'target remote {addr}'",
            self.options.prefix,
            locate(emu, pc)
        );
        let client = self.listener.accept().and_then(|(s, _)| Client::new(s));
        // The stops of `break_at` led here; from now on there are gdb's own.
        for at in self.hooks.keys().copied().collect::<Vec<_>>() {
            self.remove(emu, at);
        }
        self.options.break_at.clear();
        self.modules = emu.linker().load_order().len();
        let Ok(client) = client else { return };
        // Ctrl-C arrives while the guest runs, so every block looks for it.
        let interrupt = Arc::clone(&client.interrupt);
        let uc = emu.uc_mut();
        self.poll = uc
            .add_block_hook(0, u64::MAX, move |uc, _, _| {
                if interrupt.load(Ordering::Relaxed) {
                    let _ = uc.emu_stop();
                }
            })
            .ok();
        let _ = uc.ctl_flush_tb();
        self.client = Some(client);
    }
}

impl Drop for LiveGdb {
    fn drop(&mut self) {
        if let Some(client) = &mut self.client {
            let _ = send_rsp_packet(&mut client.stream, "W00");
        }
    }
}

impl Client {
    fn new(stream: TcpStream) -> std::io::Result<Self> {
        stream.set_nodelay(true)?;
        let interrupt = Arc::new(AtomicBool::new(false));
        let (tx, packets) = sync_channel(16);
        let mut reader = BufReader::new(stream.try_clone()?);
        let seen = Arc::clone(&interrupt);
        std::thread::Builder::new()
            .name("gdb-reader".to_string())
            .spawn(move || {
                while let Some(packet) = next_packet(&mut reader, &seen) {
                    if tx.send(packet).is_err() {
                        break;
                    }
                }
            })?;
        Ok(Self {
            stream,
            packets,
            interrupt,
            no_ack: false,
        })
    }
}

/// The next `$payload#cs` packet. A Ctrl-C byte between packets sets `interrupt`.
fn next_packet(reader: &mut impl Read, interrupt: &AtomicBool) -> Option<String> {
    let mut bytes = reader.bytes().map_while(std::result::Result::ok);
    loop {
        match bytes.next()? {
            b'$' => break,
            0x03 => interrupt.store(true, Ordering::Relaxed),
            _ => {}
        }
    }
    let payload: Vec<u8> = bytes.by_ref().take_while(|&b| b != b'#').collect();
    let _checksum = (bytes.next()?, bytes.next()?);
    Some(String::from_utf8_lossy(&payload).into_owned())
}

fn strip_any<'a>(text: &'a str, prefixes: &[&str]) -> Option<&'a str> {
    prefixes.iter().find_map(|p| text.strip_prefix(p))
}

/// The address `libfoo.so!0x1234`, `libfoo.so!symbol` or `0x1234` names, once its library is loaded.
fn resolve(emu: &AndroidEmulator, spec: &str) -> Option<u64> {
    let number = |s: &str| match s.strip_prefix("0x") {
        Some(hex) => u64::from_str_radix(hex, 16).ok(),
        None => s.parse().ok(),
    };
    let Some((lib, place)) = spec.split_once('!') else {
        return number(spec);
    };
    let module = emu.linker().get_module(lib)?;
    match number(place) {
        Some(offset) => Some(module.base_addr + offset),
        None => module.find_symbol(place).ok(),
    }
}

/// Whether an `addr,length` read starts in the stubs that stand for libc and `JNIEnv` functions.
/// They have no code of their own to show, and gdb finds the caller of code it cannot read by the
/// link register, which is what makes `next` and `finish` work there.
fn in_trampoline(read: &str) -> bool {
    parse_bp_addr(read).is_some_and(crate::loader::sys_stubs::is_emulated_code)
}

fn locate(emu: &AndroidEmulator, pc: u64) -> String {
    emu.linker()
        .all_modules()
        .iter()
        .find(|m| (m.base_addr..m.base_addr + m.image_size).contains(&pc))
        .map_or_else(
            || format!("{pc:#x}"),
            |m| format!("{}!{:#x}", m.name, pc - m.base_addr),
        )
}

fn library_list(emu: &AndroidEmulator) -> String {
    let escape = |s: &str| s.replace('&', "&amp;").replace('<', "&lt;").replace('"', "&quot;");
    let mut names = HashSet::new();
    let mut out = String::from("<library-list>");
    for m in emu.linker().all_modules() {
        if names.insert(m.name.clone()) {
            out.push_str(&format!(
                "<library name=\"{}\"><segment address=\"{:#x}\"/></library>",
                escape(&m.name),
                m.base_addr
            ));
        }
    }
    out + "</library-list>"
}

impl AndroidEmulator {
    /// Waits for gdb where `options` say, once guest code gets there, and then lets it debug
    /// everything this emulator runs. Only on the `unicorn` backend.
    pub fn listen_for_gdb(&mut self, addr: &str, options: GdbOptions) -> Result<SocketAddr> {
        anyhow::ensure!(
            self.backend_kind().supports_gdb(),
            "gdb needs the `unicorn` backend, not `{}`",
            self.backend_kind()
        );
        let gdb = LiveGdb::listen(addr, options)?;
        let bound = gdb.listener.local_addr()?;
        self.gdb = Some(Box::new(gdb));
        Ok(bound)
    }
}
