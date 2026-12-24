//! gdb on the code a script runs, with JNI calls the script answers.
#![cfg(feature = "js")]

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::{Duration, Instant};

use runidbg_arm64_emu_tracer::cpu::RET_MAGIC_ADDR;
use runidbg_arm64_emu_tracer::script::JsRunner;

struct Gdb(TcpStream);

impl Gdb {
    fn connect(port: u16) -> Self {
        let end = Instant::now() + Duration::from_secs(20);
        loop {
            match TcpStream::connect(("127.0.0.1", port)) {
                Ok(s) => {
                    s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
                    return Self(s);
                }
                Err(e) => assert!(Instant::now() < end, "{e}"),
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    fn send(&mut self, packet: &str) {
        let sum = packet.bytes().fold(0u8, u8::wrapping_add);
        write!(self.0, "${packet}#{sum:02x}").unwrap();
    }

    fn receive(&mut self) -> String {
        let mut bytes = (&mut self.0).bytes().map(Result::unwrap);
        bytes.by_ref().find(|&b| b == b'$').unwrap();
        let text: Vec<u8> = bytes.by_ref().take_while(|&b| b != b'#').collect();
        bytes.by_ref().take(2).count();
        String::from_utf8(text).unwrap()
    }

    fn ask(&mut self, packet: &str) -> String {
        self.send(packet);
        self.receive()
    }

    fn reg(&mut self, n: u32) -> u64 {
        let hex = self.ask(&format!("p{n:x}"));
        u64::from_str_radix(&hex, 16).unwrap().swap_bytes()
    }
}

const PC: u32 = 32;

/// `si` over a JNI call waits for the answer, although the script runs native code to give it; a
/// breakpoint in that native code stops there; after a detach the guest runs on.
#[test]
fn gdb_steps_over_jni_calls_and_stops_in_native_code_called_back() {
    let port = TcpListener::bind("127.0.0.1:0")
        .and_then(|l| l.local_addr())
        .unwrap()
        .port();
    let guest = std::thread::spawn(move || {
        let script = r#"
const emu = Emu.create({ packageName: "com.example.gdb" });
const code = emu.mem.alloc(4096);
emu.mem.protect(code, 4096, "rwx");
const write = (at, insns) => emu.mem.writeBytes(at, new Uint8Array(new Uint32Array(insns).buffer));
// int inner(int n) { return n + 7; }
const inner = code + 0x100;
write(inner, [0x11001c00, 0xd65f03c0]);
// int outer(env, cls, mid) { return env->CallStaticIntMethod(cls, mid, 16) + 100; }
write(code, [
  0xa9be7bfd, 0xf9000bf3, 0xd2800c93,
  0xf9400008, 0xf9420508, 0xd2800203, 0xd63f0100,
  0x8b130000, 0xf9400bf3, 0xa8c27bfd, 0xd65f03c0,
]);
const env = emu.jni.envPtr;
const cls = emu.jni.findClass("com/example/Java");
const cstr = (s) => { const p = emu.mem.alloc(32); emu.mem.writeCString(p, s); return p; };
const getId = Number(emu.mem.readU64(Number(emu.mem.readU64(env)) + 113 * 8));
const mid = emu.call(getId, env, cls, cstr("bounce"), cstr("(I)I"));
emu.jni.onUnhandled((info) => emu.call(inner, info.args[0]));

emu.gdb.listen("127.0.0.1:PORT", { breakAt: code });
for (let i = 0; i < 3; i++) {
  const got = emu.call(code, env, cls, mid);
  if (got !== 123) throw new Error("call " + i + " gave " + got);
}
"#;
        JsRunner::run_source(&script.replace("PORT", &port.to_string())).unwrap();
    });

    let mut gdb = Gdb::connect(port);
    assert_eq!(gdb.ask("?"), "S05");
    let outer = gdb.reg(PC);
    // Six steps to `blr`, one onto the JNI function, one over the whole call.
    for _ in 0..8 {
        assert_eq!(gdb.ask("s"), "S05");
    }
    assert_eq!((gdb.reg(PC), gdb.reg(0)), (outer + 0x1c, 23));

    let inner = outer + 0x100;
    assert_eq!(gdb.ask(&format!("Z0,{inner:x},4")), "OK");
    assert_eq!(gdb.ask("c"), "S05");
    assert_eq!((gdb.reg(PC), gdb.reg(0)), (inner, 16));
    // `finish` from here: back at the host, which called it.
    assert_eq!(gdb.ask(&format!("Z0,{RET_MAGIC_ADDR:x},4")), "OK");
    assert_eq!(gdb.ask("c"), "S05");
    assert_eq!((gdb.reg(PC), gdb.reg(0)), (RET_MAGIC_ADDR, 23));

    assert_eq!(gdb.ask("D"), "OK");
    guest.join().unwrap();
}
