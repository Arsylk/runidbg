//! Which side answers a JNI call when the script is a host with a Java VM of its own.
#![cfg(feature = "js")]

use runidbg_arm64_emu_tracer::script::JsRunner;

/// `setHostObject` keeps the built-in models away from an object, and `onUnhandled(fn, { first })`
/// asks the host for constructors and static members, with the model for what it leaves open.
#[test]
fn host_owns_its_objects_and_answers_first() {
    JsRunner::run_source(
        r#"
const emu = Emu.create({ packageName: "com.example.host" });
if (Emu.bridgeApi !== 3) throw new Error("bridgeApi: " + Emu.bridgeApi);
const env = emu.jni.envPtr;
const slot = (i) => Number(emu.mem.readU64(Number(emu.mem.readU64(env)) + i * 8));
const cstr = (s) => { const p = emu.mem.alloc(128); emu.mem.writeCString(p, s); return p; };
const cls = (c) => emu.jni.findClass(c);
const mid = (c, n, s) => emu.call(slot(33), env, cls(c), cstr(n), cstr(s));
const smid = (c, n, s) => emu.call(slot(113), env, cls(c), cstr(n), cstr(s));
const text = (ref) => emu.jni.getString(ref);
const same = (got, want, what) => {
  if (got !== want) throw new Error(`${what}: ${got} instead of ${want}`);
};

const SB = "java/lang/StringBuilder";
const seen = [];
emu.jni.onUnhandled((info) => {
  seen.push(info.className + "." + info.name);
  if (info.name === "toString") return "from the host";
  if (info.name === "currentThread") return emu.jni.newString("host thread");
  if (info.kind === "NewObject" && info.className === "java/util/ArrayList") {
    const ref = emu.jni.newObject(info.className);
    emu.jni.setHostObject(ref);
    return ref;
  }
  if (info.name === "size") return 7;
  return undefined;
}, { first: true });

// A host object is asked for, a value is not one.
const theirs = emu.jni.newObject(SB, { old: 1 });
same(emu.jni.setHostObject(theirs), true, "setHostObject");
same(emu.jni.describeObject(theirs).kind, "host", "kind");
same(emu.jni.setHostObject(emu.jni.newString("x")), false, "a string is a value");
same(text(emu.call(slot(34), env, theirs, mid(SB, "toString", "()Ljava/lang/String;"))), "from the host", "host toString");

// The host answers static methods and constructors first.
const T = "java/lang/Thread";
same(text(emu.call(slot(114), env, cls(T), smid(T, "currentThread", "()Ljava/lang/Thread;"))), "host thread", "static");
const L = "java/util/ArrayList";
const list = emu.call(slot(28), env, cls(L), mid(L, "<init>", "()V"));
same(emu.call(slot(49), env, list, mid(L, "size", "()I")), 7, "host list");

// What it leaves open goes to the model, and the host is asked once.
seen.length = 0;
const own = emu.call(slot(28), env, cls(SB), mid(SB, "<init>", "(Ljava/lang/String;)V"), emu.jni.newString("mine"));
same(text(emu.call(slot(34), env, own, mid(SB, "toString", "()Ljava/lang/String;"))), "mine", "model builder");
same(seen.join(), SB + ".<init>", "asked once");

// Pure functions never leave the emulator.
seen.length = 0;
const S = "java/lang/String";
same(text(emu.call(slot(114), env, cls(S), smid(S, "valueOf", "(I)Ljava/lang/String;"), 5)), "5", "String.valueOf");
same(seen.length, 0, "pure calls stay local");
"#,
    )
    .unwrap();
}

/// `GetMethodID` of a Binder method the framework of the API level lacks throws
/// `NoSuchMethodError`, which is how native code picks the overload that is there.
#[test]
fn a_binder_method_the_api_level_lacks_does_not_resolve() {
    JsRunner::run_source(
        r#"
const emu = Emu.create({ packageName: "com.example.pm", device: { preset: "pixel8pro", sdkInt: 37 } });
const env = emu.jni.envPtr;
const slot = (i) => Number(emu.mem.readU64(Number(emu.mem.readU64(env)) + i * 8));
const cstr = (s) => { const p = emu.mem.alloc(256); emu.mem.writeCString(p, s); return p; };
const mid = (c, n, s) => emu.call(slot(33), env, emu.jni.findClass(c), cstr(n), cstr(s));
const check = (ok, what) => { if (!ok) throw new Error(what); };
const PM = "android/content/pm/IPackageManager$Stub$Proxy";
const INT = "(Ljava/lang/String;II)Landroid/content/pm/PackageInfo;";
const LONG = "(Ljava/lang/String;JI)Landroid/content/pm/PackageInfo;";

check(mid(PM, "getPackageInfo", INT) === 0, "the int overload resolved");
check(emu.call(slot(228), env) === 1, "ExceptionCheck");
const e = emu.jni.getException();
check(e.className.replace(/\//g, ".") === "java.lang.NoSuchMethodError", e.className);
check(e.message === `no non-static method "L${PM};.getPackageInfo${INT}"`, e.message);
emu.call(slot(17), env);
check(mid(PM, "getPackageInfo", LONG) !== 0, "the long overload");
check(mid("android/content/pm/IPackageManager", "asBinder", "()Landroid/os/IBinder;") !== 0, "asBinder");
check(mid(PM, "hashCode", "()I") !== 0, "a method of Object");
check(mid("com/example/IThing$Stub$Proxy", "x", "()V") !== 0, "a class of the app");
check(emu.call(slot(228), env) === 0, "no exception left");
emu.vfs.setDevice({ sdkInt: 32 });
check(mid(PM, "getPackageInfo", INT) !== 0, "API 32 has it");
emu.vfs.setDevice({ sdkInt: 34 });
emu.jni.hookMethod(PM, { ["getPackageInfo" + INT]: () => null });
check(mid(PM, "getPackageInfo", INT) !== 0, "a hooked method exists");
"#,
    )
    .unwrap();
}
