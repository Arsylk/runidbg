//! Which methods Android's Binder interfaces have, by API level.
//!
//! Their methods change between versions (`IPackageManager.getPackageInfo(String, int, int)`
//! became `(String, long, int)` in API 33), and native code finds out which one is there by
//! asking `GetMethodID` for both. The table has every method of every AIDL interface of the boot
//! class path, so one it does not list does not exist. No other class is judged: what is known
//! of those is not complete.
//!
//! `tools/framework_methods.py` writes the table.

use std::collections::HashMap;
use std::io::Read;
use std::sync::OnceLock;

/// The API levels of the table's mask bits. API 32 has the interfaces of 31.
const APIS: [u32; 5] = [31, 33, 34, 35, 36];
const PROXY: &str = "$Stub$Proxy";

/// What any object has.
const OBJECT_METHODS: [&str; 11] = [
    "clone()Ljava/lang/Object;",
    "equals(Ljava/lang/Object;)Z",
    "finalize()V",
    "getClass()Ljava/lang/Class;",
    "hashCode()I",
    "notify()V",
    "notifyAll()V",
    "toString()Ljava/lang/String;",
    "wait()V",
    "wait(J)V",
    "wait(JI)V",
];

/// The methods of each interface, each with the levels that have it.
type Table = HashMap<&'static str, HashMap<&'static str, u8>>;

fn table() -> &'static Table {
    static TABLE: OnceLock<Table> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut text = String::new();
        let packed = &include_bytes!("binder_methods.txt.gz")[..];
        if flate2::read::GzDecoder::new(packed)
            .read_to_string(&mut text)
            .is_err()
        {
            return Table::new();
        }
        let mut out = Table::new();
        let mut class = "";
        for line in text.leak().lines() {
            let Some(method) = line.strip_prefix(' ') else {
                class = line;
                continue;
            };
            if let Some((mask, method)) = method.split_once(' ') {
                let mask = u8::from_str_radix(mask, 16).unwrap_or(0);
                out.entry(class).or_default().insert(method, mask);
            }
        }
        out
    })
}

/// Whether the framework of API level `sdk` has the Binder interface or proxy `class` (with
/// slashes) without the method `name` of descriptor `sig`. False for any class that is no such
/// interface at that level, and below API 31.
pub fn lacks_method(sdk: u32, class: &str, name: &str, sig: &str) -> bool {
    let Some(bit) = APIS.iter().rposition(|&api| api <= sdk) else {
        return false;
    };
    let interface = class.strip_suffix(PROXY).unwrap_or(class);
    // Cheap for the lookups of other classes: they need no table.
    let simple = interface.rsplit(['/', '$']).next().unwrap_or_default();
    if !simple.starts_with('I') {
        return false;
    }
    let Some(methods) = table().get(interface) else {
        return false;
    };
    let has = |mask: u8| mask >> bit & 1 != 0;
    if !methods.values().any(|&mask| has(mask)) {
        return false;
    }
    let method = format!("{name}{sig}");
    !methods.get(method.as_str()).is_some_and(|&mask| has(mask))
        && !OBJECT_METHODS.contains(&method.as_str())
}
