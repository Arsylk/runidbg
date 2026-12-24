#[cfg(feature = "apk")]
pub mod apk;
pub mod dex;
pub mod elf;
pub mod layout;
pub mod linker;
pub(crate) mod pthread;
pub mod process_image;
pub(crate) mod stock_zlib;
pub mod sys_stubs;
pub mod trampoline;

#[cfg(feature = "apk")]
pub use apk::ApkPackage;
#[cfg(feature = "apk")]
pub use dex::extract_dex_entries_from_apk_bytes;
pub use dex::{DexClassInfo, DexFieldInfo, DexIndex, DexMethodInfo, DexValue};
pub use elf::{ElfLoader, LoadedModule};
pub use linker::{DynamicLinker, ModuleIdentity};
pub use trampoline::{attach_trampoline_hook, dispatch_trampoline_slot, HleBuiltin, TrampolineTable};
