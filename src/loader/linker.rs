use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use goblin::elf::header::EM_AARCH64;
use goblin::elf::program_header::PT_TLS;
use goblin::elf::reloc::{
    R_AARCH64_ABS64, R_AARCH64_GLOB_DAT, R_AARCH64_IRELATIVE, R_AARCH64_JUMP_SLOT,
    R_AARCH64_RELATIVE, R_AARCH64_TLS_TPREL,
};
use goblin::elf::Elf;
use unicorn_engine::RegisterARM64;

use crate::backend::CpuBackend;

use crate::cpu::{CpuContext, RET_MAGIC_ADDR, TLS_BASE, TLS_SIZE};
use crate::error::{EmuError, EmuResult};
use crate::loader::elf::{
    apply_relr_relocations, compute_phdr_vaddr, extract_android_packed_relocs, extract_dynsyms,
    extract_init_array, map_pt_load_segments, prepare_elf_bytes, protect_relro, DecodedReloc, LoadedModule,
};
use crate::loader::layout::{APP_MODULE_BASE, SYS_MODULE_BASE};
use crate::loader::trampoline::{HleBuiltin, TrampolineTable, TLSDESC_RESOLVER_STUB_ADDR};
use crate::memory::{align_up, MemoryManager, PAGE_SIZE};

const R_AARCH64_ABS32_TYPE: u32 = 258;
const R_AARCH64_PREL32_TYPE: u32 = 261;
const R_AARCH64_TLSDESC_TYPE: u32 = 1031;

const MODULE_ALIGN: u64 = 0x0010_0000; // 1MB 模块间隔对齐
/// Prefix of the names further libraries of one file name are registered under.
const EXTRA_COPY_DIR: &str = "/copy";

/// What tells a loaded library apart from another one, beyond the name it is registered under.
///
/// Kept beside [`LoadedModule`] and not in tapes: a module without an identity (restored from a tape,
/// a synthetic stub) is matched by name only.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModuleIdentity {
    /// `DT_SONAME`, the only name bionic matches a bare `dlopen("libfoo.so")` against.
    pub soname: Option<String>,
    /// Where the library lies on the device, when the caller knows it (`System.load(path)`).
    pub guest_path: Option<String>,
    /// Length and hash of the file.
    pub content: (usize, u64),
    /// Where the process sees it: `guest_path`, else its name in the app's library directory.
    pub shown_path: String,
}

impl ModuleIdentity {
    /// The [`content`](Self::content) of a file.
    pub fn content_of(bytes: &[u8]) -> (usize, u64) {
        use std::hash::Hasher;
        let mut h = std::collections::hash_map::DefaultHasher::new();
        h.write(bytes);
        (bytes.len(), h.finish())
    }

    /// Whether a bare `dlopen` of the library's file name can find it although its `DT_SONAME`
    /// differs. bionic then opens `<search path>/<name>` and recognises the same file, so the file
    /// has to lie in a directory the linker searches. An unknown place counts as one.
    pub fn found_by_file_name(&self) -> bool {
        let Some((dir, _)) = self.guest_path.as_deref().and_then(|p| p.rsplit_once('/')) else {
            return true;
        };
        dir.contains("!/lib/")
            || ["/system/", "/system_ext/", "/vendor/", "/product/", "/apex/"]
                .iter()
                .any(|p| dir.starts_with(p))
            || (dir.starts_with("/data/app/") && dir.contains("/lib/"))
    }
}

/// The file that is mapped for the library at `path`: the APK for one that lies in it uncompressed.
pub(crate) fn mapped_file(path: &str) -> &str {
    path.split_once("!/").map_or(path, |(apk, _)| apk)
}

/// Where the data of the uncompressed entry `name` starts in a ZIP file.
pub(crate) fn stored_entry_offset(zip: &[u8], name: &str) -> Option<u64> {
    let half = |at: usize| zip.get(at..at + 2).map(|b| usize::from(u16::from_le_bytes([b[0], b[1]])));
    let word = |at: usize| zip.get(at..at + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize);
    let end = (0..=zip.len().checked_sub(22)?).rev().take(0x1_0016).find(|&at| word(at) == Some(0x0605_4b50))?;
    let mut at = word(end + 16)?;
    for _ in 0..half(end + 10)? {
        if word(at)? != 0x0201_4b50 {
            return None;
        }
        let name_len = half(at + 28)?;
        if zip.get(at + 46..at + 46 + name_len)? == name.as_bytes() {
            let local = word(at + 42)?;
            let data = local + 30 + half(local + 26)? + half(local + 28)?;
            return (half(at + 10)? == 0).then_some(data as u64);
        }
        at += 46 + name_len + half(at + 30)? + half(at + 32)?;
    }
    None
}

struct StagedModule {
    name: String,
    base_addr: u64,
    bytes: Vec<u8>,
}

/// 动态链接器可序列化状态（供 `.rtape` 磁带持久化）
#[derive(Debug, Clone)]
pub(crate) struct LinkerTapeState {
    pub modules: Vec<LoadedModule>,
    pub aliases: Vec<(String, String)>,
    pub load_order: Vec<String>,
    pub next_sys_base: u64,
    pub next_app_base: u64,
    pub hle_overrides: Vec<String>,
    pub next_tls_offset: u64,
    pub search_paths: Vec<String>,
    pub memory_libs: Vec<(String, Vec<u8>)>,
}

/// 双轨混合动态链接器
///
/// 支持：
/// 1. 递归加载 `DT_NEEDED` 依赖库（从配置的 Sysroot / 搜索目录查找真实 Android Bionic `.so`）。
/// 2. 热点函数 HLE 劫持表（如 `malloc`/`memcpy`/`__system_property_get`），优先路由至原生 Rust 跳板实现。
/// 3. 完整 AArch64 重定位（含 `R_AARCH64_IRELATIVE` 与 `R_AARCH64_TLS_TPREL64`）。
/// 4. 按依赖顺序自动执行 `.init_array` / `DT_INIT` 构造器。
pub struct DynamicLinker {
    search_paths: Vec<PathBuf>,
    memory_libs: HashMap<String, Vec<u8>>,
    modules: HashMap<String, LoadedModule>,
    /// 模块别名表（`basename` / `DT_SONAME` -> `modules` 规范键），防止重复加载同名/同 SONAME 库
    aliases: HashMap<String, String>,
    /// Identity of each loaded module, by its key in `modules`.
    identities: HashMap<String, ModuleIdentity>,
    /// 正在递归加载中的模块名集合（防止循环/自依赖 `DT_NEEDED` 触发栈溢出）
    loading: HashSet<String>,
    load_order: Vec<String>,
    next_sys_base: u64,
    next_app_base: u64,
    /// 强制劫持到 HLE 跳板的符号集合（即便加载了真实 `libc.so` 也会被原生 Rust 实现接管）
    hle_overrides: HashSet<String>,
    /// 静态 TLS 偏移分配游标（相对于 `TPIDR_EL0`）
    next_tls_offset: u64,
    /// The app's library directory on the device (`ApplicationInfo.nativeLibraryDir`).
    app_library_dir: String,
    /// Path on the device of the library that is loaded next, and where it starts in the APK that
    /// holds it (`base.apk!/lib/arm64-v8a/libfoo.so`).
    next_guest_path: Option<(String, u64)>,
}

impl Default for DynamicLinker {
    fn default() -> Self {
        Self::new(true)
    }
}

impl DynamicLinker {
    /// 创建动态链接器；`enable_default_hle_accel = true` 时默认开启高频 libc 函数 HLE 加速
    pub fn new(enable_default_hle_accel: bool) -> Self {
        let mut hle_overrides = HashSet::new();
        if enable_default_hle_accel {
            for sym in [
                "malloc",
                "calloc",
                "realloc",
                "free",
                "memcpy",
                "memmove",
                "memset",
                "memcmp",
                "strlen",
                "__system_property_get",
                "__android_log_print",
            ] {
                hle_overrides.insert(sym.to_string());
            }
        }

        Self {
            search_paths: Vec::new(),
            memory_libs: HashMap::new(),
            modules: HashMap::new(),
            aliases: HashMap::new(),
            identities: HashMap::new(),
            loading: HashSet::new(),
            load_order: Vec::new(),
            next_sys_base: SYS_MODULE_BASE,
            next_app_base: APP_MODULE_BASE,
            hle_overrides,
            next_tls_offset: 0x3000, // 避开前部 Bionic 固定槽位与 pthread/errno 区
            app_library_dir: String::new(),
            next_guest_path: None,
        }
    }

    /// 添加 `.so` 依赖搜索目录（例如 Android API 30 sysroot `/system/lib64`）
    pub fn add_search_path(&mut self, dir: impl AsRef<Path>) {
        self.search_paths.push(dir.as_ref().to_path_buf());
    }

    /// 注册内存中的 `.so` 字节流（供 APK 加载后自动解析 `DT_NEEDED` 依赖，无需写临时文件）
    pub fn add_memory_library(&mut self, name: impl Into<String>, bytes: Vec<u8>) {
        self.memory_libs.insert(name.into(), bytes);
    }

    /// 按库名读取已注册的内存 `.so` 字节流
    pub fn get_memory_library(&self, name: &str) -> Option<&[u8]> {
        self.memory_libs.get(name).map(Vec::as_slice)
    }

    /// 手动启用或取消某个符号的 HLE 劫持覆盖
    pub fn set_hle_override(&mut self, symbol: &str, enabled: bool) {
        if enabled {
            self.hle_overrides.insert(symbol.to_string());
        } else {
            self.hle_overrides.remove(symbol);
        }
    }

    /// 返回按依赖拓扑顺序排列的已加载模块名列表
    pub fn load_order(&self) -> &[String] {
        &self.load_order
    }

    /// Host directories libraries are looked up in.
    pub fn search_paths(&self) -> &[PathBuf] {
        &self.search_paths
    }

    /// 返回按加载顺序排列的全部已加载模块副本
    pub fn all_modules(&self) -> Vec<LoadedModule> {
        self.load_order
            .iter()
            .filter_map(|name| self.modules.get(name).cloned())
            .collect()
    }

    /// 按模块名或别名（basename / `DT_SONAME`）查询已加载的 `LoadedModule`
    pub fn get_module(&self, name: &str) -> Option<&LoadedModule> {
        if let Some(m) = self.modules.get(name) {
            return Some(m);
        }
        if let Some(canon) = self.aliases.get(name) {
            return self.modules.get(canon);
        }
        let base = Path::new(name)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(name);
        self.modules
            .get(base)
            .or_else(|| self.aliases.get(base).and_then(|c| self.modules.get(c)))
    }

    /// The identity of the module registered under `name`, when known.
    pub fn module_identity(&self, name: &str) -> Option<&ModuleIdentity> {
        self.identities.get(name)
    }

    /// Records where the module registered under `name` lies on the device; the first path wins.
    /// Returns the path the process saw until now if that changes.
    pub(crate) fn set_module_guest_path(&mut self, name: &str, guest_path: &str) -> Option<String> {
        let id = self.identities.get_mut(name).filter(|id| id.guest_path.is_none())?;
        id.guest_path = Some(guest_path.to_string());
        Some(std::mem::replace(&mut id.shown_path, guest_path.to_string()))
    }

    /// Where the app's libraries lie on the device.
    pub(crate) fn set_app_library_dir(&mut self, dir: String) {
        self.app_library_dir = dir;
    }

    /// Where the library that is loaded next lies on the device.
    pub(crate) fn expect_library(&mut self, guest_path: String, file_start: u64) {
        self.next_guest_path = Some((guest_path, file_start));
    }

    /// The loaded module a load of `bytes` as `name` gives back, or the name to register the file
    /// under: Android keeps two different files apart even when they share a file name or
    /// `DT_SONAME`, and gives the existing handle for a file that is loaded already.
    fn resident_or_new_name(&self, name: String, bytes: &[u8]) -> Result<LoadedModule, String> {
        let Some(found) = self.get_module(&name) else {
            return Err(name);
        };
        let content = ModuleIdentity::content_of(bytes);
        let known = |m: &str| self.identities.get(m).map(|id| id.content);
        if known(&found.name).is_none_or(|c| c == content) {
            return Ok(found.clone());
        }
        let base = name.rsplit('/').next().unwrap_or(&name);
        // An earlier copy under a numbered name, or the next free one.
        let mut candidate = name.clone();
        let mut copy = 1u32;
        while let Some(m) = self.modules.get(&candidate) {
            if known(&candidate) == Some(content) {
                return Ok(m.clone());
            }
            copy += 1;
            candidate = format!("{EXTRA_COPY_DIR}/{copy}/{base}");
        }
        Err(candidate)
    }

    fn is_module_loaded(&self, name: &str) -> bool {
        self.modules.contains_key(name) || self.aliases.contains_key(name)
    }

    pub(crate) fn export_tape_state(&self) -> LinkerTapeState {
        LinkerTapeState {
            modules: self.all_modules(),
            aliases: self
                .aliases
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
            load_order: self.load_order.clone(),
            next_sys_base: self.next_sys_base,
            next_app_base: self.next_app_base,
            hle_overrides: self.hle_overrides.iter().cloned().collect(),
            next_tls_offset: self.next_tls_offset,
            search_paths: self
                .search_paths
                .iter()
                .map(|p| p.to_string_lossy().into_owned())
                .collect(),
            memory_libs: self
                .memory_libs
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
        }
    }

    pub(crate) fn restore_tape_state(&mut self, state: LinkerTapeState) {
        self.modules.clear();
        self.aliases.clear();
        self.loading.clear();
        for m in state.modules {
            let base = Path::new(&m.name)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(m.name.as_str())
                .to_string();
            if base != m.name {
                self.aliases.insert(base, m.name.clone());
            }
            self.modules.insert(m.name.clone(), m);
        }
        self.identities.retain(|n, _| self.modules.contains_key(n));
        for (alias, canonical) in state.aliases {
            if self.modules.contains_key(&canonical) {
                self.aliases.insert(alias, canonical);
            }
        }
        self.load_order = state.load_order;
        self.next_sys_base = state.next_sys_base;
        self.next_app_base = state.next_app_base;
        self.hle_overrides = state.hle_overrides.into_iter().collect();
        self.next_tls_offset = state.next_tls_offset;
        // 保留调用方在 Builder 中显式传入的 search_paths，并追加磁带中在当前宿主机存在的路径
        for p in state.search_paths {
            let pb = PathBuf::from(p);
            if pb.exists() && !self.search_paths.contains(&pb) {
                self.search_paths.push(pb);
            }
        }
        self.memory_libs = state.memory_libs.into_iter().collect();
    }

    /// 从文件路径加载目标 `.so`（递归加载 `DT_NEEDED` 依赖，并可选执行 `.init_array`）
    pub fn load_file<B: CpuBackend + ?Sized>(
        &mut self,
        uc: &mut B,
        mem: &mut MemoryManager,
        cpu: &CpuContext,
        trampolines: &mut TrampolineTable,
        path: impl AsRef<Path>,
        run_init: bool,
    ) -> EmuResult<LoadedModule> {
        let path_ref = path.as_ref();
        let name = path_ref
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("unknown.so")
            .to_string();

        if let Some(existing) = self.get_module(&name) {
            return Ok(existing.clone());
        }

        let bytes = fs::read(path_ref)?;
        self.load_bytes(uc, mem, cpu, trampolines, &bytes, name, false, run_init)
    }

    /// 从字节切片加载 `.so`（两阶段加载：Phase 1 映射全部依赖并发布符号，Phase 2 统一重定位，Phase 3 按拓扑顺序执行 `.init_array`）
    ///
    /// 内置 `loading` 防环集合（覆盖模块名、basename 与 `DT_SONAME`），既杜绝循环/自依赖 `DT_NEEDED` 栈溢出，
    /// 又确保 `A <-> B` 循环依赖双方都能正确解析彼此的导出符号。
    #[allow(clippy::too_many_arguments)]
    pub fn load_bytes<B: CpuBackend + ?Sized>(
        &mut self,
        uc: &mut B,
        mem: &mut MemoryManager,
        cpu: &CpuContext,
        trampolines: &mut TrampolineTable,
        bytes: &[u8],
        name: String,
        is_system_lib: bool,
        run_init: bool,
    ) -> EmuResult<LoadedModule> {
        let name = match self.resident_or_new_name(name, bytes) {
            Ok(existing) => {
                self.next_guest_path = None;
                return Ok(existing);
            }
            Err(name) => name,
        };
        let norm_name = Path::new(&name)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(name.as_str())
            .to_string();
        if self.loading.contains(&name) || self.loading.contains(&norm_name) {
            return Err(EmuError::InvalidElf(format!(
                "模块 `{name}` 正在加载中，禁止直接重入 load_bytes"
            )));
        }

        let prev_load_order_len = self.load_order.len();
        let prev_tls_offset = self.next_tls_offset;
        let mut inserted_keys: Vec<String> = Vec::new();
        let mut inserted_aliases: Vec<String> = Vec::new();
        let mut staged: Vec<StagedModule> = Vec::new();

        let rollback = |linker: &mut Self, keys: &[String], aliases: &[String]| {
            for k in keys {
                linker.modules.remove(k);
                linker.identities.remove(k);
            }
            for a in aliases {
                linker.aliases.remove(a);
            }
            linker.load_order.truncate(prev_load_order_len);
            linker.next_tls_offset = prev_tls_offset;
        };

        let stage_res = self.stage_module_tree(
            uc,
            mem,
            bytes.to_vec(),
            name.clone(),
            is_system_lib,
            &mut staged,
            &mut inserted_keys,
            &mut inserted_aliases,
        );
        self.loading.clear();
        self.next_guest_path = None;
        if let Err(err) = stage_res {
            rollback(self, &inserted_keys, &inserted_aliases);
            return Err(err);
        }

        // Phase 2a: 先对全部 staged 模块完成普通重定位（确保环依赖 A <-> B 双方 GOT/PLT 均已就绪）
        let mut per_mod_irelatives: Vec<Vec<(u64, u64)>> = Vec::with_capacity(staged.len());
        let reloc_res: EmuResult<()> = (|| {
            for item in &staged {
                let elf = Elf::parse(&item.bytes)?;
                let base_addr = item.base_addr;
                let mut irelatives = Vec::new();

                // 若模块包含 PT_TLS，预先在静态 TLS 区为其分配偏移并初始化 .tdata / 清零 .tbss
                let mut module_tls_off: Option<u64> = None;
                if let Some(tls_ph) = elf.program_headers.iter().find(|p| p.p_type == PT_TLS) {
                    if tls_ph.p_memsz > 0 {
                        let tls_align = tls_ph.p_align.clamp(16, PAGE_SIZE).next_power_of_two();
                        let tls_off = align_up(self.next_tls_offset, tls_align);
                        let tls_end = tls_off.saturating_add(align_up(tls_ph.p_memsz, 16));
                        if tls_end <= TLS_SIZE {
                            self.next_tls_offset = tls_end;
                            module_tls_off = Some(tls_off);
                            let dst = TLS_BASE + tls_off;
                            if mem.has_any_mapped_page_in(dst, dst + tls_ph.p_memsz - 1) {
                                let mut tls_img = vec![0u8; tls_ph.p_memsz as usize];
                                let foff = tls_ph.p_offset as usize;
                                let fsz = (tls_ph.p_filesz as usize).min(tls_img.len());
                                if fsz > 0 && foff.saturating_add(fsz) <= item.bytes.len() {
                                    tls_img[..fsz].copy_from_slice(&item.bytes[foff..foff + fsz]);
                                }
                                let _ = mem.write(uc, dst, &tls_img);
                            }
                        }
                    }
                }
                let mut tls_sym_offsets: HashMap<usize, u64> = HashMap::new();

                // 合并标准 DT_RELA / DT_REL / DT_JMPREL 与 Android DT_ANDROID_RELA / DT_ANDROID_REL
                let mut all_relocs: Vec<DecodedReloc> = elf
                    .dynrelas
                    .iter()
                    .chain(elf.dynrels.iter())
                    .chain(elf.pltrelocs.iter())
                    .map(|r| DecodedReloc {
                        r_offset: r.r_offset,
                        r_sym: r.r_sym,
                        r_type: r.r_type,
                        r_addend: r.r_addend,
                    })
                    .collect();
                all_relocs.extend(extract_android_packed_relocs(uc, mem, &elf, base_addr)?);

                for reloc in all_relocs {
                    let patch_addr = base_addr + reloc.r_offset;
                    let addend = match reloc.r_addend {
                        Some(a) => a,
                        None if matches!(
                            reloc.r_type,
                            R_AARCH64_RELATIVE
                                | R_AARCH64_ABS64
                                | R_AARCH64_IRELATIVE
                                | R_AARCH64_TLS_TPREL
                        ) =>
                        {
                            mem.read_u64(uc, patch_addr).unwrap_or(0) as i64
                        }
                        None if matches!(
                            reloc.r_type,
                            R_AARCH64_ABS32_TYPE | R_AARCH64_PREL32_TYPE
                        ) =>
                        {
                            let mut b = [0u8; 4];
                            if uc.mem_read(patch_addr, &mut b).is_ok() {
                                i32::from_le_bytes(b) as i64
                            } else {
                                0
                            }
                        }
                        None => 0,
                    };

                    match reloc.r_type {
                        R_AARCH64_RELATIVE => {
                            let target = base_addr.wrapping_add_signed(addend);
                            mem.write_u64(uc, patch_addr, target)?;
                        }
                        R_AARCH64_GLOB_DAT | R_AARCH64_ABS64 | R_AARCH64_JUMP_SLOT => {
                            if let Some(sym) = elf.dynsyms.get(reloc.r_sym) {
                                let sym_name = elf.dynstrtab.get_at(sym.st_name).unwrap_or("");
                                let is_weak = sym.st_bind() == goblin::elf::sym::STB_WEAK;
                                let sym_type = sym.st_type();
                                let min_obj_size = if addend > 0 {
                                    sym.st_size.max((addend as u64).saturating_add(64))
                                } else {
                                    sym.st_size
                                };
                                let resolved = self.resolve_symbol(
                                    uc,
                                    mem,
                                    trampolines,
                                    &elf.libraries,
                                    sym_name,
                                    if sym.st_value != 0 {
                                        Some(base_addr + sym.st_value)
                                    } else {
                                        None
                                    },
                                    is_weak,
                                    sym_type,
                                    min_obj_size,
                                    reloc.r_type,
                                )?;
                                let target = resolved.wrapping_add_signed(addend);
                                mem.write_u64(uc, patch_addr, target)?;
                            }
                        }
                        R_AARCH64_ABS32_TYPE | R_AARCH64_PREL32_TYPE => {
                            if let Some(sym) = elf.dynsyms.get(reloc.r_sym) {
                                let sym_name = elf.dynstrtab.get_at(sym.st_name).unwrap_or("");
                                let is_weak = sym.st_bind() == goblin::elf::sym::STB_WEAK;
                                let resolved = self.resolve_symbol(
                                    uc,
                                    mem,
                                    trampolines,
                                    &elf.libraries,
                                    sym_name,
                                    if sym.st_value != 0 {
                                        Some(base_addr + sym.st_value)
                                    } else {
                                        None
                                    },
                                    is_weak,
                                    sym.st_type(),
                                    sym.st_size,
                                    reloc.r_type,
                                )?;
                                let val = if reloc.r_type == R_AARCH64_PREL32_TYPE {
                                    resolved
                                        .wrapping_add_signed(addend)
                                        .wrapping_sub(patch_addr) as u32
                                } else {
                                    resolved.wrapping_add_signed(addend) as u32
                                };
                                mem.write_u32(uc, patch_addr, val)?;
                            }
                        }
                        R_AARCH64_IRELATIVE => {
                            let resolver_addr = base_addr.wrapping_add_signed(addend);
                            irelatives.push((patch_addr, resolver_addr));
                        }
                        R_AARCH64_TLS_TPREL | R_AARCH64_TLSDESC_TYPE => {
                            let tp_off = if reloc.r_sym == 0 {
                                if let Some(base_tls) = module_tls_off {
                                    base_tls.wrapping_add_signed(addend)
                                } else {
                                    let off = self.next_tls_offset;
                                    self.next_tls_offset = align_up(off + 8, 8);
                                    off.wrapping_add_signed(addend)
                                }
                            } else if let Some(sym) = elf.dynsyms.get(reloc.r_sym) {
                                if sym.st_shndx != 0 && module_tls_off.is_some() {
                                    module_tls_off
                                        .unwrap()
                                        .wrapping_add(sym.st_value)
                                        .wrapping_add_signed(addend)
                                } else {
                                    let slot_off =
                                        *tls_sym_offsets.entry(reloc.r_sym).or_insert_with(|| {
                                            let sz = align_up(sym.st_size.max(8), 8);
                                            let off = align_up(self.next_tls_offset, 8);
                                            self.next_tls_offset = off + sz;
                                            off
                                        });
                                    slot_off.wrapping_add_signed(addend)
                                }
                            } else {
                                let off = self.next_tls_offset;
                                self.next_tls_offset = align_up(off + 8, 8);
                                off.wrapping_add_signed(addend)
                            };
                            if reloc.r_type == R_AARCH64_TLSDESC_TYPE {
                                trampolines.init(uc, mem)?;
                                mem.write_u64(uc, patch_addr, TLSDESC_RESOLVER_STUB_ADDR)?;
                                mem.write_u64(uc, patch_addr + 8, tp_off)?;
                            } else {
                                mem.write_u64(uc, patch_addr, tp_off)?;
                            }
                        }
                        _ => {}
                    }
                }
                // 应用 DT_RELR / DT_ANDROID_RELR 紧凑相对重定位（须在 extract_init_array 之前完成）
                apply_relr_relocations(uc, mem, &elf, base_addr)?;
                per_mod_irelatives.push(irelatives);
            }

            // Phase 2b: 所有模块普通重定位完成后，再执行 R_AARCH64_IRELATIVE 解析器并提取 .init_array
            for (item, irelatives) in staged.iter().zip(per_mod_irelatives) {
                for (patch_addr, resolver_addr) in irelatives {
                    cpu.prepare_call(uc, &[])?;
                    uc.run_simple(resolver_addr, RET_MAGIC_ADDR, 0, 0)?;
                    let resolved_fn = uc.reg_read(RegisterARM64::X0)?;
                    mem.write_u64(uc, patch_addr, resolved_fn)?;
                }
                let elf = Elf::parse(&item.bytes)?;
                let init_array = extract_init_array(uc, mem, &elf, item.base_addr)?;
                protect_relro(uc, mem, &elf, item.base_addr)?;
                if let Some(m) = self.modules.get_mut(&item.name) {
                    m.init_array = init_array;
                }
            }
            Ok(())
        })();
        if let Err(err) = reloc_res {
            rollback(self, &inserted_keys, &inserted_aliases);
            return Err(err);
        }

        // Phase 3: 按依赖拓扑顺序执行 .init_array / DT_INIT 构造器（失败同样回滚注册表）
        if run_init {
            for item in &staged {
                if let Some(m) = self.modules.get(&item.name).cloned() {
                    if let Err(err) = Self::run_init_array(uc, cpu, &m) {
                        rollback(self, &inserted_keys, &inserted_aliases);
                        return Err(err);
                    }
                }
            }
        }

        self.modules
            .get(&name)
            .cloned()
            .ok_or_else(|| EmuError::InvalidElf(format!("模块 `{name}` 加载后未注册")))
    }

    /// Phase 1: 递归解析并映射本模块及所有可达 `DT_NEEDED` 依赖，立即发布符号并按后序追加到 `staged`
    #[allow(clippy::too_many_arguments)]
    fn stage_module_tree<B: CpuBackend + ?Sized>(
        &mut self,
        uc: &mut B,
        mem: &mut MemoryManager,
        bytes: Vec<u8>,
        name: String,
        is_system_lib: bool,
        staged: &mut Vec<StagedModule>,
        inserted_keys: &mut Vec<String>,
        inserted_aliases: &mut Vec<String>,
    ) -> EmuResult<()> {
        // 兼容被加壳/内存转储工具篡改元数据的 ELF（如 e_shstrndx 指向整文件 NOBITS 段或 PT_DYNAMIC 指向截断副本）：
        // 仅向 Elf::parse 提供修补后的视图，PT_LOAD 映射保持原始 bytes 原样以防触发壳内头自校验。
        let prepared = prepare_elf_bytes(&bytes);
        let elf = Elf::parse(&prepared)?;
        if !elf.is_64 || elf.header.e_machine != EM_AARCH64 {
            return Err(EmuError::InvalidElf(format!(
                "模块 `{name}` 非 64 位 AArch64 ELF"
            )));
        }

        let norm_name = Path::new(&name)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(name.as_str())
            .to_string();
        let mut local_aliases = Vec::new();
        self.loading.insert(name.clone());
        self.loading.insert(norm_name.clone());
        if norm_name != name {
            local_aliases.push(norm_name.clone());
        }
        if let Some(soname) = elf.soname {
            let so_base = Path::new(soname)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(soname);
            self.loading.insert(soname.to_string());
            self.loading.insert(so_base.to_string());
            if soname != name {
                local_aliases.push(soname.to_string());
            }
            if so_base != name && so_base != soname {
                local_aliases.push(so_base.to_string());
            }
        }

        // 先为本模块分配加载基址、映射 PT_LOAD 并发布导出符号，使循环依赖的对端模块也能解析到本模块符号
        let base_addr = if is_system_lib {
            self.next_sys_base
        } else {
            self.next_app_base
        };
        let (guest_path, file_start) = self.next_guest_path.take().unzip();
        let vma_label = match &guest_path {
            Some(path) => path.clone(),
            None if is_system_lib => format!("/system/lib64/{norm_name}"),
            None => format!("{}/{norm_name}", self.app_library_dir),
        };
        let max_vaddr = {
            let file = mapped_file(&vma_label);
            map_pt_load_segments(uc, mem, &elf, &bytes, base_addr, file, file_start.unwrap_or(0))?
        };
        let image_size = align_up(max_vaddr.max(PAGE_SIZE), PAGE_SIZE);
        if is_system_lib {
            self.next_sys_base = align_up(base_addr + image_size + PAGE_SIZE, MODULE_ALIGN);
        } else {
            self.next_app_base = align_up(base_addr + image_size + PAGE_SIZE, MODULE_ALIGN);
        }

        let symbols = extract_dynsyms(&elf, base_addr);
        let needed: Vec<String> = elf.libraries.iter().map(|s| s.to_string()).collect();
        let (phdr_addr, phnum) = compute_phdr_vaddr(&elf, base_addr);

        let module = LoadedModule {
            name: name.clone(),
            base_addr,
            image_size,
            phdr_addr,
            phnum,
            symbols,
            needed: needed.clone(),
            init_array: Vec::new(),
        };
        self.modules.insert(name.clone(), module);
        self.identities.insert(
            name.clone(),
            ModuleIdentity {
                soname: elf.soname.map(str::to_string),
                guest_path,
                content: ModuleIdentity::content_of(&bytes),
                shown_path: vma_label,
            },
        );
        inserted_keys.push(name.clone());
        for alias in local_aliases {
            if !self.aliases.contains_key(&alias) && !self.modules.contains_key(&alias) {
                self.aliases.insert(alias.clone(), name.clone());
                inserted_aliases.push(alias);
            }
        }

        // 递归映射所有未加载的 DT_NEEDED 依赖（规范化为 basename，避免绝对路径穿越宿主机文件系统）
        for dep in &needed {
            let dep_base = Path::new(dep)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(dep.as_str());
            if dep_base.is_empty()
                || self.is_module_loaded(dep)
                || self.is_module_loaded(dep_base)
                || self.loading.contains(dep)
                || self.loading.contains(dep_base)
            {
                continue;
            }
            if let Some(dep_bytes) = self
                .memory_libs
                .get(dep_base)
                .or_else(|| self.memory_libs.get(dep))
                .cloned()
            {
                self.stage_module_tree(
                    uc,
                    mem,
                    dep_bytes,
                    dep_base.to_string(),
                    false,
                    staged,
                    inserted_keys,
                    inserted_aliases,
                )?;
            } else if let Some(dep_path) = self.find_in_search_paths(dep_base) {
                let dep_bytes = fs::read(&dep_path)?;
                self.stage_module_tree(
                    uc,
                    mem,
                    dep_bytes,
                    dep_base.to_string(),
                    true,
                    staged,
                    inserted_keys,
                    inserted_aliases,
                )?;
            }
        }

        // 后序记录：依赖先重定位/初始化，本模块后重定位/初始化
        // StagedModule.bytes 仅用于 Phase 2a/2b 重新 Elf::parse，存入已修补视图（合法 ELF 零拷贝移动原始 bytes）
        let parse_bytes = match prepared {
            std::borrow::Cow::Borrowed(_) => bytes,
            std::borrow::Cow::Owned(repaired) => repaired,
        };
        self.load_order.push(name.clone());
        staged.push(StagedModule {
            name,
            base_addr,
            bytes: parse_bytes,
        });
        Ok(())
    }

    /// 符号解析优先级：
    /// 1) 若非数据符号且在 `hle_overrides` 加速白名单中 -> 强制路由到内置 HLE 函数跳板
    /// 2) 本模块内部定义符号 (`local_addr`)
    /// 3) 已加载依赖模块的全局导出符号
    /// 4) 内置 libc/Bionic 全局数据符号（`environ`/`stdin`/`__sF`/`__stack_chk_guard` 等，RW 数据区）
    /// 5) 若非数据符号且有内置 HLE 函数实现 -> 路由到内置 HLE 跳板
    /// 6) 弱符号未定义 -> `0`
    /// 7) 数据符号 (`STT_OBJECT` / `STT_COMMON`) 未实现 -> 分配 RW 零内存并打 WARN（绝不填可执行跳板）
    /// 8) 其余函数/未标注符号兜底 -> 分配 `UnimplementedStub` 跳板桩
    #[allow(clippy::too_many_arguments)]
    fn resolve_symbol<B: CpuBackend + ?Sized>(
        &self,
        uc: &mut B,
        mem: &mut MemoryManager,
        trampolines: &mut TrampolineTable,
        needed: &[&str],
        sym_name: &str,
        local_addr: Option<u64>,
        is_weak: bool,
        sym_type: u8,
        sym_size: u64,
        reloc_type: u32,
    ) -> EmuResult<u64> {
        let is_data_sym = matches!(
            sym_type,
            goblin::elf::sym::STT_OBJECT | goblin::elf::sym::STT_COMMON
        );
        let is_func_sym = sym_type == goblin::elf::sym::STT_FUNC;
        // An emulated function, at the address the library that exports it has it.
        let function = |table: &mut TrampolineTable, uc: &mut B, mem: &mut MemoryManager, action| {
            let slot = table.register(uc, mem, sym_name, action)?;
            Ok(table.guest_address(sym_name, slot, needed.iter().copied()))
        };

        if !is_data_sym && self.hle_overrides.contains(sym_name) {
            if let Some(builtin) = HleBuiltin::from_symbol(sym_name) {
                return function(trampolines, uc, mem, builtin);
            }
        }

        if let Some(addr) = local_addr {
            return Ok(addr);
        }

        for mod_name in &self.load_order {
            if let Some(m) = self.modules.get(mod_name) {
                if let Some(&addr) = m.symbols.get(sym_name) {
                    return Ok(addr);
                }
            }
        }

        if !is_func_sym
            && reloc_type != R_AARCH64_JUMP_SLOT
            && TrampolineTable::is_builtin_data_symbol(sym_name)
        {
            if let Some(addr) = trampolines.resolve_builtin_data_symbol(uc, mem, sym_name)? {
                let _ = trampolines.get_data_symbol_checked(sym_name, sym_size);
                return Ok(addr);
            }
        }
        // 跨模块一致性：若先前已有模块以 STT_OBJECT 分配过该数据符号，后续 STT_NOTYPE/STT_OBJECT 非 PLT 重定位直接复用同一 RW 地址并在尺寸超出时打 WARN
        if !is_func_sym && reloc_type != R_AARCH64_JUMP_SLOT {
            if let Some(addr) = trampolines.get_data_symbol_checked(sym_name, sym_size) {
                return Ok(addr);
            }
        }

        if !is_data_sym {
            if let Some(builtin) = HleBuiltin::from_symbol(sym_name) {
                return function(trampolines, uc, mem, builtin);
            }
        }

        if is_weak {
            return Ok(0);
        }

        if is_data_sym && reloc_type != R_AARCH64_JUMP_SLOT {
            return trampolines.alloc_unimplemented_data_symbol(uc, mem, sym_name, sym_size);
        }

        function(trampolines, uc, mem, HleBuiltin::UnimplementedStub(sym_name.to_string()))
    }

    /// 依次执行模块的 `DT_INIT` 与 `.init_array` 构造器
    pub fn run_init_array<B: CpuBackend + ?Sized>(
        uc: &mut B,
        cpu: &CpuContext,
        module: &LoadedModule,
    ) -> EmuResult<()> {
        for &init_fn in &module.init_array {
            cpu.prepare_call(uc, &[0, 0, 0])?;
            uc.run_simple(init_fn, RET_MAGIC_ADDR, 0, 0)?;
        }
        Ok(())
    }

    fn find_in_search_paths(&self, lib_name: &str) -> Option<PathBuf> {
        for dir in &self.search_paths {
            let candidate = dir.join(lib_name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
        None
    }
}
