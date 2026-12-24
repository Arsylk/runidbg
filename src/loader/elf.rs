use std::borrow::Cow;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

use goblin::elf::header::EM_AARCH64;
use goblin::elf::program_header::{PF_R, PF_W, PF_X, PT_GNU_RELRO, PT_LOAD, PT_PHDR};
use goblin::elf::reloc::{
    R_AARCH64_ABS64, R_AARCH64_GLOB_DAT, R_AARCH64_JUMP_SLOT, R_AARCH64_RELATIVE,
};
use goblin::elf::section_header::{SHT_DYNAMIC, SHT_STRTAB};
use goblin::elf::Elf;
use unicorn_engine::unicorn_const::Prot;
use crate::backend::CpuBackend;

use crate::error::{EmuError, EmuResult};
use crate::memory::{align_up, MemoryManager, PAGE_SIZE};

const ELF64_EHDR_SIZE: usize = 64;
const ELF64_PHDR_SIZE: usize = 56;
const ELF64_SHDR_SIZE: usize = 64;
const SHN_XINDEX: u16 = 0xffff;

#[derive(Clone, Copy)]
struct DynamicRepair {
    ph_index: usize,
    old_offset: u64,
    new_offset: u64,
    old_filesz: u64,
    old_memsz: u64,
    new_filesz: u64,
    dynamic_vaddr: u64,
}

#[derive(Default)]
struct ElfRepairPlan {
    /// 需要写入 `e_shstrndx` 的新值。
    shstrndx: Option<u16>,
    /// 需要丢弃 section header 表（把 `e_shoff` / `e_shnum` / `e_shstrndx` 清零）。
    drop_section_table: bool,
    /// `PT_DYNAMIC` 修复信息。
    dynamic: Option<DynamicRepair>,
}

impl ElfRepairPlan {
    fn has_repairs(&self) -> bool {
        self.shstrndx.is_some() || self.drop_section_table || self.dynamic.is_some()
    }
}

#[derive(Clone, Copy)]
struct LoadSegment {
    offset: u64,
    vaddr: u64,
    filesz: u64,
    memsz: u64,
}

/// 返回仅供 `goblin::elf::Elf::parse` 使用的修复后 ELF 字节视图；合法 ELF 走 `Cow::Borrowed` 零拷贝。
///
/// 注意：调用方应始终使用**原始未修改字节**执行 `PT_LOAD` 内存映射或 `.rodata` 提取，
/// 确保 Guest 内存中 `base_addr + 0` 的 ELF Header / PHDR 与原始文件 100% 一致（避免触发加壳模块自校验失败）。
pub(crate) fn prepare_elf_bytes(bytes: &[u8]) -> Cow<'_, [u8]> {
    let plan = analyze_elf_repairs(bytes);
    if !plan.has_repairs() {
        return Cow::Borrowed(bytes);
    }
    let mut owned = bytes.to_vec();
    apply_elf_repairs(&mut owned, &plan);
    Cow::Owned(owned)
}

/// 针对加壳 / 内存转储工具产出的“可加载但元数据损坏”的 ELF 做保守原地修复（仅建议用于临时解析副本）。
#[cfg(test)]
pub(crate) fn repair_elf_metadata(bytes: &mut [u8]) -> bool {
    let plan = analyze_elf_repairs(bytes);
    if !plan.has_repairs() {
        return false;
    }
    apply_elf_repairs(bytes, &plan);
    true
}

fn apply_elf_repairs(bytes: &mut [u8], plan: &ElfRepairPlan) {
    if plan.drop_section_table {
        tracing::warn!(
            target: "runidbg::loader",
            "检测到损坏或越界的 ELF Section Header 表，解析副本已清空 e_shoff/e_shnum/e_shstrndx"
        );
        write_u64_le(bytes, 0x28, 0);
        write_u16_le(bytes, 0x3c, 0);
        write_u16_le(bytes, 0x3e, 0);
    } else if let Some(idx) = plan.shstrndx {
        let old_idx = read_u16_le(bytes, 0x3e).unwrap_or(0);
        tracing::warn!(
            target: "runidbg::loader",
            old_shstrndx = old_idx,
            new_shstrndx = idx,
            "检测到非法 e_shstrndx（如指向 SHT_NOBITS 或越界节），解析副本已自动修复"
        );
        write_u16_le(bytes, 0x3e, idx);
    }

    if let Some(dyn_rep) = plan.dynamic {
        tracing::warn!(
            target: "runidbg::loader",
            old_offset = format_args!("{:#x}", dyn_rep.old_offset),
            new_offset = format_args!("{:#x}", dyn_rep.new_offset),
            old_filesz = format_args!("{:#x}", dyn_rep.old_filesz),
            new_filesz = format_args!("{:#x}", dyn_rep.new_filesz),
            vaddr = format_args!("{:#x}", dyn_rep.dynamic_vaddr),
            "检测到 PT_DYNAMIC.p_offset 指向残缺副本，已按 p_vaddr 经 PT_LOAD 重定位解析偏移"
        );
        if let Some(ph_base) = read_u64_le(bytes, 0x20)
            .and_then(|v| usize::try_from(v).ok())
            .and_then(|phoff| {
                dyn_rep
                    .ph_index
                    .checked_mul(ELF64_PHDR_SIZE)
                    .and_then(|delta| phoff.checked_add(delta))
            })
        {
            if let Some(off_field) = ph_base.checked_add(8) {
                write_u64_le(bytes, off_field, dyn_rep.new_offset);
            }
            if dyn_rep.new_filesz != dyn_rep.old_filesz {
                if let Some(sz_field) = ph_base.checked_add(0x20) {
                    write_u64_le(bytes, sz_field, dyn_rep.new_filesz);
                }
                if dyn_rep.new_filesz > dyn_rep.old_memsz {
                    if let Some(memsz_field) = ph_base.checked_add(0x28) {
                        write_u64_le(bytes, memsz_field, dyn_rep.new_filesz);
                    }
                }
            }
        }
        // 若节表仍保留，同步 `.dynamic` section header，避免按 section 读取时仍指向残缺副本或保留过期 sh_size。
        if let (Some(shoff), Some(shnum), Some(shentsize)) = (
            read_u64_le(bytes, 0x28).and_then(|v| usize::try_from(v).ok()),
            read_u16_le(bytes, 0x3c),
            read_u16_le(bytes, 0x3a),
        ) {
            if shoff > 0 && shnum > 0 && usize::from(shentsize) == ELF64_SHDR_SIZE {
                for i in 0..usize::from(shnum) {
                    let Some(base) = i
                        .checked_mul(ELF64_SHDR_SIZE)
                        .and_then(|d| shoff.checked_add(d))
                    else {
                        break;
                    };
                    let is_dyn = base
                        .checked_add(4)
                        .and_then(|o| read_u32_le(bytes, o))
                        == Some(SHT_DYNAMIC);
                    if !is_dyn {
                        continue;
                    }
                    let sh_addr = base.checked_add(0x10).and_then(|o| read_u64_le(bytes, o));
                    let sh_off = base.checked_add(0x18).and_then(|o| read_u64_le(bytes, o));
                    if sh_off == Some(dyn_rep.old_offset) || sh_addr == Some(dyn_rep.dynamic_vaddr)
                    {
                        if let Some(addr_f) = base.checked_add(0x10) {
                            write_u64_le(bytes, addr_f, dyn_rep.dynamic_vaddr);
                        }
                        if let Some(off_f) = base.checked_add(0x18) {
                            write_u64_le(bytes, off_f, dyn_rep.new_offset);
                        }
                        if let Some(sz_f) = base.checked_add(0x20) {
                            write_u64_le(bytes, sz_f, dyn_rep.new_filesz);
                        }
                    }
                }
            }
        }
    }
}

fn analyze_elf_repairs(bytes: &[u8]) -> ElfRepairPlan {
    let mut plan = ElfRepairPlan::default();
    if bytes.len() < ELF64_EHDR_SIZE
        || &bytes[0..4] != b"\x7fELF"
        || bytes[4] != 2 // ELFCLASS64
        || bytes[5] != 1 // ELFDATA2LSB
        || read_u16_le(bytes, 0x12) != Some(EM_AARCH64)
    {
        return plan;
    }

    if analyze_section_table_unusable(bytes) {
        plan.drop_section_table = true;
    } else {
        match analyze_shstrndx(bytes) {
            ShstrndxAction::Keep => {}
            ShstrndxAction::Set(idx) => plan.shstrndx = Some(idx),
            ShstrndxAction::DropSectionTable => plan.drop_section_table = true,
        }
    }
    plan.dynamic = analyze_dynamic(bytes);
    plan
}

enum ShstrndxAction {
    Keep,
    Set(u16),
    DropSectionTable,
}

/// section header 表本身不可用时返回 true（此时清空 `e_shoff/e_shnum/e_shstrndx` 最安全）。
fn analyze_section_table_unusable(bytes: &[u8]) -> bool {
    let Some(shoff) = read_u64_le(bytes, 0x28) else {
        return false;
    };
    let Some(shnum) = read_u16_le(bytes, 0x3c) else {
        return false;
    };
    if shoff == 0 && shnum == 0 {
        return false;
    }
    let Some(shentsize) = read_u16_le(bytes, 0x3a) else {
        return false;
    };
    if usize::from(shentsize) != ELF64_SHDR_SIZE {
        return true;
    }
    if shnum == 0 {
        // goblin 只要 e_shoff != 0 就会读取 shdr[0] 并按 shdr[0].sh_size 解释为扩展节数：
        // 合法的 ELF64 扩展节表（ext_shnum > 0 且完整落于文件内）予以保留，否则丢弃残缺节表。
        let Some(sh0_end) = shoff.checked_add(ELF64_SHDR_SIZE as u64) else {
            return true;
        };
        if sh0_end > bytes.len() as u64 {
            return true;
        }
        let ext_shnum = usize::try_from(shoff)
            .ok()
            .and_then(|o| o.checked_add(0x20))
            .and_then(|o| read_u64_le(bytes, o))
            .unwrap_or(0);
        if ext_shnum == 0 {
            return true;
        }
        let Some(table_sz) = ext_shnum.checked_mul(ELF64_SHDR_SIZE as u64) else {
            return true;
        };
        let Some(table_end) = shoff.checked_add(table_sz) else {
            return true;
        };
        return table_end > bytes.len() as u64;
    }
    let Some(table_sz) = u64::from(shnum).checked_mul(ELF64_SHDR_SIZE as u64) else {
        return true;
    };
    let Some(table_end) = shoff.checked_add(table_sz) else {
        return true;
    };
    shoff == 0 || table_end > bytes.len() as u64
}

/// 校验 `shdr[0]` 是否可被 `goblin::elf::Elf::parse` 的 `get_strtab(&section_headers, 0)` 安全解析。
/// 注意：goblin 对 `e_shstrndx == 0` 不会跳过 `section_headers[0]`，而是直接按 `shdr[0]` 的范围校验并解析 UTF-8！
fn is_shdr0_strtab_safe(bytes: &[u8], shoff: u64) -> bool {
    let Some(base) = usize::try_from(shoff).ok() else {
        return false;
    };
    let Some(sh_type) = base.checked_add(4).and_then(|o| read_u32_le(bytes, o)) else {
        return false;
    };
    let Some(addr) = base.checked_add(0x10).and_then(|o| read_u64_le(bytes, o)) else {
        return false;
    };
    let Some(offset) = base.checked_add(0x18).and_then(|o| read_u64_le(bytes, o)) else {
        return false;
    };
    let Some(size) = base.checked_add(0x20).and_then(|o| read_u64_le(bytes, o)) else {
        return false;
    };
    if size == 0 {
        return offset <= bytes.len() as u64;
    }
    if sh_type != goblin::elf::section_header::SHT_NOBITS && addr.checked_add(size).is_none() {
        return false;
    }
    let Some(end) = offset.checked_add(size) else {
        return false;
    };
    let (Ok(start_u), Ok(end_u)) = (usize::try_from(offset), usize::try_from(end)) else {
        return false;
    };
    bytes
        .get(start_u..end_u)
        .is_some_and(|s| std::str::from_utf8(s).is_ok())
}

/// 若 `e_shstrndx` 指向的 section 不是合法 `SHT_STRTAB`，优先寻找真正的 `.shstrtab`（避开被 `sh_link` 引用的 `.dynstr`/`.strtab`）；
/// 找不到时在 `shdr[0]` 安全的情况下改为 `0` (`SHN_UNDEF`)，否则直接丢弃损坏节表避免 `goblin` 解析 `shdr[0]` 失败。
fn analyze_shstrndx(bytes: &[u8]) -> ShstrndxAction {
    let (Some(shoff), Some(shnum), Some(shstrndx)) = (
        read_u64_le(bytes, 0x28),
        read_u16_le(bytes, 0x3c),
        read_u16_le(bytes, 0x3e),
    ) else {
        return ShstrndxAction::Keep;
    };
    if shnum == 0 || shoff == 0 {
        return ShstrndxAction::Keep;
    }
    if shstrndx == 0 {
        // 标准 ELF 的 shdr[0] 全零，goblin 可安全得到空表；若 shdr[0] 已被篡改则继续尝试修复或丢弃节表
        if is_shdr0_strtab_safe(bytes, shoff) {
            return ShstrndxAction::Keep;
        }
    } else if shstrndx == SHN_XINDEX {
        // 兼容 ELF64 扩展节名表索引 SHN_XINDEX（真实索引在 shdr[0].sh_link）
        let link = usize::try_from(shoff)
            .ok()
            .and_then(|o| o.checked_add(0x28))
            .and_then(|o| read_u32_le(bytes, o));
        if let Some(real_idx) = link.and_then(|l| u16::try_from(l).ok()) {
            if real_idx < shnum && is_valid_strtab_section(bytes, shoff, shnum, real_idx) {
                return ShstrndxAction::Keep;
            }
        }
    } else if shstrndx < shnum && is_valid_strtab_section(bytes, shoff, shnum, shstrndx) {
        return ShstrndxAction::Keep;
    }

    // 收集被其他节（如 SHT_DYNAMIC / SHT_DYNSYM / SHT_SYMTAB）通过 sh_link 引用的字符串表，避免错选 .dynstr / .strtab
    let mut linked_strtabs = std::collections::HashSet::new();
    if let Ok(shoff_usize) = usize::try_from(shoff) {
        for i in 1..usize::from(shnum) {
            let Some(base) = i
                .checked_mul(ELF64_SHDR_SIZE)
                .and_then(|d| shoff_usize.checked_add(d))
            else {
                break;
            };
            if let Some(link) = base.checked_add(0x28).and_then(|o| read_u32_le(bytes, o)) {
                if link > 0 && link < u32::from(shnum) {
                    linked_strtabs.insert(link as u16);
                }
            }
        }
    }

    // 逆序扫描（.shstrtab 通常位于节表末尾），仅采纳未被 sh_link 占用且包含典型节名标记的 SHT_STRTAB
    for idx in (1..shnum).rev() {
        if linked_strtabs.contains(&idx) {
            continue;
        }
        if let Some(slice) = valid_strtab_slice(bytes, shoff, shnum, idx) {
            if slice.windows(10).any(|w| w == b".shstrtab\0")
                || slice.windows(6).any(|w| w == b".text\0")
                || slice.windows(9).any(|w| w == b".dynamic\0")
                || slice.windows(8).any(|w| w == b".rodata\0")
            {
                return ShstrndxAction::Set(idx);
            }
        }
    }
    if is_shdr0_strtab_safe(bytes, shoff) {
        ShstrndxAction::Set(0)
    } else {
        ShstrndxAction::DropSectionTable
    }
}

fn valid_strtab_slice(bytes: &[u8], shoff: u64, shnum: u16, index: u16) -> Option<&[u8]> {
    if index >= shnum {
        return None;
    }
    let shoff_usize = usize::try_from(shoff).ok()?;
    let base = usize::from(index)
        .checked_mul(ELF64_SHDR_SIZE)
        .and_then(|d| shoff_usize.checked_add(d))?;
    if read_u32_le(bytes, base.checked_add(4)?) != Some(SHT_STRTAB) {
        return None;
    }
    let addr = read_u64_le(bytes, base.checked_add(0x10)?)?;
    let offset = read_u64_le(bytes, base.checked_add(0x18)?)?;
    let size = read_u64_le(bytes, base.checked_add(0x20)?)?;
    // 与 goblin check_size_with_opts 保持一致：非空非 NOBITS 节的 sh_addr + sh_size 不可溢出
    if size > 0 {
        addr.checked_add(size)?;
    }
    let end = offset.checked_add(size)?;
    let start_u = usize::try_from(offset).ok()?;
    let end_u = usize::try_from(end).ok()?;
    let slice = bytes.get(start_u..end_u)?;
    std::str::from_utf8(slice).ok()?;
    Some(slice)
}

fn is_valid_strtab_section(bytes: &[u8], shoff: u64, shnum: u16, index: u16) -> bool {
    valid_strtab_slice(bytes, shoff, shnum, index).is_some()
}

/// 将 ELF 虚拟地址经 `PT_LOAD` 表映射为文件偏移（用于校验 `DT_STRTAB` / `DT_SYMTAB` 等 `d_ptr` 字段）。
fn vaddr_to_file_offset(loads: &[LoadSegment], bytes_len: u64, vaddr: u64) -> Option<u64> {
    if vaddr == 0 {
        return None;
    }
    for load in loads {
        let backed = load.filesz.min(load.memsz);
        if backed == 0 || vaddr < load.vaddr {
            continue;
        }
        let delta = vaddr - load.vaddr;
        if delta >= backed {
            continue;
        }
        if let Some(off) = load.offset.checked_add(delta) {
            if off < bytes_len {
                return Some(off);
            }
        }
    }
    None
}

/// 检测 `PT_DYNAMIC.p_offset` 是否指向残缺副本，并计算由 `p_vaddr` 经 `PT_LOAD` 映射出的真实偏移与长度。
fn analyze_dynamic(bytes: &[u8]) -> Option<DynamicRepair> {
    let phoff = read_u64_le(bytes, 0x20)?;
    let phentsize = read_u16_le(bytes, 0x36)?;
    let phnum = read_u16_le(bytes, 0x38)?;
    if phnum == 0 || usize::from(phentsize) != ELF64_PHDR_SIZE {
        return None;
    }
    let table_sz = u64::from(phnum).checked_mul(ELF64_PHDR_SIZE as u64)?;
    let table_end = phoff.checked_add(table_sz)?;
    if phoff == 0 || table_end > bytes.len() as u64 {
        return None;
    }
    let phoff_usize = usize::try_from(phoff).ok()?;

    let mut loads = Vec::new();
    let mut dynamic: Option<(usize, u64, u64, u64, u64)> = None;
    for i in 0..usize::from(phnum) {
        let base = i
            .checked_mul(ELF64_PHDR_SIZE)
            .and_then(|d| phoff_usize.checked_add(d))?;
        let p_type = read_u32_le(bytes, base)?;
        let p_offset = read_u64_le(bytes, base.checked_add(8)?)?;
        let p_vaddr = read_u64_le(bytes, base.checked_add(0x10)?)?;
        let p_filesz = read_u64_le(bytes, base.checked_add(0x20)?)?;
        let p_memsz = read_u64_le(bytes, base.checked_add(0x28)?)?;
        if p_type == PT_LOAD && p_memsz > 0 {
            loads.push(LoadSegment {
                offset: p_offset,
                vaddr: p_vaddr,
                filesz: p_filesz,
                memsz: p_memsz,
            });
        } else if p_type == goblin::elf::program_header::PT_DYNAMIC && dynamic.is_none() {
            // 与 goblin::elf::Dynamic::parse 一致：只取首个 PT_DYNAMIC
            dynamic = Some((i, p_offset, p_vaddr, p_filesz, p_memsz));
        }
    }
    let (ph_index, current_offset, dynamic_vaddr, current_filesz, current_memsz) = dynamic?;
    if current_filesz >= 16
        && looks_like_complete_dynamic(bytes, &loads, current_offset, current_filesz).is_some()
    {
        return None;
    }

    let bytes_len = bytes.len() as u64;
    for load in &loads {
        let backed = load.filesz.min(load.memsz);
        if backed == 0 || dynamic_vaddr < load.vaddr {
            continue;
        }
        let delta = dynamic_vaddr - load.vaddr;
        if delta >= backed {
            continue;
        }
        let Some(candidate) = load.offset.checked_add(delta) else {
            continue;
        };
        if candidate >= bytes_len {
            continue;
        }
        let avail = (backed - delta).min(bytes_len - candidate);
        if avail < 16 {
            continue;
        }
        // 依次按原 p_filesz -> 原 p_memsz -> 段剩余空间（上限 64 KiB）链式回退扫描到 DT_NULL，
        // 彻底覆盖 p_filesz 与 p_memsz 同时被截断（或为 0）的 dump 样本
        let fallback_scan = avail.min(64 * 1024);
        let found_sz = (current_filesz >= 16
            && current_filesz <= avail
            && looks_like_complete_dynamic(bytes, &loads, candidate, current_filesz).is_some())
        .then_some(current_filesz)
        .or_else(|| {
            (current_memsz >= 16 && current_memsz <= avail && current_memsz != current_filesz)
                .then(|| looks_like_complete_dynamic(bytes, &loads, candidate, current_memsz))
                .flatten()
        })
        .or_else(|| looks_like_complete_dynamic(bytes, &loads, candidate, fallback_scan));
        if let Some(new_filesz) = found_sz {
            if candidate == current_offset && new_filesz == current_filesz {
                continue;
            }
            return Some(DynamicRepair {
                ph_index,
                old_offset: current_offset,
                new_offset: candidate,
                old_filesz: current_filesz,
                old_memsz: current_memsz,
                new_filesz,
                dynamic_vaddr,
            });
        }
    }
    None
}

/// 判断给定文件偏移处是否是一份“完整”的 dynamic 表：以 `DT_NULL` 结束，且 `DT_STRTAB`/`DT_SYMTAB` 均有效映射于 `PT_LOAD` 内。
/// 若合法，返回截至 `DT_NULL`（含）的字节长度。
fn looks_like_complete_dynamic(
    bytes: &[u8],
    loads: &[LoadSegment],
    offset: u64,
    size: u64,
) -> Option<u64> {
    if size < 16 {
        return None;
    }
    let bytes_len = bytes.len() as u64;
    let end = offset.checked_add(size)?;
    if end > bytes_len {
        return None;
    }
    let off_usize = usize::try_from(offset).ok()?;
    let count = usize::try_from(size / 16).ok()?;
    let mut has_strtab = false;
    let mut has_symtab = false;
    let mut used_bytes: Option<u64> = None;
    for i in 0..count {
        let base = i.checked_mul(16).and_then(|d| off_usize.checked_add(d))?;
        let tag = read_u64_le(bytes, base)?;
        let val = read_u64_le(bytes, base.checked_add(8)?)?;
        if tag == 0 {
            used_bytes = Some(((i + 1) as u64).saturating_mul(16));
            break;
        }
        match tag {
            goblin::elf::dynamic::DT_STRTAB => {
                has_strtab = vaddr_to_file_offset(loads, bytes_len, val).is_some();
            }
            goblin::elf::dynamic::DT_SYMTAB => {
                has_symtab = vaddr_to_file_offset(loads, bytes_len, val).is_some();
            }
            _ => {}
        }
    }
    if has_strtab && has_symtab {
        used_bytes
    } else {
        None
    }
}

#[inline]
fn read_u16_le(bytes: &[u8], offset: usize) -> Option<u16> {
    let end = offset.checked_add(2)?;
    Some(u16::from_le_bytes(bytes.get(offset..end)?.try_into().ok()?))
}

#[inline]
fn read_u32_le(bytes: &[u8], offset: usize) -> Option<u32> {
    let end = offset.checked_add(4)?;
    Some(u32::from_le_bytes(bytes.get(offset..end)?.try_into().ok()?))
}

#[inline]
fn read_u64_le(bytes: &[u8], offset: usize) -> Option<u64> {
    let end = offset.checked_add(8)?;
    Some(u64::from_le_bytes(bytes.get(offset..end)?.try_into().ok()?))
}

#[inline]
fn write_u16_le(bytes: &mut [u8], offset: usize, value: u16) {
    if let Some(end) = offset.checked_add(2) {
        if let Some(dst) = bytes.get_mut(offset..end) {
            dst.copy_from_slice(&value.to_le_bytes());
        }
    }
}

#[inline]
fn write_u64_le(bytes: &mut [u8], offset: usize, value: u64) {
    if let Some(end) = offset.checked_add(8) {
        if let Some(dst) = bytes.get_mut(offset..end) {
            dst.copy_from_slice(&value.to_le_bytes());
        }
    }
}

/// 已加载的 ELF 模块元数据
#[derive(Debug, Clone)]
pub struct LoadedModule {
    pub name: String,
    pub base_addr: u64,
    pub image_size: u64,
    /// 映射到内存中的 ELF Program Header 表首地址（供 `dl_iterate_phdr` 填充 `dlpi_phdr`）
    pub phdr_addr: u64,
    /// ELF Program Header 条目数（`e_phnum`，供 `dl_iterate_phdr` 填充 `dlpi_phnum`）
    pub phnum: u16,
    /// 导出符号表：符号名 -> 运行时绝对虚拟地址
    pub symbols: HashMap<String, u64>,
    /// `DT_NEEDED` 依赖库列表
    pub needed: Vec<String>,
    /// `DT_INIT` 与 `DT_INIT_ARRAY` 构造器绝对地址列表（按执行顺序）
    pub init_array: Vec<u64>,
}

impl LoadedModule {
    /// 按名称查找导出函数/全局变量地址
    pub fn find_symbol(&self, name: &str) -> EmuResult<u64> {
        self.symbols
            .get(name)
            .copied()
            .ok_or_else(|| EmuError::SymbolNotFound(name.to_string()))
    }
}

/// 精简版 ARM64 ELF Loader（保留 v0.1 简洁接口，供单模块快速加载）
pub struct ElfLoader;

impl ElfLoader {
    /// 从文件路径加载 Android ARM64 `.so`
    pub fn load_so<B: CpuBackend + ?Sized>(
        uc: &mut B,
        mem: &mut MemoryManager,
        path: impl AsRef<Path>,
        base_addr: u64,
    ) -> EmuResult<LoadedModule> {
        let path_ref = path.as_ref();
        let bytes = fs::read(path_ref)?;
        let name = path_ref
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("unknown.so")
            .to_string();
        Self::load_bytes(uc, mem, &bytes, name, base_addr)
    }

    /// 从内存字节切片加载 Android ARM64 ELF 并完成基础重定位
    pub fn load_bytes<B: CpuBackend + ?Sized>(
        uc: &mut B,
        mem: &mut MemoryManager,
        bytes: &[u8],
        name: String,
        base_addr: u64,
    ) -> EmuResult<LoadedModule> {
        let prepared = prepare_elf_bytes(bytes);
        let elf = Elf::parse(&prepared)?;

        // 1. 校验架构与位宽：必须为 64-bit AArch64 ELF
        if !elf.is_64 || elf.header.e_machine != EM_AARCH64 {
            return Err(EmuError::InvalidElf(format!(
                "仅支持 64 位 AArch64 ELF (is_64={}, e_machine={})",
                elf.is_64, elf.header.e_machine
            )));
        }

        // 2. 遍历并映射所有 PT_LOAD 段（始终写入原始未修补 bytes，保持 Guest 内存中的 ELF Header / PHDR 原样）
        let vma_label = format!("/data/local/tmp/{name}");
        let max_vaddr = map_pt_load_segments(uc, mem, &elf, bytes, base_addr, &vma_label, 0)?;

        // 3. 解析 .dynsym 导出符号表
        let symbols = extract_dynsyms(&elf, base_addr);

        // 4. 处理基础重定位 (.rela.dyn / .rel.dyn / .rela.plt / DT_ANDROID_REL[A] / DT_RELR)
        let mut decoded: Vec<DecodedReloc> = elf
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
        decoded.extend(extract_android_packed_relocs(uc, mem, &elf, base_addr)?);
        for reloc in decoded {
            let patch_addr = base_addr + reloc.r_offset;
            let addend = match reloc.r_addend {
                Some(a) => a,
                None if matches!(reloc.r_type, R_AARCH64_RELATIVE | R_AARCH64_ABS64) => {
                    mem.read_u64(uc, patch_addr).unwrap_or(0) as i64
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
                        if sym.st_value != 0 {
                            let sym_addr = base_addr + sym.st_value;
                            let target = sym_addr.wrapping_add_signed(addend);
                            mem.write_u64(uc, patch_addr, target)?;
                        }
                    }
                }
                _ => {}
            }
        }
        apply_relr_relocations(uc, mem, &elf, base_addr)?;

        let needed = elf.libraries.iter().map(|s| s.to_string()).collect();
        let init_array = extract_init_array(uc, mem, &elf, base_addr)?;
        let (phdr_addr, phnum) = compute_phdr_vaddr(&elf, base_addr);

        Ok(LoadedModule {
            name,
            base_addr,
            image_size: align_up(max_vaddr, PAGE_SIZE),
            phdr_addr,
            phnum,
            symbols,
            needed,
            init_array,
        })
    }
}

/// 计算 ELF Program Header 表在内存中的虚拟地址与条目数 `(dlpi_phdr, dlpi_phnum)`
///
/// 严格校验整张 Program Header 表 `[off, off + phnum * e_phentsize)` 完整落于已映射 `PT_LOAD` 段内，
/// 避免返回未映射或被截断的悬空地址。
pub(crate) fn compute_phdr_vaddr(elf: &Elf<'_>, base_addr: u64) -> (u64, u16) {
    let phnum = elf.header.e_phnum;
    let phentsize = elf.header.e_phentsize as u64;
    if phnum == 0 || phentsize != 56 {
        return (0, 0);
    }
    let Some(table_size) = u64::from(phnum).checked_mul(phentsize) else {
        return (0, 0);
    };
    let is_vaddr_backed = |vaddr: u64| -> bool {
        let Some(vend) = vaddr.checked_add(table_size) else {
            return false;
        };
        elf.program_headers.iter().any(|load| {
            let backed = load.p_filesz.min(load.p_memsz);
            load.p_type == PT_LOAD
                && backed > 0
                && vaddr >= load.p_vaddr
                && load
                    .p_vaddr
                    .checked_add(backed)
                    .is_some_and(|load_end| vend <= load_end)
        })
    };
    if let Some(ph) = elf.program_headers.iter().find(|p| p.p_type == PT_PHDR) {
        if is_vaddr_backed(ph.p_vaddr) {
            return (base_addr.wrapping_add(ph.p_vaddr), phnum);
        }
    }
    let phoff = elf.header.e_phoff;
    let Some(ph_end) = phoff.checked_add(table_size) else {
        return (0, 0);
    };
    for ph in &elf.program_headers {
        let backed = ph.p_filesz.min(ph.p_memsz);
        if ph.p_type == PT_LOAD
            && backed > 0
            && phoff >= ph.p_offset
            && ph
                .p_offset
                .checked_add(backed)
                .is_some_and(|seg_end| ph_end <= seg_end)
        {
            return (
                base_addr
                    .wrapping_add(ph.p_vaddr)
                    .wrapping_add(phoff - ph.p_offset),
                phnum,
            );
        }
    }
    (0, 0)
}

/// 映射 ELF 中所有 `PT_LOAD` 段并返回最高虚拟地址偏移（`file_start`：ELF 在 `vma_label` 文件中的起始偏移，如未解压的 APK 条目）
pub(crate) fn map_pt_load_segments<B: CpuBackend + ?Sized>(
    uc: &mut B,
    mem: &mut MemoryManager,
    elf: &Elf<'_>,
    bytes: &[u8],
    base_addr: u64,
    vma_label: &str,
    file_start: u64,
) -> EmuResult<u64> {
    // 预先全量校验所有 PT_LOAD 段的文件范围与虚拟地址算术，避免中途报错留下脏页
    for ph in &elf.program_headers {
        if ph.p_type != PT_LOAD || ph.p_memsz == 0 {
            continue;
        }
        if ph.p_filesz > ph.p_memsz {
            return Err(EmuError::InvalidElf(format!(
                "PT_LOAD 段 filesz(0x{:x}) 大于 memsz(0x{:x})",
                ph.p_filesz, ph.p_memsz
            )));
        }
        let seg_end_rel = ph.p_vaddr.checked_add(ph.p_memsz).ok_or_else(|| {
            EmuError::InvalidElf(format!(
                "PT_LOAD 段虚拟地址溢出: vaddr=0x{:x}, memsz=0x{:x}",
                ph.p_vaddr, ph.p_memsz
            ))
        })?;
        base_addr.checked_add(seg_end_rel).ok_or_else(|| {
            EmuError::InvalidElf(format!(
                "PT_LOAD 段装载地址溢出: base=0x{base_addr:x}, end_rel=0x{seg_end_rel:x}"
            ))
        })?;
        if ph.p_filesz > 0 {
            let file_end = ph.p_offset.checked_add(ph.p_filesz).ok_or_else(|| {
                EmuError::InvalidElf(format!(
                    "PT_LOAD 段文件偏移溢出: offset=0x{:x}, filesz=0x{:x}",
                    ph.p_offset, ph.p_filesz
                ))
            })?;
            if file_end > bytes.len() as u64 {
                return Err(EmuError::InvalidElf(format!(
                    "PT_LOAD 段越界: offset=0x{:x}, filesz=0x{:x}",
                    ph.p_offset, ph.p_filesz
                )));
            }
        }
    }

    let mut min_start: Option<u64> = None;
    let mut max_vaddr: u64 = 0;
    for ph in &elf.program_headers {
        if ph.p_type != PT_LOAD || ph.p_memsz == 0 {
            continue;
        }

        let seg_vaddr = base_addr + ph.p_vaddr;
        let perms = elf_flags_to_prot(ph.p_flags);

        // As bionic's `ElfReader::LoadSegments`: the pages behind the file's part are named memory.
        let file_end = crate::memory::align_up(seg_vaddr + ph.p_filesz, PAGE_SIZE);
        let from_file = if ph.p_filesz == 0 { 0 } else { ph.p_memsz.min(file_end - seg_vaddr) };
        let mapped_start = crate::memory::align_down(seg_vaddr, PAGE_SIZE);
        mem.map_labeled(uc, seg_vaddr, from_file, perms, vma_label, file_start + ph.p_offset)?;
        let rest = ph.p_memsz - from_file;
        mem.map_labeled(uc, seg_vaddr + from_file, rest, perms, "[anon:.bss]", 0)?;
        min_start = Some(min_start.map_or(mapped_start, |prev| prev.min(mapped_start)));

        let file_off = ph.p_offset as usize;
        let file_sz = ph.p_filesz as usize;
        if file_sz > 0 {
            let file_end = file_off + file_sz;
            mem.write(uc, seg_vaddr, &bytes[file_off..file_end])?;
        }

        max_vaddr = max_vaddr.max(ph.p_vaddr + ph.p_memsz);
    }

    // 贴合真实 Android Bionic `ElfReader::ReserveAddressSpace`：
    // 为相邻 PT_LOAD 段之间的页对齐空洞（如 16KB/64KB `p_align` 间隙）保留 `PROT_NONE` 占位页，
    // 既保留越界访问的 `PROT` 保护，又确保跨多段 `mprotect(base, image_size, RWX)` 原子成功而非 `-ENOMEM`。
    const MAX_GAP_RESERVE_SPAN: u64 = 256 * 1024 * 1024;
    if let Some(span_start) = min_start {
        if let Some(raw_end) = base_addr.checked_add(max_vaddr) {
            if let Some(span_end) = crate::memory::align_up_checked(raw_end, crate::memory::PAGE_SIZE) {
                if span_end > span_start && (span_end - span_start) <= MAX_GAP_RESERVE_SPAN {
                    let mut cur = span_start;
                    while cur < span_end {
                        if mem.has_any_mapped_page_in(cur, cur) {
                            cur += crate::memory::PAGE_SIZE;
                            continue;
                        }
                        let gap_start = cur;
                        cur += crate::memory::PAGE_SIZE;
                        while cur < span_end && !mem.has_any_mapped_page_in(cur, cur) {
                            cur += crate::memory::PAGE_SIZE;
                        }
                        mem.map_labeled(
                            uc,
                            gap_start,
                            cur - gap_start,
                            Prot::NONE,
                            "[anon]",
                            0,
                        )?;
                    }
                }
            }
        }
    }
    Ok(max_vaddr)
}

/// Makes the `PT_GNU_RELRO` pages read-only, as bionic does once a library is relocated.
pub(crate) fn protect_relro<B: CpuBackend + ?Sized>(
    uc: &mut B,
    mem: &mut MemoryManager,
    elf: &Elf<'_>,
    base_addr: u64,
) -> EmuResult<()> {
    for ph in elf.program_headers.iter().filter(|p| p.p_type == PT_GNU_RELRO && p.p_memsz > 0) {
        let start = crate::memory::align_down(base_addr + ph.p_vaddr, PAGE_SIZE);
        let end = align_up(base_addr + ph.p_vaddr + ph.p_memsz, PAGE_SIZE);
        mem.mprotect(uc, start, end - start, Prot::READ)?;
    }
    Ok(())
}

/// 提取 `.dynsym` 中本模块定义的导出符号
pub(crate) fn extract_dynsyms(elf: &Elf<'_>, base_addr: u64) -> HashMap<String, u64> {
    let mut symbols = HashMap::new();
    for sym in elf.dynsyms.iter() {
        if sym.st_value == 0 {
            continue;
        }
        if let Some(sym_name) = elf.dynstrtab.get_at(sym.st_name) {
            if !sym_name.is_empty() {
                symbols.insert(sym_name.to_string(), base_addr + sym.st_value);
            }
        }
    }
    symbols
}

/// 统一重定位条目（兼容标准 `DT_RELA` / `DT_REL` / `DT_JMPREL` 与 Android `DT_ANDROID_RELA` / `DT_ANDROID_REL`）
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DecodedReloc {
    pub r_offset: u64,
    pub r_sym: usize,
    pub r_type: u32,
    pub r_addend: Option<i64>,
}

const DT_RELRSZ_TAG: u64 = 35;
const DT_RELR_TAG: u64 = 36;
const DT_ANDROID_REL_TAG: u64 = 0x6000_000f;
const DT_ANDROID_RELSZ_TAG: u64 = 0x6000_0010;
const DT_ANDROID_RELA_TAG: u64 = 0x6000_0011;
const DT_ANDROID_RELASZ_TAG: u64 = 0x6000_0012;
const DT_ANDROID_RELR_TAG: u64 = 0x6fff_e000;
const DT_ANDROID_RELRSZ_TAG: u64 = 0x6fff_e001;

fn read_sleb128(data: &[u8], pos: &mut usize) -> EmuResult<i64> {
    let mut result: u64 = 0;
    let mut shift: u32 = 0;
    loop {
        let &byte = data
            .get(*pos)
            .ok_or_else(|| EmuError::InvalidElf("APS2 SLEB128 流意外截断".to_string()))?;
        *pos += 1;
        if shift < 64 {
            result |= u64::from(byte & 0x7f) << shift;
        }
        shift += 7;
        if (byte & 0x80) == 0 {
            if shift < 64 && (byte & 0x40) != 0 {
                result |= !0u64 << shift;
            }
            return Ok(result as i64);
        }
        if shift > 70 {
            return Err(EmuError::InvalidElf("APS2 SLEB128 编码超过 10 字节".to_string()));
        }
    }
}

/// 解码 Android Bionic `APS2` 压缩重定位表（`DT_ANDROID_RELA` / `DT_ANDROID_REL`）
pub(crate) fn decode_aps2_relocs(data: &[u8], is_rela: bool) -> EmuResult<Vec<DecodedReloc>> {
    if data.len() < 4 || &data[0..4] != b"APS2" {
        return Err(EmuError::InvalidElf(
            "Android 压缩重定位表缺少 APS2 魔数头".to_string(),
        ));
    }
    const GROUPED_BY_INFO: u64 = 1;
    const GROUPED_BY_OFFSET_DELTA: u64 = 2;
    const GROUPED_BY_ADDEND: u64 = 4;
    const GROUP_HAS_ADDEND: u64 = 8;

    let mut pos = 4usize;
    let num_relocs = read_sleb128(data, &mut pos)?;
    if num_relocs < 0 || num_relocs > 16_000_000 {
        return Err(EmuError::InvalidElf(format!(
            "APS2 重定位数量非法: {num_relocs}"
        )));
    }
    let num_relocs = num_relocs as usize;
    let mut offset = read_sleb128(data, &mut pos)? as u64;
    let mut addend: i64 = 0;
    let mut out = Vec::with_capacity(num_relocs.min(65_536));

    while out.len() < num_relocs {
        let group_size = read_sleb128(data, &mut pos)?;
        if group_size <= 0 || out.len().saturating_add(group_size as usize) > num_relocs {
            return Err(EmuError::InvalidElf(format!(
                "APS2 重定位分组大小非法: {group_size}"
            )));
        }
        let group_flags = read_sleb128(data, &mut pos)? as u64;
        let group_offset_delta = if (group_flags & GROUPED_BY_OFFSET_DELTA) != 0 {
            read_sleb128(data, &mut pos)?
        } else {
            0
        };
        let group_info = if (group_flags & GROUPED_BY_INFO) != 0 {
            read_sleb128(data, &mut pos)? as u64
        } else {
            0
        };
        if (group_flags & GROUP_HAS_ADDEND) != 0 {
            if (group_flags & GROUPED_BY_ADDEND) != 0 {
                addend = addend.wrapping_add(read_sleb128(data, &mut pos)?);
            }
        } else {
            addend = 0;
        }

        for _ in 0..(group_size as usize) {
            if (group_flags & GROUPED_BY_OFFSET_DELTA) != 0 {
                offset = offset.wrapping_add_signed(group_offset_delta);
            } else {
                offset = offset.wrapping_add_signed(read_sleb128(data, &mut pos)?);
            }
            let r_info = if (group_flags & GROUPED_BY_INFO) != 0 {
                group_info
            } else {
                read_sleb128(data, &mut pos)? as u64
            };
            if (group_flags & GROUP_HAS_ADDEND) != 0 && (group_flags & GROUPED_BY_ADDEND) == 0 {
                addend = addend.wrapping_add(read_sleb128(data, &mut pos)?);
            }
            out.push(DecodedReloc {
                r_offset: offset,
                r_sym: (r_info >> 32) as usize,
                r_type: (r_info & 0xffff_ffff) as u32,
                r_addend: if is_rela { Some(addend) } else { None },
            });
        }
    }
    Ok(out)
}

/// 从已映射模块的 `PT_DYNAMIC` 中解析 `DT_ANDROID_RELA` / `DT_ANDROID_REL` 压缩重定位
pub(crate) fn extract_android_packed_relocs<B: CpuBackend + ?Sized>(
    uc: &B,
    mem: &MemoryManager,
    elf: &Elf<'_>,
    base_addr: u64,
) -> EmuResult<Vec<DecodedReloc>> {
    let Some(dynamic) = &elf.dynamic else {
        return Ok(Vec::new());
    };
    let mut android_rela: u64 = 0;
    let mut android_relasz: u64 = 0;
    let mut android_rel: u64 = 0;
    let mut android_relsz: u64 = 0;
    for d in &dynamic.dyns {
        match d.d_tag {
            DT_ANDROID_RELA_TAG => android_rela = d.d_val,
            DT_ANDROID_RELASZ_TAG => android_relasz = d.d_val,
            DT_ANDROID_REL_TAG => android_rel = d.d_val,
            DT_ANDROID_RELSZ_TAG => android_relsz = d.d_val,
            _ => {}
        }
    }
    let mut out = Vec::new();
    for (vaddr, sz, is_rela) in [
        (android_rela, android_relasz, true),
        (android_rel, android_relsz, false),
    ] {
        if vaddr == 0 || sz < 4 || sz > 64 * 1024 * 1024 {
            continue;
        }
        let raw = mem.read(uc, base_addr.wrapping_add(vaddr), sz as usize)?;
        out.extend(decode_aps2_relocs(&raw, is_rela)?);
    }
    Ok(out)
}

/// 应用 ELF64 紧凑相对重定位（`DT_RELR` 与 Android `DT_ANDROID_RELR`）
pub(crate) fn apply_relr_relocations<B: CpuBackend + ?Sized>(
    uc: &mut B,
    mem: &mut MemoryManager,
    elf: &Elf<'_>,
    base_addr: u64,
) -> EmuResult<usize> {
    let Some(dynamic) = &elf.dynamic else {
        return Ok(0);
    };
    let mut relr_vaddr: u64 = 0;
    let mut relr_sz: u64 = 0;
    let mut android_relr_vaddr: u64 = 0;
    let mut android_relr_sz: u64 = 0;
    for d in &dynamic.dyns {
        match d.d_tag {
            DT_RELR_TAG => relr_vaddr = d.d_val,
            DT_RELRSZ_TAG => relr_sz = d.d_val,
            DT_ANDROID_RELR_TAG => android_relr_vaddr = d.d_val,
            DT_ANDROID_RELRSZ_TAG => android_relr_sz = d.d_val,
            _ => {}
        }
    }

    let mut tables: Vec<(u64, u64)> = Vec::new();
    if relr_vaddr != 0 && relr_sz >= 8 {
        tables.push((relr_vaddr, relr_sz));
    }
    if android_relr_vaddr != 0
        && android_relr_sz >= 8
        && (android_relr_vaddr != relr_vaddr || android_relr_sz != relr_sz)
    {
        tables.push((android_relr_vaddr, android_relr_sz));
    }

    let mut applied = 0usize;
    for (vaddr, sz) in tables {
        let count = (sz / 8).min(4 * 1024 * 1024);
        let table_base = base_addr.wrapping_add(vaddr);
        let mut where_addr: u64 = 0;
        for i in 0..count {
            let entry = mem.read_u64(uc, table_base.wrapping_add(i * 8))?;
            if (entry & 1) == 0 {
                where_addr = base_addr.wrapping_add(entry);
                let cur = mem.read_u64(uc, where_addr)?;
                mem.write_u64(uc, where_addr, cur.wrapping_add(base_addr))?;
                where_addr = where_addr.wrapping_add(8);
                applied += 1;
            } else {
                let mut bitmap = entry >> 1;
                let mut addr = where_addr;
                while bitmap != 0 {
                    if (bitmap & 1) != 0 {
                        let cur = mem.read_u64(uc, addr)?;
                        mem.write_u64(uc, addr, cur.wrapping_add(base_addr))?;
                        applied += 1;
                    }
                    bitmap >>= 1;
                    addr = addr.wrapping_add(8);
                }
                where_addr = where_addr.wrapping_add(63 * 8);
            }
        }
    }
    Ok(applied)
}

/// 从 `PT_DYNAMIC` 中提取 `DT_INIT` 与 `DT_INIT_ARRAY` 构造器函数地址列表
/// 注意：必须在完成重定位之后调用，因为 `.init_array` 内的指针通常依赖 `R_AARCH64_RELATIVE` 回填
pub(crate) fn extract_init_array<B: CpuBackend + ?Sized>(
    uc: &B,
    mem: &MemoryManager,
    elf: &Elf<'_>,
    base_addr: u64,
) -> EmuResult<Vec<u64>> {
    let mut funcs = Vec::new();
    let Some(dynamic) = &elf.dynamic else {
        return Ok(funcs);
    };

    // 注意：goblin 的 `dynamic.info` 会将部分指针字段做 `vm_to_offset` 转换为文件偏移，
    // 在多段 PT_LOAD（p_vaddr != p_offset）的真实 Android `.so` 上会导致地址错位！
    // 因此直接遍历原始 `dynamic.dyns` 读取未转换的虚拟地址（DT_INIT / DT_INIT_ARRAY / DT_INIT_ARRAYSZ）。
    let mut init_vaddr: u64 = 0;
    let mut init_array_vaddr: u64 = 0;
    let mut init_array_sz: u64 = 0;

    for dyn_entry in &dynamic.dyns {
        match dyn_entry.d_tag {
            goblin::elf::dynamic::DT_INIT => init_vaddr = dyn_entry.d_val,
            goblin::elf::dynamic::DT_INIT_ARRAY => init_array_vaddr = dyn_entry.d_val,
            goblin::elf::dynamic::DT_INIT_ARRAYSZ => init_array_sz = dyn_entry.d_val,
            _ => {}
        }
    }

    if init_vaddr != 0 {
        funcs.push(base_addr + init_vaddr);
    }
    if init_array_vaddr != 0 && init_array_sz > 0 {
        let array_addr = base_addr + init_array_vaddr;
        let count = init_array_sz / 8;
        for i in 0..count {
            let fn_ptr = mem.read_u64(uc, array_addr + i * 8)?;
            // 按 ELF 规范跳过 0 和 -1 (0xFFFF_FFFF_FFFF_FFFF) 哨兵值
            if fn_ptr != 0 && fn_ptr != u64::MAX {
                funcs.push(fn_ptr);
            }
        }
    }

    Ok(funcs)
}

/// 将 ELF ProgramHeader 的 PF_R/PF_W/PF_X 权限位转换为 Unicorn Prot
#[inline]
pub(crate) fn elf_flags_to_prot(flags: u32) -> Prot {
    let mut prot = Prot::NONE;
    if flags & PF_R != 0 {
        prot |= Prot::READ;
    }
    if flags & PF_W != 0 {
        prot |= Prot::WRITE;
    }
    if flags & PF_X != 0 {
        prot |= Prot::EXEC;
    }
    prot
}

#[cfg(test)]
mod tests {
    use super::*;
    use goblin::elf::dynamic::{DT_HASH, DT_NEEDED, DT_STRSZ, DT_STRTAB, DT_SYMENT, DT_SYMTAB};
    use goblin::elf::program_header::PT_DYNAMIC;
    use goblin::elf::section_header::SHT_NOBITS;

    fn put_u16(buf: &mut [u8], off: usize, v: u16) {
        buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
    }
    fn put_u32(buf: &mut [u8], off: usize, v: u32) {
        buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }
    fn put_u64(buf: &mut [u8], off: usize, v: u64) {
        buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
    }

    /// 构造一个带高虚拟地址段（p_vaddr > bytes.len()）、`.dynstr`、`.dynsym`、`.dynamic` 与可选 `.shstrtab` 的最小 AArch64 ELF64
    fn build_synthetic_elf(include_real_shstrtab: bool) -> Vec<u8> {
        let mut buf = vec![0u8; 0x1000];
        // ELF64 Header (0x00..0x40)
        buf[0..4].copy_from_slice(b"\x7fELF");
        buf[4] = 2; // ELFCLASS64
        buf[5] = 1; // ELFDATA2LSB
        buf[6] = 1; // EV_CURRENT
        put_u16(&mut buf, 0x10, 3); // ET_DYN
        put_u16(&mut buf, 0x12, EM_AARCH64);
        put_u32(&mut buf, 0x14, 1);
        put_u64(&mut buf, 0x20, 0x40); // e_phoff
        put_u16(&mut buf, 0x34, ELF64_EHDR_SIZE as u16);
        put_u16(&mut buf, 0x36, ELF64_PHDR_SIZE as u16);
        put_u16(&mut buf, 0x38, 3); // 2x PT_LOAD + 1x PT_DYNAMIC
        put_u16(&mut buf, 0x3a, ELF64_SHDR_SIZE as u16);

        // 放一段非 UTF-8 字节，确保若把整文件当字符串表会稳定触发 goblin invalid utf8
        buf[0x1f0..0x1f8].copy_from_slice(&[0xff, 0xfe, 0x80, 0xc0, 0xff, 0xfe, 0x80, 0xc0]);

        // PT_LOAD[0]: off=0x000, vaddr=0x000, filesz=0x500, memsz=0x500 (PF_R | PF_X)
        let ph0 = 0x40;
        put_u32(&mut buf, ph0, PT_LOAD);
        put_u32(&mut buf, ph0 + 4, PF_R | PF_X);
        put_u64(&mut buf, ph0 + 8, 0);
        put_u64(&mut buf, ph0 + 0x10, 0);
        put_u64(&mut buf, ph0 + 0x18, 0);
        put_u64(&mut buf, ph0 + 0x20, 0x500);
        put_u64(&mut buf, ph0 + 0x28, 0x500);
        put_u64(&mut buf, ph0 + 0x30, 0x1000);

        // PT_LOAD[1]: off=0x500, vaddr=0x10500 (> bytes.len()!), filesz=0x300, memsz=0x300 (PF_R | PF_W)
        let ph1 = ph0 + ELF64_PHDR_SIZE;
        put_u32(&mut buf, ph1, PT_LOAD);
        put_u32(&mut buf, ph1 + 4, PF_R | PF_W);
        put_u64(&mut buf, ph1 + 8, 0x500);
        put_u64(&mut buf, ph1 + 0x10, 0x1_0500);
        put_u64(&mut buf, ph1 + 0x18, 0x1_0500);
        put_u64(&mut buf, ph1 + 0x20, 0x300);
        put_u64(&mut buf, ph1 + 0x28, 0x300);
        put_u64(&mut buf, ph1 + 0x30, 0x1000);

        // .dynsym 放在 PT_LOAD[1] 内 off=0x500 -> vaddr=0x10500（位于 .dynstr 之前，供 goblin 无 DT_HASH 时推断符号数）
        let dynsym_off = 0x500usize;
        let dynsym_vaddr = 0x1_0500u64;
        // sym[1] ("foo_sym", st_value=0x200)
        put_u32(&mut buf, dynsym_off + 24, 9); // st_name = "foo_sym"
        buf[dynsym_off + 24 + 4] = 0x12; // STB_GLOBAL | STT_FUNC
        put_u16(&mut buf, dynsym_off + 24 + 6, 1);
        put_u64(&mut buf, dynsym_off + 24 + 8, 0x200);
        put_u64(&mut buf, dynsym_off + 24 + 16, 4);

        // .dynstr 放在 PT_LOAD[1] 内 off=0x540 -> vaddr=0x10540 (> bytes.len()!)
        let dynstr_off = 0x540usize;
        let dynstr_vaddr = 0x1_0540u64;
        let dynstr_bytes = b"\0libc.so\0foo_sym\0";
        buf[dynstr_off..dynstr_off + dynstr_bytes.len()].copy_from_slice(dynstr_bytes);

        // SysV DT_HASH (nbucket=1, nchain=2) 放在 PT_LOAD[1] 内 off=0x580 -> vaddr=0x10580
        let hash_off = 0x580usize;
        let hash_vaddr = 0x1_0580u64;
        put_u32(&mut buf, hash_off, 1); // nbucket
        put_u32(&mut buf, hash_off + 4, 2); // nchain (2 syms: undef + foo_sym)

        // 真实 dynamic 表放在 PT_LOAD[1] 内 off=0x600 -> vaddr=0x10600 (7 * 16 = 0x70 字节)
        let real_dyn_off = 0x600usize;
        let real_dyn_vaddr = 0x1_0600u64;
        let entries: [(u64, u64); 7] = [
            (DT_NEEDED, 1), // "libc.so"
            (DT_HASH, hash_vaddr),
            (DT_STRTAB, dynstr_vaddr),
            (DT_SYMTAB, dynsym_vaddr),
            (DT_STRSZ, dynstr_bytes.len() as u64),
            (DT_SYMENT, 24),
            (0, 0),
        ];
        for (i, (t, v)) in entries.iter().enumerate() {
            put_u64(&mut buf, real_dyn_off + i * 16, *t);
            put_u64(&mut buf, real_dyn_off + i * 16 + 8, *v);
        }

        // PT_DYNAMIC 默认指向真实 dynamic 表
        let ph2 = ph1 + ELF64_PHDR_SIZE;
        put_u32(&mut buf, ph2, PT_DYNAMIC);
        put_u32(&mut buf, ph2 + 4, PF_R | PF_W);
        put_u64(&mut buf, ph2 + 8, real_dyn_off as u64);
        put_u64(&mut buf, ph2 + 0x10, real_dyn_vaddr);
        put_u64(&mut buf, ph2 + 0x18, real_dyn_vaddr);
        put_u64(&mut buf, ph2 + 0x20, 0x70);
        put_u64(&mut buf, ph2 + 0x28, 0x70);
        put_u64(&mut buf, ph2 + 0x30, 8);

        // 可选真实 .shstrtab 放在 off=0x800
        let shstr_off = 0x800usize;
        let shstr_bytes = b"\0.dynstr\0.dynamic\0.shstrtab\0";
        if include_real_shstrtab {
            buf[shstr_off..shstr_off + shstr_bytes.len()].copy_from_slice(shstr_bytes);
        }

        // Section Header Table 放在 off=0x900
        let shoff = 0x900usize;
        let shnum: u16 = if include_real_shstrtab { 5 } else { 4 };
        put_u64(&mut buf, 0x28, shoff as u64);
        put_u16(&mut buf, 0x3c, shnum);
        put_u16(&mut buf, 0x3e, if include_real_shstrtab { 4 } else { 0 });

        // sh[1]: SHT_NOBITS 覆盖整文件（模拟 dump 工具伪造节）
        let sh1 = shoff + ELF64_SHDR_SIZE;
        let total_len = buf.len() as u64;
        put_u32(&mut buf, sh1 + 4, SHT_NOBITS);
        put_u64(&mut buf, sh1 + 0x18, 0);
        put_u64(&mut buf, sh1 + 0x20, total_len);

        // sh[2]: .dynstr (SHT_STRTAB, 被 sh[3].sh_link 引用)
        let sh2 = shoff + 2 * ELF64_SHDR_SIZE;
        put_u32(&mut buf, sh2, 1); // ".dynstr"
        put_u32(&mut buf, sh2 + 4, SHT_STRTAB);
        put_u64(&mut buf, sh2 + 0x10, dynstr_vaddr);
        put_u64(&mut buf, sh2 + 0x18, dynstr_off as u64);
        put_u64(&mut buf, sh2 + 0x20, dynstr_bytes.len() as u64);

        // sh[3]: .dynamic (SHT_DYNAMIC, sh_link = 2)
        let sh3 = shoff + 3 * ELF64_SHDR_SIZE;
        put_u32(&mut buf, sh3, 9); // ".dynamic"
        put_u32(&mut buf, sh3 + 4, SHT_DYNAMIC);
        put_u64(&mut buf, sh3 + 0x10, real_dyn_vaddr);
        put_u64(&mut buf, sh3 + 0x18, real_dyn_off as u64);
        put_u64(&mut buf, sh3 + 0x20, 0x70);
        put_u32(&mut buf, sh3 + 0x28, 2); // sh_link -> .dynstr

        if include_real_shstrtab {
            let sh4 = shoff + 4 * ELF64_SHDR_SIZE;
            put_u32(&mut buf, sh4, 18); // ".shstrtab"
            put_u32(&mut buf, sh4 + 4, SHT_STRTAB);
            put_u64(&mut buf, sh4 + 0x18, shstr_off as u64);
            put_u64(&mut buf, sh4 + 0x20, shstr_bytes.len() as u64);
        }

        buf
    }

    #[test]
    fn test_prepare_elf_bytes_clean_high_vaddr_is_zero_copy() {
        let valid = build_synthetic_elf(true);
        let prepared = prepare_elf_bytes(&valid);
        assert!(
            matches!(prepared, Cow::Borrowed(_)),
            "合法 ELF（含 p_vaddr > bytes.len() 的 DT_STRTAB/DT_SYMTAB）应走 Cow::Borrowed 零拷贝"
        );
        let elf = Elf::parse(&prepared).expect("clean synthetic ELF should parse");
        assert_eq!(elf.libraries, vec!["libc.so"]);
    }

    #[test]
    fn test_repair_shstrndx_nobits_prefers_real_shstrtab_and_never_hijacks_dynstr() {
        // Case A: 无真实 .shstrtab，仅存在被 sh_link 引用的 .dynstr -> 应置 0 (SHN_UNDEF)，绝不错绑 .dynstr
        let mut elf_no_shstr = build_synthetic_elf(false);
        put_u16(&mut elf_no_shstr, 0x3e, 1); // 指向 sh[1] (SHT_NOBITS 覆盖整文件)
        assert!(Elf::parse(&elf_no_shstr).is_err());
        let prepared = prepare_elf_bytes(&elf_no_shstr);
        assert!(matches!(prepared, Cow::Owned(_)));
        assert_eq!(read_u16_le(&prepared, 0x3e), Some(0));
        let parsed = Elf::parse(&prepared).expect("repaired ELF should parse");
        assert_eq!(parsed.libraries, vec!["libc.so"]);

        // Case B: 存在真实 .shstrtab (sh[4]) 但 e_shstrndx 被改坏为 1 -> 应恢复到 sh[4] 而非 sh[2] (.dynstr)
        let mut elf_with_shstr = build_synthetic_elf(true);
        put_u16(&mut elf_with_shstr, 0x3e, 1);
        let prepared2 = prepare_elf_bytes(&elf_with_shstr);
        assert_eq!(read_u16_le(&prepared2, 0x3e), Some(4));
        let parsed2 = Elf::parse(&prepared2).expect("repaired ELF with real shstrtab should parse");
        assert_eq!(parsed2.header.e_shstrndx, 4);

        // Case C: 越界 e_shstrndx >= e_shnum -> 不得越界读任意文件数据，应安全修复
        let mut elf_oob = build_synthetic_elf(false);
        put_u16(&mut elf_oob, 0x3e, 99);
        let prepared3 = prepare_elf_bytes(&elf_oob);
        assert_eq!(read_u16_le(&prepared3, 0x3e), Some(0));

        // Case D: 合法 SHN_XINDEX (0xFFFF) + sh[0].sh_link = 4 -> 保持零拷贝不动
        let mut elf_xindex = build_synthetic_elf(true);
        put_u16(&mut elf_xindex, 0x3e, SHN_XINDEX);
        put_u32(&mut elf_xindex, 0x900 + 0x28, 4);
        assert!(matches!(prepare_elf_bytes(&elf_xindex), Cow::Borrowed(_)));
    }

    #[test]
    fn test_repair_truncated_dynamic_and_drop_corrupt_section_table() {
        let mut buf = build_synthetic_elf(false);
        // 在文件尾 0xd00 放一份仅含 DT_NEEDED + DT_NULL 的残缺 dynamic 副本（同时把 p_filesz 截短到 0x20）
        let fake_dyn_off = 0xd00usize;
        put_u64(&mut buf, fake_dyn_off, DT_NEEDED);
        put_u64(&mut buf, fake_dyn_off + 8, 1);
        put_u64(&mut buf, fake_dyn_off + 16, 0);
        put_u64(&mut buf, fake_dyn_off + 24, 0);

        let ph2 = 0x40 + 2 * ELF64_PHDR_SIZE;
        put_u64(&mut buf, ph2 + 8, fake_dyn_off as u64); // 篡改 PT_DYNAMIC.p_offset
        put_u64(&mut buf, ph2 + 0x20, 0x20); // 同时截短 PT_DYNAMIC.p_filesz 与 p_memsz
        put_u64(&mut buf, ph2 + 0x28, 0x20);
        let sh3 = 0x900 + 3 * ELF64_SHDR_SIZE;
        put_u64(&mut buf, sh3 + 0x18, fake_dyn_off as u64);
        put_u64(&mut buf, sh3 + 0x20, 0x20);

        // 同时把 e_shstrndx 改为 NOBITS 节 1
        put_u16(&mut buf, 0x3e, 1);

        let prepared = prepare_elf_bytes(&buf);
        assert_eq!(read_u64_le(&prepared, ph2 + 8), Some(0x600));
        assert_eq!(read_u64_le(&prepared, ph2 + 0x20), Some(0x70));
        assert_eq!(read_u64_le(&prepared, ph2 + 0x28), Some(0x70));
        assert_eq!(read_u64_le(&prepared, sh3 + 0x18), Some(0x600));
        assert_eq!(read_u64_le(&prepared, sh3 + 0x20), Some(0x70));
        let elf = Elf::parse(&prepared).expect("repaired dynamic ELF should parse");
        assert_eq!(elf.libraries, vec!["libc.so"]);
        assert!(elf.dynsyms.len() >= 2);

        // 节头表越界时清空 e_shoff/e_shnum/e_shstrndx
        let mut corrupt_sh = build_synthetic_elf(false);
        put_u64(&mut corrupt_sh, 0x28, 0xffff_ff00);
        assert!(repair_elf_metadata(&mut corrupt_sh));
        assert_eq!(read_u64_le(&corrupt_sh, 0x28), Some(0));
        assert_eq!(read_u16_le(&corrupt_sh, 0x3c), Some(0));
        assert_eq!(read_u16_le(&corrupt_sh, 0x3e), Some(0));

        // e_shnum == 0 但 e_shoff != 0 且指向越界/空 shdr[0]：必须丢弃节表，避免 goblin 报 BadOffset
        let mut stale_shoff = build_synthetic_elf(false);
        put_u16(&mut stale_shoff, 0x3c, 0);
        put_u16(&mut stale_shoff, 0x3e, 0);
        put_u64(&mut stale_shoff, 0x28, 0xffff_ff00);
        let prepared_stale = prepare_elf_bytes(&stale_shoff);
        assert_eq!(read_u64_le(&prepared_stale, 0x28), Some(0));
        Elf::parse(&prepared_stale).expect("dropped stale e_shoff should parse");

        // shdr[0] 非零且包含非 UTF-8 数据时，即使 e_shstrndx 为 99/0/1 也绝不可改写为 0 引发 goblin 失败，而应丢弃节表
        for bad_idx in [0u16, 1, 99] {
            let mut bad_sh0 = build_synthetic_elf(false);
            let sh0 = 0x900usize;
            put_u32(&mut bad_sh0, sh0 + 4, SHT_NOBITS);
            put_u64(&mut bad_sh0, sh0 + 0x18, 0);
            let total_len = bad_sh0.len() as u64;
            put_u64(&mut bad_sh0, sh0 + 0x20, total_len);
            put_u16(&mut bad_sh0, 0x3e, bad_idx);
            let prep = prepare_elf_bytes(&bad_sh0);
            assert_eq!(read_u64_le(&prep, 0x28), Some(0), "bad_idx={bad_idx}");
            Elf::parse(&prep).expect("unsafe shdr[0] should drop section table and parse");
        }

        // sh_addr + sh_size 溢出（goblin check_size_with_opts 会报错）：必须触发修复
        let mut overflow_shstr = build_synthetic_elf(true);
        let sh4 = 0x900 + 4 * ELF64_SHDR_SIZE;
        put_u64(&mut overflow_shstr, sh4 + 0x10, u64::MAX);
        let prep_ovf = prepare_elf_bytes(&overflow_shstr);
        assert_eq!(read_u16_le(&prep_ovf, 0x3e), Some(0));
        Elf::parse(&prep_ovf).expect("overflowing sh_addr strtab should be repaired");
    }

    #[test]
    fn test_real_dumped_samples_parse_and_preserve_guest_ehdr() {
        for sample in ["samples/libDexHelper.so", "samples/libxxsdk.so"] {
            if !Path::new(sample).exists() {
                continue;
            }
            let raw = fs::read(sample).expect("read sample");
            let prepared = prepare_elf_bytes(&raw);
            assert!(
                matches!(prepared, Cow::Owned(_)),
                "{sample} 应触发元数据修复"
            );
            // 不得把 .dynstr (sh[2]) 错绑成 e_shstrndx
            assert_eq!(
                read_u16_le(&prepared, 0x3e),
                Some(0),
                "{sample} 无真实 .shstrtab，应将 e_shstrndx 置 0 而非错绑 .dynstr"
            );
            let elf = Elf::parse(&prepared).expect("repaired sample ELF should parse");
            assert!(elf.dynamic.is_some());
            assert!(!elf.dynsyms.is_empty());
            assert!(!elf.libraries.is_empty());

            // 验证映射进 Guest 内存的 ELF Header 与 Program Header 表保持原始磁盘字节未被修改
            let mut emu = crate::emulator::AndroidEmulator::builder().build().unwrap();
            let loaded = emu
                .load_library_with_init(sample, false)
                .expect("load sample");
            let header_and_phdrs = ELF64_EHDR_SIZE + usize::from(loaded.phnum) * ELF64_PHDR_SIZE;
            let guest_hdr = emu
                .uc()
                .mem_read_as_vec(loaded.base_addr, header_and_phdrs)
                .unwrap();
            assert_eq!(
                guest_hdr.as_slice(),
                &raw[..header_and_phdrs],
                "{sample} 映射进 Guest 内存的 ELF Header + PHDR 表必须与原始文件字节 100% 一致"
            );
        }

        // 验证 SymbolResolver 在合成/截断节表样本上能按 PT_LOAD PF_X 回退恢复 STT_NOTYPE 可执行符号
        if Path::new("samples/libDexHelper.so").exists() {
            let raw = fs::read("samples/libDexHelper.so").unwrap();
            let prep = prepare_elf_bytes(&raw);
            let elf = Elf::parse(&prep).unwrap();
            let notype_exec = elf
                .dynsyms
                .iter()
                .find(|s| {
                    s.st_type() == 0
                        && s.st_value != 0
                        && elf
                            .dynstrtab
                            .get_at(s.st_name)
                            .is_some_and(|n| n.starts_with("fault_arm64") || n.starts_with("nop_arm64"))
                })
                .expect("expected STT_NOTYPE exec symbol in libDexHelper.so");
            let sym_name = elf.dynstrtab.get_at(notype_exec.st_name).unwrap();
            let mut resolver = crate::tracer::SymbolResolver::default();
            let count = resolver
                .load_elf(Path::new("samples/libDexHelper.so"), Some(0x4000_0000))
                .expect("SymbolResolver load libDexHelper.so");
            assert!(count >= 800);
            let resolved = resolver
                .resolve_symbol(0x4000_0000 + notype_exec.st_value)
                .unwrap_or_default();
            assert!(
                resolved.contains(sym_name),
                "PF_X 回退应成功解析 STT_NOTYPE 符号 `{sym_name}`，实际={resolved}"
            );
        }
    }
}
