//! What the kernel and the dynamic linker write into a new process: the initial stack with its
//! arguments, environment and auxiliary vector, and the linker's list of loaded libraries.
//!
//! An app process is a fork of Zygote, so all of this is Zygote's: its environment, its executable
//! `app_process64`, and the ids and `AT_SECURE` of a service `init` started as root.

use unicorn_engine::unicorn_const::Prot;

use crate::backend::CpuBackend;
use crate::error::EmuResult;
use crate::loader::layout;
use crate::loader::sys_stubs;
use crate::loader::trampoline::{DlModuleEntry, TrampolineTable};
use crate::memory::{align_down, MemoryManager, PAGE_SIZE};
use crate::os::VirtualFs;

const EXECUTABLE: &str = "/system/bin/app_process64";
const PLATFORM: &str = "aarch64";

/// Zygote's command line. The process name replaces it in place, see [`write_initial_stack`].
const ARGUMENTS: &[&str] = &[
    EXECUTABLE,
    "-Xzygote",
    "/system/bin",
    "--zygote",
    "--start-system-server",
    "--socket-name=zygote",
];

/// The environment of an app process, `NAME=value`, when the host gives none: what `init` exports to
/// Zygote.
pub fn initial_env() -> &'static [&'static str] {
    &[
        "PATH=/product/bin:/apex/com.android.runtime/bin:/apex/com.android.art/bin:/system_ext/bin:/system/bin:/system/xbin:/odm/bin:/vendor/bin:/vendor/xbin",
        "ANDROID_BOOTLOGO=1",
        "ANDROID_ROOT=/system",
        "ANDROID_ASSETS=/system/app",
        "ANDROID_DATA=/data",
        "ANDROID_STORAGE=/storage",
        "ANDROID_ART_ROOT=/apex/com.android.art",
        "ANDROID_I18N_ROOT=/apex/com.android.i18n",
        "ANDROID_TZDATA_ROOT=/apex/com.android.tzdata",
        "EXTERNAL_STORAGE=/sdcard",
        "ASEC_MOUNTPOINT=/mnt/asec",
    ]
}

/// Library directory of an installed app, when the host does not say where it is: names as the
/// package installer makes them, `~~<random>==/<package>-<random>==`, but always the same ones.
pub fn default_native_library_dir(package: &str) -> String {
    const DIGITS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let random = |salt: u64| {
        let mut h = 0xcbf2_9ce4_8422_2325u64 ^ salt;
        let mut text = String::new();
        for i in 0..22u8 {
            for b in package.bytes().chain([i]) {
                h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
            }
            // The 22nd digit of 16 bytes carries two bits.
            let digit = if i == 21 { (h >> 40) & 0x30 } else { (h >> 40) & 0x3f };
            text.push(char::from(DIGITS[digit as usize]));
        }
        text + "=="
    };
    format!("/data/app/~~{}/{package}-{}/lib/arm64", random(1), random(2))
}

/// Where the parts of the initial stack lie, from the top down as the kernel puts them.
#[derive(Debug, Clone, Copy)]
pub struct InitialStack {
    /// Address of `argc`, the stack pointer a new program starts with.
    pub sp: u64,
    pub argv: u64,
    pub envp: u64,
    pub auxv: u64,
    /// The argument strings, one block (`/proc/self/cmdline` reads it).
    pub arguments: (u64, u64),
    /// The environment strings (`/proc/self/environ`).
    pub environment: (u64, u64),
    execfn: u64,
    platform: u64,
    random: u64,
}

/// Number of auxiliary vector entries, with `AT_NULL`.
const AUXV_ENTRIES: u64 = 21;

/// Bytes from the end of the stack to the first function the host calls: room for the initial stack
/// and the frames of Zygote and ART.
const FIRST_FRAME: u64 = 0x8000;
const MAX_ENVIRONMENT: u64 = 0x5000;

/// `env`, as `NAME=value`, starts out on the stack.
pub fn initial_stack(env: &[String]) -> InitialStack {
    let block = |strings: &[&str]| strings.iter().map(|s| s.len() as u64 + 1).sum::<u64>();
    let env_size = env.iter().map(|s| s.len() as u64 + 1).sum::<u64>();
    debug_assert!(env_size + env.len() as u64 * 8 < MAX_ENVIRONMENT);
    let top = layout::STACK_BASE + layout::STACK_SIZE - 8;
    let execfn = top - (EXECUTABLE.len() as u64 + 1);
    let environment = execfn - env_size;
    let arguments = environment - block(ARGUMENTS);
    // The kernel leaves a random gap here.
    let platform = align_down(arguments, 16) - 0x9b0 - (PLATFORM.len() as u64 + 1);
    let random = platform - 16;
    let words = 1 + ARGUMENTS.len() as u64 + 1 + env.len() as u64 + 1 + AUXV_ENTRIES * 2;
    let sp = align_down(random - words * 8, 16);
    let argv = sp + 8;
    let envp = argv + (ARGUMENTS.len() as u64 + 1) * 8;
    InitialStack {
        sp,
        argv,
        envp,
        auxv: envp + (env.len() as u64 + 1) * 8,
        arguments: (arguments, environment),
        environment: (environment, execfn),
        execfn,
        platform,
        random,
    }
}

/// Stack pointer for the first function the host calls.
pub fn first_frame() -> u64 {
    layout::STACK_BASE + layout::STACK_SIZE - FIRST_FRAME
}

/// The first variables of `env` that fit on the initial stack.
pub fn fitting_environment(mut env: Vec<String>) -> Vec<String> {
    let mut size = 8;
    let count = env.iter().take_while(|s| {
        size += s.len() as u64 + 9;
        size < MAX_ENVIRONMENT
    });
    env.truncate(count.count());
    env
}

/// The auxiliary vector in the kernel's order, without `AT_NULL`.
pub fn auxv(hwcap: u64, hwcap2: u64, stack: &InitialStack) -> Vec<(u64, u64)> {
    let program = sys_stubs::app_process();
    vec![
        (33, layout::VDSO_BASE), // AT_SYSINFO_EHDR
        (51, 4720),              // AT_MINSIGSTKSZ: a signal frame without SVE
        (16, hwcap),
        (6, PAGE_SIZE),
        (17, 100),
        (3, program.phdr()),
        (4, 56),
        (5, u64::from(program.phnum)),
        (7, layout::LINKER_BASE),
        (8, 0),
        (9, program.entry()),
        // Zygote is started by init: as root, and across an SELinux domain transition.
        (11, 0),
        (12, 0),
        (13, 0),
        (14, 0),
        (23, 1),
        (25, stack.random),
        (26, hwcap2),
        (31, stack.execfn),
        (15, stack.platform),
    ]
}

/// Writes arguments, environment and auxiliary vector where the kernel puts them. The argument strings are
/// overwritten with the process name, as Android does when an app process gets its name.
pub fn write_initial_stack<B: CpuBackend + ?Sized>(
    uc: &mut B,
    mem: &MemoryManager,
    vfs: &VirtualFs,
) -> EmuResult<()> {
    let (env, auxv) = (vfs.initial_environment(), vfs.auxv());
    let stack = initial_stack(&env);
    let mut words = vec![ARGUMENTS.len() as u64];
    let pointers = |lengths: &mut dyn Iterator<Item = usize>, mut at: u64, words: &mut Vec<u64>| {
        for len in lengths {
            words.push(at);
            at += len as u64 + 1;
        }
        words.push(0);
    };
    pointers(&mut ARGUMENTS.iter().map(|s| s.len()), stack.arguments.0, &mut words);
    pointers(&mut env.iter().map(String::len), stack.environment.0, &mut words);
    for &(kind, value) in auxv.iter().take(AUXV_ENTRIES as usize - 1) {
        words.extend([kind, value]);
    }
    words.extend([0, 0]);
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    mem.write(uc, stack.sp, &bytes)?;

    let room = (stack.arguments.1 - stack.arguments.0) as usize;
    let mut name = vfs.process_name().as_bytes().to_vec();
    name.truncate(room - 1);
    name.resize(room, 0);
    mem.write(uc, stack.arguments.0, &name)?;
    let mut at = stack.environment.0;
    for s in &env {
        mem.write_c_string(uc, at, s)?;
        at += s.len() as u64 + 1;
    }
    mem.write_c_string(uc, stack.execfn, EXECUTABLE)?;
    mem.write_c_string(uc, stack.platform, PLATFORM)?;
    // AT_RANDOM: fixed bytes, so that runs repeat.
    let random = 0x9e37_79b9_7f4a_7c15u128.wrapping_mul(0xd1b5_4a32_d192_ed03_94d0_49bb_1331_11eb);
    mem.write(uc, stack.random, &random.to_le_bytes())
}

// --- The linker's own memory: `[anon:linker_alloc]` ---

/// Offsets in it: how much is used, the `link_map` nodes, the `dl_phdr_info` array, strings.
const NODES: u64 = 0x40;
const NODE_SIZE: u64 = 64;
const INFOS: u64 = 0x1_0000;
const STRINGS: u64 = 0x2_0000;
const MAX_MODULES: usize = 1000;

/// Address of the `dl_phdr_info` array `dl_iterate_phdr` walks.
pub(crate) const PHDR_INFOS: u64 = layout::LINKER_ALLOC_BASE + INFOS;

pub(crate) fn map_linker_memory<B: CpuBackend + ?Sized>(
    uc: &mut B,
    mem: &mut MemoryManager,
) -> EmuResult<()> {
    let (start, size) = (layout::LINKER_ALLOC_BASE, layout::LINKER_ALLOC_SIZE);
    mem.map_labeled(uc, start, size, Prot::READ, "[anon:linker_alloc]", 0)?;
    mem.write_u64(uc, start, STRINGS)
}

/// Puts a C string into the linker's memory; `0` when that is full or not there.
pub(crate) fn linker_string<B: CpuBackend + ?Sized>(uc: &mut B, s: &str) -> u64 {
    let start = layout::LINKER_ALLOC_BASE;
    let at = crate::memory::read_guest_u64(uc, start);
    let end = at + s.len() as u64 + 1;
    if at < STRINGS || end > layout::LINKER_ALLOC_SIZE {
        return 0;
    }
    let bytes = [s.as_bytes(), &[0]].concat();
    let ok = uc.mem_write(start + at, &bytes).is_ok()
        && uc.mem_write(start, &((end + 7) & !7).to_le_bytes()).is_ok();
    if ok { start + at } else { 0 }
}

/// Address of `PT_DYNAMIC` of a loaded library, from its program headers in memory.
pub(crate) fn dynamic_section<B: CpuBackend + ?Sized>(uc: &B, m: &DlModuleEntry) -> u64 {
    if let Some(image) = sys_stubs::image_at(m.base_addr) {
        return image.dynamic;
    }
    let mut phdrs = vec![0u8; usize::from(m.phnum) * 56];
    if m.phdr_addr == 0 || uc.mem_read(m.phdr_addr, &mut phdrs).is_err() {
        return 0;
    }
    phdrs
        .chunks_exact(56)
        .find(|p| p[..4] == [2, 0, 0, 0])
        .map_or(0, |p| m.base_addr.wrapping_add(u64::from_le_bytes(p[16..24].try_into().unwrap())))
}

/// Brings `r_debug`, the `link_map` list and the array of `dl_iterate_phdr` in line with the loaded
/// libraries.
pub(crate) fn sync_link_map<B: CpuBackend + ?Sized>(
    uc: &mut B,
    table: &mut TrampolineTable,
) -> EmuResult<()> {
    if table.module_at(layout::LINKER_BASE).is_none() {
        return Ok(());
    }
    let count = table.modules().len().min(MAX_MODULES);
    let mut infos = Vec::with_capacity(count * 64);
    let mut nodes = Vec::with_capacity(count);
    for i in 0..count {
        let m = table.modules()[i].clone();
        let name = table.linker_name(uc, &table.module_path(&m));
        for word in [m.base_addr, name, m.phdr_addr, u64::from(m.phnum), count as u64, 0, 0, 0] {
            infos.extend_from_slice(&word.to_le_bytes());
        }
        // The linker does not tell debuggers about the vDSO.
        if m.base_addr != layout::VDSO_BASE {
            nodes.push([m.base_addr, name, dynamic_section(uc, &m)]);
        }
    }
    uc.mem_write(PHDR_INFOS, &infos)?;
    // The program comes first.
    if let Some(i) = nodes.iter().position(|n| n[0] == layout::APP_PROCESS_BASE) {
        nodes[..=i].rotate_right(1);
    }
    let node = |i: usize| layout::LINKER_ALLOC_BASE + NODES + i as u64 * NODE_SIZE;
    for (i, [base, name, dynamic]) in nodes.iter().enumerate() {
        let next = if i + 1 < nodes.len() { node(i + 1) } else { 0 };
        let previous = if i > 0 { node(i - 1) } else { 0 };
        let words = [*base, *name, *dynamic, next, previous];
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        uc.mem_write(node(i), &bytes)?;
    }
    // struct r_debug { int r_version; link_map *r_map; Addr r_brk; int r_state; Addr r_ldbase; }
    let r_brk = sys_stubs::linker_symbol("rtld_db_dlactivity");
    let words = [1, if nodes.is_empty() { 0 } else { node(0) }, r_brk, 0, 0];
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    uc.mem_write(sys_stubs::r_debug_address(), &bytes)
}

/// The exported symbol that covers `addr` in a loaded library: address of its name and its own
/// address, from the ELF tables in memory. `None` when the tables cannot be read.
pub(crate) fn symbol_at<B: CpuBackend + ?Sized>(
    uc: &B,
    m: &DlModuleEntry,
    addr: u64,
) -> Option<Option<(u64, u64)>> {
    const MAX_SYMBOLS: usize = 1 << 20;
    let word = |at: u64| -> Option<u32> {
        let mut b = [0u8; 4];
        uc.mem_read(at, &mut b).ok().map(|()| u32::from_le_bytes(b))
    };
    let (mut symtab, mut strtab, mut hash, mut gnu_hash) = (0, 0, 0, 0);
    let mut at = dynamic_section(uc, m);
    if at == 0 {
        return None;
    }
    loop {
        let mut entry = [0u8; 16];
        uc.mem_read(at, &mut entry).ok()?;
        let value = m.base_addr.wrapping_add(u64::from_le_bytes(entry[8..].try_into().unwrap()));
        match u64::from_le_bytes(entry[..8].try_into().unwrap()) {
            0 => break,
            4 => hash = value,
            5 => strtab = value,
            6 => symtab = value,
            0x6fff_fef5 => gnu_hash = value,
            _ => {}
        }
        at += 16;
    }
    let count = if hash != 0 {
        word(hash + 4)? as usize
    } else if gnu_hash != 0 {
        let (buckets, first) = (u64::from(word(gnu_hash)?), word(gnu_hash + 4)?);
        let table = gnu_hash + 16 + u64::from(word(gnu_hash + 8)?) * 8;
        let mut last = 0;
        for b in 0..buckets.min(MAX_SYMBOLS as u64) {
            last = last.max(word(table + b * 4)?);
        }
        if last < first {
            0
        } else {
            while word(table + buckets * 4 + u64::from(last - first) * 4)? & 1 == 0 {
                last += 1;
            }
            last as usize + 1
        }
    } else {
        return None;
    };
    let mut symbols = vec![0u8; count.min(MAX_SYMBOLS) * 24];
    uc.mem_read(symtab, &mut symbols).ok()?;
    let at = addr.wrapping_sub(m.base_addr);
    Some(symbols.chunks_exact(24).find_map(|s| {
        let name = u32::from_le_bytes(s[..4].try_into().unwrap());
        let section = u16::from_le_bytes(s[6..8].try_into().unwrap());
        let value = u64::from_le_bytes(s[8..16].try_into().unwrap());
        let size = u64::from_le_bytes(s[16..24].try_into().unwrap());
        let global = matches!(s[4] >> 4, 1 | 2);
        (global && section != 0 && at >= value && at - value < size)
            .then(|| (strtab + u64::from(name), m.base_addr + value))
    }))
}
