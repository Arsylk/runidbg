//! What the emulated SoC says about itself. `/proc/cpuinfo`, `/sys/devices/system/cpu`, the auxiliary
//! vector and the registers user space can read all take it from here, so that they agree.

use super::{DeviceProfile, VirtualFs};
use crate::backend::BackendKind;

/// One CPU core.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuCore {
    /// `MIDR_EL1`: implementer, variant, architecture, part and revision.
    pub midr: u32,
    /// `cpufreq/cpuinfo_max_freq`, in kHz.
    pub max_khz: u32,
}

/// The CPU of a [`DeviceProfile`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CpuSpec {
    /// In the order of `/proc/cpuinfo`.
    pub cores: Vec<CpuCore>,
    /// `CNTFRQ_EL0`. The kernel's `BogoMIPS` is twice this in MHz.
    pub counter_hz: u64,
    /// `AT_HWCAP`. The `Features` line of `/proc/cpuinfo` lists the same bits by name.
    pub hwcap: u64,
    /// `AT_HWCAP2`, likewise.
    pub hwcap2: u64,
}

/// Names of the `AT_HWCAP` bits, bit 0 first (Linux `arch/arm64/kernel/cpuinfo.c`, `hwcap_str`).
pub const HWCAP_NAMES: [&str; 32] = [
    "fp", "asimd", "evtstrm", "aes", "pmull", "sha1", "sha2", "crc32", "atomics", "fphp", "asimdhp",
    "cpuid", "asimdrdm", "jscvt", "fcma", "lrcpc", "dcpop", "sha3", "sm3", "sm4", "asimddp", "sha512",
    "sve", "asimdfhm", "dit", "uscat", "ilrcpc", "flagm", "ssbs", "sb", "paca", "pacg",
];

/// Names of the `AT_HWCAP2` bits, bit 0 first. `/proc/cpuinfo` prints them after the first set.
pub const HWCAP2_NAMES: [&str; 23] = [
    "dcpodp", "sve2", "sveaes", "svepmull", "svebitperm", "svesha3", "svesm4", "flagm2", "frint",
    "svei8mm", "svef32mm", "svef64mm", "svebf16", "i8mm", "bf16", "dgh", "rng", "bti", "mte", "ecv",
    "afp", "rpres", "mte3",
];

/// The bits of `table` that the space-separated `names` stand for.
fn bits(table: &[&str], names: &str) -> u64 {
    names.split_whitespace().fold(0, |acc, name| {
        let bit = table.iter().position(|n| *n == name);
        debug_assert!(bit.is_some(), "unknown CPU feature {name}");
        acc | bit.map_or(0, |b| 1 << b)
    })
}

/// `(AT_HWCAP, AT_HWCAP2)` bits whose instructions `backend` runs.
///
/// Unicorn's `max` CPU model lacks SVE, DIT, unaligned atomics (`uscat`), i8mm and bf16. Pointer
/// authentication and BTI decode there, but as instructions without effect, so they are not
/// advertised either. Dynarmic has none of the 8.1 to 8.4 integer extensions. KVM and
/// Hypervisor.framework run on the host's CPU.
fn executable(backend: BackendKind) -> (u64, u64) {
    let (caps, caps2) = match backend {
        BackendKind::Dynarmic => (
            "fp asimd evtstrm aes pmull sha1 sha2 crc32 cpuid dcpop sha3 sm3 sm4 asimddp sha512",
            "",
        ),
        _ => (
            "fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp cpuid asimdrdm jscvt \
             fcma lrcpc dcpop sha3 sm3 sm4 asimddp sha512 asimdfhm ilrcpc flagm sb",
            "dcpodp flagm2 frint",
        ),
    };
    (bits(&HWCAP_NAMES, caps), bits(&HWCAP2_NAMES, caps2))
}

const fn core(midr: u32, max_khz: u32) -> CpuCore {
    CpuCore { midr, max_khz }
}

impl DeviceProfile {
    /// Frequency of the generic timer.
    pub fn counter_hz(&self) -> u64 {
        match self.soc_platform.as_str() {
            "zuma" => 24_576_000,
            _ => 19_200_000,
        }
    }

    /// The CPU of this device, with the features Unicorn runs.
    pub fn cpu_spec(&self) -> CpuSpec {
        self.cpu_spec_on(BackendKind::Unicorn)
    }

    /// The CPU of this device, with the features `backend` runs.
    pub fn cpu_spec_on(&self, backend: BackendKind) -> CpuSpec {
        const V8_2: &str = "fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp cpuid \
                            asimdrdm lrcpc dcpop asimddp";
        const V9_0: &str = "fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp cpuid \
                            asimdrdm jscvt fcma lrcpc dcpop sha3 sm3 sm4 asimddp sha512 sve asimdfhm \
                            dit uscat ilrcpc flagm sb paca pacg";
        const V9_0_CAP2: &str = "dcpodp sve2 sveaes svepmull svebitperm svesha3 svesm4 flagm2 frint \
                                 svei8mm svebf16 i8mm bti";
        let (mut cores, caps, caps2) = match self.soc_platform.as_str() {
            // Tensor G3: 4x Cortex-A510, 4x A715, 1x X3. Read from a Pixel 8.
            "zuma" => {
                let mut c = vec![core(0x411f_d461, 1_704_000); 4];
                c.extend([core(0x411f_d4d0, 2_367_000); 4]);
                c.push(core(0x411f_d4e0, 2_914_000));
                (c, V9_0, V9_0_CAP2)
            }
            // Snapdragon 765G: 6x Kryo 475 Silver, 1x Gold, 1x Prime.
            "lito" => {
                let mut c = vec![core(0x51df_805e, 1_804_800); 6];
                c.extend([core(0x51df_804e, 2_208_000), core(0x51df_804e, 2_400_000)]);
                (c, V8_2, "")
            }
            // Snapdragon 8 Gen 3: 2x Cortex-A520, 3x A720, 2x A720, 1x X4. The one Samsung uses
            // clocks the X4 higher.
            "pineapple" => {
                let prime = if self.brand == "samsung" { 3_398_400 } else { 3_302_400 };
                let mut c = vec![core(0x410f_d801, 2_265_600); 2];
                c.extend([core(0x410f_d811, 3_148_800); 3]);
                c.extend([core(0x410f_d811, 2_956_800); 2]);
                c.push(core(0x410f_d821, prime));
                (c, V9_0, V9_0_CAP2)
            }
            // Some other SoC: every core is the one the profile names.
            _ => {
                let hex = |s: &str| u32::from_str_radix(s.trim_start_matches("0x"), 16).unwrap_or(0);
                let midr =
                    hex(&self.cpu_implementer) << 24 | 0x001f_0000 | hex(&self.cpu_part) << 4;
                (vec![core(midr, 2_400_000)], V8_2, "")
            }
        };
        let little = cores[0];
        cores.resize(self.cpu_cores.max(1) as usize, little);
        let (run, run2) = executable(backend);
        CpuSpec {
            cores,
            counter_hz: self.counter_hz(),
            hwcap: bits(&HWCAP_NAMES, caps) & run,
            hwcap2: bits(&HWCAP2_NAMES, caps2) & run2,
        }
    }
}

/// `op0`, `op1`, `CRn`, `CRm` and `op2` of a system register, packed as in the `MRS` instruction.
pub const fn sysreg(op0: u32, op1: u32, crn: u32, crm: u32, op2: u32) -> u32 {
    op0 << 14 | op1 << 11 | crn << 7 | crm << 3 | op2
}

/// The system register an `MRS Xt, <reg>` reads, and `t`.
pub const fn decode_mrs(insn: u32) -> Option<(u32, u32)> {
    if insn & 0xfff0_0000 == 0xd530_0000 {
        Some((insn >> 5 & 0xffff, insn & 31))
    } else {
        None
    }
}

pub const CNTFRQ_EL0: u32 = sysreg(3, 3, 14, 0, 0);
pub const CNTPCT_EL0: u32 = sysreg(3, 3, 14, 0, 1);
pub const CNTVCT_EL0: u32 = sysreg(3, 3, 14, 0, 2);

impl VirtualFs {
    /// What `MRS` reads from a register that shows the clock or the identity of the CPU; `None` for
    /// all others, which the backend has itself.
    pub fn read_sysreg(&mut self, reg: u32) -> Option<u64> {
        let hz = self.device_profile().counter_hz();
        match reg {
            CNTFRQ_EL0 => Some(hz),
            CNTPCT_EL0 | CNTVCT_EL0 => {
                // The counter runs since boot, also in suspend, like CLOCK_BOOTTIME.
                let ns = self.current_clock_ns_for_id(7).unwrap_or(0);
                Some((u128::from(ns) * u128::from(hz) / 1_000_000_000) as u64)
            }
            _ if reg >> 7 == sysreg(3, 0, 0, 0, 0) >> 7 => {
                self.cpu_spec().id_register(reg, self.current_cpu() as usize)
            }
            _ => None,
        }
    }
}

impl CpuSpec {
    /// The names of `hwcap` and `hwcap2`, in the order of the `Features` line of `/proc/cpuinfo`.
    pub fn features(&self) -> Vec<&'static str> {
        let named = |table: &'static [&'static str], caps: u64| {
            table.iter().enumerate().filter(move |(i, _)| caps >> i & 1 != 0).map(|(_, n)| *n)
        };
        named(&HWCAP_NAMES, self.hwcap).chain(named(&HWCAP2_NAMES, self.hwcap2)).collect()
    }

    /// What an app reads from an identification register on core `cpu`.
    ///
    /// The kernel traps these reads: `MIDR_EL1` is the real one of the core, `MPIDR_EL1` and
    /// `REVIDR_EL1` are blanked, and the feature registers show only fields that have a hwcap
    /// (Linux `arch/arm64/kernel/cpufeature.c`, `emulate_sys_reg`).
    pub fn id_register(&self, reg: u32, cpu: usize) -> Option<u64> {
        // op0 = 3, op1 = 0, CRn = 0, CRm = 0 or 2..=7.
        if reg >> 7 != sysreg(3, 0, 0, 0, 0) >> 7 || reg >> 3 & 15 == 1 || reg >> 3 & 15 > 7 {
            return None;
        }
        let has = |name: &str| {
            let caps = |t: &[&str], v: u64| t.iter().position(|n| *n == name).map(|i| v >> i & 1);
            caps(&HWCAP_NAMES, self.hwcap).or(caps(&HWCAP2_NAMES, self.hwcap2)).unwrap_or(0)
        };
        Some(match (reg >> 3 & 15, reg & 7) {
            (0, 0) => u64::from(self.cores[cpu.min(self.cores.len() - 1)].midr),
            (0, 5) => 1 << 31,
            (0, 6) => 0,
            (0, _) => return None,
            // ID_AA64PFR0_EL1: EL0 and EL1 are 64-bit only.
            (4, 0) => {
                0x11 | has("fphp") << 16 | has("asimdhp") << 20 | has("sve") << 32 | has("dit") << 48
            }
            // ID_AA64PFR1_EL1
            (4, 1) => has("bti") | (has("ssbs") * 2) << 4,
            // ID_AA64DFR0_EL1
            (5, 0) => 6,
            // ID_AA64ISAR0_EL1
            (6, 0) => {
                (has("aes") + has("pmull")) << 4
                    | has("sha1") << 8
                    | (has("sha2") + has("sha512")) << 12
                    | has("crc32") << 16
                    | (has("atomics") * 2) << 20
                    | has("asimdrdm") << 28
                    | has("sha3") << 32
                    | has("sm3") << 36
                    | has("sm4") << 40
                    | has("asimddp") << 44
                    | has("asimdfhm") << 48
                    | (has("flagm") + has("flagm2")) << 52
                    | has("rng") << 60
            }
            // ID_AA64ISAR1_EL1
            (6, 1) => {
                (has("dcpop") + has("dcpodp"))
                    | has("jscvt") << 12
                    | has("fcma") << 16
                    | (has("lrcpc") + has("ilrcpc")) << 20
                    | has("frint") << 32
                    | has("sb") << 36
                    | has("bf16") << 44
                    | has("dgh") << 48
                    | has("i8mm") << 52
            }
            // ID_AA64MMFR0_EL1: the 4 KiB and 64 KiB granules read "not implemented".
            (7, 0) => 0xff00_0000,
            // ID_AA64MMFR2_EL1
            (7, 2) => has("uscat") << 32,
            _ => 0,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn features_hwcaps_and_id_registers_name_one_set() {
        let g3 = DeviceProfile::pixel_8_pro().cpu_spec();
        let names = g3.features();
        assert!(names.contains(&"atomics") && names.contains(&"flagm2") && !names.contains(&"sve"));
        let isar0 = g3.id_register(sysreg(3, 0, 0, 6, 0), 0).unwrap();
        assert_eq!((isar0 >> 20 & 15, isar0 >> 52 & 15), (2, 2));
        assert_eq!(g3.id_register(sysreg(3, 0, 0, 0, 0), 8), Some(0x411f_d4e0));
        assert_eq!(decode_mrs(0xd53b_e040), Some((CNTVCT_EL0, 0)));
        let jit = DeviceProfile::pixel_8_pro().cpu_spec_on(BackendKind::Dynarmic);
        assert_eq!(jit.id_register(sysreg(3, 0, 0, 6, 0), 0).unwrap() >> 20 & 15, 0);
    }
}
