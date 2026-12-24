//! What the emulated SoC says about itself. `/proc/cpuinfo`, `/sys/devices/system/cpu`, the auxiliary
//! vector and the registers user space can read all take it from here, so that they agree.

use super::DeviceProfile;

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

const fn core(midr: u32, max_khz: u32) -> CpuCore {
    CpuCore { midr, max_khz }
}

impl DeviceProfile {
    /// The CPU of this device.
    pub fn cpu_spec(&self) -> CpuSpec {
        // Tensor G3, read from a Pixel 8.
        let mut cores = vec![core(0x411f_d461, 1_704_000); 4];
        cores.extend([core(0x411f_d4d0, 2_367_000); 4]);
        cores.push(core(0x411f_d4e0, 2_914_000));
        cores.resize(self.cpu_cores.max(1) as usize, core(0x411f_d461, 1_704_000));
        CpuSpec {
            cores,
            counter_hz: 24_576_000,
            // fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp cpuid asimdrdm
            // jscvt fcma lrcpc dcpop
            hwcap: 0x1_ffff,
            hwcap2: 0,
        }
    }
}
