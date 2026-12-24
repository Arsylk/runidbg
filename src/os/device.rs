use std::collections::{BTreeMap, HashMap};

/// 统一的 Android ARM64 设备参数画像（自动同步到系统属性、`/proc/*`、`uname` 与 JNI 环境）
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceProfile {
    pub brand: String,
    pub manufacturer: String,
    pub model: String,
    pub device: String,
    pub product: String,
    pub board: String,
    pub hardware: String,
    pub soc_platform: String,
    pub fingerprint: String,
    pub build_id: String,
    pub build_display: String,
    pub incremental: String,
    pub security_patch: String,
    pub android_release: String,
    pub sdk_int: u32,
    pub abi: String,
    pub abi_list: String,
    pub cpu_cores: u32,
    pub cpu_implementer: String,
    pub cpu_part: String,
    pub ram_total_kb: u64,
    pub kernel_release: String,
    pub kernel_version: String,
    pub screen_width: u32,
    pub screen_height: u32,
    pub screen_dpi: u32,
    pub locale: String,
    pub timezone: String,
    pub carrier_name: String,
    pub carrier_mcc_mnc: String,
    pub serial_no: String,
    pub android_id: String,
    /// `ro.bootloader`; empty when not known.
    pub bootloader: String,
    /// `gsm.version.baseband`; empty when not known.
    pub radio: String,
    /// When the system image was built, Unix milliseconds.
    pub build_time_ms: u64,
    pub build_host: String,
    pub build_user: String,
    /// `/proc/sys/kernel/random/boot_id`.
    pub boot_id: String,
    /// System properties that replace or extend the derived ones.
    pub properties: BTreeMap<String, String>,
}

fn extra(properties: &[(&str, &str)]) -> BTreeMap<String, String> {
    properties.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect()
}

/// The emulated process, as `setDevice` names it. `None` keeps the current value.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ProcessIdentity {
    pub pid: Option<u32>,
    pub ppid: Option<u32>,
    pub uid: Option<u32>,
    /// Wall clock at the start of the process, Unix milliseconds.
    pub time_ms: Option<u64>,
    /// Time since boot at the start of the process, in milliseconds.
    pub uptime_ms: Option<u64>,
    pub native_lib_dir: Option<String>,
    pub apk_path: Option<String>,
    pub process_name: Option<String>,
    /// `NAME=value`, in order.
    pub environment: Option<Vec<String>>,
}

/// `/proc/meminfo`, `sysinfo(2)` and `sysconf(_SC_AVPHYS_PAGES)`, in kB.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemInfo {
    pub total: u64,
    pub free: u64,
    pub available: u64,
    pub buffers: u64,
    pub cached: u64,
    pub shmem: u64,
    pub swap_total: u64,
    pub swap_free: u64,
}

impl Default for DeviceProfile {
    fn default() -> Self {
        Self::pixel_5()
    }
}

impl DeviceProfile {
    /// The ART `OatHeader::kOatVersion` string ("NNN\0") this device's platform `libart.so`
    /// reports, or `None` when the build's OAT version is not verifiable from AOSP (then the
    /// synthetic `libart.so` is omitted rather than guessed). Keyed on the verified
    /// platform build -> OAT-version mapping, not on any sample.
    ///
    /// Verified against AOSP `platform/art` `runtime/oat.h` `kOatVersion` and the source.android.com
    /// build-number table:
    /// - `AP2A.240805.005` == `android-14.0.0_r55` (Pixel 8 Pro et al.) -> OAT "241"
    ///   (`android-14.0.0_r1` = "230"; `android-14.0.0_r29`/qpr2 = "239"; `r55` resolves to the
    ///   `android14-qpr3-release` commit; "244" is `android-15.0.0_r1`).
    pub fn oat_version(&self) -> Option<[u8; 4]> {
        match self.build_id.as_str() {
            "AP2A.240805.005" => Some(*b"241\0"),
            _ => None,
        }
    }

    // The values are those of dexrs' profiles of the same names (`crates/dexrs-vm/src/device.rs`),
    // taken from the vendors' published firmware.

    /// Google Pixel 5 (redfin, Android 13 / API 33) —— 默认兼容模板
    pub fn pixel_5() -> Self {
        Self {
            brand: "google".into(),
            manufacturer: "Google".into(),
            model: "Pixel 5".into(),
            device: "redfin".into(),
            product: "redfin".into(),
            board: "redfin".into(),
            hardware: "redfin".into(),
            soc_platform: "lito".into(),
            fingerprint: "google/redfin/redfin:13/TQ3A.230901.001/10750268:user/release-keys".into(),
            build_id: "TQ3A.230901.001".into(),
            build_display: "TQ3A.230901.001".into(),
            incremental: "10750268".into(),
            security_patch: "2023-09-01".into(),
            android_release: "13".into(),
            sdk_int: 33,
            abi: "arm64-v8a".into(),
            abi_list: "arm64-v8a,armeabi-v7a,armeabi".into(),
            cpu_cores: 8,
            cpu_implementer: "0x51".into(),
            cpu_part: "0x805".into(),
            ram_total_kb: 7_753_000,
            kernel_release: "4.19.269-g8728c337137c-ab10161573".into(),
            kernel_version: "#1 SMP PREEMPT Thu May 18 11:19:41 UTC 2023".into(),
            screen_width: 1080,
            screen_height: 2340,
            screen_dpi: 440,
            locale: "en-US".into(),
            timezone: "America/Los_Angeles".into(),
            carrier_name: "T-Mobile".into(),
            carrier_mcc_mnc: "310260".into(),
            serial_no: "0A121FDD400123".into(),
            android_id: "b2c3d4e5f6070809".into(),
            bootloader: "r3-0.5-9825705".into(),
            radio: "g7250-00258-230518-B-10157620".into(),
            build_time_ms: 1_693_570_925_000,
            build_host: "abfarm-release-rbe-64-2004-0080".into(),
            build_user: "android-build".into(),
            boot_id: "5b0a9c5e-3f0d-4c1e-9a57-0d8c2b7e61f4".into(),
            properties: extra(&[
                ("ro.build.date", "Fri Sep  1 12:22:05 UTC 2023"),
                ("gsm.operator.iso-country", "us"),
                ("gsm.sim.operator.iso-country", "us"),
                ("ro.product.first_api_level", "30"),
                ("ro.soc.manufacturer", "QTI"),
                ("ro.soc.model", "SM7250"),
            ]),
        }
    }

    /// Google Pixel 8 Pro (husky, Android 14 / API 34)
    pub fn pixel_8_pro() -> Self {
        Self {
            brand: "google".into(),
            manufacturer: "Google".into(),
            model: "Pixel 8 Pro".into(),
            device: "husky".into(),
            product: "husky".into(),
            board: "husky".into(),
            hardware: "husky".into(),
            soc_platform: "zuma".into(),
            fingerprint: "google/husky/husky:14/AP2A.240805.005/12025142:user/release-keys".into(),
            build_id: "AP2A.240805.005".into(),
            build_display: "AP2A.240805.005".into(),
            incremental: "12025142".into(),
            security_patch: "2024-08-05".into(),
            android_release: "14".into(),
            sdk_int: 34,
            abi: "arm64-v8a".into(),
            abi_list: "arm64-v8a".into(),
            cpu_cores: 9,
            cpu_implementer: "0x41".into(),
            cpu_part: "0xd46".into(),
            ram_total_kb: 11_881_768,
            kernel_release: "5.15.137-android14-11-gb572b1fac135-ab11919372".into(),
            kernel_version: "#1 SMP PREEMPT Mon Jun 3 16:35:10 UTC 2024".into(),
            screen_width: 1344,
            screen_height: 2992,
            screen_dpi: 480,
            locale: "en-US".into(),
            timezone: "America/New_York".into(),
            carrier_name: "T-Mobile".into(),
            carrier_mcc_mnc: "310260".into(),
            serial_no: "38141FDJH00421".into(),
            android_id: "a1b2c3d4e5f60708".into(),
            bootloader: "ripcurrent-14.5-12023176".into(),
            radio: "g5300i-240308-240517-B-11857457".into(),
            build_time_ms: 1_719_515_836_000,
            build_host: "r-82b05a39f2cf359a-sd9v".into(),
            build_user: "android-build".into(),
            boot_id: "7c1f5a52-8c0e-4e0b-9b1d-2f6a90d3c845".into(),
            properties: extra(&[
                ("ro.build.date", "Thu Jun 27 19:17:16 UTC 2024"),
                ("gsm.operator.iso-country", "us"),
                ("gsm.sim.operator.iso-country", "us"),
                ("ro.product.first_api_level", "34"),
                ("ro.soc.manufacturer", "Google"),
                ("ro.soc.model", "Tensor G3"),
            ]),
        }
    }

    /// Samsung Galaxy S24 Ultra (SM-S928B / e3q, Android 14 / API 34)
    pub fn samsung_s24_ultra() -> Self {
        Self {
            brand: "samsung".into(),
            manufacturer: "samsung".into(),
            model: "SM-S928B".into(),
            device: "e3q".into(),
            product: "e3qxxx".into(),
            board: "pineapple".into(),
            hardware: "qcom".into(),
            soc_platform: "pineapple".into(),
            fingerprint: "samsung/e3qxxx/e3q:14/UP1A.231005.007/S928BXXS3AXFE:user/release-keys".into(),
            build_id: "UP1A.231005.007".into(),
            build_display: "UP1A.231005.007.S928BXXS3AXFE".into(),
            incremental: "S928BXXS3AXFE".into(),
            security_patch: "2024-07-01".into(),
            android_release: "14".into(),
            sdk_int: 34,
            abi: "arm64-v8a".into(),
            abi_list: "arm64-v8a".into(),
            cpu_cores: 8,
            cpu_implementer: "0x41".into(),
            cpu_part: "0xd80".into(),
            ram_total_kb: 11_881_768,
            kernel_release: "6.1.25-android14-11-28243294-abS928BXXS3AXFE".into(),
            kernel_version: "#1 SMP PREEMPT Thu Jul 4 08:39:12 UTC 2024".into(),
            screen_width: 1080,
            screen_height: 2340,
            screen_dpi: 450,
            locale: "en-GB".into(),
            timezone: "Europe/London".into(),
            carrier_name: "Vodafone".into(),
            carrier_mcc_mnc: "23415".into(),
            serial_no: "R5CX10ABCDE".into(),
            android_id: "c3d4e5f60708090a".into(),
            bootloader: "S928BXXS3AXFE".into(),
            radio: "S928BXXS3AXFE".into(),
            build_time_ms: 1_720_083_416_000,
            build_host: "SWDK6607".into(),
            build_user: "dpi".into(),
            boot_id: "e2d4b6f0-17a3-4d59-8e42-c50b9f1a7d36".into(),
            properties: extra(&[
                ("ro.build.date", "Thu Jul  4 17:56:56 KST 2024"),
                ("gsm.operator.iso-country", "gb"),
                ("gsm.sim.operator.iso-country", "gb"),
                ("ro.build.version.base_os", "samsung/e3qxxx/e3q:14/UP1A.231005.007/S928BXXU2AXEC:user/release-keys"),
                ("ro.product.first_api_level", "34"),
                ("ro.soc.manufacturer", "QTI"),
                ("ro.soc.model", "SM8650"),
                ("ro.kernel.qemu", "0"),
            ]),
        }
    }

    /// Xiaomi 14 (23127PN0CG / houji, Android 14 / API 34)
    pub fn xiaomi_14() -> Self {
        Self {
            brand: "Xiaomi".into(),
            manufacturer: "Xiaomi".into(),
            model: "23127PN0CG".into(),
            device: "houji".into(),
            product: "houji_global".into(),
            board: "pineapple".into(),
            hardware: "qcom".into(),
            soc_platform: "pineapple".into(),
            fingerprint: "Xiaomi/houji_global/houji:14/UKQ1.230804.001/V816.0.11.0.UNCMIXM:user/release-keys".into(),
            build_id: "UKQ1.230804.001".into(),
            build_display: "UKQ1.230804.001".into(),
            incremental: "V816.0.11.0.UNCMIXM".into(),
            security_patch: "2024-04-01".into(),
            android_release: "14".into(),
            sdk_int: 34,
            abi: "arm64-v8a".into(),
            abi_list: "arm64-v8a".into(),
            cpu_cores: 8,
            cpu_implementer: "0x41".into(),
            cpu_part: "0xd80".into(),
            ram_total_kb: 11_881_768,
            kernel_release: "6.1.25-android14-11-g9f6af9a6c2cc-ab11205628".into(),
            kernel_version: "#1 SMP PREEMPT Fri Dec 8 09:41:27 UTC 2023".into(),
            screen_width: 1200,
            screen_height: 2670,
            screen_dpi: 480,
            locale: "en-GB".into(),
            timezone: "Europe/London".into(),
            carrier_name: "Vodafone".into(),
            carrier_mcc_mnc: "23415".into(),
            serial_no: "8a4f21c9".into(),
            android_id: "d4e5f60708090a0b".into(),
            bootloader: "unknown".into(),
            radio: "".into(),
            build_time_ms: 1_713_844_558_000,
            build_host: "pangu-build-component-system-294589-rwh31-d1q1q-ft6mt".into(),
            build_user: "builder".into(),
            boot_id: "1a93d07e-62bc-4f18-b5c4-83e7f2506d9b".into(),
            properties: extra(&[
                ("ro.build.date", "Tue Apr 23 03:55:58 UTC 2024"),
                ("gsm.operator.iso-country", "gb"),
                ("gsm.sim.operator.iso-country", "gb"),
                ("ro.product.first_api_level", "34"),
                ("ro.soc.manufacturer", "QTI"),
                ("ro.soc.model", "SM8650"),
                ("ro.build.description", ""),
            ]),
        }
    }

    /// 按预设名称创建设备画像（支持 `pixel5`、`pixel8pro`、`s24ultra`、`xiaomi14` 及常见别名，忽略 `-`/`_`/空格与大小写）
    pub fn from_preset(name: &str) -> Option<Self> {
        let normalized: String = name
            .chars()
            .filter(|c| !matches!(c, '_' | '-' | ' '))
            .map(|c| c.to_ascii_lowercase())
            .collect();
        match normalized.as_str() {
            "default" | "pixel5" | "redfin" => Some(Self::pixel_5()),
            "pixel8pro" | "husky" => Some(Self::pixel_8_pro()),
            "s24ultra" | "galaxys24ultra" | "samsungs24ultra" | "samsunggalaxys24ultra" | "e3q" => {
                Some(Self::samsung_s24_ultra())
            }
            "xiaomi14" | "houji" => Some(Self::xiaomi_14()),
            _ => None,
        }
    }

    /// The system properties of the device. An empty value stands for one that an app cannot read.
    pub fn to_properties(&self) -> HashMap<String, String> {
        let abis = |bits64: bool| {
            let list = self.abi_list.split(',').map(str::trim);
            let of: Vec<&str> = list.filter(|a| !a.is_empty() && a.contains("64") == bits64).collect();
            of.join(",")
        };
        let (abis32, abis64) = (abis(false), abis(true));
        let sdk = self.sdk_int.to_string();
        let dpi = self.screen_dpi.to_string();
        let build_secs = (self.build_time_ms / 1000).to_string();
        let description = format!(
            "{}-user {} {} {} release-keys",
            self.product, self.android_release, self.build_id, self.incremental
        );
        let mut p: HashMap<String, String> = [
            ("dalvik.vm.heapgrowthlimit", "256m"),
            ("dalvik.vm.heapmaxfree", "32m"),
            ("dalvik.vm.heapminfree", "8m"),
            ("dalvik.vm.heapsize", "512m"),
            ("dalvik.vm.heapstartsize", "16m"),
            ("dalvik.vm.heaptargetutilization", "0.5"),
            ("gsm.operator.alpha", &self.carrier_name),
            ("gsm.operator.numeric", &self.carrier_mcc_mnc),
            ("gsm.sim.operator.alpha", &self.carrier_name),
            ("gsm.sim.operator.numeric", &self.carrier_mcc_mnc),
            ("gsm.sim.state", "LOADED"),
            ("gsm.version.baseband", &self.radio),
            ("init.svc.adbd", "stopped"),
            ("init.svc.surfaceflinger", "running"),
            ("init.svc.zygote", "running"),
            ("persist.sys.locale", &self.locale),
            ("persist.sys.timezone", &self.timezone),
            ("ro.allow.mock.location", "0"),
            ("ro.board.platform", &self.soc_platform),
            ("ro.boot.bootloader", &self.bootloader),
            ("ro.boot.flash.locked", "1"),
            ("ro.boot.hardware", &self.hardware),
            ("ro.boot.vbmeta.device_state", "locked"),
            ("ro.boot.verifiedbootstate", "green"),
            ("ro.boot.veritymode", "enforcing"),
            ("ro.bootloader", &self.bootloader),
            ("ro.build.date.utc", &build_secs),
            ("ro.build.description", &description),
            ("ro.build.display.id", &self.build_display),
            ("ro.build.fingerprint", &self.fingerprint),
            ("ro.build.host", &self.build_host),
            ("ro.build.id", &self.build_id),
            ("ro.build.tags", "release-keys"),
            ("ro.build.type", "user"),
            ("ro.build.user", &self.build_user),
            ("ro.build.version.codename", "REL"),
            ("ro.build.version.incremental", &self.incremental),
            ("ro.build.version.preview_sdk", "0"),
            ("ro.build.version.release", &self.android_release),
            ("ro.build.version.release_or_codename", &self.android_release),
            ("ro.build.version.sdk", &sdk),
            ("ro.build.version.security_patch", &self.security_patch),
            ("ro.crypto.state", "encrypted"),
            ("ro.crypto.type", "file"),
            ("ro.dalvik.vm.native.bridge", "0"),
            ("ro.hardware", &self.hardware),
            ("ro.opengles.version", "196610"),
            ("ro.product.board", &self.board),
            ("ro.product.brand", &self.brand),
            ("ro.product.cpu.abi", &self.abi),
            ("ro.product.cpu.abilist", &self.abi_list),
            ("ro.product.cpu.abilist32", &abis32),
            ("ro.product.cpu.abilist64", &abis64),
            ("ro.product.device", &self.device),
            ("ro.product.first_api_level", &sdk),
            ("ro.product.locale", &self.locale),
            ("ro.product.manufacturer", &self.manufacturer),
            ("ro.product.model", &self.model),
            ("ro.product.name", &self.product),
            ("ro.product.system.brand", &self.brand),
            ("ro.product.system.device", &self.device),
            ("ro.product.system.manufacturer", &self.manufacturer),
            ("ro.product.system.model", &self.model),
            ("ro.product.system.name", &self.product),
            ("ro.sf.lcd_density", &dpi),
            ("ro.system.build.fingerprint", &self.fingerprint),
            ("ro.vendor.build.fingerprint", &self.fingerprint),
            ("ro.vendor.build.security_patch", &self.security_patch),
            ("ro.zygote", if abis32.is_empty() { "zygote64" } else { "zygote64_32" }),
            ("sys.boot_completed", "1"),
            // `userdebug_or_eng_prop` and `serialno_prop`, which no untrusted app may read, and names
            // no phone has.
            ("ro.adb.secure", ""),
            ("ro.arch", ""),
            ("ro.boot.serialno", ""),
            ("ro.debuggable", ""),
            ("ro.secure", ""),
            ("ro.serialno", ""),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
        p.extend(self.properties.iter().map(|(k, v)| (k.clone(), v.clone())));
        p
    }

    /// `(major, minor)` of the kernel.
    pub fn kernel(&self) -> (u32, u32) {
        let mut parts = self.kernel_release.split(|c: char| !c.is_ascii_digit());
        let mut next = || parts.next().and_then(|n| n.parse().ok()).unwrap_or(0);
        (next(), next())
    }

    /// `/proc/cpuinfo` of this device; see [`render_cpuinfo`].
    pub fn render_proc_cpuinfo(&self) -> String {
        render_cpuinfo(&self.cpu_spec())
    }

    /// Memory of the device, for everything that reports it.
    pub fn mem_info(&self) -> MemInfo {
        let total = self.ram_total_kb.max(1024 * 1024);
        MemInfo {
            total,
            free: total / 32,
            available: total / 32 + total * 9 / 25,
            buffers: 1_860,
            cached: total * 9 / 25,
            shmem: 42_428,
            swap_total: total / 2,
            swap_free: total * 8 / 25,
        }
    }

    /// `/proc/meminfo`, in the order of Linux `fs/proc/meminfo.c`.
    pub fn render_proc_meminfo(&self) -> String {
        use std::fmt::Write as _;
        let m = self.mem_info();
        let slab_reclaimable = m.total / 56;
        let slab_unreclaimable = m.total / 15;
        let active_anon = m.total / 5;
        let inactive_anon = m.total / 12;
        let active_file = m.total * 4 / 23;
        let inactive_file = m.total / 7;
        let unevictable = 270_872;
        let mut out = String::new();
        let kernel = self.kernel();
        for (name, kb) in [
            ("MemTotal", m.total),
            ("MemFree", m.free),
            ("MemAvailable", m.available),
            ("Buffers", m.buffers),
            ("Cached", m.cached),
            ("SwapCached", 34_824),
            ("Active", active_anon + active_file),
            ("Inactive", inactive_anon + inactive_file),
            ("Active(anon)", active_anon),
            ("Inactive(anon)", inactive_anon),
            ("Active(file)", active_file),
            ("Inactive(file)", inactive_file),
            ("Unevictable", unevictable),
            ("Mlocked", unevictable),
            ("SwapTotal", m.swap_total),
            ("SwapFree", m.swap_free),
            ("Dirty", 156),
            ("Writeback", 0),
            ("AnonPages", active_anon + inactive_anon - m.shmem),
            ("Mapped", m.total * 3 / 11),
            ("Shmem", m.shmem),
            ("KReclaimable", slab_reclaimable + 132),
            ("Slab", slab_reclaimable + slab_unreclaimable),
            ("SReclaimable", slab_reclaimable),
            ("SUnreclaim", slab_unreclaimable),
            ("KernelStack", 120_752),
            ("ShadowCallStack", 0),
            ("PageTables", 261_192),
            ("SecPageTables", 0),
            ("NFS_Unstable", 0),
            ("Bounce", 0),
            ("WritebackTmp", 0),
            ("CommitLimit", m.total / 2 + m.swap_total),
            ("Committed_AS", 222_217_104),
            ("VmallocTotal", 259_653_632),
            ("VmallocUsed", 286_924),
            ("VmallocChunk", 0),
            ("Percpu", 20_484),
            ("AnonHugePages", 0),
            ("ShmemHugePages", 0),
            ("ShmemPmdMapped", 0),
            ("FileHugePages", 0),
            ("FilePmdMapped", 0),
            ("CmaTotal", 692_224),
            ("CmaFree", 232),
        ] {
            let since = match name {
                "KReclaimable" => (4, 20),
                "FileHugePages" | "FilePmdMapped" => (5, 4),
                "ShadowCallStack" => (5, 9),
                "SecPageTables" => (6, 1),
                _ => (0, 0),
            };
            if kernel < since {
                continue;
            }
            let _ = writeln!(out, "{:<16}{kb:>8} kB", format!("{name}:"));
        }
        out
    }

    /// 合成 `/sys/devices/system/cpu/online` 与 `possible` 内容
    pub fn render_cpu_online(&self) -> String {
        match self.cpu_spec().cores.len() {
            1 => "0\n".to_string(),
            n => format!("0-{}\n", n - 1),
        }
    }

    /// OpenGL ES `GL_VENDOR`（按 SoC 平台自动匹配主流移动 GPU）
    pub fn gl_vendor(&self) -> &'static str {
        match self.soc_platform.as_str() {
            "zuma" => "ARM",
            _ => "Qualcomm",
        }
    }

    /// OpenGL ES `GL_RENDERER`
    pub fn gl_renderer(&self) -> &'static str {
        match self.soc_platform.as_str() {
            "pineapple" => "Adreno (TM) 750",
            "zuma" => "Mali-G715",
            _ => "Adreno (TM) 620",
        }
    }

    /// OpenGL ES `GL_VERSION`
    pub fn gl_version(&self) -> &'static str {
        match self.soc_platform.as_str() {
            "pineapple" => "OpenGL ES 3.2 V@0744.12 (GIT@a1b2c3d4, Date:05/01/24)",
            "zuma" => "OpenGL ES 3.2 v1.r47p0-01eac0",
            _ => "OpenGL ES 3.2 V@0502.0 (GIT@8b7e3f1a, Date:09/15/21)",
        }
    }

    /// OpenGL ES `GL_SHADING_LANGUAGE_VERSION`
    pub fn gl_shading_language_version(&self) -> &'static str {
        "OpenGL ES GLSL ES 3.20"
    }

    /// OpenGL ES `GL_EXTENSIONS`
    pub fn gl_extensions(&self) -> &'static str {
        "GL_OES_EGL_image GL_OES_EGL_image_external GL_OES_depth24 GL_OES_packed_depth_stencil GL_OES_rgb8_rgba8 GL_OES_vertex_half_float GL_EXT_texture_format_BGRA8888 GL_EXT_color_buffer_float"
    }

    /// EGL `EGL_VENDOR`
    pub fn egl_vendor(&self) -> &'static str {
        "Android"
    }

    /// EGL `EGL_VERSION`
    pub fn egl_version(&self) -> &'static str {
        "1.5 Android META-EGL"
    }

    /// EGL `EGL_EXTENSIONS`
    pub fn egl_extensions(&self) -> &'static str {
        "EGL_KHR_image EGL_KHR_image_base EGL_KHR_gl_texture_2D_image EGL_KHR_fence_sync EGL_ANDROID_image_native_buffer"
    }
}

/// `/proc/cpuinfo`, as arm64's `c_show` prints it.
pub fn render_cpuinfo(spec: &super::CpuSpec) -> String {
    use std::fmt::Write as _;
    // loops_per_jiffy * HZ / 500000 with two truncated decimals.
    let bogo = spec.counter_hz * 2 / 10_000;
    let features = spec.features().join(" ");
    let mut out = String::new();
    for (i, core) in spec.cores.iter().enumerate() {
        let midr = core.midr;
        let _ = write!(
            out,
            "processor\t: {i}\n\
             BogoMIPS\t: {}.{:02}\n\
             Features\t: {features}\n\
             CPU implementer\t: 0x{:02x}\n\
             CPU architecture: 8\n\
             CPU variant\t: 0x{:x}\n\
             CPU part\t: 0x{:03x}\n\
             CPU revision\t: {}\n\n",
            bogo / 100,
            bogo % 100,
            midr >> 24,
            (midr >> 20) & 0xf,
            (midr >> 4) & 0xfff,
            midr & 0xf
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::DeviceProfile;

    #[test]
    fn test_device_presets_and_rendering() {
        let p8 = DeviceProfile::from_preset("pixel8pro").expect("pixel8pro preset");
        assert_eq!(p8.sdk_int, 34);
        assert_eq!(p8.model, "Pixel 8 Pro");
        let props = p8.to_properties();
        assert_eq!(props.get("ro.product.model").map(String::as_str), Some("Pixel 8 Pro"));
        assert_eq!(props.get("ro.build.version.sdk").map(String::as_str), Some("34"));
        assert!(p8.render_proc_cpuinfo().contains("processor\t: 8"));
        assert!(p8.render_proc_meminfo().contains("MemTotal:"));
        assert_eq!(p8.render_cpu_online(), "0-8\n");

        assert!(DeviceProfile::from_preset("s24ultra").is_some());
        assert!(DeviceProfile::from_preset("xiaomi14").is_some());
        assert!(DeviceProfile::from_preset("nonexistent").is_none());
    }
}
