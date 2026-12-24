//! The seccomp filter Zygote installs in every app process: a system call outside bionic's list
//! raises `SIGSYS`.

/// System calls an arm64 app may make on Android 14, as ranges. Generated from bionic's
/// `SYSCALLS.TXT` and `SECCOMP_{ALLOW,BLOCK}LIST_{COMMON,APP}.TXT` (android14-release).
const APP_34: &[(u16, u16)] = &[
    (0, 17), (19, 38), (41, 41), (43, 50), (52, 57), (59, 88), (90, 98), (101, 103), (107, 111),
    (113, 115), (117, 141), (147, 148), (150, 150), (153, 158), (160, 160), (163, 169), (172, 179),
    (198, 201), (203, 216), (220, 223), (226, 233), (240, 243), (260, 261), (267, 271), (274, 287),
    (291, 291), (424, 424), (434, 434), (436, 436), (438, 438), (440, 440),
];

/// The same for Android 11.
const APP_30: &[(u16, u16)] = &[
    (0, 17), (19, 38), (41, 41), (43, 50), (52, 57), (59, 88), (90, 98), (101, 103), (107, 111),
    (113, 115), (117, 141), (147, 148), (150, 150), (153, 158), (160, 160), (163, 169),
    (172, 179), (198, 201), (203, 216), (220, 223), (226, 233), (240, 243), (260, 261), (267, 271),
    (274, 279), (281, 281), (283, 287), (291, 291), (434, 434),
];

/// Whether the filter of an app on Android API level `sdk` lets system call `nr` through.
pub fn app_may_call(nr: u64, sdk: u32) -> bool {
    let list = if sdk >= 31 { APP_34 } else { APP_30 };
    list.iter().any(|&(lo, hi)| (u64::from(lo)..=u64::from(hi)).contains(&nr))
}
