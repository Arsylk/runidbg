//! The seccomp filters of an app process: the one Zygote installs, where a system call outside
//! bionic's list raises `SIGSYS`, and the classic BPF programs the app adds itself.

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

/// `struct seccomp_data` is 64 bytes: `nr`, `arch`, `instruction_pointer`, `args[6]`.
const DATA_SIZE: u32 = 64;
/// `BPF_MAXINSNS`, and the eBPF instructions all filters of a process may have together
/// (`MAX_INSNS_PER_PATH`).
const MAX_INSNS: usize = 4096;
const MAX_INSNS_PER_PATH: usize = (1 << 18) / 8;
const MEM_WORDS: u32 = 16;

pub const RET_KILL_PROCESS: u32 = 0x8000_0000;
pub const RET_KILL_THREAD: u32 = 0;
pub const RET_TRAP: u32 = 0x0003_0000;
pub const RET_ERRNO: u32 = 0x0005_0000;
pub const RET_USER_NOTIF: u32 = 0x7fc0_0000;
pub const RET_TRACE: u32 = 0x7ff0_0000;
pub const RET_LOG: u32 = 0x7ffc_0000;
pub const RET_ALLOW: u32 = 0x7fff_0000;
/// `SECCOMP_RET_ACTION_FULL`.
pub const ACTION: u32 = 0xffff_0000;

/// One `struct sock_filter`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Insn {
    pub code: u16,
    pub jt: u8,
    pub jf: u8,
    pub k: u32,
}

/// A classic BPF program the kernel accepted as a seccomp filter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Filter(Vec<Insn>);

const EINVAL: i64 = -22;

// Classes, sizes, modes, operations and sources of classic BPF.
const LD: u16 = 0x00;
const LDX: u16 = 0x01;
const ST: u16 = 0x02;
const STX: u16 = 0x03;
const ALU: u16 = 0x04;
const JMP: u16 = 0x05;
const RET: u16 = 0x06;
const MISC: u16 = 0x07;
const W: u16 = 0x00;
const IMM: u16 = 0x00;
const ABS: u16 = 0x20;
const MEM: u16 = 0x60;
const LEN: u16 = 0x80;
const K: u16 = 0x00;
const X: u16 = 0x08;
const A: u16 = 0x10;
const TAX: u16 = 0x00;
const TXA: u16 = 0x80;
const ADD: u16 = 0x00;
const SUB: u16 = 0x10;
const MUL: u16 = 0x20;
const DIV: u16 = 0x30;
const OR: u16 = 0x40;
const AND: u16 = 0x50;
const LSH: u16 = 0x60;
const RSH: u16 = 0x70;
const NEG: u16 = 0x80;
const XOR: u16 = 0xa0;
const JA: u16 = 0x00;
const JEQ: u16 = 0x10;
const JGT: u16 = 0x20;
const JGE: u16 = 0x30;
const JSET: u16 = 0x40;

impl Filter {
    /// The program from the bytes of its `struct sock_filter` array, checked as `seccomp_attach`
    /// does (`bpf_check_classic`, then `seccomp_check_filter`). `Err` is the error number.
    pub fn new(bytes: &[u8]) -> Result<Self, i64> {
        let insns: Vec<Insn> = bytes
            .chunks_exact(8)
            .map(|b| Insn {
                code: u16::from_le_bytes([b[0], b[1]]),
                jt: b[2],
                jf: b[3],
                k: u32::from_le_bytes([b[4], b[5], b[6], b[7]]),
            })
            .collect();
        let n = insns.len();
        if n == 0 || n > MAX_INSNS {
            return Err(EINVAL);
        }
        for (pc, i) in insns.iter().enumerate() {
            let ok = match i.code {
                c if c == RET | K || c == RET | A => true,
                c if c == ALU | DIV | K => i.k != 0,
                c if c == ALU | LSH | K || c == ALU | RSH | K => i.k < 32,
                c if c & 0x07 == ALU => {
                    let op = c & 0xf0;
                    [ADD, SUB, MUL, DIV, AND, OR, XOR, LSH, RSH].contains(&op) && c & !0xf8 == ALU
                        || c == ALU | NEG
                }
                c if c == LD | W | ABS => i.k < DATA_SIZE && i.k % 4 == 0,
                c if c == LD | W | LEN || c == LDX | W | LEN => true,
                c if c == LD | IMM || c == LDX | IMM || c == MISC | TAX || c == MISC | TXA => true,
                c if c == LD | MEM || c == LDX | MEM || c == ST || c == STX => i.k < MEM_WORDS,
                c if c == JMP | JA => (i.k as usize) < n - pc - 1,
                c if [JEQ, JGT, JGE, JSET].iter().any(|op| c == JMP | op | K || c == JMP | op | X) => {
                    pc + usize::from(i.jt) + 1 < n && pc + usize::from(i.jf) + 1 < n
                }
                _ => false,
            };
            if !ok {
                return Err(EINVAL);
            }
        }
        let last = insns[n - 1].code;
        if last != RET | K && last != RET | A || !stores_come_first(&insns) {
            return Err(EINVAL);
        }
        Ok(Self(insns))
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn insns(&self) -> &[Insn] {
        &self.0
    }

    /// Length after the conversion to eBPF (`bpf_convert_filter`).
    fn converted_len(&self) -> usize {
        // Clears A and X and saves the context.
        const PROLOGUE: usize = 3;
        let of = |i: &Insn| match i.code {
            // Moves the value into R0 and exits; A already is R0.
            c if c == RET | K => 2,
            // Exits with 0 if X is 0.
            c if c == ALU | DIV | X => 5,
            c if c & 0x07 == JMP && c != JMP | JA => {
                // eBPF extends the sign of a constant, so a large one goes into a register.
                let load = usize::from(c & X == 0 && i.k > i32::MAX as u32);
                // eBPF jumps have one target. JSET cannot be turned round.
                let one = i.jf == 0 || (i.jt == 0 && c & 0xf0 != JSET);
                load + if one { 1 } else { 2 }
            }
            _ => 1,
        };
        PROLOGUE + self.0.iter().map(of).sum::<usize>()
    }

    /// What the program returns for `data`, a `struct seccomp_data`.
    pub fn run(&self, data: &[u8; DATA_SIZE as usize]) -> u32 {
        let (mut a, mut x, mut m) = (0u32, 0u32, [0u32; MEM_WORDS as usize]);
        let mut pc = 0;
        while let Some(i) = self.0.get(pc) {
            pc += 1;
            let src = if i.code & X != 0 { x } else { i.k };
            match i.code & 0x07 {
                LD => {
                    a = match i.code & 0xe0 {
                        ABS => {
                            let at = i.k as usize;
                            u32::from_le_bytes(data[at..at + 4].try_into().unwrap_or_default())
                        }
                        MEM => m[i.k as usize],
                        LEN => DATA_SIZE,
                        _ => i.k,
                    }
                }
                LDX => x = if i.code & 0xe0 == MEM { m[i.k as usize] } else if i.code & 0xe0 == LEN { DATA_SIZE } else { i.k },
                ST => m[i.k as usize] = a,
                STX => m[i.k as usize] = x,
                ALU => {
                    a = match i.code & 0xf0 {
                        ADD => a.wrapping_add(src),
                        SUB => a.wrapping_sub(src),
                        MUL => a.wrapping_mul(src),
                        // A division by zero ends the program, which then returns 0.
                        DIV if src == 0 => return RET_KILL_THREAD,
                        DIV => a / src,
                        OR => a | src,
                        AND => a & src,
                        LSH => a.wrapping_shl(src),
                        RSH => a.wrapping_shr(src),
                        NEG => a.wrapping_neg(),
                        _ => a ^ src,
                    }
                }
                JMP => {
                    let taken = match i.code & 0xf0 {
                        JA => {
                            pc += i.k as usize;
                            continue;
                        }
                        JEQ => a == src,
                        JGT => a > src,
                        JGE => a >= src,
                        _ => a & src != 0,
                    };
                    pc += usize::from(if taken { i.jt } else { i.jf });
                }
                RET => return if i.code & 0x18 == A { a } else { i.k },
                _ => {
                    if i.code & 0xf8 == TXA {
                        a = x;
                    } else {
                        x = a;
                    }
                }
            }
        }
        RET_KILL_THREAD
    }
}

/// `check_load_and_stores`: no path reads a word of scratch memory it did not write. As in the
/// kernel, code behind a `RET` counts as reached from it, and code behind a jump only from jumps.
fn stores_come_first(insns: &[Insn]) -> bool {
    let mut masks = vec![u16::MAX; insns.len()];
    let mut mem_valid = 0u16;
    for (pc, i) in insns.iter().enumerate() {
        mem_valid &= masks[pc];
        match i.code {
            c if c == ST || c == STX => mem_valid |= 1 << i.k,
            c if c == LD | MEM || c == LDX | MEM => {
                if mem_valid & (1 << i.k) == 0 {
                    return false;
                }
            }
            c if c == JMP | JA => {
                let to = pc + 1 + i.k as usize;
                masks[to] &= mem_valid;
                mem_valid = u16::MAX;
            }
            c if c & 0x07 == JMP => {
                masks[pc + 1 + usize::from(i.jt)] &= mem_valid;
                masks[pc + 1 + usize::from(i.jf)] &= mem_valid;
                mem_valid = u16::MAX;
            }
            _ => {}
        }
    }
    true
}

/// Whether a filter may return `action` (`SECCOMP_GET_ACTION_AVAIL`).
pub const fn action_available(action: u32) -> bool {
    matches!(
        action,
        RET_KILL_PROCESS | RET_KILL_THREAD | RET_TRAP | RET_ERRNO | RET_USER_NOTIF | RET_TRACE | RET_LOG | RET_ALLOW
    )
}

/// The filters of the process, Zygote's first, and what they decide for a system call.
#[derive(Debug, Clone, Default)]
pub struct Filters {
    /// Those the app installed, the oldest first.
    pub app: Vec<Filter>,
}

impl Filters {
    /// Adds a filter, if the process may have that many instructions: every filter already there
    /// counts 4 more than its length (`seccomp_attach_filter`). Zygote's, a few hundred, is left out.
    pub fn add(&mut self, filter: Filter) -> Result<(), i64> {
        let mut total = filter.converted_len();
        for f in &self.app {
            total += f.converted_len() + 4;
        }
        if total > MAX_INSNS_PER_PATH {
            return Err(super::vfs::ENOMEM);
        }
        self.app.push(filter);
        Ok(())
    }

    /// The return value that counts (`seccomp_run_filters`): of all filters, the one whose action
    /// comes first, the newest on a tie.
    pub fn decide(&self, sdk: u32, nr: u64, ip: u64, args: [u64; 6]) -> u32 {
        let zygote = if app_may_call(nr, sdk) { RET_ALLOW } else { RET_TRAP };
        if self.app.is_empty() {
            return zygote;
        }
        let mut data = [0u8; DATA_SIZE as usize];
        data[..4].copy_from_slice(&(nr as u32).to_le_bytes());
        data[4..8].copy_from_slice(&0xC000_00B7u32.to_le_bytes()); // AUDIT_ARCH_AARCH64
        data[8..16].copy_from_slice(&ip.to_le_bytes());
        for (i, a) in args.iter().enumerate() {
            data[16 + i * 8..24 + i * 8].copy_from_slice(&a.to_le_bytes());
        }
        let rank = |r: u32| (r & ACTION) as i32;
        let mut ret = RET_ALLOW;
        for r in self.app.iter().rev().map(|f| f.run(&data)).chain([zygote]) {
            if rank(r) < rank(ret) {
                ret = r;
            }
        }
        ret
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn program(insns: &[(u16, u8, u8, u32)]) -> Vec<u8> {
        insns
            .iter()
            .flat_map(|&(c, t, f, k)| [&c.to_le_bytes()[..], &[t, f], &k.to_le_bytes()].concat())
            .collect()
    }

    #[test]
    fn filters_decide_as_the_kernel_does() {
        // ERRNO(1) for getpid unless the call comes from 0x1000..0x2000; TRAP for ptrace.
        let f = Filter::new(&program(&[
            (LD | W | ABS, 0, 0, 0),
            (JMP | JEQ | K, 0, 4, 172),
            (LD | W | ABS, 0, 0, 8),
            (JMP | JGE | K, 0, 1, 0x1000),
            (JMP | JGE | K, 0, 3, 0x2000),
            (RET | K, 0, 0, RET_ERRNO | 1),
            (JMP | JEQ | K, 0, 1, 117),
            (RET | K, 0, 0, RET_TRAP | 7),
            (RET | K, 0, 0, RET_ALLOW),
        ]))
        .unwrap();
        let mut fs = Filters::default();
        fs.add(f).unwrap();
        assert_eq!(fs.decide(34, 172, 0x500, [0; 6]), RET_ERRNO | 1);
        assert_eq!(fs.decide(34, 172, 0x1500, [0; 6]), RET_ALLOW);
        assert_eq!(fs.decide(34, 117, 0, [0; 6]), RET_TRAP | 7);
        assert_eq!(fs.decide(34, 63, 0, [0; 6]), RET_ALLOW);
        // Zygote's filter traps a call outside bionic's list, whatever the app's says.
        assert_eq!(fs.decide(34, 1000, 0, [0; 6]), RET_TRAP);
        // A newer filter that kills wins.
        fs.add(Filter::new(&program(&[(RET | K, 0, 0, RET_KILL_PROCESS)])).unwrap()).unwrap();
        assert_eq!(fs.decide(34, 63, 0, [0; 6]), RET_KILL_PROCESS);

        for bad in [
            vec![(LD | W | ABS, 0, 0, 2), (RET | K, 0, 0, 0)],
            vec![(LD | W | ABS, 0, 0, 64), (RET | K, 0, 0, 0)],
            vec![(JMP | JEQ | K, 3, 0, 0), (RET | K, 0, 0, 0)],
            vec![(LD | MEM, 0, 0, 0), (RET | K, 0, 0, 0)],
            vec![(LD | W | ABS, 0, 0, 0)],
            vec![(ALU | 0x90, 0, 0, 3), (RET | K, 0, 0, 0)],
            // Behind a RET that nothing jumps over, M[0] still counts as not written.
            vec![(RET | K, 0, 0, 0), (LD | MEM, 0, 0, 0), (RET | A, 0, 0, 0)],
            // Written on one of two paths.
            vec![(JMP | JEQ | K, 0, 1, 1), (ST, 0, 0, 0), (LD | MEM, 0, 0, 0), (RET | A, 0, 0, 0)],
        ] {
            assert_eq!(Filter::new(&program(&bad)), Err(EINVAL), "{bad:x?}");
        }
        for good in [
            vec![(ST, 0, 0, 0), (RET | K, 0, 0, 0), (LD | MEM, 0, 0, 0), (RET | A, 0, 0, 0)],
            vec![(ST, 0, 0, 0), (JMP | JEQ | K, 0, 1, 1), (ST, 0, 0, 1), (LD | MEM, 0, 0, 0), (RET | A, 0, 0, 0)],
        ] {
            assert!(Filter::new(&program(&good)).is_ok(), "{good:x?}");
        }
    }

    #[test]
    fn filters_may_have_32768_instructions_in_ebpf() {
        let filter = |body: (u16, u8, u8, u32), n: usize| {
            let mut insns = vec![body; n - 1];
            insns.push((RET | K, 0, 0, RET_ALLOW));
            Filter::new(&program(&insns)).unwrap()
        };
        let load = (LD | IMM, 0, 0, 0);
        // 3 in front, and 2 for the RET.
        assert_eq!(filter(load, 4096).converted_len(), 4100);
        for (insn, len) in [
            ((RET | K, 0, 0, 0), 2),
            ((RET | A, 0, 0, 0), 1),
            ((ALU | DIV | X, 0, 0, 0), 5),
            ((JMP | JEQ | K, 1, 0, 5), 1),
            ((JMP | JEQ | K, 0, 1, 5), 1),
            ((JMP | JSET | K, 0, 1, 5), 2),
            ((JMP | JGE | K, 1, 1, 1 << 31), 3),
        ] {
            let mut insns = vec![insn];
            insns.resize(4, (RET | A, 0, 0, 0));
            assert_eq!(Filter::new(&program(&insns)).unwrap().converted_len(), 3 + len + 3, "{insn:x?}");
        }
        // Seven of the largest take 7 * 4104, which leaves 4040.
        let mut fs = Filters::default();
        for _ in 0..7 {
            fs.add(filter(load, 4096)).unwrap();
        }
        assert_eq!(fs.add(filter(load, 4096)), Err(-12));
        assert_eq!(fs.add(filter(load, 4037)), Err(-12));
        assert_eq!(fs.add(filter(load, 4036)), Ok(()));
        // With RETs only, three.
        let mut fs = Filters::default();
        for _ in 0..3 {
            fs.add(filter((RET | K, 0, 0, 0), 4096)).unwrap();
        }
        assert_eq!(fs.add(filter((RET | K, 0, 0, 0), 4096)), Err(-12));
    }
}
