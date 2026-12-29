//! `regcomp` and `regexec` as bionic has them: POSIX basic and extended expressions on bytes, the
//! leftmost longest match.

/// `cflags`.
pub const EXTENDED: u32 = 1;
const ICASE: u32 = 2;
pub const NOSUB: u32 = 4;
const NEWLINE: u32 = 8;
const NOSPEC: u32 = 16;
pub const PEND: u32 = 32;
/// `eflags`.
const NOTBOL: u32 = 1;
const NOTEOL: u32 = 2;
pub const STARTEND: u32 = 4;

pub const NOMATCH: u32 = 1;
pub const BADPAT: u32 = 2;
const ECTYPE: u32 = 4;
const EESCAPE: u32 = 5;
const ESUBREG: u32 = 6;
const EBRACK: u32 = 7;
const EPAREN: u32 = 8;
const EBRACE: u32 = 9;
const BADBR: u32 = 10;
const ERANGE: u32 = 11;
pub const ESPACE: u32 = 12;
const BADRPT: u32 = 13;
const EMPTY: u32 = 14;

/// The most instructions a program may have, and the most steps of a search.
const MAX_PROGRAM: usize = 1 << 16;
const MAX_STEPS: usize = 1 << 26;
const MAX_NESTING: u32 = 200;
const DUP_MAX: u32 = 255;

type Set = [bool; 256];

#[derive(Clone)]
enum Node {
    Set(Box<Set>),
    Bol,
    Eol,
    WordStart,
    WordEnd,
    Group(usize, Box<Node>),
    Back(usize),
    Repeat(Box<Node>, u32, Option<u32>),
    Sequence(Vec<Node>),
    Either(Vec<Node>),
}

enum Op {
    Set(Box<Set>),
    Bol,
    Eol,
    WordStart,
    WordEnd,
    Back(usize),
    Save(usize),
    Jump(usize),
    /// Tries the first place, then the second.
    Split(usize, usize),
    Match,
}

pub struct Regex {
    ops: Vec<Op>,
    pub groups: usize,
    backs: bool,
    flags: u32,
}

struct Parser<'a> {
    text: &'a [u8],
    at: usize,
    flags: u32,
    groups: usize,
    closed: Vec<bool>,
    backs: bool,
    depth: u32,
}

const fn is_word(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

impl Parser<'_> {
    fn peek(&self) -> Option<u8> {
        self.text.get(self.at).copied()
    }

    fn sees(&self, s: &[u8]) -> bool {
        self.text[self.at..].starts_with(s)
    }

    fn eat(&mut self, s: &[u8]) -> bool {
        let there = self.sees(s);
        if there {
            self.at += s.len();
        }
        there
    }

    fn set(&self, mut set: Set) -> Node {
        if self.flags & ICASE != 0 {
            for b in b'a'..=b'z' {
                let up = b.to_ascii_uppercase() as usize;
                let any = set[b as usize] || set[up];
                (set[b as usize], set[up]) = (any, any);
            }
        }
        Node::Set(Box::new(set))
    }

    fn byte(&self, b: u8) -> Node {
        let mut set = [false; 256];
        set[b as usize] = true;
        self.set(set)
    }

    fn any(&self) -> Node {
        let mut set = [true; 256];
        set[b'\n' as usize] = self.flags & NEWLINE == 0;
        Node::Set(Box::new(set))
    }

    fn nested(&mut self, parse: fn(&mut Self) -> Result<Node, u32>) -> Result<Node, u32> {
        self.depth += 1;
        if self.depth > MAX_NESTING {
            return Err(ESPACE);
        }
        self.groups += 1;
        self.closed.push(false);
        let index = self.groups;
        let inner = parse(self)?;
        self.closed[index - 1] = true;
        self.depth -= 1;
        Ok(Node::Group(index, Box::new(inner)))
    }

    /// An extended expression, up to an unmatched `)` or the end.
    fn extended(&mut self) -> Result<Node, u32> {
        let mut either = Vec::new();
        loop {
            let mut sequence = Vec::new();
            while !matches!(self.peek(), None | Some(b'|')) && !(self.depth > 0 && self.sees(b")")) {
                sequence.push(self.extended_piece()?);
            }
            if sequence.is_empty() {
                return Err(EMPTY);
            }
            either.push(Node::Sequence(sequence));
            if !self.eat(b"|") {
                return Ok(Node::Either(either));
            }
        }
    }

    fn extended_piece(&mut self) -> Result<Node, u32> {
        let b = self.text[self.at];
        self.at += 1;
        let mut repeats = true;
        let atom = match b {
            b'(' => {
                let node = if self.sees(b")") {
                    self.nested(|_| Ok(Node::Sequence(Vec::new())))?
                } else {
                    self.nested(Self::extended)?
                };
                if !self.eat(b")") {
                    return Err(EPAREN);
                }
                node
            }
            b')' => return Err(EPAREN),
            b'^' => {
                repeats = false;
                Node::Bol
            }
            b'$' => Node::Eol,
            b'*' | b'+' | b'?' => return Err(BADRPT),
            b'.' => self.any(),
            b'[' => self.bracket()?,
            b'\\' => {
                let b = self.peek().ok_or(EESCAPE)?;
                self.at += 1;
                self.byte(b)
            }
            b'{' if self.peek().is_some_and(|b| b.is_ascii_digit()) => return Err(BADRPT),
            b => self.byte(b),
        };
        let Some((min, max)) = self.extended_count()? else {
            return Ok(atom);
        };
        if !repeats || self.extended_count()?.is_some() {
            return Err(BADRPT);
        }
        Ok(Node::Repeat(Box::new(atom), min, max))
    }

    fn extended_count(&mut self) -> Result<Option<(u32, Option<u32>)>, u32> {
        let count = match self.peek() {
            Some(b'*') => (0, None),
            Some(b'+') => (1, None),
            Some(b'?') => (0, Some(1)),
            Some(b'{') if self.text.get(self.at + 1).is_some_and(u8::is_ascii_digit) => {
                self.at += 1;
                return self.bounds(b"}").map(Some);
            }
            _ => return Ok(None),
        };
        self.at += 1;
        Ok(Some(count))
    }

    /// `m}`, `m,}` or `m,n}`.
    fn bounds(&mut self, end: &[u8]) -> Result<(u32, Option<u32>), u32> {
        let min = self.number()?;
        let max = if self.eat(b",") {
            if self.peek().is_some_and(|b| b.is_ascii_digit()) {
                let max = self.number()?;
                if max < min {
                    return Err(BADBR);
                }
                Some(max)
            } else {
                None
            }
        } else {
            Some(min)
        };
        if self.eat(end) {
            return Ok((min, max));
        }
        let closes = self.text[self.at..].windows(end.len()).any(|w| w == end);
        Err(if closes { BADBR } else { EBRACE })
    }

    fn number(&mut self) -> Result<u32, u32> {
        let start = self.at;
        let mut n = 0u32;
        while let Some(b) = self.peek().filter(u8::is_ascii_digit) {
            n = n * 10 + u32::from(b - b'0');
            self.at += 1;
            if n > DUP_MAX {
                return Err(BADBR);
            }
        }
        if self.at == start { Err(BADBR) } else { Ok(n) }
    }

    /// A basic expression, up to `\)` or the end.
    fn basic(&mut self) -> Result<Node, u32> {
        let mut sequence = Vec::new();
        if self.eat(b"^") {
            sequence.push(Node::Bol);
        }
        let first = sequence.len();
        while self.peek().is_some() && !self.sees(b"\\)") {
            if self.sees(b"$") && (self.at + 1 == self.text.len() || self.text[self.at + 1..].starts_with(b"\\)")) {
                self.at += 1;
                sequence.push(Node::Eol);
                break;
            }
            let starred = sequence.len() == first;
            let piece = self.basic_piece(starred)?;
            sequence.push(piece);
        }
        if sequence.is_empty() {
            return Err(EMPTY);
        }
        Ok(Node::Sequence(sequence))
    }

    fn basic_piece(&mut self, first: bool) -> Result<Node, u32> {
        let b = self.text[self.at];
        self.at += 1;
        let atom = match b {
            b'\\' => {
                let b = self.peek().ok_or(EESCAPE)?;
                self.at += 1;
                match b {
                    b'(' => {
                        let node = if self.sees(b"\\)") {
                            self.nested(|_| Ok(Node::Sequence(Vec::new())))?
                        } else {
                            self.nested(Self::basic)?
                        };
                        if !self.eat(b"\\)") {
                            return Err(EPAREN);
                        }
                        node
                    }
                    b'{' => return Err(BADRPT),
                    b'}' => return Err(EPAREN),
                    b'1'..=b'9' => {
                        let index = usize::from(b - b'0');
                        if !self.closed.get(index - 1).copied().unwrap_or(false) {
                            return Err(ESUBREG);
                        }
                        self.backs = true;
                        Node::Back(index)
                    }
                    b => self.byte(b),
                }
            }
            b'.' => self.any(),
            b'[' => self.bracket()?,
            b'*' if !first => return Err(BADRPT),
            b => self.byte(b),
        };
        if self.eat(b"*") {
            return Ok(Node::Repeat(Box::new(atom), 0, None));
        }
        if self.eat(b"\\{") {
            let (min, max) = self.bounds(b"\\}")?;
            return Ok(Node::Repeat(Box::new(atom), min, max));
        }
        Ok(atom)
    }

    /// Behind a `[`.
    fn bracket(&mut self) -> Result<Node, u32> {
        if self.eat(b"[:<:]]") {
            return Ok(Node::WordStart);
        }
        if self.eat(b"[:>:]]") {
            return Ok(Node::WordEnd);
        }
        let negated = self.eat(b"^");
        let mut set = [false; 256];
        let mut first = true;
        loop {
            let b = self.peek().ok_or(EBRACK)?;
            if b == b']' && !first {
                self.at += 1;
                break;
            }
            first = false;
            if self.eat(b"[:") {
                let end = self.text[self.at..].iter().position(|b| *b == b':').ok_or(EBRACK)?;
                let name = &self.text[self.at..self.at + end];
                let of: fn(u8) -> bool = match name {
                    b"alnum" => |b| b.is_ascii_alphanumeric(),
                    b"alpha" => |b| b.is_ascii_alphabetic(),
                    b"blank" => |b| b == b' ' || b == b'\t',
                    b"cntrl" => |b| b.is_ascii_control(),
                    b"digit" => |b| b.is_ascii_digit(),
                    b"graph" => |b| b.is_ascii_graphic(),
                    b"lower" => |b| b.is_ascii_lowercase(),
                    b"print" => |b| b.is_ascii_graphic() || b == b' ',
                    b"punct" => |b| b.is_ascii_punctuation(),
                    b"space" => |b| b == b' ' || (9..=13).contains(&b),
                    b"upper" => |b| b.is_ascii_uppercase(),
                    b"xdigit" => |b| b.is_ascii_hexdigit(),
                    _ => return Err(ECTYPE),
                };
                self.at += end;
                if !self.eat(b":]") {
                    return Err(ECTYPE);
                }
                (0..=255u8).for_each(|b| set[b as usize] |= of(b));
                continue;
            }
            let low = self.bracket_byte()?;
            let mut high = low;
            if self.sees(b"-") && self.text.get(self.at + 1).is_some_and(|b| *b != b']') {
                self.at += 1;
                high = self.bracket_byte()?;
            }
            if low > high {
                return Err(ERANGE);
            }
            (low..=high).for_each(|b| set[b as usize] = true);
        }
        let Node::Set(mut set) = self.set(set) else { return Err(BADPAT) };
        if negated {
            set.iter_mut().for_each(|b| *b = !*b);
            if self.flags & NEWLINE != 0 {
                set[b'\n' as usize] = false;
            }
        }
        Ok(Node::Set(set))
    }

    fn bracket_byte(&mut self) -> Result<u8, u32> {
        for (open, close) in [(b"[.", b".]"), (b"[=", b"=]")] {
            if self.eat(open) {
                let b = self.peek().ok_or(EBRACK)?;
                self.at += 1;
                // Longer names of collating elements are those of control characters.
                return if self.eat(close) { Ok(b) } else { Err(3) };
            }
        }
        let b = self.peek().ok_or(EBRACK)?;
        self.at += 1;
        Ok(b)
    }
}

impl Regex {
    /// The program of `pattern`, or the error number of `regcomp`.
    pub fn new(pattern: &[u8], flags: u32) -> Result<Self, u32> {
        let mut p = Parser {
            text: pattern,
            at: 0,
            flags,
            groups: 0,
            closed: Vec::new(),
            backs: false,
            depth: 0,
        };
        let root = if flags & NOSPEC != 0 {
            if flags & EXTENDED != 0 {
                return Err(16);
            }
            if pattern.is_empty() {
                return Err(EMPTY);
            }
            Node::Sequence(pattern.iter().map(|b| p.byte(*b)).collect())
        } else {
            let root = if flags & EXTENDED != 0 { p.extended()? } else { p.basic()? };
            if p.at != pattern.len() {
                return Err(EPAREN);
            }
            root
        };
        let mut re = Self {
            ops: Vec::new(),
            groups: p.groups,
            backs: p.backs,
            flags,
        };
        re.emit(&root)?;
        re.push(Op::Match)?;
        Ok(re)
    }

    fn push(&mut self, op: Op) -> Result<usize, u32> {
        if self.ops.len() >= MAX_PROGRAM {
            return Err(ESPACE);
        }
        self.ops.push(op);
        Ok(self.ops.len() - 1)
    }

    fn emit(&mut self, node: &Node) -> Result<(), u32> {
        match node {
            Node::Set(set) => self.push(Op::Set(set.clone()))?,
            Node::Bol => self.push(Op::Bol)?,
            Node::Eol => self.push(Op::Eol)?,
            Node::WordStart => self.push(Op::WordStart)?,
            Node::WordEnd => self.push(Op::WordEnd)?,
            Node::Back(i) => self.push(Op::Back(*i))?,
            Node::Group(i, inner) => {
                self.push(Op::Save(2 * i))?;
                self.emit(inner)?;
                self.push(Op::Save(2 * i + 1))?
            }
            Node::Sequence(nodes) => return nodes.iter().try_for_each(|n| self.emit(n)),
            Node::Either(nodes) => {
                let mut jumps = Vec::new();
                for (i, n) in nodes.iter().enumerate() {
                    if i + 1 == nodes.len() {
                        self.emit(n)?;
                        break;
                    }
                    let split = self.push(Op::Split(0, 0))?;
                    self.emit(n)?;
                    jumps.push(self.push(Op::Jump(0))?);
                    self.ops[split] = Op::Split(split + 1, self.ops.len());
                }
                let end = self.ops.len();
                jumps.into_iter().for_each(|j| self.ops[j] = Op::Jump(end));
                return Ok(());
            }
            Node::Repeat(inner, min, max) => {
                for _ in 0..*min {
                    self.emit(inner)?;
                }
                let Some(max) = max else {
                    let split = self.push(Op::Split(0, 0))?;
                    self.emit(inner)?;
                    // Asked again behind the body, so that an empty turn counts and ends the loop.
                    let end = self.push(Op::Split(0, 0))? + 1;
                    self.ops[end - 1] = Op::Split(split + 1, end);
                    self.ops[split] = Op::Split(split + 1, end);
                    return Ok(());
                };
                let mut splits = Vec::new();
                for _ in *min..*max {
                    splits.push(self.push(Op::Split(0, 0))?);
                    self.emit(inner)?;
                }
                let end = self.ops.len();
                splits.into_iter().for_each(|s| self.ops[s] = Op::Split(s + 1, end));
                return Ok(());
            }
        };
        Ok(())
    }

    /// The places of the match in `text` and of its groups, or the error number of `regexec`.
    pub fn exec(&self, text: &[u8], flags: u32) -> Result<Vec<Option<(usize, usize)>>, u32> {
        let mut steps = 0;
        // A place in the program is worth trying once for each position, in this order.
        let mut seen = if self.backs {
            Vec::new()
        } else {
            let bits = self.ops.len() * (text.len() + 1);
            if bits > MAX_STEPS * 8 {
                return Err(ESPACE);
            }
            vec![0u64; bits / 64 + 1]
        };
        for start in 0..=text.len() {
            if let Some(found) = self.exec_at(text, start, flags, &mut seen, &mut steps)? {
                return Ok(found);
            }
        }
        Err(NOMATCH)
    }

    #[allow(clippy::type_complexity)]
    fn exec_at(
        &self,
        text: &[u8],
        start: usize,
        flags: u32,
        seen: &mut [u64],
        steps: &mut usize,
    ) -> Result<Option<Vec<Option<(usize, usize)>>>, u32> {
        enum Work {
            Run(usize, usize),
            /// Gives a group boundary its value back.
            Restore(usize, usize),
        }
        const NONE: usize = usize::MAX;
        let lines = self.flags & NEWLINE != 0;
        let mut saved = vec![NONE; 2 * self.groups + 2];
        let mut best: Option<(usize, Vec<usize>)> = None;
        let mut work = vec![Work::Run(0, start)];
        while let Some(next) = work.pop() {
            let (mut pc, mut at) = match next {
                Work::Run(pc, at) => (pc, at),
                Work::Restore(i, v) => {
                    saved[i] = v;
                    continue;
                }
            };
            loop {
                *steps += 1;
                if *steps > MAX_STEPS || work.len() > MAX_STEPS / 8 {
                    return Err(ESPACE);
                }
                if !seen.is_empty() {
                    let bit = pc * (text.len() + 1) + at;
                    if seen[bit / 64] & (1 << (bit % 64)) != 0 {
                        break;
                    }
                    seen[bit / 64] |= 1 << (bit % 64);
                }
                let before = at.checked_sub(1).map(|i| text[i]);
                let after = text.get(at).copied();
                let passes = match &self.ops[pc] {
                    Op::Set(set) => {
                        at += 1;
                        after.is_some_and(|b| set[b as usize])
                    }
                    Op::Bol => match before {
                        None => flags & NOTBOL == 0,
                        Some(b) => lines && b == b'\n',
                    },
                    Op::Eol => match after {
                        None => flags & NOTEOL == 0,
                        Some(b) => lines && b == b'\n',
                    },
                    Op::WordStart => !before.is_some_and(is_word) && after.is_some_and(is_word),
                    Op::WordEnd => before.is_some_and(is_word) && !after.is_some_and(is_word),
                    Op::Back(i) => {
                        let (from, to) = (saved[2 * i], saved[2 * i + 1]);
                        let same = from != NONE && to != NONE && {
                            let had = &text[from..to];
                            let here = &text[at..];
                            here.len() >= had.len()
                                && if self.flags & ICASE != 0 {
                                    here[..had.len()].eq_ignore_ascii_case(had)
                                } else {
                                    here.starts_with(had)
                                }
                        };
                        if same {
                            at += to - from;
                        }
                        same
                    }
                    Op::Save(i) => {
                        work.push(Work::Restore(*i, saved[*i]));
                        saved[*i] = at;
                        true
                    }
                    Op::Jump(to) => {
                        pc = *to;
                        continue;
                    }
                    Op::Split(a, b) => {
                        work.push(Work::Run(*b, at));
                        pc = *a;
                        continue;
                    }
                    Op::Match => {
                        if best.as_ref().is_none_or(|(end, _)| at > *end) {
                            best = Some((at, saved.clone()));
                        }
                        false
                    }
                };
                if !passes {
                    break;
                }
                pc += 1;
            }
        }
        Ok(best.map(|(end, saved)| {
            let group = |i: usize| (saved[2 * i] != NONE && saved[2 * i + 1] != NONE).then(|| (saved[2 * i], saved[2 * i + 1]));
            std::iter::once(Some((start, end))).chain((1..=self.groups).map(group)).collect()
        }))
    }
}

/// What `regerror` writes.
pub const fn message(error: u32) -> &'static str {
    match error {
        0 => "success",
        NOMATCH => "regexec() failed to match",
        BADPAT => "invalid regular expression",
        3 => "invalid collating element",
        ECTYPE => "invalid character class",
        EESCAPE => "trailing backslash (\\)",
        ESUBREG => "invalid backreference number",
        EBRACK => "brackets ([ ]) not balanced",
        EPAREN => "parentheses not balanced",
        EBRACE => "braces not balanced",
        BADBR => "invalid repetition count(s)",
        ERANGE => "invalid character range",
        ESPACE => "out of memory",
        BADRPT => "repetition-operator operand invalid",
        EMPTY => "empty (sub)expression",
        15 => "\"can't happen\" -- you found a bug",
        16 => "invalid argument to regex routine",
        _ => "*** unknown regexp error code ***",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The match as text, `error N` or `-`.
    fn run(pattern: &str, flags: u32, text: &str) -> String {
        let re = match Regex::new(pattern.as_bytes(), flags) {
            Ok(re) => re,
            Err(e) => return format!("error {e}"),
        };
        match re.exec(text.as_bytes(), 0) {
            Ok(m) => m.iter().map(|g| g.map_or("-", |(a, b)| &text[a..b])).collect::<Vec<_>>().join(","),
            Err(_) => "no".to_string(),
        }
    }

    #[test]
    fn basic_and_extended_expressions() {
        for (pattern, flags, text, expected) in [
            // The ones xhook and packers use.
            (".*\\.so$", 0, "/system/lib64/libart.so", "/system/lib64/libart.so"),
            (".*/libc.so$", 0, "/a/libcrypto.so", "no"),
            ("^/data/.*\\.dex$", 0, "/data/a.dex2", "no"),
            ("a+", 0, "aa+", "a+"),
            ("*a", 0, "x*a", "*a"),
            ("\\(a*\\)b\\1", 0, "aabaa", "aabaa,aa"),
            ("x\\{2,3\\}", 0, "xxxx", "xxx"),
            ("a|ab|abc", EXTENDED, "xabcd", "abc"),
            ("(a|ab)(c|bcd)", EXTENDED, "abcd", "abcd,a,bcd"),
            ("(a*)*", EXTENDED, "b", ","),
            ("([0-9]+)-([[:alpha:]]+)", EXTENDED, "x 12-ab3", "12-ab,12,ab"),
            ("HELLO", ICASE, "say hello", "hello"),
            ("^b$", EXTENDED | NEWLINE, "a\nb\nc", "b"),
            ("[]a-c]+", EXTENDED, "x]ab-", "]ab"),
            ("(a", EXTENDED, "", "error 8"),
            ("a**", EXTENDED, "", "error 13"),
            ("[b-a]", 0, "", "error 11"),
            ("\\(a\\)\\2", 0, "", "error 6"),
        ] {
            assert_eq!(run(pattern, flags, text), expected, "{pattern}");
        }
    }
}
