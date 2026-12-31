//! The program of the J machine: one table a chip, `LINE` then the chip's
//! instruction fields (offsets in place of addresses), and [`validate_rom`],
//! the static checks the memory and control argument leans on.
//!
//! The checker reads the TABLES (what a verifier pins) and decodes them; the
//! routine list beside them is only a claim about where routines and holes
//! are, and every part of it is checked against the tables.

use std::collections::{BTreeMap, HashMap, HashSet};

/// An offset from the frame base.
pub type Off = i64;

pub const CONST: usize = 0;
pub const BALU: usize = 1;
pub const XALU: usize = 2;
pub const HINT: usize = 3;
pub const PTR: usize = 4;
pub const COPY: usize = 5;
pub const PUBLIC: usize = 6;
pub const CTRL: usize = 7;
pub const CHIPS: usize = 8;
pub const NAMES: [&str; CHIPS] =
    ["CONST", "BALU", "XALU", "HINT", "PTR", "COPY", "PUBLIC", "CTRL"];
/// Instruction fields a chip fetches, past the line number. The extension
/// ALU's last two are its pointer slot's; a program without one leaves them out.
pub const FIELDS: [usize; CHIPS] = [5, 9, 12, 1, 5, 3, 2, 9];
pub const SLOT_FIELDS: usize = 2;

pub const ADD: usize = 0;
pub const SUB: usize = 1;
pub const MUL: usize = 2;
pub const DIV: usize = 3;
pub const MULADD: usize = 4;
pub const MULBASE: usize = 5;

/// Every line number is below this: far below p, where two numbers would be one
/// field element.
pub const LINE_LIMIT: u64 = 1 << 32;
/// Every address is below this.
pub const ADDR_LIMIT: i128 = 1 << 48;
/// The largest loop cap: `NMAX - N` is looked up in the 2^16 table.
pub const MAX_CAP: u64 = (1 << 16) - 1;

/// An instruction as the tables hold it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Const { out: Off, v: [u64; 4] },
    Balu { op: usize, a: Off, b: Off, c: Off, out: Off },
    Xalu { op: usize, a: Off, b: Off, c: Off, out: Off },
    /// The same with operand `a` read past the pointer that cell `p` holds.
    XaluAt { op: usize, p: Off, a: Off, b: Off, c: Off, out: Off },
    Hint { out: Off },
    /// Writes `X + k`, a pointer for reads at offsets `0 ..= hi`. X is the value
    /// of cell `r`, or the frame's own base when `None`.
    Ptr { r: Option<Off>, k: Off, hi: Off, w: Off },
    /// Copies the cell at `a` past the pointer that cell `p` holds.
    Copy { p: Off, a: Off, w: Off },
    Public { a: Off, index: u64 },
    Call { h: Off, first: u64, past: u64 },
    Loop { h: Off, s: Off, first: u64, past: u64, n: Off, ptr: Off, nmax: u64 },
}

/// A source line: a control line names its callee and the size of its hole.
#[derive(Clone, Copy, Debug)]
pub enum Src {
    I(Op),
    Call { h: Off, callee: usize },
    Loop { h: Off, s: Off, callee: usize, n: Off, ptr: Off, nmax: u64 },
}

/// One row of a chip's program table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RomLine {
    pub line: u64,
    /// Canonical field elements.
    pub f: Vec<u64>,
}

/// A block of addresses a routine leaves to the callee of `line`.
#[derive(Clone, Copy, Debug)]
pub struct Hole {
    pub line: u64,
    pub at: Off,
    pub size: Off,
}

#[derive(Clone, Debug)]
pub struct Routine {
    pub first: u64,
    pub len: u64,
    /// Cells read at `-1 ..= -n_args`.
    pub n_args: Off,
    /// Own cells and holes lie in `0 .. frame`.
    pub frame: Off,
    pub holes: Vec<Hole>,
}

impl Routine {
    pub fn past(&self) -> u64 {
        self.first + self.len
    }
}

#[derive(Clone, Debug)]
pub struct Rom {
    pub chips: [Vec<RomLine>; CHIPS],
    pub routines: Vec<Routine>,
    pub main: usize,
    pub fp0: u64,
    /// Whether the extension ALU has its pointer slot.
    pub slot: bool,
}

/// The Goldilocks prime.
pub const P: u64 = 0xFFFF_FFFF_0000_0001;

pub fn field(v: Off) -> u64 {
    if v < 0 { P - v.unsigned_abs() } else { v as u64 }
}

fn offset(v: u64) -> Off {
    if v > P / 2 { -((P - v) as i64) } else { v as i64 }
}

impl Op {
    /// The chip and the fields of the row.
    pub fn encode(&self) -> (usize, Vec<u64>) {
        let sel = |n: usize, op: usize| (0..n).map(move |i| u64::from(i == op));
        match *self {
            Op::Const { out, v } => (CONST, [vec![field(out)], v.to_vec()].concat()),
            Op::Balu { op, a, b, c, out } => (
                BALU,
                [a, b, c, out].map(field).into_iter().chain(sel(5, op)).collect(),
            ),
            Op::Xalu { op, a, b, c, out } => (
                XALU,
                [a, b, c, out].map(field).into_iter().chain(sel(6, op)).chain([0, 0]).collect(),
            ),
            Op::XaluAt { op, p, a, b, c, out } => (
                XALU,
                [a, b, c, out].map(field).into_iter().chain(sel(6, op)).chain([field(p), 1]).collect(),
            ),
            Op::Hint { out } => (HINT, vec![field(out)]),
            Op::Ptr { r, k, hi, w } => (
                PTR,
                vec![field(r.unwrap_or(0)), field(w), field(k), field(hi), u64::from(r.is_some())],
            ),
            Op::Copy { p, a, w } => (COPY, vec![field(p), field(a), field(w)]),
            Op::Public { a, index } => (PUBLIC, vec![field(a), index]),
            Op::Call { h, first, past } => {
                (CTRL, vec![1, 0, field(h), 0, first, past, 0, 0, 0])
            }
            Op::Loop { h, s, first, past, n, ptr, nmax } => (
                CTRL,
                vec![0, 1, field(h), field(s), first, past, field(n), field(ptr), nmax],
            ),
        }
    }

    /// A row's instruction; `None` for a row no instruction encodes to
    /// (selectors that are not one-hot, a flag that is not a bit, a field set
    /// that the row's kind does not use).
    pub fn decode(chip: usize, f: &[u64]) -> Option<Op> {
        if f.len() != *FIELDS.get(chip)? {
            return None;
        }
        let hot = |s: &[u64]| s.iter().position(|&v| v == 1);
        let o = |i: usize| offset(f[i]);
        let op = match chip {
            CONST => Op::Const { out: o(0), v: [f[1], f[2], f[3], f[4]] },
            BALU => Op::Balu { op: hot(&f[4..])?, a: o(0), b: o(1), c: o(2), out: o(3) },
            XALU => {
                let (op, a, b, c, out) = (hot(&f[4..10])?, o(0), o(1), o(2), o(3));
                if f[11] == 1 {
                    Op::XaluAt { op, p: o(10), a, b, c, out }
                } else {
                    Op::Xalu { op, a, b, c, out }
                }
            }
            HINT => Op::Hint { out: o(0) },
            PTR => Op::Ptr { r: (f[4] == 1).then(|| o(0)), k: o(2), hi: o(3), w: o(1) },
            COPY => Op::Copy { p: o(0), a: o(1), w: o(2) },
            PUBLIC => Op::Public { a: o(0), index: f[1] },
            CTRL if f[0] == 1 => Op::Call { h: o(2), first: f[4], past: f[5] },
            CTRL => Op::Loop {
                h: o(2),
                s: o(3),
                first: f[4],
                past: f[5],
                n: o(6),
                ptr: o(7),
                nmax: f[8],
            },
            _ => return None,
        };
        let unused_c = matches!(op, Op::Balu { op, c, .. } | Op::Xalu { op, c, .. } | Op::XaluAt { op, c, .. }
            if op != MULADD && c != 0);
        (!unused_c && op.encode() == (chip, f.to_vec())).then_some(op)
    }

    /// The fixed offsets this line reads.
    pub fn reads(&self) -> Vec<Off> {
        match *self {
            Op::Const { .. } | Op::Hint { .. } | Op::Call { .. } => vec![],
            Op::Balu { op, a, b, c, .. } | Op::Xalu { op, a, b, c, .. } => {
                if op == MULADD { vec![a, b, c] } else { vec![a, b] }
            }
            Op::XaluAt { op, p, b, c, .. } => {
                if op == MULADD { vec![p, b, c] } else { vec![p, b] }
            }
            Op::Ptr { r, .. } => r.into_iter().collect(),
            Op::Copy { p, .. } => vec![p],
            Op::Public { a, .. } => vec![a],
            Op::Loop { n, .. } => vec![n],
        }
    }

    /// The pointer cell this line reads through, and the offset past it.
    pub fn through(&self) -> Option<(Off, Off)> {
        match *self {
            Op::Copy { p, a, .. } | Op::XaluAt { p, a, .. } => Some((p, a)),
            _ => None,
        }
    }

    /// The offsets this line writes in its own frame, outside its hole.
    pub fn writes(&self) -> Vec<Off> {
        match *self {
            Op::Const { out, .. }
            | Op::Balu { out, .. }
            | Op::Xalu { out, .. }
            | Op::XaluAt { out, .. }
            | Op::Hint { out } => vec![out],
            Op::Ptr { w, .. } | Op::Copy { w, .. } => vec![w],
            Op::Public { .. } | Op::Call { .. } => vec![],
            Op::Loop { ptr, .. } => vec![ptr],
        }
    }

    fn target(&self) -> Option<(u64, u64)> {
        match *self {
            Op::Call { first, past, .. } | Op::Loop { first, past, .. } => Some((first, past)),
            _ => None,
        }
    }
}

/// A routine's source: its arguments and its lines.
#[derive(Clone, Debug)]
pub struct Source {
    pub n_args: Off,
    pub lines: Vec<Src>,
}

/// Numbers the lines (one number free after each routine: "past the last
/// line"), sizes the frames, and writes the tables. Checks nothing.
/// `sources[i]` may call any routine whose frame is sized before its own: a
/// callee's index is higher than its caller's.
pub fn layout(sources: &[Source], fp0: u64) -> Rom {
    let mut first = 1u64;
    let mut routines: Vec<Routine> = sources
        .iter()
        .map(|s| {
            let len = s.lines.len() as u64;
            let r = Routine { first, len, n_args: s.n_args, frame: 0, holes: vec![] };
            first += len + 1;
            r
        })
        .collect();
    let mut chips: [Vec<RomLine>; CHIPS] = Default::default();
    for (k, s) in sources.iter().enumerate().rev() {
        let mut frame = 0;
        let mut holes = vec![];
        for (i, src) in s.lines.iter().enumerate() {
            let line = routines[k].first + i as u64;
            let op = match *src {
                Src::I(op) => op,
                Src::Call { h, callee } => {
                    let q = &routines[callee];
                    holes.push(Hole { line, at: h, size: q.frame });
                    Op::Call { h, first: q.first, past: q.past() }
                }
                Src::Loop { h, s, callee, n, ptr, nmax } => {
                    let q = &routines[callee];
                    holes.push(Hole { line, at: h, size: s * nmax as Off });
                    Op::Loop { h, s, first: q.first, past: q.past(), n, ptr, nmax }
                }
            };
            for w in op.writes() {
                frame = frame.max(w + 1);
            }
            let (chip, f) = op.encode();
            chips[chip].push(RomLine { line, f });
        }
        for h in &holes {
            frame = frame.max(h.at + h.size);
        }
        routines[k].frame = frame;
        routines[k].holes = holes;
    }
    for c in &mut chips {
        c.sort_by_key(|l| l.line);
    }
    let slot = sources.iter().flat_map(|s| &s.lines).any(|l| matches!(l, Src::I(Op::XaluAt { .. })));
    Rom { chips, routines, main: 0, fp0, slot }
}

/// Why a program is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RomError {
    /// A line number at or above 2^32, or a field at or above p. The proof holds
    /// both reduced mod p, so the rules below would speak of other values.
    OutOfField { line: u64 },
    /// A row no instruction encodes to.
    Malformed { line: u64 },
    /// A line number in two rows, of one chip or of two.
    LineTwice { line: u64 },
    /// A routine's line that no chip holds, or a line in no routine.
    LineMissing { line: u64 },
    /// The number after a routine's last line is a line.
    PastEndUsed { line: u64 },
    /// A control line whose target is no routine's first line and end.
    BadTarget { line: u64 },
    /// Two slots of a routine write one offset.
    DoubleWrite { routine: usize, off: Off },
    /// An own cell, an argument or a hole meets another, or leaves the frame.
    Overlap { routine: usize, off: Off },
    /// A callee's frame, or a loop's passes, do not fit the hole.
    HoleTooSmall { line: u64 },
    /// A stride below the body's arguments and frame.
    StrideTooSmall { line: u64 },
    /// A loop's cap is 0 or past the range table.
    BadCap { line: u64 },
    CallCycle { routine: usize },
    /// A loop whose exit pointer's cell is not above the loop's hole.
    ExitPointerLow { line: u64 },
    /// An address at or above 2^48, or at or below 0.
    AddressRange,
    /// A read offset not below every offset its line writes.
    ReadNotBelowWrite { line: u64, off: Off },
    /// A read of a cell that some run of the routine finds unwritten.
    NoWriter { line: u64, off: Off },
    /// A quotient, of either ALU, that something reads, or that a read at a
    /// computed address may reach, whose numerator is not a nonzero constant.
    FreeQuotient { line: u64 },
    /// A copy whose pointer cell is, at some call site, written by a line that
    /// is neither a pointer line nor a loop.
    NotAPointer { line: u64 },
    /// An offset below 0 or past what the pointer was checked for; a pointer
    /// that can reach its own cell on every run.
    PointerReach { line: u64 },
    /// A public word outside `main`, or an index published twice.
    BadPublic { line: u64 },
}

/// A cell as the program knows it, whatever the frame.
#[derive(Clone, Copy, Debug)]
enum Cell {
    /// Offset `.1` of routine `.0`.
    Of(usize, Off),
    /// The pointer to its owner that a pass of loop line `.1`, in routine `.0`,
    /// finds below its frame.
    Owner(usize, u64),
}

struct Checked<'a> {
    rom: &'a Rom,
    ops: BTreeMap<u64, Op>,
    /// Per routine: offset written in its frame -> line.
    writes: Vec<HashMap<Off, u64>>,
    /// Per routine: (caller, line) of every control line that enters it.
    sites: Vec<Vec<(usize, u64)>>,
    index: HashMap<(u64, u64), usize>,
}

impl Checked<'_> {
    fn lines(&self, r: usize) -> impl Iterator<Item = (u64, Op)> + '_ {
        let q = &self.rom.routines[r];
        self.ops.range(q.first..q.past()).map(|(l, op)| (*l, *op))
    }

    fn callee(&self, op: &Op) -> Option<usize> {
        self.index.get(&op.target()?).copied()
    }

    /// Every cell a run of `r` can find at `off`; `None` when some run finds no
    /// writer there. The call graph has no cycle and each step goes one level
    /// up or down, so this ends.
    fn resolve(&self, r: usize, off: Off) -> Option<Vec<Cell>> {
        if off >= 0 {
            if self.writes[r].contains_key(&off) {
                return Some(vec![Cell::Of(r, off)]);
            }
            // A result: a cell of a called routine. A loop's passes are not
            // reached by a fixed offset (how many ran is known at run time).
            return self.lines(r).find_map(|(_, op)| match op {
                Op::Call { h, .. } => {
                    let q = self.callee(&op)?;
                    let inside = off >= h && off - h < self.rom.routines[q].frame;
                    inside.then(|| self.resolve(q, off - h)).flatten()
                }
                _ => None,
            });
        }
        if self.sites[r].is_empty() {
            return None;
        }
        let mut out = vec![];
        for &(caller, line) in &self.sites[r] {
            match self.ops[&line] {
                Op::Call { h, .. } if off >= -self.rom.routines[r].n_args => {
                    out.extend(self.resolve_own(caller, h + off)?);
                }
                Op::Loop { .. } if off == -1 => out.push(Cell::Owner(caller, line)),
                // A carried value: the owner's start for the first pass, the
                // pass before for the others.
                Op::Loop { h, s, .. } if off + s >= 0 => {
                    out.extend(self.resolve_own(caller, h + off)?);
                    out.extend(self.resolve(r, off + s)?);
                }
                _ => return None,
            }
        }
        Some(out)
    }

    fn resolve_own(&self, r: usize, off: Off) -> Option<Vec<Cell>> {
        (off >= 0).then(|| self.resolve(r, off)).flatten()
    }

    /// What a copy at offset `a` past the pointer in `cell` can read: `Ok(None)`
    /// for a pointer line's (any cell below the pointer's own), else the cells.
    ///
    /// Everything a pointer reaches lies below the pointer's own cell. A pointer
    /// line proves it on its row, for the offsets `0 ..= hi`. The two pointers a
    /// loop writes have no such row, so the program must show it:
    /// - a pass's pointer to its owner sits in the hole and points at the
    ///   owner's frame: offsets below the hole's first cell, checked here;
    /// - the exit pointer points at the last pass, inside the hole: it sits above
    ///   the hole, checked on the loop's line, and the offset is a cell of the
    ///   pass, checked here by its writer.
    fn reach(&self, cell: Cell, a: Off, line: u64) -> Result<Option<Vec<Cell>>, RomError> {
        let far = RomError::PointerReach { line };
        let unwritten = RomError::NoWriter { line, off: a };
        if a < 0 {
            return Err(far);
        }
        match cell {
            Cell::Of(q, off) => match self.ops[&self.writes[q][&off]] {
                Op::Ptr { hi, .. } => if a <= hi { Ok(None) } else { Err(far) },
                op @ Op::Loop { h, s, .. } => {
                    let body = self.callee(&op).ok_or(far)?;
                    // The last pass's cell, or with no pass the start below it.
                    let mut cells = self.resolve(body, a).ok_or(unwritten)?;
                    cells.extend(self.resolve_own(q, h - s + a).ok_or(unwritten)?);
                    Ok(Some(cells))
                }
                _ => Err(RomError::NotAPointer { line }),
            },
            Cell::Owner(q, at) => {
                let Op::Loop { h, .. } = self.ops[&at] else { return Err(far) };
                if a >= h - 1 {
                    return Err(far);
                }
                self.resolve(q, a).ok_or(unwritten).map(Some)
            }
        }
    }
}

/// Every static rule of the memory and control argument, on the tables. The
/// first rule broken.
pub fn validate_rom(rom: &Rom) -> Result<(), RomError> {
    check(rom, &mut Err)
}

/// Every rule `rom` breaks, as far as the checker can go on: it stops where the
/// lines do not make routines, and at a cycle of calls.
pub fn broken_rules(rom: &Rom) -> Vec<RomError> {
    let mut all = vec![];
    let _ = check(rom, &mut |e| {
        all.push(e);
        Ok(())
    });
    all
}

/// Hands each broken rule to `bad`, which stops the check with an error or lets
/// it go on. Every `return Ok(())` before the end follows a call of `bad`.
fn check(
    rom: &Rom,
    bad: &mut dyn FnMut(RomError) -> Result<(), RomError>,
) -> Result<(), RomError> {
    // Lines: each in one row of one chip, each row an instruction.
    let mut ops: BTreeMap<u64, Op> = BTreeMap::new();
    for (chip, rows) in rom.chips.iter().enumerate() {
        for row in rows {
            let line = row.line;
            if line >= LINE_LIMIT || row.f.iter().any(|&v| v >= P) {
                bad(RomError::OutOfField { line })?;
            }
            let f: Vec<u64> = row.f.iter().map(|v| v % P).collect();
            let Some(op) = Op::decode(chip, &f)
                .filter(|op| rom.slot || !matches!(op, Op::XaluAt { .. }))
            else {
                bad(RomError::Malformed { line })?;
                continue;
            };
            if ops.contains_key(&line) {
                bad(RomError::LineTwice { line })?;
                continue;
            }
            ops.insert(line, op);
        }
    }
    let mut index = HashMap::new();
    let mut owner = HashSet::new();
    for (k, r) in rom.routines.iter().enumerate() {
        if r.first.checked_add(r.len).is_none_or(|past| past >= LINE_LIMIT) {
            bad(RomError::OutOfField { line: r.first })?;
            if r.first.checked_add(r.len).is_none() {
                return Ok(());
            }
        }
        if r.len == 0 || r.first == 0 {
            bad(RomError::LineMissing { line: r.first })?;
            return Ok(());
        }
        for line in r.first..r.past() {
            if !ops.contains_key(&line) || !owner.insert(line) {
                bad(RomError::LineMissing { line })?;
                return Ok(());
            }
        }
        if ops.contains_key(&r.past()) {
            bad(RomError::PastEndUsed { line: r.past() })?;
        }
        index.insert((r.first, r.past()), k);
    }
    if let Some(&line) = ops.keys().find(|l| !owner.contains(l)) {
        bad(RomError::LineMissing { line })?;
        return Ok(());
    }

    let n = rom.routines.len();
    let mut c = Checked { rom, ops, writes: vec![HashMap::new(); n], sites: vec![vec![]; n], index };
    for r in 0..n {
        for (line, op) in c.lines(r).collect::<Vec<_>>() {
            if op.target().is_some() {
                match c.callee(&op) {
                    Some(q) => c.sites[q].push((r, line)),
                    None => bad(RomError::BadTarget { line })?,
                }
            }
        }
    }

    // The call graph.
    let mut state = vec![0u8; n];
    fn visit(c: &Checked<'_>, r: usize, state: &mut [u8]) -> Result<(), RomError> {
        match state[r] {
            2 => return Ok(()),
            1 => return Err(RomError::CallCycle { routine: r }),
            _ => {}
        }
        state[r] = 1;
        for (_, op) in c.lines(r) {
            if let Some(q) = c.callee(&op) {
                visit(c, q, state)?;
            }
        }
        state[r] = 2;
        Ok(())
    }
    for r in 0..n {
        if let Err(e) = visit(&c, r, &mut state) {
            bad(e)?;
            return Ok(());
        }
    }

    // Addresses: the boot frame holds every other one.
    let main = &rom.routines[rom.main];
    let top = i128::from(rom.fp0) + i128::from(main.frame);
    if rom.fp0 == 0 || main.n_args != 0 || top > ADDR_LIMIT {
        bad(RomError::AddressRange)?;
    }

    // Each frame: own cells, arguments, holes.
    for r in 0..n {
        let q = &rom.routines[r];
        if q.n_args < 0 || q.frame < 0 || i128::from(q.frame) > ADDR_LIMIT {
            bad(RomError::AddressRange)?;
        }
        let lines: Vec<(u64, Op)> = c.lines(r).collect();
        for (line, op) in &lines {
            for w in op.writes() {
                if !(0..q.frame).contains(&w) {
                    bad(RomError::Overlap { routine: r, off: w })?;
                }
                if c.writes[r].insert(w, *line).is_some() {
                    bad(RomError::DoubleWrite { routine: r, off: w })?;
                }
            }
        }
        // Each control line's hole, as the cells the callee side may write.
        let mut spans: Vec<(Off, Off)> = vec![];
        let mut listed = 0;
        for (line, op) in &lines {
            let Some(k) = c.callee(op) else { continue };
            let callee = &rom.routines[k];
            let line = *line;
            let mut mine = q.holes.iter().filter(|h| h.line == line);
            let (Some(hole), None) = (mine.next(), mine.next()) else {
                bad(RomError::HoleTooSmall { line })?;
                continue;
            };
            listed += 1;
            let size = i128::from(hole.size);
            let end = i128::from(hole.at) + size;
            let (from, need) = match *op {
                Op::Call { h, .. } if h == hole.at => (h, i128::from(callee.frame)),
                Op::Loop { h, s, nmax, ptr, .. } if h == hole.at => {
                    // The control chip writes each pass's owner pointer at -1.
                    let args = i128::from(callee.n_args.max(1));
                    if i128::from(s) < args + i128::from(callee.frame) {
                        bad(RomError::StrideTooSmall { line })?;
                    }
                    if nmax == 0 || nmax > MAX_CAP {
                        bad(RomError::BadCap { line })?;
                    }
                    if i128::from(ptr) < i128::from(h) + i128::from(s) * i128::from(nmax) {
                        bad(RomError::ExitPointerLow { line })?;
                    }
                    (h - 1, i128::from(s) * i128::from(nmax))
                }
                _ => {
                    bad(RomError::HoleTooSmall { line })?;
                    continue;
                }
            };
            if size < need {
                bad(RomError::HoleTooSmall { line })?;
            }
            if from < 0 || end > i128::from(q.frame) {
                bad(RomError::Overlap { routine: r, off: from })?;
            }
            spans.push((from, end as Off));
        }
        if q.holes.len() != listed {
            bad(RomError::Overlap { routine: r, off: 0 })?;
        }
        spans.sort_unstable();
        if let Some(w) = spans.windows(2).find(|w| w[1].0 < w[0].1) {
            bad(RomError::Overlap { routine: r, off: w[1].0 })?;
        }
        for &w in c.writes[r].keys() {
            if spans.iter().any(|&(from, end)| (from..end).contains(&w)) {
                bad(RomError::Overlap { routine: r, off: w })?;
            }
        }
    }

    // Reads: below the line's writes, and of a cell every run writes.
    let mut read: HashSet<(usize, Off)> = HashSet::new();
    let mut note = |cells: Vec<Cell>| {
        read.extend(cells.iter().filter_map(|c| match *c {
            Cell::Of(q, off) => Some((q, off)),
            Cell::Owner(..) => None,
        }));
    };
    let mut computed = false;
    let mut published = HashSet::new();
    for r in 0..n {
        for (line, op) in c.lines(r) {
            let mut writes = op.writes();
            if let Op::Loop { h, .. } = op {
                writes.push(h - 1);
            }
            for off in op.reads() {
                if writes.iter().any(|&w| off >= w) {
                    bad(RomError::ReadNotBelowWrite { line, off })?;
                }
                match c.resolve(r, off) {
                    Some(cells) => note(cells),
                    None => bad(RomError::NoWriter { line, off })?,
                }
            }
            // A pointer cell with no writer was reported as a read just above.
            if let Some((p, a)) = op.through() {
                for cell in c.resolve(r, p).unwrap_or_default() {
                    match c.reach(cell, a, line) {
                        Ok(Some(cells)) => note(cells),
                        Ok(None) => computed = true,
                        Err(e) => bad(e)?,
                    }
                }
            }
            if let Op::Ptr { r: base, k, hi, w } = op {
                let small = |v: Off| i128::from(v).abs() < ADDR_LIMIT;
                if hi < 0 || !small(hi) || !small(k) || (base.is_none() && k + hi >= w) {
                    bad(RomError::PointerReach { line })?;
                }
            }
            if let Op::Public { index, .. } = op
                && (r != rom.main || !published.insert(index))
            {
                bad(RomError::BadPublic { line })?;
            }
        }
    }
    // Quotients: `b * out = a` holds for any `out` at 0/0, on both ALUs.
    for r in 0..n {
        for (line, op) in c.lines(r) {
            // The numerator's cell, and how many of its lanes the ALU reads.
            let (numerator, lanes, out) = match op {
                Op::Balu { op: DIV, a, out, .. } => (c.writes[r].get(&a), 1, out),
                Op::Xalu { op: DIV, a, out, .. } => (c.writes[r].get(&a), 3, out),
                Op::XaluAt { op: DIV, out, .. } => (None, 3, out),
                _ => continue,
            };
            let constant = numerator.is_some_and(
                |l| matches!(c.ops[l], Op::Const { v, .. } if v[..lanes].iter().any(|&x| x != 0)),
            );
            if !constant && (computed || read.contains(&(r, out))) {
                bad(RomError::FreeQuotient { line })?;
            }
        }
    }
    Ok(())
}
