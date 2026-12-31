//! The interpreter: one run of a program as rows by chip, then the trace with
//! every witness count set to what balances.
//!
//! A forger's run is the same interpreter with a [`Bend`]: a read that takes
//! another value, a loop with another schedule. Everything after the bend is
//! recomputed from it, so a forged trace breaks one rule and no other.

use std::collections::HashMap;

use math::field::element::FieldElement;
use rayon::prelude::*;
use stark::lookup::Multiplicity;

use super::air::{
    self, E, FE, FETCH, Key, MEM, RANGE, RANGE_AT, ROM_AT, Trace, Word, c, canon, real_cols, times,
    transpose, value,
};
use super::rom::{
    ADD, CHIPS, CONST, COPY, CTRL, DIV, HINT, MUL, MULADD, MULBASE, Op, PUBLIC, Rom,
    SUB, XALU, field,
};
use crate::lfm::chips::{balu, const_, hint, public, xalu};

/// One chip's rows, row after row.
#[derive(Clone)]
pub struct Rows {
    pub width: usize,
    pub data: Vec<FE>,
}

impl Rows {
    pub fn len(&self) -> usize {
        self.data.len() / self.width
    }
    pub fn row(&self, r: usize) -> &[FE] {
        &self.data[r * self.width..(r + 1) * self.width]
    }
    pub fn row_mut(&mut self, r: usize) -> &mut [FE] {
        &mut self.data[r * self.width..(r + 1) * self.width]
    }
    pub fn push(&mut self, row: &[FE]) {
        assert_eq!(row.len(), self.width);
        self.data.extend_from_slice(row);
    }
    pub fn remove(&mut self, r: usize) {
        self.data.drain(r * self.width..(r + 1) * self.width);
    }
}

/// A run: the rows by chip, and the words it published, by index.
#[derive(Clone)]
pub struct Run {
    pub rows: [Rows; CHIPS],
    pub words: Vec<Word>,
}

impl Run {
    /// The rows of `chip` with line in `lines` under frame `fp`.
    pub fn at(&self, chip: usize, lines: std::ops::Range<u64>, fp: u64) -> Vec<usize> {
        let (pc, rows) = (c::PC[chip], &self.rows[chip]);
        (0..rows.len())
            .filter(|&r| {
                let row = rows.row(r);
                lines.contains(&canon(&row[pc])) && canon(&row[pc + 1]) == fp
            })
            .collect()
    }

    /// The one row of `line` under `fp`.
    pub fn one(&self, chip: usize, line: u64, fp: u64) -> usize {
        let at = self.at(chip, line..line + 1, fp);
        assert_eq!(at.len(), 1, "line {line} at {fp}: {} rows", at.len());
        at[0]
    }
}

/// Where a value is read: the line, its frame, the operand.
#[derive(Clone, Copy, Debug)]
pub struct Site {
    pub line: u64,
    pub fp: u64,
    pub slot: usize,
}

/// [`Site::slot`] of an extension-ALU line's pointer.
pub const POINTER: usize = 3;

type ReadBend<'a> = dyn Fn(Site, u64, Option<Word>) -> Option<Word> + 'a;
type LoopBend<'a> = dyn Fn(u64, u64) -> Option<(Vec<u64>, u64)> + 'a;

/// How a forger's run departs from the program's.
#[derive(Default, Clone, Copy)]
pub struct Bend<'a> {
    /// `(site, address, the cell's word)` -> the word read instead.
    pub read: Option<&'a ReadBend<'a>>,
    /// `(loop line, N)` -> passes left at each pass that runs, and at the end.
    pub passes: Option<&'a LoopBend<'a>>,
    /// A pointer that reaches its own cell or above: limbs that satisfy the
    /// row's equation (and leave 16 bits), or limbs in range that do not.
    pub limbs_out_of_range: bool,
}

struct Machine<'a> {
    rom: &'a Rom,
    ops: Vec<Option<Op>>,
    cells: Vec<Option<Word>>,
    hints: std::slice::Iter<'a, Word>,
    rows: [Rows; CHIPS],
    words: Vec<Word>,
    bend: Option<Bend<'a>>,
}

fn ext(w: &[u64]) -> FieldElement<E> {
    FieldElement::<E>::new([FE::from(w[0]), FE::from(w[1]), FE::from(w[2])])
}

fn lanes(e: &FieldElement<E>) -> Word {
    let v = e.value();
    [canon(&v[0]), canon(&v[1]), canon(&v[2]), 0]
}

fn plus(fp: u64, off: i64) -> u64 {
    canon(&(FE::from(fp) + FE::from(field(off))))
}

impl Machine<'_> {
    fn write(&mut self, a: u64, w: Word) -> Result<(), String> {
        let k = a.wrapping_sub(self.rom.fp0) as usize;
        let cell = self.cells.get_mut(k).ok_or(format!("write outside the frames: {a}"))?;
        if cell.is_some() && self.bend.is_none() {
            return Err(format!("cell {a} written twice"));
        }
        *cell = Some(w);
        Ok(())
    }

    fn read(&self, line: u64, fp: u64, slot: usize, a: u64) -> Result<Word, String> {
        let held = self.cells.get(a.wrapping_sub(self.rom.fp0) as usize).copied().flatten();
        let bent = self
            .bend
            .and_then(|b| b.read)
            .and_then(|f| f(Site { line, fp, slot }, a, held));
        bent.or(held).ok_or(format!("line {line} at {fp}: cell {a} was never written"))
    }

    /// A base value: the word's other lanes are 0.
    fn base(&self, line: u64, fp: u64, slot: usize, a: u64) -> Result<u64, String> {
        match self.read(line, fp, slot, a)? {
            [v, 0, 0, 0] => Ok(v),
            w => Err(format!("line {line}: {w:?} read as a base value")),
        }
    }

    fn emit(&mut self, chip: usize, line: u64, fp: u64, set: &[(usize, u64)]) {
        let rows = &mut self.rows[chip];
        let at = rows.data.len();
        rows.data.resize(at + rows.width, FE::zero());
        let row = &mut rows.data[at..];
        for &(k, v) in set {
            row[k] = FE::from(v);
        }
        row[c::PC[chip]] = FE::from(line);
        row[c::PC[chip] + 1] = FE::from(fp);
    }

    fn routine(&mut self, r: usize, fp: u64) -> Result<(), String> {
        let q = &self.rom.routines[r];
        for line in q.first..q.past() {
            self.line(line, fp)?;
        }
        Ok(())
    }

    fn callee(&self, first: u64) -> usize {
        self.rom.routines.iter().position(|q| q.first == first).expect("a checked target")
    }

    fn line(&mut self, line: u64, fp: u64) -> Result<(), String> {
        let op = self.ops[line as usize].expect("a checked line");
        let (chip, f) = op.encode();
        // The fetched fields sit in the chip's leading columns.
        let mut set: Vec<(usize, u64)> = f.iter().copied().enumerate().collect();
        match op {
            Op::Const { out, v } => {
                self.write(plus(fp, out), v)?;
                set.push((c::CONST_REAL, 1));
            }
            Op::Hint { out } => {
                let w = *self.hints.next().ok_or("no hint left")?;
                self.write(plus(fp, out), w)?;
                set.extend((0..4).map(|k| (hint::cols::V0 + k, w[k])));
                set.push((c::HINT_REAL, 1));
            }
            Op::Balu { op, a, b, c: cc, out } => {
                let x = FE::from(self.base(line, fp, 0, plus(fp, a))?);
                let y = FE::from(self.base(line, fp, 1, plus(fp, b))?);
                let mut z = FE::zero();
                if op == MULADD {
                    z = FE::from(self.base(line, fp, 2, plus(fp, cc))?);
                }
                let v = match op {
                    ADD => x + y,
                    SUB => x - y,
                    MUL => x * y,
                    DIV => x * y.inv().map_err(|_| "a division by 0")?,
                    _ => x * y + z,
                };
                let v = canon(&v);
                self.write(plus(fp, out), [v, 0, 0, 0])?;
                use balu::cols as l;
                set.extend([(l::A, canon(&x)), (l::B, canon(&y)), (l::C, canon(&z)), (l::OUT, v)]);
            }
            Op::Xalu { op, a, b, c: cc, out } | Op::XaluAt { op, a, b, c: cc, out, .. } => {
                use c::slot as s;
                // The last two fields have their columns after PC and FP.
                set.truncate(xalu::cols::MULT);
                let mut q = fp;
                if let Some((p, _)) = self.ops[line as usize].and_then(|op| op.through()) {
                    q = self.base(line, fp, POINTER, plus(fp, p))?;
                    set.extend([(s::OFF_P, field(p)), (s::IS_PTR, 1)]);
                }
                set.push((s::Q, q));
                let x = self.read(line, fp, 0, plus(q, a))?;
                let y = self.read(line, fp, 1, plus(fp, b))?;
                let mut z = [0; 4];
                if op == MULADD {
                    z = self.read(line, fp, 2, plus(fp, cc))?;
                }
                if x[3] != 0 || y[3] != 0 || z[3] != 0 || (op == MULBASE && y[1..] != [0; 3]) {
                    return Err(format!("line {line}: a word read as an extension value"));
                }
                let (ex, ey) = (ext(&x), ext(&y));
                let v = match op {
                    ADD => ex + ey,
                    SUB => ex - ey,
                    DIV => ex * ey.inv().map_err(|_| "a division by 0")?,
                    MULADD => ex * ey + ext(&z),
                    _ => ex * ey,
                };
                let v = lanes(&v);
                self.write(plus(fp, out), v)?;
                use xalu::cols as l;
                for k in 0..3 {
                    set.extend([
                        (l::A0 + k, x[k]),
                        (l::B0 + k, y[k]),
                        (l::C0 + k, z[k]),
                        (l::OUT0 + k, v[k]),
                    ]);
                }
            }
            Op::Ptr { r, k, hi, w } => {
                use c::ptr as l;
                set = f.iter().enumerate().map(|(k, v)| (l::OFF_R + k, *v)).collect();
                let x = match r {
                    Some(r) => self.base(line, fp, 0, plus(fp, r))?,
                    None => fp,
                };
                let own = plus(fp, w);
                self.write(own, [plus(x, k), 0, 0, 0])?;
                let far = plus(plus(x, k), hi);
                let bent = self.bend.is_some_and(|b| b.limbs_out_of_range);
                let d = FE::from(own) - FE::one() - FE::from(far);
                let n = canon(&d);
                let d = if n < 1 << 48 {
                    [n & 0xFFFF, (n >> 16) & 0xFFFF, n >> 32]
                } else if self.bend.is_none() {
                    return Err(format!("line {line} at {fp}: a pointer at {own} reaches {far}"));
                } else if bent {
                    let high = FE::from(1u64 << 32).inv().expect("not 0");
                    [0, 0, canon(&(d * high))]
                } else {
                    [0; 3]
                };
                set.extend([(l::IS_REAL, 1), (l::X, x)]);
                set.extend((0..3).map(|k| (l::D0 + k, d[k])));
            }
            Op::Copy { p, a, w } => {
                use c::copy as l;
                set = f.iter().enumerate().map(|(k, v)| (l::OFF_P + k, *v)).collect();
                let q = self.base(line, fp, 0, plus(fp, p))?;
                let v = self.read(line, fp, 1, plus(q, a))?;
                self.write(plus(fp, w), v)?;
                set.extend([(l::IS_REAL, 1), (l::Q, q)]);
                set.extend((0..4).map(|k| (l::V0 + k, v[k])));
            }
            Op::Public { a, index } => {
                let v = self.read(line, fp, 0, plus(fp, a))?;
                let i = index as usize;
                self.words.resize(self.words.len().max(i + 1), [0; 4]);
                self.words[i] = v;
                set.push((c::PUBLIC_REAL, 1));
                set.extend((0..4).map(|k| (public::cols::V0 + k, v[k])));
            }
            Op::Call { h, first, .. } => {
                self.control(line, fp, c::ctrl::CALL, 0, 0);
                self.routine(self.callee(first), plus(fp, h))?;
                return Ok(());
            }
            Op::Loop { h, s, first, n: off_n, ptr, nmax, .. } => {
                use c::ctrl as l;
                let n = self.base(line, fp, 0, plus(fp, off_n))?;
                if n > nmax && self.bend.is_none() {
                    return Err(format!("line {line}: {n} passes, at most {nmax}"));
                }
                let (left, end) = self
                    .bend
                    .and_then(|b| b.passes)
                    .and_then(|f| f(line, n))
                    .unwrap_or_else(|| ((1..=n).rev().collect(), 0));
                let q = self.callee(first);
                let mut prev = plus(fp, h - s);
                self.control(line, fp, l::ENTER, n, 0);
                for n in left {
                    self.control(line, fp, l::ITER, n, prev);
                    prev = plus(prev, s);
                    self.write(plus(prev, -1), [fp, 0, 0, 0])?;
                    self.routine(q, prev)?;
                }
                self.control(line, fp, l::EXIT, end, prev);
                self.write(plus(fp, ptr), [prev, 0, 0, 0])?;
                return Ok(());
            }
        }
        self.emit(chip, line, fp, &set);
        Ok(())
    }

    fn control(&mut self, line: u64, fp: u64, kind: usize, n: u64, prev: u64) {
        use c::ctrl as l;
        let (_, f) = self.ops[line as usize].expect("a checked line").encode();
        let mut set = vec![(kind, 1), (l::N, n), (l::PREV, prev)];
        set.extend((0..7).map(|k| (l::H + k, f[2 + k])));
        self.emit(CTRL, line, fp, &set);
    }
}

/// Runs `rom` on `hints`, bent or not.
pub fn run(rom: &Rom, hints: &[Word], bend: Option<Bend<'_>>) -> Result<Run, String> {
    let last = rom.routines.iter().map(|q| q.past()).max().unwrap_or(0);
    let mut ops = vec![None; last as usize + 1];
    for (chip, lines) in rom.chips.iter().enumerate() {
        for l in lines {
            ops[l.line as usize] = Op::decode(chip, &l.f);
        }
    }
    let main = &rom.routines[rom.main];
    let mut m = Machine {
        rom,
        ops,
        cells: vec![None; main.frame as usize],
        hints: hints.iter(),
        rows: std::array::from_fn(|k| Rows { width: c::WIDTH[k], data: vec![] }),
        words: vec![],
        bend,
    };
    m.routine(rom.main, rom.fp0)?;
    Ok(Run { rows: m.rows, words: m.words })
}

/// The trace of `run` with the fixed tables of `prover` (a forger's may differ
/// from the verifier's), every witness count set.
pub fn trace(prover: &Key, run: &Run) -> Trace {
    let mut tables: Vec<Vec<Vec<FE>>> = run
        .rows
        .par_iter()
        .enumerate()
        .map(|(k, r)| transpose(&r.data, r.width, prover.logs[k]))
        .collect();
    let shapes = prover.shapes();
    for (t, (w, _)) in tables.iter_mut().zip(&shapes) {
        // A program without the pointer slot has not its columns.
        t.truncate(*w);
    }
    for t in CHIPS..air::TABLES {
        let mut cols = prover.fixed[t].clone();
        cols.resize(shapes[t].0, vec![FE::zero(); 1 << shapes[t].1]);
        tables.push(cols);
    }
    let mut trace = Trace { tables };
    settle(prover, &mut trace);
    trace
}

/// The chip rows that may carry a count: the gate of each count column.
fn count_gate(chip: usize, column: usize) -> Vec<usize> {
    match (chip, column) {
        (CTRL, c::ctrl::ENV_MULT) => vec![c::ctrl::ITER],
        (CTRL, _) => vec![c::ctrl::EXIT],
        _ => real_cols(chip),
    }
}

/// Sets every witness count to what balances the rows, as a forger would:
/// each token a row takes is counted on the first real row that offers it.
/// A token nobody offers stays unbalanced.
pub fn settle(key: &Key, trace: &mut Trace) {
    let mut wanted: HashMap<[u64; 5], FE> = HashMap::new();
    let mut range = vec![FE::zero(); 1 << 16];
    for t in 0..CHIPS {
        let cols = &trace.tables[t];
        for r in 0..cols[0].len() {
            let row = |k: usize| cols[k][r];
            for i in key.interactions(t) {
                let fixed_count = (i.bus_id == MEM && !i.is_sender) || i.bus_id == RANGE;
                if !fixed_count {
                    continue;
                }
                let m = times(&i.multiplicity, &row);
                if m == FE::zero() {
                    continue;
                }
                if i.bus_id == MEM {
                    let a = std::array::from_fn(|k| canon(&value(&i.values[k], &row)));
                    let at = wanted.entry(a).or_insert(FE::zero());
                    *at = *at + m;
                } else if let Some(at) = range.get_mut(canon(&value(&i.values[0], &row)) as usize) {
                    *at = *at + m;
                }
            }
        }
    }
    for t in 0..CHIPS {
        for i in key.interactions(t).iter().filter(|i| i.bus_id == MEM && i.is_sender) {
            let Multiplicity::Column(count) = i.multiplicity else {
                panic!("a writer's count is one column");
            };
            let gate = count_gate(t, count);
            for r in 0..trace.tables[t][0].len() {
                let cols = &trace.tables[t];
                let row = |k: usize| cols[k][r];
                if gate.iter().all(|&g| row(g) == FE::zero()) {
                    continue;
                }
                let a: [u64; 5] = std::array::from_fn(|k| canon(&value(&i.values[k], &row)));
                let n = wanted.remove(&a).unwrap_or(FE::zero());
                trace.tables[t][count][r] = n;
            }
        }
    }
    trace.tables[RANGE_AT][1] = range;
    // Uses of each program line, by the row that holds the same instruction.
    for t in 0..CHIPS {
        let fetch = key
            .interactions(t)
            .iter()
            .find(|i| i.bus_id == FETCH + t as u64)
            .expect("every chip fetches");
        let rom = &trace.tables[ROM_AT + t];
        let w = rom.len() - 1;
        let mut lines: HashMap<u64, usize> = HashMap::new();
        for r in 0..rom[0].len() {
            lines.entry(canon(&rom[0][r])).or_insert(r);
        }
        let mut uses = vec![FE::zero(); rom[0].len()];
        let cols = &trace.tables[t];
        for r in 0..cols[0].len() {
            let row = |k: usize| cols[k][r];
            let m = times(&fetch.multiplicity, &row);
            if m == FE::zero() {
                continue;
            }
            let Some(&at) = lines.get(&canon(&value(&fetch.values[0], &row))) else {
                continue;
            };
            if (1..w).all(|k| value(&fetch.values[k], &row) == rom[k][at]) {
                uses[at] = uses[at] + m;
            }
        }
        trace.tables[ROM_AT + t][w] = uses;
    }
}

/// The same work as today's machine lays it out: `run`'s extension-ALU and
/// hint rows at absolute addresses, each constant once, no control, no copy
/// (a read of a copied cell goes to the cell it was copied from), no address
/// arithmetic. The tables of [`air::plain_airs`], with their heights.
pub fn plain(run: &Run, words: &[Word]) -> (Vec<Vec<Vec<FE>>>, Vec<usize>) {
    let abs = |row: &[FE], chip: usize, k: usize| canon(&(row[k] + row[c::PC[chip] + 1]));
    // Copied and constant cells -> where the value lives.
    let mut moved: HashMap<u64, u64> = HashMap::new();
    let mut pool: HashMap<[u64; 4], u64> = HashMap::new();
    let mut constants: Vec<FE> = vec![];
    for r in 0..run.rows[CONST].len() {
        let row = run.rows[CONST].row(r);
        let v: [u64; 4] = std::array::from_fn(|k| canon(&row[const_::cols::V0 + k]));
        let a = abs(row, CONST, const_::cols::ADDR);
        let home = *pool.entry(v).or_insert_with(|| {
            constants.push(FE::from(a));
            constants.extend(v.map(FE::from));
            constants.extend([FE::zero(); 2]);
            a
        });
        moved.insert(a, home);
    }
    for r in 0..run.rows[COPY].len() {
        use c::copy as l;
        let row = run.rows[COPY].row(r);
        let src = canon(&(row[l::Q] + row[l::OFF_A]));
        let src = *moved.get(&src).unwrap_or(&src);
        moved.insert(abs(row, COPY, l::OFF_W), src);
    }
    let home = |a: u64| FE::from(*moved.get(&a).unwrap_or(&a));
    let part = |chip: usize, width: usize, reads: &[usize], write: Option<usize>| {
        let rows = &run.rows[chip];
        let mut out = Vec::with_capacity(rows.len() * width);
        for r in 0..rows.len() {
            let row = rows.row(r);
            let at = out.len();
            out.extend_from_slice(&row[..width]);
            for &k in reads {
                out[at + k] = home(abs(row, chip, k));
            }
            if chip == XALU {
                use xalu::cols::A_ADDR;
                out[at + A_ADDR] = home(canon(&(row[A_ADDR] + row[c::slot::Q])));
            }
            if let Some(k) = write {
                out[at + k] = FE::from(abs(row, chip, k));
            }
            if chip == XALU && row[xalu::cols::SEL_MULADD] == FE::zero() {
                out[at + xalu::cols::C_ADDR] = FE::zero();
            }
        }
        out
    };
    use xalu::cols as x;
    let expected: Vec<FE> = words
        .iter()
        .enumerate()
        .flat_map(|(i, w)| [vec![i as u64], w.to_vec(), vec![1]].concat())
        .map(FE::from)
        .collect();
    let parts = [
        (constants, const_::cols::NUM_COLUMNS),
        (part(XALU, x::NUM_COLUMNS, &[x::A_ADDR, x::B_ADDR, x::C_ADDR], Some(x::OUT_ADDR)), x::NUM_COLUMNS),
        (part(HINT, hint::cols::NUM_COLUMNS, &[], Some(hint::cols::OUT_ADDR)), hint::cols::NUM_COLUMNS),
        (part(PUBLIC, public::cols::NUM_COLUMNS, &[public::cols::IN_ADDR], None), public::cols::NUM_COLUMNS),
        (expected, 6),
    ];
    let logs: Vec<usize> = parts
        .iter()
        .map(|(d, w)| ((d.len() / w).max(4).next_power_of_two()).trailing_zeros() as usize)
        .collect();
    let mut tables: Vec<Vec<Vec<FE>>> =
        parts.iter().zip(&logs).map(|((d, w), &log)| transpose(d, *w, log)).collect();

    let mut wanted: HashMap<[u64; 5], u64> = HashMap::new();
    let airs = air::plain_airs();
    use stark::traits::AIR;
    for (a, cols) in airs.iter().zip(&tables) {
        for i in a.bus_interactions().iter().filter(|i| i.bus_id == MEM && !i.is_sender) {
            for r in 0..cols[0].len() {
                let row = |k: usize| cols[k][r];
                if times(&i.multiplicity, &row) != FE::zero() {
                    let a = std::array::from_fn(|k| canon(&value(&i.values[k], &row)));
                    *wanted.entry(a).or_default() += 1;
                }
            }
        }
    }
    for (a, cols) in airs.iter().zip(&mut tables) {
        for i in a.bus_interactions().iter().filter(|i| i.bus_id == MEM && i.is_sender) {
            let Multiplicity::Column(count) = i.multiplicity else { panic!("one column") };
            for r in 0..cols[0].len() {
                let a: [u64; 5] =
                    std::array::from_fn(|k| canon(&value(&i.values[k], &|k: usize| cols[k][r])));
                cols[count][r] = FE::from(wanted.remove(&a).unwrap_or(0));
            }
        }
    }
    assert!(wanted.is_empty(), "the plain form reads {} cells nobody writes", wanted.len());
    (tables, logs)
}
