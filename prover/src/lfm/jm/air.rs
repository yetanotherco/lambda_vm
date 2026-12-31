//! The chips of the J machine, its fixed tables, prove and verify, and
//! [`diagnose`]: natively, every rule a set of tables breaks.
//!
//! Buses. Memory: a writer SENDS `(address, word)` with a witness count, a
//! reader receives it once. Step: `(PC, FP)`, one unit of flow from the boot
//! row and back. Loop: `(PC, FP, passes left, base of the last pass)`. Fetch:
//! one bus a chip, `(line, instruction)`. Range: 16-bit values. Public:
//! `(index, word)`.

use std::collections::{BTreeMap, HashMap};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::time::Instant;

use math::field::element::FieldElement;
use math::field::traits::IsPrimeField;
use multilinear::mle::Mle;
use rayon::prelude::*;
use stark::constraints::builder::{ConstraintBuilder, ConstraintSet, EmptyConstraints, RowDomain};
use stark::lookup::{
    AirWithBuses, AuxiliaryTraceBuildData, BusInteraction, BusValue, LinearTerm, Multiplicity,
    NullBoundaryConstraintBuilder, Packing,
};
use stark::multilinear_air::Uniforms;
use stark::multilinear_block::{self, ArgueDeviation, BlockCommitted, BlockProved, Narrowing};
use stark::multilinear_table::batched::VerifierChecks;
use stark::multilinear_table::{CommittedTable, TableLayout, TableStatement};
use stark::proof::options::ProofOptions;
use stark::traits::AIR;

use super::rom::{
    BALU, CHIPS, CONST, COPY, CTRL, FIELDS, HINT, NAMES, PTR, PUBLIC, Rom, SLOT_FIELDS, XALU,
};
use crate::lfm::chips::{balu, const_, hint, public, xalu};
use crate::lfm::wlfm::{WlfmRate, wlfm_config, wlfm_group_polys};
use crate::multilinear_prove::{layout_of, stacks};
use crate::tables::types::{BusId, GoldilocksExtension, GoldilocksField};

pub type F = GoldilocksField;
pub type E = GoldilocksExtension;
pub type FE = FieldElement<F>;

pub const MEM: u64 = BusId::LfmMem as u64;
pub const STEP: u64 = 900;
pub const LOOP: u64 = 901;
pub const RANGE: u64 = 902;
pub const PUBLISH: u64 = 903;
/// Chip `c` fetches on `FETCH + c`.
pub const FETCH: u64 = 910;

pub fn bus_name(id: u64) -> String {
    match id {
        MEM => "memory".into(),
        STEP => "step".into(),
        LOOP => "loop".into(),
        RANGE => "range".into(),
        PUBLISH => "public".into(),
        _ => format!("fetch {}", NAMES[(id - FETCH) as usize]),
    }
}

pub fn canon(v: &FE) -> u64 {
    F::canonical(v.value())
}

// --------------------------------- columns ---------------------------------
// The two ALUs, constants, hints and public words keep the columns of
// `lfm/chips.rs` and add PC and FP (and IS_REAL where the chip has none).

pub mod c {
    use super::{balu, const_, hint, public, xalu};
    pub const CONST_REAL: usize = const_::cols::PAD;
    pub const HINT_REAL: usize = hint::cols::NUM_COLUMNS;
    pub const PUBLIC_REAL: usize = public::cols::IS_REAL;
    /// First of the two added columns PC, FP, by chip.
    pub const PC: [usize; 8] = [
        const_::cols::NUM_COLUMNS,
        balu::cols::NUM_COLUMNS,
        xalu::cols::NUM_COLUMNS,
        hint::cols::NUM_COLUMNS + 1,
        ptr::PC,
        copy::PC,
        public::cols::NUM_COLUMNS,
        ctrl::PC,
    ];
    pub const WIDTH: [usize; 8] = [
        const_::cols::NUM_COLUMNS + 2,
        balu::cols::NUM_COLUMNS + 2,
        slot::NUM,
        hint::cols::NUM_COLUMNS + 3,
        ptr::NUM,
        copy::NUM,
        public::cols::NUM_COLUMNS + 2,
        ctrl::NUM,
    ];

    /// The extension ALU's pointer slot, after its PC and FP: operand A is read
    /// at Q + its offset, Q a pointer from cell FP + OFF_P or FP itself. The
    /// last columns, so a program without the slot drops them.
    pub mod slot {
        pub const Q: usize = super::xalu::cols::NUM_COLUMNS + 2;
        pub const OFF_P: usize = Q + 1;
        pub const IS_PTR: usize = Q + 2;
        pub const NUM: usize = Q + 3;
    }

    /// Writes a pointer, X + K, once per pointer checks how far it reaches.
    pub mod ptr {
        pub const PC: usize = 0;
        pub const FP: usize = 1;
        pub const IS_REAL: usize = 2;
        /// A cell's value, or FP.
        pub const X: usize = 3;
        pub const MULT: usize = 4;
        pub const D0: usize = 5;
        pub const OFF_R: usize = 8;
        pub const OFF_W: usize = 9;
        pub const K: usize = 10;
        /// The largest offset a line uses past this pointer.
        pub const HI: usize = 11;
        pub const IS_PTR: usize = 12;
        pub const NUM: usize = 13;
    }

    /// Copies a cell past a pointer into the frame.
    pub mod copy {
        pub const PC: usize = 0;
        pub const FP: usize = 1;
        pub const IS_REAL: usize = 2;
        /// The pointer.
        pub const Q: usize = 3;
        pub const V0: usize = 4;
        pub const MULT: usize = 8;
        pub const OFF_P: usize = 9;
        pub const OFF_A: usize = 10;
        pub const OFF_W: usize = 11;
        pub const NUM: usize = 12;
    }

    pub mod ctrl {
        pub const PC: usize = 0;
        pub const FP: usize = 1;
        /// The row's kind, each a bit, at most one set.
        pub const CALL: usize = 2;
        pub const ENTER: usize = 3;
        pub const ITER: usize = 4;
        pub const EXIT: usize = 5;
        /// Passes left.
        pub const N: usize = 6;
        /// Base of the last pass that ran.
        pub const PREV: usize = 7;
        /// Reads of a pass's owner pointer, and of the exit pointer.
        pub const ENV_MULT: usize = 8;
        pub const PTR_MULT: usize = 9;
        pub const H: usize = 10;
        pub const S: usize = 11;
        pub const FIRST: usize = 12;
        pub const PAST: usize = 13;
        pub const OFF_N: usize = 14;
        pub const OFF_PTR: usize = 15;
        pub const NMAX: usize = 16;
        pub const NUM: usize = 17;
    }
}

// ------------------------------- constraints -------------------------------

#[derive(Clone, Copy, Debug)]
pub enum Cs {
    /// Constants, hints and copies: the row's bit and its count.
    Word { real: usize, mult: usize },
    Balu,
    Xalu { slot: bool },
    Ptr,
    Public,
    Ctrl,
    /// Today's extension ALU, nothing added.
    PlainXalu,
    Empty,
}

/// `(1 - real) * g = 0` for every column of `gates`, from index `at`.
fn gate<B: ConstraintBuilder<F, E>>(b: &mut B, at: usize, real: B::Expr, gates: &[usize]) {
    for (k, &g) in gates.iter().enumerate() {
        let e = (b.one() - real.clone()) * b.main(0, g);
        b.emit_base(at + k, e);
    }
}

fn bit<B: ConstraintBuilder<F, E>>(b: &mut B, at: usize, v: B::Expr) {
    let e = v.clone() * (b.one() - v);
    b.emit_base(at, e);
}

fn sum<B: ConstraintBuilder<F, E>>(b: &B, first: usize, n: usize) -> B::Expr {
    (1..n).fold(b.main(0, first), |acc, i| acc + b.main(0, first + i))
}

impl ConstraintSet<F, E> for Cs {
    fn max_degree(&self) -> usize {
        match self {
            Cs::Balu | Cs::Xalu { .. } | Cs::PlainXalu => 3,
            _ => 2,
        }
    }

    fn eval<B: ConstraintBuilder<F, E>>(&self, b: &mut B) {
        match *self {
            Cs::Word { real, mult } => {
                let r = b.main(0, real);
                bit(b, 0, r.clone());
                gate(b, 1, r, &[mult]);
            }
            Cs::Balu => {
                use balu::cols as l;
                balu::BaluConstraints::default().eval(b);
                let mut gates: Vec<usize> = (0..l::NUM_SELECTORS).map(|i| l::SEL_ADD + i).collect();
                gates.push(l::MULT);
                let real = sum(b, l::SEL_ADD, l::NUM_SELECTORS);
                gate(b, 6, real, &gates);
            }
            Cs::Xalu { slot } => {
                use xalu::cols as l;
                xalu::XaluConstraints.eval(b);
                let mut gates: Vec<usize> = (0..l::NUM_SELECTORS).map(|i| l::SEL_ADD + i).collect();
                gates.push(l::MULT);
                let real = sum(b, l::SEL_ADD, l::NUM_SELECTORS);
                let at = 7 * crate::tables::types::EXT_DEGREE;
                gate(b, at, real.clone(), &gates);
                if slot {
                    use c::slot as s;
                    // 28: no pointer on padding; 29: without one Q is FP.
                    let at = at + gates.len();
                    gate(b, at, real, &[s::IS_PTR]);
                    let fp = b.main(0, c::PC[XALU] + 1);
                    let e = (b.one() - b.main(0, s::IS_PTR)) * (b.main(0, s::Q) - fp);
                    b.emit_base(at + 1, e);
                }
            }
            Cs::Ptr => {
                use c::ptr as l;
                let real = b.main(0, l::IS_REAL);
                bit(b, 0, real.clone());
                gate(b, 1, real.clone(), &[l::IS_PTR, l::MULT]);
                // 3: the furthest cell it reaches, X + K + HI, lies below the
                // pointer's own cell, by 1 + a 48-bit D.
                let d = b.main(0, l::D0)
                    + b.const_base(1 << 16) * b.main(0, l::D0 + 1)
                    + b.const_base(1 << 32) * b.main(0, l::D0 + 2);
                let own = b.main(0, l::FP) + b.main(0, l::OFF_W);
                let far = b.main(0, l::X) + b.main(0, l::K) + b.main(0, l::HI);
                let e = real * (own - b.one() - far - d);
                b.emit_base(3, e);
                // 4: without a source cell X is the frame's own base.
                let e = (b.one() - b.main(0, l::IS_PTR)) * (b.main(0, l::X) - b.main(0, l::FP));
                b.emit_base(4, e);
            }
            Cs::Public => {
                let r = b.main(0, c::PUBLIC_REAL);
                bit(b, 0, r);
            }
            Cs::Ctrl => {
                use c::ctrl as l;
                for k in 0..4 {
                    let v = b.main(0, l::CALL + k);
                    bit(b, k, v);
                }
                // 4: at most one kind.
                let real = sum(b, l::CALL, 4);
                bit(b, 4, real);
                // 5: a loop ends with no pass left.
                let e = b.main(0, l::EXIT) * b.main(0, l::N);
                b.emit_base(5, e);
                let iter = b.main(0, l::ITER);
                gate(b, 6, iter, &[l::ENV_MULT]);
                let exit = b.main(0, l::EXIT);
                gate(b, 7, exit, &[l::PTR_MULT]);
            }
            Cs::PlainXalu => xalu::XaluConstraints.eval(b),
            Cs::Empty => EmptyConstraints.eval(b),
        }
    }
}

pub type Air = AirWithBuses<F, E, NullBoundaryConstraintBuilder, (), Cs>;

fn mk_air(name: &'static str, width: usize, inter: Vec<BusInteraction>, cs: Cs) -> Air {
    AirWithBuses::new(
        width,
        AuxiliaryTraceBuildData { interactions: inter },
        &ProofOptions::default_test_options(),
        1,
        cs,
    )
    .with_name(name)
}

// ------------------------------- bus terms --------------------------------

fn lin(terms: &[(i64, usize)], k: i64) -> BusValue {
    let mut v: Vec<LinearTerm> = terms
        .iter()
        .map(|&(coefficient, column)| LinearTerm::Column { coefficient, column })
        .collect();
    if k != 0 || v.is_empty() {
        v.push(LinearTerm::Constant(k));
    }
    BusValue::Linear(v)
}

fn col(k: usize) -> BusValue {
    BusValue::Packed { start_column: k, packing: Packing::Direct }
}

fn count(cols: &[usize]) -> Multiplicity {
    match cols {
        [one] => Multiplicity::Column(*one),
        _ => Multiplicity::Linear(
            cols.iter()
                .map(|&column| LinearTerm::ColumnUnsigned { coefficient: 1, column })
                .collect(),
        ),
    }
}

/// `inter`, its memory addresses (each one column) read as `FP + offset`.
fn framed(inter: Vec<BusInteraction>, fp: usize) -> Vec<BusInteraction> {
    inter
        .into_iter()
        .map(|mut i| {
            if i.bus_id == MEM {
                let BusValue::Packed { start_column, packing: Packing::Direct } = i.values[0]
                else {
                    panic!("a memory address is one column");
                };
                i.values[0] = lin(&[(1, fp), (1, start_column)], 0);
            }
            i
        })
        .collect()
}

/// The three terms every instruction row adds: fetch, step in, step out.
fn row_terms(chip: usize, real: &[usize], fields: Vec<BusValue>) -> Vec<BusInteraction> {
    let (pc, fp) = (c::PC[chip], c::PC[chip] + 1);
    let fetched: Vec<BusValue> = std::iter::once(col(pc)).chain(fields).collect();
    vec![
        BusInteraction::receiver(FETCH + chip as u64, count(real), fetched),
        BusInteraction::receiver(STEP, count(real), vec![col(pc), col(fp)]),
        BusInteraction::sender(STEP, count(real), vec![lin(&[(1, pc)], 1), col(fp)]),
    ]
}

fn cols(r: std::ops::Range<usize>) -> Vec<BusValue> {
    r.map(col).collect()
}

/// The columns that are the count or the gate of a chip's row.
pub fn real_cols(chip: usize) -> Vec<usize> {
    match chip {
        CONST => vec![c::CONST_REAL],
        BALU => (0..5).map(|i| balu::cols::SEL_ADD + i).collect(),
        XALU => (0..6).map(|i| xalu::cols::SEL_ADD + i).collect(),
        HINT => vec![c::HINT_REAL],
        PTR => vec![c::ptr::IS_REAL],
        COPY => vec![c::copy::IS_REAL],
        PUBLIC => vec![c::PUBLIC_REAL],
        _ => (0..4).map(|i| c::ctrl::CALL + i).collect(),
    }
}

fn chip_interactions(chip: usize, slot: bool) -> Vec<BusInteraction> {
    let real = real_cols(chip);
    let fp = c::PC[chip] + 1;
    let zero = || lin(&[], 0);
    match chip {
        CONST => {
            let l = const_::cols::ADDR;
            let mut v = framed(const_::bus_interactions(), fp);
            v.extend(row_terms(chip, &real, cols(l..l + 5)));
            v
        }
        BALU => {
            let mut v = framed(balu::bus_interactions(), fp);
            v.extend(row_terms(chip, &real, cols(0..balu::cols::MULT)));
            v
        }
        XALU => {
            let mut v = framed(xalu::bus_interactions(), fp);
            let mut fetched = cols(0..xalu::cols::MULT);
            if slot {
                use c::slot as s;
                let a = v
                    .iter_mut()
                    .find(|i| i.bus_id == MEM && i.values[1] == col(xalu::cols::A0))
                    .expect("operand A");
                a.values[0] = lin(&[(1, s::Q), (1, xalu::cols::A_ADDR)], 0);
                let cell = lin(&[(1, fp), (1, s::OFF_P)], 0);
                v.push(BusInteraction::receiver(
                    MEM,
                    count(&[s::IS_PTR]),
                    vec![cell, col(s::Q), zero(), zero(), zero()],
                ));
                fetched.extend([col(s::OFF_P), col(s::IS_PTR)]);
            }
            v.extend(row_terms(chip, &real, fetched));
            v
        }
        HINT => {
            let mut v = framed(hint::bus_interactions(), fp);
            v.extend(row_terms(chip, &real, vec![col(hint::cols::OUT_ADDR)]));
            v
        }
        PUBLIC => {
            use public::cols as l;
            let mut sent = vec![col(l::INDEX)];
            sent.extend(cols(l::V0..l::V0 + 4));
            let mut read = vec![lin(&[(1, fp), (1, l::IN_ADDR)], 0)];
            read.extend(cols(l::V0..l::V0 + 4));
            let mut v = vec![
                BusInteraction::receiver(MEM, count(&real), read),
                BusInteraction::sender(PUBLISH, count(&real), sent),
            ];
            v.extend(row_terms(chip, &real, vec![col(l::IN_ADDR), col(l::INDEX)]));
            v
        }
        PTR => {
            use c::ptr as l;
            let base = |a: BusValue, v: BusValue| vec![a, v, zero(), zero(), zero()];
            let source = base(lin(&[(1, l::FP), (1, l::OFF_R)], 0), col(l::X));
            let own = base(lin(&[(1, l::FP), (1, l::OFF_W)], 0), lin(&[(1, l::X), (1, l::K)], 0));
            let mut v = vec![
                BusInteraction::receiver(MEM, count(&[l::IS_PTR]), source),
                BusInteraction::sender(MEM, count(&[l::MULT]), own),
            ];
            v.extend(row_terms(chip, &real, cols(l::OFF_R..l::NUM)));
            v.extend(
                (0..3).map(|k| BusInteraction::sender(RANGE, count(&real), vec![col(l::D0 + k)])),
            );
            v
        }
        COPY => {
            use c::copy as l;
            let word = |a: BusValue| {
                let mut v = vec![a];
                v.extend(cols(l::V0..l::V0 + 4));
                v
            };
            let pointer =
                vec![lin(&[(1, l::FP), (1, l::OFF_P)], 0), col(l::Q), zero(), zero(), zero()];
            let mut v = vec![
                BusInteraction::receiver(MEM, count(&real), pointer),
                BusInteraction::receiver(MEM, count(&real), word(lin(&[(1, l::Q), (1, l::OFF_A)], 0))),
                BusInteraction::sender(
                    MEM,
                    count(&[l::MULT]),
                    word(lin(&[(1, l::FP), (1, l::OFF_W)], 0)),
                ),
            ];
            v.extend(row_terms(chip, &real, cols(l::OFF_P..l::NUM)));
            v
        }
        _ => {
            use c::ctrl as l;
            let fetched = vec![
                col(l::PC),
                col(l::CALL),
                lin(&[(1, l::ENTER), (1, l::ITER), (1, l::EXIT)], 0),
                col(l::H),
                col(l::S),
                col(l::FIRST),
                col(l::PAST),
                col(l::OFF_N),
                col(l::OFF_PTR),
                col(l::NMAX),
            ];
            let called = || lin(&[(1, l::FP), (1, l::H)], 0);
            let pass = || lin(&[(1, l::PREV), (1, l::S)], 0);
            let token = |n: BusValue, prev: BusValue| vec![col(l::PC), col(l::FP), n, prev];
            let base = |a: BusValue, v: usize| vec![a, col(v), zero(), zero(), zero()];
            let (r, s) = (BusInteraction::receiver, BusInteraction::sender);
            vec![
                BusInteraction::receiver(FETCH + CTRL as u64, count(&real), fetched),
                r(STEP, count(&[l::CALL, l::ENTER]), vec![col(l::PC), col(l::FP)]),
                s(STEP, count(&[l::CALL, l::EXIT]), vec![lin(&[(1, l::PC)], 1), col(l::FP)]),
                // A call brackets its callee.
                s(STEP, count(&[l::CALL]), vec![col(l::FIRST), called()]),
                r(STEP, count(&[l::CALL]), vec![col(l::PAST), called()]),
                // A loop starts: the count from memory, at most NMAX.
                r(MEM, count(&[l::ENTER]), base(lin(&[(1, l::FP), (1, l::OFF_N)], 0), l::N)),
                s(RANGE, count(&[l::ENTER]), vec![lin(&[(1, l::NMAX), (-1, l::N)], 0)]),
                s(
                    LOOP,
                    count(&[l::ENTER]),
                    token(col(l::N), lin(&[(1, l::FP), (1, l::H), (-1, l::S)], 0)),
                ),
                // A pass, or the end.
                r(LOOP, count(&[l::ITER, l::EXIT]), token(col(l::N), col(l::PREV))),
                s(STEP, count(&[l::ITER]), vec![col(l::FIRST), pass()]),
                r(STEP, count(&[l::ITER]), vec![col(l::PAST), pass()]),
                s(LOOP, count(&[l::ITER]), token(lin(&[(1, l::N)], -1), pass())),
                s(
                    MEM,
                    count(&[l::ENV_MULT]),
                    base(lin(&[(1, l::PREV), (1, l::S)], -1), l::FP),
                ),
                s(
                    MEM,
                    count(&[l::PTR_MULT]),
                    base(lin(&[(1, l::FP), (1, l::OFF_PTR)], 0), l::PREV),
                ),
            ]
        }
    }
}

fn chip_cs(chip: usize, slot: bool) -> Cs {
    match chip {
        CONST => Cs::Word { real: c::CONST_REAL, mult: const_::cols::MULT },
        BALU => Cs::Balu,
        XALU => Cs::Xalu { slot },
        HINT => Cs::Word { real: c::HINT_REAL, mult: hint::cols::MULT },
        PTR => Cs::Ptr,
        COPY => Cs::Word { real: c::copy::IS_REAL, mult: c::copy::MULT },
        PUBLIC => Cs::Public,
        _ => Cs::Ctrl,
    }
}

// --------------------------------- tables ---------------------------------

/// Where each table sits in the list: the chips, their program tables, then
/// range, boot and expected words.
pub const ROM_AT: usize = CHIPS;
pub const RANGE_AT: usize = 2 * CHIPS;
pub const BOOT_AT: usize = RANGE_AT + 1;
pub const TABLES: usize = RANGE_AT + 3;

pub fn table_name(t: usize) -> String {
    match t {
        t if t < CHIPS => NAMES[t].into(),
        t if t < RANGE_AT => format!("ROM {}", NAMES[t - CHIPS]),
        RANGE_AT => "RANGE".into(),
        BOOT_AT => "BOOT".into(),
        _ => "EXPECTED".into(),
    }
}

/// A published word: its index and lanes.
pub type Word = [u64; 4];

/// What the verifier holds: the program, the boot row, the range table and the
/// expected words as columns, and the tables' heights. No byte of a proof.
pub struct Key {
    airs: Vec<Air>,
    /// Per table, its leading columns the verifier evaluates itself.
    pub fixed: Vec<Vec<Vec<FE>>>,
    pub logs: Vec<usize>,
    slot: bool,
}

fn log_of(rows: usize) -> usize {
    (rows.max(4).next_power_of_two()).trailing_zeros() as usize
}

fn columns(rows: Vec<Vec<u64>>, log: usize) -> Vec<Vec<FE>> {
    let w = rows[0].len();
    (0..w)
        .map(|k| {
            // A program table's padding repeats its first row: no new line.
            (0..1usize << log)
                .map(|r| FE::from(rows.get(r).unwrap_or(&rows[0])[k]))
                .collect()
        })
        .collect()
}

/// The fields chip `k`'s program table holds.
fn fields(k: usize, slot: bool) -> usize {
    FIELDS[k] - if k == XALU && !slot { SLOT_FIELDS } else { 0 }
}

fn chip_air(k: usize, slot: bool) -> Air {
    let width = if k == XALU && !slot { c::slot::Q } else { c::WIDTH[k] };
    mk_air(NAMES[k], width, chip_interactions(k, slot), chip_cs(k, slot))
}

/// The verifier's key for `rom`, `expected` and the chips' heights. A program
/// table's padding repeats a line of the program, so each chip needs one.
pub fn key(rom: &Rom, expected: &[Word], chip_logs: [usize; CHIPS]) -> Result<Key, String> {
    for (k, rows) in rom.chips.iter().enumerate() {
        if rows.is_empty() {
            return Err(format!("the program has no line on {}", NAMES[k]));
        }
        if rows.iter().any(|l| l.f.len() != FIELDS[k]) {
            return Err(format!("a line of {} has not its fields", NAMES[k]));
        }
        if rows.iter().any(|l| l.f.iter().skip(fields(k, rom.slot)).any(|&v| v != 0)) {
            return Err("a line uses the pointer slot, the program has none".into());
        }
    }
    let mut airs: Vec<Air> = (0..CHIPS).map(|k| chip_air(k, rom.slot)).collect();
    let mut logs = chip_logs.to_vec();
    let mut fixed: Vec<Vec<Vec<FE>>> = vec![vec![]; CHIPS];
    for k in 0..CHIPS {
        let rows: Vec<Vec<u64>> = rom.chips[k]
            .iter()
            .map(|l| {
                let held = &l.f[..fields(k, rom.slot)];
                std::iter::once(l.line).chain(held.iter().copied()).collect()
            })
            .collect();
        let log = log_of(rows.len());
        let w = 1 + fields(k, rom.slot);
        let send = BusInteraction::sender(FETCH + k as u64, count(&[w]), cols(0..w));
        airs.push(mk_air("ROM", w + 1, vec![send], Cs::Empty));
        fixed.push(columns(rows, log));
        logs.push(log);
    }
    let take = BusInteraction::receiver(RANGE, count(&[1]), vec![col(0)]);
    airs.push(mk_air("RANGE", 2, vec![take], Cs::Empty));
    fixed.push(vec![(0..1u64 << 16).map(FE::from).collect()]);
    logs.push(16);
    // One unit of flow: out to main's first line, back from past its last.
    let main = &rom.routines[rom.main];
    let boot = vec![
        BusInteraction::sender(STEP, count(&[3]), vec![col(0), col(2)]),
        BusInteraction::receiver(STEP, count(&[3]), vec![col(1), col(2)]),
    ];
    airs.push(mk_air("BOOT", 4, boot, Cs::Empty));
    let mut rows = vec![vec![0; 4]; 4];
    rows[0] = vec![main.first, main.past(), rom.fp0, 1];
    fixed.push(columns(rows, 2));
    logs.push(2);
    let take = BusInteraction::receiver(PUBLISH, count(&[5]), cols(0..5));
    airs.push(mk_air("EXPECTED", 6, vec![take], Cs::Empty));
    let log = log_of(expected.len());
    let mut rows: Vec<Vec<u64>> = expected
        .iter()
        .enumerate()
        .map(|(i, w)| [vec![i as u64], w.to_vec(), vec![1]].concat())
        .collect();
    rows.resize(1 << log, vec![0; 6]);
    fixed.push(columns(rows, log));
    logs.push(log);
    Ok(Key { airs, fixed, logs, slot: rom.slot })
}

/// A trace: every table's columns, in [`Key`]'s order.
#[derive(Clone)]
pub struct Trace {
    pub tables: Vec<Vec<Vec<FE>>>,
}

impl Key {
    /// Table widths and heights.
    pub fn shapes(&self) -> Vec<(usize, usize)> {
        self.airs
            .iter()
            .zip(&self.logs)
            .map(|(a, &l)| (a.trace_layout().0, l))
            .collect()
    }

    pub fn interactions(&self, t: usize) -> &[BusInteraction] {
        self.airs[t].bus_interactions()
    }

    /// Whether `row` of chip `t` keeps every constraint and sends and takes
    /// the same tokens with 1 added to its column `k`.
    pub fn row_is_blind(&self, t: usize, k: usize, row: &dyn Fn(usize) -> FE) -> bool {
        let read = |bump: bool| {
            let at = |j: usize| row(j) + if bump && j == k { FE::one() } else { FE::zero() };
            let mut e = RowEval { row: &at, out: vec![] };
            chip_cs(t, self.slot).eval(&mut e);
            let mut net: BTreeMap<(u64, Vec<u64>), FE> = BTreeMap::new();
            for i in self.interactions(t) {
                let m = times(&i.multiplicity, &at);
                let token = i.values.iter().map(|v| canon(&value(v, &at))).collect();
                let n = net.entry((i.bus_id, token)).or_insert(FE::zero());
                *n = if i.is_sender { *n + m } else { *n - m };
            }
            net.retain(|_, n| *n != FE::zero());
            let net: Vec<_> = net.into_iter().map(|(token, n)| (token, canon(&n))).collect();
            (e.out.iter().all(|(_, v)| *v == FE::zero()), net)
        };
        read(false) == read(true)
    }
}

pub type Proved = BlockProved<F, E>;

/// One table of a block to prove.
#[derive(Clone, Copy)]
pub struct Part<'a> {
    pub air: &'a Air,
    pub cols: &'a [Vec<FE>],
    pub log: usize,
}

/// The tables of `trace`, in the key's order.
pub fn parts<'a>(airs: &'a [Air], trace: &'a Trace, logs: &[usize]) -> Vec<Part<'a>> {
    airs.iter()
        .zip(&trace.tables)
        .zip(logs)
        .map(|((air, cols), &log)| Part { air, cols, log })
        .collect()
}

impl Key {
    pub fn air(&self, t: usize) -> &Air {
        &self.airs[t]
    }

    pub fn parts<'a>(&'a self, trace: &'a Trace) -> Vec<Part<'a>> {
        parts(&self.airs, trace, &self.logs)
    }
}

/// `(commit seconds, prove seconds, proof)`, or the prover's refusal.
pub fn prove(parts: &[Part<'_>]) -> Result<(f64, f64, Proved), String> {
    let shapes: Vec<(usize, usize)> =
        parts.iter().map(|p| (p.air.trace_layout().0, p.log)).collect();
    let shapes = &shapes[..];
    let committed: Vec<CommittedTable<'_, F, E>> = parts
        .iter()
        .zip(shapes)
        .map(|(p, &(w, log))| {
            CommittedTable::new(
                p.air.constraint_program(),
                p.air.constraints_meta(),
                p.air.bus_interactions(),
                w,
                log,
                Uniforms::default(),
                |k| p.cols[k as usize].clone(),
            )
            .map_err(|e| format!("table: {e:?}"))
        })
        .collect::<Result<_, _>>()?;
    let config = wlfm_config(WlfmRate::Two, shapes);
    let sizes = multilinear_block::block_groups(shapes, config.format.stack, wlfm_group_polys())
        .map_err(|e| format!("groups: {e:?}"))?;
    let t = Instant::now();
    let committed = BlockCommitted::commit::<multilinear::whir_hash::WhirSponge>(
        committed,
        &sizes,
        &config,
        multilinear::whir_commit::TreeDrop::uniform(0),
        Narrowing::Wide,
        false,
    )
    .map_err(|e| format!("commit: {e:?}"))?;
    let commit = t.elapsed().as_secs_f64();
    let mut transcript = multilinear::whir_hash::whir_sponge();
    let t = Instant::now();
    let proved =
        multilinear_block::block_prove_on_forks::<F, E, multilinear::whir_hash::WhirSponge>(
            committed,
            &config,
            &mut transcript,
            &[],
            &[],
            &|g| g,
            &ArgueDeviation::default(),
        )
        .map_err(|e| format!("prove: {e:?}"))?;
    Ok((commit, t.elapsed().as_secs_f64(), proved))
}

/// The verifier: groups, layouts and statements from the key alone, every
/// check on, balance 0.
pub fn verify(key: &Key, proved: &Proved) -> Result<(), String> {
    verify_tables(&key.airs, &key.shapes(), &key.fixed, proved)
}

pub fn verify_tables(
    airs: &[Air],
    shapes: &[(usize, usize)],
    fixed: &[Vec<Vec<FE>>],
    proved: &Proved,
) -> Result<(), String> {
    let text = |e: &dyn std::fmt::Debug| format!("{e:?}");
    let config = wlfm_config(WlfmRate::Two, shapes);
    let sizes = multilinear_block::block_groups(shapes, config.format.stack, wlfm_group_polys())
        .map_err(|e| text(&e))?;
    let (layouts, domains) = stacks(shapes, &sizes, &config).map_err(|e| text(&e))?;
    let held: Vec<Vec<Mle<F>>> = fixed
        .iter()
        .map(|t| t.iter().map(|c| Mle::new(c.clone())).collect::<Result<_, _>>())
        .collect::<Result<_, _>>()
        .map_err(|e| text(&e))?;
    let table_layouts: Vec<TableLayout<'_, F, E>> = airs
        .iter()
        .zip(shapes)
        .map(|(a, &(w, log))| layout_of(a, w, log))
        .collect::<Result<_, _>>()
        .map_err(|e| text(&e))?;
    let statements: Vec<TableStatement<'_, F, E>> = table_layouts
        .iter()
        .zip(&held)
        .map(|(l, h)| l.statement_with_preprocessed(h))
        .collect();
    let mut transcript = multilinear::whir_hash::whir_sponge();
    multilinear_block::block_verify_with::<F, E, multilinear::whir_hash::WhirSponge>(
        &proved.0,
        &proved.4,
        &proved.1,
        &proved.2,
        &[],
        &statements,
        &layouts,
        &domains,
        &sizes,
        &FieldElement::<E>::zero(),
        &config,
        &mut transcript,
        VerifierChecks::ALL,
        None,
    )
    .map_err(|e| text(&e))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Verdict {
    Accepted,
    /// By the verifier: the check it names.
    Refused(String),
    /// No proof reached the verifier, or it panicked: not evidence.
    NoEvidence(String),
}

pub fn judge(key: &Key, trace: &Trace) -> Verdict {
    let short = |e: String| e.chars().take(160).collect::<String>();
    match catch_unwind(AssertUnwindSafe(|| prove(&key.parts(trace)))) {
        Err(_) => Verdict::NoEvidence("the prover panicked".into()),
        Ok(Err(e)) => Verdict::NoEvidence(format!("the prover refused: {}", short(e))),
        Ok(Ok((_, _, proved))) => {
            match catch_unwind(AssertUnwindSafe(|| verify(key, &proved))) {
                Err(_) => Verdict::NoEvidence("the verifier panicked".into()),
                Ok(Err(e)) => Verdict::Refused(short(e)),
                Ok(Ok(())) => Verdict::Accepted,
            }
        }
    }
}

// ------------------------- native reading of a trace ------------------------

pub fn value(v: &BusValue, row: &impl Fn(usize) -> FE) -> FE {
    match v {
        BusValue::Packed { start_column, packing: Packing::Direct } => row(*start_column),
        BusValue::Packed { .. } => panic!("this machine packs nothing"),
        BusValue::Linear(terms) => linear(terms, row),
    }
}

fn linear(terms: &[LinearTerm], row: &impl Fn(usize) -> FE) -> FE {
    let signed = |k: i64| {
        let v = FE::from(k.unsigned_abs());
        if k < 0 { FE::zero() - v } else { v }
    };
    terms.iter().fold(FE::zero(), |acc, t| {
        acc + match t {
            LinearTerm::Column { coefficient, column } => signed(*coefficient) * row(*column),
            LinearTerm::ColumnUnsigned { coefficient, column } => {
                FE::from(*coefficient) * row(*column)
            }
            LinearTerm::Constant(k) => signed(*k),
        }
    })
}

pub fn times(m: &Multiplicity, row: &impl Fn(usize) -> FE) -> FE {
    match m {
        Multiplicity::One => FE::one(),
        Multiplicity::Column(k) => row(*k),
        Multiplicity::Linear(terms) => linear(terms, row),
        _ => panic!("this machine counts by one column or a sum"),
    }
}

/// One row read as constants: the value of every constraint on it.
struct RowEval<'a> {
    row: &'a dyn Fn(usize) -> FE,
    out: Vec<(usize, FE)>,
}

impl ConstraintBuilder<F, E> for RowEval<'_> {
    type Expr = FE;
    type ExprE = FieldElement<E>;
    fn main(&self, offset: usize, k: usize) -> FE {
        assert_eq!(offset, 0, "no constraint of this machine reads the next row");
        (self.row)(k)
    }
    fn aux(&self, _: usize, _: usize) -> FieldElement<E> {
        unreachable!("no auxiliary column")
    }
    fn challenge(&self, _: usize) -> FieldElement<E> {
        unreachable!("no challenge")
    }
    fn alpha_pow(&self, _: usize) -> FieldElement<E> {
        unreachable!("no challenge")
    }
    fn table_offset(&self) -> FieldElement<E> {
        unreachable!("no challenge")
    }
    fn const_base(&self, v: u64) -> FE {
        FE::from(v)
    }
    fn const_signed(&self, v: i64) -> FE {
        linear(&[LinearTerm::Constant(v)], &|_| FE::zero())
    }
    fn emit_base_rows(&mut self, idx: usize, _: RowDomain, e: FE) {
        self.out.push((idx, e));
    }
    fn emit_ext_rows(&mut self, _: usize, _: RowDomain, _: FieldElement<E>) {
        unreachable!("no extension constraint")
    }
}

/// Everything wrong with a trace, read natively from the same AIRs: the
/// constraints that fail (table, index, rows), the buses that do not balance
/// (with how many tokens are off), the fixed columns that are not the
/// verifier's. Empty: every rule holds.
pub fn diagnose(key: &Key, trace: &Trace) -> Vec<String> {
    let mut bad = vec![];
    let mut net: HashMap<(u64, Vec<u64>), FE> = HashMap::new();
    let mut failed: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    for t in 0..TABLES {
        let cols = &trace.tables[t];
        for (k, want) in key.fixed[t].iter().enumerate() {
            if want != &cols[k] {
                bad.push(format!("fixed column {k} of {}", table_name(t)));
            }
        }
        let cs = if t < CHIPS { chip_cs(t, key.slot) } else { Cs::Empty };
        for r in 0..1usize << key.logs[t] {
            let row = |k: usize| cols[k][r];
            if t < CHIPS {
                let mut e = RowEval { row: &row, out: vec![] };
                cs.eval(&mut e);
                for (idx, v) in e.out {
                    if v != FE::zero() {
                        *failed.entry((t, idx)).or_default() += 1;
                    }
                }
            }
            for i in key.interactions(t) {
                let m = times(&i.multiplicity, &row);
                if m == FE::zero() {
                    continue;
                }
                let token = i.values.iter().map(|v| canon(&value(v, &row))).collect();
                let at = net.entry((i.bus_id, token)).or_insert(FE::zero());
                *at = if i.is_sender { *at + m } else { *at - m };
            }
        }
    }
    for ((t, idx), rows) in failed {
        bad.push(format!("constraint {idx} of {} ({rows} rows)", table_name(t)));
    }
    let mut buses: BTreeMap<u64, usize> = BTreeMap::new();
    for ((bus, _), v) in &net {
        if *v != FE::zero() {
            *buses.entry(*bus).or_default() += 1;
        }
    }
    bad.extend(buses.iter().map(|(b, n)| format!("{} bus ({n} tokens)", bus_name(*b))));
    bad
}

// ----------------------------- the plain form ------------------------------

/// Today's chips, for the same work unrolled: constants, extension ALU, hints
/// and public words with absolute addresses, and the expected words.
pub fn plain_airs() -> Vec<Air> {
    let mut public = public::bus_interactions();
    public[1].bus_id = PUBLISH;
    let take = BusInteraction::receiver(PUBLISH, count(&[5]), cols(0..5));
    vec![
        mk_air("CONST", const_::cols::NUM_COLUMNS, const_::bus_interactions(), Cs::Empty),
        mk_air("XALU", xalu::cols::NUM_COLUMNS, xalu::bus_interactions(), Cs::PlainXalu),
        mk_air("HINT", hint::cols::NUM_COLUMNS, hint::bus_interactions(), Cs::Empty),
        mk_air("PUBLIC", public::cols::NUM_COLUMNS, public, Cs::Empty),
        mk_air("EXPECTED", 6, vec![take], Cs::Empty),
    ]
}

/// Rows (row-major) as columns, padded with zero rows to `2^log`.
pub fn transpose(rows: &[FE], width: usize, log: usize) -> Vec<Vec<FE>> {
    let n = rows.len() / width;
    assert!(n <= 1 << log, "{n} rows do not fit 2^{log}");
    (0..width)
        .into_par_iter()
        .map(|k| {
            let mut c: Vec<FE> = (0..n).map(|r| rows[r * width + k]).collect();
            c.resize(1 << log, FE::zero());
            c
        })
        .collect()
}

// ---------------------------- the compiled walk -----------------------------

/// Writes the extension ALU's zerocheck program (`crypto/math-cuda/zc_programs`)
/// and returns its SELECT line: today's extension ALU runs a compiled walk, so
/// the two forms compare only when this one does too.
pub fn export_xalu(dir: &str, slot: bool) -> Result<String, String> {
    use multilinear::gpu_fused::{LoweredFused, lower_fused, lower_fused_grid_split};
    use std::fmt::Write as _;
    let text = |e: &dyn std::fmt::Debug| format!("{e:?}");
    std::fs::create_dir_all(dir).map_err(|e| text(&e))?;
    let write = |l: &LoweredFused| -> Result<String, String> {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut eat = |w: u64| {
            for byte in w.to_le_bytes() {
                h = (h ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
            }
        };
        eat(l.num_slots as u64);
        let mut out = format!("{}\n", l.num_slots);
        for words in [&l.nodes, &l.base_consts] {
            eat(words.len() as u64);
            for &w in words {
                eat(w);
                write!(out, "{w:x} ").map_err(|e| text(&e))?;
            }
            out.push('\n');
        }
        std::fs::write(format!("{dir}/{h:016x}.zc"), out).map_err(|e| text(&e))?;
        Ok(format!("{h:016x}"))
    };
    let air = chip_air(XALU, slot);
    let layout = layout_of(&air, air.trace_layout().0, 4).map_err(|e| text(&e))?;
    let shape = layout.shape();
    let constraints = multilinear::fused::Constraints::<F>::from_extension(
        &shape.steps_as_ops(),
        shape.root_steps(),
        shape.selector_of_root(),
        shape.degree(),
    )
    .map_err(|e| text(&e))?;
    let full = lower_fused(&constraints).ok_or("a program that does not lower")?;
    let k = write(&full)?;
    let flags = match lower_fused_grid_split(&constraints) {
        Some([lo, hi]) => {
            let pair = format!("{} {}\n", write(&lo)?, write(&hi)?);
            std::fs::write(format!("{dir}/{k}.split"), pair).map_err(|e| text(&e))?;
            "sr"
        }
        None => "gr",
    };
    let name = if slot { "J3 XALU with the slot" } else { "J3 XALU" };
    Ok(format!("{k} {flags}  # {name}  ({} steps, scratch)", full.nodes.len() / 2))
}
