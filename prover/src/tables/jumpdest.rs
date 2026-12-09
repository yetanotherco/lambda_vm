//! JUMPDEST: the JUMPDEST-analysis call (`ECALL −23`, `executor::jumpdest`),
//! call-table kind 18. One row a 64 code bytes, one bitmap word; its fixed
//! step table JUMPDEST_STEP (kind 19, [`super::jumpdest_step`]) states what
//! each byte does.
//!
//! # A row
//!
//! Before the row runs, `T` is the call's timestamp, `S` the address of the
//! row's first code byte and `D` its bitmap word's (each a low word of two
//! checked 16-bit limbs and a high word), `R` the real bytes left less one
//! (`RLO + 2^16·RHI`), and `s[0]` the PUSH
//! data bytes pending. Lane `i` takes byte `b[i]`: it looks up
//! `(s[i], b[i], s[i+1], h[i])` on [`BusId::JumpDestStep`], so the next state
//! and the hit are the fixed table's for that state and byte, and `b[i]` a
//! byte. `v[i]` marks the real bytes, a prefix of the lanes (`v[0] = A`). The
//! row reads the eight code words its real bytes fall in at `T` (word `j` at
//! `v[8j]`, its eight bytes the lanes' `b`) and writes its bitmap word at
//! `T + 1`, halves `Σ_j 2^j·v[32k+j]·h[32k+j]`: a hit past the code's end, or
//! in a word not read, sets nothing.
//!
//! # A call
//!
//! A call's rows are a chain on [`BusId::JumpDestNext`]: the first (`F`)
//! receives the CPU's `Ecall` at `T` with `−23` and reads `x10 = D`,
//! `x11 = S`, `x12 = R + 1` (high word zero) at `T`, with `s[0] = 0`; every
//! other row receives `(T, S, Shi, D, Dhi, R, s[0])`, which a row that is not
//! the last (`E`) sends as `(T, S + 64, Shi, D + 8, Dhi, R − 64, s[64])`. A
//! row that is not the last holds 64 real bytes; the last holds `R + 1`
//! (1 to 64) and drops its end state, so a PUSH cut by the end of the code is
//! the walk's. `R` is checked below `2^17` on every row (a halfword and a
//! bit), so a link below zero has no receiver and each call is one chain from
//! its `Ecall` to its last row: its rows read the code's
//! `ceil(n/8)` words at `T` once each and write its `ceil(n/64)` bitmap words
//! at `T + 1` once each.
//!
//! The addresses are bound by the word messages: only PAGE_W mints a word
//! token, at an aligned key below `2^32`, so an unaligned operand, or one
//! crossing a `2^32` boundary of its low word, has no token to consume. The
//! low words' limbs are checked halfwords besides (as COPY_W's keys), so every
//! key a row names is canonical whatever the tokens.
//!
//! # Columns (271), interactions (84), constraints (139, degree 2)
//!
//! `A F E T`, `S` (two limbs and a high word), `D` (the same), `RLO RHI`,
//! `v[64]`, `b[64]`, `s[65]`, `h[64]`, `OUT[2]`. The interactions: the `Ecall`
//! receive, three register reads, `IS_HALF` on `RLO` and the four address
//! limbs, eight code-word reads, the bitmap write, the chain's receive and
//! send, the 64 lane lookups.

use stark::constraints::builder::{ConstraintBuilder, ConstraintSet};
use stark::lookup::{BusInteraction, BusValue, LinearTerm, Multiplicity};
use stark::trace::TraceTable;

use executor::jumpdest::{
    BYTES_PER_ROW, JUMPDEST_SYSCALL_NUMBER, bitmap_words, source_words, step,
};

use super::bitwise::{BitwiseOperation, BitwiseOperationType};
use super::gpack::{TraceForm, WidthHint, generate_main};
use super::types::{BusId, GoldilocksExtension, GoldilocksField, VmTable};
use super::word_memory::{access_message, column, term, word_of_bytes, write_message};

/// The call table's name, before its index is appended.
pub const NAME: &str = "JUMPDEST";

/// Code bytes (lanes) a row takes.
pub const LANES: usize = BYTES_PER_ROW as usize;
/// Code words a row reads at most.
pub const WORDS: usize = LANES / 8;

pub mod cols {
    use super::LANES;
    /// The row is a call's.
    pub const A: usize = 0;
    /// The call's first row.
    pub const F: usize = 1;
    /// The call's last row.
    pub const E: usize = 2;
    /// The call's timestamp.
    pub const T: usize = 3;
    /// The row's first code byte's address: its low word's two 16-bit limbs,
    /// its high word.
    pub const S_LO: [usize; 2] = [4, 5];
    pub const S_HI: usize = 6;
    /// The row's bitmap word's address, the same way.
    pub const D_LO: [usize; 2] = [7, 8];
    pub const D_HI: usize = 9;
    /// The real bytes left less one: `RLO + 2^16·RHI`.
    pub const RLO: usize = 10;
    pub const RHI: usize = 11;
    /// The real-byte prefix, a bit a lane.
    pub const V: usize = 12;
    /// The lanes' bytes.
    pub const B: usize = V + LANES;
    /// The PUSH data bytes pending before each lane, and after the last.
    pub const ST: usize = B + LANES;
    /// Each lane's hit (a JUMPDEST opcode).
    pub const H: usize = ST + LANES + 1;
    /// The bitmap word written, two 32-bit halves.
    pub const OUT: usize = H + LANES;
    pub const NUM_COLUMNS: usize = OUT + 2;
}

const _: () = assert!(cols::NUM_COLUMNS == 271);

/// The registers the call reads: the bitmap's address, the code's, the length.
pub const BITMAP_REGISTER: u64 = 10;
pub const CODE_REGISTER: u64 = 11;
pub const LENGTH_REGISTER: u64 = 12;

/// The timestamp offset the bitmap is written at, after the reads at `T`.
const WRITE_AT: i64 = 1;
const _: () = assert!(0 < WRITE_AT && WRITE_AT < super::cpu::TIMESTAMP_STRIDE as i64);

/// The number of interactions [`bus_interactions`] makes.
pub const NUM_INTERACTIONS: usize = 1 + 3 + 5 + WORDS + 1 + 2 + LANES;
/// The number of constraints [`JumpdestConstraints`] emits.
pub const NUM_CONSTRAINTS: usize = 4 + LANES + 2 + 1 + (LANES - 1) + 2 + 1 + 2;

/// One call as the walk read it: its timestamp, its operands, and the code's
/// whole words as memory held them at `T` (`8·ceil(len/8)` bytes; those past
/// `len` whatever memory held).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JumpdestOperation {
    pub timestamp: u64,
    pub bitmap: u64,
    pub code: u64,
    pub len: u64,
    pub bytes: Vec<u8>,
}

impl JumpdestOperation {
    /// The rows (bitmap words) the call takes.
    pub fn rows(&self) -> usize {
        bitmap_words(self.len) as usize
    }

    /// The bitmap the call writes: the executor's walk of the code.
    pub fn bitmap(&self) -> Vec<u64> {
        executor::jumpdest::analyze(&self.bytes[..self.len as usize])
    }
}

/// One row's values.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Row {
    pub first: bool,
    pub last: bool,
    pub timestamp: u64,
    pub s: u64,
    pub d: u64,
    /// The real bytes left less one.
    pub r: u64,
    /// The real bytes this row takes (`U`, 1 to 64).
    pub real: usize,
    pub bytes: [u8; LANES],
    pub states: [u8; LANES + 1],
    pub hits: [bool; LANES],
}

impl Row {
    /// The bitmap word the row writes: its real lanes' hits.
    pub fn word(&self) -> u64 {
        (0..self.real)
            .filter(|&i| self.hits[i])
            .fold(0, |w, i| w | 1 << i)
    }
}

/// The global row each call starts at, and one more: the rows' prefix sums.
pub fn row_starts(ops: &[JumpdestOperation]) -> Vec<usize> {
    let mut starts = Vec::with_capacity(ops.len() + 1);
    let mut at = 0;
    starts.push(0);
    for op in ops {
        at += op.rows();
        starts.push(at);
    }
    starts
}

/// The honest rows of `op`, its state carried lane by lane from 0.
pub fn call_rows(op: &JumpdestOperation) -> Vec<Row> {
    let n = op.len as usize;
    let mut state = 0u8;
    (0..op.rows())
        .map(|k| {
            let base = LANES * k;
            let real = (n - base).min(LANES);
            let mut bytes = [0u8; LANES];
            // The words the row reads: those holding a real byte, whole.
            let read = 8 * real.div_ceil(8);
            bytes[..read].copy_from_slice(&op.bytes[base..base + read]);
            let mut states = [0u8; LANES + 1];
            let mut hits = [false; LANES];
            states[0] = state;
            for i in 0..LANES {
                let (next, hit) = step(states[i], bytes[i]);
                states[i + 1] = next;
                hits[i] = hit;
            }
            state = states[LANES];
            Row {
                first: k == 0,
                last: k + 1 == op.rows(),
                timestamp: op.timestamp,
                s: op.code + (LANES * k) as u64,
                d: op.bitmap + 8 * k as u64,
                r: (n - 1 - base) as u64,
                real,
                bytes,
                states,
                hits,
            }
        })
        .collect()
}

/// The rows `[start, end)` of `ops`' calls laid end to end (`starts` their
/// [`row_starts`]): a table's.
pub fn rows_in(ops: &[JumpdestOperation], starts: &[usize], start: usize, end: usize) -> Vec<Row> {
    let mut out = Vec::with_capacity(end - start);
    if start >= end {
        return out;
    }
    let first = starts.partition_point(|&s| s <= start) - 1;
    for (op, &at) in ops[first..].iter().zip(&starts[first..]) {
        if at >= end {
            break;
        }
        for (k, row) in call_rows(op).into_iter().enumerate() {
            let global = at + k;
            if (start..end).contains(&global) {
                out.push(row);
            }
        }
    }
    out
}

/// Lays `row` out at table row `at`.
pub fn write_row(table: &mut impl VmTable, at: usize, row: &Row) {
    use cols::*;
    table.set_u64(at, A, 1);
    table.set_bool(at, F, row.first);
    table.set_bool(at, E, row.last);
    table.set_u64(at, T, row.timestamp);
    for (lo, hi, address) in [(S_LO, S_HI, row.s), (D_LO, D_HI, row.d)] {
        table.set_u64(at, lo[0], address & 0xFFFF);
        table.set_u64(at, lo[1], (address >> 16) & 0xFFFF);
        table.set_u64(at, hi, address >> 32);
    }
    table.set_u64(at, RLO, row.r & 0xFFFF);
    table.set_u64(at, RHI, row.r >> 16);
    for i in 0..LANES {
        table.set_bool(at, V + i, i < row.real);
        table.set_byte(at, B + i, row.bytes[i]);
        table.set_bool(at, H + i, row.hits[i]);
    }
    for i in 0..=LANES {
        table.set_byte(at, ST + i, row.states[i]);
    }
    let word = row.word();
    table.set_u64(at, OUT, word & 0xFFFF_FFFF);
    table.set_u64(at, OUT + 1, word >> 32);
}

/// The widths the call tables' traces needed so far in this process
/// (`tables::gpack`).
pub(crate) static WIDTHS: WidthHint = WidthHint::new();

/// A table of `rows` then all-zero padding to `num_rows`.
pub fn generate_rows(
    rows: &[Row],
    num_rows: usize,
    form: TraceForm,
) -> TraceTable<GoldilocksField, GoldilocksExtension> {
    generate_main!(form, &WIDTHS, num_rows, cols::NUM_COLUMNS, |table| {
        for (r, row) in rows.iter().enumerate() {
            write_row(table, r, row);
        }
    })
}

/// The table of rows `[start, end)` of `ops`' calls, `num_rows` rows.
pub fn try_generate_as(
    ops: &[JumpdestOperation],
    starts: &[usize],
    (start, end): (usize, usize),
    num_rows: usize,
    form: TraceForm,
) -> Result<TraceTable<GoldilocksField, GoldilocksExtension>, String> {
    if num_rows < end - start {
        return Err(format!(
            "{NAME}: {} rows do not fit {num_rows}",
            end - start
        ));
    }
    Ok(generate_rows(
        &rows_in(ops, starts, start, end),
        num_rows,
        form,
    ))
}

/// The halfwords a row of call `op` at its row `k` checks, in
/// [`bus_interactions`]' order: `RLO`, then the code's and the bitmap's low
/// limbs.
fn checked_halves(op: &JumpdestOperation, k: usize) -> [u64; 5] {
    let r = op.len - 1 - (LANES * k) as u64;
    let s = op.code + (LANES * k) as u64;
    let d = op.bitmap + 8 * k as u64;
    [r, s, s >> 16, d, d >> 16].map(|v| v & 0xFFFF)
}

/// The BITWISE lookups `ops`' rows send: `IS_HALF` five times a row.
pub fn bitwise_ops(ops: &[JumpdestOperation]) -> Vec<BitwiseOperation> {
    ops.iter()
        .flat_map(|op| (0..op.rows()).flat_map(move |k| checked_halves(op, k)))
        .map(|v| BitwiseOperation::halfword(BitwiseOperationType::IsHalf, v as u8, (v >> 8) as u8))
        .collect()
}

/// The step table's multiplicities: how often `ops`' lanes look up each
/// `(state, byte)` (at `256·state + byte`), every lane of every row.
pub fn step_counts(ops: &[JumpdestOperation]) -> Vec<u64> {
    let mut counts = vec![0u64; super::jumpdest_step::NUM_ROWS];
    for op in ops {
        for row in call_rows(op) {
            for i in 0..LANES {
                counts[256 * usize::from(row.states[i]) + usize::from(row.bytes[i])] += 1;
            }
        }
    }
    counts
}

/// The memory words a call accesses, `(address, timestamp, word, is_write)`:
/// the code's words read at `T`, the bitmap's written at `T + 1`.
pub fn word_accesses(op: &JumpdestOperation) -> Vec<(u64, u64, u64, bool)> {
    let mut out = Vec::with_capacity((source_words(op.len) + bitmap_words(op.len)) as usize);
    for (i, chunk) in op.bytes.chunks_exact(8).enumerate() {
        let word = u64::from_le_bytes(chunk.try_into().expect("eight bytes"));
        out.push((op.code + 8 * i as u64, op.timestamp, word, false));
    }
    for (i, word) in op.bitmap().into_iter().enumerate() {
        out.push((op.bitmap + 8 * i as u64, op.timestamp + 1, word, true));
    }
    out
}

// =========================================================================
// Bus interactions
// =========================================================================

fn plus(c: usize, k: i64) -> BusValue {
    BusValue::linear(vec![term(1, c), LinearTerm::Constant(k)])
}

/// An address's low word from its limbs, plus `k`.
fn low(limbs: [usize; 2], k: i64) -> BusValue {
    BusValue::linear(vec![
        term(1, limbs[0]),
        term(1 << 16, limbs[1]),
        LinearTerm::Constant(k),
    ])
}

/// `R + k` from its two limbs.
fn remaining(k: i64) -> BusValue {
    BusValue::linear(vec![
        term(1, cols::RLO),
        term(1 << 16, cols::RHI),
        LinearTerm::Constant(k),
    ])
}

/// A read of register `reg` → `(lo, hi)` at `T` on `Memw`, at the first row's
/// `F`: the MEMW register tuple `[value(8), 1, 2·reg, 0, value(8), T, 0, 1, 0,
/// 0]`.
fn register_read(reg: u64, lo: BusValue, hi: BusValue) -> BusInteraction {
    let zeros = || std::iter::repeat_n(BusValue::constant(0), 6);
    let mut v = Vec::with_capacity(24);
    v.extend([lo.clone(), hi.clone()]);
    v.extend(zeros());
    v.extend([
        BusValue::constant(1),
        BusValue::constant(2 * reg),
        BusValue::constant(0),
    ]);
    v.extend([lo, hi]);
    v.extend(zeros());
    v.extend([
        column(cols::T),
        BusValue::constant(0),
        BusValue::constant(1),
        BusValue::constant(0),
        BusValue::constant(0),
    ]);
    BusInteraction::sender(BusId::Memw, Multiplicity::Column(cols::F), v)
}

/// The chain's tuple at a row: `(T, S, Shi, D, Dhi, R, state)`, `S`, `D` and
/// `R` moved by `step` rows (64, 8 and −64 a row).
fn link(step: i64, state: usize) -> Vec<BusValue> {
    vec![
        column(cols::T),
        low(cols::S_LO, 64 * step),
        column(cols::S_HI),
        low(cols::D_LO, 8 * step),
        column(cols::D_HI),
        remaining(-64 * step),
        column(state),
    ]
}

/// JUMPDEST's 84 interactions (module docs).
pub fn bus_interactions() -> Vec<BusInteraction> {
    use cols::*;
    let mut out = Vec::with_capacity(NUM_INTERACTIONS);
    out.push(BusInteraction::receiver(
        BusId::Ecall,
        Multiplicity::Column(F),
        vec![
            column(T),
            BusValue::constant(0),
            BusValue::constant(JUMPDEST_SYSCALL_NUMBER & 0xFFFF_FFFF),
            BusValue::constant(JUMPDEST_SYSCALL_NUMBER >> 32),
        ],
    ));
    out.push(register_read(BITMAP_REGISTER, low(D_LO, 0), column(D_HI)));
    out.push(register_read(CODE_REGISTER, low(S_LO, 0), column(S_HI)));
    out.push(register_read(
        LENGTH_REGISTER,
        remaining(1),
        BusValue::constant(0),
    ));
    for limb in [RLO, S_LO[0], S_LO[1], D_LO[0], D_LO[1]] {
        out.push(BusInteraction::sender(
            BusId::IsHalfword,
            Multiplicity::Column(A),
            vec![column(limb)],
        ));
    }
    for j in 0..WORDS {
        let bytes: Vec<usize> = (B + 8 * j..B + 8 * j + 8).collect();
        let word = [word_of_bytes(&bytes[..4]), word_of_bytes(&bytes[4..])];
        out.push(BusInteraction::sender(
            BusId::MemWordMsg,
            Multiplicity::Column(V + 8 * j),
            access_message(
                [low(S_LO, 8 * j as i64), column(S_HI)],
                column(T),
                word.clone(),
                word,
            ),
        ));
    }
    out.push(BusInteraction::sender(
        BusId::MemWordMsg,
        Multiplicity::Column(A),
        write_message(
            [low(D_LO, 0), column(D_HI)],
            plus(T, WRITE_AT),
            [column(OUT), column(OUT + 1)],
        ),
    ));
    out.push(BusInteraction::receiver(
        BusId::JumpDestNext,
        Multiplicity::Diff(A, F),
        link(0, ST),
    ));
    out.push(BusInteraction::sender(
        BusId::JumpDestNext,
        Multiplicity::Diff(A, E),
        link(1, ST + LANES),
    ));
    for i in 0..LANES {
        out.push(BusInteraction::sender(
            BusId::JumpDestStep,
            Multiplicity::Column(A),
            vec![
                column(ST + i),
                column(B + i),
                column(ST + i + 1),
                column(H + i),
            ],
        ));
    }
    debug_assert_eq!(out.len(), NUM_INTERACTIONS);
    out
}

// =========================================================================
// Constraints
// =========================================================================

type Gl = GoldilocksField;
type Ext = GoldilocksExtension;

/// JUMPDEST's constraints, in order (each degree 2 at most):
/// - `A`, `F`, `E`, `RHI` and every `v[i]` a bit;
/// - `F·(1 − A)`, `E·(1 − A)`: only a call's row is first or last;
/// - `v[0] = A`, and `v[i+1]·(1 − v[i])`: the real lanes a prefix;
/// - `(A − E)·(64 − U)`: a row that is not the last takes 64 bytes;
/// - `E·(R + 1 − U)`: the last takes every byte left;
/// - `F·s[0]`: a call starts with no PUSH data pending;
/// - each half of `OUT` the sum of its real lanes' hits.
///
/// `U = Σ v[i]`.
#[derive(Clone, Copy)]
pub struct JumpdestConstraints;

impl ConstraintSet<Gl, Ext> for JumpdestConstraints {
    fn max_degree(&self) -> usize {
        2
    }

    fn eval<B: ConstraintBuilder<Gl, Ext>>(&self, b: &mut B) {
        body(b, &|_| false);
    }
}

/// A test's mutant of the constraints: those at the listed indices emitted
/// as zero.
#[cfg(test)]
pub(crate) struct JumpdestMutant(pub(crate) Vec<usize>);

#[cfg(test)]
impl ConstraintSet<Gl, Ext> for JumpdestMutant {
    fn max_degree(&self) -> usize {
        2
    }

    fn eval<B: ConstraintBuilder<Gl, Ext>>(&self, b: &mut B) {
        body(b, &|i| self.0.contains(&i));
    }
}

/// The constraints' indices.
pub mod constraint {
    use super::LANES;
    /// `A`, `F`, `E`, `RHI` a bit.
    pub const FLAG_BITS: usize = 0;
    /// `v[i]` a bit.
    pub const V_BITS: usize = 4;
    /// `F·(1 − A)` and `E·(1 − A)`.
    pub const FIRST_ACTIVE: usize = V_BITS + LANES;
    pub const LAST_ACTIVE: usize = FIRST_ACTIVE + 1;
    /// `v[0] = A`.
    pub const V_START: usize = LAST_ACTIVE + 1;
    /// `v[i+1]·(1 − v[i])`, `i = 0 … 62`.
    pub const V_PREFIX: usize = V_START + 1;
    /// `(A − E)·(64 − U)`.
    pub const FULL: usize = V_PREFIX + LANES - 1;
    /// `E·(R + 1 − U)`.
    pub const END: usize = FULL + 1;
    /// `F·s[0]`.
    pub const START_STATE: usize = END + 1;
    /// The two halves of `OUT`.
    pub const OUT: usize = START_STATE + 1;
}

const _: () = assert!(constraint::OUT + 2 == NUM_CONSTRAINTS);

fn body<B: ConstraintBuilder<Gl, Ext>>(b: &mut B, skip: &dyn Fn(usize) -> bool) {
    use cols::*;
    let emit = |b: &mut B, i: usize, e: B::Expr| {
        let e = if skip(i) { b.zero() } else { e };
        b.emit_base(i, e);
    };
    let main = |b: &B, c: usize| b.main(0, c);
    let bit = |b: &B, c: usize| {
        let x = main(b, c);
        x.clone() * (b.one() - x)
    };
    for (k, c) in [A, F, E, RHI].into_iter().enumerate() {
        let e = bit(b, c);
        emit(b, constraint::FLAG_BITS + k, e);
    }
    for i in 0..LANES {
        let e = bit(b, V + i);
        emit(b, constraint::V_BITS + i, e);
    }
    let a = main(b, A);
    let e = main(b, F) * (b.one() - a.clone());
    emit(b, constraint::FIRST_ACTIVE, e);
    let e = main(b, E) * (b.one() - a.clone());
    emit(b, constraint::LAST_ACTIVE, e);
    let e = main(b, V) - a.clone();
    emit(b, constraint::V_START, e);
    for i in 0..LANES - 1 {
        let e = main(b, V + i + 1) * (b.one() - main(b, V + i));
        emit(b, constraint::V_PREFIX + i, e);
    }
    let u = (0..LANES)
        .map(|i| main(b, V + i))
        .reduce(|s, t| s + t)
        .expect("lanes");
    let e = (a - main(b, E)) * (b.const_base(LANES as u64) - u.clone());
    emit(b, constraint::FULL, e);
    let r = main(b, RLO) + b.const_base(1 << 16) * main(b, RHI);
    let e = main(b, E) * (r + b.one() - u);
    emit(b, constraint::END, e);
    let e = main(b, F) * main(b, ST);
    emit(b, constraint::START_STATE, e);
    for k in 0..2 {
        let sum = (0..32)
            .map(|j| {
                let i = 32 * k + j;
                b.const_base(1 << j) * (main(b, V + i) * main(b, H + i))
            })
            .reduce(|s, t| s + t)
            .expect("lanes");
        let e = main(b, OUT + k) - sum;
        emit(b, constraint::OUT + k, e);
    }
}

#[cfg(test)]
#[path = "jumpdest_tests.rs"]
pub(super) mod tests;
