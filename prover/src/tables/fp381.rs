//! FP381 and FP2_381: one operation in BLS12-381's base field `Fp`, or in
//! `Fp2 = Fp[u]/(u² + 1)`, a row; the calls of [`executor::fp381`]
//! (`ECALL −19` and `−20`), under the word memory format.
//!
//! The two tables are one layout with one or two components
//! ([`Layout::components`]). For 384-bit `X`, `Y` read from memory (each
//! component of them) and `D` written, a row proves for every component
//!
//! ```text
//!   N = Q·p + D,   0 ≤ D < p,
//! ```
//!
//! over the integers, with `p` the field's modulus (a constant of the table),
//! `Q` a signed witness, and `N` the operation's numerator:
//!
//! ```text
//!   Fp:   X·Y,  X + Y,  X − Y
//!   Fp2:  (x0·y0 − x1·y1,  x0·y1 + x1·y0),  (x0 + y0, x1 + y1),  (x0 − y0, x1 − y1)
//! ```
//!
//! `D` is then the one residue of `N`, whatever `X` and `Y` are (reduced or
//! not). The row leans on nothing the guest checked.
//!
//! ## Columns (12 + 215 a component: 227 and 442)
//!
//! The timestamp; the three addresses (result, `X`, `Y`; two 32-bit words
//! each); `MU`; the one-hot operation flags `F_MUL`, `F_ADD`, `F_SUB`; then a
//! block a kind, each holding its components one after another: `X`, `Y`,
//! `D` as 24 limbs of 16 bits, `Q` as 25 (the top one holds `Q`'s top limb
//! plus `2^15`: `Q` is signed), the 47 carries of the identity as a 16-bit
//! `LO` and an 8-bit `HI`, and `SUB`, the 24 limbs of `D + 2^384 − p`.
//!
//! ## The identity at 16-bit limb positions
//!
//! For each component and position `k = 0..48`:
//!
//! ```text
//!   2^16·C_k − C_{k−1} − S_k = 0,   C_{−1} = 0,   C_47 = 0 (no column),
//!   S_k = F_MUL·M_k + (F_ADD + F_SUB)·X_k + (F_ADD − F_SUB)·Y_k − Σ_j q_j·P_{k−j} − D_k,
//!   q_j = Q_j (j < 24),   q_24 = Q_24 − 2^15·MU,
//!   C_k = LO_k + 2^16·HI_k − 2^23·MU   (k < 47),
//! ```
//!
//! `M_k` the product term at the position: `Σ_j X_j·Y_{k−j}` in `Fp`;
//! `Σ_j (x0_j·y0_{k−j} − x1_j·y1_{k−j})` and `Σ_j (x0_j·y1_{k−j} +
//! x1_j·y0_{k−j})` for `Fp2`'s two components.
//!
//! Why it is sound: every limb is below `2^16` (`IS_HALF`), so at most 72
//! products of two limbs land at a position and `|S_k| < 2^39`; every carry
//! is in `[−2^23, 2^23)` by its checks; so each constraint's terms are below
//! `2^41` in size, far below the field's half, and each holds over the
//! integers. They telescope: `Σ_k 2^{16k}·S_k = 2^768·C_47 − C_{−1} = 0`,
//! which is `N − Q·p − D = 0`. On a row the flags are one-hot (each a bit,
//! their sum `MU`, a bit), so exactly one numerator is selected, and the
//! operation register `a3` is read as `F_ADD + 2·F_SUB`: it names the flag.
//!
//! The honest carries are within `±2^22.2` for any limbs in range, so the
//! carry check never refuses an honest call, and `|Q| < 2^389` for any
//! operands, well inside the 25 limbs.
//!
//! ## `D < p`
//!
//! `p + SUB = D + 2^384`, twelve carries at 32-bit word positions, each the
//! linear form `(P_w·MU + SUB_w + c_{w−1} − D_w) / 2^32`, the first eleven
//! bits, the last `MU`. With `SUB < 2^384` (`IS_HALF` on its limbs),
//! `D = p + SUB − 2^384 < p`.
//!
//! ## Memory
//!
//! Registers are read as ECREC reads them (`x11` at `T`, `x12` and `x13` at
//! `T + 1`, `x10` at `T + 2`). `X`'s words are read at `T`, `Y`'s at `T + 1`
//! (access messages, old = new), and `D`'s are written at `T + 2` (write
//! messages), on [`BusId::MemWordMsg`]; every limb of every word is checked
//! in the row, so the words it writes are canonical and the words it reads
//! are the row's limbs. A word takes one access a timestamp, so with three
//! timestamps the three places may alias in any way.
//!
//! Padding rows are all zero: every interaction is gated by `MU`, and so are
//! the carries' offset, the quotient's and the modulus in the bound.

// Limb arithmetic reads several arrays at one position: loops over the
// position say so most plainly.
#![allow(clippy::needless_range_loop)]

use stark::constraints::builder::{ConstraintBuilder, ConstraintSet};
use stark::lookup::{BusInteraction, BusValue, LinearTerm, Multiplicity, Packing};
use stark::trace::TraceTable;

use executor::fp381::{Field, FieldCall, FieldOp, P, QUOTIENT_LIMBS, QUOTIENT_TOP_OFFSET, U384};

use super::bitwise::{BitwiseOperation, BitwiseOperationType};
use super::gpack::{TraceForm, WidthHint, generate_main};
use super::types::{BusId, FE, GoldilocksExtension, GoldilocksField, VmTable};
use super::word_memory::{access_message, write_message};
use crate::constraints::templates::INV_SHIFT_32;

/// The name the AIR set gives a table of `field`: `FP381[i]` or `FP2_381[i]`.
pub const fn name(field: Field) -> &'static str {
    match field {
        Field::Fp => "FP381",
        Field::Fp2 => "FP2_381",
    }
}

/// 16-bit limbs of a 384-bit value.
pub const LIMBS: usize = 24;
/// 16-bit limbs of a quotient.
pub const Q_LIMBS: usize = QUOTIENT_LIMBS;
/// Limb positions the identity spans: `Q·p` reaches position 47.
pub const POSITIONS: usize = Q_LIMBS + LIMBS - 1;
/// Carries the identity holds a component (`C_47` is zero).
pub const CARRIES: usize = POSITIONS - 1;
/// The offset that makes every carry a 24-bit number: `C + 2^23` is
/// `LO + 2^16·HI` with `LO < 2^16`, `HI < 2^8`.
pub const CARRY_OFFSET: i64 = 1 << 23;
/// 64-bit words of a component.
pub const WORDS: usize = 6;
/// 32-bit words of a component: the `D < p` chain's carries.
pub const BOUND_CARRIES: usize = 12;

/// The modulus's 16-bit limbs, least significant first.
pub const P16: [u16; LIMBS] = {
    let mut out = [0u16; LIMBS];
    let mut i = 0;
    while i < LIMBS {
        out[i] = (P[i / 4] >> (16 * (i % 4))) as u16;
        i += 1;
    }
    out
};

/// The columns every row leads with.
pub mod cols {
    pub const TIMESTAMP_0: usize = 0;
    pub const TIMESTAMP_1: usize = 1;
    /// The result's address (`x10`), low and high 32-bit words.
    pub const ADDR_D_0: usize = 2;
    pub const ADDR_D_1: usize = 3;
    /// `X`'s address (`x11`).
    pub const ADDR_X_0: usize = 4;
    pub const ADDR_X_1: usize = 5;
    /// `Y`'s address (`x12`).
    pub const ADDR_Y_0: usize = 6;
    pub const ADDR_Y_1: usize = 7;
    /// 1 on a call's row, 0 on padding.
    pub const MU: usize = 8;
    /// The operation, one-hot: multiply, add, subtract.
    pub const F_MUL: usize = 9;
    pub const F_ADD: usize = 10;
    pub const F_SUB: usize = 11;
    /// The first limb column.
    pub const FIXED: usize = 12;
}

/// Where a table of one or two components holds its limbs, and its counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    /// 1 (`Fp`) or 2 (`Fp2`).
    pub components: usize,
}

impl Layout {
    pub const fn of(field: Field) -> Self {
        Self {
            components: field.components(),
        }
    }

    /// Component `c`'s 24 limbs of `X`.
    pub const fn x(self, c: usize) -> usize {
        cols::FIXED + LIMBS * c
    }

    pub const fn y(self, c: usize) -> usize {
        cols::FIXED + LIMBS * (self.components + c)
    }

    pub const fn d(self, c: usize) -> usize {
        cols::FIXED + LIMBS * (2 * self.components + c)
    }

    /// Component `c`'s 25 quotient limbs.
    pub const fn q(self, c: usize) -> usize {
        cols::FIXED + 3 * LIMBS * self.components + Q_LIMBS * c
    }

    /// Component `c`'s 47 carries' low 16 bits.
    pub const fn lo(self, c: usize) -> usize {
        self.q(self.components) + CARRIES * c
    }

    /// Component `c`'s 47 carries' high bytes.
    pub const fn hi(self, c: usize) -> usize {
        self.lo(self.components) + CARRIES * c
    }

    /// Component `c`'s 24 limbs of `D + 2^384 − p`.
    pub const fn sub(self, c: usize) -> usize {
        self.hi(self.components) + LIMBS * c
    }

    pub const fn num_columns(self) -> usize {
        self.sub(self.components)
    }

    /// Five flag rules, then a component's identity at every position, then
    /// a component's bound chain.
    pub const fn num_constraints(self) -> usize {
        self.bound(self.components)
    }

    /// The first constraint of component `c`'s identity.
    pub const fn identity(self, c: usize) -> usize {
        5 + POSITIONS * c
    }

    /// The first constraint of component `c`'s `D < p` chain.
    pub const fn bound(self, c: usize) -> usize {
        5 + POSITIONS * self.components + BOUND_CARRIES * c
    }

    /// The `Ecall` receive, four register reads, the word messages, the
    /// `IS_HALF` checks and the byte pairs.
    pub const fn num_interactions(self) -> usize {
        let c = self.components;
        5 + 3 * WORDS * c + (4 * LIMBS + Q_LIMBS + CARRIES) * c + (CARRIES * c).div_ceil(2)
    }
}

const _: () = assert!(Layout { components: 1 }.num_columns() == 227);
const _: () = assert!(Layout { components: 2 }.num_columns() == 442);
const _: () = assert!(Layout { components: 1 }.num_constraints() == 65);
const _: () = assert!(Layout { components: 2 }.num_constraints() == 125);
const _: () = assert!(Layout { components: 1 }.num_interactions() == 215);
const _: () = assert!(Layout { components: 2 }.num_interactions() == 424);

// =========================================================================
// The operation and its witness
// =========================================================================

/// One call: its timestamp, its three addresses, and the executor's operands
/// and answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fp381Operation {
    pub timestamp: u64,
    pub addr_d: u64,
    pub addr_x: u64,
    pub addr_y: u64,
    pub call: FieldCall,
}

/// A 384-bit value's 16-bit limbs.
pub(crate) fn limbs16(v: &U384) -> [u16; LIMBS] {
    std::array::from_fn(|i| (v[i / 4] >> (16 * (i % 4))) as u16)
}

/// A quotient's 25 limbs, as the columns hold them.
pub(crate) fn q_limbs(q: &[u64; 7]) -> [u16; Q_LIMBS] {
    std::array::from_fn(|i| (q[i / 4] >> (16 * (i % 4))) as u16)
}

/// A row's values as integers: what the identity reads. A test may put any
/// entry out of its range.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RowLimbs {
    pub(crate) components: usize,
    /// Each component's limbs, one component after another.
    pub(crate) x: Vec<i64>,
    pub(crate) y: Vec<i64>,
    pub(crate) d: Vec<i64>,
    /// Each component's 25 quotient columns (the top one with its offset).
    pub(crate) q: Vec<i64>,
    /// `F_MUL`, `F_ADD`, `F_SUB`.
    pub(crate) flags: [i64; 3],
    pub(crate) mu: i64,
}

impl RowLimbs {
    /// The limbs of `op`'s row.
    pub(crate) fn of(op: &Fp381Operation) -> Self {
        let call = &op.call;
        let components = call.field.components();
        let limbs = |v: &[U384; 2]| -> Vec<i64> {
            (0..components)
                .flat_map(|c| limbs16(&v[c]).map(i64::from))
                .collect()
        };
        let mut flags = [0; 3];
        flags[call.op as usize] = 1;
        Self {
            components,
            x: limbs(&call.x),
            y: limbs(&call.y),
            d: limbs(&call.answer.d),
            q: (0..components)
                .flat_map(|c| q_limbs(&call.answer.q[c]).map(i64::from))
                .collect(),
            flags,
            mu: 1,
        }
    }

    /// Component `c`'s product term at position `k`.
    fn product(&self, c: usize, k: usize) -> i64 {
        let (x, y) = (&self.x, &self.y);
        let conv = |a: usize, b: usize| -> i64 {
            (k.saturating_sub(LIMBS - 1)..=k.min(LIMBS - 1))
                .map(|j| x[LIMBS * a + j] * y[LIMBS * b + k - j])
                .sum()
        };
        if k > 2 * (LIMBS - 1) {
            return 0;
        }
        match (self.components, c) {
            (1, _) => conv(0, 0),
            (_, 0) => conv(0, 0) - conv(1, 1),
            _ => conv(0, 1) + conv(1, 0),
        }
    }

    /// `S_k` at each limb position of component `c`, as the constraints
    /// compute it, over the integers.
    pub(crate) fn terms(&self, c: usize) -> [i64; POSITIONS] {
        let [f_mul, f_add, f_sub] = self.flags;
        let q = |j: usize| {
            let v = self.q[Q_LIMBS * c + j];
            if j == Q_LIMBS - 1 {
                v - QUOTIENT_TOP_OFFSET as i64 * self.mu
            } else {
                v
            }
        };
        std::array::from_fn(|k| {
            let qp: i64 = (k.saturating_sub(LIMBS - 1)..=k.min(Q_LIMBS - 1))
                .map(|j| q(j) * i64::from(P16[k - j]))
                .sum();
            let mut s = f_mul * self.product(c, k) - qp;
            if k < LIMBS {
                s += (f_add + f_sub) * self.x[LIMBS * c + k]
                    + (f_add - f_sub) * self.y[LIMBS * c + k]
                    - self.d[LIMBS * c + k];
            }
            s
        })
    }

    /// The carry chain of component `c`'s terms, `C_k = (C_{k−1} + S_k) /
    /// 2^16` (floored) for `k < 47`, and whether the chain is exact: every
    /// division exact and `C_46 + S_47 = 0`, which an honest row's are.
    pub(crate) fn carries(&self, c: usize) -> ([i64; CARRIES], bool) {
        let terms = self.terms(c);
        let mut carries = [0i64; CARRIES];
        let mut prev = 0i64;
        let mut exact = true;
        for (k, carry) in carries.iter_mut().enumerate() {
            let s = prev + terms[k];
            exact &= s.rem_euclid(1 << 16) == 0;
            prev = s.div_euclid(1 << 16);
            *carry = prev;
        }
        exact &= prev + terms[POSITIONS - 1] == 0;
        (carries, exact)
    }
}

/// A carry's `(LO, HI)`: `C + 2^23 = LO + 2^16·HI`, `LO` in `0..2^16`. A carry
/// outside `[−2^23, 2^23)` gives an `HI` outside `0..2^8`, which its check
/// refuses.
pub(crate) fn split_carry(c: i64) -> (u64, i64) {
    let v = c + CARRY_OFFSET;
    let lo = v.rem_euclid(1 << 16);
    (lo as u64, (v - lo) >> 16)
}

/// `D + 2^384 − p` (that is `D − p mod 2^384`) as 24 limbs.
pub(crate) fn sub_limbs(d: &U384) -> [u16; LIMBS] {
    let mut out = [0u64; 6];
    let mut borrow = false;
    for i in 0..6 {
        let (s, b1) = d[i].overflowing_sub(P[i]);
        let (s, b2) = s.overflowing_sub(u64::from(borrow));
        out[i] = s;
        borrow = b1 || b2;
    }
    limbs16(&out)
}

fn below_p(a: &U384) -> bool {
    for i in (0..6).rev() {
        if a[i] != P[i] {
            return a[i] < P[i];
        }
    }
    false
}

/// Why `op`'s row cannot be laid out, if it cannot: its answer is not its
/// operands' (the identity does not hold exactly, or `D ≥ p`), or a carry's
/// high part is not a byte, or the quotient's top bits are set.
pub(crate) fn row_problem(op: &Fp381Operation) -> Option<String> {
    let limbs = RowLimbs::of(op);
    for c in 0..limbs.components {
        if !below_p(&op.call.answer.d[c]) {
            return Some(format!("component {c}: D ≥ p"));
        }
        if op.call.answer.q[c][6] >> 16 != 0 {
            return Some(format!("component {c}: the quotient is past 25 limbs"));
        }
        let (carries, exact) = limbs.carries(c);
        if !exact {
            return Some(format!("component {c}: N = Q·p + D does not hold"));
        }
        if let Some(&bad) = carries
            .iter()
            .find(|&&k| !(0..1 << 8).contains(&split_carry(k).1))
        {
            return Some(format!("component {c}: carry {bad} is out of range"));
        }
    }
    None
}

// =========================================================================
// Trace generation
// =========================================================================

/// The widths the tables' traces needed so far in this process
/// (`tables::gpack`), a field.
static WIDTHS_FP: WidthHint = WidthHint::new();
static WIDTHS_FP2: WidthHint = WidthHint::new();

pub(crate) fn widths(field: Field) -> &'static WidthHint {
    match field {
        Field::Fp => &WIDTHS_FP,
        Field::Fp2 => &WIDTHS_FP2,
    }
}

pub(crate) fn fe_from_i64(c: i64) -> FE {
    if c >= 0 {
        FE::from(c as u64)
    } else {
        FE::zero() - FE::from(c.unsigned_abs())
    }
}

/// `field`'s table of `ops`, wide, padded to a power of two (at least four
/// rows). Unchecked: a broken op is laid out with the carries its
/// constraints refuse (what the tamper tests build); the finish builds with
/// [`try_generate_fp381_trace_as`].
pub fn generate_fp381_trace(
    field: Field,
    ops: &[Fp381Operation],
) -> TraceTable<GoldilocksField, GoldilocksExtension> {
    generate_rows(
        field,
        ops,
        ops.len().next_power_of_two().max(4),
        TraceForm::Wide,
    )
}

/// `field`'s table of `ops` in `form`, `num_rows` rows, refusing an op of
/// another field and an op its row cannot hold ([`row_problem`]), named by
/// its row and timestamp.
pub fn try_generate_fp381_trace_as(
    field: Field,
    ops: &[Fp381Operation],
    num_rows: usize,
    form: TraceForm,
) -> Result<TraceTable<GoldilocksField, GoldilocksExtension>, String> {
    let name = name(field);
    if num_rows < ops.len() {
        return Err(format!(
            "{name}: {} calls do not fit {num_rows} rows",
            ops.len()
        ));
    }
    if let Some((row, op, why)) = ops.iter().enumerate().find_map(|(i, op)| {
        let why = if op.call.field == field {
            row_problem(op)
        } else {
            Some(format!("a {:?} call", op.call.field))
        };
        why.map(|w| (i, op, w))
    }) {
        return Err(format!(
            "{name} call {row} (timestamp {}): {why}",
            op.timestamp
        ));
    }
    Ok(generate_rows(field, ops, num_rows, form))
}

fn generate_rows(
    field: Field,
    ops: &[Fp381Operation],
    num_rows: usize,
    form: TraceForm,
) -> TraceTable<GoldilocksField, GoldilocksExtension> {
    let layout = Layout::of(field);
    generate_main!(
        form,
        widths(field),
        num_rows,
        layout.num_columns(),
        |table| {
            for (row, op) in ops.iter().enumerate() {
                write_row(table, layout, row, op);
            }
        }
    )
}

fn write_row(table: &mut impl VmTable, layout: Layout, row: usize, op: &Fp381Operation) {
    let call = &op.call;
    table.set_dword_wl(row, cols::TIMESTAMP_0, op.timestamp);
    table.set_dword_wl(row, cols::ADDR_D_0, op.addr_d);
    table.set_dword_wl(row, cols::ADDR_X_0, op.addr_x);
    table.set_dword_wl(row, cols::ADDR_Y_0, op.addr_y);
    table.set_fe(row, cols::MU, FE::one());
    let flag = match call.op {
        FieldOp::Mul => cols::F_MUL,
        FieldOp::Add => cols::F_ADD,
        FieldOp::Sub => cols::F_SUB,
    };
    table.set_fe(row, flag, FE::one());
    let limbs = RowLimbs::of(op);
    for c in 0..layout.components {
        table.set_halves(row, layout.x(c), &limbs16(&call.x[c]));
        table.set_halves(row, layout.y(c), &limbs16(&call.y[c]));
        table.set_halves(row, layout.d(c), &limbs16(&call.answer.d[c]));
        table.set_halves(row, layout.q(c), &q_limbs(&call.answer.q[c]));
        let (carries, _) = limbs.carries(c);
        for (k, &carry) in carries.iter().enumerate() {
            let (lo, hi) = split_carry(carry);
            table.set_u64(row, layout.lo(c) + k, lo);
            table.set_fe(row, layout.hi(c) + k, fe_from_i64(hi));
        }
        table.set_halves(row, layout.sub(c), &sub_limbs(&call.answer.d[c]));
    }
}

/// The BITWISE lookups `op`'s row sends, in the order [`bus_interactions`]
/// lists them: `IS_HALF` on every limb of `X`, `Y`, `D`, `Q`, the carries'
/// `LO`, then `SUB`; then the carries' `HI` in byte pairs (the last with 0
/// when their number is odd).
pub fn bitwise_ops(op: &Fp381Operation) -> Vec<BitwiseOperation> {
    let call = &op.call;
    let components = call.field.components();
    let half =
        |v: u16| BitwiseOperation::halfword(BitwiseOperationType::IsHalf, v as u8, (v >> 8) as u8);
    let limbs = RowLimbs::of(op);
    let split: Vec<(u64, i64)> = (0..components)
        .flat_map(|c| limbs.carries(c).0.map(split_carry))
        .collect();
    let mut out = Vec::with_capacity(Layout { components }.num_interactions());
    for v in [&call.x, &call.y, &call.answer.d] {
        for c in 0..components {
            out.extend(limbs16(&v[c]).map(half));
        }
    }
    for c in 0..components {
        out.extend(q_limbs(&call.answer.q[c]).map(half));
    }
    out.extend(split.iter().map(|&(lo, _)| half(lo as u16)));
    for c in 0..components {
        out.extend(sub_limbs(&call.answer.d[c]).map(half));
    }
    for pair in split.chunks(2) {
        let second = pair.get(1).map_or(0, |&(_, hi)| hi as u8);
        out.push(BitwiseOperation::byte_op(
            BitwiseOperationType::AreBytes,
            pair[0].1 as u8,
            second,
        ));
    }
    out
}

/// One of a call's word accesses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WordAccess {
    pub address: u64,
    pub timestamp: u64,
    /// The word a read carries, or the word a write puts.
    pub word: u64,
    pub is_write: bool,
}

/// The call's word accesses, in timestamp order: `X`'s words read at `T`,
/// `Y`'s at `T + 1`, the result's written at `T + 2`.
pub fn word_accesses(op: &Fp381Operation) -> Vec<WordAccess> {
    let call = &op.call;
    let words = WORDS * call.field.components();
    let t = op.timestamp;
    let mut out = Vec::with_capacity(3 * words);
    for (base, at, value, is_write) in [
        (op.addr_x, t, &call.x, false),
        (op.addr_y, t + 1, &call.y, false),
        (op.addr_d, t + 2, &call.answer.d, true),
    ] {
        for i in 0..words {
            out.push(WordAccess {
                address: base + 8 * i as u64,
                timestamp: at,
                word: value[i / WORDS][i % WORDS],
                is_write,
            });
        }
    }
    out
}

// =========================================================================
// Bus interactions
// =========================================================================

pub(crate) fn packed(col: usize) -> BusValue {
    BusValue::Packed {
        start_column: col,
        packing: Packing::Direct,
    }
}

pub(crate) fn term(coefficient: i64, column: usize) -> LinearTerm {
    LinearTerm::Column {
        coefficient,
        column,
    }
}

pub(crate) fn col_plus(col: usize, k: i64) -> BusValue {
    BusValue::linear(vec![term(1, col), LinearTerm::Constant(k)])
}

/// A register's value `[lo, hi]` read at `ts`: the MEMW register tuple
/// `[value[8], 1, 2·reg, 0, value[8], ts_lo, ts_hi, 1, 0, 0]` (ECREC's).
fn register_read(reg: u64, lo: BusValue, hi: BusValue, ts: BusValue) -> BusInteraction {
    let mut value: Vec<BusValue> = vec![lo, hi];
    value.extend(std::iter::repeat_n(BusValue::constant(0), 6));
    let mut v = Vec::with_capacity(24);
    v.extend(value.clone());
    v.push(BusValue::constant(1));
    v.push(BusValue::constant(2 * reg));
    v.push(BusValue::constant(0));
    v.extend(value);
    v.push(ts);
    v.push(packed(cols::TIMESTAMP_1));
    v.push(BusValue::constant(1));
    v.push(BusValue::constant(0));
    v.push(BusValue::constant(0));
    BusInteraction::sender(BusId::Memw, Multiplicity::Column(cols::MU), v)
}

/// Word `w` (`0..6`) of the 24 limbs at `start`, as its two 32-bit halves.
pub(crate) fn word_of_limbs(start: usize, w: usize) -> [BusValue; 2] {
    let half = |h: usize| {
        let l = start + 4 * w + 2 * h;
        BusValue::linear(vec![term(1, l), term(1 << 16, l + 1)])
    };
    [half(0), half(1)]
}

/// The interactions of `field`'s table (215 and 424), all at `MU`: the
/// `Ecall` receive, four register reads, the word messages (`X`, `Y`, the
/// result), the `IS_HALF` checks, the byte pairs.
pub fn bus_interactions(field: Field) -> Vec<BusInteraction> {
    let layout = Layout::of(field);
    let number = field.syscall_number();
    let mu = || Multiplicity::Column(cols::MU);
    let ts = |k: i64| col_plus(cols::TIMESTAMP_0, k);
    let mut out = Vec::with_capacity(layout.num_interactions());

    out.push(BusInteraction::receiver(
        BusId::Ecall,
        mu(),
        vec![
            ts(0),
            packed(cols::TIMESTAMP_1),
            BusValue::constant(number & 0xFFFF_FFFF),
            BusValue::constant(number >> 32),
        ],
    ));

    out.push(register_read(
        11,
        packed(cols::ADDR_X_0),
        packed(cols::ADDR_X_1),
        ts(0),
    ));
    out.push(register_read(
        12,
        packed(cols::ADDR_Y_0),
        packed(cols::ADDR_Y_1),
        ts(1),
    ));
    out.push(register_read(
        13,
        BusValue::linear(vec![term(1, cols::F_ADD), term(2, cols::F_SUB)]),
        BusValue::constant(0),
        ts(1),
    ));
    out.push(register_read(
        10,
        packed(cols::ADDR_D_0),
        packed(cols::ADDR_D_1),
        ts(2),
    ));

    let address = |lo: usize, hi: usize, c: usize, w: usize| {
        [col_plus(lo, 8 * (WORDS * c + w) as i64), packed(hi)]
    };
    for (lo, hi, at, start) in [
        (cols::ADDR_X_0, cols::ADDR_X_1, 0, layout.x(0)),
        (cols::ADDR_Y_0, cols::ADDR_Y_1, 1, layout.y(0)),
    ] {
        for c in 0..layout.components {
            for w in 0..WORDS {
                let word = word_of_limbs(start + LIMBS * c, w);
                out.push(BusInteraction::sender(
                    BusId::MemWordMsg,
                    mu(),
                    access_message(address(lo, hi, c, w), ts(at), word.clone(), word),
                ));
            }
        }
    }
    for c in 0..layout.components {
        for w in 0..WORDS {
            out.push(BusInteraction::sender(
                BusId::MemWordMsg,
                mu(),
                write_message(
                    address(cols::ADDR_D_0, cols::ADDR_D_1, c, w),
                    ts(2),
                    word_of_limbs(layout.d(c), w),
                ),
            ));
        }
    }

    // X, Y, D, Q and LO are one run of columns; SUB follows HI.
    let halves = (cols::FIXED..layout.hi(0)).chain(layout.sub(0)..layout.num_columns());
    for c in halves {
        out.push(BusInteraction::sender(
            BusId::IsHalfword,
            mu(),
            vec![packed(c)],
        ));
    }
    let his = CARRIES * layout.components;
    for m in 0..his.div_ceil(2) {
        let second = if 2 * m + 1 < his {
            packed(layout.hi(0) + 2 * m + 1)
        } else {
            BusValue::constant(0)
        };
        out.push(BusInteraction::sender(
            BusId::AreBytes,
            mu(),
            vec![packed(layout.hi(0) + 2 * m), second],
        ));
    }
    debug_assert_eq!(out.len(), layout.num_interactions());
    out
}

// =========================================================================
// Constraints
// =========================================================================

/// The constraints of a field's table (65 and 125, degree 3). Index map:
///   0         : IS_BIT(MU)
///   1, 2, 3   : IS_BIT(F_MUL), IS_BIT(F_ADD), IS_BIT(F_SUB)
///   4         : MU − F_MUL − F_ADD − F_SUB
///   then, a component: the identity at limb positions 0..48
///   ([`Layout::identity`]);
///   then, a component: the `D < p` chain's carries 0..11, each a bit, and
///   the twelfth minus `MU` ([`Layout::bound`]).
#[derive(Clone, Copy)]
pub struct Fp381Constraints {
    pub field: Field,
}

type Gl = GoldilocksField;
type Ext = GoldilocksExtension;

impl ConstraintSet<Gl, Ext> for Fp381Constraints {
    // F_MUL·X·Y.
    fn max_degree(&self) -> usize {
        3
    }

    fn eval<B: ConstraintBuilder<Gl, Ext>>(&self, b: &mut B) {
        constraint_body(Layout::of(self.field), b, &|_| false);
    }
}

/// A test's mutant of the constraints: those at the listed indices emitted
/// as zero (taken out), every other one as it is.
#[cfg(test)]
pub(crate) struct Fp381Mutant(pub(crate) Field, pub(crate) Vec<usize>);

#[cfg(test)]
impl ConstraintSet<Gl, Ext> for Fp381Mutant {
    fn max_degree(&self) -> usize {
        3
    }

    fn eval<B: ConstraintBuilder<Gl, Ext>>(&self, b: &mut B) {
        constraint_body(Layout::of(self.0), b, &|i| self.1.contains(&i));
    }
}

/// The constraints, those `skip` names emitted as zero (none in
/// [`ConstraintSet::eval`]).
fn constraint_body<B: ConstraintBuilder<Gl, Ext>>(
    layout: Layout,
    b: &mut B,
    skip: &dyn Fn(usize) -> bool,
) {
    let emit = |b: &mut B, i: usize, e: B::Expr| {
        let e = if skip(i) { b.zero() } else { e };
        b.emit_base(i, e);
    };
    let main = |b: &B, c: usize| b.main(0, c);
    for (i, c) in [cols::MU, cols::F_MUL, cols::F_ADD, cols::F_SUB]
        .into_iter()
        .enumerate()
    {
        let x = main(b, c);
        let e = x.clone() * (b.one() - x);
        emit(b, i, e);
    }
    let e = main(b, cols::MU) - main(b, cols::F_MUL) - main(b, cols::F_ADD) - main(b, cols::F_SUB);
    emit(b, 4, e);

    let limbs = |b: &B, start: usize, n: usize| -> Vec<B::Expr> {
        (0..n).map(|k| main(b, start + k)).collect()
    };
    let components = layout.components;
    let x: Vec<Vec<B::Expr>> = (0..components)
        .map(|c| limbs(b, layout.x(c), LIMBS))
        .collect();
    let y: Vec<Vec<B::Expr>> = (0..components)
        .map(|c| limbs(b, layout.y(c), LIMBS))
        .collect();
    let f_mul = main(b, cols::F_MUL);
    let f_add = main(b, cols::F_ADD);
    let f_sub = main(b, cols::F_SUB);
    let mu = main(b, cols::MU);
    let shift = b.const_base(1 << 16);
    let offset = b.const_base(CARRY_OFFSET as u64);
    // Σ_j a_j·b_{k−j} at position k, none past position 46.
    let conv = |a: &[B::Expr], bb: &[B::Expr], k: usize| -> Option<B::Expr> {
        if k > 2 * (LIMBS - 1) {
            return None;
        }
        (k.saturating_sub(LIMBS - 1)..=k.min(LIMBS - 1))
            .map(|j| a[j].clone() * bb[k - j].clone())
            .reduce(|s, t| s + t)
    };

    for c in 0..components {
        let d = limbs(b, layout.d(c), LIMBS);
        let mut q = limbs(b, layout.q(c), Q_LIMBS);
        q[Q_LIMBS - 1] = q[Q_LIMBS - 1].clone() - b.const_base(QUOTIENT_TOP_OFFSET) * mu.clone();
        let carry = |b: &B, k: usize| -> B::Expr {
            main(b, layout.lo(c) + k) + shift.clone() * main(b, layout.hi(c) + k)
                - offset.clone() * mu.clone()
        };
        let mut prev: Option<B::Expr> = None;
        for k in 0..POSITIONS {
            // The product term: X·Y, or Fp2's component.
            let product = match (components, c) {
                (1, _) => conv(&x[0], &y[0], k),
                (_, 0) => conv(&x[0], &y[0], k)
                    .zip(conv(&x[1], &y[1], k))
                    .map(|(s, t)| s - t),
                _ => conv(&x[0], &y[1], k)
                    .zip(conv(&x[1], &y[0], k))
                    .map(|(s, t)| s + t),
            };
            let mut s = match product {
                Some(m) => f_mul.clone() * m,
                None => b.zero(),
            };
            if k < LIMBS {
                s = s
                    + (f_add.clone() + f_sub.clone()) * x[c][k].clone()
                    + (f_add.clone() - f_sub.clone()) * y[c][k].clone()
                    - d[k].clone();
            }
            let qp = (k.saturating_sub(LIMBS - 1)..=k.min(Q_LIMBS - 1))
                .map(|j| q[j].clone() * b.const_base(u64::from(P16[k - j])))
                .reduce(|s, t| s + t)
                .unwrap_or_else(|| b.zero());
            s = s - qp;
            let c_k = (k < CARRIES).then(|| carry(b, k));
            let mut root = match &c_k {
                Some(ck) => shift.clone() * ck.clone() - s,
                None => b.zero() - s,
            };
            if let Some(p) = prev {
                root = root - p;
            }
            emit(b, layout.identity(c) + k, root);
            prev = c_k;
        }
    }

    for c in 0..components {
        // The twelve word carries of `p·MU + SUB = D + 2^384·MU`.
        let word = |b: &B, start: usize, w: usize| {
            main(b, start + 2 * w) + main(b, start + 2 * w + 1) * shift.clone()
        };
        let mut prev = b.zero();
        for w in 0..BOUND_CARRIES {
            let p_w = u64::from(P16[2 * w]) | (u64::from(P16[2 * w + 1]) << 16);
            let carry = (b.const_base(p_w) * mu.clone() + word(b, layout.sub(c), w) + prev.clone()
                - word(b, layout.d(c), w))
                * b.const_base(INV_SHIFT_32);
            let e = if w + 1 < BOUND_CARRIES {
                carry.clone() * (b.one() - carry.clone())
            } else {
                carry.clone() - mu.clone()
            };
            emit(b, layout.bound(c) + w, e);
            prev = carry;
        }
    }
}

#[cfg(test)]
#[path = "fp381_tests.rs"]
pub(super) mod tests;
