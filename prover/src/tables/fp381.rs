//! Field-call AIRs for BLS12-381 (FP381, FP2_381) and BN254 (FP254, FP2_254)
//! in the word memory format. All four share the layout and constraints,
//! parameterized by the base field modulus, operand width and component count.
//!
//! For each component a row proves `N = Q·p + D`, `0 ≤ D < p` over the
//! integers. Inversion proves each coefficient of `D·Y − 1 = Q·p`, with the same canonical D.
//! This admits exactly the nonzero residues of Y and reads X only for the memory bus.
//! For the other operations `N` is `X·Y`, `X + Y` or `X − Y`. The
//! quadratic extension uses `u² = −1`, so its multiply's component numerators
//! are `x0·y0 − x1·y1` and `x0·y1 + x1·y0`.
//!
//! With `L` halfwords per operand component (24 or 16), each component has
//! `L + 1` quotient halfwords. Its top halfword is offset by `2^15·MU`.
//! At each of `2L` positions, `2^16·C_k − C_(k−1) = S_k`, where `S_k`
//! is the limb coefficient of the selected integer identity after subtracting Q·p.
//! The first and last boundary carries are zero. Stored carries are
//! `C_k = LO_k + 2^16·HI_k − 2^23·MU`. With B=2^16, the limb ranges give
//! |S_k| ≤ 3L(B−1)²+3(B−1). Even at the carry range limits the full residual
//! is below 2^40 in magnitude, so the equations telescope over the integers.
//!
//! A separate chain of 32-bit carry bits proves
//! `p·MU + SUB = D + 2^(16L)·MU`. Since `SUB` has `L` checked halfwords,
//! this forces `D < p` on active rows. All-zero padding satisfies both chains.
//!
//! The Ecall receive binds the timestamp and syscall. Registers x11, x12/x13
//! and x10 are read at `T`, `T + 1` and `T + 2` respectively; x13 names the
//! operation via the one-hot flags. On [`BusId::MemWordMsg`], the inputs are
//! read at `T` and `T + 1` and the output is written at `T + 2`. These
//! timestamps permit any operand aliasing. Every interaction is gated by MU.

// Limb arithmetic reads several arrays at one position: loops over the
// position say so most plainly.
#![allow(clippy::needless_range_loop)]

use stark::constraints::builder::{ConstraintBuilder, ConstraintSet};
use stark::lookup::{BusInteraction, BusValue, LinearTerm, Multiplicity, Packing};
use stark::trace::TraceTable;

use executor::fp381::{Field, FieldCall, FieldOp, QUOTIENT_TOP_OFFSET, U384};

use super::bitwise::{BitwiseOperation, BitwiseOperationType};
use super::gpack::{TraceForm, WidthHint, generate_main};
use super::types::{BusId, FE, GoldilocksExtension, GoldilocksField, VmTable};
use super::word_memory::{access_message, write_message};
use crate::constraints::templates::INV_SHIFT_32;

/// The field table family name, before its index is appended.
pub const fn name(field: Field) -> &'static str {
    match field {
        Field::Fp => "FP381",
        Field::Fp2 => "FP2_381",
        Field::Fp254 => "FP254",
        Field::Fp2Bn254 => "FP2_254",
    }
}

// Scratch buffers have the widest field's capacity; each row uses its own width.
const MAX_LIMBS: usize = 24;
const MAX_CARRIES: usize = 2 * MAX_LIMBS - 1;
/// The offset that encodes a signed carry in a halfword and a byte.
pub const CARRY_OFFSET: i64 = 1 << 23;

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
    /// The operation, one-hot: multiply, add, subtract, invert.
    pub const F_MUL: usize = 9;
    pub const F_ADD: usize = 10;
    pub const F_SUB: usize = 11;
    pub const F_INV: usize = 12;
    /// The first limb column.
    pub const FIXED: usize = 13;
}

/// Where a table of one or two components holds its limbs, and its counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    field: Field,
    /// 1 (`Fp`) or 2 (`Fp2`).
    pub components: usize,
}

impl Layout {
    pub const fn of(field: Field) -> Self {
        Self {
            field,
            components: field.components(),
        }
    }

    pub const fn limbs(self) -> usize {
        4 * self.field.words()
    }

    pub const fn quotient_limbs(self) -> usize {
        self.limbs() + 1
    }

    pub const fn positions(self) -> usize {
        2 * self.limbs()
    }

    pub const fn carries(self) -> usize {
        self.positions() - 1
    }

    pub const fn bound_words(self) -> usize {
        2 * self.field.words()
    }

    /// Component `c`'s limbs of `X`.
    pub const fn x(self, c: usize) -> usize {
        cols::FIXED + self.limbs() * c
    }

    pub const fn y(self, c: usize) -> usize {
        cols::FIXED + self.limbs() * (self.components + c)
    }

    pub const fn d(self, c: usize) -> usize {
        cols::FIXED + self.limbs() * (2 * self.components + c)
    }

    /// Component `c`'s quotient limbs.
    pub const fn q(self, c: usize) -> usize {
        cols::FIXED + 3 * self.limbs() * self.components + self.quotient_limbs() * c
    }

    /// Component `c`'s carries' low 16 bits.
    pub const fn lo(self, c: usize) -> usize {
        self.q(self.components) + self.carries() * c
    }

    /// Component `c`'s carries' high bytes.
    pub const fn hi(self, c: usize) -> usize {
        self.lo(self.components) + self.carries() * c
    }

    /// Component `c`'s limbs of the canonicality witness SUB.
    pub const fn sub(self, c: usize) -> usize {
        self.hi(self.components) + self.limbs() * c
    }

    pub const fn num_columns(self) -> usize {
        self.sub(self.components)
    }

    /// Six flag rules, then a component's identity at every position, then
    /// a component's bound chain.
    pub const fn num_constraints(self) -> usize {
        self.bound(self.components)
    }

    /// The first constraint of component `c`'s identity.
    pub const fn identity(self, c: usize) -> usize {
        6 + self.positions() * c
    }

    /// The first constraint of component `c`'s `D < p` chain.
    pub const fn bound(self, c: usize) -> usize {
        6 + self.positions() * self.components + self.bound_words() * c
    }

    /// The `Ecall` receive, four register reads, the word messages, the
    /// `IS_HALF` checks and the byte pairs.
    pub const fn num_interactions(self) -> usize {
        let c = self.components;
        5 + 3 * self.field.words() * c
            + (4 * self.limbs() + self.quotient_limbs() + self.carries()) * c
            + (self.carries() * c).div_ceil(2)
    }
}

const _: () = {
    let l = Layout::of(Field::Fp);
    assert!(l.num_columns() == 228);
    assert!(l.num_constraints() == 66);
    assert!(l.num_interactions() == 215);
};
const _: () = {
    let l = Layout::of(Field::Fp2);
    assert!(l.num_columns() == 443);
    assert!(l.num_constraints() == 126);
    assert!(l.num_interactions() == 424);
};
const _: () = {
    let l = Layout::of(Field::Fp254);
    assert!(l.num_columns() == 156);
    assert!(l.num_constraints() == 46);
    assert!(l.num_interactions() == 145);
};
const _: () = {
    let l = Layout::of(Field::Fp2Bn254);
    assert!(l.num_columns() == 299);
    assert!(l.num_constraints() == 86);
    assert!(l.num_interactions() == 284);
};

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
pub(crate) fn limbs16(v: &U384) -> [u16; MAX_LIMBS] {
    std::array::from_fn(|i| (v[i / 4] >> (16 * (i % 4))) as u16)
}

/// A quotient's halfwords, zero-extended to the widest field.
pub(crate) fn q_limbs(q: &[u64; 7]) -> [u16; MAX_LIMBS + 1] {
    std::array::from_fn(|i| (q[i / 4] >> (16 * (i % 4))) as u16)
}

/// A row's values as integers: what the identity reads. A test may put any
/// entry out of its range.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RowLimbs {
    pub(crate) layout: Layout,
    /// Each component's limbs, one component after another.
    pub(crate) x: Vec<i64>,
    pub(crate) y: Vec<i64>,
    pub(crate) d: Vec<i64>,
    /// Each component's quotient columns (the top one with its offset).
    pub(crate) q: Vec<i64>,
    /// `F_MUL`, `F_ADD`, `F_SUB`, `F_INV`.
    pub(crate) flags: [i64; 4],
    pub(crate) mu: i64,
}

impl RowLimbs {
    /// The limbs of `op`'s row.
    pub(crate) fn of(op: &Fp381Operation) -> Self {
        let call = &op.call;
        let layout = Layout::of(call.field);
        let limbs = |v: &[U384; 2]| -> Vec<i64> {
            (0..layout.components)
                .flat_map(|c| {
                    limbs16(&v[c])
                        .into_iter()
                        .take(layout.limbs())
                        .map(i64::from)
                })
                .collect()
        };
        let mut flags = [0; 4];
        flags[call.op as usize] = 1;
        Self {
            layout,
            x: limbs(&call.x),
            y: limbs(&call.y),
            d: limbs(&call.answer.d),
            q: (0..layout.components)
                .flat_map(|c| {
                    q_limbs(&call.answer.q[c])
                        .into_iter()
                        .take(layout.quotient_limbs())
                        .map(i64::from)
                })
                .collect(),
            flags,
            mu: 1,
        }
    }

    /// Component `c`'s product term at position `k`.
    fn product(&self, x: &[i64], c: usize, k: usize) -> i64 {
        let limbs = self.layout.limbs();
        let y = &self.y;
        let conv = |a: usize, b: usize| -> i64 {
            (k.saturating_sub(limbs - 1)..=k.min(limbs - 1))
                .map(|j| x[limbs * a + j] * y[limbs * b + k - j])
                .sum()
        };
        if k > 2 * (limbs - 1) {
            return 0;
        }
        match (self.layout.components, c) {
            (1, _) => conv(0, 0),
            (_, 0) => conv(0, 0) - conv(1, 1),
            _ => conv(0, 1) + conv(1, 0),
        }
    }

    /// `S_k` at each limb position of component `c`, as the constraints
    /// compute it, over the integers.
    pub(crate) fn terms(&self, c: usize) -> [i64; 2 * MAX_LIMBS] {
        let limbs = self.layout.limbs();
        let q_limbs = self.layout.quotient_limbs();
        let modulus = limbs16(self.layout.field.modulus());
        let [f_mul, f_add, f_sub, f_inv] = self.flags;
        let q = |j: usize| {
            let v = self.q[q_limbs * c + j];
            if j == q_limbs - 1 {
                v - QUOTIENT_TOP_OFFSET as i64 * self.mu
            } else {
                v
            }
        };
        std::array::from_fn(|k| {
            let qp: i64 = (k.saturating_sub(limbs - 1)..=k.min(q_limbs - 1))
                .map(|j| q(j) * i64::from(modulus[k - j]))
                .sum();
            let mut s = -qp;
            if f_mul != 0 {
                s += f_mul * self.product(&self.x, c, k);
            }
            if f_inv != 0 {
                s += f_inv * (self.product(&self.d, c, k) - i64::from(c == 0 && k == 0));
            }
            if k < limbs {
                s += (f_add + f_sub) * self.x[limbs * c + k]
                    + (f_add - f_sub) * self.y[limbs * c + k]
                    + (f_inv - 1) * self.d[limbs * c + k];
            }
            s
        })
    }

    /// The carry chain of component `c`'s terms, `C_k = (C_{k−1} + S_k) /
    /// 2^16` (floored) at each stored position, and whether the chain is exact: every
    /// division exact and the last term plus the previous carry is zero, which an honest row's are.
    pub(crate) fn carries(&self, c: usize) -> ([i64; MAX_CARRIES], bool) {
        let terms = self.terms(c);
        let mut carries = [0i64; MAX_CARRIES];
        let mut prev = 0i64;
        let mut exact = true;
        for (k, carry) in carries[..self.layout.carries()].iter_mut().enumerate() {
            let s = prev + terms[k];
            exact &= s.rem_euclid(1 << 16) == 0;
            prev = s.div_euclid(1 << 16);
            *carry = prev;
        }
        exact &= prev + terms[self.layout.positions() - 1] == 0;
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

/// SUB, the subtraction `D − p` modulo the operand width.
fn sub_limbs(field: Field, d: &U384) -> [u16; MAX_LIMBS] {
    let mut out = [0u64; 6];
    let mut borrow = false;
    let modulus = field.modulus();
    for i in 0..field.words() {
        let (s, b1) = d[i].overflowing_sub(modulus[i]);
        let (s, b2) = s.overflowing_sub(u64::from(borrow));
        out[i] = s;
        borrow = b1 || b2;
    }
    limbs16(&out)
}

/// Check a row and keep its carries for the fill, including any packed retry.
/// The byte check on each carry's high part bounds it to a signed 24-bit value.
fn check_row(op: &Fp381Operation, out: &mut [[i32; MAX_CARRIES]]) -> Result<(), String> {
    let limbs = RowLimbs::of(op);
    let field = op.call.field;
    for c in 0..field.components() {
        if op.call.answer.d[c]
            .iter()
            .rev()
            .ge(field.modulus().iter().rev())
        {
            return Err(format!("component {c}: D ≥ p"));
        }
        let q = &op.call.answer.q[c];
        if q[field.words()] >> 16 != 0 || q[field.words() + 1..].iter().any(|&word| word != 0) {
            return Err(format!(
                "component {c}: the quotient is past {} limbs",
                limbs.layout.quotient_limbs()
            ));
        }
        let (carries, exact) = limbs.carries(c);
        if !exact {
            return Err(format!(
                "component {c}: the selected field identity does not hold"
            ));
        }
        if let Some(&bad) = carries
            .iter()
            .find(|&&k| !(0..1 << 8).contains(&split_carry(k).1))
        {
            return Err(format!("component {c}: carry {bad} is out of range"));
        }
        out[c] = carries.map(|carry| carry as i32);
    }
    Ok(())
}

// =========================================================================
// Trace generation
// =========================================================================

/// The widths the tables' traces needed so far in this process
/// (`tables::gpack`), a field.
pub(crate) static WIDTHS_FP: WidthHint = WidthHint::new();
pub(crate) static WIDTHS_FP2: WidthHint = WidthHint::new();
pub(crate) static WIDTHS_FP254: WidthHint = WidthHint::new();
pub(crate) static WIDTHS_FP2_254: WidthHint = WidthHint::new();

pub(crate) fn widths(field: Field) -> &'static WidthHint {
    match field {
        Field::Fp => &WIDTHS_FP,
        Field::Fp2 => &WIDTHS_FP2,
        Field::Fp254 => &WIDTHS_FP254,
        Field::Fp2Bn254 => &WIDTHS_FP2_254,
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
/// another field and an op its row cannot hold ([`check_row`]), named by
/// its row and timestamp. Its rows are checked and filled as up to
/// [`super::gpack::SPLIT_MAX_PARTS`] row ranges at once ([`fill_bounds`]).
pub fn try_generate_fp381_trace_as(
    field: Field,
    ops: &[Fp381Operation],
    num_rows: usize,
    form: TraceForm,
) -> Result<TraceTable<GoldilocksField, GoldilocksExtension>, String> {
    try_generate_fp381_trace_split_as(
        field,
        ops,
        num_rows,
        form,
        &fill_bounds(num_rows),
        widths(field),
    )
}

/// The fewest rows a part of a split field-call fill holds: a row is a few
/// hundred cells and its carries, so a part is a fill of milliseconds.
pub(crate) const SPLIT_MIN_ROWS: usize = 1 << 12;

/// The row ranges [`try_generate_fp381_trace_as`] fills a table of `rows`
/// rows by.
pub(crate) fn fill_bounds(rows: usize) -> Vec<usize> {
    super::gpack::row_bounds_at(rows, SPLIT_MIN_ROWS, super::gpack::SPLIT_MAX_PARTS)
}

/// [`try_generate_fp381_trace_as`] filled as the row ranges `bounds` at once
/// ([`super::gpack::generate_main_rows`]). A row reads its own op alone, so
/// every cut is the same trace, word for word and packed byte for byte, and
/// the same refusal (the first broken row's).
fn try_generate_fp381_trace_split_as(
    field: Field,
    ops: &[Fp381Operation],
    num_rows: usize,
    form: TraceForm,
    bounds: &[usize],
    hint: &WidthHint,
) -> Result<TraceTable<GoldilocksField, GoldilocksExtension>, String> {
    let name = name(field);
    if num_rows < ops.len() {
        return Err(format!(
            "{name}: {} calls do not fit {num_rows} rows",
            ops.len()
        ));
    }
    let layout = Layout::of(field);
    let components = layout.components;
    let mut carries = vec![[0; MAX_CARRIES]; ops.len() * components];
    let problem = |(row, (op, out)): (usize, (&Fp381Operation, &mut [[i32; MAX_CARRIES]]))| {
        let checked = if op.call.field == field {
            check_row(op, out)
        } else {
            Err(format!("a {:?} call", op.call.field))
        };
        checked
            .err()
            .map(|why| format!("{name} call {row} (timestamp {}): {why}", op.timestamp))
    };
    #[cfg(feature = "parallel")]
    let first = {
        use rayon::prelude::*;
        ops.par_iter()
            .zip(carries.par_chunks_exact_mut(components))
            .enumerate()
            .find_map_first(problem)
    };
    #[cfg(not(feature = "parallel"))]
    let first = ops
        .iter()
        .zip(carries.chunks_exact_mut(components))
        .enumerate()
        .find_map(problem);
    if let Some(why) = first {
        return Err(why);
    }
    Ok(super::gpack::generate_main_rows!(
        form,
        hint,
        num_rows,
        layout.num_columns(),
        bounds,
        |table, rows| {
            for (row, op) in super::gpack::items_in(&[ops], rows) {
                write_row(table, layout, row, op, |c| {
                    carries[row * components + c].map(i64::from)
                });
            }
        }
    ))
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
        |table| fill_range(table, layout, ops, 0..num_rows)
    )
}

/// The rows `range` of a zeroed table of `ops`: a row reads its own op
/// alone, and the rows past the ops stay zero.
fn fill_range<T: VmTable>(
    table: &mut T,
    layout: Layout,
    ops: &[Fp381Operation],
    range: std::ops::Range<usize>,
) {
    for (row, op) in super::gpack::items_in(&[ops], range) {
        let limbs = RowLimbs::of(op);
        write_row(table, layout, row, op, |c| limbs.carries(c).0);
    }
}

fn write_row(
    table: &mut impl VmTable,
    layout: Layout,
    row: usize,
    op: &Fp381Operation,
    carries: impl Fn(usize) -> [i64; MAX_CARRIES],
) {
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
        FieldOp::Inv => cols::F_INV,
    };
    table.set_fe(row, flag, FE::one());
    for c in 0..layout.components {
        table.set_halves(row, layout.x(c), &limbs16(&call.x[c])[..layout.limbs()]);
        table.set_halves(row, layout.y(c), &limbs16(&call.y[c])[..layout.limbs()]);
        table.set_halves(
            row,
            layout.d(c),
            &limbs16(&call.answer.d[c])[..layout.limbs()],
        );
        table.set_halves(
            row,
            layout.q(c),
            &q_limbs(&call.answer.q[c])[..layout.quotient_limbs()],
        );
        for (k, &carry) in carries(c)[..layout.carries()].iter().enumerate() {
            let (lo, hi) = split_carry(carry);
            table.set_u64(row, layout.lo(c) + k, lo);
            table.set_fe(row, layout.hi(c) + k, fe_from_i64(hi));
        }
        table.set_halves(
            row,
            layout.sub(c),
            &sub_limbs(call.field, &call.answer.d[c])[..layout.limbs()],
        );
    }
}

/// The BITWISE lookups `op`'s row sends, in the order [`bus_interactions`]
/// lists them: `IS_HALF` on every limb of `X`, `Y`, `D`, `Q`, the carries'
/// `LO`, then `SUB`; then the carries' `HI` in byte pairs (the last with 0
/// when their number is odd).
pub fn bitwise_ops(op: &Fp381Operation) -> Vec<BitwiseOperation> {
    let call = &op.call;
    let layout = Layout::of(call.field);
    let components = layout.components;
    let half =
        |v: u16| BitwiseOperation::halfword(BitwiseOperationType::IsHalf, v as u8, (v >> 8) as u8);
    let limbs = RowLimbs::of(op);
    let split: Vec<(u64, i64)> = (0..components)
        .flat_map(|c| {
            limbs
                .carries(c)
                .0
                .into_iter()
                .take(layout.carries())
                .map(split_carry)
        })
        .collect();
    let mut out = Vec::with_capacity(layout.num_interactions());
    for v in [&call.x, &call.y, &call.answer.d] {
        for c in 0..components {
            out.extend(limbs16(&v[c]).into_iter().take(layout.limbs()).map(half));
        }
    }
    for c in 0..components {
        out.extend(
            q_limbs(&call.answer.q[c])
                .into_iter()
                .take(layout.quotient_limbs())
                .map(half),
        );
    }
    out.extend(split.iter().map(|&(lo, _)| half(lo as u16)));
    for c in 0..components {
        out.extend(
            sub_limbs(call.field, &call.answer.d[c])
                .into_iter()
                .take(layout.limbs())
                .map(half),
        );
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
    let width = call.field.words();
    let words = width * call.field.components();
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
                word: value[i / width][i % width],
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
pub(crate) fn register_read(reg: u64, lo: BusValue, hi: BusValue, ts: BusValue) -> BusInteraction {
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

/// Word `w` of the limbs at `start`, as its two 32-bit halves.
pub(crate) fn word_of_limbs(start: usize, w: usize) -> [BusValue; 2] {
    let half = |h: usize| {
        let l = start + 4 * w + 2 * h;
        BusValue::linear(vec![term(1, l), term(1 << 16, l + 1)])
    };
    [half(0), half(1)]
}

const CALL_AT: i64 = 0;
const SECOND_INPUT_AT: i64 = 1;
const RESULT_AT: i64 = 2;
const _: () = assert!(
    CALL_AT == 0
        && CALL_AT < SECOND_INPUT_AT
        && SECOND_INPUT_AT < RESULT_AT
        && RESULT_AT < super::cpu::TIMESTAMP_STRIDE as i64
);

/// The interactions of `field`'s table, all at `MU`: the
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
            ts(CALL_AT),
            packed(cols::TIMESTAMP_1),
            BusValue::constant(number & 0xFFFF_FFFF),
            BusValue::constant(number >> 32),
        ],
    ));

    out.push(register_read(
        11,
        packed(cols::ADDR_X_0),
        packed(cols::ADDR_X_1),
        ts(CALL_AT),
    ));
    out.push(register_read(
        12,
        packed(cols::ADDR_Y_0),
        packed(cols::ADDR_Y_1),
        ts(SECOND_INPUT_AT),
    ));
    out.push(register_read(
        13,
        BusValue::linear(vec![
            term(1, cols::F_ADD),
            term(2, cols::F_SUB),
            term(3, cols::F_INV),
        ]),
        BusValue::constant(0),
        ts(SECOND_INPUT_AT),
    ));
    out.push(register_read(
        10,
        packed(cols::ADDR_D_0),
        packed(cols::ADDR_D_1),
        ts(RESULT_AT),
    ));

    let address = |lo: usize, hi: usize, c: usize, w: usize| {
        [col_plus(lo, 8 * (field.words() * c + w) as i64), packed(hi)]
    };
    for (lo, hi, at, start) in [
        (cols::ADDR_X_0, cols::ADDR_X_1, CALL_AT, layout.x(0)),
        (cols::ADDR_Y_0, cols::ADDR_Y_1, SECOND_INPUT_AT, layout.y(0)),
    ] {
        for c in 0..layout.components {
            for w in 0..field.words() {
                let word = word_of_limbs(start + layout.limbs() * c, w);
                out.push(BusInteraction::sender(
                    BusId::MemWordMsg,
                    mu(),
                    access_message(address(lo, hi, c, w), ts(at), word.clone(), word),
                ));
            }
        }
    }
    for c in 0..layout.components {
        for w in 0..field.words() {
            out.push(BusInteraction::sender(
                BusId::MemWordMsg,
                mu(),
                write_message(
                    address(cols::ADDR_D_0, cols::ADDR_D_1, c, w),
                    ts(RESULT_AT),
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
    let his = layout.carries() * layout.components;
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

/// The degree-3 constraints of a field's table. Index map:
///   0         : IS_BIT(MU)
///   1..=4     : IS_BIT on all operation flags
///   5         : MU − F_MUL − F_ADD − F_SUB − F_INV
///   then, a component: the identity at each limb position
///   ([`Layout::identity`]);
///   then, a component: the `D < p` chain's carries, each a bit, and
///   the last carry equals `MU` ([`Layout::bound`]).
///
/// `MU`'s bit rule (0) has no forgery it alone refuses. With the flags bits
/// and their sum `MU`, `MU` is at most 4; the chain `p·MU + SUB = D +
/// 2^(16L)·MU` with `D ≥ 0` and `SUB < 2^(16L)` needs `MU·(2^(16L) − p) <
/// 2^(16L)`, so `MU ≤ 1` for both moduli (`p < 0.12·2^384` and `p < 0.19·2^256`).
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
    for (i, c) in [cols::MU, cols::F_MUL, cols::F_ADD, cols::F_SUB, cols::F_INV]
        .into_iter()
        .enumerate()
    {
        let x = main(b, c);
        let e = x.clone() * (b.one() - x);
        emit(b, i, e);
    }
    let e = main(b, cols::MU)
        - main(b, cols::F_MUL)
        - main(b, cols::F_ADD)
        - main(b, cols::F_SUB)
        - main(b, cols::F_INV);
    emit(b, 5, e);

    let limbs = |b: &B, start: usize, n: usize| -> Vec<B::Expr> {
        (0..n).map(|k| main(b, start + k)).collect()
    };
    let components = layout.components;
    let n = layout.limbs();
    let q_len = layout.quotient_limbs();
    let modulus = limbs16(layout.field.modulus());
    let x: Vec<Vec<B::Expr>> = (0..components).map(|c| limbs(b, layout.x(c), n)).collect();
    let y: Vec<Vec<B::Expr>> = (0..components).map(|c| limbs(b, layout.y(c), n)).collect();
    let f_mul = main(b, cols::F_MUL);
    let f_add = main(b, cols::F_ADD);
    let f_sub = main(b, cols::F_SUB);
    let mu = main(b, cols::MU);
    let f_inv = main(b, cols::F_INV);
    let d: Vec<_> = (0..components).map(|c| limbs(b, layout.d(c), n)).collect();
    // Bilinearity lets both products share the same convolution with Y.
    let left: Vec<Vec<_>> = (0..components)
        .map(|c| {
            (0..n)
                .map(|j| f_mul.clone() * x[c][j].clone() + f_inv.clone() * d[c][j].clone())
                .collect()
        })
        .collect();
    let shift = b.const_base(1 << 16);
    let offset = b.const_base(CARRY_OFFSET as u64);
    // Σ_j a_j·b_{k−j} at position k, zero past the highest product limb.
    let conv = |a: &[B::Expr], bb: &[B::Expr], k: usize| -> Option<B::Expr> {
        if k > 2 * (n - 1) {
            return None;
        }
        (k.saturating_sub(n - 1)..=k.min(n - 1))
            .map(|j| a[j].clone() * bb[k - j].clone())
            .reduce(|s, t| s + t)
    };

    for c in 0..components {
        let mut q = limbs(b, layout.q(c), q_len);
        q[q_len - 1] = q[q_len - 1].clone() - b.const_base(QUOTIENT_TOP_OFFSET) * mu.clone();
        let carry = |b: &B, k: usize| -> B::Expr {
            main(b, layout.lo(c) + k) + shift.clone() * main(b, layout.hi(c) + k)
                - offset.clone() * mu.clone()
        };
        let mut prev: Option<B::Expr> = None;
        for k in 0..layout.positions() {
            // Multiply the selected X or D by Y in the specified component.
            let product = match (components, c) {
                (1, _) => conv(&left[0], &y[0], k),
                (_, 0) => conv(&left[0], &y[0], k)
                    .zip(conv(&left[1], &y[1], k))
                    .map(|(s, t)| s - t),
                _ => conv(&left[0], &y[1], k)
                    .zip(conv(&left[1], &y[0], k))
                    .map(|(s, t)| s + t),
            };
            let mut s = match product {
                Some(m) => m,
                None => b.zero(),
            };
            if k < n {
                s = s
                    + (f_add.clone() + f_sub.clone()) * x[c][k].clone()
                    + (f_add.clone() - f_sub.clone()) * y[c][k].clone()
                    + (f_inv.clone() - b.one()) * d[c][k].clone();
            }
            if c == 0 && k == 0 {
                s = s - f_inv.clone();
            }
            let qp = (k.saturating_sub(n - 1)..=k.min(q_len - 1))
                .map(|j| q[j].clone() * b.const_base(u64::from(modulus[k - j])))
                .reduce(|s, t| s + t)
                .unwrap_or_else(|| b.zero());
            s = s - qp;
            let c_k = (k < layout.carries()).then(|| carry(b, k));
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
        // The word carries of the canonicality bound.
        let word = |b: &B, start: usize, w: usize| {
            main(b, start + 2 * w) + main(b, start + 2 * w + 1) * shift.clone()
        };
        let mut prev = b.zero();
        for w in 0..layout.bound_words() {
            let p_w = u64::from(modulus[2 * w]) | (u64::from(modulus[2 * w + 1]) << 16);
            let carry = (b.const_base(p_w) * mu.clone() + word(b, layout.sub(c), w) + prev.clone()
                - word(b, layout.d(c), w))
                * b.const_base(INV_SHIFT_32);
            let e = if w + 1 < layout.bound_words() {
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
