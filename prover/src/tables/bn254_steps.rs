//! ECDAS_BN254 (kind 7): one double or add of a bn254 multiplication call's
//! ladder a row. The call row (`tables::bn254`) seeds and drains the chain and
//! holds the scalar's bits; its module docs give the argument.
//!
//! A row at round `j` receives `(curve, T, A, G, j, op)` on
//! [`BusId::BnChain`] and sends `(curve, T, R, G, j + next − 1, next)`, with
//! `R = 2A` (`op = 0`) or `R = A + G` (`op = 1`). A double with `next = 1`
//! sends the bit ticket `(curve, T, j)` on [`BusId::BnBit`]; an add never
//! asks for an add (`op·next = 0`). For `A = (a, b)`, `G = (g, d)`,
//! `R = (x, y)` and the slope `m`, three identities hold over the integers,
//! each `= Q·p` (`tables::bn254`'s pair identities):
//! - the slope: `2·b·m − 3·a²` (double) or `m·(g − a) − (d − b)` (add);
//! - `x`: `m² − a − v − x`, `v = a` (double) or `g` (add);
//! - `y`: `m·(a − x) − b − y`.
//!
//! The row range-checks `R`, `m`, the quotients and the carries. It checks
//! neither `A` nor `G`: every value the chain carries was range-checked by its
//! sender (the call row for `P`, a step row for its `R`). That holds because
//! every sender is a row at `MU = 1` (`MU`'s bit rule): a row at `MU = −1`
//! would act as a reversed step and send its own `A` and `G` unchecked.
//! Neither does it
//! check `R < p`: the three identities hold modulo `p` whatever representative
//! a coordinate has, and the call row checks the result it drains below `p`.
//! On a path from the call row's seed every step is regular (`ecsm::bn254`),
//! so each identity's slope, and the step's result, is the only one modulo
//! `p`. All-zero padding is a double of zeros.

#![allow(clippy::needless_range_loop)]

use stark::constraints::builder::{ConstraintBuilder, ConstraintSet};
use stark::lookup::{BusInteraction, BusValue, LinearTerm, Multiplicity};
use stark::trace::TraceTable;

use ecsm::bn254::{Affine, Step};

use super::bitwise::{BitwiseOperation, BitwiseOperationType};
use super::bn254::{
    Bn254Operation, CARRIES, CARRY_OFFSET, CallRow, LIMBS, PAIRS, POSITIONS, QUOTIENT_LIMBS,
    bit_tuple, chain_tuple, conv_expr, conv_into, emit_identity, fe, limbs, linear_into, solve,
    split_carry, square_expr, stored_quotient,
};
use super::fp381::{packed, term};
use super::gpack::{TraceForm, WidthHint, generate_main};
use super::types::{BusId, GoldilocksExtension, GoldilocksField, VmTable};

/// The step table's name, before its index is appended.
pub const NAME: &str = "ECDAS_BN254";

/// The step table's columns.
pub mod cols {
    pub const TIMESTAMP_0: usize = 0;
    pub const TIMESTAMP_1: usize = 1;
    /// The bit `j` the step's round doubles for, a byte.
    pub const ROUND: usize = 2;
    /// 0 for a double, 1 for an add.
    pub const OP: usize = 3;
    /// On a double, 1 when an add follows.
    pub const NEXT: usize = 4;
    /// 1 on a step's row, 0 on padding.
    pub const MU: usize = 5;
    /// 16 halfwords each: the accumulator `A`, the base `G`, the result `R`,
    /// the slope.
    pub const AX: usize = 6;
    pub const AY: usize = 22;
    pub const GX: usize = 38;
    pub const GY: usize = 54;
    pub const RX: usize = 70;
    pub const RY: usize = 86;
    pub const LAMBDA: usize = 102;
    /// The three identities' quotients (17 halfwords each): slope, `x`, `y`.
    pub const Q: usize = 118;
    /// Their carries' `LO` (15 each), then their `HI` (15 each).
    pub const LO: usize = 169;
    pub const HI: usize = 214;
    pub const NUM_COLUMNS: usize = 259;

    pub const fn q(r: usize) -> usize {
        Q + super::QUOTIENT_LIMBS * r
    }
    pub const fn lo(r: usize) -> usize {
        LO + super::CARRIES * r
    }
    pub const fn hi(r: usize) -> usize {
        HI + super::CARRIES * r
    }
}

const _: () = assert!(cols::q(3) == cols::LO && cols::lo(3) == cols::HI);
const _: () = assert!(cols::hi(3) == cols::NUM_COLUMNS);

/// The step table's constraint indices.
pub mod constraint {
    use super::PAIRS;
    pub const MU_BIT: usize = 0;
    pub const OP_BIT: usize = 1;
    pub const NEXT_BIT: usize = 2;
    /// `OP·NEXT`: an add asks for no add.
    pub const ADD_ASKS_NO_ADD: usize = 3;
    /// `NEXT·(1 − MU)`: no bit ticket on padding.
    pub const NEXT_PADDING: usize = 4;
    /// The slope identity, pair `i` at `SLOPE + i`.
    pub const SLOPE: usize = 5;
    pub const X: usize = SLOPE + PAIRS;
    pub const Y: usize = X + PAIRS;
    pub const COUNT: usize = Y + PAIRS;
}

const _: () = assert!(constraint::COUNT == 53);

/// The number of the step table's interactions ([`bus_interactions`]).
pub const NUM_INTERACTIONS: usize = 170;

/// A step row's values as integers. A test may put any entry out of its
/// range.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StepRow {
    pub(crate) timestamp: u64,
    pub(crate) round: i64,
    pub(crate) op: i64,
    pub(crate) next: i64,
    pub(crate) mu: i64,
    pub(crate) ax: [i64; LIMBS],
    pub(crate) ay: [i64; LIMBS],
    pub(crate) gx: [i64; LIMBS],
    pub(crate) gy: [i64; LIMBS],
    pub(crate) rx: [i64; LIMBS],
    pub(crate) ry: [i64; LIMBS],
    pub(crate) lambda: [i64; LIMBS],
    /// The quotients' signed values: slope, `x`, `y`.
    pub(crate) q: [[i64; QUOTIENT_LIMBS]; 3],
    /// The carries' signed values.
    pub(crate) c: [[i64; CARRIES]; 3],
}

impl StepRow {
    /// The row of `step` at timestamp `t` from accumulator `a` and base `g`,
    /// its witness solved.
    pub(crate) fn of(t: u64, a: &Affine, g: &Affine, step: &Step) -> Result<Self, String> {
        let mut row = StepRow {
            timestamp: t,
            round: i64::from(step.round),
            op: i64::from(step.add),
            next: i64::from(step.next_add),
            mu: 1,
            ax: limbs(&a.x),
            ay: limbs(&a.y),
            gx: limbs(&g.x),
            gy: limbs(&g.y),
            rx: limbs(&step.result.x),
            ry: limbs(&step.result.y),
            lambda: limbs(&step.slope),
            q: [[0; QUOTIENT_LIMBS]; 3],
            c: [[0; CARRIES]; 3],
        };
        row.fill_witness()?;
        Ok(row)
    }

    /// The three identities' terms before their quotients, as the
    /// constraints compute them (`op` any integer).
    pub(crate) fn terms(&self) -> [[i64; POSITIONS]; 3] {
        let (op, not_op) = (self.op, 1 - self.op);
        let mut slope = [0i64; POSITIONS];
        conv_into(&mut slope, 2 * not_op, &self.ay, &self.lambda);
        conv_into(&mut slope, -3 * not_op, &self.ax, &self.ax);
        conv_into(&mut slope, op, &self.lambda, &self.gx);
        conv_into(&mut slope, -op, &self.lambda, &self.ax);
        linear_into(&mut slope, -op, &self.gy);
        linear_into(&mut slope, op, &self.ay);
        let mut x = [0i64; POSITIONS];
        conv_into(&mut x, 1, &self.lambda, &self.lambda);
        linear_into(&mut x, op - 2, &self.ax);
        linear_into(&mut x, -op, &self.gx);
        linear_into(&mut x, -1, &self.rx);
        let mut y = [0i64; POSITIONS];
        conv_into(&mut y, 1, &self.lambda, &self.ax);
        conv_into(&mut y, -1, &self.lambda, &self.rx);
        linear_into(&mut y, -1, &self.ay);
        linear_into(&mut y, -1, &self.ry);
        [slope, x, y]
    }

    /// Solves the three identities' quotients and carries from the row's
    /// values; refuses, by name, an identity that does not hold.
    pub(crate) fn fill_witness(&mut self) -> Result<(), String> {
        for (r, n) in self.terms().iter().enumerate() {
            let solved = solve(n).map_err(|e| format!("{}: {e}", RELATIONS[r]))?;
            self.q[r] = solved.q;
            self.c[r] = solved.carries;
        }
        Ok(())
    }

    /// Lays the row out at `row`.
    pub(crate) fn write(&self, table: &mut impl VmTable, row: usize) {
        table.set_dword_wl(row, cols::TIMESTAMP_0, self.timestamp);
        let mut set = |c: usize, v: i64| table.set_fe(row, c, fe(v));
        set(cols::ROUND, self.round);
        set(cols::OP, self.op);
        set(cols::NEXT, self.next);
        set(cols::MU, self.mu);
        for (start, v) in [
            (cols::AX, &self.ax),
            (cols::AY, &self.ay),
            (cols::GX, &self.gx),
            (cols::GY, &self.gy),
            (cols::RX, &self.rx),
            (cols::RY, &self.ry),
            (cols::LAMBDA, &self.lambda),
        ] {
            for (i, &x) in v.iter().enumerate() {
                set(start + i, x);
            }
        }
        for r in 0..3 {
            for (j, &x) in stored_quotient(&self.q[r], self.mu).iter().enumerate() {
                set(cols::q(r) + j, x);
            }
            for (i, &c) in self.c[r].iter().enumerate() {
                let (l, h) = split_carry(c + CARRY_OFFSET * (self.mu - 1));
                set(cols::lo(r) + i, l);
                set(cols::hi(r) + i, h);
            }
        }
    }

    /// The halfword values the row range-checks and the byte values it
    /// pairs, in [`bus_interactions`]' order.
    pub(crate) fn checked(&self) -> (Vec<i64>, Vec<i64>) {
        let mut halves = Vec::with_capacity(144);
        halves.extend_from_slice(&self.rx);
        halves.extend_from_slice(&self.ry);
        halves.extend_from_slice(&self.lambda);
        let split: Vec<[(i64, i64); CARRIES]> = (0..3)
            .map(|r| {
                std::array::from_fn(|i| split_carry(self.c[r][i] + CARRY_OFFSET * (self.mu - 1)))
            })
            .collect();
        for r in 0..3 {
            halves.extend(stored_quotient(&self.q[r], self.mu));
        }
        for s in &split {
            halves.extend(s.iter().map(|&(l, _)| l));
        }
        let mut bytes = vec![self.round];
        for s in &split {
            bytes.extend(s.iter().map(|&(_, h)| h));
        }
        (halves, bytes)
    }
}

/// The identities' names, for refusals.
const RELATIONS: [&str; 3] = ["the slope", "the result's x", "the result's y"];

/// A call's rows: its call row and its step rows, the steps from the ladder
/// (`ecsm::bn254::ladder`). Refuses, by name, a call the executor refuses and
/// a call whose result is not the ladder's (the drain would not balance).
pub(crate) fn call_rows(op: &Bn254Operation) -> Result<(CallRow, Vec<StepRow>), String> {
    let call_row = CallRow::honest(op)?;
    let steps = ecsm::bn254::ladder(&op.call.p, &op.call.k).map_err(|e| e.to_string())?;
    let last = steps.last().map_or(op.call.p, |s| s.result);
    if last != op.call.r {
        return Err("the result is not the ladder's".into());
    }
    let mut a = op.call.p;
    let mut rows = Vec::with_capacity(steps.len());
    for s in &steps {
        rows.push(StepRow::of(op.timestamp, &a, &op.call.p, s)?);
        a = s.result;
    }
    Ok((call_row, rows))
}

// =========================================================================
// Trace generation
// =========================================================================

/// The widths the step tables' traces needed so far in this process
/// (`tables::gpack`).
pub(crate) static WIDTHS: WidthHint = WidthHint::new();

/// A table of `rows` then all-zero padding to `num_rows`.
pub(crate) fn generate_step_rows(
    rows: &[StepRow],
    num_rows: usize,
    form: TraceForm,
) -> TraceTable<GoldilocksField, GoldilocksExtension> {
    generate_main!(form, &WIDTHS, num_rows, cols::NUM_COLUMNS, |table| {
        for (r, row) in rows.iter().enumerate() {
            row.write(table, r);
        }
    })
}

/// The step table of `ops`' steps in call order, wide, padded to a power of
/// two (at least four rows), with every call's rows checked.
pub fn try_generate_steps_trace(
    ops: &[Bn254Operation],
) -> Result<TraceTable<GoldilocksField, GoldilocksExtension>, String> {
    let mut rows = Vec::new();
    for (i, op) in ops.iter().enumerate() {
        let (_, steps) = call_rows(op)
            .map_err(|why| format!("{NAME}: call {i} (timestamp {}): {why}", op.timestamp))?;
        rows.extend(steps);
    }
    let n = rows.len().next_power_of_two().max(4);
    Ok(generate_step_rows(&rows, n, TraceForm::Wide))
}

/// Each call's number of steps (`ecsm::bn254::step_count` of its reduced
/// scalar), and their running total before each call: `starts[i]` is the
/// first step row of call `i`, `starts[ops.len()]` all of them.
pub(crate) fn step_starts(ops: &[Bn254Operation]) -> Vec<usize> {
    let mut starts = Vec::with_capacity(ops.len() + 1);
    let mut total = 0;
    starts.push(0);
    for op in ops {
        let (_, k) = ecsm::bn254::reduce_scalar(&op.call.k);
        total += ecsm::bn254::step_count(&k);
        starts.push(total);
    }
    starts
}

/// The step rows `start..end` of `ops`' steps in call order (`starts` from
/// [`step_starts`]): each call that holds one of them made whole by
/// [`call_rows`], so a call cut by `start` or `end` is made once a side.
/// Refuses, by name, a call [`call_rows`] refuses or whose steps are not
/// `starts`' count.
pub(crate) fn step_rows_in(
    ops: &[Bn254Operation],
    starts: &[usize],
    start: usize,
    end: usize,
) -> Result<Vec<StepRow>, String> {
    let mut out = Vec::with_capacity(end - start);
    let first = starts.partition_point(|&s| s <= start).saturating_sub(1);
    for (i, op) in ops.iter().enumerate().skip(first) {
        let (from, to) = (starts[i], starts[i + 1]);
        if from >= end {
            break;
        }
        if to <= start {
            continue;
        }
        let (_, steps) = call_rows(op)
            .map_err(|why| format!("{NAME}: call {i} (timestamp {}): {why}", op.timestamp))?;
        if steps.len() != to - from {
            return Err(format!(
                "{NAME}: call {i} (timestamp {}) makes {} steps, not {}",
                op.timestamp,
                steps.len(),
                to - from
            ));
        }
        let (lo, hi) = (start.max(from) - from, end.min(to) - from);
        out.extend_from_slice(&steps[lo..hi]);
    }
    Ok(out)
}

/// The step table of rows `start..end` of `ops`' steps ([`step_rows_in`]),
/// `num_rows` rows in `form`.
pub(crate) fn try_generate_steps_trace_as(
    ops: &[Bn254Operation],
    starts: &[usize],
    (start, end): (usize, usize),
    num_rows: usize,
    form: TraceForm,
) -> Result<TraceTable<GoldilocksField, GoldilocksExtension>, String> {
    if num_rows < end - start {
        return Err(format!(
            "{NAME}: {} steps do not fit {num_rows} rows",
            end - start
        ));
    }
    let rows = step_rows_in(ops, starts, start, end)?;
    Ok(generate_step_rows(&rows, num_rows, form))
}

/// The BITWISE lookups a step row sends, in [`bus_interactions`]' order.
pub(crate) fn row_bitwise_ops(row: &StepRow) -> Vec<BitwiseOperation> {
    let (halves, bytes) = row.checked();
    let mut out = Vec::with_capacity(halves.len() + bytes.len() / 2);
    out.extend(halves.into_iter().map(|v| {
        BitwiseOperation::halfword(BitwiseOperationType::IsHalf, v as u8, (v >> 8) as u8)
    }));
    for pair in bytes.chunks(2) {
        out.push(BitwiseOperation::byte_op(
            BitwiseOperationType::AreBytes,
            pair[0] as u8,
            pair.get(1).map_or(0, |&b| b as u8),
        ));
    }
    out
}

/// The BITWISE lookups of a call's step rows, row by row, each in
/// [`bus_interactions`]' order; refuses a call [`call_rows`] refuses.
pub fn bitwise_ops(op: &Bn254Operation) -> Result<Vec<BitwiseOperation>, String> {
    let (_, steps) = call_rows(op)?;
    Ok(steps.iter().flat_map(row_bitwise_ops).collect())
}

// =========================================================================
// Bus interactions
// =========================================================================

/// The step table's 170 interactions: the chain receive, the `IS_HALF`
/// checks (`R`, the slope, the quotients, the carries' `LO`), the byte pairs
/// (`ROUND`, the carries' `HI`), the bit ticket at `NEXT`, the chain send.
pub fn bus_interactions() -> Vec<BusInteraction> {
    let mu = || Multiplicity::Column(cols::MU);
    let t = [cols::TIMESTAMP_0, cols::TIMESTAMP_1];
    let mut out = Vec::with_capacity(NUM_INTERACTIONS);
    out.push(BusInteraction::receiver(
        BusId::BnChain,
        mu(),
        chain_tuple(
            t,
            [cols::AX, cols::AY],
            [cols::GX, cols::GY],
            packed(cols::ROUND),
            packed(cols::OP),
        ),
    ));
    for c in cols::RX..cols::HI {
        out.push(BusInteraction::sender(
            BusId::IsHalfword,
            mu(),
            vec![packed(c)],
        ));
    }
    let bytes: Vec<usize> = std::iter::once(cols::ROUND)
        .chain(cols::HI..cols::NUM_COLUMNS)
        .collect();
    for pair in bytes.chunks(2) {
        let second = pair.get(1).map_or(BusValue::constant(0), |&c| packed(c));
        out.push(BusInteraction::sender(
            BusId::AreBytes,
            mu(),
            vec![packed(pair[0]), second],
        ));
    }
    out.push(BusInteraction::sender(
        BusId::BnBit,
        Multiplicity::Column(cols::NEXT),
        bit_tuple(t, packed(cols::ROUND)),
    ));
    out.push(BusInteraction::sender(
        BusId::BnChain,
        mu(),
        chain_tuple(
            t,
            [cols::RX, cols::RY],
            [cols::GX, cols::GY],
            BusValue::linear(vec![
                term(1, cols::ROUND),
                term(1, cols::NEXT),
                LinearTerm::Constant(-1),
            ]),
            packed(cols::NEXT),
        ),
    ));
    debug_assert_eq!(out.len(), NUM_INTERACTIONS);
    out
}

// =========================================================================
// Constraints
// =========================================================================

type Gl = GoldilocksField;
type Ext = GoldilocksExtension;

/// The step table's constraints (53, [`constraint`]), degree 3 (`op·m·g`).
///
/// `MU`'s bit rule is the only bound on `MU` (a step row has no one-hot
/// flags), and it keeps the chain's range induction: a row at `MU = −1` acts
/// as a reversed step and sends its own `A` and `G` into the chain unchecked
/// (a row that receives them reads limbs no check has seen, so its identities
/// are field equations, not integer ones), and it sends every lookup negated,
/// which could answer another row's out-of-range cell. The attack it stops is
/// a cancelling pair (one row at `MU = 1`, one at `−1`, the same tuples, free
/// `A` and `G`) whose negated cell answers a forged step's out-of-range carry;
/// finding one is a lattice search, not done (`bn_step_mu_is_a_bit`).
///
/// Guards implied by others, kept because they cost nothing:
/// - [`constraint::OP_BIT`]: a received `op` matches a sent one, which is
///   the seed's 0 or a step's `NEXT` (a bit);
/// - `ROUND`'s byte check: a step at round `−1` would take the tuple the
///   drain needs and send at `−2`, `−3`, …, a chain no finite table closes.
#[derive(Clone, Copy)]
pub struct Bn254StepConstraints;

impl ConstraintSet<Gl, Ext> for Bn254StepConstraints {
    fn max_degree(&self) -> usize {
        3
    }

    fn eval<B: ConstraintBuilder<Gl, Ext>>(&self, b: &mut B) {
        step_body(b, &|_| false, true);
    }
}

/// A test's mutant of the step table's constraints: those at the listed
/// indices emitted as zero.
#[cfg(test)]
pub(crate) struct Bn254StepMutant(pub(crate) Vec<usize>);

#[cfg(test)]
impl ConstraintSet<Gl, Ext> for Bn254StepMutant {
    fn max_degree(&self) -> usize {
        3
    }

    fn eval<B: ConstraintBuilder<Gl, Ext>>(&self, b: &mut B) {
        step_body(b, &|i| self.0.contains(&i), true);
    }
}

/// A test's mutant whose `x` identity reads every row as a double
/// (`m² − 2a − x`): the op mix taken out of it.
#[cfg(test)]
pub(crate) struct Bn254StepOpMixMutant;

#[cfg(test)]
impl ConstraintSet<Gl, Ext> for Bn254StepOpMixMutant {
    fn max_degree(&self) -> usize {
        3
    }

    fn eval<B: ConstraintBuilder<Gl, Ext>>(&self, b: &mut B) {
        step_body(b, &|_| false, false);
    }
}

fn step_body<B: ConstraintBuilder<Gl, Ext>>(
    b: &mut B,
    skip: &dyn Fn(usize) -> bool,
    op_in_x: bool,
) {
    use constraint as c;
    let emit = |b: &mut B, i: usize, e: B::Expr| {
        let e = if skip(i) { b.zero() } else { e };
        b.emit_base(i, e);
    };
    let main = |b: &B, col: usize| b.main(0, col);
    for (i, col) in [
        (c::MU_BIT, cols::MU),
        (c::OP_BIT, cols::OP),
        (c::NEXT_BIT, cols::NEXT),
    ] {
        let x = main(b, col);
        let e = x.clone() * (b.one() - x);
        emit(b, i, e);
    }
    let (op, next, mu) = (main(b, cols::OP), main(b, cols::NEXT), main(b, cols::MU));
    let e = op.clone() * next.clone();
    emit(b, c::ADD_ASKS_NO_ADD, e);
    let e = next * (b.one() - mu);
    emit(b, c::NEXT_PADDING, e);

    let limbs =
        |b: &B, start: usize| -> Vec<B::Expr> { (0..LIMBS).map(|k| main(b, start + k)).collect() };
    let (ax, ay, gx, gy) = (
        limbs(b, cols::AX),
        limbs(b, cols::AY),
        limbs(b, cols::GX),
        limbs(b, cols::GY),
    );
    let (rx, ry, m) = (
        limbs(b, cols::RX),
        limbs(b, cols::RY),
        limbs(b, cols::LAMBDA),
    );
    let dx: Vec<B::Expr> = (0..LIMBS).map(|i| gx[i].clone() - ax[i].clone()).collect();
    let ax_rx: Vec<B::Expr> = (0..LIMBS).map(|i| ax[i].clone() - rx[i].clone()).collect();
    let at = |a: &[B::Expr], k: usize| (k < LIMBS).then(|| a[k].clone());
    let sum = |x: Option<B::Expr>, y: Option<B::Expr>| match (x, y) {
        (Some(x), Some(y)) => Some(x + y),
        (x, y) => x.or(y),
    };

    // The slope: (1 − op)·(2·b·m − 3·a²) + op·(m·(g − a) − (d − b)), as
    // dbl + op·(add − dbl).
    let slope: Vec<Option<B::Expr>> = (0..POSITIONS)
        .map(|k| {
            let add = sum(
                conv_expr::<B>(&m, &dx, k),
                at(&ay, k).zip(at(&gy, k)).map(|(y, g)| y - g),
            );
            let dbl = sum(
                conv_expr::<B>(&m, &ay, k).map(|t| b.const_base(2) * t),
                square_expr(b, &ax, k).map(|s| b.zero() - b.const_base(3) * s),
            );
            match (add, dbl) {
                (Some(a), Some(d)) => Some(d.clone() + op.clone() * (a - d)),
                (Some(a), None) => Some(op.clone() * a),
                (None, Some(d)) => Some(d.clone() - op.clone() * d),
                (None, None) => None,
            }
        })
        .collect();
    emit_identity(
        b,
        slope,
        cols::q(0),
        cols::lo(0),
        cols::hi(0),
        cols::MU,
        c::SLOPE,
        &emit,
    );

    // x: m² − 2a + op·(a − g) − x.
    let x: Vec<Option<B::Expr>> = (0..POSITIONS)
        .map(|k| {
            let linear = (k < LIMBS).then(|| {
                let mix = if op_in_x {
                    op.clone() * (ax[k].clone() - gx[k].clone())
                } else {
                    b.zero()
                };
                mix - b.const_base(2) * ax[k].clone() - rx[k].clone()
            });
            sum(square_expr(b, &m, k), linear)
        })
        .collect();
    emit_identity(
        b,
        x,
        cols::q(1),
        cols::lo(1),
        cols::hi(1),
        cols::MU,
        c::X,
        &emit,
    );

    // y: m·(a − x) − b − y.
    let y: Vec<Option<B::Expr>> = (0..POSITIONS)
        .map(|k| {
            let linear = (k < LIMBS).then(|| b.zero() - ay[k].clone() - ry[k].clone());
            sum(conv_expr::<B>(&m, &ax_rx, k), linear)
        })
        .collect();
    emit_identity(
        b,
        y,
        cols::q(2),
        cols::lo(2),
        cols::hi(2),
        cols::MU,
        c::Y,
        &emit,
    );
}
