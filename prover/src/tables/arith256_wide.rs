//! ARITH256_WIDE: one 256-bit multiply-add a row, the call of
//! [`executor::arith::run_wide_call`] (`ECALL −14`), under the word memory
//! format.
//!
//! A row proves, for 256-bit `X`, `Y`, `C`, `E` read from memory and `L`, `H`
//! written over `C` and `E`:
//!
//! ```text
//!   X·Y + C + E = H·2^256 + L
//! ```
//!
//! over the integers. With `L` and `H` below `2^256` (every limb checked), the
//! pair is the one split of the sum at `2^256` (which is below `2^512`).
//!
//! ## Columns (169)
//!
//! The timestamp, the four operand addresses (two 32-bit words each), `MU`;
//! `X`, `Y`, `C`, `E`, `L`, `H` as 16 limbs of 16 bits each; the 31 carries of
//! the identity, each a 16-bit `LO` and an 8-bit `HI`.
//!
//! ## The identity
//!
//! ARITH256's carry scheme (`super::arith256`) on the terms, per limb position
//! `k = 0..32`,
//!
//! ```text
//!   S_k = Σ_j X_j·Y_{k−j} + C_k + E_k − L_k − H_{k−16},
//! ```
//!
//! `C_k`, `E_k`, `L_k` zero past 15 and `H_{k−16}` zero before 16; the carry
//! `C_k = LO_k + 2^16·HI_k − 2^23·MU`, `C_31 = 0`. Every `|S_k| < 2^37`, the
//! carries are checked into `[−2^23, 2^23)`, so each identity holds over the
//! integers and they telescope to the relation. Honest carries lie in
//! `[0, 2^21)`.
//!
//! ## Memory
//!
//! Registers: `x12` (X's address) at `T`, `x13` (Y's) at `T + 1`, `x10` (C's)
//! and `x11` (E's) at `T + 2`. Words: `X`'s four read at `T`, `Y`'s at `T + 1`,
//! and each word of `C` and of `E` one access at `T + 2` (old `C`, new `L`; old
//! `E`, new `H`): sixteen word messages, every limb checked. `C` and `E` must
//! not overlap (the executor refuses it); `X` and `Y` may alias anything.

use stark::constraints::builder::{ConstraintBuilder, ConstraintSet};
use stark::lookup::{BusInteraction, BusValue, Multiplicity};
use stark::trace::TraceTable;

use executor::arith::{ARITH256_WIDE_SYSCALL_NUMBER, WideCall};

use super::arith256::{
    CARRY_OFFSET, LIMBS, col_plus, fe_from_i64, limbs16, packed, register_read_in, split_carry,
    word_of_limbs,
};
use super::bitwise::{BitwiseOperation, BitwiseOperationType};
use super::gpack::{TraceForm, WidthHint, generate_main};
use super::types::{BusId, FE, GoldilocksExtension, GoldilocksField, VmTable};
use super::word_memory::access_message;

/// The name the AIR set gives an ARITH256_WIDE table: `ARITH256_WIDE[i]`.
pub const NAME: &str = "ARITH256_WIDE";

/// Limb positions the identity spans: `H` reaches position 31.
pub const POSITIONS: usize = 2 * LIMBS;
/// Carries the identity holds (`C_31` is zero).
pub const CARRIES: usize = POSITIONS - 1;

/// Column indices.
pub mod cols {
    use super::{CARRIES, LIMBS};

    pub const TIMESTAMP_0: usize = 0;
    pub const TIMESTAMP_1: usize = 1;
    /// `C`'s address (`x10`); `L` is written there.
    pub const ADDR_C_0: usize = 2;
    pub const ADDR_C_1: usize = 3;
    /// `E`'s address (`x11`); `H` is written there.
    pub const ADDR_E_0: usize = 4;
    pub const ADDR_E_1: usize = 5;
    /// `X`'s address (`x12`).
    pub const ADDR_X_0: usize = 6;
    pub const ADDR_X_1: usize = 7;
    /// `Y`'s address (`x13`).
    pub const ADDR_Y_0: usize = 8;
    pub const ADDR_Y_1: usize = 9;
    /// 1 on a call's row, 0 on padding.
    pub const MU: usize = 10;
    /// 16-bit limbs, least significant first.
    pub const X: usize = 11;
    pub const Y: usize = X + LIMBS;
    pub const C: usize = Y + LIMBS;
    pub const E: usize = C + LIMBS;
    /// The sum's low 256 bits.
    pub const L: usize = E + LIMBS;
    /// The sum's high 256 bits.
    pub const H: usize = L + LIMBS;
    /// The carries' low 16 bits (31).
    pub const LO: usize = H + LIMBS;
    /// The carries' high bytes (31).
    pub const HI: usize = LO + CARRIES;

    pub const NUM_COLUMNS: usize = HI + CARRIES;
}

const _: () = assert!(cols::NUM_COLUMNS == 169);

/// How many constraints [`Arith256WideConstraints`] emits: `MU` a bit, one
/// identity a limb position.
pub const NUM_CONSTRAINTS: usize = 1 + POSITIONS;

/// The first constraint of the identity.
pub const IDENTITY: usize = 1;

/// One ARITH256_WIDE call: its timestamp, its four operand addresses, the
/// executor's operands and answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Arith256WideOperation {
    pub timestamp: u64,
    pub addr_c: u64,
    pub addr_e: u64,
    pub addr_x: u64,
    pub addr_y: u64,
    pub call: WideCall,
}

/// A row's values as integers, what the identity reads (a test may put any
/// out of its range).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct WideLimbs {
    pub(crate) x: [i64; LIMBS],
    pub(crate) y: [i64; LIMBS],
    pub(crate) c: [i64; LIMBS],
    pub(crate) e: [i64; LIMBS],
    pub(crate) l: [i64; LIMBS],
    pub(crate) h: [i64; LIMBS],
}

impl WideLimbs {
    pub(crate) fn of(op: &Arith256WideOperation) -> Self {
        let l = |v: &[u64; 4]| limbs16(v).map(i64::from);
        let c = &op.call;
        Self {
            x: l(&c.x),
            y: l(&c.y),
            c: l(&c.c),
            e: l(&c.e),
            l: l(&c.lo),
            h: l(&c.hi),
        }
    }

    /// `S_k` at each limb position, over the integers.
    pub(crate) fn terms(&self) -> [i64; POSITIONS] {
        std::array::from_fn(|k| {
            let xy: i64 = (k.saturating_sub(LIMBS - 1)..=k.min(LIMBS - 1))
                .map(|j| self.x[j] * self.y[k - j])
                .sum();
            let low = if k < LIMBS {
                self.c[k] + self.e[k] - self.l[k]
            } else {
                -self.h[k - LIMBS]
            };
            xy + low
        })
    }

    /// The carry chain and whether it is exact (as `RowLimbs::carries`).
    pub(crate) fn carries(&self) -> ([i64; CARRIES], bool) {
        let terms = self.terms();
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

/// Why `op`'s row cannot be laid out, if it cannot.
pub(crate) fn row_problem(op: &Arith256WideOperation) -> Option<String> {
    let (carries, exact) = WideLimbs::of(op).carries();
    if !exact {
        return Some("X·Y + C + E = H·2^256 + L does not hold".into());
    }
    if let Some(&bad) = carries
        .iter()
        .find(|&&k| !(0..1 << 8).contains(&split_carry(k).1))
    {
        return Some(format!("carry {bad} is out of range"));
    }
    None
}

// =========================================================================
// Trace generation
// =========================================================================

pub(crate) static WIDTHS: WidthHint = WidthHint::new();

/// The table of `ops`, wide, padded to a power of two (at least four rows),
/// unchecked (the tamper tests' builder).
pub fn generate_arith256_wide_trace(
    ops: &[Arith256WideOperation],
) -> TraceTable<GoldilocksField, GoldilocksExtension> {
    generate_rows(ops, ops.len().next_power_of_two().max(4), TraceForm::Wide)
}

/// The table of `ops` in `form`, `num_rows` rows, refusing an op its row
/// cannot hold, named by its row and timestamp.
pub fn try_generate_arith256_wide_trace_as(
    ops: &[Arith256WideOperation],
    num_rows: usize,
    form: TraceForm,
) -> Result<TraceTable<GoldilocksField, GoldilocksExtension>, String> {
    if num_rows < ops.len() {
        return Err(format!(
            "ARITH256_WIDE: {} calls do not fit {num_rows} rows",
            ops.len()
        ));
    }
    if let Some((row, op, why)) = ops
        .iter()
        .enumerate()
        .find_map(|(i, op)| row_problem(op).map(|w| (i, op, w)))
    {
        return Err(format!(
            "ARITH256_WIDE call {row} (timestamp {}): {why}",
            op.timestamp
        ));
    }
    Ok(generate_rows(ops, num_rows, form))
}

fn generate_rows(
    ops: &[Arith256WideOperation],
    num_rows: usize,
    form: TraceForm,
) -> TraceTable<GoldilocksField, GoldilocksExtension> {
    generate_main!(form, &WIDTHS, num_rows, cols::NUM_COLUMNS, |table| {
        for (row, op) in ops.iter().enumerate() {
            write_row(table, row, op);
        }
    })
}

fn write_row(table: &mut impl VmTable, row: usize, op: &Arith256WideOperation) {
    let c = &op.call;
    table.set_dword_wl(row, cols::TIMESTAMP_0, op.timestamp);
    table.set_dword_wl(row, cols::ADDR_C_0, op.addr_c);
    table.set_dword_wl(row, cols::ADDR_E_0, op.addr_e);
    table.set_dword_wl(row, cols::ADDR_X_0, op.addr_x);
    table.set_dword_wl(row, cols::ADDR_Y_0, op.addr_y);
    table.set_fe(row, cols::MU, FE::one());
    for (start, v) in [
        (cols::X, &c.x),
        (cols::Y, &c.y),
        (cols::C, &c.c),
        (cols::E, &c.e),
        (cols::L, &c.lo),
        (cols::H, &c.hi),
    ] {
        table.set_halves(row, start, &limbs16(v));
    }
    let (carries, _) = WideLimbs::of(op).carries();
    for (k, &carry) in carries.iter().enumerate() {
        let (lo, hi) = split_carry(carry);
        table.set_u64(row, cols::LO + k, lo);
        table.set_fe(row, cols::HI + k, fe_from_i64(hi));
    }
}

/// The BITWISE lookups `op`'s row sends, in [`bus_interactions`]' order.
pub fn bitwise_ops(op: &Arith256WideOperation) -> Vec<BitwiseOperation> {
    let c = &op.call;
    let half =
        |v: u16| BitwiseOperation::halfword(BitwiseOperationType::IsHalf, v as u8, (v >> 8) as u8);
    let (carries, _) = WideLimbs::of(op).carries();
    let split: [(u64, i64); CARRIES] = carries.map(split_carry);
    let mut out = Vec::with_capacity(6 * LIMBS + CARRIES + CARRIES.div_ceil(2));
    for v in [&c.x, &c.y, &c.c, &c.e, &c.lo, &c.hi] {
        out.extend(limbs16(v).map(half));
    }
    out.extend(split.iter().map(|&(lo, _)| half(lo as u16)));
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

/// The call's sixteen word accesses in timestamp order, `(address,
/// timestamp, old, new)`: `X`'s at `T`, `Y`'s at `T + 1`, `C`'s (to `L`) and
/// `E`'s (to `H`) at `T + 2`.
pub fn word_accesses(op: &Arith256WideOperation) -> [(u64, u64, u64, u64); 16] {
    let c = &op.call;
    let t = op.timestamp;
    std::array::from_fn(|i| {
        let w = i % 4;
        let at = 8 * w as u64;
        match i / 4 {
            0 => (op.addr_x + at, t, c.x[w], c.x[w]),
            1 => (op.addr_y + at, t + 1, c.y[w], c.y[w]),
            2 => (op.addr_c + at, t + 2, c.c[w], c.lo[w]),
            _ => (op.addr_e + at, t + 2, c.e[w], c.hi[w]),
        }
    })
}

// =========================================================================
// Bus interactions
// =========================================================================

const CALL_AT: i64 = 0;
const SECOND_INPUT_AT: i64 = 1;
const RESULT_AT: i64 = 2;
const _: () = assert!(
    CALL_AT == 0
        && CALL_AT < SECOND_INPUT_AT
        && SECOND_INPUT_AT < RESULT_AT
        && RESULT_AT < super::cpu::TIMESTAMP_STRIDE as i64
);

/// ARITH256_WIDE's interactions (164): the `Ecall` receive, four register
/// reads, sixteen word messages, 127 `IS_HALF` checks, 16 `ARE_BYTES` pairs;
/// all at `MU`.
pub fn bus_interactions() -> Vec<BusInteraction> {
    let mu = || Multiplicity::Column(cols::MU);
    let ts = |k: i64| col_plus(cols::TIMESTAMP_0, k);
    let read = |reg: u64, lo: usize, hi: usize, at: i64| {
        register_read_in(
            reg,
            packed(lo),
            packed(hi),
            ts(at),
            cols::TIMESTAMP_1,
            cols::MU,
        )
    };
    let mut out = Vec::with_capacity(164);
    out.push(BusInteraction::receiver(
        BusId::Ecall,
        mu(),
        vec![
            ts(CALL_AT),
            packed(cols::TIMESTAMP_1),
            BusValue::constant(ARITH256_WIDE_SYSCALL_NUMBER & 0xFFFF_FFFF),
            BusValue::constant(ARITH256_WIDE_SYSCALL_NUMBER >> 32),
        ],
    ));
    out.push(read(12, cols::ADDR_X_0, cols::ADDR_X_1, CALL_AT));
    out.push(read(13, cols::ADDR_Y_0, cols::ADDR_Y_1, SECOND_INPUT_AT));
    out.push(read(10, cols::ADDR_C_0, cols::ADDR_C_1, RESULT_AT));
    out.push(read(11, cols::ADDR_E_0, cols::ADDR_E_1, RESULT_AT));

    let address = |lo: usize, hi: usize, w: usize| [col_plus(lo, 8 * w as i64), packed(hi)];
    for (lo, hi, at, old, new) in [
        (cols::ADDR_X_0, cols::ADDR_X_1, CALL_AT, cols::X, cols::X),
        (
            cols::ADDR_Y_0,
            cols::ADDR_Y_1,
            SECOND_INPUT_AT,
            cols::Y,
            cols::Y,
        ),
        (cols::ADDR_C_0, cols::ADDR_C_1, RESULT_AT, cols::C, cols::L),
        (cols::ADDR_E_0, cols::ADDR_E_1, RESULT_AT, cols::E, cols::H),
    ] {
        for w in 0..4 {
            out.push(BusInteraction::sender(
                BusId::MemWordMsg,
                mu(),
                access_message(
                    address(lo, hi, w),
                    ts(at),
                    word_of_limbs(old, w),
                    word_of_limbs(new, w),
                ),
            ));
        }
    }

    let mut halves: Vec<usize> = Vec::with_capacity(127);
    for start in [cols::X, cols::Y, cols::C, cols::E, cols::L, cols::H] {
        halves.extend(start..start + LIMBS);
    }
    halves.extend(cols::LO..cols::LO + CARRIES);
    for c in halves {
        out.push(BusInteraction::sender(
            BusId::IsHalfword,
            mu(),
            vec![packed(c)],
        ));
    }
    for m in 0..CARRIES.div_ceil(2) {
        let second = if 2 * m + 1 < CARRIES {
            packed(cols::HI + 2 * m + 1)
        } else {
            BusValue::constant(0)
        };
        out.push(BusInteraction::sender(
            BusId::AreBytes,
            mu(),
            vec![packed(cols::HI + 2 * m), second],
        ));
    }
    debug_assert_eq!(out.len(), 164);
    out
}

// =========================================================================
// Constraints
// =========================================================================

type Gl = GoldilocksField;
type Ext = GoldilocksExtension;

/// ARITH256_WIDE's constraints (33, degree 2): `MU` a bit (0), then the
/// identity at limb positions 0..32 (1..33). `MU`'s bit rule is the
/// table's only flag rule and is kept as load-bearing: no forgery it alone
/// refuses is known (a call counted once with a row at `MU = 2` needs a
/// second at `MU = −1`, whose carries' offset `2^23·MU` the carries' range
/// checks refuse as well), but that argument reads the `MU = −1` row alone,
/// and once weights may be negative another row can cancel its lookups, so
/// redundancy is not shown.
#[derive(Clone, Copy)]
pub struct Arith256WideConstraints;

impl ConstraintSet<Gl, Ext> for Arith256WideConstraints {
    fn eval<B: ConstraintBuilder<Gl, Ext>>(&self, b: &mut B) {
        Self::body(b, &|_| false);
    }
}

/// A test's mutant: the constraints at the listed indices emitted as zero.
#[cfg(test)]
pub(crate) struct Arith256WideMutant(pub(crate) Vec<usize>);

#[cfg(test)]
impl ConstraintSet<Gl, Ext> for Arith256WideMutant {
    fn eval<B: ConstraintBuilder<Gl, Ext>>(&self, b: &mut B) {
        Arith256WideConstraints::body(b, &|i| self.0.contains(&i));
    }
}

impl Arith256WideConstraints {
    fn body<B: ConstraintBuilder<Gl, Ext>>(b: &mut B, skip: &dyn Fn(usize) -> bool) {
        let emit = |b: &mut B, i: usize, e: B::Expr| {
            let e = if skip(i) { b.zero() } else { e };
            b.emit_base(i, e);
        };
        let main = |b: &B, c: usize| b.main(0, c);
        let mu = main(b, cols::MU);
        let e = mu.clone() * (b.one() - mu.clone());
        emit(b, 0, e);

        let limbs = |b: &B, start: usize| -> Vec<B::Expr> {
            (0..LIMBS).map(|k| main(b, start + k)).collect()
        };
        let x = limbs(b, cols::X);
        let y = limbs(b, cols::Y);
        let c = limbs(b, cols::C);
        let ev = limbs(b, cols::E);
        let l = limbs(b, cols::L);
        let h = limbs(b, cols::H);
        let shift = b.const_base(1 << 16);
        let offset = b.const_base(CARRY_OFFSET as u64);
        let carry = |b: &B, k: usize| -> B::Expr {
            main(b, cols::LO + k) + shift.clone() * main(b, cols::HI + k)
                - offset.clone() * mu.clone()
        };
        let mut prev: Option<B::Expr> = None;
        for k in 0..POSITIONS {
            let mut s = (k.saturating_sub(LIMBS - 1)..=k.min(LIMBS - 1))
                .map(|j| x[j].clone() * y[k - j].clone())
                .reduce(|s, t| s + t)
                .unwrap_or_else(|| b.zero());
            if k < LIMBS {
                s = s + c[k].clone() + ev[k].clone() - l[k].clone();
            } else {
                s = s - h[k - LIMBS].clone();
            }
            let c_k = (k < CARRIES).then(|| carry(b, k));
            let mut root = match &c_k {
                Some(ck) => shift.clone() * ck.clone() - s,
                None => b.zero() - s,
            };
            if let Some(p) = prev {
                root = root - p;
            }
            emit(b, IDENTITY + k, root);
            prev = c_k;
        }
    }
}

#[cfg(test)]
#[path = "arith256_wide_tests.rs"]
pub(super) mod tests;
