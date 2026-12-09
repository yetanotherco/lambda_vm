//! ARITH256: one 256-bit modular operation a row, the call of
//! [`executor::arith`] (`ECALL −13`), under the word memory format.
//!
//! A row proves, for 256-bit `X`, `Y`, `M` read from memory and `D` written
//! over `X`:
//!
//! ```text
//!   N = Q·M + D,   D < M,   N = X·Y (multiply), X + Y (add), X + M − Y (subtract)
//! ```
//!
//! over the integers, with `Q` a witness. By the division theorem `(Q, D)` is
//! unique for any `X`, `Y` (reduced or not), so `D = N mod M`; `M = 0` admits
//! no `D`. The row leans on nothing the guest checked.
//!
//! ## Which opcodes reach the 256-bit calls
//!
//! The guest's crypto provider (`ethrex-crypto`'s `arith` module) makes them
//! for two EVM operations today: MULMOD (ARITH256 alone) and the MODEXP
//! precompile (ARITH256 for a modulus of one 256-bit digit, with ARITH256_DIV
//! reducing a longer base; ARITH256_WIDE and ARITH256_DIV above one digit).
//! ADDMOD stays in ethrex's software: its handler adds and reduces by itself
//! and the `Crypto` trait has no hook for it, so the guest's own add-mod is
//! used only inside MULMOD and MODEXP.
//!
//! ## Columns (171)
//!
//! The timestamp, the three operand addresses (two 32-bit words each), `MU`,
//! the one-hot operation flags `F_MUL`, `F_ADD`, `F_SUB`; `X`, `Y`, `M`, `D` as
//! 16 limbs of 16 bits each, `Q` as 17; the 31 carries of the identity, each a
//! 16-bit `LO` and an 8-bit `HI`; `SUB`, the 16 limbs of `D + 2^256 − M`.
//!
//! ## The identity at 16-bit limb positions
//!
//! Per position `k = 0..32`:
//!
//! ```text
//!   2^16·C_k − C_{k−1} − S_k = 0,   C_{−1} = 0,   C_31 = 0 (no column),
//!   S_k = F_MUL·Σ_j X_j·Y_{k−j} + (F_ADD + F_SUB)·X_k + (F_ADD − F_SUB)·Y_k
//!         + F_SUB·M_k − Σ_j Q_j·M_{k−j} − D_k,
//!   C_k = LO_k + 2^16·HI_k − 2^23·MU   (k < 31).
//! ```
//!
//! Why it is sound: every limb is below `2^16` (`IS_HALF`), so at most 16
//! products of two limbs land at a position and `|S_k| < 2^37`; every carry
//! is in `[−2^23, 2^23)` by its checks; so each constraint's terms are below
//! `2^40` in size, far below the field's half, and each holds over the
//! integers. They telescope: `Σ_k 2^{16k}·S_k = 2^512·C_31 − C_{−1} = 0`, which
//! is `N − Q·M − D = 0`. On a row the flags are one-hot (each a bit, their sum
//! `MU`, a bit), so exactly one numerator is selected, and the operation
//! register `a3` is read as `F_ADD + 2·F_SUB`: it names the flag.
//!
//! The honest carries are within `±2^21` for any limbs in range (the
//! positions' sums are below `2^36`), so the carry check never refuses an
//! honest call.
//!
//! ## `D < M`
//!
//! ECREC's overflow chain with the modulus a column: `M + SUB = D + 2^256`,
//! eight carries at 32-bit word positions, each the linear form
//! `(M_w + SUB_w + c_{w−1} − D_w) / 2^32`, the first seven bits, the last `MU`.
//! With `SUB < 2^256` (`IS_HALF` on its limbs), `D = M + SUB − 2^256 < M`.
//!
//! ## Memory
//!
//! Registers are read as ECREC reads them (`x11` at `T`, `x12` and `x13` at
//! `T + 1`, `x10` at `T + 2`). `Y`'s four words are read at `T`, `M`'s at
//! `T + 1`, and each of `X`'s words is one access at `T + 2` whose old word is
//! `X`'s and whose new word is `D`'s: twelve word messages on
//! [`BusId::MemWordMsg`], every limb of every word checked in the row, so the
//! words it writes are canonical. A word takes one access a timestamp, so with
//! three timestamps any operand may alias any other.
//!
//! Padding rows are all zero: every interaction is gated by `MU` and the
//! carries' offset is `MU`'s.

// Limb arithmetic reads several arrays at one position: loops over the
// position say so most plainly.
#![allow(clippy::needless_range_loop)]

use stark::constraints::builder::{ConstraintBuilder, ConstraintSet};
use stark::lookup::{BusInteraction, BusValue, LinearTerm, Multiplicity, Packing};
use stark::trace::TraceTable;

use executor::arith::{ARITH256_SYSCALL_NUMBER, ArithCall, ArithOp};

use super::bitwise::{BitwiseOperation, BitwiseOperationType};
use super::gpack::{TraceForm, WidthHint, generate_main};
use super::types::{BusId, FE, GoldilocksExtension, GoldilocksField, VmTable};
use super::word_memory::access_message;
use crate::constraints::templates::INV_SHIFT_32;

/// The name the AIR set gives an ARITH256 table: `ARITH256[i]`.
pub const NAME: &str = "ARITH256";

/// 16-bit limbs of a 256-bit operand.
pub const LIMBS: usize = 16;
/// 16-bit limbs of the quotient.
pub const Q_LIMBS: usize = executor::arith::QUOTIENT_LIMBS;
/// Limb positions the identity spans: `Q·M` reaches position 31.
pub const POSITIONS: usize = Q_LIMBS + LIMBS - 1;
/// Carries the identity holds (`C_31` is zero).
pub const CARRIES: usize = POSITIONS - 1;
/// The offset that makes every carry a 24-bit number: `C + 2^23` is
/// `LO + 2^16·HI` with `LO < 2^16`, `HI < 2^8`.
pub const CARRY_OFFSET: i64 = 1 << 23;

/// Column indices.
pub mod cols {
    use super::{CARRIES, LIMBS, Q_LIMBS};

    pub const TIMESTAMP_0: usize = 0;
    pub const TIMESTAMP_1: usize = 1;
    /// `X`'s address (`x10`), low and high 32-bit words; `D` is written there.
    pub const ADDR_X_0: usize = 2;
    pub const ADDR_X_1: usize = 3;
    /// `Y`'s address (`x11`).
    pub const ADDR_Y_0: usize = 4;
    pub const ADDR_Y_1: usize = 5;
    /// `M`'s address (`x12`).
    pub const ADDR_M_0: usize = 6;
    pub const ADDR_M_1: usize = 7;
    /// 1 on a call's row, 0 on padding.
    pub const MU: usize = 8;
    /// The operation, one-hot: multiply, add, subtract.
    pub const F_MUL: usize = 9;
    pub const F_ADD: usize = 10;
    pub const F_SUB: usize = 11;
    /// 16-bit limbs, least significant first.
    pub const X: usize = 12;
    pub const Y: usize = X + LIMBS;
    pub const M: usize = Y + LIMBS;
    pub const D: usize = M + LIMBS;
    /// The quotient's 17 limbs.
    pub const Q: usize = D + LIMBS;
    /// The carries' low 16 bits (31).
    pub const LO: usize = Q + Q_LIMBS;
    /// The carries' high bytes (31).
    pub const HI: usize = LO + CARRIES;
    /// `D + 2^256 − M`'s 16 limbs (the `D < M` chain).
    pub const SUB: usize = HI + CARRIES;

    pub const NUM_COLUMNS: usize = SUB + LIMBS;
}

const _: () = assert!(cols::NUM_COLUMNS == 171);

/// How many constraints [`Arith256Constraints`] emits: five flag rules, one
/// identity a limb position, eight for the `D < M` chain.
pub const NUM_CONSTRAINTS: usize = 5 + POSITIONS + 8;

// =========================================================================
// The operation and its witness
// =========================================================================

/// One ARITH256 call: its timestamp, its three operand addresses, and the
/// executor's operands and answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Arith256Operation {
    pub timestamp: u64,
    pub addr_x: u64,
    pub addr_y: u64,
    pub addr_m: u64,
    pub call: ArithCall,
}

/// A 256-bit value's 16-bit limbs.
pub(crate) fn limbs16(v: &[u64; 4]) -> [u16; LIMBS] {
    std::array::from_fn(|i| (v[i / 4] >> (16 * (i % 4))) as u16)
}

/// The quotient's 17 limbs.
pub(crate) fn q_limbs(q: &[u64; 5]) -> [u16; Q_LIMBS] {
    std::array::from_fn(|i| (q[i / 4] >> (16 * (i % 4))) as u16)
}

/// A row's values as integers: what the identity reads. A test may put any
/// entry out of its range.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RowLimbs {
    pub(crate) x: [i64; LIMBS],
    pub(crate) y: [i64; LIMBS],
    pub(crate) m: [i64; LIMBS],
    pub(crate) d: [i64; LIMBS],
    pub(crate) q: [i64; Q_LIMBS],
    /// `F_MUL`, `F_ADD`, `F_SUB`.
    pub(crate) flags: [i64; 3],
}

impl RowLimbs {
    /// The limbs of `op`'s row.
    pub(crate) fn of(op: &Arith256Operation) -> Self {
        let c = &op.call;
        let l = |v: &[u64; 4]| limbs16(v).map(i64::from);
        let mut flags = [0; 3];
        flags[c.op as usize] = 1;
        Self {
            x: l(&c.x),
            y: l(&c.y),
            m: l(&c.m),
            d: l(&c.answer.d),
            q: q_limbs(&c.answer.q).map(i64::from),
            flags,
        }
    }

    /// `S_k` at each limb position, as the constraints compute it, over the
    /// integers.
    pub(crate) fn terms(&self) -> [i64; POSITIONS] {
        let [f_mul, f_add, f_sub] = self.flags;
        let at = |a: &[i64; LIMBS], k: usize| if k < LIMBS { a[k] } else { 0 };
        std::array::from_fn(|k| {
            let xy: i64 = (k.saturating_sub(LIMBS - 1)..=k.min(LIMBS - 1))
                .map(|j| self.x[j] * self.y[k - j])
                .sum();
            let qm: i64 = (k.saturating_sub(LIMBS - 1)..=k.min(Q_LIMBS - 1))
                .map(|j| self.q[j] * self.m[k - j])
                .sum();
            f_mul * xy
                + (f_add + f_sub) * at(&self.x, k)
                + (f_add - f_sub) * at(&self.y, k)
                + f_sub * at(&self.m, k)
                - qm
                - at(&self.d, k)
        })
    }

    /// The carry chain of the row's terms, `C_k = (C_{k−1} + S_k) / 2^16`
    /// (floored) for `k < 31`, and whether the chain is exact: every division
    /// exact and `C_30 + S_31 = 0`, which an honest row's terms always are.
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

/// A carry's `(LO, HI)`: `C + 2^23 = LO + 2^16·HI`, `LO` in `0..2^16`. A carry
/// outside `[−2^23, 2^23)` gives an `HI` outside `0..2^8`, which its check
/// refuses.
pub(crate) fn split_carry(c: i64) -> (u64, i64) {
    let v = c + CARRY_OFFSET;
    let lo = v.rem_euclid(1 << 16);
    (lo as u64, (v - lo) >> 16)
}

/// `D + 2^256 − M` (that is `D − M mod 2^256`) as 16 limbs.
pub(crate) fn sub_limbs(d: &[u64; 4], m: &[u64; 4]) -> [u16; LIMBS] {
    let mut out = [0u64; 4];
    let mut borrow = false;
    for i in 0..4 {
        let (s, b1) = d[i].overflowing_sub(m[i]);
        let (s, b2) = s.overflowing_sub(u64::from(borrow));
        out[i] = s;
        borrow = b1 || b2;
    }
    limbs16(&out)
}

/// Why `op`'s row cannot be laid out, if it cannot: its answer is not its
/// operands' (the identity does not hold exactly, or `D ≥ M`), or a carry's
/// high part is not a byte.
pub(crate) fn row_problem(op: &Arith256Operation) -> Option<String> {
    let c = &op.call;
    if !lt(&c.answer.d, &c.m) {
        return Some("D ≥ M".into());
    }
    let (carries, exact) = RowLimbs::of(op).carries();
    if !exact {
        return Some("N = Q·M + D does not hold".into());
    }
    if let Some(&bad) = carries
        .iter()
        .find(|&&k| !(0..1 << 8).contains(&split_carry(k).1))
    {
        return Some(format!("carry {bad} is out of range"));
    }
    None
}

fn lt(a: &[u64; 4], b: &[u64; 4]) -> bool {
    for i in (0..4).rev() {
        if a[i] != b[i] {
            return a[i] < b[i];
        }
    }
    false
}

// =========================================================================
// Trace generation
// =========================================================================

/// The widths ARITH256 traces needed so far in this process (`tables::gpack`).
pub(crate) static WIDTHS: WidthHint = WidthHint::new();

pub(crate) fn fe_from_i64(c: i64) -> FE {
    if c >= 0 {
        FE::from(c as u64)
    } else {
        FE::zero() - FE::from(c.unsigned_abs())
    }
}

/// The table of `ops`, wide, padded to a power of two (at least four rows).
/// Unchecked: a broken op is laid out with the carries its constraints refuse
/// (what the tamper tests build); the finish builds with
/// [`try_generate_arith256_trace_as`].
pub fn generate_arith256_trace(
    ops: &[Arith256Operation],
) -> TraceTable<GoldilocksField, GoldilocksExtension> {
    generate_rows(ops, ops.len().next_power_of_two().max(4), TraceForm::Wide)
}

/// The table of `ops` in `form`, `num_rows` rows, refusing an op its row
/// cannot hold ([`row_problem`]), named by its row and timestamp.
pub fn try_generate_arith256_trace_as(
    ops: &[Arith256Operation],
    num_rows: usize,
    form: TraceForm,
) -> Result<TraceTable<GoldilocksField, GoldilocksExtension>, String> {
    if num_rows < ops.len() {
        return Err(format!(
            "ARITH256: {} calls do not fit {num_rows} rows",
            ops.len()
        ));
    }
    if let Some((row, op, why)) = ops
        .iter()
        .enumerate()
        .find_map(|(i, op)| row_problem(op).map(|w| (i, op, w)))
    {
        return Err(format!(
            "ARITH256 call {row} (timestamp {}): {why}",
            op.timestamp
        ));
    }
    Ok(generate_rows(ops, num_rows, form))
}

fn generate_rows(
    ops: &[Arith256Operation],
    num_rows: usize,
    form: TraceForm,
) -> TraceTable<GoldilocksField, GoldilocksExtension> {
    generate_main!(form, &WIDTHS, num_rows, cols::NUM_COLUMNS, |table| {
        for (row, op) in ops.iter().enumerate() {
            write_row(table, row, op);
        }
    })
}

fn write_row(table: &mut impl VmTable, row: usize, op: &Arith256Operation) {
    let c = &op.call;
    table.set_dword_wl(row, cols::TIMESTAMP_0, op.timestamp);
    table.set_dword_wl(row, cols::ADDR_X_0, op.addr_x);
    table.set_dword_wl(row, cols::ADDR_Y_0, op.addr_y);
    table.set_dword_wl(row, cols::ADDR_M_0, op.addr_m);
    table.set_fe(row, cols::MU, FE::one());
    let flag = match c.op {
        ArithOp::Mul => cols::F_MUL,
        ArithOp::Add => cols::F_ADD,
        ArithOp::Sub => cols::F_SUB,
    };
    table.set_fe(row, flag, FE::one());
    table.set_halves(row, cols::X, &limbs16(&c.x));
    table.set_halves(row, cols::Y, &limbs16(&c.y));
    table.set_halves(row, cols::M, &limbs16(&c.m));
    table.set_halves(row, cols::D, &limbs16(&c.answer.d));
    table.set_halves(row, cols::Q, &q_limbs(&c.answer.q));
    let (carries, _) = RowLimbs::of(op).carries();
    for (k, &carry) in carries.iter().enumerate() {
        let (lo, hi) = split_carry(carry);
        table.set_u64(row, cols::LO + k, lo);
        table.set_fe(row, cols::HI + k, fe_from_i64(hi));
    }
    table.set_halves(row, cols::SUB, &sub_limbs(&c.answer.d, &c.m));
}

/// The BITWISE lookups `op`'s row sends: `IS_HALF` on every limb of `X`,
/// `Y`, `M`, `D`, `Q`, the carries' `LO` and `SUB`, then the carries' `HI` in
/// byte pairs (the last with 0), in the order [`bus_interactions`] lists them.
pub fn bitwise_ops(op: &Arith256Operation) -> Vec<BitwiseOperation> {
    let c = &op.call;
    let half =
        |v: u16| BitwiseOperation::halfword(BitwiseOperationType::IsHalf, v as u8, (v >> 8) as u8);
    let (carries, _) = RowLimbs::of(op).carries();
    let split: [(u64, i64); CARRIES] = carries.map(split_carry);
    let mut out = Vec::with_capacity(128 + CARRIES.div_ceil(2));
    for limbs in [
        limbs16(&c.x),
        limbs16(&c.y),
        limbs16(&c.m),
        limbs16(&c.answer.d),
    ] {
        out.extend(limbs.map(half));
    }
    out.extend(q_limbs(&c.answer.q).map(half));
    out.extend(split.iter().map(|&(lo, _)| half(lo as u16)));
    out.extend(sub_limbs(&c.answer.d, &c.m).map(half));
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

/// The call's twelve word accesses, in timestamp order: `(address,
/// timestamp, old, new)`, each an access (old and new; a read has them
/// equal). `Y`'s words at `T`, `M`'s at `T + 1`, `X`'s (old) and `D`'s (new)
/// at `T + 2`.
pub fn word_accesses(op: &Arith256Operation) -> [(u64, u64, u64, u64); 12] {
    let c = &op.call;
    let t = op.timestamp;
    std::array::from_fn(|i| {
        let w = i % 4;
        let at = 8 * w as u64;
        match i / 4 {
            0 => (op.addr_y + at, t, c.y[w], c.y[w]),
            1 => (op.addr_m + at, t + 1, c.m[w], c.m[w]),
            _ => (op.addr_x + at, t + 2, c.x[w], c.answer.d[w]),
        }
    })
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
    register_read_in(reg, lo, hi, ts, cols::TIMESTAMP_1, cols::MU)
}

/// [`register_read`] in a table whose timestamp's high word is `ts_hi` and
/// multiplicity `mu`.
pub(crate) fn register_read_in(
    reg: u64,
    lo: BusValue,
    hi: BusValue,
    ts: BusValue,
    ts_hi: usize,
    mu: usize,
) -> BusInteraction {
    let mut value: Vec<BusValue> = vec![lo, hi];
    value.extend(std::iter::repeat_n(BusValue::constant(0), 6));
    let mut v = Vec::with_capacity(24);
    v.extend(value.clone());
    v.push(BusValue::constant(1));
    v.push(BusValue::constant(2 * reg));
    v.push(BusValue::constant(0));
    v.extend(value);
    v.push(ts);
    v.push(packed(ts_hi));
    v.push(BusValue::constant(1));
    v.push(BusValue::constant(0));
    v.push(BusValue::constant(0));
    BusInteraction::sender(BusId::Memw, Multiplicity::Column(mu), v)
}

/// Word `w` (`0..4`) of the 16 limbs at `start`, as its two 32-bit halves.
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

/// ARITH256's interactions (161): the `Ecall` receive, four register reads,
/// twelve word messages, 128 `IS_HALF` checks, 16 `ARE_BYTES` pairs; all at
/// `MU`.
pub fn bus_interactions() -> Vec<BusInteraction> {
    let mu = || Multiplicity::Column(cols::MU);
    let ts = |k: i64| col_plus(cols::TIMESTAMP_0, k);
    let mut out = Vec::with_capacity(161);

    out.push(BusInteraction::receiver(
        BusId::Ecall,
        mu(),
        vec![
            ts(CALL_AT),
            packed(cols::TIMESTAMP_1),
            BusValue::constant(ARITH256_SYSCALL_NUMBER & 0xFFFF_FFFF),
            BusValue::constant(ARITH256_SYSCALL_NUMBER >> 32),
        ],
    ));

    out.push(register_read(
        11,
        packed(cols::ADDR_Y_0),
        packed(cols::ADDR_Y_1),
        ts(CALL_AT),
    ));
    out.push(register_read(
        12,
        packed(cols::ADDR_M_0),
        packed(cols::ADDR_M_1),
        ts(SECOND_INPUT_AT),
    ));
    out.push(register_read(
        13,
        BusValue::linear(vec![term(1, cols::F_ADD), term(2, cols::F_SUB)]),
        BusValue::constant(0),
        ts(SECOND_INPUT_AT),
    ));
    out.push(register_read(
        10,
        packed(cols::ADDR_X_0),
        packed(cols::ADDR_X_1),
        ts(RESULT_AT),
    ));

    let address = |lo: usize, hi: usize, w: usize| [col_plus(lo, 8 * w as i64), packed(hi)];
    for w in 0..4 {
        let y = word_of_limbs(cols::Y, w);
        out.push(BusInteraction::sender(
            BusId::MemWordMsg,
            mu(),
            access_message(
                address(cols::ADDR_Y_0, cols::ADDR_Y_1, w),
                ts(CALL_AT),
                y.clone(),
                y,
            ),
        ));
    }
    for w in 0..4 {
        let m = word_of_limbs(cols::M, w);
        out.push(BusInteraction::sender(
            BusId::MemWordMsg,
            mu(),
            access_message(
                address(cols::ADDR_M_0, cols::ADDR_M_1, w),
                ts(SECOND_INPUT_AT),
                m.clone(),
                m,
            ),
        ));
    }
    for w in 0..4 {
        out.push(BusInteraction::sender(
            BusId::MemWordMsg,
            mu(),
            access_message(
                address(cols::ADDR_X_0, cols::ADDR_X_1, w),
                ts(RESULT_AT),
                word_of_limbs(cols::X, w),
                word_of_limbs(cols::D, w),
            ),
        ));
    }

    let mut halves: Vec<usize> = Vec::with_capacity(128);
    for start in [cols::X, cols::Y, cols::M, cols::D] {
        halves.extend(start..start + LIMBS);
    }
    halves.extend(cols::Q..cols::Q + Q_LIMBS);
    halves.extend(cols::LO..cols::LO + CARRIES);
    halves.extend(cols::SUB..cols::SUB + LIMBS);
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
    debug_assert_eq!(out.len(), 161);
    out
}

// =========================================================================
// Constraints
// =========================================================================

/// ARITH256's constraints (45, degree 3). Index map:
///   0         : IS_BIT(MU)
///   1, 2, 3   : IS_BIT(F_MUL), IS_BIT(F_ADD), IS_BIT(F_SUB)
///   4         : MU − F_MUL − F_ADD − F_SUB
///   5..37     : the identity at limb positions 0..32
///   37..44    : the `D < M` chain's carries 0..7, each a bit
///   44        : the chain's last carry − MU
///
/// `MU`'s bit rule (0) has no forgery it alone refuses: every message is
/// sent at `MU`, so a call counted once with a row at `MU = 2` needs a
/// second at `MU = −1`, which also needs a flag outside {0, 1} (their sum is
/// `MU`), moves every carry's offset `2^23·MU` out of the carries' range and
/// sets the chain's last carry to −1; those checks refuse it too.
#[derive(Clone, Copy)]
pub struct Arith256Constraints;

/// The first constraint of the identity.
pub const IDENTITY: usize = 5;
/// The first constraint of the `D < M` chain.
pub const BOUND: usize = IDENTITY + POSITIONS;

type Gl = GoldilocksField;
type Ext = GoldilocksExtension;

impl Arith256Constraints {
    /// The eight word carries of `M + SUB = D + 2^256`, as linear forms.
    fn bound_carries<B: ConstraintBuilder<Gl, Ext>>(b: &B) -> [B::Expr; 8] {
        let word = |start: usize, w: usize| {
            b.main(0, start + 2 * w) + b.main(0, start + 2 * w + 1) * b.const_base(1 << 16)
        };
        let mut prev = b.zero();
        std::array::from_fn(|w| {
            let c = (word(cols::M, w) + word(cols::SUB, w) + prev.clone() - word(cols::D, w))
                * b.const_base(INV_SHIFT_32);
            prev = c.clone();
            c
        })
    }
}

impl ConstraintSet<Gl, Ext> for Arith256Constraints {
    // F_MUL·X·Y.
    fn max_degree(&self) -> usize {
        3
    }

    fn eval<B: ConstraintBuilder<Gl, Ext>>(&self, b: &mut B) {
        Self::body(b, &|_| false);
    }
}

/// A test's mutant of the constraints: those at the listed indices emitted
/// as zero (taken out), every other one as it is.
#[cfg(test)]
pub(crate) struct Arith256Mutant(pub(crate) Vec<usize>);

#[cfg(test)]
impl ConstraintSet<Gl, Ext> for Arith256Mutant {
    fn max_degree(&self) -> usize {
        3
    }

    fn eval<B: ConstraintBuilder<Gl, Ext>>(&self, b: &mut B) {
        Arith256Constraints::body(b, &|i| self.0.contains(&i));
    }
}

impl Arith256Constraints {
    /// The constraints, those `skip` names emitted as zero (none in
    /// [`ConstraintSet::eval`]).
    fn body<B: ConstraintBuilder<Gl, Ext>>(b: &mut B, skip: &dyn Fn(usize) -> bool) {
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
        let e =
            main(b, cols::MU) - main(b, cols::F_MUL) - main(b, cols::F_ADD) - main(b, cols::F_SUB);
        emit(b, 4, e);

        let limbs = |b: &B, start: usize, n: usize| -> Vec<B::Expr> {
            (0..n).map(|k| main(b, start + k)).collect()
        };
        let x = limbs(b, cols::X, LIMBS);
        let y = limbs(b, cols::Y, LIMBS);
        let m = limbs(b, cols::M, LIMBS);
        let d = limbs(b, cols::D, LIMBS);
        let q = limbs(b, cols::Q, Q_LIMBS);
        let f_mul = main(b, cols::F_MUL);
        let f_add = main(b, cols::F_ADD);
        let f_sub = main(b, cols::F_SUB);
        let mu = main(b, cols::MU);
        let shift = b.const_base(1 << 16);
        let offset = b.const_base(CARRY_OFFSET as u64);
        let carry = |b: &B, k: usize| -> B::Expr {
            main(b, cols::LO + k) + shift.clone() * main(b, cols::HI + k)
                - offset.clone() * mu.clone()
        };
        let mut prev: Option<B::Expr> = None;
        for k in 0..POSITIONS {
            let xy = (k.saturating_sub(LIMBS - 1)..=k.min(LIMBS - 1))
                .map(|j| x[j].clone() * y[k - j].clone())
                .reduce(|s, t| s + t);
            let qm = (k.saturating_sub(LIMBS - 1)..=k.min(Q_LIMBS - 1))
                .map(|j| q[j].clone() * m[k - j].clone())
                .reduce(|s, t| s + t)
                .unwrap_or_else(|| b.zero());
            let mut s = match xy {
                Some(xy) => f_mul.clone() * xy,
                None => b.zero(),
            };
            if k < LIMBS {
                s = s
                    + (f_add.clone() + f_sub.clone()) * x[k].clone()
                    + (f_add.clone() - f_sub.clone()) * y[k].clone()
                    + f_sub.clone() * m[k].clone()
                    - d[k].clone();
            }
            s = s - qm;
            let c_k = (k < CARRIES).then(|| carry(b, k));
            let mut root = match &c_k {
                Some(c) => shift.clone() * c.clone() - s,
                None => b.zero() - s,
            };
            if let Some(p) = prev {
                root = root - p;
            }
            emit(b, IDENTITY + k, root);
            prev = c_k;
        }

        let c = Self::bound_carries(b);
        for (i, ci) in c.iter().take(7).enumerate() {
            let e = ci.clone() * (b.one() - ci.clone());
            emit(b, BOUND + i, e);
        }
        let e = c[7].clone() - main(b, cols::MU);
        emit(b, BOUND + 7, e);
    }
}

#[cfg(test)]
#[path = "arith256_tests.rs"]
pub(super) mod tests;
