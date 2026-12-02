//! ARITH256_DIV: one 512-by-256-bit division a row, the call of
//! [`executor::arith::run_div_call`] (`ECALL −15`), under the word memory
//! format.
//!
//! A row proves, for 256-bit `N_hi`, `N_lo`, `M` read from memory and `Q`, `D`
//! written over `N_hi` and `N_lo`:
//!
//! ```text
//!   N_hi·2^256 + N_lo = Q·M + D,   D < M
//! ```
//!
//! over the integers. `Q` is 16 checked limbs (`Q < 2^256`); with `D < M` the
//! pair is the division theorem's one quotient and remainder, so a row exists
//! only when `N_hi < M` (the executor refuses the rest) and `M = 0` admits
//! none. With `N_hi = 0` it is the EVM's DIV and MOD in one call.
//!
//! ## Columns (167)
//!
//! The timestamp, the three addresses, `MU`; `N_hi`, `N_lo`, `M`, `Q`, `D` as 16
//! limbs of 16 bits each; the 31 carries (`LO` 16-bit, `HI` a byte);
//! `SUB = D + 2^256 − M`'s 16 limbs.
//!
//! ## Checks
//!
//! ARITH256's (`super::arith256`): the identity at 32 limb positions,
//! `S_k = N_lo_k + N_hi_{k−16} − Σ_j Q_j·M_{k−j} − D_k`, with the carry
//! `LO_k + 2^16·HI_k − 2^23·MU` and `C_31 = 0`; `D < M` by the overflow chain
//! `M + SUB = D + 2^256` (seven carry bits, the last carry `MU`).
//!
//! ## Memory
//!
//! Registers: `x12` (M's address) at `T + 1`, `x10` (N_hi's) and `x11` (N_lo's)
//! at `T + 2`. Words: `M`'s four read at `T + 1`, each of `N_hi`'s one access at
//! `T + 2` (old `N_hi`, new `Q`), each of `N_lo`'s one access at `T + 2` (old
//! `N_lo`, new `D`): twelve word messages, every limb checked. `N_hi` and `N_lo`
//! must not overlap (the executor refuses it); `M` may alias either.

use stark::constraints::builder::{ConstraintBuilder, ConstraintSet};
use stark::lookup::{BusInteraction, BusValue, Multiplicity};
use stark::trace::TraceTable;

use executor::arith::{ARITH256_DIV_SYSCALL_NUMBER, DivCall};

use super::arith256::{
    CARRY_OFFSET, LIMBS, col_plus, fe_from_i64, limbs16, packed, register_read_in, split_carry,
    sub_limbs, word_of_limbs,
};
use super::bitwise::{BitwiseOperation, BitwiseOperationType};
use super::gpack::{TraceForm, WidthHint, generate_main};
use super::types::{BusId, FE, GoldilocksExtension, GoldilocksField, VmTable};
use super::word_memory::access_message;
use crate::constraints::templates::INV_SHIFT_32;

/// The name the AIR set gives an ARITH256_DIV table: `ARITH256_DIV[i]`.
pub const NAME: &str = "ARITH256_DIV";

/// Limb positions the identity spans: `N_hi` reaches position 31.
pub const POSITIONS: usize = 2 * LIMBS;
/// Carries the identity holds (`C_31` is zero).
pub const CARRIES: usize = POSITIONS - 1;

/// Column indices.
pub mod cols {
    use super::{CARRIES, LIMBS};

    pub const TIMESTAMP_0: usize = 0;
    pub const TIMESTAMP_1: usize = 1;
    /// `N_hi`'s address (`x10`); `Q` is written there.
    pub const ADDR_H_0: usize = 2;
    pub const ADDR_H_1: usize = 3;
    /// `N_lo`'s address (`x11`); `D` is written there.
    pub const ADDR_L_0: usize = 4;
    pub const ADDR_L_1: usize = 5;
    /// `M`'s address (`x12`).
    pub const ADDR_M_0: usize = 6;
    pub const ADDR_M_1: usize = 7;
    /// 1 on a call's row, 0 on padding.
    pub const MU: usize = 8;
    /// 16-bit limbs, least significant first.
    pub const NH: usize = 9;
    pub const NL: usize = NH + LIMBS;
    pub const M: usize = NL + LIMBS;
    pub const Q: usize = M + LIMBS;
    pub const D: usize = Q + LIMBS;
    /// The carries' low 16 bits (31).
    pub const LO: usize = D + LIMBS;
    /// The carries' high bytes (31).
    pub const HI: usize = LO + CARRIES;
    /// `D + 2^256 − M`'s 16 limbs.
    pub const SUB: usize = HI + CARRIES;

    pub const NUM_COLUMNS: usize = SUB + LIMBS;
}

const _: () = assert!(cols::NUM_COLUMNS == 167);

/// How many constraints [`Arith256DivConstraints`] emits: `MU` a bit, one
/// identity a limb position, eight for the `D < M` chain.
pub const NUM_CONSTRAINTS: usize = 1 + POSITIONS + 8;
/// The first constraint of the identity.
pub const IDENTITY: usize = 1;
/// The first constraint of the `D < M` chain.
pub const BOUND: usize = IDENTITY + POSITIONS;

/// One ARITH256_DIV call: its timestamp, its three addresses, the executor's
/// operands and answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Arith256DivOperation {
    pub timestamp: u64,
    pub addr_hi: u64,
    pub addr_lo: u64,
    pub addr_m: u64,
    pub call: DivCall,
}

/// A row's values as integers (a test may put any out of its range).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DivLimbs {
    pub(crate) nh: [i64; LIMBS],
    pub(crate) nl: [i64; LIMBS],
    pub(crate) m: [i64; LIMBS],
    pub(crate) q: [i64; LIMBS],
    pub(crate) d: [i64; LIMBS],
}

impl DivLimbs {
    pub(crate) fn of(op: &Arith256DivOperation) -> Self {
        let l = |v: &[u64; 4]| limbs16(v).map(i64::from);
        let c = &op.call;
        Self {
            nh: l(&c.hi),
            nl: l(&c.lo),
            m: l(&c.m),
            q: l(&c.q),
            d: l(&c.d),
        }
    }

    /// `S_k` at each limb position, over the integers.
    pub(crate) fn terms(&self) -> [i64; POSITIONS] {
        std::array::from_fn(|k| {
            let qm: i64 = (k.saturating_sub(LIMBS - 1)..=k.min(LIMBS - 1))
                .map(|j| self.q[j] * self.m[k - j])
                .sum();
            let n = if k < LIMBS {
                self.nl[k] - self.d[k]
            } else {
                self.nh[k - LIMBS]
            };
            n - qm
        })
    }

    /// The carry chain and whether it is exact.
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

/// `a < b` for little-endian limbs.
fn lt(a: &[u64; 4], b: &[u64; 4]) -> bool {
    a.iter()
        .rev()
        .zip(b.iter().rev())
        .find(|(x, y)| x != y)
        .is_some_and(|(x, y)| x < y)
}

/// Why `op`'s row cannot be laid out, if it cannot.
pub(crate) fn row_problem(op: &Arith256DivOperation) -> Option<String> {
    if !lt(&op.call.d, &op.call.m) {
        return Some("D ≥ M".into());
    }
    let (carries, exact) = DivLimbs::of(op).carries();
    if !exact {
        return Some("N_hi·2^256 + N_lo = Q·M + D does not hold".into());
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
pub fn generate_arith256_div_trace(
    ops: &[Arith256DivOperation],
) -> TraceTable<GoldilocksField, GoldilocksExtension> {
    generate_rows(ops, ops.len().next_power_of_two().max(4), TraceForm::Wide)
}

/// The table of `ops` in `form`, `num_rows` rows, refusing an op its row
/// cannot hold, named by its row and timestamp.
pub fn try_generate_arith256_div_trace_as(
    ops: &[Arith256DivOperation],
    num_rows: usize,
    form: TraceForm,
) -> Result<TraceTable<GoldilocksField, GoldilocksExtension>, String> {
    if num_rows < ops.len() {
        return Err(format!(
            "ARITH256_DIV: {} calls do not fit {num_rows} rows",
            ops.len()
        ));
    }
    if let Some((row, op, why)) = ops
        .iter()
        .enumerate()
        .find_map(|(i, op)| row_problem(op).map(|w| (i, op, w)))
    {
        return Err(format!(
            "ARITH256_DIV call {row} (timestamp {}): {why}",
            op.timestamp
        ));
    }
    Ok(generate_rows(ops, num_rows, form))
}

fn generate_rows(
    ops: &[Arith256DivOperation],
    num_rows: usize,
    form: TraceForm,
) -> TraceTable<GoldilocksField, GoldilocksExtension> {
    generate_main!(form, &WIDTHS, num_rows, cols::NUM_COLUMNS, |table| {
        for (row, op) in ops.iter().enumerate() {
            write_row(table, row, op);
        }
    })
}

fn write_row(table: &mut impl VmTable, row: usize, op: &Arith256DivOperation) {
    let c = &op.call;
    table.set_dword_wl(row, cols::TIMESTAMP_0, op.timestamp);
    table.set_dword_wl(row, cols::ADDR_H_0, op.addr_hi);
    table.set_dword_wl(row, cols::ADDR_L_0, op.addr_lo);
    table.set_dword_wl(row, cols::ADDR_M_0, op.addr_m);
    table.set_fe(row, cols::MU, FE::one());
    for (start, v) in [
        (cols::NH, &c.hi),
        (cols::NL, &c.lo),
        (cols::M, &c.m),
        (cols::Q, &c.q),
        (cols::D, &c.d),
    ] {
        table.set_halves(row, start, &limbs16(v));
    }
    let (carries, _) = DivLimbs::of(op).carries();
    for (k, &carry) in carries.iter().enumerate() {
        let (lo, hi) = split_carry(carry);
        table.set_u64(row, cols::LO + k, lo);
        table.set_fe(row, cols::HI + k, fe_from_i64(hi));
    }
    table.set_halves(row, cols::SUB, &sub_limbs(&c.d, &c.m));
}

/// The BITWISE lookups `op`'s row sends, in [`bus_interactions`]' order.
pub fn bitwise_ops(op: &Arith256DivOperation) -> Vec<BitwiseOperation> {
    let c = &op.call;
    let half =
        |v: u16| BitwiseOperation::halfword(BitwiseOperationType::IsHalf, v as u8, (v >> 8) as u8);
    let (carries, _) = DivLimbs::of(op).carries();
    let split: [(u64, i64); CARRIES] = carries.map(split_carry);
    let mut out = Vec::with_capacity(5 * LIMBS + CARRIES + LIMBS + CARRIES.div_ceil(2));
    for v in [&c.hi, &c.lo, &c.m, &c.q, &c.d] {
        out.extend(limbs16(v).map(half));
    }
    out.extend(split.iter().map(|&(lo, _)| half(lo as u16)));
    out.extend(sub_limbs(&c.d, &c.m).map(half));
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

/// The call's twelve word accesses in timestamp order, `(address,
/// timestamp, old, new)`: `M`'s at `T + 1`, `N_hi`'s (to `Q`) and `N_lo`'s (to
/// `D`) at `T + 2`.
pub fn word_accesses(op: &Arith256DivOperation) -> [(u64, u64, u64, u64); 12] {
    let c = &op.call;
    let t = op.timestamp;
    std::array::from_fn(|i| {
        let w = i % 4;
        let at = 8 * w as u64;
        match i / 4 {
            0 => (op.addr_m + at, t + 1, c.m[w], c.m[w]),
            1 => (op.addr_hi + at, t + 2, c.hi[w], c.q[w]),
            _ => (op.addr_lo + at, t + 2, c.lo[w], c.d[w]),
        }
    })
}

// =========================================================================
// Bus interactions
// =========================================================================

const CALL_AT: i64 = 0;
const MODULUS_AT: i64 = 1;
const RESULT_AT: i64 = 2;
const _: () = assert!(
    CALL_AT == 0
        && CALL_AT < MODULUS_AT
        && MODULUS_AT < RESULT_AT
        && RESULT_AT < super::cpu::TIMESTAMP_STRIDE as i64
);

/// ARITH256_DIV's interactions (159): the `Ecall` receive, three register
/// reads, twelve word messages, 127 `IS_HALF` checks, 16 `ARE_BYTES` pairs;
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
    let mut out = Vec::with_capacity(159);
    out.push(BusInteraction::receiver(
        BusId::Ecall,
        mu(),
        vec![
            ts(CALL_AT),
            packed(cols::TIMESTAMP_1),
            BusValue::constant(ARITH256_DIV_SYSCALL_NUMBER & 0xFFFF_FFFF),
            BusValue::constant(ARITH256_DIV_SYSCALL_NUMBER >> 32),
        ],
    ));
    out.push(read(12, cols::ADDR_M_0, cols::ADDR_M_1, MODULUS_AT));
    out.push(read(10, cols::ADDR_H_0, cols::ADDR_H_1, RESULT_AT));
    out.push(read(11, cols::ADDR_L_0, cols::ADDR_L_1, RESULT_AT));

    let address = |lo: usize, hi: usize, w: usize| [col_plus(lo, 8 * w as i64), packed(hi)];
    for (lo, hi, at, old, new) in [
        (cols::ADDR_M_0, cols::ADDR_M_1, MODULUS_AT, cols::M, cols::M),
        (cols::ADDR_H_0, cols::ADDR_H_1, RESULT_AT, cols::NH, cols::Q),
        (cols::ADDR_L_0, cols::ADDR_L_1, RESULT_AT, cols::NL, cols::D),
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
    for start in [cols::NH, cols::NL, cols::M, cols::Q, cols::D] {
        halves.extend(start..start + LIMBS);
    }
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
    debug_assert_eq!(out.len(), 159);
    out
}

// =========================================================================
// Constraints
// =========================================================================

type Gl = GoldilocksField;
type Ext = GoldilocksExtension;

/// ARITH256_DIV's constraints (41, degree 2): `MU` a bit (0), the identity at
/// limb positions 0..32 (1..33), the `D < M` chain's seven carry bits
/// (33..40) and its last carry less `MU` (40). `MU`'s bit rule is the
/// table's only flag rule and is kept as load-bearing: no forgery it alone
/// refuses is known (a call counted once with a row at `MU = 2` needs a
/// second at `MU = −1`, whose carries' offset `2^23·MU` and the chain's last
/// carry (−1) the range checks and the chain's bit rules refuse as well), but
/// that argument reads the `MU = −1` row alone, and once weights may be
/// negative another row can cancel its lookups, so redundancy is not shown.
#[derive(Clone, Copy)]
pub struct Arith256DivConstraints;

impl ConstraintSet<Gl, Ext> for Arith256DivConstraints {
    fn eval<B: ConstraintBuilder<Gl, Ext>>(&self, b: &mut B) {
        Self::body(b, &|_| false);
    }
}

/// A test's mutant: the constraints at the listed indices emitted as zero.
#[cfg(test)]
pub(crate) struct Arith256DivMutant(pub(crate) Vec<usize>);

#[cfg(test)]
impl ConstraintSet<Gl, Ext> for Arith256DivMutant {
    fn eval<B: ConstraintBuilder<Gl, Ext>>(&self, b: &mut B) {
        Arith256DivConstraints::body(b, &|i| self.0.contains(&i));
    }
}

impl Arith256DivConstraints {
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
        let nh = limbs(b, cols::NH);
        let nl = limbs(b, cols::NL);
        let m = limbs(b, cols::M);
        let q = limbs(b, cols::Q);
        let d = limbs(b, cols::D);
        let shift = b.const_base(1 << 16);
        let offset = b.const_base(CARRY_OFFSET as u64);
        let carry = |b: &B, k: usize| -> B::Expr {
            main(b, cols::LO + k) + shift.clone() * main(b, cols::HI + k)
                - offset.clone() * mu.clone()
        };
        let mut prev: Option<B::Expr> = None;
        for k in 0..POSITIONS {
            let qm = (k.saturating_sub(LIMBS - 1)..=k.min(LIMBS - 1))
                .map(|j| q[j].clone() * m[k - j].clone())
                .reduce(|s, t| s + t)
                .unwrap_or_else(|| b.zero());
            let n = if k < LIMBS {
                nl[k].clone() - d[k].clone()
            } else {
                nh[k - LIMBS].clone()
            };
            let s = n - qm;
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

        // M + SUB = D + 2^256: eight word carries, seven bits, the last MU.
        let word = |b: &B, start: usize, w: usize| {
            main(b, start + 2 * w) + main(b, start + 2 * w + 1) * b.const_base(1 << 16)
        };
        let mut prev = b.zero();
        for w in 0..8 {
            let c = (word(b, cols::M, w) + word(b, cols::SUB, w) + prev.clone()
                - word(b, cols::D, w))
                * b.const_base(INV_SHIFT_32);
            let e = if w < 7 {
                c.clone() * (b.one() - c.clone())
            } else {
                c.clone() - mu.clone()
            };
            emit(b, BOUND + w, e);
            prev = c;
        }
    }
}

#[cfg(test)]
#[path = "arith256_div_tests.rs"]
pub(super) mod tests;
