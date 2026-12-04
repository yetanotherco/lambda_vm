//! The bn254 G1 multiplication call (`ECALL −17`, `executor::bn254`): the call
//! table BN254 (kind 8), one row a call, and the limb identities it shares
//! with its step table ECDAS_BN254 (kind 7, `tables::bn254_steps`).
//!
//! # What the call row proves
//!
//! For `R = [K]P` written at `x10`, with `P` read at `x11` and `K` at `x12`:
//! - the call: an `Ecall` receive at `T` with `−17`, the registers x11 at
//!   `T`, x12 and x13 (the constant 1, multiply) at `T + 1`, x10 at `T + 2`,
//!   `P`'s eight words read at `T`, `K`'s four at `T + 1`, `R`'s eight written
//!   at `T + 2`, every word two 32-bit halves of range-checked halfwords
//!   (aliasing is sound: every read precedes the write);
//! - `P` canonical and on the curve: `xP, yP < p` by borrow chains, and over
//!   the integers `xP² − U = Qx·p` and `yP² − xP·U − 3 = Qy·p` (`U` a bounded
//!   witness); the unit coefficient of `yP²` and `b = 3` exclude `(0, 0)`.
//!   bn254 has prime order `r` and cofactor one, so `P` has order `r`;
//! - `K = q·r + k` over the integers with `q ≤ 5` (three bits) and `k < r`
//!   built from 254 bit columns: `k = K mod r`, all 256 bits of `K` used;
//! - `xR, yR < p`: the result's one encoding;
//! - on [`BusId::BnBit`] it receives `(curve, T, i)` at multiplicity `kᵢ` and
//!   sends `(curve, T, h)` once, so `h` is a set bit and every other set bit
//!   needs a ticket a step of this call sends (each double whose round's bit
//!   is set); `k > 0` follows;
//! - on [`BusId::BnChain`] it sends the seed `(curve, T, P, P, h − 1, 0)` and
//!   receives the drain `(curve, T, R, P, −1, 0)`.
//!
//! A step at `(j, op)` receives `(curve, T, A, G, j, op)` and sends `(curve, T,
//! R, G, j + next − 1, next)` (`tables::bn254_steps`). The rank `2j + 1 − op`
//! falls by one or two a step, so the steps of `T` form one path from the seed
//! to the drain holding one double a round `h − 1 … 0`, each followed by an add
//! exactly when its round's bit is set: the drain's `R` is `[k]P`. Every step
//! is regular on such a path (`ecsm::bn254`): no step meets a degenerate
//! slope, which is why a step row needs no denominator test. `k = 1` is the
//! seed received as the drain, `R = P`, with no step.
//!
//! # The limb identities
//!
//! Values are 16 halfword limbs (`B = 2^16`). An identity `N = Q·p` over the
//! integers is proven at its 32 limb positions with one carry per two
//! positions: for `i = 0 … 15`,
//! `S_(2i) + 2^16·S_(2i+1) + C_(i−1) = 2^32·C_i` with `C_(−1) = C_15 = 0`,
//! where `S_k` is `N`'s terms at position `k` less `(Q·p)_k`. `Q` is 16
//! halfwords and a signed top halfword stored with `2^15·MU` added; each
//! carry is `LO + 2^16·HI − 2^23·MU` with `LO` a halfword and `HI` a byte.
//! With every limb a halfword, each `|S_k| < 2^39`, an honest carry is below
//! `2^23` and the identity's terms stay below `2^57` whatever carries the
//! checks admit: each is an integer equation, and the 16 telescope to `N =
//! Q·p` (`bn_carry_and_quotient_bounds_are_computed`).

// Limb arithmetic reads several arrays at one position.
#![allow(clippy::needless_range_loop)]

use stark::constraints::builder::{ConstraintBuilder, ConstraintSet};
use stark::lookup::{BusInteraction, BusValue, LinearTerm, Multiplicity};
use stark::trace::TraceTable;

use ecsm::bn254::U256;
use executor::bn254::{BN254_SYSCALL_NUMBER, Bn254Call, OP_MUL};

use super::bitwise::{BitwiseOperation, BitwiseOperationType};
use super::fp381::{col_plus, packed, register_read, term, word_of_limbs};
use super::gpack::{TraceForm, WidthHint, generate_main};
use super::types::{BusId, FE, GoldilocksExtension, GoldilocksField, VmTable};
use super::word_memory::{access_message, write_message};
use crate::constraints::templates::INV_SHIFT_32;

/// The call table's name, before its index is appended.
pub const NAME: &str = "BN254";

/// Halfword limbs of a 256-bit value.
pub const LIMBS: usize = 16;
/// Limb positions of an identity: products reach 30, `Q·p` 31.
pub const POSITIONS: usize = 32;
/// The identity's equations, one a pair of positions.
pub const PAIRS: usize = POSITIONS / 2;
/// The stored carries of an identity (`C_0 … C_14`; `C_15` is zero).
pub const CARRIES: usize = PAIRS - 1;
/// A quotient's halfwords: 16 below the signed top one.
pub const QUOTIENT_LIMBS: usize = LIMBS + 1;
/// What the quotient's top halfword holds above its signed value.
pub const QUOTIENT_TOP_OFFSET: i64 = 1 << 15;
/// What a carry holds above its signed value: `C + 2^23 = LO + 2^16·HI`.
pub const CARRY_OFFSET: i64 = 1 << 23;
/// The curve's id, first in every tuple of both buses (secp256k1's ECDAS
/// tuples lead with 0).
pub const CURVE_ID: u64 = 1;
/// The scalar bits the row holds: `k < r < 2^254`.
pub const K_BITS: usize = 254;

/// A 256-bit value's 16 limbs.
pub const fn limbs_of(v: &U256) -> [u64; LIMBS] {
    let mut out = [0u64; LIMBS];
    let mut i = 0;
    while i < LIMBS {
        out[i] = (v[i / 4] >> (16 * (i % 4))) & 0xFFFF;
        i += 1;
    }
    out
}

/// `p`'s limbs.
pub const P_LIMBS: [u64; LIMBS] = limbs_of(&ecsm::bn254::P);
/// `r`'s limbs.
pub const R_LIMBS: [u64; LIMBS] = limbs_of(&ecsm::bn254::R);

/// `p_0^(−1) mod 2^16`: the digit of `Q` a position needs.
const P0_INV: u64 = {
    let p0 = P_LIMBS[0];
    let mut inv = p0;
    let mut i = 0;
    while i < 5 {
        inv = inv.wrapping_mul(2u64.wrapping_sub(p0.wrapping_mul(inv))) & 0xFFFF;
        i += 1;
    }
    inv
};
const _: () = assert!((P_LIMBS[0] * P0_INV) & 0xFFFF == 1);

/// A value's limbs as integers.
pub(crate) fn limbs(v: &U256) -> [i64; LIMBS] {
    limbs_of(v).map(|l| l as i64)
}

/// `s += coef · Σ_j a_j·b_(k−j)` at every position `k`.
pub(crate) fn conv_into(s: &mut [i64; POSITIONS], coef: i64, a: &[i64; LIMBS], b: &[i64; LIMBS]) {
    for i in 0..LIMBS {
        for j in 0..LIMBS {
            s[i + j] += coef * a[i] * b[j];
        }
    }
}

/// `s += coef · a_k` at the first 16 positions.
pub(crate) fn linear_into(s: &mut [i64; POSITIONS], coef: i64, a: &[i64; LIMBS]) {
    for k in 0..LIMBS {
        s[k] += coef * a[k];
    }
}

/// `n − Q·p` at every position: an identity's terms `S_k`.
pub(crate) fn minus_qp(n: &[i64; POSITIONS], q: &[i64; QUOTIENT_LIMBS]) -> [i64; POSITIONS] {
    let mut s = *n;
    for j in 0..QUOTIENT_LIMBS {
        for i in 0..LIMBS {
            s[i + j] -= q[j] * P_LIMBS[i] as i64;
        }
    }
    s
}

/// The pair carries of terms `S`, `C_i = (S_(2i) + 2^16·S_(2i+1) + C_(i−1)) /
/// 2^32` (floored), and whether the chain is exact: every division exact and
/// the last pair, `S_30 + 2^16·S_31 + C_14`, zero.
pub(crate) fn pair_carries(s: &[i64; POSITIONS]) -> ([i64; CARRIES], bool) {
    let mut carries = [0i64; CARRIES];
    let mut prev = 0i128;
    let mut exact = true;
    for i in 0..PAIRS {
        let t = i128::from(s[2 * i]) + (i128::from(s[2 * i + 1]) << 16) + prev;
        if i == PAIRS - 1 {
            exact &= t == 0;
        } else {
            exact &= t.rem_euclid(1 << 32) == 0;
            prev = t.div_euclid(1 << 32);
            carries[i] = prev as i64;
        }
    }
    (carries, exact)
}

/// An identity's witness: `Q` (16 digits and a signed top one) and the pair
/// carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Solved {
    pub(crate) q: [i64; QUOTIENT_LIMBS],
    pub(crate) carries: [i64; CARRIES],
}

/// The witness of `N = Q·p` from `N`'s terms at each position, digit by
/// digit from the bottom (each `Q_k` is the one that clears position `k`
/// modulo `2^16`, the top one taken signed). Refuses an `N` that is not a
/// multiple of `p`, a quotient past its 17 digits, and a carry outside
/// `[−2^23, 2^23)`.
pub(crate) fn solve(n: &[i64; POSITIONS]) -> Result<Solved, &'static str> {
    let mut q = [0i64; QUOTIENT_LIMBS];
    let mut acc = 0i128;
    for k in 0..POSITIONS {
        let mut t = acc + i128::from(n[k]);
        for j in k.saturating_sub(LIMBS - 1)..k.min(QUOTIENT_LIMBS) {
            t -= i128::from(q[j]) * i128::from(P_LIMBS[k - j]);
        }
        if k < QUOTIENT_LIMBS {
            let mut d = ((t.rem_euclid(1 << 16) as u64 * P0_INV) & 0xFFFF) as i64;
            if k == QUOTIENT_LIMBS - 1 && d >= QUOTIENT_TOP_OFFSET {
                d -= 1 << 16;
            }
            q[k] = d;
            t -= i128::from(d) * i128::from(P_LIMBS[0]);
        }
        if t.rem_euclid(1 << 16) != 0 {
            return Err("the identity is not a multiple of p");
        }
        acc = t >> 16;
    }
    if acc != 0 {
        return Err("the quotient is past its 17 limbs");
    }
    let (carries, exact) = pair_carries(&minus_qp(n, &q));
    debug_assert!(exact);
    if carries
        .iter()
        .any(|&c| !(-CARRY_OFFSET..CARRY_OFFSET).contains(&c))
    {
        return Err("a carry is out of range");
    }
    Ok(Solved { q, carries })
}

/// A carry's `(LO, HI)`: `C + 2^23 = LO + 2^16·HI`, `LO` in `0..2^16`. A carry
/// outside `[−2^23, 2^23)` gives an `HI` outside `0..2^8`, which its check
/// refuses.
pub(crate) fn split_carry(c: i64) -> (i64, i64) {
    let v = c + CARRY_OFFSET;
    let lo = v.rem_euclid(1 << 16);
    (lo, (v - lo) >> 16)
}

pub(crate) fn fe(v: i64) -> FE {
    super::fp381::fe_from_i64(v)
}

/// `Q`'s stored halfwords: the top one offset by `2^15` (on an active row).
pub(crate) fn stored_quotient(q: &[i64; QUOTIENT_LIMBS], mu: i64) -> [i64; QUOTIENT_LIMBS] {
    let mut out = *q;
    out[QUOTIENT_LIMBS - 1] += QUOTIENT_TOP_OFFSET * mu;
    out
}

// =========================================================================
// The pair identities as constraints
// =========================================================================

/// `Σ_j a_j·b_(k−j)` at position `k`, `None` when no product lands there.
pub(crate) fn conv_expr<B: ConstraintBuilder<GoldilocksField, GoldilocksExtension>>(
    a: &[B::Expr],
    b: &[B::Expr],
    k: usize,
) -> Option<B::Expr> {
    (k.saturating_sub(LIMBS - 1)..=k.min(LIMBS - 1))
        .map(|j| a[j].clone() * b[k - j].clone())
        .reduce(|s, t| s + t)
}

/// `Σ_j a_j·a_(k−j)`, each cross product once and doubled.
pub(crate) fn square_expr<B: ConstraintBuilder<GoldilocksField, GoldilocksExtension>>(
    bld: &B,
    a: &[B::Expr],
    k: usize,
) -> Option<B::Expr> {
    let cross = (k.saturating_sub(LIMBS - 1)..=k.min(LIMBS - 1))
        .filter(|&j| j < k - j)
        .map(|j| a[j].clone() * a[k - j].clone())
        .reduce(|s, t| s + t)
        .map(|s| bld.const_base(2) * s);
    let middle =
        (k.is_multiple_of(2) && k / 2 < LIMBS).then(|| a[k / 2].clone() * a[k / 2].clone());
    match (cross, middle) {
        (Some(c), Some(m)) => Some(c + m),
        (c, m) => c.or(m),
    }
}

/// Emits an identity's 16 pair equations at indices `first..first + 16`:
/// `terms[k]` is `N`'s terms at position `k` (`None`: nothing there), the
/// quotient's columns start at `q`, the carries' `LO` at `lo` and `HI` at
/// `hi`. `emit(b, index, expr)` lets a test's mutant take one out.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_identity<B: ConstraintBuilder<GoldilocksField, GoldilocksExtension>>(
    b: &mut B,
    terms: Vec<Option<B::Expr>>,
    q: usize,
    lo: usize,
    hi: usize,
    mu: usize,
    first: usize,
    emit: &dyn Fn(&mut B, usize, B::Expr),
) {
    debug_assert_eq!(terms.len(), POSITIONS);
    let mu = b.main(0, mu);
    let mut qs: Vec<B::Expr> = (0..QUOTIENT_LIMBS).map(|j| b.main(0, q + j)).collect();
    qs[QUOTIENT_LIMBS - 1] =
        qs[QUOTIENT_LIMBS - 1].clone() - b.const_base(QUOTIENT_TOP_OFFSET as u64) * mu.clone();
    let shift16 = b.const_base(1 << 16);
    let shift32 = b.const_base(1 << 32);
    let offset = b.const_base(CARRY_OFFSET as u64);
    let s = |b: &B, k: usize| -> B::Expr {
        let qp = (k.saturating_sub(LIMBS - 1)..=k.min(QUOTIENT_LIMBS - 1))
            .map(|j| qs[j].clone() * b.const_base(P_LIMBS[k - j]))
            .reduce(|s, t| s + t)
            .unwrap_or_else(|| b.zero());
        match &terms[k] {
            Some(t) => t.clone() - qp,
            None => b.zero() - qp,
        }
    };
    let carry = |b: &B, i: usize| -> B::Expr {
        b.main(0, lo + i) + shift16.clone() * b.main(0, hi + i) - offset.clone() * mu.clone()
    };
    for i in 0..PAIRS {
        let mut e = s(b, 2 * i) + shift16.clone() * s(b, 2 * i + 1);
        if i > 0 {
            e = e + carry(b, i - 1);
        }
        if i < CARRIES {
            e = e - shift32.clone() * carry(b, i);
        }
        emit(b, first + i, e);
    }
}

// =========================================================================
// The call row
// =========================================================================

/// The call table's columns.
pub mod cols {
    pub const TIMESTAMP_0: usize = 0;
    pub const TIMESTAMP_1: usize = 1;
    /// The result's address (x10), low and high 32-bit words.
    pub const ADDR_R_0: usize = 2;
    pub const ADDR_R_1: usize = 3;
    /// The point's address (x11).
    pub const ADDR_P_0: usize = 4;
    pub const ADDR_P_1: usize = 5;
    /// The scalar's address (x12).
    pub const ADDR_K_0: usize = 6;
    pub const ADDR_K_1: usize = 7;
    /// 1 on a call's row, 0 on padding.
    pub const MU: usize = 8;
    /// The top set bit of `k`.
    pub const H: usize = 9;
    /// 16 halfwords each: the point, the result, the raw scalar, `U`.
    pub const PX: usize = 10;
    pub const PY: usize = 26;
    pub const RX: usize = 42;
    pub const RY: usize = 58;
    pub const K: usize = 74;
    pub const U: usize = 90;
    /// `k`'s 254 bits, least significant first.
    pub const KBITS: usize = 106;
    /// `q`'s three bits: `q = q₀ + 2q₁ + 4q₂`.
    pub const QBITS: usize = 360;
    /// The reduction's carries `c_1 … c_15`, bytes.
    pub const KC: usize = 363;
    /// The less-than witnesses, 16 halfwords each: `xP`, `yP`, `xR`, `yR`
    /// against `p`, `k` against `r` ([`super::LESS_THAN`]).
    pub const SUB: usize = 378;
    /// `xP² − U = Qx·p`: its quotient, carries' `LO` and `HI`.
    pub const QX: usize = 458;
    pub const QY: usize = 475;
    pub const CX_LO: usize = 492;
    pub const CX_HI: usize = 507;
    /// `yP² − xP·U − 3 = Qy·p`.
    pub const CY_LO: usize = 522;
    pub const CY_HI: usize = 537;
    pub const NUM_COLUMNS: usize = 552;
}

/// The less-than checks, in [`cols::SUB`]'s order: the value's first column
/// (`None`: `k`'s bits) and the modulus it stays below.
pub const LESS_THAN: [(Option<usize>, &U256); 5] = [
    (Some(cols::PX), &ecsm::bn254::P),
    (Some(cols::PY), &ecsm::bn254::P),
    (Some(cols::RX), &ecsm::bn254::P),
    (Some(cols::RY), &ecsm::bn254::P),
    (None, &ecsm::bn254::R),
];

/// The call table's constraint indices.
pub mod constraint {
    use super::{K_BITS, PAIRS};
    /// `MU·(1 − MU)`.
    pub const MU_BIT: usize = 0;
    /// `kᵢ·(1 − kᵢ)` at `K_BIT + i`.
    pub const K_BIT: usize = 1;
    /// `(Σ kᵢ)·(1 − MU)`: no bit ticket on padding.
    pub const K_PADDING: usize = K_BIT + K_BITS;
    /// `qᵢ·(1 − qᵢ)`.
    pub const Q_BIT: usize = K_PADDING + 1;
    /// `q₂·q₁`: no `q` of 6 or 7.
    pub const Q_BELOW_SIX: usize = Q_BIT + 3;
    /// `q·rᵢ + kᵢ + cᵢ − Kᵢ − 2^16·c_(i+1)` at `REDUCTION + i`.
    pub const REDUCTION: usize = Q_BELOW_SIX + 1;
    /// Less-than chain `c` word `w` at `LESS_THAN + 8c + w`.
    pub const LESS_THAN: usize = REDUCTION + 16;
    /// `xP² − U = Qx·p`, pair `i` at `CURVE_X + i`.
    pub const CURVE_X: usize = LESS_THAN + 40;
    /// `yP² − xP·U − 3 = Qy·p`.
    pub const CURVE_Y: usize = CURVE_X + PAIRS;
    pub const COUNT: usize = CURVE_Y + PAIRS;
}

const _: () = assert!(constraint::COUNT == 348);

/// The number of the call table's interactions ([`bus_interactions`]).
pub const NUM_INTERACTIONS: usize = 545;

/// One call: its timestamp, its three addresses, and the executor's operands
/// and result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bn254Operation {
    pub timestamp: u64,
    pub addr_r: u64,
    pub addr_p: u64,
    pub addr_k: u64,
    pub call: Bn254Call,
}

/// A call row's values as integers, before they are laid out: what the
/// constraints read. A test may put any entry out of its range.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CallRow {
    pub(crate) timestamp: u64,
    pub(crate) addr_r: u64,
    pub(crate) addr_p: u64,
    pub(crate) addr_k: u64,
    pub(crate) mu: i64,
    pub(crate) h: i64,
    pub(crate) px: [i64; LIMBS],
    pub(crate) py: [i64; LIMBS],
    pub(crate) rx: [i64; LIMBS],
    pub(crate) ry: [i64; LIMBS],
    pub(crate) k: [i64; LIMBS],
    pub(crate) u: [i64; LIMBS],
    pub(crate) kbits: [i64; K_BITS],
    pub(crate) qbits: [i64; 3],
    pub(crate) kc: [i64; CARRIES],
    pub(crate) sub: [[i64; LIMBS]; 5],
    /// The quotients' signed values (stored with the top offset).
    pub(crate) qx: [i64; QUOTIENT_LIMBS],
    pub(crate) qy: [i64; QUOTIENT_LIMBS],
    /// The carries' signed values (stored split, with the offset).
    pub(crate) cx: [i64; CARRIES],
    pub(crate) cy: [i64; CARRIES],
}

/// `SUB` of a less-than check: `v + 2^256 − m` modulo `2^256`, from limbs.
pub(crate) fn sub_limbs(v: &[i64; LIMBS], m: &U256) -> [i64; LIMBS] {
    let m = limbs(m);
    let mut out = [0i64; LIMBS];
    let mut borrow = 0i64;
    for i in 0..LIMBS {
        let d = v[i] - m[i] - borrow;
        borrow = i64::from(d < 0);
        out[i] = d + (borrow << 16);
    }
    out
}

impl CallRow {
    /// `k`'s limbs from the bit columns.
    pub(crate) fn k_reduced(&self) -> [i64; LIMBS] {
        std::array::from_fn(|i| {
            (0..16)
                .filter(|j| 16 * i + j < K_BITS)
                .map(|j| self.kbits[16 * i + j] << j)
                .sum()
        })
    }

    pub(crate) fn q(&self) -> i64 {
        self.qbits[0] + 2 * self.qbits[1] + 4 * self.qbits[2]
    }

    /// `xP² − U`'s terms before its quotient.
    pub(crate) fn curve_x_terms(&self) -> [i64; POSITIONS] {
        let mut n = [0i64; POSITIONS];
        conv_into(&mut n, 1, &self.px, &self.px);
        linear_into(&mut n, -1, &self.u);
        n
    }

    /// `yP² − xP·U − 3·MU`'s terms before its quotient.
    pub(crate) fn curve_y_terms(&self) -> [i64; POSITIONS] {
        let mut n = [0i64; POSITIONS];
        conv_into(&mut n, 1, &self.py, &self.py);
        conv_into(&mut n, -1, &self.px, &self.u);
        n[0] -= ecsm::bn254::CURVE_B as i64 * self.mu;
        n
    }

    /// The reduction's carries from `q`, `k` and `K`: `c_(i+1) = (q·rᵢ + kᵢ +
    /// cᵢ − Kᵢ) / 2^16`, and whether the chain is exact (each division and
    /// `c_16 = 0`).
    pub(crate) fn reduction_carries(&self) -> ([i64; CARRIES], bool) {
        let k = self.k_reduced();
        let q = self.q();
        let mut out = [0i64; CARRIES];
        let mut c = 0i64;
        let mut exact = true;
        for i in 0..LIMBS {
            let t = q * R_LIMBS[i] as i64 + k[i] + c - self.k[i];
            exact &= t.rem_euclid(1 << 16) == 0;
            c = t.div_euclid(1 << 16);
            if i < CARRIES {
                out[i] = c;
            }
        }
        exact &= c == 0;
        (out, exact)
    }

    /// The row of a call the executor takes, or why there is none (what the
    /// executor refuses). The result is the call's as given: the chain's
    /// drain binds it ([`super::bn254_steps::call_rows`] checks it against
    /// the ladder).
    pub(crate) fn honest(op: &Bn254Operation) -> Result<Self, String> {
        let call = &op.call;
        let (q, k) = ecsm::bn254::check_call(&call.p, &call.k).map_err(|e| e.to_string())?;
        let h = ecsm::bn254::top_bit(&k).expect("a nonzero residue") as i64;
        let u = ecsm::bn254::square_mod_p(&call.p.x);
        let mut row = CallRow {
            timestamp: op.timestamp,
            addr_r: op.addr_r,
            addr_p: op.addr_p,
            addr_k: op.addr_k,
            mu: 1,
            h,
            px: limbs(&call.p.x),
            py: limbs(&call.p.y),
            rx: limbs(&call.r.x),
            ry: limbs(&call.r.y),
            k: limbs(&call.k),
            u: limbs(&u),
            kbits: std::array::from_fn(|i| i64::from(ecsm::bn254::bit(&k, i))),
            qbits: [0, 1, 2].map(|i| i64::from((q >> i) & 1)),
            kc: [0; CARRIES],
            sub: [[0; LIMBS]; 5],
            qx: [0; QUOTIENT_LIMBS],
            qy: [0; QUOTIENT_LIMBS],
            cx: [0; CARRIES],
            cy: [0; CARRIES],
        };
        row.fill_witness()?;
        Ok(row)
    }

    /// Recomputes every witness the row's values determine: the reduction's
    /// carries, the less-than witnesses, both curve identities' quotients
    /// and carries. Refuses, by name, a value no witness exists for.
    pub(crate) fn fill_witness(&mut self) -> Result<(), String> {
        let (kc, exact) = self.reduction_carries();
        if !exact {
            return Err("K is not q·r + k".into());
        }
        self.kc = kc;
        let values = [self.px, self.py, self.rx, self.ry, self.k_reduced()];
        for (c, (v, (_, m))) in values.iter().zip(LESS_THAN).enumerate() {
            if !lt(v, m) {
                return Err(format!(
                    "less-than check {c}: the value is not below its modulus"
                ));
            }
            self.sub[c] = sub_limbs(v, m);
        }
        let x = solve(&self.curve_x_terms()).map_err(|e| format!("xP² − U: {e}"))?;
        let y = solve(&self.curve_y_terms()).map_err(|e| format!("yP² − xP·U − 3: {e}"))?;
        (self.qx, self.cx, self.qy, self.cy) = (x.q, x.carries, y.q, y.carries);
        Ok(())
    }

    /// Lays the row out at `row`.
    pub(crate) fn write(&self, table: &mut impl VmTable, row: usize) {
        table.set_dword_wl(row, cols::TIMESTAMP_0, self.timestamp);
        table.set_dword_wl(row, cols::ADDR_R_0, self.addr_r);
        table.set_dword_wl(row, cols::ADDR_P_0, self.addr_p);
        table.set_dword_wl(row, cols::ADDR_K_0, self.addr_k);
        table.set_fe(row, cols::MU, fe(self.mu));
        table.set_fe(row, cols::H, fe(self.h));
        let put = |table: &mut dyn FnMut(usize, i64), start: usize, v: &[i64]| {
            for (i, &x) in v.iter().enumerate() {
                table(start + i, x);
            }
        };
        let mut set = |c: usize, v: i64| table.set_fe(row, c, fe(v));
        put(&mut set, cols::PX, &self.px);
        put(&mut set, cols::PY, &self.py);
        put(&mut set, cols::RX, &self.rx);
        put(&mut set, cols::RY, &self.ry);
        put(&mut set, cols::K, &self.k);
        put(&mut set, cols::U, &self.u);
        put(&mut set, cols::KBITS, &self.kbits);
        put(&mut set, cols::QBITS, &self.qbits);
        put(&mut set, cols::KC, &self.kc);
        for c in 0..5 {
            put(&mut set, cols::SUB + LIMBS * c, &self.sub[c]);
        }
        put(&mut set, cols::QX, &stored_quotient(&self.qx, self.mu));
        put(&mut set, cols::QY, &stored_quotient(&self.qy, self.mu));
        for (carries, lo, hi) in [
            (&self.cx, cols::CX_LO, cols::CX_HI),
            (&self.cy, cols::CY_LO, cols::CY_HI),
        ] {
            for (i, &c) in carries.iter().enumerate() {
                let (l, h) = split_carry(c + CARRY_OFFSET * (self.mu - 1));
                set(lo + i, l);
                set(hi + i, h);
            }
        }
    }

    /// The halfword values the row range-checks, in [`bus_interactions`]'
    /// order, and the byte values it pairs.
    pub(crate) fn checked(&self) -> (Vec<i64>, Vec<i64>) {
        let mut halves = Vec::with_capacity(240);
        for v in [&self.px, &self.py, &self.rx, &self.ry, &self.k, &self.u] {
            halves.extend_from_slice(v);
        }
        for s in &self.sub {
            halves.extend_from_slice(s);
        }
        halves.extend(stored_quotient(&self.qx, self.mu));
        halves.extend(stored_quotient(&self.qy, self.mu));
        let split = |c: &[i64; CARRIES]| -> Vec<(i64, i64)> {
            c.iter()
                .map(|&c| split_carry(c + CARRY_OFFSET * (self.mu - 1)))
                .collect()
        };
        let (sx, sy) = (split(&self.cx), split(&self.cy));
        halves.extend(sx.iter().map(|&(l, _)| l));
        halves.extend(sy.iter().map(|&(l, _)| l));
        let mut bytes: Vec<i64> = self.kc.to_vec();
        bytes.push(self.h);
        bytes.extend(sx.iter().map(|&(_, h)| h));
        bytes.extend(sy.iter().map(|&(_, h)| h));
        (halves, bytes)
    }
}

/// `v < m` for a value's limbs.
fn lt(v: &[i64; LIMBS], m: &U256) -> bool {
    let m = limbs(m);
    for i in (0..LIMBS).rev() {
        if v[i] != m[i] {
            return v[i] < m[i];
        }
    }
    false
}

// =========================================================================
// Trace generation
// =========================================================================

/// The widths the call tables' traces needed so far in this process
/// (`tables::gpack`).
pub(crate) static WIDTHS: WidthHint = WidthHint::new();

/// The call table of `ops`, wide, padded to a power of two (at least four
/// rows). A call with no witness (one the executor refuses) is laid out with
/// its values and no witness, which its constraints refuse.
pub fn generate_bn254_trace(
    ops: &[Bn254Operation],
) -> TraceTable<GoldilocksField, GoldilocksExtension> {
    let rows: Vec<CallRow> = ops
        .iter()
        .map(|op| CallRow::honest(op).unwrap_or_else(|_| bare_row(op)))
        .collect();
    generate_call_rows(&rows, ops.len().next_power_of_two().max(4), TraceForm::Wide)
}

/// The values of a call with no witness: its operands and result.
fn bare_row(op: &Bn254Operation) -> CallRow {
    let call = &op.call;
    CallRow {
        timestamp: op.timestamp,
        addr_r: op.addr_r,
        addr_p: op.addr_p,
        addr_k: op.addr_k,
        mu: 1,
        h: 0,
        px: limbs(&call.p.x),
        py: limbs(&call.p.y),
        rx: limbs(&call.r.x),
        ry: limbs(&call.r.y),
        k: limbs(&call.k),
        u: [0; LIMBS],
        kbits: [0; K_BITS],
        qbits: [0; 3],
        kc: [0; CARRIES],
        sub: [[0; LIMBS]; 5],
        qx: [0; QUOTIENT_LIMBS],
        qy: [0; QUOTIENT_LIMBS],
        cx: [0; CARRIES],
        cy: [0; CARRIES],
    }
}

/// The call table of `ops` in `form`, `num_rows` rows, refusing a call its
/// row cannot hold, named by its row and timestamp.
pub fn try_generate_bn254_trace_as(
    ops: &[Bn254Operation],
    num_rows: usize,
    form: TraceForm,
) -> Result<TraceTable<GoldilocksField, GoldilocksExtension>, String> {
    if num_rows < ops.len() {
        return Err(format!(
            "{NAME}: {} calls do not fit {num_rows} rows",
            ops.len()
        ));
    }
    let rows = try_call_rows(ops)?;
    Ok(generate_call_rows(&rows, num_rows, form))
}

/// The rows of `ops`' calls, refusing, named by its row and timestamp, a
/// call whose result is not `[K]P` or that the executor refuses.
pub(crate) fn try_call_rows(ops: &[Bn254Operation]) -> Result<Vec<CallRow>, String> {
    ops.iter()
        .enumerate()
        .map(|(i, op)| {
            let refused =
                |why: String| format!("{NAME} call {i} (timestamp {}): {why}", op.timestamp);
            if ecsm::bn254::mul(&op.call.p, &op.call.k).ok() != Some(op.call.r) {
                return Err(refused("the result is not [K]P".into()));
            }
            CallRow::honest(op).map_err(refused)
        })
        .collect()
}

/// A table of `rows` then all-zero padding to `num_rows`.
pub(crate) fn generate_call_rows(
    rows: &[CallRow],
    num_rows: usize,
    form: TraceForm,
) -> TraceTable<GoldilocksField, GoldilocksExtension> {
    generate_main!(form, &WIDTHS, num_rows, cols::NUM_COLUMNS, |table| {
        for (r, row) in rows.iter().enumerate() {
            row.write(table, r);
        }
    })
}

/// The BITWISE lookups a call's row sends, in [`bus_interactions`]' order:
/// `IS_HALF` on every checked halfword, then the bytes in pairs.
pub fn bitwise_ops(op: &Bn254Operation) -> Result<Vec<BitwiseOperation>, String> {
    let row = CallRow::honest(op)?;
    Ok(row_bitwise_ops(&row))
}

pub(crate) fn row_bitwise_ops(row: &CallRow) -> Vec<BitwiseOperation> {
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

/// The call's word accesses, in timestamp order: `P`'s eight words read at
/// `T`, `K`'s four at `T + 1`, `R`'s eight written at `T + 2`.
pub fn word_accesses(op: &Bn254Operation) -> Vec<super::fp381::WordAccess> {
    let call = &op.call;
    let p = executor::bn254::words_of_point(&call.p);
    let r = executor::bn254::words_of_point(&call.r);
    let t = op.timestamp;
    let mut out = Vec::with_capacity(20);
    for (base, at, words, is_write) in [
        (op.addr_p, t, &p[..], false),
        (op.addr_k, t + 1, &call.k[..], false),
        (op.addr_r, t + 2, &r[..], true),
    ] {
        for (i, &word) in words.iter().enumerate() {
            out.push(super::fp381::WordAccess {
                address: base + 8 * i as u64,
                timestamp: at,
                word,
                is_write,
            });
        }
    }
    out
}

// =========================================================================
// Bus interactions
// =========================================================================

const CALL_AT: i64 = 0;
const SCALAR_AT: i64 = 1;
const RESULT_AT: i64 = 2;
const _: () = assert!(RESULT_AT < super::cpu::TIMESTAMP_STRIDE as i64);

/// The 64 halfwords of a point at `x` and `y` as chain values.
pub(crate) fn point_values(x: usize, y: usize) -> impl Iterator<Item = BusValue> {
    (x..x + LIMBS).chain(y..y + LIMBS).map(packed)
}

/// A chain tuple: `(curve, T, accumulator, base, round, op)`.
pub(crate) fn chain_tuple(
    ts: [usize; 2],
    acc: [usize; 2],
    base: [usize; 2],
    round: BusValue,
    op: BusValue,
) -> Vec<BusValue> {
    let mut v = Vec::with_capacity(3 + 4 * LIMBS + 2);
    v.push(BusValue::constant(CURVE_ID));
    v.push(packed(ts[0]));
    v.push(packed(ts[1]));
    v.extend(point_values(acc[0], acc[1]));
    v.extend(point_values(base[0], base[1]));
    v.push(round);
    v.push(op);
    v
}

/// A bit ticket: `(curve, T, i)`.
pub(crate) fn bit_tuple(ts: [usize; 2], i: BusValue) -> Vec<BusValue> {
    vec![
        BusValue::constant(CURVE_ID),
        packed(ts[0]),
        packed(ts[1]),
        i,
    ]
}

/// The call table's 545 interactions, at `MU` but for the bit receives (at
/// each bit's multiplicity): the `Ecall` receive, four register reads, the
/// word messages (`P`, `K`, `R`), the chain's seed and drain, the top bit's
/// ticket, the 254 bit receives, the `IS_HALF` checks and the byte pairs.
pub fn bus_interactions() -> Vec<BusInteraction> {
    let mu = || Multiplicity::Column(cols::MU);
    let ts = |k: i64| col_plus(cols::TIMESTAMP_0, k);
    let t = [cols::TIMESTAMP_0, cols::TIMESTAMP_1];
    let mut out = Vec::with_capacity(NUM_INTERACTIONS);

    out.push(BusInteraction::receiver(
        BusId::Ecall,
        mu(),
        vec![
            ts(CALL_AT),
            packed(cols::TIMESTAMP_1),
            BusValue::constant(BN254_SYSCALL_NUMBER & 0xFFFF_FFFF),
            BusValue::constant(BN254_SYSCALL_NUMBER >> 32),
        ],
    ));
    out.push(register_read(
        11,
        packed(cols::ADDR_P_0),
        packed(cols::ADDR_P_1),
        ts(CALL_AT),
    ));
    out.push(register_read(
        12,
        packed(cols::ADDR_K_0),
        packed(cols::ADDR_K_1),
        ts(SCALAR_AT),
    ));
    out.push(register_read(
        13,
        BusValue::constant(OP_MUL),
        BusValue::constant(0),
        ts(SCALAR_AT),
    ));
    out.push(register_read(
        10,
        packed(cols::ADDR_R_0),
        packed(cols::ADDR_R_1),
        ts(RESULT_AT),
    ));

    let address = |lo: usize, hi: usize, w: usize| [col_plus(lo, 8 * w as i64), packed(hi)];
    for (lo, hi, at, starts) in [
        (
            cols::ADDR_P_0,
            cols::ADDR_P_1,
            CALL_AT,
            [cols::PX, cols::PY].as_slice(),
        ),
        (
            cols::ADDR_K_0,
            cols::ADDR_K_1,
            SCALAR_AT,
            [cols::K].as_slice(),
        ),
    ] {
        for (s, &start) in starts.iter().enumerate() {
            for w in 0..4 {
                let word = word_of_limbs(start, w);
                out.push(BusInteraction::sender(
                    BusId::MemWordMsg,
                    mu(),
                    access_message(address(lo, hi, 4 * s + w), ts(at), word.clone(), word),
                ));
            }
        }
    }
    for (s, start) in [cols::RX, cols::RY].into_iter().enumerate() {
        for w in 0..4 {
            out.push(BusInteraction::sender(
                BusId::MemWordMsg,
                mu(),
                write_message(
                    address(cols::ADDR_R_0, cols::ADDR_R_1, 4 * s + w),
                    ts(RESULT_AT),
                    word_of_limbs(start, w),
                ),
            ));
        }
    }

    // The chain: the seed (P, P, h − 1, 0) and the drain (R, P, −1, 0).
    out.push(BusInteraction::sender(
        BusId::BnChain,
        mu(),
        chain_tuple(
            t,
            [cols::PX, cols::PY],
            [cols::PX, cols::PY],
            BusValue::linear(vec![term(1, cols::H), LinearTerm::Constant(-1)]),
            BusValue::constant(0),
        ),
    ));
    out.push(BusInteraction::receiver(
        BusId::BnChain,
        mu(),
        chain_tuple(
            t,
            [cols::RX, cols::RY],
            [cols::PX, cols::PY],
            BusValue::linear(vec![LinearTerm::Constant(-1)]),
            BusValue::constant(0),
        ),
    ));
    // The top bit's ticket, then every bit's receive at its own value.
    out.push(BusInteraction::sender(
        BusId::BnBit,
        mu(),
        bit_tuple(t, packed(cols::H)),
    ));
    for i in 0..K_BITS {
        out.push(BusInteraction::receiver(
            BusId::BnBit,
            Multiplicity::Column(cols::KBITS + i),
            bit_tuple(t, BusValue::constant(i as u64)),
        ));
    }

    // P, R, K, U are one run of halfword columns; SUB, QX, QY another; then
    // the carries' LO.
    let halves = (cols::PX..cols::KBITS)
        .chain(cols::SUB..cols::CX_LO)
        .chain(cols::CX_LO..cols::CX_HI)
        .chain(cols::CY_LO..cols::CY_HI);
    for c in halves {
        out.push(BusInteraction::sender(
            BusId::IsHalfword,
            mu(),
            vec![packed(c)],
        ));
    }
    let bytes: Vec<usize> = (cols::KC..cols::KC + CARRIES)
        .chain([cols::H])
        .chain(cols::CX_HI..cols::CX_HI + CARRIES)
        .chain(cols::CY_HI..cols::CY_HI + CARRIES)
        .collect();
    for pair in bytes.chunks(2) {
        let second = pair.get(1).map_or(BusValue::constant(0), |&c| packed(c));
        out.push(BusInteraction::sender(
            BusId::AreBytes,
            mu(),
            vec![packed(pair[0]), second],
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

/// The call table's constraints (348, [`constraint`]): every one degree 2
/// or less.
///
/// Guards implied by others, kept:
/// - [`constraint::Q_BELOW_SIX`]: `q ≥ 6` makes `q·r + k ≥ 6r > 2^256`,
///   which the reduction (its top carry zero, `K` in 16 halfwords) refuses;
/// - `h`'s byte check: an `h` of 254 or above leaves its own ticket with no
///   receive (the bits stop at 253);
/// - `R`'s halfword checks: the drain's tuple is matched only by a step's
///   send of its checked `R`, or, for `k = 1`, by the call's own seed of its
///   checked `P`.
///
/// The scalar bits' rules `kᵢ·(1 − kᵢ)` are not implied: a padding row
/// (`MU = 0`) receives its bit tickets at `kᵢ`, which the padding rule bounds
/// only in sum, so bits `1` and `−1` at two rounds move a ticket from one
/// round to the other (`bn_padding_row_cannot_move_a_ticket`).
///
/// `MU`'s bit rule is not implied: a row at `MU = −1` sends every lookup
/// negated, which could answer an out-of-range cell of another row. No
/// forgery the rule alone stops was found; `bn_mul_mu_is_a_bit` says what
/// was tried.
#[derive(Clone, Copy)]
pub struct Bn254Constraints;

impl ConstraintSet<Gl, Ext> for Bn254Constraints {
    fn max_degree(&self) -> usize {
        2
    }

    fn eval<B: ConstraintBuilder<Gl, Ext>>(&self, b: &mut B) {
        call_body(b, &|_| false, &CallConstants::REAL);
    }
}

/// The constants the call row's constraints read: the curve's `b`, the
/// modulus the scalar is reduced by, the modulus each less-than check stays
/// below, and whether the last borrow of a less-than check is `MU` (a test's
/// mutant changes one).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CallConstants {
    pub(crate) curve_b: u64,
    pub(crate) reduction: [u64; LIMBS],
    pub(crate) bounds: [[u64; LIMBS]; 5],
    pub(crate) last_borrow_is_mu: bool,
}

impl CallConstants {
    pub(crate) const REAL: CallConstants = CallConstants {
        curve_b: ecsm::bn254::CURVE_B,
        reduction: R_LIMBS,
        bounds: [P_LIMBS, P_LIMBS, P_LIMBS, P_LIMBS, R_LIMBS],
        last_borrow_is_mu: true,
    };
}

const _: () = {
    let mut c = 0;
    while c < 5 {
        let m = limbs_of(LESS_THAN[c].1);
        let mut i = 0;
        while i < LIMBS {
            assert!(m[i] == CallConstants::REAL.bounds[c][i]);
            i += 1;
        }
        c += 1;
    }
};

/// A test's mutant of the call table's constraints: those at the listed
/// indices emitted as zero, and the constants as given.
#[cfg(test)]
pub(crate) struct Bn254Mutant {
    pub(crate) skip: Vec<usize>,
    pub(crate) constants: CallConstants,
}

#[cfg(test)]
impl ConstraintSet<Gl, Ext> for Bn254Mutant {
    fn max_degree(&self) -> usize {
        2
    }

    fn eval<B: ConstraintBuilder<Gl, Ext>>(&self, b: &mut B) {
        call_body(b, &|i| self.skip.contains(&i), &self.constants);
    }
}

fn call_body<B: ConstraintBuilder<Gl, Ext>>(
    b: &mut B,
    skip: &dyn Fn(usize) -> bool,
    constants: &CallConstants,
) {
    use constraint as c;
    let emit = |b: &mut B, i: usize, e: B::Expr| {
        let e = if skip(i) { b.zero() } else { e };
        b.emit_base(i, e);
    };
    let main = |b: &B, col: usize| b.main(0, col);
    let bit = |b: &B, col: usize| {
        let x = main(b, col);
        x.clone() * (b.one() - x)
    };
    let mu = main(b, cols::MU);

    let e = bit(b, cols::MU);
    emit(b, c::MU_BIT, e);
    for i in 0..K_BITS {
        let e = bit(b, cols::KBITS + i);
        emit(b, c::K_BIT + i, e);
    }
    let sum = (0..K_BITS)
        .map(|i| main(b, cols::KBITS + i))
        .reduce(|s, t| s + t)
        .expect("bits");
    let e = sum * (b.one() - mu.clone());
    emit(b, c::K_PADDING, e);
    for i in 0..3 {
        let e = bit(b, cols::QBITS + i);
        emit(b, c::Q_BIT + i, e);
    }
    let e = main(b, cols::QBITS + 2) * main(b, cols::QBITS + 1);
    emit(b, c::Q_BELOW_SIX, e);

    // K = q·r + k, limb by limb with the byte carries c_1 … c_15.
    let q = main(b, cols::QBITS)
        + b.const_base(2) * main(b, cols::QBITS + 1)
        + b.const_base(4) * main(b, cols::QBITS + 2);
    let k_limb = |b: &B, i: usize| -> B::Expr {
        (0..16)
            .filter(|j| 16 * i + j < K_BITS)
            .map(|j| b.const_base(1 << j) * main(b, cols::KBITS + 16 * i + j))
            .reduce(|s, t| s + t)
            .expect("bits")
    };
    let shift16 = b.const_base(1 << 16);
    for i in 0..LIMBS {
        let mut e =
            q.clone() * b.const_base(constants.reduction[i]) + k_limb(b, i) - main(b, cols::K + i);
        if i > 0 {
            e = e + main(b, cols::KC + i - 1);
        }
        if i < CARRIES {
            e = e - shift16.clone() * main(b, cols::KC + i);
        }
        emit(b, c::REDUCTION + i, e);
    }

    // Each value below its modulus: m·MU + SUB = v + 2^256·MU, by 32-bit words
    // with bit carries, the last one MU.
    for (chain, &(value, _)) in LESS_THAN.iter().enumerate() {
        let m = constants.bounds[chain];
        let sub = cols::SUB + LIMBS * chain;
        let word = |b: &B, w: usize| -> B::Expr {
            match value {
                Some(start) => {
                    main(b, start + 2 * w) + shift16.clone() * main(b, start + 2 * w + 1)
                }
                None => (0..32)
                    .filter(|j| 32 * w + j < K_BITS)
                    .map(|j| b.const_base(1 << j) * main(b, cols::KBITS + 32 * w + j))
                    .reduce(|s, t| s + t)
                    .expect("bits"),
            }
        };
        let mut prev = b.zero();
        for w in 0..LIMBS / 2 {
            let m_w = m[2 * w] | (m[2 * w + 1] << 16);
            let carry = (b.const_base(m_w) * mu.clone()
                + main(b, sub + 2 * w)
                + shift16.clone() * main(b, sub + 2 * w + 1)
                + prev.clone()
                - word(b, w))
                * b.const_base(INV_SHIFT_32);
            let e = if w + 1 < LIMBS / 2 || !constants.last_borrow_is_mu {
                carry.clone() * (b.one() - carry.clone())
            } else {
                carry.clone() - mu.clone()
            };
            emit(b, c::LESS_THAN + 8 * chain + w, e);
            prev = carry;
        }
    }

    // The curve: xP² − U = Qx·p and yP² − xP·U − b·MU = Qy·p.
    let limbs =
        |b: &B, start: usize| -> Vec<B::Expr> { (0..LIMBS).map(|k| main(b, start + k)).collect() };
    let (px, py, u) = (limbs(b, cols::PX), limbs(b, cols::PY), limbs(b, cols::U));
    let at = |a: &[B::Expr], k: usize| (k < LIMBS).then(|| a[k].clone());
    let x_terms: Vec<Option<B::Expr>> = (0..POSITIONS)
        .map(|k| match (square_expr(b, &px, k), at(&u, k)) {
            (Some(s), Some(u)) => Some(s - u),
            (s, None) => s,
            (None, Some(u)) => Some(b.zero() - u),
        })
        .collect();
    emit_identity(
        b,
        x_terms,
        cols::QX,
        cols::CX_LO,
        cols::CX_HI,
        cols::MU,
        c::CURVE_X,
        &emit,
    );
    let y_terms: Vec<Option<B::Expr>> = (0..POSITIONS)
        .map(|k| {
            let t = match (square_expr(b, &py, k), conv_expr::<B>(&px, &u, k)) {
                (Some(s), Some(x)) => Some(s - x),
                (s, None) => s,
                (None, Some(x)) => Some(b.zero() - x),
            };
            if k == 0 {
                let constant = b.const_base(constants.curve_b) * mu.clone();
                Some(t.map_or_else(|| b.zero() - constant.clone(), |t| t - constant.clone()))
            } else {
                t
            }
        })
        .collect();
    emit_identity(
        b,
        y_terms,
        cols::QY,
        cols::CY_LO,
        cols::CY_HI,
        cols::MU,
        c::CURVE_Y,
        &emit,
    );
}

#[cfg(test)]
#[path = "bn254_tests.rs"]
pub(super) mod tests;
