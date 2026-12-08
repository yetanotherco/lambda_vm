//! ECDSA public-key recovery in one call: the reference the executor runs and the
//! witness the ECREC chip proves.
//!
//! The call takes a signature `(r, s)`, a message hash `z` (all 32-byte big-endian,
//! as Ethereum carries them) and the parity of `R`'s `y`, and returns the public key
//! `Q = r⁻¹·(s·R − z·G) = u1·G + u2·R` with `u1 = −z·r⁻¹`, `u2 = s·r⁻¹ (mod N)`, or
//! answers that no key exists, or *bails*: it reports that it computed nothing and
//! the guest recovers the key in software. A bail is always sound (the guest's
//! software path decides), so the chip only has to prove the answers it gives: a
//! key (status 0) or "no key" (status 2), in two cases:
//!
//! - `r` is not the x-coordinate of a curve point: the row proves that
//!   `−(r³ + 7)` is a square, which it is exactly when `r³ + 7` is not (p is 3
//!   mod 4, so −1 is not a square, and `r³ + 7` is never 0: the group has odd
//!   order);
//! - `u1·G = −u2·R`: the key is the point at infinity.
//!
//! The honest executor bails (status 1) exactly when `r` or `s` is not in
//! `[1, N)`.
//!
//! The chip proves the key as two scalar multiplications through the ECSM machinery's
//! `Ecdas` chains (`A = u1·G` keyed at the call's timestamp `T`, `B = u2·R` at
//! `T + 1`) and one ECDAS row at `T + 2` that finishes `Q = A + B`, plus the scalar
//! arithmetic mod `N` that turns `(r, s, z)` into `(u1, u2)` and the decompression
//! of `R`. The finishing row is a chord when `xA ≠ xB` and a doubling of `A` when
//! `A = B`. When `u1 = 0` (`z ≡ 0 mod N`) there is no first chain and no finishing
//! row: the key is `B`.

use k256::elliptic_curve::PrimeField;
use k256::elliptic_curve::ops::{LinearCombination, Reduce};
use k256::elliptic_curve::point::DecompressPoint;
use k256::elliptic_curve::sec1::ToEncodedPoint;
use num_bigint::{BigInt, BigUint};

use crate::curve::{AffinePoint, StepPts, msb_position};
use crate::witness::{
    build_step, carries_x2, carries_yg, ext64, limb_carries, mul_acc, shifted_quotient, sub64,
    to_le_33, witness_for_point, witness_for_point_in,
};
use crate::{B, EcdasStep, P_BYTES, R_BYTES, n, p, to_le_32};

/// Status the call writes when it computed the key.
pub const ECREC_STATUS_KEY: u8 = 0;
/// Status the call writes when it bailed (the key bytes are zero).
pub const ECREC_STATUS_BAIL: u8 = 1;
/// Status the call writes when no key exists (the key bytes are zero): `r` is
/// no curve point's x, or `u1·G = −u2·R`. Proven, as the key is.
pub const ECREC_STATUS_NO_KEY: u8 = 2;

/// The values one non-bailing recovery uses.
struct Recovered {
    /// `r⁻¹ mod N`
    w: BigUint,
    /// `u1 = −z·w mod N`, in `[0, N)`
    u1: BigUint,
    /// `u2 = s·w mod N`, in `[1, N)`
    u2: BigUint,
    /// `R = (r, y)` with the requested parity
    r_point: AffinePoint,
    /// `u1·G`, or `None` when `u1 = 0` (no first chain; the key is `B`)
    a: Option<AffinePoint>,
    /// `A = B`: the key is `A`'s double (the finishing row doubles)
    dbl: bool,
    /// `u2·R`
    b: AffinePoint,
    /// `A + B`, or `None` when `A = −B` (the point at infinity: no key)
    q: Option<AffinePoint>,
}

/// What a call answers, before its witness is built.
enum Answer {
    /// The key (`rec.q` is `Some`), or no key because `A = −B` (`rec.q` is
    /// `None`): both chains run.
    Chains(Box<Recovered>),
    /// No key: `r` is no curve point's x, so there is no `R`.
    NotAnX,
    /// Nothing computed: `r` or `s` is not in `[1, N)`.
    Bail,
}

fn affine(p: &k256::AffinePoint) -> Option<AffinePoint> {
    let ep = p.to_encoded_point(false);
    Some(AffinePoint {
        x: BigUint::from_bytes_be(ep.x()?),
        y: BigUint::from_bytes_be(ep.y()?),
    })
}

fn scalar_big(s: &k256::Scalar) -> BigUint {
    BigUint::from_bytes_be(&s.to_bytes())
}

/// The call's checked inputs: `r` and `s` in `[1, N)`, and `R` the curve point
/// with x = r and the requested parity; or the answer that needs no chain.
fn inputs(
    sig_be: &[u8; 64],
    parity: u8,
) -> Result<(k256::Scalar, k256::Scalar, k256::AffinePoint), Answer> {
    let mut r_be = [0u8; 32];
    let mut s_be = [0u8; 32];
    r_be.copy_from_slice(&sig_be[..32]);
    s_be.copy_from_slice(&sig_be[32..]);
    let scalar = |be: [u8; 32]| {
        Option::<k256::Scalar>::from(k256::Scalar::from_repr(be.into()))
            .filter(|v| !bool::from(v.is_zero()))
    };
    let (Some(r), Some(s)) = (scalar(r_be), scalar(s_be)) else {
        return Err(Answer::Bail);
    };
    // r < N < p, so r is a canonical x; the parity selects the root.
    let Some(r_point) = Option::<k256::AffinePoint>::from(k256::AffinePoint::decompress(
        &r_be.into(),
        (parity & 1).into(),
    )) else {
        return Err(Answer::NotAnX);
    };
    Ok((r, s, r_point))
}

/// `(u1, u2) = (−z·r⁻¹, s·r⁻¹) mod N`, and `r⁻¹`; `None` only for `r = 0`,
/// which [`inputs`] refuses.
fn scalars(
    r: k256::Scalar,
    s: k256::Scalar,
    msg_be: &[u8; 32],
) -> Option<(k256::Scalar, k256::Scalar, k256::Scalar)> {
    let z = <k256::Scalar as Reduce<k256::U256>>::reduce_bytes(&(*msg_be).into());
    let w = Option::<k256::Scalar>::from(r.invert())?;
    Some((w, -(z * w), s * w))
}

/// The call's answer (see the module documentation).
fn answer(sig_be: &[u8; 64], msg_be: &[u8; 32], parity: u8) -> Answer {
    let (r, s, r_point) = match inputs(sig_be, parity) {
        Ok(v) => v,
        Err(a) => return a,
    };
    match recover(r, s, msg_be, &r_point) {
        Some(rec) => Answer::Chains(Box::new(rec)),
        None => Answer::Bail,
    }
}

/// The key alone, `Q = u2·R + u1·G` by one joint multiplication: what the
/// call writes, without the chains' points [`recover`] keeps for the witness.
/// The same answer as [`answer`]: `u2·R` and `u1·G` are never the point at
/// infinity when nonzero, so [`recover`] bails on nothing this answers.
fn key_only(sig_be: &[u8; 64], msg_be: &[u8; 32], parity: u8) -> (EcrecAnswer, bool) {
    let (r, s, r_point) = match inputs(sig_be, parity) {
        Ok(v) => v,
        Err(Answer::NotAnX) => return (EcrecAnswer::NoKey, false),
        Err(_) => return (EcrecAnswer::Bail, false),
    };
    let Some((_, u1, u2)) = scalars(r, s, msg_be) else {
        return (EcrecAnswer::Bail, false);
    };
    let q = <k256::ProjectivePoint as LinearCombination>::lincomb(
        &k256::ProjectivePoint::from(r_point),
        &u2,
        &k256::ProjectivePoint::GENERATOR,
        &u1,
    );
    match affine(&q.to_affine()) {
        Some(q) => (EcrecAnswer::Key(be32(&q.x), be32(&q.y)), true),
        None => (EcrecAnswer::NoKey, true),
    }
}

/// The chains' values for `r`, `s` in `[1, N)` and `R` the curve point with
/// x = r; `None` only if an affine conversion fails, which no such input makes.
fn recover(
    r: k256::Scalar,
    s: k256::Scalar,
    msg_be: &[u8; 32],
    r_point: &k256::AffinePoint,
) -> Option<Recovered> {
    let r_point = *r_point;
    let (w, u1, u2) = scalars(r, s, msg_be)?;
    // u2 is nonzero (s and w are) and R has order N, so B is a point.
    let b_proj = k256::ProjectivePoint::from(r_point) * u2;
    let b = affine(&b_proj.to_affine())?;
    let (a, dbl, q) = if bool::from(u1.is_zero()) {
        (None, false, b_proj)
    } else {
        let a_proj = k256::ProjectivePoint::GENERATOR * u1;
        let a = affine(&a_proj.to_affine())?;
        // A = B doubles; A = −B (same x, the other y) has no key, `q` below.
        let dbl = a.x == b.x && a.y == b.y;
        (Some(a), dbl, a_proj + b_proj)
    };
    let q = q.to_affine();
    Some(Recovered {
        w: scalar_big(&w),
        u1: scalar_big(&u1),
        u2: scalar_big(&u2),
        r_point: affine(&r_point)?,
        a,
        dbl,
        b,
        q: affine(&q),
    })
}

/// 32 big-endian bytes of a value below 2^256.
fn be32(v: &BigUint) -> [u8; 32] {
    let mut out = to_le_32(v);
    out.reverse();
    out
}

/// What the call writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EcrecAnswer {
    /// Status 0: the key `(Q.x, Q.y)`, 32-byte big-endian coordinates.
    Key([u8; 32], [u8; 32]),
    /// Status 2: no key exists.
    NoKey,
    /// Status 1: nothing computed.
    Bail,
}

impl EcrecAnswer {
    /// The status byte the call writes.
    pub fn status(&self) -> u8 {
        match self {
            Self::Key(..) => ECREC_STATUS_KEY,
            Self::NoKey => ECREC_STATUS_NO_KEY,
            Self::Bail => ECREC_STATUS_BAIL,
        }
    }
}

/// The executor's entry point: what the call writes. `parity` is the requested
/// parity of `R`'s y, 0 or 1: any other value bails (the executor refuses it
/// before the call), never read as its low bit.
pub fn ecrec_answer(sig_be: &[u8; 64], msg_be: &[u8; 32], parity: u8) -> EcrecAnswer {
    ecrec_answer_and_chains(sig_be, msg_be, parity).0
}

/// [`ecrec_answer`], and whether the call's witness runs the two chains: on a
/// key, and on no key because `A = −B`. An `r` that is no curve point's x and
/// a bail run none.
pub fn ecrec_answer_and_chains(
    sig_be: &[u8; 64],
    msg_be: &[u8; 32],
    parity: u8,
) -> (EcrecAnswer, bool) {
    if parity > 1 {
        return (EcrecAnswer::Bail, false);
    }
    key_only(sig_be, msg_be, parity)
}

/// The key `(Q.x, Q.y)` as 32-byte big-endian coordinates, or `None` where the
/// call answers no key or bails.
pub fn ecrecover(sig_be: &[u8; 64], msg_be: &[u8; 32], parity: u8) -> Option<([u8; 32], [u8; 32])> {
    match ecrec_answer(sig_be, msg_be, parity) {
        EcrecAnswer::Key(x, y) => Some((x, y)),
        EcrecAnswer::NoKey | EcrecAnswer::Bail => None,
    }
}

/// Full ECREC-chip witness for one call (one ECREC row) plus its ECDAS rows.
/// Every 256-bit quantity is 32 little-endian bytes. On a bail (`ok == false`, `nqr ==
/// false`) only the inputs are set; every other field is zero and every list empty.
/// Under `nqr` the inputs and the two curve relations are set (see `nqr`).
#[derive(Debug, Clone)]
pub struct EcrecWitness {
    /// `r`, `s` and `z` as read from memory, little-endian limbs.
    pub r: [u8; 32],
    pub s: [u8; 32],
    pub z: [u8; 32],
    /// The requested parity of `R`'s y.
    pub parity: u8,
    /// Whether the row computed the scalars and the chains (the `OK` column):
    /// the key (status 0), or no key because `A = −B` (`inf`, status 2).
    pub ok: bool,
    /// `u1 = 0` (`z ≡ 0 mod N`): no first chain and no finishing row; the key
    /// is the second chain's point. Only on a computed row.
    pub z0: bool,
    /// `A = B`: the finishing row doubles `A`. Only on a computed row, never
    /// with `z0`.
    pub dbl: bool,
    /// `A = −B`: no key (status 2), no finishing row. Only on a computed row,
    /// never with `z0` or `dbl`.
    pub inf: bool,
    /// `r` is no curve point's x: no key (status 2). Not a computed row: only
    /// the inputs and the two curve relations proving `−(r³ + 7)` a square are
    /// set (`y_r` its root `t`, `x2 = −r² mod p`, `q0`, `c0`, `q1`, `c1`).
    pub nqr: bool,
    /// `w = r⁻¹ mod N`; `r·w − 1 − qw·N = 0`.
    pub w: [u8; 32],
    pub qw: [u8; 32],
    pub cw: [i64; 64],
    /// `u1 = −z·w mod N`; `z·w + u1 − qz·N = 0`.
    pub u1: [u8; 32],
    pub qz: [u8; 32],
    pub cz: [i64; 64],
    /// `u2 = s·w mod N`; `s·w − u2 − qu·N = 0`.
    pub u2: [u8; 32],
    pub qu: [u8; 32],
    pub cu: [i64; 64],
    /// Positions of the most significant set bits of `u1` and `u2` (`len1` is 0
    /// when `u1` is).
    pub len1: u8,
    pub len2: u8,
    /// `(v − N) mod 2^256` for the four `< N` checks.
    pub r_sub_n: [u8; 32],
    pub s_sub_n: [u8; 32],
    pub u1_sub_n: [u8; 32],
    pub u2_sub_n: [u8; 32],
    /// `R`'s y and the curve relations on `(r, y_R)`, as in ECSM (under `nqr`:
    /// `t² ≡ −(r³ + 7)`, with `x2 ≡ −r²` and the constant `+7`).
    pub y_r: [u8; 32],
    pub x2: [u8; 32],
    pub q0: [u8; 32],
    pub c0: [i64; 64],
    pub q1: [u8; 33],
    pub c1: [i64; 64],
    pub y_r_sub_p: [u8; 32],
    /// `y_R[0] = 2·h + parity`.
    pub h: u8,
    /// The two chains' results `A = u1·G`, `B = u2·R` (`A` zero when `u1` is).
    pub x_a: [u8; 32],
    pub y_a: [u8; 32],
    pub x_b: [u8; 32],
    pub y_b: [u8; 32],
    pub x_a_sub_p: [u8; 32],
    pub x_b_sub_p: [u8; 32],
    /// The key `Q = A + B` (`B` when `u1 = 0`, `2·A` when `A = B`).
    pub x_q: [u8; 32],
    pub y_q: [u8; 32],
    pub x_q_sub_p: [u8; 32],
    pub y_q_sub_p: [u8; 32],
    /// ECDAS rows: the first chain (timestamp `T`, none when `u1 = 0`), the second
    /// (`T + 1`), the finishing row (`T + 2`: a chord, or a doubling when `A = B`;
    /// none when `u1 = 0` or under `inf`).
    pub chain1: Vec<EcdasStep>,
    pub chain2: Vec<EcdasStep>,
    pub add: Option<EcdasStep>,
}

impl EcrecWitness {
    fn bail(r: [u8; 32], s: [u8; 32], z: [u8; 32], parity: u8) -> Self {
        Self {
            r,
            s,
            z,
            parity: parity & 1,
            ok: false,
            z0: false,
            dbl: false,
            inf: false,
            nqr: false,
            w: [0; 32],
            qw: [0; 32],
            cw: [0; 64],
            u1: [0; 32],
            qz: [0; 32],
            cz: [0; 64],
            u2: [0; 32],
            qu: [0; 32],
            cu: [0; 64],
            len1: 0,
            len2: 0,
            r_sub_n: [0; 32],
            s_sub_n: [0; 32],
            u1_sub_n: [0; 32],
            u2_sub_n: [0; 32],
            y_r: [0; 32],
            x2: [0; 32],
            q0: [0; 32],
            c0: [0; 64],
            q1: [0; 33],
            c1: [0; 64],
            y_r_sub_p: [0; 32],
            h: 0,
            x_a: [0; 32],
            y_a: [0; 32],
            x_b: [0; 32],
            y_b: [0; 32],
            x_a_sub_p: [0; 32],
            x_b_sub_p: [0; 32],
            x_q: [0; 32],
            y_q: [0; 32],
            x_q_sub_p: [0; 32],
            y_q_sub_p: [0; 32],
            chain1: Vec::new(),
            chain2: Vec::new(),
            add: None,
        }
    }

    /// A witness still to be computed: the inputs as read from memory
    /// (little-endian limbs) and every other field zero, shaped as a bail. The
    /// prover holds one where it computes the call's witness later; no table
    /// may be built from it.
    pub fn unresolved(r: [u8; 32], s: [u8; 32], z: [u8; 32], parity: u8) -> Self {
        Self::bail(r, s, z, parity & 1)
    }

    /// The finishing row is a chord: a computed row with `xA ≠ xB` and `u1 ≠ 0`.
    pub fn chord(&self) -> bool {
        self.ok && !self.z0 && !self.dbl && !self.inf
    }

    /// The status byte the call writes.
    pub fn status(&self) -> u8 {
        if self.inf || self.nqr {
            ECREC_STATUS_NO_KEY
        } else if self.ok {
            ECREC_STATUS_KEY
        } else {
            ECREC_STATUS_BAIL
        }
    }
}

/// The generator's coordinates, little-endian.
pub fn generator_le() -> ([u8; 32], [u8; 32]) {
    let g = affine(&k256::AffinePoint::GENERATOR).expect("G is not the identity");
    (to_le_32(&g.x), to_le_32(&g.y))
}

/// The ECDAS rows of the double-and-add chain of `k·P` for a full point `P = (x, y)`
/// (little-endian), and its result; `None` unless `0 < k < N` and `P` is a canonical
/// curve point.
pub fn ecdas_chain(
    k_le: &[u8; 32],
    x_le: &[u8; 32],
    y_le: &[u8; 32],
) -> Option<(Vec<EcdasStep>, [u8; 32], [u8; 32])> {
    let k = BigUint::from_bytes_le(k_le);
    if k == BigUint::from(0u8) || k >= n() {
        return None;
    }
    let pt = AffinePoint {
        x: BigUint::from_bytes_le(x_le),
        y: BigUint::from_bytes_le(y_le),
    };
    let pp = p();
    if pt.x >= pp || pt.y >= pp || (&pt.y * &pt.y) % &pp != (&pt.x * &pt.x * &pt.x + B) % &pp {
        return None;
    }
    let w = witness_for_point(&k, &pt, k_le);
    Some((w.steps, w.x_r, w.y_r))
}

/// The ECDAS addition row `A + B` (round 0, `op` 1, `next_op` 0) for two curve
/// points given little-endian, with its result in `x_r`, `y_r`; `None` when
/// `xA = xB` (the chord is undefined).
pub fn ecdas_add_step(
    xa: &[u8; 32],
    ya: &[u8; 32],
    xb: &[u8; 32],
    yb: &[u8; 32],
) -> Option<EcdasStep> {
    let pp = p();
    let big = |b: &[u8; 32]| BigUint::from_bytes_le(b);
    let (a, b) = (
        AffinePoint {
            x: big(xa),
            y: big(ya),
        },
        AffinePoint {
            x: big(xb),
            y: big(yb),
        },
    );
    if a.x == b.x {
        return None;
    }
    let dy = (&pp + &b.y - &a.y) % &pp;
    let dx = (&pp + &b.x - &a.x) % &pp;
    let lambda = dy * dx.modpow(&(&pp - BigUint::from(2u8)), &pp) % &pp;
    let x = (&lambda * &lambda + &pp * 2u8 - &a.x - &b.x) % &pp;
    let y = (&lambda * ((&pp + &a.x - &x) % &pp) + &pp - &a.y) % &pp;
    let q = AffinePoint { x, y };
    Some(build_step(
        &StepPts {
            a,
            g: b,
            round: 0,
            op: 1,
            next_op: 0,
            r: q,
            lambda,
        },
        &BigInt::from(pp.clone()),
        &BigInt::from(BigUint::from_bytes_le(&R_BYTES)),
        &ext64(&R_BYTES),
        &ext64(&P_BYTES),
    ))
}

/// The witness of a call whose `r` is no curve point's x: the inputs, and the two
/// curve relations with the signs that prove `t² ≡ −(r³ + 7) (mod p)`:
/// `r² + x2 − q0·p = 0` (so `x2 ≡ −r²`) and `t² + p² − r·x2 + 7 − q1·p = 0`.
fn not_an_x_witness(r: [u8; 32], s: [u8; 32], z: [u8; 32], parity: u8) -> EcrecWitness {
    let pp = p();
    let rv = BigUint::from_bytes_le(&r);
    let x_sq = &rv * &rv;
    let x2 = (&pp - &x_sq % &pp) % &pp;
    let (q0, c0) = product_relation("x2 of no x", &rv, &rv, &x2, 1, &pp);
    let neg_rhs = (&pp - (&rv * &x_sq + B) % &pp) % &pp;
    let t = neg_rhs.modpow(&((&pp + BigUint::from(1u8)) >> 2u32), &pp);
    assert_eq!(
        &t * &t % &pp,
        neg_rhs,
        "ECREC witness: −(r³ + 7) is a square when r³ + 7 is not"
    );
    let p_signed = BigInt::from(pp.clone());
    let num = BigInt::from(&t * &t) - BigInt::from(&rv * &x2) + BigInt::from(B);
    let q1 = shifted_quotient("ecrec yR of no x", &num, &p_signed, &p_signed);
    let q1_b = to_le_33("ecrec yR of no x", &q1);
    let (te, pe, x2e, re, q1e) = (
        ext64(&to_le_32(&t)),
        ext64(&P_BYTES),
        ext64(&to_le_32(&x2)),
        ext64(&r),
        ext64(&q1_b),
    );
    let mut terms = [0i64; 64];
    mul_acc(&mut terms, &te, &te, 1);
    mul_acc(&mut terms, &sub64(&pe, &q1e), &pe, 1);
    mul_acc(&mut terms, &x2e, &re, -1);
    terms[0] += B as i64;
    let c1 = limb_carries("ecrec yR of no x", &terms);
    let mut w = EcrecWitness::bail(r, s, z, parity);
    w.nqr = true;
    w.y_r = to_le_32(&t);
    w.x2 = to_le_32(&x2);
    w.q0 = q0;
    w.c0 = c0;
    w.q1 = q1_b;
    w.c1 = c1;
    w
}

/// Little-endian limbs of a big-endian 32-byte value.
fn le_of_be(be: &[u8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, b) in be.iter().rev().enumerate() {
        out[i] = *b;
    }
    out
}

/// `(v − m) mod 2^256` as 32 little-endian bytes.
fn sub_mod_2_256(v: &BigUint, m: &BigUint) -> [u8; 32] {
    let two_256 = BigUint::from(1u8) << 256u32;
    to_le_32(&((two_256 + v) - m))
}

/// Witness of `a·b + sign·c − q·m = 0` over 32-byte limbs (`sign` = ±1): the quotient
/// `q` (asserted to be a non-negative integer that fits 32 bytes) and the 64 carries.
fn product_relation(
    relation: &str,
    a: &BigUint,
    b: &BigUint,
    c: &BigUint,
    sign: i8,
    m: &BigUint,
) -> ([u8; 32], [i64; 64]) {
    let num = if sign > 0 { a * b + c } else { a * b - c };
    assert!(
        (&num % m) == BigUint::from(0u8),
        "ECREC witness {relation}: not divisible by the modulus"
    );
    let q = &num / m;
    assert!(
        q.bits() <= 256,
        "ECREC witness {relation}: quotient exceeds 32 bytes"
    );
    let (ae, be, ce, qe, me) = (
        ext64(&to_le_32(a)),
        ext64(&to_le_32(b)),
        ext64(&to_le_32(c)),
        ext64(&to_le_32(&q)),
        ext64(&to_le_32(m)),
    );
    let mut terms = [0i64; 64];
    mul_acc(&mut terms, &ae, &be, 1);
    for (t, c) in terms.iter_mut().zip(ce) {
        *t += i64::from(sign) * c;
    }
    mul_acc(&mut terms, &qe, &me, -1);
    (to_le_32(&q), limb_carries(relation, &terms))
}

/// Computes the ECREC witness for one call: the inputs exactly as read from memory
/// (`r ‖ s` and `z` big-endian), and `parity` (0 or 1).
pub fn compute_ecrec_witness(sig_be: &[u8; 64], msg_be: &[u8; 32], parity: u8) -> EcrecWitness {
    compute_ecrec_witness_in(sig_be, msg_be, parity, true)
}

/// [`compute_ecrec_witness`] with every step on the calling thread: no
/// parallel loop, so a thread pool's worker that runs it never waits in one
/// (and never takes up other work there, deepening its stack). The same
/// witness.
pub fn compute_ecrec_witness_serial(
    sig_be: &[u8; 64],
    msg_be: &[u8; 32],
    parity: u8,
) -> EcrecWitness {
    compute_ecrec_witness_in(sig_be, msg_be, parity, false)
}

fn compute_ecrec_witness_in(
    sig_be: &[u8; 64],
    msg_be: &[u8; 32],
    parity: u8,
    parallel: bool,
) -> EcrecWitness {
    let r_le = le_of_be(&sig_be[..32]);
    let s_le = le_of_be(&sig_be[32..]);
    let z_le = le_of_be(msg_be);
    let rec = match answer(sig_be, msg_be, parity) {
        Answer::Chains(rec) => *rec,
        Answer::NotAnX => return not_an_x_witness(r_le, s_le, z_le, parity),
        Answer::Bail => return EcrecWitness::bail(r_le, s_le, z_le, parity),
    };
    let (nn, pp_big) = (n(), p());
    let r = BigUint::from_bytes_le(&r_le);
    let s = BigUint::from_bytes_le(&s_le);
    let z = BigUint::from_bytes_le(&z_le);
    let one = BigUint::from(1u8);

    // --- scalars mod N ---
    let (qw, cw) = product_relation("w", &r, &rec.w, &one, -1, &nn);
    let (qz, cz) = product_relation("u1", &z, &rec.w, &rec.u1, 1, &nn);
    let (qu, cu) = product_relation("u2", &s, &rec.w, &rec.u2, -1, &nn);

    // --- R on the curve, as ECSM proves (xG, yG): x2 = r² mod p, yR² + p² − r·x2 − b − q1·p = 0 ---
    let rp = &rec.r_point;
    let x_sq = &rp.x * &rp.x;
    let x2_big = &x_sq % &pp_big;
    let q0_big = (&x_sq - &x2_big) / &pp_big;
    let p_ext = ext64(&P_BYTES);
    let (x_b, x2_b, q0_b, yr_b) = (
        to_le_32(&rp.x),
        to_le_32(&x2_big),
        to_le_32(&q0_big),
        to_le_32(&rp.y),
    );
    let c0 = carries_x2(&ext64(&x_b), &ext64(&x2_b), &ext64(&q0_b), &p_ext);
    let p_signed = BigInt::from(pp_big.clone());
    let num_yg = BigInt::from(&rp.y * &rp.y) - BigInt::from(&rp.x * &x2_big) - BigInt::from(B);
    let q1_big = shifted_quotient("ecrec yR", &num_yg, &p_signed, &p_signed);
    let q1_b = to_le_33("ecrec yR", &q1_big);
    let b_ext = {
        let mut a = [0u8; 32];
        a[0] = B as u8;
        ext64(&a)
    };
    let c1 = carries_yg(
        &ext64(&yr_b),
        &p_ext,
        &ext64(&x2_b),
        &ext64(&x_b),
        &ext64(&q1_b),
        &b_ext,
    );
    assert_eq!(yr_b[0] & 1, parity & 1, "R's y has the requested parity");

    // --- the two chains ---
    let g = affine(&k256::AffinePoint::GENERATOR).expect("G is not the identity");
    let u1_le = to_le_32(&rec.u1);
    let u2_le = to_le_32(&rec.u2);
    let chain1 = rec.a.as_ref().map(|a| {
        let chain = witness_for_point_in(&rec.u1, &g, &u1_le, parallel);
        assert_eq!(
            (chain.x_r, chain.y_r),
            (to_le_32(&a.x), to_le_32(&a.y)),
            "the first chain ends at u1·G"
        );
        chain.steps
    });
    let chain2 = witness_for_point_in(&rec.u2, rp, &u2_le, parallel);
    assert_eq!(
        (chain2.x_r, chain2.y_r),
        (to_le_32(&rec.b.x), to_le_32(&rec.b.y)),
        "the second chain ends at u2·R"
    );

    // --- the finishing row: a chord A + B, or the tangent at A when A = B;
    // none under A = −B (no key) ---
    let zero = AffinePoint {
        x: BigUint::from(0u8),
        y: BigUint::from(0u8),
    };
    let inf = rec.q.is_none();
    let (b, q) = (&rec.b, rec.q.as_ref().unwrap_or(&zero));
    let add = rec.a.as_ref().filter(|_| !inf).map(|a| {
        let (num, den) = if rec.dbl {
            (
                BigUint::from(3u8) * &a.x * &a.x % &pp_big,
                BigUint::from(2u8) * &a.y % &pp_big,
            )
        } else {
            (
                (&pp_big + &b.y - &a.y) % &pp_big,
                (&pp_big + &b.x - &a.x) % &pp_big,
            )
        };
        let lambda = num * den.modpow(&(&pp_big - BigUint::from(2u8)), &pp_big) % &pp_big;
        build_step(
            &StepPts {
                a: a.clone(),
                g: b.clone(),
                round: 0,
                op: u8::from(!rec.dbl),
                next_op: 0,
                r: q.clone(),
                lambda,
            },
            &p_signed,
            &BigInt::from(BigUint::from_bytes_le(&R_BYTES)),
            &ext64(&R_BYTES),
            &p_ext,
        )
    });
    let a = rec.a.as_ref().unwrap_or(&zero);

    EcrecWitness {
        r: r_le,
        s: s_le,
        z: z_le,
        parity: parity & 1,
        ok: true,
        z0: rec.a.is_none(),
        dbl: rec.dbl,
        inf,
        nqr: false,
        w: to_le_32(&rec.w),
        qw,
        cw,
        u1: u1_le,
        qz,
        cz,
        u2: u2_le,
        qu,
        cu,
        len1: rec.a.as_ref().map_or(0, |_| msb_position(&rec.u1) as u8),
        len2: msb_position(&rec.u2) as u8,
        r_sub_n: sub_mod_2_256(&r, &nn),
        s_sub_n: sub_mod_2_256(&s, &nn),
        u1_sub_n: sub_mod_2_256(&rec.u1, &nn),
        u2_sub_n: sub_mod_2_256(&rec.u2, &nn),
        y_r: yr_b,
        x2: x2_b,
        q0: q0_b,
        c0,
        q1: q1_b,
        c1,
        y_r_sub_p: sub_mod_2_256(&rp.y, &pp_big),
        h: yr_b[0] >> 1,
        x_a: to_le_32(&a.x),
        y_a: to_le_32(&a.y),
        x_b: to_le_32(&b.x),
        y_b: to_le_32(&b.y),
        x_a_sub_p: sub_mod_2_256(&a.x, &pp_big),
        x_b_sub_p: sub_mod_2_256(&b.x, &pp_big),
        x_q: to_le_32(&q.x),
        y_q: to_le_32(&q.y),
        x_q_sub_p: sub_mod_2_256(&q.x, &pp_big),
        y_q_sub_p: sub_mod_2_256(&q.y, &pp_big),
        chain1: chain1.unwrap_or_default(),
        chain2: chain2.steps,
        add,
    }
}
