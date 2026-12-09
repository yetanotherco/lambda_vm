//! P256VERIFY (EIP-7951, precompile `0x100`) on the ARITH256 call.
//!
//! Every field and scalar operation is one ARITH256 call (multiply, add or
//! subtract modulo `p` or `n`), so the call's table proves each one; the
//! control (range checks, the curve equation, the scalar digits, the
//! exceptional cases of the group law) runs as ordinary guest code.
//!
//! - Inputs: `r`, `s` in `[1, n − 1]`, both key coordinates below `p`, the key
//!   on the curve (which excludes the `(0, 0)` encoding of infinity: `b ≠ 0`).
//!   The hash is used unreduced in one multiply by `s⁻¹ < n`.
//! - `s⁻¹ = s^(n−2) mod n` (`n` prime), then `u = z·s⁻¹`, `v = r·s⁻¹`.
//! - `R = [u]G + [v]Q` by a joint ladder over two-bit digits of `u` and `v`:
//!   two doublings and at most one mixed addition a digit pair, in Jacobian
//!   coordinates with `a = −3`, against a table of the fifteen affine points
//!   `iG + jQ` (`G`, `2G`, `3G` from the ELF, the rest built per call and
//!   made affine with one batched inversion).
//! - The answer is `R ≠ ∞` and `x(R) mod n = r`, checked without an inversion:
//!   `x(R) = X/Z²` lies in `[0, p)` and `p < 2n`, so the residue is `r` exactly
//!   when `X = r·Z²` or (when `r + n < p`) `X = (r + n)·Z²`.
//!
//! The group law's exceptional cases are decided in guest code on canonical
//! values: an addition whose `H` (difference of the `x`s) is zero doubles when
//! the `y`s agree too and returns infinity otherwise; infinity is a flag, never
//! a coordinate. P-256 has prime order, so no finite point doubles to infinity;
//! the doubling still checks for it.
//!
//! Completeness: every call meets the executor's conditions (a nonzero modulus,
//! a multiply with an operand below the modulus, a subtraction with
//! `y ≤ x + m`) because every value is canonical; operands live on the stack or
//! in the ELF. If a call still refuses its addresses, [`verify`] returns `None`
//! and the provider answers with ethrex's software instead.

// Limb arithmetic reads several arrays at one position.
#![allow(clippy::needless_range_loop)]

use crate::arith::{lt, Call, ONE, OP_ADD, OP_MUL, OP_SUB, U256, ZERO};

/// The base field's prime `p`.
pub(crate) const P: U256 = [
    0xffffffffffffffff,
    0x00000000ffffffff,
    0x0000000000000000,
    0xffffffff00000001,
];
/// The group order `n`.
pub(crate) const N: U256 = [
    0xf3b9cac2fc632551,
    0xbce6faada7179e84,
    0xffffffffffffffff,
    0xffffffff00000000,
];
/// The curve's `b` (`y² = x³ − 3x + b`).
pub(crate) const B: U256 = [
    0x3bce3c3e27d2604b,
    0x651d06b0cc53b0f6,
    0xb3ebbd55769886bc,
    0x5ac635d8aa3a93e7,
];
const P_MINUS_TWO: U256 = [
    0xfffffffffffffffd,
    0x00000000ffffffff,
    0x0000000000000000,
    0xffffffff00000001,
];
const N_MINUS_TWO: U256 = [
    0xf3b9cac2fc63254f,
    0xbce6faada7179e84,
    0xffffffffffffffff,
    0xffffffff00000000,
];
/// `p − n`: `x(R) = r + n` is possible only for `r` below it.
const P_MINUS_N: U256 = [0x0c46353d039cdaae, 0x4319055358e8617b, 0, 0];
const THREE: U256 = [3, 0, 0, 0];
const FOUR: U256 = [4, 0, 0, 0];
const EIGHT: U256 = [8, 0, 0, 0];

/// An affine point (never infinity).
pub(crate) type Affine = [U256; 2];

/// `G`, `2G` and `3G` (the generator from SEC 2 / FIPS 186-4; the multiples
/// are checked against the `p256` crate in the tests).
pub(crate) const G_MULTIPLES: [Affine; 3] = [
    [
        [
            0xf4a13945d898c296,
            0x77037d812deb33a0,
            0xf8bce6e563a440f2,
            0x6b17d1f2e12c4247,
        ],
        [
            0xcbb6406837bf51f5,
            0x2bce33576b315ece,
            0x8ee7eb4a7c0f9e16,
            0x4fe342e2fe1a7f9b,
        ],
    ],
    [
        [
            0xa60b48fc47669978,
            0xc08969e277f21b35,
            0x8a52380304b51ac3,
            0x7cf27b188d034f7e,
        ],
        [
            0x9e04b79d227873d1,
            0xba7dade63ce98229,
            0x293d9ac69f7430db,
            0x07775510db8ed040,
        ],
    ],
    [
        [
            0xfb41661bc6e7fd6c,
            0xe6c6b721efada985,
            0xc8f7ef951d4bf165,
            0x5ecbe4d1a6330a44,
        ],
        [
            0x9a79b127a27d5032,
            0xd82ab036384fb83d,
            0x374b06ce1a64a2ec,
            0x8734640c4998ff7e,
        ],
    ],
];

/// A point in Jacobian coordinates, `(X/Z², Y/Z³)`; `Z ≠ 0`.
#[derive(Clone, Copy)]
struct Jacobian {
    x: U256,
    y: U256,
    z: U256,
}

impl Jacobian {
    fn from_affine(p: &Affine) -> Self {
        Self {
            x: p[0],
            y: p[1],
            z: ONE,
        }
    }
}

/// The calls, with a flag that drops to `false` when one refuses (its
/// destination then keeps its old, canonical value, so later calls still meet
/// their conditions; the caller discards the result).
struct Ops<'c, C: Call> {
    call: &'c mut C,
    ok: bool,
}

impl<C: Call> Ops<'_, C> {
    #[inline(always)]
    fn op(&mut self, a: &U256, b: &U256, m: &U256, op: u64) -> U256 {
        let mut x = *a;
        if !self.call.op(&mut x, b, m, op) {
            self.ok = false;
        }
        x
    }

    #[inline(always)]
    fn sqr_mod(&mut self, a: &U256, m: &U256) -> U256 {
        let mut x = *a;
        if !self.call.square(&mut x, m) {
            self.ok = false;
        }
        x
    }

    #[inline(always)]
    fn mul(&mut self, a: &U256, b: &U256) -> U256 {
        self.op(a, b, &P, OP_MUL)
    }

    #[inline(always)]
    fn sqr(&mut self, a: &U256) -> U256 {
        self.sqr_mod(a, &P)
    }

    #[inline(always)]
    fn add(&mut self, a: &U256, b: &U256) -> U256 {
        self.op(a, b, &P, OP_ADD)
    }

    #[inline(always)]
    fn sub(&mut self, a: &U256, b: &U256) -> U256 {
        self.op(a, b, &P, OP_SUB)
    }

    /// `a^e mod m` (`a < m`, `e`'s top nibble nonzero), four bits at a time.
    fn pow(&mut self, a: &U256, e: &U256, m: &U256) -> U256 {
        let mut powers = [*a; 16];
        for i in 2..16 {
            powers[i] = self.op(&powers[i - 1], a, m, OP_MUL);
        }
        let nibble = |k: usize| ((e[k / 16] >> (4 * (k % 16))) & 15) as usize;
        let mut acc = powers[nibble(63)];
        for k in (0..63).rev() {
            for _ in 0..4 {
                acc = self.sqr_mod(&acc, m);
            }
            let d = nibble(k);
            if d != 0 {
                acc = self.op(&acc, &powers[d], m, OP_MUL);
            }
        }
        acc
    }

    /// `2P` (dbl-2001-b with `Z3 = 2YZ`), `None` for infinity (no finite
    /// point of a prime-order curve doubles to it; checked anyway).
    fn double(&mut self, p: &Jacobian) -> Option<Jacobian> {
        let delta = self.sqr(&p.z);
        let gamma = self.sqr(&p.y);
        let beta = self.mul(&p.x, &gamma);
        let t1 = self.sub(&p.x, &delta);
        let t2 = self.add(&p.x, &delta);
        let t3 = self.mul(&t1, &t2);
        let alpha = self.mul(&t3, &THREE);
        let alpha2 = self.sqr(&alpha);
        let beta4 = self.mul(&beta, &FOUR);
        let beta8 = self.add(&beta4, &beta4);
        let x = self.sub(&alpha2, &beta8);
        let yz = self.mul(&p.y, &p.z);
        let z = self.add(&yz, &yz);
        let t4 = self.sub(&beta4, &x);
        let t5 = self.mul(&alpha, &t4);
        let gamma2 = self.sqr(&gamma);
        let gamma8 = self.mul(&gamma2, &EIGHT);
        let y = self.sub(&t5, &gamma8);
        (z != ZERO).then_some(Jacobian { x, y, z })
    }

    /// `P + Q` for a Jacobian `P` and an affine `Q`: the double when they are
    /// equal, infinity when opposite.
    fn add_mixed(&mut self, p: &Jacobian, q: &Affine) -> Option<Jacobian> {
        let z1z1 = self.sqr(&p.z);
        let u2 = self.mul(&q[0], &z1z1);
        let t = self.mul(&p.z, &z1z1);
        let s2 = self.mul(&q[1], &t);
        let h = self.sub(&u2, &p.x);
        let r = self.sub(&s2, &p.y);
        if h == ZERO {
            return if r == ZERO { self.double(p) } else { None };
        }
        let hh = self.sqr(&h);
        let hhh = self.mul(&h, &hh);
        let v = self.mul(&p.x, &hh);
        let r2 = self.sqr(&r);
        let x = self.sub(&r2, &hhh);
        let v2 = self.add(&v, &v);
        let x = self.sub(&x, &v2);
        let t2 = self.sub(&v, &x);
        let t3 = self.mul(&r, &t2);
        let t4 = self.mul(&p.y, &hhh);
        let y = self.sub(&t3, &t4);
        let z = self.mul(&p.z, &h);
        Some(Jacobian { x, y, z })
    }

    /// `acc + q` with infinity as `None` on the left.
    #[inline(always)]
    fn accumulate(&mut self, acc: &Option<Jacobian>, q: &Affine) -> Option<Jacobian> {
        match acc {
            None => Some(Jacobian::from_affine(q)),
            Some(p) => self.add_mixed(p, q),
        }
    }

    /// The affine forms of `points` (one inversion for all of them).
    fn affine_forms<const K: usize>(
        &mut self,
        points: &[Option<Jacobian>; K],
    ) -> [Option<Affine>; K] {
        // prefix[i] = the product of the Z's of the finite points before and at i.
        let mut prefix = [ONE; K];
        let mut running = ONE;
        for (i, p) in points.iter().enumerate() {
            if let Some(p) = p {
                running = self.mul(&running, &p.z);
            }
            prefix[i] = running;
        }
        let mut inverse = self.pow(&running, &P_MINUS_TWO, &P);
        let mut out = [None; K];
        for i in (0..K).rev() {
            let Some(p) = &points[i] else { continue };
            let before = if i == 0 { ONE } else { prefix[i - 1] };
            let z_inv = self.mul(&inverse, &before);
            inverse = self.mul(&inverse, &p.z);
            let z_inv2 = self.sqr(&z_inv);
            let z_inv3 = self.mul(&z_inv2, &z_inv);
            out[i] = Some([self.mul(&p.x, &z_inv2), self.mul(&p.y, &z_inv3)]);
        }
        out
    }
}

/// `b` (32 bytes, big-endian) as limbs.
fn limbs(b: &[u8]) -> U256 {
    crate::arith::limbs_be(b.try_into().expect("32 bytes"))
}

/// P256VERIFY's answer for a 32-byte hash, a 64-byte `r ‖ s` signature and a
/// 64-byte `x ‖ y` key (all big-endian), or `None` when a call refused its
/// addresses.
pub(crate) fn verify(
    msg: &[u8; 32],
    sig: &[u8; 64],
    pk: &[u8; 64],
    call: &mut impl Call,
) -> Option<bool> {
    let (r, s) = (limbs(&sig[..32]), limbs(&sig[32..]));
    let q: Affine = [limbs(&pk[..32]), limbs(&pk[32..])];
    if r == ZERO || s == ZERO || !lt(&r, &N) || !lt(&s, &N) || !lt(&q[0], &P) || !lt(&q[1], &P) {
        return Some(false);
    }
    let mut ops = Ops { call, ok: true };
    // y² = x³ − 3x + b, computed as x(x² − 3) + b.
    let x2 = ops.sqr(&q[0]);
    let t = ops.sub(&x2, &THREE);
    let t = ops.mul(&t, &q[0]);
    let rhs = ops.add(&t, &B);
    let lhs = ops.sqr(&q[1]);
    if !ops.ok {
        return None;
    }
    if lhs != rhs {
        return Some(false);
    }

    let w = ops.pow(&s, &N_MINUS_TWO, &N);
    let u = ops.op(&w, &limbs(msg), &N, OP_MUL);
    let v = ops.op(&w, &r, &N, OP_MUL);

    // The table: iG + jQ for i, j in 0..4, (0, 0) unused.
    let q1 = Jacobian::from_affine(&q);
    let q2 = ops.double(&q1);
    let q3 = match &q2 {
        Some(q2) => ops.add_mixed(q2, &q),
        None => Some(q1),
    };
    let jq = [Some(q1), q2, q3];
    // Points to make affine: 2Q, 3Q, then iG + jQ row by row.
    let mut sums = [None; 11];
    sums[0] = q2;
    sums[1] = q3;
    for i in 0..3 {
        for j in 0..3 {
            sums[2 + 3 * i + j] = ops.accumulate(&jq[j], &G_MULTIPLES[i]);
        }
    }
    let affine = ops.affine_forms(&sums);
    let mut table: [[Option<Affine>; 4]; 4] = [[None; 4]; 4];
    table[0][1] = Some(q);
    table[0][2] = affine[0];
    table[0][3] = affine[1];
    for i in 1..4 {
        table[i][0] = Some(G_MULTIPLES[i - 1]);
        for j in 1..4 {
            table[i][j] = affine[2 + 3 * (i - 1) + (j - 1)];
        }
    }

    // The joint ladder, most significant digit pair first.
    let mut acc: Option<Jacobian> = None;
    for k in (0..128).rev() {
        if let Some(p) = &acc {
            acc = ops.double(p);
        }
        if let Some(p) = &acc {
            acc = ops.double(p);
        }
        let digit = |e: &U256| ((e[k / 32] >> (2 * (k % 32))) & 3) as usize;
        if let Some(t) = &table[digit(&u)][digit(&v)] {
            acc = ops.accumulate(&acc, t);
        }
    }

    let answer = match acc {
        None => false,
        Some(p) => {
            let zz = ops.sqr(&p.z);
            let rz = ops.mul(&r, &zz);
            if rz == p.x {
                true
            } else if lt(&r, &P_MINUS_N) {
                // r + n < p: no carry out of the top limb.
                let mut rn = r;
                let mut carry = 0u64;
                for i in 0..4 {
                    let (t, c1) = rn[i].overflowing_add(N[i]);
                    let (t, c2) = t.overflowing_add(carry);
                    rn[i] = t;
                    carry = u64::from(c1 || c2);
                }
                ops.mul(&rn, &zz) == p.x
            } else {
                false
            }
        }
    };
    ops.ok.then_some(answer)
}

#[cfg(test)]
mod tests;
