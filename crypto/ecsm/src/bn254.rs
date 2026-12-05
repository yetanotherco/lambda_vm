//! bn254 G1 scalar multiplication in fixed-width arithmetic: the executor's
//! result and the step table's witness.
//!
//! Curve: `y² = x³ + 3` over `F_p`, of prime order `r` (cofactor one). A
//! point is two canonical coordinates (each below `p`), each four
//! little-endian 64-bit words. A scalar `K` is any 256-bit value, four
//! little-endian words; the point is multiplied by its residue `k = K mod r`.
//!
//! # The ladder
//!
//! With `h` the highest set bit of `k`, the accumulator starts at `P` and, for
//! each bit `j = h − 1, …, 0`, doubles and then, when bit `j` is set, adds `P`.
//! `k = 1` is `P` itself with no step. A double at round `j` is followed by an
//! add exactly when bit `j` is set, so a call takes
//! `bitlength(k) + popcount(k) − 2` steps.
//!
//! Every step is regular. Before a double the accumulator is `[u]P` with
//! `1 ≤ u ≤ ⌊k/2⌋`, and `r` is an odd prime, so it is not of order two (its
//! `y` is nonzero). Before an add it is `[2u]P` with `2 ≤ 2u ≤ k − 1 ≤ r − 2`,
//! so it is neither `P` (`2u ≡ 1` needs `2u = r + 1`) nor `−P` (`2u = r − 1`).
//! No step meets the point at infinity.
//!
//! # Arithmetic
//!
//! Field elements are held in Montgomery form inside this module only; every
//! value it takes or returns is a canonical integer. The executor's
//! multiplication ([`mul`]) runs the ladder in Jacobian coordinates and inverts
//! once at the end. The witness ([`ladder`]) runs the same ladder, keeps each
//! step's Jacobian result and slope numerator, and turns them into affine
//! results and slopes with one inversion a chain (the prefix products of the
//! steps' `Z`).

/// A 256-bit integer, 64-bit words least significant first.
pub type U256 = [u64; 4];

/// The base field's modulus `p`.
pub const P: U256 = [
    0x3c20_8c16_d87c_fd47,
    0x9781_6a91_6871_ca8d,
    0xb850_45b6_8181_585d,
    0x3064_4e72_e131_a029,
];

/// The group order `r`.
pub const R: U256 = [
    0x43e1_f593_f000_0001,
    0x2833_e848_79b9_7091,
    0xb850_45b6_8181_585d,
    0x3064_4e72_e131_a029,
];

/// The curve's constant: `y² = x³ + 3`.
pub const CURVE_B: u64 = 3;

/// The most steps a call can take: `k = 3·2^252 − 1` (below `r`) has 254
/// bits, all set but bit 252, so `254 + 253 − 2`. 506 would need all 254 bits
/// set, above `r`.
pub const MAX_STEPS: usize = 505;

/// A finite point, canonical coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Affine {
    pub x: U256,
    pub y: U256,
}

/// Why a call has no result: what the executor refuses and the call table
/// cannot lay out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputError {
    /// A coordinate is `p` or above: a second encoding of a field element.
    CoordinateNotBelowP,
    /// The point is not on `y² = x³ + 3` (`(0, 0)`, the EVM's encoding of
    /// infinity, is not).
    OffCurve,
    /// `K ≡ 0 (mod r)`: the product is the point at infinity.
    ZeroResidue,
}

impl core::fmt::Display for InputError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            InputError::CoordinateNotBelowP => "a coordinate is at or above p",
            InputError::OffCurve => "the point is not on y^2 = x^3 + 3",
            InputError::ZeroResidue => "the scalar is 0 modulo the group order",
        })
    }
}

impl std::error::Error for InputError {}

// =========================================================================
// Words
// =========================================================================

/// `a ≥ b`.
const fn geq(a: &U256, b: &U256) -> bool {
    let mut i = 4;
    while i > 0 {
        i -= 1;
        if a[i] != b[i] {
            return a[i] > b[i];
        }
    }
    true
}

/// `a − b` mod `2^256`, and whether it borrowed.
const fn sub_words(a: &U256, b: &U256) -> (U256, bool) {
    let mut out = [0u64; 4];
    let mut borrow = false;
    let mut i = 0;
    while i < 4 {
        let (d, b1) = a[i].overflowing_sub(b[i]);
        let (d, b2) = d.overflowing_sub(borrow as u64);
        out[i] = d;
        borrow = b1 || b2;
        i += 1;
    }
    (out, borrow)
}

/// `a + b` mod `2^256`, and whether it carried.
const fn add_words(a: &U256, b: &U256) -> (U256, bool) {
    let mut out = [0u64; 4];
    let mut carry = false;
    let mut i = 0;
    while i < 4 {
        let (s, c1) = a[i].overflowing_add(b[i]);
        let (s, c2) = s.overflowing_add(carry as u64);
        out[i] = s;
        carry = c1 || c2;
        i += 1;
    }
    (out, carry)
}

/// `2a mod p` for `a < p`.
const fn double_mod(a: &U256) -> U256 {
    let (s, carry) = add_words(a, a);
    if carry || geq(&s, &P) {
        sub_words(&s, &P).0
    } else {
        s
    }
}

/// `2^bits mod p`.
const fn power_of_two_mod_p(bits: usize) -> U256 {
    let mut v = [1u64, 0, 0, 0];
    let mut i = 0;
    while i < bits {
        v = double_mod(&v);
        i += 1;
    }
    v
}

/// `−p^(−1) mod 2^64`.
const INV: u64 = {
    let mut inv = 1u64;
    let mut i = 0;
    while i < 63 {
        inv = inv.wrapping_mul(inv);
        inv = inv.wrapping_mul(P[0]);
        i += 1;
    }
    inv.wrapping_neg()
};

/// `2^256 mod p`: one in Montgomery form.
const MONT_ONE: U256 = power_of_two_mod_p(256);
/// `2^512 mod p`: what a canonical value is multiplied by to enter Montgomery form.
const MONT_R2: U256 = power_of_two_mod_p(512);

/// `a + b·c + carry`, as low and high words.
#[inline(always)]
const fn mac(a: u64, b: u64, c: u64, carry: u64) -> (u64, u64) {
    let t = (a as u128) + (b as u128) * (c as u128) + (carry as u128);
    (t as u64, (t >> 64) as u64)
}

/// `a·b·2^(−256) mod p` for `a, b < p` (CIOS).
#[inline(always)]
fn mont_mul(a: &U256, b: &U256) -> U256 {
    let mut t = [0u64; 4];
    let mut t4 = 0u64;
    for &bi in b {
        let mut c = 0;
        for j in 0..4 {
            let (lo, hi) = mac(t[j], a[j], bi, c);
            t[j] = lo;
            c = hi;
        }
        let (s, o) = t4.overflowing_add(c);
        t4 = s;
        let t5 = o as u64;
        let m = t[0].wrapping_mul(INV);
        let (_, mut c) = mac(t[0], m, P[0], 0);
        for j in 1..4 {
            let (lo, hi) = mac(t[j], m, P[j], c);
            t[j - 1] = lo;
            c = hi;
        }
        let (s, o) = t4.overflowing_add(c);
        t[3] = s;
        t4 = t5 + o as u64;
    }
    let (d, borrow) = sub_words(&t, &P);
    if t4 != 0 || !borrow { d } else { t }
}

// =========================================================================
// The field
// =========================================================================

/// An element of `F_p` in Montgomery form (`a·2^256 mod p`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Fq(U256);

impl Fq {
    const ZERO: Fq = Fq([0; 4]);
    const ONE: Fq = Fq(MONT_ONE);

    /// A canonical value (below `p`).
    #[inline]
    fn from_canonical(v: &U256) -> Fq {
        debug_assert!(!geq(v, &P));
        Fq(mont_mul(v, &MONT_R2))
    }

    #[inline]
    fn small(v: u64) -> Fq {
        Fq::from_canonical(&[v, 0, 0, 0])
    }

    #[inline]
    fn to_canonical(self) -> U256 {
        mont_mul(&self.0, &[1, 0, 0, 0])
    }

    #[inline(always)]
    fn add(self, o: Fq) -> Fq {
        let (s, carry) = add_words(&self.0, &o.0);
        if carry || geq(&s, &P) {
            Fq(sub_words(&s, &P).0)
        } else {
            Fq(s)
        }
    }

    #[inline(always)]
    fn sub(self, o: Fq) -> Fq {
        let (d, borrow) = sub_words(&self.0, &o.0);
        if borrow {
            Fq(add_words(&d, &P).0)
        } else {
            Fq(d)
        }
    }

    #[inline(always)]
    fn double(self) -> Fq {
        self.add(self)
    }

    #[inline(always)]
    fn mul(self, o: Fq) -> Fq {
        Fq(mont_mul(&self.0, &o.0))
    }

    #[inline(always)]
    fn square(self) -> Fq {
        self.mul(self)
    }

    /// `self^(p − 2)`: the inverse of a nonzero element.
    fn inverse(self) -> Fq {
        debug_assert!(self != Fq::ZERO);
        let e = sub_words(&P, &[2, 0, 0, 0]).0;
        let mut acc = Fq::ONE;
        for i in (0..256).rev() {
            acc = acc.square();
            if (e[i / 64] >> (i % 64)) & 1 == 1 {
                acc = acc.mul(self);
            }
        }
        acc
    }
}

/// `a·b mod p` for canonical `a`, `b`.
pub fn mul_mod_p(a: &U256, b: &U256) -> U256 {
    Fq::from_canonical(a)
        .mul(Fq::from_canonical(b))
        .to_canonical()
}

/// `a² mod p` for canonical `a`.
pub fn square_mod_p(a: &U256) -> U256 {
    mul_mod_p(a, a)
}

// =========================================================================
// Inputs
// =========================================================================

/// Refuses a point the call does not take: a coordinate at or above `p`, or
/// a point off the curve.
pub fn check_point(p: &Affine) -> Result<(), InputError> {
    if geq(&p.x, &P) || geq(&p.y, &P) {
        return Err(InputError::CoordinateNotBelowP);
    }
    let x = Fq::from_canonical(&p.x);
    let y = Fq::from_canonical(&p.y);
    if y.square() != x.square().mul(x).add(Fq::small(CURVE_B)) {
        return Err(InputError::OffCurve);
    }
    Ok(())
}

/// `K = q·r + k` with `0 ≤ k < r`: `(q, k)`. `q ≤ 5` since `6r > 2^256`.
pub fn reduce_scalar(scalar: &U256) -> (u8, U256) {
    let mut k = *scalar;
    let mut q = 0u8;
    while geq(&k, &R) {
        k = sub_words(&k, &R).0;
        q += 1;
    }
    (q, k)
}

/// The highest set bit of `k`, if any.
pub fn top_bit(k: &U256) -> Option<usize> {
    (0..4)
        .rev()
        .find(|&w| k[w] != 0)
        .map(|w| 64 * w + 63 - k[w].leading_zeros() as usize)
}

/// Bit `i` of `k`.
#[inline]
pub fn bit(k: &U256, i: usize) -> bool {
    (k[i / 64] >> (i % 64)) & 1 == 1
}

/// The steps a reduced scalar `k ≥ 1` takes: `bitlength + popcount − 2`.
pub fn step_count(k: &U256) -> usize {
    match top_bit(k) {
        Some(h) => h + k.iter().map(|w| w.count_ones() as usize).sum::<usize>() - 1,
        None => 0,
    }
}

/// The point and the reduced scalar a call multiplies, after its checks: the
/// point on the curve with canonical coordinates, then `K mod r ≠ 0`.
pub fn check_call(p: &Affine, scalar: &U256) -> Result<(u8, U256), InputError> {
    check_point(p)?;
    let (q, k) = reduce_scalar(scalar);
    if k == [0; 4] {
        return Err(InputError::ZeroResidue);
    }
    Ok((q, k))
}

// =========================================================================
// The ladder
// =========================================================================

#[derive(Clone, Copy)]
struct Jacobian {
    x: Fq,
    y: Fq,
    z: Fq,
}

/// `2A` (a = 0, "dbl-2009-l"), and the slope's numerator `3X²`: the affine
/// slope is the numerator over the result's `Z`.
#[inline(always)]
fn double(a: &Jacobian) -> (Jacobian, Fq) {
    let xx = a.x.square();
    let yy = a.y.square();
    let yyyy = yy.square();
    let d = a.x.add(yy).square().sub(xx).sub(yyyy).double();
    let e = xx.double().add(xx);
    let x = e.square().sub(d.double());
    let y = e.mul(d.sub(x)).sub(yyyy.double().double().double());
    let z = a.y.mul(a.z).double();
    (Jacobian { x, y, z }, e)
}

/// `A + G` for an affine `G` with `A ≠ ±G`, and the slope's numerator
/// `yG·Z³ − Y`: the affine slope is the numerator over the result's `Z`.
#[inline(always)]
fn add_affine(a: &Jacobian, gx: Fq, gy: Fq) -> (Jacobian, Fq) {
    let zz = a.z.square();
    let h = gx.mul(zz).sub(a.x);
    let n = gy.mul(a.z).mul(zz).sub(a.y);
    let hh = h.square();
    let hhh = h.mul(hh);
    let v = a.x.mul(hh);
    let x = n.square().sub(hhh).sub(v.double());
    let y = n.mul(v.sub(x)).sub(a.y.mul(hhh));
    let z = a.z.mul(h);
    (Jacobian { x, y, z }, n)
}

/// `[K]P`: the call's result, by the ladder in Jacobian coordinates with one
/// inversion. Refuses what [`check_call`] refuses.
pub fn mul(p: &Affine, scalar: &U256) -> Result<Affine, InputError> {
    let (_, k) = check_call(p, scalar)?;
    let h = top_bit(&k).expect("a nonzero residue");
    if h == 0 {
        return Ok(*p);
    }
    let gx = Fq::from_canonical(&p.x);
    let gy = Fq::from_canonical(&p.y);
    let mut acc = Jacobian {
        x: gx,
        y: gy,
        z: Fq::ONE,
    };
    for round in (0..h).rev() {
        acc = double(&acc).0;
        if bit(&k, round) {
            acc = add_affine(&acc, gx, gy).0;
        }
    }
    let zi = acc.z.inverse();
    let zz = zi.square();
    Ok(Affine {
        x: acc.x.mul(zz).to_canonical(),
        y: acc.y.mul(zz).mul(zi).to_canonical(),
    })
}

/// One step of a call's chain: what its row proves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Step {
    /// The bit `j` the step's round doubles for.
    pub round: u8,
    /// An add (`true`) or a double.
    pub add: bool,
    /// On a double, whether an add follows (bit `j` is set); `false` on an add.
    pub next_add: bool,
    /// The accumulator after the step.
    pub result: Affine,
    /// The step's slope: `3x²/(2y)` for a double, `(yP − y)/(xP − x)` for an
    /// add, of the accumulator before it.
    pub slope: U256,
}

/// The steps of `[K]P`, after the checks of [`check_call`]: none for
/// `k = 1`. The last step's result is [`mul`]'s.
pub fn ladder(p: &Affine, scalar: &U256) -> Result<Vec<Step>, InputError> {
    let mut steps = Vec::new();
    ladder_into(p, scalar, &mut steps)?;
    Ok(steps)
}

/// [`ladder`] into `steps` (cleared first), reusing its capacity.
pub fn ladder_into(p: &Affine, scalar: &U256, steps: &mut Vec<Step>) -> Result<(), InputError> {
    steps.clear();
    let (_, k) = check_call(p, scalar)?;
    let h = top_bit(&k).expect("a nonzero residue");
    if h == 0 {
        return Ok(());
    }
    let gx = Fq::from_canonical(&p.x);
    let gy = Fq::from_canonical(&p.y);
    let mut acc = Jacobian {
        x: gx,
        y: gy,
        z: Fq::ONE,
    };
    // Each step's Jacobian result, its slope numerator and the product of
    // the earlier steps' Z.
    let mut kept: Vec<(Jacobian, Fq, Fq)> = Vec::with_capacity(step_count(&k));
    let mut prefix = Fq::ONE;
    for round in (0..h).rev() {
        let set = bit(&k, round);
        let (next, numerator) = double(&acc);
        kept.push((next, numerator, prefix));
        prefix = prefix.mul(next.z);
        acc = next;
        steps.push(Step {
            round: round as u8,
            add: false,
            next_add: set,
            result: Affine {
                x: [0; 4],
                y: [0; 4],
            },
            slope: [0; 4],
        });
        if set {
            let (next, numerator) = add_affine(&acc, gx, gy);
            kept.push((next, numerator, prefix));
            prefix = prefix.mul(next.z);
            acc = next;
            steps.push(Step {
                round: round as u8,
                add: true,
                next_add: false,
                result: Affine {
                    x: [0; 4],
                    y: [0; 4],
                },
                slope: [0; 4],
            });
        }
    }
    // One inversion: 1/Z_i = (Z_0 ⋯ Z_(i−1)) · (Z_0 ⋯ Z_i)^(−1), walking back.
    let mut inverse = prefix.inverse();
    for ((point, numerator, preceding), step) in kept.iter().zip(steps.iter_mut()).rev() {
        let zi = preceding.mul(inverse);
        inverse = inverse.mul(point.z);
        let zz = zi.square();
        step.result = Affine {
            x: point.x.mul(zz).to_canonical(),
            y: point.y.mul(zz).mul(zi).to_canonical(),
        };
        step.slope = numerator.mul(zi).to_canonical();
    }
    Ok(())
}

#[cfg(test)]
#[path = "bn254_tests.rs"]
mod tests;
