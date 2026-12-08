//! Fp6 = Fp2[v]/(v³−ξ), Fp12 = Fp6[w]/(w²−v), ξ = 9+u.
//! All coefficients are ordinary residues and every Fp2 operation is a single call.
use super::constants::{FROB, MODULUS, X};
use super::field::{Fp, Fp2};
use crate::curve::Field;

const XI: Fp2 = Fp2(Fp::small(9), Fp::ONE);

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Fp6(Fp2, Fp2, Fp2);

impl Fp6 {
    const ZERO: Self = Self(Fp2::ZERO, Fp2::ZERO, Fp2::ZERO);

    fn add(&self, b: &Self) -> Self {
        Self(self.0.add(&b.0), self.1.add(&b.1), self.2.add(&b.2))
    }
    fn sub(&self, b: &Self) -> Self {
        Self(self.0.sub(&b.0), self.1.sub(&b.1), self.2.sub(&b.2))
    }
    fn neg(&self) -> Self {
        Self(self.0.neg(), self.1.neg(), self.2.neg())
    }
    fn times_v(&self) -> Self {
        Self(self.2.mul(&XI), self.0, self.1)
    }
    fn scale(&self, k: &Fp2) -> Self {
        Self(self.0.mul(k), self.1.mul(k), self.2.mul(k))
    }
    fn mul(&self, b: &Self) -> Self {
        Self(
            self.1
                .mul(&b.2)
                .add(&self.2.mul(&b.1))
                .mul(&XI)
                .add(&self.0.mul(&b.0)),
            self.0
                .mul(&b.1)
                .add(&self.1.mul(&b.0))
                .add(&self.2.mul(&b.2).mul(&XI)),
            self.0
                .mul(&b.2)
                .add(&self.1.mul(&b.1))
                .add(&self.2.mul(&b.0)),
        )
    }
    fn mul_01(&self, b0: &Fp2, b1: &Fp2) -> Self {
        Self(
            self.0.mul(b0).add(&self.2.mul(b1).mul(&XI)),
            self.0.mul(b1).add(&self.1.mul(b0)),
            self.1.mul(b1).add(&self.2.mul(b0)),
        )
    }
    fn inverse(&self) -> Self {
        let a = self.0.square().sub(&XI.mul(&self.1.mul(&self.2)));
        let b = self.2.square().mul(&XI).sub(&self.0.mul(&self.1));
        let c = self.1.square().sub(&self.0.mul(&self.2));
        let norm = self
            .0
            .mul(&a)
            .add(&self.2.mul(&b).add(&self.1.mul(&c)).mul(&XI));
        let inv = norm.inverse();
        Self(a.mul(&inv), b.mul(&inv), c.mul(&inv))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Fp12(Fp6, Fp6);

#[derive(Clone, Copy)]
pub(crate) struct Witness {
    pub(super) root: Fp12,
    scale: Fp6,
}

impl Witness {
    pub(crate) fn decode(bytes: &[u8; crate::pairing_advice::PAYLOAD_LEN]) -> Option<Self> {
        let mut coeffs = [Fp2::ZERO; 9];
        for (coeff, bytes) in coeffs.iter_mut().zip(bytes.chunks_exact(64)) {
            let field = |bytes| crate::pairing_advice::decode_field(bytes, &MODULUS).map(Fp);
            *coeff = Fp2(field(&bytes[..32])?, field(&bytes[32..])?);
        }
        let [a0, a1, a2, b0, b1, b2, w0, w1, w2] = coeffs;
        let root = Fp12(Fp6(a0, a1, a2), Fp6(b0, b1, b2));
        let scale = Fp6(w0, w1, w2);
        (!root.is_zero() && scale != Fp6::ZERO).then_some(Self { root, scale })
    }

    pub(super) fn accepts(&self, folded: &Fp12) -> bool {
        let p = self.root.frob();
        let p2 = p.frob();
        let p3 = p2.frob();
        // F·c^(6u+2+p+p³) = w·c^(p²), with c and w nonzero.
        folded.mul(&p).mul(&p3) == Fp12(p2.0.mul(&self.scale), p2.1.mul(&self.scale))
    }
}

impl Fp12 {
    #[cfg(all(
        not(target_arch = "riscv64"),
        any(test, feature = "pairing-witness-host")
    ))]
    pub(super) fn to_ark(self) -> ark_bn254::Fq12 {
        let convert = |Fp6(a, b, c)| ark_bn254::Fq6::new(a.to_ark(), b.to_ark(), c.to_ark());
        ark_bn254::Fq12::new(convert(self.0), convert(self.1))
    }

    fn is_zero(&self) -> bool {
        self.0 == Fp6::ZERO && self.1 == Fp6::ZERO
    }

    pub const ONE: Self = Self(
        Fp6(Fp2::ONE, Fp2::ZERO, Fp2::ZERO),
        Fp6(Fp2::ZERO, Fp2::ZERO, Fp2::ZERO),
    );

    pub(super) fn mul(&self, b: &Self) -> Self {
        let aa = self.0.mul(&b.0);
        let bb = self.1.mul(&b.1);
        Self(
            aa.add(&bb.times_v()),
            self.0.add(&self.1).mul(&b.0.add(&b.1)).sub(&aa).sub(&bb),
        )
    }
    pub fn square(&self) -> Self {
        let ab = self.0.mul(&self.1);
        Self(
            self.0
                .add(&self.1)
                .mul(&self.0.add(&self.1.times_v()))
                .sub(&ab)
                .sub(&ab.times_v()),
            ab.add(&ab),
        )
    }
    /// Multiply by c0 + (c3+c4*v)*w for the BN254 D-twist.
    pub fn mul_line(&self, c0: &Fp2, c3: &Fp2, c4: &Fp2) -> Self {
        let aa = self.0.scale(c0);
        let bb = self.1.mul_01(c3, c4);
        Self(
            aa.add(&bb.times_v()),
            self.0
                .add(&self.1)
                .mul_01(&c0.add(c3), c4)
                .sub(&aa)
                .sub(&bb),
        )
    }
    fn conjugate(&self) -> Self {
        Self(self.0, self.1.neg())
    }
    pub(super) fn inverse(&self) -> Self {
        let k = self
            .0
            .mul(&self.0)
            .sub(&self.1.mul(&self.1).times_v())
            .inverse();
        Self(self.0.mul(&k), self.1.mul(&k).neg())
    }
    fn frob(&self) -> Self {
        let Self(Fp6(a0, a1, a2), Fp6(b0, b1, b2)) = self;
        let coeff = |f: &Fp2, k: usize| f.conjugate().mul(&FROB[k - 1]);
        Self(
            Fp6(a0.conjugate(), coeff(a1, 2), coeff(a2, 4)),
            Fp6(coeff(b0, 1), coeff(b1, 3), coeff(b2, 5)),
        )
    }
    /// Granger–Scott squaring after the easy final exponent.
    fn cyclotomic_square(&self) -> Self {
        let Self(Fp6(a0, a1, a2), Fp6(b0, b1, b2)) = self;
        let sq4 = |a: &Fp2, b: &Fp2| (a.square().add(&XI.mul(&b.square())), a.mul(b).double());
        let minus = |t: Fp2, r: &Fp2| t.sub(r).double().add(&t);
        let plus = |t: Fp2, r: &Fp2| t.add(r).double().add(&t);
        let (a, b) = sq4(a0, b1);
        let (c, d) = sq4(b0, a2);
        let (e, f) = sq4(a1, b2);
        Self(
            Fp6(minus(a, a0), minus(c, a1), minus(e, a2)),
            Fp6(plus(f.mul(&XI), b0), plus(b, b1), plus(d, b2)),
        )
    }
    fn exp_x(&self) -> Self {
        let mut a = *self;
        for bit in (0..X.ilog2()).rev() {
            a = a.cyclotomic_square();
            if (X >> bit) & 1 != 0 {
                a = a.mul(self);
            }
        }
        a
    }
    pub(super) fn is_pairing_one(&self) -> bool {
        !self.is_zero() && self.final_exponent() == Self::ONE
    }

    fn final_exponent(&self) -> Self {
        let t = self.conjugate().mul(&self.inverse());
        let m = t.frob().frob().mul(&t); // (p^6-1)(p²+1)
        let x = m.exp_x();
        let xx = x.exp_x();
        let xxx = xx.exp_x();
        let p = m.frob();
        let pp = p.frob();
        let y1 = p.mul(&pp).mul(&pp.frob());
        let y2 = m.conjugate();
        let y3 = xx.frob().frob();
        let y4 = x.frob().conjugate();
        let y5 = x.mul(&xx.frob()).conjugate();
        let y6 = xx.conjugate();
        let y7 = xxx.mul(&xxx.frob()).conjugate();
        // y1*y2²*y3⁶*y4¹²*y5¹⁸*y6³⁰*y7³⁶ = m^((p⁴−p²+1)/r).
        let a = y7.cyclotomic_square().mul(&y5).mul(&y6);
        let b = a
            .mul(&y4)
            .mul(&y6)
            .cyclotomic_square()
            .mul(&a.mul(&y3))
            .cyclotomic_square();
        b.mul(&y2).cyclotomic_square().mul(&b.mul(&y1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bn254::constants::{ATE_DIGITS, HALF, MODULUS, SIX_X_SQUARED, TWIST_B};
    use ark_bn254::{Fq, Fq12, Fq2, Fq6, Fr};
    use ark_ff::{BigInt, Field as ArkField, PrimeField};
    use num_bigint::BigUint;

    fn ark(v: Fp2) -> Fq2 {
        let canonical = |f: Fp| Fq::from_bigint(BigInt(f.0)).unwrap();
        Fq2::new(canonical(v.0), canonical(v.1))
    }

    #[test]
    fn zero_miller_product_cannot_pass_either_check() {
        let zero = Fp12(Fp6::ZERO, Fp6::ZERO);
        let witness = Witness {
            root: Fp12::ONE,
            scale: Fp12::ONE.0,
        };
        assert!(!zero.is_pairing_one());
        assert!(!witness.accepts(&zero));
    }

    #[test]
    fn bn254_constants_and_full_final_exponent() {
        let p = BigUint::from(Fq::MODULUS);
        let r = BigUint::from(Fr::MODULUS);
        assert_eq!(MODULUS, Fq::MODULUS.0);
        assert_eq!(u128::from_be_bytes(SIX_X_SQUARED), 6 * u128::from(X).pow(2));
        let ate = ATE_DIGITS
            .iter()
            .fold(1i128, |a, &bit| 2 * a + i128::from(bit));
        assert_eq!(ate, 6 * i128::from(X) + 2);
        assert_eq!(ark(TWIST_B) * ark(XI), Fq2::from(3));
        assert_eq!(ark(HALF) * Fq2::from(2), Fq2::ONE);
        for (i, factor) in FROB.iter().enumerate() {
            let exponent = ((&p - 1u32) * (i + 1) as u32) / 6u32;
            assert_eq!(ark(*factor), ark(XI).pow(exponent.to_u64_digits()));
        }

        let exponent = (p.pow(12) - 1u32) / r;
        let convert = |s: Fp6| Fq6::new(ark(s.0), ark(s.1), ark(s.2));
        let convert12 = |f: Fp12| Fq12::new(convert(f.0), convert(f.1));
        for seed in [3u64, 101] {
            let coeff = |i: u64| Fp2(Fp::small(seed + i), Fp::small(seed * i + 2));
            let f = Fp12(
                Fp6(coeff(1), coeff(2), coeff(3)),
                Fp6(coeff(4), coeff(5), coeff(6)),
            );
            assert_eq!(
                convert12(f.final_exponent()),
                convert12(f).pow(exponent.to_u64_digits())
            );
        }
    }
}
