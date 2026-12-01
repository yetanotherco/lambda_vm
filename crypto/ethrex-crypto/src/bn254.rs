//! Ethereum BN254 over FP254 and FP2_254. The host unit tests use arkworks for
//! individual field operations and compare the whole provider with NativeCrypto.
mod constants;
mod field;
mod pairing;
mod tower;

use constants::{FROB, SIX_X_SQUARED, TWIST_B};
use ethrex_crypto::CryptoError;
use field::{Field, Fp, Fp2};

#[derive(Clone, Copy)]
struct Affine<F> {
    x: F,
    y: F,
}

impl<F: Field> Affine<F> {
    fn infinity(&self) -> bool {
        self.x == F::ZERO && self.y == F::ZERO
    }
    fn on_curve(&self, b: &F) -> bool {
        self.infinity() || self.y.square() == self.x.square().mul(&self.x).add(b)
    }
}

impl Affine<Fp2> {
    /// Untwist, apply p-Frobenius, and twist back.
    fn psi(&self) -> Self {
        Self {
            x: self.x.conjugate().mul(&FROB[1]),
            y: self.y.conjugate().mul(&FROB[2]),
        }
    }
}

#[derive(Clone, Copy)]
struct Jacobian<F> {
    x: F,
    y: F,
    z: F,
}

impl<F: Field> Jacobian<F> {
    fn from_affine(p: &Affine<F>) -> Self {
        Self {
            x: p.x,
            y: p.y,
            z: if p.infinity() { F::ZERO } else { F::ONE },
        }
    }
    fn double(&self) -> Self {
        // dbl-2009-l, a=0. Z=0 and Y=0 both yield infinity.
        let a = self.x.square();
        let b = self.y.square();
        let c = b.square();
        let d = self.x.add(&b).square().sub(&a).sub(&c).double();
        let e = a.double().add(&a);
        let x = e.square().sub(&d.double());
        Self {
            x,
            y: e.mul(&d.sub(&x)).sub(&c.double().double().double()),
            z: self.y.mul(&self.z).double(),
        }
    }
    fn add_mixed(&self, q: &Affine<F>) -> Self {
        if q.infinity() {
            return *self;
        }
        if self.z == F::ZERO {
            return Self::from_affine(q);
        }
        let zz = self.z.square();
        let h = q.x.mul(&zz).sub(&self.x);
        let r = q.y.mul(&zz).mul(&self.z).sub(&self.y);
        if h == F::ZERO && r == F::ZERO {
            return self.double();
        }
        // h=0, r!=0 gives Z=0 (opposite points).
        let hh = h.square();
        let hhh = hh.mul(&h);
        let v = self.x.mul(&hh);
        let x = r.square().sub(&hhh).sub(&v.double());
        Self {
            x,
            y: r.mul(&v.sub(&x)).sub(&self.y.mul(&hhh)),
            z: self.z.mul(&h),
        }
    }

    fn mul(p: &Affine<F>, scalar: &[u8]) -> Self {
        let mut acc = Self {
            x: F::ZERO,
            y: F::ONE,
            z: F::ZERO,
        };
        if p.infinity() {
            return acc;
        }
        if let Some(start) = scalar.iter().position(|&v| v != 0) {
            let first = scalar[start];
            let rest = &scalar[start + 1..];
            acc = Self::from_affine(p);
            for i in (0..7 - first.leading_zeros()).rev() {
                acc = acc.double();
                if first & (1 << i) != 0 {
                    acc = acc.add_mixed(p);
                }
            }
            for byte in rest {
                for i in (0..8).rev() {
                    acc = acc.double();
                    if byte & (1 << i) != 0 {
                        acc = acc.add_mixed(p);
                    }
                }
            }
        }
        acc
    }
}

fn g1(bytes: &[u8], short: &'static str, invalid: &'static str) -> Result<Affine<Fp>, CryptoError> {
    let bytes = bytes.get(..64).ok_or(CryptoError::InvalidInput(short))?;
    let p = Affine {
        x: Fp::from_be(&bytes[..32]),
        y: Fp::from_be(&bytes[32..]),
    };
    // G1 has cofactor one.
    p.on_curve(&Fp::small(3))
        .then_some(p)
        .ok_or(CryptoError::InvalidPoint(invalid))
}

fn g2(bytes: &[u8]) -> Result<Affine<Fp2>, CryptoError> {
    let bytes = bytes
        .get(..128)
        .ok_or(CryptoError::InvalidInput("G2 must be 128 bytes"))?;
    let read = |s: &[u8]| Fp2(Fp::from_be(&s[32..]), Fp::from_be(&s[..32]));
    let q = Affine {
        x: read(&bytes[..64]),
        y: read(&bytes[64..]),
    };
    if q.infinity() {
        return Ok(q);
    }
    if q.on_curve(&TWIST_B) {
        // The same criterion as ark-bn254 0.5 g2::Config (ePrint 2022/352 §4.3).
        let s = Jacobian::mul(&q, &SIX_X_SQUARED);
        let psi = q.psi();
        let zz = s.z.square();
        if s.z != Fp2::ZERO && s.x == psi.x.mul(&zz) && s.y == psi.y.mul(&zz).mul(&s.z) {
            return Ok(q);
        }
    }
    Err(CryptoError::InvalidPoint("G2 not on BN254 curve"))
}

fn encode(p: &Affine<Fp>) -> [u8; 64] {
    let mut bytes = [0; 64];
    p.x.write_be(&mut bytes[..32]);
    p.y.write_be(&mut bytes[32..]);
    bytes
}

pub(super) fn add(a: &[u8], b: &[u8]) -> Result<[u8; 64], CryptoError> {
    let read = |s| g1(s, "G1 point must be 64 bytes", "G1 point not on curve");
    let (p, q) = (read(a)?, read(b)?);
    if p.infinity() {
        return Ok(encode(&q));
    }
    if q.infinity() {
        return Ok(encode(&p));
    }
    let (num, den) = if p.x == q.x {
        if p.y != q.y || p.y == Fp::ZERO {
            return Ok([0; 64]);
        }
        let xx = p.x.square();
        (xx.double().add(&xx), p.y.double())
    } else {
        (q.y.sub(&p.y), q.x.sub(&p.x))
    };
    let slope = num.mul(&den.inverse());
    let x = slope.square().sub(&p.x).sub(&q.x);
    Ok(encode(&Affine {
        x,
        y: slope.mul(&p.x.sub(&x)).sub(&p.y),
    }))
}

pub(super) fn mul(p: &[u8], scalar: &[u8]) -> Result<[u8; 64], CryptoError> {
    if scalar.len() < 32 {
        return Err(CryptoError::InvalidInput("invalid input length"));
    }
    let p = g1(p, "invalid input length", "G1 point not on curve")?;
    // Integer multiplication agrees with reduction modulo r since [r]P=0.
    let product = Jacobian::mul(&p, scalar);
    if product.z == Fp::ZERO {
        return Ok([0; 64]);
    }
    let zi = product.z.inverse();
    let zz = zi.square();
    Ok(encode(&Affine {
        x: product.x.mul(&zz),
        y: product.y.mul(&zz).mul(&zi),
    }))
}

pub(super) fn pairing(pairs: &[(&[u8], &[u8])]) -> Result<bool, CryptoError> {
    let mut active = Vec::new();
    for &(a, b) in pairs {
        let p = g1(a, "G1 must be 64 bytes", "G1 not on BN254 curve")?;
        let q = g2(b)?;
        if !p.infinity() && !q.infinity() {
            active.push(pairing::Pair::new(p, q));
        }
    }
    Ok(active.is_empty() || pairing::check(&mut active))
}
