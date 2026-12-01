//! Ethereum BN254 over FP254 and FP2_254. The host unit tests use arkworks for
//! individual field operations and compare the whole provider with NativeCrypto.
mod constants;
mod field;
mod pairing;
mod tower;

use crate::curve::{Affine, Field, Jacobian};
use constants::{FROB, SIX_X_SQUARED, TWIST_B};
use ethrex_crypto::CryptoError;
use field::{Fp, Fp2};

impl Affine<Fp2> {
    /// Untwist, apply p-Frobenius, and twist back.
    fn psi(&self) -> Self {
        Self {
            x: self.x.conjugate().mul(&FROB[1]),
            y: self.y.conjugate().mul(&FROB[2]),
        }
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
