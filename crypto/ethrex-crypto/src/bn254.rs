//! Ethereum BN254 over FP254 and FP2_254. The host unit tests use arkworks for
//! individual field operations and compare the whole provider with NativeCrypto.
//!
//! LEVM checks every coordinate below `p` before it calls the provider
//! (EIP-196/197); here, as in `NativeCrypto`'s default, a coordinate is
//! reduced modulo `p` before the infinity and curve checks. A direct caller
//! that skips LEVM's check gets the reduced point, not a refusal. The inputs
//! are read at their EVM widths (64, 128 and 32 bytes); bytes past them are
//! ignored, as by `NativeCrypto`.
mod constants;
mod field;
mod pairing;
mod tower;

use crate::curve::{Affine, Field};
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
        // Exact on the whole twist: ψ − [6x²] has degree p − 6x² = r and is
        // separable, so its kernel is exactly G2.
        if q.mul_sparse(&SIX_X_SQUARED) == q.psi() {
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
    Ok(encode(&p.add(&q)))
}

/// Split k = a + λb modulo the group order. The image of P under λ is
/// (βx, y). Two base-four digits index one joint multiple, so both
/// half-length scalars share their doublings and each window takes one add.
fn mul_glv(p: Affine<Fp>, scalar: &[u8]) -> Affine<Fp> {
    use ark_bn254::{g1::Config, Fr};
    use ark_ec::scalar_mul::glv::GLVConfig;
    use ark_ff::{BigInteger, PrimeField};

    let ((a_positive, a), (b_positive, b)) =
        Config::scalar_decomposition(Fr::from_be_bytes_mod_order(scalar));
    let beta = Fp(Config::ENDO_COEFFS[0].into_bigint().0);
    let q = Affine {
        x: p.x.mul(&beta),
        y: if b_positive { p.y } else { p.y.neg() },
    };
    let p = Affine {
        x: p.x,
        y: if a_positive { p.y } else { p.y.neg() },
    };

    let mut table = [Affine::IDENTITY; 16];
    table[1] = p;
    table[4] = q;
    for i in 2..4 {
        table[i] = table[i - 1].add(&p);
        table[4 * i] = table[4 * (i - 1)].add(&q);
    }
    for i in 1..4 {
        for j in 1..4 {
            table[4 * i + j] = table[4 * i].add(&table[j]);
        }
    }

    let (a, b) = (a.into_bigint(), b.into_bigint());
    let windows = a.num_bits().max(b.num_bits()).div_ceil(2);
    let mut acc = Affine::IDENTITY;
    for window in (0..windows as usize).rev() {
        let shift = 2 * (window % 32);
        let digit = |k: &[u64; 4]| ((k[window / 32] >> shift) & 3) as usize;
        let multiple = &table[4 * digit(&b.0) + digit(&a.0)];
        acc = acc.double().double().add(multiple);
    }
    acc
}

/// `[K]P` by the bn254 multiplication call (`ECALL −17`) for a 32-byte
/// scalar. `p` passed `g1`: on the curve, its coordinates reduced. The call
/// takes a finite point and a scalar not `≡ 0 (mod r)`, so infinity and the
/// six multiples of `r` below `2^256` are answered here, with infinity; every
/// other input is one call on aligned copies.
#[cfg(all(feature = "bn254-mul-call", target_arch = "riscv64"))]
fn mul_call(p: Affine<Fp>, scalar: &[u8]) -> Affine<Fp> {
    use lambda_vm_syscalls::bn254::{g1_mul, is_zero_residue};
    let mut k = [0u64; 4];
    for (word, chunk) in k.iter_mut().zip(scalar[..32].rchunks_exact(8)) {
        *word = u64::from_be_bytes(chunk.try_into().unwrap());
    }
    if p.infinity() || is_zero_residue(&k) {
        return Affine::IDENTITY;
    }
    let (x, y) = (p.x.0, p.y.0);
    let r = g1_mul(&[x[0], x[1], x[2], x[3], y[0], y[1], y[2], y[3]], &k);
    Affine {
        x: Fp([r[0], r[1], r[2], r[3]]),
        y: Fp([r[4], r[5], r[6], r[7]]),
    }
}

pub(super) fn mul(p: &[u8], scalar: &[u8]) -> Result<[u8; 64], CryptoError> {
    if scalar.len() < 32 {
        return Err(CryptoError::InvalidInput("invalid input length"));
    }
    let p = g1(p, "invalid input length", "G1 point not on curve")?;
    #[cfg(all(feature = "bn254-mul-call", target_arch = "riscv64"))]
    if scalar.len() == 32 {
        return Ok(encode(&mul_call(p, scalar)));
    }
    // A joint multiplication takes about 200 point operations. Shorter
    // scalars can already fit that budget with the four-bit window. Direct
    // provider calls with more than 32 bytes keep the full integer path.
    let product = if scalar.len() == 32 && scalar[..8].iter().any(|&b| b != 0) && !p.infinity() {
        mul_glv(p, scalar)
    } else {
        p.mul(scalar)
    };
    Ok(encode(&product))
}

pub(super) fn pairing(pairs: &[(&[u8], &[u8])]) -> Result<bool, CryptoError> {
    let mut active = Vec::new();
    let read_g1 = |bytes: &[u8]| g1(bytes, "G1 must be 64 bytes", "G1 not on BN254 curve");
    let mut terms = pairs.iter().peekable();
    while let Some(&(a, b)) = terms.next() {
        let mut p = read_g1(a)?;
        let q = g2(b)?;
        // e(P,Q)e(S,Q) = e(P+S,Q). Only reuse a validated G2 encoding.
        // The provider ignores any bytes beyond its 128-byte G2 input.
        let encoded = &b[..128];
        while let Some(&(next, _)) = terms.next_if(|(_, next_q)| next_q.get(..128) == Some(encoded))
        {
            let next = read_g1(next)?;
            if !q.infinity() {
                p = p.add(&next);
            }
        }
        if !p.infinity() && !q.infinity() {
            active.push(pairing::Pair::new(p, q));
        }
    }
    Ok(active.is_empty() || pairing::check(&mut active))
}
