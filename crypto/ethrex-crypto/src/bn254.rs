//! Ethereum BN254 over FP254 and FP2_254. The host unit tests use arkworks for
//! individual field operations and compare the whole provider with NativeCrypto.
//!
//! LEVM checks every coordinate below `p` before it calls the provider
//! (EIP-196/197), and the provider checks again: a coordinate at or above
//! `p` is refused (`InvalidPoint`), not reduced as by `NativeCrypto`'s
//! default, so a direct caller that skips LEVM's check gets the refusal the
//! EIPs require. The inputs are read at their EVM widths (64, 128 and 32
//! bytes); bytes past them are ignored, as by `NativeCrypto`.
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

/// A coordinate at or above `p`.
const UNREDUCED: CryptoError = CryptoError::InvalidPoint("coordinate not below the field modulus");

fn g1(bytes: &[u8], short: &'static str, invalid: &'static str) -> Result<Affine<Fp>, CryptoError> {
    let bytes = bytes.get(..64).ok_or(CryptoError::InvalidInput(short))?;
    let read = |s: &[u8]| Fp::from_be(s).ok_or(UNREDUCED);
    let p = Affine {
        x: read(&bytes[..32])?,
        y: read(&bytes[32..])?,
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
    let fp = |s: &[u8]| Fp::from_be(s).ok_or(UNREDUCED);
    let read = |s: &[u8]| Ok::<_, CryptoError>(Fp2(fp(&s[32..])?, fp(&s[..32])?));
    let q = Affine {
        x: read(&bytes[..64])?,
        y: read(&bytes[64..])?,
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

/// `[K]P` by the bn254 multiplication call (`ECALL −17`) for a 32-byte
/// scalar. `p` passed `g1`: on the curve, its coordinates below `p`. The call
/// takes a finite point and a scalar not `≡ 0 (mod r)`, so infinity and the
/// six multiples of `r` below `2^256` are answered here, with infinity; every
/// other input is one call on aligned copies.
#[cfg(target_arch = "riscv64")]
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
    // Every multiplication is one call. ecMul passes 32 bytes; a longer
    // scalar (a direct caller's) is first reduced modulo r, as by
    // `NativeCrypto`: G1 has order r.
    #[cfg(target_arch = "riscv64")]
    {
        use ark_ff::{BigInteger, PrimeField};
        let reduced;
        let scalar = if scalar.len() == 32 {
            scalar
        } else {
            reduced = ark_bn254::Fr::from_be_bytes_mod_order(scalar)
                .into_bigint()
                .to_bytes_be();
            &reduced[..]
        };
        Ok(encode(&mul_call(p, scalar)))
    }
    // The host's reference: the integer double-and-add.
    #[cfg(not(target_arch = "riscv64"))]
    Ok(encode(&p.mul(scalar)))
}

pub(crate) use tower::Witness;

pub(super) fn pairing(
    pairs: &[(&[u8], &[u8])],
    witness: Option<&Witness>,
) -> Result<bool, CryptoError> {
    let mut active = active_pairs(pairs)?;
    Ok(active.is_empty() || pairing::check(&mut active, witness))
}

fn active_pairs(pairs: &[(&[u8], &[u8])]) -> Result<Vec<pairing::Pair>, CryptoError> {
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
    Ok(active)
}

#[cfg(all(
    not(target_arch = "riscv64"),
    any(test, feature = "pairing-witness-host")
))]
pub(crate) fn raw_pairing(
    pairs: &[(&[u8], &[u8])],
    witness: Option<&Witness>,
) -> Result<Option<ark_bn254::Fq12>, CryptoError> {
    let mut active = active_pairs(pairs)?;
    Ok((!active.is_empty())
        .then(|| pairing::miller(&mut active, witness.map(|witness| &witness.root)).to_ark()))
}

#[cfg(all(
    not(target_arch = "riscv64"),
    any(test, feature = "pairing-witness-host")
))]
pub(crate) use constants::X;

#[cfg(test)]
pub(crate) fn accepts_folded(pairs: &[(&[u8], &[u8])], witness: &Witness) -> bool {
    witness.accepts(&pairing::miller(
        &mut active_pairs(pairs).unwrap(),
        Some(&witness.root),
    ))
}
