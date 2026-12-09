//! Construct GP2 advice from the guest's exact unconjugated Miller products.
use std::sync::OnceLock;

use ark_ff::{BigInt, Field, PrimeField, Zero};
use ethrex_crypto::CryptoError;
use num_bigint::BigUint;

use crate::bls::{G1Bytes, G2Bytes};
use crate::pairing_advice::PAYLOAD_LEN;
use crate::{bls_fast, bn254, kzg_fast};

type Payload = [u8; PAYLOAD_LEN];

fn root_power(p: &BigUint, r: &BigUint, lambda: &BigUint) -> Vec<u64> {
    let k = (p.pow(6) + 1u32) / r;
    let inverse = lambda.modinv(&k).expect("lambda is invertible modulo k");
    (k - inverse).to_u64_digits()
}

struct BnExponents {
    root: Vec<u64>,
    closing: Vec<u64>,
}

fn bn_exponents() -> &'static BnExponents {
    static EXPONENTS: OnceLock<BnExponents> = OnceLock::new();
    EXPONENTS.get_or_init(|| {
        let p = BigUint::from(ark_bn254::Fq::MODULUS);
        let r = BigUint::from(ark_bn254::Fr::MODULUS);
        let lambda = p.pow(3) - p.pow(2) + &p + BigUint::from(bn254::X) * 6u32 + 2u32;
        BnExponents {
            root: root_power(&p, &r, &lambda),
            closing: lambda.to_u64_digits(),
        }
    })
}

fn bls_root_power() -> &'static [u64] {
    static POWER: OnceLock<Vec<u64>> = OnceLock::new();
    POWER.get_or_init(|| {
        let p = BigUint::from(ark_bls12_381::Fq::MODULUS);
        let r = BigUint::from(ark_bls12_381::Fr::MODULUS);
        let lambda = &p + kzg_fast::X_ABS;
        root_power(&p, &r, &lambda)
    })
}

fn write_field<F: PrimeField>(dst: &mut [u8], field: F) {
    for (chunk, word) in dst.chunks_exact_mut(8).zip(field.into_bigint().as_ref()) {
        chunk.copy_from_slice(&word.to_le_bytes());
    }
}

/// Call after native GP2 reports success. The guest's merge can make a
/// successful product trivial, in which case there is no record.
pub fn bn254_witness(pairs: &[(&[u8], &[u8])]) -> Result<Option<Payload>, CryptoError> {
    let Some(f) = bn254::raw_pairing(pairs, None)? else {
        return Ok(None);
    };
    let exponents = bn_exponents();
    let c = f.pow(&exponents.root);
    let w = f * c.pow(&exponents.closing);
    if !w.c1.is_zero() || w.c0.is_zero() {
        return Err(CryptoError::VerificationFailed);
    }
    let mut payload = [0; PAYLOAD_LEN];
    for (bytes, coeff) in payload.chunks_exact_mut(64).zip([
        c.c0.c0, c.c0.c1, c.c0.c2, c.c1.c0, c.c1.c1, c.c1.c2, w.c0.c0, w.c0.c1, w.c0.c2,
    ]) {
        write_field(&mut bytes[..32], coeff.c0);
        write_field(&mut bytes[32..], coeff.c1);
    }
    Ok(Some(payload))
}

fn bls_field(coeffs: kzg_fast::Fp12) -> ark_bls12_381::Fq12 {
    use ark_bls12_381::{Fq, Fq12, Fq2, Fq6};
    let [a, b, c, d, e, f] = coeffs.map(|[re, im]| {
        Fq2::new(
            Fq::from_bigint(BigInt(re)).unwrap(),
            Fq::from_bigint(BigInt(im)).unwrap(),
        )
    });
    Fq12::new(Fq6::new(a, c, e), Fq6::new(b, d, f))
}

fn bls_payload(coeffs: kzg_fast::Fp12) -> Result<Payload, CryptoError> {
    let f = bls_field(coeffs);
    let c = f.pow(bls_root_power());
    let mut frob = c;
    frob.frobenius_map_in_place(1);
    let w = f * frob * c.pow([kzg_fast::X_ABS]);
    if !w.c1.is_zero() || w.c0.is_zero() {
        return Err(CryptoError::VerificationFailed);
    }
    let mut payload = [0; PAYLOAD_LEN];
    for (bytes, coeff) in payload
        .chunks_exact_mut(96)
        .zip([c.c0.c0, c.c1.c0, c.c0.c1, c.c1.c1, c.c0.c2, c.c1.c2])
    {
        write_field(&mut bytes[..48], coeff.c0);
        write_field(&mut bytes[48..], coeff.c1);
    }
    Ok(payload)
}

/// Call after native GP2 reports success.
pub fn bls_witness(pairs: &[(G1Bytes, G2Bytes)]) -> Result<Option<Payload>, CryptoError> {
    bls_fast::raw_pairing(pairs, None)?
        .map(bls_payload)
        .transpose()
}

/// Call after native GP2 reports success. The raw product retains the
/// Jacobian scale of the guest's first G1 point.
pub fn kzg_witness(
    commitment: &[u8; 48],
    z: &[u8; 32],
    y: &[u8; 32],
    proof: &[u8; 48],
) -> Result<Option<Payload>, CryptoError> {
    kzg_fast::raw_kzg_pairing(commitment, z, y, proof, None)?
        .map(bls_payload)
        .transpose()
}

#[cfg(test)]
#[path = "tests/pairing_witness_tests.rs"]
mod tests;
