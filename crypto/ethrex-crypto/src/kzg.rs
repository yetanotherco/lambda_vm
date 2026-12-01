//! KZG point evaluation (EIP-4844, precompile `0x0a`) in software over arkworks
//! BLS12-381: `verify_kzg_proof` of the consensus specs' polynomial commitments
//! (deneb), for the mainnet trusted setup.
//!
//! The check needs one point of the setup, `[τ]G2`, which is a constant here
//! ([`TAU_G2`]); the setup's other points are never used by the precompile.
//!
//! The precompile (ethrex's levm) checks the input length and the versioned hash
//! before calling this, and turns every error and a failed verification alike into
//! the same precompile failure; only `Ok(())` succeeds.

use ark_bls12_381::{Bls12_381, Config, Fq, Fq12, Fq2, Fr, G1Affine, G1Projective, G2Affine};
use ark_ec::bls12::{Bls12Config, G2Prepared};
use ark_ec::pairing::{MillerLoopOutput, Pairing};
use ark_ec::{AffineRepr, CurveGroup};
use ark_ff::{BigInt, BitIteratorBE, CyclotomicMultSubgroup, Field, One, PrimeField};
use ark_serialize::CanonicalDeserialize;
use ethrex_crypto::CryptoError;
use std::sync::OnceLock;

type PreparedG2 = G2Prepared<Config>;
static PREPARED_G2: OnceLock<Option<[PreparedG2; 2]>> = OnceLock::new();

/// `[τ]G2` of the mainnet KZG trusted setup (`KZG_SETUP_G2_MONOMIAL[1]`), as
/// affine coordinates `(x.c0, x.c1, y.c0, y.c1)`, each 48 bytes big-endian.
/// `TAU_G2_COMPRESSED` (tests only) is the setup's own encoding of the same point;
/// a host test decompresses it and checks the two agree and that the point is in G2.
const TAU_G2: [[u8; 48]; 4] = [
    hex48("185cbfee53492714734429b7b38608e23926c911cceceac9a36851477ba4c60b087041de621000edc98edada20c1def2"),
    hex48("15bfd7dd8cdeb128843bc287230af38926187075cbfbefa81009a2ce615ac53d2914e5870cb452d2afaaab24f3499f72"),
    hex48("014353bdb96b626dd7d5ee8599d1fca2131569490e28de18e82451a496a9c9794ce26d105941f383ee689bfbbb832a99"),
    hex48("1666c54b0a32529503432fcae0181b4bef79de09fc63671fda5ed1ba9bfa07899495346f3d7ac9cd23048ef30d0a154f"),
];

/// `KZG_SETUP_G2_MONOMIAL[1]` as the trusted setup file writes it (compressed, the
/// 4,100th line of c-kzg-4844's `trusted_setup.txt`, sha256 d39b9f2d…f26b7).
#[cfg(test)]
pub(crate) const TAU_G2_COMPRESSED: &str = "b5bfd7dd8cdeb128843bc287230af38926187075cbfbefa81009a2ce615ac53d2914e5870cb452d2afaaab24f3499f72185cbfee53492714734429b7b38608e23926c911cceceac9a36851477ba4c60b087041de621000edc98edada20c1def2";

/// Whether `proof` shows that the polynomial committed to by `commitment` takes
/// the value `y` at `z` (all four encoded as the precompile passes them).
///
/// - `z` and `y` are scalars, 32 bytes big-endian, each below the BLS12-381
///   group order `r` (else `InvalidInput`).
/// - `commitment` and `proof` are compressed G1 points (the ZCash encoding the
///   specs use): the compression flag set, the point at infinity only as `0xc0`
///   followed by zeros, otherwise a canonical x of a curve point whose y the sort
///   flag selects, and that point in the order-`r` subgroup (else `InvalidPoint`).
///   The point at infinity is a valid commitment and a valid proof.
///
/// The specs check `e(C − [y]G1, −G2) · e(π, [τ]G2 − [z]G2) = 1`. This checks the
/// same equation with the scalar moved into G1, where it is cheaper:
/// `e(π, [τ − z]G2) = e(π, [τ]G2) · e([z]π, −G2)` by bilinearity, so the
/// equation is `e(C − [y]G1 + [z]π, −G2) · e(π, [τ]G2) = 1`. Both points are in
/// G1 (checked above), so the two forms agree on every input.
///
/// A failed check is `VerificationFailed`.
/// The guest uses VM field calls when the work area and constants fit the call ABI.
pub(crate) fn verify_kzg_proof(
    commitment: &[u8; 48],
    z: &[u8; 32],
    y: &[u8; 32],
    proof: &[u8; 48],
) -> Result<(), CryptoError> {
    #[cfg(target_arch = "riscv64")]
    if let Some(answer) = crate::kzg_fast::verify_kzg_proof(commitment, z, y, proof) {
        return answer;
    }
    let answer = verify_in_software(commitment, z, y, proof);
    #[cfg(all(test, not(target_arch = "riscv64")))]
    {
        let fast = crate::kzg_fast::verify_kzg_proof(commitment, z, y, proof)
            .expect("the host's work area is inside one window");
        assert_eq!(
            format!("{fast:?}"),
            format!("{answer:?}"),
            "the field-call check and the software check disagree"
        );
    }
    answer
}

/// KZG verification over arkworks with cached line coefficients for the two G2 points.
pub(crate) fn verify_in_software(
    commitment: &[u8; 48],
    z: &[u8; 32],
    y: &[u8; 32],
    proof: &[u8; 48],
) -> Result<(), CryptoError> {
    let commitment = g1_from_compressed(commitment)?;
    let z = scalar_from_be(z).ok_or(CryptoError::InvalidInput("z is not below r"))?;
    let y = scalar_from_be(y).ok_or(CryptoError::InvalidInput("y is not below r"))?;
    let proof = g1_from_compressed(proof)?;

    // C − [y]G1 + [z]π, the products in projective form (GLV in G1).
    let lhs: G1Projective =
        commitment.into_group() - G1Affine::generator().into_group() * y + proof.into_group() * z;
    let prepared = PREPARED_G2
        .get_or_init(|| tau_g2().map(|tau| [(-G2Affine::generator()).into(), tau.into()]))
        .as_ref()
        .ok_or_else(|| CryptoError::Other("the [tau]G2 constant is not a field point".into()))?;
    let product = fixed_g2_miller_loop([lhs.into_affine(), proof], prepared);
    // `final_exponentiation` is `None` only when the Miller loop's product is zero,
    // which no pair of group elements produces; read it as a failed check, as the
    // product's exponentiation (zero) would be.
    let verified = Bls12_381::final_exponentiation(product).is_some_and(|gt| gt.0.is_one());
    if verified {
        Ok(())
    } else {
        Err(CryptoError::VerificationFailed)
    }
}

/// Arkworks' BLS12 Miller loop for the two fixed, nonzero G2 points. Borrow their
/// line tables so each guest run prepares and allocates them only once. The
/// general arkworks entry point takes ownership of its line tables.
fn fixed_g2_miller_loop(
    [lhs, proof]: [G1Affine; 2],
    prepared: &[PreparedG2; 2],
) -> MillerLoopOutput<Bls12_381> {
    let pairs = [
        lhs.xy().map(|xy| (xy, &prepared[0].ell_coeffs)),
        proof.xy().map(|xy| (xy, &prepared[1].ell_coeffs)),
    ];
    let mut product = Fq12::one();
    if pairs.iter().all(Option::is_none) {
        return MillerLoopOutput(product);
    }

    let mut line = 0;
    for bit in BitIteratorBE::without_leading_zeros(Config::X).skip(1) {
        product.square_in_place();
        // A doubling line, followed by an addition line when the bit is set.
        for _ in 0..=usize::from(bit) {
            for &((x, y), coefficients) in pairs.iter().flatten() {
                let (c0, mut c1, mut c2) = coefficients[line];
                // Line evaluation for BLS12-381's M-type twist.
                c1.mul_assign_by_fp(&x);
                c2.mul_assign_by_fp(&y);
                product.mul_by_014(&c0, &c1, &c2);
            }
            line += 1;
        }
    }
    if Config::X_IS_NEGATIVE {
        product.cyclotomic_inverse_in_place();
    }
    MillerLoopOutput(product)
}

/// A compressed G1 point of a commitment or a proof (see [`verify_kzg_proof`]):
/// arkworks' checked decoding, which applies the ZCash flags, takes the square
/// root, and checks the subgroup.
fn g1_from_compressed(bytes: &[u8; 48]) -> Result<G1Affine, CryptoError> {
    G1Affine::deserialize_compressed(&bytes[..])
        .map_err(|_| CryptoError::InvalidPoint("not a compressed G1 point in the subgroup"))
}

/// A 32-byte big-endian scalar, `None` unless it is below `r`.
pub(crate) fn scalar_from_be(bytes: &[u8; 32]) -> Option<Fr> {
    Fr::from_bigint(BigInt::new(be_limbs::<4>(bytes)))
}

/// `[τ]G2` from [`TAU_G2`]. Each coordinate is below the field modulus (a host test
/// checks the point), so the conversions never fail. Any failure propagates to
/// the precompile, since the pairing check requires the actual setup point.
pub(crate) fn tau_g2() -> Option<G2Affine> {
    let fq = |bytes: &[u8; 48]| Fq::from_bigint(BigInt::new(be_limbs::<6>(bytes)));
    let x = Fq2::new(fq(&TAU_G2[0])?, fq(&TAU_G2[1])?);
    let y = Fq2::new(fq(&TAU_G2[2])?, fq(&TAU_G2[3])?);
    Some(G2Affine::new_unchecked(x, y))
}

/// `N` little-endian 64-bit limbs of a `8 * N`-byte big-endian integer.
pub(crate) fn be_limbs<const N: usize>(bytes: &[u8]) -> [u64; N] {
    core::array::from_fn(|i| {
        let end = bytes.len() - 8 * i;
        let mut limb = [0u8; 8];
        limb.copy_from_slice(&bytes[end - 8..end]);
        u64::from_be_bytes(limb)
    })
}

/// 48 bytes from 96 hex digits (a compile-time constant).
const fn hex48(hex: &str) -> [u8; 48] {
    let digits = hex.as_bytes();
    assert!(digits.len() == 96);
    let mut out = [0u8; 48];
    let mut i = 0;
    while i < 48 {
        out[i] = (nibble(digits[2 * i]) << 4) | nibble(digits[2 * i + 1]);
        i += 1;
    }
    out
}

const fn nibble(c: u8) -> u8 {
    match c {
        b'0'..=b'9' => c - b'0',
        b'a'..=b'f' => c - b'a' + 10,
        _ => panic!("not a lowercase hex digit"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_g2_miller_loop_matches_arkworks() {
        let g2 = [-G2Affine::generator(), tau_g2().unwrap()];
        let prepared = g2.map(PreparedG2::from);
        let identity = G1Affine::identity();
        let generator = G1Affine::generator();
        for lhs in [identity, generator] {
            for proof in [identity, -generator] {
                let g1 = [lhs, proof];
                assert_eq!(
                    fixed_g2_miller_loop(g1, &prepared).0,
                    Bls12_381::multi_miller_loop(g1, g2).0
                );
            }
        }
    }
}
