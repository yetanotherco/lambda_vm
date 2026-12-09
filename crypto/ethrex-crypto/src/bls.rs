//! The BLS12-381 precompiles of EIP-2537 (`0x0b`-`0x11`) in software over arkworks
//! BLS12-381, with the semantics of ethrex's native backend (blst,
//! `ethrex_crypto::bls_blst`), which the host tests compare against.
//!
//! ethrex's levm has already checked the input lengths, stripped each field element's
//! 16 zero bytes of padding (refusing nonzero padding), and charged the gas; these
//! functions get each field element as 48 bytes big-endian and return the result in
//! the same form, which levm pads again. Every refusal is an error (`InvalidInput`
//! for a non-canonical field element, `InvalidPoint` for a point off the curve or
//! outside the subgroup), which levm turns into the precompile's failure.
//!
//! Encoding (EIP-2537): a G1 point is `x ‖ y`, a G2 point `x.c0 ‖ x.c1 ‖ y.c0 ‖ y.c1`
//! (`x = x.c0 + x.c1·u`), and the point at infinity is all zeros. A field element
//! must be below the modulus `p`. Points must be on the curve; the MSMs and the
//! pairing also require the order-`r` subgroup, the additions do not.

#[cfg(any(
    all(not(target_arch = "riscv64"), not(feature = "pairing-witness-host")),
    test
))]
use ark_bls12_381::{g1, g2, Fr};
use ark_bls12_381::{Bls12_381, Fq, Fq2, G1Affine, G2Affine};
#[cfg(any(
    all(not(target_arch = "riscv64"), not(feature = "pairing-witness-host")),
    test
))]
use ark_ec::hashing::curve_maps::wb::WBMap;
#[cfg(any(
    all(not(target_arch = "riscv64"), not(feature = "pairing-witness-host")),
    test
))]
use ark_ec::hashing::map_to_curve_hasher::MapToCurve;
use ark_ec::pairing::Pairing;
use ark_ec::short_weierstrass::{Affine, SWCurveConfig};
use ark_ec::AffineRepr;
#[cfg(any(
    all(not(target_arch = "riscv64"), not(feature = "pairing-witness-host")),
    test
))]
use ark_ec::{short_weierstrass::Projective, CurveGroup, VariableBaseMSM};
#[cfg(any(
    all(not(target_arch = "riscv64"), not(feature = "pairing-witness-host")),
    test
))]
use ark_ff::BigInteger;
use ark_ff::{BigInt, One, PrimeField, Zero};
use ethrex_crypto::CryptoError;

use crate::kzg::be_limbs;

/// A G1 point as the trait passes it: `(x, y)`, 48 bytes big-endian each.
pub(crate) type G1Bytes = ([u8; 48], [u8; 48]);
/// A G2 point as the trait passes it: `(x.c0, x.c1, y.c0, y.c1)`.
pub(crate) type G2Bytes = ([u8; 48], [u8; 48], [u8; 48], [u8; 48]);

// ── the seven operations ─────────────────────────────────────────────────────

/// G1ADD (`0x0b`): `a + b` for two points on the curve (no subgroup check).
#[cfg(any(
    all(not(target_arch = "riscv64"), not(feature = "pairing-witness-host")),
    test
))]
pub(crate) fn g1_add(a: G1Bytes, b: G1Bytes) -> Result<[u8; 96], CryptoError> {
    let a = g1_on_curve(&a)?;
    let b = g1_on_curve(&b)?;
    Ok(encode_g1(&(a.into_group() + b).into_affine()))
}

/// G2ADD (`0x0d`): `a + b` for two points on the curve (no subgroup check).
#[cfg(any(
    all(not(target_arch = "riscv64"), not(feature = "pairing-witness-host")),
    test
))]
pub(crate) fn g2_add(a: G2Bytes, b: G2Bytes) -> Result<[u8; 192], CryptoError> {
    let a = g2_on_curve(&a)?;
    let b = g2_on_curve(&b)?;
    Ok(encode_g2(&(a.into_group() + b).into_affine()))
}

/// G1MSM (`0x0c`): `Σ sᵢ·Pᵢ`. Every point must be on the curve and in the
/// subgroup, whatever its scalar; a scalar is any 256-bit integer, taken mod `r`
/// (exact, the point having order `r`). Terms that add nothing (the point at
/// infinity, a scalar that is a multiple of `r`) are left out of the sum.
#[cfg(any(
    all(not(target_arch = "riscv64"), not(feature = "pairing-witness-host")),
    test
))]
pub(crate) fn g1_msm(pairs: &[(G1Bytes, [u8; 32])]) -> Result<[u8; 96], CryptoError> {
    let (points, scalars) = msm_terms(pairs, g1_in_subgroup)?;
    Ok(encode_g1(&msm::<g1::Config>(&points, &scalars)))
}

/// G2MSM (`0x0e`): as [`g1_msm`], in G2.
#[cfg(any(
    all(not(target_arch = "riscv64"), not(feature = "pairing-witness-host")),
    test
))]
pub(crate) fn g2_msm(pairs: &[(G2Bytes, [u8; 32])]) -> Result<[u8; 192], CryptoError> {
    let (points, scalars) = msm_terms(pairs, g2_in_subgroup)?;
    Ok(encode_g2(&msm::<g2::Config>(&points, &scalars)))
}

/// PAIRING_CHECK (`0x0f`): whether `Π e(Pᵢ, Qᵢ) = 1`. Every point must be on its
/// curve and in its subgroup; a pair with a point at infinity contributes 1.
pub(crate) fn pairing_check(pairs: &[(G1Bytes, G2Bytes)]) -> Result<bool, CryptoError> {
    let mut g1s = Vec::with_capacity(pairs.len());
    let mut g2s = Vec::with_capacity(pairs.len());
    for (p, q) in pairs {
        let p = g1_in_subgroup(p)?;
        let q = g2_in_subgroup(q)?;
        if !p.is_zero() && !q.is_zero() {
            g1s.push(p);
            g2s.push(q);
        }
    }
    if g1s.is_empty() {
        return Ok(true);
    }
    let product = Bls12_381::multi_miller_loop(g1s, g2s);
    // `None` only for a Miller loop product of zero, which no pair of group elements
    // gives; its exponentiation would be zero, not one.
    Ok(Bls12_381::final_exponentiation(product).is_some_and(|gt| gt.0.is_one()))
}

/// MAP_FP_TO_G1 (`0x10`): RFC 9380's map of a field element to G1 (simplified SWU on
/// the 11-isogenous curve, the isogeny, then clearing the cofactor by `h_eff`).
#[cfg(any(
    all(not(target_arch = "riscv64"), not(feature = "pairing-witness-host")),
    test
))]
pub(crate) fn map_fp_to_g1(u: &[u8; 48]) -> Result<[u8; 96], CryptoError> {
    let u = read_fp(u)?;
    let point = WBMap::<g1::Config>::map_to_curve(u)
        .map_err(|_| CryptoError::InvalidInput("map to G1 failed"))?;
    Ok(encode_g1(&kernel_to_identity(point)?.clear_cofactor()))
}

/// MAP_FP2_TO_G2 (`0x11`): RFC 9380's map of an Fp2 element to G2 (simplified SWU on
/// the 3-isogenous curve, the isogeny, then clearing the cofactor by `h_eff`).
#[cfg(any(
    all(not(target_arch = "riscv64"), not(feature = "pairing-witness-host")),
    test
))]
pub(crate) fn map_fp2_to_g2(u: ([u8; 48], [u8; 48])) -> Result<[u8; 192], CryptoError> {
    let u = Fq2::new(read_fp(&u.0)?, read_fp(&u.1)?);
    let point = WBMap::<g2::Config>::map_to_curve(u)
        .map_err(|_| CryptoError::InvalidInput("map to G2 failed"))?;
    Ok(encode_g2(&kernel_to_identity(point)?.clear_cofactor()))
}

// ── decoding, checks, encoding ───────────────────────────────────────────────

/// A field element: 48 bytes big-endian, below `p`.
fn read_fp(bytes: &[u8; 48]) -> Result<Fq, CryptoError> {
    Fq::from_bigint(BigInt::new(be_limbs::<6>(bytes)))
        .ok_or(CryptoError::InvalidInput("fp coordinate >= field modulus"))
}

/// A G1 point on the curve; `(0, 0)` is the point at infinity.
fn g1_on_curve((x, y): &G1Bytes) -> Result<G1Affine, CryptoError> {
    let (x, y) = (read_fp(x)?, read_fp(y)?);
    on_curve(x, y, "G1 point not on curve")
}

/// A G2 point on the curve; all zeros is the point at infinity.
fn g2_on_curve((x0, x1, y0, y1): &G2Bytes) -> Result<G2Affine, CryptoError> {
    let x = Fq2::new(read_fp(x0)?, read_fp(x1)?);
    let y = Fq2::new(read_fp(y0)?, read_fp(y1)?);
    on_curve(x, y, "G2 point not on curve")
}

/// `(x, y)` as a point of the curve `P`, the point at infinity for `(0, 0)` (which is
/// on neither curve: `0 ≠ 4`, `0 ≠ 4 + 4u`), else refused unless `y² = x³ + b`.
fn on_curve<P: SWCurveConfig>(
    x: P::BaseField,
    y: P::BaseField,
    why: &'static str,
) -> Result<Affine<P>, CryptoError> {
    if x.is_zero() && y.is_zero() {
        return Ok(Affine::identity());
    }
    let point = Affine::new_unchecked(x, y);
    if point.is_on_curve() {
        Ok(point)
    } else {
        Err(CryptoError::InvalidPoint(why))
    }
}

/// A G1 point on the curve and in the order-`r` subgroup.
fn g1_in_subgroup(p: &G1Bytes) -> Result<G1Affine, CryptoError> {
    in_subgroup(g1_on_curve(p)?, "G1 point not in subgroup")
}

/// A G2 point on the curve and in the order-`r` subgroup.
fn g2_in_subgroup(p: &G2Bytes) -> Result<G2Affine, CryptoError> {
    in_subgroup(g2_on_curve(p)?, "G2 point not in subgroup")
}

/// `point` (on the curve) if it is in the order-`r` subgroup: arkworks' endomorphism
/// checks (Scott, eprint 2021/1130: `ψ(P) = [x]P` in G2, `σ(P) = −[x²]P` in G1).
fn in_subgroup<P: SWCurveConfig>(
    point: Affine<P>,
    why: &'static str,
) -> Result<Affine<P>, CryptoError> {
    if point.is_in_correct_subgroup_assuming_on_curve() {
        Ok(point)
    } else {
        Err(CryptoError::InvalidPoint(why))
    }
}

/// The MSM's terms that add something: each point decoded and checked (on the
/// curve, in the subgroup) whatever its scalar, then left out when it is the point
/// at infinity or its scalar is `0 mod r`.
#[allow(clippy::type_complexity)]
#[cfg(any(
    all(not(target_arch = "riscv64"), not(feature = "pairing-witness-host")),
    test
))]
fn msm_terms<B, P: SWCurveConfig<ScalarField = Fr>>(
    pairs: &[(B, [u8; 32])],
    decode: impl Fn(&B) -> Result<Affine<P>, CryptoError>,
) -> Result<(Vec<Affine<P>>, Vec<Fr>), CryptoError> {
    let mut points = Vec::with_capacity(pairs.len());
    let mut scalars = Vec::with_capacity(pairs.len());
    for (point, scalar) in pairs {
        let point = decode(point)?;
        let scalar = Fr::from_be_bytes_mod_order(scalar);
        if !point.is_zero() && !scalar.is_zero() {
            points.push(point);
            scalars.push(scalar);
        }
    }
    Ok((points, scalars))
}

/// `Σ sᵢ·Pᵢ` over points of the subgroup: one product alone, else arkworks'
/// windowed MSM.
#[cfg(any(
    all(not(target_arch = "riscv64"), not(feature = "pairing-witness-host")),
    test
))]
fn msm<P: SWCurveConfig<ScalarField = Fr>>(points: &[Affine<P>], scalars: &[Fr]) -> Affine<P> {
    match points {
        [] => Affine::identity(),
        [point] => (point.into_group() * scalars[0]).into_affine(),
        _ => Projective::<P>::msm_unchecked(points, scalars).into_affine(),
    }
}

/// The isogeny's image of the SWU point: the point at infinity when the SWU point is
/// in the isogeny's kernel. arkworks' isogeny map divides by its denominators, which
/// vanish exactly there, and then returns `(0, 0)`, a point of neither curve, instead
/// of the point at infinity that RFC 9380's map (and blst) gives. All 16 inputs that
/// reach the G1 kernel are in the shared fixture. The G2 kernel point is not rational
/// over Fp2. For each isogeny, both denominators are powers of the same polynomial
/// and vanish together. Away from those roots the image is on the curve.
#[cfg(any(
    all(not(target_arch = "riscv64"), not(feature = "pairing-witness-host")),
    test
))]
pub(crate) fn kernel_to_identity<P: SWCurveConfig>(
    point: Affine<P>,
) -> Result<Affine<P>, CryptoError> {
    if point.is_on_curve() {
        Ok(point)
    } else if point.x.is_zero() && point.y.is_zero() {
        Ok(Affine::identity())
    } else {
        Err(CryptoError::InvalidPoint("isogeny image is off curve"))
    }
}

/// A field element's 48 bytes big-endian.
#[cfg(any(
    all(not(target_arch = "riscv64"), not(feature = "pairing-witness-host")),
    test
))]
fn fp_bytes(x: &Fq) -> [u8; 48] {
    let mut out = [0u8; 48];
    out.copy_from_slice(&x.into_bigint().to_bytes_be());
    out
}

/// A G1 point as `x ‖ y`, all zeros for the point at infinity.
#[cfg(any(
    all(not(target_arch = "riscv64"), not(feature = "pairing-witness-host")),
    test
))]
pub(crate) fn encode_g1(point: &G1Affine) -> [u8; 96] {
    let mut out = [0u8; 96];
    if let Some((x, y)) = point.xy() {
        out[..48].copy_from_slice(&fp_bytes(&x));
        out[48..].copy_from_slice(&fp_bytes(&y));
    }
    out
}

/// A G2 point as `x.c0 ‖ x.c1 ‖ y.c0 ‖ y.c1`, all zeros for the point at infinity.
#[cfg(any(
    all(not(target_arch = "riscv64"), not(feature = "pairing-witness-host")),
    test
))]
pub(crate) fn encode_g2(point: &G2Affine) -> [u8; 192] {
    let mut out = [0u8; 192];
    if let Some((x, y)) = point.xy() {
        for (i, c) in [x.c0, x.c1, y.c0, y.c1].iter().enumerate() {
            out[48 * i..48 * (i + 1)].copy_from_slice(&fp_bytes(c));
        }
    }
    out
}
