//! EIP-2537 on ordinary-residue FP381 and FP2_381 calls. LEVM checks field
//! padding and call lengths before invoking these provider methods.
mod field;
mod map;
mod pairing;

use crate::bls::{G1Bytes, G2Bytes};
use crate::curve::{Affine, Field};
use crate::kzg::be_limbs;
use crate::kzg_fast::{X_ABS, X_SQUARED};
use ethrex_crypto::CryptoError;
use field::{Fp, Fp2, MapField};

pub(super) use map::{map_fp2_to_g2, map_fp_to_g1};
pub(super) use pairing::pairing_check;
#[cfg(all(
    not(target_arch = "riscv64"),
    any(test, feature = "pairing-witness-host")
))]
pub(crate) use pairing::raw_pairing;

const B1: Fp = Fp::small(4);
const B2: Fp2 = Fp2::new(B1, B1);

fn point<F: Field>(x: F, y: F, b: &F, why: &'static str) -> Result<Affine<F>, CryptoError> {
    let p = Affine { x, y };
    p.on_curve(b)
        .then_some(p)
        .ok_or(CryptoError::InvalidPoint(why))
}
fn g1((x, y): &G1Bytes) -> Result<Affine<Fp>, CryptoError> {
    point(Fp::read(x)?, Fp::read(y)?, &B1, "G1 point not on curve")
}
fn g2((xr, xi, yr, yi): &G2Bytes) -> Result<Affine<Fp2>, CryptoError> {
    point(
        Fp2::new(Fp::read(xr)?, Fp::read(xi)?),
        Fp2::new(Fp::read(yr)?, Fp::read(yi)?),
        &B2,
        "G2 point not on curve",
    )
}
/// G1 membership by `[x²]P = −φ(P)`: exact on all of E(Fp). Every prime of
/// the cofactor divides x − 1, so on that part x² ≡ 1 and φ + [x²] acts as
/// φ + 1, invertible there because φ's eigenvalues are cube roots of unity,
/// none of them −1.
fn subgroup1(bytes: &G1Bytes) -> Result<Affine<Fp>, CryptoError> {
    let p = g1(bytes)?;
    if !p.infinity() {
        let phi_neg = Affine {
            x: p.x.mul(&Fp(crate::kzg_fast::beta())),
            y: p.y.neg(),
        };
        if p.mul_sparse(&X_SQUARED.to_be_bytes()) != phi_neg {
            return Err(CryptoError::InvalidPoint("G1 point not in subgroup"));
        }
    }
    Ok(p)
}
/// Untwist, apply Frobenius, twist back. The factors are (1+u)^((1-p)/3)
/// and (1+u)^((1-p)/2), respectively (ark-bls12-381 g2).
fn psi(p: &Affine<Fp2>) -> Affine<Fp2> {
    const PSI_X: Fp2 = Fp2([
        [0; 6],
        ark_ff::BigInt!("4002409555221667392624310435006688643935503118305586438271171395842971157480381377015405980053539358417135540939437").0,
    ]);
    const PSI_Y: Fp2 = Fp2([
        ark_ff::BigInt!("2973677408986561043442465346520108879172042883009249989176415018091420807192182638567116318576472649347015917690530").0,
        ark_ff::BigInt!("1028732146235106349975324479215795277384839936929757896155643118032610843298655225875571310552543014690878354869257").0,
    ]);
    Affine {
        x: p.x.conjugate().mul(&PSI_X),
        y: p.y.conjugate().mul(&PSI_Y),
    }
}
/// G2 membership by `[x]Q = ψ(Q)` (`x < 0`, so `[|x|]Q = −ψ(Q)`): exact on all
/// of E'(Fp2), which rests on gcd(h1, h2) = 1 for BLS12-381's G1 and G2
/// cofactors.
fn subgroup2(bytes: &G2Bytes) -> Result<Affine<Fp2>, CryptoError> {
    let p = g2(bytes)?;
    if !p.infinity() {
        let mut expected = psi(&p);
        expected.y = expected.y.neg();
        if p.mul_sparse(&X_ABS.to_be_bytes()) != expected {
            return Err(CryptoError::InvalidPoint("G2 point not in subgroup"));
        }
    }
    Ok(p)
}

fn encode1(p: Affine<Fp>) -> [u8; 96] {
    let mut out = [0; 96];
    p.x.write(&mut out[..48]);
    p.y.write(&mut out[48..]);
    out
}
fn encode2(p: Affine<Fp2>) -> [u8; 192] {
    let mut out = [0; 192];
    for (bytes, limbs) in out.chunks_exact_mut(48).zip(p.x.0.into_iter().chain(p.y.0)) {
        Fp(limbs).write(bytes);
    }
    out
}

pub(super) fn g1_add(p: G1Bytes, q: G1Bytes) -> Result<[u8; 96], CryptoError> {
    Ok(encode1(g1(&p)?.add(&g1(&q)?)))
}
pub(super) fn g2_add(p: G2Bytes, q: G2Bytes) -> Result<[u8; 192], CryptoError> {
    Ok(encode2(g2(&p)?.add(&g2(&q)?)))
}

/// Unsigned Pippenger. Read every bit of the original scalar. No decomposition
/// or reduction is supplied by the prover. Validate even zero-scalar terms.
fn msm<B, F: MapField>(
    pairs: &[(B, [u8; 32])],
    decode: fn(&B) -> Result<Affine<F>, CryptoError>,
) -> Result<Affine<F>, CryptoError> {
    if let [(bytes, scalar)] = pairs {
        return Ok(decode(bytes)?.mul(scalar));
    }
    let mut terms = Vec::with_capacity(pairs.len());
    for (bytes, k) in pairs {
        let p = decode(bytes)?;
        if !p.infinity() && *k != [0; 32] {
            terms.push((p, be_limbs::<4>(k)));
        }
    }
    let n = terms.len();
    if n == 0 {
        return Ok(Affine::IDENTITY);
    }
    // A bucket window costs at most n inserts and two scans of all buckets.
    // For small n, sharing doublings over individual four-bit tables is cheaper.
    let cost = |width: usize| 256usize.div_ceil(width) * (n + 2 * ((1 << width) - 1));
    let width = (2..=8).min_by_key(|&w| cost(w)).unwrap();
    if 78 * n <= cost(width) {
        let tables: Vec<_> = terms.iter().map(|(p, _)| p.multiples()).collect();
        let mut acc = Affine::IDENTITY;
        for window in (0..64).rev() {
            for _ in 0..4 {
                acc = acc.double();
            }
            for ((_, scalar), table) in terms.iter().zip(&tables) {
                let digit = (scalar[window / 16] >> (4 * (window % 16))) & 15;
                if digit != 0 {
                    acc = acc.add(&table[digit as usize]);
                }
            }
        }
        return Ok(acc);
    }
    let mask = (1usize << width) - 1;
    let mut buckets = vec![Affine::IDENTITY; mask];
    let mut acc = Affine::IDENTITY;
    for window in (0..256usize.div_ceil(width)).rev() {
        if !acc.infinity() {
            for _ in 0..width {
                acc = acc.double();
            }
        }
        buckets.fill(Affine::IDENTITY);
        let bit = width * window;
        let word = bit / 64;
        let shift = bit % 64;
        for (p, k) in &terms {
            let mut bits = k[word] >> shift;
            if shift + width > 64 && word < 3 {
                bits |= k[word + 1] << (64 - shift);
            }
            let digit = bits as usize & mask;
            if digit != 0 {
                buckets[digit - 1] = buckets[digit - 1].add(p);
            }
        }
        let mut sum = Affine::IDENTITY;
        for b in buckets.iter().rev() {
            sum = sum.add(b);
            acc = acc.add(&sum);
        }
    }
    Ok(acc)
}
pub(super) fn g1_msm(pairs: &[(G1Bytes, [u8; 32])]) -> Result<[u8; 96], CryptoError> {
    Ok(encode1(msm(pairs, subgroup1)?))
}
pub(super) fn g2_msm(pairs: &[(G2Bytes, [u8; 32])]) -> Result<[u8; 192], CryptoError> {
    Ok(encode2(msm(pairs, subgroup2)?))
}
