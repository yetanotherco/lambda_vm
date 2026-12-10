//! The BLS12-381 M-twist uses sparse line positions 0, 2, 3 in the KZG
//! power basis. Generate each line as it is consumed, with one running
//! homogeneous point per active pair and a single shared Miller accumulator.
use super::*;
use crate::curve::Homogeneous;
use crate::kzg_fast::{self, Fp12};

struct Pair {
    px: Fp2,
    py: Fp2,
    q: Affine<Fp2>,
    r: Homogeneous<Fp2>,
}

pub(crate) fn pairing_check(
    pairs: &[(G1Bytes, G2Bytes)],
    root: Option<&Fp12>,
) -> Result<bool, CryptoError> {
    let mut active = active_pairs(pairs)?;
    if active.is_empty() {
        return Ok(true);
    }
    match kzg_fast::multi_pairing(&mut active, root, line, reset) {
        Some(ok) => Ok(ok),
        None => crate::bls::pairing_check(pairs),
    }
}

fn active_pairs(pairs: &[(G1Bytes, G2Bytes)]) -> Result<Vec<Pair>, CryptoError> {
    let mut active = Vec::new();
    let mut terms = pairs.iter().peekable();
    while let Some((p, encoded)) = terms.next() {
        let mut p = subgroup1(p)?;
        let q = subgroup2(encoded)?;
        // Combine e(P,Q)e(S,Q) only after both G1 checks and the G2 check.
        while let Some((next, _)) = terms.next_if(|(_, next_q)| next_q == encoded) {
            let next = subgroup1(next)?;
            if !q.infinity() {
                p = p.add(&next);
            }
        }
        if !p.infinity() && !q.infinity() {
            active.push(Pair {
                px: Fp2::new(p.x, Fp::ZERO),
                py: Fp2::new(p.y, Fp::ZERO),
                q,
                r: Homogeneous {
                    x: q.x,
                    y: q.y,
                    z: Fp2::ONE,
                },
            });
        }
    }
    Ok(active)
}

fn reset(pair: &mut Pair) {
    pair.r = Homogeneous {
        x: pair.q.x,
        y: pair.q.y,
        z: Fp2::ONE,
    };
}

fn line(pair: &mut Pair, add: bool) -> [kzg_fast::Fp2; 3] {
    let (y, x, c) = if add {
        pair.r.add_line(&pair.q)
    } else {
        pair.r.double_line(&B2, &Fp2::new(Fp::HALF, Fp::ZERO))
    };
    [c.0, x.mul(&pair.px).0, y.mul(&pair.py).0]
}

#[cfg(all(
    not(target_arch = "riscv64"),
    any(test, feature = "pairing-witness-host")
))]
pub(crate) fn raw_pairing(
    pairs: &[(G1Bytes, G2Bytes)],
    root: Option<&Fp12>,
) -> Result<Option<Fp12>, CryptoError> {
    let mut active = active_pairs(pairs)?;
    Ok((!active.is_empty()).then(|| kzg_fast::raw_multi_pairing(&mut active, line, root)))
}
