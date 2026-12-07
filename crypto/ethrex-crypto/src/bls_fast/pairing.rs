//! The BLS12-381 M-twist uses sparse line positions 0, 2, 3 in the KZG
//! power basis. Generate each line as it is consumed, with one running
//! homogeneous point per active pair and a single shared Miller accumulator.
use super::*;
use crate::curve::Homogeneous;

struct Pair {
    px: Fp2,
    py: Fp2,
    q: Affine<Fp2>,
    r: Homogeneous<Fp2>,
}

pub(crate) fn pairing_check(pairs: &[(G1Bytes, G2Bytes)]) -> Result<bool, CryptoError> {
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
    if active.is_empty() {
        return Ok(true);
    }
    let half = Fp2::new(Fp::HALF, Fp::ZERO);
    let product = crate::kzg_fast::multi_pairing(&mut active, |pair, add| {
        let (y, x, c) = if add {
            pair.r.add_line(&pair.q)
        } else {
            pair.r.double_line(&B2, &half)
        };
        [c.0, x.mul(&pair.px).0, y.mul(&pair.py).0]
    });
    match product {
        Some(ok) => Ok(ok),
        None => crate::bls::pairing_check(pairs),
    }
}
