//! The bn254 module against an independent reference: affine arithmetic on
//! `num-bigint` (each step's inverse by Fermat), the ecMul calls of two
//! mainnet blocks with their recorded outputs, and the boundary scalars.

use num_bigint::BigUint;
use num_traits::{One, Zero};

use super::*;

fn big(v: &U256) -> BigUint {
    let bytes: Vec<u8> = v.iter().flat_map(|w| w.to_le_bytes()).collect();
    BigUint::from_bytes_le(&bytes)
}

fn words(v: &BigUint) -> U256 {
    let mut out = [0u64; 4];
    for (w, d) in out.iter_mut().zip(v.iter_u64_digits()) {
        *w = d;
    }
    assert!(v.bits() <= 256);
    out
}

fn p_big() -> BigUint {
    big(&P)
}

fn r_big() -> BigUint {
    big(&R)
}

/// A point of the reference: `None` is infinity.
type Point = Option<(BigUint, BigUint)>;

fn inv(a: &BigUint) -> BigUint {
    let p = p_big();
    a.modpow(&(&p - 2u32), &p)
}

fn sub_p(a: &BigUint, b: &BigUint) -> BigUint {
    let p = p_big();
    (a + &p - b % &p) % &p
}

fn add_ref(a: &Point, b: &Point) -> Point {
    let p = p_big();
    let (Some((x1, y1)), Some((x2, y2))) = (a, b) else {
        return a.clone().or(b.clone());
    };
    let m = if x1 == x2 {
        if (y1 + y2) % &p == BigUint::zero() {
            return None;
        }
        BigUint::from(3u32) * x1 * x1 * inv(&(BigUint::from(2u32) * y1)) % &p
    } else {
        sub_p(y2, y1) * inv(&sub_p(x2, x1)) % &p
    };
    let x3 = sub_p(&sub_p(&(&m * &m % &p), x1), x2);
    let y3 = sub_p(&(&m * sub_p(x1, &x3) % &p), y1);
    Some((x3, y3))
}

/// `[K]P` on the reference, by plain double-and-add over all 256 bits of
/// `K` (not reduced).
fn mul_ref(p: &Affine, scalar: &U256) -> Point {
    let base: Point = Some((big(&p.x), big(&p.y)));
    let mut acc: Point = None;
    for i in (0..256).rev() {
        acc = add_ref(&acc, &acc);
        if bit(scalar, i) {
            acc = add_ref(&acc, &base);
        }
    }
    acc
}

fn affine(point: &Point) -> Affine {
    let (x, y) = point.as_ref().expect("a finite point");
    Affine {
        x: words(x),
        y: words(y),
    }
}

const GENERATOR: Affine = Affine {
    x: [1, 0, 0, 0],
    y: [2, 0, 0, 0],
};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn scalar(&mut self) -> U256 {
        std::array::from_fn(|_| self.next())
    }
}

/// `q·r + d` (`d` may be negative), as words.
fn multiple_of_r(q: u32, d: i64) -> U256 {
    let v = r_big() * q;
    let v = if d >= 0 {
        v + d as u64
    } else {
        v - d.unsigned_abs()
    };
    words(&v)
}

/// The boundary scalars: `q·r + d` for `q = 0…5` and `d ∈ {−1, 0, 1, 2}`
/// (where non-negative and below `2^256`), `2^256 − 1`, `3·2^252 − 1` (the
/// most steps), bits 252 and 253 alone, small values.
fn boundary_scalars() -> Vec<U256> {
    let mut out = Vec::new();
    for q in 0..=5u32 {
        for d in [-1i64, 0, 1, 2] {
            if q == 0 && d < 0 {
                continue;
            }
            let v = r_big() * q;
            let v = if d >= 0 {
                v + d as u64
            } else {
                v - d.unsigned_abs()
            };
            if v.bits() <= 256 {
                out.push(words(&v));
            }
        }
    }
    let three = (BigUint::from(3u32) << 252u32) - 1u32;
    out.extend([
        [u64::MAX; 4],
        words(&three),
        words(&(BigUint::one() << 252u32)),
        words(&(BigUint::one() << 253u32)),
        [3, 0, 0, 0],
        [5, 0, 0, 0],
        [0x8000_0000_0000_0000, 0, 0, 0],
    ]);
    out
}

/// The points the tests multiply: the generator, its negation, and random
/// multiples of it.
fn points(n: usize) -> Vec<Affine> {
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let mut out = vec![
        GENERATOR,
        Affine {
            x: [1, 0, 0, 0],
            y: words(&(p_big() - 2u32)),
        },
    ];
    while out.len() < n {
        let s = rng.scalar();
        if let Ok(point) = mul(&GENERATOR, &s) {
            out.push(point);
        }
    }
    out
}

#[test]
fn bn_montgomery_constants_are_computed() {
    let p = p_big();
    assert_eq!(P[0].wrapping_mul(INV), u64::MAX, "INV = −p^(−1) mod 2^64");
    assert_eq!(big(&MONT_ONE), (BigUint::one() << 256u32) % &p);
    assert_eq!(big(&MONT_R2), (BigUint::one() << 512u32) % &p);
    // The documented moduli.
    assert_eq!(
        format!("{:x}", p),
        "30644e72e131a029b85045b68181585d97816a916871ca8d3c208c16d87cfd47"
    );
    assert_eq!(
        format!("{:x}", r_big()),
        "30644e72e131a029b85045b68181585d2833e84879b9709143e1f593f0000001"
    );
}

#[test]
fn bn_field_matches_num_bigint() {
    let p = p_big();
    let mut rng = Rng(7);
    let mut values: Vec<BigUint> = vec![
        BigUint::zero(),
        BigUint::one(),
        &p - 1u32,
        &p - 2u32,
        BigUint::from(u64::MAX),
    ];
    for _ in 0..200 {
        values.push(big(&rng.scalar()) % &p);
    }
    for a in &values {
        for b in values.iter().take(40) {
            let (fa, fb) = (Fq::from_canonical(&words(a)), Fq::from_canonical(&words(b)));
            assert_eq!(big(&fa.mul(fb).to_canonical()), a * b % &p);
            assert_eq!(big(&fa.add(fb).to_canonical()), (a + b) % &p);
            assert_eq!(big(&fa.sub(fb).to_canonical()), (a + &p - b) % &p);
        }
        if !a.is_zero() {
            let fa = Fq::from_canonical(&words(a));
            assert_eq!(fa.mul(fa.inverse()), Fq::ONE);
        }
    }
}

#[test]
fn bn_scalar_reduction_and_counts() {
    for q in 0..=5u32 {
        for d in [0i64, 1, 2] {
            let v = multiple_of_r(q, d);
            assert_eq!(
                reduce_scalar(&v),
                (q as u8, words(&BigUint::from(d as u64)))
            );
        }
        if q > 0 {
            let (got_q, k) = reduce_scalar(&multiple_of_r(q, -1));
            assert_eq!((got_q, big(&k)), (q as u8 - 1, r_big() - 1u32));
        }
    }
    assert_eq!(reduce_scalar(&[u64::MAX; 4]).0, 5);
    assert!(r_big() * 6u32 > BigUint::one() << 256u32);
    let most = words(&((BigUint::from(3u32) << 252u32) - 1u32));
    assert!(big(&most) < r_big());
    assert_eq!(step_count(&most), MAX_STEPS);
    // 506 needs all 254 bits set, 2^254 − 1, which is at or above r.
    assert!((BigUint::one() << 254u32) > r_big());
    assert_eq!(step_count(&[1, 0, 0, 0]), 0);
    assert_eq!(step_count(&[2, 0, 0, 0]), 1);
    assert_eq!(step_count(&[3, 0, 0, 0]), 2);
}

#[test]
fn bn_refusals_are_named() {
    let g = GENERATOR;
    assert_eq!(mul(&g, &[0; 4]), Err(InputError::ZeroResidue));
    for q in 1..=5 {
        assert_eq!(mul(&g, &multiple_of_r(q, 0)), Err(InputError::ZeroResidue));
    }
    // Infinity's EVM encoding, and other points off the curve.
    for point in [
        Affine {
            x: [0; 4],
            y: [0; 4],
        },
        Affine {
            x: [1, 0, 0, 0],
            y: [1, 0, 0, 0],
        },
        Affine {
            x: [0; 4],
            y: [1, 0, 0, 0],
        },
    ] {
        assert_eq!(mul(&point, &[5, 0, 0, 0]), Err(InputError::OffCurve));
        assert_eq!(ladder(&point, &[5, 0, 0, 0]), Err(InputError::OffCurve));
    }
    // A coordinate at p, p + 1 or the top value, refused before the curve.
    for bad in [P, add_words(&P, &[1, 0, 0, 0]).0, [u64::MAX; 4]] {
        for point in [Affine { x: bad, y: g.y }, Affine { x: g.x, y: bad }] {
            assert_eq!(
                mul(&point, &[5, 0, 0, 0]),
                Err(InputError::CoordinateNotBelowP)
            );
        }
    }
    // (1, p + 2) is (1, 2) unreduced: refused, not reduced.
    let unreduced = Affine {
        x: g.x,
        y: add_words(&P, &g.y).0,
    };
    assert_eq!(
        mul(&unreduced, &[1, 0, 0, 0]),
        Err(InputError::CoordinateNotBelowP)
    );
    // p − 1 is canonical: (p − 1, y) for y on the curve, if any, is taken;
    // otherwise it is off the curve, never a range refusal.
    let edge = Affine {
        x: words(&(p_big() - 1u32)),
        y: g.y,
    };
    assert_eq!(mul(&edge, &[5, 0, 0, 0]), Err(InputError::OffCurve));
}

#[test]
fn bn_multiplication_matches_the_reference() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut scalars = boundary_scalars();
    for _ in 0..24 {
        scalars.push(rng.scalar());
    }
    for point in points(6) {
        for k in &scalars {
            let want = mul_ref(&point, k);
            match want {
                None => assert_eq!(mul(&point, k), Err(InputError::ZeroResidue), "{k:x?}"),
                Some(_) => assert_eq!(mul(&point, k), Ok(affine(&want)), "{k:x?}"),
            }
        }
    }
}

/// ★ The executor's result-only multiplication and the witness's ladder
/// agree on every boundary scalar and on random ones, and each step is the
/// affine double or add its row proves, with the slope it states.
#[test]
fn bn_fast_result_equals_ladder_result() {
    let p = p_big();
    let mut rng = Rng(11);
    let mut scalars = boundary_scalars();
    for _ in 0..16 {
        scalars.push(rng.scalar());
    }
    for point in points(4) {
        for k in &scalars {
            let Ok(result) = mul(&point, k) else {
                assert_eq!(ladder(&point, k), Err(InputError::ZeroResidue));
                continue;
            };
            let steps = ladder(&point, k).expect("a valid call");
            let (_, reduced) = reduce_scalar(k);
            assert_eq!(steps.len(), step_count(&reduced));
            assert_eq!(steps.last().map_or(point, |s| s.result), result);
            // Replay each step on the reference.
            let base = (big(&point.x), big(&point.y));
            let mut acc = base.clone();
            let h = top_bit(&reduced).unwrap();
            let mut expect_round = h;
            for (i, s) in steps.iter().enumerate() {
                let (a, b) = (&acc.0, &acc.1);
                let m = big(&s.slope);
                assert!(m < p);
                if s.add {
                    assert_eq!(s.round as usize, expect_round);
                    // m·(g − a) = d − b.
                    assert_eq!(m.clone() * sub_p(&base.0, a) % &p, sub_p(&base.1, b));
                } else {
                    expect_round -= 1;
                    assert_eq!(s.round as usize, expect_round);
                    assert_eq!(s.next_add, bit(&reduced, expect_round));
                    // 2·b·m = 3·a².
                    assert_eq!(
                        BigUint::from(2u32) * b * &m % &p,
                        BigUint::from(3u32) * a * a % &p
                    );
                }
                let next = if s.add {
                    add_ref(&Some(acc.clone()), &Some(base.clone()))
                } else {
                    add_ref(&Some(acc.clone()), &Some(acc.clone()))
                };
                assert_eq!(s.result, affine(&next), "step {i}");
                assert!(s.add || i + 1 == steps.len() || steps[i + 1].add == s.next_add);
                acc = next.unwrap();
            }
            assert_eq!(expect_round, 0);
        }
    }
}

/// One frame of a fixture: the EVM input `x ‖ y ‖ K` (big-endian) and the
/// recorded 64-byte output.
fn frames(data: &[u8]) -> impl Iterator<Item = (Affine, U256, Affine)> + '_ {
    assert_eq!(data.len() % 160, 0);
    let be = |s: &[u8]| -> U256 {
        std::array::from_fn(|i| u64::from_be_bytes(s[24 - 8 * i..32 - 8 * i].try_into().unwrap()))
    };
    data.chunks_exact(160).map(move |f| {
        (
            Affine {
                x: be(&f[..32]),
                y: be(&f[32..64]),
            },
            be(&f[64..96]),
            Affine {
                x: be(&f[96..128]),
                y: be(&f[128..160]),
            },
        )
    })
}

/// ★ The ecMul calls of mainnet blocks 26427147 (1,008) and 26551942 (441)
/// with their recorded outputs: both the result-only multiplication and the
/// ladder's last step give the recorded point, and the steps are the counts
/// the design measured (378,995 with 126,169 adds; 166,521 with 55,532).
#[test]
fn bn_mainnet_frames_match() {
    for (data, calls, rows, adds) in [
        (
            &include_bytes!("../testdata/bn254-ecmul-block-26427147.bin")[..],
            1008,
            378_995,
            126_169,
        ),
        (
            &include_bytes!("../testdata/bn254-ecmul-block-26551942.bin")[..],
            441,
            166_521,
            55_532,
        ),
    ] {
        let (mut n, mut steps_total, mut adds_total) = (0, 0, 0);
        let mut steps = Vec::new();
        for (point, k, want) in frames(data) {
            assert_eq!(mul(&point, &k), Ok(want));
            ladder_into(&point, &k, &mut steps).unwrap();
            assert_eq!(steps.last().map_or(point, |s| s.result), want);
            steps_total += steps.len();
            adds_total += steps.iter().filter(|s| s.add).count();
            n += 1;
        }
        assert_eq!((n, steps_total, adds_total), (calls, rows, adds));
    }
}
