//! The field-call KZG check (`kzg_fast`) on the host, its calls answered by
//! arkworks' field (`kzg_fast::model`): its constants are arkworks' and the
//! trusted setup's, each of its routines is arkworks' on random and edge
//! values, and its answers are the software check's on the consensus specs'
//! vectors and on the inputs built to pass a verifier with one check missing.
//!
//! Every other KZG test of this crate reaches the routine too: the provider's
//! entry runs it beside the software check on the host and asserts they agree.

use super::consts::{HALF_P, K, P, R, SQRT_EXP, X_ABS, X_SQUARED};
use super::*;
use crate::kzg;
use crate::tests::vectors::{unhex, SplitMix};
use ark_bls12_381::{Bls12_381, Fq, Fq12, Fq2, Fq6, Fr, G1Affine, G1Projective, G2Affine};
use ark_ec::pairing::Pairing;
use ark_ec::{AffineRepr, CurveGroup};
use ark_ff::{BigInteger, CyclotomicMultSubgroup, Field, One, PrimeField, Zero};
use ark_serialize::CanonicalSerialize;

const SPEC_VECTORS: &str = include_str!("../../testdata/kzg/verify_kzg_proof.txt");

// ---- conversions ----

fn fq(v: &Fp) -> Fq {
    Fq::from_bigint(ark_ff::BigInt::new(*v)).expect("below the modulus")
}

fn limbs(v: Fq) -> Fp {
    v.into_bigint().0
}

fn fq2(v: &Fp2) -> Fq2 {
    Fq2::new(fq(&v[0]), fq(&v[1]))
}

fn limbs2(v: Fq2) -> Fp2 {
    [limbs(v.c0), limbs(v.c1)]
}

/// Coefficient `i` over `w` is arkworks' `c0.c_j` for `i = 2j` and `c1.c_j`
/// for `i = 2j + 1` (`w² = v`).
fn fq12(f: &Fp12) -> Fq12 {
    let c = |i: usize| fq2(&f[i]);
    Fq12::new(Fq6::new(c(0), c(2), c(4)), Fq6::new(c(1), c(3), c(5)))
}

fn limbs12(f: Fq12) -> Fp12 {
    [f.c0.c0, f.c1.c0, f.c0.c1, f.c1.c1, f.c0.c2, f.c1.c2].map(limbs2)
}

fn random_fq(rng: &mut SplitMix) -> Fq {
    let mut bytes = [0u8; 48];
    rng.fill(&mut bytes);
    Fq::from_le_bytes_mod_order(&bytes)
}

fn random_fq12(rng: &mut SplitMix) -> Fq12 {
    let mut c = || Fq2::new(random_fq(rng), random_fq(rng));
    Fq12::new(Fq6::new(c(), c(), c()), Fq6::new(c(), c(), c()))
}

fn random_fr(rng: &mut SplitMix) -> Fr {
    let mut bytes = [0u8; 32];
    rng.fill(&mut bytes);
    Fr::from_le_bytes_mod_order(&bytes)
}

/// A zeroed work area on the heap.
fn work() -> Box<Work> {
    Box::new(Work {
        fp: [[0; 6]; FP_SLOTS],
        fp2: [[[0; 6]; 2]; FP2_SLOTS],
        fp12: [[[[0; 6]; 2]; 6]; FP12_SLOTS],
    })
}

fn compressed(p: G1Affine) -> [u8; 48] {
    let mut out = [0u8; 48];
    p.serialize_compressed(&mut out[..]).unwrap();
    out
}

fn fr_be(x: Fr) -> [u8; 32] {
    x.into_bigint().to_bytes_be().try_into().unwrap()
}

/// The routine on the host: its answer and the calls it made (base field,
/// extension).
fn fast(
    commitment: &[u8; 48],
    z: &[u8; 32],
    y: &[u8; 32],
    proof: &[u8; 48],
) -> (Result<(), CryptoError>, [u64; 2]) {
    model::CALLS.with(|c| c.set([0, 0]));
    let answer = verify_kzg_proof(commitment, z, y, proof, None).expect("inside one window");
    (answer, model::CALLS.with(|c| c.get()))
}

/// Both checks on one input, which must agree; whether it verified.
fn agree(commitment: &[u8; 48], z: &[u8; 32], y: &[u8; 32], proof: &[u8; 48], what: &str) -> bool {
    let (ours, _) = fast(commitment, z, y, proof);
    let software = kzg::verify_in_software(commitment, z, y, proof);
    assert_eq!(format!("{ours:?}"), format!("{software:?}"), "{what}");
    ours.is_ok()
}

// =========================================================================
// Constants
// =========================================================================

/// ★ The scalar constants are the curve's: the two moduli, the square root exponent, the parameter, `−G1`, and the endomorphism's
/// `β` (the root with `(β·x, y) = −[x²](x, y)` on G1, not its square).
#[test]
fn the_constants_are_the_curves() {
    assert_eq!(P, Fq::MODULUS.0);
    assert_eq!(R, Fr::MODULUS.0);
    assert_eq!(HALF_P, Fq::MODULUS_MINUS_ONE_DIV_TWO.0);
    let mut e = Fq::MODULUS;
    e.add_with_carry(&ark_ff::BigInt::from(1u64));
    e.div2();
    e.div2();
    assert_eq!(SQRT_EXP, e.0, "(p + 1)/4");
    assert_eq!(
        &[X_ABS][..],
        <ark_bls12_381::Config as ark_ec::bls12::Bls12Config>::X
    );
    const { assert!(<ark_bls12_381::Config as ark_ec::bls12::Bls12Config>::X_IS_NEGATIVE) };
    assert_eq!(X_SQUARED, u128::from(X_ABS) * u128::from(X_ABS));
    assert_eq!(X_SQUARED >> 127, 1, "the subgroup loop starts at bit 127");

    let g = G1Affine::generator();
    assert_eq!(K.neg_g1, [limbs(g.x), limbs(-g.y)]);
    let x_squared = [X_SQUARED as u64, (X_SQUARED >> 64) as u64];
    let endo = G1Affine::new_unchecked(fq(&K.beta) * g.x, g.y);
    assert_eq!(endo, (-g.mul_bigint(x_squared)).into_affine());
    assert_ne!(fq(&K.beta), Fq::one());

    assert_eq!(K.zero, limbs2(Fq2::zero()));
    assert_eq!(K.one, limbs2(Fq2::one()));
    assert_eq!(K.xi, limbs2(Fq2::new(Fq::one(), Fq::one())));
    assert_eq!(fq2(&K.three), Fq2::from(3u64));
    assert_eq!(fq2(&K.six), Fq2::from(6u64));
    assert_eq!(fq2(&K.six_xi), Fq2::from(6u64) * fq2(&K.xi));
    assert_eq!(fq(&K.four), Fq::from(4u64));
    assert_eq!(fq(&K.eight), Fq::from(8u64));
}

/// ★ The line table is the one of `−G2` and of the trusted setup's `[τ]G2`:
/// each of the 68 steps of the loop over the parameter's bits (a doubling,
/// and an addition where the bit is set), recomputed here on the twist in
/// affine coordinates: `A = λ·x_T − y_T`, `B = −λ`.
#[test]
fn the_line_table_is_recomputed_from_the_two_points() {
    let lines_of = |q: G2Affine| -> Vec<[Fp2; 2]> {
        let mut out = Vec::new();
        let (mut tx, mut ty) = (q.x, q.y);
        let mut step = |tx: &mut Fq2, ty: &mut Fq2, lambda: Fq2, other_x: Fq2| {
            out.push([limbs2(lambda * *tx - *ty), limbs2(-lambda)]);
            let x3 = lambda.square() - *tx - other_x;
            let y3 = lambda * (*tx - x3) - *ty;
            (*tx, *ty) = (x3, y3);
        };
        for i in (0..63).rev() {
            let lambda = tx.square() * Fq2::from(3u64) * (ty + ty).inverse().unwrap();
            let x = tx;
            step(&mut tx, &mut ty, lambda, x);
            if (X_ABS >> i) & 1 == 1 {
                let lambda = (q.y - ty) * (q.x - tx).inverse().unwrap();
                step(&mut tx, &mut ty, lambda, q.x);
            }
        }
        out
    };
    let neg_g2 = lines_of(-G2Affine::generator());
    let tau = lines_of(kzg::tau_g2().unwrap());
    assert_eq!(neg_g2.len(), 68);
    for k in 0..68 {
        assert_eq!(K.lines[k][0], neg_g2[k], "−G2, step {k}");
        assert_eq!(K.lines[k][1], tau[k], "[τ]G2, step {k}");
    }
}

// =========================================================================
// The routines against arkworks
// =========================================================================

/// ★ Each `Fp12` routine is arkworks' on random elements: the product, the
/// square, the two Frobenius maps, the conjugate, the inverse; and on
/// elements of the cyclotomic subgroup the Granger–Scott square and the
/// power by the curve's parameter. The Frobenius constants are checked by
/// the maps themselves.
#[test]
fn the_fp12_routines_are_arkworks() {
    let mut rng = SplitMix(0x6670_3132);
    let mut w = work();
    let fp12 = w.fp12.as_mut_ptr();
    let t = w.fp2.as_mut_ptr();
    let buf = |i: usize| fp12.wrapping_add(i) as *mut Fp2;
    let read = |p: *mut Fp2| unsafe { *(p as *const Fp12) };
    // inv12 maps zero to zero without issuing an inverse ECALL on the zero norm.
    unsafe { *(buf(0) as *mut Fp12) = limbs12(Fq12::zero()) };
    inv12(buf(2), buf(0), t.wrapping_add(2));
    assert!(fq12(&read(buf(2))).is_zero());
    for round in 0..20 {
        let (a, b) = (random_fq12(&mut rng), random_fq12(&mut rng));
        let (pa, pb, pd) = (buf(0), buf(1), buf(2));
        unsafe {
            *(pa as *mut Fp12) = limbs12(a);
            *(pb as *mut Fp12) = limbs12(b);
        }
        mul12(pd, pa, pb, t);
        assert_eq!(fq12(&read(pd)), a * b, "product");
        mul12(pd, pa, pa, t);
        assert_eq!(fq12(&read(pd)), a.square(), "a·a");
        sqr12(pd, pa, t);
        assert_eq!(fq12(&read(pd)), a.square(), "square");
        frob12(pd, pa);
        assert_eq!(fq12(&read(pd)), a.frobenius_map(1), "Frobenius");
        frob12_2(pd, pa);
        assert_eq!(fq12(&read(pd)), a.frobenius_map(2), "Frobenius twice");
        copy12(pd, pa);
        conj12(pd);
        assert_eq!(fq12(&read(pd)), a.frobenius_map(6), "conjugate");
        inv12(pd, pa, t.wrapping_add(2));
        assert_eq!(fq12(&read(pd)), a.inverse().unwrap(), "inverse");

        // A line times an element.
        let (la, lb, lc) = (
            random_fq(&mut rng),
            random_fq(&mut rng),
            random_fq(&mut rng),
        );
        let line = [
            limbs2(Fq2::new(la, lb)),
            limbs2(Fq2::new(lb, lc)),
            limbs2(Fq2::new(lc, Fq::zero())),
        ];
        let xi_c = limbs2(fq2(&line[2]) * fq2(&K.xi));
        let s = t.wrapping_add(4);
        unsafe {
            *s = line[0];
            *s.wrapping_add(1) = line[1];
            *s.wrapping_add(2) = line[2];
            *s.wrapping_add(3) = xi_c;
        }
        mul_line(
            pd,
            pa,
            s,
            s.wrapping_add(1),
            s.wrapping_add(2),
            s.wrapping_add(3),
            t,
        );
        let zero = Fq2::zero();
        let sparse = fq12(&[
            line[0],
            limbs2(zero),
            line[1],
            line[2],
            limbs2(zero),
            limbs2(zero),
        ]);
        assert_eq!(fq12(&read(pd)), a * sparse, "line");

        // The cyclotomic subgroup: m = a^((p^6 − 1)(p² + 1)).
        let m = a.frobenius_map(6) * a.inverse().unwrap();
        let m = m.frobenius_map(2) * m;
        unsafe { *(pa as *mut Fp12) = limbs12(m) };
        cyc_sqr(pd, pa, t);
        assert_eq!(
            fq12(&read(pd)),
            m.square(),
            "cyclotomic square, round {round}"
        );
        if round < 4 {
            let bufs = [buf(3), buf(4)];
            exp_x(pd, pa, bufs, t);
            let want = m.cyclotomic_exp([X_ABS]).frobenius_map(6);
            assert_eq!(fq12(&read(pd)), want, "power by the parameter");
        }
    }
}

/// ★ Both branches of the decompression after a Karabina square that no
/// random element reaches: the coefficient of `w` zero and of `w⁴` not
/// (`f3 = 2·f2·f5/f4`), and both zero (the element 1). `m` is the cyclotomic
/// element with `f1 = 0`, `f5 = 1`:
/// `f4 = (3·f2² + ξ·f5²)/2`, `f3 = 2·f2·f5/f4`, `f0 = (f2² + ξ·f5² − f4)/f4`,
/// `f2` a root that puts it in the subgroup. With slots 0 and 3 overwritten,
/// the decompression must restore `m` (and 1).
#[test]
fn decompress_cyclotomic_every_branch() {
    let mut w = work();
    let f = w.fp12.as_mut_ptr() as *mut Fp2;
    let t = w.fp2.as_mut_ptr();
    let fq_hex = |h: &str| Fq::from_be_bytes_mod_order(&unhex(h));
    let xi = fq2(&K.xi);
    let two = Fq2::from(2u64);
    let f1 = Fq2::zero();
    let f5 = Fq2::one();
    let f2 = Fq2::new(
        fq_hex(
            "0baa791f930855a3f6344b1e71948e8f0fef90d130d7b3652ac036b07ac13eb577794a78527bc973064dc52baa356961",
        ),
        fq_hex(
            "09441832f7c5452cd41827e093ac49f941d5c0326a6b6e3bda444c30144de8287b32e1434abd08471be793ec3814e442",
        ),
    );
    let f4 = (Fq2::from(3u64) * f2 * f2 + xi * f5 * f5) / two;
    let f3 = two * f2 * f5 / f4;
    let f0 = (f2 * f2 + xi * f5 * f5 - f4) / f4;
    let m: Fp12 = [f0, f1, f2, f3, f4, f5].map(limbs2);
    let mm = fq12(&m);
    // In the cyclotomic subgroup: m^(p⁴ − p² + 1) = 1.
    assert_eq!(
        mm.frobenius_map(4) * mm,
        mm.frobenius_map(2),
        "m is cyclotomic"
    );
    assert!(!f4.is_zero() && mm != Fq12::one());
    let one = limbs12(Fq12::one());
    for (what, want) in [("f1 = 0, f4 ≠ 0", m), ("the element 1", one)] {
        let mut garbled = want;
        garbled[0] = limbs2(Fq2::from(7u64));
        garbled[3] = limbs2(Fq2::from(9u64));
        unsafe { *(f as *mut Fp12) = garbled };
        decompress_cyclotomic(f, t);
        assert_eq!(
            fq12(&unsafe { *(f as *const Fp12) }),
            fq12(&want),
            "decompressed: {what}"
        );
    }
}

/// ★ The G1 routines are arkworks': the doubling and the mixed addition on
/// random points and on every special case (infinity, equal points, opposite
/// points), and the decoding of random encodings: a point of G1, a curve
/// point outside it, an `x` off the curve, either sort flag.
#[test]
fn the_g1_routines_are_arkworks() {
    let mut rng = SplitMix(0x6731);
    let mut w = work();
    let fp = w.fp.as_mut_ptr();
    let (acc, q, t) = (fp, fp.wrapping_add(3), fp.wrapping_add(5));
    let g = G1Affine::generator();
    let affine = |acc: *mut Fp| -> G1Affine {
        let v = unsafe { [*acc, *acc.wrapping_add(1), *acc.wrapping_add(2)] };
        G1Projective::new_unchecked(fq(&v[0]), fq(&v[1]), fq(&v[2])).into_affine()
    };
    let put = |acc: *mut Fp, p: G1Projective| unsafe {
        *acc = limbs(p.x);
        *acc.wrapping_add(1) = limbs(p.y);
        *acc.wrapping_add(2) = limbs(p.z);
    };
    let put_affine = |q: *mut Fp, p: G1Affine| unsafe {
        *q = limbs(p.x);
        *q.wrapping_add(1) = limbs(p.y);
    };
    for _ in 0..30 {
        let a = (g * random_fr(&mut rng)) * random_fr(&mut rng);
        let b = (g * random_fr(&mut rng)).into_affine();
        put(acc, a);
        jdbl(acc, t);
        assert_eq!(affine(acc), (a + a).into_affine());
        put(acc, a);
        put_affine(q, b);
        jadd(acc, q, t);
        assert_eq!(affine(acc), (a + b).into_affine());
        // Equal points, opposite points, infinity on the left.
        put(acc, G1Projective::from(b) * Fr::one());
        jadd(acc, q, t);
        assert_eq!(affine(acc), (b + b).into_affine(), "a doubling");
        let scaled = a + a - a;
        put(acc, scaled);
        put_affine(q, a.into_affine());
        jadd(acc, q, t);
        assert_eq!(affine(acc), (a + a).into_affine(), "equal, Z not 1");
        put(acc, -scaled);
        jadd(acc, q, t);
        assert!(affine(acc).is_zero(), "opposite points");
        jadd(acc, q, t);
        assert_eq!(affine(acc), a.into_affine(), "infinity plus a point");
        jdbl(acc, t);
        put(acc, G1Projective::zero());
        jdbl(acc, t);
        assert!(affine(acc).is_zero(), "infinity doubled");
    }

    let (out, sub, tab) = (
        fp.wrapping_add(11),
        fp.wrapping_add(13),
        fp.wrapping_add(16),
    );
    let decoded = |bytes: &[u8; 48]| -> Option<Option<G1Affine>> {
        match decompress(bytes, out, sub, t, tab) {
            Decoded::Refused => None,
            Decoded::Infinity => Some(None),
            Decoded::Affine => Some(Some(unsafe {
                G1Affine::new_unchecked(fq(&*out), fq(&*out.wrapping_add(1)))
            })),
        }
    };
    let (mut in_g1, mut outside, mut off_curve) = (0, 0, 0);
    for round in 0..60 {
        let mut bytes = if round % 3 == 0 {
            compressed((g * random_fr(&mut rng)).into_affine())
        } else {
            // A random x: on the curve half the time, almost never in G1.
            let mut bytes = [0u8; 48];
            rng.fill(&mut bytes);
            bytes[0] = (bytes[0] & 0x1f) | 0x80 | (0x20 * (round as u8 % 2));
            bytes
        };
        for flip in [0u8, 0x20] {
            bytes[0] ^= flip;
            let mut x_bytes = bytes;
            x_bytes[0] &= 0x1f;
            let canonical = x_bytes[..] < Fq::MODULUS.to_bytes_be()[..];
            let x = Fq::from_be_bytes_mod_order(&x_bytes);
            let greatest = bytes[0] & 0x20 != 0;
            let point = G1Affine::get_point_from_x_unchecked(x, greatest).filter(|_| canonical);
            let want = point.filter(|p| p.is_in_correct_subgroup_assuming_on_curve());
            match (point.is_some(), want.is_some()) {
                (true, true) => in_g1 += 1,
                (true, false) => outside += 1,
                _ => off_curve += 1,
            }
            assert_eq!(decoded(&bytes), want.map(Some), "round {round}");
        }
    }
    assert!(in_g1 >= 40 && outside >= 20 && off_curve >= 20);
    let mut infinity = [0u8; 48];
    infinity[0] = 0xc0;
    assert_eq!(decoded(&infinity), Some(None));
}

/// ★ The Miller loop and the final exponentiation give arkworks' pairing
/// product: on random points of G1 (the first Jacobian with `Z ≠ 1`), the
/// value is `e(P1, −G2)·e(π, [τ]G2)` as arkworks computes it (its final
/// exponentiation raises to the same `3·(p^12 − 1)/r`).
#[test]
fn the_pairing_value_is_arkworks() {
    let mut rng = SplitMix(0x7061_6972);
    let mut w = work();
    let g = G1Affine::generator();
    let tau = kzg::tau_g2().unwrap();
    for _ in 0..3 {
        let p1 = (g * random_fr(&mut rng)) * random_fr(&mut rng);
        let pi = (g * random_fr(&mut rng)).into_affine();
        let fp = w.fp.as_mut_ptr();
        let fp2 = w.fp2.as_mut_ptr();
        let fp12 = w.fp12.as_mut_ptr();
        let buf = |i: usize| fp12.wrapping_add(i) as *mut Fp2;
        unsafe {
            *fp = limbs(p1.x);
            *fp.wrapping_add(1) = limbs(p1.y);
            *fp.wrapping_add(2) = limbs(p1.z);
            *fp.wrapping_add(3) = limbs(pi.x);
            *fp.wrapping_add(4) = limbs(pi.y);
            for i in 0..10 {
                *fp2.wrapping_add(i) = [[0; 6]; 2];
            }
        }
        let t = fp.wrapping_add(5);
        let f = miller(
            fp,
            fp.wrapping_add(3),
            [buf(0), buf(1)],
            fp2,
            fp2.wrapping_add(10),
            t,
            None,
        );
        conj12(f);
        let bufs = [buf(2), buf(3), buf(4), buf(5), buf(6), buf(7), buf(8)];
        let value = final_exponentiation(f, bufs, fp2.wrapping_add(12));
        let value = fq12(&unsafe { *(value as *const Fp12) });
        let want = Bls12_381::multi_pairing([p1.into_affine(), pi], [-G2Affine::generator(), tau]);
        assert_eq!(value, want.0);
        assert!(!is_one12(buf(3) as *const Fp2));
    }
}

// =========================================================================
// The check on inputs
// =========================================================================

/// ★ Every spec vector: the routine's answer is the software check's and the
/// vector's (a valid proof `Ok`, an invalid proof `VerificationFailed`,
/// invalid input another error). The calls a valid proof with a finite
/// proof point costs are printed and held under 38,000.
#[test]
fn the_spec_vectors_agree() {
    let mut most = [0u64; 2];
    let mut ran = 0;
    for line in SPEC_VECTORS
        .lines()
        .filter(|line| !line.starts_with('#') && !line.trim().is_empty())
    {
        let fields: Vec<&str> = line.split(' ').collect();
        let bytes: Vec<Vec<u8>> = fields[1..5].iter().map(|f| unhex(f)).collect();
        let (Ok(c), Ok(z), Ok(y), Ok(proof)) = (
            <[u8; 48]>::try_from(&bytes[0][..]),
            <[u8; 32]>::try_from(&bytes[1][..]),
            <[u8; 32]>::try_from(&bytes[2][..]),
            <[u8; 48]>::try_from(&bytes[3][..]),
        ) else {
            assert_eq!(fields[5], "null", "{}", fields[0]);
            continue;
        };
        let (ours, calls) = fast(&c, &z, &y, &proof);
        let software = kzg::verify_in_software(&c, &z, &y, &proof);
        assert_eq!(
            format!("{ours:?}"),
            format!("{software:?}"),
            "{}",
            fields[0]
        );
        match fields[5] {
            "true" => assert!(ours.is_ok(), "{}", fields[0]),
            "false" => assert!(
                matches!(ours, Err(CryptoError::VerificationFailed)),
                "{}",
                fields[0]
            ),
            _ => assert!(
                matches!(
                    ours,
                    Err(CryptoError::InvalidPoint(_) | CryptoError::InvalidInput(_))
                ),
                "{}",
                fields[0]
            ),
        }
        if calls[0] + calls[1] > most[0] + most[1] {
            most = calls;
        }
        ran += 1;
    }
    assert_eq!(ran, 114, "the vectors with fields of the right lengths");
    println!(
        "calls of the costliest vector: {} base field, {} extension",
        most[0], most[1]
    );
    assert!(most[0] + most[1] < 38_000 && most[1] > 15_000, "{most:?}");
}

/// A commitment, z, y, a proof, and what the input is.
type Input = ([u8; 48], [u8; 32], [u8; 32], [u8; 48], &'static str);

/// ★ The inputs built so that a verifier with one check missing accepts:
/// each is refused, as the software check refuses it, and the accepting
/// inputs they are built from are accepted.
#[test]
fn inputs_that_pass_a_verifier_with_one_check_missing_are_refused() {
    let hex48 = |h: &str| -> [u8; 48] { unhex(h).try_into().unwrap() };
    let mut inf = [0u8; 48];
    inf[0] = 0xc0;
    let two_g = hex48("a572cbea904d67468808c8eb50a9450c9721db309128012543902d0ac358a62ae28f75bb8f1c7c42c39a8c5529bf0f4e");
    let scalar = |n: u64| -> [u8; 32] { fr_be(Fr::from(n)) };
    let r_be: [u8; 32] = Fr::MODULUS.to_bytes_be().try_into().unwrap();
    let r_plus_2 = {
        let mut b = r_be;
        b[31] += 2;
        b
    };
    let with_first = |mut b: [u8; 48], first: u8| {
        b[0] = first;
        b
    };
    let zeros = [0u8; 48];
    let mut tail_one = inf;
    tail_one[47] = 1;
    let mut second_set = inf;
    second_set[1] = 0x10;
    let p_be: [u8; 48] = Fq::MODULUS.to_bytes_be().try_into().unwrap();
    let mut p_plus_1 = p_be;
    p_plus_1[47] += 1;

    // The accepting inputs: the twos polynomial at 0 with the proof at
    // infinity, and the zero polynomial.
    assert!(agree(
        &two_g,
        &scalar(0),
        &scalar(2),
        &inf,
        "the twos polynomial"
    ));
    assert!(agree(
        &inf,
        &scalar(5),
        &scalar(0),
        &inf,
        "the zero polynomial"
    ));

    let refused: Vec<Input> = vec![
        (
            hex48("bf73ddd4c9cd4de0d32470a193f4f1e3fb9926b584ad13e4aac0ffabba099c4f013b75ba40707c427d998c5529beb9f9"),
            scalar(0),
            scalar(2),
            inf,
            "x + p",
        ),
        (with_first(two_g, two_g[0] & 0x7f), scalar(0), scalar(2), inf, "no compression flag"),
        (two_g, scalar(0), r_plus_2, inf, "y = r + 2"),
        (two_g, r_be, scalar(2), inf, "z = r"),
        (two_g, scalar(0), r_be, inf, "y = r"),
        (two_g, scalar(0), scalar(2), with_first(zeros, 0x40), "the proof 40 00…"),
        (with_first(zeros, 0x40), scalar(0), scalar(0), inf, "the commitment 40 00…"),
        (with_first(zeros, 0x80), scalar(0), scalar(0), inf, "the order-3 point (0, 2)"),
        (with_first(zeros, 0xa0), scalar(0), scalar(0), inf, "the order-3 point (0, p − 2)"),
        (inf, scalar(0), scalar(0), with_first(zeros, 0x80), "the proof (0, 2)"),
        (two_g, scalar(0), scalar(2), with_first(zeros, 0xe0), "infinity with the sort flag"),
        (tail_one, scalar(0), scalar(0), inf, "infinity with a tail"),
        (with_first(zeros, 0xc1), scalar(0), scalar(0), inf, "infinity with a low flag bit"),
        (second_set, scalar(0), scalar(0), inf, "infinity with a second byte"),
        (with_first(p_be, p_be[0] | 0x80), scalar(0), scalar(0), inf, "x = p"),
        (with_first(p_plus_1, p_plus_1[0] | 0x80), scalar(0), scalar(0), inf, "x = p + 1"),
        (
            {
                let mut b = [0xff; 48];
                b[0] = 0x9f;
                b
            },
            scalar(0),
            scalar(0),
            inf,
            "x = 2^381 − 1",
        ),
    ];
    for (c, z, y, proof, what) in &refused {
        assert!(!agree(c, z, y, proof, what), "{what} is refused");
        let (ours, _) = fast(c, z, y, proof);
        assert!(
            matches!(
                ours,
                Err(CryptoError::InvalidPoint(_) | CryptoError::InvalidInput(_))
            ),
            "{what}: {ours:?}"
        );
    }

    // Well-formed inputs whose equation fails, each at a special case of the
    // routine: P1 at infinity with a finite proof, C = [y]G1 with a finite
    // proof, C = −π with z = 1, and the proof's sort flag flipped.
    let g = G1Affine::generator();
    let pi = (g * Fr::from(7u64)).into_affine();
    let (z, y) = (Fr::from(11u64), Fr::from(13u64));
    let c = (g * y - pi * z).into_affine();
    let failing = [
        (
            compressed(c),
            fr_be(z),
            fr_be(y),
            compressed(pi),
            "P1 at infinity",
        ),
        (
            compressed((g * y).into_affine()),
            fr_be(z),
            fr_be(y),
            compressed(pi),
            "C = [y]G1",
        ),
        (
            compressed(-pi),
            scalar(1),
            scalar(0),
            compressed(pi),
            "C = −π, z = 1",
        ),
        (
            two_g,
            scalar(0),
            scalar(2),
            compressed(g),
            "a finite proof for a constant",
        ),
        (
            compressed(pi),
            scalar(1),
            scalar(0),
            with_first(compressed(pi), compressed(pi)[0] ^ 0x20),
            "C = π against −π",
        ),
    ];
    for (c, z, y, proof, what) in &failing {
        assert!(!agree(c, z, y, proof, what), "{what} fails");
        let (ours, _) = fast(c, z, y, proof);
        assert!(
            matches!(ours, Err(CryptoError::VerificationFailed)),
            "{what}: {ours:?}"
        );
    }
    // And one that holds at a special case: C = [y]G1 with the proof at
    // infinity (P1 at infinity, both pairs dropped).
    assert!(agree(
        &compressed((g * y).into_affine()),
        &fr_be(z),
        &fr_be(y),
        &inf,
        "a constant polynomial"
    ));
}

/// The calls' address rule as the entry reads it.
#[test]
fn a_window_is_two_to_the_32() {
    assert!(within_one_window(0, 48));
    assert!(within_one_window((1 << 32) - 48, 48));
    assert!(!within_one_window((1 << 32) - 40, 48));
    assert!(within_one_window(u64::MAX - 95, 96));
    assert!(!within_one_window(u64::MAX - 94, 96));
    assert!(!within_one_window(0, (1 << 32) + 1));
}

#[test]
fn residue_requires_a_nonzero_sextic_and_zero_has_no_final_inverse() {
    let mut work = Work::new();
    assert!(!is_nonzero_sextic(&work.fp12[0]));
    work.fp12[0][1] = K.one;
    work.fp12[0][0] = K.one;
    assert!(!is_nonzero_sextic(&work.fp12[0]));
    work.fp12[0][1] = K.zero;
    assert!(is_nonzero_sextic(&work.fp12[0]));
    assert!(!finish_miller(&mut work, 1, 0));
}
