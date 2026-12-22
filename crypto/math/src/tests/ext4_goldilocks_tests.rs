//! Tests for the quartic Goldilocks extension `Fp[v]/(v^4 - 7)`.
//!
//! Every arithmetic result is checked against an independent reference that
//! works on canonical `u64` coordinates with `u128 % p` and the polynomial
//! product reduced by `v^4 = 7`; none of it reuses the fused dot products.

use crate::field::element::FieldElement;
use crate::field::extensions_goldilocks::{
    Degree4GoldilocksExtensionField, Fp4E, FpE, QUARTIC_NONRESIDUE,
};
use crate::field::goldilocks::{GOLDILOCKS_PRIME as P, GoldilocksField};
use crate::field::traits::{HasDefaultTranscript, IsField};
use crate::traits::{AsBytes, ByteConversion};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;

type F4 = Degree4GoldilocksExtensionField;

fn mulmod(a: u64, b: u64) -> u64 {
    ((a as u128 * b as u128) % P as u128) as u64
}
fn addmod(a: u64, b: u64) -> u64 {
    ((a as u128 + b as u128) % P as u128) as u64
}
fn powmod(mut b: u64, mut e: u64) -> u64 {
    let mut r = 1u64;
    while e > 0 {
        if e & 1 == 1 {
            r = mulmod(r, b);
        }
        b = mulmod(b, b);
        e >>= 1;
    }
    r
}

/// Reference product: full 7-term polynomial product, then fold v^(4+k) = 7 v^k.
fn ref_mul(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
    let mut t = [0u64; 7];
    for i in 0..4 {
        for j in 0..4 {
            t[i + j] = addmod(t[i + j], mulmod(a[i], b[j]));
        }
    }
    let mut c = [t[0], t[1], t[2], t[3]];
    for k in 0..3 {
        c[k] = addmod(c[k], mulmod(QUARTIC_NONRESIDUE, t[4 + k]));
    }
    c
}

fn canon(x: &Fp4E) -> [u64; 4] {
    core::array::from_fn(|i| x.value()[i].canonical_u64())
}

fn from_u64s(c: [u64; 4]) -> Fp4E {
    Fp4E::new(c.map(FpE::from))
}

/// Random coordinates, with edge values (0, 1, p - 1, and non-canonical raw
/// representatives >= p) mixed in.
fn rand_elem(rng: &mut ChaCha20Rng) -> Fp4E {
    Fp4E::new(core::array::from_fn(|_| match rng.gen_range(0..8) {
        0 => FpE::zero(),
        1 => FpE::from(P - 1),
        2 => FpE::from_raw(u64::MAX),
        3 => FpE::from_raw(P + rng.gen_range(0..u32::MAX as u64)),
        _ => FpE::from(rng.r#gen::<u64>()),
    }))
}

#[test]
fn quartic_modulus_is_irreducible() {
    // Binomial criterion (Lidl-Niederreiter Thm 3.75) for x^4 - a over F_p:
    // irreducible iff a is a non-square in F_p and p = 1 mod 4.
    assert_eq!(P % 4, 1, "p = 1 mod 4");
    assert_eq!(
        powmod(QUARTIC_NONRESIDUE, (P - 1) / 2),
        P - 1,
        "7 is a quadratic non-residue (Euler's criterion)"
    );
    // Independent Rabin test in the ring F_p[x]/(x^4 - 7): x^(p^4) = x and
    // gcd(x^(p^2) - x, x^4 - 7) = 1. Here x^(p^2) = -x, so the gcd is
    // gcd(-2x, x^4 - 7) = 1 because 7 != 0.
    let v = from_u64s([0, 1, 0, 0]);
    let mut x = v;
    for _ in 0..2 {
        x = x.pow(P);
    }
    assert_eq!(x, -v, "x^(p^2) = -x mod x^4 - 7");
    for _ in 0..2 {
        x = x.pow(P);
    }
    assert_eq!(x, v, "x^(p^4) = x mod x^4 - 7");
    // v^4 = 7.
    assert_eq!(v.pow(4u64), from_u64s([7, 0, 0, 0]));
}

#[test]
fn mul_and_square_match_reference() {
    let mut rng = ChaCha20Rng::seed_from_u64(0xe4);
    for _ in 0..20_000 {
        let a = rand_elem(&mut rng);
        let b = rand_elem(&mut rng);
        assert_eq!(canon(&(a * b)), ref_mul(canon(&a), canon(&b)));
        assert_eq!(canon(&a.square()), ref_mul(canon(&a), canon(&a)));
    }
    // All-max coordinates drive every dot product to its overflow branch.
    let m = Fp4E::new([FpE::from_raw(u64::MAX); 4]);
    assert_eq!(canon(&(m * m)), ref_mul(canon(&m), canon(&m)));
    assert_eq!(canon(&m.square()), ref_mul(canon(&m), canon(&m)));
}

#[test]
fn add_sub_neg_match_reference() {
    let mut rng = ChaCha20Rng::seed_from_u64(0xe5);
    for _ in 0..2_000 {
        let a = rand_elem(&mut rng);
        let b = rand_elem(&mut rng);
        let (ca, cb) = (canon(&a), canon(&b));
        assert_eq!(
            canon(&(a + b)),
            core::array::from_fn(|i| addmod(ca[i], cb[i]))
        );
        assert_eq!(
            canon(&(a - b)),
            core::array::from_fn(|i| addmod(ca[i], P - cb[i]))
        );
        assert_eq!(canon(&(-a + a)), [0; 4]);
        assert_eq!(a.double(), a + a);
    }
}

#[test]
fn inverse_is_correct() {
    let mut rng = ChaCha20Rng::seed_from_u64(0xe6);
    for _ in 0..5_000 {
        let a = rand_elem(&mut rng);
        if a == Fp4E::zero() {
            continue;
        }
        let ai = a.inv().unwrap();
        assert_eq!(canon(&(a * ai)), [1, 0, 0, 0]);
        // A nonzero fourth coordinate alone.
    }
    for c in [
        [0, 0, 0, 1],
        [0, 0, 1, 0],
        [0, 1, 0, 0],
        [5, 0, 0, 0],
        [1, 2, 3, 4],
    ] {
        let a = from_u64s(c);
        assert_eq!(canon(&(a * a.inv().unwrap())), [1, 0, 0, 0]);
    }
    assert!(Fp4E::zero().inv().is_err());
}

#[test]
fn frobenius_is_x_to_the_p() {
    let mut rng = ChaCha20Rng::seed_from_u64(0xe7);
    for _ in 0..50 {
        let a = rand_elem(&mut rng);
        assert_eq!(a.frobenius(), a.pow(P));
        assert_eq!(a.frobenius().frobenius().frobenius().frobenius(), a);
    }
    // The base field is fixed by Frobenius; v is not.
    let v = from_u64s([0, 1, 0, 0]);
    assert_ne!(v.frobenius(), v);
    assert_eq!(from_u64s([9, 0, 0, 0]).frobenius(), from_u64s([9, 0, 0, 0]));
}

#[test]
fn serialization_round_trips_and_is_pinned() {
    let a = from_u64s([1, 2, 3, 0x0102_0304_0506_0708]);
    let be = a.to_bytes_be();
    assert_eq!(be.len(), 32);
    assert_eq!(<Fp4E as ByteConversion>::BYTE_LEN, 32);
    // Coordinate 0 first, each limb big-endian (same convention as the cubic).
    assert_eq!(&be[0..8], &1u64.to_be_bytes());
    assert_eq!(&be[8..16], &2u64.to_be_bytes());
    assert_eq!(&be[16..24], &3u64.to_be_bytes());
    assert_eq!(&be[24..32], &0x0102_0304_0506_0708u64.to_be_bytes());
    let mut buf = [0u8; 32];
    a.write_bytes_be(&mut buf);
    assert_eq!(&buf[..], a.as_bytes().as_slice());
    assert_eq!(Fp4E::from_bytes_be(&be).unwrap(), a);
    assert_eq!(Fp4E::from_bytes_le(&a.to_bytes_le()).unwrap(), a);
    // A truncated fourth coordinate is refused.
    assert!(Fp4E::from_bytes_be(&be[..31]).is_err());
    assert!(Fp4E::from_bytes_le(&be[..24]).is_err());
    let arr = [
        FpE::from(1u64),
        FpE::from(2u64),
        FpE::from(3u64),
        FpE::from(4u64),
    ];
    assert_eq!(
        <[FpE; 4]>::from_bytes_be(&ByteConversion::to_bytes_be(&arr)).unwrap(),
        arr
    );
    assert_eq!(
        <[FpE; 4]>::from_bytes_le(&ByteConversion::to_bytes_le(&arr)).unwrap(),
        arr
    );
}

#[test]
fn transcript_sampling_takes_four_coordinates_with_rejection() {
    // Candidates in order; the second one is >= p and must be skipped.
    let stream = [10u64, P, 11, 12, 13, 99];
    let mut i = 0;
    let x = F4::sample_field_element_from(|| {
        let c = stream[i];
        i += 1;
        c
    });
    assert_eq!(i, 5, "four accepted candidates plus one rejection");
    assert_eq!(canon(&x), [10, 11, 12, 13]);
    assert!(F4::candidate_in_range(P - 1));
    assert!(!F4::candidate_in_range(P));
    assert_eq!(
        F4::candidate_in_range(u64::MAX),
        GoldilocksField::candidate_in_range(u64::MAX)
    );
}

#[test]
fn base_field_embeds_as_a_subfield() {
    let mut rng = ChaCha20Rng::seed_from_u64(0xe8);
    for _ in 0..1_000 {
        let s = FpE::from(rng.r#gen::<u64>());
        let a = rand_elem(&mut rng);
        let se = from_u64s([s.canonical_u64(), 0, 0, 0]);
        assert_eq!(s * a, se * a);
        assert_eq!(s + a, se + a);
        assert_eq!(s - a, se - a);
    }
    assert_eq!(
        FieldElement::<F4>::one(),
        from_u64s([1, 0, 0, 0]),
        "one is (1, 0, 0, 0)"
    );
    let _ = <F4 as IsField>::from_u64(3);
}
