use crate::field::{
    element::FieldElement,
    extensions_goldilocks::{Fp2E, Fp3E},
    goldilocks::GoldilocksField,
};

type FpE = FieldElement<GoldilocksField>;

// =====================================================
// QUADRATIC EXTENSION TESTS
// =====================================================

#[test]
fn test_fp2_add() {
    let a = Fp2E::new([FpE::from(0u64), FpE::from(3u64)]);
    let b = Fp2E::new([FpE::from(2u64), FpE::from(8u64)]);
    let expected = Fp2E::new([FpE::from(2u64), FpE::from(11u64)]);
    assert_eq!(a + b, expected);
}

#[test]
fn test_fp2_sub() {
    let a = Fp2E::new([FpE::from(10u64), FpE::from(5u64)]);
    let b = Fp2E::new([FpE::from(3u64), FpE::from(2u64)]);
    let expected = Fp2E::new([FpE::from(7u64), FpE::from(3u64)]);
    assert_eq!(a - b, expected);
}

#[test]
fn test_fp2_mul_by_zero() {
    let a = Fp2E::new([FpE::from(12u64), FpE::from(5u64)]);
    let zero = Fp2E::zero();
    assert_eq!(a * zero, zero);
}

#[test]
fn test_fp2_div() {
    let a = Fp2E::new([FpE::from(12u64), FpE::from(5u64)]);
    let b = Fp2E::new([FpE::from(4u64), FpE::from(2u64)]);
    let result = (a / b).unwrap();
    assert_eq!(result * b, a);
}

#[test]
fn test_fp2_pow() {
    let a = Fp2E::new([FpE::from(2u64), FpE::from(3u64)]);
    let a_squared = a * a;
    let a_cubed = a_squared * a;
    assert_eq!(a.pow(2u64), a_squared);
    assert_eq!(a.pow(3u64), a_cubed);
}

#[test]
fn test_fp2_conjugate() {
    let a = Fp2E::new([FpE::from(12u64), FpE::from(5u64)]);
    let expected = Fp2E::new([FpE::from(12u64), -FpE::from(5u64)]);
    assert_eq!(a.conjugate(), expected);
}

#[test]
fn test_fp2_double() {
    let a = Fp2E::new([FpE::from(7u64), FpE::from(11u64)]);
    assert_eq!(a.double(), a + a);
}

// =====================================================
// CUBIC EXTENSION TESTS
// =====================================================

#[test]
fn test_fp3_add() {
    let a = Fp3E::new([FpE::from(1u64), FpE::from(2u64), FpE::from(3u64)]);
    let b = Fp3E::new([FpE::from(4u64), FpE::from(5u64), FpE::from(6u64)]);
    let expected = Fp3E::new([FpE::from(5u64), FpE::from(7u64), FpE::from(9u64)]);
    assert_eq!(a + b, expected);
}

#[test]
fn test_fp3_sub() {
    let a = Fp3E::new([FpE::from(10u64), FpE::from(8u64), FpE::from(6u64)]);
    let b = Fp3E::new([FpE::from(3u64), FpE::from(2u64), FpE::from(1u64)]);
    let expected = Fp3E::new([FpE::from(7u64), FpE::from(6u64), FpE::from(5u64)]);
    assert_eq!(a - b, expected);
}

#[test]
fn test_fp3_mul_by_zero() {
    let a = Fp3E::new([FpE::from(12u64), FpE::from(5u64), FpE::from(7u64)]);
    let zero = Fp3E::zero();
    assert_eq!(a * zero, zero);
}

#[test]
fn test_fp3_div() {
    let a = Fp3E::new([FpE::from(12u64), FpE::from(5u64), FpE::from(7u64)]);
    let b = Fp3E::new([FpE::from(4u64), FpE::from(2u64), FpE::from(3u64)]);
    let result = (a / b).unwrap();
    assert_eq!(result * b, a);
}

#[test]
fn test_fp3_pow() {
    let a = Fp3E::new([FpE::from(2u64), FpE::from(3u64), FpE::from(4u64)]);
    let a_squared = a * a;
    let a_cubed = a_squared * a;
    assert_eq!(a.pow(2u64), a_squared);
    assert_eq!(a.pow(3u64), a_cubed);
}

#[test]
fn test_fp3_double() {
    let a = Fp3E::new([FpE::from(7u64), FpE::from(11u64), FpE::from(13u64)]);
    assert_eq!(a.double(), a + a);
}

// =====================================================
// EMBEDDING TESTS (Base field into extension)
// =====================================================

#[test]
fn test_fp2_from_base() {
    let base = FpE::from(42u64);
    let ext = Fp2E::from(42u64);
    assert_eq!(ext.value()[0], base);
    assert_eq!(ext.value()[1], FpE::zero());
}

#[test]
fn test_fp3_from_base() {
    let base = FpE::from(42u64);
    let ext = Fp3E::from(42u64);
    assert_eq!(ext.value()[0], base);
    assert_eq!(ext.value()[1], FpE::zero());
    assert_eq!(ext.value()[2], FpE::zero());
}

#[test]
fn test_fp2_base_mul() {
    let a = FpE::from(5u64);
    let b = Fp2E::new([FpE::from(2u64), FpE::from(3u64)]);
    let result = a * b;
    let expected = Fp2E::new([FpE::from(10u64), FpE::from(15u64)]);
    assert_eq!(result, expected);
}

#[test]
fn test_fp3_base_mul() {
    let a = FpE::from(5u64);
    let b = Fp3E::new([FpE::from(2u64), FpE::from(3u64), FpE::from(4u64)]);
    let result = a * b;
    let expected = Fp3E::new([FpE::from(10u64), FpE::from(15u64), FpE::from(20u64)]);
    assert_eq!(result, expected);
}

// =====================================================
// ASSOCIATIVITY AND DISTRIBUTIVITY TESTS
// =====================================================

// =====================================================
// LARGE VALUE TESTS
// =====================================================

// =====================================================
// BATCH INVERSE TESTS
// =====================================================

#[test]
fn test_fp2_batch_inverse() {
    let a = Fp2E::new([FpE::from(2u64), FpE::from(3u64)]);
    let b = Fp2E::new([FpE::from(4u64), FpE::from(5u64)]);
    let c = Fp2E::new([FpE::from(6u64), FpE::from(7u64)]);
    let d = Fp2E::new([FpE::from(8u64), FpE::from(9u64)]);

    let original = [a, b, c, d];
    let mut to_invert = original;

    Fp2E::inplace_batch_inverse(&mut to_invert).unwrap();

    // Verify each element was correctly inverted
    for (inv, orig) in to_invert.iter().zip(original.iter()) {
        assert_eq!(*inv * *orig, Fp2E::one());
    }
}

#[test]
fn test_fp2_batch_inverse_empty() {
    let mut empty: [Fp2E; 0] = [];
    assert!(Fp2E::inplace_batch_inverse(&mut empty).is_ok());
}

#[test]
fn test_fp3_batch_inverse() {
    let a = Fp3E::new([FpE::from(2u64), FpE::from(3u64), FpE::from(4u64)]);
    let b = Fp3E::new([FpE::from(5u64), FpE::from(6u64), FpE::from(7u64)]);
    let c = Fp3E::new([FpE::from(8u64), FpE::from(9u64), FpE::from(10u64)]);
    let d = Fp3E::new([FpE::from(11u64), FpE::from(12u64), FpE::from(13u64)]);

    let original = [a, b, c, d];
    let mut to_invert = original;

    Fp3E::inplace_batch_inverse(&mut to_invert).unwrap();

    // Verify each element was correctly inverted
    for (inv, orig) in to_invert.iter().zip(original.iter()) {
        assert_eq!(*inv * *orig, Fp3E::one());
    }
}

#[test]
fn test_fp2_batch_inverse_large() {
    // Test with larger batch
    let elements: Vec<Fp2E> = (1u64..=20)
        .map(|i| Fp2E::new([FpE::from(i), FpE::from(i + 100)]))
        .collect();

    let original = elements.clone();
    let mut to_invert = elements;

    Fp2E::inplace_batch_inverse(&mut to_invert).unwrap();

    for (inv, orig) in to_invert.iter().zip(original.iter()) {
        assert_eq!(*inv * *orig, Fp2E::one());
    }
}

#[test]
fn test_fp3_batch_inverse_large() {
    // Test with larger batch
    let elements: Vec<Fp3E> = (1u64..=20)
        .map(|i| Fp3E::new([FpE::from(i), FpE::from(i + 100), FpE::from(i + 200)]))
        .collect();

    let original = elements.clone();
    let mut to_invert = elements;

    Fp3E::inplace_batch_inverse(&mut to_invert).unwrap();

    for (inv, orig) in to_invert.iter().zip(original.iter()) {
        assert_eq!(*inv * *orig, Fp3E::one());
    }
}

#[test]
fn test_fp2_from_i64_negative() {
    use crate::field::goldilocks::GOLDILOCKS_PRIME;
    let a = Fp2E::from_i64(-1);
    assert_eq!(a, Fp2E::new([FpE::from(GOLDILOCKS_PRIME - 1), FpE::zero()]));
}

#[test]
fn test_fp2_from_i64_arithmetic() {
    let a = Fp2E::from_i64(10);
    let b = Fp2E::from_i64(-3);
    assert_eq!(a + b, Fp2E::from_i64(7));
}

#[test]
fn test_fp3_from_i64_negative() {
    use crate::field::goldilocks::GOLDILOCKS_PRIME;
    let a = Fp3E::from_i64(-1);
    assert_eq!(
        a,
        Fp3E::new([FpE::from(GOLDILOCKS_PRIME - 1), FpE::zero(), FpE::zero()])
    );
}

#[test]
fn test_fp3_from_i64_arithmetic() {
    let a = Fp3E::from_i64(10);
    let b = Fp3E::from_i64(-3);
    assert_eq!(a + b, Fp3E::from_i64(7));
}

// =====================================================
// CUBIC MULTIPLY, SQUARE AND INVERSE AT LARGE LIMBS
// =====================================================

/// The cubic field's arithmetic against an independent reference at limbs
/// where the 128-bit sums wrap: `dot_product_3`'s and `dot_product_2`'s
/// overflow corrections and `reduce128`'s borrow path run only there. Limbs are
/// raw words, canonical or not (`from_raw`), as arithmetic leaves them.
mod large_limbs {
    use super::*;
    use crate::field::goldilocks::GOLDILOCKS_PRIME as P;
    use proptest::prelude::*;

    const EDGES: [u64; 8] = [0, 1, (1 << 32) - 1, 1 << 32, P - 1, P, P + 1, u64::MAX];

    fn fp3(limbs: [u64; 3]) -> Fp3E {
        Fp3E::new(limbs.map(FpE::from_raw))
    }

    fn canonical(x: &Fp3E) -> [u64; 3] {
        let v = x.value();
        [
            v[0].canonical_u64(),
            v[1].canonical_u64(),
            v[2].canonical_u64(),
        ]
    }

    /// `(a0 + a1·w + a2·w²)(b0 + b1·w + b2·w²)` mod `w³ − 2`, schoolbook
    /// over `u128` with `%`: no shared code with the field.
    fn reference_mul(a: [u64; 3], b: [u64; 3]) -> [u64; 3] {
        let p = P as u128;
        let mut c = [0u128; 5];
        for i in 0..3 {
            for j in 0..3 {
                c[i + j] = (c[i + j] + (a[i] as u128 % p) * (b[j] as u128 % p) % p) % p;
            }
        }
        [
            ((c[0] + 2 * c[3]) % p) as u64,
            ((c[1] + 2 * c[4]) % p) as u64,
            c[2] as u64,
        ]
    }

    fn check(a: [u64; 3], b: [u64; 3]) {
        let (x, y) = (fp3(a), fp3(b));
        assert_eq!(canonical(&(x * y)), reference_mul(a, b), "{a:?} · {b:?}");
        assert_eq!(canonical(&x.square()), reference_mul(a, a), "{a:?}²");
        if reference_mul(a, [1, 0, 0]) != [0, 0, 0] {
            let inv = x.inv().unwrap_or_else(|e| panic!("{a:?}⁻¹: {e:?}"));
            assert_eq!(x * inv, Fp3E::one(), "{a:?} · {a:?}⁻¹");
        }
    }

    #[test]
    fn fp3_mul_square_inv_match_reference() {
        let triples: Vec<[u64; 3]> = EDGES
            .iter()
            .flat_map(|&a0| {
                EDGES
                    .iter()
                    .flat_map(move |&a1| EDGES.iter().map(move |&a2| [a0, a1, a2]))
            })
            .collect();
        for &a in &triples {
            for &b in &triples {
                check(a, b);
            }
        }
    }

    /// Every encoding of zero (each limb 0 or p) has no inverse.
    #[test]
    fn fp3_zero_has_no_inverse_in_any_encoding() {
        for bits in 0..8u32 {
            let limbs = [0, 1, 2].map(|i| if bits >> i & 1 == 1 { P } else { 0 });
            assert!(fp3(limbs).inv().is_err(), "{limbs:?}");
        }
    }

    proptest! {
        #[test]
        fn fp3_mul_square_inv_match_reference_full_range(
            a in any::<[u64; 3]>(),
            b in any::<[u64; 3]>(),
        ) {
            check(a, b);
        }
    }
}

#[test]
fn test_fp3_large_values() {
    let a = Fp3E::new([
        FpE::from(18446744069414584300u64),
        FpE::from(12345678901234567u64),
        FpE::from(98765432109876543u64),
    ]);
    let b = Fp3E::new([
        FpE::from(9876543210987654u64),
        FpE::from(11111111111111111u64),
        FpE::from(22222222222222222u64),
    ]);

    let a_inv = a.inv().unwrap();
    assert_eq!(a * a_inv, Fp3E::one());

    let result = (a / b).unwrap();
    assert_eq!(result * b, a);
}

#[test]
fn test_fp3_square_equals_mul() {
    let a = Fp3E::new([FpE::from(7u64), FpE::from(11u64), FpE::from(13u64)]);
    assert_eq!(a.square(), a * a);
}

#[test]
fn test_fp3_inv() {
    let a = Fp3E::new([FpE::from(12u64), FpE::from(5u64), FpE::from(7u64)]);
    let a_inv = a.inv().unwrap();
    assert_eq!(a * a_inv, Fp3E::one());
}
