#[cfg(test)]
mod tests {
    use crate::errors::ByteConversionError;
    use crate::field::element::FieldElement;
    use crate::field::goldilocks::GoldilocksField;
    use crate::field::test_fields::u64_test_field::U64TestField;
    #[cfg(feature = "alloc")]
    use alloc::vec::Vec;
    use num_bigint::BigUint;
    #[cfg(feature = "alloc")]
    use proptest::collection;
    use proptest::{prelude::*, prop_compose, proptest, strategy::Strategy};

    #[test]
    fn test_std_iter_sum_field_element() {
        let n = 164;
        const MODULUS: u64 = 18446744069414584321;
        assert_eq!(
            (0..n)
                .map(|x| { FieldElement::<U64TestField>::from(x) })
                .sum::<FieldElement<U64TestField>>()
                .to_raw(),
            ((n - 1) as f64 / 2. * ((n - 1) as f64 + 1.)) as u64 % MODULUS
        );
    }

    type GF = GoldilocksField;
    type Gfe = FieldElement<GF>;

    /// Equal elements hash alike whichever word holds them: a raw word at or
    /// above p hashes as its residue, in the base field and in a cubic limb.
    #[cfg(feature = "std")]
    #[test]
    fn hash_agrees_with_eq_for_both_encodings() {
        use crate::field::extensions_goldilocks::Fp3E;
        use crate::field::goldilocks::GOLDILOCKS_PRIME as P;
        use std::collections::HashSet;
        use std::hash::BuildHasher;
        let state = std::collections::hash_map::RandomState::new();
        for v in [0u64, 1, (1 << 32) - 2] {
            let (raw, canonical) = (Gfe::from_raw(v + P), Gfe::from(v));
            assert_eq!(raw, canonical);
            assert_eq!(state.hash_one(raw), state.hash_one(canonical), "{v}");
            let (raw, canonical) = (
                Fp3E::new([Gfe::from(2u64), Gfe::from_raw(v + P), Gfe::from(3u64)]),
                Fp3E::new([Gfe::from(2u64), Gfe::from(v), Gfe::from(3u64)]),
            );
            assert_eq!(raw, canonical);
            assert_eq!(state.hash_one(raw), state.hash_one(canonical), "cubic {v}");
        }
        // `p − 1 + 1` is held as the raw word p: a set holds zero once.
        let sum = Gfe::from(P - 1) + Gfe::one();
        let set: HashSet<Gfe> = [sum, Gfe::zero()].into_iter().collect();
        assert_eq!(set.len(), 1);
    }

    /// The serde decoder refuses a value too short for the base type (an
    /// error, not a panic) and holds an unreduced word as its residue.
    #[cfg(feature = "lambdaworks-serde-binary")]
    #[test]
    fn serde_binary_refuses_malformed_value() {
        use crate::field::extensions_goldilocks::Fp3E;
        use crate::field::goldilocks::GOLDILOCKS_PRIME as P;
        use serde::Deserialize;
        use serde::de::value::{Error, SeqDeserializer};
        fn decode<T: for<'de> Deserialize<'de>>(bytes: Vec<u8>) -> Result<T, Error> {
            T::deserialize(SeqDeserializer::<_, Error>::new(core::iter::once(bytes)))
        }
        assert!(decode::<Gfe>(vec![0u8; 7]).is_err());
        assert!(decode::<Gfe>(Vec::new()).is_err());
        assert!(decode::<Fp3E>(vec![0u8; 23]).is_err());
        let five = decode::<Gfe>((P + 5).to_be_bytes().to_vec()).expect("8 bytes");
        assert_eq!(*five.value(), 5);
        let one = decode::<Gfe>(1u64.to_be_bytes().to_vec()).expect("8 bytes");
        assert_eq!(one, Gfe::one());
    }

    #[test]
    fn from_hex_1a_is_26_for_goldilocks() {
        assert_eq!(Gfe::from_hex("1a").unwrap(), Gfe::from(26u64))
    }

    #[test]
    fn construct_new_field_element_from_empty_string_errs() {
        assert!(Gfe::from_hex("").is_err());
    }

    prop_compose! {
        fn field_element()(num in any::<u64>().prop_filter("Avoid null coefficients", |x| x != &0)) -> Gfe {
            Gfe::from(num)
        }
    }

    prop_compose! {
        #[cfg(feature = "alloc")]
        fn field_vec(max_exp: u8)(vec in collection::vec(field_element(), 0..1 << max_exp)) -> Vec<Gfe> {
            vec
        }
    }

    proptest! {
        #[cfg(feature = "alloc")]
        #[test]
        fn test_inplace_batch_inverse_returns_inverses(vec in field_vec(10)) {
            let input: Vec<_> = vec.into_iter().filter(|x| x != &Gfe::zero()).collect();
            let mut inverses = input.clone();
            FieldElement::inplace_batch_inverse(&mut inverses).unwrap();

            for (i, x) in inverses.into_iter().enumerate() {
                prop_assert_eq!(x * input[i], Gfe::one());
            }
        }
    }

    #[cfg(all(feature = "alloc", feature = "parallel"))]
    #[test]
    fn test_inplace_batch_inverse_parallel_path() {
        // Slice size must exceed the parallel threshold (1 << 16) so the
        // parallel branch is actually exercised. Test under several thread
        // counts to catch chunking bugs.
        use rayon::ThreadPoolBuilder;

        let n = (1 << 16) + 17;
        let input: Vec<Gfe> = (1..=n as u64).map(Gfe::from).collect();

        for num_threads in [1, 2, 4, 8] {
            let pool = ThreadPoolBuilder::new()
                .num_threads(num_threads)
                .build()
                .unwrap();

            pool.install(|| {
                let mut inverses = input.clone();
                FieldElement::inplace_batch_inverse(&mut inverses).unwrap();
                for (i, x) in inverses.into_iter().enumerate() {
                    assert_eq!(
                        x * input[i],
                        Gfe::one(),
                        "x * inv(x) != 1 with {} threads at index {}",
                        num_threads,
                        i
                    );
                }
            });
        }
    }

    #[cfg(all(feature = "alloc", feature = "parallel"))]
    #[test]
    fn test_inplace_batch_inverse_parallel_zero_returns_err_without_mutation() {
        // A zero in the slice must produce InvZeroError and leave the input
        // unchanged (all-or-nothing semantics, matching the sequential path).
        let n = (1 << 16) + 1;
        let mut input: Vec<Gfe> = (1..=n as u64).map(Gfe::from).collect();
        input[n / 2] = Gfe::zero();
        let snapshot = input.clone();

        let result = FieldElement::inplace_batch_inverse(&mut input);
        assert!(result.is_err());
        assert_eq!(input, snapshot, "input was partially mutated on Err");
    }

    // Tests for BigUint conversion using Goldilocks field.
    #[test]
    fn non_reduced_biguint_value_conversion_errors_goldilocks() {
        // Goldilocks modulus = 2^64 - 2^32 + 1 = 18446744069414584321
        let value = BigUint::from(18446744069414584321u64);
        let result = Gfe::try_from(value);
        assert_eq!(result, Err(ByteConversionError::ValueNotReduced));
    }

    #[test]
    fn test_hex_string_conversion_goldilocks() {
        let hex_str = "0x0a";
        let fe = Gfe::from_hex_str(hex_str).unwrap();
        assert_eq!(fe, Gfe::from(10u64));
        assert_eq!(fe.to_hex_str(), "0x0A");
    }

    #[test]
    fn test_invalid_hex_string_goldilocks() {
        let hex_str = "0xzz";
        let result = Gfe::from_hex_str(hex_str);
        assert!(result.is_err());
    }

    #[test]
    fn test_empty_hex_string() {
        let hex_str = "";
        let result = Gfe::from_hex_str(hex_str);
        assert!(result.is_err());
    }
}
