use super::{repeated_g2, vectors};

fn check_repeated_g2(curve: repeated_g2::Curve) {
    use crate::LambdaVmEcsmCrypto;
    use ethrex_crypto::{Crypto, NativeCrypto};
    use vectors::{call_with_gas, Outcome};

    let address = curve.address();
    let mut outcomes = [0; 3];
    for (i, input) in repeated_g2::cases(curve, 224).into_iter().enumerate() {
        let gas = curve.gas(input.len());
        let native = call_with_gas(address, &input, &NativeCrypto, gas);
        assert_eq!(
            call_with_gas(address, &input, &LambdaVmEcsmCrypto, gas),
            native,
            "{curve:?} input {i}"
        );
        match native {
            Outcome::Success {
                output,
                gas: charged,
            } => {
                assert!(i % 32 < 16, "invalid input {i} accepted");
                assert_eq!(charged, gas);
                outcomes[usize::from(output[31])] += 1;
                if i % 2 == 0 {
                    assert_eq!(output[31], 1, "balanced product {i}");
                }
            }
            Outcome::Halt if i % 32 >= 16 => outcomes[2] += 1,
            other => panic!("{curve:?} input {i}: {other:?}"),
        }
        assert_eq!(
            call_with_gas(address, &input, &LambdaVmEcsmCrypto, gas - 1),
            Outcome::Halt
        );
    }
    assert!(outcomes.iter().all(|&n| n > 0));
    for input in repeated_g2::adjacency(curve) {
        assert_eq!(
            vectors::call(address, &input, &LambdaVmEcsmCrypto),
            vectors::call(address, &input, &NativeCrypto)
        );
    }

    // LEVM collapses point errors to one halt. Check which point failed at the
    // provider boundary too, using the native error for the isolated prefix.
    let provider_result = |input: &[u8], provider: &dyn Crypto| {
        let result = match curve {
            repeated_g2::Curve::Bn254 => provider.bn254_pairing_check(
                &input
                    .chunks_exact(192)
                    .map(|pair| pair.split_at(64))
                    .collect::<Vec<_>>(),
            ),
            repeated_g2::Curve::Bls => provider.bls12_381_pairing_check(
                &input
                    .chunks_exact(384)
                    .map(|pair| {
                        let c = |i: usize| pair[i * 64 + 16..(i + 1) * 64].try_into().unwrap();
                        ((c(0), c(1)), (c(2), c(3), c(4), c(5)))
                    })
                    .collect::<Vec<_>>(),
            ),
        };
        format!("{:?}", result.unwrap_err())
    };
    let errors = repeated_g2::error_order(curve).map(|(prefix, both)| {
        let expected = provider_result(&prefix, &NativeCrypto);
        assert_eq!(provider_result(&both, &NativeCrypto), expected);
        assert_eq!(provider_result(&both, &LambdaVmEcsmCrypto), expected);
        expected
    });
    assert_ne!(
        errors[0], errors[1],
        "G1 and G2 failures must be distinguishable"
    );
}

#[test]
fn bn254_pairing_repeated_g2_differential() {
    check_repeated_g2(repeated_g2::Curve::Bn254);
}

#[test]
fn bls_pairing_repeated_g2_differential() {
    check_repeated_g2(repeated_g2::Curve::Bls);
}
