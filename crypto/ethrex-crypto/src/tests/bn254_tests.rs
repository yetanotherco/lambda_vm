use super::vectors::{call_with_gas, parse_vector, Outcome};
use crate::LambdaVmEcsmCrypto;
use ethrex_crypto::{Crypto, NativeCrypto};
use std::io::Read;

#[test]
fn bn254_precompile_vectors_match_software() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata");
    for (address, file) in [
        (6, "go-ethereum/bn256Add.json.gz"),
        (7, "go-ethereum/bn256ScalarMul.json.gz"),
        (8, "go-ethereum/bn256Pairing.json.gz"),
        (0, "execution-specs/bn254.json.gz"),
    ] {
        let mut data = Vec::new();
        flate2::read::GzDecoder::new(std::fs::File::open(dir.join(file)).unwrap())
            .read_to_end(&mut data)
            .unwrap();
        let rows: Vec<serde_json::Value> = serde_json::from_slice(&data).unwrap();
        for row in rows {
            let case = parse_vector(file, &row);
            let addr = row["Address"].as_u64().unwrap_or(address) as u8;
            let gas = row["StartGas"].as_u64().unwrap_or(1 << 40);
            for crypto in [&LambdaVmEcsmCrypto as &dyn Crypto, &NativeCrypto] {
                assert_eq!(
                    call_with_gas(addr, &case.input, crypto, gas),
                    case.outcome(),
                    "{}",
                    case.name
                );
            }
        }
    }
}

#[test]
fn bn254_random_differential() {
    for (address, input, expected) in bn254_cases::random_cases() {
        for crypto in [&LambdaVmEcsmCrypto as &dyn Crypto, &NativeCrypto] {
            let outcome = call_with_gas(address, &input, crypto, 1 << 40);
            let want = match &expected {
                Some(output) => Outcome::Success {
                    output: output.clone(),
                    gas: bn254_cases::gas(address, input.len()),
                },
                None => Outcome::Halt,
            };
            assert_eq!(outcome, want);
        }
    }
}

#[path = "../../../../tooling/ethrex-tests/tests/common/bn254_cases.rs"]
mod bn254_cases;

#[test]
fn bn254_provider_slice_contract() {
    let software = NativeCrypto;
    let fast = LambdaVmEcsmCrypto;
    let mut point = vec![0; 69];
    point[31] = 1;
    point[63] = 2;
    let scalar = [0xff; 37];
    for p in [&point[..], &point[..63]] {
        for s in [&scalar[..], &scalar[..31]] {
            assert_eq!(
                format!("{:?}", fast.bn254_g1_mul(p, s)),
                format!("{:?}", software.bn254_g1_mul(p, s))
            );
        }
    }
    // Both provider defaults reduce coordinates modulo p before testing infinity.
    let modulus = ark_bn254::Fq::MODULUS;
    use ark_ff::{BigInteger, PrimeField};
    point[..32].copy_from_slice(&modulus.to_bytes_be());
    point[32..64].fill(0);
    for provider in [&fast as &dyn Crypto, &software] {
        assert_eq!(provider.bn254_g1_add(&point, &point).unwrap(), [0; 64]);
        assert!(provider
            .bn254_pairing_check(&[(&point, &[0; 130])])
            .unwrap());
    }
    // The provider consumes only the first 128 G2 bytes and reduces its
    // coordinates. LEVM separately rejects these unreduced encodings.
    let pair = super::repeated_g2::adjacency(super::repeated_g2::Curve::Bn254)[0].clone();
    let (g, q) = pair[..192].split_at(64);
    let extended = [q, &[0x11, 0x22]].concat();
    let other_tail = [q, &[0xff]].concat();
    let mut unreduced_q = q.to_vec();
    let x = num_bigint::BigUint::from_bytes_be(&q[..32])
        + num_bigint::BigUint::from_bytes_be(&modulus.to_bytes_be());
    unreduced_q[..32].copy_from_slice(&x.to_bytes_be());
    for pairs in [
        vec![(g, extended.as_slice()), (g, &other_tail)],
        vec![(g, q), (g, &unreduced_q)],
        vec![(g, &unreduced_q), (point.as_slice(), &unreduced_q)],
    ] {
        let reference = software.bn254_pairing_check(&pairs);
        assert!(reference.is_ok());
        assert_eq!(
            format!("{:?}", fast.bn254_pairing_check(&pairs)),
            format!("{reference:?}")
        );
    }
    for (p, q) in [
        (&point[..63], &[0u8; 128][..]),
        (&point[..], &[0u8; 127][..]),
    ] {
        assert_eq!(
            format!("{:?}", fast.bn254_pairing_check(&[(p, q)])),
            format!("{:?}", software.bn254_pairing_check(&[(p, q)]))
        );
    }
}

/// A G2 point of order 10069, one prime of the twist's cofactor (the random
/// off-subgroup points have the full cofactor's order): the pairing check
/// refuses it beside G1 = (1, 2), as the software path does, and beside
/// G1 = O.
#[test]
fn bn254_g2_of_a_small_cofactor_order_is_refused() {
    let hex = concat!(
        "17b98563a00d3b2ea6df5c6ddfb6af6cfce59255e366c74a6ceae34eb9a10c27",
        "095f3636ba9fc2ca7e7f233ccae76d4b836f701b04c99f272ab909a59fe408eb",
        "0a9e8a6858374d670647436bcd5ebecd838b3d3b875a92ee9da0e31f808a9ffb",
        "2cf6303ba46cfef9981890e76a4eea89fd590a8e2fe2aca37a1346414ca0cbc4",
    );
    let q: Vec<u8> = (0..hex.len() / 2)
        .map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).expect("hex"))
        .collect();
    assert_eq!(q.len(), 128);
    let mut generator = [0u8; 64];
    generator[31] = 1;
    generator[63] = 2;
    let fast = LambdaVmEcsmCrypto.bn254_pairing_check(&[(&generator, &q)]);
    let software = NativeCrypto.bn254_pairing_check(&[(&generator, &q)]);
    assert!(fast.is_err(), "{fast:?}");
    assert!(software.is_err(), "{software:?}");
    let infinity = [0u8; 64];
    let fast = LambdaVmEcsmCrypto.bn254_pairing_check(&[(&infinity, &q)]);
    assert!(fast.is_err(), "{fast:?}");
}
