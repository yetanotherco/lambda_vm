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
    assert_eq!(fast.bn254_g1_add(&point, &point).unwrap(), [0; 64]);
    assert!(fast.bn254_pairing_check(&[(&point, &[0; 130])]).unwrap());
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
