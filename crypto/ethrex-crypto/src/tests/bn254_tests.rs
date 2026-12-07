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
    // NativeCrypto's default reduces a coordinate modulo p before testing
    // infinity; the provider refuses it, as EIP-196/197 require
    // (`bn254_provider_refuses_unreduced_coordinates`).
    let modulus = ark_bn254::Fq::MODULUS;
    use ark_ff::{BigInteger, PrimeField};
    let mut at_p = point.clone();
    at_p[..32].copy_from_slice(&modulus.to_bytes_be());
    at_p[32..64].fill(0);
    assert_eq!(software.bn254_g1_add(&at_p, &at_p).unwrap(), [0; 64]);
    assert!(software
        .bn254_pairing_check(&[(&at_p, &[0; 130])])
        .unwrap());
    assert!(fast.bn254_g1_add(&at_p, &at_p).is_err());
    assert!(fast.bn254_pairing_check(&[(&at_p, &[0; 130])]).is_err());
    // The provider consumes only the first 128 G2 bytes. LEVM rejects an
    // unreduced encoding, and so does the provider (NativeCrypto reduces it).
    let pair = super::repeated_g2::adjacency(super::repeated_g2::Curve::Bn254)[0].clone();
    let (g, q) = pair[..192].split_at(64);
    let extended = [q, &[0x11, 0x22]].concat();
    let other_tail = [q, &[0xff]].concat();
    let mut unreduced_q = q.to_vec();
    let x = num_bigint::BigUint::from_bytes_be(&q[..32])
        + num_bigint::BigUint::from_bytes_be(&modulus.to_bytes_be());
    unreduced_q[..32].copy_from_slice(&x.to_bytes_be());
    let pairs = vec![(g, extended.as_slice()), (g, &other_tail)];
    let reference = software.bn254_pairing_check(&pairs);
    assert!(reference.is_ok());
    assert_eq!(
        format!("{:?}", fast.bn254_pairing_check(&pairs)),
        format!("{reference:?}")
    );
    for pairs in [
        vec![(g, q), (g, &unreduced_q)],
        vec![(g, &unreduced_q), (at_p.as_slice(), &unreduced_q)],
    ] {
        assert!(software.bn254_pairing_check(&pairs).is_ok());
        assert!(fast.bn254_pairing_check(&pairs).is_err());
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

/// ★ The provider refuses a coordinate at or above p itself (EIP-196/197),
/// whatever its caller checked: `(p + 1, 2)` is the generator once reduced,
/// `(p, 2)` and `(1, p)` reduce to points off the curve, `(p, 0)` to infinity,
/// and a G2 coordinate `x + p` to the point `x` names. Each is refused by
/// ecAdd, ecMul and the pairing check.
#[test]
fn bn254_provider_refuses_unreduced_coordinates() {
    use ark_ff::{BigInteger, PrimeField};
    use num_bigint::BigUint;
    let fast = LambdaVmEcsmCrypto;
    let modulus = BigUint::from_bytes_be(&ark_bn254::Fq::MODULUS.to_bytes_be());
    let word = |v: &BigUint| {
        let bytes = v.to_bytes_be();
        let mut out = [0u8; 32];
        out[32 - bytes.len()..].copy_from_slice(&bytes);
        out
    };
    let point = |x: &BigUint, y: &BigUint| [word(x), word(y)].concat();
    let (one, two, zero) = (BigUint::from(1u8), BigUint::from(2u8), BigUint::from(0u8));
    let generator = point(&one, &two);
    assert!(fast.bn254_g1_add(&generator, &[0; 64]).is_ok());
    let mut scalar = [0u8; 32];
    scalar[31] = 3;
    for (bad, what) in [
        (point(&(&modulus + &one), &two), "(p + 1, 2)"),
        (point(&modulus, &two), "(p, 2)"),
        (point(&one, &modulus), "(1, p)"),
        (point(&modulus, &zero), "(p, 0)"),
    ] {
        assert!(fast.bn254_g1_add(&bad, &[0; 64]).is_err(), "add {what}");
        assert!(fast.bn254_g1_add(&generator, &bad).is_err(), "add {what}, second");
        assert!(fast.bn254_g1_mul(&bad, &scalar).is_err(), "mul {what}");
        assert!(
            fast.bn254_pairing_check(&[(&bad, &[0; 128])]).is_err(),
            "pairing {what}"
        );
    }
    let pair = super::repeated_g2::adjacency(super::repeated_g2::Curve::Bn254)[0].clone();
    let (g, q) = pair[..192].split_at(64);
    assert!(fast.bn254_pairing_check(&[(g, q)]).is_ok());
    for limb in 0..4 {
        let mut unreduced = q.to_vec();
        let at = 32 * limb;
        let v = BigUint::from_bytes_be(&q[at..at + 32]) + &modulus;
        unreduced[at..at + 32].copy_from_slice(&word(&v));
        assert!(
            fast.bn254_pairing_check(&[(g, &unreduced)]).is_err(),
            "G2 limb {limb} + p"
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
