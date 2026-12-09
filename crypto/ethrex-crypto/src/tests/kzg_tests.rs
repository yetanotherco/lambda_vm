//! KZG point evaluation (`0x0a`): the consensus specs' `verify_kzg_proof` vectors and
//! go-ethereum's precompile vector, through the provider and through the precompile,
//! and a differential test against c-kzg (ethrex's native backend, `NativeCrypto`)
//! on random valid proofs and on tampered and malformed ones.

use super::vectors::{self, call, unhex, Outcome, SplitMix};
use crate::kzg;
use crate::LambdaVmEcsmCrypto;
use ark_bls12_381::{Fr, G2Affine};
use ark_ec::AffineRepr;
use ark_ff::{BigInteger, FftField, Field, PrimeField};
use ark_serialize::CanonicalDeserialize;
use ethrex_crypto::{Crypto, CryptoError, NativeCrypto};
use sha2::{Digest, Sha256};

const SPEC_VECTORS: &str = include_str!("../../testdata/kzg/verify_kzg_proof.txt");
const EDGE_CASES: &str = include_str!("../../testdata/kzg/point_evaluation_edge_cases.txt");

/// The G2 generator as the trusted setup file writes it (its 4,099th line,
/// `KZG_SETUP_G2_MONOMIAL[0]`).
const SETUP_G2_GENERATOR: &str = "93e02b6052719f607dacd3a088274f65596bd0d09920b61ab5da61bbdc7f5049334cf11213945d57e5ac7d055d042b7e024aa2b2f08f0a91260805272dc51051c6e47ad4fa403b02b4510b647ae3d1770bac0326a805bbefd48056c8c121bdb8";

/// The precompile's output on success: `FIELD_ELEMENTS_PER_BLOB` and the BLS12-381
/// group order, 32 bytes big-endian each.
const SUCCESS_OUTPUT: &str = "000000000000000000000000000000000000000000000000000000000000100073eda753299d7d483339d80809a1d80553bda402fffe5bfeffffffff00000001";

/// The precompile's gas.
const POINT_EVALUATION_GAS: u64 = 50_000;

/// One `verify_kzg_proof` vector: the fields as given (some of the wrong length),
/// and the output (`None`: invalid input).
struct SpecCase {
    name: String,
    commitment: Vec<u8>,
    z: Vec<u8>,
    y: Vec<u8>,
    proof: Vec<u8>,
    output: Option<bool>,
}

fn spec_cases() -> Vec<SpecCase> {
    parse_cases(SPEC_VECTORS)
}

fn parse_cases(text: &str) -> Vec<SpecCase> {
    text.lines()
        .filter(|line| !line.starts_with('#') && !line.trim().is_empty())
        .map(|line| {
            let fields: Vec<&str> = line.split(' ').collect();
            assert_eq!(fields.len(), 6, "{line}");
            SpecCase {
                name: fields[0].to_string(),
                commitment: unhex(fields[1]),
                z: unhex(fields[2]),
                y: unhex(fields[3]),
                proof: unhex(fields[4]),
                output: match fields[5] {
                    "true" => Some(true),
                    "false" => Some(false),
                    "null" => None,
                    other => panic!("{}: output {other}", fields[0]),
                },
            }
        })
        .collect()
}

/// The precompile's input: `versioned_hash ‖ z ‖ y ‖ commitment ‖ proof`, the hash
/// that of the commitment (`0x01 ‖ sha256(commitment)[1..]`).
fn point_evaluation_input(commitment: &[u8], z: &[u8], y: &[u8], proof: &[u8]) -> Vec<u8> {
    let mut hash: [u8; 32] = Sha256::digest(commitment).into();
    hash[0] = 0x01;
    [&hash[..], z, y, commitment, proof].concat()
}

/// The fields as the trait's fixed-size arrays, `None` when one has the wrong length.
#[allow(clippy::type_complexity)]
fn fixed(case: &SpecCase) -> Option<([u8; 48], [u8; 32], [u8; 32], [u8; 48])> {
    Some((
        case.commitment.as_slice().try_into().ok()?,
        case.z.as_slice().try_into().ok()?,
        case.y.as_slice().try_into().ok()?,
        case.proof.as_slice().try_into().ok()?,
    ))
}

/// Cross-check the coordinate and compressed literals for the setup points. The
/// c-kzg differential below verifies proofs made with c-kzg's loaded setup.
#[test]
fn setup_point_literals_agree() {
    let decode = |hex: &str| {
        G2Affine::deserialize_compressed(&unhex(hex)[..]).expect("a compressed G2 point in G2")
    };
    assert_eq!(decode(SETUP_G2_GENERATOR), G2Affine::generator());
    let tau = decode(kzg::TAU_G2_COMPRESSED);
    assert!(!tau.is_zero());
    assert_eq!(kzg::tau_g2().unwrap(), tau);
}

/// ★ Every spec vector through the provider: a valid proof is `Ok`, an invalid proof
/// `VerificationFailed`, invalid input another error; c-kzg (`NativeCrypto`) gives the
/// same answer on each. The eight cases with a field of the wrong length cannot reach
/// the trait; the precompile test below runs them.
#[test]
fn spec_vectors_through_the_provider() {
    let mut counts = [0usize; 3];
    for case in spec_cases() {
        let Some((commitment, z, y, proof)) = fixed(&case) else {
            continue;
        };
        let got = LambdaVmEcsmCrypto.verify_kzg_proof(&z, &y, &commitment, &proof);
        match case.output {
            Some(true) => {
                assert!(got.is_ok(), "{}: {got:?}", case.name);
                counts[0] += 1;
            }
            Some(false) => {
                assert!(
                    matches!(got, Err(CryptoError::VerificationFailed)),
                    "{}: {got:?}",
                    case.name
                );
                counts[1] += 1;
            }
            None => {
                assert!(
                    got.is_err() && !matches!(got, Err(CryptoError::VerificationFailed)),
                    "{}: {got:?}",
                    case.name
                );
                counts[2] += 1;
            }
        }
        let native = NativeCrypto.verify_kzg_proof(&z, &y, &commitment, &proof);
        assert_eq!(
            got.is_ok(),
            native.is_ok(),
            "{}: c-kzg {native:?}",
            case.name
        );
    }
    assert_eq!(
        counts,
        [54, 48, 12],
        "valid, invalid, invalid-input cases run"
    );
}

/// ★ Every spec vector through the precompile, all 122 (the eight of a wrong length
/// too): success with the fixed output and 50,000 gas exactly on the valid proofs, an
/// exceptional halt on everything else; the same under `NativeCrypto`.
#[test]
fn spec_vectors_through_the_precompile() {
    let success = Outcome::Success {
        output: unhex(SUCCESS_OUTPUT),
        gas: POINT_EVALUATION_GAS,
    };
    let cases = spec_cases();
    assert_eq!(cases.len(), 122);
    for case in &cases {
        let input = point_evaluation_input(&case.commitment, &case.z, &case.y, &case.proof);
        let want = if case.output == Some(true) {
            success.clone()
        } else {
            Outcome::Halt
        };
        assert_eq!(
            call(0x0a, &input, &LambdaVmEcsmCrypto),
            want,
            "{}",
            case.name
        );
        assert_eq!(
            call(0x0a, &input, &NativeCrypto),
            want,
            "{} (c-kzg)",
            case.name
        );
    }
    // A wrong versioned hash halts before any verification.
    let valid = cases.iter().find(|c| c.output == Some(true)).unwrap();
    let mut input = point_evaluation_input(&valid.commitment, &valid.z, &valid.y, &valid.proof);
    input[31] ^= 1;
    assert_eq!(call(0x0a, &input, &LambdaVmEcsmCrypto), Outcome::Halt);
}

/// ★ go-ethereum's point-evaluation vector, through the precompile.
#[test]
fn geth_point_evaluation_vector() {
    let file = vectors::FILES
        .iter()
        .find(|f| f.address == 0x0a)
        .expect("pointEvaluation.json");
    for vector in file.vectors() {
        assert_eq!(
            call(0x0a, &vector.input, &LambdaVmEcsmCrypto),
            vector.outcome(),
            "{}",
            vector.name
        );
    }
}

/// `r` as 32 bytes big-endian.
fn modulus_be() -> [u8; 32] {
    Fr::MODULUS.to_bytes_be().try_into().unwrap()
}

/// A scalar's 32 bytes big-endian.
fn fr_be(x: Fr) -> [u8; 32] {
    x.into_bigint().to_bytes_be().try_into().unwrap()
}

/// A random scalar below `r`.
fn random_fr(rng: &mut SplitMix) -> Fr {
    let mut bytes = [0u8; 64];
    rng.fill(&mut bytes);
    Fr::from_be_bytes_mod_order(&bytes)
}

/// A blob of the given kind: 4,096 canonical scalars.
fn random_blob(rng: &mut SplitMix, kind: u64) -> c_kzg::Blob {
    let mut bytes = vec![0u8; c_kzg::BYTES_PER_BLOB];
    for (i, element) in bytes.chunks_exact_mut(32).enumerate() {
        let value = match kind {
            0 => random_fr(rng),
            1 => Fr::from(0u64),
            2 => Fr::from(7u64),
            _ if i % 64 == 0 => random_fr(rng),
            _ => Fr::from(0u64),
        };
        element.copy_from_slice(&fr_be(value));
    }
    c_kzg::Blob::from_bytes(&bytes).unwrap()
}

/// An evaluation point: random, a point of the blob's evaluation domain, or an edge.
fn random_z(rng: &mut SplitMix) -> Fr {
    match rng.below(5) {
        0 => Fr::from(0u64),
        1 => -Fr::from(1u64),
        2 => {
            let omega = Fr::get_root_of_unity(4096).unwrap();
            omega.pow([rng.below(4096)])
        }
        _ => random_fr(rng),
    }
}

/// The provider and c-kzg on one input: the same answer from the trait (accepted or
/// not) and the same outcome from the precompile. Returns whether it verified.
fn agree(commitment: &[u8; 48], z: &[u8; 32], y: &[u8; 32], proof: &[u8; 48], what: &str) -> bool {
    let ours = LambdaVmEcsmCrypto.verify_kzg_proof(z, y, commitment, proof);
    let native = NativeCrypto.verify_kzg_proof(z, y, commitment, proof);
    assert_eq!(
        ours.is_ok(),
        native.is_ok(),
        "{what}: ours {ours:?}, c-kzg {native:?}"
    );
    let input = point_evaluation_input(commitment, z, y, proof);
    let outcome = call(0x0a, &input, &LambdaVmEcsmCrypto);
    assert_eq!(
        outcome,
        call(0x0a, &input, &NativeCrypto),
        "{what}: precompile"
    );
    assert!(
        !matches!(outcome, Outcome::Internal(_)),
        "{what}: {outcome:?}"
    );
    ours.is_ok()
}

/// A tampered input: commitment, z, y, proof, and what was changed.
type Tampered = ([u8; 48], [u8; 32], [u8; 32], [u8; 48], &'static str);

/// A compressed G1 encoding with the given flags over a 381-bit x.
fn g1_encoding(rng: &mut SplitMix, flags: u8) -> [u8; 48] {
    let mut bytes = [0u8; 48];
    rng.fill(&mut bytes);
    bytes[0] = (bytes[0] & 0x1f) | flags;
    bytes
}

/// ★ Differential against c-kzg: random blobs of four kinds, a proof c-kzg computes at a
/// random, domain or edge point, then the valid proof and eleven tamperings (another y,
/// z, proof or commitment; a flipped bit; random and malformed encodings; z or y at or
/// above `r`), each answered the same by the provider and by c-kzg, through the trait
/// and through the precompile.
#[test]
fn point_evaluation_matches_c_kzg() {
    let settings = c_kzg::ethereum_kzg_settings(0);
    let mut rng = SplitMix(0x4b5a_475f_7031);
    let mut verified = 0;
    let mut total = 0;
    for round in 0..24 {
        let blob = random_blob(&mut rng, round % 4);
        let other_blob = random_blob(&mut rng, 0);
        let commitment = *settings.blob_to_kzg_commitment(&blob).unwrap().to_bytes();
        let other_commitment = *settings
            .blob_to_kzg_commitment(&other_blob)
            .unwrap()
            .to_bytes();
        let z = fr_be(random_z(&mut rng));
        let (proof, y) = settings
            .compute_kzg_proof(&blob, &c_kzg::Bytes32::new(z))
            .unwrap();
        let (proof, y) = (*proof.to_bytes(), *y);
        let z2 = fr_be(random_fr(&mut rng));
        let (proof2, _) = settings
            .compute_kzg_proof(&blob, &c_kzg::Bytes32::new(z2))
            .unwrap();
        let proof2 = *proof2.to_bytes();
        let what = |t: &str| format!("round {round}: {t}");

        assert!(
            agree(&commitment, &z, &y, &proof, &what("valid")),
            "round {round}: valid"
        );
        let y_plus_one = fr_be(kzg::scalar_from_be(&y).unwrap() + Fr::from(1u64));
        let mut flipped = proof;
        flipped[1 + rng.below(47) as usize] ^= 1 << rng.below(8);
        let cases: Vec<Tampered> = vec![
            (commitment, z, y_plus_one, proof, "y + 1"),
            (commitment, z2, y, proof, "another z"),
            (commitment, z, y, proof2, "the proof at another z"),
            (other_commitment, z, y, proof, "another commitment"),
            (commitment, z, y, flipped, "a flipped proof bit"),
            (proof, z, y, commitment, "commitment and proof swapped"),
            (
                g1_encoding(&mut rng, 0x80),
                z,
                y,
                proof,
                "a random compressed commitment",
            ),
            (
                commitment,
                z,
                y,
                g1_encoding(&mut rng, 0xa0),
                "a random compressed proof",
            ),
            (
                g1_encoding(&mut rng, 0x00),
                z,
                y,
                proof,
                "no compression flag",
            ),
            (commitment, modulus_be(), y, proof, "z = r"),
            (commitment, z, [0xff; 32], proof, "y = 2^256 - 1"),
        ];
        // A zero or constant polynomial's proof is the point at infinity at every z,
        // so some tamperings of those blobs are still valid proofs; of a random blob
        // none is.
        for (c, zz, yy, p, t) in cases {
            if agree(&c, &zz, &yy, &p, &what(t)) && round % 4 == 0 {
                verified += 1;
            }
            total += usize::from(round % 4 == 0);
        }
    }
    // Infinity encodings: the canonical one is a valid commitment and proof (the zero
    // polynomial); any other bit with the infinity flag is not.
    let zero = [0u8; 32];
    let mut infinity = [0u8; 48];
    infinity[0] = 0xc0;
    assert!(agree(&infinity, &zero, &zero, &infinity, "zero polynomial"));
    for (byte, bit) in [(0usize, 0x20u8), (0, 0x01), (47, 0x01), (20, 0x80)] {
        let mut bad = infinity;
        bad[byte] |= bit;
        assert!(!agree(
            &bad,
            &zero,
            &zero,
            &infinity,
            "a non-canonical infinity"
        ));
        assert!(!agree(
            &infinity,
            &zero,
            &zero,
            &bad,
            "a non-canonical infinity proof"
        ));
    }
    // x = p (and p + 1) with the compression flag: not canonical.
    let p_be: [u8; 48] = ark_bls12_381::Fq::MODULUS.to_bytes_be().try_into().unwrap();
    for add in [0u8, 1] {
        let mut x = p_be;
        x[47] += add;
        x[0] |= 0x80;
        assert!(!agree(&x, &zero, &zero, &infinity, "x >= p"));
    }
    let edge_cases = parse_cases(EDGE_CASES);
    assert_eq!(edge_cases.len(), 17);
    for case in edge_cases {
        let (commitment, z, y, proof) = fixed(&case).expect("fixed-size edge case");
        let verifies = case.output == Some(true);
        assert_eq!(
            agree(&commitment, &z, &y, &proof, &case.name),
            verifies,
            "{}",
            case.name
        );
        if !verifies {
            let input = point_evaluation_input(&commitment, &z, &y, &proof);
            assert_eq!(
                call(0x0a, &input, &LambdaVmEcsmCrypto),
                Outcome::Halt,
                "{}",
                case.name
            );
        }
    }
    println!("KZG DIFFERENTIAL: {total} tamperings of random blobs, {verified} verified");
    assert_eq!(
        verified, 0,
        "no tampering of a random blob's proof verifies"
    );
}

/// ★ The subgroup check fires: a commitment or a proof that is a curve point outside
/// G1 (a canonical compressed encoding of it) is refused as `InvalidPoint`, before
/// any pairing, by the provider; c-kzg refuses it too.
#[test]
fn point_outside_g1_is_refused() {
    use ark_bls12_381::{Fq, G1Affine};
    use ark_serialize::CanonicalSerialize;
    let mut rng = SplitMix(0x5b6c_7d8e);
    let mut infinity = [0u8; 48];
    infinity[0] = 0xc0;
    let zero = [0u8; 32];
    let mut found = 0;
    while found < 8 {
        let mut bytes = [0u8; 64];
        rng.fill(&mut bytes);
        let x = Fq::from_be_bytes_mod_order(&bytes);
        let Some(point) = G1Affine::get_point_from_x_unchecked(x, rng.below(2) == 1) else {
            continue;
        };
        assert!(
            !point.is_in_correct_subgroup_assuming_on_curve(),
            "a random curve point"
        );
        let mut encoding = [0u8; 48];
        point.serialize_compressed(&mut encoding[..]).unwrap();
        for (commitment, proof) in [(encoding, infinity), (infinity, encoding)] {
            let got = LambdaVmEcsmCrypto.verify_kzg_proof(&zero, &zero, &commitment, &proof);
            assert!(matches!(got, Err(CryptoError::InvalidPoint(_))), "{got:?}");
            assert!(NativeCrypto
                .verify_kzg_proof(&zero, &zero, &commitment, &proof)
                .is_err());
        }
        found += 1;
    }
}
