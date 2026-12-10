use super::*;
use crate::pairing_advice::{encode_record, enrich_input, split_input, Advice, Operation, Witness};
use crate::tests::vectors::{call, Outcome};
use crate::{
    bls12_381_pairing_check_with_witness, bn254_pairing_check_with_witness,
    verify_kzg_proof_with_witness, LambdaVmEcsmCrypto,
};
use ark_ec::pairing::{MillerLoopOutput, Pairing};
use ark_ff::{BigInteger, One};
use ethrex_crypto::Crypto;
use std::io::Read;
use std::sync::Mutex;

const BN: &[u8] = include_bytes!("../../testdata/pairing-witness/26427147-bn254.bin");
const BLS: &[u8] = include_bytes!("../../testdata/pairing-witness/26358276-bls.bin");
const KZG: &[u8] = include_bytes!("../../testdata/pairing-witness/26427147-kzg.bin");

fn bn_pairs(input: &[u8]) -> Vec<(&[u8], &[u8])> {
    input
        .chunks_exact(192)
        .map(|pair| pair.split_at(64))
        .collect()
}

fn bls_pairs(input: &[u8]) -> Vec<(G1Bytes, G2Bytes)> {
    input
        .chunks_exact(384)
        .map(|pair| {
            let c = |i: usize| pair[i * 64 + 16..(i + 1) * 64].try_into().unwrap();
            ((c(0), c(1)), (c(2), c(3), c(4), c(5)))
        })
        .collect()
}

#[derive(Debug)]
struct Advised<'a>(Mutex<Advice<'a>>);

impl<'a> Advised<'a> {
    fn new(records: &'a [u8]) -> Self {
        Self(Mutex::new(Advice::new(records)))
    }

    fn next(&self, op: Operation) -> Option<Witness> {
        self.0.lock().unwrap().next(op)
    }
}

impl Crypto for Advised<'_> {
    fn bn254_pairing_check(&self, pairs: &[(&[u8], &[u8])]) -> Result<bool, CryptoError> {
        bn254_pairing_check_with_witness(pairs, self.next(Operation::Bn254).as_ref())
    }

    fn bls12_381_pairing_check(&self, pairs: &[(G1Bytes, G2Bytes)]) -> Result<bool, CryptoError> {
        bls12_381_pairing_check_with_witness(pairs, self.next(Operation::Bls).as_ref())
    }

    fn verify_kzg_proof(
        &self,
        z: &[u8; 32],
        y: &[u8; 32],
        commitment: &[u8; 48],
        proof: &[u8; 48],
    ) -> Result<(), CryptoError> {
        verify_kzg_proof_with_witness(commitment, z, y, proof, self.next(Operation::Kzg).as_ref())
    }
}

fn kzg_parts(input: &[u8]) -> (&[u8; 48], &[u8; 32], &[u8; 32], &[u8; 48]) {
    (
        input[96..144].try_into().unwrap(),
        input[32..64].try_into().unwrap(),
        input[64..96].try_into().unwrap(),
        input[144..192].try_into().unwrap(),
    )
}

fn payload(op: Operation) -> Payload {
    match op {
        Operation::Bn254 => bn254_witness(&bn_pairs(BN)),
        Operation::Bls => bls_witness(&bls_pairs(BLS)),
        Operation::Kzg => {
            let (c, z, y, pi) = kzg_parts(KZG);
            kzg_witness(c, z, y, pi)
        }
    }
    .unwrap()
    .unwrap()
}

#[test]
fn real_bn254_fold_uses_signed_seed_and_nonunit_scale() {
    use ark_bn254::{Fq, Fq12, Fq2, Fq6};

    let bytes = payload(Operation::Bn254);
    let f2 = |i: usize| {
        let coeff = &bytes[i * 64..(i + 1) * 64];
        Fq2::new(
            Fq::from_le_bytes_mod_order(&coeff[..32]),
            Fq::from_le_bytes_mod_order(&coeff[32..]),
        )
    };
    let c = Fq12::new(Fq6::new(f2(0), f2(1), f2(2)), Fq6::new(f2(3), f2(4), f2(5)));
    let w = Fq6::new(f2(6), f2(7), f2(8));
    assert!(!w.is_one());
    let witness = Witness::decode(Operation::Bn254, &bytes).unwrap();
    let pairs = bn_pairs(BN);
    let raw = bn254::raw_pairing(&pairs, None).unwrap().unwrap();
    let folded = bn254::raw_pairing(&pairs, witness.bn254())
        .unwrap()
        .unwrap();
    let seed = BigUint::from(bn254::X) * 6u32 + 2u32;
    assert_eq!(folded, raw * c.pow(seed.to_u64_digits()));
    assert_ne!(
        folded,
        raw * c.pow((seed - (BigUint::from(1u32) << 64usize)).to_u64_digits())
    );
    assert!(
        ark_bn254::Bn254::final_exponentiation(MillerLoopOutput(raw))
            .unwrap()
            .0
            .is_one()
    );
    let [cp, cp2, cp3] = [1, 2, 3].map(|n| {
        let mut result = c;
        result.frobenius_map_in_place(n);
        result
    });
    assert_eq!(folded * cp * cp3, Fq12::new(w, Fq6::zero()) * cp2);
    assert_ne!(folded * cp * cp3 * cp2, Fq12::new(w, Fq6::zero()));
    assert!(bn254::accepts_folded(&pairs, witness.bn254().unwrap()));
    assert_eq!(
        call(8, BN, &LambdaVmEcsmCrypto),
        call(
            8,
            BN,
            &Advised::new(&encode_record(0, Operation::Bn254, &bytes))
        )
    );
}

#[test]
fn real_bls_and_kzg_fold_before_conjugation() {
    use crate::kzg_fast::model::CALLS;
    use ark_bls12_381::Bls12_381;

    let pairs = bls_pairs(BLS);
    let (c, z, y, pi) = kzg_parts(KZG);
    for (op, input) in [(Operation::Bls, BLS), (Operation::Kzg, KZG)] {
        let bytes = payload(op);
        let root = kzg_fast::decode_root(&bytes).unwrap();
        let raw = |root| {
            match op {
                Operation::Bls => bls_fast::raw_pairing(&pairs, root),
                Operation::Kzg => kzg_fast::raw_kzg_pairing(c, z, y, pi, root),
                Operation::Bn254 => unreachable!(),
            }
            .unwrap()
            .unwrap()
        };
        let f = bls_field(raw(None));
        let folded = bls_field(raw(Some(&root)));
        let c = bls_field(root);
        let seed = kzg_fast::X_ABS;
        assert_eq!(folded, f * c.pow([seed]));
        assert_ne!(folded, f * c.pow([seed - (1 << 62)]));
        if matches!(op, Operation::Kzg) {
            // The first sparse line must multiply the squared seed.
            assert_ne!(folded, f * c.pow([seed - (1 << 63)]));
        }
        assert!(Bls12_381::final_exponentiation(MillerLoopOutput(f))
            .unwrap()
            .0
            .is_one());
        CALLS.set([0, 0]);
        let expected = call(op as u8, input, &LambdaVmEcsmCrypto);
        let legacy_calls = CALLS.get();
        let record = encode_record(0, op, &bytes);
        CALLS.set([0, 0]);
        assert_eq!(call(op as u8, input, &Advised::new(&record)), expected);
        let advised_calls = CALLS.get();
        assert!(
            legacy_calls[1] - advised_calls[1] > 9_000,
            "{op:#04x}",
            op = op as u8
        );
    }
}

#[test]
fn malformed_and_wrong_witnesses_preserve_evm_results() {
    let mut big_false_bn = Vec::new();
    flate2::read::GzDecoder::new(
        include_bytes!("../../testdata/pairing-witness/26428022-bn254.bin.gz").as_slice(),
    )
    .read_to_end(&mut big_false_bn)
    .unwrap();
    assert_eq!(big_false_bn.len(), 145 * 192);
    let mut false_kzg = KZG.to_vec();
    false_kzg[64..96].fill(0);
    for (op, valid, invalid) in [
        (Operation::Bn254, BN, big_false_bn.as_slice()),
        (Operation::Bls, BLS, &BLS[..384]),
        (Operation::Kzg, KZG, false_kzg.as_slice()),
    ] {
        let good = payload(op);
        let width = if matches!(op, Operation::Bn254) {
            32
        } else {
            48
        };
        let prime = if width == 32 {
            ark_bn254::Fq::MODULUS.to_bytes_le()
        } else {
            ark_bls12_381::Fq::MODULUS.to_bytes_le()
        };
        let mut at_prime = good;
        at_prime[..width].copy_from_slice(&prime);
        let mut above_prime = good;
        above_prime[..width].fill(u8::MAX);
        let mut zero_root = good;
        let root_len = if width == 32 { 384 } else { PAYLOAD_LEN };
        zero_root[..root_len].fill(0);
        let mut altered_root = good;
        altered_root[0] ^= 1;
        let mut swapped = good;
        swapped[..16].rotate_left(8);
        let mut basis = good;
        basis[..4 * width].rotate_left(2 * width);
        let mut mutations = vec![
            at_prime,
            above_prime,
            zero_root,
            altered_root,
            swapped,
            basis,
        ];
        if matches!(op, Operation::Bn254) {
            let mut zero_scale = good;
            zero_scale[root_len..].fill(0);
            let mut altered_scale = good;
            altered_scale[root_len] ^= 1;
            mutations.extend([zero_scale, altered_scale]);
        }

        let address = op as u8;
        let legacy_true = call(address, valid, &LambdaVmEcsmCrypto);
        assert!(matches!(legacy_true, Outcome::Success { ref output, .. }
            if address == 0x0a || output[31] == 1));
        let legacy_false = call(address, invalid, &LambdaVmEcsmCrypto);
        if address == 0x0a {
            assert_eq!(legacy_false, Outcome::Halt);
        } else {
            assert!(
                matches!(legacy_false, Outcome::Success { ref output, .. } if output == &[0; 32])
            );
        }
        for (input, expected) in [(valid, &legacy_true), (invalid, &legacy_false)] {
            // A witness made for the true input also cannot accept the false input.
            for bytes in std::iter::once(&good).chain(&mutations) {
                let record = encode_record(0, op, bytes);
                assert_eq!(&call(address, input, &Advised::new(&record)), expected);
            }
        }
    }
}

#[test]
fn record_order_and_framing_preserve_evm_results() {
    let mut false_kzg = KZG.to_vec();
    false_kzg[64..96].fill(0);
    for (op, good_input, bad_input) in [
        (Operation::Bn254, BN, &BN[..192]),
        (Operation::Bls, BLS, &BLS[..384]),
        (Operation::Kzg, KZG, false_kzg.as_slice()),
    ] {
        let bytes = payload(op);
        let first = encode_record(0, op, &bytes);
        let second = encode_record(1, op, &bytes);
        let third = encode_record(2, op, &bytes);
        let wrong_op = match op {
            Operation::Bn254 => Operation::Bls,
            Operation::Bls => Operation::Kzg,
            Operation::Kzg => Operation::Bn254,
        };
        let wrong = encode_record(0, wrong_op, &bytes);
        let mut reserved = first;
        reserved[5] = 1;
        let mut unknown = first;
        unknown[4] = 0xff;
        let zero_root = encode_record(0, op, &[0; PAYLOAD_LEN]);

        let legacy = [0x14, 1, 42];
        let wrapped = enrich_input(legacy.to_vec(), &[first, second]);
        let (inner, records) = split_input(&wrapped).unwrap();
        assert_eq!(inner, &legacy);
        let expected = [first, second].concat();
        assert_eq!(records, expected);
        assert!(split_input(b"LPR1\x04\0\0\0abc").is_none());
        assert!(split_input(b"LPR1\xff\xff\xff\xff").is_none());
        assert!(split_input(b"LPR1\x02").is_none());
        assert_eq!(
            split_input(&legacy),
            Some((legacy.as_slice(), [].as_slice()))
        );

        for records in [
            vec![],
            [second, first].concat(),
            [first, first, third].concat(),
            first[..first.len() - 1].to_vec(),
            second.to_vec(),
            [first, second, third].concat(),
            [wrong, second].concat(),
            [reserved, second].concat(),
            [unknown, second].concat(),
            [zero_root, second].concat(),
        ] {
            for inputs in [[good_input, bad_input], [bad_input, good_input]] {
                let advised = Advised::new(&records);
                for input in inputs {
                    assert_eq!(
                        call(op as u8, input, &advised),
                        call(op as u8, input, &LambdaVmEcsmCrypto)
                    );
                }
            }
        }
        let out_of_order = [second, first, third].concat();
        let cursor = Advice::new(&out_of_order);
        assert!(cursor.next(op).is_none()); // future ordinal is pending
        assert!(cursor.next(op).is_some()); // the pending ordinal now matches
        assert!(cursor.next(op).is_none()); // stale record disables the suffix
        assert!(cursor.next(op).is_none());

        let invalid_payload = [zero_root, second].concat();
        let cursor = Advice::new(&invalid_payload);
        assert!(cursor.next(op).is_none());
        assert!(cursor.next(op).is_none());
    }
}

#[test]
fn witness_does_not_bypass_point_or_calldata_validation() {
    for (op, good, width) in [(Operation::Bn254, BN, 192), (Operation::Bls, BLS, 384)] {
        let record = encode_record(0, op, &payload(op));
        let mut invalid_then_infinity = good[..width].to_vec();
        invalid_then_infinity[..width / 3].fill(0);
        invalid_then_infinity[width - 1] ^= 1;
        let mut infinity_then_invalid = vec![0; width];
        infinity_then_invalid.extend_from_slice(&invalid_then_infinity);
        for input in [
            &[][..],
            &[0][..],
            &good[..width - 1],
            &vec![0; width],
            &invalid_then_infinity,
            &infinity_then_invalid,
        ] {
            assert_eq!(
                call(op as u8, input, &Advised::new(&record)),
                call(op as u8, input, &LambdaVmEcsmCrypto)
            );
        }
    }
    let non_subgroup_g2 = (0u64..100)
        .filter_map(|x| {
            ark_bn254::G2Affine::get_point_from_x_unchecked(ark_bn254::Fq2::from(x), false)
        })
        .find(|point| !point.is_in_correct_subgroup_assuming_on_curve())
        .unwrap();
    let mut infinity_and_non_subgroup = [0u8; 192];
    for (dst, coeff) in infinity_and_non_subgroup[64..].chunks_exact_mut(32).zip([
        non_subgroup_g2.x.c1,
        non_subgroup_g2.x.c0,
        non_subgroup_g2.y.c1,
        non_subgroup_g2.y.c0,
    ]) {
        dst.copy_from_slice(&coeff.into_bigint().to_bytes_be());
    }
    let record = encode_record(0, Operation::Bn254, &payload(Operation::Bn254));
    assert_eq!(
        call(0x08, &infinity_and_non_subgroup, &Advised::new(&record)),
        Outcome::Halt
    );

    let record = encode_record(0, Operation::Bls, &payload(Operation::Bls));
    let mut non_subgroup_g1 = [0; 384];
    // (0, 2) has order three on BLS G1. The paired G2 is infinity.
    non_subgroup_g1[127] = 2;
    assert_eq!(
        call(0x0f, &non_subgroup_g1, &Advised::new(&record)),
        Outcome::Halt
    );
    let mut bad_padding = BLS.to_vec();
    bad_padding[0] = 1;
    assert_eq!(
        call(0x0f, &bad_padding, &Advised::new(&record)),
        Outcome::Halt
    );

    let record = encode_record(0, Operation::Kzg, &payload(Operation::Kzg));
    let mut wrong_hash = KZG.to_vec();
    wrong_hash[0] ^= 1;
    let mut bad_scalar = KZG.to_vec();
    bad_scalar[32..64].fill(0xff);
    let mut bad_proof = KZG.to_vec();
    bad_proof[144..].fill(0);
    for input in [&KZG[..191], &wrong_hash, &bad_scalar, &bad_proof] {
        assert_eq!(call(0x0a, input, &Advised::new(&record)), Outcome::Halt);
    }
    let mut infinity = [0; 192];
    infinity[96] = 0xc0;
    infinity[144] = 0xc0;
    let hash = LambdaVmEcsmCrypto.sha256(&infinity[96..144]);
    infinity[..32].copy_from_slice(&hash);
    infinity[0] = 1;
    let expected = call(0x0a, &infinity, &LambdaVmEcsmCrypto);
    assert!(matches!(expected, Outcome::Success { .. }));
    assert_eq!(call(0x0a, &infinity, &Advised::new(&record)), expected);
}

#[test]
fn validated_cancellation_preserves_the_remaining_product_with_advice() {
    let bn_p = BigUint::from(ark_bn254::Fq::MODULUS);
    let bls_p = BigUint::from(ark_bls12_381::Fq::MODULUS);
    for (op, valid, pair_width, field_width, p) in [
        (Operation::Bn254, BN, 192, 32, bn_p),
        (Operation::Bls, BLS, 384, 64, bls_p),
    ] {
        let pair = &valid[..pair_width];
        let mut inverse = pair.to_vec();
        let y = &mut inverse[field_width..2 * field_width];
        let neg = (p - BigUint::from_bytes_be(y)).to_bytes_be();
        y.fill(0);
        y[field_width - neg.len()..].copy_from_slice(&neg);
        let cancelled = [pair, &inverse].concat();
        let with_true_product = [cancelled.as_slice(), valid].concat();
        let with_false_product = [cancelled.as_slice(), pair].concat();
        let record = encode_record(0, op, &payload(op));
        for (input, expected) in [
            (cancelled, 1),
            (with_true_product, 1),
            (with_false_product, 0),
        ] {
            let legacy = call(op as u8, &input, &LambdaVmEcsmCrypto);
            assert!(
                matches!(legacy, Outcome::Success { ref output, .. } if output[31] == expected)
            );
            assert_eq!(call(op as u8, &input, &Advised::new(&record)), legacy);
        }
    }
}
