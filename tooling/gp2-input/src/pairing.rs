use std::cell::{Cell, RefCell};
use std::collections::HashMap;

use ethrex_crypto::CryptoError;
use gp2_crypto::bls_encoding::pack;
use gp2_crypto::{Address, B256, Crypto, HostCrypto, KeccakState};
use lambda_vm_ethrex_crypto::pairing_advice::{Operation, PAYLOAD_LEN, RECORD_LEN, encode_record};
use lambda_vm_ethrex_crypto::pairing_witness_host::{bls_witness, bn254_witness, kzg_witness};

type Payload = [u8; PAYLOAD_LEN];
type Cache = HashMap<(u8, Vec<u8>), Option<Payload>>;

#[derive(Default)]
pub(crate) struct Replay {
    invocations: Cell<u64>,
    cache: RefCell<Cache>,
    records: RefCell<Vec<[u8; RECORD_LEN]>>,
}

impl Replay {
    pub fn finish(self) -> (Vec<[u8; RECORD_LEN]>, u64) {
        (self.records.into_inner(), self.invocations.into_inner())
    }

    fn ordinal(&self) -> u64 {
        let ordinal = self.invocations.get();
        self.invocations.set(ordinal + 1);
        ordinal
    }

    fn record(
        &self,
        ordinal: u64,
        op: Operation,
        input: Vec<u8>,
        build: impl FnOnce() -> Result<Option<Payload>, CryptoError>,
    ) {
        let Ok(ordinal) = u32::try_from(ordinal) else {
            return;
        };
        let mut cache = self.cache.borrow_mut();
        let payload = cache.entry((op as u8, input)).or_insert_with(|| {
            build().unwrap_or_else(|error| {
                eprintln!(
                    "pairing advice omitted for opcode {:#04x} at {ordinal}: {error}",
                    op as u8
                );
                None
            })
        });
        if let Some(payload) = payload {
            self.records
                .borrow_mut()
                .push(encode_record(ordinal, op, payload));
        }
    }
}

macro_rules! delegate {
    ($(fn $name:ident($($arg:ident: $ty:ty),*) $(-> $ret:ty)?;)*) => {
        $(fn $name(&self, $($arg: $ty),*) $(-> $ret)? {
            HostCrypto.$name($($arg),*)
        })*
    };
}

impl Crypto for Replay {
    const KEEPS_STATES: bool = HostCrypto::KEEPS_STATES;

    delegate! {
        fn keccak256(data: &[u8]) -> B256;
        fn keccak256_parts(parts: &[&[u8]]) -> B256;
        fn keccak256_keeping(data: &[u8], kept: &mut [KeccakState]) -> (B256, usize);
        fn keccak256_resumed(data: &[u8], original: &[u8], kept: &[KeccakState]) -> B256;
        fn keccak256_resumed_after(original: &[u8], blocks: usize, rest: &[u8], kept: &[KeccakState]) -> B256;
        fn sha256(data: &[u8]) -> B256;
        fn sha256_parts(parts: &[&[u8]]) -> B256;
        fn ripemd160(data: &[u8]) -> [u8; 20];
        fn secp256k1_recover(msg: &B256, sig: &[u8; 64], recovery_id: u8) -> Option<Address>;
        fn secp256r1_verify(msg: &B256, sig: &[u8; 64], public_key: &[u8; 64]) -> bool;
        fn modexp(base: &[u8], exponent: &[u8], modulus: &[u8], out: &mut [u8]) -> bool;
        fn bn254_g1_add(p1: &[u8; 64], p2: &[u8; 64]) -> Option<[u8; 64]>;
        fn bn254_g1_mul(point: &[u8; 64], scalar: &[u8; 32]) -> Option<[u8; 64]>;
        fn blake2f(rounds: u32, h: &mut [u64; 8], m: &[u64; 16], t: &[u64; 2], last: bool);
        fn bls12_g1_add(p1: &[u8; 128], p2: &[u8; 128]) -> Option<[u8; 128]>;
        fn bls12_g1_msm(pairs: &[u8]) -> Option<[u8; 128]>;
        fn bls12_g2_add(p1: &[u8; 256], p2: &[u8; 256]) -> Option<[u8; 256]>;
        fn bls12_g2_msm(pairs: &[u8]) -> Option<[u8; 256]>;
        fn bls12_map_fp_to_g1(fp: &[u8; 64]) -> Option<[u8; 128]>;
        fn bls12_map_fp2_to_g2(fp2: &[u8; 128]) -> Option<[u8; 256]>;
    }

    fn bn254_pairing_check(&self, pairs: &[u8]) -> Option<bool> {
        let ordinal = self.ordinal();
        let result = HostCrypto.bn254_pairing_check(pairs);
        if result == Some(true) {
            self.record(ordinal, Operation::Bn254, pairs.to_vec(), || {
                let pairs: Vec<_> = pairs
                    .chunks_exact(gp2_crypto::BN254_PAIR_LEN)
                    .map(|pair| pair.split_at(64))
                    .collect();
                bn254_witness(&pairs)
            });
        }
        result
    }

    fn bls12_pairing_check(&self, pairs: &[u8]) -> Option<bool> {
        let ordinal = self.ordinal();
        let result = HostCrypto.bls12_pairing_check(pairs);
        if result == Some(true) {
            self.record(ordinal, Operation::Bls, pairs.to_vec(), || {
                let pairs: Option<Vec<_>> = pairs
                    .chunks_exact(gp2_crypto::BLS12_PAIR_LEN)
                    .map(|pair| {
                        let g1 = pack::<128, 96>(pair[..128].try_into().ok()?)?;
                        let g2 = pack::<256, 192>(pair[128..].try_into().ok()?)?;
                        let [x, y] = *g1.as_chunks::<48>().0.first_chunk::<2>()?;
                        let [a, b, c, d] = *g2.as_chunks::<48>().0.first_chunk::<4>()?;
                        Some(((x, y), (a, b, c, d)))
                    })
                    .collect();
                bls_witness(&pairs.ok_or(CryptoError::InvalidInput("invalid BLS padding"))?)
            });
        }
        result
    }

    fn kzg_point_evaluation(
        &self,
        commitment: &[u8; 48],
        z: &[u8; 32],
        y: &[u8; 32],
        proof: &[u8; 48],
    ) -> bool {
        let ordinal = self.ordinal();
        let result = HostCrypto.kzg_point_evaluation(commitment, z, y, proof);
        if result {
            let input = [&z[..], &y[..], &commitment[..], &proof[..]].concat();
            self.record(ordinal, Operation::Kzg, input, || {
                kzg_witness(commitment, z, y, proof)
            });
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refused_calls_advance_the_ordinal_and_repeated_inputs_reuse_the_payload() {
        let replay = Replay::default();
        let input = include_bytes!(
            "../../../crypto/ethrex-crypto/testdata/pairing-witness/26427147-bn254.bin"
        );
        assert_eq!(replay.bn254_pairing_check(&[0]), None);
        assert_eq!(replay.bls12_pairing_check(&[]), None);
        assert_eq!(replay.bn254_pairing_check(input), Some(true));
        assert_eq!(replay.bn254_pairing_check(input), Some(true));
        assert_eq!(replay.cache.borrow().len(), 1);
        let (records, invocations) = replay.finish();
        assert_eq!(invocations, 4);
        assert_eq!(records.len(), 2);
        assert_eq!(records[0][..4], 2u32.to_le_bytes());
        assert_eq!(records[1][..4], 3u32.to_le_bytes());
        assert_eq!(records[0][4..], records[1][4..]);
    }
}
