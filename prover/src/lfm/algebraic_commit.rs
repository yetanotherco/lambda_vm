//! A one-cell commitment's four felts as the 32-byte `Commitment` the host
//! hashes and serialises, and back (the Poseidon1 roots' node encoding).
//!
//! **Felt↔byte is canonical BIG-endian**, one rule shared with
//! `ByteConversion::write_bytes_be`.

use math::field::traits::IsPrimeField;
use stark::config::Commitment;

use super::word::LfmWord;
use crate::tables::types::{FE, GoldilocksField};

/// Bytes one Goldilocks felt serialises to — `ByteConversion::BYTE_LEN`.
pub const BYTES_PER_FELT: usize = 8;
/// Felts in a digest, hence `Commitment`'s 32 bytes.
pub const DIGEST_FELTS: usize = 4;

/// Four felts as a 32-byte `Commitment`, canonical big-endian.
pub fn digest_to_commitment(d: &LfmWord) -> Commitment {
    let mut out = [0u8; 32];
    for (i, f) in d.iter().enumerate() {
        let v = GoldilocksField::canonical(f.value());
        out[i * BYTES_PER_FELT..(i + 1) * BYTES_PER_FELT].copy_from_slice(&v.to_be_bytes());
    }
    out
}

/// A 32-byte `Commitment` back to four felts.
pub fn commitment_to_digest(c: &Commitment) -> LfmWord {
    core::array::from_fn(|i| {
        let mut b = [0u8; BYTES_PER_FELT];
        b.copy_from_slice(&c[i * BYTES_PER_FELT..(i + 1) * BYTES_PER_FELT]);
        FE::from(u64::from_be_bytes(b))
    })
}
