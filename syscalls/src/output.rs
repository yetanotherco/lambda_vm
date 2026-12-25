//! A program's public output of any length as one digest slot of 48 bytes.
//!
//! [`commit_output`] hashes the output and commits the slot, which is then the program's WHOLE public
//! output. The output's bytes travel beside the proof, and the verifier hashes them itself
//! (`prover::lfm::output_slot`, which states the same format).
//!
//! | bytes | field |
//! |---|---|
//! | 0 | the slot's version, 1 |
//! | 1 | the hash: 1 is Keccak-256 with Ethereum's padding (not SHA3-256) |
//! | 2..8 | zero |
//! | 8..48 | the digest, zeros after a shorter one |
//!
//! The digest is of `TAG || the output's length as a u64, little endian || the output`.

use crate::syscalls;

/// The bytes a slot takes, whatever the hash.
pub const SLOT_BYTES: usize = 48;
/// What every output's preimage starts with.
pub const TAG: &[u8; 16] = b"LAMBDAVM-OUTPUT1";
/// Keccak-256 with Ethereum's padding.
pub const KECCAK256: u8 = 1;

/// The slot of a Keccak-256 digest.
pub fn keccak256_slot(digest: &[u8; 32]) -> [u8; SLOT_BYTES] {
    let mut slot = [0; SLOT_BYTES];
    (slot[0], slot[1]) = (1, KECCAK256);
    slot[8..40].copy_from_slice(digest);
    slot
}

/// Commits `output`, of any length, as its digest slot. Call it once, with the whole output, and
/// commit nothing else.
pub fn commit_output(output: &[u8]) {
    // One heap buffer of whole words: the hash call takes one run of bytes.
    let len = 24 + output.len();
    let mut words = vec![0u64; len.div_ceil(8)];
    // SAFETY: the words are initialized and hold at least `len` bytes.
    let framed = unsafe { core::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), len) };
    framed[..16].copy_from_slice(TAG);
    framed[16..24].copy_from_slice(&(output.len() as u64).to_le_bytes());
    framed[24..].copy_from_slice(output);
    let mut digest = Box::new([0u8; 32]);
    assert!(
        syscalls::keccak256_fits(framed, &digest),
        "a heap buffer fits the hash call"
    );
    syscalls::keccak256(framed, &mut digest);
    syscalls::commit(&keccak256_slot(&digest));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_slot_names_its_version_and_hash_and_pads_with_zeros() {
        let slot = keccak256_slot(&[0xab; 32]);
        assert_eq!(slot[..8], [1, 1, 0, 0, 0, 0, 0, 0]);
        assert_eq!(slot[8..40], [0xab; 32]);
        assert_eq!(slot[40..], [0; 8]);
    }
}
