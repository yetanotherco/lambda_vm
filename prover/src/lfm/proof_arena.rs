//! A commitment as LFM arena words.
//!
//! An arena is a vector of `u32` words, NOT a byte stream. Every field must be
//! packed into its OWN halves; concatenating fields and packing afterwards lets
//! a field whose length is not a multiple of four shift every field behind it.

use stark::config::Commitment;

use super::keccak_host::pack_stream;
use super::word::LfmWord;

/// Halves in one 32-byte commitment.
pub const ROOT_HALVES: usize = 8;

/// Arena words one commitment occupies, HOST side: two, a byte digest's. The
/// counterpart of `edsl::digest_words`, the machine side's reader.
pub fn words_per_root_for(_hash: super::edsl::WrapHash) -> usize {
    2
}

/// A 32-byte commitment as the arena words the machine reads it under the wrap
/// hash `hash`: two words of `u32` halves, half `h` = bytes `4h..4h+4`
/// little-endian.
pub fn commitment_words_for(c: &Commitment, _hash: super::edsl::WrapHash) -> Vec<LfmWord> {
    let halves = pack_stream(c);
    debug_assert_eq!(halves.len(), ROOT_HALVES);
    vec![
        [halves[0], halves[1], halves[2], halves[3]],
        [halves[4], halves[5], halves[6], halves[7]],
    ]
}
