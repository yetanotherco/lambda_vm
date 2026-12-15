//! A commitment as LFM arena words.
//!
//! An arena is a vector of `u32` words, NOT a byte stream. Every field must be
//! packed into its OWN halves; concatenating fields and packing afterwards lets
//! a field whose length is not a multiple of four shift every field behind it.

use super::keccak_host::pack_stream;
use super::word::LfmWord;

/// Halves in one 32-byte commitment.
pub const ROOT_HALVES: usize = 8;

/// Arena words one commitment occupies, HOST side: two, a byte digest's; three under
/// `blake2b-320`'s 40-byte nodes. The counterpart of `edsl::digest_words`, the machine side's
/// reader.
pub fn words_per_root_for(_hash: super::edsl::WrapHash) -> usize {
    super::edsl::NODE_WORDS
}

/// A commitment as the arena words the machine reads it under the wrap hash `hash`: words of
/// four `u32` halves, half `h` = bytes `4h..4h+4` little-endian. 32 bytes are two words; a
/// 40-byte node is three, the last `(h8, h9, 0, 0)` (the tail word the B2L head writes).
pub fn commitment_words_for(c: &[u8], _hash: super::edsl::WrapHash) -> Vec<LfmWord> {
    assert!(
        c.len() == 32 || c.len() == 40,
        "a commitment is 32 or 40 bytes, got {}",
        c.len()
    );
    let halves = pack_stream(c);
    debug_assert_eq!(halves.len(), c.len() / 4);
    halves
        .chunks(4)
        .map(|h| {
            core::array::from_fn(|l| {
                h.get(l)
                    .copied()
                    .unwrap_or(crate::tables::types::FE::zero())
            })
        })
        .collect()
}
