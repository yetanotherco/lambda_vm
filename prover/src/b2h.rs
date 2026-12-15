//! PoC (zf/blake2b-hash): width adapters between the WHIR node
//! ([`multilinear::whir_commit::Commitment`], 40 bytes under `blake2b-320`)
//! and the recursion's 32-byte BLAKE3 words. At the default width both are
//! the identity. Under `blake2b-320` the recursion does not verify a base
//! proof (its in-circuit hash is BLAKE3); these only keep it compiling.
//!
//! [`BindHash`] is the hash of the host's binding digests (a block's id, a
//! cluster leaf's or join's bound, a level's program id and its column
//! digests): one node wide, so a 160-bit build binds at 160 bits.

use multilinear::whir_commit::Commitment;

/// The hash of a binding digest, one node wide. At 32-byte nodes (the
/// default and `blake2b-256`) Keccak-256: today's bytes. Under `blake2b-320`
/// BLAKE2b-320 (RFC 7693 with a 40-byte digest, the build's own hash): a
/// 32-byte digest caps collisions at 128 bits, and BLAKE2b-320 is the one
/// 40-byte hash the build already runs, so no second wide hash joins it.
#[cfg(not(feature = "blake2b-320"))]
pub(crate) type BindHash = crypto::hash::platform_keccak::PlatformKeccak256;
/// See the default's docs.
#[cfg(feature = "blake2b-320")]
pub(crate) type BindHash = crypto::hash::blake2b::Blake2b320;

// The binding digest fills a node exactly.
const _: () = assert!(
    <<BindHash as digest::OutputSizeUser>::OutputSize as digest::typenum::Unsigned>::USIZE
        == multilinear::whir_hash::WHIR_DIGEST_BYTES
);

/// A finished [`BindHash`] as a node.
pub(crate) fn bind_node(h: BindHash) -> Commitment {
    digest::Digest::finalize(h).into()
}

/// [`BindHash`] of `bytes`: a block's id over its statement bytes.
pub(crate) fn bind_digest(bytes: &[u8]) -> Commitment {
    let mut h = <BindHash as digest::Digest>::new();
    digest::Digest::update(&mut h, bytes);
    bind_node(h)
}

/// The first 32 bytes of a node.
pub(crate) fn to32(x: impl AsRef<[u8]>) -> [u8; 32] {
    let mut out = [0u8; 32];
    out.copy_from_slice(&x.as_ref()[..32]);
    out
}

/// A 32-byte digest as a node, zero-padded.
pub(crate) fn from32(x: impl AsRef<[u8]>) -> Commitment {
    let mut out = [0u8; multilinear::whir_hash::WHIR_DIGEST_BYTES];
    out[..32].copy_from_slice(&x.as_ref()[..32]);
    out
}

/// Under `blake2b-320` every identity this module hashes is 40 bytes, and a
/// change in its last 8 bytes (past a 32-byte digest) is refused where the
/// identity is checked. At 32-byte nodes the same tests pin today's bytes.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::lfm::block_node::{BlockLayout, ID_WORDS};
    use crate::lfm::whir_block::{claims_block, id_words, out_halves};
    use crate::lfm::word::{LfmWord, base_word};
    use crate::tables::types::FE;
    use multilinear::whir_hash::WHIR_DIGEST_BYTES;

    #[test]
    fn a_binding_digest_is_keccak_at_32_bytes_and_blake2b_320_under_320() {
        let id = bind_digest(b"statement");
        assert_eq!(id.len(), WHIR_DIGEST_BYTES);
        assert_eq!(ID_WORDS, crate::lfm::edsl::NODE_WORDS);
        #[cfg(not(feature = "blake2b-320"))]
        {
            // Today's id: Keccak-256 of the statement, two words.
            assert_eq!(id, crate::statement::elf_digest(b"statement"));
            assert_eq!(ID_WORDS, 2);
        }
        #[cfg(feature = "blake2b-320")]
        {
            use digest::Digest;
            let want: [u8; 40] = crypto::hash::blake2b::Blake2b320::digest(b"statement").into();
            assert_eq!(id, want);
            assert_eq!(ID_WORDS, 3);
            // The tail is hash output, not padding.
            assert_ne!(id[32..], [0u8; 8]);
            assert_ne!(bind_digest(b"statemenu")[32..], id[32..]);
        }
    }

    /// The block id: every byte, the BLAKE2b-320 tail included, moves its
    /// published words, and [`claims_block`] (the verifier's `top_claims`)
    /// refuses a top that publishes another id.
    #[test]
    fn a_block_id_binds_its_every_byte_where_the_top_is_claimed() {
        let id = bind_digest(b"statement");
        let output = b"block output".to_vec();
        let layout = BlockLayout::top(2, out_halves(&output).len());
        let words_of = |id: &Commitment| -> Vec<(u32, LfmWord)> {
            let mut words = id_words(id).to_vec();
            words.resize(layout.state(layout.state_words), base_word(FE::zero()));
            words.extend(out_halves(&output).into_iter().map(base_word));
            words
                .into_iter()
                .enumerate()
                .map(|(i, w)| (i as u32, w))
                .collect()
        };
        assert!(claims_block(&layout, &id, &output, &words_of(&id)));
        #[cfg(feature = "blake2b-320")]
        assert_ne!(id_words(&id)[2], [FE::zero(); 4], "the third id word");
        for k in 0..WHIR_DIGEST_BYTES {
            let mut other = id;
            other[k] ^= 1;
            assert_ne!(id_words(&other), id_words(&id), "id byte {k} is published");
            assert!(
                !claims_block(&layout, &id, &output, &words_of(&other)),
                "a top publishing id byte {k} changed is refused"
            );
        }
    }

    /// A range cluster's bound: every byte of the block id it binds moves it,
    /// and under `blake2b-320` its tail is hash output. It is checked through
    /// the leaf's program id (`LeafArtifacts::into_artifacts` derives the id
    /// under the coordinator's bound; see `wlfm`'s `program_id_width_tests`).
    #[test]
    fn a_range_bound_binds_every_byte_of_the_block_id() {
        use crate::lfm::cluster_levels::range_bound;
        let id = bind_digest(b"statement");
        let map = [0u8, 1, 1, 0];
        let bound = range_bound(b"tag", &id, 4, &map, Some(1));
        assert_eq!(bound.len(), WHIR_DIGEST_BYTES);
        #[cfg(feature = "blake2b-320")]
        assert_ne!(bound[32..], [0u8; 8], "the bound's tail is hash output");
        for k in 0..WHIR_DIGEST_BYTES {
            let mut other = id;
            other[k] ^= 1;
            let moved = range_bound(b"tag", &other, 4, &map, Some(1));
            assert_ne!(moved, bound, "id byte {k} moves the bound");
            #[cfg(feature = "blake2b-320")]
            assert_ne!(moved[32..], bound[32..], "id byte {k} moves the bound's tail");
        }
    }
}
