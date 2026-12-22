//! ★ The hash the WHIR path runs on: standard 7-round BLAKE3
//! ([`crypto::hash::blake3::Blake3Std`]) for a proof's Merkle trees, its
//! Fiat-Shamir sponge and its proof-of-work.
//!
//! One hash names all three consumers, so a proof's trees under one hash and
//! its sponge under another (the silent "half-flip") cannot be written: there
//! is no second hash on this path to name.
//!
//! The leaf is the fold block's canonical big-endian bytes under `Blake3Std`,
//! a parent the one compression over its two 32-byte children, the sponge
//! [`Blake3StdTranscriptHash`] and the grind its digest's: standard 7-round
//! BLAKE3. Under `cuda` the trees are hashed by `math_cuda::DeviceHash::Blake3`'s
//! kernels (`math_cuda::blake3_whir`).
//!
//! [`Commitment`] stays `[u8; 32]`, so every proof type on this path
//! (`ChainProof`, `StackedProof`, `CosetOpening`, `Proof<Commitment>`, and
//! `MultiProof` above them) keeps its layout, its rkyv derives and its
//! serialized length.

use crypto::fiat_shamir::default_transcript::DefaultTranscript;
#[cfg(not(any(feature = "blake2b-256", feature = "blake2b-320")))]
use crypto::fiat_shamir::transcript_hash::Blake3StdTranscriptHash;
use crypto::fiat_shamir::transcript_hash::TranscriptHash;
#[cfg(not(any(feature = "blake2b-256", feature = "blake2b-320")))]
use crypto::merkle_tree::backends::types::BatchBlake3StdBackend;
#[cfg(not(feature = "ext4"))]
use math::field::extensions_goldilocks::Degree3GoldilocksExtensionField as WhirExtension;
#[cfg(feature = "ext4")]
use math::field::extensions_goldilocks::Degree4GoldilocksExtensionField as WhirExtension;
use math::field::{element::FieldElement, traits::IsField};
use math::traits::AsBytes;

use crate::whir_commit::Commitment;

/// The name a proof's roots may be called by: for banners, KATs and
/// diagnostics. Never absorbed into a WHIR transcript.
#[cfg(not(any(feature = "blake2b-256", feature = "blake2b-320")))]
pub const WHIR_HASH_NAME: &str = "blake3-std";
/// PoC: BLAKE2b-256.
#[cfg(all(feature = "blake2b-256", not(feature = "blake2b-320")))]
pub const WHIR_HASH_NAME: &str = "blake2b-256";
/// PoC: BLAKE2b-320 (wins when both features are on).
#[cfg(feature = "blake2b-320")]
pub const WHIR_HASH_NAME: &str = "blake2b-320";

/// The Fiat-Shamir hash: the sponge's, and the one the proof-of-work grind
/// computes over.
#[cfg(not(any(feature = "blake2b-256", feature = "blake2b-320")))]
pub type WhirTranscriptHash = Blake3StdTranscriptHash;
#[cfg(all(feature = "blake2b-256", not(feature = "blake2b-320")))]
pub type WhirTranscriptHash = crypto::fiat_shamir::transcript_hash::Blake2b256TranscriptHash;
#[cfg(feature = "blake2b-320")]
pub type WhirTranscriptHash = crypto::fiat_shamir::transcript_hash::Blake2b320TranscriptHash;

/// The bytes of one Merkle node (a [`crate::whir_commit::Commitment`]).
#[cfg(not(feature = "blake2b-320"))]
pub const WHIR_DIGEST_BYTES: usize = 32;
/// PoC: BLAKE2b-320's 40-byte node.
#[cfg(feature = "blake2b-320")]
pub const WHIR_DIGEST_BYTES: usize = 40;

/// The digest the grind runs over: the transcript's hash, because the
/// grinding seed is `transcript.state()`.
pub type GrindingDigest = <WhirTranscriptHash as TranscriptHash>::Digest;

/// The Merkle backend: one leaf per fold block, 32-byte nodes.
#[cfg(not(any(feature = "blake2b-256", feature = "blake2b-320")))]
pub type WhirBackend<F> = BatchBlake3StdBackend<F>;
#[cfg(all(feature = "blake2b-256", not(feature = "blake2b-320")))]
pub type WhirBackend<F> = crypto::merkle_tree::backends::types::BatchBlake2b256Backend<F>;
#[cfg(feature = "blake2b-320")]
pub type WhirBackend<F> = crypto::merkle_tree::backends::types::BatchBlake2b320Backend<F>;

/// The block's Fiat-Shamir sponge over the cubic extension (the only
/// challenge field the block uses): the transcript a block proof's prover and
/// verifier start from ([`whir_sponge`]). Its `Default` is a fresh one: a
/// block's group draws its commit-time out-of-domain point from it
/// (`stark::multilinear_block::commit_ood_point`).
/// Under the PoC feature `ext4` the challenge field is the quartic.
pub type WhirSponge = DefaultTranscript<WhirExtension, WhirTranscriptHash>;

/// A fresh sponge: what a block proof's statement is absorbed into.
pub fn whir_sponge() -> WhirSponge {
    DefaultTranscript::new(&[])
}

/// The sponge's binding state, at the node width: what a statement publishes
/// for a transcript (a leaf's front, a columns digest). `state()`'s 32 bytes
/// at 32-byte nodes; under `blake2b-320` the whole 40-byte BLAKE2b-320 digest
/// of what was absorbed (a 32-byte state caps collisions at 128 bits). The
/// grinding seed and every challenge stay the 32-byte squeeze.
pub fn sponge_state(t: &WhirSponge) -> Commitment {
    use crypto::fiat_shamir::is_transcript::IsTranscript;
    t.binding_state()
        .try_into()
        .expect("the sponge's binding state is one node wide")
}

/// The leaf of a joint round-0 tree (`whir_chain::Round0Trees::One`):
/// `values` is `blocks` equal coset blocks laid end to end, hashed under
/// `Blake3Std` over a one-block prefix that carries the leaf's byte count, its
/// block count and its block's shape, then the values' bytes
/// (`crypto::merkle_tree::backends::blake3_joint`). `None` when the values do
/// not split into `blocks` equal blocks of one width.
pub fn joint_leaf<F>(values: &[FieldElement<F>], blocks: usize) -> Option<Commitment>
where
    F: IsField + 'static,
    FieldElement<F>: AsBytes + Sync + Send,
{
    #[cfg(not(any(feature = "blake2b-256", feature = "blake2b-320")))]
    {
        crypto::merkle_tree::backends::blake3_joint::joint_leaf(values, blocks)
    }
    // PoC: the same prefix and value bytes under the build's leaf digest (no
    // midstate: there is no device kernel to share it with).
    #[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
    {
        use crypto::merkle_tree::backends::blake3_joint::joint_leaf_prefix;
        if blocks == 0 || values.is_empty() || !values.len().is_multiple_of(blocks) {
            return None;
        }
        let width = values[0].as_bytes().len();
        let per_block = values.len() / blocks;
        let mut bytes = Vec::with_capacity(64 + values.len() * width);
        bytes.extend_from_slice(&joint_leaf_prefix(
            blocks as u64,
            per_block as u64,
            width as u64,
        ));
        let mut same_width = true;
        for value in values {
            let start = bytes.len();
            value.stream_bytes(&mut |b| bytes.extend_from_slice(b));
            same_width &= bytes.len() - start == width;
        }
        same_width.then(|| WhirBackend::<F>::hash_bytes(&bytes))
    }
}

/// ✓ The sponge's hash answers to the same name as the trees.
const _: () = {
    const fn same(a: &str, b: &str) -> bool {
        let (a, b) = (a.as_bytes(), b.as_bytes());
        if a.len() != b.len() {
            return false;
        }
        let mut i = 0;
        while i < a.len() {
            if a[i] != b[i] {
                return false;
            }
            i += 1;
        }
        true
    }
    assert!(same(WHIR_HASH_NAME, WhirTranscriptHash::NAME));
};

#[cfg(test)]
mod sponge_default_tests {
    use super::{WhirSponge, whir_sponge};
    use crypto::fiat_shamir::is_transcript::IsTranscript;
    use math::field::{
        element::FieldElement, extensions_goldilocks::Degree3GoldilocksExtensionField as Ext,
    };

    /// A default sponge is a fresh one: what a block group's commit-time point
    /// is drawn from, so both must agree draw for draw.
    #[test]
    fn a_default_sponge_is_a_fresh_one() {
        let mut fresh = whir_sponge();
        let mut default = WhirSponge::default();
        assert_eq!(fresh.state(), default.state());
        for t in [&mut fresh, &mut default] {
            t.append_bytes(b"commit-time point");
        }
        let a: FieldElement<Ext> = fresh.sample_field_element();
        let b: FieldElement<Ext> = default.sample_field_element();
        assert_eq!(a, b);
    }
}
