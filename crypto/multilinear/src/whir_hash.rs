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
//! [`Blake3StdTranscriptHash`] and the grind its digest's. The round count is
//! this module's, never the build's: the crate default `blake3-6round` moves
//! the STARK pipeline's BLAKE3, not this one. Under `cuda` the trees are
//! hashed by `math_cuda::DeviceHash::Blake3`'s kernels, which compile the WHIR
//! hash at 7 rounds whatever the STARK cubin's count
//! (`math_cuda::blake3_whir`).
//!
//! [`Commitment`] stays `[u8; 32]`, so every proof type on this path
//! (`ChainProof`, `StackedProof`, `CosetOpening`, `Proof<Commitment>`, and
//! `MultiProof` above them) keeps its layout, its rkyv derives and its
//! serialized length.

use crypto::fiat_shamir::default_transcript::DefaultTranscript;
use crypto::fiat_shamir::transcript_hash::{Blake3StdTranscriptHash, TranscriptHash};
use crypto::merkle_tree::backends::types::BatchBlake3StdBackend;
use math::field::extensions_goldilocks::Degree3GoldilocksExtensionField;
use math::field::{element::FieldElement, traits::IsField};
use math::traits::AsBytes;

use crate::whir_commit::Commitment;

/// The name a proof's roots may be called by: for banners, KATs and
/// diagnostics. Never absorbed into a WHIR transcript.
pub const WHIR_HASH_NAME: &str = "blake3-std";

/// The Fiat-Shamir hash: the sponge's, and the one the proof-of-work grind
/// computes over.
pub type WhirTranscriptHash = Blake3StdTranscriptHash;

/// The digest the grind runs over: the transcript's hash, because the
/// grinding seed is `transcript.state()`.
pub type GrindingDigest = <WhirTranscriptHash as TranscriptHash>::Digest;

/// The Merkle backend: one leaf per fold block, 32-byte nodes.
pub type WhirBackend<F> = BatchBlake3StdBackend<F>;

/// The block's Fiat-Shamir sponge over the cubic extension (the only
/// challenge field the block uses): the transcript a block proof's prover and
/// verifier start from ([`whir_sponge`]). Its `Default` is a fresh one: a
/// block's group draws its commit-time out-of-domain point from it
/// (`stark::multilinear_block::commit_ood_point`).
pub type WhirSponge = DefaultTranscript<Degree3GoldilocksExtensionField, WhirTranscriptHash>;

/// A fresh sponge: what a block proof's statement is absorbed into.
pub fn whir_sponge() -> WhirSponge {
    DefaultTranscript::new(&[])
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
    crypto::merkle_tree::backends::blake3_joint::joint_leaf(values, blocks)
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
    assert!(same(WHIR_HASH_NAME, Blake3StdTranscriptHash::NAME));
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
