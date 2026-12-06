//! Host-side arena filler: real proof BYTES → LFM arena words.
//!
//! Input is the guest's wire-format blob, not an in-memory bundle — see
//! the archived view in place, exactly as the recursion guest does.
//!
//! ## The packing rule this module exists to enforce
//!
//! An arena is a vector of `u32` words, NOT a byte stream. Every field must be
//! packed into its OWN halves; concatenating fields and packing afterwards lets
//! a field whose length is not a multiple of four shift every field behind it.
//! That bug cost real debugging time in R1e and it is silent — the halves count
//! still comes out right, only the values are wrong.

// Through the TRAIT rather than the byte backend's inherent method: the pinned
// backend is whichever `hash_pin` names, and only the trait form is common to
// all of them.
use crypto::merkle_tree::traits::IsStreamingLeafBackend;
use math::field::element::FieldElement;
use stark::config::Commitment;

use crate::tables::types::GoldilocksField;

use super::keccak_host::pack_stream;
use super::word::LfmWord;

type FE = FieldElement<GoldilocksField>;

/// The BATCHED Merkle backend the block path commits under, over any field.
///
/// ⛔ Use this rather than `stark::config::BatchedMerkleTreeBackend`, which is
/// `BatchBlake3Backend` by definition — a workspace-default ALIAS, and therefore
/// the same silent spelling of the default that `Prover` and `Verifier` are. A
/// test comparing a machine leaf against that alias compares against BLAKE3
/// whatever the branch pins.
pub type BlockBatched<F> =
    <stark::config::DefaultStarkHash as stark::config::StarkHash>::Batched<F>;

/// The PAIR backend FRI layers commit under. See [`BlockBatched`]; the alias it
/// replaces is `stark::config::FriLayerMerkleTreeBackend` = `PairBlake3Backend`.
pub type BlockPair<F> = <stark::config::DefaultStarkHash as stark::config::StarkHash>::Pair<F>;

/// The Merkle backend the main trace is committed under — the BLOCK PATH's pin,
/// not a locally chosen equivalent and no longer `stark`'s default alias, so a
/// branch that pins a different hash reaches this module too.
type MainBackend = BlockBatched<GoldilocksField>;

/// Halves in one 32-byte commitment.
pub const ROOT_HALVES: usize = 8;

/// Arena words one commitment occupies, HOST side: two, a byte digest's. The
/// counterpart of `edsl::digest_words`, the machine side's reader.
pub fn words_per_root_for(_hash: super::edsl::WrapHash) -> usize {
    2
}

// ==================== one query's main-trace opening ====================

/// One FRI query's MAIN-trace opening, in the form the machine consumes it.
///
/// This is the input to [`crate::lfm::edsl::wrap_merkle_walk`] and the thing
/// R1f authenticates: a real row pair from a real continuation-epoch proof,
/// against that proof's own committed root.
///
/// ## What the verifier does with these fields
///
/// `Verifier::verify_opening_pair` hashes `evaluations ‖ evaluations_sym` into
/// one leaf and folds it up `merkle_path` at index `iota`. The pair is one leaf
/// because `ROWS_PER_LEAF = 2`: a query opens a value and its symmetric
/// counterpart, which are the two bit-reversed rows `2·iota` and `2·iota+1`, so
/// a single path authenticates both.
pub struct MainTraceOpening {
    /// The committed root, read off the proof — the oracle for the whole leg.
    pub root: Commitment,
    /// `evaluations ‖ evaluations_sym` in hash order: the row pair written
    /// column by column, each element rendered big-endian by the leaf hasher.
    pub values: Vec<FE>,
    /// Where `evaluations_sym` starts — i.e. the table's column count.
    pub num_columns: usize,
    /// Sibling digests, LEAF LEVEL FIRST. That is the order
    /// `verify_merkle_path_from_leaf_hash` consumes them in: it walks the vector
    /// forwards while shifting the index right, so element 0 pairs with the
    /// index's least significant bit. (`Proof`'s doc comment describes the
    /// reverse; the code is what this mirrors.)
    pub siblings: Vec<Commitment>,
}

impl MainTraceOpening {
    /// Reads a main-trace opening from an existing FRI proof.
    pub fn extract(
        proof: stark::proof::view::StarkProofView<
            '_,
            GoldilocksField,
            crate::tables::types::GoldilocksExtension,
            (),
        >,
        query: usize,
    ) -> MainTraceOpening {
        assert!(
            query < proof.deep_poly_openings_len(),
            "query {query} out of range ({} openings)",
            proof.deep_poly_openings_len()
        );
        let opening = proof.deep_poly_opening(query).main_trace_polys();
        let evaluations = opening.evaluations();
        let sym = opening.evaluations_sym();
        assert_eq!(
            evaluations.len(),
            sym.len(),
            "a row pair's two rows must have the same width"
        );
        MainTraceOpening {
            root: *proof.lde_trace_main_merkle_root(),
            num_columns: evaluations.len(),
            values: evaluations.iter().chain(sym.iter()).cloned().collect(),
            siblings: opening.merkle_path().to_vec(),
        }
    }

    /// Path length = tree depth = the number of index bits the walk consumes.
    pub fn depth(&self) -> usize {
        self.siblings.len()
    }

    /// The leaf hash, computed by the PRODUCTION hasher on the production
    /// split — literally the call `verify_opening_pair` makes.
    pub fn leaf_hash(&self) -> Commitment {
        // ⚠ Named through the TRAIT, not left to inherent-method resolution. The
        // byte backend happens to carry an inherent `hash_data_from_slices` and
        // an algebraic one does not, so the unqualified call silently resolves to
        // the byte backend's own method and then fails to exist under any other
        // pin. The trait form is the one every backend has.
        <MainBackend as IsStreamingLeafBackend<GoldilocksField>>::hash_data_from_slices(
            &self.values[..self.num_columns],
            &self.values[self.num_columns..],
        )
    }
}

// ==================== the cross-epoch L2G binding ====================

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

// ==================== the attestation's program id ====================

// ============ the cross-epoch REGISTER boundary ============
