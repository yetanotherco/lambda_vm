//! Verify WHIR openings with the configured leaf hash and Merkle walk. A leaf hashes one felt per
//! base value or three coordinates per extension value.
//!
//! Round-zero values are hinted into full words and lifted into the fold. BLAKE3's `BitDec` input
//! holds each arena word's upper lanes to zero while rendering each value as eight canonical
//! big-endian bytes. Keep the folded base values in the authenticated leaf; a standalone hint does
//! not enforce the upper-lane bound.
//!
//! BLAKE3 uses binary trees and two digest words. A joint opening starts from the constant prefix
//! midstate, derived from the chain's shape by [`emit_joint_block_leaf`].

use super::builder::{Bit, Felt, LfmBuilder};
use super::edsl::{self, MAX_DIGEST_CELLS, WrapDigest, WrapHash};

/// A tree's root, unpacked once and compared against every opening of the
/// tree: one `[Felt; 4]` a digest cell, two under BLAKE3 (eight `u32`
/// lanes).
#[derive(Clone, Copy, Debug)]
pub struct RootLanes {
    words: [[Felt; 4]; MAX_DIGEST_CELLS],
    len: u8,
}

impl RootLanes {
    /// A one-cell root's four lanes.
    pub fn one(lanes: [Felt; 4]) -> Self {
        Self {
            words: [lanes; MAX_DIGEST_CELLS],
            len: 1,
        }
    }

    /// `digest`'s cells, each unpacked: one `Unpack` a cell.
    pub fn unpack(b: &mut LfmBuilder, digest: WrapDigest) -> Self {
        let first = b.unpack(digest[0]);
        // An unused slot repeats the first word, as `WrapDigest::from_cell`'s
        // does: nothing reads past `len`.
        let mut words = [first; MAX_DIGEST_CELLS];
        for (k, cell) in digest.cells().iter().enumerate().skip(1) {
            words[k] = b.unpack(*cell);
        }
        Self {
            words,
            len: digest.len() as u8,
        }
    }

    /// The lanes, one `[Felt; 4]` a digest cell, as
    /// [`edsl::assert_digest_eq_lanes`] takes them.
    pub fn words(&self) -> &[[Felt; 4]] {
        &self.words[..self.len as usize]
    }
}

impl From<[Felt; 4]> for RootLanes {
    fn from(lanes: [Felt; 4]) -> Self {
        Self::one(lanes)
    }
}

impl From<&[Felt; 4]> for RootLanes {
    fn from(lanes: &[Felt; 4]) -> Self {
        Self::one(*lanes)
    }
}

impl From<&RootLanes> for RootLanes {
    fn from(root: &RootLanes) -> Self {
        *root
    }
}

/// Base felts an extension element decomposes to (3 on the cubic, 4 under `ext4`).
const FELTS_PER_EXT: usize = crate::tables::types::EXT_DEGREE;

/// A rate block, in felts: eight (64 bytes, one BLAKE3 block).
const RATE_FELTS: usize = 8;

/// Felts a `Pack` assembles into one sponge word.
const FELTS_PER_WORD: usize = 4;

/// Preserve whether a block is base or extension. A base leaf absorbs one felt per value and an
/// extension leaf absorbs three: round 0's current codeword (`RoundOpenings::Base` on the host),
/// or every later block. The value-blind body's type ([`kc_body::open::BlockValues`]).
pub type BlockValues<'a> = kc_body::open::BlockValues<'a, LfmBuilder>;

/// INSTRUCTIONS [`emit_block_leaf`] emits over a block of `felts` felts reached
/// through `unpacks` `Unpack` rows.
///
/// Every term by its shape: one `Unpack` per EXTENSION value and none for a
/// base one (a base value is already a lane); `ceil(felts/4)` `Pack` rows, one
/// per sponge word, the tail zero-padded; and `ceil(words/2)` permutations,
/// because a rate block is two words. The two ceilings compose to
/// `ceil(felts/8)` at every width.
pub const fn block_leaf_rows(felts: usize, unpacks: usize) -> usize {
    if felts == 0 {
        // An empty leaf hashes nothing. Unreachable from a chain — a block is `2^k` values with
        // `k >= 1` — and stated rather than left to underflow.
        return unpacks;
    }
    unpacks + felts.div_ceil(FELTS_PER_WORD) + felts.div_ceil(RATE_FELTS)
}

/// INSTRUCTIONS [`emit_verify_opening_at`] emits for one query.
///
/// The leaf, then the walk at two rows a level — one `Select` and one
/// `compress`, because an algebraic digest is ONE cell and the whole digest
/// swaps on the same bit (`edsl.rs:756-771`) — then the root comparison, which
/// is one `Unpack` of the walked cell and four lowered asserts at two rows each
/// (`edsl.rs:846-851`, `builder.rs:283-287`). The root's own lanes are unpacked
/// once by the caller and shared across every query against that root, so they
/// are not charged here.
pub const fn verify_opening_rows(felts: usize, unpacks: usize, depth: usize) -> usize {
    verify_opening_rows_capped(felts, unpacks, depth, 0)
}

/// [`verify_opening_rows`] against a tree capped at height `cap`
/// ([`CapCells`]): the walk stops `cap` levels short (`2·cap` rows fewer),
/// the cap mux picks the node with `2^cap − 1` `Select` rows, and the
/// comparison is of two VARIABLE cells, so it unpacks both (one `Unpack` more
/// than against the hoisted root lanes). At `cap = 0` it is the root form.
pub const fn verify_opening_rows_capped(
    felts: usize,
    unpacks: usize,
    depth: usize,
    cap: usize,
) -> usize {
    let leaf = block_leaf_rows(felts, unpacks);
    let walk = 2 * (depth - cap);
    let compare = 1 + 2 * FELTS_PER_WORD;
    if cap == 0 {
        leaf + walk + compare
    } else {
        leaf + walk + ((1usize << cap) - 1) + 1 + compare
    }
}

/// PERMUTATIONS one query's opening costs: the leaf's blocks plus one parent a
/// level. This is the term the chain's cost is dominated by, and it is a
/// function of the block's felts and the tree's depth alone — no row
/// bookkeeping enters it.
pub const fn verify_opening_perms(felts: usize, depth: usize) -> usize {
    verify_opening_perms_capped(felts, depth, 0)
}

/// [`verify_opening_perms`] against a tree capped at height `cap`: `cap`
/// parents fewer. The cap's own `2^cap − 1` parents are paid once per TREE,
/// by [`cap_check_perms`].
pub const fn verify_opening_perms_capped(felts: usize, depth: usize, cap: usize) -> usize {
    felts.div_ceil(RATE_FELTS) + depth - cap
}

/// PERMUTATIONS one tree's cap check costs: the cap hashed up to its root,
/// `2^cap − 1` parents. Nothing at `cap = 0`.
pub const fn cap_check_perms(cap: usize) -> usize {
    (1usize << cap) - 1
}

/// INSTRUCTIONS one tree's cap check costs beyond its hinted words: the
/// `2^cap − 1` parents (one `compress` each) and the root comparison (one
/// `Unpack` and four lowered asserts). Nothing at `cap = 0`: an uncapped tree
/// is compared against its root lanes query by query.
pub const fn cap_check_rows(cap: usize) -> usize {
    if cap == 0 {
        0
    } else {
        cap_check_perms(cap) + 1 + 2 * FELTS_PER_WORD
    }
}

/// Share [`edsl::wrap_leaf_hash`] with the commitment builder so the same element stream gives the
/// same digest.
pub fn emit_block_leaf(b: &mut LfmBuilder, values: BlockValues<'_>) -> WrapDigest {
    let _cs = super::builder::census_hook::Scope::new("emit_block_leaf");
    match values {
        BlockValues::Base(felts) => edsl::wrap_leaf_hash(b, felts),
        BlockValues::Ext(cells) => {
            let mut felts = Vec::with_capacity(FELTS_PER_EXT * cells.len());
            for value in cells {
                let lanes = b.unpack(value.as_cell());
                felts.extend_from_slice(&lanes[..FELTS_PER_EXT]);
            }
            edsl::wrap_leaf_hash(b, &felts)
        }
    }
}

/// The joint leaf of a grouped run's round-0 tree
/// (`whir_commit::verify_joint_opening_capped`): `values` is `blocks` base
/// blocks end to end, hashed under BLAKE3 as `Blake3Std(prefix ‖ values)`
/// ([`emit_blake3_joint_leaf`]).
pub fn emit_joint_block_leaf(
    b: &mut LfmBuilder,
    values: BlockValues<'_>,
    blocks: usize,
) -> WrapDigest {
    let _cs = super::builder::census_hook::Scope::new("emit_joint_block_leaf");
    assert_eq!(
        b.wrap_hash(),
        WrapHash::Blake3,
        "a joint leaf hashes under the BLAKE3 leaf"
    );
    let BlockValues::Base(felts) = values else {
        panic!("a BLAKE3 joint leaf hashes its round-0 base values one a word");
    };
    emit_blake3_joint_leaf(b, felts, blocks)
}

/// Hash the joint prefix followed by canonical big-endian values. The prefix fills a whole block,
/// so start from its interned midstate. Derive the prefix from the number and width of blocks in
/// the verifier shape; a hinted midstate would leave the prefix unbound.
pub fn emit_blake3_joint_leaf(b: &mut LfmBuilder, felts: &[Felt], blocks: usize) -> WrapDigest {
    let _cs = super::builder::census_hook::Scope::new("emit_blake3_joint_leaf");
    use crypto::merkle_tree::backends::blake3_joint::{JOINT_LEAF_PREFIX_LEN, joint_leaf_midstate};
    assert!(
        blocks >= 1 && !felts.is_empty() && felts.len().is_multiple_of(blocks),
        "a joint leaf is {blocks} equal blocks, not {} values",
        felts.len()
    );
    let per_block = felts.len() / blocks;
    // PoC: under BLAKE2b the base hashes the prefix afresh (`whir_hash::joint_leaf`, no midstate),
    // so the leaf is the prefix's four lane words, then the values.
    #[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
    {
        use crypto::merkle_tree::backends::blake3_joint::joint_leaf_prefix;
        let prefix = joint_leaf_prefix(blocks as u64, per_block as u64, BYTES_PER_BASE as u64);
        let words: [super::builder::Cell; 4] = core::array::from_fn(|w| {
            let lanes = core::array::from_fn(|l| {
                let at = 16 * w + 4 * l;
                crate::tables::types::FE::from(u64::from(u32::from_le_bytes(
                    prefix[at..at + 4].try_into().expect("4 bytes"),
                )))
            });
            b.digest_const(lanes).as_cell()
        });
        let o = edsl::blake2b_felts(b, edsl::B2_OUTLEN, Some(words), felts);
        return edsl::b2_digest(&o);
    }
    #[allow(unreachable_code)]
    let midstate = joint_leaf_midstate(blocks as u64, per_block as u64, BYTES_PER_BASE as u64);
    // The prefix is exactly the one block the midstate stands for.
    const _: () = assert!(JOINT_LEAF_PREFIX_LEN == super::blake3::chain::BLOCK_LEN);
    edsl::blake3_felts_resumed(b, &midstate, 1, felts)
}

/// Bytes a base value streams as in a leaf: its canonical `u64`, big-endian.
pub(crate) const BYTES_PER_BASE: usize = 8;

/// Under a BLAKE2b suite, a joint leaf's prefix block (`joint_leaf_prefix` of `blocks` blocks of
/// `per_block` values) as its sixteen little-endian `u32` halves: the K / C body hashes it afresh
/// ([`kc_body::open::JointLeaf::prefix`]), as [`emit_blake3_joint_leaf`] does there. `None` under
/// BLAKE3 (the body resumes from the midstate).
pub(crate) fn b2_joint_prefix_halves(blocks: usize, per_block: usize) -> Option<[u32; 16]> {
    if !cfg!(any(feature = "blake2b-256", feature = "blake2b-320")) {
        return None;
    }
    use crypto::merkle_tree::backends::blake3_joint::joint_leaf_prefix;
    let prefix = joint_leaf_prefix(blocks as u64, per_block as u64, BYTES_PER_BASE as u64);
    Some(core::array::from_fn(|h| {
        u32::from_le_bytes(prefix[4 * h..4 * h + 4].try_into().expect("4 bytes"))
    }))
}

/// Verify a WHIR opening using the transcript's low-to-high leaf bits and the caller's shared root
/// lanes, in the builder's digest width. `assert_digest_eq_lanes` makes root equality a
/// constraint, so a mismatched path has no satisfying witness.
pub fn emit_verify_opening_at(
    b: &mut LfmBuilder,
    values: BlockValues<'_>,
    index_bits: &[Bit],
    siblings: &[WrapDigest],
    root: &RootLanes,
) {
    let _cs = super::builder::census_hook::Scope::new("emit_verify_opening_at");
    assert_eq!(
        index_bits.len(),
        siblings.len(),
        "the path's siblings for every level of the tree"
    );
    let leaf = emit_block_leaf(b, values);
    let walked = edsl::wrap_merkle_walk(b, leaf, index_bits, siblings);
    edsl::assert_digest_eq_lanes(b, walked, root.words());
}

/// ★ One tree's authenticated Merkle cap — the gadget the STARK verifier
/// shares ([`super::merkle_cap`]): its only constructor checks the cap against
/// the tree's root, and its one entry point walks, muxes and compares.
pub use super::merkle_cap::CapCells;

/// An opening's authentication path as the leaf takes it: hinted with the round's other wires,
/// in the proof's order ([`kc_body::open::Siblings`]).
pub type Siblings<'a> = kc_body::open::Siblings<'a, LfmBuilder>;

/// How one tree's openings are authenticated in-guest: against its root
/// lanes (no cap — today's emission, instruction for instruction), or
/// against its authenticated [`CapCells`].
pub enum TreeAuth {
    Root(RootLanes),
    Cap(CapCells),
}

impl TreeAuth {
    /// The cap height the openings are cut to (0 for a root).
    pub fn cap_height(&self) -> usize {
        match self {
            TreeAuth::Root(_) => 0,
            TreeAuth::Cap(cap) => cap.height(),
        }
    }

    /// Walk the low index bits to the cap and select its node with the high bits. For
    /// [`TreeAuth::Root`] use [`emit_verify_opening_at`].
    pub fn verify_opening(
        &self,
        b: &mut LfmBuilder,
        values: BlockValues<'_>,
        index_bits: &[Bit],
        siblings: Siblings<'_>,
    ) {
        let Siblings::Child(siblings) = siblings;
        match self {
            TreeAuth::Root(root) => emit_verify_opening_at(b, values, index_bits, siblings, root),
            TreeAuth::Cap(cap) => {
                // The cap checks the path's length against the index and its
                // height.
                let leaf = emit_block_leaf(b, values);
                cap.verify_path(b, leaf, index_bits, siblings)
            }
        }
    }

    /// Hash all round-zero blocks in order under the joint leaf domain (BLAKE3's prefix), then
    /// authenticate at the shared index.
    pub fn verify_joint_opening(
        &self,
        b: &mut LfmBuilder,
        values: BlockValues<'_>,
        blocks: usize,
        index_bits: &[Bit],
        siblings: Siblings<'_>,
    ) {
        let Siblings::Child(siblings) = siblings;
        let leaf = emit_joint_block_leaf(b, values, blocks);
        match self {
            TreeAuth::Root(root) => {
                assert_eq!(
                    index_bits.len(),
                    siblings.len(),
                    "the path's siblings for every level of the tree"
                );
                let walked = edsl::wrap_merkle_walk(b, leaf, index_bits, siblings);
                edsl::assert_digest_eq_lanes(b, walked, root.words());
            }
            TreeAuth::Cap(cap) => cap.verify_path(b, leaf, index_bits, siblings),
        }
    }
}
