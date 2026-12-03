//! Verify WHIR openings with the configured leaf hash and Merkle walk. RPX hashes one felt per base
//! value or three coordinates per extension value. Key its leaf capacity on the felt count; using
//! the value count gives the wrong digest on short extension blocks.
//!
//! Round-zero values are hinted into full words and lifted into the fold. RPX and Poseidon1 leaves
//! pack them via a base-token receive. The memory bus balances that receive only when the arena
//! word's upper lanes are zero. BLAKE3's `BitDec` input enforces the same rule while rendering each
//! value as eight canonical big-endian bytes. Keep the folded base values in the authenticated
//! leaf; a standalone hint does not enforce the upper-lane bound.
//!
//! The lean Poseidon1 path hashes rate words directly and folds their [`BlockValues::BaseWords`]
//! unpacks. `Unpack` sends base tokens for those same lanes. In the four-ary walk, the executor
//! reads siblings in the required hint order and selects their placement from the index bits.
//!
//! BLAKE3 uses binary trees and two digest words. A joint opening starts from the constant prefix
//! midstate, derived from the chain's shape by [`emit_joint_block_leaf`].

use super::builder::{Bit, Cell, Ext, Felt, LfmBuilder};
use super::edsl::{self, MAX_DIGEST_CELLS, WrapDigest, WrapHash};
use super::instr::ArenaId;

/// A tree's root, unpacked once and compared against every opening of the
/// tree: one `[Felt; 4]` a digest cell — one under the felt hashes (four
/// felts), two under BLAKE3 (eight `u32` lanes).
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
        let second = match digest.cells() {
            [_, second] => b.unpack(*second),
            _ => first,
        };
        Self {
            words: [first, second],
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

/// Base felts a cubic extension element decomposes to.
const FELTS_PER_EXT: usize = 3;

/// The sponge's rate, in felts — the block size `leaf_capacity` is keyed on.
///
/// Shared with [`super::whir_transcript`], whose sponge is the same one: a
/// second spelling of the rate is a second thing to keep in step.
pub(super) const RATE_FELTS: usize = 8;

/// Felts a `Pack` assembles into one sponge word.
const FELTS_PER_WORD: usize = 4;

/// Preserve whether a block is base or extension. A base leaf absorbs one felt per value and an
/// extension leaf absorbs three.
#[derive(Clone, Copy)]
pub enum BlockValues<'a> {
    /// Round 0's current codeword, before any extension challenge has touched
    /// it — `RoundOpenings::Base` on the host.
    Base(&'a [Felt]),
    /// [`Self::Base`] as a lean leaf hints it (`LeafQuery::Lean`): the
    /// values four a hinted word, which the leaf hash takes as its rate words,
    /// and the felts each word's `Unpack` writes, which the fold reads (the
    /// module doc's "Under the lean query").
    BaseWords {
        words: &'a [Cell],
        felts: &'a [Felt],
    },
    /// Every successor block, and every current block after round 0.
    Ext(&'a [Ext]),
}

impl BlockValues<'_> {
    /// Values in the block: `2^k` for a fold of `k` variables.
    pub fn len(&self) -> usize {
        match self {
            BlockValues::Base(v) => v.len(),
            BlockValues::BaseWords { felts, .. } => felts.len(),
            BlockValues::Ext(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Base felts the leaf hashes — the number `leaf_capacity` is keyed on.
    pub fn felts(&self) -> usize {
        match self {
            BlockValues::Base(v) => v.len(),
            BlockValues::BaseWords { felts, .. } => felts.len(),
            BlockValues::Ext(v) => FELTS_PER_EXT * v.len(),
        }
    }
}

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
        // `sponge_leaf` returns the zero digest without permuting, and so does
        // the emitter. Unreachable from a chain — a block is `2^k` values with
        // `k >= 1` — and stated rather than left to underflow.
        return unpacks;
    }
    unpacks + felts.div_ceil(FELTS_PER_WORD) + felts.div_ceil(RATE_FELTS)
}

/// INSTRUCTIONS [`emit_verify_opening`] emits for one query.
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
    match values {
        BlockValues::Base(felts) => edsl::wrap_leaf_hash(b, felts),
        BlockValues::BaseWords { words, felts } => {
            assert_eq!(
                b.wrap_hash(),
                edsl::WrapHash::Poseidon1,
                "packed round-0 words hash under the Poseidon1 leaf"
            );
            super::p1w16_emit::leaf_hash_words(b, words, felts.len())
        }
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
/// blocks end to end, hashed under the Poseidon1 joint tag, or under BLAKE3
/// as `Blake3Std(prefix ‖ values)` ([`emit_blake3_joint_leaf`]).
pub fn emit_joint_block_leaf(
    b: &mut LfmBuilder,
    values: BlockValues<'_>,
    blocks: usize,
) -> WrapDigest {
    if b.wrap_hash() == WrapHash::Blake3 {
        let BlockValues::Base(felts) = values else {
            panic!("a BLAKE3 joint leaf hashes its round-0 base values one a word");
        };
        return emit_blake3_joint_leaf(b, felts, blocks);
    }
    assert_eq!(
        b.wrap_hash(),
        edsl::WrapHash::Poseidon1,
        "a joint leaf hashes under the Poseidon1 or the BLAKE3 leaf"
    );
    match values {
        BlockValues::Base(felts) => super::p1w16_emit::joint_leaf_hash(b, felts, blocks),
        BlockValues::BaseWords { words, felts } => {
            super::p1w16_emit::joint_leaf_hash_words(b, words, felts.len(), blocks)
        }
        BlockValues::Ext(_) => panic!("a joint leaf is a round-0 leaf, base-field"),
    }
}

/// Hash the joint prefix followed by canonical big-endian values. The prefix fills a whole block,
/// so start from its interned midstate. Derive the prefix from the number and width of blocks in
/// the verifier shape; a hinted midstate would leave the prefix unbound.
pub fn emit_blake3_joint_leaf(b: &mut LfmBuilder, felts: &[Felt], blocks: usize) -> WrapDigest {
    use crypto::merkle_tree::backends::blake3_joint::{JOINT_LEAF_PREFIX_LEN, joint_leaf_midstate};
    assert!(
        blocks >= 1 && !felts.is_empty() && felts.len().is_multiple_of(blocks),
        "a joint leaf is {blocks} equal blocks, not {} values",
        felts.len()
    );
    let per_block = felts.len() / blocks;
    let midstate = joint_leaf_midstate(blocks as u64, per_block as u64, BYTES_PER_BASE as u64);
    // The prefix is exactly the one block the midstate stands for.
    const _: () = assert!(JOINT_LEAF_PREFIX_LEN == super::blake3::chain::BLOCK_LEN);
    edsl::blake3_felts_resumed(b, &midstate, 1, felts)
}

/// Bytes a base value streams as in a leaf: its canonical `u64`, big-endian.
const BYTES_PER_BASE: usize = 8;

/// Verify a WHIR opening using the transcript's low-to-high leaf bits and the caller's shared root
/// lanes. `assert_digest_eq_lanes` makes root equality a constraint, so a mismatched path has no
/// satisfying witness.
pub fn emit_verify_opening(
    b: &mut LfmBuilder,
    values: BlockValues<'_>,
    index_bits: &[Bit],
    siblings: &[WrapDigest],
    root_lanes: &[Felt; 4],
) {
    emit_verify_opening_at(
        b,
        values,
        index_bits,
        siblings,
        &RootLanes::one(*root_lanes),
    );
}

/// [`emit_verify_opening`] against a root in the builder's digest width.
pub fn emit_verify_opening_at(
    b: &mut LfmBuilder,
    values: BlockValues<'_>,
    index_bits: &[Bit],
    siblings: &[WrapDigest],
    root: &RootLanes,
) {
    let hash = b.wrap_hash();
    assert_eq!(
        hash.path_hints(index_bits.len()),
        siblings.len(),
        "the path's siblings for every level of the tree"
    );
    let leaf = emit_block_leaf(b, values);
    let walked = if hash.arity() == 4 {
        super::p1w16_emit::walk4_child(b, leaf, index_bits, siblings)
    } else {
        edsl::wrap_merkle_walk(b, leaf, index_bits, siblings)
    };
    edsl::assert_digest_eq_lanes(b, walked, root.words());
}

/// ★ One tree's authenticated Merkle cap — the gadget the STARK verifier
/// shares ([`super::merkle_cap`]): its only constructor checks the cap against
/// the tree's root, and its one entry point walks, muxes and compares.
pub use super::merkle_cap::CapCells;

/// An opening's authentication path as the leaf takes it.
#[derive(Clone, Copy)]
pub enum Siblings<'a> {
    /// Hinted with the round's other wires, in the proof's child order
    /// ([`super::p1w16_emit::walk4_child`] at arity 4).
    Child(&'a [WrapDigest]),
    /// Left in `arena` from word `at`, in the proof's child order, and hinted
    /// at the walk in hint order (`LeafQuery::Lean`,
    /// [`super::p1w16_emit::hint_path_rotated`]) for
    /// [`super::p1w16_emit::walk4`]'s three `Select`s a level. Arity 4 only.
    Rotated { arena: ArenaId, at: u32 },
}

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
    /// [`TreeAuth::Root`] use [`emit_verify_opening`].
    pub fn verify_opening(
        &self,
        b: &mut LfmBuilder,
        values: BlockValues<'_>,
        index_bits: &[Bit],
        siblings: Siblings<'_>,
    ) {
        if let Siblings::Rotated { .. } = siblings {
            assert_eq!(b.wrap_hash().arity(), 4, "a rotated path is 4-ary");
        }
        match (self, siblings) {
            (TreeAuth::Root(root), Siblings::Child(siblings)) => {
                emit_verify_opening_at(b, values, index_bits, siblings, root)
            }
            (TreeAuth::Root(root), Siblings::Rotated { arena, at }) => {
                let leaf = emit_block_leaf(b, values);
                let hints = super::p1w16_emit::hint_path_rotated(b, arena, at, index_bits);
                let walked = super::p1w16_emit::walk4(b, leaf, index_bits, &hints);
                edsl::assert_digest_eq_lanes(b, walked, root.words());
            }
            (TreeAuth::Cap(cap), siblings) => {
                // The cap checks the path's length against the index and its
                // height at the builder's arity.
                let leaf = emit_block_leaf(b, values);
                match siblings {
                    Siblings::Child(siblings) => {
                        cap.verify_path_child(b, leaf, index_bits, siblings)
                    }
                    Siblings::Rotated { arena, at } => {
                        let walked = index_bits.len().saturating_sub(cap.mux_bits());
                        let hints = super::p1w16_emit::hint_path_rotated(
                            b,
                            arena,
                            at,
                            &index_bits[..walked],
                        );
                        cap.verify_path(b, leaf, index_bits, &hints);
                    }
                }
            }
        }
    }

    /// Hash all round-zero blocks in order under the joint leaf domain, then authenticate at the
    /// shared index. Poseidon1 uses a joint tag; BLAKE3 uses a prefix.
    pub fn verify_joint_opening(
        &self,
        b: &mut LfmBuilder,
        values: BlockValues<'_>,
        blocks: usize,
        index_bits: &[Bit],
        siblings: Siblings<'_>,
    ) {
        let arity = b.wrap_hash().arity();
        if let Siblings::Rotated { .. } = siblings {
            assert_eq!(arity, 4, "a rotated path is 4-ary");
        }
        let leaf = emit_joint_block_leaf(b, values, blocks);
        match (self, siblings) {
            (TreeAuth::Root(root), Siblings::Child(siblings)) => {
                let walked = if arity == 4 {
                    super::p1w16_emit::walk4_child(b, leaf, index_bits, siblings)
                } else {
                    assert_eq!(
                        b.wrap_hash().path_hints(index_bits.len()),
                        siblings.len(),
                        "the path's siblings for every level of the tree"
                    );
                    edsl::wrap_merkle_walk(b, leaf, index_bits, siblings)
                };
                edsl::assert_digest_eq_lanes(b, walked, root.words());
            }
            (TreeAuth::Root(root), Siblings::Rotated { arena, at }) => {
                let hints = super::p1w16_emit::hint_path_rotated(b, arena, at, index_bits);
                let walked = super::p1w16_emit::walk4(b, leaf, index_bits, &hints);
                edsl::assert_digest_eq_lanes(b, walked, root.words());
            }
            (TreeAuth::Cap(cap), Siblings::Child(siblings)) => {
                cap.verify_path_child(b, leaf, index_bits, siblings)
            }
            (TreeAuth::Cap(cap), Siblings::Rotated { arena, at }) => {
                let walked = index_bits.len().saturating_sub(cap.mux_bits());
                let hints =
                    super::p1w16_emit::hint_path_rotated(b, arena, at, &index_bits[..walked]);
                cap.verify_path(b, leaf, index_bits, &hints);
            }
        }
    }
}
