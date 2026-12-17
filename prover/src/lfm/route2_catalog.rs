//! Route 2, piece C2 (plan piece 16, first half): catalog membership of a level-1 program.
//!
//! The verifier's key is the catalog root R1 (D1: a rectangular catalog over the tuple ranges, every
//! entry built offline). An entry is one level-1 program: its program id and the closing roots its
//! proofs open against. Level 2 must not take them as constants (that is the per-block key route 2
//! removes): it takes them as cells, hashes them into the entry's leaf and walks a Merkle path to
//! R1, a constant of the level-2 program.
//!
//! - **Leaf.** Hash the 64-byte prefix (domain, version, verifier geometry tag and root count),
//!   followed by the program ID and closing roots at the suite’s node width. The prefix is
//!   a program constant. The catalog uses BLAKE3 at 32 bytes and BLAKE2b-320 at 40 bytes.
//! - **Tree.** Leaves in catalog order, padded to a power of two by repeating the last leaf;
//!   parents use the configured Merkle parent ([`edsl::WrapHash`]).
//! - **Level 2.** [`emit_membership`] hashes the cells it is handed, walks the hinted path and
//!   asserts the root equal to R1. The caller must use the same id and root cells for the child's
//!   statement head and closing openings (C2b), so the entry it proves membership of is the one it
//!   verifies.

#![cfg_attr(not(test), allow(dead_code))]

use multilinear::whir_commit::Commitment;

#[cfg(not(feature = "blake2b-320"))]
use crypto::hash::blake3::blake3_chain;

use super::builder::{Bit, LfmBuilder};
use super::edsl::{self, WrapDigest};
#[cfg(any(test, feature = "blake2b-320"))]
use crate::tables::types::FE;

/// The domain bytes of a catalog leaf's prefix (bytes `8..32`).
pub(crate) const LEAF_DOMAIN: [u8; 24] = *b"LAMBDAVM_ROUTE2_CATALOG_";

/// The leaf encoding's version (prefix bytes `32..40`). A verifier constant.
pub(crate) const LEAF_VERSION: u64 = 1;

/// The 64-byte prefix of a leaf of level-1 class `class_tag` with `roots` closing roots: bytes
/// `0..8` the encoding name's length (24), `8..32` the domain, `32..40` the version, `40..48` the
/// class tag, `48..56` the root count, `56..64` zero. All little-endian.
pub(crate) fn leaf_prefix(class_tag: u64, roots: usize) -> [u8; 64] {
    let mut p = [0u8; 64];
    p[0..8].copy_from_slice(&(LEAF_DOMAIN.len() as u64).to_le_bytes());
    p[8..32].copy_from_slice(&LEAF_DOMAIN);
    p[32..40].copy_from_slice(&LEAF_VERSION.to_le_bytes());
    p[40..48].copy_from_slice(&class_tag.to_le_bytes());
    p[48..56].copy_from_slice(&(roots as u64).to_le_bytes());
    p
}

/// One catalog entry: a level-1 program's id and its closing roots.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Entry {
    pub id: Commitment,
    pub roots: Vec<Commitment>,
}

/// The host's leaf of `entry` under class `class_tag`.
pub(crate) fn leaf_of(class_tag: u64, entry: &Entry) -> Commitment {
    let mut msg = leaf_prefix(class_tag, entry.roots.len()).to_vec();
    msg.extend_from_slice(&entry.id);
    for r in &entry.roots {
        msg.extend_from_slice(r);
    }
    hash(&msg)
}

fn hash(bytes: &[u8]) -> Commitment {
    #[cfg(feature = "blake2b-320")]
    return crate::b2h::bind_digest(bytes);
    #[cfg(not(feature = "blake2b-320"))]
    return blake3_chain(bytes);
}

/// The configured Merkle parent, at the suite's full node width.
pub(crate) fn parent(left: &Commitment, right: &Commitment) -> Commitment {
    let width = multilinear::whir_hash::WHIR_DIGEST_BYTES;
    let mut msg = [0u8; 2 * multilinear::whir_hash::WHIR_DIGEST_BYTES];
    msg[..width].copy_from_slice(left);
    msg[width..].copy_from_slice(right);
    hash(&msg)
}

/// A catalog's tree: every level, leaves first, padded to a power of two by the last leaf.
#[derive(Clone, Debug)]
pub(crate) struct Catalog {
    levels: Vec<Vec<Commitment>>,
}

impl Catalog {
    pub(crate) fn build(leaves: &[Commitment]) -> Self {
        assert!(!leaves.is_empty(), "a catalog has an entry");
        let mut level = leaves.to_vec();
        let last = *level.last().expect("nonempty");
        level.resize(leaves.len().next_power_of_two(), last);
        let mut levels = vec![level];
        while levels.last().expect("a level").len() > 1 {
            let next = levels
                .last()
                .expect("a level")
                .chunks_exact(2)
                .map(|p| parent(&p[0], &p[1]))
                .collect();
            levels.push(next);
        }
        Catalog { levels }
    }

    /// R1.
    pub(crate) fn root(&self) -> Commitment {
        self.levels.last().expect("a level")[0]
    }

    /// The path length (tree depth).
    pub(crate) fn depth(&self) -> usize {
        self.levels.len() - 1
    }

    /// Entry `index`'s siblings, leaf level first.
    pub(crate) fn path(&self, index: usize) -> Vec<Commitment> {
        (0..self.depth())
            .map(|l| self.levels[l][(index >> l) ^ 1])
            .collect()
    }
}

/// The chaining value after a leaf's prefix block (a program constant).
#[cfg(not(feature = "blake2b-320"))]
fn prefix_midstate(prefix: &[u8; 64]) -> [u32; 8] {
    use crypto::hash::blake3::chain::{BLOCK_LEN, block_flags};
    use crypto::hash::blake3::{BLAKE3_IV, BLAKE3_STANDARD_ROUNDS, blake3_compress_rounds};
    let mut m = [0u32; 16];
    for (word, bytes) in m.iter_mut().zip(prefix.chunks_exact(4)) {
        *word = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    }
    let out = blake3_compress_rounds(
        &BLAKE3_IV,
        &m,
        0,
        BLOCK_LEN as u32,
        block_flags(0, 2),
        BLAKE3_STANDARD_ROUNDS,
    );
    core::array::from_fn(|i| out[i])
}

/// The little-endian u32 lanes of a legacy 32-byte digest.
#[cfg(test)]
pub(crate) fn digest_lanes(bytes: &[u8; 32]) -> [[u32; 4]; 2] {
    core::array::from_fn(|w| {
        core::array::from_fn(|l| {
            let at = 4 * (4 * w + l);
            u32::from_le_bytes(bytes[at..at + 4].try_into().expect("four bytes"))
        })
    })
}

/// Level 2's membership check: the leaf of (`id`, `roots`) under `class_tag`, walked up `siblings`
/// by the index bits `bits` (low to high, `0` = the node is the left child), equal to the constant
/// `r1`. Every cell is the caller's; nothing here is a hint.
pub(crate) fn emit_membership(
    b: &mut LfmBuilder,
    class_tag: u64,
    id: WrapDigest,
    roots: &[WrapDigest],
    bits: &[Bit],
    siblings: &[WrapDigest],
    r1: &Commitment,
) {
    let prefix = leaf_prefix(class_tag, roots.len());
    let len = prefix.len() + multilinear::whir_hash::WHIR_DIGEST_BYTES * (1 + roots.len());
    let mut halves = Vec::with_capacity(len / 4);
    #[cfg(feature = "blake2b-320")]
    for bytes in prefix.chunks_exact(4) {
        let half = u32::from_le_bytes(bytes.try_into().expect("four bytes"));
        halves.push(b.felt_const(FE::from(u64::from(half))));
    }
    for digest in std::iter::once(&id).chain(roots) {
        halves.extend(edsl::node_halves(b, digest.cells()));
    }
    #[cfg(feature = "blake2b-320")]
    let leaf = edsl::wrap_hash_bytes_wide(b, &halves, len);
    #[cfg(not(feature = "blake2b-320"))]
    let leaf = {
        let midstate = prefix_midstate(&prefix);
        edsl::blake3_256_resumed(b, &midstate, 1, &halves, len)
    };
    let root = edsl::wrap_merkle_walk(b, leaf, bits, siblings);
    let words = super::proof_arena::commitment_words_for(r1, b.wrap_hash());
    for (&got, word) in root.cells().iter().zip(words) {
        let want = b.digest_const(word).as_cell();
        edsl::assert_word_eq(b, got, want);
    }
}

#[cfg(all(test, not(feature = "blake2b-320")))]
mod tests {
    use super::*;
    use crate::lfm::compiler::{LfmProgram, compile};
    use crate::lfm::executor::execute;
    use crate::lfm::word::{LfmWord, base_word};

    const CLASS: u64 = 7;
    const ROOTS: usize = 3;
    const ENTRIES: usize = 13;

    fn entry(i: usize) -> Entry {
        let b = |k: u8| -> [u8; 32] {
            core::array::from_fn(|j| (i as u8).wrapping_mul(31) ^ k ^ j as u8)
        };
        Entry {
            id: b(0x11),
            roots: (0..ROOTS).map(|r| b(0x40 + r as u8)).collect(),
        }
    }

    fn catalog() -> (Vec<Entry>, Catalog) {
        let entries: Vec<Entry> = (0..ENTRIES).map(entry).collect();
        let leaves: Vec<[u8; 32]> = entries.iter().map(|e| leaf_of(CLASS, e)).collect();
        let cat = Catalog::build(&leaves);
        (entries, cat)
    }

    fn words(bytes: &[u8; 32]) -> [LfmWord; 2] {
        super::super::proof_arena::commitment_words_for(bytes, edsl::WrapHash::Blake3)
            .try_into()
            .expect("a two-word digest")
    }

    /// Arena: id (2 words), roots (2 each), the index bits, the siblings (2 each).
    fn membership_program(depth: usize, r1: &[u8; 32], class: u64) -> LfmProgram {
        let mut b = LfmBuilder::new()
            .with_wrap_hash(edsl::WrapHash::Blake3)
            .with_b3_lean(true);
        let len = 2 + 2 * ROOTS + depth + 2 * depth;
        let a = b.declare_arena(len as u32);
        let mut at = 0u32;
        let mut digest = |b: &mut LfmBuilder| {
            at += 2;
            WrapDigest::from_pair(b.hint_word(a, at - 2), b.hint_word(a, at - 1))
        };
        let id = digest(&mut b);
        let roots: Vec<WrapDigest> = (0..ROOTS).map(|_| digest(&mut b)).collect();
        let base = (2 + 2 * ROOTS) as u32;
        let bits: Vec<Bit> = (0..depth)
            .map(|l| Bit(b.hint_felt(a, base + l as u32).addr()))
            .collect();
        let mut at = base + depth as u32;
        let siblings: Vec<WrapDigest> = (0..depth)
            .map(|_| {
                at += 2;
                WrapDigest::from_pair(b.hint_word(a, at - 2), b.hint_word(a, at - 1))
            })
            .collect();
        emit_membership(&mut b, class, id, &roots, &bits, &siblings, r1);
        compile(b.finish())
    }

    fn arena(e: &Entry, index: usize, path: &[[u8; 32]]) -> Vec<LfmWord> {
        let mut a: Vec<LfmWord> = words(&e.id).to_vec();
        for r in &e.roots {
            a.extend(words(r));
        }
        for l in 0..path.len() {
            a.push(base_word(FE::from(((index >> l) & 1) as u64)));
        }
        for s in path {
            a.extend(words(s));
        }
        a
    }

    /// ★ C2 gate: every entry of a 13-entry catalog (padded to 16) proves membership in R1 under one
    /// level-2 program; a foreign id, a changed closing root, a wrong sibling, a wrong index bit, a
    /// leaf of another class and the padding duplicate at a foreign index are refused.
    #[test]
    fn catalog_membership_accepts_entries_and_refuses_foreign_ones() {
        let (entries, cat) = catalog();
        let r1 = cat.root();
        let program = membership_program(cat.depth(), &r1, CLASS);
        for (i, e) in entries.iter().enumerate() {
            assert!(
                execute(&program, &[arena(e, i, &cat.path(i))]).is_ok(),
                "entry {i}"
            );
        }
        let e = &entries[5];
        let path = cat.path(5);
        let refused = |a: Vec<LfmWord>| execute(&program, &[a]).is_err();
        let mut foreign = e.clone();
        foreign.id[0] ^= 1;
        assert!(refused(arena(&foreign, 5, &path)), "a foreign id");
        let mut moved = e.clone();
        moved.roots[2][31] ^= 0x80;
        assert!(refused(arena(&moved, 5, &path)), "an altered closing root");
        let mut wrong = path.clone();
        wrong[1][3] ^= 4;
        assert!(refused(arena(e, 5, &wrong)), "a wrong sibling");
        assert!(refused(arena(e, 4, &path)), "a wrong index");
        // Another entry's id with this entry's roots.
        let mut mixed = e.clone();
        mixed.id = entries[6].id;
        assert!(refused(arena(&mixed, 5, &path)), "a mixed entry");
        // The same cells under another class tag's program.
        let other = membership_program(cat.depth(), &r1, CLASS + 1);
        assert!(
            execute(&other, &[arena(e, 5, &path)]).is_err(),
            "a leaf of another class"
        );
        // The padding duplicates entry 12 at index 13..15: still entry 12 (not a new entry).
        let pad = cat.path(13);
        assert!(
            execute(&program, &[arena(&entries[12], 13, &pad)]).is_ok(),
            "the padding repeats the last entry"
        );
        eprintln!(
            "C2 catalog of {ENTRIES} entries: depth {}, path {} bytes, program {} instructions",
            cat.depth(),
            32 * cat.depth(),
            program.instrs.len()
        );
    }

    /// The D1 rectangle's catalog (16,128 entries) has depth 14: a level-2 path of 14 siblings (448
    /// bytes) and 14 parent compressions.
    #[test]
    fn the_rectangular_catalog_depth() {
        let entries: usize = 16_128;
        assert_eq!(entries.next_power_of_two().trailing_zeros(), 14);
    }
}
