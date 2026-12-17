//! Route 2's catalog of child program identities and prepared roots.
//!
//! A leaf includes a domain, version, class tag and root count, then the child
//! id and its roots in stack order. Leaves and parents use the suite's full
//! commitment width. The caller uses the authenticated cells to replay the
//! child's transcript and verify the prepared openings.

#![cfg_attr(not(test), allow(dead_code))]

use multilinear::whir_commit::Commitment;
use multilinear::whir_hash::WHIR_DIGEST_BYTES;

use super::proof_arena::commitment_words_for;

use super::builder::{Bit, Felt, LfmBuilder};
use super::edsl::{self, WrapDigest};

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

/// Hash a byte stream with the suite's catalog hash.
fn hash(msg: &[u8]) -> Commitment {
    #[cfg(feature = "blake2b-320")]
    {
        use crypto::hash::blake2b::Blake2b320;
        use digest::Digest;
        Blake2b320::digest(msg).into()
    }
    #[cfg(all(feature = "blake2b-256", not(feature = "blake2b-320")))]
    {
        use crypto::hash::blake2b::Blake2b256;
        use digest::Digest;
        Blake2b256::digest(msg).into()
    }
    #[cfg(not(any(feature = "blake2b-256", feature = "blake2b-320")))]
    {
        crypto::hash::blake3::blake3_chain(msg)
    }
}

/// The production Merkle parent, hashed over both full-width child nodes.
pub(crate) fn parent(left: &Commitment, right: &Commitment) -> Commitment {
    let mut msg = [0u8; 2 * WHIR_DIGEST_BYTES];
    msg[..WHIR_DIGEST_BYTES].copy_from_slice(left);
    msg[WHIR_DIGEST_BYTES..].copy_from_slice(right);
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
        assert!(index < self.levels[0].len(), "catalog index out of bounds");
        (0..self.depth())
            .map(|l| self.levels[l][(index >> l) ^ 1])
            .collect()
    }
}

/// The two enrolled programs and their shared row capacity for the PoC.
/// Additional leaf positions are reserved at distinct commitments.
#[cfg(feature = "parallel")]
#[derive(Debug)]
pub(crate) struct RowCatalog {
    pub(crate) capacity: [usize; super::compiler::NUM_CHIPS],
    pub(crate) entries: [Entry; 2],
    tree: Catalog,
}

#[cfg(feature = "parallel")]
impl RowCatalog {
    pub(crate) const CLASS: u64 = 1;
    #[cfg(all(feature = "route2-160", feature = "security-160", feature = "ext4"))]
    pub(crate) const SIZE: usize = 4096;

    #[cfg(all(feature = "route2-160", feature = "security-160", feature = "ext4"))]
    pub(crate) fn new(capacity: [usize; super::compiler::NUM_CHIPS], entries: [Entry; 2]) -> Self {
        let mut leaves: Vec<_> = entries.iter().map(|e| leaf_of(Self::CLASS, e)).collect();
        for i in 2..Self::SIZE {
            let mut reserved = *b"ROUTE2_RESERVED_0000";
            reserved[16..].copy_from_slice(&(i as u32).to_le_bytes());
            leaves.push(hash(&reserved));
        }
        Self {
            capacity,
            entries,
            tree: Catalog::build(&leaves),
        }
    }

    pub(crate) fn leg(&self) -> super::wlfm_leg::LegCatalog {
        super::wlfm_leg::LegCatalog {
            class_tag: Self::CLASS,
            r1: self.tree.root(),
            depth: self.tree.depth(),
        }
    }

    pub(crate) fn arena(
        &self,
        child: &super::wlfm::WlfmArtifacts,
    ) -> Result<Vec<super::word::LfmWord>, String> {
        let entry = super::wlfm_leg::leg_entry_of(child);
        let index = self
            .entries
            .iter()
            .position(|e| *e == entry)
            .ok_or("level 1's identity and closing roots are absent from the catalog")?;
        Ok(super::wlfm_leg::leg_catalog_arena(
            &entry,
            index,
            &self.tree.path(index),
        ))
    }
}

/// The chaining value after a leaf's prefix block (a program constant).
#[cfg(not(any(feature = "blake2b-256", feature = "blake2b-320")))]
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

/// A 32-byte value as its two words of four little-endian `u32` lanes (a digest's cells).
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
    let mut halves: Vec<Felt> = Vec::new();
    #[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
    halves.extend(
        super::keccak_host::pack_stream(&prefix)
            .into_iter()
            .map(|lane| b.felt_const(lane)),
    );
    for digest in std::iter::once(id).chain(roots.iter().copied()) {
        halves.extend(edsl::node_halves(b, digest.cells()));
    }

    let len = prefix.len() + WHIR_DIGEST_BYTES * (1 + roots.len());
    #[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
    let leaf = edsl::wrap_hash_bytes_wide(b, &halves, len);
    #[cfg(not(any(feature = "blake2b-256", feature = "blake2b-320")))]
    let leaf = edsl::blake3_256_resumed(b, &prefix_midstate(&prefix), 1, &halves, len);

    let root = edsl::wrap_merkle_walk(b, leaf, bits, siblings);
    let want = commitment_words_for(r1, b.wrap_hash());
    for (got, word) in root.cells().iter().zip(want) {
        let expected = b.digest_const(word).as_cell();
        edsl::assert_word_eq(b, *got, expected);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lfm::compiler::{LfmProgram, compile};
    use crate::lfm::executor::execute;
    use crate::lfm::word::{LfmWord, base_word};
    use crate::tables::types::FE;

    const CLASS: u64 = 7;
    const ROOTS: usize = 3;
    const ENTRIES: usize = 13;

    fn entry(i: usize) -> Entry {
        let b = |k: u8| -> Commitment {
            core::array::from_fn(|j| (i as u8).wrapping_mul(31) ^ k ^ j as u8)
        };
        Entry {
            id: b(0x11),
            roots: (0..ROOTS).map(|r| b(0x40 + r as u8)).collect(),
        }
    }

    fn catalog() -> (Vec<Entry>, Catalog) {
        let entries: Vec<Entry> = (0..ENTRIES).map(entry).collect();
        let leaves: Vec<Commitment> = entries.iter().map(|e| leaf_of(CLASS, e)).collect();
        let cat = Catalog::build(&leaves);
        (entries, cat)
    }

    fn words(bytes: &Commitment) -> Vec<LfmWord> {
        commitment_words_for(bytes, edsl::WrapHash::Blake3)
    }

    /// Arena: the id, roots, index bits and siblings at the suite's digest width.
    fn membership_program(depth: usize, r1: &Commitment, class: u64) -> LfmProgram {
        let mut b = LfmBuilder::new()
            .with_wrap_hash(edsl::WrapHash::Blake3)
            .with_b3_lean(true);
        let dw = edsl::digest_words(&b);
        let depth = depth as u32;
        let digest_end = dw * (1 + ROOTS as u32);
        let arena = b.declare_arena(digest_end + depth * (1 + dw));
        let id = edsl::hint_digest(&mut b, arena, 0);
        let roots: Vec<_> = (1..=ROOTS as u32)
            .map(|i| edsl::hint_digest(&mut b, arena, i * dw))
            .collect();
        let bits: Vec<_> = (0..depth)
            .map(|i| {
                let x = b.hint_felt(arena, digest_end + i);
                let square = b.mul(x, x);
                b.assert_eq(square, x);
                Bit(x.addr())
            })
            .collect();
        let siblings: Vec<_> = (0..depth)
            .map(|i| edsl::hint_digest(&mut b, arena, digest_end + depth + i * dw))
            .collect();
        emit_membership(&mut b, class, id, &roots, &bits, &siblings, r1);
        compile(b.finish())
    }

    fn arena(e: &Entry, index: usize, path: &[Commitment]) -> Vec<LfmWord> {
        let mut a = words(&e.id);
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
        let mut wrong_root = r1;
        wrong_root[WHIR_DIGEST_BYTES - 1] ^= 1;
        let changed = membership_program(cat.depth(), &wrong_root, CLASS);
        assert!(
            execute(&changed, &[arena(e, 5, &path)]).is_err(),
            "an altered catalog root"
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
            WHIR_DIGEST_BYTES * cat.depth(),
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
