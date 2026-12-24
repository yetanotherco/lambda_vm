//! WHIR openings (the prover's `lfm::whir_open`, the Merkle walk of `lfm::edsl` and
//! `lfm::merkle_cap`): leaf hashes, the Merkle walk, a tree's root and its authenticated cap.
//! Under the builder's node hash ([`crate::NodeHash`]): BLAKE3 (two-word nodes) or BLAKE2b (two
//! words at 32 bytes, three at 40).

use alloc::vec::Vec;

use crate::b3::{self, Cv};
use crate::cap::pack_digest;
use crate::{KcBuild, NodeHash};

/// A tree's root, unpacked once: one `[felt; 4]` a word, [`NodeHash::node_words`] of them.
pub type RootLanes<F> = Vec<[F; 4]>;

/// An opened block: round 0's base values, or extension values after it.
pub enum BlockValues<'a, B: KcBuild> {
    Base(&'a [B::Felt]),
    Ext(&'a [B::Ext]),
}

impl<B: KcBuild> Clone for BlockValues<'_, B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<B: KcBuild> Copy for BlockValues<'_, B> {}

impl<B: KcBuild> BlockValues<'_, B> {
    /// Values in the block.
    pub fn len(&self) -> usize {
        match self {
            BlockValues::Base(v) => v.len(),
            BlockValues::Ext(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// An opening's authentication path, as hinted.
pub enum Siblings<'a, B: KcBuild> {
    Child(&'a [B::Digest]),
}

impl<B: KcBuild> Clone for Siblings<'_, B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<B: KcBuild> Copy for Siblings<'_, B> {}

/// One query's opening against one tree: the block and its path.
pub struct QueryOpening<'a, B: KcBuild> {
    pub values: BlockValues<'a, B>,
    pub siblings: Siblings<'a, B>,
}

/// A joint round 0's leaf: `blocks` base blocks of `per_block` values, hashed after a constant
/// prefix block (a function of the two counts): under BLAKE3 from that block's chaining value
/// `midstate`; under BLAKE2b (no midstate) the block itself, `prefix`'s sixteen halves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JointLeaf {
    pub blocks: usize,
    pub per_block: usize,
    pub midstate: [u32; 8],
    pub prefix: Option<[u32; 16]>,
}

/// A node's words: [`NodeHash::node_words`] of them (checked).
pub fn words<B: KcBuild>(d: &B::Digest) -> &[B::Cell] {
    let w = d.as_ref();
    assert_eq!(w.len(), B::HASH.node_words(), "a node is its hash's words");
    w
}

/// The Merkle parent hash `hash(left ‖ right)`: under BLAKE3 one block of the two nodes' four
/// words; under BLAKE2b one compression ([`crate::b2::pair`]).
pub fn hash_pair<B: KcBuild>(b: &mut B, left: &B::Digest, right: &B::Digest) -> B::Digest {
    match B::HASH {
        NodeHash::Blake3 => {
            let (l, r) = (words::<B>(left), words::<B>(right));
            let out = b3::hash_pair(b, [l[0], l[1]], [r[0], r[1]], 64);
            b.digest_of(&out)
        }
        NodeHash::Blake2b(outlen) => {
            let (l, r): (Vec<B::Cell>, Vec<B::Cell>) =
                (words::<B>(left).to_vec(), words::<B>(right).to_vec());
            crate::b2::pair(b, outlen, &l, &r)
        }
    }
}

/// A Merkle leaf over `values`' canonical big-endian bytes, eight felts a block.
pub fn leaf_hash<B: KcBuild>(b: &mut B, values: &[B::Felt]) -> B::Digest {
    assert!(!values.is_empty(), "a leaf covers at least one column");
    match B::HASH {
        NodeHash::Blake3 => {
            let d = b3::felt_chain(b, Cv::Iv, 0, values, 8 * values.len());
            b.digest_of(&d)
        }
        NodeHash::Blake2b(outlen) => {
            let o = crate::b2::felts(b, outlen, None, values);
            crate::b2::node(b, outlen, &o)
        }
    }
}

/// A block's leaf: its base felts, or each extension value's `ext_degree` coordinates.
pub fn emit_block_leaf<B: KcBuild>(
    b: &mut B,
    values: BlockValues<'_, B>,
    ext_degree: usize,
) -> B::Digest {
    b.enter("emit_block_leaf");
    let d = match values {
        BlockValues::Base(felts) => leaf_hash(b, felts),
        BlockValues::Ext(cells) => {
            let mut felts = Vec::with_capacity(ext_degree * cells.len());
            for value in cells {
                let cell = b.ext_cell(*value);
                let lanes = b.unpack(cell);
                felts.extend_from_slice(&lanes[..ext_degree]);
            }
            leaf_hash(b, &felts)
        }
    };
    b.leave("emit_block_leaf");
    d
}

/// A joint round 0's leaf: the prefix's chaining value, then the blocks end to end.
pub fn emit_joint_block_leaf<B: KcBuild>(
    b: &mut B,
    values: BlockValues<'_, B>,
    joint: &JointLeaf,
) -> B::Digest {
    b.enter("emit_joint_block_leaf");
    let BlockValues::Base(felts) = values else {
        panic!("a BLAKE3 joint leaf hashes its round-0 base values one a word");
    };
    b.enter("emit_blake3_joint_leaf");
    let blocks = joint.blocks;
    assert!(
        blocks >= 1 && !felts.is_empty() && felts.len().is_multiple_of(blocks),
        "a joint leaf is {blocks} equal blocks, not {} values",
        felts.len()
    );
    assert_eq!(
        felts.len() / blocks,
        joint.per_block,
        "the prefix names the leaf's block width"
    );
    let d = match B::HASH {
        NodeHash::Blake3 => {
            let d = b3::felts_resumed(b, &joint.midstate, 1, felts);
            b.digest_of(&d)
        }
        NodeHash::Blake2b(outlen) => {
            let prefix = match &joint.prefix {
                Some(p) => p,
                None => panic!("a BLAKE2b joint leaf names its prefix block"),
            };
            let words = crate::b2::prefix_words(b, prefix);
            let o = crate::b2::felts(b, outlen, Some(words), felts);
            crate::b2::node(b, outlen, &o)
        }
    };
    b.leave("emit_blake3_joint_leaf");
    b.leave("emit_joint_block_leaf");
    d
}

/// Walk an authentication path, `bits` low first: per level every word selected on the bit
/// (`0`: the current node is the left child), then the parent hash.
pub fn merkle_walk<B: KcBuild>(
    b: &mut B,
    leaf: B::Digest,
    bits: &[B::Bit],
    siblings: &[B::Digest],
) -> B::Digest {
    b.enter("merkle_walk");
    assert_eq!(bits.len(), siblings.len(), "one sibling per level");
    let mut current = leaf;
    for (bit, sibling) in bits.iter().zip(siblings) {
        let c = words::<B>(&current).to_vec();
        let s = words::<B>(sibling).to_vec();
        let mut l = Vec::with_capacity(c.len());
        let mut r = Vec::with_capacity(c.len());
        for (x, y) in c.iter().zip(&s) {
            let [lw, rw] = b.select(*bit, *x, *y);
            l.push(lw);
            r.push(rw);
        }
        let left = b.digest_of(&l);
        let right = b.digest_of(&r);
        current = hash_pair(b, &left, &right);
    }
    b.leave("merkle_walk");
    current
}

/// A whole tree's root over a power-of-two count of leaves.
pub fn merkle_tree_root<B: KcBuild>(b: &mut B, leaves: &[B::Digest]) -> B::Digest {
    b.enter("merkle_tree_root");
    assert!(!leaves.is_empty(), "a tree has at least one leaf");
    assert!(
        leaves.len().is_power_of_two(),
        "leaf counts are shape and must be a power of two"
    );
    let mut level: Vec<B::Digest> = leaves.to_vec();
    while level.len() > 1 {
        level = level
            .chunks_exact(2)
            .map(|pair| hash_pair(b, &pair[0], &pair[1]))
            .collect();
    }
    b.leave("merkle_tree_root");
    level[0]
}

/// A word equals four lanes, lane by lane.
pub fn assert_word_eq_lanes<B: KcBuild>(b: &mut B, x: B::Cell, y: &[B::Felt; 4]) {
    let xl = b.unpack(x);
    for (x, y) in xl.iter().zip(y) {
        b.assert_eq(*x, *y);
    }
}

/// Two words are equal, lane by lane (the second unpacked first).
pub fn assert_word_eq<B: KcBuild>(b: &mut B, x: B::Cell, y: B::Cell) {
    let yl = b.unpack(y);
    assert_word_eq_lanes(b, x, &yl);
}

/// A node equals a root's lanes, word by word.
pub fn assert_digest_eq_lanes<B: KcBuild>(b: &mut B, d: &B::Digest, lanes: &RootLanes<B::Felt>) {
    let w = words::<B>(d).to_vec();
    assert_eq!(w.len(), lanes.len(), "a node and its root are one width");
    for (cell, word) in w.iter().zip(lanes) {
        assert_word_eq_lanes(b, *cell, word);
    }
}

/// An opening checked against its tree's root lanes: the leaf, the walk, the comparison.
pub fn emit_verify_opening_at<B: KcBuild>(
    b: &mut B,
    values: BlockValues<'_, B>,
    index_bits: &[B::Bit],
    siblings: &[B::Digest],
    root: &RootLanes<B::Felt>,
    ext_degree: usize,
) {
    b.enter("emit_verify_opening_at");
    assert_eq!(
        index_bits.len(),
        siblings.len(),
        "the path's siblings for every level of the tree"
    );
    let leaf = emit_block_leaf(b, values, ext_degree);
    let walked = merkle_walk(b, leaf, index_bits, siblings);
    assert_digest_eq_lanes(b, &walked, root);
    b.leave("emit_verify_opening_at");
}

/// How an authenticated cap's openings are checked (the deriver's choice, resolved by the caller
/// from the builder's settings).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CapMode {
    /// A balanced select tree over both words of each node.
    Plain,
    /// The same tree over packed nodes ([`pack_digest`]).
    Packed,
    /// An indexed read of a table of the packed nodes.
    Indexed,
}

/// One tree's authenticated Merkle cap: built only against the tree's root.
pub struct CapCells<B: KcBuild> {
    cap: Vec<B::Digest>,
    height: usize,
    packed: Option<Vec<B::Cell>>,
    table: Option<B::CapTable>,
}

impl<B: KcBuild> CapCells<B> {
    /// Bind the `2^c` cap nodes (`c ≥ 1`) to the root: the cap hashed to its root and compared
    /// with the root's lanes; then the nodes packed (and tabled) as `mode` checks them.
    pub fn authenticate(
        b: &mut B,
        cap: &[B::Digest],
        root_lanes: &RootLanes<B::Felt>,
        mode: CapMode,
    ) -> Self {
        let height = cap.len().trailing_zeros() as usize;
        assert!(
            height >= 1 && cap.len() >= 2 && cap.len().is_power_of_two(),
            "a cap is 2^k digests at height c >= 1, got {} at height {height}",
            cap.len()
        );
        let root = merkle_tree_root(b, cap);
        assert_digest_eq_lanes(b, &root, root_lanes);
        let packed: Option<Vec<B::Cell>> = (mode != CapMode::Plain).then(|| {
            cap.iter()
                .map(|node| pack_digest(b, node.as_ref()))
                .collect()
        });
        let table = match (&packed, mode) {
            (Some(words), CapMode::Indexed) => Some(b.cap_table(words)),
            _ => None,
        };
        Self {
            cap: cap.to_vec(),
            height,
            packed,
            table,
        }
    }

    /// The cap height `c`.
    pub fn height(&self) -> usize {
        self.height
    }

    /// Walk the low index bits to the cap; the node at the high bits must equal the walked one.
    pub fn verify_path(
        &self,
        b: &mut B,
        leaf: B::Digest,
        index_bits: &[B::Bit],
        siblings: &[B::Digest],
    ) {
        assert!(
            index_bits.len() >= self.height,
            "the index covers the cap: {} bits under a {}-bit mux",
            index_bits.len(),
            self.height
        );
        let walked = index_bits.len() - self.height;
        assert_eq!(
            siblings.len(),
            walked,
            "a path to the cap: its hints for every level below it"
        );
        let (walk_bits, top_bits) = index_bits.split_at(walked);
        let walked = merkle_walk(b, leaf, walk_bits, siblings);
        self.verify_walked(b, walked, top_bits);
    }

    /// The node at the top bits (low first) against a digest walked to the cap's level.
    fn verify_walked(&self, b: &mut B, walked: B::Digest, top_bits: &[B::Bit]) {
        if let Some(table) = self.table {
            let node = b.cap_read(table, top_bits);
            let walked = pack_digest(b, walked.as_ref());
            assert_word_eq(b, walked, node);
            return;
        }
        if let Some(packed) = &self.packed {
            // The mux rows come before the walked node's pack.
            let node = select_words(b, packed, top_bits);
            let walked = pack_digest(b, walked.as_ref());
            assert_word_eq(b, walked, node);
            return;
        }
        let node = self.select(b, top_bits);
        let (x, y) = (words::<B>(&walked).to_vec(), words::<B>(&node).to_vec());
        for (x, y) in x.iter().zip(&y) {
            assert_word_eq(b, *x, *y);
        }
    }

    /// The node at the top bits, low first: a balanced mux over every word, pairs `(2t, 2t + 1)`.
    fn select(&self, b: &mut B, top_bits: &[B::Bit]) -> B::Digest {
        assert_eq!(top_bits.len(), self.height, "one mux level per index bit");
        let mut level: Vec<B::Digest> = self.cap.clone();
        for bit in top_bits {
            level = level
                .chunks_exact(2)
                .map(|pair| {
                    let (l, r) = (words::<B>(&pair[0]).to_vec(), words::<B>(&pair[1]).to_vec());
                    let w: Vec<B::Cell> = l
                        .iter()
                        .zip(&r)
                        .map(|(x, y)| b.select(*bit, *x, *y)[0])
                        .collect();
                    b.digest_of(&w)
                })
                .collect();
        }
        level[0]
    }
}

/// The packed mux: `words[index]` from the top bits, low first.
fn select_words<B: KcBuild>(b: &mut B, words: &[B::Cell], top_bits: &[B::Bit]) -> B::Cell {
    let mut level: Vec<B::Cell> = words.to_vec();
    for bit in top_bits {
        level = level
            .chunks_exact(2)
            .map(|pair| b.select(*bit, pair[0], pair[1])[0])
            .collect();
    }
    level[0]
}

/// How one tree's openings are authenticated: against its root lanes, or its cap.
pub enum TreeAuth<B: KcBuild> {
    Root(RootLanes<B::Felt>),
    Cap(CapCells<B>),
}

impl<B: KcBuild> TreeAuth<B> {
    /// The wires an opening reads from this authentication, as a piece's ports: a root's lanes;
    /// a cap's table, else its packed words, else its nodes (with the variant and the height as
    /// structure words).
    pub fn put_ports(&self, w: &mut crate::piece::Wires<B>) {
        match self {
            TreeAuth::Root(lanes) => {
                w.tag(0);
                for word in lanes {
                    w.felt_run(word);
                }
            }
            TreeAuth::Cap(cap) => {
                w.tag(1);
                w.tag(cap.height as u64);
                match (&cap.table, &cap.packed) {
                    (Some(t), _) => {
                        w.tag(2);
                        w.cap(*t);
                    }
                    (None, Some(packed)) => {
                        w.tag(1);
                        w.cell_run(packed);
                    }
                    (None, None) => {
                        w.tag(0);
                        w.digest_run(&cap.cap);
                    }
                }
            }
        }
    }

    /// The cap height the openings are cut to (0 for a root).
    pub fn cap_height(&self) -> usize {
        match self {
            TreeAuth::Root(_) => 0,
            TreeAuth::Cap(cap) => cap.height(),
        }
    }

    /// One opening: its leaf, walked to the root (and compared) or to the cap.
    pub fn verify_opening(
        &self,
        b: &mut B,
        values: BlockValues<'_, B>,
        index_bits: &[B::Bit],
        siblings: Siblings<'_, B>,
        ext_degree: usize,
    ) {
        let Siblings::Child(siblings) = siblings;
        match self {
            TreeAuth::Root(root) => {
                emit_verify_opening_at(b, values, index_bits, siblings, root, ext_degree)
            }
            TreeAuth::Cap(cap) => {
                let leaf = emit_block_leaf(b, values, ext_degree);
                cap.verify_path(b, leaf, index_bits, siblings)
            }
        }
    }

    /// A joint round 0's opening: the joint leaf, then the same authentication.
    pub fn verify_joint_opening(
        &self,
        b: &mut B,
        values: BlockValues<'_, B>,
        joint: &JointLeaf,
        index_bits: &[B::Bit],
        siblings: Siblings<'_, B>,
    ) {
        let Siblings::Child(siblings) = siblings;
        let leaf = emit_joint_block_leaf(b, values, joint);
        match self {
            TreeAuth::Root(root) => {
                assert_eq!(
                    index_bits.len(),
                    siblings.len(),
                    "the path's siblings for every level of the tree"
                );
                let walked = merkle_walk(b, leaf, index_bits, siblings);
                assert_digest_eq_lanes(b, &walked, root);
            }
            TreeAuth::Cap(cap) => cap.verify_path(b, leaf, index_bits, siblings),
        }
    }
}
