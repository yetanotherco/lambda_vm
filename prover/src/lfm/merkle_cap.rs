//! Shared Merkle cap authentication for WHIR and STARK. [`CapCells::authenticate`] binds the hinted
//! cap nodes to the tree root. [`CapCells::verify_path`] walks the low bits of the supplied leaf
//! index, uses the remaining bits to select from those same nodes and checks equality.
//!
//! Height `c` means `2^c` nodes and `c` mux bits.
//!
//! Pass the transcript's full leaf-index bits, or the relevant suffix for a grouped FRI layer. A
//! hint here could select a leaf independently of the transcript.

use super::builder::{Bit, Cell, Felt, LfmBuilder};
use super::edsl::{self, WrapDigest};
use super::instr::ArenaId;
use stark::config::Commitment;

/// Nodes in the height-`c` cap of a binary tree over `2^depth` leaves:
/// `2^c` (`crypto`'s `cap_len`, the host's own count); `1` (the root) at
/// `c = 0`.
pub fn cap_nodes(depth: usize, c: usize) -> usize {
    crypto::merkle_tree::cap::cap_len(depth, c)
        .unwrap_or_else(|| panic!("a height-{c} cap over depth {depth}"))
}

/// Index bits the cap's mux reads: `log2(cap_nodes)` (`c`, none uncapped).
pub fn mux_bits(depth: usize, c: usize) -> usize {
    cap_nodes(depth, c).trailing_zeros() as usize
}

/// Sibling digests one opening's path to the cap carries: one per walked
/// level (`D − c`).
pub fn path_hints(depth: usize, c: usize) -> usize {
    depth - mux_bits(depth, c)
}

/// Node hashes one opening's walk to the cap costs: one per walked level.
pub fn path_permutations(depth: usize, c: usize) -> usize {
    depth - mux_bits(depth, c)
}

/// Node hashes a cap of `nodes` costs up to its root: `nodes − 1`.
pub fn cap_root_permutations(nodes: usize) -> usize {
    nodes - 1
}

/// How a BLAKE3 opening is checked against its tree's cap: [`CapMux::Packed`]
/// unless a deriver names another (`LfmBuilder::with_cap_mux`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CapMux {
    /// A balanced `Select` tree over both digest words: `2·(2^c − 1)` rows an
    /// opening. The rollback.
    Plain,
    /// The same tree over PACKED digests ([`pack_digest`]): one word a node,
    /// `2^c − 1` rows an opening. The default.
    Packed,
    /// An indexed read of a lookup table of the packed nodes
    /// (`LfmBuilder::cap_table` / `cap_read`): one `LEAN_CAP_READ` row and
    /// `c − 1` index `mul_add`s an opening, one `LEAN_CAP` row a node a tree.
    /// Lean BLAKE3 programs only (the tables are lean tables); any other
    /// program takes [`CapMux::Packed`].
    Indexed,
}

#[cfg(test)]
thread_local! {
    /// Test only: on this thread, the cap check takes this mode whatever the
    /// deriver named.
    pub(crate) static CAP_MUX_OVERRIDE: std::cell::Cell<Option<CapMux>> = const { std::cell::Cell::new(None) };
}

/// The mode a cap authenticated on `b` checks its openings in: the one `b`'s
/// deriver named (`LfmBuilder::with_cap_mux`), else [`CapMux::Packed`], and [`CapMux::Packed`] in place of [`CapMux::Indexed`] in a program that is not lean.
///
/// A 40-byte node (BLAKE2b-320) always takes [`CapMux::Plain`]: packing a lane pair as
/// `lo + 2^32·hi` lets two different `u64`s that agree mod `p` compare equal, and the 160-bit
/// build compares every `u32` lane exactly. Per opening that is `2^c − 2` rows more than the
/// packed check (`3·(2^c − 1)` selects and three word compares against `2·(2^c − 1)` selects, a
/// seven-row pack of the walked node and two word compares); per tree it saves the `7·2^c` rows
/// that packed the cap's nodes.
pub(crate) fn mode(b: &LfmBuilder) -> CapMux {
    let named = || b.cap_mux().unwrap_or(CapMux::Packed);
    #[cfg(test)]
    let chosen = CAP_MUX_OVERRIDE
        .with(std::cell::Cell::get)
        .unwrap_or_else(named);
    #[cfg(not(test))]
    let chosen = named();
    match chosen {
        _ if edsl::NODE_WORDS == 3 => CapMux::Plain,
        CapMux::Indexed if !b.b3_lean() => CapMux::Packed,
        other => other,
    }
}

/// Pack each pair of byte-hash `u32` lanes as `lo + 2^32·hi` in Goldilocks for the cap comparison.
/// The hash chip supplies the lane bounds. A packed felt has at most two integer encodings because
/// the two underlying integers differ by `p`. One cap node can therefore match at most sixteen
/// digests; the Merkle walk and its index still use unpacked values.
pub fn pack_digest(b: &mut LfmBuilder, d: WrapDigest) -> Cell {
    kc_body::cap::pack_digest(b, &d)
}

/// One tree's authenticated Merkle cap.
pub struct CapCells {
    cap: Vec<WrapDigest>,
    /// The cap height.
    height: usize,
    /// Index bits the mux reads, `log2(cap.len())`.
    mux_bits: usize,
    /// The cap's nodes packed ([`pack_digest`]) when this cap's check is
    /// packed or indexed ([`mode`]): one word a node, the same nodes the root
    /// check read.
    /// Never set for a 40-byte node: [`mode`] takes [`CapMux::Plain`] there.
    packed: Option<Vec<Cell>>,
    /// The lookup table of those packed nodes under [`CapMux::Indexed`].
    table: Option<super::builder::CapHandle>,
    /// D-160-FV-LEVERS piece 2: one lookup table per word position of a three-word (40-byte) node,
    /// each over that word of every node this cap holds ([`Self::with_word_tables`]).
    word_tables: Option<Vec<super::builder::CapHandle>>,
}

impl CapCells {
    /// Bind the `2^c` cap nodes to the root, with `c ≥ 1`. Uncapped openings compare
    /// directly to the root.
    pub fn authenticate(b: &mut LfmBuilder, cap: &[WrapDigest], root_lanes: &[[Felt; 4]]) -> Self {
        let height = cap.len().trailing_zeros() as usize;
        Self::authenticate_at(b, cap, height, root_lanes)
    }

    /// [`Self::authenticate`] for a cap that names its height: `2^height`
    /// digests ([`cap_nodes`]).
    pub fn authenticate_at(
        b: &mut LfmBuilder,
        cap: &[WrapDigest],
        height: usize,
        root_lanes: &[[Felt; 4]],
    ) -> Self {
        Self::authenticate_at_live(b, cap, height, root_lanes, None)
    }

    /// [`Self::authenticate_at`] under a liveness bit (route 2's inert-capable body): where it is
    /// zero the root check compares the root lanes with themselves (no failure predicate). The
    /// nodes, their packing and table are built either way.
    pub(crate) fn authenticate_at_live(
        b: &mut LfmBuilder,
        cap: &[WrapDigest],
        height: usize,
        root_lanes: &[[Felt; 4]],
        live: Option<Bit>,
    ) -> Self {
        assert!(
            height >= 1 && cap.len() >= 2 && cap.len().is_power_of_two(),
            "a cap is 2^k digests at height c >= 1, got {} at height {height}",
            cap.len()
        );
        let mux_bits = cap.len().trailing_zeros() as usize;
        assert_eq!(
            mux_bits,
            height,
            "{} cap nodes are not a height-{height} cap",
            cap.len()
        );
        let root = edsl::wrap_merkle_tree_root(b, cap);
        match live {
            None => edsl::assert_digest_eq_lanes(b, root, root_lanes),
            Some(bit) => {
                // Inert: each root lane compared with itself.
                for (cell, want) in root.iter().zip(root_lanes) {
                    let got = b.unpack(*cell);
                    for i in 0..4 {
                        let (x, _) = b.select(bit, want[i].as_cell(), got[i].as_cell());
                        b.assert_eq(Felt(x.addr()), want[i]);
                    }
                }
            }
        }
        let mode = mode(b);
        let packed: Option<Vec<Cell>> =
            (mode != CapMux::Plain).then(|| cap.iter().map(|node| pack_digest(b, *node)).collect());
        // The table holds the packed cells of the nodes the root check just
        // hashed, so every word it offers is an authenticated node.
        let table = match (&packed, mode) {
            (Some(words), CapMux::Indexed) => Some(b.cap_table(words)),
            _ => None,
        };
        Self {
            cap: cap.to_vec(),
            height,
            mux_bits,
            packed,
            table,
            word_tables: None,
        }
    }

    /// D-160-FV-LEVERS piece 2: read the node of an opening by its index from one lookup table a
    /// word position, in place of the Plain mux (`3·(2^c − 1)` selects an opening at 40 bytes):
    /// one index (`c − 1` `mul_add`s) and three `LEAN_CAP_READ` rows an opening, `2^c` `LEAN_CAP`
    /// rows a table. Each table is built from this cap's own node cells (the cells the root check
    /// hashed, or the selection of two authenticated caps), so every word it offers is a word of
    /// an authenticated node; [`Self::verify_walked`] compares all four lanes of each of the three
    /// words read (the tail word's two padding lanes too) with the walked node. A no-op unless the
    /// node is three words, the program is lean and the cap is checked Plain.
    #[cfg(test)]
    pub(crate) fn with_word_tables(mut self, b: &mut LfmBuilder) -> Self {
        if edsl::NODE_WORDS == 3 && b.b3_lean() && self.packed.is_none() && self.table.is_none() {
            let tables = (0..edsl::NODE_WORDS)
                .map(|w| {
                    let words: Vec<Cell> = self.cap.iter().map(|node| node[w]).collect();
                    b.cap_table(&words)
                })
                .collect();
            self.word_tables = Some(tables);
        }
        self
    }

    /// Route 2 (D-ROUTE2-OPENINGS, the shared final body): `live`'s cap where `bit` is one,
    /// `fallback`'s where it is zero, each node, packed word and (indexed) table entry selected
    /// from the two authenticated caps (each bound to its root by its own builder), so every word
    /// the result offers is an authenticated node of the selected tree. Same height and lowering.
    #[cfg(test)]
    pub(crate) fn select_live(
        b: &mut LfmBuilder,
        bit: Bit,
        live: &CapCells,
        fallback: &CapCells,
    ) -> Self {
        assert_eq!(live.height, fallback.height, "two caps of one height");
        assert_eq!(live.cap.len(), fallback.cap.len(), "two caps of one width");
        let cap: Vec<WrapDigest> = live
            .cap
            .iter()
            .zip(&fallback.cap)
            .map(|(l, f)| {
                // Every word of the node (three under `blake2b-320`), in order.
                let cells: Vec<Cell> = f
                    .iter()
                    .zip(l.iter())
                    .map(|(&x, &y)| b.select(bit, x, y).0)
                    .collect();
                WrapDigest::from_cells(&cells)
            })
            .collect();
        let packed = match (&live.packed, &fallback.packed) {
            (Some(l), Some(f)) => Some(
                l.iter()
                    .zip(f)
                    .map(|(&x, &y)| b.select(bit, y, x).0)
                    .collect::<Vec<Cell>>(),
            ),
            (None, None) => None,
            _ => panic!("two caps of one lowering"),
        };
        let table = match (&packed, live.table.is_some()) {
            (Some(words), true) => Some(b.cap_table(words)),
            _ => None,
        };
        Self {
            cap,
            height: live.height,
            mux_bits: live.mux_bits,
            packed,
            table,
            word_tables: None,
        }
    }

    /// The cap height `c`, in the tree's own levels.
    pub fn height(&self) -> usize {
        self.height
    }

    /// Index bits the cap node's mux reads: an opening walks the others.
    pub fn mux_bits(&self) -> usize {
        self.mux_bits
    }

    /// When the cap is the leaf level, check each leaf directly against its cap node. The program
    /// fixes the node positions.
    pub fn verify_every_leaf(&self, b: &mut LfmBuilder, leaves: &[WrapDigest]) {
        assert_eq!(
            leaves.len(),
            self.cap.len(),
            "one digest a leaf of a tree lying wholly in its cap"
        );
        for (leaf, node) in leaves.iter().zip(&self.cap) {
            for (x, y) in leaf.iter().zip(node.iter()) {
                edsl::assert_word_eq(b, *x, *y);
            }
        }
    }

    /// Authenticate from the leaf to the cap with the low index bits. Mux over the authenticated
    /// cap using the high bits and assert equality to the walked digest.
    pub fn verify_path(
        &self,
        b: &mut LfmBuilder,
        leaf: WrapDigest,
        index_bits: &[Bit],
        siblings: &[WrapDigest],
    ) {
        assert!(
            index_bits.len() >= self.mux_bits,
            "the index covers the cap: {} bits under a {}-bit mux",
            index_bits.len(),
            self.mux_bits
        );
        let walked = index_bits.len() - self.mux_bits;
        assert_eq!(
            siblings.len(),
            walked,
            "a path to the cap: its hints for every level below it"
        );
        let (walk_bits, top_bits) = index_bits.split_at(walked);
        let walked = edsl::wrap_merkle_walk(b, leaf, walk_bits, siblings);
        self.verify_walked(b, walked, top_bits);
    }

    /// The cap half of [`Self::verify_path`]: the node at the index's top bits (low first, the
    /// cap's own mux) against a digest already walked to the cap's level.
    pub(crate) fn verify_walked(&self, b: &mut LfmBuilder, walked: WrapDigest, top_bits: &[Bit]) {
        if let Some(tables) = &self.word_tables {
            // One index from the top bits (low first, the mux's order), each word read from its
            // table and compared lane by lane with the walked node's.
            assert_eq!(top_bits.len(), self.mux_bits, "one index bit a cap level");
            assert_eq!(
                walked.len(),
                tables.len(),
                "a walked node of the cap's width"
            );
            let index = match top_bits.split_last() {
                None => b.felt_const(crate::tables::types::FE::from(0u64)),
                Some((top, rest)) => {
                    let two = b.felt_const(crate::tables::types::FE::from(2u64));
                    rest.iter()
                        .rev()
                        .fold(top.as_felt(), |acc, bit| b.mul_add(acc, two, bit.as_felt()))
                }
            };
            for (x, &table) in walked.iter().zip(tables) {
                let node = b.cap_read_at(table, index);
                edsl::assert_word_eq(b, *x, node);
            }
            return;
        }
        if let Some(table) = self.table {
            // The walked digest against the packed node read at the index.
            let node = b.cap_read(table, top_bits);
            let walked = pack_digest(b, walked);
            edsl::assert_word_eq(b, walked, node);
            return;
        }
        if let Some(packed) = &self.packed {
            // The walked digest against the packed node: one word muxed. The mux rows come
            // before the walked node's pack; the default programs' pinned bytes hold that order.
            let node = Self::select_words(b, packed.clone(), top_bits);
            let walked = pack_digest(b, walked);
            edsl::assert_word_eq(b, walked, node);
            return;
        }
        let node = self.select(b, top_bits);
        for (x, y) in walked.iter().zip(node.iter()) {
            edsl::assert_word_eq(b, *x, *y);
        }
    }

    /// [`Self::verify_walked`] at a cap index the caller COMPUTED (a base felt below `2^c`, e.g.
    /// a window of a query's bits selected by a data depth). Indexed: one `cap_read_at`; packed:
    /// the index's low `c` bits (one `BitDec`) into the same mux. With `gate`, a gate of zero
    /// compares the node with itself (an inert site: no failure predicate). Plain (a 40-byte node):
    /// the gate selects lane by lane, so a live site compares every `u32` lane exactly, the tail
    /// word's two padding lanes too (canonical zero), and an inert one compares the node with
    /// itself.
    #[cfg(test)]
    pub(crate) fn verify_walked_at(
        &self,
        b: &mut LfmBuilder,
        walked: WrapDigest,
        index: Felt,
        gate: Option<Bit>,
    ) {
        let node = if let Some(table) = self.table {
            b.cap_read_at(table, index)
        } else if let Some(packed) = &self.packed {
            let bits = b.bit_dec(index, self.mux_bits);
            Self::select_words(b, packed.clone(), &bits)
        } else {
            let bits = b.bit_dec(index, self.mux_bits);
            let node = self.select(b, &bits);
            assert_eq!(walked.len(), node.len(), "a walked node of the cap's width");
            match gate {
                None => {
                    for (x, y) in walked.iter().zip(node.iter()) {
                        edsl::assert_word_eq(b, *x, *y);
                    }
                }
                Some(g) => {
                    // Lane-exact: `g ? walked : node` against `node`, every lane of every word.
                    for (x, y) in walked.iter().zip(node.iter()) {
                        let got = b.unpack(*x);
                        let want = b.unpack(*y);
                        for (gl, wl) in got.iter().zip(&want) {
                            let (c, _) = b.select(g, wl.as_cell(), gl.as_cell());
                            b.assert_eq(Felt(c.addr()), *wl);
                        }
                    }
                }
            }
            return;
        };
        let walked = pack_digest(b, walked);
        let compared = match gate {
            Some(g) => b.select(g, node, walked).0,
            None => walked,
        };
        edsl::assert_word_eq(b, compared, node);
    }

    /// The packed mux: `words[index]` from the top bits, low first, one
    /// `Select` row a pair a level (`words.len() − 1` in all).
    fn select_words(b: &mut LfmBuilder, words: Vec<Cell>, top_bits: &[Bit]) -> Cell {
        let mut level = words;
        for bit in top_bits {
            level = level
                .chunks_exact(2)
                .map(|pair| b.select(*bit, pair[0], pair[1]).0)
                .collect();
        }
        level[0]
    }

    /// `cap[index >> (depth − mux_bits)]` from the index's top bits, LOW
    /// first: a balanced mux, `cap.len() − 1` `Select` rows a digest cell.
    /// Pairs are `(2t, 2t + 1)` because the bits arrive low first: pairing
    /// `(t, t + half)` would read the index backwards.
    fn select(&self, b: &mut LfmBuilder, top_bits: &[Bit]) -> WrapDigest {
        assert_eq!(top_bits.len(), self.mux_bits, "one mux level per index bit");
        let mut level: Vec<WrapDigest> = self.cap.clone();
        for bit in top_bits {
            level = level
                .chunks_exact(2)
                .map(|pair| {
                    let cells: Vec<_> = pair[0]
                        .iter()
                        .zip(pair[1].iter())
                        .map(|(l, r)| b.select(*bit, *l, *r).0)
                        .collect();
                    WrapDigest::from_cells(&cells)
                })
                .collect();
        }
        level[0]
    }
}

/// Hint the height-`c` cap of a tree over `2^depth` leaves — [`cap_nodes`]
/// digests, [`edsl::digest_words`] words each — out of
/// `arena` from word `base`, and authenticate it against `root_lanes`.
/// Returns the cells and the next free word.
pub fn hint_and_authenticate(
    b: &mut LfmBuilder,
    arena: ArenaId,
    base: u32,
    c: usize,
    depth: usize,
    root_lanes: &[[Felt; 4]],
) -> (CapCells, u32) {
    let dw = edsl::digest_words(b);
    let nodes = cap_nodes(depth, c);
    let mut cursor = base;
    let cap: Vec<WrapDigest> = (0..nodes)
        .map(|_| {
            let d = edsl::hint_digest(b, arena, cursor);
            cursor += dw;
            d
        })
        .collect();
    (CapCells::authenticate_at(b, &cap, c, root_lanes), cursor)
}

/// One opening's path, cut to the cap, in the arena's order, and the cap
/// itself when this is the tree's owner path (its first opening in proof
/// order, of a capped tree): the first `D − c` siblings as the proof carries
/// them.
pub fn child_path_to_cap(
    path: &[Commitment],
    depth: usize,
    c: usize,
    owner: bool,
) -> Result<(Vec<Commitment>, Option<Vec<Commitment>>), String> {
    if c == 0 || !owner {
        let kept = depth - c;
        if path.len() != kept {
            return Err(format!(
                "a path to the cap: {} nodes, the shape takes {kept}",
                path.len()
            ));
        }
        return Ok((path.to_vec(), None));
    }
    let (siblings, cap) = crypto::merkle_tree::cap::split_owner_path(path, depth, c)
        .ok_or("the owner path is the path to the cap, then the cap")?;
    Ok((siblings.to_vec(), Some(cap.to_vec())))
}

/// The pre-port emitter, kept as the stage-2 test oracle.
#[cfg(test)]
fn legacy_pack_digest(b: &mut LfmBuilder, d: WrapDigest) -> Cell {
    assert_eq!(d.len(), 2, "a BLAKE3 digest is two words");
    let two32 = b.felt_const(crate::tables::types::FE::from(1u64 << 32));
    let w0 = b.unpack(d[0]);
    let w1 = b.unpack(d[1]);
    let lanes = [w0[0], w0[1], w0[2], w0[3], w1[0], w1[1], w1[2], w1[3]];
    let felts: [Felt; 4] =
        core::array::from_fn(|i| b.mul_add(lanes[2 * i + 1], two32, lanes[2 * i]));
    b.pack_word(felts)
}

#[cfg(test)]
mod kc_port_tests {
    use super::*;

    /// The ported packing is the pre-port one instruction for instruction.
    #[test]
    fn ported_pack_digest_matches_the_legacy_one() {
        let run = |legacy: bool| {
            let mut b = LfmBuilder::new();
            let d = WrapDigest::from_pair(
                b.digest_lit([crate::tables::types::FE::from(3u64); 4])
                    .as_cell(),
                b.digest_lit([crate::tables::types::FE::from(5u64); 4])
                    .as_cell(),
            );
            for _ in 0..2 {
                let _ = if legacy {
                    legacy_pack_digest(&mut b, d)
                } else {
                    pack_digest(&mut b, d)
                };
            }
            format!("{:?}", b.instrs())
        };
        assert_eq!(run(true), run(false));
    }
}
