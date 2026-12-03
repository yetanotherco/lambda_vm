//! Authenticate each group's opening and fold DEEP from the same cells. A second arena for DEEP
//! would let the proof fold values the Merkle walk never checked.
//!
//! A row-pair opening groups values by matrix for hashing and by point for DEEP:
//!
//! ```text
//!   leaf(main) = keccak( main[υ] ‖ main[−υ] )
//! ```
//!
//! ```text
//!   DEEP(υ) folds  precomputed[υ] ‖ main[υ] ‖ aux[υ]
//! ```
//!
//! Use one vector per matrix in leaf order. DEEP reads column `c` from offset `c` or
//! `num_columns + c` for the symmetric row.
//!
//! Derive `υ = offset · g^{br(2·iota)}` from the bits used by the walks. The symmetric point is
//! `−υ` since bit reversal shifts the paired position by half the LDE order. An independently
//! hinted point could evaluate DEEP at a different leaf.
//!
//! With [`SubProofShape::layout`] set to `LeafLayout::Row`, use the full LDE index and derive just
//! `x_r` with [`emit_point_from_row_bits`]. FRI's input slot must equal `DEEP(x_r)`.

use math::field::traits::IsFFTField;

use crate::tables::types::{FE, GoldilocksField};

use stark::leaf_layout::LeafLayout;

use super::builder::{Bit, Cell, Ext, Felt, LfmBuilder};
use super::deep::{DeepInvariants, DeepOpening, DeepShape, emit_deep_point};
use super::edsl::{self, WrapDigest};
use super::merkle_cap::CapCells;

/// Rows a Merkle leaf covers at today's layout — `crypto/stark`'s
/// `ROWS_PER_LEAF`, mirrored here because it fixes program shape: a leaf holds
/// a row PAIR, which is why one path authenticates both of a query's two
/// points. One-row leaves (S2) are [`SubProofShape::layout`]'s other value.
pub const ROWS_PER_LEAF: usize = 2;

/// A base element streams eight big-endian bytes. An extension element streams its three big-endian
/// coordinates in order, for 24 bytes. Using the wrong kind changes the leaf digest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GroupShape {
    /// Columns at ONE point. A leaf covers `ROWS_PER_LEAF · num_columns`.
    pub num_columns: usize,
    pub is_ext: bool,
}

impl GroupShape {
    /// Cells one query's opening of this group occupies under row-pair
    /// leaves — both points. [`Self::values_at`] is the layout-generic form.
    pub fn num_values(&self) -> usize {
        self.values_at(ROWS_PER_LEAF)
    }

    /// Cells one query's opening of this group occupies when a leaf holds
    /// `rows_per_leaf` rows: `2·num_columns` for row pairs, `num_columns`
    /// under one-row leaves (S2).
    pub fn values_at(&self, rows_per_leaf: usize) -> usize {
        rows_per_leaf * self.num_columns
    }

    /// Bytes the row-pair leaf hash covers.
    pub fn leaf_bytes(&self) -> usize {
        self.leaf_bytes_at(ROWS_PER_LEAF)
    }

    /// Bytes the leaf hash covers at `rows_per_leaf` rows per leaf.
    pub fn leaf_bytes_at(&self, rows_per_leaf: usize) -> usize {
        self.values_at(rows_per_leaf) * if self.is_ext { 24 } else { 8 }
    }
}

/// The committed-group list is program shape. The arena schema enforces the verifier's root/opening
/// presence rule for groups such as aux.
#[derive(Clone, Debug)]
pub struct SubProofShape {
    /// The DEEP fold's shape — column count, OOD grid, part count.
    pub deep: DeepShape,
    /// The TRACE matrices in DEEP column order: precomputed, then main, then
    /// aux. Absent groups are omitted, exactly as the proof omits them. Their
    /// widths must sum to `deep.num_total_cols`.
    pub trace_groups: Vec<GroupShape>,
    /// Merkle depth — `log2(lde_length) − 1` when a leaf is a row pair,
    /// `log2(lde_length)` under one-row leaves ([`Self::layout`]). All four
    /// trees commit over the same LDE domain at the same layout, so one depth
    /// serves them all and one index addresses them all.
    pub merkle_depth: usize,
    /// `log2` of the LDE domain — `log2_trace_length + log2(blowup)`.
    pub log2_lde_length: u32,
    /// The LDE coset offset, `ProofOptions::coset_offset`.
    pub coset_offset: FE,
    /// Verifier options fix the shared cap height. For a positive height, authenticate each cap
    /// once and stop each query walk at the cap.
    pub trace_cap: usize,
    /// The child's verifier configuration fixes the tree arity. Four-ary cap heights count whole
    /// four-ary levels, with three siblings per walked level.
    pub arity: usize,
    /// Resolve [`LeafLayout::Row`] from the AIR widths and trace length. It opens one row at the
    /// full LDE index and evaluates DEEP at `x_r`.
    pub layout: LeafLayout,
}

impl SubProofShape {
    /// Rows one leaf of every committed matrix holds (2, or 1 under S2).
    pub fn rows_per_leaf(&self) -> usize {
        self.layout.rows_per_leaf()
    }

    /// Cells one query's opening of `g` occupies at this shape's layout.
    pub fn group_values(&self, g: &GroupShape) -> usize {
        g.values_at(self.rows_per_leaf())
    }

    /// The composition-parts group. Its width is the part count and its
    /// elements are extension, both of which are already DEEP shape.
    pub fn parts_group(&self) -> GroupShape {
        GroupShape {
            num_columns: self.deep.num_composition_parts,
            is_ext: true,
        }
    }

    /// Every group a query authenticates: the trace matrices then the parts.
    pub fn groups(&self) -> Vec<GroupShape> {
        let mut all = self.trace_groups.clone();
        all.push(self.parts_group());
        all
    }

    /// Arena words one query's openings occupy — every group's values, plus
    /// the index and the sibling digests (`digest_words` per level per group).
    ///
    /// ★ `digest_words` is the DIGEST's width in arena words, and it is an
    /// argument rather than a read of the configuration: the machine side
    /// passes `edsl::digest_words(b)` — the BUILDER's width, the one every
    /// emitter advances its cursor by — and the host side passes
    /// `proof_arena::words_per_root()`, the width it serialises roots at. A
    /// shape that read the configuration here would agree with a builder at
    /// `WrapHash::production()` and disagree with any other, and the
    /// disagreement would surface as the emitter's own stride assertion.
    pub fn query_words(&self, digest_words: usize) -> usize {
        1 + self.opening_words(digest_words)
    }

    /// The assembled query arena carries the values and paths only. The transcript supplies the
    /// index bits, so an arena index would introduce a second claim.
    pub fn opening_words(&self, digest_words: usize) -> usize {
        let values: usize = self.groups().iter().map(|g| self.group_values(g)).sum();
        let siblings = digest_words * self.path_len() * self.groups().len();
        values + siblings
    }

    /// Sibling digests one query's path carries per group: the tree's depth
    /// less its cap height at arity 2, three per walked 4-ary level at arity 4
    /// ([`super::merkle_cap::path_hints`]; the owner path's cap is split off
    /// into the caps arena).
    pub fn path_len(&self) -> usize {
        super::merkle_cap::path_hints(self.merkle_depth, self.trace_cap, self.arity)
    }

    /// Node hashes one query's walk costs per group: [`Self::path_len`] at
    /// arity 2, one per walked 4-ary level at arity 4.
    pub fn path_permutations(&self) -> usize {
        super::merkle_cap::path_permutations(self.merkle_depth, self.trace_cap, self.arity)
    }

    /// Digests in one committed matrix's cap ([`super::merkle_cap::cap_nodes`]:
    /// `2^c`, or the 4-ary level's real nodes).
    pub fn cap_nodes(&self) -> usize {
        super::merkle_cap::cap_nodes(self.merkle_depth, self.trace_cap, self.arity)
    }

    /// Arena words the committed matrices' caps occupy, once per sub-proof:
    /// [`Self::cap_nodes`] digests per group when capped, nothing otherwise.
    pub fn cap_words(&self, digest_words: usize) -> usize {
        if self.trace_cap == 0 {
            0
        } else {
            self.groups().len() * self.cap_nodes() * digest_words
        }
    }

    /// Permutations the committed matrices' cap checks cost, once per
    /// sub-proof: the cap hashed to its root per group (nothing uncapped).
    pub fn cap_permutations(&self) -> usize {
        self.groups().len() * super::merkle_cap::cap_root_permutations(self.cap_nodes(), self.arity)
    }

    /// Checked invariants of a shape, so a caller cannot assemble one whose
    /// groups do not cover the fold.
    fn check(&self) {
        assert!(
            matches!(self.arity, 2 | 4),
            "a tree has 2 or 4 children per node, not {}",
            self.arity
        );
        assert!(
            self.trace_cap <= crypto::merkle_tree::cap::tree_levels(self.merkle_depth, self.arity),
            "a cap is at most the tree: height {} over depth {} at arity {}",
            self.trace_cap,
            self.merkle_depth,
            self.arity
        );
        let width: usize = self.trace_groups.iter().map(|g| g.num_columns).sum();
        assert_eq!(
            width, self.deep.num_total_cols,
            "the trace groups must cover exactly the DEEP column set"
        );
        assert_eq!(
            self.merkle_depth,
            self.layout.tree_depth(self.log2_lde_length as usize),
            "a row-pair tree is one level shallower than the LDE domain, a \
             one-row tree is as deep as it: depth {} against log2(lde) {} at {:?}",
            self.merkle_depth,
            self.log2_lde_length,
            self.layout
        );
        // Allow zero depth for a one-leaf tree. Its empty path still compares the leaf digest to
        // the root.
    }
}

/// Unpack each matrix root once and share it across queries.
pub struct GroupCommitment {
    /// One lane array per digest cell, at the configured digest width.
    pub root_lanes: Vec<[Felt; 4]>,
    pub shape: GroupShape,
    /// The tree's authenticated Merkle cap, when the format caps it: every
    /// query's opening is then checked against THESE cells
    /// ([`CapCells::verify_path`]) instead of the root lanes. `None` = today.
    pub cap: Option<CapCells>,
}

impl GroupCommitment {
    /// Reads a root out of the arena and hoists its unpack.
    pub fn hint(
        b: &mut LfmBuilder,
        arena: super::instr::ArenaId,
        base: u32,
        shape: GroupShape,
    ) -> Self {
        // ⚠ The configuration's word count, not two: an algebraic root is ONE
        // arena word of four felts. `RootCells::words_per_root` is the single
        // definition; a second `+ 1` here would be a second definition.
        let n = super::epoch::RootCells::words_per_root(b);
        let root_lanes: Vec<[Felt; 4]> = (0..n)
            .map(|i| {
                let w = b.hint_word(arena, base + i);
                b.unpack(w)
            })
            .collect();
        GroupCommitment {
            root_lanes,
            shape,
            cap: None,
        }
    }

    /// Reuse the root lanes already absorbed by the transcript. A fresh hint could make the walk
    /// authenticate against a different root.
    pub fn from_lanes(root_lanes: Vec<[Felt; 4]>, shape: GroupShape) -> Self {
        GroupCommitment {
            root_lanes,
            shape,
            cap: None,
        }
    }

    /// Hint this tree's height-`c` cap out of `arena` at `base`, authenticate
    /// it against the root lanes (once per tree), and check every later
    /// opening against it. Returns the next free word. `c = 0` hints nothing
    /// and leaves the root check in place.
    pub fn hint_cap(
        &mut self,
        b: &mut LfmBuilder,
        arena: super::instr::ArenaId,
        base: u32,
        c: usize,
        depth: usize,
    ) -> u32 {
        if c == 0 {
            return base;
        }
        let (cap, next) =
            super::merkle_cap::hint_and_authenticate(b, arena, base, c, depth, &self.root_lanes);
        self.cap = Some(cap);
        next
    }

    /// The cap height openings of this tree are checked at (0 = the root).
    pub fn cap_height(&self) -> usize {
        self.cap.as_ref().map_or(0, CapCells::height)
    }
}

/// Receive the caller's cells so DEEP and authentication consume the same opened values.
pub struct GroupOpening {
    /// `evaluations ‖ evaluations_sym` in LEAF order — the row pair written
    /// column by column, the regular point first.
    pub values: Vec<Cell>,
    /// Sibling digests, LEAF LEVEL FIRST — the order
    /// `verify_merkle_path_from_leaf_hash` consumes them in.
    pub siblings: Vec<WrapDigest>,
}

/// Hash the row pair in host leaf order. Each extension element streams lanes 0–2 in big-endian
/// order. The DEEP fold's extension operand check forces lane 3 to zero, although the hash does not
/// read it. Any caller authenticating such a group without that fold must enforce the unused lane
/// itself.
pub fn emit_leaf_hash(b: &mut LfmBuilder, shape: GroupShape, values: &[Cell]) -> WrapDigest {
    emit_leaf_hash_rows(b, shape, ROWS_PER_LEAF, values)
}

/// [`emit_leaf_hash`] for a leaf of `rows_per_leaf` rows: the same stream
/// (every value's felts in the order given — row-major across the leaf's
/// rows, `hash_data_from_slices(evaluations, evaluations_sym)` on the host),
/// sized by the layout. At `rows_per_leaf = 2` it IS [`emit_leaf_hash`],
/// instruction for instruction.
pub fn emit_leaf_hash_rows(
    b: &mut LfmBuilder,
    shape: GroupShape,
    rows_per_leaf: usize,
    values: &[Cell],
) -> WrapDigest {
    use super::keccak_host::BYTES_PER_HALF;
    use super::transcript_replay::felt_be_halves;

    assert_eq!(
        values.len(),
        shape.values_at(rows_per_leaf),
        "a leaf covers the whole row pair (or the one row)"
    );
    if !shape.is_ext {
        let felts: Vec<Felt> = values.iter().map(|c| Felt(c.addr())).collect();
        return edsl::wrap_leaf_hash(b, &felts);
    }

    // Algebraic leaves absorb the original coordinate felts in unpack order, which matches the
    // host's three-coordinate big-endian stream.
    let Some(byte_hash) = b.wrap_hash().byte_hash() else {
        let mut felts = Vec::with_capacity(3 * values.len());
        for v in values {
            let lanes = b.unpack(*v);
            felts.extend_from_slice(&lanes[..3]);
        }
        return edsl::wrap_leaf_hash(b, &felts);
    };

    let mut stream = Vec::with_capacity(6 * values.len());
    for v in values {
        let lanes = b.unpack(*v);
        for lane in lanes.iter().take(3) {
            stream.extend(felt_be_halves(b, *lane));
        }
    }
    let len_bytes = BYTES_PER_HALF * stream.len();
    debug_assert_eq!(len_bytes, shape.leaf_bytes_at(rows_per_leaf));
    edsl::wrap_hash_bytes(b, byte_hash, &stream, len_bytes)
}

/// Authenticate the same cells the caller folds. Use the shared query bits so each group's walk
/// checks the same position.
pub fn emit_group_authentication(
    b: &mut LfmBuilder,
    commitment: &GroupCommitment,
    opening: &GroupOpening,
    bits: &[Bit],
) {
    emit_group_authentication_at(b, commitment, ROWS_PER_LEAF, opening, bits);
}

/// [`emit_group_authentication`] for a leaf of `rows_per_leaf` rows (the
/// sub-proof's [`SubProofShape::rows_per_leaf`]).
pub fn emit_group_authentication_at(
    b: &mut LfmBuilder,
    commitment: &GroupCommitment,
    rows_per_leaf: usize,
    opening: &GroupOpening,
    bits: &[Bit],
) {
    let leaf = emit_leaf_hash_rows(b, commitment.shape, rows_per_leaf, &opening.values);
    authenticate_leaf(
        b,
        leaf,
        &commitment.root_lanes,
        commitment.cap.as_ref(),
        bits,
        &opening.siblings,
    );
}

/// Authenticate one opened leaf digest at the tree's whole leaf index `bits`
/// (low first, one per binary level): against the root by walking every level
/// when the tree is uncapped, against the cap's node otherwise
/// ([`CapCells::verify_path`]: the cap splits the index, walk low, mux top).
/// At arity 4 the siblings are in the walk's HINT order
/// ([`super::p1w16_emit::walk4`]: the partner, then the other pair, per
/// level), laid out by the harvest at the transcript's index
/// (`merkle_cap::path_to_cap`): every placement is a `Select` on an index bit,
/// so the node hashed is the one the transcript's index names, whatever the
/// hints — three `Select`s a level against the child order's five.
pub(crate) fn authenticate_leaf(
    b: &mut LfmBuilder,
    leaf: WrapDigest,
    root_lanes: &[[Felt; 4]],
    cap: Option<&CapCells>,
    bits: &[Bit],
    siblings: &[WrapDigest],
) {
    match cap {
        None => {
            assert_eq!(
                siblings.len(),
                b.wrap_hash().path_hints(bits.len()),
                "a path's hints for every level, and every group walks the same index"
            );
            let root = edsl::wrap_merkle_walk(b, leaf, bits, siblings);
            edsl::assert_digest_eq_lanes(b, root, root_lanes);
        }
        // The whole index goes in; the cap splits it (walk low, mux top).
        Some(cap) => cap.verify_path(b, leaf, bits, siblings),
    }
}

/// The LDE-domain constants the point derivation multiplies together for an
/// index of `nbits` bits: `factors[i] = g^{2^{nbits-1-i}}`, matching index bit
/// `i`'s weight after the bit reversal.
///
/// Row pairs: the index `ι` has `nbits = log2(lde) − 1` bits and the point is
/// at bit-reversed position `2ι`, so bit `i` of `ι` is bit `i + 1` of `2ι`,
/// weight `2^{log2(lde)−2−i} = 2^{nbits−1−i}`. One row: the index `r` has
/// `nbits = log2(lde)` bits and the point is at position `r` itself, weight
/// `2^{log2(lde)−1−i} = 2^{nbits−1−i}`. One formula, keyed on the bit count.
fn point_factors(log2_lde_length: u32, nbits: usize) -> Vec<FE> {
    let g = <GoldilocksField as IsFFTField>::get_primitive_root_of_unity(log2_lde_length as u64)
        .expect("a power-of-two LDE length has a root of unity");
    (0..nbits).map(|i| g.pow(1u64 << (nbits - 1 - i))).collect()
}

/// `x_r` — the LDE point at bit-reversed position `r` — from the ONE-ROW
/// query index bits (`log2(lde)` of them, S2; `r` uniform over the whole LDE).
/// The one-row counterpart of [`emit_points_from_bits`]: no symmetric point,
/// because a one-row leaf holds one point.
pub fn emit_point_from_row_bits(
    b: &mut LfmBuilder,
    log2_lde_length: u32,
    coset_offset: FE,
    bits: &[Bit],
) -> Felt {
    assert_eq!(
        bits.len(),
        log2_lde_length as usize,
        "a one-row index ranges over the whole LDE domain"
    );
    edsl::pow_bits(
        b,
        bits,
        &point_factors(log2_lde_length, bits.len()),
        coset_offset,
    )
}

/// Derive both query points from the common LDE size and coset offset. The same formula serves
/// trace and FRI.
pub fn emit_points_from_bits(
    b: &mut LfmBuilder,
    log2_lde_length: u32,
    coset_offset: FE,
    bits: &[Bit],
) -> (Felt, Felt) {
    assert_eq!(
        bits.len(),
        log2_lde_length as usize - 1,
        "a leaf is a row pair, so the index is one bit narrower than the domain"
    );
    let point = edsl::pow_bits(
        b,
        bits,
        &point_factors(log2_lde_length, bits.len()),
        coset_offset,
    );
    let zero = b.felt_const(FE::zero());
    (point, b.sub(zero, point))
}

/// `(υ, −υ)` from the query index bits (row-pair shapes).
pub fn emit_query_points(b: &mut LfmBuilder, shape: &SubProofShape, bits: &[Bit]) -> (Felt, Felt) {
    assert_eq!(bits.len(), shape.merkle_depth);
    assert_eq!(
        shape.layout,
        LeafLayout::RowPair,
        "a one-row query has one point (emit_point_from_row_bits)"
    );
    emit_points_from_bits(b, shape.log2_lde_length, shape.coset_offset, bits)
}

/// Everything one query of one sub-proof contributes, emitted.
///
/// Order of business: decompose the index, authenticate every group against
/// its root, derive the two points from the same bits, then fold DEEP at both.
/// Returns `(DEEP(υ), DEEP(−υ))` for the FRI leg to consume.
///
/// `trace_openings` is parallel to [`SubProofShape::trace_groups`]; the parts
/// opening is separate because DEEP treats it separately.
pub fn emit_query(
    b: &mut LfmBuilder,
    shape: &SubProofShape,
    gamma: Ext,
    inv: &DeepInvariants,
    commitments: &[GroupCommitment],
    index: Felt,
    openings: &[GroupOpening],
) -> (Ext, Ext) {
    let out = emit_query_with_bits(b, shape, gamma, inv, commitments, index, openings);
    (
        out.deep,
        out.deep_sym
            .expect("emit_query returns the DEEP pair: a row-pair shape"),
    )
}

/// What one query contributes when the caller needs more than the DEEP pair.
pub struct QueryOutput {
    /// `DEEP(υ)` — or, under one-row leaves, `DEEP(x_r)`, the ONE point the
    /// query opens.
    pub deep: Ext,
    /// `DEEP(−υ)` for a row-pair shape; `None` under one-row leaves (S2),
    /// where the query opens no symmetric row and DEEP runs once.
    pub deep_sym: Option<Ext>,
    /// The query index decomposed low-to-high — the SAME cells the Merkle walk
    /// consumed and the query points were derived from.
    ///
    /// Handing these out is what lets a later leg join to this one rather than
    /// run beside it. FRI reuses the index per layer (leaf position `index >> 1`,
    /// partner `index ^ 1`, halving each layer), and a leg that decomposed its
    /// own copy would authenticate one index while folding at another — the
    /// exact gap this module exists to close, reopened one level up. There is
    /// no way to return a DIFFERENT decomposition from here: `bit_dec` is
    /// called once and its result feeds the walk, the points and this field.
    pub bits: Vec<Bit>,
    /// `υ` — the cell the DEEP fold above evaluated at.
    ///
    /// Exposed for the same reason as [`Self::bits`], one step further along.
    /// FRI needs `υ⁻¹` for its first fold and `υ^(2^total_folds)` for its
    /// terminal check; both are functions of this cell, and a leg that
    /// re-derived the point from `bits` would pay `merkle_depth` `Select`s and
    /// `Mul`s per query for a value it was already holding. Handing the cell
    /// over is not just cheaper, it removes the question: there is exactly one
    /// `emit_query_points` call in this function and its outputs go to DEEP and
    /// to these fields, so no second point EXISTS to disagree.
    ///
    /// The structural guard is a count, not a comparison — see
    /// `fri_tests::the_fri_join_adds_no_second_point_derivation`.
    pub point: Felt,
    /// `−υ`, likewise. The zero-fold FRI shape checks the terminal polynomial
    /// at both points (production's `zetas.is_empty()` branch tests
    /// `terminal[2·iota]` AND `terminal[2·iota+1]`). `None` under one-row
    /// leaves: there is no second point.
    pub point_sym: Option<Felt>,
}

/// [`emit_query`], additionally returning the index bits — see [`QueryOutput`].
///
/// The index arrives as a FELT here, which is the isolation drivers' route: the
/// differential supplies production's own `iota` and the emitter decomposes it.
/// The assembled verifier does not have a felt to supply — its index is
/// `TranscriptReplay::sample_u64_pow2`'s bits — and takes
/// [`emit_query_from_bits`] instead, which is the same emitter minus this one
/// `bit_dec`.
#[allow(clippy::too_many_arguments)]
pub fn emit_query_with_bits(
    b: &mut LfmBuilder,
    shape: &SubProofShape,
    gamma: Ext,
    inv: &DeepInvariants,
    commitments: &[GroupCommitment],
    index: Felt,
    openings: &[GroupOpening],
) -> QueryOutput {
    let bits = b.bit_dec(index, shape.merkle_depth);
    emit_query_from_bits(b, shape, gamma, inv, commitments, bits, openings)
}

/// [`emit_query_with_bits`] over an index the caller already holds as BITS.
///
/// This is the entry point the assembled epoch verifier uses. Production's query
/// index is `sample_u64(lde_length >> 1)`, whose output is `index_bits()` bits by
/// construction (`verifier.rs:138-141`), and the machine's
/// `TranscriptReplay::sample_u64_pow2` produces exactly those bits. Routing them
/// straight in — rather than recomposing a felt and decomposing it again — is
/// what makes the assembled machine's query index in-range by construction and
/// closes ledger entry 5: with no felt in the program, `ι` and `ι + 2^(n−1)`
/// cannot be the same query, because neither is ever a number.
#[allow(clippy::too_many_arguments)]
pub fn emit_query_from_bits(
    b: &mut LfmBuilder,
    shape: &SubProofShape,
    gamma: Ext,
    inv: &DeepInvariants,
    commitments: &[GroupCommitment],
    bits: Vec<Bit>,
    openings: &[GroupOpening],
) -> QueryOutput {
    shape.check();
    assert_eq!(
        b.wrap_hash().arity(),
        shape.arity,
        "the builder hashes the trees the shape describes"
    );
    let groups = shape.groups();
    assert_eq!(commitments.len(), groups.len(), "one commitment per group");
    assert_eq!(openings.len(), groups.len(), "one opening per group");
    for (c, g) in commitments.iter().zip(&groups) {
        assert_eq!(c.shape, *g, "commitment shapes must match the sub-proof");
        assert_eq!(
            c.cap_height(),
            shape.trace_cap,
            "every committed matrix is capped at the shape's height"
        );
    }
    assert_eq!(
        bits.len(),
        shape.merkle_depth,
        "a query index is exactly the tree's depth in bits"
    );

    let rows = shape.rows_per_leaf();
    for (commitment, opening) in commitments.iter().zip(openings) {
        emit_group_authentication_at(b, commitment, rows, opening, &bits);
    }

    if shape.layout.is_one_row() {
        return emit_one_row_deep(b, shape, gamma, inv, openings, &groups, bits);
    }

    let (point, point_sym) = emit_query_points(b, shape, &bits);

    // The crossing: the authenticated cells, re-read by POINT instead of by
    // matrix. Nothing is hinted here, so `trace` cannot hold anything the walk
    // above did not fold into a leaf.
    let mut trace = Vec::with_capacity(shape.deep.num_total_cols);
    let mut trace_sym = Vec::with_capacity(shape.deep.num_total_cols);
    for (opening, g) in openings.iter().zip(&groups).take(shape.trace_groups.len()) {
        for c in 0..g.num_columns {
            trace.push(opening.values[c].as_ext());
            trace_sym.push(opening.values[g.num_columns + c].as_ext());
        }
    }

    let parts_opening = openings.last().expect("the parts group is always present");
    let num_parts = shape.deep.num_composition_parts;
    let parts: Vec<Ext> = (0..num_parts)
        .map(|j| parts_opening.values[j].as_ext())
        .collect();
    let parts_sym: Vec<Ext> = (0..num_parts)
        .map(|j| parts_opening.values[num_parts + j].as_ext())
        .collect();

    let regular = DeepOpening {
        point,
        trace,
        parts,
    };
    let symmetric = DeepOpening {
        point: point_sym,
        trace: trace_sym,
        parts: parts_sym,
    };
    QueryOutput {
        deep: emit_deep_point(b, &shape.deep, gamma, inv, &regular),
        deep_sym: Some(emit_deep_point(b, &shape.deep, gamma, inv, &symmetric)),
        bits,
        point,
        point_sym: Some(point_sym),
    }
}

/// The one-row half of [`emit_query_from_bits`] (S2), after
/// every group was authenticated at leaf `r`: `x_r` from the SAME bits, then
/// DEEP ONCE, over the authenticated cells — column `c` is `values[c]` (a
/// one-row leaf holds no symmetric row, so there is no `values[w + c]`).
fn emit_one_row_deep(
    b: &mut LfmBuilder,
    shape: &SubProofShape,
    gamma: Ext,
    inv: &DeepInvariants,
    openings: &[GroupOpening],
    groups: &[GroupShape],
    bits: Vec<Bit>,
) -> QueryOutput {
    let point = emit_point_from_row_bits(b, shape.log2_lde_length, shape.coset_offset, &bits);
    let mut trace = Vec::with_capacity(shape.deep.num_total_cols);
    for (opening, g) in openings.iter().zip(groups).take(shape.trace_groups.len()) {
        assert_eq!(opening.values.len(), g.num_columns, "one row per leaf");
        trace.extend(opening.values.iter().map(|v| v.as_ext()));
    }
    let parts_opening = openings.last().expect("the parts group is always present");
    let parts: Vec<Ext> = parts_opening.values.iter().map(|v| v.as_ext()).collect();
    assert_eq!(parts.len(), shape.deep.num_composition_parts);
    let at = DeepOpening {
        point,
        trace,
        parts,
    };
    QueryOutput {
        deep: emit_deep_point(b, &shape.deep, gamma, inv, &at),
        deep_sym: None,
        bits,
        point,
        point_sym: None,
    }
}

// ===================== the whole sub-proof =====================

/// The arenas one sub-proof's verification reads, in declaration order.
///
/// Each field is packed into its OWN arena rather than one concatenated
/// stream — the packing rule [`super::proof_arena`] exists to enforce, applied
/// one level up: a query whose group widths shifted would otherwise silently
/// slide every query behind it.
pub struct SubProofArenas {
    /// `γ`, then `ζ`.
    pub uniforms: super::instr::ArenaId,
    /// The reconstructed OOD grid, row-major, `num_eval_points ×
    /// num_total_cols` — the same values the constraint leg folds.
    pub ood: super::instr::ArenaId,
    /// The composition parts claimed at `z^P`.
    pub parts: super::instr::ArenaId,
    /// Two words per group's committed root, in [`SubProofShape::groups`] order.
    pub roots: super::instr::ArenaId,
    /// Per query, in order: the index, then per group the row-pair values
    /// followed by the sibling digests (two words per level).
    pub queries: super::instr::ArenaId,
    /// Per group, its [`SubProofShape::cap_nodes`] cap digests — declared
    /// only when the shape caps the trees ([`SubProofShape::trace_cap`] `> 0`).
    pub caps: Option<super::instr::ArenaId>,
}

/// Emit a whole sub-proof's query verification: the invariants once, then every
/// query authenticated and folded.
///
/// Returns `(DEEP(υ), DEEP(−υ))` per query (a row-pair shape). The invariant
/// hoist is the reason a 219-query proof is affordable, and it is production's
/// own hoist — the OOD row sums and the block scalars do not depend on the query.
pub fn emit_sub_proof(
    b: &mut LfmBuilder,
    shape: &SubProofShape,
    num_queries: usize,
) -> (SubProofArenas, Vec<(Ext, Ext)>) {
    let (arenas, out) = emit_sub_proof_with_bits(b, shape, num_queries);
    (
        arenas,
        out.into_iter()
            .map(|q| {
                (
                    q.deep,
                    q.deep_sym
                        .expect("emit_sub_proof returns DEEP pairs: a row-pair shape"),
                )
            })
            .collect(),
    )
}

/// [`emit_sub_proof`], additionally returning each query's index bits — see
/// [`QueryOutput`]. The FRI leg folds from these same cells.
pub fn emit_sub_proof_with_bits(
    b: &mut LfmBuilder,
    shape: &SubProofShape,
    num_queries: usize,
) -> (SubProofArenas, Vec<QueryOutput>) {
    use super::deep::emit_deep_invariants;

    shape.check();
    assert!(num_queries > 0, "a proof carries at least one query");
    let groups = shape.groups();

    let uniforms = b.declare_arena(2);
    let ood = b.declare_arena((shape.deep.num_eval_points * shape.deep.num_total_cols) as u32);
    let parts = b.declare_arena(shape.deep.num_composition_parts as u32);
    let roots = b.declare_arena(edsl::digest_words(b) * groups.len() as u32);
    let queries =
        b.declare_arena((num_queries * shape.query_words(edsl::digest_words(b) as usize)) as u32);
    let cap_words = shape.cap_words(edsl::digest_words(b) as usize);
    let caps = (cap_words > 0).then(|| b.declare_arena(cap_words as u32));
    let arenas = SubProofArenas {
        uniforms,
        ood,
        parts,
        roots,
        queries,
        caps,
    };

    let gamma = b.hint_word(uniforms, 0).as_ext();
    let zeta = b.hint_word(uniforms, 1).as_ext();

    let mut next = 0u32;
    let ood_steps: Vec<Vec<Ext>> = (0..shape.deep.num_eval_points)
        .map(|_| {
            (0..shape.deep.num_total_cols)
                .map(|_| {
                    let c = b.hint_word(ood, next).as_ext();
                    next += 1;
                    c
                })
                .collect()
        })
        .collect();
    let claimed_parts: Vec<Ext> = (0..shape.deep.num_composition_parts as u32)
        .map(|j| b.hint_word(parts, j).as_ext())
        .collect();

    let mut commitments: Vec<GroupCommitment> = groups
        .iter()
        .enumerate()
        .map(|(i, g)| GroupCommitment::hint(b, roots, edsl::digest_words(b) * i as u32, *g))
        .collect();
    if let Some(caps) = caps {
        let mut at = 0u32;
        for c in &mut commitments {
            at = c.hint_cap(b, caps, at, shape.trace_cap, shape.merkle_depth);
        }
        assert_eq!(at as usize, cap_words, "the caps arena is filled exactly");
    }

    let inv = emit_deep_invariants(b, &shape.deep, gamma, zeta, &ood_steps, &claimed_parts);

    let mut cursor = 0u32;
    let mut out = Vec::with_capacity(num_queries);
    for _ in 0..num_queries {
        let index = b.hint_felt(queries, cursor);
        cursor += 1;
        let openings: Vec<GroupOpening> = groups
            .iter()
            .map(|g| {
                let values: Vec<Cell> = (0..shape.group_values(g))
                    .map(|_| {
                        let c = b.hint_word(queries, cursor);
                        cursor += 1;
                        c
                    })
                    .collect();
                let siblings: Vec<WrapDigest> = (0..shape.path_len())
                    .map(|_| {
                        // The stride follows the DIGEST's width, not a literal.
                        let d = edsl::hint_digest(b, queries, cursor);
                        cursor += edsl::digest_words(b);
                        d
                    })
                    .collect();
                GroupOpening { values, siblings }
            })
            .collect();
        out.push(emit_query_with_bits(
            b,
            shape,
            gamma,
            &inv,
            &commitments,
            index,
            &openings,
        ));
    }
    assert_eq!(
        cursor as usize,
        num_queries * shape.query_words(edsl::digest_words(b) as usize),
        "the emitter's cursor must agree with the declared query stride"
    );

    (arenas, out)
}
