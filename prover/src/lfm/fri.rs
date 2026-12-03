//! Emit the FRI verifier from the AIR's options and LDE domain. The fold schedule fixes the number
//! of walks, folds and terminal coefficients, so keep it in program shape. An arena-controlled
//! schedule could omit required checks. Match the host's `FriFoldLayout` and its proof-vector
//! length checks.

use stark::config::TreeGeometry;
use stark::fri::schedule::FriFormat;
use stark::leaf_layout::LeafLayout;
use stark::proof::options::{FriMode, OneRowMode, ProofFormat, ProofOptions};

use crate::tables::types::FE;

use super::builder::{Bit, Cell, Ext, Felt, LfmBuilder};
use super::edsl::{self, WrapDigest};
use super::instr::ArenaId;
use super::merkle_cap::CapCells;
use super::sub_proof::{self, GroupShape};

/// The compile-time shape of one sub-proof's FRI verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FriShape {
    /// `log2` of the LDE (deep-composition) codeword length.
    pub log2_lde_length: u32,
    /// `log2` of the blowup factor.
    pub blowup_log: u32,
    /// The requested terminal log-degree, `ProofOptions::fri_final_poly_log_degree`.
    pub final_poly_log_degree: u32,
    /// Use the configured LDE coset offset when deriving query points and fold constants.
    pub coset_offset: u64,
    /// Queries the sub-proof carries.
    pub num_queries: usize,
    /// The verifier options fix the cap policy. Resolve `Auto` from the table widths before
    /// constructing this shape so the committed encoding is unambiguous.
    pub format: ProofFormat,
    /// The layer trees' arity and arity-4 cap: the inner proof's commitment
    /// configuration's (`TreeGeometry::of::<H>()`), [`TreeGeometry::BINARY`]
    /// for every binary one. A verifier constant, never the proof's.
    pub trees: TreeGeometry,
}

impl FriShape {
    /// Derive FRI shape from verifier options, including the LDE coset offset.
    ///
    /// # Panics
    ///
    /// If `one_row = auto` is unresolved. The AIR's committed widths determine its layout.
    pub fn from_options(options: &ProofOptions, log2_lde_length: u32) -> Self {
        let layout = match options.format.one_row {
            OneRowMode::Off => LeafLayout::RowPair,
            OneRowMode::On => LeafLayout::Row,
            OneRowMode::Auto => panic!(
                "one_row = auto resolves per table from the AIR's widths: build the \
                 FRI shape with FriShape::for_layout(options, lde, table_leaf_layout(air, n))"
            ),
        };
        Self::for_layout(options, log2_lde_length, layout)
    }

    /// The shape of a table proved under `options` whose trace trees use the
    /// RESOLVED leaf `layout` (the table's `stark::leaf_layout::table_leaf_layout`
    /// — what the host prover and verifier lay the proof out with). The
    /// resolved layout is stored in `format.one_row` (`Off` / `On`).
    pub fn for_layout(options: &ProofOptions, log2_lde_length: u32, layout: LeafLayout) -> Self {
        let mut format = options.format;
        format.one_row = if layout.is_one_row() {
            OneRowMode::On
        } else {
            OneRowMode::Off
        };
        Self {
            log2_lde_length,
            blowup_log: (options.blowup_factor as u32).trailing_zeros(),
            final_poly_log_degree: options.fri_final_poly_log_degree as u32,
            coset_offset: options.coset_offset,
            num_queries: options.fri_number_of_queries,
            format,
            trees: TreeGeometry::BINARY,
        }
    }

    /// This shape with its layer trees of `trees` (the inner proof's
    /// configuration's geometry).
    pub fn with_trees(self, trees: TreeGeometry) -> Self {
        Self { trees, ..self }
    }

    /// Children per node of the layer trees.
    pub fn arity(self) -> usize {
        self.trees.arity
    }

    /// Whether the table's trace trees hold one row per leaf (S2): the DEEP
    /// codeword is then committed as FRI layer 0 (the input tree), the query
    /// index has `log2(lde)` bits and no fold precedes layer 0.
    pub fn one_row(self) -> bool {
        match self.format.one_row {
            OneRowMode::Off => false,
            OneRowMode::On => true,
            OneRowMode::Auto => {
                panic!("a FRI shape carries a RESOLVED layout, never one_row = auto")
            }
        }
    }

    /// The trace trees' leaf layout this shape verifies.
    pub fn leaf_layout(self) -> LeafLayout {
        LeafLayout::from_one_row(self.one_row())
    }

    /// `log2` of the terminal codeword length, clamped to the full LDE for
    /// traces too small to fold that far (`terminal.rs:46`'s `.min(lde_log)`).
    pub fn terminal_log(self) -> u32 {
        (self.blowup_log + self.final_poly_log_degree).min(self.log2_lde_length)
    }

    /// Folds from the LDE codeword down to the terminal codeword.
    pub fn total_folds(self) -> u32 {
        self.log2_lde_length - self.terminal_log()
    }

    /// The layout and `FriFormat::is_legacy` choose the encoding. An all-ones DP schedule still
    /// opens groups, as does every one-row table.
    pub fn is_legacy(self) -> bool {
        self.format.fri_mode == FriMode::Pair && !self.one_row()
    }

    /// The host's own FRI format for this shape (the fold-schedule DP's
    /// inputs): the mode, the query count (every FRI tree is opened once per
    /// query), the cap policy and the test-only schedule override.
    fn fri_format(self) -> FriFormat {
        FriFormat {
            mode: self.format.fri_mode,
            one_row: self.one_row(),
            num_queries: self.num_queries as u64,
            cap: self.format.merkle_cap,
            schedule_override: self.format.fri_schedule_override,
        }
    }

    /// Use the host's `FriFormat::schedule`. The query count feeds both DP and cap policy, so a
    /// verifier for a query subset can require a different layout.
    pub fn schedule(self) -> Vec<u8> {
        self.fri_format()
            .schedule(self.log2_lde_length, self.terminal_log())
    }

    /// One root and path per committed layer. Row-pair mode folds once more than it authenticates
    /// because the input DEEP pair is already opened. One-row mode commits the DEEP codeword as
    /// layer zero.
    pub fn num_committed(self) -> usize {
        self.schedule().len()
    }

    /// Folding challenges the proof draws (`FriFoldLayout::num_zetas`):
    /// one per committed layer plus the final fold's for row pairs (fold 0
    /// consumes the first), one per committed layer under one row (layer 0 is
    /// committed before any challenge); none when nothing folds.
    pub fn num_zetas(self) -> usize {
        if self.total_folds() == 0 {
            0
        } else {
            self.num_committed() + usize::from(!self.one_row())
        }
    }

    /// Index of committed layer `j`'s challenge in the ζ list: `j + 1` for row
    /// pairs (`ζ₀` drove the uncommitted fold 0), `j` under one row.
    pub fn layer_zeta_index(self, layer: usize) -> usize {
        layer + usize::from(!self.one_row())
    }

    /// Fold exponent `d_j` of committed layer `j`: a leaf groups `2^{d_j}`
    /// consecutive values (1 = today's pair).
    pub fn layer_fold(self, layer: usize) -> u32 {
        u32::from(self.schedule()[layer])
    }

    /// Index bits consumed before committed layer `j`: `G_j = Σ_{i<j} d_i`.
    /// Layer `j`'s slot is `bits[G_j .. G_j + d_j]` and its tree's leaf index
    /// `bits[G_j + d_j ..]`.
    pub fn layer_bit_offset(self, layer: usize) -> usize {
        self.schedule()[..layer].iter().map(|&d| d as usize).sum()
    }

    /// Opened values one query's opening of committed layer `j` carries: the
    /// sibling alone under `pair`, the whole `2^{d_j}` group otherwise
    /// (the query's own value included).
    pub fn layer_values(self, layer: usize) -> usize {
        if self.is_legacy() {
            1
        } else {
            1usize << self.layer_fold(layer)
        }
    }

    /// Felts committed layer `j`'s leaf hashes: `2^{d_j}` extension values of
    /// three felts — six (the pair) under `pair`.
    pub fn layer_leaf_felts(self, layer: usize) -> usize {
        3 << self.layer_fold(layer)
    }

    /// Leaf permutations one query costs across every committed layer under
    /// `hash`'s own block rule (`epoch_verify::blocks_for`).
    pub fn leaf_permutations_per_query(self, hash: super::edsl::WrapHash) -> usize {
        (0..self.num_committed())
            .map(|j| super::epoch_verify::blocks_for(self.layer_leaf_felts(j), hash))
            .sum()
    }

    /// Folds a query performs: `num_committed + 1` whenever anything folds at
    /// all, and 0 when the codeword is already terminal.
    pub fn num_folds(self) -> usize {
        self.total_folds() as usize
    }

    /// Terminal codeword length.
    pub fn terminal_len(self) -> usize {
        1usize << self.terminal_log()
    }

    /// The terminal log-degree actually used — `min(k, trace_bits)`. Equals
    /// `final_poly_log_degree` except under the clamp.
    pub fn effective_k(self) -> u32 {
        self.terminal_log() - self.blowup_log
    }

    /// Coefficients the proof carries for the terminal polynomial.
    pub fn num_terminal_coeffs(self) -> usize {
        1usize << self.effective_k()
    }

    /// Tree depth of committed layer `j`: the layer is `2^(n − 1 − G_j)`
    /// values long and its leaves group `2^{d_j}`, so the tree has
    /// `2^(n − 1 − G_j − d_j)` leaves — `n − j − 2` under `pair`.
    pub fn layer_depth(self, layer: usize) -> usize {
        let schedule = self.schedule();
        assert!(
            layer < schedule.len(),
            "layer index must be below num_committed"
        );
        let consumed: usize = schedule[..=layer].iter().map(|&d| d as usize).sum();
        self.index_bits() - consumed
    }

    /// Merkle-cap height of committed layer `i`'s tree under the trees' cap
    /// policy, in their arity's levels: every layer tree is opened once per
    /// query (`0` = uncapped). The same function the host prover and verifier
    /// use (`stark::merkle_caps::StarkCaps`), at the same depth.
    pub fn layer_cap(self, layer: usize) -> usize {
        stark::merkle_caps::StarkCaps::tree_cap_height(
            self.trees.cap_policy(self.format.merkle_cap),
            self.num_queries,
            self.layer_depth(layer),
            self.arity(),
        )
    }

    /// Sibling digests a query's opening of committed layer `i` carries: the
    /// tree's depth less its cap height at arity 2, three per walked 4-ary
    /// level at arity 4 (the owner path's cap is split off into the caps
    /// arena; [`super::merkle_cap::path_hints`]).
    pub fn layer_path_len(self, layer: usize) -> usize {
        super::merkle_cap::path_hints(self.layer_depth(layer), self.layer_cap(layer), self.arity())
    }

    /// Node hashes a query's walk of committed layer `i` costs.
    pub fn layer_path_permutations(self, layer: usize) -> usize {
        super::merkle_cap::path_permutations(
            self.layer_depth(layer),
            self.layer_cap(layer),
            self.arity(),
        )
    }

    /// Digests in committed layer `i`'s cap (1, the root, uncapped).
    pub fn layer_cap_nodes(self, layer: usize) -> usize {
        super::merkle_cap::cap_nodes(self.layer_depth(layer), self.layer_cap(layer), self.arity())
    }

    /// Arena words the committed layers' caps occupy, once per sub-proof.
    pub fn cap_words(self, digest_words: usize) -> usize {
        (0..self.num_committed())
            .map(|i| match self.layer_cap(i) {
                0 => 0,
                _ => self.layer_cap_nodes(i) * digest_words,
            })
            .sum()
    }

    /// Permutations the committed layers' cap checks cost, once per
    /// sub-proof: each capped layer's cap hashed to its root.
    pub fn cap_permutations(self) -> usize {
        (0..self.num_committed())
            .map(|i| {
                super::merkle_cap::cap_root_permutations(self.layer_cap_nodes(i), self.arity())
            })
            .sum()
    }

    /// Merkle path steps (node hashes) one query walks across every committed
    /// layer.
    pub fn path_steps_per_query(self) -> usize {
        (0..self.num_committed())
            .map(|i| self.layer_path_permutations(i))
            .sum()
    }

    /// Sibling digests one query's paths carry across every committed layer
    /// ([`Self::path_steps_per_query`] at arity 2).
    pub fn path_hints_per_query(self) -> usize {
        (0..self.num_committed())
            .map(|i| self.layer_path_len(i))
            .sum()
    }

    /// Permutations one query costs under the production wrap hash: every
    /// committed layer's leaf (a 48-byte pair is one block under every hash;
    /// a `2^d` group is `⌈3·2^d / 8⌉` at the rate-8 algebraic sponge) plus one
    /// per path step (a parent is one compression under every hash).
    pub fn permutations_per_query(self) -> usize {
        self.leaf_permutations_per_query(super::edsl::WrapHash::production())
            + self.path_steps_per_query()
    }

    /// Use the trace query's bit decomposition. Row-pair mode takes `log2(lde) − 1` bits and
    /// one-row mode takes `log2(lde)`. Each FRI walk consumes a suffix so its path stays tied to
    /// the same query.
    pub fn index_bits(self) -> usize {
        self.leaf_layout().tree_depth(self.log2_lde_length as usize)
    }

    /// Arena words one query's FRI opening occupies: per committed layer its
    /// opened values ([`Self::layer_values`]: the symmetric evaluation, or the
    /// whole group) and its path (`digest_words` per level).
    ///
    /// `digest_words` is the BUILDER's digest width on the machine side
    /// (`edsl::digest_words(b)`) and `proof_arena::words_per_root()` on the
    /// host side — see `SubProofShape::query_words` for why it is an argument.
    pub fn query_words(self, digest_words: usize) -> usize {
        // The path stride is the DIGEST's width, not a literal two.
        let values: usize = (0..self.num_committed())
            .map(|j| self.layer_values(j))
            .sum();
        values + digest_words * self.path_hints_per_query()
    }

    /// Keccak permutations the whole sub-proof's FRI costs.
    pub fn permutations(self) -> usize {
        self.num_queries * self.permutations_per_query()
    }

    /// Invariants a caller cannot assemble their way out of.
    pub fn check(self) {
        assert!(
            matches!(self.arity(), 2 | 4),
            "a layer tree has 2 or 4 children per node, not {}",
            self.arity()
        );
        assert!(
            self.format.one_row != OneRowMode::Auto,
            "a FRI shape carries a RESOLVED layout (FriShape::for_layout), never one_row = auto"
        );
        // The schedule covers exactly the committed folds (`FriFoldLayout`'s
        // constructor invariant, which refuses a proof otherwise).
        let schedule = self.schedule();
        let covered: u32 = schedule.iter().map(|&d| u32::from(d)).sum();
        assert!(
            schedule
                .iter()
                .all(|&d| (1..=stark::fri::schedule::FRI_SCHEDULE_DMAX).contains(&u32::from(d))),
            "every fold exponent is in 1..=DMAX: {schedule:?}"
        );
        // Row pairs: fold 0 is binary and uncommitted. One row: every fold is
        // a committed layer's (layer 0 is the DEEP codeword).
        let committed_folds = if self.one_row() {
            self.total_folds()
        } else {
            self.total_folds().saturating_sub(1)
        };
        assert_eq!(
            covered, committed_folds,
            "the schedule {schedule:?} must cover the committed folds"
        );
        assert!(
            self.blowup_log >= 1,
            "a blowup of 1 is not a low-degree extension"
        );
        assert!(
            self.log2_lde_length > self.blowup_log,
            "the LDE must be strictly larger than the blowup: a trace of one \
             row has no FRI to do"
        );
        assert!(
            self.terminal_log() <= self.log2_lde_length,
            "the terminal codeword cannot exceed the LDE"
        );
        assert!(
            self.effective_k() <= self.final_poly_log_degree,
            "the clamp can only lower the terminal degree, never raise it"
        );
        assert_eq!(
            self.terminal_len(),
            1usize << (self.blowup_log + self.effective_k()),
            "terminal_len must equal 2^(blowup_log + effective_k)"
        );
    }
}

// Unroll the host FRI query loop. A suffix of the trace query bits represents each shifted index:
//
// ```text
//   production                        machine
//   ----------                        -------
//   iota % 2      (leaf order)        bits[i]
//   iota >> 1     (leaf position)     bits[i+1..]      (the walk)
//   index >>= 1   (next layer)        i += 1           (a host-side index)
// ```
//
// The caller supplies authenticated DEEP values and transcript-bound folding challenges, roots and
// terminal coefficients. A second index or a separate hint would break those bindings.

/// Use the shared [`super::sub_proof::emit_leaf_hash`] for a FRI leaf's two extension values.
pub const FRI_LEAF_GROUP: GroupShape = GroupShape {
    num_columns: 1,
    is_ext: true,
};

/// Unpack each layer root once and share it across queries.
pub struct LayerCommitment {
    /// One lane array per digest cell. The configured hash determines the width.
    pub root_lanes: Vec<[Felt; 4]>,
    /// The layer tree's authenticated Merkle cap, when the format caps it
    /// (see [`super::sub_proof::GroupCommitment::cap`]). `None` = today.
    pub cap: Option<CapCells>,
}

impl LayerCommitment {
    /// Read a layer root out of the arena and hoist its unpack.
    pub fn hint(b: &mut LfmBuilder, arena: ArenaId, base: u32) -> Self {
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
        LayerCommitment {
            root_lanes,
            cap: None,
        }
    }

    /// Compare openings to the same root cells absorbed in the transcript. Separate hints could
    /// decouple the walks from the transcript.
    pub fn from_lanes(root_lanes: Vec<[Felt; 4]>) -> Self {
        LayerCommitment {
            root_lanes,
            cap: None,
        }
    }

    /// Hint this layer tree's height-`c` cap out of `arena` at `base` and
    /// authenticate it against the root lanes, once per tree (see
    /// [`super::sub_proof::GroupCommitment::hint_cap`]). Returns the next free
    /// word; `c = 0` hints nothing.
    pub fn hint_cap(
        &mut self,
        b: &mut LfmBuilder,
        arena: ArenaId,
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

    /// Authenticate an opened leaf of this layer at the tree's WHOLE leaf
    /// index: against the cap when capped, else against the root lanes (the
    /// uncapped emission is today's, instruction for instruction).
    fn authenticate(
        &self,
        b: &mut LfmBuilder,
        leaf: WrapDigest,
        index_bits: &[Bit],
        siblings: &[WrapDigest],
    ) {
        sub_proof::authenticate_leaf(
            b,
            leaf,
            &self.root_lanes,
            self.cap.as_ref(),
            index_bits,
            siblings,
        );
    }

    fn cap_height(&self) -> usize {
        self.cap.as_ref().map_or(0, CapCells::height)
    }
}

/// Hint and authenticate every capped committed layer's cap, in layer order,
/// out of `arena` from word 0 — once per sub-proof. The words it reads are
/// exactly [`FriShape::cap_words`].
pub fn hint_layer_caps(
    b: &mut LfmBuilder,
    shape: FriShape,
    arena: ArenaId,
    layers: &mut [LayerCommitment],
) {
    assert_eq!(
        layers.len(),
        shape.num_committed(),
        "one commitment per layer"
    );
    let mut at = 0u32;
    for (i, layer) in layers.iter_mut().enumerate() {
        at = layer.hint_cap(b, arena, at, shape.layer_cap(i), shape.layer_depth(i));
    }
    assert_eq!(
        at as usize,
        shape.cap_words(edsl::digest_words(b) as usize),
        "the FRI caps fill exactly what the shape declares"
    );
}

/// A sub-proof's FRI data that does not depend on the query.
pub struct FriCommitments {
    /// One per committed layer, in fold order.
    pub layers: Vec<LayerCommitment>,
    /// Row-pair mode uses one extra challenge for the uncommitted input pair. One-row mode starts
    /// with the committed DEEP codeword. See [`FriShape::num_zetas`].
    pub zetas: Vec<Ext>,
    /// The terminal polynomial's `2^effective_k` coefficients, low-to-high.
    pub coeffs: Vec<Ext>,
    /// Cache each group's squared challenges once. Row pairs use `ζ_{j+1}` and one-row leaves use
    /// `ζ_j`, as in [`FriShape::layer_zeta_index`].
    pub zeta_powers: Vec<Vec<Ext>>,
}

impl FriCommitments {
    /// The commitments of one sub-proof's FRI, with the group encoding's
    /// challenge powers hoisted ([`Self::zeta_powers`]; nothing is emitted
    /// under `pair`, so today's program is unchanged).
    pub fn new(
        b: &mut LfmBuilder,
        shape: FriShape,
        layers: Vec<LayerCommitment>,
        zetas: Vec<Ext>,
        coeffs: Vec<Ext>,
    ) -> Self {
        let zeta_powers = if shape.is_legacy() || zetas.is_empty() {
            Vec::new()
        } else {
            (0..shape.num_committed())
                .map(|j| {
                    let mut z = zetas[shape.layer_zeta_index(j)];
                    let mut powers = vec![z];
                    for _ in 1..shape.layer_fold(j) {
                        z = b.emul(z, z);
                        powers.push(z);
                    }
                    powers
                })
                .collect()
        };
        FriCommitments {
            layers,
            zetas,
            coeffs,
            zeta_powers,
        }
    }
}

/// Share the caller's opened values between leaf authentication and folding.
pub struct LayerOpening {
    /// A pair opening supplies only the conjugate; the previous fold gives the query value. A group
    /// opening supplies the whole group in bit-reversed position order and must match the query
    /// value at its slot.
    pub values: Vec<Ext>,
    /// Sibling digests, LEAF LEVEL FIRST.
    pub siblings: Vec<WrapDigest>,
}

/// Reuse the authenticated trace query's [`super::sub_proof::QueryOutput`] cells.
pub struct FriQuery<'a> {
    /// `p₀(υ)` — the DEEP reconstruction at the query point (`DEEP(x_r)` under
    /// one-row leaves).
    pub p0: Ext,
    /// `p₀(−υ)` for a row-pair shape; `None` under one-row leaves, which open
    /// one point.
    pub p0_sym: Option<Ext>,
    /// `υ` (or `x_r`). Not Merkle-checked here and not hinted: it is the point
    /// the authenticated opening was folded at.
    pub point: Felt,
    /// `−υ`, needed only by the row-pair zero-fold shape; `None` under one row.
    pub point_sym: Option<Felt>,
    /// The query index low-to-high, `shape.index_bits()` of them — the cells
    /// the trace walk consumed.
    pub bits: &'a [Bit],
}

impl FriQuery<'_> {
    /// `p₀(−υ)` — a row-pair shape's.
    fn p0_sym(&self) -> Ext {
        self.p0_sym
            .expect("a row-pair FRI query carries the symmetric DEEP value")
    }
}

/// The arenas one sub-proof's FRI verification reads, in declaration order.
pub struct FriArenas {
    /// Two words per committed layer root, in fold order.
    pub roots: ArenaId,
    /// `ζ₀ .. ζ_C`, one word each. Empty when nothing folds.
    pub zetas: ArenaId,
    /// The terminal polynomial's coefficients, low-to-high.
    pub coeffs: ArenaId,
    /// Per query, per committed layer: the symmetric evaluation, then the
    /// sibling digests (two words per level).
    pub queries: ArenaId,
    /// Per capped committed layer, its `2^c` cap digests — declared only when
    /// the format caps some layer ([`FriShape::cap_words`] `> 0`).
    pub caps: Option<ArenaId>,
}

/// Declare the FRI arenas and hoist everything a query does not depend on.
pub fn declare_fri(
    b: &mut LfmBuilder,
    shape: FriShape,
    num_queries: usize,
) -> (FriArenas, FriCommitments) {
    shape.check();
    assert!(num_queries > 0, "a proof carries at least one query");
    let c = shape.num_committed();
    let num_zetas = shape.num_zetas();

    let roots = b.declare_arena(edsl::digest_words(b) * c as u32);
    let zetas = b.declare_arena(num_zetas as u32);
    let coeffs = b.declare_arena(shape.num_terminal_coeffs() as u32);
    let queries =
        b.declare_arena((num_queries * shape.query_words(edsl::digest_words(b) as usize)) as u32);
    let cap_words = shape.cap_words(edsl::digest_words(b) as usize);
    let caps = (cap_words > 0).then(|| b.declare_arena(cap_words as u32));

    let mut layers: Vec<LayerCommitment> = (0..c)
        .map(|i| LayerCommitment::hint(b, roots, edsl::digest_words(b) * i as u32))
        .collect();
    if let Some(caps) = caps {
        hint_layer_caps(b, shape, caps, &mut layers);
    }
    let zeta_cells: Vec<Ext> = (0..num_zetas as u32)
        .map(|i| b.hint_word(zetas, i).as_ext())
        .collect();
    let coeff_cells: Vec<Ext> = (0..shape.num_terminal_coeffs() as u32)
        .map(|i| b.hint_word(coeffs, i).as_ext())
        .collect();

    (
        FriArenas {
            roots,
            zetas,
            coeffs,
            queries,
            caps,
        },
        FriCommitments::new(b, shape, layers, zeta_cells, coeff_cells),
    )
}

/// Hint one query's layer openings out of the query arena.
pub fn hint_layer_openings(
    b: &mut LfmBuilder,
    shape: FriShape,
    arenas: &FriArenas,
    query: usize,
) -> Vec<LayerOpening> {
    hint_layer_openings_from(b, shape, arenas.queries, query)
}

/// Hint openings into the caller's query arena. Roots, challenges and terminal coefficients come
/// from the transcript in assembled verifiers.
pub fn hint_layer_openings_from(
    b: &mut LfmBuilder,
    shape: FriShape,
    arena: ArenaId,
    query: usize,
) -> Vec<LayerOpening> {
    let stride = shape.query_words(edsl::digest_words(b) as usize);
    let mut cursor = (query * stride) as u32;
    let openings: Vec<LayerOpening> = (0..shape.num_committed())
        .map(|layer| {
            let values: Vec<Ext> = (0..shape.layer_values(layer))
                .map(|_| {
                    let v = b.hint_word(arena, cursor).as_ext();
                    cursor += 1;
                    v
                })
                .collect();
            let siblings: Vec<WrapDigest> = (0..shape.layer_path_len(layer))
                .map(|_| {
                    // The stride follows the DIGEST's width, not a literal.
                    let d = edsl::hint_digest(b, arena, cursor);
                    cursor += edsl::digest_words(b);
                    d
                })
                .collect();
            LayerOpening { values, siblings }
        })
        .collect();
    assert_eq!(
        cursor as usize,
        (query + 1) * stride,
        "the emitter's cursor must agree with the declared query stride"
    );
    openings
}

/// Evaluate the terminal polynomial by Horner on its low-to-high coefficients.
fn emit_terminal_eval(b: &mut LfmBuilder, fri: &FriCommitments, x: Felt) -> Ext {
    edsl::horner_ext(b, x.as_ext(), &fri.coeffs)
}

/// Fold the query, authenticate the layers and assert the terminal value in the program. At
/// `total_folds = C` the host's bit-reversed terminal index identifies `υ^(2^C)` on the folded
/// coset. Evaluate the polynomial there directly, avoiding a dynamic select tree over the terminal
/// codeword. This ties the terminal point to the authenticated query point. When no folds run,
/// check both `υ` and `−υ` in the row-pair path.
pub fn emit_query_fri(
    b: &mut LfmBuilder,
    shape: FriShape,
    fri: &FriCommitments,
    q: &FriQuery<'_>,
    openings: &[LayerOpening],
) -> Ext {
    let c = shape.num_committed();
    assert_eq!(
        b.wrap_hash().arity(),
        shape.arity(),
        "the builder hashes the layer trees the shape describes"
    );
    assert_eq!(
        q.bits.len(),
        shape.index_bits(),
        "the FRI leg reads suffixes of the trace walk's own decomposition, so \
         it needs all of its index bits (log2(lde) − 1 for row pairs, log2(lde) \
         for one row)"
    );
    assert_eq!(fri.layers.len(), c, "one commitment per committed layer");
    assert_eq!(openings.len(), c, "one opening per committed layer");
    for (i, layer) in fri.layers.iter().enumerate() {
        assert_eq!(
            layer.cap_height(),
            shape.layer_cap(i),
            "layer {i} is capped at the shape's height"
        );
    }
    assert_eq!(
        fri.coeffs.len(),
        shape.num_terminal_coeffs(),
        "the terminal polynomial carries 2^effective_k coefficients"
    );

    assert_eq!(
        q.p0_sym.is_none(),
        shape.one_row(),
        "a one-row query opens ONE point, a row-pair query two"
    );
    assert_eq!(q.point_sym.is_none(), shape.one_row());

    if shape.total_folds() == 0 {
        assert!(
            fri.zetas.is_empty(),
            "a codeword that never folds draws no folding challenge"
        );
        // One row: the terminal codeword IS the DEEP codeword and
        // `terminal[r] == DEEP(x_r)` is the whole check (host
        // `verify_query_groups`); row pairs check both points.
        let at = emit_terminal_eval(b, fri, q.point);
        b.assert_eq_ext(at, q.p0);
        if let (Some(p0_sym), Some(point_sym)) = (q.p0_sym, q.point_sym) {
            let at_sym = emit_terminal_eval(b, fri, point_sym);
            b.assert_eq_ext(at_sym, p0_sym);
        }
        return q.p0;
    }
    assert_eq!(
        fri.zetas.len(),
        shape.num_zetas(),
        "folds exceed committed layers by one (row pairs), equal them (one row)"
    );

    // `υ⁻¹`, once. Production batch-inverts across queries and REJECTS on a
    // zero point (`verifier.rs:465`, fails closed on a malformed index); the
    // machine's `Div` errors on a zero divisor, which is the same disposition —
    // an unprovable program rather than a wrong answer.
    let one = b.felt_const(FE::one());
    let inv = b.div(one, q.point);

    if shape.one_row() {
        // For one-row leaves, layer zero is the DEEP codeword. Require `group₀[slot] == DEEP(x_r)`
        // before folding. This ties FRI to the authenticated trace opening.
        assert_eq!(
            fri.zeta_powers.len(),
            c,
            "the challenge powers are hoisted once per committed layer"
        );
        let mut v = q.p0;
        let mut y_inv = inv;
        for (j, opening) in openings.iter().enumerate() {
            (v, y_inv) = emit_group_layer(
                b,
                shape,
                j,
                &fri.layers[j],
                &fri.zeta_powers[j],
                v,
                y_inv,
                opening,
                q.bits,
            );
        }
        return emit_terminal_check(b, shape, fri, q.point, v);
    }

    // Fold 0 consumes the DEEP pair and authenticates nothing: there is no
    // layer under it, which is why `zetas` is one longer than `layers`.
    let mut v = edsl::fri_fold(b, q.p0, q.p0_sym(), fri.zetas[0], inv);

    // Square the point once per layer. For odd slots the signs of `x⁻¹` and `v − sym` cancel, so
    // parity only chooses the leaf byte order.
    if shape.is_legacy() {
        let mut inv_pow = inv;
        for (i, opening) in openings.iter().enumerate() {
            (v, inv_pow) = emit_pair_layer(
                b,
                i,
                &fri.layers[i],
                fri.zetas[i + 1],
                v,
                inv_pow,
                opening,
                q.bits,
            );
        }
    } else {
        // The group encoding (S3): committed layer `j` opens a whole coset of
        // `2^{d_j}` values. `y⁻¹` at committed layer 0 is `υ^{−2}`, and each
        // layer hands the next its own point (`x_g^{2^d}`).
        assert_eq!(
            fri.zeta_powers.len(),
            c,
            "the challenge powers are hoisted once per committed layer"
        );
        let mut y_inv = b.mul(inv, inv);
        for (j, opening) in openings.iter().enumerate() {
            (v, y_inv) = emit_group_layer(
                b,
                shape,
                j,
                &fri.layers[j],
                &fri.zeta_powers[j],
                v,
                y_inv,
                opening,
                q.bits,
            );
        }
    }

    emit_terminal_check(b, shape, fri, q.point, v)
}

/// `x = υ^(2^total_folds)`: where the fold chain has arrived, and the terminal
/// codeword's point at position `iota >> C` (`r >> total_folds` under one row
/// — the same point, since `x_r` IS the query point at layer 0). See
/// [`emit_query_fri`]'s doc comment. Asserts `P(x) == v` and returns `v`.
fn emit_terminal_check(
    b: &mut LfmBuilder,
    shape: FriShape,
    fri: &FriCommitments,
    point: Felt,
    v: Ext,
) -> Ext {
    let mut x = point;
    for _ in 0..shape.total_folds() {
        x = b.mul(x, x);
    }
    let at = emit_terminal_eval(b, fri, x);
    b.assert_eq_ext(at, v);
    v
}

/// One committed layer under TODAY's pair encoding (`FriShape::is_legacy`):
/// the opening carries the sibling value only. With the query's value `v` at
/// this layer and `x⁻¹` of its point one layer up (`inv_pow`), order the pair
/// by the parity bit `bits[layer]`, hash it as the leaf, authenticate it at the
/// tree's leaf index `bits[layer + 1..]`, square the point and fold with
/// `zeta`. Returns `(v, inv_pow)` at the next layer. The rows it emits are
/// `stark::fri::schedule::fri_pair_layer_rows` (pinned in `fri_group_tests`).
#[allow(clippy::too_many_arguments)]
pub fn emit_pair_layer(
    b: &mut LfmBuilder,
    layer: usize,
    commitment: &LayerCommitment,
    zeta: Ext,
    v: Ext,
    inv_pow: Felt,
    opening: &LayerOpening,
    bits: &[Bit],
) -> (Ext, Felt) {
    assert_eq!(opening.values.len(), 1, "a pair layer opens its sibling");
    let sym = opening.values[0];
    // `if index % 2 == 1 { [sym, v] } else { [v, sym] }` (`verifier.rs:637`)
    // — the even codeword slot leads. `select(bit, l, r)` returns `(l, r)`
    // at 0 and `(r, l)` at 1, so this IS that conditional.
    let (first, second) = b.select(bits[layer], v.as_cell(), sym.as_cell());
    let leaf = sub_proof::emit_leaf_hash(b, FRI_LEAF_GROUP, &[first, second]);
    // `bits[layer+1..]` is this layer tree's whole leaf index; a cap walks its
    // low bits and muxes the top ones.
    commitment.authenticate(b, leaf, &bits[layer + 1..], &opening.siblings);

    // `evaluation_point_vec[i] = υ^(−2^(i+1))` — `inv.square()` then one
    // squaring per layer (`verifier.rs:692-697`).
    let inv_pow = b.mul(inv_pow, inv_pow);
    (edsl::fri_fold(b, v, sym, zeta, inv_pow), inv_pow)
}

/// The program constants of one group fold of exponent `d`, in
/// the host verifier's own terms (`fri::group::group_fold`, whose table is
/// `ω_{2^d}^t` for `ω_{2^d} = get_primitive_root_of_unity(d)`):
///
/// - `slot[ℓ] = ω_{2^d}^{2^{d−1−ℓ}}`, so `x_g⁻¹ = y⁻¹·Π_ℓ slot[ℓ]^{s_ℓ}
///   = y⁻¹·ω_{2^d}^{br_d(s)}` for the slot `s` (bits `s_ℓ`, low first);
/// - `kappa[ℓ][j] = ω_{2^d}^{−2^ℓ·br_{d−ℓ−1}(j)}`: fold level `ℓ`'s pair `j`
///   sits at `(X, −X)` with `X⁻¹ = x_g^{−2^ℓ}·kappa[ℓ][j]` (`kappa[ℓ][0] = 1`).
fn group_fold_constants(d: u32) -> (Vec<FE>, Vec<Vec<FE>>) {
    use math::fft::bit_reversing::reverse_index;
    use math::field::traits::IsFFTField;

    let n = 1usize << d;
    let w = <crate::tables::types::GoldilocksField as IsFFTField>::get_primitive_root_of_unity(
        u64::from(d),
    )
    .expect("2^d divides the two-adicity for d <= DMAX");
    let pow = |e: usize| w.pow(e as u64);
    let slot = (0..d as usize)
        .map(|l| pow(1 << (d as usize - 1 - l)))
        .collect();
    let kappa = (0..d as usize)
        .map(|l| {
            let half = n >> (l + 1);
            (0..half)
                .map(|j| {
                    let br = if half > 1 {
                        reverse_index(j, half as u64)
                    } else {
                        0
                    };
                    pow((n - (br << l)) % n)
                })
                .collect()
        })
        .collect();
    (slot, kappa)
}

// The load-bearing test of the slot check (the in-guest M1): a test build can
// emit without it and watch a moved `p₀` execute. Production has no switch.
#[cfg(test)]
thread_local! {
    pub(super) static SKIP_SLOT_CHECK: core::cell::Cell<bool> =
        const { core::cell::Cell::new(false) };
}

#[inline]
fn skip_slot_check() -> bool {
    #[cfg(test)]
    {
        SKIP_SLOT_CHECK.with(|c| c.get())
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// `values[slot]` for the slot's bits, LOW first: a balanced mux of
/// `2^d − 1` `Select`s over ext cells, pairs `(2t, 2t + 1)` level by level.
fn emit_value_mux(b: &mut LfmBuilder, values: &[Ext], slot_bits: &[Bit]) -> Ext {
    assert_eq!(
        values.len(),
        1usize << slot_bits.len(),
        "one mux level per slot bit"
    );
    let mut level: Vec<Cell> = values.iter().map(|v| v.as_cell()).collect();
    for bit in slot_bits {
        let mut next = Vec::with_capacity(level.len() / 2);
        for pair in level.chunks_exact(2) {
            next.push(b.select(*bit, pair[0], pair[1]).0);
        }
        level = next;
    }
    level[0].as_ext()
}

/// Select the group slot from the next `d` query bits and assert it equals the previous fold's
/// value. Hash the entire group in position order and authenticate it using the remaining high
/// bits.
///
/// Recover the inverse at the group start using the same slot. Fold the group's `d` levels with
/// successive squared challenges and inverse points, returning the next value and inverse. The slot
/// check binds the authenticated leaf to the fold chain.
#[allow(clippy::too_many_arguments)]
pub fn emit_group_layer(
    b: &mut LfmBuilder,
    shape: FriShape,
    layer: usize,
    commitment: &LayerCommitment,
    zeta_powers: &[Ext],
    v: Ext,
    y_inv: Felt,
    opening: &LayerOpening,
    bits: &[Bit],
) -> (Ext, Felt) {
    let d = shape.layer_fold(layer);
    let g = shape.layer_bit_offset(layer);
    let n = 1usize << d;
    assert_eq!(opening.values.len(), n, "a group layer opens 2^d values");
    assert_eq!(
        zeta_powers.len(),
        d as usize,
        "one challenge power per fold level"
    );
    assert_eq!(
        bits.len() - (g + d as usize),
        shape.layer_depth(layer),
        "the tree's leaf index is what is left of the query after the slot"
    );
    let slot_bits = &bits[g..g + d as usize];

    // (1) the slot check.
    let v_slot = emit_value_mux(b, &opening.values, slot_bits);
    if !skip_slot_check() {
        b.assert_eq_ext(v_slot, v);
    }

    // (2) the group is the leaf.
    let cells: Vec<Cell> = opening.values.iter().map(|x| x.as_cell()).collect();
    let leaf = sub_proof::emit_leaf_hash(
        b,
        GroupShape {
            num_columns: n / 2,
            is_ext: true,
        },
        &cells,
    );
    commitment.authenticate(b, leaf, &bits[g + d as usize..], &opening.siblings);

    // (3) the group fold.
    let (slot_factors, kappa) = group_fold_constants(d);
    let mut xinv = y_inv;
    for (bit, factor) in slot_bits.iter().zip(&slot_factors) {
        let one = b.felt_const(FE::one());
        let f = b.felt_const(*factor);
        let (chosen, _) = b.select(*bit, one.as_cell(), f.as_cell());
        xinv = b.mul(xinv, Felt(chosen.0));
    }
    let mut vals = opening.values.clone();
    for (l, zeta) in zeta_powers.iter().enumerate() {
        let half = vals.len() / 2;
        let scaled = (half > 2).then(|| b.emul_base(*zeta, xinv));
        let mut next = Vec::with_capacity(half);
        for j in 0..half {
            let (lo, hi) = (vals[2 * j], vals[2 * j + 1]);
            let folded = match scaled {
                Some(zx) => {
                    let k = b.felt_const(kappa[l][j]);
                    edsl::fri_fold(b, lo, hi, zx, k)
                }
                None => {
                    let x = if j == 0 {
                        xinv
                    } else {
                        let k = b.felt_const(kappa[l][j]);
                        b.mul(xinv, k)
                    };
                    edsl::fri_fold(b, lo, hi, *zeta, x)
                }
            };
            next.push(folded);
        }
        vals = next;
        xinv = b.mul(xinv, xinv);
    }
    (vals[0], xinv)
}

/// Feed the DEEP values, point and bits from [`super::sub_proof::emit_sub_proof_with_bits`]
/// directly into FRI so the terminal checks stay tied to the authenticated openings.
pub fn emit_sub_proof_with_fri(
    b: &mut LfmBuilder,
    sub: &super::sub_proof::SubProofShape,
    shape: FriShape,
    num_queries: usize,
) -> (super::sub_proof::SubProofArenas, FriArenas, Vec<Ext>) {
    assert_eq!(
        sub.log2_lde_length, shape.log2_lde_length,
        "both legs verify the same sub-proof over the same LDE domain"
    );
    assert_eq!(
        sub.merkle_depth,
        shape.index_bits(),
        "the FRI layers consume suffixes of the trace walk's decomposition, so \
         the two shapes must agree about how long it is"
    );
    assert_eq!(
        shape.num_queries, num_queries,
        "the query count is one shape, declared once"
    );
    assert_eq!(
        sub.layout,
        shape.leaf_layout(),
        "both legs verify one table at one leaf layout"
    );

    let (sub_arenas, queries) = super::sub_proof::emit_sub_proof_with_bits(b, sub, num_queries);
    let (fri_arenas, fri) = declare_fri(b, shape, num_queries);

    let terminal = queries
        .iter()
        .enumerate()
        .map(|(i, out)| {
            let openings = hint_layer_openings(b, shape, &fri_arenas, i);
            emit_query_fri(
                b,
                shape,
                &fri,
                &FriQuery {
                    p0: out.deep,
                    p0_sym: out.deep_sym,
                    point: out.point,
                    point_sym: out.point_sym,
                    bits: &out.bits,
                },
                &openings,
            )
        })
        .collect();

    (sub_arenas, fri_arenas, terminal)
}
