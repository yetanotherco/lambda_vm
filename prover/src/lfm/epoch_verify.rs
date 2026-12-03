//! One sub-proof VERIFIED — the legs hung off the Fiat-Shamir spine.
//!
//! [`super::epoch`] replays production's challenge derivation and hands back
//! [`TableChallenges`]; every leg built so far took those same challenges as
//! arena words instead. This module is where the two meet: it takes the cells
//! the spine absorbed and the challenges the spine derived, and emits the four
//! checks a real verifier performs on one sub-proof.
//!
//! ```text
//!   spine gives                     leg consumes
//!   -----------                     ------------
//!   ood_current / ood_next  ──────► the reconstructed grid: constraints AND DEEP
//!   parts                   ──────► the quotient's claimed value AND DEEP's h_sum
//!   z                       ──────► the zerofier's ζ AND DEEP's row points
//!   beta                    ──────► the β-power fold
//!   gamma                   ──────► the DEEP batching challenge
//!   zetas                   ──────► the FRI fold chain
//!   iota_bits               ──────► the Merkle walk, the query point, the FRI walk
//!   contribution (L)        ──────► the table offset AND the LogUp closure
//!   every ROOT              ──────► the authentication compare
//! ```
//!
//! Nothing in that table is hinted twice. The roots arrive as
//! [`super::epoch::RootCells`] and become [`GroupCommitment`]s through
//! `from_lanes`, the OOD blocks become one grid through
//! [`super::epoch::emit_reconstruct_ood`], and the query index never exists as a
//! felt. What the arenas still carry, per sub-proof, is exactly the data a real
//! proof carries and a verifier cannot derive: the opened row pairs, the Merkle
//! paths, and the FRI layers' symmetric evaluations.
//!
//! ## What this module cannot see
//!
//! It verifies ONE sub-proof. It says nothing about the epoch's statement, about
//! Phase A, or about the LogUp closure across tables — those are the spine's and
//! [`super::logup`]'s. It also does not check the preprocessed commitments
//! against anything: production takes them from the AIR, and where they come
//! from in the assembled machine is [`TableInputs`]' caller's problem (assembly
//! ledger entry 7).

use crate::tables::types::{FE, FEE};

use super::builder::{Ext, LfmBuilder};
use super::constraints::{
    Analysis, BoundaryTerm, OodOperands, QuotientShape, emit_alpha_powers, emit_analyzed,
    emit_quotient, emit_table_offset,
};
use super::deep::{DeepInvariants, emit_deep_invariants_bound};
use super::edsl::WrapHash;
use super::epoch::{RootCells, TableAbsorbs, TableChallenges, emit_reconstruct_ood};
use super::fri::{
    FriCommitments, FriQuery, FriShape, LayerCommitment, emit_query_fri, hint_layer_openings_from,
};
use super::instr::ArenaId;
use super::sub_proof::{GroupCommitment, GroupOpening, SubProofShape, emit_query_from_bits};

/// Derive shape from the AIR and proof options. Supply public-input-dependent boundary constraints
/// via [`boundary_terms`].
#[derive(Clone, Debug)]
pub struct TableVerifyShape {
    /// The trace/opening shape: DEEP columns, the committed groups, the tree
    /// depth and the LDE domain.
    pub sub: SubProofShape,
    /// The FRI shape, which must describe the same LDE domain.
    pub fri: FriShape,
    /// The zerofier, the part count and the boundary constraints.
    pub quotient: QuotientShape,
    /// Where the aux columns start in a full-width `[main | aux]` row.
    pub main_width: usize,
    /// `AIR::max_bus_elements()` — how long the α-power chain is. Zero for an
    /// AIR with no aux trace, which has no `Op::AlphaPow` to resolve.
    pub num_alpha_powers: usize,
    /// Queries the sub-proof carries.
    pub num_queries: usize,
}

impl TableVerifyShape {
    /// Each `Op::Var` reads the first row of a frame step. Constraints read every `step_size`-th
    /// OOD row and DEEP reads the whole grid.
    pub fn num_frame_steps(&self) -> usize {
        self.sub.deep.num_eval_points / self.sub.deep.step_size
    }

    fn check(&self) {
        assert_eq!(
            self.sub.log2_lde_length, self.fri.log2_lde_length,
            "both legs verify one sub-proof over one LDE domain"
        );
        assert_eq!(
            self.sub.merkle_depth,
            self.fri.index_bits(),
            "the FRI layers consume suffixes of the trace walk's decomposition"
        );
        assert_eq!(
            self.sub.layout,
            self.fri.leaf_layout(),
            "the trace trees and the FRI chain verify one table at one leaf layout"
        );
        assert_eq!(
            self.fri.num_queries, self.num_queries,
            "the query count is one shape, declared once"
        );
        assert_eq!(
            self.sub.deep.num_composition_parts, self.quotient.num_composition_parts,
            "the part count is one shape: DEEP folds the same parts the quotient \
             Horner claims"
        );
        assert_eq!(
            self.sub.deep.log2_trace_length, self.quotient.log2_trace_length,
            "the trace length is one shape"
        );
        assert_eq!(
            self.num_frame_steps() * self.sub.deep.step_size,
            self.sub.deep.num_eval_points,
            "the OOD grid is a whole number of frame steps"
        );
        assert!(
            self.main_width <= self.sub.deep.num_total_cols,
            "the aux columns start inside the row"
        );
        self.check_caps();
    }

    /// Arena words this sub-proof's trace openings occupy, at `digest_words`
    /// per sibling digest — the builder's width on the machine side, the host's
    /// on the host side (see `SubProofShape::query_words`).
    pub fn opening_words(&self, digest_words: usize) -> usize {
        self.num_queries * self.sub.opening_words(digest_words)
    }

    /// Arena words this sub-proof's FRI openings occupy, at `digest_words` per
    /// sibling digest.
    pub fn fri_words(&self, digest_words: usize) -> usize {
        self.num_queries * self.fri.query_words(digest_words)
    }

    /// Arena words this sub-proof's Merkle caps occupy, once per sub-proof:
    /// the committed matrices' caps (group order), then the committed FRI
    /// layers' (layer order). Zero at the default format.
    pub fn cap_words(&self, digest_words: usize) -> usize {
        self.sub.cap_words(digest_words) + self.fri.cap_words(digest_words)
    }

    fn check_caps(&self) {
        assert_eq!(
            self.sub.arity,
            self.fri.arity(),
            "the trace trees and the FRI layer trees are one configuration's"
        );
        assert_eq!(
            self.sub.trace_cap,
            stark::merkle_caps::StarkCaps::tree_cap_height(
                self.fri.trees.cap_policy(self.fri.format.merkle_cap),
                self.num_queries,
                self.sub.merkle_depth,
                self.sub.arity,
            ),
            "the trace trees' cap is the configuration's, at their depth and query count"
        );
    }

    /// Derive the verification shape and constraint analysis from the AIR and options. The AIR's
    /// degree bound fixes the part count. Reject non-power-of-two traces and tree heights
    /// inconsistent with `StarkCaps`.
    pub fn derive(
        air: &super::epoch::DynVmAir<'_>,
        trace_length: usize,
    ) -> Result<(Self, Analysis), String> {
        Self::derive_with(air, trace_length, stark::config::TreeGeometry::BINARY)
    }

    /// [`Self::derive`] for a sub-proof committed under a configuration of
    /// `trees` (its arity and arity-4 cap, `TreeGeometry::of::<H>()`): the
    /// tree heights and path shapes that configuration's prover lays out, and
    /// the host's `StarkCaps` under it as the cross-check.
    pub fn derive_with(
        air: &super::epoch::DynVmAir<'_>,
        trace_length: usize,
        trees: stark::config::TreeGeometry,
    ) -> Result<(Self, Analysis), String> {
        use stark::verifier::IsStarkVerifier;
        if !trace_length.is_power_of_two() {
            return Err(format!("trace length {trace_length} is not a power of two"));
        }
        let opts = air.options();
        let layout = stark::verifier::Verifier::<
            crate::tables::types::GoldilocksField,
            crate::tables::types::GoldilocksExtension,
            (),
        >::ood_layout(air);
        let artifact = stark::constraint_ir::ConstraintArtifact::capture(air);

        let (main_width, aux_width) = air.trace_layout();
        let num_total_cols = main_width + aux_width;
        let num_precomputed = if air.is_preprocessed() {
            air.num_precomputed_columns()
        } else {
            0
        };
        let log2_trace_length = trace_length.trailing_zeros();
        let log2_lde_length = log2_trace_length + (opts.blowup_factor as usize).trailing_zeros();
        let num_parts = air.composition_poly_degree_bound(trace_length) / trace_length;

        // The trace matrices in DEEP column order — precomputed, main, aux.
        let mut trace_groups = Vec::new();
        if num_precomputed > 0 {
            trace_groups.push(super::sub_proof::GroupShape {
                num_columns: num_precomputed,
                is_ext: false,
            });
        }
        trace_groups.push(super::sub_proof::GroupShape {
            num_columns: main_width - num_precomputed,
            is_ext: false,
        });
        if aux_width > 0 {
            trace_groups.push(super::sub_proof::GroupShape {
                num_columns: aux_width,
                is_ext: true,
            });
        }
        let deep = super::deep::DeepShape {
            step_size: layout.step_size(),
            num_eval_points: artifact.shape.transition_offsets.len() * layout.step_size(),
            num_total_cols,
            next_row_cols: layout.next_row_cols().to_vec(),
            num_composition_parts: num_parts,
            log2_trace_length,
            commit_ood: None,
        };

        // The table's leaf layout (S2): the host prover's and verifier's own
        // per-table resolution.
        let leaf_layout = stark::leaf_layout::table_leaf_layout(air, trace_length);
        let merkle_depth = leaf_layout.tree_depth(log2_lde_length as usize);
        let sub = SubProofShape {
            deep,
            trace_groups,
            merkle_depth,
            log2_lde_length,
            coset_offset: FE::from(opts.coset_offset),
            trace_cap: stark::merkle_caps::StarkCaps::tree_cap_height(
                trees.cap_policy(opts.format.merkle_cap),
                opts.fri_number_of_queries,
                merkle_depth,
                trees.arity,
            ),
            arity: trees.arity,
            layout: leaf_layout,
        };
        let has_aux_trace = air.has_aux_trace();
        let shape = Self {
            quotient: QuotientShape {
                log2_trace_length,
                num_composition_parts: num_parts,
                boundary: boundary_terms(has_aux_trace, num_total_cols),
            },
            fri: FriShape::for_layout(opts, log2_lde_length, leaf_layout).with_trees(trees),
            main_width,
            num_alpha_powers: if has_aux_trace {
                artifact.shape.max_bus_elements as usize
            } else {
                0
            },
            num_queries: opts.fri_number_of_queries,
            sub,
        };

        // The cap heights: these shapes' against the host's own `StarkCaps`, so
        // the two sides derive every tree's height and depth from one function.
        let host = stark::merkle_caps::StarkCaps::for_options_with(
            opts,
            log2_lde_length as usize,
            leaf_layout.is_one_row(),
            trees,
        )
        .map_err(|e| format!("a format the host does not lay out: {e:?}"))?;
        let fri_agrees = host.fri.len() == shape.fri.num_committed()
            && host
                .fri_depths
                .iter()
                .zip(&host.fri)
                .enumerate()
                .all(|(i, (&d, &c))| d == shape.fri.layer_depth(i) && c == shape.fri.layer_cap(i));
        if host.trace_depth != shape.sub.merkle_depth
            || host.trace != shape.sub.trace_cap
            || !fri_agrees
        {
            return Err("the legs' tree heights differ from the host's StarkCaps".to_string());
        }
        Ok((shape, super::constraints::analyze(&artifact)))
    }
}

impl TableVerifyShape {
    /// This shape for a sub-proof of a bound proof (`stark::commit_ood`): its
    /// DEEP carries the answers of `air`'s answered columns. Every LFM proof
    /// is bound; a VM epoch's sub-proofs are not.
    pub fn with_commit_ood(mut self, air: &super::epoch::DynVmAir<'_>) -> Self {
        let cols = stark::commit_ood::answered_columns(air);
        self.sub.deep.commit_ood = (!cols.is_empty()).then_some(super::deep::CommitOodCols {
            first: cols.start,
            count: cols.len(),
        });
        self
    }

    /// The answers this sub-proof's Phase A absorbs: zero when unbound.
    pub fn num_answers(&self) -> usize {
        self.sub.deep.commit_ood.map_or(0, |c| c.count)
    }
}

/// The preprocessed root the host verifier takes for `air` over `trace_length`
/// rows: `precomputed_commitment_for` the table's resolved leaf layout (S2 — a
/// layout with no root is `None`, never the other layout's root). A verifier
/// constant: never the proof's copy.
pub fn layout_precomputed_commitment<PI>(
    air: &dyn stark::traits::AIR<
        Field = crate::tables::types::GoldilocksField,
        FieldExtension = crate::tables::types::GoldilocksExtension,
        PublicInputs = PI,
    >,
    trace_length: usize,
) -> Option<stark::config::Commitment> {
    air.precomputed_commitment_for(stark::leaf_layout::table_leaf_layout(air, trace_length))
}

/// Query verification arenas in declaration order. Challenges, roots and claimed values arrive as
/// the same cells used in the transcript.
#[derive(Clone, Copy, Debug)]
pub struct TableQueryArenas {
    /// Per query, per group: the row-pair values then the sibling digests
    /// (`edsl::digest_words` per level). NO index word — the index is the
    /// transcript's.
    pub openings: ArenaId,
    /// Per query, per committed FRI layer: the symmetric evaluation then the
    /// sibling digests.
    pub fri: ArenaId,
    /// The sub-proof's Merkle caps ([`TableVerifyShape::cap_words`]), declared
    /// only when the format caps some tree — so the default format's arena
    /// schema, program and program id are today's.
    pub caps: Option<ArenaId>,
}

/// Declare the query arenas for one sub-proof.
pub fn declare_table_arenas(b: &mut LfmBuilder, shape: &TableVerifyShape) -> TableQueryArenas {
    let digest_words = super::edsl::digest_words(b) as usize;
    let openings = b.declare_arena(shape.opening_words(digest_words) as u32);
    let fri = b.declare_arena(shape.fri_words(digest_words) as u32);
    let cap_words = shape.cap_words(digest_words);
    TableQueryArenas {
        openings,
        fri,
        caps: (cap_words > 0).then(|| b.declare_arena(cap_words as u32)),
    }
}

/// The cells one sub-proof's verification takes from OUTSIDE its own arenas.
pub struct TableInputs<'a> {
    /// Use the AIR's `precomputed_commitment_for(layout)` value from Phase A. A proof-provided copy
    /// could disagree with the commitment that fixed the challenge.
    pub precomputed_root: Option<&'a RootCells>,
    /// The main trace root — the cells Phase A absorbed.
    pub main_root: &'a RootCells,
    /// The shared LogUp challenges, sampled once in Phase A and passed to every
    /// table (`verifier.rs:1216-1227`). Never per-table.
    pub rap_challenges: &'a [Ext],
    /// A bound sub-proof's commitment-time point `z0` and its answers — the
    /// cells Phase A drew and absorbed, never a second hint. Present exactly
    /// when the shape answers.
    pub commit_ood: Option<(Ext, &'a [Ext])>,
}

/// What one sub-proof's verification produced, for the epoch to compose.
pub struct TableVerifyOutput {
    /// The recomputed composition at `z`, asserted equal to the claimed Horner
    /// inside the program.
    pub composition: Ext,
    /// Per query, the FRI terminal value the chain arrived at.
    pub fri_terminal: Vec<Ext>,
    /// The per-sub-proof DEEP invariants, exposed so a test can publish them.
    pub deep: DeepInvariants,
}

/// Pass the fork's [`super::epoch::emit_table_challenges`] output and the same absorbed cells.
/// Rebuilding the inputs from hints could decouple the checks from the transcript.
pub fn emit_table_verification(
    b: &mut LfmBuilder,
    shape: &TableVerifyShape,
    analysis: &Analysis,
    challenges: &TableChallenges,
    absorbs: &TableAbsorbs<'_>,
    inputs: &TableInputs<'_>,
    arenas: &TableQueryArenas,
) -> TableVerifyOutput {
    shape.check();
    assert_eq!(
        challenges.iota_bits.len(),
        shape.num_queries,
        "one index per query"
    );

    // ---- the OOD grid, from the two blocks the transcript absorbed.
    let grid = emit_reconstruct_ood(b, &shape.sub.deep, absorbs.ood_current, absorbs.ood_next);

    // ---- the LogUp uniforms, DERIVED (never hinted): the α powers from the one
    // α Phase A sampled, and the per-row offset from the one `L` this table's
    // fork absorbed and the closure sums.
    let alpha_powers = if shape.num_alpha_powers > 0 {
        let alpha = inputs
            .rap_challenges
            .get(stark::lookup::LOGUP_CHALLENGE_ALPHA)
            .copied()
            .expect("an AIR with bus elements has the shared LogUp challenges");
        emit_alpha_powers(b, alpha, shape.num_alpha_powers)
    } else {
        Vec::new()
    };
    let table_offset = match absorbs.contribution {
        Some(l) => emit_table_offset(b, l, shape.quotient.log2_trace_length),
        // An AIR with no bus contribution has no `Op::TableOffset` to resolve;
        // the pooled zero is a placeholder the lowering never reads. It is a
        // program constant, so a prover cannot reach it either way.
        None => b.felt_const(FE::zero()).as_ext(),
    };

    // The constraint program indexes FRAME STEPS; DEEP folds every grid row.
    // Both views are of the one grid above, which is what makes the two legs
    // agree by construction rather than by the host filling two arenas alike.
    let steps = frame_step_view(&grid, shape.sub.deep.step_size);
    assert_eq!(
        steps.len(),
        shape.num_frame_steps(),
        "the strided view must have one entry per frame step"
    );
    let ood = OodOperands {
        steps,
        main_width: shape.main_width,
        rap_challenges: inputs.rap_challenges.to_vec(),
        alpha_powers,
        table_offset,
    };

    // ---- (1) the constraint evaluation and (2) the quotient check.
    let evals = emit_analyzed(b, analysis, &ood);
    let q = emit_quotient(
        b,
        &shape.quotient,
        &ood,
        challenges.z,
        challenges.beta,
        &evals,
        absorbs.parts,
    );
    b.assert_eq_ext(q.claimed, q.composition);

    // ---- (3) DEEP, over the same grid and the same parts.
    let inv = emit_deep_invariants_bound(
        b,
        &shape.sub.deep,
        challenges.gamma,
        challenges.z,
        &grid,
        absorbs.parts,
        inputs.commit_ood,
    );

    // ---- the committed matrices, in DEEP column order then the parts.
    let groups = shape.sub.groups();
    let mut commitments: Vec<GroupCommitment> = Vec::with_capacity(groups.len());
    let push = |root: &RootCells, out: &mut Vec<GroupCommitment>| {
        let g = groups[out.len()];
        out.push(GroupCommitment::from_lanes(root.lanes.clone(), g));
    };
    if let Some(prep) = inputs.precomputed_root {
        push(prep, &mut commitments);
    }
    push(inputs.main_root, &mut commitments);
    if let Some(aux) = absorbs.aux_root {
        push(aux, &mut commitments);
    }
    push(absorbs.composition_root, &mut commitments);
    assert_eq!(
        commitments.len(),
        groups.len(),
        "one commitment per committed matrix: the sub-proof shape and the \
         supplied roots must describe the same proof"
    );

    // ---- the FRI commitments, likewise from the transcript's own cells.
    let layers = absorbs
        .fri_roots
        .iter()
        .map(|r| LayerCommitment::from_lanes(r.lanes.clone()))
        .collect();
    let mut fri = FriCommitments::new(
        b,
        shape.fri,
        layers,
        challenges.zetas.clone(),
        absorbs.fri_coeffs.to_vec(),
    );

    // ---- the Merkle caps, once per tree, against the SAME root cells the
    // transcript absorbed: the matrices in group order,
    // then the FRI layers. Every opening below is checked against these cells.
    let digest_words = super::edsl::digest_words(b) as usize;
    assert_eq!(
        arenas.caps.is_some(),
        shape.cap_words(digest_words) > 0,
        "a caps arena exists exactly when the format caps some tree"
    );
    if let Some(caps) = arenas.caps {
        let mut at = 0u32;
        for c in &mut commitments {
            at = c.hint_cap(b, caps, at, shape.sub.trace_cap, shape.sub.merkle_depth);
        }
        assert_eq!(at as usize, shape.sub.cap_words(digest_words));
        let mut fri_at = at;
        for (i, layer) in fri.layers.iter_mut().enumerate() {
            fri_at = layer.hint_cap(
                b,
                caps,
                fri_at,
                shape.fri.layer_cap(i),
                shape.fri.layer_depth(i),
            );
        }
        assert_eq!(
            fri_at as usize,
            shape.cap_words(digest_words),
            "the caps arena is filled exactly"
        );
    }

    // ---- (4) per query: authenticate, fold DEEP, then fold FRI.
    let stride = shape
        .sub
        .opening_words(super::edsl::digest_words(b) as usize);
    let mut fri_terminal = Vec::with_capacity(shape.num_queries);
    for (qi, bits) in challenges.iota_bits.iter().enumerate() {
        let mut cursor = (qi * stride) as u32;
        let openings: Vec<GroupOpening> = groups
            .iter()
            .map(|g| {
                let values = (0..shape.sub.group_values(g))
                    .map(|_| {
                        let c = b.hint_word(arenas.openings, cursor);
                        cursor += 1;
                        c
                    })
                    .collect();
                let siblings = (0..shape.sub.path_len())
                    .map(|_| {
                        // The stride follows the DIGEST's width, not a literal.
                        let d = super::edsl::hint_digest(b, arenas.openings, cursor);
                        cursor += super::edsl::digest_words(b);
                        d
                    })
                    .collect();
                GroupOpening { values, siblings }
            })
            .collect();
        assert_eq!(
            cursor as usize,
            (qi + 1) * stride,
            "the emitter's cursor must agree with the declared query stride"
        );

        let out = emit_query_from_bits(
            b,
            &shape.sub,
            challenges.gamma,
            &inv,
            &commitments,
            bits.clone(),
            &openings,
        );
        let layers = hint_layer_openings_from(b, shape.fri, arenas.fri, qi);
        fri_terminal.push(emit_query_fri(
            b,
            shape.fri,
            &fri,
            &FriQuery {
                p0: out.deep,
                p0_sym: out.deep_sym,
                point: out.point,
                point_sym: out.point_sym,
                bits: &out.bits,
            },
            &layers,
        ));
    }

    TableVerifyOutput {
        composition: q.composition,
        fri_terminal,
        deep: inv,
    }
}

/// Match the verifier's constraint frame: offset `o` reads grid row `o · step_size`. At stride one
/// both views coincide, so a stride-one check alone cannot detect passing the whole grid.
pub fn frame_step_view<T: Clone>(grid: &[Vec<T>], step_size: usize) -> Vec<Vec<T>> {
    assert!(step_size > 0, "a frame step is at least one row");
    assert!(
        grid.len().is_multiple_of(step_size),
        "the OOD grid is a whole number of frame steps: {} rows at step_size {step_size}",
        grid.len()
    );
    grid.iter().step_by(step_size).cloned().collect()
}

/// A leaf spans `ROWS_PER_LEAF · num_columns` elements, at 8 or 24 bytes each. Apply Keccak's rate
/// to all bytes. Charging one permutation per leaf would undercount wide trace tables.
pub fn leaf_permutations(shape: &SubProofShape) -> usize {
    shape
        .groups()
        .iter()
        .map(|g| super::keccak_host::num_blocks(g.leaf_bytes_at(shape.rows_per_leaf())))
        .sum()
}

/// The 136-byte Keccak rate holds 17 base felts. A cubic extension element contributes three.
pub const KECCAK_RATE_FELTS: usize = 17;

/// The `LFM_HASH` compress chain absorbs one digest cell per step. Derive the rate from
/// [`super::hash::HASH_DIGEST_FELTS`].
pub const LFM_HASH_RATE_FELTS: usize = super::hash::HASH_DIGEST_FELTS;

/// A FRI leaf holds two extension evaluations, six felts. That can span more than one rate block.
pub const FRI_LEAF_FELTS: usize = 6;

/// Felts one query's row-pair opening of a group covers, the felt-side
/// counterpart of [`super::sub_proof::GroupShape::leaf_bytes`].
pub fn group_leaf_felts(g: &super::sub_proof::GroupShape) -> usize {
    group_leaf_felts_at(g, super::sub_proof::ROWS_PER_LEAF)
}

/// [`group_leaf_felts`] at `rows_per_leaf` rows per leaf (1 under S2's
/// one-row leaves) — what the closed forms price, at the sub-proof's layout.
pub fn group_leaf_felts_at(g: &super::sub_proof::GroupShape, rows_per_leaf: usize) -> usize {
    g.values_at(rows_per_leaf) * if g.is_ext { 3 } else { 1 }
}

/// Use Keccak's `⌊n/rate⌋ + 1` padding rule to compare rates. This conservatively counts an extra
/// block when a domain-tagged compress chain would end at an exact multiple.
pub fn blocks_at_rate(felts: usize, rate_felts: usize) -> usize {
    felts / rate_felts + 1
}

/// Keep the felt-rate calculation independent of [`leaf_permutations`]' byte calculation so they
/// can check each other at [`KECCAK_RATE_FELTS`].
pub fn leaf_permutations_at_rate(shape: &SubProofShape, rate_felts: usize) -> usize {
    shape
        .groups()
        .iter()
        .map(|g| blocks_at_rate(group_leaf_felts_at(g, shape.rows_per_leaf()), rate_felts))
        .sum()
}

/// Count FRI leaf blocks at the given rate. The six-felt leaf fits one Keccak block and needs two
/// blocks at rate four.
pub fn fri_leaf_permutations_at_rate(fri: &FriShape, rate_felts: usize) -> usize {
    // Per layer: the pair's six felts under `pair`, a `2^d`-value group's
    // `3·2^d` under a fold schedule (`FriShape::layer_leaf_felts`).
    (0..fri.num_committed())
        .map(|j| blocks_at_rate(fri.layer_leaf_felts(j), rate_felts))
        .sum()
}

/// Trace and FRI leaves absorb variable-length data, so their counts depend on the rate. A 64-byte
/// Merkle parent costs one compression.
pub fn query_permutations_at_rate(shape: &TableVerifyShape, rate_felts: usize) -> usize {
    let groups = shape.sub.groups().len();
    let per_query = leaf_permutations_at_rate(&shape.sub, rate_felts)
        + fri_leaf_permutations_at_rate(&shape.fri, rate_felts)
        + groups * shape.sub.path_permutations()
        + shape.fri.path_steps_per_query();
    shape.num_queries * per_query
}

/// Felts a BLAKE3 block holds: 64 bytes at 8 bytes per felt.
pub const BLAKE3_BLOCK_FELTS: usize = 8;

/// Keccak always spends a trailing padding block. BLAKE3 counts `max(1, ⌈n/8⌉)`: an exact multiple
/// adds no block, and the empty message still hashes once.
pub fn blocks_for(felts: usize, hash: WrapHash) -> usize {
    match hash {
        WrapHash::Keccak => blocks_at_rate(felts, KECCAK_RATE_FELTS),
        WrapHash::Blake3 => felts.div_ceil(BLAKE3_BLOCK_FELTS).max(1),
        // Keep this rate-eight arm explicit so the BLAKE3 count is checked independently.
        WrapHash::Algebraic => felts.div_ceil(super::rpo::RATE_FELTS).max(1),
        // ZisK's leaf absorbs twelve felts a permutation, and an empty leaf
        // never permutes (`super::p1w16_emit::leaf_hash`).
        WrapHash::Poseidon1 => felts.div_ceil(super::p1w16_emit::RATE_FELTS),
    }
}

/// Use each wrap hash's block rule for leaves. A 64-byte Merkle parent costs one compression under
/// either hash.
pub fn query_permutations_for(shape: &TableVerifyShape, hash: WrapHash) -> usize {
    let groups = shape.sub.groups().len();
    let rows = shape.sub.rows_per_leaf();
    let leaves: usize = shape
        .sub
        .groups()
        .iter()
        .map(|g| blocks_for(group_leaf_felts_at(g, rows), hash))
        .sum();
    // Per committed layer: a pair leaf (six felts), or a `2^d`-value group.
    let fri_leaves = shape.fri.leaf_permutations_per_query(hash);
    let per_query = leaves
        + fri_leaves
        + groups * shape.sub.path_permutations()
        + shape.fri.path_steps_per_query();
    shape.num_queries * per_query
}

/// Permutations one sub-proof's Merkle cap checks cost, ONCE per sub-proof
/// (not per query): every capped tree hashes its `2^c` cap up to its root,
/// `2^c − 1` parents. Zero at the
/// default format.
pub fn cap_permutations(shape: &TableVerifyShape) -> usize {
    shape.sub.cap_permutations() + shape.fri.cap_permutations()
}

/// Every permutation one sub-proof's verification legs cost:
/// [`query_permutations_for`] (per query, with the capped path lengths) plus
/// [`cap_permutations`] (once). This is the closed form the emitted legs are
/// pinned against at every format; at the default it IS
/// [`query_permutations_for`].
pub fn table_permutations_for(shape: &TableVerifyShape, hash: WrapHash) -> usize {
    query_permutations_for(shape, hash) + cap_permutations(shape)
}

/// Compute the Keccak query cost directly from shape so it checks the emitted count independently.
pub fn query_permutations(shape: &TableVerifyShape) -> usize {
    let groups = shape.sub.groups().len();
    let per_query = leaf_permutations(&shape.sub)
        + groups * shape.sub.path_permutations()
        + shape.fri.permutations_per_query();
    shape.num_queries * per_query
}

/// VM boundary constraints are static: a table with an aux trace carries `acc[0] = 0` on its final
/// aux column. `AIR::boundary_constraints` can depend on public inputs in general. Keep the test
/// comparing the full sets, since missing a term would omit a verifier check.
pub fn boundary_terms(has_aux_trace: bool, num_total_cols: usize) -> Vec<BoundaryTerm> {
    if has_aux_trace {
        vec![BoundaryTerm {
            col: num_total_cols - 1,
            point: FE::one(),
            value: FEE::zero(),
        }]
    } else {
        Vec::new()
    }
}
