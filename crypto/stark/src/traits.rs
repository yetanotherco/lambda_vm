use std::collections::HashMap;

use crypto::fiat_shamir::is_transcript::IsStarkTranscript;
use math::field::{
    element::FieldElement,
    traits::{IsFFTField, IsField, IsSubFieldOf},
};

use crate::{
    constraint_ir::ConstraintProgram,
    constraints::builder::ConstraintMeta,
    domain::Domain,
    lookup::{BusInteraction, BusPublicInputs},
};

use super::{
    config::Commitment, constraints::boundary::BoundaryConstraints, context::AirContext,
    frame::Frame, frame::RowFrame, proof::options::ProofOptions, trace::TraceTable,
};

/// Deduplicated zerofier evaluations: unique zerofier vectors indexed by constraint.
///
/// Multiple constraints often share the same zerofier (same period, offset, and exemptions).
/// Instead of cloning a `Vec<FieldElement<F>>` per constraint, this struct stores each unique
/// zerofier vector once and maps each constraint index to its group.
pub struct ZerofierEvaluations<F: IsField> {
    /// Unique zerofier evaluation vectors (deduplicated).
    pub groups: Vec<Vec<FieldElement<F>>>,
    /// constraint_idx → group index.
    pub constraint_to_group: Vec<usize>,
}

impl<F: IsField> ZerofierEvaluations<F> {
    #[inline]
    pub fn get(&self, constraint_idx: usize, lde_idx: usize) -> &FieldElement<F> {
        let group = &self.groups[self.constraint_to_group[constraint_idx]];
        &group[lde_idx % group.len()]
    }

    /// Returns true if all constraints share the same zerofier group.
    pub fn is_uniform(&self) -> bool {
        self.groups.len() == 1
    }

    /// Fast path for uniform case: all constraints share one zerofier.
    #[inline]
    pub fn get_uniform(&self, lde_idx: usize) -> &FieldElement<F> {
        let group = &self.groups[0];
        &group[lde_idx % group.len()]
    }
}

/// Key identifying a unique zerofier shape — constraints with the same key share
/// the same zerofier evaluations on the extended domain. Every constraint
/// applies to every row, so the shape is fully determined by its end
/// exemptions.
#[derive(Clone, Copy, Hash, Eq, PartialEq)]
struct ZerofierGroupKey {
    end_exemptions: usize,
}

/// This enum is necessary because, while both the prover and verifier perform the same operations
///  to compute transition constraints, their frames differ.
///  The prover uses a frame containing elements from both the base field and its extension
/// (common when working with small fields and challengers in the extension).
/// In contrast, the verifier, lacking access to the trace and relying solely on evaluations at the challengers,
/// works with a frame that contains only elements from the extension.
pub enum TransitionEvaluationContext<'a, F, E>
where
    F: IsSubFieldOf<E>,
    E: IsField,
{
    Prover {
        /// Borrowed row view straight into the row-major trace storage —
        /// the prover hot path never copies rows into an owned frame.
        rows: RowFrame<'a, F, E>,
        rap_challenges: &'a [FieldElement<E>],
        logup_alpha_powers: &'a [FieldElement<E>],
        logup_table_offset: &'a FieldElement<E>,
    },
    Verifier {
        frame: &'a Frame<E, E>,
        rap_challenges: &'a [FieldElement<E>],
        logup_alpha_powers: &'a [FieldElement<E>],
        logup_table_offset: &'a FieldElement<E>,
    },
}

impl<'a, F, E> TransitionEvaluationContext<'a, F, E>
where
    F: IsSubFieldOf<E>,
    E: IsField,
{
    pub fn new_prover(
        rows: RowFrame<'a, F, E>,
        rap_challenges: &'a [FieldElement<E>],
        logup_alpha_powers: &'a [FieldElement<E>],
        logup_table_offset: &'a FieldElement<E>,
    ) -> Self {
        Self::Prover {
            rows,
            rap_challenges,
            logup_alpha_powers,
            logup_table_offset,
        }
    }

    pub fn new_verifier(
        frame: &'a Frame<E, E>,
        rap_challenges: &'a [FieldElement<E>],
        logup_alpha_powers: &'a [FieldElement<E>],
        logup_table_offset: &'a FieldElement<E>,
    ) -> Self {
        Self::Verifier {
            frame,
            rap_challenges,
            logup_alpha_powers,
            logup_table_offset,
        }
    }
}

/// AIR is a representation of the Constraints
pub trait AIR: Send + Sync {
    type Field: IsFFTField + IsSubFieldOf<Self::FieldExtension> + Send + Sync;
    type FieldExtension: IsField + Send + Sync;
    type PublicInputs;

    fn step_size(&self) -> usize;

    /// Human-readable name for this AIR (used in profiling output).
    fn name(&self) -> &str {
        "unknown"
    }

    fn new(proof_options: &ProofOptions) -> Self
    where
        Self: Sized;

    fn build_auxiliary_trace(
        &self,
        _main_trace: &mut TraceTable<Self::Field, Self::FieldExtension>,
        _rap_challenges: &[FieldElement<Self::FieldExtension>],
    ) -> Option<BusPublicInputs<Self::FieldExtension>> {
        None
    }

    fn build_rap_challenges(
        &self,
        _transcript: &mut dyn IsStarkTranscript<Self::FieldExtension, Self::Field>,
    ) -> Vec<FieldElement<Self::FieldExtension>> {
        Vec::new()
    }

    /// Returns the amount main trace columns and auxiliary trace columns
    fn trace_layout(&self) -> (usize, usize);

    fn has_aux_trace(&self) -> bool {
        let (_main_trace_columns, aux_trace_columns) = self.trace_layout();
        aux_trace_columns != 0
    }

    /// Returns true if this AIR interacts with other traces (lookup), such is the case
    /// of `AirWithBuses` (override to return true).
    /// Generic RAP AIRs with auxiliary columns but no bus interactions must return false.
    fn has_trace_interaction(&self) -> bool {
        false
    }

    /// Returns the maximum number of bus elements across all interactions.
    /// Used to compute the correct number of alpha powers for LogUp fingerprints.
    fn max_bus_elements(&self) -> usize {
        0
    }

    /// The table's bus interactions, in declaration order.
    ///
    /// Shape-only consumers (profiling, cost models) read this; the proving
    /// path consumes the `LogUpLayout` built from the same list.
    fn bus_interactions(&self) -> &[BusInteraction] {
        &[]
    }

    /// Highest degree among this table's transition constraints, counting both
    /// the table's own constraints and the framework-emitted LogUp ones.
    fn max_constraint_degree(&self) -> usize {
        1
    }

    /// Returns true if this AIR has preprocessed (precomputed) columns.
    ///
    /// Preprocessed tables have columns that are fully deterministic and known
    /// to both prover and verifier (e.g., bitwise lookup tables).
    fn is_preprocessed(&self) -> bool {
        false
    }

    /// Returns the number of precomputed columns (columns 0..n are precomputed).
    ///
    /// Only meaningful if `is_preprocessed()` returns true.
    /// The remaining columns (n..) are multiplicities.
    fn num_precomputed_columns(&self) -> usize {
        0
    }

    /// Returns the hardcoded commitment to the precomputed columns.
    ///
    /// Only meaningful if `is_preprocessed()` returns true.
    fn precomputed_commitment(&self) -> Commitment {
        [0u8; 32]
    }

    /// The hardcoded commitment to the precomputed columns under the trace
    /// trees' leaf `layout` (S2). The root depends on the layout (a one-row
    /// leaf hashes different bytes), so each layout has its own trust anchor.
    ///
    /// `None` = this AIR has no root for `layout`: the prover refuses to prove
    /// and the verifier rejects (never a silent recompute, never
    /// the other layout's root). The default serves today's layout only.
    /// Only meaningful if `is_preprocessed()` returns true.
    fn precomputed_commitment_for(
        &self,
        layout: crate::leaf_layout::LeafLayout,
    ) -> Option<Commitment> {
        match layout {
            crate::leaf_layout::LeafLayout::RowPair => Some(self.precomputed_commitment()),
            crate::leaf_layout::LeafLayout::Row => None,
        }
    }

    /// The precomputed columns themselves, `0..num_precomputed_columns()`.
    ///
    /// Empty unless `is_preprocessed()`. The univariate path never needs these
    /// — it compares [`precomputed_commitment`](Self::precomputed_commitment)
    /// against the proof's root — but the multilinear one has no separate root
    /// to compare, so it checks the claimed openings against these directly.
    /// Generating them is the same work recomputing that commitment costs.
    fn precomputed_columns(&self) -> Vec<Vec<FieldElement<Self::Field>>> {
        Vec::new()
    }

    fn num_auxiliary_rap_columns(&self) -> usize {
        self.trace_layout().1
    }

    /// The full-width trace column indices that transition constraints read at
    /// the *next* row (offset 1) — lambda_vm's fine-grained analogue of
    /// Plonky3's transition window (a whole-row "does this AIR use the next
    /// row?" flag). Only these columns need an OOD opening at `g·z`; every other
    /// column is opened solely at `z`. The set is a public function of the AIR,
    /// computed identically by prover and verifier, so the pruned OOD shape is
    /// never taken from the (prover-controlled) proof.
    ///
    /// Indices are into the concatenated `[main | aux]` column space and must be
    /// strictly less than `trace_layout().0 + trace_layout().1`.
    ///
    /// The default is **conservative**: every column is opened at the next row,
    /// i.e. no pruning, matching the pre-pruning behaviour. An AIR that reads the
    /// next row therefore stays correct without overriding. Override with the
    /// exact read set only when you know which columns a transition constraint
    /// references at offset 1 — returning too small a set is a soundness bug.
    fn trace_ood_next_row_columns(&self) -> Vec<usize> {
        let (main, aux) = self.trace_layout();
        (0..main + aux).collect()
    }

    fn composition_poly_degree_bound(&self, trace_length: usize) -> usize;

    /// Evaluates the transitions corresponding to an evaluation frame at the
    /// out-of-domain point. The verifier and the debug trace validation call
    /// this; the prover instead uses `compute_transition_prover`.
    /// In the verifier's case, the frame takes elements of `Self::FieldExtension`;
    /// the debug validation path evaluates over the base `Self::Field` trace.
    ///
    /// Required: implemented via the single-source constraint body (the
    /// [`VerifierEvalFolder`](crate::constraints::builder::VerifierEvalFolder)
    /// run — this exact monomorphization, compiled into the guest binary, is the
    /// recursion-guest constraint-evaluation path; it never captures or hashes).
    fn compute_transition(
        &self,
        evaluation_context: &TransitionEvaluationContext<Self::Field, Self::FieldExtension>,
    ) -> Vec<FieldElement<Self::FieldExtension>>;

    /// Number of constraints that evaluate in the base field F.
    ///
    /// These constraints use the cheaper F×E accumulation path (3 base-field muls
    /// per term) instead of E×E (9 muls). Domain constraints (ALU, memory, PC, etc.)
    /// produce base-field values; only LogUp constraints need extension arithmetic.
    ///
    /// The first `num_base_transition_constraints()` entries in the constraint list
    /// must be base-field constraints. Default is 0 (all E×E, no optimization).
    fn num_base_transition_constraints(&self) -> usize {
        0
    }

    /// The type name of the constraint body this AIR runs
    /// (`std::any::type_name`), for the source censuses that name which
    /// bodies a sweep reached; empty for an AIR without one. Read by no
    /// prover or verifier path.
    #[doc(hidden)]
    fn constraint_set_name(&self) -> &'static str {
        ""
    }

    /// Prover-optimized evaluation that writes base-field constraints to `base_evals`
    /// and extension-field constraints to `ext_evals[num_base..]`.
    ///
    /// `base_evals` has length `num_base_transition_constraints()`.
    /// `ext_evals` has length `num_transition_constraints()`; only indices
    /// `[num_base..]` are written/read for extension constraints.
    ///
    /// Required: implemented via the single-source constraint body (the
    /// [`ProverEvalFolder`](crate::constraints::builder::ProverEvalFolder) run —
    /// the CPU prover hot path).
    fn compute_transition_prover(
        &self,
        evaluation_context: &TransitionEvaluationContext<Self::Field, Self::FieldExtension>,
        base_evals: &mut [FieldElement<Self::Field>],
        ext_evals: &mut [FieldElement<Self::FieldExtension>],
    );

    /// The idx-ordered metadata for every transition constraint (kind, declared
    /// degree, zerofier shape), as plain data. `RootKind::Base` entries form a
    /// prefix (its length is `num_base_transition_constraints()`).
    fn constraints_meta(&self) -> &[ConstraintMeta];

    /// The flat IR ([`ConstraintProgram`]) of every transition constraint, for
    /// the CPU interpreter and the GPU kernel — captured on demand unless a
    /// pre-captured program was supplied (see
    /// [`Self::precaptured_constraint_program`]).
    ///
    /// GUEST-SAFETY: this MAY capture, and capture hash-conses, so the
    /// verify/recursion path must never call it — only the prover, GPU
    /// lowering, and tests do. The default panics precisely so any accidental
    /// verify-path use is caught; AIRs that support capture override it with a
    /// cached (`OnceLock`) build.
    ///
    /// The prohibition is on CAPTURE, not on constraint programs as such: a
    /// program serialized at build time is ordinary data, and consuming one is
    /// allowed anywhere. That path is
    /// [`Self::precaptured_constraint_program`].
    fn constraint_program(&self) -> &ConstraintProgram<Self::Field, Self::FieldExtension> {
        unimplemented!("constraint_program is not available for this AIR")
    }

    /// A pre-captured constraint program supplied at build time, if this AIR was
    /// given one; `None` otherwise.
    ///
    /// GUEST-SAFETY: unlike [`Self::constraint_program`], this NEVER captures
    /// under any circumstance — it is a borrow of data handed to the AIR at
    /// construction, so it is safe on the verify/recursion path. That is the
    /// entire distinction between the two methods, and it is why they are
    /// separate rather than one method with a flag: an accidental verify-path
    /// call to the capturing one still hits the panic above.
    ///
    /// `None` is not an error — it means nobody supplied an artifact, and the
    /// caller must fall back to the compiled folder. A caller that needs a
    /// program on a guest path must treat `None` as fatal itself, because
    /// falling back to `constraint_program()` there would reintroduce capture.
    ///
    /// See [`ConstraintArtifact`](crate::constraint_ir::ConstraintArtifact) for
    /// the serialized form and for what validating one does and does not prove.
    fn precaptured_constraint_program(
        &self,
    ) -> Option<&ConstraintProgram<Self::Field, Self::FieldExtension>> {
        None
    }

    fn boundary_constraints(
        &self,
        pub_inputs: &Self::PublicInputs,
        rap_challenges: &[FieldElement<Self::FieldExtension>],
        bus_public_inputs: Option<&BusPublicInputs<Self::FieldExtension>>,
        trace_length: usize,
    ) -> BoundaryConstraints<Self::FieldExtension>;

    fn context(&self) -> &AirContext;

    fn options(&self) -> &ProofOptions {
        &self.context().proof_options
    }

    fn num_transition_constraints(&self) -> usize {
        self.context().num_transition_constraints
    }

    /// Compute zerofier evaluations as deduplicated groups with index mapping.
    ///
    /// Each unique zerofier (keyed by period/offset/exemption parameters) is
    /// computed once and constraints map to group indices, avoiding the
    /// per-constraint Vec clone that an unindexed layout would require.
    fn transition_zerofier_evaluations_grouped(
        &self,
        domain: &Domain<Self::Field>,
    ) -> ZerofierEvaluations<Self::Field> {
        let meta = self.constraints_meta();
        let num_constraints = meta.len();
        let mut constraint_to_group = vec![0usize; num_constraints];
        let mut zerofier_groups_map: HashMap<ZerofierGroupKey, usize> = HashMap::new();
        let mut groups: Vec<Vec<FieldElement<Self::Field>>> = Vec::new();

        meta.iter().for_each(|m| {
            let key = ZerofierGroupKey {
                end_exemptions: m.end_exemptions,
            };
            let group_idx = *zerofier_groups_map.entry(key).or_insert_with(|| {
                let idx = groups.len();
                groups.push(
                    crate::constraints::zerofier::zerofier_evaluations_on_extended_domain(
                        m, domain,
                    ),
                );
                idx
            });
            constraint_to_group[m.constraint_idx] = group_idx;
        });

        ZerofierEvaluations {
            groups,
            constraint_to_group,
        }
    }
}
