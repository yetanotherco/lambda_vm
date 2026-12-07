//! Constraint metadata, degree measurement and debug-only folder checks
//! over a sample `ConstraintSet`.

use math::field::element::FieldElement;
use math::field::extensions_goldilocks::Degree3GoldilocksExtensionField as Ext;
use math::field::goldilocks::GoldilocksField as Fp;

use crate::constraints::builder::{
    ConstraintBuilder, ConstraintMeta, ConstraintSet, RootKind, num_base_from_meta,
};
#[cfg(debug_assertions)]
use crate::{
    constraints::builder::{ProverEvalFolder, VerifierEvalFolder},
    frame::Frame,
    table::TableView,
    traits::TransitionEvaluationContext,
};

type FpE = FieldElement<Fp>;
#[cfg(debug_assertions)]
type ExtE = FieldElement<Ext>;

// =============================================================================
// The sample table: local column layout + single body
// =============================================================================

mod cols {
    // EqXor: res = eq XOR invert.
    pub const RES: usize = 0;
    pub const EQ: usize = 1;
    pub const INVERT: usize = 2;
    // IsBit.
    pub const BIT: usize = 3;
    // Add carry pair (64-bit add split in 32-bit halves), gated by COND.
    pub const COND: usize = 4;
    pub const LHS_LO: usize = 5;
    pub const LHS_HI: usize = 6;
    pub const RHS_LO: usize = 7;
    pub const RHS_HI: usize = 8;
    pub const SUM_LO: usize = 9;
    pub const SUM_HI: usize = 10;
    #[cfg(debug_assertions)]
    pub const NUM_COLS: usize = 11;
}

/// `2^-32` as a canonical Goldilocks `u64` (the add-carry repack constant).
fn inv_shift_32() -> u64 {
    *FpE::from(1u64 << 32).inv().unwrap().value()
}

/// Sample table: 4 base constraints + 1 LogUp-shaped extension constraint.
struct SampleSet;

impl ConstraintSet<Fp, Ext> for SampleSet {
    // idx 2,3 are degree-3 carry constraints.
    fn max_degree(&self) -> usize {
        3
    }

    fn eval<B: ConstraintBuilder<Fp, Ext>>(&self, b: &mut B) {
        // idx 0 — EqXor (degree 2): res − (eq + invert − 2·eq·invert).
        let res = b.main(0, cols::RES);
        let eq = b.main(0, cols::EQ);
        let invert = b.main(0, cols::INVERT);
        let two = b.const_base(2);
        b.emit_base(0, res - (eq.clone() + invert.clone() - two * eq * invert));

        // idx 1 — IsBit (degree 2): x·(1 − x).
        let x = b.main(0, cols::BIT);
        let one = b.one();
        b.emit_base(1, x.clone() * (one - x));

        // idx 2, 3 — the add carry pair:
        //   carry_0 = (lhs.lo + rhs.lo − sum.lo)·2⁻³²
        //   carry_1 = (lhs.hi + rhs.hi + carry_0 − sum.hi)·2⁻³²
        //   emit cond·carry_i·(1 − carry_i).
        let inv_2_32 = b.const_base(inv_shift_32());
        let lhs_lo = b.main(0, cols::LHS_LO);
        let lhs_hi = b.main(0, cols::LHS_HI);
        let rhs_lo = b.main(0, cols::RHS_LO);
        let rhs_hi = b.main(0, cols::RHS_HI);
        let sum_lo = b.main(0, cols::SUM_LO);
        let sum_hi = b.main(0, cols::SUM_HI);
        let cond = b.main(0, cols::COND);
        let one = b.one();
        let carry_0 = (lhs_lo + rhs_lo - sum_lo) * inv_2_32.clone();
        let carry_1 = (lhs_hi + rhs_hi + carry_0.clone() - sum_hi) * inv_2_32;
        // idx 2, 3 — degree 3 (cond·carry·(1−carry)).
        b.emit_base(2, cond.clone() * carry_0.clone() * (one.clone() - carry_0));
        b.emit_base(3, cond * carry_1.clone() * (one - carry_1));

        // idx 4 — LogUp-shaped (degree 1): (challenge₀ + aux₀)·alpha₀ − L/N.
        let ch = b.challenge(0);
        let au = b.aux(0, 0);
        let alpha = b.alpha_pow(0);
        let off = b.table_offset();
        b.emit_ext(4, (ch + au) * alpha - off);
    }
}

const NUM_BASE: usize = 4;
// =============================================================================
// Degree measurement + meta invariants
// =============================================================================

#[test]
fn meta_base_prefix_gives_num_base() {
    assert_eq!(num_base_from_meta(&SampleSet.meta()), NUM_BASE);

    // Pure-base and pure-ext lists.
    let pure_base = vec![ConstraintMeta::base(0), ConstraintMeta::base(1)];
    assert_eq!(num_base_from_meta(&pure_base), 2);
    let pure_ext = vec![ConstraintMeta::ext(0), ConstraintMeta::ext(1)];
    assert_eq!(num_base_from_meta(&pure_ext), 0);
    assert_eq!(num_base_from_meta(&[]), 0);

    // RootKind sanity on the sample.
    let meta = SampleSet.meta();
    assert!(meta[..NUM_BASE].iter().all(|m| m.kind == RootKind::Base));
    assert!(meta[NUM_BASE..].iter().all(|m| m.kind == RootKind::Ext));
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "must form a prefix")]
fn meta_base_after_ext_panics() {
    let bad = vec![
        ConstraintMeta::base(0),
        ConstraintMeta::ext(1),
        ConstraintMeta::base(2),
    ];
    num_base_from_meta(&bad);
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "dense and idx-ordered")]
fn meta_non_dense_panics() {
    let bad = vec![ConstraintMeta::base(0), ConstraintMeta::base(2)];
    num_base_from_meta(&bad);
}

// =============================================================================
// Folder completeness asserts (debug builds)
// =============================================================================

/// Run a body that emits only constraint 0 of 2, then check completeness.
#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "never emitted")]
fn prover_folder_missing_emit_asserts() {
    let step = TableView::<Fp, Ext>::new(vec![vec![FpE::zero(); cols::NUM_COLS]], vec![vec![]]);
    let frame = Frame::<Fp, Ext>::new(vec![step]);
    let challenges: Vec<ExtE> = vec![];
    let alphas: Vec<ExtE> = vec![];
    let offset = ExtE::zero();
    let ctx = TransitionEvaluationContext::new_prover(
        frame.as_row_frame(),
        &challenges,
        &alphas,
        &offset,
    );

    let mut base_out = vec![FpE::zero(); 2];
    let mut ext_out = vec![ExtE::zero(); 2];
    let mut folder = ProverEvalFolder::new(&ctx, &mut base_out, &mut ext_out);
    let x = folder.main(0, 0);
    folder.emit_base(0, x); // constraint 1 never emitted
    folder.assert_all_emitted();
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "emitted twice")]
fn prover_folder_double_emit_asserts() {
    let step = TableView::<Fp, Ext>::new(vec![vec![FpE::zero(); cols::NUM_COLS]], vec![vec![]]);
    let frame = Frame::<Fp, Ext>::new(vec![step]);
    let challenges: Vec<ExtE> = vec![];
    let alphas: Vec<ExtE> = vec![];
    let offset = ExtE::zero();
    let ctx = TransitionEvaluationContext::new_prover(
        frame.as_row_frame(),
        &challenges,
        &alphas,
        &offset,
    );

    let mut base_out = vec![FpE::zero(); 2];
    let mut ext_out = vec![ExtE::zero(); 2];
    let mut folder = ProverEvalFolder::new(&ctx, &mut base_out, &mut ext_out);
    let x = folder.main(0, 0);
    folder.emit_base(0, x);
    let x = folder.main(0, 0);
    folder.emit_base(0, x);
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "never emitted")]
fn verifier_folder_missing_emit_asserts() {
    let step = TableView::<Ext, Ext>::new(vec![vec![ExtE::zero(); cols::NUM_COLS]], vec![vec![]]);
    let frame = Frame::<Ext, Ext>::new(vec![step]);
    let challenges: Vec<ExtE> = vec![];
    let alphas: Vec<ExtE> = vec![];
    let offset = ExtE::zero();
    let ctx =
        TransitionEvaluationContext::<Fp, Ext>::new_verifier(&frame, &challenges, &alphas, &offset);

    let mut ext_out = vec![ExtE::zero(); 2];
    let mut folder = VerifierEvalFolder::new(&ctx, &mut ext_out);
    let x = folder.main(0, 0);
    folder.emit_base(1, x);
    folder.assert_all_emitted();
}

// =============================================================================
// PR-2 pre-flight: num_base alignment guard (release-checked)
// =============================================================================

// =============================================================================
// PR-2 pre-flight: next-row aux read + two alpha indices (LogUp shape)
// =============================================================================
