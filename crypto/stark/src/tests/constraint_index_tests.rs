//! `check_dense_index_set` — the release-visible guard against a constraint
//! body emitting one index twice and another never.
//!
//! These tests are the guard's own honest control. A checker that never fires
//! would pass every "the real chip is fine" assertion in the workspace, so the
//! first thing established here is that it fires — on the exact shape that
//! motivated it (`COMMIT.md` §1.4.4 H1: a widened lane loop overrunning into
//! the pins that follow it) and on the degenerate cases either side.

use crate::constraints::builder::{
    ConstraintBuilder, ConstraintMeta, ConstraintSet, RootKind, check_dense_index_set,
};
use math::field::extensions_goldilocks::Degree3GoldilocksExtensionField;
use math::field::goldilocks::GoldilocksField;

type F = GoldilocksField;
type E = Degree3GoldilocksExtensionField;

fn base(constraint_idx: usize) -> ConstraintMeta {
    ConstraintMeta {
        constraint_idx,
        kind: RootKind::Base,
        end_exemptions: 0,
    }
}

/// A body shaped like the hazard: `lanes` lane identities starting at 6,
/// then 8 unused-output pins starting at `pin_base`, then one tail constraint.
/// At `lanes = 8, pin_base = 14` the blocks abut exactly; widening `lanes` to
/// 12 without moving `pin_base` makes 14..17 collide.
struct LaneBody {
    lanes: usize,
    pin_base: usize,
    tail: usize,
}

impl ConstraintSet<F, E> for LaneBody {
    fn eval<B: ConstraintBuilder<F, E>>(&self, b: &mut B) {
        for lane in 0..self.lanes {
            b.emit_base(6 + lane, b.zero());
        }
        for j in 0..8 {
            b.emit_base(self.pin_base + j, b.zero());
        }
        for i in 0..6 {
            b.emit_base(i, b.zero());
        }
        b.emit_base(self.tail, b.zero());
    }
}

/// ★ The H1 shape: widening the lane block over the pins that follow it.
///
/// The count is unchanged — the body still emits 8+8+6+1 = 23 constraints into
/// 23 declared slots — which is exactly why `NUM_CONSTRAINTS`, a predicted-count
/// test, and `assert_complete` all miss it. Four lane identities are silently
/// overwritten and nothing else notices.
#[test]
fn the_widened_lane_block_collides_and_the_checker_says_so() {
    let healthy = LaneBody {
        lanes: 8,
        pin_base: 14,
        tail: 22,
    };
    check_dense_index_set(&healthy.meta(), 23).expect("the un-widened body is dense");

    let widened = LaneBody {
        lanes: 12,
        pin_base: 14,
        tail: 22,
    };
    // Same declared count — the collision is invisible to counting.
    assert_eq!(widened.meta().len(), 27);
    let err = check_dense_index_set(&widened.meta(), 27)
        .expect_err("a lane block overrunning the pins must be caught");
    assert!(
        err.contains("emitted twice [14, 15, 16, 17]"),
        "the four colliding indices must be named, got: {err}"
    );
    assert!(
        err.contains("never emitted [23, 24, 25, 26]"),
        "the slots left unwritten must be named, got: {err}"
    );
}

/// A repeat with no compensating gap is still a repeat.
#[test]
fn a_plain_duplicate_is_caught() {
    let meta = vec![base(0), base(1), base(1), base(2)];
    let err = check_dense_index_set(&meta, 4).expect_err("1 emitted twice");
    assert!(err.contains("emitted twice [1]"), "got: {err}");
    assert!(err.contains("never emitted [3]"), "got: {err}");
}

/// A hole with no compensating duplicate cannot keep the count, so it surfaces
/// as a count mismatch — the half `assert_complete` used to cover. Worth
/// pinning: it is the reason a gap alone is the *easy* failure, and why H1
/// (which pairs a gap with a duplicate and so keeps the count) is the hard one.
#[test]
fn a_gap_without_a_duplicate_shows_up_as_a_count_mismatch() {
    let meta = vec![base(0), base(2), base(3), base(4)];
    let err = check_dense_index_set(&meta, 5).expect_err("1 never emitted");
    assert!(
        err.contains("emitted 4 constraints, declared 5"),
        "got: {err}"
    );
}

/// Wrong total is reported as wrong total, not as a confusing index list.
#[test]
fn a_count_mismatch_is_reported_plainly() {
    let meta = vec![base(0), base(1)];
    let err = check_dense_index_set(&meta, 3).expect_err("2 != 3");
    assert!(
        err.contains("emitted 2 constraints, declared 3"),
        "got: {err}"
    );
}

/// The honest control: a dense set passes, including the empty one.
#[test]
fn a_dense_set_passes() {
    check_dense_index_set(&[], 0).expect("the empty body is dense");
    let meta: Vec<_> = (0..64).map(base).collect();
    check_dense_index_set(&meta, 64).expect("0..64 with no repeats is dense");
}

// ---- the layout refuses a captured program whose indices are wrong ----

/// A body of base constraints `x0 - x1 + c` at the indices given, and an
/// extension constraint at `ext`, if any.
struct Body {
    base: Vec<usize>,
    ext: Option<usize>,
}

impl ConstraintSet<F, E> for Body {
    fn eval<B: ConstraintBuilder<F, E>>(&self, b: &mut B) {
        for (k, &idx) in self.base.iter().enumerate() {
            let x = b.main(0, 0) - b.main(0, 1) + b.const_base(k as u64 + 1);
            b.emit_base(idx, x);
        }
        if let Some(idx) = self.ext {
            let y = b.challenge(0);
            b.emit_ext(idx, y);
        }
    }
}

/// One sender of column 0 on bus 1: a layout needs a bus.
fn one_send() -> Vec<crate::lookup::BusInteraction> {
    vec![crate::lookup::BusInteraction::new(
        1u64,
        crate::lookup::Multiplicity::One,
        vec![crate::lookup::BusValue::column(0)],
        true,
    )]
}

/// `body` captured and laid out the way `AirWithBuses` does (its meta, its
/// base prefix, the LogUp constraints after it), without the AIR's
/// debug-build asserts, so the layout's own check is what answers.
fn lay_out(body: &Body) -> Result<(), multilinear::Error> {
    use crate::constraints::builder::{CaptureBuilder, MetaBuilder};
    use crate::lookup::{LogUpLayout, emit_logup_constraints};
    let interactions = one_send();
    let logup = LogUpLayout::from_interactions(interactions.clone());
    let mut meta = body.meta();
    let num_base = meta.iter().take_while(|m| m.kind == RootKind::Base).count();
    let mut mb = MetaBuilder::new();
    emit_logup_constraints::<F, E, _>(&mut mb, &logup, num_base);
    meta.extend(mb.into_meta());
    let mut cb = CaptureBuilder::<F, E>::new();
    body.eval(&mut cb);
    emit_logup_constraints::<F, E, _>(&mut cb, &logup, num_base);
    let (program, _) = cb.finish(num_base);
    crate::multilinear_table::TableLayout::<F, E>::new(
        &program,
        &meta,
        &interactions,
        2,
        3,
        crate::multilinear_air::Uniforms::default(),
    )
    .map(|_| ())
}

/// ★ The layout refuses, in every build, a body that emits an index twice
/// and another never, one that leaves a gap, and one that emits an extension
/// constraint among its own; the honest body lays out.
#[test]
fn the_layout_refuses_a_body_with_a_repeated_missing_or_extension_index() {
    lay_out(&Body {
        base: vec![0, 1, 2],
        ext: None,
    })
    .expect("a dense base body lays out");
    let refused = |body: Body, what: &str| match lay_out(&body) {
        Err(multilinear::Error::MalformedConstraints(e)) => e,
        other => panic!("{what}: {other:?}"),
    };
    let e = refused(
        Body {
            base: vec![0, 1, 1],
            ext: None,
        },
        "1 twice, 2 never",
    );
    assert!(e.contains("emitted twice [1]"), "{e}");
    let e = refused(
        Body {
            base: vec![0, 2, 3],
            ext: None,
        },
        "a gap at 1",
    );
    assert!(e.contains("never emitted [1]"), "{e}");
    refused(
        Body {
            base: vec![0, 2],
            ext: Some(1),
        },
        "an extension constraint in the body",
    );
}

/// ★ `IrBuilder::emit` refuses a second write to an index: the first
/// expression stays, the index is recorded with any index never emitted, and
/// the layout's check refuses the program. A constraint that is the constant
/// zero (a test's constraint taken out) is not a fault.
#[test]
fn a_second_emit_to_an_index_is_recorded_and_refused() {
    use crate::constraint_ir::IrBuilder;
    use crate::constraints::builder::check_captured_constraints;
    let meta: Vec<_> = (0..4).map(base).collect();
    let mut b = IrBuilder::<F, E>::new();
    let x = b.main(0, 0);
    let y = b.main(0, 1);
    let zero = b.const_base(0);
    b.emit(0, x);
    b.emit(1, y);
    b.emit(2, zero);
    b.emit(3, x);
    let honest = b.finish(4);
    assert!(honest.emit_faults.is_empty());
    check_captured_constraints(&honest, &meta).expect("each index once, one of them zero");

    let mut b = IrBuilder::<F, E>::new();
    let x = b.main(0, 0);
    let y = b.main(0, 1);
    b.emit(0, x);
    b.emit(1, x);
    b.emit(1, y);
    b.emit(1, x);
    b.emit(3, y);
    let program = b.finish(4);
    assert_eq!(
        program.roots[1], program.roots[0],
        "the first write (x) stays"
    );
    assert_eq!(program.emit_faults, [1, 2], "1 three times, 2 never");
    let e = check_captured_constraints(&program, &meta).expect_err("refused");
    assert!(
        e.contains("emitted constraints [1, 2] other than once"),
        "{e}"
    );
}
