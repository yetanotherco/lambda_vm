//! PoC (G2, never merged): a level under the closing binding
//! ([`WlfmPrep::Closing`]) on the lean fixture program: it proves, verifies
//! natively, and its leg executes in-guest over its proof; a prefix value
//! changed before or after the closing absorb, or a point coordinate changed
//! before it or in it only, is refused natively, and a
//! changed word of the closing opening is refused in-guest.

use super::executor::execute;
use super::wlfm::{
    ClosingTamper, DigestedTable, WlfmLevers, WlfmPrep, WlfmRate, build_wlfm_under, closing_absorb,
    poc_closing_probe, prove_wlfm, test_format, verify_wlfm,
};
use super::wlfm_leg::{WlfmChild, wlfm_leg_arena, wlfm_leg_closing, wlfm_leg_program};
use crate::tables::types::FE;
use crate::tables::types::GoldilocksExtension;
use crypto::fiat_shamir::is_transcript::IsTranscript;
use math::field::element::FieldElement;

#[test]
fn a_closing_level_round_trips_and_refuses_a_changed_prefix_value() {
    let _fast = test_format::set(Some(2));
    let program = super::b3l_wlfm_tests::honest();
    let build = build_wlfm_under(
        &program,
        super::hash::HasherKind::Poseidon1W16,
        WlfmRate::Two,
        WlfmLevers::with_prep(WlfmPrep::Closing),
        true,
    )
    .expect("the lean fixture builds under the closing binding");
    let a = &build.artifacts;
    assert_eq!(a.stacks.len(), 1, "one closing stack");
    assert_eq!(a.stacks[0].group, a.sizes.len(), "on the closing fork");
    assert!(a.derived_roots().is_empty(), "the roots block absorbs none");
    let proof = prove_wlfm(&program, &build, &[]).expect("proves");
    assert_eq!(proof.prepared.len(), 1, "one closing opening");
    verify_wlfm(a, &proof, &proof.public_words).expect("verifies natively");
    poc_closing_probe(a, &proof, ClosingTamper::None).expect("the honest probe accepts");
    // Values (opening-checked), then points: `PointInAbsorbOnly` leaves the
    // opening honest, so it is refused only through the closing absorb's
    // point absorb (the mutation test for that absorb).
    for tamper in [
        ClosingTamper::BeforeAbsorb,
        ClosingTamper::AfterAbsorb,
        ClosingTamper::PointBeforeAbsorb,
        ClosingTamper::PointInAbsorbOnly,
    ] {
        let refused = poc_closing_probe(a, &proof, tamper);
        assert!(refused.is_err(), "{tamper:?} accepted");
    }
    // A Stacked identity is not a Closing one.
    let stacked = build_wlfm_under(
        &program,
        super::hash::HasherKind::Poseidon1W16,
        WlfmRate::Two,
        WlfmLevers::DEFAULT,
        true,
    )
    .expect("builds stacked");
    assert_ne!(stacked.artifacts.program_id, a.program_id);

    // In-guest: the leg over the closing child executes over its proof.
    let child = WlfmChild {
        artifacts: a.without_columns(),
        num_public_words: proof.public_words.len(),
        cap_mux: None,
    };
    let leg = wlfm_leg_program(&child).expect("the leg emits");
    let arena = wlfm_leg_arena(&child, &proof).expect("the arena builds");
    execute(&leg, &[arena.clone()]).expect("the leg accepts the honest proof");
    // One word of the closing opening changed: refused.
    let closing = wlfm_leg_closing(&child, &proof.prepared[0]).expect("closing words");
    let at = arena.len() - closing.len() + closing.len() / 2;
    let mut bad = arena;
    bad[at][0] += FE::one();
    assert!(
        execute(&leg, &[bad]).is_err(),
        "the leg accepted a changed closing word"
    );
}

/// The closing fork binds every input of `closing_absorb`: one point
/// coordinate, one prefix value, a table index, a height, a count or the group
/// count changed each give another fork state.
#[test]
fn the_closing_absorb_binds_points_values_heads_and_group_count() {
    type X = FieldElement<GoldilocksExtension>;
    let x = |v: u64| X::from(v);
    let mut post = multilinear::whir_hash::whir_sponge();
    post.append_bytes(b"post-roots");
    let points: Vec<Vec<X>> = vec![vec![x(1), x(2), x(3)], vec![x(4), x(5)]];
    let values: Vec<Vec<X>> = vec![vec![x(10), x(11)], vec![x(12), x(13), x(14)]];
    let state =
        |groups: usize, tables: &[DigestedTable<'_>]| closing_absorb(&post, groups, tables).state();
    let honest = || -> Vec<DigestedTable<'_>> {
        vec![
            DigestedTable {
                table: 0,
                num_vars: 3,
                point: &points[0],
                values: &values[0],
            },
            DigestedTable {
                table: 2,
                num_vars: 2,
                point: &points[1],
                values: &values[1],
            },
        ]
    };
    let base = state(4, &honest());
    assert_eq!(base, state(4, &honest()), "deterministic");

    let point = vec![x(4), x(6)];
    let value = vec![x(12), x(13), x(15)];
    let longer = vec![x(12), x(13), x(14), x(0)];
    let mut cases: Vec<(&str, Vec<DigestedTable<'_>>)> = Vec::new();
    let mut t = honest();
    t[1].point = &point;
    cases.push(("a point coordinate", t));
    let mut t = honest();
    t[1].values = &value;
    cases.push(("a prefix value", t));
    let mut t = honest();
    t[1].table = 1;
    cases.push(("a table index", t));
    let mut t = honest();
    t[1].num_vars = 3;
    cases.push(("a height", t));
    let mut t = honest();
    t[1].values = &longer;
    cases.push(("a count", t));
    for (what, tables) in &cases {
        assert_ne!(state(4, tables), base, "{what} changed, same closing fork");
    }
    assert_ne!(
        state(5, &honest()),
        base,
        "the group count changed, same closing fork"
    );
}
