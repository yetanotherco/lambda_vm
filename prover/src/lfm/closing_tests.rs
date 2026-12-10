//! PoC (G2, never merged): a level under the closing binding
//! ([`WlfmPrep::Closing`]) on the lean fixture program: it proves, verifies
//! natively, and its leg executes in-guest over its proof; a prefix value
//! changed before or after the closing absorb is refused natively, and a
//! changed word of the closing opening is refused in-guest.

use super::executor::execute;
use super::wlfm::{
    ClosingTamper, WlfmLevers, WlfmPrep, WlfmRate, build_wlfm_under, poc_closing_probe,
    prove_wlfm, test_format, verify_wlfm,
};
use super::wlfm_leg::{WlfmChild, wlfm_leg_arena, wlfm_leg_closing, wlfm_leg_program};
use crate::tables::types::FE;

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
    for tamper in [ClosingTamper::BeforeAbsorb, ClosingTamper::AfterAbsorb] {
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
