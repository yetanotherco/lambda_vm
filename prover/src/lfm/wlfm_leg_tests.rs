//! Laptop gates for the W-leg ([`super::wlfm_leg`]): the in-guest verifier of
//! one W-LFM proof executes an honest child's arena at each rate a child is
//! proved at, republishes its words, and has no execution for a child whose
//! proof was tampered anywhere the leg reads; each commit-time-answer check is
//! load-bearing; a child the leg cannot check is refused at emit time.
//!
//! The fixture is [`super::wlfm_tests`]'s program, at a small query count so
//! the leg stays a laptop-sized program.

use super::wlfm::{WlfmBuild, WlfmLevers, WlfmPrep, WlfmRate, test_format};
use super::wlfm_leg::{WlfmChild, wlfm_leg_program};
use super::wlfm_tests::{build, honest, under};

fn child_of(build: &WlfmBuild, words: usize) -> WlfmChild {
    WlfmChild {
        artifacts: build.artifacts.clone(),
        num_public_words: words,
        cap_mux: None,
    }
}

/// ⛔ The in-guest count trap: a child whose stacks settle fewer of a table's
/// preprocessed columns than its AIR declares, or none, is refused at emit
/// time — the leg's table walk checks no preprocessed column itself.
#[test]
fn the_leg_refuses_a_child_whose_stacks_leave_a_prefix_unbound() {
    let _small = test_format::set(Some(12));
    let program = honest();
    let build = build(&program, WlfmRate::Two);
    let mut short = child_of(&build, 4);
    let stack = short
        .artifacts
        .stacks
        .iter_mut()
        .find(|s| !s.tables.is_empty())
        .expect("a stack");
    stack.tables[0].1 -= 1;
    assert!(wlfm_leg_program(&short).is_err());
    let mut bare = child_of(&build, 4);
    bare.artifacts.stacks.clear();
    assert!(wlfm_leg_program(&bare).is_err());
}

/// ⛔ A child only the host can check is refused at emit time: one bound by
/// evaluation (no stack to open in-guest), one whose chains stop at a final
/// polynomial, one on the byte-minimising schedule.
#[test]
fn the_leg_refuses_a_child_only_the_host_can_check() {
    let _small = test_format::set(Some(12));
    let program = honest();
    for levers in [
        WlfmLevers::with_prep(WlfmPrep::Evaluated),
        WlfmLevers {
            prep: WlfmPrep::Stacked,
            final_poly: multilinear::whir_chain::FinalPoly::Vars(6),
            fold: None,
            grind: None,
            first_fold: None,
            shrink: None,
            argue_bin: None,
        },
        super::wlfm_tests::folds_levers(WlfmPrep::Stacked),
    ] {
        let build = under(&program, WlfmRate::Sixteen, levers);
        let child = child_of(&build, 4);
        assert!(wlfm_leg_program(&child).is_err(), "{levers:?}");
    }
}
