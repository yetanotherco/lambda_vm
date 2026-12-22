//! The closing-level fixture other tests share: the lean fixture built under level-1 closing
//! levers, with the tests' thread settings.

use super::wlfm::{WlfmLevers, WlfmPrep, WlfmRate, build_wlfm_under, test_format};

/// The lean fixture under level-1 closing levers (a closing level),
/// one stacked polynomial a group so that it has several groups.
pub(crate) fn closing_fixture() -> (super::compiler::LfmProgram, super::wlfm::WlfmBuild) {
    use super::levels::{DEFAULT_BLOCK_LAST, level_cuts, levers_for};
    let program = super::b3l_wlfm_tests::honest();
    // A non-last level on one closing stack under the format's levers and level 1's keyed cuts
    // (what the removed fixed chain's level 1 took).
    let levers = WlfmLevers {
        prep: WlfmPrep::Closing,
        cuts: level_cuts(1),
        ..levers_for(DEFAULT_BLOCK_LAST, false)
    };
    assert_eq!(levers.prep, WlfmPrep::Closing);
    // The two owners fill on threads of their own.
    super::wlfm::canon_tiers::publish_natural(&program);
    let build = build_wlfm_under(&program, HASHER, WlfmRate::Two, levers, true)
        .expect("the lean fixture builds under level-1 closing levers");
    (program, build)
}

pub(crate) const HASHER: super::hash::HasherKind = super::hash::HasherKind::Poseidon1W16;

/// The tests' thread settings: few queries, no grind, one stacked polynomial
/// a group. Thread-local, so each side's thread takes them.
pub(crate) fn settings() -> (test_format::Override, test_format::GroupPolysOverride) {
    (test_format::set(Some(2)), test_format::set_group_polys(1))
}
