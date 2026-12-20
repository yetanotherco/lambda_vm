//! The closing-level fixture other tests share: the lean fixture built under the fixed
//! chain's level-1 levers, with the tests' thread settings.

use super::wlfm::{WlfmLevers, WlfmPrep, WlfmRate, build_wlfm_under, test_format};

/// The lean fixture under the fixed chain's level-1 levers (a closing level),
/// one stacked polynomial a group so that it has several groups.
pub(crate) fn closing_fixture() -> (super::compiler::LfmProgram, super::wlfm::WlfmBuild) {
    use super::levels::{ChainKind, DEFAULT_BLOCK_LAST, levers_bound};
    let program = super::b3l_wlfm_tests::honest();
    let levers: WlfmLevers = levers_bound(DEFAULT_BLOCK_LAST, ChainKind::FixedClosing, 1, false);
    assert_eq!(levers.prep, WlfmPrep::Closing);
    // The two owners fill on threads of their own.
    super::wlfm::canon_tiers::publish_natural(&program);
    let build = build_wlfm_under(&program, HASHER, WlfmRate::Two, levers, true)
        .expect("the lean fixture builds under the fixed chain's level-1 levers");
    (program, build)
}

pub(crate) const HASHER: super::hash::HasherKind = super::hash::HasherKind::Poseidon1W16;

/// The tests' thread settings: few queries, no grind, one stacked polynomial
/// a group. Thread-local, so each side's thread takes them.
pub(crate) fn settings() -> (test_format::Override, test_format::GroupPolysOverride) {
    (test_format::set(Some(2)), test_format::set_group_polys(1))
}
