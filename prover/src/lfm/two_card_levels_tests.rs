//! The recursion levels' phase B over two cards (`LAMBDA_VM_TWO_CARD_LEVELS`):
//! a level's groups split over two drivers, each group on its own fork of the
//! post-roots transcript and its share put back by group index, so the level
//! proof is the same.
//!
//! Card tests only (the module builds under `cuda`; each `#[ignore]`, run alone): the same small level split onto the
//! second card (card 1 with two cards, a second backend of card 0 forced with
//! one), a root of a group proved there swapped, is refused. The driver's
//! byte identities on a real BLAKE3 block, one card and two, are in
//! `levels_tests`.

use super::wlfm::{
    StackPlace, WlfmBuild, WlfmLevers, WlfmProof, WlfmProving, WlfmRate, build_wlfm_placed,
    execute_and_fill, prove_wlfm_traces_as, set_levels_split_on_host_for_test, take_wlfm_stamps,
    test_format, verify_wlfm,
};
use crate::lfm::HasherKind;

/// Restores this thread's levels' split on the host when dropped.
struct OnHost;

impl Drop for OnHost {
    fn drop(&mut self) {
        set_levels_split_on_host_for_test(false);
    }
}

/// The level-shaped probe program (lean compressions over hinted leaves and
/// paths, extension multiply-adds; one stacked polynomial a group, so several
/// groups; its prepared stacks retired), proved streamed (the levels' path) with its phase B split over
/// two drivers on the host or not; the build, the proof, verified, and each
/// group's (card, polynomials).
fn proved(split_on_host: bool) -> (WlfmBuild, WlfmProof, Vec<(u8, usize)>) {
    let hasher = HasherKind::Poseidon1W16;
    let (level, arenas) = super::levels_probe::level_program(4, 256);
    // The probe at a stack of 2^21: two groups at one polynomial a group
    // under the format's cut (`levels_probe::PROBE_STACK_LOG`).
    let _stack = test_format::set_stack_log(super::levels_probe::PROBE_STACK_LOG);
    // Its prepared stacks retired, as level 1's are on a real block: a held
    // stack pins its group to card 0, a retired one does not.
    let built = build_wlfm_placed(
        &level,
        hasher,
        WlfmRate::Two,
        WlfmLevers::DEFAULT,
        StackPlace::CardRetired,
    )
    .expect("the W-LFM build");
    super::levels_probe::assert_probe_groups(&built.artifacts.sizes);
    let filled = execute_and_fill(&level, &arenas, hasher).expect("executes");
    let _on_host = OnHost;
    set_levels_split_on_host_for_test(split_on_host);
    let _ = take_wlfm_stamps();
    let proof = prove_wlfm_traces_as(&built, filled, true, WlfmProving::Streamed).expect("proves");
    let groups: Vec<(u8, usize)> = take_wlfm_stamps()
        .expect("the prove's stamps")
        .groups
        .iter()
        .map(|g| (g.card, g.polys))
        .collect();
    verify_wlfm(&built.artifacts, &proof, &proof.public_words).expect("verifies");
    (built, proof, groups)
}

fn cards(groups: &[(u8, usize)]) -> Vec<u8> {
    groups.iter().map(|g| g.0).collect()
}

/// Each group's first root in the proof's roots block: the block holds every
/// group's round-0 trees in group order.
fn first_roots(built: &WlfmBuild, proof: &WlfmProof, groups: &[(u8, usize)]) -> Vec<usize> {
    let mut at = 0usize;
    let mut first = Vec::with_capacity(groups.len());
    for &(_, polys) in groups {
        first.push(at);
        at += multilinear::stacked_eval::round0_trees(polys, &built.artifacts.config).len();
    }
    assert_eq!(at, proof.proof.roots.len(), "the roots block's length");
    first
}

/// ★ Card, run alone. The small level split onto the second card under the
/// levels' knob (`auto` on card 1 with two cards, forced on a second backend
/// of card 0 with one) proves and verifies, a group was proved there, and one
/// root of such a group swapped for another group's is refused.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "card: run alone"]
fn a_level_proof_split_onto_the_second_card_with_a_root_swapped_is_refused() {
    use math_cuda::device::{
        TwoCardSplit, card_count, set_two_card_levels_for_test, set_two_card_split_for_test,
    };
    struct Restore;
    impl Drop for Restore {
        fn drop(&mut self) {
            set_two_card_levels_for_test(None);
            set_two_card_split_for_test(None);
        }
    }
    let _restore = Restore;
    assert!(multilinear::gpu::reserve_budget() > 0, "needs a card");
    let _fast = test_format::set(Some(2));
    // The probe at a stack of 2^21: two groups at one polynomial a group
    // under the format's cut (`levels_probe::PROBE_STACK_LOG`).
    let _stack = test_format::set_stack_log(super::levels_probe::PROBE_STACK_LOG);
    // One stacked polynomial a group: a level of several groups to split.
    let _groups = test_format::set_group_polys(1);
    set_two_card_split_for_test(Some(TwoCardSplit::Off));
    set_two_card_levels_for_test(Some(if card_count() >= 2 {
        TwoCardSplit::Auto
    } else {
        TwoCardSplit::Forced
    }));
    assert!(
        multilinear::gpu::two_card_levels_on(),
        "the levels' split on"
    );
    assert!(
        !multilinear::gpu::two_card_split_on(),
        "the base's split stays off"
    );
    assert!(
        multilinear::gpu::two_card_split_ready(),
        "the second card ready"
    );
    let (built, two, groups) = proved(false);
    let cards = cards(&groups);
    println!("TWO-CARD LEVELS on the second card: groups by card {cards:?}");
    let first = first_roots(&built, &two, &groups);
    let roots = &two.proof.roots;
    let g = (0..cards.len())
        .find(|&g| cards[g] == 1)
        .expect("a group on the second card");
    let other = (0..cards.len())
        .find(|&h| roots[first[h]] != roots[first[g]])
        .expect("another group's root");
    let mut swapped = two.clone();
    swapped.proof.roots[first[g]] = roots[first[other]];
    assert!(
        verify_wlfm(&built.artifacts, &swapped, &swapped.public_words).is_err(),
        "group {g}'s root swapped for group {other}'s was accepted"
    );
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "card: run alone with two or four explicit backends"]
fn indexed_level_prepared_stacks_follow_their_groups() {
    let _fast = test_format::set(Some(2));
    let _groups = test_format::set_group_polys(1);
    let _stack = test_format::set_stack_log(12);
    let hasher = HasherKind::Poseidon1W16;
    let (program, arenas) = super::levels_probe::level_program(4, 16);
    let topology = multilinear::gpu::indexed_cards()
        .unwrap()
        .expect("set LAMBDA_VM_CARDS");
    assert!(matches!(topology.len(), 2 | 4));
    let declines = multilinear::gpu::cross_card_declines();
    let prove = |place| {
        let build = build_wlfm_placed(&program, hasher, WlfmRate::Two, WlfmLevers::DEFAULT, place)
            .expect("level stacks build");
        assert!(
            build.artifacts.sizes.len() >= topology.len(),
            "the fixture needs a group for each backend"
        );
        let filled = execute_and_fill(&program, &arenas, hasher).expect("executes");
        let proof = prove_wlfm_traces_as(&build, filled, true, WlfmProving::Streamed)
            .expect("level proves");
        let groups = take_wlfm_stamps().expect("the level stamps").groups;
        verify_wlfm(&build.artifacts, &proof, &proof.public_words).expect("verifies");
        (build, proof, groups)
    };
    let (held, proof, groups) = prove(StackPlace::Card);
    assert!(
        held.artifacts
            .stacks
            .iter()
            .any(|s| groups[s.group].card > 0)
    );
    for stack in &held.artifacts.stacks {
        let group = &groups[stack.group];
        assert_eq!(
            group.commit_card, group.card,
            "group {} keeps its owner",
            stack.group
        );
    }
    let mut committers: Vec<_> = groups.iter().map(|g| usize::from(g.commit_card)).collect();
    committers.sort_unstable();
    committers.dedup();
    let mut expected = topology.clone();
    expected.sort_unstable();
    assert_eq!(committers, expected);
    drop(held);
    // The raw archive retains field representations from the commit path.
    // Compare canonical bytes when the stack policy changes.
    let canonical = super::wire::encode(&proof);
    for place in [StackPlace::CardRetired, StackPlace::Host] {
        let (_, other, _) = prove(place);
        assert!(
            super::wire::encode(&other) == canonical,
            "{place:?} changed the canonical proof bytes",
        );
    }
    assert_eq!(multilinear::gpu::cross_card_declines(), declines);
}

#[cfg(feature = "test-cuda-faults")]
#[test]
#[ignore = "card: two explicit backends, retention off"]
fn prepared_retirement_error_quarantines_its_backend_and_allows_a_fresh_prove() {
    use math_cuda::device;
    use multilinear::gpu;

    let _fast = test_format::set(Some(2));
    let _groups = test_format::set_group_polys(1);
    let _stack = test_format::set_stack_log(12);
    let topology = gpu::indexed_cards().unwrap().expect("set LAMBDA_VM_CARDS");
    assert_eq!(topology, [0, 1]);
    let (program, arenas) = super::levels_probe::level_program(4, 16);
    let hasher = HasherKind::Poseidon1W16;
    let build = || {
        build_wlfm_placed(
            &program,
            hasher,
            WlfmRate::Two,
            WlfmLevers::DEFAULT,
            StackPlace::CardRetired,
        )
    };
    let settled = || {
        topology
            .iter()
            .map(|&card| {
                gpu::in_indexed_card(card, || {
                    device::drain_untrimmed().unwrap();
                    (gpu::ledger_reserved(), device::pool_used_bytes().unwrap().0)
                })
            })
            .collect::<Vec<_>>()
    };
    drop(build().expect("warm device commits"));
    let baseline = settled();
    math_cuda::whir::fail_top_readback_for_test(1);
    let err = build()
        .err()
        .expect("retirement must report the readback failure");
    assert!(
        err.contains("prepared stack on card 1")
            && err.contains("retiring its prepared stack: DeviceFailed"),
        "{err}"
    );
    assert_eq!(gpu::indexed_cards().unwrap().unwrap(), [0]);
    assert_eq!(settled(), baseline);
    let build = build().expect("prepared stacks rebuild on the surviving card");
    let filled = execute_and_fill(&program, &arenas, hasher).expect("executes");
    let proof = prove_wlfm_traces_as(&build, filled, true, WlfmProving::Streamed)
        .expect("fresh level proves");
    let stamps = take_wlfm_stamps().expect("the level stamps");
    assert!(
        stamps
            .groups
            .iter()
            .all(|g| g.card == 0 && g.commit_card == 0)
    );
    verify_wlfm(&build.artifacts, &proof, &proof.public_words).expect("fresh proof verifies");
}
