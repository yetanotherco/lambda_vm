//! Where a W-LFM build commits its prepared stacks ([`StackPlace`]) is the
//! prover's choice and never the proof's: held on the card, committed and let
//! go at once (revived at each group's opening), or on the host, every place
//! proves the same bytes, and a build whose stack columns are not the
//! committed ones is refused in each. Without a card (the laptop) the card
//! places commit on the host's fallback, so these pin the retire and revive
//! logic itself; the card's kernels are the box's.

use super::compiler::LfmProgram;
use super::hash::HasherKind;
use super::levels::parse_stacks;
use super::wlfm::{
    StackPlace, WlfmBuild, WlfmLevers, WlfmProof, WlfmRate, build_wlfm_placed, prepare_wlfm,
    test_format, verify_wlfm,
};

fn bytes(proof: &WlfmProof) -> Vec<u8> {
    rkyv::to_bytes::<rkyv::rancor::Error>(proof)
        .expect("a W-LFM proof serializes")
        .to_vec()
}

fn placed(program: &LfmProgram, hasher: HasherKind, place: StackPlace) -> WlfmBuild {
    build_wlfm_placed(program, hasher, WlfmRate::Two, WlfmLevers::DEFAULT, place)
        .unwrap_or_else(|e| panic!("the {place:?} build: {e}"))
}

/// The host part of a build counts the cells its commit takes: every
/// stack's columns at their heights, within the stacked slots they fill.
#[test]
fn a_prebuild_counts_its_prepared_cells() {
    let program = super::wlfm_tests::honest();
    let pre = prepare_wlfm(
        &program,
        super::wlfm_tests::HASHER,
        WlfmRate::Two,
        WlfmLevers::DEFAULT,
    )
    .expect("prepares");
    let cells = pre.prepared_cells();
    let build = pre.commit(StackPlace::Host).expect("commits");
    let want: u64 = build
        .artifacts
        .stacks
        .iter()
        .map(|s| s.layout.num_polys() as u64 * (1u64 << s.layout.n_stack()))
        .sum();
    assert!(
        cells > 0 && cells <= want,
        "{cells} prepared cells in {want} stacked slots"
    );
}

/// The placement knob's words: `auto` (or unset) leaves it to the room; the
/// three places by name; anything else is an error, never a silent default.
#[test]
fn the_stacks_knob_reads_its_words_and_refuses_nonsense() {
    assert_eq!(parse_stacks(None), Ok(None));
    assert_eq!(parse_stacks(Some("")), Ok(None));
    assert_eq!(parse_stacks(Some(" auto ")), Ok(None));
    assert_eq!(parse_stacks(Some("held")), Ok(Some(StackPlace::Card)));
    assert_eq!(
        parse_stacks(Some("retired")),
        Ok(Some(StackPlace::CardRetired))
    );
    assert_eq!(parse_stacks(Some("host")), Ok(Some(StackPlace::Host)));
    assert!(parse_stacks(Some("card")).is_err());
    assert!(parse_stacks(Some("1")).is_err());
}

/// The levels' card pad knob: unset or empty is no pad, a whole number of
/// MiB is that many bytes, anything else is refused.
#[test]
fn the_card_pad_knob_reads_mib_and_refuses_nonsense() {
    use super::levels::parse_card_pad;
    assert_eq!(parse_card_pad(None), Ok(0));
    assert_eq!(parse_card_pad(Some(" ")), Ok(0));
    assert_eq!(parse_card_pad(Some("0")), Ok(0));
    assert_eq!(parse_card_pad(Some("3072")), Ok(3072u64 << 20));
    assert!(parse_card_pad(Some("3G")).is_err());
    assert!(parse_card_pad(Some("-1")).is_err());
}

/// A prove over retired prepared stacks opens each group alone (its revive
/// gets the room the next group's argue would hold beside it) and uploads no
/// group's columns beside another's commit or argue; over held or host stacks
/// the groups open beside the next argue and the next columns go up beside. The bytes are the same
/// (the place tests above, and the stark block's retired-stacks test under
/// both overlaps).
#[test]
fn a_retired_build_opens_each_group_alone() {
    use stark::multilinear_block::PhaseBOverlap;
    let program = super::b3l_wlfm_tests::honest();
    for (place, want) in [
        (StackPlace::Card, PhaseBOverlap::On),
        (StackPlace::Host, PhaseBOverlap::On),
        (StackPlace::CardRetired, PhaseBOverlap::Off),
    ] {
        let build = placed(&program, super::wlfm_tests::HASHER, place);
        assert!(
            build.phase_b_overlap() == want,
            "{place:?}: phase B's overlap"
        );
        assert_eq!(
            build.uploads_beside(),
            want == PhaseBOverlap::On,
            "{place:?}: the next group's columns beside a commit and an argue"
        );
    }
}

/// The levels' card budget knob: unset or empty is the default 85 % of the
/// card, a whole percent from 50 to 95 is that share, anything else is
/// refused.
#[test]
fn the_card_budget_knob_reads_a_percent_and_refuses_nonsense() {
    use super::levels::{CARD_BUDGET_ENV, parse_card_budget};
    assert_eq!(CARD_BUDGET_ENV, "LAMBDA_VM_LEVELS_CARD_BUDGET_PCT");
    assert_eq!(super::levels::LEVELS_CARD_BUDGET_DEFAULT_PCT, 85);
    assert_eq!(parse_card_budget(None), Ok(Some(85)));
    assert_eq!(parse_card_budget(Some("")), Ok(Some(85)));
    assert_eq!(parse_card_budget(Some("80")), Ok(Some(80)));
    assert_eq!(parse_card_budget(Some("85")), Ok(Some(85)));
    assert_eq!(parse_card_budget(Some(" 50 ")), Ok(Some(50)));
    assert_eq!(parse_card_budget(Some("95")), Ok(Some(95)));
    for bad in ["49", "96", "100", "0", "85%", "0.85", "-1", "x"] {
        assert!(parse_card_budget(Some(bad)).is_err(), "{bad}");
    }
}

/// `program`'s build streamed under the planned-overlap knob `on` and phase-B
/// `faults`: its bytes and its groups' stamps; refused proofs and failed
/// verifications are the error.
fn streamed_planned(
    program: &LfmProgram,
    build: &WlfmBuild,
    arenas: &[Vec<super::word::LfmWord>],
    on: bool,
    faults: stark::multilinear_block::OverlapFaults,
) -> Result<(Vec<u8>, Vec<stark::multilinear_block::GroupStamps>), String> {
    super::wlfm::set_overlap_planned_for_test(Some(on));
    super::wlfm::set_overlap_faults_for_test(faults);
    let _ = super::wlfm::take_wlfm_stamps();
    let filled = super::wlfm::execute_and_fill(program, arenas, build.artifacts.hasher)?;
    let proof =
        super::wlfm::prove_wlfm_traces_as(build, filled, true, super::wlfm::WlfmProving::Streamed)?;
    verify_wlfm(&build.artifacts, &proof, &proof.public_words)?;
    let groups = super::wlfm::take_wlfm_stamps()
        .map(|s| s.groups)
        .unwrap_or_default();
    Ok((bytes(&proof), groups))
}

/// The level-shaped probe at one stacked polynomial a group under its stack
/// cap (`levels_probe::PROBE_STACK_LOG`, which the caller sets: two groups,
/// each with a prepared stack, and the count asserted), its build in `place`
/// under `family`.
fn probe_placed(place: StackPlace) -> (LfmProgram, Vec<Vec<super::word::LfmWord>>, WlfmBuild) {
    let (program, arenas) = super::levels_probe::level_program(4, 256);
    let build = placed(&program, super::wlfm_tests::HASHER, place);
    super::levels_probe::assert_probe_groups(&build.artifacts.sizes);
    (program, arenas, build)
}

/// Restores this thread's upload-once knob, its planned-overlap knob and its
/// phase-B faults.
struct UploadOnceRestore;

impl Drop for UploadOnceRestore {
    fn drop(&mut self) {
        super::wlfm::set_upload_once_for_test(None);
        super::wlfm::set_narrow_store_for_test(None);
        super::wlfm::set_narrow_commit_for_test(None);
        super::wlfm::set_overlap_resident_for_test(None);
        super::wlfm::set_overlap_next_columns_for_test(None);
        super::wlfm::set_overlap_planned_for_test(None);
        super::wlfm::set_overlap_faults_for_test(Default::default());
    }
}

/// [`streamed_planned`] (the planned overlap on, as by default) under the
/// upload-once knob `on`.
fn streamed_once(
    program: &LfmProgram,
    build: &WlfmBuild,
    arenas: &[Vec<super::word::LfmWord>],
    on: bool,
    faults: stark::multilinear_block::OverlapFaults,
) -> Result<(Vec<u8>, Vec<stark::multilinear_block::GroupStamps>), String> {
    super::wlfm::set_upload_once_for_test(Some(on));
    streamed_planned(program, build, arenas, true, faults)
}

/// ★ Box gate, its own process under `LAMBDA_VM_NO_GPU_COLUMNS=1` (read once
/// a process, so never beside the other tests): with every column store kept
/// off the card, the upload once uses no store and stamps none refused or
/// planned out, in every place and family, and proves the held bytes. Without
/// the word the test refuses to run rather than pass vacuously.
#[test]
#[ignore = "box gate: run alone with LAMBDA_VM_NO_GPU_COLUMNS=1"]
fn under_no_gpu_columns_the_upload_once_stamps_no_refusal() {
    assert!(
        multilinear::gpu::columns_disabled(),
        "run with LAMBDA_VM_NO_GPU_COLUMNS=1"
    );
    let _restore = UploadOnceRestore;
    let _fast = test_format::set(Some(2));
    // The probe at a stack of 2^21: two groups at one polynomial a group
    // under the format's cut (`levels_probe::PROBE_STACK_LOG`).
    let _stack = test_format::set_stack_log(super::levels_probe::PROBE_STACK_LOG);
    let _groups = test_format::set_group_polys(1);
    {
        let (program, arenas, held) = probe_placed(StackPlace::Card);
        let (want, _) = streamed_once(&program, &held, &arenas, false, Default::default())
            .expect("the held build proves");
        for place in [StackPlace::CardRetired, StackPlace::Card, StackPlace::Host] {
            let (_, _, build) = probe_placed(place);
            let (got, groups) = streamed_once(&program, &build, &arenas, true, Default::default())
                .unwrap_or_else(|e| panic!("BLAKE3 {place:?}: {e}"));
            assert!(got == want, "BLAKE3 {place:?}: the held bytes");
            assert!(
                groups.iter().all(|s| !s.upload_once.used
                    && !s.upload_once.refused
                    && !s.upload_once.planned_out),
                "BLAKE3 {place:?}: no store, none refused or planned out"
            );
        }
    }
}

/// The narrow-store knob's name and default (on).
#[test]
fn the_narrow_store_knob_is_named_and_on_by_default() {
    use super::wlfm::{NARROW_STORE_ENV, narrow_store};
    assert_eq!(NARROW_STORE_ENV, "LAMBDA_VM_LEVELS_NARROW_STORE");
    if std::env::var_os(NARROW_STORE_ENV).is_none() {
        assert!(narrow_store());
    }
}

/// The narrow-commit knob's name; it is on by default in the form
/// `NARROW_COMMIT_DEFAULT`, `0` turns it off, and `1` (one pageable copy a run)
/// and `2` (the pinned staging) pick a form.
#[test]
fn the_narrow_commit_knob_is_named_and_on_by_default() {
    use super::wlfm::{
        NARROW_COMMIT_DEFAULT, NARROW_COMMIT_ENV, narrow_commit, narrow_commit_mode_word,
        narrow_commit_word,
    };
    assert_eq!(NARROW_COMMIT_ENV, "LAMBDA_VM_LEVELS_NARROW_COMMIT");
    assert!(matches!(NARROW_COMMIT_DEFAULT, 1 | 2));
    if std::env::var_os(NARROW_COMMIT_ENV).is_none() {
        assert!(narrow_commit());
        assert_eq!(
            super::wlfm::narrow_commit_staged(),
            NARROW_COMMIT_DEFAULT == 2
        );
    }
    for (word, on) in [
        (None, true),
        (Some(""), true),
        (Some("0"), false),
        (Some(" 0 "), false),
        (Some("on"), true),
        (Some("1"), true),
        (Some(" 1 "), true),
        (Some("2"), true),
        (Some("3"), true),
    ] {
        assert_eq!(narrow_commit_word(word), on, "{word:?}");
    }
    assert_eq!(narrow_commit_mode_word(Some("0")), 0);
    assert_eq!(narrow_commit_mode_word(Some("1")), 1);
    assert_eq!(narrow_commit_mode_word(Some(" 2 ")), 2);
    assert_eq!(narrow_commit_mode_word(Some("3")), NARROW_COMMIT_DEFAULT);
    assert_eq!(narrow_commit_mode_word(None), NARROW_COMMIT_DEFAULT);
}

mod narrow_commit_moves_no_bytes {}

/// The levels' phase-B plan steps are on by default; a test's override is
/// this thread's and `None` restores the default.
#[test]
fn the_phase_b_plan_steps_are_on_by_default() {
    use super::wlfm::{
        overlap_next_columns, overlap_planned, overlap_resident, set_overlap_next_columns_for_test,
        set_overlap_planned_for_test, set_overlap_resident_for_test, set_upload_once_for_test,
        upload_once,
    };
    let all = || {
        (
            overlap_planned(),
            upload_once(),
            overlap_resident(),
            overlap_next_columns(),
        )
    };
    assert_eq!(all(), (true, true, true, true), "the defaults");
    for on in [false, true] {
        set_overlap_planned_for_test(Some(on));
        set_upload_once_for_test(Some(on));
        set_overlap_resident_for_test(Some(on));
        set_overlap_next_columns_for_test(Some(on));
        assert_eq!(all(), (on, on, on, on), "the overrides");
    }
    set_overlap_planned_for_test(None);
    set_upload_once_for_test(None);
    set_overlap_resident_for_test(None);
    set_overlap_next_columns_for_test(None);
    assert_eq!(all(), (true, true, true, true), "restored");
}
