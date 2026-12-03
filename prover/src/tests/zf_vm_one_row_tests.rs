//! LFM one-row proof and replay checks.

use stark::proof::options::OneRowMode;

#[test]
fn an_lfm_proof_round_trips_at_one_row() {
    use crate::lfm::proof::{lfm_prove, lfm_verify};
    use crate::lfm::registry::{LfmProgramKind, build_artifacts};
    use crate::tables::types::FE;
    let mut o = stark::proof::options::GoldilocksCubicProofOptions::with_blowup(4).unwrap();
    o.format.one_row = OneRowMode::On;
    let program = LfmProgramKind::TrivialV0.program();
    let artifacts = build_artifacts(&program, &o);
    assert!(artifacts.one_row_roots.is_some());
    let arenas: Vec<Vec<crate::lfm::word::LfmWord>> = vec![
        (0..4u64)
            .map(|i| core::array::from_fn(|j| FE::from(1_000 * (i + 1) + j as u64)))
            .collect(),
    ];
    let proved = lfm_prove(&program, &artifacts, &arenas, &o).expect("one-row LFM prove");
    for p in &proved.proof.proofs {
        assert!(
            p.deep_poly_openings[0]
                .main_trace_polys
                .evaluations_sym
                .is_empty()
        );
    }
    assert!(
        lfm_verify(
            LfmProgramKind::TrivialV0,
            &proved.proof,
            &proved.public_words,
            &o
        )
        .expect("built at run time under one row"),
        "an honest one-row LFM proof must verify"
    );
}

/// ★ REGRESSION: one-row PREPROCESSED tables and the Phase-A
/// replay. The prover absorbs each preprocessed table's root OF ITS LEAF
/// LAYOUT before sampling the shared LogUp `z`, `α`; the verify paths recover
/// `z`, `α` with `crate::replay_transcript_phase_a_view`, which absorbed the
/// ROW-PAIR root unconditionally. For a one-row preprocessed table the replay
/// then diverges, and every expected balance that depends on `z`, `α` is
/// wrong: an honest proof is rejected. The balance depends on them only when
/// something is published — the LFM public words, the VM commit bus — which
/// is why a VM proof without public output (`test_mul_8`) verified anyway.
///
/// At the wrap's options (blowup 4, terminal 2^8, 128-bit queries) under
/// `one_row = auto`, as the block tree proves its LFM wraps: layouts MIX
/// within one proof and at least one preprocessed chip goes one-row (asserted,
/// so this keeps exercising the bug). Verified through
/// `verify_against_artifacts` — the call the tree harness makes before
/// harvesting a child (`per_table_aggregator_tests::real_child_timed`) — and
/// through `lfm_verify`.
#[test]
fn an_lfm_proof_at_the_wrap_options_round_trips_at_one_row_auto() {
    use crate::lfm::proof::{lfm_prove, lfm_verify, verify_against_artifacts};
    use crate::lfm::registry::{LfmProgramKind, build_artifacts};
    use crate::tables::types::FE;
    use stark::leaf_layout::table_leaf_layout;
    let mut o = stark::proof::options::GoldilocksCubicProofOptions::with_blowup(4).unwrap();
    o.fri_final_poly_log_degree = 8;
    o.format.one_row = OneRowMode::Auto;
    let program = LfmProgramKind::TrivialV0.program();
    let artifacts = build_artifacts(&program, &o);
    let arenas: Vec<Vec<crate::lfm::word::LfmWord>> = vec![
        (0..4u64)
            .map(|i| core::array::from_fn(|j| FE::from(1_000 * (i + 1) + j as u64)))
            .collect(),
    ];
    let proved = lfm_prove(&program, &artifacts, &arenas, &o).expect("auto LFM prove");
    assert!(
        !proved.public_words.is_empty(),
        "the balance must depend on z and alpha: the program publishes"
    );

    let mut airs = crate::lfm::airs::LfmAirs::new_chunked(
        &artifacts.roots,
        &artifacts.blake3_chunk_roots,
        &o,
        artifacts.keccak_rnd_chunks,
        artifacts.hasher,
        artifacts.chip_set,
    );
    airs = airs.with_one_row_roots(artifacts.one_row_roots.as_ref().expect("built"));
    let refs = airs.air_refs();
    let (mut prep_rows, mut rows, mut pairs) = (0usize, 0usize, 0usize);
    for (air, p) in refs.iter().zip(&proved.proof.proofs) {
        let layout = table_leaf_layout(*air, p.trace_length);
        println!(
            "ZF FIX-S2 layout {:<12} 2^{:<2} {layout:?}",
            air.name(),
            p.trace_length.trailing_zeros()
        );
        if layout.is_one_row() {
            rows += 1;
            prep_rows += usize::from(air.is_preprocessed());
        } else {
            pairs += 1;
        }
    }
    println!(
        "ZF FIX-S2 LFM one_row=auto: {rows} one-row, {pairs} row-pair, {prep_rows} one-row preprocessed"
    );
    assert!(
        prep_rows >= 1 && pairs >= 1,
        "the fixture must mix layouts with a one-row preprocessed chip \
         ({prep_rows} one-row preprocessed, {pairs} row-pair)"
    );

    assert!(
        verify_against_artifacts(&artifacts, &proved.proof, &proved.public_words, &o),
        "an honest one-row-auto LFM proof must verify (the tree harness's call)"
    );
    assert!(
        lfm_verify(
            LfmProgramKind::TrivialV0,
            &proved.proof,
            &proved.public_words,
            &o
        )
        .expect("built at run time under one row"),
        "an honest one-row-auto LFM proof must verify through lfm_verify"
    );
    // Still bound to the claimed words: one moved public word rejects.
    let mut wrong = proved.public_words.clone();
    wrong[0].1[0] += FE::from(1u64);
    assert!(
        !verify_against_artifacts(&artifacts, &proved.proof, &wrong, &o),
        "a moved public word must be rejected"
    );
}
