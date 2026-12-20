//! The block proved in one multilinear proof (`crate::block_whir`): round
//! trips at one group and at many, KECCAK_RND split into chunks, the hold
//! between the phases moving no byte, and one refusal per check the block adds.

use crate::block_whir::{
    self, BlockFormat, BlockOptions, BlockWhirProof, Deviations, prove_block_whir_with,
    verify_block_whir,
};
use crate::tables::MaxRowsConfig;
use crate::tables::trace_builder::{CutPadding, RowFamilies};
use crate::test_utils::{E, asm_elf_bytes};
use crate::zf_format::ZfFormat;
use math::field::element::FieldElement;
use multilinear::whir_chain::{ArgueFormat, StackVars};
use stark::multilinear_block::block_groups;
use stark::multilinear_table::batched::VerifierChecks;
use stark::proof::options::ProofOptions;

/// The production format; one group holds a small program whole.
fn one_group() -> BlockFormat {
    BlockFormat {
        zf: ZfFormat::DEFAULT,
        group_polys: block_whir::BLOCK_GROUP_POLYS,
        b3_rounds: crate::block_whir::B3Rounds::WHIR3,
        max_groups: block_whir::BLOCK_MAX_GROUPS,
        prepared: true,
        argue: ArgueFormat::PerTable,
        group: multilinear::whir_chain::GroupFold::PerPoly,

        leaf_query: crate::lfm::whir_chain::LeafQuery::V1,
        keccak_rnd: crate::tables::keccak_rnd::KeccakRndForm::Full,
        ecdas: crate::tables::ecdas::EcdasForm::Bytes,
        page_run_log2: 0,
    }
}

/// A stack of 2^10 and two polynomials a group: a small program spans several
/// groups, which is the block's shape at a size a test can prove.
pub(super) fn many_groups() -> BlockFormat {
    let mut zf = ZfFormat::DEFAULT;
    zf.whir_stack = StackVars::new(10).expect("a valid stack");
    BlockFormat {
        zf,
        group_polys: 2,
        b3_rounds: crate::block_whir::B3Rounds::WHIR3,
        max_groups: block_whir::BLOCK_MAX_GROUPS,
        prepared: true,
        argue: ArgueFormat::PerTable,
        group: multilinear::whir_chain::GroupFold::PerPoly,

        leaf_query: crate::lfm::whir_chain::LeafQuery::V1,
        keccak_rnd: crate::tables::keccak_rnd::KeccakRndForm::Full,
        ecdas: crate::tables::ecdas::EcdasForm::Bytes,
        page_run_log2: 0,
    }
}

pub(crate) fn options(max_rows: MaxRowsConfig, keccak_rnd_rows_log2: usize) -> BlockOptions {
    BlockOptions {
        max_rows,
        keccak_rnd_rows_log2,
        ecdas_rows_log2: block_whir::BLOCK_ECDAS_ROWS_LOG2,
        keccak_rows_log2: block_whir::BLOCK_KECCAK_ROWS_LOG2,
        copy_rows_log2: block_whir::BLOCK_COPY_ROWS_LOG2,
        drop_levels: multilinear::whir_commit::TreeDrop::uniform(3),
        window_log2: Some(crate::block_whir::BLOCK_WINDOW_LOG2),
        drop_streamed_ops: false,
        layout_workers: 0,
        layout_ahead: Some(2),
        // Every table packed on a card, so a box run walks the narrow path at a
        // test's size.
        narrow: stark::multilinear_block::Narrowing::Card { min_cells: 0 },
        upload_ahead: true,
        memlog: false,
        // The rest laid out in waves of 1 MiB: several at a test's size.
        finish_keccak_rnd_chunks: true,
        finish_cuts: true,
        finish_stream: true,
        rest_layout_bytes: Some(1 << 20),
        rest_build_bytes: None,
        pack_finished: true,
        gpack: true,
        regen: None,
        phase_b_overlap: stark::multilinear_block::PhaseBOverlap::Off,
    }
}

fn prove_with(
    elf: &[u8],
    format: &BlockFormat,
    options: &BlockOptions,
    deviations: &Deviations,
) -> BlockWhirProof {
    prove_block_whir_with(
        elf,
        &[],
        &ProofOptions::default_test_options(),
        format,
        options,
        deviations,
    )
    .expect("prove")
    .0
}

fn prove(elf: &[u8], format: &BlockFormat, options: &BlockOptions) -> BlockWhirProof {
    prove_with(elf, format, options, &Deviations::default())
}

fn verify(proof: &BlockWhirProof, elf: &[u8], format: &BlockFormat) -> bool {
    verify_block_whir(proof, elf, &ProofOptions::default_test_options(), format).unwrap_or(false)
}

fn groups_of(proof: &BlockWhirProof) -> usize {
    proof.proof.columns.len()
}

/// Each table's kind, in the statement's order.
fn kinds_of(proof: &BlockWhirProof, elf: &[u8], format: &BlockFormat) -> Vec<String> {
    let opts = ProofOptions::default_test_options();
    let frame = block_whir::block_frame(proof.statement(), elf, &opts, format).expect("frame");
    let airs = frame.airs.air_refs();
    airs.iter()
        .map(|air| block_whir::slot_plan::kind_of(air.name()))
        .collect()
}

/// Holds the slot plan's rule for the page and once-a-block tables: they share groups with nothing
/// else, so that those groups' openings do not follow what a block runs. Returns those groups.
fn page_groups(proof: &BlockWhirProof, kinds: &[String]) -> Vec<Vec<u32>> {
    let own = |t: &u32| block_whir::slot_plan::is_page_or_fixed(&kinds[*t as usize]);
    let groups: Vec<_> = proof.groups.iter().filter(|g| g.iter().any(own)).collect();
    assert!(!groups.is_empty(), "no page group: {:?}", proof.groups);
    for g in &groups {
        assert!(g.iter().all(own), "a page group with another table: {g:?}");
    }
    groups.into_iter().cloned().collect()
}

/// `one_group`'s cap would take every table in one group. The slot plan makes two: the page and
/// once-a-block tables always have their own, whose prepared roots the verifier key holds.
#[test]
fn one_group_whir_statement_and_prepared_opening_checks() {
    let elf = asm_elf_bytes("sub");
    let format = one_group();
    let honest = prove(&elf, &format, &options(MaxRowsConfig::default(), 16));
    a_program_proves_and_verifies_as_one_block(&elf, &format, &honest);
    the_verifier_refuses_one_group_over_the_maximum(&elf, &format, honest.clone());
    a_tampered_public_output_is_refused(&elf, &format, honest.clone());
    a_restated_table_height_is_refused(&elf, &format, honest.clone());
    an_extra_root_is_refused(&elf, &format, honest.clone());
    a_missing_prepared_opening_is_refused(&elf, &format, honest.clone());
    the_block_carries_decodes_prepared_opening(&elf, &format, &honest);
}

fn a_program_proves_and_verifies_as_one_block(
    elf: &[u8],
    format: &BlockFormat,
    proof: &BlockWhirProof,
) {
    assert_eq!(groups_of(proof), 2, "the page group and one other");
    assert_eq!(page_groups(proof, &kinds_of(proof, elf, format)).len(), 1);
    assert!(verify(proof, elf, format));
}

/// ★ `LAMBDA_VM_ZF_WHIR_GRIND_BITS` on the block: the grind bits, and the Q
/// they buy back, are the verifier's constants, never the proof's. A block
/// ground at 18 bits verifies under 18 and is refused by a verifier at 20; a
/// block ground at 20 is refused by a verifier at 18.
#[test]
#[cfg_attr(feature = "test-security", ignore = "requires production posture")]
fn a_block_ground_at_18_bits_is_refused_by_a_verifier_at_20() {
    let at = |bits: u8| BlockFormat {
        zf: ZfFormat {
            whir_grind_bits: bits,
            ..many_groups().zf
        },
        ..many_groups()
    };
    let (c18, c20) = (
        at(18).chain_config(&[(1, 27)]),
        at(20).chain_config(&[(1, 27)]),
    );
    assert_eq!(
        (
            c18.num_queries,
            c18.grind.query,
            c20.num_queries,
            c20.grind.query
        ),
        (229, 18, 225, 20)
    );
    let elf = asm_elf_bytes("sub");
    let options = options(MaxRowsConfig::small(), 3);
    let ground18 = prove(&elf, &at(18), &options);
    assert!(verify(&ground18, &elf, &at(18)), "the control at 18 bits");
    assert!(
        !verify(&ground18, &elf, &at(20)),
        "a verifier at 20 bits must refuse a block ground at 18"
    );
    let ground20 = prove(&elf, &at(20), &options);
    assert!(verify(&ground20, &elf, &at(20)), "the control at 20 bits");
    assert!(
        !verify(&ground20, &elf, &at(18)),
        "a verifier at 18 bits must refuse a block ground at 20"
    );
}

/// ★ The block's verifier checks every spent grinding nonce: a block whose
/// prover skips the query grind (each query nonce one that fails the check,
/// the rest of the proof consistent with it) is refused, while the same block
/// ground honestly verifies. Proved at 17 bits, a count no other test of this
/// process grinds at, because the fault is armed process-wide.
#[test]
#[cfg_attr(feature = "test-security", ignore = "requires production posture")]
fn a_block_whose_nonces_fail_the_grind_is_refused() {
    let at17 = BlockFormat {
        zf: ZfFormat {
            whir_grind_bits: 17,
            ..many_groups().zf
        },
        ..many_groups()
    };
    assert_eq!(at17.chain_config(&[(1, 27)]).grind.query, 17);
    let elf = asm_elf_bytes("sub");
    let options = options(MaxRowsConfig::small(), 3);
    let honest = prove(&elf, &at17, &options);
    assert!(verify(&honest, &elf, &at17), "the control: ground honestly");
    let spoiled = {
        let _spoiled = multilinear::whir_chain::SpoiledGrind::at(17);
        prove(&elf, &at17, &options)
    };
    assert!(
        !verify(&spoiled, &elf, &at17),
        "a block whose query nonces fail the grind must be refused"
    );
}

/// ★ `LAMBDA_VM_ZF_WHIR_BLOWUP` on the block: the base code's rate, and the Q
/// the rule charges for it, are the verifier's constants, never the proof's. A
/// block at blowup 2 verifies under blowup 2 and is refused by a verifier at
/// blowup 4; a block at blowup 4 is refused by a verifier at blowup 2.
#[test]
fn a_block_at_blowup_2_is_refused_by_a_verifier_at_blowup_4() {
    let at = |blowup: u8| BlockFormat {
        zf: ZfFormat {
            whir_blowup: blowup,
            ..many_groups().zf
        },
        ..many_groups()
    };
    let (c4, c2) = (
        at(4).chain_config(&[(1, 27)]),
        at(2).chain_config(&[(1, 27)]),
    );
    let (q4, q2) = if crate::security_posture::TEST_POSTURE {
        (28, 55)
    } else {
        (114, 229)
    };
    assert_eq!(
        (c4.log_blowup, c4.num_queries, c2.log_blowup, c2.num_queries),
        (2, q4, 1, q2)
    );
    let elf = asm_elf_bytes("sub");
    let options = options(MaxRowsConfig::small(), 3);
    let half = prove(&elf, &at(2), &options);
    assert!(verify(&half, &elf, &at(2)), "the control at blowup 2");
    assert!(
        !verify(&half, &elf, &at(4)),
        "a verifier at blowup 4 must refuse a block at blowup 2"
    );
    let today = prove(&elf, &at(4), &options);
    assert!(verify(&today, &elf, &at(4)), "the control at blowup 4");
    assert!(
        !verify(&today, &elf, &at(2)),
        "a verifier at blowup 2 must refuse a block at blowup 4"
    );
}

/// The bytes of a small block at each blowup, for a comparison across builds:
/// a card build and a host build of one sha, each run as its own process under
/// `LAMBDA_VM_FIXED_TRACE_HASH=1` and `LAMBDA_VM_DETERMINISTIC_GRIND=1`, must
/// print the same `RATE BLOCK DIGEST` lines (the card's commit, folds,
/// successors and openings prove the host's bytes at blowup 2 as at 4). Each
/// proof also verifies here.
#[test]
#[ignore = "prints proof digests for a comparison across builds; box tier"]
fn a_block_at_each_blowup_prints_its_proof_bytes() {
    let elf = asm_elf_bytes("all_instructions_64");
    let options = options(MaxRowsConfig::small(), 16);
    for blowup in crate::zf_format::WHIR_BLOWUPS {
        let format = BlockFormat {
            zf: ZfFormat {
                whir_blowup: blowup,
                ..many_groups().zf
            },
            ..many_groups()
        };
        let proof = prove(&elf, &format, &options);
        assert!(verify(&proof, &elf, &format), "blowup {blowup}");
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&proof).expect("serialize");
        println!(
            "RATE BLOCK DIGEST blowup={blowup} groups={} bytes={} blake3={}",
            groups_of(&proof),
            bytes.len(),
            &blake3::hash(&bytes).to_hex()[..32]
        );
    }
}

/// The block's shape: many chunks of every table, spread over several groups,
/// each argued and opened on its own fork.
#[test]
fn a_program_spread_over_many_groups_proves_and_verifies() {
    let elf = asm_elf_bytes("all_instructions_64");
    let proof = prove(&elf, &many_groups(), &options(MaxRowsConfig::small(), 16));
    assert!(groups_of(&proof) >= 3, "{} groups", groups_of(&proof));
    assert!(verify(&proof, &elf, &many_groups()));
    // The groups are the verifier's: the same proof under another grouping is
    // refused.
    assert!(!verify(&proof, &elf, &one_group()));
}

/// KECCAK_RND cut into tables of 2^3 rows: several chunks of one AIR, whose
/// bus sums add up to the whole table's.
#[test]
fn keccak_rnd_split_into_chunks_proves_and_verifies() {
    let elf = asm_elf_bytes("test_keccak256");
    let proof = prove(&elf, &many_groups(), &options(MaxRowsConfig::small(), 3));
    assert!(
        proof.table_counts.keccak_rnd >= 2,
        "{} KECCAK_RND tables",
        proof.table_counts.keccak_rnd
    );
    assert!(verify(&proof, &elf, &many_groups()));
}

/// The streamed build uploading ahead: each group's columns go up beside the
/// previous group's commit as the groups arrive, and the proof verifies.
#[test]
fn a_streamed_block_uploading_ahead_proves_and_verifies() {
    let elf = asm_elf_bytes("all_instructions_64");
    let format = many_groups();
    for upload_ahead in [false, true] {
        let mut o = streamed(MaxRowsConfig::small(), 16, 3);
        o.upload_ahead = upload_ahead;
        let proof = prove(&elf, &format, &o);
        assert!(groups_of(&proof) >= 3, "{} groups", groups_of(&proof));
        assert!(verify(&proof, &elf, &format), "ahead {upload_ahead}");
    }
}

/// The streamed build held narrow: every table packed exactly once — by its
/// group as the group is committed during the collect, by the finish (the
/// rest's tables, held narrow from the start), or, under G-pack, by its
/// generator (each streamed chunk written packed and laid out narrow, so its
/// group's commit finds it packed) — with G-pack off and on, and the proof
/// verifies.
#[test]
fn a_streamed_block_held_narrow_proves_and_verifies() {
    let elf = asm_elf_bytes("all_instructions_64");
    let format = many_groups();
    for gpack in [false, true] {
        let mut o = streamed(MaxRowsConfig::small(), 16, 3);
        o.narrow = stark::multilinear_block::Narrowing::Host;
        o.gpack = gpack;
        let (proof, stamps) = prove_block_whir_with(
            &elf,
            &[],
            &ProofOptions::default_test_options(),
            &format,
            &o,
            &Deviations::default(),
        )
        .expect("prove");
        assert!(groups_of(&proof) >= 3, "{} groups", groups_of(&proof));
        assert!(o.pack_finished && stamps.layout.packed_rest.0 > 0);
        // The chunks G-pack wrote packed: every streamed chunk, counted by this
        // block (`BlockStamps::streamed`). G-pack's own counts, the BLOCK GPACK
        // line's, are the counts since this block began (a block built beside
        // it in the process adds to them, none resets them) and split the
        // chunks and the finish's tables by whether a kind's width hint was
        // there yet, so they bound the chunks from above and no more. A
        // `debug-checks` build writes every trace wide (`gpack::Plan`).
        let chunks = stamps.streamed.1;
        assert!(chunks > 0, "the build streamed");
        let written = if gpack && !cfg!(feature = "debug-checks") {
            assert!(
                stamps.layout.gpack.0 && stamps.layout.gpack.1.iter().sum::<usize>() >= chunks,
                "G-pack built every streamed chunk: {:?}",
                stamps.layout.gpack
            );
            chunks
        } else {
            0
        };
        assert_eq!(
            stamps.groups.iter().map(|g| g.packed_tables).sum::<usize>()
                + stamps.layout.packed_rest.0
                + written,
            stamps.tables,
            "gpack {gpack}: every table packed exactly once"
        );
        assert!(stamps.report().contains("BLOCK NARROW: Host"));
        assert!(verify(&proof, &elf, &format), "gpack {gpack}");
    }
}

/// The memory log (`BlockOptions::memlog`) moves no byte of the proof — the
/// bytes are compared when the grind is deterministic
/// (`LAMBDA_VM_DETERMINISTIC_GRIND`, read once per process), the verdicts
/// always — and its accounting closes: when the proof is done every term in
/// flight and the committed tables are back at zero, and what is left is the
/// prepared columns.
#[test]
fn a_memory_log_moves_no_byte_and_its_terms_close() {
    let elf = asm_elf_bytes("all_instructions_64");
    let format = many_groups();
    let proved = |memlog: bool, workers: usize| {
        let mut o = streamed(MaxRowsConfig::small(), 16, 3);
        o.memlog = memlog;
        // Laid out on worker threads.
        o.layout_workers = workers;
        let (proof, stamps) = prove_block_whir_with(
            &elf,
            &[],
            &ProofOptions::default_test_options(),
            &format,
            &o,
            &Deviations::default(),
        )
        .expect("prove");
        assert!(verify(&proof, &elf, &format), "memlog {memlog}");
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&proof)
            .expect("serialize")
            .to_vec();
        (bytes, stamps)
    };
    let (off, off_stamps) = proved(false, 0);
    let (on, on_stamps) = proved(true, 0);
    let (_, workers_stamps) = proved(true, 3);
    assert!(off_stamps.mem_terms.is_empty());
    for stamps in [&on_stamps, &workers_stamps] {
        terms_close(stamps);
    }
    if crypto::grinding::deterministic() {
        assert_eq!(off, on, "the memory log moved a proof byte");
    }
}

/// Every memory term in flight, and the committed tables as held, are zero once
/// the proof is done; the prepared columns are left.
fn terms_close(stamps: &block_whir::BlockStamps) {
    let term = |name: &str| -> usize {
        stamps
            .mem_terms
            .iter()
            .find(|(n, _)| *n == name)
            .unwrap_or_else(|| panic!("no term {name}"))
            .1
    };
    for name in [
        "exec",
        "logs",
        "walk",
        "walked",
        "builder",
        "image",
        "jobs",
        "laying",
        "open",
        "sent",
        "rest",
        "rest_laid",
        "committing",
        "ahead",
        "pack_wide",
        "pack_ready",
        "tops",
        // Phase B lets the tables go; a release that took more than was held
        // would wrap past zero.
        "held_narrow",
        "held_wide",
    ] {
        assert_eq!(
            term(name),
            0,
            "{name} is still counted when the proof is done"
        );
    }
    assert!(term("prepared") > 0, "the prepared columns are held");
}

/// The rest's waves: consecutive, in order, each within the budget unless one
/// item alone is larger, and every item in exactly one.
#[test]
fn the_rest_is_cut_into_waves_within_the_budget() {
    let sizes = [3usize, 4, 2, 9, 1, 1, 5, 0, 6];
    for budget in [1usize, 5, 7, 10, 100] {
        let waves = block_whir::waves(sizes.to_vec(), budget, |&b| b);
        assert_eq!(
            waves.iter().flatten().copied().collect::<Vec<_>>(),
            sizes,
            "budget {budget}: the order or an item changed"
        );
        for wave in &waves {
            let sum: usize = wave.iter().sum();
            assert!(!wave.is_empty());
            assert!(
                sum <= budget || wave.len() == 1,
                "budget {budget}: {wave:?}"
            );
        }
        // A wave closes only when the next item would take it past the budget.
        for pair in waves.windows(2) {
            let sum: usize = pair[0].iter().sum();
            assert!(sum + pair[1][0] > budget, "budget {budget}: {pair:?}");
        }
    }
    assert!(block_whir::waves(Vec::<usize>::new(), 4, |&b| b).is_empty());
}

/// A table the finish packed is laid out narrow only if its preprocessed
/// columns are the program's, word for word: one word changed in a packed
/// table's first preprocessed column and the layout refuses it.
#[test]
fn a_packed_table_with_a_wrong_preprocessed_column_is_refused() {
    use executor::elf::Elf;
    use executor::vm::execution::Executor;

    let elf = asm_elf_bytes("all_instructions_64");
    let program = Elf::load(&elf).expect("the ELF loads");
    let logs = Executor::new(&program, Vec::new())
        .expect("the executor starts")
        .run()
        .expect("the program runs")
        .logs;
    let mut traces = crate::test_utils::whole_run_traces(&program, &logs, &MaxRowsConfig::small())
        .expect("the traces build");
    let opts = ProofOptions::default_test_options();
    let airs = crate::test_utils::word_trace_airs(&program, &opts, &traces);
    let refs = airs.air_refs();
    let pairs = airs.air_trace_pairs(&mut traces);
    let (air, trace) = pairs
        .into_iter()
        .zip(refs.iter().copied())
        .map(|((_, trace, _), air)| (air, trace))
        .find(|(air, trace)| !air.precomputed_columns().is_empty() && trace.main_table.width != 0)
        .expect("a table with preprocessed columns");
    let shape = (
        trace.main_table.width,
        trace.main_table.height.trailing_zeros() as usize,
    );
    let mut honest = trace.clone();
    assert!(honest.pack_main_narrow(), "{}: packs", air.name());
    block_whir::table_of_narrow(air, &mut honest, shape).expect("the honest table lays out");
    let mut wrong = trace.clone();
    let word = *wrong.main_table.get(0, 0);
    wrong
        .main_table
        .set(0, 0, word + FieldElement::<crate::test_utils::F>::one());
    assert!(wrong.pack_main_narrow());
    let refused = block_whir::table_of_narrow(air, &mut wrong, shape)
        .err()
        .expect("a wrong preprocessed column is refused");
    assert!(
        format!("{refused:?}").contains("preprocessed column 0"),
        "{refused:?}"
    );
}

/// A pair's prover keeps DECODE's fixed columns for its program and
/// BITWISE's for the process (`BlockAirInputs::with_kept_columns`): the same
/// columns as made at every call, and the layout still checks every table
/// against them, refusing one changed word of the last fixed column in the
/// last row.
///
/// Mutation: the check left out for a kept AIR (the honest and the changed
/// table both lay out).
#[test]
fn kept_fixed_columns_are_the_same_and_still_checked() {
    use executor::elf::Elf;
    use executor::vm::execution::Executor;

    let elf = asm_elf_bytes("all_instructions_64");
    let program = Elf::load(&elf).expect("the ELF loads");
    let logs = Executor::new(&program, Vec::new())
        .expect("the executor starts")
        .run()
        .expect("the program runs")
        .logs;
    let mut traces = crate::test_utils::whole_run_traces(&program, &logs, &MaxRowsConfig::small())
        .expect("the traces build");
    let opts = ProofOptions::default_test_options();
    let decoded = crate::tables::decode::decoded_for_verifier(&elf, &program, b"kept columns")
        .expect("the program decodes");
    let inputs = crate::BlockAirInputs::new(
        &opts,
        &program,
        crate::cpu_heights_from_traces(&traces),
        &traces.public_output_bytes,
    )
    .expect("the block's inputs")
    .with_kept_columns(decoded);
    let kept = crate::block_airs(
        &program,
        &opts,
        &traces.table_counts(),
        &inputs,
        crate::tables::keccak_rnd::KeccakRndForm::Full,
        crate::tables::ecdas::EcdasForm::Bytes,
    );
    let airs = crate::test_utils::word_trace_airs(&program, &opts, &traces);
    let refs = airs.air_refs();
    let pairs = airs.air_trace_pairs(&mut traces);
    let tables: Vec<_> = pairs
        .into_iter()
        .zip(refs.iter().copied())
        .map(|((_, trace, _), air)| (air, trace))
        .filter(|(air, _)| matches!(air.name(), "BITWISE" | "DECODE"))
        .collect();
    assert_eq!(tables.len(), 2, "BITWISE and DECODE");
    for (plain, trace) in tables {
        let air = match plain.name() {
            "BITWISE" => kept.bitwise.as_ref(),
            _ => kept.decode.as_ref(),
        };
        let fixed = air.precomputed_columns();
        assert!(!fixed.is_empty(), "{}: fixed columns", air.name());
        assert!(
            fixed == plain.precomputed_columns(),
            "{}: the same columns",
            air.name()
        );
        let shape = (
            trace.main_table.width,
            trace.main_table.height.trailing_zeros() as usize,
        );
        let mut honest = trace.clone();
        assert!(honest.pack_main_narrow(), "{}: packs", air.name());
        block_whir::table_of_narrow(air, &mut honest, shape).expect("the honest table lays out");
        let (row, col) = (trace.main_table.height - 1, fixed.len() - 1);
        let mut wrong = trace.clone();
        let word = *wrong.main_table.get(row, col);
        wrong
            .main_table
            .set(row, col, word + FieldElement::<crate::test_utils::F>::one());
        assert!(wrong.pack_main_narrow());
        let refused = block_whir::table_of_narrow(air, &mut wrong, shape)
            .err()
            .expect("a changed fixed word is refused");
        assert!(
            format!("{refused:?}").contains(&format!("preprocessed column {col}")),
            "{refused:?}"
        );
    }
}

/// A narrow table whose width map is wrong widens to other words than were
/// committed, and the prover refuses at the opening: the recomputed codeword
/// does not hash to the kept tree top.
#[test]
fn a_wrong_narrow_width_map_is_refused_by_the_kept_tree() {
    let elf = asm_elf_bytes("all_instructions_64");
    let mut o = options(MaxRowsConfig::small(), 16);
    o.narrow = stark::multilinear_block::Narrowing::Host;
    let refused = prove_block_whir_with(
        &elf,
        &[],
        &ProofOptions::default_test_options(),
        &many_groups(),
        &o,
        &Deviations {
            narrow_width_map: true,
            ..Default::default()
        },
    );
    match refused {
        Err(e) => assert!(
            format!("{e:?}").contains("RecomputedCodewordMismatch"),
            "refused for another reason: {e:?}"
        ),
        Ok(_) => panic!("a wrong width map proved"),
    }
}

/// The same on a card: the group's tables packed there after the commit and
/// widened there again for phase B, one width map broken in between.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "box: needs a card"]
fn a_wrong_narrow_width_map_is_refused_on_the_card() {
    let elf = asm_elf_bytes("all_instructions_64");
    let o = options(MaxRowsConfig::small(), 16);
    let (honest, stamps) = prove_block_whir_with(
        &elf,
        &[],
        &ProofOptions::default_test_options(),
        &many_groups(),
        &o,
        &Deviations::default(),
    )
    .expect("prove");
    assert_eq!(
        stamps.groups.iter().map(|g| g.packed_tables).sum::<usize>(),
        stamps.tables,
        "every table packed on the card"
    );
    // The tables too small for the card's argue are read on the host.
    println!("NARROW CARD: host widens {:?}", stamps.host_widens);
    assert!(verify(&honest, &elf, &many_groups()));
    let refused = prove_block_whir_with(
        &elf,
        &[],
        &ProofOptions::default_test_options(),
        &many_groups(),
        &o,
        &Deviations {
            narrow_width_map: true,
            ..Default::default()
        },
    );
    match refused {
        Err(e) => assert!(
            format!("{e:?}").contains("RecomputedCodewordMismatch"),
            "refused for another reason: {e:?}"
        ),
        Ok(_) => panic!("a wrong width map proved"),
    }
}

#[test]
fn a_block_proof_survives_serialization() {
    let elf = asm_elf_bytes("sub");
    let proof = prove(&elf, &many_groups(), &options(MaxRowsConfig::small(), 16));
    let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&proof).expect("serialize");
    let back: BlockWhirProof =
        rkyv::from_bytes::<_, rkyv::rancor::Error>(&bytes).expect("deserialize");
    assert!(verify(&back, &elf, &many_groups()));
}

/// A group proved on another group's fork is refused: the index each fork
/// absorbs after `S_post` is what ties a group's messages to it.
#[test]
fn a_group_proved_on_another_fork_is_refused() {
    let elf = asm_elf_bytes("all_instructions_64");
    let format = many_groups();
    let swapped = prove_with(
        &elf,
        &format,
        &options(MaxRowsConfig::small(), 16),
        &Deviations {
            fork_of: Some(|g| g ^ 1),
            ..Default::default()
        },
    );
    assert!(groups_of(&swapped) >= 2);
    assert!(!verify(&swapped, &elf, &format));
}

/// A prover that leaves one KECCAK_RND chunk out — its rows, its argument and
/// its count, so every table it does prove is consistent — is refused on the
/// bus balance, which is checked once over every table of the block. The
/// chunk left out holds real rounds (the first): the last one of a small
/// program can be padding alone, which the bus does not see.
#[test]
fn a_block_missing_an_instance_is_refused_on_the_bus() {
    let elf = asm_elf_bytes("test_keccak256");
    let format = many_groups();
    let o = options(MaxRowsConfig::small(), 3);
    let honest = prove(&elf, &format, &o);
    let short = prove_with(
        &elf,
        &format,
        &o,
        &Deviations {
            omit_first_keccak_rnd: true,
            ..Default::default()
        },
    );
    assert_eq!(
        short.table_counts.keccak_rnd + 1,
        honest.table_counts.keccak_rnd
    );
    assert!(!verify(&short, &elf, &format));
}

type Felt = FieldElement<crate::test_utils::F>;

/// The deviations alone: a block proved without the prover's own check of its
/// preprocessed columns verifies, so each refusal below is its tamper's.
#[test]
fn a_block_proved_without_the_provers_column_check_verifies() {
    let elf = asm_elf_bytes("all_instructions_64");
    let format = many_groups();
    let o = options(MaxRowsConfig::small(), 16);
    let proof = prove_with(
        &elf,
        &format,
        &o,
        &Deviations {
            unchecked_preprocessed: true,
            ..Default::default()
        },
    );
    assert!(
        proof.table_counts.cpu >= 2,
        "{} CPU tables",
        proof.table_counts.cpu
    );
    assert!(verify(&proof, &elf, &format));
}

/// `program`'s whole-run traces at `max_rows`, KECCAK_RND at its production
/// cut: a tamper test's build.
fn small_traces(
    program: &str,
    max_rows: MaxRowsConfig,
) -> (
    executor::elf::Elf,
    Vec<u8>,
    crate::tables::trace_builder::Traces,
) {
    use executor::elf::Elf;
    use executor::vm::execution::Executor;
    let elf = asm_elf_bytes(program);
    let program = Elf::load(&elf).expect("the ELF loads");
    let logs = Executor::new(&program, Vec::new())
        .expect("the executor starts")
        .run()
        .expect("the program runs")
        .logs;
    let mut traces =
        crate::test_utils::whole_run_traces(&program, &logs, &max_rows).expect("the traces build");
    block_whir::split_keccak_rnd(
        &mut traces,
        16,
        CutPadding::default(),
        crate::tables::keccak_rnd::KeccakRndForm::Full,
    )
    .expect("the split");
    (program, elf, traces)
}

/// ⛔ A CPU table's TIMESTAMP is the verifier's column (main's preprocessed
/// clock): a table with one timestamp moved, the clock a prover could
/// otherwise set row by row, is refused. Control: the untampered traces.
#[test]
fn a_block_with_a_moved_cpu_timestamp_is_refused() {
    let build = || small_traces("all_instructions_64", MaxRowsConfig::small());
    let unchecked = Deviations {
        unchecked_preprocessed: true,
        ..Default::default()
    };
    let at = |tamper: fn(&mut crate::tables::trace_builder::Traces)| {
        traces_block_accepts_with(build, tamper, MaxRowsConfig::small(), &unchecked)
    };
    assert!(at(|_| {}), "the honest traces verify");
    assert!(!at(|traces| {
        let ts = crate::tables::cpu::cols::TIMESTAMP;
        let table = &mut traces.cpus[1].main_table;
        let value = *table.get(1, ts);
        table.set(1, ts, value + Felt::from(4u64));
    }));
}

/// ⛔ REGISTER's FINI is the halted file (main's final-register pin): a
/// block whose final register file is another one is refused. Control: the
/// untampered traces.
#[test]
fn a_block_with_another_final_register_file_is_refused() {
    let build = || small_traces("all_instructions_64", MaxRowsConfig::small());
    let unchecked = Deviations {
        unchecked_preprocessed: true,
        ..Default::default()
    };
    let at = |tamper: fn(&mut crate::tables::trace_builder::Traces)| {
        traces_block_accepts_with(build, tamper, MaxRowsConfig::small(), &unchecked)
    };
    assert!(at(|_| {}), "the honest traces verify");
    assert!(!at(|traces| {
        let fini = crate::tables::register::inrow::cols::FINI_0;
        let table = &mut traces.register.main_table;
        let value = *table.get(2, fini);
        table.set(2, fini, value + Felt::one());
    }));
}

/// ⛔ KECCAK's μ is a bit (main's multiplicity fix; KECCAK's tables are
/// KECCAK_W's): a row at μ = −1 would receive its messages instead of sending
/// them, and could cancel forged sends. A block with one is refused.
#[test]
fn a_block_with_a_negative_keccak_multiplicity_is_refused() {
    let build = || small_traces("test_keccak256", MaxRowsConfig::small());
    let at = |tamper: fn(&mut crate::tables::trace_builder::Traces)| {
        traces_block_accepts_with(
            build,
            tamper,
            MaxRowsConfig::small(),
            &Deviations::default(),
        )
    };
    assert!(at(|_| {}), "the honest traces verify");
    assert!(!at(|traces| {
        let mu = crate::tables::keccak_w::cols::MU;
        traces.keccaks[0].main_table.set(0, mu, -Felt::one());
    }));
}

/// The default deviations with KECCAK_RND built at the finish
/// ([`Deviations::stream_keccak_rnd`] off): for the tests of the finish's
/// KECCAK_RND tables, its records and the regenerators' classes.
pub(crate) fn finish_keccak_rnd() -> Deviations {
    Deviations {
        stream_keccak_rnd: Some(false),
        ..Deviations::default()
    }
}

pub(crate) fn streamed(
    max_rows: MaxRowsConfig,
    keccak_rnd_rows_log2: usize,
    window_log2: usize,
) -> BlockOptions {
    let mut o = options(max_rows, keccak_rnd_rows_log2);
    o.window_log2 = Some(window_log2);
    o
}

/// ★ The build streamed into phase A: tables are packed into groups as their
/// chunks complete, the partition rides the statement, and the proof verifies.
#[test]
fn a_streamed_block_proves_and_verifies() {
    let elf = asm_elf_bytes("all_instructions_64");
    let format = many_groups();
    let proof = prove(&elf, &format, &streamed(MaxRowsConfig::small(), 16, 3));
    assert!(groups_of(&proof) >= 3, "{} groups", groups_of(&proof));
    // Streaming packs in arrival order, not table order.
    let order: Vec<u32> = proof.groups.iter().flatten().copied().collect();
    assert!(
        order.windows(2).any(|w| w[0] > w[1]),
        "the groups are table order"
    );
    assert!(verify(&proof, &elf, &format));
}

/// The stamps of one `BLOCK HEAD` item: the number after each of `prefixes`,
/// and both of each `<from>-<to>`.
fn head_stamps(item: &str, prefixes: &[char]) -> Vec<f64> {
    let mut out = Vec::new();
    for word in item.split(' ') {
        let Some(first) = word.chars().next() else {
            continue;
        };
        if !prefixes.contains(&first) {
            continue;
        }
        for part in word[1..].split('-') {
            if let Ok(v) = part.parse::<f64>() {
                out.push(v);
            }
        }
    }
    out
}

/// ★ Phase A's head stamped (`LAMBDA_VM_TRACE=head`) moves no byte: with
/// it on, the streamed prove hands back its four `BLOCK HEAD` lines — every
/// stamped window passed before it was handed out, walked, then absorbed in
/// window order; every stamped chunk handed out, laid out, then placed, one
/// item a chunk handed out; the layout by table counting every chunk; the
/// card's early setup, by default with the card's kernels — and the proof is
/// the one without it (its bytes too, under the deterministic grind), laid out
/// inline and on workers. Off, nothing is stamped.
///
/// The head's log is the process's (`windowed::head_log::{ON, LOG}`) and every
/// block prove resets it as it starts (`head_log::begin`), so a prove beside
/// this one would clear its stamps: it runs in a process of its own
/// ([`the_head_log_in_its_own_process`]).
#[test]
fn the_head_log_stamps_the_head_and_moves_no_byte() {
    let (passed, out) = crate::test_utils::run_test_alone(HEAD_LOG_ALONE);
    assert!(passed, "the head log's test in its own process:\n{out}");
}

/// The head log's own process ([`the_head_log_stamps_the_head_and_moves_no_byte`]).
const HEAD_LOG_ALONE: &str = "tests::block_whir_tests::the_head_log_in_its_own_process";

/// Run by [`the_head_log_stamps_the_head_and_moves_no_byte`] in a process of
/// its own.
#[test]
#[ignore = "run in a process of its own by the_head_log_stamps_the_head_and_moves_no_byte"]
fn the_head_log_in_its_own_process() {
    crate::test_utils::assert_own_process(HEAD_LOG_ALONE);
    let elf = asm_elf_bytes("all_instructions_64");
    let format = many_groups();
    let bytes = |p: &BlockWhirProof| {
        rkyv::to_bytes::<rkyv::rancor::Error>(p)
            .expect("serialize")
            .to_vec()
    };
    for workers in [0usize, 3] {
        let proved = |head: bool| {
            let mut o = streamed(MaxRowsConfig::small(), 16, 3);
            o.layout_workers = workers;
            let (proof, stamps) = prove_block_whir_with(
                &elf,
                &[],
                &ProofOptions::default_test_options(),
                &format,
                &o,
                &Deviations {
                    head_log: Some(head),
                    ..Deviations::default()
                },
            )
            .expect("prove");
            assert!(verify(&proof, &elf, &format), "{workers} workers");
            (proof, stamps)
        };
        let (off, off_stamps) = proved(false);
        assert!(off_stamps.head.is_empty(), "{workers} workers: off");
        let (on, stamps) = proved(true);
        let what = format!("{workers} workers");
        let head = &stamps.head;
        assert_eq!(head.len(), 4, "{what}: {head:?}");
        assert!(head[0].starts_with("BLOCK HEAD WINDOWS: "), "{what}");
        assert!(head[1].starts_with("BLOCK HEAD CHUNKS: "), "{what}");
        assert!(head[2].starts_with("BLOCK HEAD TABLES: "), "{what}");
        // The card is set up as the prove starts; a build without its
        // kernels sets up nothing.
        if cfg!(feature = "cuda") {
            assert!(
                head[3].starts_with("BLOCK HEAD CARD: set up at ")
                    && head[3].ends_with(" s on a thread of its own"),
                "{what}: {}",
                head[3]
            );
        } else {
            assert_eq!(
                head[3], "BLOCK HEAD CARD: set up at its first use",
                "{what}"
            );
        }
        let windows: Vec<&str> = head[0].split(" · ").skip(1).collect();
        assert!(!windows.is_empty(), "{what}: no window stamped");
        let mut absorbed = 0.0;
        for w in &windows {
            let s = head_stamps(w, &['r', 'p', 'w', 'a']);
            let [received, passed, from, to, at] = s[..] else {
                panic!("{what}: window {w}");
            };
            assert!(
                received <= passed && from <= to && to <= at,
                "{what}: window {w}"
            );
            assert!(at >= absorbed, "{what}: window {w} absorbed out of order");
            absorbed = at;
        }
        let chunks: Vec<&str> = head[1].split(" · ").skip(1).collect();
        let handed = stamps.streamed.1;
        assert!(handed > 0, "{what}: no chunk streamed");
        assert_eq!(chunks.len(), handed.min(128), "{what}: {head:?}");
        for c in &chunks {
            let s = head_stamps(c, &['h', 'l', 'p']);
            let [out, from, to, placed] = s[..] else {
                panic!("{what}: chunk {c}");
            };
            assert!(
                out <= from && from <= to && to <= placed,
                "{what}: chunk {c}"
            );
        }
        let laid: usize = head[2]
            .split(" · ")
            .skip(1)
            .map(|t| {
                t.split(' ')
                    .nth(1)
                    .and_then(|n| n.parse::<usize>().ok())
                    .expect("a table's chunks")
            })
            .sum();
        assert_eq!(laid, handed, "{what}: the layout by table");
        assert_eq!(off.groups, on.groups, "{what}: the partition");
        assert_eq!(off.table_num_vars, on.table_num_vars, "{what}");
        if crypto::grinding::deterministic() {
            assert_eq!(bytes(&off), bytes(&on), "{what}: the proof");
        }
    }
}

/// A host-only build (a box harness's measure of the host's pace) drains the
/// groups and tables the streamed prove commits, and commits none.
#[test]
fn a_host_only_build_drains_the_groups_the_prove_commits() {
    let elf = asm_elf_bytes("all_instructions_64");
    let format = many_groups();
    let options = streamed(MaxRowsConfig::small(), 16, 3);
    let proof = prove(&elf, &format, &options);
    let (stamps, drained) = block_whir::trace_block_host_only(
        &elf,
        &[],
        &ProofOptions::default_test_options(),
        &format,
        &options,
    )
    .expect("the host-only build");
    let tables: usize = proof.groups.iter().map(Vec::len).sum();
    assert!(
        drained.contains(&format!(
            "· {} groups · {tables} tables ·",
            groups_of(&proof)
        )),
        "{drained}"
    );
    assert!(stamps.phase_a > 0.0 && stamps.build > 0.0);
}

#[test]
fn a_streamed_block_with_keccak_chunks_proves_and_verifies() {
    let elf = asm_elf_bytes("test_keccak256");
    let format = many_groups();
    let proof = prove(&elf, &format, &streamed(MaxRowsConfig::small(), 3, 4));
    assert!(proof.table_counts.keccak_rnd >= 2);
    assert!(verify(&proof, &elf, &format));
}

/// Keccak-256 calls as a block: KECCAK cut at 4 rows, so a call's rows straddle
/// tables and chain across them through the KeccakSponge bus; the proof
/// verifies.
#[test]
fn a_block_with_keccak256_calls_across_keccak_tables_proves_and_verifies() {
    let elf = asm_elf_bytes("test_keccak256");
    let format = many_groups();
    let mut o = streamed(MaxRowsConfig::small(), 6, 4);
    o.keccak_rows_log2 = 2;
    let proof = prove(&elf, &format, &o);
    assert!(proof.table_counts.keccak >= 4);
    assert!(verify(&proof, &elf, &format));
}

/// The streamed build cuts ECDAS at the run's end like the whole-run build:
/// test_ecrec's ECDAS steps in 16-row tables, windows of 2^4 cycles: 96
/// tables, as [`ecdas_split_into_chunks_proves_and_verifies`] cuts them (at
/// the default the tables of padding rows alone are not built).
#[test]
fn a_streamed_block_with_ecdas_chunks_proves_and_verifies() {
    let _ecrec = crate::tables::trace_builder::ecrec_forge_free();
    let elf = asm_elf_bytes("test_ecrec");
    let format = many_groups();
    let mut o = streamed(MaxRowsConfig::small(), 16, 4);
    o.ecdas_rows_log2 = 4;
    let proof = prove(&elf, &format, &o);
    assert_eq!(proof.table_counts.ecdas, 96);
    assert!(verify(&proof, &elf, &format));
}

/// ★ With the builder dropping each streamed chunk's ops as it leaves: the same
/// groups and table counts as keeping them, and the proof verifies.
#[test]
fn a_streamed_block_with_dropped_ops_proves_and_verifies() {
    let elf = asm_elf_bytes("test_keccak256");
    let format = many_groups();
    let keep = streamed(MaxRowsConfig::small(), 5, 3);
    let kept = prove(&elf, &format, &keep);
    let mut o = keep.clone();
    o.drop_streamed_ops = true;
    let proof = prove(&elf, &format, &o);
    assert!(groups_of(&proof) >= 3, "{} groups", groups_of(&proof));
    assert_eq!(proof.groups, kept.groups);
    assert_eq!(
        format!("{:?}", proof.table_counts),
        format!("{:?}", kept.table_counts)
    );
    assert!(verify(&proof, &elf, &format));
}

/// A streamed prove with the shadow regenerator: its proof, its stamps.
fn shadowed(
    elf: &[u8],
    format: &BlockFormat,
    o: &BlockOptions,
    deviations: &Deviations,
) -> (BlockWhirProof, block_whir::BlockStamps) {
    let mut o = o.clone();
    o.regen = Some(block_whir::regen::RegenMode::Shadow);
    prove_block_whir_with(
        elf,
        &[],
        &ProofOptions::default_test_options(),
        format,
        &o,
        deviations,
    )
    .expect("prove")
}

/// ★ The shadow's check is load-bearing: a regenerator whose slicer drops the
/// first CPU op (or MEMW_R row) rebuilds a chunk that is not the one
/// committed, which the shadow reports as a mismatch — never a panic, and
/// never a proof over it: the proof still verifies, and the rest-first plan
/// has no would-wait to give.
#[test]
fn a_wrong_regeneration_is_reported_never_proved() {
    use crate::tables::trace_builder::StreamTable;
    let elf = asm_elf_bytes("test_keccak256");
    let format = many_groups();
    let o = streamed(MaxRowsConfig::small(), 5, 3);
    for table in [StreamTable::Cpu, StreamTable::MemwRegister] {
        let (proof, stamps) = shadowed(
            &elf,
            &format,
            &o,
            &Deviations {
                regen_drop_one_op: Some(table),
                ..Deviations::default()
            },
        );
        let r = stamps.regen.expect("the shadow's readout");
        let lines = r.lines.join("\n");
        assert!(r.mismatches > 0, "{table:?}: no mismatch\n{lines}");
        assert!(
            lines.contains(&format!("BLOCK REGEN MISMATCH {table:?}[0]")),
            "{lines}"
        );
        assert_eq!(r.would_wait_rest_first, None, "{lines}");
        assert!(verify(&proof, &elf, &format), "{table:?}");
    }
}

/// The shadow runs only where the regenerator rebuilds every streamed chunk:
/// with the chunks generated 64-bit, nothing is recorded and the prove is as
/// without it.
#[test]
fn the_shadow_stays_off_where_it_cannot_rebuild_the_chunks() {
    let elf = asm_elf_bytes("test_keccak256");
    let format = many_groups();
    let mut wide = streamed(MaxRowsConfig::small(), 5, 3);
    wide.gpack = false;
    let (proof, stamps) = shadowed(&elf, &format, &wide, &Deviations::default());
    assert!(stamps.regen.is_none(), "64-bit: recorded");
    assert!(verify(&proof, &elf, &format), "64-bit");
}

/// Phase B's overlap on a streamed block: an opening or an argue that fails
/// beside the other, or a panic on the opening thread, is the prove's error,
/// never a panic; a refusal keeps its transition's overlap and turns the rest
/// serial, with the proof's bytes unchanged, and the readout counts each.
#[test]
fn phase_b_overlap_failures_are_the_proves_error_and_a_refusal_turns_it_serial() {
    use stark::multilinear_block::OverlapFaults;
    let elf = asm_elf_bytes("test_keccak256");
    let format = many_groups();
    let mut o = streamed(MaxRowsConfig::small(), 5, 3);
    o.phase_b_overlap = stark::multilinear_block::PhaseBOverlap::On;
    let run = |faults: OverlapFaults| {
        prove_block_whir_with(
            &elf,
            &[],
            &ProofOptions::default_test_options(),
            &format,
            &o,
            &Deviations {
                overlap_faults: faults,
                ..Deviations::default()
            },
        )
    };
    let bytes = |p: &BlockWhirProof| {
        rkyv::to_bytes::<rkyv::rancor::Error>(p)
            .expect("serialize")
            .to_vec()
    };
    // First the overlap with no fault: every group but the last opened beside
    // an argue, so the faults below meet the opening thread where they aim.
    let (plain, stamps) = run(OverlapFaults::default()).expect("prove");
    let n = stamps.groups.len();
    assert!(n > 3, "{n} groups");
    assert_eq!(
        stamps.groups.iter().filter(|g| g.overlapped).count(),
        n - 1,
        "every group but the last opened beside an argue\n{}",
        stamps.report()
    );
    // The panic at place 0: the opening thread's first openings, in the first
    // transition, before any refusal could turn the rest serial.
    for (what, faults, stage) in [
        (
            "an opening fails",
            OverlapFaults {
                open_fails: Some(1),
                ..OverlapFaults::default()
            },
            "a test's failed opening",
        ),
        (
            "an argue fails",
            OverlapFaults {
                argue_fails: Some(2),
                ..OverlapFaults::default()
            },
            "a test's failed argue",
        ),
        (
            "the opening thread panics",
            OverlapFaults {
                open_panics: Some(0),
                ..OverlapFaults::default()
            },
            "the previous group's openings",
        ),
    ] {
        match run(faults) {
            Err(e) => assert!(format!("{e:?}").contains(stage), "{what}: {e:?}"),
            Ok(_) => panic!("{what}: proved"),
        }
    }
    let (latched, stamps) = run(OverlapFaults {
        refusal_at: Some(2),
        ..OverlapFaults::default()
    })
    .expect("prove");
    assert!(verify(&latched, &elf, &format));
    if crypto::grinding::deterministic() {
        assert_eq!(bytes(&latched), bytes(&plain), "a refusal: the proof");
    }
    let report = stamps.report();
    let counted = format!(
        "BLOCK PHASE-B OVERLAP: on · transitions overlapped 2 of {} (serial after a refusal {})",
        n - 1,
        n - 3
    );
    assert!(report.contains(&counted), "{counted}\n{report}");
}

/// `LAMBDA_VM_PHASE_B_OVERLAP`: unset `pinned` on a card build and off on a
/// host-only one, `1` on, `pinned` on with the openings' read-backs through
/// pinned staging; `0` or any other word off.
#[test]
fn the_phase_b_overlap_knob_reads_one_as_on() {
    use crate::block_whir::{PHASE_B_OVERLAP_DEFAULT, phase_b_overlap_from};
    use stark::multilinear_block::PhaseBOverlap::{Off, On, Pinned};
    let default = if cfg!(feature = "cuda") { Pinned } else { Off };
    assert_eq!(PHASE_B_OVERLAP_DEFAULT, default);
    assert_eq!(phase_b_overlap_from(None), default);
    assert_eq!(phase_b_overlap_from(Some("0")), Off);
    assert_eq!(phase_b_overlap_from(Some("1")), On);
    assert_eq!(phase_b_overlap_from(Some(" 1 ")), On);
    assert_eq!(phase_b_overlap_from(Some("pinned")), Pinned);
    assert_eq!(phase_b_overlap_from(Some(" pinned ")), Pinned);
    assert_eq!(phase_b_overlap_from(Some("on")), Off);
    assert_eq!(phase_b_overlap_from(Some("Pinned")), Off);
    assert_eq!(phase_b_overlap_from(Some("blocking")), Off);
    assert_eq!(phase_b_overlap_from(Some("2")), Off);
}

/// The driver thread's schedstat readout, from stamps alone: each turn's CPU
/// and run-queue delay in the tenth of phase B it began in, the first three
/// tenths summed; unreadable or all zeros is said as unavailable, never as 0;
/// with the knob off, no line.
#[test]
fn the_schedstat_readout_counts_turns_by_tenth_and_says_unavailable() {
    use stark::multilinear_block::GroupStamps;
    let turn = |start_b: f64, sched_b: Option<(u64, u64)>| GroupStamps {
        start_b,
        sched_b,
        ..GroupStamps::default()
    };
    let ms = 1_000_000u64;
    let stamps = |groups: Vec<GroupStamps>, on: bool| {
        block_whir::BlockStamps {
            groups,
            phase_b: 10.0,
            phase_b_sched: on,
            ..Default::default()
        }
        .report()
    };
    let read = stamps(
        vec![
            turn(0.5, Some((400 * ms, 300 * ms))),
            turn(2.5, Some((500 * ms, 100 * ms))),
            turn(9.9, Some((600 * ms, 20 * ms))),
        ],
        true,
    );
    assert!(
        read.contains(
            "BLOCK PHASE-B SCHED: the driver thread over 3 group turns · CPU 1.500 s · run-queue \
             delay 0.420 s · first three tenths of phase B: CPU 0.900 s, run-queue delay 0.400 s · \
             by tenth (a turn in the tenth it began) CPU [0.40, 0.00, 0.50, 0.00, 0.00, 0.00, 0.00, \
             0.00, 0.00, 0.60] · run-queue delay [0.30, 0.00, 0.10, 0.00, 0.00, 0.00, 0.00, 0.00, \
             0.00, 0.02]\n"
        ),
        "{read}"
    );
    let none = stamps(vec![turn(0.5, None), turn(2.5, None)], true);
    assert!(
        none.contains(
            "BLOCK PHASE-B SCHED: unavailable (/proc/thread-self/schedstat did not read)\n"
        ),
        "{none}"
    );
    let zeros = stamps(vec![turn(0.5, Some((0, 0)))], true);
    assert!(
        zeros.contains("BLOCK PHASE-B SCHED: unavailable (schedstat reads zeros"),
        "{zeros}"
    );
    let off = stamps(vec![turn(0.5, Some((400 * ms, 300 * ms)))], false);
    assert!(!off.contains("BLOCK PHASE-B SCHED"), "{off}");
}

/// The overlap's readout, on and off, from stamps alone: the per-group `paid`,
/// the opening helper, the measured transitions on the phase-B ledger and the
/// overlap's own line; off, every line as it was and the overlap line `off`.
#[test]
fn the_phase_b_overlap_readout_names_its_transitions() {
    use stark::multilinear_block::GroupStamps;
    let gib = 1u64 << 30;
    let groups = vec![
        GroupStamps {
            argue: 0.5,
            encode: 0.01,
            open: 0.09,
            open_paid: 0.02,
            overlapped: true,
            open_draws: (40, 7),
            ..GroupStamps::default()
        },
        GroupStamps {
            argue: 0.4,
            encode: 0.02,
            open: 0.08,
            open_paid: 0.0,
            overlapped: true,
            transition_reserved: 20 * gib,
            open_draws: (30, 5),
            ..GroupStamps::default()
        },
        GroupStamps {
            argue: 0.3,
            encode: 0.01,
            open: 0.05,
            open_paid: 0.06,
            transition_reserved: 21 * gib,
            open_draws: (6, 0),
            ..GroupStamps::default()
        },
    ];
    // The trim count is process-wide. Supply it alongside the synthetic stamps.
    let on = block_whir::BlockStamps {
        groups: groups.clone(),
        phase_b_overlap: true,
        ..Default::default()
    }
    .report_with_device_trims(Some(0));
    assert!(on.contains("encode 0.010 open 0.090 paid 0.020\n"), "{on}");
    assert!(
        on.contains("+ one upload helper + one opening helper\n"),
        "{on}"
    );
    assert!(
        on.contains("open(g) beside argue(g+1) [20480, 21504] MiB measured ·"),
        "{on}"
    );
    assert!(
        on.contains(
            "BLOCK PHASE-B OVERLAP: on · transitions overlapped 2 of 2 (serial after a refusal 0) · \
             openings beside an argue 0.200 s, hidden 0.180 s, paid 0.020 s + alone 0.060 s · \
             argue 1.200 s · transition ledger peak max 21504 MiB"
        ),
        "{on}"
    );
    assert!(
        on.contains(
            "openings' stream draws beside an argue background 12 / foreground 70 (the argue's \
             too), alone background 0 / foreground 6 · trims 0 · "
        ),
        "{on}"
    );
    assert!(
        on.contains(
            "· trims 0 · the openings' read-backs pinned 0 / pageable 0 (0.0 MiB pinned)\n"
        ),
        "{on}"
    );
    let pinned = block_whir::BlockStamps {
        groups: groups.clone(),
        phase_b_overlap: true,
        phase_b_pinned: true,
        background_readbacks: (5887, 0, 3 << 20),
        ..Default::default()
    }
    .report_with_device_trims(Some(7));
    assert!(
        pinned.contains("BLOCK PHASE-B OVERLAP: pinned · transitions overlapped 2 of 2"),
        "{pinned}"
    );
    assert!(
        pinned.contains(
            "· trims 7 · the openings' read-backs pinned 5887 / pageable 0 (3.0 MiB pinned)\n"
        ),
        "{pinned}"
    );
    let off = block_whir::BlockStamps {
        groups,
        ..Default::default()
    }
    .report_with_device_trims(Some(0));
    assert!(off.contains("encode 0.010 open 0.090\n"), "{off}");
    assert!(off.contains("+ one upload helper\n"), "{off}");
    assert!(!off.contains(" measured"), "{off}");
    assert!(
        off.contains("BLOCK PHASE-B OVERLAP: off · transitions overlapped 2 of 2"),
        "{off}"
    );
}

/// ★ On a card with a background pool (`LAMBDA_VM_STREAM_CLASSES` unset or
/// `priority`), every stream the openings beside an argue draw is a
/// background one: as many as the same group's openings drew alone, all of
/// them foreground, with the overlap off. A device call they made from
/// another thread would draw a foreground stream and show here as fewer.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "box: needs a card and the stream classes on (the default)"]
fn phase_b_overlap_openings_draw_background_streams() {
    assert!(
        math_cuda::stream_class::setting().split(),
        "run with LAMBDA_VM_STREAM_CLASSES unset or priority"
    );
    let elf = asm_elf_bytes("test_keccak256");
    let mut format = many_groups();
    // Codewords of 2^16 and more: the card's, not the host's.
    format.zf.whir_stack = StackVars::new(14).expect("a valid stack");
    let run = |overlap: bool| {
        let mut o = streamed(MaxRowsConfig::small(), 5, 3);
        o.phase_b_overlap = if overlap {
            stark::multilinear_block::PhaseBOverlap::On
        } else {
            stark::multilinear_block::PhaseBOverlap::Off
        };
        prove_block_whir_with(
            &elf,
            &[],
            &ProofOptions::default_test_options(),
            &format,
            &o,
            &Deviations::default(),
        )
        .expect("prove")
        .1
    };
    let (alone, beside) = (run(false), run(true));
    assert!(alone.groups.len() > 2, "{} groups", alone.groups.len());
    let drawn: u64 = alone.groups.iter().map(|g| g.open_draws.0).sum();
    println!(
        "PHASE-B DRAWS: alone {:?} · beside {:?}",
        alone
            .groups
            .iter()
            .map(|g| g.open_draws)
            .collect::<Vec<_>>(),
        beside
            .groups
            .iter()
            .map(|g| g.open_draws)
            .collect::<Vec<_>>()
    );
    assert!(drawn > 0, "no opening drew a stream: nothing to compare");
    let mut compared = 0;
    for (g, (a, b)) in alone.groups.iter().zip(&beside.groups).enumerate() {
        assert_eq!(a.open_draws.1, 0, "group {g}: a background draw alone");
        if b.overlapped {
            assert_eq!(
                b.open_draws.1, a.open_draws.0,
                "group {g}: beside an argue, the openings' draws"
            );
            compared += usize::from(a.open_draws.0 > 0);
        }
    }
    assert!(compared > 0, "no overlapped group drew a stream");
}

/// ★ On a card, `pinned` sends every read-back of the openings' threads
/// through pinned staging, none the stream's own way, and the proof is the
/// overlap's own bytes and verifies. With the overlap on but not pinned, the
/// openings read back the stream's own way and none takes the pinned path.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "box: needs a card"]
fn pinned_openings_read_back_through_pinned_staging() {
    use stark::multilinear_block::PhaseBOverlap::{On, Pinned};
    let elf = asm_elf_bytes("test_keccak256");
    let mut format = many_groups();
    // Codewords of 2^16 and more: the card's, not the host's.
    format.zf.whir_stack = StackVars::new(14).expect("a valid stack");
    let run = |overlap| {
        let mut o = streamed(MaxRowsConfig::small(), 5, 3);
        o.phase_b_overlap = overlap;
        prove_block_whir_with(
            &elf,
            &[],
            &ProofOptions::default_test_options(),
            &format,
            &o,
            &Deviations::default(),
        )
        .expect("prove")
    };
    let bytes = |p: &BlockWhirProof| {
        rkyv::to_bytes::<rkyv::rancor::Error>(p)
            .expect("serialize")
            .to_vec()
    };
    let (on_proof, on) = run(On);
    let (pinned_proof, pinned) = run(Pinned);
    assert!(
        pinned.groups.iter().any(|g| g.overlapped),
        "no transition overlapped"
    );
    let (on_pinned, on_pageable, _) = on.background_readbacks;
    assert!(
        on_pinned == 0 && on_pageable > 0,
        "on: the openings' read-backs {:?}",
        on.background_readbacks
    );
    let (pinned_pinned, pinned_pageable, _) = pinned.background_readbacks;
    assert!(
        pinned_pinned > 0 && pinned_pageable == 0,
        "pinned: the openings' read-backs {:?}",
        pinned.background_readbacks
    );
    let report = pinned.report();
    assert!(
        report.contains("BLOCK PHASE-B OVERLAP: pinned ·"),
        "{report}"
    );
    assert!(verify(&pinned_proof, &elf, &format), "pinned");
    if crypto::grinding::deterministic() {
        assert_eq!(bytes(&pinned_proof), bytes(&on_proof), "the proof");
    }
}

/// The word families' chunks a streamed prove handed out (counted where its
/// ops are dropped): kept, never recorded or dropped, as no regenerator cuts
/// one. At least one, or a test excluding them would exclude nothing.
fn kept_word_chunks(stamps: &block_whir::BlockStamps) -> usize {
    let handout = &stamps.windows.handout;
    let words = crate::tables::trace_builder::StreamTable::WORDS
        .iter()
        .map(|t| handout.chunks[t.position()])
        .sum();
    assert!(words > 0, "no word family chunk handed out");
    words
}

/// A streamed prove under live regeneration `mode`, with `deviations`: its
/// proof or why it was refused, and its stamps.
fn regenerated(
    elf: &[u8],
    format: &BlockFormat,
    mode: block_whir::regen::RegenMode,
    deviations: Deviations,
) -> Result<(BlockWhirProof, block_whir::BlockStamps), crate::Error> {
    regenerated_at(elf, format, mode, deviations, MaxRowsConfig::small())
}

/// [`regenerated`] with chunks of `max_rows`.
fn regenerated_at(
    elf: &[u8],
    format: &BlockFormat,
    mode: block_whir::regen::RegenMode,
    deviations: Deviations,
    max_rows: MaxRowsConfig,
) -> Result<(BlockWhirProof, block_whir::BlockStamps), crate::Error> {
    regenerated_with(elf, format, mode, deviations, max_rows, |_| {})
}

/// [`regenerated_at`] with the options changed by `tune` before the prove.
fn regenerated_with(
    elf: &[u8],
    format: &BlockFormat,
    mode: block_whir::regen::RegenMode,
    deviations: Deviations,
    max_rows: MaxRowsConfig,
    tune: impl FnOnce(&mut BlockOptions),
) -> Result<(BlockWhirProof, block_whir::BlockStamps), crate::Error> {
    let mut o = streamed(max_rows, 5, 3);
    o.layout_workers = 3;
    o.drop_streamed_ops = true;
    o.regen = Some(mode);
    tune(&mut o);
    // KECCAK_RND built on the host unless a test asks otherwise: its tables
    // are then droppable, and these tests rebuild them with LT's. CPU
    // likewise (a card build's default fills it from its records): these
    // tests drop and rebuild it as packed chunks, and the records tests ask
    // for theirs.
    let deviations = Deviations {
        card_fill: deviations.card_fill.or(Some(false)),
        card_fill_streamed: deviations.card_fill_streamed.or(Some(false)),
        // KECCAK_RND built at the finish unless a test asks otherwise: the
        // rest's regenerator then rebuilds its tables with LT's.
        stream_keccak_rnd: deviations.stream_keccak_rnd.or(Some(false)),
        regen_under_slots: true,
        ..deviations
    };
    prove_block_whir_with(
        elf,
        &[],
        &ProofOptions::default_test_options(),
        format,
        &o,
        &deviations,
    )
}

/// How long a hang guard waits for a regenerating prove: ten times the plain
/// prove the test timed before it, and at least ten minutes. A hang never
/// returns, so any bound finds one; a bound scaled to the plain prove also
/// holds where every prove is slower (a host without a card, a costlier base
/// hash), where a fixed one fails a prove that completes.
fn hang_bound(plain: std::time::Duration) -> std::time::Duration {
    std::time::Duration::from_secs(600).max(plain.saturating_mul(10))
}

/// The hang guard's bound: ten minutes under a fast plain prove, ten plain
/// proves past one minute.
#[test]
fn a_hang_bound_is_ten_plain_proves_and_at_least_ten_minutes() {
    use std::time::Duration;
    assert_eq!(hang_bound(Duration::ZERO), Duration::from_secs(600));
    assert_eq!(
        hang_bound(Duration::from_secs(60)),
        Duration::from_secs(600)
    );
    assert_eq!(
        hang_bound(Duration::from_secs(61)),
        Duration::from_secs(610)
    );
    assert_eq!(
        hang_bound(Duration::from_secs(550)),
        Duration::from_secs(5500)
    );
    assert_eq!(hang_bound(Duration::MAX), Duration::MAX);
}

/// A block proves and verifies at the host's own memory target: `auto`
/// regeneration with no target given, so the prove reads
/// `LAMBDA_VM_BLOCK_MEMORY_TARGET_GIB` or, unset, the machine's limit
/// ([`block_whir::memory_target_bytes`]). On a large host nothing arms; on a
/// small one (or with the knob set low) tables drop and come back. Either way
/// the partition is the plain prove's, every dropped table is rebuilt, and the
/// proof verifies. With the knob below 1 GiB the prove must arm. This is the
/// test a low-memory run names to show the prover still works on a smaller
/// machine.
#[test]
fn a_block_proves_at_the_hosts_memory_target() {
    use crate::block_whir::regen::RegenMode;
    let elf = asm_elf_bytes("test_keccak256");
    let format = many_groups();
    let (plain, _) =
        regenerated(&elf, &format, RegenMode::Off, Deviations::default()).expect("prove");
    let target = block_whir::memory_target_bytes();
    let (proof, stamps) =
        regenerated(&elf, &format, RegenMode::Auto, Deviations::default()).expect("prove");
    let r = stamps.regen.expect("live regeneration's readout");
    let lines = r.lines.join("\n");
    eprintln!(
        "HOST TARGET TEST: target {:.6} GiB · dropped {} · regenerated {}",
        target as f64 / (1u64 << 30) as f64,
        r.dropped,
        r.regenerated
    );
    assert_eq!(
        r.regenerated, r.dropped,
        "every dropped table back\n{lines}"
    );
    assert_eq!((r.mismatches, r.failed), (0, 0), "{lines}");
    assert_eq!(r.error, None, "{lines}");
    if target < 1 << 30 {
        assert!(r.dropped > 0, "a target under 1 GiB must arm\n{lines}");
    }
    assert_eq!(proof.groups, plain.groups, "the partition");
    assert!(verify(&proof, &elf, &format));
}

/// ★ The real-memory guard arms where the page-locked pool hides the host. A
/// 24 GiB pool is locked at the prove's entry, and the target sits 16 GiB
/// above what the host held before it. The netted reading (the pool's free
/// part taken off) with the rule's reserve stays under that target; what the
/// host really holds, the pool counted, passes it by about 8 GiB. The guard
/// alone sends tables out (or hands the walk's parked tables off), live
/// regeneration arms, every dropped table comes back, and the proof verifies
/// with the plain prove's partition. It must be the process's first prove: the
/// pool's netting ends with it.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "box: needs a card and 24 GiB to lock"]
fn the_real_memory_guard_arms_where_the_pool_hides_the_host() {
    use crate::block_whir::regen::RegenMode;
    if math_cuda::device::backend().is_err() {
        eprintln!("REAL MEMORY GUARD TEST: SKIPPED, no device");
        return;
    }
    assert_eq!(
        math_cuda::pinned::set_pool_gib_for_tests(24),
        24,
        "the knob was read already"
    );
    let elf = asm_elf_bytes("test_keccak256");
    let format = many_groups();
    let before = block_whir::host_real_bytes_now();
    let target = before + (16u64 << 30);
    let (proof, stamps) = regenerated(
        &elf,
        &format,
        RegenMode::Auto,
        Deviations {
            memory_target: Some(target),
            ..Deviations::default()
        },
    )
    .expect("prove");
    let pinned = stamps.pinned.expect("the pool's stats");
    assert_eq!(pinned.locked_bytes, 24 << 30, "the pool locked whole");
    let r = stamps.regen.as_ref().expect("live regeneration's readout");
    let lines = r.lines.join("\n");
    eprintln!(
        "REAL MEMORY GUARD TEST: before {before} target {target} · {:?} · alone {}\n{lines}",
        stamps.drops, stamps.real_guard_alone
    );
    assert!(
        stamps.real_guard_alone > 0,
        "the guard decided nothing alone: {:?}\n{lines}",
        stamps.drops
    );
    assert!(lines.contains("armed at"), "nothing armed\n{lines}");
    assert!(r.dropped > 0, "nothing dropped\n{lines}");
    assert_eq!(r.regenerated, r.dropped, "every table back\n{lines}");
    assert!(verify(&proof, &elf, &format));
    let (plain, _) =
        regenerated(&elf, &format, RegenMode::Off, Deviations::default()).expect("prove");
    assert_eq!(proof.groups, plain.groups, "the partition");
}

/// ★ The forced mode is refused by name under the slot plan, before any table is built, and the
/// default mode proves there with every table held.
#[test]
fn live_regeneration_is_refused_by_name_under_the_slot_plan() {
    use crate::block_whir::regen::{REGEN_OFF_UNDER_SLOTS, RegenMode};
    let elf = asm_elf_bytes("sub");
    let format = many_groups();
    let prove = |mode| {
        let mut o = streamed(MaxRowsConfig::small(), 5, 3);
        o.layout_workers = 3;
        o.drop_streamed_ops = true;
        o.regen = Some(mode);
        // A target of 0: the `auto` rule would want every table out.
        let deviations = Deviations {
            memory_target: Some(0),
            ..Deviations::default()
        };
        let opts = ProofOptions::default_test_options();
        prove_block_whir_with(&elf, &[], &opts, &format, &o, &deviations)
    };
    let why = match prove(RegenMode::Always) {
        Err(e) => format!("{e:?}"),
        Ok(_) => panic!("the forced mode proved under the slot plan"),
    };
    assert!(why.contains(REGEN_OFF_UNDER_SLOTS), "{why}");
    let (proof, stamps) = prove(RegenMode::Auto).expect("every table held");
    let r = stamps.regen.expect("the readout");
    assert_eq!(r.dropped, 0, "{:?}", r.lines);
    assert!(verify(&proof, &elf, &format));
}

/// Without live regeneration nothing leaves the host, even where the `auto`
/// rule would want every table out (a target of 0): there is no rule to arm,
/// no drops line, and the proof is the same bytes.
#[test]
fn without_live_regeneration_every_table_is_held() {
    use crate::block_whir::regen::RegenMode;
    let elf = asm_elf_bytes("test_keccak256");
    let format = many_groups();
    let bytes = |p: &BlockWhirProof| {
        rkyv::to_bytes::<rkyv::rancor::Error>(p)
            .expect("serialize")
            .to_vec()
    };
    let (plain, _) =
        regenerated(&elf, &format, RegenMode::Off, Deviations::default()).expect("prove");
    let (held, stamps) = regenerated(
        &elf,
        &format,
        RegenMode::Off,
        Deviations {
            memory_target: Some(0),
            ..Deviations::default()
        },
    )
    .expect("prove");
    assert!(stamps.regen.is_none());
    assert!(stamps.drops.is_none(), "{:?}", stamps.drops);
    assert!(
        !stamps.report().contains("BLOCK DROPS"),
        "{}",
        stamps.report()
    );
    assert_eq!(held.groups, plain.groups, "the partition");
    assert!(verify(&held, &elf, &format));
    if crypto::grinding::deterministic() {
        assert_eq!(bytes(&held), bytes(&plain), "the proof");
    }
}

/// N4c's liveness: phase A ends in an error right after the finish, with the
/// streamed chunks' regenerator started and waiting on chunks not yet
/// decided. The prove returns the error (its window closed, its thread
/// joined) and never hangs.
#[test]
fn an_early_regenerator_never_hangs_a_failed_phase_a() {
    use crate::block_whir::regen::RegenMode;
    let elf = asm_elf_bytes("test_keccak256");
    let format = many_groups();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let out = regenerated(
            &elf,
            &format,
            RegenMode::Always,
            Deviations {
                streamed_drop_delay: Some(std::time::Duration::from_millis(400)),
                abort_after_finish: true,
                ..Deviations::default()
            },
        );
        let _ = tx.send(out.map(|_| ()).map_err(|e| format!("{e:?}")));
    });
    let out = rx
        .recv_timeout(std::time::Duration::from_secs(600))
        .expect("the failed prove returned");
    let why = out.expect_err("phase A failed");
    assert!(
        why.contains("a test's abort right after the finish"),
        "{why}"
    );
}

/// ★ Live regeneration never proves over columns it did not rebuild, and never
/// hangs: a deposit one bit off is refused at its slot before any device work
/// ("not the ones dropped"); with the digest off, the kept tree top refuses it
/// in the opening; a walk that fails, a generator that dies outside its catch,
/// or a chunk the slicer never cuts leaves its table refused ("did not bring
/// its columns back"), the prove returning; and phase B told to take the
/// rebuilt groups out of rank order is refused before it starts.
#[test]
fn live_regeneration_refuses_what_it_did_not_rebuild() {
    use crate::block_whir::regen::{LiveFaults, RegenMode};
    let elf = asm_elf_bytes("test_keccak256");
    let format = many_groups();
    let reversed: fn(usize) -> Vec<usize> = |n| (0..n).rev().collect();
    type Order = Option<fn(usize) -> Vec<usize>>;
    let cases: [(&str, LiveFaults, Order, &str); 6] = [
        (
            "a bent deposit",
            LiveFaults {
                bend_rank: Some(1),
                ..LiveFaults::default()
            },
            None,
            "not the ones dropped",
        ),
        (
            "a bent deposit, the digest off",
            LiveFaults {
                bend_rank: Some(1),
                digest_off: true,
                ..LiveFaults::default()
            },
            None,
            "RecomputedCodewordMismatch",
        ),
        (
            "a walk that fails",
            LiveFaults {
                walk_error_at: Some(0),
                ..LiveFaults::default()
            },
            None,
            "did not bring its columns back",
        ),
        (
            "a generator that dies",
            LiveFaults {
                generator_panics_at_rank: Some(0),
                ..LiveFaults::default()
            },
            None,
            "did not bring its columns back",
        ),
        (
            "a chunk never cut",
            LiveFaults {
                skip_rank: Some(0),
                ..LiveFaults::default()
            },
            None,
            "did not bring its columns back",
        ),
        (
            "rebuilt groups out of order",
            LiveFaults::default(),
            Some(reversed),
            "rebuilt groups in group order",
        ),
    ];
    for (what, faults, order, why) in cases {
        let (tx, rx) = std::sync::mpsc::channel();
        let elf = elf.clone();
        std::thread::spawn(move || {
            let out = regenerated(
                &elf,
                &format,
                RegenMode::Always,
                Deviations {
                    regen_faults: faults,
                    phase_b_order: order,
                    ..Deviations::default()
                },
            );
            let _ = tx.send(out.map(|_| ()).map_err(|e| format!("{e:?}")));
        });
        let got = rx
            .recv_timeout(std::time::Duration::from_secs(600))
            .unwrap_or_else(|_| panic!("{what}: the prove hung"));
        match got {
            Err(e) => assert!(e.contains(why), "{what}: refused for another reason: {e}"),
            Ok(()) => panic!("{what}: proved"),
        }
    }
}

/// ★ Windows of one byte (N3): each admits only its frontier, so a phase-B
/// order or a group that takes a class out of its rank order cannot complete.
/// With every streamed chunk and every KECCAK_RND and LT table dropped, the
/// interleaved order proves the same bytes, within a bound on the time
/// ([`hang_bound`]).
#[test]
#[ignore = "live regeneration is off under the slot plan (regen::regen_off): back when it finds tables by their place there"]
fn one_byte_windows_take_each_class_in_its_order() {
    use crate::block_whir::regen::RegenMode;
    let elf = asm_elf_bytes("test_keccak256");
    let format = many_groups();
    let started = std::time::Instant::now();
    let (plain, _) =
        regenerated(&elf, &format, RegenMode::Off, Deviations::default()).expect("prove");
    let bound = hang_bound(started.elapsed());
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let out = regenerated(
            &elf,
            &format,
            RegenMode::Always,
            Deviations {
                regen_windows: Some((1, 1)),
                ..Deviations::default()
            },
        );
        let _ = tx.send(out.map_err(|e| format!("{e:?}")));
    });
    let (proof, stamps) = rx
        .recv_timeout(bound)
        .expect("the prove did not hang")
        .expect("prove");
    let r = stamps.regen.expect("live regeneration's readout");
    let lines = r.lines.join("\n");
    assert!(r.rest_dropped > 0 && r.dropped > r.rest_dropped, "{lines}");
    assert_eq!(r.regenerated, r.dropped, "{lines}");
    assert_ne!(
        r.phase_b_order,
        (0..proof.groups.len()).collect::<Vec<_>>(),
        "the interleaved order is group order"
    );
    assert_eq!(proof.groups, plain.groups);
    if crypto::grinding::deterministic() {
        let bytes = |p: &BlockWhirProof| {
            rkyv::to_bytes::<rkyv::rancor::Error>(p)
                .expect("serialize")
                .to_vec()
        };
        assert!(bytes(&proof) == bytes(&plain), "the proof differs");
    }
}

/// ★ One class a group (N3): with groups of 2^24-cell polynomials the block
/// is one group, holding every streamed chunk and every KECCAK_RND and LT table
/// of the rest. Under `always` it drops the streamed class only, the class of
/// its first droppable table, and holds the rest's tables in place (phase B
/// could not take one group in both classes' orders); the proof is the bytes
/// regeneration off proves, and verifies. A group that dropped both classes is
/// refused before phase B, never proved and never left to hang.
#[test]
#[ignore = "live regeneration is off under the slot plan (regen::regen_off): back when it finds tables by their place there"]
fn a_mixed_boundary_group_drops_one_class_only() {
    use crate::block_whir::regen::RegenMode;
    let elf = asm_elf_bytes("test_keccak256");
    let mut format = many_groups();
    format.zf.whir_stack = StackVars::new(24).expect("a valid stack");
    let started = std::time::Instant::now();
    let (plain, plain_stamps) =
        regenerated(&elf, &format, RegenMode::Off, Deviations::default()).expect("prove");
    let bound = hang_bound(started.elapsed());
    // Every streamed chunk but the word families' (kept).
    let streamed = plain_stamps.streamed.1 - kept_word_chunks(&plain_stamps);
    let (tx, rx) = std::sync::mpsc::channel();
    {
        let elf = elf.clone();
        std::thread::spawn(move || {
            let out = regenerated(&elf, &format, RegenMode::Always, Deviations::default());
            let _ = tx.send(out.map_err(|e| format!("{e:?}")));
        });
    }
    let (proof, stamps) = rx
        .recv_timeout(bound)
        .expect("the prove did not hang")
        .expect("a mixed group is proved, one class dropped");
    let r = stamps.regen.expect("live regeneration's readout");
    let lines = r.lines.join("\n");
    assert_eq!(proof.groups.len(), 1, "one group: {:?}", proof.groups);
    assert_eq!(r.dropped, streamed, "the streamed class dropped\n{lines}");
    assert_eq!(r.rest_dropped, 0, "no rest table dropped\n{lines}");
    assert!(r.held > 0, "the rest's tables held\n{lines}");
    assert_eq!(r.regenerated, r.dropped, "{lines}");
    assert!(lines.contains(&format!("{} held", r.held)), "{lines}");
    assert_eq!(proof.groups, plain.groups);
    assert!(verify(&proof, &elf, &format));
    if crypto::grinding::deterministic() {
        let bytes = |p: &BlockWhirProof| {
            rkyv::to_bytes::<rkyv::rancor::Error>(p)
                .expect("serialize")
                .to_vec()
        };
        assert!(bytes(&proof) == bytes(&plain), "the proof differs");
    }
}

/// ★ The rest's regenerator refuses what it did not build again (N3): a
/// deposit of other columns, a generator that dies, a table never built — each
/// at the rest's first dropped table — refuse the prove before any of that
/// table's device work, never prove over it, and never hang.
#[test]
fn the_rest_regenerator_refuses_what_it_did_not_rebuild() {
    use crate::block_whir::regen::{LiveFaults, RegenMode};
    let elf = asm_elf_bytes("test_keccak256");
    let format = many_groups();
    let cases: [(&str, LiveFaults, &str); 3] = [
        (
            "a bent rest deposit",
            LiveFaults {
                bend_rank: Some(0),
                ..LiveFaults::default()
            },
            "not the ones dropped",
        ),
        (
            "a rest generator that dies",
            LiveFaults {
                generator_panics_at_rank: Some(0),
                ..LiveFaults::default()
            },
            "did not bring its columns back",
        ),
        (
            "a rest table never built",
            LiveFaults {
                skip_rank: Some(0),
                ..LiveFaults::default()
            },
            "did not bring its columns back",
        ),
    ];
    for (what, faults, why) in cases {
        let (tx, rx) = std::sync::mpsc::channel();
        let elf = elf.clone();
        std::thread::spawn(move || {
            let out = regenerated(
                &elf,
                &format,
                RegenMode::Always,
                Deviations {
                    rest_faults: faults,
                    ..Deviations::default()
                },
            );
            let _ = tx.send(out.map(|_| ()).map_err(|e| format!("{e:?}")));
        });
        let got = rx
            .recv_timeout(std::time::Duration::from_secs(600))
            .unwrap_or_else(|_| panic!("{what}: the prove hung"));
        match got {
            Err(e) => assert!(e.contains(why), "{what}: refused for another reason: {e}"),
            Ok(()) => panic!("{what}: proved"),
        }
    }
}

/// AIR order for the page tables, so a rest laid out inline and one streamed
/// on workers hand their tables on in the same order: the streamed rest hands
/// the page tables on right after KECCAK_RND's by default
/// ([`Deviations::pages_first`]), while the inline rest is built whole and
/// laid out in AIR order, so the partitions would differ by that order alone.
fn page_tables_in_air_order() -> Deviations {
    Deviations {
        pages_first: Some(false),
        ..Deviations::default()
    }
}

/// Phase A commits every group to be retired before it is opened
/// (`StackedCommitment::commit_to_retire`), so a joint run may be streamed
/// into its leaves (`multilinear::gpu::streamed_joint_leaves`): a block under
/// one tree a run commits joint runs in phase A, each of them to be retired.
/// Read from phase A's own group stamps, around each group's commit, so a
/// prepared stack committed elsewhere (`commit`, opened whole) never counts.
#[test]
fn phase_a_commits_its_joint_runs_to_be_retired() {
    let elf = asm_elf_bytes("all_instructions_64");
    // One chain a run of the group's polynomials, so one round-0 tree a run.
    let format = BlockFormat {
        group: multilinear::whir_chain::GroupFold::Indexed,
        ..many_groups()
    };
    assert_eq!(
        format.zf.whir_trees,
        multilinear::whir_chain::Round0Trees::One,
        "one tree a run"
    );
    let (proof, stamps) = prove_block_whir_with(
        &elf,
        &[],
        &ProofOptions::default_test_options(),
        &format,
        &streamed(MaxRowsConfig::small(), 16, 3),
        &Deviations::default(),
    )
    .expect("prove");
    let sum = |k: usize| stamps.groups.iter().map(|g| g.joint_runs[k]).sum::<u64>();
    assert!(sum(0) > 0, "no joint run committed in phase A");
    assert_eq!(
        sum(1),
        sum(0),
        "a joint run committed in phase A that may be opened whole"
    );
    assert!(
        stamps
            .groups
            .iter()
            .filter(|g| g.joint_runs[2] == 0)
            .all(|g| g.commit_streamed_not_held == 0),
        "a group that streamed nothing adds nothing back"
    );
    assert!(verify(&proof, &elf, &format));
}

/// ★ BITWISE's lookups from LT's, BRANCH's and BYTEWISE's tables
/// ([`Deviations::bitwise_from_tables`], the block's default), counted from
/// each table's rows as it is built, commit what BITWISE handed on last
/// commits with phase 4's count from the ops: the same partition and the same
/// group roots, and the proof verifies. The default is that. The slot plan
/// puts BITWISE in the page group whenever it arrives, so the rollback
/// (`bitwise_from_tables: Some(false)`), which hands it on first, makes the
/// same partition. The finish keeps only the streamed chunks' tails, as the
/// block does.
#[test]
fn bitwise_from_tables_commits_bitwise_lasts_tables_and_verifies() {
    let elf = asm_elf_bytes("test_bitwise_table_sources");
    let format = many_groups();
    let max_rows = MaxRowsConfig {
        cpu: 4,
        ..MaxRowsConfig::small()
    };
    let mut o = streamed(max_rows, 5, 2);
    o.layout_workers = 3;
    o.drop_streamed_ops = true;
    assert!(o.rest_streams(), "the rest streams");
    let proved = |what: &str, deviations: Deviations| {
        let (proof, stamps) = prove_block_whir_with(
            &elf,
            &[],
            &ProofOptions::default_test_options(),
            &format,
            &o,
            &deviations,
        )
        .expect("prove");
        assert!(stamps.streamed.1 > 0, "{what}: no chunk handed out");
        assert!(verify(&proof, &elf, &format), "{what}");
        proof
    };
    let from_ops = proved(
        "from the ops",
        Deviations {
            rest_bitwise_last: true,
            bitwise_from_tables: Some(false),
            ..Deviations::default()
        },
    );
    let from_tables = proved(
        "from the tables",
        Deviations {
            bitwise_from_tables: Some(true),
            ..Deviations::default()
        },
    );
    let counts = &from_tables.table_counts;
    assert!(counts.lt > 0 && counts.branch > 0 && counts.bytewise > 0);
    assert_eq!(from_tables.groups, from_ops.groups, "the partition");
    assert_eq!(
        from_tables.proof.roots, from_ops.proof.roots,
        "the committed tables"
    );
    let default = proved("the default", Deviations::default());
    assert_eq!(
        default.groups, from_tables.groups,
        "the default's partition"
    );
    assert_eq!(
        default.proof.roots, from_tables.proof.roots,
        "the default's tables"
    );
    let rollback = proved(
        "the rollback",
        Deviations {
            bitwise_from_tables: Some(false),
            ..Deviations::default()
        },
    );
    let kinds = kinds_of(&default, &elf, &format);
    assert_eq!(kinds[0], "BITWISE");
    for (what, p) in [("the default", &default), ("the rollback", &rollback)] {
        let pages = page_groups(p, &kinds);
        assert!(pages.iter().flatten().any(|&t| t == 0), "{what}: BITWISE");
    }
    assert_eq!(
        rollback.groups, from_tables.groups,
        "the rollback's partition"
    );
}

/// ★ The slot plan puts every page table and KECCAK_RC in the page group,
/// whenever the finish hands them on: pages-first on, off and unset make one
/// partition, with the same canonical prepared run, and each proof verifies.
#[test]
fn the_page_group_does_not_follow_pages_first() {
    let elf = asm_elf_bytes("test_keccak256");
    let format = many_groups();
    let mut o = streamed(MaxRowsConfig::small(), 5, 3);
    o.layout_workers = 3;
    assert!(o.rest_streams(), "the rest streams");
    let proved = |what: &str, pages_first: Option<bool>| {
        let proof = prove_with(
            &elf,
            &format,
            &o,
            &Deviations {
                pages_first,
                ..Deviations::default()
            },
        );
        assert!(verify(&proof, &elf, &format), "{what}");
        proof
    };
    let default = proved("the default", None);
    let first = proved("the pages next", Some(true));
    let rollback = proved("the rollback", Some(false));
    let opts = ProofOptions::default_test_options();
    let frame = block_whir::block_frame(default.statement(), &elf, &opts, &format).expect("frame");
    let names: Vec<String> = frame
        .airs
        .air_refs()
        .iter()
        .map(|air| air.name().to_string())
        .collect();
    let pages: Vec<u32> = (0..names.len())
        .filter(|&i| names[i].starts_with("PAGE"))
        .map(|i| i as u32)
        .collect();
    let decode = names
        .iter()
        .position(|n| n == "DECODE")
        .expect("a DECODE table") as u32;
    let keccak_rc = names
        .iter()
        .position(|n| n == "KECCAK_RC")
        .expect("a KECCAK_RC table") as u32;
    let dense = crate::genesis::dense_page_tables(&frame.page_configs, &frame.page_tables);
    let canonical: Vec<_> = dense.iter().map(|&i| pages[i]).chain([decode]).collect();
    let other_pages: Vec<_> = pages.iter().filter(|p| !canonical.contains(p)).collect();
    assert!(!pages.is_empty(), "no page table");
    assert!(!other_pages.is_empty(), "no unprepared page table");
    let kinds = kinds_of(&default, &elf, &format);
    for (what, p) in [
        ("the default", &default),
        ("the pages next", &first),
        ("the rollback", &rollback),
    ] {
        assert!(
            block_whir::canonical_prepared(&p.groups, &canonical),
            "{what}"
        );
        let held: Vec<u32> = page_groups(p, &kinds).concat();
        assert!(
            pages.iter().chain([&keccak_rc]).all(|t| held.contains(t)),
            "{what}: {held:?}"
        );
        assert_eq!(p.groups, default.groups, "{what}: the partition");
    }
    let flat = |p: &BlockWhirProof| p.groups.iter().flatten().copied().collect::<Vec<u32>>();
    let sorted = |p: &BlockWhirProof| {
        let mut v = flat(p);
        v.sort_unstable();
        v
    };
    assert_eq!(sorted(&rollback), sorted(&default), "the same tables");
    assert_eq!(
        format!("{:?}", rollback.table_counts),
        format!("{:?}", default.table_counts)
    );
}

/// ★ The slot plan packs KECCAK_RND's tables by their kind and never with
/// DECODE, which the page group holds, so handing them on first
/// ([`Deviations::keccak_rnd_first`], the block's default) or in AIR order
/// makes the same groups of KECCAK_RND and the same page group. The tables and
/// their counts do not move, and the proofs verify under the unchanged verifier.
#[test]
fn keccak_rnd_first_leaves_its_groups_and_the_page_group_alone() {
    let elf = asm_elf_bytes("test_keccak256");
    let format = many_groups();
    let mut o = streamed(MaxRowsConfig::small(), 5, 3);
    o.layout_workers = 3;
    assert!(o.rest_streams(), "the rest streams");
    let proved = |what: &str, keccak_rnd_first: Option<bool>| {
        let proof = prove_with(
            &elf,
            &format,
            &o,
            &Deviations {
                keccak_rnd_first,
                ..finish_keccak_rnd()
            },
        );
        assert!(verify(&proof, &elf, &format), "{what}");
        proof
    };
    let default = proved("the default", None);
    let first = proved("KECCAK_RND first", Some(true));
    let rollback = proved("the rollback", Some(false));
    let opts = ProofOptions::default_test_options();
    let frame = block_whir::block_frame(default.statement(), &elf, &opts, &format).expect("frame");
    let names: Vec<String> = frame
        .airs
        .air_refs()
        .iter()
        .map(|air| air.name().to_string())
        .collect();
    let keccak_rnd: Vec<u32> = (0..names.len())
        .filter(|&i| names[i].starts_with("KECCAK_RND"))
        .map(|i| i as u32)
        .collect();
    let decode = names
        .iter()
        .position(|n| n == "DECODE")
        .expect("a DECODE table") as u32;
    assert!(
        keccak_rnd.len() > 1,
        "{} KECCAK_RND tables",
        keccak_rnd.len()
    );
    let flat = |p: &BlockWhirProof| p.groups.iter().flatten().copied().collect::<Vec<u32>>();
    let kinds = kinds_of(&default, &elf, &format);
    let keccak_rnd_groups = |p: &BlockWhirProof| -> Vec<Vec<u32>> {
        let held = |g: &&Vec<u32>| g.iter().any(|t| keccak_rnd.contains(t));
        p.groups.iter().filter(held).cloned().collect()
    };
    assert_eq!(default.groups, first.groups, "the default's partition");
    for (what, p) in [("the default", &default), ("the rollback", &rollback)] {
        let pages = page_groups(p, &kinds);
        assert!(pages.concat().contains(&decode), "{what}: DECODE");
        assert_eq!(pages, page_groups(&default, &kinds), "{what}: the pages");
        assert_eq!(
            keccak_rnd_groups(p),
            keccak_rnd_groups(&default),
            "{what}: KECCAK_RND's groups"
        );
    }
    let sorted = |p: &BlockWhirProof| {
        let mut v = flat(p);
        v.sort_unstable();
        v
    };
    assert_eq!(sorted(&rollback), sorted(&default), "the same tables");
    assert_eq!(
        format!("{:?}", rollback.table_counts),
        format!("{:?}", default.table_counts)
    );
}

/// With the AIR set built beside them, an early KECCAK_RND table laid out
/// with an AIR that is not the run's at its place (each named for the next
/// table) is refused once the set exists: the prove ends in an error, not a
/// proof.
#[test]
fn an_early_keccak_rnd_table_laid_out_with_another_air_is_refused() {
    let elf = asm_elf_bytes("test_keccak256");
    let format = many_groups();
    let mut o = streamed(MaxRowsConfig::small(), 5, 3);
    o.layout_workers = 3;
    let refused = prove_block_whir_with(
        &elf,
        &[],
        &ProofOptions::default_test_options(),
        &format,
        &o,
        &Deviations {
            rest_airs_beside: Some(true),
            rest_airs_beside_misnamed: true,
            ..finish_keccak_rnd()
        },
    );
    let Err(e) = refused else {
        panic!("a table laid out with another AIR proved");
    };
    // The layout thread refuses the table and stops; whether the builder then
    // finds the layout gone as it hands a table on, or the finish's byte gate
    // stopped by the packer going down with it, is a race. Either way the
    // prove names the layout's cause.
    let message = format!("{e:?}");
    assert!(
        message.contains("laid out with KECCAK_RND[1]") && message.contains("KECCAK_RND[0]"),
        "{message}"
    );
}

/// The bounded layout (D-EXEC E3): with three workers and `layout_ahead =
/// Some(k)`, at most `k + 1` streamed chunks are laid out (or in the making)
/// and not yet packed at once, and the groups are the inline layout's. The
/// page tables in AIR order on both ([`page_tables_in_air_order`]).
#[test]
fn the_bounded_layout_holds_at_most_k_plus_one_chunks_unpacked() {
    let elf = asm_elf_bytes("all_instructions_64");
    let format = many_groups();
    let inline = prove_with(
        &elf,
        &format,
        &streamed(MaxRowsConfig::small(), 16, 3),
        &page_tables_in_air_order(),
    );
    for k in [0, 2] {
        let mut o = streamed(MaxRowsConfig::small(), 16, 3);
        o.layout_workers = 3;
        o.layout_ahead = Some(k);
        let (proof, stamps) = prove_block_whir_with(
            &elf,
            &[],
            &ProofOptions::default_test_options(),
            &format,
            &o,
            &page_tables_in_air_order(),
        )
        .expect("prove");
        let most = stamps.layout.ahead_most;
        assert!(
            (1..=k + 1).contains(&most),
            "k {k}: {most} chunks unpacked at once"
        );
        assert_eq!(proof.groups, inline.groups, "k {k}");
        assert!(verify(&proof, &elf, &format));
    }
}

/// The partition is part of the statement: a table named twice, two tables
/// swapped inside a group, or a table moved to another group is refused.
#[test]
fn a_tampered_partition_is_refused() {
    let elf = asm_elf_bytes("all_instructions_64");
    let format = many_groups();
    let proof = prove(&elf, &format, &streamed(MaxRowsConfig::small(), 16, 3));
    assert!(verify(&proof, &elf, &format));

    let mut twice = proof.clone();
    let first = twice.groups[0][0];
    twice.groups[1][0] = first;
    assert!(!verify(&twice, &elf, &format));

    let mut swapped = proof.clone();
    let g = swapped
        .groups
        .iter()
        .position(|g| g.len() >= 2)
        .expect("a group of two");
    swapped.groups[g].swap(0, 1);
    assert!(!verify(&swapped, &elf, &format));

    let mut moved = proof.clone();
    let table = moved.groups[0].pop().expect("a table");
    moved.groups[1].insert(0, table);
    assert!(!verify(&moved, &elf, &format));
}

/// A table missing from the partition is refused.
#[test]
fn a_partition_missing_a_table_is_refused() {
    let elf = asm_elf_bytes("all_instructions_64");
    let format = many_groups();
    let mut proof = prove(&elf, &format, &streamed(MaxRowsConfig::small(), 16, 3));
    let g = proof
        .groups
        .iter()
        .position(|g| g.len() >= 2)
        .expect("a group of two");
    proof.groups[g].pop();
    assert!(!verify(&proof, &elf, &format));
}

/// ★ A group over the verifier's polynomial budget is refused — by that check
/// alone: the same honest proof verifies under a budget that admits it.
#[test]
fn a_group_over_the_stack_budget_is_refused() {
    let elf = asm_elf_bytes("all_instructions_64");
    let mut wide = many_groups();
    wide.group_polys = 4;
    let proof = prove(&elf, &wide, &streamed(MaxRowsConfig::small(), 16, 3));
    assert!(
        verify(&proof, &elf, &wide),
        "the honest proof under its own budget"
    );
    let narrow = BlockFormat {
        group_polys: 2,
        ..wide
    };
    assert!(!verify(&proof, &elf, &narrow));
}

/// ★ More groups than the verifier's maximum is refused — by that check alone:
/// the same honest proof verifies under a maximum that admits it.
#[test]
fn a_partition_over_the_group_maximum_is_refused() {
    let elf = asm_elf_bytes("all_instructions_64");
    let format = many_groups();
    let proof = prove(&elf, &format, &streamed(MaxRowsConfig::small(), 16, 3));
    let n = proof.groups.len();
    assert!(n >= 3 && verify(&proof, &elf, &format));
    let tight = BlockFormat {
        max_groups: n - 1,
        ..format
    };
    assert!(!verify(&proof, &elf, &tight));
    let exact = BlockFormat {
        max_groups: n,
        ..format
    };
    assert!(verify(&proof, &elf, &exact));
}

/// The proof `opts` makes of `elf`, its group count `n`, and the format one group tighter, under
/// which the verifier refuses that proof.
fn one_group_too_many(
    elf: &[u8],
    format: &BlockFormat,
    opts: &BlockOptions,
) -> (usize, BlockFormat) {
    let proof = prove(elf, format, opts);
    let n = proof.groups.len();
    assert!(n >= 2, "{n} groups");
    let tight = BlockFormat {
        max_groups: n - 1,
        ..*format
    };
    let Err(crate::Error::InvalidTableCounts(verifier)) =
        verify_block_whir(&proof, elf, &ProofOptions::default_test_options(), &tight)
    else {
        panic!("the verifier did not refuse {n} groups");
    };
    assert_eq!(
        verifier,
        format!("{n} groups — a block takes at most {}", n - 1)
    );
    (n, tight)
}

/// ★ A block whose slot plan passes the group maximum is proved again with the
/// ordinary packing (the page group kept), which here, at the production
/// window, fits under it. The verifier takes that proof and refuses the slot
/// plan's own.
#[test]
fn a_block_over_the_group_maximum_is_proved_with_the_ordinary_packing() {
    let elf = asm_elf_bytes("all_instructions_64");
    let opts = options(MaxRowsConfig::small(), 16);
    let (n, tight) = one_group_too_many(&elf, &many_groups(), &opts);
    let packed = prove(&elf, &tight, &opts);
    assert!(packed.groups.len() < n, "{} groups", packed.groups.len());
    page_groups(&packed, &kinds_of(&packed, &elf, &tight));
    assert!(verify(&packed, &elf, &tight));
}

/// ★ A block no packing fits is refused by the prover as its groups close, saying how far the block
/// got (the group that went over, not a total): at small windows, where the ordinary packing needs
/// as many groups as the slot plan, and under a maximum of one group, which the page group alone
/// takes.
#[test]
fn the_prover_refuses_a_block_no_packing_fits() {
    let elf = asm_elf_bytes("all_instructions_64");
    let refusal = |format: &BlockFormat, opts: &BlockOptions| {
        let refused = prove_block_whir_with(
            &elf,
            &[],
            &ProofOptions::default_test_options(),
            format,
            opts,
            &Deviations::default(),
        );
        match refused {
            Err(crate::Error::InvalidTableCounts(why)) => why,
            Err(e) => panic!("refused, but not for its groups: {e:?}"),
            Ok(_) => panic!("proved over a maximum of {} groups", format.max_groups),
        }
    };
    let small = streamed(MaxRowsConfig::small(), 16, 3);
    let (n, tight) = one_group_too_many(&elf, &many_groups(), &small);
    assert_eq!(
        refusal(&tight, &small),
        format!(
            "a block takes at most {} groups; this one reached {n} as its groups close",
            n - 1
        )
    );
    let one = BlockFormat {
        max_groups: 1,
        ..many_groups()
    };
    for opts in [small, options(MaxRowsConfig::small(), 16)] {
        assert_eq!(
            refusal(&one, &opts),
            "a block takes at most 1 groups; this one reached 2 as its groups close"
        );
    }
}

/// The AIR set the block verifier builds under the word memory format over
/// `all_instructions_64`, one table of every chunked family,
/// with the pinned format's table forms and one table of every landed
/// call-table kind, and the names of the tables the word format adds.
fn census_air_set() -> (crate::VmAirs, Vec<String>) {
    census_air_set_with(BlockFormat::pinned().keccak_rnd)
}

/// [`census_air_set`] with KECCAK_RND in `keccak_rnd`'s form, and the
/// format's LOCAL_BYTES table when that form argues its byte lookups per
/// group.
fn census_air_set_with(
    keccak_rnd: crate::tables::keccak_rnd::KeccakRndForm,
) -> (crate::VmAirs, Vec<String>) {
    let elf = asm_elf_bytes("all_instructions_64");
    let program = executor::elf::Elf::load(&elf).expect("the ELF loads");
    let opts = ProofOptions::default_test_options();
    let counts = crate::TableCounts {
        cpu: 1,
        lt: 1,
        memw: 0,
        memw_aligned: 0,
        load: 0,
        mul: 1,
        dvrm: 1,
        shift: 1,
        branch: 1,
        memw_register: 1,
        eq: 1,
        bytewise: 1,
        store: 0,
        cpu32: 1,
        keccak: 1,
        keccak_rnd: 1,
        // The retired chips have no AIR.
        ecsm: 0,
        ecdas: 1,
        hint: 0,
        copy: 1,
        blake3: 0,
        is_wh: 0,
        ecrec: 1,
    };
    let pages = crate::tables::trace_builder::Traces::page_configs_from_elf_and_runtime(
        &program,
        &[],
        0,
        1 << 20,
    )
    .expect("pages");
    let inputs =
        crate::BlockAirInputs::new(&opts, &program, vec![1 << 10], &[]).expect("the AIR inputs");
    // The AIR set the block verifier builds, with the pinned format's table
    // forms.
    let pinned = BlockFormat::pinned();
    let mut airs = crate::block_airs(&program, &opts, &counts, &inputs, keccak_rnd, pinned.ecdas);
    if keccak_rnd.byte_lookups_local() {
        airs.with_local_bytes(&opts, 1);
    }
    airs.with_word_memory(&opts, [1; 7], &pages)
        .expect("the word tables");
    // Every landed call-table kind, one table each: the call tables are
    // word-format tables of the same block-wide LogUp.
    let calls: Vec<(crate::call_tables::CallTable, usize)> = crate::call_tables::CallTable::ALL
        .into_iter()
        .filter(|kind| kind.landed())
        .map(|kind| (kind, 1))
        .collect();
    assert!(!calls.is_empty(), "landed call-table kinds");
    airs.with_call_tables(&opts, &calls)
        .expect("the call tables");
    let held = block_whir::WORD_TABLES
        .iter()
        .map(|family| format!("{family}[0]"))
        .chain([
            format!("{}[0]", crate::tables::keccak_w::NAME),
            format!("{}[0]", crate::tables::copy_w::NAME),
            format!("{}[0]", crate::tables::ecrec_w::NAME),
        ])
        .chain(calls.iter().map(|(kind, _)| format!("{}[0]", kind.name())))
        .collect();
    (airs, held)
}

/// ★ The BLAKE2b chain bus (51) has two users in the block's AIR set: BLAKE2B,
/// which sends a call's first state and receives its last, and
/// BLAKE2B_ROUND, which receives a round's state and sends the next. The
/// chain argument (a call's rounds are its own, in order, whatever tables and
/// groups hold them) reads the bus as theirs alone: a third AIR on it could
/// stand in for a round. Over the verifier's AIR set with one table of every
/// chunked family and of every landed call-table kind, in both KECCAK_RND
/// forms.
#[test]
fn the_blake2b_chain_bus_is_used_by_the_two_blake2b_tables_alone() {
    use crate::tables::keccak_rnd::KeccakRndForm;
    use crate::tables::types::BusId;
    let chain = u64::from(BusId::Blake2bChain);
    assert_eq!(chain, 51);
    for form in [BlockFormat::pinned().keccak_rnd, KeccakRndForm::Full] {
        let (airs, _) = census_air_set_with(form);
        let refs = airs.air_refs();
        assert!(refs.len() > 20, "{} AIRs", refs.len());
        // (AIR, its sends on the bus, its receives).
        let users: Vec<(String, usize, usize)> = refs
            .iter()
            .filter_map(|air| {
                let on: Vec<bool> = air
                    .bus_interactions()
                    .iter()
                    .filter(|b| b.bus_id == chain)
                    .map(|b| b.is_sender)
                    .collect();
                (!on.is_empty()).then(|| {
                    let sends = on.iter().filter(|&&s| s).count();
                    (air.name().to_string(), sends, on.len() - sends)
                })
            })
            .collect();
        assert_eq!(
            users,
            [
                ("BLAKE2B[0]".to_string(), 1, 1),
                ("BLAKE2B_ROUND[0]".to_string(), 1, 1),
            ],
            "{form:?}"
        );
    }
}

/// ★ Block-wide LogUp at the group maximum, its worst case over the statements
/// the verifier accepts: the bus balances once a block, so its support counts
/// every group, and a group's most fractions are a table alone at
/// 2^[`block_whir::BLOCK_MAX_TABLE_VARS`] rows times the most bus interactions
/// any block AIR carries a row (1347). The error is
/// (len + 1)(|supp| − 1)/|F| with len the longest bus message and |F| = p³, a
/// committed word decoding to one codeword.
///
/// Under the word memory format len is 217: KECCAK_W's sponge link, which
/// carries KECCAK's 207 values plus the call's input offset and the eight
/// bytes of the word two blocks share. 136.836 bits at 1024 groups, 140.836
/// at 64. Every other AIR of the word set carries at most 208.
///
/// The census reads both constants from the format's AIRs, so a wider AIR or
/// a larger maximum fails here before it moves a figure. The word set holds
/// one table of every landed call-table kind (SHA-256, the 256-bit
/// arithmetic and the field calls), so a wider call table fails here too. The
/// register AIRs (the CPU's 24 interactions, the residual table's 6,
/// REGISTER's 3, the REG bus's 4-value tokens) move neither constant. The
/// word set holds PAGE_W, the CPU's six word tables, MEMW_W and the word
/// chips in their chips' places.
#[test]
fn block_wide_logup_at_the_group_maximum_is_pinned() {
    let census = || -> Vec<(String, usize, usize)> {
        let (airs, held) = census_air_set();
        let refs = airs.air_refs();
        for table in &held {
            assert!(
                refs.iter().any(|air| air.name() == *table),
                "the census holds {table}"
            );
        }
        assert!(
            refs.iter().any(|air| air.name().starts_with("PAGE_W:")),
            "PAGE_W"
        );
        refs.iter()
            .map(|air| {
                let bus = air.bus_interactions();
                let len = bus.iter().map(|b| b.num_bus_elements()).max().unwrap_or(0);
                (air.name().to_string(), bus.len(), len)
            })
            .collect()
    };
    let most = |airs: &[(String, usize, usize)]| {
        airs.iter()
            .fold((0, 0), |(f, l), (_, f2, l2)| (f.max(*f2), l.max(*l2)))
    };
    let words = census();
    assert_eq!(
        most(&words),
        (1347, 217),
        "the census under the word memory format"
    );
    // The 217 is KECCAK_W's sponge link alone.
    let longer: Vec<&str> = words
        .iter()
        .filter(|(_, _, len)| *len > 208)
        .map(|(name, _, _)| name.as_str())
        .collect();
    assert_eq!(
        longer,
        [format!("{}[0]", crate::tables::keccak_w::NAME)],
        "the word set's AIRs with a message longer than 208"
    );
    let bits = |groups: usize, len: usize| {
        let support = groups as f64 * 2f64.powi(block_whir::BLOCK_MAX_TABLE_VARS as i32) * 1347f64;
        let field_log2 = 3.0 * (0xFFFF_FFFF_0000_0001u64 as f64).log2();
        field_log2 - ((len as f64 + 1.0) * (support - 1.0)).log2()
    };
    assert_eq!(
        format!("{:.3}", bits(block_whir::BLOCK_MAX_GROUPS, 217)),
        "136.836"
    );
    assert_eq!(format!("{:.3}", bits(64, 217)), "140.836");
}

/// ★ The premise of [`block_wide_logup_at_the_group_maximum_is_pinned`],
/// computed: no group of the verifier's accepted statements holds more
/// block-wide fractions than one table alone at the group maximum
/// (2^[`block_whir::BLOCK_MAX_TABLE_VARS`] rows of the most interactions any
/// AIR carries, 1347).
///
/// A group of more than one table stacks into at most `group_polys`
/// polynomials (the verifier refuses more), each at most 2^27 cells (the
/// widest stack, [`StackVars::WIDEST`]; a table is at most 2^27 rows), so it
/// holds at most `group_polys · 2^27` committed cells; its fractions are at
/// most that times the largest ratio of block-wide interactions to committed
/// columns among the AIRs. A group's LOCAL_BYTES table sits outside that
/// budget, so its block-wide interactions are added at 2^27 rows. Local-bus
/// interactions are a separate per-group sum and do not count. Under both
/// KECCAK_RND forms (the pinned one and the default's local lookups).
///
/// Beside it, the floor from the hard caps alone (2^16 tables, each 2^27
/// rows of 1347 interactions): 130.836 bits.
#[test]
fn a_group_of_several_tables_stays_under_the_one_table_maximum() {
    use crate::tables::local_bytes::LOCAL_BUSES;
    const MOST: usize = 1347;
    assert_eq!(StackVars::WIDEST, block_whir::BLOCK_MAX_TABLE_VARS);
    let rows = 1usize << block_whir::BLOCK_MAX_TABLE_VARS;
    let group_polys = block_whir::BLOCK_GROUP_POLYS
        .max(block_whir::B3_BASE_GROUP_POLYS)
        .max(BlockFormat::DEFAULT.group_polys);
    let pinned = BlockFormat::pinned();
    for keccak_rnd in [pinned.keccak_rnd, BlockFormat::DEFAULT.keccak_rnd] {
        let (airs, _) = census_air_set_with(keccak_rnd);
        let refs = airs.air_refs();
        // (name, committed columns, block-wide interactions)
        let tables: Vec<(String, usize, usize)> = refs
            .iter()
            .map(|air| {
                let global = air
                    .bus_interactions()
                    .iter()
                    .filter(|i| !LOCAL_BUSES.contains(&i.bus_id))
                    .count();
                (air.name().to_string(), air.trace_layout().0, global)
            })
            .collect();
        let local_bytes: usize = tables
            .iter()
            .filter(|(name, _, _)| name.starts_with("LOCAL_BYTES"))
            .map(|(_, _, n)| *n)
            .sum();
        assert_eq!(
            keccak_rnd.byte_lookups_local(),
            tables.iter().any(|(n, _, _)| n.starts_with("LOCAL_BYTES")),
            "a LOCAL_BYTES table exactly under local lookups"
        );
        let budgeted: Vec<&(String, usize, usize)> = tables
            .iter()
            .filter(|(name, _, _)| !name.starts_with("LOCAL_BYTES"))
            .collect();
        assert!(budgeted.iter().all(|(_, w, _)| *w > 0), "{budgeted:?}");
        // The largest interactions-to-columns ratio, compared exactly.
        let (name, width, count) = budgeted
            .iter()
            .max_by(|a, b| (a.2 * b.1).cmp(&(b.2 * a.1)))
            .map(|t| (t.0.as_str(), t.1, t.2))
            .expect("tables");
        let worst = (group_polys * rows * count).div_ceil(width) + local_bytes * rows;
        println!(
            "census {keccak_rnd:?}: most interactions a column {name} \
             {count}/{width} = {:.3}; a multi-table group at most {worst} fractions, \
             {:.4} of {MOST}·2^27",
            count as f64 / width as f64,
            worst as f64 / (rows * MOST) as f64
        );
        assert!(
            worst <= rows * MOST,
            "{keccak_rnd:?}: a group of several tables can hold {worst} \
             fractions, more than one table alone ({MOST}·2^27): {name} {count}/{width}"
        );
        assert!(
            tables.iter().all(|(_, _, n)| *n <= MOST),
            "{keccak_rnd:?}: an AIR over {MOST}"
        );
    }
    let floor = {
        let support = block_whir::BLOCK_MAX_TABLES as f64 * rows as f64 * MOST as f64;
        let field_log2 = 3.0 * (0xFFFF_FFFF_0000_0001u64 as f64).log2();
        field_log2 - (218.0 * (support - 1.0)).log2()
    };
    assert_eq!(format!("{floor:.3}"), "130.836");
}

/// ★ The compiled zerocheck program of every VM and recursion AIR is the
/// unsimplified walk: `program(betas, w)` and `program_lean(betas, w)`
/// (both through `Builder::finish`, which simplifies) against
/// `values[w] · combine(betas, values[..w])` (`IrShape::run`, which does not),
/// at random betas and factor values. A rewrite that changes a program's
/// value changes prover and verifier together, so no round trip sees it.
#[test]
// The lean shape's B2L fields exist only under a BLAKE2b hash.
#[cfg_attr(
    not(any(feature = "blake2b-256", feature = "blake2b-320")),
    allow(clippy::needless_update)
)]
fn every_air_program_is_its_unsimplified_walk() {
    use stark::multilinear_air::beta_powers;
    use stark::multilinear_table::weight_slots;
    type EE = FieldElement<E>;
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut ext = || {
        crate::tables::types::fee3([
            FieldElement::from(next()),
            FieldElement::from(next()),
            FieldElement::from(next()),
        ])
    };
    let opts = ProofOptions::default_test_options();
    let pinned = BlockFormat::pinned();
    let mut sets: Vec<(String, crate::VmAirs)> = Vec::new();
    for keccak_rnd in [pinned.keccak_rnd, BlockFormat::DEFAULT.keccak_rnd] {
        let (airs, _) = census_air_set_with(keccak_rnd);
        sets.push((format!("{keccak_rnd:?}"), airs));
    }
    let lfm = crate::lfm::wlfm::whir_lfm_airs(&opts);
    let lean_shape = crate::lfm::b3l_tables::B3lShape {
        rounds: vec![1 << 4],
        heads: vec![1 << 4],
        muxes: vec![1 << 4],
        caps: vec![1 << 4],
        cap_reads: vec![1 << 4],
        ..Default::default()
    };
    let lean = crate::lfm::b3l_tables::B3lAirs::new(&lean_shape, &opts);
    type DynAir<'a> = &'a dyn stark::traits::AIR<
        Field = crate::tables::types::GoldilocksField,
        FieldExtension = E,
        PublicInputs = (),
    >;
    let mut every: Vec<(String, DynAir<'_>)> = Vec::new();
    for (label, airs) in &sets {
        every.extend(
            airs.air_refs()
                .into_iter()
                .map(|air| (format!("{label} {}", air.name()), air)),
        );
    }
    every.extend(
        lfm.air_refs()
            .into_iter()
            .map(|a| (a.name().to_string(), a)),
    );
    every.extend(lean.refs().into_iter().map(|a| (a.name().to_string(), a)));
    let mut checked = 0;
    for (label, air) in &every {
        let layout = crate::multilinear_prove::layout_of(*air, air.trace_layout().0, 4)
            .unwrap_or_else(|e| panic!("{label}: {e:?}"));
        let shape = layout.shape();
        if shape.num_roots() == 0 {
            continue;
        }
        let (weight, _) = weight_slots(layout.kinds().len());
        for _ in 0..3 {
            let betas = beta_powers(&ext(), shape.num_roots());
            let values: Vec<EE> = (0..=weight).map(|_| ext()).collect();
            let walk = &values[weight] * shape.combine(&betas, &values[..weight]);
            let mut scratch = Vec::new();
            for (form, program) in [
                ("program", shape.program(&betas, weight)),
                ("program_lean", shape.program_lean(&betas, weight)),
            ] {
                let program = program.unwrap_or_else(|e| panic!("{label} {form}: {e:?}"));
                assert_eq!(program.eval(&values, &mut scratch), walk, "{label} {form}");
            }
        }
        checked += 1;
    }
    println!("program against walk: {checked} AIRs of {}", every.len());
    assert!(checked >= 40, "{checked} AIRs with constraints");
}

/// ★ Every `Ecall` receiver of the word format's AIR set (one table of every
/// chunked family and of every landed call-table kind) takes its own syscall
/// numbers, read from the AIRs' interactions:
/// a receiver's number words are constants, or linear in a few selector
/// columns (COPY_W's `IS_SET` and `IS_WRITE`), enumerated over no selector
/// and each selector alone; no two receivers share a `(lo32, hi32)` pair.
/// This is what "a kind with no table is sound to leave out" rests on: the
/// CPU's call for a kind left out then has no receiver to take it. Read from
/// the AIRs, so a new receiver cannot be missed by a list kept by hand.
#[test]
fn every_ecall_receiver_of_the_word_set_takes_its_own_numbers() {
    use crate::tables::types::{BusId, FE};
    use std::cell::RefCell;
    use std::collections::{BTreeMap, BTreeSet};
    let (airs, held) = census_air_set();
    let refs = airs.air_refs();
    for table in &held {
        assert!(
            refs.iter().any(|air| air.name() == *table),
            "the word set holds {table}"
        );
    }
    let mut owner: BTreeMap<(u64, u64), String> = BTreeMap::new();
    let mut receivers = 0usize;
    for air in &refs {
        for (k, bi) in air
            .bus_interactions()
            .iter()
            .enumerate()
            .filter(|(_, bi)| bi.bus_id == u64::from(BusId::Ecall) && !bi.is_sender)
        {
            receivers += 1;
            let who = format!("{} receiver {k}", air.name());
            assert!(bi.values.len() >= 4, "{who}: [ts_lo, ts_hi, lo32, hi32]");
            // The columns the two number words read.
            let read = RefCell::new(BTreeSet::new());
            for v in &bi.values[2..4] {
                v.combine_from(|c| {
                    read.borrow_mut().insert(c);
                    FE::zero()
                });
            }
            let selectors: Vec<usize> = read.into_inner().into_iter().collect();
            assert!(
                selectors.len() <= 2,
                "{who}: the numbers read {selectors:?}, not a constant or selectors"
            );
            let mut pairs = BTreeSet::new();
            for on in std::iter::once(None).chain(selectors.iter().copied().map(Some)) {
                let number = |v: &stark::lookup::BusValue| {
                    let out =
                        v.combine_from(|c| if Some(c) == on { FE::one() } else { FE::zero() });
                    assert_eq!(out.len(), 1, "{who}: one element a number word");
                    out[0].canonical()
                };
                pairs.insert((number(&bi.values[2]), number(&bi.values[3])));
            }
            for pair in pairs {
                if let Some(other) = owner.insert(pair, who.clone()) {
                    panic!(
                        "{other} and {who} both take the syscall number {pair:?}: \
                         either could receive the other's calls,"
                    );
                }
            }
        }
    }
    assert!(
        owner.len() >= receivers,
        "every receiver contributes a number,"
    );
    println!(
        "ECALL NUMBERS: {receivers} receivers in {} AIRs, {} distinct numbers",
        refs.len(),
        owner.len()
    );
}

/// ★ The group maximum's edge on the prover's plan: tables that fill a group each, at the
/// production stack and polynomial budget, plan into 1024 groups, which are
/// taken, and into 1025, which are refused with the verifier's error.
#[test]
fn the_plan_takes_the_group_maximum_and_refuses_one_more() {
    let stack = ZfFormat::DEFAULT.whir_stack;
    // Three columns at 2^27 rows: three polynomials, a group to itself.
    let full = (block_whir::BLOCK_GROUP_POLYS, stack.get());
    for groups in [
        block_whir::BLOCK_MAX_GROUPS,
        block_whir::BLOCK_MAX_GROUPS + 1,
    ] {
        let sizes = block_groups(&vec![full; groups], stack, block_whir::BLOCK_GROUP_POLYS)
            .expect("a plan");
        assert_eq!(sizes.len(), groups);
        let planned = block_whir::check_group_count(sizes.len(), block_whir::BLOCK_MAX_GROUPS);
        if groups > block_whir::BLOCK_MAX_GROUPS {
            let Err(crate::Error::InvalidTableCounts(why)) = planned else {
                panic!("the plan took {groups} groups");
            };
            assert_eq!(why, "1025 groups — a block takes at most 1024");
        } else {
            assert!(planned.is_ok(), "the plan refused {groups} groups");
        }
    }
}

/// ★ The group maximum's edge at the verifier: a statement of 1025 groups is refused by the
/// group maximum, before its partition is read; at 1024 the maximum lets the
/// statement through, and the partition check refuses the forged groups.
fn the_verifier_refuses_one_group_over_the_maximum(
    elf: &[u8],
    format: &BlockFormat,
    mut proof: BlockWhirProof,
) {
    assert!(verify(&proof, elf, format));
    for groups in [
        block_whir::BLOCK_MAX_GROUPS,
        block_whir::BLOCK_MAX_GROUPS + 1,
    ] {
        proof.groups = vec![vec![0]; groups];
        let Err(crate::Error::InvalidTableCounts(why)) =
            verify_block_whir(&proof, elf, &ProofOptions::default_test_options(), format)
        else {
            panic!("the verifier did not refuse {groups} groups");
        };
        if groups > block_whir::BLOCK_MAX_GROUPS {
            assert_eq!(why, "1025 groups — a block takes at most 1024");
        } else {
            assert_eq!(why, "table 0 is in two groups");
        }
    }
}

#[test]
fn grouped_whir_proof_refuses_tampering() {
    let elf = asm_elf_bytes("all_instructions_64");
    let format = many_groups();
    let honest = prove(&elf, &format, &options(MaxRowsConfig::small(), 16));
    a_tampered_column_claim_is_refused(&elf, &format, honest.clone());
    a_restated_cpu_table_height_is_refused(&elf, &format, &honest);
    a_tampered_prepared_opening_is_refused(&elf, &format, honest.clone());
}

/// One table's claimed column value moved: its group's opening refuses it.
fn a_tampered_column_claim_is_refused(elf: &[u8], format: &BlockFormat, mut proof: BlockWhirProof) {
    let last = proof.proof.tables.len() - 1;
    proof.proof.tables[last].constraint.reduce.column_values[0] += FieldElement::<E>::one();
    assert!(!verify(&proof, elf, format));
}

/// One table's bus output moved: its GKR no longer lands on its trace.
#[test]
fn a_tampered_bus_output_is_refused() {
    let elf = asm_elf_bytes("sub");
    let format = many_groups();
    let mut proof = prove(&elf, &format, &options(MaxRowsConfig::small(), 16));
    proof.proof.tables[0].bus_output.0 += FieldElement::<E>::one();
    assert!(!verify(&proof, &elf, &format));
}

fn a_tampered_public_output_is_refused(
    elf: &[u8],
    format: &BlockFormat,
    mut proof: BlockWhirProof,
) {
    proof.public_output.push(0xff);
    assert!(!verify(&proof, elf, format));
}

fn a_restated_table_height_is_refused(elf: &[u8], format: &BlockFormat, mut proof: BlockWhirProof) {
    proof.table_num_vars[0] += 1;
    assert!(!verify(&proof, elf, format));
}

/// ⛔ A CPU table's stated height is what its timestamp base and the final PC
/// timestamp are built from: restated (and so absorbed again by the verifier,
/// the statement re-bound), within every bound, a full CPU table halved or the
/// last one doubled, the proof is refused; past the block's 2^21 cap it is
/// refused before anything is built.
fn a_restated_cpu_table_height_is_refused(
    elf: &[u8],
    format: &BlockFormat,
    honest: &BlockWhirProof,
) {
    assert!(verify(honest, elf, format));
    let start = crate::cpu_proof_start(true, &honest.table_counts);
    let cpus = honest.table_counts.cpu;
    assert!(cpus >= 2, "{cpus} CPU tables");
    let last = start + cpus - 1;
    for (what, at, vars) in [
        (
            "a full table halved",
            start,
            honest.table_num_vars[start] - 1,
        ),
        (
            "the last table doubled",
            last,
            honest.table_num_vars[last] + 1,
        ),
        ("a table past the block's cap", start, 22),
    ] {
        let mut restated = honest.clone();
        restated.table_num_vars[at] = vars;
        assert!(!verify(&restated, elf, format), "{what}: accepted");
    }
}

/// A root the layouts do not claim is refused before anything is drawn.
fn an_extra_root_is_refused(elf: &[u8], format: &BlockFormat, mut proof: BlockWhirProof) {
    let root = proof.proof.roots[0];
    proof.proof.roots.push(root);
    assert!(!verify(&proof, elf, format));
}

/// DECODE's columns are settled by a prepared opening: one per prepared table,
/// and a small program's only prepared table is DECODE.
fn the_block_carries_decodes_prepared_opening(
    elf: &[u8],
    format: &BlockFormat,
    proof: &BlockWhirProof,
) {
    assert_eq!(proof.prepared.len(), 1);
    assert!(verify(proof, elf, format));
}

/// ★ DECODE's index is found by NAME, and "exactly one" is the assertion.
///
/// The opening binds the pinned columns to one table's reduced point. A prover
/// who could aim them at a different table's point would be settling them
/// against challenges they were never bound to, so the index is never inferred
/// from a position — and a table set with two DECODEs, or none, is a layout
/// nobody meant to build.
#[test]
fn decode_is_found_by_name_and_only_once() {
    use crate::block_whir::decode_table_index;
    use crate::test_utils::F;

    let opts = stark::proof::options::ProofOptions::default_test_options();
    let decode = crate::test_utils::create_decode_air(&opts);
    let eq = crate::test_utils::create_eq_air(&opts);

    type Air<'a> = &'a dyn stark::traits::AIR<Field = F, FieldExtension = E, PublicInputs = ()>;

    let one: Vec<Air<'_>> = vec![&eq, &decode, &eq];
    assert_eq!(decode_table_index(&one).expect("one DECODE"), 1);

    let none: Vec<Air<'_>> = vec![&eq, &eq];
    assert!(
        decode_table_index(&none).is_err(),
        "a table set with no DECODE was accepted"
    );

    let two: Vec<Air<'_>> = vec![&decode, &eq, &decode];
    assert!(
        decode_table_index(&two).is_err(),
        "a table set with two DECODEs was accepted, so the index it returns is \
         a choice rather than a fact"
    );
}

/// The prepared set is DECODE and every genesis page the cross-epoch rule
/// stacks — a page with thousands of nonzero genesis bytes — and never a zero
/// page or a private one, whose columns cost the guest nothing or are committed.
#[test]
fn the_prepared_set_is_decode_and_the_dense_pages() {
    use crate::tables::page::PageConfig;
    let elf = asm_elf_bytes("sub");
    let counts = prove(&elf, &one_group(), &options(MaxRowsConfig::default(), 16)).table_counts;
    let program = executor::elf::Elf::load(&elf).expect("the ELF loads");
    let configs = vec![
        PageConfig::zero_init(0x1000_0000),
        PageConfig {
            page_base: 0x2000_0000,
            init_values: Some(vec![7u8; 20_000]),
            is_private_input: false,
        },
        PageConfig {
            page_base: 0x3000_0000,
            init_values: Some(vec![7u8; 20_000]),
            is_private_input: true,
        },
    ];
    let opts = ProofOptions::default_test_options();
    let mut airs = crate::VmAirs::new(
        &program,
        &opts,
        false,
        &counts,
        &vec![4; counts.cpu],
        true,
        crate::test_utils::halted_register_commitment(&opts, &program, &[]).preprocessed(),
    );
    airs.with_word_memory_at(&opts, [0; 7], &configs, one_group().page_run_log2)
        .expect("the page tables");
    let prepared =
        block_whir::prepared_tables(&airs, &configs, &one_group()).expect("the prepared set");
    let refs = airs.air_refs();
    let decode = refs
        .iter()
        .position(|air| air.name() == "DECODE")
        .expect("a DECODE");
    let first_page = block_whir::first_page_index(&airs).expect("the page tables");
    assert_eq!(
        refs.len(),
        first_page + airs.pages.len() + {
            // The tables after the pages, in `air_refs` order.
            airs.memw_registers.len() + airs.eqs.len() + airs.bytewises.len() + airs.cpu32s.len()
        }
    );
    let tables: Vec<usize> = prepared.iter().map(|(t, _)| *t).collect();
    assert_eq!(tables, vec![decode, first_page + 1]);
    assert_eq!(
        prepared[1].1,
        crate::tables::page_w::preprocessed_columns(&configs[1])
    );
}

/// A prepared opening altered in one value is refused. The openings sit last on
/// their group's fork, so nothing after them reads the tamper: only the
/// opening's own check can refuse it.
fn a_tampered_prepared_opening_is_refused(
    elf: &[u8],
    format: &BlockFormat,
    mut proof: BlockWhirProof,
) {
    assert!(verify(&proof, elf, format));
    proof.prepared[0].polys[0].final_value += FieldElement::<E>::one();
    assert!(!verify(&proof, elf, format));
}

/// A proof that leaves a prepared opening out is refused: the verifier derives
/// the prepared set from the program, not from the proof.
fn a_missing_prepared_opening_is_refused(
    elf: &[u8],
    format: &BlockFormat,
    mut proof: BlockWhirProof,
) {
    proof.prepared.pop();
    assert!(!verify(&proof, elf, format));
}

/// A prover that commits DECODE's prepared columns for another program (one
/// entry differs) and opens that commitment is refused: the verifier absorbs
/// the root it derived itself, so the transcripts part at the roots block.
#[test]
fn a_prepared_opening_of_another_program_is_refused() {
    let elf = asm_elf_bytes("sub");
    let other = prove_with(
        &elf,
        &one_group(),
        &options(MaxRowsConfig::default(), 16),
        &Deviations {
            other_prepared: true,
            ..Default::default()
        },
    );
    assert!(!verify(&other, &elf, &one_group()));
}

/// The statement as one byte run is the stream `absorb_block` appends: two
/// transcripts fed each way draw the same challenge after a root.
#[test]
fn the_statement_bytes_are_what_absorb_block_appends() {
    use crypto::fiat_shamir::default_transcript::DefaultTranscript;
    use crypto::fiat_shamir::is_transcript::IsTranscript;
    let elf = asm_elf_bytes("all_instructions_64");
    let format = many_groups();
    let proof = prove(&elf, &format, &options(MaxRowsConfig::small(), 16));
    let opts = ProofOptions::default_test_options();
    let frame = block_whir::block_frame(proof.statement(), &elf, &opts, &format).expect("frame");
    let digest = crate::statement::elf_digest(&elf);
    let tag = block_whir::block_statement_tag(&format.zf.base);
    let bytes = block_whir::block_statement_bytes(proof.statement(), &tag, &digest, &frame.config);
    let (a, b) = {
        type T = DefaultTranscript<E, multilinear::whir_hash::WhirTranscriptHash>;
        let mut host = T::new(&[]);
        block_whir::absorb_block(
            &mut host,
            &tag,
            &elf,
            &proof.public_output,
            &proof.table_counts,
            &block_whir::fused_statement_words(proof.word_memory, &proof.call_tables),
            proof.num_private_input_pages,
            &proof.runtime_page_ranges,
            &proof.table_num_vars,
            &frame.config,
            &proof.groups,
            proof.split.as_ref(),
        );
        let mut run = T::new(&[]);
        run.append_bytes(&bytes);
        for t in [&mut host, &mut run] {
            t.append_bytes(&proof.proof.roots[0]);
        }
        let a: FieldElement<E> = host.sample_field_element();
        let b: FieldElement<E> = run.sample_field_element();
        (a, b)
    };
    assert_eq!(a, b);
    assert_eq!(bytes.len() % 8, 0, "the run ends on a felt boundary");
}

// ======== prepared openings on two dense pages (test_dense_pages) ========

/// The prepared tables of `proof`'s statement, in AIR order, as the verifier
/// derives them: `(AIR index, position in the proof's table order)`.
fn prepared_of(elf: &[u8], proof: &BlockWhirProof, format: &BlockFormat) -> Vec<(usize, usize)> {
    let opts = ProofOptions::default_test_options();
    let frame = block_whir::block_frame(proof.statement(), elf, &opts, format).expect("frame");
    let order: Vec<usize> = proof.groups.iter().flatten().map(|&t| t as usize).collect();
    block_whir::prepared_tables(&frame.airs, &frame.page_configs, format)
        .expect("the prepared set")
        .into_iter()
        .map(|(table, _)| {
            let position = order.iter().position(|&t| t == table).expect("in a group");
            (table, position)
        })
        .collect()
}

fn verify_skipping_prepared(proof: &BlockWhirProof, elf: &[u8], format: &BlockFormat) -> bool {
    block_whir::verify_block_whir_with(
        proof,
        elf,
        &ProofOptions::default_test_options(),
        format,
        VerifierChecks {
            prepared_stacks: false,
            ..VerifierChecks::ALL
        },
    )
    .unwrap_or(false)
}

fn dense_block_in(format: &BlockFormat, deviations: &Deviations) -> (Vec<u8>, BlockWhirProof) {
    let elf = asm_elf_bytes("test_dense_pages");
    let proof = prove_with(
        &elf,
        format,
        &options(MaxRowsConfig::default(), 16),
        deviations,
    );
    (elf, proof)
}

fn dense_block(deviations: &Deviations) -> (Vec<u8>, BlockWhirProof) {
    dense_block_in(&one_group(), deviations)
}

/// The group holding AIR table `table` in `proof`'s partition.
fn group_of(proof: &BlockWhirProof, table: usize) -> usize {
    proof
        .groups
        .iter()
        .position(|g| g.contains(&(table as u32)))
        .expect("in a group")
}

/// The fixture is what the negatives below need: DECODE and at least two dense
/// genesis pages prepared, one stack a group that holds any, and an honest
/// proof of it verifies.
#[test]
fn the_dense_fixture_prepares_decode_and_two_pages() {
    let (elf, proof) = dense_block(&Deviations::default());
    let prepared = prepared_of(&elf, &proof, &one_group());
    assert!(prepared.len() >= 3, "DECODE and two pages: {prepared:?}");
    let mut groups: Vec<usize> = prepared.iter().map(|&(t, _)| group_of(&proof, t)).collect();
    groups.dedup();
    assert_eq!(proof.prepared.len(), groups.len(), "one opening a group");
    assert!(verify(&proof, &elf, &one_group()));
}

/// Two groups' prepared openings swapped in the proof: each opens against the
/// other group's derived roots, and is refused. With the openings left
/// unchecked (the mutation) the swap verifies: the openings are what refuse it.
#[test]
fn two_groups_prepared_openings_swapped_are_refused() {
    let format = many_groups();
    let (elf, mut proof) = dense_block_in(&format, &Deviations::default());
    assert!(proof.prepared.len() >= 2, "{} stacks", proof.prepared.len());
    assert!(verify(&proof, &elf, &format));
    proof.prepared.swap(0, 1);
    assert!(!verify(&proof, &elf, &format));
    assert!(verify_skipping_prepared(&proof, &elf, &format));
}

/// A page's block opened at another table's point (a table of its group and its
/// height) — a valid opening of its own stack, of the wrong claim — is refused;
/// the mutation admits it.
#[test]
fn a_page_opened_at_another_tables_point_is_refused() {
    let (elf, honest) = dense_block(&Deviations::default());
    let prepared = prepared_of(&elf, &honest, &one_group());
    let page = prepared[1].0;
    let height = honest.table_num_vars[page];
    let other = honest.groups[group_of(&honest, page)]
        .iter()
        .map(|&t| t as usize)
        .find(|&t| t != page && honest.table_num_vars[t] == height)
        .expect("the page shares its group with a table of its height");
    let (_, wrong) = dense_block(&Deviations {
        prepared_points: vec![(page, other)],
        ..Default::default()
    });
    assert!(!verify(&wrong, &elf, &one_group()));
    assert!(verify_skipping_prepared(&wrong, &elf, &one_group()));
}

/// Stacks committed wrongly — two pages' blocks swapped in their stack, a page's
/// block holding the other page's columns, DECODE's block another program's —
/// each opened consistently: refused at the roots block, since the verifier
/// absorbs the stacks it derives from the program and the partition, so even
/// with the openings unchecked. (The leaf's form, whose mutation trusts the
/// prover's roots, is in `lfm::whir_block_tests`.)
#[test]
fn a_wrongly_committed_prepared_stack_is_refused() {
    use crate::block_whir::StackTamper;
    let format = one_group();
    let (elf, wrong_decode) = dense_block(&Deviations {
        other_prepared: true,
        ..Default::default()
    });
    let assert_refused = |wrong: &BlockWhirProof| {
        assert!(!verify(wrong, &elf, &format));
        assert!(!verify_skipping_prepared(wrong, &elf, &format));
    };
    assert_refused(&wrong_decode);

    // Changing the prepared DECODE root leaves the statement and partition
    // intact. Use that proof's statement to locate both prepared pages.
    let prepared = prepared_of(&elf, &wrong_decode, &format);
    let (a, b) = (prepared[1].0, prepared[2].0);
    assert_eq!(
        group_of(&wrong_decode, a),
        group_of(&wrong_decode, b),
        "both prepared pages must share a stack for the swap case"
    );
    for tamper in [
        StackTamper::ColumnsOf { table: a, from: b },
        StackTamper::Swap(a, b),
    ] {
        let (_, wrong) = dense_block(&Deviations {
            prepared_stack: vec![tamper],
            ..Default::default()
        });
        assert_refused(&wrong);
    }
}

/// With the openings off (`BlockFormat::prepared`, the measurement arm) the
/// block carries none and the host verifier evaluates the columns itself.
#[test]
fn a_block_without_prepared_openings_verifies_on_the_host() {
    let format = BlockFormat {
        prepared: false,
        ..one_group()
    };
    let elf = asm_elf_bytes("test_dense_pages");
    let proof = prove(&elf, &format, &options(MaxRowsConfig::default(), 16));
    assert!(proof.prepared.is_empty());
    assert!(verify(&proof, &elf, &format));
    assert!(
        !verify(&proof, &elf, &one_group()),
        "the formats are not interchangeable"
    );
}

/// The KECCAK_RND count is bounded before the verifier builds an AIR off it,
/// and a table the block does not chunk (HINT) stays one table.
#[test]
fn an_inflated_keccak_rnd_count_is_refused() {
    let mut counts = prove(
        &asm_elf_bytes("sub"),
        &one_group(),
        &options(MaxRowsConfig::default(), 16),
    )
    .table_counts;
    counts.keccak_rnd = block_whir::BLOCK_MAX_KECCAK_RND + 1;
    assert!(block_whir::validate_block_counts(&counts).is_err());
    counts.keccak_rnd = 3;
    assert!(block_whir::validate_block_counts(&counts).is_ok());
    counts.hint = 2;
    assert!(block_whir::validate_block_counts(&counts).is_err());
}

/// COPY, KECCAK and KECCAK_RND in two tables each and ECDAS in three: in
/// proof order (`VmAirs::air_refs`) the five fixed tables, COPY 5–6, KECCAK
/// 7–8, KECCAK_RND 9–10, ECDAS 11–13, CPU 14–15, MEMW_R 16.
fn chunked_counts() -> crate::TableCounts {
    crate::TableCounts {
        cpu: 2,
        lt: 0,
        memw: 0,
        memw_aligned: 0,
        load: 0,
        mul: 0,
        dvrm: 0,
        shift: 0,
        branch: 0,
        memw_register: 1,
        eq: 0,
        bytewise: 0,
        store: 0,
        cpu32: 0,
        keccak: 2,
        keccak_rnd: 2,
        ecsm: 0,
        ecdas: 3,
        hint: 0,
        copy: 2,
        blake3: 0,
        is_wh: 0,
        ecrec: 0,
    }
}

/// The ECDAS count is bounded before the verifier builds an AIR off it, and
/// HINT (a table the block does not chunk) stays one table.
#[test]
fn an_inflated_ecdas_count_is_refused() {
    let mut counts = chunked_counts();
    assert!(block_whir::validate_block_counts(&counts).is_ok());
    counts.ecdas = block_whir::BLOCK_MAX_ECDAS + 1;
    assert!(block_whir::validate_block_counts(&counts).is_err());
    counts.ecdas = block_whir::BLOCK_MAX_ECDAS;
    assert!(block_whir::validate_block_counts(&counts).is_ok());
    counts.hint = 2;
    assert!(block_whir::validate_block_counts(&counts).is_err());
}

/// ★ COPY and KECCAK are chunked in the block: any count up to
/// [`block_whir::BLOCK_MAX_COPY`] / [`block_whir::BLOCK_MAX_KECCAK`] passes,
/// one more is refused before the verifier builds an AIR off it. Every other
/// verifier keeps them to one table ([`crate::TableCounts::validate`]).
///
/// Mutations (laptop): the bound dropped and `KECCAK: MAX + 1` passes; the
/// one-table bound left on KECCAK and `2` is refused.
#[test]
fn copy_and_keccak_counts_are_bounded_by_the_block() {
    type Field = fn(&mut crate::TableCounts) -> &mut usize;
    let tables: [(&str, usize, Field); 2] = [
        ("COPY", block_whir::BLOCK_MAX_COPY, |c| &mut c.copy),
        ("KECCAK", block_whir::BLOCK_MAX_KECCAK, |c| &mut c.keccak),
    ];
    for (name, max, field) in tables {
        let mut single = chunked_counts();
        (single.copy, single.keccak, single.keccak_rnd) = (1, 1, 1);
        single.ecdas = 1;
        assert!(single.validate().is_ok());
        *field(&mut single) = 2;
        assert!(
            single.validate().is_err(),
            "every other verifier keeps {name} to one table"
        );
        for (count, ok) in [(1, true), (2, true), (max, true), (max + 1, false)] {
            let mut counts = chunked_counts();
            *field(&mut counts) = count;
            let checked = block_whir::validate_block_counts(&counts);
            assert_eq!(
                checked.is_ok(),
                ok,
                "{name} count {count}: {checked:?} (the block takes at most {max})"
            );
        }
    }
}

/// ★ A block statement takes one ECREC table a range: 2 and
/// [`block_whir::BLOCK_MAX_ECREC`] (the most ranges, and leaves, a cluster
/// cuts a run into) pass, one more is refused by name before the verifier
/// builds an AIR off it. Every other verifier keeps ECREC to one table
/// ([`crate::TableCounts::validate`]), and a block keeps the retired ECSM,
/// HINT, BLAKE3 and IS_WH counts to one table each here (the word format
/// refuses any of them but 0 later, `block_whir::chip_tables`).
///
/// Mutations: the ECREC bound dropped and `MAX + 1` passes; ECREC left out of
/// the block's clamp and `2` is refused; ECSM, HINT, BLAKE3 or IS_WH clamped
/// like ECREC and its `2` passes.
#[test]
fn a_block_takes_one_ecrec_table_a_range_and_one_table_of_each_retired_chip() {
    assert_eq!(
        block_whir::BLOCK_MAX_ECREC,
        crate::lfm::cluster_levels::MAX_CLUSTER_LEAVES
    );
    assert_eq!(block_whir::BLOCK_MAX_ECREC, 8);
    let mut single = chunked_counts();
    (single.copy, single.keccak, single.keccak_rnd) = (1, 1, 1);
    single.ecdas = 1;
    single.ecrec = 1;
    assert!(single.validate().is_ok());
    single.ecrec = 2;
    assert!(
        single.validate().is_err(),
        "every other verifier keeps ECREC to one table"
    );
    let max = block_whir::BLOCK_MAX_ECREC;
    for (count, ok) in [
        (0, true),
        (1, true),
        (2, true),
        (max, true),
        (max + 1, false),
    ] {
        let mut counts = chunked_counts();
        counts.ecrec = count;
        let checked = block_whir::validate_block_counts(&counts);
        assert_eq!(
            checked.is_ok(),
            ok,
            "ECREC count {count}: {checked:?} (the block takes at most {max})"
        );
    }
    let mut counts = chunked_counts();
    counts.ecrec = max + 1;
    let refused = format!("{:?}", block_whir::validate_block_counts(&counts));
    assert!(
        refused.contains(&format!("ecrec count is {}", max + 1)),
        "refused by name, got {refused}"
    );
    type Field = fn(&mut crate::TableCounts) -> &mut usize;
    let one_table: [(&str, Field); 4] = [
        ("ecsm", |c| &mut c.ecsm),
        ("hint", |c| &mut c.hint),
        ("blake3", |c| &mut c.blake3),
        ("is_wh", |c| &mut c.is_wh),
    ];
    for (name, field) in one_table {
        let mut counts = chunked_counts();
        counts.ecrec = 2;
        *field(&mut counts) = 1;
        assert!(
            block_whir::validate_block_counts(&counts).is_ok(),
            "{name}: one table"
        );
        *field(&mut counts) = 2;
        let refused = format!("{:?}", block_whir::validate_block_counts(&counts));
        assert!(
            refused.contains(&format!("{name} count is 2")),
            "{name}: a block keeps it to one table, got {refused}"
        );
    }
}

/// ★ With two ECREC tables the statement's order keeps its other tables in
/// place: ECREC_W[0] and ECREC_W[1] right after ECDAS's range, then the CPU
/// tables where [`crate::cpu_proof_start`] (the verifier's reader of the CPU
/// heights) puts them; the chunked tables' ranges are unchanged.
#[test]
fn the_tables_after_two_ecrec_tables_keep_their_places() {
    use executor::elf::Elf;
    let elf = asm_elf_bytes("poc_rodata_commit");
    let program = Elf::load(&elf).expect("load the ELF");
    let mut counts = chunked_counts();
    counts.ecrec = 2;
    block_whir::validate_block_counts(&counts).expect("a block takes two ECREC tables");
    let airs = crate::VmAirs::new(
        &program,
        &ProofOptions::default_test_options(),
        false,
        &counts,
        &vec![4; counts.cpu],
        true,
        crate::test_utils::halted_register_commitment(
            &ProofOptions::default_test_options(),
            &program,
            &[],
        )
        .preprocessed(),
    );
    let names: Vec<String> = airs
        .air_refs()
        .iter()
        .map(|a| a.name().to_string())
        .collect();
    let ecdas = block_whir::chunked_table_ranges(&counts)
        .into_iter()
        .find(|(name, ..)| *name == "ECDAS")
        .expect("ECDAS's range")
        .1;
    assert!(names[ecdas.end - 1].starts_with("ECDAS"), "{names:?}");
    assert_eq!(names[ecdas.end], "ECREC_W[0]");
    assert_eq!(names[ecdas.end + 1], "ECREC_W[1]");
    assert_eq!(
        names.iter().filter(|n| n.starts_with("ECREC")).count(),
        2,
        "{names:?}"
    );
    let cpu = crate::cpu_proof_start(true, &counts);
    assert_eq!(cpu, ecdas.end + 2);
    for k in 0..counts.cpu {
        assert_eq!(names[cpu + k], format!("CPU[{k}]"), "{names:?}");
    }
    assert!(!names[cpu + counts.cpu].starts_with("CPU"));
}

/// ★ End to end: a proof restated with one ECREC table past the block's
/// bound is refused at the frame by that bound's error, before any AIR is
/// built: the page AIRs the frame builds (counted where `VmAirs` builds
/// them) do not move on the refusal, and do on the honest verification.
///
/// Mutation: the ECREC bound dropped and the error is no longer the bound's.
#[test]
fn an_ecrec_count_past_the_block_bound_is_refused_at_the_frame() {
    let elf = asm_elf_bytes("sub");
    let format = many_groups();
    let mut proof = prove(&elf, &format, &options(MaxRowsConfig::default(), 16));
    let built = || crate::PAGE_AIRS_BUILT.with(std::cell::Cell::get);
    let before = built();
    assert!(verify(&proof, &elf, &format));
    assert!(
        built() > before,
        "the honest verification builds its page AIRs"
    );
    proof.table_counts.ecrec = block_whir::BLOCK_MAX_ECREC + 1;
    let before = built();
    let refused =
        block_whir::verify_block_whir(&proof, &elf, &ProofOptions::default_test_options(), &format);
    assert_eq!(built(), before, "an AIR was built before the refusal");
    let msg = format!("{refused:?}");
    assert!(
        msg.contains(&format!(
            "ecrec count is {} — a block takes at most {}",
            block_whir::BLOCK_MAX_ECREC + 1,
            block_whir::BLOCK_MAX_ECREC
        )),
        "the frame must refuse it with the bound's error, got {msg}"
    );
}

/// ★ End to end: a proof restated with a runtime range one page past
/// [`block_whir::BLOCK_MAX_RUNTIME_PAGES`], and a stated table for each of its
/// pages, is refused at the frame by the runtime page cap's error, before the
/// verifier builds any page table's `OFFSET` (counted where
/// [`offset_column_of`](crate::tables::page_w::offset_column_of) builds it)
/// or any page AIR; the honest verification builds both.
///
/// Mutation: the cap dropped from `block_frame`; the error is no longer the
/// cap's.
#[test]
fn a_proof_past_the_runtime_page_cap_is_refused_before_any_offset_column() {
    let elf = asm_elf_bytes("sub");
    let format = many_groups();
    let mut proof = prove(&elf, &format, &options(MaxRowsConfig::default(), 16));
    let offsets = || crate::tables::page_w::OFFSET_COLUMNS_BUILT.with(std::cell::Cell::get);
    let airs = || crate::PAGE_AIRS_BUILT.with(std::cell::Cell::get);
    let (o, a) = (offsets(), airs());
    assert!(verify(&proof, &elf, &format));
    assert!(
        offsets() > o,
        "the honest verification builds its OFFSET columns"
    );
    assert!(airs() > a, "the honest verification builds its page AIRs");

    let cap = block_whir::BLOCK_MAX_RUNTIME_PAGES;
    let listed: u64 = proof.runtime_page_ranges.iter().map(|r| r.count).sum();
    proof.runtime_page_ranges.push(crate::RuntimePageRange {
        base: 1 << 40,
        count: cap + 1,
    });
    // A stated table (and, one argument a table, a table argument) for each
    // added page: the page list is within what the statement's tables hold,
    // so the cap is what refuses it.
    let added = cap as usize + 1;
    proof.table_num_vars.extend(std::iter::repeat_n(15, added));
    let argument = proof.proof.tables[0].clone();
    proof
        .proof
        .tables
        .extend(std::iter::repeat_n(argument, added));
    let (o, a) = (offsets(), airs());
    let refused =
        block_whir::verify_block_whir(&proof, &elf, &ProofOptions::default_test_options(), &format);
    assert_eq!(
        offsets(),
        o,
        "an OFFSET column was built before the refusal"
    );
    assert_eq!(airs(), a, "a page AIR was built before the refusal");
    assert!(
        matches!(
            &refused,
            Err(crate::Error::RuntimePagesPastCap { pages, cap: c })
                if *pages == listed + cap + 1 && *c == cap
        ),
        "the frame must refuse it with the cap's error, got {refused:?}"
    );
}

/// ★ The frame refuses a statement past
/// [`block_whir::BLOCK_MAX_RUNTIME_PAGES`] before it lists one runtime page
/// from the ranges: the pages listed (counted where
/// [`Traces::page_configs_from_elf_and_runtime`](crate::tables::trace_builder::Traces::page_configs_from_elf_and_runtime)
/// lists a range) do not move on the refusal. At the cap exactly the rule
/// passes and the frame lists every page of the ranges (whatever it then
/// makes of the statement). Both statements state a table for each added
/// page, so the page list's own bound (the pages its tables hold) lets the
/// range be listed.
///
/// Mutation: the cap checked after the page list, as it was; the refused
/// statement lists its pages first.
#[test]
fn a_statement_past_the_runtime_page_cap_is_refused_before_its_pages_are_listed() {
    let elf = asm_elf_bytes("sub");
    let format = many_groups();
    let opts = ProofOptions::default_test_options();
    let proof = prove(&elf, &format, &options(MaxRowsConfig::default(), 16));
    let listed = || crate::tables::trace_builder::RUNTIME_PAGES_LISTED.with(std::cell::Cell::get);
    let cap = block_whir::BLOCK_MAX_RUNTIME_PAGES;
    let own: u64 = proof.runtime_page_ranges.iter().map(|r| r.count).sum();
    // The statement with a range that brings its runtime pages to `total`,
    // framed: the pages listed meanwhile, and the refusal.
    let framed = |total: u64| {
        let mut p = proof.clone();
        let count = total - own;
        p.runtime_page_ranges.push(crate::RuntimePageRange {
            base: 1 << 40,
            count,
        });
        p.table_num_vars
            .extend(std::iter::repeat_n(15, count as usize));
        let before = listed();
        let refused = block_whir::block_frame(p.statement(), &elf, &opts, &format).err();
        (listed() - before, refused)
    };

    let (pages, refused) = framed(cap);
    assert_eq!(pages, cap, "at the cap the ranges are listed");
    assert!(
        !matches!(&refused, Some(crate::Error::RuntimePagesPastCap { .. })),
        "at the cap the rule passes, got {refused:?}"
    );

    let (pages, refused) = framed(cap + 1);
    assert_eq!(pages, 0, "a runtime page was listed before the refusal");
    assert!(
        matches!(
            &refused,
            Some(crate::Error::RuntimePagesPastCap { pages, cap: c })
                if *pages == cap + 1 && *c == cap
        ),
        "the frame must refuse it with the cap's error, got {refused:?}"
    );
}

/// ★ Under local lookups the heights past the run's tables state LOCAL_BYTES
/// tables, and a group holds at most one: a statement with more of them than
/// groups is refused by name before any of their AIRs is built (counted
/// where [`VmAirs::with_local_bytes`](crate::VmAirs::with_local_bytes) builds
/// them). With as many as groups the count passes and the AIRs are built
/// (the frame then refuses the statement for their places, which is not this
/// rule's to check).
///
/// Mutation: the count checked after the AIRs, as it was; the refused
/// statement builds its LOCAL_BYTES AIRs first.
#[test]
fn a_statement_with_more_local_tables_than_groups_is_refused_before_their_airs() {
    let elf = asm_elf_bytes("sub");
    let plain = many_groups();
    let opts = ProofOptions::default_test_options();
    let proof = prove(&elf, &plain, &options(MaxRowsConfig::default(), 16));
    // The same statement read under the local form: its tables are the run's,
    // and every height added past them states a LOCAL_BYTES table.
    let local = BlockFormat {
        keccak_rnd: crate::tables::keccak_rnd::KeccakRndForm::LeanLocal,
        ..plain
    };
    assert!(local.local_lookups());
    let groups = proof.groups.len();
    let built = || crate::LOCAL_BYTES_AIRS_BUILT.with(std::cell::Cell::get);
    let framed = |locals: usize| {
        let mut p = proof.clone();
        p.table_num_vars.extend(std::iter::repeat_n(
            crate::tables::local_bytes::LOG_ROWS as u8,
            locals,
        ));
        let before = built();
        let refused = block_whir::block_frame(p.statement(), &elf, &opts, &local)
            .err()
            .map(|e| format!("{e:?}"));
        (built() - before, refused)
    };
    let name = |locals: usize| {
        format!("the statement states {locals} LOCAL_BYTES tables and {groups} groups")
    };

    let (airs, refused) = framed(groups);
    assert_eq!(airs, groups, "as many as groups: the AIRs are built");
    let refused = refused.expect("their places are refused");
    assert!(!refused.contains("LOCAL_BYTES tables and"), "{refused}");

    for locals in [groups + 1, 1 << 15] {
        let (airs, refused) = framed(locals);
        assert_eq!(
            airs, 0,
            "{locals}: a LOCAL_BYTES AIR was built before the refusal"
        );
        let refused = refused.expect("refused");
        assert!(refused.contains(&name(locals)), "{locals}: {refused}");
    }
}

/// ★ The bound above is the statement's group count, so that count is held
/// to the block's groups first: a statement that pads its groups past
/// [`BlockFormat::max_groups`] to state as many LOCAL_BYTES tables is
/// refused by the group cap before any of their AIRs is built.
///
/// Mutation: the group cap checked after the AIRs, as it was; the padded
/// statement builds its LOCAL_BYTES AIRs first.
#[test]
fn a_statement_with_more_groups_than_a_block_takes_is_refused_before_local_airs() {
    let elf = asm_elf_bytes("sub");
    let plain = many_groups();
    let opts = ProofOptions::default_test_options();
    let proof = prove(&elf, &plain, &options(MaxRowsConfig::default(), 16));
    let local = BlockFormat {
        keccak_rnd: crate::tables::keccak_rnd::KeccakRndForm::LeanLocal,
        ..plain
    };
    assert!(local.local_lookups());
    let padded = local.max_groups + 1;
    let mut p = proof.clone();
    p.groups.resize(padded, vec![0]);
    p.table_num_vars.extend(std::iter::repeat_n(
        crate::tables::local_bytes::LOG_ROWS as u8,
        padded,
    ));
    let built = || crate::LOCAL_BYTES_AIRS_BUILT.with(std::cell::Cell::get);
    let before = built();
    let refused = block_whir::block_frame(p.statement(), &elf, &opts, &local)
        .err()
        .map(|e| format!("{e:?}"))
        .expect("refused");
    assert_eq!(
        built() - before,
        0,
        "a LOCAL_BYTES AIR was built before the refusal"
    );
    let name = format!(
        "{padded} groups — a block takes at most {}",
        local.max_groups
    );
    assert!(refused.contains(&name), "{refused}");
}

/// What makes a block's ECREC tables, however many, prove what one table
/// proves: the rows of several accepted ECREC (or ECREC_W) tables, put into
/// one table and padded with zero rows, are an accepted one-table witness
/// with the same bus terms. That holds while
///
/// 1. every constraint reads its own row only (each is evaluated here on a
///    one-row frame, where a read of another row panics), and an all-zero
///    row satisfies every one;
/// 2. every bus message is weighted by a sum of columns with no constant
///    term (so zero on a zero row) that the row's own constraints hold to 0
///    or 1: one column held to a bit, or `OK − Z0`, `OK − Z0 − INF`,
///    `OK + NQR` over the row's flags;
/// 3. so a table split into two, each padded with zero rows, puts the same
///    multiset of terms on the buses as the one table.
///
/// [`block_whir::BLOCK_MAX_ECREC`] rests on these; a change that breaks one
/// fails here, beside the bound.
mod ecrec_table_bound_premises {
    use std::collections::{BTreeMap, BTreeSet};

    use crate::tables::ecrec::{self, EcrecConstraints, EcrecOperation, cols};
    use crate::tables::ecrec_w::{self, EcrecWordConstraints};
    use crate::tables::types::{FE, GoldilocksExtension, GoldilocksField};
    use ecsm::compute_ecrec_witness;
    use math::field::element::FieldElement;
    use stark::constraints::builder::{ConstraintSet, ProverEvalFolder};
    use stark::frame::Frame;
    use stark::lookup::{BusInteraction, Multiplicity};
    use stark::table::TableView;
    use stark::traits::TransitionEvaluationContext;

    /// Every constraint's value on `main` as the only row of the frame.
    fn eval<C: ConstraintSet<GoldilocksField, GoldilocksExtension>>(
        cs: &C,
        main: Vec<FE>,
    ) -> Vec<FE> {
        let n = cs.meta().len();
        let frame = Frame::<GoldilocksField, GoldilocksExtension>::new(vec![TableView::new(
            vec![main],
            vec![vec![]],
        )]);
        let no_e: Vec<FieldElement<GoldilocksExtension>> = vec![];
        let offset_e = FieldElement::<GoldilocksExtension>::zero();
        let ctx =
            TransitionEvaluationContext::new_prover(frame.as_row_frame(), &no_e, &no_e, &offset_e);
        let mut base = vec![FE::zero(); n];
        let mut ext = vec![FieldElement::<GoldilocksExtension>::zero(); n];
        let mut folder = ProverEvalFolder::new(&ctx, &mut base, &mut ext);
        cs.eval(&mut folder);
        assert!(ext.iter().all(|e| *e == FieldElement::zero()));
        base
    }

    fn holds<C: ConstraintSet<GoldilocksField, GoldilocksExtension>>(
        cs: &C,
        main: Vec<FE>,
    ) -> bool {
        eval(cs, main).iter().all(|v| *v == FE::zero())
    }

    fn hex32(s: &str) -> [u8; 32] {
        let mut out = [0u8; 32];
        for (i, b) in out.iter_mut().enumerate() {
            *b = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap();
        }
        out
    }

    fn call(timestamp: u64, r: &str, s: &str, z: &str, parity: u8) -> EcrecOperation {
        let mut sig = [0u8; 64];
        sig[..32].copy_from_slice(&hex32(r));
        sig[32..].copy_from_slice(&hex32(s));
        EcrecOperation {
            timestamp,
            addr_out: 0x1000,
            addr_sig: 0x2000,
            addr_msg: 0x3000,
            witness: compute_ecrec_witness(&sig, &hex32(z), parity),
            pending: None,
            words: false,
        }
    }

    /// Three calls: two recover a key, the third bails (r = 0).
    fn calls() -> Vec<EcrecOperation> {
        vec![
            call(
                444,
                "3284bae4a1b693dfbe8ac67400e4891f3b53681c5159a315561051f3d2c57139",
                "97d4b2f2f728a54ed562a12237f6b11d32d626e7fcc24c3470b0729e095bd057",
                "c0ffee0011223344556677889900aabbccddeeff00112233445566778899aabb",
                0,
            ),
            call(
                448,
                "7962d45b38e8bcf82fa8efa8432a01f20c9a53e24c7d3f11df197cb8e70926da",
                "ecec6811812f04794c1f92be72948f95a6cda7874445a39db40aab31c835f2cd",
                "0000000000000000000000000000000000000000000000000000000000000042",
                1,
            ),
            call(
                452,
                "0000000000000000000000000000000000000000000000000000000000000000",
                "ecec6811812f04794c1f92be72948f95a6cda7874445a39db40aab31c835f2cd",
                "0000000000000000000000000000000000000000000000000000000000000042",
                1,
            ),
        ]
    }

    fn rows_of(calls: &[EcrecOperation]) -> Vec<Vec<FE>> {
        let trace = ecrec::generate_ecrec_trace(calls);
        (0..trace.num_rows())
            .map(|row| {
                (0..cols::NUM_COLUMNS)
                    .map(|c| *trace.main_table.get(row, c))
                    .collect()
            })
            .collect()
    }

    /// The multiset of a table's bus terms with a nonzero weight: (bus,
    /// sender, values, weight) and how many times each occurs.
    type Terms = BTreeMap<(u64, bool, Vec<u64>, u64), usize>;

    fn terms(interactions: &[BusInteraction], rows: &[Vec<FE>]) -> Terms {
        let mut out = Terms::new();
        for row in rows {
            let get = |c: usize| row[c];
            for bi in interactions {
                assert!(
                    no_constant(&bi.multiplicity),
                    "a weight with a constant term: {:?}",
                    bi.multiplicity
                );
                let m = bi.multiplicity.evaluate_with(get).canonical();
                if m == 0 {
                    continue;
                }
                let values: Vec<u64> = bi
                    .values
                    .iter()
                    .flat_map(|v| v.combine_from(get))
                    .map(|f| f.canonical())
                    .collect();
                *out.entry((bi.bus_id, bi.is_sender, values, m)).or_default() += 1;
            }
        }
        out
    }

    /// Whether a weight is a sum of columns alone, so zero on a zero row.
    fn no_constant(m: &Multiplicity) -> bool {
        match m {
            Multiplicity::Column(_)
            | Multiplicity::Sum(..)
            | Multiplicity::Diff(..)
            | Multiplicity::Sum3(..) => true,
            Multiplicity::One | Multiplicity::Negated(_) => false,
            Multiplicity::Linear(terms) => terms
                .iter()
                .all(|t| !matches!(t, stark::lookup::LinearTerm::Constant(_))),
        }
    }

    /// ★ An all-zero row satisfies every ECREC and every ECREC_W constraint,
    /// each evaluated on a one-row frame.
    ///
    /// Mutation: a constraint with a constant term (or one reading the next
    /// row) fails it.
    #[test]
    fn an_all_zero_row_satisfies_every_ecrec_and_ecrec_w_constraint() {
        let zero = eval(&EcrecConstraints, vec![FE::zero(); cols::NUM_COLUMNS]);
        assert_eq!(zero.len(), ecrec::NUM_CONSTRAINTS);
        assert!(zero.iter().all(|v| *v == FE::zero()), "ECREC zero row");
        let zero_w = eval(
            &EcrecWordConstraints,
            vec![FE::zero(); ecrec_w::cols::NUM_COLUMNS],
        );
        assert_eq!(zero_w.len(), ecrec_w::NUM_CONSTRAINTS);
        assert!(zero_w.iter().all(|v| *v == FE::zero()), "ECREC_W zero row");
        println!(
            "ECREC ZERO ROW: ECREC {} constraints, ECREC_W {} constraints, all zero",
            zero.len(),
            zero_w.len()
        );
    }

    /// The flags the composite weights read, and the row's own constraints
    /// over them alone (index in ECREC and ECREC_W, the rule): a row whose
    /// flags satisfy these holds each composite weight to 0 or 1.
    const FLAGS: [usize; 5] = [cols::MU, cols::OK, cols::Z0, cols::INF, cols::NQR];
    const FLAG_GATES: [(usize, &str); 9] = [
        (0, "IS_BIT(MU)"),
        (1, "IS_BIT(OK)"),
        (3, "OK·(1 − MU)"),
        (981, "Z0·(1 − OK)"),
        (1110, "IS_BIT(NQR)"),
        (1151, "IS_BIT(INF)"),
        (1152, "INF·(1 − OK + Z0)"),
        (1153, "NQR·(1 − MU + OK)"),
        (1154, "IS_BIT(Z0)"),
    ];

    /// A gate's rule over the flags `[MU, OK, Z0, INF, NQR]`.
    fn gate_rule(index: usize, f: &[FE; 5]) -> FE {
        let [mu, ok, z0, inf, nqr] = *f;
        let one = FE::one();
        let bit = |x: FE| x * (one - x);
        match index {
            0 => bit(mu),
            1 => bit(ok),
            3 => ok * (one - mu),
            981 => z0 * (one - ok),
            1110 => bit(nqr),
            1151 => bit(inf),
            1152 => inf * (one - ok + z0),
            1153 => nqr * (one - mu + ok),
            1154 => bit(z0),
            _ => unreachable!("not a flag gate: {index}"),
        }
    }

    /// ★ Every ECREC and ECREC_W bus message is weighted by `MU`, `OK` or a
    /// scalar bit, each held to a bit (2 in it alone, on an otherwise zero
    /// row, breaks a constraint of each table), or by `OK − Z0`,
    /// `OK − Z0 − INF` or `OK + NQR`: over every assignment of the five flags
    /// in {0, 1, 2, −1}, a row whose flag constraints all hold gives each of
    /// those 0 or 1. The flag constraints are read from the tables'
    /// constraint bodies (each equals its rule on every assignment, over a
    /// zero row and over an honest computed row alike), and every honest
    /// flag pattern satisfies them.
    ///
    /// Mutation: `IS_BIT(Z0)` emitted as zero fails it (`Z0 = 2` under
    /// `OK = 1` sends the first chain at −1); one message's weight made a
    /// constant (`Multiplicity::One`) fails it.
    #[test]
    fn every_ecrec_bus_weight_is_zero_or_one_by_the_rows_own_constraints() {
        let allowed: BTreeSet<usize> = [cols::MU, cols::OK]
            .into_iter()
            .chain(cols::U1..cols::U1 + 256)
            .chain(cols::U2..cols::U2 + 256)
            .collect();
        let finish = Multiplicity::Linear(vec![
            stark::lookup::LinearTerm::Column {
                coefficient: 1,
                column: cols::OK,
            },
            stark::lookup::LinearTerm::Column {
                coefficient: -1,
                column: cols::Z0,
            },
            stark::lookup::LinearTerm::Column {
                coefficient: -1,
                column: cols::INF,
            },
        ]);
        let composite = [
            Multiplicity::Diff(cols::OK, cols::Z0),
            finish,
            Multiplicity::Sum(cols::OK, cols::NQR),
        ];
        let mut used = BTreeSet::new();
        let mut used_composite = BTreeSet::new();
        for (name, list) in [
            ("ECREC", ecrec::bus_interactions()),
            ("ECREC_W", ecrec_w::bus_interactions()),
        ] {
            for bi in &list {
                match bi.multiplicity {
                    Multiplicity::Column(c) if allowed.contains(&c) => {
                        used.insert(c);
                    }
                    ref m => match composite.iter().position(|w| w == m) {
                        Some(k) => {
                            used_composite.insert(k);
                        }
                        None => panic!("{name}: weight {m:?} on bus {}", bi.bus_id),
                    },
                }
            }
            println!(
                "ECREC WEIGHTS: {name} {} messages, every weight a listed form",
                list.len()
            );
        }
        assert_eq!(
            used_composite.len(),
            composite.len(),
            "each composite weight is used"
        );
        for &c in &used {
            let mut row = vec![FE::zero(); cols::NUM_COLUMNS];
            row[c] = FE::from(2u64);
            assert!(
                !holds(&EcrecConstraints, row),
                "ECREC column {c} not held to a bit"
            );
            let mut row = vec![FE::zero(); ecrec_w::cols::NUM_COLUMNS];
            row[c] = FE::from(2u64);
            assert!(
                !holds(&EcrecWordConstraints, row),
                "ECREC_W column {c} not held to a bit"
            );
        }
        // Every assignment of the five flags in {0, 1, 2, −1}, on a zero row
        // and on an honest computed row, in ECREC and in ECREC_W.
        let values = [FE::zero(), FE::one(), FE::from(2u64), -FE::one()];
        let computed = rows_of(&calls())[0].clone();
        assert!(computed[cols::OK] == FE::one(), "an honest computed row");
        let mut admitted = 0usize;
        let mut not_their_rule: BTreeSet<(usize, &str)> = BTreeSet::new();
        for code in 0..values.len().pow(5) {
            let f: [FE; 5] = std::array::from_fn(|k| values[(code >> (2 * k)) & 3]);
            let mut gate_values: Option<Vec<FE>> = None;
            for (words, background) in [
                (false, vec![FE::zero(); cols::NUM_COLUMNS]),
                (false, computed.clone()),
                (true, vec![FE::zero(); ecrec_w::cols::NUM_COLUMNS]),
            ] {
                let mut row = background;
                for (k, &c) in FLAGS.iter().enumerate() {
                    row[c] = f[k];
                }
                let all = if words {
                    eval(&EcrecWordConstraints, row)
                } else {
                    eval(&EcrecConstraints, row)
                };
                let gates: Vec<FE> = FLAG_GATES.iter().map(|&(i, _)| all[i]).collect();
                match &gate_values {
                    None => gate_values = Some(gates),
                    Some(first) => {
                        assert_eq!(first, &gates, "the flag gates read the flags alone ({f:?})")
                    }
                }
            }
            let gates = gate_values.expect("evaluated");
            if gates.iter().all(|v| *v == FE::zero()) {
                admitted += 1;
                let get = |c: usize| match FLAGS.iter().position(|&x| x == c) {
                    Some(k) => f[k],
                    None => panic!("a composite weight reads column {c}, not a flag"),
                };
                for w in &composite {
                    let v = w.evaluate_with(get);
                    assert!(
                        v == FE::zero() || v == FE::one(),
                        "weight {w:?} is {} on flags [MU, OK, Z0, INF, NQR] = {:?} \
                         that satisfy every flag gate",
                        v.canonical(),
                        f.iter().map(|x| x.canonical()).collect::<Vec<_>>()
                    );
                }
            }
            for (k, &(i, rule)) in FLAG_GATES.iter().enumerate() {
                if gates[k] != gate_rule(i, &f) {
                    not_their_rule.insert((i, rule));
                }
            }
        }
        // After every weight is checked: a gate that is not its rule.
        assert!(
            not_their_rule.is_empty(),
            "constraints that are not their rule: {not_their_rule:?}"
        );
        // The honest flag patterns: padding, bailed, computed, zero hash,
        // point at infinity, no square root.
        let honest: [[u64; 5]; 6] = [
            [0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0],
            [1, 1, 0, 0, 0],
            [1, 1, 1, 0, 0],
            [1, 1, 0, 1, 0],
            [1, 0, 0, 0, 1],
        ];
        for p in honest {
            let f: [FE; 5] = std::array::from_fn(|k| FE::from(p[k]));
            for &(i, rule) in &FLAG_GATES {
                assert_eq!(gate_rule(i, &f), FE::zero(), "{p:?} satisfies {rule}");
            }
        }
        println!(
            "ECREC WEIGHTS: {} weight columns, each held to a bit; {} composite weights, \
             0 or 1 on each of the {admitted} of 1024 flag assignments the {} flag gates admit",
            used.len(),
            composite.len(),
            FLAG_GATES.len()
        );
        assert_eq!(
            admitted,
            honest.len(),
            "the gates admit the honest patterns only"
        );
    }

    /// ★ Three calls (two recovered, one bailed) as one table, and as two
    /// tables (one call, then two) each padded with zero rows: every row of
    /// both satisfies the constraints, and the two tables put on the buses
    /// exactly the one table's terms, under ECREC and under ECREC_W.
    ///
    /// Mutation: a weight that is not zero on a zero row (a constant) gives
    /// the padding rows terms of their own and fails it.
    #[test]
    fn ecrec_rows_split_into_two_padded_tables_carry_the_same_bus_terms() {
        let one = rows_of(&calls());
        assert!(one.len() >= 4, "three calls pad to four rows");
        assert!(one.iter().all(|row| holds(&EcrecConstraints, row.clone())));
        let zero = vec![FE::zero(); cols::NUM_COLUMNS];
        // Call 0 alone in table A (padded to 2 rows); calls 1 and 2 in
        // table B (padded to 4 rows).
        let a = vec![one[0].clone(), zero.clone()];
        let b = vec![one[1].clone(), one[2].clone(), zero.clone(), zero.clone()];
        for row in a.iter().chain(&b) {
            assert!(holds(&EcrecConstraints, row.clone()));
        }
        for (words, list) in [
            (false, ecrec::bus_interactions()),
            (true, ecrec_w::bus_interactions()),
        ] {
            let name = if words { "ECREC_W" } else { "ECREC" };
            // ECREC_W's rows: ECREC's, then STATUS = MU − OK + NQR + 2·INF.
            let widen = |rows: &[Vec<FE>]| -> Vec<Vec<FE>> {
                rows.iter()
                    .map(|row| {
                        let mut wide = row.clone();
                        if words {
                            wide.push(
                                row[cols::MU] - row[cols::OK]
                                    + row[cols::NQR]
                                    + row[cols::INF] * FE::from(2u64),
                            );
                        }
                        wide
                    })
                    .collect()
            };
            let (one, a, b) = (widen(&one), widen(&a), widen(&b));
            if words {
                for row in one.iter().chain(&a).chain(&b) {
                    assert!(holds(&EcrecWordConstraints, row.clone()));
                }
            }
            let whole = terms(&list, &one);
            let mut split = terms(&list, &a);
            for (key, n) in terms(&list, &b) {
                *split.entry(key).or_default() += n;
            }
            assert_eq!(whole, split, "{name}: the split tables' bus terms");
            let count: usize = whole.values().sum();
            println!(
                "ECREC SPLIT: {name} one table and two padded tables carry the same {count} bus terms"
            );
        }
    }
}

/// ★ The statement's heights are capped for the chunked tables, and only
/// theirs: a COPY table over [`block_whir::BLOCK_COPY_MAX_VARS`], a KECCAK
/// table over [`block_whir::BLOCK_KECCAK_MAX_VARS`], a KECCAK_RND table over
/// [`block_whir::BLOCK_KECCAK_RND_MAX_VARS`] and an ECDAS table over
/// [`block_whir::BLOCK_ECDAS_MAX_VARS`] are refused; every other table far over
/// every cap passes. The controls next to the ranges (HALT before COPY, CPU[0]
/// after ECDAS) are what an off-by-one in the ranges would cap instead; each
/// table at its own cap passing pins which cap each range carries.
#[test]
fn the_block_caps_the_chunked_tables_heights() {
    let counts = chunked_counts();
    let n = counts.total().expect("fits") + crate::FIXED_TABLE_COUNT;
    assert_eq!(n, 17);
    let check = |vars: &[u8]| block_whir::check_chunked_heights(&counts, vars);
    let honest = vec![10u8; n];
    assert!(check(&honest).is_ok());
    let copy_cap = block_whir::BLOCK_COPY_MAX_VARS as u8;
    let (keccak_cap, keccak_rnd_cap, ecdas_cap) = (
        block_whir::BLOCK_KECCAK_MAX_VARS as u8,
        block_whir::BLOCK_KECCAK_RND_MAX_VARS as u8,
        block_whir::BLOCK_ECDAS_MAX_VARS as u8,
    );
    let mut at_caps = honest.clone();
    at_caps[5..7].fill(copy_cap);
    at_caps[7..9].fill(keccak_cap);
    at_caps[9..11].fill(keccak_rnd_cap);
    at_caps[11..14].fill(ecdas_cap);
    assert!(check(&at_caps).is_ok(), "a table at its cap passes");
    for (what, idx, vars) in [
        ("ECDAS[2] over its cap", 13, ecdas_cap + 1),
        ("ECDAS[0] over its cap", 11, ecdas_cap + 1),
        ("KECCAK_RND[1] over its cap", 10, keccak_rnd_cap + 1),
        ("KECCAK_RND[0] over its cap", 9, keccak_rnd_cap + 1),
        ("KECCAK[1] over its cap", 8, keccak_cap + 1),
        ("KECCAK[0] over its cap", 7, keccak_cap + 1),
        ("COPY[1] over its cap", 6, copy_cap + 1),
        ("COPY[0] over its cap", 5, copy_cap + 1),
    ] {
        let mut stated = honest.clone();
        stated[idx] = vars;
        let refused = check(&stated);
        assert!(refused.is_err(), "the block must refuse {what}");
        println!("BLOCK WHIR refuses {what}: {:?}", refused.err());
    }
    for (what, idx) in [("HALT", 4), ("CPU[0]", 14), ("MEMW_R[0]", 16)] {
        let mut stated = honest.clone();
        stated[idx] = 22;
        assert!(
            check(&stated).is_ok(),
            "{what} is not a chunked table: its height is not capped"
        );
    }
}

/// The main width of each chunked table's AIR as the block verifier builds it
/// ([`crate::block_airs`] under `format`'s forms), read at its
/// [`block_whir::chunked_table_ranges`] slots, with the range's cap:
/// `(table, width, cap)` for COPY (COPY_W), KECCAK (KECCAK_W), KECCAK_RND
/// and ECDAS.
fn chunked_widths_at_their_caps(format: &BlockFormat) -> Vec<(&'static str, usize, usize)> {
    use executor::elf::Elf;
    let opts = ProofOptions::default_test_options();
    let elf = asm_elf_bytes("poc_rodata_commit");
    let program = Elf::load(&elf).expect("load the ELF");
    let counts = chunked_counts();
    let inputs = crate::BlockAirInputs::new(&opts, &program, vec![4; counts.cpu], &[])
        .expect("the block's AIR inputs");
    let airs = crate::block_airs(
        &program,
        &opts,
        &counts,
        &inputs,
        format.keccak_rnd,
        format.ecdas,
    );
    let refs = airs.air_refs();
    block_whir::chunked_table_ranges(&counts)
        .into_iter()
        .map(|(name, range, cap)| {
            let widths: Vec<usize> = refs[range].iter().map(|a| a.trace_layout().0).collect();
            assert!(
                widths.windows(2).all(|w| w[0] == w[1]),
                "{name}: one width for all its tables, {widths:?}"
            );
            (name, widths[0], cap)
        })
        .collect()
}

/// ★ Every chunked table at its cap stacks into at most
/// [`block_whir::BLOCK_GROUP_POLYS`] polynomials of the format's 2^27 stack,
/// at the widths of the AIRs the block verifier builds, so a width change is
/// seen here. COPY_W (80 columns) and KECCAK_W (1031) take two polynomials at
/// their caps (2^21 and 2^17): a table may span polynomials, placed column by
/// column, and its query count is charged at its height plus the log of its
/// width, 28 for both
/// (`verifier_pin_tests::the_query_count_by_tallest_stack_at_the_default`).
/// KECCAK_RND and ECDAS take one, and each cap is the tallest power of
/// two at which the table's full-width form fits one: KECCAK_RND 1,480 ×
/// 2^16, ECDAS 521 × 2^17 (515 × 2^17 in its limb form).
///
/// Mutation: `BLOCK_COPY_MAX_VARS` 21 → 23 (COPY_W in five polynomials), and
/// this test fails; the caps test reads the constants, so it cannot see it.
#[test]
fn every_chunked_table_at_its_cap_fits_a_groups_polynomials() {
    use crate::tables::{ecdas, keccak_rnd};
    use stark::multilinear_table::global_layout;
    for format in [BlockFormat::DEFAULT, BlockFormat::pinned()] {
        let stack = format.zf.whir_stack;
        let polys = |width: usize, vars: usize| {
            global_layout(&[(width, vars)], stack)
                .expect("a table no taller than the stack")
                .num_polys()
        };
        for (name, width, cap) in chunked_widths_at_their_caps(&format) {
            let at_cap = polys(width, cap);
            println!(
                "BLOCK WHIR CAP {name}: {width} columns × 2^{cap} = {at_cap} polynomials of 2^{}",
                stack.get()
            );
            assert!(
                at_cap <= block_whir::BLOCK_GROUP_POLYS,
                "{name}: {width} columns at 2^{cap} rows take {at_cap} polynomials, more than a \
                 group's {}",
                block_whir::BLOCK_GROUP_POLYS
            );
            if matches!(name, "KECCAK_RND" | "ECDAS") {
                assert_eq!(at_cap, 1, "{name}: one polynomial at its cap");
            }
        }
    }
    let stack = ZfFormat::DEFAULT.whir_stack.get();
    let full_widths = [
        ("KECCAK_RND", keccak_rnd::cols::NUM_COLUMNS),
        ("ECDAS", ecdas::cols::NUM_COLUMNS),
        ("ECDAS", ecdas::halves_cols::NUM_COLUMNS),
    ];
    let ranges = block_whir::chunked_table_ranges(&chunked_counts());
    for (table, width) in full_widths {
        let (_, _, cap) = ranges
            .iter()
            .find(|(name, ..)| *name == table)
            .expect("a chunked table's range");
        let cells = |vars: usize| width << vars;
        assert!(
            cells(*cap) <= 1 << stack,
            "{table}: {width} columns at 2^{cap} rows must fit one polynomial of 2^{stack}"
        );
        assert!(
            cells(cap + 1) > 1 << stack,
            "{table}: 2^{cap} rows must be the tallest that fits one polynomial of 2^{stack}"
        );
    }
}

/// ★ G2: no table may be stated taller than [`block_whir::BLOCK_MAX_TABLE_VARS`]
/// (2^27), so no chain is taller than the 2^27 stack; at the cap it passes.
#[test]
fn no_table_may_be_stated_over_the_table_cap() {
    let cap = block_whir::BLOCK_MAX_TABLE_VARS as u8;
    let mut stated = vec![10u8; 17];
    assert!(block_whir::check_table_heights(&stated).is_ok());
    stated[3] = cap;
    assert!(
        block_whir::check_table_heights(&stated).is_ok(),
        "at the cap"
    );
    stated[3] = cap + 1;
    let refused = block_whir::check_table_heights(&stated);
    assert!(
        format!("{refused:?}").contains("table 3"),
        "a table over the cap must be refused, got {refused:?}"
    );
}

/// ★ G2 end to end: a statement giving table 0 (BITWISE) 2^28 rows is refused
/// at the frame with the cap's own error, before any AIR is built.
///
/// Mutation (box script): `check_table_heights` returning `Ok(())` and the error
/// is no longer the cap's.
#[test]
fn a_table_stated_over_the_table_cap_is_refused() {
    let elf = asm_elf_bytes("sub");
    let format = many_groups();
    let mut proof = prove(&elf, &format, &options(MaxRowsConfig::default(), 16));
    assert!(verify(&proof, &elf, &format));
    proof.table_num_vars[0] = (block_whir::BLOCK_MAX_TABLE_VARS + 1) as u8;
    let refused =
        block_whir::verify_block_whir(&proof, &elf, &ProofOptions::default_test_options(), &format);
    let msg = format!("{refused:?}");
    assert!(
        msg.contains("table 0 states 2^28 rows") && msg.contains("at most 2^27"),
        "the frame must refuse a table over the table cap with the cap's error, got {msg}"
    );
    println!("BLOCK WHIR TABLE OVER CAP: refused at the frame: {msg}");
}

/// The ranges the caps read are the chunked AIRs' positions in
/// [`crate::VmAirs::air_refs`] — the statement's table order — and nothing
/// next to them.
#[test]
fn chunked_table_ranges_name_the_chunked_airs() {
    use executor::elf::Elf;
    let elf = asm_elf_bytes("poc_rodata_commit");
    let program = Elf::load(&elf).expect("load the ELF");
    let counts = chunked_counts();
    let airs = crate::VmAirs::new(
        &program,
        &ProofOptions::default_test_options(),
        false,
        &counts,
        &vec![4; counts.cpu],
        true,
        crate::test_utils::halted_register_commitment(
            &ProofOptions::default_test_options(),
            &program,
            &[],
        )
        .preprocessed(),
    );
    let names: Vec<String> = airs
        .air_refs()
        .iter()
        .map(|a| a.name().to_string())
        .collect();
    let ranges = block_whir::chunked_table_ranges(&counts);
    assert_eq!(
        ranges.each_ref().map(|(table, ..)| *table),
        ["COPY", "KECCAK", "KECCAK_RND", "ECDAS"],
        "the chunked tables in AIR order"
    );
    for (table, range, _) in ranges {
        assert!(
            range.len() >= 2,
            "{table}: every chunked table in two tables or more"
        );
        // The COPY and KECCAK counts are COPY_W's and KECCAK_W's tables.
        let air = match table {
            "COPY" => crate::tables::copy_w::NAME,
            "KECCAK" => crate::tables::keccak_w::NAME,
            other => other,
        };
        for (k, idx) in range.clone().enumerate() {
            assert_eq!(names[idx], format!("{air}[{k}]"));
        }
        let prefix = format!("{air}[");
        assert!(!names[range.start - 1].starts_with(&prefix));
        assert!(!names[range.end].starts_with(&prefix));
    }
}

/// ECDAS cut into tables of 2^4 rows: test_ecrec's three calls' double/add
/// steps over 96 tables at the default (the tables of padding rows alone, up
/// to the power of two, are not built), each call through many; their bus
/// sums add up to the whole table's.
#[test]
fn ecdas_split_into_chunks_proves_and_verifies() {
    let _ecrec = crate::tables::trace_builder::ecrec_forge_free();
    let elf = asm_elf_bytes("test_ecrec");
    let mut o = options(MaxRowsConfig::default(), 16);
    o.ecdas_rows_log2 = 4;
    let proof = prove(&elf, &many_groups(), &o);
    assert_eq!(
        proof.table_counts.ecdas, 96,
        "test_ecrec's steps in 16-row tables"
    );
    assert!(verify(&proof, &elf, &many_groups()));
    // The production cut leaves the same program one table.
    let one = prove(&elf, &many_groups(), &options(MaxRowsConfig::default(), 16));
    assert_eq!(one.table_counts.ecdas, 1);
    assert!(verify(&one, &elf, &many_groups()));
}

/// `program`'s traces built once, KECCAK_RND at its production cut, then
/// `cut`.
fn split_traces(
    program: &str,
    cut: impl FnOnce(&mut crate::tables::trace_builder::Traces),
) -> (
    executor::elf::Elf,
    Vec<u8>,
    crate::tables::trace_builder::Traces,
) {
    use executor::elf::Elf;
    use executor::vm::execution::Executor;
    let elf = asm_elf_bytes(program);
    let program = Elf::load(&elf).expect("the ELF loads");
    let logs = Executor::new(&program, Vec::new())
        .expect("the executor starts")
        .run()
        .expect("the program runs")
        .logs;
    let mut traces =
        crate::test_utils::whole_run_traces(&program, &logs, &MaxRowsConfig::default())
            .expect("the traces build");
    block_whir::split_keccak_rnd(
        &mut traces,
        16,
        CutPadding::default(),
        crate::tables::keccak_rnd::KeccakRndForm::Full,
    )
    .expect("the split");
    cut(&mut traces);
    (program, elf, traces)
}

/// test_ecrec's traces with ECDAS cut at 2^8 rows, padded to the whole run's
/// power of two (six tables of steps, two of padding), built once.
fn ecrec_split() -> (
    executor::elf::Elf,
    Vec<u8>,
    crate::tables::trace_builder::Traces,
) {
    split_traces("test_ecrec", |traces| {
        block_whir::split_ecdas(
            traces,
            8,
            CutPadding::WholeRun,
            crate::tables::ecdas::EcdasForm::Bytes,
        );
        assert_eq!(traces.ecdases.len(), 8);
    })
}

/// Whether the traces `build` makes, after `tamper`, prove into a block the
/// verifier accepts (a prover refusal counts as not accepted). The traces are
/// built afresh for each prove.
fn traces_block_accepts(
    build: impl Fn() -> (
        executor::elf::Elf,
        Vec<u8>,
        crate::tables::trace_builder::Traces,
    ),
    tamper: impl Fn(&mut crate::tables::trace_builder::Traces),
) -> bool {
    traces_block_accepts_with(
        build,
        tamper,
        MaxRowsConfig::default(),
        &Deviations::default(),
    )
}

/// [`traces_block_accepts`] at `max_rows` under `deviations`.
fn traces_block_accepts_with(
    build: impl Fn() -> (
        executor::elf::Elf,
        Vec<u8>,
        crate::tables::trace_builder::Traces,
    ),
    tamper: impl Fn(&mut crate::tables::trace_builder::Traces),
    max_rows: MaxRowsConfig,
    deviations: &Deviations,
) -> bool {
    let format = many_groups();
    let (program, elf, mut traces) = build();
    tamper(&mut traces);
    match block_whir::prove_traces(
        &program,
        &elf,
        &mut traces,
        &ProofOptions::default_test_options(),
        &format,
        &options(max_rows, 16),
        deviations,
        false,
        &|_, _| {},
        &mut Default::default(),
    ) {
        Ok(proof) => verify(&proof, &elf, &format),
        Err(e) => {
            println!("    (the prover refused: {e:?})");
            false
        }
    }
}

/// Whether test_ecrec's split traces, after `tamper`, prove into a block
/// the verifier accepts.
fn split_block_accepts(tamper: impl Fn(&mut crate::tables::trace_builder::Traces)) -> bool {
    traces_block_accepts(ecrec_split, tamper)
}

/// ★ A call split across ECDAS tables is held together by the Ecdas bus alone,
/// keyed by the call's timestamp and the step's `(round, op)`.
///
/// - Control: two whole rows swapped between table 0 and a later table (a
///   step of test_ecrec's first call and a step of another call) is the same
///   multiset of rows, and verifies.
/// - Negative: the same two rows swap only their timestamps, so each claims
///   the other's call. No constraint and no range check reads the timestamp,
///   and both rows have `NEXT_OP = 0` (their `Bit` sends are off): only the
///   Ecdas tuples moved, and the block is refused.
///
/// Mutation (box script): drop the timestamp from `ecdas::ecdas_tuple` and the
/// negative verifies — the call key is what refuses it.
#[test]
fn a_split_ecdas_call_is_keyed_on_the_bus() {
    let _ecrec = crate::tables::trace_builder::ecrec_forge_free();
    use crate::tables::ecdas::cols;
    use crate::tables::types::FE;
    let (a, (tb, b)) = {
        let (_, _, traces) = ecrec_split();
        // A live step whose `Bit` sends are off.
        let step = |t: usize, r: usize| {
            let m = &traces.ecdases[t].main_table;
            *m.get(r, cols::NEXT_OP) == FE::zero() && *m.get(r, cols::MU) == FE::one()
        };
        let ts = |t: usize, r: usize| {
            (
                *traces.ecdases[t].main_table.get(r, cols::TIMESTAMP_0),
                *traces.ecdases[t].main_table.get(r, cols::TIMESTAMP_1),
            )
        };
        let rows = traces.ecdases[0].main_table.height;
        let a = (0..rows).find(|&r| step(0, r)).expect("a first-call step");
        let b = (1..traces.ecdases.len())
            .flat_map(|t| (0..rows).map(move |r| (t, r)))
            .find(|&(t, r)| step(t, r) && ts(t, r) != ts(0, a))
            .expect("a step of another call in a later table");
        (a, b)
    };
    let swap = |cols_to_swap: Vec<usize>| {
        move |t: &mut crate::tables::trace_builder::Traces| {
            for &col in &cols_to_swap {
                let x = *t.ecdases[0].main_table.get(a, col);
                let y = *t.ecdases[tb].main_table.get(b, col);
                t.ecdases[0].main_table.set(a, col, y);
                t.ecdases[tb].main_table.set(b, col, x);
            }
        }
    };
    assert!(split_block_accepts(|_| {}), "the honest split verifies");
    assert!(
        split_block_accepts(swap((0..cols::NUM_COLUMNS).collect())),
        "whole rows swapped across tables are the same steps: accepted"
    );
    println!("BLOCK WHIR ECDAS SPLIT CONTROL: whole rows swapped across tables, accepted");
    assert!(
        !split_block_accepts(swap(vec![cols::TIMESTAMP_0, cols::TIMESTAMP_1])),
        "a continuation row reattached to another call must be refused"
    );
    println!(
        "BLOCK WHIR ECDAS SPLIT NEGATIVE: table 0 row {a} and table {tb} row {b} swapped calls, refused"
    );
}

/// test_ecrec's traces (two computed recoveries and a bail), built once.
fn ecrec_traces() -> (
    executor::elf::Elf,
    Vec<u8>,
    crate::tables::trace_builder::Traces,
) {
    split_traces("test_ecrec", |_| {})
}

/// ★ An ECREC call's first chain, second chain and final addition are three
/// separate conversations on the `Ecdas` and `Bit` buses, keyed at its timestamp
/// `TS`, `TS + 1` and `TS + 2`; every ECALL timestamp is a multiple of 4, so no key
/// of one call is a key of another.
///
/// - Control: the honest traces verify, and so do two whole ECDAS rows swapped
///   between table positions (the same multiset of rows).
/// - Negative (neighbouring call): a second-chain row of the first call and one of
///   the second call swap only their timestamps, each claiming the other call's
///   `TS + 1`. Refused.
/// - Negative (neighbouring chain): a first-chain row of the first call is given the
///   key `TS + 1` of that call's second chain. Refused.
#[test]
fn ecrec_chains_are_keyed_apart_on_the_bus() {
    let _ecrec = crate::tables::trace_builder::ecrec_forge_free();
    use crate::tables::ecdas::cols;
    use crate::tables::types::FE;
    let (a, b, c) = {
        let (_, _, traces) = ecrec_traces();
        assert_eq!(traces.ecrecs.len(), 1);
        assert_eq!(traces.ecdases.len(), 1, "one ECDAS table");
        let er = &traces.ecrecs[0].main_table;
        let ts = |row: usize| *er.get(row, crate::tables::ecrec::cols::TIMESTAMP_0);
        let (t1, t2) = (ts(0), ts(1));
        assert_ne!(t1, t2);
        let ed = &traces.ecdases[0].main_table;
        let find = |key: FE| {
            (0..ed.height)
                .find(|&r| {
                    *ed.get(r, cols::TIMESTAMP_0) == key
                        && *ed.get(r, cols::NEXT_OP) == FE::zero()
                        && *ed.get(r, cols::MU) == FE::one()
                })
                .expect("a row with that key and no Bit send")
        };
        (find(t1 + FE::one()), find(t2 + FE::one()), find(t1))
    };
    let swap = |x: usize, y: usize, cols_to_swap: Vec<usize>| {
        move |t: &mut crate::tables::trace_builder::Traces| {
            for &col in &cols_to_swap {
                let vx = *t.ecdases[0].main_table.get(x, col);
                let vy = *t.ecdases[0].main_table.get(y, col);
                t.ecdases[0].main_table.set(x, col, vy);
                t.ecdases[0].main_table.set(y, col, vx);
            }
        }
    };
    assert!(
        traces_block_accepts(ecrec_traces, |_| {}),
        "the honest calls verify"
    );
    assert!(
        traces_block_accepts(ecrec_traces, swap(a, b, (0..cols::NUM_COLUMNS).collect())),
        "whole rows swapped are the same rows: accepted"
    );
    println!("BLOCK WHIR ECREC KEY CONTROL: honest and whole-row swap, accepted");
    assert!(
        !traces_block_accepts(
            ecrec_traces,
            swap(a, b, vec![cols::TIMESTAMP_0, cols::TIMESTAMP_1])
        ),
        "a second-chain row reattached to the neighbouring call must be refused"
    );
    println!("BLOCK WHIR ECREC KEY NEGATIVE: second-chain rows {a} and {b} swapped calls, refused");
    assert!(
        !traces_block_accepts(ecrec_traces, move |t| {
            let key = *t.ecdases[0].main_table.get(c, cols::TIMESTAMP_0);
            t.ecdases[0]
                .main_table
                .set(c, cols::TIMESTAMP_0, key + FE::one());
        }),
        "a first-chain row given its call's second-chain key must be refused"
    );
    println!(
        "BLOCK WHIR ECREC KEY NEGATIVE: first-chain row {c} moved to the second chain's key, refused"
    );
}

/// ★ The second chain's key `TS + 1` is what keeps the two chains' scalars apart.
///
/// The forgery (`trace_builder::FORGE_ECREC_SWAPPED_CHAINS`) runs the first call's
/// chains with their scalars swapped — `u2·G` and `u1·R` — and writes the key
/// `u2·G + u1·R`; the ECREC row's scalar columns and relations stay honest and its
/// two `LEN` columns swap, so every constraint holds and every message but the
/// second chain's `Bit` receives balances. Those are keyed at `TS + 1` and refuse it.
///
/// Mutation (box script): key the second chain at `TS` (the ECREC table's chain-2
/// interactions and the builder's chain-2 timestamps) and the forgery verifies.
#[test]
fn ecrec_chains_swapped_between_keys_are_refused() {
    use crate::tables::trace_builder::FORGE_ECREC_SWAPPED_CHAINS;
    use std::sync::atomic::Ordering;
    // Alone: no other test runs `test_ecrec` while the switch is set.
    let _alone = crate::tables::trace_builder::ECREC_FORGE_TEST_LOCK
        .write()
        .unwrap_or_else(|e| e.into_inner());
    let honest = ecrec_traces().2.public_output_bytes;
    assert!(
        traces_block_accepts(ecrec_traces, |_| {}),
        "the honest calls verify"
    );
    println!("BLOCK WHIR ECREC SWAP CONTROL: honest, accepted");
    FORGE_ECREC_SWAPPED_CHAINS.store(true, Ordering::SeqCst);
    let forged = ecrec_traces().2.public_output_bytes;
    let accepted = traces_block_accepts(ecrec_traces, |_| {});
    FORGE_ECREC_SWAPPED_CHAINS.store(false, Ordering::SeqCst);
    assert_ne!(forged[..64], honest[..64], "the forged first key differs");
    assert_eq!(forged[64..], honest[64..], "only the first call is forged");
    assert!(!accepted, "chains with swapped scalars must be refused");
    println!("BLOCK WHIR ECREC SWAP NEGATIVE: swapped chains, refused");
}

/// ★ COPY cut inside a call: test_copy_ecalls' COPY_W rows (a 21-byte
/// memcpy's, a memset's, a zero-length call, an overlapping two-byte copy and
/// a three-byte `write`) at one, two and four rows a table: `n`, ⌈n/2⌉ and
/// ⌈n/4⌉ tables at the default (the tables of padding rows alone are not
/// built), and every proof verifies; the production cut leaves the guest one
/// table, and the streamed build at two rows a table ⌈n/2⌉.
#[test]
fn copy_split_into_chunks_proves_and_verifies() {
    let format = many_groups();
    let elf = asm_elf_bytes("test_copy_ecalls");
    let mut rows = 0;
    for rows_log2 in [0, 1, 2] {
        let mut o = options(MaxRowsConfig::default(), 16);
        o.copy_rows_log2 = rows_log2;
        let proof = prove(&elf, &format, &o);
        if rows_log2 == 0 {
            rows = proof.table_counts.copy;
            assert!(rows >= 4, "test_copy_ecalls' COPY_W rows: {rows}");
        }
        let tables = rows.div_ceil(1 << rows_log2);
        assert_eq!(
            proof.table_counts.copy, tables,
            "{rows} rows in 2^{rows_log2}-row tables"
        );
        assert!(
            verify(&proof, &elf, &format),
            "COPY: {tables} tables verify"
        );
        println!("BLOCK WHIR COPY CHUNKED: {tables} tables of 2^{rows_log2} rows, accepted");
    }
    let mut o = streamed(MaxRowsConfig::small(), 16, 4);
    o.copy_rows_log2 = 1;
    let proof = prove(&elf, &format, &o);
    assert_eq!(proof.table_counts.copy, rows.div_ceil(2), "COPY streamed");
    assert!(verify(&proof, &elf, &format), "COPY streamed");
    let (_, _, traces) = split_traces("test_copy_ecalls", |traces| {
        block_whir::split_copy(
            traces,
            block_whir::BLOCK_COPY_ROWS_LOG2,
            CutPadding::default(),
        );
    });
    assert_eq!(traces.copies.len(), 1, "COPY: production cut");
}

/// ★ A COPY_W cut may fall inside one call, whose rows reach each other only
/// through the call's chain on the bus. At one row a table, the 21-byte
/// memcpy's first two rows are tables 0 and 1.
///
/// - Control: the two rows swapped as whole rows across the two tables are
///   the same multiset of rows, and verify.
/// - Negative: the second row's source key moved by one word: the first row's
///   chain send no longer meets it, and the block is refused.
#[test]
fn split_copy_chains_are_keyed_on_the_bus() {
    use crate::tables::copy_w::cols;
    use crate::tables::types::FE;
    let build = || {
        split_traces("test_copy_ecalls", |traces| {
            block_whir::split_copy(traces, 0, CutPadding::default());
            assert!(traces.copies.len() >= 4, "COPY_W: one row a table");
        })
    };
    {
        let (_, _, traces) = build();
        let get = |t: usize, col: usize| *traces.copies[t].main_table.get(0, col);
        assert_eq!(get(0, cols::FIRST), FE::one(), "table 0 starts the memcpy");
        assert_eq!(get(1, cols::FIRST), FE::zero(), "table 1 continues it");
    }
    assert!(
        traces_block_accepts(build, |_| {}),
        "COPY: the honest split verifies"
    );
    assert!(
        traces_block_accepts(build, |traces| {
            for col in 0..cols::NUM_COLUMNS {
                let x = *traces.copies[0].main_table.get(0, col);
                let y = *traces.copies[1].main_table.get(0, col);
                traces.copies[0].main_table.set(0, col, y);
                traces.copies[1].main_table.set(0, col, x);
            }
        }),
        "COPY: rows of one call swapped whole across tables are the same rows: accepted"
    );
    println!("BLOCK WHIR COPY SPLIT CONTROL: whole rows swapped across tables, accepted");
    assert!(
        !traces_block_accepts(build, |traces| {
            let col = cols::SRC_KEY_LO[0];
            let v = *traces.copies[1].main_table.get(0, col);
            traces.copies[1].main_table.set(0, col, v + FE::one());
        }),
        "COPY: a continuation row's source moved across a cut must be refused"
    );
    println!("BLOCK WHIR COPY SPLIT NEGATIVE: a moved continuation source, refused");
}

/// ★ The verifier refuses a statement that gives a chunked table (KECCAK,
/// KECCAK_RND or ECDAS) a
/// height over its cap, at the frame (before any AIR is built), with the cap's
/// own error; the honest proofs verify.
///
/// Mutation (box script): `check_chunked_heights` returning `Ok(())`, or the
/// KECCAK cap lifted, and the errors are no longer the cap's.
#[test]
fn a_chunked_table_stated_over_its_cap_is_refused() {
    let _ecrec = crate::tables::trace_builder::ecrec_forge_free();
    let format = many_groups();
    let ecdas = [("ECDAS", block_whir::BLOCK_ECDAS_MAX_VARS)];
    let keccak = [
        ("KECCAK_RND", block_whir::BLOCK_KECCAK_RND_MAX_VARS),
        ("KECCAK", block_whir::BLOCK_KECCAK_MAX_VARS),
    ];
    for (program, tables) in [("test_ecrec", &ecdas[..]), ("test_keccak256", &keccak[..])] {
        let elf = asm_elf_bytes(program);
        let proof = prove(&elf, &format, &options(MaxRowsConfig::default(), 16));
        assert!(verify(&proof, &elf, &format), "{program} verifies");
        for &(name, cap) in tables {
            let mut proof = proof.clone();
            let (_, range, _) = block_whir::chunked_table_ranges(&proof.table_counts)
                .into_iter()
                .find(|(n, ..)| *n == name)
                .expect("the table's range");
            assert!(!range.is_empty(), "{program} has a {name} table");
            proof.table_num_vars[range.start] = (cap + 1) as u8;
            let refused = block_whir::verify_block_whir(
                &proof,
                &elf,
                &ProofOptions::default_test_options(),
                &format,
            );
            let msg = format!("{refused:?}");
            assert!(
                msg.contains(&format!("{name}[0]")) && msg.contains(&format!("at most 2^{cap}")),
                "the frame must refuse {name} over its cap with the cap's error, got {msg}"
            );
            println!("BLOCK WHIR {name} OVER CAP: refused at the frame: {msg}");
        }
    }
}

/// ★ W1's readout on a real block (box only, `--ignored`): the block proved
/// in one proof at the production format, its phases stamped, then verified on
/// the host. Reads `BLOCK_WHIR_ELF` and `BLOCK_WHIR_INPUT`; prints the
/// `BLOCK …` lines of [`block_whir::BlockStamps::report`], the host peak and
/// `BLOCK VERIFY`.
#[test]
#[ignore = "a real block: box only"]
fn block_whir_on_a_real_block() {
    let elf_path = std::env::var("BLOCK_WHIR_ELF").expect("BLOCK_WHIR_ELF");
    let input_path = std::env::var("BLOCK_WHIR_INPUT").expect("BLOCK_WHIR_INPUT");
    let elf = std::fs::read(&elf_path).expect("read the ELF");
    let input = std::fs::read(&input_path).expect("read the input");
    // `BLOCK_WHIR_PREPARED=0`: the openings off, for the arm that prices them.
    let prepared = std::env::var("BLOCK_WHIR_PREPARED").map_or(true, |v| v.trim() != "0");
    assert!(
        std::env::var_os("BLOCK_WHIR_BASE").is_none(),
        "BLOCK_WHIR_BASE was removed; the block base uses BLAKE3"
    );
    let production = BlockFormat::production();
    let base = production.zf.base;
    let format = BlockFormat {
        prepared,
        ..production
    };
    println!(
        "BLOCK BASE: {:?} · statement tag {}",
        base.hash,
        String::from_utf8_lossy(&block_whir::block_statement_tag(&base)),
    );
    let mut options = BlockOptions::production();
    // `BLOCK_WHIR_LAYOUT_WORKERS=n` (production 6; 0 is the inline layout), as
    // the tree's harness takes it.
    if let Some(n) = std::env::var("BLOCK_WHIR_LAYOUT_WORKERS")
        .ok()
        .and_then(|v| v.trim().parse().ok())
    {
        options.layout_workers = n;
    }
    // `BLOCK_WHIR_LAYOUT_AHEAD=k` bounds the chunks unpacked at k + 1;
    // `none` lifts the bound (the reverted version, BIG 390).
    match std::env::var("BLOCK_WHIR_LAYOUT_AHEAD")
        .as_deref()
        .map(str::trim)
    {
        Ok("none") => options.layout_ahead = None,
        Ok(k) => {
            if let Ok(k) = k.parse() {
                options.layout_ahead = Some(k);
            }
        }
        Err(_) => {}
    }
    // `BLOCK_WHIR_NARROW=wide|card|host` (production card): how phase A holds
    // each group's columns once committed.
    if let Some(narrow) = crate::block_whir::narrow_from_env() {
        options.narrow = narrow;
    }
    // `BLOCK_WHIR_KECCAK_LOG2=k`: force a KECCAK split (production 2^18).
    crate::block_whir::chunk_cuts_from_env(&mut options);
    println!("BLOCK UPLOAD AHEAD: {}", options.upload_ahead);
    // `BLOCK_WHIR_REST_LAYOUT=all|<MiB>` (production 8192): the rest's layout
    // in waves.
    crate::block_whir::rest_layout_from_env(&mut options);
    println!(
        "BLOCK REST LAYOUT CONFIG: {} · KECCAK_RND built as its tables {} · finish packed {}",
        crate::block_whir::rest_layout_label(&options, true),
        options.finish_keccak_rnd_chunks,
        options.pack_finished,
    );
    println!(
        "BLOCK CONFIG: group_polys {} · stack {} · keccak_rnd 2^{} · drop {} · prepared {} · layout workers {} (ahead {:?}) · streamed ops dropped {} · argue {:?} · {}",
        format.group_polys,
        format.zf.whir_stack.get(),
        options.keccak_rnd_rows_log2,
        options.drop_levels,
        if prepared { "on" } else { "off" },
        options.layout_workers,
        options.layout_ahead,
        if options.drop_streamed_ops {
            "on"
        } else {
            "off"
        },
        format.argue,
        format.zf.banner(),
    );
    // The options #1010's base proves its epochs under.
    let opts = crate::lfm::proof::block_base_options();
    // The wall clock at the prove's start, to place a box's memory samples.
    println!(
        "W3 PROVE START: unix {:.3}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0.0, |d| d.as_secs_f64())
    );
    let wall = std::time::Instant::now();
    let (proof, stamps) = block_whir::prove_block_whir(&elf, &input, &opts, &format, &options)
        .expect("the block proves");
    let prove_wall = wall.elapsed().as_secs_f64();
    print!("{}", stamps.report());
    // A device that declined any of it would make the readout a host number.
    println!(
        "BLOCK FALLBACKS: commit/encode to the host {} · device commit errors {} · openings on the host {}",
        multilinear::gpu::host_fallbacks(),
        multilinear::gpu::commit_errors(),
        multilinear::gpu::open_host_fallbacks(),
    );
    println!(
        "BLOCK ARGUE DEVICE: GKR tree refusals {} · fused sessions {} · fused declines {}",
        multilinear::gpu::gkr_tree_refusals(),
        multilinear::gpu_fused::fused_sessions(),
        multilinear::gpu_fused::fused_declines(),
    );
    println!(
        "BLOCK PROVE WALL: {prove_wall:.2}s · host peak {:.2} GiB",
        host_peak_gib()
    );
    let t = std::time::Instant::now();
    let ok = verify_block_whir(&proof, &elf, &opts, &format).expect("the verifier runs");
    println!(
        "BLOCK VERIFY: {} in {:.2}s · proof {} tables, {} batched argues, {} groups, {} roots",
        if ok { "ACCEPTED" } else { "REJECTED" },
        t.elapsed().as_secs_f64(),
        proof.proof.tables.len(),
        proof.argues.len(),
        proof.proof.columns.len(),
        proof.proof.roots.len(),
    );
    // The statement's shape, beside the roots: two proves of one block give
    // the same digest when they built the same tables and partition (row
    // order inside the HashMap-ordered tables aside), whatever their proof
    // bytes.
    let shape = {
        use std::hash::{Hash, Hasher};
        let mut h = std::hash::DefaultHasher::new();
        proof.table_num_vars.hash(&mut h);
        proof.groups.hash(&mut h);
        format!("{:?}", proof.table_counts).hash(&mut h);
        format!("{:?}", proof.runtime_page_ranges).hash(&mut h);
        proof.public_output.hash(&mut h);
        proof.num_private_input_pages.hash(&mut h);
        h.finish()
    };
    println!("BLOCK SHAPE DIGEST: {shape:016x}");
    println!(
        "BLOCK CHUNKED: {} (cuts KECCAK 2^{} · COPY 2^{})",
        block_whir::chunked_census(&proof.table_counts, &proof.table_num_vars),
        options.keccak_rows_log2,
        options.copy_rows_log2,
    );
    // The proof's bytes: two processes prove the same ones under
    // LAMBDA_VM_FIXED_TRACE_HASH=1 and LAMBDA_VM_DETERMINISTIC_GRIND=1.
    let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&proof).expect("serialize");
    println!(
        "BLOCK PROOF DIGEST: {} (blake3 of the {} proof bytes)",
        &blake3::hash(&bytes).to_hex()[..32],
        bytes.len()
    );
    assert!(ok, "the block proof must verify");
}

/// The process's peak resident set (`VmHWM`), GiB; 0 where `/proc` is absent.
fn host_peak_gib() -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|status| {
            status
                .lines()
                .find(|l| l.starts_with("VmHWM:"))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|kb| kb.parse::<f64>().ok())
        })
        .map(|kb| kb / (1u64 << 20) as f64)
        .unwrap_or(0.0)
}

/// KECCAK_RND's split takes whole rows: each piece is rows `[k·r, (k+1)·r)` of
/// the table, column for column.
#[test]
fn a_split_table_is_its_rows_in_order() {
    use crate::test_utils::{E, F};
    use math::field::element::FieldElement as FE;
    let width = 5usize;
    let height = 32usize;
    let columns: Vec<Vec<FE<F>>> = (0..width)
        .map(|c| {
            (0..height)
                .map(|r| FE::<F>::from((r * 100 + c) as u64))
                .collect()
        })
        .collect();
    let table = stark::trace::TraceTable::<F, E>::from_columns_main(columns.clone(), 1);
    let pieces = block_whir::split_rows(table, 8);
    assert_eq!(pieces.len(), 4);
    for (k, piece) in pieces.iter().enumerate() {
        let got = piece.columns_main();
        for (c, column) in columns.iter().enumerate() {
            assert_eq!(
                got[c],
                column[k * 8..(k + 1) * 8].to_vec(),
                "piece {k} column {c}"
            );
        }
    }
}

/// ★ A KECCAK_RND table held as its records is never dropped: with live
/// regeneration dropping every table it can, the rest's regenerator builds
/// KECCAK_RND's tables again without the records and none with them, and the
/// proof is the one without regeneration. (Under the word format this run's
/// LT leaves as streamed chunks only: the rest holds no LT table.)
#[test]
#[ignore = "live regeneration is off under the slot plan (regen::regen_off): back when it finds tables by their place there"]
fn keccak_rnd_held_as_records_is_never_dropped() {
    let _fills = records_fill_lock();
    use crate::block_whir::regen::RegenMode;

    let elf = asm_elf_bytes("test_keccak256");
    let format = many_groups();
    let bytes = |p: &BlockWhirProof| {
        rkyv::to_bytes::<rkyv::rancor::Error>(p)
            .expect("serialize")
            .to_vec()
    };
    let card = |card_fill: bool| Deviations {
        card_fill: Some(card_fill),
        ..Deviations::default()
    };
    let (plain, _) = regenerated(&elf, &format, RegenMode::Off, card(true)).expect("prove");
    let readout = |stamps: &crate::block_whir::BlockStamps| {
        let r = stamps.regen.clone().expect("live regeneration's readout");
        assert_eq!((r.mismatches, r.failed), (0, 0), "{:?}", r.lines);
        assert_eq!(r.rest_regenerated, r.rest_dropped, "{:?}", r.lines);
        r
    };
    let (built, stamps) =
        regenerated(&elf, &format, RegenMode::Always, card(false)).expect("prove");
    let r = readout(&stamps);
    assert!(r.rest_dropped > 0, "no rest table dropped: {:?}", r.lines);
    let line = r
        .lines
        .iter()
        .find(|l| l.starts_with("BLOCK REGEN rest: "))
        .expect("the rest's line");
    assert!(
        line.contains(&format!("KECCAK_RND {} · LT 0 built", r.rest_dropped)),
        "built, so dropped: {line}"
    );
    assert!(verify(&built, &elf, &format));
    let (held, stamps) = regenerated(&elf, &format, RegenMode::Always, card(true)).expect("prove");
    assert!(stamps.layout.records_rest.0 > 0, "no table held as records");
    let r = readout(&stamps);
    assert_eq!(r.rest_dropped, 0, "held, never dropped: {:?}", r.lines);
    assert_eq!(held.groups, plain.groups, "the partition");
    assert!(verify(&held, &elf, &format));
    if crypto::grinding::deterministic() {
        assert_eq!(bytes(&held), bytes(&plain), "the proof");
        assert_eq!(bytes(&built), bytes(&plain), "the proof");
    }
}

/// ★ A wrong KECCAK_RND table held as records is refused by the verifier: with
/// its records starting a row late ([`Deviations::card_fill_records_fault`]),
/// every fill of them (the card's at both uploads, or a host reader's) writes
/// the same wrong table, so the prover's own checks of what it committed pass
/// and it makes a proof, and the unchanged verifier refuses it. (A fill that
/// differs between the phases is the prover's to refuse first: its opening
/// re-hashes what phase A committed.)
#[test]
fn a_wrong_records_table_is_refused_by_the_verifier() {
    let _fills = records_fill_lock();
    let elf = asm_elf_bytes("test_keccak256");
    let format = many_groups();
    let mut o = streamed(MaxRowsConfig::small(), 5, 3);
    o.layout_workers = 3;
    let (proof, stamps) = prove_block_whir_with(
        &elf,
        &[],
        &ProofOptions::default_test_options(),
        &format,
        &o,
        &Deviations {
            card_fill: Some(true),
            card_fill_records_fault: 1,
            ..finish_keccak_rnd()
        },
    )
    .unwrap_or_else(|e| panic!("the prover refused ({e:?}): the verifier was never asked"));
    assert!(
        stamps.layout.records_rest.0 > 0,
        "no KECCAK_RND table held as records"
    );
    assert!(
        !verify(&proof, &elf, &format),
        "a proof over a wrong KECCAK_RND table verified"
    );
}

/// ★ KECCAK_RND handed out during the windows ([`Deviations::stream_keccak_rnd`],
/// the `LAMBDA_VM_STREAM_KECCAK_RND` knob, on by default): with the card
/// filling KECCAK_RND, each table whose operations are all in before the run
/// ends goes out as its records with the streamed chunks, the finish holds the
/// others, and the proof verifies with the same tables and statement counts
/// and a partition of its own (the prover's, bound in the statement). Unset
/// proves the partition of `true`; under the deterministic grind their bytes
/// are equal, and the streamed arm's bytes are the same twice. `false` (the
/// rollback) builds every KECCAK_RND table at the finish.
#[test]
fn keccak_rnd_streamed_during_the_windows_proves_and_verifies() {
    let _fills = records_fill_lock();
    let elf = asm_elf_bytes("test_keccak256");
    let format = many_groups();
    let mut o = streamed(MaxRowsConfig::small(), 5, 3);
    o.layout_workers = 3;
    let bytes = |p: &BlockWhirProof| {
        rkyv::to_bytes::<rkyv::rancor::Error>(p)
            .expect("serialize")
            .to_vec()
    };
    let proved = |stream: Option<bool>| {
        let (proof, stamps) = prove_block_whir_with(
            &elf,
            &[],
            &ProofOptions::default_test_options(),
            &format,
            &o,
            &Deviations {
                card_fill: Some(true),
                stream_keccak_rnd: stream,
                ..Deviations::default()
            },
        )
        .expect("prove");
        assert!(verify(&proof, &elf, &format), "stream {stream:?}");
        (proof, stamps)
    };
    let (unset, _) = proved(None);
    let (off, off_stamps) = proved(Some(false));
    let (on, on_stamps) = proved(Some(true));
    let tables = on.table_counts.keccak_rnd;
    assert!(tables > 1, "{tables} KECCAK_RND tables");
    assert_eq!(
        off_stamps.layout.records_rest.0, tables,
        "off: every one at the finish"
    );
    let streamed = on_stamps.streamed.1 - off_stamps.streamed.1;
    assert!(
        streamed > 0 && streamed < tables,
        "{streamed} of {tables} KECCAK_RND tables streamed"
    );
    assert_eq!(
        on_stamps.layout.records_rest.0,
        tables - streamed,
        "the finish holds the ones not streamed"
    );
    assert_eq!(unset.groups, on.groups, "unset is on");
    assert_eq!(on.table_num_vars, off.table_num_vars);
    assert_eq!(
        format!("{:?}", on.table_counts),
        format!("{:?}", off.table_counts)
    );
    assert_ne!(
        on.groups, off.groups,
        "the streamed tables kept the partition"
    );
    if crypto::grinding::deterministic() {
        assert_eq!(bytes(&unset), bytes(&on), "unset is on, byte for byte");
        let (again, _) = proved(Some(true));
        assert_eq!(bytes(&on), bytes(&again), "the streamed arm, twice");
    }
}

/// ★ KECCAK_RND's streamed chunks keep the regenerators' ranks: with live
/// regeneration dropping every streamed chunk it can, a KECCAK_RND chunk
/// handed out among them (as records, or built on the host) keeps its place in
/// the hand-out with no recipe, so every dropped chunk is the one its rank
/// names, none is KECCAK_RND, and the proof is the one without regeneration.
#[test]
#[ignore = "live regeneration is off under the slot plan (regen::regen_off): back when it finds tables by their place there"]
fn streamed_keccak_rnd_chunks_keep_the_regenerators_ranks() {
    let _fills = records_fill_lock();
    use crate::block_whir::regen::RegenMode;
    let elf = asm_elf_bytes("test_keccak256");
    let format = many_groups();
    let bytes = |p: &BlockWhirProof| {
        rkyv::to_bytes::<rkyv::rancor::Error>(p)
            .expect("serialize")
            .to_vec()
    };
    for card_fill in [false, true] {
        let arm = |mode| {
            regenerated(
                &elf,
                &format,
                mode,
                Deviations {
                    card_fill: Some(card_fill),
                    stream_keccak_rnd: Some(true),
                    // Among the chunks, in hand-out order (the own groups'
                    // ranks: `keccak_rnd_in_its_own_groups_keeps_the_regenerators_ranks`).
                    keccak_rnd_own_groups: Some(false),
                    ..Deviations::default()
                },
            )
            .unwrap_or_else(|e| panic!("card fill {card_fill}, {mode:?}: {e:?}"))
        };
        let (plain, plain_stamps) = arm(RegenMode::Off);
        let (dropped, stamps) = arm(RegenMode::Always);
        let what = format!("card fill {card_fill}");
        let r = stamps.regen.as_ref().expect("live regeneration's readout");
        assert_eq!((r.mismatches, r.failed), (0, 0), "{what}: {:?}", r.lines);
        assert!(r.error.is_none(), "{what}: {:?}", r.lines);
        assert!(
            r.dropped > r.rest_dropped && r.regenerated >= r.dropped,
            "{what}: no streamed chunk dropped and rebuilt: {:?}",
            r.lines
        );
        assert_eq!(
            stamps.streamed.1, plain_stamps.streamed.1,
            "{what}: the hand-out"
        );
        assert!(
            verify(&plain, &elf, &format),
            "{what}: without regeneration"
        );
        assert!(verify(&dropped, &elf, &format), "{what}: regenerated");
        assert_eq!(dropped.groups, plain.groups, "{what}: the partition");
        if crypto::grinding::deterministic() {
            assert_eq!(bytes(&dropped), bytes(&plain), "{what}: the proof");
        }
    }
}

/// ★ Under the word memory format with its families streamed as chunks
/// ([`Deviations::word_stream`]), live regeneration dropping every streamed
/// chunk it can keeps every dropped chunk the one its rank names: a word
/// family's chunk is kept (never recorded, never dropped) but holds its place
/// in the hand-out, so the chunks after it keep their ranks. The proof
/// verifies and is the one without regeneration. (The ranks shifted past the
/// first word chunk once: "dropped table N is not the chunk its rank names".)
#[test]
fn word_family_chunks_keep_the_regenerators_ranks() {
    let _fills = records_fill_lock();
    use crate::block_whir::regen::RegenMode;
    let elf = asm_elf_bytes("fused_mem_cases");
    // The production format (its in-row registers, which the word format
    // needs) with word memory, pages one table a page.
    let format = BlockFormat::production().with_page_run(0);
    let tiny = MaxRowsConfig {
        mem_load: 4,
        mem_store: 4,
        ..MaxRowsConfig::small()
    };
    let bytes = |p: &BlockWhirProof| {
        rkyv::to_bytes::<rkyv::rancor::Error>(p)
            .expect("serialize")
            .to_vec()
    };
    let arm = |mode| {
        regenerated_at(
            &elf,
            &format,
            mode,
            Deviations {
                word_stream: Some(true),
                ..Deviations::default()
            },
            tiny.clone(),
        )
        .unwrap_or_else(|e| panic!("{mode:?}: {e:?}"))
    };
    let (plain, plain_stamps) = arm(RegenMode::Off);
    let (dropped, stamps) = arm(RegenMode::Always);
    assert!(
        plain.word_memory.iter().any(|&n| n > 1),
        "a word family cut into several chunks"
    );
    let r = stamps.regen.as_ref().expect("live regeneration's readout");
    assert_eq!((r.mismatches, r.failed), (0, 0), "{:?}", r.lines);
    assert!(r.error.is_none(), "{:?}", r.lines);
    assert!(
        r.dropped > r.rest_dropped && r.regenerated >= r.dropped,
        "no streamed chunk dropped and rebuilt: {:?}",
        r.lines
    );
    assert_eq!(stamps.streamed.1, plain_stamps.streamed.1, "the hand-out");
    assert!(verify(&plain, &elf, &format), "without regeneration");
    assert!(verify(&dropped, &elf, &format), "regenerated");
    if crypto::grinding::deterministic() {
        assert_eq!(bytes(&dropped), bytes(&plain), "the proof");
    }
}

/// ★ KECCAK_RND's streamed tables in groups of their own
/// ([`Deviations::keccak_rnd_own_groups`], the `LAMBDA_VM_KECCAK_RND_OWN_GROUPS`
/// knob, on by default): every group holding a streamed KECCAK_RND table
/// holds KECCAK_RND's tables alone, the tables and statement counts are the
/// arrival-order packing's, and the proof verifies under the unchanged
/// verifier. Unset is on (the same partition); under the deterministic grind
/// the bytes of unset and on are equal, and the own groups' twice.
#[test]
fn keccak_rnd_in_its_own_groups_proves_and_verifies() {
    let _fills = records_fill_lock();
    let elf = asm_elf_bytes("test_keccak256");
    // A stack a few KECCAK_RND tables of 2^5 rows share with the chunks.
    let mut format = many_groups();
    format.zf.whir_stack = StackVars::new(16).expect("a valid stack");
    format.group_polys = 3;
    let mut o = streamed(MaxRowsConfig::small(), 5, 3);
    o.layout_workers = 3;
    let bytes = |p: &BlockWhirProof| {
        rkyv::to_bytes::<rkyv::rancor::Error>(p)
            .expect("serialize")
            .to_vec()
    };
    let proved = |own: Option<bool>| {
        let (proof, stamps) = prove_block_whir_with(
            &elf,
            &[],
            &ProofOptions::default_test_options(),
            &format,
            &o,
            &Deviations {
                card_fill: Some(true),
                stream_keccak_rnd: Some(true),
                keccak_rnd_own_groups: own,
                ..Deviations::default()
            },
        )
        .expect("prove");
        assert!(verify(&proof, &elf, &format), "own {own:?}");
        (proof, stamps)
    };
    let (unset, _) = proved(None);
    let (off, off_stamps) = proved(Some(false));
    let (own, own_stamps) = proved(Some(true));
    let range = block_whir::chunked_table_ranges(&own.table_counts)
        .into_iter()
        .find(|(name, ..)| *name == "KECCAK_RND")
        .map(|(_, range, _)| range)
        .expect("KECCAK_RND's range");
    let kr = |t: &u32| range.contains(&(*t as usize));
    // The finish's KECCAK_RND tables, handed on first, may share the rest's
    // first group; every other group with a KECCAK_RND table holds only them.
    let mixed = |p: &BlockWhirProof| {
        p.groups
            .iter()
            .filter(|g| g.iter().any(kr) && !g.iter().all(kr))
            .count()
    };
    assert!(own_stamps.streamed.1 > off_stamps.streamed.1 / 2 && own_stamps.streamed.1 > 0);
    assert_eq!(
        own_stamps.streamed.1, off_stamps.streamed.1,
        "the same hand-out"
    );
    let alone = |p: &BlockWhirProof| p.groups.iter().filter(|g| g.iter().all(kr)).count();
    // The slot plan gives KECCAK_RND's streamed tables slots of their own kind,
    // so they stay apart from the other chunks even with their own groups off.
    assert!(
        mixed(&off) <= 1 && alone(&off) >= 1,
        "off: {} mixed, {} alone, KECCAK_RND {range:?}: {:?}",
        mixed(&off),
        alone(&off),
        off.groups
    );
    assert!(
        mixed(&own) <= 1 && alone(&own) >= 1,
        "own groups: {} mixed, {} alone, KECCAK_RND {range:?}: {:?}",
        mixed(&own),
        alone(&own),
        own.groups
    );
    assert_ne!(own.groups, off.groups, "the partition did not move");
    assert_eq!(unset.groups, own.groups, "unset is on");
    assert_eq!(own.table_num_vars, off.table_num_vars);
    assert_eq!(
        format!("{:?}", own.table_counts),
        format!("{:?}", off.table_counts)
    );
    let sorted = |p: &BlockWhirProof| {
        let mut v: Vec<u32> = p.groups.iter().flatten().copied().collect();
        v.sort_unstable();
        v
    };
    assert_eq!(sorted(&own), sorted(&off), "the same tables");
    if crypto::grinding::deterministic() {
        assert_eq!(bytes(&unset), bytes(&own), "unset is on, byte for byte");
        let (again, _) = proved(Some(true));
        assert_eq!(bytes(&own), bytes(&again), "own groups, twice");
    }
}

/// ★ KECCAK_RND's own groups close out of hand-out order, and live
/// regeneration still names each dropped chunk by its hand-out place: with
/// every streamed chunk it can dropped, no mismatch, and the proof is the one
/// without regeneration.
#[test]
fn keccak_rnd_in_its_own_groups_keeps_the_regenerators_ranks() {
    let _fills = records_fill_lock();
    use crate::block_whir::regen::RegenMode;
    let elf = asm_elf_bytes("test_keccak256");
    // The stack at which KECCAK_RND's own group commits ahead of chunks handed
    // out before it ([`keccak_rnd_in_its_own_groups_proves_and_verifies`]).
    let mut format = many_groups();
    format.zf.whir_stack = StackVars::new(16).expect("a valid stack");
    format.group_polys = 3;
    let bytes = |p: &BlockWhirProof| {
        rkyv::to_bytes::<rkyv::rancor::Error>(p)
            .expect("serialize")
            .to_vec()
    };
    for card_fill in [false, true] {
        let arm = |mode| {
            regenerated(
                &elf,
                &format,
                mode,
                Deviations {
                    card_fill: Some(card_fill),
                    stream_keccak_rnd: Some(true),
                    keccak_rnd_own_groups: Some(true),
                    ..Deviations::default()
                },
            )
            .unwrap_or_else(|e| panic!("card fill {card_fill}, {mode:?}: {e:?}"))
        };
        let (plain, _) = arm(RegenMode::Off);
        let (dropped, stamps) = arm(RegenMode::Always);
        let what = format!("card fill {card_fill}");
        let r = stamps.regen.as_ref().expect("live regeneration's readout");
        assert_eq!((r.mismatches, r.failed), (0, 0), "{what}: {:?}", r.lines);
        assert!(r.error.is_none(), "{what}: {:?}", r.lines);
        assert!(
            r.dropped > r.rest_dropped && r.regenerated >= r.dropped,
            "{what}: no streamed chunk dropped and rebuilt: {:?}",
            r.lines
        );
        assert!(verify(&dropped, &elf, &format), "{what}: regenerated");
        assert_eq!(dropped.groups, plain.groups, "{what}: the partition");
        if crypto::grinding::deterministic() {
            assert_eq!(bytes(&dropped), bytes(&plain), "{what}: the proof");
        }
    }
}

/// ★ A streamed KECCAK_RND proof refuses what the streamed tables could get
/// wrong: a wrong table (its records starting a row late, the streamed chunks'
/// and the finish's alike: the prover makes a proof the verifier refuses), and
/// a partition tampered at a streamed KECCAK_RND table — moved to the next
/// group (still a partition: the statement and the stacks move with it), named
/// in two groups, or left out.
#[test]
fn a_streamed_keccak_rnd_proof_refuses_a_wrong_table_and_a_tampered_partition() {
    refuses_a_wrong_table_and_a_tampered_partition(Some(false));
}

/// ★ [`a_streamed_keccak_rnd_proof_refuses_a_wrong_table_and_a_tampered_partition`]
/// with KECCAK_RND's streamed tables packed in groups of their own
/// ([`Deviations::keccak_rnd_own_groups`]).
#[test]
fn keccak_rnd_in_its_own_groups_refuses_a_wrong_table_and_a_tampered_partition() {
    refuses_a_wrong_table_and_a_tampered_partition(Some(true));
}

/// The two tests' body: `own`, KECCAK_RND's streamed tables in groups of
/// their own or not.
fn refuses_a_wrong_table_and_a_tampered_partition(own: Option<bool>) {
    let _fills = records_fill_lock();
    let elf = asm_elf_bytes("test_keccak256");
    let format = many_groups();
    let mut o = streamed(MaxRowsConfig::small(), 5, 3);
    o.layout_workers = 3;
    let proved = |fault: usize| {
        prove_block_whir_with(
            &elf,
            &[],
            &ProofOptions::default_test_options(),
            &format,
            &o,
            &Deviations {
                card_fill: Some(true),
                card_fill_records_fault: fault,
                stream_keccak_rnd: Some(true),
                keccak_rnd_own_groups: own,
                ..Deviations::default()
            },
        )
        .unwrap_or_else(|e| panic!("the prover refused ({e:?}): the verifier was never asked"))
    };
    let (wrong, stamps) = proved(1);
    assert!(stamps.streamed.1 > 0, "nothing streamed");
    assert!(
        !verify(&wrong, &elf, &format),
        "a proof over a wrong KECCAK_RND table verified"
    );
    let (proof, _) = proved(0);
    assert!(verify(&proof, &elf, &format));
    // A KECCAK_RND table in a group with a group after it.
    let range = block_whir::chunked_table_ranges(&proof.table_counts)
        .into_iter()
        .find(|(name, ..)| *name == "KECCAK_RND")
        .map(|(_, range, _)| range)
        .expect("KECCAK_RND's range");
    let (g, at) = proof
        .groups
        .iter()
        .enumerate()
        .take(proof.groups.len() - 1)
        .find_map(|(g, tables)| {
            tables
                .iter()
                .position(|&t| range.contains(&(t as usize)))
                .map(|at| (g, at))
        })
        .expect("a KECCAK_RND table before the last group");
    let table = proof.groups[g][at];
    // Out of its group (the group gone if it held only this table).
    let without = |p: &BlockWhirProof| {
        let mut p = p.clone();
        p.groups[g].remove(at);
        let next = if p.groups[g].is_empty() {
            p.groups.remove(g);
            g
        } else {
            g + 1
        };
        (p, next)
    };
    let (mut moved, next) = without(&proof);
    moved.groups[next].insert(0, table);
    assert!(
        block_whir::validate_groups(&moved.groups, proof.table_num_vars.len()).is_ok(),
        "the move keeps a partition"
    );
    assert!(
        !verify(&moved, &elf, &format),
        "KECCAK_RND table {table} moved to the next group"
    );
    let mut twice = proof.clone();
    twice.groups[g + 1].push(table);
    let Err(crate::Error::InvalidTableCounts(why)) =
        verify_block_whir(&twice, &elf, &ProofOptions::default_test_options(), &format)
    else {
        panic!("table {table} in two groups verified");
    };
    assert_eq!(why, format!("table {table} is in two groups"));
    let (dropped, _) = without(&proof);
    let Err(crate::Error::InvalidTableCounts(why)) = verify_block_whir(
        &dropped,
        &elf,
        &ProofOptions::default_test_options(),
        &format,
    ) else {
        panic!("table {table} left out verified");
    };
    assert!(why.starts_with("the groups cover"), "{why}");
}

/// The tests that hold tables as records, and the ones that count the fills,
/// run one at a time: the fill count (`multilinear::records::fills`) is the
/// process's, and each prove reads it across its own window, so a records table
/// filled by another test inside that window would move this test's count.
static RECORDS_FILL_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// [`RECORDS_FILL_LOCK`], taken through a poisoned lock (the test that failed
/// holding it says why on its own).
pub(super) fn records_fill_lock() -> std::sync::MutexGuard<'static, ()> {
    RECORDS_FILL_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Every streamed CPU chunk held as records
/// ([`Deviations::card_fill_streamed`]), no row family's (whatever the
/// knob's default), the room rule admitting every one. MEMW_R is not asked:
/// under the in-row format it is the residual register table, filled on the
/// host ([`cpu_filled_from_records_moves_no_byte`] asks it and sees nothing
/// held).
pub(super) fn streamed_records(cpu: bool) -> Deviations {
    Deviations {
        card_fill_streamed: Some(cpu),
        card_fill_rows: Some(RowFamilies::NONE),
        records_room: Some(std::sync::Arc::new(|_| true)),
        ..Deviations::default()
    }
}

/// ★ With records kept (`Deviations::records_keep`), a streamed chunk
/// held as its records is never dropped and no regenerator waits on it: with
/// live regeneration dropping every table it can (the streamed chunks'
/// regenerator started as early as their fates are known), every dropped
/// chunk comes back with its digest, none is missing, fewer streamed chunks
/// drop than without the records, and the proof is the one without
/// regeneration.
#[test]
#[ignore = "live regeneration is off under the slot plan (regen::regen_off): back when it finds tables by their place there"]
fn streamed_records_chunks_kept_are_never_dropped() {
    let _fills = records_fill_lock();
    use crate::block_whir::regen::RegenMode;

    let elf = asm_elf_bytes("test_keccak256");
    let format = many_groups();
    let bytes = |p: &BlockWhirProof| {
        rkyv::to_bytes::<rkyv::rancor::Error>(p)
            .expect("serialize")
            .to_vec()
    };
    // Records without regeneration: kept (parked records need live
    // regeneration).
    let (plain, _) = regenerated(
        &elf,
        &format,
        RegenMode::Off,
        Deviations {
            records_keep: Some(true),
            ..streamed_records(true)
        },
    )
    .expect("prove");
    let readout = |stamps: &crate::block_whir::BlockStamps| {
        let r = stamps.regen.clone().expect("live regeneration's readout");
        assert_eq!(
            (r.mismatches, r.failed, r.missing),
            (0, 0, 0),
            "{:?}",
            r.lines
        );
        assert_eq!(r.regenerated, r.dropped, "{:?}", r.lines);
        assert!(r.error.is_none(), "{:?}", r.lines);
        r
    };
    let (built, stamps) =
        regenerated(&elf, &format, RegenMode::Always, Deviations::default()).expect("prove");
    let all = readout(&stamps);
    assert!(verify(&built, &elf, &format));
    let (held, stamps) = regenerated(
        &elf,
        &format,
        RegenMode::Always,
        Deviations {
            records_keep: Some(true),
            ..streamed_records(true)
        },
    )
    .expect("prove");
    let c = stamps.windows.card_fill;
    assert!(c.cpu[0] > 0, "{c:?}");
    let some = readout(&stamps);
    let streamed = |r: &crate::block_whir::regen::RegenStamps| r.dropped - r.rest_dropped;
    assert!(
        streamed(&some) < streamed(&all),
        "records chunks dropped: {} of {} without records",
        streamed(&some),
        streamed(&all)
    );
    assert_eq!(
        some.recipes + c.cpu[0],
        all.recipes,
        "no recipe for a records chunk"
    );
    assert_eq!(held.groups, plain.groups, "the partition");
    assert!(verify(&held, &elf, &format));
    if crypto::grinding::deterministic() {
        assert_eq!(bytes(&held), bytes(&plain), "the proof");
        assert_eq!(bytes(&built), bytes(&plain), "the proof");
    }
}

/// ★ A wrong CPU table held as records is refused by the verifier: with each
/// log's register values changed in the records
/// ([`Deviations::card_fill_streamed_fault`]), every fill of them (the card's
/// at both uploads, or a host reader's) writes the same wrong table, so the
/// prover's own checks of what it committed pass and it makes a proof, and the
/// unchanged verifier refuses it. The fault is shown to bite first: against
/// the same prove without it, the partition is the same and the committed
/// group roots move (a fault the tables do not see would leave them equal, and
/// the refusal below would be vacuous).
#[test]
fn a_wrong_cpu_records_table_is_refused_by_the_verifier() {
    let _fills = records_fill_lock();
    let elf = asm_elf_bytes("test_keccak256");
    let format = many_groups();
    let mut o = streamed(MaxRowsConfig::small(), 5, 3);
    o.layout_workers = 3;
    o.drop_streamed_ops = true;
    let proved = |fault: u64| {
        prove_block_whir_with(
            &elf,
            &[],
            &ProofOptions::default_test_options(),
            &format,
            &o,
            &Deviations {
                card_fill_streamed_fault: fault,
                // Regeneration is off here, and parked records need it: kept.
                records_keep: Some(true),
                ..streamed_records(true)
            },
        )
        .unwrap_or_else(|e| {
            panic!("fault {fault}: the prover refused ({e:?}): the verifier was never asked")
        })
    };
    let (honest, _) = proved(0);
    assert!(verify(&honest, &elf, &format), "the honest proof");
    let (proof, stamps) = proved(1);
    assert!(
        stamps.windows.card_fill.cpu[0] > 0,
        "no CPU chunk held as records"
    );
    assert_eq!(proof.groups, honest.groups, "the partition");
    assert_ne!(
        proof.proof.roots, honest.proof.roots,
        "the fault left every committed table as it was: the refusal below would be vacuous"
    );
    assert!(
        !verify(&proof, &elf, &format),
        "a proof over a wrong CPU table verified"
    );
}

/// ★ Parked records need live regeneration: with a store and regeneration off,
/// or regeneration off and no store, not one streamed chunk is held as its
/// records, even with the room rule admitting every one: the streamed card
/// fill is never set up, so no chunk is even handed to it, and each is built
/// packed on the host, droppable as today. Records kept on purpose
/// (`Deviations::records_keep`) are still held there: the A/B
/// control. The proofs are one.
#[test]
fn parked_records_need_live_regeneration() {
    let _fills = records_fill_lock();
    use crate::block_whir::regen::RegenMode;

    let elf = asm_elf_bytes("test_keccak256");
    let format = many_groups();
    let bytes = |p: &BlockWhirProof| {
        rkyv::to_bytes::<rkyv::rancor::Error>(p)
            .expect("serialize")
            .to_vec()
    };
    let (held, stamps) =
        regenerated(&elf, &format, RegenMode::Off, streamed_records(true)).expect("prove");
    let c = stamps.windows.card_fill;
    assert_eq!(
        (c.cpu, c.records_bytes),
        ([0, 0], 0),
        "chunks handed to the streamed card fill with no live regeneration: {c:?}"
    );
    assert!(verify(&held, &elf, &format));
    let (kept, stamps) = regenerated(
        &elf,
        &format,
        RegenMode::Off,
        Deviations {
            records_keep: Some(true),
            ..streamed_records(true)
        },
    )
    .expect("prove");
    let c = stamps.windows.card_fill;
    assert!(c.cpu[0] > 0, "kept: {c:?}");
    assert!(verify(&kept, &elf, &format));
    assert_eq!(held.groups, kept.groups, "the partition");
    if crypto::grinding::deterministic() {
        assert_eq!(bytes(&held), bytes(&kept), "the proof");
    }
}

/// ★ A streamed chunk held as its records parks and drops like any chunk (the
/// default, records parked): with live regeneration
/// dropping every table it can, as many streamed chunks drop as without the
/// records, those held as records dropped as them; each comes back as packed
/// columns checked by its rebuilt records' digest, none is missing or
/// mismatched, and the proof is the one without regeneration and the one
/// without the records. Without regeneration's drops, the parked records come
/// back as they were, and phase B lets go of every records table after its
/// group's openings; with no spill (no regeneration) none is let go.
#[test]
#[ignore = "live regeneration is off under the slot plan (regen::regen_off): back when it finds tables by their place there"]
fn streamed_records_chunks_drop_as_records_and_come_back() {
    let _fills = records_fill_lock();
    use crate::block_whir::regen::RegenMode;

    let elf = asm_elf_bytes("test_keccak256");
    let format = many_groups();
    let bytes = |p: &BlockWhirProof| {
        rkyv::to_bytes::<rkyv::rancor::Error>(p)
            .expect("serialize")
            .to_vec()
    };
    let readout = |stamps: &crate::block_whir::BlockStamps| {
        let r = stamps.regen.clone().expect("live regeneration's readout");
        assert_eq!(
            (r.mismatches, r.failed, r.missing),
            (0, 0, 0),
            "{:?}",
            r.lines
        );
        assert_eq!(r.regenerated, r.dropped, "{:?}", r.lines);
        assert!(r.error.is_none(), "{:?}", r.lines);
        r
    };
    let as_records = |r: &crate::block_whir::regen::RegenStamps| -> usize {
        r.lines
            .iter()
            .find_map(|l| {
                let at = l.find(" dropped as their records")?;
                l[..at].rsplit(' ').next()?.parse().ok()
            })
            .expect("the dropped line counts the records")
    };
    let streamed = |r: &crate::block_whir::regen::RegenStamps| r.dropped - r.rest_dropped;
    let released = |stamps: &crate::block_whir::BlockStamps| -> usize {
        stamps.groups.iter().map(|g| g.records_released).sum()
    };
    // Records without regeneration: kept (parked records need live
    // regeneration).
    let (plain, stamps) = regenerated(
        &elf,
        &format,
        RegenMode::Off,
        Deviations {
            records_keep: Some(true),
            ..streamed_records(true)
        },
    )
    .expect("prove");
    assert!(stamps.windows.card_fill.records_bytes > 0);
    assert_eq!(released(&stamps), 0, "no spill: no records let go");
    let (built, stamps) =
        regenerated(&elf, &format, RegenMode::Always, finish_keccak_rnd()).expect("prove");
    let all = readout(&stamps);
    assert_eq!(as_records(&all), 0, "{:?}", all.lines);
    let (parked, stamps) =
        regenerated(&elf, &format, RegenMode::Always, streamed_records(true)).expect("prove");
    let c = stamps.windows.card_fill;
    assert!(c.cpu[0] > 0, "{c:?}");
    let some = readout(&stamps);
    assert_eq!(
        streamed(&some),
        streamed(&all),
        "every streamed chunk drops"
    );
    assert_eq!(some.recipes, all.recipes, "a recipe for every chunk");
    assert_eq!(
        as_records(&some),
        c.cpu[0],
        "every records chunk dropped as its records: {:?}",
        some.lines
    );
    // Only the rest's records tables (KECCAK_RND's, where the card fills
    // them) can be let go: every streamed one dropped before phase B.
    assert!(
        released(&stamps) <= stamps.layout.records_rest.1,
        "a streamed records chunk let go in phase B, yet all were dropped"
    );
    assert!(verify(&parked, &elf, &format));
    // Live regeneration that never arms: every records chunk parks and comes
    // back as it was. `auto` arms once the host's bytes pass its target, and
    // the walk's end hands off (and arms) once the peak passes its pressure
    // share: a host short of room (a CI runner's) arms at once. The target is
    // out of reach, so no host's memory decides it.
    let (never, stamps) = regenerated(
        &elf,
        &format,
        RegenMode::Auto,
        Deviations {
            memory_target: Some(u64::MAX),
            ..streamed_records(true)
        },
    )
    .expect("prove");
    let unarmed = readout(&stamps);
    assert!(
        unarmed.dropped == 0
            && unarmed
                .lines
                .iter()
                .any(|l| l.starts_with("BLOCK REGEN dropped: Auto") && l.contains(" never armed ")),
        "{:?}",
        unarmed.lines
    );
    assert!(stamps.windows.card_fill.cpu[0] > 0);
    assert_eq!(
        released(&stamps),
        stamps.windows.card_fill.records_bytes + stamps.layout.records_rest.1,
        "every records table let go after its group's openings"
    );
    // Their lists' pages handed back on a thread of their own: some list let
    // go by its last holder, none refused. (These windows are a few cycles,
    // so a list holds no whole page: the bytes are a real block's to show.)
    let mut pages = multilinear::records::PagesReturned::default();
    for g in &stamps.groups {
        pages += g.records_pages;
    }
    assert!(pages.buffers > 0 && pages.failed == 0, "{pages:?}");
    assert!(verify(&never, &elf, &format));
    assert_eq!(parked.groups, plain.groups, "the partition");
    if crypto::grinding::deterministic() {
        assert_eq!(bytes(&parked), bytes(&plain), "the proof");
        assert_eq!(bytes(&built), bytes(&plain), "the proof");
        assert_eq!(bytes(&never), bytes(&plain), "the proof");
    }
}

/// The chunk heights the row families' records tests run at: chunks of four
/// rows, so that the small programs fill several.
fn rows_max() -> MaxRowsConfig {
    MaxRowsConfig {
        shift: 1 << 2,
        ..MaxRowsConfig::small()
    }
}

/// Every streamed chunk of the row families in `rows` held as its rows
/// ([`Deviations::card_fill_rows`]), no CPU or MEMW_R chunk, the room rule
/// admitting every one.
fn row_records(rows: RowFamilies) -> Deviations {
    Deviations {
        card_fill_rows: Some(rows),
        ..streamed_records(false)
    }
}

/// The row family alone whose name ([`ROW_NAMES`]) is `name`.
fn row_family(name: &str) -> RowFamilies {
    let mut rows = RowFamilies::NONE;
    let flag = match name {
        "shift" => &mut rows.shift,
        _ => panic!("no row family {name}"),
    };
    *flag = true;
    rows
}

/// The row families' names, in [`row_counts`]' order.
const ROW_NAMES: [&str; 1] = ["shift"];

/// Each row family's `[as records, on the host]`, in [`ROW_NAMES`]' order.
fn row_counts(c: &crate::tables::trace_builder::CardFillStamps) -> [[usize; 2]; 1] {
    [c.shift]
}

/// ★ The row families' chunks held as their rows park and drop like any
/// chunk: with live regeneration dropping every table it can, as many
/// streamed chunks drop as without the records, those held as rows dropped
/// as them, each come back as packed columns checked by its rebuilt rows'
/// digest, none missing or mismatched. Kept
/// (`Deviations::records_keep`), none drops and none has a recipe;
/// with no live regeneration and not kept, none is held. The proofs are the
/// one without regeneration. (SHIFT chunks: the rebuild is the family's one
/// path.) With no live regeneration and not kept, the
/// streamed card fill is never set up: no chunk is handed to it.
#[test]
#[ignore = "live regeneration is off under the slot plan (regen::regen_off): back when it finds tables by their place there"]
fn row_records_chunks_drop_as_records_and_come_back() {
    let _fills = records_fill_lock();
    use crate::block_whir::regen::{RegenMode, RegenStamps};

    let elf = asm_elf_bytes("test_record_store_shift");
    let format = many_groups();
    let bytes = |p: &BlockWhirProof| {
        rkyv::to_bytes::<rkyv::rancor::Error>(p)
            .expect("serialize")
            .to_vec()
    };
    let readout = |stamps: &crate::block_whir::BlockStamps| {
        let r = stamps.regen.clone().expect("live regeneration's readout");
        assert_eq!(
            (r.mismatches, r.failed, r.missing),
            (0, 0, 0),
            "{:?}",
            r.lines
        );
        assert_eq!(r.regenerated, r.dropped, "{:?}", r.lines);
        assert!(r.error.is_none(), "{:?}", r.lines);
        r
    };
    let as_records = |r: &RegenStamps| -> usize {
        r.lines
            .iter()
            .find_map(|l| {
                let at = l.find(" dropped as their records")?;
                l[..at].rsplit(' ').next()?.parse().ok()
            })
            .expect("the dropped line counts the records")
    };
    let streamed = |r: &RegenStamps| r.dropped - r.rest_dropped;
    let held_rows = |c: &crate::tables::trace_builder::CardFillStamps| -> [usize; 1] {
        row_counts(c).map(|f| f[0])
    };
    let proved = |mode, deviations| {
        regenerated_at(&elf, &format, mode, deviations, rows_max()).expect("prove")
    };
    let kept = |deviations: Deviations| Deviations {
        records_keep: Some(true),
        ..deviations
    };
    let all_rows = || row_records(RowFamilies::ALL);
    let (plain, _) = proved(RegenMode::Off, kept(all_rows()));
    let (built, stamps) = proved(RegenMode::Always, Deviations::default());
    let all = readout(&stamps);
    assert_eq!(as_records(&all), 0, "{:?}", all.lines);
    // Parked, the default.
    let (parked, stamps) = proved(RegenMode::Always, all_rows());
    let c = stamps.windows.card_fill;
    let rows = held_rows(&c);
    assert!(rows[0] > 0, "{c:?}");
    let some = readout(&stamps);
    assert_eq!(
        streamed(&some),
        streamed(&all),
        "every streamed chunk drops"
    );
    assert_eq!(some.recipes, all.recipes, "a recipe for every chunk");
    assert_eq!(
        as_records(&some),
        rows.iter().sum::<usize>(),
        "every records chunk dropped as its records: {:?}",
        some.lines
    );
    assert!(verify(&parked, &elf, &format));
    // Kept: never dropped, no recipe.
    let (held, stamps) = proved(RegenMode::Always, kept(all_rows()));
    let c = stamps.windows.card_fill;
    let rows = held_rows(&c);
    assert!(rows[0] > 0, "kept: {c:?}");
    let none = readout(&stamps);
    assert!(
        streamed(&none) < streamed(&all),
        "kept records chunks dropped: {} of {} without records",
        streamed(&none),
        streamed(&all)
    );
    assert_eq!(
        none.recipes + rows.iter().sum::<usize>(),
        all.recipes,
        "no recipe for a kept records chunk"
    );
    assert!(verify(&held, &elf, &format));
    // No live regeneration, not kept: none held.
    let (unheld, stamps) = proved(RegenMode::Off, all_rows());
    // The streamed card fill is never set up, so no chunk is even handed to
    // it: every count stays zero.
    let c = stamps.windows.card_fill;
    assert!(
        row_counts(&c).iter().all(|f| *f == [0, 0]) && c.records_bytes == 0,
        "chunks handed to the streamed card fill with no live regeneration: {c:?}"
    );
    assert!(verify(&unheld, &elf, &format));
    assert_eq!(parked.groups, plain.groups, "the partition");
    if crypto::grinding::deterministic() {
        for (what, proof) in [
            ("parked", &parked),
            ("kept", &held),
            ("not held", &unheld),
            ("no records", &built),
        ] {
            assert_eq!(bytes(proof), bytes(&plain), "{what}: the proof");
        }
    }
}

/// ★ A wrong row family's table held as rows is refused by the verifier: with
/// each row a cycle later (a SHIFT op's input moved by one;
/// [`Deviations::card_fill_streamed_fault`]), every fill of them (the card's
/// at both uploads, or a host reader's) writes the same wrong table, so the
/// prover makes a proof, and the unchanged verifier refuses it. Each family
/// alone that a small program fills.
#[test]
fn a_wrong_row_records_table_is_refused_by_the_verifier() {
    let _fills = records_fill_lock();
    let format = many_groups();
    {
        let (name, family) = ("test_record_store_shift", "shift");
        let elf = asm_elf_bytes(name);
        let what = format!("{name}, {family}");
        let mut o = streamed(rows_max(), 5, 3);
        o.layout_workers = 3;
        o.drop_streamed_ops = true;
        let (proof, stamps) = prove_block_whir_with(
            &elf,
            &[],
            &ProofOptions::default_test_options(),
            &format,
            &o,
            &Deviations {
                card_fill_streamed_fault: 1,
                // Regeneration is off here, and parked records need it: kept.
                records_keep: Some(true),
                ..row_records(row_family(family))
            },
        )
        .unwrap_or_else(|e| {
            panic!("{what}: the prover refused ({e:?}): the verifier was never asked")
        });
        let c = stamps.windows.card_fill;
        let at = ROW_NAMES
            .iter()
            .position(|n| *n == family)
            .expect("a family");
        assert!(
            row_counts(&c)[at][0] > 0,
            "{what}: no chunk held as rows: {c:?}"
        );
        assert!(
            !verify(&proof, &elf, &format),
            "{what}: a proof over a wrong table verified"
        );
    }
}

/// PoC (zf/blake2b-hash): the basic program proved and verified as one block
/// at the test posture, printing the build's WHIR hash, the rkyv proof bytes
/// and the host prove / verify wall times. Run once per hash feature
/// (default = BLAKE3, `blake2b-256`, `blake2b-320`).
#[test]
#[ignore = "PoC measurement; prints sizes and times"]
fn blake2b_poc_basic_program_size_and_times() {
    for name in ["basic_program", "all_instructions_64"] {
        let elf = asm_elf_bytes(name);
        let format = one_group();
        let opts = options(MaxRowsConfig::default(), 16);
        let t = std::time::Instant::now();
        let proof = prove(&elf, &format, &opts);
        let prove_s = t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        let ok = verify(&proof, &elf, &format);
        let verify_s = t.elapsed().as_secs_f64();
        assert!(ok, "{name}: the honest proof verifies");
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&proof).expect("serialize");
        println!(
            "B2H hash={} digest_bytes={} program={name} proof_bytes={} prove_s={prove_s:.3} verify_s={verify_s:.3} blake3={}",
            multilinear::whir_hash::WHIR_HASH_NAME,
            multilinear::whir_hash::WHIR_DIGEST_BYTES,
            bytes.len(),
            &blake3::hash(&bytes).to_hex()[..16]
        );
        // One tampered byte in a root is refused (the hash is load-bearing).
        let mut bad = proof.clone();
        let tampered = tamper_first_root(&mut bad);
        if tampered {
            assert!(
                !verify(&bad, &elf, &format),
                "{name}: a tampered root is refused"
            );
        }
        println!("B2H program={name} tampered_root_refused={tampered}");
    }
}

/// Flip one byte of the first root, if the proof has one.
fn tamper_first_root(proof: &mut BlockWhirProof) -> bool {
    match proof.proof.roots.first_mut() {
        Some(root) => {
            root[0] ^= 1;
            true
        }
        None => false,
    }
}
