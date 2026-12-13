//! BLAKE2b's tables on a block (`tables::blake2b`, kind 11, and
//! `tables::blake2b_round`, kind 12): a block that makes ECALL −6 proves and
//! verifies under the word memory format, streamed and from a windowed build,
//! with the round tables at the producer's cut and at a test's cut of 32 rows
//! (a 70-round call across three round tables), and commits the executor's
//! compressions. With kind 12 left out the call rows' chains have no rounds
//! and only the bus balance refuses it; with kind 11 left out the statement
//! names kind 12 without kind 11 and is refused by name.

use crate::block_whir::{
    self, BlockFormat, BlockWhirProof, Deviations, prove_block_whir_with, verify_block_whir,
};
use crate::call_tables::CallTable;
use crate::tables::MaxRowsConfig;
use crate::test_utils::asm_elf_bytes;
use executor::blake2::Block;
use stark::multilinear_table::batched::VerifierChecks;
use stark::proof::options::ProofOptions;

fn words_format() -> BlockFormat {
    BlockFormat::production().with_page_run(0)
}

fn options() -> crate::block_whir::BlockOptions {
    super::block_whir_tests::streamed(MaxRowsConfig::small(), 3, 9)
}

/// The tests' deviations: the BLAKE2B_ROUND admission reads no host (a host
/// under the base's 32 GiB would refuse every block with a round); its own
/// edges are `tables::blake2b_tests`'.
fn deviations() -> Deviations {
    Deviations {
        blake2b_admission_target: Some(u64::MAX),
        ..Deviations::default()
    }
}

/// Whether the verifier takes `proof` under `checks`.
fn verdict(proof: &BlockWhirProof, elf: &[u8], checks: VerifierChecks) -> bool {
    matches!(
        block_whir::verify_block_whir_traced(
            proof,
            elf,
            &ProofOptions::default_test_options(),
            &words_format(),
            checks,
        ),
        Ok(Ok(()))
    )
}

/// `test_blake2b.s`'s five blocks, as the program lays them out.
fn blocks() -> Vec<Block> {
    let mut h = executor::blake2::IV;
    h[0] ^= 0x0101_0040;
    let mut m = [0u64; 16];
    m[0] = 0x636261;
    let abc = |rounds, f| Block {
        h,
        m,
        t: [3, 0],
        rounds,
        f,
    };
    let mut m2 = m;
    m2[5] = 0x1122_3344_5566_7788;
    m2[15] = 0xfedc_ba98_7654_3210;
    vec![
        abc(12, 1),
        abc(0, 1),
        abc(12, 0),
        abc(1, 1),
        Block {
            h,
            m: m2,
            t: [128, 0x0102_0304_0506_0708],
            rounds: 70,
            f: 1,
        },
    ]
}

/// The committed bytes: each block with h replaced by its compression.
fn compressed() -> Vec<u8> {
    blocks()
        .into_iter()
        .flat_map(|b| {
            let mut w = b.words();
            w[..8].copy_from_slice(&b.result());
            w
        })
        .flat_map(u64::to_le_bytes)
        .collect()
}

/// ★ A block of BLAKE2b calls proves and verifies, streamed, at the
/// producer's cut (one round table for 95 rounds) and at a cut of 32 rows
/// (three round tables, the 70-round call across two cuts); its public
/// output is the executor's compressions (EIP-152's vector 5 among them).
#[test]
fn a_blake2b_block_proves_and_verifies() {
    let elf = asm_elf_bytes("test_blake2b");
    let test = ProofOptions::default_test_options();
    let out = compressed();
    assert_eq!(
        &out[..8],
        &[0xba, 0x80, 0xa5, 0x3f, 0x98, 0x1c, 0x4d, 0x0d],
        "EIP-152's vector 5"
    );
    for (cut, round_tables) in [(None, 1u64), (Some(32), 3)] {
        let deviations = Deviations {
            blake2b_round_cut: cut,
            ..deviations()
        };
        let (proof, _) =
            prove_block_whir_with(&elf, &[], &test, &words_format(), &options(), &deviations)
                .expect("the block proves");
        assert_eq!(
            proof.call_tables,
            vec![
                [CallTable::Blake2b.id(), 1],
                [CallTable::Blake2bRound.id(), round_tables],
            ],
            "cut {cut:?}"
        );
        assert_eq!(proof.public_output, out, "cut {cut:?}");
        assert!(
            verify_block_whir(&proof, &elf, &test, &words_format()).unwrap_or(false),
            "cut {cut:?}"
        );
    }
}

/// ★ From a windowed build: the honest block verifies; with BLAKE2B_ROUND
/// left out only the bus balance refuses it (the calls' chains have no
/// rounds); with BLAKE2B left out the statement names kind 12 without kind
/// 11 and the verifier refuses it.
#[test]
fn a_blake2b_block_needs_both_kinds() {
    let elf = asm_elf_bytes("test_blake2b");
    let test = ProofOptions::default_test_options();
    let program = executor::elf::Elf::load(&elf).expect("the ELF loads");
    let built = |left_out: &[CallTable]| {
        let mut traces = super::bn254_block_tests::windowed_build(&elf);
        traces
            .call_tables
            .retain(|(kind, _)| !left_out.contains(kind));
        let mut stamps = block_whir::BlockStamps::default();
        block_whir::prove_traces(
            &program,
            &elf,
            &mut traces,
            &test,
            &words_format(),
            &options(),
            &deviations(),
            true,
            &|_, _| {},
            &mut stamps,
        )
    };
    let windowed = built(&[]).expect("the build proves");
    assert_eq!(
        windowed.call_tables,
        vec![
            [CallTable::Blake2b.id(), 1],
            [CallTable::Blake2bRound.id(), 1]
        ]
    );
    assert_eq!(windowed.public_output, compressed());
    assert!(verdict(&windowed, &elf, VerifierChecks::ALL));
    let no_rounds = built(&[CallTable::Blake2bRound]).expect("the forger proves");
    assert!(!verdict(&no_rounds, &elf, VerifierChecks::ALL));
    let unbalanced = VerifierChecks {
        balance: false,
        ..VerifierChecks::ALL
    };
    assert!(
        verdict(&no_rounds, &elf, unbalanced),
        "only the balance refuses"
    );
    match built(&[CallTable::Blake2b]) {
        Err(e) => assert!(
            e.to_string()
                .contains("BLAKE2B_ROUND is stated without BLAKE2B"),
            "{e}"
        ),
        Ok(proof) => assert!(!verdict(&proof, &elf, VerifierChecks::ALL)),
    }
}

/// The windowed build of `test_blake2b` proved with the kinds `left_out`
/// dropped from its traces (the forger of [`a_blake2b_block_needs_both_kinds`]).
fn windowed_proof(elf: &[u8], left_out: &[CallTable]) -> BlockWhirProof {
    let test = ProofOptions::default_test_options();
    let program = executor::elf::Elf::load(elf).expect("the ELF loads");
    let mut traces = super::bn254_block_tests::windowed_build(elf);
    traces
        .call_tables
        .retain(|(kind, _)| !left_out.contains(kind));
    let mut stamps = block_whir::BlockStamps::default();
    block_whir::prove_traces(
        &program,
        elf,
        &mut traces,
        &test,
        &words_format(),
        &options(),
        &deviations(),
        true,
        &|_, _| {},
        &mut stamps,
    )
    .expect("the build proves")
}

/// ★ Level 1 (the recursion's closed program) refuses the base proof whose
/// BLAKE2B_ROUND tables were left out — the forger only the bus balance
/// refuses at the base — and the refusal is the bus closure itself: the honest
/// twin of the same block executes; the forger's leaf WITHOUT the closure (the
/// carrier leaf, every other check of level 1 kept) executes and publishes a
/// nonzero bus share; the closed program, which asserts that share zero,
/// refuses it.
#[test]
fn level_1_refuses_the_no_rounds_forger_at_the_bus_closure() {
    use crate::lfm::executor::execute;
    use crate::lfm::whir_block::{LeafChecks, block_leaf_arena, leaf_program_with};
    use crate::lfm::word::word_as_ext;
    use crate::tables::types::FEE;
    let elf = asm_elf_bytes("test_blake2b");
    let test = ProofOptions::default_test_options();
    let plan_of = |p: &BlockWhirProof| {
        crate::lfm::levels::level_plan(&elf, &test, &words_format(), p.statement(), None)
            .expect("the level plan derives")
    };
    let honest = windowed_proof(&elf, &[]);
    assert!(verdict(&honest, &elf, VerifierChecks::ALL));
    let plan = plan_of(&honest);
    let closed = plan.closed_block_program().expect("level 1 emits");
    let arena = block_leaf_arena(&plan, &honest, 0).expect("the honest arena");
    execute(&closed, &arena).expect("level 1 accepts the honest block");

    let forger = windowed_proof(&elf, &[CallTable::Blake2bRound]);
    assert_eq!(forger.call_tables, vec![[CallTable::Blake2b.id(), 1]]);
    let plan = plan_of(&forger);
    let arena = block_leaf_arena(&plan, &forger, 0).expect("the forger's arena");
    let open = leaf_program_with(&plan, 0, LeafChecks::ALL).expect("the open leaf emits");
    let words = execute(&open, &arena).expect("every check but the closure passes");
    let words: Vec<_> = words.public_words.iter().map(|(_, w)| *w).collect();
    let share = word_as_ext(&words[plan.child_layout().sum()]).expect("an extension word");
    assert_ne!(share, FEE::zero(), "the forger's bus share is not zero");
    let closed = plan.closed_block_program().expect("level 1 emits");
    let refused = execute(&closed, &arena);
    assert!(
        refused.is_err(),
        "level 1 refuses the forger at the bus closure"
    );
    println!("LEVEL 1 NO-ROUNDS FORGER: {:?}", refused.err());
}

/// ★ A statement past the BLAKE2b caps, through a FULL verify of a real proof
/// (statement edited, the verifier re-binds it), is refused by name, and by
/// the frame — which reads the statement alone, before any root: 1,025
/// round tables, 65 call tables, a 2^19-row round table, a 2^17-row call
/// table.
#[test]
fn a_statement_past_the_blake2b_caps_is_refused_by_name_in_a_full_verify() {
    let elf = asm_elf_bytes("test_blake2b");
    let test = ProofOptions::default_test_options();
    let honest = windowed_proof(&elf, &[]);
    assert!(verify_block_whir(&honest, &elf, &test, &words_format()).unwrap_or(false));
    let frame = block_whir::block_frame(honest.statement(), &elf, &test, &words_format())
        .expect("the honest frame");
    let names: Vec<String> = frame
        .airs
        .air_refs()
        .iter()
        .map(|a| a.name().to_string())
        .collect();
    let at = |name: &str| names.iter().position(|n| n == name).expect(name);
    let (calls, rounds) = (CallTable::Blake2b.id(), CallTable::Blake2bRound.id());
    type Edit = Box<dyn Fn(&mut BlockWhirProof)>;
    let (round0, call0) = (at("BLAKE2B_ROUND[0]"), at("BLAKE2B[0]"));
    let cases: [(Edit, &str); 4] = [
        (
            Box::new(move |p| p.call_tables = vec![[calls, 1], [rounds, 1025]]),
            "BLAKE2B_ROUND count is 1025 — a block takes at most 1024",
        ),
        (
            Box::new(move |p| p.call_tables = vec![[calls, 65], [rounds, 1]]),
            "BLAKE2B count is 65 — a block takes at most 64",
        ),
        (
            Box::new(move |p| p.table_num_vars[round0] = 19),
            "BLAKE2B_ROUND[0] states 2^19 rows — a block takes at most 2^18",
        ),
        (
            Box::new(move |p| p.table_num_vars[call0] = 17),
            "BLAKE2B[0] states 2^17 rows — a block takes at most 2^16",
        ),
    ];
    for (edit, why) in cases {
        let mut p = honest.clone();
        edit(&mut p);
        match block_whir::block_frame(p.statement(), &elf, &test, &words_format()) {
            Err(crate::Error::InvalidTableCounts(e)) => assert_eq!(e, why),
            Err(other) => panic!("{why}: {other:?}"),
            Ok(_) => panic!("{why}: the frame derives"),
        }
        match verify_block_whir(&p, &elf, &test, &words_format()) {
            Err(crate::Error::InvalidTableCounts(e)) => assert_eq!(e, why),
            other => panic!("{why}: {other:?}"),
        }
    }
}

/// ★ A real proof at a cut of 32 rows (three round tables) with kind 12
/// understated by one is refused: the count alone, and the count with one
/// round table's height dropped from the statement; a round table moved to
/// another group is refused too.
#[test]
fn an_understated_round_count_or_a_moved_round_table_is_refused() {
    let elf = asm_elf_bytes("test_blake2b");
    let test = ProofOptions::default_test_options();
    let deviations = Deviations {
        blake2b_round_cut: Some(32),
        ..deviations()
    };
    let (honest, _) =
        prove_block_whir_with(&elf, &[], &test, &words_format(), &options(), &deviations)
            .expect("the block proves");
    let (calls, rounds) = (CallTable::Blake2b.id(), CallTable::Blake2bRound.id());
    assert_eq!(honest.call_tables, vec![[calls, 1], [rounds, 3]]);
    assert!(verify_block_whir(&honest, &elf, &test, &words_format()).unwrap_or(false));
    let frame = block_whir::block_frame(honest.statement(), &elf, &test, &words_format())
        .expect("the honest frame");
    let names: Vec<String> = frame
        .airs
        .air_refs()
        .iter()
        .map(|a| a.name().to_string())
        .collect();
    let last_round = names
        .iter()
        .position(|n| n == "BLAKE2B_ROUND[2]")
        .expect("three round tables");
    let refused =
        |p: &BlockWhirProof| !verify_block_whir(p, &elf, &test, &words_format()).unwrap_or(false);

    let mut p = honest.clone();
    p.call_tables = vec![[calls, 1], [rounds, 2]];
    assert!(refused(&p), "kind 12 understated by one");

    let mut p = honest.clone();
    p.call_tables = vec![[calls, 1], [rounds, 2]];
    p.table_num_vars.remove(last_round);
    assert!(refused(&p), "kind 12 understated, a table's height dropped");

    let g = honest
        .groups
        .iter()
        .position(|g| g.contains(&(last_round as u32)))
        .expect("the round table's group");
    // This small block packs one group: the table moves to a new group of its
    // own (with two groups or more it would move to the next).
    let mut p = honest.clone();
    p.groups[g].retain(|&t| t != last_round as u32);
    match (0..honest.groups.len()).find(|&o| o != g) {
        Some(o) => p.groups[o].push(last_round as u32),
        None => p.groups.push(vec![last_round as u32]),
    }
    assert!(refused(&p), "a round table moved out of group {g}");
}

/// The word format on a stack of 2^10 cells: every BLAKE2b table is past it,
/// so each is a group of its own (a table past the stack is never split).
fn split_format() -> BlockFormat {
    let mut format = words_format();
    format.zf.whir_stack = multilinear::whir_chain::StackVars::new(10).expect("a valid stack");
    format.max_groups = block_whir::BLOCK_MAX_GROUPS;
    format
}

/// ★ A call whose rounds cross proof groups. Under a small stack the call
/// table and the three round tables (a cut of 32 rows; the 70-round call is
/// in all three) are in four different groups, asserted from the proof's own
/// partition; the honest block verifies at the base and at level 1 (the
/// recursion's closed program executes on it). The control leaves the middle
/// round table out of the same build: its statement is well formed (one call
/// table, two round tables), every check but the block-wide bus balance takes
/// it and the balance refuses it at the base, and level 1's closed program
/// refuses it too (where in level 1 is not isolated here; the no-rounds
/// forger's test isolates the closure). So what holds a call's rounds
/// together across groups is the one balance over every group, and it is
/// load-bearing.
#[test]
fn a_call_across_proof_groups_proves_and_verifies_and_its_missing_table_is_refused() {
    use crate::lfm::executor::execute;
    use crate::lfm::whir_block::block_leaf_arena;
    let elf = asm_elf_bytes("test_blake2b");
    let test = ProofOptions::default_test_options();
    let format = split_format();
    let program = executor::elf::Elf::load(&elf).expect("the ELF loads");
    let (calls, rounds) = (CallTable::Blake2b.id(), CallTable::Blake2bRound.id());
    let prove = |left_out: Option<usize>| {
        let mut traces = super::bn254_block_tests::windowed_build_round_cut(&elf, 32);
        if let Some(t) = left_out {
            for (kind, tables) in &mut traces.call_tables {
                if *kind == CallTable::Blake2bRound {
                    assert_eq!(tables.len(), 3, "three round tables at the cut");
                    tables.remove(t);
                }
            }
        }
        let mut stamps = block_whir::BlockStamps::default();
        block_whir::prove_traces(
            &program,
            &elf,
            &mut traces,
            &test,
            &format,
            &options(),
            &deviations(),
            true,
            &|_, _| {},
            &mut stamps,
        )
        .expect("the build proves")
    };
    let takes = |proof: &BlockWhirProof, checks: VerifierChecks| {
        matches!(
            block_whir::verify_block_whir_traced(proof, &elf, &test, &format, checks),
            Ok(Ok(()))
        )
    };
    // The group of each named table, from the proof's partition.
    let groups_of = |proof: &BlockWhirProof, tables: &[&str]| -> Vec<usize> {
        let frame =
            block_whir::block_frame(proof.statement(), &elf, &test, &format).expect("the frame");
        let names: Vec<String> = frame
            .airs
            .air_refs()
            .iter()
            .map(|a| a.name().to_string())
            .collect();
        tables
            .iter()
            .map(|table| {
                let t = names.iter().position(|n| n == table).expect("the table") as u32;
                proof
                    .groups
                    .iter()
                    .position(|g| g.contains(&t))
                    .expect("the table's group")
            })
            .collect()
    };
    let level_1 = |proof: &BlockWhirProof| {
        let plan = crate::lfm::levels::level_plan(&elf, &test, &format, proof.statement(), None)
            .expect("the level plan derives");
        let closed = plan.closed_block_program().expect("level 1 emits");
        let arena = block_leaf_arena(&plan, proof, 0).expect("the arena");
        execute(&closed, &arena).map(|_| ())
    };

    let honest = prove(None);
    assert_eq!(honest.call_tables, vec![[calls, 1], [rounds, 3]]);
    assert_eq!(honest.public_output, compressed());
    let mut groups = groups_of(
        &honest,
        &[
            "BLAKE2B[0]",
            "BLAKE2B_ROUND[0]",
            "BLAKE2B_ROUND[1]",
            "BLAKE2B_ROUND[2]",
        ],
    );
    println!("BLAKE2B GROUPS: {groups:?} of {}", honest.groups.len());
    groups.sort_unstable();
    groups.dedup();
    assert_eq!(groups.len(), 4, "four tables in four groups: {groups:?}");
    assert!(takes(&honest, VerifierChecks::ALL), "the base verifies");
    level_1(&honest).expect("level 1 accepts the honest block");

    let forger = prove(Some(1));
    assert_eq!(forger.call_tables, vec![[calls, 1], [rounds, 2]]);
    let mut groups = groups_of(
        &forger,
        &["BLAKE2B[0]", "BLAKE2B_ROUND[0]", "BLAKE2B_ROUND[1]"],
    );
    groups.sort_unstable();
    groups.dedup();
    assert_eq!(groups.len(), 3, "three tables in three groups: {groups:?}");
    assert!(!takes(&forger, VerifierChecks::ALL), "the base refuses");
    let unbalanced = VerifierChecks {
        balance: false,
        ..VerifierChecks::ALL
    };
    assert!(takes(&forger, unbalanced), "only the balance refuses");
    let refused = level_1(&forger);
    assert!(refused.is_err(), "level 1 refuses the forger");
    println!("LEVEL 1 MISSING ROUND TABLE: {:?}", refused.err());
}

/// ★ A block whose BLAKE2b calls all make zero rounds (EIP-152's vector 4,
/// with f = 1 and f = 0) states BLAKE2B alone, no BLAKE2B_ROUND, proves and
/// verifies, and commits the executor's compressions.
#[test]
fn a_block_of_zero_round_calls_proves_and_verifies_without_round_tables() {
    let elf = asm_elf_bytes("test_blake2b_zero");
    let test = ProofOptions::default_test_options();
    let mut h = executor::blake2::IV;
    h[0] ^= 0x0101_0040;
    let mut m = [0u64; 16];
    m[0] = 0x636261;
    let out: Vec<u8> = [1, 0]
        .into_iter()
        .flat_map(|f| {
            let b = Block {
                h,
                m,
                t: [3, 0],
                rounds: 0,
                f,
            };
            let mut w = b.words();
            w[..8].copy_from_slice(&b.result());
            w
        })
        .flat_map(u64::to_le_bytes)
        .collect();
    let (proof, _) =
        prove_block_whir_with(&elf, &[], &test, &words_format(), &options(), &deviations())
            .expect("the block proves");
    assert_eq!(proof.call_tables, vec![[CallTable::Blake2b.id(), 1]]);
    assert_eq!(proof.public_output, out);
    assert!(verify_block_whir(&proof, &elf, &test, &words_format()).unwrap_or(false));
}
