//! The levels driver's pluggable base ([`super::prove_levels_with_base`]): words fed in for groups
//! this process did not hand over (what a pair's coordinator does with its worker's groups) make
//! the same fixed file as the one-machine run, and words made under another plan are refused.
//!
//! Box tier, at the PRODUCTION posture with a card (`--features cuda`, without `test-security`):
//! route 2's fixed chain is built for the production base (at the test posture its level 1
//! refuses the base's paths, "route 2 chain: round 0's path"), so no identity list that builds
//! with `test-security` can run it. It proves a real ethrex block on the fixed chain three times
//! in one process, under `LAMBDA_VM_DETERMINISTIC_GRIND=1 LAMBDA_VM_FIXED_TRACE_HASH=1`. The guest is `LAMBDA_VM_TEST_CLUSTER_ETHREX_ELF` (default: the repository's built
//! `executor/program_artifacts/rust/ethrex.elf`), the block `LAMBDA_VM_TEST_CLUSTER_ETHREX_INPUT`
//! (default: `executor/tests/ethrex_10_transfers.bin`). It installs the process format, so it runs
//! only in a process of its own (`DEFAULT_BLOCK_CHILD`, as the default prover's tests).

use super::{
    BaseDone, BaseSinks, FixedRequest, LevelsSteps, fixed_file_of, fixed_level_plan,
    one_machine_base, prove_levels_with_base,
};
use crate::block_whir::{BlockFormat, BlockOptions, BlockStamps, BlockWhirProof};
use crate::lfm::last_level::ProofCompression;
use crate::lfm::whir_block::WhirBlockPlan;

type OneMachine = (BlockWhirProof, BlockStamps);

/// How the test's base hands level 1 its groups.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Feeding {
    /// Every group through `on_group` (the one-machine base as it is).
    Own,
    /// Odd groups' words made by the test under its own plan (a worker's part) and fed in, the
    /// front fed in at the first opening, even groups through `on_group`.
    OddFed,
    /// As [`Feeding::OddFed`], group 1's words named under another plan's id.
    OddFedWrongPlan,
}

fn repo_path(rel: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join(rel)
}

/// The block's fixed file, its level-1 arena landed as `feeding` says.
fn fixed_file(elf: &[u8], input: &[u8], feeding: Feeding) -> Result<Vec<u8>, String> {
    let compression = ProofCompression::Four;
    let format = BlockFormat::DEFAULT;
    crate::zf_format::ZfFormat::install(format.zf)?;
    let base_options = crate::lfm::proof::block_base_options_under(&format.zf);
    let options = BlockOptions::production();
    let program: crate::block_whir::BlockProgram<'_> = elf.into();
    let steps = LevelsSteps {
        stop: compression.stop(),
        beside: true,
        build_beside: true,
        greedy_lean_tail: false,
        last: compression.last(),
        stream_wrap: true,
        fixed: FixedRequest::Require,
        catalog: None,
    };
    let over = prove_levels_with_base(
        program,
        &base_options,
        &format,
        steps,
        |sinks: BaseSinks<'_>| -> Result<BaseDone<OneMachine>, String> {
            if feeding == Feeding::Own {
                return one_machine_base(program, input, &base_options, &format, &options, sinks);
            }
            // The test's worker: the plan derived from the final statement by the one decision
            // level 1 makes, then each odd group's words made under it and fed in.
            let plan: std::sync::OnceLock<WhirBlockPlan> = std::sync::OnceLock::new();
            let observe = |statement: crate::block_whir::BlockStatement<'_>,
                           roots: &[crate::block_whir::PreparedRoots]| {
                let derived = fixed_level_plan(
                    program,
                    &base_options,
                    &format,
                    statement,
                    roots,
                    FixedRequest::Require,
                )
                .expect("the test's worker derives the fixed plan");
                let _ = plan.set(derived);
                (sinks.observe)(statement, roots);
            };
            let fronted = std::sync::atomic::AtomicBool::new(false);
            let on_group = |opened: stark::multilinear_block::GroupOpened<'_, _, _>| {
                if !fronted.swap(true, std::sync::atomic::Ordering::AcqRel) {
                    sinks
                        .feed
                        .front(opened.roots.to_vec(), opened.commit_ood.to_vec());
                }
                if opened.group % 2 == 0 {
                    (sinks.on_group)(opened);
                    return;
                }
                let plan = plan
                    .get()
                    .expect("the statement is stated before any opening");
                let words = crate::lfm::whir_block::group_arena_words(
                    plan,
                    opened.group,
                    opened.argue,
                    opened.local,
                    opened.opening,
                    opened.prepared,
                )
                .expect("the test's worker makes a group's words");
                let mut id = *plan.id();
                if feeding == Feeding::OddFedWrongPlan && opened.group == 1 {
                    id[0] ^= 1;
                }
                sinks.feed.words(id, opened.group, words);
            };
            one_machine_base(
                program,
                input,
                &base_options,
                &format,
                &options,
                BaseSinks {
                    observe: &observe,
                    observe_early: None,
                    on_group: &on_group,
                    feed: sinks.feed,
                },
            )
        },
    )?;
    if !over.plan.r2_fixed() {
        return Err("the block did not prove on the fixed chain".into());
    }
    fixed_file_of(
        &over.plan,
        &over.base.0.statement().to_owned(),
        &over.levels,
        &over.proofs,
        compression,
    )
}

/// ★ Box tier: the same block's fixed file, every group handed over by phase B, then the odd
/// groups' words fed in as a pair's worker's would be: the same bytes. Then words named under
/// another plan: refused by name before level 1 is proved.
#[test]
#[ignore = "proves a real ethrex block on the fixed chain three times; box tier at production, deterministic grind"]
fn words_fed_for_half_the_groups_make_the_one_machine_fixed_file() {
    assert!(
        std::env::var_os(super::DEFAULT_BLOCK_CHILD_ENV).is_some(),
        "installs the process format: run alone with {}=1",
        super::DEFAULT_BLOCK_CHILD_ENV
    );
    let elf_path = std::env::var_os("LAMBDA_VM_TEST_CLUSTER_ETHREX_ELF").map_or_else(
        || repo_path("executor/program_artifacts/rust/ethrex.elf"),
        std::path::PathBuf::from,
    );
    let input_path = std::env::var_os("LAMBDA_VM_TEST_CLUSTER_ETHREX_INPUT").map_or_else(
        || repo_path("executor/tests/ethrex_10_transfers.bin"),
        std::path::PathBuf::from,
    );
    let elf = std::fs::read(&elf_path).unwrap_or_else(|e| panic!("{elf_path:?}: {e}"));
    let input = std::fs::read(&input_path).unwrap_or_else(|e| panic!("{input_path:?}: {e}"));
    let own = fixed_file(&elf, &input, Feeding::Own).expect("the one-machine fixed file");
    let fed = fixed_file(&elf, &input, Feeding::OddFed).expect("the fed fixed file");
    println!(
        "R2 FEED IDENTITY: {} · own {} B · fed {} B",
        if own == fed { "SAME" } else { "DIFFERENT" },
        own.len(),
        fed.len()
    );
    assert!(own == fed, "words fed in for the odd groups moved the file");
    let refused = fixed_file(&elf, &input, Feeding::OddFedWrongPlan)
        .expect_err("words under another plan are refused");
    println!("R2 FEED WRONG PLAN: refused ({refused})");
    assert!(
        refused.contains("level-1 words were made under plan"),
        "refused for another reason: {refused}"
    );
}
