//! Block base observers and the shared leaf compiler, witnesses and checks.

use crate::block_whir::{
    self, BlockFormat, BlockOptions, BlockWhirProof, prove_block_whir, verify_block_whir,
};
use crate::hash_pin::{BlockFamily, ProofFamily};
use crate::tables::MaxRowsConfig;
use crate::tables::types::{FE, FEE};
use crate::test_utils::E as FEE_FIELD;
use crate::test_utils::asm_elf_bytes;
use crate::zf_format::ZfFormat;
use multilinear::whir_chain::{ArgueFormat, StackVars};
use stark::proof::options::ProofOptions;

use super::builder::LfmBuilder;
use super::compiler::compile;
use super::executor::execute;
use super::whir_block::{
    BlockPartition, LeafChecks, WhirBlockPlan, block_leaf_arena, emit_share, group_arena_words,
    id_words, leaf_arena, leaf_program_with, out_halves, partition_groups,
};
use super::word::{LfmWord, base_word, word_as_ext};

/// A stack of 2^10 and two polynomials a group: a small program spans several
/// groups, which is the block's shape at a size a test can prove.
pub(super) fn small_format() -> BlockFormat {
    let mut zf = ZfFormat::DEFAULT;
    zf.whir_stack = StackVars::new(10).expect("a valid stack");
    BlockFormat {
        zf,
        group_polys: 2,
        b3_rounds: crate::block_whir::B3Rounds::Fri,
        max_groups: block_whir::BLOCK_MAX_GROUPS,
        prepared: true,
        argue: ArgueFormat::PerTable,
        group: multilinear::whir_chain::GroupFold::PerPoly,

        leaf_query: crate::lfm::whir_chain::LeafQuery::V1,
        keccak_rnd: crate::tables::keccak_rnd::KeccakRndForm::Full,
        memw_aligned: crate::tables::memw_aligned::MemwAlignedOrder::Lt,
        registers: crate::tables::register::RegisterFormat::Tokens32,
        memory: crate::tables::fused_memory::MemoryFormat::Split,
        ecdas: crate::tables::ecdas::EcdasForm::Bytes,
        page_run_log2: 0,
    }
}

/// `format` at blowup 4, for the tests whose blocks the leaf planner holds to a
/// leaf's rows. The test format's 2^10 stack makes a lone wide table (BITWISE's
/// 21 columns of 2^20 rows are 21 polynomials on their own), whose leaf rows at
/// blowup 2 pass a leaf's room: a shape production's 2^27 stack cannot form.
/// These tests check the leaves' and the tree's mechanics, which the rate does
/// not change.
pub(super) fn at_blowup_4(format: BlockFormat) -> BlockFormat {
    BlockFormat {
        zf: ZfFormat {
            whir_blowup: 4,
            ..format.zf
        },
        ..format
    }
}

pub(super) fn small_block(name: &str, format: &BlockFormat) -> (Vec<u8>, BlockWhirProof) {
    small_block_at(name, format, block_whir::BLOCK_ECDAS_ROWS_LOG2)
}

/// [`small_block`] with ECDAS cut at 2^`ecdas_rows_log2` rows.
fn small_block_at(
    name: &str,
    format: &BlockFormat,
    ecdas_rows_log2: usize,
) -> (Vec<u8>, BlockWhirProof) {
    small_block_cut(name, format, |o| o.ecdas_rows_log2 = ecdas_rows_log2)
}

/// The small blocks' options: every chunked table cut small, every table packed
/// on a card, the rest laid out in waves of 1 MiB.
pub(super) fn small_block_options() -> BlockOptions {
    BlockOptions {
        max_rows: MaxRowsConfig::small(),
        keccak_rnd_rows_log2: 3,
        ecdas_rows_log2: block_whir::BLOCK_ECDAS_ROWS_LOG2,
        keccak_rows_log2: block_whir::BLOCK_KECCAK_ROWS_LOG2,
        ecsm_rows_log2: block_whir::BLOCK_ECSM_ROWS_LOG2,
        copy_rows_log2: block_whir::BLOCK_COPY_ROWS_LOG2,
        drop_levels: multilinear::whir_commit::TreeDrop::uniform(3),
        window_log2: None,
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

/// [`small_block`] with its options changed by `cut` (the chunked tables'
/// heights).
fn small_block_cut(
    name: &str,
    format: &BlockFormat,
    cut: impl FnOnce(&mut BlockOptions),
) -> (Vec<u8>, BlockWhirProof) {
    let elf = asm_elf_bytes(name);
    let opts = ProofOptions::default_test_options();
    let mut options = small_block_options();
    cut(&mut options);
    let proof = prove_block_whir(&elf, &[], &opts, format, &options)
        .expect("the block proves")
        .0;
    assert!(
        verify_block_whir(&proof, &elf, &opts, format).expect("verify runs"),
        "the host verifier accepts the block"
    );
    (elf, proof)
}

pub(super) fn plan_of<L>(
    elf: &[u8],
    proof: &BlockWhirProof<L>,
    format: &BlockFormat,
    leaves: Option<usize>,
) -> WhirBlockPlan {
    WhirBlockPlan::derive(
        elf,
        &ProofOptions::default_test_options(),
        format,
        proof.statement(),
        leaves,
    )
    .expect("the plan derives")
}

/// Leaf `k` executed over the proof's arena: its published words, or why it
/// did not execute.
fn run_leaf(
    plan: &WhirBlockPlan,
    proof: &BlockWhirProof,
    k: usize,
    checks: LeafChecks,
) -> Result<Vec<LfmWord>, String> {
    let program = leaf_program_with(plan, k, checks)?;
    let arenas = block_leaf_arena(plan, proof, k)?;
    assert_eq!(
        program.arena_schema.lens,
        vec![arenas[0].len() as u32],
        "the leaf hints exactly the words its arena holds"
    );
    execute(
        &program,
        &arenas,
        &program.hasher(<BlockFamily as ProofFamily>::SOCKET),
    )
    .map(|e| e.public_words.iter().map(|(_, w)| *w).collect())
    .map_err(|e| format!("{e:?}"))
}

fn leaves_words(plan: &WhirBlockPlan, proof: &BlockWhirProof) -> Vec<Vec<LfmWord>> {
    (0..plan.partition().num_leaves())
        .map(|k| run_leaf(plan, proof, k, LeafChecks::ALL).expect("an honest leaf executes"))
        .collect()
}

fn ext_of(word: &LfmWord) -> FEE {
    word_as_ext(word).expect("an extension word")
}

struct ObservedGroup {
    group: usize,
    roots: Vec<multilinear::whir_commit::Commitment>,
    /// Every carried polynomial's commit-time answer, in root order.
    commit_ood: Vec<crate::tables::types::FEE>,
    tables: Vec<stark::multilinear_table::TableProof<crate::tables::types::GoldilocksExtension>>,
    argue:
        Option<stark::multilinear_table::BatchedArgue<crate::tables::types::GoldilocksExtension>>,
    /// The group's local argue under local lookups (empty for a group with
    /// none), or `None`.
    local: Option<
        stark::multilinear_table::batched::LocalArgue<crate::tables::types::GoldilocksExtension>,
    >,
    opening: multilinear::stacked_eval::StackedProof<
        crate::tables::types::GoldilocksField,
        crate::tables::types::GoldilocksExtension,
    >,
    prepared: Option<
        multilinear::stacked_eval::StackedProof<
            crate::tables::types::GoldilocksField,
            crate::tables::types::GoldilocksExtension,
        >,
    >,
}

/// ★ What phase B hands over as each group's opening ends is the finished
/// proof's share of that group: built from the observer's groups alone, every
/// leaf's arena is the one the proof gives, under both argue formats, for a
/// streamed block (the production path).
///
/// At blowup 4 ([`at_blowup_4`]): the test format's small stack makes a lone
/// wide table that production cannot form, and at blowup 2 its leaf rows
/// pass a leaf's room. The lean arm stays at blowup 2, the shipped rate: the
/// lean leaf holds the format's widest groups at 0.821 (BITWISE) and 0.802
/// (CPU) of a leaf (`leaf_room_small_format_census`), so a rise past a leaf
/// refuses here first.
#[test]
#[ignore = "proves small blocks; box tier"]
fn the_groups_phase_b_hands_over_build_every_leafs_arena() {
    for (format, name) in [
        (at_blowup_4(small_format()), "all_instructions_64"),
        (at_blowup_4(small_batched()), "all_instructions_64"),
        (at_blowup_4(small_batched()), "test_keccak"),
        // At blowup 2, the shipped rate: the lean leaf holds this format's
        // widest groups (0.82 of a leaf), where V1's do not.
        (lean_format(small_format()), "all_instructions_64"),
    ] {
        let elf = asm_elf_bytes(name);
        let opts = ProofOptions::default_test_options();
        let mut options = BlockOptions::production();
        options.max_rows = MaxRowsConfig::small();
        options.keccak_rnd_rows_log2 = 3;
        options.drop_levels = multilinear::whir_commit::TreeDrop::uniform(3);
        options.window_log2 = Some(4);
        options.narrow = stark::multilinear_block::Narrowing::Card { min_cells: 0 };
        let seen = std::sync::Mutex::new(Vec::<ObservedGroup>::new());
        let on_group = |opened: stark::multilinear_block::GroupOpened<'_, _, _>| {
            seen.lock().expect("lock").push(ObservedGroup {
                group: opened.group,
                roots: opened.roots.to_vec(),
                commit_ood: opened.commit_ood.to_vec(),
                tables: opened.tables.to_vec(),
                argue: opened.argue.cloned(),
                local: opened.local.cloned(),
                opening: opened.opening.clone(),
                prepared: opened.prepared.cloned(),
            });
        };
        let (proof, _) = block_whir::prove_block_whir_observed_groups(
            &elf,
            &[],
            &opts,
            &format,
            &options,
            &|_, _| {},
            &on_group,
        )
        .expect("the block proves");
        let seen = seen.into_inner().expect("lock");
        assert_eq!(
            seen.len(),
            proof.groups.len(),
            "{name}: one hand-over a group"
        );
        assert!(
            seen.iter().enumerate().all(|(g, m)| m.group == g),
            "{name}: the groups in order"
        );
        let plan = plan_of(&elf, &proof, &format, None);
        let words: Vec<Vec<LfmWord>> = seen
            .iter()
            .map(|m| {
                group_arena_words(
                    &plan,
                    m.group,
                    &m.tables,
                    m.argue.as_ref(),
                    m.local.as_ref(),
                    &m.opening,
                    m.prepared.as_ref(),
                )
                .expect("the group's words")
            })
            .collect();
        for k in 0..plan.partition().num_leaves() {
            let streamed = leaf_arena(
                &seen[0].roots,
                &seen[0].commit_ood,
                plan.partition()
                    .leaf(k)
                    .iter()
                    .map(|&g| words[g].clone())
                    .collect(),
            );
            assert_eq!(
                streamed,
                block_leaf_arena(&plan, &proof, k).expect("the arena"),
                "{name} leaf {k}: the streamed arena is the proof's"
            );
        }
        // A group handed over with another group's opening is refused or
        // differs: the arena is a function of each group's own share.
        if seen.len() >= 2 {
            let swapped = group_arena_words(
                &plan,
                0,
                &seen[0].tables,
                seen[0].argue.as_ref(),
                seen[0].local.as_ref(),
                &seen[1].opening,
                seen[0].prepared.as_ref(),
            );
            assert!(
                swapped.as_ref().map_or(true, |w| *w != words[0]),
                "{name}: group 1's opening does not pass for group 0's"
            );
        }
    }
}

// ============================== the partition =============================

#[test]
fn the_group_partition_is_heaviest_first_onto_the_least_loaded_leaf() {
    // 9 → leaf 0, 7 → leaf 1, 5 → leaf 1 (7 < 9), 3 → leaf 0 (9 < 12),
    // 1 → leaf 0 (12 = 12, the lower leaf).
    let p = partition_groups(&[5, 9, 1, 7, 3], 2);
    assert_eq!(p.leaves(), &[vec![1, 2, 4], vec![0, 3]]);
    // Never more leaves than groups, and one leaf takes everything.
    assert_eq!(partition_groups(&[5, 9], 7).num_leaves(), 2);
    assert_eq!(partition_groups(&[5, 9, 1], 1).leaves(), &[vec![0, 1, 2]]);
}

#[test]
fn the_group_partition_refuses_a_gap_an_overlap_and_an_empty_leaf() {
    assert!(BlockPartition::new(vec![vec![0], vec![2]], 3).is_err());
    assert!(BlockPartition::new(vec![vec![0, 1], vec![1, 2]], 3).is_err());
    assert!(BlockPartition::new(vec![vec![0, 1, 2], vec![]], 3).is_err());
    assert!(BlockPartition::new(vec![vec![3]], 3).is_err());
    assert!(BlockPartition::new(vec![vec![2, 0], vec![1]], 3).is_ok());
}

// ================================ the leaves ==============================

/// ★ Every leaf executes over an honest block proof — on the width-16 socket,
/// with no twelve-felt hash row — all of them publish the same id, state and
/// output — the plan's — and their shares cancel: the block's bus, checked
/// once over every table, closes across the leaves.
///
/// At blowup 4 ([`at_blowup_4`]): the test format's small stack makes a lone
/// wide table that production cannot form, and at blowup 2 its leaf rows
/// pass a leaf's room.
#[test]
#[ignore = "executes block leaves over small block proofs; box tier"]
fn whir_block_leaves_execute_and_close_the_bus() {
    let format = at_blowup_4(small_format());
    for (name, leaves) in [
        ("all_instructions_64", Some(3)),
        ("test_commit_4", Some(2)),
        ("test_keccak", None),
        ("test_commit_4", Some(1)),
    ] {
        let (elf, proof) = small_block(name, &format);
        let plan = plan_of(&elf, &proof, &format, leaves);
        let layout = plan.child_layout();
        println!(
            "WHIR BLOCK LEAVES {name}: {} groups, costs {:?}, partition {:?}, {} prepared",
            plan.num_groups(),
            plan.costs(),
            plan.partition().leaves(),
            plan.prepared().len()
        );
        for k in 0..plan.partition().num_leaves() {
            let program = plan.leaf_program(k).expect("the leaf emits");
            assert!(program.hash16(), "leaf {k} proves on the socket");
        }
        let words = leaves_words(&plan, &proof);
        let id = id_words(plan.id());
        let out: Vec<LfmWord> = out_halves(&proof.public_output)
            .into_iter()
            .map(base_word)
            .collect();
        let mut sum = FEE::zero();
        for w in &words {
            assert_eq!(w.len(), layout.total());
            assert_eq!(w[layout.id(0)], id[0]);
            assert_eq!(w[layout.id(1)], id[1]);
            assert_eq!(
                w[layout.state(0)],
                words[0][layout.state(0)],
                "one state across the leaves"
            );
            for (i, half) in out.iter().enumerate() {
                assert_eq!(w[layout.out_half(i)], *half);
            }
            sum += ext_of(&w[layout.sum()]);
        }
        assert_eq!(sum, FEE::zero(), "{name}: the leaves' shares cancel");
    }
}

/// ★ W1: the leaf's bus share ([`emit_share`]). Under the inverse form (the
/// default) a zero `q` has no satisfying assignment whatever `p` is —
/// `q · inv = 1` — which is the host's `contribution() = None` refusal. The
/// former `ediv(p, q)` (`LFM_WHIR_SHARE_INVERSE=0`) refuses `q = 0` only when
/// `p ≠ 0`: at `p = q = 0` its constraint `q · out = p` holds for every `out`
/// (the executor writes 1), so the share is free — the gap the inverse form
/// closes. The process default is checked to be the inverse form.
#[test]
fn a_zero_denominator_has_no_satisfying_assignment() {
    let run = |p: u64, q: u64, inverse: bool| {
        let mut b = LfmBuilder::new().with_wrap_hash(super::edsl::WrapHash::production());
        let a = b.declare_arena(2);
        let p_wire = b.hint_word(a, 0).as_ext();
        let q_wire = b.hint_word(a, 1).as_ext();
        let share = emit_share(&mut b, p_wire, q_wire, inverse);
        b.public(share.as_cell());
        let program = compile(b.finish());
        let words = vec![
            super::word::ext_word(&FEE::from(p)),
            super::word::ext_word(&FEE::from(q)),
        ];
        execute(&program, &[words], &crate::hash_pin::BLOCK_HASHER).map(|_| ())
    };
    for inverse in [false, true] {
        assert!(run(7, 3, inverse).is_ok(), "inverse {inverse}: 7/3");
        assert!(run(7, 0, inverse).is_err(), "inverse {inverse}: 7/0");
    }
    assert!(
        run(0, 0, true).is_err(),
        "the inverse form must refuse p = q = 0"
    );
    if std::env::var_os("LFM_WHIR_SHARE_INVERSE").is_none() {
        assert!(
            super::whir_block::share_inverse(),
            "the default share is the inverse form"
        );
    }
    assert!(
        run(0, 0, false).is_ok(),
        "the default ediv(p, q) executes p = q = 0 (its share is free): the gap"
    );
}

/// The production format with three polynomials a group: the dense fixture's
/// pages share groups with tables of their height.
fn dense_format() -> BlockFormat {
    BlockFormat {
        zf: ZfFormat::DEFAULT,
        group_polys: block_whir::BLOCK_GROUP_POLYS,
        b3_rounds: crate::block_whir::B3Rounds::Fri,
        max_groups: block_whir::BLOCK_MAX_GROUPS,
        prepared: true,
        argue: ArgueFormat::PerTable,
        group: multilinear::whir_chain::GroupFold::PerPoly,

        leaf_query: crate::lfm::whir_chain::LeafQuery::V1,
        keccak_rnd: crate::tables::keccak_rnd::KeccakRndForm::Full,
        memw_aligned: crate::tables::memw_aligned::MemwAlignedOrder::Lt,
        registers: crate::tables::register::RegisterFormat::Tokens32,
        memory: crate::tables::fused_memory::MemoryFormat::Split,
        ecdas: crate::tables::ecdas::EcdasForm::Bytes,
        page_run_log2: 0,
    }
}

fn dense_block_with(
    deviations: &block_whir::Deviations,
) -> (Vec<u8>, BlockWhirProof, Vec<block_whir::PreparedRoots>) {
    let elf = asm_elf_bytes("test_dense_pages");
    let roots = std::sync::Mutex::new(Vec::new());
    let proof = block_whir::prove_block_whir_observed_with(
        &elf,
        &[],
        &ProofOptions::default_test_options(),
        &dense_format(),
        &BlockOptions {
            max_rows: MaxRowsConfig::default(),
            keccak_rnd_rows_log2: 16,
            ecdas_rows_log2: block_whir::BLOCK_ECDAS_ROWS_LOG2,
            keccak_rows_log2: block_whir::BLOCK_KECCAK_ROWS_LOG2,
            ecsm_rows_log2: block_whir::BLOCK_ECSM_ROWS_LOG2,
            copy_rows_log2: block_whir::BLOCK_COPY_ROWS_LOG2,
            drop_levels: multilinear::whir_commit::TreeDrop::uniform(3),
            window_log2: None,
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
        },
        deviations,
        &|_, r| *roots.lock().expect("lock") = r.to_vec(),
    )
    .expect("the block proves")
    .0;
    let roots = roots.into_inner().expect("lock");
    (elf, proof, roots)
}

/// ★ A leaf refuses a prepared block opened at another table's point (a valid
/// opening of its stack, of the wrong claim), and with the prepared openings
/// left out (the mutation) it executes.
///
/// Then stacks committed wrongly, each opened consistently — two pages' blocks
/// swapped, a page's block holding the other page's columns, DECODE's block
/// another program's:
/// - refused by a leaf of the verifier's plan (it absorbs the stacks it
///   derives);
/// - refused by a leaf of a plan given the prover's own roots (the opening no
///   longer matches the tables' claims);
/// - executing only with those roots trusted AND the openings left out — the
///   two together bind the prepared columns to the program.
#[test]
#[ignore = "proves the dense fixture and executes its leaf; box tier"]
fn a_block_leaf_refuses_wrong_prepared_openings() {
    use block_whir::{Deviations, StackTamper};
    let format = dense_format();
    let opts = ProofOptions::default_test_options();
    let skip = LeafChecks {
        prepared: false,
        ..LeafChecks::ALL
    };
    let (elf, honest, _) = dense_block_with(&Deviations::default());
    let plan = plan_of(&elf, &honest, &format, Some(1));
    let tables: Vec<usize> = plan
        .prepared()
        .iter()
        .flat_map(|p| p.tables.iter().map(|&(_, air, _)| air))
        .collect();
    assert!(tables.len() >= 3, "DECODE and two pages: {tables:?}");
    run_leaf(&plan, &honest, 0, LeafChecks::ALL).expect("the honest leaf executes");

    // AIR indices: DECODE is the lowest prepared table, then the pages.
    let mut pages: Vec<usize> = tables.clone();
    pages.sort_unstable();
    let (a, b) = (pages[1], pages[2]);
    let group = |t: usize| {
        honest
            .groups
            .iter()
            .position(|g| g.contains(&(t as u32)))
            .expect("in a group")
    };
    let height = honest.table_num_vars[a];
    let other = honest.groups[group(a)]
        .iter()
        .map(|&t| t as usize)
        .find(|&t| t != a && honest.table_num_vars[t] == height)
        .expect("a table of the page's height in its group");
    let (_, wrong, _) = dense_block_with(&Deviations {
        prepared_points: vec![(a, other)],
        ..Default::default()
    });
    assert!(
        run_leaf(&plan, &wrong, 0, LeafChecks::ALL).is_err(),
        "wrong point"
    );
    assert!(
        run_leaf(&plan, &wrong, 0, skip).is_ok(),
        "wrong point, mutation"
    );

    let mut stack_tampers = vec![
        (
            "columns of another page",
            Deviations {
                prepared_stack: vec![StackTamper::ColumnsOf { table: a, from: b }],
                ..Default::default()
            },
        ),
        (
            "another program's DECODE",
            Deviations {
                other_prepared: true,
                ..Default::default()
            },
        ),
    ];
    if group(a) == group(b) {
        stack_tampers.push((
            "two pages swapped",
            Deviations {
                prepared_stack: vec![StackTamper::Swap(a, b)],
                ..Default::default()
            },
        ));
    }
    for (name, deviations) in &stack_tampers {
        let (_, wrong, prover_roots) = dense_block_with(deviations);
        assert!(
            run_leaf(&plan, &wrong, 0, LeafChecks::ALL).is_err(),
            "{name}: verifier's roots"
        );
        let trusting = WhirBlockPlan::derive_full(
            &elf,
            &opts,
            &format,
            wrong.statement(),
            1,
            Some(&prover_roots),
            true,
            super::whir_block::share_inverse(),
            None,
        )
        .expect("a plan over the prover's roots");
        assert!(
            run_leaf(&trusting, &wrong, 0, LeafChecks::ALL).is_err(),
            "{name}: prover's roots"
        );
        assert!(
            run_leaf(&trusting, &wrong, 0, skip).is_ok(),
            "{name}: the prover's roots trusted and the openings left out admit it"
        );
    }
}

// ================================= the nodes ==============================

/// `format` with its leaves checking each chain's queries the lean way
/// ([`LeafQuery::Lean`](super::whir_chain::LeafQuery::Lean)).
fn lean_format(format: BlockFormat) -> BlockFormat {
    BlockFormat {
        leaf_query: super::whir_chain::LeafQuery::Lean,
        ..format
    }
}

/// ★ Under the lean query check every leaf of a small block executes over the
/// honest proof, per polynomial and with grouped round-0 trees, and the
/// leaves' shares cancel; its leaf programs are not V1's (fewer `Select`s);
/// and a round-0 Merkle sibling or value tampered at query 1 is refused by the
/// leaf holding the group.
#[test]
#[ignore = "executes block leaves over small block proofs; box tier"]
fn lean_block_leaves_execute_and_refuse_a_tampered_witness() {
    use super::instr::Instr;
    use multilinear::whir_chain::RoundOpenings;
    let indexed = indexed_format(crate::hash_pin::BLOCK_BASE, ArgueFormat::PerTable);
    for (format, name) in [
        (small_format(), "test_commit_4"),
        (indexed, "all_instructions_64"),
    ] {
        let lean = lean_format(format);
        let (elf, proof) = small_block(name, &lean);
        let plan = plan_of(&elf, &proof, &lean, Some(2));
        let words = leaves_words(&plan, &proof);
        let layout = plan.child_layout();
        let sum = words
            .iter()
            .fold(FEE::zero(), |acc, w| acc + ext_of(&w[layout.sum()]));
        assert_eq!(sum, FEE::zero(), "{name}: the leaves' shares cancel");
        let v1 = plan_of(&elf, &proof, &format, Some(2));
        let selects = |p: &WhirBlockPlan| {
            let program = p.leaf_program(0).expect("the leaf emits");
            program
                .instrs
                .iter()
                .filter(|i| matches!(i, Instr::Select { .. }))
                .count()
        };
        assert!(
            selects(&plan) < selects(&v1),
            "{name}: lean {} Selects against V1 {}",
            selects(&plan),
            selects(&v1)
        );

        let g = 0;
        let k = (0..plan.partition().num_leaves())
            .find(|&k| plan.partition().leaf(k).contains(&g))
            .expect("a leaf holds the group");
        run_leaf(&plan, &proof, k, LeafChecks::ALL).expect("the honest leaf executes");
        for value in [false, true] {
            let mut forged = proof.clone();
            match &mut forged.proof.columns[g].polys[0].rounds[0].openings {
                RoundOpenings::Base(p) | RoundOpenings::BaseJoint(p) if value => {
                    p.current[1].values[0] += FE::one()
                }
                RoundOpenings::Base(p) | RoundOpenings::BaseJoint(p) => {
                    p.current[1].proof.merkle_path[0][0] ^= 1
                }
                RoundOpenings::BaseGrouped(p) if value => p.current[1][0].values[0] += FE::one(),
                RoundOpenings::BaseGrouped(p) => p.current[1][0].proof.merkle_path[0][0] ^= 1,
                RoundOpenings::Extension(_) => unreachable!("round 0 is base-valued"),
            }
            assert!(
                run_leaf(&plan, &forged, k, LeafChecks::ALL).is_err(),
                "{name}: a round-0 {} at query 1",
                if value { "value" } else { "sibling" }
            );
        }
    }
}

/// The real block's trace alone, as the streamed prove builds it under the
/// harness's options, each closed group drained instead of committed
/// ([`block_whir::trace_block_host_only`]): the host's own pace, with no card
/// to wait for. Prints the build's stamps and a `BLOCK HOST ONLY` line.
#[test]
#[ignore = "a real block's trace: box only"]
fn the_whir_block_trace_host_only_on_a_real_block() {
    use super::block_settings::BlockSettings;
    let elf = std::fs::read(std::env::var("BLOCK_WHIR_ELF").expect("BLOCK_WHIR_ELF"))
        .expect("read the ELF");
    let input = std::fs::read(std::env::var("BLOCK_WHIR_INPUT").expect("BLOCK_WHIR_INPUT"))
        .expect("read the input");
    let cfg = BlockSettings::from_env().unwrap_or_else(|e| panic!("{e}"));
    let opts = super::proof::block_base_options();
    let (stamps, drained) =
        block_whir::trace_block_host_only(&elf, &input, &opts, &cfg.format, &cfg.options)
            .unwrap_or_else(|e| panic!("{e}"));
    print!("{}", stamps.report());
    println!("BLOCK HOST ONLY: {drained}");
}

/// [`small_format`] with each group's tables argued together at the format's
/// cap.
fn small_batched() -> BlockFormat {
    BlockFormat {
        argue: ArgueFormat::BATCHED,
        ..small_format()
    }
}

/// ★ Under the batched format every leaf executes over an honest block proof,
/// publishing the plan's id, state and output, and their shares cancel: the
/// batched groups close the block's bus across the leaves. Each group costs the
/// leaf less than its tables argued one by one.
///
/// At blowup 4 ([`at_blowup_4`]): the test format's small stack makes a lone
/// wide table that production cannot form, and at blowup 2 its leaf rows
/// pass a leaf's room.
#[test]
#[ignore = "executes block leaves over small block proofs; box tier"]
fn batched_block_leaves_execute_and_close_the_bus() {
    let format = at_blowup_4(small_batched());
    for (name, leaves) in [
        ("all_instructions_64", Some(3)),
        ("test_commit_4", Some(2)),
        ("test_keccak", None),
        ("test_commit_4", Some(1)),
    ] {
        let (elf, proof) = small_block(name, &format);
        assert_eq!(proof.argues.len(), proof.groups.len());
        let plan = plan_of(&elf, &proof, &format, leaves);
        let per_table = plan_of(&elf, &proof, &at_blowup_4(small_format()), leaves);
        println!(
            "WHIR BLOCK BATCHED LEAVES {name}: {} groups, costs {:?} (per table {:?}), partition {:?}",
            plan.num_groups(),
            plan.costs(),
            per_table.costs(),
            plan.partition().leaves(),
        );
        for (g, (batched, each)) in plan.costs().iter().zip(per_table.costs()).enumerate() {
            assert!(batched <= each, "{name} group {g}: {batched} > {each}");
        }
        let layout = plan.child_layout();
        let words = leaves_words(&plan, &proof);
        let id = id_words(plan.id());
        let mut sum = FEE::zero();
        for w in &words {
            assert_eq!(w[layout.id(0)], id[0]);
            assert_eq!(w[layout.id(1)], id[1]);
            assert_eq!(w[layout.state(0)], words[0][layout.state(0)]);
            sum += ext_of(&w[layout.sum()]);
        }
        assert_eq!(sum, FEE::zero(), "{name}: the leaves' shares cancel");
        // The format is the plan's: a per-table plan has no reading of a
        // batched proof, and a batched plan none of a per-table one.
        assert!(block_leaf_arena(&per_table, &proof, 0).is_err());
    }
}

/// ★ A batched leaf refuses each forgery of its group's argue — a bus output,
/// a ladder step's half, a ladder round, a constraint round, a factor value —
/// and a tampered prepared opening, which executes with the prepared openings
/// left out (the mutation): the preprocessed and prepared checks stay in place
/// under the batched argue.
#[test]
#[ignore = "executes block leaves over small block proofs; box tier"]
fn a_batched_block_leaf_refuses_a_tampered_witness() {
    let format = small_batched();
    let (elf, proof) = small_block("test_commit_4", &format);
    let plan = plan_of(&elf, &proof, &format, Some(1));
    run_leaf(&plan, &proof, 0, LeafChecks::ALL).expect("the honest leaf executes");
    let one = FEE::one();
    // The tallest bin of group 0, whose ladder has a step with rounds.
    let (bin, steps) = proof.argues[0]
        .gkr
        .iter()
        .enumerate()
        .map(|(i, l)| (i, l.layers.len()))
        .max_by_key(|&(_, steps)| steps)
        .expect("a ladder");
    assert!(steps >= 2, "a ladder with a step that has rounds");
    type Forge = fn(&mut BlockWhirProof, usize, usize);
    let forgeries: [(&str, Forge); 5] = [
        ("bus output", |p, _, _| {
            p.argues[0].bus_outputs[0].0 += FEE::one()
        }),
        ("ladder half", |p, bin, steps| {
            p.argues[0].gkr[bin].layers[steps - 1].halves[0].p_lo += FEE::one()
        }),
        ("ladder round", |p, bin, steps| {
            p.argues[0].gkr[bin].layers[steps - 1].sumcheck.rounds[0].evaluations[0] += FEE::one()
        }),
        ("constraint round", |p, _, _| {
            p.argues[0].constraint.rounds[0].evaluations[0] += FEE::one()
        }),
        ("factor value", |p, _, _| {
            p.argues[0].factor_values[0][0] += FEE::one()
        }),
    ];
    for (name, forge) in forgeries {
        let mut forged = proof.clone();
        forge(&mut forged, bin, steps);
        assert!(
            run_leaf(&plan, &forged, 0, LeafChecks::ALL).is_err(),
            "a forged {name}"
        );
    }
    let mut prepared = proof.clone();
    prepared.prepared[0].polys[0].final_value += one;
    assert!(run_leaf(&plan, &prepared, 0, LeafChecks::ALL).is_err());
    let without = LeafChecks {
        prepared: false,
        ..LeafChecks::ALL
    };
    assert!(
        run_leaf(&plan, &prepared, 0, without).is_ok(),
        "with the prepared openings left out the tamper executes"
    );
}

/// ★ The grind bits (`LAMBDA_VM_ZF_WHIR_GRIND_BITS`) are a verifier constant
/// on the block's recursion too: the statement, Q and the grind are the leaf
/// program's constants. Over a block ground at 18 bits the plan at 18 emits a
/// leaf that executes; the plan at 20 emits one that refuses the same proof,
/// and executes over a block ground at 20 (the control: the refusal is the
/// bits', not the leaf's). Every leaf runs on the family's socket, so no
/// refusal is the hasher's (REV-P3B14-A A4). Q moves with the bits (114 at 18,
/// 112 at 20), so the refusal may be the arena's layout before any grind is
/// checked; the line `GRIND LEAF REFUSAL:` says which.
#[test]
#[ignore = "executes block leaves over small block proofs; box tier"]
fn a_block_leaf_at_20_bits_refuses_a_block_ground_at_18() {
    let at = |bits: u8| BlockFormat {
        zf: ZfFormat {
            whir_grind_bits: bits,
            ..small_format().zf
        },
        ..small_format()
    };
    let (elf, proof) = small_block("test_commit_4", &at(18));
    let plan = plan_of(&elf, &proof, &at(18), Some(1));
    run_leaf(&plan, &proof, 0, LeafChecks::ALL).expect("the leaf at 18 bits executes");

    let strict = plan_of(&elf, &proof, &at(20), Some(1));
    assert_ne!(
        strict.id(),
        plan.id(),
        "the statement at 20 bits is another statement"
    );
    let program = leaf_program_with(&strict, 0, LeafChecks::ALL).expect("the leaf at 20 emits");
    let socket = program.hasher(<BlockFamily as ProofFamily>::SOCKET);
    assert_eq!(
        socket,
        super::hash::HasherKind::Poseidon1W16,
        "the leaf's socket"
    );
    let refusal = match block_leaf_arena(&strict, &proof, 0) {
        Err(e) => format!("the arena: {e}"),
        Ok(arenas) if program.arena_schema.lens != vec![arenas[0].len() as u32] => format!(
            "the arena's length: {} words for a leaf hinting {:?}",
            arenas[0].len(),
            program.arena_schema.lens
        ),
        Ok(arenas) => match execute(&program, &arenas, &socket) {
            Err(e) => {
                assert!(
                    !matches!(
                        e,
                        super::executor::LfmExecError::HasherRejected(_)
                            | super::executor::LfmExecError::Internal(_)
                    ),
                    "the leaf at 20 refused for another reason than the proof: {e:?}"
                );
                format!("the execution: {e:?}")
            }
            Ok(_) => panic!("a leaf at 20 bits executed over a block ground at 18"),
        },
    };
    println!("GRIND LEAF REFUSAL: {refusal}");
    // The control: the same leaf at 20 executes over a block ground at 20.
    let (elf20, proof20) = small_block("test_commit_4", &at(20));
    let plan20 = plan_of(&elf20, &proof20, &at(20), Some(1));
    run_leaf(&plan20, &proof20, 0, LeafChecks::ALL)
        .expect("the leaf at 20 executes over a block at 20");
}

/// ★ The base code's rate (`LAMBDA_VM_ZF_WHIR_BLOWUP`) is a verifier constant
/// on the block's recursion too: the statement, the domains, the tree depths
/// and Q are the leaf program's constants. Each way round, the plan at the
/// block's own blowup emits a leaf that executes over it, and the plan at the
/// other blowup is another statement whose leaf refuses the same proof — at its
/// arena (other path lengths and Q) or in its execution, never at the hasher
/// (every leaf runs on the family's socket). The line `RATE LEAF REFUSAL:`
/// says where.
#[test]
#[ignore = "executes block leaves over small block proofs; box tier"]
fn a_block_leaf_at_one_blowup_refuses_a_block_at_the_other() {
    let at = |blowup: u8| BlockFormat {
        zf: ZfFormat {
            whir_blowup: blowup,
            ..small_format().zf
        },
        ..small_format()
    };
    for (own, other) in [(2u8, 4u8), (4, 2)] {
        let (elf, proof) = small_block("test_commit_4", &at(own));
        let plan = plan_of(&elf, &proof, &at(own), Some(1));
        run_leaf(&plan, &proof, 0, LeafChecks::ALL)
            .unwrap_or_else(|e| panic!("the leaf at blowup {own} executes over its block: {e}"));

        let wrong = plan_of(&elf, &proof, &at(other), Some(1));
        assert_ne!(
            wrong.id(),
            plan.id(),
            "the statement at blowup {other} is another statement"
        );
        let program =
            leaf_program_with(&wrong, 0, LeafChecks::ALL).expect("the leaf at the other blowup");
        let socket = program.hasher(<BlockFamily as ProofFamily>::SOCKET);
        let refusal = match block_leaf_arena(&wrong, &proof, 0) {
            Err(e) => format!("the arena: {e}"),
            Ok(arenas) if program.arena_schema.lens != vec![arenas[0].len() as u32] => format!(
                "the arena's length: {} words for a leaf hinting {:?}",
                arenas[0].len(),
                program.arena_schema.lens
            ),
            Ok(arenas) => match execute(&program, &arenas, &socket) {
                Err(e) => {
                    assert!(
                        !matches!(
                            e,
                            super::executor::LfmExecError::HasherRejected(_)
                                | super::executor::LfmExecError::Internal(_)
                        ),
                        "the leaf at blowup {other} refused for another reason than the \
                         proof: {e:?}"
                    );
                    format!("the execution: {e:?}")
                }
                Ok(_) => panic!("a leaf at blowup {other} executed over a block at blowup {own}"),
            },
        };
        println!("RATE LEAF REFUSAL: a block at blowup {own}, a leaf at {other}: {refusal}");
    }
}

/// I-GRIND2 instrument (not a gate): a block group's in-guest opening cost
/// ([`super::whir_stacked::stacked_verify_cost`], what the plan charges a
/// group for its stacked opening and each prepared one) at 20 grind bits
/// (Q 112) and at `LAMBDA_VM_ZF_WHIR_GRIND_BITS=18` (Q 114), per stack height
/// and polynomial count. The per-group deltas predict the W3 plan's costs and
/// leaf count under the arm; the argue's cost does not read Q.
///
/// cargo test -p lambda-vm-prover --lib grind_bits_group_cost_census -- --ignored --nocapture
#[test]
#[ignore = "instrument: prints the group opening cost per setting, asserts nothing"]
fn grind_bits_group_cost_census() {
    for bits in crate::zf_format::WHIR_GRIND_BITS {
        let format = ZfFormat {
            whir_grind_bits: bits,
            ..ZfFormat::DEFAULT
        };
        for (polys, n) in [1usize, 2, 3]
            .into_iter()
            .map(|p| (p, 27usize))
            .chain((15..=26).map(|n| (1, n)))
        {
            // Tables of 2^n cells, one per polynomial: at 27 the stack cap
            // keeps them apart, below it one table is one polynomial.
            let height = n.min(21);
            let shapes = vec![(1usize << (n - height), height); polys];
            let config = crate::multilinear_prove::chain_config_under(&format, &shapes);
            let layout = stark::multilinear_table::global_layout(&shapes, config.format.stack)
                .expect("a layout");
            let (_, group_of) = super::whir_epoch::group_columns(&shapes);
            let chain = super::whir_chain::ChainShape::new(&config, layout.n_stack());
            let cost = super::whir_stacked::stacked_verify_cost(
                &layout,
                &group_of,
                &chain,
                super::whir_transcript::SpongeEntry::fresh(),
            );
            println!(
                "GRINDGROUP bits={bits} Q={} n_stack={} polys={} perms={} instrs={}",
                config.num_queries,
                layout.n_stack(),
                layout.num_polys(),
                cost.perms(),
                cost.operations(),
            );
        }
    }
}

// ======================== the Poseidon1 base (S5) =========================

/// ★ The Poseidon1 leaves' front draws the host verifier's challenges:
/// `P1Transcript` over the statement (call by call), every root, every
/// commit-time answer, `z, α, β`, a group fork's first draw, and that group's
/// commit-time point (`multilinear_block::commit_ood_point`). The host side is
/// spelled out here, so a misplaced answer on either side is a mismatch: each
/// of the front's mutations — the answers after the draws, the first group's
/// answers left out — moves the draws off the host's.
#[test]
#[ignore = "executes a block leaf's front over a small block proof; box tier"]
fn the_p1_block_front_draws_the_hosts_challenges() {
    let format = small_format();
    let (elf, proof) = small_block("test_commit_4", &format);
    // The front is the same under either query check; each plan's own.
    for format in [format, lean_format(format)] {
        front_draws_the_hosts_challenges(&elf, &proof, &format);
    }
}

/// [`the_p1_block_front_draws_the_hosts_challenges`] under `format`: the
/// host's absorb takes the words the format's statement absorbs after the
/// table counts (none under the split format).
pub(crate) fn front_draws_the_hosts_challenges(
    elf: &[u8],
    proof: &BlockWhirProof,
    format: &BlockFormat,
) {
    use super::whir_block::ood_faults::{self, Fault};
    use crypto::fiat_shamir::is_transcript::IsTranscript;
    use crypto::fiat_shamir::p1_transcript::P1Transcript;
    let (elf, format) = (elf.to_vec(), *format);
    let plan = plan_of(&elf, proof, &format, Some(1));
    assert_eq!(plan.wrap_hash(), super::edsl::WrapHash::Poseidon1);
    let g = plan.num_groups() - 1;
    let mut arena: Vec<LfmWord> = proof
        .proof
        .roots
        .iter()
        .map(super::algebraic_commit::commitment_to_digest)
        .collect();
    assert_eq!(proof.commit_ood.len(), proof.proof.roots.len());
    arena.extend(proof.commit_ood.iter().map(super::word::ext_word));
    let draws = |fault: Fault| -> Vec<FEE> {
        let program = ood_faults::with(fault, || super::whir_block::front_program(&plan, g));
        assert!(program.hash16(), "the front's hash rows are the socket's");
        execute(
            &program,
            std::slice::from_ref(&arena),
            &program.hasher(<BlockFamily as ProofFamily>::SOCKET),
        )
        .expect("the front executes")
        .public_words
        .iter()
        .map(|(_, w)| ext_of(w))
        .collect()
    };
    let machine = draws(Fault::None);
    let opts = ProofOptions::default_test_options();
    let frame = block_whir::block_frame(proof.statement(), &elf, &opts, &format).expect("frame");
    let derived: Vec<multilinear::whir_commit::Commitment> = plan
        .prepared()
        .iter()
        .flat_map(|p| p.roots.iter().copied())
        .collect();
    let mut t = P1Transcript::new();
    block_whir::absorb_block(
        &mut t,
        &block_whir::block_statement_tag(&format.zf.base),
        &elf,
        &proof.public_output,
        &proof.table_counts,
        &block_whir::fused_statement_words(
            format.memory,
            proof.fused_memory,
            proof.word_memory,
            &proof.call_tables,
        ),
        proof.num_private_input_pages,
        &proof.runtime_page_ranges,
        &proof.table_num_vars,
        &frame.config,
        &proof.groups,
    );
    for root in proof.proof.roots.iter().chain(&derived) {
        t.append_bytes(root);
    }
    for answer in &proof.commit_ood {
        t.append_field_element(answer);
    }
    let mut host: Vec<FEE> = (0..3).map(|_| t.sample_field_element()).collect();
    let mut fork = t.clone();
    fork.append_bytes(&(g as u64).to_le_bytes());
    host.push(fork.sample_field_element());
    let layout = &frame.stack_layouts[g];
    let root_at: usize = frame.stack_layouts[..g]
        .iter()
        .map(multilinear::stacking::StackedLayout::num_polys)
        .sum();
    host.push(
        stark::multilinear_block::commit_ood_point::<FEE_FIELD, P1Transcript>(
            g,
            layout,
            &proof.proof.roots[root_at..root_at + layout.num_polys()],
            &frame.config,
        )
        .expect("the group's point"),
    );
    assert_eq!(
        machine, host,
        "{:?}: z, α, β, the fork's first draw and the group's point",
        format.leaf_query
    );
    for fault in [Fault::AnswersAfterDraws, Fault::SkipFirstGroupsAnswers] {
        assert_ne!(
            draws(fault)[..3],
            host[..3],
            "{:?} {fault:?}: the front's draws must move off the host's",
            format.leaf_query
        );
    }
}

/// ★ Under either query check, every leaf of a small block executes over the
/// honest proof, and a commit-time answer altered — the first group's, a
/// middle one, the last — gives every leaf no execution: each absorbs every
/// answer in its front, and the group's chains carry its own. At blowup 4,
/// as every test here whose leaves the planner holds to a leaf's rows.
#[test]
#[ignore = "executes block leaves over small block proofs; box tier"]
fn every_leaf_refuses_an_altered_answer_under_either_query_check() {
    let format = at_blowup_4(small_format());
    let (elf, proof) = small_block("test_commit_4", &format);
    let n = proof.commit_ood.len();
    assert!(n >= 3, "the block carries a few polynomials");
    for format in [format, lean_format(format)] {
        let plan = plan_of(&elf, &proof, &format, None);
        let leaves = plan.partition().num_leaves();
        for k in 0..leaves {
            run_leaf(&plan, &proof, k, LeafChecks::ALL).unwrap_or_else(|e| {
                panic!("{:?} leaf {k}: the honest leaf: {e}", format.leaf_query)
            });
        }
        for at in [0, n / 2, n - 1] {
            let mut altered = proof.clone();
            altered.commit_ood[at] += FEE::one();
            for k in 0..leaves {
                assert!(
                    run_leaf(&plan, &altered, k, LeafChecks::ALL).is_err(),
                    "{:?} leaf {k}: answer {at} altered executed",
                    format.leaf_query
                );
            }
        }
        println!(
            "COMMIT OOD LEAVES {:?}: {leaves} leaves execute; answers 0, {}, {} altered refused by each",
            format.leaf_query,
            n / 2,
            n - 1
        );
    }
}

/// ★ A Poseidon1 leaf refuses a tampered witness: a group root, a table's
/// argument, a Merkle sibling and a grind nonce of a group opening, and a
/// prepared opening (the prepared check is the one refusing it).
#[test]
#[ignore = "executes block leaves over small block proofs; box tier"]
fn a_p1_block_leaf_refuses_a_tampered_witness() {
    use multilinear::whir_chain::RoundOpenings;
    let format = small_format();
    let (elf, proof) = small_block("test_commit_4", &format);
    let plan = plan_of(&elf, &proof, &format, Some(1));
    run_leaf(&plan, &proof, 0, LeafChecks::ALL).expect("the honest leaf executes");

    let mut root = proof.clone();
    root.proof.roots[0][0] ^= 1;
    assert!(
        run_leaf(&plan, &root, 0, LeafChecks::ALL).is_err(),
        "a group root"
    );

    let mut table = proof.clone();
    table.proof.tables[0].bus_output.0 += FEE::one();
    assert!(
        run_leaf(&plan, &table, 0, LeafChecks::ALL).is_err(),
        "a table argument"
    );

    let mut sibling = proof.clone();
    match &mut sibling.proof.columns[0].polys[0].rounds[0].openings {
        RoundOpenings::Base(p) | RoundOpenings::BaseJoint(p) => {
            p.current[1].proof.merkle_path[0][0] ^= 1
        }
        RoundOpenings::Extension(p) => p.current[1].proof.merkle_path[0][0] ^= 1,
        RoundOpenings::BaseGrouped(_) => unreachable!("a per-polynomial chain"),
    }
    assert!(
        run_leaf(&plan, &sibling, 0, LeafChecks::ALL).is_err(),
        "a Merkle sibling"
    );

    let mut nonce = proof.clone();
    nonce.proof.columns[0].polys[0].rounds[0].nonces.query ^= 1;
    assert!(
        run_leaf(&plan, &nonce, 0, LeafChecks::ALL).is_err(),
        "a grind nonce"
    );

    // A commit-time answer, first and last: every leaf absorbs every answer
    // in its front, and a group's chains carry its own.
    for at in [0, proof.commit_ood.len() - 1] {
        let mut answer = proof.clone();
        answer.commit_ood[at] += FEE::one();
        assert!(
            run_leaf(&plan, &answer, 0, LeafChecks::ALL).is_err(),
            "commit-time answer {at}"
        );
    }

    let mut prepared = proof.clone();
    prepared.prepared[0].polys[0].final_value += FEE::one();
    assert!(
        run_leaf(&plan, &prepared, 0, LeafChecks::ALL).is_err(),
        "a prepared opening"
    );
    let without = LeafChecks {
        prepared: false,
        ..LeafChecks::ALL
    };
    assert!(
        run_leaf(&plan, &prepared, 0, without).is_ok(),
        "with the prepared openings left out the tamper executes"
    );
}

/// ★ Mutation: a group's walk that reads
/// its commit-time answers from a fresh hint rather than the cells the front
/// absorbed hints words the block's arena does not hold: the leaf's arena is
/// the proof's, one answer a root, read once, by the front.
#[test]
#[ignore = "executes block leaves over small block proofs; box tier"]
fn a_walk_reads_its_answers_from_the_fronts_cells() {
    use super::whir_block::ood_faults::{self, Fault};
    let format = small_format();
    let (elf, proof) = small_block("test_commit_4", &format);
    for format in [format, lean_format(format)] {
        let plan = plan_of(&elf, &proof, &format, Some(1));
        let honest = leaf_program_with(&plan, 0, LeafChecks::ALL).expect("the leaf");
        let arenas = block_leaf_arena(&plan, &proof, 0).expect("the arena");
        assert_eq!(honest.arena_schema.lens, vec![arenas[0].len() as u32]);
        let fresh = ood_faults::with(Fault::FreshAnswerHint, || {
            leaf_program_with(&plan, 0, LeafChecks::ALL).expect("the mutated leaf")
        });
        assert_ne!(
            fresh.arena_schema.lens,
            vec![arenas[0].len() as u32],
            "{:?}: a walk reading its answers anew hints words the proof's arena does not hold",
            format.leaf_query
        );
    }
}

// ============ D-ONECHAIN B2: the leaves over an `Indexed` block ============

/// [`small_format`] at three polynomials a group under `base`, each group's
/// tables argued per `argue` and its stacked polynomials opened by one chain
/// per run of them (`GroupFold::Indexed`).
fn indexed_format(base: stark::proof::options::BaseFormat, argue: ArgueFormat) -> BlockFormat {
    let small = small_format();
    BlockFormat {
        zf: small.zf.with_base(base),
        group_polys: 3,
        argue,
        group: multilinear::whir_chain::GroupFold::Indexed,
        ..small
    }
}

/// ★ REV-B2-JUDGE B2-6 at the block (D-ONECHAIN B2), under the block's base:
/// the plan's split is the proof's (one chain per run), every leaf of an
/// `Indexed` block executes over the honest proof and the leaves' shares
/// cancel; a grouped round-0 value tampered in a group is refused by the host
/// and by that group's leaf; and the plan prices each group at most at its
/// per-polynomial cost, below it wherever a run opens several trees.
#[test]
#[ignore = "executes block leaves over small block proofs; box tier"]
fn an_indexed_blocks_leaves_execute_and_refuse_a_grouped_forgery() {
    indexed_leaves_execute_and_refuse_a_grouped_forgery(ArgueFormat::PerTable);
}

/// [`an_indexed_blocks_leaves_execute_and_refuse_a_grouped_forgery`] with each
/// group's tables argued together (`ArgueFormat::BATCHED`), the argue
/// production runs: the pairing a default would ship, every leaf executed.
#[test]
#[ignore = "executes block leaves over small block proofs; box tier"]
fn an_indexed_blocks_leaves_execute_under_the_batched_argue() {
    indexed_leaves_execute_and_refuse_a_grouped_forgery(ArgueFormat::BATCHED);
}

/// ★ The base code's rate is the leaf's constant under one chain a run too, at
/// the batched argue (the composed format): each way round, every leaf of the
/// plan at the block's own blowup executes, and the plan at the other blowup —
/// another statement — has a first leaf that refuses the block at its arena or
/// in its execution, never at the hasher. The line `RATE INDEXED LEAF REFUSAL:`
/// says where.
#[test]
#[ignore = "executes block leaves over small block proofs; box tier"]
fn an_indexed_blocks_leaves_at_one_blowup_refuse_a_block_at_the_other() {
    let at = |blowup: u8| {
        let mut f = indexed_format(crate::hash_pin::BLOCK_BASE, ArgueFormat::BATCHED);
        f.zf.whir_blowup = blowup;
        f
    };
    for (own, other) in [(2u8, 4u8), (4, 2)] {
        let (elf, proof) = small_block("all_instructions_64", &at(own));
        let plan = plan_of(&elf, &proof, &at(own), Some(2));
        for k in 0..plan.partition().num_leaves() {
            run_leaf(&plan, &proof, k, LeafChecks::ALL).unwrap_or_else(|e| {
                panic!("leaf {k} at blowup {own} executes over its Indexed block: {e}")
            });
        }
        let wrong = plan_of(&elf, &proof, &at(other), Some(2));
        assert_ne!(wrong.id(), plan.id(), "another statement at blowup {other}");
        let program =
            leaf_program_with(&wrong, 0, LeafChecks::ALL).expect("the leaf at the other blowup");
        let socket = program.hasher(<BlockFamily as ProofFamily>::SOCKET);
        let refusal = match block_leaf_arena(&wrong, &proof, 0) {
            Err(e) => format!("the arena: {e}"),
            Ok(arenas) if program.arena_schema.lens != vec![arenas[0].len() as u32] => format!(
                "the arena's length: {} words for a leaf hinting {:?}",
                arenas[0].len(),
                program.arena_schema.lens
            ),
            Ok(arenas) => match execute(&program, &arenas, &socket) {
                Err(e) => {
                    assert!(
                        !matches!(
                            e,
                            super::executor::LfmExecError::HasherRejected(_)
                                | super::executor::LfmExecError::Internal(_)
                        ),
                        "the leaf at blowup {other} refused for another reason than the \
                         proof: {e:?}"
                    );
                    format!("the execution: {e:?}")
                }
                Ok(_) => panic!(
                    "an Indexed leaf at blowup {other} executed over a block at blowup {own}"
                ),
            },
        };
        println!(
            "RATE INDEXED LEAF REFUSAL: a block at blowup {own}, a leaf at {other}: {refusal}"
        );
    }
}

/// ★ The group opening is the leaf's constant too: a plan derived for the
/// other mode, over a block proved under one, has no leaf that executes the
/// proof's groups — the leaf programs of one mode refuse the other mode's
/// base, both ways, whichever check or arena shape refuses first. The honest
/// pairs execute.
#[test]
#[ignore = "proves small blocks and executes their leaves; box tier"]
fn a_leaf_of_one_group_opening_refuses_the_others_base() {
    use multilinear::whir_chain::GroupFold;
    let base = crate::hash_pin::BLOCK_BASE;
    let indexed = indexed_format(base, ArgueFormat::BATCHED);
    let per_poly = BlockFormat {
        group: GroupFold::PerPoly,
        ..indexed
    };
    for (label, proved, other) in [
        ("an Indexed base under PerPoly leaves", &indexed, &per_poly),
        ("a PerPoly base under Indexed leaves", &per_poly, &indexed),
    ] {
        let (elf, proof) = small_block("all_instructions_64", proved);
        let honest = plan_of(&elf, &proof, proved, Some(2));
        for k in 0..honest.partition().num_leaves() {
            run_leaf(&honest, &proof, k, LeafChecks::ALL)
                .unwrap_or_else(|e| panic!("{label}: the honest leaf {k} refused: {e}"));
        }
        let crossed = plan_of(&elf, &proof, other, Some(2));
        // `run_leaf` without its assertion: an arena of another length than
        // the program hints is one more way the crossed leaf refuses.
        let crossed_leaf = |k: usize| -> Result<(), String> {
            let program = leaf_program_with(&crossed, k, LeafChecks::ALL)?;
            let arenas = block_leaf_arena(&crossed, &proof, k)?;
            if program.arena_schema.lens != vec![arenas[0].len() as u32] {
                return Err(format!(
                    "the arena holds {} words, the program hints {:?}",
                    arenas[0].len(),
                    program.arena_schema.lens
                ));
            }
            execute(
                &program,
                &arenas,
                &program.hasher(<BlockFamily as ProofFamily>::SOCKET),
            )
            .map(|_| ())
            .map_err(|e| format!("{e:?}"))
        };
        // A hint builder that cannot read the other mode's openings may stop
        // by a panic rather than an error: the leaf has no arena either way.
        let crossed_leaf = |k: usize| -> Result<(), String> {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| crossed_leaf(k)))
                .unwrap_or_else(|_| Err("the hint builder stopped (a panic)".to_string()))
        };
        let refused = (0..crossed.partition().num_leaves())
            .filter(|&k| crossed_leaf(k).is_err())
            .count();
        println!(
            "ONECHAIN CROSS LEAF {label}: {refused} of {} leaves refuse",
            crossed.partition().num_leaves()
        );
        assert!(
            refused > 0,
            "{label}: a leaf of the other mode executed the base"
        );
        // Every leaf over a group the two modes open differently — one of
        // two or more polynomials — refuses.
        let frame = block_whir::block_frame(
            proof.statement(),
            &elf,
            &ProofOptions::default_test_options(),
            proved,
        )
        .expect("the frame");
        let differ: Vec<usize> = frame
            .stack_layouts
            .iter()
            .enumerate()
            .filter(|(_, layout)| layout.num_polys() >= 2)
            .map(|(g, _)| g)
            .collect();
        assert!(
            !differ.is_empty(),
            "{label}: a group of several polynomials"
        );
        for k in 0..crossed.partition().num_leaves() {
            if crossed
                .partition()
                .leaf(k)
                .iter()
                .any(|g| differ.contains(g))
            {
                assert!(
                    crossed_leaf(k).is_err(),
                    "{label}: leaf {k} holds a group the modes open differently and executed"
                );
            }
        }
    }
}

fn indexed_leaves_execute_and_refuse_a_grouped_forgery(argue: ArgueFormat) {
    use multilinear::whir_chain::RoundOpenings;
    let base = crate::hash_pin::BLOCK_BASE;
    // A grouped opening holds one round-0 tree a polynomial; one tree a run's
    // block leaves are `lean_block_leaves_execute_and_refuse_a_tampered_witness`'s.
    let mut format = indexed_format(base, argue);
    format.zf.whir_trees = multilinear::whir_chain::Round0Trees::Each;
    let (elf, proof) = small_block("all_instructions_64", &format);
    let plan = plan_of(&elf, &proof, &format, Some(2));
    let grouped: Vec<(usize, usize)> = proof
        .proof
        .columns
        .iter()
        .enumerate()
        .flat_map(|(g, stack)| {
            stack
                .polys
                .iter()
                .enumerate()
                .filter(|(_, chain)| {
                    matches!(chain.rounds[0].openings, RoundOpenings::BaseGrouped(_))
                })
                .map(move |(i, _)| (g, i))
        })
        .collect();
    assert!(!grouped.is_empty(), "{base:?}: a grouped chain");

    let words = leaves_words(&plan, &proof);
    let layout = plan.child_layout();
    let sum = words
        .iter()
        .fold(FEE::zero(), |acc, w| acc + ext_of(&w[layout.sum()]));
    assert_eq!(sum, FEE::zero(), "{base:?}: the leaves' shares cancel");

    let per_poly = BlockFormat {
        group: multilinear::whir_chain::GroupFold::PerPoly,
        ..format
    };
    let apart = plan_of(&elf, &proof, &per_poly, Some(2));
    for (g, (&one, &many)) in plan.costs().iter().zip(apart.costs()).enumerate() {
        let runs = proof.proof.columns[g].polys.len();
        assert!(one <= many, "{base:?} group {g}: {one} against {many}");
        if grouped.iter().any(|&(gg, _)| gg == g) {
            assert!(one < many, "{base:?} group {g}: {runs} chains");
        }
    }
    println!(
        "ONECHAIN BLOCK {base:?}: {} groups, grouped chains {grouped:?}, costs {:?} (per \
             polynomial {:?}), leaves {:?}",
        plan.num_groups(),
        plan.costs(),
        apart.costs(),
        plan.partition().leaves()
    );

    // A value of tree 1's block at query 1 in the first grouped chain: the
    // host refuses it at that chain's opening (reported as the run's first
    // polynomial), and the leaf holding the group at tree 1's opening at
    // query 1 — the first failing check in program order, against the
    // honest leaf, which executes.
    let (g, i) = grouped[0];
    let mut forged = proof.clone();
    match &mut forged.proof.columns[g].polys[i].rounds[0].openings {
        RoundOpenings::BaseGrouped(round) => round.current[1][1].values[0] += FE::one(),
        _ => unreachable!("a grouped round 0"),
    }
    let opts = ProofOptions::default_test_options();
    let frame = block_whir::block_frame(proof.statement(), &elf, &opts, &format).expect("frame");
    let run = multilinear::stacked_eval::index_chains(
        frame.stack_layouts[g].num_polys(),
        multilinear::whir_chain::GroupFold::Indexed,
    )[i]
        .clone();
    let refusal = block_whir::verify_block_whir_traced(
        &forged,
        &elf,
        &opts,
        &format,
        false,
        stark::multilinear_table::batched::VerifierChecks::ALL,
    )
    .expect("the statement frames");
    assert!(
        matches!(
            refusal,
            Err(block_whir::BlockRefusal::Proof(
                multilinear::Error::ColumnOpeningRejected { column }
            )) if column == run.start
        ),
        "{base:?}: the host refuses group {g} chain {i}'s opening, got {refusal:?}"
    );
    let k = (0..plan.partition().num_leaves())
        .find(|&k| plan.partition().leaf(k).contains(&g))
        .expect("a leaf holds the group");
    use super::whir_chain::onechain_steps::{self, Step};
    let (program, marks) = onechain_steps::record(|| {
        leaf_program_with(&plan, k, LeafChecks::ALL).expect("the leaf emits")
    });
    let hasher = program.hasher(crate::hash_pin::BLOCK_HASHER);
    let honest = block_leaf_arena(&plan, &proof, k).expect("the honest arena");
    super::executor::execute_serial(&program, &honest, &hasher).expect("the honest leaf executes");
    let forged_arena = block_leaf_arena(&plan, &forged, k).expect("the forged arena");
    let error = super::executor::execute_serial(&program, &forged_arena, &hasher)
        .expect_err("the leaf refuses the forgery");
    assert_eq!(
        onechain_steps::failed_at(&program, &marks, &error),
        Some((
            Some(run.start),
            Step::Opening {
                round: 0,
                query: 1,
                tree: 1
            }
        )),
        "{base:?}: leaf {k} refuses group {g} chain {i} at tree 1's opening, got {error:?}"
    );
    assert!(
        run_leaf(&plan, &forged, k, LeafChecks::ALL).is_err(),
        "{base:?}: and on the production schedule"
    );
}

/// The code review's M-g: a small `Indexed` block under a stack of
/// `2^stack` and `group_polys` polynomials a group, its prepared stack forged
/// in one chain, at the block and in its leaf.
///
/// The block proves and verifies ([`small_block`]); every leaf executes and the
/// shares cancel. `pick` chooses, from the prepared stacks' chains — `(stack,
/// chain, width)`, a width of 1 being a per-polynomial chain — the one to
/// forge: a value of its round-0 block at query 1, in tree 1 of a grouped
/// chain or the one tree of another. The host must refuse at that stack's
/// opening, reported as the run's first polynomial, and the leaf holding the
/// stack's group at that tree's opening at query 1 under the chain's own mark.
/// The forgery touches the prepared opening alone, and the honest leaf
/// executes.
fn forged_prepared_chain(
    base: stark::proof::options::BaseFormat,
    argue: ArgueFormat,
    stack: usize,
    group_polys: usize,
    pick: impl Fn(&[(usize, usize, usize)]) -> Option<(usize, usize, usize)>,
) {
    use super::whir_chain::onechain_steps::{self, Step};
    use multilinear::whir_chain::{GroupFold, RoundOpenings};
    let small = indexed_format(base, argue);
    let mut zf = small.zf;
    zf.whir_stack = StackVars::new(stack).expect("a valid stack");
    // The forged tree is one of a grouped opening's, one a polynomial.
    zf.whir_trees = multilinear::whir_chain::Round0Trees::Each;
    let format = BlockFormat {
        zf,
        group_polys,
        ..small
    };
    let (elf, proof) = small_block("all_instructions_64", &format);
    let chains: Vec<(usize, usize, usize)> = proof
        .prepared
        .iter()
        .enumerate()
        .flat_map(|(k, opening)| {
            opening.polys.iter().enumerate().map(move |(i, chain)| {
                let width = match &chain.rounds[0].openings {
                    RoundOpenings::BaseGrouped(g) => g.current.first().map_or(0, Vec::len),
                    _ => 1,
                };
                (k, i, width)
            })
        })
        .collect();
    println!(
        "ONECHAIN PREPARED {:?} stack 2^{stack}: {} groups, prepared chains (stack, chain, width) \
         {chains:?}",
        base.hash,
        proof.groups.len()
    );
    let (k, i, width) = pick(&chains).unwrap_or_else(|| {
        panic!(
            "{:?} stack 2^{stack}: the prepared stacks' chains {chains:?} hold none to forge",
            base.hash
        )
    });

    let plan = plan_of(&elf, &proof, &format, None);
    let words = leaves_words(&plan, &proof);
    let layout = plan.child_layout();
    let sum = words
        .iter()
        .fold(FEE::zero(), |acc, w| acc + ext_of(&w[layout.sum()]));
    assert_eq!(
        sum,
        FEE::zero(),
        "{:?}: the leaves' shares cancel",
        base.hash
    );

    let prepared = &plan.prepared()[k];
    let run =
        multilinear::stacked_eval::index_chains(prepared.layout.num_polys(), GroupFold::Indexed)[i]
            .clone();
    assert_eq!(run.len(), width, "the proof's chain is the derived run");
    let mut forged = proof.clone();
    let tree = match &mut forged.prepared[k].polys[i].rounds[0].openings {
        RoundOpenings::BaseGrouped(round) => {
            round.current[1][1].values[0] += FE::one();
            1
        }
        RoundOpenings::Base(round) | RoundOpenings::BaseJoint(round) => {
            round.current[1].values[0] += FE::one();
            0
        }
        RoundOpenings::Extension(_) => unreachable!("round 0 is base-field"),
    };
    let opts = ProofOptions::default_test_options();
    let refusal = block_whir::verify_block_whir_traced(
        &forged,
        &elf,
        &opts,
        &format,
        false,
        stark::multilinear_table::batched::VerifierChecks::ALL,
    )
    .expect("the statement frames");
    assert!(
        matches!(
            refusal,
            Err(block_whir::BlockRefusal::Proof(
                multilinear::Error::ColumnOpeningRejected { column }
            )) if column == run.start
        ),
        "{:?}: the host refuses prepared stack {k} chain {i}'s opening, got {refusal:?}",
        base.hash
    );
    let g = prepared.group;
    let leaf = (0..plan.partition().num_leaves())
        .find(|&l| plan.partition().leaf(l).contains(&g))
        .expect("a leaf holds the group");
    let (program, marks) = onechain_steps::record(|| {
        leaf_program_with(&plan, leaf, LeafChecks::ALL).expect("the leaf emits")
    });
    let hasher = program.hasher(crate::hash_pin::BLOCK_HASHER);
    let honest = block_leaf_arena(&plan, &proof, leaf).expect("the honest arena");
    super::executor::execute_serial(&program, &honest, &hasher).expect("the honest leaf executes");
    let forged_arena = block_leaf_arena(&plan, &forged, leaf).expect("the forged arena");
    let error = super::executor::execute_serial(&program, &forged_arena, &hasher)
        .expect_err("the leaf refuses the forgery");
    assert_eq!(
        onechain_steps::failed_at(&program, &marks, &error),
        Some((
            Some(run.start),
            Step::Opening {
                round: 0,
                query: 1,
                tree
            }
        )),
        "{:?}: leaf {leaf} refuses prepared stack {k} chain {i} at tree {tree}'s opening, got \
         {error:?}",
        base.hash
    );
    println!(
        "ONECHAIN PREPARED {:?} stack 2^{stack}: REFUSED prepared stack {k} chain {i} (run {run:?}) \
         — host at its opening, leaf {leaf} of {} at tree {tree}'s opening at query 1",
        base.hash,
        plan.partition().num_leaves()
    );
}

/// The code review's M-g: a PREPARED stack opened by a GROUPED chain. Under a
/// stack of 2^8, DECODE's five ELF-derived columns (2^7 rows for this program)
/// stack into three polynomials — one chain of three, slot 3 absent — while
/// twelve polynomials a group keep each group's cells those of the 2^10
/// format. The grouped prepared chain is forged in tree 1.
#[test]
#[ignore = "proves small blocks and executes their leaves; box tier"]
fn a_grouped_prepared_stack_verifies_and_its_leaf_refuses_a_forgery() {
    for argue in [ArgueFormat::PerTable, ArgueFormat::BATCHED] {
        forged_prepared_chain(crate::hash_pin::BLOCK_BASE, argue, 8, 12, |chains| {
            chains.iter().copied().find(|&(_, _, width)| width >= 2)
        });
    }
}

/// The code review's M-g: a prepared stack SPLIT into two chains. Under a stack
/// of 2^7 each of DECODE's five 2^7-row columns is a polynomial of its own:
/// runs [4, 1]. The LAST chain — whose roots are the stack's derived roots from
/// polynomial 4 on — is forged, so each chain's slice of the derived roots
/// (`roots[run]`) is what refuses it, by position.
#[test]
#[ignore = "proves small blocks and executes their leaves; box tier"]
fn a_split_prepared_stack_refuses_a_forgery_in_its_last_chain() {
    for argue in [ArgueFormat::PerTable, ArgueFormat::BATCHED] {
        split_prepared_stack_refuses_a_forgery_in_its_last_chain(argue);
    }
}

fn split_prepared_stack_refuses_a_forgery_in_its_last_chain(argue: ArgueFormat) {
    forged_prepared_chain(crate::hash_pin::BLOCK_BASE, argue, 7, 24, |chains| {
        chains.iter().copied().rfind(|&(k, i, _)| {
            i >= 1
                && chains
                    .iter()
                    .any(|&(kk, ii, w)| kk == k && ii == 0 && w >= 2)
        })
    });
}
