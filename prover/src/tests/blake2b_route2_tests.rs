//! BLAKE2F blocks on route 2's default chain, including mixed class labels at a small stack.

use crate::block_whir::{self, BlockFormat, Deviations, prove_block_whir_with, slot_plan};
use crate::call_tables::CallTable;
use crate::tables::MaxRowsConfig;
use crate::test_utils::asm_elf_bytes;
use stark::proof::options::ProofOptions;

/// T1: the honest BLAKE2B block (five calls, rounds cut at 32 rows: three round tables) through
/// the REAL prover on a stack of 2^10 cells, so each BLAKE2B table is a group of its own: the slot
/// machine and packer still agree on commit labels and canonical order. The BLAKE2B group fits F
/// in the 160-bit suite. Each BLAKE2B_ROUND group exceeds the four-polynomial limit. The base
/// verifies and level 1's closed program executes on it.
#[test]
fn a_blake2b_block_through_the_real_prover_on_a_small_stack_verifies() {
    use crate::lfm::executor::execute;
    use crate::lfm::whir_block::block_leaf_arena;
    let elf = asm_elf_bytes("test_blake2b");
    let test = ProofOptions::default_test_options();
    let mut format = BlockFormat::production().with_page_run(0);
    format.zf.whir_stack = multilinear::whir_chain::StackVars::new(10).expect("a valid stack");
    format.max_groups = block_whir::BLOCK_MAX_GROUPS;
    let options = super::block_whir_tests::streamed(MaxRowsConfig::small(), 3, 9);
    let deviations = Deviations {
        blake2b_admission_target: Some(u64::MAX),
        blake2b_round_cut: Some(32),
        ..Deviations::default()
    };
    let (proof, _) = prove_block_whir_with(&elf, &[], &test, &format, &options, &deviations)
        .expect("the block proves");
    assert_eq!(
        proof.call_tables,
        vec![
            [CallTable::Blake2b.id(), 1],
            [CallTable::Blake2bRound.id(), 3]
        ]
    );
    assert!(
        block_whir::verify_block_whir(&proof, &elf, &test, &format).unwrap_or(false),
        "the base verifies"
    );
    let frame =
        block_whir::block_frame(proof.statement(), &elf, &test, &format).expect("the frame");
    let tables = slot_plan::frame_group_tables(&frame);
    let classes = slot_plan::frame_classes(&frame);
    let blake2b: Vec<usize> = (0..tables.len())
        .filter(|&g| tables[g].iter().any(|t| t.0.starts_with("BLAKE2B")))
        .collect();
    assert_eq!(blake2b.len(), 4, "four BLAKE2B groups: {tables:?}");
    for &g in &blake2b {
        let calls = tables[g].iter().any(|(kind, _)| kind == "BLAKE2B");
        assert_eq!(
            frame.stack_layouts[g].num_polys() <= slot_plan::MAXP,
            calls,
            "only the call group fits the F polynomial budget"
        );
        assert_eq!(
            classes[g],
            (calls && cfg!(feature = "route2-160")).then_some('F'),
            "group {g}: {tables:?}"
        );
    }
    let labels = slot_plan::frame_labels(&frame);
    assert!(
        labels.windows(2).all(|w| w[0] < w[1]),
        "the statement's groups in label order: {labels:x?}"
    );
    let plan = crate::lfm::levels::level_plan(&elf, &test, &format, proof.statement(), None)
        .expect("the level plan derives");
    let closed = plan.closed_block_program().expect("level 1 emits");
    let arena = block_leaf_arena(&plan, &proof, 0).expect("the arena");
    execute(&closed, &arena).expect("level 1 accepts the honest block");
}
