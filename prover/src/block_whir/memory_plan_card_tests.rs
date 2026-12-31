//! The memory plan of a production prove on the card: made where the finish
//! states its tables, and the only prove whose host trees are charged.

use std::sync::Mutex;

use super::regen::Workload;
use super::*;

/// What the last plan was made from.
static LAST: Mutex<Option<Workload>> = Mutex::new(None);

pub(super) fn note(work: Workload) {
    *LAST.lock().unwrap_or_else(|e| e.into_inner()) = Some(work);
}

/// ★ The plan reads the tables the finish counted, none of which the walk
/// knows, and the prove's declined trees are charged from then on. A prove no
/// plan covers makes none, and its trees are not charged: one with a test's
/// own target, and every prove of a process that splits its work on two cards.
#[test]
fn the_plan_reads_the_stated_tables_and_charges_only_its_own_prove() {
    assert!(
        math_cuda::device::card_count() >= 1,
        "this test needs a card: only a card's prove has a memory plan"
    );
    // The plan prices a prove only on a card already started, as the levels'
    // driver or the pool's lock has by then; the test tier runs with no pool.
    math_cuda::device::backend().expect("the card starts");
    let format = BlockFormat::DEFAULT;
    crate::zf_format::ZfFormat::install(format.zf).expect("install the format");
    let opts = crate::lfm::proof::block_base_options_under(&format.zf);
    let options = BlockOptions::production();
    let elf = crate::test_utils::asm_elf_bytes("test_keccak256");
    let prove = |deviations: &Deviations| {
        prove_block_whir_local_with(&elf, &[], &opts, &format, &options, deviations)
            .expect("proves");
        (
            LAST.lock().unwrap_or_else(|e| e.into_inner()).take(),
            multilinear::logup::host_trees_are_charged(),
        )
    };
    let (work, charged) = prove(&Deviations::default());
    if options.calibrated_memory(&format) {
        let work = work.expect("the plan ran");
        assert!(work.cycles > 0 && work.tables.priced(), "{work:?}");
        assert!(charged);
        eprintln!("one card: planned from {work:?}");
    } else {
        assert!(
            work.is_none() && !charged,
            "two cards: no plan, every tree built"
        );
        eprintln!("two cards: no plan");
    }

    // A target of a test's own: no plan covers the prove.
    let (_, charged) = prove(&Deviations {
        memory_target: Some(u64::MAX),
        ..Deviations::default()
    });
    assert!(!charged, "its trees are all built");
}
