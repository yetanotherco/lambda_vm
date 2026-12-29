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
/// plan covers makes none, and its trees are not charged.
#[test]
fn the_plan_reads_the_stated_tables_and_charges_only_its_own_prove() {
    assert!(
        math_cuda::device::card_count() >= 1,
        "this test needs a card: only a card's prove has a memory plan"
    );
    let format = BlockFormat::DEFAULT;
    crate::zf_format::ZfFormat::install(format.zf).expect("install the format");
    let opts = crate::lfm::proof::block_base_options_under(&format.zf);
    let options = BlockOptions::production();
    let elf = crate::test_utils::asm_elf_bytes("test_keccak256");
    let prove = |deviations: &Deviations| {
        prove_block_whir_with(&elf, &[], &opts, &format, &options, deviations).expect("proves");
        (
            LAST.lock().unwrap_or_else(|e| e.into_inner()).take(),
            multilinear::logup::host_trees_are_charged(),
        )
    };
    let (work, charged) = prove(&Deviations::default());
    let work = work.expect("the plan ran");
    assert!(work.cycles > 0 && work.keccak_rnd > 0, "{work:?}");
    assert!(charged);

    // A target of a test's own: no plan covers the prove.
    let (_, charged) = prove(&Deviations {
        memory_target: Some(u64::MAX),
        ..Deviations::default()
    });
    assert!(!charged, "its trees are all built");
}
