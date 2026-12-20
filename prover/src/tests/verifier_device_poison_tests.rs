//! ⛔ No verifier reaches the card, in a `cuda` build too (the owner's rule:
//! the verifier runs on the CPU). Every device entry of the process is
//! poisoned (`math_cuda::device::set_device_poisoned`: the card set, its
//! count, every page-locked host allocation or registration panics and is
//! counted) while the default verifiers run:
//!
//! - the levels file `cli verify` reads (the shipped test-security fixture),
//! - the 0x88 range file (its shipped fixture),
//! - the default base, proved on the card first and then verified as
//!   `cli prove-base`'s host verify does, in the same process.
//!
//! Box tier, `#[ignore]` (a card, run alone): listed in
//! `.config/cuda-identity-tests.txt`. The static twin is
//! `multilinear::verifier_host_census_tests`.

use crate::block_whir::{BlockFormat, BlockOptions, prove_block_whir_local, verify_block_whir};
use crate::lfm::{last_level::ProofCompression, levels_file::BlockLevelsFile};

/// Poisons every device entry until dropped.
struct Poisoned;

impl Poisoned {
    fn on() -> Self {
        math_cuda::device::set_device_poisoned(true);
        Poisoned
    }
}

impl Drop for Poisoned {
    fn drop(&mut self) {
        math_cuda::device::set_device_poisoned(false);
    }
}

/// `f` run with the device poisoned: its result, after checking that no
/// device entry was reached (a caller that caught the panic and fell back
/// still counts).
fn poisoned<R>(what: &str, f: impl FnOnce() -> R) -> R {
    let before = math_cuda::device::device_poison_hits();
    let out = {
        let _poison = Poisoned::on();
        f()
    };
    assert_eq!(
        math_cuda::device::device_poison_hits(),
        before,
        "{what}: a verifier reached the card"
    );
    out
}

#[test]
#[ignore = "needs a card; box tier"]
fn every_default_verifier_runs_with_the_device_poisoned() {
    // The poison is live: a device entry under it panics and is counted.
    let before = math_cuda::device::device_poison_hits();
    let reached = {
        let _poison = Poisoned::on();
        std::panic::catch_unwind(math_cuda::device::card_count).is_err()
    };
    assert!(reached, "the poison must panic at a device entry");
    assert_eq!(math_cuda::device::device_poison_hits(), before + 1);
    assert!(
        math_cuda::device::card_count() >= 1,
        "this test needs a card: the prover below must run on it"
    );

    // The levels file `cli verify` reads, and the 0x88 range file.
    let elf = include_bytes!("../lfm/testdata/basic-program.elf");
    let bytes = include_bytes!("../lfm/testdata/basic-program-levels-v14.wproof");
    let (level, file) = BlockLevelsFile::from_published(bytes, Some(ProofCompression::DEFAULT))
        .expect("the levels fixture reads");
    poisoned("the levels verifier", || {
        file.verify_compression(elf, level)
    })
    .expect("the levels fixture verifies on the host");
    let range_elf = include_bytes!("../lfm/testdata/range-levels-v88.elf");
    let range_bytes = include_bytes!("../lfm/testdata/range-levels-v88.wproof");
    let (range_level, range) =
        BlockLevelsFile::from_range_published(range_bytes, Some(ProofCompression::Three))
            .expect("the range fixture reads");
    poisoned("the range verifier", || {
        range.verify_range_compression(range_elf, range_level)
    })
    .expect("the range fixture verifies on the host");

    // The default base, proved on the card, then verified in the same
    // process with the card poisoned.
    let format = BlockFormat::DEFAULT;
    crate::zf_format::ZfFormat::install(format.zf).expect("install the format");
    let opts = crate::lfm::proof::block_base_options_under(&format.zf);
    let elf = crate::test_utils::asm_elf_bytes("all_instructions_64");
    let (proof, _) = prove_block_whir_local(&elf, &[], &opts, &format, &BlockOptions::production())
        .expect("the default base proves on the card");
    assert!(
        poisoned("the base verifier", || verify_block_whir(
            &proof, &elf, &opts, &format
        ))
        .expect("the base verifier runs"),
        "the default base verifies on the host"
    );
}
