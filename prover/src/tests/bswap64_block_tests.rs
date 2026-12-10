//! The byte-swap call's table on a block (`tables::bswap64`, kind 20): a block
//! that makes ECALL −24 proves and verifies under the word memory format,
//! streamed and from a windowed build, states one BSWAP64 table and commits
//! the executor's swaps; with the kind left out the CPU's calls have no
//! receiver and only the bus balance refuses it.

use crate::block_whir::{
    self, BlockFormat, BlockWhirProof, Deviations, prove_block_whir_with, verify_block_whir,
};
use crate::call_tables::CallTable;
use crate::tables::MaxRowsConfig;
use crate::test_utils::asm_elf_bytes;
use stark::multilinear_table::batched::VerifierChecks;
use stark::proof::options::ProofOptions;

fn words_format() -> BlockFormat {
    BlockFormat::production().with_page_run(0)
}

fn options() -> crate::block_whir::BlockOptions {
    super::block_whir_tests::streamed(MaxRowsConfig::small(), 3, 9)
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

/// `test_bswap64.s`'s committed bytes: the swaps, then the bitmap of a
/// one-byte JUMPDEST code.
fn swaps() -> Vec<u8> {
    let x = 0x0123_4567_89ab_cdefu64;
    [
        x.swap_bytes(),
        0,
        u64::MAX,
        0xffu64.swap_bytes().wrapping_mul(2),
        x,
        x.swap_bytes(),
        1,
    ]
    .iter()
    .flat_map(|w| w.to_le_bytes())
    .collect()
}

/// ★ A block of byte swaps proves and verifies, streamed and from a windowed
/// build: nine calls (x10 read by the next instruction, calls back to back)
/// and a JUMPDEST call (the call tables in kind order), one BSWAP64 table
/// stated, its public output the executor's swaps, and it is
/// refused with the kind left out (only the balance refuses: the CPU's calls
/// have no receiver).
#[test]
fn a_bswap64_block_proves_and_verifies() {
    let elf = asm_elf_bytes("test_bswap64");
    let test = ProofOptions::default_test_options();
    let (proof, _) = prove_block_whir_with(
        &elf,
        &[],
        &test,
        &words_format(),
        &options(),
        &Deviations::default(),
    )
    .expect("the block proves");
    let stated = vec![
        [CallTable::Jumpdest.id(), 1],
        [CallTable::JumpdestStep.id(), 1],
        [CallTable::Bswap64.id(), 1],
    ];
    assert_eq!(proof.call_tables, stated);
    assert_eq!(proof.public_output, swaps());
    assert!(verify_block_whir(&proof, &elf, &test, &words_format()).unwrap_or(false));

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
            &Deviations::default(),
            true,
            &|_, _| {},
            &mut stamps,
        )
        .expect("the build proves")
    };
    let windowed = built(&[]);
    assert_eq!(windowed.call_tables, stated);
    assert_eq!(windowed.public_output, proof.public_output);
    assert!(verdict(&windowed, &elf, VerifierChecks::ALL));
    let forged = built(&[CallTable::Bswap64]);
    assert!(!verdict(&forged, &elf, VerifierChecks::ALL));
    let unbalanced = VerifierChecks {
        balance: false,
        ..VerifierChecks::ALL
    };
    assert!(
        verdict(&forged, &elf, unbalanced),
        "only the balance refuses"
    );
}
