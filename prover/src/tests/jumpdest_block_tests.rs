//! The JUMPDEST call's tables on a block (`tables::jumpdest`, kinds 18 and
//! 19): a block that makes ECALL −23 proves and verifies under the word memory
//! format, streamed and from a windowed build, states one JUMPDEST table and
//! one step table, and commits the executor's bitmaps; with both kinds left
//! out the CPU's calls have no receiver and only the bus balance refuses it.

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

/// `test_jumpdest.s`'s committed bytes: its codes' bitmaps, from the
/// executor's walk of each code as the program holds it.
fn bitmaps() -> Vec<u8> {
    use executor::jumpdest::analyze;
    let code = |n: usize| {
        let mut c = vec![0x5b, 0x60, 0x5b, 0x5b, 0x01];
        while c.len() < 62 {
            c.extend([0x80, 0x5b]);
        }
        c.truncate(62);
        c.push(0x62);
        c.resize(n, 0x5b);
        c
    };
    let mut cut = code(63);
    cut.push(0x7f);
    [
        analyze(&code(65)),
        analyze(&[0x5b]),
        analyze(&cut),
        analyze(&code(130)),
    ]
    .concat()
    .iter()
    .flat_map(|w| w.to_le_bytes())
    .collect()
}

/// ★ A block of JUMPDEST calls proves and verifies, streamed and from a
/// windowed build: four calls (a PUSH across the 64-byte word, one byte, a
/// PUSH32 cut by the end, a bitmap over its own code), one JUMPDEST table and
/// one step table stated, its public output the executor's bitmaps, and it is
/// refused with both kinds left out (only the balance refuses: the CPU's
/// calls have no receiver).
#[test]
fn a_jumpdest_block_proves_and_verifies() {
    let elf = asm_elf_bytes("test_jumpdest");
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
    ];
    assert_eq!(proof.call_tables, stated);
    assert_eq!(proof.public_output, bitmaps());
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
    let forged = built(&[CallTable::Jumpdest, CallTable::JumpdestStep]);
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
