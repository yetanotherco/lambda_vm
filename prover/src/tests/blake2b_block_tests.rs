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
            ..Deviations::default()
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
            &Deviations::default(),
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
