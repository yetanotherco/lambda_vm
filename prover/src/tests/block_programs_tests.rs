//! The programs the classic whole-run prover's tests proved (`prove_elfs_tests`, deleted with that
//! builder), each proved and verified through the block path: the windowed build, the word
//! memory format, the in-row register format (`BlockFormat::production()`). A program that calls
//! a chip the word format takes no call of yet (BLAKE3, ECSM, KECCAK's permute mode through
//! IS_WH) is refused by the word walk instead, naming the syscall (`word_walk::refuse_syscall`;
//! the verifier refuses those chips' counts too, `block_whir::chip_tables`); a refusal of any
//! other kind fails the test.

use crate::block_whir::{BlockFormat, Deviations, prove_block_whir_with, verify_block_whir};
use crate::tables::MaxRowsConfig;
use crate::test_utils::asm_elf_bytes;
use stark::proof::options::ProofOptions;

/// What a program's block prove does: it proves and verifies, or it is refused because it
/// calls a chip the word format does not take yet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Outcome {
    Proves,
    ChipRefused,
}

use Outcome::{ChipRefused, Proves};

/// Every program the deleted `prove_elfs_tests` proved, and its outcome under the block path.
const PROGRAMS: [(&str, Outcome); 38] = [
    ("sub", Proves),
    ("sub_neg_result", Proves),
    ("comprehensive_test", Proves),
    ("sign_ext_edge_cases_8", Proves),
    ("misalign_lh", Proves),
    ("misalign_lhu", Proves),
    ("misalign_lw", Proves),
    ("misalign_lwu", Proves),
    ("misalign_ld", Proves),
    ("misalign_sh", Proves),
    ("misalign_sw", Proves),
    ("misalign_sd", Proves),
    ("mulw_overflow", Proves),
    ("divuw_high_bit", Proves),
    ("remuw_high_bit", Proves),
    ("divw_zero", Proves),
    ("remw_overflow", Proves),
    ("remw_zero", Proves),
    ("fence", Proves),
    ("test_lb_lh_8", Proves),
    ("test_sb_sh_8", Proves),
    ("lw_sw", Proves),
    ("test_memw_split_ts", Proves),
    ("all_branches_16", Proves),
    ("all_loadstore_32", Proves),
    ("arith_8", Proves),
    ("test_add_8", Proves),
    ("deep_stack", Proves),
    ("heap_alloc", Proves),
    ("test_commit_4", Proves),
    ("test_keccak256", Proves),
    ("test_ecrec", Proves),
    ("test_keccak", ChipRefused),
    ("test_keccak_multi", ChipRefused),
    ("test_blake3", ChipRefused),
    ("test_blake3_absorb", ChipRefused),
    ("test_ecsm", ChipRefused),
    ("test_ecsm_multi", ChipRefused),
];

/// Each program proves and verifies as a block (or is refused by name, see the module docs).
///
/// Mutation: a program's outcome flipped in the table fails it (a proof where a refusal was
/// expected, or the other way).
#[test]
fn the_classic_provers_programs_prove_and_verify_as_blocks() {
    let _ecrec = crate::tables::trace_builder::ecrec_forge_free();
    let format = BlockFormat::production();
    let options = super::block_whir_tests::options(MaxRowsConfig::small(), 3);
    let proof_options = ProofOptions::default_test_options();
    let mut wrong = Vec::new();
    for (name, outcome) in PROGRAMS {
        let elf = asm_elf_bytes(name);
        let proved = prove_block_whir_with(
            &elf,
            &[],
            &proof_options,
            &format,
            &options,
            &Deviations::default(),
        );
        let got = match proved {
            Ok((proof, _)) => match verify_block_whir(&proof, &elf, &proof_options, &format) {
                Ok(true) => Proves,
                other => {
                    wrong.push(format!("{name}: proved but did not verify: {other:?}"));
                    continue;
                }
            },
            Err(e)
                if e.to_string()
                    .contains("the word memory format proves no syscall but")
                    && e.to_string().contains(
                        "HINT, ECSM, BLAKE3 and Keccak permutation calls are not provable",
                    ) =>
            {
                ChipRefused
            }
            Err(e) => {
                wrong.push(format!("{name}: refused, not by a chip: {e}"));
                continue;
            }
        };
        eprintln!("BLOCK PROGRAM {name}: {got:?}");
        if got != outcome {
            wrong.push(format!("{name}: {got:?}, expected {outcome:?}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// (f) The six Ecall receivers carry pairwise-distinct syscall numbers.
///
/// This is the premise the whole omission argument rests on: CPU sends the
/// syscall number as trace data, each receiver matches its own constant, and
/// BLAKE3's is matched by no other table — so removing BLAKE3 leaves its sends
/// unreceivable rather than absorbed by a neighbour. That is currently true by
/// inspection of six literals in five files, which is exactly the kind of fact
/// that stops being true silently.
///
/// A collision here would not be a failed test so much as a soundness break: two
/// tables sharing a number could receive each other's sends, and a workload
/// using one could be proved with only the other present.
#[test]
fn the_ecall_receiver_syscall_numbers_are_pairwise_distinct() {
    use executor::vm::instruction::execution::{
        BLAKE3_SYSCALL_NUMBER, DMA_MEMCPY_SYSCALL_NUMBER, DMA_MEMSET_SYSCALL_NUMBER,
        ECSM_SYSCALL_NUMBER, HINT_SYSCALL_NUMBER, KECCAK_SYSCALL_NUMBER,
    };

    // HALT and COPY's `write` spell their numbers inline in their receivers
    // (`tables/halt.rs`, `tables/copy.rs`) rather than via a shared constant.
    const HALT_SYSCALL_NUMBER: u64 = 93;
    const WRITE_SYSCALL_NUMBER: u64 = 64;

    let receivers = [
        ("HALT", HALT_SYSCALL_NUMBER),
        ("COPY write", WRITE_SYSCALL_NUMBER),
        ("COPY memcpy", DMA_MEMCPY_SYSCALL_NUMBER),
        ("COPY memset", DMA_MEMSET_SYSCALL_NUMBER),
        ("KECCAK", KECCAK_SYSCALL_NUMBER),
        ("BLAKE3", BLAKE3_SYSCALL_NUMBER),
        ("ECSM", ECSM_SYSCALL_NUMBER),
        ("HINT", HINT_SYSCALL_NUMBER),
    ];

    for (i, (name_a, a)) in receivers.iter().enumerate() {
        for (name_b, b) in &receivers[i + 1..] {
            assert_ne!(
                a, b,
                "{name_a} and {name_b} share an Ecall syscall number — either could \
                 receive the other's sends, and omitting one table would stop being \
                 detectable"
            );
        }
    }

    // The split the receivers actually compare on is (lo32, hi32), so equal
    // halves would collide even with distinct u64s.
    let halves: Vec<(u32, u32)> = receivers
        .iter()
        .map(|(_, n)| ((n & 0xFFFF_FFFF) as u32, (n >> 32) as u32))
        .collect();
    for (i, a) in halves.iter().enumerate() {
        for b in &halves[i + 1..] {
            assert_ne!(a, b, "two receivers agree on both 32-bit halves");
        }
    }
}
