//! The programs the classic whole-run prover's tests proved (`prove_elfs_tests`, deleted with that
//! builder), each proved and verified through the block path: the windowed build, the word
//! memory format, the in-row register format (`BlockFormat::production()`).

use crate::block_whir::{BlockFormat, Deviations, prove_block_whir_with, verify_block_whir};
use crate::tables::MaxRowsConfig;
use crate::test_utils::asm_elf_bytes;
use stark::proof::options::ProofOptions;

/// Every program the deleted `prove_elfs_tests` proved that still exists.
const PROGRAMS: [&str; 32] = [
    "sub",
    "sub_neg_result",
    "comprehensive_test",
    "sign_ext_edge_cases_8",
    "misalign_lh",
    "misalign_lhu",
    "misalign_lw",
    "misalign_lwu",
    "misalign_ld",
    "misalign_sh",
    "misalign_sw",
    "misalign_sd",
    "mulw_overflow",
    "divuw_high_bit",
    "remuw_high_bit",
    "divw_zero",
    "remw_overflow",
    "remw_zero",
    "fence",
    "test_lb_lh_8",
    "test_sb_sh_8",
    "lw_sw",
    "test_memw_split_ts",
    "all_branches_16",
    "all_loadstore_32",
    "arith_8",
    "test_add_8",
    "deep_stack",
    "heap_alloc",
    "test_commit_4",
    "test_keccak256",
    "test_ecrec",
];

/// Each program proves and verifies as a block.
///
/// Mutation: a program the block path refuses or does not verify fails it.
#[test]
fn the_classic_provers_programs_prove_and_verify_as_blocks() {
    let _ecrec = crate::tables::trace_builder::ecrec_forge_free();
    let format = BlockFormat::production();
    let options = super::block_whir_tests::options(MaxRowsConfig::small(), 3);
    let proof_options = ProofOptions::default_test_options();
    let mut wrong = Vec::new();
    for name in PROGRAMS {
        let elf = asm_elf_bytes(name);
        let proved = prove_block_whir_with(
            &elf,
            &[],
            &proof_options,
            &format,
            &options,
            &Deviations::default(),
        );
        match proved {
            Ok((proof, _)) => match verify_block_whir(&proof, &elf, &proof_options, &format) {
                Ok(true) => eprintln!("BLOCK PROGRAM {name}: proves"),
                other => wrong.push(format!("{name}: proved but did not verify: {other:?}")),
            },
            Err(e) => wrong.push(format!("{name}: refused: {e}")),
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// (f) The Ecall receivers carry pairwise-distinct syscall numbers.
///
/// This is the premise the whole omission argument rests on: CPU sends the
/// syscall number as trace data, each receiver matches its own constant, and no
/// receiver's is matched by another table — so removing a table leaves its sends
/// unreceivable rather than absorbed by a neighbour. That is true by inspection
/// of literals in several files, which is exactly the kind of fact that stops
/// being true silently.
///
/// A collision here would not be a failed test so much as a soundness break: two
/// tables sharing a number could receive each other's sends, and a workload
/// using one could be proved with only the other present.
#[test]
fn the_ecall_receiver_syscall_numbers_are_pairwise_distinct() {
    use executor::vm::instruction::execution::{
        DMA_MEMCPY_SYSCALL_NUMBER, DMA_MEMSET_SYSCALL_NUMBER, ECREC_SYSCALL_NUMBER,
        KECCAK256_SYSCALL_NUMBER, SHA256_SYSCALL_NUMBER,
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
        ("KECCAK_W", KECCAK256_SYSCALL_NUMBER),
        ("ECREC", ECREC_SYSCALL_NUMBER),
        ("SHA256", SHA256_SYSCALL_NUMBER),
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
