//! End-to-end tests of the preprocessed CPU timestamp across several CPU tables.
//!
//! Every CPU table commits the same preprocessed column `4·(i + 1)` and adds
//! `4·S_k` (the total height of the tables before it) to the timestamps it
//! sends. These tests split one run over several CPU tables and check that an
//! honest proof verifies, and that a prover cannot move a CPU table to another
//! position: two full tables have the same preprocessed commitment, so only the
//! per-table base tells them apart. Without it the buses are permutation
//! invariant and the reordered tables would balance. They also check that the
//! verifier reads the CPU heights from the right sub-proofs and rejects hostile
//! ones cleanly.

use executor::elf::Elf;

use super::halt_pc_forgery_poc::{opts, run_logs};
use crate::VmAirs;

use crate::tables::MaxRowsConfig;
use crate::tables::trace_builder::Traces;
use crate::test_utils::asm_elf_bytes;

const GUEST: &str = "all_instructions_64";

/// `cpu_proof_start` (which the verifier reads CPU heights with) matches the
/// `air_refs` layout for every HALT / accelerator / IS_WH combination, with and
/// without COPY tables (several of them, as the block cuts COPY) and BLAKE3:
/// the tables between the fixed ones and CPU on this branch, which main's
/// formula does not count. Checked in release builds too, unlike the
/// `debug_assert` in `air_refs`.
#[test]
fn cpu_proof_start_matches_air_refs_layout() {
    let elf = asm_elf_bytes(GUEST);
    let program = Elf::load(&elf).unwrap();
    let options = opts();
    let traces = Traces::from_elf_and_logs(&program, &run_logs(&elf), &MaxRowsConfig::small(), &[])
        .expect("trace build");
    let register = crate::test_utils::halted_register_commitment(&options, &program, &[]);
    for include_halt in [false, true] {
        for (copy, blake3) in [(0, 0), (3, 1)] {
            for mask in 0u8..64 {
                let mut counts = traces.table_counts();
                let bit = |i: u8| usize::from(mask >> i & 1);
                counts.keccak = bit(0);
                counts.keccak_rnd = bit(1);
                counts.ecsm = bit(2);
                counts.ecdas = bit(3);
                counts.hint = bit(4);
                counts.is_wh = bit(5);
                counts.copy = copy;
                counts.blake3 = blake3;
                let airs = VmAirs::new(
                    &program,
                    &options,
                    false,
                    &[],
                    &counts,
                    &vec![4; counts.cpu],
                    None,
                    include_halt,
                    None,
                    register.preprocessed(),
                );
                let refs = airs.air_refs();
                let start = crate::cpu_proof_start(include_halt, &counts);
                for k in 0..counts.cpu {
                    assert_eq!(
                        refs[start + k].name(),
                        format!("CPU[{k}]"),
                        "halt={include_halt} copy={copy} blake3={blake3} optional={mask:06b}"
                    );
                }
            }
        }
    }
}
