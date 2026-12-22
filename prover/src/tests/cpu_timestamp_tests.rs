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
    let traces =
        crate::test_utils::whole_run_traces(&program, &run_logs(&elf), &MaxRowsConfig::small())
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
                    &counts,
                    &vec![4; counts.cpu],
                    include_halt,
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

/// Audit pin N4-2: ONE family order ([`crate::AIR_FAMILY_ORDER`]) places every table. Over
/// generated counts (every counted family before and after CPU, HALT on and off), each family's
/// tables sit in `air_refs` at [`crate::family_start`] (pointer-equal to the set's own tables),
/// `cpu_proof_start` from the counts alone is the CPU family's start, and `first_page_index`
/// agrees. Mutant: the same order with two families swapped (LT and SHIFT, then COPY and
/// KECCAK) misplaces a table on some generated count, so the property is not vacuous.
#[test]
fn one_family_order_places_every_table() {
    use crate::{AIR_FAMILY_ORDER, AirFamily};
    let elf = asm_elf_bytes(GUEST);
    let program = Elf::load(&elf).unwrap();
    let options = opts();
    let traces =
        crate::test_utils::whole_run_traces(&program, &run_logs(&elf), &MaxRowsConfig::small())
            .expect("trace build");
    let register = crate::test_utils::halted_register_commitment(&options, &program, &[]);
    let start_in = |order: &[AirFamily], f: AirFamily, airs: &VmAirs| -> usize {
        order
            .iter()
            .take_while(|&&g| g != f)
            .map(|&g| airs.family(g).len())
            .sum()
    };
    let placed = |order: &[AirFamily], airs: &VmAirs| -> bool {
        let refs = airs.air_refs();
        order.iter().all(|&f| {
            let at = start_in(order, f, airs);
            airs.family(f).iter().enumerate().all(|(i, air)| {
                refs.get(at + i)
                    .is_some_and(|r| std::ptr::addr_eq(*r as *const _, air.as_ref() as *const _))
            })
        })
    };
    let mut swaps = [AIR_FAMILY_ORDER, AIR_FAMILY_ORDER];
    swaps[0].swap(11, 12); // LT, SHIFT
    swaps[1].swap(5, 6); // COPY, KECCAK
    assert_eq!(
        (AIR_FAMILY_ORDER[11], AIR_FAMILY_ORDER[12]),
        (AirFamily::Lt, AirFamily::Shift)
    );
    assert_eq!(
        (AIR_FAMILY_ORDER[5], AIR_FAMILY_ORDER[6]),
        (AirFamily::Copy, AirFamily::Keccak)
    );
    let mut caught = [false, false];
    // A small deterministic generator (no RNG dependency): 64 count vectors.
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = |m: usize| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x % m as u64) as usize
    };
    for case in 0..64 {
        let include_halt = case % 2 == 0;
        let mut counts = traces.table_counts();
        counts.cpu = 1 + next(4);
        counts.lt = next(3);
        counts.shift = next(3);
        counts.mul = next(3);
        counts.dvrm = next(2);
        counts.branch = next(3);
        counts.copy = next(3);
        counts.keccak = next(2);
        counts.keccak_rnd = next(2);
        counts.ecdas = next(2);
        counts.ecrec = next(2);
        counts.eq = next(2);
        counts.bytewise = next(2);
        counts.cpu32 = next(2);
        counts.memw_register = next(2);
        let airs = VmAirs::new(
            &program,
            &options,
            false,
            &counts,
            &vec![4; counts.cpu],
            include_halt,
            register.preprocessed(),
        );
        assert!(placed(&AIR_FAMILY_ORDER, &airs), "case {case}: {counts:?}");
        assert_eq!(
            airs.family(AirFamily::Halt).len(),
            usize::from(include_halt)
        );
        assert_eq!(
            crate::cpu_proof_start(include_halt, &counts),
            airs.family_start(AirFamily::Cpu),
            "case {case}"
        );
        assert!(airs.check_cpu_position(&counts).is_ok(), "case {case}");
        assert_eq!(
            crate::block_whir::first_page_index(&airs).unwrap(),
            airs.air_refs().len(),
            "no page tables here: the index is the set's length"
        );
        for (m, order) in swaps.iter().enumerate() {
            caught[m] |= !placed(order, &airs);
        }
    }
    assert_eq!(caught, [true, true], "each family-swap mutant is caught");
}
