//! Tests for the trace builder module.

use crate::tables::trace_builder::Traces;
use executor::vm::memory::U64HashMap;

#[test]
fn test_empty_logs() {
    let result = Traces::from_logs(&[], U64HashMap::default(), &Default::default());
    assert!(result.is_err(), "Empty logs should return an error");
}

// =============================================================================
// Phase 2 Tests: CPU ops → MEMW, LOAD, LT, Bitwise
// =============================================================================

// =============================================================================
// Phase 3 Tests: MEMW → LT (timestamp ordering)
// =============================================================================

// =============================================================================
// Phase 4 Tests: LT, MEMW → Bitwise lookups
// =============================================================================

mod keccak_tests {
    use crate::tables::bitwise::BitwiseOperationType;

    use crate::tables::keccak::KeccakOperation;

    use crate::tables::keccak_rnd::KeccakRoundOperation;
    use crate::tables::trace_builder::*;

    use executor::vm::instruction::execution::keccak_f1600;

    fn make_keccak_ops() -> (KeccakOperation, KeccakRoundOperation) {
        let input = [0u64; 25];
        let mut output = input;
        keccak_f1600(&mut output);
        let kop = KeccakOperation {
            timestamp: 42,
            state_addr: 0x1000,
            input,
            output,
            sponge: None,
        };
        let rop = KeccakRoundOperation {
            timestamp: 42,
            input,
            output,
        };
        (kop, rop)
    }

    #[test]
    fn test_keccak_bitwise_ops_count() {
        let (kop, _) = make_keccak_ops();
        let ops = collect_bitwise_from_keccak(&[kop]);

        let xor = ops
            .iter()
            .filter(|o| o.lookup_type == BitwiseOperationType::ByteAluXor)
            .count();
        let and = ops
            .iter()
            .filter(|o| o.lookup_type == BitwiseOperationType::ByteAluAnd)
            .count();
        let are_bytes = ops
            .iter()
            .filter(|o| o.lookup_type == BitwiseOperationType::AreBytes)
            .count();
        let hwsl = ops
            .iter()
            .filter(|o| o.lookup_type == BitwiseOperationType::Hwsl)
            .count();
        let is_half = ops
            .iter()
            .filter(|o| o.lookup_type == BitwiseOperationType::IsHalf)
            .count();

        assert_eq!(xor, 24 * 608, "ByteAluXor count");
        assert_eq!(and, 24 * 200 + 1, "ByteAluAnd count");
        // Cxz_right Byte→Bit (spec d75944ee): drops 40 ARE_BYTES per round.
        // Spec emits one IS_BYTE template per byte; ops pair adjacent bytes
        // into ARE_BYTES (20 cxz_left + 200 rho per round, 4 addr per call).
        assert_eq!(are_bytes, 24 * 220 + 4, "AreBytes count");
        // θ/ρ halfword shifts are enforced by inline μ-gated identities on the
        // keccak_rnd chip, so no HWSL lookups are emitted (was 24 * 120).
        assert_eq!(hwsl, 0, "Hwsl count");
        // IS_HALF only on each lane's state_ptr half_lo; the top 48 bits go to
        // IS_WH (IS_WHH template), whose own checks the IS_WH collector counts.
        assert_eq!(is_half, 25, "IsHalf count");
        assert_eq!(ops.len(), 30 + 24 * 1028, "Total bitwise ops");
    }
}

mod routing_tests {
    use crate::tables::memw::MemwOperation;
    use crate::tables::trace_builder::*;

    fn make_register_op(timestamp: u64, old_timestamp: u64) -> MemwOperation {
        MemwOperation::new(true, 2, [1, 0, 0, 0, 0, 0, 0, 0], timestamp, 2, false)
            .with_old([0; 8], [old_timestamp, old_timestamp, 0, 0, 0, 0, 0, 0])
    }

    #[test]
    fn test_is_register_op_delta_zero_falls_back() {
        // delta = 0: ts[0] not strictly greater than old_ts[0]
        let op = make_register_op(5, 5);
        assert!(!is_register_op(&op), "delta = 0 should not route to MEMW_R");
    }

    #[test]
    fn test_is_register_op_upper_limb_mismatch_falls_back() {
        // ts_hi != old_ts_hi: shared upper limb assumption violated
        let op = make_register_op(0x1_0000_0001, 0x0_0000_0000);
        assert!(
            !is_register_op(&op),
            "different upper limbs should fall back to MEMW_A"
        );
    }
}

/// A non-final epoch carrying the program-terminating instruction is rejected
/// (rather than silently producing an unverifiable proof).
#[test]
fn test_terminating_epoch_rejected_when_not_final() {
    use crate::tables::MaxRowsConfig;
    use crate::tables::register::register_init_from_snapshot;
    use crate::test_utils::asm_elf_bytes;
    use executor::elf::Elf;
    use executor::vm::execution::Executor;
    use std::collections::HashMap;

    let elf_bytes = asm_elf_bytes("basic_program");
    let program = Elf::load(&elf_bytes).unwrap();

    let total = Executor::new(&program, vec![])
        .unwrap()
        .run()
        .unwrap()
        .logs
        .len();
    let epoch_size = (total / 3).max(1);
    let epochs = Executor::new(&program, vec![])
        .unwrap()
        .run_epochs(epoch_size)
        .unwrap();
    assert!(epochs.len() >= 2);

    // The last epoch holds the terminating instruction; building it as a
    // non-final epoch (is_final = false) must error.
    let last = epochs.len() - 1;
    let image: HashMap<u64, u8> = epochs[last - 1].end_memory.iter_bytes().collect();
    let register_init =
        register_init_from_snapshot(&epochs[last - 1].end_registers, epochs[last - 1].end_pc);

    let result = Traces::from_image_and_logs(
        &program,
        &image,
        &register_init,
        &epochs[last].logs,
        &MaxRowsConfig::default(),
        &[],
        false,
        false,
    );

    assert!(
        matches!(result, Err(crate::Error::HaltInNonFinalEpoch)),
        "expected HaltInNonFinalEpoch error for a non-final terminating epoch"
    );
}

/// End to end: extract real per-epoch touched cells from execution, feed them
/// through the local-to-global boundary logic, and render each epoch's trace.
#[test]
fn test_local_to_global_traces_from_real_execution() {
    use crate::tables::local_to_global::{epoch_boundaries, generate_local_to_global_trace};
    use crate::tables::trace_builder::{build_initial_image, epoch_touched_cells};
    use crate::test_utils::asm_elf_bytes;
    use executor::elf::Elf;
    use executor::vm::execution::Executor;
    use std::collections::HashMap;

    // A program that exercises memory (loads/stores), so some cells are touched.
    let elf_bytes = asm_elf_bytes("all_loadstore_32");
    let program = Elf::load(&elf_bytes).unwrap();

    let total = Executor::new(&program, vec![])
        .unwrap()
        .run()
        .unwrap()
        .logs
        .len();
    let epoch_size = (total / 3).max(1);
    let epochs = Executor::new(&program, vec![])
        .unwrap()
        .run_epochs(epoch_size)
        .unwrap();
    assert!(epochs.len() >= 2);

    let elf_image = build_initial_image(&program, &[]);
    let total_memory = elf_image.len();

    // Per-epoch touched cells from real execution (epoch 0 from the ELF image,
    // later epochs from the previous epoch's ending memory).
    let mut per_epoch_touches: Vec<Vec<(u64, u64, u64)>> = Vec::new();
    for (i, epoch) in epochs.iter().enumerate() {
        let image: HashMap<u64, u8> = if i == 0 {
            elf_image.clone()
        } else {
            epochs[i - 1].end_memory.iter_bytes().collect()
        };
        let register_init = if i == 0 {
            crate::tables::register::register_init_from_entry_point(program.entry_point)
        } else {
            crate::tables::register::register_init_from_snapshot(
                &epochs[i - 1].end_registers,
                epochs[i - 1].end_pc,
            )
        };
        per_epoch_touches
            .push(epoch_touched_cells(&program, &image, &register_init, &epoch.logs).unwrap());
    }

    // The program touches memory somewhere, and every per-epoch touched set is
    // sparse (far smaller than the whole memory image).
    let total_touched: usize = per_epoch_touches.iter().map(Vec::len).sum();
    assert!(total_touched > 0);
    for touched in &per_epoch_touches {
        assert!(touched.len() < total_memory);
    }

    // Boundary claims + rendered L2G trace per epoch.
    let initial_memory: HashMap<u64, u64> =
        elf_image.iter().map(|(&a, &v)| (a, v as u64)).collect();
    let boundaries = epoch_boundaries(&initial_memory, &per_epoch_touches);

    for (i, boundary_set) in boundaries.iter().enumerate() {
        let trace = generate_local_to_global_trace(boundary_set);
        let expected_rows = per_epoch_touches[i].len().next_power_of_two().max(1);
        assert_eq!(trace.num_rows(), expected_rows);
    }
}

/// `from_image_and_logs` is a faithful generalization of `from_elf_and_logs`:
/// fed the ELF-derived image, it must produce identical traces.
#[test]
fn test_from_image_and_logs_matches_from_elf_and_logs() {
    use crate::tables::MaxRowsConfig;
    use crate::tables::trace_builder::build_initial_image;
    use crate::test_utils::asm_elf_bytes;
    use executor::elf::Elf;
    use executor::vm::execution::Executor;

    let elf_bytes = asm_elf_bytes("basic_program");
    let program = Elf::load(&elf_bytes).unwrap();
    let logs = Executor::new(&program, vec![]).unwrap().run().unwrap().logs;
    let max_rows = MaxRowsConfig::default();

    let from_elf = Traces::from_elf_and_logs(&program, &logs, &max_rows, &[]).unwrap();

    let image = build_initial_image(&program, &[]);
    let register_init =
        crate::tables::register::register_init_from_entry_point(program.entry_point);
    let from_image = Traces::from_image_and_logs(
        &program,
        &image,
        &register_init,
        &logs,
        &max_rows,
        &[],
        true,
        false,
    )
    .unwrap();

    assert_eq!(
        from_elf.total_field_elements(),
        from_image.total_field_elements()
    );
    assert_eq!(
        format!("{:?}", from_elf.table_counts()),
        format!("{:?}", from_image.table_counts())
    );
}
