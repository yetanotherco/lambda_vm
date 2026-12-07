use executor::{
    elf::Elf,
    vm::execution::{Executor, ExecutorError},
};

/// Run a program and verify it exits successfully (exit code 0).
///
/// Programs use Linux syscall 93 (exit) with a0=0 for successful termination.
/// The computation results are verified by the prover via execution traces,
/// not by checking register values after halt.
fn run_program(elf_path: &str) {
    println!("Testing {}", elf_path);
    let elf_data = std::fs::read(elf_path).unwrap();
    let program = Elf::load(&elf_data).unwrap();
    let mut executor = Executor::new(&program, vec![]).expect("Failed to create executor");

    while let Some(_logs) = executor.resume().expect("Failed to execute") {}

    let result = executor.finish().expect("Failed to get return values");
    assert_eq!(
        result.register_values.0, 0,
        "Program {} exited with non-zero exit code: {}",
        elf_path, result.register_values.0
    );
}

/// Test that the memory-mapped private input region is readable by guest programs.
/// The ASM program reads from 0xFF000000 and commits 8 bytes of data.
#[test]
fn test_private_input_memory_mapped() {
    let elf_data = std::fs::read("./program_artifacts/asm/test_private_input_xpage.elf").unwrap();
    let program = Elf::load(&elf_data).unwrap();
    let input: Vec<u8> = (0u8..16).collect();
    let executor = Executor::new(&program, input.clone()).unwrap();
    let result = executor.run().unwrap();
    // Committed bytes are at 0xFF000008 = data bytes [4..12]
    assert_eq!(result.return_values.memory_values, input[4..12].to_vec());
}

/// Every program here (`program_artifacts/asm/<name>.elf`) runs to exit code 0.
const EXIT_ZERO_PROGRAMS: &[&str] = &[
    "basic_program",
    "addi_one",
    "addi_minus_one",
    "addi_max",
    "addi_min",
    "addi_reg",
    "addi_reg_max",
    "addi_reg_min",
    "addi_255",
    "add",
    "add_neg",
    "add_max",
    "add_max_plus_one",
    "add_min",
    "add_min_minus_one",
    "andi",
    "andi_one",
    "andi_one_and_zero",
    "andi_one_and_two",
    "andi_max",
    "ori",
    "ori_one",
    "ori_one_and_one",
    "ori_two_and_one",
    "ori_five_and_four",
    "ori_three_and_five",
    "ori_max",
    "xori",
    "xori_one",
    "xori_one_and_one",
    "xori_max",
    "xori_negate",
    "slti",
    "slti_one",
    "slti_minus_one",
    "slti_negative",
    "slti_negative_minus",
    "sltiu",
    "sltiu_one",
    "sltiu_negative",
    "sltiu_two_negatives",
    "slli",
    "slli_one",
    "slli_one_one",
    "slli_one_zero",
    "slli_ff_four",
    "slli_max",
    "slli_max_half",
    "slli_max_max",
    "slli_not_arith",
    "srli",
    "srli_one",
    "srli_one_zero",
    "srli_one_one",
    "srli_two_one",
    "srli_max",
    "srli_max_max",
    "srai",
    "srai_one",
    "srai_one_one",
    "srai_two_one",
    "srai_max",
    "srai_negative",
    "jal",
    "jal_next",
    "jal_prev",
    "jal_ret",
    "jalr",
    "jalr_neg",
    "jalr_ret",
    "jalr_odd",
    "jalr_odd_reg",
    "bne",
    "bne_true",
    "bne_neg",
    "loop_5",
    "lw_sw",
    "lw_sw_offset",
    "lw_sw_offset_odd",
    "misalign_lh",
    "misalign_lhu",
    "misalign_lw",
    "misalign_lwu",
    "misalign_ld",
    "misalign_sh",
    "misalign_sw",
    "misalign_sd",
    "auipc",
    "auipc_offset",
    "mul",
    "mul_max",
    "mulh_max",
    "mulhu_max",
    "mulhsu_max",
    "div_zero",
    "divu_zero",
    "divu",
    "rem_zero",
    "rem",
    "rem_overflow",
    "remu_zero",
    "remu",
    "addw",
    "addw_pos",
    "subw",
    "subw_overflow",
    "addiw",
    "addiw_neg",
    "sllw",
    "sllw_wrap",
    "srlw",
    "sraw",
    "slliw",
    "srliw",
    "sraiw",
    "mulw",
    "mulw_neg",
    "mulw_overflow",
    "divw",
    "divw_zero",
    "divw_overflow",
    "divuw_zero",
    "divuw",
    "divuw_high_bit",
    "remw",
    "remw_zero",
    "remw_overflow",
    "remuw_zero",
    "remuw",
    "remuw_high_bit",
    "ld_sd",
    "ld_sd_offset",
    "ld_sd_neg",
    "lwu",
    "lw_sign_extend",
    "lwu_vs_lw",
    "beq",
    "beq_false",
    "blt",
    "blt_false",
    "bge",
    "bge_greater",
    "bge_false",
    "bltu",
    "bltu_neg",
    "bgeu",
    "bgeu_neg",
    "lui",
    "lui_neg",
    "lui_max",
    "add_64bit",
    "slli_64",
    "slli_63",
    "srli_64",
    "srai_64",
    "mul_64bit",
    "div_overflow",
    "mulh_64bit",
    "sub",
    "sub_neg_result",
    "sub_64bit",
    "sub_underflow",
];

#[test]
fn every_asm_program_exits_zero() {
    let failed: Vec<String> = EXIT_ZERO_PROGRAMS
        .iter()
        .filter_map(|name| {
            let path = format!("./program_artifacts/asm/{name}.elf");
            std::panic::catch_unwind(|| run_program(&path))
                .err()
                .map(|_| name.to_string())
        })
        .collect();
    assert!(failed.is_empty(), "asm programs that failed: {failed:?}");
}

#[test]
fn test_misaligned_pc_traps() {
    let elf_data = std::fs::read("./program_artifacts/asm/misaligned_pc.elf").unwrap();
    let program = Elf::load(&elf_data).unwrap();
    let mut executor = Executor::new(&program, vec![]).expect("Failed to create executor");
    let err = loop {
        match executor.resume() {
            Ok(Some(_)) => continue,
            Ok(None) => panic!("expected misaligned PC trap, program halted normally"),
            Err(e) => break e,
        }
    };
    assert!(
        matches!(err, ExecutorError::InstructionAddressMisaligned(2)),
        "expected InstructionAddressMisaligned(2), got {:?}",
        err
    );
}

// ==================== W-suffix Instructions (RV64 specific) ====================

// ==================== 64-bit Load/Store ====================

// ==================== Branch Instructions ====================

// ==================== LUI Instruction ====================

// ==================== 64-bit Edge Cases ====================

// ==================== SUB Register-Register ====================

#[test]
fn test_run_epochs_splits_execution_into_n_cycle_epochs() {
    let elf_data = std::fs::read("./program_artifacts/asm/basic_program.elf").unwrap();
    let program = Elf::load(&elf_data).unwrap();

    // Reference: full single-pass run.
    let full = Executor::new(&program, vec![]).unwrap().run().unwrap();

    // Pick an epoch size that splits this program into a few epochs, whatever
    // its exact length.
    let total_cycles = full.logs.len();
    assert!(total_cycles >= 2);
    let epoch_size = (total_cycles / 3).max(1);

    let epochs = Executor::new(&program, vec![])
        .unwrap()
        .run_epochs(epoch_size)
        .unwrap();

    // The program is long enough to span several epochs.
    assert!(epochs.len() >= 2);

    // Concatenated epoch logs reproduce the full run's instruction stream.
    let concat: Vec<u64> = epochs
        .iter()
        .flat_map(|e| e.logs.iter().map(|l| l.current_pc))
        .collect();
    let expected: Vec<u64> = full.logs.iter().map(|l| l.current_pc).collect();
    assert_eq!(concat, expected);

    // Every epoch except the last runs exactly `epoch_size` cycles.
    for epoch in &epochs[..epochs.len() - 1] {
        assert_eq!(epoch.logs.len(), epoch_size);
    }
    let last = epochs.last().unwrap();
    assert!(!last.logs.is_empty() && last.logs.len() <= epoch_size);

    // The program finished, so the final epoch's boundary pc is 0.
    assert_eq!(last.end_pc, 0);
}

/// A raw FP381 inversion of `p` (zero modulo `p`): the executor refuses the
/// call with `InverseOfZero` and the run stops there, before the result is
/// written and before the halt: all six words of the destination keep their
/// sentinel 7.
#[test]
fn test_fp381_inverse_of_zero_stops_the_run() {
    use executor::fp381::FieldRefusal;
    use executor::vm::instruction::execution::ExecutionError;
    let elf_data = std::fs::read("./program_artifacts/asm/test_fp381_inverse_zero.elf").unwrap();
    let program = Elf::load(&elf_data).unwrap();
    let mut executor = Executor::new(&program, vec![]).expect("Failed to create executor");
    let err = loop {
        match executor.resume() {
            Ok(Some(_)) => continue,
            Ok(None) => panic!("expected the inversion of zero to stop the run"),
            Err(e) => break e,
        }
    };
    assert!(
        matches!(
            err,
            ExecutorError::ExecutionError(ExecutionError::FieldCall(FieldRefusal::InverseOfZero))
        ),
        "expected FieldCall(InverseOfZero), got {err:?}"
    );
    // a0 still holds D's address (`d_val`, six words of 7).
    let d = executor.registers().read(10).expect("x10");
    for i in 0..6 {
        let word = executor
            .memory()
            .load_doubleword(d + 8 * i)
            .expect("D's word");
        assert_eq!(word, 7, "D[{i}] kept its sentinel");
    }
}
