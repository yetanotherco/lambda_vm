//! Tests for the DECODE table.
//!
//! `decode_layout_tests` covers the `ShrunkDecode` pack/unpack/from_instruction
//! bit layout in isolation; here we test the `DecodeEntry` wrapper (pc/imm
//! extraction, padding) and the DECODE *table* generation (`generate_decode_trace`):
//! the per-instruction rows, the `pc = 1` padding entry, and the `pc_to_row` map.

use crate::tables::cpu::CPU_PADDING_PC;
use crate::tables::decode::{cols, generate_decode_trace};
use crate::tables::types::DecodeEntry;

use executor::vm::instruction::decoding::{ArithOp, Comparison, Instruction, LoadStoreWidth};
use executor::vm::memory::U64HashMap;

// =========================================================================
// DecodeEntry
// =========================================================================

#[test]
fn test_decode_entry_default_and_padding() {
    let d = DecodeEntry::new();
    assert_eq!(d.pc, 0);
    assert_eq!(d.imm, 0);
    assert_eq!(d.packed_decode(), 0);

    let pad = DecodeEntry::padding_entry();
    assert_eq!(pad.pc, CPU_PADDING_PC, "padding sits at the odd address 1");
    assert_eq!(pad.imm, 0);
    assert_eq!(pad.packed_decode(), 0, "padding has all flags zero");
}

#[test]
fn test_decode_entry_packed_decode_matches_fields() {
    let d = DecodeEntry::from_instruction(
        0x2000,
        Instruction::Arith {
            dst: 3,
            src1: 1,
            src2: 2,
            op: ArithOp::Add,
        },
        4,
    );
    assert_eq!(d.packed_decode(), d.fields.pack());
    assert!(d.fields.add, "ADD is a fast-path flag");
    assert_eq!(d.fields.half_instruction_length, 2);
}

#[test]
fn test_decode_entry_imm_extraction() {
    let add = DecodeEntry::from_instruction(
        0,
        Instruction::Arith {
            dst: 3,
            src1: 1,
            src2: 2,
            op: ArithOp::Add,
        },
        4,
    );
    assert_eq!(add.imm, 0, "reg-reg has no immediate");

    let addi = DecodeEntry::from_instruction(
        0,
        Instruction::ArithImm {
            dst: 3,
            src: 1,
            imm: 5,
            op: ArithOp::Add,
        },
        4,
    );
    assert_eq!(addi.imm, 5);

    let beq = DecodeEntry::from_instruction(
        0,
        Instruction::Branch {
            src1: 1,
            src2: 2,
            cond: Comparison::Equal,
            offset: 8,
        },
        4,
    );
    assert_eq!(beq.imm, 8, "branch offset");

    let lw = DecodeEntry::from_instruction(
        0,
        Instruction::Load {
            dst: 3,
            offset: 16,
            base: 1,
            width: LoadStoreWidth::Word,
        },
        4,
    );
    assert_eq!(lw.imm, 16, "load offset");
}

#[test]
fn test_decode_entry_negative_imm_sign_extended() {
    let addi = DecodeEntry::from_instruction(
        0,
        Instruction::ArithImm {
            dst: 3,
            src: 1,
            imm: -1,
            op: ArithOp::Add,
        },
        4,
    );
    assert_eq!(
        addi.imm,
        u64::MAX,
        "-1 sign-extends to the full 64-bit word"
    );
}

// =========================================================================
// generate_decode_trace
// =========================================================================

const TEST_PC: u64 = 0x1000;

fn test_instr() -> Instruction {
    Instruction::ArithImm {
        dst: 3,
        src: 1,
        imm: 7,
        op: ArithOp::Add,
    }
}

#[test]
fn test_decode_table_instruction_row() {
    let entry = DecodeEntry::from_instruction(TEST_PC, test_instr(), 4);
    let mut instrs: U64HashMap<Instruction> = U64HashMap::default();
    instrs.insert(TEST_PC, test_instr());
    let (trace, pc_to_row) = generate_decode_trace(&instrs);

    let row = trace.main_table.get_row(pc_to_row[&TEST_PC]);
    assert_eq!(row[cols::PC_0], (TEST_PC & 0xFFFF_FFFF).into());
    assert_eq!(row[cols::PACKED_DECODE], entry.packed_decode().into());
    assert_eq!(row[cols::IMM_0], (entry.imm & 0xFFFF_FFFF).into());
}

#[test]
fn test_decode_table_padding_row() {
    let mut instrs: U64HashMap<Instruction> = U64HashMap::default();
    instrs.insert(TEST_PC, test_instr());
    let (trace, pc_to_row) = generate_decode_trace(&instrs);

    let row = trace.main_table.get_row(pc_to_row[&CPU_PADDING_PC]);
    assert_eq!(row[cols::PC_0], CPU_PADDING_PC.into());
    assert_eq!(
        row[cols::PACKED_DECODE],
        0u64.into(),
        "padding entry has packed_decode = 0"
    );
    assert_eq!(row[cols::IMM_0], 0u64.into());
}

#[test]
fn test_decode_table_is_power_of_two() {
    let mut instrs: U64HashMap<Instruction> = U64HashMap::default();
    instrs.insert(TEST_PC, test_instr());
    let (trace, _) = generate_decode_trace(&instrs);
    assert!(
        trace.main_table.height.is_power_of_two(),
        "decode table is padded to a power of two"
    );
    assert_eq!(trace.main_table.width, cols::NUM_COLUMNS);
}

// =========================================================================
// verify_with_options: optional decode_commitment parameter (#640)
// =========================================================================

// =========================================================================
// Row order is a function of the ELF alone
// =========================================================================

/// A distinct instruction per pc, so a permuted trace cannot match a sorted one
/// by accident — every row differs from every other in PACKED_DECODE and IMM.
fn instr_for(pc: u64) -> Instruction {
    Instruction::ArithImm {
        dst: ((pc / 4) % 30) as u32 + 1,
        src: ((pc / 4) % 7) as u32 + 1,
        imm: (pc % 2048) as i32 - 1024,
        op: ArithOp::Add,
    }
}

/// The same instruction set, reached through two independently-constructed
/// maps: ascending with no reserve, descending with a large one.
///
/// Different insertion order and different capacity means a different hashbrown
/// bucket layout, hence a different `iter()` order — which is exactly the
/// variation a hashbrown version bump, an added `reserve`, or a change of hasher
/// would introduce, expressed as something a test can construct today.
fn two_maps_of(n: u64) -> (U64HashMap<Instruction>, U64HashMap<Instruction>) {
    let pcs: Vec<u64> = (0..n).map(|i| 0x1000 + i * 4).collect();

    let mut ascending: U64HashMap<Instruction> = U64HashMap::default();
    for &pc in &pcs {
        ascending.insert(pc, instr_for(pc));
    }

    let mut descending: U64HashMap<Instruction> = U64HashMap::default();
    descending.reserve(1024);
    for &pc in pcs.iter().rev() {
        descending.insert(pc, instr_for(pc));
    }

    (ascending, descending)
}

/// ★★★ THE PROPERTY: the DECODE trace is a function of the instruction SET,
/// not of the map that carried it.
///
/// Sorting by pc is the mechanism; this is the thing that must be true, and it
/// is stated that way on purpose. A test asserting "the rows are sorted" would
/// pass on any total order and would not say why the order matters — whereas a
/// root pinned as a program constant needs exactly this: two parties holding
/// the same ELF, and nothing else in common, produce the same rows.
///
/// ⚠ This is what fails without the sort. The two maps differ in insertion
/// order and capacity, so `instructions.iter()` walks them differently and the
/// traces come out permuted. Nothing in the system notices today, because
/// prover and verifier both build their map through `instructions_from_elf` and
/// so make the same arbitrary choice — they agree on a construction procedure
/// rather than on the ELF. A hashbrown bump breaks that agreement with no ELF
/// change and no failing test.
#[test]
fn the_decode_trace_does_not_depend_on_the_map_that_carried_it() {
    let (ascending, descending) = two_maps_of(300);

    // The premise: the two maps really are walked differently. If hashbrown ever
    // made iteration order insertion- and capacity-independent, this test would
    // still pass below while testing nothing, so the premise is asserted.
    let order_a: Vec<u64> = ascending.iter().map(|(&pc, _)| pc).collect();
    let order_b: Vec<u64> = descending.iter().map(|(&pc, _)| pc).collect();
    assert_ne!(
        order_a, order_b,
        "the two maps iterate identically, so this test cannot detect a \
         map-dependent trace — rebuild the maps so they differ"
    );

    let (trace_a, pc_to_row_a) = generate_decode_trace(&ascending);
    let (trace_b, pc_to_row_b) = generate_decode_trace(&descending);

    assert_eq!(trace_a.num_rows(), trace_b.num_rows());
    for row in 0..trace_a.num_rows() {
        assert_eq!(
            trace_a.main_table.get_row(row),
            trace_b.main_table.get_row(row),
            "row {row} differs between two maps holding the same instructions"
        );
    }

    // …and the index agrees too, or `update_multiplicities` would write the
    // right counts to the wrong rows.
    for (&pc, &row) in pc_to_row_a.iter() {
        assert_eq!(
            pc_to_row_b.get(&pc),
            Some(&row),
            "pc {pc:#x} maps to a different row in the two maps"
        );
    }
}

/// ★ THE MECHANISM, pinned separately so the reason stays visible.
///
/// The property above holds for any canonical order; this says which one, so a
/// future change that keeps determinism but moves the rows has to come here and
/// re-baseline the pins rather than sliding past.
#[test]
fn decode_rows_are_in_ascending_pc_order() {
    let (ascending, _) = two_maps_of(64);
    let (trace, _) = generate_decode_trace(&ascending);

    // The instruction rows come first, then the CPU padding row, then zeroed
    // padding to the next power of two — so only the first `n` are ordered.
    let pcs: Vec<u64> = (0..64)
        .map(|row| {
            let lo = *trace.main_table.get(row, cols::PC_0).value();
            let hi = *trace.main_table.get(row, cols::PC_1).value();
            lo | (hi << 32)
        })
        .collect();

    let mut sorted = pcs.clone();
    sorted.sort_unstable();
    assert_eq!(
        pcs, sorted,
        "the instruction rows are not in ascending pc order"
    );
    assert_eq!(pcs[0], 0x1000, "the first row is not the lowest pc");
}
