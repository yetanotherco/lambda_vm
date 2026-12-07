//! Tests for the `packed_decode` layout.
//!
//! These validate the single source of truth (`types::packed_decode_shrunk`,
//! `build_alu_flags`/`build_mem_flags`, `ShrunkDecode`) before it is wired into
//! the DECODE/CPU tables in Phase 2+3 of the rework.

use crate::tables::types::{ShrunkDecode, alu_op, build_alu_flags, build_mem_flags};

#[test]
fn test_pack_unpack_round_trip() {
    let entries = [
        ShrunkDecode::default(),
        // An ALU register op: ADD rd, rs1, rs2
        ShrunkDecode {
            read_register1: true,
            read_register2: true,
            write_register: true,
            add: true,
            rs1: 0x11,
            rs2: 0x22,
            rd: 0x33,
            half_instruction_length: 2,
            ..Default::default()
        },
        // A signed word ALU op going through the ALU bus (e.g. SRAW)
        ShrunkDecode {
            read_register1: true,
            write_register: true,
            word_instr: true,
            alu: true,
            rs1: 7,
            rd: 9,
            half_instruction_length: 2,
            alu_flags: build_alu_flags(alu_op::SHIFTW, true, true, false),
            ..Default::default()
        },
        // A load: LW rd, imm(rs1)
        ShrunkDecode {
            read_register1: true,
            write_register: true,
            memory: true,
            rs1: 5,
            rd: 6,
            half_instruction_length: 2,
            mem_flags: build_mem_flags(false, true, false, true, false),
            ..Default::default()
        },
        // Fully saturated.
        ShrunkDecode {
            read_register1: true,
            read_register2: true,
            write_register: true,
            word_instr: true,
            alu: true,
            add: true,
            sub: true,
            memory: true,
            branch: true,
            ecall: true,
            rs1: 0xFF,
            rs2: 0xFF,
            rd: 0xFF,
            half_instruction_length: 0xFF,
            alu_flags: 0xFF,
            mem_flags: 0xFF,
        },
    ];

    for entry in entries {
        assert_eq!(ShrunkDecode::unpack(entry.pack()), entry);
    }
}
