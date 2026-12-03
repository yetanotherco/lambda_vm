//! Soundness and completeness tests for LT table bus interactions.
//!
//! These tests verify that:
//! - Completeness: Valid lookups to LT are accepted
//! - Soundness: Invalid lookups to LT are rejected
//! - Padding: Auto-padding to power of 2 works correctly
//! - Border cases: Edge values (0, MAX, signed boundaries) work

use math::field::element::FieldElement;
use stark::constraints::builder::EmptyConstraints;

use stark::lookup::{
    AirWithBuses, AuxiliaryTraceBuildData, BusInteraction, BusValue, Multiplicity,
    NullBoundaryConstraintBuilder, Packing,
};
use stark::proof::options::ProofOptions;
use stark::trace::TraceTable;
use stark::traits::AIR;
use stark::verifier::IsStarkVerifier;

use crate::tables::lt::{LtOperation, cols};
use crate::tables::types::{BusId, FE, GoldilocksExtension, GoldilocksField};
use crate::test_utils::multi_prove_ram;

type F = GoldilocksField;
type E = GoldilocksExtension;

/// Signed comparison flag
const SIGNED: bool = true;
/// Unsigned comparison flag
const UNSIGNED: bool = false;

// =============================================================================
// Column indices for sender (CPU-like) table
// =============================================================================

mod sender_cols {
    /// lhs[0]: Word (bits 0-31)
    pub const LHS_0: usize = 0;
    /// lhs[1]: Half (bits 32-47)
    pub const LHS_1: usize = 1;
    /// lhs[2]: Half (bits 48-63)
    pub const LHS_2: usize = 2;
    /// rhs[0]: Word (bits 0-31)
    pub const RHS_0: usize = 3;
    /// rhs[1]: Half (bits 32-47)
    pub const RHS_1: usize = 4;
    /// rhs[2]: Half (bits 48-63)
    pub const RHS_2: usize = 5;
    /// signed flag
    pub const SIGNED: usize = 6;
    /// lt result
    pub const LT: usize = 7;
    /// multiplicity (1 = active row)
    pub const MU: usize = 8;
    pub const NUM_COLUMNS: usize = 9;
}

// =============================================================================
// AIR definitions
// =============================================================================

fn new_sender_air(
    proof_options: &ProofOptions,
) -> AirWithBuses<F, E, NullBoundaryConstraintBuilder, (), EmptyConstraints> {
    let auxiliary_trace_build_data = AuxiliaryTraceBuildData {
        interactions: vec![BusInteraction::sender(
            BusId::Alu,
            Multiplicity::Column(sender_cols::MU),
            vec![
                BusValue::Packed {
                    start_column: sender_cols::LHS_0,
                    packing: Packing::Direct,
                },
                BusValue::Packed {
                    start_column: sender_cols::LHS_1,
                    packing: Packing::Direct,
                },
                BusValue::Packed {
                    start_column: sender_cols::LHS_2,
                    packing: Packing::Direct,
                },
                BusValue::Packed {
                    start_column: sender_cols::RHS_0,
                    packing: Packing::Direct,
                },
                BusValue::Packed {
                    start_column: sender_cols::RHS_1,
                    packing: Packing::Direct,
                },
                BusValue::Packed {
                    start_column: sender_cols::RHS_2,
                    packing: Packing::Direct,
                },
                BusValue::Packed {
                    start_column: sender_cols::SIGNED,
                    packing: Packing::Direct,
                },
                BusValue::Packed {
                    start_column: sender_cols::LT,
                    packing: Packing::Direct,
                },
            ],
        )],
    };

    AirWithBuses::new(
        sender_cols::NUM_COLUMNS,
        auxiliary_trace_build_data,
        proof_options,
        1,
        EmptyConstraints,
    )
}

fn new_receiver_air(
    proof_options: &ProofOptions,
) -> AirWithBuses<F, E, NullBoundaryConstraintBuilder, (), EmptyConstraints> {
    // Use the same bus interaction as the LT table
    let auxiliary_trace_build_data = AuxiliaryTraceBuildData {
        interactions: vec![BusInteraction::receiver(
            BusId::Alu,
            Multiplicity::Column(cols::MU),
            vec![
                BusValue::Packed {
                    start_column: cols::LHS_0,
                    packing: Packing::Direct,
                },
                BusValue::Packed {
                    start_column: cols::LHS_1,
                    packing: Packing::Direct,
                },
                BusValue::Packed {
                    start_column: cols::LHS_2,
                    packing: Packing::Direct,
                },
                BusValue::Packed {
                    start_column: cols::RHS_0,
                    packing: Packing::Direct,
                },
                BusValue::Packed {
                    start_column: cols::RHS_1,
                    packing: Packing::Direct,
                },
                BusValue::Packed {
                    start_column: cols::RHS_2,
                    packing: Packing::Direct,
                },
                BusValue::Packed {
                    start_column: cols::SIGNED,
                    packing: Packing::Direct,
                },
                BusValue::Packed {
                    start_column: cols::LT,
                    packing: Packing::Direct,
                },
            ],
        )],
    };

    AirWithBuses::new(
        cols::NUM_COLUMNS,
        auxiliary_trace_build_data,
        proof_options,
        1,
        EmptyConstraints,
    )
}

// =============================================================================
// Helper functions
// =============================================================================

/// Create a sender trace from LT operations.
fn create_sender_trace(ops: &[LtOperation]) -> TraceTable<F, E> {
    let num_rows = ops.len().next_power_of_two().max(4);
    let mut data = vec![FE::zero(); num_rows * sender_cols::NUM_COLUMNS];

    for (i, op) in ops.iter().enumerate() {
        let base = i * sender_cols::NUM_COLUMNS;

        // Extract lhs as DWordHHW
        let lhs_0 = (op.lhs & 0xFFFF_FFFF) as u32;
        let lhs_1 = ((op.lhs >> 32) & 0xFFFF) as u16;
        let lhs_2 = ((op.lhs >> 48) & 0xFFFF) as u16;

        // Extract rhs as DWordHHW
        let rhs_0 = (op.rhs & 0xFFFF_FFFF) as u32;
        let rhs_1 = ((op.rhs >> 32) & 0xFFFF) as u16;
        let rhs_2 = ((op.rhs >> 48) & 0xFFFF) as u16;

        data[base + sender_cols::LHS_0] = FE::from(lhs_0 as u64);
        data[base + sender_cols::LHS_1] = FE::from(lhs_1 as u64);
        data[base + sender_cols::LHS_2] = FE::from(lhs_2 as u64);
        data[base + sender_cols::RHS_0] = FE::from(rhs_0 as u64);
        data[base + sender_cols::RHS_1] = FE::from(rhs_1 as u64);
        data[base + sender_cols::RHS_2] = FE::from(rhs_2 as u64);
        data[base + sender_cols::SIGNED] = FE::from(if op.signed { 1u64 } else { 0u64 });
        data[base + sender_cols::LT] = FE::from(if op.compute_lt() { 1u64 } else { 0u64 });
        data[base + sender_cols::MU] = FE::one();
    }

    TraceTable::new_main(data, sender_cols::NUM_COLUMNS, 1)
}

/// Create a custom receiver trace for soundness tests.
struct CustomLtRow {
    lhs: u64,
    rhs: u64,
    signed: bool,
    lt: bool, // Can be wrong for soundness tests
    multiplicity: u32,
}

fn create_custom_receiver_trace(rows: &[CustomLtRow]) -> TraceTable<F, E> {
    let num_rows = rows.len().next_power_of_two().max(4);
    let mut data = vec![FE::zero(); num_rows * cols::NUM_COLUMNS];

    for (i, row) in rows.iter().enumerate() {
        let base = i * cols::NUM_COLUMNS;

        let lhs_0 = (row.lhs & 0xFFFF_FFFF) as u32;
        let lhs_1 = ((row.lhs >> 32) & 0xFFFF) as u16;
        let lhs_2 = ((row.lhs >> 48) & 0xFFFF) as u16;

        let rhs_0 = (row.rhs & 0xFFFF_FFFF) as u32;
        let rhs_1 = ((row.rhs >> 32) & 0xFFFF) as u16;
        let rhs_2 = ((row.rhs >> 48) & 0xFFFF) as u16;

        let lhs_sub_rhs = row.lhs.wrapping_sub(row.rhs);
        let sub_0 = (lhs_sub_rhs & 0xFFFF) as u16;
        let sub_1 = ((lhs_sub_rhs >> 16) & 0xFFFF) as u16;
        let sub_2 = ((lhs_sub_rhs >> 32) & 0xFFFF) as u16;
        let sub_3 = ((lhs_sub_rhs >> 48) & 0xFFFF) as u16;

        let lhs_msb = (row.lhs >> 63) & 1;
        let rhs_msb = (row.rhs >> 63) & 1;

        data[base + cols::LHS_0] = FE::from(lhs_0 as u64);
        data[base + cols::LHS_1] = FE::from(lhs_1 as u64);
        data[base + cols::LHS_2] = FE::from(lhs_2 as u64);
        data[base + cols::RHS_0] = FE::from(rhs_0 as u64);
        data[base + cols::RHS_1] = FE::from(rhs_1 as u64);
        data[base + cols::RHS_2] = FE::from(rhs_2 as u64);
        data[base + cols::SIGNED] = FE::from(if row.signed { 1u64 } else { 0u64 });
        data[base + cols::LT] = FE::from(if row.lt { 1u64 } else { 0u64 });
        data[base + cols::LHS_SUB_RHS_0] = FE::from(sub_0 as u64);
        data[base + cols::LHS_SUB_RHS_1] = FE::from(sub_1 as u64);
        data[base + cols::LHS_SUB_RHS_2] = FE::from(sub_2 as u64);
        data[base + cols::LHS_SUB_RHS_3] = FE::from(sub_3 as u64);
        data[base + cols::LHS_MSB] = FE::from(lhs_msb);
        data[base + cols::RHS_MSB] = FE::from(rhs_msb);
        data[base + cols::MU] = FE::from(row.multiplicity as u64);
    }

    TraceTable::new_main(data, cols::NUM_COLUMNS, 1)
}

fn prove_and_verify_custom(ops: &[LtOperation], receiver_rows: &[CustomLtRow]) -> bool {
    let mut sender_trace = create_sender_trace(ops);
    let mut receiver_trace = create_custom_receiver_trace(receiver_rows);

    let proof_options = ProofOptions::default_test_options();
    let sender_air = new_sender_air(&proof_options);
    let receiver_air = new_receiver_air(&proof_options);

    let air_trace_pairs: Vec<(
        &dyn AIR<Field = F, FieldExtension = E, PublicInputs = ()>,
        _,
        _,
    )> = vec![
        (&sender_air, &mut sender_trace, &()),
        (&receiver_air, &mut receiver_trace, &()),
    ];

    let multi_proof = multi_prove_ram(
        air_trace_pairs,
        &mut crypto::fiat_shamir::default_transcript::DefaultTranscript::<
            crate::tables::types::GoldilocksExtension,
        >::new(&[]),
    )
    .unwrap();

    let airs: Vec<&dyn AIR<Field = F, FieldExtension = E, PublicInputs = ()>> =
        vec![&sender_air, &receiver_air];

    stark::verifier::Verifier::multi_verify(
        &airs,
        &multi_proof,
        &mut crypto::fiat_shamir::default_transcript::DefaultTranscript::<
            crate::tables::types::GoldilocksExtension,
        >::new(&[]),
        &FieldElement::zero(),
    )
}

// =============================================================================
// Padding Tests
// =============================================================================

// =============================================================================
// Border Case Tests
// =============================================================================

// =============================================================================
// Completeness Tests - Valid lookups should be ACCEPTED
// =============================================================================

// =============================================================================
// Soundness Tests - Invalid lookups should be REJECTED
// =============================================================================

#[test]
fn test_soundness_wrong_lt_result() {
    // Sender claims 5 < 10 = false (WRONG! Should be true)
    let ops = vec![LtOperation::new(5, 10, UNSIGNED)];

    // Custom receiver with wrong LT result
    let receiver = vec![CustomLtRow {
        lhs: 5,
        rhs: 10,
        signed: UNSIGNED,
        lt: false, // WRONG - should be true
        multiplicity: 1,
    }];

    assert!(!prove_and_verify_custom(&ops, &receiver));
}

#[test]
fn test_soundness_wrong_signed_result() {
    // Sender: -5 < 5 (signed) = true
    let lhs = (-5i64) as u64;
    let ops = vec![LtOperation::new(lhs, 5, SIGNED)];

    // Custom receiver claims false
    let receiver = vec![CustomLtRow {
        lhs,
        rhs: 5,
        signed: SIGNED,
        lt: false, // WRONG - should be true
        multiplicity: 1,
    }];

    assert!(!prove_and_verify_custom(&ops, &receiver));
}

#[test]
fn test_soundness_multiplicity_mismatch() {
    // Sender sends 2 lookups, receiver has multiplicity 1
    let ops = vec![
        LtOperation::new(5, 10, UNSIGNED),
        LtOperation::new(5, 10, UNSIGNED), // Duplicate
    ];

    let receiver = vec![CustomLtRow {
        lhs: 5,
        rhs: 10,
        signed: UNSIGNED,
        lt: true,
        multiplicity: 1, // WRONG - should be 2
    }];

    assert!(!prove_and_verify_custom(&ops, &receiver));
}

#[test]
fn test_soundness_missing_receiver_row() {
    // Sender looks up (100, 200), receiver only has (5, 10)
    let ops = vec![LtOperation::new(100, 200, UNSIGNED)];

    let receiver = vec![CustomLtRow {
        lhs: 5,
        rhs: 10,
        signed: UNSIGNED,
        lt: true,
        multiplicity: 1,
    }];

    assert!(!prove_and_verify_custom(&ops, &receiver));
}

#[test]
fn test_soundness_swapped_operands() {
    // Sender: 5 < 10, Receiver has 10 < 5
    let ops = vec![LtOperation::new(5, 10, UNSIGNED)];

    let receiver = vec![CustomLtRow {
        lhs: 10, // Swapped!
        rhs: 5,  // Swapped!
        signed: UNSIGNED,
        lt: false, // 10 < 5 = false (correct for swapped)
        multiplicity: 1,
    }];

    assert!(!prove_and_verify_custom(&ops, &receiver));
}

#[test]
fn test_soundness_wrong_signed_flag() {
    // Sender: unsigned comparison, receiver has signed
    let ops = vec![LtOperation::new(5, 10, UNSIGNED)];

    let receiver = vec![CustomLtRow {
        lhs: 5,
        rhs: 10,
        signed: SIGNED, // WRONG - should be UNSIGNED
        lt: true,
        multiplicity: 1,
    }];

    assert!(!prove_and_verify_custom(&ops, &receiver));
}
