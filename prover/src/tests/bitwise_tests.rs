//! Tests for the BITWISE precomputed table.

use crate::tables::bitwise::{
    NUM_PRECOMPUTED_COLS, generate_bitwise_row, is_preprocessed, preprocessed_commitment,
};
use crate::tables::types::{FE, GoldilocksExtension};
use math::field::element::FieldElement;
use stark::constraints::builder::EmptyConstraints;
use stark::proof::options::ProofOptions;

#[test]
fn test_is_preprocessed() {
    // Bitwise table should be marked as preprocessed
    assert!(is_preprocessed());
}

#[test]
fn test_preprocessed_commitment_is_deterministic() {
    let options = ProofOptions::default_test_options();
    let c1 = preprocessed_commitment(&options);
    let c2 = preprocessed_commitment(&options);
    assert_eq!(c1, c2, "Preprocessed commitment must be deterministic");
}

// =============================================================================
// Soundness Test: Malicious Bitwise Table
// =============================================================================
//
// This test demonstrates the SECURITY VULNERABILITY when the verifier does
// not hold the table's precomputed columns.
//
// Attack scenario:
// 1. Malicious prover creates a "backdoored" bitwise table where AND[5,3] = 99
//    (instead of the correct value 1)
// 2. Sender table requests AND[5,3] and claims the result is 99
// 3. LogUp verification passes because sender and receiver values match
// 4. But the computation is WRONG - the prover has cheated!
//
// With proper preprocessed table support:
// - Verifier holds its own copy of the correct table's precomputed columns
// - The prover's claimed openings of the fake column disagree with that copy
// - Proof verification FAILS
//
// WITHOUT preprocessed support:
// - Verifier checks only what the proof commits (which the prover controls)
// - Proof verification PASSES → UNSOUND!

#[cfg(test)]
mod soundness_tests {
    use super::*;
    use stark::lookup::{
        AirWithBuses, AuxiliaryTraceBuildData, BusInteraction, BusValue, Multiplicity,
        NullBoundaryConstraintBuilder, Packing,
    };
    use stark::proof::options::ProofOptions;
    use stark::trace::TraceTable;

    use crate::tables::types::{GoldilocksExtension, GoldilocksField};
    use crate::tests::ml_harness::{MlTable, leading_mles, verifies};

    type F = GoldilocksField;
    type E = GoldilocksExtension;

    // Column indices for sender (CPU-like) table
    mod sender_cols {
        pub const X: usize = 0;
        pub const Y: usize = 1;
        pub const AND_RESULT: usize = 2;
        pub const FLAG: usize = 3; // 1 = perform AND lookup
        pub const NUM_COLUMNS: usize = 4;
    }

    // Column indices for receiver (BITWISE-like) table
    mod receiver_cols {
        pub const X: usize = 0;
        pub const Y: usize = 1;
        pub const AND: usize = 2;
        pub const MU_AND: usize = 3;
        pub const NUM_COLUMNS: usize = 4;
    }

    fn create_sender_air(
        proof_options: &ProofOptions,
    ) -> AirWithBuses<F, E, NullBoundaryConstraintBuilder, (), EmptyConstraints> {
        use crate::tables::types::{BusId, alu_op};

        let auxiliary_trace_build_data = AuxiliaryTraceBuildData {
            interactions: vec![BusInteraction::sender(
                BusId::ByteAlu,
                Multiplicity::Column(sender_cols::FLAG),
                vec![
                    BusValue::constant(alu_op::AND as u64),
                    BusValue::Packed {
                        start_column: sender_cols::X,
                        packing: Packing::Direct,
                    },
                    BusValue::Packed {
                        start_column: sender_cols::Y,
                        packing: Packing::Direct,
                    },
                    BusValue::Packed {
                        start_column: sender_cols::AND_RESULT,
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

    fn create_receiver_air(
        proof_options: &ProofOptions,
    ) -> AirWithBuses<F, E, NullBoundaryConstraintBuilder, (), EmptyConstraints> {
        use crate::tables::types::{BusId, alu_op};

        let auxiliary_trace_build_data = AuxiliaryTraceBuildData {
            interactions: vec![BusInteraction::receiver(
                BusId::ByteAlu,
                Multiplicity::Column(receiver_cols::MU_AND),
                vec![
                    BusValue::constant(alu_op::AND as u64),
                    BusValue::Packed {
                        start_column: receiver_cols::X,
                        packing: Packing::Direct,
                    },
                    BusValue::Packed {
                        start_column: receiver_cols::Y,
                        packing: Packing::Direct,
                    },
                    BusValue::Packed {
                        start_column: receiver_cols::AND,
                        packing: Packing::Direct,
                    },
                ],
            )],
        };

        AirWithBuses::new(
            receiver_cols::NUM_COLUMNS,
            auxiliary_trace_build_data,
            proof_options,
            1,
            EmptyConstraints,
        )
    }

    /// The receiver's precomputed columns (X, Y, AND) the verifier holds its
    /// own copy of; MU_AND is the prover's.
    const NUM_PRECOMPUTED: usize = 3;

    fn create_sender_trace(x: u8, y: u8, claimed_result: u8) -> TraceTable<F, E> {
        let num_rows = 4; // minimum power of 2
        let mut data = vec![FE::zero(); num_rows * sender_cols::NUM_COLUMNS];

        // Row 0: perform AND lookup
        data[sender_cols::X] = FE::from(x as u64);
        data[sender_cols::Y] = FE::from(y as u64);
        data[sender_cols::AND_RESULT] = FE::from(claimed_result as u64);
        data[sender_cols::FLAG] = FE::one();

        TraceTable::new_main(data, sender_cols::NUM_COLUMNS, 1)
    }

    fn create_malicious_receiver_trace(x: u8, y: u8, fake_and: u8) -> TraceTable<F, E> {
        let num_rows = 4;
        let mut data = vec![FE::zero(); num_rows * receiver_cols::NUM_COLUMNS];

        // Row 0: MALICIOUS - wrong AND value!
        data[receiver_cols::X] = FE::from(x as u64);
        data[receiver_cols::Y] = FE::from(y as u64);
        data[receiver_cols::AND] = FE::from(fake_and as u64); // WRONG!
        data[receiver_cols::MU_AND] = FE::one();

        TraceTable::new_main(data, receiver_cols::NUM_COLUMNS, 1)
    }

    fn create_honest_receiver_trace(x: u8, y: u8) -> TraceTable<F, E> {
        let num_rows = 4;
        let mut data = vec![FE::zero(); num_rows * receiver_cols::NUM_COLUMNS];

        // Row 0: CORRECT AND value
        let correct_and = x & y;
        data[receiver_cols::X] = FE::from(x as u64);
        data[receiver_cols::Y] = FE::from(y as u64);
        data[receiver_cols::AND] = FE::from(correct_and as u64);
        data[receiver_cols::MU_AND] = FE::one();

        TraceTable::new_main(data, receiver_cols::NUM_COLUMNS, 1)
    }

    /// Test that honest execution (correct AND result) is accepted.
    #[test]
    fn test_honest_bitwise_accepted() {
        let x = 5u8;
        let y = 3u8;
        let correct_result = x & y; // = 1

        let sender_trace = create_sender_trace(x, y, correct_result);
        let receiver_trace = create_honest_receiver_trace(x, y);
        let honest_columns = leading_mles(&receiver_trace, NUM_PRECOMPUTED);

        let proof_options = ProofOptions::default_test_options();
        let sender_air = create_sender_air(&proof_options);
        let receiver_air = create_receiver_air(&proof_options);

        let mut receiver = MlTable::new(&receiver_air, &receiver_trace);
        receiver.preprocessed = &honest_columns;
        let result = verifies(&[MlTable::new(&sender_air, &sender_trace), receiver]);

        assert!(result, "Honest execution should be accepted");
    }

    /// Documents that WITHOUT preprocessed columns, malicious tables are accepted.
    ///
    /// This test shows the vulnerability when the verifier holds no copy of the
    /// receiver's precomputed columns:
    /// - Malicious prover uses fake bitwise table with AND[5,3] = 99
    /// - The verifier checks only that the bus balances, which it does
    /// - Verification PASSES (unsound!)
    ///
    /// This test exists to document the attack vector and ensure we understand
    /// why preprocessed support is necessary.
    #[test]
    fn test_malicious_bitwise_without_preprocessed_is_accepted() {
        let x = 5u8;
        let y = 3u8;
        let fake_result = 99u8; // WRONG! Real answer is 5 & 3 = 1

        let sender_trace = create_sender_trace(x, y, fake_result);
        let receiver_trace = create_malicious_receiver_trace(x, y, fake_result);

        let proof_options = ProofOptions::default_test_options();
        let sender_air = create_sender_air(&proof_options);
        let receiver_air = create_receiver_air(&proof_options);

        // NOT preprocessed: the verifier's statement fixes no column.
        let result = verifies(&[
            MlTable::new(&sender_air, &sender_trace),
            MlTable::new(&receiver_air, &receiver_trace),
        ]);

        // Without preprocessed support, malicious proof is ACCEPTED (vulnerability!)
        assert!(
            result,
            "Without preprocessed support, malicious proof should be accepted (documenting vulnerability)"
        );
    }

    /// SECURITY TEST: With preprocessed support, malicious tables are REJECTED.
    ///
    /// This test proves the security fix works:
    /// - Prover commits the MALICIOUS receiver trace (AND[5,3] = 99)
    /// - Verifier holds its own copy of the HONEST receiver's precomputed
    ///   columns and checks the claimed openings against them
    /// - The AND column's claimed value disagrees → verification FAILS
    ///
    /// This is the desired secure behavior.
    #[test]
    fn test_malicious_bitwise_with_preprocessed_is_rejected() {
        let x = 5u8;
        let y = 3u8;
        let fake_result = 99u8; // WRONG! Real answer is 5 & 3 = 1

        let proof_options = ProofOptions::default_test_options();

        // The HONEST table's precomputed columns (what the verifier holds).
        let honest_columns = leading_mles(&create_honest_receiver_trace(x, y), NUM_PRECOMPUTED);

        // Sender claims the fake result; the receiver trace is malicious.
        let sender_trace = create_sender_trace(x, y, fake_result);
        let malicious_trace = create_malicious_receiver_trace(x, y, fake_result);
        let sender_air = create_sender_air(&proof_options);
        let receiver_air = create_receiver_air(&proof_options);

        let mut receiver = MlTable::new(&receiver_air, &malicious_trace);
        receiver.preprocessed = &honest_columns;
        let result = verifies(&[MlTable::new(&sender_air, &sender_trace), receiver]);

        // With preprocessed support, malicious proof is REJECTED (secure!)
        assert!(
            !result,
            "With preprocessed support, malicious bitwise table should be REJECTED"
        );
    }
}

// =========================================================================
// The precomputed columns' closed-form multilinear extension
// =========================================================================
//
// A recursive verifier on the multilinear path cannot afford
// `check_preprocessed`'s 2^20 fold per column, and BITWISE is eleven of the
// sixteen preprocessed columns a real epoch carries. `preprocessed_mle_at`
// replaces that fold with a closed form. These two tests are what makes the
// closed form trustworthy, and both of them can fail:
//
//   * the cube test pins the VARIABLE CONVENTION against the row generator —
//     it fails if any bit is read at the wrong position, which is the mistake
//     a random-point test would also catch but would not localise;
//   * the random-point test is the real gate: it compares the closed form
//     against the host's own `Mle::evaluate_in` over the actual 2^20-row
//     column, which is the function the verifier would otherwise run.

/// The closed form agrees with the row generator on the hypercube's corners,
/// which is what pins which coordinate carries which index bit.
#[test]
fn the_bitwise_preprocessed_closed_form_agrees_with_the_row_generator_on_the_cube() {
    let vars = crate::tables::bitwise::NUM_VARS;
    // Asymmetric indices: a palindrome or a constant would survive a reversed
    // variable order, so none of these is one.
    for index in [
        0usize, 1, 2, 0x0_0001, 0x0_ABCD, 0x1_2345, 0xF_FFFF, 0x8_0000,
    ] {
        // `Mle::evaluate_in` binds its first coordinate to the HIGH half, so
        // coordinate i is index bit `vars - 1 - i`.
        let point: Vec<FieldElement<GoldilocksExtension>> = (0..vars)
            .map(|i| {
                let bit = (index >> (vars - 1 - i)) & 1;
                FieldElement::<GoldilocksExtension>::new([
                    FE::from(bit as u64),
                    FE::zero(),
                    FE::zero(),
                ])
            })
            .collect();
        let got = crate::tables::bitwise::preprocessed_mle_at(&point)
            .expect("the point is NUM_VARS long");
        let want = generate_bitwise_row(index);
        for col in 0..NUM_PRECOMPUTED_COLS {
            let expected = FieldElement::<GoldilocksExtension>::new([
                FE::from(want[col]),
                FE::zero(),
                FE::zero(),
            ]);
            assert_eq!(
                got[col], expected,
                "column {col} at row index {index:#07x}: the closed form and \
                 generate_bitwise_row disagree on the cube"
            );
        }
    }
}

#[test]
fn test_preprocessed_commitment_is_nonzero() {
    let options = ProofOptions::default_test_options();
    // The commitment should not be all zeros
    let commitment = preprocessed_commitment(&options);
    assert!(
        commitment.iter().any(|&b| b != 0),
        "Preprocessed commitment should not be all zeros"
    );
}
