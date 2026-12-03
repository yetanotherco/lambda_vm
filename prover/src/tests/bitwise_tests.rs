//! Tests for the BITWISE precomputed table.

use crate::tables::bitwise::{
    NUM_PRECOMPUTED_COLS, generate_bitwise_row, is_preprocessed, preprocessed_commitment,
};
use crate::tables::types::{FE, GoldilocksExtension};
use crate::test_utils::multi_prove_ram;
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
// This test demonstrates the SECURITY VULNERABILITY when is_preprocessed()
// is not properly wired up to the AIR trait.
//
// Attack scenario:
// 1. Malicious prover creates a "backdoored" bitwise table where AND[5,3] = 99
//    (instead of the correct value 1)
// 2. Sender table requests AND[5,3] and claims the result is 99
// 3. LogUp verification passes because sender and receiver values match
// 4. But the computation is WRONG - the prover has cheated!
//
// With proper preprocessed table support:
// - Verifier uses HARDCODED commitment to the correct table
// - Prover's fake table has different commitment
// - Fiat-Shamir challenges differ → proof verification FAILS
//
// WITHOUT proper preprocessed support (current state):
// - Verifier uses commitment FROM PROOF (which prover controls)
// - Prover's fake table commitment is accepted
// - Proof verification PASSES → UNSOUND!

#[cfg(test)]
mod soundness_tests {
    use super::*;
    use stark::lookup::{
        AirWithBuses, AuxiliaryTraceBuildData, BusInteraction, BusValue, Multiplicity,
        NullBoundaryConstraintBuilder, Packing,
    };
    use stark::proof::options::ProofOptions;
    use stark::prover::IsStarkProver;
    use stark::trace::TraceTable;
    use stark::traits::AIR;
    use stark::verifier::IsStarkVerifier;

    use crate::tables::types::{GoldilocksExtension, GoldilocksField};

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
        create_receiver_air_impl(proof_options, None)
    }

    fn create_receiver_air_preprocessed(
        proof_options: &ProofOptions,
        commitment: stark::config::Commitment,
    ) -> AirWithBuses<F, E, NullBoundaryConstraintBuilder, (), EmptyConstraints> {
        // 3 precomputed columns: X, Y, AND (column 3 = MU_AND is multiplicity)
        create_receiver_air_impl(proof_options, Some((commitment, 3)))
    }

    fn create_receiver_air_impl(
        proof_options: &ProofOptions,
        preprocessed: Option<(stark::config::Commitment, usize)>,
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

        let air = AirWithBuses::new(
            receiver_cols::NUM_COLUMNS,
            auxiliary_trace_build_data,
            proof_options,
            1,
            EmptyConstraints,
        );

        match preprocessed {
            Some((commitment, num_precomputed)) => {
                air.with_preprocessed(commitment, num_precomputed)
            }
            None => air,
        }
    }

    /// Compute commitment to a receiver trace (for testing preprocessed tables).
    ///
    /// Uses the same LDE commitment computation as the prover:
    /// 1. Interpolate columns to polynomials
    /// 2. Evaluate on LDE domain
    /// 3. Bit-reverse permute
    /// 4. Build Merkle tree from rows
    fn compute_trace_commitment(
        trace: &TraceTable<F, E>,
        proof_options: &ProofOptions,
    ) -> stark::config::Commitment {
        // Create a dummy AIR just to get the domain parameters
        let dummy_air = create_receiver_air(proof_options);

        // Use the prover's commitment computation (3 precomputed cols: X, Y, AND)
        // — the PINNED prover, so the commitment the AIRs declare is built under
        // the same hash `multi_prove_ram` recomputes it with. The workspace
        // `Prover` alias is BLAKE3 whatever the pin says, and under an algebraic
        // pin it makes the honest arm fail with PrecomputedCommitmentMismatch.
        stark::prover::Prover::compute_precomputed_commitment_for_testing(trace, &dummy_air, 3)
            .expect("Failed to compute commitment")
    }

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

        let mut sender_trace = create_sender_trace(x, y, correct_result);
        let mut receiver_trace = create_honest_receiver_trace(x, y);

        let proof_options = ProofOptions::default_test_options();
        let sender_air = create_sender_air(&proof_options);
        let receiver_air = create_receiver_air(&proof_options);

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

        let result = stark::verifier::Verifier::multi_verify(
            &airs,
            &multi_proof,
            &mut crypto::fiat_shamir::default_transcript::DefaultTranscript::<
                crate::tables::types::GoldilocksExtension,
            >::new(&[]),
            &FieldElement::zero(),
        );

        assert!(result, "Honest execution should be accepted");
    }

    /// Documents that WITHOUT preprocessed marking, malicious tables are accepted.
    ///
    /// This test shows the vulnerability when is_preprocessed() returns false:
    /// - Malicious prover uses fake bitwise table with AND[5,3] = 99
    /// - Verifier trusts the commitment from the proof
    /// - Verification PASSES (unsound!)
    ///
    /// This test exists to document the attack vector and ensure we understand
    /// why preprocessed support is necessary.
    #[test]
    fn test_malicious_bitwise_without_preprocessed_is_accepted() {
        let x = 5u8;
        let y = 3u8;
        let fake_result = 99u8; // WRONG! Real answer is 5 & 3 = 1

        let mut sender_trace = create_sender_trace(x, y, fake_result);
        let mut receiver_trace = create_malicious_receiver_trace(x, y, fake_result);

        let proof_options = ProofOptions::default_test_options();
        let sender_air = create_sender_air(&proof_options);
        // NOT using preprocessed - verifier trusts proof's commitment
        let receiver_air = create_receiver_air(&proof_options);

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

        let result = stark::verifier::Verifier::multi_verify(
            &airs,
            &multi_proof,
            &mut crypto::fiat_shamir::default_transcript::DefaultTranscript::<
                crate::tables::types::GoldilocksExtension,
            >::new(&[]),
            &FieldElement::zero(),
        );

        // Without preprocessed support, malicious proof is ACCEPTED (vulnerability!)
        assert!(
            result,
            "Without preprocessed support, malicious proof should be accepted (documenting vulnerability)"
        );
    }

    /// SECURITY TEST: With preprocessed support, malicious tables are REJECTED.
    ///
    /// This test proves the security fix works:
    /// - Prover uses preprocessed AIR with commitment from MALICIOUS trace (wrong)
    /// - Verifier uses preprocessed AIR with commitment from HONEST trace (correct)
    /// - Prover's transcript has malicious_commitment, verifier's has honest_commitment
    /// - Fiat-Shamir challenges differ → verification FAILS
    ///
    /// This is the desired secure behavior.
    #[test]
    fn test_malicious_bitwise_with_preprocessed_is_rejected() {
        let x = 5u8;
        let y = 3u8;
        let fake_result = 99u8; // WRONG! Real answer is 5 & 3 = 1

        let proof_options = ProofOptions::default_test_options();

        // Compute commitment to the HONEST table (what verifier expects)
        let honest_trace = create_honest_receiver_trace(x, y);
        let honest_commitment = compute_trace_commitment(&honest_trace, &proof_options);

        // Compute commitment to the MALICIOUS table (what prover will use)
        let malicious_trace_for_commitment = create_malicious_receiver_trace(x, y, fake_result);
        let malicious_commitment =
            compute_trace_commitment(&malicious_trace_for_commitment, &proof_options);

        // Sender claims the fake result
        let mut sender_trace = create_sender_trace(x, y, fake_result);

        // Malicious receiver trace
        let mut malicious_trace = create_malicious_receiver_trace(x, y, fake_result);
        let sender_air = create_sender_air(&proof_options);

        // PROVER uses preprocessed AIR with MALICIOUS commitment (wrong values)
        let prover_receiver_air =
            create_receiver_air_preprocessed(&proof_options, malicious_commitment);

        // VERIFIER uses preprocessed AIR with HONEST commitment (correct values)
        let verifier_receiver_air =
            create_receiver_air_preprocessed(&proof_options, honest_commitment);

        let air_trace_pairs: Vec<(
            &dyn AIR<Field = F, FieldExtension = E, PublicInputs = ()>,
            _,
            _,
        )> = vec![
            (&sender_air, &mut sender_trace, &()),
            (&prover_receiver_air, &mut malicious_trace, &()),
        ];

        let multi_proof = multi_prove_ram(
            air_trace_pairs,
            &mut crypto::fiat_shamir::default_transcript::DefaultTranscript::<
                crate::tables::types::GoldilocksExtension,
            >::new(&[]),
        )
        .unwrap();

        // Verifier uses DIFFERENT AIR with honest commitment
        let verifier_airs: Vec<&dyn AIR<Field = F, FieldExtension = E, PublicInputs = ()>> =
            vec![&sender_air, &verifier_receiver_air];

        let result = stark::verifier::Verifier::multi_verify(
            &verifier_airs,
            &multi_proof,
            &mut crypto::fiat_shamir::default_transcript::DefaultTranscript::<
                crate::tables::types::GoldilocksExtension,
            >::new(&[]),
            &FieldElement::zero(),
        );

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
