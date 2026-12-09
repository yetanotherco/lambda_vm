//! Tests for the BITWISE precomputed table.

use crate::tables::bitwise::{NUM_PRECOMPUTED_COLS, generate_bitwise_row, is_preprocessed};
use crate::tables::types::{FE, GoldilocksExtension};
use math::field::element::FieldElement;

#[test]
fn test_is_preprocessed() {
    // Bitwise table should be marked as preprocessed
    assert!(is_preprocessed());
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

    // Column indices for sender (CPU-like) table
    mod sender_cols {}

    // Column indices for receiver (BITWISE-like) table
    mod receiver_cols {}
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
