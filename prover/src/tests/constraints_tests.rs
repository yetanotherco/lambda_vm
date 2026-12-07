//! Tests for the 64-bit VM constraint templates.

use crate::constraints::templates::{AddLinearTerm, AddOperand};
use crate::tables::types::FE;

// =========================================================================
// Basic tests
// =========================================================================

// =========================================================================
// IS_BIT formula verification tests
// =========================================================================

#[test]
fn test_is_bit_formula_invalid_two() {
    // IS_BIT formula: cond * X * (1 - X) = 0
    // When X = 2: cond * 2 * (-1) = -2 ≠ 0 ✗
    let cond = FE::one();
    let x = FE::from(2u64);
    let result = cond * x * (FE::one() - x);
    assert_ne!(result, FE::zero());
}

// =========================================================================
// ADD carry computation verification tests
// =========================================================================

// =========================================================================
// AddOperand tests
// =========================================================================

#[test]
fn test_add_operand_from_word() {
    // Test Word → DWordWL (single column, zero-extended)
    let op = AddOperand::from_word(5);
    match op {
        AddOperand::Linear { lo, hi } => {
            assert_eq!(lo.len(), 1);
            assert!(hi.is_empty());
            match &lo[0] {
                AddLinearTerm::Column {
                    coefficient,
                    column,
                } => {
                    assert_eq!(*coefficient, 1);
                    assert_eq!(*column, 5);
                }
                _ => panic!("Expected Column"),
            }
        }
        _ => panic!("Expected Linear variant"),
    }
}

#[test]
fn test_add_operand_linear_with_negative_coefficient() {
    // Test linear operand with negative coefficient: 4 - 2*c
    // This represents expressions like `4 - 2 * c_type_instruction`
    let op = AddOperand::linear(
        &[
            AddLinearTerm::Constant(4),
            AddLinearTerm::Column {
                coefficient: -2,
                column: 0,
            },
        ],
        &[], // hi = 0
    );
    match op {
        AddOperand::Linear { lo, hi } => {
            assert_eq!(lo.len(), 2);
            assert!(hi.is_empty());

            match &lo[0] {
                AddLinearTerm::Constant(v) => assert_eq!(*v, 4),
                _ => panic!("Expected Constant"),
            }
            match &lo[1] {
                AddLinearTerm::Column {
                    coefficient,
                    column,
                } => {
                    assert_eq!(*coefficient, -2);
                    assert_eq!(*column, 0);
                }
                _ => panic!("Expected Column"),
            }
        }
        _ => panic!("Expected Linear variant"),
    }
}

#[test]
fn test_linear_term_negative_coefficient_formula() {
    // Verify that 4 - 2*1 = 2 using field arithmetic
    // This simulates: constant(4) + coefficient(-2) * column_value(1)
    let constant = FE::from(4u64);
    let coefficient = -FE::from(2u64);
    let col_value = FE::one();

    let result = constant + coefficient * col_value;
    assert_eq!(result, FE::from(2u64));
}

// =========================================================================
// CPU Constraints tests
// =========================================================================
