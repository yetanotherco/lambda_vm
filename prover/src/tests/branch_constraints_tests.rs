//! Tests for BRANCH table constraints.
//!
//! These tests verify:
//! - Constraint formula correctness (IS_BIT on carries)
//! - Carry computation validity
//! - Sign extension handling

use crate::tables::branch::{BranchOperation, compute_carries};
use crate::tables::types::FE;

// =========================================================================
// Basic Constraint Property Tests
// =========================================================================

// =========================================================================
// Carry Computation Tests
// =========================================================================

#[test]
fn test_carry_computation_negative_offset() {
    // pc = 0x1000, offset = -4 (sign-extended to 64-bit = 0xFFFF_FFFF_FFFF_FFFC)
    // lo: 0x1000 + 0xFFFF_FFFC = 0x1_0000_0FFC → carry_0 = 1
    // hi: 0 + 0xFFFF_FFFF + 1 = 0x1_0000_0000 → carry_1 = 1
    let base: u64 = 0x1000;
    let offset: u64 = (-4i64) as u64;

    let (carry_0, carry_1) = compute_carries(base, offset);

    assert_eq!(carry_0, 1);
    assert_eq!(carry_1, 1);
}

#[test]
fn test_carry_computation_large_negative_offset() {
    // pc = 0x1000_0000_0000, offset = -0x1000 (sign-extended = 0xFFFF_FFFF_FFFF_F000)
    // lo: 0 + 0xFFFF_F000 = 0xFFFF_F000 → carry_0 = 0
    // hi: 0x1000 + 0xFFFF_FFFF + 0 = 0x1_0000_0FFF → carry_1 = 1
    let base: u64 = 0x1000_0000_0000;
    let offset: u64 = (-0x1000i64) as u64;

    let (carry_0, carry_1) = compute_carries(base, offset);

    assert_eq!(carry_0, 0);
    assert_eq!(carry_1, 1);
}

// =========================================================================
// BranchOperation Tests
// =========================================================================

#[test]
fn test_branch_operation_negative_offset() {
    // -4 sign-extended to 64-bit
    let op = BranchOperation::new(0x1000, (-4i64) as u64, 0, false);
    assert_eq!(op.compute_next_pc(), 0x0FFC);
}

#[test]
fn test_branch_operation_jalr_negative_offset() {
    let op = BranchOperation::new(0x1000, (-16i64) as u64, 0x3000, true);
    // register (0x3000) + (-16) = 0x2FF0
    assert_eq!(op.compute_next_pc(), 0x2FF0);
}

// =========================================================================
// Sign Extension Tests
// =========================================================================

#[test]
fn test_sign_extension_negative() {
    // Offset with MSB=1 (negative): sign extension fills high word
    let offset: u32 = 0x8000_0000; // Min negative 32-bit signed
    let extended = offset as i32 as i64 as u64;
    assert_eq!(extended >> 32, 0xFFFF_FFFF); // High word should be all 1s
}

// =========================================================================
// Edge Case Tests
// =========================================================================

// =========================================================================
// IS_BIT Formula Tests
// =========================================================================

#[test]
fn test_is_bit_formula_invalid_two() {
    // IS_BIT formula: X * (1 - X) = 0
    // When X = 2: 2 * (-1) = -2 ≠ 0 ✗
    let x = FE::from(2u64);
    let result = x * (FE::one() - x);
    assert_ne!(result, FE::zero());
}
