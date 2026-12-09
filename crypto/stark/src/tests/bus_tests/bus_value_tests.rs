//! Unit tests for BusValue and LinearTerm combine logic.

use math::field::element::FieldElement;
use math::field::goldilocks::GoldilocksField;

use crate::lookup::{BusValue, LinearTerm, Packing};

type F = GoldilocksField;
type FE = FieldElement<F>;

// =============================================================================
// BusValue::combine_from tests
// =============================================================================

// =============================================================================
// Helper function tests
// =============================================================================

#[test]
fn test_constant_helper() {
    // BusValue::constant(42) should create Linear([Constant(42)])
    let bv = BusValue::constant(42);

    match bv {
        BusValue::Linear(terms) => {
            assert_eq!(terms.len(), 1);
            match &terms[0] {
                LinearTerm::Constant(v) => assert_eq!(*v, 42),
                _ => panic!("expected Constant term"),
            }
        }
        _ => panic!("expected Linear variant"),
    }
}

/// The one bus element a constant contributes, evaluated over no columns.
fn value_of(v: &BusValue) -> FE {
    let elements = v.combine_from(|_| FE::zero());
    assert_eq!(elements.len(), 1);
    elements[0]
}

/// ★ A constant of 2^63 or more is itself, not `value - 2^64` (which an `i64`
/// cast would give: `value - 2^32 + 1` in Goldilocks); one below 2^63 keeps
/// its single `Constant` term, so no existing interaction changes shape.
#[test]
fn a_constant_at_or_past_two_to_the_63_is_itself() {
    for value in [
        1u64 << 63,
        (1 << 63) + 1,
        0xFFFF_FFFF_0000_0000,
        0xFFFF_FFFF_0000_0001,
        u64::MAX - 1,
        u64::MAX,
    ] {
        assert_eq!(
            value_of(&BusValue::constant(value)),
            FE::from(value),
            "constant({value:#x})"
        );
    }
    for value in [0u64, 1, 0x42, (1 << 32) - 1, (1 << 63) - 1] {
        let v = BusValue::constant(value);
        assert_eq!(
            v,
            BusValue::Linear(vec![LinearTerm::Constant(value as i64)])
        );
        assert_eq!(value_of(&v), FE::from(value));
    }
}

// =============================================================================
// Metadata tests
// =============================================================================

#[test]
fn test_packed_num_bus_elements() {
    // Packed delegates to Packing::num_bus_elements
    let bv_direct = BusValue::Packed {
        start_column: 0,
        packing: Packing::Direct,
    };
    let bv_word2l = BusValue::Packed {
        start_column: 0,
        packing: Packing::Word2L,
    };
    let bv_dwordhl = BusValue::Packed {
        start_column: 0,
        packing: Packing::DWordHL,
    };

    assert_eq!(bv_direct.num_bus_elements(), 1);
    assert_eq!(bv_word2l.num_bus_elements(), 1);
    assert_eq!(bv_dwordhl.num_bus_elements(), 2); // DWordHL produces 2 elements
}

#[test]
fn test_packed_column_indices() {
    // Packed returns range [start_column, start_column + num_columns)
    let bv = BusValue::Packed {
        start_column: 3,
        packing: Packing::Word2L, // 2 columns
    };

    let indices = bv.column_indices();
    assert_eq!(indices, vec![3, 4]);
}

// =============================================================================
// LinearTerm::ColumnUnsigned tests
// =============================================================================

#[test]
fn test_linear_mixed_column_and_column_unsigned() {
    // Mix of Column (signed) and ColumnUnsigned: 3*col[0] + large*col[1]
    let large_coeff: u64 = 0x8000_0000_0000_0000;
    let bv = BusValue::Linear(vec![
        LinearTerm::Column {
            coefficient: 3,
            column: 0,
        },
        LinearTerm::ColumnUnsigned {
            coefficient: large_coeff,
            column: 1,
        },
    ]);

    let columns = [FE::from(10u64), FE::from(2u64)];
    let combined: Vec<FE> = bv.combine_from(|col| columns[col]);

    assert_eq!(combined.len(), 1);
    // 3*10 + large_coeff*2
    let expected = FE::from(30u64) + FE::from(large_coeff) * FE::from(2u64);
    assert_eq!(combined[0], expected);
}

#[test]
fn test_linear_mixed_all_term_types() {
    // Mix of all term types: 2*col[0] + large*col[1] + 10
    let large_coeff: u64 = 0xFFFF_FFFF_FFFF_FFFF;
    let bv = BusValue::Linear(vec![
        LinearTerm::Column {
            coefficient: 2,
            column: 0,
        },
        LinearTerm::ColumnUnsigned {
            coefficient: large_coeff,
            column: 1,
        },
        LinearTerm::Constant(10),
    ]);

    let columns = [FE::from(5u64), FE::from(3u64)];
    let combined: Vec<FE> = bv.combine_from(|col| columns[col]);

    assert_eq!(combined.len(), 1);
    // 2*5 + large*3 + 10
    let expected = FE::from(10u64) + FE::from(large_coeff) * FE::from(3u64) + FE::from(10u64);
    assert_eq!(combined[0], expected);
}

#[test]
fn test_linear_column_unsigned_column_indices() {
    // ColumnUnsigned should appear in column_indices
    let bv = BusValue::Linear(vec![
        LinearTerm::Column {
            coefficient: 1,
            column: 2,
        },
        LinearTerm::ColumnUnsigned {
            coefficient: 0x8000_0000_0000_0000,
            column: 7,
        },
        LinearTerm::Constant(42),
    ]);

    let indices = bv.column_indices();
    assert_eq!(indices, vec![2, 7]);
}
