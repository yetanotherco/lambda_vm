//! Tests for the IS_WH table and the IS_WHH template (spec #1003, #1015, #1017).

use crate::tables::bitwise::{BitwiseHistogram, BitwiseOperation, BitwiseOperationType};
use crate::tables::is_wh::{
    IsWhKey, collect_bitwise_from_is_wh, cols, dedup_is_wh_rows, generate_is_wh_trace,
};
use crate::tables::types::FE;

const A: IsWhKey = IsWhKey {
    word: 0x0000_0001,
    half: 0x0002,
};
const B: IsWhKey = IsWhKey {
    word: 0xFFFF_FFFF,
    half: 0xFFFF,
};

// =========================================================================
// Keys and dedup
// =========================================================================

#[test]
fn test_is_wh_key_of_dword_takes_the_top_48_bits() {
    let key = IsWhKey::of_dword(0x1234_5678_9ABC_DEF0);
    assert_eq!(key.word, 0x1234_5678, "word = bits 32..64");
    assert_eq!(key.half, 0x9ABC, "half = bits 16..32");
    // The low half is not part of the key: it is IS_HALF-checked by the caller.
    assert_eq!(IsWhKey::of_dword(0x1234_5678_9ABC_0000), key);
}

// =========================================================================
// Trace
// =========================================================================

#[test]
fn test_is_wh_trace_exact_power_of_two_has_no_padding() {
    let keys: Vec<IsWhKey> = (0..8).map(|i| IsWhKey { word: i, half: 0 }).collect();
    let trace = generate_is_wh_trace(&dedup_is_wh_rows(keys));
    assert_eq!(trace.num_rows(), 8);
    for row in 0..8 {
        assert_eq!(*trace.main_table.get(row, cols::MU), FE::one());
    }
}

// =========================================================================
// BITWISE collector
// =========================================================================

fn half_op(v: u16) -> BitwiseOperation {
    BitwiseOperation::halfword(BitwiseOperationType::IsHalf, v as u8, (v >> 8) as u8)
}

fn b20_op(v: u64) -> BitwiseOperation {
    BitwiseOperation::b20(v as u8, (v >> 8) as u8, (v >> 16) as u8)
}

/// Every lookup the collector counts, one op per unit of multiplicity.
fn expected_ops(rows: &[(IsWhKey, u64)], padding: usize) -> Vec<BitwiseOperation> {
    let mut ops = Vec::new();
    for (key, mu) in rows {
        for _ in 0..*mu {
            ops.push(half_op(key.half));
            ops.push(half_op((key.word & 0xFFFF) as u16));
            ops.push(half_op((key.word >> 16) as u16));
        }
        ops.push(b20_op(*mu));
    }
    ops.extend(std::iter::repeat_n(b20_op(0), padding));
    ops
}

#[test]
fn test_is_wh_collector_counts_mu_bound_and_padding() {
    let keys = [A, B, A];
    let mut got = BitwiseHistogram::new();
    collect_bitwise_from_is_wh(&dedup_is_wh_rows(keys), &mut got);

    // Rows (A, 2), (B, 1), two padding rows each sending IS_B20[0].
    let mut want = BitwiseHistogram::new();
    want.add_ops(&expected_ops(&[(A, 2), (B, 1)], 2));
    assert!(got == want, "collector disagrees with the table's sends");
}
