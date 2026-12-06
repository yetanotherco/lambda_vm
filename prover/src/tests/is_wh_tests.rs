//! Tests for the IS_WH table and the IS_WHH template (spec #1003, #1015, #1017),
//! and for the KECCAK `state_ptr` that is their first caller.

use crate::tables::bitwise::{BitwiseHistogram, BitwiseOperation, BitwiseOperationType};
use crate::tables::is_wh::{
    IsWhKey, collect_bitwise_from_is_wh, cols, dedup_is_wh_rows, generate_is_wh_trace,
};
use crate::tables::keccak::{
    self, KeccakConstraints, KeccakOperation, cols as keccak_cols, generate_keccak_trace,
};
use crate::tables::types::FE;
use crate::test_utils::{E, busless_air, validate_busless};

const A: IsWhKey = IsWhKey {
    word: 0x0000_0001,
    half: 0x0002,
};
const B: IsWhKey = IsWhKey {
    word: 0xFFFF_FFFF,
    half: 0xFFFF,
};

fn keccak_op(state_addr: u64) -> KeccakOperation {
    KeccakOperation {
        timestamp: 7,
        state_addr,
        input: [0x0102_0304_0506_0708; 25],
        output: [0; 25],
        sponge: None,
    }
}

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

// =========================================================================
// KECCAK state_ptr as DWordWHH
// =========================================================================

/// `state_ptr[lane]` recomposed from its three limbs.
fn state_ptr_value(t: &stark::trace::TraceTable<crate::test_utils::F, E>, lane: usize) -> u64 {
    let limb = |l: usize| {
        t.main_table
            .get(0, keccak_cols::state_ptr(lane, l))
            .canonical_u64()
    };
    limb(0) | (limb(1) << 16) | (limb(2) << 32)
}

/// The ADD from `addr` to `state_ptr` has to carry across both limb boundaries
/// of a DWordWHH: into `half_mid` at 2^16 and into `word_hi` at 2^32.
#[test]
fn test_keccak_state_ptr_whh_across_limb_boundaries() {
    let air = busless_air(keccak_cols::NUM_COLUMNS, KeccakConstraints);
    for state_addr in [
        0x1000,
        0x0000_0000_FFFF_FFA0, // lanes cross 2^32 (word_hi 0 → 1)
        0x0000_FFFF_FFFF_FFA0, // lanes cross 2^48 (word_hi low half wraps)
        0x0000_0000_0000_FFF8, // lane 1 crosses 2^16 (half_mid 0 → 1)
    ] {
        let op = keccak_op(state_addr);
        let trace = generate_keccak_trace(std::slice::from_ref(&op));
        for lane in 0..25 {
            assert_eq!(
                state_ptr_value(&trace, lane),
                state_addr + 8 * lane as u64,
                "state_ptr[{lane}] for addr {state_addr:#x}"
            );
        }
        assert!(
            validate_busless(&air, &trace),
            "honest KECCAK trace must satisfy the ADD for addr {state_addr:#x}"
        );

        // The IS_WH keys are the top 48 bits of the same pointers.
        let keys: Vec<IsWhKey> = keccak::is_wh_keys(std::slice::from_ref(&op)).collect();
        assert_eq!(keys.len(), 25);
        for (lane, key) in keys.iter().enumerate() {
            assert_eq!(*key, IsWhKey::of_dword(state_addr + 8 * lane as u64));
        }
    }
}

/// A `state_ptr` whose limbs describe a different address than `addr + 8·lane`
/// is rejected by the ADD, so the IS_WH keys cannot drift from the real pointers.
#[test]
fn test_keccak_state_ptr_whh_rejects_a_shifted_word() {
    let air = busless_air(keccak_cols::NUM_COLUMNS, KeccakConstraints);
    let mut trace = generate_keccak_trace(&[keccak_op(0x1000)]);
    let col = keccak_cols::state_ptr(3, 2);
    let old = *trace.main_table.get(0, col);
    trace.main_table.set(0, col, old + FE::one());
    assert!(!validate_busless(&air, &trace));
}
