//! The 160-bit suite's lean shape at the 2^16 tail of the upper levels.

/// Piece 5a (fast, shape only): an all-BLAKE2b program's lean shape at tail 2^16, just below, at
/// and above each threshold: the tail (2^16 round rows), the round chunk cap (2^18 round rows) and
/// the head tail (2^16 heads). Twelve round rows a compression. A B2-only program is not empty and
/// carries the B2L spread; no B3L family appears.
#[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
#[test]
fn close160_a_b2_only_shape_at_each_threshold() {
    use super::b3l_tables::{B3lShape, ROUTE2_FIXED_UPPER_TAIL_LOG};
    let tail = Some(ROUTE2_FIXED_UPPER_TAIL_LOG);
    let shape = |c: usize| B3lShape::of_rows_with_tail(0, c, 0, 0, 0, false, tail);
    assert_eq!(super::blake2b_lean::ROUNDS, 12);
    let k = 1usize << 10;
    for (c, rounds, heads) in [
        // 65,532 round rows: under the tail, one chunk.
        (5461usize, vec![64 * k], vec![8 * k]),
        // 65,544: one 2^16 chunk and the 8-row rest.
        (5462, vec![64 * k, 8], vec![8 * k]),
        // 262,140: under the 2^18 cap: 2^17, 2^16, then the tail's 2^16.
        (21_845, vec![128 * k, 64 * k, 64 * k], vec![32 * k]),
        // 262,152: one capped 2^18 chunk and the rest.
        (21_846, vec![256 * k, 8], vec![32 * k]),
        // Heads at the head tail: 65,535 heads, one chunk; 65,536, one; 65,537, a 2^16 and the rest.
        (
            65_535,
            vec![256 * k, 256 * k, 128 * k, 64 * k, 64 * k],
            vec![64 * k],
        ),
        (65_536, vec![256 * k, 256 * k, 256 * k], vec![64 * k]),
        (65_537, vec![256 * k, 256 * k, 256 * k, 16], vec![64 * k, 8]),
    ] {
        let s = shape(c);
        assert_eq!(
            s.b2l_rounds(),
            rounds.as_slice(),
            "{c} compressions: rounds"
        );
        assert_eq!(s.b2l_heads(), heads.as_slice(), "{c} compressions: heads");
        assert!(
            s.b2l_rounds().iter().sum::<usize>() >= 12 * c,
            "{c}: every round row has a padded row"
        );
        assert!(
            s.rounds.is_empty() && s.heads.is_empty(),
            "{c}: no B3L family"
        );
        assert!(
            !s.is_empty() && s.has_spread(),
            "{c}: a B2-only shape is a shape"
        );
    }
    assert!(shape(0).is_empty(), "no compression, no lean table");
}
