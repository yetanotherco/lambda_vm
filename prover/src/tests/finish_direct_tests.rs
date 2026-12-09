//! The finish's BITWISE table written straight into its packed form
//! (`LAMBDA_VM_FINISH_BITWISE_DIRECT=1`) against
//! today's: built at 8 bytes a cell, then packed. The packed bytes and widths
//! must be the same, so the proof is.

use stark::trace::TraceTable;

use crate::tables::bitwise::{
    self, BitwiseHistogram, BitwiseOperation, BitwiseOperationType, NUM_ROWS,
};
use crate::tables::gpack::{TraceForm, thread_counts};
use crate::tables::types::{GoldilocksExtension, GoldilocksField};

type Trace = TraceTable<GoldilocksField, GoldilocksExtension>;

fn next(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

/// Traces this thread wrote packed (as they were, narrowed, or again) since
/// `before`: the direct path, not built wide then packed.
fn written_since(before: [usize; 4]) -> usize {
    let now = thread_counts();
    (0..3).map(|i| now[i] - before[i]).sum()
}

/// `trace`'s packed widths and bytes.
fn packed_parts(trace: &Trace, what: &str) -> (Vec<u8>, Vec<u8>) {
    let narrow = trace
        .narrow_main()
        .unwrap_or_else(|| panic!("{what}: not held packed"));
    (narrow.widths().to_vec(), narrow.data().to_vec())
}

/// Today's: the 64-bit table, then packed.
fn packed(mut trace: Trace, what: &str) -> (Vec<u8>, Vec<u8>) {
    assert!(trace.pack_main_narrow(), "{what}: today's table packs");
    packed_parts(&trace, what)
}

/// ★ BITWISE in one pass, its multiplicities written with its precomputed
/// columns straight into the packed form, is today's two passes then packed,
/// byte for byte: an empty histogram, and one with every lookup type counted,
/// counts past two bytes among them; the first trace and the next.
#[test]
fn bitwise_in_one_packed_pass_is_todays_packed_bitwise() {
    if cfg!(feature = "debug-checks") {
        return;
    }
    let mut counted = BitwiseHistogram::new();
    let mut seed = 0xB17_u64;
    for (t, &kind) in BitwiseOperationType::ALL.iter().enumerate() {
        for _ in 0..20_000 {
            let op = BitwiseOperation {
                lookup_type: kind,
                x: next(&mut seed) as u8,
                y: next(&mut seed) as u8,
                z: (next(&mut seed) % 16) as u8,
            };
            counted.bump_n(op, 1 + next(&mut seed) % 3);
        }
        // A count past two bytes, at a row of its own.
        let op = BitwiseOperation {
            lookup_type: kind,
            x: t as u8,
            y: 0,
            z: 0,
        };
        counted.bump_n(op, 70_000 + t as u64);
    }
    for (name, histogram) in [("empty", BitwiseHistogram::new()), ("counted", counted)] {
        let mut wide = bitwise::generate_bitwise_trace();
        histogram.fill_multiplicities(&mut wide);
        let today = packed(wide, name);
        for pass in 0..2 {
            let before = thread_counts();
            let direct = histogram.trace_as(TraceForm::Narrow);
            assert_eq!(packed_parts(&direct, name), today, "{name}, pass {pass}");
            // Seeded widths: even the first trace is written packed.
            assert_eq!(
                written_since(before),
                1,
                "{name}, pass {pass}: written packed"
            );
        }
    }
    assert_eq!(NUM_ROWS, 1 << 20);
}

/// ★ BITWISE written packed by row ranges at once
/// (`LAMBDA_VM_FINISH_EARLY=bitwise-tail`) is today's two passes then
/// packed, byte for byte: an empty histogram and a counted one (counts past
/// two bytes among them), cut into one range, into the finish's ranges, and
/// into uneven ones; and its histogram added in chunks is the one added in
/// turn.
#[test]
fn bitwise_by_row_ranges_is_todays_packed_bitwise() {
    if cfg!(feature = "debug-checks") {
        return;
    }
    let mut counted = BitwiseHistogram::new();
    let mut other = BitwiseHistogram::new();
    let mut seed = 0x7A11_u64;
    for (t, &kind) in BitwiseOperationType::ALL.iter().enumerate() {
        for i in 0..20_000 {
            let op = BitwiseOperation {
                lookup_type: kind,
                x: next(&mut seed) as u8,
                y: next(&mut seed) as u8,
                z: (next(&mut seed) % 16) as u8,
            };
            let into = if i % 2 == 0 { &mut counted } else { &mut other };
            into.bump_n(op, 1 + next(&mut seed) % 3);
        }
        let op = BitwiseOperation {
            lookup_type: kind,
            x: t as u8,
            y: 1,
            z: 15,
        };
        counted.bump_n(op, 70_000 + t as u64);
        other.bump_n(op, 1);
    }
    // Added in chunks: the sums added in turn.
    let mut in_turn = BitwiseHistogram::new();
    in_turn.merge(&counted);
    in_turn.merge(&other);
    let mut in_chunks = BitwiseHistogram::new();
    in_chunks.merge_in_chunks(&counted);
    in_chunks.merge_in_chunks(&other);
    assert!(in_chunks == in_turn, "added in chunks");
    let finish = crate::tables::gpack::row_bounds_at(
        NUM_ROWS,
        1 << 16,
        crate::tables::gpack::SPLIT_MAX_PARTS,
    );
    assert!(finish.len() > 2, "the finish's ranges: {finish:?}");
    for (name, histogram) in [("empty", BitwiseHistogram::new()), ("counted", in_turn)] {
        let mut wide = bitwise::generate_bitwise_trace();
        histogram.fill_multiplicities(&mut wide);
        let today = packed(wide, name);
        for bounds in [
            vec![0, NUM_ROWS],
            finish.clone(),
            vec![0, 1, 3, 65_537, NUM_ROWS - 1, NUM_ROWS],
        ] {
            let by_rows = histogram.trace_as_rows(TraceForm::Narrow, &bounds);
            assert_eq!(
                packed_parts(&by_rows, name),
                today,
                "{name}, ranges {bounds:?}"
            );
        }
    }
}
