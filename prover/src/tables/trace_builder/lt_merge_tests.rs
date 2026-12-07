//! ★ LT's rows of the memory accesses' timestamp comparisons by merging equal
//! neighbours ([`StreamSkip::lt_merge`]): what the rows are, that one row
//! builder feeds the tables and every count of their per-row lookup
//! `ARE_BYTES[μ, 0]`, and what changes in a build with it.
//!
//! - A merged list of rows holds each op's count in rows of μ in 1..=MU_MAX,
//!   satisfies LT's constraints, and puts on the ALU, MSB16 and IS_HALF buses
//!   what the map's rows put there; only the μ bound's lookups differ.
//! - A chunk's rows ([`lt_chunk_rows`]) merge only the memory parts, the map
//!   takes the rest; without merged parts they are the map's rows exactly.
//!   Counted on the pool or by collectors, the per-row lookups are those of
//!   the tables laid out from the rows, chunk by chunk, a chunk boundary
//!   inside a run included.

use std::collections::HashMap;

use super::*;
use crate::tables::types::{MU_MAX, merge_rows_into};

fn merged(ops: &[LtOperation]) -> Vec<(LtOperation, u64)> {
    let mut rows = Vec::new();
    merge_rows_into(&mut rows, ops.iter());
    rows
}

/// Each op's μ summed over `rows`.
fn totals(rows: &[(LtOperation, u64)]) -> HashMap<LtOperation, u64> {
    let mut out = HashMap::new();
    for (op, mu) in rows {
        *out.entry(op.clone()).or_insert(0) += mu;
    }
    out
}

/// Each op's count in `ops`.
fn counts(ops: &[LtOperation]) -> HashMap<LtOperation, u64> {
    let mut out = HashMap::new();
    for op in ops {
        *out.entry(op.clone()).or_insert(0) += 1;
    }
    out
}

fn assert_rows_hold(rows: &[(LtOperation, u64)], ops: &[LtOperation], what: &str) {
    for (op, mu) in rows {
        assert!(
            (1..=MU_MAX).contains(mu),
            "{what}: {op:?} has μ {mu}, outside 1..={MU_MAX}"
        );
    }
    assert_eq!(totals(rows), counts(ops), "{what}: each op's count");
}

/// A memory-like list: runs of one comparison (a load's bytes, an ECALL's
/// dwords), runs past `MU_MAX`, comparisons that come back after others, and
/// distinct ones; `n` ops from `seed`.
fn memory_like(n: usize, seed: u64) -> Vec<LtOperation> {
    let mut x = seed | 1;
    let mut step = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    let runs = [1usize, 1, 1, 2, 4, 8, 254, 255, 256, 600];
    let mut out = Vec::with_capacity(n);
    let mut recent: Vec<LtOperation> = Vec::new();
    let mut ts = 1_000u64;
    while out.len() < n {
        let r = step();
        let op = if r % 7 == 0 && !recent.is_empty() {
            // One that came before, coming back.
            recent[(r as usize / 7) % recent.len()].clone()
        } else {
            ts += 4;
            LtOperation::new(ts - 4 * (1 + r % 50), ts, false)
        };
        let times = runs[(r >> 8) as usize % runs.len()];
        for _ in 0..times.min(n - out.len()) {
            out.push(op.clone());
        }
        recent.push(op);
        if recent.len() > 16 {
            recent.remove(0);
        }
    }
    out
}

/// The CPU's kind: a few values repeated all over the list.
fn cpu_like(n: usize) -> Vec<LtOperation> {
    (0..n as u64)
        .map(|k| {
            let v = (k * 0x9e37_79b9) % 97;
            LtOperation::new_with_invert(v, v ^ 0x55, v % 3 == 0, v % 5 == 0)
        })
        .collect()
}

/// ★ Merged rows: a run of one op is rows of `MU_MAX` and the rest, an op
/// that comes back starts a row, every μ is in 1..=MU_MAX and each op's count
/// is kept; the list handed over a slice at a time merges as one.
#[test]
fn merged_rows_keep_each_ops_count_within_a_byte() {
    let a = LtOperation::new(3, 9, false);
    let b = LtOperation::new(4, 9, false);
    let run = |op: &LtOperation, n: usize| std::iter::repeat_n(op.clone(), n);
    let mus = |rows: &[(LtOperation, u64)]| rows.iter().map(|(_, mu)| *mu).collect::<Vec<_>>();

    assert!(merged(&[]).is_empty());
    assert_eq!(mus(&merged(&run(&a, 255).collect::<Vec<_>>())), vec![255]);
    assert_eq!(
        mus(&merged(&run(&a, 256).collect::<Vec<_>>())),
        vec![255, 1]
    );
    assert_eq!(
        mus(&merged(&run(&a, 600).collect::<Vec<_>>())),
        vec![255, 255, 90]
    );
    // A tuple that returns after another: a row of its own each time.
    let back: Vec<LtOperation> = run(&a, 2).chain(run(&b, 1)).chain(run(&a, 3)).collect();
    let rows = merged(&back);
    assert_eq!(rows, vec![(a.clone(), 2), (b.clone(), 1), (a.clone(), 3)]);
    assert_eq!(dedup_rows(&back).len(), 2, "the map's two rows");

    for seed in [1u64, 7, 99] {
        let ops = memory_like(50_000, seed);
        let rows = merged(&ops);
        assert_rows_hold(&rows, &ops, &format!("seed {seed}"));
        assert!(rows.len() >= dedup_rows(&ops).len());
        for slice in [1usize, 7, 4096] {
            let mut pieces = Vec::new();
            for part in ops.chunks(slice) {
                merge_rows_into(&mut pieces, part.iter());
            }
            assert_eq!(pieces, rows, "seed {seed}, slices of {slice}");
        }
    }
}

/// An LT list as the finish keeps it ([`LtLists`]' parts): the walk's ops in
/// two blocks, then the four memory parts (two compact), then HINT's.
struct Lists {
    walk: [Vec<LtOperation>; 2],
    memw: CompactLt,
    from_memw: Vec<LtOperation>,
    memw_a: CompactLt,
    from_memw_a: Vec<LtOperation>,
    hints: Vec<LtOperation>,
}

impl Lists {
    fn new(n: usize) -> Self {
        let mut memw = CompactLt::with_block_bytes(64);
        memw.extend(&memory_like(n, 5));
        let mut memw_a = CompactLt::default();
        memw_a.extend(&memory_like(n / 2, 9));
        Self {
            walk: [cpu_like(n / 3), cpu_like(n / 5)],
            memw,
            from_memw: memory_like(n / 7, 13),
            memw_a,
            from_memw_a: memory_like(n / 9, 17),
            hints: cpu_like(30),
        }
    }

    fn segments(&self) -> Segmented<'_, LtOperation> {
        Segmented {
            parts: vec![
                Part::Ops(&self.walk[0]),
                Part::Ops(&self.walk[1]),
                Part::Compact(&self.memw),
                Part::Ops(&self.from_memw),
                Part::Compact(&self.memw_a),
                Part::Ops(&self.from_memw_a),
                Part::Ops(&self.hints),
            ],
        }
    }
}

const MERGED: std::ops::Range<usize> = 2..6;

/// ★ A chunk's rows ([`lt_chunk_rows`]): without merged parts the map's rows
/// of the range, word for word; with them the map's rows of the walk's and
/// HINT's ops, then the memory parts' ops merged in list order, each op's
/// count kept and every μ in 1..=MU_MAX, the same rows each time. The chunk
/// sizes put chunk boundaries inside runs and across every part.
#[test]
fn a_chunks_rows_merge_only_the_memory_parts() {
    let lists = Lists::new(30_000);
    let list = lists.segments();
    let some = Some(MERGED);
    let mut split_run = false;
    for rows in [64usize, 1_000, 4_096, 1 << 15] {
        for (start, end) in list_chunks(list.len(), rows) {
            let what = format!("{start}..{end} at {rows}");
            let range = list.range(start, end);
            assert_eq!(
                lt_chunk_rows(&list, &None, start, end),
                dedup_rows(&range),
                "{what}: no merged parts"
            );
            let got = lt_chunk_rows(&list, &some, start, end);
            assert_rows_hold(&got, &range, &what);
            assert_eq!(
                got,
                lt_chunk_rows(&list, &some, start, end),
                "{what}: again"
            );
            // The map's part and the merged part, as the rule says.
            let (mut mapped, mut memory) = (Vec::new(), Vec::new());
            list.for_each_part_slice(start, end, 7, &mut |part, ops| {
                if MERGED.contains(&part) {
                    memory.extend_from_slice(ops)
                } else {
                    mapped.extend_from_slice(ops)
                }
            });
            let mut want = dedup_rows(&mapped);
            want.extend(merged(&memory));
            assert_eq!(got, want, "{what}: map, then merged");
            split_run |= end < list.len() && range.last() == list.range(end, end + 1).first();
        }
    }
    assert!(split_run, "no chunk boundary fell inside a run");
}
