//! BLAKE2B_ROUND (`tables::blake2b_round`) on rows it fills itself, read as a
//! verifier reads them on the word format's bench (`tables::word_memory_tests`):
//! a stand-in call row (every column the verifier's) sends each call's start
//! and receives its end on the chain. The rows are the executor's rounds, the
//! constraints vanish on them and on the zero row, the lookups are answered,
//! and the chain balances, across the SIGMA wrap and across a table cut.

use stark::lookup::{BusInteraction, BusValue, Multiplicity};

use super::blake2b_round::*;
use super::types::{BusId, FE};
use super::word_memory_tests::{Bench, Piece, Table, constraint_values, table, verdict};
use executor::blake2::{Block, rounds_from};

pub(crate) struct Rng(pub(crate) u64);

impl Rng {
    pub(crate) fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    pub(crate) fn words<const N: usize>(&mut self) -> [u64; N] {
        std::array::from_fn(|_| self.next())
    }
}

/// EIP-152's "abc" block (vectors 4 to 7) with these rounds and flag.
pub(crate) fn abc(rounds: u32, f: bool) -> Block {
    let mut h = executor::blake2::IV;
    h[0] ^= 0x0101_0040;
    let mut m = [0u64; 16];
    m[0] = 0x636261;
    Block {
        h,
        m,
        t: [3, 0],
        rounds,
        f: u32::from(f),
    }
}

/// A random block, and one of all ones (every carry at its largest).
pub(crate) fn edge_blocks(rng: &mut Rng, rounds: u32) -> Vec<Block> {
    let ones = Block {
        h: [u64::MAX; 8],
        m: [u64::MAX; 16],
        t: [u64::MAX; 2],
        rounds,
        f: 1,
    };
    let random = Block {
        h: rng.words(),
        m: rng.words(),
        t: rng.words(),
        rounds,
        f: 0,
    };
    vec![ones, random]
}

/// The whole call as one span at timestamp `t`.
pub(crate) fn span_of(t: u64, block: &Block) -> Span {
    Span {
        t,
        first: 0,
        count: u64::from(block.rounds),
        v: block.v0(),
        m: block.m,
    }
}

/// The chain tuple `(T, I, I mod 10, v, m)` as field values.
pub(crate) fn chain_tuple(t: u64, index: u64, v: &[u64; 16], m: &[u64; 16]) -> Vec<u64> {
    let mut out = vec![t, index, index % 10];
    for w in v.iter().chain(m) {
        out.extend([w & 0xffff_ffff, w >> 32]);
    }
    out
}

pub(crate) const CHAIN_LEN: usize = 67;

/// A stand-in call table whose every column is the verifier's: one row a
/// call `(t, block)`, sending the start and receiving the end.
pub(crate) fn call_truth(calls: &[(u64, Block)]) -> Piece {
    let width = 2 * CHAIN_LEN + 1;
    let trace = table(calls.len(), width, |tbl, r| {
        let (t, block) = &calls[r];
        let rounds = u64::from(block.rounds);
        let start = chain_tuple(*t, 0, &block.v0(), &block.m);
        let end = chain_tuple(
            *t,
            rounds,
            &rounds_from(block.v0(), &block.m, 0, rounds),
            &block.m,
        );
        for (c, v) in start.into_iter().chain(end).enumerate() {
            tbl.main_table.set(r, c, FE::from(v));
        }
        tbl.main_table.set(r, width - 1, FE::from(1u64));
    });
    let cols = |from: usize| -> Vec<BusValue> {
        (from..from + CHAIN_LEN)
            .map(|c| BusValue::Packed {
                start_column: c,
                packing: stark::lookup::Packing::Direct,
            })
            .collect()
    };
    let interactions = vec![
        BusInteraction::sender(
            BusId::Blake2bChain,
            Multiplicity::Column(width - 1),
            cols(0),
        ),
        BusInteraction::receiver(
            BusId::Blake2bChain,
            Multiplicity::Column(width - 1),
            cols(CHAIN_LEN),
        ),
    ];
    truth("CALLS", interactions, trace)
}

/// A table whose every column is the verifier's.
pub(crate) fn truth(name: &str, interactions: Vec<BusInteraction>, trace: Table) -> Piece {
    let preprocessed = (0..trace.main_table.width)
        .map(|c| {
            (0..trace.num_rows())
                .map(|r| *trace.get_main(r, c))
                .collect()
        })
        .collect();
    Piece {
        name: name.into(),
        interactions,
        trace,
        preprocessed,
        constraints: None,
    }
}

pub(crate) fn round_eval(row: &[FE]) -> Vec<FE> {
    constraint_values(&Constraints, row)
}

/// A BLAKE2B_ROUND piece of `spans`.
pub(crate) fn round_piece(name: &str, spans: &[Span]) -> Piece {
    Piece {
        name: name.into(),
        interactions: bus_interactions(),
        trace: generate(spans),
        preprocessed: Vec::new(),
        constraints: Some(round_eval),
    }
}

/// The state before round `k` as the row holds it.
fn row_state(t: &Table, r: usize) -> [u64; 16] {
    let get = |c: usize| t.get_main(r, c).canonical_u64();
    let bytes = |c: usize| (0..8).fold(0u64, |acc, k| acc | get(c + k) << (8 * k));
    std::array::from_fn(|lane| match lane {
        0..4 => get(VA + 2 * lane) | get(VA + 2 * lane + 1) << 32,
        4..8 => bytes(VB + 8 * (lane - 4)),
        8..12 => get(VC + 2 * (lane - 8)) | get(VC + 2 * (lane - 8) + 1) << 32,
        _ => bytes(VD + 8 * (lane - 12)),
    })
}

/// ★ Every row holds the executor's state before its round, its index and
/// its SIGMA row; the fill returns the state after the last round. The fill
/// rate is printed.
#[test]
fn b2r_rows_are_the_executors_rounds() {
    let mut rng = Rng(7);
    let mut blocks = vec![abc(12, true), abc(21, false)];
    blocks.extend(edge_blocks(&mut rng, 25));
    for block in &blocks {
        let trace = generate(&[span_of(9, block)]);
        for k in 0..block.rounds as usize {
            let want = rounds_from(block.v0(), &block.m, 0, k as u64);
            assert_eq!(row_state(&trace, k), want, "round {k}");
            assert_eq!(trace.get_main(k, I).canonical_u64(), k as u64);
            for j in 0..10 {
                assert_eq!(
                    trace.get_main(k, E_ + j).canonical_u64(),
                    u64::from(j == k % 10),
                    "round {k}, E{j}"
                );
            }
        }
        let mut row = vec![0u64; WIDTH];
        let mut v = block.v0();
        for k in 0..u64::from(block.rounds) {
            v = fill_row(&mut row, 9, k, &v, &block.m);
            row.fill(0);
        }
        assert_eq!(v, rounds_from(block.v0(), &block.m, 0, block.rounds.into()));
    }
    // The fill rate, one thread, rows into a 64-bit table.
    let block = abc(1 << 14, true);
    let start = std::time::Instant::now();
    let trace = generate(&[span_of(9, &block)]);
    let secs = start.elapsed().as_secs_f64();
    assert_eq!(trace.num_rows(), 1 << 14);
    eprintln!(
        "BLAKE2B_ROUND fill: {} rows in {secs:.3} s, {:.0} rows a second on one thread",
        1 << 14,
        f64::from(1u32 << 14) / secs
    );
}

/// ★ The constraints vanish on every round row and on the zero row; 132 of
/// them, measured degree at most 3 (one of them 3), declared 3.
#[test]
fn b2r_constraints_vanish_on_rounds_and_padding() {
    use stark::constraints::builder::{CaptureBuilder, ConstraintSet};
    let mut rng = Rng(11);
    let mut blocks = vec![abc(12, true), abc(1, false)];
    blocks.extend(edge_blocks(&mut rng, 23));
    for block in &blocks {
        // 23 rounds pad to 32 rows: the last nine are zero rows.
        let trace = generate(&[span_of(4, block)]);
        for r in 0..trace.num_rows() {
            let row: Vec<FE> = (0..WIDTH).map(|c| *trace.get_main(r, c)).collect();
            let values = round_eval(&row);
            assert_eq!(values.len(), NUM_CONSTRAINTS);
            let broken: Vec<usize> = (0..values.len())
                .filter(|&k| values[k] != FE::zero())
                .collect();
            assert!(broken.is_empty(), "row {r}: constraints {broken:?}");
        }
    }
    assert_eq!(Constraints.max_degree(), 3);
    assert_eq!(Constraints.meta().len(), NUM_CONSTRAINTS);
    let mut cb =
        CaptureBuilder::<super::types::GoldilocksField, super::types::GoldilocksExtension>::new();
    Constraints.eval(&mut cb);
    let (_, degrees) = cb.finish(NUM_CONSTRAINTS);
    assert_eq!(degrees.len(), NUM_CONSTRAINTS);
    assert_eq!(degrees.iter().map(|&(_, d)| d).max(), Some(3));
}

/// ★ 266 interactions: 256 XOR lookups, 8 byte pairs, the chain received and
/// sent, each tuple of the chain 67 values, every one at multiplicity MU.
#[test]
fn b2r_interactions_are_pinned() {
    let v = bus_interactions();
    assert_eq!(v.len(), NUM_INTERACTIONS);
    let count = |bus: BusId| v.iter().filter(|b| b.bus_id == u64::from(bus)).count();
    assert_eq!(count(BusId::ByteAlu), 256);
    assert_eq!(count(BusId::AreBytes), 8);
    assert_eq!(count(BusId::Blake2bChain), 2);
    for bi in &v {
        assert!(matches!(bi.multiplicity, Multiplicity::Column(MU)));
        if bi.bus_id == u64::from(BusId::Blake2bChain) {
            assert_eq!(bi.values.len(), CHAIN_LEN);
        }
    }
}

/// ★ The chain balances against the calls' start and end tuples, every
/// lookup answered: one call across the SIGMA wrap, three calls at their
/// own timestamps, and one call cut across two tables.
#[test]
fn b2r_the_chain_balances_against_the_calls() {
    let mut rng = Rng(3);
    let calls: Vec<(u64, Block)> = vec![
        (8, abc(21, true)),
        (16, abc(12, false)),
        (24, edge_blocks(&mut rng, 10)[0]),
        (32, edge_blocks(&mut rng, 3)[1]),
    ];
    let spans: Vec<Span> = calls.iter().map(|(t, b)| span_of(*t, b)).collect();
    let bench = Bench {
        pieces: vec![round_piece("BLAKE2B_ROUND[0]", &spans), call_truth(&calls)],
    };
    let v = verdict(&bench);
    assert!(v.accepted(), "{v:?}");

    // The first call's 21 rounds cut at 13: two tables.
    let (t, block) = calls[0];
    let v13 = rounds_from(block.v0(), &block.m, 0, 13);
    let first = Span {
        count: 13,
        ..span_of(t, &block)
    };
    let second = Span {
        t,
        first: 13,
        count: 8,
        v: v13,
        m: block.m,
    };
    let bench = Bench {
        pieces: vec![
            round_piece("BLAKE2B_ROUND[0]", &[first]),
            round_piece("BLAKE2B_ROUND[1]", &[second]),
            call_truth(&calls[..1]),
        ],
    };
    let v = verdict(&bench);
    assert!(v.accepted(), "{v:?}");
}

/// ★ The lookups the row sends are the ones `round_lookups` counts: the
/// BITWISE multiplicities the finish computes without the trace.
#[test]
fn b2r_round_lookups_are_the_rows() {
    use std::collections::BTreeMap;
    let mut rng = Rng(17);
    for block in edge_blocks(&mut rng, 12).into_iter().chain([abc(12, true)]) {
        let trace = generate(&[span_of(5, &block)]);
        let interactions = bus_interactions();
        let mut v = block.v0();
        for k in 0..u64::from(block.rounds) {
            let mut counted: BTreeMap<(bool, u8, u8), u64> = BTreeMap::new();
            v = round_lookups(&v, k, &block.m, |xor, x, y| {
                *counted.entry((xor, x, y)).or_default() += 1;
            });
            let mut sent: BTreeMap<(bool, u8, u8), u64> = BTreeMap::new();
            let g = |c: usize| *trace.get_main(k as usize, c);
            for bi in &interactions {
                let tuple: Vec<u64> = bi
                    .values
                    .iter()
                    .flat_map(|x| x.combine_from(g))
                    .map(|x: FE| x.canonical_u64())
                    .collect();
                if bi.bus_id == u64::from(BusId::ByteAlu) {
                    assert_eq!(tuple[3], tuple[1] ^ tuple[2]);
                    *sent
                        .entry((true, tuple[1] as u8, tuple[2] as u8))
                        .or_default() += 1;
                } else if bi.bus_id == u64::from(BusId::AreBytes) {
                    assert!(tuple[0] < 256 && tuple[1] < 256, "{tuple:?}");
                    *sent
                        .entry((false, tuple[0] as u8, tuple[1] as u8))
                        .or_default() += 1;
                }
            }
            assert_eq!(counted, sent, "round {k}");
            assert_eq!(counted.values().sum::<u64>(), 264);
        }
    }
}
