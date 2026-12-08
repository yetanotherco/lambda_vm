//! The sparse round against the executor, its lookups against their dictionaries, and one
//! malicious witness per rule (refused by the group's local sum or by a state bus).

use std::collections::HashMap;

use executor::vm::instruction::execution::keccak_f1600;

use super::*;
use crate::tables::keccak_rnd::{self, KeccakRndForm};

type Rows = Vec<Vec<u64>>;

fn op(input: [u64; 25], k: u64) -> KeccakRoundOperation {
    KeccakRoundOperation {
        timestamp: 1000 + 8 * k,
        input,
        output: [0; 25],
    }
}

/// Distinct, scrambled states.
fn scrambled(n: usize) -> Vec<KeccakRoundOperation> {
    (0..n as u64)
        .map(|k| {
            let input = std::array::from_fn(|i| {
                (k + 1)
                    .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    .rotate_left(i as u32 * 7)
                    ^ (i as u64).wrapping_mul(0xd1b5_4a32_d192_ed03)
            });
            op(input, k)
        })
        .collect()
}

fn rows_of(trace: &TraceTable<GoldilocksField, GoldilocksExtension>) -> Rows {
    let t = &trace.main_table;
    (0..t.height)
        .map(|r| t.get_row(r).iter().map(|v| v.canonical_u64()).collect())
        .collect()
}

fn round_rows(ops: &[KeccakRoundOperation], rows: usize) -> Rows {
    rows_of(&generate_rows_as(ops, 0, rows, TraceForm::Wide))
}

fn adapt_rows_of(ops: &[KeccakRoundOperation]) -> Rows {
    rows_of(&generate_adapt_trace(ops, adapt_rows(ops.len())))
}

fn decode(s: u64) -> u8 {
    dense(s).unwrap_or_else(|| panic!("{s:#o} is not clean"))
}

/// The lane `(x, y)` a row's 200-column block from `at(x, y, 0)` holds.
fn lane_at(row: &[u64], at: impl Fn(usize, usize, usize) -> usize, x: usize, y: usize) -> u64 {
    (0..8).fold(0, |acc, z| {
        acc | (u64::from(decode(row[at(x, y, z)])) << (8 * z))
    })
}

fn out_col(x: usize, y: usize, z: usize) -> usize {
    if x == 0 && y == 0 {
        cols::IOTA + z
    } else {
        cols::chi(x, y, z)
    }
}

/// Every round row's input is the byte table's, and the last row's output is the executor's.
fn check_against_executor(input: [u64; 25]) {
    let ops = [op(input, 0)];
    let sparse_rows = round_rows(&ops, 32);
    let bytes = keccak_rnd::generate_keccak_rnd_rows(&ops, 0, 32);
    for (round, row) in sparse_rows.iter().take(24).enumerate() {
        for x in 0..5 {
            for y in 0..5 {
                for z in 0..8 {
                    let want = bytes
                        .main_table
                        .get(round, keccak_rnd::cols::start(x, y, z))
                        .canonical_u64();
                    assert_eq!(
                        u64::from(decode(row[cols::start(x, y, z)])),
                        want,
                        "round {round} lane ({x}, {y}) byte {z}"
                    );
                }
            }
        }
    }
    let mut want = input;
    keccak_f1600(&mut want);
    for x in 0..5 {
        for y in 0..5 {
            assert_eq!(lane_at(&sparse_rows[23], out_col, x, y), want[x + 5 * y]);
        }
    }
}

#[test]
fn sparse_encoding_round_trips_and_the_chi_map_is_keccaks() {
    for b in 0..=255u8 {
        assert_eq!(dense(sparse(b)), Some(b));
    }
    assert_eq!(dense(2), None);
    assert_eq!(dense(1 << 24), None);
    for (a, b, c) in (0..8).map(|i| (i & 1, (i >> 1) & 1, (i >> 2) & 1)) {
        let d = 3 - 2 * a + b - c;
        assert_eq!(CHI_MAP[d as usize], a ^ ((1 - b) & c), "({a}, {b}, {c})");
    }
}

/// 24 rounds against the executor on zero, all ones, and one bit at each of the 1,600
/// positions (which puts a set bit through every lane's ρ offset and every π move).
#[test]
fn twenty_four_rounds_equal_the_executor() {
    check_against_executor([0; 25]);
    check_against_executor([u64::MAX; 25]);
    for bit in 0..1600 {
        let mut input = [0u64; 25];
        input[bit / 64] = 1 << (bit % 64);
        check_against_executor(input);
    }
    for o in scrambled(4) {
        check_against_executor(o.input);
    }
}

/// The state chain closes row to row and through the adapter.
#[test]
fn the_state_chain_closes_through_the_adapter() {
    let ops = scrambled(2);
    let rows = round_rows(&ops, 64);
    let adapt = adapt_rows_of(&ops);
    for (k, o) in ops.iter().enumerate() {
        let first = 24 * k;
        for r in first..first + 23 {
            for x in 0..5 {
                for y in 0..5 {
                    assert_eq!(
                        lane_at(&rows[r], out_col, x, y),
                        lane_at(&rows[r + 1], cols::start, x, y)
                    );
                }
            }
        }
        let a = &adapt[k];
        for i in 0..200 {
            assert_eq!(
                a[adapt_cols::SPARSE_IN + i],
                rows[first][cols::START + i],
                "byte {i} in"
            );
            assert_eq!(
                sparse(a[adapt_cols::BYTE_IN + i] as u8),
                a[adapt_cols::SPARSE_IN + i]
            );
        }
        let mut want = o.input;
        keccak_f1600(&mut want);
        for x in 0..5 {
            for y in 0..5 {
                assert_eq!(
                    lane_at(&rows[first + 23], out_col, x, y),
                    lane_at(
                        a,
                        |x, y, z| adapt_cols::at(adapt_cols::SPARSE_OUT, x, y, z),
                        x,
                        y
                    )
                );
                let byte_out = (0..8).fold(0u64, |acc, z| {
                    acc | (a[adapt_cols::at(adapt_cols::BYTE_OUT, x, y, z)] << (8 * z))
                });
                assert_eq!(byte_out, want[x + 5 * y]);
            }
        }
    }
}

// =========================================================================
// A model of the group's local sum and of the global state buses
// =========================================================================

fn fe(v: u64) -> FE {
    FE::from(v)
}

/// Fixed challenges; a witness below is chosen without them.
const ALPHA: u64 = 0x5bd1_e995_7f4a_7c15;
const GAMMA: u64 = 0x2545_f491_4f6c_dd1d;

fn fingerprint(bus: u64, tuple: &[FE]) -> FE {
    let alpha = fe(ALPHA);
    let mut power = alpha;
    let mut acc = fe(bus);
    for v in tuple {
        acc += *v * power;
        power *= alpha;
    }
    acc
}

/// `Σ m / (γ − fp)` over `interactions` (senders plus, receivers minus) on `buses`, evaluated on
/// `rows` rows read by `get`.
fn local_sum(
    interactions: &[BusInteraction],
    buses: &[u64],
    rows: impl Iterator<Item = usize>,
    get: impl Fn(usize, usize) -> u64,
) -> FE {
    let picked: Vec<&BusInteraction> = interactions
        .iter()
        .filter(|i| buses.contains(&i.bus_id))
        .collect();
    let mut sum = FE::zero();
    for r in rows {
        let column = |c: usize| fe(get(r, c));
        for i in &picked {
            let m = i.multiplicity.evaluate_with(column);
            if m == FE::zero() {
                continue;
            }
            let tuple: Vec<FE> = i
                .values
                .iter()
                .flat_map(|v| v.combine_from(column))
                .collect();
            let term = m * (fe(GAMMA) - fingerprint(i.bus_id, &tuple)).inv().unwrap();
            if i.is_sender {
                sum += term;
            } else {
                sum = sum - term;
            }
        }
    }
    sum
}

/// The group's local sum: the round rows' and adapter rows' sends against LOCAL_SPARSE over
/// `counts`. Zero iff (with overwhelming probability) every send is a dictionary row counted.
fn group_sum(round: &Rows, adapt: &Rows, counts: &SparseCounts) -> FE {
    let mut sum = local_sum(
        &round_bus_interactions(),
        &SPARSE_LOCAL_BUSES,
        0..round.len(),
        |r, c| round[r][c],
    );
    sum += local_sum(
        &adapt_bus_interactions(),
        &SPARSE_LOCAL_BUSES,
        0..adapt.len(),
        |r, c| adapt[r][c],
    );
    let count_cols = counts.columns();
    let nonzero = (0..DICT_ROWS).filter(|&r| {
        count_cols
            .iter()
            .any(|col| col.get(r).is_some_and(|&m| m != 0))
    });
    let get = |r: usize, c: usize| {
        if c < dict_cols::NUM_PRECOMPUTED {
            dict_row(r)[c]
        } else {
            count_cols[c - dict_cols::NUM_PRECOMPUTED]
                .get(r)
                .map_or(0, |&m| u64::from(m))
        }
    };
    sum + local_sum(&dict_bus_interactions(), &SPARSE_LOCAL_BUSES, nonzero, get)
}

/// The honest counts of `round` and `adapt`, through the reference count.
fn reference_counts(round: &Rows, adapt: &Rows) -> SparseCounts {
    let mut counts = SparseCounts::default();
    count_from_columns(
        &round_bus_interactions(),
        round.len(),
        |r, c| round[r][c],
        &mut counts,
    )
    .unwrap();
    count_from_columns(
        &adapt_bus_interactions(),
        adapt.len(),
        |r, c| adapt[r][c],
        &mut counts,
    )
    .unwrap();
    counts
}

/// The signed multiset of tuples on `bus` (senders plus, receivers minus), weighted by μ.
fn bus_multiset(tables: &[(&Rows, Vec<BusInteraction>)], bus: BusId) -> HashMap<Vec<u64>, i64> {
    let mut set: HashMap<Vec<u64>, i64> = HashMap::new();
    for (rows, interactions) in tables {
        for row in rows.iter() {
            let column = |c: usize| fe(row[c]);
            for i in interactions.iter().filter(|i| i.bus_id == bus as u64) {
                let m = i.multiplicity.evaluate_with(column).canonical_u64() as i64;
                if m == 0 {
                    continue;
                }
                let tuple = i
                    .values
                    .iter()
                    .flat_map(|v| v.combine_from(column))
                    .map(|v| v.canonical_u64())
                    .collect();
                *set.entry(tuple).or_default() += if i.is_sender { m } else { -m };
            }
        }
    }
    set.retain(|_, m| *m != 0);
    set
}

/// The sparse state chain over the round rows and the adapter rows: empty when it closes.
fn state_imbalance(round: &Rows, adapt: &Rows) -> HashMap<Vec<u64>, i64> {
    bus_multiset(
        &[
            (round, round_bus_interactions()),
            (adapt, adapt_bus_interactions()),
        ],
        BusId::SparseState,
    )
}

struct Honest {
    round: Rows,
    adapt: Rows,
    counts: SparseCounts,
}

fn honest(n: usize) -> Honest {
    let ops = scrambled(n);
    let round = round_rows(&ops, (24 * n).next_power_of_two());
    let adapt = adapt_rows_of(&ops);
    let counts = reference_counts(&round, &adapt);
    Honest {
        round,
        adapt,
        counts,
    }
}

/// Every send of an honest table is a dictionary row: the reference count finds all 488 a real
/// round row and 400 an adapter row; the local sum is zero; the state chain closes; and the
/// replayed counts (the prover's) are the reference counts.
#[test]
fn honest_tables_balance_and_the_replayed_counts_are_the_reference() {
    let h = honest(2);
    let sends = |c: &SparseCounts| -> u64 {
        c.columns()
            .iter()
            .flat_map(|col| col.iter())
            .map(|&m| u64::from(m))
            .sum()
    };
    assert_eq!(sends(&h.counts), 2 * (24 * 488 + 400));
    assert_eq!(group_sum(&h.round, &h.adapt, &h.counts), FE::zero());
    assert!(state_imbalance(&h.round, &h.adapt).is_empty());
    let ops = scrambled(2);
    let mut replayed = SparseCounts::default();
    replayed
        .add_round_rows(ops.iter().map(|o| &o.input), 0, 64)
        .unwrap();
    for o in &ops {
        replayed.add_adapt(&o.input).unwrap();
    }
    assert_eq!(replayed, h.counts);
}

/// Chunks that cut permutations count what the whole table counts.
#[test]
fn chunk_counts_add_up_to_the_table() {
    let ops = scrambled(3);
    let rows = round_rows(&ops, 128);
    for (skip, n) in [(0usize, 32usize), (32, 32), (40, 32), (64, 64)] {
        let mut replayed = SparseCounts::default();
        replayed
            .add_round_rows(ops.iter().map(|o| &o.input), skip, n)
            .unwrap();
        let mut reference = SparseCounts::default();
        count_from_columns(
            &round_bus_interactions(),
            n,
            |r, c| rows[skip + r][c],
            &mut reference,
        )
        .unwrap();
        assert_eq!(replayed, reference, "rows {skip}..{}", skip + n);
    }
}

/// H1: every bus's tuples have one length, and where a bus holds several shapes each receiver
/// carries its own constant tag first. Each dictionary receiver reads fixed columns only.
#[test]
fn each_bus_has_one_tuple_length_and_distinct_tags() {
    let all: Vec<BusInteraction> = round_bus_interactions()
        .into_iter()
        .chain(adapt_bus_interactions())
        .chain(dict_bus_interactions())
        .collect();
    for bus in SPARSE_LOCAL_BUSES {
        let lens: std::collections::BTreeSet<usize> = all
            .iter()
            .filter(|i| i.bus_id == bus)
            .map(|i| {
                i.values
                    .iter()
                    .map(|v| v.combine_from(|_| fe(0)).len())
                    .sum()
            })
            .collect();
        assert_eq!(lens.len(), 1, "bus {bus}: lengths {lens:?}");
    }
    let receivers = dict_bus_interactions();
    for bus in [BusId::LocalSparseParity, BusId::LocalSparseTheta] {
        let tags: Vec<u64> = receivers
            .iter()
            .filter(|i| i.bus_id == bus as u64)
            .map(|i| i.values[0].combine_from(|_| fe(1))[0].canonical_u64())
            .collect();
        let distinct: std::collections::BTreeSet<_> = tags.iter().collect();
        assert_eq!(distinct.len(), tags.len(), "{bus:?}: tags {tags:?}");
    }
    for r in &receivers {
        assert!(!r.is_sender);
        let mut read = r.columns_read();
        if let Multiplicity::Column(m) = r.multiplicity {
            read.retain(|&c| c != m);
        }
        assert!(read.iter().all(|&c| c < dict_cols::NUM_PRECOMPUTED));
    }
    assert_eq!(round_bus_interactions().len(), 491);
    assert_eq!(adapt_bus_interactions().len(), 404);
    assert_eq!(dict_bus_interactions().len(), 12);
    assert_eq!(cols::NUM_COLUMNS, 956);
    assert_eq!(adapt_cols::NUM_COLUMNS, 803);
}

/// The fixed rows: every row of each dictionary is a true tuple, unused χ codes repeat the zero
/// pair, and each key's canonical row holds that key.
#[test]
fn every_dictionary_row_is_a_true_tuple() {
    use dict_cols as c;
    for r in (0..DICT_ROWS)
        .step_by(997)
        .chain([0, DICT_ROWS - 1, 25, 31 << 15])
    {
        let v = dict_row(r);
        assert_eq!(
            chi_row_of(v[c::CHI_KEY]).map(|q| dict_row(q)[c::CHI_KEY]),
            Some(v[c::CHI_KEY])
        );
        for i in 0..8 {
            let d = (v[c::CHI_KEY] >> (3 * i)) & 7;
            assert_eq!((v[c::CHI_OUT] >> (3 * i)) & 7, CHI_MAP[d as usize]);
            let t = (v[c::TH_KEY] >> (3 * i)) & 7;
            assert!(t <= 3);
            assert_eq!((v[c::TH_U] >> (3 * i)) & 7, t & 1);
        }
        for k in 1..8 {
            assert_eq!(v[c::TH_H + k - 1], v[c::TH_U] >> (3 * (8 - k)));
        }
        assert_eq!(dense(v[c::CONV_SPARSE]), Some(v[c::CONV_BYTE] as u8));
        assert_eq!(v[c::PAR_P], v[c::PAR_KEY] & 0o1111);
    }
    assert_eq!(chi_digits(31 << 5), [0; 8]);
    let rc = rc_preprocessed_columns();
    for r in 24..32 {
        for col in &rc {
            assert_eq!(col[r], col[0], "row {r} copies row 0");
        }
    }
}

// =========================================================================
// Malicious witnesses: each one refused
// =========================================================================

/// The group's local sum under the honest counts of the tampered tables (the best a prover can
/// do: every true tuple counted). Nonzero = refused.
fn refused_locally(round: &Rows, adapt: &Rows) -> bool {
    let counts = reference_counts(round, adapt);
    group_sum(round, adapt, &counts) != FE::zero()
}

/// The columns one tuple element reads.
fn read(v: &BusValue) -> Vec<usize> {
    BusInteraction::sender(BusId::SparseState, Multiplicity::One, vec![v.clone()]).columns_read()
}

/// R1: a state a row reads holds a digit 2. Only table outputs are ever sent on the state bus
/// (χ, ι and the adapter's converted bytes), so the receive has no sender.
#[test]
fn r1_a_non_clean_input_has_no_sender() {
    let mut h = honest(1);
    let col = cols::start(2, 3, 4);
    h.round[5][col] += 1 << 6; // digit 2 → a two in place of a one, or a one added
    assert!(!state_imbalance(&h.round, &h.adapt).is_empty());
    // Structure: every value a sender puts on the state bus is a lookup's output column.
    let round = round_bus_interactions();
    let outputs: std::collections::BTreeSet<usize> = round
        .iter()
        .filter_map(|i| match i.bus_id {
            id if id == BusId::LocalSparseTheta as u64 => Some(read(&i.values[2])),
            id if id == BusId::LocalSparseChi as u64 => Some(read(&i.values[1])),
            _ => None,
        })
        .flatten()
        .collect();
    let sent = round
        .iter()
        .find(|i| i.is_sender && i.bus_id == BusId::SparseState as u64)
        .unwrap();
    for v in &sent.values[3..] {
        assert!(read(v).iter().all(|c| outputs.contains(c)));
    }
}

/// R2: the parity split's high half off by one, the low half compensating: the low key leaves
/// the dictionary's range.
#[test]
fn r2_the_parity_split_is_unique() {
    let mut h = honest(1);
    h.round[3][cols::par_h(1, 2)] += 1;
    assert!(refused_locally(&h.round, &h.adapt));
}

/// R3 / R4: one parity digit flipped; one top bit flipped.
#[test]
fn r3_r4_parity_digit_and_top_bit() {
    let mut h = honest(1);
    h.round[7][cols::par_lo(0, 0)] ^= 1 << 3;
    assert!(refused_locally(&h.round, &h.adapt));
    let mut h = honest(1);
    h.round[7][cols::par_top(4, 7)] ^= 1;
    assert!(refused_locally(&h.round, &h.adapt));
}

/// R5: one digit of θ's output flipped.
#[test]
fn r5_theta_output() {
    let mut h = honest(1);
    h.round[11][cols::theta(3, 1, 6)] ^= 1 << 9;
    assert!(refused_locally(&h.round, &h.adapt));
}

/// R6: a ρ fragment replaced by 0, and by another shift's fragment of the same θ output.
#[test]
fn r6_fragments_are_tagged() {
    // A lane and byte whose fragment is nonzero.
    let h = honest(1);
    let (x, y, z, row) = (0..24)
        .flat_map(|row| (0..25).flat_map(move |l| (0..8).map(move |z| (l % 5, l / 5, z, row))))
        .find(|&(x, y, z, row)| cols::frag(x, y, z).is_some_and(|c| h.round[row][c] != 0))
        .unwrap();
    let col = cols::frag(x, y, z).unwrap();
    let mut zero = honest(1);
    zero.round[row][col] = 0;
    assert!(refused_locally(&zero.round, &zero.adapt));
    let (_, k) = rho_parts(x, y);
    let other = if k == 7 { 6 } else { k + 1 };
    let u = h.round[row][cols::theta(x, y, z)];
    let mut swapped = honest(1);
    swapped.round[row][col] = u >> (3 * (8 - other));
    assert_ne!(swapped.round[row][col], h.round[row][col]);
    assert!(refused_locally(&swapped.round, &swapped.adapt));
}

/// R7: one χ output digit flipped.
#[test]
fn r7_chi_output() {
    let mut h = honest(1);
    h.round[13][cols::chi(2, 2, 2)] ^= 1 << 12;
    assert!(refused_locally(&h.round, &h.adapt));
}

/// R8: another round's constant, and the dense constant bytes: neither is a row of the sparse
/// constant table, whose bus no dense table shares.
#[test]
fn r8_round_constants() {
    let table: Vec<[u64; 9]> = (0..32).map(rc_row).collect();
    let mut row = table[5];
    row[1..].copy_from_slice(&table[6][1..]);
    assert!(!table.contains(&row));
    let mut dense_row = [5u64; 9];
    for (z, v) in dense_row[1..].iter_mut().enumerate() {
        *v = (KECCAK_RC[5] >> (8 * z)) & 0xff;
    }
    assert!(!table.contains(&dense_row));
    assert_ne!(BusId::KeccakRcSparse as u64, BusId::KeccakRc as u64);
    assert!(
        round_bus_interactions()
            .iter()
            .all(|i| i.bus_id != BusId::KeccakRc as u64 && i.bus_id != BusId::Keccak as u64)
    );
}

/// R9: a state message with one byte changed; a round skipped; a row at round 24 (whose
/// constant lookup no row of the table answers: rows 24 to 31 are round 0's).
#[test]
fn r9_the_round_chain() {
    let mut h = honest(1);
    h.round[9][cols::chi(1, 4, 3)] ^= 1;
    assert!(!state_imbalance(&h.round, &h.adapt).is_empty());
    let mut h = honest(1);
    h.round[12][cols::MU] = 0;
    assert!(!state_imbalance(&h.round, &h.adapt).is_empty());
    assert!((0..32).all(|r| rc_row(r)[0] != 24));
}

/// R10: the adapter: another byte's sparse value at the input and at the output; the two
/// permutations' keys swapped.
#[test]
fn r10_the_adapter() {
    let mut h = honest(1);
    h.adapt[0][adapt_cols::SPARSE_IN + 17] = sparse(h.adapt[0][adapt_cols::BYTE_IN + 17] as u8 ^ 1);
    assert!(refused_locally(&h.round, &h.adapt));
    let mut h = honest(1);
    h.adapt[0][adapt_cols::BYTE_OUT + 199] ^= 0x80;
    assert!(refused_locally(&h.round, &h.adapt));
    let mut h = honest(2);
    let (t0, t1) = (
        h.adapt[0][adapt_cols::TIMESTAMP_0],
        h.adapt[1][adapt_cols::TIMESTAMP_0],
    );
    h.adapt[0][adapt_cols::TIMESTAMP_0] = t1;
    h.adapt[1][adapt_cols::TIMESTAMP_0] = t0;
    assert!(!state_imbalance(&h.round, &h.adapt).is_empty());
}

/// R12: one count moved between two shapes' columns; one count off by one.
#[test]
fn r12_the_local_balance() {
    let h = honest(1);
    let mut moved = h.counts.clone();
    let r = moved.theta[1].iter().position(|&m| m != 0).unwrap();
    moved.theta[1][r] -= 1;
    moved.theta[2][r] += 1;
    assert_ne!(group_sum(&h.round, &h.adapt, &moved), FE::zero());
    let mut off = h.counts.clone();
    let r = off.chi.iter().position(|&m| m != 0).unwrap();
    off.chi[r] += 1;
    assert_ne!(group_sum(&h.round, &h.adapt, &off), FE::zero());
    let mut lo_hi = h.counts.clone();
    let r = lo_hi.parity_lo.iter().position(|&m| m != 0).unwrap();
    lo_hi.parity_lo[r] -= 1;
    lo_hi.parity_hi[r] += 1;
    assert_ne!(group_sum(&h.round, &h.adapt, &lo_hi), FE::zero());
}

/// The sparse form is a form of KECCAK_RND: its interactions are this module's.
#[test]
fn the_sparse_form_is_this_modules_round() {
    let form = keccak_rnd::bus_interactions_for(KeccakRndForm::Sparse);
    let own = round_bus_interactions();
    assert_eq!(form.len(), own.len());
    for (a, b) in form.iter().zip(&own) {
        assert_eq!((a.bus_id, a.is_sender), (b.bus_id, b.is_sender));
        assert_eq!(a.values, b.values);
    }
    assert_eq!(KeccakRndForm::Sparse.num_columns(), 956);
    assert_eq!(KeccakRndForm::Sparse.are_bytes_per_row(), 0);
}

/// R11: μ = 2 and μ = −1 refused by μ's bit equation, in the round table and the adapter.
#[test]
fn r11_mu_is_a_bit() {
    use crate::test_utils::{busless_air, validate_busless};
    let ops = scrambled(1);
    let round = generate_rows_as(&ops, 0, 32, TraceForm::Wide);
    let adapt = generate_adapt_trace(&ops, 4);
    for (trace, mu) in [(round, cols::MU), (adapt, adapt_cols::MU)] {
        let air = busless_air(trace.main_table.width, MuIsBit(mu));
        assert!(validate_busless(&air, &trace));
        for bad in [FE::from(2u64), -FE::one()] {
            let mut t = trace.clone();
            t.main_table.set(0, mu, bad);
            assert!(!validate_busless(&air, &t));
        }
    }
}
