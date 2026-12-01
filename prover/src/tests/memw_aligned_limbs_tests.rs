//! MEMW_A's timestamp order by the step's two 16-bit limbs
//! ([`MemwAlignedOrder::Limbs`]), on the built AIR: the real interaction
//! lists over hand-built rows, the real LT chip beside them. No proof.
//!
//! - The structure: no ALU lookup, the two limbs' `IS_HALF` lookups at the
//!   tokens' multiplicity, every old token's high word the row's own
//!   `TIMESTAMP_1`, 21 interactions; the old form is the per-table STARK's.
//! - The lemma: on one high word the LT chip and the limbs accept exactly the
//!   steps `1..=2^32`, as field differences of the low words.
//! - Forgeries, each refused with a control that passes: an old timestamp
//!   equal to the new one, later than it, a limb of 2^16, an old high word
//!   other than the row's, and an old low word of `p − k` (accepted by the row,
//!   carried by no token any producer makes).
//! - Mutants of the interaction list, one a piece: each lets its forgery
//!   through, so each piece is what refuses it.
//! - The prover's side: the routing sends an access on two high words (or not
//!   later) to MEMW, the row lays its limbs out, BITWISE counts them and LT
//!   takes no comparison of the row.

use std::collections::HashMap;

use stark::lookup::{BusInteraction, BusValue, LinearTerm, Multiplicity, Packing};
use stark::trace::TraceTable;

use super::lt_multiplicity_poc::eval_mult;
use crate::tables::bitwise::{BitwiseOperation, BitwiseOperationType};
use crate::tables::lt::{self, LtConstraints, cols as lt_cols};
use crate::tables::memw::MemwOperation;
use crate::tables::memw_aligned::{
    self, AlignedRow, MemwAlignedOrder, bus_interactions_for, cols, step_fits_limbs, step_limbs,
};
use crate::tables::types::{BusId, FE, GoldilocksExtension, GoldilocksField};
use crate::test_utils::{busless_air, validate_busless};

type Trace = TraceTable<GoldilocksField, GoldilocksExtension>;

/// The Goldilocks prime.
const P: u64 = 0xFFFF_FFFF_0000_0001;
const HALF: u64 = 1 << 16;

// =============================================================================
// The built AIR, evaluated on a row
// =============================================================================

/// A MEMW_A row in the limbs' form: an aligned 8-byte memory read at 0x1000,
/// its timestamp `(ts_lo, ts_hi)` and limbs `d0`, `d1` as given (any field
/// elements), `μ_read`, `μ_write` as given.
fn limbs_row(ts_lo: FE, ts_hi: u64, d0: FE, d1: FE, mu_read: u64, mu_write: u64) -> Vec<FE> {
    let mut row = vec![FE::zero(); cols::NUM_COLUMNS];
    row[cols::BASE_ADDRESS[0]] = FE::from(0x1000u64);
    for (i, c) in cols::VALUE.into_iter().enumerate() {
        row[c] = FE::from(i as u64 + 1);
    }
    for (i, c) in cols::OLD.into_iter().enumerate() {
        row[c] = FE::from(i as u64 + 1);
    }
    row[cols::TIMESTAMP_0] = ts_lo;
    row[cols::TIMESTAMP_1] = FE::from(ts_hi);
    row[cols::WRITE8] = FE::one();
    row[cols::STEP_0] = d0;
    row[cols::STEP_1] = d1;
    row[cols::MU_READ] = FE::from(mu_read);
    row[cols::MU_WRITE] = FE::from(mu_write);
    row
}

/// What one active row of `interactions` sends: per interaction with a nonzero
/// multiplicity, its bus, whether it sends, and its tuple.
fn messages(interactions: &[BusInteraction], row: &[FE]) -> Vec<(BusId, bool, Vec<FE>)> {
    let g = |c: usize| row[c];
    interactions
        .iter()
        .filter(|i| eval_mult(&i.multiplicity, &g) != FE::zero())
        .map(|i| {
            let tuple = i.values.iter().flat_map(|v| v.combine_from(g)).collect();
            let bus = BusId::try_from(i.bus_id).expect("a bus id");
            (bus, i.is_sender, tuple)
        })
        .collect()
}

/// The `(low, high)` timestamp every old token of the row carries (the
/// Memory bus's senders: elements 3 and 4).
fn old_timestamps(interactions: &[BusInteraction], row: &[FE]) -> Vec<(FE, FE)> {
    messages(interactions, row)
        .into_iter()
        .filter(|(bus, sender, _)| *bus == BusId::Memory && *sender)
        .map(|(_, _, t)| (t[3], t[4]))
        .collect()
}

/// Whether every `IS_HALF` message of the row is a 16-bit value: what the
/// BITWISE table's preprocessed half-word column holds and nothing else.
fn halves_in_range(interactions: &[BusInteraction], row: &[FE]) -> bool {
    messages(interactions, row)
        .into_iter()
        .filter(|(bus, sender, _)| *bus == BusId::IsHalfword && *sender)
        .all(|(_, _, t)| t.len() == 1 && t[0].canonical_u64() < HALF)
}

/// Whether the row of `interactions` accepts the access from `(old_lo, old_hi)`
/// to `(ts_lo, ts_hi)` with limbs `(d0, d1)` and multiplicities
/// `(μ_read, μ_write)`: every old token claims that old timestamp (eight of
/// them, a width-8 access) and every half-word message is in range.
#[allow(clippy::too_many_arguments)]
fn row_accepts(
    interactions: &[BusInteraction],
    old: (FE, FE),
    ts_lo: FE,
    ts_hi: u64,
    d0: FE,
    d1: FE,
    mu: (u64, u64),
) -> bool {
    let row = limbs_row(ts_lo, ts_hi, d0, d1, mu.0, mu.1);
    let olds = old_timestamps(interactions, &row);
    olds.len() == 8 && olds.iter().all(|t| *t == old) && halves_in_range(interactions, &row)
}

/// Whether the real limbs' AIR can accept an access from `(old_lo, old_hi)`
/// to `(ts_lo, ts_hi)`: the limbs the identity forces, if in range, are the
/// only witness (the identity is linear in them), so this tries them, and for
/// a refused pair also checks in-range limbs of every other kind fail.
fn limbs_accept(old_lo: FE, old_hi: u64, ts_lo: FE, ts_hi: u64) -> bool {
    let air = bus_interactions_for(MemwAlignedOrder::Limbs);
    let old = (old_lo, FE::from(old_hi));
    let forced = (ts_lo - old_lo - FE::one()).canonical_u64();
    let (d0, d1) = (FE::from(forced % HALF), FE::from(forced / HALF));
    let accepted = row_accepts(&air, old, ts_lo, ts_hi, d0, d1, (1, 0));
    if !accepted {
        // In-range limbs: the forced ones cut to 16 bits, and the range's ends.
        for (a, b) in [
            (forced % HALF, (forced / HALF) % HALF),
            (0, 0),
            (HALF - 1, HALF - 1),
            (0, HALF - 1),
            (HALF - 1, 0),
        ] {
            assert!(
                !row_accepts(&air, old, ts_lo, ts_hi, FE::from(a), FE::from(b), (1, 0)),
                "in-range limbs {a:#x}, {b:#x} took a refused access"
            );
        }
    }
    accepted
}

// =============================================================================
// The real LT chip, a row of its own layout
// =============================================================================

/// A row of the real LT layout claiming unsigned `(a0, a_hi) < (b0, b_hi)` is
/// `lt`, with the difference limbs `sub_lo`, `sub_hi` (32-bit values, so every
/// range lookup the row sends is one the range tables answer).
fn lt_row_with(a0: FE, a_hi: u32, b0: FE, b_hi: u32, sub_lo: u32, sub_hi: u32, lt: u64) -> Trace {
    let mut trace = lt::generate_lt_trace(&[]);
    let mut set = |col: usize, value: FE| trace.set_main(0, col, value);
    let half = |word: u32, i: u32| FE::from(u64::from((word >> (16 * i)) & 0xFFFF));
    set(lt_cols::LHS_0, a0);
    set(lt_cols::LHS_1, half(a_hi, 0));
    set(lt_cols::LHS_2, half(a_hi, 1));
    set(lt_cols::RHS_0, b0);
    set(lt_cols::RHS_1, half(b_hi, 0));
    set(lt_cols::RHS_2, half(b_hi, 1));
    set(lt_cols::LT, FE::from(lt));
    set(lt_cols::LHS_SUB_RHS_0, half(sub_lo, 0));
    set(lt_cols::LHS_SUB_RHS_1, half(sub_lo, 1));
    set(lt_cols::LHS_SUB_RHS_2, half(sub_hi, 0));
    set(lt_cols::LHS_SUB_RHS_3, half(sub_hi, 1));
    set(lt_cols::LHS_MSB, FE::from(u64::from(a_hi >> 31)));
    set(lt_cols::RHS_MSB, FE::from(u64::from(b_hi >> 31)));
    set(lt_cols::OUT, FE::from(lt));
    set(lt_cols::MU, FE::one());
    trace
}

/// [`lt_row_with`] for carries `(c0, c1)`: `None` when the difference limbs the
/// two carry constraints force are not 32-bit values.
fn lt_row(a0: FE, a_hi: u32, b0: FE, b_hi: u32, c0: u64, c1: u64) -> Option<Trace> {
    let sub_lo = (a0 - b0 + FE::from(c0 << 32)).canonical_u64();
    let sub_hi = (FE::from(u64::from(a_hi)) - FE::from(u64::from(b_hi)) - FE::from(c0)
        + FE::from(c1 << 32))
    .canonical_u64();
    let (sub_lo, sub_hi) = (u32::try_from(sub_lo).ok()?, u32::try_from(sub_hi).ok()?);
    Some(lt_row_with(a0, a_hi, b0, b_hi, sub_lo, sub_hi, c1))
}

/// Whether the LT chip can answer `out = 1` for unsigned
/// `(a0, a_hi) < (b0, b_hi)`: the two carries are bits, so the four carry
/// choices are every row there is; `out = 1` needs `carry[1] = 1`.
fn lt_accepts(a0: FE, a_hi: u32, b0: FE, b_hi: u32) -> bool {
    let air = busless_air(lt_cols::NUM_COLUMNS, LtConstraints);
    let mut accepted = false;
    for c0 in 0..2 {
        if let Some(trace) = lt_row(a0, a_hi, b0, b_hi, c0, 1) {
            assert!(
                validate_busless(&air, &trace),
                "a row with in-range limbs and bit carries must satisfy LT"
            );
            accepted = true;
        }
    }
    accepted
}

// =============================================================================
// Structure
// =============================================================================

/// ★ The limbs' interactions: 21, no ALU lookup, exactly two `IS_HALF` sends
/// of the limb columns weighted `μ_read + μ_write` (the tokens' own), and every
/// old token's timestamp the derived low word and the row's own `TIMESTAMP_1`;
/// the eight old tokens' other elements and every other interaction are the
/// old form's, one for one. The old form is what `bus_interactions` (the
/// per-table STARK's) gives.
#[test]
fn the_limbs_form_replaces_the_lt_lookup_and_nothing_else() {
    let lt = bus_interactions_for(MemwAlignedOrder::Lt);
    let limbs = bus_interactions_for(MemwAlignedOrder::Limbs);
    assert!(
        lt == memw_aligned::bus_interactions(),
        "the default is LT's"
    );
    assert_eq!((lt.len(), limbs.len()), (20, 21));
    assert_eq!(
        lt.iter().filter(|i| i.bus_id == BusId::Alu as u64).count(),
        1
    );
    assert!(limbs.iter().all(|i| i.bus_id != BusId::Alu as u64));

    let mu_sum = Multiplicity::Sum(cols::MU_READ, cols::MU_WRITE);
    let limb_send = |column| {
        BusInteraction::sender(
            BusId::IsHalfword,
            mu_sum.clone(),
            vec![BusValue::linear(vec![LinearTerm::Column {
                coefficient: 1,
                column,
            }])],
        )
    };
    assert!(
        limbs[1] == limb_send(cols::STEP_0),
        "interaction 1: IS_HALF[d0]"
    );
    assert!(
        limbs[2] == limb_send(cols::STEP_1),
        "interaction 2: IS_HALF[d1]"
    );
    let halves: Vec<_> = limbs
        .iter()
        .filter(|i| i.bus_id == BusId::IsHalfword as u64)
        .collect();
    assert_eq!(halves.len(), 3, "the address check and the two limbs");
    assert!(halves[0] == &lt[0], "the address check is the old form's");

    let old_lo = BusValue::linear(vec![
        LinearTerm::Column {
            coefficient: 1,
            column: cols::TIMESTAMP_0,
        },
        LinearTerm::Column {
            coefficient: -1,
            column: cols::STEP_0,
        },
        LinearTerm::Column {
            coefficient: -(1 << 16),
            column: cols::STEP_1,
        },
        LinearTerm::Constant(-1),
    ]);
    let ts_hi = BusValue::Packed {
        start_column: cols::TIMESTAMP_1,
        packing: Packing::Direct,
    };
    // Past the ALU lookup, the limbs' list is the old one with each old
    // token's timestamp derived.
    let mut old_tokens = 0;
    for (k, (a, b)) in lt[2..].iter().zip(&limbs[3..]).enumerate() {
        if a.bus_id == BusId::Memory as u64 && a.is_sender {
            old_tokens += 1;
            assert_eq!(
                (&b.values[3], &b.values[4]),
                (&old_lo, &ts_hi),
                "old token {k}: the derived low word and the row's own high word"
            );
            let mut same = b.clone();
            same.values[3] = a.values[3].clone();
            same.values[4] = a.values[4].clone();
            assert!(
                &same == a,
                "old token {k}: its other elements are the old form's"
            );
        } else {
            assert!(a == b, "interaction {k} is the old form's");
        }
    }
    assert_eq!(old_tokens, 8, "eight old tokens, one a byte");
    // No column holds an old timestamp: nothing reads columns 25 and 26 but
    // the limb sends and the derived low words.
    for i in &limbs {
        for v in &i.values {
            if let BusValue::Packed { start_column, .. } = v {
                assert!(
                    ![cols::STEP_0, cols::STEP_1].contains(start_column),
                    "a limb column read as a value: {:?}",
                    i.values
                );
            }
        }
    }
}

/// MEMW keeps its eight LT lookups (one an old timestamp, `MEMW-C4…C7`): the
/// receiver of every aligned access the limbs' routing refuses (two high
/// words, or not later) and of every unaligned or mixed-timestamp access, with
/// the full comparison. Its 26 interactions are today's.
#[test]
fn memw_keeps_its_eight_lt_lookups() {
    use crate::tables::types::alu_op;
    let memw = crate::tables::memw::bus_interactions();
    assert_eq!(memw.len(), 26);
    let lt = memw
        .iter()
        .filter(|i| {
            i.bus_id == BusId::Alu as u64
                && i.is_sender
                && i.values.get(2) == Some(&BusValue::constant(alu_op::LT as u64))
        })
        .count();
    assert_eq!(lt, 8, "one LT lookup an old timestamp");
}

/// Each form is its own AIR prototype: built in any order in one process, the
/// limbs' AIR has 21 interactions and LT's 20, both named `MEMW_A`, with the
/// same columns and constraints.
#[test]
fn the_two_forms_never_share_an_air_prototype() {
    use stark::traits::AIR;
    let opts = stark::proof::options::ProofOptions::default_test_options();
    for order in [
        MemwAlignedOrder::Limbs,
        MemwAlignedOrder::Lt,
        MemwAlignedOrder::Limbs,
        MemwAlignedOrder::Lt,
    ] {
        let air = crate::test_utils::create_memw_aligned_air_for(&opts, order);
        assert!(
            air.bus_interactions() == bus_interactions_for(order).as_slice(),
            "{order:?}"
        );
        assert_eq!(air.name(), "MEMW_A", "{order:?}");
        assert_eq!(air.trace_layout().0, cols::NUM_COLUMNS, "{order:?}");
    }
}

// =============================================================================
// The lemma
// =============================================================================

/// ★ On one high word the real LT chip and the limbs' AIR accept the same
/// pairs: the steps `1..=2^32` as a field difference of the low words,
/// whatever field elements the low words are. LT range-checks neither low
/// word; the limbs' row has no old low word to check. So the limbs prove what
/// MEMW_A's LT lookup proves on the clock's timestamps, pair for pair.
#[test]
fn on_one_high_word_the_limbs_accept_exactly_what_lt_accepts() {
    let bases = [
        FE::from(0u64),
        FE::from(4u64),
        FE::from((1u64 << 32) - 1),
        FE::from(1u64 << 32),
        FE::from(1u64 << 63),
        FE::from(P - 5),
    ];
    let deltas = [
        0u64,
        1,
        2,
        0xFFFF,
        0x1_0000,
        0x1_0001,
        (1 << 32) - 1,
        1 << 32,
        (1 << 32) + 1,
        1 << 33,
        P - (1 << 32) - 1,
        P - (1 << 32),
        P - 1,
    ];
    for hi in [0u32, 1, 0x8000_0000, u32::MAX] {
        for old_lo in bases {
            for delta in deltas {
                let ts_lo = old_lo + FE::from(delta);
                let window = (1..=1u64 << 32).contains(&delta);
                assert_eq!(
                    lt_accepts(old_lo, hi, ts_lo, hi),
                    window,
                    "LT, hi {hi:#x}, old {old_lo:?}, delta {delta:#x}"
                );
                assert_eq!(
                    limbs_accept(old_lo, u64::from(hi), ts_lo, u64::from(hi)),
                    window,
                    "limbs, hi {hi:#x}, old {old_lo:?}, delta {delta:#x}"
                );
            }
        }
    }
}

/// On two high words the limbs' row cannot claim the access at all: every
/// old token carries the row's own high word, whatever its limbs. LT orders
/// such pairs ((2^32 − 1, 0) before (0, 1)); the routing sends them to MEMW,
/// which keeps LT.
#[test]
fn an_old_token_always_carries_the_rows_own_high_word() {
    let air = bus_interactions_for(MemwAlignedOrder::Limbs);
    for ts_hi in [0u64, 1, 7, u64::from(u32::MAX)] {
        for (d0, d1) in [(0, 0), (5, 9), (HALF - 1, HALF - 1)] {
            let row = limbs_row(
                FE::from(1u64 << 20),
                ts_hi,
                FE::from(d0),
                FE::from(d1),
                1,
                0,
            );
            let olds = old_timestamps(&air, &row);
            assert_eq!(olds.len(), 8);
            assert!(olds.iter().all(|(_, hi)| *hi == FE::from(ts_hi)));
        }
    }
    let fe = |v: u64| FE::from(v);
    // LT orders across high words; no limbs' row claims the old token (lo
    // 2^32 − 1, hi 0) at a timestamp of high word 1.
    assert!(lt_accepts(fe((1 << 32) - 1), 0, fe(0), 1));
    assert!(!limbs_accept(fe((1 << 32) - 1), 0, fe(0), 1));
    assert!(!limbs_accept(fe(0), 1, fe(10), 0));
}

// =============================================================================
// Forgeries and the boundary
// =============================================================================

/// ★ Forgeries on the built AIR, each refused, each beside a control that
/// passes: the old timestamp equal to the new one; later than it; a step past
/// 2^32; a limb of 2^16 (the honest split of the same step passes); and the
/// boundary: a step of exactly 1, 2^16, 2^16 + 1 and 2^32 (the window's
/// end), a nonzero high word shared by both.
#[test]
fn forged_orders_are_refused_and_the_boundary_holds() {
    let fe = FE::from;
    // (old_lo, ts_lo, hi, accepted)
    let cases: [(u64, u64, u64, bool); 12] = [
        (100, 100, 0, false),                      // equal timestamps
        (100, 101, 0, true),                       // control: one step
        (105, 100, 0, false),                      // old later than new
        (95, 100, 0, true),                        // control
        (100, 100 + (1 << 16), 0, true),           // a step of 2^16
        (100, 101 + (1 << 16), 0, true),           // 2^16 + 1: the high limb at 1
        (0, 1 << 32, 0, true), // a step of exactly 2^32 (lo 2^32 as a field element)
        (0, (1 << 32) + 1, 0, false), // past the window
        (7, 9, 3, true),       // a nonzero high word, shared
        (9, 7, 3, false),      // ... and backwards on it
        (0, (1 << 32) - 1, u32::MAX as u64, true), // the widest step a 32-bit low word makes
        (1, (1 << 32) - 1, 0, true), // HALT's widest: old 1, new 2^32 − 1
    ];
    for (old_lo, ts_lo, hi, want) in cases {
        assert_eq!(
            limbs_accept(fe(old_lo), hi, fe(ts_lo), hi),
            want,
            "old {old_lo:#x} → {ts_lo:#x} at high word {hi}"
        );
        assert_eq!(
            lt_accepts(fe(old_lo), hi as u32, fe(ts_lo), hi as u32),
            want,
            "LT: old {old_lo:#x} → {ts_lo:#x} at high word {hi}"
        );
    }
    // A limb of 2^16: the token is the one the honest split (0, 1) gives, and
    // only the half-word lookup refuses it.
    let air = bus_interactions_for(MemwAlignedOrder::Limbs);
    let old = (fe(100), fe(0));
    let ts = fe(101 + HALF);
    assert!(row_accepts(&air, old, ts, 0, fe(0), fe(1), (1, 0)));
    let row = limbs_row(ts, 0, fe(HALF), fe(0), 1, 0);
    assert!(old_timestamps(&air, &row).iter().all(|t| *t == old));
    assert!(
        !halves_in_range(&air, &row),
        "a limb of 2^16 is no half word"
    );
    // Writes are checked as reads are: the limbs go at μ_read + μ_write.
    assert!(row_accepts(&air, old, ts, 0, fe(0), fe(1), (0, 1)));
    let backwards = fe(P - 6); // old 105 → new 100: the forced step − 1
    assert!(!row_accepts(
        &air,
        (fe(105), fe(0)),
        fe(100),
        0,
        backwards,
        fe(0),
        (0, 1)
    ));
}

/// An old low word of `p − k` passes the row (the identity is over the field:
/// 10 − (p − 3) − 1 = 12), and LT's lookup took it too; what refuses it is the
/// Memory bus. Every token a producer makes has a timestamp below 2^32 (PAGE
/// at 0, REGISTER at 1, the CPU below 2^32 − 1 by the row bound, HALT at
/// 2^32 − 1), so a forged history that consumes `(…, p − 3, …)` leaves it
/// unmatched; the honest history at the same addresses balances.
#[test]
fn an_old_low_word_no_producer_makes_is_left_on_the_memory_bus() {
    let fe = FE::from;
    let air = bus_interactions_for(MemwAlignedOrder::Limbs);
    // The row accepts the field-wrapped pair, as LT does.
    assert!(limbs_accept(fe(P - 3), 0, fe(10), 0));
    assert!(lt_accepts(fe(P - 3), 0, fe(10), 0));

    // Net Memory-bus tuples of `rows` with PAGE's two tokens of the address
    // (at timestamp 0 and at `last`) on the other side.
    let net = |rows: &[Vec<FE>], last: u64| {
        let mut net: HashMap<Vec<u64>, i64> = HashMap::new();
        for row in rows {
            for (bus, sender, tuple) in messages(&air, row) {
                if bus == BusId::Memory {
                    let key = tuple.iter().map(FE::canonical_u64).collect();
                    *net.entry(key).or_default() += if sender { 1 } else { -1 };
                }
            }
        }
        for byte in 0..8u64 {
            // The page hands out each byte's token at 0 and takes it back at
            // the last access's timestamp.
            *net.entry(vec![0, 0x1000 + byte, 0, 0, 0, byte + 1])
                .or_default() -= 1;
            *net.entry(vec![0, 0x1000 + byte, 0, last, 0, byte + 1])
                .or_default() += 1;
        }
        net.retain(|_, m| *m != 0);
        net
    };
    // Honest: 0 → 8 → 10, limbs 7 and 1.
    let honest = [
        limbs_row(fe(8), 0, fe(7), fe(0), 1, 0),
        limbs_row(fe(10), 0, fe(1), fe(0), 1, 0),
    ];
    assert!(net(&honest, 10).is_empty(), "the honest history balances");
    // Forged: the second access claims old p − 3 (limbs 12, 0).
    let forged = [
        limbs_row(fe(8), 0, fe(7), fe(0), 1, 0),
        limbs_row(fe(10), 0, fe(12), fe(0), 1, 0),
    ];
    let left = net(&forged, 10);
    assert!(!left.is_empty(), "the forged history does not balance");
    assert!(
        left.keys().any(|t| t[3] == P - 3),
        "it consumes a token at p − 3: {left:?}"
    );
    assert!(
        left.keys().all(|t| t[3] == P - 3 || t[3] < 1 << 32),
        "what is left is that token and what it should have consumed"
    );
}

// =============================================================================
// Mutants: each piece of the limbs' list refuses its forgery
// =============================================================================

/// The limbs' list with `edit` applied: a mutant of one piece.
fn mutant(edit: impl FnOnce(&mut Vec<BusInteraction>)) -> Vec<BusInteraction> {
    let mut list = bus_interactions_for(MemwAlignedOrder::Limbs);
    edit(&mut list);
    list
}

/// Every old token's timestamp low word replaced by `lo`.
fn with_old_lo(list: &mut [BusInteraction], lo: &BusValue) {
    for i in list.iter_mut() {
        if i.bus_id == BusId::Memory as u64 && i.is_sender {
            i.values[3] = lo.clone();
        }
    }
}

/// ★ One mutant per piece, each letting through the forgery the real list
/// refuses (and the real list refusing it):
/// - the identity without its `− 1`: an old timestamp equal to the new one;
/// - without the high limb's lookup: an old timestamp later than the new one
///   (the high limb a field element);
/// - without the low limb's lookup: the same through the low limb;
/// - the limbs weighted by `μ_read` alone: a write row checks nothing;
/// - the old high word a free column (a 30th): old (2^32 + 0) before new 10;
/// - the high limb's weight 2^17: a step past 2^32, outside LT's window.
#[test]
fn each_piece_of_the_limbs_refuses_its_forgery() {
    let fe = FE::from;
    let real = bus_interactions_for(MemwAlignedOrder::Limbs);
    let lo_without = |constant: Option<i64>, high: i64| {
        let mut terms = vec![
            LinearTerm::Column {
                coefficient: 1,
                column: cols::TIMESTAMP_0,
            },
            LinearTerm::Column {
                coefficient: -1,
                column: cols::STEP_0,
            },
            LinearTerm::Column {
                coefficient: high,
                column: cols::STEP_1,
            },
        ];
        terms.extend(constant.map(LinearTerm::Constant));
        BusValue::linear(terms)
    };

    // 1. No `− 1`: old = new = 100 with limbs (0, 0).
    let no_minus_one = mutant(|l| with_old_lo(l, &lo_without(None, -(1 << 16))));
    let equal = ((fe(100), fe(0)), fe(100), fe(0), fe(0));
    assert!(row_accepts(
        &no_minus_one,
        equal.0,
        equal.1,
        0,
        equal.2,
        equal.3,
        (1, 0)
    ));
    assert!(!limbs_accept(fe(100), 0, fe(100), 0));

    // 2. No high limb lookup: old 105 → new 100 needs d0 + 2^16·d1 = p − 6;
    //    with d0 = 0, d1 = (p − 6)/2^16 in the field.
    let no_high = mutant(|l| {
        l.remove(2);
    });
    let inv = FE::from(HALF).inv().expect("2^16 is invertible");
    let d1 = fe(P - 6) * inv;
    assert!(row_accepts(
        &no_high,
        (fe(105), fe(0)),
        fe(100),
        0,
        fe(0),
        d1,
        (1, 0)
    ));
    assert!(!row_accepts(
        &real,
        (fe(105), fe(0)),
        fe(100),
        0,
        fe(0),
        d1,
        (1, 0)
    ));
    assert!(!limbs_accept(fe(105), 0, fe(100), 0));

    // 3. No low limb lookup: the same step through d0 = p − 6.
    let no_low = mutant(|l| {
        l.remove(1);
    });
    assert!(row_accepts(
        &no_low,
        (fe(105), fe(0)),
        fe(100),
        0,
        fe(P - 6),
        fe(0),
        (1, 0)
    ));
    assert!(!row_accepts(
        &real,
        (fe(105), fe(0)),
        fe(100),
        0,
        fe(P - 6),
        fe(0),
        (1, 0)
    ));

    // 4. The limbs at μ_read only: a write row's backwards step.
    let read_only = mutant(|l| {
        l[1].multiplicity = Multiplicity::Column(cols::MU_READ);
        l[2].multiplicity = Multiplicity::Column(cols::MU_READ);
    });
    assert!(row_accepts(
        &read_only,
        (fe(105), fe(0)),
        fe(100),
        0,
        fe(P - 6),
        fe(0),
        (0, 1)
    ));
    assert!(!row_accepts(
        &real,
        (fe(105), fe(0)),
        fe(100),
        0,
        fe(P - 6),
        fe(0),
        (0, 1)
    ));

    // 5. The old high word a free column (30): old (lo 0, hi 1) = 2^32 before
    //    new (lo 10, hi 0); the low words alone pass (10 − 0 − 1 = 9).
    let free_high = mutant(|l| {
        for i in l.iter_mut() {
            if i.bus_id == BusId::Memory as u64 && i.is_sender {
                i.values[4] = BusValue::Packed {
                    start_column: cols::NUM_COLUMNS,
                    packing: Packing::Direct,
                };
            }
        }
    });
    let mut row = limbs_row(fe(10), 0, fe(9), fe(0), 1, 0);
    row.push(fe(1));
    let olds = old_timestamps(&free_high, &row);
    assert!(
        olds.len() == 8 && olds.iter().all(|t| *t == (fe(0), fe(1))),
        "the mutant claims old 2^32"
    );
    assert!(halves_in_range(&free_high, &row));
    assert!(
        !limbs_accept(fe(0), 1, fe(10), 0),
        "the real row cannot claim it"
    );

    // 6. The high limb at 2^17: step 2^32 + 2, past LT's window, passes.
    let wide = mutant(|l| with_old_lo(l, &lo_without(Some(-1), -(1 << 17))));
    // ts − old − 1 = 2^32 + 1 = 1 + 2^17·(2^15).
    let (old, ts) = (fe(0), fe((1 << 32) + 2));
    assert!(row_accepts(
        &wide,
        (old, fe(0)),
        ts,
        0,
        fe(1),
        fe(1 << 15),
        (1, 0)
    ));
    assert!(!lt_accepts(old, 0, ts, 0), "LT refuses it");
    assert!(!limbs_accept(old, 0, ts, 0), "the real row refuses it");
}

// =============================================================================
// The prover's side
// =============================================================================

/// An aligned 8-byte memory op from `old` to `ts`.
fn aligned_op(old: u64, ts: u64) -> MemwOperation {
    MemwOperation::new(false, 0x2000, [1, 2, 3, 4, 5, 6, 7, 8], ts, 8, true)
        .with_old([9; 8], [old; 8])
}

/// ★ What the routing admits under the limbs: a step on one high word, the
/// old timestamp the earlier; anything else is MEMW's (refused here, never
/// wrapped). Under LT every aligned access is MEMW_A's, as before.
#[test]
fn the_routing_gives_the_limbs_only_a_step_that_fits() {
    use crate::tables::trace_builder::route_for_test as route;
    for (old, ts, fits) in [
        (1u64, 4u64, true),
        (4, 4 + HALF, true),
        (1, (1 << 32) - 1, true),             // HALT's widest
        ((7 << 32) + 3, (7 << 32) + 9, true), // a shared nonzero high word
        (5, 5 + (1 << 32), false),            // a step of exactly 2^32: two high words
        ((1 << 32) - 1, 1 << 32, false),      // one step, across the word
        (9, 9, false),                        // not later
        (10, 9, false),                       // backwards
    ] {
        assert_eq!(step_fits_limbs(old, ts), fits, "{old:#x} → {ts:#x}");
        let op = aligned_op(old, ts);
        assert_eq!(
            route(&op, MemwAlignedOrder::Limbs),
            if fits { "MEMW_A" } else { "MEMW" }
        );
        assert_eq!(
            route(&op, MemwAlignedOrder::Lt),
            "MEMW_A",
            "LT takes any order"
        );
    }
    // Registers stay MEMW_R's in either form; misaligned stays MEMW's.
    let reg = MemwOperation::new(true, 2 * 5, [1, 0, 0, 0, 0, 0, 0, 0], 40, 2, true)
        .with_old([0; 8], [36, 36, 0, 0, 0, 0, 0, 0]);
    assert_eq!(route(&reg, MemwAlignedOrder::Limbs), "MEMW_R");
    let odd = MemwOperation::new(false, 0x2001, [1; 8], 40, 4, true).with_old([0; 8], [3; 8]);
    assert_eq!(route(&odd, MemwAlignedOrder::Limbs), "MEMW");
}

/// ★ A limbs' row lays its step's limbs out in columns 25 and 26 (the old form
/// its old timestamp), BITWISE counts the address check and the two limbs
/// (the old form the address check alone), and LT takes no comparison of it
/// (the old form one): what the walk's row is, end to end, for the steps at
/// the window's ends.
#[test]
fn a_limbs_row_lays_out_counts_and_asks_lt_as_its_form_says() {
    for (old, ts) in [(1u64, 2u64), (4, 4 + HALF), (1, (1 << 32) - 1), (36, 100)] {
        let op = aligned_op(old, ts);
        let lt = AlignedRow::from_memw(&op, MemwAlignedOrder::Lt).expect("LT takes any order");
        let limbs = AlignedRow::from_memw(&op, MemwAlignedOrder::Limbs).expect("the step fits");
        let (d0, d1) = step_limbs(old, ts);
        assert_eq!(u64::from(d0) + (u64::from(d1) << 16), ts - old - 1);

        let lt_trace = memw_aligned::generate_memw_aligned_trace(&[lt]);
        let limbs_trace = memw_aligned::generate_memw_aligned_trace(&[limbs]);
        assert_eq!(
            *lt_trace.get_main(0, cols::OLD_TIMESTAMP_0),
            FE::from(old & 0xFFFF_FFFF)
        );
        assert_eq!(
            *lt_trace.get_main(0, cols::OLD_TIMESTAMP_1),
            FE::from(old >> 32)
        );
        assert_eq!(
            *limbs_trace.get_main(0, cols::STEP_0),
            FE::from(u64::from(d0))
        );
        assert_eq!(
            *limbs_trace.get_main(0, cols::STEP_1),
            FE::from(u64::from(d1))
        );
        for c in (0..cols::NUM_COLUMNS).filter(|c| ![cols::STEP_0, cols::STEP_1].contains(c)) {
            assert_eq!(
                lt_trace.get_main(0, c),
                limbs_trace.get_main(0, c),
                "column {c}"
            );
        }
        // The laid-out row's own interactions claim the op's old timestamp.
        let row: Vec<FE> = (0..cols::NUM_COLUMNS)
            .map(|c| *limbs_trace.get_main(0, c))
            .collect();
        let air = bus_interactions_for(MemwAlignedOrder::Limbs);
        let olds = old_timestamps(&air, &row);
        assert_eq!(olds.len(), 8);
        assert!(
            olds.iter()
                .all(|t| *t == (FE::from(old & 0xFFFF_FFFF), FE::from(old >> 32)))
        );
        assert!(halves_in_range(&air, &row));

        let counted = crate::tables::trace_builder::bitwise_of_memw_aligned_for_test(&[limbs]);
        let half = |v: u64| {
            BitwiseOperation::halfword(BitwiseOperationType::IsHalf, v as u8, (v >> 8) as u8)
        };
        assert_eq!(
            counted,
            vec![half(0x2000 + 7), half(u64::from(d0)), half(u64::from(d1))]
        );
        assert_eq!(
            crate::tables::trace_builder::bitwise_of_memw_aligned_for_test(&[lt]),
            vec![half(0x2000 + 7)]
        );
        assert_eq!(lt.lt_pair(), Some((old, ts)));
        assert_eq!(limbs.lt_pair(), None);
    }
}

// =============================================================================
// The facts the limbs rest on, read off the block verifier's own AIR set
// =============================================================================

/// The block verifier's AIRs under the pinned format ([`crate::block_airs`]
/// with [`crate::block_whir::BlockFormat::pinned`]'s forms), one table of each
/// family and two MEMW_A tables, and one MEM_LOAD and one MEM_STORE table of
/// the fused memory format.
#[cfg(feature = "parallel")]
fn pinned_block_airs() -> crate::VmAirs {
    let elf = crate::test_utils::asm_elf_bytes("all_instructions_64");
    let program = executor::elf::Elf::load(&elf).expect("the ELF loads");
    let opts = stark::proof::options::ProofOptions::default_test_options();
    let mut airs = pinned_block_airs_without_fused(&program, &opts);
    // One table of each fused memory kind (the production prover's memory
    // format; the pinned verifier's is split): MEM_LOAD and MEM_STORE check
    // memory themselves, so every census here reads them too.
    airs.with_fused_memory(&opts, [1, 1]);
    airs
}

/// [`pinned_block_airs`] before the fused memory tables are added: the split
/// memory format's tables.
#[cfg(feature = "parallel")]
fn pinned_block_airs_without_fused(
    program: &executor::elf::Elf,
    opts: &stark::proof::options::ProofOptions,
) -> crate::VmAirs {
    let counts = crate::TableCounts {
        cpu: 1,
        lt: 1,
        memw: 1,
        memw_aligned: 2,
        load: 1,
        mul: 1,
        dvrm: 1,
        shift: 1,
        branch: 1,
        memw_register: 1,
        eq: 1,
        bytewise: 1,
        store: 1,
        cpu32: 1,
        keccak: 1,
        keccak_rnd: 1,
        ecsm: 1,
        ecdas: 1,
        hint: 1,
        copy: 1,
        blake3: 1,
        is_wh: 1,
        ecrec: 1,
    };
    let pages = crate::tables::trace_builder::Traces::page_configs_from_elf_and_runtime(
        program,
        &[],
        0,
        1 << 20,
    )
    .expect("pages");
    let inputs =
        crate::BlockAirInputs::new(opts, program, vec![1 << 10], &[]).expect("the AIR inputs");
    let format = crate::block_whir::BlockFormat::pinned();
    crate::block_airs(
        program,
        opts,
        &pages,
        &counts,
        &inputs,
        format.keccak_rnd,
        format.memw_aligned,
        format.registers,
        format.ecdas,
    )
}

/// A table's family: its AIR's name without the index.
#[cfg(feature = "parallel")]
fn family(name: &str) -> String {
    name.split('[').next().unwrap_or("").to_string()
}

/// Every `IS_HALF` sender of the production block's tables, as
/// `(table, multiplicity)`.
#[cfg(feature = "parallel")]
fn half_word_senders() -> Vec<(String, String)> {
    let airs = pinned_block_airs();
    let mut senders: Vec<(String, String)> = airs
        .air_refs()
        .iter()
        .flat_map(|air| {
            air.bus_interactions()
                .iter()
                .filter(|i| i.bus_id == BusId::IsHalfword as u64 && i.is_sender)
                .map(|i| (family(air.name()), format!("{:?}", i.multiplicity)))
                .collect::<Vec<_>>()
        })
        .collect();
    senders.sort();
    senders.dedup();
    senders
}

/// ★ The range bus the limbs rest on takes no negative weight: every `IS_HALF`
/// sender of the production block's tables, by table and multiplicity, is
/// one of three kinds (a constant 1, a column or a sum constrained to a bit,
/// or a multiplicity bounded by a lookup of weight 1). A new sender, or a
/// sender's weight changed, fails here, to be classified before it lands: the
/// limbs' 16-bit bound is only as good as this bus's. And its only receiver is
/// BITWISE (a receiver elsewhere with a free multiplicity could take an
/// out-of-range limb as surely as a negative-weight sender could cancel one).
#[cfg(feature = "parallel")]
#[test]
fn every_half_word_sender_weighs_one_a_bit_or_a_bounded_count() {
    let senders = half_word_senders();
    for (table, m) in &senders {
        println!("IS_HALF SENDER {table}: {m}");
    }
    let mu_sum = format!("{:?}", Multiplicity::Sum(cols::MU_READ, cols::MU_WRITE));
    assert!(
        senders.contains(&("MEMW_A".to_string(), mu_sum)),
        "MEMW_A's limbs at μ_read + μ_write"
    );
    let pinned: Vec<(String, String)> = PINNED_HALF_WORD_SENDERS
        .iter()
        .map(|(t, m, _)| (t.to_string(), m.to_string()))
        .collect();
    assert_eq!(senders, pinned, "the IS_HALF senders moved: classify them");
    let receivers: std::collections::BTreeSet<String> = pinned_block_airs()
        .air_refs()
        .iter()
        .filter(|air| {
            air.bus_interactions()
                .iter()
                .any(|i| i.bus_id == BusId::IsHalfword as u64 && !i.is_sender)
        })
        .map(|air| family(air.name()))
        .collect();
    assert_eq!(
        receivers.into_iter().collect::<Vec<_>>(),
        ["BITWISE"],
        "the only IS_HALF receiver is BITWISE"
    );
}

/// [`every_half_word_sender_weighs_one_a_bit_or_a_bounded_count`]'s census:
/// `(table, multiplicity, why it is never negative)`, read in each table's
/// constraints and interactions.
#[cfg(feature = "parallel")]
const PINNED_HALF_WORD_SENDERS: &[(&str, &str, &str)] = &[
    ("BLAKE3", "Column(3218)", "a bit column"),
    ("BLAKE3", "Column(3219)", "a bit column"),
    ("BLAKE3", "Column(3220)", "a bit column"),
    ("BLAKE3", "Column(3221)", "a bit column"),
    ("BLAKE3", "Column(3222)", "a bit column"),
    (
        "BRANCH",
        "Column(13)",
        "μ, a byte by ARE_BYTES[μ, 0] at weight 1",
    ),
    ("COPY", "Column(36)", "a bit column"),
    ("COPY", "Column(38)", "a bit column"),
    (
        "CPU",
        "Column(6)",
        "read_register1, a bit column (the in-row slot's step)",
    ),
    (
        "CPU",
        "Column(7)",
        "read_register2, a bit column (the in-row slot's step)",
    ),
    (
        "CPU",
        "Column(8)",
        "write_register, a bit column (the in-row slot's step)",
    ),
    ("CPU", "One", "the constant 1"),
    ("CPU32", "Column(37)", "a bit column"),
    (
        "DVRM",
        "Sum(32, 33)",
        "μ_q + μ_r, each a byte by ARE_BYTES at weight 1",
    ),
    // The limb form's μ (`ecdas::halves_cols::MU`), IS_BIT in its constraints.
    ("ECDAS", "Column(514)", "a bit column"),
    ("ECREC", "Column(10)", "a bit column"),
    (
        "ECREC",
        "Sum(10, 1546)",
        "OK + NQR, a bit: OK and NQR are bits (IS_BIT) and NQR·(1 − MU + OK) = 0, whose \
         factor is 1 when OK = 1, so never both",
    ),
    ("ECSM", "Column(666)", "a bit column"),
    ("EQ", "Column(11)", "a bit column"),
    ("IS_WH", "Column(3)", "μ, 20 bits by IS_B20 at weight 1"),
    ("KECCAK", "Column(486)", "a bit column"),
    ("KECCAK", "Column(487)", "a bit column"),
    ("KECCAK", "Column(489)", "a bit column"),
    (
        "LT",
        "Column(16)",
        "μ, a byte by ARE_BYTES[μ, 0] at weight 1",
    ),
    (
        "MEMW_A",
        "Sum(27, 28)",
        "μ_read + μ_write, a bit (IS_BIT on the sum)",
    ),
    (
        "MEMW_R",
        "Sum3(9, 10, 11)",
        "the residual register table's μ_read + μ_write + μ_keep, a bit (IS_BIT on the sum)",
    ),
    (
        "MEM_LOAD",
        "Column(20)",
        "μ, a bit column (the fused load's span and limbs)",
    ),
    (
        "MEM_STORE",
        "Column(26)",
        "μ, a bit column (the fused store's span and limbs)",
    ),
    (
        "MUL",
        "Sum(24, 25)",
        "μ_lo + μ_hi, each a byte by ARE_BYTES at weight 1",
    ),
    ("SHIFT", "Column(25)", "a bit column"),
];

/// The block verifier's AIRs under the pinned forms with the word memory
/// format's tables in place of the split ones (one of each word table), as
/// [`pinned_block_airs`] has the fused ones.
#[cfg(feature = "parallel")]
fn word_format_block_airs() -> crate::VmAirs {
    let elf = crate::test_utils::asm_elf_bytes("all_instructions_64");
    let program = executor::elf::Elf::load(&elf).expect("the ELF loads");
    let opts = stark::proof::options::ProofOptions::default_test_options();
    let mut airs = pinned_block_airs_without_fused(&program, &opts);
    let pages = crate::tables::trace_builder::Traces::page_configs_from_elf_and_runtime(
        &program,
        &[],
        0,
        1 << 20,
    )
    .expect("pages");
    airs.with_word_memory(&opts, [1; 7], &pages)
        .expect("the word tables");
    airs
}

/// ★ [`every_half_word_sender_weighs_one_a_bit_or_a_bounded_count`] under the
/// word memory format (opt-in): the `IS_HALF` senders only the word tables
/// add, each classified, and BITWISE still the only receiver.
#[cfg(feature = "parallel")]
#[test]
fn every_half_word_sender_of_the_word_format_weighs_a_bit() {
    use std::collections::BTreeSet;
    let airs = word_format_block_airs();
    let refs = airs.air_refs();
    let senders: BTreeSet<(String, String)> = refs
        .iter()
        .flat_map(|air| {
            air.bus_interactions()
                .iter()
                .filter(|i| i.bus_id == BusId::IsHalfword as u64 && i.is_sender)
                .map(|i| (family(air.name()), format!("{:?}", i.multiplicity)))
                .collect::<Vec<_>>()
        })
        .collect();
    let seen: BTreeSet<(String, String)> = PINNED_HALF_WORD_SENDERS
        .iter()
        .map(|(t, m, _)| (t.to_string(), m.to_string()))
        .collect();
    let new: Vec<(String, String)> = senders.difference(&seen).cloned().collect();
    for (table, m) in &new {
        println!("IS_HALF SENDER (words) {table}: {m}");
    }
    let pinned: Vec<(String, String)> = PINNED_WORD_FORMAT_HALF_WORD_SENDERS
        .iter()
        .map(|(t, m, _)| (t.to_string(), m.to_string()))
        .collect();
    assert_eq!(
        new, pinned,
        "the word format's IS_HALF senders moved: classify them"
    );
    let receivers: BTreeSet<String> = refs
        .iter()
        .filter(|air| {
            air.bus_interactions()
                .iter()
                .any(|i| i.bus_id == BusId::IsHalfword as u64 && !i.is_sender)
        })
        .map(|air| family(air.name()))
        .collect();
    assert_eq!(
        receivers.into_iter().collect::<Vec<_>>(),
        ["BITWISE"],
        "the only IS_HALF receiver under the word format is BITWISE"
    );
}

/// [`every_half_word_sender_of_the_word_format_weighs_a_bit`]'s census: the
/// word format's `IS_HALF` senders that the split and fused census does not
/// hold, `(table, multiplicity, why it is never negative)`.
#[cfg(feature = "parallel")]
const PINNED_WORD_FORMAT_HALF_WORD_SENDERS: &[(&str, &str, &str)] = &[
    ("COPY_W", "Column(11)", "μ, a bit column"),
    (
        "ECREC_W",
        "Column(10)",
        "OK, a bit column (ECREC's constraints, which ECREC_W runs)",
    ),
    (
        "ECREC_W",
        "Sum(10, 1546)",
        "OK + NQR, a bit (ECREC's IS_BIT on each and NQR·(1 − MU + OK) = 0, which ECREC_W runs)",
    ),
    ("KECCAK_W", "Column(402)", "μ, a bit column"),
    ("KECCAK_W", "Column(404)", "LAST, a bit column"),
    (
        "MEMW_W",
        "Sum(9, 10)",
        "μ_write + μ_access, a bit (IS_BIT on each and on the sum)",
    ),
    (
        "MEM_LOAD2W",
        "Column(45)",
        "μ = Σ OFF_k, each OFF_k IS_BIT (`word_cpu::one_hot_constraints`): an integer in 0..=8",
    ),
    ("MEM_LOAD8", "Column(7)", "μ, a bit column"),
    (
        "MEM_LOADW",
        "Column(30)",
        "μ = Σ OFF_k, each OFF_k IS_BIT (`word_cpu::one_hot_constraints`): an integer in 0..=8",
    ),
    (
        "MEM_STORE2W",
        "Column(46)",
        "μ = Σ OFF_k, each OFF_k IS_BIT (`word_cpu::one_hot_constraints`): an integer in 0..=8",
    ),
    ("MEM_STORE8", "Column(11)", "μ, a bit column"),
    (
        "MEM_STOREW",
        "Column(30)",
        "μ = Σ OFF_k, each OFF_k IS_BIT (`word_cpu::one_hot_constraints`): an integer in 0..=8",
    ),
];

/// A message's elements as affine forms over the main columns, read off the
/// real evaluator: `(constant, [(column, coefficient)])` per element.
#[cfg(feature = "parallel")]
fn affine_elements(i: &BusInteraction) -> Vec<(u64, Vec<(usize, u64)>)> {
    let eval = |g: &dyn Fn(usize) -> FE| -> Vec<FE> {
        i.values.iter().flat_map(|v| v.combine_from(g)).collect()
    };
    let zero = eval(&|_| FE::zero());
    let mut out: Vec<(u64, Vec<(usize, u64)>)> = zero
        .iter()
        .map(|c| (c.canonical_u64(), Vec::new()))
        .collect();
    for c in i.columns_read() {
        let e = eval(&|j| if j == c { FE::one() } else { FE::zero() });
        for (k, v) in e.iter().enumerate() {
            let coefficient = *v - zero[k];
            if coefficient != FE::zero() {
                out[k].1.push((c, coefficient.canonical_u64()));
            }
        }
    }
    out
}

/// The buses only the CPU sends on, each element of which the CPU puts at the
/// constant 0 where a sender's timestamp high word is read from: what a table
/// that sends its own column as a MEMW timestamp's high word must receive it
/// on.
#[cfg(feature = "parallel")]
const CPU_FED: [BusId; 3] = [BusId::Ecall, BusId::Cpu32, BusId::MemoryOp];

/// ★ The zero-high-word fact as a property of the AIRs, not of honest traces:
/// on the block verifier's own AIR set (with the fused memory tables, whose
/// own RAM tokens are held to the same rule, being their own order check),
/// every sender on the MEMW bus puts at
/// the timestamp's high word either the constant 0 or one of its own columns,
/// unscaled; and every such column is received, in the same table, on a bus
/// only the CPU sends on (ECALL, CPU32, MEMORY_OP), where the CPU puts the
/// constant 0. So the limbs, which do not range-check the shared high word,
/// see the clock's 0 on every row a sender can make (how a table's rows that do
/// not receive from the CPU carry the column — COPY's, KECCAK's and BLAKE3's
/// chains, which carry it from a first row that received it from the CPU — is
/// read in those tables' constraints, not here; the pin records the chain
/// buses beside it). Pinned: a sender that changes its high
/// word, or the source it receives it from, fails here, and the limbs' form is
/// to be reviewed again before it lands.
#[cfg(feature = "parallel")]
#[test]
fn every_memw_sender_sends_the_clocks_zero_high_word() {
    use std::collections::{BTreeMap, BTreeSet};
    let airs = pinned_block_airs();
    let refs = airs.air_refs();
    // The high word's place in a MEMW message: 24 elements (a read: old
    // values, then the access) or 16 (a write).
    let hi_at = |len: usize| match len {
        24 => 20,
        16 => 12,
        other => panic!("a MEMW message of {other} elements"),
    };
    // The CPU-fed buses' senders at each element: (bus, element) -> forms.
    let mut cpu_fed: BTreeMap<(u64, usize), BTreeSet<String>> = BTreeMap::new();
    for air in &refs {
        for i in air.bus_interactions().iter().filter(|i| i.is_sender) {
            if CPU_FED.iter().any(|b| *b as u64 == i.bus_id) {
                for (k, (c, terms)) in affine_elements(i).into_iter().enumerate() {
                    cpu_fed
                        .entry((i.bus_id, k))
                        .or_default()
                        .insert(format!("{} {c} {terms:?}", family(air.name())));
                }
            }
        }
    }
    let mut census: BTreeSet<String> = BTreeSet::new();
    for air in &refs {
        let table = family(air.name());
        let interactions = air.bus_interactions();
        for i in interactions
            .iter()
            .filter(|i| i.bus_id == BusId::Memw as u64 && i.is_sender)
        {
            let elements = affine_elements(i);
            let (c, terms) = &elements[hi_at(elements.len())];
            assert_eq!(*c, 0, "{table}: a MEMW high word with a constant part");
            match terms.as_slice() {
                [] => {
                    census.insert(format!("{table} 0"));
                }
                [(column, 1)] => {
                    // Where the table receives that column: (bus, element).
                    let mut sources: BTreeSet<String> = BTreeSet::new();
                    let mut from_cpu = false;
                    for r in interactions.iter().filter(|r| {
                        !r.is_sender
                            && r.bus_id != BusId::Memw as u64
                            && r.bus_id != BusId::Memory as u64
                    }) {
                        for (k, (c, t)) in affine_elements(r).into_iter().enumerate() {
                            if c == 0 && t == [(*column, 1)] {
                                let bus = BusId::try_from(r.bus_id).expect("a bus id");
                                sources.insert(format!("{bus:?}"));
                                if CPU_FED.iter().any(|b| *b as u64 == r.bus_id) {
                                    let senders = &cpu_fed[&(r.bus_id, k)];
                                    assert!(
                                        senders.iter().all(|s| s.starts_with("CPU 0 []")),
                                        "{table}: {bus:?} element {k} is not the CPU's 0: {senders:?}"
                                    );
                                    from_cpu = true;
                                }
                            }
                        }
                    }
                    assert!(
                        from_cpu,
                        "{table}: its MEMW high word, column {column}, comes from no CPU-fed bus \
                         ({sources:?})"
                    );
                    census.insert(format!(
                        "{table} column {column} from {}",
                        sources.into_iter().collect::<Vec<_>>().join(" + ")
                    ));
                }
                other => panic!("{table}: a MEMW high word of several columns {other:?}"),
            }
        }
    }
    // The tables that check memory order themselves rather than relaying
    // MEMW messages (the fused MEM_LOAD and MEM_STORE: RAM tokens on the
    // memory bus, the limbs' IS_HALF lookups, no MEMW receive): each RAM
    // token's high word under the same rule.
    for air in &refs {
        let table = family(air.name());
        let interactions = air.bus_interactions();
        let checks_itself = interactions
            .iter()
            .any(|i| i.bus_id == BusId::IsHalfword as u64 && i.is_sender)
            && !interactions
                .iter()
                .any(|i| i.bus_id == BusId::Memw as u64 && !i.is_sender);
        if !checks_itself {
            continue;
        }
        for i in interactions
            .iter()
            .filter(|i| i.bus_id == BusId::Memory as u64)
        {
            let elements = affine_elements(i);
            if elements[0] != (0, Vec::new()) {
                continue;
            }
            let (c, terms) = &elements[4];
            assert_eq!(*c, 0, "{table}: a token high word with a constant part");
            let [(column, 1)] = terms.as_slice() else {
                assert!(terms.is_empty(), "{table}: a token high word {terms:?}");
                census.insert(format!("{table} token 0"));
                continue;
            };
            let mut sources: BTreeSet<String> = BTreeSet::new();
            let mut from_cpu = false;
            for r in interactions.iter().filter(|r| {
                !r.is_sender && r.bus_id != BusId::Memw as u64 && r.bus_id != BusId::Memory as u64
            }) {
                for (k, (c, t)) in affine_elements(r).into_iter().enumerate() {
                    if c == 0 && t == [(*column, 1)] {
                        let bus = BusId::try_from(r.bus_id).expect("a bus id");
                        sources.insert(format!("{bus:?}"));
                        if CPU_FED.iter().any(|b| *b as u64 == r.bus_id) {
                            let senders = &cpu_fed[&(r.bus_id, k)];
                            assert!(
                                senders.iter().all(|s| s.starts_with("CPU 0 []")),
                                "{table}: {bus:?} element {k} is not the CPU's 0: {senders:?}"
                            );
                            from_cpu = true;
                        }
                    }
                }
            }
            assert!(
                from_cpu,
                "{table}: its token high word, column {column}, comes from no CPU-fed bus \
                 ({sources:?})"
            );
            census.insert(format!(
                "{table} token column {column} from {}",
                sources.into_iter().collect::<Vec<_>>().join(" + ")
            ));
        }
    }
    for line in &census {
        println!("MEMW HIGH WORD {line}");
    }
    assert_eq!(
        census.into_iter().collect::<Vec<_>>(),
        PINNED_MEMW_HIGH_WORDS,
        "a MEMW sender's high word or its source moved: review the limbs again"
    );
}

/// [`every_memw_sender_sends_the_clocks_zero_high_word`]'s census: each MEMW
/// sender's timestamp high word, and the buses it receives a column one on (a
/// CPU-fed one among them, checked: ECALL, CPU32, MEMORY_OP; the others are
/// the tables' own chains and lookups). KECCAK sends both: the constant 0 in
/// its sponge mode, its column 1 in its permute mode. The CPU sends no MEMW
/// message under the pinned register format (its register accesses are
/// tokens on the REG bus, checked in the row); its constant 0 was here before.
/// The fused MEM_LOAD and MEM_STORE send no MEMW message: they check memory
/// order themselves, so their RAM tokens' high word is pinned here (`token`),
/// the row's own column received from the CPU's MEMORY_OP dispatch.
#[cfg(feature = "parallel")]
const PINNED_MEMW_HIGH_WORDS: [&str; 13] = [
    "BLAKE3 column 1 from Blake3Absorb + Ecall",
    "COPY column 1 from CopyNext + Ecall",
    "CPU32 column 1 from Cpu32",
    "ECREC column 1 from Bit + Ecall + Ecdas",
    "ECSM column 1 from Bit + Ecall + Ecdas",
    "HALT 0",
    "HINT column 1 from Ecall",
    "KECCAK 0",
    "KECCAK column 1 from Ecall + Keccak + KeccakSponge",
    "LOAD column 3 from MemoryOp",
    "MEM_LOAD token column 4 from MemoryOp",
    "MEM_STORE token column 4 from MemoryOp",
    "STORE column 3 from MemoryOp",
];

/// ★ The two things the zero-high-word census rests on and does not read: each
/// MEMW send's multiplicity, and its timestamp's low word. On the block
/// verifier's own AIR set, every MEMW sender is recorded with the multiplicity
/// it sends at, its low word's affine form (a column plus a small constant:
/// the clock value it received, or that value plus 1 or 2), and, for that
/// column, every bus the table receives it on with that receive's
/// multiplicity. A send whose multiplicity is not implied by the receive that
/// gave it its timestamp (a chip's permute-mode write moved onto its sponge
/// flag too, say) has a free timestamp on the rows the receive does not
/// cover, and a low word that is not a received clock value is free outright:
/// either breaks the memory argument in both timestamp forms, and either moves
/// this pin. Pinned: a change fails here, and the timestamp order is to be
/// reviewed again before it lands.
#[cfg(feature = "parallel")]
#[test]
fn every_memw_sender_sends_a_received_clock_at_its_receives_multiplicity() {
    use std::collections::{BTreeMap, BTreeSet};
    let airs = pinned_block_airs();
    // The low word's place in a MEMW message: one before the high word.
    let lo_at = |len: usize| match len {
        24 => 19,
        16 => 11,
        other => panic!("a MEMW message of {other} elements"),
    };
    // Per (table, low word, its sources): the multiplicities sent at.
    let mut census: BTreeMap<(String, String, String), BTreeSet<(usize, String)>> = BTreeMap::new();
    for air in airs.air_refs() {
        let table = family(air.name());
        let interactions = air.bus_interactions();
        for i in interactions
            .iter()
            .filter(|i| i.bus_id == BusId::Memw as u64 && i.is_sender)
        {
            let elements = affine_elements(i);
            let (c, terms) = &elements[lo_at(elements.len())];
            // Where the table receives each of the low word's columns unscaled:
            // per bus, the receives' multiplicities.
            let mut sources: Vec<String> = Vec::new();
            for (column, _) in terms {
                let mut by_bus: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
                for r in interactions.iter().filter(|r| {
                    !r.is_sender
                        && r.bus_id != BusId::Memw as u64
                        && r.bus_id != BusId::Memory as u64
                }) {
                    if affine_elements(r)
                        .iter()
                        .any(|(rc, t)| *rc == 0 && t == &[(*column, 1)])
                    {
                        let bus = BusId::try_from(r.bus_id).expect("a bus id");
                        by_bus
                            .entry(format!("{bus:?}"))
                            .or_default()
                            .insert(multiplicity_form(r));
                    }
                }
                let from: Vec<String> = by_bus
                    .into_iter()
                    .map(|(bus, ms)| {
                        if ms.len() > 3 {
                            format!("{bus} ×{}", ms.len())
                        } else {
                            format!(
                                "{bus} at {}",
                                ms.into_iter().collect::<Vec<_>>().join(" | ")
                            )
                        }
                    })
                    .collect();
                sources.push(format!(
                    "c{column} from {}",
                    if from.is_empty() {
                        "no receive".to_string()
                    } else {
                        from.join(" + ")
                    }
                ));
            }
            let lo = affine_form(*c, terms);
            let single = match multiplicity_form(i).as_str() {
                m if m.starts_with("c") && m[1..].chars().all(|d| d.is_ascii_digit()) => {
                    m[1..].parse().unwrap_or(usize::MAX)
                }
                _ => usize::MAX,
            };
            census
                .entry((table.clone(), lo, sources.join("; ")))
                .or_default()
                .insert((single, multiplicity_form(i)));
        }
    }
    let lines: Vec<String> = census
        .into_iter()
        .map(|((table, lo, sources), ms)| {
            format!(
                "{table} ts {lo} ({sources}) at {}",
                compress_runs(ms.into_iter().collect())
            )
        })
        .collect();
    for line in &lines {
        println!("MEMW SEND CLOCK {line}");
    }
    assert_eq!(
        lines, PINNED_MEMW_SEND_CLOCKS,
        "a MEMW sender's multiplicity, low word or its source moved: review the timestamp order again"
    );
}

/// A field element read as a small signed integer.
#[cfg(feature = "parallel")]
fn signed(v: u64) -> i128 {
    if v > P / 2 {
        -i128::from(P - v)
    } else {
        i128::from(v)
    }
}

/// `c + Σ k·col` as text: `c12`, `c12 + 1`, `2·c4 − c9 + 3`.
#[cfg(feature = "parallel")]
fn affine_form(c: u64, terms: &[(usize, u64)]) -> String {
    let mut out = String::new();
    for (column, k) in terms {
        let k = signed(*k);
        let sign = if k < 0 { " − " } else { " + " };
        if out.is_empty() {
            if k < 0 {
                out.push('−');
            }
        } else {
            out.push_str(sign);
        }
        if k.abs() != 1 {
            out.push_str(&format!("{}·", k.abs()));
        }
        out.push_str(&format!("c{column}"));
    }
    let c = signed(c);
    match (out.is_empty(), c) {
        (true, c) => c.to_string(),
        (false, 0) => out,
        (false, c) if c < 0 => format!("{out} − {}", -c),
        (false, c) => format!("{out} + {c}"),
    }
}

/// `i`'s multiplicity as an affine form over the columns (read off its
/// evaluation at unit columns).
#[cfg(feature = "parallel")]
fn multiplicity_form(i: &BusInteraction) -> String {
    let at = |g: &dyn Fn(usize) -> FE| eval_mult(&i.multiplicity, g);
    let zero = at(&|_| FE::zero());
    let mut terms = Vec::new();
    for c in i.columns_read() {
        let k = at(&|j| if j == c { FE::one() } else { FE::zero() }) - zero;
        if k != FE::zero() {
            terms.push((c, k.canonical_u64()));
        }
    }
    affine_form(zero.canonical_u64(), &terms)
}

/// Multiplicities as text, runs of single columns `cA, cA+1, …, cB` written
/// `cA..=cB`.
#[cfg(feature = "parallel")]
fn compress_runs(ms: Vec<(usize, String)>) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut run: Option<(usize, usize)> = None;
    let flush = |run: &mut Option<(usize, usize)>, out: &mut Vec<String>| {
        if let Some((a, b)) = run.take() {
            out.push(if a == b {
                format!("c{a}")
            } else {
                format!("c{a}..=c{b}")
            });
        }
    };
    for (single, form) in ms {
        if single == usize::MAX {
            flush(&mut run, &mut out);
            out.push(form);
            continue;
        }
        run = match run {
            Some((a, b)) if b + 1 == single => Some((a, single)),
            other => {
                let mut other = other;
                flush(&mut other, &mut out);
                Some((single, single))
            }
        };
    }
    flush(&mut run, &mut out);
    out.join(" | ")
}

/// [`every_memw_sender_sends_a_received_clock_at_its_receives_multiplicity`]'s
/// census: each MEMW sender's multiplicity, its timestamp's low word, and the
/// receives that carry that word's column (bus and multiplicity).
#[cfg(feature = "parallel")]
const PINNED_MEMW_SEND_CLOCKS: &[&str] = &[
    "BLAKE3 ts c0 (c0 from Blake3Absorb at c3220 − c3222 + Ecall at c3219 | c3222) at c3219 | c3221..=c3223 | c3219 + c3222",
    "COPY ts c0 (c0 from CopyNext at −c32 + c38 + Ecall at c32) at c32 | c37",
    "COPY ts c0 + c35 (c0 from CopyNext at −c32 + c38 + Ecall at c32; c35 from CopyNext at −c32 + c38) at −4294967296·c22 − 4294967295·c23 + 4294967296·c24 + 281474976710656·c25 + 4294967295·c26 + 281474976645120·c27 − 30064771072·c34 + c38 + 34359738368",
    "COPY ts c0 − c35 + 1 (c0 from CopyNext at −c32 + c38 + Ecall at c32; c35 from CopyNext at −c32 + c38) at −4294967296·c22 − 4294967295·c23 + 4294967296·c24 + 281474976710656·c25 + 4294967295·c26 + 281474976645120·c27 − 30064771072·c34 + c38 − c39 + 34359738368",
    "CPU32 ts c0 (c0 from Cpu32 at c37) at c5",
    "CPU32 ts c0 + 1 (c0 from Cpu32 at c37) at c13",
    "CPU32 ts c0 + 2 (c0 from Cpu32 at c37) at c28",
    // ECREC's MEMW sends are at MU (every written call: a key, a bail, either
    // "no key"), the clock received from Ecall at MU; the first chain's seed
    // carries it at OK − Z0, a bit (Z0 only on a computed row).
    "ECREC ts c0 (c0 from Bit ×256 + Ecall at c9 + Ecdas at c10 − c1543) at c9",
    "ECREC ts c0 + 1 (c0 from Bit ×256 + Ecall at c9 + Ecdas at c10 − c1543) at c9",
    "ECREC ts c0 + 2 (c0 from Bit ×256 + Ecall at c9 + Ecdas at c10 − c1543) at c9",
    "ECSM ts c0 (c0 from Bit ×256 + Ecall at c666 + Ecdas at c666) at c666",
    "ECSM ts c0 + 1 (c0 from Bit ×256 + Ecall at c666 + Ecdas at c666) at c666",
    "ECSM ts c0 + 2 (c0 from Bit ×256 + Ecall at c666 + Ecdas at c666) at c666",
    "HALT ts 4294967295 () at 1",
    "HINT ts c0 (c0 from Ecall at c36) at c36",
    "KECCAK ts c0 (c0 from Ecall at c486 | c488 + Keccak at c486 + c487 + KeccakSponge at c487 − c488) at c486 | c488 | c771..=c906",
    "KECCAK ts c0 + 1 (c0 from Ecall at c486 | c488 + Keccak at c486 + c487 + KeccakSponge at c487 − c488) at c489",
    "LOAD ts c2 (c2 from MemoryOp at c17) at c17",
    "STORE ts c2 (c2 from MemoryOp at c15) at c15",
];

/// The verifier's pinned presets build the limbs' list for every MEMW_A table
/// of a block, whatever the group opening.
#[cfg(feature = "parallel")]
#[test]
fn the_pinned_verifier_builds_the_limbs_air_for_every_memw_a_table() {
    use multilinear::whir_chain::GroupFold;
    for group in [GroupFold::Indexed, GroupFold::PerPoly] {
        let presets = crate::lfm::whir_block::pinned_verifier_presets(group);
        assert_eq!(presets.format.memw_aligned, MemwAlignedOrder::Limbs);
    }
    let limbs = bus_interactions_for(MemwAlignedOrder::Limbs);
    let airs = pinned_block_airs();
    let tables: Vec<_> = airs
        .air_refs()
        .into_iter()
        .filter(|air| air.name().starts_with("MEMW_A["))
        .collect();
    assert_eq!(tables.len(), 2, "both MEMW_A tables");
    for air in tables {
        assert!(
            air.bus_interactions() == limbs.as_slice(),
            "{} is not the limbs' list",
            air.name()
        );
        assert_eq!(air.trace_layout().0, cols::NUM_COLUMNS);
    }
}

// =============================================================================
// Every value written to RAM is a byte
// =============================================================================

/// One table's interactions, by family: what the RAM byte census reads.
#[cfg(feature = "parallel")]
type TableInteractions = Vec<(String, Vec<BusInteraction>)>;

/// The pinned block AIRs' interaction lists (the fused memory tables among
/// them), one entry a table.
#[cfg(feature = "parallel")]
fn block_interactions() -> TableInteractions {
    pinned_block_airs()
        .air_refs()
        .iter()
        .map(|air| (family(air.name()), air.bus_interactions().to_vec()))
        .collect()
}

/// The RAM values a table writes with no byte check of its own, as one line:
/// `(table, columns by range and the buses the table receives them on, then any
/// value that is not a single column)`.
#[cfg(feature = "parallel")]
type UncheckedValues = (String, String);

/// Inclusive ranges of sorted, distinct columns: `[2, 3, 4, 9]` -> `"2..=4, 9"`.
#[cfg(feature = "parallel")]
fn column_ranges(columns: &[usize]) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut k = 0;
    while k < columns.len() {
        let start = columns[k];
        while k + 1 < columns.len() && columns[k + 1] == columns[k] + 1 {
            k += 1;
        }
        out.push(if columns[k] == start {
            format!("{start}")
        } else {
            format!("{start}..={}", columns[k])
        });
        k += 1;
    }
    out.join(", ")
}

/// The RAM byte census over `tables`. For every MEMW sender whose
/// `is_register` element is the constant 0 (a RAM access), every value element
/// the access can change (a write, or a read whose value differs from its old
/// value) must be a constant byte or a single column of the same table that the
/// table sends to the byte table (an `ARE_BYTES` element, or an operand or the
/// result of a `BYTE_ALU` lookup). The values that are neither are returned, a
/// line a table, each column with the buses its table receives it on (where it
/// comes from). A pure read (value = old, element by element) re-emits what it
/// read and is skipped. The same holds for the RAM tokens a table puts on the
/// memory bus itself (the fused MEM_LOAD and MEM_STORE, PAGE): a new token's
/// value is a constant byte, a byte-checked column, or the value of a token
/// the table consumes (a read re-emits it; the census compares the forms, not
/// the addresses). A token whose domain is a column relays MEMW messages.
///
/// The census reads the interaction lists only: that a check's weight is on
/// whenever the write's is, is read in each table's constraints (each write's
/// weight is printed beside the weights of the checks of its values).
#[cfg(feature = "parallel")]
fn ram_values_without_a_byte_check(tables: &TableInteractions) -> Vec<UncheckedValues> {
    use std::collections::{BTreeMap, BTreeSet};
    let single = |(c, terms): &(u64, Vec<(usize, u64)>)| match terms.as_slice() {
        [(column, 1)] if *c == 0 => Some(*column),
        _ => None,
    };
    // A table's unchecked values: single columns by the buses it receives
    // them on, and the other forms.
    type Unchecked = (BTreeMap<String, BTreeSet<usize>>, BTreeSet<String>);
    let mut unchecked: BTreeMap<String, Unchecked> = BTreeMap::new();
    for (table, interactions) in tables {
        // The table's byte-checked columns, with the checks' weights.
        let mut checked: BTreeMap<usize, BTreeSet<String>> = BTreeMap::new();
        for i in interactions.iter().filter(|i| i.is_sender) {
            let elements = affine_elements(i);
            let range = if i.bus_id == BusId::AreBytes as u64 {
                0..elements.len()
            } else if i.bus_id == BusId::ByteAlu as u64 {
                1..elements.len()
            } else {
                continue;
            };
            let bus = BusId::try_from(i.bus_id).expect("a bus id");
            for e in &elements[range] {
                if let Some(column) = single(e) {
                    checked
                        .entry(column)
                        .or_default()
                        .insert(format!("{bus:?} at {:?}", i.multiplicity));
                }
            }
        }
        // Where the table receives a column from (not memory's own buses).
        let received_on = |column: usize| -> String {
            let buses: BTreeSet<String> = interactions
                .iter()
                .filter(|r| {
                    !r.is_sender
                        && r.bus_id != BusId::Memw as u64
                        && r.bus_id != BusId::Memory as u64
                })
                .filter(|r| affine_elements(r).iter().any(|e| single(e) == Some(column)))
                .map(|r| format!("{:?}", BusId::try_from(r.bus_id).expect("a bus id")))
                .collect();
            if buses.is_empty() {
                "nothing".to_string()
            } else {
                buses.into_iter().collect::<Vec<_>>().join(" + ")
            }
        };
        for i in interactions
            .iter()
            .filter(|i| i.bus_id == BusId::Memw as u64 && i.is_sender)
        {
            let elements = affine_elements(i);
            // (is_register, first value, first old value): a read carries
            // the eight old values first, a write none.
            let (is_register, value_at, old_at) = match elements.len() {
                24 => (8, 11, Some(0)),
                16 => (0, 3, None),
                other => panic!("{table}: a MEMW message of {other} elements"),
            };
            match &elements[is_register] {
                (1, terms) if terms.is_empty() => continue,
                (0, terms) if terms.is_empty() => {}
                other => panic!("{table}: a MEMW is_register of form {other:?}"),
            }
            let mut sources: BTreeSet<String> = BTreeSet::new();
            for k in 0..8 {
                let value = &elements[value_at + k];
                if old_at.is_some_and(|o| elements[o + k] == *value) {
                    continue;
                }
                let entry = unchecked.entry(table.clone()).or_default();
                match (value, single(value)) {
                    ((c, terms), _) if terms.is_empty() && *c < 256 => {
                        sources.insert("a constant byte".to_string());
                    }
                    (_, Some(column)) if checked.contains_key(&column) => {
                        sources.extend(checked[&column].iter().cloned());
                    }
                    (_, Some(column)) => {
                        entry
                            .0
                            .entry(received_on(column))
                            .or_default()
                            .insert(column);
                        sources.insert("unchecked".to_string());
                    }
                    ((c, terms), None) => {
                        entry.1.insert(format!("{c} {terms:?}"));
                        sources.insert("unchecked".to_string());
                    }
                }
            }
            if !sources.is_empty() {
                println!(
                    "RAM WRITE {table} at {:?}: {}",
                    i.multiplicity,
                    sources.into_iter().collect::<Vec<_>>().join(", ")
                );
            }
        }
        // The tokens a table puts on the memory bus itself (a receive there
        // is the new token, a send the old one consumed): `(is_register,
        // address low, address high, timestamp low, timestamp high, value)`.
        let consumed: Vec<(u64, Vec<(usize, u64)>)> = interactions
            .iter()
            .filter(|i| i.bus_id == BusId::Memory as u64 && i.is_sender)
            .map(|i| affine_elements(i)[5].clone())
            .collect();
        for i in interactions
            .iter()
            .filter(|i| i.bus_id == BusId::Memory as u64 && !i.is_sender)
        {
            let elements = affine_elements(i);
            assert_eq!(elements.len(), 6, "{table}: a memory token of 6 elements");
            match &elements[0] {
                (1, terms) if terms.is_empty() => continue,
                (0, terms) if terms.is_empty() => {}
                // A token whose domain is a column: a relay of the MEMW bus's
                // messages, whose senders the census above reads.
                _ => {
                    unchecked
                        .entry(table.clone())
                        .or_default()
                        .1
                        .insert("tokens relayed from MEMW messages".to_string());
                    continue;
                }
            }
            let value = &elements[5];
            let source = match (value, single(value)) {
                ((c, terms), _) if terms.is_empty() && *c < 256 => "a constant byte".to_string(),
                (_, Some(column)) if checked.contains_key(&column) => checked[&column]
                    .iter()
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(", "),
                _ if consumed.contains(value) => "the value of a token it consumes".to_string(),
                ((c, terms), _) => {
                    let entry = unchecked.entry(table.clone()).or_default();
                    match single(value) {
                        Some(column) => {
                            entry
                                .0
                                .entry(received_on(column))
                                .or_default()
                                .insert(column);
                        }
                        None => {
                            entry.1.insert(format!("token {c} {terms:?}"));
                        }
                    }
                    "unchecked".to_string()
                }
            };
            println!("RAM TOKEN {table} at {:?}: {source}", i.multiplicity);
        }
    }
    unchecked
        .into_iter()
        .filter(|(_, (columns, others))| !columns.is_empty() || !others.is_empty())
        .map(|(table, (columns, others))| {
            let mut parts: Vec<String> = columns
                .into_iter()
                .map(|(from, set)| {
                    let set: Vec<usize> = set.into_iter().collect();
                    format!("columns {} from {from}", column_ranges(&set))
                })
                .collect();
            parts.extend(others);
            (table, parts.join("; "))
        })
        .collect()
}

/// ★ Every RAM cell holds a byte, as a property of the AIRs: on the block
/// verifier's own AIR set, every value a MEMW sender writes to RAM is a
/// constant byte or a column the same table sends to the byte table, except
/// the pinned [`RAM_VALUES_WITHOUT_A_BYTE_CHECK`], each a value whose byte
/// range comes from elsewhere (a copy of a value already in RAM, a reply of a
/// table that checks it, or a difference of two bits). Readers rely on it with
/// no check of their own (ECREC's signature and hash bytes, ECSM's base point,
/// LOAD's result bytes), and MEMW checks no value. A new writer that puts an
/// unchecked value in RAM, or a writer that loses a byte check, fails here, to
/// be given a byte check or an argument before it lands.
#[cfg(feature = "parallel")]
#[test]
fn every_value_written_to_ram_is_byte_checked_or_a_pinned_exception() {
    let unchecked = ram_values_without_a_byte_check(&block_interactions());
    for (table, line) in &unchecked {
        println!("RAM UNCHECKED {table}: {line}");
    }
    let pinned: Vec<UncheckedValues> = RAM_VALUES_WITHOUT_A_BYTE_CHECK
        .iter()
        .map(|(t, line, _)| (t.to_string(), line.to_string()))
        .collect();
    assert_eq!(
        unchecked, pinned,
        "a RAM value without a byte check appeared or moved: byte-check it, or argue it here"
    );
}

/// [`every_value_written_to_ram_is_byte_checked_or_a_pinned_exception`]'s
/// allow-list: `(table, its unchecked RAM values, why each is a byte anyway)`.
#[cfg(feature = "parallel")]
const RAM_VALUES_WITHOUT_A_BYTE_CHECK: &[(&str, &str, &str)] = &[
    (
        "COPY",
        "columns 2..=9 from nothing",
        "VALUE, a copy: a memcpy or memmove row writes at T + 1 the bytes its source read \
         returned at T; a memset row writes at T the bytes it reads back at T + 1 from \
         dst − 8, which the dst = src + 8 constraint (with no wrap past 2^64) puts at a lower \
         address, so every chain of copies ends at a checked writer",
    ),
    (
        "ECREC",
        "columns 1327..=1390 from Ecdas; 0 [(9, 1), (10, 18446744069414584320), (1545, 2), (1546, 1)]",
        "the key XQ, YQ: the reply of the call's finishing ECDAS row (whose XR, YR are \
         byte-checked there), or under Z0 equal to B byte for byte (Z0·(Q − B)), B the second \
         chain's answer: the reply of its last ECDAS row (byte-checked there) or, when u2 = 1 \
         and no ECDAS row runs, R itself (the chain's seed send and answer receive cancel only \
         with XB = r and YB = yR byte for byte; r's bytes are read from RAM, yR's are checked \
         by ECREC's AreBytes lookups at OK + NQR); A (u1 = 1 included) reaches no written \
         value, only the finishing row's request; or zero on a bail, NQR or INF row \
         ((MU − OK + INF)·Q); the status MU − OK + NQR + 2·INF, all four bits with \
         OK ≤ MU, NQR only on a written row without OK (NQR·(1 − MU + OK)) and INF only on a \
         computed row (INF·(1 − OK + Z0), Z0 zero off one), so 2·INF on a computed row and \
         1 + NQR on a written row without OK: 0, 1 or 2",
    ),
    (
        "ECSM",
        "columns 8..=39 from Ecdas",
        "XR: the last ECDAS row's XR (byte-checked there) or, when the scalar is 1 and no \
         ECDAS row runs, the row's own start token, so XR = XG, the bytes it read from RAM",
    ),
    (
        "KECCAK",
        "columns 210..=409 from Keccak",
        "OUTPUT_STATE: the round chip's reply at round 24, every byte of which is the result \
         of a BYTE_ALU XOR lookup in its round row",
    ),
    (
        "MEMW",
        "tokens relayed from MEMW messages",
        "its new tokens carry the value of the MEMW message it receives (is_register a \
         column): the MEMW senders above are what the census reads",
    ),
    ("MEMW_A", "tokens relayed from MEMW messages", "as MEMW"),
];

/// The census refuses a new unchecked writer: a table that loses its values'
/// byte checks (STORE, or MEM_STORE on the memory bus, without its `ARE_BYTES`
/// lookups), and a fake RAM writer
/// added to a table (HINT writing a column it never range-checks), each make
/// [`every_value_written_to_ram_is_byte_checked_or_a_pinned_exception`]'s
/// census differ from the pin, naming the table; the real lists match it.
#[cfg(feature = "parallel")]
#[test]
fn an_unchecked_ram_writer_breaks_the_byte_census() {
    let real = block_interactions();
    let pinned: Vec<UncheckedValues> = RAM_VALUES_WITHOUT_A_BYTE_CHECK
        .iter()
        .map(|(t, line, _)| (t.to_string(), line.to_string()))
        .collect();
    assert_eq!(ram_values_without_a_byte_check(&real), pinned, "control");
    let edited = |table: &str, edit: &dyn Fn(&mut Vec<BusInteraction>)| {
        let mut tables = real.clone();
        let (_, list) = tables
            .iter_mut()
            .find(|(t, _)| t == table)
            .expect("the table is in the block");
        edit(list);
        let census = ram_values_without_a_byte_check(&tables);
        assert_ne!(census, pinned, "{table}: the census missed the edit");
        assert!(
            census.iter().any(|(t, _)| t == table),
            "{table}: the census does not name it: {census:?}"
        );
    };
    // STORE without its byte checks.
    edited("STORE", &|list| {
        let before = list.len();
        list.retain(|i| !(i.bus_id == BusId::AreBytes as u64 && i.is_sender));
        assert!(list.len() < before, "STORE has ARE_BYTES lookups to drop");
    });
    // MEM_STORE, which writes its tokens on the memory bus itself, without
    // its byte checks.
    edited("MEM_STORE", &|list| {
        let before = list.len();
        list.retain(|i| !(i.bus_id == BusId::AreBytes as u64 && i.is_sender));
        assert!(
            list.len() < before,
            "MEM_STORE has ARE_BYTES lookups to drop"
        );
    });
    // HINT with a fake RAM write, at its own writes' weight, whose first value
    // is a column no lookup checks (the other elements constant 0).
    edited("HINT", &|list| {
        let weight = list
            .iter()
            .find(|i| i.bus_id == BusId::Memw as u64 && i.is_sender)
            .expect("a HINT write")
            .multiplicity
            .clone();
        let values = (0..16)
            .map(|k| {
                if k == 3 {
                    BusValue::column(100_000)
                } else {
                    BusValue::constant(0)
                }
            })
            .collect();
        list.push(BusInteraction::sender(BusId::Memw, weight, values));
    });
}
