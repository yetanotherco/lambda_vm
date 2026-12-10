//! BSWAP64 (`tables::bswap64`) on hand-built rows, read as a verifier reads
//! them on the word format's bench (`tables::word_memory_tests`): the CPU's
//! calls and the register file's updates of x10 are the verifier's. Every
//! honest call balances; each forgery is refused, and where a check is named,
//! a control with that check taken out accepts it.

use stark::lookup::{BusInteraction, BusValue, Multiplicity};

use super::*;
use crate::tables::types::FE;
use crate::tables::word_memory_tests::{Bench, Piece, Table, constraint_values, table, verdict};

fn core_eval(row: &[FE]) -> Vec<FE> {
    constraint_values(&Bswap64Constraints, row)
}

/// `x` with its bytes reversed, and its two 32-bit words.
fn words(x: u64) -> [u64; 2] {
    [x & 0xFFFF_FFFF, x >> 32]
}

/// A bench: BSWAP64's rows (`rows`, laid out then `cells` edited), the CPU's
/// calls at `calls` and the register file's x10 updates `(old, new, T)`.
struct Scene {
    rows: Vec<Bswap64Operation>,
    cells: Vec<(usize, usize, u64)>,
    calls: Vec<u64>,
    updates: Vec<([u64; 2], [u64; 2], u64)>,
    interactions: Vec<BusInteraction>,
    constraints: bool,
}

impl Scene {
    /// The honest scene of `ops`: one row, one CPU call and one register
    /// update each, x10 left reversed.
    fn of(ops: &[Bswap64Operation]) -> Self {
        Scene {
            rows: ops.to_vec(),
            cells: Vec::new(),
            calls: ops.iter().map(|o| o.timestamp).collect(),
            updates: ops
                .iter()
                .map(|o| (words(o.value), words(o.value.swap_bytes()), o.timestamp))
                .collect(),
            interactions: bus_interactions(),
            constraints: true,
        }
    }

    fn bench(&self) -> Bench {
        let mut core = try_generate_bswap64_trace_as(
            &self.rows,
            self.rows.len().next_power_of_two().max(4),
            TraceForm::Wide,
        )
        .expect("the rows fit");
        for &(row, col, value) in &self.cells {
            core.main_table.set(row, col, FE::from(value));
        }
        let mut pieces = vec![Piece {
            name: format!("{NAME}[0]"),
            interactions: self.interactions.clone(),
            trace: core,
            preprocessed: Vec::new(),
            constraints: self
                .constraints
                .then_some(core_eval as fn(&[FE]) -> Vec<FE>),
        }];
        let calls = table(self.calls.len(), 2, |t, r| {
            t.main_table.set(r, 0, FE::from(self.calls[r]));
            t.main_table.set(r, 1, FE::one());
        });
        pieces.push(truth(
            "CPU",
            vec![BusInteraction::sender(
                BusId::Ecall,
                Multiplicity::Column(1),
                vec![
                    column(0),
                    BusValue::constant(0),
                    BusValue::constant(BSWAP64_SYSCALL_NUMBER & 0xFFFF_FFFF),
                    BusValue::constant(BSWAP64_SYSCALL_NUMBER >> 32),
                ],
            )],
            calls,
        ));
        // The register file: x10 from `old` to `new` at `T`, one message.
        let file = table(self.updates.len(), 6, |t, r| {
            let (old, new, ts) = self.updates[r];
            for (c, v) in [old[0], old[1], new[0], new[1], ts, 1]
                .into_iter()
                .enumerate()
            {
                t.main_table.set(r, c, FE::from(v));
            }
        });
        let zeros = || std::iter::repeat_n(BusValue::constant(0), 6);
        let mut tuple = vec![column(0), column(1)];
        tuple.extend(zeros());
        tuple.extend([
            BusValue::constant(1),
            BusValue::constant(2 * REGISTER),
            BusValue::constant(0),
            column(2),
            column(3),
        ]);
        tuple.extend(zeros());
        tuple.extend([
            column(4),
            BusValue::constant(0),
            BusValue::constant(1),
            BusValue::constant(0),
            BusValue::constant(0),
        ]);
        pieces.push(truth(
            "REGS",
            vec![BusInteraction::receiver(
                BusId::Memw,
                Multiplicity::Column(5),
                tuple,
            )],
            file,
        ));
        Bench { pieces }
    }
}

/// A table whose every column is the verifier's.
fn truth(name: &str, interactions: Vec<BusInteraction>, trace: Table) -> Piece {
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

/// Four calls: distinct bytes, zero, all ones, one byte.
fn honest_ops() -> Vec<Bswap64Operation> {
    [0x0123_4567_89ab_cdef, 0, u64::MAX, 0xff]
        .into_iter()
        .enumerate()
        .map(|(k, value)| Bswap64Operation {
            timestamp: 8 * (k as u64 + 1),
            value,
        })
        .collect()
}

/// Every honest call balances, constraints and lookups included.
fn bs_honest_calls_balance() {
    let v = verdict(&Scene::of(&honest_ops()).bench());
    assert!(v.accepted(), "{v:?}");
}

/// A row whose output is not the swap of x10's old value: an input byte
/// changed is a different old value (the register's token is not consumed)
/// and a different output (no one produces it); refused on `Memw` alone.
fn bs_a_changed_byte_is_refused() {
    for byte in 0..8 {
        let mut scene = Scene::of(&honest_ops());
        let b = honest_ops()[0].value.to_le_bytes()[byte];
        scene.cells.push((0, cols::B + byte, u64::from(b ^ 0x10)));
        let v = verdict(&scene.bench());
        assert!(v.refused_only_on(BusId::Memw), "byte {byte}: {v:?}");
    }
}

/// The register file says x10 becomes a value that is not the swap (a
/// forger's output with an honest row): refused on `Memw`.
fn bs_a_wrong_output_is_refused() {
    let mut scene = Scene::of(&honest_ops());
    let (old, _, ts) = scene.updates[0];
    let forged = honest_ops()[0].value.swap_bytes() ^ 1;
    scene.updates[0] = (old, words(forged), ts);
    let v = verdict(&scene.bench());
    assert!(v.refused_only_on(BusId::Memw), "{v:?}");
}

/// ★ The byte lookups are load-bearing: bytes that are not bytes (`b0 + 256`,
/// `b1 − 1`) keep the old low word and move the new high word, so x10 would
/// leave with a value that is not the swap. Refused by the lookups alone; a
/// control without them (the register file agreeing on the forged value)
/// accepts it.
fn bs_the_bytes_are_checked() {
    let op = honest_ops()[0];
    let b = op.value.to_le_bytes();
    let mut scene = Scene::of(&[op]);
    scene.cells.push((0, cols::B, u64::from(b[0]) + 256));
    scene.cells.push((0, cols::B + 1, u64::from(b[1]) - 1));
    // The new high word `b3 + 2^8·b2 + 2^16·b1 + 2^24·b0` moves by
    // `2^32 − 2^16`: no 32-bit word, whatever a forger hopes x10 holds.
    let honest = words(op.value.swap_bytes());
    let forged_hi = honest[1] + (1 << 32) - (1 << 16);
    scene.updates[0] = (words(op.value), [honest[0], forged_hi], op.timestamp);
    let v = verdict(&scene.bench());
    assert!(!v.accepted());
    assert!(v.left.is_empty() && v.broken.is_empty(), "{v:?}");
    assert!(
        v.unanswered
            .iter()
            .all(|(bus, _)| *bus == u64::from(BusId::AreBytes)),
        "{v:?}"
    );
    let without: Vec<BusInteraction> = bus_interactions()
        .into_iter()
        .filter(|bi| bi.bus_id != u64::from(BusId::AreBytes))
        .collect();
    scene.interactions = without;
    let v = verdict(&scene.bench());
    assert!(v.accepted(), "control: {v:?}");
}

/// A call with no row leaves the CPU's call and the register update
/// unmatched.
fn bs_a_missing_row_is_refused() {
    let mut scene = Scene::of(&honest_ops());
    scene.rows.remove(2);
    let v = verdict(&scene.bench());
    assert!(!v.accepted());
    assert!(!v.left_on(BusId::Ecall).is_empty(), "{v:?}");
    assert!(!v.left_on(BusId::Memw).is_empty(), "{v:?}");
}

/// A row with no call (an extra active row, its register update honest) has
/// no `Ecall` sender: refused on `Ecall` alone.
fn bs_an_extra_row_is_refused() {
    let mut scene = Scene::of(&honest_ops());
    let extra = Bswap64Operation {
        timestamp: 100,
        value: 0x55aa,
    };
    scene.rows.push(extra);
    scene.updates.push((
        words(extra.value),
        words(extra.value.swap_bytes()),
        extra.timestamp,
    ));
    let v = verdict(&scene.bench());
    assert!(v.refused_only_on(BusId::Ecall), "{v:?}");
}

/// ★ `A` a bit: a row counted twice (`A = 2`) against two calls and two
/// updates balances, and only the constraint refuses it; a control without
/// the constraint accepts it.
fn bs_the_active_flag_is_a_bit() {
    let op = honest_ops()[0];
    let mut scene = Scene::of(&[op]);
    scene.calls.push(op.timestamp);
    scene.updates.push(scene.updates[0]);
    scene.cells.push((0, cols::A, 2));
    let v = verdict(&scene.bench());
    assert!(!v.accepted());
    assert!(v.left.is_empty() && v.unanswered.is_empty(), "{v:?}");
    assert_eq!(v.broken.len(), 1, "{v:?}");
    scene.constraints = false;
    assert!(verdict(&scene.bench()).accepted(), "control");
}

/// x10's order: two calls in a row, the second's old value the first's
/// output. A second row that swaps x10's value from before the first call
/// (a stale token) is refused on `Memw`.
fn bs_x10_is_taken_in_order() {
    let x = 0x0123_4567_89ab_cdefu64;
    let ops = [
        Bswap64Operation {
            timestamp: 8,
            value: x,
        },
        Bswap64Operation {
            timestamp: 16,
            value: x.swap_bytes(),
        },
    ];
    let v = verdict(&Scene::of(&ops).bench());
    assert!(v.accepted(), "{v:?}");
    let mut stale = Scene::of(&ops);
    stale.rows[1].value = x;
    let v = verdict(&stale.bench());
    assert!(v.refused_only_on(BusId::Memw), "{v:?}");
}

/// A padding row sends and receives nothing.
fn bs_padding_rows_are_inert() {
    let scene = Scene::of(&[]);
    let v = verdict(&scene.bench());
    assert!(v.accepted(), "{v:?}");
}

/// The counts the module states.
fn bs_counts() {
    assert_eq!(cols::NUM_COLUMNS, 10);
    assert_eq!(bus_interactions().len(), NUM_INTERACTIONS);
    assert_eq!(Bswap64Constraints.meta().len(), 1);
    let op = honest_ops()[0];
    let b = op.value.to_le_bytes();
    for (k, lookup) in bitwise_ops(&op).iter().enumerate() {
        assert_eq!((lookup.x, lookup.y), (b[2 * k], b[2 * k + 1]));
    }
}

#[test]
fn bswap64_rules_hold() {
    crate::tables::run_cases!(
        bs_honest_calls_balance,
        bs_a_changed_byte_is_refused,
        bs_a_wrong_output_is_refused,
        bs_the_bytes_are_checked,
        bs_a_missing_row_is_refused,
        bs_an_extra_row_is_refused,
        bs_the_active_flag_is_a_bit,
        bs_x10_is_taken_in_order,
        bs_padding_rows_are_inert,
        bs_counts,
    );
}

/// Honest rows for the word format's census (`word_memory_tests`): the four
/// calls' rows and a padding row.
pub(in crate::tables) fn census_rows() -> Vec<Vec<FE>> {
    let ops = honest_ops();
    let t = try_generate_bswap64_trace_as(&ops, 8, TraceForm::Wide).expect("the rows fit");
    (0..=ops.len())
        .map(|r| (0..cols::NUM_COLUMNS).map(|c| *t.get_main(r, c)).collect())
        .collect()
}
