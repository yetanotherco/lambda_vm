//! ARITH256_WIDE (`tables::arith256_wide`) on hand-built rows and on the word
//! format's bench: every honest row holds, and each check is shown
//! load-bearing by a forgery it alone refuses, with its mutant accepting it.

use std::collections::HashMap;

use num_bigint::BigUint;
use num_traits::One;
use stark::constraints::builder::ConstraintSet;
use stark::lookup::{BusInteraction, Multiplicity};

use executor::arith::{ARITH256_WIDE_SYSCALL_NUMBER, U256, WideCall, muladd256};

use super::*;
use crate::tables::arith256::tests::{
    DATA, Rng, TS, big, call_bench, fe, is_half_of, limbs_of, of_big, without,
};
use crate::tables::bitwise::{BitwiseOperation, BitwiseOperationType};
use crate::tables::gpack::TraceForm;
use crate::tables::memw_w::cols as mw;
use crate::tables::types::{BusId, FE};
use crate::tables::word_memory_tests::{Table, constraint_values, multiplicity, verdict};

const AC: u64 = DATA + 0x100;
const AE: u64 = DATA + 0x200;
const AX: u64 = DATA + 0x300;
const AY: u64 = DATA + 0x400;

fn op_at([x, y, c, e]: [U256; 4], [ac, ae, ax, ay]: [u64; 4]) -> Arith256WideOperation {
    let (lo, hi) = muladd256(&x, &y, &c, &e);
    Arith256WideOperation {
        timestamp: TS,
        addr_c: ac,
        addr_e: ae,
        addr_x: ax,
        addr_y: ay,
        call: WideCall { x, y, c, e, lo, hi },
    }
}

fn op(v: [U256; 4]) -> Arith256WideOperation {
    op_at(v, [AC, AE, AX, AY])
}

fn honest_ops(n: usize, seed: u64) -> Vec<Arith256WideOperation> {
    let max = [u64::MAX; 4];
    let mut out = vec![
        op([max, max, max, max]),
        op([[0; 4], [0; 4], [0; 4], [0; 4]]),
        op([max, [0; 4], max, max]),
        op([[1, 0, 0, 0], max, [0; 4], [0; 4]]),
    ];
    let mut rng = Rng(seed);
    for _ in 0..n {
        out.push(op([rng.value(), rng.value(), rng.value(), rng.value()]));
    }
    out
}

fn row_of(ops: &[Arith256WideOperation], r: usize) -> Vec<FE> {
    let t = generate_arith256_wide_trace(ops);
    (0..cols::NUM_COLUMNS).map(|c| *t.get_main(r, c)).collect()
}

pub(in crate::tables) fn census_rows() -> Vec<Vec<FE>> {
    let ops = honest_ops(16, 0x37a2);
    let trace = generate_arith256_wide_trace(&ops);
    (0..ops.len())
        .map(|r| {
            (0..cols::NUM_COLUMNS)
                .map(|c| *trace.get_main(r, c))
                .collect()
        })
        .collect()
}

pub(in crate::tables) fn wide_constraints(row: &[FE]) -> Vec<FE> {
    constraint_values(&Arith256WideConstraints, row)
}

fn failing(row: &[FE]) -> Vec<usize> {
    wide_constraints(row)
        .iter()
        .enumerate()
        .filter(|(_, v)| **v != FE::zero())
        .map(|(i, _)| i)
        .collect()
}

/// The first range lookup of `row` its table does not answer, if any.
fn unanswered(interactions: &[BusInteraction], row: &[FE]) -> Option<String> {
    let g = |c: usize| row[c];
    for (i, bi) in interactions.iter().enumerate() {
        if multiplicity(&bi.multiplicity, &g) == FE::zero() {
            continue;
        }
        let v: Vec<u64> = bi
            .values
            .iter()
            .flat_map(|v| v.combine_from(g))
            .map(|x: FE| x.canonical_u64())
            .collect();
        let bad = match bi.bus_id {
            b if b == u64::from(BusId::IsHalfword) => v[0] >= 1 << 16,
            b if b == u64::from(BusId::AreBytes) => v.iter().any(|&x| x >= 256),
            _ => false,
        };
        if bad {
            return Some(format!("interaction {i}"));
        }
    }
    None
}

fn refusal(interactions: &[BusInteraction], row: &[FE]) -> Option<String> {
    let f = failing(row);
    if !f.is_empty() {
        return Some(format!("constraints {f:?}"));
    }
    unanswered(interactions, row)
}

fn accepted_without(skip: &[usize], row: &[FE]) -> bool {
    constraint_values(&Arith256WideMutant(skip.to_vec()), row)
        .iter()
        .all(|v| *v == FE::zero())
        && unanswered(&bus_interactions(), row).is_none()
}

/// A row from its limbs, the carries the integer chain's (`put` `None`) or
/// solved in the field and laid out by `put`.
fn row_from(base: &[FE], l: &WideLimbs, put: Option<&dyn Fn(FE) -> (FE, FE)>) -> Vec<FE> {
    let mut row = base.to_vec();
    for (start, v) in [
        (cols::X, &l.x),
        (cols::Y, &l.y),
        (cols::C, &l.c),
        (cols::E, &l.e),
        (cols::L, &l.l),
        (cols::H, &l.h),
    ] {
        for (k, &x) in v.iter().enumerate() {
            row[start + k] = fe(x);
        }
    }
    match put {
        None => {
            let (carries, _) = l.carries();
            for (k, &c) in carries.iter().enumerate() {
                let (lo, hi) = split_carry(c);
                row[cols::LO + k] = FE::from(lo);
                row[cols::HI + k] = fe(hi);
            }
        }
        Some(put) => {
            let inv = FE::from(1u64 << 16).inv().expect("invertible");
            let mut c = FE::zero();
            for (k, &s) in l.terms().iter().take(CARRIES).enumerate() {
                c = (c + fe(s)) * inv;
                let (lo, hi) = put(c);
                row[cols::LO + k] = lo;
                row[cols::HI + k] = hi;
            }
        }
    }
    row
}

#[test]
fn the_shape_is_counted() {
    assert_eq!(cols::NUM_COLUMNS, 169);
    assert_eq!(Arith256WideConstraints.meta().len(), NUM_CONSTRAINTS);
    assert_eq!(NUM_CONSTRAINTS, 33);
    assert_eq!(Arith256WideConstraints.max_degree(), 2);
    let bi = bus_interactions();
    assert_eq!(bi.len(), 164);
    let count = |bus: BusId| bi.iter().filter(|b| b.bus_id == u64::from(bus)).count();
    assert_eq!(count(BusId::Ecall), 1);
    assert_eq!(count(BusId::Memw), 4);
    assert_eq!(count(BusId::MemWordMsg), 16);
    assert_eq!(count(BusId::IsHalfword), 127);
    assert_eq!(count(BusId::AreBytes), 16);
    assert!(
        bi.iter()
            .all(|b| b.multiplicity == Multiplicity::Column(cols::MU))
    );
}

/// ★ Every constraint holds on honest rows (random operands, all ones, zero)
/// and padding rows; every carry is its integer chain, exact, in `[0, 2^21)`;
/// the checked fill takes them, wide and packed alike; the BITWISE lookups
/// listed are the table's sends.
#[test]
fn every_honest_row_holds() {
    let ops = honest_ops(2000, 17);
    let t = generate_arith256_wide_trace(&ops);
    for r in 0..t.num_rows() {
        let row: Vec<FE> = (0..cols::NUM_COLUMNS).map(|c| *t.get_main(r, c)).collect();
        assert_eq!(refusal(&bus_interactions(), &row), None, "row {r}");
        if r >= ops.len() {
            assert!(row.iter().all(|v| *v == FE::zero()));
        }
    }
    for p in &ops {
        let (carries, exact) = WideLimbs::of(p).carries();
        assert!(exact, "{p:?}");
        assert!(carries.iter().all(|&c| (0..1 << 21).contains(&c)), "{p:?}");
        assert_eq!(row_problem(p), None);
    }
    let narrow =
        try_generate_arith256_wide_trace_as(&ops, t.num_rows(), TraceForm::Narrow).unwrap();
    let cell = |t: &Table, r: usize, c: usize| match t.narrow_main() {
        Some(p) => p.column(c).into_iter().nth(r).unwrap(),
        None => t.get_main(r, c).canonical_u64(),
    };
    for r in [0, 1, ops.len() - 1, t.num_rows() - 1] {
        for c in 0..cols::NUM_COLUMNS {
            assert_eq!(cell(&narrow, r, c), cell(&t, r, c), "row {r} column {c}");
        }
    }

    let mut sent: HashMap<BitwiseOperation, u64> = HashMap::new();
    for r in 0..ops.len() {
        let g = |c: usize| *t.get_main(r, c);
        for bi in bus_interactions() {
            let is_half = bi.bus_id == u64::from(BusId::IsHalfword);
            if !is_half && bi.bus_id != u64::from(BusId::AreBytes) {
                continue;
            }
            let v: Vec<u64> = bi
                .values
                .iter()
                .flat_map(|v| v.combine_from(g))
                .map(|x: FE| x.canonical_u64())
                .collect();
            let l = if is_half {
                BitwiseOperation::halfword(
                    BitwiseOperationType::IsHalf,
                    v[0] as u8,
                    (v[0] >> 8) as u8,
                )
            } else {
                BitwiseOperation::byte_op(BitwiseOperationType::AreBytes, v[0] as u8, v[1] as u8)
            };
            *sent.entry(l).or_default() += 1;
        }
    }
    let mut counted: HashMap<BitwiseOperation, u64> = HashMap::new();
    for p in &ops {
        for l in bitwise_ops(p) {
            *counted.entry(l).or_default() += 1;
        }
    }
    assert_eq!(sent, counted);
}

/// ★ A wrong low half `L + 1`, the high half `H + δ` with `δ·2^256 ≡ −1`
/// modulo the field's prime (so the integer total is a nonzero multiple of
/// it), the carries solved in the field: every constraint holds; laid out
/// with `HI = 0` the `LO` checks refuse it, with `LO = 0` the `HI` checks;
/// without them (the controls), accepted.
#[test]
fn a_wrong_sum_solved_in_the_field_is_refused_by_the_carry_checks() {
    const PRIME: u64 = 0xFFFF_FFFF_0000_0001;
    // H small, so H + δ stays below 2^256.
    let p = op([
        [0xDEAD_BEEF, 7, 0, 0],
        [0x1234_5678, 3, 0, 0],
        [5; 4],
        [9; 4],
    ]);
    let base = row_of(&[p], 0);
    let two_256 = (BigUint::one() << 256u32) % BigUint::from(PRIME);
    let inv = FE::from(two_256.to_u64_digits()[0])
        .inv()
        .expect("invertible");
    let delta = BigUint::from(((FE::zero() - FE::one()) * inv).canonical_u64());
    let mut l = WideLimbs::of(&p);
    l.l = limbs_of(&(big(&p.call.lo) + BigUint::one()), LIMBS)
        .try_into()
        .unwrap();
    l.h = limbs_of(&(big(&p.call.hi) + delta), LIMBS)
        .try_into()
        .unwrap();
    assert!(!l.carries().1);
    let offset = fe(CARRY_OFFSET);
    let all = bus_interactions();

    let lo_row = row_from(&base, &l, Some(&|c| (c + offset, FE::zero())));
    assert!(failing(&lo_row).is_empty());
    assert!(refusal(&all, &lo_row).is_some());
    let lo_checks: Vec<usize> = (cols::LO..cols::LO + CARRIES).collect();
    let control = without(&all, |bi| lo_checks.iter().any(|&c| is_half_of(c)(bi)));
    assert_eq!(refusal(&control, &lo_row), None, "the control");

    let inv16 = FE::from(1u64 << 16).inv().expect("invertible");
    let hi_row = row_from(&base, &l, Some(&|c| (FE::zero(), (c + offset) * inv16)));
    assert!(failing(&hi_row).is_empty());
    assert!(refusal(&all, &hi_row).is_some());
    let control = without(&all, |bi| bi.bus_id == u64::from(BusId::AreBytes));
    assert_eq!(refusal(&control, &hi_row), None, "the control");
}

/// ★ The high half's top limb is held by the closing identity alone: `H_15`
/// one more (every limb in range, every carry below the top its honest one)
/// is refused only by the identity at position 31; its mutant accepts.
#[test]
fn the_top_limb_is_held_by_the_closing_identity() {
    let p = op([[3, 0, 0, 1 << 40], [5, 0, 0, 1 << 40], [0; 4], [0; 4]]);
    let base = row_of(&[p], 0);
    let honest = WideLimbs::of(&p);
    assert!(honest.h[LIMBS - 1] < 0xFFFF);
    let mut forged = honest.clone();
    forged.h[LIMBS - 1] += 1;
    let mut row = row_from(&base, &honest, None);
    row[cols::H + LIMBS - 1] = fe(forged.h[LIMBS - 1]);
    let top = IDENTITY + POSITIONS - 1;
    assert_eq!(
        refusal(&bus_interactions(), &row),
        Some(format!("constraints [{top}]"))
    );
    assert!(accepted_without(&[top], &row), "the mutant");
}

/// ★ Every carry identity reads its two carries: `LO_k + 1` breaks exactly
/// identities `k` and `k + 1`; `C_k` moved by ±1 or ±2^22 and re-split passes
/// every check and is refused by those two alone.
#[test]
fn each_carry_identity_reads_its_two_carries() {
    let all = bus_interactions();
    for p in &honest_ops(2, 5)[..3] {
        let row = row_of(&[*p], 0);
        let (carries, _) = WideLimbs::of(p).carries();
        for k in 0..CARRIES {
            let at = IDENTITY + k;
            let mut bumped = row.clone();
            bumped[cols::LO + k] += FE::one();
            assert_eq!(failing(&bumped), vec![at, at + 1], "carry {k}");
            for d in [1i64, -1, 1 << 22, -(1 << 22)] {
                let (lo, hi) = split_carry(carries[k] + d);
                let mut moved = row.clone();
                moved[cols::LO + k] = FE::from(lo);
                moved[cols::HI + k] = fe(hi);
                assert_eq!(
                    refusal(&all, &moved),
                    Some(format!("constraints [{at}, {}]", at + 1)),
                    "carry {k} {d:+}"
                );
            }
        }
    }
}

/// ★ A limb split out of its range (limb `2k` by `+2^16`, `2k + 1` by `−1`:
/// the same word, the same integer), on `X` and on `L`: refused only by the
/// moved limb's `IS_HALF`; without it, accepted.
#[test]
fn a_limb_split_out_of_range_is_refused_by_its_check() {
    let w = 0x0123_4567_89AB_CDEF;
    let p = op([[w, 2 * w, 3, w], [5 * w, 6, 7 * w, 8], [9 * w; 4], [10; 4]]);
    let base = row_of(&[p], 0);
    let all = bus_interactions();
    for start in [cols::X, cols::L] {
        let mut l = WideLimbs::of(&p);
        let v = if start == cols::X { &mut l.x } else { &mut l.l };
        let k = (0..LIMBS / 2)
            .find(|&k| v[2 * k + 1] > 0)
            .expect("a nonzero high limb");
        v[2 * k] += 1 << 16;
        v[2 * k + 1] -= 1;
        assert!(l.carries().1);
        let row = row_from(&base, &l, None);
        assert!(refusal(&all, &row).is_some_and(|w| w.starts_with("interaction")));
        let control = without(&all, is_half_of(start + 2 * k));
        assert_eq!(refusal(&control, &row), None, "the control");
    }
}

/// `MU = 2` is refused by `MU`'s bit rule.
#[test]
fn mu_is_a_bit() {
    let mut row = row_of(&honest_ops(0, 1), 0);
    row[cols::MU] = FE::from(2u64);
    assert!(failing(&row).contains(&0));
}

/// The bench of one call: its row, the MEMW_W rows of its messages on a page
/// holding `C`, `E`, `X`, `Y` at their addresses, its registers.
fn bench(
    p: &Arith256WideOperation,
    values_at: &[(u64, U256)],
) -> crate::tables::word_memory_tests::Bench {
    let mut data = vec![0u8; 0x1000];
    for (a, v) in values_at {
        let off = (a - DATA) as usize;
        for (w, limb) in v.iter().enumerate() {
            data[off + 8 * w..off + 8 * w + 8].copy_from_slice(&limb.to_le_bytes());
        }
    }
    let page = crate::tables::page::PageConfig::with_data(DATA, data);
    bench_on(
        p,
        page,
        generate_arith256_wide_trace(&[*p]),
        ARITH256_WIDE_SYSCALL_NUMBER,
    )
}

/// The bench of `p`'s call on `page`, with the table's trace `trace` (its row
/// 0's messages replayed) and the CPU's call of `syscall` at [`TS`].
fn bench_on(
    p: &Arith256WideOperation,
    page: crate::tables::page::PageConfig,
    trace: Table,
    syscall: u64,
) -> crate::tables::word_memory_tests::Bench {
    let regs = [
        (12u64, p.addr_x, TS),
        (13, p.addr_y, TS + 1),
        (10, p.addr_c, TS + 2),
        (11, p.addr_e, TS + 2),
    ];
    call_bench(
        NAME,
        trace,
        bus_interactions(),
        wide_constraints,
        page,
        &regs,
        syscall,
    )
}

/// ★ The call binds one row to the CPU's one multiply-add at `T` (the
/// `Ecall` receive), against a fixed CPU dispatch, as the divide table's
/// test does for its own:
/// - the row dropped (a padding row, the register file's four reads gone
///   with it): the CPU's call is unanswered, refused on the Ecall bus alone;
///   control: the same bench with the CPU making no call, accepted;
/// - the row twice: refused, the Ecall bus among the refusing buses;
/// - the CPU's call numbered as the divide's instead: refused on the Ecall
///   bus alone.
#[test]
fn the_ecall_binds_one_row_to_the_cpus_multiply_add() {
    use crate::tables::arith256::tests::{cpu, regs};
    use executor::arith::ARITH256_DIV_SYSCALL_NUMBER;
    let (x, y, c, e) = ([1, 2, 3, 4], [5, 6, 7, 8], [9; 4], [10; 4]);
    let p = op_at([x, y, c, e], [AC, AE, AX, AY]);
    let values = [(AC, c), (AE, e), (AX, x), (AY, y)];
    assert!(verdict(&bench(&p, &values)).accepted(), "the honest call");
    let page = |values: &[(u64, U256)]| {
        let mut data = vec![0u8; 0x1000];
        for (a, v) in values {
            let off = (a - DATA) as usize;
            for (w, limb) in v.iter().enumerate() {
                data[off + 8 * w..off + 8 * w + 8].copy_from_slice(&limb.to_le_bytes());
            }
        }
        crate::tables::page::PageConfig::with_data(DATA, data)
    };

    let mut padding = generate_arith256_wide_trace(&[p]);
    for col in 0..cols::NUM_COLUMNS {
        padding.main_table.set(0, col, FE::zero());
    }
    let mut dropped = bench_on(&p, page(&values), padding, ARITH256_WIDE_SYSCALL_NUMBER);
    let file = dropped.piece_mut("REGS");
    for r in 0..file.trace.num_rows() {
        file.trace.main_table.set(r, regs::MU, FE::zero());
    }
    let v = verdict(&dropped);
    assert!(v.refused_only_on(BusId::Ecall), "the row dropped: {v:?}");
    // The CPU's columns are the verifier's (preprocessed): its dispatch
    // changed on both sides.
    let cpu_piece = dropped.piece_mut("CPU");
    cpu_piece.trace.main_table.set(0, cpu::MU, FE::zero());
    cpu_piece.preprocessed[cpu::MU][0] = FE::zero();
    let v = verdict(&dropped);
    assert!(v.accepted(), "the control, no call made: {v:?}");

    let twice = bench_on(
        &p,
        page(&values),
        generate_arith256_wide_trace(&[p, p]),
        ARITH256_WIDE_SYSCALL_NUMBER,
    );
    let v = verdict(&twice);
    assert!(!v.accepted(), "the row twice: {v:?}");
    assert_eq!(v.left_on(BusId::Ecall).len(), 1, "the row twice: {v:?}");

    let other = bench_on(
        &p,
        page(&values),
        generate_arith256_wide_trace(&[p]),
        ARITH256_DIV_SYSCALL_NUMBER,
    );
    let v = verdict(&other);
    assert!(
        v.refused_only_on(BusId::Ecall),
        "the divide's number: {v:?}"
    );
}

/// ★ An honest call is accepted on the bench (sixteen word messages:
/// `X`'s at `T`, `Y`'s at `T + 1`, `C`'s and `E`'s at `T + 2`), and so with
/// `X = Y`, `X = C`, `Y = E`.
#[test]
fn an_honest_call_is_accepted_with_aliased_inputs() {
    let (x, y, c, e) = ([1, 2, 3, 4], [5, 6, 7, 8], [9; 4], [10; 4]);
    for (v, at) in [
        ([x, y, c, e], [AC, AE, AX, AY]),
        ([x, x, c, e], [AC, AE, AX, AX]),
        ([c, y, c, e], [AC, AE, AC, AY]),
        ([x, e, c, e], [AC, AE, AX, AE]),
    ] {
        let p = op_at(v, at);
        let values = [(at[0], v[2]), (at[1], v[3]), (at[2], v[0]), (at[3], v[1])];
        let b = bench(&p, &values);
        let verdict = verdict(&b);
        assert!(verdict.accepted(), "{at:x?}: {verdict:?}");
        let active = (0..b.piece("MEMW_W").trace.num_rows())
            .filter(|&r| b.get("MEMW_W", r, mw::MU_ACCESS) != FE::zero())
            .count();
        assert_eq!(active, 16);
    }
}

/// ★ `C`'s messages carry the row's limbs: a row whose `C` (and so `L`) is
/// not memory's is refused on the word bus alone.
#[test]
fn the_c_messages_carry_the_rows_limbs() {
    let (x, y, c, e) = ([1, 2, 3, 4], [5, 6, 7, 8], [9; 4], [10; 4]);
    let p = op([x, y, [9, 9, 9, 8], e]);
    let v = verdict(&bench(&p, &[(AC, c), (AE, e), (AX, x), (AY, y)]));
    assert!(v.refused_only_on(BusId::MemWord), "{v:?}");
}

/// ★ The census takes ARITH256_WIDE and refuses it with any one of the 32
/// `IS_HALF` checks on the written words' limbs (`L`, `H`) taken out. (Read
/// words' limb checks hold the identity's integer argument instead.)
#[test]
fn every_written_limb_is_held_by_the_census() {
    let name = format!("{NAME}[0]");
    let eval = Some((wide_constraints as fn(&[FE]) -> Vec<FE>, cols::NUM_COLUMNS));
    let honest = bus_interactions();
    super::super::word_memory_tests::census_table_with(&name, &honest, 0, eval)
        .unwrap_or_else(|e| panic!("{e}"));
    let mut refused = 0;
    for start in [cols::L, cols::H] {
        for c in start..start + LIMBS {
            let mutant = without(&honest, is_half_of(c));
            assert!(
                super::super::word_memory_tests::census_table_with(&name, &mutant, 0, eval)
                    .is_err(),
                "limb column {c} unchecked: the census passed"
            );
            refused += 1;
        }
    }
    assert_eq!(refused, 32);
}

/// The executor's answer at the edges, as the table holds it.
#[test]
fn the_edges_hold() {
    let max = [u64::MAX; 4];
    let p = op([max, max, max, max]);
    assert_eq!((p.call.lo, p.call.hi), (max, max));
    let two = of_big(&BigUint::from(2u64));
    let q = op([two, two, [0; 4], [0; 4]]);
    assert_eq!(q.call.lo, [4, 0, 0, 0]);
    assert_eq!(refusal(&bus_interactions(), &row_of(&[p, q], 1)), None);
}
