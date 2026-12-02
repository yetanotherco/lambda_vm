//! ARITH256 (`tables::arith256`) on hand-built rows and, for its memory side,
//! on the word format's bench (`tables::word_memory_tests`): every honest row
//! holds; the reference is `num-bigint`'s; and each check the row carries is
//! shown load-bearing by a forgery it alone refuses, with a control (the
//! check taken out) that accepts it.

use std::collections::HashMap;

use num_bigint::BigUint;
use num_traits::{One, Zero};
use stark::constraints::builder::ConstraintSet;
use stark::lookup::{BusInteraction, BusValue, Multiplicity};

use executor::arith::{ARITH256_SYSCALL_NUMBER, ArithOp, U256, arith256};

use super::*;
use crate::tables::bitwise::{BitwiseOperation, BitwiseOperationType};
use crate::tables::gpack::TraceForm;
use crate::tables::memw_w::{self, MemwWordConstraints, MemwWordRow, MessageKind, cols as mw};
use crate::tables::page::{DEFAULT_PAGE_SIZE, PageConfig};
use crate::tables::page_w::{self, FinalWordMap, FinalWordState, cols as pw};
use crate::tables::types::{BusId, FE};
use crate::tables::word_memory::{WORD_BYTES, column};
use crate::tables::word_memory_tests::{
    Bench, Piece, Table, constraint_values, multiplicity, page_name, page_piece, table, verdict,
};

// ---- values ----

/// A deterministic stream with runs of zeros, ones and edges in its limbs.
pub(in crate::tables) struct Rng(pub(in crate::tables) u64);

impl Rng {
    pub(in crate::tables) fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn limb(&mut self) -> u64 {
        let r = self.next();
        match r % 10 {
            0 => 0,
            1 => u64::MAX,
            2 => 1,
            3 => 1 << (r % 64),
            4 => u64::MAX << (r % 64),
            _ => self.next(),
        }
    }

    /// A value of `1..=4` significant limbs.
    pub(in crate::tables) fn value(&mut self) -> U256 {
        let top = 1 + (self.next() % 4) as usize;
        std::array::from_fn(|i| if i < top { self.limb() } else { 0 })
    }

    fn nonzero(&mut self) -> U256 {
        loop {
            let v = self.value();
            if v != [0; 4] {
                return v;
            }
        }
    }
}

pub(in crate::tables) fn big(v: &U256) -> BigUint {
    v.iter()
        .rev()
        .fold(BigUint::zero(), |acc, &l| (acc << 64) + BigUint::from(l))
}

fn big_q(q: &[u64; 5]) -> BigUint {
    q.iter()
        .rev()
        .fold(BigUint::zero(), |acc, &l| (acc << 64) + BigUint::from(l))
}

pub(in crate::tables) fn of_big(v: &BigUint) -> U256 {
    let digits = v.to_u64_digits();
    assert!(digits.len() <= 4, "a 256-bit value");
    std::array::from_fn(|i| digits.get(i).copied().unwrap_or(0))
}

fn reduce(v: &U256, m: &U256) -> U256 {
    of_big(&(big(v) % big(m)))
}

pub(in crate::tables) const TS: u64 = 40;
pub(in crate::tables) const DATA: u64 = 0x4_0000;
const AX: u64 = DATA + 0x100;
const AY: u64 = DATA + 0x200;
const AM: u64 = DATA + 0x300;

/// The operation `op` on `x`, `y`, `m` at the usual addresses.
fn op_at(op: ArithOp, x: U256, y: U256, m: U256, [ax, ay, am]: [u64; 3]) -> Arith256Operation {
    let call = executor::arith::ArithCall {
        op,
        x,
        y,
        m,
        answer: arith256(op, &x, &y, &m).expect("a call the table holds"),
    };
    Arith256Operation {
        timestamp: TS,
        addr_x: ax,
        addr_y: ay,
        addr_m: am,
        call,
    }
}

fn op(op: ArithOp, x: U256, y: U256, m: U256) -> Arith256Operation {
    op_at(op, x, y, m, [AX, AY, AM])
}

/// Honest calls of every operation: random operands reduced and not, and the
/// edges `M = 1`, `M = 2^256 − 1`, `X = Y`, `X = M − 1`, a top-bit modulus.
fn honest_ops(n: usize, seed: u64) -> Vec<Arith256Operation> {
    let mut rng = Rng(seed);
    let max = [u64::MAX; 4];
    let mut out = Vec::new();
    let mut push = |o: ArithOp, x: U256, y: U256, m: U256| {
        if arith256(o, &x, &y, &m).is_ok() {
            out.push(op(o, x, y, m));
        }
    };
    for (x, y, m) in [
        (max, max, max),
        ([0; 4], [0; 4], [1, 0, 0, 0]),
        (max, [0; 4], [1, 0, 0, 0]),
        (
            [u64::MAX - 1, u64::MAX, u64::MAX, u64::MAX],
            [u64::MAX - 1, u64::MAX, u64::MAX, u64::MAX],
            max,
        ),
        ([3, 0, 0, 1 << 63], [5, 0, 0, 0], [7, 0, 0, 1 << 63]),
    ] {
        for o in ArithOp::ALL {
            push(o, x, y, m);
        }
    }
    for _ in 0..n {
        let m = rng.nonzero();
        let (x, y) = (rng.value(), rng.value());
        let (xr, yr) = (reduce(&x, &m), reduce(&y, &m));
        for o in ArithOp::ALL {
            push(o, x, y, m);
            push(o, xr, yr, m);
            push(o, xr, xr, m);
            push(o, x, yr, m);
        }
        let mm1 = of_big(&(big(&m) - BigUint::one()));
        push(ArithOp::Mul, mm1, mm1, m);
    }
    out
}

// ---- one row ----

fn row_of(ops: &[Arith256Operation], r: usize) -> Vec<FE> {
    let t = generate_arith256_trace(ops);
    (0..cols::NUM_COLUMNS).map(|c| *t.get_main(r, c)).collect()
}

fn eval(row: &[FE]) -> Vec<FE> {
    constraint_values(&Arith256Constraints, row)
}

fn failing(row: &[FE]) -> Vec<usize> {
    eval(row)
        .iter()
        .enumerate()
        .filter(|(_, v)| **v != FE::zero())
        .map(|(i, _)| i)
        .collect()
}

pub(in crate::tables) fn fe(v: i64) -> FE {
    if v >= 0 {
        FE::from(v as u64)
    } else {
        FE::zero() - FE::from(v.unsigned_abs())
    }
}

/// What a verifier would refuse one row for, read on the row alone: a
/// constraint that does not vanish, or a range lookup whose value is not in
/// its table. The other buses balance against other tables (the bench).
fn refusal(interactions: &[BusInteraction], row: &[FE]) -> Option<String> {
    let f = failing(row);
    if !f.is_empty() {
        return Some(format!("constraints {f:?}"));
    }
    unanswered(interactions, row)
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
            b if b == u64::from(BusId::AreBytes) => v.iter().any(|&b| b >= 256),
            _ => false,
        };
        if bad {
            return Some(format!("interaction {i}"));
        }
    }
    None
}

/// Whether `row` is accepted with the constraints at `skip` taken out (the
/// mutant [`Arith256Mutant`]): every other constraint holds and every range
/// lookup is answered.
fn accepted_without(skip: &[usize], row: &[FE]) -> bool {
    let mutant = Arith256Mutant(skip.to_vec());
    constraint_values(&mutant, row)
        .iter()
        .all(|v| *v == FE::zero())
        && unanswered(&bus_interactions(), row).is_none()
}

/// `interactions` less those `drop` names (at least one).
pub(in crate::tables) fn without(
    interactions: &[BusInteraction],
    drop: impl Fn(&BusInteraction) -> bool,
) -> Vec<BusInteraction> {
    let kept: Vec<BusInteraction> = interactions.iter().filter(|i| !drop(i)).cloned().collect();
    assert!(
        kept.len() < interactions.len(),
        "the mutant removes something"
    );
    kept
}

fn single_column(v: &BusValue) -> Option<usize> {
    match v {
        BusValue::Packed { start_column, .. } => Some(*start_column),
        _ => None,
    }
}

/// The `IS_HALF` check of column `c`.
pub(in crate::tables) fn is_half_of(c: usize) -> impl Fn(&BusInteraction) -> bool {
    move |bi| {
        bi.bus_id == u64::from(BusId::IsHalfword)
            && bi.values.first().and_then(single_column) == Some(c)
    }
}

/// A row from its limbs, carries laid out by `put` (the integer chain's when
/// `None`).
fn row_from(
    base: &[FE],
    l: &RowLimbs,
    put: Option<&dyn Fn(usize, FE) -> (FE, FE)>,
    sub: &[u16; LIMBS],
) -> Vec<FE> {
    let mut row = base.to_vec();
    let set = |row: &mut Vec<FE>, start: usize, v: &[i64]| {
        for (k, &x) in v.iter().enumerate() {
            row[start + k] = fe(x);
        }
    };
    set(&mut row, cols::X, &l.x);
    set(&mut row, cols::Y, &l.y);
    set(&mut row, cols::M, &l.m);
    set(&mut row, cols::D, &l.d);
    set(&mut row, cols::Q, &l.q);
    for (k, &f) in l.flags.iter().enumerate() {
        row[cols::F_MUL + k] = fe(f);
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
            // The chain solved in the field: C_k = (C_{k−1} + S_k) / 2^16.
            let inv = FE::from(1u64 << 16).inv().expect("invertible");
            let mut c = FE::zero();
            for (k, &s) in l.terms().iter().take(CARRIES).enumerate() {
                c = (c + fe(s)) * inv;
                let (lo, hi) = put(k, c);
                row[cols::LO + k] = lo;
                row[cols::HI + k] = hi;
            }
        }
    }
    for (k, &s) in sub.iter().enumerate() {
        row[cols::SUB + k] = FE::from(u64::from(s));
    }
    row
}

pub(in crate::tables) fn limbs_of(v: &BigUint, n: usize) -> Vec<i64> {
    let mut out = vec![0i64; n];
    let mut v = v.clone();
    for limb in out.iter_mut() {
        *limb = (&v % BigUint::from(1u64 << 16))
            .to_u64_digits()
            .first()
            .copied()
            .unwrap_or(0) as i64;
        v >>= 16;
    }
    assert!(v.is_zero(), "fits {n} limbs");
    out
}

// =========================================================================
// The shape and the honest rows
// =========================================================================

#[test]
fn the_shape_is_counted() {
    assert_eq!(cols::NUM_COLUMNS, 171);
    assert_eq!(Arith256Constraints.meta().len(), NUM_CONSTRAINTS);
    assert_eq!(NUM_CONSTRAINTS, 45);
    assert_eq!(Arith256Constraints.max_degree(), 3);
    let bi = bus_interactions();
    assert_eq!(bi.len(), 161);
    let count = |bus: BusId| bi.iter().filter(|b| b.bus_id == u64::from(bus)).count();
    assert_eq!(count(BusId::Ecall), 1);
    assert_eq!(count(BusId::Memw), 4);
    assert_eq!(count(BusId::MemWordMsg), 12);
    assert_eq!(count(BusId::IsHalfword), 128);
    assert_eq!(count(BusId::AreBytes), 16);
    assert!(
        bi.iter()
            .all(|b| b.multiplicity == Multiplicity::Column(cols::MU)),
        "every interaction at MU"
    );
}

/// ★ The reference (`executor::arith`) is `num-bigint`'s on random and edge
/// operands, every operation: `D = N mod M` and `Q = N / M`; its refusals
/// are exactly a zero modulus, a negative difference and a quotient of
/// `2^272` or more.
#[test]
fn the_reference_is_num_bigints() {
    let mut rng = Rng(0x1234_5678_9ABC_DEF1);
    let two_272 = BigUint::one() << 272;
    let max = [u64::MAX; 4];
    let mut cases: Vec<(U256, U256, U256)> = vec![
        (max, max, max),
        (max, max, [1, 0, 0, 0]),
        (max, [0; 4], [1, 0, 0, 0]),
        ([0; 4], [0; 4], [0; 4]),
        ([5, 0, 0, 0], [7, 0, 0, 0], [0, 0, 0, 1 << 63]),
    ];
    for _ in 0..20_000 {
        cases.push((rng.value(), rng.value(), rng.value()));
    }
    let mut held = [0usize; 3];
    for (x, y, m) in cases {
        for o in ArithOp::ALL {
            let got = arith256(o, &x, &y, &m);
            let (bx, by, bm) = (big(&x), big(&y), big(&m));
            if bm.is_zero() {
                assert_eq!(got, Err(executor::arith::ArithRefusal::ZeroModulus));
                continue;
            }
            let n = match o {
                ArithOp::Mul => bx * by,
                ArithOp::Add => bx + by,
                ArithOp::Sub => {
                    if bx.clone() + &bm < by {
                        assert_eq!(got, Err(executor::arith::ArithRefusal::NegativeDifference));
                        continue;
                    }
                    bx + &bm - by
                }
            };
            let (q, d) = (&n / &bm, &n % &bm);
            if q >= two_272 {
                assert_eq!(o, ArithOp::Mul);
                assert_eq!(got, Err(executor::arith::ArithRefusal::QuotientTooLarge));
                continue;
            }
            let a = got.expect("held");
            assert_eq!(big(&a.d), d);
            assert_eq!(big_q(&a.q), q);
            held[o as usize] += 1;
        }
    }
    assert!(held.iter().all(|&h| h > 2_000), "{held:?}");
}

/// ★ Every constraint holds on tables of honest calls (each operation,
/// reduced and unreduced operands, the edges) and on their padding rows; each
/// row's carries are its integer chain, exact, and within `±2^21`; the
/// checked fill takes them all.
#[test]
fn every_honest_row_holds() {
    let ops = honest_ops(400, 77);
    assert!(ops.len() > 1_500, "{}", ops.len());
    for o in ArithOp::ALL {
        assert!(ops.iter().any(|p| p.call.op == o));
    }
    let t = generate_arith256_trace(&ops);
    for r in 0..t.num_rows() {
        let row: Vec<FE> = (0..cols::NUM_COLUMNS).map(|c| *t.get_main(r, c)).collect();
        assert_eq!(refusal(&bus_interactions(), &row), None, "row {r}");
        if r >= ops.len() {
            assert!(
                row.iter().all(|v| *v == FE::zero()),
                "padding row {r} is zero"
            );
        }
    }
    for p in &ops {
        let (carries, exact) = RowLimbs::of(p).carries();
        assert!(exact, "{p:?}");
        assert!(carries.iter().all(|c| c.abs() < 1 << 21), "{p:?}");
        assert_eq!(row_problem(p), None);
    }
    let wide = try_generate_arith256_trace_as(&ops, t.num_rows(), TraceForm::Wide).unwrap();
    let narrow = try_generate_arith256_trace_as(&ops, t.num_rows(), TraceForm::Narrow).unwrap();
    assert_eq!(words(&wide), words(&t));
    assert_eq!(words(&narrow), words(&t));
}

/// A trace's cells column by column, read packed or wide.
fn words(t: &Table) -> Vec<u64> {
    match t.narrow_main() {
        Some(p) => (0..p.cols()).flat_map(|c| p.column(c)).collect(),
        None => {
            let m = &t.main_table;
            (0..m.width)
                .flat_map(|c| (0..m.height).map(move |r| m.get(r, c).canonical_u64()))
                .collect()
        }
    }
}

/// The BITWISE lookups [`bitwise_ops`] lists are the table's sends on every
/// row, as a multiset.
#[test]
fn the_counted_lookups_are_the_tables_sends() {
    let ops = honest_ops(30, 5);
    let t = generate_arith256_trace(&ops);
    let mut sent: HashMap<BitwiseOperation, u64> = HashMap::new();
    for r in 0..t.num_rows() {
        let g = |c: usize| *t.get_main(r, c);
        for bi in bus_interactions() {
            let is_half = bi.bus_id == u64::from(BusId::IsHalfword);
            if !is_half && bi.bus_id != u64::from(BusId::AreBytes) {
                continue;
            }
            if multiplicity(&bi.multiplicity, &g) == FE::zero() {
                continue;
            }
            let v: Vec<u64> = bi
                .values
                .iter()
                .flat_map(|v| v.combine_from(g))
                .map(|x: FE| x.canonical_u64())
                .collect();
            let l = if is_half {
                assert!(v[0] < 1 << 16);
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
    assert!(!sent.is_empty());
    assert_eq!(sent, counted);
}

/// ★ The carry bound, computed over every limb value and every flag: at each
/// position the term `S_k` is within `±2^37`, every carry a row can have lies
/// within `±2^21` (inside the checks' `[−2^23, 2^23)` with two bits to
/// spare), and every constraint's terms stay below `2^40`, far below half the
/// field: each identity is an equality over the integers.
#[test]
fn the_carry_bound_is_computed() {
    let top = (1i64 << 16) - 1;
    let (mut c_min, mut c_max) = (0i64, 0i64);
    for k in 0..POSITIONS {
        let xy = (k.saturating_sub(LIMBS - 1)..=k.min(LIMBS - 1)).count() as i64;
        let qm = (k.saturating_sub(LIMBS - 1)..=k.min(Q_LIMBS - 1)).count() as i64;
        let linear = if k < LIMBS { 1 } else { 0 };
        // The largest and smallest S_k over the three one-hot flags.
        let s_max = (xy * top * top).max(2 * top * linear);
        let s_min = -(qm * top * top) - 2 * top * linear;
        assert!(s_max < 1 << 37 && -s_min < 1 << 37, "position {k}");
        if k < CARRIES {
            c_max = (c_max + s_max).div_euclid(1 << 16);
            c_min = (c_min + s_min).div_euclid(1 << 16);
            assert!(
                c_max < 1 << 21 && c_min >= -(1 << 21),
                "carry {k}: {c_min}..{c_max}"
            );
            let size = (1i128 << 16) * i128::from(c_max.max(-c_min))
                + i128::from(c_max.max(-c_min))
                + i128::from(s_max.max(-s_min));
            assert!(size < 1 << 40);
        }
    }
}

/// ★ The checked fill refuses, naming the call (its row and timestamp), a
/// call whose answer is not its operands': `D` moved by one, `D` at `M`, `Q`
/// moved by one. The unchecked fill lays them out as rows its constraints
/// refuse.
#[test]
fn the_checked_fill_refuses_a_broken_call_by_name() {
    let mut ops = honest_ops(3, 9);
    let honest = try_generate_arith256_trace_as(&ops, 64, TraceForm::Wide);
    assert!(honest.is_ok());
    let at = 1;
    let mut cases = Vec::new();
    let mut broken = ops[at];
    broken.call.answer.d[0] ^= 1;
    cases.push((broken, "N = Q·M + D does not hold"));
    let mut broken = ops[at];
    broken.call.answer.d = broken.call.m;
    cases.push((broken, "D ≥ M"));
    let mut broken = ops[at];
    broken.call.answer.q[0] ^= 1;
    cases.push((broken, "N = Q·M + D does not hold"));
    for (b, why) in cases {
        ops[at] = b;
        ops[at].timestamp = 1234;
        let e = try_generate_arith256_trace_as(&ops, 64, TraceForm::Wide).unwrap_err();
        assert_eq!(e, format!("ARITH256 call {at} (timestamp 1234): {why}"));
        let row = row_of(&ops, at);
        assert!(refusal(&bus_interactions(), &row).is_some());
    }
}

// =========================================================================
// Forgeries on one row
// =========================================================================

/// An honest multiply whose result and quotient leave room: `D + 1 < M`,
/// `Q ≥ 1`, `D + M < 2^256`, `M > 2^241` (so `Q + 2^64 < 2^272`).
fn roomy_multiply() -> Arith256Operation {
    let m = [0x1234_5678_9ABC_DEF1, 0x0FED_CBA9_8765_4321, 7, 1 << 62];
    let x = [u64::MAX - 5, 0x5555_5555_5555_5555, 99, (1 << 62) - 3];
    let y = [0xDEAD_BEEF, u64::MAX, 0xABCD, 0x3FFF_FFFF_FFFF_FFF0];
    let p = op(ArithOp::Mul, x, y, m);
    let d = big(&p.call.answer.d);
    assert!(d.clone() + BigUint::one() < big(&m));
    assert!(d + big(&m) < BigUint::one() << 256);
    assert!(p.call.answer.q != [0; 5]);
    p
}

/// ★ A wrong result `D + 1`, its quotient `Q + δ` with `δ·M ≡ −1` modulo the
/// field's prime, so the identity's integer total is a nonzero multiple of
/// the prime; the carries solved in the field. Laid out with each `HI` 0 and
/// `LO = C + 2^23`: every constraint holds, the `LO` checks refuse it, and
/// without them (the control) it is accepted. With every `LO` 0 and
/// `HI = (C + 2^23) / 2^16`: the `HI` checks refuse it; without them,
/// accepted.
#[test]
fn a_wrong_result_solved_in_the_field_is_refused_by_the_carry_checks() {
    const PRIME: u64 = 0xFFFF_FFFF_0000_0001;
    let p = roomy_multiply();
    let base = row_of(&[p], 0);
    let m = big(&p.call.m);
    let m_mod = FE::from((&m % BigUint::from(PRIME)).to_u64_digits()[0]);
    let delta = (FE::zero() - FE::one()) * m_mod.inv().expect("M is not a multiple of the prime");
    let delta = BigUint::from(delta.canonical_u64());
    let q = big_q(&p.call.answer.q);
    let d = big(&p.call.answer.d) + BigUint::one();
    let mut l = RowLimbs::of(&p);
    l.d = limbs_of(&d, LIMBS).try_into().unwrap();
    l.q = limbs_of(&(q + &delta), Q_LIMBS).try_into().unwrap();
    let (_, exact) = l.carries();
    assert!(!exact, "not an identity over the integers");
    let sub = sub_limbs(&of_big(&d), &p.call.m);
    let offset = fe(CARRY_OFFSET);
    let all = bus_interactions();

    let lo_row = row_from(&base, &l, Some(&|_, c| (c + offset, FE::zero())), &sub);
    assert!(failing(&lo_row).is_empty(), "every constraint holds");
    let why = refusal(&all, &lo_row).expect("refused");
    assert!(why.starts_with("interaction"), "{why}");
    let lo_checks: Vec<usize> = (cols::LO..cols::LO + CARRIES).collect();
    let control = without(&all, |bi| lo_checks.iter().any(|&c| is_half_of(c)(bi)));
    assert_eq!(refusal(&control, &lo_row), None, "the control");

    let inv = FE::from(1u64 << 16).inv().expect("invertible");
    let hi_row = row_from(
        &base,
        &l,
        Some(&|_, c| (FE::zero(), (c + offset) * inv)),
        &sub,
    );
    assert!(failing(&hi_row).is_empty(), "every constraint holds");
    assert!(refusal(&all, &hi_row).is_some());
    let control = without(&all, |bi| bi.bus_id == u64::from(BusId::AreBytes));
    assert_eq!(refusal(&control, &hi_row), None, "the control");
}

/// ★ `D' = D + M ≥ M` with `Q' = Q − 1`: the identity holds over the
/// integers, every limb and carry is in range; the `D < M` chain's closing
/// rule alone refuses it (with the best witness, `SUB = D' − M mod 2^256`,
/// the last carry is 0, not `MU`). Without that rule, accepted.
#[test]
fn a_result_at_or_above_the_modulus_is_refused_only_by_the_bound() {
    let p = roomy_multiply();
    let base = row_of(&[p], 0);
    let d2 = of_big(&(big(&p.call.answer.d) + big(&p.call.m)));
    let q2 = big_q(&p.call.answer.q) - BigUint::one();
    let mut l = RowLimbs::of(&p);
    l.d = limbs16(&d2).map(i64::from);
    l.q = limbs_of(&q2, Q_LIMBS).try_into().unwrap();
    assert!(l.carries().1, "an identity over the integers");
    let row = row_from(&base, &l, None, &sub_limbs(&d2, &p.call.m));
    assert_eq!(
        refusal(&bus_interactions(), &row),
        Some(format!("constraints [{}]", BOUND + 7))
    );
    assert!(accepted_without(&[BOUND + 7], &row), "the mutant");
}

/// ★ `M = 0`: an add whose `D = X + Y` and `Q = 0` holds the identity; no
/// `SUB` closes `0 + SUB = D + 2^256`, and with the best one (`D`) the
/// closing rule alone refuses it. Without that rule, accepted.
#[test]
fn a_zero_modulus_is_refused_only_by_the_bound() {
    let x = [5, 6, 7, 8];
    let y = [1, 2, 3, 4];
    let p = op(ArithOp::Add, x, y, [9, 9, 9, 9]);
    let base = row_of(&[p], 0);
    let mut l = RowLimbs::of(&p);
    l.m = [0; LIMBS];
    l.q = [0; Q_LIMBS];
    let d = [6, 8, 10, 12];
    l.d = limbs16(&d).map(i64::from);
    assert!(l.carries().1, "an identity over the integers");
    let row = row_from(&base, &l, None, &limbs16(&d));
    assert_eq!(
        refusal(&bus_interactions(), &row),
        Some(format!("constraints [{}]", BOUND + 7))
    );
    assert!(accepted_without(&[BOUND + 7], &row), "the mutant");
}

/// ★ The chain's carry bits: `D' = D + M ≥ M` (with `Q' = Q − 1`, an
/// identity over the integers) and `SUB' = D + 2^256 − k·p` for the field's
/// prime `p` and the least `k` that keeps it below `2^256`: then
/// `M + SUB' − D' = 2^256 − k·p`, which the chain's linear forms read as
/// `2^256` in the field, so its last carry is `MU`; only the carry-bit rules
/// refuse it (some of the seven, nothing else). Without them, accepted: a
/// result at or above the modulus.
#[test]
fn the_bound_carries_are_held_to_bits() {
    const PRIME: u64 = 0xFFFF_FFFF_0000_0001;
    let p = roomy_multiply();
    let base = row_of(&[p], 0);
    let d = big(&p.call.answer.d);
    let d2 = of_big(&(&d + big(&p.call.m)));
    let q2 = big_q(&p.call.answer.q) - BigUint::one();
    let k = &d / BigUint::from(PRIME) + BigUint::one();
    let sub = of_big(&(&d + (BigUint::one() << 256) - k * BigUint::from(PRIME)));
    let mut l = RowLimbs::of(&p);
    l.d = limbs16(&d2).map(i64::from);
    l.q = limbs_of(&q2, Q_LIMBS).try_into().unwrap();
    assert!(l.carries().1, "an identity over the integers");
    let row = row_from(&base, &l, None, &limbs16(&sub));
    let f = failing(&row);
    assert!(!f.is_empty(), "refused");
    assert!(f.iter().all(|&i| (BOUND..BOUND + 7).contains(&i)), "{f:?}");
    let bits: Vec<usize> = (BOUND..BOUND + 7).collect();
    assert!(accepted_without(&bits, &row), "the mutant");
}

/// ★ A residue off by `2^512`: `Q'·M + D' = N + 2^512` with `D' < M`, every
/// limb in range, every carry below the top an in-range integer, and the
/// top carry `C_31 = −1`. The closing rule (`C_31 = 0`, no column) alone
/// refuses it: the identity at position 31. `D' ≠ D`: a wrong answer.
#[test]
fn a_residue_off_by_two_to_the_512_is_refused_by_the_closing_rule() {
    let p = roomy_multiply();
    let base = row_of(&[p], 0);
    let m = big(&p.call.m);
    let n = big(&p.call.x) * big(&p.call.y);
    let shifted = &n + (BigUint::one() << 512);
    let (q2, d2) = (&shifted / &m, &shifted % &m);
    assert_ne!(d2, &n % &m, "a wrong answer");
    let mut l = RowLimbs::of(&p);
    l.q = limbs_of(&q2, Q_LIMBS).try_into().unwrap();
    l.d = limbs_of(&d2, LIMBS).try_into().unwrap();
    let t = l.terms();
    // The chain is exact below the top and ends one short: C_30 + S_31 = −2^16.
    let mut prev = 0i64;
    for (k, &s) in t.iter().take(CARRIES).enumerate() {
        let v = prev + s;
        assert_eq!(v.rem_euclid(1 << 16), 0, "position {k}");
        prev = v.div_euclid(1 << 16);
        assert!(
            (0..256).contains(&split_carry(prev).1),
            "carry {k} in range"
        );
    }
    assert_eq!(prev + t[POSITIONS - 1], -(1 << 16));
    let row = row_from(&base, &l, None, &sub_limbs(&of_big(&d2), &p.call.m));
    assert_eq!(
        refusal(&bus_interactions(), &row),
        Some(format!("constraints [{}]", IDENTITY + POSITIONS - 1))
    );
    assert!(
        accepted_without(&[IDENTITY + POSITIONS - 1], &row),
        "the mutant"
    );
}

/// ★ Every carry identity is load-bearing, one at a time: on honest rows of
/// each operation, `LO_k + 1` breaks exactly the two identities that read
/// `C_k` (`k`'s and `k + 1`'s); `C_k` moved by ±1 and by ±2^22 and re-split
/// passes every check and is refused by those two identities alone.
#[test]
fn each_carry_identity_reads_its_two_carries() {
    let all = bus_interactions();
    for p in [roomy_multiply(), honest_ops(1, 3)[1], honest_ops(1, 3)[2]] {
        let row = row_of(&[p], 0);
        assert_eq!(refusal(&all, &row), None);
        let (carries, _) = RowLimbs::of(&p).carries();
        for k in 0..CARRIES {
            let at = IDENTITY + k;
            let mut bumped = row.clone();
            bumped[cols::LO + k] += FE::one();
            assert_eq!(
                failing(&bumped),
                vec![at, at + 1],
                "{:?} carry {k}",
                p.call.op
            );
            for d in [1i64, -1, 1 << 22, -(1 << 22)] {
                let (lo, hi) = split_carry(carries[k] + d);
                assert!((0..256).contains(&hi));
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

/// ★ The flag rules, each alone:
/// - a call row with no operation flag (`MU = 1`): its identity reads
///   `0 = Q·M + D`, so it writes `D = 0` whatever `X` and `Y`, and the
///   operation register reads 0 (a multiply). Only the flag sum (4) refuses
///   it; without it, accepted.
/// - `F_MUL = −1`, `F_ADD = F_SUB = 1` (the sum `MU`): only `F_MUL`'s bit
///   rule (1) refuses it among the constraints.
/// - `MU = 2` with two flags set: `MU`'s bit rule (0) among the refusals.
#[test]
fn each_flag_rule_refuses_its_row() {
    let p = roomy_multiply();
    let base = row_of(&[p], 0);
    let mut l = RowLimbs::of(&p);
    l.flags = [0, 0, 0];
    l.q = [0; Q_LIMBS];
    l.d = [0; LIMBS];
    assert!(l.carries().1);
    let row = row_from(&base, &l, None, &sub_limbs(&[0; 4], &p.call.m));
    assert_eq!(
        refusal(&bus_interactions(), &row),
        Some("constraints [4]".into())
    );
    assert!(
        accepted_without(&[4], &row),
        "the mutant: D = 0 for any multiply"
    );

    // F_MUL = −1, F_ADD = F_SUB = 1: N = −X·Y + 2X + M; with X, Y chosen so
    // that is nonnegative.
    let q = op(ArithOp::Add, [3, 0, 0, 0], [1, 0, 0, 0], [100, 0, 0, 0]);
    let base = row_of(&[q], 0);
    let mut l = RowLimbs::of(&q);
    l.flags = [-1, 1, 1];
    // N = −3 + 6 + 100 = 103 = 1·100 + 3.
    l.q = limbs_of(&BigUint::one(), Q_LIMBS).try_into().unwrap();
    l.d = limbs16(&[3, 0, 0, 0]).map(i64::from);
    assert!(l.carries().1);
    let row = row_from(&base, &l, None, &sub_limbs(&[3, 0, 0, 0], &q.call.m));
    assert_eq!(failing(&row), vec![1]);
    assert!(accepted_without(&[1], &row), "the mutant");

    let mut row = row_of(&[q], 0);
    row[cols::MU] = FE::from(2u64);
    row[cols::F_MUL] = FE::one();
    assert!(failing(&row).contains(&0));
}

/// The index of `IS_HALF` on column `c` among [`bus_interactions`], as
/// [`refusal`] names it.
fn half_check_at(c: usize) -> String {
    let at = bus_interactions()
        .iter()
        .position(is_half_of(c))
        .expect("the column's IS_HALF check");
    format!("interaction {at}")
}

/// ★ `F_ADD`'s bit rule is the only check on a forged add: the guest asks
/// `X + Y mod M` (`x13 = 1`) for `X = 3`, `Y = 1`, `M = 100`, and the row's
/// flags are `(F_MUL, F_ADD, F_SUB) = (1, −1, 1)`, so `x13` still reads
/// `F_ADD + 2·F_SUB = 1` and the flag sum is `MU`, while the identity
/// reads `N = X·Y − (X + Y) + (X + M − Y) = 101 = 1·M + 1`: the row writes
/// 1, not 4. Refused by that bit rule (2) alone, no range lookup refusing;
/// without it, accepted.
#[test]
fn a_forged_add_is_refused_only_by_f_adds_bit_rule() {
    let p = op(ArithOp::Add, [3, 0, 0, 0], [1, 0, 0, 0], [100, 0, 0, 0]);
    assert_eq!(p.call.answer.d, [4, 0, 0, 0], "the true sum");
    let base = row_of(&[p], 0);
    let mut l = RowLimbs::of(&p);
    l.flags = [1, -1, 1];
    l.q = limbs_of(&BigUint::one(), Q_LIMBS).try_into().unwrap();
    l.d = limbs16(&[1, 0, 0, 0]).map(i64::from);
    assert!(l.carries().1, "an identity over the integers");
    let row = row_from(&base, &l, None, &sub_limbs(&[1, 0, 0, 0], &p.call.m));
    assert_eq!(
        fe(l.flags[1]) + FE::from(2u64) * fe(l.flags[2]),
        FE::one(),
        "x13 reads an add"
    );
    assert_eq!(failing(&row), vec![2]);
    assert_eq!(unanswered(&bus_interactions(), &row), None);
    assert!(
        accepted_without(&[2], &row),
        "the mutant writes 1 for 3 + 1"
    );
}

/// ★ The quotient's range check is the only bound on `Q`, a cell no message
/// writes: a multiply `3·4 mod 7` (true result 5) written as 6, with
/// `Q[0] = 1 − 7^−1` in the field so that `12 = Q·7 + 6` holds there, every
/// other cell and carry as for the honest row (`SUB` for 6). Every
/// constraint holds; only `Q[0]`'s `IS_HALF` refuses it; without that check,
/// accepted.
#[test]
fn a_quotient_out_of_range_is_refused_only_by_its_check() {
    let p = op(ArithOp::Mul, [3, 0, 0, 0], [4, 0, 0, 0], [7, 0, 0, 0]);
    assert_eq!(p.call.answer.d, [5, 0, 0, 0], "the true product");
    let mut row = row_of(&[p], 0);
    row[cols::D] = FE::from(6u64);
    for k in 0..Q_LIMBS {
        row[cols::Q + k] = FE::zero();
    }
    row[cols::Q] = FE::one() - FE::from(7u64).inv().expect("invertible");
    for (k, &s) in sub_limbs(&[6, 0, 0, 0], &p.call.m).iter().enumerate() {
        row[cols::SUB + k] = FE::from(u64::from(s));
    }
    assert!(failing(&row).is_empty(), "every constraint holds");
    let all = bus_interactions();
    assert_eq!(refusal(&all, &row), Some(half_check_at(cols::Q)));
    let control = without(&all, is_half_of(cols::Q));
    assert_eq!(refusal(&control, &row), None, "the control writes 6");
}

/// ★ `SUB`'s range check is the only bound on `SUB`, a cell no message
/// writes: a multiply `3·4 mod 7` written unreduced as 12 with `Q = 0` (an
/// identity over the integers) and `SUB = 2^256 + 5` held as limbs `(5, 0,
/// …, 0, 2^16)`, so `M + SUB − D = 2^256` and the `D < M` chain closes with
/// its last carry `MU`. Only the top `SUB` limb's `IS_HALF` refuses it;
/// without that check, accepted (a result at or above the modulus).
#[test]
fn a_sub_out_of_range_is_refused_only_by_its_check() {
    let p = op(ArithOp::Mul, [3, 0, 0, 0], [4, 0, 0, 0], [7, 0, 0, 0]);
    let base = row_of(&[p], 0);
    let mut l = RowLimbs::of(&p);
    l.d = limbs16(&[12, 0, 0, 0]).map(i64::from);
    l.q = [0; Q_LIMBS];
    assert!(l.carries().1, "an identity over the integers");
    let mut row = row_from(&base, &l, None, &limbs16(&[5, 0, 0, 0]));
    row[cols::SUB + LIMBS - 1] = FE::from(1u64 << 16);
    assert!(failing(&row).is_empty(), "every constraint holds");
    let all = bus_interactions();
    assert_eq!(
        refusal(&all, &row),
        Some(half_check_at(cols::SUB + LIMBS - 1))
    );
    let control = without(&all, is_half_of(cols::SUB + LIMBS - 1));
    assert_eq!(refusal(&control, &row), None, "the control writes 12");
}

/// ★ The quotient's top limb: `X = Y = 2^136`, `M = 1` has `N = 2^272`, so
/// `D = 0` needs `Q = 2^272`, whose top limb `Q[16] = 2^16` is no halfword
/// (the executor refuses the call: its quotient needs more than 272 bits).
/// The row holds over the integers, every carry zero; only `Q[16]`'s
/// `IS_HALF` refuses it; without that check, accepted. The accepted row
/// writes the true residue, 0: the check keeps the table to the calls the
/// executor makes, and stops no wrong result here.
#[test]
fn a_quotient_top_limb_of_two_to_the_16_is_refused_only_by_its_check() {
    let x = [0, 0, 1 << 8, 0];
    let one = [1, 0, 0, 0];
    assert!(
        matches!(
            arith256(ArithOp::Mul, &x, &x, &one),
            Err(executor::arith::ArithRefusal::QuotientTooLarge)
        ),
        "the executor refuses the call"
    );
    let base = row_of(
        &[op(ArithOp::Mul, [3, 0, 0, 0], [4, 0, 0, 0], [7, 0, 0, 0])],
        0,
    );
    let l = RowLimbs {
        x: limbs16(&x).map(i64::from),
        y: limbs16(&x).map(i64::from),
        m: limbs16(&one).map(i64::from),
        d: [0; LIMBS],
        q: std::array::from_fn(|k| if k == Q_LIMBS - 1 { 1 << 16 } else { 0 }),
        flags: [1, 0, 0],
    };
    assert!(l.carries().1, "an identity over the integers");
    let row = row_from(&base, &l, None, &sub_limbs(&[0; 4], &one));
    assert!(failing(&row).is_empty(), "every constraint holds");
    let all = bus_interactions();
    let top = cols::Q + Q_LIMBS - 1;
    assert_eq!(refusal(&all, &row), Some(half_check_at(top)));
    let control = without(&all, is_half_of(top));
    assert_eq!(refusal(&control, &row), None, "the control writes 0");
}

/// ★ The comparison chain's top `SUB` limb: an add `1 + 1 mod 2` (true
/// result 0) written as `D = M = 2` with `Q = 0`, an identity over the
/// integers; `D < M` then needs `SUB = D + 2^256 − M = 2^256`, held as a top
/// limb `SUB[15] = 2^16`. Every constraint holds; only that limb's
/// `IS_HALF` refuses it; without that check, accepted: the mutant writes 2,
/// the modulus itself, for a result below it.
#[test]
fn a_result_equal_to_the_modulus_is_refused_only_by_the_top_sub_check() {
    let p = op(ArithOp::Add, [1, 0, 0, 0], [1, 0, 0, 0], [2, 0, 0, 0]);
    assert_eq!(p.call.answer.d, [0; 4], "the true sum mod 2");
    let base = row_of(&[p], 0);
    let mut l = RowLimbs::of(&p);
    l.d = limbs16(&[2, 0, 0, 0]).map(i64::from);
    l.q = [0; Q_LIMBS];
    assert!(l.carries().1, "an identity over the integers");
    let mut row = row_from(&base, &l, None, &[0; LIMBS]);
    row[cols::SUB + LIMBS - 1] = FE::from(1u64 << 16);
    assert!(failing(&row).is_empty(), "every constraint holds");
    let all = bus_interactions();
    let top = cols::SUB + LIMBS - 1;
    assert_eq!(refusal(&all, &row), Some(half_check_at(top)));
    let control = without(&all, is_half_of(top));
    assert_eq!(refusal(&control, &row), None, "the control writes 2");
}

/// ★ A limb split out of its range: `X`'s limb 0 by `+2^16` and limb 1 by
/// `−1` (the same word and the same integer `X`, the carries re-made), and
/// the same on `D` (the same written word). Only the moved limb's `IS_HALF`
/// refuses each; without it, accepted.
#[test]
fn a_limb_split_out_of_range_is_refused_by_its_check() {
    let p = roomy_multiply();
    let base = row_of(&[p], 0);
    let all = bus_interactions();
    for start in [cols::X, cols::D] {
        let mut l = RowLimbs::of(&p);
        let v = if start == cols::X { &mut l.x } else { &mut l.d };
        let k = (0..LIMBS / 2)
            .find(|&k| v[2 * k + 1] > 0)
            .expect("a nonzero high limb");
        v[2 * k] += 1 << 16;
        v[2 * k + 1] -= 1;
        assert!(l.carries().1);
        let row = row_from(&base, &l, None, &sub_limbs(&p.call.answer.d, &p.call.m));
        let why = refusal(&all, &row).expect("refused");
        assert!(why.starts_with("interaction"), "{why}");
        let control = without(&all, is_half_of(start + 2 * k));
        assert_eq!(refusal(&control, &row), None, "the control");
    }
}

// =========================================================================
// The memory side, on the word bench
// =========================================================================

pub(in crate::tables) mod cpu {
    pub const TS: usize = 0;
    pub const MU: usize = 1;
    pub const NUM_COLUMNS: usize = 2;
}

pub(in crate::tables) mod regs {
    pub const REG2: usize = 0;
    pub const LO: usize = 1;
    pub const HI: usize = 2;
    pub const TS: usize = 3;
    pub const MU: usize = 4;
    pub const NUM_COLUMNS: usize = 5;
}

pub(in crate::tables) fn truth_piece(
    name: &str,
    interactions: Vec<BusInteraction>,
    trace: Table,
    kept: usize,
) -> Piece {
    let preprocessed = (0..kept)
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

pub(in crate::tables) fn census_rows() -> Vec<Vec<FE>> {
    let ops = honest_ops(16, 0x37a2);
    let trace = generate_arith256_trace(&ops);
    (0..ops.len())
        .map(|r| {
            (0..cols::NUM_COLUMNS)
                .map(|c| *trace.get_main(r, c))
                .collect()
        })
        .collect()
}

pub(in crate::tables) fn arith_constraints(row: &[FE]) -> Vec<FE> {
    constraint_values(&Arith256Constraints, row)
}

fn memw_w_constraints(row: &[FE]) -> Vec<FE> {
    constraint_values(&MemwWordConstraints, row)
}

/// The word messages a row sends: `(key, timestamp, old, new)`.
pub(in crate::tables) fn messages(
    interactions: &[BusInteraction],
    row: &[FE],
) -> Vec<(u64, u64, u64, u64)> {
    let g = |c: usize| row[c];
    let mut out = Vec::new();
    for bi in interactions {
        if bi.bus_id != u64::from(BusId::MemWordMsg)
            || multiplicity(&bi.multiplicity, &g) == FE::zero()
        {
            continue;
        }
        let v: Vec<u64> = bi
            .values
            .iter()
            .flat_map(|v| v.combine_from(g))
            .map(|x: FE| x.canonical_u64())
            .collect();
        assert_eq!(v[0], 0, "ARITH256 sends accesses");
        let word = |lo: u64, hi: u64| lo | hi << 32;
        out.push((word(v[1], v[2]), v[3], word(v[4], v[5]), word(v[6], v[7])));
    }
    out
}

/// The memory a bench starts from: one data page at [`DATA`] holding
/// `values[i]` at `addresses[i]` (aliased operands must agree).
pub(in crate::tables) fn data_page(addresses: [u64; 3], values: [U256; 3]) -> PageConfig {
    let mut data = vec![0u8; 0x1000];
    for (a, v) in addresses.iter().zip(values) {
        let off = (a - DATA) as usize;
        for (w, limb) in v.iter().enumerate() {
            data[off + 8 * w..off + 8 * w + 8].copy_from_slice(&limb.to_le_bytes());
        }
    }
    PageConfig::with_data(DATA, data)
}

/// The bench of one call: `p`'s row (passed through `edit`), the MEMW_W rows
/// of its messages replayed on `page` (an unaligned key starts from the
/// message's own old word at 0), PAGE_W's finals, the CPU's call and the
/// register file's four reads with the values `reads` (x11, x12, x13, x10).
fn bench_with(
    p: &Arith256Operation,
    page: PageConfig,
    reads: [u64; 4],
    interactions: Vec<BusInteraction>,
    edit: impl Fn(&mut Table),
) -> Bench {
    let mut arith = generate_arith256_trace(&[*p]);
    edit(&mut arith);
    let regs_at = [
        (11u64, reads[0], TS),
        (12, reads[1], TS + 1),
        (13, reads[2], TS + 1),
        (10, reads[3], TS + 2),
    ];
    call_bench(
        NAME,
        arith,
        interactions,
        arith_constraints,
        page,
        &regs_at,
        ARITH256_SYSCALL_NUMBER,
    )
}

/// The bench of one call's table `trace` (its call on row 0, at [`TS`]):
/// the MEMW_W rows of row 0's word messages replayed on `page`, PAGE_W's
/// finals, the CPU's call of `syscall` and a register file answering
/// `(register, value, timestamp)` reads.
pub(in crate::tables) fn call_bench(
    name: &str,
    trace: Table,
    interactions: Vec<BusInteraction>,
    constraints: fn(&[FE]) -> Vec<FE>,
    page: PageConfig,
    regs_at: &[(u64, u64, u64)],
    syscall: u64,
) -> Bench {
    let arith = trace;
    let width = arith.main_table.width;
    let row: Vec<FE> = (0..width).map(|c| *arith.get_main(0, c)).collect();
    let mut state: HashMap<u64, (u64, u64)> = HashMap::new();
    let mut memw = Vec::new();
    let mut keys = Vec::new();
    let mut msgs = messages(&interactions, &row);
    msgs.sort_by_key(|m| m.1);
    for (key, ts, old, new) in msgs {
        let (_, cur_ts) = *state.entry(key).or_insert_with(|| {
            if key % WORD_BYTES == 0 && key >= DATA && key < DATA + DEFAULT_PAGE_SIZE as u64 {
                (
                    page_w::init_word(&page, ((key - DATA) / WORD_BYTES) as usize),
                    0,
                )
            } else {
                (old, 0)
            }
        });
        memw.push(
            MemwWordRow::new(
                MessageKind::Access,
                key - key % WORD_BYTES,
                ts,
                cur_ts,
                old,
                new,
            )
            .expect("a replayed access"),
        );
        keys.push(key);
        state.insert(key, (new, ts));
    }
    let finals: FinalWordMap = state
        .into_iter()
        .filter(|(key, _)| key % WORD_BYTES == 0)
        .map(|(key, (value, timestamp))| (key, FinalWordState { timestamp, value }))
        .collect();
    let mut pieces = vec![page_piece(&page, &finals)];
    let mut trace = memw_w::generate_memw_w_trace_segments_as(&[&memw], TraceForm::Wide);
    for (i, key) in keys.iter().enumerate() {
        trace
            .main_table
            .set(i, mw::ADDRESS_LO, FE::from(*key & 0xFFFF_FFFF));
    }
    pieces.push(Piece {
        name: "MEMW_W".into(),
        interactions: memw_w::bus_interactions(),
        trace,
        preprocessed: Vec::new(),
        constraints: Some(memw_w_constraints),
    });
    pieces.push(Piece {
        name: name.into(),
        interactions,
        trace: arith,
        preprocessed: Vec::new(),
        constraints: Some(constraints),
    });
    let calls = table(1, cpu::NUM_COLUMNS, |t, row| {
        t.main_table.set(row, cpu::TS, FE::from(TS));
        t.main_table.set(row, cpu::MU, FE::one());
    });
    pieces.push(truth_piece(
        "CPU",
        vec![BusInteraction::sender(
            BusId::Ecall,
            Multiplicity::Column(cpu::MU),
            vec![
                column(cpu::TS),
                BusValue::constant(0),
                BusValue::constant(syscall & 0xFFFF_FFFF),
                BusValue::constant(syscall >> 32),
            ],
        )],
        calls,
        cpu::NUM_COLUMNS,
    ));
    let regs = table(regs_at.len(), regs::NUM_COLUMNS, |t, row| {
        let (reg, value, ts) = regs_at[row];
        t.main_table.set(row, regs::REG2, FE::from(2 * reg));
        t.main_table
            .set(row, regs::LO, FE::from(value & 0xFFFF_FFFF));
        t.main_table.set(row, regs::HI, FE::from(value >> 32));
        t.main_table.set(row, regs::TS, FE::from(ts));
        t.main_table.set(row, regs::MU, FE::one());
    });
    let zeros = || std::iter::repeat_n(BusValue::constant(0), 6);
    let mut tuple = vec![column(regs::LO), column(regs::HI)];
    tuple.extend(zeros());
    tuple.extend([
        BusValue::constant(1),
        column(regs::REG2),
        BusValue::constant(0),
        column(regs::LO),
        column(regs::HI),
    ]);
    tuple.extend(zeros());
    tuple.extend([
        column(regs::TS),
        BusValue::constant(0),
        BusValue::constant(1),
        BusValue::constant(0),
        BusValue::constant(0),
    ]);
    pieces.push(truth_piece(
        "REGS",
        vec![BusInteraction::receiver(
            BusId::Memw,
            Multiplicity::Column(regs::MU),
            tuple,
        )],
        regs,
        regs::MU,
    ));
    Bench { pieces }
}

fn honest_bench(p: &Arith256Operation) -> Bench {
    let c = &p.call;
    bench_with(
        p,
        data_page([p.addr_x, p.addr_y, p.addr_m], [c.x, c.y, c.m]),
        [p.addr_y, p.addr_m, c.op as u64, p.addr_x],
        bus_interactions(),
        |_| {},
    )
}

/// ★ An honest call of each operation is accepted on the bench: its twelve
/// word messages (`Y`'s four reads at `T`, `M`'s at `T + 1`, `X`'s four
/// accesses at `T + 2` leaving `D`) balance against MEMW_W and PAGE_W, its
/// call and its four registers are answered, every constraint holds; and so
/// with the operands aliased: `X = Y` (a square), `Y = M`, `X = M`, all three
/// at one address, and `Y` overlapping `M` by three words.
#[test]
fn an_honest_call_is_accepted_with_any_aliasing() {
    let m = [0x1234_5678_9ABC_DEF1, 0x0FED_CBA9_8765_4321, 7, 1 << 62];
    let x = [u64::MAX - 5, 0x5555_5555_5555_5555, 99, (1 << 62) - 3];
    let y = [0xDEAD_BEEF, u64::MAX, 0xABCD, 0x3FFF_FFFF_FFFF_FFF0];
    for o in ArithOp::ALL {
        let b = honest_bench(&op(o, x, y, m));
        let v = verdict(&b);
        assert!(v.accepted(), "{o:?}: {v:?}");
        let active = (0..b.piece("MEMW_W").trace.num_rows())
            .filter(|&r| b.get("MEMW_W", r, mw::MU_ACCESS) != FE::zero())
            .count();
        assert_eq!(active, 12);
    }
    let shifted = |v: U256| [v[1], v[2], v[3], v[3]];
    for (o, (vx, vy, vm), addresses) in [
        (ArithOp::Mul, (x, x, m), [AX, AX, AM]),
        (ArithOp::Mul, (x, m, m), [AX, AM, AM]),
        (ArithOp::Add, (m, y, m), [AM, AY, AM]),
        (ArithOp::Sub, (m, m, m), [AM, AM, AM]),
        (ArithOp::Mul, (x, m, shifted(m)), [AX, AM, AM + 8]),
    ] {
        let p = op_at(o, vx, vy, vm, addresses);
        let v = verdict(&honest_bench(&p));
        assert!(v.accepted(), "{o:?} at {addresses:x?}: {v:?}");
    }
}

/// The bench of `p`'s call with the table's trace `trace` (its row 0's
/// messages replayed) and the CPU's call of `syscall` at [`TS`].
fn bench_of(p: &Arith256Operation, trace: Table, syscall: u64) -> Bench {
    let c = &p.call;
    call_bench(
        NAME,
        trace,
        bus_interactions(),
        arith_constraints,
        data_page([p.addr_x, p.addr_y, p.addr_m], [c.x, c.y, c.m]),
        &[
            (11u64, p.addr_y, TS),
            (12, p.addr_m, TS + 1),
            (13, c.op as u64, TS + 1),
            (10, p.addr_x, TS + 2),
        ],
        syscall,
    )
}

/// ★ The call binds one row to the CPU's one ARITH256 call at `T` (the
/// `Ecall` receive), against a fixed CPU dispatch, as the divide table's
/// test does for its own:
/// - the row dropped (a padding row, the register file's four reads gone
///   with it): the CPU's call is unanswered, refused on the Ecall bus alone;
///   control: the same bench with the CPU making no call, accepted;
/// - the row twice: refused, the Ecall bus among the refusing buses;
/// - the CPU's call numbered as the divide's instead: refused on the Ecall
///   bus alone.
#[test]
fn the_ecall_binds_one_row_to_the_cpus_call() {
    use executor::arith::ARITH256_DIV_SYSCALL_NUMBER;
    let p = op(ArithOp::Mul, [5, 6, 7, 8], [1, 2, 3, 4], [9, 9, 9, 9]);
    assert!(verdict(&honest_bench(&p)).accepted(), "the honest call");

    let mut padding = generate_arith256_trace(&[p]);
    for c in 0..cols::NUM_COLUMNS {
        padding.main_table.set(0, c, FE::zero());
    }
    let mut dropped = bench_of(&p, padding, ARITH256_SYSCALL_NUMBER);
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

    let twice = bench_of(
        &p,
        generate_arith256_trace(&[p, p]),
        ARITH256_SYSCALL_NUMBER,
    );
    let v = verdict(&twice);
    assert!(!v.accepted(), "the row twice: {v:?}");
    assert_eq!(v.left_on(BusId::Ecall).len(), 1, "the row twice: {v:?}");

    let other = bench_of(
        &p,
        generate_arith256_trace(&[p]),
        ARITH256_DIV_SYSCALL_NUMBER,
    );
    let v = verdict(&other);
    assert!(
        v.refused_only_on(BusId::Ecall),
        "the divide's number: {v:?}"
    );
}

/// ★ The operation register names the flag: an honest add row whose `x13`
/// holds 0 (a multiply) is refused on the register bus alone. Control: the
/// row's `x13` read and the register file's taken out, accepted: nothing
/// else binds the row's operation to the call's.
#[test]
fn the_operation_register_names_the_flag() {
    let p = op(ArithOp::Add, [5, 6, 7, 8], [1, 2, 3, 4], [9, 9, 9, 9]);
    let c = &p.call;
    let page = data_page([p.addr_x, p.addr_y, p.addr_m], [c.x, c.y, c.m]);
    let forged = bench_with(
        &p,
        page.clone(),
        [AY, AM, 0, AX],
        bus_interactions(),
        |_| {},
    );
    let v = verdict(&forged);
    assert!(v.refused_only_on(BusId::Memw), "{v:?}");

    let x13 = |bi: &BusInteraction| {
        bi.bus_id == u64::from(BusId::Memw)
            && bi
                .values
                .get(9)
                .is_some_and(|v| *v == BusValue::constant(26))
    };
    let mut control = bench_with(
        &p,
        page,
        [AY, AM, 0, AX],
        without(&bus_interactions(), x13),
        |_| {},
    );
    // The register file without its x13 row.
    let file = control.piece_mut("REGS");
    file.trace.main_table.set(2, regs::MU, FE::zero());
    let v = verdict(&control);
    assert!(v.accepted(), "the control: {v:?}");
}

/// ★ `X`'s messages carry the row's limbs: a row computing on `X' ≠ X` (its
/// `D'` honest for `X'`) while memory holds `X` is refused on the word bus
/// alone (its accesses consume tokens with the old word `X'` that nothing
/// minted). Control: memory holding `X'`, accepted.
#[test]
fn the_x_messages_carry_the_rows_limbs() {
    let (x, y, m) = ([5, 6, 7, 8], [1, 2, 3, 4], [9, 9, 9, 9]);
    let x2 = [5, 6, 7, 9];
    let p = op(ArithOp::Mul, x2, y, m);
    let held = data_page([AX, AY, AM], [x, y, m]);
    let v = verdict(&bench_with(
        &p,
        held,
        [AY, AM, 0, AX],
        bus_interactions(),
        |_| {},
    ));
    assert!(v.refused_only_on(BusId::MemWord), "{v:?}");
    let v = verdict(&honest_bench(&p));
    assert!(v.accepted(), "the control: {v:?}");
}

/// ★ A call with `X` at `8k + 4`, which the executor refuses and a forger
/// lays out by hand: its accesses name keys no PAGE_W row mints, refused on
/// the word bus alone.
#[test]
fn an_unaligned_operand_reads_words_nothing_minted() {
    let p = op_at(
        ArithOp::Add,
        [5, 6, 7, 8],
        [1, 2, 3, 4],
        [9, 9, 9, 9],
        [AX + 4, AY, AM],
    );
    let c = &p.call;
    let page = data_page([AX, AY, AM], [c.x, c.y, c.m]);
    let v = verdict(&bench_with(
        &p,
        page,
        [AY, AM, 1, AX + 4],
        bus_interactions(),
        |_| {},
    ));
    assert!(v.refused_only_on(BusId::MemWord), "{v:?}");
    let left = v.left_on(BusId::MemWord);
    assert!(left.iter().all(|(t, _)| t[0] % 8 == 4), "{v:?}");
}

/// ★ The word format's census takes ARITH256 (its messages at the call's
/// timestamps and multiplicity, keys from register reads, written words
/// checked), and refuses it with any one of the 16 `IS_HALF` checks on `D`'s
/// limbs taken out: every word the call writes is canonical. (The census asks
/// nothing of a read word's limbs, whose halves a token already fixes; their
/// checks hold the identity's integer argument, pinned by
/// `a_limb_split_out_of_range_is_refused_by_its_check`.)
#[test]
fn every_written_limb_is_held_by_the_census() {
    let name = format!("{NAME}[0]");
    let eval = Some((arith_constraints as fn(&[FE]) -> Vec<FE>, cols::NUM_COLUMNS));
    let honest = bus_interactions();
    super::super::word_memory_tests::census_table_with(&name, &honest, 0, eval)
        .unwrap_or_else(|e| panic!("{e}"));
    for c in cols::D..cols::D + LIMBS {
        let mutant = without(&honest, is_half_of(c));
        assert!(
            super::super::word_memory_tests::census_table_with(&name, &mutant, 0, eval).is_err(),
            "limb column {c} unchecked: the census passed"
        );
    }
}

/// PAGE_W's `OFFSET`, preprocessed: the bench's page holds it (sanity of the
/// helper this file builds its pages with).
#[test]
fn the_data_page_is_preprocessed() {
    let page = data_page([AX, AY, AM], [[1; 4], [2; 4], [3; 4]]);
    let piece = page_piece(&page, &FinalWordMap::new());
    assert_eq!(piece.name, page_name(DATA));
    assert!(!piece.preprocessed[pw::OFFSET].is_empty());
}
