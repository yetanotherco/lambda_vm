//! Field-call AIRs (`tables::fp381`) on hand-built rows and, for their
//! memory side, on the word format's bench (`tables::word_memory_tests`):
//! every honest row holds; the reference is `num-bigint`'s; and each check a
//! row carries is shown load-bearing by a forgery it alone refuses, with a
//! control (the check taken out) that accepts it. The same suite runs on all
//! four fields.

use std::collections::HashMap;

use num_bigint::{BigInt, BigUint};
use num_traits::{One, Signed, Zero};
use stark::constraints::builder::ConstraintSet;
use stark::lookup::{BusInteraction, BusValue, Multiplicity};

use executor::fp381::{P, Value, field_op};

use super::*;
use crate::tables::memw_w::{self, MemwWordConstraints, MemwWordRow, MessageKind, cols as mw};
use crate::tables::page::{DEFAULT_PAGE_SIZE, PageConfig};
use crate::tables::page_w::{self, FinalWordMap, FinalWordState};
use crate::tables::word_memory::{WORD_BYTES, column};
use crate::tables::word_memory_tests::{
    Bench, Piece, Table, census_table_with, constraint_values, multiplicity, page_piece, table,
    verdict,
};

// ---- values ----

/// A deterministic stream with runs of zeros, ones and edges in its limbs.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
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

    /// A value of `1..=6` significant limbs.
    fn value(&mut self, field: Field) -> U384 {
        let top = 1 + (self.next() % field.words() as u64) as usize;
        std::array::from_fn(|i| if i < top { self.limb() } else { 0 })
    }

    fn pair(&mut self, field: Field) -> Value {
        [self.value(field), self.value(field)]
    }
}

fn big(v: &[u64]) -> BigUint {
    v.iter()
        .rev()
        .fold(BigUint::zero(), |acc, &l| (acc << 64) + BigUint::from(l))
}

fn p_big(field: Field) -> BigUint {
    match field {
        Field::Fp | Field::Fp2 => big(&P),
        Field::Fp254 | Field::Fp2Bn254 => {
            "21888242871839275222246405745257275088696311157297823662689037894645226208583"
                .parse()
                .unwrap()
        }
    }
}

fn of_big(v: &BigUint) -> U384 {
    let digits = v.to_u64_digits();
    assert!(digits.len() <= 6, "a 384-bit value");
    std::array::from_fn(|i| digits.get(i).copied().unwrap_or(0))
}

fn reduce(field: Field, v: &U384) -> U384 {
    of_big(&(big(v) % p_big(field)))
}

fn int(v: &BigUint) -> BigInt {
    BigInt::from(v.clone())
}

/// `v`'s 16-bit limbs, `n` of them.
fn limbs_of(v: &BigUint, n: usize) -> Vec<i64> {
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

/// The integer of 16-bit limbs (any of them out of range).
fn value_of(limbs: &[i64]) -> BigInt {
    limbs
        .iter()
        .rev()
        .fold(BigInt::zero(), |acc, &l| (acc << 16) + BigInt::from(l))
}

const TS: u64 = 40;
const DATA: u64 = 0x4_0000;
const AD: u64 = DATA + 0x100;
const AX: u64 = DATA + 0x200;
const AY: u64 = DATA + 0x300;

/// The operation `o` on `x`, `y` in `field`, at `[result, X, Y]`.
fn op_at(field: Field, o: FieldOp, x: Value, y: Value, [ad, ax, ay]: [u64; 3]) -> Fp381Operation {
    let trim = |mut v: Value| {
        v[field.components()..].fill([0; 6]);
        for component in &mut v[..field.components()] {
            component[field.words()..].fill(0);
        }
        v
    };
    Fp381Operation {
        timestamp: TS,
        addr_d: ad,
        addr_x: ax,
        addr_y: ay,
        call: FieldCall::new(field, o, trim(x), trim(y)).unwrap(),
    }
}

fn op(field: Field, o: FieldOp, x: Value, y: Value) -> Fp381Operation {
    op_at(field, o, x, y, [AD, AX, AY])
}

/// Honest calls of every operation: the edges (zero, one, `p − 1`, `p`,
/// the largest operand) against each other, and random reduced and unreduced operands.
fn honest_ops(field: Field, n: usize, seed: u64) -> Vec<Fp381Operation> {
    let mut rng = Rng(seed);
    let max = std::array::from_fn(|i| if i < field.words() { u64::MAX } else { 0 });
    let pm1 = of_big(&(p_big(field) - BigUint::one()));
    let one = [1, 0, 0, 0, 0, 0];
    let edges = [[0u64; 6], one, pm1, *field.modulus(), max];
    let mut out = Vec::new();
    let mut add = |o, x, y: Value| {
        if o != FieldOp::Inv
            || y[..field.components()]
                .iter()
                .any(|v| reduce(field, v) != [0; 6])
        {
            out.push(op(field, o, x, y));
        }
    };
    for o in FieldOp::ALL {
        for a in edges {
            for b in edges {
                add(o, [a, b], [b, a]);
                add(o, [a, a], [b, b]);
            }
        }
    }
    for _ in 0..n {
        let (x, y) = (rng.pair(field), rng.pair(field));
        let (xr, yr) = (x.map(|v| reduce(field, &v)), y.map(|v| reduce(field, &v)));
        for o in FieldOp::ALL {
            add(o, x, y);
            add(o, xr, yr);
            add(o, xr, xr);
            add(o, x, yr);
        }
    }
    out
}

// ---- one row ----

fn row_of(field: Field, ops: &[Fp381Operation], r: usize) -> Vec<FE> {
    let t = generate_fp381_trace(field, ops);
    (0..Layout::of(field).num_columns())
        .map(|c| *t.get_main(r, c))
        .collect()
}

pub(in crate::tables) fn census_rows(field: Field) -> Vec<Vec<FE>> {
    let mut rng = Rng(43);
    FieldOp::ALL
        .map(|operation| {
            let call = op(field, operation, rng.pair(field), rng.pair(field));
            row_of(field, &[call], 0)
        })
        .into()
}

pub(in crate::tables) fn constraints_of(field: Field) -> fn(&[FE]) -> Vec<FE> {
    match field {
        Field::Fp => |row| constraint_values(&Fp381Constraints { field: Field::Fp }, row),
        Field::Fp2 => |row| constraint_values(&Fp381Constraints { field: Field::Fp2 }, row),
        Field::Fp254 => |row| {
            constraint_values(
                &Fp381Constraints {
                    field: Field::Fp254,
                },
                row,
            )
        },
        Field::Fp2Bn254 => |row| {
            constraint_values(
                &Fp381Constraints {
                    field: Field::Fp2Bn254,
                },
                row,
            )
        },
    }
}

fn failing(field: Field, row: &[FE]) -> Vec<usize> {
    constraints_of(field)(row)
        .iter()
        .enumerate()
        .filter(|(_, v)| **v != FE::zero())
        .map(|(i, _)| i)
        .collect()
}

fn fe(v: i64) -> FE {
    fe_from_i64(v)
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

/// What a verifier would refuse one row for, read on the row alone: a
/// constraint that does not vanish, or a range lookup whose value is not in
/// its table. The other buses balance against other tables (the bench).
fn refusal(field: Field, interactions: &[BusInteraction], row: &[FE]) -> Option<String> {
    let f = failing(field, row);
    if !f.is_empty() {
        return Some(format!("constraints {f:?}"));
    }
    unanswered(interactions, row)
}

/// Whether `row` is accepted with the constraints at `skip` taken out (the
/// mutant [`Fp381Mutant`]): every other constraint holds and every range
/// lookup is answered.
fn accepted_without(field: Field, skip: &[usize], row: &[FE]) -> bool {
    constraint_values(&Fp381Mutant(field, skip.to_vec()), row)
        .iter()
        .all(|v| *v == FE::zero())
        && unanswered(&bus_interactions(field), row).is_none()
}

/// `interactions` less those `drop` names (at least one).
fn without(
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
fn is_half_of(c: usize) -> impl Fn(&BusInteraction) -> bool {
    move |bi| {
        bi.bus_id == u64::from(BusId::IsHalfword)
            && bi.values.first().and_then(single_column) == Some(c)
    }
}

/// A component's `SUB` limbs for a row whose `D` limbs are `d` (in range).
fn sub_of(field: Field, d: &[i64]) -> Vec<i64> {
    let width: BigInt = BigInt::one() << (64 * field.words());
    let v = value_of(d) + &width - int(&p_big(field));
    let v: BigInt = ((v % &width) + &width) % &width;
    limbs_of(&v.to_biguint().expect("non-negative"), d.len())
}

/// A component and how its carries are laid out: a carry's `(LO, HI)`.
type PutCarry<'a> = (usize, &'a dyn Fn(FE) -> (FE, FE));

/// A row from its limbs: `base`'s leading columns, `l`'s limbs and flags,
/// the integer chain's carries, but for the component `put` names, whose
/// chain is solved in the field and laid out by its function; `sub` as each
/// component's `SUB` (the one of `l.d` when `None`).
fn row_from(
    base: &[FE],
    l: &RowLimbs,
    put: Option<PutCarry<'_>>,
    sub: Option<&[Vec<i64>]>,
) -> Vec<FE> {
    let layout = l.layout;
    let field = layout.field;
    let mut row = base.to_vec();
    let set = |row: &mut Vec<FE>, start: usize, v: &[i64]| {
        for (k, &x) in v.iter().enumerate() {
            row[start + k] = fe(x);
        }
    };
    set(&mut row, layout.x(0), &l.x);
    set(&mut row, layout.y(0), &l.y);
    set(&mut row, layout.d(0), &l.d);
    set(&mut row, layout.q(0), &l.q);
    for (k, &f) in l.flags.iter().enumerate() {
        row[cols::F_MUL + k] = fe(f);
    }
    row[cols::MU] = fe(l.mu);
    for c in 0..l.layout.components {
        match put.filter(|(of, _)| *of == c) {
            None => {
                let (carries, _) = l.carries(c);
                for (k, &carry) in carries.iter().take(layout.carries()).enumerate() {
                    let (lo, hi) = split_carry(carry);
                    row[layout.lo(c) + k] = FE::from(lo);
                    row[layout.hi(c) + k] = fe(hi);
                }
            }
            Some((_, put)) => {
                // The chain solved in the field: C_k = (C_{k−1} + S_k) / 2^16.
                let inv = FE::from(1u64 << 16).inv().expect("invertible");
                let mut carry = FE::zero();
                for (k, &s) in l.terms(c).iter().take(layout.carries()).enumerate() {
                    carry = (carry + fe(s)) * inv;
                    let (lo, hi) = put(carry);
                    row[layout.lo(c) + k] = lo;
                    row[layout.hi(c) + k] = hi;
                }
            }
        }
        let s = match sub {
            Some(sub) => sub[c].clone(),
            None => sub_of(field, &l.d[layout.limbs() * c..layout.limbs() * (c + 1)]),
        };
        set(&mut row, layout.sub(c), &s);
    }
    row
}

/// The forward numerator for the multiply/add/subtract mutation tests.
fn numerator(l: &RowLimbs, c: usize) -> BigInt {
    let layout = l.layout;
    let part = |v: &[i64], c: usize| value_of(&v[layout.limbs() * c..layout.limbs() * (c + 1)]);
    let product = match (l.layout.components, c) {
        (1, _) => part(&l.x, 0) * part(&l.y, 0),
        (_, 0) => part(&l.x, 0) * part(&l.y, 0) - part(&l.x, 1) * part(&l.y, 1),
        _ => part(&l.x, 0) * part(&l.y, 1) + part(&l.x, 1) * part(&l.y, 0),
    };
    assert_eq!(l.flags[3], 0, "a forward numerator requires F_INV=0");
    let [f_mul, f_add, f_sub, _] = l.flags.map(BigInt::from);
    &f_mul * product + (&f_add + &f_sub) * part(&l.x, c) + (f_add - f_sub) * part(&l.y, c)
}

/// Puts into `l` component `c`'s quotient for the result `d` (any integer
/// congruent to the numerator), and `d`'s limbs.
fn solve(l: &mut RowLimbs, c: usize, d: &BigInt) {
    let layout = l.layout;
    let field = layout.field;
    let n = numerator(l, c);
    let p = int(&p_big(field));
    let diff = n - d;
    assert!((&diff % &p).is_zero(), "d is congruent to the numerator");
    let biased: BigInt = diff / &p + (BigInt::one() << (64 * field.words() + 15));
    assert!(!biased.is_negative());
    let q = limbs_of(
        &biased.to_biguint().expect("non-negative"),
        layout.quotient_limbs(),
    );
    l.q[layout.quotient_limbs() * c..layout.quotient_limbs() * (c + 1)].copy_from_slice(&q);
    let dl = limbs_of(&d.to_biguint().expect("non-negative"), layout.limbs());
    l.d[layout.limbs() * c..layout.limbs() * (c + 1)].copy_from_slice(&dl);
}

/// A multiply whose result leaves room above and below (`0 < D < p − 1`).
fn roomy(field: Field) -> Fp381Operation {
    let x = [
        [
            u64::MAX - 5,
            0x5555_5555_5555_5555,
            99,
            7,
            11,
            (1 << 60) - 3,
        ],
        [3, 0, 0x1234, 0, 0, 1 << 59],
    ];
    let y = [
        [0xDEAD_BEEF, u64::MAX, 0xABCD, 0, 5, 0x0FFF_FFFF_FFFF_FFF0],
        [9, 8, 7, 6, 5, 4],
    ];
    op(field, FieldOp::Mul, x, y)
}

// =========================================================================
// The shape and the honest rows
// =========================================================================

#[test]
fn the_shape_is_counted() {
    for (field, columns, constraints, interactions, messages, halves, pairs) in [
        (Field::Fp, 228, 66, 215, 18, 168, 24),
        (Field::Fp2, 443, 126, 424, 36, 336, 47),
        (Field::Fp254, 156, 46, 145, 12, 112, 16),
        (Field::Fp2Bn254, 299, 86, 284, 24, 224, 31),
    ] {
        let layout = Layout::of(field);
        let set = Fp381Constraints { field };
        assert_eq!(layout.num_columns(), columns);
        assert_eq!(set.meta().len(), layout.num_constraints());
        assert_eq!(layout.num_constraints(), constraints);
        assert_eq!(set.max_degree(), 3);
        let bi = bus_interactions(field);
        // The quotient's top halfword (limb `L` of each component's `Q`) has
        // its `IS_HALF` at `MU`, by name: no forgery test moves that limb (a
        // wrong value there cannot satisfy the identity with in-range
        // carries), so this is what pins its check.
        for c in 0..layout.components {
            let top = layout.q(c) + layout.limbs();
            assert_eq!(layout.quotient_limbs(), layout.limbs() + 1);
            assert!(
                bi.iter().any(|b| b.bus_id == u64::from(BusId::IsHalfword)
                    && b.multiplicity == Multiplicity::Column(cols::MU)
                    && single_column(&b.values[0]) == Some(top)),
                "{field:?}: component {c}'s top quotient limb (column {top}) has no IS_HALF"
            );
        }
        assert_eq!(bi.len(), interactions);
        let count = |bus: BusId| bi.iter().filter(|b| b.bus_id == u64::from(bus)).count();
        assert_eq!(count(BusId::Ecall), 1);
        assert_eq!(count(BusId::Memw), 4);
        assert_eq!(count(BusId::MemWordMsg), messages);
        assert_eq!(count(BusId::IsHalfword), halves);
        assert_eq!(count(BusId::AreBytes), pairs);
        assert!(
            bi.iter()
                .all(|b| b.multiplicity == Multiplicity::Column(cols::MU)),
            "every interaction at MU"
        );
        // Every limb column has its range check, and only limb columns do.
        let checked: Vec<usize> = bi
            .iter()
            .filter(|b| b.bus_id == u64::from(BusId::IsHalfword))
            .map(|b| single_column(&b.values[0]).expect("one column"))
            .collect();
        let want: Vec<usize> = (cols::FIXED..layout.hi(0))
            .chain(layout.sub(0)..layout.num_columns())
            .collect();
        assert_eq!(checked, want);
        assert_eq!(
            value_of(&limbs16(field.modulus()).map(i64::from)),
            int(&p_big(field)),
            "the modulus's limbs"
        );
        assert_eq!(
            field.syscall_number(),
            (-19i64 - field.index() as i64) as u64
        );
    }
}

/// ★ The reference (`executor::fp381`) is `num-bigint`'s on random and edge
/// operands and every operation: `D = N mod p`, and the quotient it
/// returns is `(N − D)/p` with its offset.
#[test]
fn the_reference_is_num_bigints() {
    for field in Field::ALL {
        let p = int(&p_big(field));
        for o in honest_ops(field, 400, 0x1234_5678_9ABC_DEF1) {
            let call = &o.call;
            let b = |v: &U384| int(&big(v));
            let (x, y) = (call.x.map(|v| b(&v)), call.y.map(|v| b(&v)));
            let n: Vec<BigInt> = match (call.op, field.components()) {
                (FieldOp::Inv, components) => {
                    let d = call.answer.d.map(|v| b(&v));
                    let mut product = vec![&d[0] * &y[0]];
                    if components == 2 {
                        product[0] -= &d[1] * &y[1];
                        product.push(&d[0] * &y[1] + &d[1] * &y[0]);
                    }
                    for c in 0..components {
                        let diff = &product[c] - u8::from(c == 0);
                        assert!((&diff % &p).is_zero() && d[c] < p);
                        assert_eq!(
                            int(&big(&call.answer.q[c])),
                            diff / &p + (BigInt::one() << (64 * field.words() + 15))
                        );
                    }
                    continue;
                }
                (FieldOp::Add, _) => vec![&x[0] + &y[0], &x[1] + &y[1]],
                (FieldOp::Sub, _) => vec![&x[0] - &y[0], &x[1] - &y[1]],
                (FieldOp::Mul, 1) => vec![&x[0] * &y[0]],
                (FieldOp::Mul, _) => {
                    vec![&x[0] * &y[0] - &x[1] * &y[1], &x[0] * &y[1] + &x[1] * &y[0]]
                }
            };
            let answer = field_op(field, call.op, &call.x, &call.y).unwrap();
            assert_eq!(answer, call.answer);
            for c in 0..field.components() {
                let d: BigInt = ((&n[c] % &p) + &p) % &p;
                assert_eq!(b(&answer.d[c]), d, "{field:?} {:?} component {c}", call.op);
                let q: BigInt = (&n[c] - &d) / &p + (BigInt::one() << (64 * field.words() + 15));
                assert_eq!(int(&big(&answer.q[c])), q);
                assert!(q < BigInt::one() << 400 && !q.is_negative());
            }
        }
    }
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

/// ★ Every honest call's row satisfies every constraint and every range
/// lookup, with exact carries well inside their checks; a padding row is all
/// zero and satisfies them too; the narrow fill holds the wide one's cells.
#[test]
fn every_honest_row_holds() {
    for field in Field::ALL {
        let ops = honest_ops(field, 150, 3);
        let layout = Layout::of(field);
        let interactions = bus_interactions(field);
        let t = generate_fp381_trace(field, &ops);
        for (r, o) in ops.iter().enumerate() {
            assert_eq!(check_row(o, &mut [[0; MAX_CARRIES]; 2]), Ok(()));
            let row: Vec<FE> = (0..layout.num_columns())
                .map(|c| *t.get_main(r, c))
                .collect();
            assert_eq!(
                refusal(field, &interactions, &row),
                None,
                "{field:?} row {r}: {:?}",
                o.call
            );
            let limbs = RowLimbs::of(o);
            for c in 0..layout.components {
                let (carries, exact) = limbs.carries(c);
                assert!(exact);
                assert!(carries.iter().all(|k| k.abs() < 5 << 20), "within ±2^22.33");
            }
        }
        let padding: Vec<FE> = (0..layout.num_columns())
            .map(|c| *t.get_main(t.num_rows() - 1, c))
            .collect();
        assert!(ops.len() < t.num_rows(), "the table has a padding row");
        assert!(padding.iter().all(|v| *v == FE::zero()));
        assert_eq!(refusal(field, &interactions, &padding), None);

        let narrow =
            try_generate_fp381_trace_as(field, &ops, t.num_rows(), TraceForm::Narrow).unwrap();
        let again =
            try_generate_fp381_trace_as(field, &ops, t.num_rows(), TraceForm::Narrow).unwrap();
        assert_eq!(words(&narrow), words(&t));
        assert_eq!(words(&again), words(&t));
    }
}

/// The arithmetic depends on Y, D and Q. X still has a bound memory read.
#[test]
fn an_inverse_binds_y_and_the_result() {
    for field in Field::ALL {
        let layout = Layout::of(field);
        let sample = roomy(field).call;
        let call = op(field, FieldOp::Inv, sample.x, sample.y);
        let row = row_of(field, &[call], 0);
        assert!(failing(field, &row).is_empty());
        for c in 0..layout.components {
            for col in [layout.y(c), layout.d(c), layout.q(c), cols::F_INV] {
                let mut changed = row.clone();
                changed[col] += FE::one();
                assert!(!failing(field, &changed).is_empty());
            }
            let mut changed = row.clone();
            changed[layout.x(c)] += FE::one();
            assert!(failing(field, &changed).is_empty());
        }
    }
}

/// ★ An inversion of a `Y` that is zero modulo `p` (each multiple of `p`
/// that fits the width, as either component): the executor refuses it, and
/// three candidate results (`0`, `1`, a sample residue), each with its exact
/// integer quotients and carries, are refused by the identity's unit term
/// alone. That no result at all passes rests on the integer argument, not on
/// these candidates: `D·Y` is then a multiple of `p` in each component, so
/// `D·Y − 1 = Q·p` has no integer solution. A `Y` one above `p` inverts to 1.
#[test]
fn inversion_agrees_with_the_executor_on_residue_classes() {
    use executor::fp381::FieldRefusal;

    let zero = [0; 6];
    let one = [1, 0, 0, 0, 0, 0];
    for field in Field::ALL {
        let layout = Layout::of(field);
        let p = *field.modulus();
        let sample = Rng(0x9182_b8e0).pair(field).map(|v| reduce(field, &v));
        let mut p1 = p;
        p1[0] += 1;
        let modulus = p_big(field);
        let mut multiple = BigUint::zero();
        let mut representatives = Vec::new();
        while multiple.bits() <= 64 * field.words() as u64 {
            representatives.push(of_big(&multiple));
            multiple += &modulus;
        }
        let imaginary = if layout.components == 2 {
            &representatives[..]
        } else {
            &representatives[..1]
        };
        for &imag in imaginary {
            let y = [p1, imag];
            let valid = op(field, FieldOp::Inv, sample, y);
            assert_eq!(valid.call.answer.d, [one, zero]);
            assert_eq!(
                refusal(field, &bus_interactions(field), &row_of(field, &[valid], 0)),
                None
            );
            for &real in &representatives {
                let y = [real, imag];
                assert_eq!(
                    field_op(field, FieldOp::Inv, &[zero, zero], &y),
                    Err(FieldRefusal::InverseOfZero)
                );
                for candidate in [[zero, zero], [one, zero], sample] {
                    // D·Y is a multiple of p in each component. Use its exact
                    // integer quotients and carries, and the candidate's true
                    // canonical bound. Only the real unit term can reject it.
                    let product = op(field, FieldOp::Mul, candidate, y);
                    let mut row = row_of(field, &[product], 0);
                    row[cols::F_MUL] = FE::zero();
                    row[cols::F_INV] = FE::one();
                    for (c, component) in candidate.iter().enumerate().take(layout.components) {
                        let digits = limbs_of(&big(component), layout.limbs());
                        for (k, v) in sub_of(field, &digits).iter().enumerate() {
                            row[layout.x(c) + k] = FE::zero();
                            row[layout.d(c) + k] = fe(digits[k]);
                            row[layout.sub(c) + k] = fe(*v);
                        }
                    }
                    assert_eq!(failing(field, &row), vec![layout.identity(0)]);
                    assert_eq!(unanswered(&bus_interactions(field), &row), None);
                }
            }
        }
        if layout.components == 2 {
            let mut pm1 = p;
            pm1[0] -= 1;
            let pure_imaginary = op(field, FieldOp::Inv, sample, [p, p1]);
            assert_eq!(pure_imaginary.call.answer.d, [zero, pm1]);
            assert_eq!(
                refusal(
                    field,
                    &bus_interactions(field),
                    &row_of(field, &[pure_imaginary], 0)
                ),
                None
            );
        }
    }
}

/// The BITWISE lookups [`bitwise_ops`] lists are the table's sends on every
/// row, as a multiset.
#[test]
fn the_counted_lookups_are_the_tables_sends() {
    for field in Field::ALL {
        let ops = honest_ops(field, 10, 5);
        let t = generate_fp381_trace(field, &ops);
        let mut sent: HashMap<BitwiseOperation, u64> = HashMap::new();
        let interactions = bus_interactions(field);
        for r in 0..t.num_rows() {
            let g = |c: usize| *t.get_main(r, c);
            for bi in &interactions {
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
                    BitwiseOperation::byte_op(
                        BitwiseOperationType::AreBytes,
                        v[0] as u8,
                        v[1] as u8,
                    )
                };
                *sent.entry(l).or_default() += 1;
            }
        }
        let mut counted: HashMap<BitwiseOperation, u64> = HashMap::new();
        for o in &ops {
            let listed = bitwise_ops(o);
            assert_eq!(
                listed.len(),
                Layout::of(field).num_interactions() - 5 - 3 * field.words() * field.components()
            );
            for l in listed {
                *counted.entry(l).or_default() += 1;
            }
        }
        assert!(!sent.is_empty());
        assert_eq!(sent, counted);
    }
}

/// ★ The carry bound, computed over every limb value and every flag: at each
/// position the term `S_k` is within `±2^39`, every carry an honest row can
/// have lies within `±2^22.33` (inside the checks' `[−2^23, 2^23)`), and every
/// constraint's terms stay below `2^40` even with both its carries anywhere
/// in the checked range a forger may choose (`2^16·2^23 + 2^23 + |S_k|`), far
/// below half the field: each identity is an equality over the integers, for
/// any row the checks accept.
#[test]
fn the_carry_bound_is_computed() {
    const GOLDILOCKS: u64 = 0xFFFF_FFFF_0000_0001;
    let top = (1i64 << 16) - 1;
    for field in Field::ALL {
        // Products of two limbs a position, by sign, for the widest component.
        let layout = Layout::of(field);
        let plus = field.components() as i64;
        let minus = plus - 1;
        let (mut c_min, mut c_max) = (0i64, 0i64);
        for k in 0..layout.positions() {
            let xy = if k > 2 * (layout.limbs() - 1) {
                0
            } else {
                (k.saturating_sub(layout.limbs() - 1)..=k.min(layout.limbs() - 1)).count() as i64
            };
            // Q's limbs below the top are in [0, 2^16); the top one, less its
            // offset, in [−2^15, 2^15): either sign.
            let q_low = (k.saturating_sub(layout.limbs() - 1)..=k.min(layout.quotient_limbs() - 2))
                .count() as i64;
            let q_top = i64::from(k >= layout.quotient_limbs() - 1);
            let linear = i64::from(k < layout.limbs());
            let s_max = (plus * xy * top * top).max(2 * top * linear) + q_top * (1 << 15) * top;
            let s_min = -(minus * xy * top * top).max(top * linear)
                - q_low * top * top
                - q_top * (1 << 15) * top
                - top * linear;
            assert!(s_max < 1 << 39 && -s_min < 1 << 39, "position {k}");
            if k < layout.carries() {
                c_max = (c_max + s_max).div_euclid(1 << 16);
                c_min = (c_min + s_min).div_euclid(1 << 16);
                assert!(
                    c_max < 5 << 20 && c_min >= -(5 << 20),
                    "carry {k}: {c_min}..{c_max}"
                );
                let size = (1i128 << 16) * i128::from(c_max.max(-c_min))
                    + i128::from(c_max.max(-c_min))
                    + i128::from(s_max.max(-s_min));
                assert!(size < 1 << 41);
            }
            // A forger's carries: anywhere in the checked [−2^23, 2^23).
            let forged = (1i128 << 39) + (1i128 << 23) + i128::from(s_max.max(-s_min));
            assert!(
                forged < 1 << 40,
                "{field:?} position {k}: {forged} with the checks' extreme carries"
            );
            assert!(forged < i128::from((GOLDILOCKS - 1) / 2));
        }
    }
}

/// ★ The checked fill refuses, naming the call (its row and timestamp), a
/// call whose answer is not its operands': a bit of `D` flipped, `D` at `p`,
/// a bit of `Q` flipped, a quotient past its limbs, and a call of the other
/// field. The unchecked fill lays them
/// out as rows its constraints refuse.
fn the_checked_fill_refuses_a_broken_call_by_name() {
    for field in Field::ALL {
        let ops = vec![roomy(field), roomy(field), roomy(field)];
        assert!(try_generate_fp381_trace_as(field, &ops, 64, TraceForm::Wide).is_ok());
        assert!(try_generate_fp381_trace_as(field, &ops, 2, TraceForm::Wide).is_err());
        let last = field.components() - 1;
        let top = field.words() - 1;
        type Edit = Box<dyn Fn(&mut FieldCall)>;
        let broken: Vec<(&str, Edit)> = vec![
            ("D + 1", Box::new(move |c| c.answer.d[last][0] ^= 1)),
            ("D's top", Box::new(move |c| c.answer.d[last][top] ^= 1)),
            ("D = p", Box::new(move |c| c.answer.d[0] = *field.modulus())),
            ("Q + 1", Box::new(|c| c.answer.q[0][0] ^= 1)),
        ];
        for (what, edit) in broken {
            let mut ops = ops.clone();
            edit(&mut ops[1].call);
            ops[1].timestamp = 444;
            let err = try_generate_fp381_trace_as(field, &ops, 64, TraceForm::Wide)
                .expect_err("a broken call");
            assert!(
                err.contains("call 1 (timestamp 444)") && err.starts_with(name(field)),
                "{what}: {err}"
            );
            let row = row_of(field, &ops, 1);
            assert!(
                refusal(field, &bus_interactions(field), &row).is_some(),
                "{what}: the unchecked row is refused"
            );
        }
        // A quotient past its table width has no row (the columns would drop the
        // excess and hold an honest one).
        let mut past = ops.clone();
        past[2].call.answer.q[0][field.words()] |= 1 << 16;
        assert!(try_generate_fp381_trace_as(field, &past, 64, TraceForm::Wide).is_err());
        let other = Field::ALL[(field.index() + 1) % Field::ALL.len()];
        let err = try_generate_fp381_trace_as(field, &[roomy(other)], 4, TraceForm::Wide)
            .expect_err("a call of the other field");
        assert!(err.contains("call 0"), "{err}");
    }
}

/// ★ A field-call table filled as row ranges at once is the table filled in
/// one pass, column for column and (packed) byte for byte, on every field:
/// ranges of one row, of unequal rows, past the ops (zero rows), of no rows,
/// and one range. The mutant: parts that skip their first row differ.
#[test]
fn a_table_filled_by_row_ranges_is_the_table_filled_in_one_pass() {
    fn cells(t: &crate::tables::gpack::Trace) -> (Vec<Vec<u64>>, Option<Vec<u8>>) {
        let main = &t.main_table;
        let columns = match t.narrow_main() {
            Some(n) => (0..n.cols()).map(|c| n.column(c)).collect(),
            None => (0..main.width)
                .map(|c| (0..main.height).map(|r| *main.get(r, c).value()).collect())
                .collect(),
        };
        (columns, t.narrow_main().map(|n| n.data().to_vec()))
    }
    for field in Field::ALL {
        let ops = honest_ops(field, 2, 7);
        let n = ops.len();
        let rows = n.next_power_of_two() * 2;
        let splits: [Vec<usize>; 4] = [
            vec![0, 1, rows],
            vec![0, 17, n / 2, n / 2, n - 1, rows],
            vec![0, n, n + 3, rows],
            crate::tables::gpack::row_bounds_at(rows, 8, crate::tables::gpack::SPLIT_MAX_PARTS),
        ];
        for form in [TraceForm::Wide, TraceForm::Narrow] {
            let whole = cells(&generate_rows(field, &ops, rows, form));
            for bounds in &splits {
                let split = try_generate_fp381_trace_split_as(
                    field,
                    &ops,
                    rows,
                    form,
                    bounds,
                    widths(field),
                )
                .expect("honest ops");
                assert_eq!(cells(&split), whole, "{field:?} {form:?} {bounds:?}");
            }
            let layout = Layout::of(field);
            let skipped = crate::tables::gpack::generate_main_rows!(
                form,
                widths(field),
                rows,
                layout.num_columns(),
                &splits[3],
                |table, range| fill_range(table, layout, &ops, range.start + 1..range.end)
            );
            assert_ne!(cells(&skipped).0, whole.0, "{field:?} {form:?}: the mutant");
        }
    }
}

#[test]
#[cfg(not(feature = "debug-checks"))]
fn split_fill_packs_with_cold_widths_and_retries_on_overflow() {
    use crate::tables::gpack::thread_counts;

    for field in Field::ALL {
        let hint = WidthHint::new();
        let cols = Layout::of(field).num_columns();
        let mut op = roomy(field);
        op.timestamp = 1;
        let mut ops = vec![op; 4];
        let bounds = [0, 2, 4];
        let narrow = |ops: &[Fp381Operation]| {
            try_generate_fp381_trace_split_as(field, ops, 4, TraceForm::Narrow, &bounds, &hint)
                .expect("honest ops")
        };
        let check = |ops: &[Fp381Operation], trace: &crate::tables::gpack::Trace| {
            let mut wide = generate_rows(field, ops, 4, TraceForm::Wide);
            assert!(wide.pack_main_narrow());
            let want = wide.narrow_main().unwrap();
            let got = trace.narrow_main().unwrap();
            assert_eq!(got.widths(), want.widths(), "{field:?}");
            assert_eq!(got.data(), want.data(), "{field:?}");
        };

        assert!(!hint.known(cols));
        let before = thread_counts();
        let cold = narrow(&ops);
        assert_eq!(thread_counts()[3], before[3] + 1, "{field:?}");
        assert!(hint.known(cols));
        check(&ops, &cold);

        // A later part needs two bytes in a timestamp column learned at one byte.
        ops[3].timestamp = 256;
        let before = thread_counts();
        let retried = narrow(&ops);
        assert_eq!(thread_counts()[2], before[2] + 1, "{field:?}");
        check(&ops, &retried);
    }
}

#[test]
fn split_fill_reports_the_lowest_broken_row() {
    let field = Field::Fp2;
    let mut ops = vec![roomy(field); 8];
    ops[1].call.answer.d[1][0] ^= 1;
    ops[1].timestamp = 444;
    ops[5] = roomy(Field::Fp);
    ops[5].timestamp = 12;
    for form in [TraceForm::Wide, TraceForm::Narrow] {
        let err =
            try_generate_fp381_trace_split_as(field, &ops, 8, form, &[0, 4, 8], widths(field))
                .expect_err("two broken calls");
        assert_eq!(
            err,
            "FP2_381 call 1 (timestamp 444): component 1: the selected field identity does not hold"
        );
    }
}

// =========================================================================
// Forgeries on one row
// =========================================================================

/// ★ A wrong result with its carries solved in the field: `D + 1` and a
/// quotient moved by `δ` with `δ·p ≡ −1` modulo the proof's field, so the
/// integer total is a nonzero multiple of that field's order and every
/// constraint holds with field-valued carries. Refused by the carries'
/// range checks alone, whichever part holds the value. Control: those
/// lookups taken out, accepted.
fn a_wrong_result_solved_in_the_field_is_refused_by_the_carry_checks() {
    let gold = BigUint::from(0xFFFF_FFFF_0000_0001u64);
    for field in Field::ALL {
        let p_mod = (p_big(field) % &gold).to_u64_digits()[0];
        let delta = (FE::zero() - FE::from(p_mod).inv().expect("p is a unit")).canonical_u64();
        let layout = Layout::of(field);
        let o = roomy(field);
        let base = row_of(field, &[o], 0);
        for c in 0..layout.components {
            let mut l = RowLimbs::of(&o);
            let d: BigInt = value_of(&l.d[layout.limbs() * c..layout.limbs() * (c + 1)]) + 1;
            let q: BigInt =
                value_of(&l.q[layout.quotient_limbs() * c..layout.quotient_limbs() * (c + 1)])
                    + BigInt::from(delta);
            let dl = limbs_of(&d.to_biguint().unwrap(), layout.limbs());
            let ql = limbs_of(&q.to_biguint().unwrap(), layout.quotient_limbs());
            l.d[layout.limbs() * c..layout.limbs() * (c + 1)].copy_from_slice(&dl);
            l.q[layout.quotient_limbs() * c..layout.quotient_limbs() * (c + 1)]
                .copy_from_slice(&ql);
            let total: BigInt = numerator(&l, c)
                - (q - (BigInt::one() << (64 * field.words() + 15))) * int(&p_big(field))
                - value_of(&l.d[layout.limbs() * c..layout.limbs() * (c + 1)]);
            assert!(!total.is_zero() && (total % int(&gold)).is_zero());

            let offset = FE::from(CARRY_OFFSET as u64);
            let in_lo = |carry: FE| (carry + offset, FE::zero());
            let inv = FE::from(1u64 << 16).inv().unwrap();
            let in_hi = move |carry: FE| (FE::zero(), (carry + offset) * inv);
            let los = layout.lo(c)..layout.lo(c) + layout.carries();
            let his = layout.hi(c)..layout.hi(c) + layout.carries();
            let lo_check = |bi: &BusInteraction| {
                bi.bus_id == u64::from(BusId::IsHalfword)
                    && bi
                        .values
                        .first()
                        .and_then(single_column)
                        .is_some_and(|col| los.contains(&col))
            };
            let hi_check = |bi: &BusInteraction| {
                bi.bus_id == u64::from(BusId::AreBytes)
                    && bi
                        .values
                        .iter()
                        .filter_map(single_column)
                        .any(|col| his.contains(&col))
            };
            let all = bus_interactions(field);
            for (what, put, mutant) in [
                (
                    "LO",
                    &in_lo as &dyn Fn(FE) -> (FE, FE),
                    without(&all, lo_check),
                ),
                ("HI", &in_hi, without(&all, hi_check)),
            ] {
                let row = row_from(&base, &l, Some((c, put)), None);
                assert_eq!(failing(field, &row), Vec::<usize>::new(), "{what}");
                assert!(
                    unanswered(&all, &row).is_some(),
                    "{field:?} component {c}, carries in {what}: refused by a range check"
                );
                assert_eq!(
                    unanswered(&mutant, &row),
                    None,
                    "{what}: the control accepts"
                );
            }
        }
    }
}

/// ★ A result at or above the modulus, `D + p` with the quotient one less
/// (the integer identity holds, every limb in range), is refused by the
/// bound's closing rule alone. Control: that rule taken out, accepted.
fn a_result_at_or_above_the_modulus_is_refused_only_by_the_bound() {
    for field in Field::ALL {
        let layout = Layout::of(field);
        let o = roomy(field);
        let base = row_of(field, &[o], 0);
        for c in 0..layout.components {
            let mut l = RowLimbs::of(&o);
            let d = value_of(&l.d[layout.limbs() * c..layout.limbs() * (c + 1)]);
            solve(&mut l, c, &(&d + int(&p_big(field))));
            // p + SUB = D' with no carry out: SUB = D.
            let mut sub: Vec<Vec<i64>> = (0..layout.components)
                .map(|k| sub_of(field, &l.d[layout.limbs() * k..layout.limbs() * (k + 1)]))
                .collect();
            sub[c] = limbs_of(&d.to_biguint().unwrap(), layout.limbs());
            let row = row_from(&base, &l, None, Some(&sub));
            let closing = layout.bound(c) + layout.bound_words() - 1;
            assert_eq!(failing(field, &row), vec![closing], "{field:?} {c}");
            assert_eq!(unanswered(&bus_interactions(field), &row), None);
            assert!(accepted_without(field, &[closing], &row), "the control");
        }
    }
}

/// ★ The bound's carries are held to bits: `D + p` with a `SUB` that closes
/// the chain only modulo the proof's field (`p + SUB − D' = 2^384` plus a
/// multiple of that field's order) is refused by the chain's bit rules
/// alone. Control: those taken out, accepted.
#[test]
fn the_bound_carries_are_held_to_bits() {
    let gold = BigInt::from(0xFFFF_FFFF_0000_0001u64);
    for field in Field::ALL {
        let layout = Layout::of(field);
        let o = roomy(field);
        let base = row_of(field, &[o], 0);
        for c in 0..layout.components {
            let mut l = RowLimbs::of(&o);
            let d = value_of(&l.d[layout.limbs() * c..layout.limbs() * (c + 1)]);
            solve(&mut l, c, &(&d + int(&p_big(field))));
            // SUB' = D + 2^384 − m·gold, the least m that brings it below 2^384.
            let m: BigInt = &d / &gold + 1;
            let s: BigInt = &d + (BigInt::one() << (64 * field.words())) - m * &gold;
            let mut sub: Vec<Vec<i64>> = (0..layout.components)
                .map(|k| sub_of(field, &l.d[layout.limbs() * k..layout.limbs() * (k + 1)]))
                .collect();
            sub[c] = limbs_of(&s.to_biguint().unwrap(), layout.limbs());
            let row = row_from(&base, &l, None, Some(&sub));
            let bits: Vec<usize> =
                (layout.bound(c)..layout.bound(c) + layout.bound_words() - 1).collect();
            let f = failing(field, &row);
            assert!(
                !f.is_empty() && f.iter().all(|i| bits.contains(i)),
                "{field:?} {c}: {f:?}"
            );
            assert_eq!(unanswered(&bus_interactions(field), &row), None);
            assert!(accepted_without(field, &bits, &row), "the control");
        }
    }
}

/// ★ A residue of `N + 2^(2w)` for operand width `w` with its
/// quotient is refused by the identity's last position alone: the closing
/// rule that sets the final carry to zero. Control: that position taken out, accepted.
fn a_residue_off_by_the_full_product_width_is_refused_by_the_closing_rule() {
    for field in Field::ALL {
        let p = int(&p_big(field));
        let layout = Layout::of(field);
        let o = roomy(field);
        let base = row_of(field, &[o], 0);
        for c in 0..layout.components {
            let mut l = RowLimbs::of(&o);
            let honest = value_of(&l.d[layout.limbs() * c..layout.limbs() * (c + 1)]);
            let lifted: BigInt = numerator(&l, c) + (BigInt::one() << (128 * field.words()));
            let d: BigInt = ((&lifted % &p) + &p) % &p;
            assert_ne!(d, honest);
            // Q' and D' of the lifted numerator, laid out against N.
            let biased: BigInt = (&lifted - &d) / &p + (BigInt::one() << (64 * field.words() + 15));
            let q = limbs_of(&biased.to_biguint().unwrap(), layout.quotient_limbs());
            l.q[layout.quotient_limbs() * c..layout.quotient_limbs() * (c + 1)].copy_from_slice(&q);
            let dl = limbs_of(&d.to_biguint().unwrap(), layout.limbs());
            l.d[layout.limbs() * c..layout.limbs() * (c + 1)].copy_from_slice(&dl);
            let row = row_from(&base, &l, None, None);
            let last = layout.identity(c) + layout.positions() - 1;
            assert_eq!(failing(field, &row), vec![last], "{field:?} {c}");
            assert_eq!(unanswered(&bus_interactions(field), &row), None);
            assert!(accepted_without(field, &[last], &row), "the control");
        }
    }
}

/// ★ Each position's identity reads its two carries: a carry's low part
/// moved by one breaks exactly its own position and the next.
#[test]
fn each_carry_identity_reads_its_two_carries() {
    for field in Field::ALL {
        let layout = Layout::of(field);
        for o in FieldOp::ALL {
            let mut call = roomy(field);
            call.call = FieldCall::new(field, o, call.call.x, call.call.y).unwrap();
            let base = row_of(field, &[call], 0);
            for c in 0..layout.components {
                for k in 0..layout.carries() {
                    let mut row = base.clone();
                    row[layout.lo(c) + k] += FE::one();
                    let at = layout.identity(c) + k;
                    assert_eq!(failing(field, &row), vec![at, at + 1], "{o:?} carry {k}");
                }
            }
        }
    }
}

/// ★ The flag rules: a row with no flag (its numerator zero, so it would
/// write 0 for any operands while `x13` reads 0, a multiply) is refused by
/// the flags' sum alone; a row with `F_MUL = −1`, `F_ADD = F_SUB = 1` (sum
/// 1, the numerator `2X − X·Y`) by `F_MUL`'s bit rule alone. Controls: each
/// rule taken out, accepted.
fn each_flag_rule_refuses_its_row() {
    for field in Field::ALL {
        let layout = Layout::of(field);
        let o = roomy(field);
        let base = row_of(field, &[o], 0);
        let p = int(&p_big(field));
        let forge = |flags: [i64; 4]| -> Vec<FE> {
            let mut l = RowLimbs::of(&o);
            l.flags = flags;
            for c in 0..layout.components {
                let n = numerator(&l, c);
                let d: BigInt = ((&n % &p) + &p) % &p;
                solve(&mut l, c, &d);
            }
            row_from(&base, &l, None, None)
        };
        let zeros = [[0; 6]; 2];
        let mut unit = zeros;
        unit[0][0] = 1;
        let zero = op(field, FieldOp::Add, zeros, zeros);
        let inverse = op(field, FieldOp::Inv, unit, unit);
        let mut two = row_of(field, &[inverse], 0);
        two[cols::F_SUB] = FE::one(); // X − Y = 0, so only the flag sum changes.
        let mut padding = vec![FE::zero(); layout.num_columns()];
        padding[cols::F_INV] = FE::one();
        padding[layout.y(0)] = FE::one();
        padding[layout.d(0)] = FE::one();
        padding[layout.sub(0)] = FE::one();
        for invalid in [two, padding] {
            assert_eq!(failing(field, &invalid), vec![5]);
            assert!(accepted_without(field, &[5], &invalid));
        }
        for (i, (basis, flags)) in [
            (zero, [-1, 1, 1, 0]),
            (zero, [1, -1, 1, 0]),
            (zero, [1, 1, -1, 0]),
            (inverse, [1, 1, 1, -2]),
        ]
        .into_iter()
        .enumerate()
        {
            let mut row = row_of(field, &[basis], 0);
            for (j, flag) in flags.into_iter().enumerate() {
                row[cols::F_MUL + j] = fe(flag);
            }
            assert_eq!(failing(field, &row), vec![1 + i]);
            assert!(accepted_without(field, &[1 + i], &row));
        }
        let none = forge([0; 4]);
        assert_eq!(failing(field, &none), vec![5], "{field:?}: no flag");
        assert!(accepted_without(field, &[5], &none));

        let minus = forge([-1, 1, 1, 0]);
        assert_eq!(failing(field, &minus), vec![1], "{field:?}: F_MUL = −1");
        assert!(accepted_without(field, &[1], &minus));
    }
}

/// Component `c`'s inversion identity value `(D·Y)_c − [c = 0]` from `l`'s
/// limbs, over the integers.
fn inverse_value(l: &RowLimbs, c: usize) -> BigInt {
    let layout = l.layout;
    let part = |v: &[i64], c: usize| value_of(&v[layout.limbs() * c..layout.limbs() * (c + 1)]);
    let product = match (layout.components, c) {
        (1, _) => part(&l.d, 0) * part(&l.y, 0),
        (_, 0) => part(&l.d, 0) * part(&l.y, 0) - part(&l.d, 1) * part(&l.y, 1),
        _ => part(&l.d, 0) * part(&l.y, 1) + part(&l.d, 1) * part(&l.y, 0),
    };
    product - BigInt::from(u8::from(c == 0))
}

/// Puts `q` (unbiased) in component `c`'s quotient limbs.
fn set_quotient(l: &mut RowLimbs, c: usize, q: &BigInt) {
    let layout = l.layout;
    let biased: BigInt = q + (BigInt::one() << (64 * layout.field.words() + 15));
    let limbs = limbs_of(
        &biased.to_biguint().expect("non-negative"),
        layout.quotient_limbs(),
    );
    l.q[layout.quotient_limbs() * c..layout.quotient_limbs() * (c + 1)].copy_from_slice(&limbs);
}

/// An inversion of a nonzero `Y` (unreduced: the roomy multiply's).
fn roomy_inverse(field: Field) -> Fp381Operation {
    let r = roomy(field);
    op(field, FieldOp::Inv, r.call.x, r.call.y)
}

/// ★ An inverse written at or above the modulus: component `c` of `D` as
/// `D_c + p`, every component's quotient re-derived so `D'·Y − 1 = Q'·p`
/// holds over the integers, every limb in range. Refused by component `c`'s
/// bound's closing rule alone. Control: that rule taken out, accepted: the
/// bound is what keeps the inverse canonical.
fn an_inverse_at_or_above_the_modulus_is_refused_only_by_the_bound() {
    for field in Field::ALL {
        let layout = Layout::of(field);
        let p = int(&p_big(field));
        let o = roomy_inverse(field);
        let base = row_of(field, &[o], 0);
        for c in 0..layout.components {
            let mut l = RowLimbs::of(&o);
            let span = layout.limbs() * c..layout.limbs() * (c + 1);
            let d = value_of(&l.d[span.clone()]);
            let moved = limbs_of(&(&d + &p).to_biguint().unwrap(), layout.limbs());
            l.d[span].copy_from_slice(&moved);
            for k in 0..layout.components {
                let v = inverse_value(&l, k);
                assert!((&v % &p).is_zero(), "{field:?} {k}: still a multiple of p");
                set_quotient(&mut l, k, &(v / &p));
            }
            // p + SUB = D' with no carry out: SUB = D.
            let mut sub: Vec<Vec<i64>> = (0..layout.components)
                .map(|k| sub_of(field, &l.d[layout.limbs() * k..layout.limbs() * (k + 1)]))
                .collect();
            sub[c] = limbs_of(&d.to_biguint().unwrap(), layout.limbs());
            let row = row_from(&base, &l, None, Some(&sub));
            let closing = layout.bound(c) + layout.bound_words() - 1;
            assert_eq!(failing(field, &row), vec![closing], "{field:?} {c}");
            assert_eq!(unanswered(&bus_interactions(field), &row), None);
            assert!(accepted_without(field, &[closing], &row), "the control");
        }
    }
}

/// ★ A zero inverse of a nonzero `Y`: `D = 0` leaves `−1 = Q_0·p` at
/// component 0, which no integer `Q_0` meets. With `Q_0` the integer whose
/// total `−1 − Q_0·p` is a nonzero multiple of the proof field's order, every
/// constraint holds on field-valued carries; the carries' range checks alone
/// refuse it (in LO or in HI). Control: those lookups taken out, accepted.
/// With `Q_0 = 0` and the integer chain, the identity refuses it.
fn a_zero_inverse_of_a_nonzero_value_is_refused() {
    let gold = BigUint::from(0xFFFF_FFFF_0000_0001u64);
    for field in Field::ALL {
        let layout = Layout::of(field);
        let o = roomy_inverse(field);
        let base = row_of(field, &[o], 0);
        let mut l = RowLimbs::of(&o);
        for v in l.d.iter_mut() {
            *v = 0;
        }
        for k in 0..layout.components {
            set_quotient(&mut l, k, &BigInt::zero());
        }
        let sub: Vec<Vec<i64>> = (0..layout.components)
            .map(|k| sub_of(field, &l.d[layout.limbs() * k..layout.limbs() * (k + 1)]))
            .collect();
        let plain = row_from(&base, &l, None, Some(&sub));
        assert!(
            !failing(field, &plain).is_empty(),
            "{field:?}: the integer chain"
        );

        let p_mod = (p_big(field) % &gold).to_u64_digits()[0];
        let delta = (FE::zero() - FE::from(p_mod).inv().expect("p is a unit")).canonical_u64();
        set_quotient(&mut l, 0, &BigInt::from(delta));
        let total = inverse_value(&l, 0) - BigInt::from(delta) * int(&p_big(field));
        assert!(!total.is_zero() && (&total % int(&gold)).is_zero());
        let offset = FE::from(CARRY_OFFSET as u64);
        let in_lo = |carry: FE| (carry + offset, FE::zero());
        let inv = FE::from(1u64 << 16).inv().unwrap();
        let in_hi = move |carry: FE| (FE::zero(), (carry + offset) * inv);
        let los = layout.lo(0)..layout.lo(0) + layout.carries();
        let his = layout.hi(0)..layout.hi(0) + layout.carries();
        let all = bus_interactions(field);
        let lo_check = |bi: &BusInteraction| {
            bi.bus_id == u64::from(BusId::IsHalfword)
                && bi
                    .values
                    .first()
                    .and_then(single_column)
                    .is_some_and(|col| los.contains(&col))
        };
        let hi_check = |bi: &BusInteraction| {
            bi.bus_id == u64::from(BusId::AreBytes)
                && bi
                    .values
                    .iter()
                    .filter_map(single_column)
                    .any(|col| his.contains(&col))
        };
        for (what, put, mutant) in [
            (
                "LO",
                &in_lo as &dyn Fn(FE) -> (FE, FE),
                without(&all, lo_check),
            ),
            ("HI", &in_hi, without(&all, hi_check)),
        ] {
            let row = row_from(&base, &l, Some((0, put)), Some(&sub));
            assert_eq!(failing(field, &row), Vec::<usize>::new(), "{what}");
            assert!(
                unanswered(&all, &row).is_some(),
                "{field:?}, carries in {what}: refused by a range check"
            );
            assert_eq!(
                unanswered(&mutant, &row),
                None,
                "{what}: the control accepts"
            );
        }
    }
}

/// ★ A limb pair re-split out of range (limb `2k` plus `2^16`, limb `2k + 1`
/// minus one: the same word, the same integer) is refused by that limb's
/// `IS_HALF` alone, for `X`, `Y`, `D`, `Q` and `SUB`, on a multiply's row
/// and on an inversion's (whose `X` enters no identity, its limbs bound by
/// the word messages and these checks). Control: the check taken out,
/// accepted.
fn a_limb_split_out_of_range_is_refused_by_its_check() {
    for (field, o) in Field::ALL.into_iter().flat_map(|field| {
        let r = roomy(field);
        [r, op(field, FieldOp::Inv, r.call.x, r.call.y)].map(|o| (field, o))
    }) {
        let layout = Layout::of(field);
        let base = row_of(field, &[o], 0);
        let all = bus_interactions(field);
        let honest = RowLimbs::of(&o);
        let mut tried = 0;
        for c in 0..layout.components {
            for k in 0..layout.limbs() / 2 {
                for which in 0..5 {
                    let mut l = honest.clone();
                    let mut sub: Vec<Vec<i64>> = (0..layout.components)
                        .map(|j| sub_of(field, &l.d[layout.limbs() * j..layout.limbs() * (j + 1)]))
                        .collect();
                    let (limbs, start, stride): (&mut Vec<i64>, usize, usize) = match which {
                        0 => (&mut l.x, layout.x(c), layout.limbs()),
                        1 => (&mut l.y, layout.y(c), layout.limbs()),
                        2 => (&mut l.d, layout.d(c), layout.limbs()),
                        3 => (&mut l.q, layout.q(c), layout.quotient_limbs()),
                        _ => (&mut sub[c], layout.sub(c), 0),
                    };
                    let at = stride * c + 2 * k;
                    if limbs[at + 1] == 0 {
                        continue;
                    }
                    limbs[at] += 1 << 16;
                    limbs[at + 1] -= 1;
                    let row = row_from(&base, &l, None, Some(&sub));
                    assert_eq!(failing(field, &row), Vec::<usize>::new());
                    let col = start + 2 * k;
                    assert!(unanswered(&all, &row).is_some(), "column {col}");
                    assert_eq!(
                        unanswered(&without(&all, is_half_of(col)), &row),
                        None,
                        "column {col}: the control"
                    );
                    tried += 1;
                }
            }
        }
        assert!(
            tried > layout.limbs() * layout.components,
            "{tried} splits tried"
        );
    }
}

// =========================================================================
// On the word bench
// =========================================================================

mod cpu {
    pub const TS: usize = 0;
    pub const MU: usize = 1;
    pub const NUM_COLUMNS: usize = 2;
}

mod regs {
    pub const REG2: usize = 0;
    pub const LO: usize = 1;
    pub const HI: usize = 2;
    pub const TS: usize = 3;
    pub const MU: usize = 4;
    pub const NUM_COLUMNS: usize = 5;
}

/// A table whose rows are the verifier's own (all columns preprocessed).
fn truth_piece(name: &str, interactions: Vec<BusInteraction>, trace: Table, kept: usize) -> Piece {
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

fn memw_w_constraints(row: &[FE]) -> Vec<FE> {
    constraint_values(&MemwWordConstraints, row)
}

/// A word message a row sends.
struct Message {
    key: u64,
    ts: u64,
    /// The old word an access names; a write names none.
    old: Option<u64>,
    new: u64,
}

fn messages(interactions: &[BusInteraction], row: &[FE]) -> Vec<Message> {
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
        let word = |lo: u64, hi: u64| lo | hi << 32;
        let key = word(v[1], v[2]);
        out.push(match v[0] {
            0 => Message {
                key,
                ts: v[3],
                old: Some(word(v[4], v[5])),
                new: word(v[6], v[7]),
            },
            1 => Message {
                key,
                ts: v[3],
                old: None,
                new: word(v[4], v[5]),
            },
            kind => panic!("a message of kind {kind}"),
        });
    }
    out
}

/// The memory a bench starts from: one data page at [`DATA`] holding each
/// `(address, words)` (later entries over earlier ones).
fn data_page(values: &[(u64, Vec<u64>)]) -> PageConfig {
    let mut data = vec![0u8; 0x1000];
    for (a, v) in values {
        let off = (a - DATA) as usize;
        for (w, limb) in v.iter().enumerate() {
            data[off + 8 * w..off + 8 * w + 8].copy_from_slice(&limb.to_le_bytes());
        }
    }
    PageConfig::with_data(DATA, data)
}

fn flat(field: Field, v: &Value) -> Vec<u64> {
    v[..field.components()]
        .iter()
        .flat_map(|c| c[..field.words()].iter().copied())
        .collect()
}

/// The bench of one call: `p`'s row (passed through `edit`), the MEMW_W rows
/// of its messages replayed on `page` (a key no page row mints starts from
/// the message's own word at 0), PAGE_W's finals, the CPU's call of
/// `syscall` and the register file's four reads with the values `reads`
/// (x11, x12, x13, x10).
fn bench_with(
    p: &Fp381Operation,
    page: PageConfig,
    reads: [u64; 4],
    interactions: Vec<BusInteraction>,
    syscall: u64,
    edit: impl Fn(&mut Table),
) -> Bench {
    let field = p.call.field;
    let mut chip = generate_fp381_trace(field, &[*p]);
    edit(&mut chip);
    let width = chip.main_table.width;
    let row: Vec<FE> = (0..width).map(|c| *chip.get_main(0, c)).collect();
    let mut state: HashMap<u64, (u64, u64)> = HashMap::new();
    let mut memw = Vec::new();
    let mut keys = Vec::new();
    let mut msgs = messages(&interactions, &row);
    msgs.sort_by_key(|m| m.ts);
    for m in msgs {
        let key = m.key;
        let (current, cur_ts) = *state.entry(key).or_insert_with(|| {
            if key % WORD_BYTES == 0 && key >= DATA && key < DATA + DEFAULT_PAGE_SIZE as u64 {
                (
                    page_w::init_word(&page, ((key - DATA) / WORD_BYTES) as usize),
                    0,
                )
            } else {
                (m.old.unwrap_or(0), 0)
            }
        });
        let (kind, old) = match m.old {
            Some(old) => (MessageKind::Access, old),
            None => (MessageKind::Write, current),
        };
        memw.push(
            MemwWordRow::new(kind, key - key % WORD_BYTES, m.ts, cur_ts, old, m.new)
                .expect("a replayed access"),
        );
        keys.push(key);
        state.insert(key, (m.new, m.ts));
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
        name: name(field).into(),
        interactions,
        trace: chip,
        preprocessed: Vec::new(),
        constraints: Some(constraints_of(field)),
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
    let regs_at = [
        (11u64, reads[0], TS),
        (12, reads[1], TS + 1),
        (13, reads[2], TS + 1),
        (10, reads[3], TS + 2),
    ];
    let file = table(regs_at.len(), regs::NUM_COLUMNS, |t, row| {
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
        file,
        regs::MU,
    ));
    Bench { pieces }
}

/// The page an honest call of `p` starts from: its operands at their
/// addresses (aliased operands agree), noise where the result goes.
fn honest_page(p: &Fp381Operation) -> PageConfig {
    let field = p.call.field;
    let noise = vec![0xA5A5_5A5A_0F0F_F0F0; field.words() * field.components()];
    data_page(&[
        (p.addr_d, noise),
        (p.addr_x, flat(field, &p.call.x)),
        (p.addr_y, flat(field, &p.call.y)),
    ])
}

fn honest_bench(p: &Fp381Operation) -> Bench {
    bench_with(
        p,
        honest_page(p),
        [p.addr_x, p.addr_y, p.call.op as u64, p.addr_d],
        bus_interactions(p.call.field),
        p.call.field.syscall_number(),
        |_| {},
    )
}

/// ★ The operation register names the flag: an honest row whose `x13` holds
/// another operation (an add or an inversion read as a multiply, a multiply
/// or a subtract read as an inversion, an inversion read as an add) is
/// refused on the register bus alone. Control: the
/// row's `x13` read and the register file's taken out, accepted: nothing
/// else binds the row's operation to the call's.
#[test]
fn the_operation_register_names_the_flag() {
    for field in Field::ALL {
        for (operation, read) in [
            (FieldOp::Add, 0),
            (FieldOp::Inv, 0),
            (FieldOp::Mul, 3),
            (FieldOp::Inv, 1),
            (FieldOp::Sub, 3),
        ] {
            let p = op(field, operation, roomy(field).call.x, roomy(field).call.y);
            let all = bus_interactions(field);
            let number = field.syscall_number();
            let forged = bench_with(
                &p,
                honest_page(&p),
                [AX, AY, read, AD],
                all.clone(),
                number,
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
                honest_page(&p),
                [AX, AY, read, AD],
                without(&all, x13),
                number,
                |_| {},
            );
            // The register file without its x13 row.
            let file = control.piece_mut("REGS");
            file.trace.main_table.set(2, regs::MU, FE::zero());
            let v = verdict(&control);
            assert!(v.accepted(), "the control: {v:?}");
        }
    }
}

/// ★ The operands' messages carry the row's limbs: a row computing on
/// `X' ≠ X` (or `Y' ≠ Y`), its result honest for it, while memory holds the
/// other is refused on the word bus alone. Control: memory holding the
/// row's operand, accepted.
#[test]
fn the_operand_messages_carry_the_rows_limbs() {
    for field in Field::ALL {
        let (x, y) = (roomy(field).call.x, roomy(field).call.y);
        let last = field.components() - 1;
        let mut x2 = x;
        x2[last][field.words() - 1] ^= 1;
        let mut y2 = y;
        y2[0][0] ^= 1 << 40;
        for (operation, vx, vy) in [
            (FieldOp::Mul, x2, y),
            (FieldOp::Mul, x, y2),
            (FieldOp::Inv, x2, y),
        ] {
            let p = op(field, operation, vx, vy);
            let held = data_page(&[(AX, flat(field, &x)), (AY, flat(field, &y))]);
            let v = verdict(&bench_with(
                &p,
                held,
                [AX, AY, operation as u64, AD],
                bus_interactions(field),
                field.syscall_number(),
                |_| {},
            ));
            assert!(v.refused_only_on(BusId::MemWord), "{v:?}");
            let v = verdict(&honest_bench(&p));
            assert!(v.accepted(), "the control: {v:?}");
        }
    }
}

/// ★ A table takes its own field's call only: an honest row on a bench whose
/// CPU made the other field's call is refused on the Ecall bus alone.
#[test]
fn a_call_of_the_other_field_is_not_taken() {
    for field in Field::ALL {
        let other = Field::ALL[(field.index() + 1) % Field::ALL.len()];
        let p = roomy(field);
        let v = verdict(&bench_with(
            &p,
            honest_page(&p),
            [AX, AY, 0, AD],
            bus_interactions(field),
            other.syscall_number(),
            |_| {},
        ));
        assert!(v.refused_only_on(BusId::Ecall), "{v:?}");
    }
}

/// ★ A call with `X` at `8k + 4`, which the executor refuses and a forger
/// lays out by hand: its accesses name keys no PAGE_W row mints, refused on
/// the word bus alone.
fn an_unaligned_operand_reads_words_nothing_minted() {
    for field in Field::ALL {
        let (x, y) = (roomy(field).call.x, roomy(field).call.y);
        let p = op_at(field, FieldOp::Add, x, y, [AD, AX + 4, AY]);
        let page = data_page(&[(AX, flat(field, &x)), (AY, flat(field, &y))]);
        let v = verdict(&bench_with(
            &p,
            page,
            [AX + 4, AY, 1, AD],
            bus_interactions(field),
            field.syscall_number(),
            |_| {},
        ));
        assert!(v.refused_only_on(BusId::MemWord), "{v:?}");
        let left = v.left_on(BusId::MemWord);
        assert!(left.iter().all(|(t, _)| t[0] % 8 == 4), "{v:?}");
    }
}

/// ★ The word format's census takes both tables (their messages at the
/// call's timestamps and multiplicity, keys from register reads, written
/// words checked), and refuses each with any one of the `IS_HALF` checks on
/// the result's limbs taken out: every word a call writes is canonical. (The
/// census asks nothing of a read word's limbs, whose halves a token already
/// fixes; their checks hold the identity's integer argument, pinned by
/// `a_limb_split_out_of_range_is_refused_by_its_check`.)
#[test]
fn every_written_limb_is_held_by_the_census() {
    for field in Field::ALL {
        let layout = Layout::of(field);
        let name = format!("{}[0]", name(field));
        let eval = Some((constraints_of(field), layout.num_columns()));
        let honest = bus_interactions(field);
        census_table_with(&name, &honest, 0, eval).unwrap_or_else(|e| panic!("{e}"));
        for c in layout.d(0)..layout.d(0) + layout.limbs() * layout.components {
            let mutant = without(&honest, is_half_of(c));
            assert!(
                census_table_with(&name, &mutant, 0, eval).is_err(),
                "limb column {c} unchecked: the census passed"
            );
        }
    }
}

/// Each FP381 table forgery is refused. One case per forgery above (its doc comment says
/// which check refuses it); a failure names every case that failed.
#[test]
fn fp381_forgeries_are_refused() {
    crate::tables::run_cases!(
        the_checked_fill_refuses_a_broken_call_by_name,
        a_wrong_result_solved_in_the_field_is_refused_by_the_carry_checks,
        a_result_at_or_above_the_modulus_is_refused_only_by_the_bound,
        a_residue_off_by_the_full_product_width_is_refused_by_the_closing_rule,
        each_flag_rule_refuses_its_row,
        an_inverse_at_or_above_the_modulus_is_refused_only_by_the_bound,
        a_zero_inverse_of_a_nonzero_value_is_refused,
        a_limb_split_out_of_range_is_refused_by_its_check,
        an_unaligned_operand_reads_words_nothing_minted,
    );
}
