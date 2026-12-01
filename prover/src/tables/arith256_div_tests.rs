//! ARITH256_DIV (`tables::arith256_div`) on hand-built rows and on the word
//! format's bench: every honest row holds, and each check is shown
//! load-bearing by a forgery it alone refuses, with its mutant accepting it.

use num_bigint::BigUint;
use num_traits::One;
use stark::constraints::builder::ConstraintSet;
use stark::lookup::{BusInteraction, Multiplicity};

use executor::arith::{ARITH256_DIV_SYSCALL_NUMBER, DivCall, U256, div512};

use super::*;
use crate::tables::arith256::tests::{
    DATA, Rng, TS, big, call_bench, fe, is_half_of, limbs_of, of_big, without,
};
use crate::tables::gpack::TraceForm;
use crate::tables::memw_w::cols as mw;
use crate::tables::types::{BusId, FE};
use crate::tables::word_memory_tests::{Bench, Table, constraint_values, multiplicity, verdict};

const AH: u64 = DATA + 0x100;
const AL: u64 = DATA + 0x200;
const AM: u64 = DATA + 0x300;

fn op_at([hi, lo, m]: [U256; 3], [ah, al, am]: [u64; 3]) -> Arith256DivOperation {
    let (q, d) = div512(&hi, &lo, &m).expect("a call the table holds");
    Arith256DivOperation {
        timestamp: TS,
        addr_hi: ah,
        addr_lo: al,
        addr_m: am,
        call: DivCall { hi, lo, m, q, d },
    }
}

fn op(v: [U256; 3]) -> Arith256DivOperation {
    op_at(v, [AH, AL, AM])
}

fn honest_ops(n: usize, seed: u64) -> Vec<Arith256DivOperation> {
    let max = [u64::MAX; 4];
    let mut out = vec![
        op([[0; 4], max, [1, 0, 0, 0]]),
        op([[u64::MAX - 1, u64::MAX, u64::MAX, u64::MAX], max, max]),
        op([[0; 4], [0; 4], [7, 0, 0, 0]]),
        op([[0; 4], [12345, 0, 0, 0], max]),
    ];
    let mut rng = Rng(seed);
    while out.len() < n + 4 {
        let (hi, lo, m) = (rng.value(), rng.value(), rng.value());
        if div512(&hi, &lo, &m).is_ok() {
            out.push(op([hi, lo, m]));
        }
        // A DIV/MOD shape: N_hi = 0.
        if m != [0; 4] {
            out.push(op([[0; 4], lo, m]));
        }
    }
    out
}

fn row_of(ops: &[Arith256DivOperation], r: usize) -> Vec<FE> {
    let t = generate_arith256_div_trace(ops);
    (0..cols::NUM_COLUMNS).map(|c| *t.get_main(r, c)).collect()
}

pub(in crate::tables) fn census_rows() -> Vec<Vec<FE>> {
    let ops = honest_ops(16, 0x37a2);
    let trace = generate_arith256_div_trace(&ops);
    (0..ops.len())
        .map(|r| {
            (0..cols::NUM_COLUMNS)
                .map(|c| *trace.get_main(r, c))
                .collect()
        })
        .collect()
}

pub(in crate::tables) fn div_constraints(row: &[FE]) -> Vec<FE> {
    constraint_values(&Arith256DivConstraints, row)
}

fn failing(row: &[FE]) -> Vec<usize> {
    div_constraints(row)
        .iter()
        .enumerate()
        .filter(|(_, v)| **v != FE::zero())
        .map(|(i, _)| i)
        .collect()
}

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
    constraint_values(&Arith256DivMutant(skip.to_vec()), row)
        .iter()
        .all(|v| *v == FE::zero())
        && unanswered(&bus_interactions(), row).is_none()
}

/// A row from its limbs and `SUB`, the carries the integer chain's or solved
/// in the field and laid out by `put`.
fn row_from(
    base: &[FE],
    l: &DivLimbs,
    put: Option<&dyn Fn(FE) -> (FE, FE)>,
    sub: &[u16; LIMBS],
) -> Vec<FE> {
    let mut row = base.to_vec();
    for (start, v) in [
        (cols::NH, &l.nh),
        (cols::NL, &l.nl),
        (cols::M, &l.m),
        (cols::Q, &l.q),
        (cols::D, &l.d),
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
    for (k, &s) in sub.iter().enumerate() {
        row[cols::SUB + k] = FE::from(u64::from(s));
    }
    row
}

/// An honest division with room: `D + 1 < M`, `Q ≥ 1`, `D + M < 2^256`,
/// `M > 2^200`.
fn roomy() -> Arith256DivOperation {
    let m = [0x1234_5678_9ABC_DEF1, 0x0FED_CBA9_8765_4321, 7, 1 << 62];
    let p = op([[5, 6, 7, 1 << 40], [u64::MAX - 9, 1, 2, 3], m]);
    let d = big(&p.call.d);
    assert!(d.clone() + BigUint::one() < big(&m));
    assert!(d + big(&m) < BigUint::one() << 256);
    assert!(p.call.q != [0; 4]);
    p
}

#[test]
fn the_shape_is_counted() {
    assert_eq!(cols::NUM_COLUMNS, 167);
    assert_eq!(Arith256DivConstraints.meta().len(), NUM_CONSTRAINTS);
    assert_eq!(NUM_CONSTRAINTS, 41);
    assert_eq!(Arith256DivConstraints.max_degree(), 2);
    let bi = bus_interactions();
    assert_eq!(bi.len(), 159);
    let count = |bus: BusId| bi.iter().filter(|b| b.bus_id == u64::from(bus)).count();
    assert_eq!(count(BusId::Ecall), 1);
    assert_eq!(count(BusId::Memw), 3);
    assert_eq!(count(BusId::MemWordMsg), 12);
    assert_eq!(count(BusId::IsHalfword), 127);
    assert_eq!(count(BusId::AreBytes), 16);
    assert!(
        bi.iter()
            .all(|b| b.multiplicity == Multiplicity::Column(cols::MU))
    );
}

/// ★ Every constraint holds on honest rows (random 512-by-256 divisions, the
/// DIV/MOD shape `N_hi = 0`, the edges) and padding rows; carries exact and
/// within `±2^21`; the checked fill takes them, wide and packed alike; the
/// BITWISE lookups listed are the table's sends.
#[test]
fn every_honest_row_holds() {
    let ops = honest_ops(2000, 19);
    let t = generate_arith256_div_trace(&ops);
    for r in 0..t.num_rows() {
        let row: Vec<FE> = (0..cols::NUM_COLUMNS).map(|c| *t.get_main(r, c)).collect();
        assert_eq!(refusal(&bus_interactions(), &row), None, "row {r}");
        if r >= ops.len() {
            assert!(row.iter().all(|v| *v == FE::zero()));
        }
    }
    for p in &ops {
        let (carries, exact) = DivLimbs::of(p).carries();
        assert!(exact, "{p:?}");
        assert!(carries.iter().all(|c| c.abs() < 1 << 21), "{p:?}");
        assert_eq!(row_problem(p), None);
    }
    let narrow = try_generate_arith256_div_trace_as(&ops, t.num_rows(), TraceForm::Narrow).unwrap();
    let cell = |t: &Table, r: usize, c: usize| match t.narrow_main() {
        Some(p) => p.column(c).into_iter().nth(r).unwrap(),
        None => t.get_main(r, c).canonical_u64(),
    };
    for r in [0, 1, ops.len() - 1, t.num_rows() - 1] {
        for c in 0..cols::NUM_COLUMNS {
            assert_eq!(cell(&narrow, r, c), cell(&t, r, c), "row {r} column {c}");
        }
    }
    let mut sent = Vec::new();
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
            sent.push(if is_half {
                crate::tables::bitwise::BitwiseOperation::halfword(
                    crate::tables::bitwise::BitwiseOperationType::IsHalf,
                    v[0] as u8,
                    (v[0] >> 8) as u8,
                )
            } else {
                crate::tables::bitwise::BitwiseOperation::byte_op(
                    crate::tables::bitwise::BitwiseOperationType::AreBytes,
                    v[0] as u8,
                    v[1] as u8,
                )
            });
        }
    }
    let counted: Vec<_> = ops.iter().flat_map(bitwise_ops).collect();
    assert_eq!(sent, counted, "in order, row by row");
}

/// ★ `D' = D + M ≥ M`, `Q' = Q − 1`: an identity over the integers, every
/// limb and carry in range; refused only by the chain's closing rule; its
/// mutant accepts. And `M = 0` (`Q = 0`, `D = N_lo`, `N_hi = 0`): the same.
#[test]
fn a_remainder_at_or_above_the_modulus_is_refused_only_by_the_bound() {
    let p = roomy();
    let base = row_of(&[p], 0);
    let d2 = of_big(&(big(&p.call.d) + big(&p.call.m)));
    let q2 = of_big(&(big(&p.call.q) - BigUint::one()));
    let mut l = DivLimbs::of(&p);
    l.d = limbs16(&d2).map(i64::from);
    l.q = limbs16(&q2).map(i64::from);
    assert!(l.carries().1);
    let row = row_from(&base, &l, None, &sub_limbs(&d2, &p.call.m));
    assert_eq!(
        refusal(&bus_interactions(), &row),
        Some(format!("constraints [{}]", BOUND + 7))
    );
    assert!(accepted_without(&[BOUND + 7], &row), "the mutant");

    let z = op([[0; 4], [5, 6, 7, 8], [9; 4]]);
    let base = row_of(&[z], 0);
    let mut l = DivLimbs::of(&z);
    l.m = [0; LIMBS];
    l.q = [0; LIMBS];
    l.d = limbs16(&[5, 6, 7, 8]).map(i64::from);
    assert!(l.carries().1);
    let row = row_from(&base, &l, None, &limbs16(&[5, 6, 7, 8]));
    assert_eq!(
        refusal(&bus_interactions(), &row),
        Some(format!("constraints [{}]", BOUND + 7))
    );
    assert!(accepted_without(&[BOUND + 7], &row), "the mutant");
}

/// ★ The chain's carry bits: `D' = D + M`, `Q' = Q − 1`, `SUB' = D + 2^256 −
/// k·p` (the field's prime `p`): the linear forms close the chain in the
/// field; only the carry-bit rules refuse it; without them, accepted.
#[test]
fn the_bound_carries_are_held_to_bits() {
    const PRIME: u64 = 0xFFFF_FFFF_0000_0001;
    let p = roomy();
    let base = row_of(&[p], 0);
    let d = big(&p.call.d);
    let d2 = of_big(&(&d + big(&p.call.m)));
    let q2 = of_big(&(big(&p.call.q) - BigUint::one()));
    let k = &d / BigUint::from(PRIME) + BigUint::one();
    let sub = of_big(&(&d + (BigUint::one() << 256) - k * BigUint::from(PRIME)));
    let mut l = DivLimbs::of(&p);
    l.d = limbs16(&d2).map(i64::from);
    l.q = limbs16(&q2).map(i64::from);
    let row = row_from(&base, &l, None, &limbs16(&sub));
    let f = failing(&row);
    assert!(!f.is_empty());
    assert!(f.iter().all(|&i| (BOUND..BOUND + 7).contains(&i)), "{f:?}");
    let bits: Vec<usize> = (BOUND..BOUND + 7).collect();
    assert!(accepted_without(&bits, &row), "the mutant");
}

/// ★ A wrong remainder `D + 1` with `Q + δ` (`δ·M ≡ −1` modulo the prime), the
/// carries solved in the field: every constraint holds; the `LO` checks
/// refuse it (laid out with `HI = 0`), the `HI` checks (with `LO = 0`);
/// without them, accepted.
#[test]
fn a_wrong_remainder_solved_in_the_field_is_refused_by_the_carry_checks() {
    const PRIME: u64 = 0xFFFF_FFFF_0000_0001;
    // Q small, so Q + δ stays below 2^256.
    let p = op([
        [0; 4],
        [u64::MAX, 77, 0, 0],
        [0x1234_5678_9ABC_DEF1, 1, 0, 0],
    ]);
    let base = row_of(&[p], 0);
    let m_mod = FE::from((big(&p.call.m) % BigUint::from(PRIME)).to_u64_digits()[0]);
    let delta = (FE::zero() - FE::one()) * m_mod.inv().expect("invertible");
    let delta = BigUint::from(delta.canonical_u64());
    let d = big(&p.call.d) + BigUint::one();
    let mut l = DivLimbs::of(&p);
    l.d = limbs_of(&d, LIMBS).try_into().unwrap();
    l.q = limbs_of(&(big(&p.call.q) + delta), LIMBS)
        .try_into()
        .unwrap();
    assert!(!l.carries().1);
    let sub = sub_limbs(&of_big(&d), &p.call.m);
    let offset = fe(CARRY_OFFSET);
    let all = bus_interactions();
    let lo_row = row_from(&base, &l, Some(&|c| (c + offset, FE::zero())), &sub);
    assert!(failing(&lo_row).is_empty());
    assert!(refusal(&all, &lo_row).is_some());
    let lo_checks: Vec<usize> = (cols::LO..cols::LO + CARRIES).collect();
    let control = without(&all, |bi| lo_checks.iter().any(|&c| is_half_of(c)(bi)));
    assert_eq!(refusal(&control, &lo_row), None, "the control");
    let inv16 = FE::from(1u64 << 16).inv().expect("invertible");
    let hi_row = row_from(
        &base,
        &l,
        Some(&|c| (FE::zero(), (c + offset) * inv16)),
        &sub,
    );
    assert!(failing(&hi_row).is_empty());
    assert!(refusal(&all, &hi_row).is_some());
    let control = without(&all, |bi| bi.bus_id == u64::from(BusId::AreBytes));
    assert_eq!(refusal(&control, &hi_row), None, "the control");
}

/// ★ `N_hi`'s top limb is held by the closing identity alone: one more, every
/// carry below the top its honest one: refused only at position 31; its
/// mutant accepts.
#[test]
fn the_top_limb_is_held_by_the_closing_identity() {
    let p = roomy();
    let honest = DivLimbs::of(&p);
    assert!(honest.nh[LIMBS - 1] < 0xFFFF);
    let mut row = row_of(&[p], 0);
    row[cols::NH + LIMBS - 1] += FE::one();
    let top = IDENTITY + POSITIONS - 1;
    assert_eq!(
        refusal(&bus_interactions(), &row),
        Some(format!("constraints [{top}]"))
    );
    assert!(accepted_without(&[top], &row), "the mutant");
}

/// ★ Every carry identity reads its two carries.
#[test]
fn each_carry_identity_reads_its_two_carries() {
    let all = bus_interactions();
    for p in [roomy(), honest_ops(0, 1)[1]] {
        let row = row_of(&[p], 0);
        let (carries, _) = DivLimbs::of(&p).carries();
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

/// ★ `SUB`'s range check is the only bound on `SUB`, a cell no message
/// writes: `(0, 12) / 7` (true quotient 1, remainder 5) written as quotient 0
/// and remainder 12 (an identity over the integers), `SUB = 2^256 + 5` held
/// as limbs `(5, 0, …, 0, 2^16)`, so `M + SUB − D = 2^256` and the `D < M`
/// chain closes with its last carry `MU`. Only the top `SUB` limb's
/// `IS_HALF` refuses it; without that check, accepted.
#[test]
fn a_sub_out_of_range_is_refused_only_by_its_check() {
    let p = op([[0; 4], [12, 0, 0, 0], [7, 0, 0, 0]]);
    assert_eq!((p.call.q, p.call.d), ([1, 0, 0, 0], [5, 0, 0, 0]));
    let base = row_of(&[p], 0);
    let mut l = DivLimbs::of(&p);
    l.q = [0; LIMBS];
    l.d = limbs16(&[12, 0, 0, 0]).map(i64::from);
    assert!(l.carries().1, "an identity over the integers");
    let mut row = row_from(&base, &l, None, &limbs16(&[5, 0, 0, 0]));
    row[cols::SUB + LIMBS - 1] = FE::from(1u64 << 16);
    assert!(failing(&row).is_empty(), "every constraint holds");
    let all = bus_interactions();
    let at = all
        .iter()
        .position(is_half_of(cols::SUB + LIMBS - 1))
        .expect("the top SUB limb's IS_HALF check");
    assert_eq!(refusal(&all, &row), Some(format!("interaction {at}")));
    let control = without(&all, is_half_of(cols::SUB + LIMBS - 1));
    assert_eq!(refusal(&control, &row), None, "the control");
}

/// `MU = 2` is refused by `MU`'s bit rule.
#[test]
fn mu_is_a_bit() {
    let mut row = row_of(&honest_ops(0, 1), 0);
    row[cols::MU] = FE::from(2u64);
    assert!(failing(&row).contains(&0));
}

fn bench(p: &Arith256DivOperation, values_at: &[(u64, U256)]) -> Bench {
    bench_of(
        p,
        values_at,
        generate_arith256_div_trace(&[*p]),
        ARITH256_DIV_SYSCALL_NUMBER,
    )
}

/// [`bench`] with the table's trace `trace` (its row 0's messages replayed)
/// and the CPU's call of `syscall` at [`TS`].
fn bench_of(
    p: &Arith256DivOperation,
    values_at: &[(u64, U256)],
    trace: Table,
    syscall: u64,
) -> Bench {
    let mut data = vec![0u8; 0x1000];
    for (a, v) in values_at {
        let off = (a - DATA) as usize;
        for (w, limb) in v.iter().enumerate() {
            data[off + 8 * w..off + 8 * w + 8].copy_from_slice(&limb.to_le_bytes());
        }
    }
    let page = crate::tables::page::PageConfig::with_data(DATA, data);
    let regs = [
        (12u64, p.addr_m, TS + 1),
        (10, p.addr_hi, TS + 2),
        (11, p.addr_lo, TS + 2),
    ];
    call_bench(
        NAME,
        trace,
        bus_interactions(),
        div_constraints,
        page,
        &regs,
        syscall,
    )
}

/// ★ An honest call is accepted on the bench (twelve word messages: `M`'s at
/// `T + 1`, `N_hi`'s and `N_lo`'s at `T + 2`), and so with `M` at `N_lo`'s
/// address; a row whose `N_lo` is not memory's is refused on the word bus
/// alone.
#[test]
fn an_honest_call_is_accepted_and_its_messages_carry_its_limbs() {
    let (hi, lo, m) = ([5, 6, 7, 8], [1, 2, 3, 4], [9; 4]);
    for (v, at) in [([hi, lo, m], [AH, AL, AM]), ([hi, m, m], [AH, AM, AM])] {
        let p = op_at(v, at);
        let values = [(at[0], v[0]), (at[1], v[1]), (at[2], v[2])];
        let b = bench(&p, &values);
        let verdict = verdict(&b);
        assert!(verdict.accepted(), "{at:x?}: {verdict:?}");
        let active = (0..b.piece("MEMW_W").trace.num_rows())
            .filter(|&r| b.get("MEMW_W", r, mw::MU_ACCESS) != FE::zero())
            .count();
        assert_eq!(active, 12);
    }
    let p = op([hi, [1, 2, 3, 5], m]);
    let v = verdict(&bench(&p, &[(AH, hi), (AL, lo), (AM, m)]));
    assert!(v.refused_only_on(BusId::MemWord), "{v:?}");
}

/// ★ The call binds one row to the CPU's one divide at `T` (the `Ecall`
/// receive), against a fixed CPU dispatch:
/// - the row dropped (a padding row, the register file's three reads gone
///   with it): the CPU's call is unanswered, refused on the Ecall bus alone;
///   control: the same bench with the CPU making no call, accepted;
/// - the row twice: refused, the Ecall bus among the refusing buses (the
///   copy's register and word messages are unanswered too);
/// - the CPU's call numbered as the wide multiply-add's (`−14`) instead of
///   the divide's: refused on the Ecall bus alone.
#[test]
fn the_ecall_binds_one_row_to_the_cpus_divide() {
    use crate::tables::arith256::tests::{cpu, regs};
    use executor::arith::ARITH256_WIDE_SYSCALL_NUMBER;
    let (hi, lo, m) = ([5, 6, 7, 8], [1, 2, 3, 4], [9; 4]);
    let p = op([hi, lo, m]);
    let values = [(AH, hi), (AL, lo), (AM, m)];
    assert!(verdict(&bench(&p, &values)).accepted(), "the honest call");

    let mut padding = generate_arith256_div_trace(&[p]);
    for c in 0..cols::NUM_COLUMNS {
        padding.main_table.set(0, c, FE::zero());
    }
    let mut dropped = bench_of(&p, &values, padding, ARITH256_DIV_SYSCALL_NUMBER);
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
        &values,
        generate_arith256_div_trace(&[p, p]),
        ARITH256_DIV_SYSCALL_NUMBER,
    );
    let v = verdict(&twice);
    assert!(!v.accepted(), "the row twice: {v:?}");
    assert_eq!(v.left_on(BusId::Ecall).len(), 1, "the row twice: {v:?}");

    let wide = bench_of(
        &p,
        &values,
        generate_arith256_div_trace(&[p]),
        ARITH256_WIDE_SYSCALL_NUMBER,
    );
    let v = verdict(&wide);
    assert!(
        v.refused_only_on(BusId::Ecall),
        "the wide call's number: {v:?}"
    );
}

/// ★ The census takes ARITH256_DIV and refuses it with any one of the 32
/// `IS_HALF` checks on the written words' limbs (`Q`, `D`) taken out. (Read
/// words' limb checks hold the identity's integer argument instead.)
#[test]
fn every_written_limb_is_held_by_the_census() {
    let name = format!("{NAME}[0]");
    let eval = Some((div_constraints as fn(&[FE]) -> Vec<FE>, cols::NUM_COLUMNS));
    let honest = bus_interactions();
    super::super::word_memory_tests::census_table_with(&name, &honest, 0, eval)
        .unwrap_or_else(|e| panic!("{e}"));
    let mut refused = 0;
    for start in [cols::Q, cols::D] {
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
