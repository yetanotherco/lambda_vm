//! The bn254 call table (BN254, `tables::bn254`) and its step table
//! (ECDAS_BN254, `tables::bn254_steps`) on hand-built rows and, for their
//! buses, on the word format's bench (`tables::word_memory_tests`): every
//! honest row holds, and each check is shown load-bearing by the forgery it
//! alone refuses, with a control mutant (the check taken out) that accepts
//! it. Where a mutant accepts only the true result, or nothing, the test says
//! so: the check keeps the trace canonical, or is a guard the others imply.

use std::cell::RefCell;
use std::collections::HashMap;

use num_bigint::{BigInt, BigUint};
use num_traits::{One, Zero};
use stark::lookup::{BusInteraction, BusValue, LinearTerm, Multiplicity};

use ecsm::bn254::{Affine, U256};
use executor::bn254::{Bn254Call, words_of_point};

use super::*;
use crate::tables::bn254_steps::{
    self as steps, Bn254StepConstraints, Bn254StepMutant, StepRow, call_rows,
};
use crate::tables::memw_w::{self, MemwWordConstraints, MemwWordRow, MessageKind, cols as mw};
use crate::tables::page::{DEFAULT_PAGE_SIZE, PageConfig};
use crate::tables::page_w::{self, FinalWordMap, FinalWordState};
use crate::tables::word_memory::{WORD_BYTES, column};
use crate::tables::word_memory_tests::{
    Bench, Piece, Table, Verdict, constraint_values, multiplicity, page_piece, table, verdict,
};

// ---- values ----

const GOLDILOCKS: u64 = 0xFFFF_FFFF_0000_0001;

fn big(v: &U256) -> BigUint {
    let bytes: Vec<u8> = v.iter().flat_map(|w| w.to_le_bytes()).collect();
    BigUint::from_bytes_le(&bytes)
}

fn words(v: &BigUint) -> U256 {
    assert!(v.bits() <= 256, "{v:x} fits 256 bits");
    let mut out = [0u64; 4];
    for (w, d) in out.iter_mut().zip(v.iter_u64_digits()) {
        *w = d;
    }
    out
}

fn pb() -> BigUint {
    big(&ecsm::bn254::P)
}

fn rb() -> BigUint {
    big(&ecsm::bn254::R)
}

/// `v mod p` for a signed `v`.
fn modp(v: BigInt) -> BigUint {
    let p = BigInt::from(pb());
    (((v % &p) + &p) % &p).to_biguint().unwrap()
}

fn inv(v: &BigUint) -> BigUint {
    let p = pb();
    v.modpow(&(&p - 2u32), &p)
}

fn int(v: &U256) -> BigInt {
    BigInt::from(big(v))
}

/// `a/b mod p` for integers.
fn ratio(a: BigInt, b: BigInt) -> BigUint {
    modp(BigInt::from(modp(a)) * BigInt::from(inv(&modp(b))))
}

const G: Affine = Affine {
    x: [1, 0, 0, 0],
    y: [2, 0, 0, 0],
};

/// A deterministic stream.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn scalar(&mut self) -> U256 {
        std::array::from_fn(|_| self.next())
    }

    fn point(&mut self) -> Affine {
        ecsm::bn254::mul(&G, &self.scalar()).expect("a multiple of G")
    }
}

// ---- calls ----

/// The first call's timestamp; later calls 16 apart.
const TS: u64 = 40;
/// The data page every operand sits on.
const DATA: u64 = 0x4_0000;

/// A call of `[K]P` at timestamp `ts`, result at `addresses[0]`, `P` at
/// `addresses[1]`, `K` at `addresses[2]`, with the executor's result.
fn op_at(p: Affine, k: U256, [ar, ap, ak]: [u64; 3], ts: u64) -> Bn254Operation {
    Bn254Operation {
        timestamp: ts,
        addr_r: ar,
        addr_p: ap,
        addr_k: ak,
        call: Bn254Call {
            p,
            k,
            r: ecsm::bn254::mul(&p, &k).expect("a valid call"),
        },
    }
}

/// The `i`-th call's own places on the data page.
fn places(i: u64) -> [u64; 3] {
    let base = DATA + 0x200 * i;
    [base + 0x100, base, base + 0x80]
}

fn op(p: Affine, k: U256) -> Bn254Operation {
    op_at(p, k, places(0), TS)
}

/// A call whose result is `r` as given (a forger's), at the first places.
fn op_with(p: Affine, k: U256, r: Affine) -> Bn254Operation {
    let [ar, ap, ak] = places(0);
    Bn254Operation {
        timestamp: TS,
        addr_r: ar,
        addr_p: ap,
        addr_k: ak,
        call: Bn254Call { p, k, r },
    }
}

/// One call as a bench holds it: its operation (the memory's view), its
/// call row and its step rows (what the prover lays out).
#[derive(Clone)]
struct Call {
    op: Bn254Operation,
    row: CallRow,
    steps: Vec<StepRow>,
}

fn honest_call(op: Bn254Operation) -> Call {
    let (row, steps) = call_rows(&op).expect("an honest call");
    Call { op, row, steps }
}

// ---- one row ----

fn call_row_values(row: &CallRow) -> Vec<FE> {
    let t = generate_call_rows(std::slice::from_ref(row), 4, TraceForm::Wide);
    (0..cols::NUM_COLUMNS).map(|c| *t.get_main(0, c)).collect()
}

fn step_row_values(row: &StepRow) -> Vec<FE> {
    let t = steps::generate_step_rows(std::slice::from_ref(row), 4, TraceForm::Wide);
    (0..steps::cols::NUM_COLUMNS)
        .map(|c| *t.get_main(0, c))
        .collect()
}

fn nonzero(values: &[FE]) -> Vec<usize> {
    (0..values.len())
        .filter(|&i| values[i] != FE::zero())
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
            b if b == u64::from(BusId::AreBytes) => v.iter().any(|&b| b >= 256),
            _ => false,
        };
        if bad {
            return Some(format!("interaction {i}"));
        }
    }
    None
}

/// Why a verifier would refuse a call row on its own: its constraints, then
/// its range lookups.
fn call_refusal(
    row: &[FE],
    skip: &[usize],
    curve_b: u64,
    interactions: &[BusInteraction],
) -> Option<String> {
    let failing = nonzero(&constraint_values(
        &Bn254Mutant {
            skip: skip.to_vec(),
            curve_b,
        },
        row,
    ));
    if !failing.is_empty() {
        return Some(format!("constraints {failing:?}"));
    }
    unanswered(interactions, row)
}

fn step_refusal(row: &[FE], skip: &[usize], interactions: &[BusInteraction]) -> Option<String> {
    let failing = nonzero(&constraint_values(&Bn254StepMutant(skip.to_vec()), row));
    if !failing.is_empty() {
        return Some(format!("constraints {failing:?}"));
    }
    unanswered(interactions, row)
}

fn step_failing(row: &StepRow) -> Vec<usize> {
    nonzero(&constraint_values(
        &Bn254StepConstraints,
        &step_row_values(row),
    ))
}

/// `interactions` less those `drop` names (at least one).
fn without(
    interactions: &[BusInteraction],
    drop: impl Fn(usize, &BusInteraction) -> bool,
) -> Vec<BusInteraction> {
    let kept: Vec<BusInteraction> = interactions
        .iter()
        .enumerate()
        .filter(|(i, bi)| !drop(*i, bi))
        .map(|(_, bi)| bi.clone())
        .collect();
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

/// A constant bus value's constant.
fn const_of(v: &BusValue) -> Option<i64> {
    match v {
        BusValue::Linear(t) => match t.as_slice() {
            [LinearTerm::Constant(c)] => Some(*c),
            _ => None,
        },
        _ => None,
    }
}

/// The range check (`IS_HALF`, or a byte pair) that reads column `c`.
fn range_check_of(c: usize) -> impl Fn(usize, &BusInteraction) -> bool {
    move |_, bi| {
        (bi.bus_id == u64::from(BusId::IsHalfword) || bi.bus_id == u64::from(BusId::AreBytes))
            && bi.values.iter().any(|v| single_column(v) == Some(c))
    }
}

// ---- the bench ----

thread_local! {
    /// The call table's mutant on this thread: constraints taken out, the
    /// curve constant.
    static CALL_MUTANT: RefCell<(Vec<usize>, u64)> =
        const { RefCell::new((Vec::new(), ecsm::bn254::CURVE_B)) };
    /// The step table's mutant on this thread.
    static STEP_MUTANT: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

fn call_eval(row: &[FE]) -> Vec<FE> {
    CALL_MUTANT.with(|m| {
        let m = m.borrow();
        constraint_values(
            &Bn254Mutant {
                skip: m.0.clone(),
                curve_b: m.1,
            },
            row,
        )
    })
}

fn step_eval(row: &[FE]) -> Vec<FE> {
    STEP_MUTANT.with(|m| constraint_values(&Bn254StepMutant(m.borrow().clone()), row))
}

/// The verdict on `bench` under the mutants `call` (constraints taken out
/// and the curve constant) and `step`.
fn verdict_under(bench: &Bench, call: (&[usize], u64), step: &[usize]) -> Verdict {
    CALL_MUTANT.with(|m| *m.borrow_mut() = (call.0.to_vec(), call.1));
    STEP_MUTANT.with(|m| *m.borrow_mut() = step.to_vec());
    let v = verdict(bench);
    CALL_MUTANT.with(|m| *m.borrow_mut() = (Vec::new(), ecsm::bn254::CURVE_B));
    STEP_MUTANT.with(|m| m.borrow_mut().clear());
    v
}

/// The real tables' verdict.
fn real(bench: &Bench) -> Verdict {
    verdict_under(bench, (&[], ecsm::bn254::CURVE_B), &[])
}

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

/// A table whose rows are the verifier's own (its first `kept` columns
/// preprocessed).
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

/// The pages holding each `(address, words)`, later entries over earlier
/// ones: one page (of [`DEFAULT_PAGE_SIZE`] bytes, at a multiple of it) for
/// every page an aligned word lands on. Bytes past a page's end are on no
/// page here.
fn data_pages(values: &[(u64, Vec<u64>)]) -> Vec<PageConfig> {
    let size = DEFAULT_PAGE_SIZE as u64;
    let mut pages: Vec<(u64, Vec<u8>)> = Vec::new();
    for (a, v) in values {
        for (w, limb) in v.iter().enumerate() {
            let at = a.wrapping_add(8 * w as u64);
            let base = at - at % size;
            let i = match pages.iter().position(|(b, _)| *b == base) {
                Some(i) => i,
                None => {
                    pages.push((base, vec![0u8; 0x1000]));
                    pages.len() - 1
                }
            };
            let off = (at - base) as usize;
            let data = &mut pages[i].1;
            if data.len() < off + 8 {
                data.resize((off + 8).next_multiple_of(0x1000).min(DEFAULT_PAGE_SIZE), 0);
            }
            let n = (data.len() - off).min(8);
            data[off..off + n].copy_from_slice(&limb.to_le_bytes()[..n]);
        }
    }
    pages
        .into_iter()
        .map(|(base, data)| PageConfig::with_data(base, data))
        .collect()
}

/// The noise a result's place holds before the call.
const NOISE: u64 = 0xA5A5_5A5A_0F0F_F0F0;

/// The pages `calls` start from: each result's place noise, then each `P`
/// and `K` as its call reads it (later calls over earlier ones).
fn honest_pages(calls: &[Call]) -> Vec<PageConfig> {
    let mut values = Vec::new();
    for c in calls {
        values.push((c.op.addr_r, vec![NOISE; 8]));
    }
    for c in calls {
        values.push((c.op.addr_k, c.op.call.k.to_vec()));
        values.push((c.op.addr_p, words_of_point(&c.op.call.p).to_vec()));
    }
    data_pages(&values)
}

/// What a bench is made of: the calls (the CPU makes each at its
/// timestamp, the register file holds its addresses), the page, the two
/// tables' interactions.
struct Scene {
    calls: Vec<Call>,
    pages: Vec<PageConfig>,
    call_interactions: Vec<BusInteraction>,
    step_interactions: Vec<BusInteraction>,
    /// Extra step rows (a forger's), after the calls' own.
    extra_steps: Vec<StepRow>,
    /// Extra call rows (a forger's), after the calls' own.
    extra_rows: Vec<CallRow>,
    /// The value the register file holds in x13 at each call (the executor
    /// takes only [`executor::bn254::OP_MUL`]), and whether the call row
    /// reads it (a mutant's does not, and the file then answers no read).
    op_register: u64,
    reads_x13: bool,
}

impl Scene {
    fn of(calls: Vec<Call>) -> Self {
        let pages = honest_pages(&calls);
        Scene {
            calls,
            pages,
            call_interactions: bus_interactions(),
            step_interactions: steps::bus_interactions(),
            extra_steps: Vec::new(),
            extra_rows: Vec::new(),
            op_register: executor::bn254::OP_MUL,
            reads_x13: true,
        }
    }

    fn bench(&self) -> Bench {
        let mut call_rows: Vec<CallRow> = self.calls.iter().map(|c| c.row.clone()).collect();
        call_rows.extend(self.extra_rows.iter().cloned());
        let step_rows: Vec<StepRow> = self
            .calls
            .iter()
            .flat_map(|c| c.steps.iter().cloned())
            .chain(self.extra_steps.iter().cloned())
            .collect();
        let chip = generate_call_rows(
            &call_rows,
            call_rows.len().next_power_of_two().max(4),
            TraceForm::Wide,
        );
        let stepper = steps::generate_step_rows(
            &step_rows,
            step_rows.len().next_power_of_two().max(4),
            TraceForm::Wide,
        );
        // The memory: every message of the call rows replayed on the page.
        let mut msgs = Vec::new();
        for r in 0..call_rows.len() {
            let row: Vec<FE> = (0..cols::NUM_COLUMNS)
                .map(|c| *chip.get_main(r, c))
                .collect();
            msgs.extend(messages(&self.call_interactions, &row));
        }
        msgs.sort_by_key(|m| m.ts);
        let size = DEFAULT_PAGE_SIZE as u64;
        let on = |p: &PageConfig, key: u64| key >= p.page_base && key - p.page_base < size;
        let mut state: HashMap<u64, (u64, u64)> = HashMap::new();
        let mut memw = Vec::new();
        let mut keys = Vec::new();
        for m in msgs {
            let key = m.key;
            let (current, cur_ts) = *state.entry(key).or_insert_with(|| {
                match self
                    .pages
                    .iter()
                    .find(|p| key % WORD_BYTES == 0 && on(p, key))
                {
                    Some(page) => (
                        page_w::init_word(page, ((key - page.page_base) / WORD_BYTES) as usize),
                        0,
                    ),
                    None => (m.old.unwrap_or(0), 0),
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
        let mut pieces = Vec::new();
        for page in &self.pages {
            let finals: FinalWordMap = state
                .iter()
                .filter(|(key, _)| *key % WORD_BYTES == 0 && on(page, **key))
                .map(|(&key, &(value, timestamp))| (key, FinalWordState { timestamp, value }))
                .collect();
            pieces.push(page_piece(page, &finals));
        }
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
            name: NAME.into(),
            interactions: self.call_interactions.clone(),
            trace: chip,
            preprocessed: Vec::new(),
            constraints: Some(call_eval),
        });
        pieces.push(Piece {
            name: steps::NAME.into(),
            interactions: self.step_interactions.clone(),
            trace: stepper,
            preprocessed: Vec::new(),
            constraints: Some(step_eval),
        });
        // The CPU's calls, and the register file's values, the verifier's.
        let ecalls: Vec<u64> = self.calls.iter().map(|c| c.op.timestamp).collect();
        let calls = table(ecalls.len(), cpu::NUM_COLUMNS, |t, row| {
            t.main_table.set(row, cpu::TS, FE::from(ecalls[row]));
            t.main_table.set(row, cpu::MU, FE::one());
        });
        let number = executor::bn254::BN254_SYSCALL_NUMBER;
        pieces.push(truth_piece(
            "CPU",
            vec![BusInteraction::sender(
                BusId::Ecall,
                Multiplicity::Column(cpu::MU),
                vec![
                    column(cpu::TS),
                    BusValue::constant(0),
                    BusValue::constant(number & 0xFFFF_FFFF),
                    BusValue::constant(number >> 32),
                ],
            )],
            calls,
            cpu::NUM_COLUMNS,
        ));
        let reads: Vec<(u64, u64, u64)> = self
            .calls
            .iter()
            .flat_map(|c| {
                let (o, t) = (&c.op, c.op.timestamp);
                [
                    (11, o.addr_p, t),
                    (12, o.addr_k, t + 1),
                    (13, self.op_register, t + 1),
                    (10, o.addr_r, t + 2),
                ]
            })
            .filter(|&(reg, _, _)| reg != 13 || self.reads_x13)
            .collect();
        let file = table(reads.len(), regs::NUM_COLUMNS, |t, row| {
            let (reg, value, ts) = reads[row];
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

    /// The words memory ends with at the `i`-th call's result.
    fn written(&self, i: usize) -> Vec<u64> {
        let row = &self.calls[i].row;
        let point = |x: &[i64; LIMBS], y: &[i64; LIMBS]| -> Vec<u64> {
            [x, y]
                .iter()
                .flat_map(|v| {
                    (0..4).map(move |w| {
                        (0..4).fold(0u64, |acc, h| acc | ((v[4 * w + h] as u64) << (16 * h)))
                    })
                })
                .collect()
        };
        point(&row.rx, &row.ry)
    }
}

fn honest_scene(ops: Vec<Bn254Operation>) -> Scene {
    Scene::of(ops.into_iter().map(honest_call).collect())
}

// ---- chains a forger builds ----

/// The affine step from `a` with base `g`: a double (`op` false) or an add,
/// its slope `slope` when given (a free slope), else the chord's or the
/// tangent's. The row is solved for its witness.
fn forged_step(
    t: u64,
    round: u8,
    add: bool,
    next: bool,
    a: &Affine,
    g: &Affine,
    slope: Option<&BigUint>,
) -> (StepRow, Affine) {
    let (ax, ay, gx, gy) = (int(&a.x), int(&a.y), int(&g.x), int(&g.y));
    let m = match slope {
        Some(m) => m.clone(),
        None if add => ratio(gy.clone() - &ay, gx.clone() - &ax),
        None => ratio(BigInt::from(3) * &ax * &ax, BigInt::from(2) * &ay),
    };
    let mi = BigInt::from(m.clone());
    let v = if add { gx.clone() } else { ax.clone() };
    let x = modp(&mi * &mi - &ax - &v);
    let y = modp(&mi * (&ax - BigInt::from(x.clone())) - &ay);
    let r = Affine {
        x: words(&x),
        y: words(&y),
    };
    let step = ecsm::bn254::Step {
        round,
        add,
        next_add: next,
        result: r,
        slope: words(&m),
    };
    let row = StepRow::of(t, a, g, &step).expect("the step's identities hold modulo p");
    (row, r)
}

/// The steps of the schedule `(round, add, next)` from `p` at `t`, the
/// `free`-th step's slope given (when `Some`): its rows and its end.
fn forged_chain(
    t: u64,
    p: &Affine,
    schedule: &[(u8, bool, bool)],
    free: Option<(usize, BigUint)>,
) -> (Vec<StepRow>, Affine) {
    let mut a = *p;
    let mut rows = Vec::new();
    for (i, &(round, add, next)) in schedule.iter().enumerate() {
        let slope = free.as_ref().filter(|(at, _)| *at == i).map(|(_, m)| m);
        let (row, r) = forged_step(t, round, add, next, &a, p, slope);
        rows.push(row);
        a = r;
    }
    (rows, a)
}

/// The ladder's schedule for the bits of `k` (any value, not reduced).
fn schedule(k: &U256) -> Vec<(u8, bool, bool)> {
    let h = ecsm::bn254::top_bit(k).expect("a nonzero k");
    let mut out = Vec::new();
    for j in (0..h).rev() {
        let set = ecsm::bn254::bit(k, j);
        out.push((j as u8, false, set));
        if set {
            out.push((j as u8, true, false));
        }
    }
    out
}

/// A forger's call row: the values given, every witness that exists solved
/// (one that does not left zero, which the constraints then refuse).
fn forged_call_row(op: &Bn254Operation, q: u8, k: &U256, u: &U256) -> CallRow {
    let mut row = CallRow {
        timestamp: op.timestamp,
        addr_r: op.addr_r,
        addr_p: op.addr_p,
        addr_k: op.addr_k,
        mu: 1,
        h: ecsm::bn254::top_bit(k).map_or(0, |h| h as i64),
        px: limbs(&op.call.p.x),
        py: limbs(&op.call.p.y),
        rx: limbs(&op.call.r.x),
        ry: limbs(&op.call.r.y),
        k: limbs(&op.call.k),
        u: limbs(u),
        kbits: std::array::from_fn(|i| i64::from(ecsm::bn254::bit(k, i))),
        qbits: [0, 1, 2].map(|i| i64::from((q >> i) & 1)),
        kc: [0; CARRIES],
        sub: [[0; LIMBS]; 5],
        qx: [0; QUOTIENT_LIMBS],
        qy: [0; QUOTIENT_LIMBS],
        cx: [0; CARRIES],
        cy: [0; CARRIES],
    };
    lenient(&mut row);
    row
}

/// Every witness of `row` its values admit, the others left as they are.
fn lenient(row: &mut CallRow) {
    let (kc, _) = row.reduction_carries();
    row.kc = kc;
    let values = [row.px, row.py, row.rx, row.ry, row.k_reduced()];
    for (c, (v, (_, m))) in values.iter().zip(LESS_THAN).enumerate() {
        row.sub[c] = sub_limbs(v, m);
    }
    if let Ok(x) = solve(&row.curve_x_terms()) {
        (row.qx, row.cx) = (x.q, x.carries);
    }
    if let Ok(y) = solve(&row.curve_y_terms()) {
        (row.qy, row.cy) = (y.q, y.carries);
    }
}

// =========================================================================
// The bound
// =========================================================================

/// The range of `Σ_j a_j·b_(k−j)` for limbs in `[0, 2^16)`: the number of
/// products at position `k` times `(2^16 − 1)²`.
fn products_at(k: usize) -> i128 {
    if k > 2 * (LIMBS - 1) {
        return 0;
    }
    (k.saturating_sub(LIMBS - 1)..=k.min(LIMBS - 1)).count() as i128
}

const TOP: i128 = (1 << 16) - 1;

/// `[lo, hi]` of `coef·x` for `x` in `[0, max]`.
fn scaled(coef: i128, max: i128) -> (i128, i128) {
    let v = coef * max;
    (v.min(0), v.max(0))
}

fn add_range(a: (i128, i128), b: (i128, i128)) -> (i128, i128) {
    (a.0 + b.0, a.1 + b.1)
}

/// ★ The pair identities' bound, written first: for every identity of both
/// tables (the step's slope, x and y, for a double and for an add; the call's
/// two curve identities), with every limb a halfword, the quotient's 16 low
/// digits halfwords and its top one in `[−2^15, 2^15)`:
/// - each position's terms `|S_k| < 2^39`;
/// - an honest carry (the identity holding) stays in `[−2^23, 2^23)`, the
///   checked range: every row whose identity holds is laid out;
/// - with a forger's carries anywhere in the checked range, each pair
///   equation's terms stay below `2^57`, far under half the field: each is an
///   integer equation, and the 16 telescope to `N = Q·p` over the integers;
/// - the quotient of any identity on 256-bit operands fits its signed 17
///   digits, and the reduction `K = q·r + k` is an integer equation too.
#[test]
fn bn_carry_and_quotient_bounds_are_computed() {
    let conv = |coef: i128, k: usize| scaled(coef, products_at(k) * TOP * TOP);
    let lin = |coef: i128, k: usize| if k < LIMBS { scaled(coef, TOP) } else { (0, 0) };
    // Each identity's terms before the quotient, for op = 0 and op = 1.
    let identities: Vec<(&str, Box<dyn Fn(usize) -> (i128, i128)>)> = vec![
        // 2·b·m − 3·a² (double).
        (
            "step slope, double",
            Box::new(move |k| add_range(conv(2, k), conv(-3, k))),
        ),
        // m·g − m·a − d + b (add).
        (
            "step slope, add",
            Box::new(move |k| {
                add_range(
                    add_range(conv(1, k), conv(-1, k)),
                    add_range(lin(-1, k), lin(1, k)),
                )
            }),
        ),
        // m² − 2a − x (double); m² − a − g − x (add).
        (
            "step x, double",
            Box::new(move |k| add_range(conv(1, k), add_range(lin(-2, k), lin(-1, k)))),
        ),
        (
            "step x, add",
            Box::new(move |k| {
                add_range(
                    conv(1, k),
                    add_range(add_range(lin(-1, k), lin(-1, k)), lin(-1, k)),
                )
            }),
        ),
        // m·a − m·x − b − y.
        (
            "step y",
            Box::new(move |k| {
                add_range(
                    add_range(conv(1, k), conv(-1, k)),
                    add_range(lin(-1, k), lin(-1, k)),
                )
            }),
        ),
        // x² − U.
        (
            "call x² − U",
            Box::new(move |k| add_range(conv(1, k), lin(-1, k))),
        ),
        // y² − x·U − 3·MU.
        (
            "call y² − xU − 3",
            Box::new(move |k| {
                let r = add_range(conv(1, k), conv(-1, k));
                if k == 0 { add_range(r, (-3, 0)) } else { r }
            }),
        ),
    ];
    let half_field = i128::from((GOLDILOCKS - 1) / 2);
    for (name, terms) in &identities {
        // −Q·p at position k: Q_j in [0, 2^16) for j < 16, the top one in [−2^15, 2^15).
        let qp = |k: usize| -> (i128, i128) {
            let mut r = (0i128, 0i128);
            for j in k.saturating_sub(LIMBS - 1)..=k.min(QUOTIENT_LIMBS - 1) {
                let p = i128::from(P_LIMBS[k - j]);
                let (lo, hi) = if j == QUOTIENT_LIMBS - 1 {
                    (-(1i128 << 15), (1i128 << 15) - 1)
                } else {
                    (0, TOP)
                };
                r = add_range(r, (-hi * p, -lo * p));
            }
            r
        };
        let s: Vec<(i128, i128)> = (0..POSITIONS).map(|k| add_range(terms(k), qp(k))).collect();
        for (k, &(lo, hi)) in s.iter().enumerate() {
            assert!(
                lo > -(1 << 39) && hi < 1 << 39,
                "{name} position {k}: {lo}..{hi}"
            );
        }
        let (mut c_lo, mut c_hi) = (0i128, 0i128);
        for i in 0..PAIRS {
            let pair = add_range(s[2 * i], (s[2 * i + 1].0 << 16, s[2 * i + 1].1 << 16));
            // An honest carry: the floor of the pair plus the last carry.
            if i < CARRIES {
                c_lo = (pair.0 + c_lo).div_euclid(1 << 32);
                c_hi = (pair.1 + c_hi).div_euclid(1 << 32);
                assert!(
                    c_lo >= -i128::from(CARRY_OFFSET) && c_hi < i128::from(CARRY_OFFSET),
                    "{name} carry {i}: {c_lo}..{c_hi}"
                );
            }
            // A forger's carries anywhere in [−2^23, 2^23).
            let c = i128::from(CARRY_OFFSET);
            let worst = pair.0.abs().max(pair.1.abs()) + c + (c << 32);
            assert!(worst < 1 << 57, "{name} pair {i}: {worst}");
            assert!(worst < half_field, "{name} pair {i}");
        }
        // The quotient of N for operands below 2^256 fits 17 signed digits.
        let n_max: BigInt = (0..POSITIONS)
            .map(|k| BigInt::from(terms(k).0.abs().max(terms(k).1.abs())) << (16 * k))
            .sum();
        let q_max = n_max / BigInt::from(pb()) + 1;
        assert!(q_max < BigInt::one() << 271, "{name}: |Q| up to {q_max}");
    }
    // K = q·r + k: q·rᵢ + kᵢ + cᵢ − Kᵢ − 2^16·c_(i+1) with q ≤ 7, bytes c.
    let worst = 7 * TOP + TOP + 255 + TOP + (255 << 16);
    assert!(worst < 1 << 25 && worst < half_field);
    // The reduction's honest carries: q·r + k ≤ 5·r + r < 2^256·2 and K < 2^256,
    // so each is at most 6 (a byte).
    let six_r = rb() * 6u32;
    assert!(six_r < BigUint::one() << 257);
}

// =========================================================================
// The shape
// =========================================================================

/// The layouts' counts: 552 columns, 348 constraints of degree 2, 545
/// interactions for the call; 259 columns, 53 constraints of degree 3, 170
/// interactions for a step (the narrow row: one carry a pair of positions).
#[test]
fn bn_the_shape_is_counted() {
    assert_eq!(bus_interactions().len(), NUM_INTERACTIONS);
    assert_eq!(steps::bus_interactions().len(), steps::NUM_INTERACTIONS);
    assert_eq!(
        (cols::NUM_COLUMNS, constraint::COUNT, NUM_INTERACTIONS),
        (552, 348, 545)
    );
    assert_eq!(
        (
            steps::cols::NUM_COLUMNS,
            steps::constraint::COUNT,
            steps::NUM_INTERACTIONS
        ),
        (259, 53, 170)
    );
    let count = |bus: BusId, of: &[BusInteraction]| {
        of.iter().filter(|b| b.bus_id == u64::from(bus)).count()
    };
    let call = bus_interactions();
    assert_eq!(count(BusId::IsHalfword, &call), 240);
    assert_eq!(count(BusId::AreBytes, &call), 23);
    assert_eq!(count(BusId::BnBit, &call), 255);
    assert_eq!(count(BusId::BnChain, &call), 2);
    assert_eq!(count(BusId::MemWordMsg, &call), 20);
    assert_eq!(count(BusId::Memw, &call), 4);
    assert_eq!(count(BusId::Ecall, &call), 1);
    let step = steps::bus_interactions();
    assert_eq!(count(BusId::IsHalfword, &step), 144);
    assert_eq!(count(BusId::AreBytes, &step), 23);
    assert_eq!(count(BusId::BnBit, &step), 1);
    assert_eq!(count(BusId::BnChain, &step), 2);
    // Each chain tuple: the curve, T's two words, four coordinates of 16
    // halfwords, the round, the op.
    for bi in call
        .iter()
        .chain(&step)
        .filter(|b| b.bus_id == u64::from(BusId::BnChain))
    {
        assert_eq!(bi.values.len(), 69);
    }
    use stark::constraints::builder::ConstraintSet;
    assert_eq!(Bn254Constraints.max_degree(), 2);
    assert_eq!(Bn254StepConstraints.max_degree(), 3);
    assert_eq!(Bn254Constraints.meta().len(), constraint::COUNT);
    assert_eq!(Bn254StepConstraints.meta().len(), steps::constraint::COUNT);
}

/// The mutants with nothing taken out are the tables, on honest and on
/// random rows.
#[test]
fn bn_the_mutants_with_nothing_out_are_the_tables() {
    let mut rng = Rng(5);
    let call = honest_call(op(rng.point(), rng.scalar()));
    let mut rows = vec![call_row_values(&call.row)];
    let mut srows = vec![step_row_values(&call.steps[0])];
    for _ in 0..4 {
        rows.push(
            (0..cols::NUM_COLUMNS)
                .map(|_| FE::from(rng.next()))
                .collect(),
        );
        srows.push(
            (0..steps::cols::NUM_COLUMNS)
                .map(|_| FE::from(rng.next()))
                .collect(),
        );
    }
    for row in &rows {
        assert_eq!(
            constraint_values(&Bn254Constraints, row),
            constraint_values(
                &Bn254Mutant {
                    skip: vec![],
                    curve_b: 3
                },
                row
            )
        );
    }
    for row in &srows {
        assert_eq!(
            constraint_values(&Bn254StepConstraints, row),
            constraint_values(&Bn254StepMutant(vec![]), row)
        );
    }
}

// =========================================================================
// Honest rows
// =========================================================================

/// The calls the honest tests run: random points and scalars, the boundary
/// scalars (`k = 1` among them, no step), `−G`, and mainnet frames.
fn honest_ops(n: usize) -> Vec<Bn254Operation> {
    let mut rng = Rng(0x0dd_ba11);
    let r = ecsm::bn254::R;
    let mut r_plus_one = r;
    r_plus_one[0] += 1;
    let most = words(&((BigUint::from(3u32) << 252u32) - 1u32));
    let mut out = vec![
        op(G, [1, 0, 0, 0]),
        op(G, r_plus_one),
        op(G, [2, 0, 0, 0]),
        op(G, [3, 0, 0, 0]),
        op(G, most),
        op(G, [u64::MAX; 4]),
        op(
            Affine {
                x: G.x,
                y: words(&(pb() - 2u32)),
            },
            [0xdead_beef, 7, 0, 1 << 60],
        ),
    ];
    while out.len() < n {
        out.push(op(rng.point(), rng.scalar()));
    }
    out
}

/// ★ Every honest call's row and every one of its step rows hold every
/// constraint and every range lookup, `k = 1` makes no step, and the
/// counted lookups are the tables' own sends.
#[test]
fn bn_every_honest_row_holds() {
    let calls = bus_interactions();
    let step_calls = steps::bus_interactions();
    for o in honest_ops(16) {
        let (row, steps) = call_rows(&o).expect("an honest call");
        let values = call_row_values(&row);
        assert_eq!(call_refusal(&values, &[], 3, &calls), None, "{o:?}");
        let (_, k) = ecsm::bn254::reduce_scalar(&o.call.k);
        assert_eq!(steps.len(), ecsm::bn254::step_count(&k));
        for s in &steps {
            assert_eq!(step_refusal(&step_row_values(s), &[], &step_calls), None);
        }
        // The early count: each row's lookups as the tables send them.
        let sent = |interactions: &[BusInteraction], row: &[FE]| -> Vec<Vec<u64>> {
            let g = |c: usize| row[c];
            interactions
                .iter()
                .filter(|bi| {
                    bi.bus_id == u64::from(BusId::IsHalfword)
                        || bi.bus_id == u64::from(BusId::AreBytes)
                })
                .map(|bi| {
                    bi.values
                        .iter()
                        .flat_map(|v| v.combine_from(g))
                        .map(|x: FE| x.canonical_u64())
                        .collect()
                })
                .collect()
        };
        let as_tuples = |ops: Vec<crate::tables::bitwise::BitwiseOperation>| -> Vec<Vec<u64>> {
            ops.iter()
                .map(|b| match b.lookup_type {
                    crate::tables::bitwise::BitwiseOperationType::IsHalf => {
                        vec![u64::from(b.x) | (u64::from(b.y) << 8)]
                    }
                    _ => vec![u64::from(b.x), u64::from(b.y)],
                })
                .collect()
        };
        assert_eq!(as_tuples(row_bitwise_ops(&row)), sent(&calls, &values));
        for s in steps.iter().take(3) {
            assert_eq!(
                as_tuples(steps::row_bitwise_ops(s)),
                sent(&step_calls, &step_row_values(s))
            );
        }
    }
    // The mainnet frames' first calls.
    let data = include_bytes!("../../../crypto/ecsm/testdata/bn254-ecmul-block-26551942.bin");
    let be = |s: &[u8]| -> U256 {
        std::array::from_fn(|i| u64::from_be_bytes(s[24 - 8 * i..32 - 8 * i].try_into().unwrap()))
    };
    for f in data.chunks_exact(160).take(6) {
        let p = Affine {
            x: be(&f[..32]),
            y: be(&f[32..64]),
        };
        let o = op(p, be(&f[64..96]));
        let (row, steps) = call_rows(&o).expect("a mainnet call");
        assert_eq!(call_refusal(&call_row_values(&row), &[], 3, &calls), None);
        for s in &steps {
            assert_eq!(step_refusal(&step_row_values(s), &[], &step_calls), None);
        }
    }
}

/// ★ Honest benches are accepted whole: one call; several calls in one
/// table, `k = 1` among them (no step), aliased operands (the result over
/// the point, over the scalar, all three at one place); and the memory ends
/// with each call's result.
#[test]
fn bn_honest_benches_are_accepted() {
    let mut rng = Rng(77);
    let one = honest_scene(vec![op(rng.point(), rng.scalar())]);
    let v = real(&one.bench());
    assert!(v.accepted(), "{v:?}");
    assert_eq!(
        one.written(0),
        words_of_point(&one.calls[0].op.call.r).to_vec()
    );

    let base = DATA + 0x800;
    let p = rng.point();
    let k = rng.scalar();
    let ops = vec![
        op_at(rng.point(), rng.scalar(), places(0), TS),
        op_at(G, [1, 0, 0, 0], places(1), TS + 16),
        // The result over the point.
        op_at(p, k, [base, base, base + 0x80], TS + 32),
        op_at(rng.point(), rng.scalar(), places(2), TS + 48),
    ];
    let v = real(&honest_scene(ops).bench());
    assert!(v.accepted(), "{v:?}");

    // The scalar inside the point (K is P's x), all three at one place.
    let p = rng.point();
    let o = op_at(p, p.x, [base, base, base], TS);
    let v = real(&honest_scene(vec![o]).bench());
    assert!(v.accepted(), "{v:?}");
}

// =========================================================================
// The three forged calls
// =========================================================================

/// ★ Forged call 1: `P = (0, 1)`, of order 3 on `y² = x³ + 1`, with `K = 5`.
/// The chain doubles to `−P`, back to `P`, then adds `P` to `P`: the chord's
/// slope is free, and the forger writes `(m², −m³ − 1)` for `m = 1`. The real
/// call row refuses it by its curve identity `y² − x·U − 3` alone. Mutants
/// that take that identity out, or set `b = 1`, accept the wrong result.
/// And for `P = (3, 9/2)` (order 3 on `y² = x³ − 27/4`) with the forged
/// `U = 23/4`: the second identity holds (`81/4 − 69/4 − 3 = 0`), only
/// `x² − U` refuses it, and the mutant without it accepts.
#[test]
fn bn_off_curve_order_three_point_is_refused() {
    let k5 = [5u64, 0, 0, 0];
    let cases: Vec<(&str, Affine, U256)> = vec![
        (
            "(0, 1)",
            Affine {
                x: [0; 4],
                y: [1, 0, 0, 0],
            },
            [0; 4],
        ),
        (
            "(3, 9/2)",
            Affine {
                x: [3, 0, 0, 0],
                y: words(&ratio(BigInt::from(9), BigInt::from(2))),
            },
            words(&ratio(BigInt::from(23), BigInt::from(4))),
        ),
    ];
    for (name, p, u) in cases {
        // 5 = 0b101: double (round 1), double (round 0), add with A = P.
        let sched = schedule(&k5);
        assert_eq!(
            sched,
            vec![(1, false, false), (0, false, true), (0, true, false)]
        );
        let (steps, r) = forged_chain(TS, &p, &sched, Some((2, BigUint::one())));
        // The accumulator before the add is P itself: the forger's slope.
        assert_eq!(steps[2].ax, limbs(&p.x));
        assert_eq!(steps[2].ay, limbs(&p.y));
        let o = op_with(p, k5, r);
        let row = forged_call_row(&o, 0, &k5, &u);
        let scene = Scene::of(vec![Call { op: o, row, steps }]);
        let bench = scene.bench();
        let v = real(&bench);
        assert!(!v.accepted(), "{name}");
        let broken: Vec<usize> = v.broken.iter().map(|(_, _, c)| *c).collect();
        let curve_x: Vec<usize> = (constraint::CURVE_X..constraint::CURVE_X + PAIRS).collect();
        let curve_y: Vec<usize> = (constraint::CURVE_Y..constraint::CURVE_Y + PAIRS).collect();
        assert!(
            v.left.is_empty() && v.unanswered.is_empty(),
            "{name}: {v:?}"
        );
        if name == "(0, 1)" {
            assert!(
                broken.iter().all(|c| curve_y.contains(c)),
                "{name}: {broken:?}"
            );
            assert!(
                verdict_under(&bench, (&curve_y, 3), &[]).accepted(),
                "{name}"
            );
            assert!(
                verdict_under(&bench, (&[], 1), &[]).accepted(),
                "{name}: b = 1"
            );
        } else {
            assert!(
                broken.iter().all(|c| curve_x.contains(c)),
                "{name}: {broken:?}"
            );
            assert!(
                verdict_under(&bench, (&curve_x, 3), &[]).accepted(),
                "{name}"
            );
        }
        // The forged result is not on the curve's group: R ≠ [5]P mod p.
        assert_ne!(r, p);
    }
}

/// ★ Forged call 2: `K = r + 2` stated unreduced (`q = 0`, `k = r + 2`,
/// 254 bits). Every step is regular until the last add, whose accumulator is
/// `[r + 1]P = P`: the slope is free, and the forger writes a point that is
/// not `[2]P`. The real call row refuses it by `k < r` alone; the mutant
/// without that chain accepts the wrong result.
#[test]
fn bn_unreduced_scalar_r_plus_two_is_refused() {
    let p = Rng(3).point();
    let k = words(&(rb() + 2u32));
    let sched = schedule(&k);
    let last = sched.len() - 1;
    assert!(sched[last].1, "the last step is an add");
    let (steps, r) = forged_chain(TS, &p, &sched, Some((last, BigUint::from(7u32))));
    assert_eq!(steps[last].ax, limbs(&p.x), "the add meets P itself");
    assert_ne!(r, ecsm::bn254::mul(&p, &[2, 0, 0, 0]).unwrap());
    let o = op_with(p, k, r);
    let u = ecsm::bn254::square_mod_p(&p.x);
    let row = forged_call_row(&o, 0, &k, &u);
    let bench = Scene::of(vec![Call { op: o, row, steps }]).bench();
    let v = real(&bench);
    let k_chain: Vec<usize> = (constraint::LESS_THAN + 32..constraint::LESS_THAN + 40).collect();
    assert!(v.left.is_empty() && v.unanswered.is_empty(), "{v:?}");
    assert!(
        !v.broken.is_empty() && v.broken.iter().all(|(_, _, c)| k_chain.contains(c)),
        "{v:?}"
    );
    assert!(verdict_under(&bench, (&k_chain, 3), &[]).accepted());
}

/// ★ Forged call 3: the result `R + p` (`x` or `y`; it fits 256 bits) on
/// the bus and in memory, the last step emitting it (its identities hold
/// modulo `p`): a second encoding of the right point. The real call row
/// refuses it by `xR < p` (or `yR < p`) alone; the mutant without that
/// chain accepts it. (`bn_result_has_unique_encoding`.)
#[test]
fn bn_result_plus_p_is_refused() {
    let mut rng = Rng(21);
    for coordinate in [0usize, 1] {
        let o = op(rng.point(), rng.scalar());
        let mut call = honest_call(o);
        let r = o.call.r;
        let mut forged = r;
        let target = if coordinate == 0 {
            &mut forged.x
        } else {
            &mut forged.y
        };
        *target = words(&(big(target) + pb()));
        // The last step emits the second encoding.
        let last = call.steps.len() - 1;
        let s = &mut call.steps[last];
        if coordinate == 0 {
            s.rx = limbs(&forged.x);
        } else {
            s.ry = limbs(&forged.y);
        }
        s.fill_witness().expect("the identities hold modulo p");
        call.op.call.r = forged;
        call.row.rx = limbs(&forged.x);
        call.row.ry = limbs(&forged.y);
        lenient(&mut call.row);
        let bench = Scene::of(vec![call]).bench();
        let v = real(&bench);
        let chain = constraint::LESS_THAN + 8 * (2 + coordinate);
        let chain: Vec<usize> = (chain..chain + 8).collect();
        assert!(v.left.is_empty() && v.unanswered.is_empty(), "{v:?}");
        assert!(
            !v.broken.is_empty() && v.broken.iter().all(|(_, _, c)| chain.contains(c)),
            "{v:?}"
        );
        assert!(verdict_under(&bench, (&chain, 3), &[]).accepted());
    }
}

// =========================================================================
// More forgers' tools
// =========================================================================

/// What a forger changes in one step: its slope, its result's `x` or `y`
/// (each identity broken alone), or nothing.
#[derive(Clone)]
enum Bend {
    None,
    Slope(BigUint),
    X(BigUint),
    Y(BigUint),
}

/// The step from `a` with base `g` (the honest slope and result unless
/// `bend` changes one), every identity that holds solved, the others left
/// zero (which their constraints refuse).
fn bent_step(
    t: u64,
    round: u8,
    add: bool,
    next: bool,
    a: &Affine,
    g: &Affine,
    bend: &Bend,
) -> (StepRow, Affine) {
    let (ax, ay, gx, gy) = (int(&a.x), int(&a.y), int(&g.x), int(&g.y));
    let m = match bend {
        Bend::Slope(m) => m.clone(),
        _ if add => ratio(gy.clone() - &ay, gx.clone() - &ax),
        _ => ratio(BigInt::from(3) * &ax * &ax, BigInt::from(2) * &ay),
    };
    let mi = BigInt::from(m.clone());
    let v = if add { gx.clone() } else { ax.clone() };
    let x = match bend {
        Bend::X(x) => x.clone(),
        _ => modp(&mi * &mi - &ax - &v),
    };
    let y = match bend {
        Bend::Y(y) => y.clone(),
        _ => modp(&mi * (&ax - BigInt::from(x.clone())) - &ay),
    };
    let r = Affine {
        x: words(&x),
        y: words(&y),
    };
    let mut row = StepRow {
        timestamp: t,
        round: i64::from(round),
        op: i64::from(add),
        next: i64::from(next),
        mu: 1,
        ax: limbs(&a.x),
        ay: limbs(&a.y),
        gx: limbs(&g.x),
        gy: limbs(&g.y),
        rx: limbs(&r.x),
        ry: limbs(&r.y),
        lambda: limbs(&words(&m)),
        q: [[0; QUOTIENT_LIMBS]; 3],
        c: [[0; CARRIES]; 3],
    };
    lenient_step(&mut row);
    (row, r)
}

/// Every identity of `row` that holds solved, the others left as they are.
fn lenient_step(row: &mut StepRow) {
    for (r, n) in row.terms().iter().enumerate() {
        if let Ok(solved) = solve(n) {
            row.q[r] = solved.q;
            row.c[r] = solved.carries;
        }
    }
}

/// The pair carries of `row`'s identities for its quotients as they stand
/// (a split quotient limb kept).
fn recarry_step(row: &mut StepRow) {
    for (r, n) in row.terms().iter().enumerate() {
        let (c, exact) = pair_carries(&minus_qp(n, &row.q[r]));
        assert!(exact, "identity {r} holds");
        row.c[r] = c;
    }
}

/// The same for a call row's curve identities.
fn recarry_call(row: &mut CallRow) {
    let (cx, ex) = pair_carries(&minus_qp(&row.curve_x_terms(), &row.qx));
    let (cy, ey) = pair_carries(&minus_qp(&row.curve_y_terms(), &row.qy));
    assert!(ex && ey, "the curve identities hold");
    (row.cx, row.cy) = (cx, cy);
}

/// The steps of `schedule` from `p` at `t`, the `at`-th step bent.
fn bent_chain(
    t: u64,
    p: &Affine,
    schedule: &[(u8, bool, bool)],
    at: usize,
    bend: &Bend,
) -> (Vec<StepRow>, Affine) {
    let mut a = *p;
    let mut rows = Vec::new();
    for (i, &(round, add, next)) in schedule.iter().enumerate() {
        let b = if i == at { bend.clone() } else { Bend::None };
        let (row, r) = bent_step(t, round, add, next, &a, p, &b);
        rows.push(row);
        a = r;
    }
    (rows, a)
}

/// A call of `[k]P` whose steps follow `schedule` (the forger's), with the
/// result they end at, the call row's values honest for `k`.
fn call_with_steps(p: Affine, k: U256, steps: Vec<StepRow>, r: Affine) -> Call {
    let o = op_with(p, k, r);
    let (q, reduced) = ecsm::bn254::reduce_scalar(&k);
    let row = forged_call_row(&o, q, &reduced, &ecsm::bn254::square_mod_p(&p.x));
    Call { op: o, row, steps }
}

/// The constraint indices `first..first + n`.
fn span(first: usize, n: usize) -> Vec<usize> {
    (first..first + n).collect()
}

/// Whether the verdict refuses only by constraints of the given table, all
/// among `allowed`, with every bus balanced and every lookup answered.
fn refused_by_constraints(v: &Verdict, table: &str, allowed: &[usize]) -> bool {
    v.left.is_empty()
        && v.unanswered.is_empty()
        && v.preprocessed.is_empty()
        && !v.broken.is_empty()
        && v.broken
            .iter()
            .all(|(t, _, c)| t == table && allowed.contains(c))
}

/// `interactions` with every chain tuple's values at `drop` (positions in
/// the 69-value tuple) taken out: a mutant of the chain.
fn chain_without(
    interactions: &[BusInteraction],
    drop: &[usize],
    receives_only: bool,
) -> Vec<BusInteraction> {
    interactions
        .iter()
        .map(|bi| {
            let mut bi = bi.clone();
            if bi.bus_id == u64::from(BusId::BnChain) && (!receives_only || !bi.is_sender) {
                bi.values = bi
                    .values
                    .into_iter()
                    .enumerate()
                    .filter(|(i, _)| !drop.contains(i))
                    .map(|(_, v)| v)
                    .collect();
            }
            bi
        })
        .collect()
}

/// A field element as the `i64` that [`fe`] maps back to it.
fn as_i64(v: FE) -> i64 {
    let v = v.canonical_u64();
    if v < 1 << 63 {
        v as i64
    } else {
        (v as i128 - GOLDILOCKS as i128) as i64
    }
}

// =========================================================================
// Padding and flags
// =========================================================================

/// ★ No ticket on padding, on either table. A forger skips the add of a set
/// bit (`k = 11`: the double at round 1 asks for none) and lets a padding
/// step row (`MU = 0`, `NEXT = 1`) send that bit's ticket: the call writes
/// `[9]P`. Then the other way: an add where the bit is clear (`k = 9`, an
/// add at round 1) whose extra ticket a padding call row receives (`MU = 0`,
/// its bit 1 set, `K = 2` so its reduction holds): `[11]P`. The real tables
/// refuse each by `NEXT·(1 − MU)` or `(Σ kᵢ)·(1 − MU)` alone; the mutant
/// without it accepts the wrong result.
#[test]
fn bn_padding_has_no_tickets() {
    let p = Rng(8).point();
    // The step's ticket on padding.
    let sched = vec![
        (2, false, false),
        (1, false, false),
        (0, false, true),
        (0, true, false),
    ];
    let (mut rows, r) = forged_chain(TS, &p, &sched, None);
    assert_eq!(r, ecsm::bn254::mul(&p, &[9, 0, 0, 0]).unwrap());
    let mut ticket = rows[0].clone();
    ticket.round = 1;
    ticket.op = 0;
    ticket.next = 1;
    ticket.mu = 0;
    for v in [
        &mut ticket.ax,
        &mut ticket.ay,
        &mut ticket.gx,
        &mut ticket.gy,
        &mut ticket.rx,
        &mut ticket.ry,
        &mut ticket.lambda,
    ] {
        *v = [0; LIMBS];
    }
    ticket.q = [[0; QUOTIENT_LIMBS]; 3];
    ticket.c = [[0; CARRIES]; 3];
    rows.push(ticket);
    let bench = Scene::of(vec![call_with_steps(p, [11, 0, 0, 0], rows, r)]).bench();
    let pad = [steps::constraint::NEXT_PADDING];
    assert!(
        refused_by_constraints(&real(&bench), steps::NAME, &pad),
        "{:?}",
        real(&bench)
    );
    assert!(verdict_under(&bench, (&[], 3), &pad).accepted());

    // The call row's receive on padding.
    let sched = vec![
        (2, false, false),
        (1, false, true),
        (1, true, false),
        (0, false, true),
        (0, true, false),
    ];
    let (rows, r) = forged_chain(TS, &p, &sched, None);
    assert_eq!(r, ecsm::bn254::mul(&p, &[11, 0, 0, 0]).unwrap());
    let mut scene = Scene::of(vec![call_with_steps(p, [9, 0, 0, 0], rows, r)]);
    let mut pad = scene.calls[0].row.clone();
    pad.mu = 0;
    pad.h = 0;
    for v in [
        &mut pad.px,
        &mut pad.py,
        &mut pad.rx,
        &mut pad.ry,
        &mut pad.k,
        &mut pad.u,
    ] {
        *v = [0; LIMBS];
    }
    pad.kbits = [0; K_BITS];
    pad.kbits[1] = 1;
    pad.k[0] = 2;
    pad.qbits = [0; 3];
    pad.kc = [0; CARRIES];
    pad.sub = [[0; LIMBS]; 5];
    pad.sub[4][0] = 2;
    (pad.qx, pad.qy, pad.cx, pad.cy) = (
        [0; QUOTIENT_LIMBS],
        [0; QUOTIENT_LIMBS],
        [0; CARRIES],
        [0; CARRIES],
    );
    scene.extra_rows.push(pad);
    let bench = scene.bench();
    let pad = [constraint::K_PADDING];
    assert!(
        refused_by_constraints(&real(&bench), NAME, &pad),
        "{:?}",
        real(&bench)
    );
    assert!(verdict_under(&bench, (&pad, 3), &[]).accepted());
}

/// ★ Each flag rule alone refuses its forged row, every other constraint
/// and lookup of the row holding, and the mutant without it takes the row:
/// a step's `NEXT = 2` and `OP = 2` (its identities solved for `op = 2`), an
/// add asking for an add, a call row's scalar bit 2 (its `K` adjusted so the
/// reduction holds) and its `q₀ = 2` (`q = 2` read as `2 + 0 + 0`: the true
/// value, the rule keeps the trace canonical).
///
/// On the buses these are guards the others imply (said here, shown on the
/// bench): a received `op` matches a sent one, the seed's 0 or a `NEXT`;
/// a `NEXT = 2` row's tuple (`op = 2`) has no receiver while `OP` is a bit;
/// an add at a round is made only by a row at that round with `NEXT = 1`,
/// each sending that round's ticket, so the bit bus holds one add a round
/// and an add asking for an add leaves a ticket over.
#[test]
fn bn_flags_are_bits() {
    let mut rng = Rng(31);
    let o = op(rng.point(), rng.scalar());
    let (row, chain) = call_rows(&o).unwrap();
    let step_all = steps::bus_interactions();
    let call_all = bus_interactions();
    let double = chain
        .iter()
        .find(|s| s.op == 0 && s.next == 0)
        .unwrap()
        .clone();
    let add = chain.iter().find(|s| s.op == 1).unwrap().clone();

    // NEXT = 2 on a double.
    let mut f = double.clone();
    f.next = 2;
    let v = step_row_values(&f);
    let rule = [steps::constraint::NEXT_BIT];
    assert_eq!(
        step_refusal(&v, &[], &step_all),
        Some(format!("constraints {rule:?}"))
    );
    assert_eq!(step_refusal(&v, &rule, &step_all), None);

    // OP = 2: the identities solved for op = 2. The slope's m solves
    // −(2bm − 3a²) + 2·(m(g − a) − (d − b)) = 0, x = m² − 2g solves
    // m² − (2 − op)·a − op·g − x = 0, and y as always.
    let g = o.call.p;
    let a = ecsm::bn254::mul(&g, &[3, 0, 0, 0]).unwrap();
    let (ax, ay, gx, gy) = (int(&a.x), int(&a.y), int(&g.x), int(&g.y));
    let m = ratio(
        BigInt::from(2) * &gy - BigInt::from(2) * &ay - BigInt::from(3) * &ax * &ax,
        BigInt::from(2) * (&gx - &ax - &ay),
    );
    let mi = BigInt::from(m.clone());
    let x = modp(&mi * &mi - BigInt::from(2 - 2) * &ax - BigInt::from(2) * &gx);
    let y = modp(&mi * (&ax - BigInt::from(x.clone())) - &ay);
    let mut f = double.clone();
    (f.op, f.next) = (2, 0);
    (f.ax, f.ay, f.gx, f.gy) = (limbs(&a.x), limbs(&a.y), limbs(&g.x), limbs(&g.y));
    (f.rx, f.ry, f.lambda) = (limbs(&words(&x)), limbs(&words(&y)), limbs(&words(&m)));
    f.fill_witness().expect("the identities hold for op = 2");
    let v = step_row_values(&f);
    let rule = [steps::constraint::OP_BIT];
    assert_eq!(
        step_refusal(&v, &[], &step_all),
        Some(format!("constraints {rule:?}"))
    );
    assert_eq!(step_refusal(&v, &rule, &step_all), None);

    // An add asking for an add.
    let mut f = add.clone();
    f.next = 1;
    let v = step_row_values(&f);
    let rule = [steps::constraint::ADD_ASKS_NO_ADD];
    assert_eq!(
        step_refusal(&v, &[], &step_all),
        Some(format!("constraints {rule:?}"))
    );
    assert_eq!(step_refusal(&v, &rule, &step_all), None);

    // A scalar bit of 2: bit i doubled, K raised by 2^i so the reduction holds.
    let i = (0..239)
        .find(|&i| row.kbits[i] == 1 && row.kbits[i + 1] == 0 && (i + 1) % 16 != 0)
        .unwrap();
    let mut f = row.clone();
    f.kbits[i] = 2;
    let mut k = big(&o.call.k) + (BigUint::one() << i);
    k %= BigUint::one() << 256u32;
    f.k = limbs(&words(&k));
    lenient(&mut f);
    let v = call_row_values(&f);
    let rule = [constraint::K_BIT + i];
    assert!(f.reduction_carries().1);
    assert_eq!(
        call_refusal(&v, &[], 3, &call_all),
        Some(format!("constraints {rule:?}"))
    );
    assert_eq!(call_refusal(&v, &rule, 3, &call_all), None);

    // q₀ = 2 for q = 2: the true value.
    let mut two = o;
    two.call.k = words(&(big(&reduced_of(&o.call.k)) + rb() * 2u32));
    let (f2, _) = call_rows(&two).unwrap();
    assert_eq!(f2.qbits, [0, 1, 0]);
    let mut f = f2.clone();
    f.qbits = [2, 0, 0];
    lenient(&mut f);
    let v = call_row_values(&f);
    let rule = [constraint::Q_BIT];
    assert_eq!(
        call_refusal(&v, &[], 3, &call_all),
        Some(format!("constraints {rule:?}"))
    );
    assert_eq!(call_refusal(&v, &rule, 3, &call_all), None);

    // On the bench: an add asking for an add, with the rule taken out, leaves
    // its extra ticket over (k = 5: the add at round 0 asks for a second).
    let p = rng.point();
    let sched = vec![
        (1, false, false),
        (0, false, true),
        (0, true, true),
        (0, true, false),
    ];
    let (rows, r) = forged_chain(TS, &p, &sched, None);
    let bench = Scene::of(vec![call_with_steps(p, [5, 0, 0, 0], rows, r)]).bench();
    let v = verdict_under(&bench, (&[], 3), &[steps::constraint::ADD_ASKS_NO_ADD]);
    assert!(v.refused_only_on(BusId::BnBit), "{v:?}");
}

/// `K mod r`.
fn reduced_of(k: &U256) -> U256 {
    ecsm::bn254::reduce_scalar(k).1
}

/// ★ `q₂·q₁ = 0` is a guard the reduction implies: `q ≥ 6` makes `q·r ≥ 6r
/// > 2^256 − 1 ≥ K`, and no witness of the reduction exists (its top carry
/// zero, `K` in 16 halfwords, `k ≥ 0`).
#[test]
fn bn_q_below_six_is_implied() {
    assert!(rb() * 6u32 > (BigUint::one() << 256u32) - 1u32);
    let o = op(G, [u64::MAX; 4]);
    let (row, _) = call_rows(&o).unwrap();
    assert_eq!(row.q(), 5);
    for q in [6u8, 7] {
        let mut f = row.clone();
        f.qbits = [0, 1, 2].map(|i| i64::from((q >> i) & 1));
        // No k makes q·r + k = K: the reduction's chain is not exact.
        f.kbits = [0; K_BITS];
        assert!(!f.reduction_carries().1, "q = {q}");
    }
}

// =========================================================================
// The top bit and the scalar
// =========================================================================

/// ★ `h` is the top set bit. A forger names a clear bit above it (`h + 1`):
/// the seed starts a round higher and the chain computes `[k + 2^(h+1)]P`;
/// the call row's own ticket `(T, h + 1)` has no receive. Below the top bit,
/// or at 254 or 255, the tickets do not balance either. The mutant without
/// the `(T, h)` send accepts the first forgery (bit `h`'s ticket then comes
/// from the double at round `h`). `h`'s byte check is a guard the bit bus
/// implies: `h = 256` is refused on the bus with it taken out.
#[test]
fn bn_top_bit_index_is_the_top_set_bit() {
    let p = Rng(41).point();
    let k: U256 = [0b1_0110, 0, 0, 0];
    let true_h = 4u8;
    // h + 1: the chain of k + 2^5 from round 4.
    let k_up: U256 = [k[0] + (1 << 5), 0, 0, 0];
    let (rows, r) = forged_chain(TS, &p, &schedule(&k_up), None);
    let mut call = call_with_steps(p, k, rows, r);
    call.row.h = i64::from(true_h) + 1;
    let mut scene = Scene::of(vec![call]);
    let v = real(&scene.bench());
    assert!(v.refused_only_on(BusId::BnBit), "{v:?}");
    scene.call_interactions = without(&bus_interactions(), |_, bi| {
        bi.bus_id == u64::from(BusId::BnBit) && bi.is_sender
    });
    assert!(
        real(&scene.bench()).accepted(),
        "the mutant takes [k + 32]P"
    );

    // Below the top set bit: the seed at bit 2, the top bit's ticket missing.
    let low: U256 = [k[0] & 0b111, 0, 0, 0];
    let (rows, r) = forged_chain(TS, &p, &schedule(&low), None);
    let mut call = call_with_steps(p, k, rows, r);
    call.row.h = 2;
    let v = real(&Scene::of(vec![call]).bench());
    assert!(v.refused_only_on(BusId::BnBit), "{v:?}");

    // At 254, 255 (bytes) and 256 (not a byte): no bit holds the ticket.
    for h in [254i64, 255, 256] {
        let (rows, r) = forged_chain(TS, &p, &schedule(&k), None);
        let mut call = call_with_steps(p, k, rows, r);
        call.row.h = h;
        let scene = Scene::of(vec![call]);
        let v = real(&scene.bench());
        assert!(!v.accepted(), "h = {h}");
        assert!(!v.left_on(BusId::BnBit).is_empty(), "h = {h}: {v:?}");
        if h == 256 {
            assert!(!v.unanswered.is_empty(), "h = 256 is no byte");
            let mut scene = scene;
            scene.call_interactions = without(&bus_interactions(), range_check_of(cols::H));
            let v = real(&scene.bench());
            assert!(
                v.unanswered.is_empty()
                    && v.broken.is_empty()
                    && !v.left_on(BusId::BnBit).is_empty(),
                "the byte check is implied: {v:?}"
            );
        }
    }
}

/// ★ The scalar's 256 bits are all used: `K = 2^256 − 1` (q = 5) is proven;
/// a forger who flips a bit of `k`'s top limb (bits 240–253) while the
/// lower limbs stay `K`'s is refused by the top limb's reduction equation
/// alone, and the mutant without it accepts `[k']P`.
#[test]
fn bn_scalar_uses_all_256_bits() {
    let mut rng = Rng(51);
    let v = real(&honest_scene(vec![op(rng.point(), [u64::MAX; 4])]).bench());
    assert!(v.accepted(), "{v:?}");

    let p = rng.point();
    // k with bit 250 clear and k + 2^250 still below r.
    let k: U256 = [
        0x1234_5678_9abc_def1,
        0x0fed_cba9_8765_4321,
        7,
        0x0000_0000_0000_0001,
    ];
    assert!(!ecsm::bn254::bit(&k, 250));
    let mut flipped = k;
    flipped[3] |= 1 << (250 - 192);
    assert!(big(&flipped) < rb());
    let (rows, r) = forged_chain(TS, &p, &schedule(&flipped), None);
    let o = op_with(p, k, r);
    let row = forged_call_row(&o, 0, &flipped, &ecsm::bn254::square_mod_p(&p.x));
    let bench = Scene::of(vec![Call {
        op: o,
        row,
        steps: rows,
    }])
    .bench();
    let top = [constraint::REDUCTION + 15];
    assert!(
        refused_by_constraints(&real(&bench), NAME, &top),
        "{:?}",
        real(&bench)
    );
    assert!(verdict_under(&bench, (&top, 3), &[]).accepted());
}

/// ★ A zero residue (`K = q·r`, `q = 0…5`) has no row: `k = 0` has no set
/// bit, so whatever `h` the forger names, its ticket has no receive. The
/// forger's call (`R = P`, the seed taken as the drain, no step) is refused
/// on the bit bus alone.
#[test]
fn bn_raw_zero_residue_is_refused() {
    let p = Rng(61).point();
    for q in 0..=5u32 {
        let k = words(&(rb() * q));
        let o = op_with(p, k, p);
        let row = forged_call_row(&o, q as u8, &[0; 4], &ecsm::bn254::square_mod_p(&p.x));
        assert_eq!(row.h, 0);
        let v = real(
            &Scene::of(vec![Call {
                op: o,
                row,
                steps: vec![],
            }])
            .bench(),
        );
        assert!(v.refused_only_on(BusId::BnBit), "q = {q}: {v:?}");
    }
}

/// ★ `k = 1` (`K = 1`, `K = r + 1`) is `P` with no step: the seed is the
/// drain. A forger's other result with no step leaves the seed and the drain
/// apart on the chain.
#[test]
fn bn_k_one_no_steps() {
    let mut rng = Rng(71);
    let p = rng.point();
    let mut r1 = ecsm::bn254::R;
    r1[0] += 1;
    for k in [[1u64, 0, 0, 0], r1] {
        let call = honest_call(op(p, k));
        assert!(call.steps.is_empty());
        assert_eq!(call.op.call.r, p);
        assert!(real(&Scene::of(vec![call.clone()]).bench()).accepted());
        let other = ecsm::bn254::mul(&p, &[2, 0, 0, 0]).unwrap();
        let o = op_with(p, k, other);
        let (q, reduced) = ecsm::bn254::reduce_scalar(&k);
        let row = forged_call_row(&o, q, &reduced, &ecsm::bn254::square_mod_p(&p.x));
        let v = real(
            &Scene::of(vec![Call {
                op: o,
                row,
                steps: vec![],
            }])
            .bench(),
        );
        assert!(v.refused_only_on(BusId::BnChain), "{v:?}");
    }
}

// =========================================================================
// The call's words and registers
// =========================================================================

/// ★ The call's registers and words are its own. The operation register:
/// x13 holding 0 (an add, which the executor refuses) is refused on the
/// register bus; the mutant without the x13 read takes it
/// (`bn_raw_bad_op_is_refused`). A scalar word: the mutant without `K`'s
/// top word read takes a forger's `K'` (another top word) and writes
/// `[K']P`. A result word: the mutant without the write of `R`'s last word
/// leaves the result's place with its old word, the executor's result not in
/// memory.
#[test]
fn bn_abi_words_and_registers_are_bound() {
    let mut rng = Rng(81);
    let o = op(rng.point(), rng.scalar());
    let call = honest_call(o);
    let all = bus_interactions();

    // x13 = 0.
    let mut scene = Scene::of(vec![call.clone()]);
    scene.op_register = 0;
    let v = real(&scene.bench());
    assert!(v.refused_only_on(BusId::Memw), "{v:?}");
    let is_x13 = |_: usize, bi: &BusInteraction| {
        bi.bus_id == u64::from(BusId::Memw) && bi.values.get(9).and_then(const_of) == Some(26)
    };
    scene.call_interactions = without(&all, is_x13);
    scene.reads_x13 = false;
    let v = real(&scene.bench());
    assert!(v.accepted(), "{v:?}");

    // K's top word: a forger's K' with another top word.
    let mut forged_k = o.call.k;
    forged_k[3] ^= 0x0101;
    let (fq, fk) = ecsm::bn254::reduce_scalar(&forged_k);
    let (rows, r) = forged_chain(TS, &o.call.p, &schedule(&fk), None);
    assert_ne!(r, o.call.r);
    let fo = op_with(o.call.p, o.call.k, r);
    let mut row = forged_call_row(&fo, fq, &fk, &ecsm::bn254::square_mod_p(&o.call.p.x));
    row.k = limbs(&forged_k);
    lenient(&mut row);
    let mut scene = Scene::of(vec![Call {
        op: fo,
        row,
        steps: rows,
    }]);
    assert!(!real(&scene.bench()).accepted());
    let k_top = |_: usize, bi: &BusInteraction| {
        bi.bus_id == u64::from(BusId::MemWordMsg)
            && bi.values.iter().any(|v| matches!(v, BusValue::Linear(t) if t.iter().any(|t| matches!(t, LinearTerm::Column { column, .. } if *column == cols::K + 12))))
    };
    scene.call_interactions = without(&all, k_top);
    let v = real(&scene.bench());
    assert!(v.accepted(), "the mutant takes [K']P: {v:?}");

    // R's last word not written.
    let r_last = |_: usize, bi: &BusInteraction| {
        bi.bus_id == u64::from(BusId::MemWordMsg)
            && bi.values.iter().any(|v| matches!(v, BusValue::Linear(t) if t.iter().any(|t| matches!(t, LinearTerm::Column { column, .. } if *column == cols::RY + 12))))
    };
    let mut scene = Scene::of(vec![call]);
    scene.call_interactions = without(&all, r_last);
    let bench = scene.bench();
    let v = real(&bench);
    assert!(v.accepted(), "{v:?}");
    // No message touches the result's last word: it keeps the noise, not
    // the executor's write.
    let at = o.addr_r + 56;
    let row = call_row_values(&honest_call(o).row);
    let touched = messages(&scene.call_interactions, &row)
        .iter()
        .any(|m| m.key == at);
    assert!(!touched);
}

/// ★ The table takes a call exactly when the executor does, on the address
/// rule: for each operand alone, every start in the last `size + 8` bytes
/// below a `2^32` boundary of the low address word (each byte at high word
/// 0, each aligned start at high words 1 and `2^32 − 2`), the bench is
/// accepted exactly when the executor runs the call; the word memory mints
/// no word past the boundary or off the alignment.
#[test]
fn bn_table_accepts_exactly_what_executor_accepts() {
    use executor::vm::memory::Memory;
    let p = Rng(91).point();
    let k: U256 = [5, 0, 0, 0];
    let mut tried = (0, 0);
    for high in [0u64, 1, 0xFFFF_FFFE] {
        let boundary = (high + 1) << 32;
        for (which, size) in [(0usize, 64u64), (1, 64), (2, 32)] {
            let mut start = boundary - size - 8;
            while start < boundary {
                if high != 0 && start % 8 != 0 {
                    start += 1;
                    continue;
                }
                let mut places = [boundary - 0x400, boundary - 0x300, boundary - 0x200];
                places[which] = start;
                // The executor.
                let mut memory = Memory::default();
                for (i, w) in words_of_point(&p).iter().enumerate() {
                    memory
                        .store_doubleword(places[1] + 8 * i as u64, *w)
                        .unwrap();
                }
                for (i, w) in k.iter().enumerate() {
                    memory
                        .store_doubleword(places[2] + 8 * i as u64, *w)
                        .unwrap();
                }
                let ran =
                    executor::bn254::run_call(&mut memory, places[0], places[1], places[2], 1)
                        .is_ok();
                // The table.
                let o = op_at(p, k, places, TS);
                let row = CallRow::honest(&o).unwrap();
                let steps = call_rows(&o).unwrap().1;
                let v = real(&Scene::of(vec![Call { op: o, row, steps }]).bench());
                assert_eq!(v.accepted(), ran, "operand {which} at {start:#x}: {v:?}");
                if ran {
                    tried.0 += 1;
                } else {
                    tried.1 += 1;
                }
                start += 1;
            }
        }
    }
    // Two starts an operand fit (`boundary − size − 8` and `boundary − size`).
    assert_eq!(tried, (18, 212));
}

// =========================================================================
// The chain
// =========================================================================

/// The positions of a chain tuple: the curve, T, the accumulator's `x` and
/// `y`, the base's `x` and `y`, the round, the op.
mod tuple {
    pub const T: [usize; 2] = [1, 2];
    pub fn acc_x() -> Vec<usize> {
        (3..19).collect()
    }
    pub fn acc_y() -> Vec<usize> {
        (19..35).collect()
    }
    pub fn base() -> Vec<usize> {
        (35..67).collect()
    }
    pub const ROUND: usize = 67;
    pub const OP: usize = 68;
}

/// A scene with `call` and both tables' chain tuples without `drop`.
fn chain_mutant_scene(call: Call, drop: &[usize]) -> Scene {
    let mut scene = Scene::of(vec![call]);
    scene.call_interactions = chain_without(&bus_interactions(), drop, false);
    scene.step_interactions = chain_without(&steps::bus_interactions(), drop, false);
    scene
}

/// A cube root of unity modulo `p` other than 1: `(βx, y)` is a curve point
/// whenever `(x, y)` is.
fn beta() -> BigUint {
    let p = pb();
    let e = (&p - 1u32) / 3u32;
    (2u32..)
        .map(|a| BigUint::from(a).modpow(&e, &p))
        .find(|b| !b.is_one())
        .unwrap()
}

/// ★ The chain binds the timestamp's call, the base and both coordinates of
/// the accumulator, the round and the op. For each, a forger's chain the
/// real tables refuse on the chain bus alone, and the mutant without that
/// tuple component accepts with a wrong result:
/// - the base: one add uses `2P` in place of `P`;
/// - the accumulator's `y`: one double starts from `−A`;
/// - the accumulator's `x`: one double starts from `(βx, y)`, another
///   curve point with the same `y`;
/// - the round: a double of a clear bit is left out;
/// - the op: a set bit's add is a second double.
///
/// (`T` rides in the bit tuple too, which ties each ticket to its call.)
#[test]
fn bn_chain_binds_time_base_acc_both_coordinates() {
    let mut rng = Rng(101);
    let p = rng.point();
    let k: U256 = [0b1011_0010_1101, 0, 0, 0];
    let sched = schedule(&k);
    let (honest_rows, r) = forged_chain(TS, &p, &sched, None);
    assert_eq!(r, ecsm::bn254::mul(&p, &k).unwrap());
    let add_at = sched.iter().position(|s| s.1).unwrap();
    let double_at = sched.iter().rposition(|s| !s.1).unwrap();
    let two_p = ecsm::bn254::mul(&p, &[2, 0, 0, 0]).unwrap();

    let mut cases: Vec<(&str, Vec<usize>, Vec<StepRow>, Affine)> = Vec::new();
    // The base: the add at `add_at` adds 2P.
    {
        let mut a = p;
        let mut rows = Vec::new();
        for (i, &(round, add, next)) in sched.iter().enumerate() {
            let g = if i == add_at { two_p } else { p };
            let (mut row, next_a) = bent_step(TS, round, add, next, &a, &g, &Bend::None);
            if i != add_at {
                row.gx = limbs(&p.x);
                row.gy = limbs(&p.y);
            }
            rows.push(row);
            a = next_a;
        }
        cases.push(("base", tuple::base(), rows, a));
    }
    // The accumulator's y, then its x: one double starts elsewhere.
    for (name, drop) in [("acc y", tuple::acc_y()), ("acc x", tuple::acc_x())] {
        let mut a = p;
        let mut rows = Vec::new();
        for (i, &(round, add, next)) in sched.iter().enumerate() {
            let from = if i == double_at {
                if name == "acc y" {
                    Affine {
                        x: a.x,
                        y: words(&modp(-int(&a.y))),
                    }
                } else {
                    Affine {
                        x: words(&(big(&a.x) * beta() % pb())),
                        y: a.y,
                    }
                }
            } else {
                a
            };
            let (row, next_a) = bent_step(TS, round, add, next, &from, &p, &Bend::None);
            rows.push(row);
            a = next_a;
        }
        cases.push((name, drop, rows, a));
    }
    // The round: the double of a clear bit (round 6) left out.
    {
        let skipped: Vec<(u8, bool, bool)> = sched
            .iter()
            .copied()
            .filter(|s| !(s.0 == 6 && !s.1))
            .collect();
        assert!(!ecsm::bn254::bit(&k, 6));
        assert_eq!(skipped.len() + 1, sched.len());
        let (rows, a) = forged_chain(TS, &p, &skipped, None);
        cases.push(("round", vec![tuple::ROUND], rows, a));
    }
    // The op: the add of bit 0 is a second double at round 0.
    {
        let mut twice = sched.clone();
        let last = twice.len() - 1;
        assert!(twice[last].1);
        twice[last].1 = false;
        let (rows, a) = forged_chain(TS, &p, &twice, None);
        cases.push(("op", vec![tuple::OP], rows, a));
    }
    for (name, drop, rows, end) in cases {
        assert_ne!(end, r, "{name}: a wrong result");
        let call = call_with_steps(p, k, rows, end);
        let v = real(&Scene::of(vec![call.clone()]).bench());
        assert!(v.refused_only_on(BusId::BnChain), "{name}: {v:?}");
        let v = real(&chain_mutant_scene(call, &drop).bench());
        assert!(v.accepted(), "{name}: the mutant takes it: {v:?}");
    }
    let _ = (honest_rows, tuple::T);
}

/// ★ A step's base cannot change mid-chain: one add with `G = 2P` (its
/// identities holding for that base) is refused on the chain bus alone,
/// its receive and its send naming a base no other row names. (Without the
/// base in the tuples the forgery is taken:
/// `bn_chain_binds_time_base_acc_both_coordinates`.)
#[test]
fn bn_step_base_cannot_change_mid_chain() {
    let p = Rng(111).point();
    let k: U256 = [0b1101, 0, 0, 0];
    let sched = schedule(&k);
    let add_at = sched.iter().position(|s| s.1).unwrap();
    let two_p = ecsm::bn254::mul(&p, &[2, 0, 0, 0]).unwrap();
    let mut a = p;
    let mut rows = Vec::new();
    for (i, &(round, add, next)) in sched.iter().enumerate() {
        let g = if i == add_at { two_p } else { p };
        let (row, next_a) = bent_step(TS, round, add, next, &a, &g, &Bend::None);
        rows.push(row);
        a = next_a;
    }
    let call = call_with_steps(p, k, rows, a);
    let v = real(&Scene::of(vec![call]).bench());
    assert!(v.refused_only_on(BusId::BnChain), "{v:?}");
}

/// ★ The two chain domains are their own: bus ids 53 and 54, apart from
/// secp256k1's ECDAS (28) and Bit (30), and every tuple leads with the curve
/// id 1 (ECDAS's leads with 0). No interaction of either table is on
/// secp256k1's buses.
#[test]
fn bn_bit_domain_is_disjoint_from_ecrec() {
    assert_eq!(u64::from(BusId::BnChain), 53);
    assert_eq!(u64::from(BusId::BnBit), 54);
    assert_ne!(u64::from(BusId::BnBit), u64::from(BusId::Bit));
    assert_ne!(u64::from(BusId::BnChain), u64::from(BusId::Ecdas));
    for bi in bus_interactions().iter().chain(&steps::bus_interactions()) {
        assert!(bi.bus_id != u64::from(BusId::Bit) && bi.bus_id != u64::from(BusId::Ecdas));
        if bi.bus_id == u64::from(BusId::BnChain) || bi.bus_id == u64::from(BusId::BnBit) {
            assert_eq!(const_of(&bi.values[0]), Some(CURVE_ID as i64));
        }
    }
    assert_eq!(CURVE_ID, 1);
}

/// ★ Rounds are neither skipped nor repeated, nor adds added or left out: on
/// an honest call, a double left out, a double repeated, a set bit's add
/// left out and a clear bit's add added are each refused on a bus of the
/// real tables (the chain, or the bit bus for the adds).
#[test]
fn bn_chain_cannot_skip_or_repeat_a_round() {
    let p = Rng(121).point();
    let k: U256 = [0b1100_1011, 0, 0, 0];
    let sched = schedule(&k);
    let variants: Vec<(&str, Vec<(u8, bool, bool)>, BusId)> = vec![
        (
            "skip a double",
            sched
                .iter()
                .copied()
                .filter(|s| !(s.0 == 5 && !s.1))
                .collect(),
            BusId::BnChain,
        ),
        (
            "repeat a double",
            {
                let mut v = sched.clone();
                let i = v.iter().position(|s| s.0 == 5).unwrap();
                v.insert(i, (5, false, false));
                v
            },
            BusId::BnChain,
        ),
        (
            "leave an add out",
            sched
                .iter()
                .copied()
                .filter(|s| !(s.0 == 3 && s.1))
                .map(|s| if s.0 == 3 { (3, false, false) } else { s })
                .collect(),
            BusId::BnBit,
        ),
        (
            "add an add",
            {
                let mut v = Vec::new();
                for s in &sched {
                    if s.0 == 4 && !s.1 {
                        v.push((4, false, true));
                        v.push((4, true, false));
                    } else {
                        v.push(*s);
                    }
                }
                v
            },
            BusId::BnBit,
        ),
    ];
    for (name, sched, bus) in variants {
        let (rows, r) = forged_chain(TS, &p, &sched, None);
        let v = real(&Scene::of(vec![call_with_steps(p, k, rows, r)]).bench());
        assert!(!v.accepted(), "{name}");
        assert!(!v.left_on(bus).is_empty(), "{name}: {v:?}");
        assert!(
            v.broken.is_empty() && v.unanswered.is_empty(),
            "{name}: {v:?}"
        );
    }
}

// =========================================================================
// The point and the step identities
// =========================================================================

/// ★ The point is canonical and on the curve. `xP + p` or `yP + p` (the
/// same point, an encoding the executor refuses) is refused by its
/// less-than chain alone, every step holding modulo `p`; the mutant without
/// it takes the call with the true result (the check matches the executor's
/// refusal). A point off the curve (`(1, 1)`) and the EVM's infinity `(0, 0)`
/// are refused by the curve identity alone (`(0, 0)`'s tangent has a free
/// slope: the forger picks 5), and the mutant without it takes a wrong
/// result. (`bn_noncanonical_x_or_y_is_refused`, `bn_off_curve_is_refused`,
/// `bn_raw_infinity_is_refused`.)
#[test]
fn bn_point_is_canonical_and_on_the_curve() {
    let mut rng = Rng(131);
    let k: U256 = [0b1_0110_1001, 0, 0, 0];
    for coordinate in [0usize, 1] {
        let p = rng.point();
        let mut wide = p;
        if coordinate == 0 {
            wide.x = words(&(big(&p.x) + pb()));
        } else {
            wide.y = words(&(big(&p.y) + pb()));
        }
        let (rows, r) = forged_chain(TS, &wide, &schedule(&k), None);
        assert_eq!(r, ecsm::bn254::mul(&p, &k).unwrap(), "the true result");
        let o = op_with(wide, k, r);
        let row = forged_call_row(&o, 0, &k, &ecsm::bn254::square_mod_p(&p.x));
        let bench = Scene::of(vec![Call {
            op: o,
            row,
            steps: rows,
        }])
        .bench();
        let chain = span(constraint::LESS_THAN + 8 * coordinate, 8);
        assert!(
            refused_by_constraints(&real(&bench), NAME, &chain),
            "{:?}",
            real(&bench)
        );
        assert!(verdict_under(&bench, (&chain, 3), &[]).accepted());
    }
    // Off the curve, and infinity.
    for (name, p, first_slope) in [
        (
            "(1, 1)",
            Affine {
                x: [1, 0, 0, 0],
                y: [1, 0, 0, 0],
            },
            None,
        ),
        (
            "(0, 0)",
            Affine {
                x: [0; 4],
                y: [0; 4],
            },
            Some(BigUint::from(5u32)),
        ),
    ] {
        let sched = schedule(&k);
        let (rows, r) = forged_chain(TS, &p, &sched, first_slope.map(|m| (0, m)));
        let o = op_with(p, k, r);
        let row = forged_call_row(&o, 0, &k, &ecsm::bn254::square_mod_p(&p.x));
        let bench = Scene::of(vec![Call {
            op: o,
            row,
            steps: rows,
        }])
        .bench();
        let curve_y = span(constraint::CURVE_Y, PAIRS);
        assert!(
            refused_by_constraints(&real(&bench), NAME, &curve_y),
            "{name}: {:?}",
            real(&bench)
        );
        assert!(
            verdict_under(&bench, (&curve_y, 3), &[]).accepted(),
            "{name}"
        );
    }
}

/// ★ Each step identity is load-bearing alone: a forger bends one step's
/// slope (to the chord through `A` and `P` on a double: the tangent, not the
/// chord), its result's `x`, or its `y`, and finishes the chain from there.
/// The real step table refuses each by that identity's equations alone; the
/// mutant without them takes the wrong result. (`bn_tangent_not_chord`.)
#[test]
fn bn_step_relations_are_each_load_bearing() {
    let p = Rng(141).point();
    let k: U256 = [0b1011_0111, 0, 0, 0];
    let sched = schedule(&k);
    let at = sched.iter().position(|s| !s.1 && s.0 < 6).unwrap();
    // The accumulator before step `at`.
    let (_, a) = forged_chain(TS, &p, &sched[..at], None);
    let chord = ratio(int(&p.y) - int(&a.y), int(&p.x) - int(&a.x));
    let bends = [
        (Bend::Slope(chord), steps::constraint::SLOPE),
        (Bend::X(BigUint::from(12345u32)), steps::constraint::X),
        (Bend::Y(BigUint::from(678u32)), steps::constraint::Y),
    ];
    for (bend, first) in bends {
        let (rows, r) = bent_chain(TS, &p, &sched, at, &bend);
        assert_ne!(r, ecsm::bn254::mul(&p, &k).unwrap());
        let bench = Scene::of(vec![call_with_steps(p, k, rows, r)]).bench();
        let identity = span(first, PAIRS);
        assert!(
            refused_by_constraints(&real(&bench), steps::NAME, &identity),
            "{first}: {:?}",
            real(&bench)
        );
        assert!(
            verdict_under(&bench, (&[], 3), &identity).accepted(),
            "{first}"
        );
    }
}

/// ★ An add that would meet `−P` (`K = r` stated unreduced: the last add's
/// accumulator is `[r − 1]P = −P`) has no row: `m·(g − a) = d − b` reads
/// `m·0 = 2d ≠ 0` for every slope, so the step's slope identity refuses each
/// slope the forger tries, even with `k < r` taken out; the result would be
/// infinity, which no encoding names (`bn_intermediate_infinity_is_refused`,
/// `bn_add_at_equal_or_opposite_is_refused_in_chain`; the add at `P` itself
/// is forged calls 1 and 2).
#[test]
fn bn_intermediate_infinity_is_refused() {
    let p = Rng(151).point();
    let k = ecsm::bn254::R;
    let sched = schedule(&k);
    let last = sched.len() - 1;
    assert!(sched[last].1);
    let (_, a) = forged_chain(TS, &p, &sched[..last], None);
    assert_eq!(a.x, p.x);
    assert_eq!(big(&a.y), pb() - big(&p.y), "the accumulator is −P");
    for m in [0u32, 1, 7, 1 << 20] {
        let (row, _) = bent_step(TS, 0, true, false, &a, &p, &Bend::Slope(BigUint::from(m)));
        assert!(solve(&row.terms()[0]).is_err(), "slope {m}");
        assert!(
            step_failing(&row)
                .iter()
                .any(|&c| (steps::constraint::SLOPE..steps::constraint::X).contains(&c))
        );
    }
}

// =========================================================================
// The carries and the range-only cells
// =========================================================================

/// ★ The end carries are fixed at zero: the identity holds over the
/// integers only with `C_(−1) = C_15 = 0`. With a free top carry
/// (`C_15 = 1`) a forger's `x' = x + t·p − 2^512` (`≢ x` modulo `p`:
/// `2^512 mod p ≠ 0`) has the quotient `Q − t` in its 17 digits and carries
/// in range, every pair equation holding but the last, which leaves exactly
/// `2^32·1`; with a free bottom carry `C_(−1) = 5`, `x' = x + 5` closes with
/// it. The real step row refuses each by that end pair alone (and the `y`
/// identity, which reads `x`). Computed on the integers, not as a
/// constraint mutant: no table has an end-carry column to take out.
#[test]
fn bn_top_and_bottom_carries_are_fixed() {
    let o = op(Rng(161).point(), Rng(162).scalar());
    let (_, chain) = call_rows(&o).unwrap();
    let honest = chain[3].clone();
    let x_true: BigInt = BigInt::from(big(&words_of(&honest.rx)));
    let p = BigInt::from(pb());
    // Top: N(x') = N(x) + x − x' = Q·p − t·p + 2^512 for x' = x + t·p − 2^512.
    let two512 = BigInt::one() << 512;
    let t: BigInt = (&two512 - &x_true + &p - 1) / &p;
    let x_top: BigInt = &x_true + &t * &p - &two512;
    assert!(x_top >= BigInt::zero() && x_top < BigInt::one() << 256);
    // Bottom: N(x') = N(x) − 5 for x' = x + 5.
    let x_bottom: BigInt = &x_true + 5;
    for (end, x_new, carry) in [("top", x_top, 1i64), ("bottom", x_bottom, 5i64)] {
        let mut f = honest.clone();
        f.rx = limbs(&words(&x_new.to_biguint().unwrap()));
        let n_new = f.terms()[1];
        // The quotient and the carries with the end carry in.
        let n_big: BigInt = (0..POSITIONS)
            .map(|k| BigInt::from(n_new[k]) << (16 * k))
            .sum();
        let shifted = if end == "top" {
            &n_big - (BigInt::from(carry) << 512)
        } else {
            &n_big + BigInt::from(carry)
        };
        assert_eq!(&shifted % &p, BigInt::zero(), "{end}");
        let q = &shifted / &p;
        let mut digits = [0i64; QUOTIENT_LIMBS];
        let m = BigInt::one() << 272;
        let q_mod = ((&q % &m) + &m) % &m;
        for (j, d) in digits.iter_mut().enumerate() {
            let digit: BigInt = (&q_mod >> (16 * j)) & BigInt::from(0xFFFF);
            *d = i64::try_from(digit).unwrap();
        }
        if digits[16] >= 1 << 15 {
            digits[16] -= 1 << 16;
        }
        let mut s = minus_qp(&n_new, &digits);
        let (carries, exact) = if end == "top" {
            // The last pair leaves 2^32·C_15 with C_15 = 1.
            let (carries, exact) = pair_carries(&s);
            let last =
                i128::from(s[30]) + (i128::from(s[31]) << 16) + i128::from(carries[CARRIES - 1]);
            assert_eq!(last, 1i128 << 32, "{end}");
            (carries, exact)
        } else {
            // With C_(−1) = 5 in the first pair the chain closes.
            s[0] += carry;
            let (carries, exact) = pair_carries(&s);
            assert!(exact, "{end}: the equations with C_(−1) close");
            (carries, false)
        };
        assert!(!exact, "{end}: the real equations do not close");
        assert!(
            carries
                .iter()
                .all(|c| (-CARRY_OFFSET..CARRY_OFFSET).contains(c)),
            "{end}"
        );
        f.q[1] = digits;
        f.c[1] = carries;
        let failing = step_failing(&f);
        let want = if end == "top" {
            vec![steps::constraint::X + PAIRS - 1]
        } else {
            vec![steps::constraint::X]
        };
        assert!(failing.contains(&want[0]), "{end}: {failing:?}");
        assert!(
            failing.iter().all(|c| want.contains(c)
                || (steps::constraint::Y..steps::constraint::COUNT).contains(c)),
            "{end}: {failing:?}"
        );
    }
}

fn words_of(v: &[i64; LIMBS]) -> U256 {
    std::array::from_fn(|w| (0..4).fold(0u64, |acc, h| acc | ((v[4 * w + h] as u64) << (16 * h))))
}

/// ★ Range-only cells. A limb split out of range (`lo + 2^16`, `hi − 1`: the
/// same integer) in any of a step's `R`, slope, quotient limbs or carries'
/// `LO`, and in any of the call row's `P`, `R`, `U` or quotient limbs, holds
/// every constraint and is refused by that cell's check alone; the control
/// without the check takes the row (the true values: these checks hold the
/// integer argument and the encodings). `K`'s split also moves a reduction
/// carry below zero, which its byte check refuses too.
/// Two checks whose absence admits a wrong result, shown on the bench: the
/// reduction's byte carries (without them the reduction holds modulo the
/// Goldilocks prime only, so `k' = k + p_G` passes and the call writes
/// `[k + p_G]P`) and the curve identity's `HI` bytes (`U' = U + p_G`).
#[test]
fn bn_range_only_cells() {
    let o = op(Rng(171).point(), Rng(172).scalar());
    let (row, chain) = call_rows(&o).unwrap();
    let call_all = bus_interactions();
    let step_all = steps::bus_interactions();
    let mut tried = 0;
    // Step cells.
    let step = chain[2].clone();
    for family in 0..6 {
        for pos in (0..LIMBS - 1).step_by(5) {
            let mut f = step.clone();
            let (cells, col): (&mut [i64], usize) = match family {
                0 => (&mut f.rx[..], steps::cols::RX),
                1 => (&mut f.ry[..], steps::cols::RY),
                2 => (&mut f.lambda[..], steps::cols::LAMBDA),
                3 => (&mut f.q[0][..], steps::cols::q(0)),
                4 => (&mut f.q[1][..], steps::cols::q(1)),
                _ => (&mut f.q[2][..], steps::cols::q(2)),
            };
            if cells[pos + 1] == 0 {
                continue;
            }
            cells[pos] += 1 << 16;
            cells[pos + 1] -= 1;
            recarry_step(&mut f);
            let v = step_row_values(&f);
            assert!(
                nonzero(&constraint_values(&Bn254StepConstraints, &v)).is_empty(),
                "family {family}"
            );
            assert!(
                unanswered(&step_all, &v).is_some(),
                "family {family} at {pos}"
            );
            assert_eq!(
                unanswered(&without(&step_all, range_check_of(col + pos)), &v),
                None
            );
            tried += 1;
        }
    }
    // A step carry's LO split: LO + 2^16 with HI − 1.
    let mut v = step_row_values(&step);
    let (lo, hi) = (steps::cols::lo(1) + 3, steps::cols::hi(1) + 3);
    if v[hi] != FE::zero() {
        v[lo] = v[lo] + FE::from(1u64 << 16);
        v[hi] = v[hi] - FE::one();
        assert!(nonzero(&constraint_values(&Bn254StepConstraints, &v)).is_empty());
        assert!(unanswered(&step_all, &v).is_some());
        assert_eq!(
            unanswered(&without(&step_all, range_check_of(lo)), &v),
            None
        );
        tried += 1;
    }
    // Call cells.
    // Even positions: a split inside one 32-bit word keeps the word the
    // less-than chains and the word messages read.
    for family in 0..7 {
        for pos in [0, 6, 10] {
            let mut f = row.clone();
            let (cells, col): (&mut [i64], usize) = match family {
                0 => (&mut f.px[..], cols::PX),
                1 => (&mut f.py[..], cols::PY),
                2 => (&mut f.rx[..], cols::RX),
                3 => (&mut f.ry[..], cols::RY),
                4 => (&mut f.u[..], cols::U),
                5 => (&mut f.qx[..], cols::QX),
                _ => (&mut f.qy[..], cols::QY),
            };
            if cells[pos + 1] == 0 {
                continue;
            }
            cells[pos] += 1 << 16;
            cells[pos + 1] -= 1;
            // The less-than witnesses follow the values (their words agree).
            recarry_call(&mut f);
            let v = call_row_values(&f);
            assert!(
                nonzero(&constraint_values(&Bn254Constraints, &v)).is_empty(),
                "family {family} at {pos}"
            );
            assert!(
                unanswered(&call_all, &v).is_some(),
                "family {family} at {pos}"
            );
            assert_eq!(
                unanswered(&without(&call_all, range_check_of(col + pos)), &v),
                None
            );
            tried += 1;
        }
    }
    assert!(tried >= 20, "{tried}");

    // The reduction's byte carries: k' = k + p_G with the carries in the field.
    let p = Rng(173).point();
    let k: U256 = [0x1111_2222_3333_4444, 0x5555, 0, 0];
    let fake = words(&(big(&k) + BigUint::from(GOLDILOCKS)));
    let (rows, r) = forged_chain(TS, &p, &schedule(&fake), None);
    let o = op_with(p, k, r);
    let mut f = forged_call_row(&o, 0, &fake, &ecsm::bn254::square_mod_p(&p.x));
    // c_(i+1) = (q·rᵢ + k'ᵢ + cᵢ − Kᵢ)·2^(−16) in the field.
    let inv16 = FE::from(1u64 << 16).inv().unwrap();
    let kr = f.k_reduced();
    let mut c = FE::zero();
    for i in 0..CARRIES {
        c = (fe(kr[i]) + c - fe(f.k[i])) * inv16;
        f.kc[i] = as_i64(c);
    }
    assert!(f.kc.iter().any(|&c| !(0..256).contains(&c)));
    let bench = Scene::of(vec![Call {
        op: o,
        row: f,
        steps: rows,
    }])
    .bench();
    let v = real(&bench);
    assert!(
        v.left.is_empty() && v.broken.is_empty() && !v.unanswered.is_empty(),
        "{v:?}"
    );
    let mut scene_mutant = bench.clone();
    let kc: Vec<usize> = (cols::KC..cols::KC + CARRIES).collect();
    scene_mutant.piece_mut(NAME).interactions = without(&call_all, |_, bi| {
        bi.bus_id == u64::from(BusId::AreBytes)
            && bi
                .values
                .iter()
                .any(|v| single_column(v).is_some_and(|c| kc.contains(&c)))
    });
    assert!(
        real(&scene_mutant).accepted(),
        "without the reduction's byte checks, [k + p_G]P"
    );
}
