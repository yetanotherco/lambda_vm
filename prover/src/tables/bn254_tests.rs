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
    self as steps, Bn254StepConstraints, Bn254StepMutant, Bn254StepOpMixMutant, StepRow, call_rows,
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
            constants: with_b(curve_b),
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
    static CALL_MUTANT: RefCell<(Vec<usize>, CallConstants)> =
        const { RefCell::new((Vec::new(), CallConstants::REAL)) };
    /// The step table's mutant on this thread.
    static STEP_MUTANT: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
    /// Whether the step table's mutant on this thread takes the op mix out
    /// of its `x` identity ([`Bn254StepOpMixMutant`]).
    static STEP_OP_MIX: RefCell<bool> = const { RefCell::new(false) };
}

fn call_eval(row: &[FE]) -> Vec<FE> {
    CALL_MUTANT.with(|m| {
        let m = m.borrow();
        constraint_values(
            &Bn254Mutant {
                skip: m.0.clone(),
                constants: m.1,
            },
            row,
        )
    })
}

fn step_eval(row: &[FE]) -> Vec<FE> {
    if STEP_OP_MIX.with(|m| *m.borrow()) {
        return constraint_values(&Bn254StepOpMixMutant, row);
    }
    STEP_MUTANT.with(|m| constraint_values(&Bn254StepMutant(m.borrow().clone()), row))
}

/// The verdict on `bench` under the mutants `call` (constraints taken out
/// and the curve constant) and `step`.
fn verdict_under(bench: &Bench, call: (&[usize], u64), step: &[usize]) -> Verdict {
    verdict_with(bench, call.0, with_b(call.1), step)
}

/// The real constants with the curve's `b` as given (the table's own
/// constants, as they stand, for bn254's `b`).
fn with_b(curve_b: u64) -> CallConstants {
    if curve_b == ecsm::bn254::CURVE_B {
        return CallConstants::REAL;
    }
    CallConstants {
        curve_b,
        ..CallConstants::REAL
    }
}

/// The verdict on `bench` under the call table's mutant (constraints taken
/// out, its constants) and the step table's.
fn verdict_with(
    bench: &Bench,
    skip: &[usize],
    constants: CallConstants,
    step: &[usize],
) -> Verdict {
    CALL_MUTANT.with(|m| *m.borrow_mut() = (skip.to_vec(), constants));
    STEP_MUTANT.with(|m| *m.borrow_mut() = step.to_vec());
    let v = verdict(bench);
    CALL_MUTANT.with(|m| *m.borrow_mut() = (Vec::new(), CallConstants::REAL));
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
    /// Where the step rows are cut into two step tables (a shard's cut).
    step_cut: Option<usize>,
    /// The timestamps the CPU makes the call at, if not each call's own.
    cpu_calls: Option<Vec<u64>>,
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
            step_cut: None,
            cpu_calls: None,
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
        let parts: Vec<&[StepRow]> = match self.step_cut {
            Some(c) => vec![&step_rows[..c], &step_rows[c..]],
            None => vec![&step_rows[..]],
        };
        let steppers: Vec<Table> = parts
            .into_iter()
            .map(|part| {
                steps::generate_step_rows(
                    part,
                    part.len().next_power_of_two().max(4),
                    TraceForm::Wide,
                )
            })
            .collect();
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
        for (i, stepper) in steppers.into_iter().enumerate() {
            pieces.push(Piece {
                name: if i == 0 {
                    steps::NAME.into()
                } else {
                    format!("{}_{i}", steps::NAME)
                },
                interactions: self.step_interactions.clone(),
                trace: stepper,
                preprocessed: Vec::new(),
                constraints: Some(step_eval),
            });
        }
        // The CPU's calls, and the register file's values, the verifier's.
        let ecalls: Vec<u64> = self
            .cpu_calls
            .clone()
            .unwrap_or_else(|| self.calls.iter().map(|c| c.op.timestamp).collect());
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

    /// The word each key the calls touch holds after them, as the bench's
    /// memory replays the call rows' messages in timestamp order.
    fn final_words(&self) -> HashMap<u64, u64> {
        let rows: Vec<CallRow> = self.calls.iter().map(|c| c.row.clone()).collect();
        let chip = generate_call_rows(
            &rows,
            rows.len().next_power_of_two().max(4),
            TraceForm::Wide,
        );
        let mut msgs = Vec::new();
        for r in 0..rows.len() {
            let row: Vec<FE> = (0..cols::NUM_COLUMNS)
                .map(|c| *chip.get_main(r, c))
                .collect();
            msgs.extend(messages(&self.call_interactions, &row));
        }
        msgs.sort_by_key(|m| m.ts);
        msgs.into_iter().map(|m| (m.key, m.new)).collect()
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
///
/// "Every limb a halfword" covers a step's `A` and `G`, which its row does
/// not check: they are halfwords because the chain carries only values a
/// sender checked (the call row's `P`, a step's `R`), and that holds because
/// every sender is a row at `MU = 1` (the step row's `MU` bit rule,
/// `bn_step_mu_is_a_bit`).
#[test]
fn bn_carry_and_quotient_bounds_are_computed() {
    let conv = |coef: i128, k: usize| scaled(coef, products_at(k) * TOP * TOP);
    let lin = |coef: i128, k: usize| if k < LIMBS { scaled(coef, TOP) } else { (0, 0) };
    // Each identity's terms before the quotient, for op = 0 and op = 1.
    type Terms = Box<dyn Fn(usize) -> (i128, i128)>;
    let identities: Vec<(&str, Terms)> = vec![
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
                    constants: CallConstants::REAL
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
        assert_eq!(
            steps::bitwise_ops(&o).unwrap().len(),
            steps.len() * (144 + 23)
        );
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
    let op = 2;
    let x = modp(&mi * &mi - BigInt::from(2 - op) * &ax - BigInt::from(op) * &gx);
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
        let skipped: Vec<(u8, bool, bool)> =
            sched.iter().copied().filter(|s| s.0 != 6 || s.1).collect();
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
fn bn_chain_cannot_skip_or_repeat_a_round() {
    let p = Rng(121).point();
    let k: U256 = [0b1100_1011, 0, 0, 0];
    let sched = schedule(&k);
    type Variant<'a> = (&'a str, Vec<(u8, bool, bool)>, BusId);
    let variants: Vec<Variant> = vec![
        (
            "skip a double",
            sched.iter().copied().filter(|s| s.0 != 5 || s.1).collect(),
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
        v[lo] += FE::from(1u64 << 16);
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

// =========================================================================
// Field witnesses a forger makes
// =========================================================================

fn two16() -> FE {
    FE::from(1u64 << 16)
}

/// `p` as a field element.
fn p_field() -> FE {
    (0..LIMBS)
        .rev()
        .fold(FE::zero(), |acc, i| acc * two16() + FE::from(P_LIMBS[i]))
}

/// An identity's terms `Σ n_k·2^(16k)` as a field element.
fn field_value(n: &[i64; POSITIONS]) -> FE {
    (0..POSITIONS)
        .rev()
        .fold(FE::zero(), |acc, k| acc * two16() + fe(n[k]))
}

/// The cells of one identity's witness as field elements: the quotient's
/// digits as the constraints read them (the top one signed), the carries'
/// `LO` and `HI`.
#[derive(Clone, Debug)]
struct Cells {
    q: [FE; QUOTIENT_LIMBS],
    lo: [FE; CARRIES],
    hi: [FE; CARRIES],
}

/// Where a forger puts the junk of a witness for terms that are not a
/// multiple of `p` over the integers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Junk {
    /// `Q·p ≡ N` modulo the Goldilocks prime, `Q` in four digits; the carries
    /// the pair equations then make, each `LO` in range, its `HI` the rest.
    Hi,
    /// The same carries, each `HI` at 128 and its `LO` the rest.
    Lo,
    /// Every carry zero; the 17 digits solved in the field.
    Quotient,
}

/// The carries the pair equations of `n − q·p` make in the field, the last
/// pair asserted closed.
fn field_carries(n: &[i64; POSITIONS], q: &[i64; QUOTIENT_LIMBS]) -> [FE; CARRIES] {
    let inv32 = FE::from(1u64 << 32).inv().unwrap();
    let s = minus_qp(n, q);
    let mut c = FE::zero();
    let mut out = [FE::zero(); CARRIES];
    for i in 0..PAIRS {
        let t = fe(s[2 * i]) + fe(s[2 * i + 1]) * two16() + c;
        if i == PAIRS - 1 {
            assert_eq!(t, FE::zero(), "the last pair closes");
        } else {
            c = t * inv32;
            out[i] = c;
        }
    }
    out
}

/// A carry's cells with its `LO` in range: `C + 2^23 = LO + 2^16·HI` on the
/// canonical integer.
fn split_hi(c: FE) -> (FE, FE) {
    let v = (c + FE::from(CARRY_OFFSET as u64)).canonical_u64();
    (FE::from(v & 0xFFFF), FE::from(v >> 16))
}

/// A forger's witness of `N = Q·p` for terms `n` that need not hold over
/// the integers: every pair equation holds in the field, the junk in the
/// cells `junk` names.
fn junk_cells(n: &[i64; POSITIONS], junk: Junk) -> Cells {
    match junk {
        Junk::Hi | Junk::Lo => {
            let q_int = (field_value(n) * p_field().inv().unwrap()).canonical_u64();
            let mut q = [0i64; QUOTIENT_LIMBS];
            for (j, d) in q.iter_mut().enumerate().take(4) {
                *d = ((q_int >> (16 * j)) & 0xFFFF) as i64;
            }
            let carries = field_carries(n, &q);
            let mut lo = [FE::zero(); CARRIES];
            let mut hi = [FE::zero(); CARRIES];
            for i in 0..CARRIES {
                (lo[i], hi[i]) = if junk == Junk::Hi {
                    split_hi(carries[i])
                } else {
                    (carries[i], FE::from(128u64))
                };
            }
            Cells {
                q: q.map(fe),
                lo,
                hi,
            }
        }
        Junk::Quotient => {
            // Σ_j Q_j·(p_(2i−j) + 2^16·p_(2i+1−j)) = n_(2i) + 2^16·n_(2i+1).
            let p_at = |k: i64| {
                if (0..LIMBS as i64).contains(&k) {
                    FE::from(P_LIMBS[k as usize])
                } else {
                    FE::zero()
                }
            };
            let rows: Vec<Vec<FE>> = (0..PAIRS)
                .map(|i| {
                    let mut r: Vec<FE> = (0..QUOTIENT_LIMBS)
                        .map(|j| {
                            let k = 2 * i as i64 - j as i64;
                            p_at(k) + two16() * p_at(k + 1)
                        })
                        .collect();
                    r.push(fe(n[2 * i]) + two16() * fe(n[2 * i + 1]));
                    r
                })
                .collect();
            let q = solve_linear(rows, QUOTIENT_LIMBS);
            Cells {
                q: q.try_into().unwrap(),
                lo: [FE::zero(); CARRIES],
                hi: [FE::from(128u64); CARRIES],
            }
        }
    }
}

/// A solution of the linear system `rows` (each its coefficients, then its
/// right side) over the field, the free unknowns at zero.
fn solve_linear(mut rows: Vec<Vec<FE>>, unknowns: usize) -> Vec<FE> {
    let mut pivots = Vec::new();
    let mut r = 0;
    for c in 0..unknowns {
        let Some(p) = (r..rows.len()).find(|&i| rows[i][c] != FE::zero()) else {
            continue;
        };
        rows.swap(r, p);
        let inv = rows[r][c].inv().unwrap();
        for x in rows[r].iter_mut() {
            *x *= inv;
        }
        for i in 0..rows.len() {
            if i != r && rows[i][c] != FE::zero() {
                let f = rows[i][c];
                for j in 0..=unknowns {
                    let v = rows[r][j];
                    rows[i][j] = rows[i][j] - f * v;
                }
            }
        }
        pivots.push(c);
        r += 1;
    }
    for row in &rows[r..] {
        assert_eq!(row[unknowns], FE::zero(), "the system has a solution");
    }
    let mut x = vec![FE::zero(); unknowns];
    for (i, &c) in pivots.iter().enumerate() {
        x[c] = rows[i][unknowns];
    }
    x
}

/// An identity's witness columns: its quotient's, its carries' `LO`, `HI`.
type IdentityCols = (usize, usize, usize);

fn step_identity(r: usize) -> IdentityCols {
    (steps::cols::q(r), steps::cols::lo(r), steps::cols::hi(r))
}

const CALL_X: IdentityCols = (cols::QX, cols::CX_LO, cols::CX_HI);
const CALL_Y: IdentityCols = (cols::QY, cols::CY_LO, cols::CY_HI);

/// The columns of `junk`'s cells in an identity.
fn junk_columns((q, lo, hi): IdentityCols, junk: Junk) -> Vec<usize> {
    match junk {
        Junk::Hi => (hi..hi + CARRIES).collect(),
        Junk::Lo => (lo..lo + CARRIES).collect(),
        Junk::Quotient => (q..q + QUOTIENT_LIMBS).collect(),
    }
}

/// `cells` written into a row of `MU = 1` (the quotient's top stored with
/// `2^15` added), as `set(column, value)`.
fn place(set: &mut dyn FnMut(usize, FE), (q, lo, hi): IdentityCols, cells: &Cells) {
    for j in 0..QUOTIENT_LIMBS {
        let offset = if j == QUOTIENT_LIMBS - 1 {
            FE::from(QUOTIENT_TOP_OFFSET as u64)
        } else {
            FE::zero()
        };
        set(q + j, cells.q[j] + offset);
    }
    for i in 0..CARRIES {
        set(lo + i, cells.lo[i]);
        set(hi + i, cells.hi[i]);
    }
}

/// Every range lookup of `row` its table does not answer, by index.
fn unanswered_all(interactions: &[BusInteraction], row: &[FE]) -> Vec<usize> {
    let g = |c: usize| row[c];
    let mut out = Vec::new();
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
            out.push(i);
        }
    }
    out
}

/// The indices of the range checks reading any of `columns`.
fn checks_reading(interactions: &[BusInteraction], columns: &[usize]) -> Vec<usize> {
    (0..interactions.len())
        .filter(|&i| {
            columns
                .iter()
                .any(|&c| range_check_of(c)(i, &interactions[i]))
        })
        .collect()
}

/// `row` holds every constraint (`failing` is empty), the range lookups it
/// leaves unanswered are among the checks of `columns` (at least one), and
/// without those checks it leaves none: the checks alone refuse it.
fn assert_refused_only_by(
    label: &str,
    failing: Vec<usize>,
    interactions: &[BusInteraction],
    row: &[FE],
    columns: &[usize],
) {
    assert!(failing.is_empty(), "{label}: constraints {failing:?}");
    let checks = checks_reading(interactions, columns);
    let left = unanswered_all(interactions, row);
    assert!(!left.is_empty(), "{label}: every lookup answered");
    assert!(
        left.iter().all(|i| checks.contains(i)),
        "{label}: {left:?} not all among {checks:?}"
    );
    let kept = without(interactions, |i, _| checks.contains(&i));
    assert!(
        unanswered_all(&kept, row).is_empty(),
        "{label}: the mutant still refuses"
    );
}

/// An integer's 16 limbs, the top one holding everything from bit 240.
fn wide_limbs(v: &BigUint) -> [i64; LIMBS] {
    std::array::from_fn(|i| {
        let x = if i + 1 < LIMBS {
            (v >> (16 * i)) & BigUint::from(0xFFFFu32)
        } else {
            v >> 240u32
        };
        u64::try_from(&x).unwrap() as i64
    })
}

/// `v + t·p` for the least `t` that makes it `≥ 2^256`: the same residue,
/// its top limb at `2^16` or above, the others halfwords.
fn past_the_top(v: &BigUint) -> BigUint {
    let top = BigUint::one() << 256u32;
    let t = (&top - v + pb() - 1u32) / pb();
    v + t * pb()
}

/// The `i64` limbs of `v` as a big integer.
fn limbs_value(v: &[i64; LIMBS]) -> BigInt {
    (0..LIMBS).map(|i| BigInt::from(v[i]) << (16 * i)).sum()
}

/// Splits limb `i` out of range keeping the integer: `+2^16` at `i`, `−1` at
/// `i + 1`, or the other way when `v[i + 1]` is zero.
fn split_out(v: &mut [i64], i: usize) {
    if v[i + 1] > 0 {
        v[i] += 1 << 16;
        v[i + 1] -= 1;
    } else {
        v[i] -= 1 << 16;
        v[i + 1] += 1;
    }
}

/// Moves `2^(−16)` (a field element far outside a halfword) into cell
/// `col + 1` and one unit out of `col`, keeping `row[col] + 2^16·row[col +
/// 1]` (what a 32-bit word reads): the odd cell out of range alone.
fn split_odd(row: &mut [FE], col: usize) {
    let inv16 = two16().inv().unwrap();
    if row[col] != FE::zero() {
        row[col] = row[col] - FE::one();
        row[col + 1] += inv16;
    } else {
        row[col] += FE::one();
        row[col + 1] = row[col + 1] - inv16;
    }
}

/// A square root modulo `p` (`p ≡ 3 mod 4`), if `v` is a square.
fn sqrt_p(v: &BigUint) -> Option<BigUint> {
    let p = pb();
    let r = v.modpow(&((&p + 1u32) / 4u32), &p);
    (&r * &r % &p == v % &p).then_some(r)
}

// =========================================================================
// The MU rules
// =========================================================================

/// ★ The call row's `MU` is a bit (`bn_mul_mu_is_a_bit`,
/// `bn_call_row_mu_minus_one_cancels_no_call`). The forger's best row at
/// `MU = −1`, every other constraint holding: `k = 0` (the padding rule
/// reads `2·Σkᵢ`), `K = 0`, a point on `y² = x³ − 3` (the curve identity
/// reads `b·MU`), each less-than chain ending at the borrow `−1`. The rule
/// refuses it; with the rule taken out its constraints all hold, and what
/// is left are its lookups, sent negated: the `k` chain's top word (`r −
/// 2^256` has no halfword split), the quotients' tops (stored `2^15` below)
/// and the carries' `HI` (`2^23` below). No bench is given: a negated call
/// row is refused on every bus it touches (`Ecall`, registers, words, the
/// chain) unless a positive row at its timestamp sends the same tuples, and
/// a positive row with its point's limbs reads the curve identity with `+3`
/// where the negated one reads `−3`.
///
/// No forgery found that the rule alone stops (what was tried): a negated
/// out-of-range lookup needs a positive lookup of the same value elsewhere;
/// those values are carries just below `−2^23`, quotient tops just below
/// `−2^15` and less-than slack just below zero, which keep every identity an
/// integer equation (the bound test's margin), so they buy no wrong
/// relation; and a negated call row's words, registers and chain tuples
/// cancel only a positive row with the same point, which the curve identity
/// then reads with `+3` against the negated row's `−3`.
fn bn_mul_mu_is_a_bit() {
    let call_all = bus_interactions();
    // A point on y² = x³ − 3.
    let (x, y) = (2u32..)
        .find_map(|x| {
            let x = BigUint::from(x);
            let rhs = (&x * &x * &x + pb() - 3u32) % pb();
            sqrt_p(&rhs).map(|y| (x, y))
        })
        .unwrap();
    let o = op(G, [7, 0, 0, 0]);
    let mut row = CallRow::honest(&o).unwrap();
    row.mu = -1;
    row.h = 0;
    row.kbits = [0; K_BITS];
    row.qbits = [0; 3];
    row.k = [0; LIMBS];
    row.kc = [0; CARRIES];
    row.px = limbs(&words(&x));
    row.py = limbs(&words(&y));
    row.u = limbs(&words(&(&x * &x % pb())));
    let cx = solve(&row.curve_x_terms()).unwrap();
    let cy = solve(&row.curve_y_terms()).unwrap();
    (row.qx, row.cx, row.qy, row.cy) = (cx.q, cx.carries, cy.q, cy.carries);
    let mut v = call_row_values(&row);
    // Each less-than chain at MU = −1: word carries 0, the last −1.
    let k_now = row.k_reduced();
    for (chain, &(value, modulus)) in LESS_THAN.iter().enumerate() {
        let m = limbs_of(modulus);
        let vals = match value {
            Some(c) if c == cols::PX => row.px,
            Some(c) if c == cols::PY => row.py,
            Some(c) if c == cols::RX => row.rx,
            Some(_) => row.ry,
            None => k_now,
        };
        for w in 0..LIMBS / 2 {
            let word = |l: &[i64; LIMBS]| fe(l[2 * w]) + two16() * fe(l[2 * w + 1]);
            let m_w = FE::from(m[2 * w] | (m[2 * w + 1] << 16));
            let mut s = m_w + word(&vals);
            if w == LIMBS / 2 - 1 {
                s = s - FE::from(1u64 << 32);
            }
            let canon = s.canonical_u64();
            let lo = canon & 0xFFFF;
            let col = cols::SUB + LIMBS * chain + 2 * w;
            v[col] = FE::from(lo);
            v[col + 1] = (s - FE::from(lo)) * two16().inv().unwrap();
        }
    }
    let rule = [constraint::MU_BIT];
    assert_eq!(
        nonzero(&constraint_values(&Bn254Constraints, &v)),
        rule.to_vec()
    );
    let mutant = Bn254Mutant {
        skip: rule.to_vec(),
        constants: CallConstants::REAL,
    };
    assert!(nonzero(&constraint_values(&mutant, &v)).is_empty());
    let left = unanswered_all(&call_all, &v);
    let k_top = cols::SUB + LIMBS * 4 + LIMBS - 1;
    assert!(
        left.contains(&checks_reading(&call_all, &[k_top])[0]),
        "{left:?}"
    );
    let low: Vec<usize> = (cols::SUB..cols::QX)
        .chain([cols::QX + 16, cols::QY + 16])
        .chain(cols::CX_HI..cols::CX_HI + CARRIES)
        .chain(cols::CY_HI..cols::CY_HI + CARRIES)
        .collect();
    let allowed = checks_reading(&call_all, &low);
    assert!(left.iter().all(|i| allowed.contains(i)), "{left:?}");
}

/// ★ A step row's `MU` is a bit (`bn_step_mu_is_a_bit`): the rule is the
/// only bound on it (a step row has no one-hot flags to bound it). A double
/// at `MU = −1` holds every other constraint (its identities read the same
/// values, its offsets `2^15·MU` and `2^23·MU` follow `MU`, `NEXT` is 0)
/// and the rule refuses it. Its lookups go out negated: its quotients'
/// tops and its carries' `HI` sit below zero. On the bench, beside a
/// positive copy of the same step (the two cancel on the chain), the mutant
/// without the rule is refused by those negated lookups alone.
///
/// What the rule keeps: the chain's range induction (every value on bus 53
/// a sender's checked limbs). Under the mutant a negated row sends its own
/// accumulator unchecked: a pair at `MU = −1` and `1` with the same tuples
/// carries an accumulator whose first limb is `2^16` or more (the same
/// integer, one limb out of range) from the one to the other, and nothing
/// reads that limb's range; the pair is still refused only by the negated
/// row's own lookups. A forgery would need a pair whose negated cells answer
/// a forged step's out-of-range carry, a lattice search over the free `A`
/// and `G`, not constructed (the honest negation shown here is not that
/// attack); the rule is kept.
fn bn_step_mu_is_a_bit() {
    let step_all = steps::bus_interactions();
    let o = op(Rng(211).point(), Rng(212).scalar());
    let (_, chain) = call_rows(&o).unwrap();
    let at = chain.iter().position(|s| s.op == 0 && s.next == 0).unwrap();
    let mut neg = chain[at].clone();
    neg.mu = -1;
    let v = step_row_values(&neg);
    let rule = [steps::constraint::MU_BIT];
    assert_eq!(
        nonzero(&constraint_values(&Bn254StepConstraints, &v)),
        rule.to_vec()
    );
    assert!(nonzero(&constraint_values(&Bn254StepMutant(rule.to_vec()), &v)).is_empty());
    let low: Vec<usize> = (0..3)
        .map(|r| steps::cols::q(r) + QUOTIENT_LIMBS - 1)
        .chain(steps::cols::HI..steps::cols::NUM_COLUMNS)
        .collect();
    let left = unanswered_all(&step_all, &v);
    assert!(!left.is_empty());
    assert!(
        left.iter()
            .all(|i| checks_reading(&step_all, &low).contains(i))
    );

    let mut scene = honest_scene(vec![o]);
    scene.extra_steps = vec![chain[at].clone(), neg];
    let bench = scene.bench();
    let r = real(&bench);
    assert!(
        r.left.is_empty()
            && !r.broken.is_empty()
            && r.broken
                .iter()
                .all(|(t, _, c)| t == steps::NAME && *c == steps::constraint::MU_BIT),
        "{r:?}"
    );
    let m = verdict_under(&bench, (&[], 3), &rule);
    assert!(
        m.left.is_empty() && m.broken.is_empty() && !m.unanswered.is_empty(),
        "{m:?}"
    );

    // Under the mutant an accumulator limb out of range rides the chain: the
    // same double with A's first limb at 2^16 or more (the integer kept), at
    // MU = 1 and at MU = −1 (one sends that A, the other receives it), beside
    // the honest call. Nothing reads that limb's range; the mutant's only
    // refusals are the negated row's own lookups, none of them that limb.
    let mut twin = chain[at].clone();
    split_out(&mut twin.ax, 0);
    recarry_step(&mut twin);
    let wide = twin.ax[0];
    assert!(wide >= 1 << 16);
    let mut neg = twin.clone();
    neg.mu = -1;
    let mut scene = honest_scene(vec![o]);
    scene.extra_steps = vec![twin, neg];
    let bench = scene.bench();
    assert!(
        refused_by_constraints(&real(&bench), steps::NAME, &rule)
            || !real(&bench).broken.is_empty(),
        "{:?}",
        real(&bench)
    );
    let m = verdict_under(&bench, (&[], 3), &rule);
    assert!(
        m.left.is_empty() && m.broken.is_empty() && !m.unanswered.is_empty(),
        "{m:?}"
    );
    assert!(
        m.unanswered
            .iter()
            .all(|(_, tuple)| tuple.first() != Some(&(wide as u64))),
        "the wide limb is no lookup's: {m:?}"
    );
}

// =========================================================================
// Every flag rule
// =========================================================================

/// ★ Each scalar bit's rule alone refuses its forged row (all 254): bit `i`
/// at 2 (`k = 2^(i+1)`, `K` the same, so the reduction and `k < r` hold),
/// or, at the top bit, at `1/2` (`k = 2^252`). The mutant without the rule
/// takes the row. On the bus the rules are load-bearing too, through a
/// padding row (`bn_padding_row_cannot_move_a_ticket`). Each `q` bit's rule
/// alone refuses `q₀ = 2` (`q = 2`), `q₁ = 2` (`q = 4`) and `q₂ = 1/2`
/// (`q = 2`): the true `q` each time, the rules keep the trace canonical (the
/// reduction fixes `q`).
fn bn_every_scalar_bit_rule_is_its_own() {
    let call_all = bus_interactions();
    let p = Rng(231).point();
    let half = FE::from(2u64).inv().unwrap();
    for i in 0..K_BITS {
        let top = i + 1 == K_BITS;
        let k_eff: BigUint = if top {
            BigUint::one() << (i - 1)
        } else {
            BigUint::one() << (i + 1)
        };
        let kw = words(&k_eff);
        let o = op_with(p, kw, ecsm::bn254::mul(&p, &kw).unwrap());
        let mut row = forged_call_row(&o, 0, &kw, &ecsm::bn254::square_mod_p(&p.x));
        if !top {
            row.kbits = [0; K_BITS];
            row.kbits[i] = 2;
            lenient(&mut row);
        }
        assert!(row.reduction_carries().1, "bit {i}");
        let mut v = call_row_values(&row);
        if top {
            v[cols::KBITS + i - 1] = FE::zero();
            v[cols::KBITS + i] = half;
        }
        let rule = [constraint::K_BIT + i];
        assert_eq!(
            call_refusal(&v, &[], 3, &call_all),
            Some(format!("constraints {rule:?}")),
            "bit {i}"
        );
        assert_eq!(call_refusal(&v, &rule, 3, &call_all), None, "bit {i}");
    }
    // The q bits.
    let base = reduced_of(&Rng(232).scalar());
    for (q, bits, j) in [
        (2u32, [FE::from(2u64), FE::zero(), FE::zero()], 0usize),
        (4, [FE::zero(), FE::from(2u64), FE::zero()], 1),
        (2, [FE::zero(), FE::zero(), half], 2),
    ] {
        let k = words(&(big(&base) + rb() * q));
        let (row, _) = call_rows(&op(p, k)).unwrap();
        let mut v = call_row_values(&row);
        for (b, bit) in bits.iter().enumerate() {
            v[cols::QBITS + b] = *bit;
        }
        let rule = [constraint::Q_BIT + j];
        assert_eq!(
            call_refusal(&v, &[], 3, &call_all),
            Some(format!("constraints {rule:?}")),
            "q bit {j}"
        );
        assert_eq!(call_refusal(&v, &rule, 3, &call_all), None, "q bit {j}");
    }
}

/// ★ `q₂·q₁ = 0` is a guard the reduction implies (with its mutant). For
/// every `k`: the reduction is an integer equation (its terms below `2^25`,
/// `bn_carry_and_quotient_bounds_are_computed`), so with its top carry zero
/// it reads `q·r + k = K ≤ 2^256 − 1`, and `q·r ≥ 6r > 2^256 − 1` leaves no
/// `k ≥ 0` (the bits give `k ≥ 0`). Shown on rows: for `q = 6` and `7`, with
/// the rule taken out, the reduction (or a carry's byte check) refuses `k =
/// 0`, `1`, `r − 1` and eight random `k` below `r`, against the largest `K`.
fn bn_q_below_six_refused_by_the_reduction_alone() {
    let call_all = bus_interactions();
    let o = op(G, [u64::MAX; 4]);
    let (row, _) = call_rows(&o).unwrap();
    let rule = constraint::Q_BELOW_SIX;
    let top = (BigUint::one() << 256u32) - 1u32;
    let mut rng = Rng(391);
    let mut ks = vec![BigUint::zero(), BigUint::one(), rb() - 1u32];
    ks.extend((0..8).map(|_| big(&rng.scalar()) % rb()));
    for q in [6u8, 7] {
        assert!(rb() * u32::from(q) > top, "q = {q}: q·r is past every K");
        for k in &ks {
            let k = k.clone();
            let mut f = forged_call_row(&o, q, &words(&k), &ecsm::bn254::square_mod_p(&G.x));
            f.k = row.k;
            lenient(&mut f);
            let v = call_row_values(&f);
            let failing = nonzero(&constraint_values(
                &Bn254Mutant {
                    skip: vec![rule],
                    constants: CallConstants::REAL,
                },
                &v,
            ));
            let reduction = constraint::REDUCTION..constraint::REDUCTION + LIMBS;
            assert!(
                failing.iter().any(|c| reduction.contains(c))
                    || unanswered(&call_all, &v).is_some(),
                "q = {q}: {failing:?}"
            );
        }
    }
}

// =========================================================================
// Every range-checked cell
// =========================================================================

/// ★ Each range-checked cell alone refuses its forged row: the row holds
/// every constraint and every other lookup, only that cell's check (its
/// `IS_HALF`, or its byte pair) is unanswered, and without that check the
/// row is taken.
/// - A step's `R`, slope and quotient digits `0…15`, at limbs `0…14`: the
///   same integer with that limb out of range (`+2^16` there, `−1` above);
///   at limb 15 of `R` and the slope: the value plus a multiple of `p`
///   reaching `2^256` (its top limb past `2^16`, the residue unchanged).
/// - A step's carries' `LO` (all 45): `LO + 2^16` with `HI − 1`. Its `y`
///   identity's carries' `HI` at pairs `0…5`: `y + p_G·2^(32i)` moves only
///   carry `i` (by `2^(−32)` in the field: `2^32 − 1 + 2^(−32) ≡ 0`), its
///   `LO` kept in range. (The other `HI` cells: see
///   `bn_junk_witnesses_are_refused_by_their_checks`.)
/// - The call row's `P` at even limbs and `K` at even limbs (a split inside
///   one 32-bit half keeps the words memory and the less-than chains read;
///   `K`'s moves a reduction carry by one, still a byte); `R` at every limb
///   (an odd limb by `2^(−16)`, its even partner by one: the word kept);
///   `U` at limbs `0…14` and, past `2^256`, 15; every less-than slack cell
///   (80); the quotients' digits `0…15`; the carries' `LO` (30).
///
/// Cells no row isolates, each with its reason (a plain statement):
/// - the top limb of `P`, `K` (and an odd limb of either): the cell is
///   fixed by its 32-bit half in memory and its even partner's check up to
///   a field value far outside a halfword, which the curve identity (or the
///   reduction) then reads with junk carries; so its check is never alone;
/// - a quotient's signed top digit: with every other cell in range the top
///   pair fixes it to `(in-range terms)/(p₁₄ + 2^16·p₁₅)`, and the pair
///   below then needs a carry out of range to close: never alone (argued);
/// - the call row's `R` checks are implied: the drain's tuple is a step's
///   checked `R` (or the call's checked `P` when `k = 1`); shown on the
///   bench, where the mutant without them still refuses `R`'s split on the
///   chain;
/// - `h` and a step's round are bytes the buses imply
///   (`bn_top_bit_index_is_the_top_set_bit`, `bn_round_byte_check_is_implied`).
fn bn_every_range_checked_cell_is_its_own() {
    let o = op(Rng(241).point(), Rng(242).scalar());
    let (row, chain) = call_rows(&o).unwrap();
    let call_all = bus_interactions();
    let step_all = steps::bus_interactions();
    let mut count = 0;
    let step_check = |label: &str, v: &[FE], col: usize, count: &mut usize| {
        let failing = nonzero(&constraint_values(&Bn254StepConstraints, v));
        let checks = checks_reading(&step_all, &[col]);
        assert_eq!(unanswered_all(&step_all, v), checks, "{label}");
        assert_refused_only_by(label, failing, &step_all, v, &[col]);
        *count += 1;
    };
    let call_check = |label: &str, v: &[FE], col: usize, count: &mut usize| {
        let failing = nonzero(&constraint_values(&Bn254Constraints, v));
        let checks = checks_reading(&call_all, &[col]);
        assert_eq!(unanswered_all(&call_all, v), checks, "{label}");
        assert_refused_only_by(label, failing, &call_all, v, &[col]);
        *count += 1;
    };

    // ---- a step ----
    let step = chain.iter().find(|s| s.op == 0).expect("a double").clone();
    for (name, start) in [
        ("RX", steps::cols::RX),
        ("RY", steps::cols::RY),
        ("LAMBDA", steps::cols::LAMBDA),
    ] {
        for pos in 0..LIMBS {
            let mut f = step.clone();
            let cells = match start {
                c if c == steps::cols::RX => &mut f.rx,
                c if c == steps::cols::RY => &mut f.ry,
                _ => &mut f.lambda,
            };
            if pos + 1 < LIMBS {
                split_out(cells, pos);
                recarry_step(&mut f);
            } else {
                let value = limbs_value(cells).to_biguint().unwrap();
                *cells = wide_limbs(&past_the_top(&value));
                f.fill_witness()
                    .expect("the identities with the top limb past 2^16");
            }
            step_check(
                &format!("step {name} {pos}"),
                &step_row_values(&f),
                start + pos,
                &mut count,
            );
        }
    }
    for r in 0..3 {
        for pos in 0..QUOTIENT_LIMBS - 1 {
            let mut f = step.clone();
            split_out(&mut f.q[r], pos);
            recarry_step(&mut f);
            step_check(
                &format!("step quotient {r} digit {pos}"),
                &step_row_values(&f),
                steps::cols::q(r) + pos,
                &mut count,
            );
        }
    }
    let honest = step_row_values(&step);
    for r in 0..3 {
        for i in 0..CARRIES {
            let (lo, hi) = (steps::cols::lo(r) + i, steps::cols::hi(r) + i);
            let mut v = honest.clone();
            if v[hi] != FE::zero() {
                v[lo] += two16();
                v[hi] = v[hi] - FE::one();
            } else {
                v[lo] = v[lo] - two16();
                v[hi] += FE::one();
            }
            step_check(&format!("step LO {r} {i}"), &v, lo, &mut count);
        }
    }
    // The y identity's HI at pairs 0…5.
    let p_g = BigUint::from(GOLDILOCKS);
    for i in 0..6 {
        let mut f = step.clone();
        let y: BigUint = limbs_value(&f.ry).to_biguint().unwrap() + (&p_g << (32 * i as u32));
        assert!(y.bits() <= 256);
        f.ry = limbs(&words(&y));
        let carries = field_carries(&f.terms()[2], &f.q[2]);
        let mut v = step_row_values(&step);
        for (j, &c) in f.ry.iter().enumerate() {
            v[steps::cols::RY + j] = fe(c);
        }
        for (j, &c) in carries.iter().enumerate() {
            let (lo, hi) = split_hi(c);
            v[steps::cols::lo(2) + j] = lo;
            v[steps::cols::hi(2) + j] = hi;
        }
        step_check(
            &format!("step y HI {i}"),
            &v,
            steps::cols::hi(2) + i,
            &mut count,
        );
    }

    // ---- the call row ----
    for (name, start) in [("PX", cols::PX), ("PY", cols::PY)] {
        for pos in (0..LIMBS).step_by(2) {
            let mut f = row.clone();
            split_out(
                if start == cols::PX {
                    &mut f.px
                } else {
                    &mut f.py
                },
                pos,
            );
            recarry_call(&mut f);
            call_check(
                &format!("call {name} {pos}"),
                &call_row_values(&f),
                start + pos,
                &mut count,
            );
        }
    }
    let honest = call_row_values(&row);
    for start in [cols::RX, cols::RY] {
        for pos in 0..LIMBS {
            let v = if pos % 2 == 0 {
                let mut f = row.clone();
                split_out(
                    if start == cols::RX {
                        &mut f.rx
                    } else {
                        &mut f.ry
                    },
                    pos,
                );
                call_row_values(&f)
            } else {
                let mut v = honest.clone();
                split_odd(&mut v, start + pos - 1);
                v
            };
            call_check(
                &format!("call R {start} {pos}"),
                &v,
                start + pos,
                &mut count,
            );
        }
    }
    for pos in (0..LIMBS).step_by(2) {
        let mut f = row.clone();
        if f.k[pos + 1] < 0xFFFF {
            f.k[pos] -= 1 << 16;
            f.k[pos + 1] += 1;
        } else {
            f.k[pos] += 1 << 16;
            f.k[pos + 1] -= 1;
        }
        let (kc, exact) = f.reduction_carries();
        assert!(exact && kc.iter().all(|c| (0..256).contains(c)), "K {pos}");
        f.kc = kc;
        call_check(
            &format!("call K {pos}"),
            &call_row_values(&f),
            cols::K + pos,
            &mut count,
        );
    }
    for pos in 0..LIMBS {
        let mut f = row.clone();
        if pos + 1 < LIMBS {
            split_out(&mut f.u, pos);
            recarry_call(&mut f);
        } else {
            let u = limbs_value(&f.u).to_biguint().unwrap();
            f.u = wide_limbs(&past_the_top(&u));
            let x = solve(&f.curve_x_terms()).expect("x² − U with U past 2^256");
            let y = solve(&f.curve_y_terms()).expect("y² − xU − 3 with U past 2^256");
            (f.qx, f.cx, f.qy, f.cy) = (x.q, x.carries, y.q, y.carries);
        }
        call_check(
            &format!("call U {pos}"),
            &call_row_values(&f),
            cols::U + pos,
            &mut count,
        );
    }
    for chain_i in 0..5 {
        for pos in 0..LIMBS {
            let col = cols::SUB + LIMBS * chain_i + pos;
            let v = if pos % 2 == 0 {
                let mut f = row.clone();
                split_out(&mut f.sub[chain_i], pos);
                call_row_values(&f)
            } else {
                let mut v = honest.clone();
                split_odd(&mut v, col - 1);
                v
            };
            call_check(&format!("call SUB {chain_i} {pos}"), &v, col, &mut count);
        }
    }
    for (name, start) in [("QX", cols::QX), ("QY", cols::QY)] {
        for pos in 0..QUOTIENT_LIMBS - 1 {
            let mut f = row.clone();
            split_out(
                if start == cols::QX {
                    &mut f.qx
                } else {
                    &mut f.qy
                },
                pos,
            );
            recarry_call(&mut f);
            call_check(
                &format!("call {name} {pos}"),
                &call_row_values(&f),
                start + pos,
                &mut count,
            );
        }
    }
    for (lo0, hi0) in [(cols::CX_LO, cols::CX_HI), (cols::CY_LO, cols::CY_HI)] {
        for i in 0..CARRIES {
            let mut v = honest.clone();
            if v[hi0 + i] != FE::zero() {
                v[lo0 + i] += two16();
                v[hi0 + i] = v[hi0 + i] - FE::one();
            } else {
                v[lo0 + i] = v[lo0 + i] - two16();
                v[hi0 + i] += FE::one();
            }
            call_check(&format!("call LO {lo0} {i}"), &v, lo0 + i, &mut count);
        }
    }
    assert_eq!(count, 48 + 48 + 45 + 6 + 16 + 32 + 8 + 16 + 80 + 32 + 30);

    // The call row's R checks are implied by the chain: R's limb 0 split,
    // its check taken out, the drain's tuple names limbs no step sent.
    let mut call = honest_call(o);
    split_out(&mut call.row.rx, 0);
    let mut scene = Scene::of(vec![call]);
    scene.call_interactions = without(&bus_interactions(), range_check_of(cols::RX));
    let v = real(&scene.bench());
    assert!(v.refused_only_on(BusId::BnChain), "{v:?}");
}

// =========================================================================
// Junk witnesses
// =========================================================================

/// ★ Each family of witness cells is load-bearing against a wrong relation:
/// for each identity (a step's slope, `x` and `y`; the call row's two curve
/// identities), a forger makes the identity hold in the field for values
/// that break it over the integers (a step's slope plus one, `x` plus one,
/// `y` plus one; a point off the curve, through `U` or through `y`), with
/// the junk in the carries' `HI`, in their `LO`, or in the quotient's
/// digits. Each row holds every constraint and is refused only by that
/// family's checks; the mutant without them takes it. On the bench two of
/// them write a wrong result that the mutant accepts: a step's `x` plus one
/// (junk `HI`), and forged call 1's point `(0, 1)` (junk `HI` in `y² − xU −
/// 3`).
fn bn_junk_witnesses_are_refused_by_their_checks() {
    let o = op(Rng(251).point(), Rng(252).scalar());
    let (row, chain) = call_rows(&o).unwrap();
    let call_all = bus_interactions();
    let step_all = steps::bus_interactions();
    let double = chain.iter().find(|s| s.op == 0).unwrap().clone();
    let one = BigInt::one();
    // A step bent in identity r, the other two re-solved.
    let bent = |r: usize| -> StepRow {
        let mut f = double.clone();
        let a = (limbs_value(&f.ax), limbs_value(&f.ay));
        let mut m = limbs_value(&f.lambda);
        if r == 0 {
            m += &one;
        }
        let x = modp(&m * &m - BigInt::from(2) * &a.0);
        let mut x = BigInt::from(x);
        if r == 1 {
            x += &one;
        }
        let mut y = BigInt::from(modp(&m * (&a.0 - &x) - &a.1));
        if r == 2 {
            y += &one;
        }
        f.lambda = limbs(&words(&modp(m)));
        f.rx = limbs(&words(&x.to_biguint().unwrap()));
        f.ry = limbs(&words(&y.to_biguint().unwrap()));
        lenient_step(&mut f);
        f
    };
    for r in 0..3 {
        let f = bent(r);
        assert!(solve(&f.terms()[r]).is_err(), "identity {r} is broken");
        let base = step_row_values(&f);
        for junk in [Junk::Hi, Junk::Lo, Junk::Quotient] {
            let cells = junk_cells(&f.terms()[r], junk);
            let mut v = base.clone();
            place(&mut |c, x| v[c] = x, step_identity(r), &cells);
            let failing = nonzero(&constraint_values(&Bn254StepConstraints, &v));
            assert_refused_only_by(
                &format!("step identity {r} {junk:?}"),
                failing,
                &step_all,
                &v,
                &junk_columns(step_identity(r), junk),
            );
        }
    }
    // The call row: off the curve through U (y² = x·U' + 3, U' = x² + 1),
    // then through y (U = x², y + 1).
    let (x, y, u) = (2u32..)
        .find_map(|x| {
            let x = BigUint::from(x);
            let u = (&x * &x + 1u32) % pb();
            sqrt_p(&((&x * &u + 3u32) % pb())).map(|y| (x, y, u))
        })
        .unwrap();
    for (which, ids) in [(0usize, CALL_X), (1, CALL_Y)] {
        let mut f = row.clone();
        if which == 0 {
            f.px = limbs(&words(&x));
            f.py = limbs(&words(&y));
            f.u = limbs(&words(&u));
        } else {
            let py = (big(&o.call.p.y) + 1u32) % pb();
            f.py = limbs(&words(&py));
        }
        lenient(&mut f);
        let terms = if which == 0 {
            f.curve_x_terms()
        } else {
            f.curve_y_terms()
        };
        assert!(solve(&terms).is_err(), "curve identity {which} is broken");
        let base = call_row_values(&f);
        for junk in [Junk::Hi, Junk::Lo, Junk::Quotient] {
            let cells = junk_cells(&terms, junk);
            let mut v = base.clone();
            place(&mut |c, x| v[c] = x, ids, &cells);
            let failing = nonzero(&constraint_values(&Bn254Constraints, &v));
            assert_refused_only_by(
                &format!("curve identity {which} {junk:?}"),
                failing,
                &call_all,
                &v,
                &junk_columns(ids, junk),
            );
        }
    }

    // On the bench: a step's x plus one, junk HI; the result is wrong.
    let p = Rng(253).point();
    let k: U256 = [0b1011_0110_1101, 0, 0, 0];
    let sched = schedule(&k);
    let at = 3;
    assert!(!sched[at].1);
    let (_, a) = forged_chain(TS, &p, &sched[..at], None);
    let (honest_step, _) = forged_step(TS, sched[at].0, false, sched[at].2, &a, &p, None);
    let x_bent = big(&words_of(&honest_step.rx)) + 1u32;
    let (rows, r) = bent_chain(TS, &p, &sched, at, &Bend::X(x_bent));
    assert_ne!(r, ecsm::bn254::mul(&p, &k).unwrap());
    let cells = junk_cells(&rows[at].terms()[1], Junk::Hi);
    let mut bench = Scene::of(vec![call_with_steps(p, k, rows, r)]).bench();
    place(
        &mut |c, x| bench.set(steps::NAME, at, c, x),
        step_identity(1),
        &cells,
    );
    let v = real(&bench);
    assert!(
        v.left.is_empty() && v.broken.is_empty() && !v.unanswered.is_empty(),
        "{v:?}"
    );
    let his = checks_reading(&step_all, &junk_columns(step_identity(1), Junk::Hi));
    let mut mutant = bench.clone();
    mutant.piece_mut(steps::NAME).interactions = without(&step_all, |i, _| his.contains(&i));
    let m = real(&mutant);
    assert!(m.accepted(), "the mutant takes a wrong x: {m:?}");

    // On the bench: forged call 1's point (0, 1), K = 5, junk HI in the
    // curve's y identity; the result is wrong.
    let p01 = Affine {
        x: [0; 4],
        y: [1, 0, 0, 0],
    };
    let k5: U256 = [5, 0, 0, 0];
    let (rows, r) = forged_chain(TS, &p01, &schedule(&k5), Some((2, BigUint::one())));
    let o = op_with(p01, k5, r);
    let row = forged_call_row(&o, 0, &k5, &[0; 4]);
    let cells = junk_cells(&row.curve_y_terms(), Junk::Hi);
    let mut bench = Scene::of(vec![Call {
        op: o,
        row,
        steps: rows,
    }])
    .bench();
    place(&mut |c, x| bench.set(NAME, 0, c, x), CALL_Y, &cells);
    let v = real(&bench);
    assert!(
        v.left.is_empty() && v.broken.is_empty() && !v.unanswered.is_empty(),
        "{v:?}"
    );
    let his = checks_reading(&call_all, &junk_columns(CALL_Y, Junk::Hi));
    let mut mutant = bench.clone();
    mutant.piece_mut(NAME).interactions = without(&call_all, |i, _| his.contains(&i));
    let m = real(&mutant);
    assert!(m.accepted(), "the mutant takes (0, 1): {m:?}");
}

// =========================================================================
// Each pair equation
// =========================================================================

/// ★ Each pair equation is load-bearing alone (a limb equation suppressed is
/// a mutant that takes a wrong value): at pairs `0…7` of a step's `x` and
/// `y` identities, the value plus `2^(32i)` (the next step's `y` re-solved
/// for a bent `x`) breaks only pair `i`, every carry and quotient digit
/// kept; at pairs `0…7` of the call row's `x² − U`, `U` plus `2^(32i)` with
/// `y` a root of `x·U + 3` (a point off the curve) breaks only pair `i`.
/// The mutant without that one equation takes each row; on the bench, the
/// step's `x` bent at pair 3 writes a wrong result the mutant accepts. (The
/// pairs `8…15` hold no linear value term; the same telescoping argument
/// covers them, and their identities as a whole are shown by
/// `bn_step_relations_are_each_load_bearing` and forged call 1.)
fn bn_each_pair_equation_is_load_bearing() {
    let o = op(Rng(261).point(), Rng(262).scalar());
    let (row, chain) = call_rows(&o).unwrap();
    let call_all = bus_interactions();
    let step_all = steps::bus_interactions();
    let double = chain.iter().find(|s| s.op == 0).unwrap().clone();
    for (r, first) in [(1usize, steps::constraint::X), (2, steps::constraint::Y)] {
        for i in 0..PAIRS / 2 {
            let mut f = double.clone();
            let target = if r == 1 { &mut f.rx } else { &mut f.ry };
            let shifted = limbs_value(target) + (BigInt::one() << (32 * i));
            *target = limbs(&words(&shifted.to_biguint().unwrap()));
            if r == 1 {
                // y for the bent x, so only x's identity is off.
                let (ax, ay, m) = (
                    limbs_value(&f.ax),
                    limbs_value(&f.ay),
                    limbs_value(&f.lambda),
                );
                f.ry = limbs(&words(&modp(&m * (&ax - &shifted) - &ay)));
                let y = solve(&f.terms()[2]).unwrap();
                (f.q[2], f.c[2]) = (y.q, y.carries);
            }
            let v = step_row_values(&f);
            let rule = [first + i];
            assert_eq!(
                step_refusal(&v, &[], &step_all),
                Some(format!("constraints {rule:?}")),
                "identity {r} pair {i}"
            );
            assert_eq!(step_refusal(&v, &rule, &step_all), None);
        }
    }
    for i in 0..PAIRS / 2 {
        let mut f = row.clone();
        let (u, y) = (0u32..)
            .find_map(|t| {
                let x = big(&o.call.p.x) + t;
                let u = (&x * &x % pb()) + (BigUint::one() << (32 * i));
                let y = sqrt_p(&((&x * &u + 3u32) % pb()))?;
                f.px = limbs(&words(&(&x % pb())));
                Some((u, y))
            })
            .unwrap();
        f.u = limbs(&words(&u));
        f.py = limbs(&words(&y));
        // U's limbs moved, its quotient and carries kept: recompute the
        // ones x² needs for the true x², then add U's bump.
        let honest_u = limbs(&ecsm::bn254::square_mod_p(&words(&big(&words_of(&f.px)))));
        let mut g = f.clone();
        g.u = honest_u;
        let x_ok = solve(&g.curve_x_terms()).unwrap();
        (f.qx, f.cx) = (x_ok.q, x_ok.carries);
        let y_ok = solve(&f.curve_y_terms()).unwrap();
        (f.qy, f.cy) = (y_ok.q, y_ok.carries);
        lenient_sub(&mut f);
        let v = call_row_values(&f);
        let rule = [constraint::CURVE_X + i];
        assert_eq!(
            call_refusal(&v, &[], 3, &call_all),
            Some(format!("constraints {rule:?}")),
            "x² − U pair {i}"
        );
        assert_eq!(call_refusal(&v, &rule, 3, &call_all), None);
    }

    // On the bench: x bent at pair 3, a wrong result.
    let p = Rng(263).point();
    let k: U256 = [0b1101_0111, 0, 0, 0];
    let sched = schedule(&k);
    let at = 2;
    assert!(!sched[at].1);
    let (_, a) = forged_chain(TS, &p, &sched[..at], None);
    let (honest_step, _) = forged_step(TS, sched[at].0, false, sched[at].2, &a, &p, None);
    let x_bent = big(&words_of(&honest_step.rx)) + (BigUint::one() << 96u32);
    let (mut rows, r) = bent_chain(TS, &p, &sched, at, &Bend::X(x_bent));
    // The bent step keeps its honest x witness.
    rows[at].q[1] = honest_step.q[1];
    rows[at].c[1] = honest_step.c[1];
    assert_ne!(r, ecsm::bn254::mul(&p, &k).unwrap());
    let bench = Scene::of(vec![call_with_steps(p, k, rows, r)]).bench();
    let rule = [steps::constraint::X + 3];
    assert!(
        refused_by_constraints(&real(&bench), steps::NAME, &rule),
        "{:?}",
        real(&bench)
    );
    assert!(verdict_under(&bench, (&[], 3), &rule).accepted());
}

/// The less-than witnesses of `row`'s values (as `lenient` makes them).
fn lenient_sub(row: &mut CallRow) {
    let values = [row.px, row.py, row.rx, row.ry, row.k_reduced()];
    for (c, (v, (_, m))) in values.iter().zip(LESS_THAN).enumerate() {
        row.sub[c] = sub_limbs(v, m);
    }
}

// =========================================================================
// The chain's guards and mutants
// =========================================================================

/// ★ A step's round being a byte is a guard the chain implies: a forger's
/// double at round `−1` takes the tuple the drain needs and sends at `−2`;
/// with the round's byte check taken out the bench is still refused on the
/// chain (no row receives below `−1`, and the drain's tuple is left).
#[test]
fn bn_round_byte_check_is_implied() {
    let p = Rng(271).point();
    let k: U256 = [0b1011, 0, 0, 0];
    let call = honest_call(op(p, k));
    let r = call.op.call.r;
    let (extra, _) = bent_step(TS, 0, false, false, &r, &p, &Bend::None);
    let mut extra = extra;
    extra.round = -1;
    let mut scene = Scene::of(vec![call]);
    scene.extra_steps.push(extra);
    let v = real(&scene.bench());
    assert!(!v.accepted());
    scene.step_interactions = without(
        &steps::bus_interactions(),
        range_check_of(steps::cols::ROUND),
    );
    let v = real(&scene.bench());
    assert!(
        v.unanswered.is_empty() && v.broken.is_empty() && !v.left_on(BusId::BnChain).is_empty(),
        "{v:?}"
    );
}

/// ★ The chain binds the call's timestamp (`T` in the tuple): two calls at
/// `T₁` and `T₂` on the same point with different scalars, each call row
/// claiming the other's result. The real tables refuse it on the chain
/// alone; the mutant without `T` in the chain's tuples (the bit tickets
/// keep theirs) takes both wrong results.
fn bn_chain_binds_the_call_time() {
    let mut rng = Rng(281);
    let p = rng.point();
    let (k1, k2) = (rng.scalar(), rng.scalar());
    let a = honest_call(op_at(p, k1, places(0), TS));
    let b = honest_call(op_at(p, k2, places(1), TS + 16));
    let (r1, r2) = (a.op.call.r, b.op.call.r);
    assert_ne!(r1, r2);
    let swap = |c: &Call, r: Affine| -> Call {
        let mut o = c.op;
        o.call.r = r;
        let (q, reduced) = ecsm::bn254::reduce_scalar(&o.call.k);
        Call {
            op: o,
            row: forged_call_row(&o, q, &reduced, &ecsm::bn254::square_mod_p(&p.x)),
            steps: c.steps.clone(),
        }
    };
    let scene = Scene::of(vec![swap(&a, r2), swap(&b, r1)]);
    let v = real(&scene.bench());
    assert!(v.refused_only_on(BusId::BnChain), "{v:?}");
    let mut mutant = Scene::of(vec![swap(&a, r2), swap(&b, r1)]);
    mutant.call_interactions = chain_without(&bus_interactions(), &tuple::T, false);
    mutant.step_interactions = chain_without(&steps::bus_interactions(), &tuple::T, false);
    let v = real(&mutant.bench());
    assert!(v.accepted(), "the mutant takes the swapped results: {v:?}");
    assert_eq!(mutant.written(0), words_of_point(&r2).to_vec());
}

/// ★ The round update and the tickets are bound. Three forgeries the real
/// tables refuse on a bus, each taken by its mutant with a wrong result:
/// - the round update: an extra double after each add, at the add's round
///   (the mutant's add sends `j`, not `j − 1`);
/// - a bit receive: a set bit's add left out (the mutant has no receive for
///   that bit, 3);
/// - the ticket's round: an add moved from a set bit to a clear one (the
///   mutant's tickets name the call only, so any round's ticket pays).
fn bn_round_update_and_tickets_are_bound() {
    let p = Rng(291).point();
    let k: U256 = [0b1100_1011, 0, 0, 0];
    let sched = schedule(&k);
    let truth = ecsm::bn254::mul(&p, &k).unwrap();

    // The round update.
    let mut extra = Vec::new();
    for s in &sched {
        extra.push(*s);
        if s.1 {
            extra.push((s.0, false, false));
        }
    }
    let (rows, r) = forged_chain(TS, &p, &extra, None);
    assert_ne!(r, truth);
    let mut scene = Scene::of(vec![call_with_steps(p, k, rows, r)]);
    assert!(real(&scene.bench()).refused_only_on(BusId::BnChain));
    scene.step_interactions = steps::bus_interactions()
        .into_iter()
        .map(|mut bi| {
            if bi.bus_id == u64::from(BusId::BnChain) && bi.is_sender {
                bi.values[tuple::ROUND] = BusValue::linear(vec![
                    term(1, steps::cols::ROUND),
                    term(1, steps::cols::NEXT),
                    term(1, steps::cols::OP),
                    LinearTerm::Constant(-1),
                ]);
            }
            bi
        })
        .collect();
    assert!(real(&scene.bench()).accepted(), "the round update mutant");

    // A set bit's add left out (bit 3).
    assert!(ecsm::bn254::bit(&k, 3));
    let skipped: Vec<(u8, bool, bool)> = sched
        .iter()
        .copied()
        .filter(|s| !(s.0 == 3 && s.1))
        .map(|s| if s.0 == 3 { (3, false, false) } else { s })
        .collect();
    let (rows, r) = forged_chain(TS, &p, &skipped, None);
    assert_ne!(r, truth);
    let mut scene = Scene::of(vec![call_with_steps(p, k, rows, r)]);
    assert!(real(&scene.bench()).refused_only_on(BusId::BnBit));
    scene.call_interactions = without(&bus_interactions(), |_, bi| {
        bi.bus_id == u64::from(BusId::BnBit)
            && !bi.is_sender
            && bi.values.get(3).and_then(const_of) == Some(3)
    });
    assert!(real(&scene.bench()).accepted(), "the bit receive mutant");

    // An add moved from bit 3 (set) to bit 2 (clear).
    assert!(!ecsm::bn254::bit(&k, 2));
    let moved: Vec<(u8, bool, bool)> = skipped
        .iter()
        .flat_map(|&s| {
            if s.0 == 2 && !s.1 {
                vec![(2, false, true), (2, true, false)]
            } else {
                vec![s]
            }
        })
        .collect();
    let (rows, r) = forged_chain(TS, &p, &moved, None);
    assert_ne!(r, truth);
    let mut scene = Scene::of(vec![call_with_steps(p, k, rows, r)]);
    assert!(real(&scene.bench()).refused_only_on(BusId::BnBit));
    let no_round = |bis: Vec<BusInteraction>| -> Vec<BusInteraction> {
        bis.into_iter()
            .map(|mut bi| {
                if bi.bus_id == u64::from(BusId::BnBit) {
                    bi.values.truncate(3);
                }
                bi
            })
            .collect()
    };
    scene.call_interactions = no_round(bus_interactions());
    scene.step_interactions = no_round(steps::bus_interactions());
    assert!(real(&scene.bench()).accepted(), "the ticket round mutant");
}

/// ★ A chain crosses a table cut: one call's steps split over two step
/// tables (a shard's cut) is accepted whole; a forger who drops the row at
/// the cut is refused on the chain.
#[test]
fn bn_chain_crosses_a_table_cut() {
    let call = honest_call(op(Rng(301).point(), Rng(302).scalar()));
    let n = call.steps.len();
    let mut scene = Scene::of(vec![call.clone()]);
    scene.step_cut = Some(n / 2);
    let bench = scene.bench();
    assert!(
        bench
            .pieces
            .iter()
            .any(|p| p.name == format!("{}_1", steps::NAME))
    );
    assert!(real(&bench).accepted());
    let mut dropped = call;
    dropped.steps.remove(n / 2);
    let mut scene = Scene::of(vec![dropped]);
    scene.step_cut = Some(n / 2);
    assert!(
        real(&scene.bench()).refused_only_on(BusId::BnChain) || {
            let v = real(&scene.bench());
            !v.left_on(BusId::BnChain).is_empty() && v.broken.is_empty() && v.unanswered.is_empty()
        }
    );
}

// =========================================================================
// The scalar's mutants
// =========================================================================

/// ★ The scalar's modulus, its bound and the borrow are bound, each by a
/// forgery the real call row refuses and a constants mutant takes:
/// - the reduction by `p` in place of `r`: `K = p + 5` read as `q = 1`, `k
///   = 5`, the call writes `[5]P` (truly `[p + 5 − r]P`);
/// - the bound `k < p` in place of `k < r`: forged call 2 (`K = r + 2`
///   unreduced, the last add's slope free);
/// - the last borrow free (a bit, not `MU`): forged call 3 (`R + p`);
/// - the reduction's top carry: `K = 7` read as `q = 5`, `k = 7 + 2^256 −
///   5r` (every equation holds but the top one, which leaves `2^16·1`): the
///   mutant without the top equation writes `[k]P`, not `[7]P`.
fn bn_scalar_modulus_bound_and_borrow_are_bound() {
    let p = Rng(311).point();
    // The reduction by p.
    let k = words(&(pb() + 5u32));
    let five: U256 = [5, 0, 0, 0];
    let (rows, r) = forged_chain(TS, &p, &schedule(&five), None);
    assert_ne!(r, ecsm::bn254::mul(&p, &k).unwrap());
    let o = op_with(p, k, r);
    let mut row = forged_call_row(&o, 1, &five, &ecsm::bn254::square_mod_p(&p.x));
    // The carries of K = 1·p + 5 (what the mutant's reduction reads).
    let mut c = 0i64;
    let k_limbs = row.k_reduced();
    for i in 0..LIMBS {
        let t = P_LIMBS[i] as i64 + k_limbs[i] + c - row.k[i];
        assert_eq!(t.rem_euclid(1 << 16), 0);
        c = t.div_euclid(1 << 16);
        if i < CARRIES {
            row.kc[i] = c;
        }
    }
    assert_eq!(c, 0);
    let bench = Scene::of(vec![Call {
        op: o,
        row,
        steps: rows,
    }])
    .bench();
    let reduction = span(constraint::REDUCTION, LIMBS);
    assert!(
        refused_by_constraints(&real(&bench), NAME, &reduction),
        "{:?}",
        real(&bench)
    );
    let by_p = CallConstants {
        reduction: P_LIMBS,
        ..CallConstants::REAL
    };
    assert!(
        verdict_with(&bench, &[], by_p, &[]).accepted(),
        "reduced by p"
    );

    // The bound k < p: forged call 2.
    let k = words(&(rb() + 2u32));
    let sched = schedule(&k);
    let last = sched.len() - 1;
    let (rows, r) = forged_chain(TS, &p, &sched, Some((last, BigUint::from(7u32))));
    let o = op_with(p, k, r);
    let mut row = forged_call_row(&o, 0, &k, &ecsm::bn254::square_mod_p(&p.x));
    // k's slack against p (what the mutant's chain reads).
    row.sub[4] = sub_limbs(&row.k_reduced(), &ecsm::bn254::P);
    let bench = Scene::of(vec![Call {
        op: o,
        row,
        steps: rows,
    }])
    .bench();
    let k_chain = span(constraint::LESS_THAN + 32, 8);
    assert!(
        refused_by_constraints(&real(&bench), NAME, &k_chain),
        "{:?}",
        real(&bench)
    );
    let below_p = CallConstants {
        bounds: [P_LIMBS; 5],
        ..CallConstants::REAL
    };
    assert!(verdict_with(&bench, &[], below_p, &[]).accepted(), "k < p");

    // The last borrow free: forged call 3 on x.
    let o = op(Rng(312).point(), Rng(313).scalar());
    let mut call = honest_call(o);
    let mut forged = o.call.r;
    forged.x = words(&(big(&forged.x) + pb()));
    let last = call.steps.len() - 1;
    call.steps[last].rx = limbs(&forged.x);
    call.steps[last].fill_witness().unwrap();
    call.op.call.r = forged;
    call.row.rx = limbs(&forged.x);
    lenient(&mut call.row);
    let bench = Scene::of(vec![call]).bench();
    assert!(!real(&bench).accepted());
    let free = CallConstants {
        last_borrow_is_mu: false,
        ..CallConstants::REAL
    };
    assert!(
        verdict_with(&bench, &[], free, &[]).accepted(),
        "free borrow"
    );

    // The top carry: K = 7, q = 5, k = 7 + 2^256 − 5r.
    let seven: U256 = [7, 0, 0, 0];
    let k_big = BigUint::from(7u32) + (BigUint::one() << 256u32) - rb() * 5u32;
    assert!(k_big < rb());
    let kw = words(&k_big);
    let (rows, r) = forged_chain(TS, &p, &schedule(&kw), None);
    assert_ne!(r, ecsm::bn254::mul(&p, &seven).unwrap());
    let o = op_with(p, seven, r);
    let row = forged_call_row(&o, 5, &kw, &ecsm::bn254::square_mod_p(&p.x));
    let (kc, _) = row.reduction_carries();
    assert!(kc.iter().all(|c| (0..256).contains(c)));
    let bench = Scene::of(vec![Call {
        op: o,
        row,
        steps: rows,
    }])
    .bench();
    let top = [constraint::REDUCTION + LIMBS - 1];
    assert!(
        refused_by_constraints(&real(&bench), NAME, &top),
        "{:?}",
        real(&bench)
    );
    assert!(
        verdict_under(&bench, (&top, 3), &[]).accepted(),
        "top carry"
    );
}

// =========================================================================
// The op mix, k = 1 off the curve, boundary scalars
// =========================================================================

/// ★ The `x` identity's op mix is bound: an add whose `x` is `m² − 2a` (the
/// double's rule, wrong for an add: `m² − a − g`), its `y` re-solved, is
/// refused by the `x` identity alone; the mutant whose `x` identity reads
/// every row as a double takes the wrong result.
fn bn_op_mix_is_bound() {
    let p = Rng(321).point();
    let k: U256 = [0b1011_0101, 0, 0, 0];
    let sched = schedule(&k);
    let mut a = p;
    let mut rows = Vec::new();
    for &(round, add, next) in &sched {
        let bend = if add {
            let m = ratio(int(&p.y) - int(&a.y), int(&p.x) - int(&a.x));
            let mi = BigInt::from(m);
            Bend::X(modp(&mi * &mi - BigInt::from(2) * int(&a.x)))
        } else {
            Bend::None
        };
        let (mut row, next_a) = bent_step(TS, round, add, next, &a, &p, &bend);
        if add {
            // The x witness for the double's rule (what the mutant reads):
            // terms() at op = 0 is m² − 2a − x.
            let mut as_double = row.clone();
            as_double.op = 0;
            let solved = solve(&as_double.terms()[1]).expect("m² − 2a − x holds");
            (row.q[1], row.c[1]) = (solved.q, solved.carries);
        }
        rows.push(row);
        a = next_a;
    }
    assert_ne!(a, ecsm::bn254::mul(&p, &k).unwrap());
    let bench = Scene::of(vec![call_with_steps(p, k, rows, a)]).bench();
    let x_identity = span(steps::constraint::X, PAIRS);
    assert!(
        refused_by_constraints(&real(&bench), steps::NAME, &x_identity),
        "{:?}",
        real(&bench)
    );
    STEP_OP_MIX.with(|m| *m.borrow_mut() = true);
    let v = real(&bench);
    STEP_OP_MIX.with(|m| *m.borrow_mut() = false);
    assert!(v.accepted(), "the op-mix mutant: {v:?}");
}

/// ★ With `k = 1` the call row's curve identity is the only check of the
/// point (no step reads it): `P = (1, 1)`, `K = 1`, `R = P` is refused by
/// `y² − xU − 3` alone, and the mutant without it takes a call the executor
/// refuses.
fn bn_k_one_still_checks_the_curve() {
    let p = Affine {
        x: [1, 0, 0, 0],
        y: [1, 0, 0, 0],
    };
    let one: U256 = [1, 0, 0, 0];
    assert!(ecsm::bn254::check_call(&p, &one).is_err());
    let o = op_with(p, one, p);
    let row = forged_call_row(&o, 0, &one, &ecsm::bn254::square_mod_p(&p.x));
    let bench = Scene::of(vec![Call {
        op: o,
        row,
        steps: vec![],
    }])
    .bench();
    let curve_y = span(constraint::CURVE_Y, PAIRS);
    assert!(
        refused_by_constraints(&real(&bench), NAME, &curve_y),
        "{:?}",
        real(&bench)
    );
    assert!(verdict_under(&bench, (&curve_y, 3), &[]).accepted());
}

/// ★ The boundary scalars are proven: `q·r ± 1` (`q = 1…5`), `r − 1`, `r −
/// 2` (near the order: the most and the last adds), `2^252`, `2^253` and
/// `2^253 + 2^252` (bits 252 and 253 on top, repeated doubles), `K = 2` and
/// `3` (one and two step rows), on `P` and `−P`: every row holds, and the
/// calls are accepted together on one bench.
#[test]
fn bn_boundary_scalars_are_proven() {
    let p = Rng(331).point();
    let neg = Affine {
        x: p.x,
        y: words(&(pb() - big(&p.y))),
    };
    let mut scalars: Vec<BigUint> = Vec::new();
    for q in 1..=5u32 {
        scalars.push(rb() * q - 1u32);
        scalars.push(rb() * q + 1u32);
    }
    scalars.push(rb() - 1u32);
    scalars.push(rb() - 2u32);
    scalars.push(BigUint::one() << 252u32);
    scalars.push(BigUint::one() << 253u32);
    scalars.push((BigUint::one() << 253u32) + (BigUint::one() << 252u32));
    scalars.push(BigUint::from(2u32));
    scalars.push(BigUint::from(3u32));
    let calls = bus_interactions();
    let step_calls = steps::bus_interactions();
    let mut ops = Vec::new();
    for (i, k) in scalars.iter().enumerate() {
        let base = if i % 2 == 0 { p } else { neg };
        let o = op_at(base, words(k), places(i as u64), TS + 16 * i as u64);
        let (row, steps_) = call_rows(&o).expect("a boundary call");
        assert_eq!(call_refusal(&call_row_values(&row), &[], 3, &calls), None);
        for s in &steps_ {
            assert_eq!(step_refusal(&step_row_values(s), &[], &step_calls), None);
        }
        ops.push(o);
    }
    let v = real(&honest_scene(ops).bench());
    assert!(v.accepted(), "{v:?}");
}

// =========================================================================
// Memory: aliases, the address bound, the operation register
// =========================================================================

/// ★ The table reads before it writes, as the executor does
/// (`bn_aliases_read_before_write`): for each overlap of the executor's
/// test (the result over the point, over the scalar, partly over either in
/// both directions, the scalar inside the point, all three at one place),
/// the bench is accepted and memory ends with the words the executor's
/// memory holds.
#[test]
fn bn_aliases_read_before_write_on_the_bench() {
    use executor::vm::memory::Memory;
    let mut rng = Rng(341);
    let p = rng.point();
    let k = rng.scalar();
    let cases: &[(u64, u64, u64)] = &[
        (0, 0, 0x100),
        (0x100, 0, 0x100),
        (0x0f8, 0, 0x100),
        (0x108, 0, 0x100),
        (0x200, 0, 0),
        (0x200, 0, 0x20),
        (0, 0, 0),
        (0x28, 0, 0x100),
        (0, 0x18, 0x100),
    ];
    let mut took = 0;
    for &(d, pa, ka) in cases {
        let (dst, pp, kp) = (DATA + d, DATA + pa, DATA + ka);
        let mut memory = Memory::default();
        for w in 0..96u64 {
            memory.store_doubleword(DATA + 8 * w, NOISE).unwrap();
        }
        for (i, w) in k.iter().enumerate() {
            memory.store_doubleword(kp + 8 * i as u64, *w).unwrap();
        }
        for (i, w) in words_of_point(&p).iter().enumerate() {
            memory.store_doubleword(pp + 8 * i as u64, *w).unwrap();
        }
        let read = |m: &Memory, at: u64, n: usize| -> Vec<u64> {
            (0..n)
                .map(|i| m.load_doubleword(at + 8 * i as u64).unwrap())
                .collect()
        };
        let read_p = executor::bn254::point_of_words(&read(&memory, pp, 8).try_into().unwrap());
        let read_k: U256 = read(&memory, kp, 4).try_into().unwrap();
        let before: HashMap<u64, u64> = (0..96u64)
            .map(|w| (DATA + 8 * w, memory.load_doubleword(DATA + 8 * w).unwrap()))
            .collect();
        if executor::bn254::run_call(&mut memory, dst, pp, kp, 1).is_err() {
            continue;
        }
        took += 1;
        let o = op_at(read_p, read_k, [dst, pp, kp], TS);
        let mut scene = honest_scene(vec![o]);
        scene.pages = data_pages(&[(DATA, (0..96u64).map(|w| before[&(DATA + 8 * w)]).collect())]);
        let v = real(&scene.bench());
        assert!(v.accepted(), "dst {d:#x} p {pa:#x} k {ka:#x}: {v:?}");
        for (key, word) in scene.final_words() {
            assert_eq!(
                memory.load_doubleword(key).unwrap(),
                word,
                "dst {d:#x} p {pa:#x} k {ka:#x} at {key:#x}"
            );
        }
    }
    assert!(took >= 8, "{took}");
}

/// ★ The table's address bound is each operand's last word: with the last
/// word's message of an operand taken out (the bound relaxed by eight
/// bytes), the first start the executor refuses past a `2^32` boundary
/// (its last word on the boundary) is taken. (The executor's side: a bound
/// relaxed there would run a call the table refuses, which
/// `bn_table_accepts_exactly_what_executor_accepts` compares at every
/// start.)
#[test]
fn bn_address_bound_relaxed_by_eight_bytes_is_taken() {
    use executor::vm::memory::Memory;
    let p = Rng(351).point();
    let k: U256 = [5, 0, 0, 0];
    let boundary = 1u64 << 32;
    for (which, size, last_col) in [
        (0usize, 64u64, cols::RY + 12),
        (1, 64, cols::PY + 12),
        (2, 32, cols::K + 12),
    ] {
        let start = boundary - size + 8;
        let mut places = [boundary - 0x400, boundary - 0x300, boundary - 0x200];
        places[which] = start;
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
        assert!(
            executor::bn254::run_call(&mut memory, places[0], places[1], places[2], 1).is_err(),
            "operand {which}"
        );
        let o = op_at(p, k, places, TS);
        let mut scene = honest_scene(vec![o]);
        assert!(!real(&scene.bench()).accepted(), "operand {which}");
        scene.call_interactions = without(&bus_interactions(), |_, bi| {
            bi.bus_id == u64::from(BusId::MemWordMsg)
                && bi.values.iter().any(|v| matches!(v, BusValue::Linear(t) if t.iter().any(|t| matches!(t, LinearTerm::Column { column, .. } if *column == last_col))))
        });
        let v = real(&scene.bench());
        assert!(v.accepted(), "operand {which} relaxed: {v:?}");
    }
}

/// ★ The operation register is read whole (`bn_raw_bad_op_is_refused`): x13
/// holding 2 (no operation), `1 + 2^32` (high bits set) or 0 (an add) is
/// refused on the register bus alone.
fn bn_raw_bad_op_is_refused() {
    let call = honest_call(op(Rng(361).point(), Rng(362).scalar()));
    for bad in [0u64, 2, 1 + (1 << 32), u64::MAX] {
        let mut scene = Scene::of(vec![call.clone()]);
        scene.op_register = bad;
        let v = real(&scene.bench());
        assert!(v.refused_only_on(BusId::Memw), "x13 = {bad:#x}: {v:?}");
    }
}

/// ★ One call row an ECALL (`bn_two_call_rows_for_one_ecall_refused`): two
/// calls at one timestamp, each with its own point, scalar, places, steps and
/// memory (every bus of theirs balanced), against one ECALL the CPU makes
/// there, are refused on the `Ecall` bus alone. The control: with the CPU
/// making the call twice at that timestamp (which one instruction cannot), the
/// same rows are taken.
fn bn_two_call_rows_for_one_ecall_refused() {
    let mut rng = Rng(371);
    let first = op_at(rng.point(), rng.scalar(), places(0), TS);
    let second = op_at(rng.point(), rng.scalar(), places(1), TS);
    let mut scene = honest_scene(vec![first, second]);
    scene.cpu_calls = Some(vec![TS]);
    let v = real(&scene.bench());
    assert!(v.refused_only_on(BusId::Ecall), "{v:?}");
    scene.cpu_calls = Some(vec![TS, TS]);
    let v = real(&scene.bench());
    assert!(v.accepted(), "{v:?}");
}

// =========================================================================
// The word format's census
// =========================================================================

/// Honest call rows (`k = 1` among them) for the word format's census.
pub(in crate::tables) fn census_rows() -> Vec<Vec<FE>> {
    honest_ops(6)
        .iter()
        .map(|o| call_row_values(&CallRow::honest(o).expect("an honest call")))
        .collect()
}

/// Honest step rows (doubles, asking for an add or not, and adds).
pub(in crate::tables) fn step_census_rows() -> Vec<Vec<FE>> {
    let (_, steps) = call_rows(&op(G, [0b1011_0101, 0, 0, 0])).expect("an honest call");
    steps.iter().map(step_row_values).collect()
}

/// The call table's constraints on one row.
pub(in crate::tables) fn call_constraints(row: &[FE]) -> Vec<FE> {
    constraint_values(&Bn254Constraints, row)
}

/// The step table's constraints on one row.
pub(in crate::tables) fn step_constraints(row: &[FE]) -> Vec<FE> {
    constraint_values(&Bn254StepConstraints, row)
}

/// ★ A padding row cannot move a ticket (the scalar bits' rules are
/// load-bearing on the bus). An honest call row for `k` (bit `a` set, bit `b`
/// clear, its top bit above both) whose steps follow `k' = k − 2^a + 2^b` (an
/// add at round `b`, none at round `a`) and drain `[k']P`; beside it a padding
/// call row (`MU = 0`) at the same timestamp with bit `b` at 1 and bit `a` at
/// −1, its `K` and its `k < r` slack the limbs those bits make (every other
/// cell 0). The padding row's constraints all hold but `K_BIT + a`: the
/// padding rule reads `(1 − 1)·1 = 0`, the reduction and the slack chain read
/// the same limbs on both sides, the curve identities and lookups are at `MU
/// = 0`. On the bit bus it takes the forged step's ticket for round `b` and
/// pays the call row's receive for bit `a` (a receive at −1). So the real
/// tables refuse it by `K_BIT + a` alone, and the mutant without that one
/// rule writes `[k']P`. Shown for two pairs of rounds, one inside a limb and
/// one across limbs.
fn bn_padding_row_cannot_move_a_ticket() {
    let p = Rng(381).point();
    for (a, b) in [(5usize, 3usize), (20, 3)] {
        let mut k: U256 = [(1 << 24) | 0b1011_0110_1001, 0, 0, 0];
        k[0] |= 1 << a;
        k[0] &= !(1 << b);
        let mut moved = k;
        moved[0] = moved[0] - (1 << a) + (1 << b);
        let (rows, r) = forged_chain(TS, &p, &schedule(&moved), None);
        assert_eq!(r, ecsm::bn254::mul(&p, &moved).unwrap());
        assert_ne!(r, ecsm::bn254::mul(&p, &k).unwrap(), "a wrong result");
        let call = call_with_steps(p, k, rows, r);
        let mut pad = call.row.clone();
        pad.mu = 0;
        pad.h = 0;
        pad.addr_r = 0;
        pad.addr_p = 0;
        pad.addr_k = 0;
        for v in [
            &mut pad.px,
            &mut pad.py,
            &mut pad.rx,
            &mut pad.ry,
            &mut pad.u,
        ] {
            *v = [0; LIMBS];
        }
        pad.kbits = [0; K_BITS];
        pad.kbits[b] = 1;
        pad.kbits[a] = -1;
        pad.k = pad.k_reduced();
        pad.qbits = [0; 3];
        pad.kc = [0; CARRIES];
        pad.sub = [[0; LIMBS]; 5];
        pad.sub[4] = pad.k_reduced();
        (pad.qx, pad.qy, pad.cx, pad.cy) = (
            [0; QUOTIENT_LIMBS],
            [0; QUOTIENT_LIMBS],
            [0; CARRIES],
            [0; CARRIES],
        );
        assert_eq!(pad.timestamp, TS);
        let mut scene = Scene::of(vec![call]);
        scene.extra_rows.push(pad);
        let bench = scene.bench();
        let rule = [constraint::K_BIT + a];
        assert!(
            refused_by_constraints(&real(&bench), NAME, &rule),
            "rounds {a} to {b}: {:?}",
            real(&bench)
        );
        let m = verdict_under(&bench, (&rule, 3), &[]);
        assert!(
            m.accepted(),
            "rounds {a} to {b}: the mutant takes it: {m:?}"
        );
        assert_eq!(scene.written(0), words_of_point(&r).to_vec());
    }
}

/// A result that is not `[K]P` is refused where the call's rows are made: a
/// call with no step by the call table's generator, a call with steps by the
/// step tables' (its ladder ends elsewhere), so a block's two tables, built
/// from the same calls, refuse both; an honest pair builds.
fn bn_a_wrong_result_is_refused_where_its_rows_are_made() {
    use crate::tables::trace_builder::bn254_call_tables;
    let g2 = ecsm::bn254::mul(&G, &[2, 0, 0, 0]).expect("[2]G");
    let g46 = ecsm::bn254::mul(&G, &[46, 0, 0, 0]).expect("[46]G");
    let blocks = |ops: &[Bn254Operation]| {
        bn254_call_tables(ops, 1 << 10, false, TraceForm::Wide).map(|_| ())
    };
    // K = 1: no step, and the call table's generator refuses.
    let one = op_with(G, [1, 0, 0, 0], g2);
    let why = try_call_rows(std::slice::from_ref(&one)).expect_err("R = P for K = 1");
    assert!(why.contains("the result is not P"), "{why}");
    assert!(blocks(&[one]).is_err());
    // K = 45: the call row alone holds no product; its steps refuse it.
    let many = op_with(G, [45, 0, 0, 0], g46);
    assert!(try_call_rows(std::slice::from_ref(&many)).is_ok());
    let starts = steps::step_starts(std::slice::from_ref(&many));
    let why = steps::try_generate_steps_trace_as(
        std::slice::from_ref(&many),
        &starts,
        (0, starts[1]),
        16,
        TraceForm::Wide,
    )
    .expect_err("the ladder ends at [45]G");
    assert!(why.contains("the result is not the ladder's"), "{why}");
    let why = blocks(&[many]).expect_err("the block's tables refuse it");
    assert!(
        why.to_string().contains("the result is not the ladder's"),
        "{why}"
    );
    // The honest calls build.
    let g45 = ecsm::bn254::mul(&G, &[45, 0, 0, 0]).expect("[45]G");
    blocks(&[op_with(G, [1, 0, 0, 0], G), op_with(G, [45, 0, 0, 0], g45)]).expect("honest calls");
}

// ---- a measurement ----

/// One step table's cut at 2^16, 2^17 and 2^18 rows, and one full call table
/// (2^16 calls), made as the finish's job makes them, on one thread, with
/// dense scalars: the calls' ladders and rows, the lookups counted into a
/// plane, then the trace written at 8 bytes a cell and packed. A box
/// measurement, not a check: it prints each part's seconds.
#[test]
#[ignore = "box measurement: prints seconds, checks nothing"]
fn bn_measure_one_cut_of_each_table() {
    use crate::tables::bitwise::BitwisePlane;
    use std::time::Instant;

    fn count<R>(rows: &[R], ops: impl Fn(&R) -> Vec<BitwiseOperation>) -> (f64, u64) {
        let t = Instant::now();
        let mut plane = BitwisePlane::new();
        let mut n = 0u64;
        for row in rows {
            for op in ops(row) {
                plane.bump_n(op, 1);
                n += 1;
            }
        }
        std::hint::black_box(&plane);
        (t.elapsed().as_secs_f64(), n)
    }

    let mut rng = Rng(0x5eed_cafe);
    let mut ops: Vec<Bn254Operation> = Vec::new();
    for log in [16usize, 17, 18] {
        let rows = 1usize << log;
        while steps::step_starts(&ops).last().copied().unwrap_or(0) < rows {
            let i = ops.len() as u64;
            ops.push(op_at(rng.point(), rng.scalar(), places(i), TS + 16 * i));
        }
        let starts = steps::step_starts(&ops);
        let calls = starts.iter().filter(|&&s| s < rows).count();
        let t = Instant::now();
        let made = steps::step_rows_in(&ops, &starts, 0, rows).expect("honest calls");
        let ladders = t.elapsed().as_secs_f64();
        let (lookups, n) = count(&made, steps::row_bitwise_ops);
        let t = Instant::now();
        drop(std::hint::black_box(steps::generate_step_rows(
            &made,
            rows,
            TraceForm::Wide,
        )));
        let wide = t.elapsed().as_secs_f64();
        let t = Instant::now();
        drop(std::hint::black_box(steps::generate_step_rows(
            &made,
            rows,
            TraceForm::Narrow,
        )));
        let narrow = t.elapsed().as_secs_f64();
        eprintln!(
            "BN254 STEP CUT 2^{log}: {calls} calls · ladders and rows {ladders:.3} s · \
             {n} lookups counted {lookups:.3} s · written {wide:.3} s (8 bytes a cell, \
             {:.0} MiB) · packed {narrow:.3} s",
            (rows * steps::cols::NUM_COLUMNS * 8) as f64 / (1u64 << 20) as f64
        );
    }
    let calls = 1usize << 16;
    while ops.len() < calls {
        let i = ops.len() as u64;
        ops.push(op_at(rng.point(), rng.scalar(), places(i), TS + 16 * i));
    }
    let t = Instant::now();
    let made = try_call_rows(&ops[..calls]).expect("honest calls");
    let witnesses = t.elapsed().as_secs_f64();
    let (lookups, n) = count(&made, row_bitwise_ops);
    let t = Instant::now();
    drop(std::hint::black_box(generate_call_rows(
        &made,
        calls,
        TraceForm::Wide,
    )));
    let wide = t.elapsed().as_secs_f64();
    let t = Instant::now();
    drop(std::hint::black_box(generate_call_rows(
        &made,
        calls,
        TraceForm::Narrow,
    )));
    let narrow = t.elapsed().as_secs_f64();
    eprintln!(
        "BN254 CALL TABLE 2^16: rows {witnesses:.3} s · {n} lookups counted {lookups:.3} s · \
         written {wide:.3} s (8 bytes a cell, {:.0} MiB) · packed {narrow:.3} s",
        (calls * cols::NUM_COLUMNS * 8) as f64 / (1u64 << 20) as f64
    );
}

/// Each BN254 table forgery is refused. One case per forgery above (its doc comment says
/// which check refuses it); a failure names every case that failed.
#[test]
fn bn254_forgeries_are_refused() {
    crate::tables::run_cases!(
        bn_off_curve_order_three_point_is_refused,
        bn_unreduced_scalar_r_plus_two_is_refused,
        bn_result_plus_p_is_refused,
        bn_flags_are_bits,
        bn_raw_zero_residue_is_refused,
        bn_abi_words_and_registers_are_bound,
        bn_chain_binds_time_base_acc_both_coordinates,
        bn_step_base_cannot_change_mid_chain,
        bn_chain_cannot_skip_or_repeat_a_round,
        bn_point_is_canonical_and_on_the_curve,
        bn_step_relations_are_each_load_bearing,
        bn_intermediate_infinity_is_refused,
        bn_mul_mu_is_a_bit,
        bn_step_mu_is_a_bit,
        bn_every_scalar_bit_rule_is_its_own,
        bn_q_below_six_refused_by_the_reduction_alone,
        bn_every_range_checked_cell_is_its_own,
        bn_junk_witnesses_are_refused_by_their_checks,
        bn_each_pair_equation_is_load_bearing,
        bn_chain_binds_the_call_time,
        bn_round_update_and_tickets_are_bound,
        bn_scalar_modulus_bound_and_borrow_are_bound,
        bn_op_mix_is_bound,
        bn_k_one_still_checks_the_curve,
        bn_raw_bad_op_is_refused,
        bn_two_call_rows_for_one_ecall_refused,
        bn_padding_row_cannot_move_a_ticket,
        bn_a_wrong_result_is_refused_where_its_rows_are_made,
    );
}
