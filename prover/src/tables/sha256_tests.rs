//! ★ SHA256 (`tables::sha256`) and its round, schedule and constant tables on
//! hand-built traces with no proof, on the word format's bench
//! (`tables::word_memory_tests`): the pages, MEMW_W, the four SHA-256 tables,
//! a stand-in CPU (its calls the verifier's) and a stand-in register file
//! (its values the verifier's).
//!
//! An honest call, chained calls and overlapping operands are accepted. Each
//! forgery is a malicious prover's edit of an honest bench; each one a check
//! refuses also runs with that one check taken out (a mutant), and is then
//! accepted, so the check is what refuses it.
//!
//! The bench answers `BYTE_ALU` lookups (AND and XOR) and the range checks by
//! value, as BITWISE's preprocessed rows do; every other bus must balance.

use std::collections::HashMap;

use stark::lookup::{BusInteraction, BusValue, Multiplicity};

use super::gpack::TraceForm;
use super::memw_w::{self, MemwWordConstraints, MemwWordRow, MessageKind, cols as mw};
use super::page::{DEFAULT_PAGE_SIZE, PageConfig};
use super::page_w::{self, FinalWordMap, FinalWordState, cols as pw};
use super::sha256::{self, Operation};
use super::types::{BusId, FE, alu_op};
use super::word_memory::{WORD_BYTES, column};
use super::word_memory_tests::{
    Bench, P, Piece, Table, Verdict, census_table, constraint_values, multiplicity, page_name,
    page_piece, sha256_constraints as core_constraints, table, verdict,
};
use super::{sha256_k, sha256_round, sha256_schedule};
use executor::vm::instruction::execution::SHA256_SYSCALL_NUMBER;

// ---- the tables' constraints, honest and mutant ----

/// The core's constraints with indices `range` taken out.
fn core_without(row: &[FE], range: std::ops::Range<usize>) -> Vec<FE> {
    let mut v = core_constraints(row);
    for k in range {
        v[k] = FE::zero();
    }
    v
}

/// Mutant: the eight carries' bit checks taken out.
fn core_without_carry_bits(row: &[FE]) -> Vec<FE> {
    core_without(row, 0..8)
}

/// Mutant: `MU`'s bit check taken out.
fn core_without_mu_bit(row: &[FE]) -> Vec<FE> {
    core_without(row, 8..9)
}

/// Mutant: the eight feed-forward identities taken out.
fn core_without_feed_forward(row: &[FE]) -> Vec<FE> {
    core_without(row, 9..17)
}

fn round_constraints(row: &[FE]) -> Vec<FE> {
    constraint_values(&sha256_round::Constraints, row)
}

fn schedule_constraints(row: &[FE]) -> Vec<FE> {
    constraint_values(&sha256_schedule::Constraints, row)
}

fn memw_w_constraints(row: &[FE]) -> Vec<FE> {
    constraint_values(&MemwWordConstraints, row)
}

// ---- memory and calls ----

const TS: u64 = 40;
/// The data page: its bytes are [`data`].
const DATA: u64 = 0x40000;
/// The stack page's base: its low address word ends at `2^32`.
const STACK: u64 = 0xFFFF_FFFF_FFFC_0000;
/// A page whose low address word also ends at `2^32`, far below the top of
/// the address space (its high word 1).
const MID: u64 = 0x0000_0001_FFFC_0000;
const STATE: u64 = DATA + 0x100;
const BLOCK: u64 = DATA + 0x200;

fn data() -> Vec<u8> {
    (0..4096u32).map(|i| (i * 37 + 11) as u8).collect()
}

fn pages() -> Vec<PageConfig> {
    pages_with(data())
}

/// The bench's pages with `data` as the data page's bytes.
fn pages_with(data: Vec<u8>) -> Vec<PageConfig> {
    vec![
        PageConfig::zero_init(0),
        PageConfig::with_data(DATA, data),
        PageConfig::zero_init(MID),
        PageConfig::zero_init(STACK),
    ]
}

/// The page holding `address`, if any.
fn page_of(pages: &[PageConfig], address: u64) -> Option<&PageConfig> {
    pages.iter().find(|p| {
        address
            .checked_sub(p.page_base)
            .is_some_and(|d| d < DEFAULT_PAGE_SIZE as u64)
    })
}

/// A call as the verifier's stand-ins know it: its timestamp and the two
/// registers' values.
#[derive(Clone, Copy, Debug)]
struct Call {
    ts: u64,
    state: u64,
    block: u64,
}

/// Memory's bytes before any call, then as `ops` leave them.
struct Memory {
    written: HashMap<u64, u8>,
    data: Vec<u8>,
}

impl Memory {
    fn new() -> Self {
        Self::with(data())
    }

    fn with(data: Vec<u8>) -> Self {
        Self {
            written: HashMap::new(),
            data,
        }
    }

    fn byte(&self, address: u64) -> u8 {
        if let Some(&b) = self.written.get(&address) {
            return b;
        }
        match address.checked_sub(DATA) {
            Some(d) if d < self.data.len() as u64 => self.data[d as usize],
            _ => 0,
        }
    }

    fn bytes<const N: usize>(&self, address: u64) -> [u8; N] {
        std::array::from_fn(|i| self.byte(address.wrapping_add(i as u64)))
    }

    /// The honest operation of `call` on this memory, its result then
    /// written.
    fn run(&mut self, call: Call) -> Operation {
        let op = Operation {
            timestamp: call.ts,
            state_addr: call.state,
            message_addr: call.block,
            state: self.bytes(call.state),
            message: self.bytes(call.block),
        };
        for (i, b) in op.result().into_iter().enumerate() {
            self.written.insert(call.state.wrapping_add(i as u64), b);
        }
        op
    }
}

fn honest_ops(calls: &[Call]) -> Vec<Operation> {
    let mut m = Memory::new();
    calls.iter().map(|&c| m.run(c)).collect()
}

/// The four SHA-256 tables of a bench, as a forger may edit them.
#[derive(Clone)]
struct Tables {
    core: Table,
    round: Table,
    schedule: Table,
    k: Table,
}

fn tables_of(ops: &[Operation]) -> Tables {
    Tables {
        core: sha256::generate(ops),
        round: sha256_round::generate(ops),
        schedule: sha256_schedule::generate(ops),
        k: sha256_k::generate(ops.len()),
    }
}

/// A message on `MemWordMsg`: `(kind, key_lo, key_hi, timestamp, old, new)`
/// (a write's old is memory's).
type Message = (MessageKind, u64, u64, u64, u64, u64);

/// The word messages `interactions` send from every row of `core`.
fn messages(core: &Table, interactions: &[BusInteraction]) -> Vec<Message> {
    let mut out = Vec::new();
    for r in 0..core.num_rows() {
        let g = |c: usize| *core.get_main(r, c);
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
            out.push(if v[0] == 1 {
                (MessageKind::Write, v[1], v[2], v[3], 0, word(v[4], v[5]))
            } else {
                (
                    MessageKind::Access,
                    v[1],
                    v[2],
                    v[3],
                    word(v[4], v[5]),
                    word(v[6], v[7]),
                )
            });
        }
    }
    out
}

/// `(STEP_0, STEP_1)` of `timestamp − old_timestamp − 1` as field elements:
/// the limbs when it is a step, else the field value in the low limb.
fn step_columns(old_ts: u64, ts: u64) -> (FE, FE) {
    if old_ts < ts && ts - old_ts - 1 < 1 << 32 {
        let s = ts - old_ts - 1;
        (FE::from(s & 0xFFFF), FE::from(s >> 16))
    } else {
        (FE::from(ts) - FE::from(old_ts) - FE::one(), FE::zero())
    }
}

/// The bench of `tables` against `calls`, the core sending `interactions`
/// and checked by `constraints`: the core's word messages replayed on the
/// pages (a key that is not an aligned word of a page starts from the
/// message's own old word at 0), PAGE_W's finals, the CPU's calls and the
/// register file's reads of x10 and x11 at each call's timestamp.
fn bench_of(
    calls: &[Call],
    tables: Tables,
    interactions: Vec<BusInteraction>,
    constraints: fn(&[FE]) -> Vec<FE>,
) -> Bench {
    bench_on(data(), calls, tables, interactions, constraints)
}

/// [`bench_of`] with `data` as the data page's bytes.
fn bench_on(
    data: Vec<u8>,
    calls: &[Call],
    tables: Tables,
    interactions: Vec<BusInteraction>,
    constraints: fn(&[FE]) -> Vec<FE>,
) -> Bench {
    let pages = pages_with(data);
    let mut msgs = messages(&tables.core, &interactions);
    msgs.sort_by_key(|m| m.3);
    let mut state: HashMap<(u64, u64), (u64, u64)> = HashMap::new();
    let mut rows = Vec::new();
    let mut keys = Vec::new();
    for (kind, lo, hi, ts, old, new) in msgs {
        let address = (lo < 1 << 32).then_some(lo | hi << 32);
        let minted =
            address.filter(|a| a.is_multiple_of(WORD_BYTES) && page_of(&pages, *a).is_some());
        let (cur, cur_ts) = *state.entry((lo, hi)).or_insert_with(|| match minted {
            Some(a) => {
                let page = page_of(&pages, a).expect("a page");
                (
                    page_w::init_word(page, ((a - page.page_base) / WORD_BYTES) as usize),
                    0,
                )
            }
            None => (old, 0),
        });
        let old = if kind == MessageKind::Write { cur } else { old };
        let row = MemwWordRow::new(kind, 0, ts.max(1), ts.max(1) - 1, old, new)
            .expect("a placeholder access");
        rows.push(row);
        keys.push((lo, hi, step_columns(cur_ts, ts), ts));
        state.insert((lo, hi), (new, ts));
    }
    let finals: FinalWordMap = state
        .into_iter()
        .filter_map(|((lo, hi), (value, timestamp))| {
            let a = (lo < 1 << 32).then_some(lo | hi << 32)?;
            (a.is_multiple_of(WORD_BYTES) && page_of(&pages, a).is_some())
                .then_some((a, FinalWordState { timestamp, value }))
        })
        .collect();
    let mut pieces: Vec<Piece> = pages.iter().map(|c| page_piece(c, &finals)).collect();
    let mut trace = memw_w::generate_memw_w_trace_segments_as(&[&rows], TraceForm::Wide);
    for (i, &(lo, hi, (s0, s1), ts)) in keys.iter().enumerate() {
        trace.main_table.set(i, mw::ADDRESS_LO, FE::from(lo));
        trace.main_table.set(i, mw::ADDRESS_HI, FE::from(hi));
        trace.main_table.set(i, mw::TIMESTAMP, FE::from(ts));
        trace.main_table.set(i, mw::STEP_0, s0);
        trace.main_table.set(i, mw::STEP_1, s1);
    }
    pieces.push(Piece {
        name: "MEMW_W".into(),
        interactions: memw_w::bus_interactions(),
        trace,
        preprocessed: Vec::new(),
        constraints: Some(memw_w_constraints),
    });
    pieces.push(Piece {
        name: sha256::NAME.into(),
        interactions,
        trace: tables.core,
        preprocessed: Vec::new(),
        constraints: Some(constraints),
    });
    pieces.push(Piece {
        name: sha256::ROUND_NAME.into(),
        interactions: sha256_round::bus_interactions(),
        trace: tables.round,
        preprocessed: Vec::new(),
        constraints: Some(round_constraints),
    });
    pieces.push(Piece {
        name: sha256::SCHEDULE_NAME.into(),
        interactions: sha256_schedule::bus_interactions(),
        trace: tables.schedule,
        preprocessed: Vec::new(),
        constraints: Some(schedule_constraints),
    });
    pieces.push(Piece {
        name: sha256_k::NAME.into(),
        interactions: sha256_k::bus_interactions(),
        trace: tables.k,
        preprocessed: sha256_k::preprocessed_columns(),
        constraints: None,
    });
    pieces.push(cpu_piece(calls));
    pieces.push(regs_piece(calls));
    Bench { pieces }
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

/// A table whose first `kept` columns are the verifier's.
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

/// The CPU's ECALLs: one SHA-256 call at each call's timestamp.
fn cpu_piece(calls: &[Call]) -> Piece {
    let t = table(calls.len(), cpu::NUM_COLUMNS, |t, row| {
        t.main_table.set(row, cpu::TS, FE::from(calls[row].ts));
        t.main_table.set(row, cpu::MU, FE::one());
    });
    truth_piece(
        "CPU",
        vec![BusInteraction::sender(
            BusId::Ecall,
            Multiplicity::Column(cpu::MU),
            vec![
                column(cpu::TS),
                BusValue::constant(0),
                BusValue::constant(SHA256_SYSCALL_NUMBER & 0xFFFF_FFFF),
                BusValue::constant(SHA256_SYSCALL_NUMBER >> 32),
            ],
        )],
        t,
        cpu::NUM_COLUMNS,
    )
}

/// The register file's answers: x10 and x11 at each call's timestamp, their
/// values the verifier's (only the multiplicity is the prover's).
fn regs_piece(calls: &[Call]) -> Piece {
    let reads: Vec<(u64, u64, u64)> = calls
        .iter()
        .flat_map(|c| [(10, c.state, c.ts), (11, c.block, c.ts)])
        .collect();
    let t = table(reads.len(), regs::NUM_COLUMNS, |t, row| {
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
    truth_piece(
        "REGS",
        vec![BusInteraction::receiver(
            BusId::Memw,
            Multiplicity::Column(regs::MU),
            tuple,
        )],
        t,
        regs::MU,
    )
}

/// The bench's verdict, `BYTE_ALU` AND lookups answered by value too (the
/// shared bench answers XOR only).
fn judge(bench: &Bench) -> Verdict {
    let mut v = verdict(bench);
    v.unanswered.retain(|(bus, tuple)| {
        let at = |i: usize| tuple.get(i).copied().unwrap_or(0);
        let and = *bus == u64::from(BusId::ByteAlu)
            && tuple.len() <= 4
            && at(0) == u64::from(alu_op::AND)
            && at(1) < 256
            && at(2) < 256
            && at(3) == at(1) & at(2);
        !and
    });
    v
}

fn honest_bench(calls: &[Call]) -> Bench {
    bench_of(
        calls,
        tables_of(&honest_ops(calls)),
        sha256::bus_interactions(),
        core_constraints,
    )
}

const ONE: Call = Call {
    ts: TS,
    state: STATE,
    block: BLOCK,
};

/// Memory's word at `address` as the bench leaves it: the page's final.
fn final_word(b: &Bench, address: u64) -> u64 {
    let page = page_of(&pages(), address).expect("a page").page_base;
    let row = ((address - page) / WORD_BYTES) as usize;
    let name = page_name(page);
    let lo = b.get(&name, row, pw::FINI_LO).canonical_u64();
    let hi = b.get(&name, row, pw::FINI_HI).canonical_u64();
    lo | hi << 32
}

/// The state's 32 bytes as the bench leaves them at `address`.
fn final_state(b: &Bench, address: u64) -> [u8; 32] {
    let mut out = [0u8; 32];
    for i in 0..4 {
        out[8 * i..8 * i + 8].copy_from_slice(&final_word(b, address + 8 * i as u64).to_le_bytes());
    }
    out
}

/// The core's interactions without those `drop` picks out.
fn core_interactions_without(drop: impl Fn(usize, &BusInteraction) -> bool) -> Vec<BusInteraction> {
    sha256::bus_interactions()
        .into_iter()
        .enumerate()
        .filter(|(i, bi)| !drop(*i, bi))
        .map(|(_, bi)| bi)
        .collect()
}

/// Whether `bi` is an `ARE_BYTES` pair on two of the columns `start..start+n`.
fn pair_on(bi: &BusInteraction, start: usize, n: usize) -> bool {
    bi.bus_id == u64::from(BusId::AreBytes)
        && bi.values.len() == 2
        && (start..start + n).any(|c| bi.values[0] == column(c))
}

fn set(t: &mut Table, row: usize, col: usize, v: FE) {
    t.main_table.set(row, col, v);
}

fn get(t: &Table, row: usize, col: usize) -> FE {
    *t.get_main(row, col)
}

fn add(t: &mut Table, row: usize, col: usize, k: u64) {
    let v = get(t, row, col) + FE::from(k);
    set(t, row, col, v);
}

const TWO_32: u64 = 1 << 32;

// ---- honest benches ----

/// ★ One call at aligned operands is accepted: its 12 word messages (the
/// block's eight reads at `T`, the state's four replacements at `T + 1`)
/// balance against MEMW_W and the pages, its 128 bytes are checked, its
/// registers answered, its rounds and schedule chained; memory ends holding
/// the compression.
#[test]
fn an_aligned_sha256_call_is_accepted() {
    let b = honest_bench(&[ONE]);
    let v = judge(&b);
    assert!(v.accepted(), "{v:?}");
    let messages = (0..b.piece("MEMW_W").trace.num_rows())
        .filter(|&r| {
            b.get("MEMW_W", r, mw::MU_WRITE) != FE::zero()
                || b.get("MEMW_W", r, mw::MU_ACCESS) != FE::zero()
        })
        .count();
    assert_eq!(messages, 12);
    let op = &honest_ops(&[ONE])[0];
    assert_eq!(final_state(&b, STATE), op.result());
}

/// ★ A one-block message hashed through the bench (the IV at the state, the
/// padded block at the block, both in memory) ends with `sha2`'s digest in
/// memory.
#[test]
fn a_one_block_hash_through_the_bench_is_sha2s() {
    use sha2::Digest;
    let message = b"the quick brown fox jumps over the lazy dog";
    let mut block = [0u8; 64];
    block[..message.len()].copy_from_slice(message);
    block[message.len()] = 0x80;
    block[56..].copy_from_slice(&((message.len() as u64) * 8).to_be_bytes());
    let mut iv = [0u8; 32];
    for (i, w) in executor::sha256::IV.iter().enumerate() {
        iv[4 * i..4 * i + 4].copy_from_slice(&w.to_be_bytes());
    }
    let mut bytes = data();
    bytes[(STATE - DATA) as usize..][..32].copy_from_slice(&iv);
    bytes[(BLOCK - DATA) as usize..][..64].copy_from_slice(&block);
    let op = Memory::with(bytes.clone()).run(ONE);
    let b = bench_on(
        bytes,
        &[ONE],
        tables_of(std::slice::from_ref(&op)),
        sha256::bus_interactions(),
        core_constraints,
    );
    let v = judge(&b);
    assert!(v.accepted(), "{v:?}");
    let digest: [u8; 32] = sha2::Sha256::digest(message).into();
    assert_eq!(final_state(&b, STATE), digest);
}

/// ★ Two calls chained (a two-block message: the second call's state is the
/// first's result, its timestamp the next ECALL's) and two calls whose
/// operands overlap (the block is the state; the block's last four words are
/// the state) are each accepted.
#[test]
fn chained_calls_and_overlapping_operands_are_accepted() {
    let chained = [
        ONE,
        Call {
            ts: TS + 4,
            state: STATE,
            block: BLOCK + 64,
        },
    ];
    let b = honest_bench(&chained);
    let v = judge(&b);
    assert!(v.accepted(), "chained: {v:?}");
    let ops = honest_ops(&chained);
    assert_eq!(ops[1].state, ops[0].result());
    assert_eq!(final_state(&b, STATE), ops[1].result());

    for block in [STATE, STATE - 32] {
        let call = Call {
            ts: TS,
            state: STATE,
            block,
        };
        let b = honest_bench(&[call]);
        let v = judge(&b);
        assert!(v.accepted(), "block at {block:#x}: {v:?}");
        let op = &honest_ops(&[call])[0];
        assert_eq!(final_state(&b, STATE), op.result(), "block at {block:#x}");
    }
}

/// ★ The census of the word format's set takes SHA256's interactions: every
/// word a message carries is a sum of checked bytes, every written half
/// fixed.
#[test]
fn the_word_format_census_takes_sha256() {
    census_table("SHA256[0]", &sha256::bus_interactions(), 0).unwrap_or_else(|e| panic!("{e}"));
}

// ---- forgeries on the core row ----

/// ★ A result that is not the compression (one output byte off, memory
/// written with it) breaks the feed-forward identity of its word and
/// nothing else. Mutant: the eight identities taken out, accepted.
fn a_forged_result_breaks_the_feed_forward() {
    let ops = honest_ops(&[ONE]);
    let mut t = tables_of(&ops);
    let byte = get(&t.core, 0, sha256::OUT + 2).canonical_u64();
    set(&mut t.core, 0, sha256::OUT + 2, FE::from(byte ^ 1));
    let b = bench_of(
        &[ONE],
        t.clone(),
        sha256::bus_interactions(),
        core_constraints,
    );
    let v = judge(&b);
    assert!(
        v.left.is_empty() && v.unanswered.is_empty() && v.preprocessed.is_empty(),
        "{v:?}"
    );
    assert_eq!(v.broken, vec![(sha256::NAME.to_string(), 0, 9)], "{v:?}");
    assert_ne!(final_state(&b, STATE), ops[0].result());

    let b = bench_of(
        &[ONE],
        t,
        sha256::bus_interactions(),
        core_without_feed_forward,
    );
    let v = judge(&b);
    assert!(v.accepted(), "mutant: {v:?}");
}

/// ★ A carry that is no bit lets any result through the feed-forward: the
/// result one above the true word, the carry the field element that
/// balances the identity. Refused by the carry's bit check alone. Mutant:
/// the carries' bit checks taken out, accepted.
fn a_carry_that_is_no_bit_forges_a_result() {
    let ops = honest_ops(&[ONE]);
    let mut t = tables_of(&ops);
    let i = (0..8)
        .find(|&i| get(&t.core, 0, sha256::OUT + 4 * i + 3).canonical_u64() < 255)
        .expect("a word whose low byte is not 255");
    add(&mut t.core, 0, sha256::OUT + 4 * i + 3, 1);
    let be = |t: &Table, c: usize| {
        (0..4).fold(FE::zero(), |acc, j| {
            acc + get(t, 0, c + j) * FE::from(1u64 << (8 * (3 - j)))
        })
    };
    let carry = (be(&t.core, sha256::H + 4 * i) + get(&t.core, 0, sha256::LAST + i)
        - be(&t.core, sha256::OUT + 4 * i))
        * FE::from(TWO_32).inv().expect("2^32 is invertible");
    set(&mut t.core, 0, sha256::CARRY + i, carry);
    let b = bench_of(
        &[ONE],
        t.clone(),
        sha256::bus_interactions(),
        core_constraints,
    );
    let v = judge(&b);
    assert!(
        v.left.is_empty() && v.unanswered.is_empty() && v.preprocessed.is_empty(),
        "{v:?}"
    );
    assert_eq!(v.broken, vec![(sha256::NAME.to_string(), 0, i)], "{v:?}");
    assert_ne!(final_state(&b, STATE), ops[0].result());

    let b = bench_of(
        &[ONE],
        t,
        sha256::bus_interactions(),
        core_without_carry_bits,
    );
    assert!(judge(&b).accepted(), "mutant");
}

/// ★ `MU` that is no bit: the call's row twice, at multiplicities 2 and
/// −1, nets one call and balances every bus; the bit check refuses both
/// rows. Mutant: the check taken out, accepted. (No wrong result was found
/// this way: every partner of the row counts its tokens at bits, so the two
/// rows must agree; the check keeps the trace canonical.)
fn mu_that_is_no_bit_is_refused() {
    let ops = honest_ops(&[ONE]);
    let honest = honest_bench(&[ONE]);
    let mut doubled = sha256::generate(&[ops[0].clone(), ops[0].clone()]);
    set(&mut doubled, 0, sha256::MU, FE::from(2u64));
    set(&mut doubled, 1, sha256::MU, FE::zero() - FE::one());
    let mut b = honest.clone();
    b.piece_mut(sha256::NAME).trace = doubled;
    let v = judge(&b);
    assert!(
        v.left.is_empty() && v.unanswered.is_empty() && v.preprocessed.is_empty(),
        "{v:?}"
    );
    assert_eq!(
        v.broken,
        vec![
            (sha256::NAME.to_string(), 0, 8),
            (sha256::NAME.to_string(), 1, 8)
        ],
        "{v:?}"
    );
    b.piece_mut(sha256::NAME).constraints = Some(core_without_mu_bit);
    assert!(judge(&b).accepted(), "mutant");
}

/// ★ A pointer that is not the register's: the forger compresses the 32
/// bytes 64 past the state x10 names (and writes there), or a block 64 past
/// the one x11 names. Refused on the register reads alone. Mutant: that
/// register's read taken out (the register file's answer left unused),
/// accepted.
fn a_pointer_that_is_not_its_register_is_refused() {
    for (register, forged) in [
        (
            10u64,
            Call {
                ts: TS,
                state: STATE + 64,
                block: BLOCK,
            },
        ),
        (
            11,
            Call {
                ts: TS,
                state: STATE,
                block: BLOCK + 64,
            },
        ),
    ] {
        let t = tables_of(&honest_ops(&[forged]));
        let b = bench_of(
            &[ONE],
            t.clone(),
            sha256::bus_interactions(),
            core_constraints,
        );
        let v = judge(&b);
        assert!(v.refused_only_on(BusId::Memw), "x{register}: {v:?}");

        let read = sha256::bus_interactions()
            .iter()
            .position(|bi| {
                bi.bus_id == u64::from(BusId::Memw)
                    && bi.values[9] == BusValue::constant(2 * register)
            })
            .expect("the register read");
        let mut b = bench_of(
            &[ONE],
            t,
            core_interactions_without(|i, _| i == read),
            core_constraints,
        );
        let row = if register == 10 { 0 } else { 1 };
        b.set("REGS", row, regs::MU, FE::zero());
        let v = judge(&b);
        assert!(v.accepted(), "x{register} mutant: {v:?}");
    }
}

/// ★ A compression no ECALL made (the CPU calls nothing at its timestamp;
/// the registers hold its pointers): refused on the `Ecall` bus alone.
/// Mutant: the core's ECALL receive taken out, accepted.
fn a_compression_without_its_call_is_refused() {
    let t = tables_of(&honest_ops(&[ONE]));
    let mut b = bench_of(
        &[ONE],
        t.clone(),
        sha256::bus_interactions(),
        core_constraints,
    );
    b.set("CPU", 0, cpu::MU, FE::zero());
    b.piece_mut("CPU").preprocessed.clear();
    let v = judge(&b);
    assert!(v.refused_only_on(BusId::Ecall), "{v:?}");

    let mut b = bench_of(
        &[ONE],
        t,
        core_interactions_without(|_, bi| bi.bus_id == u64::from(BusId::Ecall)),
        core_constraints,
    );
    b.set("CPU", 0, cpu::MU, FE::zero());
    b.piece_mut("CPU").preprocessed.clear();
    assert!(judge(&b).accepted(), "mutant");
}

/// ★ A block that is not memory's (one byte flipped, the rounds and the
/// schedule the forged block's): refused on the word bus alone. Mutant: the
/// block's eight reads taken out, accepted.
fn a_block_that_is_not_memorys_is_refused() {
    let mut ops = honest_ops(&[ONE]);
    ops[0].message[5] ^= 1;
    let t = tables_of(&ops);
    let b = bench_of(
        &[ONE],
        t.clone(),
        sha256::bus_interactions(),
        core_constraints,
    );
    let v = judge(&b);
    assert!(v.refused_only_on(BusId::MemWord), "{v:?}");

    let reads = |_: usize, bi: &BusInteraction| {
        bi.bus_id == u64::from(BusId::MemWordMsg) && bi.values[3] == column(sha256::TS)
    };
    assert_eq!(
        sha256::bus_interactions()
            .iter()
            .enumerate()
            .filter(|(i, bi)| reads(*i, bi))
            .count(),
        8
    );
    let b = bench_of(
        &[ONE],
        t,
        core_interactions_without(reads),
        core_constraints,
    );
    assert!(judge(&b).accepted(), "mutant");
}

/// ★ A state that is not memory's (one byte flipped, the rounds the forged
/// state's): refused on the word bus alone. Mutant: the state's four
/// accesses taken out (nothing then writes the result either), accepted.
fn a_state_that_is_not_memorys_is_refused() {
    let mut ops = honest_ops(&[ONE]);
    ops[0].state[5] ^= 1;
    let t = tables_of(&ops);
    let b = bench_of(
        &[ONE],
        t.clone(),
        sha256::bus_interactions(),
        core_constraints,
    );
    let v = judge(&b);
    assert!(v.refused_only_on(BusId::MemWord), "{v:?}");

    let accesses = |_: usize, bi: &BusInteraction| {
        bi.bus_id == u64::from(BusId::MemWordMsg) && bi.values[3] != column(sha256::TS)
    };
    let b = bench_of(
        &[ONE],
        t,
        core_interactions_without(accesses),
        core_constraints,
    );
    assert!(judge(&b).accepted(), "mutant");
}

/// ★ A block byte held as `256 + b`, its neighbour as `b' − 1`: the word
/// message carries memory's word (the little-endian sum is unchanged) while
/// the big-endian word the rounds and the schedule take is `2^32 − 2^16`
/// higher, which their carries absorb, so the call compresses a block whose
/// first word is `2^16` lower than memory's. Refused by that byte pair's
/// `ARE_BYTES` alone. Mutant: the block's byte pairs taken out, accepted,
/// with a wrong result in memory.
fn a_block_byte_that_is_no_byte_forges_the_block() {
    let honest = honest_ops(&[ONE]);
    let (b0, b1) = (honest[0].message[0], honest[0].message[1]);
    assert!(b1 >= 1, "the forgery borrows from byte 1");
    let mut eff = honest.clone();
    eff[0].message[1] = b1 - 1;
    let mut t = tables_of(&eff);
    set(&mut t.core, 0, sha256::M, FE::from(u64::from(b0) + 256));
    // Round 0 and schedule row 16 take word 0 as 2^32 more than the
    // effective block's; their carries absorb it.
    add(&mut t.round, 0, sha256_round::W, TWO_32);
    add(&mut t.round, 0, sha256_round::CARRY_A, 1);
    add(&mut t.round, 0, sha256_round::CARRY_E, 1);
    add(&mut t.schedule, 0, sha256_schedule::BACK16, TWO_32);
    add(&mut t.schedule, 0, sha256_schedule::CARRY, 1);
    let b = bench_of(
        &[ONE],
        t.clone(),
        sha256::bus_interactions(),
        core_constraints,
    );
    let v = judge(&b);
    assert!(
        v.left.is_empty() && v.broken.is_empty() && v.preprocessed.is_empty(),
        "{v:?}"
    );
    assert_eq!(
        v.unanswered,
        vec![(
            u64::from(BusId::AreBytes),
            vec![u64::from(b0) + 256, u64::from(b1) - 1]
        )],
        "{v:?}"
    );

    let b = bench_of(
        &[ONE],
        t,
        core_interactions_without(|_, bi| pair_on(bi, sha256::M, 64)),
        core_constraints,
    );
    assert!(judge(&b).accepted(), "mutant");
    assert_eq!(final_state(&b, STATE), eff[0].result());
    assert_ne!(final_state(&b, STATE), honest[0].result());
}

/// ★ A state byte held as `256 + b`, its neighbour as `b' − 1`, in word 7
/// (`h`, which the round chip takes as one column): memory's word is read,
/// the rounds start from an `h` `2^16` lower and the feed-forward adds the
/// forged word. Refused by that byte pair's `ARE_BYTES` alone. Mutant: the
/// state's byte pairs taken out, accepted, with a wrong result in memory.
fn a_state_byte_that_is_no_byte_forges_the_state() {
    // A state whose word 7 can borrow and whose feed-forward does not carry
    // once the borrow is taken.
    let (call, honest, eff) = (0..64u64)
        .map(|k| Call {
            ts: TS,
            state: STATE + 32 * k,
            block: BLOCK + 0x400,
        })
        .find_map(|call| {
            let honest = honest_ops(&[call]);
            if honest[0].state[29] == 0 {
                return None;
            }
            let mut eff = honest.clone();
            eff[0].state[29] -= 1;
            let core = sha256::generate(&eff);
            (get(&core, 0, sha256::CARRY + 7) == FE::zero()).then_some((call, honest, eff))
        })
        .expect("a state that fits");
    let b28 = honest[0].state[28];
    let mut t = tables_of(&eff);
    set(
        &mut t.core,
        0,
        sha256::H + 28,
        FE::from(u64::from(b28) + 256),
    );
    set(&mut t.core, 0, sha256::CARRY + 7, FE::one());
    add(&mut t.round, 0, sha256_round::H, TWO_32);
    add(&mut t.round, 0, sha256_round::CARRY_A, 1);
    add(&mut t.round, 0, sha256_round::CARRY_E, 1);
    let b = bench_of(
        &[call],
        t.clone(),
        sha256::bus_interactions(),
        core_constraints,
    );
    let v = judge(&b);
    assert!(
        v.left.is_empty() && v.broken.is_empty() && v.preprocessed.is_empty(),
        "{v:?}"
    );
    assert_eq!(
        v.unanswered,
        vec![(
            u64::from(BusId::AreBytes),
            vec![u64::from(b28) + 256, u64::from(honest[0].state[29]) - 1]
        )],
        "{v:?}"
    );

    let b = bench_of(
        &[call],
        t,
        core_interactions_without(|_, bi| pair_on(bi, sha256::H, 32)),
        core_constraints,
    );
    assert!(judge(&b).accepted(), "mutant");
    assert_ne!(final_state(&b, call.state), honest[0].result());
}

/// ★ A result byte held as `b − 1`, its neighbour as `b' + 256`: the
/// big-endian word the feed-forward checks is the true result's, while the
/// little-endian word written to memory is `2^16 − 1` higher. Refused by
/// that byte pair's `ARE_BYTES` alone. Mutant: the result's byte pairs taken
/// out, accepted, with a wrong word in memory.
fn a_result_byte_that_is_no_byte_writes_a_wrong_word() {
    let ops = honest_ops(&[ONE]);
    let out = ops[0].result();
    let i = (0..8)
        .find(|&i| out[4 * i] >= 1 && out[4 * i + 1] < 255)
        .expect("a word that borrows");
    let mut t = tables_of(&ops);
    set(
        &mut t.core,
        0,
        sha256::OUT + 4 * i,
        FE::from(u64::from(out[4 * i]) - 1),
    );
    set(
        &mut t.core,
        0,
        sha256::OUT + 4 * i + 1,
        FE::from(u64::from(out[4 * i + 1]) + 256),
    );
    let b = bench_of(
        &[ONE],
        t.clone(),
        sha256::bus_interactions(),
        core_constraints,
    );
    let v = judge(&b);
    assert!(
        v.left.is_empty() && v.broken.is_empty() && v.preprocessed.is_empty(),
        "{v:?}"
    );
    assert_eq!(
        v.unanswered,
        vec![(
            u64::from(BusId::AreBytes),
            vec![u64::from(out[4 * i]) - 1, u64::from(out[4 * i + 1]) + 256]
        )],
        "{v:?}"
    );

    let b = bench_of(
        &[ONE],
        t,
        core_interactions_without(|_, bi| pair_on(bi, sha256::OUT, 32)),
        core_constraints,
    );
    assert!(judge(&b).accepted(), "mutant");
    assert_ne!(final_state(&b, STATE), out);
}

/// MEMW_W's interactions with the consumed token's timestamp missing its
/// `−1`: `TIMESTAMP − STEP_0 − 2^16·STEP_1`.
fn memw_w_without_the_minus_one() -> Vec<BusInteraction> {
    use stark::lookup::LinearTerm;
    let mut out = memw_w::bus_interactions();
    out[2].values[2] = BusValue::linear(vec![
        super::word_memory::term(1, mw::TIMESTAMP),
        super::word_memory::term(-1, mw::STEP_0),
        LinearTerm::Column {
            coefficient: -(1 << 16),
            column: mw::STEP_1,
        },
    ]);
    out
}

/// ★ A block at `8k + 4`, which the executor refuses and a forger lays out
/// by hand (x11 holds it): its eight reads name keys no page mints, refused
/// on the word bus alone. Controls, each taking out one condition the
/// refusal rests on: (a) the zero page's `OFFSET` the forger's (`k + i +
/// 1/2`), which mints the eight keys; (b) the step without its `−1`, each
/// forged read consuming the token it produces. Both accepted.
fn an_unaligned_block_reads_words_nothing_minted() {
    let k = 0x1000u64 / WORD_BYTES;
    let call = Call {
        ts: TS,
        state: STATE,
        block: 8 * k + 4,
    };
    let forged = honest_bench(&[call]);
    let v = judge(&forged);
    assert!(v.refused_only_on(BusId::MemWord), "{v:?}");
    let left = v.left_on(BusId::MemWord);
    assert!(
        !left.is_empty() && left.iter().all(|(t, _)| t[0] % 8 == 4),
        "{v:?}"
    );

    // (a) The zero page's rows k..k+8 at OFFSET + 1/2: they mint at
    // 8k + 4 + 8i (a zero word) and close it at the read.
    let mut a = forged.clone();
    let name = page_name(0);
    let half = FE::from(2u64).inv().expect("2 is invertible");
    for i in 0..8u64 {
        let r = (k + i) as usize;
        a.set(&name, r, pw::OFFSET, FE::from(k + i) + half);
        a.set(&name, r, pw::TIMESTAMP, FE::from(TS));
    }
    let t = &a.piece(&name).trace;
    let offsets = (0..t.num_rows())
        .map(|r| *t.get_main(r, pw::OFFSET))
        .collect();
    a.piece_mut(&name).preprocessed[pw::OFFSET] = offsets;
    let v = judge(&a);
    assert!(v.accepted(), "control (a): {v:?}");

    // (b) No `−1`: every row's step one higher, the forged rows at step 0
    // consuming their own token.
    let mut b = forged.with_interactions("MEMW_W", memw_w_without_the_minus_one());
    let n = b.piece("MEMW_W").trace.num_rows();
    for r in 0..n {
        let active = b.get("MEMW_W", r, mw::MU_WRITE) != FE::zero()
            || b.get("MEMW_W", r, mw::MU_ACCESS) != FE::zero();
        if !active {
            continue;
        }
        let address = b.get("MEMW_W", r, mw::ADDRESS_LO).canonical_u64();
        if address % 8 == 4 {
            b.set("MEMW_W", r, mw::STEP_0, FE::zero());
            b.set("MEMW_W", r, mw::STEP_1, FE::zero());
        } else {
            let s = b.get("MEMW_W", r, mw::STEP_0) + FE::one();
            b.set("MEMW_W", r, mw::STEP_0, s);
        }
    }
    let v = judge(&b);
    assert!(v.accepted(), "control (b): {v:?}");
}

/// ★ A state at `8k + 4`; a state whose 32 bytes cross the `2^32` boundary
/// of a page's low address word with its high word 1; and one crossing it at
/// the top of the address space, on the stack page (`x10` names them; the
/// executor refuses all three calls): each names keys no page mints (its
/// first words are minted, the crossing ones are not), refused on the word
/// bus alone.
fn an_unaligned_or_crossing_state_reads_words_nothing_minted() {
    for state in [0x1004, MID + 0x3_FFF0, STACK + 0x3_FFF0] {
        let call = Call {
            ts: TS,
            state,
            block: BLOCK,
        };
        let v = judge(&honest_bench(&[call]));
        assert!(v.refused_only_on(BusId::MemWord), "{state:#x}: {v:?}");
    }
}

/// The core's interactions with the state's four accesses at `T`, not
/// `T + 1`.
fn core_with_state_at_t() -> Vec<BusInteraction> {
    sha256::bus_interactions()
        .into_iter()
        .map(|mut bi| {
            if bi.bus_id == u64::from(BusId::MemWordMsg) && bi.values[3] != column(sha256::TS) {
                bi.values[3] = column(sha256::TS);
            }
            bi
        })
        .collect()
}

/// ★ Why the state is replaced at `T + 1`: with the block equal to the state
/// (each state word also a block word), a chip that replaced the state at
/// `T` would access each such word twice at one timestamp, and the strict
/// step refuses the second access (its step `−1` is no half). The real chip
/// takes the same call (`chained_calls_and_overlapping_operands_are_accepted`).
fn a_state_replaced_at_t_cannot_take_an_overlapping_block() {
    let call = Call {
        ts: TS,
        state: STATE,
        block: STATE,
    };
    let t = tables_of(&honest_ops(&[call]));
    let b = bench_of(&[call], t, core_with_state_at_t(), core_constraints);
    let v = judge(&b);
    assert!(!v.accepted(), "{v:?}");
    assert!(
        v.unanswered
            .iter()
            .any(|(bus, _)| *bus == u64::from(BusId::IsHalfword)),
        "{v:?}"
    );
}

// ---- forgeries on the round constants and the helper tables ----

/// ★ The constant table: omitted, refused on `ShaK` alone; one of its
/// constants the forger's (and the rounds left honest), refused as a
/// preprocessed column and on `ShaK`. Stated twice with its counts split,
/// the bus balances: both copies are the verifier's constants, so a second
/// copy proves nothing new (the statement's count rule refuses it). A round
/// taking another round's constant:
/// [`a_round_constant_is_its_rounds`].
#[test]
fn the_round_constants_are_the_verifiers() {
    let honest = honest_bench(&[ONE]);

    let mut omitted = honest.clone();
    omitted.pieces.retain(|p| p.name != sha256_k::NAME);
    let v = judge(&omitted);
    assert!(v.refused_only_on(BusId::ShaK), "omitted: {v:?}");

    let mut forged = honest.clone();
    let k5 = forged.get(sha256_k::NAME, 5, 1) + FE::one();
    forged.set(sha256_k::NAME, 5, 1, k5);
    let v = judge(&forged);
    assert_eq!(
        v.preprocessed,
        vec![(sha256_k::NAME.to_string(), 5, 1)],
        "forged constant: {v:?}"
    );
    assert!(!v.left_on(BusId::ShaK).is_empty(), "forged constant: {v:?}");

    let mut twice = honest.clone();
    let mut second = twice.piece(sha256_k::NAME).clone();
    second.name = format!("{}#2", sha256_k::NAME);
    for r in 0..sha256_k::NUM_ROWS {
        twice.set(sha256_k::NAME, r, sha256_k::MU, FE::zero());
        second.trace.main_table.set(r, sha256_k::MU, FE::one());
    }
    twice.pieces.push(second);
    let v = judge(&twice);
    assert!(v.accepted(), "twice: {v:?}");
}

/// ★ Rounds 5 and 6 with their (valid) constants swapped, every later round
/// and the feed-forward recomputed from them: each constant is still one of
/// the 64, so only its pairing with the round's index is wrong. Refused on
/// `ShaK` alone. Mutant: the constants looked up by value only (the index
/// taken out of both sides of `ShaK`, a set-membership lookup), accepted,
/// with a wrong result in memory.
fn a_round_constant_is_its_rounds() {
    use executor::sha256::K;
    let ops = honest_ops(&[ONE]);
    let op = &ops[0];
    let w = executor::sha256::schedule(&op.message);
    let mut t = tables_of(&ops);
    let s = state_before(op, &w, 5);
    let s = put_round_row_with_k(&mut t.round, 5, op.timestamp, 5, s, w[5], K[6]);
    let s = put_round_row_with_k(&mut t.round, 6, op.timestamp, 6, s, w[6], K[5]);
    rechain(&mut t, op, 7, s, &w);
    let b = bench_of(&[ONE], t, sha256::bus_interactions(), core_constraints);
    let v = judge(&b);
    assert!(v.refused_only_on(BusId::ShaK), "{v:?}");

    let by_value = |interactions: Vec<BusInteraction>| -> Vec<BusInteraction> {
        interactions
            .into_iter()
            .map(|mut bi| {
                if bi.bus_id == u64::from(BusId::ShaK) {
                    bi.values.remove(0);
                }
                bi
            })
            .collect()
    };
    let b = b
        .with_interactions(
            sha256::ROUND_NAME,
            by_value(sha256_round::bus_interactions()),
        )
        .with_interactions(sha256_k::NAME, by_value(sha256_k::bus_interactions()));
    let v = judge(&b);
    assert!(v.accepted(), "mutant: {v:?}");
    assert_ne!(final_state(&b, STATE), op.result());
}

/// ★ A schedule row that looks back at a wrong earlier word (`w[i−7]`
/// off by one, its output recomputed so its own identity holds): refused on
/// `ShaM` alone.
fn a_schedule_dependency_is_the_earlier_words() {
    let mut b = honest_bench(&[ONE]);
    let name = sha256::SCHEDULE_NAME;
    let back7 = b.get(name, 0, sha256_schedule::BACK7) + FE::one();
    b.set(name, 0, sha256_schedule::BACK7, back7);
    // out + 1 within its low half (its carry unchanged when it does not wrap).
    let lo = b.get(name, 0, sha256_schedule::OUT).canonical_u64();
    assert!(lo < 0xFFFF, "the low half does not wrap");
    b.set(name, 0, sha256_schedule::OUT, FE::from(lo + 1));
    let v = judge(&b);
    assert!(v.broken.is_empty(), "{v:?}");
    assert!(!v.left_on(BusId::ShaM).is_empty(), "{v:?}");
}

// ---- forgeries on the round and schedule rows ----

/// The schedule's constraint indices: `MU`'s bit check first, then the 64
/// bits, the identity, and `(1 − MU)·AMOUNT = 0` last.
const SCHEDULE_MU_BIT: usize = 0;
const SCHEDULE_AMOUNT_RULE: usize = 66;
/// The round's: `MU`'s bit check first, then the 64 bits and the two
/// identities.
const ROUND_MU_BIT: usize = 0;

/// Mutant: the schedule's `(1 − MU)·AMOUNT = 0` taken out.
fn schedule_without_amount_rule(row: &[FE]) -> Vec<FE> {
    let mut v = schedule_constraints(row);
    v[SCHEDULE_AMOUNT_RULE] = FE::zero();
    v
}

/// Mutant: the schedule's `MU` bit check taken out.
fn schedule_without_mu_bit(row: &[FE]) -> Vec<FE> {
    let mut v = schedule_constraints(row);
    v[SCHEDULE_MU_BIT] = FE::zero();
    v
}

/// Mutant: the round's `MU` bit check taken out.
fn round_without_mu_bit(row: &[FE]) -> Vec<FE> {
    let mut v = round_constraints(row);
    v[ROUND_MU_BIT] = FE::zero();
    v
}

/// `Maj(a, b, c)` as the round sums it: `(a ∧ b) + (c ∧ (a ⊕ b))`.
fn maj(a: u32, b: u32, c: u32) -> u64 {
    u64::from(a & b) + u64::from(c & (a ^ b))
}

/// Row `row` of the round table: round `i` of a call at `ts` from state `s`
/// on the schedule word `word`, filled as `sha256_round::generate` fills it.
/// Returns the state after the round.
fn put_round_row(t: &mut Table, row: usize, ts: u64, i: usize, s: [u32; 8], word: u32) -> [u32; 8] {
    put_round_row_with_k(t, row, ts, i, s, word, executor::sha256::K[i])
}

/// [`put_round_row`] with the round constant `k` in place of `K[i]`.
fn put_round_row_with_k(
    t: &mut Table,
    row: usize,
    ts: u64,
    i: usize,
    s: [u32; 8],
    word: u32,
    k: u32,
) -> [u32; 8] {
    use super::sha256_round as r;
    use executor::sha256::{round, sigma};
    let out = round(s, word, k);
    let [a, b, c, d, e, f, g, h] = s;
    let mut v = vec![0u64; r::WIDTH];
    v[r::TS] = ts & 0xFFFF_FFFF;
    v[r::TS + 1] = ts >> 32;
    v[r::INDEX] = i as u64;
    super::sha256_common::put_bits(&mut v, r::A, a.into(), 32);
    super::sha256_common::put_bits(&mut v, r::E_, e.into(), 32);
    for (col, x) in [
        (r::B, b),
        (r::C, c),
        (r::FF, f),
        (r::G, g),
        (r::A_AND_B, a & b),
        (r::A_XOR_B, a ^ b),
        (r::C_AND_A_XOR_B, c & (a ^ b)),
        (r::E_AND_F, e & f),
        (r::NOT_E_AND_G, !e & g),
    ] {
        for j in 0..4 {
            v[col + j] = u64::from((x >> (8 * j)) & 0xFF);
        }
    }
    v[r::D] = d.into();
    v[r::H] = h.into();
    v[r::K] = k.into();
    v[r::W] = word.into();
    v[r::OUT_A] = u64::from(out[0] & 0xFFFF);
    v[r::OUT_A + 1] = u64::from(out[0] >> 16);
    v[r::OUT_E] = u64::from(out[4] & 0xFFFF);
    v[r::OUT_E + 1] = u64::from(out[4] >> 16);
    let ch = u64::from(e & f) + u64::from(!e & g);
    let temp1 = u64::from(h) + u64::from(sigma(e, 3)) + ch + u64::from(k) + u64::from(word);
    let temp2 = u64::from(sigma(a, 2)) + maj(a, b, c);
    v[r::CARRY_A] = (temp1 + temp2) >> 32;
    v[r::CARRY_E] = (u64::from(d) + temp1) >> 32;
    v[r::MU] = 1;
    for (col, x) in v.into_iter().enumerate() {
        set(t, row, col, FE::from(x));
    }
    out
}

/// The state before round `from` of `op` on the schedule `w`.
fn state_before(op: &Operation, w: &[u32; 64], from: usize) -> [u32; 8] {
    w[..from]
        .iter()
        .zip(&executor::sha256::K)
        .fold(op.state_words(), |s, (&word, &k)| {
            executor::sha256::round(s, word, k)
        })
}

/// The one call of `t` from round `from` on, rebuilt honestly from state `s`
/// on the schedule `w` (rows `from..64` of the round table), and the core's
/// `LAST`, `CARRY` and `OUT` the feed-forward of the state the rounds end
/// at: an honest chain continued from a forged point.
fn rechain(t: &mut Tables, op: &Operation, from: usize, mut s: [u32; 8], w: &[u32; 64]) {
    for (i, &word) in w.iter().enumerate().skip(from) {
        s = put_round_row(&mut t.round, i, op.timestamp, i, s, word);
    }
    let init = op.state_words();
    for k in 0..8 {
        let sum = u64::from(init[k]) + u64::from(s[k]);
        set(&mut t.core, 0, sha256::LAST + k, FE::from(u64::from(s[k])));
        set(&mut t.core, 0, sha256::CARRY + k, FE::from(sum >> 32));
        for (j, byte) in (sum as u32).to_be_bytes().into_iter().enumerate() {
            set(
                &mut t.core,
                0,
                sha256::OUT + 4 * k + j,
                FE::from(u64::from(byte)),
            );
        }
    }
}

/// Whether two tables hold the same cells.
fn same(x: &Table, y: &Table) -> bool {
    x.num_rows() == y.num_rows()
        && x.main_table.width == y.main_table.width
        && (0..x.num_rows()).all(|r| (0..x.main_table.width).all(|c| get(x, r, c) == get(y, r, c)))
}

/// ★ A padding row of the schedule (`MU = 0`, so none of its lookups and
/// range checks is sent) offering a forged `w[20] + 1` to round 20 at
/// `AMOUNT = 1`, its identity met by `BACK16 = out`; the honest row of
/// `w[20]` keeps the other readers (`AMOUNT` one lower), round 20 takes the
/// forged word, rounds 20..63 and the feed-forward follow it. Every bus
/// balances; refused by `(1 − MU)·AMOUNT = 0` on the padding row alone.
/// Mutant: that constraint taken out, accepted, with a wrong result in
/// memory.
fn a_padding_row_cannot_offer_a_schedule_word() {
    use sha256_schedule as sc;
    let ops = honest_ops(&[ONE]);
    let op = &ops[0];
    let w = executor::sha256::schedule(&op.message);
    let honest = tables_of(&ops);
    // The helper rebuilds the honest chain cell for cell.
    let mut again = honest.clone();
    rechain(&mut again, op, 0, op.state_words(), &w);
    assert!(
        same(&again.round, &honest.round) && same(&again.core, &honest.core),
        "rechain is the generator's"
    );
    let row = vec![FE::zero(); sc::WIDTH];
    assert_eq!(
        schedule_constraints(&row).len(),
        SCHEDULE_AMOUNT_RULE + 1,
        "the amount rule is the schedule's last constraint"
    );

    const I: usize = 20;
    let mut forged_w = w;
    forged_w[I] = w[I].checked_add(1).expect("w[20] is not 2^32 − 1");
    let x = u64::from(forged_w[I]);
    let mut t = honest.clone();
    let pad = 48;
    assert_eq!(t.schedule.num_rows(), 64, "one call's 48 rows, padded");
    for c in 0..sc::WIDTH {
        assert_eq!(get(&t.schedule, pad, c), FE::zero(), "row {pad} is padding");
    }
    for (c, v) in [
        (sc::TS, op.timestamp & 0xFFFF_FFFF),
        (sc::TS + 1, op.timestamp >> 32),
        (sc::INDEX, I as u64),
        (sc::AMOUNT, 1),
        (sc::OUT, x & 0xFFFF),
        (sc::OUT + 1, x >> 16),
        (sc::BACK16, x),
    ] {
        set(&mut t.schedule, pad, c, FE::from(v));
    }
    let provider = I - 16;
    assert_eq!(
        get(&t.schedule, provider, sc::INDEX),
        FE::from(I as u64),
        "the honest provider of w[20]"
    );
    set(
        &mut t.schedule,
        provider,
        sc::AMOUNT,
        FE::from(sc::amount(I) - 1),
    );
    rechain(&mut t, op, I, state_before(op, &w, I), &forged_w);
    let mut b = bench_of(&[ONE], t, sha256::bus_interactions(), core_constraints);
    let v = judge(&b);
    assert!(
        v.left.is_empty() && v.unanswered.is_empty() && v.preprocessed.is_empty(),
        "{v:?}"
    );
    assert_eq!(
        v.broken,
        vec![(sha256::SCHEDULE_NAME.to_string(), pad, SCHEDULE_AMOUNT_RULE)],
        "{v:?}"
    );

    b.piece_mut(sha256::SCHEDULE_NAME).constraints = Some(schedule_without_amount_rule);
    let v = judge(&b);
    assert!(v.accepted(), "mutant: {v:?}");
    assert_ne!(final_state(&b, STATE), op.result());
}

/// ★ `MU` that is no bit on a round row: round 0's row twice, at 2 and −1,
/// nets one round and balances every bus; the bit check refuses both rows.
/// On a schedule row: `(1 − MU)·AMOUNT = 0` keeps a row whose `MU` is no bit
/// from offering words, so the twin cannot stand in for the honest row; a
/// copy of row 0 at 2 and one at −2 beside the honest rows cancel and
/// balance every bus, and the bit check refuses both. Mutants: each bit
/// check taken out, accepted. (As on the core, no wrong result was found
/// this way; the checks keep the traces canonical against the μ = −1 twin,
/// whose range-check sends would be receives.)
fn a_round_or_schedule_mu_that_is_no_bit_is_refused() {
    let ops = honest_ops(&[ONE]);
    let minus = |k: u64| FE::zero() - FE::from(k);

    let mut round = sha256_round::generate(&[ops[0].clone(), ops[0].clone()]);
    assert_eq!(round.num_rows(), 128);
    for r in 65..128 {
        set(&mut round, r, sha256_round::MU, FE::zero());
    }
    set(&mut round, 0, sha256_round::MU, FE::from(2u64));
    set(&mut round, 64, sha256_round::MU, minus(1));
    let mut t = tables_of(&ops);
    t.round = round;
    let mut b = bench_of(&[ONE], t, sha256::bus_interactions(), core_constraints);
    let v = judge(&b);
    assert!(
        v.left.is_empty() && v.unanswered.is_empty() && v.preprocessed.is_empty(),
        "round: {v:?}"
    );
    assert_eq!(
        v.broken,
        vec![
            (sha256::ROUND_NAME.to_string(), 0, ROUND_MU_BIT),
            (sha256::ROUND_NAME.to_string(), 64, ROUND_MU_BIT)
        ],
        "round: {v:?}"
    );
    b.piece_mut(sha256::ROUND_NAME).constraints = Some(round_without_mu_bit);
    let v = judge(&b);
    assert!(v.accepted(), "round mutant: {v:?}");

    let thrice = [ops[0].clone(), ops[0].clone(), ops[0].clone()];
    let mut schedule = sha256_schedule::generate(&thrice);
    for r in 48..schedule.num_rows() {
        set(&mut schedule, r, sha256_schedule::MU, FE::zero());
        set(&mut schedule, r, sha256_schedule::AMOUNT, FE::zero());
    }
    set(&mut schedule, 48, sha256_schedule::MU, FE::from(2u64));
    set(&mut schedule, 96, sha256_schedule::MU, minus(2));
    let mut t = tables_of(&ops);
    t.schedule = schedule;
    let mut b = bench_of(&[ONE], t, sha256::bus_interactions(), core_constraints);
    let v = judge(&b);
    assert!(
        v.left.is_empty() && v.unanswered.is_empty() && v.preprocessed.is_empty(),
        "schedule: {v:?}"
    );
    assert_eq!(
        v.broken,
        vec![
            (sha256::SCHEDULE_NAME.to_string(), 48, SCHEDULE_MU_BIT),
            (sha256::SCHEDULE_NAME.to_string(), 96, SCHEDULE_MU_BIT)
        ],
        "schedule: {v:?}"
    );
    b.piece_mut(sha256::SCHEDULE_NAME).constraints = Some(schedule_without_mu_bit);
    let v = judge(&b);
    assert!(v.accepted(), "schedule mutant: {v:?}");
}

/// ★ A round carry that is no byte: round `i`'s `a'` one above the true
/// word, `CARRY_A` the field element that balances the identity (the true
/// carry less `2^−32`); rounds `i+1..63` and the feed-forward follow the
/// forged `a'`. Refused by the carries' `ARE_BYTES` alone. Mutant: that send
/// taken out of the round's interactions, accepted, with a wrong result in
/// memory.
fn a_round_carry_that_is_no_byte_forges_a_round() {
    let ops = honest_ops(&[ONE]);
    let op = &ops[0];
    let w = executor::sha256::schedule(&op.message);
    let honest = tables_of(&ops);
    let i = (1..63)
        .find(|&i| get(&honest.round, i, sha256_round::OUT_A).canonical_u64() < 0xFFFF)
        .expect("a round whose a' low half does not wrap");
    let mut t = honest.clone();
    add(&mut t.round, i, sha256_round::OUT_A, 1);
    let carry = get(&t.round, i, sha256_round::CARRY_A)
        - FE::from(TWO_32).inv().expect("2^32 is invertible");
    set(&mut t.round, i, sha256_round::CARRY_A, carry);
    let mut s = state_before(op, &w, i + 1);
    s[0] += 1;
    rechain(&mut t, op, i + 1, s, &w);
    let b = bench_of(&[ONE], t, sha256::bus_interactions(), core_constraints);
    let v = judge(&b);
    assert!(
        v.left.is_empty() && v.broken.is_empty() && v.preprocessed.is_empty(),
        "{v:?}"
    );
    assert!(
        v.unanswered.len() == 1
            && v.unanswered[0].0 == u64::from(BusId::AreBytes)
            && v.unanswered[0].1[0] == carry.canonical_u64(),
        "{v:?}"
    );

    let carries = sha256_round::bus_interactions()
        .into_iter()
        .filter(|bi| {
            !(bi.bus_id == u64::from(BusId::AreBytes)
                && bi.values[0] == super::sha256_common::col(sha256_round::CARRY_A))
        })
        .collect::<Vec<_>>();
    assert_eq!(
        carries.len() + 1,
        sha256_round::bus_interactions().len(),
        "one carry send taken out"
    );
    let b = b.with_interactions(sha256::ROUND_NAME, carries);
    let v = judge(&b);
    assert!(v.accepted(), "mutant: {v:?}");
    assert_ne!(final_state(&b, STATE), op.result());
}

/// [`judge`] with BITWISE's AND and XOR rows extended to operands below 512:
/// the byte bound on a `BYTE_ALU` operand taken out, the operation still
/// the integers'.
fn judge_wide(bench: &Bench) -> Verdict {
    let mut v = judge(bench);
    v.unanswered.retain(|(bus, tuple)| {
        let at = |i: usize| tuple.get(i).copied().unwrap_or(0);
        let wide = *bus == u64::from(BusId::ByteAlu)
            && tuple.len() <= 4
            && at(1) < 512
            && at(2) < 512
            && ((at(0) == u64::from(alu_op::AND) && at(3) == at(1) & at(2))
                || (at(0) == u64::from(alu_op::XOR) && at(3) == at(1) ^ at(2)));
        !wide
    });
    v
}

/// ★ A round's `b` held with byte 0 as `256 + b0` and byte 1 as `b1 − 1`:
/// the word the chain passes on is unchanged, while the Maj lookups take a
/// `b` one lower in byte 1 (byte 0's AND and XOR on the 9-bit operand), so
/// the round adds `Maj(a, b − 256, c)`; `a'`, its carry, the later rounds
/// and the feed-forward follow. Refused on `BYTE_ALU` alone (the lookups
/// with an operand no byte). Mutant: BITWISE's AND and XOR rows extended
/// past bytes ([`judge_wide`]), accepted, with a wrong result in memory.
fn a_round_byte_that_is_no_byte_forges_maj() {
    use sha256_round as r;
    let ops = honest_ops(&[ONE]);
    let op = &ops[0];
    let w = executor::sha256::schedule(&op.message);
    let honest = tables_of(&ops);
    let (i, s) = (0..63)
        .map(|i| (i, state_before(op, &w, i)))
        .find(|&(_, s)| {
            let (a, b, c) = (s[0], s[1], s[2]);
            ((b >> 8) & 0xFF) >= 1 && maj(a, b - 256, c) != maj(a, b, c)
        })
        .expect("a round whose b borrows and whose Maj moves");
    let [a, b, c, d, e, f, g, h] = s;
    let lowered = b - 256;
    let mut t = honest.clone();
    set(&mut t.round, i, r::B, FE::from(u64::from(b & 0xFF) + 256));
    set(
        &mut t.round,
        i,
        r::B + 1,
        FE::from(u64::from((b >> 8) & 0xFF) - 1),
    );
    for (col, x) in [
        (r::A_AND_B, a & lowered),
        (r::A_XOR_B, a ^ lowered),
        (r::C_AND_A_XOR_B, c & (a ^ lowered)),
    ] {
        for j in 0..4 {
            set(
                &mut t.round,
                i,
                col + j,
                FE::from(u64::from((x >> (8 * j)) & 0xFF)),
            );
        }
    }
    add(&mut t.round, i, r::A_XOR_B, 256);
    use executor::sha256::{K, sigma};
    let ch = u64::from(e & f) + u64::from(!e & g);
    let temp1 = u64::from(h) + u64::from(sigma(e, 3)) + ch + u64::from(K[i]) + u64::from(w[i]);
    let sum = temp1 + u64::from(sigma(a, 2)) + maj(a, lowered, c);
    let forged_a = sum as u32;
    set(
        &mut t.round,
        i,
        r::OUT_A,
        FE::from(u64::from(forged_a & 0xFFFF)),
    );
    set(
        &mut t.round,
        i,
        r::OUT_A + 1,
        FE::from(u64::from(forged_a >> 16)),
    );
    set(&mut t.round, i, r::CARRY_A, FE::from(sum >> 32));
    let e_out = (u64::from(d) + temp1) as u32;
    rechain(&mut t, op, i + 1, [forged_a, a, b, c, e_out, e, f, g], &w);
    let forged = bench_of(&[ONE], t, sha256::bus_interactions(), core_constraints);
    let v = judge(&forged);
    assert!(
        v.left.is_empty() && v.broken.is_empty() && v.preprocessed.is_empty(),
        "{v:?}"
    );
    assert!(
        !v.unanswered.is_empty()
            && v.unanswered.iter().all(|(bus, tuple)| {
                *bus == u64::from(BusId::ByteAlu) && tuple.iter().skip(1).take(2).any(|&x| x >= 256)
            }),
        "{v:?}"
    );

    let v = judge_wide(&forged);
    assert!(v.accepted(), "mutant: {v:?}");
    assert_ne!(final_state(&forged, STATE), op.result());
}

// ---- every bit check and every range-only cell of the round and schedule ----

/// The round's bit checks of `a` (the 32 after `MU`'s) and of `e` (the next
/// 32).
const ROUND_A_BITS: std::ops::Range<usize> = 1..33;
const ROUND_E_BITS: std::ops::Range<usize> = 33..65;
/// The schedule's bit checks of `w[i−15]` and of `w[i−2]`.
const SCHEDULE_B15_BITS: std::ops::Range<usize> = 1..33;
const SCHEDULE_B2_BITS: std::ops::Range<usize> = 33..65;
/// A sum whose carry above `2^32` is a byte stays below this.
const CARRY_BYTE_LIMIT: i128 = 256 << 32;

fn zeroed(mut v: Vec<FE>, checks: std::ops::Range<usize>) -> Vec<FE> {
    for k in checks {
        v[k] = FE::zero();
    }
    v
}

/// Mutant: the round's 32 bit checks of `a` taken out.
fn round_without_a_bits(row: &[FE]) -> Vec<FE> {
    zeroed(round_constraints(row), ROUND_A_BITS)
}

/// Mutant: the round's 32 bit checks of `e` taken out.
fn round_without_e_bits(row: &[FE]) -> Vec<FE> {
    zeroed(round_constraints(row), ROUND_E_BITS)
}

/// Mutant: the schedule's 32 bit checks of `w[i−15]` taken out.
fn schedule_without_b15_bits(row: &[FE]) -> Vec<FE> {
    zeroed(schedule_constraints(row), SCHEDULE_B15_BITS)
}

/// Mutant: the schedule's 32 bit checks of `w[i−2]` taken out.
fn schedule_without_b2_bits(row: &[FE]) -> Vec<FE> {
    zeroed(schedule_constraints(row), SCHEDULE_B2_BITS)
}

/// The 32 bits of `x`, least-significant first, as integers.
fn bits_of(x: u32) -> [i128; 32] {
    std::array::from_fn(|i| i128::from((x >> i) & 1))
}

/// σ0, σ1, Σ0 or Σ1 (`kind` 0..4) of 32 cells as the AIR's polynomial
/// evaluates it on any integers, bits or not: the test's copy of
/// `sha256_common::sigma`, checked against the executor's on bits.
fn sigma_cells(x: &[i128; 32], kind: usize) -> i128 {
    const SIGMA: [[usize; 4]; 4] = [
        [7, 18, 3, 1],
        [17, 19, 10, 1],
        [2, 13, 22, 0],
        [6, 11, 25, 0],
    ];
    let [ra, rb, rc, is_shift] = SIGMA[kind];
    (0..32)
        .map(|i| {
            let p = x[(i + ra) % 32];
            let q = x[(i + rb) % 32];
            let bit = if is_shift == 1 && i + rc >= 32 {
                p + q - 2 * p * q
            } else {
                let r = x[if is_shift == 1 { i + rc } else { (i + rc) % 32 }];
                p + q + r - 2 * (p * q + p * r + q * r) + 4 * p * q * r
            };
            bit << i
        })
        .sum()
}

/// The positions `k` where `x` has bit `k` clear and bit `k + 1` set (both
/// in one byte when `one_byte`): holding them as 2 and 0 keeps the word,
/// and then each of its bytes, as it is.
fn twin_bits(x: u32, one_byte: bool) -> impl Iterator<Item = usize> {
    (0..31)
        .filter(move |&k| (x >> k) & 1 == 0 && (x >> (k + 1)) & 1 == 1 && !(one_byte && k % 8 == 7))
}

/// `Ch(e, f, g)` of a state as the round sums it: `(e ∧ f) + (¬e ∧ g)`.
fn ch_of(s: [u32; 8]) -> u64 {
    u64::from(s[4] & s[5]) + u64::from(!s[4] & s[6])
}

/// Round `i`'s two output halves and carries set from the sums `sum_a`
/// (`temp1 + temp2`) and `sum_e` (`d + temp1`); returns `(a', e')`.
fn put_round_sums(t: &mut Table, i: usize, sum_a: i128, sum_e: i128) -> (u32, u32) {
    use sha256_round as r;
    for (out, carry, sum) in [(r::OUT_A, r::CARRY_A, sum_a), (r::OUT_E, r::CARRY_E, sum_e)] {
        assert!(
            (0..CARRY_BYTE_LIMIT).contains(&sum),
            "a carry that is a byte"
        );
        let word = sum as u32;
        set(t, i, out, FE::from(u64::from(word & 0xFFFF)));
        set(t, i, out + 1, FE::from(u64::from(word >> 16)));
        set(t, i, carry, FE::from((sum >> 32) as u64));
    }
    (sum_a as u32, sum_e as u32)
}

/// ★ A bit of a round's `a` or `e` that is no bit: bits `k` (clear) and
/// `k + 1` (set) of one byte held as 2 and 0. The word and its bytes are
/// unchanged, so every bus tuple and every `BYTE_ALU` operand is too, but
/// the three-way XOR inside Σ0 (for `a`) or Σ1 (for `e`) reads the 2: the
/// round's sums move and `a'` (for `e`, `e'` too) with them, the carries
/// still bytes; the later rounds and the feed-forward follow. Refused by
/// that one bit check alone. Mutant: the 32 bit checks of that word taken
/// out, accepted, with a wrong result in memory.
fn a_round_bit_that_is_no_bit_forges_a_round() {
    use executor::sha256::{K, round, sigma};
    use sha256_round as r;
    for x in [0u32, 1, 0x8000_0001, 0xDEAD_BEEF, 0x1234_5678, u32::MAX] {
        for kind in 0..4 {
            assert_eq!(
                sigma_cells(&bits_of(x), kind),
                i128::from(sigma(x, kind)),
                "the test's sigma on {x:#x}, kind {kind}"
            );
        }
    }
    let ops = honest_ops(&[ONE]);
    let op = &ops[0];
    let w = executor::sha256::schedule(&op.message);
    let honest = tables_of(&ops);
    type Mutant = fn(&[FE]) -> Vec<FE>;
    for (name, column, slot, checks, mutant) in [
        (
            "a",
            r::A,
            0usize,
            ROUND_A_BITS,
            round_without_a_bits as Mutant,
        ),
        ("e", r::E_, 4, ROUND_E_BITS, round_without_e_bits as Mutant),
    ] {
        let sums = |i: usize, k: usize| {
            let s = state_before(op, &w, i);
            let [a, b, c, d, e, _, _, h] = s;
            let mut cells = bits_of(s[slot]);
            cells[k] = 2;
            cells[k + 1] = 0;
            let big_sigma = |x: u32, kind: usize| {
                if kind == 2 + slot / 4 {
                    sigma_cells(&cells, kind)
                } else {
                    i128::from(sigma(x, kind))
                }
            };
            let temp1 = i128::from(h)
                + big_sigma(e, 3)
                + i128::from(ch_of(s))
                + i128::from(K[i])
                + i128::from(w[i]);
            let sum_a = temp1 + big_sigma(a, 2) + i128::from(maj(a, b, c));
            (sum_a, i128::from(d) + temp1)
        };
        let (i, k) = (0..64)
            .flat_map(|i| twin_bits(state_before(op, &w, i)[slot], true).map(move |k| (i, k)))
            .find(|&(i, k)| {
                let (sum_a, sum_e) = sums(i, k);
                let out = round(state_before(op, &w, i), w[i], K[i]);
                (0..CARRY_BYTE_LIMIT).contains(&sum_a)
                    && (0..CARRY_BYTE_LIMIT).contains(&sum_e)
                    && (sum_a as u32, sum_e as u32) != (out[0], out[4])
            })
            .expect("a round whose word has twin bits and whose sums keep byte carries");
        let (sum_a, sum_e) = sums(i, k);
        let mut t = honest.clone();
        set(&mut t.round, i, column + k, FE::from(2u64));
        set(&mut t.round, i, column + k + 1, FE::zero());
        let (a2, e2) = put_round_sums(&mut t.round, i, sum_a, sum_e);
        let [a, b, c, _, e, f, g, _] = state_before(op, &w, i);
        rechain(&mut t, op, i + 1, [a2, a, b, c, e2, e, f, g], &w);
        let mut forged = bench_of(&[ONE], t, sha256::bus_interactions(), core_constraints);
        let v = judge(&forged);
        assert!(
            v.left.is_empty() && v.unanswered.is_empty() && v.preprocessed.is_empty(),
            "{name}: {v:?}"
        );
        assert_eq!(
            v.broken,
            vec![(sha256::ROUND_NAME.to_string(), i, checks.start + k)],
            "{name}: {v:?}"
        );
        forged.piece_mut(sha256::ROUND_NAME).constraints = Some(mutant);
        let v = judge(&forged);
        assert!(v.accepted(), "{name} mutant: {v:?}");
        assert_ne!(final_state(&forged, STATE), op.result(), "{name}");
    }
}

/// ★ A bit of a schedule row's `w[i−15]` or `w[i−2]` that is no bit, as in
/// [`a_round_bit_that_is_no_bit_forges_a_round`]: the looked-up word is
/// unchanged, σ0 or σ1 reads the 2, so the row's `out` moves, its carry
/// still a byte. The row is word 62's or 63's, which only its round reads;
/// that round takes the forged word, and the later rounds and the
/// feed-forward follow. Refused by that one bit check alone. Mutant: the 32
/// bit checks of that word taken out, accepted, with a wrong result in
/// memory.
fn a_schedule_bit_that_is_no_bit_forges_a_word() {
    use executor::sha256::sigma;
    use sha256_schedule as sc;
    let ops = honest_ops(&[ONE]);
    let op = &ops[0];
    let w = executor::sha256::schedule(&op.message);
    let honest = tables_of(&ops);
    for i in [62, 63] {
        assert_eq!(sc::amount(i), 1, "only round {i} reads w[{i}]");
    }
    type Mutant = fn(&[FE]) -> Vec<FE>;
    for (name, column, back, kind, checks, mutant) in [
        (
            "w[i-15]",
            sc::B15,
            15usize,
            0usize,
            SCHEDULE_B15_BITS,
            schedule_without_b15_bits as Mutant,
        ),
        (
            "w[i-2]",
            sc::B2,
            2,
            1,
            SCHEDULE_B2_BITS,
            schedule_without_b2_bits as Mutant,
        ),
    ] {
        let sum = |i: usize, k: usize| {
            let mut cells = bits_of(w[i - back]);
            cells[k] = 2;
            cells[k + 1] = 0;
            let small_sigma = |x: u32, which: usize| {
                if which == kind {
                    sigma_cells(&cells, which)
                } else {
                    i128::from(sigma(x, which))
                }
            };
            i128::from(w[i - 16])
                + small_sigma(w[i - 15], 0)
                + i128::from(w[i - 7])
                + small_sigma(w[i - 2], 1)
        };
        let (i, k) = [62usize, 63]
            .into_iter()
            .flat_map(|i| twin_bits(w[i - back], false).map(move |k| (i, k)))
            .find(|&(i, k)| {
                let s = sum(i, k);
                (0..CARRY_BYTE_LIMIT).contains(&s) && s as u32 != w[i]
            })
            .expect("a word with twin bits whose sum keeps a byte carry");
        let total = sum(i, k);
        let out = total as u32;
        let row = i - 16;
        assert_eq!(get(&honest.schedule, row, sc::INDEX), FE::from(i as u64));
        let mut t = honest.clone();
        set(&mut t.schedule, row, column + k, FE::from(2u64));
        set(&mut t.schedule, row, column + k + 1, FE::zero());
        set(
            &mut t.schedule,
            row,
            sc::OUT,
            FE::from(u64::from(out & 0xFFFF)),
        );
        set(
            &mut t.schedule,
            row,
            sc::OUT + 1,
            FE::from(u64::from(out >> 16)),
        );
        set(
            &mut t.schedule,
            row,
            sc::CARRY,
            FE::from((total >> 32) as u64),
        );
        let mut forged_w = w;
        forged_w[i] = out;
        rechain(&mut t, op, i, state_before(op, &w, i), &forged_w);
        let mut forged = bench_of(&[ONE], t, sha256::bus_interactions(), core_constraints);
        let v = judge(&forged);
        assert!(
            v.left.is_empty() && v.unanswered.is_empty() && v.preprocessed.is_empty(),
            "{name}: {v:?}"
        );
        assert_eq!(
            v.broken,
            vec![(sha256::SCHEDULE_NAME.to_string(), row, checks.start + k)],
            "{name}: {v:?}"
        );
        forged.piece_mut(sha256::SCHEDULE_NAME).constraints = Some(mutant);
        let v = judge(&forged);
        assert!(v.accepted(), "{name} mutant: {v:?}");
        assert_ne!(final_state(&forged, STATE), op.result(), "{name}");
    }
}

/// ★ The round's other carry: `e'` one above the true word, `CARRY_E` the
/// field element that balances its identity (the true carry less `2^−32`);
/// the later rounds and the feed-forward follow. Refused by the carries'
/// `ARE_BYTES` alone. Mutant: that send taken out, accepted, with a wrong
/// result in memory.
fn a_round_e_carry_that_is_no_byte_forges_a_round() {
    use sha256_round as r;
    let ops = honest_ops(&[ONE]);
    let op = &ops[0];
    let w = executor::sha256::schedule(&op.message);
    let honest = tables_of(&ops);
    let i = (1..63)
        .find(|&i| get(&honest.round, i, r::OUT_E).canonical_u64() < 0xFFFF)
        .expect("a round whose e' low half does not wrap");
    let mut t = honest.clone();
    add(&mut t.round, i, r::OUT_E, 1);
    let carry = get(&t.round, i, r::CARRY_E) - FE::from(TWO_32).inv().expect("2^32 is invertible");
    set(&mut t.round, i, r::CARRY_E, carry);
    let mut s = state_before(op, &w, i + 1);
    s[4] += 1;
    rechain(&mut t, op, i + 1, s, &w);
    let b = bench_of(&[ONE], t, sha256::bus_interactions(), core_constraints);
    let v = judge(&b);
    assert!(
        v.left.is_empty() && v.broken.is_empty() && v.preprocessed.is_empty(),
        "{v:?}"
    );
    assert!(
        v.unanswered.len() == 1
            && v.unanswered[0].0 == u64::from(BusId::AreBytes)
            && v.unanswered[0].1.get(1) == Some(&carry.canonical_u64()),
        "{v:?}"
    );

    let carries = r::bus_interactions()
        .into_iter()
        .filter(|bi| {
            !(bi.bus_id == u64::from(BusId::AreBytes)
                && bi.values.get(1) == Some(&super::sha256_common::col(r::CARRY_E)))
        })
        .collect::<Vec<_>>();
    assert_eq!(
        carries.len() + 1,
        r::bus_interactions().len(),
        "one carry send taken out"
    );
    let b = b.with_interactions(sha256::ROUND_NAME, carries);
    let v = judge(&b);
    assert!(v.accepted(), "mutant: {v:?}");
    assert_ne!(final_state(&b, STATE), op.result());
}

/// ★ The round's other byte columns: `c`, `f` or `g` held with byte 0 as
/// `256 + x0` and byte 1 as `x1 − 1`, as `b` is in
/// [`a_round_byte_that_is_no_byte_forges_maj`]: the word the chain passes on
/// is unchanged, while the one lookup reading the column (`c ∧ (a ⊕ b)`,
/// `e ∧ f`, `¬e ∧ g`) takes a word 256 lower, so Maj or Ch moves and `a'`
/// (for Ch, `e'` too) with it; the later rounds and the feed-forward follow.
/// Refused on `BYTE_ALU` alone (the lookups with an operand no byte).
/// Mutant: BITWISE's AND and XOR rows extended past bytes
/// ([`judge_wide`]), accepted, with a wrong result in memory.
fn a_round_byte_of_c_f_or_g_that_is_no_byte_forges_a_round() {
    use executor::sha256::{K, sigma};
    use sha256_round as r;
    let ops = honest_ops(&[ONE]);
    let op = &ops[0];
    let w = executor::sha256::schedule(&op.message);
    let honest = tables_of(&ops);
    for (name, column, slot) in [("c", r::C, 2usize), ("f", r::FF, 5), ("g", r::G, 6)] {
        let (i, s, seen) = (0..64)
            .map(|i| (i, state_before(op, &w, i)))
            .find_map(|(i, s)| {
                if (s[slot] >> 8) & 0xFF == 0 {
                    return None;
                }
                let mut seen = s;
                seen[slot] = s[slot] - 256;
                let moved = (ch_of(seen), maj(seen[0], seen[1], seen[2]))
                    != (ch_of(s), maj(s[0], s[1], s[2]));
                moved.then_some((i, s, seen))
            })
            .expect("a round whose word borrows and whose Ch or Maj moves");
        let [a, b, c, d, e, f, g, h] = s;
        let mut t = honest.clone();
        set(
            &mut t.round,
            i,
            column,
            FE::from(u64::from(s[slot] & 0xFF) + 256),
        );
        set(
            &mut t.round,
            i,
            column + 1,
            FE::from(u64::from((s[slot] >> 8) & 0xFF) - 1),
        );
        for (col, x) in [
            (r::C_AND_A_XOR_B, seen[2] & (a ^ b)),
            (r::E_AND_F, e & seen[5]),
            (r::NOT_E_AND_G, !e & seen[6]),
        ] {
            for j in 0..4 {
                set(
                    &mut t.round,
                    i,
                    col + j,
                    FE::from(u64::from((x >> (8 * j)) & 0xFF)),
                );
            }
        }
        let temp1 = i128::from(h)
            + i128::from(sigma(e, 3))
            + i128::from(ch_of(seen))
            + i128::from(K[i])
            + i128::from(w[i]);
        let sum_a = temp1 + i128::from(sigma(a, 2)) + i128::from(maj(a, b, seen[2]));
        let (a2, e2) = put_round_sums(&mut t.round, i, sum_a, i128::from(d) + temp1);
        rechain(&mut t, op, i + 1, [a2, a, b, c, e2, e, f, g], &w);
        let forged = bench_of(&[ONE], t, sha256::bus_interactions(), core_constraints);
        let v = judge(&forged);
        assert!(
            v.left.is_empty() && v.broken.is_empty() && v.preprocessed.is_empty(),
            "{name}: {v:?}"
        );
        assert!(
            !v.unanswered.is_empty()
                && v.unanswered.iter().all(|(bus, tuple)| {
                    *bus == u64::from(BusId::ByteAlu)
                        && tuple.iter().skip(1).take(2).any(|&x| x >= 256)
                }),
            "{name}: {v:?}"
        );
        let v = judge_wide(&forged);
        assert!(v.accepted(), "{name} mutant: {v:?}");
        assert_ne!(final_state(&forged, STATE), op.result(), "{name}");
    }
}

/// `interactions` without the one `IS_HALF` send on `column`.
fn without_half(interactions: Vec<BusInteraction>, column: usize) -> Vec<BusInteraction> {
    let n = interactions.len();
    let kept: Vec<BusInteraction> = interactions
        .into_iter()
        .filter(|bi| {
            !(bi.bus_id == u64::from(BusId::IsHalfword)
                && bi.values == vec![super::sha256_common::col(column)])
        })
        .collect();
    assert_eq!(kept.len() + 1, n, "one IS_HALF send taken out");
    kept
}

/// ★ A round output half that is no half: round 63's `a'` (or `e'`) moved by
/// `2^32` in its high half, up where the core's feed-forward carry for that
/// word is 0 and down where it is 1, the round's carry the other way; the
/// core's `LAST` takes the moved word and its feed-forward carry absorbs
/// it, so memory gets the true result. Refused by that half's `IS_HALF`
/// alone. (For rounds 0..62 the next round's bits of `a` and `e` would
/// refuse it too: round 63 is the one row where the half check stands
/// alone.) Mutant: that send taken out, accepted, memory still the true
/// result: the check keeps the trace canonical rather than stopping a wrong
/// digest.
fn a_round_half_that_is_no_half_is_refused() {
    use sha256_round as r;
    let ops = honest_ops(&[ONE]);
    let op = &ops[0];
    let honest = tables_of(&ops);
    const ROW: usize = 63;
    for (name, out, carry, word) in [
        ("a'", r::OUT_A, r::CARRY_A, 0usize),
        ("e'", r::OUT_E, r::CARRY_E, 4),
    ] {
        let mut t = honest.clone();
        let up = get(&t.core, 0, sha256::CARRY + word) == FE::zero();
        let moved = |x: FE, k: u64| if up { x + FE::from(k) } else { x - FE::from(k) };
        let back = |x: FE, k: u64| if up { x - FE::from(k) } else { x + FE::from(k) };
        let hi = moved(get(&t.round, ROW, out + 1), 1 << 16);
        set(&mut t.round, ROW, out + 1, hi);
        let c = back(get(&t.round, ROW, carry), 1);
        assert!(
            c.canonical_u64() < 256,
            "{name}: the round's carry stays a byte"
        );
        set(&mut t.round, ROW, carry, c);
        let last = moved(get(&t.core, 0, sha256::LAST + word), TWO_32);
        set(&mut t.core, 0, sha256::LAST + word, last);
        let fed = moved(get(&t.core, 0, sha256::CARRY + word), 1);
        set(&mut t.core, 0, sha256::CARRY + word, fed);
        let b = bench_of(&[ONE], t, sha256::bus_interactions(), core_constraints);
        let v = judge(&b);
        assert!(
            v.left.is_empty() && v.broken.is_empty() && v.preprocessed.is_empty(),
            "{name}: {v:?}"
        );
        assert_eq!(
            v.unanswered,
            vec![(u64::from(BusId::IsHalfword), vec![hi.canonical_u64()])],
            "{name}: {v:?}"
        );
        let b = b.with_interactions(
            sha256::ROUND_NAME,
            without_half(r::bus_interactions(), out + 1),
        );
        let v = judge(&b);
        assert!(v.accepted(), "{name} mutant: {v:?}");
        assert_eq!(final_state(&b, STATE), op.result(), "{name}");
    }
}

/// ★ The schedule's range-only cells, on word 63's row (only round 63 reads
/// it). `out` moved up by `2^32` in its high half with the carry one lower,
/// round 63's `W` the moved word and its two carries one higher, memory the
/// true result: refused by that half's `IS_HALF` alone (mutant: that send
/// taken out, accepted, memory still the true result). `out` one higher with
/// the carry the field element that balances (the true carry less `2^−32`),
/// round 63 on the forged word: refused by the `ARE_BYTES` pair of the index
/// offset and the carry alone (mutant: that send taken out, accepted, with a
/// wrong result in memory).
fn a_schedule_half_or_carry_out_of_range_is_refused() {
    use sha256_round as r;
    use sha256_schedule as sc;
    const I: usize = 63;
    let row = I - 16;
    let ops = honest_ops(&[ONE]);
    let op = &ops[0];
    let w = executor::sha256::schedule(&op.message);
    let honest = tables_of(&ops);
    assert_eq!(sc::amount(I), 1, "only round 63 reads w[63]");
    assert_eq!(get(&honest.schedule, row, sc::INDEX), FE::from(I as u64));

    let mut t = honest.clone();
    let carry = get(&t.schedule, row, sc::CARRY);
    assert_ne!(carry, FE::zero(), "word 63's sum carries");
    let hi = get(&t.schedule, row, sc::OUT + 1) + FE::from(1u64 << 16);
    set(&mut t.schedule, row, sc::OUT + 1, hi);
    set(&mut t.schedule, row, sc::CARRY, carry - FE::one());
    add(&mut t.round, I, r::W, TWO_32);
    add(&mut t.round, I, r::CARRY_A, 1);
    add(&mut t.round, I, r::CARRY_E, 1);
    let b = bench_of(&[ONE], t, sha256::bus_interactions(), core_constraints);
    let v = judge(&b);
    assert!(
        v.left.is_empty() && v.broken.is_empty() && v.preprocessed.is_empty(),
        "half: {v:?}"
    );
    assert_eq!(
        v.unanswered,
        vec![(u64::from(BusId::IsHalfword), vec![hi.canonical_u64()])],
        "half: {v:?}"
    );
    let b = b.with_interactions(
        sha256::SCHEDULE_NAME,
        without_half(sc::bus_interactions(), sc::OUT + 1),
    );
    let v = judge(&b);
    assert!(v.accepted(), "half mutant: {v:?}");
    assert_eq!(final_state(&b, STATE), op.result());

    let mut t = honest.clone();
    assert!(
        get(&t.schedule, row, sc::OUT).canonical_u64() < 0xFFFF,
        "w[63]'s low half does not wrap"
    );
    add(&mut t.schedule, row, sc::OUT, 1);
    let carry =
        get(&t.schedule, row, sc::CARRY) - FE::from(TWO_32).inv().expect("2^32 is invertible");
    set(&mut t.schedule, row, sc::CARRY, carry);
    let mut forged_w = w;
    forged_w[I] += 1;
    rechain(&mut t, op, I, state_before(op, &w, I), &forged_w);
    let b = bench_of(&[ONE], t, sha256::bus_interactions(), core_constraints);
    let v = judge(&b);
    assert!(
        v.left.is_empty() && v.broken.is_empty() && v.preprocessed.is_empty(),
        "carry: {v:?}"
    );
    assert_eq!(
        v.unanswered,
        vec![(
            u64::from(BusId::AreBytes),
            vec![(I - 16) as u64, carry.canonical_u64()]
        )],
        "carry: {v:?}"
    );
    let sends = sc::bus_interactions()
        .into_iter()
        .filter(|bi| bi.bus_id != u64::from(BusId::AreBytes))
        .collect::<Vec<_>>();
    assert_eq!(
        sends.len() + 1,
        sc::bus_interactions().len(),
        "one ARE_BYTES send taken out"
    );
    let b = b.with_interactions(sha256::SCHEDULE_NAME, sends);
    let v = judge(&b);
    assert!(v.accepted(), "carry mutant: {v:?}");
    assert_ne!(final_state(&b, STATE), op.result());
}

/// ★ The chain's end: the core's `LAST[0]` one off, its feed-forward output
/// and carry following it (the core's own row holds and memory takes the
/// moved word), round 63 intact: refused on `ShaRound` alone.
fn the_core_takes_the_last_rounds_state() {
    let ops = honest_ops(&[ONE]);
    let op = &ops[0];
    let mut t = tables_of(&ops);
    let moved = (get(&t.core, 0, sha256::LAST).canonical_u64() as u32).wrapping_add(1);
    let sum = u64::from(op.state_words()[0]) + u64::from(moved);
    set(&mut t.core, 0, sha256::LAST, FE::from(u64::from(moved)));
    set(&mut t.core, 0, sha256::CARRY, FE::from(sum >> 32));
    for (j, byte) in (sum as u32).to_be_bytes().into_iter().enumerate() {
        set(&mut t.core, 0, sha256::OUT + j, FE::from(u64::from(byte)));
    }
    let b = bench_of(&[ONE], t, sha256::bus_interactions(), core_constraints);
    let v = judge(&b);
    assert!(v.refused_only_on(BusId::ShaRound), "{v:?}");
}

/// ★ The schedule's index offset `INDEX − 16` needs no bound beyond its
/// `ARE_BYTES` send, and does not rest on it: a row at `INDEX = 15` (`MU =
/// 1`, every other cell 0, so its carry is 0) sends the offset `−1`, which
/// that send refuses alone among the lookups; with that send taken out the
/// row is still refused on `ShaM`, where its look-back at `w[−1]` names an
/// index no provider offers (the core offers words 0..15, schedule rows from
/// 16 on).
fn a_schedule_row_below_sixteen_looks_back_at_no_word() {
    use sha256_schedule as sc;
    let ops = honest_ops(&[ONE]);
    let mut t = tables_of(&ops);
    let row = 48;
    for c in 0..sc::WIDTH {
        assert_eq!(get(&t.schedule, row, c), FE::zero(), "row {row} is padding");
    }
    set(&mut t.schedule, row, sc::TS, FE::from(TS));
    set(&mut t.schedule, row, sc::INDEX, FE::from(15u64));
    set(&mut t.schedule, row, sc::MU, FE::one());
    let minus_one = (FE::zero() - FE::one()).canonical_u64();
    let b = bench_of(&[ONE], t, sha256::bus_interactions(), core_constraints);
    let v = judge(&b);
    assert!(v.broken.is_empty() && v.preprocessed.is_empty(), "{v:?}");
    assert_eq!(
        v.unanswered,
        vec![(u64::from(BusId::AreBytes), vec![minus_one])],
        "{v:?}"
    );
    let negative = |v: &Verdict| {
        v.left_on(BusId::ShaM)
            .iter()
            .any(|(tuple, _)| tuple.get(2) == Some(&minus_one))
    };
    assert!(negative(&v), "{v:?}");
    let sends = sc::bus_interactions()
        .into_iter()
        .filter(|bi| bi.bus_id != u64::from(BusId::AreBytes))
        .collect::<Vec<_>>();
    let b = b.with_interactions(sha256::SCHEDULE_NAME, sends);
    let v = judge(&b);
    assert!(v.unanswered.is_empty() && v.broken.is_empty(), "{v:?}");
    assert!(negative(&v), "still refused on ShaM: {v:?}");
}

/// ★ The low limb of each half check: round 0's `a'` and word 63's `out`
/// held as `(lo + 2^16, hi − 1)`, the same word on every bus, so nothing
/// moves but the low limb; refused by that limb's `IS_HALF` alone. Mutant:
/// that send taken out, accepted, memory the true result.
fn a_low_half_that_is_no_half_is_refused() {
    use sha256_round as r;
    use sha256_schedule as sc;
    let ops = honest_ops(&[ONE]);
    let op = &ops[0];
    let honest = tables_of(&ops);
    for (name, table, row, out) in [
        (sha256::ROUND_NAME, "round", 0usize, r::OUT_A),
        (sha256::SCHEDULE_NAME, "schedule", 63 - 16, sc::OUT),
    ] {
        let mut t = honest.clone();
        let cells = if table == "round" {
            &mut t.round
        } else {
            &mut t.schedule
        };
        let hi = get(cells, row, out + 1);
        assert_ne!(hi, FE::zero(), "{table}: a high half to borrow from");
        let lo = get(cells, row, out) + FE::from(1u64 << 16);
        set(cells, row, out, lo);
        set(cells, row, out + 1, hi - FE::one());
        let b = bench_of(&[ONE], t, sha256::bus_interactions(), core_constraints);
        let v = judge(&b);
        assert!(
            v.left.is_empty() && v.broken.is_empty() && v.preprocessed.is_empty(),
            "{table}: {v:?}"
        );
        assert_eq!(
            v.unanswered,
            vec![(u64::from(BusId::IsHalfword), vec![lo.canonical_u64()])],
            "{table}: {v:?}"
        );
        let all = if table == "round" {
            r::bus_interactions()
        } else {
            sc::bus_interactions()
        };
        let b = b.with_interactions(name, without_half(all, out));
        let v = judge(&b);
        assert!(v.accepted(), "{table} mutant: {v:?}");
        assert_eq!(final_state(&b, STATE), op.result(), "{table}");
    }
}

/// ★ A surplus schedule row: `INDEX = 64`, `MU = 1`, `AMOUNT = 0`, computing
/// `w[64]` honestly from words 48, 49, 57 and 62 (their providers' `AMOUNT`
/// one higher for the extra reads). Accepted, memory the true result: no
/// round reads an index above 63 (`ShaK` holds a round's index to 0..63) and
/// the row offers nothing, so it is surplus work that changes no round
/// input.
#[test]
fn a_surplus_schedule_row_changes_nothing() {
    use executor::sha256::sigma;
    use sha256_schedule as sc;
    let ops = honest_ops(&[ONE]);
    let op = &ops[0];
    let w = executor::sha256::schedule(&op.message);
    let mut t = tables_of(&ops);
    let row = 48;
    for c in 0..sc::WIDTH {
        assert_eq!(get(&t.schedule, row, c), FE::zero(), "row {row} is padding");
    }
    let sum = u64::from(w[48])
        + u64::from(sigma(w[49], 0))
        + u64::from(w[57])
        + u64::from(sigma(w[62], 1));
    let out = sum as u32;
    let mut cells = vec![0u64; sc::WIDTH];
    cells[sc::TS] = TS;
    cells[sc::INDEX] = 64;
    cells[sc::BACK7] = u64::from(w[57]);
    cells[sc::BACK16] = u64::from(w[48]);
    super::sha256_common::put_bits(&mut cells, sc::B15, u64::from(w[49]), 32);
    super::sha256_common::put_bits(&mut cells, sc::B2, u64::from(w[62]), 32);
    cells[sc::OUT] = u64::from(out & 0xFFFF);
    cells[sc::OUT + 1] = u64::from(out >> 16);
    cells[sc::CARRY] = sum >> 32;
    cells[sc::MU] = 1;
    for (c, x) in cells.into_iter().enumerate() {
        set(&mut t.schedule, row, c, FE::from(x));
    }
    for i in [48, 49, 57, 62] {
        assert_eq!(get(&t.schedule, i - 16, sc::INDEX), FE::from(i as u64));
        add(&mut t.schedule, i - 16, sc::AMOUNT, 1);
    }
    let b = bench_of(&[ONE], t, sha256::bus_interactions(), core_constraints);
    let v = judge(&b);
    assert!(v.accepted(), "{v:?}");
    assert_eq!(final_state(&b, STATE), op.result());
}

/// ★ A live schedule row's `AMOUNT` may be any field element and its word is
/// still the true one: the row of index 40 copied into a padding row with
/// `AMOUNT = p − 1` (an offer that acts as a read), its original and the four
/// rows it reads (38, 33, 25, 24) one higher, is accepted with the true
/// result; the same copy with its output moved by one is refused.
#[test]
fn a_live_schedule_rows_amount_may_be_any_element() {
    use sha256_schedule as sc;
    let ops = honest_ops(&[ONE]);
    let op = &ops[0];
    let (from, to) = (40 - 16, 48);
    let copied = |out_delta: u64| {
        let mut t = tables_of(&ops);
        for c in 0..sc::WIDTH {
            assert_eq!(get(&t.schedule, to, c), FE::zero(), "row {to} is padding");
            let x = get(&t.schedule, from, c);
            set(&mut t.schedule, to, c, x);
        }
        set(&mut t.schedule, to, sc::AMOUNT, FE::zero() - FE::one());
        for i in [40, 38, 33, 25, 24] {
            assert_eq!(get(&t.schedule, i - 16, sc::INDEX), FE::from(i as u64));
            add(&mut t.schedule, i - 16, sc::AMOUNT, 1);
        }
        add(&mut t.schedule, to, sc::OUT, out_delta);
        bench_of(&[ONE], t, sha256::bus_interactions(), core_constraints)
    };
    let b = copied(0);
    let v = judge(&b);
    assert!(v.accepted(), "{v:?}");
    assert_eq!(final_state(&b, STATE), op.result());
    let v = judge(&copied(1));
    assert!(!v.accepted(), "a moved output: {v:?}");
}

/// ★ The round and schedule chips' own constraints (upstream's mutations):
/// a core result byte moved to 256 (it breaks the feed-forward identity; the
/// byte check itself is a lookup this per-table evaluator does not see, see
/// `a_result_byte_that_is_no_byte_writes_a_wrong_word`), a round output off,
/// a bit of `a` or of `w[i−15]` that is 2: each breaks its table's
/// constraints.
#[test]
fn round_and_schedule_mutations_break_their_constraints() {
    fn holds(eval: fn(&[FE]) -> Vec<FE>, t: &Table) -> bool {
        (0..t.num_rows()).all(|r| {
            let row: Vec<FE> = (0..t.main_table.width).map(|c| get(t, r, c)).collect();
            eval(&row).iter().all(|x| *x == FE::zero())
        })
    }
    let ops: Vec<Operation> = (0..3u64)
        .map(|i| Operation {
            timestamp: 400 + 4 * i,
            state_addr: 0x1000,
            message_addr: 0x2000,
            state: std::array::from_fn(|j| (j * 17 + i as usize) as u8),
            message: std::array::from_fn(|j| (j * 23 + i as usize) as u8),
        })
        .collect();
    let mut core = sha256::generate(&ops);
    assert!(holds(core_constraints, &core));
    set(&mut core, 0, sha256::OUT, FE::from(256u64));
    assert!(!holds(core_constraints, &core));
    let mut rounds = sha256_round::generate(&ops);
    assert!(holds(round_constraints, &rounds));
    set(&mut rounds, 0, sha256_round::OUT_A, FE::from(2u64));
    assert!(!holds(round_constraints, &rounds));
    let mut schedule = sha256_schedule::generate(&ops);
    assert!(holds(schedule_constraints, &schedule));
    set(&mut schedule, 0, sha256_schedule::B15, FE::from(2u64));
    assert!(!holds(schedule_constraints, &schedule));
    let mut round_bits = sha256_round::generate(&ops);
    set(&mut round_bits, 0, sha256_round::A, FE::from(2u64));
    assert!(!holds(round_constraints, &round_bits));
}

// ---- the reference ----

/// ★ The executor's compression, padded, is `sha2`'s SHA-256 on 600 inputs
/// of every length from 0 to 299 bytes (two of each length).
#[test]
fn the_executors_compression_is_sha2s() {
    use sha2::Digest;
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for len in 0..300usize {
        for _ in 0..2 {
            let input: Vec<u8> = (0..len).map(|_| next() as u8).collect();
            let mut padded = input.clone();
            padded.push(0x80);
            while padded.len() % 64 != 56 {
                padded.push(0);
            }
            padded.extend_from_slice(&((len as u64) * 8).to_be_bytes());
            let mut state = [0u8; 32];
            for (i, w) in executor::sha256::IV.iter().enumerate() {
                state[4 * i..4 * i + 4].copy_from_slice(&w.to_be_bytes());
            }
            for block in padded.chunks_exact(64) {
                executor::sha256::compress(&mut state, block.try_into().unwrap());
            }
            let digest: [u8; 32] = sha2::Sha256::digest(&input).into();
            assert_eq!(state, digest, "len {len}");
        }
    }
}

/// The bitwise lookups the three counted tables declare for a call are the
/// ones their rows send, as a multiset: what BITWISE's multiplicities are
/// counted from.
#[test]
fn the_declared_bitwise_lookups_are_the_sent_ones() {
    use super::bitwise::BitwiseOperationType as Ty;
    let ops = honest_ops(&[
        ONE,
        Call {
            ts: TS + 4,
            state: STATE,
            block: BLOCK + 64,
        },
    ]);
    let mut declared: HashMap<(u64, Vec<u64>), i64> = HashMap::new();
    for op in sha256::bitwise_ops(&ops) {
        let (bus, tuple) = match op.lookup_type {
            Ty::AreBytes => (BusId::AreBytes, vec![op.x as u64, op.y as u64]),
            Ty::IsHalf => (BusId::IsHalfword, vec![op.x as u64 | (op.y as u64) << 8]),
            Ty::ByteAluAnd => (
                BusId::ByteAlu,
                vec![
                    u64::from(alu_op::AND),
                    op.x as u64,
                    op.y as u64,
                    (op.x & op.y) as u64,
                ],
            ),
            Ty::ByteAluXor => (
                BusId::ByteAlu,
                vec![
                    u64::from(alu_op::XOR),
                    op.x as u64,
                    op.y as u64,
                    (op.x ^ op.y) as u64,
                ],
            ),
            other => panic!("an unexpected lookup {other:?}"),
        };
        let mut tuple = tuple;
        while tuple.last() == Some(&0) {
            tuple.pop();
        }
        *declared.entry((u64::from(bus), tuple)).or_default() += 1;
    }
    let t = tables_of(&ops);
    let mut sent: HashMap<(u64, Vec<u64>), i64> = HashMap::new();
    for (table, interactions) in [
        (&t.core, sha256::bus_interactions()),
        (&t.round, sha256_round::bus_interactions()),
        (&t.schedule, sha256_schedule::bus_interactions()),
    ] {
        for r in 0..table.num_rows() {
            let g = |c: usize| *table.get_main(r, c);
            for bi in &interactions {
                let lookup = [BusId::AreBytes, BusId::IsHalfword, BusId::ByteAlu]
                    .iter()
                    .any(|&b| bi.bus_id == u64::from(b));
                if !lookup {
                    continue;
                }
                let m = multiplicity(&bi.multiplicity, &g);
                if m == FE::zero() {
                    continue;
                }
                assert_eq!(m, FE::one());
                let mut tuple: Vec<u64> = bi
                    .values
                    .iter()
                    .flat_map(|v| v.combine_from(g))
                    .map(|x: FE| x.canonical_u64())
                    .collect();
                while tuple.last() == Some(&0) {
                    tuple.pop();
                }
                *sent.entry((bi.bus_id, tuple)).or_default() += 1;
            }
        }
    }
    assert_eq!(declared, sent);
    let _ = P;
}

// ---- the card ----

/// ★ Each of the four tables' constraint programs, lowered to the card's
/// flat form, evaluates bit for bit as the prover's compiled folder on
/// random frames (the parity oracle the card's constraint kernel is checked
/// by).
#[test]
#[cfg(not(feature = "ext4"))] // the device program lowering is cubic-only
fn sha256_table_programs_lower_and_match_folders() {
    use math::field::element::FieldElement;
    use stark::constraint_ir::{DeviceProgram, eval_device_program};
    use stark::frame::Frame;
    use stark::proof::options::GoldilocksCubicProofOptions;
    use stark::table::TableView;
    use stark::traits::TransitionEvaluationContext;
    type Gl = super::types::GoldilocksField;
    type Ext3 = super::types::GoldilocksExtension;
    type Fp3 = FieldElement<Ext3>;

    let opts = GoldilocksCubicProofOptions::with_blowup(2)
        .map(crate::security_posture::stark_options)
        .expect("blowup=2 valid");
    let airs: Vec<crate::test_utils::LabeledAir> = vec![
        (sha256::NAME, Box::new(sha256::air(&opts))),
        (sha256::ROUND_NAME, Box::new(sha256::round_air(&opts))),
        (sha256::SCHEDULE_NAME, Box::new(sha256::schedule_air(&opts))),
        (sha256_k::NAME, Box::new(sha256::k_air(&opts))),
    ];
    /// SplitMix64.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn fp3(&mut self) -> Fp3 {
            crate::tables::types::fee3([
                FE::from(self.next()),
                FE::from(self.next()),
                FE::from(self.next()),
            ])
        }
    }
    let mut rng = Rng(0xDECA_FBAD);
    let enc = |x: &Fp3| {
        let limbs = x.value();
        [*limbs[0].value(), *limbs[1].value(), *limbs[2].value()]
    };
    for (label, air) in &airs {
        let n = air.context().num_transition_constraints;
        let num_base = air.num_base_transition_constraints();
        let (n_main, n_aux) = air.trace_layout();
        let dev = DeviceProgram::lower(air.constraint_program());
        assert_eq!(dev.roots.len(), n, "[{label}] one root per constraint");
        assert_eq!(dev.num_base as usize, num_base, "[{label}] num_base");
        for trial in 0..50 {
            let step = |rng: &mut Rng| {
                let main: Vec<FE> = (0..n_main).map(|_| FE::from(rng.next())).collect();
                let aux: Vec<Fp3> = (0..n_aux).map(|_| rng.fp3()).collect();
                TableView::new(vec![main], vec![aux])
            };
            let frame = Frame::<Gl, Ext3>::new(vec![step(&mut rng), step(&mut rng)]);
            let challenges = vec![rng.fp3(), rng.fp3()];
            let alphas: Vec<Fp3> = (0..air.max_bus_elements() + 2).map(|_| rng.fp3()).collect();
            let offset = rng.fp3();
            let main_raw: Vec<Vec<u64>> = (0..2)
                .map(|off| {
                    let s = frame.get_evaluation_step(off);
                    (0..n_main)
                        .map(|c| *s.get_main_evaluation_element(0, c).value())
                        .collect()
                })
                .collect();
            let aux_raw: Vec<Vec<[u64; 3]>> = (0..2)
                .map(|off| {
                    let s = frame.get_evaluation_step(off);
                    (0..n_aux)
                        .map(|c| enc(s.get_aux_evaluation_element(0, c)))
                        .collect()
                })
                .collect();
            let rap_raw: Vec<[u64; 3]> = challenges.iter().map(enc).collect();
            let alpha_raw: Vec<[u64; 3]> = alphas.iter().map(enc).collect();
            let ctx = TransitionEvaluationContext::new_prover(
                frame.as_row_frame(),
                &challenges,
                &alphas,
                &offset,
            );
            let mut f_base = vec![FE::zero(); num_base];
            let mut f_ext = vec![Fp3::zero(); n];
            air.compute_transition_prover(&ctx, &mut f_base, &mut f_ext);
            let mut d_base = vec![0u64; num_base];
            let mut d_ext = vec![[0u64; 3]; n];
            eval_device_program(
                &dev,
                &main_raw,
                &aux_raw,
                &rap_raw,
                &alpha_raw,
                enc(&offset),
                &mut d_base,
                &mut d_ext,
            );
            for c in 0..num_base {
                assert_eq!(
                    d_base[c],
                    *f_base[c].value(),
                    "[{label}] base {c}, trial {trial}"
                );
            }
            for c in num_base..n {
                assert_eq!(d_ext[c], enc(&f_ext[c]), "[{label}] ext {c}, trial {trial}");
            }
        }
    }
}

/// The counted tables' cuts: a SHA256 table holds 2^17 calls, a
/// SHA256_ROUND table 2,048 (64 rows each), a SHA256_SCHEDULE table 2,730
/// (48 rows each, 131,040 rows), each at most 2^17 rows; one SHA256_K table
/// when there is a call, its 64 rows looked up once a call each.
#[test]
fn the_tables_are_cut_at_their_rows() {
    for (n, expected) in [
        (0usize, [0usize, 0, 0, 0]),
        (1, [1, 1, 1, 1]),
        (2048, [1, 1, 1, 1]),
        (2049, [1, 2, 1, 1]),
        (2730, [1, 2, 1, 1]),
        (2731, [1, 2, 2, 1]),
        (1 << 17, [1, 64, 49, 1]),
        ((1 << 17) + 1, [2, 65, 49, 1]),
    ] {
        assert_eq!(sha256::table_counts(n), expected, "{n} calls");
    }
    const {
        assert!(64 * sha256::ROUND_CALLS_PER_TABLE <= sha256::CUT_ROWS);
        assert!(48 * sha256::SCHEDULE_CALLS_PER_TABLE <= sha256::CUT_ROWS);
    }
    let ops = honest_ops(&[
        ONE,
        Call {
            ts: TS + 4,
            state: STATE,
            block: BLOCK + 64,
        },
        Call {
            ts: TS + 8,
            state: STATE,
            block: BLOCK + 128,
        },
    ]);
    let tables = sha256::tables(&ops);
    let heights: Vec<Vec<usize>> = tables
        .iter()
        .map(|ts| ts.iter().map(|t| t.num_rows()).collect())
        .collect();
    assert_eq!(heights, vec![vec![4], vec![256], vec![256], vec![64]]);
    assert_eq!(
        tables.each_ref().map(Vec::len),
        sha256::table_counts(ops.len())
    );
    let k = &tables[3][0];
    for r in 0..sha256_k::NUM_ROWS {
        assert_eq!(get(k, r, sha256_k::MU), FE::from(3u64));
    }
}

/// Each SHA-256 table forgery is refused. One case per forgery above (its doc comment says
/// which check refuses it); a failure names every case that failed.
#[test]
fn sha256_forgeries_are_refused() {
    crate::tables::run_cases!(
        a_forged_result_breaks_the_feed_forward,
        a_carry_that_is_no_bit_forges_a_result,
        mu_that_is_no_bit_is_refused,
        a_pointer_that_is_not_its_register_is_refused,
        a_compression_without_its_call_is_refused,
        a_block_that_is_not_memorys_is_refused,
        a_state_that_is_not_memorys_is_refused,
        a_block_byte_that_is_no_byte_forges_the_block,
        a_state_byte_that_is_no_byte_forges_the_state,
        a_result_byte_that_is_no_byte_writes_a_wrong_word,
        an_unaligned_block_reads_words_nothing_minted,
        an_unaligned_or_crossing_state_reads_words_nothing_minted,
        a_state_replaced_at_t_cannot_take_an_overlapping_block,
        a_round_constant_is_its_rounds,
        a_schedule_dependency_is_the_earlier_words,
        a_padding_row_cannot_offer_a_schedule_word,
        a_round_or_schedule_mu_that_is_no_bit_is_refused,
        a_round_carry_that_is_no_byte_forges_a_round,
        a_round_byte_that_is_no_byte_forges_maj,
        a_round_bit_that_is_no_bit_forges_a_round,
        a_schedule_bit_that_is_no_bit_forges_a_word,
        a_round_e_carry_that_is_no_byte_forges_a_round,
        a_round_byte_of_c_f_or_g_that_is_no_byte_forges_a_round,
        a_round_half_that_is_no_half_is_refused,
        a_schedule_half_or_carry_out_of_range_is_refused,
        the_core_takes_the_last_rounds_state,
        a_schedule_row_below_sixteen_looks_back_at_no_word,
        a_low_half_that_is_no_half_is_refused,
    );
}
