//! ★ BLAKE2B (`tables::blake2b`) and BLAKE2B_ROUND (`tables::blake2b_round`)
//! on traces with no proof, on the word format's bench
//! (`tables::word_memory_tests`): the pages, MEMW_W, the two BLAKE2b tables, a
//! stand-in CPU (its calls the verifier's) and a stand-in register file (its
//! values the verifier's). The bench answers the byte lookups by value, as
//! BITWISE's preprocessed rows do; every other bus must balance.
//!
//! Honest calls are accepted (EIP-152's vectors, zero rounds, the SIGMA wrap,
//! edge operands, calls cut across round tables) and memory ends holding the
//! compression. Each forgery is a malicious prover's edit of an honest bench,
//! otherwise well formed; where a check is named, a control with that check
//! taken out accepts the same forgery, so the check is what refuses it.

use std::collections::HashMap;

use stark::lookup::{BusInteraction, BusValue, Multiplicity};

use super::blake2b::{self, Blake2bOperation};
use super::blake2b_round::{self, Span};
use super::blake2b_round_tests::{Rng, abc, edge_blocks, round_eval};
use super::gpack::TraceForm;
use super::memw_w::{self, MemwWordConstraints, MemwWordRow, MessageKind, cols as mw};
use super::page::{DEFAULT_PAGE_SIZE, PageConfig};
use super::page_w::{self, FinalWordMap, FinalWordState, cols as pw};
use super::types::{BusId, FE};
use super::word_memory::{WORD_BYTES, column};
use super::word_memory_tests::{
    Bench, Piece, Table, Verdict, constraint_values, multiplicity, page_name, page_piece, table,
    verdict,
};
use executor::blake2::{BLAKE2B_SYSCALL_NUMBER, Block};

pub(crate) fn core_eval(row: &[FE]) -> Vec<FE> {
    constraint_values(&blake2b::Constraints, row)
}

fn memw_w_constraints(row: &[FE]) -> Vec<FE> {
    constraint_values(&MemwWordConstraints, row)
}

// ---- memory and calls ----

const TS: u64 = 40;
/// The data page.
const DATA: u64 = 0x40000;
/// The stack page's base: its low address word ends at `2^32`.
const STACK: u64 = 0xFFFF_FFFF_FFFC_0000;
const B0: u64 = DATA + 0x100;
const B1: u64 = DATA + 0x200;
const B2: u64 = DATA + 0x300;
const B3: u64 = DATA + 0x400;
/// The last block below the stack page's `2^32` boundary.
const TOP_BLOCK: u64 = STACK + (DEFAULT_PAGE_SIZE as u64 - 216);

/// A call as the verifier's stand-ins know it: its timestamp and x10.
#[derive(Clone, Copy, Debug)]
struct Call {
    ts: u64,
    ptr: u64,
}

/// The pages: the data page holding `blocks` (each at its address), the
/// stack page zero but for its own blocks.
fn pages_of(blocks: &[(u64, Block)]) -> Vec<PageConfig> {
    let mut data = vec![0u8; DEFAULT_PAGE_SIZE];
    let mut stack = vec![0u8; DEFAULT_PAGE_SIZE];
    for (at, block) in blocks {
        let (page, base) = if *at >= STACK {
            (&mut stack, STACK)
        } else {
            (&mut data, DATA)
        };
        for (i, w) in block.words().iter().enumerate() {
            let o = (at - base) as usize + 8 * i;
            page[o..o + 8].copy_from_slice(&w.to_le_bytes());
        }
    }
    vec![
        PageConfig::with_data(DATA, data),
        PageConfig::with_data(STACK, stack),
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

/// A scene: the blocks in memory before any call, the calls in order (each
/// call runs on memory as the earlier ones left it), and the round tables'
/// cut.
#[derive(Clone)]
struct Scene {
    blocks: Vec<(u64, Block)>,
    calls: Vec<Call>,
    cut: u64,
}

impl Scene {
    fn of(blocks: &[(u64, Block)]) -> Self {
        Scene {
            blocks: blocks.to_vec(),
            calls: blocks
                .iter()
                .enumerate()
                .map(|(k, &(ptr, _))| Call {
                    ts: TS + 8 * k as u64,
                    ptr,
                })
                .collect(),
            cut: 1 << 16,
        }
    }

    /// The honest operations: memory word by word as earlier calls left it.
    fn ops(&self) -> Vec<Blake2bOperation> {
        let mut memory: HashMap<u64, u64> = HashMap::new();
        for (at, block) in &self.blocks {
            for (i, w) in block.words().iter().enumerate() {
                memory.insert(at + 8 * i as u64, *w);
            }
        }
        self.calls
            .iter()
            .map(|c| {
                let words: [u64; 27] = std::array::from_fn(|i| {
                    memory.get(&(c.ptr + 8 * i as u64)).copied().unwrap_or(0)
                });
                let block = Block::from_words(&words);
                let out = block.result();
                for (i, w) in out.iter().enumerate() {
                    memory.insert(c.ptr + 8 * i as u64, *w);
                }
                Blake2bOperation {
                    timestamp: c.ts,
                    ptr: c.ptr,
                    block,
                }
            })
            .collect()
    }

    /// The two kinds' traces, as a forger may edit them.
    fn tables(&self) -> Tables {
        let ops = self.ops();
        let plan = blake2b::plan(&ops, self.cut);
        Tables {
            core: blake2b::generate(&ops, &plan.lasts),
            rounds: plan
                .tables
                .iter()
                .map(|s| blake2b_round::generate(s))
                .collect(),
        }
    }
}

/// The two kinds' traces of a bench.
#[derive(Clone)]
struct Tables {
    core: Table,
    rounds: Vec<Table>,
}

/// The pieces' checks, honest or a control with one taken out.
#[derive(Clone)]
struct Checks {
    core: Vec<BusInteraction>,
    core_eval: fn(&[FE]) -> Vec<FE>,
    round: Vec<BusInteraction>,
    round_eval: fn(&[FE]) -> Vec<FE>,
}

impl Checks {
    fn honest() -> Self {
        Checks {
            core: blake2b::bus_interactions(),
            core_eval,
            round: blake2b_round::bus_interactions(),
            round_eval,
        }
    }
}

/// A message on `MemWordMsg`: `(kind, key_lo, key_hi, timestamp, old, new)`.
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
            out.push((
                MessageKind::Access,
                v[1],
                v[2],
                v[3],
                word(v[4], v[5]),
                word(v[6], v[7]),
            ));
        }
    }
    out
}

/// `(STEP_0, STEP_1)` of `timestamp − old_timestamp − 1`.
fn step_columns(old_ts: u64, ts: u64) -> (FE, FE) {
    if old_ts < ts && ts - old_ts - 1 < 1 << 32 {
        let s = ts - old_ts - 1;
        (FE::from(s & 0xFFFF), FE::from(s >> 16))
    } else {
        (FE::from(ts) - FE::from(old_ts) - FE::one(), FE::zero())
    }
}

/// The bench of `tables` against the scene's calls: the core's word messages
/// replayed on the pages (a key that is not an aligned word of a page starts
/// from the message's own old word), PAGE_W's finals, the CPU's calls and
/// the register file's x10 at each call.
fn bench_of(scene: &Scene, tables: Tables, checks: &Checks) -> Bench {
    let pages = pages_of(&scene.blocks);
    let mut msgs = messages(&tables.core, &checks.core);
    msgs.sort_by_key(|m| m.3);
    let mut state: HashMap<(u64, u64), (u64, u64)> = HashMap::new();
    let mut rows = Vec::new();
    let mut keys = Vec::new();
    for (kind, lo, hi, ts, old, new) in msgs {
        let address = (lo < 1 << 32).then_some(lo | hi << 32);
        let minted =
            address.filter(|a| a.is_multiple_of(WORD_BYTES) && page_of(&pages, *a).is_some());
        let (_, cur_ts) = *state.entry((lo, hi)).or_insert_with(|| match minted {
            Some(a) => {
                let page = page_of(&pages, a).expect("a page");
                (
                    page_w::init_word(page, ((a - page.page_base) / WORD_BYTES) as usize),
                    0,
                )
            }
            None => (old, 0),
        });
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
        name: blake2b::NAME.into(),
        interactions: checks.core.clone(),
        trace: tables.core,
        preprocessed: Vec::new(),
        constraints: Some(checks.core_eval),
    });
    for (i, round) in tables.rounds.into_iter().enumerate() {
        pieces.push(Piece {
            name: format!("{}[{i}]", blake2b_round::NAME),
            interactions: checks.round.clone(),
            trace: round,
            preprocessed: Vec::new(),
            constraints: Some(checks.round_eval),
        });
    }
    pieces.push(cpu_piece(&scene.calls));
    pieces.push(regs_piece(&scene.calls));
    Bench { pieces }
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

/// The CPU's ECALLs: one BLAKE2B call at each call's timestamp.
fn cpu_piece(calls: &[Call]) -> Piece {
    let t = table(calls.len(), 2, |t, row| {
        t.main_table.set(row, 0, FE::from(calls[row].ts));
        t.main_table.set(row, 1, FE::one());
    });
    truth_piece(
        "CPU",
        vec![BusInteraction::sender(
            BusId::Ecall,
            Multiplicity::Column(1),
            vec![
                column(0),
                BusValue::constant(0),
                BusValue::constant(BLAKE2B_SYSCALL_NUMBER & 0xFFFF_FFFF),
                BusValue::constant(BLAKE2B_SYSCALL_NUMBER >> 32),
            ],
        )],
        t,
        2,
    )
}

/// The register file's answers: x10 at each call's timestamp.
fn regs_piece(calls: &[Call]) -> Piece {
    let t = table(calls.len(), 4, |t, row| {
        let c = calls[row];
        t.main_table.set(row, 0, FE::from(c.ptr & 0xFFFF_FFFF));
        t.main_table.set(row, 1, FE::from(c.ptr >> 32));
        t.main_table.set(row, 2, FE::from(c.ts));
        t.main_table.set(row, 3, FE::one());
    });
    let zeros = || std::iter::repeat_n(BusValue::constant(0), 6);
    let mut tuple = vec![column(0), column(1)];
    tuple.extend(zeros());
    tuple.extend([
        BusValue::constant(1),
        BusValue::constant(2 * blake2b::REGISTER),
        BusValue::constant(0),
        column(0),
        column(1),
    ]);
    tuple.extend(zeros());
    tuple.extend([
        column(2),
        BusValue::constant(0),
        BusValue::constant(1),
        BusValue::constant(0),
        BusValue::constant(0),
    ]);
    truth_piece(
        "REGS",
        vec![BusInteraction::receiver(
            BusId::Memw,
            Multiplicity::Column(3),
            tuple,
        )],
        t,
        3,
    )
}

fn honest_bench(scene: &Scene) -> Bench {
    bench_of(scene, scene.tables(), &Checks::honest())
}

/// Memory's word at `address` as the bench leaves it: the page's final.
fn final_word(b: &Bench, blocks: &[(u64, Block)], address: u64) -> u64 {
    let pages = pages_of(blocks);
    let page = page_of(&pages, address).expect("a page").page_base;
    let row = ((address - page) / WORD_BYTES) as usize;
    let name = page_name(page);
    let lo = b.get(&name, row, pw::FINI_LO).canonical_u64();
    let hi = b.get(&name, row, pw::FINI_HI).canonical_u64();
    lo | hi << 32
}

/// The vectors' calls and two edge blocks, one at the top of the stack
/// page's low word.
fn honest_blocks() -> Vec<(u64, Block)> {
    let mut rng = Rng(23);
    let edges = edge_blocks(&mut rng, 13);
    vec![
        (B0, abc(12, true)),
        (B1, abc(0, true)),
        (B2, abc(21, false)),
        (B3, edges[0]),
        (TOP_BLOCK, edges[1]),
    ]
}

// ---- honest benches ----

/// ★ Honest calls are accepted: EIP-152's "abc" at 12 rounds (f = 1), 0
/// rounds and 21 (f = 0, past the SIGMA wrap), all ones, and a random block
/// at the last 216 bytes below a `2^32` boundary; each call's 27 word
/// messages balance against MEMW_W and the pages, and memory ends holding
/// each compression.
#[test]
fn b2_honest_calls_are_accepted() {
    let blocks = honest_blocks();
    let scene = Scene::of(&blocks);
    let b = honest_bench(&scene);
    let v = verdict(&b);
    assert!(v.accepted(), "{v:?}");
    let messages = (0..b.piece("MEMW_W").trace.num_rows())
        .filter(|&r| b.get("MEMW_W", r, mw::MU_ACCESS) != FE::zero())
        .count();
    assert_eq!(messages, 27 * blocks.len());
    for (ptr, block) in &blocks {
        let out = block.result();
        for i in 0..8 {
            assert_eq!(final_word(&b, &blocks, ptr + 8 * i as u64), out[i]);
        }
    }
    // EIP-152's vector 5 in memory.
    assert_eq!(
        final_word(&b, &blocks, B0),
        u64::from_le_bytes([0xba, 0x80, 0xa5, 0x3f, 0x98, 0x1c, 0x4d, 0x0d])
    );
}

/// ★ A zero-round call balances alone (no round table): its start and end
/// cancel; and calls on the same block in a row (each on the h the last
/// left) balance with their rounds cut at 7 rows across tables.
#[test]
fn b2_zero_rounds_and_chained_calls_across_cuts() {
    let scene = Scene::of(&[(B0, abc(0, false))]);
    let tables = scene.tables();
    assert!(tables.rounds.is_empty());
    let v = verdict(&bench_of(&scene, tables, &Checks::honest()));
    assert!(v.accepted(), "{v:?}");

    let mut scene = Scene::of(&[(B0, abc(19, true))]);
    scene.calls = (0..3)
        .map(|k| Call {
            ts: TS + 8 * k,
            ptr: B0,
        })
        .collect();
    scene.cut = 7;
    let tables = scene.tables();
    assert_eq!(tables.rounds.len(), 9, "57 rounds at 7 a table");
    let v = verdict(&bench_of(&scene, tables, &Checks::honest()));
    assert!(v.accepted(), "{v:?}");
}

/// ★ The call table's pins: 490 columns, 2 constraints, 241 interactions
/// (the ECALL, x10, 27 word messages, 66 byte pairs, 144 XORs, the chain's
/// two ends of 67 values), every one at multiplicity A.
#[test]
fn b2_call_table_is_pinned() {
    use stark::constraints::builder::ConstraintSet;
    let v = blake2b::bus_interactions();
    assert_eq!(v.len(), blake2b::NUM_INTERACTIONS);
    assert_eq!(blake2b::WIDTH, 490);
    let count = |bus: BusId| v.iter().filter(|b| b.bus_id == u64::from(bus)).count();
    assert_eq!(count(BusId::Ecall), 1);
    assert_eq!(count(BusId::Memw), 1);
    assert_eq!(count(BusId::MemWordMsg), 27);
    assert_eq!(count(BusId::AreBytes), 66);
    assert_eq!(count(BusId::ByteAlu), 144);
    assert_eq!(count(BusId::Blake2bChain), 2);
    for bi in &v {
        assert!(matches!(bi.multiplicity, Multiplicity::Column(blake2b::A)));
        if bi.bus_id == u64::from(BusId::Blake2bChain) {
            assert_eq!(bi.values.len(), 67);
        }
    }
    assert_eq!(blake2b::Constraints.meta().len(), blake2b::NUM_CONSTRAINTS);
    // The caps are the executor's budget.
    assert_eq!(
        (blake2b::MAX_ROUND_TABLES << blake2b::CUT_LOG2) as u64,
        executor::blake2::MAX_ROUNDS
    );
}

/// ★ The call row's lookups are the ones `call_lookups` counts.
#[test]
fn b2_call_lookups_are_the_rows() {
    use std::collections::BTreeMap;
    let scene = Scene::of(&honest_blocks());
    let ops = scene.ops();
    let plan = blake2b::plan(&ops, 1 << 16);
    let core = blake2b::generate(&ops, &plan.lasts);
    let interactions = blake2b::bus_interactions();
    for (r, op) in ops.iter().enumerate() {
        let mut counted: BTreeMap<(bool, u8, u8), u64> = BTreeMap::new();
        blake2b::call_lookups(op, &plan.lasts[r], |xor, x, y| {
            *counted.entry((xor, x, y)).or_default() += 1;
        });
        let mut sent: BTreeMap<(bool, u8, u8), u64> = BTreeMap::new();
        let g = |c: usize| *core.get_main(r, c);
        for bi in &interactions {
            let t: Vec<u64> = bi
                .values
                .iter()
                .flat_map(|x| x.combine_from(g))
                .map(|x: FE| x.canonical_u64())
                .collect();
            if bi.bus_id == u64::from(BusId::ByteAlu) {
                assert_eq!(t[3], t[1] ^ t[2]);
                *sent.entry((true, t[1] as u8, t[2] as u8)).or_default() += 1;
            } else if bi.bus_id == u64::from(BusId::AreBytes) {
                *sent.entry((false, t[0] as u8, t[1] as u8)).or_default() += 1;
            }
        }
        assert_eq!(counted, sent, "call {r}");
        assert_eq!(counted.values().sum::<u64>(), 210);
    }
}

// Silence the unused-helper lint until the forgery tests use them.
#[allow(dead_code)]
fn _uses(_: Verdict, _: Span) {}
