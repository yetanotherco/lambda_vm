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
use super::blake2b_round;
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
            cut: blake2b::ROUND_CUT_ROWS as u64,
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

/// Honest rows for the word format's census (`word_memory_tests`): the
/// honest calls' BLAKE2B rows and the table's padding.
pub(in crate::tables) fn census_rows() -> Vec<Vec<FE>> {
    let ops = Scene::of(&honest_blocks()).ops();
    let plan = blake2b::plan(&ops, blake2b::ROUND_CUT_ROWS as u64);
    let core = blake2b::generate(&ops, &plan.lasts);
    (0..core.num_rows())
        .map(|r| (0..blake2b::WIDTH).map(|c| *core.get_main(r, c)).collect())
        .collect()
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
        for (i, &word) in out.iter().enumerate() {
            assert_eq!(final_word(&b, &blocks, ptr + 8 * i as u64), word);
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

/// ★ The packed round table filled directly (`generate_packed`, no 64-bit
/// copy) is bit for bit the 64-bit table packed afterwards
/// (`pack_main_narrow`): widths, offsets and bytes, for every table of
/// honest calls (32-bit halves, so some columns widen past one byte)
/// cut at 7 rows, a cut falling inside a call; and `generate_as` gives the
/// same packed trace.
#[test]
fn b2_round_tables_pack_directly_as_after() {
    let mut scene = Scene::of(&honest_blocks());
    scene.cut = 7;
    let plan = blake2b::plan(&scene.ops(), scene.cut);
    assert!(plan.tables.len() > 2, "{} tables", plan.tables.len());
    for (t, spans) in plan.tables.iter().enumerate() {
        let mut wide = blake2b_round::generate(spans);
        assert!(wide.pack_main_narrow(), "table {t}");
        let after = wide.narrow_main().unwrap();
        assert_eq!(&blake2b_round::generate_packed(spans), after, "table {t}");
        let direct = blake2b_round::generate_as(spans, true);
        assert_eq!(direct.narrow_main(), Some(after), "table {t}");
        assert_eq!(direct.num_rows(), wide.num_rows(), "table {t}");
        assert!(
            after.widths().iter().any(|&w| w > 1),
            "table {t}: a column past one byte"
        );
    }
}

/// ★ The direct fill agrees with the 64-bit table on spans no block makes: a
/// timestamp at the Goldilocks modulus, past it and at 2^64 - 1, and round
/// indices that cross the modulus. The 64-bit table holds those cells
/// reduced; the direct fill writes them reduced too.
#[test]
fn b2_round_tables_pack_directly_as_after_past_the_modulus() {
    const P: u64 = 0xffff_ffff_0000_0001;
    let scene = Scene::of(&honest_blocks());
    let plan = blake2b::plan(&scene.ops(), blake2b::ROUND_CUT_ROWS as u64);
    let honest = &plan.tables[0][0];
    let spans: Vec<blake2b_round::Span> = [(P, 0), (P + 5, 3), (u64::MAX, 0), (7, P - 2)]
        .into_iter()
        .map(|(t, first)| blake2b_round::Span {
            t,
            first,
            count: 4,
            ..honest.clone()
        })
        .collect();
    let mut wide = blake2b_round::generate(&spans);
    assert!(wide.pack_main_narrow());
    let after = wide.narrow_main().unwrap();
    assert_eq!(&blake2b_round::generate_packed(&spans), after);
    assert_eq!(
        blake2b_round::generate_as(&spans, true).narrow_main(),
        Some(after)
    );
}

/// ★ The same at the production cut (2^18 rows): two calls of 100,000 and
/// 70,000 rounds share ONE round table (more than 2^16 rows, so the old
/// cut's box byte gate did not cover a table this tall): packed directly is
/// bit for bit the 64-bit table packed afterwards.
#[test]
fn b2_a_round_table_past_2_16_rows_packs_directly_as_after() {
    let blocks = honest_blocks();
    let mut long = blocks[3];
    long.1.rounds = 100_000;
    let mut other = blocks[2];
    other.1.rounds = 70_000;
    let scene = Scene::of(&[long, other]);
    let plan = blake2b::plan(&scene.ops(), blake2b::ROUND_CUT_ROWS as u64);
    assert_eq!(plan.tables.len(), 1, "170,000 rounds in one table");
    let spans = &plan.tables[0];
    assert_eq!(spans.iter().map(|s| s.count).sum::<u64>(), 170_000);
    let packed = blake2b_round::generate_packed(spans);
    let mut wide = blake2b_round::generate(spans);
    assert_eq!(wide.num_rows(), 1 << 18);
    assert!(wide.pack_main_narrow());
    assert_eq!(&packed, wide.narrow_main().unwrap());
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
        (blake2b::MAX_ROUND_TABLES << blake2b::ROUND_CUT_LOG2) as u64,
        executor::blake2::MAX_ROUNDS
    );
}

/// ★ The call row's lookups are the ones `call_lookups` counts.
#[test]
fn b2_call_lookups_are_the_rows() {
    use std::collections::BTreeMap;
    let scene = Scene::of(&honest_blocks());
    let ops = scene.ops();
    let plan = blake2b::plan(&ops, blake2b::ROUND_CUT_ROWS as u64);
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

// ---- forgeries ----
//
// A forger fills rows with its own dataflow (`Knobs`), every column as the
// AIR reads it (the three-addend carries solved in the field, so the sum
// identities hold whatever the words), and the chain continues from the
// vector the forged row sends: the round rows after it, the call row's LAST
// and OUT and memory's new h all follow it. So a forged bench is otherwise
// well formed, and the check that refuses it is the one named.

use super::blake2b_round::{
    A1, A2, B1X, B2 as B2C, C1, C2, D1X, D2X, E_, I, K, MU, TOP, VA, VB, VC, VD, ZX, g_base,
};
use super::types::INV_2_32;
use executor::blake2::{LANES, SIGMA};

/// What a forger changes in one round's G number `g`.
#[derive(Clone, Copy, Debug, Default)]
struct Knobs {
    g: usize,
    /// Added to `A1` (mod 2^64), the carries solved in the field.
    a1_add: u64,
    /// Added to `C1` (mod 2^64): a two-addend sum off.
    c1_add: u64,
    /// `TOP0 = (2 ZX[3] − y) / 256` in the field for this byte `y`.
    top0_byte: Option<u8>,
    /// Added to a column-step G's `B2` (mod 2^64).
    b2_add: u64,
    /// The SIGMA row the round uses (and E sets), instead of `I mod 10`.
    sigma: Option<usize>,
    /// x and y swapped in G `g`.
    swap_xy: bool,
    /// The byte rotation the forger takes for `d1` (honest 4).
    rot_d1: Option<usize>,
    /// The byte rotations for `b1` (honest 3) and `d2` (honest 2).
    rot_b1: Option<usize>,
    rot_d2: Option<usize>,
    /// Added to `A2` (mod 2^64), its carries solved in the field.
    a2_add: u64,
    /// Added to `C2` (mod 2^64).
    c2_add: u64,
    /// `TOP1 = (2 ZX[7] − y) / 256` in the field for this byte `y`.
    top1_byte: Option<u8>,
}

fn fe(x: u64) -> FE {
    FE::from(x)
}

fn bytes_into(r: &mut [u64], c: usize, x: u64) {
    for k in 0..8 {
        r[c + k] = (x >> (8 * k)) & 0xff;
    }
}

/// One round filled by a forger with `knobs`; every other column honest.
fn forge_row(r: &mut [u64], t: u64, index: u64, v: &[u64; 16], m: &[u64; 16], knobs: Knobs) {
    let sigma = knobs.sigma.unwrap_or((index % 10) as usize);
    r.fill(0);
    r[MU] = 1;
    r[blake2b_round::T] = t;
    r[I] = index;
    r[E_ + sigma] = 1;
    for i in 0..4 {
        r[VA + 2 * i] = v[i] & 0xffff_ffff;
        r[VA + 2 * i + 1] = v[i] >> 32;
        r[VC + 2 * i] = v[8 + i] & 0xffff_ffff;
        r[VC + 2 * i + 1] = v[8 + i] >> 32;
        bytes_into(r, VB + 8 * i, v[4 + i]);
        bytes_into(r, VD + 8 * i, v[12 + i]);
    }
    for (i, &w) in m.iter().enumerate() {
        r[blake2b_round::M + 2 * i] = w & 0xffff_ffff;
        r[blake2b_round::M + 2 * i + 1] = w >> 32;
    }
    let s = &SIGMA[sigma];
    let mut w = *v;
    // The carries of `s = p + q + x` as field elements.
    let carries = |p: u64, q: u64, x: u64, s: u64| {
        let lo = |z: u64| fe(z & 0xffff_ffff);
        let hi = |z: u64| fe(z >> 32);
        let k0 = (lo(p) + lo(q) + lo(x) - lo(s)) * fe(INV_2_32);
        let k1 = (hi(p) + hi(q) + hi(x) + k0 - hi(s)) * fe(INV_2_32);
        (k0.canonical_u64(), k1.canonical_u64())
    };
    for (g, &[a, b, c, d]) in LANES.iter().enumerate() {
        let base = g_base(g);
        let on = g == knobs.g;
        let (mut x, mut y) = (m[s[2 * g]], m[s[2 * g + 1]]);
        if on && knobs.swap_xy {
            (x, y) = (y, x);
        }
        let mut a1 = w[a].wrapping_add(w[b]).wrapping_add(x);
        if on {
            a1 = a1.wrapping_add(knobs.a1_add);
        }
        let (k0, k1) = carries(w[a], w[b], x, a1);
        let d1x = w[d] ^ a1;
        let rot = if on { knobs.rot_d1.unwrap_or(4) } else { 4 };
        let d1 = d1x.rotate_right(8 * rot as u32);
        let mut c1 = w[c].wrapping_add(d1);
        if on {
            c1 = c1.wrapping_add(knobs.c1_add);
        }
        let b1x = w[b] ^ c1;
        let rot = |n: Option<usize>, honest: usize| if on { n.unwrap_or(honest) } else { honest };
        let b1 = b1x.rotate_right(8 * rot(knobs.rot_b1, 3) as u32);
        let mut a2 = a1.wrapping_add(b1).wrapping_add(y);
        if on {
            a2 = a2.wrapping_add(knobs.a2_add);
        }
        let (k2, k3) = carries(a1, b1, y, a2);
        let d2x = d1 ^ a2;
        let d2 = d2x.rotate_right(8 * rot(knobs.rot_d2, 2) as u32);
        let mut c2 = c1.wrapping_add(d2);
        if on {
            c2 = c2.wrapping_add(knobs.c2_add);
        }
        let zx = b1 ^ c2;
        let (t0, t1) = ((zx >> 31) & 1, zx >> 63);
        // b2's halves as the AIR reads them, TOP0 possibly a field element.
        let t0f = match knobs.top0_byte.filter(|_| on) {
            Some(y) => (fe(2 * ((zx >> 24) & 0xff)) - fe(u64::from(y))) * fe(256).inv().unwrap(),
            None => fe(t0),
        };
        let t1f = match knobs.top1_byte.filter(|_| on) {
            Some(y) => (fe(2 * (zx >> 56)) - fe(u64::from(y))) * fe(256).inv().unwrap(),
            None => fe(t1),
        };
        let b2_lo = fe(2 * (zx & 0xffff_ffff)) - fe(1 << 32) * t0f + t1f;
        let b2_hi = fe(2 * (zx >> 32)) - fe(1 << 32) * t1f + t0f;
        let mut b2 = b2_lo.canonical_u64() | b2_hi.canonical_u64() << 32;
        for (off, word) in [
            (A1, a1),
            (D1X, d1x),
            (C1, c1),
            (B1X, b1x),
            (A2, a2),
            (D2X, d2x),
            (C2, c2),
            (ZX, zx),
        ] {
            bytes_into(r, base + off, word);
        }
        r[base + TOP] = t0f.canonical_u64();
        r[base + TOP + 1] = t1f.canonical_u64();
        for (n, k) in [k0, k1, k2, k3].into_iter().enumerate() {
            r[base + K + n] = k;
        }
        if g < 4 {
            if on {
                b2 = b2.wrapping_add(knobs.b2_add);
            }
            bytes_into(r, base + B2C, b2);
        }
        w[a] = a2;
        w[b] = b2;
        w[c] = c2;
        w[d] = d2;
    }
}

/// The vector a round row sends on the chain, as the AIR reads it.
fn sent_state(row: &[u64]) -> [u64; 16] {
    let send = blake2b_round::bus_interactions()
        .pop()
        .expect("the chain's send");
    let g = |c: usize| fe(row[c]);
    let t: Vec<u64> = send
        .values
        .iter()
        .flat_map(|x| x.combine_from(g))
        .map(|x: FE| x.canonical_u64())
        .collect();
    std::array::from_fn(|lane| t[3 + 2 * lane] | t[4 + 2 * lane] << 32)
}

/// A forgery: round `round` of call `call` filled with `knobs`.
#[derive(Clone, Copy, Debug)]
struct Forgery {
    call: usize,
    round: u64,
    knobs: Knobs,
}

/// The scene's tables with `forgery`: rows from the forged row on follow
/// the vector it sends, the call row's LAST and OUT too.
fn forged_tables(scene: &Scene, forgery: Forgery) -> (Tables, Vec<Vec<Vec<u64>>>) {
    let ops = scene.ops();
    let mut rows: Vec<Vec<u64>> = Vec::new();
    let mut lasts = Vec::new();
    for (k, op) in ops.iter().enumerate() {
        let mut v = op.block.v0();
        for i in 0..u64::from(op.block.rounds) {
            let mut r = vec![0u64; blake2b_round::WIDTH];
            if k == forgery.call && i == forgery.round {
                forge_row(&mut r, op.timestamp, i, &v, &op.block.m, forgery.knobs);
                v = sent_state(&r);
            } else {
                v = blake2b_round::fill_row(&mut r, op.timestamp, i, &v, &op.block.m);
            }
            rows.push(r);
        }
        lasts.push(v);
    }
    let cut = scene.cut as usize;
    let chunks: Vec<Vec<Vec<u64>>> = rows.chunks(cut).map(|c| c.to_vec()).collect();
    let rounds = chunks.iter().map(|c| rows_table(c)).collect();
    let core = blake2b::generate(&ops, &lasts);
    (Tables { core, rounds }, chunks)
}

/// A round table of these rows.
fn rows_table(rows: &[Vec<u64>]) -> Table {
    table(rows.len(), blake2b_round::WIDTH, |t, r| {
        for (c, &x) in rows[r].iter().enumerate() {
            t.main_table.set(r, c, fe(x));
        }
    })
}

thread_local! {
    /// The round constraints a control takes out.
    static OUT: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The round constraints with those in [`OUT`] taken out.
fn round_eval_without(row: &[FE]) -> Vec<FE> {
    let mut v = round_eval(row);
    OUT.with(|o| {
        for &k in o.borrow().iter() {
            v[k] = FE::zero();
        }
    });
    v
}

/// The checks with the round constraints `out` taken out.
fn without_round(out: &[usize]) -> Checks {
    OUT.with(|o| *o.borrow_mut() = out.to_vec());
    Checks {
        round_eval: round_eval_without,
        ..Checks::honest()
    }
}

/// The index of G `g`'s constraint `which`: 0..4 the A1 sum (lo, hi, K0, K1
/// cubics), 4..8 the A2 sum, 8..10 C1's, 10..12 C2's, 12..14 the TOP bits,
/// 14..16 the B2 ties (a column-step G).
fn gc(g: usize, which: usize) -> usize {
    if g < 4 {
        12 + 16 * g + which
    } else {
        12 + 64 + 14 * (g - 4) + which
    }
}

/// The round constraints a verdict breaks, by index.
fn broken_round(v: &Verdict) -> Vec<usize> {
    let mut k: Vec<usize> = v
        .broken
        .iter()
        .filter(|(name, _, _)| name.starts_with(blake2b_round::NAME))
        .map(|&(_, _, c)| c)
        .collect();
    k.sort();
    k.dedup();
    k
}

/// One call of 21 rounds (past the SIGMA wrap) on a random block (every
/// message word distinct, so a swapped or misselected word is a different
/// word), forged at round 13.
fn forged_scene() -> Scene {
    let mut block = edge_blocks(&mut Rng(41), 21)[1];
    block.f = 1;
    Scene::of(&[(B0, block)])
}

fn forge(knobs: Knobs) -> (Scene, Tables) {
    let scene = forged_scene();
    let (tables, _) = forged_tables(
        &scene,
        Forgery {
            call: 0,
            round: 13,
            knobs,
        },
    );
    (scene, tables)
}

/// The forgery machinery with nothing forged is the honest bench.
#[test]
fn b2_neg_the_forger_with_no_knob_is_honest() {
    for g in 0..8 {
        let (scene, tables) = forge(Knobs {
            g,
            ..Knobs::default()
        });
        let v = verdict(&bench_of(&scene, tables, &Checks::honest()));
        assert!(v.accepted(), "{g}: {v:?}");
    }
}

/// ★ Carry family. `A1` off by one with its carries solved in the field
/// (each a fraction): only the K cubics refuse it, in a column and in a
/// diagonal G; with them taken out the forgery is accepted. The high carry dropped (`A1` off by `−2^32`):
/// the same.
#[test]
fn b2_neg_three_addend_carries_are_load_bearing() {
    for (g, add) in [(0, 1u64), (5, 1), (2, 1u64.wrapping_neg() << 32)] {
        let (scene, tables) = forge(Knobs {
            g,
            a1_add: add,
            ..Knobs::default()
        });
        let v = verdict(&bench_of(&scene, tables.clone(), &Checks::honest()));
        assert!(
            !v.accepted() && v.left.is_empty() && v.unanswered.is_empty(),
            "{v:?}"
        );
        let broken = broken_round(&v);
        assert!(
            !broken.is_empty() && broken.iter().all(|&k| k == gc(g, 2) || k == gc(g, 3)),
            "G{g}: {broken:?}"
        );
        let control = without_round(&[gc(g, 2), gc(g, 3)]);
        let v = verdict(&bench_of(&scene, tables, &control));
        assert!(v.accepted(), "G{g} without its cubics: {v:?}");
    }
}

/// ★ A two-addend sum off by one or by `2^32`: refused by that sum's
/// constraints alone; accepted with them taken out.
#[test]
fn b2_neg_two_addend_sums_are_load_bearing() {
    for (g, add) in [(1, 1u64), (6, 1u64 << 32), (3, 1u64 << 31)] {
        let (scene, tables) = forge(Knobs {
            g,
            c1_add: add,
            ..Knobs::default()
        });
        let v = verdict(&bench_of(&scene, tables.clone(), &Checks::honest()));
        assert!(
            !v.accepted() && v.left.is_empty() && v.unanswered.is_empty(),
            "{v:?}"
        );
        let broken = broken_round(&v);
        assert!(
            !broken.is_empty() && broken.iter().all(|&k| k == gc(g, 8) || k == gc(g, 9)),
            "G{g}: {broken:?}"
        );
        let control = without_round(&[gc(g, 8), gc(g, 9)]);
        let v = verdict(&bench_of(&scene, tables, &control));
        assert!(v.accepted(), "G{g} without C1's sum: {v:?}");
    }
}

/// ★ Rotation by 63: `TOP0` a fraction that keeps the byte pair answered
/// (`2 ZX[3] − 256 TOP0` a chosen byte) moves b2's top byte; it is refused,
/// the TOP bit check among what refuses it. With that check taken out it is
/// STILL refused: `TOP0` also enters b2's high half with coefficient 1, so a
/// fraction there leaves the half out of range for the bytes it reaches
/// (`B2`, or the next row's input bytes). DERIVED: the bit checks are
/// implied by the range of b2's halves; kept as the design specifies.
/// `TOP0` flipped on an honest row: refused.
#[test]
fn b2_neg_the_top_bits_are_checked() {
    for g in [0usize, 4] {
        let (scene, tables) = forge(Knobs {
            g,
            ..Knobs::default()
        });
        let zx3 = tables.rounds[0]
            .get_main(13, g_base(g) + ZX + 3)
            .canonical_u64() as u8;
        let honest = zx3.wrapping_mul(2);
        let (_, tables) = forge(Knobs {
            g,
            top0_byte: Some(honest ^ 0x40),
            ..Knobs::default()
        });
        let v = verdict(&bench_of(&scene, tables.clone(), &Checks::honest()));
        assert!(broken_round(&v).contains(&gc(g, 12)), "G{g}: {v:?}");
        let v = verdict(&bench_of(&scene, tables, &without_round(&[gc(g, 12)])));
        assert!(!v.accepted(), "G{g} without the TOP0 bit: {v:?}");
    }
    let scene = forged_scene();
    let mut tables = scene.tables();
    let c = g_base(2) + TOP;
    let flipped = 1 - tables.rounds[0].get_main(5, c).canonical_u64();
    tables.rounds[0].main_table.set(5, c, fe(flipped));
    let v = verdict(&bench_of(&scene, tables, &Checks::honest()));
    // `2 ZX[3] − 256 TOP0` leaves the bytes: the byte pair is unanswered.
    assert!(
        v.unanswered
            .iter()
            .any(|(bus, _)| *bus == u64::from(BusId::AreBytes)),
        "{v:?}"
    );
}

/// ★ A column-step G's `B2` not the rotated `ZX` (its bytes still bytes, the
/// diagonal step on them): refused by the B2 ties alone, accepted without.
#[test]
fn b2_neg_the_b2_ties_are_load_bearing() {
    for g in 0..4 {
        let (scene, tables) = forge(Knobs {
            g,
            b2_add: 1 << (8 * g),
            ..Knobs::default()
        });
        let v = verdict(&bench_of(&scene, tables.clone(), &Checks::honest()));
        assert!(
            !v.accepted() && v.left.is_empty() && v.unanswered.is_empty(),
            "{v:?}"
        );
        let broken = broken_round(&v);
        assert!(
            !broken.is_empty() && broken.iter().all(|&k| k == gc(g, 14) || k == gc(g, 15)),
            "G{g}: {broken:?}"
        );
        let v = verdict(&bench_of(
            &scene,
            tables,
            &without_round(&[gc(g, 14), gc(g, 15)]),
        ));
        assert!(v.accepted(), "G{g} without the B2 ties: {v:?}");
    }
}

/// ★ Rotation family: the forger's `d1` rotated by 3 or 5 bytes instead of
/// 4 (everything after it computed from that `d1`): refused.
#[test]
fn b2_neg_a_shifted_rotation_is_refused() {
    for (g, rot) in [(0, 3), (7, 5)] {
        let (scene, tables) = forge(Knobs {
            g,
            rot_d1: Some(rot),
            ..Knobs::default()
        });
        let v = verdict(&bench_of(&scene, tables, &Checks::honest()));
        // C1 = c + d1 is checked against the AIR's d1: that sum refuses it.
        let broken = broken_round(&v);
        assert!(
            broken.contains(&gc(g, 8)) || broken.contains(&gc(g, 9)),
            "G{g} rot {rot}: {v:?}"
        );
    }
}

/// ★ SIGMA family: round 13 run with SIGMA row 4 (E set for the next row):
/// refused on the chain (the index modulo 10 it receives is not 4); x and
/// y swapped in one G: refused by that G's sums.
#[test]
fn b2_neg_the_sigma_row_is_fixed() {
    let (scene, tables) = forge(Knobs {
        sigma: Some(4),
        ..Knobs::default()
    });
    let v = verdict(&bench_of(&scene, tables, &Checks::honest()));
    assert!(!v.left_on(BusId::Blake2bChain).is_empty(), "{v:?}");
    let (scene, tables) = forge(Knobs {
        g: 3,
        swap_xy: true,
        ..Knobs::default()
    });
    let v = verdict(&bench_of(&scene, tables, &Checks::honest()));
    // A1 = a + b + x is checked against the AIR's x: that sum refuses it.
    let broken = broken_round(&v);
    assert!(
        broken.contains(&gc(3, 0)) || broken.contains(&gc(3, 1)),
        "{v:?}"
    );
}

/// ★ E with two bits set, or none with MU = 1: refused by the E sum.
#[test]
fn b2_neg_e_is_one_hot() {
    let scene = forged_scene();
    for (set, clear) in [(Some(7usize), None), (None, Some(3usize))] {
        let mut tables = scene.tables();
        // Round 13: SIGMA row 3.
        if let Some(j) = set {
            tables.rounds[0].main_table.set(13, E_ + j, FE::one());
        }
        if let Some(j) = clear {
            tables.rounds[0].main_table.set(13, E_ + j, FE::zero());
        }
        let v = verdict(&bench_of(&scene, tables, &Checks::honest()));
        assert!(broken_round(&v).contains(&11), "{v:?}");
    }
}

/// ★ Round count, skipped and repeated rounds, splices and the chain's
/// shape: each edit of an honest bench refused on the chain.
#[test]
fn b2_neg_the_chain_fixes_rounds_and_calls() {
    let scene = Scene::of(&[(B0, abc(21, true)), (B1, abc(12, false))]);
    let (_, rows) = forged_tables(
        &scene,
        Forgery {
            call: 9,
            round: 0,
            knobs: Knobs::default(),
        },
    );
    let rows: Vec<Vec<u64>> = rows.concat();
    assert_eq!(rows.len(), 33);
    let honest = scene.tables();
    let chain_refused = |what: &str, rounds: Vec<Vec<Vec<u64>>>| {
        let tables = Tables {
            core: honest.core.clone(),
            rounds: rounds.iter().map(|r| rows_table(r)).collect(),
        };
        let v = verdict(&bench_of(&scene, tables, &Checks::honest()));
        assert!(!v.left_on(BusId::Blake2bChain).is_empty(), "{what}: {v:?}");
    };
    // The last round of call 0 dropped.
    let mut r = rows.clone();
    r.remove(20);
    chain_refused("last round dropped", vec![r]);
    // A round appended to call 0: its state after 21 rounds, index 21.
    let mut r = rows.clone();
    let mut extra = vec![0u64; blake2b_round::WIDTH];
    let (t, block) = (TS, abc(21, true));
    let v21 = executor::blake2::rounds_from(block.v0(), &block.m, 0, 21);
    blake2b_round::fill_row(&mut extra, t, 21, &v21, &block.m);
    r.insert(21, extra);
    chain_refused("round appended", vec![r]);
    // A middle round skipped, the next row's index lowered to close the gap.
    let mut r = rows.clone();
    r.remove(7);
    r[7][I] = 7;
    chain_refused("round skipped", vec![r]);
    // A round repeated.
    let mut r = rows.clone();
    r.insert(5, rows[5].clone());
    chain_refused("round repeated", vec![r]);
    // Two calls' rows exchanged: each given the other call's T (the order
    // of rows in a table is no statement: a swap of places is the same
    // table); one call's row given the other's T.
    let mut r = rows.clone();
    (r[3][blake2b_round::T], r[25][blake2b_round::T]) = (TS + 8, TS);
    chain_refused("rows of two calls exchanged", vec![r]);
    let mut r = rows.clone();
    r[4][blake2b_round::T] = TS + 8;
    chain_refused("a row given the other call's T", vec![r]);
    // A splice exactly at a table boundary: call 0's rows to 13, then call
    // 1's rows from 13 given call 0's T.
    let mut second: Vec<Vec<u64>> = rows[21 + 8..].to_vec();
    for row in &mut second {
        row[blake2b_round::T] = TS;
    }
    chain_refused("spliced at a table cut", vec![rows[..13].to_vec(), second]);
    // The index wrapped: round 0 at index p − 1.
    let mut r = rows.clone();
    r[0][I] = super::word_memory_tests::P - 1;
    chain_refused("index p - 1", vec![r]);
    // A disconnected component: a row at a timestamp no call has.
    let mut r = rows.clone();
    let mut lone = rows[2].clone();
    lone[blake2b_round::T] = 1000;
    r.push(lone);
    chain_refused("a row at a fresh T", vec![r]);
    // Two rows' bodies exchanged, each keeping its index.
    let mut r = rows.clone();
    let (i3, i9) = (r[3][I], r[9][I]);
    r.swap(3, 9);
    r[3][I] = i3;
    r[9][I] = i9;
    chain_refused("bodies exchanged at two indices", vec![r]);
}

/// ★ The call row: a message half changed in one round row (and every row
/// after it) is refused on the chain; the call row's R one more, with a
/// round appended, on memory; F = 2 by F's bit; v14 not inverted under
/// f = 1 on the chain; t0 and t1 swapped in TC (memory), a TX byte
/// changed (its XOR lookup); an OUT byte changed (its XOR lookup); old h
/// not memory's (memory); A = 2 and MU = 2 by their bits.
#[test]
fn b2_neg_the_call_row_is_bound() {
    use blake2b::{A as CA, FF, OUT as COUT, R as CR, TC, TX};
    let scene = Scene::of(&[(B0, abc(12, true))]);
    let honest = scene.tables();
    let judge = |tables: Tables| verdict(&bench_of(&scene, tables, &Checks::honest()));
    let edit_core = |edit: &dyn Fn(&mut Table)| {
        let mut t = honest.clone();
        edit(&mut t.core);
        judge(t)
    };
    let add = |t: &mut Table, c: usize, k: u64| {
        let v = *t.get_main(0, c) + fe(k);
        t.main_table.set(0, c, v);
    };
    // A message half changed in round 5 and after: the chain.
    let mut t = honest.clone();
    for r in 5..12 {
        let x = *t.rounds[0].get_main(r, blake2b_round::M + 3) + fe(1);
        t.rounds[0].main_table.set(r, blake2b_round::M + 3, x);
    }
    let v = judge(t);
    assert!(!v.left_on(BusId::Blake2bChain).is_empty(), "{v:?}");
    // R one more, a 13th round appended: memory's word 26 refuses it.
    let mut t = honest.clone();
    add(&mut t.core, CR, 1);
    t.core.main_table.set(0, blake2b::JR, fe(3));
    let block = abc(12, true);
    let mut rows: Vec<Vec<u64>> = Vec::new();
    let mut v = block.v0();
    for i in 0..13 {
        let mut r = vec![0u64; blake2b_round::WIDTH];
        v = blake2b_round::fill_row(&mut r, TS, i, &v, &block.m);
        rows.push(r);
    }
    t.rounds = vec![rows_table(&rows)];
    let last: [u64; 16] = v;
    for (i, w) in last.iter().enumerate() {
        for k in 0..8 {
            t.core
                .main_table
                .set(0, blake2b::LAST + 8 * i + k, fe((w >> (8 * k)) & 0xff));
        }
    }
    let out = executor::blake2::finish(&block.h, &last);
    for (i, w) in out.iter().enumerate() {
        for k in 0..8 {
            let x1 = (block.h[i] ^ last[i]) >> (8 * k) & 0xff;
            t.core.main_table.set(0, blake2b::X1 + 8 * i + k, fe(x1));
            t.core
                .main_table
                .set(0, COUT + 8 * i + k, fe((w >> (8 * k)) & 0xff));
        }
    }
    let v = judge(t);
    assert!(
        v.left
            .keys()
            .any(|&b| b == u64::from(BusId::MemWord) || b == u64::from(BusId::MemWordMsg)),
        "{v:?}"
    );
    // F = 2.
    let v = edit_core(&|t| t.main_table.set(0, FF, fe(2)));
    assert!(
        v.broken
            .iter()
            .any(|(n, _, k)| n == blake2b::NAME && *k == 1),
        "{v:?}"
    );
    // v14 not inverted under f = 1: the rows computed from IV[6] itself.
    let mut t = honest.clone();
    let mut rows: Vec<Vec<u64>> = Vec::new();
    let mut v = block.v0();
    v[14] = executor::blake2::IV[6];
    for i in 0..12 {
        let mut r = vec![0u64; blake2b_round::WIDTH];
        v = blake2b_round::fill_row(&mut r, TS, i, &v, &block.m);
        rows.push(r);
    }
    t.rounds = vec![rows_table(&rows)];
    let v = judge(t);
    assert!(!v.left_on(BusId::Blake2bChain).is_empty(), "{v:?}");
    // t0 and t1 swapped in TC (TX kept): memory holds t0 at word 24, and
    // TX = TC xor IV no longer holds.
    let v = edit_core(&|t| {
        for k in 0..8 {
            let (a, b) = (*t.get_main(0, TC + k), *t.get_main(0, TC + 8 + k));
            t.main_table.set(0, TC + k, b);
            t.main_table.set(0, TC + 8 + k, a);
        }
    });
    assert!(
        v.left
            .keys()
            .any(|&b| b == u64::from(BusId::MemWord) || b == u64::from(BusId::MemWordMsg))
            && v.unanswered
                .iter()
                .any(|(bus, _)| *bus == u64::from(BusId::ByteAlu)),
        "{v:?}"
    );
    // One TX byte changed: its XOR lookup (and the chain).
    let v = edit_core(&|t| add(t, TX + 2, 1));
    assert!(!v.unanswered.is_empty(), "{v:?}");
    // One OUT byte changed (memory takes the new h): its XOR lookup alone.
    let v = edit_core(&|t| {
        let x = t.get_main(0, COUT + 9).canonical_u64();
        t.main_table.set(0, COUT + 9, fe(x ^ 1));
    });
    assert!(
        !v.unanswered.is_empty() && v.left.is_empty() && v.broken.is_empty(),
        "{v:?}"
    );
    // Old h not memory's: the call's H byte changed, X1 and the chain
    // following it (a forger's whole call on a different h).
    let mut forged = abc(12, true);
    forged.h[2] ^= 1 << 40;
    let fscene = Scene {
        blocks: vec![(B0, forged)],
        ..scene.clone()
    };
    let ftables = fscene.tables();
    let v = verdict(&bench_of(&scene, ftables, &Checks::honest()));
    assert!(
        v.left
            .keys()
            .any(|&b| b == u64::from(BusId::MemWord) || b == u64::from(BusId::MemWordMsg))
            && v.unanswered.is_empty()
            && v.broken.is_empty(),
        "{v:?}"
    );
    // A = 2 and MU = 2.
    let v = edit_core(&|t| t.main_table.set(0, CA, fe(2)));
    assert!(
        v.broken
            .iter()
            .any(|(n, _, k)| n == blake2b::NAME && *k == 0),
        "{v:?}"
    );
    let mut t = honest.clone();
    t.rounds[0].main_table.set(4, MU, fe(2));
    let v = judge(t);
    assert!(broken_round(&v).contains(&0), "{v:?}");
}

/// ★ The bytes are load-bearing: `A1[0]` of G0 256 more and `A1[1]` one less
/// keeps A1's low half (so every sum holds) but sends XOR lookups no
/// BITWISE row answers: refused by the lookups alone.
#[test]
fn b2_neg_the_byte_lookups_bound_the_bytes() {
    let scene = forged_scene();
    let mut tables = scene.tables();
    let c = g_base(0) + A1;
    let (b0, b1) = (
        tables.rounds[0].get_main(13, c).canonical_u64(),
        tables.rounds[0].get_main(13, c + 1).canonical_u64(),
    );
    tables.rounds[0].main_table.set(13, c, fe(b0) + fe(256));
    tables.rounds[0].main_table.set(13, c + 1, fe(b1) - fe(1));
    let v = verdict(&bench_of(&scene, tables, &Checks::honest()));
    assert!(
        !v.unanswered.is_empty() && v.broken.is_empty() && v.left.is_empty(),
        "{v:?}"
    );
}

/// ★ T1, T2: `A2` off by one with field carries (only the A2 cubics refuse
/// it), `C2` off by one or by 2^32 (only C2's sum refuses it), in column
/// and diagonal Gs; each accepted with that check taken out.
#[test]
fn b2_neg_a2_carries_and_c2_sums_are_load_bearing() {
    for (g, add) in [(1usize, 1u64), (6, 1)] {
        let (scene, tables) = forge(Knobs {
            g,
            a2_add: add,
            ..Knobs::default()
        });
        let v = verdict(&bench_of(&scene, tables.clone(), &Checks::honest()));
        let broken = broken_round(&v);
        assert!(
            v.left.is_empty()
                && v.unanswered.is_empty()
                && !broken.is_empty()
                && broken.iter().all(|&k| k == gc(g, 6) || k == gc(g, 7)),
            "G{g}: {v:?}"
        );
        let v = verdict(&bench_of(
            &scene,
            tables,
            &without_round(&[gc(g, 6), gc(g, 7)]),
        ));
        assert!(v.accepted(), "G{g} without A2's cubics: {v:?}");
    }
    for (g, add) in [(5usize, 1u64 << 32), (2, 1)] {
        let (scene, tables) = forge(Knobs {
            g,
            c2_add: add,
            ..Knobs::default()
        });
        let v = verdict(&bench_of(&scene, tables.clone(), &Checks::honest()));
        let broken = broken_round(&v);
        assert!(
            v.left.is_empty()
                && v.unanswered.is_empty()
                && !broken.is_empty()
                && broken.iter().all(|&k| k == gc(g, 10) || k == gc(g, 11)),
            "G{g}: {v:?}"
        );
        let v = verdict(&bench_of(
            &scene,
            tables,
            &without_round(&[gc(g, 10), gc(g, 11)]),
        ));
        assert!(v.accepted(), "G{g} without C2's sum: {v:?}");
    }
}

/// ★ T3, T4: `TOP1` a fraction keeping its byte pair answered is refused
/// (its bit check among the refusals); `TOP1` flipped leaves the byte pair
/// unanswered; `TOP0` a fraction at the LAST round of a diagonal G, with
/// both TOP bit checks taken out, is still refused (b2's halves leave the
/// range of the call row's LAST bytes, or the chain).
#[test]
fn b2_neg_top1_and_the_last_round() {
    let honest_byte = |tables: &Tables, row: usize, g: usize, at: usize| {
        (tables.rounds[0]
            .get_main(row, g_base(g) + ZX + at)
            .canonical_u64() as u8)
            .wrapping_mul(2)
    };
    let (scene, tables) = forge(Knobs {
        g: 6,
        ..Knobs::default()
    });
    let y = honest_byte(&tables, 13, 6, 7) ^ 0x40;
    let (_, forged) = forge(Knobs {
        g: 6,
        top1_byte: Some(y),
        ..Knobs::default()
    });
    let v = verdict(&bench_of(&scene, forged, &Checks::honest()));
    assert!(broken_round(&v).contains(&gc(6, 13)), "{v:?}");
    let mut flipped = scene.tables();
    let c = g_base(1) + TOP + 1;
    let t1 = 1 - flipped.rounds[0].get_main(4, c).canonical_u64();
    flipped.rounds[0].main_table.set(4, c, fe(t1));
    let v = verdict(&bench_of(&scene, flipped, &Checks::honest()));
    assert!(
        v.unanswered
            .iter()
            .any(|(bus, _)| *bus == u64::from(BusId::AreBytes)),
        "{v:?}"
    );
    // The last round (20) of a diagonal G.
    let scene = forged_scene();
    let y = honest_byte(&scene.tables(), 20, 4, 3) ^ 0x40;
    let (tables, _) = forged_tables(
        &scene,
        Forgery {
            call: 0,
            round: 20,
            knobs: Knobs {
                g: 4,
                top0_byte: Some(y),
                ..Knobs::default()
            },
        },
    );
    let v = verdict(&bench_of(
        &scene,
        tables,
        &without_round(&[gc(4, 12), gc(4, 13)]),
    ));
    assert!(
        !v.left_on(BusId::Blake2bChain).is_empty() || !v.unanswered.is_empty(),
        "{v:?}"
    );
}

/// ★ T5: the forger's `b1` rotated by 2 bytes (not 3) or `d2` by 3 (not
/// 2): refused by that G's sums (the AIR's own rotations).
#[test]
fn b2_neg_shifted_b1_and_d2_rotations() {
    for knobs in [
        Knobs {
            g: 2,
            rot_b1: Some(2),
            ..Knobs::default()
        },
        Knobs {
            g: 5,
            rot_d2: Some(3),
            ..Knobs::default()
        },
    ] {
        let (scene, tables) = forge(knobs);
        let v = verdict(&bench_of(&scene, tables, &Checks::honest()));
        let own = gc(knobs.g, 0)..gc(knobs.g, 0) + 16;
        assert!(
            broken_round(&v).iter().any(|k| own.contains(k)),
            "{knobs:?}: {v:?}"
        );
    }
}

/// ★ T6: v14 inverted under f = 0, the rounds, LAST, X1, OUT and memory's
/// new h all following it: refused on the chain alone (the call row's start
/// holds IV[6] itself).
#[test]
fn b2_neg_v14_inverted_under_f_0() {
    let block = abc(12, false);
    let scene = Scene::of(&[(B0, block)]);
    let ops = scene.ops();
    let mut v = block.v0();
    v[14] = !v[14];
    let mut rows = Vec::new();
    for i in 0..12 {
        let mut r = vec![0u64; blake2b_round::WIDTH];
        v = blake2b_round::fill_row(&mut r, TS, i, &v, &block.m);
        rows.push(r);
    }
    let tables = Tables {
        core: blake2b::generate(&ops, &[v]),
        rounds: vec![rows_table(&rows)],
    };
    let v = verdict(&bench_of(&scene, tables, &Checks::honest()));
    assert!(v.refused_only_on(BusId::Blake2bChain), "{v:?}");
}

/// ★ T7: a call row's `M` or `R` byte 256 more with the next one less (the
/// half, so memory, the chain and the round count unchanged): refused by
/// the byte pairs alone.
#[test]
fn b2_neg_call_bytes_are_checked() {
    let scene = Scene::of(&[(B0, abc(12, true))]);
    for at in [blake2b::M + 8, blake2b::R] {
        let mut tables = scene.tables();
        let (b0, b1) = (
            tables.core.get_main(0, at).canonical_u64(),
            tables.core.get_main(0, at + 1).canonical_u64(),
        );
        tables.core.main_table.set(0, at, fe(b0) + fe(256));
        tables.core.main_table.set(0, at + 1, fe(b1) - fe(1));
        let v = verdict(&bench_of(&scene, tables, &Checks::honest()));
        assert!(
            v.left.is_empty()
                && v.broken.is_empty()
                && !v.unanswered.is_empty()
                && v.unanswered
                    .iter()
                    .all(|(bus, _)| *bus == u64::from(BusId::AreBytes)),
            "column {at}: {v:?}"
        );
    }
}

/// ★ T8: JR = 1 on a zero-round call: its start and end no longer cancel,
/// refused on the chain alone.
#[test]
fn b2_neg_jr_on_a_zero_round_call() {
    let scene = Scene::of(&[(B0, abc(0, true))]);
    let mut tables = scene.tables();
    tables.core.main_table.set(0, blake2b::JR, fe(1));
    let v = verdict(&bench_of(&scene, tables, &Checks::honest()));
    assert!(v.refused_only_on(BusId::Blake2bChain), "{v:?}");
}

/// ★ E's bit checks are load-bearing: on a zero message, round 0's E set to
/// `(2, −2, 1, 0, ...)` keeps E's sum (1), J (0), J' (1) and the selected
/// words (all zero); refused only by the E bit checks, accepted without.
#[test]
fn b2_neg_e_bits_are_load_bearing() {
    let mut block = abc(3, true);
    block.m = [0; 16];
    let scene = Scene::of(&[(B0, block)]);
    let mut tables = scene.tables();
    for (j, e) in [(0usize, fe(2)), (1, FE::zero() - fe(2)), (2, fe(1))] {
        tables.rounds[0].main_table.set(0, E_ + j, e);
    }
    let v = verdict(&bench_of(&scene, tables.clone(), &Checks::honest()));
    let broken = broken_round(&v);
    assert!(
        v.left.is_empty() && v.unanswered.is_empty() && broken == vec![1, 2],
        "{v:?}"
    );
    let v = verdict(&bench_of(&scene, tables, &without_round(&[1, 2])));
    assert!(v.accepted(), "without E's bit checks: {v:?}");
}

/// ★ Statement family: BLAKE2B and BLAKE2B_ROUND at their caps are taken,
/// one table over either cap is refused by name, BLAKE2B_ROUND without
/// BLAKE2B is refused by name, and a BLAKE2B_ROUND table of 2^19 rows (or a
/// BLAKE2B one of 2^17) is refused by the height check.
#[test]
fn b2_neg_the_statement_is_bounded() {
    use crate::call_tables::{CallTable, call_tables_of};
    let (calls, rounds) = (CallTable::Blake2b, CallTable::Blake2bRound);
    let ok = call_tables_of(&[[calls.id(), 64], [rounds.id(), 1024]]).expect("at the caps");
    assert_eq!(ok, vec![(calls, 64), (rounds, 1024)]);
    for (stated, why) in [
        (
            vec![[calls.id(), 65]],
            "BLAKE2B count is 65 — a block takes at most 64",
        ),
        (
            vec![[calls.id(), 1], [rounds.id(), 1025]],
            "BLAKE2B_ROUND count is 1025 — a block takes at most 1024",
        ),
    ] {
        match call_tables_of(&stated) {
            Err(crate::Error::InvalidTableCounts(e)) => assert_eq!(e, why),
            other => panic!("{stated:?}: {other:?}"),
        }
    }
    match call_tables_of(&[[rounds.id(), 1]]) {
        Err(crate::Error::InvalidTableCounts(e)) => {
            assert!(
                e.starts_with("BLAKE2B_ROUND is stated without BLAKE2B"),
                "{e}"
            )
        }
        other => panic!("{other:?}"),
    }
    let stated = [(calls, 1), (rounds, 1)];
    // Each kind past its own cut: the rounds' at 2^18, the calls' at 2^16.
    for (name, vars, cap) in [("BLAKE2B_ROUND[0]", 19u8, 18), ("BLAKE2B[0]", 17, 16)] {
        let other = if name.starts_with("BLAKE2B_ROUND") {
            ("BLAKE2B[0]", 2u8)
        } else {
            ("BLAKE2B_ROUND[0]", 2)
        };
        let refused =
            crate::block_whir::check_call_heights(&stated, [("CPU[0]", 2), (name, vars), other]);
        match refused {
            Err(crate::Error::InvalidTableCounts(e)) => assert_eq!(
                e,
                format!("{name} states 2^{vars} rows — a block takes at most 2^{cap}")
            ),
            other => panic!("{name}: {other:?}"),
        }
    }
    crate::block_whir::check_call_heights(
        &stated,
        [("CPU[0]", 2), ("BLAKE2B[0]", 16), ("BLAKE2B_ROUND[0]", 18)],
    )
    .expect("tables at the height cap");
}

/// ★ The admission's pins: a packed round row is charged 1024 host bytes
/// (the slope that covers the resident sets measured at 47.94 M and 60 M
/// rounds), the base 32 GiB, tables are counted at the 2^18 cut, and a run is
/// refused by name one byte past the target and admitted at it; no rounds, no
/// target.
#[test]
fn b2_admission_counts_tables_at_the_cut() {
    use blake2b::Kept;
    const GIB: u64 = 1 << 30;
    assert_eq!(blake2b::ROW_BYTES, 1024);
    assert_eq!(blake2b::BASE_BYTES, 32 << 30);
    assert_eq!(blake2b::ROUND_CUT_ROWS, 1 << 18);
    let rounds = 3 * blake2b::ROUND_CUT_ROWS as u64 + 1;
    let need = 4 * blake2b::ROUND_CUT_ROWS as u64 * blake2b::ROW_BYTES + blake2b::BASE_BYTES;
    blake2b::admit(rounds, Kept::PACKED, need).expect("admitted at the target");
    match blake2b::admit(rounds, Kept::PACKED, need - 1) {
        Err(crate::Error::Prover(e)) => {
            assert!(
                e.starts_with(
                    "BLAKE2B_ROUND: 786433 rounds make 4 tables of 2^18 rows, about 1.0 GiB"
                ),
                "{e}"
            );
            assert!(e.contains("the base proof's 32.0 GiB"), "{e}");
        }
        other => panic!("{other:?}"),
    }
    // Under the base alone: refused at the first round, admitted at none.
    assert!(blake2b::admit(1, Kept::PACKED, blake2b::BASE_BYTES).is_err());
    blake2b::admit(0, Kept::PACKED, 0).expect("no rounds, no target");
    // The charge covers the resident sets measured (box, 12-13): 77.6 GiB
    // at 47.94 M rounds (183 tables), 88.3 GiB at 60 M (229 tables).
    let charged = |tables: u64| {
        (blake2b::BASE_BYTES + tables * blake2b::ROUND_CUT_ROWS as u64 * blake2b::ROW_BYTES) as f64
            / GIB as f64
    };
    assert!(charged(183) >= 77.6, "{}", charged(183));
    assert!(charged(229) >= 88.3, "{}", charged(229));
    // A 60 GiB machine (target 50 GiB) takes 18 GiB of round tables, a
    // 125 GiB one (115) 83 GiB: 72 and 332 tables of 2^18 (about 18.9 M and
    // 87.0 M rounds).
    let max_tables = |target: u64| {
        (target - blake2b::BASE_BYTES) / (blake2b::ROUND_CUT_ROWS as u64 * blake2b::ROW_BYTES)
    };
    assert_eq!(max_tables(50 << 30), 72);
    assert_eq!(max_tables(115 << 30), 332);
}

/// ★ The admission charges what the builder keeps. Wide tables (no packing)
/// are charged eight bytes a cell: the cap's 64 M rounds, 244 full tables,
/// are 57.2 GiB packed over the base and several times that wide, so a
/// target that takes them packed refuses them wide, by name. A test's cut
/// charges its own padded height. And the base is what the process already
/// holds when that is more than a fresh process's 32 GiB: a coordinator
/// resident at 39 GiB on a 58 GiB machine (a target of 48 GiB) is refused the
/// 16 GiB of round tables a fresh process is admitted.
#[test]
fn b2_admission_charges_the_kept_form_and_the_held_base() {
    use blake2b::Kept;
    const GIB: u64 = 1 << 30;
    let cut = blake2b::ROUND_CUT_ROWS as u64;
    assert_eq!(
        blake2b::WIDE_ROW_BYTES,
        8 * blake2b_round::WIDTH as u64 + 157
    );
    let wide = Kept {
        packed: false,
        ..Kept::PACKED
    };
    let rounds = 64 * cut;
    let packed_need = blake2b::BASE_BYTES + 64 * cut * blake2b::ROW_BYTES;
    let wide_need = blake2b::BASE_BYTES + 64 * cut * blake2b::WIDE_ROW_BYTES;
    assert_eq!(packed_need, 48 * GIB);
    assert!(wide_need > 120 * GIB, "{wide_need}");
    blake2b::admit(rounds, Kept::PACKED, packed_need).expect("packed at its target");
    match blake2b::admit(rounds, wide, packed_need) {
        Err(crate::Error::Prover(e)) => assert!(
            e.starts_with("BLAKE2B_ROUND: 16777216 rounds make 64 tables of 2^18 rows kept wide"),
            "{e}"
        ),
        other => panic!("{other:?}"),
    }
    blake2b::admit(rounds, wide, wide_need).expect("wide at its own target");
    assert!(blake2b::admit(rounds, wide, wide_need - 1).is_err());

    // A test's cut: 3 tables of 32 rows, not of 2^18.
    let small = Kept {
        cut: 32,
        ..Kept::PACKED
    };
    let need = blake2b::BASE_BYTES + 3 * 32 * blake2b::ROW_BYTES;
    blake2b::admit(65, small, need).expect("three small tables");
    match blake2b::admit(65, small, need - 1) {
        Err(crate::Error::Prover(e)) => assert!(
            e.starts_with("BLAKE2B_ROUND: 65 rounds make 3 tables of 2^5 rows,"),
            "{e}"
        ),
        other => panic!("{other:?}"),
    }

    // The held base: 64 tables are 16 GiB.
    let rounds = 64 * cut;
    blake2b::admit(rounds, Kept::PACKED, 48 * GIB).expect("a fresh process: 32 + 16 at the target");
    let resident = Kept {
        held: 39 * GIB,
        ..Kept::PACKED
    };
    match blake2b::admit(rounds, resident, 48 * GIB) {
        Err(crate::Error::Prover(e)) => {
            assert!(e.contains("the base proof's 39.0 GiB"), "{e}");
        }
        other => panic!("{other:?}"),
    }
    blake2b::admit(rounds, resident, 55 * GIB - 1).expect_err("39 + 16 past the target");
    blake2b::admit(rounds, resident, 55 * GIB).expect("39 + 16 at the target");
    // Holding less than the base charges the base.
    let light = Kept {
        held: 5 * GIB,
        ..Kept::PACKED
    };
    blake2b::admit(rounds, light, 48 * GIB).expect("32 + 16 at the target");
    assert!(blake2b::admit(rounds, light, 48 * GIB - 1).is_err());
}
