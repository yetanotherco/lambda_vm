//! JUMPDEST (`tables::jumpdest`) and its step table JUMPDEST_STEP on
//! hand-built rows, read as a verifier reads them on the word format's bench
//! (`tables::word_memory_tests`): the CPU's calls and the register file are
//! the verifier's, the memory replays the rows' word messages over the pages,
//! the step table's four columns are the verifier's and its multiplicities
//! count the lanes' lookups of its rows. Every honest call balances and
//! writes the executor's bitmap; each forgery is refused by one check, and a
//! control (that check taken out) accepts it, so the check is what refuses it.

use std::cell::RefCell;
use std::collections::HashMap;

use stark::lookup::{BusInteraction, BusValue, Multiplicity};

use super::*;
use crate::tables::jumpdest_step;
use crate::tables::memw_w::{self, MemwWordConstraints, MemwWordRow, MessageKind, cols as mw};
use crate::tables::page::{DEFAULT_PAGE_SIZE, PageConfig};
use crate::tables::page_w::{self, FinalWordMap, FinalWordState};
use crate::tables::types::FE;
use crate::tables::word_memory::WORD_BYTES;
use crate::tables::word_memory_tests::{
    Bench, Piece, Table, Verdict, constraint_values, multiplicity, page_piece, table, verdict,
};

/// The page every operand sits on.
const DATA: u64 = 0x4_0000;
/// What a bitmap's place holds before its call.
const NOISE: u64 = 0xA5A5_5A5A_0F0F_F0F0;

thread_local! {
    /// The constraints taken out of JUMPDEST on this thread (a control).
    static SKIP: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

fn core_eval(row: &[FE]) -> Vec<FE> {
    SKIP.with(|s| constraint_values(&JumpdestMutant(s.borrow().clone()), row))
}

fn memw_w_eval(row: &[FE]) -> Vec<FE> {
    constraint_values(&MemwWordConstraints, row)
}

/// The verdict with the constraints `skip` taken out of JUMPDEST.
fn verdict_without(bench: &Bench, skip: &[usize]) -> Verdict {
    SKIP.with(|s| *s.borrow_mut() = skip.to_vec());
    let v = verdict(bench);
    SKIP.with(|s| s.borrow_mut().clear());
    v
}

/// A call of `code` at `timestamp`, its code at `code_at` (the bytes of its
/// last word past the code set to `tail`), its bitmap at `bitmap_at`.
fn op(code: &[u8], tail: u8, code_at: u64, bitmap_at: u64, timestamp: u64) -> JumpdestOperation {
    let len = code.len() as u64;
    let mut bytes = code.to_vec();
    bytes.resize(8 * source_words(len) as usize, tail);
    JumpdestOperation {
        timestamp,
        bitmap: bitmap_at,
        code: code_at,
        len,
        bytes,
    }
}

/// What the bench is made of: the calls (memory's view of them: the CPU
/// makes each, the register file holds its operands), the rows laid out (a
/// forger's to edit), where they are cut into two tables, extra step-table
/// rows a forger adds, and the interactions JUMPDEST has.
struct Scene {
    ops: Vec<JumpdestOperation>,
    rows: Vec<Row>,
    cut: Option<usize>,
    /// Edits to the laid-out rows' cells, `(row, column, value)`.
    cells: Vec<(usize, usize, u64)>,
    /// Tuples a forger's step table holds past the fixed rows.
    extra_steps: Vec<[u64; 4]>,
    interactions: Vec<BusInteraction>,
    /// Whether the register file answers x12's reads (a control's rows do
    /// not read it).
    reads_x12: bool,
}

impl Scene {
    fn of(ops: Vec<JumpdestOperation>) -> Self {
        let rows = ops.iter().flat_map(call_rows).collect();
        Scene {
            ops,
            rows,
            cut: None,
            cells: Vec::new(),
            extra_steps: Vec::new(),
            interactions: bus_interactions(),
            reads_x12: true,
        }
    }

    /// The JUMPDEST tables: the rows, cut where asked, then the edits.
    fn tables(&self) -> Vec<Table> {
        let parts: Vec<&[Row]> = match self.cut {
            Some(c) => vec![&self.rows[..c], &self.rows[c..]],
            None => vec![&self.rows[..]],
        };
        let mut tables: Vec<Table> = parts
            .iter()
            .map(|p| generate_rows(p, p.len().next_power_of_two().max(4), TraceForm::Wide))
            .collect();
        for &(row, col, value) in &self.cells {
            let (t, r) = match self.cut {
                Some(c) if row >= c => (1, row - c),
                _ => (0, row),
            };
            tables[t].main_table.set(r, col, FE::from(value));
        }
        tables
    }

    fn bench(&self) -> Bench {
        let tables = self.tables();
        let mut pieces = Vec::new();
        // The pages: every bitmap's place noise, then every code as read.
        let mut values: Vec<(u64, Vec<u64>)> = Vec::new();
        for o in &self.ops {
            values.push((o.bitmap, vec![NOISE; o.rows()]));
        }
        for o in &self.ops {
            let words = o
                .bytes
                .chunks_exact(8)
                .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
                .collect();
            values.push((o.code, words));
        }
        let mut data = vec![0u8; 0x2000];
        for (at, words) in &values {
            for (i, w) in words.iter().enumerate() {
                let off = (at - DATA) as usize + 8 * i;
                data[off..off + 8].copy_from_slice(&w.to_le_bytes());
            }
        }
        let page = PageConfig::with_data(DATA, data);
        // The memory: every word message of the rows, replayed in timestamp
        // order over the page (a message's old word is what it claims).
        let mut msgs = Vec::new();
        let mut steps: HashMap<Vec<u64>, FE> = HashMap::new();
        for t in &tables {
            for r in 0..t.num_rows() {
                let g = |c: usize| *t.get_main(r, c);
                for bi in &self.interactions {
                    let m = multiplicity(&bi.multiplicity, &g);
                    if m == FE::zero() {
                        continue;
                    }
                    let v: Vec<u64> = bi
                        .values
                        .iter()
                        .flat_map(|v| v.combine_from(g))
                        .map(|x: FE| x.canonical_u64())
                        .collect();
                    if bi.bus_id == u64::from(BusId::MemWordMsg) {
                        msgs.push(v);
                    } else if bi.bus_id == u64::from(BusId::JumpDestStep) {
                        let count = steps.entry(v).or_insert(FE::zero());
                        *count += m;
                    }
                }
            }
        }
        msgs.sort_by_key(|v| v[3]);
        let mut state: HashMap<u64, (u64, u64)> = HashMap::new();
        let mut memw = Vec::new();
        let mut keys = Vec::new();
        let size = DEFAULT_PAGE_SIZE as u64;
        for v in msgs {
            let key = v[1] | v[2] << 32;
            let (current, cur_ts) = *state.entry(key).or_insert_with(|| {
                let on = key % WORD_BYTES == 0 && key >= DATA && key - DATA < size;
                let init =
                    on.then(|| page_w::init_word(&page, ((key - DATA) / WORD_BYTES) as usize));
                (init.unwrap_or(0), 0)
            });
            let word = |lo: u64, hi: u64| lo | hi << 32;
            let (kind, old, new) = match v[0] {
                0 => (MessageKind::Access, word(v[4], v[5]), word(v[6], v[7])),
                _ => (MessageKind::Write, current, word(v[4], v[5])),
            };
            memw.push(
                MemwWordRow::new(kind, key - key % WORD_BYTES, v[3], cur_ts, old, new)
                    .expect("a replayed access"),
            );
            keys.push(key);
            state.insert(key, (new, v[3]));
        }
        let finals: FinalWordMap = state
            .iter()
            .filter(|(key, _)| *key % WORD_BYTES == 0 && **key >= DATA && **key - DATA < size)
            .map(|(&key, &(value, timestamp))| (key, FinalWordState { timestamp, value }))
            .collect();
        pieces.push(page_piece(&page, &finals));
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
            constraints: Some(memw_w_eval),
        });
        for (i, t) in tables.into_iter().enumerate() {
            pieces.push(Piece {
                name: format!("{NAME}[{i}]"),
                interactions: self.interactions.clone(),
                trace: t,
                preprocessed: Vec::new(),
                constraints: Some(core_eval),
            });
        }
        // The step table: the fixed rows, a forger's extra ones, each at the
        // count of the lanes' lookups of its tuple.
        let fixed = jumpdest_step::preprocessed_columns();
        let rows: Vec<[u64; 4]> = (0..jumpdest_step::NUM_ROWS)
            .map(jumpdest_step::tuple)
            .chain(self.extra_steps.iter().copied())
            .collect();
        let width = jumpdest_step::WIDTH;
        let stepper = table(rows.len(), width, |t, r| {
            for (c, &v) in rows[r].iter().enumerate() {
                t.main_table.set(r, c, FE::from(v));
            }
            let n = steps.get(rows[r].as_slice()).copied().unwrap_or(FE::zero());
            t.main_table.set(r, jumpdest_step::MU, n);
        });
        // Counted once: a tuple's later rows (none but a forger's) take none.
        let mut stepper = stepper;
        let mut seen = std::collections::HashSet::new();
        for (r, tuple) in rows.iter().enumerate() {
            if !seen.insert(*tuple) {
                stepper.main_table.set(r, jumpdest_step::MU, FE::zero());
            }
        }
        let preprocessed = fixed
            .into_iter()
            .map(|mut c| {
                c.resize(stepper.num_rows(), FE::zero());
                c
            })
            .collect();
        pieces.push(Piece {
            name: format!("{}[0]", jumpdest_step::NAME),
            interactions: jumpdest_step::bus_interactions(),
            trace: stepper,
            preprocessed,
            constraints: None,
        });
        // The CPU's calls and the register file, the verifier's.
        let calls = table(self.ops.len(), 2, |t, r| {
            t.main_table.set(r, 0, FE::from(self.ops[r].timestamp));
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
                    BusValue::constant(JUMPDEST_SYSCALL_NUMBER & 0xFFFF_FFFF),
                    BusValue::constant(JUMPDEST_SYSCALL_NUMBER >> 32),
                ],
            )],
            calls,
        ));
        let reads: Vec<(u64, u64, u64)> = self
            .ops
            .iter()
            .flat_map(|o| {
                [
                    (BITMAP_REGISTER, o.bitmap, o.timestamp),
                    (CODE_REGISTER, o.code, o.timestamp),
                    (LENGTH_REGISTER, o.len, o.timestamp),
                ]
            })
            .filter(|&(reg, _, _)| reg != LENGTH_REGISTER || self.reads_x12)
            .collect();
        let file = table(reads.len(), 5, |t, r| {
            let (reg, value, ts) = reads[r];
            for (c, v) in [2 * reg, value & 0xFFFF_FFFF, value >> 32, ts, 1]
                .into_iter()
                .enumerate()
            {
                t.main_table.set(r, c, FE::from(v));
            }
        });
        let zeros = || std::iter::repeat_n(BusValue::constant(0), 6);
        let mut tuple = vec![column(1), column(2)];
        tuple.extend(zeros());
        tuple.extend([
            BusValue::constant(1),
            column(0),
            BusValue::constant(0),
            column(1),
            column(2),
        ]);
        tuple.extend(zeros());
        tuple.extend([
            column(3),
            BusValue::constant(0),
            BusValue::constant(1),
            BusValue::constant(0),
            BusValue::constant(0),
        ]);
        pieces.push(truth(
            "REGS",
            vec![BusInteraction::receiver(
                BusId::Memw,
                Multiplicity::Column(4),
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

/// The word memory holds at `key` once the bench's messages ran.
fn final_word(bench: &Bench, key: u64) -> Option<u64> {
    let memw = bench.piece("MEMW_W");
    (0..memw.trace.num_rows())
        .rfind(|&r| {
            let g = |c: usize| memw.trace.get_main(r, c).canonical_u64();
            g(mw::ADDRESS_LO) | g(mw::ADDRESS_HI) << 32 == key
        })
        .map(|r| {
            let g = |c: usize| memw.trace.get_main(r, c).canonical_u64();
            g(mw::NEW_LO) | g(mw::NEW_HI) << 32
        })
}

/// A code with a JUMPDEST in PUSH data, a PUSH crossing the 64-byte word, and
/// JUMPDESTs after it: `n` bytes.
fn code(n: usize) -> Vec<u8> {
    let mut c = vec![0x5b, 0x60, 0x5b, 0x5b, 0x01];
    while c.len() < 62 {
        c.extend([0x80, 0x5b]);
    }
    c.truncate(62);
    c.push(0x62);
    while c.len() < n {
        c.push(0x5b);
    }
    c.truncate(n);
    c
}

/// The honest calls every forgery starts from: 65 bytes (a PUSH3 across the
/// word), one byte, 64 bytes ending in a PUSH32 cut by the end, 130 bytes
/// analysed in place (the bitmap over its own code), and three bytes with a
/// JUMPDEST in the middle, at 100, 104, 108, 112 and 116. Their rows: 0 and 1,
/// 2, 3, 4 to 6, 7.
fn honest_ops() -> Vec<JumpdestOperation> {
    let mut cut = code(63);
    cut.push(0x7f);
    vec![
        op(&code(65), 0x5b, DATA, DATA + 0x800, 100),
        op(&[0x5b], 0x5b, DATA + 0x100, DATA + 0x810, 104),
        op(&cut, 0x5b, DATA + 0x200, DATA + 0x818, 108),
        op(&code(130), 0x5b, DATA + 0x400, DATA + 0x400, 112),
        op(&[0x00, 0x5b, 0x00], 0x5b, DATA + 0x600, DATA + 0x820, 116),
    ]
}

/// ★ Honest calls balance and write the executor's bitmap: a PUSH crossing
/// the word, a PUSH32 cut by the end, JUMPDEST bytes past the code in its
/// last word, a call analysed in place, and a call cut across two tables.
fn jd_honest_calls_balance_and_write_the_walks_bitmap() {
    let mut scene = Scene::of(honest_ops());
    // The in-place call's three rows start at row 4: cut after its first.
    scene.cut = Some(5);
    let bench = scene.bench();
    let v = verdict(&bench);
    assert!(v.accepted(), "{v:?}");
    for o in &scene.ops {
        let want = executor::jumpdest::analyze(&o.bytes[..o.len as usize]);
        let got: Vec<u64> = (0..o.rows() as u64)
            .map(|i| final_word(&bench, o.bitmap + 8 * i).expect("a written word"))
            .collect();
        assert_eq!(got, want, "the call at {}", o.timestamp);
    }
}

/// Row `row`'s lane `lane` set to `(byte, next, hit)`, the following lanes
/// walked again from `next` (the row's word follows its hits).
fn forge_lane(scene: &mut Scene, row: usize, lane: usize, byte: u64, next: u8, hit: bool) {
    let mut r = scene.rows[row].clone();
    r.states[lane + 1] = next;
    r.hits[lane] = hit;
    for i in lane + 1..LANES {
        let (n, h) = step(r.states[i], r.bytes[i]);
        r.states[i + 1] = n;
        r.hits[i] = h;
    }
    scene.rows[row] = r;
    scene.cells.push((row, cols::B + lane, byte));
}

/// ★ A lane steps only as the fixed table says: a JUMPDEST in PUSH data
/// marked a hit, and a byte outside 0..256 that keeps its word's value (two
/// decompositions of one word), are each a lookup with no row; a forger's own
/// step table answers them but is not the verifier's (the control: the
/// fixed columns are what refuses).
fn jd_a_lane_steps_only_as_the_table_says() {
    // Lane 2 of the first call is 0x5b in PUSH1's data (state 1).
    let mut hit = Scene::of(honest_ops());
    assert_eq!((hit.rows[0].states[2], hit.rows[0].bytes[2]), (1, 0x5b));
    forge_lane(&mut hit, 0, 2, 0x5b, 0, true);
    // A byte of 0x15b at lane 2 and one less at lane 3 (0x5a, walked as
    // such): the word holds.
    let mut wide = Scene::of(honest_ops());
    wide.rows[0].bytes[3] = 0x5a;
    forge_lane(&mut wide, 0, 2, 0x15b, 0, false);
    for (name, mut scene, tuple) in [
        ("a hit in data", hit, [1, 0x5b, 0, 1]),
        ("a byte past 255", wide, [1, 0x15b, 0, 0]),
    ] {
        let v = verdict(&scene.bench());
        assert!(v.refused_only_on(BusId::JumpDestStep), "{name}: {v:?}");
        scene.extra_steps.push(tuple);
        let v = verdict(&scene.bench());
        assert!(
            v.left.is_empty() && v.broken.is_empty() && !v.preprocessed.is_empty(),
            "{name}, the forger's table: {v:?}"
        );
    }
}

/// ★ The word written is the real lanes' hits: a bit set past the code's end
/// (a JUMPDEST byte in the last word's tail) is refused by the word's sum;
/// with that sum taken out the forged word is written and accepted.
fn jd_the_word_written_is_the_real_lanes_hits() {
    let mut scene = Scene::of(honest_ops());
    // The first call's second row has one real byte; lane 2 is a tail 0x5b
    // its walk marks.
    let row = &scene.rows[1];
    assert_eq!((row.real, row.bytes[2], row.hits[2]), (1, 0x5b, true));
    let forged = row.word() | 1 << 2;
    scene.cells.push((1, cols::OUT, forged));
    let bench = scene.bench();
    let v = verdict(&bench);
    assert!(
        v.left.is_empty() && !v.broken.is_empty(),
        "the forged word: {v:?}"
    );
    assert!(
        v.broken.iter().all(|(_, _, c)| *c == constraint::OUT),
        "{v:?}"
    );
    assert!(verdict_without(&bench, &[constraint::OUT]).accepted());
    assert_eq!(final_word(&bench, DATA + 0x808), Some(forged));
}

/// ★ The length is x12's: a 65-byte call laid out as a 64-byte one (its last
/// row dropped, its first made the last) balances every bus but the register
/// read; with the read taken out it is accepted, its second word unwritten.
fn jd_the_length_is_the_registers() {
    let mut scene = Scene::of(honest_ops());
    scene.rows.remove(1);
    scene.rows[0].last = true;
    scene.rows[0].r = 63;
    let v = verdict(&scene.bench());
    assert!(v.refused_only_on(BusId::Memw), "{v:?}");
    scene.interactions = bus_interactions()
        .into_iter()
        .enumerate()
        .filter(|(i, _)| *i != 3)
        .map(|(_, bi)| bi)
        .collect();
    scene.reads_x12 = false;
    let bench = scene.bench();
    assert!(verdict(&bench).accepted());
    assert_eq!(final_word(&bench, DATA + 0x808), None);
}

/// ★ Every row chains from its call: the in-place call's middle row dropped
/// leaves its neighbours' links apart; with the links taken out the two
/// rows left stand alone and are accepted.
fn jd_every_row_chains_from_its_call() {
    let mut scene = Scene::of(honest_ops());
    // Rows 4, 5, 6 are the in-place call's.
    assert!(scene.rows[4].first && scene.rows[6].last);
    scene.rows.remove(5);
    let v = verdict(&scene.bench());
    assert!(v.refused_only_on(BusId::JumpDestNext), "{v:?}");
    scene.interactions = bus_interactions()
        .into_iter()
        .filter(|bi| bi.bus_id != u64::from(BusId::JumpDestNext))
        .collect();
    assert!(verdict(&scene.bench()).accepted());
}

/// ★ A call starts with no PUSH data pending: a first row walked from one
/// pending byte drops its first JUMPDEST; only `F·s[0]` refuses it.
fn jd_a_call_starts_with_nothing_pending() {
    let mut scene = Scene::of(honest_ops());
    let mut r = scene.rows[2].clone();
    assert!(r.first && r.hits[0]);
    r.states[0] = 1;
    for i in 0..LANES {
        let (n, h) = step(r.states[i], r.bytes[i]);
        r.states[i + 1] = n;
        r.hits[i] = h;
    }
    scene.rows[2] = r;
    let bench = scene.bench();
    let v = verdict(&bench);
    assert!(
        v.left.is_empty()
            && !v.broken.is_empty()
            && v.broken
                .iter()
                .all(|(_, _, c)| *c == constraint::START_STATE),
        "{v:?}"
    );
    assert!(verdict_without(&bench, &[constraint::START_STATE]).accepted());
}

/// ★ The real lanes are exactly the bytes left: a row that is not its call's
/// last holding 63 real bytes (its last JUMPDEST masked) is refused by
/// `(A − E)·(64 − U)`, and a last row holding one byte of the two left (its
/// second JUMPDEST masked) by `E·(R + 1 − U)`; each is accepted with its rule
/// taken out.
fn jd_the_real_lanes_are_the_bytes_left() {
    // Rows 5 and 6 are the in-place call's second (64 bytes) and last (2).
    for (row, real, rule) in [(5, 63, constraint::FULL), (6, 1, constraint::END)] {
        let mut scene = Scene::of(honest_ops());
        let r = &mut scene.rows[row];
        assert!(r.hits[real] && r.real == real + 1, "row {row}");
        assert_eq!(r.last, rule == constraint::END, "row {row}");
        r.real = real;
        let bench = scene.bench();
        let v = verdict(&bench);
        assert!(
            v.left.is_empty()
                && !v.broken.is_empty()
                && v.broken.iter().all(|(_, _, c)| *c == rule),
            "row {row}: {v:?}"
        );
        assert!(verdict_without(&bench, &[rule]).accepted(), "row {row}");
    }
}

/// ★ A JUMPDEST lane's real bytes are a prefix: a last row with a hole (lane
/// 1 masked, lane 2 past the code taken in its place, the count kept) writes
/// a tail byte's JUMPDEST for the real one; only `v[2]·(1 − v[1])` refuses
/// it, and with that rule out it is accepted.
fn jd_the_real_lanes_are_a_prefix() {
    let mut scene = Scene::of(honest_ops());
    let r = &scene.rows[6];
    assert!(r.last && r.real == 2 && r.hits[..3] == [true, true, true]);
    let rule = constraint::V_PREFIX + 1;
    scene.cells.extend([
        (6, cols::V + 1, 0),
        (6, cols::V + 2, 1),
        (6, cols::OUT, 0b101),
    ]);
    let bench = scene.bench();
    let v = verdict(&bench);
    assert!(
        v.left.is_empty() && !v.broken.is_empty() && v.broken.iter().all(|b| b.2 == rule),
        "{v:?}"
    );
    assert!(verdict_without(&bench, &[rule]).accepted());
    assert_eq!(final_word(&bench, DATA + 0x410), Some(0b101));
}

/// ★ Each real-byte flag is a bit: on the three-byte call's row, `v[1] = 2`
/// (the count kept, `1 + 2 + 0`) moves the middle JUMPDEST's bit from 1 to 2;
/// only `v[1]`'s bit rule refuses it, and with that rule out it is accepted.
fn jd_each_real_flag_is_a_bit() {
    let mut scene = Scene::of(honest_ops());
    let r = &scene.rows[7];
    assert!(r.first && r.last && r.real == 3 && r.word() == 0b010);
    let rule = constraint::V_BITS + 1;
    scene.cells.extend([
        (7, cols::V + 1, 2),
        (7, cols::V + 2, 0),
        (7, cols::OUT, 0b100),
    ]);
    let bench = scene.bench();
    let v = verdict(&bench);
    assert!(
        v.left.is_empty() && !v.broken.is_empty() && v.broken.iter().all(|b| b.2 == rule),
        "{v:?}"
    );
    assert!(verdict_without(&bench, &[rule]).accepted());
    assert_eq!(final_word(&bench, DATA + 0x820), Some(0b100));
}

/// ★ A padding row is no call's first or last row. A padding row with `F`
/// set in the one-byte call's first row's place (it takes the call and the
/// register reads, and passes the call's link to the real row, now not
/// first) is refused by `F·(1 − A)` alone, and accepted with that rule out:
/// a guard, since the real row then holds the same bytes and state and
/// writes the walk's word. A padding row with `E` set is refused by
/// `E·(1 − A)` and by `(A − E)·(64 − U)`: the second rule implies the first.
fn jd_a_padding_row_is_no_first_or_last_row() {
    let mut scene = Scene::of(honest_ops());
    let call = scene.rows[2].clone();
    assert!(call.first && call.last);
    scene.rows[2].first = false;
    let at = scene.rows.len();
    scene.rows.push(Row {
        last: false,
        real: 0,
        bytes: [0; LANES],
        states: [0; LANES + 1],
        hits: [false; LANES],
        ..call.clone()
    });
    scene.cells.push((at, cols::A, 0));
    let bench = scene.bench();
    let v = verdict(&bench);
    let rule = constraint::FIRST_ACTIVE;
    assert!(
        v.left.is_empty() && !v.broken.is_empty() && v.broken.iter().all(|b| b.2 == rule),
        "{v:?}"
    );
    assert!(verdict_without(&bench, &[rule]).accepted());
    assert_eq!(final_word(&bench, DATA + 0x810), Some(1));
    let mut last = Scene::of(honest_ops());
    let at = last.rows.len();
    last.cells.extend([(at, cols::E, 1)]);
    last.rows.push(Row {
        first: false,
        last: false,
        real: 0,
        bytes: [0; LANES],
        states: [0; LANES + 1],
        hits: [false; LANES],
        ..call
    });
    last.cells.extend([(at, cols::A, 0), (at, cols::F, 0)]);
    let v = verdict(&last.bench());
    let broken: std::collections::BTreeSet<usize> = v.broken.iter().map(|b| b.2).collect();
    assert!(
        broken.contains(&constraint::LAST_ACTIVE) && broken.contains(&constraint::FULL),
        "{v:?}"
    );
}

/// ★ JUMPDEST's rules (`tables::jumpdest`), each a case: the honest calls,
/// then one forgery a rule with its control.
#[test]
fn jumpdest_rules_hold() {
    crate::tables::run_cases!(
        jd_honest_calls_balance_and_write_the_walks_bitmap,
        jd_a_lane_steps_only_as_the_table_says,
        jd_the_word_written_is_the_real_lanes_hits,
        jd_the_length_is_the_registers,
        jd_every_row_chains_from_its_call,
        jd_a_call_starts_with_nothing_pending,
        jd_the_real_lanes_are_the_bytes_left,
        jd_the_real_lanes_are_a_prefix,
        jd_each_real_flag_is_a_bit,
        jd_a_padding_row_is_no_first_or_last_row,
        jd_counts_and_the_step_table,
    );
}

/// The interaction and constraint counts the module states, and the step
/// table: `2^14` rows, each the executor's step of its state and byte.
fn jd_counts_and_the_step_table() {
    assert_eq!(bus_interactions().len(), NUM_INTERACTIONS);
    assert_eq!(NUM_INTERACTIONS, 84);
    assert_eq!(JumpdestConstraints.meta().len(), NUM_CONSTRAINTS);
    assert_eq!(jumpdest_step::NUM_ROWS, 1 << 14);
    let columns = jumpdest_step::preprocessed_columns();
    assert_eq!(columns.len(), 4);
    for i in [
        0,
        0x5b,
        0x5f,
        0x60,
        0x7f,
        0x80,
        256 + 0x5b,
        32 * 256 + 0x7f,
        63 * 256 + 0xff,
    ] {
        let (state, byte) = ((i / 256) as u8, (i % 256) as u8);
        let (next, hit) = step(state, byte);
        let want = [state, byte, next, u8::from(hit)].map(|v| FE::from(u64::from(v)));
        assert_eq!(std::array::from_fn(|c| columns[c][i]), want, "row {i}");
    }
}

/// The honest rows the word format's census reads JUMPDEST's constraints on
/// (`word_memory_tests::chip_rows`): the honest calls' rows.
pub(in crate::tables) fn census_rows() -> Vec<Vec<FE>> {
    let rows: Vec<Row> = honest_ops().iter().flat_map(call_rows).collect();
    let t = generate_rows(&rows, rows.len().next_power_of_two(), TraceForm::Wide);
    (0..rows.len())
        .map(|r| (0..cols::NUM_COLUMNS).map(|c| *t.get_main(r, c)).collect())
        .collect()
}

/// JUMPDEST's constraints on one row, for the census.
pub(in crate::tables) fn census_constraints(row: &[FE]) -> Vec<FE> {
    constraint_values(&JumpdestConstraints, row)
}
