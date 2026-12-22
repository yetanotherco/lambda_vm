//! ★ Memory as 8-byte words (`tables::word_memory`), on hand-built traces with
//! no proof: PAGE_W and MEMW_W, two stand-in chips and a stand-in register
//! file, every rule of the word format shown load-bearing by a forgery and a
//! control mutant, and a census of the block's AIR set under the word format.
//!
//! The bench reads a set of tables the way a verifier would, without the
//! proof:
//! - every bus's net as a multiset of tuples, each tuple with its trailing
//!   zeros stripped, since the LogUp fingerprint has no length term and a short
//!   tuple equals a long one ending in zeros;
//! - BITWISE as its preprocessed tuples: a lookup it has no row for is never
//!   answered, and only its multiplicities are the prover's;
//! - every table's constraints on every row;
//! - every preprocessed column against the verifier's own.
//!
//! The stand-in chips are held as a real chip is: each reads its pointer from
//! register x12 as HINT does (`hint.rs`' register read), takes its call on the
//! `Ecall` bus at the call's timestamp, accesses two words at `pointer + 8i`
//! with messages at that timestamp and multiplicity (a bit), and a writer
//! range-checks the 16-bit halves of the words it writes. The stand-in
//! register file answers a register read only with the register's true value
//! (its value columns are the verifier's), and the stand-in clock's calls are
//! the verifier's, though a forger may leave a read unanswered. A forgery is a malicious prover's edit of an honest
//! bench; each one a check refuses also runs with that one check taken out (a
//! control mutant) and is then accepted, so the check is what refuses it.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use stark::constraints::builder::ConstraintSet;
use stark::lookup::{BusInteraction, BusValue, LinearTerm, Multiplicity, Packing};
use stark::proof::options::ProofOptions;
use stark::trace::TraceTable;

use super::gpack::TraceForm;
use super::memw_w::{self, MemwWordConstraints, MemwWordRow, MessageKind, cols as mw};
use super::page::{DEFAULT_PAGE_SIZE, PageConfig};
use super::page_w::{self, FinalWordMap, FinalWordState, cols as pw};
use super::types::{BusId, FE, GoldilocksExtension, GoldilocksField};
use super::word_memory::{access_message, checked_word, column, halves, term, write_message};
use crate::block_whir;
use crate::call_tables::CallTable;

pub(super) type Table = TraceTable<GoldilocksField, GoldilocksExtension>;

/// A table's constraints evaluated on one row.
pub(super) type Eval = fn(&[FE]) -> Vec<FE>;

/// The field's order: `−k` reads as `P − k`.
pub(super) const P: u64 = 0xFFFF_FFFF_0000_0001;

/// The register the stand-in chips read their pointer from (HINT's `out`).
const CHIP_REG: u64 = 12;

// ---- the bench ----

/// One table of a bench.
#[derive(Clone)]
pub(super) struct Piece {
    pub(super) name: String,
    pub(super) interactions: Vec<BusInteraction>,
    pub(super) trace: Table,
    /// The verifier's own values of the table's preprocessed prefix.
    pub(super) preprocessed: Vec<Vec<FE>>,
    /// The table's constraints on one row.
    pub(super) constraints: Option<Eval>,
}

#[derive(Clone, Default)]
pub(super) struct Bench {
    pub(super) pieces: Vec<Piece>,
}

impl Bench {
    pub(super) fn piece(&self, name: &str) -> &Piece {
        self.pieces
            .iter()
            .find(|p| p.name == name)
            .unwrap_or_else(|| panic!("the bench holds {name}"))
    }

    pub(super) fn piece_mut(&mut self, name: &str) -> &mut Piece {
        self.pieces
            .iter_mut()
            .find(|p| p.name == name)
            .unwrap_or_else(|| panic!("the bench holds {name}"))
    }

    pub(super) fn get(&self, name: &str, row: usize, col: usize) -> FE {
        *self.piece(name).trace.get_main(row, col)
    }

    pub(super) fn set(&mut self, name: &str, row: usize, col: usize, value: FE) {
        self.piece_mut(name).trace.main_table.set(row, col, value);
    }

    pub(super) fn set_u64(&mut self, name: &str, row: usize, col: usize, value: u64) {
        self.set(name, row, col, FE::from(value));
    }

    /// `name`'s interactions replaced by `interactions`: a control mutant.
    pub(super) fn with_interactions(
        mut self,
        name: &str,
        interactions: Vec<BusInteraction>,
    ) -> Self {
        self.piece_mut(name).interactions = interactions;
        self
    }
}

/// What a verifier would refuse a bench for.
#[derive(Debug, Default)]
pub(super) struct Verdict {
    /// Per bus, the tuples whose net is not zero (trailing zeros stripped).
    pub(super) left: BTreeMap<u64, Vec<(Vec<u64>, i128)>>,
    /// Lookups no BITWISE row answers: `(bus, tuple)`.
    pub(super) unanswered: Vec<(u64, Vec<u64>)>,
    /// `(table, row, constraint)` that does not read zero.
    pub(super) broken: Vec<(String, usize, usize)>,
    /// `(table, row, column)` whose preprocessed value is not the verifier's.
    pub(super) preprocessed: Vec<(String, usize, usize)>,
}

impl Verdict {
    pub(super) fn accepted(&self) -> bool {
        self.left.is_empty()
            && self.unanswered.is_empty()
            && self.broken.is_empty()
            && self.preprocessed.is_empty()
    }

    pub(super) fn left_on(&self, bus: BusId) -> &[(Vec<u64>, i128)] {
        self.left
            .get(&u64::from(bus))
            .map_or(&[][..], |v| v.as_slice())
    }

    /// Only `bus` is unbalanced, and nothing else is refused.
    pub(super) fn refused_only_on(&self, bus: BusId) -> bool {
        self.left.keys().all(|&b| b == u64::from(bus))
            && !self.left_on(bus).is_empty()
            && self.unanswered.is_empty()
            && self.broken.is_empty()
            && self.preprocessed.is_empty()
    }
}

pub(super) fn multiplicity(m: &Multiplicity, g: &dyn Fn(usize) -> FE) -> FE {
    let linear = |terms: &[LinearTerm]| {
        terms.iter().fold(FE::zero(), |acc, t| match *t {
            LinearTerm::Column {
                coefficient,
                column,
            } => acc + g(column) * FE::from(coefficient),
            LinearTerm::ColumnUnsigned {
                coefficient,
                column,
            } => acc + g(column) * FE::from(coefficient),
            LinearTerm::Constant(v) => acc + FE::from(v),
        })
    };
    match m {
        Multiplicity::One => FE::one(),
        Multiplicity::Column(c) => g(*c),
        Multiplicity::Sum(a, b) => g(*a) + g(*b),
        Multiplicity::Negated(c) => FE::one() - g(*c),
        Multiplicity::Diff(a, b) => g(*a) - g(*b),
        Multiplicity::Sum3(a, b, c) => g(*a) + g(*b) + g(*c),
        Multiplicity::Linear(ts) => linear(ts),
    }
}

/// Whether BITWISE has a row for a lookup tuple (trailing zeros stripped).
fn answered(bus: u64, tuple: &[u64]) -> bool {
    let at = |i: usize| tuple.get(i).copied().unwrap_or(0);
    if bus == u64::from(BusId::IsHalfword) {
        tuple.len() <= 1 && at(0) < 1 << 16
    } else if bus == u64::from(BusId::AreBytes) {
        tuple.len() <= 2 && at(0) < 256 && at(1) < 256
    } else if bus == u64::from(BusId::Msb8) {
        // `(byte, its top bit)`.
        tuple.len() <= 2 && at(0) < 256 && at(1) == at(0) >> 7
    } else if bus == u64::from(BusId::ByteAlu) {
        // `(XOR, a, b, a ⊕ b)` on bytes (the only byte operation the word
        // benches send).
        tuple.len() <= 4
            && at(0) == u64::from(super::types::alu_op::XOR)
            && at(1) < 256
            && at(2) < 256
            && at(3) == at(1) ^ at(2)
    } else {
        false
    }
}

const LOOKUPS: [BusId; 4] = [
    BusId::IsHalfword,
    BusId::AreBytes,
    BusId::Msb8,
    BusId::ByteAlu,
];

fn signed(v: FE) -> i128 {
    let v = v.canonical_u64();
    if v > u64::MAX / 2 {
        -((FE::zero() - FE::from(v)).canonical_u64() as i128)
    } else {
        v as i128
    }
}

pub(super) fn verdict(bench: &Bench) -> Verdict {
    let mut net: HashMap<(u64, Vec<u64>), FE> = HashMap::new();
    let mut out = Verdict::default();
    for piece in &bench.pieces {
        let t = &piece.trace;
        for row in 0..t.num_rows() {
            let g = |c: usize| *t.get_main(row, c);
            for bi in &piece.interactions {
                let m = multiplicity(&bi.multiplicity, &g);
                if m == FE::zero() {
                    continue;
                }
                let mut tuple: Vec<u64> = bi
                    .values
                    .iter()
                    .flat_map(|v| v.combine_from(g))
                    .map(|x: FE| x.canonical_u64())
                    .collect();
                while tuple.last() == Some(&0) {
                    tuple.pop();
                }
                let e = net.entry((bi.bus_id, tuple)).or_insert(FE::zero());
                *e = if bi.is_sender { *e + m } else { *e - m };
            }
            if let Some(eval) = piece.constraints {
                let values = eval(&row_of(t, row));
                out.broken.extend(
                    (0..values.len())
                        .filter(|&k| values[k] != FE::zero())
                        .map(|k| (piece.name.clone(), row, k)),
                );
            }
            for (c, column) in piece.preprocessed.iter().enumerate() {
                if *t.get_main(row, c) != column[row] {
                    out.preprocessed.push((piece.name.clone(), row, c));
                }
            }
        }
    }
    let lookups: Vec<u64> = LOOKUPS.iter().map(|&b| u64::from(b)).collect();
    for ((bus, tuple), v) in net {
        if v == FE::zero() {
            continue;
        }
        if lookups.contains(&bus) {
            if !answered(bus, &tuple) {
                out.unanswered.push((bus, tuple));
            }
        } else {
            out.left.entry(bus).or_default().push((tuple, signed(v)));
        }
    }
    out.unanswered.sort();
    for tuples in out.left.values_mut() {
        tuples.sort();
    }
    out
}

fn row_of(t: &Table, r: usize) -> Vec<FE> {
    (0..t.main_table.width).map(|c| *t.get_main(r, c)).collect()
}

/// A constraint set's values on one row.
pub(super) fn constraint_values<CS: ConstraintSet<GoldilocksField, GoldilocksExtension>>(
    set: &CS,
    row: &[FE],
) -> Vec<FE> {
    use math::field::element::FieldElement;
    use stark::constraints::builder::ProverEvalFolder;
    use stark::frame::Frame;
    use stark::table::TableView;
    use stark::traits::TransitionEvaluationContext;
    let n = set.meta().len();
    let frame = Frame::<GoldilocksField, GoldilocksExtension>::new(vec![TableView::new(
        vec![row.to_vec()],
        vec![vec![]],
    )]);
    let no_e: Vec<FieldElement<GoldilocksExtension>> = vec![];
    let offset_e = FieldElement::<GoldilocksExtension>::zero();
    let ctx =
        TransitionEvaluationContext::new_prover(frame.as_row_frame(), &no_e, &no_e, &offset_e);
    let mut base = vec![FE::zero(); n];
    let mut ext = vec![FieldElement::<GoldilocksExtension>::zero(); n];
    let mut folder = ProverEvalFolder::new(&ctx, &mut base, &mut ext);
    set.eval(&mut folder);
    base
}

fn memw_w_constraints(row: &[FE]) -> Vec<FE> {
    constraint_values(&MemwWordConstraints, row)
}

/// A wide table of `rows` (padded with zero rows to a power of two, at least
/// four) and `width` columns, `fill` writing each row.
pub(super) fn table(rows: usize, width: usize, fill: impl Fn(&mut Table, usize)) -> Table {
    let num_rows = rows.next_power_of_two().max(4);
    let mut t = TraceTable::new_main(vec![FE::zero(); num_rows * width], width, 1);
    for row in 0..rows {
        fill(&mut t, row);
    }
    t
}

/// `t` with `extra` zero columns appended.
pub(super) fn widen(t: &Table, extra: usize) -> Table {
    let width = t.main_table.width + extra;
    let mut w = TraceTable::new_main(vec![FE::zero(); t.num_rows() * width], width, 1);
    for row in 0..t.num_rows() {
        for c in 0..t.main_table.width {
            w.main_table.set(row, c, *t.get_main(row, c));
        }
    }
    w
}

// ---- the stand-ins ----

/// The stand-in chips' columns.
mod chip {
    pub const PTR_LO: usize = 0;
    pub const PTR_HI: usize = 1;
    pub const TS: usize = 2;
    pub const MU: usize = 3;
    /// Word `i`'s four 16-bit halves, low first, at `H[4i..4i + 4]`.
    pub const H: [usize; 8] = [4, 5, 6, 7, 8, 9, 10, 11];
    pub const NUM_COLUMNS: usize = 12;
}

/// The call number the stand-in chips answer on the `Ecall` bus.
const CHIP_CALL: u64 = 0x5151;

/// The stand-in clock's columns, all the verifier's: a call's timestamp and
/// its multiplicity. The CPU sends each ECALL once, at its cycle's timestamp.
mod clock {
    pub const TS: usize = 0;
    pub const MU: usize = 1;
    pub const NUM_COLUMNS: usize = 2;
}

/// The stand-in clock's `Ecall` send `(TS, 0, CHIP_CALL, 0)`, the CPU's.
fn clock_interactions() -> Vec<BusInteraction> {
    vec![BusInteraction::sender(
        BusId::Ecall,
        Multiplicity::Column(clock::MU),
        vec![
            column(clock::TS),
            BusValue::constant(0),
            BusValue::constant(CHIP_CALL),
            BusValue::constant(0),
        ],
    )]
}

/// Word `i` of a stand-in chip as its two 32-bit halves, each two 16-bit
/// columns.
fn chip_word(i: usize) -> [BusValue; 2] {
    let h = |k: usize| chip::H[4 * i + k];
    [
        BusValue::linear(vec![term(1, h(0)), term(1 << 16, h(1))]),
        BusValue::linear(vec![term(1, h(2)), term(1 << 16, h(3))]),
    ]
}

/// The stand-in chips' constraint: `MU` a bit.
fn chip_constraints(row: &[FE]) -> Vec<FE> {
    vec![row[chip::MU] * (FE::one() - row[chip::MU])]
}

/// Sets word `i` of `piece`'s chip row `row` to `(lo, hi)` (each up to 48
/// bits: a forger's half past 32 bits sits in its high 16-bit column).
pub(super) fn set_chip_word(
    bench: &mut Bench,
    piece: &str,
    row: usize,
    i: usize,
    lo: u64,
    hi: u64,
) {
    for (k, half) in [lo & 0xFFFF, lo >> 16, hi & 0xFFFF, hi >> 16]
        .into_iter()
        .enumerate()
    {
        bench.set_u64(piece, row, chip::H[4 * i + k], half);
    }
}

/// A register read of `reg` → `(lo, hi)` at `(ts, 0)` on `Memw`, in HINT's
/// 24-value shape (`is_register` the constant 1, width 2).
fn register_read(reg: u64, lo: BusValue, hi: BusValue, ts: BusValue) -> Vec<BusValue> {
    let mut v = Vec::with_capacity(24);
    v.extend([lo.clone(), hi.clone()]);
    v.extend(std::iter::repeat_n(BusValue::constant(0), 6));
    v.extend([
        BusValue::constant(1),
        BusValue::constant(2 * reg),
        BusValue::constant(0),
    ]);
    v.extend([lo, hi]);
    v.extend(std::iter::repeat_n(BusValue::constant(0), 6));
    v.extend([
        ts,
        BusValue::constant(0),
        BusValue::constant(1),
        BusValue::constant(0),
        BusValue::constant(0),
    ]);
    v
}

/// A stand-in chip, as a real one is held (the census's sender rules): it
/// reads its pointer from x12, takes its call on the `Ecall` bus at the
/// call's timestamp, and writes (or reads) two words at `pointer + 8i`, one
/// message a word at the call's timestamp and multiplicity; a writer checks
/// the 16-bit halves of each word it writes, a reader sends old = new.
fn chip_interactions(kind: MessageKind) -> Vec<BusInteraction> {
    let mu = || Multiplicity::Column(chip::MU);
    let mut out = vec![BusInteraction::sender(
        BusId::Memw,
        mu(),
        register_read(
            CHIP_REG,
            column(chip::PTR_LO),
            column(chip::PTR_HI),
            column(chip::TS),
        ),
    )];
    for i in 0..2 {
        let address = [
            BusValue::linear(vec![
                term(1, chip::PTR_LO),
                LinearTerm::Constant(8 * i as i64),
            ]),
            column(chip::PTR_HI),
        ];
        let message = match kind {
            MessageKind::Write => write_message(address, column(chip::TS), chip_word(i)),
            MessageKind::Access => {
                access_message(address, column(chip::TS), chip_word(i), chip_word(i))
            }
        };
        out.push(BusInteraction::sender(BusId::MemWordMsg, mu(), message));
    }
    out.push(BusInteraction::receiver(
        BusId::Ecall,
        mu(),
        vec![
            column(chip::TS),
            BusValue::constant(0),
            BusValue::constant(CHIP_CALL),
            BusValue::constant(0),
        ],
    ));
    if kind == MessageKind::Write {
        out.extend(
            chip::H.map(|h| BusInteraction::sender(BusId::IsHalfword, mu(), vec![column(h)])),
        );
    }
    out
}

/// The stand-in register file's columns: the verifier's (the register, its
/// value at the timestamp) and the multiplicity.
mod regs {
    pub const REG2: usize = 0;
    pub const VALUE_LO: usize = 1;
    pub const VALUE_HI: usize = 2;
    pub const TS: usize = 3;
    pub const MU: usize = 4;
    pub const NUM_COLUMNS: usize = 5;
}

fn register_file_interactions() -> Vec<BusInteraction> {
    let mut tuple = register_read(
        0,
        column(regs::VALUE_LO),
        column(regs::VALUE_HI),
        column(regs::TS),
    );
    tuple[9] = column(regs::REG2);
    vec![BusInteraction::receiver(
        BusId::Memw,
        Multiplicity::Column(regs::MU),
        tuple,
    )]
}

#[derive(Clone, Copy)]
pub(super) struct ChipRow {
    pub(super) ptr: u64,
    pub(super) ts: u64,
    pub(super) words: [u64; 2],
}

#[derive(Clone, Copy)]
struct RegRow {
    reg: u64,
    value: u64,
    ts: u64,
}

// ---- the honest model ----

/// The pages of the honest benches: a zero page at 0, an ELF page, a
/// private-input page and the top stack page (high word `0xFFFFFFFF`).
pub(super) fn pages() -> Vec<PageConfig> {
    let elf: Vec<u8> = (0..4096u32).map(|i| (i * 37 + 11) as u8).collect();
    let input: Vec<u8> = (0..4096u32).map(|i| (i * 101 + 3) as u8).collect();
    vec![
        PageConfig::zero_init(0),
        PageConfig::with_data(ELF_BASE, elf),
        PageConfig::with_private_input(executor::vm::memory::PRIVATE_INPUT_START_INDEX, input),
        PageConfig::zero_init(STACK_BASE),
    ]
}

pub(super) const ELF_BASE: u64 = 0x40000;
pub(super) const STACK_BASE: u64 = 0xFFFF_FFFF_FFFC_0000;
pub(super) const INPUT_BASE: u64 = executor::vm::memory::PRIVATE_INPUT_START_INDEX;

/// Words in memory as the honest accesses leave them, and the rows they make.
pub(super) struct Model {
    pub(super) pages: Vec<PageConfig>,
    pub(super) words: FinalWordMap,
    pub(super) memw_w: Vec<MemwWordRow>,
    writers: Vec<ChipRow>,
    pub(super) readers: Vec<ChipRow>,
    regs: Vec<RegRow>,
    /// The calls' timestamps, as the clock has them.
    calls: Vec<u64>,
}

impl Model {
    pub(super) fn new(pages: Vec<PageConfig>) -> Self {
        Self {
            pages,
            words: FinalWordMap::new(),
            memw_w: Vec::new(),
            writers: Vec::new(),
            readers: Vec::new(),
            regs: Vec::new(),
            calls: Vec::new(),
        }
    }

    fn current(&self, address: u64) -> FinalWordState {
        if let Some(&state) = self.words.get(&address) {
            return state;
        }
        let page = self
            .pages
            .iter()
            .find(|p| {
                address
                    .checked_sub(p.page_base)
                    .is_some_and(|d| d < DEFAULT_PAGE_SIZE as u64)
            })
            .unwrap_or_else(|| panic!("a page holds {address:#x}"));
        FinalWordState {
            timestamp: 0,
            value: page_w::init_word(page, ((address - page.page_base) / 8) as usize),
        }
    }

    fn touch(&mut self, kind: MessageKind, address: u64, ts: u64, new: u64) {
        let old = self.current(address);
        let row = MemwWordRow::new(kind, address, ts, old.timestamp, old.value, new)
            .expect("an honest word access");
        self.memw_w.push(row);
        self.words.insert(
            address,
            FinalWordState {
                timestamp: ts,
                value: new,
            },
        );
    }

    pub(super) fn write(&mut self, ptr: u64, ts: u64, words: [u64; 2]) {
        self.regs.push(RegRow {
            reg: CHIP_REG,
            value: ptr,
            ts,
        });
        for (i, &w) in words.iter().enumerate() {
            self.touch(MessageKind::Write, ptr + 8 * i as u64, ts, w);
        }
        self.writers.push(ChipRow { ptr, ts, words });
        self.calls.push(ts);
    }

    pub(super) fn read(&mut self, ptr: u64, ts: u64) -> [u64; 2] {
        self.regs.push(RegRow {
            reg: CHIP_REG,
            value: ptr,
            ts,
        });
        let words = [self.current(ptr).value, self.current(ptr + 8).value];
        for (i, &w) in words.iter().enumerate() {
            self.touch(MessageKind::Access, ptr + 8 * i as u64, ts, w);
        }
        self.readers.push(ChipRow { ptr, ts, words });
        self.calls.push(ts);
        words
    }

    pub(super) fn bench(&self) -> Bench {
        self.bench_with(
            self.pages
                .iter()
                .map(|config| page_piece(config, &self.words))
                .collect(),
        )
    }

    /// The bench with `pieces` as its page tables, the rest as [`Self::bench`]
    /// lays it out.
    pub(super) fn bench_with(&self, mut pieces: Vec<Piece>) -> Bench {
        pieces.push(Piece {
            name: "MEMW_W".into(),
            interactions: memw_w::bus_interactions(),
            trace: memw_w::generate_memw_w_trace_segments_as(&[&self.memw_w], TraceForm::Wide),
            preprocessed: Vec::new(),
            constraints: Some(memw_w_constraints),
        });
        for (name, rows, kind) in [
            ("WRITER", &self.writers, MessageKind::Write),
            ("READER", &self.readers, MessageKind::Access),
        ] {
            pieces.push(Piece {
                name: name.into(),
                interactions: chip_interactions(kind),
                trace: table(rows.len(), chip::NUM_COLUMNS, |t, row| {
                    let r = rows[row];
                    let (lo, hi) = halves(r.ptr);
                    t.main_table.set(row, chip::PTR_LO, FE::from(u64::from(lo)));
                    t.main_table.set(row, chip::PTR_HI, FE::from(u64::from(hi)));
                    t.main_table.set(row, chip::TS, FE::from(r.ts));
                    t.main_table.set(row, chip::MU, FE::one());
                    for (i, &w) in r.words.iter().enumerate() {
                        for k in 0..4 {
                            let half = (w >> (16 * k)) & 0xFFFF;
                            t.main_table.set(row, chip::H[4 * i + k], FE::from(half));
                        }
                    }
                }),
                preprocessed: Vec::new(),
                constraints: Some(chip_constraints),
            });
        }
        // The clock is the verifier's: a forger may not move a call.
        let calls = table(self.calls.len(), clock::NUM_COLUMNS, |t, row| {
            t.main_table.set(row, clock::TS, FE::from(self.calls[row]));
            t.main_table.set(row, clock::MU, FE::one());
        });
        let truth = (0..clock::NUM_COLUMNS)
            .map(|c| {
                (0..calls.num_rows())
                    .map(|r| *calls.get_main(r, c))
                    .collect()
            })
            .collect();
        pieces.push(Piece {
            name: "CLOCK".into(),
            interactions: clock_interactions(),
            trace: calls,
            preprocessed: truth,
            constraints: None,
        });
        let regs = table(self.regs.len(), regs::NUM_COLUMNS, |t, row| {
            let r = self.regs[row];
            let (lo, hi) = halves(r.value);
            t.main_table.set(row, regs::REG2, FE::from(2 * r.reg));
            t.main_table
                .set(row, regs::VALUE_LO, FE::from(u64::from(lo)));
            t.main_table
                .set(row, regs::VALUE_HI, FE::from(u64::from(hi)));
            t.main_table.set(row, regs::TS, FE::from(r.ts));
            t.main_table.set(row, regs::MU, FE::one());
        });
        // The register file's values are the verifier's: a forger may leave a
        // read unanswered (its multiplicity), never answer it with another value.
        let truth = (0..regs::MU)
            .map(|c| (0..regs.num_rows()).map(|r| *regs.get_main(r, c)).collect())
            .collect();
        pieces.push(Piece {
            name: "REGS".into(),
            interactions: register_file_interactions(),
            trace: regs,
            preprocessed: truth,
            constraints: None,
        });
        Bench { pieces }
    }
}

pub(super) fn page_name(base: u64) -> String {
    format!("{}{base:#x}", page_w::NAME_PREFIX)
}

pub(super) fn page_piece(config: &PageConfig, words: &FinalWordMap) -> Piece {
    Piece {
        name: page_name(config.page_base),
        interactions: page_w::bus_interactions(config.page_base, config.is_private_input)
            .expect("an aligned page"),
        trace: page_w::generate_page_w_trace(config, words).expect("an aligned page"),
        preprocessed: page_w::preprocessed_columns_of(config),
        constraints: None,
    }
}

/// The honest bench every forgery starts from: chips write and read words on
/// every page kind, a private input word is read, the stack is written.
fn honest() -> (Model, Bench) {
    let m = honest_model(|_| {});
    let bench = m.bench();
    (m, bench)
}

/// [`honest`]'s accesses, `between` run after the write at 8 and before the
/// read at 12.
fn honest_model(between: impl Fn(&mut Model)) -> Model {
    let mut m = Model::new(pages());
    m.write(0x100, 8, [0x1122_3344_5566_7788, 0xFFFF_FFFF_FFFF_FFFF]);
    between(&mut m);
    m.read(0x100, 12);
    m.read(ELF_BASE + 0x40, 16);
    m.write(ELF_BASE + 0x40, 20, [7, 9]);
    m.read(INPUT_BASE + 0x10, 24);
    m.write(STACK_BASE + 0x3_FF00, 28, [0xDEAD_BEEF, 0xCAFE]);
    m.read(STACK_BASE + 0x3_FF00, 32);
    m
}

/// The MEMW_W row of the access to `address` at `ts`.
pub(super) fn memw_w_row(m: &Model, address: u64, ts: u64) -> usize {
    m.memw_w
        .iter()
        .position(|r| r.address() == address && r.timestamp() == ts)
        .unwrap_or_else(|| panic!("a MEMW_W row at {address:#x}, {ts}"))
}

// ---- the honest bench ----

/// ★ MEMW_W's record: 8-aligned, a strict step of at most `2^32`, laid out
/// as its row, and its BITWISE lookups (what a collector counts) the ones its
/// row sends.
#[test]
fn memw_w_records_lay_out_as_their_rows() {
    use super::bitwise::{BitwiseHistogram, BitwiseOperation, BitwiseOperationType};
    let write =
        |address, ts, old_ts| MemwWordRow::new(MessageKind::Write, address, ts, old_ts, 0, 1);
    assert!(write(0x104, 9, 0).is_err(), "unaligned");
    assert!(write(0x100, 9, 9).is_err(), "no later than its token");
    assert!(write(0x100, (1 << 32) + 2, 1).is_err(), "a step past 2^32");
    assert!(write(0x100, (1 << 32) + 1, 1).is_ok(), "a step of 2^32");

    let (m, bench) = honest();
    let t = &bench.piece("MEMW_W").trace;
    let at = |r: usize, c: usize| t.get_main(r, c).canonical_u64();
    let mut from_rows = BitwiseHistogram::new();
    let mut from_trace = BitwiseHistogram::new();
    for (r, row) in m.memw_w.iter().enumerate() {
        assert_eq!(
            at(r, mw::ADDRESS_LO) | at(r, mw::ADDRESS_HI) << 32,
            row.address()
        );
        assert_eq!(at(r, mw::TIMESTAMP), row.timestamp());
        assert_eq!(
            row.old_timestamp(),
            row.timestamp() - 1 - at(r, mw::STEP_0) - (at(r, mw::STEP_1) << 16)
        );
        assert_eq!(at(r, mw::OLD_LO) | at(r, mw::OLD_HI) << 32, row.old());
        assert_eq!(at(r, mw::NEW_LO) | at(r, mw::NEW_HI) << 32, row.new_word());
        row.count_bitwise_into(&mut from_rows);
        for c in [mw::STEP_0, mw::STEP_1] {
            let half = at(r, c);
            from_trace.bump(BitwiseOperation::halfword(
                BitwiseOperationType::IsHalf,
                half as u8,
                (half >> 8) as u8,
            ));
        }
    }
    assert!(from_rows == from_trace);
}

/// ★ PAGE_W as PAGE's own tests have it, at word grain: the page grid, the
/// initial words little-endian from the page's bytes, the finals, the
/// interactions by page kind, the refusal of an unaligned base.
#[test]
fn page_w_lays_out_a_page_a_word_a_row() {
    assert_eq!(page_w::ROWS, 1 << 15);
    assert_eq!(page_w::NUM_VARS, 15);
    let data: Vec<u8> = (0..20u8).collect();
    let config = PageConfig::with_data(ELF_BASE, data);
    assert_eq!(page_w::init_word(&config, 0), 0x0706_0504_0302_0100);
    assert_eq!(page_w::init_word(&config, 2), 0x0000_0000_1312_1110);
    assert_eq!(page_w::init_word(&config, 3), 0);
    let mut finals = FinalWordMap::new();
    finals.insert(
        ELF_BASE + 8,
        FinalWordState {
            timestamp: 40,
            value: 0xAABB_CCDD_0011_2233,
        },
    );
    let t = page_w::generate_page_w_trace(&config, &finals).expect("aligned");
    assert_eq!(t.num_rows(), page_w::ROWS);
    let at = |r: usize, c: usize| t.get_main(r, c).canonical_u64();
    assert_eq!(
        (0..4).map(|k| at(0, pw::INIT[k])).collect::<Vec<_>>(),
        [0x0100, 0x0302, 0x0504, 0x0706]
    );
    // Untouched: its final word is its first, at timestamp 0.
    assert_eq!(
        (at(0, pw::FINI_LO), at(0, pw::FINI_HI)),
        (0x0302_0100, 0x0706_0504)
    );
    assert_eq!(at(0, pw::TIMESTAMP), 0);
    // Touched: the final state.
    assert_eq!(
        (at(1, pw::FINI_LO), at(1, pw::FINI_HI)),
        (0x0011_2233, 0xAABB_CCDD)
    );
    assert_eq!(at(1, pw::TIMESTAMP), 40);
    assert_eq!(at(page_w::ROWS - 1, pw::OFFSET), page_w::ROWS as u64 - 1);
    // A zero page: every word 0.
    let zero = page_w::generate_page_w_trace(&PageConfig::zero_init(0), &FinalWordMap::new())
        .expect("aligned");
    assert!(
        (0..page_w::ROWS).all(|r| (1..pw::NUM_COLUMNS).all(|c| *zero.get_main(r, c) == FE::zero()))
    );
    // Interactions: two, six on a private-input page; the high word constant.
    assert_eq!(
        page_w::bus_interactions(0, false).expect("aligned").len(),
        2
    );
    assert_eq!(page_w::bus_interactions(0, true).expect("aligned").len(), 6);
    let high = page_w::bus_interactions(0x0000_0007_0004_0000, false).expect("aligned");
    assert_eq!(high[0].values[1], BusValue::constant(7));
    assert_eq!(
        high[0].values[0],
        BusValue::linear(vec![LinearTerm::Constant(0x4_0000), term(8, pw::OFFSET)])
    );
    // An unaligned base: no table, no trace.
    assert!(page_w::bus_interactions(ELF_BASE + 8, false).is_err());
    assert!(
        page_w::generate_page_w_trace(&PageConfig::zero_init(8), &FinalWordMap::new()).is_err()
    );
    // Preprocessed prefixes by kind, and the private page's lookups by row.
    let private = PageConfig::with_private_input(INPUT_BASE, vec![1, 2, 3]);
    assert_eq!(page_w::num_preprocessed_cols(&private), 1);
    assert_eq!(page_w::preprocessed_columns_of(&private).len(), 1);
    assert_eq!(page_w::num_preprocessed_cols(&config), 5);
    assert_eq!(page_w::preprocessed_columns_of(&config).len(), 5);
    assert_eq!(page_w::bitwise_ops(&private).count(), 4 * page_w::ROWS);
    assert_eq!(page_w::bitwise_ops(&config).count(), 0);
}

/// ★ An ELF page's initial words are the verifier's: a word that differs from
/// the ELF's is refused by the preprocessed columns, and so is a moved
/// `OFFSET`; the page's root moves with one byte.
#[test]
fn an_elf_page_init_word_is_the_verifiers() {
    let (_, bench) = honest();
    let name = page_name(ELF_BASE);
    let mut forged = bench.clone();
    let v = forged.get(&name, 3, pw::INIT[0]) + FE::one();
    forged.set(&name, 3, pw::INIT[0], v);
    let v = verdict(&forged);
    assert_eq!(
        v.preprocessed,
        vec![(name.clone(), 3, pw::INIT[0])],
        "{v:?}"
    );
    let mut forged = bench.clone();
    forged.set_u64(&name, 5, pw::OFFSET, 6);
    let v = verdict(&forged);
    assert_eq!(v.preprocessed, vec![(name.clone(), 5, pw::OFFSET)], "{v:?}");

    let config = PageConfig::with_data(ELF_BASE, vec![1, 2, 3]);
    let other = PageConfig::with_data(ELF_BASE, vec![1, 2, 4]);
    assert_ne!(
        page_w::preprocessed_columns_of(&config),
        page_w::preprocessed_columns_of(&other)
    );
}

// ---- canonical words at PAGE_W's mint ----

/// ★ A private-input page's initial word is canonical, each of its four
/// 16-bit halves by its own `IS_HALF`: one half moved past 16 bits (`INIT_0`
/// or `INIT_2` by `2^32`, `INIT_1` or `INIT_3` by `2^16`) makes a 32-bit half of
/// `2^32 + x`, carried through a chip's read to the page's final word, and is
/// refused by that half's lookup alone. Control: that lookup removed, the chip
/// reads a word that is not one.
fn a_private_init_word_past_32_bits_is_refused_by_its_half_check() {
    let (m, bench) = honest();
    let name = page_name(INPUT_BASE);
    let word = 0x10 / 8;
    let row = memw_w_row(&m, INPUT_BASE + 0x10, 24);
    let reader = m.readers.iter().position(|r| r.ts == 24).expect("the read");
    let read = m.readers[reader].words[0];
    for k in 0..4 {
        let mut forged = bench.clone();
        // The half `k` past 16 bits: its 32-bit half `2^32` more.
        let (delta, upper) = match k {
            0 | 2 => (FE::from(1u64 << 32), k == 2),
            _ => (FE::from(1u64 << 16), k == 3),
        };
        let h = forged.get(&name, word, pw::INIT[k]) + delta;
        forged.set(&name, word, pw::INIT[k], h);
        let (fini, old, new) = if upper {
            (pw::FINI_HI, mw::OLD_HI, mw::NEW_HI)
        } else {
            (pw::FINI_LO, mw::OLD_LO, mw::NEW_LO)
        };
        let half = forged.get("MEMW_W", row, old) + FE::from(1u64 << 32);
        forged.set(&name, word, fini, half);
        forged.set("MEMW_W", row, old, half);
        forged.set("MEMW_W", row, new, half);
        let (lo, hi) = (read & 0xFFFF_FFFF, read >> 32);
        let (lo, hi) = if upper {
            (lo, hi + (1 << 32))
        } else {
            (lo + (1 << 32), hi)
        };
        set_chip_word(&mut forged, "READER", reader, 0, lo, hi);
        let v = verdict(&forged);
        assert_eq!(
            v.unanswered,
            vec![(u64::from(BusId::IsHalfword), vec![h.canonical_u64()])],
            "INIT_{k}: {v:?}"
        );
        assert!(v.left.is_empty() && v.broken.is_empty() && v.preprocessed.is_empty());

        let mut control = page_w::bus_interactions(INPUT_BASE, true).expect("aligned");
        control.remove(2 + k);
        let v = verdict(&forged.with_interactions(&name, control));
        assert!(v.accepted(), "INIT_{k} control: {v:?}");
    }
}

// ---- one access a word a timestamp ----

/// MEMW_W's interactions with the consumed token's timestamp missing its
/// `−1`: a row may consume the token it produces.
fn memw_w_without_the_minus_one() -> Vec<BusInteraction> {
    let mut out = memw_w::bus_interactions();
    out[2].values[2] = BusValue::linear(vec![
        term(1, mw::TIMESTAMP),
        term(-1, mw::STEP_0),
        term(-(1 << 16), mw::STEP_1),
    ]);
    out
}

/// MEMW_W's rows in use.
fn rows_used(bench: &Bench) -> usize {
    let t = &bench.piece("MEMW_W").trace;
    (0..t.num_rows())
        .filter(|&r| {
            *t.get_main(r, mw::MU_WRITE) != FE::zero()
                || *t.get_main(r, mw::MU_ACCESS) != FE::zero()
        })
        .count()
}

/// `bench` under [`memw_w_without_the_minus_one`], every MEMW_W row's
/// `STEP_0` one higher so each consumes the token it consumed before.
fn without_the_minus_one(bench: Bench) -> Bench {
    let mut b = bench.with_interactions("MEMW_W", memw_w_without_the_minus_one());
    for r in 0..rows_used(&b) {
        let s = b.get("MEMW_W", r, mw::STEP_0) + FE::one();
        b.set("MEMW_W", r, mw::STEP_0, s);
    }
    b
}

/// ★ A word written twice at one timestamp: the second MEMW_W row must
/// consume the first's token at a step of 0, and `step − 1 = −1` is no pair of
/// halves. Control: the `−1` removed, the second write balances.
fn a_word_written_twice_at_one_timestamp_is_refused_by_the_step() {
    // Honest: a second call writes 0x100 at 9. The forger moves it to 8.
    let m = honest_model(|m| m.write(0x100, 9, [5, 6]));
    let mut forged = m.bench();
    let writer = m
        .writers
        .iter()
        .position(|r| r.ts == 9)
        .expect("the write at 9");
    forged.set_u64("WRITER", writer, chip::TS, 8);
    // The clock's truth moves with it: the test posits two calls at 8, as one
    // call that touches a word twice at its timestamp would.
    let call = m.calls.iter().position(|&t| t == 9).expect("the call at 9");
    forged.piece_mut("CLOCK").preprocessed[clock::TS][call] = FE::from(8u64);
    forged.set_u64("CLOCK", call, clock::TS, 8);
    // x12 at 8 answers both calls.
    let reg_9 = m.regs.iter().position(|r| r.ts == 9).expect("x12 at 9");
    let reg_8 = m.regs.iter().position(|r| r.ts == 8).expect("x12 at 8");
    forged.set_u64("REGS", reg_9, regs::MU, 0);
    forged.set_u64("REGS", reg_8, regs::MU, 2);
    for address in [0x100u64, 0x108] {
        // `8 − 1 − step = 8` needs `step = −1`.
        let r = memw_w_row(&m, address, 9);
        forged.set_u64("MEMW_W", r, mw::TIMESTAMP, 8);
        forged.set("MEMW_W", r, mw::STEP_0, FE::zero() - FE::one());
        // The read at 12 now steps from 8.
        let r = memw_w_row(&m, address, 12);
        let s = forged.get("MEMW_W", r, mw::STEP_0) + FE::one();
        forged.set("MEMW_W", r, mw::STEP_0, s);
    }
    let v = verdict(&forged);
    assert_eq!(
        v.unanswered,
        vec![(u64::from(BusId::IsHalfword), vec![P - 1])],
        "{v:?}"
    );
    assert!(v.left.is_empty() && v.broken.is_empty(), "{v:?}");

    let v = verdict(&without_the_minus_one(forged));
    assert!(v.accepted(), "control: {v:?}");
}

// ---- tokens exist only at aligned words ----

/// The honest bench plus a chip call writing two words at `ptr` (x12's true
/// value) at `write_ts` and, if `read_ts`, one reading them back: MEMW_W rows
/// laid out by hand, the write's consuming words minted at timestamp 0 with
/// value 0. What a forger lays out for an unaligned pointer.
fn with_unaligned_calls(ptr: u64, write_ts: u64, words: [u64; 2], read_ts: Option<u64>) -> Bench {
    let mut m = honest_model(|_| {});
    let mut calls = vec![(write_ts, MessageKind::Write)];
    calls.extend(read_ts.map(|ts| (ts, MessageKind::Access)));
    let first = m.memw_w.len();
    for &(ts, kind) in &calls {
        m.regs.push(RegRow {
            reg: CHIP_REG,
            value: ptr,
            ts,
        });
        let row = ChipRow { ptr, ts, words };
        match kind {
            MessageKind::Write => m.writers.push(row),
            MessageKind::Access => m.readers.push(row),
        }
        m.calls.push(ts);
        for (i, &w) in words.iter().enumerate() {
            // `MemwWordRow::new` refuses an unaligned address: lay out its
            // aligned twin, then move the address.
            let (old_ts, old) = match kind {
                MessageKind::Write => (0, 0),
                MessageKind::Access => (write_ts, w),
            };
            let row = MemwWordRow::new(kind, ptr - ptr % 8 + 8 * i as u64, ts, old_ts, old, w)
                .expect("an aligned twin");
            m.memw_w.push(row);
        }
    }
    let mut bench = m.bench();
    for r in first..m.memw_w.len() {
        let (lo, _) = halves(ptr + 8 * ((r - first) % 2) as u64);
        bench.set_u64("MEMW_W", r, mw::ADDRESS_LO, u64::from(lo));
    }
    bench
}

/// ★ A chip writing at `8k + 4` (the pointer in x12 really is unaligned):
/// MEMW_W's rows consume tokens no PAGE_W row minted, and the word bus alone
/// is left unbalanced. Controls: (a) PAGE_W's `OFFSET` not the verifier's,
/// set to `k + 1/2`, mints the tokens at `8k + 4`; (b) the step without its
/// `−1`, each row consumes its own token.
fn an_unaligned_chip_write_consumes_tokens_nothing_minted() {
    let k = 0x200u64;
    let ptr = 8 * k + 4;
    let words = [0xAB, 0xCD];
    let bench = with_unaligned_calls(ptr, 40, words, None);
    let v = verdict(&bench);
    assert!(v.refused_only_on(BusId::MemWord), "{v:?}");
    assert!(
        v.left_on(BusId::MemWord)
            .iter()
            .all(|(tuple, _)| tuple.first().is_some_and(|lo| lo % 8 == 4)),
        "{v:?}"
    );

    // (a) Rows k and k + 1 of page 0 at `OFFSET + 1/2`: they mint at 8k + 4
    // and 8k + 12 and take the writes' finals.
    let mut a = bench.clone();
    let name = page_name(0);
    let half = FE::from(2u64).inv().expect("2 is invertible");
    for (i, row) in [k, k + 1].into_iter().enumerate() {
        let row = row as usize;
        a.set(&name, row, pw::OFFSET, FE::from(row as u64) + half);
        a.set_u64(&name, row, pw::TIMESTAMP, 40);
        a.set_u64(&name, row, pw::FINI_LO, words[i]);
    }
    let v = verdict(&a);
    assert_eq!(v.preprocessed.len(), 2, "only OFFSET refuses it: {v:?}");
    let t = &a.piece(&name).trace;
    let column = (0..t.num_rows())
        .map(|r| *t.get_main(r, pw::OFFSET))
        .collect();
    a.piece_mut(&name).preprocessed[pw::OFFSET] = column;
    let v = verdict(&a);
    assert!(v.accepted(), "control (a): {v:?}");

    // (b) No `−1`: the two forged rows consume what they produce.
    let mut b = without_the_minus_one(bench);
    let n = rows_used(&b);
    for r in [n - 2, n - 1] {
        b.set("MEMW_W", r, mw::STEP_0, FE::zero());
        b.set("MEMW_W", r, mw::STEP_1, FE::zero());
        let new_lo = b.get("MEMW_W", r, mw::NEW_LO);
        b.set("MEMW_W", r, mw::OLD_LO, new_lo);
    }
    let v = verdict(&b);
    assert!(v.accepted(), "control (b): {v:?}");
}

// ---- a word's bytes, all eight checked ----

/// ★ The byte gadget ([`checked_word`]): eight bytes summed into a word's
/// halves, four pair checks on the same columns. For each pair, a forger
/// keeping the word moves its first byte to `256 + x` and its second down one
/// (a lie about the second byte); that pair's check refuses it, and nothing
/// else. Control: that pair removed.
fn a_byte_past_255_is_refused_by_its_pair() {
    const BYTES: [usize; 8] = [0, 1, 2, 3, 4, 5, 6, 7];
    const MU: usize = 8;
    let word: u64 = 0x8070_6050_4030_2010;
    let bytes = word.to_le_bytes();
    let (halves_of, checks) = checked_word(&BYTES, Multiplicity::Column(MU));
    assert_eq!(checks.len(), 4, "every byte in a pair");
    for j in 0..4usize {
        // A table exposing the word's bytes and naming byte `2j + 1`, and one
        // taking the word and that byte: on a bus of the test's own.
        let bus = 1000u64;
        let mut split = checks.clone();
        split.push(BusInteraction::sender(
            bus,
            Multiplicity::Column(MU),
            vec![
                halves_of[0].clone(),
                halves_of[1].clone(),
                column(BYTES[2 * j + 1]),
            ],
        ));
        let take = BusInteraction::receiver(
            bus,
            Multiplicity::One,
            vec![
                BusValue::constant(word & 0xFFFF_FFFF),
                BusValue::constant(word >> 32),
                column(0),
            ],
        );
        let mut split_row: Vec<FE> = bytes.iter().map(|&b| FE::from(u64::from(b))).collect();
        split_row.push(FE::one());
        let honest = Bench {
            pieces: vec![
                Piece {
                    name: "SPLIT".into(),
                    interactions: split.clone(),
                    trace: TraceTable::new_main(split_row, 9, 1),
                    preprocessed: Vec::new(),
                    constraints: None,
                },
                Piece {
                    name: "TAKE".into(),
                    interactions: vec![take],
                    trace: TraceTable::new_main(vec![FE::from(u64::from(bytes[2 * j + 1]))], 1, 1),
                    preprocessed: Vec::new(),
                    constraints: None,
                },
            ],
        };
        assert!(verdict(&honest).accepted(), "pair {j}");

        // Byte 2j + 256 and byte 2j + 1 − 1: the word is unchanged, the second
        // byte is a lie.
        let (first, second) = (u64::from(bytes[2 * j]), u64::from(bytes[2 * j + 1]));
        let mut forged = honest.clone();
        forged.set_u64("SPLIT", 0, BYTES[2 * j], first + 256);
        forged.set_u64("SPLIT", 0, BYTES[2 * j + 1], second - 1);
        forged.set_u64("TAKE", 0, 0, second - 1);
        let v = verdict(&forged);
        assert_eq!(
            v.unanswered,
            vec![(u64::from(BusId::AreBytes), vec![first + 256, second - 1])],
            "pair {j}: {v:?}"
        );
        assert!(v.left.is_empty(), "pair {j}: {v:?}");
        let mut control = split;
        control.remove(j);
        let v = verdict(&forged.with_interactions("SPLIT", control));
        assert!(v.accepted(), "pair {j} control: {v:?}");
    }
}

// ---- PAGE_W's final words ----

/// ★ A PAGE_W final word, or final timestamp, that is not the last access's
/// is refused on the word bus alone.
fn a_final_word_or_timestamp_not_the_last_tokens_is_refused() {
    let (_, bench) = honest();
    let name = page_name(0);
    let row = 0x100 / 8;
    for column in [pw::FINI_LO, pw::FINI_HI, pw::TIMESTAMP] {
        let mut forged = bench.clone();
        let v = forged.get(&name, row, column) + FE::one();
        forged.set(&name, row, column, v);
        let v = verdict(&forged);
        assert!(v.refused_only_on(BusId::MemWord), "column {column}: {v:?}");
    }
    // An untouched word's final not its first.
    let mut forged = bench.clone();
    forged.set_u64(&name, 7, pw::FINI_LO, 1);
    assert!(verdict(&forged).refused_only_on(BusId::MemWord));
}

// ---- the address, the bus, the message, the pair ----

/// A field element as the signed constant a [`LinearTerm::Constant`] holds.
fn field_i64(v: FE) -> i64 {
    let v = v.canonical_u64();
    if v > P / 2 {
        -((P - v) as i64)
    } else {
        v as i64
    }
}

/// Word-bus keys packed into one element, `lo + 2^32·hi`: the layout the word
/// format forbids, as a control mutant.
fn packed(interactions: Vec<BusInteraction>) -> Vec<BusInteraction> {
    interactions
        .into_iter()
        .map(|mut bi| {
            if bi.bus_id == u64::from(BusId::MemWord) {
                let hi = bi.values.remove(1);
                let mut terms = match bi.values.remove(0) {
                    BusValue::Linear(t) => t,
                    BusValue::Packed { start_column, .. } => vec![term(1, start_column)],
                };
                match hi {
                    BusValue::Linear(t) => terms.extend(t.into_iter().map(|t| match t {
                        LinearTerm::Constant(c) => LinearTerm::Constant(field_i64(
                            FE::from(c as u64) * FE::from(1u64 << 32),
                        )),
                        other => panic!("an unexpected high word {other:?}"),
                    })),
                    BusValue::Packed { start_column, .. } => {
                        terms.push(term(1 << 32, start_column));
                    }
                }
                bi.values.insert(0, BusValue::Linear(terms));
            }
            bi
        })
        .collect()
}

/// ★ The address is two elements. Packed into one,
/// `lo + 2^32·hi`, the stack's word at low word `8m` (high word `0xFFFFFFFF`)
/// is the same element as a low pointer `8m − 1`, and a chip reading at that
/// low pointer reads the stack. Two elements refuse it.
#[test]
fn a_packed_address_lets_a_low_pointer_read_the_stack() {
    let (m, bench) = honest();
    let stack_word = STACK_BASE + 0x3_FF00;
    let (stack_lo, _) = halves(stack_word);
    // The forged read: x12 = stack_lo − 1, high word 0, reading the two stack
    // words as if they were at that low pointer.
    let low = u64::from(stack_lo) - 1;
    let reader = m.readers.iter().position(|r| r.ts == 32).expect("the read");
    let mut forged = bench.clone();
    let r = m.regs.iter().position(|r| r.ts == 32).expect("x12 at 32");
    // The register file's truth for this read moves with it: the guest really
    // passed the low pointer.
    forged.piece_mut("REGS").preprocessed[regs::VALUE_LO][r] = FE::from(low);
    forged.piece_mut("REGS").preprocessed[regs::VALUE_HI][r] = FE::zero();
    forged.set_u64("REGS", r, regs::VALUE_LO, low);
    forged.set_u64("REGS", r, regs::VALUE_HI, 0);
    forged.set_u64("READER", reader, chip::PTR_LO, low);
    forged.set_u64("READER", reader, chip::PTR_HI, 0);
    for i in 0..2u64 {
        let row = memw_w_row(&m, stack_word + 8 * i, 32);
        forged.set_u64("MEMW_W", row, mw::ADDRESS_LO, low + 8 * i);
        forged.set_u64("MEMW_W", row, mw::ADDRESS_HI, 0);
    }
    let v = verdict(&forged);
    assert!(v.refused_only_on(BusId::MemWord), "{v:?}");

    // Control: every key packed. The stack page's keys and the low keys meet.
    let mut control = forged.clone();
    for piece in &mut control.pieces {
        if piece.name.starts_with(page_w::NAME_PREFIX) || piece.name == "MEMW_W" {
            piece.interactions = packed(std::mem::take(&mut piece.interactions));
        }
    }
    let v = verdict(&control);
    assert!(v.accepted(), "control: {v:?}");
}

/// The register-read mutant's extra columns: `is_register`, the width flags, and the
/// multiplicity of a row that takes a `Memw` message.
const RR_IS_REGISTER: usize = mw::NUM_COLUMNS;
const RR_W2: usize = mw::NUM_COLUMNS + 1;
const RR_MU: usize = mw::NUM_COLUMNS + 4;

/// MEMW_W also receiving `Memw` messages in the register read's shape, with
/// `is_register` and the width flags its own columns (a control mutant): its
/// word check fires on either kind of message.
fn memw_w_receiving_memw() -> Vec<BusInteraction> {
    let mu = Multiplicity::Sum3(mw::MU_WRITE, mw::MU_ACCESS, RR_MU);
    let mut out = memw_w::bus_interactions();
    for bi in &mut out[..4] {
        bi.multiplicity = mu.clone();
    }
    let mut tuple = Vec::with_capacity(24);
    tuple.extend([column(mw::OLD_LO), column(mw::OLD_HI)]);
    tuple.extend(std::iter::repeat_n(BusValue::constant(0), 6));
    tuple.extend([
        column(RR_IS_REGISTER),
        column(mw::ADDRESS_LO),
        column(mw::ADDRESS_HI),
        column(mw::NEW_LO),
        column(mw::NEW_HI),
    ]);
    tuple.extend(std::iter::repeat_n(BusValue::constant(0), 6));
    tuple.extend([
        column(mw::TIMESTAMP),
        BusValue::constant(0),
        column(RR_W2),
        column(RR_W2 + 1),
        column(RR_W2 + 2),
    ]);
    out.push(BusInteraction::receiver(
        BusId::Memw,
        Multiplicity::Column(RR_MU),
        tuple,
    ));
    out
}

/// ★ A register read never reaches MEMW_W. RAM word 24
/// (`2·12`) holds 0x300, and a chip claims x12 = 0x300 at 8 when x12 is 0x100:
/// its writes land at 0x300. Refused on `Memw` alone, where only the register
/// file answers a register read. Control: MEMW_W receiving `Memw` with
/// `is_register` a column answers it from RAM word 24, and the forgery
/// balances.
fn a_register_read_is_never_answered_from_ram() {
    // The memory as the forgery has it: word 24 written with 0x300 at 2, the
    // call at 8 writing at 0x300, and the reads at 12 reading 0x300.
    let mut m = Model::new(pages());
    m.write(24, 2, [0x300, 0]);
    m.write(0x300, 8, [0x77, 0x88]);
    m.read(0x300, 12);
    let mut forged = m.bench();
    // The register file's truth: x12 = 0x100 at 8. The forger leaves that read
    // unanswered.
    let r = m.regs.iter().position(|r| r.ts == 8).expect("x12 at 8");
    forged.piece_mut("REGS").preprocessed[regs::VALUE_LO][r] = FE::from(0x100u64);
    forged.set_u64("REGS", r, regs::VALUE_LO, 0x100);
    forged.set_u64("REGS", r, regs::MU, 0);
    let base = forged.clone();
    // The attempt: a MEMW_W row reads RAM word 24 at 8. Its receive is on the
    // word-message bus, so the chip's register read stays open on `Memw`,
    // and the row's own message is sent by no one; the word bus balances.
    let row = rows_used(&forged);
    for (c, value) in [
        (mw::ADDRESS_LO, 24),
        (mw::TIMESTAMP, 8),
        (mw::OLD_LO, 0x300),
        (mw::NEW_LO, 0x300),
        (mw::STEP_0, 8 - 2 - 1),
        (mw::MU_ACCESS, 1),
    ] {
        forged.set_u64("MEMW_W", row, c, value);
    }
    forged.set_u64(&page_name(0), 24 / 8, pw::TIMESTAMP, 8);
    let v = verdict(&forged);
    assert_eq!(
        v.left.keys().copied().collect::<Vec<_>>(),
        vec![u64::from(BusId::Memw), u64::from(BusId::MemWordMsg)],
        "{v:?}"
    );
    assert!(
        v.left_on(BusId::MemWord).is_empty()
            && v.unanswered.is_empty()
            && v.broken.is_empty()
            && v.preprocessed.is_empty(),
        "{v:?}"
    );

    // Control: MEMW_W receiving `Memw`, one more row reads RAM word 24 at 8
    // for the chip's register read; word 24's last token moves from 2 to 8.
    let mut control = base.with_interactions("MEMW_W", memw_w_receiving_memw());
    let wide = widen(&control.piece("MEMW_W").trace, 5);
    control.piece_mut("MEMW_W").trace = wide;
    let row = rows_used(&control);
    for (c, value) in [
        (mw::ADDRESS_LO, 24),
        (mw::TIMESTAMP, 8),
        (mw::OLD_LO, 0x300),
        (mw::NEW_LO, 0x300),
        (mw::STEP_0, 8 - 2 - 1),
        (RR_IS_REGISTER, 1),
        (RR_W2, 1),
        (RR_MU, 1),
    ] {
        control.set_u64("MEMW_W", row, c, value);
    }
    control.set_u64(&page_name(0), 24 / 8, pw::TIMESTAMP, 8);
    let v = verdict(&control);
    assert!(v.accepted(), "control: {v:?}");
}

/// MEMW_W producing at `MU_WRITE` and consuming at `MU_ACCESS`: a pair whose
/// multiplicities differ, as a control mutant.
fn memw_w_unequal_pair() -> Vec<BusInteraction> {
    let mut out = memw_w::bus_interactions();
    out[2].multiplicity = Multiplicity::Column(mw::MU_ACCESS);
    out[3].multiplicity = Multiplicity::Column(mw::MU_WRITE);
    out
}

/// ★ A token pair with unequal multiplicities mints: under
/// the mutant a chip writes two words at an unaligned pointer and reads them
/// back, the write rows producing and the read rows consuming, with no page
/// behind them, and it balances; the real MEMW_W refuses it. The census
/// refuses the mutant table.
fn an_unequal_token_pair_mints_and_the_census_refuses_it() {
    let bench = with_unaligned_calls(8 * 0x200 + 4, 40, [0xAB, 0xCD], Some(44));
    let v = verdict(&bench);
    assert!(v.refused_only_on(BusId::MemWord), "{v:?}");
    let mutant = bench.with_interactions("MEMW_W", memw_w_unequal_pair());
    // The honest rows break under the mutant (a write consumes nothing): read
    // only the unaligned words' tokens.
    let v = verdict(&mutant);
    assert!(
        v.left_on(BusId::MemWord)
            .iter()
            .all(|(tuple, _)| tuple.first().is_none_or(|lo| lo % 8 == 0)),
        "the unaligned words balance under the mutant: {v:?}"
    );
    assert!(census_table("MEMW_W", &memw_w_unequal_pair(), 0).is_err());
    assert!(census_table("MEMW_W", &memw_w::bus_interactions(), 0).is_ok());
}

/// A −1/+1 pair of MEMW_W rows taking one write message: the −1 row produces a
/// forged token where the +1 row consumes the real one, so a later read sees
/// the forged word. MEMW_W's bit constraint refuses it.
fn a_minus_one_twin_is_refused_by_the_bit_constraint() {
    let (m, bench) = honest();
    // The read at 12 of 0x100 consumes (0x100, 8, real); forge it to read 0x55.
    let read = memw_w_row(&m, 0x100, 12);
    let real = m.memw_w[read].old();
    let mut forged = bench.clone();
    forged.set_u64("MEMW_W", read, mw::OLD_LO, 0x55);
    forged.set_u64("MEMW_W", read, mw::OLD_HI, 0);
    forged.set_u64("MEMW_W", read, mw::NEW_LO, 0x55);
    forged.set_u64("MEMW_W", read, mw::NEW_HI, 0);
    let reader = m.readers.iter().position(|r| r.ts == 12).expect("the read");
    set_chip_word(&mut forged, "READER", reader, 0, 0x55, 0);
    let page = page_name(0);
    forged.set_u64(&page, 0x100 / 8, pw::FINI_LO, 0x55);
    forged.set_u64(&page, 0x100 / 8, pw::FINI_HI, 0);
    // Twins: one write message (0x100, 30, 0) received at +1 and at −1; the +1
    // row consumes (0x100, 8, real), the −1 row "consumes" (produces)
    // (0x100, 8, 0x55).
    let n = rows_used(&forged);
    let (real_lo, real_hi) = halves(real);
    for (k, (mu, old_lo, old_hi)) in [
        (FE::one(), u64::from(real_lo), u64::from(real_hi)),
        (FE::zero() - FE::one(), 0x55, 0),
    ]
    .into_iter()
    .enumerate()
    {
        let r = n + k;
        forged.set_u64("MEMW_W", r, mw::ADDRESS_LO, 0x100);
        forged.set_u64("MEMW_W", r, mw::TIMESTAMP, 30);
        forged.set_u64("MEMW_W", r, mw::OLD_LO, old_lo);
        forged.set_u64("MEMW_W", r, mw::OLD_HI, old_hi);
        forged.set_u64("MEMW_W", r, mw::STEP_0, 30 - 8 - 1);
        forged.set("MEMW_W", r, mw::MU_WRITE, mu);
    }
    let v = verdict(&forged);
    assert!(v.left.is_empty() && v.unanswered.is_empty(), "{v:?}");
    // The −1 row breaks `MU_WRITE`'s bit and the messages' sum bit, and
    // nothing else is refused.
    assert_eq!(
        v.broken,
        vec![
            ("MEMW_W".to_string(), n + 1, 0),
            ("MEMW_W".to_string(), n + 1, 2)
        ],
        "{v:?}"
    );
    let mut control = forged;
    control.piece_mut("MEMW_W").constraints = None;
    assert!(verdict(&control).accepted());
}

/// ★ MEMW_W's constraints: a row takes at most one message, each multiplicity
/// a bit.
#[test]
fn memw_w_constraints_hold_its_multiplicities_to_bits() {
    let mut row = vec![FE::zero(); mw::NUM_COLUMNS];
    assert!(memw_w_constraints(&row).iter().all(|v| *v == FE::zero()));
    row[mw::MU_WRITE] = FE::one();
    assert!(memw_w_constraints(&row).iter().all(|v| *v == FE::zero()));
    row[mw::MU_ACCESS] = FE::one();
    assert_ne!(memw_w_constraints(&row)[2], FE::zero());
    for bad in [FE::from(2u64), FE::zero() - FE::one()] {
        for c in [mw::MU_WRITE, mw::MU_ACCESS] {
            let mut row = vec![FE::zero(); mw::NUM_COLUMNS];
            row[c] = bad;
            assert!(memw_w_constraints(&row).iter().any(|v| *v != FE::zero()));
        }
    }
}

/// MEMW_W's two message receives without their kind constants, as a control
/// mutant: the fingerprint has no length term.
fn memw_w_untagged() -> Vec<BusInteraction> {
    let mut out = memw_w::bus_interactions();
    out[4].values.remove(0);
    out[5].values.remove(0);
    out
}

/// ★ The message's kind constant is load-bearing: a chip's write of `n` taken
/// as an access with old `n` and new `(0, 0)` leaves memory at 0 after the
/// write. Refused on the message bus; control: the kind constants removed
/// from both the chip's and MEMW_W's tuples, it balances.
#[test]
fn the_message_kind_keeps_a_write_from_reading_as_an_access() {
    let mut m = Model::new(pages());
    // Word ELF_BASE holds n already; the chip writes n again at 6 and a read
    // at 9 sees the result.
    let n = m.current(ELF_BASE).value;
    let n2 = m.current(ELF_BASE + 8).value;
    m.write(ELF_BASE, 6, [n, n2]);
    m.read(ELF_BASE, 9);
    let mut bench = m.bench();
    let w = memw_w_row(&m, ELF_BASE, 6);
    bench.set_u64("MEMW_W", w, mw::MU_WRITE, 0);
    bench.set_u64("MEMW_W", w, mw::MU_ACCESS, 1);
    bench.set_u64("MEMW_W", w, mw::NEW_LO, 0);
    bench.set_u64("MEMW_W", w, mw::NEW_HI, 0);
    let r = memw_w_row(&m, ELF_BASE, 9);
    for c in [mw::OLD_LO, mw::OLD_HI, mw::NEW_LO, mw::NEW_HI] {
        bench.set_u64("MEMW_W", r, c, 0);
    }
    let reader = m.readers.iter().position(|r| r.ts == 9).expect("the read");
    set_chip_word(&mut bench, "READER", reader, 0, 0, 0);
    let page = page_name(ELF_BASE);
    bench.set_u64(&page, 0, pw::FINI_LO, 0);
    bench.set_u64(&page, 0, pw::FINI_HI, 0);
    let v = verdict(&bench);
    assert!(v.refused_only_on(BusId::MemWordMsg), "{v:?}");

    let mut control = bench.with_interactions("MEMW_W", memw_w_untagged());
    for name in ["WRITER", "READER"] {
        for bi in &mut control.piece_mut(name).interactions {
            if bi.bus_id == u64::from(BusId::MemWordMsg) {
                bi.values.remove(0);
            }
        }
    }
    let v = verdict(&control);
    assert!(v.accepted(), "control: {v:?}");
}

/// ★ A chip's word messages carry its call's timestamp. The honest bench's
/// read of `0x100` at 12 claims `(0, 0)`, the words before the write at 8,
/// by sending its messages at 5: MEMW_W's rows then read the page's first
/// tokens and the write steps from 5. Refused on the `Ecall` and `Memw` buses
/// alone (the call and its register read are at 12, the chip's row at 5).
/// Control: the messages' timestamp a column of their own, the call left at
/// 12, and the stale read balances; the census refuses that chip.
fn a_chip_message_at_a_time_not_its_calls_is_refused() {
    let (m, honest_bench) = honest();
    let reader = m.readers.iter().position(|r| r.ts == 12).expect("the read");
    let mut forged = honest_bench.clone();
    for i in 0..2u64 {
        let address = 0x100 + 8 * i;
        let read = memw_w_row(&m, address, 12);
        let write = memw_w_row(&m, address, 8);
        forged.set_u64("MEMW_W", read, mw::TIMESTAMP, 5);
        for c in [mw::OLD_LO, mw::OLD_HI, mw::NEW_LO, mw::NEW_HI] {
            forged.set_u64("MEMW_W", read, c, 0);
        }
        forged.set_u64("MEMW_W", read, mw::STEP_0, 5 - 1);
        forged.set_u64("MEMW_W", write, mw::STEP_0, 8 - 5 - 1);
        forged.set_u64(&page_name(0), (address / 8) as usize, pw::TIMESTAMP, 8);
        set_chip_word(&mut forged, "READER", reader, i as usize, 0, 0);
    }
    let mut real = forged.clone();
    real.set_u64("READER", reader, chip::TS, 5);
    let v = verdict(&real);
    assert!(
        !v.left_on(BusId::Ecall).is_empty()
            && v.left
                .keys()
                .all(|&b| b == u64::from(BusId::Ecall) || b == u64::from(BusId::Memw))
            && v.unanswered.is_empty()
            && v.broken.is_empty()
            && v.preprocessed.is_empty(),
        "{v:?}"
    );

    // Control: the messages at a column of their own (5 on the forged row,
    // the call's timestamp on every other).
    let mut control =
        forged.with_interactions("READER", chip_with_free_message_ts(MessageKind::Access));
    control.piece_mut("READER").trace = widen(&control.piece("READER").trace, 1);
    for r in 0..m.readers.len() {
        let ts = control.get("READER", r, chip::TS);
        control.set("READER", r, chip::NUM_COLUMNS, ts);
    }
    control.set_u64("READER", reader, chip::NUM_COLUMNS, 5);
    let v = verdict(&control);
    assert!(v.accepted(), "control: {v:?}");
    assert!(census_table("READER", &chip_with_free_message_ts(MessageKind::Access), 0).is_err());
}

/// ★ A converter row: MEMW_W at `(MU_WRITE, MU_ACCESS) = (−1, 1)` moves no
/// token (its pair's multiplicity is 0), takes a chip's access message "read
/// `0x55`", and its write receive at −1 sends "write `0x55`", which a second
/// row takes, consuming the real word and producing `0x55`. The chip has read
/// a word memory never held. Refused by constraint 0 (`MU_WRITE` a bit) on the
/// converter row and nothing else. Control: constraint 0 reading zero.
fn a_message_converter_row_is_refused_by_its_write_bit() {
    let (m, bench) = honest();
    let read = memw_w_row(&m, 0x100, 12);
    let real = m.memw_w[read].old();
    let mut forged = bench.clone();
    for c in 0..mw::NUM_COLUMNS {
        forged.set_u64("MEMW_W", read, c, 0);
    }
    let reader = m.readers.iter().position(|r| r.ts == 12).expect("the read");
    set_chip_word(&mut forged, "READER", reader, 0, 0x55, 0);
    let n = rows_used(&bench);
    let converter = n;
    let writer = n + 1;
    for (c, value) in [
        (mw::ADDRESS_LO, 0x100),
        (mw::TIMESTAMP, 12),
        (mw::OLD_LO, 0x55),
        (mw::NEW_LO, 0x55),
        (mw::MU_ACCESS, 1),
    ] {
        forged.set_u64("MEMW_W", converter, c, value);
    }
    forged.set("MEMW_W", converter, mw::MU_WRITE, FE::zero() - FE::one());
    let (real_lo, real_hi) = halves(real);
    for (c, value) in [
        (mw::ADDRESS_LO, 0x100),
        (mw::TIMESTAMP, 12),
        (mw::OLD_LO, u64::from(real_lo)),
        (mw::OLD_HI, u64::from(real_hi)),
        (mw::NEW_LO, 0x55),
        (mw::STEP_0, 12 - 8 - 1),
        (mw::MU_WRITE, 1),
    ] {
        forged.set_u64("MEMW_W", writer, c, value);
    }
    let page = page_name(0);
    forged.set_u64(&page, 0x100 / 8, pw::FINI_LO, 0x55);
    forged.set_u64(&page, 0x100 / 8, pw::FINI_HI, 0);
    let v = verdict(&forged);
    assert!(v.left.is_empty() && v.unanswered.is_empty(), "{v:?}");
    assert_eq!(
        v.broken,
        vec![("MEMW_W".to_string(), converter, 0)],
        "{v:?}"
    );
    let mut control = forged;
    control.piece_mut("MEMW_W").constraints = Some(memw_w_constraints_without_bit0);
    let v = verdict(&control);
    assert!(v.accepted(), "control: {v:?}");
}

// ---- the census ----

/// A value as a linear form: column → coefficient (`None`, the constant).
/// `Err` on a packing the word buses never use.
fn form(v: &BusValue) -> Result<BTreeMap<Option<usize>, i128>, String> {
    let mut out = BTreeMap::new();
    match v {
        BusValue::Packed {
            start_column,
            packing: Packing::Direct,
        } => {
            out.insert(Some(*start_column), 1);
        }
        BusValue::Packed { packing, .. } => return Err(format!("a packed value {packing:?}")),
        BusValue::Linear(terms) => {
            for t in terms {
                let (k, c) = match *t {
                    LinearTerm::Column {
                        coefficient,
                        column,
                    } => (Some(column), i128::from(coefficient)),
                    LinearTerm::ColumnUnsigned {
                        coefficient,
                        column,
                    } => (Some(column), i128::from(coefficient)),
                    LinearTerm::Constant(c) => (None, i128::from(c)),
                };
                *out.entry(k).or_insert(0) += c;
            }
        }
    }
    out.retain(|_, c| *c != 0);
    Ok(out)
}

fn multiplicity_form(m: &Multiplicity) -> BTreeMap<Option<usize>, i128> {
    let mut out = BTreeMap::new();
    let mut add = |k: Option<usize>, c: i128| *out.entry(k).or_insert(0) += c;
    match m {
        Multiplicity::One => add(None, 1),
        Multiplicity::Column(c) => add(Some(*c), 1),
        Multiplicity::Sum(a, b) => {
            add(Some(*a), 1);
            add(Some(*b), 1);
        }
        Multiplicity::Negated(c) => {
            add(None, 1);
            add(Some(*c), -1);
        }
        Multiplicity::Diff(a, b) => {
            add(Some(*a), 1);
            add(Some(*b), -1);
        }
        Multiplicity::Sum3(a, b, c) => {
            add(Some(*a), 1);
            add(Some(*b), 1);
            add(Some(*c), 1);
        }
        Multiplicity::Linear(ts) => {
            for t in ts {
                match *t {
                    LinearTerm::Column {
                        coefficient,
                        column,
                    } => add(Some(column), i128::from(coefficient)),
                    LinearTerm::ColumnUnsigned {
                        coefficient,
                        column,
                    } => add(Some(column), i128::from(coefficient)),
                    LinearTerm::Constant(c) => add(None, i128::from(c)),
                }
            }
        }
    }
    out.retain(|_, c| *c != 0);
    out
}

/// The columns a form reads.
fn columns(f: &BTreeMap<Option<usize>, i128>) -> BTreeSet<usize> {
    f.keys().filter_map(|k| *k).collect()
}

pub(super) fn load8_constraints(row: &[FE]) -> Vec<FE> {
    constraint_values(&super::mem_load8::MemLoad8Constraints, row)
}
pub(super) fn store8_constraints(row: &[FE]) -> Vec<FE> {
    constraint_values(&super::mem_store8::MemStore8Constraints, row)
}
pub(super) fn loadw_constraints(row: &[FE]) -> Vec<FE> {
    constraint_values(&super::mem_loadw::MemLoadWConstraints, row)
}
pub(super) fn storew_constraints(row: &[FE]) -> Vec<FE> {
    constraint_values(&super::mem_storew::MemStoreWConstraints, row)
}
pub(super) fn load2w_constraints(row: &[FE]) -> Vec<FE> {
    constraint_values(&super::mem_load2w::MemLoad2WConstraints, row)
}
pub(super) fn store2w_constraints(row: &[FE]) -> Vec<FE> {
    constraint_values(&super::mem_store2w::MemStore2WConstraints, row)
}

/// A table's constraints on one row and its width, for the census's bit
/// checks: by name (a table's family, before its index).
fn evaluator(name: &str) -> Option<(Eval, usize)> {
    use super::fp381::{self, Layout, tests};
    use super::{mem_load2w, mem_load8, mem_loadw, mem_store2w, mem_store8, mem_storew};
    use executor::fp381::Field;
    let family = name.split('[').next().unwrap_or(name);
    match family {
        "MEMW_W" => Some((memw_w_constraints as Eval, mw::NUM_COLUMNS)),
        "CHIP" | "WRITER" | "READER" => Some((chip_constraints as Eval, chip::NUM_COLUMNS)),
        "MEM_LOAD8" => Some((load8_constraints as Eval, mem_load8::cols::NUM_COLUMNS)),
        "MEM_STORE8" => Some((store8_constraints as Eval, mem_store8::cols::NUM_COLUMNS)),
        "MEM_LOADW" => Some((loadw_constraints as Eval, mem_loadw::cols::NUM_COLUMNS)),
        "MEM_STOREW" => Some((storew_constraints as Eval, mem_storew::cols::NUM_COLUMNS)),
        "MEM_LOAD2W" => Some((load2w_constraints as Eval, mem_load2w::cols::NUM_COLUMNS)),
        "MEM_STORE2W" => Some((store2w_constraints as Eval, mem_store2w::cols::NUM_COLUMNS)),
        "COPY_W" => Some((copy_w_constraints as Eval, super::copy_w::cols::NUM_COLUMNS)),
        "KECCAK_W" => Some((
            keccak_w_constraints as Eval,
            super::keccak_w::cols::NUM_COLUMNS,
        )),
        "ECREC_W" => Some((
            ecrec_w_constraints as Eval,
            super::ecrec_w::cols::NUM_COLUMNS,
        )),
        "SHA256" => Some((sha256_constraints as Eval, super::sha256::WIDTH)),
        "BLAKE2B" => Some((blake2b_constraints as Eval, super::blake2b::WIDTH)),
        "BLAKE2B_ROUND" => Some((
            super::blake2b_round_tests::round_eval as Eval,
            super::blake2b_round::WIDTH,
        )),
        "ARITH256" => Some((
            super::arith256::tests::arith_constraints as Eval,
            super::arith256::cols::NUM_COLUMNS,
        )),
        "ARITH256_WIDE" => Some((
            super::arith256_wide::tests::wide_constraints as Eval,
            super::arith256_wide::cols::NUM_COLUMNS,
        )),
        "ARITH256_DIV" => Some((
            super::arith256_div::tests::div_constraints as Eval,
            super::arith256_div::cols::NUM_COLUMNS,
        )),
        "BN254" => Some((
            super::bn254::tests::call_constraints as Eval,
            super::bn254::cols::NUM_COLUMNS,
        )),
        "ECDAS_BN254" => Some((
            super::bn254::tests::step_constraints as Eval,
            super::bn254_steps::cols::NUM_COLUMNS,
        )),
        "JUMPDEST" => Some((
            super::jumpdest::tests::census_constraints as Eval,
            super::jumpdest::cols::NUM_COLUMNS,
        )),
        _ => Field::ALL
            .into_iter()
            .find(|&field| fp381::name(field) == family)
            .map(|field| {
                (
                    tests::constraints_of(field),
                    Layout::of(field).num_columns(),
                )
            }),
    }
}

pub(super) fn copy_w_constraints(row: &[FE]) -> Vec<FE> {
    constraint_values(&super::copy_w::CopyWordConstraints, row)
}

pub(super) fn keccak_w_constraints(row: &[FE]) -> Vec<FE> {
    constraint_values(&super::keccak_w::KeccakWordConstraints, row)
}

pub(super) fn ecrec_w_constraints(row: &[FE]) -> Vec<FE> {
    constraint_values(&super::ecrec_w::EcrecWordConstraints, row)
}

pub(super) fn sha256_constraints(row: &[FE]) -> Vec<FE> {
    constraint_values(&super::sha256::Constraints, row)
}

pub(super) fn blake2b_constraints(row: &[FE]) -> Vec<FE> {
    constraint_values(&super::blake2b::Constraints, row)
}

/// Rule c11, a CPU word table's key: the dispatch's timestamp's high word the
/// constant 0, the key's high element the dispatch's high address word, and
/// its low element the dispatch's low address word less a one-hot offset
/// (`Σ k·OFF_k`, each `k` in `1..8` at most once) plus `8` or nothing; the
/// one-hot's columns held to bits, one at a time, by the table's constraints.
/// The second word's key (plus 8) may carry: `−2^32·c` in the low element and
/// `+c` in the high one, `c` a column of its own that rule c18 holds
/// ([`check_carry`]).
fn check_dispatch_key(
    name: &str,
    dispatch: &BusInteraction,
    produced: &BusInteraction,
    eval: Option<(Eval, usize)>,
) -> Result<(), String> {
    if dispatch.values.len() != 9 || form(&dispatch.values[1])? != BTreeMap::new() {
        return Err(format!(
            "{name}: a dispatch that is not the CPU's nine values with timestamp high word 0"
        ));
    }
    let mut lo = form(&produced.values[0])?;
    let mut hi = form(&produced.values[1])?;
    let carry = carry_of(&lo, &hi);
    if let Some(c) = carry {
        lo.remove(&Some(c));
        hi.remove(&Some(c));
    }
    if hi != form(&dispatch.values[3])? {
        return Err(format!(
            "{name}: a key high word that is not the dispatch's"
        ));
    }
    let mut diff = lo;
    for (k, v) in form(&dispatch.values[2])? {
        *diff.entry(k).or_insert(0) -= v;
    }
    diff.retain(|_, c| *c != 0);
    let constant = diff.remove(&None).unwrap_or(0);
    let mut offsets: Vec<i128> = diff.values().map(|c| -c).collect();
    offsets.sort();
    let distinct = offsets.windows(2).all(|w| w[0] != w[1]);
    if ![0, 8].contains(&constant) || !distinct || offsets.iter().any(|k| !(1..8).contains(k)) {
        return Err(format!(
            "{name}: a key low word that is not the dispatch's address less a one-hot offset"
        ));
    }
    if let Some(c) = carry {
        let address: BTreeSet<usize> = columns(&form(&dispatch.values[2])?)
            .union(&columns(&form(&dispatch.values[3])?))
            .copied()
            .collect();
        if constant != 8 || diff.contains_key(&Some(c)) || address.contains(&c) {
            return Err(format!(
                "{name}: a carry {c} that is not the second word's own column"
            ));
        }
        check_carry(name, c, eval)?;
    }
    if diff.is_empty() {
        return Ok(());
    }
    let Some((eval, width)) = eval else {
        return Err(format!("{name}: no constraint holds its one-hot to bits"));
    };
    let cols: Vec<usize> = columns(&diff).into_iter().collect();
    for &c in &cols {
        for bad in [FE::from(2u64), FE::zero() - FE::one()] {
            let mut row = vec![FE::zero(); width];
            row[c] = bad;
            if eval(&row).iter().all(|v| *v == FE::zero()) {
                return Err(format!(
                    "{name}: one-hot column {c} at {bad:?} breaks nothing"
                ));
            }
        }
    }
    Ok(())
}

/// Rule c5: the multiplicity columns `mu` held to bits, and to one message a
/// row: every assignment of them in `{−1, 0, 1, 2}^k` other than all zero and
/// a unit vector (exactly one 1) breaks a constraint, all else zero, and all
/// else an honest row's where one of them is 1 ([`honest_rows`]), so no
/// constraint that only an idle row meets answers for the bit.
fn check_bits(name: &str, mu: &BTreeSet<usize>, eval: Option<(Eval, usize)>) -> Result<(), String> {
    let Some((eval, width)) = eval else {
        return Err(format!(
            "{name}: no constraint holds its multiplicity to a bit"
        ));
    };
    let cols: Vec<usize> = mu.iter().copied().collect();
    let values = [-1i64, 0, 1, 2];
    for code in 0..values.len().pow(cols.len() as u32) {
        let assignment: Vec<i64> = (0..cols.len())
            .map(|i| values[(code / values.len().pow(i as u32)) % values.len()])
            .collect();
        let ones = assignment.iter().filter(|&&v| v == 1).count();
        let zeros = assignment.iter().filter(|&&v| v == 0).count();
        if zeros == cols.len() || (ones == 1 && zeros == cols.len() - 1) {
            continue;
        }
        let mut row = vec![FE::zero(); width];
        for (&c, &v) in cols.iter().zip(&assignment) {
            row[c] = if v < 0 {
                FE::zero() - FE::from(v.unsigned_abs())
            } else {
                FE::from(v as u64)
            };
        }
        if eval(&row).iter().all(|v| *v == FE::zero()) {
            return Err(format!(
                "{name}: multiplicities {assignment:?} on {cols:?} break no constraint"
            ));
        }
        // And on each honest row where one of them is 1: a constraint the
        // row's other columns cannot answer on a zero row.
        let honest = if tight(Tightened::HonestBits) {
            honest_rows(name, Some((eval, width)))
        } else {
            Vec::new()
        };
        for honest in honest {
            if cols.iter().all(|&c| honest[c] != FE::one()) {
                continue;
            }
            let mut moved = honest.to_vec();
            for (&c, &v) in cols.iter().zip(&assignment) {
                moved[c] = if v < 0 {
                    FE::zero() - FE::from(v.unsigned_abs())
                } else {
                    FE::from(v as u64)
                };
            }
            if eval(&moved).iter().all(|v| *v == FE::zero()) {
                return Err(format!(
                    "{name}: multiplicities {assignment:?} on {cols:?} break no constraint on an \
                     honest row"
                ));
            }
        }
    }
    Ok(())
}

/// Rule c2: a word-bus tuple's address is two elements, never packed: its low
/// element's columns at `1`, `8` or `2^16` (an address, a word index, a limb),
/// or at `−1..−7` (a one-hot offset taken off a CPU word table's address).
/// One column may be a carry ([`carry_of`]): at `−2^32` in the low element and
/// at 1 in the high element; it is returned, and the caller holds it (rule
/// c18), or refuses the key.
fn check_address(values: &[BusValue], what: &str) -> Result<Option<usize>, String> {
    let mut lo = form(&values[0])?;
    let mut hi = form(&values[1])?;
    let carry = carry_of(&lo, &hi);
    if let Some(c) = carry {
        lo.remove(&Some(c));
        hi.remove(&Some(c));
    }
    if lo
        .iter()
        .any(|(k, c)| k.is_some() && ![1, 8, 1 << 16].contains(c) && !(-7..=-1).contains(c))
    {
        return Err(format!(
            "{what}: a low word {lo:?} scales a column past 2^16"
        ));
    }
    let hi_columns = columns(&hi);
    if hi_columns.len() > 1
        || hi.iter().any(|(k, c)| k.is_some() && *c != 1)
        || !columns(&lo).is_disjoint(&hi_columns)
    {
        return Err(format!(
            "{what}: a high word {hi:?} is not one column or a constant"
        ));
    }
    Ok(carry)
}

/// A word key's carry column: the one column at `−2^32` in its low element and
/// at 1 in its high element, the address plus 8 with a carry taken into the
/// high word (`word_cpu::second_word_key`).
fn carry_of(
    lo: &BTreeMap<Option<usize>, i128>,
    hi: &BTreeMap<Option<usize>, i128>,
) -> Option<usize> {
    lo.iter()
        .find(|(k, c)| k.is_some() && **c == -(1i128 << 32) && hi.get(k) == Some(&1))
        .and_then(|(k, _)| *k)
}

/// Whether `half` (a 32-bit half of a word a row sends) is range-checked in
/// the row at `mu`: two 16-bit columns `a + 2^16·b` each in an `IS_HALF`, or
/// four bytes `Σ b_k·2^(8k)` each in an `ARE_BYTES` pair.
fn is_checked_half(
    half: &BusValue,
    interactions: &[BusInteraction],
    mu: &BTreeMap<Option<usize>, i128>,
) -> bool {
    let Ok(f) = form(half) else {
        return false;
    };
    if f.contains_key(&None) {
        return false;
    }
    let at_mu = |bi: &&BusInteraction| bi.is_sender && multiplicity_form(&bi.multiplicity) == *mu;
    let halved: BTreeSet<usize> = interactions
        .iter()
        .filter(at_mu)
        .filter(|bi| bi.bus_id == u64::from(BusId::IsHalfword) && bi.values.len() == 1)
        .filter_map(|bi| form(&bi.values[0]).ok())
        .filter(|g| g.len() == 1)
        .filter_map(|g| {
            g.into_iter()
                .next()
                .and_then(|(k, c)| (c == 1).then_some(k?))
        })
        .collect();
    // A BYTE_ALU lookup's operands and result are bytes when the set's
    // receivers are BITWISE's preprocessed byte columns (rule c-alu, which the
    // set's census checks before it turns [`ByteAluBounds`] on).
    let alu_bounds = BYTE_ALU_BOUNDS.with(|b| b.get());
    let bytes: BTreeSet<usize> = interactions
        .iter()
        .filter(at_mu)
        .flat_map(|bi| {
            let values: &[BusValue] = if bi.bus_id == u64::from(BusId::AreBytes) {
                &bi.values
            } else if alu_bounds && bi.bus_id == u64::from(BusId::ByteAlu) && bi.values.len() == 4 {
                &bi.values[1..]
            } else {
                &[]
            };
            values.iter().filter_map(|v| form(v).ok())
        })
        .filter(|g| g.len() == 1)
        .filter_map(|g| {
            g.into_iter()
                .next()
                .and_then(|(k, c)| (c == 1).then_some(k?))
        })
        .collect();
    let mut coefficients: Vec<i128> = f.values().copied().collect();
    coefficients.sort();
    let cols = columns(&f);
    (coefficients == [1, 1 << 16] && cols.iter().all(|c| halved.contains(c)))
        || (coefficients == [1, 1 << 8, 1 << 16, 1 << 24] && cols.iter().all(|c| bytes.contains(c)))
}

/// The census of one table's word-bus interactions (rules c2–c6, c9–c10),
/// `preprocessed` its preprocessed prefix's width, its constraints by name
/// ([`evaluator`]). `Ok` if the table touches neither word bus.
/// Whether `f` is a sum of bytes: two or more columns, each at a power of
/// `2^8` below `2^32`, and not the two 16-bit halves `x + 2^16·y` (a word
/// half read or written as bytes, however many of its bytes it has).
fn is_byte_sum(f: &BTreeMap<Option<usize>, i128>) -> bool {
    let at_byte = |c: i128| [1, 1 << 8, 1 << 16, 1 << 24].contains(&c);
    let mut coefficients: Vec<i128> = f.values().copied().collect();
    coefficients.sort();
    columns(f).len() >= 2
        && f.iter().all(|(k, c)| k.is_some() && at_byte(*c))
        && coefficients != [1, 1 << 16]
}

/// Whether column `col` is range-checked by a lookup at multiplicity `mu`:
/// in an `ARE_BYTES` pair, or an `IS_HALF` of the column alone.
fn is_checked_column(
    col: usize,
    interactions: &[BusInteraction],
    mu: &BTreeMap<Option<usize>, i128>,
) -> bool {
    let alone = BTreeMap::from([(Some(col), 1i128)]);
    interactions.iter().any(|bi| {
        bi.is_sender
            && multiplicity_form(&bi.multiplicity) == *mu
            && match bi.bus_id {
                b if b == u64::from(BusId::AreBytes) => bi
                    .values
                    .iter()
                    .any(|v| form(v).ok().as_ref() == Some(&alone)),
                b if b == u64::from(BusId::IsHalfword) => {
                    bi.values.len() == 1 && form(&bi.values[0]).ok() == Some(alone.clone())
                }
                _ => false,
            }
    })
}

/// An honest row of `name`'s table on which every constraint reads zero and
/// the multiplicity is 1, if it is one of the CPU's word tables
/// (`word_cpu_tests::active_rows`): where rule c13 reads what a constraint
/// fixes on a row that is an access.
fn active_row(name: &str) -> Option<Vec<FE>> {
    static ROWS: std::sync::OnceLock<Vec<(&'static str, Vec<FE>)>> = std::sync::OnceLock::new();
    let family = name.split('[').next()?;
    ROWS.get_or_init(super::word_cpu_tests::active_rows)
        .iter()
        .find(|(f, _)| *f == family)
        .map(|(_, row)| row.clone())
}

/// An honest row of `name`'s table at a low range's last word, on which every
/// constraint reads zero, the multiplicity is 1 and the carry 1, if it is one
/// of the CPU's two-word tables (`word_cpu_tests::boundary_rows`).
fn boundary_row(name: &str) -> Option<Vec<FE>> {
    static ROWS: std::sync::OnceLock<Vec<(&'static str, Vec<FE>)>> = std::sync::OnceLock::new();
    let family = name.split('[').next()?;
    ROWS.get_or_init(super::word_cpu_tests::boundary_rows)
        .iter()
        .find(|(f, _)| *f == family)
        .map(|(_, row)| row.clone())
}

/// The CPU's word tables, by an AIR name (`MEM_LOAD2W[0]`).
fn is_cpu_word_table(name: &str) -> bool {
    let family = name.split('[').next().unwrap_or(name);
    super::word_cpu::WORD_TABLES[..6].contains(&family)
}

/// Rule c18: a carry `c` (a second word's key at `(lo − 2^32·c, hi + c)`) is
/// held by the table's constraints on rows that meet every other one: on an
/// honest row at a low range's last word ([`boundary_row`], `c = 1`), `c` at 2
/// or −1 breaks a constraint (a bit); on an honest row elsewhere
/// ([`active_row`], `c = 0`), `c` at 1 breaks one (a carry only from the last
/// word). With both, a key's low element is a PAGE_W key's only with the
/// address's own carry.
fn check_carry(name: &str, c: usize, eval: Option<(Eval, usize)>) -> Result<(), String> {
    let Some((eval, width)) = eval else {
        return Err(format!("{name}: no constraint holds its carry"));
    };
    let breaks = |row: &[FE], at: FE| {
        let mut moved = row.to_vec();
        moved[c] = at;
        eval(&moved).iter().any(|v| *v != FE::zero())
    };
    let honest = |row: Option<Vec<FE>>, carry: FE, what: &str| -> Result<Vec<FE>, String> {
        match row {
            Some(r)
                if r.len() == width
                    && r[c] == carry
                    && eval(&r).iter().all(|v| *v == FE::zero()) =>
            {
                Ok(r)
            }
            _ => Err(format!("{name}: no honest {what} row to read its carry on")),
        }
    };
    let at_boundary = honest(boundary_row(name), FE::one(), "boundary")?;
    for bad in [FE::from(2u64), FE::zero() - FE::one()] {
        if !breaks(&at_boundary, bad) {
            return Err(format!(
                "{name}: carry {c} at {bad:?} on the last word breaks nothing"
            ));
        }
    }
    let elsewhere = honest(active_row(name), FE::zero(), "access")?;
    if !breaks(&elsewhere, FE::one()) {
        return Err(format!(
            "{name}: carry {c} at 1 off the last word breaks nothing"
        ));
    }
    Ok(())
}

/// The constraints `eval` breaks on `row` with column `col` one more.
fn broken_by(eval: Eval, row: &[FE], col: usize) -> BTreeSet<usize> {
    let mut moved = row.to_vec();
    moved[col] += FE::one();
    eval(&moved)
        .iter()
        .enumerate()
        .filter(|(_, v)| **v != FE::zero())
        .map(|(i, _)| i)
        .collect()
}

/// Rule c13: a token pair the CPU's memory dispatch `d` drives is tied to it,
/// read on an honest row of the table that is an access ([`active_row`]):
/// - a load (the produced word the consumed one) returns its word: each
///   column of the dispatch's result is the consumed word's, or one a
///   constraint fixes on that row, and one at least is tied to the word by a
///   constraint (the two moved apart break one);
/// - a store writes the dispatch's value: its produced word is the value
///   itself, each half checked by lookups at the pair's multiplicity; or
///   each produced half is one column a constraint fixes on that row, the
///   value's columns are not the consumed word's, the identity reads at
///   least one of them, and each it reads is range-checked at the pair's
///   multiplicity. A register's words need not be canonical, so a store
///   that wrote them as they come would let such a word into memory.
fn check_dispatch_tie(
    name: &str,
    interactions: &[BusInteraction],
    d: &BusInteraction,
    p: &BusInteraction,
    c: &BusInteraction,
    mu: &BTreeMap<Option<usize>, i128>,
    eval: Option<(Eval, usize)>,
) -> Result<(), String> {
    let cols_of = |values: &[BusValue]| -> Result<BTreeSet<usize>, String> {
        let mut out = BTreeSet::new();
        for v in values {
            out.extend(columns(&form(v)?));
        }
        Ok(out)
    };
    let consumed = cols_of(&c.values[3..5])?;
    // The honest row and the constraints, with every constraint zero on it.
    let on_row = || -> Result<(Eval, Vec<FE>), String> {
        let (Some((eval, width)), Some(row)) = (eval, active_row(name)) else {
            return Err(format!(
                "{name}: no honest access row to read its dispatch's tie on"
            ));
        };
        if row.len() != width || eval(&row).iter().any(|v| *v != FE::zero()) {
            return Err(format!("{name}: its honest access row breaks a constraint"));
        }
        Ok((eval, row))
    };
    if p.values[3..5] == c.values[3..5] {
        // A load.
        let result = cols_of(&d.values[7..9])?;
        let own: Vec<usize> = result.difference(&consumed).copied().collect();
        if own.is_empty() {
            return if result.is_empty() {
                Err(format!("{name}: a load whose dispatch returns no column"))
            } else {
                Ok(())
            };
        }
        let (eval, row) = on_row()?;
        let mut tied = !result.is_disjoint(&consumed);
        for &r in &own {
            let fixes = broken_by(eval, &row, r);
            if fixes.is_empty() {
                return Err(format!(
                    "{name}: a load's result column {r} no constraint fixes"
                ));
            }
            tied |= consumed
                .iter()
                .any(|&w| !broken_by(eval, &row, w).is_disjoint(&fixes));
        }
        if !tied {
            return Err(format!(
                "{name}: a load's result no constraint ties to its word"
            ));
        }
        return Ok(());
    }
    // A store.
    if p.values[3..5] == d.values[4..6] {
        for half in &p.values[3..5] {
            if !is_checked_half(half, interactions, mu) {
                return Err(format!(
                    "{name}: a store writes a half {:?} that nothing holds",
                    form(half)?
                ));
            }
        }
        return Ok(());
    }
    let value = cols_of(&d.values[4..6])?;
    if !value.is_disjoint(&consumed) {
        return Err(format!(
            "{name}: a store whose dispatched value is its old word's"
        ));
    }
    let (eval, row) = on_row()?;
    let mut fixes = BTreeSet::new();
    for half in &p.values[3..5] {
        let f = form(half)?;
        let single = (f.len() == 1)
            .then(|| f.iter().next())
            .flatten()
            .and_then(|(k, c)| (*c == 1).then_some(*k))
            .flatten();
        let broken = single.map(|col| broken_by(eval, &row, col));
        match broken {
            Some(b) if !b.is_empty() => fixes.extend(b),
            _ => {
                return Err(format!(
                    "{name}: a store writes a half {f:?} that nothing holds on a store row"
                ));
            }
        }
    }
    let read: Vec<usize> = value
        .iter()
        .copied()
        .filter(|&v| !broken_by(eval, &row, v).is_disjoint(&fixes))
        .collect();
    if read.is_empty() {
        return Err(format!(
            "{name}: a store whose new word reads nothing of its dispatched value"
        ));
    }
    if let Some(v) = read
        .iter()
        .find(|&&v| !is_checked_column(v, interactions, mu))
    {
        return Err(format!(
            "{name}: a store places value column {v}, which no lookup checks"
        ));
    }
    Ok(())
}

pub(super) fn census_table(
    name: &str,
    interactions: &[BusInteraction],
    preprocessed: usize,
) -> Result<(), String> {
    census_table_with(name, interactions, preprocessed, evaluator(name))
}

/// [`census_table`] with the table's constraints given (`eval`).
pub(super) fn census_table_with(
    name: &str,
    interactions: &[BusInteraction],
    preprocessed: usize,
    eval: Option<(Eval, usize)>,
) -> Result<(), String> {
    let on = |bus: BusId| -> Vec<&BusInteraction> {
        interactions
            .iter()
            .filter(|bi| bi.bus_id == u64::from(bus))
            .collect()
    };
    let tokens = on(BusId::MemWord);
    let messages = on(BusId::MemWordMsg);
    for bi in &tokens {
        if bi.values.len() != 5 {
            return Err(format!(
                "{name}: a word token of {} values",
                bi.values.len()
            ));
        }
        if check_address(&bi.values, name)?.is_some() && !is_cpu_word_table(name) {
            return Err(format!(
                "{name}: a carried key outside the CPU's two-word tables"
            ));
        }
    }
    // A page table: PAGE_W's page, or under page runs a zero or private
    // block, whose name ends in its page count (`:<pages>`).
    let block_pages = [page_w::ZERO_NAME_PREFIX, page_w::PRIVATE_NAME_PREFIX]
        .iter()
        .any(|prefix| name.starts_with(prefix))
        .then(|| name.rsplit(':').next().and_then(|n| n.parse::<i128>().ok()));
    let is_page = name.starts_with(page_w::NAME_PREFIX) || block_pages.is_some();
    if is_page {
        // c3: one mint at timestamp 0 and one final, at 1, at one key
        // `base + 8·OFFSET` with OFFSET preprocessed and the base two 32-bit
        // constants, the low one aligned to the table's span; each
        // initial-word column preprocessed or held to a half.
        let [mint, last] = tokens.as_slice() else {
            return Err(format!("{name}: {} word tokens, not 2", tokens.len()));
        };
        let offset = Some(pw::OFFSET);
        let lo = form(&mint.values[0])?;
        let hi = form(&mint.values[1])?;
        let is_word = |c: Option<&i128>| c.is_none_or(|&c| (0..1i128 << 32).contains(&c));
        let span = match block_pages {
            None => DEFAULT_PAGE_SIZE as i128,
            Some(Some(pages)) if pages > 0 && pages & (pages - 1) == 0 => {
                DEFAULT_PAGE_SIZE as i128 * pages
            }
            Some(_) => return Err(format!("{name}: a block without its page count")),
        };
        let page_aligned = lo.get(&None).is_none_or(|&c| c % span == 0);
        if mint.is_sender
            || !last.is_sender
            || mint.multiplicity != Multiplicity::One
            || last.multiplicity != Multiplicity::One
            || form(&mint.values[2])? != BTreeMap::new()
            || mint.values[..2] != last.values[..2]
            || columns(&lo) != BTreeSet::from([pw::OFFSET])
            || lo.get(&offset) != Some(&8)
            || !(0..preprocessed).contains(&pw::OFFSET)
            || !columns(&hi).is_empty()
            || !is_word(lo.get(&None))
            || !page_aligned
            || !is_word(hi.get(&None))
        {
            return Err(format!(
                "{name}: not a mint at base + 8·OFFSET, OFFSET preprocessed, the base two \
                 page-aligned words"
            ));
        }
        let one = BTreeMap::from([(None, 1i128)]);
        for half in &mint.values[3..5] {
            for c in columns(&form(half)?) {
                let held = c < preprocessed
                    || interactions.iter().any(|bi| {
                        bi.is_sender
                            && bi.bus_id == u64::from(BusId::IsHalfword)
                            && multiplicity_form(&bi.multiplicity) == one
                            && bi.values.len() == 1
                            && form(&bi.values[0]).ok() == Some(BTreeMap::from([(Some(c), 1)]))
                    });
                if !held {
                    return Err(format!(
                        "{name}: initial-word column {c} neither preprocessed nor a half"
                    ));
                }
            }
        }
        return Ok(());
    }
    if tokens.is_empty() && messages.iter().all(|bi| bi.is_sender) {
        // A sender of word messages: c9, its address from a register read or
        // `IS_HALF` limbs (or, for a chained chip, a column its chain carries
        // from a register read on the call's first row), plus a constant
        // below 2^8; c10, its timestamp and multiplicity its call's, the
        // multiplicity a bit, its written words checked; c16, a chained
        // chip's message at its call's timestamp carried by its chain; c19,
        // a key's carry into the high word held by the chip's constraints.
        check_carry_pairs(name, interactions, eval)?;
        let carries = chip_carries(interactions);
        for &k in &carries {
            check_chip_carry(name, k, eval)?;
        }
        let chain = chain_of(interactions);
        for bi in &messages {
            check_message_source(name, interactions, bi, chain.as_ref(), eval)?;
            match &chain {
                Some(chain) if !is_call_multiplicity(interactions, bi) => {
                    check_chained_sender(name, interactions, bi, chain, eval)?
                }
                _ => check_sender(name, interactions, bi, eval)?,
            }
            check_read_bytes(name, interactions, bi, eval)?;
        }
        if let Some(chain) = &chain
            && tight(Tightened::ChainBinds)
        {
            check_chain_binds(name, interactions, chain, eval)?;
        }
        return Ok(());
    }
    // c4: produced and consumed tokens pair up, one key, one multiplicity.
    let produced: Vec<_> = tokens.iter().filter(|bi| !bi.is_sender).collect();
    let consumed: Vec<_> = tokens.iter().filter(|bi| bi.is_sender).collect();
    if produced.len() != consumed.len() {
        return Err(format!(
            "{name}: {} produced, {} consumed",
            produced.len(),
            consumed.len()
        ));
    }
    // The clock-bound receives: the word messages (and the CPU's dispatch).
    let clocked: Vec<(usize, &BusInteraction)> = interactions
        .iter()
        .enumerate()
        .filter(|(_, bi)| {
            !bi.is_sender
                && (bi.bus_id == u64::from(BusId::MemWordMsg)
                    || bi.bus_id == u64::from(BusId::MemoryOp))
        })
        .collect();
    let mut claimed = BTreeSet::new();
    for (p, c) in produced.iter().zip(&consumed) {
        if p.values[..2] != c.values[..2] {
            return Err(format!("{name}: a pair at two keys"));
        }
        let mu = multiplicity_form(&p.multiplicity);
        if mu != multiplicity_form(&c.multiplicity) {
            return Err(format!("{name}: a pair at two multiplicities"));
        }
        // The produced timestamp is a clock-bound receive's (a word
        // message's at its fourth value, the CPU's dispatch's at its first),
        // and the pair fires exactly when one of them does.
        let ts = &p.values[2];
        let clocks: Vec<_> = clocked
            .iter()
            .filter(|(_, bi)| {
                (bi.bus_id == u64::from(BusId::MemWordMsg) && bi.values.get(3) == Some(ts))
                    || (bi.bus_id == u64::from(BusId::MemoryOp) && bi.values.first() == Some(ts))
            })
            .collect();
        let mut fired = BTreeMap::new();
        for (i, bi) in &clocks {
            claimed.insert(*i);
            for (k, v) in multiplicity_form(&bi.multiplicity) {
                *fired.entry(k).or_insert(0) += v;
            }
            if bi.bus_id == u64::from(BusId::MemoryOp) {
                check_dispatch_key(name, bi, p, eval)?;
                continue;
            }
            if bi.values.get(1..3) != Some(&p.values[..2]) {
                return Err(format!("{name}: a key that is not its message's"));
            }
            // c4: a word message's words are the pair's: an access's old
            // word the consumed token's and its new word the produced one's,
            // a write's word the produced one's.
            if bi.bus_id == u64::from(BusId::MemWordMsg) {
                let words_match = match form(&bi.values[0])?.get(&None).copied().unwrap_or(0) {
                    0 => bi.values[4..6] == c.values[3..5] && bi.values[6..8] == p.values[3..5],
                    1 => bi.values[4..6] == p.values[3..5],
                    _ => false,
                };
                if !words_match {
                    return Err(format!("{name}: a message's words are not its pair's"));
                }
            }
        }
        if clocks.is_empty() || fired != mu {
            return Err(format!(
                "{name}: a produced timestamp no clock-bound receive carries"
            ));
        }
        // The consumed timestamp: produced − 1 − limb₀ − 2^16·limb₁, each limb
        // an `IS_HALF` at the pair's multiplicity.
        let produced_ts = form(ts)?;
        let consumed_ts = form(&c.values[2])?;
        let steps: Vec<(usize, i128)> = consumed_ts
            .iter()
            .filter_map(|(k, v)| {
                k.filter(|k| !produced_ts.contains_key(&Some(*k)))
                    .map(|k| (k, *v))
            })
            .collect();
        let mut expected = produced_ts.clone();
        *expected.entry(None).or_insert(0) -= 1;
        expected.extend(steps.iter().map(|&(k, v)| (Some(k), v)));
        expected.retain(|_, c| *c != 0);
        let mut coefficients: Vec<i128> = steps.iter().map(|&(_, v)| v).collect();
        coefficients.sort();
        if expected != consumed_ts || coefficients != [-(1 << 16), -1] {
            return Err(format!(
                "{name}: a consumed timestamp that is not a strict step"
            ));
        }
        for (limb, _) in steps {
            let ranged = interactions.iter().any(|bi| {
                bi.is_sender
                    && bi.bus_id == u64::from(BusId::IsHalfword)
                    && bi.values.len() == 1
                    && form(&bi.values[0]).ok() == Some(BTreeMap::from([(Some(limb), 1)]))
                    && multiplicity_form(&bi.multiplicity) == mu
            });
            if !ranged {
                return Err(format!("{name}: a step limb no IS_HALF holds"));
            }
        }
        // c12: a word a pair reads or writes as bytes has every byte
        // checked, at the pair's multiplicity.
        for half in c.values[3..5].iter().chain(&p.values[3..5]) {
            let f = form(half)?;
            if is_byte_sum(&f) && !is_checked_half(half, interactions, &mu) {
                return Err(format!(
                    "{name}: a word's bytes {f:?} not each in a checked pair"
                ));
            }
        }
        // c13: a pair the CPU's dispatch drives is tied to the dispatch: a
        // load returns the word it passes through, a store writes the value
        // the dispatch carries, every byte of it checked.
        if let Some((_, d)) = clocks
            .iter()
            .find(|(_, bi)| bi.bus_id == u64::from(BusId::MemoryOp))
        {
            check_dispatch_tie(name, interactions, d, p, c, &mu, eval)?;
        }
        // c5: the multiplicities held to bits, one message a row.
        check_bits(name, &columns(&mu), eval)?;
    }
    // c4: every clock-bound receive belongs to a pair: a receive that moves
    // no token is a sink.
    if let Some((i, _)) = clocked.iter().find(|(i, _)| !claimed.contains(i)) {
        return Err(format!("{name}: receive {i} belongs to no token pair"));
    }
    // c6: only a table that passes tokens through receives word messages, in
    // the two tagged shapes.
    for bi in &messages {
        if bi.is_sender {
            return Err(format!("{name}: sends a word message and holds tokens"));
        }
        let tag = form(&bi.values[0])?;
        let shape = match tag.get(&None).copied().unwrap_or(0) {
            0 if columns(&tag).is_empty() => 8,
            1 if columns(&tag).is_empty() => 6,
            _ => return Err(format!("{name}: a word message with no kind constant")),
        };
        if bi.values.len() != shape {
            return Err(format!(
                "{name}: a word message of {} values",
                bi.values.len()
            ));
        }
        if check_address(&bi.values[1..3], name)?.is_some() {
            return Err(format!("{name}: a word message at a carried key"));
        }
    }
    Ok(())
}

/// Rule c10: a sender's word message is its call's: its timestamp is the
/// timestamp of an `Ecall` receive in the same row plus a constant in `0..=2`,
/// at that receive's multiplicity, which a constraint holds to a bit; and the
/// words it writes (a write's word, an access's new word unless it is the old
/// one) are range-checked in the row at that multiplicity, one column a
/// constraint fixes, or a constant word.
fn check_sender(
    name: &str,
    interactions: &[BusInteraction],
    message: &BusInteraction,
    eval: Option<(Eval, usize)>,
) -> Result<(), String> {
    let mu = multiplicity_form(&message.multiplicity);
    let ts = form(&message.values[3])?;
    let called = interactions.iter().any(|bi| {
        !bi.is_sender
            && bi.bus_id == u64::from(BusId::Ecall)
            && multiplicity_form(&bi.multiplicity) == mu
            && form(&bi.values[0]).is_ok_and(|call| {
                let mut diff = ts.clone();
                for (k, v) in call {
                    *diff.entry(k).or_insert(0) -= v;
                }
                diff.retain(|_, c| *c != 0);
                columns(&diff).is_empty()
                    && (0..=2).contains(&diff.get(&None).copied().unwrap_or(0))
            })
    });
    if !called {
        return Err(format!(
            "{name}: a word message's timestamp or multiplicity is not its call's"
        ));
    }
    check_bits(name, &columns(&mu), eval)?;
    let written: &[BusValue] = match form(&message.values[0])?.get(&None).copied().unwrap_or(0) {
        1 => &message.values[4..6],
        0 if message.values[6..8] == message.values[4..6] => &[],
        0 => &message.values[6..8],
        _ => return Err(format!("{name}: a word message with no kind constant")),
    };
    // A written half is checked by lookups, or one column a constraint fixes,
    // or a constant word.
    for half in written {
        let f = form(half)?;
        let fixed = single(&f).is_some_and(|c| breaks_alone(eval, c, FE::one()));
        let constant = columns(&f).is_empty()
            && (0..1i128 << 32).contains(&f.get(&None).copied().unwrap_or(0));
        if !fixed && !constant && !is_checked_half(half, interactions, &mu) {
            return Err(format!(
                "{name}: a written word's half {half:?} is not range-checked"
            ));
        }
        if fixed && !is_checked_half(half, interactions, &mu) && tight(Tightened::FixedReads) {
            check_fixed_half(
                name,
                interactions,
                single(&f).expect("one column"),
                &mu,
                eval,
            )?;
        }
    }
    Ok(())
}

/// Rule c9: a word message's address is a register's value read in the same
/// row at the message's multiplicity, or `IS_HALF` limbs sent at a
/// multiplicity that covers the message's, plus a constant below 2^8.
fn check_message_source(
    name: &str,
    interactions: &[BusInteraction],
    message: &BusInteraction,
    chain: Option<&Chain>,
    eval: Option<(Eval, usize)>,
) -> Result<(), String> {
    let carries = chip_carries(interactions);
    if let Some(k) = check_address(&message.values[1..3], name)?
        && !carries.contains(&k)
    {
        return Err(format!("{name}: a word message at a carried key"));
    }
    let carried_registers = chain.map_or_else(BTreeSet::new, |c| chain_registered(interactions, c));
    let mu = multiplicity_form(&message.multiplicity);
    // A register's value: the value positions of a register read on `Memw`
    // (`is_register` the constant 1 at position 8; old value at 0 and 1, new
    // at 11 and 12), or of a token on the `Reg` bus (2 and 3).
    let one = BTreeMap::from([(None, 1i128)]);
    let mut registered = BTreeSet::new();
    for bi in interactions {
        if multiplicity_form(&bi.multiplicity) != mu {
            continue;
        }
        let positions: &[usize] = if bi.bus_id == u64::from(BusId::Memw)
            && bi.values.get(8).and_then(|v| form(v).ok()) == Some(one.clone())
        {
            &[0, 1, 11, 12]
        } else if bi.bus_id == u64::from(BusId::Reg) {
            &[2, 3]
        } else {
            &[]
        };
        for &i in positions {
            if let Some(Ok(f)) = bi
                .values
                .get(i)
                .map(|v| form(v).map(|f| strip(f, &carries)))
                && f.len() == 1
                && let Some((Some(c), 1)) = f.iter().next().map(|(k, v)| (*k, *v))
            {
                registered.insert(c);
            }
        }
    }
    // A limb counts when an `IS_HALF` sends it at a multiplicity that covers
    // the message's ([`covers`]).
    let halves: BTreeSet<usize> = interactions
        .iter()
        .filter(|bi| {
            (bi.is_sender || !tight(Tightened::Covers))
                && bi.bus_id == u64::from(BusId::IsHalfword)
                && bi.values.len() == 1
                && (!tight(Tightened::Covers)
                    || covers(name, &multiplicity_form(&bi.multiplicity), &mu, eval))
        })
        .filter_map(|bi| form(&bi.values[0]).ok())
        .filter(|f| f.len() == 1)
        .filter_map(|f| {
            f.into_iter()
                .next()
                .and_then(|(k, c)| (c == 1).then_some(k?))
        })
        .collect();
    for (i, v) in message.values[1..3].iter().enumerate() {
        let f = strip(form(v)?, &carries);
        let constant = f.get(&None).copied().unwrap_or(0);
        let cols = columns(&f);
        let from_register = cols.len() == 1
            && cols
                .iter()
                .all(|c| registered.contains(c) || carried_registers.contains(c));
        let from_limbs = cols.len() == 2
            && cols.iter().all(|c| halves.contains(c))
            && f.values().filter(|&&c| c == 1 << 16).count() == 1;
        if !(0..256).contains(&constant) || !(from_register || from_limbs || cols.is_empty()) {
            return Err(format!(
                "{name}: a word message's address element {i} ({f:?}) has no canonical source"
            ));
        }
    }
    Ok(())
}

/// The census's rules tightened for the word chips, each of which a test
/// can loosen back to its earlier form on this thread (the control that shows
/// the tightening is what refuses a mutant).
#[derive(Clone, Copy, Debug)]
pub(super) enum Tightened {
    /// c9: a limb counts only when an `IS_HALF` sends it at a multiplicity
    /// that covers the message's (before: any `IS_HALF` on the column).
    Covers,
    /// c10, c16: a written half one column a constraint fixes reads only
    /// checked bytes and bits (before: any fixed column passed).
    FixedReads,
    /// c16: a later row's message keys and times are bound by the chain
    /// (before: only the call's timestamp and the high words were asked).
    ChainBinds,
    /// c5: the bit rule also read on honest rows (before: an all-zero row).
    HonestBits,
}

thread_local! {
    static LOOSE: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

fn tight(rule: Tightened) -> bool {
    LOOSE.with(|l| l.get()) & (1 << rule as u8) == 0
}

/// The honest rows of a chip's table, for the rules that read what a
/// constraint holds on a row meeting every other one.
fn chip_rows(name: &str) -> &'static [Vec<FE>] {
    use executor::fp381::Field;
    use std::sync::OnceLock;
    static COPY: OnceLock<Vec<Vec<FE>>> = OnceLock::new();
    static KECCAK: OnceLock<Vec<Vec<FE>>> = OnceLock::new();
    static ECREC: OnceLock<Vec<Vec<FE>>> = OnceLock::new();
    static ARITH256: OnceLock<Vec<Vec<FE>>> = OnceLock::new();
    static ARITH256_WIDE: OnceLock<Vec<Vec<FE>>> = OnceLock::new();
    static ARITH256_DIV: OnceLock<Vec<Vec<FE>>> = OnceLock::new();
    static BN254: OnceLock<Vec<Vec<FE>>> = OnceLock::new();
    static BN254_STEPS: OnceLock<Vec<Vec<FE>>> = OnceLock::new();
    static JUMPDEST: OnceLock<Vec<Vec<FE>>> = OnceLock::new();
    static BSWAP64: OnceLock<Vec<Vec<FE>>> = OnceLock::new();
    static BLAKE2B: OnceLock<Vec<Vec<FE>>> = OnceLock::new();
    static FIELDS: [OnceLock<Vec<Vec<FE>>>; Field::ALL.len()] =
        [const { OnceLock::new() }; Field::ALL.len()];
    match name.split('[').next().unwrap_or(name) {
        f if f == super::copy_w::NAME => COPY.get_or_init(super::copy_w_tests::census_rows),
        f if f == super::keccak_w::NAME => KECCAK.get_or_init(super::keccak_w_tests::census_rows),
        f if f == super::ecrec_w::NAME => ECREC.get_or_init(super::ecrec_w_tests::census_rows),
        "ARITH256" => ARITH256.get_or_init(super::arith256::tests::census_rows),
        "ARITH256_WIDE" => ARITH256_WIDE.get_or_init(super::arith256_wide::tests::census_rows),
        "ARITH256_DIV" => ARITH256_DIV.get_or_init(super::arith256_div::tests::census_rows),
        "BN254" => BN254.get_or_init(super::bn254::tests::census_rows),
        "ECDAS_BN254" => BN254_STEPS.get_or_init(super::bn254::tests::step_census_rows),
        "JUMPDEST" => JUMPDEST.get_or_init(super::jumpdest::tests::census_rows),
        "BSWAP64" => BSWAP64.get_or_init(super::bswap64::tests::census_rows),
        "BLAKE2B" => BLAKE2B.get_or_init(super::blake2b_tests::census_rows),
        family => Field::ALL
            .into_iter()
            .find(|&field| super::fp381::name(field) == family)
            .map_or(&[], |field| {
                FIELDS[field.index()]
                    .get_or_init(|| super::fp381::tests::census_rows(field))
                    .as_slice()
            }),
    }
}

/// `name`'s honest rows ([`chip_rows`]) on which `eval` reads zero
/// everywhere (a mutant's constraints keep the rows it still holds).
fn honest_rows(name: &str, eval: Option<(Eval, usize)>) -> Vec<&'static [FE]> {
    type Cache = HashMap<(usize, usize), Vec<&'static [FE]>>;
    thread_local! {
        static HONEST: std::cell::RefCell<Cache> = std::cell::RefCell::new(HashMap::new());
    }
    let Some((eval, width)) = eval else {
        return Vec::new();
    };
    let all = chip_rows(name);
    let key = (eval as usize, all.as_ptr() as usize);
    if let Some(hit) = HONEST.with(|c| c.borrow().get(&key).cloned()) {
        return hit;
    }
    let out: Vec<&'static [FE]> = all
        .iter()
        .filter(|r| r.len() == width && eval(r).iter().all(|v| *v == FE::zero()))
        .map(|r| r.as_slice())
        .collect();
    HONEST.with(|c| c.borrow_mut().insert(key, out.clone()));
    out
}

/// A linear form's value on `row`.
fn value_on(f: &BTreeMap<Option<usize>, i128>, row: &[FE]) -> FE {
    f.iter().fold(FE::zero(), |acc, (k, &c)| {
        let c = if c < 0 {
            FE::zero() - FE::from(c.unsigned_abs() as u64)
        } else {
            FE::from(c as u64)
        };
        acc + c * k.map_or(FE::one(), |k| row[k])
    })
}

/// The constraints `eval` breaks on `row` with column `col` at `value`.
fn broken_at(eval: Eval, row: &[FE], col: usize, value: FE) -> BTreeSet<usize> {
    let mut moved = row.to_vec();
    moved[col] = value;
    eval(&moved)
        .iter()
        .enumerate()
        .filter(|(_, v)| **v != FE::zero())
        .map(|(i, _)| i)
        .collect()
}

/// Whether a lookup sent at multiplicity `lookup` checks what a message at
/// `message` carries: the same multiplicity, or one column that is 1 on every
/// honest row where the message fires and that, set to 0 there, breaks a
/// constraint (so the message never fires without it). A table with no
/// honest rows takes the same multiplicity only.
fn covers(
    name: &str,
    lookup: &BTreeMap<Option<usize>, i128>,
    message: &BTreeMap<Option<usize>, i128>,
    eval: Option<(Eval, usize)>,
) -> bool {
    if lookup == message {
        return true;
    }
    let (Some(m), Some((e, _))) = (single(lookup), eval) else {
        return false;
    };
    let rows: Vec<&[FE]> = honest_rows(name, eval)
        .into_iter()
        .filter(|r| value_on(message, r) != FE::zero())
        .collect();
    !rows.is_empty()
        && rows
            .iter()
            .all(|r| r[m] == FE::one() && !broken_at(e, r, m, FE::zero()).is_empty())
}

/// For each column of `row` (an honest row of a chip, `'static`), the
/// constraints `eval` breaks with that column one more; computed once a row
/// and constraint set on this thread.
fn effects(eval: Eval, row: &'static [FE]) -> std::rc::Rc<Vec<BTreeSet<usize>>> {
    type Cache = HashMap<(usize, usize), std::rc::Rc<Vec<BTreeSet<usize>>>>;
    thread_local! {
        static EFFECTS: std::cell::RefCell<Cache> = std::cell::RefCell::new(HashMap::new());
    }
    let key = (eval as usize, row.as_ptr() as usize);
    if let Some(hit) = EFFECTS.with(|c| c.borrow().get(&key).cloned()) {
        return hit;
    }
    let out = std::rc::Rc::new(
        (0..row.len())
            .map(|c| broken_at(eval, row, c, row[c] + FE::one()))
            .collect::<Vec<_>>(),
    );
    EFFECTS.with(|c| c.borrow_mut().insert(key, out.clone()));
    out
}

/// The columns held to a bit by a constraint of their own: on an all-zero
/// row, the column at 2 and at −1 each break one.
fn bit_columns(eval: Eval, width: usize) -> std::rc::Rc<BTreeSet<usize>> {
    type Cache = HashMap<usize, std::rc::Rc<BTreeSet<usize>>>;
    thread_local! {
        static BITS: std::cell::RefCell<Cache> = std::cell::RefCell::new(HashMap::new());
    }
    if let Some(hit) = BITS.with(|c| c.borrow().get(&(eval as usize)).cloned()) {
        return hit;
    }
    let zero = vec![FE::zero(); width];
    let out = std::rc::Rc::new(
        (0..width)
            .filter(|&col| {
                [FE::from(2u64), FE::zero() - FE::one()]
                    .into_iter()
                    .all(|bad| !broken_at(eval, &zero, col, bad).is_empty())
            })
            .collect::<BTreeSet<usize>>(),
    );
    BITS.with(|c| c.borrow_mut().insert(eval as usize, out.clone()));
    out
}

/// The chain's send and receive, if the table has a chain.
fn chain_pair(interactions: &[BusInteraction]) -> Option<(&BusInteraction, &BusInteraction)> {
    let chain = chain_of(interactions)?;
    let send = interactions
        .iter()
        .find(|bi| bi.bus_id == chain.bus && bi.is_sender)?;
    let receive = interactions
        .iter()
        .find(|bi| bi.bus_id == chain.bus && !bi.is_sender)?;
    Some((send, receive))
}

/// Rules c10 and c16, a written half that is one column `h` a constraint
/// fixes: on every honest row where the message (at `mu`) fires, each column
/// the fixing constraints read (one more there breaks one of the constraints
/// `h` one more breaks) is a bit of its own ([`bit_columns`]), a column a
/// lookup checks at a multiplicity nonzero on that row, or a column the
/// table's chain receives whose sent twin a lookup checks on every row the
/// chain sends from. So the half is a sum of checked bytes under selectors,
/// whatever its constraint reads.
fn check_fixed_half(
    name: &str,
    interactions: &[BusInteraction],
    h: usize,
    mu: &BTreeMap<Option<usize>, i128>,
    eval: Option<(Eval, usize)>,
) -> Result<(), String> {
    let Some((e, width)) = eval else {
        return Err(format!("{name}: a fixed half {h} with no constraints"));
    };
    let rows = honest_rows(name, eval);
    if rows.is_empty() {
        // A table with no honest rows here keeps the shape rule alone.
        return Ok(());
    }
    let fired: Vec<&'static [FE]> = rows
        .iter()
        .copied()
        .filter(|r| value_on(mu, r) != FE::zero())
        .collect();
    if fired.is_empty() {
        return Err(format!(
            "{name}: no honest row writes the fixed half {h} to read its constraint on"
        ));
    }
    // A lookup that bounds the column: BITWISE's byte pairs and halfwords,
    // or the JUMPDEST step table, whose four places are the verifier's small
    // values (rule c-step).
    let checked_on = |col: usize, row: &[FE]| {
        let alone = BTreeMap::from([(Some(col), 1i128)]);
        interactions.iter().any(|bi| {
            bi.is_sender
                && (bi.bus_id == u64::from(BusId::AreBytes)
                    || bi.bus_id == u64::from(BusId::IsHalfword)
                    || bi.bus_id == u64::from(BusId::JumpDestStep))
                && bi
                    .values
                    .iter()
                    .any(|v| form(v).ok().as_ref() == Some(&alone))
                && value_on(&multiplicity_form(&bi.multiplicity), row) != FE::zero()
        })
    };
    let pair = chain_pair(interactions);
    let carried_checked = |col: usize| -> bool {
        let Some((send, receive)) = pair else {
            return false;
        };
        let Some(at) = receive
            .values
            .iter()
            .position(|v| form(v).ok().and_then(|f| single(&f)) == Some(col))
        else {
            return false;
        };
        let Some(sent) = form(&send.values[at]).ok().and_then(|f| single(&f)) else {
            return false;
        };
        let sends = multiplicity_form(&send.multiplicity);
        let senders: Vec<&[FE]> = rows
            .iter()
            .copied()
            .filter(|r| value_on(&sends, r) != FE::zero())
            .collect();
        !senders.is_empty() && senders.iter().all(|r| checked_on(sent, r))
    };
    let bits = bit_columns(e, width);
    for row in fired {
        let effect = effects(e, row);
        let identity = &effect[h];
        if identity.is_empty() {
            return Err(format!(
                "{name}: half {h} is fixed by no constraint on a row"
            ));
        }
        for col in (0..width).filter(|&c| c != h) {
            if !effect[col].is_disjoint(identity)
                && !bits.contains(&col)
                && !checked_on(col, row)
                && !carried_checked(col)
            {
                return Err(format!(
                    "{name}: the half {h} a constraint fixes reads column {col}, which no \
                     lookup checks"
                ));
            }
        }
    }
    Ok(())
}

/// Rule c16, what a chain binds: on every honest row of a call after its
/// first where a word message fires, each column its key or timestamp reads
/// (a carry aside, rule c19) is one the chain receives, or one a constraint
/// fixes there from columns the chain receives, bits of their own, carries,
/// or other columns of the message's key and timestamp. So a later row's keys
/// and times are its call's, not the prover's.
fn check_chain_binds(
    name: &str,
    interactions: &[BusInteraction],
    chain: &Chain,
    eval: Option<(Eval, usize)>,
) -> Result<(), String> {
    let Some((e, width)) = eval else {
        return Err(format!("{name}: a chain with no constraints"));
    };
    let rows = honest_rows(name, eval);
    if rows.is_empty() {
        return Ok(());
    }
    let carries = chip_carries(interactions);
    let received: BTreeSet<usize> = interactions
        .iter()
        .filter(|bi| bi.bus_id == chain.bus && !bi.is_sender)
        .flat_map(|bi| bi.values.iter().filter_map(|v| form(v).ok()))
        .flat_map(|f| columns(&f))
        .collect();
    let bits = bit_columns(e, width);
    let later: Vec<&'static [FE]> = rows
        .iter()
        .copied()
        .filter(|r| r[chain.first] == FE::zero())
        .collect();
    for message in interactions
        .iter()
        .filter(|bi| bi.bus_id == u64::from(BusId::MemWordMsg) && bi.is_sender)
    {
        let mu = multiplicity_form(&message.multiplicity);
        let read: BTreeSet<usize> = message.values[1..4]
            .iter()
            .filter_map(|v| form(v).ok())
            .flat_map(|f| columns(&f))
            .filter(|c| !carries.contains(c))
            .collect();
        let bound = |c: usize| {
            received.contains(&c) || carries.contains(&c) || read.contains(&c) || bits.contains(&c)
        };
        for row in later.iter().filter(|r| value_on(&mu, r) != FE::zero()) {
            let effect = effects(e, row);
            for &col in read.iter().filter(|c| !received.contains(c)) {
                let fixing = &effect[col];
                if fixing.is_empty() {
                    return Err(format!(
                        "{name}: a later row's message reads column {col}, which its chain \
                         does not carry and no constraint fixes"
                    ));
                }
                if let Some(other) =
                    (0..width).find(|&o| o != col && !effect[o].is_disjoint(fixing) && !bound(o))
                {
                    return Err(format!(
                        "{name}: a later row's message reads column {col}, fixed by a \
                         constraint on column {other}, which its chain does not carry"
                    ));
                }
            }
        }
    }
    Ok(())
}

/// A chained chip's chain (rule c16): a call's rows reach each other on a
/// bus with one send in the table at `MU − END` and one receive at
/// `MU − FIRST`, of one length, where `FIRST` is the multiplicity of the
/// table's `Ecall` receive (the call's first row). The set's census checks no
/// other table touches the bus. A column the chain carries unchanged (the
/// send's and the receive's value at one position, the same single column)
/// is, on every row of a call, its first row's.
pub(super) struct Chain {
    bus: u64,
    /// `FIRST`: the call's first row.
    first: usize,
    /// The columns the chain carries unchanged.
    pub(super) carried: BTreeSet<usize>,
}

/// The single column a form reads at coefficient 1 with no constant.
fn single(f: &BTreeMap<Option<usize>, i128>) -> Option<usize> {
    match f.iter().collect::<Vec<_>>().as_slice() {
        [(Some(c), 1)] => Some(*c),
        _ => None,
    }
}

/// A chip's carry columns (rule c19): each a column at `−2^32` in one value
/// of an interaction and at 1 in the next, a key's low and high word with the
/// carry taken into the high word (a key 8 on from a low range's last word).
fn chip_carries(interactions: &[BusInteraction]) -> BTreeSet<usize> {
    let mut out = BTreeSet::new();
    for bi in interactions {
        for pair in bi.values.windows(2) {
            if let (Ok(lo), Ok(hi)) = (form(&pair[0]), form(&pair[1]))
                && rotation_of(&lo, &hi).is_none()
                && let Some(k) = carry_of(&lo, &hi)
            {
                out.insert(k);
            }
        }
    }
    out
}

/// Rule c19's shape: a column at `−2^32` in a value of any of a chip's
/// interactions (a message's key, its chain's, a register read's) is a carry,
/// at 1 in the next value: a low word's carry always lands in its high word.
///
/// Or a rotation's wrap (rule c19r, [`rotation_of`]): a 64-bit word rotated
/// left by one as two adjacent values `2·lo − 2^32·t0 + t1` and `2·hi −
/// 2^32·t1 + t0`, each top `t_k` taken out of its own half at `−2^32` and put
/// back into the paired half at 1, both tops held to bits by the table's
/// constraints.
fn check_carry_pairs(
    name: &str,
    interactions: &[BusInteraction],
    eval: Option<(Eval, usize)>,
) -> Result<(), String> {
    for bi in interactions {
        let forms: Vec<Option<BTreeMap<Option<usize>, i128>>> =
            bi.values.iter().map(|v| form(v).ok()).collect();
        let mut rotated = vec![false; forms.len()];
        for i in 1..forms.len() {
            if let (Some(lo), Some(hi)) = (&forms[i - 1], &forms[i])
                && let Some((t0, t1)) = rotation_of(lo, hi)
            {
                for t in [t0, t1] {
                    let bit = [FE::from(2u64), FE::zero() - FE::one()]
                        .into_iter()
                        .all(|bad| breaks_alone(eval, t, bad));
                    if !bit {
                        return Err(format!("{name}: rotation top {t} is not held to a bit"));
                    }
                }
                rotated[i - 1] = true;
                rotated[i] = true;
            }
        }
        for (i, f) in forms.iter().enumerate() {
            let Some(f) = f else { continue };
            if rotated[i] {
                continue;
            }
            let next = forms.get(i + 1).and_then(|n| n.as_ref());
            for (k, &c) in f {
                if let Some(col) = k
                    && c == -(1i128 << 32)
                    && next.and_then(|n| n.get(k)) != Some(&1)
                {
                    return Err(format!(
                        "{name}: column {col} at −2^32 in a value whose next does not carry it"
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Rule c19r's shape: `lo` and `hi` the halves of a word rotated left by
/// one, `2·x_lo − 2^32·t0 + t1` and `2·x_hi − 2^32·t1 + t0`: two distinct
/// columns `t0`, `t1`, each the one column at `−2^32` in its own half and at
/// 1 in the other, and no constant. Returns `(t0, t1)`.
fn rotation_of(
    lo: &BTreeMap<Option<usize>, i128>,
    hi: &BTreeMap<Option<usize>, i128>,
) -> Option<(usize, usize)> {
    let top = |f: &BTreeMap<Option<usize>, i128>| -> Option<usize> {
        let tops: Vec<usize> = f
            .iter()
            .filter(|(k, c)| k.is_some() && **c == -(1i128 << 32))
            .filter_map(|(k, _)| *k)
            .collect();
        match tops.as_slice() {
            [t] => Some(*t),
            _ => None,
        }
    };
    let (t0, t1) = (top(lo)?, top(hi)?);
    (t0 != t1
        && lo.get(&Some(t1)) == Some(&1)
        && hi.get(&Some(t0)) == Some(&1)
        && !lo.contains_key(&None)
        && !hi.contains_key(&None))
    .then_some((t0, t1))
}

thread_local! {
    /// Whether the set under census passed rule c-alu, so a BYTE_ALU send
    /// bounds its operands and result to bytes ([`is_checked_half`]).
    static BYTE_ALU_BOUNDS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Turns [`BYTE_ALU_BOUNDS`] on for a census pass; off again when dropped.
struct ByteAluBounds;

impl ByteAluBounds {
    fn on() -> Self {
        BYTE_ALU_BOUNDS.with(|b| b.set(true));
        ByteAluBounds
    }
}

impl Drop for ByteAluBounds {
    fn drop(&mut self) {
        BYTE_ALU_BOUNDS.with(|b| b.set(false));
    }
}

/// The values BITWISE's preprocessed column `c` takes over its rows.
fn bitwise_column_values(c: usize) -> &'static BTreeSet<u64> {
    use super::bitwise::{NUM_PRECOMPUTED_COLS, NUM_ROWS, generate_bitwise_row};
    static VALUES: std::sync::OnceLock<Vec<BTreeSet<u64>>> = std::sync::OnceLock::new();
    &VALUES.get_or_init(|| {
        let mut out = vec![BTreeSet::new(); NUM_PRECOMPUTED_COLS];
        for i in 0..NUM_ROWS {
            for (k, v) in generate_bitwise_row(i).into_iter().enumerate() {
                out[k].insert(v);
            }
        }
        out
    })[c]
}

/// Rule c-alu: every `BYTE_ALU` receiver of the set, read off each table's
/// interactions, is BITWISE's (its preprocessed columns BITWISE's), and takes
/// `(op, x, y, result)` with the op a constant and `x`, `y` and `result` each
/// one of its preprocessed columns whose rows hold exactly the bytes
/// `0..=255`. So a `BYTE_ALU` send that balances has its operands and result
/// bytes; a receiver elsewhere, or off those columns, voids that.
///
/// Premise: no `BYTE_ALU` (or `ARE_BYTES`) sender takes a negative
/// multiplicity, or its row would provide the tuple it names and cancel a
/// forged one. [`every_byte_lookup_sender_weighs_one_a_bit_or_a_bounded_count`]
/// pins every such sender of the set with why it never is negative.
fn check_byte_alu_receivers(set: &[CensusAir]) -> Result<(), String> {
    use super::bitwise::NUM_PRECOMPUTED_COLS;
    let bytes: BTreeSet<u64> = (0..=255).collect();
    for air in set {
        for bi in &air.interactions {
            if bi.bus_id != u64::from(BusId::ByteAlu) || bi.is_sender {
                continue;
            }
            let refuse = || {
                Err(format!(
                    "{}: a BYTE_ALU receiver off BITWISE's preprocessed byte columns",
                    air.name
                ))
            };
            if air.name != "BITWISE"
                || air.preprocessed != NUM_PRECOMPUTED_COLS
                || bi.values.len() != 4
            {
                return refuse();
            }
            let op = form(&bi.values[0])?;
            if !columns(&op).is_empty() {
                return refuse();
            }
            for v in &bi.values[1..] {
                let at = form(v).ok().and_then(|f| single(&f));
                match at {
                    Some(c) if c < air.preprocessed && *bitwise_column_values(c) == bytes => {}
                    _ => return refuse(),
                }
            }
        }
    }
    Ok(())
}

/// `f` without the columns in `carries`.
fn strip(
    mut f: BTreeMap<Option<usize>, i128>,
    carries: &BTreeSet<usize>,
) -> BTreeMap<Option<usize>, i128> {
    f.retain(|k, _| k.is_none_or(|c| !carries.contains(&c)));
    f
}

/// A carry column, an honest row with it 1 and an honest row with it 0.
pub(super) type CarryRows = (usize, Vec<FE>, Vec<FE>);

/// A chip table's carry rows, if it has carries: per carry column, an honest
/// row with that carry 1 (its key the last word of its range) and an honest
/// row of a call with it 0 (`copy_w_tests::carry_rows`).
fn chip_carry_rows(name: &str) -> Option<Vec<CarryRows>> {
    static ROWS: std::sync::OnceLock<Vec<CarryRows>> = std::sync::OnceLock::new();
    let family = name.split('[').next()?;
    (family == super::copy_w::NAME)
        .then(|| ROWS.get_or_init(super::copy_w_tests::carry_rows).clone())
}

/// Rule c19: a chip's carry `k` is held by its constraints on rows that meet
/// every other one: on an honest row with the carry 1 (its key the last word
/// of its low range), `k` at 2 or −1 breaks a constraint (a bit); on an honest
/// row with it 0, `k` at 1 breaks one (a carry only from the last word).
fn check_chip_carry(name: &str, k: usize, eval: Option<(Eval, usize)>) -> Result<(), String> {
    let Some((eval, width)) = eval else {
        return Err(format!("{name}: no constraint holds its carry {k}"));
    };
    let rows = chip_carry_rows(name).unwrap_or_default();
    let Some((_, on, off)) = rows.iter().find(|(c, _, _)| *c == k) else {
        return Err(format!("{name}: no honest rows to read its carry {k} on"));
    };
    let honest = |row: &Vec<FE>, value: FE| {
        row.len() == width && row[k] == value && eval(row).iter().all(|v| *v == FE::zero())
    };
    if !honest(on, FE::one()) || !honest(off, FE::zero()) {
        return Err(format!(
            "{name}: its carry {k}'s rows are not honest rows at 1 and at 0"
        ));
    }
    let breaks = |row: &[FE], at: FE| {
        let mut moved = row.to_vec();
        moved[k] = at;
        eval(&moved).iter().any(|v| *v != FE::zero())
    };
    for bad in [FE::from(2u64), FE::zero() - FE::one()] {
        if !breaks(on, bad) {
            return Err(format!(
                "{name}: carry {k} at {bad:?} on the last word breaks nothing"
            ));
        }
    }
    if !breaks(off, FE::one()) {
        return Err(format!(
            "{name}: carry {k} at 1 off the last word breaks nothing"
        ));
    }
    Ok(())
}

/// The table's chain (rule c16), if it has one.
pub(super) fn chain_of(interactions: &[BusInteraction]) -> Option<Chain> {
    let call = interactions
        .iter()
        .find(|bi| !bi.is_sender && bi.bus_id == u64::from(BusId::Ecall))?;
    let first = single(&multiplicity_form(&call.multiplicity))?;
    let buses: BTreeSet<u64> = interactions.iter().map(|bi| bi.bus_id).collect();
    for bus in buses {
        let on: Vec<&BusInteraction> = interactions.iter().filter(|bi| bi.bus_id == bus).collect();
        let (sends, receives): (Vec<&BusInteraction>, Vec<&BusInteraction>) =
            on.iter().copied().partition(|bi| bi.is_sender);
        let ([send], [receive]) = (sends.as_slice(), receives.as_slice()) else {
            continue;
        };
        if send.values.len() != receive.values.len() {
            continue;
        }
        let back = multiplicity_form(&receive.multiplicity);
        let forth = multiplicity_form(&send.multiplicity);
        let Some(mu) = back
            .iter()
            .find_map(|(k, &c)| (c == 1).then_some(*k).flatten())
        else {
            continue;
        };
        if back != BTreeMap::from([(Some(mu), 1), (Some(first), -1)])
            || forth.get(&Some(mu)) != Some(&1)
            || forth.len() != 2
            || forth
                .iter()
                .any(|(k, &c)| *k != Some(mu) && (k.is_none() || c != -1))
        {
            continue;
        }
        // A key's high word that the send carries into (`hi + carry`) is
        // carried: the carry is held by rule c19.
        let carries = chip_carries(interactions);
        let carried = send
            .values
            .iter()
            .zip(&receive.values)
            .filter_map(|(a, b)| {
                let (a, b) = (strip(form(a).ok()?, &carries), form(b).ok()?);
                (a == b).then(|| single(&a)).flatten()
            })
            .collect();
        return Some(Chain {
            bus,
            first,
            carried,
        });
    }
    None
}

/// The columns a chain carries that a register read binds on every first
/// row: register reads (`Memw`, `is_register` the constant 1) holding the
/// column as one of their values, their multiplicities summing to `FIRST`.
fn chain_registered(interactions: &[BusInteraction], chain: &Chain) -> BTreeSet<usize> {
    let one = BTreeMap::from([(None, 1i128)]);
    let carries = chip_carries(interactions);
    let first = BTreeMap::from([(Some(chain.first), 1i128)]);
    chain
        .carried
        .iter()
        .copied()
        .filter(|&c| {
            let mut sum: BTreeMap<Option<usize>, i128> = BTreeMap::new();
            for bi in interactions {
                let register = bi.bus_id == u64::from(BusId::Memw)
                    && bi.values.get(8).and_then(|v| form(v).ok()) == Some(one.clone());
                let holds = [0usize, 1, 11, 12].iter().any(|&i| {
                    bi.values
                        .get(i)
                        .and_then(|v| form(v).ok())
                        .is_some_and(|f| single(&strip(f, &carries)) == Some(c))
                });
                if register && holds {
                    for (k, v) in multiplicity_form(&bi.multiplicity) {
                        *sum.entry(k).or_insert(0) += v;
                    }
                }
            }
            sum.retain(|_, v| *v != 0);
            sum == first
        })
        .collect()
}

/// Whether a message fires at its table's call's multiplicity (a one-row
/// chip's message, rule c10).
fn is_call_multiplicity(interactions: &[BusInteraction], message: &BusInteraction) -> bool {
    let mu = multiplicity_form(&message.multiplicity);
    interactions.iter().any(|bi| {
        !bi.is_sender
            && bi.bus_id == u64::from(BusId::Ecall)
            && multiplicity_form(&bi.multiplicity) == mu
    })
}

/// `col` set to `value` on an all-zero row breaks one of the table's
/// constraints.
fn breaks_alone(eval: Option<(Eval, usize)>, col: usize, value: FE) -> bool {
    eval.is_some_and(|(eval, width)| {
        col < width && {
            let mut row = vec![FE::zero(); width];
            row[col] = value;
            eval(&row).iter().any(|v| *v != FE::zero())
        }
    })
}

/// Rule c16, a chained chip's word message: its timestamp the call's (the
/// `Ecall` receive's timestamp column, which the chain carries unchanged)
/// plus a constant and bit columns at ±1, from 0 to 2 whatever the bits;
/// its multiplicity one column, a bit, set only on an active row (alone at 1
/// on a zero row it breaks a constraint); and the words it writes checked
/// halves or each half one column a constraint fixes.
fn check_chained_sender(
    name: &str,
    interactions: &[BusInteraction],
    message: &BusInteraction,
    chain: &Chain,
    eval: Option<(Eval, usize)>,
) -> Result<(), String> {
    let call = interactions
        .iter()
        .find(|bi| !bi.is_sender && bi.bus_id == u64::from(BusId::Ecall))
        .ok_or_else(|| format!("{name}: a chained chip with no call"))?;
    let call_ts = single(&form(&call.values[0])?)
        .filter(|c| chain.carried.contains(c))
        .ok_or_else(|| format!("{name}: a call timestamp its chain does not carry"))?;
    let mut diff = form(&message.values[3])?;
    *diff.entry(Some(call_ts)).or_insert(0) -= 1;
    diff.retain(|_, c| *c != 0);
    let constant = diff.remove(&None).unwrap_or(0);
    let (mut low, mut high) = (constant, constant);
    for (&k, &c) in &diff {
        let col = k.expect("a column");
        let bit = [FE::from(2u64), FE::zero() - FE::one()]
            .into_iter()
            .all(|bad| breaks_alone(eval, col, bad));
        if !bit || c.abs() != 1 {
            return Err(format!(
                "{name}: a word message's timestamp reads column {col} that is no bit at ±1"
            ));
        }
        low += c.min(0);
        high += c.max(0);
    }
    if low < 0 || high > 2 {
        return Err(format!(
            "{name}: a word message's timestamp is not its call's plus 0..=2"
        ));
    }
    let mu = multiplicity_form(&message.multiplicity);
    let Some(m) = single(&mu) else {
        return Err(format!(
            "{name}: a chained message's multiplicity is not one column"
        ));
    };
    if !breaks_alone(eval, m, FE::one()) {
        return Err(format!(
            "{name}: a message's multiplicity set on an idle row breaks nothing"
        ));
    }
    check_bits(name, &columns(&mu), eval)?;
    let written: &[BusValue] = match form(&message.values[0])?.get(&None).copied().unwrap_or(0) {
        1 => &message.values[4..6],
        0 if message.values[6..8] == message.values[4..6] => &[],
        0 => &message.values[6..8],
        _ => return Err(format!("{name}: a word message with no kind constant")),
    };
    for half in written {
        let f = form(half)?;
        let fixed = single(&f).is_some_and(|c| breaks_alone(eval, c, FE::one()));
        if !fixed && !is_checked_half(half, interactions, &mu) {
            return Err(format!(
                "{name}: a written word's half {f:?} is neither checked nor fixed"
            ));
        }
        if fixed && !is_checked_half(half, interactions, &mu) && tight(Tightened::FixedReads) {
            check_fixed_half(
                name,
                interactions,
                single(&f).expect("one column"),
                &mu,
                eval,
            )?;
        }
    }
    Ok(())
}

/// Rule c17: a word a chip's message carries as bytes (a half that sums
/// byte columns) has every byte checked at the message's multiplicity.
fn check_read_bytes(
    name: &str,
    interactions: &[BusInteraction],
    message: &BusInteraction,
    eval: Option<(Eval, usize)>,
) -> Result<(), String> {
    let mu = multiplicity_form(&message.multiplicity);
    for half in &message.values[4..] {
        let f = form(half)?;
        let bytes = f.len() == 4 && f.values().any(|&c| c == 1 << 8);
        if bytes
            && !is_checked_half(half, interactions, &mu)
            && !is_stepped_half(name, &f, interactions, &mu, eval)
        {
            return Err(format!(
                "{name}: a message's word {f:?} not each byte in a checked pair"
            ));
        }
    }
    Ok(())
}

/// A word's half whose four bytes (`b0 + 2^8·b1 + 2^16·b2 + 2^24·b3`) are each
/// the byte of a JUMPDEST_STEP lookup `(state, byte, next, hit)` sent at a
/// multiplicity that covers the message's ([`covers`]): the step bus's one
/// receiver holds the bytes 0..256 alone at that place, in columns the
/// verifier fixes (rule c-step, [`word_format_census_stating`]).
fn is_stepped_half(
    name: &str,
    f: &BTreeMap<Option<usize>, i128>,
    interactions: &[BusInteraction],
    mu: &BTreeMap<Option<usize>, i128>,
    eval: Option<(Eval, usize)>,
) -> bool {
    let mut coefficients: Vec<i128> = f.values().copied().collect();
    coefficients.sort();
    if f.contains_key(&None) || coefficients != [1, 1 << 8, 1 << 16, 1 << 24] {
        return false;
    }
    let stepped: BTreeSet<usize> = interactions
        .iter()
        .filter(|bi| {
            bi.is_sender
                && bi.bus_id == u64::from(BusId::JumpDestStep)
                && bi.values.len() == 4
                && covers(name, &multiplicity_form(&bi.multiplicity), mu, eval)
        })
        .filter_map(|bi| form(&bi.values[1]).ok())
        .filter_map(|g| single(&g))
        .collect();
    columns(f).iter().all(|c| stepped.contains(c))
}

/// Every table count 0.
fn zero_counts() -> crate::TableCounts {
    crate::TableCounts {
        cpu: 0,
        lt: 0,
        memw: 0,
        memw_aligned: 0,
        load: 0,
        mul: 0,
        dvrm: 0,
        shift: 0,
        branch: 0,
        memw_register: 0,
        eq: 0,
        bytewise: 0,
        store: 0,
        cpu32: 0,
        keccak: 0,
        keccak_rnd: 0,
        ecsm: 0,
        ecdas: 0,
        hint: 0,
        copy: 0,
        blake3: 0,
        is_wh: 0,
        ecrec: 0,
    }
}

/// Counts the word-format frames take: one table of every family that is
/// not retired (LOAD, STORE, MEMW, MEMW_A and the retired chips at 0).
pub(super) fn words_counts() -> crate::TableCounts {
    crate::TableCounts {
        cpu: 1,
        lt: 1,
        mul: 1,
        dvrm: 1,
        shift: 1,
        branch: 1,
        memw_register: 1,
        eq: 1,
        bytewise: 1,
        cpu32: 1,
        keccak: 1,
        keccak_rnd: 1,
        ecdas: 1,
        copy: 1,
        ecrec: 1,
        // The retired chips (ECSM, HINT, BLAKE3, IS_WH) have no AIR to frame.
        ..zero_counts()
    }
}

/// [`words_counts`] with no chip's table: a word-format frame with no chip
/// call (`block_whir::chip_tables` refuses the retired IS_WH, BLAKE3, ECSM
/// and HINT; the others are left out here too).
pub(super) fn chip_free_counts() -> crate::TableCounts {
    crate::TableCounts {
        keccak: 0,
        keccak_rnd: 0,
        ecsm: 0,
        ecdas: 0,
        hint: 0,
        copy: 0,
        blake3: 0,
        is_wh: 0,
        ecrec: 0,
        ..words_counts()
    }
}

/// One table of each CPU word family and no MEMW_W.
pub(super) const CPU_WORD_TABLES: [u64; 7] = [1, 1, 1, 1, 1, 1, 0];

/// [`frame_of`] with the word format's chip refusal taken out: the census
/// reads every table a word-format set can hold, the chips' and MEMW_W's
/// included.
pub(super) fn frame_with_chips(
    statement: &block_whir::OwnedBlockStatement,
    format: &block_whir::BlockFormat,
) -> Result<block_whir::BlockFrame, crate::Error> {
    block_whir::CHIP_COUNTS_UNCHECKED.with(|c| c.set(true));
    let frame = frame_of(statement, format);
    block_whir::CHIP_COUNTS_UNCHECKED.with(|c| c.set(false));
    frame
}

/// A block statement under `format` (its memory format the word one, or any
/// other to show what that one refuses): `counts`, the fused pair `[0, 0]`,
/// `words` word tables, no call table, one private-input page and the
/// stack's zero page, every table at 2^2 rows but BITWISE (its 2^20) and
/// PAGE_W (its 2^15), one group a table: what the verifier frames. The
/// heights are read off the AIR set the verifier builds for the word format.
pub(super) fn words_statement(
    format: &block_whir::BlockFormat,
    counts: &crate::TableCounts,
    words: [u64; 7],
) -> block_whir::OwnedBlockStatement {
    words_statement_calling(format, counts, words, &[])
}

/// [`words_statement`] stating the call tables `calls` too (kinds in
/// increasing order of id; under the word memory format only), each table at
/// 2^2 rows.
pub(super) fn words_statement_calling(
    format: &block_whir::BlockFormat,
    counts: &crate::TableCounts,
    words: [u64; 7],
    calls: &[(CallTable, usize)],
) -> block_whir::OwnedBlockStatement {
    let elf = crate::test_utils::asm_elf_bytes("all_instructions_64");
    let program = executor::elf::Elf::load(&elf).expect("the ELF loads");
    let opts = ProofOptions::default_test_options();
    let runtime_page_ranges = vec![crate::RuntimePageRange {
        base: STACK_BASE,
        count: 1,
    }];
    let pages = crate::tables::trace_builder::Traces::page_configs_from_elf_and_runtime(
        &program,
        &runtime_page_ranges,
        1,
        1 << 20,
    )
    .expect("pages");
    let inputs =
        crate::BlockAirInputs::new(&opts, &program, vec![4; counts.cpu], &[]).expect("inputs");
    let mut airs = crate::block_airs(
        &program,
        &opts,
        counts,
        &inputs,
        format.keccak_rnd,
        format.ecdas,
    );
    airs.with_word_memory(&opts, words.map(|n| n as usize), &pages)
        .expect("the word tables");
    airs.with_call_tables(&opts, calls)
        .expect("the call tables");
    let table_num_vars: Vec<u8> = airs
        .air_refs()
        .iter()
        .map(|air| {
            if air.name() == "BITWISE" {
                crate::tables::bitwise::NUM_VARS as u8
            } else if air.name().starts_with(page_w::NAME_PREFIX) {
                page_w::NUM_VARS as u8
            } else if air.name().starts_with("PAGE:") {
                crate::genesis::PAGE_NUM_VARS as u8
            } else if air.name() == "SHA256_K[0]" {
                super::sha256_k::NUM_ROWS.trailing_zeros() as u8
            } else {
                2
            }
        })
        .collect();
    block_whir::OwnedBlockStatement {
        groups: (0..table_num_vars.len() as u32).map(|t| vec![t]).collect(),
        table_num_vars,
        runtime_page_ranges,
        table_counts: counts.clone(),
        public_output: Vec::new(),
        num_private_input_pages: 1,
        fused_memory: [0, 0],
        word_memory: words,
        call_tables: crate::call_tables::stated_pairs(calls),
        split: None,
    }
}

/// The verifier's frame of `statement` under `format`.
pub(super) fn frame_of(
    statement: &block_whir::OwnedBlockStatement,
    format: &block_whir::BlockFormat,
) -> Result<block_whir::BlockFrame, crate::Error> {
    let elf = crate::test_utils::asm_elf_bytes("all_instructions_64");
    block_whir::block_frame(
        statement.view(),
        &elf,
        &ProofOptions::default_test_options(),
        format,
    )
}

/// Every call kind whose table has landed in this build (under the control
/// mutant `CALL_TABLES_UNCHECKED`, every kind), one table each, in
/// increasing order of id: the call tables the census frame states.
pub(super) fn landed_calls() -> Vec<(CallTable, usize)> {
    CallTable::ALL
        .into_iter()
        .filter(|&kind| crate::call_tables::caps_of(kind).is_some())
        .map(|kind| (kind, 1))
        .collect()
}

/// The block's AIR set under the word memory format, as the verifier builds it
/// (`block_frame` of a word-format statement with one table of every family,
/// the chips' and every landed call kind's included: [`frame_with_chips`],
/// [`landed_calls`]), under the census: no byte PAGE table, no cross-epoch
/// table, no RAM token on the byte bus; the word bus PAGE_W's, MEMW_W's and
/// the CPU word tables' alone; MEMW_W alone receiving word messages; every
/// table's rules (c2–c12).
fn word_format_census() -> Result<(), String> {
    word_format_census_stating(&landed_calls())
}

/// [`word_format_census`] over a frame stating the call tables `calls`; each
/// landed kind's first table (`<NAME>[0]`) must be in the census's set,
/// whatever `calls` states, so a kind that lands is under the census's rules
/// (a chip's word messages at its call's `T..T+2`, c10) or the census fails.
fn word_format_census_stating(calls: &[(CallTable, usize)]) -> Result<(), String> {
    word_format_census_edited(calls, |_| {})
}

/// A table of the census's set: its name, its interactions and its count of
/// preprocessed columns, as the verifier's AIR states them.
#[derive(Clone)]
pub(super) struct CensusAir {
    name: String,
    interactions: Vec<BusInteraction>,
    preprocessed: usize,
}

/// [`word_format_census_stating`] on the frame's set after `edit` (a test's
/// stand-in for a table the frame does not build).
fn word_format_census_edited(
    calls: &[(CallTable, usize)],
    edit: impl FnOnce(&mut Vec<CensusAir>),
) -> Result<(), String> {
    let format = block_whir::BlockFormat {
        ..block_whir::BlockFormat::pinned().with_page_run(0)
    };
    let statement = words_statement_calling(&format, &words_counts(), [1; 7], calls);
    let frame = frame_with_chips(&statement, &format).map_err(|e| format!("the frame: {e:?}"))?;
    let mut set: Vec<CensusAir> = frame
        .airs
        .air_refs()
        .iter()
        .map(|air| CensusAir {
            name: air.name().to_string(),
            interactions: air.bus_interactions().to_vec(),
            preprocessed: air.num_precomputed_columns(),
        })
        .collect();
    edit(&mut set);
    for (kind, _) in landed_calls() {
        let first = format!("{}[0]", kind.name());
        if !set.iter().any(|air| air.name == first) {
            return Err(format!(
                "{first}: a landed call kind's table is not in the census"
            ));
        }
    }
    // c-alu: every BYTE_ALU receiver is BITWISE's, on its preprocessed byte
    // columns; only then does a BYTE_ALU send bound its operands and result
    // to bytes ([`is_checked_half`]).
    check_byte_alu_receivers(&set)?;
    let _bounds = ByteAluBounds::on();
    let mut on_words = BTreeSet::new();
    let mut message_receivers = BTreeSet::new();
    let mut chains = Vec::new();
    for air in &set {
        let name = air.name.as_str();
        let interactions = air.interactions.as_slice();
        // c8: no byte page.
        if name.starts_with("PAGE:") {
            return Err(format!("{name}: a byte page under the word format"));
        }
        // c7: no RAM token on the byte bus.
        let one = BTreeMap::from([(None, 1i128)]);
        if interactions.iter().any(|bi| {
            bi.bus_id == u64::from(BusId::Memory)
                && bi.values.first().and_then(|v| form(v).ok()) != Some(one.clone())
        }) {
            return Err(format!("{name}: a RAM token on the byte bus"));
        }
        let touches = |bus: BusId| interactions.iter().any(|bi| bi.bus_id == u64::from(bus));
        if touches(BusId::MemWord) {
            on_words.insert(name.split(['[', ':']).next().unwrap_or("").to_string());
        }
        if interactions
            .iter()
            .any(|bi| bi.bus_id == u64::from(BusId::MemWordMsg) && !bi.is_sender)
        {
            message_receivers.insert(name.split('[').next().unwrap_or("").to_string());
        }
        census_table(name, interactions, air.preprocessed)?;
        check_set_member(name, interactions)?;
        if let Some(chain) = chain_of(interactions) {
            chains.push((name.to_string(), chain.bus));
        }
    }
    // c-step: the JUMPDEST lanes' bus is received by JUMPDEST_STEP alone, on
    // its four leading columns, which are preprocessed (the verifier's: the
    // bytes 0..256 alone at the byte's place), so a byte a lane looks up is a
    // byte ([`is_stepped_half`]); and JUMPDEST alone sends on it, so no other
    // table's column is taken as checked by a send of its own.
    for air in &set {
        for bi in &air.interactions {
            if bi.bus_id != u64::from(BusId::JumpDestStep) {
                continue;
            }
            if bi.is_sender {
                if !air.name.starts_with("JUMPDEST[") {
                    return Err(format!(
                        "{}: sends on the JUMPDEST step bus, which JUMPDEST alone sends on",
                        air.name
                    ));
                }
                continue;
            }
            let leading = bi
                .values
                .iter()
                .enumerate()
                .all(|(k, v)| form(v).ok().and_then(|f| single(&f)) == Some(k));
            if !air.name.starts_with("JUMPDEST_STEP[")
                || bi.values.len() != super::jumpdest_step::NUM_PRECOMPUTED_COLS
                || !leading
                || air.preprocessed < super::jumpdest_step::NUM_PRECOMPUTED_COLS
            {
                return Err(format!(
                    "{}: receives on the JUMPDEST step bus off the fixed step table's \
                     preprocessed columns",
                    air.name
                ));
            }
        }
    }
    // c16: a chain's bus is its table's family's alone.
    for (owner, bus) in &chains {
        let family = owner.split('[').next().unwrap_or(owner);
        if let Some(other) = set.iter().find(|air| {
            air.name.split('[').next() != Some(family)
                && air.interactions.iter().any(|bi| bi.bus_id == *bus)
        }) {
            return Err(format!("{}: touches {owner}'s chain bus {bus}", other.name));
        }
    }
    // c1 and c6: the word bus is PAGE_W's, MEMW_W's and the CPU word tables'
    // alone, and MEMW_W alone receives word messages.
    let mut allowed: BTreeSet<String> = block_whir::WORD_TABLES
        .iter()
        .map(|t| t.to_string())
        .collect();
    allowed.insert("PAGE_W".to_string());
    if on_words != allowed {
        return Err(format!("the word bus is touched by {on_words:?}"));
    }
    if message_receivers != BTreeSet::from(["MEMW_W".to_string()]) {
        return Err(format!(
            "word messages are received by {message_receivers:?}"
        ));
    }
    Ok(())
}

/// Rules c14 and c15, on each table of a word-format set: every receive on
/// the byte-message bus `Memw` is a register's (its register flag the
/// constant 1: the first of a write's 16 values, the ninth of a read's 24,
/// whose first eight are the old bytes), so no table takes a chip's RAM
/// message once MEMW and MEMW_A are retired; and only a CPU table sends the
/// memory dispatch the word tables take their timestamp and address from.
fn check_set_member(name: &str, interactions: &[BusInteraction]) -> Result<(), String> {
    let one = BTreeMap::from([(None, 1i128)]);
    for bi in interactions {
        let flag = match bi.values.len() {
            16 => bi.values.first(),
            24 => bi.values.get(8),
            _ => None,
        };
        if bi.bus_id == u64::from(BusId::Memw)
            && !bi.is_sender
            && flag.and_then(|v| form(v).ok()) != Some(one.clone())
        {
            return Err(format!(
                "{name}: receives a byte message that is not a register's"
            ));
        }
        if bi.bus_id == u64::from(BusId::MemoryOp) && bi.is_sender && !name.starts_with("CPU[") {
            return Err(format!("{name}: sends the CPU's memory dispatch"));
        }
    }
    Ok(())
}

/// ★ The census of the word format's AIR set, under both register formats:
/// only PAGE_W mints, at `base + 8·OFFSET` with `OFFSET` preprocessed; every
/// other token pair shares its key and multiplicity, the multiplicity a bit
/// and its produced timestamp a clock-bound receive's; every address is two
/// elements; MEMW_W alone takes word messages, tagged; no RAM token rides the
/// byte bus; no cross-epoch table.
#[test]
fn the_word_format_air_set_passes_the_census() {
    word_format_census().unwrap_or_else(|e| panic!("{e}"));
}

/// ★ Every call kind whose table lands is under the census: the census
/// frame states every landed kind ([`landed_calls`]) and checks that each
/// one's first table is in its set. The control mutant adds stand-ins for
/// the remaining kinds. A frame that omits the landed kinds is refused.
#[test]
fn every_landed_call_kind_is_in_the_census() {
    use crate::call_tables::CALL_TABLES_UNCHECKED;
    assert_eq!(
        landed_calls(),
        [
            (CallTable::Sha256, 1),
            (CallTable::Sha256Round, 1),
            (CallTable::Sha256Schedule, 1),
            (CallTable::Sha256K, 1),
            (CallTable::Arith256, 1),
            (CallTable::Arith256Wide, 1),
            (CallTable::Bn254Steps, 1),
            (CallTable::Bn254, 1),
            (CallTable::Blake2b, 1),
            (CallTable::Blake2bRound, 1),
            (CallTable::Arith256Div, 1),
            (CallTable::Fp381, 1),
            (CallTable::Fp2Bls381, 1),
            (CallTable::Fp254, 1),
            (CallTable::Fp2Bn254, 1),
            (CallTable::Jumpdest, 1),
            (CallTable::JumpdestStep, 1),
            (CallTable::Bswap64, 1),
        ],
        "the census states each landed kind's table"
    );
    let none = word_format_census_stating(&[]);
    CALL_TABLES_UNCHECKED.with(|c| c.set(true));
    let landed = landed_calls();
    let all = word_format_census();
    CALL_TABLES_UNCHECKED.with(|c| c.set(false));
    assert_eq!(
        landed,
        CallTable::ALL.map(|kind| (kind, 1)).to_vec(),
        "under the mutant every kind"
    );
    all.unwrap_or_else(|e| panic!("the landed kinds and stand-ins pass the census: {e}"));
    assert_eq!(
        none,
        Err("SHA256[0]: a landed call kind's table is not in the census".to_string())
    );
}

/// ★ Rule c-alu: a BYTE_ALU send bounds its bytes only while every BYTE_ALU
/// receiver of the set is BITWISE's, on its preprocessed byte columns. The
/// honest set passes; a second receiver taking a witness column, or BITWISE
/// with its columns not preprocessed, is refused. And the rule is what admits
/// BLAKE2B: read without it (a table's census alone), its counter's bytes,
/// bounded only by BYTE_ALU lookups, are refused.
#[test]
fn the_census_takes_byte_alu_bounds_only_from_bitwise_preprocessed_bytes() {
    use super::sha256_common::col;
    let calls = landed_calls();
    word_format_census_stating(&calls).unwrap_or_else(|e| panic!("{e}"));
    let stray = word_format_census_edited(&calls, |set| {
        set.push(CensusAir {
            name: "STRAY_ALU[0]".to_string(),
            interactions: vec![BusInteraction::receiver(
                BusId::ByteAlu,
                Multiplicity::Column(4),
                vec![
                    BusValue::constant(super::types::alu_op::XOR as u64),
                    col(0),
                    col(1),
                    col(2),
                ],
            )],
            preprocessed: 0,
        });
    });
    assert_eq!(
        stray,
        Err(
            "STRAY_ALU[0]: a BYTE_ALU receiver off BITWISE's preprocessed byte columns".to_string()
        )
    );
    let unfixed = word_format_census_edited(&calls, |set| {
        let bitwise = set
            .iter_mut()
            .find(|air| air.name == "BITWISE")
            .expect("BITWISE is in the set");
        bitwise.preprocessed = 0;
    });
    assert_eq!(
        unfixed,
        Err("BITWISE: a BYTE_ALU receiver off BITWISE's preprocessed byte columns".to_string())
    );
    // BITWISE's XOR receiver with its result moved to a preprocessed column
    // that is no byte (SLL, 0..2^16; Z, 0..16) is refused by the value set;
    // its twin, the result put back at XOR by the same edit, passes.
    let xor_result_at = |column: usize| {
        word_format_census_edited(&calls, |set| {
            let bitwise = set
                .iter_mut()
                .find(|air| air.name == "BITWISE")
                .expect("BITWISE is in the set");
            let xor = BusValue::constant(super::types::alu_op::XOR as u64);
            let receiver = bitwise
                .interactions
                .iter_mut()
                .find(|bi| {
                    bi.bus_id == u64::from(BusId::ByteAlu) && !bi.is_sender && bi.values[0] == xor
                })
                .expect("BITWISE's XOR receiver");
            receiver.values[3] = col(column);
        })
    };
    for column in [super::bitwise::cols::SLL, super::bitwise::cols::Z] {
        assert_eq!(
            xor_result_at(column),
            Err("BITWISE: a BYTE_ALU receiver off BITWISE's preprocessed byte columns".to_string()),
            "result at column {column}"
        );
    }
    xor_result_at(super::bitwise::cols::XOR).unwrap_or_else(|e| panic!("{e}"));
    let alone = census_table("BLAKE2B[0]", &super::blake2b::bus_interactions(), 0);
    assert!(
        matches!(&alone, Err(why) if why.contains("not each byte in a checked pair")),
        "{alone:?}"
    );
}

/// ★ Rule c19r: a rotation's wrap `(2·lo − 2^32·t0 + t1, 2·hi − 2^32·t1 +
/// t0)` passes with both tops held to bits (BLAKE2B_ROUND's, and a stand-in);
/// a top not held to a bit, or a wrap whose top does not land in its paired
/// half, is refused; and a rotation's tops are not taken as key carries.
#[test]
fn the_census_takes_a_rotation_only_with_bit_tops_and_a_matched_wrap() {
    use super::sha256_common::lin;
    let round = super::blake2b_round::bus_interactions();
    let round_eval = evaluator("BLAKE2B_ROUND[0]");
    check_carry_pairs("BLAKE2B_ROUND[0]", &round, round_eval).unwrap_or_else(|e| panic!("{e}"));
    assert!(
        chip_carries(&round).is_empty(),
        "{:?}",
        chip_carries(&round)
    );
    let two = 1i64 << 32;
    let rotation = |wrap: usize| {
        vec![BusInteraction::sender(
            BusId::Blake2bChain,
            Multiplicity::One,
            vec![
                lin(vec![(2, 2), (0, -two), (1, 1)], 0),
                lin(vec![(3, 2), (1, -two), (wrap, 1)], 0),
            ],
        )]
    };
    fn bits(row: &[FE]) -> Vec<FE> {
        (0..2).map(|c| row[c] * (row[c] - FE::one())).collect()
    }
    fn first_bit(row: &[FE]) -> Vec<FE> {
        vec![row[0] * (row[0] - FE::one())]
    }
    check_carry_pairs("STAND_IN", &rotation(0), Some((bits as Eval, 5)))
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(
        check_carry_pairs("STAND_IN", &rotation(0), Some((first_bit as Eval, 5))),
        Err("STAND_IN: rotation top 1 is not held to a bit".to_string())
    );
    assert_eq!(
        check_carry_pairs("STAND_IN", &rotation(4), Some((bits as Eval, 5))),
        Err("STAND_IN: column 0 at −2^32 in a value whose next does not carry it".to_string())
    );
}

/// ★ A block needs its CPU and its register file (`TableCounts::validate`,
/// which the frame runs through `validate_block_counts`): a statement with
/// either count 0 is refused before anything is built from it.
fn a_frame_without_the_cpu_or_the_register_file_is_refused() {
    let format = block_whir::BlockFormat::pinned().with_page_run(0);
    let honest = words_statement(&format, &chip_free_counts(), CPU_WORD_TABLES);
    frame_of(&honest, &format).expect("the honest statement frames");
    for name in ["cpu", "memw_register"] {
        let mut statement = honest.clone();
        match name {
            "cpu" => statement.table_counts.cpu = 0,
            _ => statement.table_counts.memw_register = 0,
        }
        match frame_of(&statement, &format) {
            Err(crate::Error::InvalidTableCounts(msg)) => assert_eq!(
                msg,
                format!("{name} count is 0 — required table must have at least 1 chunk")
            ),
            Err(e) => panic!("{name} = 0 refused for another reason: {e:?}"),
            Ok(_) => panic!("{name} = 0 framed"),
        }
    }
}

// ---- the range bus and the droppable tables, on the census's AIR set ----

/// The census's frame ([`word_format_census`] under the pinned forms): one
/// table of every family, the word tables, the chips' and every landed call
/// kind's.
fn census_frame() -> block_whir::BlockFrame {
    let format = block_whir::BlockFormat::pinned().with_page_run(0);
    let statement = words_statement_calling(&format, &words_counts(), [1; 7], &landed_calls());
    frame_with_chips(&statement, &format).expect("the census frame")
}

/// ★ Every interaction of every AIR in the census's set is on a bus id that
/// decodes, so none is on a removed bus's id
/// ([`super::types::REMOVED_BUS_IDS`], 31 and 36 among them).
///
/// Mutation: `Bit` renumbered from 30 to 31, and this test fails (ECSM's and
/// ECDAS's `Bit` interactions land on 31).
#[test]
fn every_census_air_uses_a_live_bus_id() {
    let frame = census_frame();
    let set = frame.airs.air_refs();
    let mut used = BTreeSet::new();
    for air in &set {
        for bi in air.bus_interactions() {
            assert!(
                BusId::try_from(bi.bus_id).is_ok()
                    && !super::types::REMOVED_BUS_IDS.contains(&bi.bus_id),
                "{} uses bus id {}, which no live bus holds",
                air.name(),
                bi.bus_id
            );
            used.insert(bi.bus_id);
        }
    }
    println!("CENSUS BUS IDS {} tables: {used:?}", set.len());
}

/// A table's family: its AIR's name up to the index or the page.
fn family(name: &str) -> String {
    name.split(['[', ':']).next().unwrap_or("").to_string()
}

/// A table's `IS_HALF` interactions on one side, as `(family, multiplicity)`.
fn on_half(name: &str, interactions: &[BusInteraction], sender: bool) -> Vec<(String, String)> {
    interactions
        .iter()
        .filter(|i| i.bus_id == u64::from(BusId::IsHalfword) && i.is_sender == sender)
        .map(|i| (family(name), format!("{:?}", i.multiplicity)))
        .collect()
}

/// ★ The range bus the 16-bit halves rest on takes no negative weight: every
/// `IS_HALF` sender of the census's set, by table and multiplicity, is one of
/// [`PINNED_HALF_WORD_SENDERS`]' kinds (a constant 1, a column or a sum
/// constrained to a bit, or a count bounded by a lookup of weight 1). A new
/// sender, or a sender's weight changed, fails here, to be classified before
/// it lands. And its only receiver is BITWISE: a receiver elsewhere with a
/// free multiplicity could take an out-of-range half as surely as a
/// negative-weight sender could cancel one.
#[test]
fn every_half_word_sender_weighs_one_a_bit_or_a_bounded_count() {
    let frame = census_frame();
    let set = frame.airs.air_refs();
    let senders: BTreeSet<(String, String)> = set
        .iter()
        .flat_map(|air| on_half(air.name(), air.bus_interactions(), true))
        .collect();
    for (table, m) in &senders {
        println!("IS_HALF SENDER {table}: {m}");
    }
    let pinned: BTreeSet<(String, String)> = PINNED_HALF_WORD_SENDERS
        .iter()
        .map(|(t, m, _)| (t.to_string(), m.to_string()))
        .collect();
    assert_eq!(senders, pinned, "the IS_HALF senders moved: classify them");
    let receivers: BTreeSet<String> = set
        .iter()
        .filter(|air| !on_half(air.name(), air.bus_interactions(), false).is_empty())
        .map(|air| family(air.name()))
        .collect();
    assert_eq!(
        receivers.into_iter().collect::<Vec<_>>(),
        ["BITWISE"],
        "the only IS_HALF receiver is BITWISE"
    );
}

/// [`every_half_word_sender_weighs_one_a_bit_or_a_bounded_count`]'s census:
/// `(table, multiplicity, why it is never negative)`, read in each table's
/// constraints and interactions.
const PINNED_HALF_WORD_SENDERS: &[(&str, &str, &str)] = &[
    // The call tables: each sends its 16-bit limbs at its MU, IS_BIT in its
    // constraints (constraint 0, or its MU_BIT rule).
    ("ARITH256", "Column(8)", "MU, a bit column"),
    ("ARITH256_DIV", "Column(8)", "MU, a bit column"),
    ("ARITH256_WIDE", "Column(10)", "MU, a bit column"),
    ("BN254", "Column(8)", "MU, a bit column"),
    (
        "BRANCH",
        "Column(13)",
        "μ, a byte by ARE_BYTES[μ, 0] at weight 1",
    ),
    ("COPY_W", "Column(11)", "μ, a bit column"),
    (
        "CPU",
        "Column(6)",
        "read_register1, a bit column (the in-row slot's step)",
    ),
    (
        "CPU",
        "Column(7)",
        "read_register2, a bit column (the in-row slot's step)",
    ),
    (
        "CPU",
        "Column(8)",
        "write_register, a bit column (the in-row slot's step)",
    ),
    ("CPU", "One", "the constant 1"),
    ("CPU32", "Column(37)", "a bit column"),
    (
        "DVRM",
        "Sum(32, 33)",
        "μ_q + μ_r, each a byte by ARE_BYTES at weight 1",
    ),
    // The limb form's μ (`ecdas::halves_cols::MU`), IS_BIT in its constraints.
    ("ECDAS", "Column(514)", "a bit column"),
    ("ECDAS_BN254", "Column(5)", "MU, a bit column"),
    (
        "ECREC_W",
        "Column(10)",
        "OK, a bit column (ECREC's constraints, which ECREC_W runs)",
    ),
    (
        "ECREC_W",
        "Sum(10, 1546)",
        "OK + NQR, a bit: OK and NQR are bits (IS_BIT) and NQR·(1 − MU + OK) = 0, whose \
         factor is 1 when OK = 1, so never both (ECREC's constraints, which ECREC_W runs)",
    ),
    ("EQ", "Column(11)", "a bit column"),
    ("FP254", "Column(8)", "MU, a bit column"),
    ("FP2_254", "Column(8)", "MU, a bit column"),
    ("FP2_381", "Column(8)", "MU, a bit column"),
    ("FP381", "Column(8)", "MU, a bit column"),
    // All five of JUMPDEST's: the bytes left (RLO) and the code's and the
    // bitmap's low address limbs, each at the row's A.
    (
        "JUMPDEST",
        "Column(0)",
        "A, a bit column (IS_BIT, constraint 0, `jumpdest::constraint::FLAG_BITS`)",
    ),
    ("KECCAK_W", "Column(402)", "μ, a bit column"),
    ("KECCAK_W", "Column(404)", "LAST, a bit column"),
    (
        "LT",
        "Column(16)",
        "μ, a byte by ARE_BYTES[μ, 0] at weight 1",
    ),
    (
        "MEMW_R",
        "Sum3(9, 10, 11)",
        "the residual register table's μ_read + μ_write + μ_keep, a bit (IS_BIT on the sum)",
    ),
    (
        "MEMW_W",
        "Sum(9, 10)",
        "μ_write + μ_access, a bit (IS_BIT on each and on the sum)",
    ),
    (
        "MEM_LOAD2W",
        "Column(45)",
        "μ = Σ OFF_k, each OFF_k IS_BIT (`word_cpu::one_hot_constraints`): an integer in 0..=8",
    ),
    ("MEM_LOAD8", "Column(7)", "μ, a bit column"),
    (
        "MEM_LOADW",
        "Column(30)",
        "μ = Σ OFF_k, each OFF_k IS_BIT (`word_cpu::one_hot_constraints`): an integer in 0..=8",
    ),
    (
        "MEM_STORE2W",
        "Column(46)",
        "μ = Σ OFF_k, each OFF_k IS_BIT (`word_cpu::one_hot_constraints`): an integer in 0..=8",
    ),
    ("MEM_STORE8", "Column(11)", "μ, a bit column"),
    (
        "MEM_STOREW",
        "Column(30)",
        "μ = Σ OFF_k, each OFF_k IS_BIT (`word_cpu::one_hot_constraints`): an integer in 0..=8",
    ),
    (
        "MUL",
        "Sum(24, 25)",
        "μ_lo + μ_hi, each a byte by ARE_BYTES at weight 1",
    ),
    (
        "PAGE_W",
        "One",
        "the constant 1: a private page's four init halves, every row (PAGE_W is a fixed table)",
    ),
    ("SHA256_ROUND", "Column(113)", "MU, a bit column"),
    ("SHA256_SCHEDULE", "Column(73)", "MU, a bit column"),
    ("SHIFT", "Column(25)", "a bit column"),
];

/// The families a census-format block always holds: those of the smallest
/// frame (one CPU and one MEMW_R table, no other count, no word or call
/// table). Every other family of [`census_frame`] is one a prover can state
/// away.
fn fixed_families() -> BTreeSet<String> {
    let format = block_whir::BlockFormat::pinned().with_page_run(0);
    let counts = crate::TableCounts {
        cpu: 1,
        memw_register: 1,
        ..zero_counts()
    };
    let statement = words_statement_calling(&format, &counts, [0; 7], &[]);
    let frame = frame_with_chips(&statement, &format).expect("the smallest frame");
    frame
        .airs
        .air_refs()
        .iter()
        .map(|air| family(air.name()))
        .collect()
}

/// ★ No table of the census's set is busless: a table a prover can state
/// away is held to its counterparts only by the bus, so one with no bus
/// interaction could be dropped unseen.
#[test]
fn every_table_participates_in_the_bus() {
    let frame = census_frame();
    let without_bus: Vec<&str> = frame
        .airs
        .air_refs()
        .iter()
        .filter(|air| !air.has_trace_interaction())
        .map(|air| air.name())
        .collect();
    assert!(
        without_bus.is_empty(),
        "these tables carry no bus interactions, so dropping them would go undetected: {without_bus:?}"
    );
}

/// ★ A table a prover can state away (every family of the census's set but
/// [`fixed_families`], the word and call tables included) sends and receives
/// nothing on a padding row: no interaction at the constant multiplicity 1,
/// so dropping the table is the same as shipping it empty. The one exception
/// is a byte or 20-bit range check (`ARE_BYTES`, `IS_B20`) whose values are
/// all zero on a padding row: BITWISE answers it at a free multiplicity, so
/// the padding's contribution is absorbed either way. That exception rests on
/// BITWISE being the only receiver of those two buses, pinned here too.
#[test]
fn no_optional_table_uses_a_constant_multiplicity() {
    let fixed = fixed_families();
    println!("FIXED FAMILIES {fixed:?}");
    assert!(
        fixed.contains("CPU") && fixed.contains("MEMW_R") && fixed.contains("BITWISE"),
        "the smallest frame holds CPU, MEMW_R and BITWISE: {fixed:?}"
    );
    let frame = census_frame();
    for bus in [BusId::AreBytes, BusId::IsB20] {
        assert_eq!(
            receivers_of(&frame, bus),
            ["BITWISE"],
            "the only {bus:?} receiver is BITWISE"
        );
    }
    let mut optional = BTreeSet::new();
    for air in frame.airs.air_refs() {
        let name = air.name();
        if fixed.contains(&family(name)) {
            continue;
        }
        optional.insert(family(name));
        let interactions = air.bus_interactions();
        assert!(
            !interactions.is_empty(),
            "{name} declares no bus interactions"
        );
        for (i, interaction) in interactions.iter().enumerate() {
            let zero_on_padding = interaction.values.iter().all(|value| match value {
                BusValue::Packed { .. } => true,
                BusValue::Linear(terms) => terms
                    .iter()
                    .all(|term| !matches!(term, LinearTerm::Constant(c) if *c != 0)),
            });
            let byte_check = (interaction.bus_id == u64::from(BusId::AreBytes)
                || interaction.bus_id == u64::from(BusId::IsB20))
                && interaction.is_sender
                && zero_on_padding;
            assert!(
                byte_check || !matches!(interaction.multiplicity, Multiplicity::One),
                "{name} interaction {i} uses a constant multiplicity, so its padding rows \
                 contribute and dropping the table stops being equivalent to shipping it empty"
            );
        }
    }
    println!("OPTIONAL FAMILIES {optional:?}");
    for must in ["LT", "MEMW_W", "MEM_LOAD8", "COPY_W", "SHA256"] {
        assert!(
            optional.contains(must),
            "{must} is a table the census reads as droppable: {optional:?}"
        );
    }
}

/// The families of `frame` that receive on `bus`.
fn receivers_of(frame: &block_whir::BlockFrame, bus: BusId) -> Vec<String> {
    let receivers: BTreeSet<String> = frame
        .airs
        .air_refs()
        .iter()
        .filter(|air| {
            air.bus_interactions()
                .iter()
                .any(|i| i.bus_id == u64::from(bus) && !i.is_sender)
        })
        .map(|air| family(air.name()))
        .collect();
    receivers.into_iter().collect()
}

/// ★ A table a prover can state away (every family of the census's set but
/// [`fixed_families`]) holds at least one term on a bus BITWISE does not
/// receive. The verifier takes a count of 0 for such a family
/// (`TableCounts::validate`), so a prover that omits one whose operations ran
/// is caught by the bus balance alone; a term on a bus BITWISE receives can
/// be cancelled by lowering BITWISE's free multiplicity, so the family must
/// leave a term no free witness absorbs (a dispatch, a call, a word message or
/// a chain).
#[test]
fn every_optional_table_holds_a_term_bitwise_cannot_absorb() {
    let fixed = fixed_families();
    let frame = census_frame();
    let set = frame.airs.air_refs();
    let absorbed: BTreeSet<u64> = set
        .iter()
        .filter(|air| family(air.name()) == "BITWISE")
        .flat_map(|air| air.bus_interactions().iter())
        .filter(|i| !i.is_sender)
        .map(|i| i.bus_id)
        .collect();
    assert!(
        absorbed.contains(&u64::from(BusId::AreBytes)),
        "BITWISE receives the byte checks: {absorbed:?}"
    );
    let mut checked = 0;
    for air in &set {
        let name = air.name();
        if fixed.contains(&family(name)) {
            continue;
        }
        checked += 1;
        assert!(
            air.bus_interactions()
                .iter()
                .any(|i| !absorbed.contains(&i.bus_id)),
            "{name}: every term sits on a bus BITWISE receives, so the table can be \
             dropped with its operations run"
        );
    }
    assert!(checked > 30, "the optional tables checked: {checked}");
}

/// Word-bus addresses packed into one element and a zero, `(lo + 2^32·hi, 0)`:
/// still five values a token, refused by rule c2 alone.
fn packed_five(interactions: Vec<BusInteraction>) -> Vec<BusInteraction> {
    interactions
        .into_iter()
        .map(|mut bi| {
            let at = if bi.bus_id == u64::from(BusId::MemWord) {
                0
            } else if bi.bus_id == u64::from(BusId::MemWordMsg) {
                1
            } else {
                return bi;
            };
            let mut pair = bi.values[at..at + 2].to_vec();
            let one = packed(vec![BusInteraction::sender(
                BusId::MemWord,
                Multiplicity::One,
                std::mem::take(&mut pair),
            )]);
            bi.values[at] = one[0].values[0].clone();
            bi.values[at + 1] = BusValue::constant(0);
            bi
        })
        .collect()
}

/// MEMW_W with one more access receive on columns of its own, tied to no
/// token pair: a sink that takes a chip's message and moves nothing.
fn memw_w_with_a_sink() -> Vec<BusInteraction> {
    let own = |k: usize| column(mw::NUM_COLUMNS + k);
    let mut out = memw_w::bus_interactions();
    out.push(BusInteraction::receiver(
        BusId::MemWordMsg,
        Multiplicity::Column(mw::NUM_COLUMNS + 5),
        access_message([own(0), own(1)], own(2), [own(3), own(4)], [own(3), own(4)]),
    ));
    out
}

/// MEMW_W's constraints with constraint 0 (`MU_WRITE` a bit) reading zero.
fn memw_w_constraints_without_bit0(row: &[FE]) -> Vec<FE> {
    let mut v = memw_w_constraints(row);
    v[0] = FE::zero();
    v
}

/// A stand-in chip of `kind` with `edit` applied to each of its word messages.
fn chip_with(kind: MessageKind, edit: impl Fn(&mut BusInteraction)) -> Vec<BusInteraction> {
    let mut out = chip_interactions(kind);
    for bi in &mut out {
        if bi.bus_id == u64::from(BusId::MemWordMsg) {
            edit(bi);
        }
    }
    out
}

/// A stand-in chip whose word messages carry a timestamp column of their own
/// (after the chip's), not its call's: a control mutant.
fn chip_with_free_message_ts(kind: MessageKind) -> Vec<BusInteraction> {
    chip_with(kind, |bi| bi.values[3] = column(chip::NUM_COLUMNS))
}

/// ★ The verifier's frame under the word memory format holds each of its
/// rules, each by its own refusal: the honest statement frames, with PAGE_W
/// in every page's place and the word tables after STORE's (where the fused
/// tables sit) and before CPU32's; a statement stating any table the format
/// retires is refused by name (LOAD, STORE, MEMW, MEMW_A, MEM_LOAD,
/// MEM_STORE); a PAGE_W table stated at `2^16` rows is refused, and so is a
/// word table past the block's chunk. Each refusal is the rule's own, so a
/// frame that skipped the rule fails here. A chip-free statement frames as it
/// is; the rules are read on the whole set, every chip's table and MEMW_W
/// included, with the chip refusal taken out
/// ([`the_word_format_refuses_every_chip_table`] holds that one).
#[test]
fn the_word_format_frame_holds_its_rules() {
    let format = block_whir::BlockFormat::pinned().with_page_run(0);
    let counts = words_counts();
    // A chip-free statement frames as it is; the rest reads the whole set,
    // the chips' tables and MEMW_W included, with the chip refusal out.
    let chip_free = words_statement(&format, &chip_free_counts(), CPU_WORD_TABLES);
    frame_of(&chip_free, &format).expect("the chip-free statement frames");
    let honest = words_statement(&format, &counts, [1; 7]);
    let frame = frame_with_chips(&honest, &format).expect("the honest statement frames");
    let names: Vec<String> = frame
        .airs
        .air_refs()
        .iter()
        .map(|air| air.name().to_string())
        .collect();
    assert!(names.iter().all(|n| !n.starts_with("PAGE:")), "{names:?}");
    assert_eq!(
        names
            .iter()
            .filter(|n| n.starts_with(page_w::NAME_PREFIX))
            .count(),
        frame.page_configs.len()
    );
    let first_word = names
        .iter()
        .position(|n| n == "MEM_LOAD8[0]")
        .expect("the word tables");
    let words: Vec<&str> = names[first_word..first_word + 7]
        .iter()
        .map(|n| n.split('[').next().unwrap_or(""))
        .collect();
    assert_eq!(words, block_whir::WORD_TABLES, "in their order");
    assert!(names[first_word + 7].starts_with("CPU32["), "{names:?}");
    assert!(
        names[first_word - 1].starts_with("BYTEWISE["),
        "right after BYTEWISE: {names:?}"
    );

    // Each retired table, stated: refused by name.
    for (table, mut retired, fused) in [
        ("LOAD", counts.clone(), [0, 0]),
        ("STORE", counts.clone(), [0, 0]),
        ("MEMW", counts.clone(), [0, 0]),
        ("MEMW_A", counts.clone(), [0, 0]),
        ("MEM_LOAD", counts.clone(), [1, 0]),
        ("MEM_STORE", counts.clone(), [0, 1]),
    ] {
        match table {
            "LOAD" => retired.load = 1,
            "STORE" => retired.store = 1,
            "MEMW" => retired.memw = 1,
            "MEMW_A" => retired.memw_aligned = 1,
            _ => {}
        }
        let mut statement = words_statement(&format, &retired, [1; 7]);
        statement.fused_memory = fused;
        let refused = frame_with_chips(&statement, &format);
        // The fused pair is refused first by the fused tables' own rule
        // under the word format, then by the retired tables' rule.
        let why = if fused == [0, 0] {
            format!("no {table} table")
        } else {
            "states no fused table".to_string()
        };
        assert!(
            matches!(&refused, Err(crate::Error::InvalidTableCounts(w)) if w.contains(&why)),
            "{table}: {:?}",
            refused.err()
        );
    }
    // A PAGE_W table at 2^16 rows, and a word table past the chunk.
    let page = names
        .iter()
        .position(|n| n.starts_with(page_w::NAME_PREFIX))
        .expect("a PAGE_W table");
    let mut tall = honest.clone();
    tall.table_num_vars[page] = page_w::NUM_VARS as u8 + 1;
    let refused = frame_with_chips(&tall, &format);
    assert!(
        matches!(&refused, Err(crate::Error::InvalidTableCounts(why)) if why.contains("a PAGE_W table is 2^15")),
        "{:?}",
        refused.err()
    );
    for k in 0..7 {
        let mut tall = honest.clone();
        tall.table_num_vars[first_word + k] = block_whir::BLOCK_WORD_MAX_VARS as u8 + 1;
        let refused = frame_with_chips(&tall, &format);
        assert!(
            matches!(&refused, Err(crate::Error::InvalidTableCounts(why)) if why.contains("a block takes at most 2^21")),
            "{}: {:?}",
            block_whir::WORD_TABLES[k],
            refused.err()
        );
    }
    // A count the heights do not carry.
    let mut short = honest.clone();
    short.word_memory[0] = 2;
    assert!(
        frame_with_chips(&short, &format).is_err(),
        "one more MEM_LOAD8 than stated heights"
    );
}

/// ★ Under the word memory format the table of every retired chip is refused
/// by count, each by name: IS_WH, BLAKE3, ECSM and HINT (no AIR of them is
/// left). A chip-free statement frames; the same statement stating one table
/// of one retired chip is refused by name, and with that refusal taken out
/// (a control mutant) it is still refused, later and by another check: the
/// count places a table no AIR set builds, so the stated tables no longer
/// line up with the frame's. COPY's tables
/// (COPY_W's under the word format), KECCAK's (KECCAK_W's) and its round
/// chip's, ECREC's (ECREC_W's) and ECDAS's, and MEMW_W's are the format's: a
/// statement stating them frames.
fn the_word_format_refuses_every_chip_table() {
    let format = block_whir::BlockFormat::pinned().with_page_run(0);
    let chip_free = chip_free_counts();
    frame_of(
        &words_statement(&format, &chip_free, CPU_WORD_TABLES),
        &format,
    )
    .expect("the chip-free statement frames");
    let names = ["IS_WH", "BLAKE3", "ECSM", "HINT"];
    for table in names {
        let mut counts = chip_free.clone();
        let words = CPU_WORD_TABLES;
        match table {
            "IS_WH" => counts.is_wh = 1,
            "BLAKE3" => counts.blake3 = 1,
            "ECSM" => counts.ecsm = 1,
            _ => counts.hint = 1,
        }
        let statement = words_statement(&format, &counts, words);
        let refused = frame_of(&statement, &format);
        assert!(
            matches!(&refused, Err(crate::Error::InvalidTableCounts(why))
                if why.contains(&format!("takes no {table} call yet: no {table} table"))),
            "{table}: {:?}",
            refused.err()
        );
        let control = frame_with_chips(&statement, &format);
        assert!(
            matches!(&control, Err(e) if !e.to_string().contains("call yet")),
            "{table}: without the refusal it is refused by another check: {:?}",
            control.err()
        );
        assert!(block_whir::chip_tables(&counts, words).is_err(), "{table}");
    }
    let mut counts = chip_free.clone();
    counts.copy = 2;
    counts.keccak = 1;
    counts.keccak_rnd = 1;
    counts.ecrec = 1;
    counts.ecdas = 1;
    let mut words = CPU_WORD_TABLES;
    words[6] = 1;
    assert!(block_whir::chip_tables(&counts, words).is_ok());
    let statement = words_statement(&format, &counts, words);
    frame_of(&statement, &format).expect("the word format's chip tables frame");
}

/// The CPU's memory dispatch (`cpu.rs`' MEMORY send) carries the address as
/// `res`'s two words, and every row sends `IS_HALF` on each of `res`'s four
/// halves at multiplicity one: the address is an integer below `2^64` by
/// halves, its low word below `2^32`.
fn check_cpu_address_halves(interactions: &[BusInteraction]) -> Result<(), String> {
    use crate::tables::cpu::cols;
    let dispatch: Vec<&BusInteraction> = interactions
        .iter()
        .filter(|bi| bi.bus_id == u64::from(BusId::MemoryOp))
        .collect();
    let [dispatch] = dispatch.as_slice() else {
        return Err(format!("{} memory dispatches", dispatch.len()));
    };
    if !dispatch.is_sender
        || dispatch.values.get(2)
            != Some(&BusValue::Packed {
                start_column: cols::RES_0,
                packing: Packing::DWordHL,
            })
    {
        return Err("the dispatch's address is not res's two words".to_string());
    }
    for res in cols::RES {
        let held = interactions.iter().any(|bi| {
            bi.is_sender
                && bi.bus_id == u64::from(BusId::IsHalfword)
                && bi.multiplicity == Multiplicity::One
                && bi.values == vec![column(res)]
        });
        if !held {
            return Err(format!("res column {res} has no IS_HALF at one"));
        }
    }
    Ok(())
}

/// ★ The CPU range-checks the address it dispatches: `IS_HALF` at one on each half of `res`, the dispatch's address
/// `res`'s two words. The word tables take that address's low word as an
/// integer below `2^32` (their one-hot is forced to the address's offset by
/// PAGE_W's keys, which hold the address to a key range of their own as well).
/// Pinned on the AIRs the verifier builds; each of the four checks taken out
/// (a mutant) fails the pin.
#[test]
fn the_cpu_dispatches_a_range_checked_address() {
    use crate::tables::cpu;
    let interactions = cpu::bus_interactions(0);
    check_cpu_address_halves(&interactions).expect("the CPU's address halves");
    for res in cpu::cols::RES {
        let mutant: Vec<BusInteraction> = interactions
            .iter()
            .filter(|bi| {
                !(bi.bus_id == u64::from(BusId::IsHalfword) && bi.values == vec![column(res)])
            })
            .cloned()
            .collect();
        assert!(
            check_cpu_address_halves(&mutant).is_err(),
            "res {res} unchecked"
        );
    }
    // The CPU tables of a word-format frame are those.
    let format = block_whir::BlockFormat::pinned().with_page_run(0);
    let frame = frame_of(
        &words_statement(&format, &chip_free_counts(), CPU_WORD_TABLES),
        &format,
    )
    .expect("the frame");
    let cpus: Vec<_> = frame
        .airs
        .air_refs()
        .into_iter()
        .filter(|air| air.name().starts_with("CPU["))
        .collect();
    assert!(!cpus.is_empty());
    for air in cpus {
        check_cpu_address_halves(air.bus_interactions())
            .unwrap_or_else(|e| panic!("{}: {e}", air.name()));
    }
}

/// ★ The census refuses each mutant it exists for, and passes the honest
/// tables: on PAGE_W, a main `OFFSET`, a packed key, a key whose base is not
/// two 32-bit words, a private initial half held by no `IS_HALF`; on MEMW_W, a
/// packed address (dropped or five values), an unequal pair, a step without
/// its `−1`, an untagged message, a limb unranged, a sink receive, a message
/// whose words are not its pair's (old or new), multiplicities that are not
/// bits one by one (MEMW_W without constraint 0), a `Memw` receive; on the
/// stand-in chips, a free pointer, an address that is not a register's value,
/// a message timestamp or multiplicity that is not its call's, a written word
/// not range-checked.
#[test]
fn the_census_refuses_each_mutant() {
    let page = page_w::bus_interactions(0, false).expect("aligned");
    assert!(census_table("PAGE_W:0x0", &page, page_w::NUM_PREPROCESSED_COLS).is_ok());
    assert!(
        census_table("PAGE_W:0x0", &page, 0).is_err(),
        "OFFSET not preprocessed"
    );
    assert!(
        census_table("PAGE_W:0x0", &packed(page.clone()), 1).is_err(),
        "packed"
    );
    let stack = page_w::bus_interactions(STACK_BASE, false).expect("aligned");
    assert!(census_table("PAGE_W:stack", &stack, page_w::NUM_PREPROCESSED_COLS).is_ok());
    assert!(
        census_table(
            "PAGE_W:stack",
            &packed_five(stack),
            page_w::NUM_PREPROCESSED_COLS
        )
        .is_err(),
        "a packed key of five values"
    );
    let private = page_w::bus_interactions(INPUT_BASE, true).expect("aligned");
    assert!(census_table("PAGE_W:input", &private, 1).is_ok());
    for k in 0..4 {
        // The half's IS_HALF moved to the next half: `INIT_k` held by none.
        let mut mutant = private.clone();
        mutant[2 + k].values = vec![column(pw::INIT[(k + 1) % 4])];
        assert!(
            census_table("PAGE_W:input", &mutant, 1).is_err(),
            "INIT_{k} unheld"
        );
    }

    let memw = memw_w::bus_interactions();
    assert!(census_table("MEMW_W", &memw, 0).is_ok());
    let mut old_elsewhere = memw.clone();
    old_elsewhere[5].values[4] = column(mw::NEW_LO);
    old_elsewhere[5].values[5] = column(mw::NEW_HI);
    let mut produces_old = memw.clone();
    produces_old[3].values[3] = column(mw::OLD_LO);
    produces_old[3].values[4] = column(mw::OLD_HI);
    for (what, mutant) in [
        ("packed", packed(memw.clone())),
        ("packed, five values", packed_five(memw.clone())),
        ("unequal pair", memw_w_unequal_pair()),
        ("no −1", memw_w_without_the_minus_one()),
        ("untagged", memw_w_untagged()),
        ("a sink", memw_w_with_a_sink()),
        ("an access's old word elsewhere", old_elsewhere),
        ("a produced token carrying the old word", produces_old),
        ("a Memw receive", memw_w_receiving_memw()),
    ] {
        assert!(census_table("MEMW_W", &mutant, 0).is_err(), "{what}");
    }
    // The limbs' IS_HALF taken out.
    let mut unranged = memw.clone();
    unranged.remove(1);
    assert!(
        census_table("MEMW_W", &unranged, 0).is_err(),
        "a limb unranged"
    );
    // Constraint 0 reading zero: `(MU_WRITE, MU_ACCESS) = (−1, 1)` breaks
    // nothing, the converter row of `a_message_converter_row_is_refused_by_its_write_bit`.
    assert!(
        census_table_with(
            "MEMW_W",
            &memw,
            0,
            Some((memw_w_constraints_without_bit0, mw::NUM_COLUMNS))
        )
        .is_err(),
        "a converter row"
    );

    // The stand-ins: their address is x12's value plus 0 or 8, their messages
    // their call's, a writer's words checked.
    for kind in [MessageKind::Write, MessageKind::Access] {
        let chip = chip_interactions(kind);
        assert!(census_table("CHIP", &chip, 0).is_ok(), "{kind:?}");
        // The register read dropped: the pointer is a free column.
        let free: Vec<_> = chip.iter().skip(1).cloned().collect();
        assert!(
            census_table("CHIP", &free, 0).is_err(),
            "{kind:?} free pointer"
        );
        let mutants = [
            (
                "the address its timestamp column",
                chip_with(kind, |bi| {
                    bi.values[1] = column(chip::TS);
                }),
            ),
            ("a free message timestamp", chip_with_free_message_ts(kind)),
            (
                "a message timestamp 3 after its call's",
                chip_with(kind, |bi| {
                    bi.values[3] =
                        BusValue::linear(vec![term(1, chip::TS), LinearTerm::Constant(3)]);
                }),
            ),
            (
                "a free message multiplicity",
                chip_with(kind, |bi| {
                    bi.multiplicity = Multiplicity::Column(chip::NUM_COLUMNS);
                }),
            ),
        ];
        for (what, mutant) in mutants {
            assert!(
                census_table("CHIP", &mutant, 0).is_err(),
                "{kind:?}: {what}"
            );
        }
        // No constraint holds the multiplicity to a bit.
        assert!(
            census_table_with("CHIP", &chip, 0, None).is_err(),
            "{kind:?}: an unconstrained multiplicity"
        );
    }
    // The CPU's word tables: honest, then a key off the dispatch (the offset
    // added, the second word 16 on, the high word another column), a dispatch
    // whose timestamp high word is a column, a byte left out of its pair, a
    // one-hot column no constraint holds to a bit.
    use super::{mem_load2w, mem_load8, mem_loadw};
    for (name, table) in [
        ("MEM_LOAD8[0]", mem_load8::bus_interactions()),
        ("MEM_LOADW[0]", mem_loadw::bus_interactions()),
        ("MEM_LOAD2W[0]", mem_load2w::bus_interactions()),
    ] {
        assert!(census_table(name, &table, 0).is_ok(), "{name}");
    }
    let flip_offset = |interactions: Vec<BusInteraction>| -> Vec<BusInteraction> {
        interactions
            .into_iter()
            .map(|mut bi| {
                if bi.bus_id == u64::from(BusId::MemWord)
                    && let BusValue::Linear(terms) = &mut bi.values[0]
                {
                    for t in terms.iter_mut() {
                        if let LinearTerm::Column { coefficient, .. } = t
                            && *coefficient < 0
                        {
                            *coefficient = -*coefficient;
                        }
                    }
                }
                bi
            })
            .collect()
    };
    assert!(
        census_table(
            "MEM_LOADW[0]",
            &flip_offset(mem_loadw::bus_interactions()),
            0
        )
        .is_err(),
        "the offset added"
    );
    let mut sixteen = mem_load2w::bus_interactions();
    for bi in &mut sixteen[4..8] {
        if bi.bus_id == u64::from(BusId::MemWord)
            && let BusValue::Linear(terms) = &mut bi.values[0]
        {
            for t in terms.iter_mut() {
                if let LinearTerm::Constant(c) = t {
                    *c = 16;
                }
            }
        }
    }
    assert!(
        census_table("MEM_LOAD2W[0]", &sixteen, 0).is_err(),
        "the second word 16 on"
    );
    let mut high = mem_load8::bus_interactions();
    for bi in &mut high {
        if bi.bus_id == u64::from(BusId::MemWord) {
            bi.values[1] = column(super::mem_load8::cols::LO);
        }
    }
    assert!(
        census_table("MEM_LOAD8[0]", &high, 0).is_err(),
        "a high word not the dispatch's"
    );
    let mut ts_hi = mem_load8::bus_interactions();
    let dispatch = ts_hi.len() - 1;
    ts_hi[dispatch].values[1] = column(super::mem_load8::cols::HI);
    assert!(
        census_table("MEM_LOAD8[0]", &ts_hi, 0).is_err(),
        "a timestamp high word"
    );
    let unpaired: Vec<BusInteraction> = mem_loadw::bus_interactions()
        .into_iter()
        .filter(|bi| {
            !(bi.bus_id == u64::from(BusId::AreBytes)
                && bi.values[0] == column(super::mem_loadw::cols::BYTES[2]))
        })
        .collect();
    assert!(
        census_table("MEM_LOADW[0]", &unpaired, 0).is_err(),
        "a byte unpaired"
    );
    fn loadw_without_off3_bit(row: &[FE]) -> Vec<FE> {
        let mut v = loadw_constraints(row);
        v[3] = FE::zero();
        // The sum `Σ OFF = MU` alone would still catch `OFF_3 = 2`: take it out
        // too, so only the bits hold the one-hot.
        v[8] = FE::zero();
        v
    }
    assert!(
        census_table_with(
            "MEM_LOADW[0]",
            &mem_loadw::bus_interactions(),
            0,
            Some((loadw_without_off3_bit, super::mem_loadw::cols::NUM_COLUMNS))
        )
        .is_err(),
        "a one-hot column no constraint holds"
    );

    // A writer whose written words are not range-checked.
    let unchecked: Vec<_> = chip_interactions(MessageKind::Write)
        .into_iter()
        .filter(|bi| bi.bus_id != u64::from(BusId::IsHalfword))
        .collect();
    assert!(
        census_table("CHIP", &unchecked, 0).is_err(),
        "an unchecked written word"
    );
    // A reader whose new word is not its old one: a write, unchecked.
    let reader_writes = chip_with(MessageKind::Access, |bi| {
        bi.values[6] = column(chip::PTR_LO);
    });
    assert!(
        census_table("CHIP", &reader_writes, 0).is_err(),
        "an access writing an unchecked word"
    );
}

// ---- the format ----

/// ★ The word memory format passes the format check (the verifier frames a
/// statement under it); the fused pair is `[0, 0]`; its statement words are its
/// form word and each word family's count.
#[test]
fn the_word_format_is_checked_and_states_its_words() {
    let in_row = block_whir::BlockFormat::production().with_page_run(0);
    assert!(block_whir::check_memory_format(&in_row).is_ok());
    assert!(block_whir::fused_tables([0, 0]).is_ok());
    for stated in [[1, 0], [0, 1]] {
        assert!(block_whir::fused_tables(stated).is_err());
    }
    // Its statement words: its form word, then each family's count, then
    // the call tables' word and their number (none here).
    assert_eq!(
        block_whir::fused_statement_words([1, 2, 3, 4, 5, 6, 7], &[]),
        vec![
            block_whir::WORD_MEMORY_WORD,
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            crate::call_tables::CALL_TABLES_WORD,
            0
        ]
    );
}

/// ★ Under the word format every table it retires is refused by count:
/// LOAD, STORE, MEMW, MEMW_A ([`block_whir::retired_tables`]), MEM_LOAD,
/// MEM_STORE ([`block_whir::fused_tables`]).
fn the_word_format_refuses_every_retired_table() {
    let zero = zero_counts();
    assert!(block_whir::retired_tables(&zero).is_ok());
    assert!(block_whir::fused_tables([0, 0]).is_ok());
    let each: [(&str, crate::TableCounts, [u64; 2]); 6] = [
        (
            "LOAD",
            crate::TableCounts {
                load: 1,
                ..zero.clone()
            },
            [0, 0],
        ),
        (
            "STORE",
            crate::TableCounts {
                store: 1,
                ..zero.clone()
            },
            [0, 0],
        ),
        (
            "MEMW",
            crate::TableCounts {
                memw: 1,
                ..zero.clone()
            },
            [0, 0],
        ),
        (
            "MEMW_A",
            crate::TableCounts {
                memw_aligned: 1,
                ..zero.clone()
            },
            [0, 0],
        ),
        ("MEM_LOAD", zero.clone(), [1, 0]),
        ("MEM_STORE", zero.clone(), [0, 1]),
    ];
    for (table, counts, fused) in each {
        let refused =
            block_whir::retired_tables(&counts).and_then(|()| block_whir::fused_tables(fused));
        let named = if fused == [0, 0] {
            format!("no {table} table")
        } else {
            format!("the word memory format states no fused table, not {fused:?}")
        };
        assert!(
            matches!(&refused, Err(crate::Error::InvalidTableCounts(why)) if why.contains(&named)),
            "{table}: {refused:?}"
        );
    }
}

/// ★ A PAGE_W table is held to its one height: a taller
/// one would mint the next page's words a second time.
#[test]
fn a_page_w_table_is_held_to_its_height() {
    let n = page_w::NUM_VARS as u8;
    assert!(block_whir::check_page_w_heights([("PAGE_W:0x0", n), ("CPU[0]", 20)]).is_ok());
    for bad in [n - 1, n + 1] {
        assert!(block_whir::check_page_w_heights([("PAGE_W:0x40000", bad)]).is_err());
    }
    // PAGE is not PAGE_W.
    assert!(block_whir::check_page_w_heights([("PAGE:0x0", 18)]).is_ok());
}

/// Whether `interactions` touch either word bus.
fn on_word_buses(interactions: &[BusInteraction]) -> bool {
    interactions.iter().any(|bi| {
        bi.bus_id == u64::from(BusId::MemWord)
            || bi.bus_id == u64::from(BusId::MemWordMsg)
            || bi.bus_id == u64::from(BusId::CopyWordNext)
    })
}

/// ★ Buses 40, 41 and 42 are the word tables' alone: `BusId` is the one
/// registry of bus ids, the three ids decode to the word buses (the tokens,
/// the chips' messages, COPY_W's chain), and no table of the recursion's
/// programs (every hasher's AIR set) touches them.
#[test]
fn no_other_table_or_program_uses_the_word_buses() {
    assert_eq!(BusId::try_from(40u64), Ok(BusId::MemWord));
    assert_eq!(BusId::try_from(41u64), Ok(BusId::MemWordMsg));
    assert_eq!(BusId::try_from(42u64), Ok(BusId::CopyWordNext));
    assert_eq!(u64::from(BusId::MemWord), 40);
    assert_eq!(u64::from(BusId::MemWordMsg), 41);
    assert_eq!(u64::from(BusId::CopyWordNext), 42);
    let opts = ProofOptions::default_test_options();
    let airs = crate::lfm::wlfm::whir_lfm_airs(&opts);
    for air in airs.air_refs() {
        assert!(
            !on_word_buses(air.bus_interactions()),
            "{} touches a word bus",
            air.name()
        );
    }
}

/// ★ The census refuses a CPU store whose new word nothing holds (rule c13):
/// MEM_STORE8 without the `IS_HALF` on its new word's halves, and MEM_STOREW
/// without the identities that fix its new halves; the honest tables pass. And
/// it refuses, in a word-format set, a table receiving a byte message that is
/// not a register's, and a table other than the CPU sending the memory
/// dispatch (rules c14, c15); the honest set's tables pass.
#[test]
fn the_census_holds_a_stores_new_word_and_the_sets_byte_messages() {
    use super::{mem_store8, mem_storew};
    let store8 = mem_store8::bus_interactions();
    assert!(census_table("MEM_STORE8[0]", &store8, 0).is_ok());
    let unchecked: Vec<BusInteraction> = store8
        .iter()
        .filter(|bi| {
            !(bi.bus_id == u64::from(BusId::IsHalfword)
                && mem_store8::cols::NEW
                    .iter()
                    .any(|&c| bi.values == vec![column(c)]))
        })
        .cloned()
        .collect();
    assert_eq!(unchecked.len(), store8.len() - 4);
    let refused = census_table("MEM_STORE8[0]", &unchecked, 0);
    assert!(
        matches!(&refused, Err(why) if why.contains("nothing holds")),
        "{refused:?}"
    );
    let storew = mem_storew::bus_interactions();
    assert!(census_table("MEM_STOREW[0]", &storew, 0).is_ok());
    fn storew_without_new_halves(row: &[FE]) -> Vec<FE> {
        let mut v = storew_constraints(row);
        let probe = |col: usize| {
            let mut r = vec![FE::zero(); super::mem_storew::cols::NUM_COLUMNS];
            r[col] = FE::one();
            storew_constraints(&r)
        };
        for col in [
            super::mem_storew::cols::NEW_LO,
            super::mem_storew::cols::NEW_HI,
        ] {
            for (k, x) in probe(col).iter().enumerate() {
                if *x != FE::zero() {
                    v[k] = FE::zero();
                }
            }
        }
        v
    }
    let refused = census_table_with(
        "MEM_STOREW[0]",
        &storew,
        0,
        Some((
            storew_without_new_halves as Eval,
            super::mem_storew::cols::NUM_COLUMNS,
        )),
    );
    assert!(
        matches!(&refused, Err(why) if why.contains("nothing holds")),
        "{refused:?}"
    );
    // c14, c15 on the honest set and on two stand-ins.
    word_format_census().unwrap_or_else(|e| panic!("{e}"));
    // A write's 16 values and a read's 24, the flag a column (any message)
    // or the constant 1 (a register's).
    let message = |flag: BusValue, read: bool| {
        let mut values: Vec<BusValue> = (0..16).map(column).collect();
        values[0] = flag;
        if read {
            let mut old: Vec<BusValue> = (16..24).map(column).collect();
            old.extend(values);
            values = old;
        }
        vec![BusInteraction::receiver(
            BusId::Memw,
            Multiplicity::One,
            values,
        )]
    };
    for read in [false, true] {
        let refused = check_set_member("MEMW_LIKE[0]", &message(column(30), read));
        assert!(
            matches!(&refused, Err(why) if why.contains("not a register's")),
            "read {read}: {refused:?}"
        );
        let refused = check_set_member("MEMW_LIKE[0]", &message(BusValue::constant(0), read));
        assert!(refused.is_err(), "read {read}: a RAM message");
        assert!(
            check_set_member("MEMW_R[0]", &message(BusValue::constant(1), read)).is_ok(),
            "read {read}: a register's"
        );
    }
    let dispatch = vec![BusInteraction::sender(
        BusId::MemoryOp,
        Multiplicity::One,
        vec![column(0)],
    )];
    assert!(check_set_member("CPU[0]", &dispatch).is_ok());
    let refused = check_set_member("CPU32[0]", &dispatch);
    assert!(
        matches!(&refused, Err(why) if why.contains("memory dispatch")),
        "{refused:?}"
    );
}

/// ★ The block tree plans word-format blocks, and refuses a statement it
/// cannot check by an error, never a panic: this word-format statement, which
/// the verifier frames, states its fixed tables at 2^2 rows where their
/// preprocessed columns are taller, and the tree's plan refuses it naming a
/// table whose route's or prepared columns are not its stated height (its
/// leaves would otherwise assert while emitting).
fn the_block_tree_refuses_a_word_block_with_a_fixed_table_off_its_height() {
    let format = block_whir::BlockFormat {
        b3_rounds: block_whir::B3Rounds::WHIR3,
        ..block_whir::BlockFormat::production().with_page_run(0)
    };
    let statement = words_statement(&format, &chip_free_counts(), CPU_WORD_TABLES);
    frame_of(&statement, &format).expect("the verifier frames it");
    let elf = crate::test_utils::asm_elf_bytes("all_instructions_64");
    let refused = crate::lfm::whir_block::WhirBlockPlan::derive(
        &elf,
        &ProofOptions::default_test_options(),
        &format,
        statement.view(),
        None,
    );
    assert!(
        matches!(&refused, Err(why) if why.contains("states 2^2 rows and its")
            && why.contains("columns are")),
        "{:?}",
        refused.err()
    );
}

/// ★ Rule c13 ties a CPU table's dispatch to its token words and checks
/// every byte a store places, read on an honest access row (every other rule
/// passes these mutants; each is refused by c13 alone, or by c12 for the
/// three-byte halves):
/// - MEM_STOREW without either `VALUE` pair, MEM_STORE2W without any one of
///   its four: a register byte placed unchecked;
/// - MEM_STOREW whose new-half identities hold only off a store row
///   (`NEW·(1 − MU)`): its new word free on the row that writes it;
/// - MEM_STORE8 whose dispatch carries the old word as the stored value, and
///   MEM_STOREW whose dispatch carries columns its identity does not read;
/// - MEM_LOAD8 whose dispatched result is two other columns;
/// - MEM_LOADW whose token halves are three-byte sums with no pair.
#[test]
fn the_census_ties_each_dispatch_to_its_words_and_checks_every_placed_byte() {
    use super::{mem_load8, mem_loadw, mem_store2w, mem_store8, mem_storew};
    let refused_with = |verdict: Result<(), String>, why: &str| {
        assert!(
            matches!(&verdict, Err(e) if e.contains(why)),
            "want {why:?}: {verdict:?}"
        );
    };
    for (name, honest, value) in [
        (
            "MEM_STOREW[0]",
            mem_storew::bus_interactions(),
            mem_storew::cols::VALUE.to_vec(),
        ),
        (
            "MEM_STORE2W[0]",
            mem_store2w::bus_interactions(),
            mem_store2w::cols::VALUE.to_vec(),
        ),
    ] {
        census_table(name, &honest, 0).unwrap_or_else(|e| panic!("{e}"));
        let pairs: Vec<usize> = honest
            .iter()
            .enumerate()
            .filter(|(_, bi)| {
                bi.bus_id == u64::from(BusId::AreBytes)
                    && value.iter().any(|&c| bi.values[0] == column(c))
            })
            .map(|(i, _)| i)
            .collect();
        assert_eq!(pairs.len(), value.len() / 2, "{name}");
        for i in pairs {
            let mut mutant = honest.clone();
            mutant.remove(i);
            refused_with(census_table(name, &mutant, 0), "which no lookup checks");
        }
    }
    // New halves held only off a store row.
    fn storew_free_on_a_store_row(row: &[FE]) -> Vec<FE> {
        let mut v = storew_constraints(row);
        let off = FE::one() - row[super::mem_storew::cols::MU];
        v[15] = row[super::mem_storew::cols::NEW_LO] * off;
        v[16] = row[super::mem_storew::cols::NEW_HI] * off;
        v
    }
    refused_with(
        census_table_with(
            "MEM_STOREW[0]",
            &mem_storew::bus_interactions(),
            0,
            Some((
                storew_free_on_a_store_row as Eval,
                super::mem_storew::cols::NUM_COLUMNS,
            )),
        ),
        "nothing holds on a store row",
    );
    let dispatch_of = |interactions: &[BusInteraction]| {
        interactions
            .iter()
            .position(|bi| bi.bus_id == u64::from(BusId::MemoryOp))
            .expect("the dispatch")
    };
    // A store whose dispatch is not its word.
    let mut store8 = mem_store8::bus_interactions();
    let d = dispatch_of(&store8);
    store8[d].values[4] = column(mem_store8::cols::OLD_LO);
    store8[d].values[5] = column(mem_store8::cols::OLD_HI);
    refused_with(
        census_table("MEM_STORE8[0]", &store8, 0),
        "dispatched value is its old word's",
    );
    let mut storew = mem_storew::bus_interactions();
    let d = dispatch_of(&storew);
    storew[d].values[4] = column(mem_storew::cols::STEP_0);
    storew[d].values[5] = column(mem_storew::cols::STEP_1);
    refused_with(
        census_table("MEM_STOREW[0]", &storew, 0),
        "reads nothing of its dispatched value",
    );
    // A load whose dispatch is not its word.
    let mut load8 = mem_load8::bus_interactions();
    let d = dispatch_of(&load8);
    load8[d].values[7] = column(mem_load8::cols::STEP_0);
    load8[d].values[8] = column(mem_load8::cols::STEP_1);
    refused_with(
        census_table("MEM_LOAD8[0]", &load8, 0),
        "no constraint fixes",
    );
    // Token halves of three bytes, no pair.
    let cut: Vec<BusInteraction> = mem_loadw::bus_interactions()
        .into_iter()
        .filter(|bi| bi.bus_id != u64::from(BusId::AreBytes))
        .map(|mut bi| {
            if bi.bus_id == u64::from(BusId::MemWord) {
                for v in bi.values.iter_mut().skip(3) {
                    if let BusValue::Linear(terms) = v
                        && terms.len() == 4
                    {
                        terms.pop();
                    }
                }
            }
            bi
        })
        .collect();
    refused_with(
        census_table("MEM_LOADW[0]", &cut, 0),
        "not each in a checked pair",
    );
}

/// ★ In a word-format frame that states no chip's table, under both register
/// formats, the CPU's syscall send has one receiver: HALT's, at the constant
/// 93. No table sends a RAM byte message, every `Memw` receive is a
/// register's, and nothing touches the output bus. So a run with a syscall
/// other than the halt, stated without the chip's tables, leaves its call on
/// the syscall bus: a forger can rebuild the call's other traces, not the
/// CPU's send, whose `ECALL` flag is DECODE's
/// (`word_walk_tests::a_run_that_commits_stated_without_its_copy_tables_leaves_its_calls_on_the_syscall_bus`).
#[test]
fn the_chip_free_word_frame_has_one_syscall_receiver() {
    let format = block_whir::BlockFormat::pinned().with_page_run(0);
    let frame = frame_of(
        &words_statement(&format, &chip_free_counts(), CPU_WORD_TABLES),
        &format,
    )
    .expect("the chip-free statement frames");
    let mut ecall = Vec::new();
    let mut ram_byte_senders = BTreeSet::new();
    let mut memw_receives = Vec::new();
    let mut commit = Vec::new();
    for air in frame.airs.air_refs() {
        let family = air.name().split('[').next().unwrap_or("").to_string();
        for bi in air.bus_interactions() {
            let at = |fill: u64| -> Vec<u64> {
                bi.values
                    .iter()
                    .flat_map(|v| v.combine_from(|_| FE::from(fill)))
                    .map(|x: FE| x.canonical_u64())
                    .collect()
            };
            let (zero, one) = (at(0), at(1));
            // A position's constant, if it does not move with the columns.
            let constant = |k: usize| (zero.get(k) == one.get(k)).then(|| zero[k]);
            if bi.bus_id == u64::from(BusId::Ecall) {
                let constants: Vec<Option<u64>> = (0..zero.len()).map(constant).collect();
                ecall.push((family.clone(), bi.is_sender, constants));
            }
            if bi.bus_id == u64::from(BusId::Memw) {
                // The register flag: a read's ninth value, a write's first.
                let flag = if zero.len() == 24 { 8 } else { 0 };
                if bi.is_sender {
                    if constant(flag) != Some(1) {
                        ram_byte_senders.insert(family.clone());
                    }
                } else {
                    memw_receives.push((family.clone(), constant(flag)));
                }
            }
            if bi.bus_id == u64::from(BusId::Commit) {
                commit.push(family.clone());
            }
        }
    }
    let receivers: Vec<_> = ecall.iter().filter(|e| !e.1).collect();
    assert_eq!(receivers.len(), 1, "one Ecall receiver: {ecall:?}");
    assert_eq!(receivers[0].0, "HALT");
    assert!(
        receivers[0].2.contains(&Some(93)),
        "HALT's receive carries the constant 93"
    );
    assert!(
        ecall.iter().filter(|e| e.1).all(|e| e.0 == "CPU"),
        "the CPU alone sends a syscall"
    );
    assert!(ram_byte_senders.is_empty(), "{ram_byte_senders:?}");
    assert!(
        memw_receives.iter().all(|(_, flag)| *flag == Some(1)),
        "every Memw receive a register's: {memw_receives:?}"
    );
    assert!(commit.is_empty(), "{commit:?}");
}

/// ★ The chip rule reads exactly the chips the word format takes no call of
/// yet: each table count set alone to 1 is refused by `chip_tables`
/// under the word format if and only if it is IS_WH's, BLAKE3's, ECSM's or
/// HINT's (`chip_counts` names every count, so a count added later is placed
/// there before the verifier builds).
#[test]
fn the_chip_rule_reads_exactly_the_chips_the_word_format_does_not_take() {
    type Set = fn(&mut crate::TableCounts);
    let counts: [(&str, Set); 23] = [
        ("cpu", |c| c.cpu = 1),
        ("lt", |c| c.lt = 1),
        ("memw", |c| c.memw = 1),
        ("memw_aligned", |c| c.memw_aligned = 1),
        ("load", |c| c.load = 1),
        ("mul", |c| c.mul = 1),
        ("dvrm", |c| c.dvrm = 1),
        ("shift", |c| c.shift = 1),
        ("branch", |c| c.branch = 1),
        ("memw_register", |c| c.memw_register = 1),
        ("eq", |c| c.eq = 1),
        ("bytewise", |c| c.bytewise = 1),
        ("store", |c| c.store = 1),
        ("cpu32", |c| c.cpu32 = 1),
        ("keccak", |c| c.keccak = 1),
        ("keccak_rnd", |c| c.keccak_rnd = 1),
        ("ecsm", |c| c.ecsm = 1),
        ("ecdas", |c| c.ecdas = 1),
        ("hint", |c| c.hint = 1),
        ("copy", |c| c.copy = 1),
        ("blake3", |c| c.blake3 = 1),
        ("is_wh", |c| c.is_wh = 1),
        ("ecrec", |c| c.ecrec = 1),
    ];
    let refused: BTreeSet<&str> = counts
        .iter()
        .filter(|(_, set)| {
            let mut c = zero_counts();
            set(&mut c);
            block_whir::chip_tables(&c, [0; 7]).is_err()
        })
        .map(|(name, _)| *name)
        .collect();
    assert_eq!(refused, BTreeSet::from(["blake3", "ecsm", "hint", "is_wh"]));
}

/// ★ A statement stating COPY, KECCAK and ECREC tables with the MEMW_A table
/// their byte messages needed is refused by the word format's verifier (it
/// retires MEMW_A), by name. With both rules taken out (a control mutant) it
/// is still refused, later and by another check: no AIR set builds a MEMW_A
/// table any more, so the stated tables no longer line up with the frame's.
fn a_chip_statement_is_refused_across_the_word_format() {
    let words = block_whir::BlockFormat::pinned().with_page_run(0);
    let mut theirs = words_counts();
    theirs.copy = 2;
    theirs.memw_aligned = 1;
    let statement = words_statement(&words, &theirs, CPU_WORD_TABLES);
    let refused = frame_of(&statement, &words);
    assert!(
        matches!(&refused, Err(crate::Error::InvalidTableCounts(why)) if why.contains("states no MEMW_A table")),
        "{:?}",
        refused.err()
    );
    block_whir::RETIRED_COUNTS_UNCHECKED.with(|c| c.set(true));
    block_whir::CHIP_COUNTS_UNCHECKED.with(|c| c.set(true));
    let control = frame_of(&statement, &words);
    block_whir::CHIP_COUNTS_UNCHECKED.with(|c| c.set(false));
    block_whir::RETIRED_COUNTS_UNCHECKED.with(|c| c.set(false));
    assert!(
        matches!(&control, Err(e) if !e.to_string().contains("states no MEMW_A table")),
        "control: {:?}",
        control.err()
    );
}

fn load2w_without_carry_bit(row: &[FE]) -> Vec<FE> {
    let mut v = load2w_constraints(row);
    v[33] = FE::zero();
    v
}
fn load2w_without_carry_tie(row: &[FE]) -> Vec<FE> {
    let mut v = load2w_constraints(row);
    v[34] = FE::zero();
    v
}
fn store2w_without_carry_bit(row: &[FE]) -> Vec<FE> {
    let mut v = store2w_constraints(row);
    v[21] = FE::zero();
    v
}
fn store2w_without_carry_tie(row: &[FE]) -> Vec<FE> {
    let mut v = store2w_constraints(row);
    v[22] = FE::zero();
    v
}

/// The second word's tokens of a two-word table's `interactions` (the pair
/// whose key's low element adds 8) with `edit` applied to each key.
fn edit_second_key(
    interactions: &[BusInteraction],
    mut edit: impl FnMut(&mut [BusValue]),
) -> Vec<BusInteraction> {
    let mut out = interactions.to_vec();
    let mut edited = 0;
    for bi in &mut out {
        if bi.bus_id == u64::from(BusId::MemWord)
            && form(&bi.values[0]).is_ok_and(|f| f.get(&None) == Some(&8))
        {
            edit(&mut bi.values[..2]);
            edited += 1;
        }
    }
    assert_eq!(edited, 2, "the second word's two tokens");
    out
}

/// ★ Rule c18 on the two-word tables' carried keys. The honest MEM_LOAD2W and
/// MEM_STORE2W pass; each mutant is refused:
/// - the carry at `−2^31` in the low element, or at 2 in the high element (no
///   carry: a column scaled past `2^16`, a high word of two columns);
/// - the carry on the first word's key too (a carry not the second word's);
/// - `MU` as the carry (the column is not 0 on an access off the last word);
/// - the table without the carry's bit (its value at 2 on the last word breaks
///   nothing) or without the last-word tie (1 off the last word breaks
///   nothing), or with no constraints at all.
#[test]
fn the_census_holds_a_carry_to_the_last_word() {
    use super::{mem_load2w, mem_store2w};
    // (name, interactions, CARRY, MU, the table without its bit and its tie).
    type CarriedTable = (&'static str, Vec<BusInteraction>, usize, usize, [Eval; 2]);
    let tables: [CarriedTable; 2] = [
        (
            "MEM_LOAD2W[0]",
            mem_load2w::bus_interactions(),
            mem_load2w::cols::CARRY,
            mem_load2w::cols::MU,
            [load2w_without_carry_bit, load2w_without_carry_tie],
        ),
        (
            "MEM_STORE2W[0]",
            mem_store2w::bus_interactions(),
            mem_store2w::cols::CARRY,
            mem_store2w::cols::MU,
            [store2w_without_carry_bit, store2w_without_carry_tie],
        ),
    ];
    for (name, honest, carry, mu, mutants) in tables {
        assert!(census_table(name, &honest, 0).is_ok(), "{name}");
        let (_, width) = evaluator(name).expect("a CPU word table");
        let rescale = |lo_by: i64, hi_by: i64| {
            edit_second_key(&honest, |key| {
                for (v, by) in key.iter_mut().zip([lo_by, hi_by]) {
                    if let BusValue::Linear(terms) = v {
                        for t in terms.iter_mut() {
                            if let LinearTerm::Column {
                                coefficient,
                                column,
                            } = t
                                && *column == carry
                            {
                                *coefficient = by;
                            }
                        }
                    }
                }
            })
        };
        for (what, mutant) in [
            ("the carry at −2^31", rescale(-(1 << 31), 1)),
            ("the carry at 2 in the high word", rescale(-(1 << 32), 2)),
        ] {
            let got = census_table(name, &mutant, 0);
            assert!(got.is_err(), "{name}: {what}");
        }
        // The first word's key carried too.
        let mut first = honest.clone();
        for bi in &mut first {
            if bi.bus_id == u64::from(BusId::MemWord)
                && form(&bi.values[0]).is_ok_and(|f| !f.contains_key(&None))
            {
                if let BusValue::Linear(terms) = &mut bi.values[0] {
                    terms.push(term(-(1 << 32), carry));
                }
                bi.values[1] = BusValue::linear(vec![
                    term(
                        1,
                        columns(&form(&bi.values[1]).unwrap())
                            .into_iter()
                            .next()
                            .unwrap(),
                    ),
                    term(1, carry),
                ]);
            }
        }
        assert!(
            census_table(name, &first, 0).is_err(),
            "{name}: a carry on the first word"
        );
        // MU in the carry's place.
        let moved = edit_second_key(&honest, |key| {
            for v in key.iter_mut() {
                if let BusValue::Linear(terms) = v {
                    for t in terms.iter_mut() {
                        if let LinearTerm::Column { column, .. } = t
                            && *column == carry
                        {
                            *column = mu;
                        }
                    }
                }
            }
        });
        assert!(
            census_table(name, &moved, 0).is_err(),
            "{name}: MU as the carry"
        );
        for (eval, what) in mutants.into_iter().zip(["the bit", "the tie"]) {
            assert!(
                census_table_with(name, &honest, 0, Some((eval, width))).is_err(),
                "{name}: without {what}"
            );
        }
        assert!(
            census_table_with(name, &honest, 0, None).is_err(),
            "{name}: no constraints"
        );
    }
}

/// ★ The word frame with the three word chips (COPY_W, KECCAK_W and its
/// rounds, ECREC_W and ECDAS, MEMW_W) and one table of every landed call
/// kind, under both register formats: the CPU's syscall send has as
/// receivers HALT, COPY_W (memcpy, memset, commit), KECCAK_W (keccak256),
/// ECREC_W and the call tables that take a call (SHA256, the three
/// arithmetic tables, BN254, the four field tables and JUMPDEST, each its own
/// number), and no other (BN254's and JUMPDEST's step tables take none); no
/// receive takes JUMPDEST's number but JUMPDEST's, every flag at 0, each
/// alone at 1 or all at 1;
/// no table sends a RAM byte message (every `Memw` send is a register's), and
/// every `Memw` receive is a register's. So a word set cannot keep a
/// byte-message chip beside or in place of a word chip.
#[test]
fn the_word_frame_with_chips_has_their_receivers_and_no_ram_byte_sender() {
    use executor::arith::{
        ARITH256_DIV_SYSCALL_NUMBER, ARITH256_SYSCALL_NUMBER, ARITH256_WIDE_SYSCALL_NUMBER,
    };
    use executor::vm::instruction::execution::{
        BSWAP64_SYSCALL_NUMBER, DMA_MEMCPY_SYSCALL_NUMBER, DMA_MEMSET_SYSCALL_NUMBER,
        ECREC_SYSCALL_NUMBER, FP2_254_SYSCALL_NUMBER, FP2_381_SYSCALL_NUMBER, FP254_SYSCALL_NUMBER,
        FP381_SYSCALL_NUMBER, KECCAK256_SYSCALL_NUMBER, SHA256_SYSCALL_NUMBER,
    };
    let format = block_whir::BlockFormat::pinned().with_page_run(0);
    let mut counts = chip_free_counts();
    counts.copy = 1;
    counts.keccak = 1;
    counts.keccak_rnd = 1;
    counts.ecrec = 1;
    counts.ecdas = 1;
    let mut stated = CPU_WORD_TABLES;
    stated[6] = 1;
    let statement = words_statement_calling(&format, &counts, stated, &landed_calls());
    let frame = frame_of(&statement, &format).expect("the statement frames");
    let mut receivers: Vec<(String, BTreeSet<u64>)> = Vec::new();
    let mut ram_byte_senders = BTreeSet::new();
    let mut ram_byte_receivers = BTreeSet::new();
    for air in frame.airs.air_refs() {
        let family = air.name().split('[').next().unwrap_or("").to_string();
        let width = air.trace_layout().0;
        for bi in air.bus_interactions() {
            let values = |row: &dyn Fn(usize) -> FE| -> Vec<u64> {
                bi.values
                    .iter()
                    .flat_map(|v| v.combine_from(row))
                    .map(|x: FE| x.canonical_u64())
                    .collect()
            };
            if bi.bus_id == u64::from(BusId::Ecall) && !bi.is_sender {
                // The numbers the receive takes: every flag column at 0,
                // and each alone at 1.
                let number = |row: &dyn Fn(usize) -> FE| {
                    let v = values(row);
                    let at = |k: usize| v.get(k).copied().unwrap_or(0) & 0xFFFF_FFFF;
                    at(2) | at(3) << 32
                };
                let mut numbers = BTreeSet::from([number(&|_| FE::zero()), number(&|_| FE::one())]);
                for c in 0..width {
                    numbers.insert(number(&|k| if k == c { FE::one() } else { FE::zero() }));
                }
                receivers.push((family.clone(), numbers));
            }
            if bi.bus_id == u64::from(BusId::Memw) {
                let (zero, one) = (values(&|_| FE::zero()), values(&|_| FE::one()));
                let flag = if zero.len() == 24 { 8 } else { 0 };
                let register = zero.get(flag) == Some(&1) && one.get(flag) == Some(&1);
                if !register {
                    if bi.is_sender {
                        ram_byte_senders.insert(family.clone());
                    } else {
                        ram_byte_receivers.insert(family.clone());
                    }
                }
            }
        }
    }
    receivers.sort();
    let families: Vec<&str> = receivers.iter().map(|(f, _)| f.as_str()).collect();
    assert_eq!(
        families,
        [
            "ARITH256",
            "ARITH256_DIV",
            "ARITH256_WIDE",
            "BLAKE2B",
            "BN254",
            "BSWAP64",
            "COPY_W",
            "ECREC_W",
            "FP254",
            "FP2_254",
            "FP2_381",
            "FP381",
            "HALT",
            "JUMPDEST",
            "KECCAK_W",
            "SHA256"
        ],
    );
    let takes = |family: &str| -> &BTreeSet<u64> {
        &receivers
            .iter()
            .find(|(f, _)| f == family)
            .expect("a receiver")
            .1
    };
    for n in [DMA_MEMCPY_SYSCALL_NUMBER, DMA_MEMSET_SYSCALL_NUMBER, 64] {
        assert!(takes("COPY_W").contains(&n), "COPY_W takes {n:#x}");
    }
    assert!(takes("KECCAK_W").contains(&KECCAK256_SYSCALL_NUMBER));
    assert!(takes("ECREC_W").contains(&ECREC_SYSCALL_NUMBER));
    for (family, number) in [
        ("SHA256", SHA256_SYSCALL_NUMBER),
        ("ARITH256", ARITH256_SYSCALL_NUMBER),
        ("ARITH256_WIDE", ARITH256_WIDE_SYSCALL_NUMBER),
        ("ARITH256_DIV", ARITH256_DIV_SYSCALL_NUMBER),
        ("FP381", FP381_SYSCALL_NUMBER),
        ("FP2_381", FP2_381_SYSCALL_NUMBER),
        ("FP254", FP254_SYSCALL_NUMBER),
        ("FP2_254", FP2_254_SYSCALL_NUMBER),
        ("BN254", executor::bn254::BN254_SYSCALL_NUMBER),
        ("JUMPDEST", executor::jumpdest::JUMPDEST_SYSCALL_NUMBER),
        ("BSWAP64", BSWAP64_SYSCALL_NUMBER),
        ("BLAKE2B", executor::blake2::BLAKE2B_SYSCALL_NUMBER),
    ] {
        assert_eq!(*takes(family), BTreeSet::from([number]), "{family}");
    }
    for (family, numbers) in &receivers {
        assert!(
            family == "JUMPDEST" || !numbers.contains(&executor::jumpdest::JUMPDEST_SYSCALL_NUMBER),
            "{family} takes JUMPDEST's number"
        );
    }
    assert!(takes("HALT").contains(&93));
    assert!(ram_byte_senders.is_empty(), "{ram_byte_senders:?}");
    assert!(ram_byte_receivers.is_empty(), "{ram_byte_receivers:?}");
}

/// Each word-memory forgery is refused. One case per forgery above (its doc comment says
/// which check refuses it); a failure names every case that failed.
#[test]
fn word_memory_forgeries_are_refused() {
    crate::tables::run_cases!(
        a_private_init_word_past_32_bits_is_refused_by_its_half_check,
        a_word_written_twice_at_one_timestamp_is_refused_by_the_step,
        an_unaligned_chip_write_consumes_tokens_nothing_minted,
        a_byte_past_255_is_refused_by_its_pair,
        a_final_word_or_timestamp_not_the_last_tokens_is_refused,
        a_register_read_is_never_answered_from_ram,
        an_unequal_token_pair_mints_and_the_census_refuses_it,
        a_minus_one_twin_is_refused_by_the_bit_constraint,
        a_chip_message_at_a_time_not_its_calls_is_refused,
        a_message_converter_row_is_refused_by_its_write_bit,
        a_frame_without_the_cpu_or_the_register_file_is_refused,
        the_word_format_refuses_every_chip_table,
        the_word_format_refuses_every_retired_table,
        the_block_tree_refuses_a_word_block_with_a_fixed_table_off_its_height,
        a_chip_statement_is_refused_across_the_word_format,
    );
}

/// The `BYTE_ALU` and `ARE_BYTES` senders of `set`, as `(bus, family,
/// multiplicity)`.
fn byte_lookup_senders<'a>(
    set: impl IntoIterator<Item = (&'a str, &'a [BusInteraction])>,
) -> BTreeSet<(String, String, String)> {
    let mut out = BTreeSet::new();
    for (name, interactions) in set {
        for i in interactions.iter().filter(|i| i.is_sender) {
            let bus = if i.bus_id == u64::from(BusId::ByteAlu) {
                "BYTE_ALU"
            } else if i.bus_id == u64::from(BusId::AreBytes) {
                "ARE_BYTES"
            } else {
                continue;
            };
            out.insert((
                bus.to_string(),
                family(name),
                format!("{:?}", i.multiplicity),
            ));
        }
    }
    out
}

/// The senders of `senders` that [`PINNED_BYTE_LOOKUP_SENDERS`] does not
/// classify.
fn unpinned_byte_lookup_senders(
    senders: &BTreeSet<(String, String, String)>,
) -> Vec<(String, String, String)> {
    let pinned: BTreeSet<(String, String, String)> = PINNED_BYTE_LOOKUP_SENDERS
        .iter()
        .map(|(b, t, m, _, _)| (b.to_string(), t.to_string(), m.to_string()))
        .collect();
    senders.difference(&pinned).cloned().collect()
}

/// ★ The byte lookups take no negative weight: every `BYTE_ALU` and
/// `ARE_BYTES` sender of the census's set, by bus, table and multiplicity, is
/// one of [`PINNED_BYTE_LOOKUP_SENDERS`]' (a constant 1, a column or a form
/// the table's constraints hold to a bit, or a count they keep non-negative).
/// A new sender, or a sender's multiplicity changed, fails here, to be
/// classified before it lands. Where the table has the census's constraints
/// ([`evaluator`]), a single-column claim is also read off them, as rule c5
/// reads a bit: the column at −1 (and, for a bit, at 2) alone on a zero row
/// breaks one. A stand-in sender at a free column is refused.
#[test]
fn every_byte_lookup_sender_weighs_one_a_bit_or_a_bounded_count() {
    // The columns the reasons below name.
    assert_eq!(super::keccak_w::cols::MU, 402);
    assert_eq!(super::keccak_w::cols::LAST, 404);
    assert_eq!(
        (0..super::keccak_w::BLOCK_WORDS)
            .map(super::keccak_w::cols::read)
            .collect::<Vec<_>>(),
        (974..992).collect::<Vec<_>>()
    );
    assert_eq!(super::keccak_w::cols::W4, 1030);
    assert_eq!(
        [
            super::copy_w::cols::READ_A,
            super::copy_w::cols::READ_B,
            super::copy_w::cols::MU_W
        ],
        [16, 17, 18]
    );
    assert_eq!((super::blake2b::A, super::blake2b_round::MU), (0, 0));
    assert_eq!(super::sha256::MU, 149);
    let frame = census_frame();
    let set = frame.airs.air_refs();
    let senders = byte_lookup_senders(set.iter().map(|air| (air.name(), air.bus_interactions())));
    for (bus, table, m) in &senders {
        println!("{bus} SENDER {table}: {m}");
    }
    assert_eq!(
        unpinned_byte_lookup_senders(&senders),
        Vec::<(String, String, String)>::new(),
        "unclassified BYTE_ALU or ARE_BYTES senders"
    );
    let all: BTreeSet<(String, String, String)> = PINNED_BYTE_LOOKUP_SENDERS
        .iter()
        .map(|(b, t, m, _, _)| (b.to_string(), t.to_string(), m.to_string()))
        .collect();
    assert_eq!(all, senders, "a pinned sender left the set: drop its pin");
    let mut read = 0;
    for (_, table, m, kind, why) in PINNED_BYTE_LOOKUP_SENDERS {
        let column = m
            .strip_prefix("Column(")
            .and_then(|r| r.strip_suffix(')'))
            .and_then(|c| c.parse::<usize>().ok());
        match kind {
            Weight::One => assert_eq!(*m, "One", "{table}: {why}"),
            Weight::Bit | Weight::Count => {
                let (Some(c), Some(eval)) = (column, evaluator(table)) else {
                    continue;
                };
                assert!(
                    breaks_alone(Some(eval), c, FE::zero() - FE::one()),
                    "{table}: {m} at −1 breaks nothing ({why})"
                );
                if *kind == Weight::Bit {
                    assert!(
                        breaks_alone(Some(eval), c, FE::from(2u64)),
                        "{table}: {m} at 2 breaks nothing ({why})"
                    );
                }
                read += 1;
            }
        }
    }
    assert!(read > 30, "{read} claims read off the constraints");
    // A stand-in sender at a free column, beside the set or in a pinned
    // table at a column no pin names, is refused.
    let free = vec![BusInteraction::sender(
        BusId::ByteAlu,
        Multiplicity::Column(5),
        vec![BusValue::constant(0); 4],
    )];
    for name in ["STAND_IN[0]", "BLAKE2B[0]"] {
        let mut with = senders.clone();
        with.extend(byte_lookup_senders([(name, free.as_slice())]));
        assert_eq!(
            unpinned_byte_lookup_senders(&with),
            vec![(
                "BYTE_ALU".to_string(),
                family(name),
                "Column(5)".to_string()
            )]
        );
    }
}

/// How a pinned byte-lookup sender's multiplicity is never negative.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Weight {
    /// The constant 1.
    One,
    /// 0 or 1.
    Bit,
    /// A non-negative integer the constraints or a lookup of weight 1 bound.
    Count,
}

/// [`every_byte_lookup_sender_weighs_one_a_bit_or_a_bounded_count`]'s census:
/// `(bus, table, multiplicity, kind, why it is never negative)`, read in each
/// table's constraints.
const PINNED_BYTE_LOOKUP_SENDERS: &[(&str, &str, &str, Weight, &str)] = &[
    (
        "ARE_BYTES",
        "ARITH256",
        "Column(8)",
        Weight::Bit,
        "MU, a bit column",
    ),
    (
        "ARE_BYTES",
        "ARITH256_DIV",
        "Column(8)",
        Weight::Bit,
        "MU, a bit column",
    ),
    (
        "ARE_BYTES",
        "ARITH256_WIDE",
        "Column(10)",
        Weight::Bit,
        "MU, a bit column",
    ),
    (
        "ARE_BYTES",
        "BLAKE2B",
        "Column(0)",
        Weight::Bit,
        "A, a bit (`blake2b::Constraints`: A·(A − 1))",
    ),
    (
        "ARE_BYTES",
        "BLAKE2B_ROUND",
        "Column(0)",
        Weight::Bit,
        "MU, a bit (`blake2b_round` constraints: bit(MU))",
    ),
    (
        "ARE_BYTES",
        "BN254",
        "Column(8)",
        Weight::Bit,
        "MU, a bit column",
    ),
    ("ARE_BYTES", "BRANCH", "One", Weight::One, "the constant 1"),
    (
        "ARE_BYTES",
        "BSWAP64",
        "Column(0)",
        Weight::Bit,
        "A, a bit (`Bswap64Constraints`: A·(1 − A))",
    ),
    (
        "ARE_BYTES",
        "BYTEWISE",
        "One",
        Weight::One,
        "the constant 1",
    ),
    (
        "ARE_BYTES",
        "COPY_W",
        "Column(16)",
        Weight::Bit,
        "READ_A = FIRST·[START + SHIFT < 8] (idx 43), FIRST and the START, SHIFT bits bits",
    ),
    (
        "ARE_BYTES",
        "COPY_W",
        "Column(17)",
        Weight::Bit,
        "READ_B = (MU − END) + END·[LAST + SHIFT ≥ 8] (idx 44): END only on an active row \
         (idx 6), so MU − END is 0 or 1, and 0 when END is",
    ),
    (
        "ARE_BYTES",
        "COPY_W",
        "Column(18)",
        Weight::Bit,
        "MU_W = (MU − ZERO)·(1 − IS_WRITE) (idx 45): MU − ZERO is the sum of START's eight \
         bits (idx 12–20), so 0 or 1; IS_WRITE a bit",
    ),
    ("ARE_BYTES", "CPU", "One", Weight::One, "the constant 1"),
    (
        "ARE_BYTES",
        "CPU32",
        "Column(37)",
        Weight::Bit,
        "a bit column",
    ),
    ("ARE_BYTES", "DVRM", "One", Weight::One, "the constant 1"),
    (
        "ARE_BYTES",
        "ECDAS",
        "Column(514)",
        Weight::Bit,
        "the limb form's μ, a bit column",
    ),
    (
        "ARE_BYTES",
        "ECDAS_BN254",
        "Column(5)",
        Weight::Bit,
        "MU, a bit column",
    ),
    (
        "ARE_BYTES",
        "ECREC_W",
        "Column(9)",
        Weight::Bit,
        "MU, IS_BIT (ECREC's constraint 0, which ECREC_W runs)",
    ),
    (
        "ARE_BYTES",
        "ECREC_W",
        "Column(10)",
        Weight::Bit,
        "OK, a bit column (ECREC's constraints, which ECREC_W runs)",
    ),
    (
        "ARE_BYTES",
        "ECREC_W",
        "Sum(10, 1546)",
        Weight::Bit,
        "OK + NQR, a bit: OK and NQR are bits (IS_BIT) and NQR·(1 − MU + OK) = 0, whose \
         factor is 1 when OK = 1, so never both (ECREC's constraints, which ECREC_W runs)",
    ),
    (
        "ARE_BYTES",
        "FP254",
        "Column(8)",
        Weight::Bit,
        "MU, a bit column",
    ),
    (
        "ARE_BYTES",
        "FP2_254",
        "Column(8)",
        Weight::Bit,
        "MU, a bit column",
    ),
    (
        "ARE_BYTES",
        "FP2_381",
        "Column(8)",
        Weight::Bit,
        "MU, a bit column",
    ),
    (
        "ARE_BYTES",
        "FP381",
        "Column(8)",
        Weight::Bit,
        "MU, a bit column",
    ),
    (
        "ARE_BYTES",
        "KECCAK_RND",
        "One",
        Weight::One,
        "the constant 1",
    ),
    (
        "ARE_BYTES",
        "KECCAK_W",
        "Column(1030)",
        Weight::Bit,
        "W4 = LAST·(1 − Q_0), LAST and Q_0 bits",
    ),
    (
        "ARE_BYTES",
        "KECCAK_W",
        "Column(404)",
        Weight::Bit,
        "LAST, a bit column",
    ),
    (
        "ARE_BYTES",
        "KECCAK_W",
        "Column(974)",
        Weight::Bit,
        "READ_0 = mask_0·(FIRST + (1 − FIRST)·OFF_0): bits, the mask 0 off a row",
    ),
    (
        "ARE_BYTES",
        "KECCAK_W",
        "Column(975)",
        Weight::Bit,
        "READ_w = Σ_k OFF_k·mask, OFF one-hot and the mask bits (0 off a row)",
    ),
    (
        "ARE_BYTES",
        "KECCAK_W",
        "Column(976)",
        Weight::Bit,
        "READ_w = Σ_k OFF_k·mask, OFF one-hot and the mask bits (0 off a row)",
    ),
    (
        "ARE_BYTES",
        "KECCAK_W",
        "Column(977)",
        Weight::Bit,
        "READ_w = Σ_k OFF_k·mask, OFF one-hot and the mask bits (0 off a row)",
    ),
    (
        "ARE_BYTES",
        "KECCAK_W",
        "Column(978)",
        Weight::Bit,
        "READ_w = Σ_k OFF_k·mask, OFF one-hot and the mask bits (0 off a row)",
    ),
    (
        "ARE_BYTES",
        "KECCAK_W",
        "Column(979)",
        Weight::Bit,
        "READ_w = Σ_k OFF_k·mask, OFF one-hot and the mask bits (0 off a row)",
    ),
    (
        "ARE_BYTES",
        "KECCAK_W",
        "Column(980)",
        Weight::Bit,
        "READ_w = Σ_k OFF_k·mask, OFF one-hot and the mask bits (0 off a row)",
    ),
    (
        "ARE_BYTES",
        "KECCAK_W",
        "Column(981)",
        Weight::Bit,
        "READ_w = Σ_k OFF_k·mask, OFF one-hot and the mask bits (0 off a row)",
    ),
    (
        "ARE_BYTES",
        "KECCAK_W",
        "Column(982)",
        Weight::Bit,
        "READ_w = Σ_k OFF_k·mask, OFF one-hot and the mask bits (0 off a row)",
    ),
    (
        "ARE_BYTES",
        "KECCAK_W",
        "Column(983)",
        Weight::Bit,
        "READ_w = Σ_k OFF_k·mask, OFF one-hot and the mask bits (0 off a row)",
    ),
    (
        "ARE_BYTES",
        "KECCAK_W",
        "Column(984)",
        Weight::Bit,
        "READ_w = Σ_k OFF_k·mask, OFF one-hot and the mask bits (0 off a row)",
    ),
    (
        "ARE_BYTES",
        "KECCAK_W",
        "Column(985)",
        Weight::Bit,
        "READ_w = Σ_k OFF_k·mask, OFF one-hot and the mask bits (0 off a row)",
    ),
    (
        "ARE_BYTES",
        "KECCAK_W",
        "Column(986)",
        Weight::Bit,
        "READ_w = Σ_k OFF_k·mask, OFF one-hot and the mask bits (0 off a row)",
    ),
    (
        "ARE_BYTES",
        "KECCAK_W",
        "Column(987)",
        Weight::Bit,
        "READ_w = Σ_k OFF_k·mask, OFF one-hot and the mask bits (0 off a row)",
    ),
    (
        "ARE_BYTES",
        "KECCAK_W",
        "Column(988)",
        Weight::Bit,
        "READ_w = Σ_k OFF_k·mask, OFF one-hot and the mask bits (0 off a row)",
    ),
    (
        "ARE_BYTES",
        "KECCAK_W",
        "Column(989)",
        Weight::Bit,
        "READ_w = Σ_k OFF_k·mask, OFF one-hot and the mask bits (0 off a row)",
    ),
    (
        "ARE_BYTES",
        "KECCAK_W",
        "Column(990)",
        Weight::Bit,
        "READ_w = Σ_k OFF_k·mask, OFF one-hot and the mask bits (0 off a row)",
    ),
    (
        "ARE_BYTES",
        "KECCAK_W",
        "Column(991)",
        Weight::Bit,
        "READ_17 = Σ_{k≥1} OFF_k·mask, OFF one-hot and the mask bits (0 off a row)",
    ),
    ("ARE_BYTES", "LT", "One", Weight::One, "the constant 1"),
    (
        "ARE_BYTES",
        "MEM_LOAD2W",
        "Column(45)",
        Weight::Count,
        "μ = Σ OFF_k, each OFF_k IS_BIT (`word_cpu::one_hot_constraints`): an integer in 0..=8",
    ),
    (
        "ARE_BYTES",
        "MEM_LOADW",
        "Column(30)",
        Weight::Count,
        "μ = Σ OFF_k, each OFF_k IS_BIT (`word_cpu::one_hot_constraints`): an integer in 0..=8",
    ),
    (
        "ARE_BYTES",
        "MEM_STORE2W",
        "Column(46)",
        Weight::Count,
        "μ = Σ OFF_k, each OFF_k IS_BIT (`word_cpu::one_hot_constraints`): an integer in 0..=8",
    ),
    (
        "ARE_BYTES",
        "MEM_STOREW",
        "Column(30)",
        Weight::Count,
        "μ = Σ OFF_k, each OFF_k IS_BIT (`word_cpu::one_hot_constraints`): an integer in 0..=8",
    ),
    ("ARE_BYTES", "MUL", "One", Weight::One, "the constant 1"),
    (
        "ARE_BYTES",
        "SHA256",
        "Column(149)",
        Weight::Bit,
        "MU, a bit (`sha256` constraints: check_bits on MU)",
    ),
    (
        "ARE_BYTES",
        "SHA256_ROUND",
        "Column(113)",
        Weight::Bit,
        "MU, a bit column",
    ),
    (
        "ARE_BYTES",
        "SHA256_SCHEDULE",
        "Column(73)",
        Weight::Bit,
        "MU, a bit column",
    ),
    ("ARE_BYTES", "SHIFT", "One", Weight::One, "the constant 1"),
    (
        "BYTE_ALU",
        "BLAKE2B",
        "Column(0)",
        Weight::Bit,
        "A, a bit (`blake2b::Constraints`: A·(A − 1))",
    ),
    (
        "BYTE_ALU",
        "BLAKE2B_ROUND",
        "Column(0)",
        Weight::Bit,
        "MU, a bit (`blake2b_round` constraints: bit(MU))",
    ),
    (
        "BYTE_ALU",
        "BRANCH",
        "Column(13)",
        Weight::Count,
        "μ, a byte by ARE_BYTES[μ, next_pc_low[1]] at weight 1",
    ),
    (
        "BYTE_ALU",
        "BYTEWISE",
        "Column(25)",
        Weight::Count,
        "μ, a byte by ARE_BYTES[μ, 0] at weight 1",
    ),
    (
        "BYTE_ALU",
        "CPU32",
        "Column(37)",
        Weight::Bit,
        "a bit column",
    ),
    (
        "BYTE_ALU",
        "KECCAK_RND",
        "Column(1479)",
        Weight::Bit,
        "μ, a bit (`KeccakRndConstraints`: MuIsBit μ·(1 − μ))",
    ),
    (
        "BYTE_ALU",
        "KECCAK_W",
        "Column(402)",
        Weight::Bit,
        "μ, a bit column",
    ),
    (
        "BYTE_ALU",
        "SHA256_ROUND",
        "Column(113)",
        Weight::Bit,
        "MU, a bit column",
    ),
    (
        "BYTE_ALU",
        "SHIFT",
        "Column(25)",
        Weight::Bit,
        "μ, a bit (`ShiftConstraints` idx 20, MuIsBit)",
    ),
    (
        "BYTE_ALU",
        "SHIFT",
        "Column(5)",
        Weight::Bit,
        "direction, a bit (`ShiftConstraints` idx 16, FlagIsBit)",
    ),
    (
        "BYTE_ALU",
        "SHIFT",
        "Diff(25, 5)",
        Weight::Bit,
        "μ − direction, a bit: both bits and direction·(1 − μ) = 0 (idx 0), so never \
         direction 1 with μ 0",
    ),
];
