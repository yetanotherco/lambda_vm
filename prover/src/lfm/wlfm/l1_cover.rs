//! J-1, a COST measurement, never a proof format: a whole level 1 whose rows
//! are fetched from a routine table and chained line to line, against the same
//! rows with today's columns, in the process that proved the block.
//!
//! `LAMBDA_VM_J1=1` keeps level 1's program order, columns and records when the
//! prover fills them ([`keep`]); [`run_kept`] runs after the block's own proof.
//! - CONTROL: level 1's own tables, from the records the prover uploads.
//! - COVERED: every instruction row carries its `LINE` and `FRAME`, fetches
//!   `(chip tag, line, instruction)` from one routine table a chip, and
//!   receives `(line, frame)` and sends `(line + 1, frame)` on ONE chain over
//!   all chips; its memory addresses are `frame + offset`. Every bus slot of a
//!   row that is not real has count 0 (`(1 − real)·count = 0`). Cells from
//!   outside a routine come in by IMPORT rows. A call table holds one start and
//!   one end token a call.
//!
//! What it leaves out: jumps, loops, control rows, statement checks, level 2's
//! leg, the pinning of the routine and call tables, the import rows' source
//! addresses and the hash heads' round tag (both columns of the host's
//! schedule here, free witness as proved).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use math::field::element::FieldElement;
use math::field::traits::IsPrimeField;
use multilinear::narrow::NarrowColumns;
use multilinear::records::{LfmValues, Records, RecordsFill, TableRecords};
use multilinear::whir_chain::ChainConfig;
use rayon::prelude::*;
use stark::constraints::builder::{ConstraintBuilder, ConstraintSet, EmptyConstraints, RowDomain};
use stark::lookup::{BusInteraction, BusValue, LinearTerm, Multiplicity, Packing};
use stark::multilinear_air::Uniforms;
use stark::multilinear_block::{self, ArgueDeviation, BlockCommitted, BlockProved};
use stark::multilinear_table::batched::VerifierChecks;
use stark::multilinear_table::{CommittedTable, TableLayout, TableStatement};
use stark::traits::AIR;

use super::{WlfmArtifacts, WlfmBuild, air_options, wlfm_group_polys};
use crate::lfm::airs::{DynLfmAir, build_lfm_air};
use crate::lfm::b3l_tables::HeldTable;
use crate::lfm::chip_records::{ChipKind, LfmChipValues, bitdec_row, host_columns, pack_prefix};
use crate::lfm::compiler::{LfmProgram, NUM_CHIPS, PageOrder, chip};
use crate::lfm::proof::LfmFilled;
use crate::lfm::word::LfmWord;
use crate::lfm::{blake3_lean, chips, layout};
use crate::multilinear_prove::{layout_of, stacks};
use crate::tables::types::{BusId, GoldilocksExtension, GoldilocksField};

type F = GoldilocksField;
type E = GoldilocksExtension;
type FE = FieldElement<F>;
pub(crate) type BoxAir = Box<dyn AIR<Field = F, FieldExtension = E, PublicInputs = ()>>;
type Proved = BlockProved<F, E>;

const FETCH_BUS: u64 = 9_000;
const STATE_BUS: u64 = 9_001;
/// The import rows' tag and chip position (past every program chip).
const IMPORT: usize = NUM_CHIPS;
const IMPORT_TAG: u64 = IMPORT as u64 + 1;

fn word(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.is_empty())
}

/// Whether this process keeps level 1 and runs the arms after its proof.
pub fn on() -> bool {
    word("LAMBDA_VM_J1").is_some()
}

fn canon(v: &FE) -> u64 {
    GoldilocksField::canonical(v.value())
}

// ------------------------------- what is kept -------------------------------

/// Where each part of the walks ended, in instructions: the front, each group.
/// One entry a walk, with the thread that made it: walks run beside each other.
static ENDS: Mutex<Vec<(std::thread::ThreadId, Vec<usize>)>> = Mutex::new(Vec::new());

/// The walk's part ended at instruction `at` (`first`: the front of a new walk).
pub(crate) fn note_part_end(at: usize, first: bool) {
    if !on() {
        return;
    }
    let mut ends = ENDS.lock().unwrap_or_else(|e| e.into_inner());
    let me = std::thread::current().id();
    if first {
        ends.push((me, Vec::new()));
    }
    if let Some((_, walk)) = ends.iter_mut().rev().find(|(by, _)| *by == me) {
        walk.push(at);
    }
}

/// One table's columns, shared by every run over it.
#[derive(Clone)]
enum Src {
    Records(Records),
    Narrow(Arc<NarrowColumns>),
    Wide(Arc<Vec<Vec<FE>>>),
}

struct Kept {
    artifacts: WlfmArtifacts,
    words: Vec<(u32, LfmWord)>,
    /// Level 1's tables as the prover held them, in table order.
    tables: Vec<Src>,
    /// Each instruction's chip.
    seq: Vec<u8>,
    page: Option<Arc<PageOrder>>,
    ends: Vec<usize>,
    num_addrs: usize,
}

static KEPT: Mutex<Option<Kept>> = Mutex::new(None);

/// Keeps level 1 as the prover is about to prove it.
pub(crate) fn keep(
    program: &LfmProgram,
    build: &WlfmBuild,
    filled: &LfmFilled,
) -> Result<(), String> {
    let t = Instant::now();
    let artifacts = build.artifacts.clone();
    let airs = artifacts.airs();
    let refs = airs.air_refs();
    let chips: &LfmChipValues = filled.chips().ok_or("J1: the chips are not records")?;
    let lean = filled.b3l().ok_or("J1: no lean tables")?;
    let mut held: Vec<&HeldTable> = Vec::new();
    held.extend(&lean.rounds);
    held.extend(&lean.heads);
    held.extend(&lean.b2l_rounds);
    held.extend(&lean.b2l_heads);
    held.push(&lean.table);
    held.extend(&lean.spread);
    held.extend(&lean.muxes);
    held.extend(&lean.caps);
    held.extend(&lean.cap_reads);
    let mut held = held.into_iter();
    let mut tables = Vec::with_capacity(refs.len());
    let mut at: HashMap<String, usize> = HashMap::new();
    for (t, air) in refs.iter().enumerate() {
        let rows = 1usize << artifacts.table_num_vars[t];
        tables.push(match ChipKind::of_air(air.name()) {
            Some(kind) => {
                let prefix = match build.chip_prefixes.get(t) {
                    Some(Some(p)) => Arc::clone(p),
                    _ => return Err(format!("J1: table {t} ({}) has no prefix", air.name())),
                };
                let start = at.entry(air.name().to_string()).or_default();
                let records = chips
                    .table(kind, prefix, *start, rows)
                    .ok_or("J1: a chip without records")??;
                *start += rows;
                Src::Records(Records(Arc::new(records)))
            }
            None => match held.next().ok_or("J1: a lean table is missing")? {
                HeldTable::Records(r) => Src::Records(r.clone()),
                HeldTable::Narrow(p) => Src::Narrow(Arc::new(p.clone())),
                HeldTable::Wide(t) => Src::Wide(Arc::new(t.main_table.columns_blocked())),
            },
        });
    }
    let seq: Vec<u8> = program
        .instrs
        .par_iter()
        .map(|i| {
            let (c, n) = crate::lfm::compiler::chip_rows_of(i);
            if n == 1 { c as u8 } else { u8::MAX }
        })
        .collect();
    if seq.contains(&u8::MAX) {
        return Err("J1: a cap table's rows are not covered".into());
    }
    let ends = ENDS.lock().unwrap_or_else(|e| e.into_inner());
    let walks: Vec<&Vec<usize>> = ends
        .iter()
        .map(|(_, w)| w)
        .filter(|w| {
            w.len() > 1
                && w.last()
                    .is_some_and(|&e| e <= seq.len() && 2 * e > seq.len())
        })
        .collect();
    eprintln!(
        "J1 WALKS: {} noted, {} over this program",
        ends.len(),
        walks.len()
    );
    let ends = walks
        .last()
        .map(|w| w.to_vec())
        .ok_or("J1: no walk's parts noted")?;
    eprintln!(
        "J1 KEPT: {} instrs, {} addresses, {} groups, witness counts {}, paged {}, {:.3}s",
        seq.len(),
        program.num_addrs,
        ends.len() - 1,
        artifacts.witness_mult,
        program.page.is_some(),
        t.elapsed().as_secs_f64()
    );
    let kept = Kept {
        words: filled.public_words().to_vec(),
        tables,
        seq,
        page: program.page.clone(),
        ends,
        num_addrs: program.num_addrs as usize,
        artifacts,
    };
    *KEPT.lock().unwrap_or_else(|e| e.into_inner()) = Some(kept);
    Ok(())
}

// ------------------------------ cells of a table ----------------------------

impl Src {
    /// Row `r`'s cells, canonical.
    fn row(&self, r: usize) -> Vec<u64> {
        match self {
            Src::Narrow(p) => (0..p.cols()).map(|c| p.get(r, c)).collect(),
            Src::Wide(cols) => cols.iter().map(|c| canon(&c[r])).collect(),
            Src::Records(rec) => match rec.fill() {
                RecordsFill::LfmChip {
                    prefix,
                    values,
                    kind,
                    real,
                } => {
                    let mut row: Vec<u64> = (0..prefix.cols()).map(|c| prefix.get(r, c)).collect();
                    match kind {
                        LfmValues::Words(n) if r < real => row.extend(
                            values[r * n..(r + 1) * n]
                                .iter()
                                .map(GoldilocksField::canonical),
                        ),
                        LfmValues::Bits if r < real => row.extend(bitdec_row(values[r])),
                        _ => row.extend(std::iter::repeat_n(0, kind.cols())),
                    }
                    row
                }
                _ => panic!("J1 reads no other records by row"),
            },
        }
    }

    /// Every column, for a forged copy.
    fn columns(&self) -> Vec<Vec<FE>> {
        match self {
            Src::Wide(c) => c.as_ref().clone(),
            Src::Narrow(p) => (0..p.cols())
                .into_par_iter()
                .map(|c| p.column(c).into_iter().map(FE::from).collect())
                .collect(),
            Src::Records(r) => {
                let p = r.0.host_fill().expect("the host fills an LFM chip");
                Src::Narrow(Arc::new(p)).columns()
            }
        }
    }
}

/// An LFM chip's table under the covered columns: a wider prefix over the same
/// records.
#[derive(Debug)]
struct CoverRecords {
    prefix: NarrowColumns,
    values: Records,
}

impl TableRecords for CoverRecords {
    fn rows(&self) -> usize {
        self.prefix.rows()
    }
    fn cols(&self) -> usize {
        match self.values.fill() {
            RecordsFill::LfmChip { kind, .. } => self.prefix.cols() + kind.cols(),
            _ => 0,
        }
    }
    fn fill(&self) -> RecordsFill<'_> {
        match self.values.fill() {
            RecordsFill::LfmChip {
                values, kind, real, ..
            } => RecordsFill::LfmChip {
                prefix: &self.prefix,
                values,
                kind,
                real,
            },
            other => other,
        }
    }
    fn host_fill(&self) -> Option<NarrowColumns> {
        let RecordsFill::LfmChip {
            values, kind, real, ..
        } = self.values.fill()
        else {
            return None;
        };
        let columns = host_columns(&self.prefix, values, kind, real, self.prefix.rows());
        let refs: Vec<&[u64]> = columns.iter().map(Vec::as_slice).collect();
        NarrowColumns::pack(&refs)
    }
}

// ---------------------------- the covered chips -----------------------------

/// `inner`'s constraints with its value columns (from `w`) moved by `e`.
struct Shifted<'b, B> {
    b: &'b mut B,
    w: usize,
    e: usize,
}

impl<B: ConstraintBuilder<F, E>> ConstraintBuilder<F, E> for Shifted<'_, B> {
    type Expr = B::Expr;
    type ExprE = B::ExprE;
    fn main(&self, offset: usize, col: usize) -> Self::Expr {
        self.b
            .main(offset, if col < self.w { col } else { col + self.e })
    }
    fn aux(&self, offset: usize, col: usize) -> Self::ExprE {
        self.b.aux(offset, col)
    }
    fn challenge(&self, idx: usize) -> Self::ExprE {
        self.b.challenge(idx)
    }
    fn alpha_pow(&self, idx: usize) -> Self::ExprE {
        self.b.alpha_pow(idx)
    }
    fn table_offset(&self) -> Self::ExprE {
        self.b.table_offset()
    }
    fn const_base(&self, v: u64) -> Self::Expr {
        self.b.const_base(v)
    }
    fn const_signed(&self, v: i64) -> Self::Expr {
        self.b.const_signed(v)
    }
    fn emit_base_rows(&mut self, idx: usize, rows: RowDomain, e: Self::Expr) {
        self.b.emit_base_rows(idx, rows, e);
    }
    fn emit_ext_rows(&mut self, idx: usize, rows: RowDomain, e: Self::ExprE) {
        self.b.emit_ext_rows(idx, rows, e);
    }
    fn fold_fingerprint_term(&self, fp: Self::ExprE, v: Self::Expr, i: usize) -> Self::ExprE {
        self.b.fold_fingerprint_term(fp, v, i)
    }
}

/// A chip's own constraints, unchanged, then `(1 − real)·count = 0` for every
/// distinct count of its bus slots (for `real` itself: it is a bit).
struct Covered<CS> {
    inner: CS,
    inner_count: usize,
    w: usize,
    e: usize,
    real: Vec<usize>,
    gates: Vec<Vec<(i64, usize)>>,
}

impl<CS: ConstraintSet<F, E>> ConstraintSet<F, E> for Covered<CS> {
    fn max_degree(&self) -> usize {
        self.inner.max_degree().max(2)
    }
    fn eval<B: ConstraintBuilder<F, E>>(&self, b: &mut B) {
        self.inner.eval(&mut Shifted {
            b,
            w: self.w,
            e: self.e,
        });
        for (k, gate) in self.gates.iter().enumerate() {
            let sum = |b: &B, terms: &[(i64, usize)]| {
                let mut acc: Option<B::Expr> = None;
                for &(c, col) in terms {
                    let term = match c {
                        1 => b.main(0, col),
                        c => b.const_signed(c) * b.main(0, col),
                    };
                    acc = Some(match acc {
                        None => term,
                        Some(a) => a + term,
                    });
                }
                acc.expect("a count reads a column")
            };
            let real: Vec<(i64, usize)> = self.real.iter().map(|&c| (1, c)).collect();
            let e = (b.one() - sum(b, &real)) * sum(b, gate);
            b.emit_base(self.inner_count + k, e);
        }
    }
}

fn terms_of(m: &Multiplicity) -> Vec<(i64, usize)> {
    match m {
        Multiplicity::Column(c) => vec![(1, *c)],
        Multiplicity::Sum(a, b) => vec![(1, *a), (1, *b)],
        Multiplicity::Diff(a, b) => vec![(1, *a), (-1, *b)],
        Multiplicity::Sum3(a, b, c) => vec![(1, *a), (1, *b), (1, *c)],
        Multiplicity::Linear(terms) => terms
            .iter()
            .map(|t| match t {
                LinearTerm::Column {
                    coefficient,
                    column,
                } => (*coefficient, *column),
                LinearTerm::ColumnUnsigned {
                    coefficient,
                    column,
                } => (*coefficient as i64, *column),
                LinearTerm::Constant(_) => panic!("J1: a count with a constant"),
            })
            .collect(),
        Multiplicity::One | Multiplicity::Negated(_) => {
            panic!("J1: a count that is not zero on a zero row")
        }
    }
}

fn direct(col: usize) -> BusValue {
    BusValue::Packed {
        start_column: col,
        packing: Packing::Direct,
    }
}

fn plus(a: usize, b: usize) -> BusValue {
    BusValue::Linear(vec![
        LinearTerm::Column {
            coefficient: 1,
            column: a,
        },
        LinearTerm::Column {
            coefficient: 1,
            column: b,
        },
    ])
}

fn next_line(col: usize) -> BusValue {
    BusValue::Linear(vec![
        LinearTerm::Column {
            coefficient: 1,
            column: col,
        },
        LinearTerm::Constant(1),
    ])
}

/// The one column a value reads as it stands.
fn column_of(v: &BusValue) -> usize {
    match v {
        BusValue::Packed {
            start_column,
            packing: Packing::Direct,
        } => *start_column,
        BusValue::Linear(terms) => match terms[..] {
            [
                LinearTerm::Column {
                    coefficient: 1,
                    column,
                },
            ] => column,
            _ => panic!("J1: an address that is not one column"),
        },
        _ => panic!("J1: an address that is not one column"),
    }
}

/// An address column of a chip: the counts it is read with, and the count
/// column it is written with.
#[derive(Clone)]
struct AddrUse {
    col: usize,
    reads: Vec<Vec<(i64, usize)>>,
    count: Option<usize>,
}

/// One program chip: today's columns and slots, and the covered ones.
struct Spec {
    name: &'static str,
    chip: usize,
    /// Today's instruction columns and all columns.
    w: usize,
    width: usize,
    inter: Vec<BusInteraction>,
    /// The columns whose sum says a row is real; none: a new column does.
    real: Vec<usize>,
    /// The instruction columns a row fetches.
    fetched: Vec<usize>,
    addrs: Vec<AddrUse>,
}

impl Spec {
    fn new(
        name: &'static str,
        chip: usize,
        w: usize,
        width: usize,
        inter: Vec<BusInteraction>,
        real: &[usize],
        skip: &[usize],
    ) -> Self {
        let mem = u64::from(BusId::LfmMem);
        let counts = super::witness_mult_columns(&inter, w).expect("the send counts stand alone");
        let mut addrs: Vec<AddrUse> = Vec::new();
        for i in inter.iter().filter(|i| i.bus_id == mem) {
            let col = column_of(&i.values[0]);
            assert!(
                col < w,
                "J1: {name}: an address outside the instruction columns"
            );
            let at = addrs.iter().position(|a| a.col == col).unwrap_or_else(|| {
                addrs.push(AddrUse {
                    col,
                    reads: Vec::new(),
                    count: None,
                });
                addrs.len() - 1
            });
            if i.is_sender {
                let Multiplicity::Column(c) = i.multiplicity else {
                    panic!("J1: {name}: a send without its count column");
                };
                assert!(
                    addrs[at].count.replace(c).is_none(),
                    "J1: {name}: two sends"
                );
            } else {
                addrs[at].reads.push(terms_of(&i.multiplicity));
            }
        }
        // A single flag is the fetch's own count; selectors are fetched.
        let flag = |c: usize| real.len() == 1 && real[0] == c;
        let fetched = (0..w)
            .filter(|c| !counts.contains(c) && !skip.contains(c) && !flag(*c))
            .collect();
        Spec {
            name,
            chip,
            w,
            width,
            inter,
            real: real.to_vec(),
            fetched,
            addrs,
        }
    }

    fn line(&self) -> usize {
        self.w
    }
    fn frame(&self) -> usize {
        self.w + 1
    }
    /// The covered columns added.
    fn extra(&self) -> usize {
        2 + usize::from(self.real.is_empty())
    }
    fn real_cols(&self) -> Vec<usize> {
        if self.real.is_empty() {
            vec![self.w + 2]
        } else {
            self.real.clone()
        }
    }
    fn tag(&self) -> u64 {
        self.chip as u64 + 1
    }

    fn moved(&self, col: usize) -> usize {
        if col < self.w {
            col
        } else {
            col + self.extra()
        }
    }

    fn real_count(&self) -> Multiplicity {
        match self.real_cols()[..] {
            [c] => Multiplicity::Column(c),
            ref cols => Multiplicity::Linear(
                cols.iter()
                    .map(|&column| LinearTerm::ColumnUnsigned {
                        coefficient: 1,
                        column,
                    })
                    .collect(),
            ),
        }
    }

    /// Today's slots over the moved columns, the addresses framed; then the
    /// fetch and the chain's two tokens.
    fn covered_interactions(&self) -> Vec<BusInteraction> {
        let mem = u64::from(BusId::LfmMem);
        let m = |c: usize| self.moved(c);
        let term = |t: &LinearTerm| match t {
            LinearTerm::Column {
                coefficient,
                column,
            } => LinearTerm::Column {
                coefficient: *coefficient,
                column: m(*column),
            },
            LinearTerm::ColumnUnsigned {
                coefficient,
                column,
            } => LinearTerm::ColumnUnsigned {
                coefficient: *coefficient,
                column: m(*column),
            },
            LinearTerm::Constant(c) => LinearTerm::Constant(*c),
        };
        let value = |v: &BusValue| match v {
            BusValue::Packed {
                start_column,
                packing,
            } => BusValue::Packed {
                start_column: m(*start_column),
                packing: *packing,
            },
            BusValue::Linear(terms) => BusValue::Linear(terms.iter().map(term).collect()),
        };
        let count = |c: &Multiplicity| match c {
            Multiplicity::One => Multiplicity::One,
            Multiplicity::Column(a) => Multiplicity::Column(m(*a)),
            Multiplicity::Sum(a, b) => Multiplicity::Sum(m(*a), m(*b)),
            Multiplicity::Negated(a) => Multiplicity::Negated(m(*a)),
            Multiplicity::Diff(a, b) => Multiplicity::Diff(m(*a), m(*b)),
            Multiplicity::Sum3(a, b, c) => Multiplicity::Sum3(m(*a), m(*b), m(*c)),
            Multiplicity::Linear(terms) => Multiplicity::Linear(terms.iter().map(term).collect()),
        };
        let mut out: Vec<BusInteraction> = self
            .inter
            .iter()
            .map(|i| {
                let mut values: Vec<BusValue> = i.values.iter().map(value).collect();
                if i.bus_id == mem {
                    values[0] = plus(column_of(&i.values[0]), self.frame());
                }
                BusInteraction::new(i.bus_id, count(&i.multiplicity), values, i.is_sender)
            })
            .collect();
        out.extend(cover_slots(
            self.tag(),
            self.line(),
            self.frame(),
            &self.fetched,
            self.real_count(),
        ));
        out
    }

    fn gates(&self) -> Vec<Vec<(i64, usize)>> {
        let mut gates: Vec<Vec<(i64, usize)>> = Vec::new();
        let real: Vec<(i64, usize)> = self.real_cols().iter().map(|&c| (1, c)).collect();
        gates.push(real);
        for i in &self.inter {
            let t = terms_of(&i.multiplicity);
            assert!(t.iter().all(|&(_, c)| c < self.w));
            if !gates.contains(&t) {
                gates.push(t);
            }
        }
        gates
    }

    fn covered_air(&self) -> BoxAir {
        match self.chip {
            chip::BALU => self.air_with(chips::balu::BaluConstraints::default()),
            chip::XALU => self.air_with(chips::xalu::XaluConstraints),
            chip::SELECT => self.air_with(chips::select::SelectConstraints),
            chip::BITDEC => self.air_with(chips::bitdec::BitDecConstraints),
            chip::LANES => self.air_with(chips::lanes::constraints(true)),
            chip::B3L => self.air_with(blake3_lean::HeadConstraints::default()),
            chip::MUX => self.air_with(chips::mux::MuxConstraints::default()),
            _ => self.air_with(EmptyConstraints),
        }
    }

    fn air_with<CS: ConstraintSet<F, E> + 'static>(&self, inner: CS) -> BoxAir {
        let inner_count = inner.meta().len();
        Box::new(build_lfm_air(
            self.width + self.extra(),
            self.covered_interactions(),
            &air_options(),
            Covered {
                inner,
                inner_count,
                w: self.w,
                e: self.extra(),
                real: self.real_cols(),
                gates: self.gates(),
            },
            self.name,
            [0u8; 32],
            0,
        ))
    }
}

/// A covered row's three slots: its line fetched, and its place on the chain.
fn cover_slots(
    tag: u64,
    line: usize,
    frame: usize,
    fetched: &[usize],
    real: Multiplicity,
) -> [BusInteraction; 3] {
    let mut token = vec![BusValue::constant(tag), direct(line)];
    token.extend(fetched.iter().map(|&c| direct(c)));
    [
        BusInteraction::new(FETCH_BUS, real.clone(), token, false),
        BusInteraction::new(
            STATE_BUS,
            real.clone(),
            vec![direct(line), direct(frame)],
            false,
        ),
        BusInteraction::new(STATE_BUS, real, vec![next_line(line), direct(frame)], true),
    ]
}

fn specs() -> Vec<Spec> {
    use layout as l;
    let sel = |first: usize, n: usize| (first..first + n).collect::<Vec<_>>();
    vec![
        Spec::new(
            "J1_CONST",
            chip::CONST,
            l::const_::PREP_WIDTH,
            chips::const_::cols::NUM_COLUMNS,
            chips::const_::bus_interactions(),
            &[],
            &[],
        ),
        Spec::new(
            "J1_BALU",
            chip::BALU,
            l::balu::PREP_WIDTH,
            chips::balu::cols::NUM_COLUMNS,
            chips::balu::bus_interactions(),
            &sel(l::balu::SEL_ADD, l::balu::NUM_SELECTORS),
            &[],
        ),
        Spec::new(
            "J1_XALU",
            chip::XALU,
            l::xalu::PREP_WIDTH,
            chips::xalu::cols::NUM_COLUMNS,
            chips::xalu::bus_interactions(),
            &sel(l::xalu::SEL_ADD, l::xalu::NUM_SELECTORS),
            &[],
        ),
        Spec::new(
            "J1_SELECT",
            chip::SELECT,
            l::select::PREP_WIDTH,
            chips::select::cols::NUM_COLUMNS,
            chips::select::bus_interactions(),
            &[l::select::IS_REAL],
            &[],
        ),
        Spec::new(
            "J1_BITDEC",
            chip::BITDEC,
            l::bitdec::PREP_WIDTH,
            chips::bitdec::cols::NUM_COLUMNS,
            chips::bitdec::bus_interactions(),
            &[l::bitdec::IS_REAL],
            &[],
        ),
        Spec::new(
            "J1_LANES",
            chip::LANES,
            l::lanes::PREP_WIDTH,
            chips::lanes::cols::NUM_COLUMNS,
            chips::lanes::bus_interactions(),
            &[l::lanes::MODE_PACK, l::lanes::MODE_UNPACK],
            &[],
        ),
        Spec::new(
            "J1_HINT",
            chip::HINT,
            l::hint::PREP_WIDTH,
            chips::hint::cols::NUM_COLUMNS,
            chips::hint::bus_interactions(),
            &[],
            &[],
        ),
        Spec::new(
            "J1_PUBLIC",
            chip::PUBLIC,
            l::public::PREP_WIDTH,
            chips::public::cols::NUM_COLUMNS,
            chips::public::bus_interactions(),
            &[l::public::IS_REAL],
            &[],
        ),
        Spec::new(
            "J1_HEAD",
            chip::B3L,
            l::b3l::PREP_WIDTH,
            blake3_lean::head::NUM_COLUMNS,
            blake3_lean::head_interactions(),
            &[l::b3l::MU],
            &[l::b3l::TAG],
        ),
        Spec::new(
            "J1_MUX",
            chip::MUX,
            l::mux::PREP_WIDTH,
            chips::mux::cols::NUM_COLUMNS,
            chips::mux::bus_interactions(),
            &[l::mux::IS_REAL],
            &[],
        ),
    ]
}

/// Which program chip a level-1 table holds the rows of (`None`: a table no
/// instruction writes, the same in both arms).
fn chip_of_table(name: &str) -> Option<usize> {
    Some(match name {
        "LFM_CONST" => chip::CONST,
        "LFM_BALU" => chip::BALU,
        "LFM_XALU" => chip::XALU,
        "LFM_SELECT" => chip::SELECT,
        "LFM_BITDEC" => chip::BITDEC,
        "LFM_LANES" => chip::LANES,
        "LFM_HINT" => chip::HINT,
        "LFM_PUBLIC" => chip::PUBLIC,
        "B3L_HEAD" => chip::B3L,
        "LEAN_MUX" => chip::MUX,
        "LFM_RANGE" | "B3L_ROUND" | "B3L_XOR" => return None,
        other => panic!("J1 does not cover {other}"),
    })
}

// --------------------------- the import and call tables ---------------------

/// Import columns.
mod imp {
    pub const REAL: usize = 0;
    pub const LINE: usize = 1;
    pub const FRAME: usize = 2;
    pub const DST: usize = 3;
    pub const SRC: usize = 4;
    pub const V0: usize = 5;
    pub const MULT: usize = 9;
    pub const WIDTH: usize = 10;
}

fn import_air() -> BoxAir {
    let cell = |addr: BusValue| {
        let mut v = vec![addr];
        v.extend((0..4).map(|k| direct(imp::V0 + k)));
        v
    };
    let real = || Multiplicity::Column(imp::REAL);
    let mut inter = vec![
        BusInteraction::new(BusId::LfmMem, real(), cell(direct(imp::SRC)), false),
        BusInteraction::new(
            BusId::LfmMem,
            Multiplicity::Column(imp::MULT),
            cell(plus(imp::DST, imp::FRAME)),
            true,
        ),
    ];
    inter.extend(cover_slots(
        IMPORT_TAG,
        imp::LINE,
        imp::FRAME,
        &[imp::DST],
        real(),
    ));
    Box::new(build_lfm_air(
        imp::WIDTH,
        inter,
        &air_options(),
        Covered {
            inner: EmptyConstraints,
            inner_count: 0,
            w: imp::WIDTH,
            e: 0,
            real: vec![imp::REAL],
            gates: vec![vec![(1, imp::REAL)], vec![(1, imp::MULT)]],
        },
        "J1_IMPORT",
        [0u8; 32],
        0,
    ))
}

/// Call columns: `REAL, START, FRAME, END`.
fn call_air() -> BoxAir {
    let token = |line: usize| vec![direct(line), direct(2)];
    Box::new(build_lfm_air(
        4,
        vec![
            BusInteraction::new(STATE_BUS, Multiplicity::Column(0), token(1), true),
            BusInteraction::new(STATE_BUS, Multiplicity::Column(0), token(3), false),
        ],
        &air_options(),
        EmptyConstraints,
        "J1_CALL",
        [0u8; 32],
        0,
    ))
}

/// A chip's routine table: `LINE`, the `fields` fetched columns, `USES`.
fn routine_air(name: &'static str, tag: u64, fields: usize) -> BoxAir {
    let mut token = vec![BusValue::constant(tag)];
    token.extend((0..=fields).map(direct));
    Box::new(build_lfm_air(
        fields + 2,
        vec![BusInteraction::new(
            FETCH_BUS,
            Multiplicity::Column(fields + 1),
            token,
            true,
        )],
        &air_options(),
        EmptyConstraints,
        name,
        [0u8; 32],
        0,
    ))
}

// --------------------------------- the plan ---------------------------------

/// One run of a routine: a part of level 1's walk.
#[derive(Default)]
struct Seg {
    /// `(chip, row of the chip)` a line, in the walk's order.
    rows: Vec<(u8, u32)>,
    /// The cells it writes.
    own: u32,
    /// The outside cells it reads, in the order it first reads them, and how
    /// often.
    imports: Vec<(u32, u32)>,
    routine: usize,
    line0: u32,
    frame: u32,
}

struct Routine {
    rep: usize,
    uses: u32,
}

/// Each chip's covered instruction cells, by chip row.
struct ChipPlan {
    spec: usize,
    /// `(table, first chip row)`.
    tables: Vec<(usize, usize)>,
    addr: Vec<Vec<AtomicU32>>,
    count: Vec<Vec<AtomicU32>>,
    line: Vec<AtomicU32>,
    frame: Vec<AtomicU32>,
    real: usize,
}

struct Plan {
    segs: Vec<Seg>,
    routines: Vec<Routine>,
    chips: Vec<Option<ChipPlan>>,
    /// Old address -> `(chip, address use, chip row)` that writes it.
    writer: Vec<u64>,
    owner: Vec<u16>,
    offset: Vec<u32>,
}

const NO_WRITER: u64 = u64::MAX;
fn pack_writer(chip: usize, k: usize, row: usize) -> u64 {
    ((chip as u64) << 56) | ((k as u64) << 40) | row as u64
}
fn unpack_writer(w: u64) -> (usize, usize, usize) {
    (
        (w >> 56) as usize,
        ((w >> 40) & 0xffff) as usize,
        (w & 0xff_ffff_ffff) as usize,
    )
}

/// A chip's instruction cell, today's.
struct Cells<'a> {
    parts: Vec<(usize, Vec<&'a [FE]>)>,
}

impl Cells<'_> {
    #[inline]
    fn at(&self, row: usize, col: usize) -> u64 {
        let mut k = self.parts.len() - 1;
        while self.parts[k].0 > row {
            k -= 1;
        }
        canon(&self.parts[k].1[col][row - self.parts[k].0])
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Use {
    None,
    Read(u32),
    Write,
}

fn use_of(a: &AddrUse, addr: u64, cell: &impl Fn(usize) -> u64) -> Use {
    let reads: i64 = a
        .reads
        .iter()
        .flatten()
        .map(|&(c, col)| c * cell(col) as i64)
        .sum();
    match reads {
        0 if a.count.is_some() && addr != 0 => Use::Write,
        0 => Use::None,
        n => Use::Read(u32::try_from(n).expect("a read count")),
    }
}

fn mix(h: &mut [u64; 2], v: u64) {
    h[0] = (h[0] ^ v)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .rotate_left(29);
    h[1] = (h[1].rotate_left(17) ^ v).wrapping_mul(0xD6E8_FEB8_6659_FD93);
}

type ChipPlans<'k> = (Vec<Option<ChipPlan>>, Vec<Option<Cells<'k>>>);

/// Every chip's empty covered cells, and today's cells to read from.
fn chip_plans<'k>(kept: &'k Kept, specs: &[Spec]) -> Result<ChipPlans<'k>, String> {
    let airs = kept.artifacts.airs();
    let refs = airs.air_refs();
    let mut chips: Vec<Option<ChipPlan>> = (0..NUM_CHIPS).map(|_| None).collect();
    let mut cells: Vec<Option<Cells>> = (0..NUM_CHIPS).map(|_| None).collect();
    let mut real = [0usize; NUM_CHIPS];
    for &c in &kept.seq {
        real[c as usize] += 1;
    }
    for (s, spec) in specs.iter().enumerate() {
        let c = spec.chip;
        let mut tables = Vec::new();
        let mut parts = Vec::new();
        let mut at = 0usize;
        for (t, air) in refs.iter().enumerate() {
            if chip_of_table(air.name()) != Some(c) {
                continue;
            }
            let cols: Vec<&[FE]> = kept.artifacts.evaluated[t]
                .iter()
                .map(|m| m.evals())
                .collect();
            if cols.len() != spec.w {
                return Err(format!("{}: {} instruction columns", spec.name, cols.len()));
            }
            tables.push((t, at));
            parts.push((at, cols));
            at += 1usize << kept.artifacts.table_num_vars[t];
        }
        if real[c] > at {
            return Err(format!("{}: {} rows in tables of {at}", spec.name, real[c]));
        }
        let zeros = |n: usize| -> Vec<AtomicU32> { (0..n).map(|_| AtomicU32::new(0)).collect() };
        let counts = spec.addrs.len();
        chips[c] = Some(ChipPlan {
            spec: s,
            tables,
            addr: (0..counts)
                .into_par_iter()
                .map(|_| zeros(real[c]))
                .collect(),
            count: (0..counts)
                .into_par_iter()
                .map(|k| {
                    zeros(if spec.addrs[k].count.is_some() {
                        real[c]
                    } else {
                        0
                    })
                })
                .collect(),
            line: zeros(real[c]),
            frame: zeros(real[c]),
            real: real[c],
        });
        cells[c] = Some(Cells { parts });
    }
    if let Some(c) = (0..NUM_CHIPS).find(|&c| real[c] > 0 && chips[c].is_none()) {
        return Err(format!("J1 does not cover chip {c}"));
    }
    Ok((chips, cells))
}

fn plan(kept: &Kept, specs: &[Spec]) -> Result<Plan, String> {
    let t0 = Instant::now();
    let (chips, cells) = chip_plans(kept, specs)?;
    let cell = |c: usize, row: usize, col: usize| cells[c].as_ref().expect("a chip").at(row, col);
    let spec_of = |c: usize| &specs[chips[c].as_ref().expect("a chip").spec];

    // The walk cut into runs; every constant's row goes to the front's run.
    let mut segs: Vec<Seg> = (0..kept.ends.len() + 1).map(|_| Seg::default()).collect();
    let mut at = [0usize; NUM_CHIPS];
    let mut s = 0usize;
    let mut consts_moved = 0usize;
    for (i, &c) in kept.seq.iter().enumerate() {
        while s < kept.ends.len() && i >= kept.ends[s] {
            s += 1;
        }
        let c = c as usize;
        let ordinal = at[c];
        at[c] += 1;
        let row = match kept.page.as_ref() {
            Some(p) => p.inv.as_ref().ok_or("J1: a page order without inverse")?[c][ordinal],
            None => ordinal as u32,
        };
        let to = if c == chip::CONST {
            consts_moved += usize::from(s > 0);
            0
        } else {
            s
        };
        segs[to].rows.push((c as u8, row));
    }
    // What each run writes.
    let mut writer = vec![NO_WRITER; kept.num_addrs];
    let mut owner = vec![u16::MAX; kept.num_addrs];
    let mut offset = vec![0u32; kept.num_addrs];
    for (s, seg) in segs.iter_mut().enumerate() {
        for &(c, row) in &seg.rows {
            let (c, row) = (c as usize, row as usize);
            let spec = spec_of(c);
            for (k, a) in spec.addrs.iter().enumerate() {
                if a.count.is_none() {
                    continue;
                }
                let addr = cell(c, row, a.col);
                if use_of(a, addr, &|col| cell(c, row, col)) == Use::Write {
                    let x = addr as usize;
                    if writer[x] != NO_WRITER {
                        return Err(format!("J1: address {x} written twice"));
                    }
                    // Offset 0 of a frame is no cell: an absent output's.
                    seg.own += 1;
                    writer[x] = pack_writer(c, k, row);
                    owner[x] = s as u16;
                    offset[x] = seg.own;
                }
            }
        }
    }
    let t1 = t0.elapsed().as_secs_f64();
    // What each run reads, its imports, and its body's digest.
    let own_reads: Vec<AtomicU32> = (0..kept.num_addrs).map(|_| AtomicU32::new(0)).collect();
    let importers: Vec<AtomicU32> = (0..kept.num_addrs).map(|_| AtomicU32::new(0)).collect();
    let total: Vec<AtomicU32> = (0..kept.num_addrs).map(|_| AtomicU32::new(0)).collect();
    let digests: Vec<[u64; 2]> = segs
        .par_iter_mut()
        .enumerate()
        .map(|(s, seg)| -> Result<[u64; 2], String> {
            let mut seen: HashMap<u32, u32> = HashMap::new();
            let mut h = [1u64, 2u64];
            let own = seg.own;
            for &(c, row) in &seg.rows {
                let (c, row) = (c as usize, row as usize);
                let plan = chips[c].as_ref().expect("a chip");
                let spec = &specs[plan.spec];
                mix(&mut h, c as u64);
                for (k, a) in spec.addrs.iter().enumerate() {
                    let addr = cell(c, row, a.col);
                    let new = match use_of(a, addr, &|col| cell(c, row, col)) {
                        Use::None => 0,
                        Use::Write => offset[addr as usize],
                        Use::Read(n) => {
                            let x = addr as usize;
                            if writer[x] == NO_WRITER {
                                return Err(format!("J1: address {x} is read, never written"));
                            }
                            total[x].fetch_add(n, Relaxed);
                            if owner[x] as usize == s {
                                own_reads[x].fetch_add(n, Relaxed);
                                offset[x]
                            } else {
                                let next = seg.imports.len() as u32;
                                let at = *seen.entry(x as u32).or_insert(next);
                                if at == next {
                                    seg.imports.push((x as u32, 0));
                                    importers[x].fetch_add(1, Relaxed);
                                }
                                seg.imports[at as usize].1 += n;
                                own + 1 + at
                            }
                        }
                    };
                    plan.addr[k][row].store(new, Relaxed);
                    mix(&mut h, u64::from(new));
                }
                for &col in &spec.fetched {
                    if !spec.addrs.iter().any(|a| a.col == col) {
                        mix(&mut h, cell(c, row, col));
                    }
                }
            }
            mix(&mut h, u64::from(own));
            mix(&mut h, seg.imports.len() as u64);
            Ok(h)
        })
        .collect::<Result<_, _>>()?;
    let t2 = t0.elapsed().as_secs_f64();
    // The routines, their lines, the calls' frames.
    let mut routines: Vec<Routine> = Vec::new();
    let mut line_of: Vec<u32> = Vec::new();
    let (mut lines, mut frame) = (0u32, 0u32);
    for s in 0..segs.len() {
        let len = (segs[s].rows.len() + segs[s].imports.len()) as u32;
        let r = match routines.iter().position(|r| digests[r.rep] == digests[s]) {
            Some(r) => {
                routines[r].uses += 1;
                r
            }
            None => {
                routines.push(Routine { rep: s, uses: 1 });
                line_of.push(lines);
                // One line number between two routines is no line: an end is
                // no start.
                lines += len + 1;
                routines.len() - 1
            }
        };
        let seg = &mut segs[s];
        seg.routine = r;
        seg.line0 = line_of[r];
        seg.frame = frame;
        frame += seg.own + seg.imports.len() as u32 + 1;
    }
    // The write counts: the run's own reads, and one a run that imports it.
    let wrong = AtomicU32::new(0);
    segs.par_iter().for_each(|seg| {
        let first = seg.line0 + seg.imports.len() as u32;
        for (j, &(c, row)) in seg.rows.iter().enumerate() {
            let (c, row) = (c as usize, row as usize);
            let plan = chips[c].as_ref().expect("a chip");
            plan.line[row].store(first + j as u32, Relaxed);
            plan.frame[row].store(seg.frame, Relaxed);
            for (k, a) in specs[plan.spec].addrs.iter().enumerate() {
                let Some(count) = a.count else { continue };
                let addr = cell(c, row, a.col);
                if use_of(a, addr, &|col| cell(c, row, col)) == Use::Write {
                    let x = addr as usize;
                    if cell(c, row, count) != u64::from(total[x].load(Relaxed)) {
                        wrong.fetch_add(1, Relaxed);
                    }
                    plan.count[k][row].store(
                        own_reads[x].load(Relaxed) + importers[x].load(Relaxed),
                        Relaxed,
                    );
                }
            }
        }
    });
    // What a design with a fixed program would still do for a block: a row's
    // line is its routine's first line plus its place, its frame the call's.
    let t3 = Instant::now();
    segs.par_iter().for_each(|seg| {
        let first = seg.line0 + seg.imports.len() as u32;
        for (j, &(c, row)) in seg.rows.iter().enumerate() {
            let plan = chips[c as usize].as_ref().expect("a chip");
            plan.line[row as usize].store(first + j as u32, Relaxed);
            plan.frame[row as usize].store(seg.frame, Relaxed);
        }
    });
    eprintln!(
        "J1 LINES AND FRAMES ALONE: {:.4}s on {} threads",
        t3.elapsed().as_secs_f64(),
        rayon::current_num_threads()
    );
    if wrong.load(Relaxed) != 0 {
        return Err(format!(
            "J1: {} write counts are not the reads",
            wrong.load(Relaxed)
        ));
    }
    let imports: usize = segs.iter().map(|s| s.imports.len()).sum();
    eprintln!(
        "J1 PLAN: {} runs, {} routines ({} of the {} groups' bodies distinct), {} rows, {} import \
         rows, {} lines, {} constants moved to the front, {} cells; {:.2}s {:.2}s {:.2}s",
        segs.len(),
        routines.len(),
        routines
            .iter()
            .filter(|r| r.rep > 0 && r.rep + 1 < segs.len())
            .count(),
        segs.len() - 2,
        kept.seq.len(),
        imports,
        lines,
        consts_moved,
        frame,
        t1,
        t2 - t1,
        t0.elapsed().as_secs_f64() - t2
    );
    for (s, seg) in segs.iter().enumerate() {
        let mut by = [0usize; NUM_CHIPS];
        for &(c, _) in &seg.rows {
            by[c as usize] += 1;
        }
        eprintln!(
            "J1 RUN {s}: routine {} lines {} imports {} own cells {} by chip {by:?}",
            seg.routine,
            seg.rows.len(),
            seg.imports.len(),
            seg.own
        );
    }
    Ok(Plan {
        segs,
        routines,
        chips,
        writer,
        owner,
        offset,
    })
}

// -------------------------------- the arms ----------------------------------

struct ArmTable {
    name: String,
    air: usize,
    width: usize,
    log: usize,
    src: Src,
    /// The program chip and first chip row it holds, for the forgeries.
    chip: Option<(usize, usize)>,
}

/// An arm: its AIRs, its level-1 tables, then its routine tables.
struct Arm<'a> {
    airs: Vec<AirRef<'a>>,
    tables: Vec<ArmTable>,
    main: usize,
}

enum AirRef<'a> {
    Level1(DynLfmAir<'a>),
    Own(BoxAir),
}

impl AirRef<'_> {
    fn get(&self) -> DynLfmAir<'_> {
        match self {
            AirRef::Level1(a) => *a,
            AirRef::Own(a) => &**a,
        }
    }
}

fn load(v: &AtomicU32) -> FE {
    FE::from(u64::from(v.load(Relaxed)))
}

/// `n` real rows cut into tables: powers of two, the last one padded.
fn cut(n: usize) -> Vec<usize> {
    const CAP: usize = 1 << 20;
    let mut out = Vec::new();
    let mut left = n.max(1);
    while left > 0 {
        let up = left.next_power_of_two().max(16);
        let down = up / 2;
        let rows = if up > CAP {
            CAP
        } else if up - left > up / 8 && down >= 1 << 14 {
            down
        } else {
            up
        };
        out.push(rows);
        left = left.saturating_sub(rows);
    }
    out
}

fn control<'a>(kept: &Kept, airs: &'a super::WlfmAirs) -> Arm<'a> {
    let refs = airs.air_refs();
    let tables = refs
        .iter()
        .enumerate()
        .map(|(t, air)| ArmTable {
            name: air.name().to_string(),
            air: t,
            width: air.trace_layout().0,
            log: kept.artifacts.table_num_vars[t] as usize,
            src: kept.tables[t].clone(),
            chip: None,
        })
        .collect::<Vec<_>>();
    Arm {
        main: tables.len(),
        airs: refs.into_iter().map(AirRef::Level1).collect(),
        tables,
    }
}

fn narrow(columns: &[Vec<FE>]) -> Result<NarrowColumns, String> {
    let refs: Vec<&[FE]> = columns.iter().map(Vec::as_slice).collect();
    pack_prefix(&refs).ok_or_else(|| "J1: columns of two heights".to_string())
}

/// Level 1's tables with each chip's covered columns, by `chips`; the seconds
/// its line and frame columns alone took.
fn chip_tables<'a>(
    kept: &Kept,
    airs: &'a super::WlfmAirs,
    specs: &[Spec],
    chips: &[Option<ChipPlan>],
    own: &mut Vec<AirRef<'a>>,
    tables: &mut Vec<ArmTable>,
) -> Result<f64, String> {
    let refs = airs.air_refs();
    let mut two_columns = 0f64;
    for (t, air) in refs.iter().enumerate() {
        let log = kept.artifacts.table_num_vars[t] as usize;
        let Some(c) = chip_of_table(air.name()) else {
            own.push(AirRef::Level1(*air));
            tables.push(ArmTable {
                name: air.name().to_string(),
                air: own.len() - 1,
                width: air.trace_layout().0,
                log,
                src: kept.tables[t].clone(),
                chip: None,
            });
            continue;
        };
        let cp = chips[c].as_ref().ok_or("J1: a chip without a plan")?;
        let spec = &specs[cp.spec];
        let first = cp
            .tables
            .iter()
            .find(|(at, _)| *at == t)
            .map(|&(_, first)| first)
            .ok_or("J1: a table without rows")?;
        let rows = 1usize << log;
        let real = cp.real.saturating_sub(first).min(rows);
        let from = |v: &[AtomicU32]| -> Vec<FE> {
            let mut out: Vec<FE> = v[first.min(v.len())..(first + real).min(v.len())]
                .iter()
                .map(load)
                .collect();
            out.resize(rows, FE::zero());
            out
        };
        let mut columns: Vec<Vec<FE>> = (0..spec.w)
            .into_par_iter()
            .map(|col| {
                if let Some(k) = spec.addrs.iter().position(|a| a.col == col) {
                    return from(&cp.addr[k]);
                }
                if let Some(k) = spec.addrs.iter().position(|a| a.count == Some(col)) {
                    return from(&cp.count[k]);
                }
                kept.artifacts.evaluated[t][col].evals().to_vec()
            })
            .collect();
        let t2 = Instant::now();
        let two: Vec<Vec<FE>> = [&cp.line, &cp.frame].into_par_iter().map(|v| from(v)).collect();
        std::hint::black_box(narrow(&two)?);
        two_columns += t2.elapsed().as_secs_f64();
        columns.extend(two);
        if spec.real.is_empty() {
            let mut flag = vec![FE::one(); real];
            flag.resize(rows, FE::zero());
            columns.push(flag);
        }
        let src = match &kept.tables[t] {
            Src::Records(r) => Src::Records(Records(Arc::new(CoverRecords {
                prefix: narrow(&columns)?,
                values: r.clone(),
            }))),
            Src::Narrow(p) => {
                let (n, mut widths, mut data) = narrow(&columns)?.into_parts();
                widths.extend(&p.widths()[spec.w..]);
                data.extend(&p.data()[p.offsets()[spec.w] as usize..]);
                Src::Narrow(Arc::new(
                    NarrowColumns::from_parts(n, widths, data).ok_or("J1: a head's columns")?,
                ))
            }
            Src::Wide(cols) => {
                columns.extend(cols[spec.w..].iter().cloned());
                Src::Wide(Arc::new(columns))
            }
        };
        own.push(AirRef::Own(spec.covered_air()));
        tables.push(ArmTable {
            name: spec.name.to_string(),
            air: own.len() - 1,
            width: spec.width + spec.extra(),
            log,
            src,
            chip: Some((c, first)),
        });
    }
    Ok(two_columns)
}

/// A chip's routine tables: its `lines`, `(chip row that shows it, uses)`.
fn line_tables<'a>(
    kept: &Kept,
    spec: &Spec,
    cp: &ChipPlan,
    lines: &[(u32, u32)],
    own: &mut Vec<AirRef<'a>>,
    tables: &mut Vec<ArmTable>,
) -> Result<(), String> {
    if lines.is_empty() {
        return Ok(());
    }
    let field = |col: usize, row: usize| -> FE {
        if let Some(k) = spec.addrs.iter().position(|a| a.col == col) {
            return load(&cp.addr[k][row]);
        }
        let &(t, first) = cp
            .tables
            .iter()
            .rev()
            .find(|(_, first)| *first <= row)
            .expect("a table");
        kept.artifacts.evaluated[t][col].evals()[row - first]
    };
    let mut at = 0usize;
    for rows_in in cut(lines.len()) {
        let part = &lines[at.min(lines.len())..(at + rows_in).min(lines.len())];
        let columns: Vec<Vec<FE>> = (0..spec.fetched.len() + 2)
            .into_par_iter()
            .map(|c| {
                let mut col: Vec<FE> = part
                    .iter()
                    .map(|&(row, uses)| {
                        if c == 0 {
                            load(&cp.line[row as usize])
                        } else if c <= spec.fetched.len() {
                            field(spec.fetched[c - 1], row as usize)
                        } else {
                            FE::from(u64::from(uses))
                        }
                    })
                    .collect();
                col.resize(rows_in, FE::zero());
                col
            })
            .collect();
        own.push(AirRef::Own(routine_air(
            "J1_ROUTINE",
            spec.tag(),
            spec.fetched.len(),
        )));
        tables.push(ArmTable {
            name: format!("{}_LINES", spec.name),
            air: own.len() - 1,
            width: spec.fetched.len() + 2,
            log: rows_in.ilog2() as usize,
            src: Src::Narrow(Arc::new(narrow(&columns)?)),
            chip: Some((spec.chip, at)),
        });
        at += rows_in;
    }
    Ok(())
}

fn covered<'a>(
    kept: &Kept,
    airs: &'a super::WlfmAirs,
    specs: &[Spec],
    plan: &Plan,
) -> Result<Arm<'a>, String> {
    let t0 = Instant::now();
    let mut own: Vec<AirRef<'a>> = Vec::new();
    let mut tables: Vec<ArmTable> = Vec::new();
    let two_columns = chip_tables(kept, airs, specs, &plan.chips, &mut own, &mut tables)?;
    // The import rows.
    let row_of = |c: usize, row: usize| -> Vec<u64> {
        let cp = plan.chips[c].as_ref().expect("a chip");
        let &(t, first) = cp
            .tables
            .iter()
            .rev()
            .find(|(_, first)| *first <= row)
            .expect("a table");
        kept.tables[t].row(row - first)
    };
    let imports: Vec<(usize, u32, u32, u32)> = plan
        .segs
        .iter()
        .enumerate()
        .flat_map(|(s, seg)| {
            seg.imports
                .iter()
                .enumerate()
                .map(move |(k, &(x, n))| (s, k as u32, x, n))
        })
        .collect();
    let rows: Vec<[FE; imp::WIDTH]> = imports
        .par_iter()
        .map(|&(s, k, x, n)| {
            let seg = &plan.segs[s];
            let (c, a, row) = unpack_writer(plan.writer[x as usize]);
            let spec = &specs[plan.chips[c].as_ref().expect("a chip").spec];
            let cells = row_of(c, row);
            let send = spec
                .inter
                .iter()
                .find(|i| {
                    i.is_sender
                        && i.bus_id == u64::from(BusId::LfmMem)
                        && column_of(&i.values[0]) == spec.addrs[a].col
                })
                .expect("a send");
            let mut out = [FE::zero(); imp::WIDTH];
            out[imp::REAL] = FE::one();
            out[imp::LINE] = FE::from(u64::from(seg.line0 + k));
            out[imp::FRAME] = FE::from(u64::from(seg.frame));
            out[imp::DST] = FE::from(u64::from(seg.own + 1 + k));
            out[imp::SRC] = FE::from(u64::from(
                plan.segs[plan.owner[x as usize] as usize].frame + plan.offset[x as usize],
            ));
            for l in 0..4 {
                out[imp::V0 + l] = value_at(&send.values[1 + l], &cells);
            }
            out[imp::MULT] = FE::from(u64::from(n));
            out
        })
        .collect();
    let mut at = 0usize;
    for rows_in in cut(rows.len()) {
        let part = &rows[at.min(rows.len())..(at + rows_in).min(rows.len())];
        let columns: Vec<Vec<FE>> = (0..imp::WIDTH)
            .into_par_iter()
            .map(|c| {
                let mut col: Vec<FE> = part.iter().map(|r| r[c]).collect();
                col.resize(rows_in, FE::zero());
                col
            })
            .collect();
        own.push(AirRef::Own(import_air()));
        tables.push(ArmTable {
            name: "J1_IMPORT".into(),
            air: own.len() - 1,
            width: imp::WIDTH,
            log: rows_in.ilog2() as usize,
            src: Src::Narrow(Arc::new(narrow(&columns)?)),
            chip: Some((IMPORT, at)),
        });
        at += rows_in;
    }
    // The calls.
    let n = plan.segs.len().next_power_of_two().max(16);
    let mut columns = vec![vec![FE::zero(); n]; 4];
    for (s, seg) in plan.segs.iter().enumerate() {
        let len = (seg.rows.len() + seg.imports.len()) as u32;
        columns[0][s] = FE::one();
        columns[1][s] = FE::from(u64::from(seg.line0));
        columns[2][s] = FE::from(u64::from(seg.frame));
        columns[3][s] = FE::from(u64::from(seg.line0 + len));
    }
    own.push(AirRef::Own(call_air()));
    tables.push(ArmTable {
        name: "J1_CALL".into(),
        air: own.len() - 1,
        width: 4,
        log: n.ilog2() as usize,
        src: Src::Narrow(Arc::new(narrow(&columns)?)),
        chip: None,
    });
    let main = tables.len();
    // The routine tables, a chip's lines together.
    for spec in specs {
        let cp = plan.chips[spec.chip].as_ref().ok_or("J1: a chip")?;
        let lines: Vec<(u32, u32)> = plan
            .routines
            .iter()
            .flat_map(|r| {
                let uses = r.uses;
                plan.segs[r.rep]
                    .rows
                    .iter()
                    .filter(|(c, _)| *c as usize == spec.chip)
                    .map(move |&(_, row)| (row, uses))
            })
            .collect();
        line_tables(kept, spec, cp, &lines, &mut own, &mut tables)?;
    }
    let lines: Vec<(u32, u32, u32)> = plan
        .routines
        .iter()
        .flat_map(|r| {
            let seg = &plan.segs[r.rep];
            (0..seg.imports.len() as u32).map(move |k| (seg.line0 + k, seg.own + 1 + k, r.uses))
        })
        .collect();
    let mut at = 0usize;
    for rows_in in cut(lines.len()) {
        let part = &lines[at.min(lines.len())..(at + rows_in).min(lines.len())];
        let mut columns = vec![vec![FE::zero(); rows_in]; 3];
        for (i, &(line, dst, uses)) in part.iter().enumerate() {
            columns[0][i] = FE::from(u64::from(line));
            columns[1][i] = FE::from(u64::from(dst));
            columns[2][i] = FE::from(u64::from(uses));
        }
        own.push(AirRef::Own(routine_air("J1_ROUTINE", IMPORT_TAG, 1)));
        tables.push(ArmTable {
            name: "J1_IMPORT_LINES".into(),
            air: own.len() - 1,
            width: 3,
            log: rows_in.ilog2() as usize,
            src: Src::Narrow(Arc::new(narrow(&columns)?)),
            chip: Some((IMPORT, at)),
        });
        at += rows_in;
    }
    eprintln!(
        "J1 COVERED BUILT: {:.2}s, the line and frame columns alone {two_columns:.3}s",
        t0.elapsed().as_secs_f64()
    );
    Ok(Arm {
        airs: own,
        tables,
        main,
    })
}

fn value_at(v: &BusValue, cells: &[u64]) -> FE {
    match v {
        BusValue::Packed {
            start_column,
            packing: Packing::Direct,
        } => FE::from(cells[*start_column]),
        BusValue::Linear(terms) => terms.iter().fold(FE::zero(), |acc, t| {
            acc + match t {
                LinearTerm::Column {
                    coefficient,
                    column,
                } => signed(*coefficient) * FE::from(cells[*column]),
                LinearTerm::ColumnUnsigned {
                    coefficient,
                    column,
                } => FE::from(*coefficient) * FE::from(cells[*column]),
                LinearTerm::Constant(c) => signed(*c),
            }
        }),
        _ => panic!("J1: a packed value of a level-1 chip"),
    }
}

fn signed(v: i64) -> FE {
    match u64::try_from(v) {
        Ok(v) => FE::from(v),
        Err(_) => -FE::from(v.unsigned_abs()),
    }
}

// ------------------------------- prove, verify ------------------------------

struct Run {
    prep: f64,
    phase_a: f64,
    phase_b: f64,
    peak: f64,
    proved: Proved,
}

struct Frame {
    shapes: Vec<(usize, usize)>,
    sizes: Vec<usize>,
    config: ChainConfig,
}

/// The arm's groups: level 1's tables cut as level 1's, then (`all`) the
/// routine tables' own.
fn frame(kept: &Kept, arm: &Arm<'_>, all: bool) -> Result<Frame, String> {
    let n = if all { arm.tables.len() } else { arm.main };
    let shapes: Vec<(usize, usize)> = arm.tables[..n].iter().map(|t| (t.width, t.log)).collect();
    let a = &kept.artifacts;
    let config = super::wlfm_config_levers(a.rate, &a.levers(), a.rounds, &shapes)?;
    let groups = |s: &[(usize, usize)]| {
        multilinear_block::block_groups(s, config.format.stack, wlfm_group_polys())
            .map_err(|e| format!("groups: {e:?}"))
    };
    let mut sizes = groups(&shapes[..arm.main])?;
    if n > arm.main {
        sizes.extend(groups(&shapes[arm.main..])?);
    }
    Ok(Frame {
        shapes,
        sizes,
        config,
    })
}

fn gib(b: u64) -> f64 {
    b as f64 / (1u64 << 30) as f64
}

/// One prove, on the level path's own functions and settings
/// (`prove_traces_under`, `WlfmProving::Streamed`, no prepared stack).
fn prove(kept: &Kept, arm: &Arm<'_>, f: &Frame, label: &str) -> Result<Run, String> {
    let layouts: Vec<TableLayout<'_, F, E>> = arm.tables[..f.shapes.len()]
        .par_iter()
        .map(|t| layout_of(arm.airs[t.air].get(), t.width, t.log).map_err(|e| format!("{e:?}")))
        .collect::<Result<_, _>>()?;
    // The columns a prove consumes, copied before the clock.
    let sources: Vec<Src> = arm.tables[..f.shapes.len()]
        .par_iter()
        .map(|t| match &t.src {
            Src::Records(r) => Src::Records(r.clone()),
            Src::Narrow(p) => Src::Narrow(Arc::new(p.as_ref().clone())),
            Src::Wide(c) => Src::Wide(Arc::new(c.as_ref().clone())),
        })
        .collect();
    // Where the uploads start from: the pinned pool or pageable memory.
    let (mut pinned, mut pageable) = (0usize, 0usize);
    let mut tally = |ptr: *const u8, bytes: usize| {
        if bytes > 0 && multilinear::pinned::is_pinned(ptr, bytes) {
            pinned += bytes;
        } else {
            pageable += bytes;
        }
    };
    for src in &sources {
        match src {
            Src::Records(r) => {
                if let RecordsFill::LfmChip { prefix, values, .. } = r.fill() {
                    tally(prefix.data().as_ptr(), prefix.data().len());
                    tally(values.as_ptr().cast(), std::mem::size_of_val(values));
                }
            }
            Src::Narrow(p) => tally(p.data().as_ptr(), p.data().len()),
            Src::Wide(c) => c
                .iter()
                .for_each(|c| tally(c.as_ptr().cast(), std::mem::size_of_val(&c[..]))),
        }
    }
    let before = multilinear::gpu::settle_card_untrimmed();
    let t = Instant::now();
    let tables: Vec<CommittedTable<'_, F, E>> = layouts
        .into_iter()
        .zip(sources)
        .map(|(layout, src)| match src {
            Src::Records(r) => CommittedTable::from_records(layout, r),
            Src::Narrow(p) => {
                CommittedTable::from_narrow(layout, Arc::into_inner(p).expect("a fresh copy"))
            }
            Src::Wide(c) => {
                let mut c = Arc::into_inner(c).expect("a fresh copy");
                CommittedTable::from_layout(layout, |col| std::mem::take(&mut c[col as usize]))
            }
        })
        .collect::<Result<_, _>>()
        .map_err(|e| format!("table: {e:?}"))?;
    let prep = t.elapsed().as_secs_f64();
    let _card = crate::lfm::device_permit::hold_labeled("multi_prove");
    let t = Instant::now();
    let mut transcript = multilinear::whir_hash::whir_sponge();
    super::absorb_wlfm_statement_for(&mut transcript, &kept.artifacts.program_id, &kept.words);
    if multilinear::gpu::indexed_cards()?.is_some() {
        return Err("J1 runs on one card".into());
    }
    let lanes = crate::lfm::levels::phase_a_lanes()?;
    let options = crate::block_whir::BlockOptions::production();
    let block = BlockCommitted::commit_on_lanes::<multilinear::whir_hash::WhirSponge>(
        tables,
        &f.sizes,
        &f.config,
        crate::block_whir::tree_drop_for_chain(&f.config),
        options.narrow,
        options.upload_ahead,
        &lanes,
    )
    .map_err(|e| format!("phase A: {e:?}"))?
    .with_phase_b_commit_cards(false)
    .with_phase_b_overlap_planned(super::overlap_planned())
    .with_prepared_upload_once(super::upload_once())
    .with_overlap_priced_resident(super::overlap_resident())
    .with_prepared_store_narrow(super::narrow_store())
    .with_overlap_next_columns_priced(super::overlap_next_columns())
    .with_phase_b_overlap(multilinear_block::PhaseBOverlap::On)
    .with_phase_b_upload_beside(true);
    let phase_a = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let order: Vec<usize> = (0..f.sizes.len()).collect();
    let proved =
        multilinear_block::block_prove_in_order::<F, E, multilinear::whir_hash::WhirSponge>(
            block,
            &f.config,
            &mut transcript,
            &[],
            &[],
            &|g| g,
            &ArgueDeviation::default(),
            &|_| {},
            &order,
            None,
        )
        .map_err(|e| format!("phase B: {e:?}"))?;
    let phase_b = t.elapsed().as_secs_f64();
    let after = multilinear::gpu::settle_card_untrimmed();
    let peak = after.map_or(0.0, |c| gib(c.1));
    let main_groups = {
        let mut at = 0usize;
        f.sizes
            .iter()
            .take_while(|&&n| {
                let main = at < arm.main;
                at += n;
                main
            })
            .count()
    };
    for (g, st) in proved.3.iter().enumerate() {
        eprintln!(
            "J1 GROUP {label} g {g} {}: tables {} polys {} cells {} upload {:.3} paid {:.3} commit \
             {:.3} | argue {:.3} encode {:.3} open {:.3} b {:.3}..{:.3}",
            if g < main_groups {
                "level1"
            } else {
                "ROUTINES"
            },
            st.tables,
            st.polys,
            st.cells,
            st.upload_a,
            st.upload_paid,
            st.commit,
            st.argue,
            st.encode,
            st.open,
            st.start_b,
            st.end_b,
        );
    }
    eprintln!(
        "J1 PROVE {label}: {:.3}s = prep {prep:.3} + phase_a {phase_a:.3} + phase_b {phase_b:.3} | \
         groups {} ({main_groups} level1) tables {} cells {} | uploads pinned {pinned} pageable \
         {pageable} B | card peak {peak:.2} GiB (used before \
         {:.2})",
        prep + phase_a + phase_b,
        f.sizes.len(),
        f.shapes.len(),
        f.shapes.iter().map(|&(w, l)| w << l).sum::<usize>(),
        before.map_or(0.0, |c| gib(c.0)),
    );
    Ok(Run {
        prep,
        phase_a,
        phase_b,
        peak,
        proved,
    })
}

/// The block verifier over the arm's own AIRs and heights, every check, the
/// buses closed against the published words alone.
fn verify(kept: &Kept, arm: &Arm<'_>, f: &Frame, proved: &Proved) -> Result<(), String> {
    let (layouts, domains) =
        stacks(&f.shapes, &f.sizes, &f.config).map_err(|e| format!("{e:?}"))?;
    let table_layouts: Vec<TableLayout<'_, F, E>> = arm.tables[..f.shapes.len()]
        .par_iter()
        .map(|t| layout_of(arm.airs[t.air].get(), t.width, t.log).map_err(|e| format!("{e:?}")))
        .collect::<Result<_, _>>()?;
    let statements: Vec<TableStatement<'_, F, E>> =
        table_layouts.iter().map(TableLayout::statement).collect();
    let mut transcript = multilinear::whir_hash::whir_sponge();
    super::absorb_wlfm_statement_for(&mut transcript, &kept.artifacts.program_id, &kept.words);
    let mut probe = transcript.clone();
    multilinear_block::absorb_roots_and_answers::<E, _>(
        &mut probe,
        &proved.0.roots,
        &[],
        &proved.4,
    );
    use crypto::fiat_shamir::is_transcript::IsTranscript;
    let z: FieldElement<E> = probe.sample_field_element();
    let alpha: FieldElement<E> = probe.sample_field_element();
    let expected = crate::lfm::proof::expected_public_balance(&kept.words, &z, &alpha)
        .ok_or("a public word's fingerprint is zero")?;
    multilinear_block::block_verify_with::<F, E, multilinear::whir_hash::WhirSponge>(
        &proved.0,
        &proved.4,
        &proved.1,
        &proved.2,
        &[],
        &statements,
        &layouts,
        &domains,
        &f.sizes,
        &expected,
        &f.config,
        &mut transcript,
        VerifierChecks::ALL,
        None,
    )
    .map_err(|e| format!("{e:?}"))
}

// -------------------------------- the driver --------------------------------

/// The arms over the level 1 [`keep`] kept, after the block's own proof.
pub fn run_kept() -> Result<(), String> {
    let Some(kept) = KEPT.lock().unwrap_or_else(|e| e.into_inner()).take() else {
        return Err("J1: no level 1 was kept".into());
    };
    let kept = &kept;
    let runs: usize = word("LAMBDA_VM_J1_RUNS")
        .and_then(|v| v.parse().ok())
        .unwrap_or(2);
    let what = word("LAMBDA_VM_J1").unwrap_or_default();
    let airs = kept.artifacts.airs();
    let ctl = control(kept, &airs);
    let ctl_frame = frame(kept, &ctl, true)?;
    if ctl_frame.sizes != kept.artifacts.sizes || ctl_frame.config != kept.artifacts.config {
        return Err("J1: the control's groups are not level 1's".into());
    }
    if what == "control" {
        for i in 0..=runs {
            let label = if i == 0 { "warm-control" } else { "control" };
            let run = prove(kept, &ctl, &ctl_frame, label)?;
            if i == 0 {
                verdict("control", verify(kept, &ctl, &ctl_frame, &run.proved));
            }
        }
        return Ok(());
    }
    let specs = specs();
    for spec in &specs {
        let distinct = |sends: bool| {
            let mut seen: Vec<Vec<(i64, usize)>> = Vec::new();
            for i in spec.inter.iter().filter(|i| i.is_sender == sends) {
                let t = terms_of(&i.multiplicity);
                if !seen.contains(&t) {
                    seen.push(t);
                }
            }
            seen
        };
        let gates = spec.gates();
        let held = |c: &[Vec<(i64, usize)>]| c.iter().filter(|t| gates.contains(t)).count();
        let (send, receive) = (distinct(true), distinct(false));
        eprintln!(
            "J1 GATES {}: {} gates, the row's flag and {} of {} send counts, {} of {} receive counts",
            spec.name,
            gates.len(),
            held(&send),
            send.len(),
            held(&receive),
            receive.len()
        );
    }
    if what == "small" {
        return run_small(kept, &airs, &ctl, &ctl_frame, runs);
    }
    let plan = plan(kept, &specs)?;
    let cov = covered(kept, &airs, &specs, &plan)?;
    let all = frame(kept, &cov, true)?;
    let main = frame(kept, &cov, false)?;
    for (t, c) in cov.tables.iter().enumerate() {
        eprintln!(
            "J1 TABLE {t} {} {} x 2^{} = {} cells{}",
            c.name,
            c.width,
            c.log,
            c.width << c.log,
            if t < cov.main { "" } else { " (routine)" }
        );
    }
    let run = prove(kept, &ctl, &ctl_frame, "warm-control")?;
    verdict("control", verify(kept, &ctl, &ctl_frame, &run.proved));
    let run = prove(kept, &cov, &all, "warm-covered")?;
    verdict("covered", verify(kept, &cov, &all, &run.proved));
    drop(run);
    let mut secs = [Vec::new(), Vec::new(), Vec::new()];
    let mut peaks = [0f64; 3];
    for _ in 0..runs {
        for (k, (arm, f, label)) in [
            (&ctl, &ctl_frame, "control"),
            (&cov, &main, "covered-level1"),
            (&cov, &all, "covered-all"),
        ]
        .into_iter()
        .enumerate()
        {
            let before = sessions();
            let run = prove(kept, arm, f, label)?;
            say_sessions(label, &before);
            secs[k].push(run.prep + run.phase_a + run.phase_b);
            peaks[k] = peaks[k].max(run.peak);
        }
    }
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
    eprintln!(
        "J1 RESULT: control {:.3}s covered level 1 {:.3}s ratio {:.3} | with the routine tables \
         {:.3}s | peaks {:.2} {:.2} {:.2} GiB",
        mean(&secs[0]),
        mean(&secs[1]),
        mean(&secs[1]) / mean(&secs[0]),
        mean(&secs[2]),
        peaks[0],
        peaks[1],
        peaks[2]
    );
    if word("LAMBDA_VM_J1_FORGE").is_some() {
        forge::run(kept, &airs, &specs, &plan, &cov, &all)?;
    }
    Ok(())
}

/// The third arm beside the control and the covered arm.
fn run_small(
    kept: &Kept,
    airs: &super::WlfmAirs,
    ctl: &Arm<'_>,
    ctl_frame: &Frame,
    runs: usize,
) -> Result<(), String> {
    let path = word("LAMBDA_VM_J1_CUT").ok_or("J1: LAMBDA_VM_J1_CUT names no cut")?;
    let narrow = small::specs();
    let arm = small::arm(kept, airs, &narrow, &path)?;
    let (all, main) = (frame(kept, &arm, true)?, frame(kept, &arm, false)?);
    for (t, c) in arm.tables.iter().enumerate() {
        eprintln!(
            "J1 TABLE {t} {} {} x 2^{} = {} cells{}",
            c.name,
            c.width,
            c.log,
            c.width << c.log,
            if t < arm.main { "" } else { " (routine)" }
        );
    }
    let wide = specs();
    let plan = plan(kept, &wide)?;
    let cov = covered(kept, airs, &wide, &plan)?;
    let cov_main = frame(kept, &cov, false)?;
    let run = prove(kept, ctl, ctl_frame, "warm-control")?;
    verdict("control", verify(kept, ctl, ctl_frame, &run.proved));
    let run = prove(kept, &arm, &all, "warm-small")?;
    verdict("small", verify(kept, &arm, &all, &run.proved));
    drop(run);
    let mut secs: [Vec<f64>; 4] = Default::default();
    let mut peaks = [0f64; 4];
    for _ in 0..runs {
        for (k, (a, f, label)) in [
            (ctl, ctl_frame, "control"),
            (&cov, &cov_main, "covered-level1"),
            (&arm, &main, "small-level1"),
            (&arm, &all, "small-all"),
        ]
        .into_iter()
        .enumerate()
        {
            let before = sessions();
            let run = prove(kept, a, f, label)?;
            say_sessions(label, &before);
            secs[k].push(run.prep + run.phase_a + run.phase_b);
            peaks[k] = peaks[k].max(run.peak);
        }
    }
    let mean = secs.map(|v| v.iter().sum::<f64>() / v.len().max(1) as f64);
    eprintln!(
        "J1 RESULT SMALL: control {:.3}s | covered {:.3}s ratio {:.3} | small {:.3}s ratio {:.3} | \
         with the routine tables {:.3}s ratio {:.3} | peaks {:.2} {:.2} {:.2} {:.2} GiB",
        mean[0],
        mean[1],
        mean[1] / mean[0],
        mean[2],
        mean[2] / mean[0],
        mean[3],
        mean[3] / mean[0],
        peaks[0],
        peaks[1],
        peaks[2],
        peaks[3]
    );
    Ok(())
}

fn verdict(what: &str, v: Result<(), String>) {
    match v {
        Ok(()) => eprintln!("J1 VERIFY {what}: ACCEPTED"),
        Err(e) => eprintln!(
            "J1 VERIFY {what}: REFUSED ({})",
            e.chars().take(200).collect::<String>()
        ),
    }
}

// ----------------------- the covered chips' compiled walks -------------------

type Sessions = std::collections::BTreeMap<(u64, bool), u64>;

fn sessions() -> Sessions {
    match multilinear::gpu_fused::WALK_SESSIONS.lock() {
        Ok(seen) => seen.clone(),
        Err(_) => Sessions::new(),
    }
}

/// Which zerocheck programs a prove ran compiled and which interpreted.
fn say_sessions(label: &str, before: &Sessions) {
    let mut line = [Vec::new(), Vec::new()];
    for (&(key, compiled), &n) in &sessions() {
        let n = n - before.get(&(key, compiled)).copied().unwrap_or(0);
        if n > 0 {
            line[usize::from(!compiled)].push(format!("{key:016x}x{n}"));
        }
    }
    eprintln!(
        "J1 SESSIONS {label}: compiled {} | interpreted {}",
        line[0].join(" "),
        line[1].join(" ")
    );
}

/// Writes the covered forms' zerocheck programs for the chips whose own form
/// has a compiled walk (`crypto/math-cuda/zc_programs/SELECT`), so that both
/// arms run compiled walks where today's level 1 does.
pub fn export(dir: &str) -> Result<(), String> {
    use multilinear::gpu_fused::{LoweredFused, lower_fused, lower_fused_grid_split};
    use std::fmt::Write as _;
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let key = |l: &LoweredFused| -> String {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut eat = |w: u64| {
            for byte in w.to_le_bytes() {
                h ^= u64::from(byte);
                h = h.wrapping_mul(0x100_0000_01b3);
            }
        };
        eat(l.num_slots as u64);
        eat(l.nodes.len() as u64);
        l.nodes.iter().for_each(|&w| eat(w));
        eat(l.base_consts.len() as u64);
        l.base_consts.iter().for_each(|&w| eat(w));
        format!("{h:016x}")
    };
    let write = |l: &LoweredFused| -> Result<String, String> {
        let k = key(l);
        let mut text = format!("{}\n", l.num_slots);
        for words in [&l.nodes, &l.base_consts] {
            for w in words {
                write!(text, "{w:x} ").map_err(|e| e.to_string())?;
            }
            text.push('\n');
        }
        std::fs::write(format!("{dir}/{k}.zc"), text).map_err(|e| e.to_string())?;
        Ok(k)
    };
    for spec in specs() {
        if ![chip::XALU, chip::BITDEC, chip::B3L, chip::MUX].contains(&spec.chip) {
            continue;
        }
        let air = spec.covered_air();
        let layout = TableLayout::<F, E>::new(
            air.constraint_program(),
            air.constraints_meta(),
            air.bus_interactions(),
            air.trace_layout().0,
            4,
            Uniforms::default(),
        )
        .map_err(|e| format!("{e:?}"))?;
        let shape = layout.shape();
        let constraints = multilinear::fused::Constraints::<F>::from_extension(
            &shape.steps_as_ops(),
            shape.root_steps(),
            shape.selector_of_root(),
            shape.degree(),
        )
        .map_err(|e| format!("{e:?}"))?;
        let full = lower_fused(&constraints).ok_or("a program that does not lower")?;
        let k = write(&full)?;
        let flags = match lower_fused_grid_split(&constraints) {
            Some([lo, hi]) => {
                let (lo, hi) = (write(&lo)?, write(&hi)?);
                std::fs::write(format!("{dir}/{k}.split"), format!("{lo} {hi}\n"))
                    .map_err(|e| e.to_string())?;
                "sr"
            }
            None => "gr",
        };
        println!(
            "J1 SELECT {k} {flags}  # {}  ({} steps, scratch)",
            spec.name,
            full.nodes.len() / 2
        );
    }
    Ok(())
}

#[path = "l1_cover_forge.rs"]
mod forge;

#[path = "l1_cover_small.rs"]
mod small;

/// The AIR of the small arm's table `name`, for the count of level 2's rows.
#[cfg(test)]
pub(crate) fn air_named(name: &str) -> BoxAir {
    let specs = small::specs();
    if let Some(s) = specs.iter().find(|s| s.name == name) {
        return s.covered_air();
    }
    if let Some(s) = specs
        .iter()
        .find(|s| name.strip_suffix("_LINES") == Some(s.name))
    {
        return routine_air("J1_ROUTINE", s.tag(), s.fetched.len());
    }
    if name == "J1_CALL" {
        return call_air();
    }
    small::air_named(name)
}

/// A table of `width` columns and `terms` bus terms of a memory word each, in the place of one
/// that nobody has written.
#[cfg(test)]
pub(crate) fn stand_in(name: &'static str, width: usize, terms: usize) -> BoxAir {
    let inter = (0..terms)
        .map(|k| {
            let values = (0..5).map(|v| direct((k + v) % width)).collect();
            BusInteraction::new(BusId::LfmMem, Multiplicity::Column(0), values, k % 2 == 0)
        })
        .collect();
    Box::new(build_lfm_air(
        width,
        inter,
        &air_options(),
        Covered {
            inner: EmptyConstraints,
            inner_count: 0,
            w: width,
            e: 0,
            real: vec![0],
            gates: vec![vec![(1, 0)], vec![(1, 1)]],
        },
        name,
        [0u8; 32],
        0,
    ))
}
