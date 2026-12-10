//! E3 / P0: what a row pays on the card to fetch its instruction, and what a
//! COVER (a check that every line of a routine instance runs exactly once)
//! costs on top. Test-only, never a proof format.
//!
//! One extension-ALU chip (`LFM_XALU`'s constraints) at `2^ROW_COST_LOG` rows
//! runs a fixed routine of `N = 2^16` lines, `2^log / N` instances, proved
//! through the W-LFM block path (`BlockCommitted::commit` +
//! `block_prove_on_forks`, level 1's rate and group cap) AND verified
//! (`block_verify_with`, every check, balance 0).
//!
//! The routine is a real dataflow: two halves P1, P2 of the same shape; each
//! line writes its own frame cell with multiplicity = its static read count,
//! reads earlier cells of its half or the instance's `K` input cells (an
//! INPUT table writes those, counts as witness). The last line of each half
//! reads inputs only and is never read (the "assert").
//!
//! Forms (chip columns over today's 23):
//! - `Plain`: absolute addresses; the instruction columns are trace columns.
//! - `Fetch`: + `PC`, one receive of `(PC, instruction)` from a program table.
//! - `FetchFp`: fetch, + `FP`, memory tokens carry `FP + offset`. NO cover.
//! - `ChainE3`: E3's chain: `(CLK, PC, FP) -> (CLK+1, PC_NEXT, FP_NEXT)`,
//!   `PC_NEXT`/`FP_NEXT` free columns; pinned start/end tokens.
//! - `Chain`: `(tag, PC, FP) -> (tag, PC+1, FP)`; the call sends `(tag, 0, FP)`
//!   and receives `(tag, N, FP)`.
//! - `Cont`: D-RECALT §2.2 continuation: fetched `ENTER/CONT/MORE`, `G =
//!   ENTER·FP` in the fetched tuple (enter tokens come only from the call),
//!   `CONT'·(PC'−PC−1)`, `CONT'·(FP'−FP)`, `MORE·(1−CONT')`, cyclic (the wrap
//!   is the table's boundary rule: a table cannot start mid-routine unless its
//!   last row continues into it).
//! - `ContOpen`: `Cont` with the transitions exempt on the last row and no
//!   boundary rule (probe only: a table may start with CONT and end MORE=1).
//! - `SpineFree`: the spine as first specified: a table of `rows/8` rows
//!   `(BASE, FP)` sending `(tag, BASE+k, FP)` k<8 once each; the chip row
//!   receives `(tag, PC, FP)`. Spine rows are free witness (probe only).
//! - `Spine`: the repaired spine: plus a chain per eight lines on the spine
//!   rows, `(tag, BASE, FP) -> (tag, BASE+8, FP)`, the call sending
//!   `(tag, 0, FP)` and receiving `(tag, N, FP)` (`N % 8 = 0`: the last
//!   block's lane mask is all ones).
//!
//! Program, input, call and bound tables are committed as witness here; in
//! the design the program and call tables are pinned. Mutants keep them
//! unchanged except the witness counts (program uses, input counts, spine
//! rows), which the forger sets to whatever balances.
//!
//! Card runs: `ROW_COST_LOG=22 cargo test --release -p lambda-vm-prover
//! --features cuda --lib lfm::row_cost_tests -- --ignored --nocapture`.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::time::Instant;

use math::field::element::FieldElement;
use rayon::prelude::*;
use stark::constraints::builder::{ConstraintBuilder, ConstraintSet, EmptyConstraints, RowDomain};
use stark::lookup::{
    AirWithBuses, AuxiliaryTraceBuildData, BusInteraction, BusValue, LinearTerm, Multiplicity,
    NullBoundaryConstraintBuilder, Packing,
};
use stark::multilinear_air::Uniforms;
use stark::multilinear_block::{self, ArgueDeviation, BlockCommitted, BlockProved, Narrowing};
use stark::multilinear_table::batched::VerifierChecks;
use stark::multilinear_table::{CommittedTable, TableLayout, TableStatement};
use stark::proof::options::ProofOptions;
use stark::traits::AIR;

use super::chips::xalu;
use super::layout::xalu as lay;
use super::wlfm::{WlfmRate, wlfm_config, wlfm_group_polys};
use crate::tables::types::{BusId, GoldilocksExtension, GoldilocksField};

type F = GoldilocksField;
type E = GoldilocksExtension;
type FE = FieldElement<F>;

const FETCH_BUS: u64 = 900;
const STATE_BUS: u64 = 901;
const SPINE_BUS: u64 = 902;
const SCHAIN_BUS: u64 = 903;
const TAG: i64 = 7;
/// The routine length is `2^rom_log()` lines: 2^16 for the forms, 2^21 for
/// the wide chip (P0'). One process times one length.
static ROM_LOG_DYN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(16);
fn rom_log() -> usize {
    ROM_LOG_DYN.load(std::sync::atomic::Ordering::Relaxed)
}
fn n() -> usize {
    1 << rom_log()
}
fn half() -> usize {
    n() / 2
}
const K: usize = 8;
const AUX_LOG: usize = 8;

const INSTR: usize = lay::PREP_WIDTH;

// Chip columns past the chip's own 23.
const PC: usize = xalu::cols::NUM_COLUMNS;
const FP: usize = PC + 1;
const CLK: usize = PC + 2;
const PC_NEXT: usize = PC + 3;
const FP_NEXT: usize = PC + 4;
const ENTER: usize = PC + 2;
const CONT: usize = PC + 3;
const MORE: usize = PC + 4;
const G: usize = PC + 5;

// Program table.
const ROM_PC: usize = 0;
const ROM_ENTER: usize = 1 + INSTR;
const ROM_CONT: usize = 2 + INSTR;
const ROM_MORE: usize = 3 + INSTR;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Form {
    Plain,
    Fetch,
    FetchFp,
    ChainE3,
    Chain,
    Cont,
    ContOpen,
    SpineFree,
    Spine,
    /// `FetchFp` plus the multiplicity gate `(1 − is_real)·MULT = 0`.
    FetchGate,
    /// P0': a wide chip (bitdec's 200 columns: 134 instruction, 66 witness;
    /// here XALU's 23 plus filler) and a `2^21`-line routine, plain.
    WidePlain,
    /// P0': the same chip under the tagged chain, fetching 134 fields.
    WideChain,
}

/// Wide chip filler: instruction fields (fetched) and witness columns.
const WFILL_I: usize = 134 - INSTR;
const WFILL_W: usize = 200 - 134 - (xalu::cols::NUM_COLUMNS - INSTR);

impl Form {
    fn framed(self) -> bool {
        !matches!(self, Form::Plain | Form::Fetch | Form::WidePlain)
    }
    fn wide(self) -> bool {
        matches!(self, Form::WidePlain | Form::WideChain)
    }
    fn chain(self) -> bool {
        matches!(self, Form::Chain | Form::WideChain)
    }
    fn gate(self) -> bool {
        matches!(
            self,
            Form::FetchGate | Form::Chain | Form::Cont | Form::Spine | Form::WideChain
        )
    }
    /// First filler column of a wide chip.
    fn fill(self) -> usize {
        if self == Form::WidePlain { PC } else { PC + 2 }
    }
    /// Instruction fields fetched (wide: plus the filler fields).
    fn fetched(self) -> usize {
        if self.wide() { INSTR + WFILL_I } else { INSTR }
    }
    fn cont(self) -> bool {
        matches!(self, Form::Cont | Form::ContOpen)
    }
    fn spine(self) -> bool {
        matches!(self, Form::SpineFree | Form::Spine)
    }
    fn width(self) -> usize {
        match self {
            Form::Plain => PC,
            Form::Fetch => PC + 1,
            Form::FetchFp | Form::FetchGate | Form::Chain | Form::SpineFree | Form::Spine => PC + 2,
            Form::WidePlain => PC + WFILL_I + WFILL_W,
            Form::WideChain => PC + 2 + WFILL_I + WFILL_W,
            Form::ChainE3 => PC + 5,
            Form::Cont | Form::ContOpen => PC + 6,
        }
    }
    fn rom_mult(self) -> usize {
        if self.cont() {
            4 + INSTR
        } else {
            1 + self.fetched()
        }
    }
}

// ------------------------------- constraints -------------------------------

#[derive(Clone, Copy)]
enum Cs {
    Chip { cont: bool, open: bool, gate: bool },
    RomCont,
    Empty,
}

impl ConstraintSet<F, E> for Cs {
    fn max_degree(&self) -> usize {
        match self {
            Cs::Chip { .. } => 3,
            _ => 2,
        }
    }

    fn eval<B: ConstraintBuilder<F, E>>(&self, b: &mut B) {
        match *self {
            Cs::Chip { cont, open, gate } => {
                xalu::XaluConstraints.eval(b);
                if gate {
                    // A row that runs no op writes nothing.
                    let one = b.one();
                    let real = (1..lay::NUM_SELECTORS).fold(b.main(0, lay::SEL_ADD), |acc, i| {
                        acc + b.main(0, lay::SEL_ADD + i)
                    });
                    let e = (one - real) * b.main(0, lay::MULT);
                    b.emit_base(if cont { 25 } else { 21 }, e);
                }
                if cont {
                    let rows = if open {
                        RowDomain::except_last(1)
                    } else {
                        RowDomain::ALL
                    };
                    let one = b.one();
                    let g = b.main(0, G) - b.main(0, ENTER) * b.main(0, FP);
                    b.emit_base(21, g);
                    let c = b.main(1, CONT);
                    let e = c.clone() * (b.main(1, PC) - b.main(0, PC) - one.clone());
                    b.emit_base_rows(22, rows, e);
                    let e = c.clone() * (b.main(1, FP) - b.main(0, FP));
                    b.emit_base_rows(23, rows, e);
                    let e = b.main(0, MORE) * (one - c);
                    b.emit_base_rows(24, rows, e);
                }
            }
            Cs::RomCont => {
                let rom_mult = Form::Cont.rom_mult();
                let e = b.main(0, rom_mult) * b.main(0, ROM_ENTER);
                b.emit_base(0, e);
            }
            Cs::Empty => EmptyConstraints.eval(b),
        }
    }
}

type Air = AirWithBuses<F, E, NullBoundaryConstraintBuilder, (), Cs>;

fn mk_air(name: &'static str, width: usize, inter: Vec<BusInteraction>, cs: Cs) -> Air {
    AirWithBuses::new(
        width,
        AuxiliaryTraceBuildData {
            interactions: inter,
        },
        &ProofOptions::default_test_options(),
        1,
        cs,
    )
    .with_name(name)
}

// ------------------------------- bus values -------------------------------

fn direct(col: usize) -> BusValue {
    BusValue::Packed {
        start_column: col,
        packing: Packing::Direct,
    }
}

fn konst(v: u64) -> BusValue {
    BusValue::constant(v)
}

fn col_plus(col: usize, k: i64) -> BusValue {
    BusValue::Linear(vec![
        LinearTerm::Column {
            coefficient: 1,
            column: col,
        },
        LinearTerm::Constant(k),
    ])
}

fn is_real() -> Multiplicity {
    Multiplicity::Linear(
        (0..lay::NUM_SELECTORS)
            .map(|i| LinearTerm::ColumnUnsigned {
                coefficient: 1,
                column: lay::SEL_ADD + i,
            })
            .collect(),
    )
}

fn framed(col: usize) -> BusValue {
    BusValue::Linear(vec![
        LinearTerm::Column {
            coefficient: 1,
            column: FP,
        },
        LinearTerm::Column {
            coefficient: 1,
            column: col,
        },
    ])
}

fn ext_token(addr: BusValue, lanes: usize) -> Vec<BusValue> {
    vec![
        addr,
        direct(lanes),
        direct(lanes + 1),
        direct(lanes + 2),
        BusValue::constant(0),
    ]
}

fn chip_interactions(form: Form) -> Vec<BusInteraction> {
    use xalu::cols as c;
    let addr = |col: usize| {
        if form.framed() {
            framed(col)
        } else {
            direct(col)
        }
    };
    let mem = BusId::LfmMem as u64;
    let mut out = vec![
        BusInteraction::receiver(mem, is_real(), ext_token(addr(c::A_ADDR), c::A0)),
        BusInteraction::receiver(mem, is_real(), ext_token(addr(c::B_ADDR), c::B0)),
        BusInteraction::receiver(
            mem,
            Multiplicity::Column(c::SEL_MULADD),
            ext_token(addr(c::C_ADDR), c::C0),
        ),
        BusInteraction::sender(
            mem,
            Multiplicity::Column(c::MULT),
            ext_token(addr(c::OUT_ADDR), c::OUT0),
        ),
    ];
    if !matches!(form, Form::Plain | Form::WidePlain) {
        let mut fetched = vec![direct(PC)];
        fetched.extend((0..INSTR).map(direct));
        if form.wide() {
            fetched.extend((form.fill()..form.fill() + WFILL_I).map(direct));
        }
        if form.cont() {
            fetched.extend([direct(ENTER), direct(CONT), direct(MORE), direct(G)]);
            out.push(BusInteraction::receiver(
                FETCH_BUS,
                Multiplicity::One,
                fetched,
            ));
        } else {
            out.push(BusInteraction::receiver(FETCH_BUS, is_real(), fetched));
        }
    }
    match form {
        Form::ChainE3 => {
            out.push(BusInteraction::receiver(
                STATE_BUS,
                is_real(),
                vec![direct(CLK), direct(PC), direct(FP)],
            ));
            out.push(BusInteraction::sender(
                STATE_BUS,
                is_real(),
                vec![col_plus(CLK, 1), direct(PC_NEXT), direct(FP_NEXT)],
            ));
        }
        Form::Chain | Form::WideChain => {
            out.push(BusInteraction::receiver(
                STATE_BUS,
                is_real(),
                vec![konst(TAG as u64), direct(PC), direct(FP)],
            ));
            out.push(BusInteraction::sender(
                STATE_BUS,
                is_real(),
                vec![konst(TAG as u64), col_plus(PC, 1), direct(FP)],
            ));
        }
        Form::SpineFree | Form::Spine => {
            out.push(BusInteraction::receiver(
                SPINE_BUS,
                is_real(),
                vec![konst(TAG as u64), direct(PC), direct(FP)],
            ));
        }
        _ => {}
    }
    out
}

// --------------------------------- routine ---------------------------------

fn mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn product(x: &[FE; 3], y: &[FE; 3]) -> [FE; 3] {
    let two = FE::from(2u64);
    [
        x[0] * y[0] + two * (x[1] * y[2] + x[2] * y[1]),
        x[0] * y[1] + x[1] * y[0] + two * x[2] * y[2],
        x[0] * y[2] + x[1] * y[1] + x[2] * y[0],
    ]
}

/// The routine: per line its instruction (offsets, selectors, read count)
/// and every frame cell's value (identical in every instance).
struct Routine {
    instr: Vec<[u64; INSTR]>,
    vals: Vec<[FE; 3]>,
}

const OPS: [usize; 4] = [0, 1, 2, 4];

fn routine() -> Routine {
    let mut instr = vec![[0u64; INSTR]; n()];
    let mut vals = vec![[FE::zero(); 3]; n() + K];
    for (j, v) in vals[n()..].iter_mut().enumerate() {
        for (i, lane) in v.iter_mut().enumerate() {
            *lane = FE::from(mix((j * 3 + i) as u64 + 77) >> 1);
        }
    }
    let mut reads = vec![0u64; n() + K];
    for h in [0, half()] {
        for i in 0..half() {
            let l = h + i;
            let last = i == half() - 1;
            let (a, b, cc) = if i < 4 || last {
                (n() + i % K, n() + (i + 1) % K, n() + (i + 2) % K)
            } else {
                let m = mix(i as u64);
                (
                    l - 1,
                    h + (m % i as u64) as usize,
                    h + ((m >> 32) % i as u64) as usize,
                )
            };
            let op = if last { 0 } else { OPS[i % 4] };
            let ins = &mut instr[l];
            ins[lay::A_ADDR] = a as u64;
            ins[lay::B_ADDR] = b as u64;
            ins[lay::C_ADDR] = if op == 4 { cc as u64 } else { 0 };
            ins[lay::OUT_ADDR] = l as u64;
            ins[lay::SEL_ADD + op] = 1;
            reads[a] += 1;
            reads[b] += 1;
            if op == 4 {
                reads[cc] += 1;
            }
            let (x, y, z) = (vals[a], vals[b], vals[cc]);
            vals[l] = match op {
                0 => [x[0] + y[0], x[1] + y[1], x[2] + y[2]],
                1 => [x[0] - y[0], x[1] - y[1], x[2] - y[2]],
                2 => product(&x, &y),
                _ => {
                    let p = product(&x, &y);
                    [p[0] + z[0], p[1] + z[1], p[2] + z[2]]
                }
            };
        }
    }
    for (l, ins) in instr.iter_mut().enumerate() {
        ins[lay::MULT] = reads[l];
    }
    Routine { instr, vals }
}

/// A wide chip's filler instruction field `k` on line `l`.
fn fill_field(l: usize, k: usize) -> u64 {
    mix(((l as u64) << 8) | k as u64 | (1 << 62)) % (1 << 20)
}

fn fp(inst: usize) -> u64 {
    ((inst + 1) as u64) << 20
}

/// A chip row: `Some((line, instance))` or a zero row.
type Slot = Option<(usize, usize)>;

fn honest(log: usize) -> Vec<Slot> {
    (0..1usize << log)
        .map(|r| Some((r % n(), r / n())))
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Mutant {
    Honest,
    /// P1 twice in frame 0 (P2 never), P2 twice in frame 1 (P1 never).
    Double,
    /// Frame 0's last P1 line (inputs only, never read) replaced by a zero row.
    Skip,
    /// Frame 0's last P1 line run under frame 1's base; frame 1's own run of
    /// it replaced by a zero row.
    WrongFp,
    /// Skip's zero row turned padding with a free multiplicity: it writes
    /// frame 0's input cell 0 with a forged value v' (+1), the INPUT count of
    /// the true value drops by 1, and frame 0's P2 assert reads v'.
    MultForge,
    /// The table starts with P2 of frame 1 (a continuation) and ends with P1
    /// of frame 0 (unfinished, MORE = 1): P2 doubled in 1, never run in 0.
    Chunk,
}

fn mutate(m: Mutant, log: usize) -> Vec<Slot> {
    let mut seq = honest(log);
    let s = half() - 1;
    match m {
        Mutant::Honest => {}
        Mutant::Double => {
            for r in 0..n() {
                seq[r] = Some((r % half(), 0));
                seq[n() + r] = Some((half() + r % half(), 1));
            }
        }
        Mutant::Skip | Mutant::MultForge => seq[s] = None,
        Mutant::WrongFp => {
            seq[s] = Some((s, 1));
            seq[n() + s] = None;
        }
        Mutant::Chunk => {
            let rows = seq.len();
            let mut out: Vec<Slot> = (half()..n()).map(|l| Some((l, 1))).collect();
            out.extend((0..n()).map(|l| Some((l, 1))));
            out.extend(seq[2 * n()..].iter().copied());
            out.extend((0..half()).map(|l| Some((l, 0))));
            assert_eq!(out.len(), rows);
            seq = out;
        }
    }
    seq
}

// --------------------------------- tables ---------------------------------

struct Table {
    name: &'static str,
    air: Air,
    cols: Vec<Vec<FE>>,
    log: usize,
}

fn transpose(rows: Vec<Vec<FE>>, width: usize) -> Vec<Vec<FE>> {
    (0..width)
        .into_par_iter()
        .map(|c| rows.iter().map(|r| r[c]).collect())
        .collect()
}

fn pad_rows(mut rows: Vec<Vec<FE>>, width: usize, log: usize) -> Vec<Vec<FE>> {
    rows.resize(1 << log, vec![FE::zero(); width]);
    rows
}

/// Every table of `form` over the chip rows `seq`, with the witness counts
/// (program uses, input counts, spine rows) set to what balances `seq`.
fn build(form: Form, rt: &Routine, seq: &[Slot], log: usize) -> Vec<Table> {
    use xalu::cols as c;
    let rows = seq.len();
    let inst = rows / n();
    let width = form.width();
    // ChainE3: each real row's (clk, next pc, next fp) along the real rows.
    let mut e3 = vec![(0u64, 0u64, 0u64); rows];
    if form == Form::ChainE3 {
        let real: Vec<usize> = (0..rows).filter(|&r| seq[r].is_some()).collect();
        for (k, &r) in real.iter().enumerate() {
            let (pn, fpn) = match real.get(k + 1).and_then(|&n| seq[n]) {
                Some((l, i)) => (l as u64, fp(i)),
                None => (0, fp(inst)),
            };
            e3[r] = (k as u64, pn, fpn);
        }
    }
    let chip_rows: Vec<Vec<FE>> = (0..rows)
        .into_par_iter()
        .map(|r| {
            let mut row = vec![FE::zero(); width];
            let Some((line, i)) = seq[r] else {
                return row;
            };
            let ins = &rt.instr[line];
            for (k, v) in ins.iter().enumerate() {
                row[k] = FE::from(*v);
            }
            let muladd = ins[lay::SEL_MULADD] == 1;
            let lanes = |off: u64| rt.vals[off as usize];
            row[c::A0..c::A0 + 3].copy_from_slice(&lanes(ins[lay::A_ADDR]));
            row[c::B0..c::B0 + 3].copy_from_slice(&lanes(ins[lay::B_ADDR]));
            if muladd {
                row[c::C0..c::C0 + 3].copy_from_slice(&lanes(ins[lay::C_ADDR]));
            }
            row[c::OUT0..c::OUT0 + 3].copy_from_slice(&rt.vals[line]);
            if !matches!(form, Form::Plain | Form::WidePlain) {
                row[PC] = FE::from(line as u64);
            }
            if form.wide() {
                let f0 = form.fill();
                for k in 0..WFILL_I {
                    row[f0 + k] = FE::from(fill_field(line, k));
                }
                for k in 0..WFILL_W {
                    row[f0 + WFILL_I + k] = FE::from(mix((r as u64) << 8 | k as u64) >> 1);
                }
            }
            if form.framed() {
                row[FP] = FE::from(fp(i));
            }
            if form == Form::ChainE3 {
                row[CLK] = FE::from(e3[r].0);
                row[PC_NEXT] = FE::from(e3[r].1);
                row[FP_NEXT] = FE::from(e3[r].2);
            }
            if form.cont() {
                let enter = u64::from(line == 0);
                row[ENTER] = FE::from(enter);
                row[CONT] = FE::from(u64::from(line != 0));
                row[MORE] = FE::from(u64::from(line != n() - 1));
                row[G] = FE::from(enter * fp(i));
            }
            row
        })
        .collect();
    let chip = transpose(chip_rows, width);
    let chip_cs = Cs::Chip {
        cont: form.cont(),
        open: form == Form::ContOpen,
        gate: form.gate(),
    };
    let mut tables = vec![Table {
        name: "P0_XALU",
        air: mk_air("P0_XALU", width, chip_interactions(form), chip_cs),
        cols: chip,
        log,
    }];

    // Witness counts read off the rows.
    let mut uses = vec![0u64; n()];
    let mut input_counts = vec![0u64; inst * K];
    for &(line, i) in seq.iter().flatten() {
        uses[line] += 1;
        let ins = &rt.instr[line];
        let mut read = |off: u64| {
            if off as usize >= n() {
                input_counts[i * K + off as usize - n()] += 1;
            }
        };
        read(ins[lay::A_ADDR]);
        read(ins[lay::B_ADDR]);
        if ins[lay::SEL_MULADD] == 1 {
            read(ins[lay::C_ADDR]);
        }
    }

    if !matches!(form, Form::Plain | Form::WidePlain) {
        let rm = form.rom_mult();
        let rom_rows: Vec<Vec<FE>> = (0..n())
            .map(|l| {
                let mut row = vec![FE::zero(); rm + 1];
                row[ROM_PC] = FE::from(l as u64);
                for (k, v) in rt.instr[l].iter().enumerate() {
                    row[1 + k] = FE::from(*v);
                }
                if form.wide() {
                    for k in 0..WFILL_I {
                        row[1 + INSTR + k] = FE::from(fill_field(l, k));
                    }
                }
                let mut u = uses[l];
                if form.cont() {
                    row[ROM_ENTER] = FE::from(u64::from(l == 0));
                    row[ROM_CONT] = FE::from(u64::from(l != 0));
                    row[ROM_MORE] = FE::from(u64::from(l != n() - 1));
                    if l == 0 {
                        u = 0;
                    }
                }
                row[rm] = FE::from(u);
                row
            })
            .collect();
        let mut sent: Vec<BusValue> = (0..rm).map(direct).collect();
        if form.cont() {
            sent.push(konst(0));
        }
        let inter = vec![BusInteraction::sender(
            FETCH_BUS,
            Multiplicity::Column(rm),
            sent,
        )];
        let cs = if form.cont() { Cs::RomCont } else { Cs::Empty };
        tables.push(Table {
            name: "P0_ROM",
            air: mk_air("P0_ROM", rm + 1, inter, cs),
            cols: transpose(rom_rows, rm + 1),
            log: rom_log(),
        });
    }

    // INPUT: each instance's K input cells, counts as witness.
    {
        let in_log = AUX_LOG.max((inst * K).trailing_zeros() as usize);
        let mut in_rows = Vec::with_capacity(1 << in_log);
        for i in 0..inst {
            for j in 0..K {
                let base = if form.framed() { fp(i) } else { 0 };
                let v = rt.vals[n() + j];
                in_rows.push(vec![
                    FE::from(base + (n() + j) as u64),
                    v[0],
                    v[1],
                    v[2],
                    FE::from(input_counts[i * K + j]),
                ]);
            }
        }
        let inter = vec![BusInteraction::sender(
            BusId::LfmMem as u64,
            Multiplicity::Column(4),
            vec![direct(0), direct(1), direct(2), direct(3), konst(0)],
        )];
        tables.push(Table {
            name: "P0_INPUT",
            air: mk_air("P0_INPUT", 5, inter, Cs::Empty),
            cols: transpose(pad_rows(in_rows, 5, in_log), 5),
            log: in_log,
        });
    }

    // CALL: per instance its frame base, `M = 1` (padding rows 0).
    let call_log = AUX_LOG.max(inst.trailing_zeros() as usize);
    let call_cols = || {
        let rows: Vec<Vec<FE>> = (0..inst)
            .map(|i| vec![FE::from(fp(i)), FE::one()])
            .collect();
        transpose(pad_rows(rows, 2, call_log), 2)
    };
    match form {
        Form::Chain | Form::WideChain | Form::Spine => {
            let bus = if form.chain() { STATE_BUS } else { SCHAIN_BUS };
            let inter = vec![
                BusInteraction::sender(
                    bus,
                    Multiplicity::Column(1),
                    vec![konst(TAG as u64), konst(0), direct(0)],
                ),
                BusInteraction::receiver(
                    bus,
                    Multiplicity::Column(1),
                    vec![konst(TAG as u64), konst(n() as u64), direct(0)],
                ),
            ];
            tables.push(Table {
                name: "P0_CALL",
                air: mk_air("P0_CALL", 2, inter, Cs::Empty),
                cols: call_cols(),
                log: call_log,
            });
        }
        Form::Cont | Form::ContOpen => {
            let mut sent = vec![konst(0)];
            sent.extend(rt.instr[0].iter().map(|&v| konst(v)));
            sent.extend([konst(1), konst(0), konst(1), direct(0)]);
            let inter = vec![BusInteraction::sender(
                FETCH_BUS,
                Multiplicity::Column(1),
                sent,
            )];
            tables.push(Table {
                name: "P0_CALL",
                air: mk_air("P0_CALL", 2, inter, Cs::Empty),
                cols: call_cols(),
                log: call_log,
            });
        }
        Form::ChainE3 => {
            let inter = vec![
                BusInteraction::sender(
                    STATE_BUS,
                    Multiplicity::Column(0),
                    vec![konst(0), konst(0), konst(fp(0))],
                ),
                BusInteraction::receiver(
                    STATE_BUS,
                    Multiplicity::Column(0),
                    vec![konst(rows as u64), konst(0), konst(fp(inst))],
                ),
            ];
            let b = pad_rows(vec![vec![FE::one()]], 1, AUX_LOG);
            tables.push(Table {
                name: "P0_BOUND",
                air: mk_air("P0_BOUND", 1, inter, Cs::Empty),
                cols: transpose(b, 1),
                log: AUX_LOG,
            });
        }
        _ => {}
    }

    if form.spine() {
        // Spine rows read off the chip rows: per (instance, block of 8), as
        // many rows as the block's most-run line. Short of `rows / 8`, the
        // rest are honest first blocks (then nothing balances).
        let blocks = n() / 8;
        let mut counts = vec![[0u64; 8]; inst * blocks];
        for &(line, i) in seq.iter().flatten() {
            counts[i * blocks + line / 8][line % 8] += 1;
        }
        let mut sp: Vec<Vec<FE>> = Vec::with_capacity(rows / 8);
        for (k, cnt) in counts.iter().enumerate() {
            let m = *cnt.iter().max().expect("eight lanes");
            for _ in 0..m {
                sp.push(vec![
                    FE::from(((k % blocks) * 8) as u64),
                    FE::from(fp(k / blocks)),
                ]);
            }
        }
        sp.truncate(rows / 8);
        while sp.len() < rows / 8 {
            sp.push(vec![FE::zero(), FE::from(fp(0))]);
        }
        let mut inter: Vec<BusInteraction> = (0..8)
            .map(|k| {
                BusInteraction::sender(
                    SPINE_BUS,
                    Multiplicity::One,
                    vec![konst(TAG as u64), col_plus(0, k), direct(1)],
                )
            })
            .collect();
        if form == Form::Spine {
            inter.push(BusInteraction::receiver(
                SCHAIN_BUS,
                Multiplicity::One,
                vec![konst(TAG as u64), direct(0), direct(1)],
            ));
            inter.push(BusInteraction::sender(
                SCHAIN_BUS,
                Multiplicity::One,
                vec![konst(TAG as u64), col_plus(0, 8), direct(1)],
            ));
        }
        tables.push(Table {
            name: "P0_SPINE",
            air: mk_air("P0_SPINE", 2, inter, Cs::Empty),
            cols: transpose(sp, 2),
            log: log - 3,
        });
    }
    tables
}

/// [`Mutant::MultForge`]'s patch on the tables built over Skip's rows.
fn forge_mult(form: Form, rt: &Routine, tables: &mut [Table]) {
    use xalu::cols as c;
    let (s1, r2, input0) = (half() - 1, n() - 1, n());
    let mut forged = rt.vals[input0];
    forged[0] = forged[0] + FE::one();
    let chip = &mut tables[0].cols;
    chip[lay::OUT_ADDR][s1] = FE::from(input0 as u64);
    chip[lay::MULT][s1] = FE::one();
    if form.framed() {
        chip[FP][s1] = FE::from(fp(0));
    }
    for k in 0..3 {
        chip[c::OUT0 + k][s1] = forged[k];
        chip[c::B0 + k][r2] = forged[k];
        chip[c::OUT0 + k][r2] = chip[c::A0 + k][r2] + forged[k];
    }
    let input = tables
        .iter_mut()
        .find(|t| t.name == "P0_INPUT")
        .expect("the input table");
    input.cols[4][0] = input.cols[4][0] - FE::one();
}

fn build_mutant(form: Form, rt: &Routine, m: Mutant, log: usize) -> Vec<Table> {
    let mut tables = build(form, rt, &mutate(m, log), log);
    if m == Mutant::MultForge {
        forge_mult(form, rt, &mut tables);
    }
    tables
}

// ------------------------------ prove, verify ------------------------------

type Proved = BlockProved<F, E>;

fn shapes(tables: &[Table]) -> Vec<(usize, usize)> {
    tables.iter().map(|t| (t.cols.len(), t.log)).collect()
}

/// One prove: `(commit secs, prove secs, proof)`, or the prover's refusal.
fn prove(tables: &[Table]) -> Result<(f64, f64, Proved), String> {
    let committed: Vec<CommittedTable<'_, F, E>> = tables
        .iter()
        .map(|t| {
            CommittedTable::new(
                t.air.constraint_program(),
                t.air.constraints_meta(),
                t.air.bus_interactions(),
                t.cols.len(),
                t.log,
                Uniforms::default(),
                |col| t.cols[col as usize].clone(),
            )
            .map_err(|e| format!("table: {e:?}"))
        })
        .collect::<Result<_, _>>()?;
    let shapes = shapes(tables);
    let config = wlfm_config(WlfmRate::Two, &shapes);
    let sizes = multilinear_block::block_groups(&shapes, config.format.stack, wlfm_group_polys())
        .map_err(|e| format!("groups: {e:?}"))?;
    let t_a = Instant::now();
    let committed = BlockCommitted::commit::<multilinear::whir_hash::WhirSponge>(
        committed,
        &sizes,
        &config,
        multilinear::whir_commit::TreeDrop::uniform(0),
        Narrowing::Wide,
        false,
    )
    .map_err(|e| format!("phase A: {e:?}"))?;
    let commit = t_a.elapsed().as_secs_f64();
    let mut transcript = multilinear::whir_hash::whir_sponge();
    let t_b = Instant::now();
    let proved =
        multilinear_block::block_prove_on_forks::<F, E, multilinear::whir_hash::WhirSponge>(
            committed,
            &config,
            &mut transcript,
            &[],
            &[],
            &|g| g,
            &ArgueDeviation::default(),
        )
        .map_err(|e| format!("phase B: {e:?}"))?;
    Ok((commit, t_b.elapsed().as_secs_f64(), proved))
}

/// The verifier: shapes, groups, layouts and statements from the AIRs and
/// heights alone, balance 0, every check.
fn verify(tables: &[Table], proved: &Proved) -> Result<(), String> {
    let shapes = shapes(tables);
    let config = wlfm_config(WlfmRate::Two, &shapes);
    let sizes = multilinear_block::block_groups(&shapes, config.format.stack, wlfm_group_polys())
        .map_err(|e| format!("{e:?}"))?;
    let (layouts, domains) =
        crate::multilinear_prove::stacks(&shapes, &sizes, &config).map_err(|e| format!("{e:?}"))?;
    let table_layouts: Vec<TableLayout<'_, F, E>> = tables
        .iter()
        .map(|t| crate::multilinear_prove::layout_of(&t.air, t.cols.len(), t.log))
        .collect::<Result<_, _>>()
        .map_err(|e| format!("{e:?}"))?;
    let statements: Vec<TableStatement<'_, F, E>> =
        table_layouts.iter().map(TableLayout::statement).collect();
    let mut transcript = multilinear::whir_hash::whir_sponge();
    multilinear_block::block_verify_with::<F, E, multilinear::whir_hash::WhirSponge>(
        &proved.0,
        &proved.4,
        &proved.1,
        &proved.2,
        &[],
        &statements,
        &layouts,
        &domains,
        &sizes,
        &FieldElement::<E>::zero(),
        &config,
        &mut transcript,
        VerifierChecks::ALL,
        None,
    )
    .map_err(|e| format!("{e:?}"))
}

/// `ACCEPTED`, or why it was refused.
fn judge(tables: &[Table]) -> String {
    match catch_unwind(AssertUnwindSafe(|| prove(tables))) {
        Err(_) => "REFUSED(prover panicked)".into(),
        Ok(Err(e)) => format!("REFUSED(prover: {})", short(&e)),
        Ok(Ok((_, _, proved))) => {
            match catch_unwind(AssertUnwindSafe(|| verify(tables, &proved))) {
                Err(_) => "REFUSED(verifier panicked)".into(),
                Ok(Err(e)) => format!("REFUSED(verifier: {})", short(&e)),
                Ok(Ok(())) => "ACCEPTED".into(),
            }
        }
    }
}

fn short(e: &str) -> String {
    e.chars().take(160).collect()
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).expect("a time"));
    v[v.len() / 2]
}

fn env_usize(key: &str, default: usize) -> usize {
    std::env::var(key)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

const ALL_FORMS: [Form; 10] = [
    Form::Plain,
    Form::Fetch,
    Form::FetchFp,
    Form::ChainE3,
    Form::Chain,
    Form::Cont,
    Form::ContOpen,
    Form::SpineFree,
    Form::Spine,
    Form::FetchGate,
];

#[test]
#[ignore = "P0 probes: honest proofs verify, each cover's mutants; run on a box"]
fn row_cost_cover_probes() {
    let log = env_usize("ROW_COST_PROBE_LOG", 18);
    assert!(log > rom_log() + 1, "the mutants need three instances");
    let rt = routine();
    let _card = super::device_permit::hold_labeled("row_cost_probe");
    let mutants = [
        Mutant::Honest,
        Mutant::Double,
        Mutant::Skip,
        Mutant::WrongFp,
        Mutant::Chunk,
        Mutant::MultForge,
    ];
    let mut bad = Vec::new();
    for form in ALL_FORMS {
        for m in mutants {
            let tables = build_mutant(form, &rt, m, log);
            let verdict = judge(&tables);
            eprintln!("PROBE form={form:?} mutant={m:?} -> {verdict}");
            let accepted = verdict == "ACCEPTED";
            if m == Mutant::Honest && !accepted {
                bad.push(format!("{form:?} honest not accepted"));
            }
            let sound = if m == Mutant::MultForge {
                form.gate()
            } else {
                matches!(form, Form::Chain | Form::Cont | Form::Spine)
            };
            if sound && m != Mutant::Honest && accepted {
                bad.push(format!("{form:?} accepted {m:?}"));
            }
        }
    }
    eprintln!("PROBE summary bad={bad:?}");
    assert!(bad.is_empty(), "{bad:?}");
}

const TIMED: [Form; 7] = [
    Form::Plain,
    Form::Fetch,
    Form::FetchFp,
    Form::ChainE3,
    Form::Chain,
    Form::Cont,
    Form::Spine,
];

#[test]
#[ignore = "E3/P0 timing on the card; run on a card box with --ignored --nocapture"]
fn row_cost_fetch_and_chain() {
    let log = env_usize("ROW_COST_LOG", 22);
    let reps = env_usize("ROW_COST_REPS", 5);
    assert!(log > rom_log(), "the chip must cover the program table");
    let rt = routine();
    let seq = honest(log);
    let built: Vec<Vec<Table>> = TIMED.iter().map(|&f| build(f, &rt, &seq, log)).collect();
    let _card = super::device_permit::hold_labeled("row_cost");
    for (form, tables) in TIMED.iter().zip(&built) {
        let widths: Vec<usize> = tables.iter().map(|t| t.cols.len()).collect();
        let inter: Vec<usize> = tables
            .iter()
            .map(|t| t.air.bus_interactions().len())
            .collect();
        eprintln!("ROWCOST shape form={form:?} widths={widths:?} interactions={inter:?}");
    }
    let mut totals: Vec<Vec<f64>> = vec![Vec::new(); TIMED.len()];
    for rep in 0..=reps {
        for (k, &form) in TIMED.iter().enumerate() {
            let (commit, prove_s, proved) = prove(&built[k]).expect("honest prove");
            let ver = if rep == 0 {
                match verify(&built[k], &proved) {
                    Ok(()) => " verified=ok".to_string(),
                    Err(e) => format!(" verified=FAILED({})", short(&e)),
                }
            } else {
                String::new()
            };
            drop(proved);
            eprintln!(
                "ROWCOST rep={rep} form={form:?} commit={commit:.3} prove={prove_s:.3} \
                 total={:.3}{}{ver}",
                commit + prove_s,
                if rep == 0 { " (warm-up)" } else { "" }
            );
            if rep > 0 {
                totals[k].push(commit + prove_s);
            }
        }
    }
    let m: Vec<f64> = totals.into_iter().map(median).collect();
    let line: Vec<String> = TIMED
        .iter()
        .zip(&m)
        .map(|(f, t)| format!("{f:?}={t:.3}({:.3}x)", t / m[0]))
        .collect();
    eprintln!("ROWCOST median log={log} {}", line.join(" "));
}

#[test]
#[ignore = "P0': the wide chip under the chain, 2^21-line routine; run on a card box"]
fn row_cost_wide() {
    let log = env_usize("ROW_COST_LOG", 22);
    let reps = env_usize("ROW_COST_REPS", 3);
    ROM_LOG_DYN.store(
        env_usize("ROW_COST_WIDE_ROM", 21),
        std::sync::atomic::Ordering::Relaxed,
    );
    assert!(log > rom_log(), "two instances at least");
    let rt = routine();
    let _card = super::device_permit::hold_labeled("row_cost_wide");
    if env_usize("ROW_COST_WIDE_PROBES", 0) == 1 {
        for m in [
            Mutant::Honest,
            Mutant::Double,
            Mutant::Skip,
            Mutant::WrongFp,
            Mutant::Chunk,
            Mutant::MultForge,
        ] {
            let tables = build_mutant(Form::WideChain, &rt, m, log);
            eprintln!(
                "PROBE wide form=WideChain mutant={m:?} -> {}",
                judge(&tables)
            );
        }
    }
    let forms = [Form::WidePlain, Form::WideChain];
    let seq = honest(log);
    let built: Vec<Vec<Table>> = forms.iter().map(|&f| build(f, &rt, &seq, log)).collect();
    for (form, tables) in forms.iter().zip(&built) {
        let widths: Vec<usize> = tables.iter().map(|t| t.cols.len()).collect();
        eprintln!("ROWCOST shape form={form:?} widths={widths:?}");
    }
    let mut totals: Vec<Vec<f64>> = vec![Vec::new(); forms.len()];
    for rep in 0..=reps {
        for (k, &form) in forms.iter().enumerate() {
            let (commit, prove_s, proved) = prove(&built[k]).expect("honest prove");
            let ver = if rep == 0 {
                match verify(&built[k], &proved) {
                    Ok(()) => " verified=ok".to_string(),
                    Err(e) => format!(" verified=FAILED({})", short(&e)),
                }
            } else {
                String::new()
            };
            drop(proved);
            eprintln!(
                "ROWCOST rep={rep} form={form:?} commit={commit:.3} prove={prove_s:.3} \
                 total={:.3}{ver}",
                commit + prove_s
            );
            if rep > 0 {
                totals[k].push(commit + prove_s);
            }
        }
    }
    let m: Vec<f64> = totals.into_iter().map(median).collect();
    eprintln!(
        "ROWCOST median wide log={log} WidePlain={:.3} WideChain={:.3} ratio={:.3}",
        m[0],
        m[1],
        m[1] / m[0]
    );
}
