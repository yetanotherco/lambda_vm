//! Check and evaluate a level program in address-contiguous [`SealedPiece`]s. Emit the compiler's
//! instruction rows and fold each table at the proof's point. [`Joiner`] accounts for later reads
//! of constants, declared cells and the front piece before returning the column sums.
//!
//! Preserve the admission checks across the split. Each piece checks unique writes, ordered
//! operands, valid reads and hint bounds. Recount multiplicities after the select pass and verify
//! row partition, selectors, tags and flags. The join checks address tiling, cross-piece reads and
//! counts, total rows and multiplicity bounds. Implicit
//! padding contributes zero. A failed check returns an error.

use std::collections::{HashMap, HashSet};

use math::field::traits::IsPrimeField;
use multilinear::mle::{PointWeights, SparseFold};

use crate::tables::types::{FE, FEE, GoldilocksExtension, GoldilocksField};

use super::builder::one_output_selects;
use super::compiler::{
    ColumnGroup, LfmColumnGroups, NUM_CHIPS, backfill, chip, chip_rows_of, emit_rows,
};
use super::instr::{Addr, Instr};
use super::validator::{self, LfmViolation, RowStarts};
use super::wlfm::{TableRows, TableSource};

/// A table's row weights at its point.
pub(crate) type Weights = PointWeights<GoldilocksExtension>;

/// A run of a program's instructions as one builder emitted it: the
/// addresses `[first_addr, end_addr)` it allocated, its instructions (each
/// multiplicity still zero), how often the builder saw each of its own
/// addresses read so far (by address), and how often it saw each address
/// below the run read by the run (sorted by address).
#[derive(Clone, Debug, Default)]
pub(crate) struct SealedPiece {
    pub(crate) first_addr: u64,
    pub(crate) end_addr: u64,
    pub(crate) instrs: Vec<Instr>,
    pub(crate) reads: Vec<u64>,
    pub(crate) outside: Vec<(u64, u64)>,
    /// The piece's fresh constants' addresses, ascending: rows the builder
    /// made outside its pool ([`super::builder::LfmBuilder::felt_lit`]), so
    /// no other part interns or reuses them.
    pub(crate) fresh: Vec<u64>,
}

/// Where a piece's rows start in the whole program: its first row in each
/// chip, and the cap tables before it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PieceStart {
    pub(crate) rows: [usize; NUM_CHIPS],
    pub(crate) cap_tables: u64,
}

/// Why a piece, or the pieces together, are refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Refusal {
    /// A check of the whole-program validator, by its violation.
    Admission(LfmViolation),
    /// A rule of the pieces themselves: a write or a read outside the
    /// addresses a piece may touch, a later read of a cell that is neither a
    /// constant nor declared, a count that disagrees.
    Piece(String),
}

impl Refusal {
    /// The refusal's text, as the verifier reports it.
    pub(crate) fn text(&self) -> String {
        match self {
            Refusal::Admission(v) => format!("not admissible: {v:?}"),
            Refusal::Piece(why) => format!("not admissible (level 1 in pieces): {why}"),
        }
    }
}

impl From<LfmViolation> for Refusal {
    fn from(v: LfmViolation) -> Self {
        Refusal::Admission(v)
    }
}

fn piece_err<T>(why: impl Into<String>) -> Result<T, Refusal> {
    Err(Refusal::Piece(why.into()))
}

/// What every piece of one level is checked and folded against: the level's
/// tables, each table with instruction columns' row weights at its point,
/// each chip's real rows in all, the whole program's multiplicity bound,
/// whether its one-output select pass applies and whether it has lean
/// compressions.
pub(crate) struct LevelFrame {
    pub(crate) tables: Vec<TableRows>,
    pub(crate) weights: Vec<Option<Weights>>,
    /// Each chip's tables, by index, in row order.
    by_chip: [Vec<usize>; NUM_CHIPS],
    pub(crate) totals: [usize; NUM_CHIPS],
    pub(crate) mult_bound: u64,
    pub(crate) lean_selects: bool,
    pub(crate) lean_tables: bool,
}

impl LevelFrame {
    /// The frame of a program of `totals` rows by chip over `tables` (its
    /// shape's, [`super::wlfm::table_rows`]), `counts` columns a table, the
    /// points one a table with columns, in table order, each of its table's
    /// height (refused otherwise), under a builder whose lean select pass is
    /// on when `b3_lean` ([`super::builder::LfmBuilder::b3_lean`]).
    pub(crate) fn new(
        tables: Vec<TableRows>,
        counts: &[usize],
        points: &[Vec<FEE>],
        totals: [usize; NUM_CHIPS],
        b3_lean: bool,
    ) -> Result<Self, Refusal> {
        Self::new_where(tables, counts, points, totals, b3_lean, |_| true)
    }

    /// [`Self::new`] with the weights of the digested tables `folded` names alone; every
    /// digested table's point and width are checked.
    pub(crate) fn new_where(
        tables: Vec<TableRows>,
        counts: &[usize],
        points: &[Vec<FEE>],
        totals: [usize; NUM_CHIPS],
        b3_lean: bool,
        folded: impl Fn(&TableSource) -> bool,
    ) -> Result<Self, Refusal> {
        if counts.len() != tables.len() {
            return piece_err(format!(
                "{} column counts for {} tables",
                counts.len(),
                tables.len()
            ));
        }
        let mut points = points.iter();
        let mut weights = Vec::with_capacity(tables.len());
        let mut by_chip: [Vec<usize>; NUM_CHIPS] = Default::default();
        for (t, (table, &count)) in tables.iter().zip(counts).enumerate() {
            if count > 0 {
                let point = points.next().ok_or_else(|| {
                    Refusal::Piece(format!("no point for table {t} with instruction columns"))
                })?;
                if 1usize.checked_shl(point.len() as u32) != Some(table.padded) {
                    return piece_err(format!(
                        "table {t}'s point has {} coordinates for {} rows",
                        point.len(),
                        table.padded
                    ));
                }
                if count != table.width {
                    return piece_err(format!(
                        "table {t} has {count} columns and is {} wide",
                        table.width
                    ));
                }
                weights.push(folded(&table.source).then(|| Weights::new(point)));
            } else {
                weights.push(None);
            }
            if let TableSource::Chip { chip, .. } = table.source {
                by_chip[chip].push(t);
            }
        }
        if points.next().is_some() {
            return piece_err("more points than tables with instruction columns");
        }
        let lean_tables = totals[chip::B3L] > 0 || totals[chip::B2L] > 0;
        Ok(Self {
            tables,
            weights,
            by_chip,
            totals,
            mult_bound: validator::mult_bound_of_rows(&totals),
            lean_selects: b3_lean && lean_tables,
            lean_tables,
        })
    }

    /// The table and its row holding chip `c`'s row `row`.
    fn locate(&self, c: usize, row: usize) -> Option<(usize, usize)> {
        self.by_chip[c]
            .iter()
            .find_map(|&t| match self.tables[t].source {
                TableSource::Chip { from, real, .. } if (from..from + real).contains(&row) => {
                    Some((t, row - from))
                }
                _ => None,
            })
    }
}

/// Where a cell's multiplicity sits: chip `chip`'s row `row` (in the whole
/// program's numbering of that chip), column `col`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CountAt {
    pub(crate) chip: usize,
    pub(crate) row: usize,
    pub(crate) col: usize,
}

/// What a checked piece leaves the join.
#[derive(Debug, Default)]
#[cfg_attr(test, derive(Clone, PartialEq, Eq))]
pub(crate) struct PieceOut {
    pub(crate) first_addr: u64,
    pub(crate) end_addr: u64,
    /// Its rows in each chip, after the select pass, and its cap tables.
    pub(crate) rows: [usize; NUM_CHIPS],
    pub(crate) cap_tables: u64,
    /// Each table it has rows in, with its columns' partial sums.
    pub(crate) sums: Vec<(usize, Vec<FEE>)>,
    /// Its reads of addresses below it, as the builder counted them (and
    /// the recount found them).
    pub(crate) outside: Vec<(u64, u64)>,
    /// The addresses below it its instructions are ordered after (reads
    /// and a conditional hint's bit).
    pub(crate) outside_scheduled: Vec<u64>,
    /// Its constants' cells with their `LFM_CONST` row and their count so
    /// far, and its declared cells with where their multiplicity sits and
    /// its value so far.
    pub(crate) consts: HashMap<u64, (usize, u64)>,
    pub(crate) declared: HashMap<u64, (CountAt, u64)>,
    /// Its addresses no instruction writes, ascending.
    pub(crate) unwritten: Vec<u64>,
    /// The largest arena index each arena's hints name.
    pub(crate) max_hint: HashMap<u32, u32>,
    /// Its reads recounted (its own and its outside ones), and the
    /// multiplicities its rows hold.
    pub(crate) reads_total: u64,
    pub(crate) mults_total: u64,
}

/// Check, emit and fold one piece. Later pieces may read its constants or declared outputs; each
/// declared output must come from a non-select write in this piece. The join adds those later
/// reads. For the front, feed the later counts into both the builder count and the recount.
pub(crate) fn consume(
    mut piece: SealedPiece,
    start: &PieceStart,
    frame: &LevelFrame,
    declared: &[u64],
    later: &[(u64, u64)],
) -> Result<PieceOut, Refusal> {
    let (first, end) = (piece.first_addr, piece.end_addr);
    let len = end
        .checked_sub(first)
        .ok_or_else(|| Refusal::Piece("a piece ends before it starts".into()))?
        as usize;
    if piece.reads.len() != len {
        return piece_err(format!(
            "a piece of {len} addresses carries {} read counts",
            piece.reads.len()
        ));
    }
    if piece.outside.windows(2).any(|w| w[0].0 >= w[1].0)
        || piece.outside.last().is_some_and(|&(a, _)| a >= first)
    {
        return piece_err("a piece's outside reads are not distinct addresses below it");
    }
    let own = |a: u64| (first..end).contains(&a);
    for &(a, n) in later {
        if !own(a) {
            return piece_err(format!("a later read of address {a} outside the piece"));
        }
        piece.reads[(a - first) as usize] += n;
    }
    #[cfg(test)]
    let mut timing = consume_timing::Timer::start();
    // Check 1: every write inside the piece's addresses, once, on the
    // instructions as the builder emitted them (a select writes both its
    // outputs here, whatever the pass below makes of it).
    let mut writes = Vec::new();
    {
        let mut emitted = vec![false; len];
        for instr in &piece.instrs {
            writes.clear();
            instr.writes_into(&mut writes);
            for &Addr(w) in &writes {
                if !own(w) {
                    return piece_err(format!(
                        "a write of address {w} outside the piece's addresses {first}..{end}"
                    ));
                }
                let slot = &mut emitted[(w - first) as usize];
                if *slot {
                    return Err(LfmViolation::DoubleWrite { addr: w }.into());
                }
                *slot = true;
            }
        }
    }
    // Rebuild the written set after the one-output select pass. A dropped output must count as
    // unwritten for operand checks and when joining pieces.
    if frame.lean_selects {
        let counts = &piece.reads;
        one_output_selects(&mut piece.instrs, |a| {
            a.0.checked_sub(first)
                .and_then(|k| counts.get(k as usize))
                .is_none_or(|&n| n == 0)
        });
    }
    let mut written = vec![false; len];
    for instr in &piece.instrs {
        writes.clear();
        instr.writes_into(&mut writes);
        for &Addr(w) in &writes {
            written[(w - first) as usize] = true;
        }
    }
    // Checks 2 and 3: every read of the piece's addresses written, every
    // operand below its instruction's first write; reads below the piece
    // listed for the join.
    let mut scheduled: HashSet<u64> = HashSet::new();
    let mut reads = Vec::new();
    for (idx, instr) in piece.instrs.iter().enumerate() {
        writes.clear();
        instr.writes_into(&mut writes);
        let min_write = writes.iter().map(|a| a.0).min();
        reads.clear();
        instr.reads_into(&mut reads);
        for &Addr(r) in &reads {
            if r >= end {
                return piece_err(format!(
                    "a read of address {r}, at or past the piece's end {end}"
                ));
            }
            if r >= first {
                if !written[(r - first) as usize] {
                    return Err(LfmViolation::ReadOfUnwritten { addr: r }.into());
                }
            } else {
                scheduled.insert(r);
            }
            if let Some(w) = min_write
                && r >= w
            {
                return Err(LfmViolation::CyclicRead {
                    instr: idx,
                    addr: r,
                }
                .into());
            }
        }
    }
    // The builder's counts of reads of unwritten addresses: none (the
    // compiler's second invariant).
    for (k, &n) in piece.reads.iter().enumerate() {
        if n != 0 && !written[k] {
            return Err(LfmViolation::ReadOfUnwritten {
                addr: first + k as u64,
            }
            .into());
        }
    }
    let unwritten: Vec<u64> = (0..len)
        .filter(|&k| !written[k])
        .map(|k| first + k as u64)
        .collect();
    drop(written);
    #[cfg(test)]
    timing.lap(0);
    // Check 4's recount: the piece's own reads, and its reads below it.
    let mut recount = vec![0u64; len];
    for &(a, n) in later {
        recount[(a - first) as usize] += n;
    }
    let mut outside_recount: HashMap<u64, u64> = HashMap::new();
    let mut reads_total = 0u64;
    for instr in &piece.instrs {
        reads.clear();
        instr.reads_into(&mut reads);
        for &Addr(r) in &reads {
            reads_total += 1;
            if r >= first {
                recount[(r - first) as usize] += 1;
            } else {
                *outside_recount.entry(r).or_insert(0) += 1;
            }
        }
    }
    // The builder's reads from outside, against the recount's.
    if piece.outside.len() != outside_recount.len()
        || piece
            .outside
            .iter()
            .any(|(a, n)| outside_recount.get(a) != Some(n))
    {
        return piece_err(
            "the builder's reads of cells below the piece are not the recount's".to_string(),
        );
    }
    drop(outside_recount);

    #[cfg(test)]
    timing.lap(1);
    // Pass 1: each write's multiplicity, its builder count.
    {
        let counts = &piece.reads;
        let mut take = |a: Addr| counts[(a.0 - first) as usize];
        for instr in &mut piece.instrs {
            backfill(instr, &mut take);
        }
    }
    // Check 4: each multiplicity against the recount; check 4b.
    let mut max_hint: HashMap<u32, u32> = HashMap::new();
    for instr in &piece.instrs {
        validator::check_instr_multiplicities(instr, &mut |a, found| {
            let expected = recount[(a.0 - first) as usize];
            if expected != found {
                return Err(LfmViolation::MultMismatch {
                    addr: a.0,
                    expected,
                    found,
                });
            }
            Ok(())
        })?;
        // Check 7's indices, for the join.
        let Instr::Hint { arena, index, .. } = instr else {
            continue;
        };
        let m = max_hint.entry(*arena).or_insert(*index);
        *m = (*m).max(*index);
    }
    drop(recount);

    #[cfg(test)]
    timing.lap(2);
    // The piece's constants and declared cells, where their counts sit.
    let mut rank = [0usize; NUM_CHIPS];
    let mut consts = HashMap::new();
    let declared_set: HashSet<u64> = declared.iter().copied().collect();
    let mut declared_at = HashMap::new();
    for instr in &piece.instrs {
        let (c, n) = chip_rows_of(instr);
        let row = start.rows[c] + rank[c];
        if let Instr::Const { out, .. } = instr {
            consts.insert(out.0, (row, piece.reads[(out.0 - first) as usize]));
        }
        if !declared_set.is_empty() {
            writes.clear();
            instr.writes_into(&mut writes);
            for &Addr(w) in &writes {
                if declared_set.contains(&w) {
                    if matches!(instr, Instr::Select { .. } | Instr::Mux { .. }) {
                        return piece_err(format!(
                            "declared cell {w} is written by a select, whose one-output form \
                             no piece decides alone"
                        ));
                    }
                    let col = count_column(instr, Addr(w))?;
                    let value = piece.reads[(w - first) as usize];
                    declared_at.insert(w, (CountAt { chip: c, row, col }, value));
                }
            }
        }
        rank[c] += n;
    }
    if let Some(&missing) = declared_set.iter().find(|d| !declared_at.contains_key(d)) {
        return piece_err(format!(
            "declared cell {missing} is not written by its piece"
        ));
    }

    #[cfg(test)]
    timing.lap(3);
    // Pass 2: the rows, from the piece's first row in each chip.
    let rows = emit_rows(&piece.instrs, start.rows[chip::B3L], start.rows[chip::B2L]);
    #[cfg(not(test))]
    let groups = LfmColumnGroups::from_array(rows.into_array().map(|b| b.unpadded()));
    // A test's fault: one cell of this piece's rows changed.
    #[cfg(test)]
    let groups = {
        let mut groups = rows.into_array().map(|b| b.unpadded());
        if let Some(f) = row_faults::get()
            && f.first_addr == first
            && let Some(cell) = groups[f.chip]
                .data
                .get_mut(f.row * groups[f.chip].width + f.col)
        {
            *cell = FE::from(f.value);
        }
        LfmColumnGroups::from_array(groups)
    };
    validator::check_group_shapes(&groups, &piece.instrs)?;
    drop(piece.instrs);
    #[cfg(test)]
    timing.lap(4);
    validator::check_rows(
        &groups,
        RowStarts {
            b3l: start.rows[chip::B3L],
            b2l: start.rows[chip::B2L],
            cap_row: start.rows[chip::CAP],
            cap_tag: start.cap_tables,
        },
        frame.lean_tables,
    )?;
    validator::check_mult_ranges_under(&groups, frame.mult_bound)?;
    #[cfg(test)]
    timing.lap(5);
    // Every multiplicity the rows hold: the validator's send gates.
    let mut mults_total = 0u64;
    for (_, group, cols) in validator::mult_columns(&groups) {
        for row in 0..group.real_rows {
            for &col in &cols {
                mults_total += GoldilocksField::canonical(group.at(row, col).value());
            }
        }
    }
    let cap_tables = (0..groups.cap.real_rows)
        .filter(|&row| {
            GoldilocksField::canonical(groups.cap.at(row, super::layout::cap::INDEX).value()) == 0
        })
        .count() as u64;

    #[cfg(test)]
    timing.lap(6);
    // The fold: each chip's rows into the tables they sit in.
    let mut sums: HashMap<usize, Vec<FEE>> = HashMap::new();
    let mut real = [0usize; NUM_CHIPS];
    for (c, group) in groups.as_array().into_iter().enumerate() {
        real[c] = group.real_rows;
        fold_chip(frame, c, start.rows[c], group, &mut sums)?;
    }
    #[cfg(test)]
    timing.lap(7);
    let mut sums: Vec<(usize, Vec<FEE>)> = sums.into_iter().collect();
    sums.sort_by_key(|(t, _)| *t);
    let mut outside_scheduled: Vec<u64> = scheduled.into_iter().collect();
    outside_scheduled.sort_unstable();
    Ok(PieceOut {
        first_addr: first,
        end_addr: end,
        rows: real,
        cap_tables,
        sums,
        outside: piece.outside,
        outside_scheduled,
        consts,
        declared: declared_at,
        unwritten,
        max_hint,
        reads_total,
        mults_total,
    })
}

/// The column of `instr`'s row that holds `cell`'s multiplicity: the one
/// cell of the row that moves when that multiplicity goes from 0 to 1, read
/// off the compiler's own row emission.
fn count_column(instr: &Instr, cell: Addr) -> Result<usize, Refusal> {
    let row = |m: u64| {
        let mut one = instr.clone();
        backfill(&mut one, &mut |a| if a == cell { m } else { 0 });
        let groups = emit_rows(std::slice::from_ref(&one), 0, 0).into_array();
        groups
            .into_iter()
            .find(|g| g.real_rows > 0)
            .map(|g| g.data[..g.width].to_vec())
    };
    let (zero, one) = (row(0), row(1));
    let (Some(zero), Some(one)) = (zero, one) else {
        return piece_err(format!("cell {}'s writer takes no row", cell.0));
    };
    let moved: Vec<usize> = (0..zero.len()).filter(|&k| zero[k] != one[k]).collect();
    match moved.as_slice() {
        [col] => Ok(*col),
        _ => piece_err(format!(
            "cell {}'s multiplicity is not one cell of its writer's row",
            cell.0
        )),
    }
}

/// Chip `c`'s rows `[first, first + group.real_rows)` folded into the
/// tables they sit in; refused when a row sits in none.
fn fold_chip(
    frame: &LevelFrame,
    c: usize,
    first: usize,
    group: &ColumnGroup,
    sums: &mut HashMap<usize, Vec<FEE>>,
) -> Result<(), Refusal> {
    let n = group.real_rows;
    if n == 0 {
        return Ok(());
    }
    let mut covered = 0usize;
    for &t in &frame.by_chip[c] {
        let TableSource::Chip { from, real, .. } = frame.tables[t].source else {
            continue;
        };
        let lo = first.max(from);
        let hi = (first + n).min(from + real);
        if lo >= hi {
            continue;
        }
        covered += hi - lo;
        if let Some(weights) = &frame.weights[t] {
            let w = group.width;
            let sum = sums.entry(t).or_insert_with(|| vec![FEE::zero(); w]);
            weights
                .fold_rows(
                    lo - from,
                    &group.data[(lo - first) * w..(hi - first) * w],
                    w,
                    sum,
                )
                .map_err(|e| Refusal::Piece(format!("table {t}'s fold: {e:?}")))?;
        }
    }
    if covered != n {
        return piece_err(format!(
            "chip {c}'s rows {first}..{} sit past its tables",
            first + n
        ));
    }
    Ok(())
}

/// The fixed tables' columns at their points: `LFM_RANGE`, the lean round
/// rows (a function of the compression count) and the lean byte table.
///
/// By closed form, not row by row: the range and round tables by
/// [`fold_affine_periodic`] (each column a function of the row's residue plus
/// a multiple of its quotient), the byte table by [`byte_table_sums`]. The
/// same sums as the row fold ([`fixed_sums_by_rows`], the reference the tests
/// hold them to): the field is exact, the terms only regrouped.
pub(crate) fn fixed_sums(frame: &LevelFrame) -> Result<Vec<(usize, Vec<FEE>)>, Refusal> {
    let mut out = Vec::new();
    for (t, table) in frame.tables.iter().enumerate() {
        let Some(weights) = &frame.weights[t] else {
            continue;
        };
        let refuse = |e: multilinear::Error| Refusal::Piece(format!("table {t}'s fold: {e:?}"));
        match table.source {
            TableSource::Chip { .. } => {}
            TableSource::Range { from, real } => {
                if from + real > super::layout::range::NUM_ROWS {
                    return piece_err(format!("table {t}'s rows are past the range group"));
                }
                // Row `i` holds `i`: residue 0 of 1, its quotient once.
                let v = fold_affine_periodic(weights, from, real, 1, &[vec![0]], &[1]);
                out.push((t, v.map_err(refuse)?));
            }
            TableSource::Bytes => match byte_table_sums(weights) {
                Some(v) => out.push((t, v)),
                None => {
                    let cols = super::blake3_lean::table_prep_columns();
                    let rows = super::blake3_lean::table::ROWS;
                    let mut data = Vec::with_capacity(rows * cols.len());
                    for r in 0..rows {
                        data.extend(cols.iter().map(|c| c[r]));
                    }
                    let mut sum = vec![FEE::zero(); cols.len()];
                    weights
                        .fold_rows(0, &data, cols.len(), &mut sum)
                        .map_err(refuse)?;
                    out.push((t, sum));
                }
            },
            TableSource::Spread => {
                let data = super::blake2b_lean::spread_prep_data();
                let width = super::blake2b_lean::spread::PREP_WIDTH;
                let mut sum = vec![FEE::zero(); width];
                weights
                    .fold_rows(0, &data, width, &mut sum)
                    .map_err(refuse)?;
                out.push((t, sum));
            }
            TableSource::Rounds { from, compressions } => {
                let v = round_table_sums(weights, from, compressions, table.padded, false);
                out.push((t, v.map_err(refuse)?));
            }
            TableSource::B2lRounds { from, compressions } => {
                let v = round_table_sums(weights, from, compressions, table.padded, true);
                out.push((t, v.map_err(refuse)?));
            }
        }
    }
    Ok(out)
}

/// The lean round rows `[from, from + padded)` of a program of `compressions` compressions
/// (BLAKE3's, or BLAKE2b's when `b2`) at the weights' point: the rows below the last round by
/// [`fold_affine_periodic`], the rest zero.
pub(crate) fn round_table_sums(
    weights: &Weights,
    from: usize,
    compressions: usize,
    padded: usize,
    b2: bool,
) -> Result<Vec<FEE>, multilinear::Error> {
    let (m, prep): (usize, &dyn Fn(usize, usize) -> Vec<u64>) = if b2 {
        (super::blake2b_lean::ROUNDS, &|i, n| {
            super::b3l_tables::b2l_round_prep(i, n).to_vec()
        })
    } else {
        (super::layout::b3l::ROUNDS, &|i, n| {
            super::b3l_tables::round_prep(i, n).to_vec()
        })
    };
    let (alpha, beta) = affine_periodic_of(m, prep);
    let count = (m * compressions).saturating_sub(from).min(padded);
    fold_affine_periodic(weights, from, count, m, &alpha, &beta)
}

/// A round table's rows as `prep(i, n)` makes them below its last round, `alpha[i mod m] +
/// beta · (i div m)` per column: `alpha` from the first `m` rows, `beta` the step one
/// compression later (the tag's 1). Checked on the second and third compressions' rows.
fn affine_periodic_of(
    m: usize,
    prep: &dyn Fn(usize, usize) -> Vec<u64>,
) -> (Vec<Vec<u64>>, Vec<u64>) {
    let alpha: Vec<Vec<u64>> = (0..m).map(|s| prep(s, 1)).collect();
    let beta: Vec<u64> = prep(m, 2)
        .iter()
        .zip(&alpha[0])
        .map(|(b, a)| b.wrapping_sub(*a))
        .collect();
    for (s, base) in alpha.iter().enumerate() {
        for q in 1..3u64 {
            let row = prep(q as usize * m + s, 3);
            let model = base.iter().zip(&beta).map(|(a, b)| a + q * b);
            assert!(
                row.iter().copied().eq(model),
                "a round table's row {s} + {q}·{m} is not its affine model"
            );
        }
    }
    (alpha, beta)
}

/// `Σ_{j < count} weight(j) · v(from + j)` per column, where row `i`'s cells are
/// `alpha[i mod m][k] + beta[k] · (i div m)` (the rest of the table zero): by blocks of the
/// weights' low table (`2^low` rows), each whole block from the low weights summed by residue
/// once (`S_r`, and `T` the low weights times their row's quotient), the last part block row by
/// row. For a block starting at `from + h·2^low = m·Q + c`, row `l` of it has residue
/// `(c + l) mod m` and quotient `Q + (c + l) div m`; with `l = m·a + r`, `(c + l) div m = a +
/// [c + r ≥ m]`. Refused as the row fold refuses it when the rows run past the table.
pub(crate) fn fold_affine_periodic(
    weights: &Weights,
    from: usize,
    count: usize,
    m: usize,
    alpha: &[Vec<u64>],
    beta: &[u64],
) -> Result<Vec<FEE>, multilinear::Error> {
    let width = beta.len();
    let mut sum = vec![FEE::zero(); width];
    if count == 0 {
        return Ok(sum);
    }
    if count > weights.rows() {
        return Err(multilinear::Error::VariableCountMismatch {
            expected: weights.rows(),
            got: count,
        });
    }
    let (low, high, lw) = weights.parts();
    let block = 1usize << low;
    let whole = count >> low;
    if whole > 0 {
        // Per residue of the row within a block: its low weights' sum.
        let mut s = vec![FEE::zero(); m];
        let mut quot = FEE::zero();
        for (l, w) in lw.iter().enumerate() {
            s[l % m] += *w;
            let a = (l / m) as u64;
            if a != 0 {
                quot += FE::from(a) * w;
            }
        }
        let s_all: FEE = s.iter().fold(FEE::zero(), |acc, x| acc + x);
        // Per block offset c: the residue part of each column, and the quotient's carry part.
        let mut g = vec![vec![FEE::zero(); width]; m];
        let mut carry = vec![quot; m];
        for c in 0..m {
            for (r, sr) in s.iter().enumerate() {
                let row = &alpha[(c + r) % m];
                for (gk, &a) in g[c].iter_mut().zip(row) {
                    if a != 0 {
                        *gk += FE::from(a) * sr;
                    }
                }
                if c + r >= m {
                    carry[c] += *sr;
                }
            }
        }
        for (h, hw) in high.iter().enumerate().take(whole) {
            let start = from + h * block;
            let (q, c) = (start / m, start % m);
            let quotient = FE::from(q as u64) * &s_all + &carry[c];
            for ((out, gk), &b) in sum.iter_mut().zip(&g[c]).zip(beta) {
                let v = if b == 0 {
                    *gk
                } else {
                    gk + FE::from(b) * &quotient
                };
                *out += hw * &v;
            }
        }
    }
    let first = whole << low;
    if first < count {
        let mut data = Vec::with_capacity((count - first) * width);
        for i in from + first..from + count {
            let (q, r) = ((i / m) as u64, i % m);
            data.extend(
                alpha[r]
                    .iter()
                    .zip(beta)
                    .map(|(&a, &b)| FE::from(a) + FE::from(q) * FE::from(b)),
            );
        }
        weights.fold_rows(first, &data, width, &mut sum)?;
    }
    Ok(sum)
}

/// The lean byte table's five columns at the weights' point by closed form, when the table is
/// its `2^16` rows under a low table of `2^12` (else `None`: the row fold). Row `h·2^12 + l`,
/// `l = 2^8·l_hi + l_lo`, holds `A = l_lo`, `B = 2^4·h + l_hi`, `X = A xor B = LO + 2^4·HI`,
/// `LO = (l_lo mod 2^4) xor l_hi`, `HI = (l_lo div 2^4) xor h` ([`super::blake3_lean::table_prep_columns`]).
pub(crate) fn byte_table_sums(weights: &Weights) -> Option<Vec<FEE>> {
    use super::blake3_lean::table;
    let (low, high, lw) = weights.parts();
    if low != 12 || high.len() << low != table::ROWS || table::PREP_WIDTH != 5 {
        return None;
    }
    let (mut s, mut a0, mut b0, mut lo0) = (FEE::zero(), FEE::zero(), FEE::zero(), FEE::zero());
    let mut by_top = vec![FEE::zero(); 16];
    for (l, w) in lw.iter().enumerate() {
        let (l_lo, l_hi) = (l & 0xFF, l >> 8);
        s += *w;
        if l_lo != 0 {
            a0 += FE::from(l_lo as u64) * w;
        }
        if l_hi != 0 {
            b0 += FE::from(l_hi as u64) * w;
        }
        let lo = (l_lo & 15) ^ l_hi;
        if lo != 0 {
            lo0 += FE::from(lo as u64) * w;
        }
        by_top[l_lo >> 4] += *w;
    }
    let mut out = vec![FEE::zero(); 5];
    for (h, hw) in high.iter().enumerate() {
        let hi = by_top
            .iter()
            .enumerate()
            .fold(FEE::zero(), |acc, (v, u)| match v ^ h {
                0 => acc,
                x => acc + FE::from(x as u64) * u,
            });
        let b = &b0 + FE::from(16 * h as u64) * &s;
        let x = &lo0 + FE::from(16) * &hi;
        out[table::A] += hw * &a0;
        out[table::B] += hw * &b;
        out[table::X] += hw * &x;
        out[table::LO] += hw * &lo0;
        out[table::HI] += hw * &hi;
    }
    Some(out)
}

/// [`fixed_sums`] row by row, as it was made before its closed forms: the reference.
#[cfg(test)]
pub(crate) fn fixed_sums_by_rows(frame: &LevelFrame) -> Result<Vec<(usize, Vec<FEE>)>, Refusal> {
    let mut out = Vec::new();
    for (t, table) in frame.tables.iter().enumerate() {
        let Some(weights) = &frame.weights[t] else {
            continue;
        };
        let fold = |data: &[FE], width: usize| -> Result<Vec<FEE>, Refusal> {
            let mut sum = vec![FEE::zero(); width];
            weights
                .fold_rows(0, data, width, &mut sum)
                .map_err(|e| Refusal::Piece(format!("table {t}'s fold: {e:?}")))?;
            Ok(sum)
        };
        match table.source {
            TableSource::Chip { .. } => {}
            TableSource::Range { from, real } => {
                let g = super::trace::range_group();
                let rows = g.data.get(from * g.width..(from + real) * g.width);
                let rows = rows.ok_or_else(|| {
                    Refusal::Piece(format!("table {t}'s rows are past the range group"))
                })?;
                out.push((t, fold(rows, g.width)?));
            }
            TableSource::Bytes => {
                let cols = super::blake3_lean::table_prep_columns();
                let rows = super::blake3_lean::table::ROWS;
                let mut data = Vec::with_capacity(rows * cols.len());
                for r in 0..rows {
                    data.extend(cols.iter().map(|c| c[r]));
                }
                out.push((t, fold(&data, cols.len())?));
            }
            TableSource::Spread => {
                let data = super::blake2b_lean::spread_prep_data();
                out.push((t, fold(&data, super::blake2b_lean::spread::PREP_WIDTH)?));
            }
            TableSource::Rounds { from, compressions }
            | TableSource::B2lRounds { from, compressions } => {
                let b2 = matches!(table.source, TableSource::B2lRounds { .. });
                // The table's rows in blocks, each a function of its index.
                const BLOCK: usize = 1 << 12;
                let width = table.width;
                let mut sum = vec![FEE::zero(); width];
                let mut data = Vec::with_capacity(BLOCK * width);
                let mut row = 0usize;
                while row < table.padded {
                    let block_end = (row + BLOCK).min(table.padded);
                    data.clear();
                    for i in row..block_end {
                        if b2 {
                            data.extend(
                                super::b3l_tables::b2l_round_prep(from + i, compressions)
                                    .map(FE::from),
                            );
                        } else {
                            data.extend(
                                super::b3l_tables::round_prep(from + i, compressions).map(FE::from),
                            );
                        }
                    }
                    weights
                        .fold_rows(row, &data, width, &mut sum)
                        .map_err(|e| Refusal::Piece(format!("table {t}'s fold: {e:?}")))?;
                    row = block_end;
                }
                out.push((t, sum));
            }
        }
    }
    Ok(out)
}

/// A piece's summary the join keeps: its addresses and where the counts of
/// the cells a later piece may read sit.
struct Kept {
    first: u64,
    end: u64,
    start: PieceStart,
    rows: [usize; NUM_CHIPS],
    cap_tables: u64,
    consts: HashMap<u64, (usize, u64)>,
    declared: HashMap<u64, (CountAt, u64)>,
    /// Ascending: each piece's list is made in address order.
    unwritten: Vec<u64>,
}

/// ★ The join: the pieces' outputs added as they come (in any order), then
/// [`Self::finish`] with the front.
pub(crate) struct Joiner {
    sums: HashMap<usize, Vec<FEE>>,
    kept: Vec<Kept>,
    /// Every piece's reads of cells below it, added up by cell.
    outside: HashMap<u64, u64>,
    scheduled: HashSet<u64>,
    max_hint: HashMap<u32, u32>,
    reads_total: u64,
    mults_total: u64,
    rows: [usize; NUM_CHIPS],
    /// Design B1 (witness multiplicities): the front must leave address 0, the sink, unwritten
    /// ([`Self::require_sink`]).
    sink: bool,
}

impl Joiner {
    pub(crate) fn new() -> Self {
        Self {
            sums: HashMap::new(),
            kept: Vec::new(),
            outside: HashMap::new(),
            scheduled: HashSet::new(),
            max_hint: HashMap::new(),
            reads_total: 0,
            mults_total: 0,
            rows: [0; NUM_CHIPS],
            sink: false,
        }
    }

    /// ★ Design B1, premise (Z) (`SOUNDNESS.md` section 8): a level whose send counts are witness
    /// columns reserves address 0 as the sink, which no instruction writes, so a count padding
    /// rows put there meets no read. [`Self::finish`] then refuses a front that writes it. The
    /// builder already never hands address 0 out and a read of it is refused as a read of an
    /// unwritten cell; this states the premise where the verifier joins the program.
    pub(crate) fn require_sink(&mut self) {
        self.sink = true;
    }

    /// Adds one piece's output, the piece checked from `start`.
    pub(crate) fn add(&mut self, out: PieceOut, start: &PieceStart) -> Result<(), Refusal> {
        #[cfg(all(test, feature = "parallel", not(feature = "blake2b-320")))]
        super::pieces_oracle_tests::record_piece(&out);
        let PieceOut {
            first_addr,
            end_addr,
            rows,
            cap_tables,
            sums,
            outside,
            outside_scheduled,
            consts,
            declared,
            unwritten,
            max_hint,
            reads_total,
            mults_total,
        } = out;
        for (t, part) in sums {
            match self.sums.get_mut(&t) {
                Some(sum) => {
                    for (s, p) in sum.iter_mut().zip(&part) {
                        *s += *p;
                    }
                }
                None => {
                    self.sums.insert(t, part);
                }
            }
        }
        for (a, n) in outside {
            *self.outside.entry(a).or_insert(0) += n;
        }
        self.scheduled.extend(outside_scheduled);
        for (arena, index) in max_hint {
            let m = self.max_hint.entry(arena).or_insert(index);
            *m = (*m).max(index);
        }
        self.reads_total += reads_total;
        self.mults_total += mults_total;
        for (total, n) in self.rows.iter_mut().zip(rows) {
            *total += n;
        }
        self.kept.push(Kept {
            first: first_addr,
            end: end_addr,
            start: *start,
            rows,
            cap_tables,
            consts,
            declared,
            unwritten,
        });
        Ok(())
    }

    /// Finish the front with all later reads counted. Add every cross-piece read to its writer's
    /// multiplicity and row fold. Check address tiling, written operands, hint bounds, hash width,
    /// cap eligibility, total rows and integer read balance, then return the column sums in table
    /// order.
    pub(crate) fn finish(
        mut self,
        front: SealedPiece,
        front_start: &PieceStart,
        frame: &LevelFrame,
        num_addrs: u64,
        arena_lens: &[u32],
    ) -> Result<Vec<Vec<FEE>>, Refusal> {
        let front_end = front.end_addr;
        if front.first_addr != 0 {
            return piece_err("the front does not start at address 0");
        }
        // Every later read of a front cell is a count of the front's.
        let mut added: Vec<(u64, u64)> = Vec::new();
        let mut front_later: Vec<(u64, u64)> = Vec::new();
        let outside = std::mem::take(&mut self.outside);
        for (&a, &n) in &outside {
            if a < front_end {
                front_later.push((a, n));
            } else {
                added.push((a, n));
            }
        }
        front_later.sort_unstable();
        let front_out = consume(front, front_start, frame, &[], &front_later)?;
        if !front_out.outside.is_empty() {
            return piece_err("the front reads below address 0");
        }
        // `unwritten` is ascending: address 0 is unwritten when it is the list's first.
        if self.sink && front_out.unwritten.first() != Some(&0) {
            return piece_err(
                "witness multiplicities: the front writes address 0, the sink (premise Z)",
            );
        }
        self.add(front_out, front_start)?;
        // The pieces tile the address space, and each piece's rows start
        // where the rows of the pieces before it end.
        self.kept.sort_by_key(|k| k.first);
        let mut at = 0u64;
        let mut run = PieceStart::default();
        for k in &self.kept {
            if k.first != at {
                return piece_err(format!(
                    "the pieces' addresses do not tile the program's: a piece starts at {} \
                     after {at}",
                    k.first
                ));
            }
            if k.start != run {
                return piece_err(format!(
                    "the piece at address {} was checked from rows {:?} and the rows before it \
                     end at {:?}",
                    k.first, k.start, run
                ));
            }
            at = k.end;
            for (r, n) in run.rows.iter_mut().zip(k.rows) {
                *r += n;
            }
            run.cap_tables += k.cap_tables;
        }
        if at != num_addrs {
            return piece_err(format!(
                "the pieces' addresses end at {at}, the program's at {num_addrs}"
            ));
        }
        let owner = |a: u64| -> Option<&Kept> {
            let k = self.kept.partition_point(|k| k.end <= a);
            self.kept.get(k).filter(|k| k.first <= a)
        };
        // Every read below a piece is of a written cell.
        for &a in self.scheduled.iter().chain(outside.keys()) {
            match owner(a) {
                Some(k) if k.unwritten.binary_search(&a).is_err() => {}
                _ => return Err(LfmViolation::ReadOfUnwritten { addr: a }.into()),
            }
        }
        // Every later read of a non-front cell: a constant's or a declared
        // cell's, added at its count's cell.
        let mut adds_total = 0u64;
        added.sort_unstable();
        for (a, n) in added {
            let k = owner(a).ok_or(LfmViolation::ReadOfUnwritten { addr: a })?;
            let (at, local) = match (k.consts.get(&a), k.declared.get(&a)) {
                (Some(&(row, local)), _) => (
                    CountAt {
                        chip: chip::CONST,
                        row,
                        col: super::layout::const_::MULT,
                    },
                    local,
                ),
                (None, Some(&(at, local))) => (at, local),
                (None, None) => {
                    return piece_err(format!(
                        "cell {a} of a sealed piece is read by a later piece and is neither a \
                         constant nor declared"
                    ));
                }
            };
            // Check 9 on the cell's whole count.
            let total = local.saturating_add(n);
            if total > frame.mult_bound {
                return Err(LfmViolation::MultOutOfRange {
                    chip: "a cell read across pieces",
                    row: at.row,
                    col: at.col,
                    mult: total,
                    bound: frame.mult_bound,
                }
                .into());
            }
            adds_total += n;
            let (t, j) = frame
                .locate(at.chip, at.row)
                .ok_or_else(|| Refusal::Piece(format!("cell {a}'s count sits in no table")))?;
            if let Some(weights) = &frame.weights[t] {
                let sum = self
                    .sums
                    .entry(t)
                    .or_insert_with(|| vec![FEE::zero(); frame.tables[t].width]);
                sum[at.col] += FEE::from(n) * weights.weight(j);
            }
        }
        // Check 7: hints inside the arena.
        let mut arenas: Vec<(&u32, &u32)> = self.max_hint.iter().collect();
        arenas.sort_unstable();
        for (&arena, &index) in arenas {
            if arena_lens
                .get(arena as usize)
                .is_none_or(|&len| index >= len)
            {
                return Err(LfmViolation::ArenaOutOfBounds { arena, index }.into());
            }
        }
        // Check 11: cap rows only beside lean compressions, BLAKE3 or BLAKE2b ones (the frame's
        // and the whole validator's rule).
        if (self.rows[chip::CAP] > 0 || self.rows[chip::CAP_READ] > 0)
            && self.rows[chip::B3L] == 0
            && self.rows[chip::B2L] == 0
        {
            return Err(LfmViolation::CapWithoutLeanTables.into());
        }
        if self.rows != frame.totals {
            return piece_err(format!(
                "the pieces' rows {:?} are not the shape's {:?}",
                self.rows, frame.totals
            ));
        }
        // Reconcile the instruction read recount with folded multiplicities, including later reads.
        // This catches a lost cross-piece increment even after the per-piece counts pass. The
        // post-select written set rejects reads of dropped outputs.
        if self.reads_total != self.mults_total + adds_total {
            return piece_err(format!(
                "{} reads recounted and {} multiplicities held",
                self.reads_total,
                self.mults_total + adds_total
            ));
        }
        for (t, sum) in fixed_sums(frame)? {
            self.sums.insert(t, sum);
        }
        // A table with columns and no row sums to zero in each.
        Ok((0..frame.tables.len())
            .map(|t| {
                self.sums
                    .remove(&t)
                    .unwrap_or_else(|| match frame.weights[t] {
                        Some(_) => vec![FEE::zero(); frame.tables[t].width],
                        None => Vec::new(),
                    })
            })
            .collect())
    }
}

/// Count one part as if emitted after the front. Include its own addresses, chip rows and
/// constants; the final merge deduplicates constants across parts.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct PartCount {
    /// Total instructions emitted by this part when counted alone.
    pub(crate) instrs: usize,
    pub(crate) allocs: u64,
    pub(crate) rows: [usize; NUM_CHIPS],
    pub(crate) consts: Vec<[u64; 4]>,
    /// Each constant's address less the part's first address, as the count
    /// emitted it (parallel to `consts`): where [`const_seats`] places the
    /// constants the part makes first.
    pub(crate) const_at: Vec<u64>,
    pub(crate) one_output_selects: usize,
    pub(crate) cap_tables: u64,
    pub(crate) arena_words: u32,
    pub(crate) outputs: usize,
    pub(crate) front_reads: Vec<u64>,
    pub(crate) selects: Vec<(u64, u64)>,
}

/// Count and discard each emitted instruction chunk. Retain each select's output counts so the
/// final whole-program pass can determine whether an output is unused.
#[derive(Debug)]
pub(crate) struct ChunkCounter {
    every: usize,
    front_end: u64,
    first_addr: u64,
    end_addr: u64,
    count: PartCount,
    /// Reads plus one by address offset from `first_addr`, or zero for an address
    /// that is not a select output.
    select_reads: Vec<u64>,
    selects: Vec<(u64, u64)>,
    largest: usize,
}

impl ChunkCounter {
    /// A counter of a part that starts at address `first_addr`, after a
    /// front of `front_end` addresses, sealing every `every` instructions.
    pub(crate) fn new(every: usize, front_end: u64, first_addr: u64) -> Self {
        Self {
            every: every.max(1),
            front_end,
            first_addr,
            end_addr: first_addr,
            count: PartCount {
                front_reads: vec![0; front_end as usize],
                ..PartCount::default()
            },
            select_reads: Vec::new(),
            selects: Vec::new(),
            largest: 0,
        }
    }

    pub(crate) fn every(&self) -> usize {
        self.every
    }

    /// One sealed chunk counted.
    pub(crate) fn absorb(&mut self, piece: SealedPiece) {
        let first = piece.first_addr;
        self.count.instrs += piece.instrs.len();
        self.largest = self.largest.max(piece.instrs.len());
        let need = piece.end_addr.saturating_sub(self.first_addr) as usize;
        if self.select_reads.len() < need {
            self.select_reads.resize(need, 0);
        }
        for instr in &piece.instrs {
            let (c, n) = chip_rows_of(instr);
            self.count.rows[c] += n;
            match instr {
                Instr::Const { out, .. } if piece.fresh.binary_search(&out.0).is_ok() => {}
                Instr::Const { out, value, .. } => {
                    self.count.consts.push(core::array::from_fn(|i| {
                        GoldilocksField::canonical(value[i].value())
                    }));
                    self.count.const_at.push(out.0 - self.first_addr);
                }
                Instr::Select { out_l, out_r, .. } => {
                    for out in [out_l.0, out_r.0] {
                        let reads = out
                            .checked_sub(first)
                            .and_then(|k| piece.reads.get(k as usize))
                            .copied()
                            .unwrap_or(0);
                        if let Some(k) = out.checked_sub(self.first_addr)
                            && let Some(slot) = self.select_reads.get_mut(k as usize)
                        {
                            *slot = reads + 1;
                        }
                    }
                    self.selects.push((out_l.0, out_r.0));
                }
                Instr::CapTable(_) => self.count.cap_tables += 1,
                _ => {}
            }
        }
        for &(a, n) in &piece.outside {
            if a < self.front_end {
                self.count.front_reads[a as usize] += n;
            } else if let Some(k) = a.checked_sub(self.first_addr)
                && let Some(slot) = self.select_reads.get_mut(k as usize)
                && *slot != 0
            {
                *slot += n;
            }
        }
        self.end_addr = self.end_addr.max(piece.end_addr);
    }

    /// The part's count, its arena words and its bus fractions given; and
    /// the most instructions one chunk held.
    pub(crate) fn finish(self, arena_words: u32, outputs: usize) -> (PartCount, usize) {
        let unread = |a: u64| {
            a.checked_sub(self.first_addr)
                .and_then(|k| self.select_reads.get(k as usize))
                .is_none_or(|&n| n <= 1)
        };
        let one_output_selects = self
            .selects
            .iter()
            .filter(|&&(l, r)| unread(l) != unread(r))
            .count();
        (
            PartCount {
                allocs: self.end_addr - self.first_addr,
                arena_words,
                outputs,
                one_output_selects,
                ..self.count
            },
            self.largest,
        )
    }
}

/// A closed level program's parts counted: the front, each group, the tail;
/// and, a report only, what counting each group took.
#[derive(Clone, Debug, Default)]
pub(crate) struct ClosedCounts {
    pub(crate) front: PartCount,
    pub(crate) groups: Vec<PartCount>,
    pub(crate) tail: PartCount,
    pub(crate) stats: Vec<PartStats>,
    /// The most instructions the tail's builder held at once (as
    /// [`PartStats::instrs`]).
    pub(crate) tail_held: usize,
}

/// A group's count and what counting it took.
pub(crate) type GroupCount = (PartCount, PartStats);

/// What counting one group alone took: its seconds (the front re-emitted,
/// then the group), the most instructions its builder held at once (the
/// largest chunk its counter was handed, the front not counted; held whole,
/// every instruction, the front's included), and the addresses at the end.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PartStats {
    pub(crate) secs: f64,
    pub(crate) instrs: usize,
    pub(crate) addrs: u64,
}

impl ClosedCounts {
    /// The counts, without the report.
    #[cfg(test)]
    pub(crate) fn parts(&self) -> (&PartCount, &[PartCount], &PartCount) {
        (&self.front, &self.groups, &self.tail)
    }
}

/// What the count pass predicts of the pieces, in order (the front, each
/// group, the tail): each one's first address and its start, its rows by
/// chip after the select pass; and the whole program's rows by chip, its
/// address count, its hash width and whether its select pass applies.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PiecesPlan {
    pub(crate) first_addrs: Vec<u64>,
    pub(crate) starts: Vec<PieceStart>,
    pub(crate) rows: Vec<[usize; NUM_CHIPS]>,
    pub(crate) totals: [usize; NUM_CHIPS],
    pub(crate) num_addrs: u64,
    pub(crate) lean_selects: bool,
}

/// Offset each piece using global constant ownership and the select pass. Each constant belongs to
/// the front or the earliest part that uses it. Count later reads before deciding whether a select
/// output is unused.
pub(crate) fn plan_pieces(counts: &ClosedCounts, b3_lean: bool) -> Result<PiecesPlan, String> {
    let parts: Vec<&PartCount> = std::iter::once(&counts.front)
        .chain(&counts.groups)
        .chain(std::iter::once(&counts.tail))
        .collect();
    let lean_tables = parts
        .iter()
        .any(|p| p.rows[chip::B3L] > 0 || p.rows[chip::B2L] > 0);
    let lean_selects = b3_lean && lean_tables;
    let front_end = counts.front.allocs;
    let mut front_total = counts.front.front_reads.clone();
    for p in parts.iter().skip(1) {
        if p.front_reads.len() as u64 != front_end {
            return Err("a part's count reads another front".into());
        }
        for (t, n) in front_total.iter_mut().zip(&p.front_reads) {
            *t += n;
        }
    }
    let unread = |a: u64| front_total.get(a as usize).is_none_or(|&n| n == 0);
    let front_selects = counts
        .front
        .selects
        .iter()
        .filter(|&&(l, r)| unread(l) != unread(r))
        .count();
    let mut seen: HashSet<[u64; 4]> = HashSet::new();
    let mut plan = PiecesPlan {
        first_addrs: Vec::with_capacity(parts.len()),
        starts: Vec::with_capacity(parts.len()),
        rows: Vec::with_capacity(parts.len()),
        totals: [0; NUM_CHIPS],
        num_addrs: 0,
        lean_selects,
    };
    let mut start = PieceStart::default();
    for (k, p) in parts.iter().enumerate() {
        let mut rows = p.rows;
        let mut allocs = p.allocs;
        if k > 0 {
            let reused = p.consts.iter().filter(|&&v| !seen.insert(v)).count();
            rows[chip::CONST] = rows[chip::CONST]
                .checked_sub(reused)
                .ok_or("a part reuses more constants than it counts")?;
            allocs = allocs
                .checked_sub(reused as u64)
                .ok_or("a part reuses more constants than it allocates")?;
        }
        if lean_selects {
            let one = if k == 0 {
                front_selects
            } else {
                p.one_output_selects
            };
            rows[chip::SELECT] = rows[chip::SELECT]
                .checked_sub(one)
                .ok_or("a part converts more selects than it has")?;
            rows[chip::MUX] += one;
        }
        plan.first_addrs.push(plan.num_addrs);
        plan.starts.push(start);
        for (s, n) in start.rows.iter_mut().zip(rows) {
            *s += n;
        }
        start.cap_tables += p.cap_tables;
        plan.num_addrs += allocs;
        plan.rows.push(rows);
    }
    plan.totals = start.rows;
    Ok(plan)
}

// ======================= a part folded as it is emitted =======================

/// The chips' names as the validator reports them, in [`chip`] order.
const CHIP_NAMES: [&str; NUM_CHIPS] = [
    "LFM_CONST",
    "LFM_BALU",
    "LFM_XALU",
    "LFM_SELECT",
    "LFM_BITDEC",
    "LFM_LANES",
    "LFM_HINT",
    "LFM_PUBLIC",
    "B3L_HEAD",
    "LEAN_MUX",
    "LEAN_CAP",
    "LEAN_CAP_READ",
    "B2L_HEAD",
];

/// A written cell's multiplicity slot: its writer's chip, the column and the
/// part's row in that chip, packed; [`SLOT_HELD`] for a select's or a mux's
/// outputs, whose rows are placed at the part's end.
const SLOT_HELD: u64 = u64::MAX;

fn pack_slot(chip: usize, col: usize, row: usize) -> u64 {
    ((chip as u64 + 1) << 56) | ((col as u64) << 40) | row as u64
}

fn unpack_slot(slot: u64) -> (usize, usize, usize) {
    (
        ((slot >> 56) - 1) as usize,
        ((slot >> 40) & 0xFFFF) as usize,
        (slot & 0xFF_FFFF_FFFF) as usize,
    )
}

/// Each written cell of `instr` (a row of its own chip at the part's row
/// `row`) with the column its multiplicity sits in: [`backfill`]'s outputs,
/// in its order, laid out as [`emit_rows`] lays them. Selects and muxes are
/// held to the part's end and have none here.
fn mult_slots(instr: &Instr, row: usize, mut slot: impl FnMut(Addr, usize, usize)) {
    use super::layout as l;
    match instr {
        Instr::Const { out, .. } => slot(*out, l::const_::MULT, row),
        Instr::BaseAlu { out, .. } => slot(*out, l::balu::MULT, row),
        Instr::ExtAlu { out, .. } => slot(*out, l::xalu::MULT, row),
        Instr::Hint { out, .. } => slot(*out, l::hint::MULT, row),
        Instr::Pack { out, .. } => slot(*out, l::lanes::WORD_MULT, row),
        Instr::Unpack { outs, .. } => {
            for (i, out) in outs.iter().enumerate() {
                slot(*out, l::lanes::LANE_MULT0 + i, row);
            }
        }
        Instr::CapRead { out, .. } => slot(*out, l::cap_read::MULT, row),
        Instr::CapTable(t) => slot(t.handle, l::cap::H_MULT, row),
        Instr::BitDec { bits, halves, .. } => {
            for (i, (addr, _)) in bits.iter().enumerate() {
                slot(*addr, l::bitdec::bit_mult(i), row);
            }
            if let Some([h0, h1]) = halves {
                slot(h0.0, l::bitdec::HALF0_MULT, row);
                slot(h1.0, l::bitdec::HALF1_MULT, row);
            }
        }
        Instr::B3l(k) => {
            for j in 0..l::b3l::DIGEST_WORDS {
                slot(k.outs[j], l::b3l::ocnt(j), row);
            }
            if let Some(rev) = &k.rev {
                for j in 0..l::b3l::DIGEST_WORDS {
                    slot(rev.outs[j], l::b3l::rcnt(j), row);
                }
            }
        }
        Instr::B2l(k) => {
            use super::blake2b_lean::head as h;
            for j in 0..4 {
                slot(k.outs[j], h::OCNT + j, row);
            }
            if let Some((a, _)) = k.tail {
                slot(a, h::TCNT, row);
            }
            if let Some(rev) = &k.rev {
                for j in 0..2 {
                    slot(rev.outs[j], h::RCNT + j, row);
                }
            }
        }
        Instr::Select { .. } | Instr::Mux { .. } | Instr::Public { .. } => {}
    }
}

/// ★ One part of a level program checked and folded as it is emitted, a
/// chunk of instructions at a time, holding no more of it than a chunk:
/// [`consume`]'s checks and fold, the same verdict and the same output,
/// streamed.
///
/// - As each chunk arrives: every write inside the part's addresses and
///   written once (a bitset); every read below the part's end, and below
///   every write of its instruction when the cell is already written (a read
///   of a cell not yet written is held: it is today's "read of an unwritten
///   cell" if the cell is never written, else the operand-order check);
///   each read of the part's cells counted, each read below the part listed;
///   the chunk's rows by today's encoder ([`emit_rows`]), held to today's
///   shape and row checks ([`validator::check_group_shapes`],
///   [`validator::check_rows`], from the chunk's first rows) and folded
///   ([`fold_chip`]) with every multiplicity zero; each written cell's
///   multiplicity slot recorded. Selects and muxes are held.
/// - At the part's end, with the builder's read counts: the held selects
///   through today's select pass and encoder; the held reads; the builder's
///   counts of unwritten cells; the reads below the part against the
///   builder's; each written cell's count against the recount (check 4);
///   the declared cells; each multiplicity against the bound (check 9); and
///   each count folded at its slot, which is the multiplicity columns' fold.
pub(crate) struct PartFolder<Fr: std::ops::Deref<Target = LevelFrame>> {
    frame: Fr,
    start: PieceStart,
    first: u64,
    end: u64,
    every: usize,
    written: Vec<u64>,
    slots: Vec<u64>,
    recount: Vec<u32>,
    /// Reads of the part's cells not yet written when read: the address,
    /// the instruction's index and its first write.
    held_reads: Vec<(u64, usize, Option<u64>)>,
    outside: HashMap<u64, u64>,
    /// Selects and muxes, in program order.
    held: Vec<Instr>,
    rank: [usize; NUM_CHIPS],
    cap_tables: u64,
    /// The part's constants: their addresses and rows.
    consts: Vec<(u64, usize)>,
    /// The constants the part makes, in order: `(value, address)`.
    made: Vec<([u64; 4], u64)>,
    /// The fresh constants' addresses the builder noted ([`Self::note_fresh`]).
    fresh: std::collections::HashSet<u64>,
    sums: HashMap<usize, Vec<FEE>>,
    max_hint: HashMap<u32, u32>,
    reads_total: u64,
    index: usize,
    error: Option<Refusal>,
    writes: Vec<Addr>,
    reads: Vec<Addr>,
    /// The chunks' row builders, kept for their buffers.
    rows: Option<super::compiler::GroupBuilders>,
}

/// The instructions a [`PartFolder`] takes at once: a chunk whose rows stay
/// in a core's cache (on one RTX 5090 host's 12 cores, level 1 of 25481021
/// folds in 0.36 s at 2^12 and 0.60 s at 2^16).
pub(crate) const FOLD_CHUNK: usize = 1 << 12;

impl<Fr: std::ops::Deref<Target = LevelFrame>> PartFolder<Fr> {
    /// A folder of the part at addresses `[first, end)` whose rows start at
    /// `start`, under `frame`, taking `every` instructions at a time.
    pub(crate) fn new(frame: Fr, start: PieceStart, first: u64, end: u64, every: usize) -> Self {
        let len = end.saturating_sub(first) as usize;
        Self {
            frame,
            start,
            first,
            end,
            every: every.max(1),
            written: vec![0u64; len.div_ceil(64)],
            slots: vec![0u64; len],
            recount: vec![0u32; len],
            held_reads: Vec::new(),
            outside: HashMap::new(),
            held: Vec::new(),
            rank: [0; NUM_CHIPS],
            cap_tables: 0,
            consts: Vec::new(),
            made: Vec::new(),
            fresh: std::collections::HashSet::new(),
            sums: HashMap::new(),
            max_hint: HashMap::new(),
            reads_total: 0,
            index: 0,
            error: None,
            writes: Vec::new(),
            reads: Vec::new(),
            rows: None,
        }
    }

    pub(crate) fn every(&self) -> usize {
        self.every
    }

    /// The constants the part made, in order: `(value, address)`
    /// ([`check_made`]).
    pub(crate) fn made(&self) -> &[([u64; 4], u64)] {
        &self.made
    }

    /// Whether the part publishes a word (a row of the public chip).
    pub(crate) fn publishes(&self) -> bool {
        self.rank[chip::PUBLIC] > 0
    }

    fn is_written(&self, k: usize) -> bool {
        self.written[k / 64] >> (k % 64) & 1 == 1
    }

    /// The next chunk of the part's instructions, in program order. A
    /// refusal is kept and returned by [`Self::finish`]; nothing after it is
    /// read.
    /// The fresh constants among the next chunk's instructions: made outside
    /// the pool, so not the part's own interned constants ([`check_made`]).
    pub(crate) fn note_fresh(&mut self, fresh: &[u64]) {
        self.fresh.extend(fresh.iter().copied());
    }

    pub(crate) fn absorb(&mut self, instrs: &[Instr]) {
        if self.error.is_some() {
            return;
        }
        if let Err(refusal) = self.absorb_checked(instrs) {
            self.error = Some(refusal);
        }
    }

    fn absorb_checked(&mut self, instrs: &[Instr]) -> Result<(), Refusal> {
        let (first, end) = (self.first, self.end);
        let rank_before = self.rank;
        let caps_before = self.cap_tables;
        let mut cap_instrs = 0u64;
        for instr in instrs {
            let idx = self.index;
            self.index += 1;
            // Check 1: every write inside the part, once.
            self.writes.clear();
            instr.writes_into(&mut self.writes);
            let mut min_write: Option<u64> = None;
            for &Addr(w) in &self.writes {
                if !(first..end).contains(&w) {
                    return piece_err(format!(
                        "a write of address {w} outside the piece's addresses {first}..{end}"
                    ));
                }
                let k = (w - first) as usize;
                if self.is_written(k) {
                    return Err(LfmViolation::DoubleWrite { addr: w }.into());
                }
                self.written[k / 64] |= 1 << (k % 64);
                min_write = Some(min_write.map_or(w, |m| m.min(w)));
            }
            // Checks 2 and 3, and the recount.
            self.reads.clear();
            instr.reads_into(&mut self.reads);
            for &Addr(r) in &self.reads {
                self.reads_total += 1;
                if r >= end {
                    return piece_err(format!(
                        "a read of address {r}, at or past the piece's end {end}"
                    ));
                }
                if r >= first {
                    let k = (r - first) as usize;
                    self.recount[k] = self.recount[k].checked_add(1).ok_or_else(|| {
                        Refusal::Piece(format!("address {r}'s reads overflow a count"))
                    })?;
                    if !self.is_written(k) {
                        self.held_reads.push((r, idx, min_write));
                        continue;
                    }
                } else {
                    *self.outside.entry(r).or_insert(0) += 1;
                }
                if let Some(w) = min_write
                    && r >= w
                {
                    return Err(LfmViolation::CyclicRead {
                        instr: idx,
                        addr: r,
                    }
                    .into());
                }
            }
            // The rows' bookkeeping: each written cell's slot. An instruction
            // that writes takes a row of its own (an empty cap table would
            // give its handle the next table's row).
            let (c, n) = chip_rows_of(instr);
            if n == 0 && !self.writes.is_empty() {
                return piece_err(format!(
                    "instruction {idx} writes and takes no row of chip {c}"
                ));
            }
            match instr {
                Instr::Select { .. } | Instr::Mux { .. } => {
                    for &Addr(w) in &self.writes {
                        self.slots[(w - first) as usize] = SLOT_HELD;
                    }
                    self.held.push(instr.clone());
                    continue;
                }
                Instr::Const { out, value, .. } => {
                    self.consts.push((out.0, self.start.rows[c] + self.rank[c]));
                    if !self.fresh.contains(&out.0) {
                        self.made.push((
                            core::array::from_fn(|i| GoldilocksField::canonical(value[i].value())),
                            out.0,
                        ));
                    }
                }
                Instr::Hint { arena, index, .. } => {
                    let m = self.max_hint.entry(*arena).or_insert(*index);
                    *m = (*m).max(*index);
                }
                Instr::CapTable(_) => cap_instrs += 1,
                _ => {}
            }
            let row = self.rank[c];
            let slots = &mut self.slots;
            mult_slots(instr, row, |a, col, row| {
                if let Some(k) = a.0.checked_sub(first) {
                    slots[k as usize] = pack_slot(c, col, row);
                }
            });
            self.rank[c] += n;
        }
        // The chunk's rows: today's encoder, shape and row checks, then the
        // fold (multiplicities zero: they are folded at the part's end).
        let b3l_first = self.start.rows[chip::B3L] + rank_before[chip::B3L];
        let b2l_first = self.start.rows[chip::B2L] + rank_before[chip::B2L];
        let mut rows = self
            .rows
            .take()
            .unwrap_or_else(|| super::compiler::GroupBuilders::new(b3l_first, b2l_first));
        super::compiler::emit_rows_into(&mut rows, instrs);
        #[allow(unused_mut)]
        let mut groups = rows.take_groups().into_array_owned();
        #[cfg(test)]
        for f in row_faults::both().into_iter().flatten() {
            if f.first_addr == first
                && f.chip != chip::SELECT
                && f.chip != chip::MUX
                && let Some(local) = f.row.checked_sub(rank_before[f.chip])
                && let Some(cell) = groups[f.chip]
                    .data
                    .get_mut(local * groups[f.chip].width + f.col)
            {
                *cell = FE::from(f.value);
            }
        }
        let groups = LfmColumnGroups::from_array(groups);
        validator::check_group_shapes(&groups, instrs)?;
        validator::check_rows(
            &groups,
            RowStarts {
                b3l: b3l_first,
                b2l: b2l_first,
                cap_row: self.start.rows[chip::CAP] + rank_before[chip::CAP],
                cap_tag: self.start.cap_tables + caps_before,
            },
            self.frame.lean_tables,
        )?;
        // Check 9 on the matrix: every multiplicity cell of every chip is
        // zero as emitted (the counts are folded at their slots at the
        // part's end, and bounded there).
        validator::check_mult_ranges_under(&groups, 0)?;
        // The cap tables, counted from the matrix: index-0 rows, one a table
        // instruction.
        let tables = (0..groups.cap.real_rows)
            .filter(|&row| {
                GoldilocksField::canonical(groups.cap.at(row, super::layout::cap::INDEX).value())
                    == 0
            })
            .count() as u64;
        if tables != cap_instrs {
            return piece_err(format!(
                "a chunk's cap rows open {tables} tables for {cap_instrs} table instructions"
            ));
        }
        self.cap_tables += tables;
        for (c, group) in groups.as_array().into_iter().enumerate() {
            if c == chip::SELECT || c == chip::MUX {
                continue;
            }
            if group.real_rows != self.rank[c] - rank_before[c] {
                return piece_err(format!(
                    "chip {c}'s rows in a chunk: {} encoded, {} counted",
                    group.real_rows,
                    self.rank[c] - rank_before[c]
                ));
            }
            fold_chip(
                &self.frame,
                c,
                self.start.rows[c] + rank_before[c],
                group,
                &mut self.sums,
            )?;
        }
        rows.restore(
            groups,
            self.start.rows[chip::B3L] + self.rank[chip::B3L],
            self.start.rows[chip::B2L] + self.rank[chip::B2L],
        );
        self.rows = Some(rows);
        Ok(())
    }

    /// The part's end: [`consume`]'s checks that need the builder's counts,
    /// and its output. `reads` are the builder's counts of the part's cells,
    /// by address from the part's first; `outside` its counts of the cells
    /// below the part; `declared` the cells later parts read; `later` the
    /// reads of the part's cells counted elsewhere (the front's).
    pub(crate) fn finish(
        mut self,
        reads: &[u64],
        outside: &[(u64, u64)],
        declared: &[u64],
        later: &[(u64, u64)],
    ) -> Result<PieceOut, Refusal> {
        if let Some(refusal) = self.error.take() {
            return Err(refusal);
        }
        let (first, end) = (self.first, self.end);
        let len = end
            .checked_sub(first)
            .ok_or_else(|| Refusal::Piece("a piece ends before it starts".into()))?
            as usize;
        if reads.len() != len {
            return piece_err(format!(
                "a piece of {len} addresses carries {} read counts",
                reads.len()
            ));
        }
        if outside.windows(2).any(|w| w[0].0 >= w[1].0)
            || outside.last().is_some_and(|&(a, _)| a >= first)
        {
            return piece_err("a piece's outside reads are not distinct addresses below it");
        }
        let mut counts = reads.to_vec();
        for &(a, n) in later {
            if !(first..end).contains(&a) {
                return piece_err(format!("a later read of address {a} outside the piece"));
            }
            let k = (a - first) as usize;
            counts[k] = counts[k]
                .checked_add(n)
                .ok_or_else(|| Refusal::Piece(format!("address {a}'s reads overflow a count")))?;
            self.recount[k] = u32::try_from(n)
                .ok()
                .and_then(|n| self.recount[k].checked_add(n))
                .ok_or_else(|| Refusal::Piece(format!("address {a}'s reads overflow a count")))?;
        }
        // The select pass over the held selects and muxes, by the builder's
        // counts; an output it drops is unwritten.
        let mut before = Vec::with_capacity(self.held.len());
        let mut ends = Vec::with_capacity(self.held.len());
        for instr in &self.held {
            instr.writes_into(&mut before);
            ends.push(before.len());
        }
        if self.frame.lean_selects {
            one_output_selects(&mut self.held, |a| {
                a.0.checked_sub(first)
                    .and_then(|k| counts.get(k as usize))
                    .is_none_or(|&n| n == 0)
            });
        }
        let mut after = Vec::new();
        let mut start = 0;
        for (instr, end) in self.held.iter().zip(ends) {
            after.clear();
            instr.writes_into(&mut after);
            for &Addr(w) in &before[start..end] {
                if !after.contains(&Addr(w)) {
                    let k = (w - first) as usize;
                    self.written[k / 64] &= !(1 << (k % 64));
                    // A dropped output read by the instructions: today's
                    // check 2 (its count from the builder is zero).
                    if self.recount[k] > 0 {
                        return Err(LfmViolation::ReadOfUnwritten { addr: w }.into());
                    }
                }
            }
            start = end;
        }
        // The held reads: check 2 on the written set, then check 3.
        for &(r, idx, min_write) in &self.held_reads {
            if !self.is_written((r - first) as usize) {
                return Err(LfmViolation::ReadOfUnwritten { addr: r }.into());
            }
            if let Some(w) = min_write
                && r >= w
            {
                return Err(LfmViolation::CyclicRead {
                    instr: idx,
                    addr: r,
                }
                .into());
            }
        }
        // The builder's counts of reads of unwritten addresses: none.
        for (k, &n) in counts.iter().enumerate() {
            if n != 0 && !self.is_written(k) {
                return Err(LfmViolation::ReadOfUnwritten {
                    addr: first + k as u64,
                }
                .into());
            }
        }
        // The builder's reads from outside, against the recount's.
        if outside.len() != self.outside.len()
            || outside.iter().any(|(a, n)| self.outside.get(a) != Some(n))
        {
            return piece_err(
                "the builder's reads of cells below the piece are not the recount's".to_string(),
            );
        }
        // Check 4: each written cell's multiplicity (the builder's count) is
        // its recount.
        for (k, (&count, &recount)) in counts.iter().zip(&self.recount).enumerate() {
            if self.is_written(k) && count != u64::from(recount) {
                return Err(LfmViolation::MultMismatch {
                    addr: first + k as u64,
                    expected: u64::from(recount),
                    found: count,
                }
                .into());
            }
        }
        // The held rows: backfilled, encoded, checked and folded as today.
        {
            let mut take = |a: Addr| {
                a.0.checked_sub(first)
                    .and_then(|k| counts.get(k as usize))
                    .copied()
                    .unwrap_or(0)
            };
            for instr in &mut self.held {
                backfill(instr, &mut take);
            }
        }
        // The declared cells, where their counts sit (none a select's).
        let mut declared_at = HashMap::new();
        for &w in declared {
            let Some(k) = w.checked_sub(first).filter(|&k| k < len as u64) else {
                return piece_err(format!("declared cell {w} is not written by its piece"));
            };
            let k = k as usize;
            match self.slots[k] {
                SLOT_HELD => {
                    return piece_err(format!(
                        "declared cell {w} is written by a select, whose one-output form \
                         no piece decides alone"
                    ));
                }
                _ if !self.is_written(k) => {
                    return piece_err(format!("declared cell {w} is not written by its piece"));
                }
                slot => {
                    let (c, col, row) = unpack_slot(slot);
                    declared_at.insert(
                        w,
                        (
                            CountAt {
                                chip: c,
                                row: self.start.rows[c] + row,
                                col,
                            },
                            counts[k],
                        ),
                    );
                }
            }
        }
        let rows = emit_rows(&self.held, 0, 0);
        #[allow(unused_mut)]
        let mut held_groups = rows.into_array().map(|b| b.unpadded());
        #[cfg(test)]
        if let Some(f) = row_faults::get()
            && f.first_addr == first
            && (f.chip == chip::SELECT || f.chip == chip::MUX)
            && let Some(cell) = held_groups[f.chip]
                .data
                .get_mut(f.row * held_groups[f.chip].width + f.col)
        {
            *cell = FE::from(f.value);
        }
        let held_groups = LfmColumnGroups::from_array(held_groups);
        validator::check_group_shapes(&held_groups, &self.held)?;
        validator::check_rows(&held_groups, RowStarts::WHOLE, self.frame.lean_tables)?;
        validator::check_mult_ranges_under(&held_groups, self.frame.mult_bound)?;
        let mut mults_total = 0u64;
        for (_, group, cols) in validator::mult_columns(&held_groups) {
            for row in 0..group.real_rows {
                for &col in &cols {
                    mults_total += GoldilocksField::canonical(group.at(row, col).value());
                }
            }
        }
        for c in [chip::SELECT, chip::MUX] {
            let group = held_groups.as_array()[c];
            fold_chip(&self.frame, c, self.start.rows[c], group, &mut self.sums)?;
            self.rank[c] = group.real_rows;
        }
        // Check 9 on every other multiplicity, then their fold at their
        // slots: the multiplicity columns' share of the sums.
        let bound = self.frame.mult_bound;
        struct WeightedFold<'a> {
            weights: &'a Weights,
            fold: SparseFold<GoldilocksExtension>,
            sum: Vec<FEE>,
        }
        struct TableFold<'a> {
            table: usize,
            from: usize,
            real: usize,
            weighted: Option<WeightedFold<'a>>,
        }
        let flush = |run: TableFold<'_>, sums: &mut HashMap<usize, Vec<FEE>>| {
            if let Some(WeightedFold {
                weights,
                mut fold,
                mut sum,
            }) = run.weighted
            {
                weights.sparse_flush(&mut fold, &mut sum);
                sums.insert(run.table, sum);
            }
        };
        let mut located: [Option<TableFold<'_>>; NUM_CHIPS] = Default::default();
        for (k, (&slot, &count)) in self.slots.iter().zip(&counts).enumerate() {
            if slot == 0 || slot == SLOT_HELD || !self.is_written(k) {
                continue;
            }
            let (c, col, row) = unpack_slot(slot);
            let mult = count;
            if mult > bound {
                return Err(LfmViolation::MultOutOfRange {
                    chip: CHIP_NAMES[c],
                    row,
                    col,
                    mult,
                    bound,
                }
                .into());
            }
            mults_total += mult;
            if mult == 0 {
                continue;
            }
            let global = self.start.rows[c] + row;
            let located = &mut located[c];
            if !located
                .as_ref()
                .is_some_and(|run| (run.from..run.from + run.real).contains(&global))
            {
                if let Some(run) = located.take() {
                    flush(run, &mut self.sums);
                }
                let (t, from, real) = self.frame.by_chip[c]
                    .iter()
                    .find_map(|&t| match self.frame.tables[t].source {
                        TableSource::Chip { from, real, .. }
                            if (from..from + real).contains(&global) =>
                        {
                            Some((t, from, real))
                        }
                        _ => None,
                    })
                    .ok_or_else(|| {
                        Refusal::Piece(format!("chip {c}'s row {global} sits past its tables"))
                    })?;
                let weighted = self.frame.weights[t].as_ref().map(|weights| {
                    let width = self.frame.tables[t].width;
                    let sum = self
                        .sums
                        .remove(&t)
                        .unwrap_or_else(|| vec![FEE::zero(); width]);
                    WeightedFold {
                        weights,
                        fold: weights.sparse(width),
                        sum,
                    }
                });
                *located = Some(TableFold {
                    table: t,
                    from,
                    real,
                    weighted,
                });
            }
            let run = located.as_mut().expect("the chip's table fold");
            if let Some(WeightedFold { weights, fold, sum }) = &mut run.weighted {
                weights
                    .sparse_add(fold, global - run.from, col, &FE::from(mult), sum)
                    .map_err(|e| Refusal::Piece(format!("table {}'s fold: {e:?}", run.table)))?;
            }
        }
        for run in located.into_iter().flatten() {
            flush(run, &mut self.sums);
        }
        let consts = self
            .consts
            .iter()
            .map(|&(a, row)| (a, (row, counts[(a - first) as usize])))
            .collect();
        let unwritten: Vec<u64> = (0..len)
            .filter(|&k| !self.is_written(k))
            .map(|k| first + k as u64)
            .collect();
        let mut sums: Vec<(usize, Vec<FEE>)> = self.sums.into_iter().collect();
        sums.sort_by_key(|(t, _)| *t);
        let mut outside_scheduled: Vec<u64> = self.outside.keys().copied().collect();
        outside_scheduled.sort_unstable();
        let cap_tables = self.cap_tables;
        Ok(PieceOut {
            first_addr: first,
            end_addr: end,
            rows: self.rank,
            cap_tables,
            sums,
            outside: outside.to_vec(),
            outside_scheduled,
            consts,
            declared: declared_at,
            unwritten,
            max_hint: self.max_hint,
            reads_total: self.reads_total,
            mults_total,
        })
    }
}

/// [`consume`]'s verdict and output by a [`PartFolder`]: the piece's
/// instructions taken a chunk at a time. Tests only: the folder's oracle.
#[cfg(test)]
pub(crate) fn consume_streamed(
    piece: SealedPiece,
    start: &PieceStart,
    frame: &LevelFrame,
    declared: &[u64],
    later: &[(u64, u64)],
) -> Result<PieceOut, Refusal> {
    let mut folder = PartFolder::new(frame, *start, piece.first_addr, piece.end_addr, FOLD_CHUNK);
    folder.note_fresh(&piece.fresh);
    for chunk in piece.instrs.chunks(folder.every()) {
        folder.absorb(chunk);
    }
    folder.finish(&piece.reads, &piece.outside, declared, later)
}

/// A part's constants, as its [`PartFolder`] saw them made, against the
/// constants [`const_seats`] placed in it ([`check_seats`]'s rule).
pub(crate) fn check_made(
    first: u64,
    made: &[([u64; 4], u64)],
    seats: &[([u64; 4], u64)],
) -> Result<(), Refusal> {
    if made.len() == seats.len() && made.iter().zip(seats).all(|(m, s)| m == s) {
        return Ok(());
    }
    match made.iter().zip(seats).position(|(m, s)| m != s) {
        Some(i) => piece_err(format!(
            "the piece at {first} makes a constant at {} the count did not place there",
            made[i].1
        )),
        None if made.len() > seats.len() => piece_err(format!(
            "the piece at {first} makes a constant at {} the count did not place there",
            made[seats.len()].1
        )),
        None => piece_err(format!(
            "the piece at {first} makes fewer constants than the count placed in it"
        )),
    }
}

/// Each part's own constants: `(value, address in the whole program)`.
pub(crate) type ConstSeats = Vec<([u64; 4], u64)>;

/// ★ Where each part's own constants sit in the whole program, for a part
/// emitted on its own builder ([`super::builder::LfmBuilder::resume_at`]):
/// for the front, each group and the tail, the constants it makes first, in
/// the order it makes them. A constant belongs to the earliest part that
/// makes it, as in [`plan_pieces`]; the front's are made again on every
/// part's builder, so the front lists none. Its address is the part's first
/// address plus its offset in the count, less the constants before it that
/// an earlier part made (the whole program does not allocate those again).
pub(crate) fn const_seats(
    counts: &ClosedCounts,
    plan: &PiecesPlan,
) -> Result<Vec<ConstSeats>, String> {
    let parts: Vec<&PartCount> = std::iter::once(&counts.front)
        .chain(&counts.groups)
        .chain(std::iter::once(&counts.tail))
        .collect();
    if plan.first_addrs.len() != parts.len() {
        return Err(format!(
            "{} first addresses for {} parts",
            plan.first_addrs.len(),
            parts.len()
        ));
    }
    let mut seen: HashSet<[u64; 4]> = HashSet::new();
    let mut seats = Vec::with_capacity(parts.len());
    for (k, p) in parts.iter().enumerate() {
        if p.const_at.len() != p.consts.len() {
            return Err(format!(
                "part {k} counts {} constants and {} offsets",
                p.consts.len(),
                p.const_at.len()
            ));
        }
        let mut own = Vec::new();
        if k > 0 {
            let mut reused = 0u64;
            for (&value, &at) in p.consts.iter().zip(&p.const_at) {
                if seen.insert(value) {
                    let local = at
                        .checked_sub(reused)
                        .ok_or("a constant before the constants an earlier part made")?;
                    own.push((
                        value,
                        plan.first_addrs[k]
                            .checked_add(local)
                            .ok_or("a constant's address overflows")?,
                    ));
                } else {
                    reused += 1;
                }
            }
        }
        seats.push(own);
    }
    Ok(seats)
}

/// ★ A part emitted on its own builder holds exactly the constants
/// [`const_seats`] gives it, at their addresses and in order. With every
/// earlier part's held to its own, the builder of each part started from
/// the whole program's constants (by induction from the front's, which each
/// builder makes itself), so each part's emission is the whole program's.
pub(crate) fn check_seats(piece: &SealedPiece, seats: &[([u64; 4], u64)]) -> Result<(), Refusal> {
    let made = piece.instrs.iter().filter_map(|instr| match instr {
        Instr::Const { out, .. } if piece.fresh.binary_search(&out.0).is_ok() => None,
        Instr::Const { out, value, .. } => Some((
            core::array::from_fn::<u64, 4, _>(|i| GoldilocksField::canonical(value[i].value())),
            out.0,
        )),
        _ => None,
    });
    let mut want = seats.iter();
    for got in made {
        if want.next() != Some(&got) {
            return piece_err(format!(
                "the piece at {} makes a constant at {} the count did not place there",
                piece.first_addr, got.1
            ));
        }
    }
    if want.next().is_some() {
        return piece_err(format!(
            "the piece at {} makes fewer constants than the count placed in it",
            piece.first_addr
        ));
    }
    Ok(())
}

/// Tests only: [`mult_slots`] against today's encoder.
#[cfg(test)]
mod slot_tests {
    use super::super::instr::{
        B3lBlock, B3lCv, B3lOperands, B3lReversed, BaseOp, CapTableOperands, ExtOp,
    };
    use super::super::layout;
    use super::*;

    /// ★ For every instruction kind that writes and takes its own rows, each
    /// output's multiplicity sits where [`mult_slots`] puts it: the column
    /// the encoder moves when that output's multiplicity goes from 0 to 1
    /// ([`count_column`], read off [`emit_rows`]), a multiplicity column of
    /// the chip ([`validator::mult_columns`]), on the instruction's first
    /// row; and no two outputs share a cell.
    #[test]
    fn every_output_sits_in_its_encoder_column() {
        let a = |n: u64| Addr(n);
        let instrs = vec![
            Instr::Const {
                out: a(100),
                value: [FE::one(); 4],
                mult: 0,
            },
            Instr::BaseAlu {
                op: BaseOp::MulAdd,
                out: a(101),
                a: a(1),
                b: a(2),
                c: a(3),
                mult: 0,
            },
            Instr::ExtAlu {
                op: ExtOp::Mul,
                out: a(102),
                a: a(1),
                b: a(2),
                c: a(0),
                mult: 0,
            },
            Instr::Hint {
                arena: 0,
                index: 3,
                out: a(103),
                mult: 0,
            },
            Instr::Pack {
                lanes: [a(1), a(2), a(3), a(4)],
                out: a(104),
                mult: 0,
            },
            Instr::Unpack {
                input: a(5),
                outs: [a(105), a(106), a(107), a(108)],
                mults: [0; 4],
            },
            Instr::CapRead {
                handle: a(6),
                index: a(7),
                out: a(109),
                mult: 0,
            },
            Instr::CapTable(Box::new(CapTableOperands {
                tag: 0,
                nodes: vec![a(1), a(2), a(3)],
                handle: a(110),
                handle_mult: 0,
            })),
            Instr::BitDec {
                input: a(8),
                bits: (0..5).map(|i| (a(111 + i), 0)).collect(),
                halves: Some([(a(116), 0), (a(117), 0)]),
            },
            Instr::B3l(Box::new(B3lOperands {
                cv: B3lCv::Iv,
                block: B3lBlock::Lanes([a(1), a(2), a(3), a(4)]),
                block_len: 64,
                flags: 0,
                outs: [a(118), a(119)],
                mults: [0; layout::b3l::DIGEST_WORDS],
                rev: Some(B3lReversed {
                    outs: [a(120), a(121)],
                    mults: [0; layout::b3l::DIGEST_WORDS],
                }),
            })),
        ];
        let mut checked = 0usize;
        for instr in &instrs {
            let (c, n) = chip_rows_of(instr);
            assert!(n > 0, "{instr:?} takes rows");
            let groups = LfmColumnGroups::from_array(
                emit_rows(std::slice::from_ref(instr), 0, 0)
                    .into_array()
                    .map(|b| b.unpadded()),
            );
            let chip_cols = validator::mult_columns(&groups)
                .into_iter()
                .find(|(name, _, _)| *name == CHIP_NAMES[c])
                .map(|(_, _, cols)| cols)
                .unwrap_or_default();
            let mut writes = Vec::new();
            instr.writes_into(&mut writes);
            let mut slots = Vec::new();
            mult_slots(instr, 0, |addr, col, row| slots.push((addr, col, row)));
            assert_eq!(
                slots.iter().map(|s| s.0).collect::<Vec<_>>(),
                writes,
                "{instr:?}: a slot for each output, in order"
            );
            let mut cells = std::collections::HashSet::new();
            for &(addr, col, row) in &slots {
                assert_eq!(row, 0, "{instr:?}: the multiplicity on the first row");
                let want = count_column(instr, addr).expect("the encoder's column");
                assert_eq!(col, want, "{instr:?}: output {addr:?}'s column");
                assert!(
                    chip_cols.contains(&col),
                    "{instr:?}: column {col} is a multiplicity column"
                );
                assert!(
                    cells.insert((row, col)),
                    "{instr:?}: two outputs share a cell"
                );
                checked += 1;
            }
        }
        assert_eq!(checked, 22, "every output of every kind");
    }
}

/// A sealed piece's constants as it made them: `(value, address)`, in the
/// order it made them ([`check_seats`]'s list).
pub(crate) fn made_of(piece: &SealedPiece) -> Vec<([u64; 4], u64)> {
    piece
        .instrs
        .iter()
        .filter_map(|instr| match instr {
            Instr::Const { out, .. } if piece.fresh.binary_search(&out.0).is_ok() => None,
            Instr::Const { out, value, .. } => Some((
                core::array::from_fn(|i| GoldilocksField::canonical(value[i].value())),
                out.0,
            )),
            _ => None,
        })
        .collect()
}

/// The constants the parts made, as they were emitted and checked, by
/// address: the part that made each one and its value.
#[derive(Debug, Default)]
pub(crate) struct MadeConsts(HashMap<u64, (usize, [u64; 4])>);

impl MadeConsts {
    /// Part `k`'s constants as it made them; refused when another part made
    /// a constant at one of their addresses.
    pub(crate) fn add(&mut self, k: usize, made: &[([u64; 4], u64)]) -> Result<(), Refusal> {
        for &(value, addr) in made {
            if let Some((j, _)) = self.0.insert(addr, (k, value)) {
                return piece_err(format!(
                    "parts {j} and {k} both make a constant at address {addr}"
                ));
            }
        }
        Ok(())
    }

    /// ★ Each seed in this slice belongs to part `owner` and must match
    /// the constant it made at that address. Every consumer takes exactly
    /// the slices of its predecessors, so each slice is checked once.
    pub(crate) fn check_seeds(
        &self,
        owner: usize,
        seeds: &[([u64; 4], u64)],
    ) -> Result<(), Refusal> {
        for &(value, addr) in seeds {
            match self.0.get(&addr) {
                Some(&(part, made)) if part == owner && made == value => {}
                held => {
                    return piece_err(format!(
                        "seed at address {addr} did not match the constant made there by part \
                         {owner} (made there: {held:?})"
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Tests only: one cell of one piece's rows changed after they are made,
/// before they are checked, on this thread ([`consume`]).
#[cfg(test)]
pub(crate) mod row_faults {
    /// The piece by its first address, the chip, the piece's row, the column
    /// and the cell's new value.
    #[derive(Clone, Copy, Debug)]
    pub(crate) struct RowFault {
        pub(crate) first_addr: u64,
        pub(crate) chip: usize,
        pub(crate) row: usize,
        pub(crate) col: usize,
        pub(crate) value: u64,
    }

    std::thread_local! {
        static FAULT: std::cell::Cell<Option<RowFault>> = const { std::cell::Cell::new(None) };
        /// A second cell changed beside the first, for the folder's rows
        /// only ([`with_two`]).
        static SECOND: std::cell::Cell<Option<RowFault>> = const { std::cell::Cell::new(None) };
    }

    pub(crate) fn get() -> Option<RowFault> {
        FAULT.with(std::cell::Cell::get)
    }

    /// The folder's faults: the first, then the second.
    pub(crate) fn both() -> [Option<RowFault>; 2] {
        [get(), SECOND.with(std::cell::Cell::get)]
    }

    /// Runs `f` with two cells changed in the folder's rows.
    pub(crate) fn with_two<R>(first: RowFault, second: RowFault, f: impl FnOnce() -> R) -> R {
        struct Restore(Option<RowFault>);
        impl Drop for Restore {
            fn drop(&mut self) {
                SECOND.with(|c| c.set(self.0));
            }
        }
        let _restore = Restore(SECOND.with(|c| c.replace(Some(second))));
        with(first, f)
    }

    /// Runs `f` with `fault` set on this thread.
    pub(crate) fn with<R>(fault: RowFault, f: impl FnOnce() -> R) -> R {
        struct Restore(Option<RowFault>);
        impl Drop for Restore {
            fn drop(&mut self) {
                FAULT.with(|c| c.set(self.0));
            }
        }
        let _restore = Restore(FAULT.with(|c| c.replace(Some(fault))));
        f()
    }
}

/// Tests only: where a piece's check spends its time, by section, on this
/// thread ([`consume`]): the written-once check, the select pass and the
/// read checks; the recount; the backfill and the multiplicity check; the
/// constants' and declared cells' counts; the row emission; the row checks
/// (selectors, flags, tags, multiplicity ranges); the
/// multiplicity sum; the fold.
#[cfg(test)]
pub(crate) mod consume_timing {
    use std::cell::Cell;

    pub(crate) const SECTIONS: [&str; 8] = [
        "written once, select pass, reads",
        "recount",
        "backfill and multiplicities",
        "constants' and declared cells' counts",
        "rows (emit_rows)",
        "row checks",
        "multiplicity sum",
        "fold",
    ];

    std::thread_local! {
        static TOTALS: Cell<[f64; 8]> = const { Cell::new([0.0; 8]) };
    }

    pub(crate) struct Timer(std::time::Instant);

    impl Timer {
        pub(crate) fn start() -> Self {
            Self(std::time::Instant::now())
        }

        pub(crate) fn lap(&mut self, section: usize) {
            let secs = self.0.elapsed().as_secs_f64();
            TOTALS.with(|t| {
                let mut v = t.get();
                v[section] += secs;
                t.set(v);
            });
            self.0 = std::time::Instant::now();
        }
    }

    /// This thread's totals, cleared.
    pub(crate) fn take() -> [f64; 8] {
        TOTALS.with(|t| t.replace([0.0; 8]))
    }
}

#[cfg(test)]
mod fixed_closed_form_tests {
    use super::*;
    use crate::tables::types::FE;

    fn rng(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    fn point(vars: usize, seed: &mut u64) -> Vec<FEE> {
        (0..vars)
            .map(|_| {
                FEE::new([
                    FE::from(rng(seed)),
                    FE::from(rng(seed)),
                    FE::from(rng(seed)),
                ])
            })
            .collect()
    }

    fn table(source: TableSource, width: usize, vars: usize) -> TableRows {
        TableRows {
            source,
            width,
            padded: 1 << vars,
        }
    }

    /// The closed forms against the row fold, table by table and at a random point each: the
    /// range table (whole and in part), the byte table (its own height and one above, the
    /// fallback), the round tables at the boundary compression counts (none, one, a power of
    /// two, one below, one above), from row 0 and from rows inside a compression, under heights
    /// below, at and above the low table's 2^12 rows.
    #[test]
    fn the_fixed_tables_closed_forms_are_the_row_fold() {
        use super::super::blake2b_lean::round::PREP_WIDTH as B2W;
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut tables = vec![
            table(
                TableSource::Range {
                    from: 0,
                    real: 1 << 16,
                },
                1,
                16,
            ),
            table(
                TableSource::Range {
                    from: 1000,
                    real: 3000,
                },
                1,
                12,
            ),
            table(TableSource::Range { from: 7, real: 5 }, 1, 3),
            table(
                TableSource::Range {
                    from: 4096,
                    real: 4097,
                },
                1,
                13,
            ),
            table(TableSource::Bytes, 5, 16),
            table(TableSource::Bytes, 5, 17),
        ];
        for vars in [2usize, 3, 12, 13, 16] {
            let rows = 1usize << vars;
            for n in [
                0usize,
                1,
                2,
                63,
                64,
                65,
                rows / 7,
                rows / 7 + 1,
                rows / 12,
                rows,
            ] {
                for from in [0usize, 3, 7 * 5, 7 * (n / 2) + 4, rows / 2 + 1] {
                    tables.push(table(
                        TableSource::Rounds {
                            from,
                            compressions: n,
                        },
                        3,
                        vars,
                    ));
                    tables.push(table(
                        TableSource::B2lRounds {
                            from,
                            compressions: n,
                        },
                        B2W,
                        vars,
                    ));
                }
            }
        }
        let counts: Vec<usize> = tables.iter().map(|t| t.width).collect();
        let points: Vec<Vec<FEE>> = tables
            .iter()
            .map(|t| point(t.padded.trailing_zeros() as usize, &mut seed))
            .collect();
        let frame = LevelFrame::new(tables, &counts, &points, [0; NUM_CHIPS], false).unwrap();
        let closed = fixed_sums(&frame).unwrap();
        let rows = fixed_sums_by_rows(&frame).unwrap();
        assert_eq!(closed.len(), frame.tables.len());
        assert_eq!(closed.len(), rows.len());
        for ((t, a), (u, b)) in closed.iter().zip(&rows) {
            assert_eq!(t, u);
            assert_eq!(a, b, "table {t} ({:?})", frame.tables[*t].source);
        }
    }

    /// The range table past its group is refused, as the row fold refuses it.
    #[test]
    fn a_range_table_past_its_group_is_refused() {
        let mut seed = 5u64;
        let tables = vec![table(
            TableSource::Range {
                from: 1,
                real: 1 << 16,
            },
            1,
            17,
        )];
        let points = vec![point(17, &mut seed)];
        let frame = LevelFrame::new(tables, &[1], &points, [0; NUM_CHIPS], false).unwrap();
        assert!(fixed_sums(&frame).is_err());
        assert!(fixed_sums_by_rows(&frame).is_err());
    }
}
