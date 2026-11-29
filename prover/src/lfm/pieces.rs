//! A level program checked and evaluated piece by piece.
//!
//! The levels verifier needs three things from level 1's program: that the
//! admission validator accepts it, its shape (a function of its rows per
//! chip), and each instruction column of each table at the file's point.
//! None of them needs the whole program at once. Here a program arrives as
//! pieces, each a run of instructions one builder emitted over a run of
//! addresses ([`SealedPiece`]); each piece is checked ([`consume`]: the
//! validator's checks that a piece decides alone), turned into rows by the
//! compiler's own row emission at the piece's first row in each chip, and
//! its rows folded into running sums at each table's point; then
//! [`Joiner`] adds what crosses pieces (a cell read by a later piece adds to
//! its writer's multiplicity: a constant's, a declared cell's, or the
//! front's, which is finished last with every read counted) and runs the
//! checks that need the whole program's totals.
//!
//! Every check of [`super::validator::validate`] is kept, each either decided
//! inside a piece once its start is known, or inside a piece plus a small
//! join state:
//! - writes once, inside the piece's own addresses (check 1), the pieces'
//!   ranges tiling the address space;
//! - every read written (check 2): in the piece, or by an earlier piece's
//!   constant, declared cell or front cell, each known written;
//! - every operand below its instruction's first write (check 3);
//! - every multiplicity equal to a recount of its reads (check 4): the
//!   piece's own against its own recount, the builder's reads from outside
//!   against the recount's; a one-output hash row's spare slots (check 4b),
//!   no mix of hash widths (over all pieces);
//! - hints inside the arena (check 7, the arena's length from the end);
//! - rows equal to the instruction partition, one-hot selectors and real
//!   flags, the lean head's ordinal tags, the cap tables' tags from the
//!   piece's first (checks X, 5, 10, 11), on the piece's own rows;
//! - every multiplicity at most the whole program's bound (check 9): each
//!   row's, and each cell's with the reads from later pieces added;
//! - `LFM_KECCAK` tags well formed and distinct over all pieces (check 8);
//! - padding zero (check 6): no padding row is ever made, and the sums are
//!   those of the columns with zero padding.
//!
//! A refusal is an error, never a panic.

use std::collections::{HashMap, HashSet};

use math::field::traits::IsPrimeField;
use multilinear::mle::PointWeights;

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
/// whether its one-output select pass applies, whether it has lean
/// compressions, and its hash width.
pub(crate) struct LevelFrame {
    pub(crate) tables: Vec<TableRows>,
    pub(crate) weights: Vec<Option<Weights>>,
    /// Each chip's tables, by index, in row order.
    by_chip: [Vec<usize>; NUM_CHIPS],
    pub(crate) totals: [usize; NUM_CHIPS],
    pub(crate) mult_bound: u64,
    pub(crate) lean_selects: bool,
    pub(crate) lean_tables: bool,
    pub(crate) hash16: bool,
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
        hash16: bool,
        b3_lean: bool,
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
                weights.push(Some(Weights::new(point)));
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
        let lean_tables = totals[chip::B3L] > 0;
        Ok(Self {
            tables,
            weights,
            by_chip,
            totals,
            mult_bound: validator::mult_bound_of_rows(&totals, hash16),
            lean_selects: b3_lean && lean_tables,
            lean_tables,
            hash16,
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
    pub(crate) keccak_tags: Vec<(u64, u64)>,
    /// The largest arena index each arena's hints name.
    pub(crate) max_hint: HashMap<u32, u32>,
    pub(crate) has_hash: bool,
    pub(crate) has_hash16: bool,
    /// Its reads recounted (its own and its outside ones), and the
    /// multiplicities its rows hold.
    pub(crate) reads_total: u64,
    pub(crate) mults_total: u64,
}

/// ★ One piece checked, made into rows from `start` and folded into its
/// tables' sums under `frame`. `declared` are the cells of the piece a
/// later piece may read (each must be written here by an instruction that is
/// not a select); their later reads, and those of its constants, are the
/// join's to add. `later` are reads of the piece's cells by later pieces
/// that its own multiplicities count (the front's: it is finished last):
/// added to the builder's counts and to the recount alike, each later
/// piece having held its own reads to its recount.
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
    // The one-output select pass, on the piece's counts (later reads
    // included); then the written set again, from the instructions as they
    // now stand, as the whole program takes it after its pass: a select's
    // dropped output is unwritten for checks 2 and 3, the builder's counts
    // and the join's list.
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
        instr.schedule_reads_into(&mut reads);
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
    let mut has_hash = false;
    let mut has_hash16 = false;
    let mut max_hint: HashMap<u32, u32> = HashMap::new();
    for (idx, instr) in piece.instrs.iter().enumerate() {
        match instr {
            Instr::Hash { .. } => has_hash = true,
            Instr::Hash16(_) => has_hash16 = true,
            _ => {}
        }
        validator::check_instr_multiplicities(idx, instr, frame.hash16, &mut |a, found| {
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
        let (arena, indices) = match instr {
            Instr::Hint { arena, index, .. } => (*arena, [Some(*index), None]),
            Instr::HintOn {
                arena, index, alt, ..
            } => (*arena, [Some(*index), Some(*alt)]),
            _ => continue,
        };
        for index in indices.into_iter().flatten() {
            let m = max_hint.entry(arena).or_insert(index);
            *m = (*m).max(index);
        }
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
    let rows = emit_rows(
        &piece.instrs,
        start.rows[chip::KECCAK],
        start.rows[chip::B3L],
    );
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
        frame.hash16,
        RowStarts {
            b3l: start.rows[chip::B3L],
            cap_row: start.rows[chip::CAP],
            cap_tag: start.cap_tables,
        },
        frame.lean_tables,
    )?;
    validator::check_mult_ranges_under(&groups, frame.hash16, frame.mult_bound)?;
    validator::check_keccak_tags(&groups.keccak)?;
    let keccak_tags: Vec<(u64, u64)> = (0..groups.keccak.real_rows)
        .map(|row| {
            let at = |col| GoldilocksField::canonical(groups.keccak.at(row, col).value());
            (
                at(super::layout::keccak::TAG_LO),
                at(super::layout::keccak::TAG_HI),
            )
        })
        .collect();
    #[cfg(test)]
    timing.lap(5);
    // Every multiplicity the rows hold: the validator's send gates.
    let mut mults_total = 0u64;
    for (_, group, cols) in validator::mult_columns(&groups, frame.hash16) {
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
        keccak_tags,
        max_hint,
        has_hash,
        has_hash16,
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
pub(crate) fn fixed_sums(frame: &LevelFrame) -> Result<Vec<(usize, Vec<FEE>)>, Refusal> {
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
            TableSource::Rounds { from, compressions } => {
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
                        data.extend(
                            super::b3l_tables::round_prep(from + i, compressions).map(FE::from),
                        );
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
    tags: HashSet<(u64, u64)>,
    max_hint: HashMap<u32, u32>,
    has_hash: bool,
    has_hash16: bool,
    reads_total: u64,
    mults_total: u64,
    rows: [usize; NUM_CHIPS],
}

impl Joiner {
    pub(crate) fn new() -> Self {
        Self {
            sums: HashMap::new(),
            kept: Vec::new(),
            outside: HashMap::new(),
            scheduled: HashSet::new(),
            tags: HashSet::new(),
            max_hint: HashMap::new(),
            has_hash: false,
            has_hash16: false,
            reads_total: 0,
            mults_total: 0,
            rows: [0; NUM_CHIPS],
        }
    }

    /// Adds one piece's output, the piece checked from `start`.
    pub(crate) fn add(&mut self, out: PieceOut, start: &PieceStart) -> Result<(), Refusal> {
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
            keccak_tags,
            max_hint,
            has_hash,
            has_hash16,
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
        for tag in keccak_tags {
            if !self.tags.insert(tag) {
                return Err(LfmViolation::DuplicateKeccakTag { tag }.into());
            }
        }
        for (arena, index) in max_hint {
            let m = self.max_hint.entry(arena).or_insert(index);
            *m = (*m).max(index);
        }
        self.has_hash |= has_hash;
        self.has_hash16 |= has_hash16;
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

    /// ★ The front (the piece of the program's first addresses) finished
    /// with every later read of its cells counted, then every later read of
    /// another piece's constant or declared cell added to its multiplicity
    /// and folded at its row, then the checks over all pieces: the ranges
    /// tile the address space `0..num_addrs`, every read below a piece
    /// written, hints inside the arena `arena_lens`, one hash width, no cap
    /// rows without lean compressions, each chip's rows the frame's totals,
    /// and as many reads recounted as multiplicities held. Returns each
    /// table's column sums, in table order (empty for a table with none).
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
        // Check 4b over all pieces: one hash width. Defensive: a checked
        // piece holding a row of the other width than the frame's is refused
        // in the piece already (check 4's width rule against the frame's
        // width), so neither line below fires on pieces `consume` checked;
        // they keep the join's own answer if a piece's output came from
        // elsewhere.
        if self.has_hash && self.has_hash16 {
            return Err(LfmViolation::MixedHashWidths { instr: 0 }.into());
        }
        if self.has_hash16 != frame.hash16 {
            return piece_err("the pieces' hash width is not the frame's");
        }
        // Check 11: cap rows only beside lean compressions.
        if (self.rows[chip::CAP] > 0 || self.rows[chip::CAP_READ] > 0) && self.rows[chip::B3L] == 0
        {
            return Err(LfmViolation::CapWithoutLeanTables.into());
        }
        if self.rows != frame.totals {
            return piece_err(format!(
                "the pieces' rows {:?} are not the shape's {:?}",
                self.rows, frame.totals
            ));
        }
        // The integer balance: every read the instructions make (each
        // piece's recount) is a multiplicity some row holds or a later read
        // added at its count. With check 4 on every written cell and the
        // builder's outside reads held to the recount, it can fail only when
        // an instruction reads a cell whose multiplicity nothing holds: a
        // select's dropped output read without being counted (refused first
        // by the written set, which is taken after the select pass), or a
        // join that loses a cross-piece read. A net, not a rule to drop.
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

/// One part of a closed level program counted by emitting it alone after
/// the front ([`super::whir_block::WhirBlockPlan::count_closed_block_parts`]):
/// the addresses it allocates and its rows by chip (before the select pass;
/// every constant it uses that the front does not counted as its own), those
/// constants' words in first-use order, its selects of which exactly one
/// output its own cells never read, its cap tables, its arena words, its bus
/// fractions, whether it has width-16 hash rows, and its reads of each front
/// cell. The front's count holds its own reads of its cells and its selects'
/// outputs instead.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct PartCount {
    pub(crate) allocs: u64,
    pub(crate) rows: [usize; NUM_CHIPS],
    pub(crate) consts: Vec<[u64; 4]>,
    pub(crate) one_output_selects: usize,
    pub(crate) cap_tables: u64,
    pub(crate) arena_words: u32,
    pub(crate) outputs: usize,
    pub(crate) hash16: bool,
    pub(crate) front_reads: Vec<u64>,
    pub(crate) selects: Vec<(u64, u64)>,
}

/// A part's count made as it is emitted ([`super::builder::LfmBuilder::count_from_here`]):
/// every chunk of instructions is counted when it is sealed and dropped, so
/// the builder never holds more than a chunk of instructions; the counter
/// keeps the part's counts and, for each select, its two outputs' reads so
/// far (two map entries and a list entry). The same [`PartCount`] as the
/// count of the part held whole: its rows by chip, its constants in
/// first-use order, its cap tables and hash width, and its selects, each
/// output's reads gathered from its own chunk's counts and the later
/// chunks' reads from outside; its reads of the front's cells from every
/// chunk's reads from outside.
#[derive(Debug)]
pub(crate) struct ChunkCounter {
    every: usize,
    front_end: u64,
    first_addr: u64,
    end_addr: u64,
    count: PartCount,
    /// Each select's two outputs' reads so far, by output.
    select_reads: HashMap<u64, u64>,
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
            select_reads: HashMap::new(),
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
        self.largest = self.largest.max(piece.instrs.len());
        for instr in &piece.instrs {
            let (c, n) = chip_rows_of(instr);
            self.count.rows[c] += n;
            match instr {
                Instr::Const { value, .. } => self.count.consts.push(core::array::from_fn(|i| {
                    GoldilocksField::canonical(value[i].value())
                })),
                Instr::Select { out_l, out_r, .. } => {
                    for out in [out_l.0, out_r.0] {
                        let reads = out
                            .checked_sub(first)
                            .and_then(|k| piece.reads.get(k as usize))
                            .copied()
                            .unwrap_or(0);
                        self.select_reads.insert(out, reads);
                    }
                    self.selects.push((out_l.0, out_r.0));
                }
                Instr::CapTable(_) => self.count.cap_tables += 1,
                Instr::Hash16(_) => self.count.hash16 = true,
                _ => {}
            }
        }
        for &(a, n) in &piece.outside {
            if a < self.front_end {
                self.count.front_reads[a as usize] += n;
            } else if let Some(reads) = self.select_reads.get_mut(&a) {
                *reads += n;
            }
        }
        self.end_addr = self.end_addr.max(piece.end_addr);
    }

    /// The part's count, its arena words and its bus fractions given; and
    /// the most instructions one chunk held.
    pub(crate) fn finish(self, arena_words: u32, outputs: usize) -> (PartCount, usize) {
        let unread = |a: u64| self.select_reads.get(&a).is_none_or(|&n| n == 0);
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
    pub(crate) hash16: bool,
    pub(crate) lean_selects: bool,
}

/// ★ The pieces' starts from their counts, under a builder whose lean select
/// pass is on when `b3_lean`: each constant is the first part's to use it
/// (the front's when the front does), so a later part that uses it
/// allocates no address and no row for it; a select becomes a one-output
/// select when exactly one of its outputs is never read in the whole
/// program (a group's or the tail's are read only inside it, the front's by
/// every part). A prediction only: each piece is held to it as it is folded.
pub(crate) fn plan_pieces(counts: &ClosedCounts, b3_lean: bool) -> Result<PiecesPlan, String> {
    let parts: Vec<&PartCount> = std::iter::once(&counts.front)
        .chain(&counts.groups)
        .chain(std::iter::once(&counts.tail))
        .collect();
    let lean_tables = parts.iter().any(|p| p.rows[chip::B3L] > 0);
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
        hash16: parts.iter().any(|p| p.hash16),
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
    }

    pub(crate) fn get() -> Option<RowFault> {
        FAULT.with(std::cell::Cell::get)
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
/// (selectors, flags, tags, multiplicity ranges, keccak tags); the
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
