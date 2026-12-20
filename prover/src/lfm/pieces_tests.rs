//! Level 1 in pieces against the whole program ([`super::pieces`]).
//!
//! The default fixture's level-1 program is emitted part by part (the
//! front, each group, the tail), cut into pieces at the parts, each piece's
//! reads recounted from its instructions as one builder counts them; then
//! - every digested table's columns folded from the pieces equal the whole
//!   program's columns evaluated at the same points, at seeded random points
//!   and with the chip cut lowered so pieces straddle tables;
//! - every mutant the whole program's admission refuses, the pieces refuse
//!   by the same check (by its kind: writes, reads, counts, rows, bounds,
//!   arena), and the pieces' own rules refuse a wrong start, a misplaced
//!   piece and an undeclared later read; a cross-piece count added at
//!   another row is refused by the comparison alone.

use std::collections::BTreeMap;

use crate::tables::types::{FE, FEE, GoldilocksField};

use super::builder::LfmProgramSource;
use super::compiler::{LfmProgram, NUM_CHIPS, chip, chip_rows_of, compile};
use super::instr::{Addr, Instr};
use super::levels::{DEFAULT_BLOCK_LAST, LevelStop, build_level_bound, level_cuts, level_rounds};
use super::pieces::{
    Joiner, LevelFrame, PieceStart, Refusal, SealedPiece, consume, row_faults::RowFault,
};
use super::validator::{LfmViolation, validate};
use super::whir_block::{ClosedPart, WhirBlockPlan};
use super::wlfm::{ChipCuts, ProgramRows, table_rows, wlfm_chunk_log};

/// The closed program emitted part by part: the whole program's source
/// (finished: its select pass made), each part's instructions as emitted
/// (before it), and each part's declared cells.
struct Parts {
    source: LfmProgramSource,
    raw: Vec<Vec<Instr>>,
    /// Each part's end address, as the builder handed addresses out: a part
    /// may hold addresses no instruction writes (the witness-multiplicity
    /// sink at 0, a one-output select's unused second address), so its span
    /// is not its write count.
    ends: Vec<u64>,
    declared: Vec<Vec<u64>>,
    b3_lean: bool,
}

fn parts_of(plan: &WhirBlockPlan) -> Parts {
    let mut b = plan.closed_block_builder();
    let b3_lean = b.b3_lean();
    let mut raw = Vec::new();
    let mut ends = Vec::new();
    let mut declared = Vec::new();
    let mut at = 0usize;
    plan.emit_closed_block_parts(&mut b, |b, part| {
        raw.push(b.instrs()[at..].to_vec());
        ends.push(b.next_addr());
        at = b.instrs().len();
        declared.push(match part {
            ClosedPart::Group { outputs, .. } => outputs
                .iter()
                .flat_map(|(p, q)| [p.addr().0, q.addr().0])
                .collect(),
            ClosedPart::Front | ClosedPart::Tail => Vec::new(),
        });
        Ok(())
    })
    .expect("the parts emit");
    Parts {
        source: b.finish(),
        raw,
        ends,
        declared,
        b3_lean,
    }
}

/// Pieces of the parts' instructions: each one's addresses (in order, up to
/// its end as the builder handed them out), and its reads recounted as the
/// builder counts them, its own by address and those below it by cell.
fn split(raw: &[Vec<Instr>], ends: &[u64]) -> Vec<SealedPiece> {
    assert_eq!(raw.len(), ends.len(), "one end address a part");
    let mut first = 0u64;
    let mut out = Vec::new();
    let mut buf = Vec::new();
    for (instrs, &end) in raw.iter().zip(ends) {
        let mut reads = vec![0u64; (end - first) as usize];
        let mut outside: BTreeMap<u64, u64> = BTreeMap::new();
        for i in instrs {
            buf.clear();
            i.reads_into(&mut buf);
            for &Addr(r) in &buf {
                if r >= first {
                    reads[(r - first) as usize] += 1;
                } else {
                    *outside.entry(r).or_insert(0) += 1;
                }
            }
        }
        out.push(SealedPiece {
            first_addr: first,
            end_addr: end,
            instrs: instrs.clone(),
            reads,
            outside: outside.into_iter().collect(),
            fresh: Vec::new(),
        });
        first = end;
    }
    out
}

/// Each piece's start in the whole program (its select pass made).
fn starts_of(program: &LfmProgram, raw: &[Vec<Instr>]) -> Vec<PieceStart> {
    let mut start = PieceStart::default();
    let mut at = 0usize;
    let mut out = Vec::new();
    for part in raw {
        out.push(start);
        for i in &program.instrs[at..at + part.len()] {
            let (c, n) = chip_rows_of(i);
            start.rows[c] += n;
            if matches!(i, Instr::CapTable(_)) {
                start.cap_tables += 1;
            }
        }
        at += part.len();
    }
    out
}

/// Seeded points, one a table with instruction columns, of its height.
fn points_for(num_vars: &[u8], counts: &[usize], seed: u64) -> Vec<Vec<FEE>> {
    let mut state = seed | 1;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        FE::from(state >> 1)
    };
    num_vars
        .iter()
        .zip(counts)
        .filter(|(_, c)| **c > 0)
        .map(|(&n, _)| {
            (0..n)
                .map(|_| crate::tables::types::fee3([next(), next(), next()]))
                .collect()
        })
        .collect()
}

/// The whole program, its pieces and what checking them needs.
struct Fixture {
    parts: Parts,
    program: LfmProgram,
    pieces: Vec<SealedPiece>,
    starts: Vec<PieceStart>,
    rows: ProgramRows,
    counts: Vec<usize>,
    num_vars: Vec<u8>,
    evaluated: Vec<Vec<multilinear::mle::Mle<GoldilocksField>>>,
}

fn fixture() -> Fixture {
    fixture_of(&super::whir_block::words_tests::level_1_fixture_plan_ungoverned())
}

/// The fixture's plan with today's interned literals: its groups intern constants a later part
/// reads (a seed), which the uniform literal form's release list leaves to the front.
fn interned_fixture_plan() -> super::whir_block::WhirBlockPlan {
    let mut plan = super::whir_block::words_tests::level_1_fixture_plan_ungoverned();
    plan.interned_literals_for_test = true;
    plan
}

fn fixture_of(plan: &super::whir_block::WhirBlockPlan) -> Fixture {
    let parts = parts_of(plan);
    let source = LfmProgramSource {
        instrs: parts.source.instrs.clone(),
        num_addrs: parts.source.num_addrs,
        read_counts: parts.source.read_counts.clone(),
        arena_schema: parts.source.arena_schema.clone(),
        public_len: parts.source.public_len,
    };
    // Level 1's lean tail, as the plan's programs take it.
    let program = compile(source).with_lean_tail(super::levels::level_lean_tail(1));
    validate(&program).expect("the whole program is admissible");
    let closed = plan.closed_block_program().expect("the closed program");
    assert_eq!(
        program.lean_tail, closed.lean_tail,
        "the closed program's lean tail"
    );
    assert_eq!(
        super::whir_chain_tests::program_digest(&program),
        super::whir_chain_tests::program_digest(&closed),
        "the parts are the closed program's stream"
    );
    drop(closed);
    let pieces = split(&parts.raw, &parts.ends);
    // The recount is the builder's: each cell's reads, its piece's and the
    // later pieces', are the builder's count.
    let mut total = vec![0u64; program.num_addrs as usize];
    for p in &pieces {
        for (k, &n) in p.reads.iter().enumerate() {
            total[p.first_addr as usize + k] += n;
        }
        for &(a, n) in &p.outside {
            total[a as usize] += n;
        }
    }
    assert_eq!(
        total, parts.source.read_counts,
        "the recount is the builder's"
    );
    let starts = starts_of(&program, &parts.raw);
    let rows = ProgramRows::of(&program);
    let copy = compile(LfmProgramSource {
        instrs: parts.source.instrs.clone(),
        num_addrs: parts.source.num_addrs,
        read_counts: parts.source.read_counts.clone(),
        arena_schema: parts.source.arena_schema.clone(),
        public_len: parts.source.public_len,
    })
    .with_lean_tail(super::levels::level_lean_tail(1));
    let level = build_level_bound(
        copy,
        level_rounds(plan),
        true,
        (LevelStop::DEFAULT, 1),
        DEFAULT_BLOCK_LAST,
        Some(*plan.id()),
    )
    .expect("level 1 builds");
    let a = level.build.artifacts;
    Fixture {
        parts,
        program,
        pieces,
        starts,
        rows,
        counts: a.counts,
        num_vars: a.table_num_vars,
        evaluated: a.evaluated,
    }
}

impl Fixture {
    fn frame(&self, points: &[Vec<FEE>]) -> LevelFrame {
        let (tables, _, _) = table_rows(&self.rows, wlfm_chunk_log(), &level_cuts(1));
        LevelFrame::new(
            tables,
            &self.counts,
            points,
            self.rows.real,
            self.parts.b3_lean,
        )
        .expect("the frame")
    }

    /// The pieces checked and joined: each table's column sums.
    fn run(
        &self,
        pieces: &[SealedPiece],
        starts: &[PieceStart],
        declared: &[Vec<u64>],
        frame: &LevelFrame,
    ) -> Result<Vec<Vec<FEE>>, Refusal> {
        self.run_tampered(pieces, starts, declared, frame, &|_, _| {})
    }

    /// [`Self::run`] with each piece's output passed through `tamper`
    /// before the join takes it (a join that misreads a piece).
    fn run_tampered(
        &self,
        pieces: &[SealedPiece],
        starts: &[PieceStart],
        declared: &[Vec<u64>],
        frame: &LevelFrame,
        tamper: &dyn Fn(usize, &mut super::pieces::PieceOut),
    ) -> Result<Vec<Vec<FEE>>, Refusal> {
        let mut join = Joiner::new();
        for k in 1..pieces.len() {
            let mut out = if STREAMED.with(std::cell::Cell::get) {
                super::pieces::consume_streamed(
                    pieces[k].clone(),
                    &starts[k],
                    frame,
                    &declared[k],
                    &[],
                )?
            } else {
                consume(pieces[k].clone(), &starts[k], frame, &declared[k], &[])?
            };
            tamper(k, &mut out);
            join.add(out, &starts[k])?;
        }
        join.finish(
            pieces[0].clone(),
            &starts[0],
            frame,
            self.program.num_addrs,
            &self.program.arena_schema.lens,
        )
    }

    /// The whole program's columns at `points`, one a table with columns.
    fn whole(&self, points: &[Vec<FEE>]) -> Vec<Vec<FEE>> {
        let mut points = points.iter();
        self.counts
            .iter()
            .enumerate()
            .map(|(t, &c)| {
                if c == 0 {
                    return Vec::new();
                }
                let point = points.next().expect("a point");
                multilinear::mle::Mle::evaluate_all_on_host(&self.evaluated[t], point)
                    .expect("the whole columns")
            })
            .collect()
    }
}

/// ★ Test 1: every digested table's columns, folded from the pieces and
/// joined, are the whole program's at three seeded random points a table,
/// and again with the chip cut lowered to 2^12 rows (each large chip cut
/// into many tables, pieces straddling them). The pieces' rows by chip are
/// the whole program's.
#[test]
fn level_1_in_pieces_is_the_whole_program_at_every_point() {
    let f = fixture();
    assert!(f.pieces.len() >= 3, "a front, groups and a tail");
    for seed in [1u64, 2, 3] {
        let points = points_for(&f.num_vars, &f.counts, seed);
        let frame = f.frame(&points);
        let got = f
            .run(&f.pieces, &f.starts, &f.parts.declared, &frame)
            .expect("the honest pieces are admitted");
        let want = f.whole(&points);
        for (t, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(g, w, "seed {seed}: table {t}'s columns");
        }
    }
    // The chip cut lowered: the whole program rebuilt under it.
    let _cut = super::wlfm::test_format::set_chunk_log(12);
    let low = fixture();
    assert!(
        low.counts.len() > f.counts.len(),
        "the lowered cut makes more tables ({} against {})",
        low.counts.len(),
        f.counts.len()
    );
    let points = points_for(&low.num_vars, &low.counts, 7);
    let frame = low.frame(&points);
    let got = low
        .run(&low.pieces, &low.starts, &low.parts.declared, &frame)
        .expect("the honest pieces are admitted under the lowered cut");
    assert_eq!(got, low.whole(&points), "every table under the lowered cut");
}

std::thread_local! {
    /// On this thread, the fixture's pieces are checked by the streamed
    /// folder ([`super::pieces::consume_streamed`]) instead of [`consume`].
    static STREAMED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` with the fixture's pieces checked by the streamed folder.
fn streamed<R>(f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            STREAMED.with(|c| c.set(self.0));
        }
    }
    let _restore = Restore(STREAMED.with(|c| c.replace(true)));
    f()
}

/// A piece's output with its maps in a fixed order, for comparing two
/// checks of one piece.
fn normal(out: &super::pieces::PieceOut) -> String {
    let mut consts: Vec<_> = out.consts.iter().collect();
    consts.sort();
    let mut declared: Vec<_> = out
        .declared
        .iter()
        .map(|(a, (at, n))| (*a, at.chip, at.row, at.col, *n))
        .collect();
    declared.sort();
    let mut hints: Vec<_> = out.max_hint.iter().collect();
    hints.sort();
    format!(
        "{}..{} rows {:?} caps {} sums {:?} outside {:?} scheduled {:?} consts {consts:?} \
         declared {declared:?} unwritten {:?} hints {hints:?} reads {} mults {}",
        out.first_addr,
        out.end_addr,
        out.rows,
        out.cap_tables,
        out.sums,
        out.outside,
        out.outside_scheduled,
        out.unwritten,
        out.reads_total,
        out.mults_total
    )
}

/// ★ F's oracle on honest pieces: each piece of the fixture's level 1 (and
/// of the several-groups block) checked by the streamed folder, a chunk of
/// 2^16 and of 7 instructions at a time, leaves exactly [`consume`]'s
/// output, field by field, at seeded points; and the join of the streamed
/// pieces is the whole program's columns.
#[test]
fn the_streamed_folder_is_consume_piece_by_piece() {
    use super::pieces::{FOLD_CHUNK, PartFolder};
    let f = fixture();
    for seed in [31u64, 32] {
        let points = points_for(&f.num_vars, &f.counts, seed);
        let frame = f.frame(&points);
        for k in 1..f.pieces.len() {
            let want = consume(
                f.pieces[k].clone(),
                &f.starts[k],
                &frame,
                &f.parts.declared[k],
                &[],
            )
            .expect("consume admits the honest piece");
            for every in [FOLD_CHUNK, 7] {
                let piece = f.pieces[k].clone();
                let mut folder =
                    PartFolder::new(&frame, f.starts[k], piece.first_addr, piece.end_addr, every);
                for chunk in piece.instrs.chunks(every) {
                    folder.absorb(chunk);
                }
                let got = folder
                    .finish(&piece.reads, &piece.outside, &f.parts.declared[k], &[])
                    .expect("the folder admits the honest piece");
                assert_eq!(
                    normal(&got),
                    normal(&want),
                    "seed {seed}, piece {k}, chunks of {every}"
                );
            }
        }
        // The front with the later pieces' reads of its cells (the join's
        // `later`): the folder's output is consume's.
        let front_end = f.pieces[0].end_addr;
        let mut later: BTreeMap<u64, u64> = BTreeMap::new();
        for p in &f.pieces[1..] {
            for &(a, n) in &p.outside {
                if a < front_end {
                    *later.entry(a).or_insert(0) += n;
                }
            }
        }
        let later: Vec<(u64, u64)> = later.into_iter().collect();
        assert!(!later.is_empty(), "the later pieces read the front");
        let want = consume(f.pieces[0].clone(), &f.starts[0], &frame, &[], &later)
            .expect("consume admits the front");
        let got =
            super::pieces::consume_streamed(f.pieces[0].clone(), &f.starts[0], &frame, &[], &later)
                .expect("the folder admits the front");
        assert_eq!(
            normal(&got),
            normal(&want),
            "seed {seed}: the front with later reads"
        );
        let joined = streamed(|| f.run(&f.pieces, &f.starts, &f.parts.declared, &frame))
            .expect("the streamed pieces are admitted");
        assert_eq!(
            joined,
            f.whole(&points),
            "seed {seed}: the whole program's columns"
        );
    }
}

/// ★ F's oracle on real blocks (a box test: `VK_ORACLE_ELF` names the
/// guest, `VK_ORACLE_FILES` the published proofs, colon-separated): for
/// each file's level 1, every group emitted alone and checked by
/// [`consume`] and the same group folded as it is emitted (the verifier's
/// path, `emit_part_alone` with a [`super::pieces::PartFolder`]) leave the
/// same output, field by field, at seeded points; and the group's piece
/// through the streamed folder in chunks of 7 instructions too.
#[test]
#[ignore = "box: real blocks"]
fn the_folded_groups_are_consumes_on_real_blocks() {
    use super::pieces::{FOLD_CHUNK, PartFolder, const_seats, plan_pieces};
    use super::whir_block::{PartAlone, PartsOf};
    let elf =
        std::fs::read(std::env::var("VK_ORACLE_ELF").expect("VK_ORACLE_ELF")).expect("the ELF");
    let files = std::env::var("VK_ORACLE_FILES").expect("VK_ORACLE_FILES");
    let mut groups_checked = 0usize;
    for path in files.split(':').filter(|p| !p.is_empty()) {
        let bytes = std::fs::read(path).expect("a proof file");
        let (_, file) =
            super::levels_file::BlockLevelsFile::from_published(&bytes, None).expect("the file");
        let plan = super::levels::verifier_level_plan(
            &elf,
            &crate::block_whir::BlockFormat::DEFAULT,
            file.statement.view(),
            super::merkle_cap::CapMux::Packed,
        )
        .expect("the plan");
        let of = PartsOf::Closed;
        let counts = plan.count_parts(of, 8).expect("the count pass");
        let b3_lean = plan.closed_block_builder().b3_lean();
        let pieces = plan_pieces(&counts, b3_lean).expect("the pieces plan");
        let seats = const_seats(&counts, &pieces).expect("the seats");
        let widths = super::compiler::emit_rows(&[], 0, 0)
            .into_array()
            .map(|b| b.width);
        let rows = ProgramRows {
            greedy_lean_tail: false,
            lean_tail: super::levels::level_lean_tail(1),
            real: pieces.totals,
            width: widths,
        };
        let build = super::levels::build_level_shape(
            &rows,
            level_rounds(&plan),
            (LevelStop::DEFAULT, 1),
            DEFAULT_BLOCK_LAST,
            Some(*plan.id()),
        )
        .expect("the shape");
        let a = &build.artifacts;
        let points = points_for(&a.table_num_vars, &a.counts, 41);
        let frame = std::sync::Arc::new(
            LevelFrame::new(
                table_rows(&rows, wlfm_chunk_log(), &level_cuts(1)).0,
                &a.counts,
                &points,
                pieces.totals,
                b3_lean,
            )
            .expect("the frame"),
        );
        let taken: Vec<([u64; 4], u64)> = seats.iter().flatten().copied().collect();
        let mut ends = vec![0usize];
        for s in &seats {
            ends.push(ends.last().copied().unwrap_or(0) + s.len());
        }
        let (front, mut at) = plan.emit_front_alone(of).expect("the front");
        let groups = plan.parts_of(of).expect("the parts").0.to_vec();
        for (i, &g) in groups.iter().enumerate() {
            let k = i + 1;
            let first = pieces.first_addrs[k];
            let end = pieces
                .first_addrs
                .get(k + 1)
                .copied()
                .unwrap_or(pieces.num_addrs);
            let whole = plan
                .emit_part_alone(
                    of,
                    PartAlone::Group(g),
                    &front,
                    first,
                    pieces.starts[k].cap_tables,
                    &taken[..ends[k]],
                    at,
                    None,
                )
                .expect("the group whole");
            let declared: Vec<u64> = whole
                .outputs
                .iter()
                .flat_map(|(p, q)| [p.addr().0, q.addr().0])
                .collect();
            let want = consume(
                whole.piece.clone(),
                &pieces.starts[k],
                &frame,
                &declared,
                &[],
            )
            .expect("consume admits the group");
            let streamed = super::pieces::consume_streamed(
                whole.piece.clone(),
                &pieces.starts[k],
                &frame,
                &declared,
                &[],
            )
            .expect("the folder admits the group's piece");
            assert_eq!(
                normal(&streamed),
                normal(&want),
                "{path}: group {g}, streamed"
            );
            let mut small = PartFolder::new(&*frame, pieces.starts[k], first, end, 7);
            for chunk in whole.piece.instrs.chunks(7) {
                small.absorb(chunk);
            }
            let small = small
                .finish(&whole.piece.reads, &whole.piece.outside, &declared, &[])
                .expect("chunks of 7");
            assert_eq!(
                normal(&small),
                normal(&want),
                "{path}: group {g}, chunks of 7"
            );
            drop(whole);
            let folded = plan
                .emit_part_alone(
                    of,
                    PartAlone::Group(g),
                    &front,
                    first,
                    pieces.starts[k].cap_tables,
                    &taken[..ends[k]],
                    at,
                    Some(Box::new(PartFolder::new(
                        std::sync::Arc::clone(&frame),
                        pieces.starts[k],
                        first,
                        end,
                        FOLD_CHUNK,
                    ))),
                )
                .expect("the group folded");
            assert!(
                folded.piece.instrs.is_empty(),
                "a folded part holds no instruction"
            );
            let got = folded
                .folder
                .expect("the folder")
                .finish(&folded.piece.reads, &folded.piece.outside, &declared, &[])
                .expect("the folder admits the group");
            assert_eq!(normal(&got), normal(&want), "{path}: group {g}, folded");
            at += counts.groups[i].arena_words;
            groups_checked += 1;
        }
        println!("FOLD ORACLE {path}: {} groups equal", groups.len());
    }
    println!("FOLD ORACLE: {groups_checked} groups equal in all");
    assert!(groups_checked > 0, "some group was checked");
}

/// ★ The folder's own matrix checks, each by a mutant on a real piece of the
/// fixture or a hand-built one:
/// - S1, check 9 on the emitted rows: a multiplicity cell non-zero as
///   emitted is refused by the range check at bound zero, both on a written
///   output's cell (one unit, in bound, which consume's check 9 alone admits:
///   the counts are folded at the slots, not read off the rows) and on an
///   unused bit's cell;
/// - N1, the cap tables counted from the matrix: a cap table whose second
///   row opens another table (index 0, the next tag) is refused, the rows
///   no longer one table per instruction;
/// - N2, an instruction that writes and takes no row (an empty cap table)
///   is refused.
#[test]
fn the_folders_matrix_checks_refuse_their_mutants() {
    use super::pieces::{FOLD_CHUNK, PartFolder, consume_streamed};
    let f = fixture();
    let points = points_for(&f.num_vars, &f.counts, 51);
    let frame = f.frame(&points);
    let k = 1usize;
    let piece = &f.pieces[k];
    let fold = |piece: &SealedPiece, fault: Option<RowFault>| {
        let run = || {
            consume_streamed(
                piece.clone(),
                &f.starts[k],
                &frame,
                &f.parts.declared[k],
                &[],
            )
        };
        match fault {
            Some(fault) => super::pieces::row_faults::with(fault, run),
            None => run(),
        }
    };
    fold(piece, None).expect("the honest piece");
    // S1: a written output's multiplicity cell, one unit.
    let xalu = RowFault {
        first_addr: piece.first_addr,
        chip: chip::XALU,
        row: 0,
        col: super::layout::xalu::MULT,
        value: 1,
    };
    let by_consume = super::pieces::row_faults::with(xalu, || {
        consume(
            piece.clone(),
            &f.starts[k],
            &frame,
            &f.parts.declared[k],
            &[],
        )
    });
    println!(
        "S1 XALU multiplicity one unit: consume {}",
        by_consume
            .as_ref()
            .err()
            .map_or("ADMITTED".to_string(), Refusal::text)
    );
    let refused = fold(piece, Some(xalu)).expect_err("a non-zero multiplicity cell on emit");
    println!("S1 XALU multiplicity one unit: folder {}", refused.text());
    assert!(
        matches!(
            refused,
            Refusal::Admission(LfmViolation::MultOutOfRange { bound: 0, .. })
        ),
        "{}",
        refused.text()
    );
    // S1: an unused bit's multiplicity cell.
    let (row, bits) = piece
        .instrs
        .iter()
        .filter(|i| matches!(i, Instr::BitDec { .. }))
        .enumerate()
        .find_map(|(row, i)| match i {
            Instr::BitDec { bits, .. } if bits.len() < super::layout::bitdec::NUM_BITS => {
                Some((row, bits.len()))
            }
            _ => None,
        })
        .expect("a bit decomposition with an unused bit");
    let unused = RowFault {
        first_addr: piece.first_addr,
        chip: chip::BITDEC,
        row,
        col: super::layout::bitdec::bit_mult(bits),
        value: 1,
    };
    let refused = fold(piece, Some(unused)).expect_err("an unused bit's multiplicity on emit");
    println!("S1 unused bit multiplicity: folder {}", refused.text());
    assert!(
        matches!(
            refused,
            Refusal::Admission(LfmViolation::MultOutOfRange { bound: 0, .. })
        ),
        "{}",
        refused.text()
    );

    // A hand-built part with two cap tables, checked alone.
    let mut b = lean_builder();
    let (fr, w, bit, front_end) = hand_front(&mut b);
    drop(b.seal());
    hand_part(&mut b, (fr, w, bit));
    // A lean compression: cap rows stand beside lean tables only.
    one_compression(&mut b);
    let part = b.seal();
    // The part's rows after its select pass, as the frame counts them.
    let mut passed = part.instrs.clone();
    super::builder::one_output_selects(&mut passed, |a| {
        a.0.checked_sub(part.first_addr)
            .and_then(|j| part.reads.get(j as usize))
            .is_none_or(|&n| n == 0)
    });
    let mut rows = [0usize; NUM_CHIPS];
    for i in &passed {
        let (c, n) = chip_rows_of(i);
        rows[c] += n;
    }
    let hand_rows = ProgramRows {
        greedy_lean_tail: false,
        lean_tail: None,
        real: rows,
        width: super::compiler::emit_rows(&[], 0, 0)
            .into_array()
            .map(|b| b.width),
    };
    let (tables, _, _) = table_rows(&hand_rows, wlfm_chunk_log(), &ChipCuts::NONE);
    let counts: Vec<usize> = tables.iter().map(|t| t.width).collect();
    let num_vars: Vec<u8> = tables
        .iter()
        .map(|t| t.padded.trailing_zeros() as u8)
        .collect();
    let hand_points = points_for(&num_vars, &counts, 52);
    let hand_frame =
        LevelFrame::new(tables, &counts, &hand_points, rows, true).expect("the hand frame");
    let start = PieceStart::default();
    let hand = |part: &SealedPiece, fault: Option<RowFault>, every: usize| {
        let run = || {
            let mut folder =
                PartFolder::new(&hand_frame, start, part.first_addr, part.end_addr, every);
            for chunk in part.instrs.chunks(every) {
                folder.absorb(chunk);
            }
            folder.finish(&part.reads, &part.outside, &[], &[])
        };
        match fault {
            Some(fault) => super::pieces::row_faults::with(fault, run),
            None => run(),
        }
    };
    assert!(front_end <= part.first_addr);
    hand(&part, None, FOLD_CHUNK).expect("the honest hand-built part");
    hand(&part, None, 3).expect("the honest hand-built part, chunks of 3");
    // N1: the first cap table, the last instruction of its chunk, has its
    // second row opening a table of its own (index 0, the next tag): check
    // 11 holds inside the chunk, and a tag counted from the instructions
    // would hand the next chunk the tag this row took. Counted from the
    // matrix, the chunk opens two tables for one instruction.
    let first_table = part
        .instrs
        .iter()
        .position(|i| matches!(i, Instr::CapTable(_)))
        .expect("a cap table");
    let reopened = |col: usize, value: u64| RowFault {
        first_addr: part.first_addr,
        chip: chip::CAP,
        row: 1,
        col,
        value,
    };
    let refused = super::pieces::row_faults::with_two(
        reopened(super::layout::cap::INDEX, 0),
        reopened(super::layout::cap::TAG, 1),
        || hand(&part, None, first_table + 1),
    )
    .expect_err("a cap table's second row opening a table");
    println!("N1 a second index-0 row: folder {}", refused.text());
    assert!(
        refused
            .text()
            .contains("cap rows open 2 tables for 1 table instructions"),
        "{}",
        refused.text()
    );
    // N2: an empty cap table writes its handle and takes no row.
    let mut empty = part.clone();
    let at = empty
        .instrs
        .iter()
        .position(|i| matches!(i, Instr::CapTable(_)))
        .expect("a cap table");
    if let Instr::CapTable(t) = &mut empty.instrs[at] {
        t.nodes.clear();
    }
    let refused = hand(&empty, None, FOLD_CHUNK).expect_err("an empty cap table");
    println!("N2 an empty cap table: folder {}", refused.text());
    assert!(
        refused.text().contains("writes and takes no row"),
        "{}",
        refused.text()
    );
}

/// The kind of check a refusal is: the validator's, by what it holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Write,
    Read,
    Count,
    Rows,
    Bound,
    Arena,
    /// A rule of the pieces alone (a start, a tiling, an undeclared read).
    Join,
}

fn kind_of_violation(v: &LfmViolation) -> Kind {
    use LfmViolation as V;
    match v {
        V::DoubleWrite { .. } | V::SinkWritten | V::DoubleSendSlot { .. } => Kind::Write,
        V::ReadOfUnwritten { .. } | V::AddressOutOfRange { .. } | V::CyclicRead { .. } => {
            Kind::Read
        }
        V::MultMismatch { .. } => Kind::Count,
        V::NonOneHotSelector { .. }
        | V::DirtyPadding { .. }
        | V::GroupShapeMismatch { .. }
        | V::MalformedB3lRow { .. }
        | V::MalformedCapRow { .. }
        | V::CapWithoutLeanTables
        | V::B2lOffSuiteLength { .. }
        | V::FreeQuotientRead { .. } => Kind::Rows,
        V::MultOutOfRange { .. } => Kind::Bound,
        V::ArenaOutOfBounds { .. } => Kind::Arena,
    }
}

fn kind_of(r: &Refusal) -> Kind {
    match r {
        Refusal::Admission(v) => kind_of_violation(v),
        Refusal::Piece(why) if why.contains("a write of address") => Kind::Write,
        Refusal::Piece(why) if why.contains("a read of address") => Kind::Read,
        Refusal::Piece(why) if why.contains("the builder's reads") => Kind::Count,
        Refusal::Piece(_) => Kind::Join,
    }
}

/// The whole program's verdict on `source`: the compiler's tripwires (a
/// write twice, a read never written) or the validator's refusal, by kind.
fn whole_verdict(
    source: LfmProgramSource,
    row: Option<(usize, usize, usize, u64)>,
) -> Option<Kind> {
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut program = compile(source);
        if let Some((c, row, col, value)) = row {
            let mut groups = program.groups.as_array().map(Clone::clone);
            let g = &mut groups[c];
            let w = g.width;
            g.data[row * w + col] = FE::from(value);
            program.groups = super::compiler::LfmColumnGroups::from_array(groups);
        }
        validate(&program)
    }));
    match r {
        Ok(Ok(())) => None,
        Ok(Err(v)) => Some(kind_of_violation(&v)),
        Err(panic) => {
            let why = panic
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_default();
            Some(if why.contains("written twice") {
                Kind::Write
            } else {
                Kind::Read
            })
        }
    }
}

/// A change to the whole program's source.
type SourceEdit = Box<dyn Fn(&mut LfmProgramSource)>;
/// A change to the pieces.
type PiecesEdit = Box<dyn Fn(&mut Vec<SealedPiece>)>;

/// One mutant: its name, what it does to the whole program's source and
/// rows, and to the pieces.
struct Mutant {
    name: &'static str,
    source: SourceEdit,
    pieces: PiecesEdit,
    /// A row cell changed: `(piece, chip, the piece's row, column, value)`.
    row: Option<(usize, usize, usize, usize, u64)>,
}

/// The `n`th instruction of piece `k` matching `pick`, by its index in the
/// piece.
fn nth(pieces: &[SealedPiece], k: usize, n: usize, pick: impl Fn(&Instr) -> bool) -> usize {
    pieces[k]
        .instrs
        .iter()
        .enumerate()
        .filter(|(_, i)| pick(i))
        .nth(n)
        .map(|(at, _)| at)
        .unwrap_or_else(|| panic!("piece {k} has an instruction to mutate"))
}

fn is_balu(i: &Instr) -> bool {
    matches!(i, Instr::BaseAlu { .. })
}

/// ★ Test 3: each mutant the whole program's admission refuses (or its
/// compiler's tripwires), the pieces refuse by the same kind of check, and
/// the honest program both admit. Then the pieces' own rules: a wrong start,
/// a misplaced piece, an undeclared later read, each refused; and a
/// cross-piece count added at another row is refused by the comparison
/// alone (its sums are not the whole program's).
#[test]
fn each_admission_check_refuses_in_pieces_as_in_the_whole_program() {
    let f = fixture_of(&interned_fixture_plan());
    let points = points_for(&f.num_vars, &f.counts, 11);
    let frame = f.frame(&points);
    let pieces = &f.pieces;
    let k = 1usize;
    let last_group = pieces.len() - 2;
    let offset = |p: usize| -> usize { f.parts.raw[..p].iter().map(Vec::len).sum() };
    let first = |p: usize| pieces[p].first_addr;
    // Instructions to mutate, located once.
    let b0 = nth(pieces, k, 0, is_balu);
    let b1 = nth(pieces, k, 1, is_balu);
    let out_of = |i: &Instr| -> u64 {
        let mut w = Vec::new();
        i.writes_into(&mut w);
        w[0].0
    };
    // A cell of piece k read inside piece k and nowhere else.
    let local_cell = (0..pieces[k].reads.len())
        .find(|&j| {
            let a = first(k) + j as u64;
            pieces[k].reads[j] > 0
                && pieces
                    .iter()
                    .all(|p| p.outside.iter().all(|&(b, _)| b != a))
        })
        .map(|j| first(k) + j as u64)
        .expect("a local cell");
    // A front cell read by piece k.
    let front_cell = pieces[k]
        .outside
        .iter()
        .find(|&&(a, _)| a < first(1))
        .expect("a front read")
        .0;
    // A constant of piece k read by a later piece, and that piece.
    let (const_cell, const_reader) = (k + 1..pieces.len())
        .find_map(|r| {
            pieces[r].outside.iter().find_map(|&(a, _)| {
                ((first(k)..pieces[k].end_addr).contains(&a)
                    && pieces[k]
                        .instrs
                        .iter()
                        .any(|i| matches!(i, Instr::Const { out, .. } if out.0 == a)))
                .then_some((a, r))
            })
        })
        .expect("a constant read by a later piece");
    let tail = pieces.len() - 1;
    let declared_cell = f.parts.declared[k][0];
    let first_hint = |p: usize| nth(pieces, p, 0, |i| matches!(i, Instr::Hint { .. }));
    let arena_len = f.program.arena_schema.lens[0];

    let set_operand_a = |i: &mut Instr, to: u64| {
        if let Instr::BaseAlu { a, .. } = i {
            *a = Addr(to);
        }
    };
    let set_out = |i: &mut Instr, to: u64| {
        if let Instr::BaseAlu { out, .. } = i {
            *out = Addr(to);
        }
    };
    let set_hint = |i: &mut Instr, to: u32| {
        if let Instr::Hint { index, .. } = i {
            *index = to;
        }
    };
    let bump = |p: &mut SealedPiece, a: u64, d: i64| {
        if a >= p.first_addr {
            let r = &mut p.reads[(a - p.first_addr) as usize];
            *r = r.checked_add_signed(d).expect("a count");
        } else {
            let e = p
                .outside
                .iter_mut()
                .find(|e| e.0 == a)
                .expect("an outside read");
            e.1 = e.1.checked_add_signed(d).expect("a count");
        }
    };
    let b0_out = out_of(&pieces[k].instrs[b0]);
    let b1_out = out_of(&pieces[k].instrs[b1]);
    let next_piece_cell = first(k + 1) + 1;
    // A written cell of piece k before `b1`, other than its first operand.
    let b1_a = match &pieces[k].instrs[b1] {
        Instr::BaseAlu { a, .. } => a.0,
        _ => unreachable!("a base ALU row"),
    };
    let moved_to = if first(k) != b1_a {
        first(k)
    } else {
        first(k) + 1
    };
    assert!(
        moved_to < b1_out,
        "the moved read stays below its instruction"
    );
    // The front's first written cell: address 0 without the sink, the next one under witness
    // multiplicities (the sink at 0 is written by no instruction).
    let front_written = {
        let mut writes = Vec::new();
        for i in &pieces[0].instrs {
            i.writes_into(&mut writes);
        }
        writes.iter().map(|a| a.0).min().expect("the front writes")
    };
    let num_addrs = f.program.num_addrs;
    let ok = offset(k);
    let mut mutants: Vec<Mutant> = vec![
        Mutant {
            name: "a write twice inside a piece",
            source: Box::new(move |s| set_out(&mut s.instrs[ok + b1], b0_out)),
            pieces: Box::new(move |p| set_out(&mut p[k].instrs[b1], b0_out)),
            row: None,
        },
        Mutant {
            name: "a write of a front cell from a group",
            source: Box::new(move |s| set_out(&mut s.instrs[ok + b1], front_written)),
            pieces: Box::new(move |p| set_out(&mut p[k].instrs[b1], front_written)),
            row: None,
        },
        Mutant {
            name: "a read of a never-written address",
            source: Box::new(move |s| set_operand_a(&mut s.instrs[ok + b1], num_addrs + 10)),
            pieces: Box::new(move |p| set_operand_a(&mut p[k].instrs[b1], num_addrs + 10)),
            row: None,
        },
        Mutant {
            name: "a read of a later piece's cell",
            source: Box::new(move |s| set_operand_a(&mut s.instrs[ok + b1], next_piece_cell)),
            pieces: Box::new(move |p| set_operand_a(&mut p[k].instrs[b1], next_piece_cell)),
            row: None,
        },
        Mutant {
            name: "an operand at its own output",
            source: Box::new(move |s| set_operand_a(&mut s.instrs[ok + b1], b1_out)),
            pieces: Box::new(move |p| set_operand_a(&mut p[k].instrs[b1], b1_out)),
            row: None,
        },
        Mutant {
            name: "a read moved to another cell",
            source: Box::new(move |s| set_operand_a(&mut s.instrs[ok + b1], moved_to)),
            pieces: Box::new(move |p| set_operand_a(&mut p[k].instrs[b1], moved_to)),
            row: None,
        },
        Mutant {
            name: "a local cell's count raised",
            source: Box::new(move |s| s.read_counts[local_cell as usize] += 1),
            pieces: Box::new(move |p| bump(&mut p[k], local_cell, 1)),
            row: None,
        },
        Mutant {
            name: "a local cell's count lowered",
            source: Box::new(move |s| s.read_counts[local_cell as usize] -= 1),
            pieces: Box::new(move |p| bump(&mut p[k], local_cell, -1)),
            row: None,
        },
        Mutant {
            name: "a front cell's count raised",
            source: Box::new(move |s| s.read_counts[front_cell as usize] += 1),
            pieces: Box::new(move |p| bump(&mut p[0], front_cell, 1)),
            row: None,
        },
        Mutant {
            name: "a front cell's count raised by a later piece's builder",
            source: Box::new(move |s| s.read_counts[front_cell as usize] += 1),
            pieces: Box::new(move |p| bump(&mut p[k], front_cell, 1)),
            row: None,
        },
        Mutant {
            name: "an earlier piece's constant's count raised",
            source: Box::new(move |s| s.read_counts[const_cell as usize] += 1),
            pieces: Box::new(move |p| bump(&mut p[k], const_cell, 1)),
            row: None,
        },
        Mutant {
            name: "an earlier piece's constant's count lowered by its reader's builder",
            source: Box::new(move |s| s.read_counts[const_cell as usize] -= 1),
            pieces: Box::new(move |p| bump(&mut p[const_reader], const_cell, -1)),
            row: None,
        },
        Mutant {
            name: "a declared cell's count raised by the tail's builder",
            source: Box::new(move |s| s.read_counts[declared_cell as usize] += 1),
            pieces: Box::new(move |p| bump(&mut p[tail], declared_cell, 1)),
            row: None,
        },
        Mutant {
            name: "a hint past the arena in the first group",
            source: {
                let at = offset(k) + first_hint(k);
                Box::new(move |s| set_hint(&mut s.instrs[at], arena_len))
            },
            pieces: {
                let at = first_hint(k);
                Box::new(move |p| set_hint(&mut p[k].instrs[at], arena_len))
            },
            row: None,
        },
        Mutant {
            name: "a hint past the arena in the last group",
            source: {
                let at = offset(last_group) + first_hint(last_group);
                Box::new(move |s| set_hint(&mut s.instrs[at], arena_len))
            },
            pieces: {
                let at = first_hint(last_group);
                Box::new(move |p| set_hint(&mut p[last_group].instrs[at], arena_len))
            },
            row: None,
        },
        Mutant {
            name: "a selector cell changed",
            source: Box::new(|_| {}),
            pieces: Box::new(|_| {}),
            row: Some((k, chip::BALU, 0, super::layout::balu::SEL_ADD, 2)),
        },
        Mutant {
            name: "a multiplicity of 2^32 in a row",
            source: Box::new(|_| {}),
            pieces: Box::new(|_| {}),
            row: Some((k, chip::XALU, 0, super::layout::xalu::MULT, 1 << 32)),
        },
    ];
    if f.starts[k + 1].rows[chip::B3L] < f.rows.real[chip::B3L] {
        mutants.push(Mutant {
            name: "a lean head tag wrong in a later piece",
            source: Box::new(|_| {}),
            pieces: Box::new(|_| {}),
            row: Some((k + 1, chip::B3L, 0, super::layout::b3l::TAG, 0)),
        });
    }
    if f.starts[k + 1].rows[chip::MUX] < f.rows.real[chip::MUX] {
        mutants.push(Mutant {
            name: "a real flag cleared",
            source: Box::new(|_| {}),
            pieces: Box::new(|_| {}),
            row: Some((k + 1, chip::MUX, 0, super::layout::mux::IS_REAL, 0)),
        });
    }
    let mut table = Vec::new();
    for m in &mutants {
        let mut source = LfmProgramSource {
            instrs: f.parts.source.instrs.clone(),
            num_addrs: f.parts.source.num_addrs,
            read_counts: f.parts.source.read_counts.clone(),
            arena_schema: f.parts.source.arena_schema.clone(),
            public_len: f.parts.source.public_len,
        };
        (m.source)(&mut source);
        let whole_row = m
            .row
            .map(|(p, c, r, col, v)| (c, f.starts[p].rows[c] + r, col, v));
        let whole = whole_verdict(source, whole_row);
        let mut mutated = pieces.clone();
        (m.pieces)(&mut mutated);
        let run = || f.run(&mutated, &f.starts, &f.parts.declared, &frame);
        let fault = m.row.map(|(p, c, r, col, value)| RowFault {
            first_addr: pieces[p].first_addr,
            chip: c,
            row: r,
            col,
            value,
        });
        let checked = |run: &dyn Fn() -> Result<Vec<Vec<FEE>>, Refusal>| match fault {
            Some(fault) => super::pieces::row_faults::with(fault, run),
            None => run(),
        };
        let got = checked(&run);
        // F's oracle: the streamed folder refuses it by the same kind of check.
        let by_stream = streamed(|| checked(&run));
        println!(
            "PIECES MUTANT {} streamed: {:?} ({})",
            m.name,
            by_stream.as_ref().err().map(kind_of),
            by_stream
                .as_ref()
                .err()
                .map_or("ADMITTED".to_string(), Refusal::text)
        );
        assert_eq!(
            by_stream.as_ref().err().map(kind_of),
            got.as_ref().err().map(kind_of),
            "{}: the streamed folder refuses as consume does",
            m.name
        );
        let piece = got.as_ref().err().map(kind_of);
        println!(
            "PIECES MUTANT {}: whole {whole:?} · pieces {piece:?} ({})",
            m.name,
            got.as_ref()
                .err()
                .map_or("ADMITTED".to_string(), Refusal::text)
        );
        table.push((m.name, whole, piece));
    }
    for (name, whole, piece) in &table {
        assert!(whole.is_some(), "{name}: the whole program refuses it");
        assert_eq!(whole, piece, "{name}: refused by the same kind of check");
    }

    // The pieces' own rules.
    let refused = |pieces: &[SealedPiece], starts: &[PieceStart], declared: &[Vec<u64>]| {
        f.run(pieces, starts, declared, &frame)
            .err()
            .map(|r| (kind_of(&r), r.text()))
    };
    let mut starts = f.starts.clone();
    starts[k].rows[chip::XALU] += 1;
    let wrong_start = refused(pieces, &starts, &f.parts.declared);
    println!("PIECES RULE a wrong start: {wrong_start:?}");
    assert_eq!(wrong_start.map(|r| r.0), Some(Kind::Join), "a wrong start");
    let mut starts = f.starts.clone();
    starts.swap(k, k + 1);
    let misplaced = refused(pieces, &starts, &f.parts.declared);
    println!("PIECES RULE a piece checked from another's start: {misplaced:?}");
    assert!(misplaced.is_some(), "a misplaced piece");
    let mut shifted = pieces.clone();
    shifted[k].first_addr += 1;
    shifted[k].end_addr += 1;
    let untiled = refused(&shifted, &f.starts, &f.parts.declared);
    println!("PIECES RULE a piece at other addresses: {untiled:?}");
    assert!(untiled.is_some(), "a piece at other addresses");
    let mut declared = f.parts.declared.clone();
    declared[k].remove(0);
    let undeclared = refused(pieces, &f.starts, &declared);
    println!("PIECES RULE a later read of an undeclared cell: {undeclared:?}");
    assert!(
        undeclared
            .as_ref()
            .is_some_and(|r| r.0 == Kind::Join && r.1.contains("neither a constant nor declared")),
        "an undeclared later read"
    );
    // A cross-piece count added at another row: the comparison alone. The
    // join reads piece k's declared cell's count one row down.
    let honest = f
        .run(pieces, &f.starts, &f.parts.declared, &frame)
        .expect("honest");
    let moved = f.run_tampered(pieces, &f.starts, &f.parts.declared, &frame, &|p, out| {
        if p == k
            && let Some((at, _)) = out.declared.get_mut(&declared_cell)
        {
            at.row += 1;
        }
    });
    match moved {
        Ok(sums) => {
            println!("PIECES RULE a cross-piece count at another row: admitted, sums differ");
            assert_ne!(sums, honest, "the comparison sees a count at another row");
        }
        Err(r) => panic!(
            "a count at another row is the comparison's to refuse: {}",
            r.text()
        ),
    }
}

/// The pieces' rows by chip add up to the whole program's.
#[test]
fn the_pieces_rows_are_the_whole_programs() {
    let f = fixture();
    let mut rows = [0usize; NUM_CHIPS];
    let points = points_for(&f.num_vars, &f.counts, 5);
    let frame = f.frame(&points);
    for k in 1..f.pieces.len() {
        let out = consume(
            f.pieces[k].clone(),
            &f.starts[k],
            &frame,
            &f.parts.declared[k],
            &[],
        )
        .expect("a piece");
        for (r, n) in rows.iter_mut().zip(out.rows) {
            *r += n;
        }
        if k + 1 < f.starts.len() {
            let next = f.starts[k + 1];
            for c in 0..NUM_CHIPS {
                assert_eq!(
                    f.starts[k].rows[c] + out.rows[c],
                    next.rows[c],
                    "piece {k} chip {c}"
                );
            }
        }
    }
    assert!(rows.iter().zip(f.rows.real).all(|(r, w)| *r <= w));
}

/// ★ A builder that seals after each part hands over the pieces of the
/// unsealed program: the same instructions, part by part, the same
/// addresses, and each address's reads (its own piece's and the later
/// pieces' from outside) the unsealed builder's count; they are the
/// splitter's pieces exactly.
#[test]
fn sealed_pieces_are_the_unsealed_program() {
    let plan = super::whir_block::words_tests::default_level_1_fixture_plan();
    let parts = parts_of(&plan);
    let mut b = plan.closed_block_builder();
    let mut sealed = Vec::new();
    plan.emit_closed_block_parts(&mut b, |b, _| {
        sealed.push(b.seal());
        assert!(b.instrs().is_empty(), "a seal hands every instruction over");
        Ok(())
    })
    .expect("the sealed parts emit");
    assert_eq!(b.next_addr(), parts.source.num_addrs);
    assert_eq!(b.emitted(), parts.source.instrs.len());
    assert_eq!(b.arena_schema().lens, parts.source.arena_schema.lens);
    let split = split(&parts.raw, &parts.ends);
    assert_eq!(sealed.len(), split.len());
    for (k, (s, p)) in sealed.iter().zip(&split).enumerate() {
        assert_eq!(
            (s.first_addr, s.end_addr),
            (p.first_addr, p.end_addr),
            "piece {k}'s addresses"
        );
        assert_eq!(
            format!("{:?}", s.instrs),
            format!("{:?}", p.instrs),
            "piece {k}'s instructions"
        );
        assert_eq!(s.reads, p.reads, "piece {k}'s own reads");
        assert_eq!(s.outside, p.outside, "piece {k}'s reads from outside");
    }
}

/// The whole derivation of the fixture's level 1 (its columns held), its
/// digested tables, seeded points and each table's columns there.
struct WholeLevel1 {
    plan: WhirBlockPlan,
    artifacts: super::wlfm::WlfmArtifacts,
    tables: Vec<(usize, u8, usize)>,
    points: Vec<Vec<FEE>>,
    values: Vec<Vec<FEE>>,
}

fn whole_level1(seed: u64) -> WholeLevel1 {
    let plan = super::whir_block::words_tests::level_1_fixture_plan_ungoverned();
    let level = build_level_bound(
        plan.closed_block_program().expect("level 1"),
        level_rounds(&plan),
        true,
        (LevelStop::DEFAULT, 1),
        DEFAULT_BLOCK_LAST,
        Some(*plan.id()),
    )
    .expect("level 1 builds");
    let artifacts = level.build.artifacts;
    let tables = artifacts.digested_tables();
    let points = points_for(&artifacts.table_num_vars, &artifacts.counts, seed);
    let values = tables
        .iter()
        .zip(&points)
        .map(|(&(t, _, _), point)| {
            multilinear::mle::Mle::evaluate_all_on_host(&artifacts.evaluated[t], point)
                .expect("the whole columns")
        })
        .collect();
    WholeLevel1 {
        plan,
        artifacts,
        tables,
        points,
        values,
    }
}

/// ★ Test 1 on the verifier's path: level 1 derived in pieces
/// ([`super::levels::level1_in_pieces`]: the count pass, the shape from
/// its rows, the fold pass and the join) has the whole build's shape field
/// by field, its identity, its tables with instruction columns, and each
/// one's columns at seeded points.
#[test]
fn the_verifiers_level_1_in_pieces_is_the_whole_derivation() {
    for (seed, on_workers) in [(21u64, false), (22, true)] {
        let w = whole_level1(seed);
        super::levels::FOLD_ON_WORKERS_FOR_TEST.with(|c| c.set(on_workers));
        let _ = super::levels::FOLD_WORKERS_FOR_TEST.with(|c| c.replace(on_workers.then_some(4)));
        let mut lap = super::verify_stamps::Lap::start();
        let ((build, tables, values), _) = super::levels::level1_in_pieces(
            &w.plan,
            LevelStop::DEFAULT,
            DEFAULT_BLOCK_LAST,
            &w.points,
            false,
            &mut lap,
        )
        .expect("level 1 in pieces");
        super::levels::FOLD_ON_WORKERS_FOR_TEST.with(|c| c.set(false));
        super::levels::FOLD_WORKERS_FOR_TEST.with(|c| c.set(None));
        assert_eq!(
            format!("{:?}", w.artifacts.without_columns()),
            format!("{:?}", build.artifacts),
            "the shape"
        );
        assert_eq!(
            w.artifacts.program_id, build.artifacts.program_id,
            "the identity"
        );
        if seed == 21 {
            println!(
                "LEVEL 1 PIECES under {:?}, lean tail {:?}: chips {:?} | lean {:?}",
                w.artifacts.levers().cuts,
                super::levels::level_lean_tail(1),
                build.artifacts.lfm_chunks,
                build.artifacts.b3l
            );
        }
        assert_eq!(w.tables, tables, "the tables with instruction columns");
        assert_eq!(w.values, values, "seed {seed}: every column at its point");
    }
}

#[test]
fn largest_first_matches_group_order() {
    use super::levels::{
        FOLD_ON_WORKERS_FOR_TEST, FOLD_WORKERS_FOR_TEST, level1_in_pieces,
        level1_piece_point_heights,
    };

    let plan = super::whir_block::words_tests::several_groups_default_plan();
    let serial = plan.count_closed_block_parts(1).expect("group order");
    let parallel = plan.count_closed_block_parts(4).expect("largest first");
    assert_eq!(serial.parts(), parallel.parts());
    assert!(plan.costs().windows(2).any(|g| g[0] < g[1]));
    assert!(serial.groups.windows(2).any(|g| g[0].instrs < g[1].instrs));

    let heights = level1_piece_point_heights(&plan).expect("the point heights");
    let seed_points = points_for(&heights, &vec![1; heights.len()], 23);
    let derive = || {
        level1_in_pieces(
            &plan,
            LevelStop::DEFAULT,
            DEFAULT_BLOCK_LAST,
            &seed_points,
            false,
            &mut super::verify_stamps::Lap::start(),
        )
        .expect("level 1 in pieces")
    };
    let ((old_build, old_tables, old_sums), old_points) = derive();
    FOLD_ON_WORKERS_FOR_TEST.with(|c| c.set(true));
    FOLD_WORKERS_FOR_TEST.with(|c| c.set(Some(4)));
    let ((build, tables, sums), points) = derive();
    FOLD_ON_WORKERS_FOR_TEST.with(|c| c.set(false));
    FOLD_WORKERS_FOR_TEST.with(|c| c.set(None));

    assert_eq!(build.artifacts.program_id, old_build.artifacts.program_id);
    assert_eq!(tables, old_tables);
    assert_eq!(points, old_points);
    assert_eq!(sums, old_sums);
}

/// The count pass counts the same on one, two and sixteen threads, and
/// its prediction is the whole program's: its rows by chip, its addresses
/// and each part's start.
#[test]
fn the_count_pass_is_the_same_on_any_number_of_threads() {
    let plan = super::whir_block::words_tests::default_level_1_fixture_plan();
    let one = plan.count_closed_block_parts(1).expect("one thread");
    for workers in [2usize, 16] {
        assert_eq!(
            plan.count_closed_block_parts(workers)
                .expect("threads")
                .parts(),
            one.parts(),
            "{workers} threads"
        );
    }
    let f = fixture();
    let predicted =
        super::pieces::plan_pieces(&one, f.parts.b3_lean).expect("the count pass's plan");
    assert_eq!(predicted.totals, f.rows.real, "the rows by chip");
    assert_eq!(predicted.num_addrs, f.program.num_addrs, "the addresses");
    assert_eq!(predicted.starts, f.starts, "each part's start");
    let firsts: Vec<u64> = f.pieces.iter().map(|p| p.first_addr).collect();
    assert_eq!(predicted.first_addrs, firsts, "each part's first address");
}

/// ★ Tests 4 and 5 through the default verifier's derivation (its plan
/// under the default format, refused panics, level 1 in pieces), with no
/// proof: a last level whose words carry the honest columns digest of the
/// fixture's level 1 at seeded points (and nothing else true), checked on
/// the comparison path (`verify_levels_digested`; the published file's
/// verifier derives level 1 the same way and feeds its digest to the last
/// proof). Honest, level 1 passes and the last proof is refused; each rule's
/// mutant is refused by its own rule: the count pass's addresses off (the
/// piece's addresses against them), a declared cell left out (by name), a
/// cross-piece read dropped (the integer balance), a cross-piece count read
/// at another row (the comparison alone: with the comparison left out it
/// passes level 1), a panic while a piece is checked (a refusal, not a
/// crash); and the points wrong in count or height, refused before any piece
/// is folded.
#[test]
fn the_default_verifier_refuses_each_pieces_mutant_by_its_rule() {
    use super::levels::test_hooks::{self, PiecesFault};
    use super::levels::{refuse_a_panic, verifier_level_plan, verify_levels_digested};
    let w = whole_level1(31);
    {
        let whole = super::whir_block::words_tests::level_1_fixture_plan_ungoverned()
            .count_closed_block_parts_chunked(1, None)
            .expect("held whole");
        assert!(
            whole
                .groups
                .iter()
                .chain([&whole.tail])
                .all(|p| p.consts.is_empty()),
            "the closed pool: no part makes a constant of its own"
        );
    }
    // `whole_level1`'s statement and format: the ungoverned fixture's.
    let (elf, statement) = super::whir_block::words_tests::level_1_fixture_statement_ungoverned();
    // The digest the leg publishes, by the host's rule (`digest_of_values`: the send counts left
    // out under witness multiplicities, as the leg leaves them out).
    let digest_words = super::wlfm::digest_of_values(&w.artifacts, &w.tables, &w.points, &w.values)
        .expect("the digest");
    let top = w.plan.top_layout().total();
    let mut words: Vec<(u32, super::LfmWord)> = (0..top)
        .map(|i| (i as u32, super::word::base_word(FE::zero())))
        .collect();
    for (k, word) in digest_words.into_iter().enumerate() {
        words.push(((top + k) as u32, word));
    }
    let proof = super::wlfm::WlfmProof {
        proof: stark::multilinear_table::MultiProof {
            roots: Vec::new(),
            tables: Vec::new(),
            columns: Vec::new(),
            preprocessed: None,
        },
        argues: Vec::new(),
        prepared: Vec::new(),
        commit_ood: Vec::new(),
        public_words: words,
    };
    let format = super::whir_block::words_tests::UNGOVERNED_FIXTURE_FORMAT;
    let verify = |points: &[Vec<FEE>]| -> (String, Vec<String>) {
        let (verdict, stamps) = super::verify_stamps::record(|| {
            refuse_a_panic(|| {
                let plan = verifier_level_plan(
                    elf,
                    &format,
                    statement.view(),
                    super::merkle_cap::CapMux::Packed,
                )?;
                verify_levels_digested(
                    &plan,
                    LevelStop::DEFAULT,
                    DEFAULT_BLOCK_LAST,
                    &proof,
                    points,
                )
            })
        });
        let refused = verdict.expect_err("no proof is accepted");
        (refused, stamps.into_iter().map(|s| s.step).collect())
    };
    const LAST_PROOF: &str = "the last level does not verify";
    let (honest, steps) = verify(&w.points);
    println!("PIECES ENTRY honest: {honest}");
    assert!(honest.contains(LAST_PROOF), "{honest}");
    assert!(
        steps.iter().any(|s| s == "level 1 pieces") && steps.iter().any(|s| s == "level 1 join"),
        "{steps:?}"
    );
    for (fault, want) in [
        (PiecesFault::CountOff, "the count pass counted"),
        (
            PiecesFault::DeclaredLeftOut,
            "is read by a later piece and is neither a constant nor declared",
        ),
        (PiecesFault::OutsideReadDropped, "reads recounted and"),
        (
            PiecesFault::CountMoved,
            // Under witness multiplicities (`SOUNDNESS.md` section 8) a send count is a free witness
            // column, out of the digest: the moved count is inert at level 1.
            if w.artifacts.witness_mult {
                LAST_PROOF
            } else {
                "the published columns digest differs from the host's"
            },
        ),
        (
            PiecesFault::PanicInPiece,
            "the verifier's derivation panicked on this statement (piece 1: a test's panic while \
             a piece is checked)",
        ),
        // Under the closed constant pool (today's leaf) no part makes a constant a later part
        // is seeded with (asserted below): the seed has nothing to move and the stub's last
        // level refuses. The seat rule itself stays for programs that intern.
        (PiecesFault::SeedMoved, LAST_PROOF),
    ] {
        let (refused, _) = {
            let _fault = test_hooks::pieces_fault(fault);
            verify(&w.points)
        };
        println!("PIECES ENTRY {fault:?}: {refused}");
        assert!(refused.contains(want), "{fault:?}: {refused}");
    }
    // The count moved, the comparison left out: level 1 passes.
    let (unchecked, _) = {
        let _fault = test_hooks::pieces_fault(PiecesFault::CountMoved);
        let _skip = test_hooks::skip_digested_check();
        verify(&w.points)
    };
    assert!(unchecked.contains(LAST_PROOF), "{unchecked}");
    // The points wrong: refused before any piece is folded.
    let mut fewer = w.points.clone();
    fewer.pop();
    let mut shorter = w.points.clone();
    shorter[0].pop();
    for (name, points, want) in [
        ("one point fewer", fewer, "points for level 1's"),
        (
            "a point one coordinate short",
            shorter,
            "coordinates; the table is",
        ),
    ] {
        let (refused, steps) = verify(&points);
        println!("PIECES ENTRY {name}: {refused}");
        assert!(refused.contains(want), "{name}: {refused}");
        assert!(
            !steps.iter().any(|s| s == "level 1 pieces"),
            "{name}: no piece is folded: {steps:?}"
        );
    }
}

/// ★ Test 7: no emitter reads what it emitted. A part counted alone is its
/// count in the whole program only if no emitter's output depends on what
/// it emitted before. So outside test code a builder's instructions, read
/// counts, emitted count and next address are read only
/// - as a mark's argument: the mark functions return nothing (held below);
/// - by a driver of the walk ([`DRIVERS`]): it emits through the plan alone
///   and hands the emission nothing it read (held below);
/// - by the decided-constant assertions of the K / C adapter (held below);
/// - by the functions listed, where a part's rows are counted or its end is
///   found: the chip probe, the count pass, the parts emitted alone and the
///   fold pass's final address, and the marks of the leaf's and route 2's
///   parts.
///
/// A builder is sealed, or set counting, only by itself, the count pass, the
/// fold pass and the drivers. Each use is counted per function, so a new one
/// inside an allowed function moves the pin too.
///
/// A completeness aid, not a soundness check: every prediction the count
/// pass makes is held to the fold pass before anything is accepted, so an
/// emitter that broke this would refuse honest files, never accept others.
#[test]
fn no_emitter_reads_the_instructions_it_emitted() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/lfm");
    let sources: std::collections::BTreeMap<String, String> = std::fs::read_dir(&root)
        .expect("the lfm sources")
        .filter_map(|entry| {
            let path = entry.expect("an entry").path();
            let name = path.file_name()?.to_str()?.to_string();
            let read = name
                .ends_with(".rs")
                .then(|| std::fs::read_to_string(&path));
            Some((name, read?.expect("a source file")))
        })
        .collect();
    let test_attribute = |line: &str| {
        let line = line.trim();
        line == "#[test]" || line == "#[cfg(test)]" || line.starts_with("#[cfg(all(test,")
    };
    // The files a test-only `mod name;` declares (under its `#[path]`, if any).
    let mut test_files = std::collections::BTreeSet::new();
    for src in sources.values() {
        let lines: Vec<&str> = src.lines().collect();
        for (i, line) in lines.iter().enumerate() {
            let Some(module) = line.strip_suffix(';').and_then(|l| l.split("mod ").nth(1)) else {
                continue;
            };
            let attributes = || lines[..i].iter().rev().take_while(|l| l.starts_with("#["));
            if attributes().any(|l| test_attribute(l)) {
                let path = attributes().find_map(|l| l.strip_prefix("#[path = \""));
                test_files.insert(path.map_or(format!("{module}.rs"), |p| {
                    p.trim_end_matches("\"]").to_string()
                }));
            }
        }
    }
    // Whether the use at `at` is in test code: an inline test module, or a function that is a
    // test or is compiled for tests only.
    let in_test_code = |src: &str, at: usize, f: usize| {
        let attributed = |item_at: usize| {
            src[..src[..item_at].rfind('\n').unwrap_or(0)]
                .lines()
                .rev()
                .take_while(|l| l.trim_start().starts_with("#[") || l.trim().starts_with("///"))
                .any(test_attribute)
        };
        let module = src[..at].rmatch_indices("\nmod ").find_map(|(m, _)| {
            let inline = src[m + 1..].lines().next()?.ends_with(" {");
            (inline && !src[m..at].contains("\n}\n")).then_some(m + 1)
        });
        attributed(f) || module.is_some_and(attributed)
    };
    let mark = |src: &str, at: usize| {
        let start = [";", "{\n", "}\n"]
            .iter()
            .filter_map(|end| src[..at].rfind(end))
            .max()
            .unwrap_or(0);
        MARKS.iter().any(|m| src[start..at].contains(m))
    };
    let mut found: std::collections::BTreeMap<(String, String, &str), usize> = Default::default();
    for (name, src) in &sources {
        if name.ends_with("_tests.rs") || name == "tests.rs" || test_files.contains(name) {
            continue;
        }
        for accessor in [
            ".instrs()",
            ".read_counts()",
            ".emitted()",
            ".next_addr()",
            ".seal()",
            ".count_from_here(",
            ".finish_counting(",
        ] {
            for (at, _) in src.match_indices(accessor) {
                // The function the use sits in: the last `fn ` before it.
                let f = src[..at].rfind("fn ").unwrap_or(0);
                if mark(src, at) || in_test_code(src, at, f) {
                    continue;
                }
                let f = src[f + 3..at]
                    .split(|c: char| !(c.is_alphanumeric() || c == '_'))
                    .next()
                    .unwrap_or("")
                    .to_string();
                *found.entry((name.clone(), f, accessor)).or_insert(0) += 1;
            }
        }
    }
    let allowed: std::collections::BTreeMap<(String, String, &str), usize> = [
        ("builder.rs", "count_from_here", ".seal()", 1),
        ("builder.rs", "finish_counting", ".seal()", 1),
        ("builder.rs", "finish_folding", ".seal()", 1),
        ("builder.rs", "push_instr", ".seal()", 1),
        // Held below: compared with the fresh row's address, nothing else.
        ("kc_adapter.rs", "ext_const_use", ".next_addr()", 1),
        ("kc_adapter.rs", "felt_const_use", ".next_addr()", 1),
        // Route 2, marks only (part ends, stage marks, a fault probe's address range): no emission reads them.
        ("route2_bin.rs", "charge", ".instrs()", 2),
        ("route2_bin.rs", "emit_tuple_bin_gated", ".instrs()", 1),
        ("route2_phase_c.rs", "emit_rank_binding", ".next_addr()", 2),
        // Takes no builder: it reads the finished rows of one it made, to place the hints.
        ("route2_open.rs", "envelope_layout", ".instrs()", 1),
        // The walk's drivers (held below).
        ("sched2.rs", "kc_decoded_run", ".next_addr()", 2),
        ("sched2.rs", "kc_decoded_run", ".seal()", 1),
        ("sched2.rs", "record_group", ".next_addr()", 1),
        ("sched2.rs", "record_group", ".seal()", 1),
        ("sched2.rs", "walk_parts", ".next_addr()", 4),
        ("sched2.rs", "walk_parts", ".seal()", 6),
        ("sched2_pcut.rs", "group_cut_v3", ".next_addr()", 1),
        ("sched2_pcut.rs", "group_cut_v3", ".seal()", 2),
        ("sched2_pcut.rs", "piece_cut", ".next_addr()", 1),
        ("sched2_pcut.rs", "piece_cut", ".seal()", 2),
        ("sched2_prec.rs", "group_stamps", ".next_addr()", 1),
        ("sched2_prec.rs", "group_stamps", ".seal()", 2),
        ("sched2_prec.rs", "record_group", ".next_addr()", 1),
        ("sched2_prec.rs", "record_group", ".seal()", 1),
        // The tiled P3 / level-1 census (a test-only module): its parts' instruction and address ranges.
        ("tiled_p3.rs", "emit", ".emitted()", 2),
        ("tiled_p3.rs", "emit", ".next_addr()", 2),
        ("whir_block.rs", "chip_loads_by_emission", ".instrs()", 1),
        (
            "whir_block.rs",
            "count_parts_chunked",
            ".count_from_here(",
            2,
        ),
        (
            "whir_block.rs",
            "count_parts_chunked",
            ".finish_counting(",
            2,
        ),
        ("whir_block.rs", "count_parts_chunked", ".instrs()", 7),
        ("whir_block.rs", "count_parts_chunked", ".next_addr()", 3),
        ("whir_block.rs", "count_parts_chunked", ".read_counts()", 3),
        ("whir_block.rs", "emit_front_alone", ".seal()", 1),
        // The rows the carried entry took, reported, never emitted.
        ("whir_block.rs", "emit_leaf_group_inner", ".emitted()", 2),
        ("whir_block.rs", "emit_leaf_over", ".instrs()", 3),
        ("whir_block.rs", "emit_leaf_tail", ".instrs()", 1),
        ("whir_block.rs", "emit_part_alone", ".next_addr()", 1),
        ("whir_block.rs", "emit_part_alone", ".seal()", 2),
        ("whir_block.rs", "held_part_count", ".instrs()", 1),
        ("whir_block.rs", "held_part_count", ".next_addr()", 1),
        ("whir_block.rs", "held_part_count", ".read_counts()", 1),
        ("whir_chain.rs", "mark", ".instrs()", 1),
    ]
    .iter()
    .map(|&(file, f, a, n)| ((file.to_string(), f.to_string(), a), n))
    .collect();
    assert_eq!(
        found, allowed,
        "the readers of a builder's emission outside test code"
    );
    let flat = |text: &str| text.split_whitespace().collect::<Vec<_>>().join(" ");
    let body = |file: &str, f: &str| -> String {
        let src = &sources[file];
        let at = src
            .match_indices(&format!("fn {f}("))
            .map(|(at, _)| at)
            .find(|&at| !in_test_code(src, at, at))
            .unwrap_or_else(|| panic!("{file}: fn {f}"));
        let line = &src[src[..at].rfind('\n').map_or(0, |n| n + 1)..];
        let indent = &line[..line.len() - line.trim_start().len()];
        let end = src[at..].find(&format!("\n{indent}}}\n")).expect("its end");
        flat(&src[at..at + end])
    };
    // A mark returns nothing, so no emission can read it.
    for (file, f) in [
        ("verify_stamps.rs", "mark_part_end"),
        ("verify_stamps.rs", "poc_mark"),
        ("whir_block.rs", "mark"),
    ] {
        let src = flat(&sources[file]);
        let at = src.find(&format!("fn {f}(")).expect("the mark");
        let signature = &src[at..at + src[at..].find(" {").expect("its body")];
        assert!(signature.ends_with(')'), "{file}: {signature}");
    }
    // A driver calls on its builder nothing that emits, and the plan's emission takes the
    // builder, the front, the group and the arena cursor: no address or count the driver read.
    for (file, f) in DRIVERS {
        let body = body(file, f);
        let word = |c: char| c.is_alphanumeric() || c == '_';
        for builder in ["b.", "b0.", "bt."] {
            for (at, _) in body.match_indices(builder) {
                let after = &body[at + builder.len()..];
                let method = after.split(|c| !word(c)).next().unwrap();
                if body[..at].ends_with(word) || !after[method.len()..].starts_with('(') {
                    continue; // Another name's end, or a field.
                }
                // `for b in glue..`: a recipe list, not the builder.
                let recipes = ["push", "repeat"].contains(&method)
                    && body[..at].contains("for b in glue.into_iter()");
                assert!(
                    DRIVER_CALLS.contains(&method) || recipes,
                    "{file}: {f} calls `{builder}{method}(`"
                );
            }
        }
        let mut emissions = 0;
        for (at, _) in body.match_indices("plan.s2_emit_") {
            let call = &body[at..at + body[at..].find(')').unwrap() + 1];
            assert!(DRIVER_EMISSIONS.contains(&call), "{file}: {f}: `{call}`");
            emissions += 1;
        }
        assert!(emissions > 0, "{file}: {f} drives an emission");
    }
    // The K / C adapter's decided constants: the address read before a fresh row is only
    // compared with the row's own.
    for (f, row) in [("ext_const_use", "e"), ("felt_const_use", "f")] {
        let body = body("kc_adapter.rs", f);
        assert_eq!(body.matches("first").count(), 2, "{f}: {body}");
        assert!(body.contains("let first = self.next_addr();"), "{f}");
        assert!(
            body.contains(&format!("assert!( {row}.addr().0 >= first,")),
            "{f}"
        );
    }
}

/// The marks: what they are given goes to a thread's record, never back to an emission.
const MARKS: [&str; 3] = ["poc_mark(", "stage_marks::mark(", "mark_part_end("];

/// The level-1 walk's drivers, shared by the prover's page order and the verifier: each runs the
/// plan's emission of one part on a builder of the walk and seals what came out.
const DRIVERS: [(&str, &str); 7] = [
    ("sched2.rs", "kc_decoded_run"),
    ("sched2.rs", "record_group"),
    ("sched2.rs", "walk_parts"),
    ("sched2_pcut.rs", "group_cut_v3"),
    ("sched2_pcut.rs", "piece_cut"),
    ("sched2_prec.rs", "group_stamps"),
    ("sched2_prec.rs", "record_group"),
];

/// The builder's methods a driver may call: none of them emits.
const DRIVER_CALLS: [&str; 8] = [
    "closed_prologue",
    "is_release",
    "next_addr",
    "resume_at",
    "s2_recycle",
    "seal",
    "set_pieces",
    "take_pieces",
];

/// A driver's calls of the plan's emission, argument for argument.
const DRIVER_EMISSIONS: [&str; 8] = [
    "plan.s2_emit_group(b, front, g, &mut at)",
    "plan.s2_emit_group(&mut b, &front, g, &mut at)",
    "plan.s2_emit_group(&mut b, &fr, g, &mut at2)",
    "plan.s2_emit_front_of(PartsOf::Closed, &mut b, &mut at)",
    "plan.s2_emit_front_of(of, &mut b, &mut at)",
    "plan.s2_emit_front_of(of, &mut b0, &mut at0)",
    "plan.s2_emit_front_of(of, &mut bt, &mut at)",
    "plan.s2_emit_tail_of(of, &mut bt, &front_t, &outputs, 0)",
];

// ======================= hand-built programs in pieces =======================

/// A hand-built program sealed into pieces as it is emitted: each piece with
/// the cells a later piece may read.
struct Hand {
    pieces: Vec<SealedPiece>,
    declared: Vec<Vec<u64>>,
    b3_lean: bool,
    arena_lens: Vec<u32>,
    /// The join under witness multiplicities' sink rule (`Joiner::require_sink`).
    sink: bool,
}

/// A lean BLAKE3 builder, as the levels' programs are built.
fn lean_builder() -> super::builder::LfmBuilder {
    super::builder::LfmBuilder::new()
        .with_wrap_hash(super::edsl::WrapHash::Blake3)
        .with_b3_lean(true)
}

impl Hand {
    fn new(b: &super::builder::LfmBuilder) -> Self {
        Self {
            pieces: Vec::new(),
            declared: Vec::new(),
            b3_lean: b.b3_lean(),
            arena_lens: Vec::new(),
            sink: false,
        }
    }

    /// Seals what `b` emitted since the last cut, with its declared cells.
    fn cut(&mut self, b: &mut super::builder::LfmBuilder, declared: &[super::builder::Cell]) {
        self.pieces.push(b.seal());
        self.declared
            .push(declared.iter().map(|c| c.addr().0).collect());
        self.arena_lens = b.arena_schema().lens.clone();
    }

    /// The whole program the pieces are: their instructions, each cell's
    /// read count (its piece's and the later pieces'), the select pass made
    /// as the builder makes it.
    fn whole(pieces: &[SealedPiece], b3_lean: bool, arena_lens: &[u32]) -> LfmProgramSource {
        let num_addrs = pieces.last().map_or(0, |p| p.end_addr);
        let mut counts = vec![0u64; num_addrs as usize];
        let mut instrs = Vec::new();
        for p in pieces {
            for (k, &n) in p.reads.iter().enumerate() {
                counts[p.first_addr as usize + k] += n;
            }
            for &(a, n) in &p.outside {
                counts[a as usize] += n;
            }
            instrs.extend(p.instrs.iter().cloned());
        }
        if b3_lean
            && instrs
                .iter()
                .any(|i| matches!(i, Instr::B3l(_) | Instr::B2l(_)))
        {
            super::builder::one_output_selects(&mut instrs, |a| {
                counts.get(a.0 as usize).is_none_or(|&n| n == 0)
            });
        }
        LfmProgramSource {
            instrs,
            num_addrs,
            read_counts: counts,
            arena_schema: super::builder::ArenaSchema {
                lens: arena_lens.to_vec(),
            },
            public_len: 0,
        }
    }

    /// The verdicts, whole and in pieces, on the pieces after `mutate`,
    /// with a row cell changed when `row` names one (`(piece, chip, the
    /// piece's row, column, value)`).
    fn verdicts(
        &self,
        mutate: impl Fn(&mut Vec<SealedPiece>, &mut Vec<Vec<u64>>),
        row: Option<(usize, usize, usize, usize, u64)>,
    ) -> (Option<Kind>, Result<(), Refusal>) {
        let mut pieces = self.pieces.clone();
        let mut declared = self.declared.clone();
        mutate(&mut pieces, &mut declared);
        let source = Self::whole(&pieces, self.b3_lean, &self.arena_lens);
        // Each piece's start, from each piece's own select pass, as the
        // count pass predicts it and the pieces make it (a group's on its
        // own counts, the front's on every read of its cells): the frame
        // follows the pieces, so a decision of theirs that differs from the
        // whole program's is not hidden behind another start.
        let lean = self.b3_lean
            && source
                .instrs
                .iter()
                .any(|i| matches!(i, Instr::B3l(_) | Instr::B2l(_)));
        let mut front_counts = pieces.first().map(|p| p.reads.clone()).unwrap_or_default();
        for p in pieces.iter().skip(1) {
            for &(a, n) in &p.outside {
                if let Some(c) = front_counts.get_mut(a as usize) {
                    *c += n;
                }
            }
        }
        let mut starts = Vec::new();
        let mut start = PieceStart::default();
        let mut totals = [0usize; NUM_CHIPS];
        for (k, p) in pieces.iter().enumerate() {
            starts.push(start);
            let mut instrs = p.instrs.clone();
            if lean {
                let counts = if k == 0 { &front_counts } else { &p.reads };
                super::builder::one_output_selects(&mut instrs, |a| {
                    a.0.checked_sub(p.first_addr)
                        .and_then(|j| counts.get(j as usize))
                        .is_none_or(|&n| n == 0)
                });
            }
            for i in &instrs {
                let (c, n) = chip_rows_of(i);
                start.rows[c] += n;
                totals[c] += n;
                if matches!(i, Instr::CapTable(_)) {
                    start.cap_tables += 1;
                }
            }
        }
        let whole_row = row.map(|(p, c, r, col, v)| (c, starts[p].rows[c] + r, col, v));
        let whole = whole_verdict(source, whole_row);
        let rows = ProgramRows {
            greedy_lean_tail: false,
            lean_tail: None,
            real: totals,
            width: super::compiler::emit_rows(&[], 0, 0)
                .into_array()
                .map(|b| b.width),
        };
        let (tables, _, _) = table_rows(&rows, wlfm_chunk_log(), &ChipCuts::NONE);
        let counts: Vec<usize> = tables.iter().map(|t| t.width).collect();
        let num_vars: Vec<u8> = tables
            .iter()
            .map(|t| t.padded.trailing_zeros() as u8)
            .collect();
        let points = points_for(&num_vars, &counts, 9);
        let frame =
            LevelFrame::new(tables, &counts, &points, totals, self.b3_lean).expect("the frame");
        let run = || -> Result<(), Refusal> {
            let mut join = Joiner::new();
            if self.sink {
                join.require_sink();
            }
            for k in 1..pieces.len() {
                let out = consume(pieces[k].clone(), &starts[k], &frame, &declared[k], &[])?;
                join.add(out, &starts[k])?;
            }
            let num_addrs = pieces.last().map_or(0, |p| p.end_addr);
            join.finish(
                pieces[0].clone(),
                &starts[0],
                &frame,
                num_addrs,
                &self.arena_lens,
            )
            .map(|_| ())
        };
        let got = match row {
            Some((p, c, r, col, value)) => super::pieces::row_faults::with(
                RowFault {
                    first_addr: pieces[p].first_addr,
                    chip: c,
                    row: r,
                    col,
                    value,
                },
                run,
            ),
            None => run(),
        };
        (whole, got)
    }
}

/// One lean compression over two digest constants: what makes the select
/// pass apply.
fn one_compression(b: &mut super::builder::LfmBuilder) {
    use super::builder::{B3Block, B3Cv};
    let w0 = b.digest_const([FE::from(5u64); 4]).as_cell();
    let w1 = b.digest_const([FE::from(6u64); 4]).as_cell();
    b.b3_compress(B3Cv::Iv, B3Block::Felts([w0, w1]), 64, 11);
}

/// ★ The written set is taken after the one-output select pass, as the
/// whole validator takes it: a select's dropped output is unwritten. A
/// counted read of a dropped output (its count zeroed while a row of its
/// piece still reads it) is refused by both, as a read of an unwritten cell.
///
/// Honest, both admit. Across pieces, a counted read whose count the later
/// piece's builder lost is refused by both too (the pieces by the builder's
/// outside reads against the recount, before the join's integer balance,
/// which is the net behind them).
#[test]
fn a_dropped_select_output_is_unwritten_in_pieces_as_in_the_whole_program() {
    // A counted read of a dropped output (its count zeroed while a row of
    // its piece still reads it), and honest.
    let mut b = lean_builder();
    let arena = b.declare_arena(2);
    let mut hand = Hand::new(&b);
    let l = b.hint_word(arena, 0);
    let r = b.hint_word(arena, 1);
    let bit = b.bit_const(true);
    let (out_l, out_r) = b.select(bit, l, r);
    b.public(out_l);
    b.public(out_r);
    one_compression(&mut b);
    hand.cut(&mut b, &[]);
    let (whole, pieces) = hand.verdicts(|_, _| {}, None);
    assert_eq!(whole, None, "honest");
    assert!(pieces.is_ok(), "honest: {pieces:?}");
    let zeroed = |p: &mut Vec<SealedPiece>, _: &mut Vec<Vec<u64>>| {
        let k = (out_r.addr().0 - p[0].first_addr) as usize;
        p[0].reads[k] = 0;
    };
    let (whole, pieces) = hand.verdicts(zeroed, None);
    println!("HAND a counted read of a dropped output: whole {whole:?} · pieces {pieces:?}");
    assert_eq!(whole, Some(Kind::Read));
    assert!(
        matches!(pieces, Err(Refusal::Admission(LfmViolation::ReadOfUnwritten { addr })) if addr == out_r.addr().0),
        "{pieces:?}"
    );
    // Across pieces: the later read's count lost by its piece's builder.
    let mut b = lean_builder();
    let arena = b.declare_arena(2);
    let mut hand = Hand::new(&b);
    let l = b.hint_word(arena, 0);
    let r = b.hint_word(arena, 1);
    let bit = b.bit_const(true);
    let (out_l, out_r) = b.select(bit, l, r);
    b.public(out_l);
    one_compression(&mut b);
    hand.cut(&mut b, &[]);
    b.public(out_r);
    hand.cut(&mut b, &[]);
    let (whole, pieces) = hand.verdicts(|_, _| {}, None);
    assert!(
        whole.is_none() && pieces.is_ok(),
        "honest: {whole:?} {pieces:?}"
    );
    let lost_later = |p: &mut Vec<SealedPiece>, _: &mut Vec<Vec<u64>>| {
        let e = p[1]
            .outside
            .iter_mut()
            .find(|e| e.0 == out_r.addr().0)
            .expect("read");
        e.1 -= 1;
    };
    let (whole, pieces) = hand.verdicts(lost_later, None);
    println!("HAND a later read the builder lost: whole {whole:?} · pieces {pieces:?}");
    assert!(whole.is_some() && pieces.is_err(), "both refuse");
}

/// ★ The join's own fences, each made to fire (on the fixture, a piece's
/// output passed to the join altered as a broken piece checker would hand
/// it): a cell read across pieces whose whole count passes the program's
/// bound; a later read of a cell its piece left unwritten; and a declared
/// cell written by a select, refused by the piece.
#[test]
fn the_joins_fences_refuse_what_they_hold() {
    let f = fixture();
    let points = points_for(&f.num_vars, &f.counts, 13);
    let frame = f.frame(&points);
    let k = 1usize;
    let declared = f.parts.declared[k][0];
    let bound = frame.mult_bound;
    let over = f.run_tampered(
        &f.pieces,
        &f.starts,
        &f.parts.declared,
        &frame,
        &|p, out| {
            if p == k
                && let Some((_, value)) = out.declared.get_mut(&declared)
            {
                *value = bound;
            }
        },
    );
    println!("PIECES FENCE a cross-piece count over the bound: {over:?}");
    assert!(
        matches!(
            over,
            Err(Refusal::Admission(LfmViolation::MultOutOfRange {
                chip: "a cell read across pieces",
                ..
            }))
        ),
        "{over:?}"
    );
    let unwritten = f.run_tampered(
        &f.pieces,
        &f.starts,
        &f.parts.declared,
        &frame,
        &|p, out| {
            if p == k {
                let at = out.unwritten.partition_point(|&a| a < declared);
                out.unwritten.insert(at, declared);
            }
        },
    );
    println!("PIECES FENCE a later read of an unwritten cell: {unwritten:?}");
    assert!(
        matches!(unwritten, Err(Refusal::Admission(LfmViolation::ReadOfUnwritten { addr })) if addr == declared),
        "{unwritten:?}"
    );
    // A select's (or one-output select's) output of piece k declared.
    let select_out = f.parts.source.instrs[f.parts.raw[..k].iter().map(Vec::len).sum::<usize>()..]
        .iter()
        .take(f.parts.raw[k].len())
        .find_map(|i| match i {
            Instr::Select { out_l, .. } => Some(out_l.0),
            Instr::Mux { out, .. } => Some(out.0),
            _ => None,
        })
        .expect("a select in the first group");
    let mut declared_sel = f.parts.declared.clone();
    declared_sel[k].push(select_out);
    let by_select = f.run(&f.pieces, &f.starts, &declared_sel, &frame);
    println!("PIECES FENCE a declared cell written by a select: {by_select:?}");
    assert!(
        matches!(&by_select, Err(Refusal::Piece(why)) if why.contains("written by a select")),
        "{by_select:?}"
    );
}

/// ★ The front's select pass is decided from every read of its cells, the
/// later pieces' included: a front select whose one read output only a
/// later piece reads becomes the same one-output select in pieces as in
/// the whole program (from the front's own count it would stay a select,
/// and the rows would not be the whole program's).
#[test]
fn the_fronts_select_pass_is_decided_from_its_whole_count() {
    let mut b = lean_builder();
    let arena = b.declare_arena(2);
    let mut hand = Hand::new(&b);
    let l = b.hint_word(arena, 0);
    let r = b.hint_word(arena, 1);
    let bit = b.bit_const(false);
    let (_, out_r) = b.select(bit, l, r);
    one_compression(&mut b);
    hand.cut(&mut b, &[]);
    b.public(out_r);
    hand.cut(&mut b, &[]);
    assert_eq!(
        hand.pieces[0]
            .reads
            .get((out_r.addr().0 - hand.pieces[0].first_addr) as usize),
        Some(&0),
        "the front itself never reads the kept output"
    );
    let whole = Hand::whole(&hand.pieces, hand.b3_lean, &hand.arena_lens);
    assert!(
        whole
            .instrs
            .iter()
            .any(|i| matches!(i, Instr::Mux { out, .. } if *out == out_r.addr())),
        "the whole program keeps out_r as a one-output select"
    );
    let (whole, pieces) = hand.verdicts(|_, _| {}, None);
    assert_eq!(whole, None);
    assert!(pieces.is_ok(), "{pieces:?}");
}

/// ★ The checks no level-1 fixture carries, on hand-built pieces against
/// `validate` on the whole program: cap tables in two pieces (honest, a
/// tag skipped at the boundary, a tag changed in the rows). Each refused in
/// pieces as whole, by the same kind of check.
#[test]
fn the_checks_no_fixture_carries_refuse_in_pieces_as_whole() {
    use super::instr::Instr;
    // Cap tables, one a piece.
    let mut b = lean_builder();
    let arena = b.declare_arena(4);
    let mut hand = Hand::new(&b);
    let n: Vec<super::builder::Cell> = (0..4).map(|i| b.hint_word(arena, i)).collect();
    let _ = b.cap_table(&n[..2]);
    one_compression(&mut b);
    hand.cut(&mut b, &[]);
    let _ = b.cap_table(&n[2..]);
    hand.cut(&mut b, &[]);
    let (whole, pieces) = hand.verdicts(|_, _| {}, None);
    println!("HAND cap tables in two pieces: whole {whole:?} · pieces {pieces:?}");
    assert!(whole.is_none() && pieces.is_ok(), "honest");
    let skipped = |p: &mut Vec<SealedPiece>, _: &mut Vec<Vec<u64>>| {
        for i in &mut p[1].instrs {
            if let Instr::CapTable(t) = i {
                t.tag += 1;
            }
        }
    };
    let (whole, pieces) = hand.verdicts(skipped, None);
    println!("HAND a cap tag skipped at the boundary: whole {whole:?} · pieces {pieces:?}");
    assert_eq!(whole, Some(Kind::Rows));
    assert_eq!(
        pieces.as_ref().err().map(kind_of),
        Some(Kind::Rows),
        "{pieces:?}"
    );
    let (whole, pieces) = hand.verdicts(
        |_, _| {},
        Some((1, chip::CAP, 0, super::layout::cap::TAG, 0)),
    );
    println!("HAND a cap tag changed in a later piece's rows: whole {whole:?} · pieces {pieces:?}");
    assert_eq!(whole, Some(Kind::Rows));
    assert_eq!(
        pieces.as_ref().err().map(kind_of),
        Some(Kind::Rows),
        "{pieces:?}"
    );
}

/// ★ F4(b) and F2: premise (Z) of witness multiplicities where the verifier joins level 1
/// (`Joiner::require_sink`), on hand-built pieces (two hint words, each published by its own
/// piece).
/// - A front that writes address 0 (a builder that reserved no sink) is refused under the rule,
///   by its text. MUTATION: the same front joined without the rule is admitted, so the refusal is
///   the rule's and no other check holds it.
/// - A sink-reserving builder's honest pieces are admitted under the rule.
/// - Under the sink, a read of address 0, by the front or by a later piece, is refused as a read
///   of an unwritten cell.
#[test]
fn the_join_holds_the_sink_unwritten_and_unread() {
    use super::builder::Cell;
    // `read_sink`: the piece (0 the front, 1 the later piece) that also publishes address 0.
    let hand_of = |sink: bool, read_sink: Option<usize>| -> Hand {
        let mut b = lean_builder();
        if sink {
            b = b.with_witness_mult();
        }
        let arena = b.declare_arena(2);
        let mut hand = Hand::new(&b);
        let l = b.hint_word(arena, 0);
        let r = b.hint_word(arena, 1);
        assert_eq!(
            l.addr().0,
            u64::from(sink),
            "the first cell, past the sink if any"
        );
        b.public(l);
        if read_sink == Some(0) {
            b.public(Cell(Addr(0)));
        }
        hand.cut(&mut b, &[]);
        b.public(r);
        if read_sink == Some(1) {
            b.public(Cell(Addr(0)));
        }
        hand.cut(&mut b, &[]);
        hand.sink = sink;
        hand
    };
    // A front that writes address 0, under the rule and (the mutation) without it.
    let mut hand = hand_of(false, None);
    hand.sink = true;
    let (whole, written) = hand.verdicts(|_, _| {}, None);
    println!(
        "SINK a front that writes address 0, under the rule: whole {whole:?} · pieces {written:?}"
    );
    assert!(
        matches!(&written, Err(Refusal::Piece(why))
            if why.contains("witness multiplicities: the front writes address 0, the sink")),
        "{written:?}"
    );
    hand.sink = false;
    let (whole, unruled) = hand.verdicts(|_, _| {}, None);
    println!("SINK the same front without the rule: whole {whole:?} · pieces {unruled:?}");
    assert!(
        whole.is_none() && unruled.is_ok(),
        "without the rule the front is admitted: {unruled:?}"
    );
    // A sink-reserving builder, honest.
    let (whole, honest) = hand_of(true, None).verdicts(|_, _| {}, None);
    println!("SINK the sink reserved, honest: whole {whole:?} · pieces {honest:?}");
    assert!(whole.is_none() && honest.is_ok(), "{honest:?}");
    // A read of the sink, by the front and by a later piece.
    for k in [0usize, 1] {
        let (whole, read) = hand_of(true, Some(k)).verdicts(|_, _| {}, None);
        println!("SINK a read of address 0 by piece {k}: whole {whole:?} · pieces {read:?}");
        assert!(
            matches!(
                read,
                Err(Refusal::Admission(LfmViolation::ReadOfUnwritten {
                    addr: 0
                }))
            ),
            "piece {k}: {read:?}"
        );
    }
}

/// The two emitter properties the pieces' new rules rest on, on `plan`'s
/// level 1, each failing with its name:
/// - "a part counted alone has the count it has in the program": the count
///   pass's prediction (each part's first address, start and rows, the
///   totals) is the whole program's, cut at its parts;
/// - "a later part reads only front cells, constants and declared bus
///   fractions": every read a part makes below its addresses is of a front
///   cell, of an earlier part's constant, or of a cell that part declared.
fn check_emitter_properties(plan: &WhirBlockPlan, fixture: &str) -> bool {
    const COUNTED: &str = "a part counted alone has the count it has in the program";
    const READS: &str = "a later part reads only front cells, constants and declared bus fractions";
    let parts = parts_of(plan);
    let program = compile(LfmProgramSource {
        instrs: parts.source.instrs.clone(),
        num_addrs: parts.source.num_addrs,
        read_counts: parts.source.read_counts.clone(),
        arena_schema: parts.source.arena_schema.clone(),
        public_len: parts.source.public_len,
    });
    let pieces = split(&parts.raw, &parts.ends);
    let starts = starts_of(&program, &parts.raw);
    let counts = plan.count_closed_block_parts(1).expect("the count pass");
    let predicted = super::pieces::plan_pieces(&counts, parts.b3_lean).expect("the plan");
    let firsts: Vec<u64> = pieces.iter().map(|p| p.first_addr).collect();
    let rows = ProgramRows::of(&program);
    assert!(
        predicted.first_addrs == firsts
            && predicted.starts == starts
            && predicted.totals == rows.real
            && predicted.num_addrs == program.num_addrs,
        "{fixture}: PROPERTY {COUNTED}: predicted {:?} / {:?} / {:?}, the program {:?} / {:?} / {:?}",
        predicted.first_addrs,
        predicted.totals,
        predicted.num_addrs,
        firsts,
        rows.real,
        program.num_addrs
    );
    let front_end = pieces[0].end_addr;
    for (k, piece) in pieces.iter().enumerate().skip(1) {
        for &(a, _) in &piece.outside {
            if a < front_end {
                continue;
            }
            let owner = pieces
                .iter()
                .position(|p| (p.first_addr..p.end_addr).contains(&a))
                .expect("an owner");
            let is_const = pieces[owner]
                .instrs
                .iter()
                .any(|i| matches!(i, Instr::Const { out, .. } if out.0 == a));
            assert!(
                is_const || parts.declared[owner].contains(&a),
                "{fixture}: PROPERTY {READS}: part {k} reads cell {a} of part {owner}"
            );
        }
    }
    let mutated = check_parts_alone(
        plan,
        fixture,
        &counts,
        &predicted,
        &pieces,
        &parts.declared,
        &parts.source.arena_schema.lens,
    );
    println!(
        "EMITTER PROPERTIES {fixture}: {} parts, {} addresses: all three hold",
        pieces.len(),
        program.num_addrs
    );
    mutated
}

/// The fold pass's parts emitted alone: each later part on a builder of its
/// own where the count places it (`emit_part_alone`: its first address,
/// cap tables, arena position and the constants each earlier part made,
/// `const_seats`) is the one builder's piece exactly (the same
/// instructions, addresses and reads), holds the constants the count placed
/// in it (`check_seats`), and the tail ends at the program's addresses and
/// arena lengths. Mutant: a builder that takes one earlier constant fewer
/// makes it again, and `check_seats` refuses the piece.
fn check_parts_alone(
    plan: &WhirBlockPlan,
    fixture: &str,
    counts: &super::pieces::ClosedCounts,
    predicted: &super::pieces::PiecesPlan,
    whole: &[SealedPiece],
    declared: &[Vec<u64>],
    arena_lens: &[u32],
) -> bool {
    use super::whir_block::{PartAlone, PartsOf};
    const ALONE: &str = "a part emitted alone where the count places it is the one builder's piece";
    let seats = super::pieces::const_seats(counts, predicted).expect("the seats");
    let taken: Vec<([u64; 4], u64)> = seats.iter().flatten().copied().collect();
    let mut ends = vec![0usize];
    for s in &seats {
        ends.push(ends.last().copied().unwrap_or(0) + s.len());
    }
    let same = |k: usize, piece: &SealedPiece| {
        let w = &whole[k];
        assert!(
            (piece.first_addr, piece.end_addr) == (w.first_addr, w.end_addr)
                && format!("{:?}", piece.instrs) == format!("{:?}", w.instrs)
                && piece.reads == w.reads
                && piece.outside == w.outside,
            "{fixture}: PROPERTY {ALONE}: part {k} differs"
        );
        // The front's constants are made on every part's builder: it lists
        // none.
        if k > 0 {
            super::pieces::check_seats(piece, &seats[k])
                .unwrap_or_else(|r| panic!("{fixture}: part {k}'s constants: {}", r.text()));
        }
    };
    let (front, mut at) = plan
        .emit_front_alone(PartsOf::Closed)
        .expect("the front alone");
    same(0, &front);
    let groups = plan.partition().leaf(0).to_vec();
    let mut outputs = Vec::new();
    let mut mutated = false;
    for (i, &g) in groups.iter().enumerate() {
        let k = i + 1;
        let alone = plan
            .emit_part_alone(
                PartsOf::Closed,
                PartAlone::Group(g),
                &front,
                predicted.first_addrs[k],
                predicted.starts[k].cap_tables,
                &taken[..ends[k]],
                at,
                None,
            )
            .expect("a group alone");
        same(k, &alone.piece);
        let cells: Vec<u64> = alone
            .outputs
            .iter()
            .flat_map(|(p, q)| [p.addr().0, q.addr().0])
            .collect();
        assert_eq!(cells, declared[k], "{fixture}: part {k}'s bus fractions");
        // The mutant, on the first group that reads an earlier group's
        // constant: its builder short of that constant makes it itself.
        let read = taken[..ends[k]]
            .iter()
            .position(|(_, a)| whole[k].outside.iter().any(|(r, _)| r == a));
        if let Some(j) = read
            && !mutated
        {
            mutated = true;
            let mut short = taken[..ends[k]].to_vec();
            short.remove(j);
            let short = plan
                .emit_part_alone(
                    PartsOf::Closed,
                    PartAlone::Group(g),
                    &front,
                    predicted.first_addrs[k],
                    predicted.starts[k].cap_tables,
                    &short,
                    at,
                    None,
                )
                .expect("a group alone, short of a constant");
            let refused = super::pieces::check_seats(&short.piece, &seats[k])
                .expect_err("a part that makes an earlier part's constant is refused");
            println!("PARTS ALONE {fixture} mutant: {}", refused.text());
        }
        at += counts.groups[i].arena_words;
        outputs.extend(alone.outputs);
    }
    let k = groups.len() + 1;
    let tail = plan
        .emit_part_alone(
            PartsOf::Closed,
            PartAlone::Tail(&outputs),
            &front,
            predicted.first_addrs[k],
            predicted.starts[k].cap_tables,
            &taken[..ends[k]],
            at,
            None,
        )
        .expect("the tail alone");
    same(k, &tail.piece);
    assert_eq!(
        tail.num_addrs, predicted.num_addrs,
        "{fixture}: the addresses"
    );
    assert_eq!(tail.arena_lens, arena_lens, "{fixture}: the arena's length");
    println!(
        "PARTS ALONE {fixture}: {} parts, mutant run: {mutated}",
        k + 1
    );
    mutated
}

/// ★ The emitter properties behind the pieces' rules (that honest files
/// are still accepted rests on them), on two default-format statements:
/// the pinned level-1 program's (every word chip, a local group), the small
/// word block's, and a block of several groups (where later groups read
/// earlier groups' constants).
#[test]
fn the_emitters_count_alone_and_read_only_what_they_declare() {
    check_emitter_properties(
        &super::whir_block::words_tests::default_level_1_fixture_plan(),
        "the pinned level-1 fixture (word chips)",
    );
    check_emitter_properties(
        &super::whir_block::words_tests::small_words_default_plan(),
        "the small word block",
    );
    let several = super::whir_block::words_tests::several_groups_default_plan();
    assert!(several.num_groups() >= 3, "{} groups", several.num_groups());
    check_emitter_properties(&several, "a block of several groups");
    // The parts-alone mutant needs a later group that reads an earlier group's constant: under
    // today's leaf's uniform literal form the release list puts those in the front, so the
    // mutant runs on the same block with today's interned literals.
    let mut interned = super::whir_block::words_tests::several_groups_default_plan();
    interned.interned_literals_for_test = true;
    assert!(
        check_emitter_properties(&interned, "a block of several groups, interned literals"),
        "a later group reads an earlier group's constant: the parts-alone mutant runs"
    );
}

/// ★ Check 9 ranges a bit decomposition's halves' multiplicities (each of
/// the two): a half's
/// count raised past the program's bound in the committed rows alone (the
/// instruction list untouched, so check 4's recount agrees) is refused by
/// the range check, the only check that reads it, whole and in pieces.
#[test]
fn a_halfs_multiplicity_past_the_bound_is_refused_by_the_range_check() {
    let f = fixture();
    // A bit decomposition with halves in the first group, and its row in
    // the piece.
    let k = 1usize;
    let local = f.pieces[k]
        .instrs
        .iter()
        .filter(|i| matches!(i, Instr::BitDec { .. }))
        .position(|i| {
            matches!(
                i,
                Instr::BitDec {
                    halves: Some(_),
                    ..
                }
            )
        })
        .expect("a bit decomposition with halves in the first group");
    for col in [
        super::layout::bitdec::HALF0_MULT,
        super::layout::bitdec::HALF1_MULT,
    ] {
        let mut program = compile(LfmProgramSource {
            instrs: f.parts.source.instrs.clone(),
            num_addrs: f.parts.source.num_addrs,
            read_counts: f.parts.source.read_counts.clone(),
            arena_schema: f.parts.source.arena_schema.clone(),
            public_len: f.parts.source.public_len,
        });
        let row = f.starts[k].rows[chip::BITDEC] + local;
        let w = program.groups.bitdec.width;
        program.groups.bitdec.data[row * w + col] = FE::from(1u64 << 32);
        let whole = validate(&program);
        println!("HALVES whole: {whole:?}");
        assert!(
            matches!(whole, Err(LfmViolation::MultOutOfRange { chip: "LFM_BITDEC", col: c, .. }) if c == col),
            "{whole:?}"
        );
        let points = points_for(&f.num_vars, &f.counts, 17);
        let frame = f.frame(&points);
        let pieces = super::pieces::row_faults::with(
            RowFault {
                first_addr: f.pieces[k].first_addr,
                chip: chip::BITDEC,
                row: local,
                col,
                value: 1 << 32,
            },
            || f.run(&f.pieces, &f.starts, &f.parts.declared, &frame),
        );
        println!("HALVES pieces: {pieces:?}");
        assert!(
            matches!(pieces, Err(Refusal::Admission(LfmViolation::MultOutOfRange { chip: "LFM_BITDEC", col: c, .. })) if c == col),
            "{pieces:?}"
        );
    }
}

/// ★ Check 1 holds a select's outputs to "written once, inside the piece"
/// as emitted, before the one-output select pass (which a piece decides
/// on its own counts, the whole program on every count): the frame built
/// from the pieces' own pass, as the count pass predicts it, so the
/// pieces' decision is what is tested.
/// - A constant and a select's output on one address, the output read
///   only by a later piece: the piece's pass would drop that output (its
///   own count is zero) and see one write; refused as a write twice, whole
///   as in pieces.
/// - A select's output set to a written and read address of another piece:
///   refused, in pieces as a write outside the piece, whole as a write twice.
#[test]
fn a_selects_output_is_held_to_written_once_as_emitted() {
    // (a) A constant and a select's output on one address.
    let mut b = lean_builder();
    let arena = b.declare_arena(2);
    let mut hand = Hand::new(&b);
    one_compression(&mut b);
    hand.cut(&mut b, &[]);
    let l = b.hint_word(arena, 0);
    let r = b.hint_word(arena, 1);
    let bit = b.bit_const(true);
    let x = b.felt_const(FE::from(77u64)).as_cell();
    let (_, out_r) = b.select(bit, l, r);
    b.public(out_r);
    hand.cut(&mut b, &[]);
    b.public(x);
    hand.cut(&mut b, &[]);
    let (whole, pieces) = hand.verdicts(|_, _| {}, None);
    assert!(
        whole.is_none() && pieces.is_ok(),
        "honest: {whole:?} {pieces:?}"
    );
    let onto_const = |p: &mut Vec<SealedPiece>, _: &mut Vec<Vec<u64>>| {
        for i in &mut p[1].instrs {
            if let Instr::Select { out_l, .. } = i {
                *out_l = x.addr();
            }
        }
    };
    let (whole, pieces) = hand.verdicts(onto_const, None);
    println!(
        "HAND a constant and a select's output on one address: whole {whole:?} · pieces {pieces:?}"
    );
    assert_eq!(whole, Some(Kind::Write));
    assert!(
        matches!(pieces, Err(Refusal::Admission(LfmViolation::DoubleWrite { addr })) if addr == x.addr().0),
        "{pieces:?}"
    );

    // (b) A select's output on a written and read cell of another piece.
    let mut b = lean_builder();
    let arena = b.declare_arena(3);
    let mut hand = Hand::new(&b);
    let z = b.hint_word(arena, 2);
    b.public(z);
    one_compression(&mut b);
    hand.cut(&mut b, &[]);
    let l = b.hint_word(arena, 0);
    let r = b.hint_word(arena, 1);
    let bit = b.bit_const(true);
    let (out_l, _) = b.select(bit, l, r);
    b.public(out_l);
    hand.cut(&mut b, &[]);
    let (whole, pieces) = hand.verdicts(|_, _| {}, None);
    assert!(
        whole.is_none() && pieces.is_ok(),
        "honest: {whole:?} {pieces:?}"
    );
    let onto_other = |p: &mut Vec<SealedPiece>, _: &mut Vec<Vec<u64>>| {
        for i in &mut p[1].instrs {
            if let Instr::Select { out_r, .. } = i {
                *out_r = z.addr();
            }
        }
    };
    let (whole, pieces) = hand.verdicts(onto_other, None);
    println!("HAND a select's output on another piece's cell: whole {whole:?} · pieces {pieces:?}");
    assert_eq!(whole, Some(Kind::Write));
    assert!(
        matches!(&pieces, Err(Refusal::Piece(why)) if why.contains("a write of address")),
        "{pieces:?}"
    );
}

/// A builder's program-shape setters keep their rule after a seal: once
/// anything was emitted, sealed or not, each refuses (an assert: a caller's
/// bug, never input).
#[test]
fn a_sealed_builder_refuses_a_program_shape_change() {
    let sealed = || {
        let mut b = lean_builder();
        one_compression(&mut b);
        drop(b.seal());
        assert!(b.instrs().is_empty(), "the seal took every instruction");
        b
    };
    let refused = |f: fn(super::builder::LfmBuilder)| {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(sealed())))
            .err()
            .and_then(|p| p.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_default()
    };
    let hash = refused(|b| {
        let _ = b.with_wrap_hash(super::edsl::WrapHash::Blake3);
    });
    let lean = refused(|b| {
        let _ = b.with_b3_lean(true);
    });
    let cap = refused(|b| {
        let _ = b.with_cap_mux(super::merkle_cap::CapMux::Packed);
    });
    assert!(hash.contains("the wrap hash is program shape"), "{hash:?}");
    assert!(
        lean.contains("the lean tables are program shape"),
        "{lean:?}"
    );
    assert!(cap.contains("the cap check is program shape"), "{cap:?}");
}

/// ★ The pieces' shape cuts each lean family as the build does: one cut
/// ([`super::b3l_tables::B3lShape::cut`]). On programs whose lean rows sit
/// on both sides of the tail's 2^12 in more than one family (round rows
/// and one-output selects above it, heads below; then everything below,
/// then heads above too), the shape from the row counts is the program's.
#[test]
fn the_lean_shape_from_row_counts_is_the_programs() {
    use super::b3l_tables::B3lShape;
    for (compressions, selects) in [(700usize, 5000usize), (100, 300), (5000, 4100)] {
        let mut b = lean_builder();
        let arena = b.declare_arena(2);
        let l = b.hint_word(arena, 0);
        let r = b.hint_word(arena, 1);
        let bit = b.bit_const(true);
        for _ in 0..selects {
            let (out_l, _) = b.select(bit, l, r);
            b.public(out_l);
        }
        for _ in 0..compressions {
            one_compression(&mut b);
        }
        let program = compile(b.finish());
        let g = &program.groups;
        assert_eq!(g.b3l.real_rows, compressions);
        assert_eq!(g.mux.real_rows, selects);
        let whole = B3lShape::of_program(&program);
        let rows = B3lShape::of_rows(
            g.b3l.real_rows,
            g.mux.real_rows,
            g.cap.real_rows,
            g.cap_read.real_rows,
        );
        println!("LEAN SHAPE {compressions} compressions, {selects} selects: {whole:?}");
        assert_eq!(
            rows, whole,
            "{compressions} compressions, {selects} selects"
        );
        // And the shape's tables are the build's (prepare_wlfm_built checks
        // its groups against the shape from the rows, row ranges included).
        let (tables, _, b3l) = table_rows(
            &ProgramRows::of(&program),
            wlfm_chunk_log(),
            &ChipCuts::NONE,
        );
        assert_eq!(b3l, whole);
        assert!(!tables.is_empty());
    }
}

/// ★ The count pass counted a chunk at a time (its builders sealing and
/// dropping what they emitted every few instructions) is the count pass
/// over each part held whole: every part's addresses, rows by chip,
/// constants in first-use order, one-output selects, cap tables, arena
/// words, bus fractions and reads of the front's cells, so the
/// same first addresses and starts; on the three default-format fixtures,
/// at chunks of 64 k, 1,000, 7 and 1 instructions (at 1, every read is a
/// later chunk's), on one and four threads. Each fixture has a group with a
/// one-output select, a part reading the front and a part with constants of
/// its own, and no builder holds more than a chunk, the tail's included.
/// The cap tables, which no default-format program has, are [`a_hand_built_part_counted_a_chunk_at_a_time_is_its_held_count`]'s.
#[test]
fn the_count_pass_counted_a_chunk_at_a_time_is_the_whole_count() {
    use super::whir_block::words_tests::{
        default_level_1_fixture_plan, several_groups_default_plan, small_words_default_plan,
    };
    // Today's leaf closes its constant pool after the release constants: no part of the three
    // default fixtures makes a constant of its own, so the pinned fixture with interned literals
    // covers a part that does.
    let mut interned = default_level_1_fixture_plan();
    interned.interned_literals_for_test = true;
    for (name, plan) in [
        ("the pinned level-1 fixture", default_level_1_fixture_plan()),
        ("the small word block", small_words_default_plan()),
        ("a block of several groups", several_groups_default_plan()),
        ("the pinned level-1 fixture, interned literals", interned),
    ] {
        let whole = plan
            .count_closed_block_parts_chunked(1, None)
            .expect("held whole");
        let parts: Vec<&super::pieces::PartCount> =
            whole.groups.iter().chain([&whole.tail]).collect();
        assert!(
            whole.groups.iter().any(|g| g.one_output_selects > 0),
            "{name}: a group with a one-output select"
        );
        assert!(
            parts.iter().any(|p| p.front_reads.iter().any(|&n| n > 0)),
            "{name}: a part reading the front"
        );
        assert_eq!(
            parts.iter().any(|p| !p.consts.is_empty()),
            plan.interned_literals_for_test,
            "{name}: a part with constants of its own iff the literals are interned"
        );
        let b3_lean = plan.closed_block_builder().b3_lean();
        let planned = super::pieces::plan_pieces(&whole, b3_lean).expect("the plan");
        for chunk in [1usize << 16, 1000, 7, 1] {
            for workers in [1usize, 4] {
                let chunked = plan
                    .count_closed_block_parts_chunked(workers, Some(chunk))
                    .expect("chunked");
                assert_eq!(
                    chunked.parts(),
                    whole.parts(),
                    "{name}: chunks of {chunk}, {workers} threads"
                );
                assert_eq!(
                    super::pieces::plan_pieces(&chunked, b3_lean).expect("the plan"),
                    planned,
                    "{name}: the same starts"
                );
                assert!(
                    chunked.stats.iter().all(|s| s.instrs <= chunk) && chunked.tail_held <= chunk,
                    "{name}: a builder held at most a chunk of {chunk}"
                );
                if chunk <= 1000 {
                    assert!(
                        chunked.stats.iter().any(|s| s.instrs == chunk),
                        "{name}: a group's builder held a whole chunk of {chunk}"
                    );
                }
            }
        }
    }
}

/// A front for the hand-built part: four hint felts, four hint words, the
/// constant 5 and a bit, then its end address.
fn hand_front(
    b: &mut super::builder::LfmBuilder,
) -> (
    [super::builder::Felt; 4],
    [super::builder::Cell; 4],
    super::builder::Bit,
    u64,
) {
    let arena = b.declare_arena(8);
    let felts = core::array::from_fn(|i| b.hint_felt(arena, i as u32));
    let words = core::array::from_fn(|i| b.hint_word(arena, 4 + i as u32));
    let five = b.felt_const(FE::from(5u64));
    b.public(five.as_cell());
    let bit = b.bit_const(true);
    (felts, words, bit, b.next_addr())
}

/// The hand-built part: the front's constant reused and a constant of its
/// own used twice; selects with no output read, one read at once, one read
/// chunks later, both read later; two cap tables and their reads; reads of
/// the front's cells throughout.
fn hand_part(
    b: &mut super::builder::LfmBuilder,
    (f, w, bit): (
        [super::builder::Felt; 4],
        [super::builder::Cell; 4],
        super::builder::Bit,
    ),
) {
    let five = b.felt_const(FE::from(5u64));
    let seven = b.felt_const(FE::from(7u64));
    let t = b.add(f[0], five);
    let u = b.mul(t, seven);
    let seven_again = b.felt_const(FE::from(7u64));
    let mut v = b.add(u, seven_again);
    let _unread = b.select(bit, w[0], w[1]);
    let read_now = b.select(bit, w[1], w[2]);
    b.public(read_now.0);
    let both_later = b.select(bit, w[2], w[3]);
    let one_later = b.select(bit, w[0], w[3]);
    for _ in 0..6 {
        v = b.add(v, f[1]);
    }
    let cap = b.cap_table(&[w[0], w[1]]);
    let cap_later = b.cap_table(&[w[2], w[3], both_later.0, both_later.1]);
    let r1 = b.cap_read_at(cap, f[2]);
    let r2 = b.cap_read_at(cap_later, f[3]);
    b.public(r1);
    b.public(r2);
    b.public(one_later.1);
    b.public(v.as_cell());
    let both_now = b.select(bit, r1, r2);
    b.public(both_now.0);
    b.public(both_now.1);
}

/// ★ A hand-built part (cap tables, constants reused
/// across the front and within the part, selects with no, one and both
/// outputs read, at once or chunks later, reads of the front) counted a
/// chunk at a time is its count held whole, at every chunk size from one
/// instruction to more than the part; the largest chunk is the chunk size
/// or the part.
#[test]
fn a_hand_built_part_counted_a_chunk_at_a_time_is_its_held_count() {
    let mut b = lean_builder();
    let (f, w, bit, front_end) = hand_front(&mut b);
    let (from, from_addr) = (b.instrs().len(), b.next_addr());
    let before = b.read_counts().to_vec();
    hand_part(&mut b, (f, w, bit));
    let held = super::whir_block::held_part_count(&b, from, from_addr, &before, 3, 2);
    let len = b.instrs().len() - from;
    assert_eq!(held.cap_tables, 2);
    assert_eq!(held.consts.len(), 1, "seven, once");
    assert_eq!(held.one_output_selects, 2);
    assert!(held.front_reads.iter().any(|&n| n > 0));
    assert_eq!(held.front_reads.len() as u64, front_end);
    for every in 1..=len + 1 {
        let mut b = lean_builder();
        let (f, w, bit, end) = hand_front(&mut b);
        b.count_from_here(every, end);
        hand_part(&mut b, (f, w, bit));
        let (count, largest) = b.finish_counting().expect("a counter").finish(3, 2);
        assert_eq!(count, held, "chunks of {every}");
        assert_eq!(largest, every.min(len), "chunks of {every}");
    }
}

/// A builder counts one part: a second counter is refused.
#[test]
#[should_panic(expected = "its counter is set once")]
fn a_builder_takes_one_counter() {
    let mut b = lean_builder();
    b.count_from_here(4, 0);
    b.count_from_here(4, 0);
}

/// A counting builder is never finished as a program, even before its
/// first chunk.
#[test]
#[should_panic(expected = "hands its part over by its counter")]
fn a_counting_builder_is_not_finished() {
    let mut b = lean_builder();
    b.count_from_here(4, 0);
    drop(b.finish());
}

/// ★ A later part emitted alone from a wrong seed, through the fold pass's
/// own steps (`emit_part_alone`'s `resume_at`, `check_seats`,
/// `MadeConsts::check_seeds` against what the earlier parts made, then the
/// pieces' checks and the join with the other honest pieces): a seed with
/// another seeded constant's value, a seed with a value no constant has, a
/// seed at another seeded constant's address, an opening-part constant
/// seeded at another constant's address, and a seed pointing at an
/// opening-part constant's address. Each is refused by the step named for
/// it, and the honest seeds give the whole program's columns. Without
/// `check_seeds` the two seeds at another address are admitted with other
/// columns: the check is what refuses them.
#[test]
fn a_part_emitted_alone_from_a_wrong_seed_is_refused() {
    use super::whir_block::{PartAlone, PartsOf};
    let plan = interned_fixture_plan();
    let f = fixture_of(&plan);
    // The fixture's own plan (ungoverned, as `fixture` derives it, with today's interned
    // literals): its whole columns are the reference the honest seeds are held to.
    let counts = plan.count_closed_block_parts(1).expect("the count pass");
    let predicted = super::pieces::plan_pieces(&counts, f.parts.b3_lean).expect("the plan");
    let seats = super::pieces::const_seats(&counts, &predicted).expect("the seats");
    let taken: Vec<([u64; 4], u64)> = seats.iter().flatten().copied().collect();
    let mut ends = vec![0usize];
    for s in &seats {
        ends.push(ends.last().copied().unwrap_or(0) + s.len());
    }
    let points = points_for(&f.num_vars, &f.counts, 13);
    let frame = f.frame(&points);
    let pieces = &f.pieces;
    let groups = plan.partition().leaf(0).to_vec();
    let (front, front_at) = plan
        .emit_front_alone(PartsOf::Closed)
        .expect("the front alone");
    // The first later part (a group or the tail) that reads a constant an
    // earlier group made (a seed), and that seed.
    let (k, j) = (2..=groups.len() + 1)
        .find_map(|k| {
            taken[..ends[k]]
                .iter()
                .position(|(_, a)| pieces[k].outside.iter().any(|(r, _)| r == a))
                .map(|j| (k, j))
        })
        .expect("a part reading an earlier group's constant");
    let seeds = taken[..ends[k]].to_vec();
    let at = front_at
        + counts.groups[..(k - 1).min(groups.len())]
            .iter()
            .map(|c| c.arena_words)
            .sum::<u32>();
    // The groups' bus fractions, each group emitted alone from its honest
    // seeds: what the tail reads.
    let mut outputs = Vec::new();
    let mut group_at = front_at;
    for (i, &g) in groups.iter().enumerate() {
        let alone = plan
            .emit_part_alone(
                PartsOf::Closed,
                PartAlone::Group(g),
                &front,
                predicted.first_addrs[i + 1],
                predicted.starts[i + 1].cap_tables,
                &taken[..ends[i + 1]],
                group_at,
                None,
            )
            .expect("a group alone");
        group_at += counts.groups[i].arena_words;
        outputs.extend(alone.outputs);
    }
    // An opening-part constant the part reads (else the front's first).
    let front_const = |a: u64| {
        pieces[0].instrs.iter().find_map(|i| match i {
            Instr::Const { out, value, .. } if out.0 == a => Some(key_of(value)),
            _ => None,
        })
    };
    let (front_addr, front_value) = pieces[k]
        .outside
        .iter()
        .find_map(|&(a, _)| front_const(a).map(|v| (a, v)))
        .or_else(|| {
            pieces[0].instrs.iter().find_map(|i| match i {
                Instr::Const { out, value, .. } => Some((out.0, key_of(value))),
                _ => None,
            })
        })
        .expect("an opening-part constant");
    println!(
        "PIECES RULE target: part {k} of {} (the tail is {}), seed {j} of {}; opening-part \
         constant at {front_addr} read by it: {}",
        pieces.len(),
        groups.len() + 1,
        seeds.len(),
        pieces[k].outside.iter().any(|&(a, _)| a == front_addr)
    );
    let other = (j + 1) % seeds.len();
    assert_ne!(other, j, "two seeds");
    // The fold pass's steps on group `k` emitted alone from `seeds`.
    let mut made = super::pieces::MadeConsts::default();
    for (p, piece) in pieces.iter().enumerate().take(k) {
        made.add(p, &super::pieces::made_of(piece))
            .expect("the honest parts make each constant once");
    }
    assert!(
        made.check_seeds(k, &seeds[j..=j]).is_err(),
        "the right address and value with a different owner are refused"
    );
    let attempt = |seeds: &[([u64; 4], u64)], seed_check: bool| -> Result<Vec<Vec<FEE>>, String> {
        let alone = plan
            .emit_part_alone(
                PartsOf::Closed,
                match groups.get(k - 1) {
                    Some(&g) => PartAlone::Group(g),
                    None => PartAlone::Tail(&outputs),
                },
                &front,
                predicted.first_addrs[k],
                predicted.starts[k].cap_tables,
                seeds,
                at,
                None,
            )
            .map_err(|e| format!("resume_at or the emission: {e}"))?;
        super::pieces::check_seats(&alone.piece, &seats[k])
            .map_err(|r| format!("check_seats: {}", r.text()))?;
        if seed_check {
            for (owner, range) in ends[..=k].windows(2).enumerate() {
                made.check_seeds(owner, &seeds[range[0]..range[1]])
                    .map_err(|r| format!("check_seeds: {}", r.text()))?;
            }
        }
        let mut mutated = pieces.clone();
        mutated[k] = alone.piece;
        f.run(&mutated, &f.starts, &f.parts.declared, &frame)
            .map_err(|r| format!("the pieces' checks or the join: {}", r.text()))
    };
    let honest = attempt(&seeds, true).expect("the honest seeds are admitted");
    assert_eq!(honest, f.whole(&points), "the honest seeds' columns");
    // Each mutant, the step that refuses it.
    let mut mutants: Vec<(&str, Seeds, &str)> = Vec::new();
    let mut m = seeds.clone();
    m[j].0 = seeds[other].0;
    mutants.push((
        "a seed with another seeded constant's value",
        m,
        "resume_at",
    ));
    let fresh = [7u64, 7, 7, 7];
    assert!(
        taken.iter().all(|(v, _)| *v != fresh) && front_const_value_absent(&pieces[0], fresh),
        "a value no constant has"
    );
    let mut m = seeds.clone();
    m[j].0 = fresh;
    mutants.push(("a seed with a value no constant has", m, "check_seats"));
    let mut m = seeds.clone();
    m[j].1 = seeds[other].1;
    mutants.push((
        "a seed at another seeded constant's address",
        m,
        "check_seeds",
    ));
    let mut m = seeds.clone();
    m.push((front_value, seeds[j].1));
    mutants.push((
        "an opening-part constant seeded at another constant's address",
        m,
        "resume_at",
    ));
    let mut m = seeds.clone();
    m[j].1 = front_addr;
    mutants.push((
        "a seed at an opening-part constant's address",
        m,
        "check_seeds",
    ));
    for (name, m, by) in &mutants {
        match attempt(m, true) {
            Ok(_) => panic!("{name}: ACCEPTED"),
            Err(why) => {
                println!("PIECES RULE {name}: refused by {why}");
                let step = if why.starts_with("resume_at") {
                    "resume_at"
                } else {
                    why.split(':').next().unwrap_or("")
                };
                assert_eq!(step, *by, "{name}: refused by {why}");
            }
        }
        // The new check is load-bearing: without it, a seed at another
        // address is admitted, with columns that are not the program's.
        if *by == "check_seeds" {
            let sums = attempt(m, false).expect("admitted without check_seeds");
            assert_ne!(sums, honest, "{name}: other columns");
            println!("PIECES RULE {name}: without check_seeds, admitted with other columns");
        }
    }
}

/// A part builder's seeds: each constant's value and address.
type Seeds = Vec<([u64; 4], u64)>;

/// Whether no constant of `piece` has `value`.
fn front_const_value_absent(piece: &SealedPiece, value: [u64; 4]) -> bool {
    piece.instrs.iter().all(|i| match i {
        Instr::Const { value: v, .. } => key_of(v) != value,
        _ => true,
    })
}

/// A constant's value as the builder's pool keys it: its words, canonical.
fn key_of(value: &super::LfmWord) -> [u64; 4] {
    core::array::from_fn(|i| {
        <GoldilocksField as math::field::traits::IsPrimeField>::canonical(value[i].value())
    })
}

/// The production (uniform literal) form's level 1, each part emitted alone as the fold pass
/// emits it ([`super::levels`]' `fold_group` and tail): the front alone, every group alone from
/// its honest seeds, the tail alone over the groups' bus fractions. Each sealed part carries its
/// own fresh list, as the fold pass's parts do (the [`split`] recount's pieces carry none).
struct UniformAlone {
    plan: WhirBlockPlan,
    f: Fixture,
    seats: Vec<Seeds>,
    /// Every part's seats in order; part `k` takes `taken[..ends[k]]`.
    taken: Seeds,
    ends: Vec<usize>,
    predicted: super::pieces::PiecesPlan,
    /// The groups' bus fractions, each group emitted alone: what the tail reads.
    outputs: Vec<(super::builder::Ext, super::builder::Ext)>,
    /// The tail's first arena word.
    tail_at: u32,
    /// The front alone, then each later part alone from its honest seeds.
    alone: Vec<SealedPiece>,
}

impl UniformAlone {
    fn tail(&self) -> usize {
        self.alone.len() - 1
    }

    /// The tail emitted alone from `seeds`, through the fold pass's steps: `resume_at` (inside
    /// the emission), `check_seats`, then (with `seed_check`) `MadeConsts::check_seeds` of each
    /// earlier part's slice against what the earlier parts made, then the pieces' checks and the
    /// join with the other honest parts.
    fn tail_from(
        &self,
        seeds: &[([u64; 4], u64)],
        made: &super::pieces::MadeConsts,
        seed_check: bool,
        frame: &LevelFrame,
    ) -> Result<Vec<Vec<FEE>>, String> {
        use super::whir_block::{PartAlone, PartsOf};
        let k = self.tail();
        let alone = self
            .plan
            .emit_part_alone(
                PartsOf::Closed,
                PartAlone::Tail(&self.outputs),
                &self.alone[0],
                self.predicted.first_addrs[k],
                self.predicted.starts[k].cap_tables,
                seeds,
                self.tail_at,
                None,
            )
            .map_err(|e| format!("resume_at or the emission: {e}"))?;
        super::pieces::check_seats(&alone.piece, &self.seats[k])
            .map_err(|r| format!("check_seats: {}", r.text()))?;
        if seed_check {
            if seeds.len() != self.ends[k] {
                return Err(format!(
                    "check_seeds: {} seeds for {} seats",
                    seeds.len(),
                    self.ends[k]
                ));
            }
            for (owner, range) in self.ends[..=k].windows(2).enumerate() {
                made.check_seeds(owner, &seeds[range[0]..range[1]])
                    .map_err(|r| format!("check_seeds: {}", r.text()))?;
            }
        }
        let mut mutated = self.alone.clone();
        mutated[k] = alone.piece;
        self.f
            .run(&mutated, &self.f.starts, &self.f.parts.declared, frame)
            .map_err(|r| format!("the pieces' checks or the join: {}", r.text()))
    }
}

/// The ungoverned fixture plan on the production form, its parts emitted alone.
fn uniform_alone_parts() -> UniformAlone {
    use super::whir_block::{PartAlone, PartsOf};
    let plan = super::whir_block::words_tests::level_1_fixture_plan_ungoverned();
    assert!(
        !plan.interned_literals_for_test && plan.closed_block_builder().uniform_literals(),
        "the fixture plan takes the uniform literal form"
    );
    let f = fixture_of(&plan);
    let counts = plan.count_closed_block_parts(1).expect("the count pass");
    let predicted = super::pieces::plan_pieces(&counts, f.parts.b3_lean).expect("the plan");
    let seats = super::pieces::const_seats(&counts, &predicted).expect("the seats");
    let taken: Seeds = seats.iter().flatten().copied().collect();
    let mut ends = vec![0usize];
    for s in &seats {
        ends.push(ends.last().copied().unwrap_or(0) + s.len());
    }
    let groups = plan.partition().leaf(0).to_vec();
    let (front, front_at) = plan
        .emit_front_alone(PartsOf::Closed)
        .expect("the front alone");
    let mut alone = vec![front.clone()];
    let mut outputs = Vec::new();
    let mut at = front_at;
    for (i, &g) in groups.iter().enumerate() {
        let out = plan
            .emit_part_alone(
                PartsOf::Closed,
                PartAlone::Group(g),
                &front,
                predicted.first_addrs[i + 1],
                predicted.starts[i + 1].cap_tables,
                &taken[..ends[i + 1]],
                at,
                None,
            )
            .expect("a group alone");
        at += counts.groups[i].arena_words;
        outputs.extend(out.outputs);
        alone.push(out.piece);
    }
    let k = groups.len() + 1;
    let tail = plan
        .emit_part_alone(
            PartsOf::Closed,
            PartAlone::Tail(&outputs),
            &front,
            predicted.first_addrs[k],
            predicted.starts[k].cap_tables,
            &taken[..ends[k]],
            at,
            None,
        )
        .expect("the tail alone");
    alone.push(tail.piece);
    assert_eq!(alone.len(), f.pieces.len(), "a piece a part");
    UniformAlone {
        plan,
        f,
        seats,
        taken,
        ends,
        predicted,
        outputs,
        tail_at: at,
        alone,
    }
}

/// A sealed part's fresh rows: `(address, value)`, as its pool keys values.
fn fresh_rows(piece: &SealedPiece) -> Vec<(u64, [u64; 4])> {
    piece
        .instrs
        .iter()
        .filter_map(|i| match i {
            Instr::Const { out, value, .. } if piece.fresh.binary_search(&out.0).is_ok() => {
                Some((out.0, key_of(value)))
            }
            _ => None,
        })
        .collect()
}

/// ★ U3 (1), on the production form: a seed that points at a FRESH row (a per-instance value the
/// builder made outside its pool) is refused by `MadeConsts::check_seeds`, which holds only the
/// interned constants the parts made. Directly: a seed at a fresh row's address with that row's
/// own value, owned by the part that made the row. Through the fold pass's steps on the tail
/// emitted alone: an honest seed moved to a fresh row's address (its value kept) passes
/// `resume_at` and `check_seats` and is refused by `check_seeds`; without that check it is not
/// admitted with the honest columns.
#[test]
fn a_seed_at_a_fresh_rows_address_is_refused_on_the_uniform_form() {
    let u = uniform_alone_parts();
    let k = u.tail();
    let mut made = super::pieces::MadeConsts::default();
    for (p, piece) in u.alone.iter().enumerate().take(k) {
        made.add(p, &super::pieces::made_of(piece))
            .expect("the honest parts make each constant once");
    }
    let seeds = u.taken[..u.ends[k]].to_vec();
    assert!(
        !seeds.is_empty(),
        "the uniform form still seeds the tail (values outside the release list)"
    );
    for (owner, range) in u.ends[..=k].windows(2).enumerate() {
        made.check_seeds(owner, &seeds[range[0]..range[1]])
            .unwrap_or_else(|r| panic!("part {owner}'s honest seeds: {}", r.text()));
    }
    // A fresh row of a part before the tail.
    let (fresh_part, fresh_addr, fresh_value) = u.alone[..k]
        .iter()
        .enumerate()
        .find_map(|(p, piece)| fresh_rows(piece).first().map(|&(a, v)| (p, a, v)))
        .expect("a fresh row before the tail (the uniform form)");
    println!(
        "U3 SEED fresh row at {fresh_addr} (part {fresh_part} of {}), {} seeds",
        u.alone.len(),
        seeds.len()
    );
    // Directly: the row's own address and value, as if the row were a seed.
    let why = made
        .check_seeds(fresh_part, &[(fresh_value, fresh_addr)])
        .expect_err("a seed at a fresh row's address")
        .text();
    assert!(
        why.contains("did not match the constant made there by part")
            && why.contains("made there: None"),
        "{why}"
    );
    // Through the fold pass's steps: an honest seed the tail reads (else the first) moved to the
    // fresh row's address.
    let points = points_for(&u.f.num_vars, &u.f.counts, 19);
    let frame = u.f.frame(&points);
    let honest = u
        .tail_from(&seeds, &made, true, &frame)
        .expect("the honest seeds are admitted");
    assert_eq!(honest, u.f.whole(&points), "the honest seeds' columns");
    let read_by_tail = |a: u64| u.alone[k].outside.iter().any(|&(r, _)| r == a);
    let j = seeds
        .iter()
        .position(|&(_, a)| read_by_tail(a))
        .unwrap_or(0);
    let mut moved = seeds.clone();
    moved[j].1 = fresh_addr;
    match u.tail_from(&moved, &made, true, &frame) {
        Ok(_) => panic!("a seed moved to a fresh row's address: ACCEPTED"),
        Err(why) => {
            println!("U3 SEED a seed moved to a fresh row's address: refused by {why}");
            assert!(
                why.starts_with("check_seeds: ")
                    && why.contains("did not match the constant made there by part")
                    && why.contains("made there: None"),
                "refused by check_seeds: {why}"
            );
        }
    }
    let unchecked = u.tail_from(&moved, &made, false, &frame);
    println!(
        "U3 SEED without check_seeds (seed {j} read by the tail: {}): {}",
        read_by_tail(seeds[j].1),
        match &unchecked {
            Ok(sums) if *sums == honest => "admitted with the honest columns".to_string(),
            Ok(_) => "admitted with other columns".to_string(),
            Err(why) => format!("refused by {why}"),
        }
    );
    if read_by_tail(seeds[j].1) {
        assert_ne!(
            unchecked.ok(),
            Some(honest),
            "a seed the tail reads, moved: not the honest program"
        );
    }
}

/// ★ U3 (2), on the production form: a fresh row may hold the value of an interned constant (two
/// rows, one value; the pool never hands the fresh one out). The fixture has such rows; every part
/// emitted alone still holds exactly its seats (`check_seats`), its instructions, reads and
/// addresses are the whole program's part, and the pieces joined give the whole program's columns.
#[test]
fn a_fresh_row_with_an_interned_value_keeps_the_pieces_the_whole_program() {
    let u = uniform_alone_parts();
    let f = &u.f;
    let interned: std::collections::HashMap<[u64; 4], u64> =
        u.alone.iter().flat_map(super::pieces::made_of).collect();
    let mut fresh = 0usize;
    let mut equal = 0usize;
    for (k, piece) in u.alone.iter().enumerate() {
        let whole = &f.pieces[k];
        assert_eq!(
            (piece.first_addr, piece.end_addr),
            (whole.first_addr, whole.end_addr),
            "part {k}'s addresses"
        );
        assert!(piece.instrs == whole.instrs, "part {k}'s instructions");
        assert_eq!(piece.reads, whole.reads, "part {k}'s reads");
        assert_eq!(piece.outside, whole.outside, "part {k}'s reads below it");
        if k > 0 {
            super::pieces::check_seats(piece, &u.seats[k])
                .unwrap_or_else(|r| panic!("part {k}: {}", r.text()));
        }
        for (addr, value) in fresh_rows(piece) {
            fresh += 1;
            if let Some(&at) = interned.get(&value) {
                assert_ne!(at, addr, "a fresh row is never the pool's row");
                equal += 1;
            }
        }
    }
    println!(
        "U3 SEATS {fresh} fresh rows, {equal} with an interned constant's value, {} parts",
        u.alone.len()
    );
    assert!(
        equal > 0,
        "the fixture has a fresh row with an interned value"
    );
    let points = points_for(&f.num_vars, &f.counts, 23);
    let frame = f.frame(&points);
    let sums = f
        .run(&u.alone, &f.starts, &f.parts.declared, &frame)
        .unwrap_or_else(|r| panic!("the parts alone are refused: {}", r.text()));
    assert_eq!(sums, f.whole(&points), "the whole program's columns");
}

/// One lean BLAKE2b compression at the build's digest length: a lean
/// compression of the other family, which makes the select pass and the cap
/// tables apply as a BLAKE3 one does.
#[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
fn one_b2l_compression(b: &mut super::builder::LfmBuilder) {
    use super::builder::{B2Cv, B2Half};
    let w = b.digest_const([FE::from(5u64); 4]).as_cell();
    b.b2_compress(
        super::b3l_tables::b2l_outlen() as u8,
        B2Cv::Iv,
        [B2Half::Lanes([w; 4]), B2Half::Lanes([w; 4])],
        128,
        true,
        false,
        false,
    );
}

/// ★ A lean program whose only compressions are BLAKE2b ones admits in
/// pieces as whole, with one shape: cap tables beside it (the final join
/// counts B3L or B2L rows as lean tables, as the frame and the whole
/// validator do), and selects with one live output on opposite arms (each
/// becomes a `LEAN_MUX` row on both paths). The pieces' rows are the whole
/// program's, chip by chip.
#[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
#[test]
fn a_blake2b_only_lean_program_admits_in_pieces_as_whole() {
    let mut b = lean_builder();
    let arena = b.declare_arena(6);
    let mut hand = Hand::new(&b);
    let n: Vec<super::builder::Cell> = (0..4).map(|i| b.hint_word(arena, i)).collect();
    let _ = b.cap_table(&n[..2]);
    let l = b.hint_word(arena, 4);
    let r = b.hint_word(arena, 5);
    let bit = b.bit_const(true);
    let (left_live, _) = b.select(bit, l, r);
    let (_, right_live) = b.select(bit, l, r);
    b.public(left_live);
    b.public(right_live);
    one_b2l_compression(&mut b);
    hand.cut(&mut b, &[]);
    let _ = b.cap_table(&n[2..]);
    hand.cut(&mut b, &[]);
    let (whole, pieces) = hand.verdicts(|_, _| {}, None);
    println!("HAND a BLAKE2b-only lean program: whole {whole:?} · pieces {pieces:?}");
    assert!(
        whole.is_none() && pieces.is_ok(),
        "honest: {whole:?} {pieces:?}"
    );
    let source = Hand::whole(&hand.pieces, hand.b3_lean, &hand.arena_lens);
    let muxes = source
        .instrs
        .iter()
        .filter(|i| matches!(i, Instr::Mux { .. }))
        .count();
    assert_eq!(
        muxes, 2,
        "both one-live-output selects become LEAN_MUX rows"
    );
    let program = compile(source);
    let mut rows = [0usize; NUM_CHIPS];
    for p in &hand.pieces {
        let mut instrs = p.instrs.clone();
        super::builder::one_output_selects(&mut instrs, |a| {
            a.0.checked_sub(p.first_addr)
                .and_then(|j| p.reads.get(j as usize))
                .is_none_or(|&n| n == 0)
        });
        for i in &instrs {
            let (c, k) = chip_rows_of(i);
            rows[c] += k;
        }
    }
    let whole_rows: Vec<usize> = program
        .groups
        .as_array()
        .iter()
        .map(|g| g.real_rows)
        .collect();
    assert_eq!(
        rows.to_vec(),
        whole_rows,
        "the pieces' rows are the whole program's"
    );
    assert!(rows[chip::B2L] > 0 && rows[chip::B3L] == 0);
}
