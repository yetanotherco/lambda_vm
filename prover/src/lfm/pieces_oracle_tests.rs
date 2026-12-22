//! Generated level-1 statements: level 1 derived with its parts emitted
//! alone and folded as they are emitted ([`level1_in_pieces`], the
//! verifier's) against every part on one builder, checked piece by piece
//! ([`level1_on_one_builder`]).

use std::cell::RefCell;

use stark::multilinear_block::block_groups;

use crate::RuntimePageRange;
use crate::block_whir::{
    BLOCK_CPU_MAX_VARS, BLOCK_MAX_RUNTIME_PAGES, BlockFormat, BlockStatement, OwnedBlockStatement,
};
use crate::call_tables::CallTable;
use crate::tables::types::{FE, FEE};

use super::levels::{
    DEFAULT_BLOCK_LAST, FOLD_ON_WORKERS_FOR_TEST, FOLD_WORKERS_FOR_TEST, LevelStop,
    build_level_bound, level_rounds, level1_in_pieces, level1_on_one_builder,
    level1_piece_point_heights, verifier_level_plan,
};
use super::merkle_cap::CapMux;
use super::pieces::PieceOut;
use super::verify_stamps::Lap;
use super::whir_block::{WhirBlockPlan, words_tests::mix_statement_with_groups};

const ELF: &[u8] = include_bytes!("testdata/poc_rodata_commit.elf");
const FORMAT: BlockFormat = BlockFormat::DEFAULT;

thread_local! {
    static JOINED_PIECES: RefCell<Option<Vec<PieceOut>>> = const { RefCell::new(None) };
}

/// The verifier calls this on the joining thread, including for the front
/// after its later reads have been counted. Other tests leave capture off.
pub(super) fn record_piece(piece: &PieceOut) {
    JOINED_PIECES.with_borrow_mut(|slot| {
        if let Some(pieces) = slot {
            pieces.push(piece.clone());
        }
    });
}

struct Capture;

impl Drop for Capture {
    fn drop(&mut self) {
        JOINED_PIECES.with_borrow_mut(|slot| {
            slot.take();
        });
    }
}

struct Observation {
    /// All fields of each output presented to the join, in emission order.
    pieces: Vec<PieceOut>,
    /// The admission verdict, with the joined instruction-column sums on success.
    verdict: Result<Vec<Vec<FEE>>, String>,
}

fn plan(elf: &[u8], statement: BlockStatement<'_>) -> Result<WhirBlockPlan, String> {
    verifier_level_plan(elf, &FORMAT, statement, CapMux::Packed)
}

/// A derivation of level 1's instruction columns at the points.
type Derive<'d> = &'d dyn Fn(&WhirBlockPlan, &[Vec<FEE>]) -> Result<Vec<Vec<FEE>>, String>;

/// Every part on one builder: the reference.
fn one_builder(plan: &WhirBlockPlan, points: &[Vec<FEE>]) -> Result<Vec<Vec<FEE>>, String> {
    level1_on_one_builder(plan, points)
}

/// The verifier's derivation, its groups folded on this thread or on
/// `workers` workers.
fn parts_alone(
    workers: Option<usize>,
) -> impl Fn(&WhirBlockPlan, &[Vec<FEE>]) -> Result<Vec<Vec<FEE>>, String> {
    move |plan, points| {
        struct Restore;
        impl Drop for Restore {
            fn drop(&mut self) {
                FOLD_ON_WORKERS_FOR_TEST.with(|c| c.set(false));
                FOLD_WORKERS_FOR_TEST.with(|c| c.set(None));
            }
        }
        let _restore = Restore;
        FOLD_ON_WORKERS_FOR_TEST.with(|c| c.set(workers.is_some()));
        FOLD_WORKERS_FOR_TEST.with(|c| c.set(workers));
        level1_in_pieces(
            plan,
            LevelStop::DEFAULT,
            DEFAULT_BLOCK_LAST,
            points,
            false,
            &mut Lap::start(),
        )
        .map(|((_, _, sums), _)| sums)
    }
}

fn observe(
    elf: &[u8],
    statement: BlockStatement<'_>,
    points: &[Vec<FEE>],
    derive: Derive<'_>,
) -> Observation {
    let plan = match plan(elf, statement) {
        Ok(plan) => plan,
        Err(error) => {
            return Observation {
                pieces: Vec::new(),
                verdict: Err(error),
            };
        }
    };
    JOINED_PIECES.with_borrow_mut(|slot| {
        assert!(slot.is_none(), "nested oracle capture");
        *slot = Some(Vec::new());
    });
    let _capture = Capture;
    let verdict = derive(&plan, points);
    let mut pieces = JOINED_PIECES.with_borrow_mut(|slot| slot.take().unwrap());
    pieces.sort_by_key(|piece| piece.first_addr);
    Observation { pieces, verdict }
}

/// The candidate against the reference on the same statement and ungrouped
/// points: the admission verdict, every field of every piece output the join
/// is handed, and the joined sums.
fn compare(
    seed: u64,
    statement: BlockStatement<'_>,
    points: &[Vec<FEE>],
    reference: Derive<'_>,
    candidate: Derive<'_>,
) -> Observation {
    let expected = observe(ELF, statement, points, reference);
    let actual = observe(ELF, statement, points, candidate);
    assert_eq!(
        actual.verdict.is_ok(),
        expected.verdict.is_ok(),
        "seed {seed}: admission disagrees (current: {:?}, candidate: {:?})",
        expected.verdict.as_ref().err(),
        actual.verdict.as_ref().err(),
    );
    assert_eq!(
        actual.pieces.len(),
        expected.pieces.len(),
        "seed {seed}: piece count"
    );
    for (index, (got, want)) in actual.pieces.iter().zip(&expected.pieces).enumerate() {
        assert_eq!(got, want, "seed {seed}: piece {index}");
    }
    if let (Ok(got), Ok(want)) = (&actual.verdict, &expected.verdict) {
        assert_eq!(got.len(), want.len(), "seed {seed}: digested table count");
        for (table, (got, want)) in got.iter().zip(want).enumerate() {
            assert_eq!(got, want, "seed {seed}: digested table {table}");
        }
    }
    expected
}

struct Random(u64);

impl Random {
    // SplitMix64 gives nearby case seeds independent starting streams.
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut word = self.0;
        word = (word ^ (word >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        word = (word ^ (word >> 27)).wrapping_mul(0x94d049bb133111eb);
        word ^ (word >> 31)
    }

    fn below(&mut self, end: usize) -> usize {
        (self.next() % end as u64) as usize
    }
}

fn generated_statement(seed: u64) -> OwnedBlockStatement {
    let mut rng = Random(seed);
    let opts = super::proof::block_base_options_under(&FORMAT.zf);

    let mut cpu: Vec<_> = (0..1 + rng.below(3))
        .map(|_| (1 << (8 + rng.below(5)), 1))
        .collect();
    if seed % 16 == 15 {
        cpu[0].0 = 1 << BLOCK_CPU_MAX_VARS;
    }
    let copy_rows = [(1 << (6 + rng.below(4)), 1)];
    let load_rows = [(1 << (6 + rng.below(4)), rng.below(3))];
    // The fixture has four public bytes, which require a COPY table.
    let mut mix: Vec<(&str, &[(usize, usize)])> = vec![
        ("CPU", &cpu),
        ("MEMW_R", &[(1 << 10, 1)]),
        (crate::tables::copy_w::NAME, &copy_rows),
        ("MEM_LOAD8", &load_rows),
    ];
    // Exercise the format's local receiver rule in a minority of cases.
    if seed % 16 == 7 {
        mix.extend([
            (crate::tables::keccak_w::NAME, &[(1 << 4, 1)][..]),
            ("KECCAK_RND", &[(1 << 8, 1)][..]),
        ]);
    }

    // Independent arithmetic call kinds in increasing statement ID order.
    let mut calls = Vec::new();
    for kind in [
        CallTable::Arith256,
        CallTable::Arith256Wide,
        CallTable::Arith256Div,
    ] {
        if rng.below(3) == 0 {
            calls.push((kind, 1 + rng.below(kind.caps().unwrap().max_tables.min(2))));
        }
    }
    let call_rows: Vec<_> = calls
        .iter()
        .map(|&(kind, count)| {
            let height = 4 + rng.below(kind.caps().unwrap().max_vars.min(8) - 3);
            [(1 << height, count)]
        })
        .collect();
    mix.extend(
        calls
            .iter()
            .zip(&call_rows)
            .map(|(&(kind, _), rows)| (kind.name(), rows.as_slice())),
    );

    let page_size = crate::tables::page::DEFAULT_PAGE_SIZE as u64;
    let run = 1u64 << FORMAT.page_run_log2;
    let mut ranges = Vec::new();
    let mut base = 0x4000_0000;
    for _ in 0..rng.below(3) {
        let count = if seed % 16 == 8 {
            run + 1
        } else {
            1 + rng.below(3) as u64
        };
        ranges.push(RuntimePageRange { base, count });
        base += (count + 1 + rng.below(3) as u64) * page_size;
    }
    assert!(ranges.iter().map(|r| r.count).sum::<u64>() <= BLOCK_MAX_RUNTIME_PAGES);
    let private_pages = rng.below(2);
    mix_statement_with_groups(
        ELF,
        &opts,
        &FORMAT,
        &mix,
        ranges,
        private_pages,
        &calls,
        |_, shapes| {
            let stack = FORMAT.chain_config(shapes).format.stack;
            let mut order: Vec<u32> = (0..shapes.len() as u32).collect();
            if !seed.is_multiple_of(4) {
                for i in (1..order.len()).rev() {
                    order.swap(i, rng.below(i + 1));
                }
            }
            // The largest table alone in the first group, the rest packed.
            if seed % 8 == 6 {
                let cells = |i: &u32| {
                    let (width, log_rows) = shapes[*i as usize];
                    width << log_rows
                };
                let largest = order.iter().copied().max_by_key(cells).expect("a table");
                order.retain(|&i| i != largest);
                let ordered: Vec<_> = order.iter().map(|&i| shapes[i as usize]).collect();
                let packed =
                    block_groups(&ordered, stack, FORMAT.group_polys).expect("group packing");
                let mut groups = vec![vec![largest]];
                let mut remaining = order.as_slice();
                for size in packed {
                    let (group, rest) = remaining.split_at(size);
                    remaining = rest;
                    groups.push(group.to_vec());
                }
                assert!(groups.len() <= FORMAT.max_groups);
                return groups;
            }
            let ordered: Vec<_> = order.iter().map(|&i| shapes[i as usize]).collect();
            let packed = block_groups(&ordered, stack, FORMAT.group_polys).expect("group packing");
            // Keep maximal packs, make singletons, or introduce uneven cuts inside the packs.
            let mut remaining = order.as_slice();
            let mut groups = Vec::new();
            for size in packed {
                let (mut group, rest) = remaining.split_at(size);
                remaining = rest;
                while !group.is_empty() {
                    let take = match seed % 8 {
                        0 | 7 => group.len(),
                        1 => 1,
                        // Odd sizes where the pack allows.
                        5 => (1 + 2 * rng.below(group.len().div_ceil(2))).min(group.len()),
                        _ => 1 + rng.below(group.len()),
                    };
                    let (part, rest) = group.split_at(take);
                    groups.push(part.to_vec());
                    group = rest;
                }
            }
            assert!(groups.len() <= FORMAT.max_groups);
            groups
        },
    )
}

fn points_for(plan: &WhirBlockPlan, seed: u64) -> Result<Vec<Vec<FEE>>, String> {
    let mut rng = Random(!seed);
    Ok(level1_piece_point_heights(plan)?
        .into_iter()
        .map(|height| {
            (0..height)
                .map(|_| FEE::new(std::array::from_fn(|_| FE::from(rng.next() >> 1))))
                .collect()
        })
        .collect())
}

fn whole_columns(plan: &WhirBlockPlan, points: &[Vec<FEE>]) -> Vec<Vec<FEE>> {
    let program = plan
        .closed_block_program()
        .expect("whole program compiles and is admitted");
    let level = build_level_bound(
        program,
        level_rounds(plan),
        true,
        (LevelStop::DEFAULT, 1),
        DEFAULT_BLOCK_LAST,
        Some(*plan.id()),
    )
    .expect("whole level builds");
    let artifacts = level.build.artifacts;
    let tables =
        super::wlfm::check_digested_points(&artifacts, points).expect("whole point shapes");
    tables
        .into_iter()
        .zip(points)
        .map(|((table, _, _), point)| {
            multilinear::mle::Mle::evaluate_all_on_host(&artifacts.evaluated[table], point)
                .expect("whole instruction columns evaluate")
        })
        .collect()
}

fn check_case(seed: u64, check_whole: bool) {
    let owned = generated_statement(seed);
    let statement = owned.view();
    let plan = plan(ELF, statement).unwrap_or_else(|error| panic!("seed {seed}: {error}"));
    let points = points_for(&plan, seed).unwrap_or_else(|error| panic!("seed {seed}: {error}"));
    // The candidate's groups on this thread, or on 4, 16 or 2 workers.
    let workers = [None, Some(4), Some(16), Some(2)][(seed / 8 % 4) as usize];
    let observed = compare(
        seed,
        statement,
        &points,
        &one_builder,
        &parts_alone(workers),
    );
    let sums = observed
        .verdict
        .unwrap_or_else(|error| panic!("seed {seed}: {error}"));
    assert_eq!(
        observed.pieces.len(),
        statement.groups.len() + 2,
        "seed {seed}: front, groups and tail"
    );
    if check_whole {
        assert_eq!(
            sums,
            whole_columns(&plan, &points),
            "seed {seed}: whole program"
        );
    }
}

fn check_cases(cases: u64, whole_cases: u64, max_workers: usize) {
    let workers = std::thread::available_parallelism().map_or(1, usize::from);
    let chunk = cases.div_ceil(workers.min(max_workers) as u64);
    // Each worker owns its capture even while the verifier uses Rayon internally.
    std::thread::scope(|scope| {
        for start in (0..cases).step_by(chunk as usize) {
            scope.spawn(move || {
                for seed in start..(start + chunk).min(cases) {
                    check_case(seed, seed < whole_cases);
                }
            });
        }
    });
}

#[test]
fn generated_level_1_oracle() {
    check_cases(50, 8, 4);
}

#[test]
#[ignore = "large generated statement corpus"]
fn generated_level_1_oracle_large() {
    check_cases(2048, 0, 8);
}

/// Use repeat CPU tables to fill the default format's group slots, with every
/// table in its own group. The first statement counts the fixed tables.
fn singleton_groups_at_cap() -> OwnedBlockStatement {
    let opts = super::proof::block_base_options_under(&FORMAT.zf);
    let statement = |cpus| {
        mix_statement_with_groups(
            ELF,
            &opts,
            &FORMAT,
            &[
                ("CPU", &[(1 << 8, cpus)]),
                ("MEMW_R", &[(1 << 10, 1)]),
                (crate::tables::copy_w::NAME, &[(1 << 6, 1)]),
            ],
            Vec::new(),
            0,
            &[],
            |_, shapes| (0..shapes.len() as u32).map(|i| vec![i]).collect(),
        )
    };
    let fixed_and_one_cpu = statement(1).groups.len();
    let at_cap = statement(FORMAT.max_groups - fixed_and_one_cpu + 1);
    assert_eq!(at_cap.groups.len(), FORMAT.max_groups);
    assert!(at_cap.groups.iter().all(|group| group.len() == 1));
    at_cap
}

#[test]
#[ignore = "times level 1 at the group cap on a build box"]
fn measure_level_1_seeds() {
    use super::last_level::ProofCompression;
    use super::levels::MEASURE_SEEDS_FOR_TEST;
    use super::levels_file::BlockLevelsFile;
    use super::verify_stamps::record_with_census;

    let cap = singleton_groups_at_cap();
    // The shipped proof is the default control. Point both paths at a corpus
    // block to measure the same derivation on a larger, real statement.
    let (honest_elf, honest_proof) = match (
        std::env::var_os("VP_SEED_BENCH_ELF"),
        std::env::var_os("VP_SEED_BENCH_PROOF"),
    ) {
        (Some(elf), Some(proof)) => (
            std::fs::read(elf).expect("read the corpus ELF"),
            std::fs::read(proof).expect("read the corpus proof"),
        ),
        (None, None) => (
            include_bytes!("testdata/basic-program.elf").to_vec(),
            include_bytes!("testdata/basic-program-levels-v14.wproof").to_vec(),
        ),
        _ => panic!("set both VP_SEED_BENCH_ELF and VP_SEED_BENCH_PROOF"),
    };
    let (_, honest) = BlockLevelsFile::from_published(&honest_proof, Some(ProofCompression::One))
        .expect("decode the honest block");
    let workers = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .saturating_sub(1)
        .clamp(1, 12);
    for (label, elf, statement) in [
        ("honest", honest_elf.as_slice(), honest.statement.view()),
        ("cap", ELF, cap.view()),
    ] {
        eprintln!("{label}: deriving level 1 with {workers} fold workers");
        let plan = plan(elf, statement).expect("valid statement");
        let points = points_for(&plan, 0).expect("level-1 points");
        MEASURE_SEEDS_FOR_TEST.set(true);
        let (result, stamps, census) =
            record_with_census(|| parts_alone(Some(workers))(&plan, &points));
        MEASURE_SEEDS_FOR_TEST.set(false);
        result.expect("level 1 derives");
        for line in census.iter().filter(|line| line.starts_with("G=")) {
            eprintln!("{label}: {line}");
        }
        for stamp in stamps {
            eprintln!("{label}: {} {:.9}s", stamp.step, stamp.secs);
        }
    }
}
