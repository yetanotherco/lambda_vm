//! Laptop gates for the levels' host chain steps: their defaults, and each
//! reworked piece against the path it replaces. Step 1
//! ([`super::levels::fill_parts`]): a fill's three parts at once give the
//! fill in series (the same tables, the same level proof bytes, every one
//! verifying), honour the thread's lean holding, and fail as the series fill
//! fails. Step 2 ([`super::levels::commit_next_early`]) moves only when the
//! driver commits; its identity is a box-tier driver test
//! (`levels_tests::the_blake3_driver_committing_level_2_early_proves_the_same_level_bytes`).
//! Step 3 (`LAMBDA_VM_LEVELS_COLUMNS_TILED`): the tiled columns are today's
//! cell for cell, and a build's host part made by tiles, its chips' chunks
//! read in place, is today's stack for stack. Step 4
//! (`LAMBDA_VM_LEVELS_PACKS_BESIDE`): a level's chip prefixes and narrow packs
//! made at once are the ones made in turn.

use crate::tables::types::FE;

use super::builder::{B3Block, B3Cv, Cell, LfmBuilder};
use super::compiler::{LfmProgram, compile};
use super::edsl::WrapHash;
use super::executor::{ArenaPiece, LfmExecution, StreamedExecution, execute};
use super::proof::{LfmFilled, lfm_fill_executed_parts};
use super::wlfm::test_format;
use super::word::LfmWord;

const HASHER: super::hash::HasherKind = super::hash::HasherKind::Poseidon1W16;

/// Hinted words a chain of compressions reads.
const CHAINS: usize = 6;
const STEPS: usize = 5;

fn digest(b: &mut LfmBuilder, v: u64) -> Cell {
    b.digest_const([FE::from(v); 4]).as_cell()
}

/// A lean program with every part of a fill: chips (bit decompositions,
/// selects with both outputs read, publics), lean compressions over hinted
/// arena words, one-output selects (muxes), and two cap tables with reads at
/// computed indices. `lean = false` builds the same instructions without the
/// lean BLAKE3 tables (no compression, no mux, no cap).
fn program(lean: bool) -> LfmProgram {
    let mut b = LfmBuilder::new();
    if lean {
        b = b.with_wrap_hash(WrapHash::Blake3).with_b3_lean(true);
    }
    let arena = b.declare_arena((4 * CHAINS) as u32);
    let mut publics = Vec::new();
    let x = b.felt_const(FE::from(0b1011_0110u64));
    let bits = b.bit_dec(x, 8);
    let (l, r) = (digest(&mut b, 10), digest(&mut b, 20));
    // One output read (a mux in a lean program), then both read.
    let (a, _) = b.select(bits[0], l, r);
    let (_, c) = b.select(bits[1], l, r);
    let (d, e) = b.select(bits[2], l, r);
    publics.extend([a, c, d, e]);
    let mut nodes = Vec::new();
    for ch in 0..CHAINS {
        let w: Vec<Cell> = (0..4)
            .map(|i| b.hint_word(arena, (4 * ch + i) as u32))
            .collect();
        if !lean {
            publics.push(w[0]);
            continue;
        }
        let mut cv = B3Cv::Iv;
        let mut last = None;
        for step in 0..STEPS {
            let block = if (ch + step) % 3 == 0 {
                B3Block::Felts([w[0], w[1]])
            } else {
                B3Block::Lanes([w[0], w[1], w[2], w[3]])
            };
            let out = b.b3_compress(cv, block, ((ch * 7 + step) % 65) as u8, (step % 16) as u8);
            cv = B3Cv::Words(out);
            last = Some(out);
        }
        let out = last.expect("steps");
        publics.push(out[1]);
        nodes.push(out[0]);
    }
    if lean {
        // Two cap tables over the chains' digests and constants, each read at
        // indices spelled by bits.
        let consts: Vec<Cell> = (0..4u64).map(|v| digest(&mut b, 300 + v)).collect();
        let ha = b.cap_table(&nodes[..4]);
        let hb = b.cap_table(&consts);
        for (handle, index) in [(ha, 3u64), (hb, 1), (ha, 0), (ha, 3), (hb, 2)] {
            let i = b.felt_const(FE::from(index));
            let ibits = b.bit_dec(i, 2);
            let out = b.cap_read(handle, &ibits);
            publics.push(out);
        }
    }
    for p in &publics {
        b.public(*p);
    }
    let program = compile(b.finish());
    super::validator::validate(&program).expect("admissible");
    program
}

fn arena() -> Vec<LfmWord> {
    (0..4 * CHAINS as u64)
        .map(|i| {
            core::array::from_fn(|k| FE::from((i * 0x9E37_79B9 + k as u64 * 77) & 0xFFFF_FFFF))
        })
        .collect()
}

fn fill(
    program: &LfmProgram,
    exec: LfmExecution,
    hold_chips: bool,
    lean: Option<super::b3l_tables::LeanPrefilled>,
    at_once: bool,
) -> LfmFilled {
    lfm_fill_executed_parts(program, exec, HASHER, 0.0, hold_chips, lean, at_once)
}

// =============================================================================
// The knobs
// =============================================================================

/// The chain steps are on by default, a test's override is this thread's
/// alone, and the knob words keep their readings.
#[test]
fn the_chain_steps_are_on_by_default() {
    use super::levels::{
        commit_next_early, fill_parts, next_beside, set_commit_next_early_for_test,
        set_fill_parts_for_test, set_next_beside_for_test, set_waves_in_order_for_test,
        waves_in_order,
    };
    use super::wlfm::COLUMNS_TILED_ENV;
    use super::wlfm_knobs::two_cards;
    if !cfg!(feature = "cuda") {
        assert!(!two_cards(), "two cards without a device build");
    }
    assert_eq!(COLUMNS_TILED_ENV, "LAMBDA_VM_LEVELS_COLUMNS_TILED");
    for on in [true, false] {
        set_fill_parts_for_test(Some(on));
        set_commit_next_early_for_test(Some(on));
        set_next_beside_for_test(Some(on));
        set_waves_in_order_for_test(Some(on));
        assert_eq!(
            (
                fill_parts(),
                commit_next_early(),
                next_beside(),
                waves_in_order(),
            ),
            (on, on, on, on),
            "the overrides"
        );
    }
    let other = std::thread::spawn(|| {
        (
            fill_parts(),
            commit_next_early(),
            next_beside(),
            waves_in_order(),
        )
    })
    .join()
    .expect("joins");
    set_fill_parts_for_test(None);
    set_commit_next_early_for_test(None);
    set_next_beside_for_test(None);
    set_waves_in_order_for_test(None);
    assert_eq!(
        other,
        (true, true, true, true),
        "another thread: the defaults"
    );
    assert_eq!(
        (
            fill_parts(),
            commit_next_early(),
            next_beside(),
            waves_in_order(),
        ),
        (true, true, true, true),
        "restored"
    );
}

// =============================================================================
// Step 1: the fill's parts at once
// =============================================================================

/// A part that fails fails the fill at once as it fails it in series: the
/// same panic, raised on the caller's thread (here a mux record missing,
/// which the selects' part refuses).
#[test]
fn a_failing_part_fails_the_fill_at_once_as_in_series() {
    let _natural = crate::lfm::wlfm::canon_tiers::natural_here();
    let program = program(true);
    super::wlfm::canon_tiers::publish_natural(&program);
    let words = arena();
    let message = |at_once: bool| -> String {
        let mut exec = execute(&program, std::slice::from_ref(&words)).expect("executes");
        exec.records.mux.pop().expect("a mux record");
        let caller = std::thread::current().id();
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            fill(&program, exec, false, None, at_once)
        }))
        .err()
        .expect("the fill refuses a short mux record list");
        assert_eq!(std::thread::current().id(), caller);
        panic
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_default()
    };
    let (series, at_once) = (message(false), message(true));
    assert!(series.contains("one LEAN_MUX record a mux row"), "{series}");
    assert_eq!(series, at_once, "the same refusal");
}

// =============================================================================
// Step 3: the program's tables into columns by tiles
// =============================================================================

/// A row-major table `width` words wide and `rows` rows tall, every cell its
/// own value.
fn table(width: usize, rows: usize) -> Vec<FE> {
    (0..width * rows)
        .map(|i| FE::from((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 7))
        .collect()
}

/// [`super::wlfm::group_columns`] of rows `rows` of `data` copied out and
/// padded with zeros to `padded`: today's path for a chip's chunk.
fn copied_columns(
    data: &[FE],
    width: usize,
    rows: std::ops::Range<usize>,
    padded: usize,
) -> Vec<Vec<FE>> {
    let mut cut = data[rows.start * width..rows.end * width].to_vec();
    cut.resize(padded * width, FE::zero());
    super::wlfm::group_columns(&super::compiler::ColumnGroup {
        width,
        real_rows: rows.len(),
        padded_rows: padded,
        data: cut,
    })
}

/// ★ PIN: the tiled columns are today's, cell for cell: widths 1 to 33 (under,
/// at and over a cache line of words), heights of 4 rows, a tile, a tile ± 1
/// and several tiles, the whole table and row ranges that start and end
/// inside a tile, padded or not.
#[test]
fn the_tiled_columns_are_the_columns() {
    use super::wlfm::{TILE_ROWS, group_columns_tiled};
    for width in [1usize, 2, 7, 8, 9, 33] {
        for height in [
            4usize,
            TILE_ROWS - 1,
            TILE_ROWS,
            TILE_ROWS + 1,
            3 * TILE_ROWS + 5,
        ] {
            let data = table(width, height);
            let whole = super::wlfm::group_columns(&super::compiler::ColumnGroup {
                width,
                real_rows: height,
                padded_rows: height,
                data: data.clone(),
            });
            assert_eq!(
                group_columns_tiled(&data, width, 0..height, height),
                whole,
                "width {width} height {height}: the whole table"
            );
            let inner = [
                (1, height),
                (0, height / 2),
                (height / 3, height - 1),
                (TILE_ROWS.min(height) - 1, height),
            ];
            for (a, b) in inner {
                for padded in [
                    b - a,
                    (b - a).next_power_of_two(),
                    2 * (b - a).next_power_of_two(),
                ] {
                    assert_eq!(
                        group_columns_tiled(&data, width, a..b, padded),
                        copied_columns(&data, width, a..b, padded),
                        "width {width} height {height}: rows {a}..{b} padded to {padded}"
                    );
                }
            }
        }
    }
    assert!(
        group_columns_tiled(&[], 0, 0..0, 4).is_empty(),
        "no columns"
    );
}

/// ★ PIN: a build's host part with its columns made by tiles, its chips'
/// chunks read in place, is today's: the same stacks column for column, the
/// same prepared cells and the same committed identity, with chips cut into
/// several chunks, under both families.
#[test]
fn a_tiled_prepare_is_the_prepare() {
    let _natural = crate::lfm::wlfm::canon_tiers::natural_here();
    use super::wlfm::{StackPlace, WlfmLevers, WlfmRate, prepare_wlfm_tiled};
    let _chunks = test_format::set_chunk_log(2);
    {
        let program = super::b3l_wlfm_tests::honest();
        let levers = WlfmLevers::DEFAULT;
        let [today, tiled] = [false, true].map(|tiled| {
            prepare_wlfm_tiled(&program, HASHER, WlfmRate::Two, levers, None, tiled)
                .unwrap_or_else(|e| panic!("BLAKE3 tiled {tiled}: prepares: {e}"))
        });
        let (a, b) = (
            today.stack_columns_for_test().expect("stacks"),
            tiled.stack_columns_for_test().expect("stacks"),
        );
        assert!(!a.is_empty(), "BLAKE3: prepared stacks");
        assert!(a == b, "BLAKE3: the same stacks, column for column");
        assert_eq!(today.prepared_cells(), tiled.prepared_cells());
        let [today, tiled] =
            [today, tiled].map(|pre| pre.commit(StackPlace::Host).expect("commits"));
        assert!(
            today.artifacts.lfm_chunks.iter().any(|c| c.len() > 1),
            "BLAKE3: a chip cut into chunks"
        );
        assert_eq!(today.artifacts.lfm_chunks, tiled.artifacts.lfm_chunks);
        assert_eq!(
            today.artifacts.program_id, tiled.artifacts.program_id,
            "BLAKE3: the same committed identity"
        );
    }
}

/// ★ PIN: every column build ([`super::wlfm::ColumnBuild`]: by tiles or
/// not, on the pool or not, with prove layouts or not) is the verifier's
/// ([`super::wlfm::ColumnBuild::VERIFIER`]), under both families and both
/// bindings (the stacked one every level takes and the evaluated one the
/// BLAKE3 last level takes), with chips cut into several chunks: the same
/// stacks or evaluated columns, column for column, the same prepared cells,
/// and the same committed identity and stack roots. So the scheduling words a
/// prover reads move no column, and the verifier, which reads none, derives
/// the prover's program.
#[test]
fn every_column_build_is_the_verifiers() {
    let _natural = crate::lfm::wlfm::canon_tiers::natural_here();
    use super::last_level::LastLevel;
    use super::wlfm::{ColumnBuild, StackPlace, WlfmLevers, WlfmRate, prepare_wlfm_built};
    let _chunks = test_format::set_chunk_log(2);
    let cases = [
        (
            "B3 stacked",
            super::b3l_wlfm_tests::honest(),
            WlfmLevers::DEFAULT,
        ),
        (
            "B3 evaluated last level",
            super::b3l_wlfm_tests::honest(),
            LastLevel::ON.levers(),
        ),
    ];
    for (name, program, levers) in cases {
        let prepare = |build: ColumnBuild| {
            prepare_wlfm_built(&program, HASHER, WlfmRate::Two, levers, None, build)
                .unwrap_or_else(|e| panic!("{name} {build:?}: prepares: {e}"))
        };
        let verifier = prepare(ColumnBuild::VERIFIER);
        assert!(
            verifier.artifacts().lfm_chunks.iter().any(|c| c.len() > 1),
            "{name}: a chip cut into chunks"
        );
        let committed = prepare(ColumnBuild::VERIFIER)
            .commit(StackPlace::Host)
            .expect("commits");
        let roots = |a: &super::wlfm::WlfmArtifacts| {
            a.stacks.iter().map(|s| s.roots.clone()).collect::<Vec<_>>()
        };
        for tiled in [false, true] {
            for par in [false, true] {
                for layouts in [false, true] {
                    let build = ColumnBuild {
                        tiled,
                        par,
                        layouts,
                    };
                    let pre = prepare(build);
                    assert!(
                        pre.stack_columns_for_test() == verifier.stack_columns_for_test(),
                        "{name} {build:?}: the verifier's stacks, column for column"
                    );
                    assert!(
                        pre.artifacts().evaluated == verifier.artifacts().evaluated,
                        "{name} {build:?}: the verifier's evaluated columns"
                    );
                    assert_eq!(
                        pre.prepared_cells(),
                        verifier.prepared_cells(),
                        "{name} {build:?}"
                    );
                    let built = pre.commit(StackPlace::Host).expect("commits");
                    assert_eq!(
                        built.artifacts.program_id, committed.artifacts.program_id,
                        "{name} {build:?}: the verifier's identity"
                    );
                    assert_eq!(
                        roots(&built.artifacts),
                        roots(&committed.artifacts),
                        "{name} {build:?}: the verifier's stack roots"
                    );
                }
            }
        }
    }
}

/// ★ PIN: the tiled columns on the pool (the builder on the whole pool once
/// the base returned) are the tiled columns on one thread, cell for cell, for
/// tables narrower and wider than a tile's rows, chunks read in place at an
/// offset, and padding.
#[test]
fn the_tiled_columns_on_the_pool_are_the_tiled_columns() {
    use super::wlfm::{TILE_ROWS, group_columns_tiled, group_columns_tiled_par};
    for (width, total, rows, padded) in [
        (1usize, 8usize, 0..8usize, 8usize),
        (3, 5, 0..5, 8),
        (7, 3 * TILE_ROWS + 17, 0..3 * TILE_ROWS + 17, 4 * TILE_ROWS),
        (
            5,
            3 * TILE_ROWS,
            TILE_ROWS + 3..2 * TILE_ROWS + 9,
            2 * TILE_ROWS,
        ),
        (4, 16, 6..6, 4),
    ] {
        let data = table(width, total);
        let one = group_columns_tiled(&data, width, rows.clone(), padded);
        let pool = group_columns_tiled_par(&data, width, rows.clone(), padded);
        assert!(one == pool, "width {width} rows {rows:?} padded {padded}");
    }
    assert!(group_columns_tiled_par(&[], 0, 0..0, 4).is_empty());
}

/// ★ PIN: a level's host part watching the base's return
/// (`LAMBDA_VM_LEVELS_BUILDER_WHOLE_POOL`) is today's prepare whether the base
/// returned before its first table (every table's columns on the pool) or
/// never (every table on one thread), tiled or not, under both families: the
/// same stacks column for column and the same committed identity; the watch's
/// note says which.
#[test]
fn a_prepare_watching_the_base_is_the_prepare() {
    let _natural = crate::lfm::wlfm::canon_tiers::natural_here();
    use super::wlfm::{
        StackPlace, WlfmLevers, WlfmRate, prepare_wlfm_tiled, take_whole_pool_note, watch_base,
    };
    use std::sync::{Arc, atomic::AtomicBool};
    let _chunks = test_format::set_chunk_log(2);
    {
        let program = super::b3l_wlfm_tests::honest();
        let levers = WlfmLevers::DEFAULT;
        for tiled in [false, true] {
            let prepare = || {
                prepare_wlfm_tiled(&program, HASHER, WlfmRate::Two, levers, None, tiled)
                    .expect("prepares")
            };
            let today = prepare();
            for returned in [false, true] {
                let watched = {
                    let _watch = watch_base(Arc::new(AtomicBool::new(returned)));
                    let _ = take_whole_pool_note();
                    prepare()
                };
                let note = take_whole_pool_note().expect("the watch's note");
                assert!(note.tables > 0);
                if returned {
                    assert_eq!(note.tables_before, 0, "BLAKE3 tiled {tiled}: {note:?}");
                    assert!(note.seen_at.is_some());
                } else {
                    assert_eq!(note.tables_before, note.tables, "BLAKE3: {note:?}");
                    assert!(note.seen_at.is_none());
                }
                let (a, b) = (
                    today.stack_columns_for_test().expect("stacks"),
                    watched.stack_columns_for_test().expect("stacks"),
                );
                assert!(
                    a == b,
                    "BLAKE3 tiled {tiled} returned {returned}: the same stacks"
                );
                assert_eq!(today.prepared_cells(), watched.prepared_cells());
                let watched = watched.commit(StackPlace::Host).expect("commits");
                let ours = prepare().commit(StackPlace::Host).expect("commits");
                assert_eq!(
                    ours.artifacts.program_id, watched.artifacts.program_id,
                    "BLAKE3 tiled {tiled} returned {returned}: the same committed identity"
                );
            }
        }
        assert!(
            take_whole_pool_note().is_none(),
            "an unwatched prepare leaves no note"
        );
    }
}

// =============================================================================
// Step 4: the two packs at once
// =============================================================================

/// ★ PIN: a level's two packs made at once are the packs made in turn: the
/// same chip prefixes table for table and the same narrow pack stack for
/// stack, under both families, and the knob's words.
#[test]
fn the_packs_at_once_are_the_packs_in_turn() {
    let _natural = crate::lfm::wlfm::canon_tiers::natural_here();
    use super::levels::{PACKS_BESIDE_ENV, packs_beside, prepare_level_packs};
    use super::wlfm::set_narrow_commit_for_test;
    struct Restore;
    impl Drop for Restore {
        fn drop(&mut self) {
            set_narrow_commit_for_test(None);
        }
    }
    assert_eq!(PACKS_BESIDE_ENV, "LAMBDA_VM_LEVELS_PACKS_BESIDE");
    if std::env::var_os(PACKS_BESIDE_ENV).is_none() {
        assert!(packs_beside(), "on by default");
    }
    let _restore = Restore;
    let _records = test_format::set_chip_records(true);
    set_narrow_commit_for_test(Some(true));
    {
        let program = super::b3l_wlfm_tests::honest();
        let [in_turn, at_once] = [false, true].map(|beside| {
            prepare_level_packs(&program, None, beside)
                .unwrap_or_else(|e| panic!("BLAKE3 beside {beside}: prepares: {e}"))
        });
        assert!(
            in_turn.chip_prefixes_for_test().iter().any(Option::is_some),
            "BLAKE3: chip prefixes made"
        );
        assert!(
            in_turn.chip_prefixes_for_test() == at_once.chip_prefixes_for_test(),
            "BLAKE3: the same prefixes"
        );
        let packs = in_turn.narrow_packs_for_test();
        assert!(
            !packs.is_empty() && packs.iter().all(Option::is_some),
            "BLAKE3: every stack packed"
        );
        assert_eq!(
            packs,
            at_once.narrow_packs_for_test(),
            "BLAKE3: the same packs"
        );
    }
}

// =============================================================================
// Level 2 beside its preparation (levels::next_beside)
// =============================================================================

/// The arena's marks the beside tests cut [`arena`] at: a front and two
/// groups.
const MARKS: [u32; 3] = [8, 16, (4 * CHAINS) as u32];

/// [`arena`]'s pieces at [`MARKS`], in `order`, on a channel whose sender is
/// dropped once they are sent.
fn pieces_in(order: &[usize]) -> std::sync::mpsc::Receiver<(usize, Vec<LfmWord>)> {
    let words = arena();
    let (tx, rx) = std::sync::mpsc::channel();
    for &i in order {
        let start = if i == 0 { 0 } else { MARKS[i - 1] as usize };
        tx.send((i, words[start..MARKS[i] as usize].to_vec()))
            .expect("sends");
    }
    rx
}

/// A preparation that fails fails level 2 beside it without hanging: the
/// pieces never come (their sender dropped), the call returns the
/// preparation's refusal, and a receiver of the early commit finds its
/// channel closed.
#[test]
fn a_failing_prepare_fails_level_2_beside_without_hanging() {
    let _natural = crate::lfm::wlfm::canon_tiers::natural_here();
    use super::levels::{StreamOpts, prepare_and_stream, prepare_level};

    let program = program(true);
    super::wlfm::canon_tiers::publish_natural(&program);
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    // A round form no chain takes: the preparation refuses it.
    let err = prepare_and_stream(
        &program,
        &MARKS,
        || prepare_level(&program, Some(0)),
        pieces_in(&[]),
        std::time::Instant::now(),
        StreamOpts::default(),
        Some(tx),
    )
    .err()
    .expect("refused");
    assert!(err.contains("round form"), "{err}");
    assert!(rx.recv().is_err(), "the early channel closed");
}

// =============================================================================
// Waves in program order (levels::waves_in_order)
// =============================================================================

/// The lean compressions a tapped streamed execution of [`program`] reports,
/// its pieces at [`MARKS`] landing in `order`, its waves in program order or
/// level by level: every `(row, values)` the waves tapped, sorted by row.
fn tapped_compressions(program: &LfmProgram, order: &[usize], in_order: bool) -> Vec<String> {
    let words = arena();
    let pieces: Vec<ArenaPiece> = (0..MARKS.len())
        .map(|i| {
            let start = if i == 0 { 0 } else { MARKS[i - 1] };
            ArenaPiece {
                arena: 0,
                start,
                len: MARKS[i] - start,
                group: i,
            }
        })
        .collect();
    let mut ex =
        StreamedExecution::new_pieced_in_order(program, pieces.clone(), true, true, true, in_order)
            .expect("starts");
    let mut tapped = ex.take_lean_tap();
    for &i in order {
        let p = pieces[i];
        ex.land_piece(
            p.group,
            &words[p.start as usize..(p.start + p.len) as usize],
        )
        .expect("lands");
        tapped.extend(ex.take_lean_tap());
    }
    ex.finish().expect("finishes");
    tapped.sort_by_key(|(row, _)| *row);
    tapped.iter().map(|t| format!("{t:?}")).collect()
}

/// In-order waves tap every lean compression exactly once, the same rows and
/// values as the level-order waves, in any landing order.
#[test]
fn in_order_waves_tap_every_compression_once() {
    let program = program(true);
    let n = program.groups.b3l.real_rows;
    assert!(n > 0, "compressions");
    for order in [[0, 1, 2], [2, 0, 1], [1, 2, 0]] {
        let level = tapped_compressions(&program, &order, false);
        let in_order = tapped_compressions(&program, &order, true);
        assert_eq!(in_order.len(), n, "{order:?}: every compression once");
        let mut rows: Vec<&String> = in_order.iter().collect();
        rows.dedup();
        assert_eq!(rows.len(), n, "{order:?}: none twice");
        assert_eq!(level, in_order, "{order:?}: the level-order waves' taps");
    }
}

/// ★ Route 2's keyed per-family cuts ([`super::wlfm::ChipCuts`], S2): a level whose levers cut one
/// chip (the base ALU) below the build's cut lays that chip out in several tables and every other
/// chip as before; it proves and verifies natively, and its parent's leg executes over its proof
/// (the parent reads the cut from the child's artifacts). The cut is a verifier constant: the
/// uncut levers' artifacts (another shape, another identity) refuse the keyed proof, and the keyed
/// artifacts refuse the uncut proof. Production's levels take theirs from
/// [`super::levels::level_cuts`]: level 1 the base ALU at 2^20, level 2 the extension ALU at 2^19.
/// A program's lean tail ([`LfmProgram::lean_tail`], route 2's level 1 at 2^16) cuts its lean
/// tables at both sides: a tailed fixture level proves and verifies natively, its identity differs,
/// and the untailed artifacts refuse its proof (and the tailed ones the untailed proof). The
/// fixture's lean families are short, so the tail that moves them is the largest below the format's
/// that changes the shape; [`super::b3l_tables::ROUTE2_L1_TAIL_LOG`] against the format's on rows
/// in [2^12, 2^16) is the unit check after it.
#[test]
fn a_lean_tail_proves_verifies_and_binds_the_shape() {
    let _natural = crate::lfm::wlfm::canon_tiers::natural_here();
    use super::b3l_tables::{B3lShape, MIN_CHUNK_LOG, ROUTE2_L1_TAIL_LOG, TAIL_LOG};
    use super::wlfm::{WlfmLevers, WlfmRate, build_wlfm_under, prove_wlfm, verify_wlfm};
    let _fast = test_format::set(Some(2));
    let fixture = |t: Option<u32>| super::b3l_wlfm_tests::honest().with_lean_tail(t);
    let plain_program = fixture(None);
    let shape_at = |t: Option<u32>| B3lShape::of_program(&fixture(t));
    let tail = (MIN_CHUNK_LOG + 1..=ROUTE2_L1_TAIL_LOG)
        .rev()
        .find(|&t| shape_at(Some(t)) != shape_at(None))
        .expect("some tail moves the fixture's lean shape");
    let tailed_program = fixture(Some(tail));
    let build = |p: &LfmProgram| {
        build_wlfm_under(p, HASHER, WlfmRate::Two, WlfmLevers::DEFAULT, true)
            .expect("the lean fixture builds")
    };
    let (plain, tailed) = (build(&plain_program), build(&tailed_program));
    println!(
        "LEAN TAIL 2^{tail}: {:?} (format {:?})",
        tailed.artifacts.b3l, plain.artifacts.b3l
    );
    assert_ne!(
        tailed.artifacts.b3l, plain.artifacts.b3l,
        "the tail moves the lean shape"
    );
    assert_ne!(
        tailed.artifacts.program_id, plain.artifacts.program_id,
        "the identity folds the lean shape"
    );
    let proof = prove_wlfm(&tailed_program, &tailed, &[]).expect("the tailed level proves");
    verify_wlfm(&tailed.artifacts, &proof, &proof.public_words).expect("and verifies natively");
    assert!(
        verify_wlfm(&plain.artifacts, &proof, &proof.public_words).is_err(),
        "the untailed artifacts refuse the tailed proof"
    );
    let other = prove_wlfm(&plain_program, &plain, &[]).expect("the untailed level proves");
    assert!(
        verify_wlfm(&tailed.artifacts, &other, &other.public_words).is_err(),
        "the tailed artifacts refuse the untailed proof"
    );
    // Route 2's tail against the format's where it matters: a family between 2^12 and 2^16 rows
    // is greedy chunks under the format, one padded chunk under 2^16.
    let n = 1500; // 10,500 round rows, 1,500 head rows
    let format = B3lShape::of_rows_with_tail(n, 0, 5000, 4100, 9000, false, None);
    let wide = B3lShape::of_rows_with_tail(n, 0, 5000, 4100, 9000, false, Some(ROUTE2_L1_TAIL_LOG));
    assert_eq!(TAIL_LOG, 12);
    assert_eq!(wide.rounds, vec![1 << 14]);
    assert_eq!(wide.muxes, vec![1 << 13]);
    assert_eq!(wide.cap_reads, vec![1 << 14]);
    assert!(format.rounds.len() > 1 && format.muxes.len() > 1 && format.cap_reads.len() > 1);
    assert_eq!(wide.heads, format.heads, "under 2^12 both take one chunk");
}

#[test]
fn keyed_chip_cuts_prove_verify_and_bind_the_shape() {
    let _natural = crate::lfm::wlfm::canon_tiers::natural_here();
    use super::compiler::{NUM_CHIPS, chip};
    use super::executor::execute;
    use super::wlfm::{
        ChipCuts, WlfmLevers, WlfmRate, build_wlfm_under, prove_wlfm, test_format, verify_wlfm,
    };
    use super::wlfm_leg::{WlfmChild, wlfm_leg_arena, wlfm_leg_program};
    let _fast = test_format::set(Some(2));
    let program = super::b3l_wlfm_tests::honest();
    let build_under = |cuts: ChipCuts| {
        build_wlfm_under(
            &program,
            HASHER,
            WlfmRate::Two,
            WlfmLevers {
                cuts,
                ..WlfmLevers::DEFAULT
            },
            true,
        )
        .expect("the lean fixture builds")
    };
    let plain = build_under(ChipCuts::NONE);
    // The fixture's tallest LFM chip (the first eight entries are chips CONST..PUBLIC, in chip
    // order; the ninth is the fixed range group), keyed at half its height.
    let (big, rows) = (0..=chip::PUBLIC)
        .map(|c| (c, plain.artifacts.lfm_chunks[c][0]))
        .max_by_key(|&(c, n)| (n, std::cmp::Reverse(c)))
        .expect("a chip");
    assert!(rows >= 2, "a chip of two rows or more: {rows}");
    let log = rows.trailing_zeros() - 1;
    let mut keyed = [None; NUM_CHIPS];
    keyed[big] = Some(log as u8);
    let cut = build_under(ChipCuts(keyed, false));
    let (a, b) = (&cut.artifacts, &plain.artifacts);
    println!(
        "KEYED CUT chip {big} at 2^{log}: {:?} (uncut {:?})",
        a.lfm_chunks[big], b.lfm_chunks[big]
    );
    assert!(
        a.lfm_chunks[big].len() > 1 && a.lfm_chunks[big].iter().all(|&n| n <= 1 << log),
        "the keyed chip is cut at its own cut"
    );
    for c in 0..a.lfm_chunks.len() {
        if c != big {
            assert_eq!(
                a.lfm_chunks[c], b.lfm_chunks[c],
                "chip {c}: the build's cut"
            );
        }
    }
    assert_eq!(b.lfm_chunks[big].len(), 1, "uncut, one table");
    assert_ne!(a.program_id, b.program_id, "the identity folds the shape");
    assert_eq!(
        a.levers().cuts,
        ChipCuts(keyed, false),
        "the artifacts keep the lever"
    );

    let proof = prove_wlfm(&program, &cut, &[]).expect("the keyed level proves");
    verify_wlfm(a, &proof, &proof.public_words).expect("and verifies natively");
    let other = prove_wlfm(&program, &plain, &[]).expect("the uncut level proves");
    assert!(
        verify_wlfm(b, &proof, &proof.public_words).is_err(),
        "the uncut verifier accepted the keyed proof"
    );
    assert!(
        verify_wlfm(a, &other, &other.public_words).is_err(),
        "the keyed verifier accepted the uncut proof"
    );

    // The parent: the leg over the keyed child executes over its proof.
    let child = WlfmChild {
        artifacts: a.without_columns(),
        num_public_words: proof.public_words.len(),
        cap_mux: None,
    };
    let leg = wlfm_leg_program(&child).expect("the leg emits");
    let arena = wlfm_leg_arena(&child, &proof).expect("the arena builds");
    execute(&leg, &[arena]).expect("the parent's leg accepts the keyed proof");

    // Split remainders (any saving, the fixture's chips are small): some chip takes two tables
    // where it took one, the level proves and verifies, and the unsplit artifacts refuse it.
    {
        let _min = test_format::set_split_min_saving(1);
        let split = build_under(ChipCuts([None; NUM_CHIPS], true));
        let (s, p) = (&split.artifacts, &plain.artifacts);
        let moved: Vec<usize> = (0..=chip::PUBLIC)
            .filter(|&c| s.lfm_chunks[c] != p.lfm_chunks[c])
            .collect();
        println!(
            "SPLIT chips {moved:?}: {:?}",
            moved
                .iter()
                .map(|&c| (&p.lfm_chunks[c], &s.lfm_chunks[c]))
                .collect::<Vec<_>>()
        );
        assert!(!moved.is_empty(), "some chip splits its remainder");
        for &c in &moved {
            assert_eq!(
                s.lfm_chunks[c].len(),
                p.lfm_chunks[c].len() + 1,
                "chip {c}: one more table"
            );
            assert!(
                s.lfm_chunks[c].iter().sum::<usize>() < p.lfm_chunks[c].iter().sum::<usize>(),
                "chip {c}: fewer padded rows"
            );
        }
        assert_ne!(
            s.program_id, p.program_id,
            "the identity folds the split shape"
        );
        let proof = prove_wlfm(&program, &split, &[]).expect("the split level proves");
        verify_wlfm(s, &proof, &proof.public_words).expect("and verifies natively");
        assert!(
            verify_wlfm(p, &proof, &proof.public_words).is_err(),
            "the unsplit artifacts refuse the split proof"
        );
    }

    // The production key: level 1 base and extension ALU and lanes 2^20 with split remainders,
    // level 2 extension ALU 2^19, nothing else.
    let l1 = super::levels::level_cuts(1);
    let l2 = super::levels::level_cuts(2);
    if crate::block_whir::ROUTE2_SLOT_GROUPS {
        assert_eq!(l1.log_for(Some(chip::BALU), 22), 20);
        assert_eq!(l1.log_for(Some(chip::XALU), 22), 20);
        assert_eq!(l1.log_for(Some(chip::LANES), 22), 20);
        assert!(l1.1, "level 1 splits its remainders");
        assert!(!l2.1, "level 2 does not");
        assert_eq!(l2.log_for(Some(chip::XALU), 22), 19);
        assert_eq!(l1.log_for(Some(chip::SELECT), 22), 22);
        assert_eq!(l2.log_for(Some(chip::BALU), 22), 22);
        assert_eq!(super::levels::level_cuts(3), ChipCuts::NONE);
    }
    assert_eq!(
        super::levels::levers_bound(
            super::levels::DEFAULT_BLOCK_LAST,
            super::levels::ChainKind::Unbound,
            1,
            false
        )
        .cuts,
        ChipCuts::NONE,
        "an unbound chain takes no keyed cut"
    );
}

/// ★ Closing chain piece 1 (design D-ROUTE2-CLOSING D-b): the chain's KIND, not "bound", decides
/// the binding and the keyed cuts. Today's chain is unchanged (digested non-last levels, the last
/// evaluated and bound, the keyed cuts); the fixed chain closes every non-last level
/// (`Closing`), evaluates the last unbound and takes the SAME keyed cuts; the unbound chain takes
/// none. The level above a closing level is the fixed chain's. A closing level refuses a
/// statement (`check_bound`). The mutant (cuts keyed on a statement, today's rule) drops the fixed
/// chain's cuts: the cut assertion is load-bearing.
#[test]
fn the_fixed_chain_kind_closes_its_levels_and_takes_the_keyed_cuts() {
    let _natural = crate::lfm::wlfm::canon_tiers::natural_here();
    use super::levels::{
        CUTS_ON_STATEMENT_ONLY, ChainKind, DEFAULT_BLOCK_LAST, level_cuts, levers_bound, levers_for,
    };
    use super::wlfm::{ChipCuts, WlfmPrep, WlfmRate, build_wlfm_under, check_bound, test_format};
    let last = DEFAULT_BLOCK_LAST;
    let id = [7u8; multilinear::whir_hash::WHIR_DIGEST_BYTES];
    assert_eq!(
        levers_for(last, true).prep,
        WlfmPrep::Evaluated,
        "the default last level is host-evaluated"
    );
    for index in 1..=2 {
        let b = levers_bound(last, ChainKind::Bound(id), index, false);
        assert_eq!(b.prep, WlfmPrep::Digested, "today's level {index}");
        assert_eq!(b.cuts, level_cuts(index), "today's level {index} cuts");
        let f = levers_bound(last, ChainKind::FixedClosing, index, false);
        assert_eq!(f.prep, WlfmPrep::Closing, "the fixed chain's level {index}");
        assert_eq!(
            f.cuts,
            level_cuts(index),
            "the fixed chain's level {index} cuts"
        );
    }
    assert_eq!(
        levers_bound(last, ChainKind::Bound(id), 3, true).prep,
        WlfmPrep::EvaluatedBound
    );
    let fixed_last = levers_bound(last, ChainKind::FixedClosing, 3, true);
    assert_eq!(
        fixed_last.prep,
        WlfmPrep::Evaluated,
        "the fixed chain's last level is unbound"
    );
    assert_eq!(fixed_last.cuts, level_cuts(3));
    assert_eq!(
        levers_bound(last, ChainKind::Unbound, 1, false).cuts,
        ChipCuts::NONE
    );
    assert_eq!(ChainKind::from(Some(id)), ChainKind::Bound(id));
    assert_eq!(ChainKind::from(None), ChainKind::Unbound);
    // The mutant: cuts keyed on a statement (today's rule) leave the fixed chain uncut.
    if crate::block_whir::ROUTE2_SLOT_GROUPS {
        CUTS_ON_STATEMENT_ONLY.with(|c| c.set(true));
        let m = levers_bound(last, ChainKind::FixedClosing, 1, false);
        CUTS_ON_STATEMENT_ONLY.with(|c| c.set(false));
        assert_ne!(
            m.cuts,
            level_cuts(1),
            "the mutant's fixed level 1 takes no keyed cut (the assertion above is load-bearing)"
        );
        assert_eq!(m.cuts, ChipCuts::NONE);
    }
    // A closing level from the fixed chain's levers: the level above it is the fixed chain's, and
    // it refuses a statement.
    let _fast = test_format::set(Some(2));
    let program = super::b3l_wlfm_tests::honest();
    let closing = build_wlfm_under(
        &program,
        HASHER,
        WlfmRate::Two,
        levers_bound(last, ChainKind::FixedClosing, 1, false),
        true,
    )
    .expect("the lean fixture builds on a closing stack");
    assert_eq!(closing.artifacts.prep, WlfmPrep::Closing);
    // In a design B change U build a closing level is a tier chain's: the fixed chain is not there
    // (its route refuses by name).
    let above = if super::designb_tier::TIER_KEY {
        ChainKind::TierClosing
    } else {
        ChainKind::FixedClosing
    };
    assert_eq!(ChainKind::after(&closing.artifacts), above);
    check_bound(&closing.artifacts).expect("an unbound closing level");
    let mut stated = closing.artifacts.without_columns();
    stated.bound = Some(id);
    let e = check_bound(&stated).expect_err("a closing level bound to a statement");
    assert!(e.contains("is bound to a statement"), "{e}");
}

/// The fixed chain's lean tail (key version 7): [`super::levels::chain_lean_tail`] gives route 2's
/// fixed chain tail 2^16 from level 3 on and every other level what it had (today's chain, the fixed
/// chain's levels 1 and 2, the unbound chain). (a) The level program `next_program` makes over a
/// closing child is cut at tail 2^16 at level 3 (its lean tables' count and heights are the tail-16
/// cut of its rows) and at the format's tail at level 2. (b) The depth-3 guard bounds that layout:
/// its body bound, on the level prepared from the level-3 program as the fixed chain's last, is
/// the tight bound of the tables that level proves. The mutant, a guard computed on the same
/// program at the format's tail, bounds another table list (another count, another bound).
///
/// Not in a design B change U build: the fixed chain is not there, and the level above a closing
/// level is a tier chain's, with another lean tail.
#[cfg(not(all(feature = "tier-key", not(feature = "blake2b-320"))))]
#[test]
fn the_fixed_chains_levels_from_3_take_tail_16_and_the_guard_bounds_that_layout() {
    let _natural = crate::lfm::wlfm::canon_tiers::natural_here();
    use super::b3l_tables::{B3lShape, ROUTE2_FIXED_UPPER_TAIL_LOG};
    use super::levels::{
        ChainKind, DEFAULT_BLOCK_LAST, chain_lean_tail, fixed_depth3_body_bound, level_lean_tail,
        levers_bound, next_program,
    };
    use super::wlfm::{WlfmRate, build_wlfm_under, prepare_wlfm_rounds};
    use super::wlfm_leg::WlfmChild;
    let id = [7u8; multilinear::whir_hash::WHIR_DIGEST_BYTES];
    assert_eq!(ROUTE2_FIXED_UPPER_TAIL_LOG, 16);
    for index in 1..=5 {
        let old = level_lean_tail(index);
        assert_eq!(
            chain_lean_tail(ChainKind::Bound(id), index),
            old,
            "today's level {index}"
        );
        assert_eq!(
            chain_lean_tail(ChainKind::Unbound, index),
            old,
            "unbound level {index}"
        );
        let fixed = chain_lean_tail(ChainKind::FixedClosing, index);
        if index >= 3 {
            assert_eq!(fixed, Some(16), "the fixed chain's level {index}");
        } else {
            assert_eq!(fixed, old, "the fixed chain's level {index}");
        }
    }
    // A closing child: the lean fixture under the fixed chain's level-1 levers (no proof: a leg
    // program reads its child's shape and word count only).
    let fast = test_format::set(Some(2));
    let last = DEFAULT_BLOCK_LAST;
    let fixture = super::b3l_wlfm_tests::honest();
    let closing = build_wlfm_under(
        &fixture,
        HASHER,
        WlfmRate::Two,
        levers_bound(last, ChainKind::FixedClosing, 1, false),
        true,
    )
    .expect("the lean fixture builds on a closing stack");
    let child = WlfmChild {
        artifacts: closing.artifacts.without_columns(),
        num_public_words: fixture.public_len as usize,
        cap_mux: None,
    };
    assert_eq!(ChainKind::after(&child.artifacts), ChainKind::FixedClosing);
    let (p2, _) = next_program(&child, 2, false).expect("level 2 emits");
    let (p3, _) = next_program(&child, 3, false).expect("level 3 emits");
    assert_eq!(
        p2.lean_tail, None,
        "the fixed chain's level 2: the format's tail"
    );
    assert_eq!(
        p3.lean_tail,
        Some(16),
        "the fixed chain's level 3: tail 2^16"
    );
    let format = next_program(&child, 3, false)
        .expect("level 3 emits")
        .0
        .with_lean_tail(None);
    // (a) the level-3 program's lean tables are its rows cut at 2^16.
    // Both lean families' rows: under a BLAKE2b hash the leg's compressions are B2L rows.
    let rows = |p: &LfmProgram| {
        let g = &p.groups;
        (
            g.b3l.real_rows,
            g.b2l.real_rows,
            g.mux.real_rows,
            g.cap.real_rows,
            g.cap_read.real_rows,
        )
    };
    let (c, b2, m, k, r) = rows(&p3);
    let (wide, narrow) = (B3lShape::of_program(&p3), B3lShape::of_program(&format));
    assert_eq!(
        wide,
        B3lShape::of_rows_with_tail(c, b2, m, k, r, false, Some(16))
    );
    assert_eq!(
        narrow,
        B3lShape::of_rows_with_tail(c, b2, m, k, r, false, None)
    );
    let count = |s: &B3lShape| {
        s.rounds.len()
            + s.heads.len()
            + s.b2l_rounds().len()
            + s.b2l_heads().len()
            + s.muxes.len()
            + s.caps.len()
            + s.cap_reads.len()
    };
    println!(
        "FIXED TAIL level 3 rows ({c}, {b2}, {m}, {k}, {r}): tail 16 {wide:?} ({} tables), tail 12 {narrow:?} ({} tables)",
        count(&wide),
        count(&narrow)
    );
    assert!(
        count(&wide) < count(&narrow),
        "tail 2^16 takes fewer lean tables"
    );
    // (b) the guard's bound on the level the chain prepares from each program, as its last (at the
    // format's query count: the WHIR round form refuses the fast format's).
    drop(fast);
    let level3 = |p: &LfmProgram| {
        let levers = levers_bound(last, ChainKind::FixedClosing, 3, true);
        prepare_wlfm_rounds(p, HASHER, last.rate, levers, Some(3))
            .expect("level 3 prepares as the last")
            .artifacts()
            .clone()
    };
    let (proved, mutant) = (level3(&p3), level3(&format));
    assert_eq!(proved.b3l, wide, "the level proves the tail-16 tables");
    let bound = fixed_depth3_body_bound(&proved).expect("the guard's bound");
    let other = fixed_depth3_body_bound(&mutant).expect("the mutant's bound");
    println!(
        "FIXED TAIL guard: {} tables bound {bound} B; at the format's tail {} tables bound {other} B",
        proved.table_num_vars.len(),
        mutant.table_num_vars.len()
    );
    assert!(
        proved.table_num_vars.len() < mutant.table_num_vars.len() && bound < other,
        "a guard at the format's tail bounds another layout (the test is load-bearing)"
    );
}

/// N6 and D-ROUTE2-DEPTH3-GUARD: the wrap's first level is a constant of the chain kind: 2 for
/// today's and the unbound chain (today's chain unchanged), 3 for route 2's fixed chain, which
/// wraps there only under the depth-3 guard, at level 4 otherwise.
#[test]
fn the_fixed_chain_wraps_no_earlier_than_level_3_under_the_guard() {
    use super::levels::{ChainKind, FIXED_DEPTH3_LEVEL, wrap_min_level};
    assert_eq!(
        wrap_min_level(ChainKind::Bound(
            [3; multilinear::whir_hash::WHIR_DIGEST_BYTES]
        )),
        2,
        "today's chain"
    );
    assert_eq!(wrap_min_level(ChainKind::Unbound), 2);
    assert_eq!(FIXED_DEPTH3_LEVEL, 3);
    assert_eq!(
        wrap_min_level(ChainKind::FixedClosing),
        FIXED_DEPTH3_LEVEL,
        "the fixed chain"
    );
}

/// D-ROUTE2-DEPTH3-GUARD test (f): the line's arithmetic. A body bound that puts the file exactly
/// at the line wraps at level 3; one byte more goes to level 4. The constants are pinned: the frame
/// is the two headers (18 B), the statement cap is 2,048 B,
/// and the line is 307,200 B (614,400 B under `security-160`).
#[test]
fn the_depth3_line_is_inclusive_and_one_byte_over_is_depth_4() {
    use super::levels::{FIXED_FILE_FRAME, FIXED_FILE_LINE, fits_under};
    use super::levels_file::FIXED_STATEMENT_CAP;
    assert_eq!(
        (FIXED_FILE_FRAME, FIXED_STATEMENT_CAP, FIXED_FILE_LINE),
        (
            18,
            2_048,
            if cfg!(feature = "security-160") {
                614_400
            } else {
                307_200
            }
        )
    );
    let at = FIXED_FILE_LINE - FIXED_FILE_FRAME - FIXED_STATEMENT_CAP;
    assert!(fits_under(at, FIXED_FILE_LINE), "at the line: depth 3");
    assert!(
        !fits_under(at + 1, FIXED_FILE_LINE),
        "one byte over: depth 4"
    );
    assert!(fits_under(at - 1, FIXED_FILE_LINE));
}

/// D-ROUTE2-DEPTH3-GUARD test (l): the depth guard and the wire bound it calls read no
/// environment word (the depth is a verifier constant of (ELF, S0)): a source scan of
/// `fits_under`, `fixed_depth3_fits`, `TightShape`'s impl, `tight_rounds`, `reduce_proof_bytes`,
/// `tight_bytes_max`, `bus_sides`, `idle_buses` and `known_zero_factors`.
#[test]
fn the_depth3_guard_and_the_wire_bound_read_no_environment_word() {
    fn body<'a>(src: &'a str, start: &str, end: &str) -> &'a str {
        let at = src
            .find(start)
            .unwrap_or_else(|| panic!("{start} not found"));
        let len = src[at..]
            .find(end)
            .unwrap_or_else(|| panic!("{start}: no end"));
        &src[at..at + len]
    }
    let levels = include_str!("levels.rs");
    let wire = include_str!("wire.rs");
    let bodies = [
        body(levels, "pub(crate) fn fits_under(", "\n}\n"),
        body(levels, "pub(crate) fn fixed_depth3_fits(", "\n}\n"),
        body(levels, "pub(crate) fn fixed_depth3_body_bound(", "\n}\n"),
        body(levels, "pub(crate) fn chain_lean_tail(", "\n}\n"),
        body(wire, "impl TightShape {", "\n}\n"),
        body(wire, "fn tight_rounds(", "\n}\n"),
        body(wire, "fn reduce_proof_bytes(", "\n}\n"),
        body(wire, "pub(crate) fn tight_bytes_max(", "\n}\n"),
        body(wire, "pub(crate) fn bus_sides(", "\n}\n"),
        body(wire, "pub(crate) fn idle_buses(", "\n}\n"),
        body(wire, "pub(crate) fn known_zero_factors(", "\n}\n"),
    ];
    for b in bodies {
        assert!(b.len() > 40, "an empty body: {b}");
        for word in ["env::var", "std::env", "var_os", "getenv", "poc_", "knob"] {
            assert!(
                !b.contains(word),
                "{word} in {}",
                b.lines().next().unwrap_or("")
            );
        }
    }
}
