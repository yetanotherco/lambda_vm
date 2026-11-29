//! Laptop gates for the levels' host chain steps: the knobs' words, and each
//! reworked piece against the path it replaces. Step 1
//! (`LAMBDA_VM_LEVELS_FILL_PARTS`): a fill's three parts at once give the
//! fill in series (the same tables, the same level proof bytes, every one
//! verifying), honour the thread's lean holding, and fail as the series fill
//! fails. Step 2 (`LAMBDA_VM_LEVELS_COMMIT_NEXT_EARLY`) moves only when the
//! driver commits; its identity is a box-tier driver test
//! (`levels_tests::the_blake3_driver_committing_level_2_early_proves_the_same_level_bytes`).
//! Step 3 (`LAMBDA_VM_LEVELS_COLUMNS_TILED`): the tiled columns are today's
//! cell for cell, and a build's host part made by tiles, its chips' chunks
//! read in place, is today's stack for stack. Step 4
//! (`LAMBDA_VM_LEVELS_PACKS_BESIDE`): a level's chip prefixes and narrow packs
//! made at once are the ones made in turn.

use crate::tables::types::FE;

use super::b3l_tables::{B3lHold, LeanFillBeside, test_hold};
use super::builder::{B3Block, B3Cv, Cell, LfmBuilder};
use super::compiler::{LfmProgram, compile};
use super::edsl::WrapHash;
use super::executor::{ArenaPiece, LfmExecution, StreamedExecution, execute};
use super::proof::{LfmFilled, lfm_fill_executed_parts, take_fill_split, take_lean_parts};
use super::wlfm::{
    WlfmProving, WlfmRate, build_wlfm, prove_wlfm_traces_as, test_format, verify_wlfm,
};
use super::wlfm_knobs::knob_word_on;
use super::wlfm_tests::HASHER;
use super::word::LfmWord;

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

/// The program executed over [`arena`] in one streamed piece with its
/// compressions tapped, and its lean tables' prefill made from the taps.
fn tapped_prefill(program: &LfmProgram) -> (LfmExecution, super::b3l_tables::LeanPrefilled) {
    let words = arena();
    let piece = ArenaPiece {
        arena: 0,
        start: 0,
        len: words.len() as u32,
        group: 0,
    };
    let mut ex = StreamedExecution::new_pieced_tapped(program, vec![piece], &HASHER, true)
        .expect("a tapped pieced execution starts");
    let mut fill = LeanFillBeside::new(program);
    fill.feed(&ex.take_lean_tap());
    ex.land_piece(0, &words).expect("the piece lands");
    fill.feed(&ex.take_lean_tap());
    let exec = ex.finish().expect("the execution finishes");
    (exec, fill.finish().expect("every compression fed"))
}

fn fill(
    program: &LfmProgram,
    exec: LfmExecution,
    hold_chips: bool,
    lean: Option<super::b3l_tables::LeanPrefilled>,
    at_once: bool,
) -> LfmFilled {
    lfm_fill_executed_parts(
        program,
        exec,
        HASHER,
        0.0,
        &Vec::new(),
        hold_chips,
        lean,
        at_once,
    )
}

/// The level proof of `filled`, verified; its bytes.
fn proof_bytes(program: &LfmProgram, filled: LfmFilled, proving: WlfmProving) -> Vec<u8> {
    let built = build_wlfm(program, HASHER, WlfmRate::Two).expect("the W-LFM build");
    let proof = prove_wlfm_traces_as(&built, filled, true, proving).expect("proves");
    verify_wlfm(&built.artifacts, &proof, &proof.public_words).expect("verifies");
    rkyv::to_bytes::<rkyv::rancor::Error>(&proof)
        .expect("serializes")
        .to_vec()
}

/// The lean tables' shapes, table by table: rows, columns, held as records.
fn lean_shape(filled: &mut LfmFilled) -> Vec<(usize, usize, bool)> {
    let Some(t) = filled.b3l_mut() else {
        return Vec::new();
    };
    t.rounds
        .iter()
        .chain(&t.heads)
        .chain(core::iter::once(&t.table))
        .chain(&t.muxes)
        .chain(&t.caps)
        .chain(&t.cap_reads)
        .map(|h| (h.rows(), h.cols(), h.is_records()))
        .collect()
}

// =============================================================================
// The knobs
// =============================================================================

/// The driver-read knobs are named and on by default. `1` turns one on and
/// `0` off, and a test's override is this thread's alone.
#[test]
fn the_chain_knobs_are_named_and_on_by_default() {
    use super::levels::{
        COMMIT_NEXT_EARLY_ENV, FILL_PARTS_ENV, NEXT_BESIDE_ENV, WAVES_IN_ORDER_ENV,
        commit_next_early, fill_parts, next_beside, set_commit_next_early_for_test,
        set_fill_parts_for_test, set_next_beside_for_test, set_waves_in_order_for_test,
        waves_in_order,
    };
    use super::wlfm::COLUMNS_TILED_ENV;
    use super::wlfm_knobs::{knob_word_two_card, two_cards};
    if !cfg!(feature = "cuda") {
        assert!(!two_cards(), "two cards without a device build");
    }
    assert_eq!(FILL_PARTS_ENV, "LAMBDA_VM_LEVELS_FILL_PARTS");
    assert_eq!(COMMIT_NEXT_EARLY_ENV, "LAMBDA_VM_LEVELS_COMMIT_NEXT_EARLY");
    assert_eq!(COLUMNS_TILED_ENV, "LAMBDA_VM_LEVELS_COLUMNS_TILED");
    assert_eq!(NEXT_BESIDE_ENV, "LAMBDA_VM_LEVELS_NEXT_BESIDE");
    if std::env::var_os(NEXT_BESIDE_ENV).is_none() {
        assert!(next_beside(), "next beside is on by default");
    }
    assert_eq!(WAVES_IN_ORDER_ENV, "LAMBDA_VM_LEVELS_WAVES_IN_ORDER");
    if std::env::var_os(WAVES_IN_ORDER_ENV).is_none() {
        assert!(waves_in_order(), "waves in order is on by default");
    }
    if std::env::var_os(FILL_PARTS_ENV).is_none() {
        assert!(fill_parts(), "fill parts is on by default");
    }
    if std::env::var_os(COMMIT_NEXT_EARLY_ENV).is_none() {
        assert!(commit_next_early(), "commit next early is on by default");
    }
    for (word, on) in [
        (None, None),
        (Some(""), None),
        (Some("on"), None),
        (Some("true"), None),
        (Some("0"), Some(false)),
        (Some(" 0 "), Some(false)),
        (Some("1"), Some(true)),
        (Some(" 1 "), Some(true)),
    ] {
        assert_eq!(knob_word_two_card(word), on, "{word:?}");
    }
    for (word, on) in [
        (None, false),
        (Some(""), false),
        (Some("0"), false),
        (Some("on"), false),
        (Some("true"), false),
        (Some("1"), true),
        (Some(" 1 "), true),
    ] {
        assert_eq!(knob_word_on(word), on, "{word:?}");
    }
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
    if [
        FILL_PARTS_ENV,
        COMMIT_NEXT_EARLY_ENV,
        NEXT_BESIDE_ENV,
        WAVES_IN_ORDER_ENV,
    ]
    .iter()
    .all(|k| std::env::var_os(k).is_none())
    {
        assert_eq!(
            other,
            (true, true, true, true),
            "another thread reads the knobs"
        );
    }
}

// =============================================================================
// Step 1: the fill's parts at once
// =============================================================================

/// ★ PIN: the fill's three parts at once are the fill in series: the same
/// lean tables (shape for shape, the selects' and caps' among them) and the
/// same level proof bytes, every proof verifying, with the chips filled and
/// held as their records, the lean tables filled here and (held as records)
/// prefilled beside the execution, held and streamed proving, under both
/// lean holdings.
#[test]
fn the_fill_parts_at_once_are_the_fill_in_series() {
    let _fast = test_format::set(Some(2));
    let program = program(true);
    assert!(program.groups.b3l.real_rows > 0, "compressions");
    assert!(program.groups.mux.real_rows > 0, "one-output selects");
    assert!(
        program.groups.cap.real_rows > 0 && program.groups.cap_read.real_rows > 0,
        "caps"
    );
    let words = arena();
    for hold in [B3lHold::Narrow, B3lHold::Records] {
        let _hold = test_hold::set(hold);
        // A prefill is made only where the lean tables are held as their
        // records (the driver's `lean_beside`).
        let prefills: &[bool] = if hold == B3lHold::Records {
            &[false, true]
        } else {
            &[false]
        };
        let cases = prefills.iter().flat_map(|&prefill| {
            [
                (false, prefill, WlfmProving::Held),
                (false, prefill, WlfmProving::Streamed),
                (true, prefill, WlfmProving::Streamed),
            ]
        });
        for (hold_chips, prefill, proving) in cases {
            let what = format!("{hold:?}, chips held {hold_chips}, prefill {prefill}, {proving:?}");
            let mut filled = [false, true].map(|at_once| {
                let (exec, lean) = if prefill {
                    let (exec, lean) = tapped_prefill(&program);
                    (exec, Some(lean))
                } else {
                    let exec =
                        execute(&program, std::slice::from_ref(&words), &HASHER).expect("executes");
                    (exec, None)
                };
                let filled = fill(&program, exec, hold_chips, lean, at_once);
                assert_eq!(
                    filled.lean_prefilled(),
                    prefill,
                    "{what}: the prefill taken"
                );
                let split = take_fill_split().expect("a fill split");
                let parts = take_lean_parts().expect("lean parts");
                assert!(split.0 >= 0.0 && split.1 >= 0.0 && parts.0 >= 0.0 && parts.1 >= 0.0);
                filled
            });
            let shapes = filled.each_mut().map(lean_shape);
            assert!(!shapes[0].is_empty(), "{what}: lean tables");
            assert_eq!(shapes[0], shapes[1], "{what}: the lean tables' shapes");
            // The thread's holding, honoured off this thread: under records
            // (and not prefilled, which holds records anyway) some round chunk
            // is a records table in both.
            if hold == B3lHold::Records {
                assert!(
                    shapes[1].iter().any(|s| s.2),
                    "{what}: rounds held as records"
                );
            } else {
                assert!(shapes[1].iter().all(|s| !s.2), "{what}: every table narrow");
            }
            let [series, at_once] = filled;
            assert_eq!(
                proof_bytes(&program, series, proving),
                proof_bytes(&program, at_once, proving),
                "{what}: the same level proof bytes"
            );
        }
    }
}

/// A program with no lean compression has no lean tables either way, and
/// the same proof bytes.
#[test]
fn the_fill_parts_at_once_without_lean_tables_are_the_fill_in_series() {
    let _fast = test_format::set(Some(2));
    let program = program(false);
    assert_eq!(program.groups.b3l.real_rows, 0);
    assert_eq!(
        program.groups.mux.real_rows + program.groups.cap.real_rows,
        0
    );
    let words = arena();
    let [series, at_once] = [false, true].map(|at_once| {
        let exec = execute(&program, std::slice::from_ref(&words), &HASHER).expect("executes");
        let mut filled = fill(&program, exec, true, None, at_once);
        assert!(filled.b3l_mut().is_none(), "no lean tables");
        filled
    });
    assert_eq!(
        proof_bytes(&program, series, WlfmProving::Streamed),
        proof_bytes(&program, at_once, WlfmProving::Streamed),
        "the same level proof bytes"
    );
}

/// A part that fails fails the fill at once as it fails it in series: the
/// same panic, raised on the caller's thread (here a mux record missing,
/// which the selects' part refuses).
#[test]
fn a_failing_part_fails_the_fill_at_once_as_in_series() {
    let program = program(true);
    let words = arena();
    let message = |at_once: bool| -> String {
        let mut exec = execute(&program, std::slice::from_ref(&words), &HASHER).expect("executes");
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
    use super::wlfm::{StackPlace, WlfmFamily, WlfmLevers, WlfmRate, prepare_wlfm_tiled};
    let _chunks = test_format::set_chunk_log(2);
    for (program, family) in [
        (super::wlfm_tests::honest(), WlfmFamily::P1),
        (super::b3l_wlfm_tests::honest(), WlfmFamily::B3),
    ] {
        let levers = WlfmLevers::with_family(family);
        let [today, tiled] = [false, true].map(|tiled| {
            prepare_wlfm_tiled(&program, HASHER, WlfmRate::Two, levers, None, tiled)
                .unwrap_or_else(|e| panic!("{family:?} tiled {tiled}: prepares: {e}"))
        });
        let (a, b) = (
            today.stack_columns_for_test().expect("stacks"),
            tiled.stack_columns_for_test().expect("stacks"),
        );
        assert!(!a.is_empty(), "{family:?}: prepared stacks");
        assert!(a == b, "{family:?}: the same stacks, column for column");
        assert_eq!(today.prepared_cells(), tiled.prepared_cells());
        let [today, tiled] =
            [today, tiled].map(|pre| pre.commit(StackPlace::Host).expect("commits"));
        assert!(
            today.artifacts.lfm_chunks.iter().any(|c| c.len() > 1),
            "{family:?}: a chip cut into chunks"
        );
        assert_eq!(today.artifacts.lfm_chunks, tiled.artifacts.lfm_chunks);
        assert_eq!(
            today.artifacts.program_id, tiled.artifacts.program_id,
            "{family:?}: the same committed identity"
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
    use super::last_level::LastLevel;
    use super::wlfm::{
        ColumnBuild, StackPlace, WlfmFamily, WlfmLevers, WlfmRate, prepare_wlfm_built,
    };
    let _chunks = test_format::set_chunk_log(2);
    let cases = [
        (
            "P1 stacked",
            super::wlfm_tests::honest(),
            WlfmLevers::with_family(WlfmFamily::P1),
        ),
        (
            "B3 stacked",
            super::b3l_wlfm_tests::honest(),
            WlfmLevers::with_family(WlfmFamily::B3),
        ),
        (
            "B3 evaluated last level",
            super::b3l_wlfm_tests::honest(),
            LastLevel::ON.levers(WlfmFamily::B3),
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
    use super::wlfm::{
        StackPlace, WlfmFamily, WlfmLevers, WlfmRate, prepare_wlfm_tiled, take_whole_pool_note,
        watch_base,
    };
    use std::sync::{Arc, atomic::AtomicBool};
    let _chunks = test_format::set_chunk_log(2);
    for (program, family) in [
        (super::wlfm_tests::honest(), WlfmFamily::P1),
        (super::b3l_wlfm_tests::honest(), WlfmFamily::B3),
    ] {
        let levers = WlfmLevers::with_family(family);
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
                    assert_eq!(note.tables_before, 0, "{family:?} tiled {tiled}: {note:?}");
                    assert!(note.seen_at.is_some());
                } else {
                    assert_eq!(note.tables_before, note.tables, "{family:?}: {note:?}");
                    assert!(note.seen_at.is_none());
                }
                let (a, b) = (
                    today.stack_columns_for_test().expect("stacks"),
                    watched.stack_columns_for_test().expect("stacks"),
                );
                assert!(
                    a == b,
                    "{family:?} tiled {tiled} returned {returned}: the same stacks"
                );
                assert_eq!(today.prepared_cells(), watched.prepared_cells());
                let watched = watched.commit(StackPlace::Host).expect("commits");
                let ours = prepare().commit(StackPlace::Host).expect("commits");
                assert_eq!(
                    ours.artifacts.program_id, watched.artifacts.program_id,
                    "{family:?} tiled {tiled} returned {returned}: the same committed identity"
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
    use super::levels::{PACKS_BESIDE_ENV, packs_beside, prepare_level_packs};
    use super::wlfm::{WlfmFamily, set_narrow_commit_for_test};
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
    for (program, family) in [
        (super::wlfm_tests::honest(), WlfmFamily::P1),
        (super::b3l_wlfm_tests::honest(), WlfmFamily::B3),
    ] {
        let [in_turn, at_once] = [false, true].map(|beside| {
            prepare_level_packs(&program, family, None, beside)
                .unwrap_or_else(|e| panic!("{family:?} beside {beside}: prepares: {e}"))
        });
        assert!(
            in_turn.chip_prefixes_for_test().iter().any(Option::is_some),
            "{family:?}: chip prefixes made"
        );
        assert!(
            in_turn.chip_prefixes_for_test() == at_once.chip_prefixes_for_test(),
            "{family:?}: the same prefixes"
        );
        let packs = in_turn.narrow_packs_for_test();
        assert!(
            !packs.is_empty() && packs.iter().all(Option::is_some),
            "{family:?}: every stack packed"
        );
        assert_eq!(
            packs,
            at_once.narrow_packs_for_test(),
            "{family:?}: the same packs"
        );
    }
}

// =============================================================================
// Level 2 beside its preparation (LAMBDA_VM_LEVELS_NEXT_BESIDE)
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

/// A prebuild's stacks, column for column, and the identity it commits to on
/// the host.
fn prebuild_identity(
    pre: super::wlfm::WlfmPrebuild,
) -> (
    Vec<Vec<multilinear::mle::Mle<crate::tables::types::GoldilocksField>>>,
    [u8; 32],
) {
    let columns = pre
        .stack_columns_for_test()
        .expect("stacks")
        .iter()
        .map(|c| c.to_vec())
        .collect();
    let build = pre.commit(super::wlfm::StackPlace::Host).expect("commits");
    (columns, build.artifacts.program_id)
}

/// The level proof of an execution `filled`, under a build of `program`
/// prepared on this thread (under its test format: ungrinded, so the bytes
/// are the execution's alone).
fn execution_bytes(program: &LfmProgram, filled: LfmFilled) -> Vec<u8> {
    let pre =
        super::levels::prepare_level(program, super::wlfm::WlfmFamily::B3, None).expect("prepares");
    let build = pre.commit(super::wlfm::StackPlace::Host).expect("commits");
    let proof = prove_wlfm_traces_as(&build, filled, true, WlfmProving::Streamed).expect("proves");
    rkyv::to_bytes::<rkyv::rancor::Error>(&proof)
        .expect("serializes")
        .to_vec()
}

/// ★ PIN: level 2 prepared beside its streamed execution is level 2 prepared
/// before it: the same prebuild (stacks column for column, the same committed
/// identity; both prepared off this thread, as the driver prepares) and the
/// same execution (the same level proof bytes under one build), its pieces
/// landing in any order, every piece sent before the call; with an early
/// commit the prebuild is handed on and not returned.
#[test]
fn level_2_beside_its_prepare_is_level_2_after_it() {
    use super::levels::{StreamOpts, prepare_and_stream, prepare_level, stream_level_over_pieces};
    use super::wlfm::WlfmFamily;
    let _fast = test_format::set(Some(2));
    let program = program(true);
    let family = WlfmFamily::B3;
    let hasher =
        program.hasher(<crate::hash_pin::BlockFamily as crate::hash_pin::ProofFamily>::SOCKET);
    let t0 = std::time::Instant::now();
    let reference = std::thread::scope(|s| {
        s.spawn(|| prepare_level(&program, family, None))
            .join()
            .expect("joins")
    })
    .expect("prepares");
    let want_pre = prebuild_identity(reference);
    let (filled, _) = stream_level_over_pieces(&program, &MARKS, hasher, pieces_in(&[0, 1, 2]), t0)
        .expect("streams");
    let want_exec = execution_bytes(&program, filled);
    for order in [[0, 1, 2], [2, 0, 1]] {
        let (pre, streamed) = prepare_and_stream(
            &program,
            &MARKS,
            || prepare_level(&program, family, None),
            pieces_in(&order),
            t0,
            StreamOpts::default(),
            None,
        )
        .expect("prepares and streams");
        let (filled, times) = streamed.expect("streamed");
        assert!(times.prebuilt.is_some(), "{order:?}: the prebuild's stamp");
        assert!(
            prebuild_identity(pre.expect("the prebuild returned")) == want_pre,
            "{order:?}: the same prebuild"
        );
        assert!(
            execution_bytes(&program, filled) == want_exec,
            "{order:?}: the same execution"
        );
    }
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    let (pre, streamed) = prepare_and_stream(
        &program,
        &MARKS,
        || prepare_level(&program, family, None),
        pieces_in(&[1, 2, 0]),
        t0,
        StreamOpts::default(),
        Some(tx),
    )
    .expect("prepares and streams");
    assert!(pre.is_none(), "handed on, not returned");
    let handed = rx.recv().expect("the prebuild on the channel");
    assert!(
        prebuild_identity(handed) == want_pre,
        "the handed-on prebuild"
    );
    let (filled, _) = streamed.expect("streamed");
    assert!(
        execution_bytes(&program, filled) == want_exec,
        "the execution"
    );
}

/// A preparation that fails fails level 2 beside it without hanging: the
/// pieces never come (their sender dropped), the call returns the
/// preparation's refusal, and a receiver of the early commit finds its
/// channel closed.
#[test]
fn a_failing_prepare_fails_level_2_beside_without_hanging() {
    use super::levels::{StreamOpts, prepare_and_stream, prepare_level};
    use super::wlfm::WlfmFamily;
    let program = program(true);
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    // A round form no chain takes: the preparation refuses it.
    let err = prepare_and_stream(
        &program,
        &MARKS,
        || prepare_level(&program, WlfmFamily::B3, Some(0)),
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
// Waves in program order (LAMBDA_VM_LEVELS_WAVES_IN_ORDER)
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
    let mut ex = StreamedExecution::new_pieced_in_order(
        program,
        pieces.clone(),
        &HASHER,
        true,
        true,
        true,
        in_order,
    )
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
