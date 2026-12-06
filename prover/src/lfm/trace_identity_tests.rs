//! The gate on `trace`'s row walk: a chip's trace is a pure function of the
//! records, so **which** walk fills it may not change one cell of it.
//!
//! The two sides are [`Walk::Parallel`] — the rows chunked across rayon's pool,
//! what production runs — and [`Walk::SerialReference`], the two plain row loops
//! `trace.rs` had before. They are driven through `build_traces_walked`, so both
//! sides go through the *production* fill closures and no others: a test that
//! re-spelled the closures would gate its own copy instead of the machine.
//!
//! ## What is checked
//!
//! 1. **Byte identity**, cell for cell, over every table in `LfmTraces` — the
//!    chip traces the walk fills, and also the hosted `BITWISE` it does not,
//!    since a regression there would be just as fatal and costs nothing to see.
//! 2. **Coverage**: the cases must, between them, give every chip with a
//!    non-empty fill at least one real row. Without this the identity assertion
//!    passes vacuously on a chip nothing exercised.
//! 3. **The census** — total cells and instruction count — computed on each side
//!    and asserted equal, then printed.
//!
//! ## What is NOT checked
//!
//! Proof bytes. Grinding picks a nonce that is not reproducible run to run
//! (`grinding-nonce-nondeterminism`), so comparing proofs would gate the wrong
//! thing; the trace is the object the walk produces and the trace is what this
//! compares.
//!
//! Under `--no-default-features` both walks are serial (`fill_rows` has a
//! non-rayon twin, since the crate still has to build there), so the gate is
//! true by construction on that arm and says nothing. It is the default build it
//! is written for.

use std::time::Instant;

use stark::trace::TraceTable;

use crate::tables::types::{FE, FEE, GoldilocksExtension, GoldilocksField};

use super::compiler::{ColumnGroup, LfmProgram};
use super::executor::execute;
use super::keccak_host::pack_stream;
use super::trace::{LfmTraces, Walk, build_traces_walked};
use super::word::{LfmWord, base_word};

type F = GoldilocksField;
type E = GoldilocksExtension;

/// One thing to fill traces for: a compiled program and the arenas it reads.
///
/// Visible to the rest of `lfm` so [`super::exec_identity_tests`] gates the
/// executor over exactly these cases rather than over a second, drifting copy of
/// them: the two gates are consecutive stages of one pipeline, and a case list
/// that stopped covering a chip would otherwise go quiet on one of them only.
pub(super) struct Case {
    pub(super) name: &'static str,
    pub(super) program: LfmProgram,
    pub(super) arenas: Vec<Vec<LfmWord>>,
}

/// The message the sponge cases run over: byte `i` is `37i + 11`, the generator
/// `crypto`'s own chain KATs use.
fn message(len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| (i as u8).wrapping_mul(37).wrapping_add(11))
        .collect()
}

fn sponge_arenas(msg: &[u8]) -> Vec<Vec<LfmWord>> {
    vec![pack_stream(msg).into_iter().map(base_word).collect()]
}

/// A program that gives every value chip rows, and lean BLAKE3 compressions
/// in `CHAINS` independent chains of `DEPTH` each, so the level schedule has
/// width and depth to fork over: arithmetic, extension arithmetic, selects
/// driven by a bit decomposition, `Pack`/`Unpack`, hints and public outputs.
fn value_chips_program() -> (LfmProgram, Vec<Vec<LfmWord>>) {
    use super::builder::{B3Block, B3Cv, Cell, LfmBuilder};
    const CHAINS: u64 = 12;
    const DEPTH: u64 = 10;
    let mut b = LfmBuilder::new().with_b3_lean(true);
    let arena = b.declare_arena(4);
    let h: Vec<Cell> = (0..4).map(|i| b.hint_word(arena, i)).collect();
    let x = b.felt_const(FE::from(7u64));
    let y = b.felt_const(FE::from(9u64));
    let s = b.add(x, y);
    let m = b.mul(s, x);
    let q = b.div(m, s);
    b.assert_eq(q, x);
    let e1 = b.ext_const(&FEE::new([FE::from(1u64), FE::from(2u64), FE::from(3u64)]));
    let e2 = b.ext_const(&FEE::new([FE::from(4u64), FE::from(5u64), FE::from(6u64)]));
    let p = b.emul(e1, e2);
    let pm = b.emul_add(p, e1, e2);
    let pb = b.emul_base(pm, q);
    let bits = b.bit_dec(m, 8);
    let (l, r) = b.select(bits[4], h[0], h[1]);
    let lanes = b.unpack(l);
    let packed = b.pack_word(lanes);
    b.public(packed);
    b.public(r);
    b.public(pb.as_cell());
    for chain in 0..CHAINS {
        let w: Vec<Cell> = (0..4u64)
            .map(|k| b.digest_const([FE::from(chain * 100 + k); 4]).as_cell())
            .collect();
        let mut cv = B3Cv::Iv;
        for step in 0..DEPTH {
            let d = b.b3_compress(
                cv,
                B3Block::Lanes([w[0], w[1], w[2], w[3]]),
                64,
                (step % 16) as u8,
            );
            cv = B3Cv::Words(d);
        }
        if let B3Cv::Words(d) = cv {
            b.public(d[1]);
        }
    }
    let program = super::compiler::compile(b.finish());
    let words = (0..4u64)
        .map(|i| core::array::from_fn(|l| FE::from(10 * i + l as u64)))
        .collect();
    (program, vec![words])
}

/// The cases, chosen for coverage rather than for size.
///
/// The value-chips program gives every value chip its rows and the level
/// schedule lean compressions to fork over; the sponge program is the
/// smallest thing that gives `LFM_BLAKE3` rows.
pub(super) fn cases() -> Vec<Case> {
    let msg = message(202);
    let (program, arenas) = value_chips_program();
    vec![
        Case {
            name: "ValueChips",
            program,
            arenas,
        },
        Case {
            name: "Blake3Chain(202)",
            program: super::programs::blake3_sponge_program(202),
            arenas: sponge_arenas(&msg),
        },
    ]
}

/// Every table in an `LfmTraces`, paired with the chip's name, in one flat list
/// so the comparison walks both sides in lockstep and can say which chip moved.
fn tables(t: &LfmTraces) -> Vec<(String, &TraceTable<F, E>)> {
    let mut out: Vec<(String, &TraceTable<F, E>)> = vec![
        ("LFM_CONST".into(), &t.const_),
        ("LFM_BALU".into(), &t.balu),
        ("LFM_XALU".into(), &t.xalu),
        ("LFM_SELECT".into(), &t.select),
        ("LFM_BITDEC".into(), &t.bitdec),
        ("LFM_LANES".into(), &t.lanes),
        ("LFM_HINT".into(), &t.hint),
        ("LFM_PUBLIC".into(), &t.public),
        ("LFM_RANGE".into(), &t.range),
        ("BITWISE".into(), &t.bitwise),
    ];
    for (c, tr) in t.blake3.iter().enumerate() {
        out.push((format!("LFM_BLAKE3[{c}]"), tr));
    }
    out
}

/// Total main-trace cells across every table — the census figure.
fn cells(t: &LfmTraces) -> u64 {
    tables(t)
        .iter()
        .map(|(_, tr)| tr.main_table.row_major_data().len() as u64)
        .sum()
}

/// The share of [`cells`] the row walk actually fills.
///
/// `BITWISE` does not go through `chip_trace` — it is a fixed 2^20 rows whatever
/// the program is — so at fixture scale it is most of the census and all of the
/// wall. Printing the split is what keeps
/// the timing column below from being read as a fill measurement; the fill
/// measurement is the scale probe.
fn walked_cells(t: &LfmTraces) -> u64 {
    tables(t)
        .iter()
        .filter(|(name, _)| name.starts_with("LFM_"))
        .map(|(_, tr)| tr.main_table.row_major_data().len() as u64)
        .sum()
}

/// Asserts two trace sets are the same object, and says where they first differ
/// if they are not.
fn assert_identical(case: &str, a: &LfmTraces, b: &LfmTraces) {
    let (ta, tb) = (tables(a), tables(b));
    assert_eq!(
        ta.len(),
        tb.len(),
        "{case}: the two walks produced different table counts"
    );
    for ((name, x), (other, y)) in ta.iter().zip(&tb) {
        assert_eq!(name, other, "{case}: table order diverged");
        let width = x.num_main_columns;
        assert_eq!(
            width, y.num_main_columns,
            "{case}/{name}: the column count moved"
        );
        let (dx, dy) = (x.main_table.row_major_data(), y.main_table.row_major_data());
        assert_eq!(dx.len(), dy.len(), "{case}/{name}: the row count moved");
        if dx == dy {
            continue;
        }
        let at = dx
            .iter()
            .zip(dy)
            .position(|(p, q)| p != q)
            .expect("the slices differ, so some index differs");
        panic!(
            "{case}/{name}: the parallel walk and the serial reference disagree \
             at row {}, column {} — {:?} vs {:?}",
            at / width,
            at % width,
            dx[at],
            dy[at]
        );
    }
}

/// ★ The gate. Both walks, every case, cell for cell.
#[test]
fn the_parallel_row_walk_is_byte_identical_to_the_serial_reference() {
    // Chips whose fill closure writes something. `LFM_CONST` and `LFM_RANGE`
    // take `|_, _| {}` — their rows are preprocessed data only — so there is
    // nothing for a case to "cover" on them.
    let mut covered: Vec<&str> = Vec::new();

    for case in cases() {
        let exec = execute(&case.program, &case.arenas)
            .unwrap_or_else(|e| panic!("{}: the case must execute: {e:?}", case.name));

        let t0 = Instant::now();
        let par = build_traces_walked(&case.program, &exec.records, Walk::Parallel);
        let t_par = t0.elapsed();

        let t1 = Instant::now();
        let seq = build_traces_walked(&case.program, &exec.records, Walk::SerialReference);
        let t_seq = t1.elapsed();

        assert_identical(case.name, &par, &seq);

        // The census, both ways. Byte identity already implies this; it is
        // asserted and printed separately because the census is the number the
        // campaign quotes, and a silent change to it is the failure mode that
        // would otherwise be found on a box rather than here.
        let instrs = case.program.instrs.len();
        assert_eq!(
            cells(&par),
            cells(&seq),
            "{}: the census moved with the walk",
            case.name
        );
        assert_eq!(
            walked_cells(&par),
            walked_cells(&seq),
            "{}: the walked share of the census moved",
            case.name
        );
        println!(
            "{:<18} {:>3}t  cells {:>10} (walked {:>9})  instrs {:>5}  \
             build: parallel {:>7.1} ms  serial {:>7.1} ms",
            case.name,
            threads(),
            cells(&par),
            walked_cells(&par),
            instrs,
            t_par.as_secs_f64() * 1e3,
            t_seq.as_secs_f64() * 1e3,
        );

        for (name, group) in named_groups(&case.program) {
            if group.real_rows > 0 && !covered.contains(&name) {
                covered.push(name);
            }
        }
    }

    // Vacuity guard: without this the identity assertion above is satisfied by
    // two empty traces.
    for chip in FILLED_CHIPS {
        assert!(
            covered.contains(chip),
            "no case gave {chip} a real row, so its fill closure was never run \
             on either walk — the gate is vacuous on it. Add a case that \
             exercises it rather than dropping it from this list."
        );
    }
}

/// The chips whose fill closure writes value columns. `LFM_CONST` and
/// `LFM_RANGE` are absent on purpose: their fills are `|_, _| {}`.
const FILLED_CHIPS: &[&str] = &[
    "LFM_BALU",
    "LFM_XALU",
    "LFM_SELECT",
    "LFM_BITDEC",
    "LFM_BLAKE3",
    "LFM_LANES",
    "LFM_HINT",
    "LFM_PUBLIC",
];

fn named_groups(p: &LfmProgram) -> Vec<(&'static str, &ColumnGroup)> {
    let g = &p.groups;
    vec![
        ("LFM_CONST", &g.const_),
        ("LFM_BALU", &g.balu),
        ("LFM_XALU", &g.xalu),
        ("LFM_SELECT", &g.select),
        ("LFM_BITDEC", &g.bitdec),
        ("LFM_BLAKE3", &g.blake3),
        ("LFM_LANES", &g.lanes),
        ("LFM_HINT", &g.hint),
        ("LFM_PUBLIC", &g.public),
    ]
}

#[cfg(feature = "parallel")]
fn threads() -> usize {
    rayon::current_num_threads()
}

#[cfg(not(feature = "parallel"))]
fn threads() -> usize {
    1
}
