//! LFM trace generation: instruction column group (preprocessed, leading)
//! plus value columns from the executor's records. Aux/LogUp columns are
//! entirely framework-built; heights equal each group's padded height, so the
//! prover's preprocessed prefix is the verifier's derived columns exactly.

use stark::trace::TraceTable;

use crate::tables::types::{FE, GoldilocksExtension, GoldilocksField, zeroed_fe_vec};

use super::chips::{balu, bitdec, const_, hint, lanes, public, select, xalu};
use super::compiler::{ColumnGroup, LfmProgram};
use super::executor::LfmRecords;
use super::layout;

type F = GoldilocksField;
type E = GoldilocksExtension;

pub struct LfmTraces {
    pub const_: TraceTable<F, E>,
    pub balu: TraceTable<F, E>,
    pub xalu: TraceTable<F, E>,
    pub select: TraceTable<F, E>,
    pub bitdec: TraceTable<F, E>,
    pub lanes: TraceTable<F, E>,
    pub hint: TraceTable<F, E>,
    pub public: TraceTable<F, E>,
    pub range: TraceTable<F, E>,
}

/// The `LFM_RANGE` fixed table's column group (program-independent).
pub fn range_group() -> ColumnGroup {
    ColumnGroup {
        width: layout::range::PREP_WIDTH,
        real_rows: layout::range::NUM_ROWS,
        padded_rows: layout::range::NUM_ROWS,
        data: (0..layout::range::NUM_ROWS as u64).map(FE::from).collect(),
    }
}

/// Compare the parallel fill with an independently written serial reference under tests.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Walk {
    Parallel,
    #[cfg(test)]
    SerialReference,
}

/// Builds one chip's trace: copy the (already padded) group into the leading
/// columns, then let `fill` write the value columns of each real row.
///
/// The walk is over rows, and rows are independent, so it runs across the
/// prover's rayon pool. Two facts make the split byte-identical to the serial
/// one, and both are load-bearing:
///
/// * A row's body is its prefix copy *then* its `fill` — the order the two
///   serial loops gave any single row.
/// * No chip's body touches another row. Each closure reads `records[row]` and
///   writes only the slice it is handed, so the chunks' writes are disjoint.
///   `fill` is `Fn + Sync`, not `FnMut`, so a closure that wants to carry state
///   from row to row fails to compile here instead of racing on the box.
pub(super) fn chip_trace(
    walk: Walk,
    group: &ColumnGroup,
    num_columns: usize,
    fill: impl Fn(usize, &mut [FE]) + Sync,
) -> TraceTable<F, E> {
    let rows = group.padded_rows;
    // The serial walk got this for free: its second loop ran to `real_rows` and
    // would have panicked slicing past the buffer. The parallel one walks the
    // PADDED rows and asks each whether it is real, so an over-long real count
    // would quietly fill nothing instead. Said once, per chip, rather than lost.
    assert!(
        group.real_rows <= rows,
        "a column group's real rows ({}) cannot outrun its padded rows ({rows})",
        group.real_rows
    );
    // Allocate demand-zeroed pages so padding needs no initialization sweep and real rows can write
    // their values directly.
    let mut data = zeroed_fe_vec(rows * num_columns);
    match walk {
        Walk::Parallel => fill_rows(&mut data, group, num_columns, &fill),
        #[cfg(test)]
        Walk::SerialReference => fill_rows_serial_reference(&mut data, group, num_columns, fill),
    }
    TraceTable::new_main(data, num_columns, 1)
}

/// One row of [`chip_trace`]'s walk: the preprocessed prefix, then the value
/// columns if this is a real row. `row` indexes the whole table; `out` is that
/// row's `num_columns` cells and nothing else.
#[inline]
fn chip_row(
    group: &ColumnGroup,
    fill: &(impl Fn(usize, &mut [FE]) + ?Sized),
    row: usize,
    out: &mut [FE],
) {
    out[..group.width].copy_from_slice(&group.data[row * group.width..(row + 1) * group.width]);
    if row < group.real_rows {
        fill(row, out);
    }
}

/// [`Walk::Parallel`]: the rows, chunked across the pool the rest of the prover
/// already uses. No second pool — `rayon`'s global one, entered through the
/// crate's `parallel` feature, exactly as `tables::trace_builder` enters it.
#[cfg(feature = "parallel")]
fn fill_rows(
    data: &mut [FE],
    group: &ColumnGroup,
    num_columns: usize,
    fill: &(impl Fn(usize, &mut [FE]) + Sync),
) {
    use rayon::prelude::*;

    data.par_chunks_mut(num_columns)
        .enumerate()
        .for_each(|(row, out)| chip_row(group, fill, row, out));
}

/// [`Walk::Parallel`] without the feature: the same row bodies in order. This is
/// the walk, not the reference — `--no-default-features` builds still have to
/// produce the trace, and they produce the same one.
#[cfg(not(feature = "parallel"))]
fn fill_rows(
    data: &mut [FE],
    group: &ColumnGroup,
    num_columns: usize,
    fill: &(impl Fn(usize, &mut [FE]) + Sync),
) {
    for (row, out) in data.chunks_mut(num_columns).enumerate() {
        chip_row(group, fill, row, out);
    }
}

/// The serial reference fills prefixes first and real values second, independently of [`chip_row`]
/// so the differential can catch a shared fill bug.
#[cfg(test)]
fn fill_rows_serial_reference(
    data: &mut [FE],
    group: &ColumnGroup,
    num_columns: usize,
    mut fill: impl FnMut(usize, &mut [FE]),
) {
    let rows = group.padded_rows;
    for row in 0..rows {
        data[row * num_columns..row * num_columns + group.width]
            .copy_from_slice(&group.data[row * group.width..(row + 1) * group.width]);
    }
    for row in 0..group.real_rows {
        fill(row, &mut data[row * num_columns..(row + 1) * num_columns]);
    }
}

pub fn build_traces(program: &LfmProgram, records: &LfmRecords) -> LfmTraces {
    build_traces_walked(program, records, Walk::Parallel)
}

/// [`build_traces`] for the W-LFM prover with the chips it holds as records
/// ([`super::chip_records::ChipKind`]: every chip of its set) left as empty
/// tables, their records kept by the caller
/// ([`super::chip_records::LfmChipValues`]) and no longer in `records`.
pub(crate) fn build_traces_chips_held(program: &LfmProgram, records: &LfmRecords) -> LfmTraces {
    build_traces_filled(program, records, Walk::Parallel, true)
}

/// Let tests compare complete serial and parallel traces through the same production fill closures.
pub(super) fn build_traces_walked(
    program: &LfmProgram,
    records: &LfmRecords,
    walk: Walk,
) -> LfmTraces {
    build_traces_filled(program, records, walk, false)
}

/// The fixed chip set's traces; with `chips_held`, the chips held as records
/// left empty ([`build_traces_chips_held`]).
pub(super) fn build_traces_filled(
    program: &LfmProgram,
    records: &LfmRecords,
    walk: Walk,
    chips_held: bool,
) -> LfmTraces {
    let g = &program.groups;
    // A chip held as records: an empty table, its rows are its records'.
    let held = |width: usize, build: &dyn Fn() -> TraceTable<F, E>| -> TraceTable<F, E> {
        if chips_held {
            TraceTable::new_main(Vec::new(), width, 1)
        } else {
            build()
        }
    };

    LfmTraces {
        const_: held(const_::cols::NUM_COLUMNS, &|| {
            chip_trace(walk, &g.const_, const_::cols::NUM_COLUMNS, |_, _| {})
        }),
        balu: held(balu::cols::NUM_COLUMNS, &|| {
            chip_trace(walk, &g.balu, balu::cols::NUM_COLUMNS, |row, out| {
                let r = &records.balu[row];
                out[balu::cols::A] = r.a;
                out[balu::cols::B] = r.b;
                out[balu::cols::C] = r.c;
                out[balu::cols::OUT] = r.out;
            })
        }),
        xalu: held(xalu::cols::NUM_COLUMNS, &|| {
            chip_trace(walk, &g.xalu, xalu::cols::NUM_COLUMNS, |row, out| {
                let r = &records.xalu[row];
                const D: usize = crate::tables::types::EXT_DEGREE;
                out[xalu::cols::A0..xalu::cols::A0 + D].copy_from_slice(&r.a);
                out[xalu::cols::B0..xalu::cols::B0 + D].copy_from_slice(&r.b);
                out[xalu::cols::C0..xalu::cols::C0 + D].copy_from_slice(&r.c);
                out[xalu::cols::OUT0..xalu::cols::OUT0 + D].copy_from_slice(&r.out);
            })
        }),
        select: held(select::cols::NUM_COLUMNS, &|| {
            chip_trace(walk, &g.select, select::cols::NUM_COLUMNS, |row, out| {
                let r = &records.select[row];
                out[select::cols::BIT] = r.bit;
                out[select::cols::INL0..select::cols::INL0 + 4].copy_from_slice(&r.in_l);
                out[select::cols::INR0..select::cols::INR0 + 4].copy_from_slice(&r.in_r);
                out[select::cols::OUTL0..select::cols::OUTL0 + 4].copy_from_slice(&r.out_l);
                out[select::cols::OUTR0..select::cols::OUTR0 + 4].copy_from_slice(&r.out_r);
            })
        }),
        bitdec: held(bitdec::cols::NUM_COLUMNS, &|| {
            chip_trace(walk, &g.bitdec, bitdec::cols::NUM_COLUMNS, |row, out| {
                let r = &records.bitdec[row];
                out[bitdec::cols::BITS0..bitdec::cols::BITS0 + 64].copy_from_slice(&r.bits);
                out[bitdec::cols::Z] = r.z;
                out[bitdec::cols::GINV] = r.ginv;
            })
        }),
        lanes: held(lanes::cols::NUM_COLUMNS, &|| {
            chip_trace(walk, &g.lanes, lanes::cols::NUM_COLUMNS, |row, out| {
                out[lanes::cols::V0..lanes::cols::V0 + 4].copy_from_slice(&records.lanes[row]);
            })
        }),
        hint: held(hint::cols::NUM_COLUMNS, &|| {
            chip_trace(walk, &g.hint, hint::cols::NUM_COLUMNS, |row, out| {
                out[hint::cols::V0..hint::cols::V0 + 4].copy_from_slice(&records.hint[row]);
            })
        }),
        public: held(public::cols::NUM_COLUMNS, &|| {
            chip_trace(walk, &g.public, public::cols::NUM_COLUMNS, |row, out| {
                out[public::cols::V0..public::cols::V0 + 4].copy_from_slice(&records.public[row]);
            })
        }),
        range: held(super::chips::range::cols::NUM_COLUMNS, &|| {
            chip_trace(
                walk,
                &range_group(),
                super::chips::range::cols::NUM_COLUMNS,
                |_, _| {},
            )
        }),
    }
}
