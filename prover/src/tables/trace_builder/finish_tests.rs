//! Shared helpers of the trace builder's tests: a program's run, the windowed
//! build of a run, and table comparisons.

use executor::elf::Elf;
use executor::vm::execution::Executor;
use executor::vm::logs::Log;

use super::*;
use crate::tables::MaxRowsConfig;
use crate::test_utils::asm_elf_bytes;

type Table = TraceTable<GoldilocksField, GoldilocksExtension>;

pub(super) fn run(name: &str) -> (Elf, Vec<Log>) {
    let program = Elf::load(&asm_elf_bytes(name)).expect("the ELF loads");
    let logs = Executor::new(&program, Vec::new())
        .expect("the executor starts")
        .run()
        .expect("the program runs")
        .logs;
    (program, logs)
}

/// A table as (columns, rows, words row-major), held packed or wide.
pub(super) fn shape_and_words(t: &Table) -> (usize, usize, Vec<u64>) {
    match t.narrow_main() {
        Some(packed) => {
            let columns: Vec<Vec<u64>> = (0..packed.cols()).map(|c| packed.column(c)).collect();
            let words = (0..packed.rows())
                .flat_map(|r| columns.iter().map(move |column| column[r]))
                .collect();
            (packed.cols(), packed.rows(), words)
        }
        None => {
            let main = &t.main_table;
            let words = main.row_major_data()[..main.width * main.height]
                .iter()
                .map(|element| *element.value())
                .collect();
            (main.width, main.height, words)
        }
    }
}

/// Compare raw words in row order. Wide tables already store them in that order.
pub(super) fn main_words_match(a: &Table, b: &Table) -> bool {
    if let (Some(a), Some(b)) = (a.narrow_main(), b.narrow_main())
        && a.widths() == b.widths()
    {
        return a.rows() == b.rows() && a.data() == b.data();
    }
    if a.narrow_main().is_some() || b.narrow_main().is_some() {
        return shape_and_words(a) == shape_and_words(b);
    }
    let (a, b) = (&a.main_table, &b.main_table);
    let cells = a.width * a.height;
    (a.width, a.height) == (b.width, b.height)
        && a.row_major_data()[..cells]
            .iter()
            .map(|x| x.value())
            .eq(b.row_major_data()[..cells].iter().map(|x| x.value()))
}

/// A windowed build over windows of `window` cycles, `configure` applied, its
/// streamed chunks put back.
pub(super) fn windowed(
    program: &Elf,
    logs: &[Log],
    max_rows: &MaxRowsConfig,
    window: usize,
    configure: &dyn Fn(WindowedTraceBuilder<'_>) -> WindowedTraceBuilder<'_>,
) -> Traces {
    let mut builder =
        configure(WindowedTraceBuilder::new(program, &[], max_rows).expect("the builder"));
    let body = logs.len() - 1;
    let cut = body - body % window;
    let mut chunks = Vec::new();
    for w in logs[..cut].chunks(window) {
        chunks.extend(builder.push(w).expect("a window"));
    }
    let mut traces = builder.finish(&logs[cut..]).expect("the last window");
    traces
        .insert_streamed(chunks)
        .expect("every chunk has a placeholder");
    traces
}
