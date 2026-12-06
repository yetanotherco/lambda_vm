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

/// The tables outside BITWISE, named, and what the statement reads off the build.
pub(super) fn contents_without_bitwise(t: &Traces) -> Vec<(String, String)> {
    let lists: [(&str, &[Table]); 17] = [
        ("CPU", &t.cpus),
        ("MEMW_R", &t.memw_registers),
        ("SHIFT", &t.shifts),
        ("CPU32", &t.cpu32s),
        ("COPY", &t.copies),
        ("KECCAK", &t.keccaks),
        ("KECCAK_RND", &t.keccak_rnds),
        ("ECSM", &t.ecsms),
        ("ECDAS", &t.ecdases),
        ("HINT", &t.hints),
        ("PAGE", &t.pages),
        ("LT", &t.lts),
        ("MUL", &t.muls),
        ("DVRM", &t.dvrms),
        ("BRANCH", &t.branches),
        ("EQ", &t.eqs),
        ("BYTEWISE", &t.bytewises),
    ];
    let mut out = Vec::new();
    for (name, list) in lists {
        for (i, table) in list.iter().enumerate() {
            let (cols, rows, words) = shape_and_words(table);
            out.push((
                format!("{name}[{i}]"),
                format!("{cols}x{rows} {:x}", fold(&words)),
            ));
        }
        out.push((format!("{name} count"), list.len().to_string()));
    }
    for (family, list) in t.word_tables.iter().enumerate() {
        for (i, table) in list.iter().enumerate() {
            let (cols, rows, words) = shape_and_words(table);
            out.push((
                format!("WORD{family}[{i}]"),
                format!("{cols}x{rows} {:x}", fold(&words)),
            ));
        }
    }
    for (name, table) in [
        ("DECODE", &t.decode),
        ("REGISTER", &t.register),
        ("HALT", &t.halt),
        ("KECCAK_RC", &t.keccak_rc),
        ("BLAKE3", &t.blake3),
        ("L2G", &t.local_to_global),
    ] {
        let (cols, rows, words) = shape_and_words(table);
        out.push((
            name.to_string(),
            format!("{cols}x{rows} {:x}", fold(&words)),
        ));
    }
    out.push((
        "public output".into(),
        format!("{:?}", t.public_output_bytes),
    ));
    out.push(("blake3 ops".into(), t.num_blake3_ops.to_string()));
    out.push(("counts".into(), format!("{:?}", t.table_counts())));
    out.push((
        "runtime pages".into(),
        format!("{:?}", t.runtime_page_ranges()),
    ));
    out.push((
        "page configs".into(),
        format!(
            "{:?}",
            t.page_configs
                .iter()
                .map(|c| (c.page_base, c.init_values.is_some(), c.is_private_input))
                .collect::<Vec<_>>()
        ),
    ));
    out.push((
        "touched cells".into(),
        format!("{:?}", t.touched_memory_cells),
    ));
    out
}

/// An order-sensitive digest of a table's words (a mismatch names the table).
fn fold(words: &[u64]) -> u64 {
    words.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &w| {
        (h ^ w).wrapping_mul(0x0000_0100_0000_01b3).rotate_left(5)
    })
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
