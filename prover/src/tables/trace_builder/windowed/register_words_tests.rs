//! Words mode (`LAMBDA_VM_CARD_ROWS=words`, [`WindowedTraceBuilder::card_writes_words`]),
//! on the host (CPU only): the walkers write MEMW_R's register rows as the
//! 8-byte words the card builds rows from, and every host reader of a chunk's
//! rows decodes them from the logs. The mode needs MEMW_R held as records,
//! which the in-row register format (the word format's) never asks for: the
//! runs that built words-mode tables against the whole-run ones were 32-bit
//! token runs and went with that format; the mode's preconditions and its
//! rows' order stay.

use std::sync::Arc;

use executor::elf::Elf;

use super::{StreamTable, WindowedTraceBuilder};
use crate::tables::MaxRowsConfig;
use crate::tests::windowed_builder_tests::run;

/// The asm programs of the record-mode tests: every ECALL the walk handles
/// but HINT, misaligned and page-crossing accesses.
const PROGRAMS: [&str; 11] = [
    "all_instructions_64",
    "all_loadstore_32",
    "test_keccak256",
    "test_arith256",
    "test_copy_ecalls",
    "test_ecrec",
    "test_commit_split",
    "test_copy_overlaps",
    "misalign_ld",
    "misalign_sd",
    "misalign_sh",
];

/// Words mode needs MEMW_R held as records and the CPU logs kept, and a run
/// whose builder does not ask for it writes rows.
#[test]
fn words_mode_needs_memw_r_as_records_and_the_cpu_logs() {
    let max_rows = MaxRowsConfig::small();
    let (program, _) = run("test_keccak256");
    let no_memw_r = WindowedTraceBuilder::new(&program, &[], &max_rows)
        .and_then(WindowedTraceBuilder::drop_streamed_ops)
        .and_then(|b| b.card_fill_streamed(Arc::new(|_| true), true, false))
        .and_then(WindowedTraceBuilder::card_writes_words);
    assert!(no_memw_r.is_err(), "words without MEMW_R as records");
    let no_logs = WindowedTraceBuilder::new(&program, &[], &max_rows)
        .and_then(WindowedTraceBuilder::drop_streamed_ops)
        .and_then(|b| b.card_fill_streamed(Arc::new(|_| true), false, true))
        .and_then(WindowedTraceBuilder::card_writes_words);
    assert!(no_logs.is_err(), "words without the CPU logs");
    let rows = WindowedTraceBuilder::new(&program, &[], &max_rows)
        .and_then(WindowedTraceBuilder::drop_streamed_ops)
        .and_then(|b| b.card_fill_streamed(Arc::new(|_| true), true, true))
        .expect("the builder");
    assert!(rows.writes_words().is_none());
}

/// The MEMW_R chunks a record-mode run of `program` hands out as records, in
/// hand-out order, its walkers writing words when `words`.
fn memw_r_chunks(
    program: &Elf,
    input: &[u8],
    max_rows: &MaxRowsConfig,
    window: usize,
    words: bool,
) -> Vec<multilinear::records::Records> {
    use executor::vm::fast::FastExecutor;
    let mut builder = WindowedTraceBuilder::new(program, input, max_rows)
        .and_then(WindowedTraceBuilder::drop_streamed_ops)
        .and_then(|b| b.card_fill_streamed(Arc::new(|_| true), true, true))
        .expect("the builder")
        .count_where_made(true);
    if words {
        builder = builder.card_writes_words().expect("words mode");
    }
    let mut held = Vec::new();
    let (tx, rx) = std::sync::mpsc::sync_channel::<super::parallel::ExecWindow>(2);
    std::thread::scope(|scope| {
        scope.spawn(move || {
            let mut fast = FastExecutor::new(program, input.to_vec()).expect("the fast engine");
            fast.enable_word_history().expect("history mode");
            while let Some((logs, history)) = fast.resume_word_history(window).expect("the run") {
                let last = (fast.pc() == 0)
                    .then(|| {
                        fast.take_word_history_final().map(
                            crate::tables::trace_builder::windowed::parallel::RunEnd::boxed_words,
                        )
                    })
                    .flatten();
                let sent = tx.send(super::parallel::ExecWindow {
                    logs: Arc::new(logs),
                    start: None,
                    history: Some(Box::new(history)),
                    last,
                });
                if sent.is_err() {
                    break;
                }
            }
        });
        super::parallel::walk_windows_from_history(&mut builder, rx, 4, 0, |a, w, _| {
            for job in a.absorb(w).expect("a window under the field-call caps") {
                if job.table == StreamTable::MemwRegister && job.is_records() {
                    let mut chunk = job.generate();
                    held.extend(chunk.trace.take_records_main());
                }
            }
            Ok(())
        })
        .expect("the walk");
    });
    held
}

/// The real block (`BLOCK_WHIR_ELF`, `BLOCK_WHIR_INPUT`) at the production
/// heights in record mode, every window, walked as rows and as words: each
/// MEMW_R chunk's rows decoded from its words are the walk's rows, field for
/// field, and its digest is the rows' digest. A box test: both runs' chunks
/// are held at once.
#[test]
#[ignore = "a real block's whole record-mode run, twice: box only"]
fn the_real_blocks_words_decode_to_the_walks_rows() {
    let elf =
        std::fs::read(std::env::var("BLOCK_WHIR_ELF").expect("BLOCK_WHIR_ELF")).expect("the ELF");
    let input =
        std::fs::read(std::env::var("BLOCK_WHIR_INPUT").expect("BLOCK_WHIR_INPUT")).expect("input");
    let program = Elf::load(&elf).expect("the ELF loads");
    let options = crate::block_whir::BlockOptions::production();
    let window = 1usize << options.window_log2.expect("the block streams");
    let clock = std::time::Instant::now();
    let rows = memw_r_chunks(&program, &input, &options.max_rows, window, false);
    let words = memw_r_chunks(&program, &input, &options.max_rows, window, true);
    assert_eq!(rows.len(), words.len(), "the same MEMW_R chunks");
    let (mut as_words, mut decoded) = (0usize, 0usize);
    for (k, (r, w)) in rows.into_iter().zip(words).enumerate() {
        as_words += usize::from(w.register_words().is_some());
        let flat = |x: &multilinear::records::Records| -> Vec<multilinear::records::RegisterRow> {
            match x.fill() {
                multilinear::records::RecordsFill::MemwR { rows } => {
                    rows.iter().flat_map(|p| p.iter()).copied().collect()
                }
                other => panic!("chunk {k}: not MEMW_R: {other:?}"),
            }
        };
        let (a, b) = (flat(&r), flat(&w));
        assert_eq!(a.len(), b.len(), "chunk {k}: rows");
        if let Some(i) = (0..a.len()).find(|&i| a[i] != b[i]) {
            panic!(
                "chunk {k} row {i}: words decode to {:?}, the walk wrote {:?}",
                b[i], a[i]
            );
        }
        assert_eq!(r.digest(), w.digest(), "chunk {k}: digest");
        decoded += b.len();
    }
    println!(
        "REGISTER WORDS REAL: {as_words} MEMW_R chunks held as words · rows decoded from words equal to the walk's {decoded} · digests equal · {:.1}s",
        clock.elapsed().as_secs_f64()
    );
    assert!(as_words > 0 && decoded > 0, "nothing held as words");
}

/// The card finds a words table's unheld rows by binary search over their
/// cycles (`math_cuda::card_rows`): a chunk's rows must be in cycle order.
#[test]
fn a_words_chunks_rows_are_in_cycle_order() {
    let _ecrec = crate::tables::trace_builder::ecrec_forge_free();
    let max_rows = MaxRowsConfig::small();
    let mut out_of_order = Vec::new();
    for name in PROGRAMS {
        let (program, _) = run(name);
        for window in [7usize, 33] {
            for (k, records) in memw_r_chunks(&program, &[], &max_rows, window, true)
                .iter()
                .enumerate()
            {
                let multilinear::records::RecordsFill::MemwR { rows } = records.fill() else {
                    panic!("not MEMW_R");
                };
                let cycles: Vec<u64> = rows
                    .iter()
                    .flat_map(|p| p.iter())
                    .map(|r| r.timestamp.saturating_sub(4) / 4)
                    .collect();
                if let Some(i) = cycles.windows(2).position(|w| w[0] > w[1]) {
                    out_of_order.push(format!(
                        "{name}, window {window}, chunk {k}: row {i} at cycle {} then {}",
                        cycles[i],
                        cycles[i + 1]
                    ));
                }
            }
        }
    }
    assert!(out_of_order.is_empty(), "{out_of_order:#?}");
}
