//! ★ The card fills a streamed CPU chunk, or the row family's (SHIFT), from
//! its records ([`super::card_records`]) with the words the host fill writes, at
//! the places its group's store holds them: chunks whose logs or rows lie in
//! many window parts, alone and among a group's other tables, and, with
//! `BLOCK_WHIR_ELF` and `BLOCK_WHIR_INPUT`, a real block's chunks at the
//! production height. A CPU log at a pc with no DECODE row declines the group,
//! as the host fill refuses it; two CPU columns swapped are caught (with
//! `test-cuda-faults`).
//!
//! Card only: without a device every upload is declined, and these tests say
//! so instead of passing.

use std::sync::Arc;

use executor::elf::Elf;
use executor::vm::execution::Executor;
use executor::vm::logs::Log;
use math::field::element::FieldElement;
use math::field::goldilocks::GoldilocksField as F;
use multilinear::gpu::{TableColumns, upload_tables};
use multilinear::mle::Mle;
use multilinear::narrow::NarrowColumns;
use multilinear::records::Records;

use super::card_records::{CardDecode, CpuLogRecords};
use super::{RecordsRoom, RowFamilies, Segments, StreamTable, WindowedTraceBuilder};
use crate::tables::MaxRowsConfig;
use crate::tests::windowed_builder_tests::run;

pub(super) fn always() -> RecordsRoom {
    Arc::new(|_| true)
}

/// Every full CPU and MEMW_R chunk (with `rows`, every row family's too)
/// the run of `program` hands out as records, by windows of `window` cycles,
/// from the hand-out of window `from` on and through `windows` windows walked
/// (all of them: `None`): `(family, index, records)`.
pub(super) fn records_chunks(
    program: &Elf,
    input: &[u8],
    max_rows: &MaxRowsConfig,
    window: usize,
    (from, windows): (usize, Option<usize>),
    rows: bool,
) -> Vec<(StreamTable, usize, Records)> {
    let mut held = Vec::new();
    for_each_records_chunk(
        program,
        input,
        max_rows,
        window,
        (from, windows),
        rows,
        &mut |table, index, records| held.push((table, index, records)),
    );
    held
}

/// Each chunk [`records_chunks`] holds, handed to `each` as it is cut: the
/// CPU chunks go up with their side records and MEMW_R's slot (the residual
/// register tables) stays on the host, as the block asks.
#[allow(clippy::too_many_arguments)]
pub(super) fn for_each_records_chunk(
    program: &Elf,
    input: &[u8],
    max_rows: &MaxRowsConfig,
    window: usize,
    (from, windows): (usize, Option<usize>),
    rows: bool,
    each: &mut dyn FnMut(StreamTable, usize, Records),
) {
    let mut builder = WindowedTraceBuilder::new(program, input, max_rows)
        .and_then(WindowedTraceBuilder::drop_streamed_ops)
        .and_then(|b| b.card_fill_streamed(always(), true))
        .and_then(|b| {
            if rows {
                b.card_fill_streamed_rows(RowFamilies::ALL)
            } else {
                Ok(b)
            }
        })
        .expect("the builder");
    let mut executor = Executor::new(program, input.to_vec()).expect("the executor starts");
    let (mut walker, mut accumulator) = builder.split();
    let mut walked = 0usize;
    let mut ahead: Option<Vec<Log>> = None;
    while let Some(logs) = executor.resume_with_limit(window).expect("the run") {
        // The run's last window is the finish's.
        if let Some(previous) = ahead.replace(logs.to_vec()) {
            let w = walker.walk_owned(previous).expect("a window");
            for job in accumulator
                .absorb(w)
                .expect("a window under the field-call caps")
            {
                let (table, index) = (job.table, job.index);
                if walked < from || !job.is_records() {
                    continue;
                }
                let mut chunk = job.generate();
                if let Some(records) = chunk.trace.take_records_main() {
                    each(table, index, records);
                }
            }
            walked += 1;
        }
        if windows.is_some_and(|n| walked >= n) {
            break;
        }
    }
}

/// The group's store, column by column, as the card holds it.
pub(super) fn uploaded(tables: &[TableColumns<'_, F>]) -> Vec<Vec<u64>> {
    upload_tables(tables)
        .expect("the card takes the group")
        .download()
        .expect("the store comes back")
}

/// Mismatched words between two stores, and the first.
pub(super) fn mismatches(got: &[Vec<u64>], want: &[Vec<u64>]) -> (usize, Option<(usize, usize)>) {
    let mut count = 0;
    let mut first = None;
    assert_eq!(got.len(), want.len(), "the columns");
    for (c, (g, w)) in got.iter().zip(want).enumerate() {
        assert_eq!(g.len(), w.len(), "column {c}'s rows");
        for (r, (a, b)) in g.iter().zip(w).enumerate() {
            if a != b {
                count += 1;
                first.get_or_insert((c, r));
            }
        }
    }
    (count, first)
}

fn host_words(packed: &NarrowColumns) -> Vec<Vec<u64>> {
    (0..packed.cols()).map(|c| packed.column(c)).collect()
}

/// `records`' table filled on the card against its host fill, uploaded
/// packed and as the host's words.
fn check(what: &str, records: &Records) {
    let packed = records.host_fill().expect("the host fills it");
    let fills = multilinear::records::fills().0;
    let card = uploaded(&[TableColumns::Records(records)]);
    assert_eq!(
        multilinear::records::fills().0,
        fills + 1,
        "{what}: filled on the card"
    );
    assert_eq!(
        mismatches(&card, &uploaded(&[TableColumns::Narrow(&packed)])),
        (0, None),
        "{what}: against the widened host fill"
    );
    assert_eq!(
        mismatches(&card, &host_words(&packed)),
        (0, None),
        "{what}: against the host's words"
    );
}

/// `records` (a CPU chunk under the in-row register format, read with
/// `decode`) with one side record's field moved: a table the run did not
/// make.
fn side_moved(records: &Records, decode: &Arc<CardDecode>, field: usize) -> Records {
    let multilinear::records::RecordsFill::Cpu {
        logs,
        sides,
        first_cycle,
        ..
    } = records.fill()
    else {
        panic!("a CPU chunk");
    };
    let logs: Vec<Log> = logs
        .iter()
        .flat_map(|piece| piece.iter())
        .map(|l| Log {
            current_pc: l.current_pc,
            next_pc: l.next_pc,
            src1_val: l.src1_val,
            src2_val: l.src2_val,
            dst_val: l.dst_val,
        })
        .collect();
    let mut sides: Vec<_> = sides
        .iter()
        .flat_map(|piece| piece.iter().copied())
        .collect();
    let at = sides.len() / 2;
    match field {
        0..3 => sides[at].prev_ts[field] ^= 1 << 3,
        _ => sides[at].old_rd[field - 3] ^= 1 << 3,
    }
    Records(Arc::new(
        CpuLogRecords::new(
            Segments::one(logs),
            Segments::one(sides),
            first_cycle,
            Arc::clone(decode),
        )
        .expect("a whole table"),
    ))
}

/// ★ The in-row register format: every full CPU chunk, held as its logs and
/// their side records (in the window parts they were cut from), fills on the
/// card with the host fill's words, its 42 columns; and a chunk with one side
/// record's field moved differs from the honest host fill in that row alone,
/// so the comparison reads the five columns.
#[test]
fn the_card_fills_in_row_cpu_chunks_from_their_records_as_the_host_does() {
    let _ecrec = crate::tables::trace_builder::ecrec_forge_free();
    let max_rows = MaxRowsConfig::small();
    let mut filled = 0usize;
    for name in [
        "all_instructions_64",
        "test_keccak256",
        "test_ecrec",
        "keep_alive_regs",
    ] {
        let (program, _) = run(name);
        let builder = WindowedTraceBuilder::new(&program, &[], &max_rows).expect("the builder");
        let decode = Arc::new(CardDecode::new(Arc::clone(&builder.decode)).expect("a program"));
        for window in [1, 7, 33] {
            for_each_records_chunk(
                &program,
                &[],
                &max_rows,
                window,
                (0, None),
                false,
                &mut |table, index, records| {
                    assert_eq!(table, StreamTable::Cpu, "only CPU is held under in-row");
                    assert_eq!(
                        records.cols(),
                        crate::tables::cpu::inrow_cols::NUM_COLUMNS_INROW
                    );
                    let what = format!("{name}, window {window}, in-row CPU[{index}]");
                    check(&what, &records);
                    if filled == 0 {
                        let honest = host_words(&records.host_fill().expect("the host fills it"));
                        for field in 0..5 {
                            let moved = side_moved(&records, &decode, field);
                            let card = uploaded(&[TableColumns::Records(&moved)]);
                            let (count, first) = mismatches(&card, &honest);
                            assert!(
                                count == 1 && first.is_some_and(|(c, _)| c == 37 + field),
                                "{what}: side field {field} moved reads in its column alone: \
                                 {count} words, first {first:?}"
                            );
                        }
                    }
                    filled += 1;
                },
            );
        }
    }
    assert!(filled > 1, "{filled}");
}

/// A row family's records: its place in [`ROW_FAMILIES`] and its pieces.
fn row_family(records: &Records) -> Option<(usize, usize)> {
    use multilinear::records::RecordsFill as R;
    match records.fill() {
        R::Shift { ops } => Some((0, ops.len())),
        _ => None,
    }
}

/// The row families, in [`row_family`]'s order.
const ROW_FAMILIES: [&str; 1] = ["SHIFT"];

/// The row family's chunks of four rows (SHIFT's, the one row family left),
/// so that the small programs fill several, their rows in one window part or
/// many.
#[test]
fn the_card_fills_row_family_chunks_from_their_rows_as_the_host_does() {
    let max_rows = MaxRowsConfig {
        shift: 1 << 2,
        ..MaxRowsConfig::small()
    };
    // Per family: chunks filled, and those in more than one piece.
    let mut filled = [[0usize; 2]; 1];
    for name in [
        "all_instructions_64",
        "test_keccak256",
        "all_loadstore_32",
        "test_record_store_shift",
    ] {
        let (program, _) = run(name);
        for window in [1, 7, 33] {
            for (table, index, records) in
                records_chunks(&program, &[], &max_rows, window, (0, None), true)
            {
                let Some((family, pieces)) = row_family(&records) else {
                    continue;
                };
                check(
                    &format!("{name}, window {window}, {table:?}[{index}]"),
                    &records,
                );
                filled[family][0] += 1;
                filled[family][1] += usize::from(pieces > 1);
            }
        }
    }
    assert!(
        filled.iter().all(|f| f[0] > 0 && f[1] > 0),
        "{ROW_FAMILIES:?}: {filled:?}"
    );
}

/// Among a wide table, a packed one and each other, the filled tables'
/// columns sit where their widened columns would, and the others are as
/// uploaded: a CPU chunk (its logs) and a SHIFT chunk (its rows), the two
/// families the in-row format holds as records.
#[test]
fn the_card_fills_cpu_and_shift_in_place_among_a_groups_tables() {
    let (program, _) = run("test_keccak256");
    let chunks = records_chunks(&program, &[], &MaxRowsConfig::small(), 7, (0, None), false);
    let cpu = &chunks
        .iter()
        .find(|(t, ..)| *t == StreamTable::Cpu)
        .expect("a CPU chunk")
        .2;
    // SHIFT's chunks of four rows, from a program that shifts.
    let (program, _) = run("test_record_store_shift");
    let max_rows = MaxRowsConfig {
        shift: 1 << 2,
        ..MaxRowsConfig::small()
    };
    let chunks = records_chunks(&program, &[], &max_rows, 7, (0, None), true);
    let shift = &chunks
        .iter()
        .find(|(t, ..)| *t == StreamTable::Shift)
        .expect("a SHIFT chunk")
        .2;
    let wide: Vec<Mle<F>> = (0..4u64)
        .map(|c| {
            Mle::new(
                (0..16u64)
                    .map(|r| FieldElement::from(c * 1000 + r))
                    .collect(),
            )
            .expect("a column")
        })
        .collect();
    let (cpu_packed, shift_packed) = (
        cpu.host_fill().expect("the host fills it"),
        shift.host_fill().expect("the host fills it"),
    );
    let card = uploaded(&[
        TableColumns::Records(shift),
        TableColumns::Wide(&wide),
        TableColumns::Records(cpu),
        TableColumns::Narrow(&shift_packed),
        TableColumns::Records(shift),
    ]);
    let host = uploaded(&[
        TableColumns::Narrow(&shift_packed),
        TableColumns::Wide(&wide),
        TableColumns::Narrow(&cpu_packed),
        TableColumns::Narrow(&shift_packed),
        TableColumns::Narrow(&shift_packed),
    ]);
    assert_eq!(mismatches(&card, &host), (0, None));
}

/// A CPU chunk with one log at a pc the program has no instruction at: the
/// card declines its group (the kernel counts the log), as the host fill
/// refuses it; the same chunk untouched goes up.
#[test]
fn a_cpu_log_at_a_pc_with_no_decode_row_declines_the_group() {
    let (program, logs) = run("all_instructions_64");
    let max_rows = MaxRowsConfig::small();
    let builder = WindowedTraceBuilder::new(&program, &[], &max_rows).expect("the builder");
    let decode = Arc::new(CardDecode::new(Arc::clone(&builder.decode)).expect("a program"));
    let rows = max_rows.cpu;
    let sides = || Segments::one(vec![Default::default(); rows]);
    let honest = CpuLogRecords::new(
        Segments::one(logs[..rows].to_vec()),
        sides(),
        0,
        Arc::clone(&decode),
    )
    .expect("a whole table");
    let honest = Records(Arc::new(honest));
    assert!(upload_tables::<F>(&[TableColumns::Records(&honest)]).is_some());
    // A pc past every instruction, 4-aligned.
    let absent = decode
        .records
        .entries()
        .iter()
        .map(|e| e.pc)
        .max()
        .expect("a row")
        + 0x1000;
    assert_eq!(decode.records.row(absent), None);
    for at in [0, rows / 2, rows - 1] {
        let mut tampered = logs[..rows].to_vec();
        tampered[at].current_pc = absent;
        let records = CpuLogRecords::new(Segments::one(tampered), sides(), 0, Arc::clone(&decode))
            .expect("a whole table");
        let records = Records(Arc::new(records));
        assert!(
            records.host_fill().is_none(),
            "log {at}: the host refuses it"
        );
        assert!(
            upload_tables::<F>(&[TableColumns::Records(&records)]).is_none(),
            "log {at}: the card declines it"
        );
    }
}

/// Two CPU columns swapped by the fill are caught word by word: the
/// comparison above is not vacuous.
#[cfg(feature = "test-cuda-faults")]
#[test]
fn two_cpu_columns_swapped_are_caught() {
    use std::sync::atomic::Ordering::Relaxed;
    let (program, _) = run("test_keccak256");
    let chunks = records_chunks(&program, &[], &MaxRowsConfig::small(), 7, (0, None), false);
    let (_, index, cpu) = chunks
        .iter()
        .find(|(t, ..)| *t == StreamTable::Cpu)
        .expect("a CPU chunk");
    let packed = cpu.host_fill().expect("the host fills it");
    let columns = math_cuda::fill::CPU_COLUMNS;
    // TIMESTAMP and PC_0.
    math_cuda::fill::FAULT_CPU_SWAP.store(1 + columns, Relaxed);
    let card = upload_tables::<F>(&[TableColumns::Records(cpu)]).and_then(|s| s.download());
    math_cuda::fill::FAULT_CPU_SWAP.store(0, Relaxed);
    let card = card.expect("the card takes it");
    let (count, first) = mismatches(&card, &host_words(&packed));
    assert!(
        count > 0 && first.is_some_and(|(c, _)| c <= 1),
        "CPU[{index}]: columns 0 and 1 swapped, and every word the host's"
    );
}

/// The real block's CPU chunk 32 (windows 64 and 65, two pieces), at the
/// production height, filled on the card as on the host; and chunk 32 with one
/// log at an absent pc declined. (MEMW_R, the residual register table under
/// the in-row format, is filled on the host.)
#[test]
#[ignore = "card: a box test (BLOCK_WHIR_ELF, BLOCK_WHIR_INPUT)"]
fn the_card_fills_a_real_blocks_cpu_chunk_as_the_host_does() {
    let elf =
        std::fs::read(std::env::var("BLOCK_WHIR_ELF").expect("BLOCK_WHIR_ELF")).expect("the ELF");
    let input =
        std::fs::read(std::env::var("BLOCK_WHIR_INPUT").expect("BLOCK_WHIR_INPUT")).expect("input");
    let program = Elf::load(&elf).expect("the ELF loads");
    let options = crate::block_whir::BlockOptions::production();
    let window = 1usize << options.window_log2.expect("the block streams");
    let t = std::time::Instant::now();
    let chunks = records_chunks(
        &program,
        &input,
        &options.max_rows,
        window,
        (64, Some(66)),
        false,
    );
    let cpu = chunks
        .iter()
        .find(|(t, i, _)| *t == StreamTable::Cpu && *i == 32)
        .expect("CPU chunk 32");
    println!(
        "CARD FILL REAL capture_secs={:.2} cpu_rows={} held_chunks={}",
        t.elapsed().as_secs_f64(),
        cpu.2.rows(),
        chunks.len()
    );
    {
        let (table, index, records) = cpu;
        let t = std::time::Instant::now();
        check(&format!("real {table:?}[{index}]"), records);
        println!(
            "CARD FILL REAL {table:?}[{index}] identity 0 words differ secs={:.2}",
            t.elapsed().as_secs_f64()
        );
    }
    let multilinear::records::RecordsFill::Cpu {
        logs,
        sides,
        first_cycle,
        ..
    } = cpu.2.fill()
    else {
        panic!("CPU chunk 32 holds logs");
    };
    let builder =
        WindowedTraceBuilder::new(&program, &input, &options.max_rows).expect("the builder");
    let decode = Arc::new(CardDecode::new(Arc::clone(&builder.decode)).expect("a program"));
    let absent = decode
        .records
        .entries()
        .iter()
        .map(|e| e.pc)
        .max()
        .expect("a row")
        + 0x1000;
    let mut tampered: Vec<Log> = logs
        .iter()
        .flat_map(|piece| piece.iter())
        .map(|l| Log {
            current_pc: l.current_pc,
            next_pc: l.next_pc,
            src1_val: l.src1_val,
            src2_val: l.src2_val,
            dst_val: l.dst_val,
        })
        .collect();
    let at = tampered.len() / 3;
    tampered[at].current_pc = absent;
    let records = Records(Arc::new(
        CpuLogRecords::new(
            Segments::one(tampered),
            Segments::one(
                sides
                    .iter()
                    .flat_map(|piece| piece.iter().copied())
                    .collect(),
            ),
            first_cycle,
            decode,
        )
        .expect("a whole table"),
    ));
    assert!(
        upload_tables::<F>(&[TableColumns::Records(&records)]).is_none(),
        "an absent pc declined"
    );
    println!("CARD FILL REAL absent pc at log {at}: declined by the card");
    println!("CARD FILL REAL VERDICT PASS");
}

/// ★ The in-row register format on the real block (`BLOCK_WHIR_ELF`,
/// `BLOCK_WHIR_INPUT`): every full CPU chunk of the run, at the production
/// height and windows, held as its logs and their side records, fills on the
/// card with the host fill's words. One `CARD FILL IN-ROW` line a chunk and
/// a closing `CARD FILL IN-ROW VERDICT`.
#[test]
#[ignore = "card: a box test (BLOCK_WHIR_ELF, BLOCK_WHIR_INPUT)"]
fn the_card_fills_every_in_row_cpu_chunk_of_a_real_block_as_the_host_does() {
    let elf =
        std::fs::read(std::env::var("BLOCK_WHIR_ELF").expect("BLOCK_WHIR_ELF")).expect("the ELF");
    let input =
        std::fs::read(std::env::var("BLOCK_WHIR_INPUT").expect("BLOCK_WHIR_INPUT")).expect("input");
    let program = Elf::load(&elf).expect("the ELF loads");
    let options = crate::block_whir::BlockOptions::production();
    let window = 1usize << options.window_log2.expect("the block streams");
    let t = std::time::Instant::now();
    let mut chunks = Vec::new();
    for_each_records_chunk(
        &program,
        &input,
        &options.max_rows,
        window,
        (0, None),
        false,
        &mut |table, index, records| {
            assert_eq!(table, StreamTable::Cpu, "only CPU is held under in-row");
            let c = std::time::Instant::now();
            check(&format!("real in-row CPU[{index}]"), &records);
            println!(
                "CARD FILL IN-ROW CPU[{index}] rows={} cols={} 0 words differ secs={:.2}",
                records.rows(),
                records.cols(),
                c.elapsed().as_secs_f64()
            );
            chunks.push(index);
        },
    );
    assert!(!chunks.is_empty(), "no CPU chunk held");
    assert!(
        chunks.iter().enumerate().all(|(k, &i)| k == i),
        "every CPU chunk, in order: {chunks:?}"
    );
    println!(
        "CARD FILL IN-ROW VERDICT PASS chunks={} secs={:.1}",
        chunks.len(),
        t.elapsed().as_secs_f64()
    );
}

/// The real block's first chunk of each row family held as its rows, at the
/// production height (each in the window parts of several windows), filled on
/// the card as on the host.
#[test]
#[ignore = "card: a box test (BLOCK_WHIR_ELF, BLOCK_WHIR_INPUT)"]
fn the_card_fills_a_real_blocks_row_family_chunks_as_the_host_does() {
    let elf =
        std::fs::read(std::env::var("BLOCK_WHIR_ELF").expect("BLOCK_WHIR_ELF")).expect("the ELF");
    let input =
        std::fs::read(std::env::var("BLOCK_WHIR_INPUT").expect("BLOCK_WHIR_INPUT")).expect("input");
    let program = Elf::load(&elf).expect("the ELF loads");
    let options = crate::block_whir::BlockOptions::production();
    let window = 1usize << options.window_log2.expect("the block streams");
    let t = std::time::Instant::now();
    let mut builder = WindowedTraceBuilder::new(&program, &input, &options.max_rows)
        .and_then(WindowedTraceBuilder::drop_streamed_ops)
        .and_then(|b| b.card_fill_streamed(always(), false))
        .and_then(|b| b.card_fill_streamed_rows(RowFamilies::ALL))
        .expect("the builder");
    let mut executor = Executor::new(&program, input.clone()).expect("the executor starts");
    let (mut walker, mut accumulator) = builder.split();
    // The first chunk of each family, in [`ROW_FAMILIES`]' order.
    let mut first: [Option<(StreamTable, usize, Records)>; 1] = Default::default();
    let mut walked = 0usize;
    let mut ahead: Option<Vec<Log>> = None;
    while let Some(logs) = executor.resume_with_limit(window).expect("the run") {
        if let Some(previous) = ahead.replace(logs.to_vec()) {
            let w = walker.walk_owned(previous).expect("a window");
            for job in accumulator
                .absorb(w)
                .expect("a window under the field-call caps")
            {
                let (table, index) = (job.table, job.index);
                let at = match table {
                    StreamTable::Shift => 0,
                    _ => continue,
                };
                if first[at].is_some() || !job.is_records() {
                    continue;
                }
                let mut chunk = job.generate();
                first[at] = chunk
                    .trace
                    .take_records_main()
                    .map(|records| (table, index, records));
            }
            walked += 1;
        }
        if first.iter().all(Option::is_some) {
            break;
        }
    }
    let missing: Vec<&str> = ROW_FAMILIES
        .iter()
        .zip(&first)
        .filter_map(|(name, chunk)| chunk.is_none().then_some(*name))
        .collect();
    assert!(
        missing.is_empty(),
        "{walked} windows walked: no {missing:?} chunk held as rows"
    );
    for (table, index, records) in first.iter().flatten() {
        let pieces = row_family(records).map_or(0, |(_, pieces)| pieces);
        println!(
            "CARD FILL REAL ROWS capture_secs={:.2} windows={walked} {table:?}[{index}] rows={} pieces={pieces}",
            t.elapsed().as_secs_f64(),
            records.rows()
        );
        let t = std::time::Instant::now();
        check(&format!("real {table:?}[{index}]"), records);
        println!(
            "CARD FILL REAL ROWS {table:?}[{index}] identity 0 words differ secs={:.2}",
            t.elapsed().as_secs_f64()
        );
    }
    println!("CARD FILL REAL ROWS VERDICT PASS");
}
