use super::{
    BLOCK_LAYOUT_AHEAD, BLOCK_LAYOUT_WORKERS, BlockOptions, BlockStamps, ExecutorStamps,
    ProducerStamps, StreamTable, ThreadUsage,
};
use super::{
    WordChunks, exec_mode_from, parse_exec_history, parse_exec_history_check, parse_exec_stream,
    parse_light_walk, parse_word_chunks, parse_word_stream, refuse_lean_stream,
    resolve_exec_stream, resolve_word_chunks,
};
use crate::Error;

/// The default hands out parts when the word families stream and their
/// ops are dropped as handed out. `copy` works in either case.
#[test]
fn the_word_chunks_default_to_parts_where_supported() {
    for (word, chunks) in [
        (None, None),
        (Some(""), None),
        (Some(" "), None),
        (Some(" copy "), Some(WordChunks::Copy)),
        (Some("part"), Some(WordChunks::Parts)),
        (Some(" part "), Some(WordChunks::Parts)),
    ] {
        assert_eq!(parse_word_chunks(word).ok(), Some(chunks), "{word:?}");
    }
    for bad in ["card", "parts", "1", "0", "Part", "copied"] {
        assert!(parse_word_chunks(Some(bad)).is_err(), "{bad}");
    }
    for stream in [false, true] {
        for drop in [false, true] {
            let default = if stream && drop {
                WordChunks::Parts
            } else {
                WordChunks::Copy
            };
            assert_eq!(resolve_word_chunks(None, stream, drop).ok(), Some(default));
            assert_eq!(
                resolve_word_chunks(Some(WordChunks::Copy), stream, drop).ok(),
                Some(WordChunks::Copy)
            );
            assert_eq!(
                resolve_word_chunks(Some(WordChunks::Parts), stream, drop).is_ok(),
                stream && drop,
                "part, stream {stream}, drop {drop}"
            );
        }
    }
}

/// `LAMBDA_VM_WORD_STREAM`: on unless `0`; any other word refused.
#[test]
fn the_word_stream_is_on_unless_turned_off() {
    for (word, on) in [
        (None, true),
        (Some(""), true),
        (Some(" 1 "), true),
        (Some("0"), false),
        (Some(" 0 "), false),
    ] {
        assert_eq!(parse_word_stream(word).ok(), Some(on), "{word:?}");
    }
    for bad in ["2", "on", "true", "-1"] {
        assert!(parse_word_stream(Some(bad)).is_err(), "{bad}");
    }
}

/// `LAMBDA_VM_EXEC_STREAM`: unset or empty, lean where it runs (the
/// default) and full elsewhere; `full` off; `lean` refused, with its
/// reason, wherever it does not run; any other word refused.
#[test]
fn the_exec_stream_is_lean_where_it_runs_unless_full_and_refused_where_asked_and_absent() {
    for (word, lean) in [
        (None, None),
        (Some(""), None),
        (Some(" "), None),
        (Some("full"), Some(false)),
        (Some(" full "), Some(false)),
        (Some(" lean "), Some(true)),
    ] {
        assert_eq!(parse_exec_stream(word).ok(), Some(lean), "{word:?}");
    }
    for bad in ["1", "0", "Lean", "on", "none", "off"] {
        assert!(parse_exec_stream(Some(bad)).is_err(), "{bad}");
    }
    let refused = || Err(Error::Prover("does not run".into()));
    assert_eq!(resolve_exec_stream(None, Ok(())).ok(), Some(true));
    assert_eq!(resolve_exec_stream(None, refused()).ok(), Some(false));
    assert_eq!(resolve_exec_stream(Some(false), Ok(())).ok(), Some(false));
    assert_eq!(
        resolve_exec_stream(Some(false), refused()).ok(),
        Some(false)
    );
    assert_eq!(resolve_exec_stream(Some(true), Ok(())).ok(), Some(true));
    assert!(resolve_exec_stream(Some(true), refused()).is_err());
    assert!(refuse_lean_stream(true, true, 2, false, 0).is_ok());
    assert!(refuse_lean_stream(true, true, 1, false, 0).is_ok());
    for (args, why) in [
        ((false, true, 2, false, 0), "record mode"),
        ((true, false, 2, false, 0), "word memory format"),
        ((true, true, 0, false, 0), "light walk"),
        ((true, true, 2, true, 0), "sampled re-execution"),
        ((true, true, 2, false, 4), "history check"),
    ] {
        let (h, w, l, s, c) = args;
        let err = refuse_lean_stream(h, w, l, s, c);
        assert!(
            matches!(&err, Err(Error::Prover(m)) if m.contains(why)),
            "{args:?}: {err:?}"
        );
    }
}

/// `LAMBDA_VM_LIGHT_WALK`: the light walk with the walkers routing unless
/// `1` or `0` (the rollback); any other word refused.
#[test]
fn the_light_walk_routes_where_walked_unless_turned_down() {
    for (word, level) in [
        (None, 2),
        (Some(""), 2),
        (Some("2"), 2),
        (Some(" 1 "), 1),
        (Some("0"), 0),
    ] {
        assert_eq!(parse_light_walk(word).ok(), Some(level), "{word:?}");
    }
    for bad in ["3", "on", "light", "-1"] {
        assert!(parse_light_walk(Some(bad)).is_err(), "{bad}");
    }
}

/// Record mode on the fast engine unless `LAMBDA_VM_EXEC_HISTORY=0`, the
/// reference engine named, or no walkers; `1` with the reference engine
/// or no walkers refused; any other value refused; the check's re-walk
/// period a count.
#[test]
fn history_mode_is_on_unless_turned_off() {
    use executor::vm::engine::EngineKind::{Fast, Reference};
    for (engine, history, walkers, want) in [
        (None, None, 4, Some((Fast, true))),
        (Some(""), Some(" "), 4, Some((Fast, true))),
        (Some("fast"), None, 4, Some((Fast, true))),
        (None, Some("1"), 4, Some((Fast, true))),
        (Some("fast"), Some("1"), 1, Some((Fast, true))),
        (None, Some("0"), 4, Some((Reference, false))),
        (Some("fast"), Some("0"), 4, Some((Fast, false))),
        (Some("reference"), None, 4, Some((Reference, false))),
        (Some("reference"), Some("0"), 4, Some((Reference, false))),
        (None, None, 0, Some((Reference, false))),
        (Some("fast"), None, 0, Some((Fast, false))),
        (Some("reference"), Some("1"), 4, None),
        (None, Some("1"), 0, None),
        (None, Some("on"), 4, None),
        (Some("turbo"), None, 4, None),
    ] {
        let got = exec_mode_from(engine, history, walkers).ok();
        assert_eq!(got, want, "{engine:?} {history:?} {walkers} walkers");
    }
    assert_eq!(parse_exec_history(None).unwrap(), None);
    assert_eq!(parse_exec_history(Some("0")).unwrap(), Some(false));
    assert_eq!(parse_exec_history(Some("1")).unwrap(), Some(true));
    assert!(parse_exec_history(Some("on")).is_err());
    assert_eq!(parse_exec_history_check(None).unwrap(), 0);
    assert_eq!(parse_exec_history_check(Some("16")).unwrap(), 16);
    assert!(parse_exec_history_check(Some("often")).is_err());
}

/// Record mode, the default, holds as many cycles as the block holds CPU
/// rows: the history's last cycle (counted from 0) is the last row's.
#[test]
fn record_mode_holds_the_cpu_row_bound() {
    assert_eq!(
        executor::vm::history::HISTORY_MAX_CYCLES + 1,
        crate::tables::cpu::MAX_CPU_ROWS
    );
}

/// Production lays the streamed chunks out on six workers with eight
/// chunks ahead (nine unpacked at most): a permit per worker and three
/// more, so a worker goes on while the packer waits for a slow chunk.
#[test]
fn production_lays_out_on_six_workers_eight_ahead() {
    assert_eq!(BLOCK_LAYOUT_WORKERS, 6);
    assert_eq!(BLOCK_LAYOUT_AHEAD, 8);
    let options = BlockOptions::production();
    assert_eq!(options.layout_workers, BLOCK_LAYOUT_WORKERS);
    assert_eq!(options.layout_ahead, Some(BLOCK_LAYOUT_AHEAD));
    assert_eq!(BLOCK_LAYOUT_AHEAD + 1, BLOCK_LAYOUT_WORKERS + 3);
}

/// The executor's line: its own work apart from its blocked sends, and
/// whether its logs were moved or copied; no line without a streamed run.
#[test]
fn the_report_says_what_the_executor_did_apart_from_waiting() {
    let mut stamps = BlockStamps {
        streamed: (8.62, 269),
        producer: ProducerStamps {
            executor_send: 3.5,
            ..ProducerStamps::default()
        },
        executor: ExecutorStamps {
            started: 0.02,
            setup: 0.01,
            run: 2.5,
            handoff: 0.04,
            windows: 134,
            ..ExecutorStamps::default()
        },
        ..BlockStamps::default()
    };
    let line = |stamps: &BlockStamps| {
        stamps
            .report()
            .lines()
            .find(|l| l.starts_with("BLOCK EXECUTOR:"))
            .map(str::to_string)
    };
    assert_eq!(
        line(&stamps).as_deref(),
        Some(
            "BLOCK EXECUTOR: started at 0.02s · setup 0.01s · execute 2.50s · hand-off 0.04s \
             (134 windows, logs moved) · send-blocked 3.50s · own 2.55s"
        )
    );
    // The thread's faults and seconds, then the pad probe, after it.
    stamps.executor.usage = Some(ThreadUsage {
        minor_faults: 3400,
        major_faults: 0,
        system: 0.21,
        user: 3.1,
    });
    stamps.executor.pad = Some((16, 0.42));
    assert_eq!(
        line(&stamps).as_deref(),
        Some(
            "BLOCK EXECUTOR: started at 0.02s · setup 0.01s · execute 2.50s · hand-off 0.04s \
             (134 windows, logs moved) · send-blocked 3.50s · own 2.55s · faults minor 3400 major 0 \
             · system 0.21s · user 3.10s · pad probe 16 bytes a cycle in 0.42s"
        )
    );
    stamps.executor = ExecutorStamps::default();
    assert_eq!(line(&stamps), None);
}

/// The readout's two producer lines: what each thread waited on, and the
/// hand-out table by table, only the tables that handed a chunk out (the
/// box gates parse these lines).
#[test]
fn the_report_says_what_the_producer_waited_on() {
    let mut stamps = BlockStamps {
        streamed: (29.23, 558),
        producer: ProducerStamps {
            executor_send: 24.1,
            walker_recv: 0.4,
            walker_send: 11.9,
            accumulator_recv: 1.2,
            accumulator_send: 1.55,
            layout_send: 20.3,
            worker_permit: 40.2,
            worker_recv: 15.7,
        },
        ..BlockStamps::default()
    };
    let h = &mut stamps.windows.handout;
    let (cpu, store) = (StreamTable::Cpu.position(), StreamTable::Store.position());
    (h.take[cpu], h.count[cpu], h.chunks[cpu], h.copied[cpu]) = (6.5, 1.86, 142, 297_795_584);
    (h.take[store], h.count[store], h.chunks[store]) = (0.05, 0.35, 15);
    let report = stamps.report();
    let line = |prefix: &str| {
        report
            .lines()
            .find(|l| l.starts_with(prefix))
            .unwrap_or_else(|| panic!("no {prefix} line in\n{report}"))
            .to_string()
    };
    assert_eq!(
        line("BLOCK PRODUCER:"),
        "BLOCK PRODUCER: executor send-blocked 24.10s · walker recv-wait 0.40s send-blocked \
         11.90s · accumulator recv-wait 1.20s send-blocked 1.55s · layout hand-on blocked \
         20.30s · workers permit-wait 40.20s recv-wait 15.70s (summed)"
    );
    assert_eq!(
        line("BLOCK HANDOUT:"),
        "BLOCK HANDOUT: take 6.55s · count 2.21s · copied 297.8 M ops || per table (take s · \
         count s · chunks · copied ops): CPU 6.50 · 1.86 · 142 · 297.8 M | STORE 0.05 · 0.35 · \
         15 · 0.0 M"
    );
    assert_eq!(
        line("BLOCK HANDOUT COUNT:"),
        "BLOCK HANDOUT COUNT: on the accumulator's thread (the count above)"
    );
    let mut c = crate::tables::trace_builder::CountThreadStamps::default();
    let lt = StreamTable::Lt.position();
    (c.busy[cpu], c.chunks[cpu], c.busy[lt], c.chunks[lt]) = (1.25, 142, 0.5, 3);
    (c.idle, c.drain, c.merge) = (6.0, 0.04, 0.021);
    stamps.windows.count_thread = Some(c);
    let report = stamps.report();
    assert_eq!(
        report
            .lines()
            .find(|l| l.starts_with("BLOCK HANDOUT COUNT:"))
            .expect("the count's line"),
        "BLOCK HANDOUT COUNT: on a thread of its own · busy 1.75s · waited for chunks 6.00s · \
         the windows' end waited 0.04s for its last chunks and 0.021s to add its counts || \
         per table (busy s · chunks): CPU 1.25 · 142 | LT 0.50 · 3"
    );
}
