//! Count the streamed chunks before dropping their op lists. The counter receives chunks in
//! accumulator order so DECODE and BITWISE totals and the last ECALL agree with inline counting. [`HandoutCounter::finish`] merges the results after the walk. Use the same
//! collectors on either thread.
//!
//! [`WindowedTraceBuilder::drop_streamed_ops`]: super::WindowedTraceBuilder::drop_streamed_ops
//! [`WindowedTraceBuilder::count_handout_on_thread`]:
//! super::WindowedTraceBuilder::count_handout_on_thread

use std::sync::Arc;
use std::sync::mpsc::{Sender, channel};
use std::time::Instant;

use super::super::{
    CpuOperation, LtOperation, RegRow, ShiftOperation, bitwise, collect_bitwise_from_lt_ops,
    lt_row_lookups,
};
use super::{Segments, StreamTable};
use crate::Error;
use crate::tables::decode::DecodeTable;
use crate::tables::{register_residual, shift};

/// The (timestamp, next pc) of the last ECALL among `ops`.
pub(super) fn last_ecall(ops: &Segments<CpuOperation>, decode: &DecodeTable) -> Option<(u64, u64)> {
    ops.iter()
        .rev()
        .find(|op| decode.entry(op.decode_row).fields.ecall)
        .map(|op| (op.timestamp, op.next_pc))
}

/// A MEMW_R chunk's BITWISE lookups.
pub(super) fn count_memw_register(
    rows: &Segments<RegRow>,
    histogram: &mut bitwise::BitwiseHistogram,
) {
    for part in rows.slices() {
        register_residual::count_bitwise_from_residual(part, histogram)
    }
}

/// An LT chunk's BITWISE lookups: its ops' and its rows' μ bounds (the chunk
/// is one LT table, `types::MU_MAX`).
pub(super) fn count_lt(ops: &Segments<LtOperation>, histogram: &mut bitwise::BitwiseHistogram) {
    for part in ops.slices() {
        histogram.add_ops(&collect_bitwise_from_lt_ops(part))
    }
    histogram.add_ops(&lt_row_lookups(
        ops.slices().into_iter().flat_map(|part| part.iter()),
    ));
}

/// A SHIFT chunk's BITWISE lookups.
pub(super) fn count_shift(
    ops: &Segments<ShiftOperation>,
    histogram: &mut bitwise::BitwiseHistogram,
) {
    for part in ops.slices() {
        histogram.add_ops(&shift::collect_bitwise_from_shift(part))
    }
}

/// A chunk handed to the counter: its ops as the parts it lies in, shared
/// with the chunk the layout generates.
pub(super) enum CountWork {
    Cpu(Segments<CpuOperation>),
    MemwRegister(Segments<RegRow>),
    Lt(Segments<LtOperation>),
    Shift(Segments<ShiftOperation>),
}

/// Where the counter's thread spent its time, seconds, and what the builder
/// waited for it. A measurement.
#[derive(Clone, Copy, Debug, Default)]
pub struct CountThreadStamps {
    /// Counting, per streamed table in [`StreamTable::ALL`] order.
    pub busy: [f64; StreamTable::COUNT],
    /// The chunks counted, per streamed table.
    pub chunks: [usize; StreamTable::COUNT],
    /// Waiting for a chunk.
    pub idle: f64,
    /// The builder's wait, once the windows were walked, for the chunks the
    /// thread had still to count.
    pub drain: f64,
    /// The builder's adding the thread's counts to its own.
    pub merge: f64,
}

/// What the counter counted: the builder adds it to its own
/// ([`super::WindowedTraceBuilder::join_handout_count`]).
pub(super) struct Counts {
    pub(super) histogram: bitwise::BitwiseHistogram,
    /// DECODE's lookups, by row.
    pub(super) decode_rows: Vec<u64>,
    pub(super) last_ecall: Option<(u64, u64)>,
    pub(super) stamps: CountThreadStamps,
}

impl Counts {
    /// One chunk counted, as the accumulator's thread counts it; DECODE's
    /// lookups into `decode_rows` instead of DECODE's trace. Its table.
    fn count(&mut self, work: CountWork, decode: &DecodeTable) -> StreamTable {
        match work {
            CountWork::Cpu(ops) => {
                for op in ops.iter() {
                    let row = op.decode_row as usize;
                    if row >= self.decode_rows.len() {
                        self.decode_rows.resize(row + 1, 0);
                    }
                    self.decode_rows[row] += 1;
                }
                if let Some(ecall) = last_ecall(&ops, decode) {
                    self.last_ecall = Some(ecall);
                }
                StreamTable::Cpu
            }
            CountWork::MemwRegister(rows) => {
                count_memw_register(&rows, &mut self.histogram);
                StreamTable::MemwRegister
            }
            CountWork::Lt(ops) => {
                count_lt(&ops, &mut self.histogram);
                StreamTable::Lt
            }
            CountWork::Shift(ops) => {
                count_shift(&ops, &mut self.histogram);
                StreamTable::Shift
            }
        }
    }
}

/// The counter's thread and the channel that feeds it, in run order.
pub(super) struct HandoutCounter {
    tx: Sender<CountWork>,
    thread: std::thread::JoinHandle<Counts>,
}

impl HandoutCounter {
    /// The thread, up and waiting for chunks. An error when the thread does
    /// not start.
    pub(super) fn spawn(decode: Arc<DecodeTable>) -> std::io::Result<Self> {
        let (tx, rx) = channel::<CountWork>();
        let thread = std::thread::Builder::new()
            .name("handout-count".to_string())
            .spawn(move || {
                let mut counts = Counts {
                    histogram: bitwise::BitwiseHistogram::new(),
                    decode_rows: vec![0; decode.padding_row() + 1],
                    last_ecall: None,
                    stamps: CountThreadStamps::default(),
                };
                loop {
                    let t = Instant::now();
                    let Ok(work) = rx.recv() else {
                        break;
                    };
                    counts.stamps.idle += t.elapsed().as_secs_f64();
                    let t = Instant::now();
                    let table = counts.count(work, &decode);
                    let i = table.position();
                    counts.stamps.busy[i] += t.elapsed().as_secs_f64();
                    counts.stamps.chunks[i] += 1;
                }
                counts
            })?;
        Ok(Self { tx, thread })
    }

    /// Hands the thread a chunk to count. A thread that stopped (it panicked)
    /// is reported by [`Self::finish`].
    pub(super) fn send(&self, work: CountWork) {
        let _ = self.tx.send(work);
    }

    /// No more chunks: what the thread counted, once it has counted every
    /// chunk sent (`stamps.drain` the wait for it).
    pub(super) fn finish(self) -> Result<Counts, Error> {
        let t = Instant::now();
        let Self { tx, thread } = self;
        drop(tx);
        let mut counts = thread
            .join()
            .map_err(|_| Error::Prover("the hand-out's count thread panicked".to_string()))?;
        counts.stamps.drain = t.elapsed().as_secs_f64();
        Ok(counts)
    }
}
