//! Proof of concept (pair scaling): KECCAK_RND tables handed from a worker's
//! range to the coordinator's by count. Under `LAMBDA_VM_POC_RND_KEEP=<tables>`
//! a worker builds only that many KECCAK_RND tables of its range and sends the
//! round operations past them to the coordinator, whose range builds them.
//! Every permutation still gets its 24 round rows exactly once in the block.

use crate::tables::keccak::KeccakOperation;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::mpsc::Sender;
use std::sync::{Condvar, Mutex};
use std::time::Duration;

static WORKER: AtomicBool = AtomicBool::new(false);
static COORDINATOR: AtomicBool = AtomicBool::new(false);
static SINK: Mutex<Option<Sender<Vec<u8>>>> = Mutex::new(None);
static EXTRA: Mutex<Option<Vec<KeccakOperation>>> = Mutex::new(None);
static ARRIVED: Condvar = Condvar::new();

const WORDS: usize = 51;

/// The worker's KECCAK_RND tables kept, `LAMBDA_VM_POC_RND_KEEP`.
pub(crate) fn keep_tables() -> Option<usize> {
    std::env::var("LAMBDA_VM_POC_RND_KEEP")
        .ok()?
        .trim()
        .parse()
        .ok()
}

/// A worker's range: its surplus goes to `sink` (`None` ends the range).
pub(crate) fn set_worker(sink: Option<Sender<Vec<u8>>>) {
    WORKER.store(sink.is_some() && keep_tables().is_some(), Relaxed);
    *SINK.lock().unwrap() = sink;
}

/// The coordinator's range: it waits for a worker's surplus at its finish.
pub(crate) fn set_coordinator(on: bool) {
    COORDINATOR.store(on && keep_tables().is_some(), Relaxed);
    *EXTRA.lock().unwrap() = None;
}

/// The ops a worker's KECCAK_RND tables of `rows` rows stop at.
pub(crate) fn worker_cap_ops(rows: usize) -> Option<usize> {
    if !WORKER.load(Relaxed) || rows == 0 {
        return None;
    }
    keep_tables().map(|tables| tables * rows / 24)
}

/// A worker's surplus ops, sent to the coordinator (an empty list too).
pub(crate) fn send_surplus(ops: &[KeccakOperation]) {
    let mut bytes = Vec::with_capacity(ops.len() * WORDS * 8);
    for op in ops {
        bytes.extend_from_slice(&op.timestamp.to_le_bytes());
        for word in op.input.iter().chain(&op.output) {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
    }
    eprintln!(
        "POC RND HANDOVER: worker sends {} surplus ops ({} bytes)",
        ops.len(),
        bytes.len()
    );
    if let Some(sink) = SINK.lock().unwrap().as_ref() {
        let _ = sink.send(bytes);
    }
}

/// The coordinator's reader: a worker's surplus arrived.
pub(crate) fn deposit(bytes: &[u8]) -> Result<(), String> {
    if bytes.len() % (WORDS * 8) != 0 {
        return Err("a KECCAK_RND surplus frame of a partial op".into());
    }
    let word = |chunk: &[u8], i: usize| u64::from_le_bytes(chunk[8 * i..8 * i + 8].try_into().unwrap());
    let ops: Vec<KeccakOperation> = bytes
        .chunks_exact(WORDS * 8)
        .map(|chunk| KeccakOperation {
            timestamp: word(chunk, 0),
            state_addr: 0,
            input: std::array::from_fn(|i| word(chunk, 1 + i)),
            output: std::array::from_fn(|i| word(chunk, 26 + i)),
            sponge: None,
        })
        .collect();
    eprintln!("POC RND HANDOVER: coordinator received {} surplus ops", ops.len());
    *EXTRA.lock().unwrap() = Some(ops);
    ARRIVED.notify_all();
    Ok(())
}

/// The coordinator's finish: the worker's surplus ops, waited for.
pub(crate) fn coordinator_extra() -> Option<Vec<KeccakOperation>> {
    if !COORDINATOR.load(Relaxed) {
        return None;
    }
    let t = std::time::Instant::now();
    let guard = EXTRA.lock().unwrap();
    let (mut guard, _) = ARRIVED
        .wait_timeout_while(guard, Duration::from_secs(30), |extra| extra.is_none())
        .unwrap();
    let extra = guard.take();
    eprintln!(
        "POC RND HANDOVER: coordinator's finish took {:?} surplus ops after waiting {:.3}s",
        extra.as_ref().map(Vec::len),
        t.elapsed().as_secs_f64()
    );
    extra
}
