//! Proof of concept (pair scaling): KECCAK_RND tables handed from a worker's
//! range to the coordinator's by count. The coordinator sends the quota in
//! Start (`keep` tables); a worker builds only that many KECCAK_RND tables of
//! its range and sends the round operations past them to the coordinator,
//! whose range builds them. Every permutation still gets its 24 round rows
//! exactly once in the block. Prover side only: the verifier is unchanged.

use crate::tables::keccak::KeccakOperation;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::mpsc::Sender;
use std::sync::{Condvar, Mutex};
use std::time::Duration;

static WORKER: AtomicBool = AtomicBool::new(false);
/// The worker's quota of KECCAK_RND tables, from Start (0: off).
static KEEP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// The coordinator's attempt failed or a surplus piece was lost: the finish's
/// wait ends with an error.
static FAILED: AtomicBool = AtomicBool::new(false);
/// How long the coordinator's finish waits for the worker's last piece.
const SURPLUS_WAIT: Duration = Duration::from_secs(30);
static COORDINATOR: AtomicBool = AtomicBool::new(false);
static SINK: Mutex<Option<Sender<Vec<u8>>>> = Mutex::new(None);
/// The coordinator's received surplus and whether the worker sent its last.
static EXTRA: Mutex<(Vec<KeccakOperation>, bool)> = Mutex::new((Vec::new(), false));
/// The coordinator's KECCAK_RND op sequence in arrival order (its own ops
/// as its walk absorbs them, the surplus as it arrives), how many of its own
/// ops and of the surplus it holds.
static SEQUENCE: Mutex<(Vec<KeccakOperation>, usize, usize)> = Mutex::new((Vec::new(), 0, 0));
/// The worker's surplus ops sent so far (an index into its KECCAK ops).
static SENT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static ARRIVED: Condvar = Condvar::new();

const WORDS: usize = 51;

/// The worker's KECCAK_RND tables kept, from Start.
pub(crate) fn keep_tables() -> Option<usize> {
    let keep = KEEP.load(Relaxed);
    (keep > 0).then_some(keep)
}

/// A worker's range: its surplus goes to `sink` under the quota `keep`
/// (`None` ends the range).
pub(crate) fn set_worker(sink: Option<Sender<Vec<u8>>>, keep: Option<usize>) {
    let keep = keep.filter(|_| sink.is_some()).unwrap_or(0);
    KEEP.store(keep, Relaxed);
    WORKER.store(keep > 0, Relaxed);
    SENT.store(0, Relaxed);
    *SINK.lock().unwrap() = sink;
}

/// The coordinator's range: it waits for a worker's surplus at its finish.
pub(crate) fn set_coordinator(on: bool) {
    COORDINATOR.store(on, Relaxed);
    FAILED.store(false, Relaxed);
    *EXTRA.lock().unwrap() = (Vec::new(), false);
    *SEQUENCE.lock().unwrap() = (Vec::new(), 0, 0);
}

/// Ends the coordinator's hand-over on every exit of its attempt.
pub(crate) struct CoordinatorGuard;

impl CoordinatorGuard {
    pub(crate) fn start(on: bool) -> Self {
        set_coordinator(on);
        Self
    }
}

impl Drop for CoordinatorGuard {
    fn drop(&mut self) {
        set_coordinator(false);
    }
}

/// The coordinator's attempt failed: wake the finish's wait with an error.
pub(crate) fn fail_surplus() {
    FAILED.store(true, Relaxed);
    let _guard = EXTRA.lock().unwrap();
    ARRIVED.notify_all();
}

/// The ops a worker's KECCAK_RND tables of `rows` rows stop at.
pub(crate) fn worker_cap_ops(rows: usize) -> Option<usize> {
    if !WORKER.load(Relaxed) || rows == 0 {
        return None;
    }
    keep_tables().map(|tables| tables * rows / 24)
}

/// A piece of the worker's surplus: `ops`, its KECCAK ops up to `upto`;
/// `last` once its walk is over (the rest, maybe none).
pub(crate) fn send_piece(ops: &[KeccakOperation], upto: usize, last: bool) {
    SENT.store(upto, Relaxed);
    let mut bytes = Vec::with_capacity(1 + ops.len() * WORDS * 8);
    bytes.push(u8::from(last));
    for op in ops {
        bytes.extend_from_slice(&op.timestamp.to_le_bytes());
        for word in op.input.iter().chain(&op.output) {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
    }
    eprintln!(
        "POC RND HANDOVER: worker sends {} surplus ops ({} bytes, last {last})",
        ops.len(),
        bytes.len()
    );
    if let Some(sink) = SINK.lock().unwrap().as_ref() {
        let _ = sink.send(bytes);
    }
}

/// The ops the worker has sent so far (an index into its KECCAK ops).
pub(crate) fn sent_upto() -> usize {
    SENT.load(Relaxed)
}

/// The coordinator's reader: a piece of a worker's surplus arrived.
pub(crate) fn deposit(bytes: &[u8]) -> Result<(), String> {
    if !COORDINATOR.load(Relaxed) {
        return Err("a KECCAK_RND surplus frame without a hand-over".into());
    }
    let (&flag, body) = bytes
        .split_first()
        .ok_or("an empty KECCAK_RND surplus frame")?;
    if body.len() % (WORDS * 8) != 0 {
        return Err("a KECCAK_RND surplus frame of a partial op".into());
    }
    let word =
        |chunk: &[u8], i: usize| u64::from_le_bytes(chunk[8 * i..8 * i + 8].try_into().unwrap());
    let ops = body.chunks_exact(WORDS * 8).map(|chunk| KeccakOperation {
        timestamp: word(chunk, 0),
        state_addr: 0,
        input: std::array::from_fn(|i| word(chunk, 1 + i)),
        output: std::array::from_fn(|i| word(chunk, 26 + i)),
        sponge: None,
    });
    let mut extra = EXTRA.lock().unwrap();
    extra.0.extend(ops);
    extra.1 |= flag == 1;
    eprintln!(
        "POC RND HANDOVER: coordinator holds {} surplus ops (last {})",
        extra.0.len(),
        extra.1
    );
    ARRIVED.notify_all();
    Ok(())
}

/// The coordinator's streamed chunks: whether it waits for a surplus, and if
/// so the surplus so far and whether it is whole. Its KECCAK_RND list is the
/// surplus first, then its own ops.
pub(crate) fn coordinator_surplus() -> Option<(usize, bool)> {
    if !COORDINATOR.load(Relaxed) {
        return None;
    }
    let extra = EXTRA.lock().unwrap();
    Some((extra.0.len(), extra.1))
}

/// The coordinator's walk: its own ops so far (`own`, the whole list read
/// from `own_seen`) and the surplus arrived so far appended to its sequence;
/// the sequence's length. `None` off the handover.
pub(crate) fn coordinator_append(
    own_len: usize,
    own_from: impl FnOnce(usize) -> Vec<KeccakOperation>,
) -> Option<usize> {
    if !COORDINATOR.load(Relaxed) {
        return None;
    }
    // EXTRA before SEQUENCE, as the finish takes them.
    let extra = EXTRA.lock().unwrap();
    let mut seq = SEQUENCE.lock().unwrap();
    if own_len < seq.1 {
        FAILED.store(true, Relaxed);
        eprintln!(
            "POC RND HANDOVER: coordinator's own list shrank from {} to {own_len}",
            seq.1
        );
    }
    if own_len > seq.1 {
        let own = own_from(seq.1);
        seq.0.extend(own);
        seq.1 = own_len;
    }
    if extra.0.len() > seq.2 {
        let from = seq.2;
        seq.0.extend_from_slice(&extra.0[from..]);
        seq.2 = extra.0.len();
    }
    Some(seq.0.len())
}

/// The sequence's ops `from..to`.
pub(crate) fn sequence_range(from: usize, to: usize) -> Vec<KeccakOperation> {
    SEQUENCE.lock().unwrap().0[from..to].to_vec()
}

/// The coordinator's finish: its whole sequence, its remaining own ops
/// (`own`, the whole list) and the rest of the surplus (waited for) appended.
pub(crate) fn coordinator_sequence(
    own: impl FnOnce() -> Vec<KeccakOperation>,
) -> Result<Option<Vec<KeccakOperation>>, String> {
    if !COORDINATOR.load(Relaxed) {
        return Ok(None);
    }
    let own = own();
    let own = own.as_slice();
    let t = std::time::Instant::now();
    let guard = EXTRA.lock().unwrap();
    let (extra, _) = ARRIVED
        .wait_timeout_while(guard, SURPLUS_WAIT, |extra| {
            !extra.1 && !FAILED.load(Relaxed)
        })
        .unwrap();
    if FAILED.load(Relaxed) {
        return Err("the attempt failed before the KECCAK_RND surplus was whole".into());
    }
    if !extra.1 {
        return Err(format!(
            "the KECCAK_RND surplus was not whole after {SURPLUS_WAIT:?}"
        ));
    }
    let mut seq = SEQUENCE.lock().unwrap();
    let from = seq.1;
    eprintln!(
        "POC RND HANDOVER: coordinator's finish: own list {} (walk appended {from}), sequence so far {}",
        own.len(),
        seq.0.len()
    );
    seq.0.extend_from_slice(&own[from.min(own.len())..]);
    seq.1 = own.len();
    let from = seq.2;
    seq.0.extend_from_slice(&extra.0[from..]);
    seq.2 = extra.0.len();
    eprintln!(
        "POC RND HANDOVER: coordinator's finish: sequence of {} ops ({} own, {} surplus, whole {}) after waiting {:.3}s",
        seq.0.len(),
        seq.1,
        seq.2,
        extra.1,
        t.elapsed().as_secs_f64()
    );
    Ok(Some(seq.0.clone()))
}
