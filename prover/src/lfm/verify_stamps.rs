//! The levels verifier's seconds by step, for `verify-block --time`.
//!
//! A recorder is armed on the calling thread for one call ([`record`]); while
//! it is armed, each step of the verifier's derivation stamps its seconds
//! ([`stamp`]), with the process's resident set and its peak read right after
//! the step. Unarmed (every prover, and every verifier nobody asked to time)
//! a stamp records nothing. A report only: nothing reads the stamps but the
//! caller of [`record`].

use std::cell::{Cell, RefCell};
use std::time::Instant;

/// One step of a verification: its name, its seconds, and the process's
/// resident set and peak resident set (Linux `VmRSS`, `VmHWM`; `None`
/// elsewhere) when it ended.
#[derive(Clone, Debug, PartialEq)]
pub struct VerifyStamp {
    pub step: String,
    pub secs: f64,
    pub resident: Option<u64>,
    pub peak: Option<u64>,
}

std::thread_local! {
    /// The armed recorder's stamps on this thread; `None` when unarmed.
    static STAMPS: RefCell<Option<Vec<VerifyStamp>>> = const { RefCell::new(None) };
    /// The last program finished on this thread: its compile's and its
    /// admission check's seconds ([`note_finish`]).
    static FINISH: Cell<Option<[f64; 2]>> = const { Cell::new(None) };
}

/// Runs `f` with a recorder armed on this thread, and returns its result and
/// the steps it stamped, in order. A recorder armed already (a nested call)
/// is set aside and restored afterwards, its stamps untouched.
pub fn record<R>(f: impl FnOnce() -> R) -> (R, Vec<VerifyStamp>) {
    struct Restore(Option<Vec<VerifyStamp>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            let outer = self.0.take();
            STAMPS.with(|s| *s.borrow_mut() = outer);
        }
    }
    let restore = Restore(STAMPS.with(|s| s.borrow_mut().replace(Vec::new())));
    let out = f();
    let stamps = STAMPS.with(|s| s.borrow_mut().take()).unwrap_or_default();
    drop(restore);
    (out, stamps)
}

/// Whether a recorder is armed on this thread.
pub(crate) fn armed() -> bool {
    STAMPS.with(|s| s.borrow().is_some())
}

/// Stamps `step` at `secs` on this thread's armed recorder, if any, with the
/// process's memory read now.
pub(crate) fn stamp(step: &str, secs: f64) {
    if !armed() {
        return;
    }
    let (resident, peak) = (status_bytes("VmRSS:"), status_bytes("VmHWM:"));
    push(step, secs, resident, peak);
}

/// [`stamp`] for a part of a step whose seconds were measured inside it and
/// reported when it returned: no memory is read, since a reading now would
/// be the whole step's, not this part's. The step's last part takes
/// [`stamp`].
pub(crate) fn stamp_part(step: &str, secs: f64) {
    if armed() {
        push(step, secs, None, None);
    }
}

fn push(step: &str, secs: f64, resident: Option<u64>, peak: Option<u64>) {
    STAMPS.with(|s| {
        if let Some(stamps) = s.borrow_mut().as_mut() {
            stamps.push(VerifyStamp {
                step: step.to_string(),
                secs,
                resident,
                peak,
            });
        }
    });
}

/// A field of `/proc/self/status` in bytes (Linux; `None` elsewhere).
fn status_bytes(field: &str) -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    status
        .lines()
        .find_map(|l| l.strip_prefix(field))
        .and_then(|v| v.trim().trim_end_matches("kB").trim().parse::<u64>().ok())
        .map(|kib| kib << 10)
}

/// A clock over consecutive steps: each [`Lap::stamp`] stamps the seconds
/// since the last one (or since [`Lap::start`]).
pub(crate) struct Lap(Instant);

impl Lap {
    pub(crate) fn start() -> Self {
        Self(Instant::now())
    }

    /// The seconds since the last lap, without stamping; the clock restarts.
    pub(crate) fn take(&mut self) -> f64 {
        let secs = self.0.elapsed().as_secs_f64();
        self.0 = Instant::now();
        secs
    }

    /// Stamps `step` at the seconds since the last lap; the clock restarts.
    pub(crate) fn stamp(&mut self, step: &str) {
        let secs = self.take();
        stamp(step, secs);
    }
}

/// Leaves the seconds of a program's compile and admission check for the
/// caller that finished it ([`take_finish`]), on this thread.
pub(crate) fn note_finish(compile: f64, validate: f64) {
    FINISH.with(|c| c.set(Some([compile, validate])));
}

/// The last finished program's compile and admission seconds on this thread,
/// cleared; `None` when none was finished since the last take.
pub(crate) fn take_finish() -> Option<[f64; 2]> {
    FINISH.with(Cell::take)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An armed recorder keeps its stamps in order; a stamp with no recorder
    /// armed is dropped; a nested recorder sets the outer one aside and
    /// gives it back untouched.
    #[test]
    fn a_recorder_keeps_its_own_stamps_in_order() {
        stamp("unarmed", 1.0);
        assert!(!armed());
        let ((), outer) = record(|| {
            stamp("first", 0.5);
            let ((), inner) = record(|| stamp("inner", 0.25));
            assert_eq!(
                inner.iter().map(|s| s.step.as_str()).collect::<Vec<_>>(),
                ["inner"]
            );
            assert!(armed(), "the outer recorder is back");
            stamp("second", 0.75);
        });
        assert!(!armed());
        let steps: Vec<(&str, f64)> = outer.iter().map(|s| (s.step.as_str(), s.secs)).collect();
        assert_eq!(steps, [("first", 0.5), ("second", 0.75)]);
        let ((), none) = record(|| ());
        assert!(none.is_empty(), "a recorder starts empty");
    }

    /// A program's finish seconds are taken once.
    #[test]
    fn a_finish_is_taken_once() {
        let _ = take_finish();
        note_finish(1.0, 2.0);
        assert_eq!(take_finish(), Some([1.0, 2.0]));
        assert_eq!(take_finish(), None);
    }
}
