//! Test-only helpers of the parent module, kept out of its shipped code.

use super::*;

/// Test only: the coordinator seals a plan whose derived prepared roots
/// disagree with its groups' (one bit of the first), every digest and
/// challenge taken over that plan: what a worker's own consistency check of
/// a sealed plan refuses.
pub(crate) static WRONG_DERIVED_ROOT: AtomicBool = AtomicBool::new(false);

pub(super) fn io_context(error: io::Error, context: impl std::fmt::Display) -> io::Error {
    with_context(error, None, context)
}

/// Joins this process built from worker leaves' stated shapes.
pub(crate) static WORKER_JOIN_BUILDS: AtomicU64 = AtomicU64::new(0);

/// Test hook: the early join build panics or returns an error once every leaf's
/// artifacts are in, so the tests can show either one ends in the fallback.
pub(crate) static JOIN_BUILD_FAULT: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(0);

pub(crate) const JOIN_BUILD_PANICS: u8 = 1;

pub(crate) const JOIN_BUILD_FAILS: u8 = 2;

thread_local! {
    /// Test only: on the coordinator's thread, the workers in the order their
    /// first receipt was admitted.
    pub(crate) static RECEIPT_ORDER: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
    /// Test only: on the coordinator's thread, admit the receipts after the
    /// commit phase, by peer (`Some(true)`: from the last peer to the first),
    /// instead of as they arrive.
    pub(crate) static ADMIT_ORDER: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    /// Test only: on the coordinator's thread, the sealed plan's digest of
    /// its last attempt.
    pub(crate) static SEAL_DIGEST: std::cell::Cell<Option<PlanSeal>> =
        const { std::cell::Cell::new(None) };
    /// Test only: on the coordinator's thread, its id and its groups' labels
    /// by owner, as it committed them.
    pub(crate) static OWNER_LABELS: RefCell<Vec<(usize, Vec<usize>)>> =
        const { RefCell::new(Vec::new()) };
    /// Test only: on the coordinator's thread, hold Assign back until the
    /// commit phase has read every worker's last receipt and its end of
    /// receipts: a worker that needed Assign before them would stall the
    /// phase until its deadline.
    pub(crate) static HOLD_ASSIGN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Test only: the held Assign, sent after the commit phase.
    pub(super) static HELD_ASSIGN: RefCell<Option<AlignedVec>> = const { RefCell::new(None) };
    /// Test only: the workers the held Assign went to, after the commit phase.
    pub(crate) static HELD_ASSIGN_SENT: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

/// Apply count-frame faults to both the early counts and the final description.
pub(in crate::block_whir::cluster) fn fault_counts(counts: &mut range::Counts) {
    match std::env::var("LAMBDA_VM_CLUSTER_TEST_FAULT").as_deref() {
        Ok("bitwise-increment") => counts.bitwise[0] += 1,
        Ok("bitwise-multiple-rows") => {
            let middle = counts.bitwise.len() / 2;
            counts.bitwise[middle] += 3;
            *counts.bitwise.last_mut().unwrap() += 2;
        }
        Ok("bitwise-short") => {
            counts.bitwise.pop();
        }
        Ok("bitwise-field-limit") => {
            counts.bitwise[0] = math::field::goldilocks::GOLDILOCKS_PRIME;
        }
        Ok("decode-increment") => counts.decode[0].1 += 1,
        Ok("decode-unordered") => counts.decode.swap(0, 1),
        Ok("decode-out-of-range") => counts.decode = vec![(usize::MAX, 1)],
        Ok("keccak-increment") => counts.keccak += 1,
        // A SHA-256 count without its call tables, and the reverse.
        Ok("sha256-count-unstated") => counts.sha256 += 1,
        Ok("sha256-count-dropped") => counts.sha256 = 0,
        _ => {}
    }
}

pub(in crate::block_whir) fn fault_pause(name: &str) {
    if fault_is(name) {
        eprintln!("CLUSTER TEST READY {name}");
        loop {
            std::thread::park();
        }
    }
}
