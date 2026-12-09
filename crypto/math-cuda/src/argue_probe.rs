//! Per-surface device working-set counters for the argue (diagnostic; on NO
//! production decision path).
//!
//! The argue is the WHIR field-arithmetic argument: sumcheck, GKR and columns.
//! This records, per argue surface, the DEVICE-path bytes RESERVED and the
//! number of device operations, at the `reserve` sites that succeed (beside the
//! `note_device_fallback()` the refusing branches call; sumcheck.rs, gkr.rs, columns.rs
//! and card_rows.rs). A harness prints the totals; divided by the argue's wall time
//! they give an achieved memory bandwidth to compare with the card's roofline:
//!   near the roofline ⇒ MEMORY-bound ⇒ the lever is layout/reuse (keep folds
//!     resident, fuse fold+eval, stop re-materialising factors);
//!   far below it ⇒ the resident data is reused from cache, the argue is
//!     COMPUTE-bound on the extension-field arithmetic.
//!
//! Reserved bytes is the DEVICE working set per operation, so summed over the run
//! it is the HBM traffic to first order (a resident buffer re-read within an op
//! is L2/L1, not HBM). It is a robust, additive quantity — unlike a wall-timer at
//! these sites, which would double-count when one surface's reserved scope nests
//! another's (gkr's layer sumcheck inside a reserve).

use std::sync::atomic::{AtomicU64, Ordering};

/// The three argue device surfaces, matching the crates the reserve sites live
/// in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Surface {
    Sumcheck,
    Gkr,
    Columns,
}

struct Counters {
    /// Device-path bytes reserved (the working set promised to the card).
    bytes: AtomicU64,
    /// Device operations that got their reservation (i.e. ran on the device).
    calls: AtomicU64,
}

impl Counters {
    const fn zero() -> Self {
        Self {
            bytes: AtomicU64::new(0),
            calls: AtomicU64::new(0),
        }
    }
}

static SUMCHECK: Counters = Counters::zero();
static GKR: Counters = Counters::zero();
static COLUMNS: Counters = Counters::zero();

fn counters(surface: Surface) -> &'static Counters {
    match surface {
        Surface::Sumcheck => &SUMCHECK,
        Surface::Gkr => &GKR,
        Surface::Columns => &COLUMNS,
    }
}

/// Record one device-path reservation on `surface`: the bytes it promised and
/// one operation. Called at each `reserve`-SUCCESS site, beside the
/// `note_device_fallback()` the else-branch already calls.
pub fn note_device(surface: Surface, bytes: u64) {
    let c = counters(surface);
    c.bytes.fetch_add(bytes, Ordering::Relaxed);
    c.calls.fetch_add(1, Ordering::Relaxed);
}

/// `(bytes, calls)` for one surface, whole-run scope.
pub fn surface_totals(surface: Surface) -> (u64, u64) {
    let c = counters(surface);
    (
        c.bytes.load(Ordering::Relaxed),
        c.calls.load(Ordering::Relaxed),
    )
}

/// Zero every surface — call before a run whose totals are to be read, exactly
/// as the fallback counter is reset.
pub fn reset() {
    for c in [&SUMCHECK, &GKR, &COLUMNS] {
        c.bytes.store(0, Ordering::Relaxed);
        c.calls.store(0, Ordering::Relaxed);
    }
}
