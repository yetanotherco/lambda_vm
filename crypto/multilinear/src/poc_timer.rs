//! PoC C only: process-wide accumulators for the phases of a block
//! verification, in nanoseconds. Read by a diagnostic print when
//! `POC_SPLIT` is set; costs one `Instant::now()` a phase otherwise.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

pub const BLOCK: usize = 0;
pub const ARGUE: usize = 1;
pub const LOWER: usize = 2;
pub const LADDERS: usize = 3;
pub const C_SUMCHECK: usize = 4;
pub const C_REBUILD: usize = 5;
pub const C_ABSORB: usize = 6;
pub const REDUCE: usize = 7;
pub const PREPROC: usize = 8;
pub const STACKED: usize = 9;
pub const WEIGHTS: usize = 10;
pub const PREPARED_OPEN: usize = 11;
pub const TABLE_RULES: usize = 12;
const N: usize = 13;
const NAMES: [&str; N] = [
    "block", "argue", "lower", "ladders", "c_sumcheck", "c_rebuild", "c_absorb", "reduce",
    "preproc", "stacked", "weights", "prepared_open", "table_rules",
];

static SLOTS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("POC_SPLIT").is_some())
}

pub fn add(slot: usize, since: Instant) {
    SLOTS[slot].fetch_add(since.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

pub fn reset() {
    for s in &SLOTS {
        s.store(0, Ordering::Relaxed);
    }
}

pub fn report() -> String {
    NAMES
        .iter()
        .zip(&SLOTS)
        .map(|(n, s)| format!("{n}={:.3}", s.load(Ordering::Relaxed) as f64 / 1e6))
        .collect::<Vec<_>>()
        .join(" ")
}
