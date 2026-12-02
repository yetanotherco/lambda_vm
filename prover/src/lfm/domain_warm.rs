//! The recursion proofs' domains and twiddles built ahead of their card holds.
//!
//! Warm each filled trace length before the proof takes its card permit.

#[cfg(test)]
use std::sync::atomic::{AtomicU64, Ordering};

use stark::proof::options::ProofOptions;

use super::trace::LfmTraces;
use crate::tables::types::GoldilocksField;

#[cfg(test)]
static BYTES: AtomicU64 = AtomicU64::new(0);

/// The shortest table length warmed: the LFM's padded heights start at 4 rows,
/// and a shorter table (a one-row chip) costs nothing to build at its prove.
const MIN_ROWS: usize = 4;

/// Every table's row count of at least [`MIN_ROWS`], chunks included, each
/// length once, in order.
fn lengths(traces: &LfmTraces) -> Vec<usize> {
    let mut rows: Vec<usize> = [
        &traces.const_,
        &traces.balu,
        &traces.xalu,
        &traces.select,
        &traces.bitdec,
        &traces.hash,
        &traces.keccak,
        &traces.lanes,
        &traces.hint,
        &traces.public,
        &traces.range,
        &traces.keccak_rc,
        &traces.bitwise,
    ]
    .into_iter()
    .chain(&traces.hash_tail)
    .chain(&traces.merged)
    .chain(&traces.blake3)
    .chain(&traces.keccak_rnd)
    .map(|t| t.num_rows())
    .filter(|&n| n >= MIN_ROWS)
    .collect();
    rows.sort_unstable();
    rows.dedup();
    rows
}

/// Builds the domain and twiddles of every table length of `traces` under
/// `options` that the cache does not hold yet; returns how many it built.
/// Call it from a plain thread, never a rayon worker.
pub(crate) fn warm(traces: &LfmTraces, options: &ProofOptions) -> usize {
    let built: Vec<u64> = lengths(traces)
        .into_iter()
        .filter_map(|n| {
            stark::prover::warm_domain_twiddles::<GoldilocksField>(
                options.blowup_factor as usize,
                options.coset_offset,
                n,
            )
        })
        .collect();
    #[cfg(test)]
    BYTES.fetch_add(built.iter().sum::<u64>(), Ordering::Relaxed);
    built.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The counters are process-wide: one of these tests at a time.
    fn lock() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// ★ A proof's table lengths are built once and found after: the second
    /// warm builds nothing (the proof's own `multi_prove` lookups then hit,
    /// which the stark crate's test shows value for value).
    #[test]
    fn a_proofs_lengths_are_built_once_then_found() {
        let _g = lock();
        use crate::tables::types::FE;
        let program = super::super::programs::trivial_program();
        // A blowup and coset offset no other test proves under: the
        // process-wide cache holds none of these keys yet.
        let mut opts = stark::proof::options::GoldilocksCubicProofOptions::with_blowup(8)
            .expect("blowup 8 is valid");
        opts.coset_offset = 11;
        let arenas = vec![
            (0..4u64)
                .map(|i| core::array::from_fn(|j| FE::from(1_000 * (i + 1) + j as u64)))
                .collect(),
        ];
        let hasher = super::super::registry::build_artifacts(&program, &opts).hasher;
        let filled =
            super::super::proof::lfm_execute_and_fill(&program, &arenas, hasher).expect("filled");
        let warmed: Vec<usize> = lengths(filled.traces())
            .into_iter()
            .filter(|l| l.is_power_of_two())
            .collect();
        let n = warmed.len();
        assert!(n > 0, "a proof has tables");
        // Each entry holds n·(2·blowup + 3) field elements (the LDE coset and
        // trace roots, the two-half sets, the coset weights), 8 bytes each.
        let want: u64 = warmed.iter().map(|&l| (l * (2 * 8 + 3) * 8) as u64).sum();
        let before = BYTES.load(Ordering::Relaxed);
        assert_eq!(warm(filled.traces(), &opts), n, "every length built once");
        assert_eq!(
            BYTES.load(Ordering::Relaxed) - before,
            want,
            "their bytes counted"
        );
        assert_eq!(warm(filled.traces(), &opts), 0, "then found");
        assert_eq!(
            BYTES.load(Ordering::Relaxed) - before,
            want,
            "found ones count nothing"
        );
    }
}
