//! EXPERIMENT (never a PR): the operations of one verify, by kind and by phase.
//!
//! Counters alone, on under the feature `op-count`; without it every call is empty. One global
//! phase, so the split is right only on ONE thread (`RAYON_NUM_THREADS=1`); the sums are right on any.

/// What is counted.
pub mod k {
    pub const EXT_MUL: usize = 0;
    pub const EXT_SQUARE: usize = 1;
    pub const EXT_ADD: usize = 2;
    pub const EXT_SUB: usize = 3;
    pub const EXT_NEG: usize = 4;
    pub const EXT_DOUBLE: usize = 5;
    pub const EXT_INV: usize = 6;
    pub const MIX_MUL: usize = 7;
    pub const MIX_ADD: usize = 8;
    pub const MIX_SUB: usize = 9;
    /// Base products and squares, those inside an inversion too.
    pub const BASE_MUL: usize = 10;
    /// Raw base additions and doubles, those inside the extension's operations too.
    pub const BASE_ADD: usize = 11;
    pub const BASE_SUB: usize = 12;
    pub const BASE_NEG: usize = 13;
    pub const BASE_INV: usize = 14;
    /// BLAKE3 compressions of the transcript, and all others (trees, nonces).
    pub const B3_SPONGE: usize = 15;
    pub const B3_OTHER: usize = 16;
    pub const KECCAK_F: usize = 17;
    /// Bytes the transcript absorbs (its own re-absorbed squeezes left out), and its squeezes.
    pub const ABSORBED: usize = 18;
    pub const SQUEEZES: usize = 19;
    /// Bytes of the opened values, and of the tree nodes the proof gives.
    pub const OPENED: usize = 20;
    pub const NODES: usize = 21;
    pub const LEAVES: usize = 22;
    /// Bytes hashed by the `blake3` crate: release records, templates, files.
    pub const FILE_BYTES: usize = 23;
    /// Words of the walked leaves' structural streams (written, digested, compared).
    pub const STREAM_WORDS: usize = 24;
    pub const PAGES: usize = 25;
    pub const PIECES: usize = 26;
    pub const TMPL_ROWS: usize = 27;
    pub const TMPL_CELLS: usize = 28;
    pub const LANE_PRODUCTS: usize = 29;
    pub const LANE_COLUMN_PRODUCTS: usize = 30;
    pub const B3L_ROWS: usize = 31;
    pub const N: usize = 32;
}

/// Where.
pub mod p {
    pub const REST: usize = 0;
    pub const L1_POINT: usize = 1;
    pub const L1_TEMPLATES: usize = 2;
    pub const L1_PAGES: usize = 3;
    pub const L1_B3L: usize = 4;
    pub const L1_FIXED: usize = 5;
    pub const STATEMENT: usize = 6;
    pub const LADDER: usize = 7;
    pub const CONSTRAINT: usize = 8;
    pub const REDUCE: usize = 9;
    pub const BATCH: usize = 10;
    pub const ROUND_SUMCHECK: usize = 11;
    pub const ROUND_OOD: usize = 12;
    pub const FINAL_POLY: usize = 13;
    pub const FINAL_WEIGHT: usize = 14;
    pub const Q_SAMPLE: usize = 15;
    pub const Q_LEAF: usize = 16;
    pub const Q_PATH: usize = 17;
    pub const Q_FOLD: usize = 18;
    pub const Q_CLAIM: usize = 19;
    pub const Q_FINAL: usize = 20;
    pub const N: usize = 21;
}

#[cfg(feature = "op-count")]
mod on {
    use super::{k, p};
    use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};

    static COUNTS: [[AtomicU64; k::N]; p::N] =
        [const { [const { AtomicU64::new(0) }; k::N] }; p::N];
    static PHASE: AtomicUsize = AtomicUsize::new(0);
    static SPONGE: AtomicBool = AtomicBool::new(false);
    /// The allocator's: bytes ever allocated, live, most live.
    pub static MEM: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

    const KINDS: [&str; k::N] = [
        "ext_mul", "ext_square", "ext_add", "ext_sub", "ext_neg", "ext_double", "ext_inv",
        "mix_mul", "mix_add", "mix_sub", "base_mul", "base_add_raw", "base_sub_raw",
        "base_neg_raw", "base_inv", "b3_sponge", "b3_other", "keccak_f", "absorbed_bytes",
        "squeezes", "opened_bytes", "node_bytes", "leaves", "file_bytes", "stream_words", "pages",
        "pieces", "tmpl_rows", "tmpl_cells", "lane_products", "lane_column_products", "b3l_rows",
    ];
    const PHASES: [&str; p::N] = [
        "rest", "l1_point", "l1_templates", "l1_pages", "l1_b3l", "l1_fixed", "statement",
        "ladder", "constraint", "reduce", "batch", "round_sumcheck", "round_ood", "final_poly",
        "final_weight", "q_sample", "q_leaf", "q_path", "q_fold", "q_claim", "q_final",
    ];

    #[inline(always)]
    pub fn add(kind: usize, n: u64) {
        COUNTS[PHASE.load(Relaxed)][kind].fetch_add(n, Relaxed);
    }

    #[inline(always)]
    pub fn compression() {
        add(if SPONGE.load(Relaxed) { k::B3_SPONGE } else { k::B3_OTHER }, 1);
    }

    pub struct Phase(usize);
    pub fn phase(at: usize) -> Phase {
        Phase(PHASE.swap(at, Relaxed))
    }
    impl Drop for Phase {
        fn drop(&mut self) {
            PHASE.store(self.0, Relaxed);
        }
    }

    pub struct Sponge(bool);
    pub fn sponge() -> Sponge {
        Sponge(SPONGE.swap(true, Relaxed))
    }
    impl Drop for Sponge {
        fn drop(&mut self) {
            SPONGE.store(self.0, Relaxed);
        }
    }

    /// The count of `kind` since the last lap, over every phase.
    pub fn now(kind: usize) -> u64 {
        COUNTS.iter().map(|row| row[kind].load(Relaxed)).sum()
    }

    /// Prints the counts since the last lap as `step`'s, a line a phase, and sets them back.
    #[cfg(feature = "std")]
    pub fn lap(step: &str) {
        for (row, phase) in COUNTS.iter().zip(PHASES) {
            let mut line = alloc::string::String::new();
            for (c, kind) in row.iter().zip(KINDS) {
                let n = c.swap(0, Relaxed);
                if n > 0 {
                    line += &alloc::format!(" {kind}={n}");
                }
            }
            if !line.is_empty() {
                std::eprintln!("OPCOUNT [{step}] {phase}:{line}");
            }
        }
        let [total, live, most] = [0, 1, 2].map(|i| MEM[i].load(Relaxed));
        std::eprintln!("OPMEM [{step}] allocated_since_start={total} live={live} most_live={most}");
    }
}

#[cfg(not(feature = "op-count"))]
mod on {
    #[inline(always)]
    pub fn add(_: usize, _: u64) {}
    #[inline(always)]
    pub fn compression() {}
    pub struct Phase;
    #[inline(always)]
    pub fn phase(_: usize) -> Phase {
        Phase
    }
    pub struct Sponge;
    #[inline(always)]
    pub fn sponge() -> Sponge {
        Sponge
    }
    #[inline(always)]
    pub fn lap(_: &str) {}
    #[inline(always)]
    pub fn now(_: usize) -> u64 {
        0
    }
}

pub use on::*;

#[inline(always)]
pub fn hit(kind: usize) {
    add(kind, 1);
}

/// Extension products, products by a base value and base products now ([`now`]): three marks'
/// differences split one phase by table.
pub fn products() -> [u64; 3] {
    [now(k::EXT_MUL) + now(k::EXT_SQUARE), now(k::MIX_MUL), now(k::BASE_MUL)]
}
