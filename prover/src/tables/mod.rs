//! 64-bit VM prover tables.
//!
//! This module contains the table definitions for proving 64-bit RISC-V VM execution.
//!
//! ## Tables
//!
//! - **BITWISE**: Precomputed lookup table for bitwise operations (2^20 rows)
//! - **LT**: Less-than comparison table
//! - **CPU**: Main execution table
//! - **DECODE**: Instruction decode table
//! - **BRANCH**: Branch target calculation table
//! - **HALT**: Single-row halt table
//! - **IS_WH**: Range check for the top 48 bits of `DWordWHH` addresses (one row per distinct pair)
//!
//! ## Memory Tables
//!
//! - **MEMW**: Memory word read/write table (unaligned/split-timestamp path, 49 cols, 26 interactions)
//! - **MEMW_A**: Memory word read/write table (aligned fast path, 29 cols, 20 interactions)
//! - **LOAD**: Memory load with extension table
//! - **MEM_LOAD**, **MEM_STORE**: a CPU load or store checked in one row with its memory tokens (the fused memory format)
//! - **MEM_LOAD8**, **MEM_STORE8**, **MEM_LOADW**, **MEM_STOREW**, **MEM_LOAD2W**, **MEM_STORE2W**: a CPU load or store checked in one row with its words' tokens, by the words it touches (the word memory format, `word_cpu`)
//! - **PAGE_W**, **MEMW_W**: a page's words' first and last tokens, and a chip's word access (the word memory format)
//! - **PAGE**: Paged memory init/final table (one per used page)
//! - **REGISTER**: Register init/final table for x0-x31, x254, and x255 word addresses

pub mod types;

pub mod gpack;
pub(crate) mod gpack_seeds;

pub mod arith256;
pub mod arith256_div;
pub mod arith256_wide;
pub mod bitwise;
pub mod blake3;
pub mod branch;
pub mod bytewise;
#[cfg(test)]
mod call_tables_tests;
pub mod copy;
pub mod copy_w;
#[cfg(test)]
mod copy_w_tests;
pub mod cpu;
pub mod cpu32;
pub mod decode;
pub mod dvrm;
pub mod ecdas;
pub mod ecrec;
pub mod ecrec_w;
#[cfg(test)]
mod ecrec_w_tests;
pub mod ecsm;
pub mod eq;
pub mod fp381;
pub mod fused_memory;
pub mod global_memory;
pub mod halt;
pub mod hint;
pub mod is_wh;
pub mod keccak;
pub mod keccak_rc;
pub mod keccak_rnd;
pub mod keccak_w;
#[cfg(test)]
mod keccak_w_tests;
pub mod load;
pub mod local_bytes;
pub mod local_to_global;
pub mod lt;
/// The fused memory tables' records as the card's fill reads them, as the
/// streamed hand-out holds their chunks.
pub(crate) mod mem_card;
/// The fused memory tables' card fills against the host's: a box test, with
/// a card.
#[cfg(all(test, feature = "cuda", feature = "parallel"))]
mod mem_card_tests;
pub mod mem_load;
pub mod mem_load2w;
pub mod mem_load8;
pub mod mem_loadw;
pub mod mem_store;
pub mod mem_store2w;
pub mod mem_store8;
pub mod mem_storew;
pub mod memw;
pub mod memw_aligned;
pub mod memw_register;
pub mod memw_w;
pub mod mul;
pub mod page;
#[cfg(test)]
mod page_configs_tests;
#[cfg(test)]
mod page_run_tests;
pub mod page_w;
pub mod register;
pub mod register_residual;
pub mod sha256;
pub mod sha256_common;
pub mod sha256_k;
pub mod sha256_round;
pub mod sha256_schedule;
#[cfg(test)]
mod sha256_tests;
pub mod shift;
pub mod store;
pub mod trace_builder;
pub mod trace_hash;
pub mod word_cpu;
#[cfg(test)]
mod word_cpu_tests;
pub mod word_memory;
#[cfg(test)]
mod word_memory_tests;

/// The card fill's records, synthetic sets and host known-answer vectors.
#[cfg(test)]
mod card_fill_inputs;
/// The card's table fills against the host's, word for word, and timed: a
/// box test (`--ignored`), with a card.
#[cfg(all(test, feature = "cuda", feature = "parallel"))]
mod card_fill_tests;

pub use types::BusId;

/// Blowup factors for which we ship static preprocessed-table commitments
/// (bitwise and keccak_rc), pinned by the `static_commitments_tests` drift
/// suite and emitted by the `compute_static_commitments` binary. Shared
/// between the generator and the drift tests so adding a blowup here cannot
/// silently skip a test.
pub const STATIC_BLOWUP_FACTORS: &[u8] = &[2, 4, 8];

/// Blowup factors for which the ONE-ROW (S2) twins of those static
/// commitments ship (`static_commitment_one_row` and the page twins), emitted
/// by `compute_static_commitments --layout row` and pinned by the one-row drift
/// tests. Only the blowup the knob is measured at (4 for
/// the base and for the LFM chips): under one row any other blowup is a hard
/// miss, never a recompute.
pub const STATIC_BLOWUP_FACTORS_ONE_ROW: &[u8] = &[4];

/// Blowup factors for which the POSEIDON1 twins of the bitwise and keccak_rc
/// static commitments ship (`static_commitment_p1`), emitted by
/// `compute_static_commitments --hash p1` and pinned by the Poseidon1 drift
/// tests. Only the blowup the block's proof family commits its LFM tables at
/// (4), in row pairs: the one key its provers and verifiers ask for. Any
/// other key under Poseidon1 is computed
/// ([`crate::hash_pin::static_root_under`]).
pub const STATIC_BLOWUP_FACTORS_P1: &[u8] = &[4];

/// Per-table maximum rows, sized so each chunk uses roughly the same memory.
///
/// Effective width = main_cols + 3 × bus_interactions (extension field = 3× cost).
/// MEMW (effective width 127) at 2^19 is the baseline; other tables are scaled
/// proportionally: max_rows = (127 × 2^19) / effective_width, rounded to 2^N and
/// capped at 2^20.
/// (* MEMW_A formula gives 2^20, but set to 2^19 to match MEMW chunk geometry;
///    benchmarks show better parallel throughput with smaller chunks.)
/// († MUL formula gives 2^19; kept at 2^20, not re-tuned since its width grew.)
///
/// | Table   | Main | Bus | Eff.width | Max rows |
/// |---------|------|-----|-----------|----------|
/// | MEMW    |  49  |  26 |    127    |  2^19    |
/// | MEMW_A  |  29  |  20 |     89    |  2^19 *  |
/// | CPU     |  37  |  20 |     97    |  2^19    |
/// | DVRM    |  34  |  35 |    139    |  2^19    |
/// | MUL     |  26  |  25 |    101    |  2^20 †  |
/// | LT      |  17  |  10 |     47    |  2^20    |
/// | SHIFT   |  29  |  17 |     80    |  2^20    |
/// | LOAD    |  18  |   5 |     33    |  2^20    |
/// | BRANCH  |  14  |   6 |     32    |  2^20    |
/// | MEMW_R  |  10  |   7 |     31    |  2^20    |
pub mod max_rows {
    pub const CPU: usize = 1 << 19; // 524,288   — eff. width 97
    pub const MEMW: usize = 1 << 19; // 524,288  — eff. width 127 (baseline)
    pub const MEMW_A: usize = 1 << 19; // 524,288 — eff. width 89
    pub const DVRM: usize = 1 << 19; // 524,288  — eff. width 139
    pub const MUL: usize = 1 << 20; // 1,048,576 — eff. width 101
    pub const LT: usize = 1 << 20; // 1,048,576  — eff. width 47
    pub const SHIFT: usize = 1 << 20; // 1,048,576 — eff. width 80
    pub const LOAD: usize = 1 << 20; // 1,048,576 — eff. width 33
    pub const BRANCH: usize = 1 << 20; // 1,048,576 — eff. width 32
    pub const MEMW_R: usize = 1 << 20; // 1,048,576 — eff. width 31
    // Auxiliary ALU / memory / CPU32 dispatch chips
    pub const EQ: usize = 1 << 20;
    pub const BYTEWISE: usize = 1 << 20;
    pub const STORE: usize = 1 << 20;
    pub const CPU32: usize = 1 << 19;
    // The fused memory format's tables, at LOAD's and STORE's rows.
    pub const MEM_LOAD: usize = 1 << 20;
    pub const MEM_STORE: usize = 1 << 20;
}

/// Per-table maximum row limits, configurable for different environments.
///
/// `Default` uses the production values from [`max_rows`].
/// [`MaxRowsConfig::small`] uses 2^5 for low-memory testing.
#[derive(Debug, Clone, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct MaxRowsConfig {
    pub cpu: usize,
    pub memw: usize,
    pub memw_aligned: usize,
    pub dvrm: usize,
    pub mul: usize,
    pub lt: usize,
    pub shift: usize,
    pub load: usize,
    pub branch: usize,
    pub memw_register: usize,
    pub eq: usize,
    pub bytewise: usize,
    pub store: usize,
    pub cpu32: usize,
    /// The fused memory format's MEM_LOAD and MEM_STORE tables.
    pub mem_load: usize,
    pub mem_store: usize,
}

/// The uniform table cap this process proves at, or `None` for the production
/// per-table values.
///
/// ★ ONE READER, AND IT IS THIS ONE. [`MaxRowsConfig::default`] is what decides
/// how an epoch is chunked, so anything that wants to describe the posture a
/// run was proven at has to ask the same question the same way. A second parse
/// of `LAMBDA_VM_MAX_ROWS_LOG2` somewhere else is how a label comes to name a
/// posture the epochs were not chunked at — and the transcript pin is exactly
/// such a label, since its counts ARE the chunking.
pub(crate) fn max_rows_log2_override() -> Option<u32> {
    let v = std::env::var("LAMBDA_VM_MAX_ROWS_LOG2").ok()?;
    let n: u32 = v
        .parse()
        .expect("LAMBDA_VM_MAX_ROWS_LOG2 must be an integer");
    assert!(
        (5..=26).contains(&n),
        "LAMBDA_VM_MAX_ROWS_LOG2 must be in 5..=26, got {n}"
    );
    Some(n)
}

impl Default for MaxRowsConfig {
    /// The production values from [`max_rows`], unless
    /// `LAMBDA_VM_MAX_ROWS_LOG2` overrides them with one uniform cap.
    ///
    /// The env knob is a prover-side SHAPE choice, like `TABLE_PARALLELISM` is
    /// a resource one: chunk counts already ride the statement (the verifier
    /// reads them from the proof it checks, never from this config), so two
    /// provers with different caps produce differently-chunked but equally
    /// verifiable epochs. It exists for compression-posture measurement — the
    /// production 2^19/2^20 values are sized for equal-memory parallel chunks,
    /// which multiplies SUB-PROOFS per epoch, and every extra sub-proof is a
    /// leg the recursion wrap pays for. Tall-table postures (2^24) trade chunk
    /// parallelism for fewer legs.
    fn default() -> Self {
        if let Some(n) = max_rows_log2_override() {
            return Self::uniform(1 << n);
        }
        Self {
            cpu: max_rows::CPU,
            memw: max_rows::MEMW,
            memw_aligned: max_rows::MEMW_A,
            dvrm: max_rows::DVRM,
            mul: max_rows::MUL,
            lt: max_rows::LT,
            shift: max_rows::SHIFT,
            load: max_rows::LOAD,
            branch: max_rows::BRANCH,
            memw_register: max_rows::MEMW_R,
            eq: max_rows::EQ,
            bytewise: max_rows::BYTEWISE,
            store: max_rows::STORE,
            cpu32: max_rows::CPU32,
            mem_load: max_rows::MEM_LOAD,
            mem_store: max_rows::MEM_STORE,
        }
    }
}

impl MaxRowsConfig {
    /// One cap for every table — the tall-table posture the env override uses.
    pub fn uniform(rows: usize) -> Self {
        Self {
            cpu: rows,
            memw: rows,
            memw_aligned: rows,
            dvrm: rows,
            mul: rows,
            lt: rows,
            shift: rows,
            load: rows,
            branch: rows,
            memw_register: rows,
            eq: rows,
            bytewise: rows,
            store: rows,
            cpu32: rows,
            mem_load: rows,
            mem_store: rows,
        }
    }

    /// Small limits for low-memory testing. Generates multiple chunks
    /// per table even for tiny programs (~32 rows per chunk).
    pub fn small() -> Self {
        Self {
            cpu: 1 << 5,
            memw: 1 << 5,
            memw_aligned: 1 << 5,
            dvrm: 1 << 5,
            mul: 1 << 5,
            lt: 1 << 5,
            shift: 1 << 5,
            load: 1 << 5,
            branch: 1 << 5,
            memw_register: 1 << 5,
            eq: 1 << 5,
            bytewise: 1 << 5,
            store: 1 << 5,
            cpu32: 1 << 5,
            mem_load: 1 << 5,
            mem_store: 1 << 5,
        }
    }
}
