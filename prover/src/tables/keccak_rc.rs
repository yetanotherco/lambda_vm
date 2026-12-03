//! KECCAK_RC: Precomputed round constant lookup table for Keccak-f[1600].
//!
//! 24 rows (one per round), padded to 32. Each row maps a round index to its
//! 8-byte round constant. The round chip looks up `(round) → rc[8]` via the
//! `KeccakRc` bus.
//!
//! Follows the BITWISE preprocessed-table pattern: precomputed columns are
//! committed via a static lookup table (with recompute as fallback for
//! `ProofOptions` not covered by the static table).

use stark::lookup::{BusInteraction, BusValue, Multiplicity, Packing};
use stark::proof::options::ProofOptions;
use stark::trace::TraceTable;

use executor::vm::instruction::execution::KECCAK_RC;

use super::types::{BusId, FE, GoldilocksExtension, GoldilocksField, VmTable};

// =========================================================================
// Column indices
// =========================================================================

pub mod cols {
    /// Round index (0..23)
    pub const ROUND: usize = 0;
    /// RC bytes [0..7] — 8 bytes of the round constant (little-endian)
    pub const RC: usize = 1;
    pub const RC_END: usize = RC + 8; // = 9
    /// Multiplicity (how many times this row is looked up)
    pub const MU: usize = 9;

    pub const NUM_COLUMNS: usize = 10;
}

/// Number of precomputed columns (everything except MU).
pub const NUM_PRECOMPUTED_COLS: usize = 9;

/// Number of real rows (one per keccak round).
pub const NUM_REAL_ROWS: usize = 24;

/// Number of rows in the trace (padded to next power of 2).
pub const NUM_ROWS: usize = 32;

/// Whether this table is preprocessed.
pub const fn is_preprocessed() -> bool {
    true
}

/// Generate one precomputed row: [round, rc_byte0, ..., rc_byte7].
pub const fn generate_row(round: usize) -> [u64; NUM_PRECOMPUTED_COLS] {
    let rc_val = if round < 24 { KECCAK_RC[round] } else { 0 };
    [
        round as u64,
        rc_val & 0xFF,
        (rc_val >> 8) & 0xFF,
        (rc_val >> 16) & 0xFF,
        (rc_val >> 24) & 0xFF,
        (rc_val >> 32) & 0xFF,
        (rc_val >> 40) & 0xFF,
        (rc_val >> 48) & 0xFF,
        (rc_val >> 56) & 0xFF,
    ]
}

// =========================================================================
// Preprocessed commitment
// =========================================================================

/// The precomputed columns themselves, one per column, `NUM_ROWS` tall.
///
/// The multilinear path checks a proof's claimed openings against these instead
/// of comparing a commitment, so it needs the values and not just their root.
pub fn preprocessed_columns() -> Vec<Vec<FE>> {
    let mut columns: Vec<Vec<FE>> = (0..NUM_PRECOMPUTED_COLS)
        .map(|_| Vec::with_capacity(NUM_ROWS))
        .collect();
    for idx in 0..NUM_ROWS {
        let row = generate_row(idx);
        for (col_idx, &value) in row.iter().enumerate() {
            columns[col_idx].push(FE::from(value));
        }
    }
    columns
}

/// The table's root, computed on first use. The WHIR verifier checks these
/// columns directly against [`preprocessed_columns`] and never forces it; the
/// univariate prover recomputes it and refuses a mismatch.
pub fn lazy_commitment(options: &ProofOptions) -> stark::lookup::LazyCommitment {
    crate::tables::page::deferred_root(preprocessed_columns, options)
}

// =========================================================================
// Trace generation
// =========================================================================

/// Generate the KECCAK_RC trace table.
///
/// All precomputed columns are filled; MU is initialized to zero and must be
/// updated via `update_multiplicities` after all round-chip lookups are known.
pub fn generate_keccak_rc_trace() -> TraceTable<GoldilocksField, GoldilocksExtension> {
    let mut trace = TraceTable::new_main(
        crate::tables::types::zeroed_fe_vec(NUM_ROWS * cols::NUM_COLUMNS),
        cols::NUM_COLUMNS,
        1,
    );
    let table = &mut trace.main_table;

    for idx in 0..NUM_ROWS {
        let row = generate_row(idx);
        for (col_idx, &value) in row.iter().enumerate() {
            table.set_u64(idx, col_idx, value);
        }
        // MU = 0 (will be updated later)
    }

    trace
}

/// Increment MU for each round lookup.
///
/// Called after the round chip's trace is generated. Each keccak permutation
/// call produces 24 round lookups (one per round), so each round row's MU
/// equals the number of keccak operations.
pub fn update_multiplicities(
    trace: &mut TraceTable<GoldilocksField, GoldilocksExtension>,
    num_keccak_ops: usize,
) {
    for round in 0..NUM_REAL_ROWS {
        trace
            .main_table
            .set_u64(round, cols::MU, num_keccak_ops as u64);
    }
}

// =========================================================================
// Bus interactions
// =========================================================================

/// Single receiver on the KeccakRc bus.
///
/// Format: [round(Direct), rc[0](Direct), ..., rc[7](Direct)]
pub fn bus_interactions() -> Vec<BusInteraction> {
    let mut values = vec![BusValue::Packed {
        start_column: cols::ROUND,
        packing: Packing::Direct,
    }];
    for i in 0..8 {
        values.push(BusValue::Packed {
            start_column: cols::RC + i,
            packing: Packing::Direct,
        });
    }

    vec![BusInteraction::receiver(
        BusId::KeccakRc,
        Multiplicity::Column(cols::MU),
        values,
    )]
}
