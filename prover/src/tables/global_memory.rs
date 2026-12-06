//! GLOBAL_MEMORY bookends the cross-epoch chain with one table per touched page. Each row sends a
//! genesis byte and receives the final byte on GlobalMemory. An untouched byte cancels at the
//! genesis label.
//!
//! OFFSET is preprocessed. ELF and runtime INIT is also preprocessed and bound by
//! [`page::compute_precomputed_commitment`]. Private INIT is a committed trace column, as in PAGE.
//! The proof need not bundle the raw page, but openings can expose committed values.
//!
//! Tokens use `(address_lo, address_hi, value, epoch)`. The address is the page base plus OFFSET,
//! and L2G proves ordering by epoch because timestamps restart each epoch.

use stark::lookup::{BusInteraction, BusValue, LinearTerm, Multiplicity};

use super::local_to_global::{GENESIS_EPOCH, direct};
use super::types::BusId;

// =========================================================================
// Column indices
// =========================================================================

/// Column definitions for the GLOBAL_MEMORY table.
///
/// `address` is virtual, computed as `page_base + offset`; it is NOT a column.
pub mod cols {
    /// offset: Row index (0, 1, ..., page_size-1) - preprocessed
    pub const OFFSET: usize = 0;

    /// init: Genesis byte value (from ELF or 0) - preprocessed
    pub const INIT: usize = 1;

    // Note: there is no init-epoch column. The genesis token always carries
    // `GENESIS_EPOCH`, so the GM-GENESIS sender emits it as a constant (like L2G's
    // `fini_epoch`), saving a column and removing a prover-chosen value.

    /// fini: Final byte value after the last touching epoch
    pub const FINI: usize = 2;

    /// fini_epoch: Last epoch that touched the cell (`GENESIS_EPOCH` if untouched)
    pub const FINI_EPOCH: usize = 3;

    // Note: no fini-timestamp column. The GlobalMemory bus carries no timestamp
    // (the cross-epoch chain is ordered by epoch); timestamps are epoch-local.

    /// Total number of columns
    pub const NUM_COLUMNS: usize = 4;
}

/// Number of preprocessed columns (OFFSET, INIT). Identical to PAGE's preprocessed
/// columns, so the preprocessed commitment is shared with PAGE — compute it with
/// [`page::compute_precomputed_commitment`].
pub const NUM_PREPROCESSED_COLS: usize = 2;

// =========================================================================
// Bus interactions
// =========================================================================

/// Send genesis and receive finalization using `local_to_global::bus_interactions` token order. The
/// address is the page base plus preprocessed offset.
pub fn bus_interactions(page_base: u64) -> Vec<BusInteraction> {
    let page_base_lo = page_base & 0xFFFF_FFFF;
    let page_base_hi = page_base >> 32;

    let address_lo = BusValue::linear(vec![
        LinearTerm::Constant(page_base_lo as i64),
        LinearTerm::Column {
            coefficient: 1,
            column: cols::OFFSET,
        },
    ]);
    let address_hi = BusValue::constant(page_base_hi);

    vec![
        // GM-GENESIS: send the genesis token [address, init, GENESIS]. No timestamp:
        // the GlobalMemory chain is ordered by epoch (timestamps are epoch-local).
        BusInteraction::sender(
            BusId::GlobalMemory,
            Multiplicity::One,
            vec![
                address_lo.clone(),
                address_hi.clone(),
                direct(cols::INIT),
                BusValue::constant(GENESIS_EPOCH),
            ],
        ),
        // FINI inherits AreBytes from the matching L2G final token. A separate lookup would
        // duplicate that check.
        BusInteraction::receiver(
            BusId::GlobalMemory,
            Multiplicity::One,
            vec![
                address_lo,
                address_hi,
                direct(cols::FINI),
                direct(cols::FINI_EPOCH),
            ],
        ),
    ]
}
