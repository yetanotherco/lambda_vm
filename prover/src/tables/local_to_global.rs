//! Local-to-global memory boundaries for continuations.
//!
//! Each row bookends a touched byte on the epoch-local Memory bus and carries it between epochs on
//! GlobalMemory. The final LogUp matches the prior writer's fini against the next reader's init.
//! Matching alone permits backward or self edges, so IsB20 checks `fini_epoch - 1 - init_epoch`.
//! Real labels are 1-based and genesis is 0, so the same check orders genesis and bounds the gap.
//!
//! MEMW supplies the address and final timestamp bounds through Memory. AreBytes checks the init
//! and fini values. The cross-epoch init label has no MEMW partner, so IsHalfword bounds its two
//! limbs. The epoch-local proof supplies these BITWISE checks and the global proof inherits them by
//! binding the same trace commitment. Cross-epoch order uses epoch labels because timestamps
//! restart each epoch.
//!
//! `MU` is boolean. Padding uses zero multiplicity and omitting a real row breaks its Memory chain.

use std::collections::HashMap;

use stark::lookup::{BusInteraction, BusValue, LinearTerm, Multiplicity, Packing};
use stark::trace::TraceTable;

use super::bitwise::{BitwiseOperation, BitwiseOperationType};
use super::types::{BusId, FE, GoldilocksExtension, GoldilocksField};
use crate::paged_mem::PagedMem;

/// Per-cell provenance: `(last_writer_epoch, value, timestamp)`. Unset cells read
/// back as the genesis default `(GENESIS_EPOCH, 0, 0)`.
type Provenance = PagedMem<(u64, u64, u64)>;

/// Sentinel `originating_epoch` for cells whose value comes from the program's
/// initial memory — no prior epoch wrote them. Chosen as `0`, below every real
/// (1-based) epoch label, so `init_epoch < fini_epoch` holds for genesis cells.
pub const GENESIS_EPOCH: u64 = 0;

/// The IsB20 ordering difference must fit in 20 bits. For genesis-sourced cells it equals the
/// zero-based epoch index, so the driver rejects runs above this epoch cap.
pub const MAX_EPOCHS: u64 = 1 << 20;

/// A cell's state when an epoch first touches it.
// Keep these types out of serialization. A first-read `value` can contain private input, while the
// proof bundle carries only the touched page bases.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InitClaim {
    /// Value the cell held when this epoch first touched it.
    pub value: u64,
    /// Epoch that last wrote the cell (or [`GENESIS_EPOCH`]).
    pub originating_epoch: u64,
    /// Record the originating timestamp for provenance. The local init token uses timestamp zero
    /// and GlobalMemory orders by epoch label.
    pub timestamp: u64,
}

/// A cell's state at the end of the epoch that touched it.
/// (Not serde-derived — see [`InitClaim`].)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FiniClaim {
    /// Value the cell holds at this epoch's end.
    pub value: u64,
    /// This epoch's label (1-based).
    pub epoch: u64,
    /// Last access timestamp for the cell this epoch.
    pub timestamp: u64,
}

/// The init/fini boundary claims for a single touched cell. Prover-local only:
/// it holds cell values, so it is never serialized (not serde-derived — see
/// [`InitClaim`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CellBoundary {
    pub address: u64,
    pub init: InitClaim,
    pub fini: FiniClaim,
}

/// One epoch's touched cells, each as `(address, end_value, end_timestamp)`.
pub type EpochTouches = Vec<(u64, u64, u64)>;

/// Convert a 0-based epoch index into its 1-based table label.
pub fn epoch_label(epoch_index: u64) -> u64 {
    epoch_index + 1
}

/// Compute the sparse per-epoch boundary claims.
///
/// `initial_memory` maps each address to its program-start value (originating
/// epoch [`GENESIS_EPOCH`], timestamp 0). `epochs[e]` lists the cells touched in
/// epoch `e` with their end value and end timestamp. Returns, per epoch, the
/// boundary claims for exactly the cells that epoch touched (sparse): each
/// cell's `init` is taken from the previous epoch that wrote it, and its `fini`
/// records this epoch (1-based label) as the new writer.
pub fn epoch_boundaries(
    initial_memory: &HashMap<u64, u64>,
    epochs: &[EpochTouches],
) -> Vec<Vec<CellBoundary>> {
    // provenance[addr] = (last_writer_epoch, value, timestamp)
    let mut provenance = genesis_provenance(initial_memory.iter().map(|(&a, &v)| (a, v)));

    let mut result = Vec::with_capacity(epochs.len());
    for (epoch, touched) in epochs.iter().enumerate() {
        result.push(epoch_boundary(
            &mut provenance,
            epoch_label(epoch as u64),
            touched,
        ));
    }
    result
}

/// One epoch's boundaries, taking `init` from the running `provenance` (the cell's
/// last writer) and updating `provenance` with this epoch's `fini`. `epoch` is the
/// 1-based label. This is the per-epoch step of [`epoch_boundaries`], exposed so
/// the streaming continuation prover can build each epoch's table incrementally
/// without all epochs at once.
pub fn epoch_boundary(
    provenance: &mut Provenance,
    epoch: u64,
    touched: &[(u64, u64, u64)],
) -> Vec<CellBoundary> {
    let mut boundaries = Vec::with_capacity(touched.len());
    for &(address, end_value, end_timestamp) in touched {
        // Unset cells read back as the genesis default `(GENESIS_EPOCH, 0, 0)`.
        let (originating_epoch, init_value, init_timestamp) = provenance.get(address);
        boundaries.push(CellBoundary {
            address,
            init: InitClaim {
                value: init_value,
                originating_epoch,
                timestamp: init_timestamp,
            },
            fini: FiniClaim {
                value: end_value,
                epoch,
                timestamp: end_timestamp,
            },
        });
        provenance.set(address, (epoch, end_value, end_timestamp));
    }
    boundaries
}

/// Seed the provenance store from the program's initial memory (genesis cells),
/// supplied as an `(address, value)` iterator. The continuation prover feeds the
/// paged genesis image directly, avoiding an intermediate address→value map.
pub fn genesis_provenance(genesis: impl IntoIterator<Item = (u64, u64)>) -> Provenance {
    let mut provenance = Provenance::new((GENESIS_EPOCH, 0, 0));
    for (addr, value) in genesis {
        provenance.set(addr, (GENESIS_EPOCH, value, 0));
    }
    provenance
}

// =========================================================================
// AIR trace columns
// =========================================================================

/// Column indices for the local-to-global table: one row per touched cell.
///
/// `address` and `fini_timestamp` are plain 32-bit columns (matched on the Memory
/// bus against MEMW). The cross-epoch-only `init_epoch` is stored as 16-bit
/// halfword columns ([`RANGE_CHECKED_HALFWORDS`]), checked via `IsHalfword`, and
/// rebuilt into its 32-bit bus value via [`word`]. The value bytes get the
/// batched `AreBytes` check. `fini_epoch` is a per-table constant (not a column).
/// `MU` is the real-row selector / multiplicity.
pub mod cols {
    /// address_lo: 32-bit; matched on the Memory bus against MEMW.
    pub const ADDRESS_LO: usize = 0;
    /// address_hi: 32-bit; matched on the Memory bus against MEMW.
    pub const ADDRESS_HI: usize = 1;

    /// Init value: a single byte, like PAGE's `value`.
    pub const INIT_VALUE: usize = 2;

    // Init epoch — GlobalMemory-bus only, range-checked: two halfwords
    // (`init_epoch = INIT_EPOCH_0 + 2^16·INIT_EPOCH_1`).
    pub const INIT_EPOCH_0: usize = 3;
    pub const INIT_EPOCH_1: usize = 4;

    /// Fini value: a single byte.
    pub const FINI_VALUE: usize = 5;

    /// fini_timestamp_lo: 32-bit; matched on the Memory bus against MEMW.
    pub const FINI_TIMESTAMP_LO: usize = 6;
    /// fini_timestamp_hi: 32-bit; matched on the Memory bus against MEMW.
    pub const FINI_TIMESTAMP_HI: usize = 7;

    /// MU: real-row selector / LogUp multiplicity (1 on real rows, 0 on padding).
    pub const MU: usize = 8;

    pub const NUM_COLUMNS: usize = 9;

    /// The halfword columns (cross-epoch-only quantities), in order — every column
    /// that is `IsHalfword`-checked.
    pub const RANGE_CHECKED_HALFWORDS: [usize; 2] = [INIT_EPOCH_0, INIT_EPOCH_1];
}

/// The two halfwords of an epoch label (genesis `0` or a small 1-based index, all
/// well under 2^32).
fn epoch_halfwords(epoch: u64) -> [u64; 2] {
    debug_assert!(epoch < (1 << 32), "epoch label exceeds 32 bits");
    [epoch & 0xFFFF, (epoch >> 16) & 0xFFFF]
}

// =========================================================================
// Trace generation
// =========================================================================

/// Build the local-to-global trace: one row per touched cell's boundary claims,
/// padded up to a power of two. Real rows set `MU = 1`; padding rows stay all-zero
/// (`MU = 0`), so they fire no interactions.
pub fn generate_local_to_global_trace(
    boundaries: &[CellBoundary],
) -> TraceTable<GoldilocksField, GoldilocksExtension> {
    let num_rows = boundaries.len().next_power_of_two().max(1);
    let mut data = crate::tables::types::zeroed_fe_vec(num_rows * cols::NUM_COLUMNS);

    for (row, b) in boundaries.iter().enumerate() {
        let base = row * cols::NUM_COLUMNS;
        let init_epoch = epoch_halfwords(b.init.originating_epoch);

        // Plain 32-bit columns (MEMW-checked on the Memory bus).
        data[base + cols::ADDRESS_LO] = FE::from(b.address & 0xFFFF_FFFF);
        data[base + cols::ADDRESS_HI] = FE::from(b.address >> 32);
        data[base + cols::FINI_TIMESTAMP_LO] = FE::from(b.fini.timestamp & 0xFFFF_FFFF);
        data[base + cols::FINI_TIMESTAMP_HI] = FE::from(b.fini.timestamp >> 32);
        // Byte values (AreBytes-checked).
        data[base + cols::INIT_VALUE] = FE::from(b.init.value & 0xFF);
        data[base + cols::FINI_VALUE] = FE::from(b.fini.value & 0xFF);
        // Cross-epoch-only quantity as IsHalfword-checked halfwords.
        data[base + cols::INIT_EPOCH_0] = FE::from(init_epoch[0]);
        data[base + cols::INIT_EPOCH_1] = FE::from(init_epoch[1]);
        // Real-row selector.
        data[base + cols::MU] = FE::one();
    }

    TraceTable::new_main(data, cols::NUM_COLUMNS, 1)
}

// =========================================================================
// Bus interactions
// =========================================================================

/// A 32-bit value reconstructed from its two halfword columns: `lo + 2^16·hi`.
fn word(lo_col: usize, hi_col: usize) -> BusValue {
    BusValue::linear(vec![
        LinearTerm::Column {
            coefficient: 1,
            column: lo_col,
        },
        LinearTerm::Column {
            coefficient: 1 << 16,
            column: hi_col,
        },
    ])
}

/// A column read directly as a single field element (a 32-bit word or a byte).
pub(crate) fn direct(column: usize) -> BusValue {
    BusValue::Packed {
        start_column: column,
        packing: Packing::Direct,
    }
}

fn mu() -> Multiplicity {
    Multiplicity::Column(cols::MU)
}

/// Receive the prior writer's init and send this epoch's fini on GlobalMemory. Final aggregation
/// balances them across epochs, so a single epoch need not balance. Timestamps belong only to the
/// local Memory bus. Padding sends nothing.
pub fn bus_interactions(epoch_label: u64) -> Vec<BusInteraction> {
    vec![
        // init: receive the token left by the originating epoch. No timestamp: the
        // chain is ordered by epoch, and timestamps are epoch-local (see cols).
        BusInteraction::receiver(
            BusId::GlobalMemory,
            mu(),
            vec![
                direct(cols::ADDRESS_LO),
                direct(cols::ADDRESS_HI),
                direct(cols::INIT_VALUE),
                word(cols::INIT_EPOCH_0, cols::INIT_EPOCH_1),
            ],
        ),
        // fini: send the token for the next epoch to consume.
        BusInteraction::sender(
            BusId::GlobalMemory,
            mu(),
            vec![
                direct(cols::ADDRESS_LO),
                direct(cols::ADDRESS_HI),
                direct(cols::FINI_VALUE),
                BusValue::constant(epoch_label),
            ],
        ),
    ]
}

/// Bookend the epoch-local Memory chain for each touched RAM byte at timestamp zero and at its
/// final access. MEMW binds the address and final timestamp. See [`range_check_interactions`] for
/// the value bounds.
pub fn memory_bus_interactions() -> Vec<BusInteraction> {
    vec![
        // init: receive the cell's initial token at the epoch-start seed (ts = 0).
        BusInteraction::receiver(
            BusId::Memory,
            mu(),
            vec![
                BusValue::constant(0),
                direct(cols::ADDRESS_LO),
                direct(cols::ADDRESS_HI),
                BusValue::constant(0),
                BusValue::constant(0),
                direct(cols::INIT_VALUE),
            ],
        ),
        // fini: send the cell's final token at the last access timestamp.
        BusInteraction::sender(
            BusId::Memory,
            mu(),
            vec![
                BusValue::constant(0),
                direct(cols::ADDRESS_LO),
                direct(cols::ADDRESS_HI),
                direct(cols::FINI_TIMESTAMP_LO),
                direct(cols::FINI_TIMESTAMP_HI),
                direct(cols::FINI_VALUE),
            ],
        ),
    ]
}

/// With multiplicity `MU`, use AreBytes for both values, IsHalfword for the init label limbs and
/// IsB20 for `fini_epoch - 1 - init_epoch`. The latter rules out future and self references. MEMW
/// supplies address and timestamp bounds, and commitment equality carries all local bounds into the
/// global proof. Keep [`collect_bitwise_from_l2g`] in sync.
pub fn range_check_interactions(epoch_label: u64) -> Vec<BusInteraction> {
    // `epoch_label` is a 1-based fini epoch, never `GENESIS_EPOCH` (0): genesis is
    // only ever an `init`/originating epoch, never a fini. The ordering term below
    // computes `epoch_label - 1 - init_epoch`, so a 0 label would make the constant
    // `-1` (field `p-1`) and no honest prover could satisfy the IsB20 check.
    debug_assert!(epoch_label >= 1, "epoch_label must be a 1-based fini epoch");
    let mut interactions = Vec::with_capacity(2 + cols::RANGE_CHECKED_HALFWORDS.len());
    interactions.push(BusInteraction::sender(
        BusId::AreBytes,
        mu(),
        vec![direct(cols::INIT_VALUE), direct(cols::FINI_VALUE)],
    ));
    for &column in &cols::RANGE_CHECKED_HALFWORDS {
        interactions.push(BusInteraction::sender(
            BusId::IsHalfword,
            mu(),
            vec![direct(column)],
        ));
    }
    // Ordering: IsB20[epoch_label - 1 - init_epoch], where
    // init_epoch = INIT_EPOCH_0 + 2^16·INIT_EPOCH_1.
    interactions.push(BusInteraction::sender(
        BusId::IsB20,
        mu(),
        vec![BusValue::linear(vec![
            LinearTerm::Constant(epoch_label as i64 - 1),
            LinearTerm::Column {
                coefficient: -1,
                column: cols::INIT_EPOCH_0,
            },
            LinearTerm::Column {
                coefficient: -(1 << 16),
                column: cols::INIT_EPOCH_1,
            },
        ])],
    ));
    interactions
}

/// The BITWISE lookups the L2G range checks + ordering check send, so the BITWISE
/// table's multiplicities balance the [`range_check_interactions`] senders. Emits,
/// per real row, one `AreBytes`, one `IsHalfword` per cross-epoch halfword, and one
/// `IsB20` for the ordering difference. Padding rows fire nothing (`MU = 0`), so
/// none are emitted for them.
pub fn collect_bitwise_from_l2g(boundaries: &[CellBoundary]) -> Vec<BitwiseOperation> {
    let per_row = 2 + cols::RANGE_CHECKED_HALFWORDS.len();
    let mut ops = Vec::with_capacity(boundaries.len() * per_row);

    let push_halfword = |ops: &mut Vec<BitwiseOperation>, v16: u64| {
        ops.push(BitwiseOperation::halfword(
            BitwiseOperationType::IsHalf,
            (v16 & 0xFF) as u8,
            ((v16 >> 8) & 0xFF) as u8,
        ));
    };

    for b in boundaries {
        ops.push(BitwiseOperation::byte_op(
            BitwiseOperationType::AreBytes,
            (b.init.value & 0xFF) as u8,
            (b.fini.value & 0xFF) as u8,
        ));
        let init_epoch = epoch_halfwords(b.init.originating_epoch);
        for v in init_epoch {
            push_halfword(&mut ops, v);
        }
        // Ordering: IsB20[fini_epoch - 1 - init_epoch]. Honest rows have
        // init_epoch < fini_epoch, so the difference is a small non-negative value.
        let diff = b.fini.epoch - 1 - b.init.originating_epoch;
        debug_assert!(diff < MAX_EPOCHS, "epoch gap exceeds IsB20 range");
        ops.push(BitwiseOperation::b20(
            (diff & 0xFF) as u8,
            ((diff >> 8) & 0xFF) as u8,
            ((diff >> 16) & 0xF) as u8,
        ));
    }

    ops
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ordering_rejects_future_reference() {
        // A future or self reference makes `fini_epoch - 1 - init_epoch` a field value outside the
        // IsB20 range, leaving the ordering send unmatched.
        let order_value = |fini_label: u64, init_epoch: u64| -> FE {
            FE::from(fini_label - 1) - FE::from(init_epoch)
        };

        // Honest: epoch 5 consuming epoch 2's fini → 5 - 1 - 2 = 2, in range.
        let honest = order_value(5, 2);
        assert!(*honest.value() < (1 << 20));

        // Forged future reference: epoch 5's init claims originating epoch 9.
        let forged = order_value(5, 9);
        assert!(
            *forged.value() >= (1 << 20),
            "a future-epoch reference must fall outside the IsB20 range"
        );

        // Forged self reference: epoch 5's init claims originating epoch 5.
        // 5 - 1 - 5 = -1 in the field → also out of range.
        let self_ref = order_value(5, 5);
        assert!(*self_ref.value() >= (1 << 20));
    }
}
