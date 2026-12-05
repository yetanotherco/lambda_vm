//! In [`MemoryFormat::Split`], LOAD and STORE receive MemoryOp and send MEMW messages. In
//! [`MemoryFormat::Fused`], eligible CPU accesses are checked in one row by [`super::mem_load`] or
//! [`super::mem_store`]. The shared row carries the values that the message would have tied
//! together. Other CPU accesses and accelerator requests keep their separate memory tables.
//!
//! [`memory_check_interactions`] uses the MEMW_A limb checks. IsHalfword bounds the last byte of
//! the address span so it cannot cross the low halfword. Two checked step limbs make `ts - old_ts =
//! 1 + STEP_0 + 2^16·STEP_1` positive on the shared high timestamp word. The width flags gate
//! matching old and new byte tokens, so bytes beyond the requested width cannot affect memory.

use stark::lookup::{BusInteraction, BusValue, LinearTerm, Multiplicity, Packing};

use super::bitwise::{BitwiseOperation, BitwiseOperationType};
use super::memw_aligned::step_fits_limbs;
use super::types::BusId;

/// How a block checks the CPU's loads and stores: a constant of the proof
/// format, which the prover and the verifier of one proof take alike and
/// nothing reads from a proof (`block_whir::BlockFormat::memory`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MemoryFormat {
    /// Every CPU load (store) is a LOAD (STORE) row and a MEMW message,
    /// received by MEMW_A or MEMW: the format before fused loads, and the
    /// per-table STARK's.
    #[default]
    Split,
    /// A CPU load or store MEMW_A would take is one MEM_LOAD or MEM_STORE row,
    /// which receives the CPU's dispatch and holds the bytes' tokens itself;
    /// LOAD, STORE and MEMW take the rest (module docs).
    Fused,
    /// Memory checked by aligned 8-byte word, one token a word
    /// ([`super::word_memory`]): PAGE_W mints a page's words, the CPU's loads
    /// and stores are its six word tables' ([`super::word_cpu`]), MEMW_W takes
    /// the chips' word messages, and LOAD, STORE, MEMW_A, MEMW, MEM_LOAD and
    /// MEM_STORE are not part of the block. The prover takes it under the
    /// in-row register format, for a run whose chip calls are COPY, keccak256
    /// and ECREC (their word tables COPY_W, KECCAK_W and ECREC_W); the
    /// verifier refuses a table of IS_WH, BLAKE3, ECSM or HINT under it.
    Words,
}

/// The columns a fused table's memory check reads.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CheckColumns {
    /// The address as `DWordWHH`: low half, mid half, high word.
    pub(crate) base: [usize; 3],
    /// The timestamp as `DWordWL`.
    pub(crate) ts: [usize; 2],
    /// The width flags: 2, 4 and 8 bytes (none set: 1 byte).
    pub(crate) flags: [usize; 3],
    /// The bytes the consumed tokens carry.
    pub(crate) old: [usize; 8],
    /// The bytes the produced tokens carry.
    pub(crate) new: [usize; 8],
    /// The step less one, `ts − old_ts − 1`, as two 16-bit limbs.
    pub(crate) step: [usize; 2],
    /// The row's multiplicity.
    pub(crate) mu: usize,
}

fn column(c: usize) -> BusValue {
    BusValue::Packed {
        start_column: c,
        packing: Packing::Direct,
    }
}

fn term(coefficient: i64, column: usize) -> LinearTerm {
    LinearTerm::Column {
        coefficient,
        column,
    }
}

/// The memory check of a fused row (module docs): the span's `IS_HALF`, the
/// two limbs' `IS_HALF`s, then the 16 byte tokens, each byte's consumed token
/// before its produced one. 19 interactions.
pub(crate) fn memory_check_interactions(c: &CheckColumns) -> Vec<BusInteraction> {
    let [f2, f4, f8] = c.flags;
    let mu = Multiplicity::Column(c.mu);
    let mut interactions = Vec::with_capacity(19);

    // The span: the access's last byte stays in the address's low half.
    interactions.push(BusInteraction::sender(
        BusId::IsHalfword,
        mu.clone(),
        vec![BusValue::linear(vec![
            term(1, c.base[0]),
            term(1, f2),
            term(3, f4),
            term(7, f8),
        ])],
    ));
    // The step's limbs: every active row sends both.
    for limb in c.step {
        interactions.push(BusInteraction::sender(
            BusId::IsHalfword,
            mu.clone(),
            vec![BusValue::linear(vec![term(1, limb)])],
        ));
    }

    // The old timestamp: its low word `TS_0 − 1 − STEP_0 − 2^16·STEP_1`, its
    // high word the row's own `TS_1`.
    let old_ts_lo = BusValue::linear(vec![
        term(1, c.ts[0]),
        term(-1, c.step[0]),
        term(-(1 << 16), c.step[1]),
        LinearTerm::Constant(-1),
    ]);
    let address_hi = column(c.base[2]);
    for k in 0..8usize {
        let multiplicity = match k {
            0 => mu.clone(),
            1 => Multiplicity::Sum3(f2, f4, f8),
            2 | 3 => Multiplicity::Sum(f4, f8),
            _ => Multiplicity::Column(f8),
        };
        // An aligned access's byte addresses never carry out of the low word.
        let mut address_lo = vec![term(1, c.base[0]), term(1 << 16, c.base[1])];
        if k > 0 {
            address_lo.push(LinearTerm::Constant(k as i64));
        }
        let address_lo = BusValue::linear(address_lo);
        interactions.push(BusInteraction::sender(
            BusId::Memory,
            multiplicity.clone(),
            vec![
                BusValue::constant(0),
                address_lo.clone(),
                address_hi.clone(),
                old_ts_lo.clone(),
                column(c.ts[1]),
                column(c.old[k]),
            ],
        ));
        interactions.push(BusInteraction::receiver(
            BusId::Memory,
            multiplicity,
            vec![
                BusValue::constant(0),
                address_lo,
                address_hi.clone(),
                column(c.ts[0]),
                column(c.ts[1]),
                column(c.new[k]),
            ],
        ));
    }
    interactions
}

/// Whether `width` is a width the CPU accesses memory at.
#[inline]
pub(crate) fn is_width(width: u8) -> bool {
    matches!(width, 1 | 2 | 4 | 8)
}

/// The width flags `(2, 4, 8)` of a `width`-byte access.
#[inline]
pub(crate) fn width_flags(width: u8) -> (bool, bool, bool) {
    (width == 2, width == 4, width == 8)
}

/// The step less one, `timestamp − old_timestamp − 1`, of an access a fused
/// row can take: aligned to its `width` at `address`, from an old timestamp
/// [`step_fits_limbs`] admits. Anything else is refused with the reason, never
/// laid out with wrapped limbs or a span past the low half.
pub(crate) fn fused_step(
    address: u64,
    width: u8,
    old_timestamp: u64,
    timestamp: u64,
) -> Result<u32, String> {
    if !is_width(width) {
        return Err(format!("a fused row takes 1, 2, 4 or 8 bytes, not {width}"));
    }
    if !address.is_multiple_of(u64::from(width)) {
        return Err(format!(
            "a fused row's access is aligned to its width: {width} bytes at {address:#x}"
        ));
    }
    if !step_fits_limbs(old_timestamp, timestamp) {
        return Err(format!(
            "a fused row needs a step in 1..2^32 on one high word, not {old_timestamp:#x} → \
             {timestamp:#x}"
        ));
    }
    Ok((timestamp - old_timestamp - 1) as u32)
}

/// The limbs `(STEP_0, STEP_1)` of a step less one.
#[inline]
pub(crate) fn step_limbs(step: u32) -> (u16, u16) {
    (step as u16, (step >> 16) as u16)
}

/// The three `IS_HALF` lookups of a fused row's memory check
/// ([`memory_check_interactions`]): the span `address[0] + width − 1` and the
/// step's two limbs.
#[inline]
pub(crate) fn memory_check_lookups(
    address: u64,
    width: u8,
    step: u32,
) -> impl Iterator<Item = BitwiseOperation> {
    let span = (address & 0xFFFF) as u32 + u32::from(width) - 1;
    debug_assert!(span <= 0xFFFF, "an aligned access stays in its low half");
    let (d0, d1) = step_limbs(step);
    [span as u16, d0, d1].into_iter().map(|half| {
        BitwiseOperation::halfword(BitwiseOperationType::IsHalf, half as u8, (half >> 8) as u8)
    })
}
