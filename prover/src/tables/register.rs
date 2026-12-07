//! REGISTER: register initialization and finalization, one row a register (x0–x31, x254, x255).
//!
//! The initial and final values are preprocessed, so the verifier knows both register files. A
//! monolithic proof (and the final continuation epoch) pins FINI to the halted state
//! ([`halted_fini`]); a non-final epoch's FINI is the next epoch's INIT. The table is
//! [`inrow`]'s; this module also holds the word-address list and the final-state helpers the
//! trace builder reads.

use std::collections::HashMap;

use math::polynomial::Polynomial;
use stark::config::Commitment;
use stark::leaf_layout::LeafLayout;
use stark::lookup::{BusInteraction, BusValue, Multiplicity, Packing};
use stark::proof::options::ProofOptions;
use stark::prover::evaluate_polynomial_on_lde_domain;
use stark::trace::TraceTable;

use super::page::STACK_TOP;
use super::types::{BusId, FE, GoldilocksExtension, GoldilocksField, VmTable};

// =========================================================================
// Constants
// =========================================================================

/// Number of logical registers represented in the table:
/// x0-x31 (32 GPRs), x254 (synthetic commit index), x255 (PC register).
pub const NUM_REGISTERS: usize = 34;

/// Every register access is 64-bit = 2 Words of 32 bits each, x254 included: the
/// COPY chip reads it through the same `REG` template as x10, so the two share one
/// interaction and therefore one access width.
pub const WORDS_PER_REGISTER: usize = 2;

/// Total number of register Word addresses.
/// x0-x31 use addresses 0..63, x254 uses 508..509, x255 uses addresses 510..511.
pub const NUM_REGISTER_ADDRESSES: usize = NUM_REGISTERS * WORDS_PER_REGISTER;

// =========================================================================
// Types
// =========================================================================

/// Final state for a single register Word address.
#[derive(Debug, Clone, Copy, Default)]
pub struct FinalRegisterWordState {
    /// Final timestamp (1 if never accessed, matching REG-C1 init)
    pub timestamp: u64,
    /// Final Word value (32-bit)
    pub value: u32,
}

/// Map from register Word address to final state.
pub type FinalRegisterStateMap = HashMap<u64, FinalRegisterWordState>;

// =========================================================================
// Trace generation
// =========================================================================

/// Returns the Word addresses for all register table rows.
///
/// x0-x31 use addresses 0..63, x254 uses 508..509, x255 uses 510..511.
pub(crate) fn register_word_address_list() -> [u64; NUM_REGISTER_ADDRESSES] {
    let mut addrs = [0u64; NUM_REGISTER_ADDRESSES];
    // x0-x31: addresses 0..63
    for (i, addr) in addrs.iter_mut().enumerate().take(64) {
        *addr = i as u64;
    }
    // x254: synthetic commit index, addresses 508, 509
    addrs[64] = 508;
    addrs[65] = 509;
    // x255: addresses 510, 511
    addrs[66] = 510;
    addrs[67] = 511;
    addrs
}

// Positions of the non-general-purpose registers within a register-init vector
// (indexed in `register_word_address_list` order). x0-x31 occupy positions 0..63
// (position `i` is word address `i`), so register `r`'s two words are at `2r`, `2r+1`.
/// Position of x254 (synthetic commit index) low word (word address 508).
pub(crate) const X254_INDEX: usize = 64;
/// Position of x255 (PC) low word (word address 510).
pub(crate) const PC_LO_INDEX: usize = 66;
/// Position of x255 (PC) high word (word address 511).
pub(crate) const PC_HI_INDEX: usize = 67;

/// Compute the initial value for a register Word address.
///
/// This is the **program-start** register image, so it only applies to the first
/// continuation epoch (or a whole-program run). Later epochs start mid-execution
/// and supply their own boundary register snapshot instead.
///
/// - SP (x2) words at offset 4,5 hold STACK_TOP
/// - x254 at offsets 508,509 is the synthetic commit index, initialized to 0
/// - PC (x255) words at offset 510,511 hold entry_point
/// - All others are 0
fn init_value_for_address(word_addr: u64, entry_point: u64) -> u32 {
    match word_addr {
        4 => (STACK_TOP & 0xFFFF_FFFF) as u32,
        5 => (STACK_TOP >> 32) as u32,
        510 => (entry_point & 0xFFFF_FFFF) as u32,
        511 => (entry_point >> 32) as u32,
        _ => 0,
    }
}

/// Build the register init vector (one initial value per row, in
/// `register_word_address_list` order) for a program starting at `entry_point`
/// (the program-start register image). A continuation epoch would instead supply
/// its boundary register snapshot.
pub(crate) fn register_init_from_entry_point(entry_point: u64) -> Vec<u32> {
    register_word_address_list()
        .iter()
        .map(|&addr| init_value_for_address(addr, entry_point))
        .collect()
}

/// The final register file of every run that halts, as the verifier knows it
/// ([`register_word_address_list`] order): HALT zeroizes x1-x31 (x10 is read as 0), x0 is never
/// written, x254 counts the committed bytes, and the PC ends on the padding value
/// `pc = 1`.
///
/// Pinning FINI is what stops the PC chain from ending anywhere but `pc = 1`.
/// HALT's `pc` column is free, so with a free FINI a prover could cancel HALT's
/// consume/emit and keep executing past the exit ecall, ending the chain on the
/// last post-exit `next_pc` (see `tests/halt_pc_forgery_poc.rs`).
///
/// The final PC timestamp is pinned too (REG-C2 consumes x255 at the
/// verifier-known `final_pc_ts`, spec `halt.typ`), but the value alone already
/// suffices: no real row writes `next_pc = 1` (instruction addresses are even
/// and BRANCH clears the LSB), so a token with value 1 can only come from
/// HALT's emit or a padding row after it.
pub fn halted_fini(committed_bytes: u32) -> Vec<u32> {
    let mut fini = vec![0u32; NUM_REGISTER_ADDRESSES];
    fini[X254_INDEX] = committed_bytes;
    fini[PC_LO_INDEX] = super::cpu::CPU_PADDING_PC as u32;
    fini
}

/// The final register file (`R_{i+1}`, in [`register_word_address_list`] order) from the
/// collected final state: accessed registers take their final value, never-accessed ones keep
/// their init.
pub fn fini_from_final_state(final_state: &FinalRegisterStateMap, init: &[u32]) -> Vec<u32> {
    register_word_address_list()
        .iter()
        .take(NUM_REGISTER_ADDRESSES)
        .enumerate()
        .map(|(row, word_addr)| {
            final_state
                .get(word_addr)
                .map(|state| state.value)
                .unwrap_or_else(|| init.get(row).copied().unwrap_or(0))
        })
        .collect()
}

// =========================================================================
// Preprocessed commitment
// =========================================================================

/// LDE + bit-reverse + Merkle-commit the given preprocessed columns (in column
/// order).
fn commit_register_columns(
    options: &ProofOptions,
    columns: Vec<Vec<FE>>,
    layout: LeafLayout,
) -> Commitment {
    // Every column has the table's rows (a power of two).
    let num_rows = columns.first().map_or(0, Vec::len);
    let polys: Vec<Polynomial<FE>> = columns
        .iter()
        .map(|col| {
            Polynomial::interpolate_fft::<GoldilocksField>(col)
                .expect("FFT interpolation failed for register column")
        })
        .collect();

    let blowup_factor = options.blowup_factor as usize;
    let coset_offset = FE::from(options.coset_offset);
    let lde_columns: Vec<Vec<FE>> = polys
        .iter()
        .map(|poly| {
            evaluate_polynomial_on_lde_domain(poly, blowup_factor, num_rows, &coset_offset)
                .expect("LDE evaluation failed for register polynomial")
        })
        .collect();

    // ★ Through the LFM commit helper, which commits under the BLOCK PATH's pin
    // rather than `stark`'s default aliases. This root is a PREPROCESSED
    // commitment the prover recomputes and compares against, so building it with
    // a different hash than the path commits under fails at prove time with
    // `PrecomputedCommitmentMismatch` — which is exactly how it was found.
    crate::lfm::commit::commit_lde_columns_with(&lde_columns, layout)
}

// =========================================================================
// Helper functions
// =========================================================================

/// Compute the base address for a register index.
pub fn register_base_address(reg_idx: u8) -> u64 {
    match reg_idx {
        254 => 508,
        255 => 510,
        _ => 2 * reg_idx as u64,
    }
}

// =========================================================================
// REGISTER, a register a row
// =========================================================================

/// REGISTER: one row a register (x0–x31, x254,
/// x255), its 64-bit initial and final values preprocessed, its final
/// timestamp committed. Interactions: REG receive `(OFFSET, 1, INIT)`; REG
/// send `(OFFSET, final_pc_ts, FINI)` on `IS_PC`; REG send `(OFFSET, TS, FINI)`
/// on `1 − IS_PC`. Padding rows (all zero, `TS = 1`) receive and send the same
/// token `(0, 1, 0, 0)` and cancel.
pub mod inrow {
    use super::*;

    pub mod cols {
        /// The register index (0–31, 254, 255), preprocessed.
        pub const OFFSET: usize = 0;
        pub const INIT_0: usize = 1;
        pub const INIT_1: usize = 2;
        pub const FINI_0: usize = 3;
        pub const FINI_1: usize = 4;
        pub const IS_PC: usize = 5;
        /// The register's final timestamp (1 if never accessed).
        pub const TS: usize = 6;
        pub const NUM_COLUMNS: usize = 7;
    }

    /// OFFSET, INIT_0/1, FINI_0/1, IS_PC.
    pub const NUM_PREPROCESSED_COLS: usize = 6;

    /// The table's rows, padded: 34 registers to 64.
    pub const NUM_ROWS: usize = NUM_REGISTERS.next_power_of_two();

    /// The register index of row `row` (`row < NUM_REGISTERS`).
    pub fn register_of_row(row: usize) -> u64 {
        match row {
            32 => 254,
            33 => 255,
            r => r as u64,
        }
    }

    /// The preprocessed columns from the word-ordered files `init` and `fini`
    /// ([`register_word_address_list`] order): a register's two words side by
    /// side in its row.
    ///
    /// The columns, not only their root: the multilinear verifier checks the
    /// claimed openings of the preprocessed columns against the values the
    /// program implies (`stark::multilinear_table::check_preprocessed`), read
    /// through [`stark::traits::AIR::precomputed_columns`], so this is what makes
    /// INIT and FINI binding there. The roots enter the transcript before any
    /// challenge, so the epoch statement need not absorb `init` or `fini`.
    pub fn preprocessed_columns(init: &[u32], fini: &[u32]) -> Vec<Vec<FE>> {
        let word = |v: &[u32], i: usize| FE::from(u64::from(v.get(i).copied().unwrap_or(0)));
        // A column of the registers' rows (`of(row)`), zero on the padding.
        let column = |of: &dyn Fn(usize) -> FE| -> Vec<FE> {
            let mut column = crate::tables::types::zeroed_fe_vec(NUM_ROWS);
            for (row, cell) in column.iter_mut().enumerate().take(NUM_REGISTERS) {
                *cell = of(row);
            }
            column
        };
        // In `cols` order: OFFSET, INIT_0, INIT_1, FINI_0, FINI_1, IS_PC.
        vec![
            column(&|row| FE::from(register_of_row(row))),
            column(&|row| word(init, 2 * row)),
            column(&|row| word(init, 2 * row + 1)),
            column(&|row| word(fini, 2 * row)),
            column(&|row| word(fini, 2 * row + 1)),
            column(&|row| FE::from(u64::from(row == 33))),
        ]
    }

    /// The trace: the preprocessed columns, and each register's final
    /// timestamp from `final_ts` (by register index; 1 when it was never
    /// accessed). Padding rows take `TS = 1`.
    pub fn generate_trace(
        init: &[u32],
        fini: &[u32],
        final_ts: &dyn Fn(u64) -> Option<u64>,
    ) -> TraceTable<GoldilocksField, GoldilocksExtension> {
        let pre = preprocessed_columns(init, fini);
        let mut trace = TraceTable::new_main(
            crate::tables::types::zeroed_fe_vec(NUM_ROWS * cols::NUM_COLUMNS),
            cols::NUM_COLUMNS,
            1,
        );
        let table = &mut trace.main_table;
        for row in 0..NUM_ROWS {
            for (c, column) in pre.iter().enumerate() {
                table.set_fe(row, c, column[row]);
            }
            let ts = if row < NUM_REGISTERS {
                final_ts(register_of_row(row)).unwrap_or(1)
            } else {
                1
            };
            table.set_u64(row, cols::TS, ts);
        }
        trace
    }

    /// The preprocessed columns' commitment for both leaf layouts, computed on
    /// first use (the univariate verifier's root; the block reads the columns).
    pub fn lazy_commitment(
        options: &ProofOptions,
        init: &[u32],
        fini: &[u32],
    ) -> stark::lookup::LazyCommitment {
        let (o, one_row) = (options.clone(), options.clone());
        let (i0, f0) = (init.to_vec(), fini.to_vec());
        let (i1, f1) = (init.to_vec(), fini.to_vec());
        stark::lookup::LazyCommitment::deferred(move || {
            commit_register_columns(&o, preprocessed_columns(&i0, &f0), LeafLayout::RowPair)
        })
        .with_one_row(move || {
            Some(commit_register_columns(
                &one_row,
                preprocessed_columns(&i1, &f1),
                LeafLayout::Row,
            ))
        })
    }

    fn column(c: usize) -> BusValue {
        BusValue::Packed {
            start_column: c,
            packing: Packing::Direct,
        }
    }

    /// The interactions (module docs); `final_pc_ts` is where the last CPU row
    /// produces its `next_pc` token ([`crate::tables::cpu::final_pc_timestamp`]).
    pub fn bus_interactions(final_pc_ts: u64) -> Vec<BusInteraction> {
        vec![
            BusInteraction::receiver(
                BusId::Reg,
                Multiplicity::One,
                vec![
                    column(cols::OFFSET),
                    BusValue::constant(1),
                    column(cols::INIT_0),
                    column(cols::INIT_1),
                ],
            ),
            BusInteraction::sender(
                BusId::Reg,
                Multiplicity::Column(cols::IS_PC),
                vec![
                    column(cols::OFFSET),
                    BusValue::constant(final_pc_ts),
                    column(cols::FINI_0),
                    column(cols::FINI_1),
                ],
            ),
            BusInteraction::sender(
                BusId::Reg,
                Multiplicity::Negated(cols::IS_PC),
                vec![
                    column(cols::OFFSET),
                    column(cols::TS),
                    column(cols::FINI_0),
                    column(cols::FINI_1),
                ],
            ),
        ]
    }
}
