//! PAGE table for memory initialization and finalization.
//!
//! Each PAGE table instance covers one memory page. Multiple PAGE tables
//! are created for all pages used during execution (ELF + stack + heap).
//!
//! ## Token Model (per spec)
//!
//! - **PAGE-C3**: Receives initial token `(address, ts=0, init)` - balances MEMW's send on first access
//! - **PAGE-C4**: Sends final token `(address, timestamp, fini)` - balances MEMW's receive on last access
//!
//! For non-accessed addresses: PAGE-C3 receives and PAGE-C4 sends the same tuple
//! (ts=0, init=fini), which cancel out.
//!
//! ## Columns (per spec)
//!
//! | Column | Type | Description |
//! |--------|------|-------------|
//! | offset | RowIndex | 0, 1, ..., page_size-1 (preprocessed) |
//! | init | Byte | Initial value (from ELF or 0) |
//! | fini | Byte | Final value after execution |
//! | timestamp | DWordWL | Final timestamp (0 if never accessed) |
//!
//! Virtual: `address = page + offset` where `page` is constant per table instance.
//!
//! ## Bus Interactions
//!
//! | Tag | Bus | Signature | Multiplicity |
//! |-----|-----|-----------|--------------|
//! | PAGE-C1+C2 | ARE_BYTES | `[init, fini]` | 1 (sender) |
//! | PAGE-C3    | Memory  | `[0, address, 0, init]` | -1 (receiver) |
//! | PAGE-C4    | Memory  | `[0, address, timestamp, fini]` | 1 (sender) |

use std::collections::HashMap;

use math::polynomial::Polynomial;
use stark::config::Commitment;
use stark::leaf_layout::LeafLayout;
use stark::lookup::{BusInteraction, BusValue, LinearTerm, Multiplicity, Packing};
use stark::proof::options::ProofOptions;
use stark::prover::evaluate_polynomial_on_lde_domain;
use stark::trace::TraceTable;

use super::gpack::{TraceForm, WidthHint, generate_main};
use super::types::{BusId, FE, GoldilocksExtension, GoldilocksField, VmTable};

// =========================================================================
// Constants
// =========================================================================

/// Default page size in bytes (256KB).
pub const DEFAULT_PAGE_SIZE: usize = 1 << 18;

/// Stack top address (where SP starts). Re-exported from executor.
pub use executor::vm::registers::STACK_TOP;

// =========================================================================
// Column indices for PAGE table
// =========================================================================

/// Column definitions for the PAGE table.
///
/// Note: `address` is virtual, computed as `page_base + offset` where `page_base`
/// is a constant per table instance. It is NOT stored as a column.
pub mod cols {
    /// offset: Row index (0, 1, ..., page_size-1) - preprocessed
    pub const OFFSET: usize = 0;

    /// init: Initial byte value (from ELF or 0)
    pub const INIT: usize = 1;

    /// fini: Final byte value after execution
    pub const FINI: usize = 2;

    /// timestamp[0]: Final timestamp low word (0 if never accessed)
    pub const TIMESTAMP_LO: usize = 3;

    /// timestamp[1]: Final timestamp high word
    pub const TIMESTAMP_HI: usize = 4;

    /// Total number of columns
    pub const NUM_COLUMNS: usize = 5;
}

/// Number of preprocessed columns (OFFSET, INIT for ELF pages).
/// For zero-init pages, INIT is also preprocessed (constant 0).
pub const NUM_PREPROCESSED_COLS: usize = 2;

/// Number of preprocessed columns for a **private-input** page: OFFSET only.
///
/// INIT holds the private input, so it stays a main-trace column the verifier
/// never recomputes. OFFSET must still be preprocessed — it is the row's
/// address (`address_lo = page_base_lo + OFFSET`), and leaving it prover-chosen
/// lets a witness point a row at any address in the page's high-limb space and
/// forge that address's memory history. Preprocessing covers columns `0..n`, and
/// OFFSET is column 0, so `n = 1` isolates exactly the right one.
pub const NUM_PREPROCESSED_COLS_PRIVATE: usize = 1;

// =========================================================================
// Types
// =========================================================================

/// Final state for a single byte address.
#[derive(Debug, Clone, Copy, Default)]
pub struct FinalByteState {
    /// Final timestamp (0 if never accessed)
    pub timestamp: u64,
    /// Final byte value
    pub value: u8,
}

/// Map from byte address to final state.
pub type FinalStateMap = HashMap<u64, FinalByteState>;

/// Configuration for a single PAGE table instance.
#[derive(Debug, Clone)]
pub struct PageConfig {
    /// Base address of this page (must be page-aligned).
    pub page_base: u64,
    /// Initial byte values; `None` means an all-zero page.
    /// `Some(v)` is not padded, so `v.len()` may be smaller than the page
    /// (`DEFAULT_PAGE_SIZE`); any offset at or past `v.len()` is read as zero.
    pub init_values: Option<Vec<u8>>,
    /// Whether this page holds private input data.
    /// Private-input pages are NOT preprocessed — the verifier does not see
    /// the init values. Instead, all columns (including OFFSET and INIT)
    /// are committed as main trace and constrained via the memory bus.
    pub is_private_input: bool,
}

impl PageConfig {
    /// Create a zero-initialized page.
    pub fn zero_init(page_base: u64) -> Self {
        Self {
            page_base,
            init_values: None,
            is_private_input: false,
        }
    }

    /// Create a page with initial values from ELF data. `data` may be shorter
    /// than the page; the trace/commitment math treats trailing bytes as zero.
    pub fn with_data(page_base: u64, data: Vec<u8>) -> Self {
        assert!(data.len() <= DEFAULT_PAGE_SIZE, "Data exceeds page size");
        Self {
            page_base,
            init_values: Some(data),
            is_private_input: false,
        }
    }

    /// Create a page with initial values from private input data.
    ///
    /// These pages are built NON-preprocessed, so INIT is a committed main-trace column
    /// enforced by the GlobalMemory bus rather than recomputed from the ELF. Privacy comes
    /// from that (the raw input is neither bundled nor recomputed by the verifier), NOT from
    /// this constructor: the verifier rebuilds the config from the ELF alone and never consults
    /// the `data` argument for a private page (it passes an empty vec). Not a ZK/hiding claim —
    /// the committed column is still opened at STARK query positions.
    pub fn with_private_input(page_base: u64, data: Vec<u8>) -> Self {
        assert!(data.len() <= DEFAULT_PAGE_SIZE, "Data exceeds page size");
        Self {
            page_base,
            init_values: Some(data),
            is_private_input: true,
        }
    }
}

// =========================================================================
// Private-input page math (shared by the monolithic and continuation paths)
// =========================================================================

/// Number of pages the private input occupies, starting at
/// `PRIVATE_INPUT_START_INDEX`. The wire format is the 4-byte length prefix plus
/// the data ([`Memory::store_private_inputs`]), and `PRIVATE_INPUT_START_INDEX` is
/// page-aligned, so the span is `ceil((prefix + len) / page_size)` consecutive
/// pages (0 when there is no input).
///
/// SINGLE source of truth: the monolithic trace builder, the continuation prover,
/// and both verifiers' classification all derive from this count — a divergence
/// would make one path build a private page preprocessed (ELF-recomputed) while
/// the other commits it, which is a soundness bug, so do not reimplement it.
///
/// [`Memory::store_private_inputs`]: executor::vm::memory::Memory::store_private_inputs
pub(crate) fn private_input_page_count(private_inputs: &[u8]) -> usize {
    use executor::vm::memory::PRIVATE_INPUT_LENGTH_PREFIX_BYTES;
    if private_inputs.is_empty() {
        return 0;
    }
    (PRIVATE_INPUT_LENGTH_PREFIX_BYTES + private_inputs.len()).div_ceil(DEFAULT_PAGE_SIZE)
}

/// Whether `page_base` is one of the first `num_private_input_pages` pages starting
/// at `PRIVATE_INPUT_START_INDEX` — the page-aligned span private input actually
/// occupies (see [`private_input_page_count`]). Classifying by the count (not the
/// raw `[START, START+MAX_PRIVATE_INPUT_SIZE)` byte range) keeps prover and
/// verifier in lockstep regardless of whether the region end is page-aligned.
///
/// NOTE: a page classified private is built non-preprocessed, so its genesis is NOT
/// recomputed from the ELF. This is safe because the private-input area is reserved
/// and the reservation is enforced: `Elf::load` rejects any loadable segment
/// reaching at/above `PRIVATE_INPUT_START_INDEX`
/// (`ElfError::SegmentInPrivateInputRegion`) — covering every page this function
/// can classify private — so no ELF-declared data can live there and have its
/// genesis go unbound.
pub(crate) fn is_private_input_page(page_base: u64, num_private_input_pages: usize) -> bool {
    use executor::vm::memory::PRIVATE_INPUT_START_INDEX;
    let page_size = DEFAULT_PAGE_SIZE as u64;
    let end = PRIVATE_INPUT_START_INDEX + num_private_input_pages as u64 * page_size;
    (PRIVATE_INPUT_START_INDEX..end).contains(&page_base)
}

/// The page bases of the first `num_private_input_pages` private-input pages, in
/// ascending order — the enumeration counterpart of [`is_private_input_page`]
/// (`is_private_input_page(b, n)` holds exactly for the aligned bases this yields).
pub(crate) fn private_input_page_bases(
    num_private_input_pages: usize,
) -> impl Iterator<Item = u64> {
    use executor::vm::memory::PRIVATE_INPUT_START_INDEX;
    let page_size = DEFAULT_PAGE_SIZE as u64;
    (0..num_private_input_pages as u64).map(move |i| PRIVATE_INPUT_START_INDEX + i * page_size)
}

/// Upper bound on `num_private_input_pages` any honest proof can claim: the span of
/// a MAX-size input including its length prefix — no slack (an honest max-size
/// input occupies exactly this many pages). Both the monolithic and continuation
/// verifiers bound the deserialized, untrusted count with this before sizing AIRs.
pub(crate) fn max_private_input_pages() -> usize {
    use executor::vm::memory::{MAX_PRIVATE_INPUT_SIZE, PRIVATE_INPUT_LENGTH_PREFIX_BYTES};
    (MAX_PRIVATE_INPUT_SIZE as usize + PRIVATE_INPUT_LENGTH_PREFIX_BYTES)
        .div_ceil(DEFAULT_PAGE_SIZE)
}

// =========================================================================
// Trace generation
// =========================================================================

/// Generates a PAGE trace table for a single page.
///
/// ## Arguments
///
/// * `config` - Page configuration (base address, size, initial values)
/// * `final_state` - Map from byte address to final (timestamp, value) for accessed bytes
///
/// ## Returns
///
/// The trace table for this page.
pub fn generate_page_trace(
    config: &PageConfig,
    final_state: &FinalStateMap,
) -> TraceTable<GoldilocksField, GoldilocksExtension> {
    let page_size = DEFAULT_PAGE_SIZE;
    let page_base = config.page_base;

    // Page base must be page-aligned
    assert!(
        page_base.is_multiple_of(page_size as u64),
        "Page base must be page-aligned"
    );

    let num_rows = page_size; // One row per byte in the page
    let mut trace = TraceTable::new_main(
        crate::tables::types::zeroed_fe_vec(num_rows * cols::NUM_COLUMNS),
        cols::NUM_COLUMNS,
        1,
    );
    let table = &mut trace.main_table;

    for offset in 0..page_size {
        let byte_addr = page_base + (offset as u64);

        // Offset (preprocessed) - address is virtual: page_base + offset
        table.set_u64(offset, cols::OFFSET, offset as u64);

        // Initial value (init_values may be shorter than the page → trailing zeros)
        let init_value = config
            .init_values
            .as_ref()
            .and_then(|v| v.get(offset).copied())
            .unwrap_or(0);
        table.set_byte(offset, cols::INIT, init_value);

        // Final state: if accessed use final, otherwise use initial
        let (timestamp, fini_value) = if let Some(state) = final_state.get(&byte_addr) {
            (state.timestamp, state.value)
        } else {
            // Never accessed: timestamp=0, fini=init
            (0, init_value)
        };

        table.set_byte(offset, cols::FINI, fini_value);
        table.set_dword_wl(offset, cols::TIMESTAMP_LO, timestamp);
    }

    trace
}

/// The final `(value, timestamp)` a PAGE offset contributes, from its init byte
/// and the dense-store cell `(value, timestamp)`. An untouched/image offset
/// (`timestamp == 0`, where value already equals init) or a runtime write dropped
/// by `exclude_touched` collapses to `(init, 0)`; otherwise it keeps the written
/// `(value, timestamp)`.
///
/// Single source of truth for the PAGE table's FINI/TIMESTAMP columns
/// ([`generate_page_trace_from_dense`]) AND the ARE_BYTES bitwise multiplicities
/// (`collect_bitwise_from_page`), so the two cannot drift and the AreBytes bus
/// stays balanced.
pub fn page_final(init: u8, value: u8, timestamp: u64, exclude_touched: bool) -> (u8, u64) {
    // The `ts == 0 → (init, 0)` collapse only matches the sparse path when every
    // ts==0 cell holds its init byte: image bytes are seeded `(init, 0)` from the
    // same image `init_values` is read from, and runtime writes carry `ts >= 4`.
    // Pin it here so both call sites inherit the check; debug-only, free in release.
    debug_assert!(
        timestamp != 0 || value == init,
        "page_final: a ts==0 cell must equal its init byte (value={value}, init={init})"
    );
    if timestamp == 0 || (exclude_touched && timestamp > 0) {
        (init, 0)
    } else {
        (value, timestamp)
    }
}

/// Like [`generate_page_trace`] but reads each offset's final `(value, timestamp)`
/// straight from the dense per-page memory store ([`crate::paged_mem::PagedMem::page_data`])
/// — one indexed read per offset, no hashing. Equivalent to looking each byte up in a
/// `FinalStateMap` built from the same cells, but avoids the sparse map and its
/// `page_size` (mostly-miss) lookups per page — the dominant cost of PAGE generation.
///
/// `final_page` is `None` for a page with no runtime cells (every offset falls back to
/// init, ts 0). `exclude_touched` drops runtime-written cells (ts > 0) so PAGE
/// self-cancels them — the continuation-epoch case where the L2G table owns them.
///
/// `ts == 0` marks an offset that is either untouched or an initial-image byte; either
/// way its final value equals its init value, so we emit `(init, 0)` (matching the
/// `FinalStateMap`-miss branch of [`generate_page_trace`]).
pub fn generate_page_trace_from_dense(
    config: &PageConfig,
    final_page: Option<&[(u8, u64)]>,
    exclude_touched: bool,
) -> TraceTable<GoldilocksField, GoldilocksExtension> {
    let page_size = DEFAULT_PAGE_SIZE;
    assert!(
        config.page_base.is_multiple_of(page_size as u64),
        "Page base must be page-aligned"
    );
    if let Some(page) = final_page {
        debug_assert_eq!(page.len(), page_size, "dense page slice must span the page");
    }

    let num_rows = page_size;
    let mut trace = TraceTable::new_main(
        crate::tables::types::zeroed_fe_vec(num_rows * cols::NUM_COLUMNS),
        cols::NUM_COLUMNS,
        1,
    );
    fill_page(&mut trace.main_table, config, final_page, exclude_touched);
    trace
}

/// The PAGE kind's widths so far ([`generate_page_trace_from_dense_as`]).
static WIDTHS: WidthHint = WidthHint::new();

/// [`generate_page_trace_from_dense`] in `form`: under [`TraceForm::Narrow`]
/// the packed columns are written straight from the page ([`generate_main!`]),
/// with no 64-bit table between; the packed bytes are those of packing
/// [`generate_page_trace_from_dense`]'s table.
pub fn generate_page_trace_from_dense_as(
    config: &PageConfig,
    final_page: Option<&[(u8, u64)]>,
    exclude_touched: bool,
    form: TraceForm,
) -> TraceTable<GoldilocksField, GoldilocksExtension> {
    let page_size = DEFAULT_PAGE_SIZE;
    assert!(
        config.page_base.is_multiple_of(page_size as u64),
        "Page base must be page-aligned"
    );
    if let Some(page) = final_page {
        debug_assert_eq!(page.len(), page_size, "dense page slice must span the page");
    }
    generate_main!(form, &WIDTHS, page_size, cols::NUM_COLUMNS, |table| {
        fill_page(table, config, final_page, exclude_touched)
    })
}

/// A PAGE table's rows: each offset, its init byte, and its final byte and
/// timestamp.
fn fill_page(
    table: &mut impl VmTable,
    config: &PageConfig,
    final_page: Option<&[(u8, u64)]>,
    exclude_touched: bool,
) {
    for offset in 0..DEFAULT_PAGE_SIZE {
        table.set_u64(offset, cols::OFFSET, offset as u64);

        let init_value = config
            .init_values
            .as_ref()
            .and_then(|v| v.get(offset).copied())
            .unwrap_or(0);
        table.set_byte(offset, cols::INIT, init_value);

        let (value, timestamp) = final_page.map_or((0u8, 0u64), |p| p[offset]);
        let (fini_value, fini_ts) = page_final(init_value, value, timestamp, exclude_touched);
        table.set_byte(offset, cols::FINI, fini_value);
        table.set_dword_wl(offset, cols::TIMESTAMP_LO, fini_ts);
    }
}

// =========================================================================
// Preprocessed commitment
// =========================================================================

/// Computes the Merkle root commitment over the LDE of PAGE precomputed columns.
///
/// The commitment covers OFFSET (0..page_size-1) and INIT (from config).
/// Each page may have different INIT data, producing a different commitment.
///
/// For zero-init pages, prefer [`zero_init_preprocessed_commitment`], which
/// returns a compile-time constant for the standard proof options instead
/// of rebuilding the FFT + Merkle tree.
pub fn compute_precomputed_commitment(config: &PageConfig, options: &ProofOptions) -> Commitment {
    compute_precomputed_commitment_with(config, options, LeafLayout::RowPair)
}

/// [`compute_precomputed_commitment`] under an explicit trace-tree leaf layout
/// (S2). ELF data pages have no static root, so a one-row data page computes
/// this at run time.
pub fn compute_precomputed_commitment_with(
    config: &PageConfig,
    options: &ProofOptions,
    layout: LeafLayout,
) -> Commitment {
    commit_preprocessed_columns(
        &preprocessed_columns(config),
        DEFAULT_PAGE_SIZE,
        options,
        layout,
    )
}

/// The precomputed columns themselves, `DEFAULT_PAGE_SIZE` tall.
///
/// The multilinear path checks a proof's claimed openings against these instead
/// of comparing a commitment, so it needs the values and not just their root.
///
/// OFFSET (col 0): deterministic row index 0..page_size-1, the same for every
///   page of a given size regardless of the program being proven.
///
/// INIT (col 1): the initial byte value at each offset. For zero-init pages
///   (stack, heap, BSS) this is all zeros. For ELF data pages it holds the
///   bytes loaded from the binary. Either way the column is fully determined
///   before execution, so the verifier can check it rather than trust it.
pub fn preprocessed_columns(config: &PageConfig) -> Vec<Vec<FE>> {
    let page_size = DEFAULT_PAGE_SIZE;
    let mut init_col = crate::tables::types::zeroed_fe_vec(page_size);

    for (i, slot) in init_col.iter_mut().enumerate() {
        let init_byte = config
            .init_values
            .as_ref()
            .and_then(|v| v.get(i).copied())
            .unwrap_or(0);
        *slot = FE::from(init_byte as u64);
    }

    vec![offset_column(), init_col]
}

/// OFFSET alone: the dense `0..page_size-1` enumeration, byte-identical for
/// every page regardless of program or input.
///
/// A **private-input** page's INIT holds the private input and stays a main
/// column nobody recomputes, but its OFFSET is still preprocessed and still has
/// to be pinned — nothing else constrains it, and a row pointed at another
/// address forges a second memory history for it.
pub fn offset_column() -> Vec<FE> {
    (0..DEFAULT_PAGE_SIZE as u64).map(FE::from).collect()
}

/// LDE + Merkle-commit a set of preprocessed PAGE columns. Shared by
/// [`compute_precomputed_commitment`] (OFFSET+INIT) and
/// [`compute_offset_only_commitment`] (OFFSET alone) so both go through an
/// identical pipeline — the two commitments must be built the same way or the
/// verifier's recomputation would not match the prover's tree.
pub(crate) fn commit_preprocessed_columns(
    columns: &[Vec<FE>],
    num_rows: usize,
    options: &ProofOptions,
    layout: LeafLayout,
) -> Commitment {
    let polys: Vec<Polynomial<FE>> = columns
        .iter()
        .map(|col| {
            Polynomial::interpolate_fft::<GoldilocksField>(col)
                .expect("FFT interpolation failed for page column")
        })
        .collect();

    let blowup_factor = options.blowup_factor as usize;
    let coset_offset = FE::from(options.coset_offset);
    let lde_columns: Vec<Vec<FE>> = polys
        .iter()
        .map(|poly| {
            evaluate_polynomial_on_lde_domain(poly, blowup_factor, num_rows, &coset_offset)
                .expect("LDE evaluation failed for page polynomial")
        })
        .collect();

    // ★ Through the LFM commit helper, which commits under the BLOCK PATH's pin
    // rather than `stark`'s default aliases. This root is a PREPROCESSED
    // commitment the block path's verifier absorbs, so it has to be built with
    // the hash that path commits under — on a branch that pins an algebraic
    // hash, a root left on the alias would be the one BLAKE3 artifact in an RPO
    // proof, and it would fail as a root nothing reconstructs.
    crate::lfm::commit::commit_lde_columns_with(&lde_columns, layout)
}

/// Commitment over the OFFSET column **alone** — the preprocessed anchor for
/// private-input pages.
///
/// A private page's INIT holds the private input, which the verifier must not
/// be able to recompute, so it cannot be preprocessed. OFFSET carries no such
/// constraint: it is the dense enumeration `0..page_size-1`, byte-identical for
/// every page of a given size regardless of program *or* input. Committing it
/// on its own binds the one column that must not be prover-chosen while
/// publishing nothing about the input.
///
/// This is what stops a malicious prover repointing a private page's rows: the
/// Memory-bus address is `page_base_lo + OFFSET`, so a free OFFSET names an
/// arbitrary address and forges that address's memory history.
pub fn compute_offset_only_commitment(options: &ProofOptions) -> Commitment {
    compute_offset_only_commitment_with(options, LeafLayout::RowPair)
}

/// [`compute_offset_only_commitment`] under an explicit leaf layout (S2).
pub fn compute_offset_only_commitment_with(
    options: &ProofOptions,
    layout: LeafLayout,
) -> Commitment {
    let num_rows = DEFAULT_PAGE_SIZE;
    let mut offset_col = crate::tables::types::zeroed_fe_vec(num_rows);
    for (i, cell) in offset_col.iter_mut().enumerate() {
        *cell = FE::from(i as u64);
    }
    commit_preprocessed_columns(&[offset_col], num_rows, options, layout)
}

/// A zero-init page's preprocessed columns: OFFSET and an all-zero INIT.
fn zero_init_columns() -> Vec<Vec<FE>> {
    vec![
        offset_column(),
        crate::tables::types::zeroed_fe_vec(DEFAULT_PAGE_SIZE),
    ]
}

/// A preprocessed root computed on first use, in both leaf layouts, from the
/// columns `columns` returns (each as tall as the table). The WHIR path checks
/// these columns by value and never forces it; the univariate prover
/// recomputes the root from its trace and refuses a mismatch.
pub(crate) fn deferred_root(
    columns: impl Fn() -> Vec<Vec<FE>> + Send + Sync + 'static,
    options: &ProofOptions,
) -> stark::lookup::LazyCommitment {
    let columns = std::sync::Arc::new(columns);
    let commit = move |columns: &dyn Fn() -> Vec<Vec<FE>>, options: &ProofOptions, layout| {
        let columns = columns();
        let rows = columns.first().map_or(0, Vec::len);
        commit_preprocessed_columns(&columns, rows, options, layout)
    };
    let (pair, pair_options) = (columns.clone(), options.clone());
    let (row, row_options) = (columns, options.clone());
    stark::lookup::LazyCommitment::deferred(move || {
        commit(&*pair, &pair_options, LeafLayout::RowPair)
    })
    .with_one_row(move || Some(commit(&*row, &row_options, LeafLayout::Row)))
}

/// The zero-init page's preprocessed root (row pairs).
pub fn zero_init_preprocessed_commitment(options: &ProofOptions) -> Commitment {
    commit_preprocessed_columns(
        &zero_init_columns(),
        DEFAULT_PAGE_SIZE,
        options,
        LeafLayout::RowPair,
    )
}

/// The private page's OFFSET-only preprocessed root (row pairs).
pub fn private_page_preprocessed_commitment(options: &ProofOptions) -> Commitment {
    compute_offset_only_commitment(options)
}

pub fn zero_init_preprocessed_commitment_for(
    options: &ProofOptions,
    layout: LeafLayout,
) -> Option<Commitment> {
    Some(commit_preprocessed_columns(
        &zero_init_columns(),
        DEFAULT_PAGE_SIZE,
        options,
        layout,
    ))
}

pub fn private_page_preprocessed_commitment_for(
    options: &ProofOptions,
    layout: LeafLayout,
) -> Option<Commitment> {
    Some(compute_offset_only_commitment_with(options, layout))
}

/// A zero-init page's root, computed on first use. Every zero-init page shares
/// it: clones share the computed value.
pub fn zero_init_lazy_commitment(options: &ProofOptions) -> stark::lookup::LazyCommitment {
    deferred_root(zero_init_columns, options)
}

/// [`zero_init_lazy_commitment`]; a supplied row-pair root is used as is.
pub fn zero_init_lazy_commitment_from(
    root: Commitment,
    options: &ProofOptions,
) -> stark::lookup::LazyCommitment {
    let options = options.clone();
    stark::lookup::LazyCommitment::ready(root)
        .with_one_row(move || zero_init_preprocessed_commitment_for(&options, LeafLayout::Row))
}

/// A private page's OFFSET-only root, computed on first use.
pub fn private_page_lazy_commitment(options: &ProofOptions) -> stark::lookup::LazyCommitment {
    deferred_root(|| vec![offset_column()], options)
}

/// An ELF data page's commitment source: the row-pair root `supplied` by the
/// caller or computed on first use, and the one-row root computed on first use
/// (program-dependent, so there is no static twin; a supplied root is a
/// row-pair root and never stands in for the other layout).
pub fn data_page_lazy_commitment(
    config: &PageConfig,
    options: &ProofOptions,
    supplied: Option<Commitment>,
) -> stark::lookup::LazyCommitment {
    let base = match supplied {
        Some(c) => stark::lookup::LazyCommitment::ready(c),
        None => {
            let (config, options) = (config.clone(), options.clone());
            stark::lookup::LazyCommitment::deferred(move || {
                compute_precomputed_commitment(&config, &options)
            })
        }
    };
    let (config, options) = (config.clone(), options.clone());
    base.with_one_row(move || {
        Some(compute_precomputed_commitment_with(
            &config,
            &options,
            LeafLayout::Row,
        ))
    })
}

// =========================================================================
// Bus interactions
// =========================================================================

/// Creates all bus interactions for a PAGE table.
///
/// The `page_base` is the constant base address for this page instance.
/// The virtual address is computed as `page_base + offset` using linear combination.
///
/// ## Bus Interactions
///
/// - PAGE-C1+C2: ARE_BYTES[init, fini] - sender, multiplicity 1 (batched range check)
/// - PAGE-C3: memory[0, address, 0, init] - receiver, multiplicity -1
/// - PAGE-C4: memory[0, address, timestamp, fini] - sender, multiplicity 1
///
/// ## Arguments
///
/// * `page_base` - The base address for this page (constant per table instance)
pub fn bus_interactions(page_base: u64) -> Vec<BusInteraction> {
    // Split page_base into lo/hi 32-bit parts
    let page_base_lo = page_base & 0xFFFF_FFFF;
    let page_base_hi = page_base >> 32;

    // Address computation: address_lo = page_base_lo + offset (linear combination)
    // address_hi = page_base_hi (constant, since offset < page_size < 2^32)
    let address_lo = BusValue::linear(vec![
        LinearTerm::Constant(page_base_lo as i64),
        LinearTerm::Column {
            coefficient: 1,
            column: cols::OFFSET,
        },
    ]);
    let address_hi = BusValue::constant(page_base_hi);

    vec![
        // PAGE-C1+C2: ARE_BYTES[init, fini] - range check both byte values in one interaction
        BusInteraction::sender(
            BusId::AreBytes,
            Multiplicity::One,
            vec![
                BusValue::Packed {
                    start_column: cols::INIT,
                    packing: Packing::Direct,
                },
                BusValue::Packed {
                    start_column: cols::FINI,
                    packing: Packing::Direct,
                },
            ],
        ),
        // PAGE-C3: memory[0, address, 0, init] - receive initial memory token
        BusInteraction::receiver(
            BusId::Memory,
            Multiplicity::One,
            vec![
                // is_register = 0
                BusValue::constant(0),
                // address_lo = page_base_lo + offset
                address_lo.clone(),
                // address_hi = page_base_hi
                address_hi.clone(),
                // timestamp_lo = 0 (initial)
                BusValue::constant(0),
                // timestamp_hi = 0
                BusValue::constant(0),
                // value = init
                BusValue::Packed {
                    start_column: cols::INIT,
                    packing: Packing::Direct,
                },
            ],
        ),
        // PAGE-C4: memory[0, address, timestamp, fini] - send final token
        BusInteraction::sender(
            BusId::Memory,
            Multiplicity::One,
            vec![
                // is_register = 0
                BusValue::constant(0),
                // address_lo = page_base_lo + offset
                address_lo,
                // address_hi = page_base_hi
                address_hi,
                // timestamp_lo (final)
                BusValue::Packed {
                    start_column: cols::TIMESTAMP_LO,
                    packing: Packing::Direct,
                },
                // timestamp_hi (final)
                BusValue::Packed {
                    start_column: cols::TIMESTAMP_HI,
                    packing: Packing::Direct,
                },
                // value = fini
                BusValue::Packed {
                    start_column: cols::FINI,
                    packing: Packing::Direct,
                },
            ],
        ),
    ]
}

// =========================================================================
// Helper functions for page management
// =========================================================================

/// Compute the page base address for a given byte address.
pub fn page_base_for_address(addr: u64) -> u64 {
    addr & !(DEFAULT_PAGE_SIZE as u64 - 1)
}

/// Compute the offset within a page for a given byte address.
pub fn offset_in_page(addr: u64) -> usize {
    (addr & (DEFAULT_PAGE_SIZE as u64 - 1)) as usize
}
