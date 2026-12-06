//! A block's memory pages: their configuration ([`PageConfig`]), the
//! private-input page math both the prover and the verifier derive from, the
//! OFFSET column and the commitment pipeline the word format's page tables
//! (`super::page_w`) share, and GLOBAL_MEMORY's byte-page preprocessed
//! columns. The byte PAGE table these were written for is retired.

use math::polynomial::Polynomial;
use stark::config::Commitment;
use stark::leaf_layout::LeafLayout;
use stark::proof::options::ProofOptions;
use stark::prover::evaluate_polynomial_on_lde_domain;

use super::types::{FE, GoldilocksField};

/// Default page size in bytes (256KB).
pub const DEFAULT_PAGE_SIZE: usize = 1 << 18;

/// Stack top address (where SP starts). Re-exported from executor.
pub use executor::vm::registers::STACK_TOP;

/// Configuration for one memory page.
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

/// LDE + Merkle-commit a set of preprocessed page columns: one pipeline for
/// every page table's preprocessed root, so the verifier's recomputation
/// matches the prover's tree.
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
    // the hash that path commits under: a root left on the alias would be built
    // under another hash than the proof's, and it would fail as a root nothing
    // reconstructs.
    crate::lfm::commit::commit_lde_columns_with(&lde_columns, layout)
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

// =========================================================================
// GLOBAL_MEMORY's preprocessed columns (the epoch fixtures': OFFSET and a byte
// INIT a row); they go with that table.
// =========================================================================

/// Number of preprocessed columns (OFFSET, INIT) of a byte page.
pub const NUM_PREPROCESSED_COLS: usize = 2;

/// Number of preprocessed columns of a **private-input** byte page: OFFSET
/// only. INIT holds the private input, so it stays a main-trace column the
/// verifier never recomputes; OFFSET is the row's address and is pinned.
pub const NUM_PREPROCESSED_COLS_PRIVATE: usize = 1;

/// A byte page's preprocessed root (OFFSET and INIT) under the row-pair leaf
/// layout.
pub fn compute_precomputed_commitment(config: &PageConfig, options: &ProofOptions) -> Commitment {
    compute_precomputed_commitment_with(config, options, LeafLayout::RowPair)
}

/// [`compute_precomputed_commitment`] under an explicit leaf layout.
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

/// A byte page's preprocessed columns, `DEFAULT_PAGE_SIZE` tall: OFFSET
/// (`0..page_size-1`) and INIT (the page's initial bytes, zeros where the ELF
/// has none).
pub fn preprocessed_columns(config: &PageConfig) -> Vec<Vec<FE>> {
    let mut init_col = crate::tables::types::zeroed_fe_vec(DEFAULT_PAGE_SIZE);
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

/// A zero-init byte page's preprocessed columns: OFFSET and an all-zero INIT.
fn zero_init_columns() -> Vec<Vec<FE>> {
    vec![
        offset_column(),
        crate::tables::types::zeroed_fe_vec(DEFAULT_PAGE_SIZE),
    ]
}

/// The zero-init byte page's preprocessed root (row pairs).
pub fn zero_init_preprocessed_commitment(options: &ProofOptions) -> Commitment {
    commit_preprocessed_columns(
        &zero_init_columns(),
        DEFAULT_PAGE_SIZE,
        options,
        LeafLayout::RowPair,
    )
}

/// [`zero_init_preprocessed_commitment`] under `layout`.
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

/// A zero-init byte page's root; a supplied row-pair root is used as is.
pub fn zero_init_lazy_commitment_from(
    root: Commitment,
    options: &ProofOptions,
) -> stark::lookup::LazyCommitment {
    let options = options.clone();
    stark::lookup::LazyCommitment::ready(root)
        .with_one_row(move || zero_init_preprocessed_commitment_for(&options, LeafLayout::Row))
}

/// A private byte page's OFFSET-only root, computed on first use.
pub fn private_page_lazy_commitment(options: &ProofOptions) -> stark::lookup::LazyCommitment {
    deferred_root(|| vec![offset_column()], options)
}

/// An ELF data byte page's commitment source: the row-pair root `supplied`
/// by the caller or computed on first use, and the one-row root computed on
/// first use.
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
