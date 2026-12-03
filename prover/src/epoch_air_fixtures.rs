//! AIR fixtures for constraint, transcript and commitment tests.

use std::sync::Arc;

use stark::config::Commitment;
use stark::constraints::builder::{ConstraintBuilder, ConstraintSet, EmptyConstraints};
use stark::lookup::{
    AirWithBuses, AuxiliaryTraceBuildData, LazyCommitment, NullBoundaryConstraintBuilder,
};
use stark::proof::options::ProofOptions;

use crate::tables::types::{GoldilocksExtension as E, GoldilocksField as F};
use crate::tables::{
    global_memory, local_to_global,
    page::{self, PageConfig},
};

/// The L2G epoch-local table's single transition constraint: `MU ∈ {0,1}`
/// (`MU·(1−MU) = 0`) at constraint index 0.
#[derive(Clone, Copy)]
pub(crate) struct L2gMemoryConstraints;

impl ConstraintSet<F, E> for L2gMemoryConstraints {
    fn eval<B: ConstraintBuilder<F, E>>(&self, b: &mut B) {
        crate::constraints::templates::emit_is_bit(b, 0, local_to_global::cols::MU, None);
    }
}

/// Local-to-global AIR on the cross-epoch GlobalMemory bus (used in the global proof).
///
/// `epoch_label` is this epoch's 1-based label; it is the `fini_epoch` constant
/// the fini token carries (not a trace column, since it's the same for every row).
///
/// Uses the `EmptyConstraints` set deliberately: the MU boolean (`MU·(1-MU)=0`), the
/// column range checks, and the `init_epoch < fini_epoch` ordering are NOT
/// re-asserted here. They are enforced once in the epoch proof's `l2g_memory_air`,
/// and `verify_l2g_commitment_binding_view` ties this global L2G sub-table to the *same*
/// committed trace (equal Merkle roots). So under collision resistance the trace the
/// global bus runs over already satisfies all those constraints — do not add them
/// here (it would be redundant, not a missing check).
pub(crate) fn l2g_global_air(
    opts: &ProofOptions,
    epoch_label: u64,
) -> AirWithBuses<F, E, NullBoundaryConstraintBuilder, (), EmptyConstraints> {
    AirWithBuses::new(
        local_to_global::cols::NUM_COLUMNS,
        AuxiliaryTraceBuildData {
            interactions: local_to_global::bus_interactions(epoch_label),
        },
        opts,
        1,
        EmptyConstraints,
    )
}

/// Local-to-global AIR on the epoch-local Memory bus (used inside an epoch proof).
///
/// Carries the column range checks and the `init_epoch < fini_epoch` ordering
/// check too: this proof has the BITWISE provider, and the global proof commits
/// the identical trace (the commitment binding compares roots), so checking here
/// covers both. `epoch_label` is the `fini_epoch` constant used by both.
pub(crate) fn l2g_memory_air(
    opts: &ProofOptions,
    epoch_label: u64,
) -> AirWithBuses<F, E, NullBoundaryConstraintBuilder, (), L2gMemoryConstraints> {
    let interactions = [
        local_to_global::memory_bus_interactions(),
        local_to_global::range_check_interactions(epoch_label),
    ]
    .concat();
    AirWithBuses::new(
        local_to_global::cols::NUM_COLUMNS,
        AuxiliaryTraceBuildData { interactions },
        opts,
        1,
        L2gMemoryConstraints,
    )
}

/// GLOBAL_MEMORY AIR for one touched page (the cross-epoch analog of PAGE).
///
/// It sends each cell's genesis init and receives its finalization on the
/// GlobalMemory bus. For ELF/runtime pages the genesis `init` column is
/// preprocessed, so the verifier recomputes its commitment from the ELF — exactly
/// PAGE's binding mechanism: ELF-data pages via `page::compute_precomputed_commitment`,
/// zero-init pages (stack/heap) via the static zero-page commitment. The prover
/// cannot choose those genesis values.
///
/// Private-input pages preprocess OFFSET **only** (mirrors the monolithic PAGE in
/// `VmAirs::new`): INIT is a committed main-trace column the verifier never recomputes
/// from the ELF, so the raw private input is neither bundled nor reconstructed by the
/// verifier. (Not a ZK/hiding claim — the committed column is still opened at STARK
/// query positions.) OFFSET, by contrast, is preprocessed like everywhere else: it is
/// program- and input-independent, and it is the row's address, so the GlobalMemory bus
/// alone cannot police it. Leaving it free was a soundness hole — the genesis token
/// could name any address in the page's high-limb space.
/// `preprocessed`, when `Some`, is used directly instead of recomputing the
/// genesis commitment from `config.init_values` — the recursion guest's
/// supplied roots skip the in-VM FFT + Merkle build (see `verify_global`).
/// `None` recomputes from `config` as before.
pub(crate) fn global_memory_air(
    opts: &ProofOptions,
    config: &PageConfig,
    preprocessed: Option<Commitment>,
) -> AirWithBuses<F, E, NullBoundaryConstraintBuilder, (), EmptyConstraints> {
    let air = AirWithBuses::new(
        global_memory::cols::NUM_COLUMNS,
        AuxiliaryTraceBuildData {
            interactions: global_memory::bus_interactions(config.page_base),
        },
        opts,
        1,
        EmptyConstraints,
    );
    if config.is_private_input {
        // OFFSET only — see the matching branch in `VmAirs::new`. INIT stays a
        // main-trace column (it is the private input); OFFSET must be committed or
        // `address_lo = page_base_lo + OFFSET` is prover-chosen and the genesis
        // token can name an arbitrary address. GLOBAL_MEMORY's OFFSET column is
        // identical to PAGE's, so the same commitment serves both.
        return air.with_lazy_preprocessed_columns(
            page::private_page_lazy_commitment(opts),
            page::NUM_PREPROCESSED_COLS_PRIVATE,
            Arc::new(|| vec![page::offset_column()]),
        );
    }
    // The columns as well as the root: the univariate path compares the root
    // the verifier recomputes, the multilinear one has no second root and
    // compares these instead. They are PAGE's — GLOBAL_MEMORY's preprocessed
    // prefix is the same OFFSET and INIT, which is why the same commitment
    // serves both.
    // Both leaf layouts (S2): a zero-init page's one-row root is the static
    // twin, a data page's is computed on first use; a supplied root is a
    // row-pair root and never stands in for the other layout.
    let commitment = if config.init_values.is_some() {
        page::data_page_lazy_commitment(config, opts, preprocessed)
    } else {
        match preprocessed {
            Some(c) => page::zero_init_lazy_commitment_from(c, opts),
            None => {
                let options = opts.clone();
                LazyCommitment::deferred(move || page::zero_init_preprocessed_commitment(&options))
                    .with_one_row({
                        let options = opts.clone();
                        move || {
                            page::zero_init_preprocessed_commitment_for(
                                &options,
                                stark::leaf_layout::LeafLayout::Row,
                            )
                        }
                    })
            }
        }
    };
    let config = config.clone();
    air.with_lazy_preprocessed_columns(
        commitment,
        global_memory::NUM_PREPROCESSED_COLS,
        Arc::new(move || page::preprocessed_columns(&config)),
    )
}
