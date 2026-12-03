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

/// GlobalMemory AIR with the epoch's 1-based label as a constant. Under collision resistance,
/// `verify_l2g_commitment_binding_view` binds this table to the epoch proof's `l2g_memory_air` by
/// equal Merkle roots. That proof establishes boolean MU, range checks and epoch order. Keep the
/// commitment binding so the global bus uses those checked columns.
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

/// Epoch-local Memory AIR. BITWISE supplies the column ranges and the `init_epoch < fini_epoch`
/// check. Commitment equality carries those guarantees to the GlobalMemory AIR using the same epoch
/// label.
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

/// GLOBAL_MEMORY sends each byte's genesis and receives its final token. ELF and runtime pages bind
/// INIT to the ELF or the static zero commitment. Private INIT stays in the committed main trace
/// and may appear in proof openings. All page kinds must preprocess OFFSET or the prover can mint
/// genesis at arbitrary addresses. Supplied roots let the recursion guest skip the FFT and Merkle
/// build.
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
        // Private input preprocesses only OFFSET, identical to PAGE. Without a fixed offset, the
        // GlobalMemory token's address is prover-chosen.
        return air.with_lazy_preprocessed_columns(
            page::private_page_lazy_commitment(opts),
            page::NUM_PREPROCESSED_COLS_PRIVATE,
            Arc::new(|| vec![page::offset_column()]),
        );
    }
    // Univariate verification compares roots and multilinear verification compares columns. Both
    // use PAGE's preprocessed columns. A supplied row-pair root is specific to that leaf layout;
    // the one-row layout uses its own static zero root or recomputes the data-page root.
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
