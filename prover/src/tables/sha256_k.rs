//! SHA256_K: the 64 SHA-256 round constants, a preprocessed table the round
//! chip looks up on [`BusId::ShaK`] as `(round, K[round])`.
//!
//! One row a round constant, 64 rows (already a power of two, so the
//! preprocessed columns and the trace cover the same domain with no padding
//! row). Columns 0 and 1 (the round index and the constant) are preprocessed:
//! the verifier holds their values ([`preprocessed_columns`]) and checks the
//! proof's openings of them against its own, so no row of this table is the
//! prover's but its multiplicity, column 2. The table has no constraint: a
//! receiver whose values are fixed columns balances only lookups of its own
//! rows, whatever the multiplicities.
//!
//! The roots of the two leaf layouts are computed on first use
//! ([`lazy_commitment`]): 64 rows cost one small FFT and a Merkle build.
use super::{
    sha256_common::*,
    types::{BusId, FE, GoldilocksExtension, GoldilocksField},
};
use math::polynomial::Polynomial;
use stark::config::Commitment;
use stark::leaf_layout::LeafLayout;
use stark::prover::evaluate_polynomial_on_lde_domain;
use stark::{lookup::BusInteraction, proof::options::ProofOptions, trace::TraceTable};

pub const WIDTH: usize = 3;
/// One row per round constant. Already a power of two, so the main trace and
/// the preprocessed columns cover the same domain with no padding row.
pub const NUM_ROWS: usize = 64;
/// Columns 0 and 1 (round index, constant) are the preprocessed pair; column 2
/// is the prover's multiplicity.
pub const NUM_PRECOMPUTED_COLS: usize = 2;
/// The multiplicity column.
pub const MU: usize = 2;
/// The name the AIR set gives the table.
pub const NAME: &str = "SHA256_K";

/// The table for `n` compressions: every round constant looked up `n` times.
pub fn generate(n: usize) -> TraceTable<GoldilocksField, GoldilocksExtension> {
    let mut rows = TraceRows::new(NUM_ROWS, WIDTH);
    for i in 0..NUM_ROWS {
        rows.push(|r| {
            r[0] = i as u64;
            r[1] = executor::sha256::K[i] as u64;
            r[MU] = n as u64;
        });
    }
    rows.finish()
}

pub fn bus_interactions() -> Vec<BusInteraction> {
    vec![recv(BusId::ShaK, MU, vec![col(0), col(1)])]
}

/// The preprocessed columns, one per column, [`NUM_ROWS`] tall: the round
/// index and the round constant.
pub fn preprocessed_columns() -> Vec<Vec<FE>> {
    vec![
        (0..NUM_ROWS).map(|i| FE::from(i as u64)).collect(),
        executor::sha256::K
            .iter()
            .map(|&k| FE::from(u64::from(k)))
            .collect(),
    ]
}

/// The Merkle root of the preprocessed columns' low-degree extension under
/// `layout`, committed with the hash the block path commits under.
#[doc(hidden)]
pub fn compute_preprocessed_commitment_with(
    options: &ProofOptions,
    layout: LeafLayout,
) -> Commitment {
    compute_preprocessed_commitment_under::<crate::hash_pin::BlockStarkHash>(options, layout)
}

/// [`compute_preprocessed_commitment_with`] under the commitment configuration
/// `S`.
#[doc(hidden)]
pub fn compute_preprocessed_commitment_under<S: stark::config::StarkHash>(
    options: &ProofOptions,
    layout: LeafLayout,
) -> Commitment {
    let coset_offset = FE::from(options.coset_offset);
    let lde: Vec<Vec<FE>> = preprocessed_columns()
        .iter()
        .map(|column| {
            let poly = Polynomial::interpolate_fft::<GoldilocksField>(column)
                .expect("a 64-row column interpolates");
            evaluate_polynomial_on_lde_domain(
                &poly,
                options.blowup_factor as usize,
                NUM_ROWS,
                &coset_offset,
            )
            .expect("a 64-row column extends")
        })
        .collect();
    crate::lfm::commit::commit_lde_columns_under::<S>(&lde, layout)
}

/// The AIR's commitment source for both leaf layouts, each computed on first
/// use.
pub fn lazy_commitment(options: &ProofOptions) -> stark::lookup::LazyCommitment {
    let row_pair = options.clone();
    let one_row = options.clone();
    stark::lookup::LazyCommitment::deferred(move || {
        compute_preprocessed_commitment_with(&row_pair, LeafLayout::RowPair)
    })
    .with_one_row(move || {
        Some(compute_preprocessed_commitment_with(
            &one_row,
            LeafLayout::Row,
        ))
    })
}
