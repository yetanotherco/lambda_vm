//! A column matrix's commitment: interpolate → coset LDE → bit-reversed Merkle.
//!
//! The preprocessed tables' roots (`tables/{bitwise, decode, page, register,
//! cpu, sha256_k}.rs`) and the BLAKE3 lean probe commit through here. The
//! in-guest verifier reads none of these roots (it checks preprocessed columns
//! by value). Host-side only.

use math::polynomial::Polynomial;
use stark::commitment::commit_bit_reversed_with;
use stark::config::{Commitment, StarkHash};
use stark::leaf_layout::LeafLayout;
use stark::proof::options::ProofOptions;
use stark::prover::evaluate_polynomial_on_lde_domain;

use crate::tables::types::{FE, GoldilocksField};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// The coset LDE of a column matrix, column-major and in NATURAL order.
///
/// # One pass per column, and it is both faster and smaller
///
/// This used to interpolate EVERY column into a `Vec<Polynomial<FE>>` and then
/// walk that vector expanding each — so the whole coefficient set, one full copy
/// of the group, was alive at once beside the input and the growing LDE. Each
/// column's interpolate → expand is independent of every other's, so the two
/// loops are now one: a column's coefficients are born and consumed inside the
/// same closure and only the workers' in-flight polynomials are ever live.
///
/// That is what makes the pass parallelizable, and the parallelism is where lane
/// P's 22.0 s per node goes. ★ The output is UNCHANGED — same operations on the
/// same column in the same order, and `collect` on an indexed parallel iterator
/// preserves position.
pub fn lde_columns(columns: &[Vec<FE>], options: &ProofOptions) -> Vec<Vec<FE>> {
    let num_rows = columns.first().map_or(0, Vec::len);
    let coset_offset = FE::from(options.coset_offset);
    let expand = |col: &Vec<FE>| {
        let poly = Polynomial::interpolate_fft::<GoldilocksField>(col)
            .expect("FFT interpolation failed for LFM column group");
        evaluate_polynomial_on_lde_domain(
            &poly,
            options.blowup_factor as usize,
            num_rows,
            &coset_offset,
        )
        .expect("LDE evaluation failed for LFM column group")
    };
    #[cfg(feature = "parallel")]
    {
        columns.par_iter().map(expand).collect()
    }
    #[cfg(not(feature = "parallel"))]
    {
        columns.iter().map(expand).collect()
    }
}

/// Commits an already-expanded LDE column matrix under the trace-tree leaf
/// layout `layout` (S2: a one-row table's preprocessed root is this at
/// [`LeafLayout::Row`]).
pub fn commit_lde_columns_with(lde_columns: &[Vec<FE>], layout: LeafLayout) -> Commitment {
    // Under `stark`'s default commitment hash (BLAKE3): these roots serve the
    // univariate prover's recomputation and the legacy helpers; the published
    // WHIR path checks preprocessed columns by value and reads none of them.
    commit_lde_columns_under::<stark::config::DefaultStarkHash>(lde_columns, layout)
}

/// [`commit_lde_columns_with`] under the commitment configuration `S`: the
/// root a preprocessed column matrix has when its proofs commit under `S`.
pub fn commit_lde_columns_under<S: StarkHash>(
    lde_columns: &[Vec<FE>],
    layout: LeafLayout,
) -> Commitment {
    let (_, root) = commit_bit_reversed_with::<GoldilocksField, S::Batched<GoldilocksField>>(
        lde_columns,
        layout.rows_per_leaf(),
    )
    .expect("Merkle build failed for LFM column group");
    root
}
