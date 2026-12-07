//! Helpers that abstract over `cfg(feature = "parallel")` for patterns
//! that recur across the prover.

/// Run `f(&mut item)` for each element of `slice`. Parallel when
/// `feature = "parallel"`, sequential otherwise (ordering is irrelevant).
// Only called from the `debug-checks`-gated column-LDE reconstruct path
// (production LDE is row-major); keep it available without warning otherwise.
#[cfg_attr(not(feature = "debug-checks"), allow(dead_code))]
pub(crate) fn par_for_each_mut<T: Send>(slice: &mut [T], f: impl Fn(&mut T) + Sync + Send) {
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        slice.par_iter_mut().for_each(f);
    }
    #[cfg(not(feature = "parallel"))]
    {
        slice.iter_mut().for_each(f);
    }
}
