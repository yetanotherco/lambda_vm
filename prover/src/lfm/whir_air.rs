//! Evaluate the AIR's constraint DAG at the supplied factors, then combine its roots with the
//! verifier's `β` powers. This is `IrShape::combine`, the zerocheck rule's value.
//!
//! ```text
//!     combine(β, v) = Σ_i β^i · node[root_i] · (selector_i ? v[slot_i] : 1)
//! ```

use stark::multilinear_air::IrShape;

use crate::tables::types::{GoldilocksExtension, GoldilocksField};

use super::builder::{Ext, LfmBuilder};
use super::whir_program::steps_rows;

type Shape = IrShape<GoldilocksField, GoldilocksExtension>;

/// INSTRUCTIONS [`emit_combine`] emits, constants included.
///
/// Every term by the shape it comes from:
///
/// - the DAG's own rows, `steps_rows` — one `LFM_XALU` per operation node, one
///   `LFM_CONST` per distinct `Fixed` value, and the zero a `Neg` subtracts
///   from;
/// - one `Mul` per root that carries a SELECTOR, and none for a root that
///   applies on every step;
/// - one row per root to batch it: a `Mul` for the first, which opens the
///   accumulator, and a `MulAdd` for every later one.
///
/// A shape with no roots emits one `LFM_CONST` zero and nothing else, which is
/// what `combine`'s fold from zero comes to.
pub fn combine_rows(shape: &Shape) -> usize {
    let roots = shape.root_steps().len();
    if roots == 0 {
        return 1;
    }
    let selectors = shape
        .selector_of_root()
        .iter()
        .filter(|selector| selector.is_some())
        .count();
    steps_rows(&shape.steps_as_ops()) + selectors + roots
}

/// Combine constraint roots with the supplied `β` powers. Reject shape mismatches at emission,
/// including missing factor or selector wires.
pub fn emit_combine(b: &mut LfmBuilder, shape: &Shape, betas: &[Ext], values: &[Ext]) -> Ext {
    assert_eq!(
        betas.len(),
        shape.num_roots(),
        "one beta power per batched root — the host's `beta_powers` length check"
    );
    let ops = shape.steps_as_ops();
    let roots = shape
        .root_steps()
        .iter()
        .copied()
        .zip(shape.selector_of_root().iter().copied())
        .take(betas.len());
    let betas = &betas[..roots.len()];
    kc_body::air::emit_combine(
        b,
        ops.iter().map(super::whir_program::step_in),
        roots,
        betas,
        values,
    )
}

/// The pre-port emitter, kept as the stage-2 test oracle.
#[cfg(test)]
pub(crate) fn legacy_emit_combine(
    b: &mut LfmBuilder,
    shape: &Shape,
    betas: &[Ext],
    values: &[Ext],
) -> Ext {
    let _cs = super::builder::census_hook::Scope::new("emit_combine");
    assert_eq!(
        betas.len(),
        shape.num_roots(),
        "one beta power per batched root — the host's `beta_powers` length check"
    );
    let ops = shape.steps_as_ops();
    let nodes = super::whir_program::legacy_emit_steps_for_air(b, &ops, values);

    let mut batched: Option<Ext> = None;
    for ((&root, &beta), selector) in shape
        .root_steps()
        .iter()
        .zip(betas)
        .zip(shape.selector_of_root())
    {
        let mut term = nodes[root as usize];
        if let Some(slot) = selector {
            let gate = *values.get(*slot).unwrap_or_else(|| {
                panic!(
                    "a root's selector reads factor {slot}, but only {} were supplied",
                    values.len()
                )
            });
            term = b.emul(term, gate);
        }
        batched = Some(match batched {
            None => b.emul(beta, term),
            Some(accumulated) => b.emul_add(beta, term, accumulated),
        });
    }

    batched.unwrap_or_else(|| b.ext_const(&crate::tables::types::FEE::zero()))
}
