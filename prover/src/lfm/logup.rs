//! Sum the contributions of tables with trace interactions. Match the COMMIT receiver the host
//! computes from the public output:
//!
//! ```text
//!   expected = Σ_i  1 / (z − (BusId::Commit + (start + i)·α + byte_i·α²))
//! ```
//!
//! Use the sampled `z` and `α` and the carried commit index. Invert against one so a zero
//! denominator has no witness, matching rejection by the host's batch inversion. The AIR set and
//! output length are program shape.

use crate::tables::types::{FE, FEE};

use super::builder::{Ext, Felt, LfmBuilder};

/// The compile-time shape of one epoch's LogUp closure.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LogUpShape {
    /// Sub-proofs whose `L` enters the sum — those with trace interactions.
    /// SHAPE: a program that read this off the proof would let the prover
    /// choose which tables are on the bus.
    pub num_contributing_tables: usize,
    /// Public output bytes the COMMIT-bus target folds over.
    pub num_output_bytes: usize,
}

/// The `BusId::Commit` discriminant, as the fingerprint's constant term.
///
/// Mirrored rather than imported so this module does not depend on the VM's bus
/// enum; [`bus_id_matches_production`] pins the two together.
pub const COMMIT_BUS_ID: u64 = crate::tables::types::BusId::Commit as u64;

/// Derive each COMMIT index by incrementing the carried `start` for the next output byte. The
/// program fixes byte positions so hints cannot renumber the output.
pub fn emit_commit_bus_target(
    b: &mut LfmBuilder,
    shape: &LogUpShape,
    z: Ext,
    alpha: Ext,
    start: Felt,
    bytes: &[Felt],
) -> Ext {
    assert_eq!(
        bytes.len(),
        shape.num_output_bytes,
        "the output length is shape and fixes the gadget's size"
    );
    if shape.num_output_bytes == 0 {
        // `compute_commit_bus_offset` short-circuits to zero on empty output.
        return b.ext_const(&FEE::zero());
    }

    let one = b.ext_const(&FEE::one());
    let bus_id = b.ext_const(&FEE::from(COMMIT_BUS_ID));
    let alpha_sq = b.emul(alpha, alpha);
    let one_base = b.felt_const(FE::one());

    let mut acc: Option<Ext> = None;
    let mut index = start;
    for (i, byte) in bytes.iter().enumerate() {
        // linear = busId + index·α + byte·α².
        let index_term = b.emul_base(alpha, index);
        let byte_term = b.emul_base(alpha_sq, *byte);
        let linear = b.eadd(bus_id, index_term);
        let linear = b.eadd(linear, byte_term);
        let fingerprint = b.esub(z, linear);
        // Inverted against the interned one: a collision is `1/0`, which is
        // unprovable, matching production's rejection. A direct divide of a
        // vanishing numerator would instead give `0/0 = 1`.
        let term = b.ediv(one, fingerprint);
        acc = Some(match acc {
            None => term,
            Some(a) => b.eadd(a, term),
        });
        if i + 1 < bytes.len() {
            index = b.add(index, one_base);
        }
    }
    acc.expect("a nonempty output folds at least one term")
}

/// Sum the `L` cells used by [`super::constraints::emit_table_offset`] and check the bus target.
/// Separate hints for `L` and `L/N` would decouple the sum from the trace's accumulator.
pub fn emit_bus_closure(
    b: &mut LfmBuilder,
    shape: &LogUpShape,
    contributions: &[Ext],
    target: Ext,
) -> Ext {
    assert_eq!(
        contributions.len(),
        shape.num_contributing_tables,
        "the contributing-table count is shape and is never read off the proof"
    );
    let mut total = match contributions.first() {
        Some(first) => *first,
        // No table carries a bus interaction: production skips the check
        // entirely, so the honest total is zero and the target must be too.
        None => b.ext_const(&FEE::zero()),
    };
    for c in contributions.iter().skip(1) {
        total = b.eadd(total, *c);
    }
    b.assert_eq_ext(total, target);
    total
}
