//! Test-only items of the WHIR polynomials.

use super::*;

/// `u_j = (r − j)/(j + 1)`, one `MulAdd` against two interned constants. The value-blind body's
/// ([`kc_body::poly::emit_newton_step`]).
pub(super) fn emit_newton_step(b: &mut LfmBuilder, r: Ext, j: usize) -> Ext {
    kc_body::poly::emit_newton_step(b, r, j)
}
