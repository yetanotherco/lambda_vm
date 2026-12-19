//! Polynomial helpers of the leaf verifier (the prover's `lfm::whir_poly`).

use alloc::vec::Vec;

use crate::{Code, KcBuild};

/// The powers `γ⁰ .. γ^{count−1}`: one interned one, then one multiply each.
pub fn emit_challenge_powers<B: KcBuild>(b: &mut B, gamma: B::Ext, count: usize) -> Vec<B::Ext> {
    b.enter("emit_challenge_powers");
    let mut powers = Vec::with_capacity(count);
    let mut acc = b.ext_code(Code::One);
    for i in 0..count {
        if i > 0 {
            b.enter("power_step");
            acc = b.emul(acc, gamma);
            b.leave("power_step");
        }
        powers.push(acc);
    }
    b.leave("emit_challenge_powers");
    powers
}

/// The equality polynomial at `(r, x)`: each factor one `MulAdd`, the factors multiplied together.
pub fn emit_eq_eval<B: KcBuild>(b: &mut B, r: &[B::Ext], x: &[B::Ext]) -> B::Ext {
    b.enter("emit_eq_eval");
    assert_eq!(
        r.len(),
        x.len(),
        "eq's two points must have the same number of variables"
    );
    let one = b.ext_code(Code::One);
    let mut acc = one;
    for (i, (&ri, &xi)) in r.iter().zip(x).enumerate() {
        let rx = b.emul(ri, xi);
        let not_r = b.esub(one, ri);
        let not_x = b.esub(one, xi);
        let term = b.emul_add(not_r, not_x, rx);
        acc = if i == 0 { term } else { b.emul(acc, term) };
    }
    b.leave("emit_eq_eval");
    acc
}

/// `u_j = (r − j) / (j + 1)`: one `MulAdd` against two interned constants.
pub fn emit_newton_step<B: KcBuild>(b: &mut B, r: B::Ext, j: usize) -> B::Ext {
    b.enter("emit_newton_step");
    let scale = b.ext_code(Code::NewtonScale(j as u64));
    let shift = b.ext_code(Code::NewtonShift(j as u64));
    let out = b.emul_add(r, scale, shift);
    b.leave("emit_newton_step");
    out
}
