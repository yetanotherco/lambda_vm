//! Polynomial helpers of the leaf verifier (the prover's `lfm::whir_poly`).

use alloc::vec;
use alloc::vec::Vec;

use crate::piece::{OutExt, PieceKey, Ports};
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
    // A piece: its ports are the two points; its key the number of variables.
    let key = PieceKey {
        label: "emit_eq_eval",
        words: vec![r.len() as u64],
        lits: Vec::new(),
        elits: Vec::new(),
    };
    let mut ports = Ports::<B>::new();
    ports.ext_run(r);
    ports.ext_run(x);
    let OutExt(acc) = b.piece(&key, &ports, |b, _| {
        let one = b.ext_code(Code::One);
        let mut acc = one;
        for (i, (&ri, &xi)) in r.iter().zip(x).enumerate() {
            let rx = b.emul(ri, xi);
            let not_r = b.esub(one, ri);
            let not_x = b.esub(one, xi);
            let term = b.emul_add(not_r, not_x, rx);
            acc = if i == 0 { term } else { b.emul(acc, term) };
        }
        OutExt(acc)
    });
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

/// One sumcheck round's next claim: `g(0) = claim − g(1)` recovered, the difference triangle's
/// heads, and the Newton nest at the challenge (`u_0 = r`, `u_k` by [`emit_newton_step`]).
pub fn emit_sumcheck_round<B: KcBuild>(
    b: &mut B,
    claim: B::Ext,
    evaluations: &[B::Ext],
    challenge: B::Ext,
) -> B::Ext {
    b.enter("emit_sumcheck_round");
    let d = evaluations.len();
    assert!(
        d >= 1,
        "a sumcheck round sends at least one evaluation; the host clamps the degree to 1"
    );
    // A piece: its ports are the claim, the challenge and the evaluations; its key the degree.
    let key = PieceKey {
        label: "emit_sumcheck_round",
        words: vec![d as u64],
        lits: Vec::new(),
        elits: Vec::new(),
    };
    let mut ports = Ports::<B>::new();
    ports.ext_run(&[claim, challenge]);
    ports.ext_run(evaluations);
    let OutExt(acc) = b.piece(&key, &ports, |b, _| {
        let mut level = Vec::with_capacity(d + 1);
        level.push(b.esub(claim, evaluations[0]));
        level.extend_from_slice(evaluations);
        let mut deltas = Vec::with_capacity(d + 1);
        deltas.push(level[0]);
        while level.len() > 1 {
            let next: Vec<B::Ext> = level
                .windows(2)
                .map(|pair| b.esub(pair[1], pair[0]))
                .collect();
            deltas.push(next[0]);
            level = next;
        }
        let mut acc = deltas[d];
        for k in (0..d).rev() {
            let u = if k == 0 {
                challenge
            } else {
                emit_newton_step(b, challenge, k)
            };
            acc = b.emul_add(u, acc, deltas[k]);
        }
        OutExt(acc)
    });
    b.leave("emit_sumcheck_round");
    acc
}
