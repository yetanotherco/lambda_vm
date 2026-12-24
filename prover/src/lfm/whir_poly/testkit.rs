//! Test-only items of the WHIR polynomials.

use super::*;

/// Route-2 cost lever B: one round of degree 3 or 5 by the boolean cell `five` (the caller holds
/// it boolean and binds it), `evaluations` the five wired values `g(1)..g(5)`. The two degrees
/// share `g(0)`, the difference triangle's heads `Δ¹..Δ³` (they read `g(0)..g(3)` only), the
/// Newton steps and the outer three stages of the nest; only the innermost level differs:
///
/// ```text
///     inner = Δ³                         (cubic)
///     inner = Δ³ + u_3·(Δ⁴ + u_4·Δ⁵)     (quintic)
///     g(r)  = Δ⁰ + u_0·(Δ¹ + u_1·(Δ² + u_2·inner))
/// ```
///
/// equal to [`emit_sumcheck_round`] over `evaluations[..3]` or `evaluations[..5]`. `g(4)` and
/// `g(5)` reach the result only through `Δ⁴, Δ⁵`, which the cubic arm does not read.
/// `mutation` is a test-only deviation ([`MixedRoundMutation`]).
pub(crate) fn emit_sumcheck_round_3_or_5(
    b: &mut LfmBuilder,
    claim: Ext,
    evaluations: &[Ext],
    challenge: Ext,
    five: super::super::builder::Felt,
    mutation: MixedRoundMutation,
) -> Ext {
    let _cs = super::super::builder::census_hook::Scope::new("emit_sumcheck_round_3_or_5");
    assert_eq!(evaluations.len(), 5, "five wired values a round");
    let mut level = Vec::with_capacity(6);
    level.push(b.esub(claim, evaluations[0]));
    level.extend_from_slice(evaluations);
    match mutation {
        MixedRoundMutation::QuinticIgnoresV4 => level[4] = b.ext_const(&FEE::zero()),
        MixedRoundMutation::QuinticIgnoresV5 => level[5] = b.ext_const(&FEE::zero()),
        _ => {}
    }
    let mut deltas = Vec::with_capacity(6);
    deltas.push(level[0]);
    while level.len() > 1 {
        let next: Vec<Ext> = level
            .windows(2)
            .map(|pair| b.esub(pair[1], pair[0]))
            .collect();
        deltas.push(next[0]);
        level = next;
    }
    let u: Vec<Ext> = (1..5).map(|k| emit_newton_step(b, challenge, k)).collect();
    let high = b.emul_add(u[3], deltas[5], deltas[4]);
    let quintic = b.emul_add(u[2], high, deltas[3]);
    let (cubic_arm, quintic_arm) = match mutation {
        MixedRoundMutation::CubicReadsHigh => (quintic, quintic),
        MixedRoundMutation::WrongDegree => (quintic, deltas[3]),
        _ => (deltas[3], quintic),
    };
    let inner = b
        .select(
            super::super::builder::Bit(five.addr()),
            cubic_arm.as_cell(),
            quintic_arm.as_cell(),
        )
        .0
        .as_ext();
    let acc = b.emul_add(u[1], inner, deltas[2]);
    let acc = b.emul_add(u[0], acc, deltas[1]);
    b.emul_add(challenge, acc, deltas[0])
}

/// `u_j = (r − j)/(j + 1)`, one `MulAdd` against two interned constants. The value-blind body's
/// ([`kc_body::poly::emit_newton_step`]).
pub(super) fn emit_newton_step(b: &mut LfmBuilder, r: Ext, j: usize) -> Ext {
    kc_body::poly::emit_newton_step(b, r, j)
}
