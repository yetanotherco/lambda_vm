//! Shared WHIR polynomial operations for GKR, stacked evaluation and sumcheck.

use crate::tables::types::{FE, FEE};

use super::builder::{Ext, LfmBuilder};
use super::word::{LfmWord, ext_word};

/// INSTRUCTIONS [`emit_eq_eval`] emits over `n` variables, as the FIRST leg in
/// its program.
///
/// Four rows per variable and one product to fold each into the running
/// accumulator, except the first, which *is* the accumulator. Plus the interned
/// `1`, counted the way [`super::preprocessed::bitwise_preprocessed_rows`]
/// counts it — an `LFM_CONST` row, paid once per program rather than once per
/// leg (`LfmBuilder::ext_const` interns by canonical word), so a second leg in
/// the same program costs [`eq_eval_rows_again`] and this number is an upper
/// bound there.
///
/// ⚠ The three terms sum to exactly `5n`, so a measurement of ONE leg cannot
/// tell them apart: it forces `per_variable + fold_per_variable = 5` and
/// `interned_one = fold_per_variable`, and leaves the split free. What pins the
/// split is a second leg in the same program, which pays `5n − interned_one`.
/// That is why the cost has two pins rather than one.
///
/// Pinned against the emitter by
/// `whir_poly_tests::the_eq_leg_emits_its_closed_form` (this form) and
/// `whir_poly_tests::the_interned_one_is_paid_once_per_program` (the split).
pub const fn eq_eval_rows(n: usize) -> usize {
    if n == 0 {
        // `eq` over no variables is the empty product. Nothing is emitted but
        // the constant it returns.
        return 1;
    }
    INTERNED_ONE + eq_eval_rows_again(n)
}

/// Operation rows for another [`emit_eq_eval`] once the program has interned one.
pub const fn eq_eval_rows_again(n: usize) -> usize {
    if n == 0 {
        return 0;
    }
    let per_variable = 4 * n; // r·x, 1−r, 1−x, and the MulAdd that joins them
    let fold = n - 1; // one product per variable past the first
    per_variable + fold
}

/// The `LFM_CONST` row holding `1`, paid once per program.
const INTERNED_ONE: usize = 1;

/// Evaluate the equality polynomial. Form each factor with one `MulAdd` and multiply the factors
/// together. The value-blind body's ([`kc_body::poly::emit_eq_eval`]).
pub fn emit_eq_eval(b: &mut LfmBuilder, r: &[Ext], x: &[Ext]) -> Ext {
    kc_body::poly::emit_eq_eval(b, r, x)
}

/// INSTRUCTIONS one [`emit_sumcheck_round`] emits at degree `d`, once the
/// program has interned its constants.
///
/// One subtract to recover `g(0)`; `d(d+1)/2` subtracts for the forward
/// difference triangle (`d` at the first level down to one at the last, and
/// every entry of it is used); `d − 1` `MulAdd`s for the Newton steps `u_1 ..
/// u_{d−1}` (`u_0` is the challenge itself and costs nothing); and `d` more for
/// the nest that folds them. So **7 rows at degree 2, 12 at degree 3, and 42 at
/// degree 7** — the degrees the verifier reaches are 3 in the GKR ladder
/// (`gkr.rs:522`), 2 in `claim_reduce` (`claim_reduce.rs:291`) and in the WHIR
/// chain (`whir_chain.rs:991`), and the worst rule's degree in the main batched
/// sumcheck (`batch.rs:431`, `degree_of`), which is table-dependent.
///
/// Pinned as a SLOPE — one more round in the same program — by
/// `whir_poly_tests::a_sumcheck_round_costs_its_closed_form`, so the constants
/// below cancel out of it and are pinned separately.
pub const fn sumcheck_round_rows(degree: usize) -> usize {
    let d = clamp_degree(degree);
    let recover_g0 = 1;
    let triangle = d * (d + 1) / 2;
    let newton_steps = d - 1; // u_0 is the challenge; only u_1 .. u_{d−1} cost
    let nest = d; // one MulAdd per level of the nest
    recover_g0 + triangle + newton_steps + nest
}

/// Count constants for one degree only. Programs pool values, so use [`sumcheck_round_constants`]
/// at the largest degree instead of adding counts across rounds.
pub const fn sumcheck_round_consts(degree: usize) -> usize {
    2 * (clamp_degree(degree) - 1)
}

/// Return distinct Newton pairs for steps `1..d`. Lower degrees use a prefix, so one call at the
/// maximum degree gives the program-wide set.
///
/// ```text
///     pool(program) = sumcheck_round_constants(max over rounds of d)
/// ```
///
/// Equal field values share a constant row. Step zero is the challenge itself and interns no pair.
pub fn sumcheck_round_constants(degree: usize) -> Vec<LfmWord> {
    let d = clamp_degree(degree);
    let mut words: Vec<LfmWord> = Vec::new();
    for j in 1..d {
        for value in newton_step_constants(j) {
            let word = ext_word(&value);
            if !words.contains(&word) {
                words.push(word);
            }
        }
    }
    words
}

/// Share this Newton pair derivation with [`emit_newton_step`] so the predicted constant pool
/// matches emission.
pub(crate) fn newton_step_constants(j: usize) -> [FEE; 2] {
    // `1 / (j + 1)` for the small `j` every round takes, inverted once a process.
    static SMALL: std::sync::OnceLock<Vec<FE>> = std::sync::OnceLock::new();
    let small = SMALL.get_or_init(|| {
        (0..32u64)
            .map(|j| {
                FE::from(j + 1)
                    .inv()
                    .expect("j + 1 is a small nonzero Goldilocks element")
            })
            .collect()
    });
    let inv = match small.get(j) {
        Some(v) => *v,
        None => FE::from((j + 1) as u64)
            .inv()
            .expect("j + 1 is a small nonzero Goldilocks element"),
    };
    [
        inv.to_extension(),
        (FE::zero() - FE::from(j as u64) * inv).to_extension(),
    ]
}

/// `verify_rounds` clamps the degree to at least one (`sumcheck.rs:366`), so a
/// leg emitted for degree 0 must cost what degree 1 costs rather than underflow
/// the forms above.
const fn clamp_degree(degree: usize) -> usize {
    if degree == 0 { 1 } else { degree }
}

/// Recover `g(0)` from the incoming claim minus `g(1)`. Interpolate the round polynomial from that
/// value and the supplied evaluations, then evaluate at the transcript's challenge for the next
/// claim:
///
/// ```text
///     g(r) = y_0 + u_0·(Δ¹ + u_1·(Δ² + u_2·(Δ³ + …))),   u_j = (r − j)/(j + 1)
/// ```
pub fn emit_sumcheck_round(
    b: &mut LfmBuilder,
    claim: Ext,
    evaluations: &[Ext],
    challenge: Ext,
) -> Ext {
    kc_body::poly::emit_sumcheck_round(b, claim, evaluations, challenge)
}

/// A test-only deviation of [`emit_sumcheck_round_3_or_5`]: each breaks one rule so a test can
/// show it is load-bearing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum MixedRoundMutation {
    Honest,
    /// The quintic inner level (`Δ⁴`, `Δ⁵`) whatever the bit.
    CubicReadsHigh,
    /// `g(4)` read as zero.
    QuinticIgnoresV4,
    /// `g(5)` read as zero.
    QuinticIgnoresV5,
    /// The inner level selected by the negated bit.
    WrongDegree,
}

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
#[cfg(test)]
pub(crate) fn emit_sumcheck_round_3_or_5(
    b: &mut LfmBuilder,
    claim: Ext,
    evaluations: &[Ext],
    challenge: Ext,
    five: super::builder::Felt,
    mutation: MixedRoundMutation,
) -> Ext {
    let _cs = super::builder::census_hook::Scope::new("emit_sumcheck_round_3_or_5");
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
            super::builder::Bit(five.addr()),
            cubic_arm.as_cell(),
            quintic_arm.as_cell(),
        )
        .0
        .as_ext();
    let acc = b.emul_add(u[1], inner, deltas[2]);
    let acc = b.emul_add(u[0], acc, deltas[1]);
    b.emul_add(challenge, acc, deltas[0])
}

/// A group of rounds against a running claim, which is what every caller of
/// `sumcheck::verify_rounds` actually asks for. Returns the claim the group
/// leaves; the point is the challenges it was handed, so there is nothing to
/// return for it.
pub fn emit_sumcheck_rounds(
    b: &mut LfmBuilder,
    claim: Ext,
    rounds: &[Vec<Ext>],
    challenges: &[Ext],
) -> Ext {
    let _cs = super::builder::census_hook::Scope::new("emit_sumcheck_rounds");
    assert_eq!(
        rounds.len(),
        challenges.len(),
        "a sumcheck group draws exactly one challenge per round"
    );
    let mut current = claim;
    for (evaluations, &r) in rounds.iter().zip(challenges) {
        current = emit_sumcheck_round(b, current, evaluations, r);
    }
    current
}

/// `u_j = (r − j)/(j + 1)`, one `MulAdd` against two interned constants. The value-blind body's
/// ([`kc_body::poly::emit_newton_step`]).
#[cfg(test)]
fn emit_newton_step(b: &mut LfmBuilder, r: Ext, j: usize) -> Ext {
    kc_body::poly::emit_newton_step(b, r, j)
}

/// The three kernels a shift step can read.
///
/// `eq_j` accepts the bit unchanged, `carry` accepts `x_j = 1, y_j = 0` (the
/// only way a `+1` carries out of this bit), and `no_carry` accepts
/// `x_j = 0, y_j = 1` (the only way it does not). Named rather than indexed
/// because which of them a step reads is what its cost is made of.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ShiftKernel {
    Eq,
    Carry,
    NoCarry,
}

/// One contribution a step makes: which carry state weights it, which kernel it
/// multiplies, and which carry state it lands on.
type ShiftStep = (usize, ShiftKernel, usize);

/// The contributions a step makes, given the constant's bit and which carry
/// states can be nonzero.
///
/// This IS the host's `match ((k >> t) & 1) + c` (`eq.rs:163-172`), read as
/// structure rather than as arithmetic: a zero bit with no carry in keeps the
/// bit equal and the carry out zero; a one bit with no carry in (or a zero bit
/// with a carry in) either lands and carries or lands and does not; a one bit
/// with a carry in must equal and carry.
fn shift_contributions(bit: usize, live: [bool; 2]) -> Vec<ShiftStep> {
    let mut out = Vec::new();
    for (c, &alive) in live.iter().enumerate() {
        if !alive {
            continue;
        }
        match bit + c {
            0 => out.push((c, ShiftKernel::Eq, 0)),
            1 => {
                out.push((c, ShiftKernel::NoCarry, 0));
                out.push((c, ShiftKernel::Carry, 1));
            }
            _ => out.push((c, ShiftKernel::Eq, 1)),
        }
    }
    out
}

/// INSTRUCTIONS [`emit_shift_eval`] emits over `n` variables at shift `k`,
/// once the program has interned its `1`.
///
/// Counted from the recursion's structure rather than from the emitter. At each
/// variable, from the LEAST significant end:
///
/// - the kernels that step's contributions read cost `1` for `1 − x_j` if any
///   of them is `eq` or `no_carry`, `1` for `1 − y_j` if any is `eq` or
///   `carry`, then `2` for `eq` (one `Mul` and one `MulAdd`), `1` for `carry`
///   and `1` for `no_carry`;
/// - each contribution costs one row — a `Mul` for the first one landing on a
///   state and a `MulAdd` for every later one — except a contribution weighted
///   by a state that is still the literal `1`, whose first landing is the
///   kernel wire itself and costs nothing;
/// - the two states are added at the end, which the shift's wrap is the reason
///   for, unless only one of them can be nonzero.
///
/// ★ **At `k = 0` this must be [`eq_eval_rows_again`], and that is a check and
/// not a coincidence.** With every bit zero the second carry state is never
/// reached, every step reads `eq` alone, and the recursion IS `eq`'s: four rows
/// a variable and one fold per variable past the first, `5n − 1`. The two forms
/// are derived from different code and pinned against each other.
///
/// Bits of `k` at or above `n` are never read (`eq.rs:155`), so this is a
/// function of `k mod 2^n` — pinned in the tests rather than assumed.
pub fn shift_eval_rows(n: usize, k: usize) -> usize {
    if n == 0 {
        return 0;
    }
    let mut live = [true, false];
    let mut unit = [true, false];
    let mut rows = 0;

    for t in 0..n {
        let steps = shift_contributions((k >> t) & 1, live);
        let reads = |kernel: ShiftKernel| steps.iter().any(|&(_, used, _)| used == kernel);
        let uses_eq = reads(ShiftKernel::Eq);
        let uses_carry = reads(ShiftKernel::Carry);
        let uses_no_carry = reads(ShiftKernel::NoCarry);

        rows += usize::from(uses_eq || uses_no_carry); // 1 − x_j
        rows += usize::from(uses_eq || uses_carry); // 1 − y_j
        rows += 2 * usize::from(uses_eq);
        rows += usize::from(uses_carry);
        rows += usize::from(uses_no_carry);

        let mut next_live = [false; 2];
        for &(source, _, target) in &steps {
            let first = !next_live[target];
            rows += usize::from(!(first && unit[source]));
            next_live[target] = true;
        }
        live = next_live;
        // A state that has been through a step is a product of kernels, never
        // the literal one again.
        unit = [false, false];
    }

    rows + usize::from(live[0] && live[1])
}

/// ★ `shift_k(x, y)`, emitted — `multilinear::eq::shift_eval`
/// (`eq.rs:141-176`), the kernel `claim_reduce` settles a shifted column with.
///
/// `shift_k(x, y) = 1` exactly when `index(y) = index(x) + k mod 2^n`, extended
/// multilinearly. The host adds the constant `k` bit by bit from the least
/// significant end, carrying; `state[c]` is the weight of the bits handled so
/// far having produced carry `c`, and because the shift WRAPS both carries are
/// accepted at the end.
///
/// `k` is emit-time — it is a factor's frame offset, which is program structure
/// — so the emitter knows each bit and specialises: a step whose carry state
/// cannot be nonzero emits nothing for it, and the first step's weight is the
/// literal `1` and costs no multiply. That specialisation is why `k = 0`
/// collapses to exactly [`emit_eq_eval`]'s shape.
pub fn emit_shift_eval(b: &mut LfmBuilder, x: &[Ext], y: &[Ext], k: usize) -> Ext {
    let _cs = super::builder::census_hook::Scope::new("emit_shift_eval");
    assert_eq!(
        x.len(),
        y.len(),
        "a shift's two points must have the same number of variables"
    );
    let one = b.ext_const(&FEE::one());
    let n = x.len();
    if n == 0 {
        // The empty product: every index agrees with itself, at any shift.
        return one;
    }

    // `None` is the zero weight; `Some(None)` is the literal one, which costs no
    // multiply; `Some(Some(w))` is a wire.
    let mut state: [Option<Option<Ext>>; 2] = [Some(None), None];

    for t in 0..n {
        // `x.iter().zip(y).rev()`: `t` counts from the LAST variable, which is
        // the least significant bit of an index.
        let j = n - 1 - t;
        let (xj, yj) = (x[j], y[j]);
        let live = [state[0].is_some(), state[1].is_some()];
        let steps = shift_contributions((k >> t) & 1, live);
        let reads = |kernel: ShiftKernel| steps.iter().any(|&(_, used, _)| used == kernel);
        let uses_eq = reads(ShiftKernel::Eq);
        let uses_carry = reads(ShiftKernel::Carry);
        let uses_no_carry = reads(ShiftKernel::NoCarry);

        let not_x = (uses_eq || uses_no_carry).then(|| b.esub(one, xj));
        let not_y = (uses_eq || uses_carry).then(|| b.esub(one, yj));
        let eq = uses_eq.then(|| {
            let xy = b.emul(xj, yj);
            b.emul_add(
                not_x.expect("eq reads 1 − x"),
                not_y.expect("eq reads 1 − y"),
                xy,
            )
        });
        let carry = uses_carry.then(|| b.emul(xj, not_y.expect("carry reads 1 − y")));
        let no_carry = uses_no_carry.then(|| b.emul(not_x.expect("no_carry reads 1 − x"), yj));
        let kernel = |which: ShiftKernel| match which {
            ShiftKernel::Eq => eq.expect("the step reads eq"),
            ShiftKernel::Carry => carry.expect("the step reads carry"),
            ShiftKernel::NoCarry => no_carry.expect("the step reads no_carry"),
        };

        let mut next: [Option<Ext>; 2] = [None, None];
        for &(source, which, target) in &steps {
            let value = kernel(which);
            let weight = state[source].expect("a dead state makes no contribution");
            next[target] = Some(match (next[target], weight) {
                // The first landing, weighted by the literal one: the kernel
                // itself, with nothing to emit.
                (None, None) => value,
                (None, Some(w)) => b.emul(w, value),
                (Some(acc), None) => b.eadd(acc, value),
                (Some(acc), Some(w)) => b.emul_add(w, value, acc),
            });
        }
        state = [next[0].map(Some), next[1].map(Some)];
    }

    match (state[0], state[1]) {
        (Some(a), Some(c)) => {
            let a = a.expect("a state past the first step is a wire");
            let c = c.expect("a state past the first step is a wire");
            b.eadd(a, c)
        }
        (Some(only), None) | (None, Some(only)) => {
            only.expect("a state past the first step is a wire")
        }
        (None, None) => unreachable!("some carry state survives every step"),
    }
}

/// Count one multiply per power after the first. The host discards its last product.
pub const fn challenge_powers_rows(count: usize) -> usize {
    count.saturating_sub(1)
}

/// Derive the verifier's batching weights as powers of the sampled challenge, starting from one.
pub fn emit_challenge_powers(b: &mut LfmBuilder, gamma: Ext, count: usize) -> Vec<Ext> {
    // The port test's KC_LEGACY arm takes the pre-port form (the K / C body's oracle).
    #[cfg(test)]
    if super::whir_block::kc_legacy() {
        return legacy_emit_challenge_powers(b, gamma, count);
    }
    kc_body::poly::emit_challenge_powers(b, gamma, count)
}

/// The pre-port emitter, kept as the stage-2 test oracle.
#[cfg(test)]
/// Evaluate the equality polynomial. Form each factor with one `MulAdd` and multiply the factors
/// together.
fn legacy_emit_eq_eval(b: &mut LfmBuilder, r: &[Ext], x: &[Ext]) -> Ext {
    let _cs = super::builder::census_hook::Scope::new("emit_eq_eval");
    assert_eq!(
        r.len(),
        x.len(),
        "eq's two points must have the same number of variables"
    );
    let one = b.ext_const(&FEE::one());
    let mut acc = one;
    for (i, (&ri, &xi)) in r.iter().zip(x).enumerate() {
        let rx = b.emul(ri, xi);
        let not_r = b.esub(one, ri);
        let not_x = b.esub(one, xi);
        let term = b.emul_add(not_r, not_x, rx);
        acc = if i == 0 { term } else { b.emul(acc, term) };
    }
    acc
}

/// The pre-port emitter, kept as the stage-2 test oracle.
#[cfg(test)]
/// `u_j = (r − j)/(j + 1)`, one `MulAdd` against two interned constants.
fn legacy_emit_newton_step(b: &mut LfmBuilder, r: Ext, j: usize) -> Ext {
    let _cs = super::builder::census_hook::Scope::new("emit_newton_step");
    let [scale, shift] = newton_step_constants(j);
    let scale = b.ext_const(&scale);
    let shift = b.ext_const(&shift);
    b.emul_add(r, scale, shift)
}

/// The pre-port emitter, kept as the stage-2 test oracle.
#[cfg(test)]
fn legacy_emit_challenge_powers(b: &mut LfmBuilder, gamma: Ext, count: usize) -> Vec<Ext> {
    let _cs = super::builder::census_hook::Scope::new("emit_challenge_powers");
    let mut powers = Vec::with_capacity(count);
    let mut acc = b.ext_const(&FEE::one());
    for i in 0..count {
        if i > 0 {
            let _s = super::builder::census_hook::Scope::new("power_step");
            acc = b.emul(acc, gamma);
        }
        powers.push(acc);
    }
    powers
}

/// The pre-port emitter, kept as the stage-2 test oracle.
#[cfg(test)]
fn legacy_emit_sumcheck_round(
    b: &mut LfmBuilder,
    claim: Ext,
    evaluations: &[Ext],
    challenge: Ext,
) -> Ext {
    let _cs = super::builder::census_hook::Scope::new("emit_sumcheck_round");
    let d = evaluations.len();
    assert!(
        d >= 1,
        "a sumcheck round sends at least one evaluation; the host clamps the degree to 1"
    );

    // `g(0)` is recovered, not sent.
    let mut level = Vec::with_capacity(d + 1);
    level.push(b.esub(claim, evaluations[0]));
    level.extend_from_slice(evaluations);

    // The difference triangle, keeping `Δ^k y_0` — the head of every level.
    let mut deltas = Vec::with_capacity(d + 1);
    deltas.push(level[0]);
    while level.len() > 1 {
        let next: Vec<Ext> = level
            .windows(2)
            .map(|pair| b.esub(pair[1], pair[0]))
            .collect();
        deltas.push(next[0]);
        level = next;
    }

    // The nest, from the innermost level out.
    let mut acc = deltas[d];
    for k in (0..d).rev() {
        let u = if k == 0 {
            challenge
        } else {
            emit_newton_step(b, challenge, k)
        };
        acc = b.emul_add(u, acc, deltas[k]);
    }
    acc
}

#[cfg(test)]
mod kc_port_tests {
    use super::*;
    use crate::tables::types::{FE, GoldilocksExtension};

    /// The ported polynomial emitters are the pre-port ones instruction for instruction and
    /// scope mark for scope mark, on interned and uniform builders.
    #[test]
    fn ported_poly_emitters_match_the_legacy_ones() {
        use super::super::builder::census_hook;
        let fee = |x: u64| FE::from(x).to_extension::<GoldilocksExtension>();
        for uniform in [false, true] {
            let run = |legacy: bool| {
                census_hook::ON.with(|o| o.set(true));
                census_hook::N.with(|n| n.set(0));
                census_hook::MARKS.with(|m| m.borrow_mut().clear());
                let mut b = LfmBuilder::new().with_uniform_literals(uniform);
                let v: Vec<Ext> = (0..6).map(|i| b.ext_lit(&fee(100 + i))).collect();
                for count in [0usize, 1, 5] {
                    let _ = if legacy {
                        legacy_emit_challenge_powers(&mut b, v[0], count)
                    } else {
                        emit_challenge_powers(&mut b, v[0], count)
                    };
                }
                for n in [0usize, 1, 3] {
                    let _ = if legacy {
                        legacy_emit_eq_eval(&mut b, &v[..n], &v[3..3 + n])
                    } else {
                        emit_eq_eval(&mut b, &v[..n], &v[3..3 + n])
                    };
                }
                for d in 1..=4usize {
                    let _ = if legacy {
                        legacy_emit_sumcheck_round(&mut b, v[0], &v[1..1 + d], v[5])
                    } else {
                        emit_sumcheck_round(&mut b, v[0], &v[1..1 + d], v[5])
                    };
                }
                for j in [0usize, 1, 4, 40] {
                    let _ = if legacy {
                        legacy_emit_newton_step(&mut b, v[1], j)
                    } else {
                        emit_newton_step(&mut b, v[1], j)
                    };
                }
                census_hook::ON.with(|o| o.set(false));
                let marks = census_hook::MARKS.with(|m| std::mem::take(&mut *m.borrow_mut()));
                format!("{:?} {:?}", b.instrs(), marks)
            };
            assert_eq!(run(true), run(false), "uniform {uniform}");
        }
    }
}
