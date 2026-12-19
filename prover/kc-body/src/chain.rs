//! The WHIR chain's closed-form pieces (the prover's `lfm::whir_chain`): the multilinear
//! evaluation, the index `eq`s, the out-of-domain point, the shift weight and the final check.

use alloc::vec;
use alloc::vec::Vec;

use crate::KcBuild;

/// A multilinear extension's value at `point` from its `2^n` values, folding the first variable
/// first.
pub fn emit_mle_eval<B: KcBuild>(b: &mut B, values: &[B::Ext], point: &[B::Ext]) -> B::Ext {
    b.enter("emit_mle_eval");
    assert_eq!(
        values.len(),
        1usize << point.len(),
        "2^{} values",
        point.len()
    );
    let mut current: Vec<B::Ext> = values.to_vec();
    for p in point {
        let half = current.len() / 2;
        current = (0..half)
            .map(|j| {
                let gap = b.esub(current[j + half], current[j]);
                b.emul_add(*p, gap, current[j])
            })
            .collect();
    }
    b.leave("emit_mle_eval");
    current[0]
}

/// `eq(ρ, p)` for every slot `p < trees`, the most significant index bit first; each
/// complement `1 − ρ_i` formed once, at first use.
pub fn emit_eq_index<B: KcBuild>(
    b: &mut B,
    rho: &[B::Ext],
    trees: usize,
    one: B::Ext,
) -> Vec<B::Ext> {
    b.enter("emit_eq_index");
    let m = rho.len();
    let mut complement: Vec<Option<B::Ext>> = vec![None; m];
    let mut eqs = Vec::with_capacity(trees);
    for p in 0..trees {
        let mut acc: Option<B::Ext> = None;
        for (i, &r) in rho.iter().enumerate() {
            let factor = if (p >> (m - 1 - i)) & 1 == 1 {
                r
            } else {
                match complement[i] {
                    Some(c) => c,
                    None => {
                        let c = b.esub(one, r);
                        complement[i] = Some(c);
                        c
                    }
                }
            };
            acc = Some(match acc {
                None => factor,
                Some(a) => b.emul(a, factor),
            });
        }
        match acc {
            Some(a) => eqs.push(a),
            None => panic!("a run of two or more binds an index variable"),
        }
    }
    b.leave("emit_eq_index");
    eqs
}

/// `require_out_of_domain` as a refusal: `1 / (raised − 1)`.
pub fn emit_require_out_of_domain<B: KcBuild>(b: &mut B, raised: B::Ext, one: B::Ext) {
    b.enter("emit_require_out_of_domain");
    let gap = b.esub(raised, one);
    let _ = b.ediv(one, gap);
    b.leave("emit_require_out_of_domain");
}

/// A successor's out-of-domain point from one squaring chain `z0^(2^j)`, `j <= depth`: the
/// domain check on the last power, the point the first `vars`.
pub fn emit_out_of_domain_point<B: KcBuild>(
    b: &mut B,
    z0: B::Ext,
    depth: usize,
    vars: usize,
    one: B::Ext,
) -> Vec<B::Ext> {
    b.enter("emit_out_of_domain_point");
    assert!(
        vars <= depth + 1,
        "the point is a prefix of the domain's squarings"
    );
    let mut powers = Vec::with_capacity(depth + 1);
    powers.push(z0);
    for j in 0..depth {
        let squared = b.emul(powers[j], powers[j]);
        powers.push(squared);
    }
    emit_require_out_of_domain(b, powers[depth], one);
    powers.truncate(vars);
    b.leave("emit_out_of_domain_point");
    powers
}

/// The chain's last check, `final_value = claim · weight⁻¹` (inverted, never cross-multiplied).
pub fn emit_final_check<B: KcBuild>(
    b: &mut B,
    claim: B::Ext,
    weight: B::Ext,
    final_value: B::Ext,
    one: B::Ext,
) {
    b.enter("emit_final_check");
    let inv = b.ediv(one, weight);
    let required = b.emul(claim, inv);
    b.assert_eq_ext(final_value, required);
    b.leave("emit_final_check");
}

/// A round-form shift claim: its scale `γ^{j+1}`, its point (base felts) and how many variables
/// were bound when it entered.
pub type ShiftClaim<E, F> = (E, Vec<F>, usize);

/// The round form's shift claims added to `weight`: each `scale · eq(point, α_{bound..})`, the
/// point base felts, every challenge's `(1 − α, 2α − 1)` formed once from the first bound on.
pub fn emit_shift_weight<B: KcBuild>(
    b: &mut B,
    shift: &[ShiftClaim<B::Ext, B::Felt>],
    alphas: &[B::Ext],
    mut weight: B::Ext,
    one: B::Ext,
) -> B::Ext {
    b.enter("emit_shift_weight");
    let Some(first) = shift.iter().map(|(_, _, bound)| *bound).min() else {
        b.leave("emit_shift_weight");
        return weight;
    };
    let prepared: Vec<(B::Ext, B::Ext)> = alphas[first..]
        .iter()
        .map(|&alpha| {
            let low = b.esub(one, alpha);
            let slope = b.esub(alpha, low);
            (low, slope)
        })
        .collect();
    for (scale, point, bound) in shift {
        assert_eq!(
            point.len(),
            alphas.len() - bound,
            "a shift claim's point has the successor's variables"
        );
        let mut eq: Option<B::Ext> = None;
        for (i, y) in point.iter().enumerate() {
            let (low, slope) = prepared[bound - first + i];
            let y = b.felt_ext(*y);
            let factor = b.emul_add(slope, y, low);
            eq = Some(match eq {
                None => factor,
                Some(acc) => b.emul(acc, factor),
            });
        }
        let eq = match eq {
            Some(v) => v,
            None => panic!("a shift claim has a variable"),
        };
        weight = b.emul_add(*scale, eq, weight);
    }
    b.leave("emit_shift_weight");
    weight
}
