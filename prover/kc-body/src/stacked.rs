//! The stacked opening's weight (the prover's `lfm::whir_stacked`), over a decided plan.

use alloc::vec;
use alloc::vec::Vec;
use core::ops::Range;

use crate::chain::{ChainPlan, ChainProbe, ChainRoundWires, Step, emit_chain};
use crate::hint::{RoundStorage, RoundWords, hint_group_chains};
use crate::open::RootLanes;
use crate::poly::{emit_challenge_powers, emit_eq_eval};
use crate::tr::Transcript;
use crate::{Code, KcBuild};

/// One column's claim: its point (on its own cube) and its weight.
#[derive(Clone, Copy, Debug)]
pub struct ColumnClaim<'a, E> {
    pub point: &'a [E],
    pub weight: E,
}

/// A polynomial's weight, decided from its layout and from which columns share a claimed point:
/// the corner-indicator prefix tree (`parents[k]`, `k >= 1`: the depth-`k − 1` nodes whose two
/// children are formed, increasing), then the groups of columns sharing a point.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightPlan {
    pub parents: Vec<Vec<usize>>,
    pub groups: Vec<WeightGroup>,
    /// The per-bit form ([`emit_weight_per_bit`], the 160-bit suite's) in place of the tree.
    pub per_bit: bool,
}

/// Columns sharing one claimed point: the leader's column and prefix length (its `eq` reads the
/// point against the stacked point past the prefix), then every member's column, its depth and
/// its node index in the tree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightGroup {
    pub leader: usize,
    pub prefix: usize,
    pub members: Vec<(usize, usize, usize)>,
}

/// `Σ_groups eq(point, at[prefix..]) · Σ_members indicator · weight`; no column of the
/// polynomial (`None`) is one pooled zero.
pub fn emit_weight_at<B: KcBuild>(
    b: &mut B,
    plan: Option<&WeightPlan>,
    claims: &[ColumnClaim<'_, B::Ext>],
    at: &[B::Ext],
) -> B::Ext {
    b.enter("emit_weight_at");
    let Some(plan) = plan else {
        let zero = b.ext_code(Code::Zero);
        b.leave("emit_weight_at");
        return zero;
    };
    if plan.per_bit {
        let out = emit_weight_per_bit(b, plan, claims, at);
        b.leave("emit_weight_at");
        return out;
    }
    let one = b.ext_code(Code::One);
    let parents = &plan.parents;
    // `nodes[k]`: the formed depth-`k` nodes as (index, value), in increasing index order.
    let mut nodes: Vec<Vec<(usize, B::Ext)>> = Vec::with_capacity(parents.len());
    nodes.push(vec![(0, one)]);
    for k in 1..parents.len() {
        b.enter("weight_not_at");
        let not_at = b.esub(one, at[k - 1]);
        b.leave("weight_not_at");
        let above = &nodes[k - 1];
        let mut level = Vec::with_capacity(2 * parents[k].len());
        let mut at_above = 0usize;
        for &parent in &parents[k] {
            b.enter("weight_pair");
            while above[at_above].0 != parent {
                at_above += 1;
            }
            let value = above[at_above].1;
            let low = b.emul(value, not_at);
            let high = b.esub(value, low);
            level.push((2 * parent, low));
            level.push((2 * parent + 1, high));
            b.leave("weight_pair");
        }
        nodes.push(level);
    }
    let node = |depth: usize, index: usize| -> B::Ext {
        let level = &nodes[depth];
        match level.binary_search_by_key(&index, |&(i, _)| i) {
            Ok(at) => level[at].1,
            Err(_) => panic!("every column's prefix is a formed node"),
        }
    };
    let mut total: Option<B::Ext> = None;
    for group in &plan.groups {
        b.enter("weight_group");
        let eq_low = crate::poly::emit_eq_eval(b, claims[group.leader].point, &at[group.prefix..]);
        let mut inner: Option<B::Ext> = None;
        for &(column, depth, index) in &group.members {
            b.enter("weight_column");
            let indicator = node(depth, index);
            let weight = claims[column].weight;
            inner = Some(match inner {
                None => b.emul(indicator, weight),
                Some(acc) => b.emul_add(indicator, weight, acc),
            });
            b.leave("weight_column");
        }
        let inner = match inner {
            Some(v) => v,
            None => panic!("a group holds at least one column"),
        };
        total = Some(match total {
            None => b.emul(eq_low, inner),
            Some(acc) => b.emul_add(eq_low, inner, acc),
        });
        b.leave("weight_group");
    }
    let out = match total {
        Some(v) => v,
        None => panic!("a non-empty polynomial has at least one group"),
    };
    b.leave("emit_weight_at");
    out
}

/// A member's prefix bit at `position` (`< depth`): its node index's bits, the first position the
/// most significant (`StackedPlacement::prefix_bits`).
fn prefix_bit(depth: usize, index: usize, position: usize) -> bool {
    (index >> (depth - 1 - position)) & 1 == 1
}

/// The per-bit form of [`emit_weight_at`] (the 160-bit suite's): each shared `1 − at_j` up front in
/// position order (a position any member reads as a zero bit), then per group its `eq` and per
/// member the product over its prefix bits (`at_j` or `1 − at_j`; the pooled one for a column
/// filling the stack) times its weight. Same value as the tree.
fn emit_weight_per_bit<B: KcBuild>(
    b: &mut B,
    plan: &WeightPlan,
    claims: &[ColumnClaim<'_, B::Ext>],
    at: &[B::Ext],
) -> B::Ext {
    let one = b.ext_code(Code::One);
    let mut reads_a_zero = vec![false; at.len()];
    for &(_, depth, index) in plan.groups.iter().flat_map(|g| &g.members) {
        for (position, zero) in reads_a_zero.iter_mut().enumerate().take(depth) {
            *zero |= !prefix_bit(depth, index, position);
        }
    }
    let mut not_at: Vec<Option<B::Ext>> = vec![None; at.len()];
    for (position, slot) in not_at.iter_mut().enumerate() {
        if reads_a_zero[position] {
            b.enter("weight_not_at");
            *slot = Some(b.esub(one, at[position]));
            b.leave("weight_not_at");
        }
    }
    let mut total: Option<B::Ext> = None;
    for group in &plan.groups {
        b.enter("weight_group");
        let eq_low = crate::poly::emit_eq_eval(b, claims[group.leader].point, &at[group.prefix..]);
        let mut inner: Option<B::Ext> = None;
        for &(column, depth, index) in &group.members {
            b.enter("weight_column");
            let mut indicator: Option<B::Ext> = None;
            for position in 0..depth {
                let factor = if prefix_bit(depth, index, position) {
                    at[position]
                } else {
                    match not_at[position] {
                        Some(f) => f,
                        None => panic!("a zero bit's complement is formed up front"),
                    }
                };
                indicator = Some(match indicator {
                    None => factor,
                    Some(acc) => b.emul(acc, factor),
                });
            }
            let indicator = indicator.unwrap_or(one);
            let weight = claims[column].weight;
            inner = Some(match inner {
                None => b.emul(indicator, weight),
                Some(acc) => b.emul_add(indicator, weight, acc),
            });
            b.leave("weight_column");
        }
        let inner = match inner {
            Some(v) => v,
            None => panic!("a group holds at least one column"),
        };
        total = Some(match total {
            None => b.emul(eq_low, inner),
            Some(acc) => b.emul_add(eq_low, inner, acc),
        });
        b.leave("weight_group");
    }
    match total {
        Some(v) => v,
        None => panic!("a non-empty polynomial has at least one group"),
    }
}

/// One chain of a stacked opening, as wires: its rounds, its round-0 trees' roots (the group's
/// absorbed roots, a node a tree), and the value it folds down to.
pub struct StackedChain<'a, B: KcBuild> {
    pub rounds: &'a [ChainRoundWires<'a, B>],
    pub roots: &'a [B::Cell],
    pub final_value: B::Ext,
}

/// One run of a stacked opening: its polynomials and its chain's plan. A run of two or more also
/// names round 0's data rounds before the index and the index's variables `(k0, m)`.
pub struct RunPlan<L> {
    pub polys: Range<usize>,
    pub chain: ChainPlan<L>,
    pub index_at: (usize, usize),
}

/// A stacked opening's plan: the runs (the host's chain split), each polynomial's columns and
/// weight plan, and the stack's variables.
pub struct StackedPlan<L> {
    pub runs: Vec<RunPlan<L>>,
    pub columns: Vec<Vec<usize>>,
    pub weights: Vec<Option<WeightPlan>>,
    pub n_stack: usize,
}

/// The commitment-time answers: their point and one answer a polynomial.
pub type OodAnswers<'a, E> = (&'a [E], &'a [E]);

/// The answers with each polynomial's scale `γ'^(i+1)`.
type Scaled<'a, E> = (&'a [E], &'a [E], Vec<E>);

/// A stacked opening's chains (the prover's `emit_stacked_verify_chains`): absorb every column
/// value, draw `γ`, batch each run's columns with its powers (and the answers with `γ'` powers,
/// drawn after), then each run's chain. Returns `γ`.
#[allow(clippy::too_many_arguments)]
pub fn emit_stacked_chains<B: KcBuild, T: Transcript<B>, P: ChainProbe<B>>(
    b: &mut B,
    t: &mut T,
    probe: &mut P,
    plan: &StackedPlan<B::LitFelt>,
    chains: &[StackedChain<'_, B>],
    points: &[&[B::Ext]],
    values: &[B::Ext],
    ood: Option<OodAnswers<'_, B::Ext>>,
) -> B::Ext {
    assert_eq!(points.len(), values.len(), "one claimed point per column");
    assert_eq!(
        chains.len(),
        plan.runs.len(),
        "one chain per run of the verifier's split"
    );
    for value in values {
        b.enter("gamma_value_absorb");
        t.absorb_ext(b, *value);
        b.leave("gamma_value_absorb");
    }
    let gamma = t.sample_ext(b);
    let weights = emit_challenge_powers(b, gamma, values.len());
    let claims: Vec<ColumnClaim<'_, B::Ext>> = weights
        .iter()
        .zip(points)
        .map(|(&weight, &point)| ColumnClaim { point, weight })
        .collect();
    let ood: Option<Scaled<'_, B::Ext>> = ood.map(|(point, answers)| {
        assert_eq!(
            answers.len(),
            plan.columns.len(),
            "one answer per stacked polynomial"
        );
        assert_eq!(point.len(), plan.n_stack, "the point spans the stack");
        let gamma = t.sample_ext(b);
        let mut scales = emit_challenge_powers(b, gamma, plan.columns.len() + 1);
        scales.remove(0);
        (point, answers, scales)
    });
    for (chain, run) in chains.iter().zip(&plan.runs) {
        b.enter("gamma_run");
        probe.step(
            b,
            Step::Chain {
                poly: run.polys.start,
            },
        );
        let nw = B::HASH.node_words();
        assert_eq!(
            chain.roots.len(),
            nw * run.chain.rounds[0].trees,
            "one root per round-0 tree of the run, a node each"
        );
        let roots: Vec<RootLanes<B::Felt>> = chain
            .roots
            .chunks(nw)
            .map(|w| {
                b.enter("gamma_root_unpack");
                let lanes: RootLanes<B::Felt> = w.iter().map(|c| b.unpack(*c)).collect();
                b.leave("gamma_root_unpack");
                lanes
            })
            .collect();
        let mut claimed = emit_claimed(b, plan, run.polys.clone(), values, &weights);
        if let Some((_, answers, scales)) = &ood {
            for i in run.polys.clone() {
                b.enter("gamma_ood_add");
                claimed = b.emul_add(scales[i], answers[i], claimed);
                b.leave("gamma_ood_add");
            }
        }
        emit_one_run(
            b,
            t,
            probe,
            plan,
            run,
            chain,
            &roots,
            claimed,
            &claims,
            ood.as_ref(),
        );
        b.leave("gamma_run");
    }
    gamma
}

/// A run's columns batched with one sequence of `γ` powers (a multiply for the first column too:
/// a later run need not start at `γ⁰`); no column is one pooled zero.
fn emit_claimed<B: KcBuild, L>(
    b: &mut B,
    plan: &StackedPlan<L>,
    run: Range<usize>,
    values: &[B::Ext],
    weights: &[B::Ext],
) -> B::Ext {
    b.enter("emit_claimed");
    let mut claimed: Option<B::Ext> = None;
    for column in run.flat_map(|poly| plan.columns[poly].iter().copied()) {
        b.enter("claimed_term");
        claimed = Some(match claimed {
            None => b.emul(weights[column], values[column]),
            Some(acc) => b.emul_add(weights[column], values[column], acc),
        });
        b.leave("claimed_term");
    }
    let claimed = match claimed {
        Some(c) => c,
        None => b.ext_code(Code::Zero),
    };
    b.leave("emit_claimed");
    claimed
}

/// Polynomial `poly`'s weight at `at` (the stacked cube).
fn poly_weight<B: KcBuild, L>(
    b: &mut B,
    plan: &StackedPlan<L>,
    poly: usize,
    claims: &[ColumnClaim<'_, B::Ext>],
    at: &[B::Ext],
) -> B::Ext {
    assert_eq!(
        at.len(),
        plan.n_stack,
        "the weight is evaluated on the stacked cube"
    );
    emit_weight_at(b, plan.weights[poly].as_ref(), claims, at)
}

/// One run's chain: a weighted chain for one polynomial, a grouped one for two or more (its
/// weight each polynomial's at the data coordinates, by round 0's index `eq`s).
#[allow(clippy::too_many_arguments)]
fn emit_one_run<B: KcBuild, T: Transcript<B>, P: ChainProbe<B>>(
    b: &mut B,
    t: &mut T,
    probe: &mut P,
    plan: &StackedPlan<B::LitFelt>,
    run: &RunPlan<B::LitFelt>,
    chain: &StackedChain<'_, B>,
    roots: &[RootLanes<B::Felt>],
    claimed: B::Ext,
    claims: &[ColumnClaim<'_, B::Ext>],
    ood: Option<&Scaled<'_, B::Ext>>,
) {
    b.enter("emit_one_run");
    if run.polys.len() == 1 {
        let i = run.polys.start;
        b.enter("emit_verify_weighted");
        emit_chain(
            b,
            t,
            probe,
            &run.chain,
            chain.rounds,
            roots,
            chain.final_value,
            claimed,
            |b, at, _| {
                let weight = poly_weight(b, plan, i, claims, at);
                match ood {
                    Some((point, _, scales)) => {
                        let eq = emit_eq_eval(b, point, at);
                        b.emul_add(scales[i], eq, weight)
                    }
                    None => weight,
                }
            },
        );
        b.leave("emit_verify_weighted");
        b.leave("emit_one_run");
        return;
    }
    b.enter("emit_verify_grouped");
    let (k0, m) = run.index_at;
    emit_chain(
        b,
        t,
        probe,
        &run.chain,
        chain.rounds,
        roots,
        chain.final_value,
        claimed,
        |b, at, eqs| {
            let data: Vec<B::Ext> = at[..k0].iter().chain(&at[k0 + m..]).copied().collect();
            let mut total: Option<B::Ext> = None;
            for (eq, poly) in eqs.iter().zip(run.polys.clone()) {
                let weight = poly_weight(b, plan, poly, claims, &data);
                total = Some(match total {
                    None => b.emul(*eq, weight),
                    Some(acc) => b.emul_add(*eq, weight, acc),
                });
            }
            let mut total = total.expect("a run of two or more");
            if let Some((point, _, scales)) = ood {
                let eq = emit_eq_eval(b, point, &data);
                let mut scale: Option<B::Ext> = None;
                for (index, poly) in eqs.iter().zip(run.polys.clone()) {
                    scale = Some(match scale {
                        None => b.emul(*index, scales[poly]),
                        Some(acc) => b.emul_add(*index, scales[poly], acc),
                    });
                }
                let scale = scale.expect("a run of two or more");
                total = b.emul_add(scale, eq, total);
            }
            total
        },
    );
    b.leave("emit_verify_grouped");
    b.leave("emit_one_run");
}

/// One commitment group of a walk: its stacked opening's plan, its chains, and its answers.
pub struct WalkGroup<'a, B: KcBuild> {
    pub plan: StackedPlan<B::LitFelt>,
    pub chains: &'a [StackedChain<'a, B>],
    pub ood: Option<OodAnswers<'a, B::Ext>>,
}

/// The commitment-group walk (the prover's `emit_group_walk_chains`): each group's stacked
/// opening over its tables' columns, `sizes[k]` tables a group, a table's columns `widths[t]`
/// (its points and values in table order). Each group's `γ`.
#[allow(clippy::too_many_arguments)]
pub fn emit_group_walk<B: KcBuild, T: Transcript<B>, P: ChainProbe<B>>(
    b: &mut B,
    t: &mut T,
    probe: &mut P,
    groups: &[WalkGroup<'_, B>],
    sizes: &[usize],
    widths: &[usize],
    points: &[&[B::Ext]],
    values: &[B::Ext],
) -> Vec<B::Ext> {
    b.enter("emit_group_walk_chains_gamma");
    assert_eq!(groups.len(), sizes.len(), "one size per commitment group");
    assert_eq!(
        sizes.iter().sum::<usize>(),
        widths.len(),
        "the groups' sizes must cover every table exactly once"
    );
    let mut statement_at = 0usize;
    let mut column_at = 0usize;
    let mut gammas = Vec::with_capacity(groups.len());
    for (group, &size) in groups.iter().zip(sizes) {
        b.enter("gamma_group");
        let width: usize = widths[statement_at..statement_at + size].iter().sum();
        gammas.push(emit_stacked_chains(
            b,
            t,
            probe,
            &group.plan,
            group.chains,
            &points[column_at..column_at + width],
            &values[column_at..column_at + width],
            group.ood,
        ));
        statement_at += size;
        column_at += width;
        b.leave("gamma_group");
    }
    b.leave("emit_group_walk_chains_gamma");
    gammas
}

/// A block group's opening plan: each chain run's arena layout and its slice of the group's root
/// cells, and the group's stacked opening.
pub struct OpeningPlan<L> {
    pub runs: Vec<Vec<RoundWords>>,
    pub run_roots: Vec<Range<usize>>,
    pub stacked: StackedPlan<L>,
}

/// A block group's opening after its commit-time point (the prover's `emit_leaf_group_inner`
/// tail): its chains hinted at `at` (per run its final value, then its rounds), each run against
/// its slice of `roots`, then [`emit_group_walk`] over the walk's column claims (`widths`,
/// `points` and `values` in table order) with the group's commit-time `point` and `answers`.
/// The group's `γ`.
#[allow(clippy::too_many_arguments)]
pub fn emit_group_opening<B: KcBuild, T: Transcript<B>, P: ChainProbe<B>>(
    b: &mut B,
    t: &mut T,
    at: &mut B::Cursor,
    probe: &mut P,
    plan: OpeningPlan<B::LitFelt>,
    roots: &[B::Cell],
    ood: OodAnswers<'_, B::Ext>,
    widths: &[usize],
    points: &[Vec<B::Ext>],
    values: &[B::Ext],
) -> B::Ext {
    assert_eq!(
        plan.runs.len(),
        plan.run_roots.len(),
        "a root range per run"
    );
    assert_eq!(points.len(), widths.len(), "a point per table");
    let (finals, storage) = hint_group_chains(b, at, &plan.runs);
    let openings: Vec<_> = storage.iter().map(RoundStorage::openings).collect();
    let rounds: Vec<Vec<ChainRoundWires<'_, B>>> = storage
        .iter()
        .zip(&openings)
        .map(|(chain, (current, next))| chain.wires(current, next))
        .collect();
    let chains: Vec<StackedChain<'_, B>> = plan
        .run_roots
        .iter()
        .zip(&rounds)
        .zip(&finals)
        .map(|((at, rounds), &final_value)| StackedChain {
            rounds,
            roots: &roots[at.clone()],
            final_value,
        })
        .collect();
    let column_points: Vec<&[B::Ext]> = points
        .iter()
        .zip(widths)
        .flat_map(|(point, &width)| core::iter::repeat_n(point.as_slice(), width))
        .collect();
    let gammas = emit_group_walk(
        b,
        t,
        probe,
        &[WalkGroup {
            plan: plan.stacked,
            chains: &chains,
            ood: Some(ood),
        }],
        &[widths.len()],
        widths,
        &column_points,
        values,
    );
    gammas[0]
}
