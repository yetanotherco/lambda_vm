//! Emit `stacked_eval::verify`. Absorb column values before drawing their batching challenge, then
//! pass the stacked weight into each opening chain.
//!
//! ```text
//!     Σ_c  w_c · eq(corner_c, high) · eq(point_c, low)
//! ```
//!
//! The corner is the column's constant prefix; the claim point supplies the low-coordinate
//! equality. Keep one transcript across the chains.
#![allow(
    clippy::needless_range_loop,
    reason = "index loops mirror the spec and walk several arrays"
)]

use multilinear::stacking::StackedLayout;
use multilinear::whir::Domain;

use crate::tables::types::{FEE, GoldilocksField};

use super::builder::{Ext, LfmBuilder};
use super::edsl::WrapDigest;
use super::instr::Addr;
use super::whir_chain::{
    ChainShape, chain_grind_perms, chain_opening_perms, chain_shape_rows, chain_sponge,
    emit_verify_grouped, emit_verify_weighted,
};
use super::whir_open::RootLanes;
use super::whir_poly::{
    challenge_powers_rows, emit_challenge_powers, emit_eq_eval, eq_eval_rows_again,
};

/// Use the same commit-time point, powers and answer cells as the roots block. Separate answer
/// hints would let the weighted opening settle a different claim from the transcript.
#[derive(Clone, Copy)]
pub struct OodWires<'a> {
    pub point: &'a [Ext],
    pub answers: &'a [Ext],
}
use super::whir_transcript::{
    COORDINATES_PER_EXT, SpongeEntry, SpongeSchedule, WhirTranscript, absorb_unpack_rows,
    sample_ext_rows,
};

/// Use the caller's shared `γ` powers as column weights. They must come from the challenge drawn
/// after the column-value absorbs.
pub type ColumnClaim<'a> = kc_body::stacked::ColumnClaim<'a, Ext>;

/// INSTRUCTIONS [`emit_weight_at`] emits for one stacked polynomial, given
/// which columns share a claimed point.
///
/// `group_of[column]` names that point: one table's sumcheck leaves every one
/// of its columns at the same point (`stacked_eval.rs:185-188`), so in a real
/// epoch this is the table index and the group is a table's columns inside this
/// polynomial.
///
/// The three terms, each by its shape:
/// - one `Sub` per prefix position that ANY of the polynomial's columns reads as
///   a zero bit — `1 − at_j` depends on the position alone, so it is emitted
///   once and shared;
/// - per distinct claimed point, one `eq` over that group's columns' own
///   variables plus one `MulAdd` to join the group into the running total;
/// - per column, `p − 1` products for its prefix indicator plus one `MulAdd`
///   for its weighted fold, where `p = n_stack − num_vars`; a column that fills
///   the whole stack has no indicator and pays only the fold, hence `max(p, 1)`.
///
/// An empty polynomial is one interned zero.
pub fn weight_at_rows(layout: &StackedLayout, poly: usize, group_of: &[usize]) -> usize {
    let placements = layout.placements();
    let columns: Vec<usize> = (0..placements.len())
        .filter(|&column| placements[column].poly == poly)
        .collect();
    if columns.is_empty() {
        return 1;
    }

    // The prefix tree: per depth one `1 − at_j`, per formed parent two rows.
    #[cfg(not(feature = "blake2b-320"))]
    let tree_rows: usize = weight_tree_parents(layout, &columns)
        .iter()
        .skip(1)
        .map(|parents| 1 + 2 * parents.len())
        .sum();
    // 160 bits ([`emit_weight_per_bit`]): the per-bit form, one shared `1 − at_j` per position any column reads as a zero
    // bit, then `max(p, 1)` rows per column (its `p − 1` products and its fold).
    #[cfg(feature = "blake2b-320")]
    let tree_rows: usize = {
        let mut reads_a_zero = vec![false; layout.n_stack()];
        for &column in &columns {
            for (position, bit) in placements[column].prefix_bits().iter().enumerate() {
                if !bit {
                    reads_a_zero[position] = true;
                }
            }
        }
        let shared_subs = reads_a_zero.iter().filter(|seen| **seen).count();
        let products: usize = columns
            .iter()
            .map(|&column| prefix_len(layout, column).max(1) - 1)
            .sum();
        shared_subs + products
    };

    let mut seen_groups: Vec<usize> = Vec::new();
    let mut group_rows = 0;
    for &column in &columns {
        if !seen_groups.contains(&group_of[column]) {
            seen_groups.push(group_of[column]);
            group_rows += eq_eval_rows_again(placements[column].num_vars) + 1;
        }
    }

    // One fold per column: its indicator is a tree node (or the interned `1`).
    tree_rows + group_rows + columns.len()
}

/// The prefix tree of a polynomial's corner indicators: entry `k` (for `k >= 1`) lists, in
/// increasing order, the depth-`k − 1` nodes whose two depth-`k` children are formed. A node at
/// depth `k` is the integer of a column's first `k` prefix bits (most significant first); its value
/// is the product of `at_j` or `1 − at_j` over those bits, so a column's corner indicator is the
/// node of its whole prefix. Entry 0 is empty (the root is the interned `1`).
fn weight_tree_parents(layout: &StackedLayout, columns: &[usize]) -> Vec<Vec<usize>> {
    let placements = layout.placements();
    let depth = columns
        .iter()
        .map(|&column| prefix_len(layout, column))
        .max()
        .unwrap_or(0);
    let mut parents: Vec<Vec<usize>> = vec![Vec::new(); depth + 1];
    for &column in columns {
        let prefix = prefix_len(layout, column);
        let index = placements[column].offset >> placements[column].num_vars;
        for (k, level) in parents.iter_mut().enumerate().take(prefix + 1).skip(1) {
            let parent = index >> (prefix - k + 1);
            // Columns placed side by side repeat their parents back to back.
            if level.last() != Some(&parent) {
                level.push(parent);
            }
        }
    }
    for level in &mut parents {
        level.sort_unstable();
        level.dedup();
    }
    parents
}

/// `LFM_CONST` rows the leg interns, once per program: the `1`, which both
/// `eq` and a full-height column's empty indicator reach for.
pub const fn weight_at_consts() -> usize {
    1
}

/// Form each constant corner indicator from `at_j` or `1 − at_j`. Share complements by position and
/// share the low equality by identical claim-point wires. Sum weighted indicators before
/// multiplying by the group's common low equality.
pub fn emit_weight_at(
    b: &mut LfmBuilder,
    layout: &StackedLayout,
    poly: usize,
    claims: &[ColumnClaim<'_>],
    at: &[Ext],
) -> Ext {
    assert_eq!(
        at.len(),
        layout.n_stack(),
        "the weight is evaluated on the stacked cube"
    );
    assert_eq!(
        claims.len(),
        layout.placements().len(),
        "one claim per column of the layout"
    );
    let plan = weight_plan(layout, poly, |column| claims[column].point);
    #[cfg(feature = "blake2b-320")]
    if let Some(plan) = &plan {
        return emit_weight_per_bit(b, layout, plan, claims, at);
    }
    kc_body::stacked::emit_weight_at(b, plan.as_ref(), claims, at)
}

/// [`emit_weight_at`]'s plan ([`kc_body::stacked::WeightPlan`]): the polynomial's columns, the
/// corner-indicator tree over them, and the columns grouped by their claimed point's wires (the
/// key is the point's addresses, in order). `None` when the polynomial has no column.
fn weight_plan<'a>(
    layout: &StackedLayout,
    poly: usize,
    point_of: impl Fn(usize) -> &'a [Ext],
) -> Option<kc_body::stacked::WeightPlan> {
    weight_plan_by(
        layout,
        poly,
        |column| {
            point_of(column)
                .iter()
                .map(Ext::addr)
                .collect::<Vec<Addr>>()
        },
        |column| point_of(column).len(),
    )
}

/// Which claimed point a block group's column is opened at, from the shapes and the argue's plan
/// alone ([`point_keys`]): an unshifted table's columns at the constraint point's first `num_vars`
/// variables (ONE point per height: the same wires), a shifted table's at its own reduction's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PointKey {
    Prefix(usize),
    Own(usize),
}

/// Each column's [`PointKey`] and its point's variables, in table order: table `t` holds
/// `columns[t]` columns at 2^`vars[t]` rows, `shifted[t]` when its claims are reduced.
pub(crate) fn point_keys(
    shifted: &[bool],
    vars: &[usize],
    columns: &[usize],
) -> (Vec<PointKey>, Vec<usize>) {
    assert_eq!(shifted.len(), vars.len(), "a height per table");
    assert_eq!(shifted.len(), columns.len(), "a width per table");
    let mut keys = Vec::new();
    let mut column_vars = Vec::new();
    for (t, ((&shift, &v), &width)) in shifted.iter().zip(vars).zip(columns).enumerate() {
        let key = if shift {
            PointKey::Own(t)
        } else {
            PointKey::Prefix(v)
        };
        keys.extend(std::iter::repeat_n(key, width));
        column_vars.extend(std::iter::repeat_n(v, width));
    }
    (keys, column_vars)
}

/// [`stacked_plan`] with the columns grouped by their [`PointKey`]s (`keys`, `vars`: per column),
/// a function of the shapes, so the plan exists before the walk that claims the points.
pub(crate) fn stacked_plan_keyed(
    b: &LfmBuilder,
    layout: &StackedLayout,
    shape: &ChainShape,
    domain: &Domain<GoldilocksField>,
    keys: &[PointKey],
    vars: &[usize],
) -> kc_body::stacked::StackedPlan<crate::tables::types::FE> {
    assert_eq!(
        keys.len(),
        layout.placements().len(),
        "a point key per column of the layout"
    );
    assert_eq!(keys.len(), vars.len(), "a point size per column");
    stacked_plan_with(b, layout, shape, domain, |poly| {
        weight_plan_by(layout, poly, |column| keys[column], |column| vars[column])
    })
}

/// `columns` grouped by equal keys, in first-seen order (each group in column order).
fn group_columns<K: PartialEq>(columns: &[usize], key_of: impl Fn(usize) -> K) -> Vec<Vec<usize>> {
    let mut groups: Vec<(K, Vec<usize>)> = Vec::new();
    for &column in columns {
        let key = key_of(column);
        match groups.iter_mut().find(|(seen, _)| *seen == key) {
            Some((_, members)) => members.push(column),
            None => groups.push((key, vec![column])),
        }
    }
    groups.into_iter().map(|(_, members)| members).collect()
}

/// The point keys' derivation checked at emission against the walk's claimed `points` (one per
/// column): two columns' keys are equal exactly when their points are the same wires, and each
/// column's point has `vars` variables. Then every polynomial's columns group by key as they do by
/// the points' wires (the grouping [`weight_plan`] reads). One pass over the columns, against one
/// representative point per key. A mismatch refuses the emission.
pub(crate) fn assert_point_keys(
    layout: &StackedLayout,
    keys: &[PointKey],
    vars: &[usize],
    points: &[&[Ext]],
) {
    assert_eq!(keys.len(), points.len(), "a point key per claimed column");
    assert_eq!(
        keys.len(),
        layout.placements().len(),
        "a point key per column of the layout"
    );
    let same = |a: &[Ext], b: &[Ext]| {
        a.len() == b.len()
            && (std::ptr::eq(a, b) || a.iter().zip(b).all(|(x, y)| x.addr() == y.addr()))
    };
    let mut reps: Vec<(PointKey, &[Ext])> = Vec::new();
    for (column, (&key, &point)) in keys.iter().zip(points).enumerate() {
        assert_eq!(
            point.len(),
            vars[column],
            "column {column}: its point's size"
        );
        match reps.iter().find(|(seen, _)| *seen == key) {
            Some(&(_, rep)) => assert!(
                same(rep, point),
                "column {column}: its key is shared with a point of other wires"
            ),
            None => {
                assert!(
                    reps.iter().all(|&(_, rep)| !same(rep, point)),
                    "column {column}: its point's wires carry another key"
                );
                reps.push((key, point));
            }
        }
    }
}

/// [`weight_plan`] over any point key: columns with equal keys share one claimed point.
fn weight_plan_by<K: PartialEq>(
    layout: &StackedLayout,
    poly: usize,
    key_of: impl Fn(usize) -> K,
    vars_of: impl Fn(usize) -> usize,
) -> Option<kc_body::stacked::WeightPlan> {
    let placements = layout.placements();
    let columns: Vec<usize> = (0..placements.len())
        .filter(|&column| placements[column].poly == poly)
        .collect();
    if columns.is_empty() {
        return None;
    }
    let groups = group_columns(&columns, key_of)
        .into_iter()
        .map(|members| {
            let leader = members[0];
            assert_eq!(
                vars_of(leader),
                placements[leader].num_vars,
                "a column is claimed on its own cube"
            );
            let members = members
                .into_iter()
                .map(|column| {
                    let depth = prefix_len(layout, column);
                    if depth == 0 {
                        super::builder::census_hook::note(|| {
                            format!(
                                "weight fill: column {column} of {} (poly {poly} of {}), n_stack {}, columns in this poly {}",
                                placements.len(),
                                layout.num_polys(),
                                placements[column].n_stack,
                                columns.len()
                            )
                        });
                    }
                    (
                        column,
                        depth,
                        placements[column].offset >> placements[column].num_vars,
                    )
                })
                .collect();
            kc_body::stacked::WeightGroup {
                leader,
                prefix: prefix_len(layout, leader),
                members,
            }
        })
        .collect();
    Some(kc_body::stacked::WeightPlan {
        parents: weight_tree_parents(layout, &columns),
        groups,
        // The 160-bit suite's form ([`emit_weight_per_bit`]).
        per_bit: cfg!(feature = "blake2b-320"),
    })
}

/// The 160-bit suite's form of [`kc_body::stacked::emit_weight_at`]: every column's corner indicator
/// as the product over its prefix bits, with each shared `1 − at_j` emitted up front in position
/// order, so a column's body is its `p − 1` products and its fold. Same field value as the prefix
/// tree; more rows, but the 160-bit level-1 packing is cheaper.
#[cfg(feature = "blake2b-320")]
fn emit_weight_per_bit(
    b: &mut LfmBuilder,
    layout: &StackedLayout,
    plan: &kc_body::stacked::WeightPlan,
    claims: &[ColumnClaim<'_>],
    at: &[Ext],
) -> Ext {
    use super::builder::census_hook::Scope;
    let _cs = Scope::new("emit_weight_at");
    let placements = layout.placements();
    let one = b.ext_const(&FEE::one());
    let mut reads_a_zero = vec![false; at.len()];
    for &(column, _, _) in plan.groups.iter().flat_map(|group| &group.members) {
        for (position, bit) in placements[column].prefix_bits().iter().enumerate() {
            reads_a_zero[position] |= !bit;
        }
    }
    let mut not_at: Vec<Option<Ext>> = vec![None; at.len()];
    for (position, slot) in not_at.iter_mut().enumerate() {
        if reads_a_zero[position] {
            let _s = Scope::new("weight_not_at");
            *slot = Some(b.esub(one, at[position]));
        }
    }
    let mut total: Option<Ext> = None;
    for group in &plan.groups {
        let _s = Scope::new("weight_group");
        let eq_low = emit_eq_eval(b, claims[group.leader].point, &at[group.prefix..]);
        let mut inner: Option<Ext> = None;
        for &(column, _, _) in &group.members {
            let _s = Scope::new("weight_column");
            let mut indicator: Option<Ext> = None;
            for (position, bit) in placements[column].prefix_bits().iter().enumerate() {
                let factor = if *bit {
                    at[position]
                } else {
                    not_at[position].expect("a zero bit's complement is formed up front")
                };
                indicator = Some(match indicator {
                    None => factor,
                    Some(acc) => b.emul(acc, factor),
                });
            }
            // A column filling the whole stack has an empty indicator: the interned `1`.
            let indicator = indicator.unwrap_or(one);
            let weight = claims[column].weight;
            inner = Some(match inner {
                None => b.emul(indicator, weight),
                Some(acc) => b.emul_add(indicator, weight, acc),
            });
        }
        let inner = inner.expect("a group holds at least one column");
        total = Some(match total {
            None => b.emul(eq_low, inner),
            Some(acc) => b.emul_add(eq_low, inner, acc),
        });
    }
    total.expect("a non-empty polynomial has at least one group")
}

/// How many high variables of the stack a column's prefix selects.
fn prefix_len(layout: &StackedLayout, column: usize) -> usize {
    let place = &layout.placements()[column];
    place.n_stack - place.num_vars
}

/// The columns one stacked polynomial holds — `columns_in`
/// (`stacked_eval.rs:200-206`), which is private to the multilinear crate and
/// is exactly this filter over the public `placements()`.
fn columns_of(layout: &StackedLayout, poly: usize) -> Vec<usize> {
    let placements = layout.placements();
    (0..placements.len())
        .filter(|&column| placements[column].poly == poly)
        .collect()
}

/// One chain of a stacked opening, as wires: per polynomial under
/// [`multilinear::whir_chain::GroupFold::PerPoly`], or per run of
/// [`ChainShape::chains`] under `Indexed` (D-ONECHAIN).
pub type StackedChainWires<'a> = kc_body::stacked::StackedChain<'a, LfmBuilder>;

/// Batch the run's columns with one sequence of `γ` powers. Count a multiply for the first column
/// too: its weight is a wire, and a later run need not start at `γ⁰`.
fn emit_claimed(
    b: &mut LfmBuilder,
    layout: &StackedLayout,
    run: std::ops::Range<usize>,
    values: &[Ext],
    weights: &[Ext],
) -> Ext {
    let _cs = super::builder::census_hook::Scope::new("emit_claimed");
    let mut claimed: Option<Ext> = None;
    for column in run.flat_map(|poly| columns_of(layout, poly)) {
        let _s = super::builder::census_hook::Scope::new("claimed_term");
        claimed = Some(match claimed {
            None => b.emul(weights[column], values[column]),
            Some(acc) => b.emul_add(weights[column], values[column], acc),
        });
    }
    claimed.unwrap_or_else(|| b.ext_const(&FEE::zero()))
}

/// Follow the host's `stacked_eval::index_chains`. A singleton uses [`emit_verify_weighted`]. A
/// grouped run uses [`emit_verify_grouped`] with the batched claim and slot-weighted sum of its
/// polynomial weights, evaluated at the data coordinates.
///
/// Commit-time answers add a challenge `γ'` after the batching draw. Weight each answer and its
/// point equality by `γ'^(i+1)` at polynomial slot `i`.
///
/// Absorb all column values before drawing `γ` so the claims cannot adapt to the batching
/// challenge. Pass the same transcript from that draw through every chain. Give each column its
/// claim-point wires so [`emit_weight_at`] can share equality factors. Returns `γ` for the host
/// replay comparison.
#[allow(clippy::too_many_arguments)]
pub fn emit_stacked_verify_chains(
    b: &mut LfmBuilder,
    transcript: &mut WhirTranscript,
    layout: &StackedLayout,
    chains: &[StackedChainWires<'_>],
    points: &[&[Ext]],
    values: &[Ext],
    ood: Option<OodWires<'_>>,
    shape: &ChainShape,
    domain: &Domain<GoldilocksField>,
) -> Ext {
    let _cs = super::builder::census_hook::Scope::new("emit_stacked_verify_chains");
    emit_stacked_verify_chains_gamma(
        b, transcript, layout, chains, points, values, ood, shape, domain, None, None, None,
    )
}

/// [`emit_stacked_verify_chains`]; with `gamma` given (route 2's replacing mode) the column values
/// are NOT absorbed here and `γ` is not drawn: the caller's carried absorb did both on
/// `transcript` (the same bytes, the same draw), and the chains run from there. With `after_gamma`
/// (route 2's differential, a drawn `γ`) a clone of the transcript right after the `γ` draw is
/// left there: the caller's checkpoints beyond `γ` (`γ′`, a next append) start from it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_stacked_verify_chains_gamma(
    b: &mut LfmBuilder,
    transcript: &mut WhirTranscript,
    layout: &StackedLayout,
    chains: &[StackedChainWires<'_>],
    points: &[&[Ext]],
    values: &[Ext],
    ood: Option<OodWires<'_>>,
    shape: &ChainShape,
    domain: &Domain<GoldilocksField>,
    gamma: Option<Ext>,
    after_gamma: Option<&mut Option<WhirTranscript>>,
    bounded: Option<&BoundedChain<'_>>,
) -> Ext {
    // The value-blind body's ([`kc_body::stacked::emit_stacked_chains`]) for a native opening
    // (route 2's carried `γ`, its transcript after `γ` and its bounded run keep the pre-port
    // form, as does a BLAKE2b suite outside design B's 160-bit build).
    let typed = super::kc_adapter::KC_BODY_HASH_OK
        && gamma.is_none()
        && after_gamma.is_none()
        && bounded.is_none()
        && shape.digest_words == super::kc_adapter::KC_NODE_WORDS;
    if !typed {
        return emit_stacked_verify_chains_any(
            b,
            transcript,
            layout,
            chains,
            points,
            values,
            ood,
            shape,
            domain,
            gamma,
            after_gamma,
            bounded,
        );
    }
    assert_eq!(
        values.len(),
        layout.placements().len(),
        "one claimed value per column of the layout"
    );
    assert_eq!(
        points.len(),
        layout.placements().len(),
        "one claimed point per column of the layout"
    );
    assert_eq!(
        shape.num_vars,
        layout.n_stack(),
        "every stacked polynomial has the stack's variables"
    );
    let plan = stacked_plan(b, layout, shape, domain, points);
    kc_body::stacked::emit_stacked_chains(
        b,
        transcript,
        &mut super::whir_chain::ChainHooks,
        &plan,
        chains,
        points,
        values,
        ood.map(|o| (o.point, o.answers)),
    )
}

/// The value-blind stacked opening's plan ([`kc_body::stacked::StackedPlan`]): the host's chain
/// split with each run's chain plan, each polynomial's columns, and each polynomial's weight
/// plan (its columns grouped by their claimed point's wires).
pub(crate) fn stacked_plan(
    b: &LfmBuilder,
    layout: &StackedLayout,
    shape: &ChainShape,
    domain: &Domain<GoldilocksField>,
    points: &[&[Ext]],
) -> kc_body::stacked::StackedPlan<crate::tables::types::FE> {
    stacked_plan_with(b, layout, shape, domain, |poly| {
        weight_plan(layout, poly, |column| points[column])
    })
}

/// The runs of a stacked opening's plan ([`stacked_plan_keyed`]'s, its chains' constants
/// undecided): what a K / C group's key reads of its opening's pooled requests
/// ([`super::whir_block::KcRows`]).
#[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
pub(crate) fn stacked_runs(
    b: &LfmBuilder,
    layout: &StackedLayout,
    shape: &ChainShape,
    domain: &Domain<GoldilocksField>,
) -> Vec<kc_body::stacked::RunPlan<crate::tables::types::FE>> {
    stacked_plan_with(b, layout, shape, domain, |_| None).runs
}

/// [`stacked_plan`] with each polynomial's weight plan from `weights`.
fn stacked_plan_with(
    b: &LfmBuilder,
    layout: &StackedLayout,
    shape: &ChainShape,
    domain: &Domain<GoldilocksField>,
    weights: impl Fn(usize) -> Option<kc_body::stacked::WeightPlan>,
) -> kc_body::stacked::StackedPlan<crate::tables::types::FE> {
    let runs = shape
        .chains(layout.num_polys())
        .into_iter()
        .map(|polys| {
            if polys.len() == 1 {
                kc_body::stacked::RunPlan {
                    chain: super::whir_chain::chain_plan(b, shape, domain),
                    polys,
                    index_at: (0, 0),
                }
            } else {
                let run = shape.run(polys.len());
                kc_body::stacked::RunPlan {
                    chain: super::whir_chain::chain_plan(b, &run, domain),
                    index_at: (run.schedule[0], run.index_vars()),
                    polys,
                }
            }
        })
        .collect();
    let polys = layout.num_polys();
    kc_body::stacked::StackedPlan {
        runs,
        columns: (0..polys).map(|poly| columns_of(layout, poly)).collect(),
        weights: (0..polys).map(weights).collect(),
        n_stack: layout.n_stack(),
    }
}

/// [`emit_stacked_verify_chains_gamma`] in every mode (the pre-port form; the port test's oracle
/// for a native opening).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_stacked_verify_chains_any(
    b: &mut LfmBuilder,
    transcript: &mut WhirTranscript,
    layout: &StackedLayout,
    chains: &[StackedChainWires<'_>],
    points: &[&[Ext]],
    values: &[Ext],
    ood: Option<OodWires<'_>>,
    shape: &ChainShape,
    domain: &Domain<GoldilocksField>,
    gamma: Option<Ext>,
    after_gamma: Option<&mut Option<WhirTranscript>>,
    bounded: Option<&BoundedChain<'_>>,
) -> Ext {
    assert_eq!(
        values.len(),
        layout.placements().len(),
        "one claimed value per column of the layout"
    );
    assert_eq!(
        points.len(),
        layout.placements().len(),
        "one claimed point per column of the layout"
    );
    let runs = shape.chains(layout.num_polys());
    assert_eq!(
        chains.len(),
        runs.len(),
        "one chain per run of the verifier's split"
    );
    assert_eq!(
        shape.num_vars,
        layout.n_stack(),
        "every stacked polynomial has the stack's variables"
    );

    let gamma = match gamma {
        Some(gamma) => gamma,
        None => {
            for value in values {
                let _s = super::builder::census_hook::Scope::new("gamma_value_absorb");
                transcript.absorb_ext(b, *value);
            }
            let gamma = transcript.sample_ext(b);
            if let Some(slot) = after_gamma {
                *slot = Some(transcript.clone());
            }
            gamma
        }
    };
    // Route 2, B7a (`-chain`): the replacing mode emits no native batching (the bounded run's
    // data-shape claim and weight replace it); the differential's bounded run takes a fork BEFORE
    // `γ′`, which its answer share draws itself.
    let native = bounded.is_none_or(|bc| bc.differential);
    #[cfg(test)]
    let mut bounded_fork = bounded
        .filter(|bc| bc.differential)
        .map(|_| transcript.clone());
    #[cfg(test)]
    let ood_wires = ood;
    let weights = if native {
        emit_challenge_powers(b, gamma, values.len())
    } else {
        Vec::new()
    };

    let claims: Vec<ColumnClaim<'_>> = weights
        .iter()
        .enumerate()
        .map(|(column, &weight)| ColumnClaim {
            point: points[column],
            weight,
        })
        .collect();
    // The commit-time answers' batching, drawn after the claims' as the host
    // draws it, and each polynomial's scale `γ'^(i+1)`.
    let ood = ood.filter(|_| native).map(|ood| {
        assert_eq!(
            ood.answers.len(),
            layout.num_polys(),
            "one answer per stacked polynomial"
        );
        // Review R-ROUTE2-DESC-LEAF H1: a bounded group's point comes from the data-shape
        // commit-OOD entry at the widest admitted height; the differential's native chain reads
        // its first `n_stack` coordinates (the same cells).
        let ood = match bounded {
            Some(_) if ood.point.len() > layout.n_stack() => OodWires {
                point: &ood.point[..layout.n_stack()],
                answers: ood.answers,
            },
            _ => ood,
        };
        assert_eq!(
            ood.point.len(),
            layout.n_stack(),
            "the point spans the stack"
        );
        let gamma = transcript.sample_ext(b);
        let mut scales = emit_challenge_powers(b, gamma, layout.num_polys() + 1);
        scales.remove(0);
        (ood, scales)
    });

    for (chain, run) in chains.iter().zip(runs) {
        let _s = super::builder::census_hook::Scope::new("gamma_run");
        #[cfg(test)]
        super::whir_chain::onechain_steps::mark(
            b,
            super::whir_chain::onechain_steps::Step::Chain(run.start),
        );
        let dw = shape.digest_words;
        assert_eq!(
            chain.roots.len(),
            dw * shape.run(run.len()).trees_at(0),
            "one root per round-0 tree of the run, in the chain's digest width"
        );
        let roots: Vec<RootLanes> = chain
            .roots
            .chunks(dw)
            .map(|cells| {
                let _s = super::builder::census_hook::Scope::new("gamma_root_unpack");
                RootLanes::unpack(b, WrapDigest::from_cells(cells))
            })
            .collect();
        // Route 2, B7a: the composed data-shape chain on the run's own
        // wires, its claim and its layout weight from the members' data-shape shares; the
        // differential runs it on a fork, then the native chain, and asserts the claim, `γ′`, the
        // weight at the bounded point, the final value and the outgoing draw equal; otherwise it
        // replaces the native chain. Test only: outside tests no bounded chain exists.
        #[cfg(test)]
        if let Some(bc) = bounded {
            let tr: &mut WhirTranscript = match bounded_fork.as_mut() {
                Some(fork) => fork,
                None => &mut *transcript,
            };
            let ood_wires = ood_wires.expect("a variable-shape group carries its answers");
            let out = emit_bounded_run(
                b,
                tr,
                layout,
                run.clone(),
                points,
                values,
                gamma,
                ood_wires,
                &roots,
                chain,
                shape,
                bc,
            );
            if !bc.differential {
                continue;
            }
            let mut claimed = emit_claimed(b, layout, run.clone(), values, &weights);
            let (wires, scales) = ood.as_ref().expect("the native answers' scales");
            for i in run.clone() {
                claimed = b.emul_add(scales[i], wires.answers[i], claimed);
            }
            let pairs_claim = [(out.claimed, claimed), (out.gamma_p, scales[0])];
            let native_weight = run_layout_weight(
                b,
                layout,
                run.clone(),
                &claims,
                ood.as_ref(),
                &out.at,
                &out.eqs,
                out.k0m,
            );
            let mut pairs = pairs_claim.to_vec();
            pairs.push((out.weight, native_weight));
            emit_one_run(
                b,
                transcript,
                layout,
                chain,
                &roots,
                claimed,
                &claims,
                &ood,
                shape,
                domain,
                run.clone(),
            );
            pairs.push((chain.final_value, out.final_value));
            let fork = bounded_fork.as_mut().expect("the differential's fork");
            let x = fork.sample_ext(b);
            let y = transcript.clone().sample_ext(b);
            pairs.push((x, y));
            // Test only: publish each pair instead of asserting it (which one differs).
            #[cfg(test)]
            if bounded_debug::get() {
                for (x, y) in pairs {
                    b.public(x.as_cell());
                    b.public(y.as_cell());
                }
                continue;
            }
            let only: Option<usize> = None;
            for (k, (x, y)) in pairs.into_iter().enumerate() {
                if only.is_none_or(|o| o == k) {
                    b.assert_eq_ext(x, y);
                }
            }
            continue;
        }
        let mut claimed = emit_claimed(b, layout, run.clone(), values, &weights);
        if let Some((wires, scales)) = ood.as_ref() {
            for i in run.clone() {
                let _s = super::builder::census_hook::Scope::new("gamma_ood_add");
                claimed = b.emul_add(scales[i], wires.answers[i], claimed);
            }
        }
        let ood = &ood;
        emit_one_run(
            b, transcript, layout, chain, &roots, claimed, &claims, ood, shape, domain, run,
        );
    }

    gamma
}

/// Outside tests no [`BoundedChain`] can be built (route 2's leaf left the shipped build): every
/// shipped caller passes `None`.
#[cfg(not(test))]
#[allow(dead_code)]
pub(crate) struct BoundedChain<'a> {
    pub(crate) differential: bool,
    never: std::convert::Infallible,
    life: std::marker::PhantomData<&'a ()>,
}

/// Route 2, B7a: a variable-shape group's chain verified by the composed
/// data-shape chain ([`super::l1_open::emit_chain_bounded`]) at its class's envelope
/// (`cases`: each admitted `h`'s [`super::l1_open::ChainCase`] at the frame's config).
#[cfg(test)]
pub(crate) struct BoundedChain<'a> {
    pub(crate) cases: Vec<(usize, super::l1_open::ChainCase)>,
    /// Both chains run and the bounded one's outgoing state and final value are asserted equal to
    /// the native one's; off: the bounded chain replaces the native one.
    pub(crate) differential: bool,
    /// The group's members' column counts in layout (member) order (the walk's widths); with
    /// `row_point` (SHARES H2, the replacing mode's typed groups) every SLOT of the group's list,
    /// absent ones included (their descriptor cells zero them).
    pub(crate) members: Vec<usize>,
    /// SHARES H2: the group's row point as data (phase C's whole counted point, `HEIGHT_CAP`
    /// coordinates) instead of the longest member point; with it the members are the slot list and
    /// `member_cells` is required.
    pub(crate) row_point: Option<Vec<Ext>>,
    /// The replacing mode's carried stream table (its first `C` cells are the group's column
    /// values); `None` (the differential): a table over the column values is built here.
    pub(crate) stream: Option<&'a super::l1_open::StreamTable>,
    /// Bits of a column ordinal (`2^ord_bits` above the class's column capacity).
    pub(crate) ord_bits: usize,
    /// The tests' program arm (`share-ordinal`); `Honest` otherwise.
    pub(crate) share: super::l1_open::ShareMutation,
    /// The chain's dead slots: zero constants in the leaf; hinted junk in the composed test.
    pub(crate) dead: std::cell::RefCell<super::l1_open::DeadCells>,
    /// Item 3 (review R-ROUTE2-CHAIN H1): the group's opening cells from descriptor v4 (the leaf);
    /// `h` and `t`'s one-hots drive every selector of the chain. `None` (the composed test): the
    /// layout's `(h, t)` as program constants.
    pub(crate) opening: Option<super::l1_open::OpeningCells>,
    /// Item 3 (b): each member's descriptor cells (member order): B1's presence and unary height
    /// (the SAME cells phase C reads) and the member record's ordinal and pieces. `None` (the
    /// composed test): plan constants.
    pub(crate) member_cells: Option<
        Vec<(
            super::l1_open::MemberOpenCells,
            Vec<crate::lfm::builder::Felt>,
        )>,
    >,
    /// The closing's data-row test fault ([`super::l1_open::DataRowMutation`]); `Honest`
    /// otherwise.
    pub(crate) data_row: super::l1_open::DataRowMutation,
    /// Route 2's front at data shape: the group's commit-time answer SLOTS (its class's `t_cap`
    /// front cells, dead ones held zero by the answer share's `[t > p]` assert); `None` (the
    /// composed test, a Rust-shaped front): the `t` answers padded with constant zeros.
    pub(crate) answer_slots: Option<&'a [Ext]>,
    /// Packer / arena layout (review R-ROUTE2-H1-CLOSING M2): the replacing mode's chain wires,
    /// hinted at the class envelope's fixed offsets ([`super::l1_open::hint_envelope`]; taken
    /// once). `None`: placed from the native chain's wires ([`super::l1_open::ChainWiresOwned::from_native_with`]:
    /// the differential and the composed test's native-hint modes).
    pub(crate) wires: std::cell::RefCell<Option<super::l1_open::ChainWiresOwned>>,
}

/// What [`emit_bounded_run`] hands the differential.
#[cfg(test)]
struct BoundedRunOut {
    claimed: Ext,
    gamma_p: Ext,
    weight: Ext,
    final_value: Ext,
    /// The chain's native point and round 0's `e_p` (empty for one polynomial).
    at: Vec<Ext>,
    eqs: Vec<Ext>,
    k0m: (usize, usize),
}

/// Route 2, B7a (`-chain`): one variable-shape run's opening at data shape, closed. Round 0's
/// claim from the members' claim halves ([`super::l1_open::emit_member_claim`]: each member's
/// columns read from the group's ONE stream table at its ordinal) and the answers' share
/// ([`super::l1_open::emit_answer_share`], which draws `γ′`); the composed chain
/// ([`super::l1_open::emit_chain_bounded`]); the layout weight at the chain's data point from
/// the members' weight halves ([`super::l1_open::emit_member_weight`]) over an
/// [`super::l1_open::AtTable`] of that point (left-padded to the opening stack cap), the
/// answers' `eq(z, data)` and round 0's `e_p` ([`super::l1_open::emit_opening_closing`]); the
/// chain's final check. The member cells (presence, ordinal, pieces, unary height) are plan
/// constants here (per block); the tuple program reads them from the descriptor.
#[allow(clippy::too_many_arguments)]
#[cfg(test)]
fn emit_bounded_run(
    b: &mut LfmBuilder,
    tr: &mut WhirTranscript,
    layout: &StackedLayout,
    run: std::ops::Range<usize>,
    points: &[&[Ext]],
    values: &[Ext],
    gamma: Ext,
    ood: OodWires<'_>,
    roots: &[RootLanes],
    _chain: &StackedChainWires<'_>,
    shape: &ChainShape,
    bc: &BoundedChain<'_>,
) -> BoundedRunOut {
    let _cs = super::builder::census_hook::Scope::new("emit_bounded_run");
    use super::l1_open as r2;
    use crate::tables::types::FE;
    let run_shape = if run.len() > 1 {
        shape.run(run.len())
    } else {
        shape.clone()
    };
    assert_eq!(
        run,
        0..layout.num_polys(),
        "a variable-shape group is one run"
    );
    let heights: Vec<usize> = bc.cases.iter().map(|(h, _)| *h).collect();
    let (h_oh, t_oh) = match &bc.opening {
        // Review R-ROUTE2-CHAIN H1: the descriptor's opening cells (hashed by its digest). Its
        // t envelope can be narrower than 1..=4 (P: t = 1): the values outside it are zero.
        Some(o) => {
            let hs: Vec<usize> = o.h_onehot.iter().map(|&(v, _)| v).collect();
            assert_eq!(
                hs, heights,
                "route 2 chain: the descriptor's h envelope is the chain's cases"
            );
            (o.h_onehot.clone(), r2::chain_t_onehot(b, &o.t_onehot))
        }
        None => {
            let hc = b.felt_const(FE::from(layout.n_stack() as u64));
            let tc = b.felt_const(FE::from(run.len() as u64));
            (
                r2::emit_value_onehot(b, hc, &heights),
                r2::emit_value_onehot(b, tc, &[1, 2, 3, 4]),
            )
        }
    };
    assert_eq!(
        (shape.grind.0, shape.grind.1),
        (0, 0),
        "no folding or OOD grind"
    );
    // Review R-ROUTE2-CHAIN L1: the bounded chain authenticates ONE round-0 tree (the joint one).
    assert_eq!(roots.len(), 1, "route 2 chain: a joint round-0 tree");
    #[cfg(test)]
    super::whir_block::stage_marks::mark("r2-env-setup", b.emitted());
    let setup = r2::emit_chain_setup(b, &h_oh, &t_oh, &bc.cases, shape.grind.2);
    #[cfg(test)]
    super::whir_block::stage_marks::mark("r2-env-setup-end", b.emitted());
    // The replacing mode's envelope wires (no native layout read); otherwise placed from the
    // native wires at the run's shape.
    let hinted = bc.wires.borrow_mut().take();
    let owned = match hinted {
        Some(w) => w,
        None => r2::ChainWiresOwned::from_native_with(
            b,
            _chain.rounds,
            &run_shape,
            &bc.cases,
            &mut bc.dead.borrow_mut(),
        )
        .unwrap_or_else(|e| panic!("{e}")),
    };

    // The group's row point: every member's point is its first `n` coordinates (phase C reads a
    // table at `r[..n_T]`); zeros past it up to the height cap (read only under a zero unary cell).
    let np = r2::R0_MAX_POLYS;
    let cap = super::l1_kind_records::HEIGHT_CAP;
    let nstack_max = r2::OPENING_STACK_CAP;
    // Heights 0..=27: a one-row member (height 0) is real (P groups). (`LoOneNoFloor`: the
    // review's wrong-fix mutant, test only.)
    let lo = usize::from(bc.share == r2::ShareMutation::LoOneNoFloor);
    let r_full: &[Ext] = match &bc.row_point {
        Some(rp) => {
            assert!(
                bc.member_cells.is_some(),
                "route 2 chain: a slot-list row point without the descriptor's member cells"
            );
            rp
        }
        None => points
            .iter()
            .copied()
            .max_by_key(|p| p.len())
            .expect("a group has columns"),
    };
    for p in points {
        assert!(
            p.iter()
                .zip(r_full.iter())
                .all(|(x, y)| x.addr() == y.addr()),
            "route 2 chain: a member's point is not a prefix of the group's row point"
        );
    }
    let zero = b.ext_const(&FEE::zero());
    let mut r: Vec<Ext> = r_full.to_vec();
    assert!(r.len() <= cap, "the row point within the height cap");
    r.resize(cap, zero);
    let local;
    let stream = match bc.stream {
        Some(table) => table,
        None => {
            local = r2::emit_stream_table(b, values);
            &local
        }
    };
    // With the slot list the partition walk (phase C) ties the members to the stream; the native
    // walk's columns are the present ones only.
    if bc.row_point.is_none() {
        assert_eq!(
            bc.members.iter().sum::<usize>(),
            values.len(),
            "the members cover the group's columns"
        );
    }
    let one_f = b.felt_const(FE::one());
    let zero_f = b.felt_const(FE::zero());
    let mut claims = vec![zero; np];
    let mut members = Vec::with_capacity(bc.members.len());
    if let Some(mc) = &bc.member_cells {
        assert_eq!(
            mc.len(),
            bc.members.len(),
            "route 2 chain: descriptor cells a member"
        );
    }
    let mut ord = 0usize;
    for (mi, &w) in bc.members.iter().enumerate() {
        // The plan constants below are the composed test's (no descriptor cells); with the slot
        // list (SHARES H2) the descriptor's cells replace them and no present-table point is read.
        let slot_list = bc.row_point.is_some();
        let n = if slot_list { 0 } else { points[ord].len() };
        let pieces = if slot_list {
            Vec::new()
        } else {
            r2::member_pieces(layout, ord, w, n)
        };
        assert!(
            pieces.len() <= r2::MEMBER_PIECES,
            "route 2 chain: a member of {} pieces",
            pieces.len()
        );
        let mut cells: Vec<[crate::lfm::builder::Felt; 3]> = pieces
            .iter()
            .map(|&(poly, start, width)| {
                [poly, start, width].map(|x| b.felt_const(FE::from(x as u64)))
            })
            .collect();
        cells.resize(r2::MEMBER_PIECES, [zero_f; 3]);
        // Test mutants (review R-ROUTE2-SHARES L1) on a one-row member's cells.
        let drop = n == 0 && bc.share == r2::ShareMutation::DropHeightZero;
        if drop {
            cells = vec![[zero_f; 3]; r2::MEMBER_PIECES];
        }
        let member = r2::MemberOpenCells {
            present: if drop { zero_f } else { one_f },
            ord0: if drop {
                zero_f
            } else {
                b.felt_const(FE::from(ord as u64))
            },
            pieces: cells,
        };
        let n_cells = if n == 0 && bc.share == r2::ShareMutation::HeightZeroAsOne {
            1
        } else {
            n
        };
        let unary: Vec<crate::lfm::builder::Felt> = (0..cap)
            .map(|x| if x < n_cells { one_f } else { zero_f })
            .collect();
        // Item 3 (b): the descriptor's cells (ONE copy with phase C) replace the constants.
        let (member, unary) = match &bc.member_cells {
            Some(mc) => {
                let (cells, unary) = &mc[mi];
                assert_eq!(
                    unary.len(),
                    cap,
                    "route 2 chain: a member's unary at the cap"
                );
                assert_eq!(
                    cells.pieces.len(),
                    r2::MEMBER_PIECES,
                    "route 2 chain: a member record's pieces"
                );
                (cells.clone(), unary.clone())
            }
            None => (member, unary),
        };
        let columns = r2::emit_member_columns(b, stream, member.present, member.ord0, w);
        let claim = r2::emit_member_claim(
            b,
            np,
            (lo, cap),
            gamma,
            &columns,
            &unary,
            &member,
            bc.ord_bits,
            bc.share,
        );
        r2::emit_pieces_within_t(b, &claim, &member, &setup.leaf.live);
        for q in 0..np {
            claims[q] = b.eadd(claims[q], claim.claims[q]);
        }
        members.push((member, unary, claim));
        ord += w;
    }
    let mut answers: Vec<Ext> = bc.answer_slots.unwrap_or(ood.answers).to_vec();
    assert!(answers.len() <= np, "an answer a polynomial");
    answers.resize(np, zero);
    let (gamma_p, answer_share) = r2::emit_answer_share(b, tr, &answers, &setup.leaf);
    let claimed = r2::emit_opening_claimed(b, &claims, answer_share);
    #[cfg(test)]
    super::whir_block::stage_marks::mark("r2-env-chain", b.emitted());
    let out = r2::emit_chain_bounded(b, tr, claimed, roots[0].words(), &owned.wires(), &setup);
    #[cfg(test)]
    super::whir_block::stage_marks::mark("r2-env-chain-end", b.emitted());
    // Review R-ROUTE2-DESC-LEAF H1: the closing at the DATA (h, t): the data point from the
    // chain's fixed slots by the same one-hots (left-aligned, zero past h), the AtTable's rows
    // past t zeroed by round 0's `[t > q]`, its reads shifted by the h cell, and eq(z, data)
    // over the row's live slots. No (h, t) of the layout's below.
    let row = r2::emit_data_row(
        b,
        &r2::DataSlots::of(&out),
        &setup,
        &h_oh,
        &bc.cases,
        bc.data_row,
    );
    let h_cell = match &bc.opening {
        Some(o) => o.h,
        None => b.felt_const(FE::from(layout.n_stack() as u64)),
    };
    assert_eq!(row.row.len(), nstack_max, "the data row at the stack cap");
    let table = r2::emit_at_table_at_data(b, &row, &setup.leaf.live, lo, cap, h_cell, bc.data_row);
    let mut weights = vec![zero; np];
    for (member, unary, claim) in &members {
        let w = r2::emit_member_weight(
            b,
            &table,
            gamma,
            claim,
            &r,
            unary,
            member,
            bc.ord_bits,
            bc.share,
        );
        for q in 0..np {
            weights[q] = b.eadd(weights[q], w[q]);
        }
    }
    let eq_ood = r2::emit_eq_row(b, ood.point, &row, bc.data_row);
    let (_, weight) = r2::emit_opening_closing(
        b,
        &weights,
        &claims,
        answer_share,
        gamma_p,
        &out.eqs,
        eq_ood,
    );
    r2::emit_chain_final_check(b, &out, weight);
    // The differential (a per-block comparison against the native chain) reads the native point
    // at the layout's shape; the replacing mode never does.
    let (at, k0m) = if bc.differential {
        let at = r2::native_point_of(&out, &run_shape);
        (at, (run_shape.schedule[0], run_shape.index_vars()))
    } else {
        (Vec::new(), (0, 0))
    };
    BoundedRunOut {
        claimed,
        gamma_p,
        weight,
        final_value: out.final_value,
        eqs: if bc.differential && run.len() > 1 {
            out.eqs[..run.len()].to_vec()
        } else {
            Vec::new()
        },
        at,
        k0m,
    }
}

/// One run's native chain: [`emit_verify_weighted`] for one polynomial, [`emit_verify_grouped`]
/// for a run of two or more (the loop body of [`emit_stacked_verify_chains_gamma`], unchanged).
#[allow(clippy::too_many_arguments)]
fn emit_one_run(
    b: &mut LfmBuilder,
    transcript: &mut WhirTranscript,
    layout: &StackedLayout,
    chain: &StackedChainWires<'_>,
    roots: &[RootLanes],
    claimed: Ext,
    claims: &[ColumnClaim<'_>],
    ood: &Option<(OodWires<'_>, Vec<Ext>)>,
    shape: &ChainShape,
    domain: &Domain<GoldilocksField>,
    run: std::ops::Range<usize>,
) {
    let _cs = super::builder::census_hook::Scope::new("emit_one_run");
    if run.len() == 1 {
        let i = run.start;
        emit_verify_weighted(
            b,
            transcript,
            chain.rounds,
            roots[0],
            chain.final_value,
            claimed,
            shape,
            domain,
            |b, at| {
                let weight = emit_weight_at(b, layout, i, claims, at);
                match ood.as_ref() {
                    Some((wires, scales)) => {
                        let eq = emit_eq_eval(b, wires.point, at);
                        b.emul_add(scales[i], eq, weight)
                    }
                    None => weight,
                }
            },
        );
        return;
    }
    let run_shape = shape.run(run.len());
    let (k0, m) = (run_shape.schedule[0], run_shape.index_vars());
    emit_verify_grouped(
        b,
        transcript,
        chain.rounds,
        roots,
        chain.final_value,
        claimed,
        &run_shape,
        domain,
        |b, at, eqs| {
            // Each polynomial's weight at the data challenges, the index
            // left out where round 0 bound it.
            let data: Vec<Ext> = at[..k0].iter().chain(&at[k0 + m..]).copied().collect();
            let mut total: Option<Ext> = None;
            for (eq, poly) in eqs.iter().zip(run.clone()) {
                let weight = emit_weight_at(b, layout, poly, claims, &data);
                total = Some(match total {
                    None => b.emul(*eq, weight),
                    Some(acc) => b.emul_add(*eq, weight, acc),
                });
            }
            let mut total = total.expect("a run of two or more");
            // The answers' share: `eq(point, data)·Σ_p eq(ρ, p)·γ'^(i_p+1)`.
            if let Some((wires, scales)) = ood.as_ref() {
                let eq = emit_eq_eval(b, wires.point, &data);
                let mut scale: Option<Ext> = None;
                for (index, poly) in eqs.iter().zip(run) {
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
}

/// The layout's weight of a run at the chain's native point `at` (index coordinates at
/// `k0..k0 + m`) with round 0's `eqs` (empty for one polynomial): the native closures of
/// [`emit_one_run`] as one function, for the bounded chain's closing.
#[allow(clippy::too_many_arguments)]
#[cfg(test)]
fn run_layout_weight(
    b: &mut LfmBuilder,
    layout: &StackedLayout,
    run: std::ops::Range<usize>,
    claims: &[ColumnClaim<'_>],
    ood: Option<&(OodWires<'_>, Vec<Ext>)>,
    at: &[Ext],
    eqs: &[Ext],
    (k0, m): (usize, usize),
) -> Ext {
    if run.len() == 1 {
        let i = run.start;
        let weight = emit_weight_at(b, layout, i, claims, at);
        return match ood {
            Some((wires, scales)) => {
                let eq = emit_eq_eval(b, wires.point, at);
                b.emul_add(scales[i], eq, weight)
            }
            None => weight,
        };
    }
    let data: Vec<Ext> = at[..k0].iter().chain(&at[k0 + m..]).copied().collect();
    let mut total: Option<Ext> = None;
    for (eq, poly) in eqs.iter().zip(run.clone()) {
        let weight = emit_weight_at(b, layout, poly, claims, &data);
        total = Some(match total {
            None => b.emul(*eq, weight),
            Some(acc) => b.emul_add(*eq, weight, acc),
        });
    }
    let mut total = total.expect("a run of two or more");
    if let Some((wires, scales)) = ood {
        let eq = emit_eq_eval(b, wires.point, &data);
        let mut scale: Option<Ext> = None;
        for (index, poly) in eqs.iter().zip(run) {
            scale = Some(match scale {
                None => b.emul(*index, scales[poly]),
                Some(acc) => b.emul_add(*index, scales[poly], acc),
            });
        }
        let scale = scale.expect("a run of two or more");
        total = b.emul_add(scale, eq, total);
    }
    total
}

/// Operation rows, permutations and outgoing sponge state. Constants and arena hints are counted by
/// the caller.
pub struct StackedCost {
    ops: usize,
    /// The openings' and grinds' permutations, summed over the polynomials.
    chain_perms: usize,
    schedule: SpongeSchedule,
    chains: usize,
}

impl StackedCost {
    /// INSTRUCTIONS, excluding every `LFM_CONST`: the straight-line rows and
    /// the threaded sponge's `Pack`s and `Unpack`s.
    pub fn operations(&self) -> usize {
        self.ops + self.schedule.rows()
    }

    /// PERMUTATIONS, whole: each chain's openings and grinds, and the threaded
    /// transcript's own.
    pub fn perms(&self) -> usize {
        self.chain_perms + self.schedule.perms()
    }

    /// Where the sponge is left, so the next leg of the same program continues
    /// from it.
    pub fn entry(&self) -> SpongeEntry {
        self.schedule.entry()
    }

    /// Chains threaded — what a census multiplies a per-chain constant count by,
    /// and the number the pool assertion says it should NOT.
    pub fn chains(&self) -> usize {
        self.chains
    }

    pub fn schedule(&self) -> &SpongeSchedule {
        &self.schedule
    }
}

/// ★ INSTRUCTIONS and permutations [`emit_stacked_verify_chains`] costs, every term by
/// the shape it comes from.
///
/// With `C` the layout's columns and `P` its polynomials:
///
/// - `C` absorbs, one `Unpack` each, and `C` times three felts into the sponge;
/// - the batching draw: one `Pack`, and three candidates;
/// - `challenge_powers_rows(C)` for the weights — `C − 1`, the first power being
///   the interned one;
/// - per polynomial: one `Unpack` for its root, `|columns in poly|` rows for the
///   claimed fold (a `Mul` then `MulAdd`s — see [`emit_claimed`] for why the
///   first is not free), `weight_at_rows` for its weight closure, and
///   `chain_shape_rows` for its chain;
/// - the sponge, THREADED: the chains run `chain_sponge` into this one schedule
///   in order, so each enters what the last left. That is why this takes an
///   entry and hands one back, and why the chains' schedule halves are NOT
///   summed here as standalone numbers — a chain entered fresh reads a different
///   buffer at its first `state()`.
///
/// `group_of[column]` names which columns share a claimed point, as
/// [`weight_at_rows`] takes it.
pub fn stacked_verify_cost(
    layout: &StackedLayout,
    group_of: &[usize],
    shape: &ChainShape,
    entry: SpongeEntry,
) -> StackedCost {
    stacked_verify_cost_ood(layout, group_of, shape, entry, false)
}

/// [`stacked_verify_cost`] with the stack's commit-time answers carried
/// (`ood`, [`OodWires`]): one more draw and its `P` powers; per chain one
/// `MulAdd` a polynomial on the claim; on the weight one `eq` over the stack
/// and one `MulAdd`, and in a run of several `P'` more rows for the scales
/// under `eq(ρ, p)`. Without, [`stacked_verify_cost`]'s rows.
pub fn stacked_verify_cost_ood(
    layout: &StackedLayout,
    group_of: &[usize],
    shape: &ChainShape,
    entry: SpongeEntry,
    ood: bool,
) -> StackedCost {
    let columns = layout.placements().len();
    let polys = layout.num_polys();

    let mut schedule = SpongeSchedule::new(entry);
    let mut ops =
        columns * absorb_unpack_rows() + sample_ext_rows() + challenge_powers_rows(columns);
    for _ in 0..columns {
        schedule.absorb(COORDINATES_PER_EXT);
    }
    schedule.draw_ext();
    if ood {
        // `γ'` and its powers `γ'^1 ..= γ'^P` (the `1` interned).
        ops += sample_ext_rows() + challenge_powers_rows(polys + 1);
        schedule.draw_ext();
    }

    // One chain per run of the verifier's split (B2-1): its roots' `Unpack`s,
    // its claim over the run's columns, each polynomial's weight (and, for a
    // run of several, the `eq(ρ, p)` combination of them), and its chain at
    // the run's shape.
    let runs = shape.chains(polys);
    let mut chain_perms = 0;
    for run in &runs {
        let chain = shape.run(run.len());
        ops += run.len();
        ops += run
            .clone()
            .map(|poly| columns_of(layout, poly).len())
            .sum::<usize>();
        ops += run
            .clone()
            .map(|poly| weight_at_rows(layout, poly, group_of))
            .sum::<usize>();
        if run.len() >= 2 {
            ops += run.len();
        }
        if ood {
            ops += run.len() + eq_eval_rows_again(layout.n_stack()) + 1;
            if run.len() >= 2 {
                ops += run.len();
            }
        }
        ops += chain_shape_rows(&chain);
        chain_sponge(&chain, &mut schedule);
        chain_perms += chain_opening_perms(&chain) + chain_grind_perms(&chain);
    }

    StackedCost {
        ops,
        chain_perms,
        schedule,
        chains: runs.len(),
    }
}

/// Test only: the differential publishes its five pairs (claim, `γ′`, weight, final value, next
/// draw; bounded then native) instead of asserting them.
#[cfg(test)]
pub(crate) mod bounded_debug {
    std::thread_local! {
        static ON: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
    pub(crate) fn get() -> bool {
        ON.with(std::cell::Cell::get)
    }
    pub(crate) fn set(on: bool) {
        ON.with(|c| c.set(on));
    }
}

/// The pre-port emitter, kept as the stage-2 test oracle.
#[cfg(test)]
fn legacy_emit_weight_at(
    b: &mut LfmBuilder,
    layout: &StackedLayout,
    poly: usize,
    claims: &[ColumnClaim<'_>],
    at: &[Ext],
) -> Ext {
    let _cs = super::builder::census_hook::Scope::new("emit_weight_at");
    assert_eq!(
        at.len(),
        layout.n_stack(),
        "the weight is evaluated on the stacked cube"
    );
    assert_eq!(
        claims.len(),
        layout.placements().len(),
        "one claim per column of the layout"
    );

    let placements = layout.placements();
    let columns: Vec<usize> = (0..placements.len())
        .filter(|&column| placements[column].poly == poly)
        .collect();
    if columns.is_empty() {
        return b.ext_const(&FEE::zero());
    }

    // Columns sharing a claimed point share its `eq`. The key is the point's
    // wires, in order.
    let mut groups: Vec<(Vec<Addr>, Vec<usize>)> = Vec::new();
    for &column in &columns {
        let key: Vec<Addr> = claims[column].point.iter().map(Ext::addr).collect();
        match groups.iter_mut().find(|(seen, _)| *seen == key) {
            Some((_, members)) => members.push(column),
            None => groups.push((key, vec![column])),
        }
    }

    // Corner indicators as a prefix tree: depth by depth, each formed parent `v` gives its children
    // `v · (1 − at_k)` and `v − v · (1 − at_k) = v · at_k`. Columns side by side share all but
    // their last bits, so the tree pays about two rows per column instead of one per prefix bit,
    // and every read is at a position-fixed address (no per-bit choice of operand).
    let one = b.ext_const(&FEE::one());
    let parents = weight_tree_parents(layout, &columns);
    // `nodes[k]`: the formed depth-`k` nodes as (index, value), in increasing index order.
    let mut nodes: Vec<Vec<(usize, Ext)>> = Vec::with_capacity(parents.len());
    nodes.push(vec![(0, one)]);
    for k in 1..parents.len() {
        let not_at = {
            let _s = super::builder::census_hook::Scope::new("weight_not_at");
            b.esub(one, at[k - 1])
        };
        let above = &nodes[k - 1];
        let mut level = Vec::with_capacity(2 * parents[k].len());
        let mut at_above = 0usize;
        for &parent in &parents[k] {
            let _s = super::builder::census_hook::Scope::new("weight_pair");
            while above[at_above].0 != parent {
                at_above += 1;
            }
            let value = above[at_above].1;
            let low = b.emul(value, not_at);
            let high = b.esub(value, low);
            level.push((2 * parent, low));
            level.push((2 * parent + 1, high));
        }
        nodes.push(level);
    }
    let node = |depth: usize, index: usize| -> Ext {
        let level = &nodes[depth];
        let at = level
            .binary_search_by_key(&index, |&(i, _)| i)
            .expect("every column's prefix is a formed node");
        level[at].1
    };

    let mut total: Option<Ext> = None;

    for (_, members) in &groups {
        let _s = super::builder::census_hook::Scope::new("weight_group");
        let leader = members[0];
        let prefix = prefix_len(layout, leader);
        assert_eq!(
            claims[leader].point.len(),
            placements[leader].num_vars,
            "a column is claimed on its own cube"
        );
        let eq_low = super::whir_poly::emit_eq_eval(b, claims[leader].point, &at[prefix..]);

        let mut inner: Option<Ext> = None;
        for &column in members {
            let _s = super::builder::census_hook::Scope::new("weight_column");
            let depth = prefix_len(layout, column);
            if depth == 0 {
                super::builder::census_hook::note(|| {
                    format!(
                        "weight fill: column {column} of {} (poly {poly} of {}), n_stack {}, columns in this poly {}",
                        placements.len(),
                        layout.num_polys(),
                        placements[column].n_stack,
                        columns.len()
                    )
                });
            }
            // A column filling the whole stack has an empty indicator: the root, the interned `1`.
            let indicator = node(
                depth,
                placements[column].offset >> placements[column].num_vars,
            );
            let weight = claims[column].weight;
            inner = Some(match inner {
                None => b.emul(indicator, weight),
                Some(acc) => b.emul_add(indicator, weight, acc),
            });
        }
        let inner = inner.expect("a group holds at least one column");
        total = Some(match total {
            None => b.emul(eq_low, inner),
            Some(acc) => b.emul_add(eq_low, inner, acc),
        });
    }

    total.expect("a non-empty polynomial has at least one group")
}

#[cfg(test)]
mod kc_port_tests {
    use super::*;
    use crate::tables::types::{FE, GoldilocksExtension};

    /// The ported weight is the pre-port one instruction for instruction and scope mark for
    /// scope mark: equal and mixed heights, shared and distinct points, a spill into a second
    /// polynomial, a full-stack column, and a polynomial with no column.
    #[test]
    fn ported_weight_matches_the_legacy_one() {
        use super::super::builder::census_hook;
        let fee = |x: u64| FE::from(x).to_extension::<GoldilocksExtension>();
        let cases: Vec<(Vec<usize>, usize, Vec<usize>)> = vec![
            (vec![3; 8], 6, (0..8).map(|c| c % 2).collect()),
            (vec![4, 3, 3, 2, 2, 5], 6, vec![0, 1, 1, 2, 2, 3]),
            (vec![3; 12], 6, (0..12).map(|c| c % 3).collect()),
            (vec![5, 5], 5, vec![0, 1]),
        ];
        for (heights, n_stack, group_of) in cases {
            let layout = StackedLayout::build(&heights, n_stack).expect("the layout packs");
            for poly in 0..=layout.num_polys() {
                let run = |legacy: bool| {
                    census_hook::ON.with(|o| o.set(true));
                    census_hook::N.with(|n| n.set(0));
                    census_hook::MARKS.with(|m| m.borrow_mut().clear());
                    let mut b = LfmBuilder::new().with_uniform_literals(true);
                    let at: Vec<Ext> = (0..n_stack)
                        .map(|i| b.ext_lit(&fee(100 + i as u64)))
                        .collect();
                    let groups = group_of.iter().max().map_or(0, |g| g + 1);
                    let points: Vec<Vec<Ext>> = (0..groups)
                        .map(|g| {
                            let c = group_of.iter().position(|&x| x == g).unwrap();
                            (0..layout.placements()[c].num_vars)
                                .map(|i| b.ext_lit(&fee(200 + 10 * g as u64 + i as u64)))
                                .collect()
                        })
                        .collect();
                    let claims: Vec<ColumnClaim<'_>> = group_of
                        .iter()
                        .enumerate()
                        .map(|(column, &group)| ColumnClaim {
                            point: &points[group],
                            weight: b.ext_lit(&fee(300 + column as u64)),
                        })
                        .collect();
                    // The older emitter: the tree form, and under BLAKE2b-320 the production
                    // per-bit form ([`emit_weight_per_bit`]); the body takes its plan's form.
                    let _ = if legacy && cfg!(feature = "blake2b-320") {
                        emit_weight_at(&mut b, &layout, poly, &claims, &at)
                    } else if legacy {
                        legacy_emit_weight_at(&mut b, &layout, poly, &claims, &at)
                    } else {
                        let plan = weight_plan(&layout, poly, |column| claims[column].point);
                        kc_body::stacked::emit_weight_at(&mut b, plan.as_ref(), &claims, &at)
                    };
                    census_hook::ON.with(|o| o.set(false));
                    let marks = census_hook::MARKS.with(|m| std::mem::take(&mut *m.borrow_mut()));
                    format!("{:?} {:?}", b.instrs(), marks)
                };
                assert_eq!(run(true), run(false), "{heights:?} poly {poly}");
            }
        }
    }
}
