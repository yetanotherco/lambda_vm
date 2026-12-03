//! Emit `stacked_eval::verify`. Absorb column values before drawing their batching challenge, then
//! pass the stacked weight into each opening chain.
//!
//! ```text
//!     Σ_c  w_c · eq(corner_c, high) · eq(point_c, low)
//! ```
//!
//! The corner is the column's constant prefix; the claim point supplies the low-coordinate
//! equality. Keep one transcript across the chains.

use multilinear::stacking::StackedLayout;
use multilinear::whir::Domain;

use crate::tables::types::{FEE, GoldilocksField};

use super::algebraic_commit::leaf_capacity;
use super::builder::{Cell, Ext, LfmBuilder};
use super::edsl::WrapDigest;
use super::instr::Addr;
use super::whir_chain::{
    ChainRoundWires, ChainShape, chain_grind_perms, chain_opening_perms, chain_shape_rows,
    chain_sponge, emit_verify_grouped, emit_verify_weighted,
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
use super::word::{LfmWord, ext_word};

/// Use the caller's shared `γ` powers as column weights. They must come from the challenge drawn
/// after the column-value absorbs.
#[derive(Clone, Copy)]
pub struct ColumnClaim<'a> {
    pub point: &'a [Ext],
    pub weight: Ext,
}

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

    let mut reads_a_zero = vec![false; layout.n_stack()];
    for &column in &columns {
        for (position, bit) in placements[column].prefix_bits().iter().enumerate() {
            if !bit {
                reads_a_zero[position] = true;
            }
        }
    }
    let shared_subs = reads_a_zero.iter().filter(|seen| **seen).count();

    let mut seen_groups: Vec<usize> = Vec::new();
    let mut group_rows = 0;
    for &column in &columns {
        if !seen_groups.contains(&group_of[column]) {
            seen_groups.push(group_of[column]);
            group_rows += eq_eval_rows_again(placements[column].num_vars) + 1;
        }
    }

    let column_rows: usize = columns
        .iter()
        .map(|&column| prefix_len(layout, column).max(1))
        .sum();

    shared_subs + group_rows + column_rows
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

    let mut not_at: Vec<Option<Ext>> = vec![None; at.len()];
    let mut one: Option<Ext> = None;
    let mut total: Option<Ext> = None;

    for (_, members) in &groups {
        let leader = members[0];
        let prefix = prefix_len(layout, leader);
        assert_eq!(
            claims[leader].point.len(),
            placements[leader].num_vars,
            "a column is claimed on its own cube"
        );
        let eq_low = emit_eq_eval(b, claims[leader].point, &at[prefix..]);

        let mut inner: Option<Ext> = None;
        for &column in members {
            let mut indicator: Option<Ext> = None;
            for (position, bit) in placements[column].prefix_bits().iter().enumerate() {
                let factor = if *bit {
                    at[position]
                } else {
                    match not_at[position] {
                        Some(cached) => cached,
                        None => {
                            let unit = *one.get_or_insert_with(|| b.ext_const(&FEE::one()));
                            let complement = b.esub(unit, at[position]);
                            not_at[position] = Some(complement);
                            complement
                        }
                    }
                };
                indicator = Some(match indicator {
                    None => factor,
                    Some(acc) => b.emul(acc, factor),
                });
            }
            // A column filling the whole stack has an empty indicator, which is
            // the interned `1` — so the fold below is one row either way.
            let indicator =
                indicator.unwrap_or_else(|| *one.get_or_insert_with(|| b.ext_const(&FEE::one())));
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

/// One stacked polynomial's side of the proof, as wires.
pub struct StackedPolyWires<'a> {
    /// Its chain, one entry per scheduled round.
    pub rounds: &'a [ChainRoundWires<'a>],
    /// Its commitment root, as a word. Unpacked by the wrapper, because the
    /// wrapper is what holds it.
    pub root: Cell,
    /// The value its chain folds down to.
    pub final_value: Ext,
}

impl<'a> StackedPolyWires<'a> {
    /// The one-polynomial chain these wires are.
    pub fn as_chain(&'a self) -> StackedChainWires<'a> {
        StackedChainWires {
            rounds: self.rounds,
            roots: std::slice::from_ref(&self.root),
            final_value: self.final_value,
        }
    }
}

/// One chain of a stacked opening, as wires: per polynomial under
/// [`multilinear::whir_chain::GroupFold::PerPoly`], or per run of
/// [`ChainShape::chains`] under `Indexed` (D-ONECHAIN).
pub struct StackedChainWires<'a> {
    /// Its rounds, one entry per scheduled round of the run's shape.
    pub rounds: &'a [ChainRoundWires<'a>],
    /// Polynomials authenticate against the group's previously absorbed roots in program-fixed slot
    /// order. Each root spans `shape.digest_words` cells.
    pub roots: &'a [Cell],
    /// The value its chain folds down to.
    pub final_value: Ext,
}

/// Batch the run's columns with one sequence of `γ` powers. Count a multiply for the first column
/// too: its weight is a wire, and a later run need not start at `γ⁰`.
fn emit_claimed(
    b: &mut LfmBuilder,
    layout: &StackedLayout,
    run: std::ops::Range<usize>,
    values: &[Ext],
    weights: &[Ext],
) -> Ext {
    let mut claimed: Option<Ext> = None;
    for column in run.flat_map(|poly| columns_of(layout, poly)) {
        claimed = Some(match claimed {
            None => b.emul(weights[column], values[column]),
            Some(acc) => b.emul_add(weights[column], values[column], acc),
        });
    }
    claimed.unwrap_or_else(|| b.ext_const(&FEE::zero()))
}

/// Absorb all column values before drawing `γ` so the claims cannot adapt to the batching
/// challenge. Pass the same transcript from that draw through every chain. Give each column its
/// claim-point wires so [`emit_weight_at`] can share equality factors. Returns `γ` for the host
/// replay comparison.
#[allow(clippy::too_many_arguments)]
pub fn emit_stacked_verify(
    b: &mut LfmBuilder,
    transcript: &mut WhirTranscript,
    layout: &StackedLayout,
    polys: &[StackedPolyWires<'_>],
    points: &[&[Ext]],
    values: &[Ext],
    shape: &ChainShape,
    domain: &Domain<GoldilocksField>,
) -> Ext {
    assert_eq!(
        polys.len(),
        layout.num_polys(),
        "one chain per stacked polynomial"
    );
    let chains: Vec<StackedChainWires<'_>> = polys.iter().map(StackedPolyWires::as_chain).collect();
    emit_stacked_verify_chains(
        b, transcript, layout, &chains, points, values, None, shape, domain,
    )
}

/// Follow the host's `stacked_eval::index_chains`. A singleton uses [`emit_verify_weighted`]. A
/// grouped run uses [`emit_verify_grouped`] with the batched claim and slot-weighted sum of its
/// polynomial weights, evaluated at the data coordinates.
///
/// Commit-time answers add a challenge `γ'` after the batching draw. Weight each answer and its
/// point equality by `γ'^(i+1)` at polynomial slot `i`.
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

    for value in values {
        transcript.absorb_ext(b, *value);
    }
    let gamma = transcript.sample_ext(b);
    let weights = emit_challenge_powers(b, gamma, values.len());

    let claims: Vec<ColumnClaim<'_>> = (0..values.len())
        .map(|column| ColumnClaim {
            point: points[column],
            weight: weights[column],
        })
        .collect();
    // The commit-time answers' batching, drawn after the claims' as the host
    // draws it, and each polynomial's scale `γ'^(i+1)`.
    let ood = ood.map(|ood| {
        assert_eq!(
            ood.answers.len(),
            layout.num_polys(),
            "one answer per stacked polynomial"
        );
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
            .map(|cells| RootLanes::unpack(b, WrapDigest::from_cells(cells)))
            .collect();
        let mut claimed = emit_claimed(b, layout, run.clone(), values, &weights);
        if let Some((wires, scales)) = ood.as_ref() {
            for i in run.clone() {
                claimed = b.emul_add(scales[i], wires.answers[i], claimed);
            }
        }
        let ood = &ood;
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
                    let weight = emit_weight_at(b, layout, i, &claims, at);
                    match ood.as_ref() {
                        Some((wires, scales)) => {
                            let eq = emit_eq_eval(b, wires.point, at);
                            b.emul_add(scales[i], eq, weight)
                        }
                        None => weight,
                    }
                },
            );
            continue;
        }
        let run_shape = shape.run(run.len());
        let (k0, m) = (run_shape.schedule[0], run_shape.index_vars());
        emit_verify_grouped(
            b,
            transcript,
            chain.rounds,
            &roots,
            chain.final_value,
            claimed,
            &run_shape,
            domain,
            |b, at, eqs| {
                // Each polynomial's weight at the data challenges, the index
                // left out where round 0 bound it.
                let data: Vec<Ext> = at[..k0].iter().chain(&at[k0 + m..]).copied().collect();
                #[cfg(test)]
                let faulted = weight_faults(b, &at[k0..k0 + m], eqs);
                #[cfg(test)]
                let eqs: &[Ext] = &faulted;
                let mut total: Option<Ext> = None;
                for (eq, poly) in eqs.iter().zip(run.clone()) {
                    let weight = emit_weight_at(b, layout, poly, &claims, &data);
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
                #[cfg(test)]
                let total = absent_slot_fault(b, &at[k0..k0 + m], eqs.len(), total);
                total
            },
        );
    }

    gamma
}

/// Test only: the final weight's `eq(ρ, p)`s under the weight faults of
/// [`super::whir_chain::onechain_faults`] — `ρ` reversed, or the index factor
/// dropped (every slot's `eq` one).
#[cfg(test)]
fn weight_faults(b: &mut LfmBuilder, rho: &[Ext], eqs: &[Ext]) -> Vec<Ext> {
    use super::whir_chain::onechain_faults::{Fault, get};
    let one = b.ext_const(&FEE::one());
    match get() {
        Fault::SwapRhoInWeight => {
            let swapped: Vec<Ext> = rho.iter().rev().copied().collect();
            super::whir_chain::emit_eq_index(b, &swapped, eqs.len(), one)
        }
        Fault::DropIndexFactor => vec![one; eqs.len()],
        _ => eqs.to_vec(),
    }
}

/// Test only: under `AbsentSlotWeightOne`, the weight plus `eq(ρ, p)` for
/// every absent slot `p ≥ trees`, as if each held a weight of one.
#[cfg(test)]
fn absent_slot_fault(b: &mut LfmBuilder, rho: &[Ext], trees: usize, total: Ext) -> Ext {
    use super::whir_chain::onechain_faults::{Fault, get};
    if get() != Fault::AbsentSlotWeightOne {
        return total;
    }
    let one = b.ext_const(&FEE::one());
    let slots = 1usize << rho.len();
    super::whir_chain::emit_eq_index(b, rho, slots, one)[trees..]
        .iter()
        .fold(total, |acc, eq| b.eadd(acc, *eq))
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

    /// ★ The `LFM_CONST` words this leg OWNS, deduplicated — the two kinds it
    /// can name:
    ///
    /// - `FEE::one()`, ONE row for the whole program. [`emit_challenge_powers`]
    ///   seeds its accumulator with it, [`emit_weight_at`] reaches for it for
    ///   `1 − at_j` and for a full-height column's empty indicator, and every
    ///   chain's `emit_verify_weighted` interns it as its `one`; the pool is
    ///   keyed on the canonical word (`builder.rs:170-181`), so they are one row
    ///   between them.
    /// - `leaf_capacity(felts)` per hash of the THREADED schedule.
    ///   `algebraic_leaf_hash` interns it for the leaf it is about to hash
    ///   (`edsl.rs:676-692`), so a program pays one per distinct leaf length —
    ///   and, because the word carries `felts % RATE_FELTS`, lengths sharing
    ///   that residue share the row. No per-hash form can see this; it is taken
    ///   off the finished schedule, the way `table_verify_cost` takes it.
    ///
    /// The chains' OTHER constants are not named here, for the same reason
    /// `chain_rows` does not name them.
    pub fn own_constants(&self) -> Vec<LfmWord> {
        let mut words: Vec<LfmWord> = vec![ext_word(&FEE::one())];
        for hash in self.schedule.hashes() {
            let word = leaf_capacity(hash.felts());
            if !words.contains(&word) {
                words.push(word);
            }
        }
        words
    }
}

/// ★ INSTRUCTIONS and permutations [`emit_stacked_verify`] costs, every term by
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
