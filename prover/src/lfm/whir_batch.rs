//! Replay `verify_argue` with the host's `argue_plan`. Each bin shares a GKR ladder and all tables
//! share one constraint sumcheck. Only shifted tables need a reduction. The bins fix the transcript
//! order, so derive challenges from that transcript. The caller checks preprocessing, bus balance
//! and openings.

use multilinear::claim_reduce::FactorSource;
use multilinear::gkr_lockstep::{LadderStep, Relation, ladder_steps};
use multilinear::whir_chain::GkrLadder;
use stark::multilinear_table::{ArguePlan, weight_slots};

use crate::tables::types::FEE;

use super::builder::{Ext, LfmBuilder};
use super::whir_air::{combine_rows, emit_combine};
use super::whir_bus::{BusInputs, Cost, claim_statements_cost, eq_evals_cost};
use super::whir_poly::{
    challenge_powers_rows, emit_challenge_powers, emit_eq_eval, emit_sumcheck_rounds,
    eq_eval_rows_again, sumcheck_round_rows,
};
use super::whir_reduce::{REDUCE_DEGREE, ReduceWires, claim_reduce_rows, emit_claim_reduce_verify};
use super::whir_table::{
    TableCost, TableShape, dag_constant_rows, emit_selector, newton_constants, selector_cost, weave,
};
use super::whir_transcript::{
    COORDINATES_PER_EXT, SpongeEntry, SpongeSchedule, WhirTranscript, absorb_unpack_rows,
    sample_ext_rows,
};

/// Rows an `assert_eq_ext` lowers to (`builder.rs:289-292`).
const ASSERT_ROWS: usize = 2;

/// One ladder step as wires: the shared sumcheck's rounds (as many as the
/// step's parent layer has variables, each of the step's degree in
/// evaluations) and every active tree's halves — one under a one-layer
/// relation, `h₀` then `h₁` under a two-layer one
/// ([`multilinear::gkr_lockstep::ladder_steps`]).
pub type LadderStepWires = kc_body::hint::LadderStepWires<LfmBuilder>;

/// The `BatchedArgue` as wires. Every field is proof data.
pub struct BatchedArgueWires<'a> {
    /// Per tree, `(p, q)`: one a table, or one for each chunk of a table the
    /// plan cuts ([`ArguePlan::chunks`]), table order then chunk order.
    pub bus_outputs: &'a [(Ext, Ext)],
    /// Per bin, per step.
    pub gkr: &'a [Vec<LadderStepWires>],
    /// `n_max` rounds of `D_max` evaluations.
    pub constraint: &'a [Vec<Ext>],
    /// Per table, its committed factors' values at `r_{<n_T}`.
    pub factor_values: &'a [Vec<Ext>],
    /// Per table, its reduction: present exactly for a table with a shift.
    pub reduces: &'a [Option<ReduceWires<'a>>],
}

/// What the leg leaves per table.
pub struct BatchedVerdictWires {
    /// Per table, its bus output: its one tree's, or — a cut table — its
    /// chunks' fractions added, `Σ p_j/q_j` as one `(p, q)`.
    pub bus_outputs: Vec<(Ext, Ext)>,
    /// Per table, the point its columns are claimed at and their values.
    pub tables: Vec<(Vec<Ext>, Vec<Ext>)>,
}

/// `Σ_a w_{2a}·N_a + w_{2a+1}·Q_a` over a step's trees with `w_0` the literal
/// one, `(N_a, Q_a)` a one-layer tree's half's fraction (3 rows) or a
/// two-layer tree's `(N₀D₁ + N₁D₀, D₀D₁)` over its two halves (9 rows): the
/// host's `step_relation`. Each tree adds two rows to fold, the first one.
#[cfg(test)]
pub(crate) fn emit_relation(
    b: &mut LfmBuilder,
    weights: &[Ext],
    relations: &[(usize, Relation)],
    halves: &[[Ext; 4]],
) -> Ext {
    let relations: Vec<(usize, kc_body::ladder::Relation)> = relations
        .iter()
        .map(|&(a, r)| (a, kc_relation(r)))
        .collect();
    kc_body::ladder::emit_relation(b, weights, &relations, halves)
}

/// A relation as the body's ([`kc_body::ladder::Relation`]).
fn kc_relation(r: Relation) -> kc_body::ladder::Relation {
    match r {
        Relation::Single => kc_body::ladder::Relation::Single,
        Relation::Double => kc_body::ladder::Relation::Double,
    }
}

/// Rows [`emit_relation`] emits for a step's relations.
fn relation_rows(relations: &[(usize, Relation)]) -> usize {
    relations
        .iter()
        .map(|&(_, relation)| match relation {
            Relation::Single => 5,
            Relation::Double => 11,
        })
        .sum::<usize>()
        - 1
}

/// Rows the step's trees' next claims take: two lines a one-layer tree, six
/// (the plane: two lines at `c₁` and one at `c₂`, for `p` and for `q`) a
/// two-layer tree; two rows a line.
fn descend_rows(relations: &[(usize, Relation)]) -> usize {
    relations
        .iter()
        .map(|&(_, relation)| match relation {
            Relation::Single => 4,
            Relation::Double => 12,
        })
        .sum()
}

/// `lo + c·(hi − lo)`.
#[cfg(test)]
pub(crate) fn emit_line(b: &mut LfmBuilder, lo: Ext, hi: Ext, c: Ext) -> Ext {
    kc_body::ladder::emit_line(b, lo, hi, c)
}

/// A cut table's chunk claims, all at one point `P`, combined at `s'` into
/// the claim of its one padded tree at `s' ‖ P` — the host's
/// `combine_chunk_claims`: `p̃ = Σ_{j<c} eq(s', j)·p̃_j` and
/// `q̃ = Σ_{j<c} eq(s', j)·q̃_j + Σ_{c≤j<2^ℓ} eq(s', j)`. `c + 1 + ℓ + 2·(2^ℓ − 1)
/// + c + 2^ℓ − c` rows (the eq table's seed is a constant).
#[cfg(test)]
pub(crate) fn emit_combine_chunks(
    b: &mut LfmBuilder,
    chunks: &[(Vec<Ext>, Ext, Ext)],
    combine: &[Ext],
) -> (Vec<Ext>, Ext, Ext) {
    // One height in one bin: the ladder left every chunk at the same wires.
    assert!(
        chunks.iter().all(|(at, _, _)| at.len() == chunks[0].0.len()
            && at.iter().zip(&chunks[0].0).all(|(x, y)| x.0 == y.0)),
        "a cut table's chunks end at one point"
    );
    kc_body::ladder::emit_combine_chunks(b, chunks, combine)
}

/// A cut table's chunk outputs as one fraction: `p/q = Σ_j p_j/q_j`, three rows
/// a chunk after the first.
pub(crate) fn emit_add_fractions(b: &mut LfmBuilder, outputs: &[(Ext, Ext)]) -> (Ext, Ext) {
    kc_body::ladder::emit_add_fractions(b, outputs)
}

/// Emit `verify_argue` using the shared challenges drawn by the roots block and the host plan over
/// the table shapes.
#[allow(clippy::too_many_arguments)]
#[allow(
    private_interfaces,
    reason = "Tap stays crate-internal; the PoC keeps this entry point pub"
)]
pub fn emit_batched_argue(
    b: &mut LfmBuilder,
    transcript: &mut WhirTranscript,
    proof: &BatchedArgueWires<'_>,
    shapes: &[TableShape<'_>],
    plan: &ArguePlan,
    ladder: GkrLadder,
    z: Ext,
    alpha_powers: &[Ext],
    beta: Ext,
    cap: Option<usize>,
    entry: Option<Tap<'_>>,
) -> BatchedVerdictWires {
    let _cs = super::builder::census_hook::Scope::new("emit_batched_argue");
    let n = shapes.len();
    assert_eq!(plan.shapes.len(), n, "the plan is over these tables");
    assert_eq!(
        proof.bus_outputs.len(),
        plan.trees(),
        "one bus output per tree"
    );
    assert_eq!(proof.gkr.len(), plan.bins.len(), "one ladder per bin");
    assert_eq!(proof.factor_values.len(), n, "factor values per table");
    assert_eq!(proof.reduces.len(), n, "a reduction slot per table");

    // ── G ──
    let (claims, outputs) = emit_ladders(
        b,
        transcript,
        proof.bus_outputs,
        proof.gkr,
        plan,
        ladder,
        cap,
    );
    #[cfg(test)]
    super::verify_stamps::poc_mark(|| "gkr".into(), b.emitted());
    let pairs: Vec<TablePairWires<'_>> = shapes
        .iter()
        .zip(&claims)
        .map(|(shape, claim)| TablePairWires {
            global: Some(PairWires {
                claim,
                bus: shape.bus,
                z,
                alpha_powers,
            }),
            local: None,
        })
        .collect();
    let tables = emit_argue_rest_xi(
        b, transcript, proof, shapes, plan, &pairs, false, beta, None, entry,
    );
    BatchedVerdictWires {
        bus_outputs: outputs,
        tables,
    }
}

/// One bus pair of a table in the C phase, as wires: the claim its class's
/// ladders left (`(point, p̃, q̃)`), its interactions in that class, and the
/// class's challenges.
#[derive(Clone, Copy)]
pub(crate) struct PairWires<'a> {
    pub(crate) claim: &'a (Vec<Ext>, Ext, Ext),
    pub(crate) bus: &'a [stark::multilinear_logup::InteractionShape<
        crate::tables::types::GoldilocksExtension,
    >],
    pub(crate) z: Ext,
    pub(crate) alpha_powers: &'a [Ext],
}

/// A table's bus pairs in the C phase — the host's `TablePairs`: the
/// global pair at `λ, λ²` and the local pair at `λ³, λ⁴`, each when the
/// table has an interaction in that class. Every table has at least one.
#[derive(Clone, Copy)]
pub(crate) struct TablePairWires<'a> {
    pub(crate) global: Option<PairWires<'a>>,
    pub(crate) local: Option<PairWires<'a>>,
}

/// A tree's (or a cut table's combined) claim after its ladder: its point,
/// `p̃` and `q̃`.
pub(crate) type ClassClaim = (Vec<Ext>, Ext, Ext);

/// For each bin, absorb its tree outputs, verify the ladder and combine each cut table's chunk
/// claims at its own `s'`. Return each plan entry's point, claim and output. `cap`: route 2's
/// bounded form, each bin's steps in `cap` counted slots ([`kc_body::ladder`], the ladder
/// [`GkrLadder::DoubleC2`] only); `None`, the straight ladder.
pub(crate) fn emit_ladders(
    b: &mut LfmBuilder,
    transcript: &mut WhirTranscript,
    bus_outputs: &[(Ext, Ext)],
    gkr: &[Vec<LadderStepWires>],
    plan: &ArguePlan,
    ladder: GkrLadder,
    cap: Option<usize>,
) -> (Vec<ClassClaim>, Vec<(Ext, Ext)>) {
    let plan = ladder_plan(plan, ladder, cap);
    kc_body::ladder::emit_ladders(b, transcript, &plan, bus_outputs, gkr)
}

/// Each counted bin's slot count (its steps and inert slots) of `plans`' ladders under `form` and
/// `cap` ([`ladder_plan`]): what fixes the counted form's code constants
/// ([`super::whir_block::kc_code_words`]).
pub(crate) fn counted_totals(
    plans: &[&ArguePlan],
    form: GkrLadder,
    cap: Option<usize>,
) -> Vec<usize> {
    plans
        .iter()
        .flat_map(|plan| {
            ladder_plan(plan, form, cap)
                .bins
                .into_iter()
                .filter_map(|bin| bin.counted.map(|(dead, _)| bin.schedule.len() + dead))
        })
        .collect()
}

/// The ladders' plan ([`kc_body::ladder::LadderPlan`]): each bin's trees, their input
/// variables and the host's step schedule (from the heights and the format alone), the bounded
/// form's inert slots and live count, and each table's trees.
pub(crate) fn ladder_plan(
    plan: &ArguePlan,
    form: GkrLadder,
    cap: Option<usize>,
) -> kc_body::ladder::LadderPlan<crate::tables::types::FE> {
    use kc_body::ladder::{BinPlan, LadderPlan, StepPlan, TableTrees};
    let bins = plan
        .bins
        .iter()
        .map(|bin| {
            let members: Vec<(usize, usize)> = bin
                .iter()
                .flat_map(|&t| {
                    let first = plan.first_tree(t);
                    (0..plan.chunks[t].count).map(move |j| (t, first + j))
                })
                .collect();
            let heights: Vec<usize> = members.iter().map(|&(t, _)| plan.tree_vars(t)).collect();
            let schedule: Vec<StepPlan> = ladder_steps(&heights, form)
                .into_iter()
                .map(|step| StepPlan {
                    parent: step.parent,
                    degree: step.degree,
                    relations: step
                        .relations
                        .iter()
                        .map(|&(a, r)| (a, kc_relation(r)))
                        .collect(),
                })
                .collect();
            // Route 2: the bin's steps after its first as counted slots, `dead` inert slots past
            // them; every step draws `c₂` (`DoubleC2`).
            let m = schedule.len();
            let counted: Option<usize> = (form.c2_every_step() && m >= 1)
                .then(|| match cap {
                    Some(cap) => {
                        assert!(m <= cap, "the plan admits only bins within the capacity");
                        Some(cap - m)
                    }
                    None => bounded_dead_steps(),
                })
                .flatten();
            BinPlan {
                tables: bin.clone(),
                members,
                heights,
                schedule,
                counted: counted.map(|dead| (dead, crate::tables::types::FE::from(m as u64))),
            }
        })
        .collect();
    LadderPlan {
        bins,
        tables: (0..plan.shapes.len())
            .map(|t| TableTrees {
                count: plan.chunks[t].count,
                first: plan.first_tree(t),
                combine_vars: plan.chunks[t].combine_vars(),
            })
            .collect(),
        trees: plan.trees(),
        c2_every_step: form.c2_every_step(),
        double_degree: Relation::Double.degree(),
    }
}

#[cfg(test)]
thread_local! {
    /// Test only (route 2, R3): on this thread, each bin's two-layer ladder runs its steps after
    /// the first as the bounded counted form ([`kc_body::ladder`]) with this many dead slots.
    pub(crate) static BOUNDED_DEAD_STEPS: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

fn bounded_dead_steps() -> Option<usize> {
    #[cfg(test)]
    {
        BOUNDED_DEAD_STEPS.with(std::cell::Cell::get)
    }
    #[cfg(not(test))]
    {
        None
    }
}

/// The ladders' messages a class carries: every tree's output and one
/// ladder a bin.
#[cfg(test)]
struct LadderWires<'a> {
    bus_outputs: &'a [(Ext, Ext)],
    gkr: &'a [Vec<LadderStepWires>],
}

/// Match `verify_argue_classed`: draw `ξ`, absorb the global and then local claims in table order,
/// and draw `λ`. Batch with `λ^{5t}` for local lookups and `λ^{3t}` otherwise. At the sumcheck
/// point, rebuild each table's rules with its own equality weights, absorb factor values and reduce
/// shifted claims.
#[allow(clippy::too_many_arguments)]
#[allow(dead_code, reason = "kept for the route-2 pieces that call it next")]
pub(crate) fn emit_argue_rest(
    b: &mut LfmBuilder,
    transcript: &mut WhirTranscript,
    proof: &BatchedArgueWires<'_>,
    shapes: &[TableShape<'_>],
    plan: &ArguePlan,
    pairs: &[TablePairWires<'_>],
    local: bool,
    beta: Ext,
) -> Vec<(Vec<Ext>, Vec<Ext>)> {
    let _cs = super::builder::census_hook::Scope::new("emit_argue_rest");
    emit_argue_rest_xi(
        b, transcript, proof, shapes, plan, pairs, local, beta, None, None,
    )
}

/// Route 2, piece 10: the phase-C tap. `fork` receives the transcript exactly as phase C's last
/// constraint round left it (before the factor absorb); with `replace` the argue does not absorb
/// the factor values (the caller's carried absorb does, from `fork`: B7a's replacing mode).
pub(crate) struct Tap<'a> {
    pub fork: &'a mut Option<WhirTranscript>,
    pub replace: bool,
    /// Review R-ROUTE2-PHASEC-LEAF L1: phase C's native values, for the data-shape differential.
    pub native: &'a mut Option<NativePhaseC>,
}

/// Phase C's native values at the tap (review R-ROUTE2-PHASEC-LEAF L1): `λ`, the claimed sum, the
/// residual, each table's padded term (before its `λ^{s·t}` weight) and the rebuilt sum.
#[derive(Clone, Debug)]
pub(crate) struct NativePhaseC {
    pub lambda: Ext,
    pub claimed: Ext,
    pub residual: Ext,
    pub terms: Vec<Ext>,
    pub rebuilt: Ext,
}

/// Route 2, B7a: phase G's results handed to a walk by a routed stream
/// ([`super::route2_routing::emit_routed_group_g`]): each class member's claim and output, and
/// `ξ` already drawn on the stream's transcript pair (the walk's transcript is the pair collapsed).
pub(crate) struct RoutedG {
    pub claims: Vec<ClassClaim>,
    pub outputs: Vec<(Ext, Ext)>,
    pub xi: Vec<Ext>,
}

/// [`emit_argue_rest`] with `ξ` drawn by the caller when `xi` is given (route 2: after a routed
/// stream, `ξ` comes from its transcript pair).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_argue_rest_xi(
    b: &mut LfmBuilder,
    transcript: &mut WhirTranscript,
    proof: &BatchedArgueWires<'_>,
    shapes: &[TableShape<'_>],
    plan: &ArguePlan,
    pairs: &[TablePairWires<'_>],
    local: bool,
    beta: Ext,
    xi: Option<Vec<Ext>>,
    entry: Option<Tap<'_>>,
) -> Vec<(Vec<Ext>, Vec<Ext>)> {
    // The value-blind body's ([`kc_body::argue::emit_argue_rest`]) when this group draws its own
    // `ξ` and taps nothing; route 2 (a routed `ξ`, a tap), a local mutant and KC_LEGACY keep the
    // pre-port form below.
    if xi.is_none() && entry.is_none() && !argue_fault() && !super::whir_block::kc_legacy() {
        return emit_argue_rest_body(b, transcript, proof, shapes, plan, pairs, local, beta);
    }
    let _cs = super::builder::census_hook::Scope::new("emit_argue_rest_xi");
    let n = shapes.len();
    assert_eq!(plan.shapes.len(), n, "the plan is over these tables");
    assert_eq!(pairs.len(), n, "one pair set per table");
    assert!(
        pairs
            .iter()
            .all(|p| p.global.is_some() || p.local.is_some()),
        "every table argues in a class"
    );
    assert!(
        local || pairs.iter().all(|p| p.local.is_none()),
        "a local pair only in a group that argues local lookups"
    );
    assert_eq!(proof.factor_values.len(), n, "factor values per table");
    assert_eq!(proof.reduces.len(), n, "a reduction slot per table");

    // ── C: one front-loaded sumcheck ──
    let xi: Vec<Ext> = match xi {
        Some(xi) => {
            assert_eq!(xi.len(), plan.num_vars, "n_max draws of ξ");
            xi
        }
        None => (0..plan.num_vars)
            .map(|_| {
                let _s = super::builder::census_hook::Scope::new("xi_draw");
                transcript.sample_ext(b)
            })
            .collect(),
    };
    for pair in pairs
        .iter()
        .filter_map(|p| p.global)
        .chain(pairs.iter().filter_map(|p| p.local))
    {
        let _s = super::builder::census_hook::Scope::new("xi_pair_absorb");
        let (_, p, q) = pair.claim;
        transcript.absorb_ext(b, *p);
        transcript.absorb_ext(b, *q);
    }
    let lambda = transcript.sample_ext(b);
    assert_eq!(proof.constraint.len(), plan.num_vars, "n_max rounds");
    // The rounds as the body crate's piece (its `xi_round` scopes inside).
    let r = kc_body::argue::emit_xi_rounds(b, transcript, proof.constraint, plan.degree);

    let lambda2 = b.emul(lambda, lambda);
    let lambda3 = b.emul(lambda2, lambda);
    // A table's share `λ^{st}`: stride 3 (`C, N, D`), or 5 in a group that
    // argues local lookups (`N^L, D^L` after them) — the host's
    // `table_weights`, by the group's kind, never by the table's.
    let (lambda4, stride) = if local {
        let lambda4 = b.emul(lambda3, lambda);
        let lambda5 = b.emul(lambda4, lambda);
        (Some(lambda4), lambda5)
    } else {
        (None, lambda3)
    };
    #[cfg(test)]
    let stride = match (local, super::whir_block::local_faults::get()) {
        (true, super::whir_block::local_faults::Fault::TodaysWeights) => lambda3,
        _ => stride,
    };
    let weights = emit_challenge_powers(b, stride, n);
    // `λ^j` for a pair's `j`: the global pair's `(1, 2)`, the local's `(3, 4)`.
    let pair_powers = |first: usize| -> (Ext, Ext) {
        match first {
            1 => (lambda, lambda2),
            _ => (lambda3, lambda4.expect("a local pair in a local group")),
        }
    };
    let mut claimed: Option<Ext> = None;
    for (t, pair) in pairs.iter().enumerate() {
        let _s = super::builder::census_hook::Scope::new("xi_claim_table");
        let mut inner: Option<Ext> = None;
        for (first, pair) in [(1, pair.global), (3, pair.local)] {
            let Some(pair) = pair else { continue };
            let (_, p, q) = pair.claim;
            let (lp, lq) = pair_powers(first);
            let with_p = match inner {
                None => b.emul(lp, *p),
                Some(acc) => b.emul_add(lp, *p, acc),
            };
            inner = Some(b.emul_add(lq, *q, with_p));
        }
        let inner = inner.expect("every table argues in a class");
        claimed = Some(match claimed {
            None => inner,
            Some(acc) => b.emul_add(weights[t], inner, acc),
        });
    }
    let claimed = claimed.expect("a proof argues a table");
    let residual = emit_sumcheck_rounds(b, claimed, proof.constraint, &r);
    #[cfg(test)]
    super::verify_stamps::poc_mark(|| format!("rounds nmax{}", plan.num_vars), b.emitted());

    // `Π_{j ≥ m} r_j` for each table's `m = n_T < n_max`, from the end.
    let lowest = shapes.iter().map(|s| s.num_vars).min().unwrap_or(0);
    let mut suffix: Vec<Option<Ext>> = vec![None; plan.num_vars + 1];
    for j in (lowest..plan.num_vars).rev() {
        let _s = super::builder::census_hook::Scope::new("xi_suffix");
        suffix[j] = Some(match suffix[j + 1] {
            None => r[j],
            Some(rest) => b.emul(r[j], rest),
        });
    }
    let max_roots = shapes.iter().map(|s| s.ir.num_roots()).max().unwrap_or(0);
    let betas = emit_challenge_powers(b, beta, max_roots);
    let mut rebuilt: Option<Ext> = None;
    let mut native_terms = Vec::with_capacity(n);
    for (t, shape) in shapes.iter().enumerate() {
        let _s = super::builder::census_hook::Scope::new("xi_rebuild");
        let padding = match suffix[shape.num_vars] {
            Some(padding) if shape.num_vars < plan.num_vars => Some(padding),
            _ => None,
        };
        let term = emit_table_term(
            b,
            shape,
            pairs[t],
            &proof.factor_values[t],
            &TermContext {
                r: &r,
                xi: &xi,
                betas: &betas,
                lambdas: [lambda, lambda2, lambda3],
                lambda4,
            },
            padding,
        );
        native_terms.push(term);
        #[cfg(test)]
        super::verify_stamps::poc_mark(|| format!("term t{t} nv{}", shape.num_vars), b.emitted());
        rebuilt = Some(match rebuilt {
            None => term,
            Some(acc) => b.emul_add(weights[t], term, acc),
        });
    }
    let rebuilt = rebuilt.expect("a proof argues a table");
    // The host's `BatchMismatch`.
    b.assert_eq_ext(rebuilt, residual);
    // Route 2: the fork the last constraint round left, for the carried opening's entry. In the
    // replacing mode the carried absorb (seed, factor occurrence, column occurrence) is the
    // caller's, from that fork: no factor absorb here.
    let mut replaced = false;
    if let Some(tap) = entry {
        *tap.fork = Some(transcript.clone());
        *tap.native = Some(NativePhaseC {
            lambda,
            claimed,
            residual,
            terms: native_terms,
            rebuilt,
        });
        replaced = tap.replace;
    }
    // Review R-ROUTE2-REPLACE L1, fail closed at emission: a replaced argue skips the factor
    // absorb, so a shifted table's claim reduction would run on a fork that never absorbed its
    // factor values. Admission refuses a shifted table first (`check_no_shift`); this holds
    // independently of it.
    assert!(
        !(replaced && plan.shapes.iter().any(|s| s.shifted)),
        "route 2: a replaced argue with a shifted table"
    );
    if !replaced {
        for values in proof.factor_values {
            for v in values {
                let _s = super::builder::census_hook::Scope::new("xi_factor_absorb");
                transcript.absorb_ext(b, *v);
            }
        }
    }

    // ── Rd ──
    let mut tables = Vec::with_capacity(n);
    for (t, shape) in shapes.iter().enumerate() {
        let _s = super::builder::census_hook::Scope::new("xi_rd_table");
        let at = &r[..shape.num_vars];
        let sources = shape.sources();
        let factor_values = &proof.factor_values[t];
        match (plan.shapes[t].shifted, &proof.reduces[t]) {
            (true, Some(reduce)) => {
                let reduced = emit_claim_reduce_verify(
                    b,
                    transcript,
                    reduce,
                    &sources,
                    factor_values,
                    at,
                    shape.num_columns,
                );
                tables.push((reduced.point, reduced.column_values));
            }
            (false, None) => {
                let columns = emit_direct_columns(b, &sources, factor_values, shape.num_columns);
                tables.push((at.to_vec(), columns));
            }
            _ => panic!("table {t}: a reduction is present exactly for a table with a shift"),
        }
    }
    #[cfg(test)]
    super::verify_stamps::poc_mark(|| "reduce".into(), b.emitted());
    tables
}

/// Whether a test's local mutant is on (the argue keeps its pre-port form under one).
fn argue_fault() -> bool {
    #[cfg(test)]
    {
        super::whir_block::local_faults::get() != super::whir_block::local_faults::Fault::None
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// The argue's recording places (tests: the PoC B marks and the term census notes), at the
/// positions the pre-port form records them.
struct ArgueHooks<'a, 'b> {
    #[cfg_attr(not(test), allow(dead_code))]
    shapes: &'b [TableShape<'a>],
}

impl<'s> kc_body::argue::ArgueProbe<LfmBuilder, super::whir_bus::BusShapes<'s>>
    for ArgueHooks<'_, '_>
{
    #[inline(always)]
    fn gkr(&mut self, _b: &LfmBuilder) {
        #[cfg(test)]
        super::verify_stamps::poc_mark(|| "gkr".into(), _b.emitted());
    }
    #[inline(always)]
    fn rounds(&mut self, _b: &LfmBuilder, _num_vars: usize) {
        #[cfg(test)]
        super::verify_stamps::poc_mark(|| format!("rounds nmax{_num_vars}"), _b.emitted());
    }
    #[inline(always)]
    fn term(&mut self, _b: &LfmBuilder, _t: usize) {
        #[cfg(test)]
        super::verify_stamps::poc_mark(
            || format!("term t{_t} nv{}", self.shapes[_t].num_vars),
            _b.emitted(),
        );
    }
    #[inline(always)]
    fn term_at(
        &mut self,
        _t: usize,
        _row_vars: usize,
        _padded: bool,
        _extras: bool,
        _global: Option<&super::whir_bus::BusShapes<'s>>,
        _local: Option<&super::whir_bus::BusShapes<'s>>,
    ) {
        #[cfg(test)]
        super::builder::census_hook::note(|| {
            let shape = &self.shapes[_t];
            let aff = |p: Option<&super::whir_bus::BusShapes<'_>>| {
                p.map_or(0, |p| super::whir_bus::affine_branch_key(p.0))
            };
            format!(
                "term roots{} bus{} cols{} vars{} row_vars{} pad{} g{} l{} x{} aff{:x}/{:x}",
                shape.ir.num_roots(),
                shape.bus.len(),
                shape.num_columns,
                shape.num_vars,
                _row_vars,
                u8::from(_padded),
                u8::from(_global.is_some()),
                u8::from(_local.is_some()),
                u8::from(_extras),
                aff(_global),
                aff(_local)
            )
        });
    }
    #[inline(always)]
    fn reduced(&mut self, _b: &LfmBuilder) {
        #[cfg(test)]
        super::verify_stamps::poc_mark(|| "reduce".into(), _b.emitted());
    }
}

/// The body's argue plan ([`kc_body::argue::ArguePlan`]) for these tables.
fn body_plan(plan: &ArguePlan, local: bool) -> kc_body::argue::ArguePlan {
    kc_body::argue::ArguePlan {
        num_vars: plan.num_vars,
        degree: plan.degree,
        local,
        shifted: plan.shapes.iter().map(|s| s.shifted).collect(),
    }
}

/// The body's argue plan and reduction wires for these tables.
fn body_argue_parts<'p>(
    plan: &ArguePlan,
    local: bool,
    reduces: &'p [Option<ReduceWires<'p>>],
) -> (
    kc_body::argue::ArguePlan,
    Vec<Option<kc_body::argue::Reduce<'p, Ext>>>,
) {
    (
        body_plan(plan, local),
        reduces
            .iter()
            .map(|r| r.as_ref().map(|r| (r.sumcheck, r.column_values)))
            .collect(),
    )
}

/// Each table's preprocessed leg as the body checks it, when every table's route is one the body
/// covers ([`super::whir_epoch::kc_leg`]).
fn body_legs(
    plans: &[super::whir_epoch::PreprocessedPlan<'_>],
    slots: &[&[usize]],
    shapes: &[TableShape<'_>],
) -> Option<Vec<kc_body::pre::Leg>> {
    (0..shapes.len())
        .map(|t| super::whir_epoch::kc_leg(&plans[t], slots[t], &shapes[t], shapes[t].num_vars))
        .collect()
}

/// A walk as the epoch reads it, from the body's.
fn table_walk(walk: kc_body::argue::Walk<Ext>) -> super::whir_epoch::TableWalk {
    super::whir_epoch::TableWalk {
        outputs: walk.outputs,
        points: walk.points,
        widths: walk.widths,
        values: walk.values,
        entry: None,
        native: None,
    }
}

/// [`emit_argue_rest_xi`] through the value-blind body: the tables as
/// [`kc_body::argue::TableIn`], each pair's interactions as [`super::whir_bus::BusShapes`].
#[allow(clippy::too_many_arguments)]
fn emit_argue_rest_body(
    b: &mut LfmBuilder,
    transcript: &mut WhirTranscript,
    proof: &BatchedArgueWires<'_>,
    shapes: &[TableShape<'_>],
    plan: &ArguePlan,
    pairs: &[TablePairWires<'_>],
    local: bool,
    beta: Ext,
) -> Vec<(Vec<Ext>, Vec<Ext>)> {
    use super::whir_bus::BusShapes;
    use kc_body::argue::{ArgueWires, Pair, TablePair};
    fn body_pair(p: Option<PairWires<'_>>) -> Option<Pair<'_, LfmBuilder, BusShapes<'_>>> {
        p.map(|p| Pair {
            claim: p.claim,
            bus: BusShapes(p.bus, None, None),
            z: p.z,
            alpha_powers: p.alpha_powers,
        })
    }
    let body_pairs: Vec<TablePair<'_, LfmBuilder, BusShapes<'_>>> = pairs
        .iter()
        .map(|p| TablePair {
            global: body_pair(p.global),
            local: body_pair(p.local),
        })
        .collect();
    let (body_plan, reduces) = body_argue_parts(plan, local, proof.reduces);
    kc_body::argue::emit_argue_rest(
        b,
        transcript,
        &mut ArgueHooks { shapes },
        &ArgueWires {
            constraint: proof.constraint,
            factor_values: proof.factor_values,
            reduces: &reduces,
        },
        shapes,
        &body_plan,
        &body_pairs,
        beta,
    )
}

/// The C phase's challenges a table's term reads: the constraint point `r` (its first `n_T`
/// coordinates are the table's row point), `ξ`, the `β` powers, `λ, λ², λ³` and, in a group that
/// argues local lookups, `λ⁴`.
#[derive(Clone, Copy)]
pub(crate) struct TermContext<'a> {
    pub(crate) r: &'a [Ext],
    pub(crate) xi: &'a [Ext],
    pub(crate) betas: &'a [Ext],
    pub(crate) lambdas: [Ext; 3],
    pub(crate) lambda4: Option<Ext>,
}

/// One table's term of the C phase's rebuilt sum ([`emit_argue_rest`]): its rules with its own
/// equality weights at its row point, plus each bus pair's numerator and denominator statements at
/// `λ^j`, times `padding` (`Π_{j ≥ n_T} r_j`) for a table shorter than the group. A pure function of
/// its inputs: route 2's typed slots evaluate it away from the group's fork.
pub(crate) fn emit_table_term(
    b: &mut LfmBuilder,
    shape: &TableShape<'_>,
    pair: TablePairWires<'_>,
    factor_values: &[Ext],
    ctx: &TermContext<'_>,
    padding: Option<Ext>,
) -> Ext {
    let _cs = super::builder::census_hook::Scope::new("emit_table_term");
    let num_vars = shape.num_vars;
    let at = &ctx.r[..num_vars];
    let mut public: Vec<Ext> = shape
        .ir
        .public_selectors()
        .iter()
        .map(|selector| emit_selector(b, *selector, at))
        .collect();
    public.push(emit_eq_eval(b, &ctx.xi[..num_vars], at));
    // Each pair's `eq` weight at its claim's row point, in pair order:
    // the weight slots after the zerocheck's.
    for pair in [pair.global, pair.local].into_iter().flatten() {
        let (claim_point, _, _) = pair.claim;
        let row_point = &claim_point[claim_point.len() - num_vars..];
        public.push(emit_eq_eval(b, row_point, at));
    }
    emit_table_term_at(
        b,
        shape,
        pair,
        factor_values,
        ctx,
        &public,
        num_vars,
        padding,
    )
}

/// [`emit_table_term`] after its public factors. `public` holds the table's selectors at its row
/// point, `eq(ξ, row point)` and each present pair's `eq(claim row point, row point)`, in that
/// order; each pair's claim point ends with `row_vars` row coordinates (zero when the caller
/// passes the interaction coordinates alone, as a route-2 slot of counted height does). Reads
/// `ctx`'s `β` powers and `λ` powers only.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_table_term_at(
    b: &mut LfmBuilder,
    shape: &TableShape<'_>,
    pair: TablePairWires<'_>,
    factor_values: &[Ext],
    ctx: &TermContext<'_>,
    public: &[Ext],
    row_vars: usize,
    padding: Option<Ext>,
) -> Ext {
    let _cs = super::builder::census_hook::Scope::new("emit_table_term_at");
    emit_table_term_at_with(
        b,
        shape,
        pair,
        factor_values,
        ctx,
        public,
        row_vars,
        padding,
        [None, None],
    )
}

/// [`emit_table_term_at`] with each class pair's per-interaction fingerprint extras (`[global,
/// local]`; route 2's D10, [`super::whir_bus::emit_claim_statements_with`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_table_term_at_with(
    b: &mut LfmBuilder,
    shape: &TableShape<'_>,
    pair: TablePairWires<'_>,
    factor_values: &[Ext],
    ctx: &TermContext<'_>,
    public: &[Ext],
    row_vars: usize,
    padding: Option<Ext>,
    extras: [Option<&[Ext]>; 2],
) -> Ext {
    let _cs = super::builder::census_hook::Scope::new("emit_table_term_at_with");
    super::builder::census_hook::note(|| {
        let aff =
            |p: Option<PairWires<'_>>| p.map_or(0, |p| super::whir_bus::affine_branch_key(p.bus));
        format!(
            "term roots{} bus{} cols{} vars{} row_vars{} pad{} g{} l{} x{} aff{:x}/{:x}",
            shape.ir.num_roots(),
            shape.bus.len(),
            shape.num_columns,
            shape.num_vars,
            row_vars,
            u8::from(padding.is_some()),
            u8::from(pair.global.is_some()),
            u8::from(pair.local.is_some()),
            u8::from(extras.iter().any(Option::is_some)),
            aff(pair.global),
            aff(pair.local)
        )
    });
    let [lambda, lambda2, lambda3] = ctx.lambdas;
    let pair_powers = |first: usize| -> (Ext, Ext) {
        match first {
            1 => (lambda, lambda2),
            _ => (lambda3, ctx.lambda4.expect("a local pair in a local group")),
        }
    };
    let betas = ctx.betas;
    let (weight_r, weight_z) = weight_slots(shape.kinds.len());
    let present: Vec<(usize, PairWires<'_>)> = [(1, pair.global), (3, pair.local)]
        .into_iter()
        .filter_map(|(first, pair)| pair.map(|pair| (first, pair)))
        .collect();
    let values = weave(shape.kinds, factor_values, public);
    let num_roots = shape.ir.num_roots();
    // A piece: its key the table's constraint program and each present pair's bus (their
    // literals by value), the factor count and the padding and extras flags; its ports the woven
    // factors, the `β` powers, each pair's `λ` powers, `z`, claim point's interaction part (the
    // body reads nothing past it, so the table's row count is not key), `α` powers and extras,
    // and the padding.
    let mut words = vec![shape.kinds.len() as u64, u64::from(padding.is_some())];
    let mut elits = Vec::new();
    kc_body::argue::put_table_key(shape, &mut words, &mut elits);
    for (first, pair) in &present {
        let extra = extras[usize::from(*first == 3)];
        words.extend([*first as u64, extra.map_or(0, |e| e.len() as u64 + 1)]);
        super::whir_bus::put_bus_key(pair.bus, &mut words, &mut elits);
    }
    let key = kc_body::piece::PieceKey {
        label: "table_term",
        words,
        lits: Vec::new(),
        elits,
    };
    let mut ports = kc_body::piece::Ports::<LfmBuilder>::new();
    ports.ext_run(&values);
    ports.ext_run(&betas[..num_roots]);
    for (first, pair) in &present {
        let (ln, ld) = pair_powers(*first);
        let point = &pair.claim.0;
        assert_eq!(
            point.len(),
            super::whir_bus::claim_point_vars(pair.bus.len(), row_vars),
            "the claim point spans the interaction bits and the rows"
        );
        ports.ext_run(&[ln, ld, pair.z]);
        ports.ext_run(&point[..point.len() - row_vars]);
        ports.ext_run(pair.alpha_powers);
        if let Some(e) = extras[usize::from(*first == 3)] {
            ports.ext_run(e);
        }
    }
    if let Some(p) = padding {
        ports.ext_run(&[p]);
    }
    let kc_body::piece::OutExt(out) = kc_body::KcBuild::piece(b, &key, &ports, |b, _| {
        let combined = emit_combine(b, shape.ir, &betas[..num_roots], &values);
        let zerocheck = b.emul(values[weight_r], combined);
        let mut value = zerocheck;
        for (k, (first, pair)) in present.iter().enumerate() {
            let (claim_point, _, _) = pair.claim;
            let bus = super::whir_bus::emit_claim_statements_with(
                b,
                pair.bus,
                &BusInputs {
                    claim_point,
                    num_row_vars: row_vars,
                    z: pair.z,
                    alpha_powers: pair.alpha_powers,
                    values: &values,
                    weight: weight_z + k,
                },
                extras[usize::from(*first == 3)],
            );
            let (ln, ld) = pair_powers(*first);
            value = b.emul_add(ln, bus.numerator, value);
            value = b.emul_add(ld, bus.denominator, value);
        }
        kc_body::piece::OutExt(match padding {
            Some(padding) => b.emul(value, padding),
            None => value,
        })
    });
    out
}

/// A table's column claims when every committed factor reads its column
/// unshifted: each column's claim is its factor's value, and a column read
/// twice must be claimed the same both times (an assert each).
pub(crate) fn emit_direct_columns(
    b: &mut LfmBuilder,
    sources: &[FactorSource],
    factor_values: &[Ext],
    num_columns: usize,
) -> Vec<Ext> {
    let _cs = super::builder::census_hook::Scope::new("emit_direct_columns");
    assert_eq!(sources.len(), factor_values.len(), "one value per factor");
    let mut columns: Vec<Option<Ext>> = vec![None; num_columns];
    for (source, value) in sources.iter().zip(factor_values) {
        assert_eq!(source.offset, 0, "an unshifted table");
        match columns[source.column] {
            Some(claimed) => b.assert_eq_ext(claimed, *value),
            None => columns[source.column] = Some(*value),
        }
    }
    columns
        .into_iter()
        .map(|c| c.expect("every column is read by a factor"))
        .collect()
}

/// Each of a bin's trees' input variables, in the ladder's order: each
/// table's chunks, in table order.
fn tree_heights(plan: &ArguePlan, bin: &[usize]) -> Vec<usize> {
    bin.iter()
        .flat_map(|&t| std::iter::repeat_n(plan.tree_vars(t), plan.chunks[t].count))
        .collect()
}

/// `absorb_ext` on both halves: one `Unpack` and three felts into the sponge.
fn absorb_ext(leg: &mut Cost, schedule: &mut SpongeSchedule, count: usize) {
    leg.ops(count * absorb_unpack_rows());
    for _ in 0..count {
        schedule.absorb(COORDINATES_PER_EXT);
    }
}

/// `sample_ext` on both halves: one `Pack` and three candidates.
fn draw_ext(leg: &mut Cost, schedule: &mut SpongeSchedule, count: usize) {
    leg.ops(count * sample_ext_rows());
    for _ in 0..count {
        schedule.draw_ext();
    }
}

/// ★ INSTRUCTIONS and permutations [`emit_batched_argue`] costs, from the
/// shapes, the plan and the ladder alone — every term by the emitter's own
/// shape:
///
/// - G, per bin: two absorbs per table; per step over layer `i` with `A`
///   active trees sending `H` halves at degree `d` (the host's
///   `ladder_steps`), a draw, `i` rounds of `d` absorbs and a draw, `4H`
///   absorbs and a draw (two when a tree descends two layers); then
///   `challenge_powers_rows(2A)`, `2A − 1` rows for the claim, `i` degree-`d`
///   rounds, `eq` over `i`, the relation (5 rows a one-layer tree, 11 a
///   two-layer one, less one), one `Mul` by `eq`, the assert, and the next
///   claims (4 rows a one-layer tree, 12 a two-layer one);
/// - C: `n_max` draws for `ξ`, `2|T|` absorbs, the `λ` draw, `n_max` rounds of
///   `D_max` absorbs and a draw; `λ²`, `λ³`, `challenge_powers_rows(|T|)`,
///   `3|T| − 1` rows for the claim, `n_max` degree-`D_max` rounds, the suffix
///   products (`n_max − min n_T − 1` rows when some table is short), the beta
///   ladder once at the widest table's roots; per table its selectors, two
///   `eq`s, `combine_rows` less its constants, one `Mul`, the bus statements,
///   two rows for the rule, one for the padding when short, one to fold (none
///   for the first); the assert; one absorb per factor value;
/// - Rd: a shifted table's `claim_reduce_rows` and sponge; an unshifted one's
///   asserts for columns read twice.
pub fn batched_argue_cost(
    shapes: &[TableShape<'_>],
    plan: &ArguePlan,
    ladder: GkrLadder,
    entry: SpongeEntry,
) -> TableCost {
    batched_argue_cost_capped(shapes, plan, ladder, entry, None)
}

/// [`batched_argue_cost`] with route 2's bounded ladder at `cap` ([`emit_ladders`]).
pub(crate) fn batched_argue_cost_capped(
    shapes: &[TableShape<'_>],
    plan: &ArguePlan,
    ladder: GkrLadder,
    entry: SpongeEntry,
    cap: Option<usize>,
) -> TableCost {
    let pairs: Vec<CostPairs<'_>> = shapes
        .iter()
        .map(|shape| CostPairs {
            global: Some(shape.bus),
            local: None,
        })
        .collect();
    let mut leg = Cost::default();
    let mut schedule = SpongeSchedule::new(entry);
    let mut degrees: Vec<usize> = Vec::new();
    ladders_cost(&mut leg, &mut schedule, &mut degrees, plan, ladder, cap);
    argue_rest_cost(
        &mut leg,
        &mut schedule,
        &mut degrees,
        shapes,
        plan,
        &pairs,
        false,
    );
    finish_cost(leg, schedule, degrees)
}

/// [`batched_argue_cost`] for a group under local lookups
/// ([`emit_argue_rest`] with `local`): G over the global class's plan
/// (`global`), then C and Rd over every table of `plan` with each table's
/// pairs. The local ladders run on the group's own sponge: their cost is
/// [`local_argue_cost`]'s.
pub(crate) fn batched_argue_cost_classed(
    shapes: &[TableShape<'_>],
    plan: &ArguePlan,
    global: &ArguePlan,
    pairs: &[CostPairs<'_>],
    ladder: GkrLadder,
    entry: SpongeEntry,
    cap: Option<usize>,
) -> TableCost {
    let mut leg = Cost::default();
    let mut schedule = SpongeSchedule::new(entry);
    let mut degrees: Vec<usize> = Vec::new();
    ladders_cost(&mut leg, &mut schedule, &mut degrees, global, ladder, cap);
    argue_rest_cost(
        &mut leg,
        &mut schedule,
        &mut degrees,
        shapes,
        plan,
        pairs,
        true,
    );
    finish_cost(leg, schedule, degrees)
}

/// A table's bus pairs as the cost reads them: its interactions in each
/// class it argues in.
#[derive(Clone, Copy)]
pub(crate) struct CostPairs<'a> {
    pub(crate) global: Option<
        &'a [stark::multilinear_logup::InteractionShape<
            crate::tables::types::GoldilocksExtension,
        >],
    >,
    pub(crate) local: Option<
        &'a [stark::multilinear_logup::InteractionShape<
            crate::tables::types::GoldilocksExtension,
        >],
    >,
}

impl<'a> CostPairs<'a> {
    fn count(&self) -> usize {
        usize::from(self.global.is_some()) + usize::from(self.local.is_some())
    }

    fn buses(
        &self,
    ) -> impl Iterator<
        Item = &'a [stark::multilinear_logup::InteractionShape<
            crate::tables::types::GoldilocksExtension,
        >],
    > {
        self.global.into_iter().chain(self.local)
    }
}

/// Phase G's cost over one class's `plan` ([`emit_ladders`]).
fn ladders_cost(
    leg: &mut Cost,
    schedule: &mut SpongeSchedule,
    degrees: &mut Vec<usize>,
    plan: &ArguePlan,
    ladder: GkrLadder,
    cap: Option<usize>,
) {
    for bin in &plan.bins {
        let heights = tree_heights(plan, bin);
        absorb_ext(leg, schedule, 2 * heights.len());
        let steps = ladder_steps(&heights, ladder);
        let m = steps.len();
        // Route 2's bounded form ([`kc_body::ladder`]): the steps after the first as `cap`
        // slots, the live ones on the schedule, the dead ones (nominal: every tree two layers)
        // each on a copy of the carried state, their compressions charged.
        let counted = cap.filter(|_| ladder.c2_every_step() && m >= 1);
        if let Some(cap) = counted {
            let bits = usize::BITS as usize - cap.leading_zeros() as usize;
            // The active bits: the counter's decomposition, then a bit-dec a slot.
            leg.ops(2 * bits + 1 + (cap + 1) * (bits + 3));
        }
        for (k, step) in steps.iter().enumerate() {
            step_cost(leg, schedule, degrees, step, ladder);
            if counted.is_some() && k >= 1 {
                leg.ops(slot_mux_rows(step));
            }
            if k + 1 == m
                && let Some(cap) = counted
            {
                for slot in m..cap {
                    let nominal = LadderStep {
                        parent: 2 * slot,
                        degree: Relation::Double.degree(),
                        relations: (0..heights.len()).map(|a| (a, Relation::Double)).collect(),
                    };
                    let mut copy = schedule.clone();
                    let before = copy.spent();
                    step_cost(leg, &mut copy, &mut Vec::new(), &nominal, ladder);
                    schedule.charge(copy.spent() - before);
                    leg.ops(slot_mux_rows(&nominal));
                }
            }
        }
        // A cut table's `ℓ` draws, its eq table over them, the two sums and
        // the padding chunks' weights, and its outputs added as fractions.
        for &t in bin {
            let chunks = &plan.chunks[t];
            if chunks.count == 1 {
                continue;
            }
            let ell = chunks.combine_vars();
            draw_ext(leg, schedule, ell);
            eq_evals_cost(ell, leg);
            leg.ops(2 * chunks.count + ((1usize << ell) - chunks.count));
            leg.ops(3 * (chunks.count - 1));
        }
    }
}

/// Test only (route-2 T2 slice 1 pricing): one ladder step under the production cost model
/// ([`step_cost`]) from a post-squeeze entry (32 bytes pending, nothing in hand): its operation
/// rows, its absorbed and drawn extension elements (the `Unpack`/`Pack` rows among the operations),
/// its BLAKE3 compressions, and the counted slot's MUX rows ([`slot_mux_rows`]).
#[cfg(test)]
pub(crate) fn priced_step(step: &LadderStep, ladder: GkrLadder) -> (usize, usize, usize, usize) {
    use super::whir_transcript::{ByteSpongeEntry, CANDIDATES_PER_SQUEEZE};
    let mut leg = Cost::default();
    let mut schedule = SpongeSchedule::new(SpongeEntry::Bytes(ByteSpongeEntry {
        segment: 32,
        out_pos: CANDIDATES_PER_SQUEEZE,
    }));
    step_cost(&mut leg, &mut schedule, &mut Vec::new(), step, ladder);
    let draws =
        2 + step.parent + usize::from(step.draws_second_challenge() || ladder.c2_every_step());
    let lanes = step.parent * step.degree + 4 * step.halves() + draws;
    (
        leg.operations(),
        lanes,
        schedule.spent(),
        slot_mux_rows(step),
    )
}

/// Test only (route-2 T2 slice 1a pricing): one table's share of phases C and Rd under the
/// production cost model ([`argue_rest_cost`]'s per-table body, its bus as one global class): its
/// operation rows, its factor values absorbed, and its claim reduction's BLAKE3 compressions
/// from a post-squeeze entry (shifted tables only, the trailing column absorbs hashed).
#[cfg(test)]
pub(crate) fn priced_table_rest(
    shape: &TableShape<'_>,
    shifted: bool,
    nmax: usize,
) -> (usize, usize, usize) {
    use super::whir_transcript::{ByteSpongeEntry, CANDIDATES_PER_SQUEEZE};
    let mut leg = Cost::default();
    let num_vars = shape.num_vars;
    for selector in shape.ir.public_selectors() {
        selector_cost(*selector, num_vars, &mut leg);
    }
    leg.ops(2 * eq_eval_rows_again(num_vars));
    leg.ops(combine_rows(shape.ir) - dag_constant_rows(shape.ir));
    leg.op();
    leg.merge(&claim_statements_cost(shape.bus, num_vars));
    leg.ops(2);
    if num_vars < nmax {
        leg.op();
    }
    leg.op();
    let sources = shape.sources();
    let mut compressions = 0;
    if shifted {
        leg.ops(claim_reduce_rows(&sources, shape.num_columns, num_vars));
        let mut schedule = SpongeSchedule::new(SpongeEntry::Bytes(ByteSpongeEntry {
            segment: 32,
            out_pos: CANDIDATES_PER_SQUEEZE,
        }));
        for _ in 0..sources.len() {
            schedule.absorb(COORDINATES_PER_EXT);
        }
        schedule.draw_ext();
        for _ in 0..num_vars {
            for _ in 0..REDUCE_DEGREE {
                schedule.absorb(COORDINATES_PER_EXT);
            }
            schedule.draw_ext();
        }
        for _ in 0..shape.num_columns {
            schedule.absorb(COORDINATES_PER_EXT);
        }
        schedule.state();
        compressions = schedule.spent();
    } else {
        let mut seen = vec![false; shape.num_columns];
        for source in &sources {
            if seen[source.column] {
                leg.ops(ASSERT_ROWS);
            }
            seen[source.column] = true;
        }
    }
    (leg.operations(), sources.len(), compressions)
}

/// Rows a counted slot adds over its step: a MUX a carried sponge cell (8 halves, 2 buffer
/// words), two a running claim, one a point coordinate; the gated residual (a difference, a
/// product).
fn slot_mux_rows(step: &LadderStep) -> usize {
    10 + 2 * step.relations.len() + (step.parent + 2) + 2
}

/// One ladder step's rows and sponge operations ([`emit_ladders`]' per-step body).
fn step_cost(
    leg: &mut Cost,
    schedule: &mut SpongeSchedule,
    degrees: &mut Vec<usize>,
    step: &LadderStep,
    ladder: GkrLadder,
) {
    let (i, degree, relations) = (step.parent, step.degree, &step.relations);
    let active = relations.len();
    draw_ext(leg, schedule, 1);
    for _ in 0..i {
        absorb_ext(leg, schedule, degree);
        draw_ext(leg, schedule, 1);
    }
    absorb_ext(leg, schedule, 4 * step.halves());
    draw_ext(
        leg,
        schedule,
        1 + usize::from(step.draws_second_challenge() || ladder.c2_every_step()),
    );
    leg.constant(FEE::one());
    leg.ops(challenge_powers_rows(2 * active));
    leg.ops(2 * active - 1);
    leg.ops(i * sumcheck_round_rows(degree));
    if i > 0 {
        degrees.push(degree);
    }
    leg.ops(eq_eval_rows_again(i));
    leg.ops(relation_rows(relations));
    leg.op();
    leg.ops(ASSERT_ROWS);
    leg.constant(FEE::zero());
    leg.ops(descend_rows(relations));
}

/// Phases C and Rd's cost ([`emit_argue_rest`]).
fn argue_rest_cost(
    leg: &mut Cost,
    schedule: &mut SpongeSchedule,
    degrees: &mut Vec<usize>,
    shapes: &[TableShape<'_>],
    plan: &ArguePlan,
    pairs: &[CostPairs<'_>],
    local: bool,
) {
    let one = FEE::one();
    let zero = FEE::zero();
    // ── C ──
    let n = shapes.len();
    let lanes: usize = pairs.iter().map(|p| p.count()).sum();
    draw_ext(leg, schedule, plan.num_vars);
    absorb_ext(leg, schedule, 2 * lanes);
    draw_ext(leg, schedule, 1);
    for _ in 0..plan.num_vars {
        absorb_ext(leg, schedule, plan.degree);
        draw_ext(leg, schedule, 1);
    }
    // λ², λ³, and under local lookups λ⁴ and λ⁵.
    leg.ops(if local { 4 } else { 2 });
    leg.constant(one);
    leg.ops(challenge_powers_rows(n));
    leg.ops(2 * lanes + n - 1);
    leg.ops(plan.num_vars * sumcheck_round_rows(plan.degree));
    if plan.num_vars > 0 {
        degrees.push(plan.degree);
    }
    let lowest = shapes.iter().map(|s| s.num_vars).min().unwrap_or(0);
    if lowest < plan.num_vars {
        leg.ops(plan.num_vars - lowest - 1);
    }
    let max_roots = shapes.iter().map(|s| s.ir.num_roots()).max().unwrap_or(0);
    leg.ops(challenge_powers_rows(max_roots));
    for (t, shape) in shapes.iter().enumerate() {
        let num_vars = shape.num_vars;
        for selector in shape.ir.public_selectors() {
            selector_cost(*selector, num_vars, leg);
        }
        leg.ops((1 + pairs[t].count()) * eq_eval_rows_again(num_vars));
        leg.ops(combine_rows(shape.ir) - dag_constant_rows(shape.ir));
        for step in shape.ir.steps_as_ops() {
            if let multilinear::program::Op::Fixed(value) = step {
                leg.constant(value);
            }
        }
        if shape.ir.root_steps().is_empty() {
            leg.constant(zero);
        }
        let negates = shape
            .ir
            .steps_as_ops()
            .iter()
            .any(|step| matches!(step, multilinear::program::Op::Neg(_)));
        if negates {
            leg.constant(zero);
        }
        leg.op();
        for bus in pairs[t].buses() {
            leg.merge(&claim_statements_cost(bus, num_vars));
            leg.ops(2);
        }
        if num_vars < plan.num_vars {
            leg.op();
        }
        if t > 0 {
            leg.op();
        }
    }
    leg.ops(ASSERT_ROWS);
    leg.constant(zero);
    let factor_values: usize = shapes.iter().map(|s| s.sources().len()).sum();
    absorb_ext(leg, schedule, factor_values);

    // ── Rd ──
    for (t, shape) in shapes.iter().enumerate() {
        let sources = shape.sources();
        if plan.shapes[t].shifted {
            leg.ops(claim_reduce_rows(
                &sources,
                shape.num_columns,
                shape.num_vars,
            ));
            leg.constant(one);
            leg.constant(zero);
            degrees.push(REDUCE_DEGREE);
            for _ in 0..sources.len() {
                schedule.absorb(COORDINATES_PER_EXT);
            }
            schedule.draw_ext();
            for _ in 0..shape.num_vars {
                for _ in 0..REDUCE_DEGREE {
                    schedule.absorb(COORDINATES_PER_EXT);
                }
                schedule.draw_ext();
            }
            for _ in 0..shape.num_columns {
                schedule.absorb(COORDINATES_PER_EXT);
            }
        } else {
            let mut seen = vec![false; shape.num_columns];
            for source in &sources {
                if seen[source.column] {
                    leg.ops(ASSERT_ROWS);
                    leg.constant(zero);
                }
                seen[source.column] = true;
            }
        }
    }
}

/// The Newton constants of every sumcheck degree, added to a leg's cost.
fn finish_cost(mut leg: Cost, schedule: SpongeSchedule, degrees: Vec<usize>) -> TableCost {
    for d in degrees {
        for value in newton_constants(d) {
            leg.constant(value);
        }
    }
    TableCost { leg, schedule }
}

// ============================ inside a block leaf ===========================

/// A batched argue's wires, hinted from an arena with every count taken from
/// the tables' SHAPES and the plan — never from a proof — and OWNED, for
/// [`BatchedStore::reduces`] and [`BatchedArgueWires`] to borrow.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) struct BatchedStore {
    pub(crate) bus_outputs: Vec<(Ext, Ext)>,
    pub(crate) gkr: Vec<Vec<LadderStepWires>>,
    pub(crate) constraint: Vec<Vec<Ext>>,
    pub(crate) factor_values: Vec<Vec<Ext>>,
    /// Per table, a shifted table's reduction rounds and column values.
    reduce_parts: Vec<Option<ReduceParts>>,
    /// Route 2 (lane r2e2e-25, the leaf tail): a typed group's carried stream cells past its
    /// factor values, hinted in the SAME block as them ([`hint_batched_after_g_at`] with a stream
    /// size), so the hint count is the stream's, not the block's column count.
    pub(crate) stream_tail: Option<Vec<Ext>>,
}

/// A reduction's rounds and column values, as wires.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
type ReduceParts = (Vec<Vec<Ext>>, Vec<Ext>);

#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
impl BatchedStore {
    /// The reductions as wires, one slot per table.
    pub(crate) fn reduces(&self) -> Vec<Option<ReduceWires<'_>>> {
        self.reduce_parts
            .iter()
            .map(|part| {
                part.as_ref().map(|(rounds, columns)| ReduceWires {
                    sumcheck: rounds,
                    column_values: columns,
                })
            })
            .collect()
    }
}

/// How many words a batched argue over `shapes` binned by `plan` takes, in
/// [`hint_batched_shaped`]'s order: what [`push_batched_words`] must write.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) fn batched_words(
    shapes: &[TableShape<'_>],
    plan: &ArguePlan,
    ladder: GkrLadder,
) -> usize {
    batched_words_classed(shapes, plan, plan, ladder)
}

/// [`batched_words`] for a group whose global class argues its ladders under
/// `ladders` (the class's plan; `plan` is over every table).
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) fn batched_words_classed(
    shapes: &[TableShape<'_>],
    plan: &ArguePlan,
    ladders: &ArguePlan,
    ladder: GkrLadder,
) -> usize {
    assert_eq!(
        plan.shapes.len(),
        shapes.len(),
        "the plan is over these tables"
    );
    let mut words = local_words(ladders, ladder);
    words += plan.num_vars * plan.degree;
    words += shapes.iter().map(|s| s.sources().len()).sum::<usize>();
    for (t, shape) in shapes.iter().enumerate() {
        if plan.shapes[t].shifted {
            words += shape.num_vars * REDUCE_DEGREE + shape.num_columns;
        }
    }
    words
}

/// Hints a batched argue's wires from `arena` at `at`, in [`push_batched_words`]'
/// order: the bus outputs, each bin's ladder (each step's rounds, then its active
/// trees' halves), the constraint rounds, the factor values, then each shifted
/// table's reduction. Every count is `emit_batched_argue`'s own, from the shapes
/// and the plan, so a proof of another shape cannot be read into it.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) fn hint_batched_shaped(
    b: &mut LfmBuilder,
    arena: super::instr::ArenaId,
    at: &mut u32,
    shapes: &[TableShape<'_>],
    plan: &ArguePlan,
    ladder: GkrLadder,
) -> BatchedStore {
    hint_batched_classed(b, arena, at, shapes, plan, plan, ladder)
}

/// [`hint_batched_shaped`] for a group whose global class argues its ladders
/// under `ladders` (the class's plan; `plan` is over every table).
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) fn hint_batched_classed(
    b: &mut LfmBuilder,
    arena: super::instr::ArenaId,
    at: &mut u32,
    shapes: &[TableShape<'_>],
    plan: &ArguePlan,
    ladders: &ArguePlan,
    ladder: GkrLadder,
) -> BatchedStore {
    let mut cur = super::kc_adapter::ArenaAt::new(arena, *at);
    let (bus_outputs, gkr) =
        kc_body::hint::hint_ladders(b, &mut cur, ladders.trees(), &ladder_words(ladders, ladder));
    *at = cur.at;
    let mut store = hint_batched_after_g(b, arena, at, shapes, plan);
    store.bus_outputs = bus_outputs;
    store.gkr = gkr;
    store
}

/// Each bin's ladder steps as the body's arena layout ([`kc_body::hint::LadderWords`]), from the
/// plan alone.
pub(crate) fn ladder_words(
    plan: &ArguePlan,
    ladder: GkrLadder,
) -> Vec<Vec<kc_body::hint::LadderWords>> {
    plan.bins
        .iter()
        .map(|bin| {
            ladder_steps(&tree_heights(plan, bin), ladder)
                .iter()
                .map(|step| kc_body::hint::LadderWords {
                    parent: step.parent,
                    degree: step.degree,
                    halves: step.halves(),
                })
                .collect()
        })
        .collect()
}

/// Route 2, B7a: a batched argue's wires after phase G ([`push_batched_words_after_g`]'s order);
/// the store's phase-G wires are empty (a routed group's come from the routed stream).
pub(crate) fn hint_batched_after_g(
    b: &mut LfmBuilder,
    arena: super::instr::ArenaId,
    at: &mut u32,
    shapes: &[TableShape<'_>],
    plan: &ArguePlan,
) -> BatchedStore {
    hint_batched_after_g_at(b, arena, at, shapes, plan, None)
}

/// [`hint_batched_after_g`] with the constraint rounds at DATA shape when `rounds_at` is
/// `Some((K, D_cap))` (route 2's replacing mode, a typed group: `K` round slots of `D_cap` values,
/// whatever the group's height and degree; the packer writes the native rounds zero-padded,
/// [`push_batched_words_after_g_at`]), so the hint count is the tuple's, not the block's.
pub(crate) fn hint_batched_after_g_at(
    b: &mut LfmBuilder,
    arena: super::instr::ArenaId,
    at: &mut u32,
    shapes: &[TableShape<'_>],
    plan: &ArguePlan,
    rounds_at: Option<(usize, usize)>,
) -> BatchedStore {
    hint_batched_after_g_stream(b, arena, at, shapes, plan, rounds_at, None)
}

/// [`hint_batched_after_g_at`] that, with `stream_cells = Some(S)`, hints the carried stream's
/// remaining `S - C` cells right after the `C` factor values (no shifted table: a reduction would
/// sit between them; refused by the caller's typed path), so the whole stream is ONE hint block.
pub(crate) fn hint_batched_after_g_stream(
    b: &mut LfmBuilder,
    arena: super::instr::ArenaId,
    at: &mut u32,
    shapes: &[TableShape<'_>],
    plan: &ArguePlan,
    rounds_at: Option<(usize, usize)>,
    stream_cells: Option<usize>,
) -> BatchedStore {
    let words = after_g_words(shapes, plan, rounds_at, stream_cells);
    let mut cur = super::kc_adapter::ArenaAt::new(arena, *at);
    let w = kc_body::hint::hint_after_g(b, &mut cur, &words);
    *at = cur.at;
    BatchedStore {
        bus_outputs: Vec::new(),
        gkr: Vec::new(),
        constraint: w.constraint,
        factor_values: w.factor_values,
        reduce_parts: w.reduce_parts,
        stream_tail: w.stream_tail,
    }
}

/// A batched argue's arena layout after phase G ([`kc_body::hint::AfterGWords`]), from the shapes
/// and the plan: [`hint_batched_after_g_stream`]'s counts.
fn after_g_words(
    shapes: &[TableShape<'_>],
    plan: &ArguePlan,
    rounds_at: Option<(usize, usize)>,
    stream_cells: Option<usize>,
) -> kc_body::hint::AfterGWords {
    kc_body::hint::AfterGWords {
        constraint: rounds_at.unwrap_or((plan.num_vars, plan.degree)),
        tables: shapes
            .iter()
            .enumerate()
            .map(|(t, shape)| kc_body::hint::TableWords {
                sources: shape.sources().len(),
                reduce: plan.shapes[t].shifted.then_some((
                    shape.num_vars,
                    REDUCE_DEGREE,
                    shape.num_columns,
                )),
            })
            .collect(),
        stream_cells,
    }
}

/// A batched argue's words, in [`hint_batched_shaped`]'s order.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) fn push_batched_words(
    words: &mut Vec<super::word::LfmWord>,
    argue: &stark::multilinear_table::BatchedArgue<crate::tables::types::GoldilocksExtension>,
) {
    use super::word::ext_word;
    for (p, q) in &argue.bus_outputs {
        words.extend([ext_word(p), ext_word(q)]);
    }
    for ladder in &argue.gkr {
        for step in &ladder.layers {
            for round in &step.sumcheck.rounds {
                words.extend(round.evaluations.iter().map(ext_word));
            }
            for h in &step.halves {
                words.extend([h.p_lo, h.p_hi, h.q_lo, h.q_hi].iter().map(ext_word));
            }
        }
    }
    push_batched_words_after_g(words, argue);
}

/// Route 2, B7a: a batched argue's words after phase G (constraint rounds, factor values,
/// reductions), in [`hint_batched_after_g`]'s order: a routed group's G words are
/// `route2_routing::push_routed_words`'.
pub(crate) fn push_batched_words_after_g(
    words: &mut Vec<super::word::LfmWord>,
    argue: &stark::multilinear_table::BatchedArgue<crate::tables::types::GoldilocksExtension>,
) {
    push_batched_words_after_g_at(words, argue, None)
        .expect("the native rounds need no data shape");
}

/// [`push_batched_words_after_g`] with the constraint rounds at DATA shape when `rounds_at` is
/// `Some((K, D_cap))` ([`hint_batched_after_g_at`]): each native round's evaluations then zeros to
/// `D_cap`, then `D_cap` zeros a slot past the native rounds (the canonical zeros the counted
/// rounds' bounded absorb expects past the count). A native round past `K` or wider than `D_cap`
/// is refused.
pub(crate) fn push_batched_words_after_g_at(
    words: &mut Vec<super::word::LfmWord>,
    argue: &stark::multilinear_table::BatchedArgue<crate::tables::types::GoldilocksExtension>,
    rounds_at: Option<(usize, usize)>,
) -> Result<(), String> {
    use super::word::ext_word;
    let zero = ext_word(&crate::tables::types::FEE::zero());
    match rounds_at {
        None => {
            for round in &argue.constraint.rounds {
                words.extend(round.evaluations.iter().map(ext_word));
            }
        }
        Some((k, d_cap)) => {
            let rounds: Vec<&[crate::tables::types::FEE]> = argue
                .constraint
                .rounds
                .iter()
                .map(|r| &r.evaluations[..])
                .collect();
            #[allow(unused_mut)]
            let mut packed: Vec<super::word::LfmWord> = rounds_at_data(&rounds, k, d_cap)?
                .into_iter()
                .map(|v| v.map_or(zero, ext_word))
                .collect();
            // TEST FAULT (feature `r2-fault`, prototype only; must not exist in any PR), review
            // R-ROUTE2-ROUNDS M1: `rounds-pad-nonzero` writes 1 at value `d` of round 0 when its
            // degree `d < D_cap` (a LIVE round's padding: the bounded absorb's zero tail must
            // refuse); `rounds-dead-junk` writes junk at value `D_cap - 1` of the LAST slot when
            // it is past the native rounds (a DEAD slot's block-1 cell: unread, must prove).
            #[cfg(feature = "r2-fault")]
            match super::route2_open::r2_fault_word().as_deref() {
                Some("rounds-pad-nonzero") => {
                    if let Some(d) = rounds.first().map(|r| r.len()).filter(|&d| d < d_cap) {
                        eprintln!(
                            "R2FAULT rounds-pad-nonzero: round 0 of degree {d}: value {d} set to 1 \
                             ({} native rounds)",
                            rounds.len()
                        );
                        packed[d] = ext_word(&crate::tables::types::FEE::one());
                    }
                }
                Some("rounds-dead-junk") if rounds.len() < k => {
                    eprintln!(
                        "R2FAULT rounds-dead-junk: slot {} (dead: {} native rounds) value {} junk",
                        k - 1,
                        rounds.len(),
                        d_cap - 1
                    );
                    packed[(k - 1) * d_cap + d_cap - 1] =
                        ext_word(&crate::tables::types::FEE::from(0x5EED_u64));
                }
                _ => {}
            }
            words.extend(packed);
        }
    }
    for values in &argue.factor_values {
        words.extend(values.iter().map(ext_word));
    }
    for reduce in argue.reduces.iter().flatten() {
        for round in &reduce.sumcheck.rounds {
            words.extend(round.evaluations.iter().map(ext_word));
        }
        words.extend(reduce.column_values.iter().map(ext_word));
    }
    Ok(())
}

/// The constraint rounds at the DATA shape ([`push_batched_words_after_g_at`]): `K · D_cap` entries,
/// slot `j` the native round `j`'s evaluations then `None` (a canonical zero) to `D_cap`, every
/// slot past the native rounds all `None`. Refused: more rounds than `K`, a round wider than
/// `D_cap`.
pub(crate) fn rounds_at_data<'a, T>(
    rounds: &[&'a [T]],
    k: usize,
    d_cap: usize,
) -> Result<Vec<Option<&'a T>>, String> {
    if rounds.len() > k || rounds.iter().any(|r| r.len() > d_cap) {
        return Err(format!(
            "route 2: {} constraint rounds past the {k} x {d_cap} data shape",
            rounds.len()
        ));
    }
    let mut out = Vec::with_capacity(k * d_cap);
    for j in 0..k {
        let evals = rounds.get(j).copied().unwrap_or(&[]);
        out.extend(evals.iter().map(Some));
        out.extend(std::iter::repeat_n(None, d_cap - evals.len()));
    }
    Ok(out)
}

/// One LogUp class of a group's tables, as the leg reads it — the host's
/// `ClassTables::split`: the tables that argue in it (group order), each
/// one's interactions in the class (its AIR's order), and the class's plan
/// (`argue_plan_packed` over the members' class statements, the host's own).
pub(crate) struct ClassShapes {
    pub(crate) members: Vec<usize>,
    pub(crate) buses: Vec<
        Vec<stark::multilinear_logup::InteractionShape<crate::tables::types::GoldilocksExtension>>,
    >,
    pub(crate) plan: ArguePlan,
}

impl ClassShapes {
    /// Where table `t` sits among the members, when it argues in the class.
    pub(crate) fn member(&self, t: usize) -> Option<usize> {
        self.members.iter().position(|&m| m == t)
    }
}

/// A group's local argue's wires — every local tree's output, then one
/// ladder a bin of the local plan — hinted with every count from the plan,
/// never from a proof.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) struct LocalStore {
    pub(crate) bus_outputs: Vec<(Ext, Ext)>,
    pub(crate) gkr: Vec<Vec<LadderStepWires>>,
}

/// Words a local argue over `plan` takes, in [`hint_local_shaped`]'s order:
/// what [`push_local_words`] must write.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) fn local_words(plan: &ArguePlan, ladder: GkrLadder) -> usize {
    let mut words = 2 * plan.trees();
    for bin in &plan.bins {
        for step in ladder_steps(&tree_heights(plan, bin), ladder) {
            words += step.parent * step.degree + 4 * step.halves();
        }
    }
    words
}

/// Hints a local argue's wires from `arena` at `at`, in [`push_local_words`]'
/// order: the local trees' outputs, then each bin's ladder (each step's
/// rounds, then its active trees' halves).
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) fn hint_local_shaped(
    b: &mut LfmBuilder,
    arena: super::instr::ArenaId,
    at: &mut u32,
    plan: &ArguePlan,
    ladder: GkrLadder,
) -> LocalStore {
    let mut cur = super::kc_adapter::ArenaAt::new(arena, *at);
    let (bus_outputs, gkr) =
        kc_body::hint::hint_ladders(b, &mut cur, plan.trees(), &ladder_words(plan, ladder));
    *at = cur.at;
    LocalStore { bus_outputs, gkr }
}

/// A local argue's words, in [`hint_local_shaped`]'s order.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) fn push_local_words(
    words: &mut Vec<super::word::LfmWord>,
    argue: &stark::multilinear_table::batched::LocalArgue<
        crate::tables::types::GoldilocksExtension,
    >,
) {
    use super::word::ext_word;
    for (p, q) in &argue.bus_outputs {
        words.extend([ext_word(p), ext_word(q)]);
    }
    for ladder in &argue.gkr {
        for step in &ladder.layers {
            for round in &step.sumcheck.rounds {
                words.extend(round.evaluations.iter().map(ext_word));
            }
            for h in &step.halves {
                words.extend([h.p_lo, h.p_hi, h.q_lo, h.q_hi].iter().map(ext_word));
            }
        }
    }
}

/// The local ladders' cost ([`emit_ladders`] over the local `plan`), on the
/// group's own sponge `schedule` — continued from its commit-time transcript
/// by the caller — and the schedule left after them.
pub(crate) fn local_ladders_cost(
    plan: &ArguePlan,
    ladder: GkrLadder,
    mut schedule: SpongeSchedule,
    cap: Option<usize>,
) -> TableCost {
    let mut leg = Cost::default();
    let mut degrees: Vec<usize> = Vec::new();
    ladders_cost(&mut leg, &mut schedule, &mut degrees, plan, ladder, cap);
    finish_cost(leg, schedule, degrees)
}

/// What a group's local argue hands its C phase, as wires: per table, its
/// local claim (`None` off the local class) and its local interactions, and
/// the group's `(z_g, α_g^p)`.
pub(crate) struct LocalPairs<'a> {
    pub(crate) claims: &'a [Option<(Vec<Ext>, Ext, Ext)>],
    pub(crate) class: &'a ClassShapes,
    pub(crate) z: Ext,
    pub(crate) alpha_powers: &'a [Ext],
}

/// Verify the group's global ladder on its fork, then batch and reduce table claims using the local
/// pairs from the group's own ladders. Check each table's preprocessing and return global outputs
/// in member order.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_batched_walk_classed(
    b: &mut LfmBuilder,
    transcript: &mut WhirTranscript,
    store: &BatchedStore,
    shapes: &[TableShape<'_>],
    plan: &ArguePlan,
    global: &ClassShapes,
    local: &LocalPairs<'_>,
    ladder: GkrLadder,
    plans: &[super::whir_epoch::PreprocessedPlan<'_>],
    slots: &[&[usize]],
    z: Ext,
    alpha_powers: &[Ext],
    beta: Ext,
    cap: Option<usize>,
    routed: Option<RoutedG>,
    tap: Option<bool>,
) -> super::whir_epoch::TableWalk {
    let n = shapes.len();
    assert_eq!(n, plans.len(), "one preprocessed plan per table");
    assert_eq!(n, slots.len(), "one slot map per table");
    assert_eq!(local.claims.len(), n, "a local claim slot per table");
    // The value-blind body's ([`kc_body::argue::emit_batched_walk_classed`]) when no route-2
    // stream or tap is on, no local mutant, not KC_LEGACY, and every table's leg is one the body
    // covers; anything else keeps the pre-port form below.
    if routed.is_none()
        && tap.is_none()
        && !argue_fault()
        && !super::whir_block::kc_legacy()
        && let Some(legs) = body_legs(plans, slots, shapes)
    {
        use super::whir_bus::BusShapes;
        let reduces = store.reduces();
        let (body_plan, body_reduces) = body_argue_parts(plan, true, &reduces);
        let ladder_plan = ladder_plan(&global.plan, ladder, cap);
        let globals: Vec<Option<(usize, BusShapes<'_>)>> = (0..n)
            .map(|t| {
                global
                    .member(t)
                    .map(|k| (k, BusShapes(&global.buses[k], None, None)))
            })
            .collect();
        let local_buses: Vec<Option<BusShapes<'_>>> = (0..n)
            .map(|t| {
                local
                    .class
                    .member(t)
                    .map(|k| BusShapes(&local.class.buses[k], None, None))
            })
            .collect();
        let walk = kc_body::argue::emit_batched_walk_classed(
            b,
            transcript,
            &mut ArgueHooks { shapes },
            &kc_body::argue::WalkLadders {
                plan: &ladder_plan,
                bus_outputs: &store.bus_outputs,
                gkr: &store.gkr,
            },
            &globals,
            z,
            alpha_powers,
            &kc_body::argue::WalkLocal {
                claims: local.claims,
                buses: &local_buses,
                z: local.z,
                alpha_powers: local.alpha_powers,
            },
            &kc_body::argue::WalkArgue {
                plan: &body_plan,
                proof: &kc_body::argue::ArgueWires {
                    constraint: &store.constraint,
                    factor_values: &store.factor_values,
                    reduces: &body_reduces,
                },
                tables: shapes,
                beta,
                legs: &legs,
            },
        );
        return table_walk(walk);
    }
    let _cs = super::builder::census_hook::Scope::new("emit_batched_walk_classed");
    let (claims, outputs, xi) = match routed {
        Some(r) => (r.claims, r.outputs, Some(r.xi)),
        None => {
            let (claims, outputs) = emit_ladders(
                b,
                transcript,
                &store.bus_outputs,
                &store.gkr,
                &global.plan,
                ladder,
                cap,
            );
            (claims, outputs, None)
        }
    };
    let pairs: Vec<TablePairWires<'_>> = (0..n)
        .map(|t| TablePairWires {
            global: global.member(t).map(|k| PairWires {
                claim: &claims[k],
                bus: &global.buses[k],
                z,
                alpha_powers,
            }),
            local: local.claims[t].as_ref().map(|claim| PairWires {
                claim,
                bus: &local.class.buses[local
                    .class
                    .member(t)
                    .expect("a table with a local claim is a local member")],
                z: local.z,
                alpha_powers: local.alpha_powers,
            }),
        })
        .collect();
    let reduces = store.reduces();
    let mut entry = None;
    let mut native = None;
    let tables = emit_argue_rest_xi(
        b,
        transcript,
        &BatchedArgueWires {
            bus_outputs: &store.bus_outputs,
            gkr: &store.gkr,
            constraint: &store.constraint,
            factor_values: &store.factor_values,
            reduces: &reduces,
        },
        shapes,
        plan,
        &pairs,
        true,
        beta,
        xi,
        tap.map(|replace| Tap {
            fork: &mut entry,
            replace,
            native: &mut native,
        }),
    );
    let mut walk = super::whir_epoch::TableWalk {
        outputs,
        points: Vec::with_capacity(n),
        widths: Vec::with_capacity(n),
        values: Vec::new(),
        entry,
        native,
    };
    for (t, (point, columns)) in tables.into_iter().enumerate() {
        super::whir_epoch::emit_preprocessed_leg_at(
            b, &plans[t], slots[t], &shapes[t], &point, &columns,
        );
        walk.widths.push(columns.len());
        walk.values.extend(columns.iter().copied());
        walk.points.push(point);
    }
    walk
}

/// ★ A block group's tables, batched: [`emit_batched_argue`] on the group's
/// fork, then each table's preprocessed leg at the point its columns are
/// claimed at — the host's `check_preprocessed` after `verify_argue`, which
/// `block_verify_with` runs per table — leaving a
/// [`TableWalk`](super::whir_epoch::TableWalk).
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_batched_walk(
    b: &mut LfmBuilder,
    transcript: &mut WhirTranscript,
    store: &BatchedStore,
    shapes: &[TableShape<'_>],
    plan: &ArguePlan,
    ladder: GkrLadder,
    plans: &[super::whir_epoch::PreprocessedPlan<'_>],
    slots: &[&[usize]],
    z: Ext,
    alpha_powers: &[Ext],
    beta: Ext,
    cap: Option<usize>,
    routed: Option<RoutedG>,
    tap: Option<bool>,
) -> super::whir_epoch::TableWalk {
    assert_eq!(shapes.len(), plans.len(), "one preprocessed plan per table");
    assert_eq!(shapes.len(), slots.len(), "one slot map per table");
    // The value-blind body's ([`kc_body::argue::emit_batched_walk`]) under the same conditions as
    // the classed walk's.
    if routed.is_none()
        && tap.is_none()
        && !argue_fault()
        && !super::whir_block::kc_legacy()
        && let Some(legs) = body_legs(plans, slots, shapes)
    {
        use super::whir_bus::BusShapes;
        let reduces = store.reduces();
        let (body_plan, body_reduces) = body_argue_parts(plan, false, &reduces);
        let ladder_plan = ladder_plan(plan, ladder, cap);
        let buses: Vec<BusShapes<'_>> = shapes
            .iter()
            .map(|s| BusShapes(s.bus, None, None))
            .collect();
        let walk = kc_body::argue::emit_batched_walk(
            b,
            transcript,
            &mut ArgueHooks { shapes },
            &kc_body::argue::WalkLadders {
                plan: &ladder_plan,
                bus_outputs: &store.bus_outputs,
                gkr: &store.gkr,
            },
            &buses,
            z,
            alpha_powers,
            &kc_body::argue::WalkArgue {
                plan: &body_plan,
                proof: &kc_body::argue::ArgueWires {
                    constraint: &store.constraint,
                    factor_values: &store.factor_values,
                    reduces: &body_reduces,
                },
                tables: shapes,
                beta,
                legs: &legs,
            },
        );
        return table_walk(walk);
    }
    let _cs = super::builder::census_hook::Scope::new("emit_batched_walk");
    let reduces = store.reduces();
    let wires = BatchedArgueWires {
        bus_outputs: &store.bus_outputs,
        gkr: &store.gkr,
        constraint: &store.constraint,
        factor_values: &store.factor_values,
        reduces: &reduces,
    };
    let mut entry = None;
    let mut native = None;
    let verdict = match routed {
        None => emit_batched_argue(
            b,
            transcript,
            &wires,
            shapes,
            plan,
            ladder,
            z,
            alpha_powers,
            beta,
            cap,
            tap.map(|replace| Tap {
                fork: &mut entry,
                replace,
                native: &mut native,
            }),
        ),
        // Route 2, B7a: phase G was the routed stream's; phase C onward as [`emit_batched_argue`].
        Some(r) => {
            assert_eq!(r.claims.len(), shapes.len(), "a claim per table");
            let pairs: Vec<TablePairWires<'_>> = shapes
                .iter()
                .zip(&r.claims)
                .map(|(shape, claim)| TablePairWires {
                    global: Some(PairWires {
                        claim,
                        bus: shape.bus,
                        z,
                        alpha_powers,
                    }),
                    local: None,
                })
                .collect();
            let tables = emit_argue_rest_xi(
                b,
                transcript,
                &wires,
                shapes,
                plan,
                &pairs,
                false,
                beta,
                Some(r.xi.clone()),
                tap.map(|replace| Tap {
                    fork: &mut entry,
                    replace,
                    native: &mut native,
                }),
            );
            BatchedVerdictWires {
                bus_outputs: r.outputs.clone(),
                tables,
            }
        }
    };
    let mut walk = super::whir_epoch::TableWalk {
        outputs: Vec::with_capacity(shapes.len()),
        points: Vec::with_capacity(shapes.len()),
        widths: Vec::with_capacity(shapes.len()),
        values: Vec::new(),
        entry,
        native,
    };
    for (t, ((point, columns), output)) in verdict
        .tables
        .into_iter()
        .zip(verdict.bus_outputs)
        .enumerate()
    {
        let table = super::whir_table::TableVerdictWires {
            bus_output: output,
            point,
            column_values: columns,
        };
        super::whir_epoch::emit_preprocessed_leg(b, &plans[t], slots[t], &shapes[t], &table);
        walk.outputs.push(table.bus_output);
        walk.widths.push(table.column_values.len());
        walk.values.extend(table.column_values.iter().copied());
        walk.points.push(table.point);
    }
    walk
}

/// Each table's preprocessed leg as the value-blind walk segment checks it, when the segment
/// takes the group: no route-2 stream, store or tap (`native`), no local mutant, not KC_LEGACY,
/// and every table's leg one the body covers. Decided BEFORE the argue's words are hinted.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
pub(crate) fn segment_legs(
    native: bool,
    plans: &[super::whir_epoch::PreprocessedPlan<'_>],
    slots: &[&[usize]],
    shapes: &[TableShape<'_>],
) -> Option<Vec<kc_body::pre::Leg>> {
    if !native || argue_fault() || super::whir_block::kc_legacy() {
        return None;
    }
    assert_eq!(shapes.len(), plans.len(), "one preprocessed plan per table");
    assert_eq!(shapes.len(), slots.len(), "one slot map per table");
    body_legs(plans, slots, shapes)
}

/// A walk segment's arena layout ([`kc_body::argue::SegmentWords`]): the ladders of `ladders`
/// (a class's plan, or the whole argue's), then the words after phase G over every table, in
/// [`hint_batched_classed`]'s order; from the shapes and the plans alone.
fn segment_words(
    shapes: &[TableShape<'_>],
    plan: &ArguePlan,
    ladders: &ArguePlan,
    ladder: GkrLadder,
) -> kc_body::argue::SegmentWords {
    kc_body::argue::SegmentWords {
        trees: ladders.trees(),
        bins: ladder_words(ladders, ladder),
        after_g: after_g_words(shapes, plan, None, None),
    }
}

/// A group's local class as its walk segment reads it: per table its local claim (`None` off the
/// class), the class's shapes and `(z_g, α_g)`.
pub(crate) struct LocalSegment<'a> {
    pub(crate) claims: &'a [Option<(Vec<Ext>, Ext, Ext)>],
    pub(crate) class: &'a ClassShapes,
    pub(crate) z: Ext,
    pub(crate) alpha: Ext,
}

/// ★ A two-class group's walk segment through the value-blind body
/// ([`kc_body::argue::emit_walk_segment_classed`]): its argue's words hinted from `arena` at
/// `at` ([`hint_batched_classed`]'s layout), the local class's `α` powers, then
/// [`emit_batched_walk_classed`]'s body. Only for a group [`segment_legs`] admitted (`legs`).
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_walk_segment_classed(
    b: &mut LfmBuilder,
    transcript: &mut WhirTranscript,
    arena: super::instr::ArenaId,
    at: &mut u32,
    shapes: &[TableShape<'_>],
    plan: &ArguePlan,
    global: &ClassShapes,
    local: &LocalSegment<'_>,
    ladder: GkrLadder,
    legs: &[kc_body::pre::Leg],
    z: Ext,
    alpha_powers: &[Ext],
    beta: Ext,
    cap: Option<usize>,
) -> super::whir_epoch::TableWalk {
    use super::whir_bus::BusShapes;
    let n = shapes.len();
    assert_eq!(legs.len(), n, "one preprocessed leg per table");
    assert_eq!(local.claims.len(), n, "a local claim slot per table");
    let words = segment_words(shapes, plan, &global.plan, ladder);
    let argue_plan = body_plan(plan, true);
    let ladder_plan = ladder_plan(&global.plan, ladder, cap);
    let globals: Vec<Option<(usize, BusShapes<'_>)>> = (0..n)
        .map(|t| {
            global
                .member(t)
                .map(|k| (k, BusShapes(&global.buses[k], None, None)))
        })
        .collect();
    let local_buses: Vec<Option<BusShapes<'_>>> = (0..n)
        .map(|t| {
            local
                .class
                .member(t)
                .map(|k| BusShapes(&local.class.buses[k], None, None))
        })
        .collect();
    let powers = local
        .class
        .buses
        .iter()
        .map(|bus| super::whir_bus::alpha_powers_read(bus))
        .max()
        .unwrap_or(1);
    let mut cur = super::kc_adapter::ArenaAt::new(arena, *at);
    let walk = kc_body::argue::emit_walk_segment_classed(
        b,
        &mut cur,
        transcript,
        &mut ArgueHooks { shapes },
        &words,
        &kc_body::argue::SegmentArgue {
            ladders: &ladder_plan,
            plan: &argue_plan,
            tables: shapes,
            beta,
            legs,
        },
        &globals,
        z,
        alpha_powers,
        &kc_body::argue::SegmentLocal {
            claims: local.claims,
            buses: &local_buses,
            z: local.z,
            alpha: local.alpha,
            powers,
        },
    );
    *at = cur.at;
    table_walk(walk)
}

/// ★ A one-class group's walk segment through the value-blind body
/// ([`kc_body::argue::emit_walk_segment`]): its argue's words hinted from `arena` at `at`
/// ([`hint_batched_shaped`]'s layout), then [`emit_batched_walk`]'s body. Only for a group
/// [`segment_legs`] admitted (`legs`).
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_walk_segment(
    b: &mut LfmBuilder,
    transcript: &mut WhirTranscript,
    arena: super::instr::ArenaId,
    at: &mut u32,
    shapes: &[TableShape<'_>],
    plan: &ArguePlan,
    ladder: GkrLadder,
    legs: &[kc_body::pre::Leg],
    z: Ext,
    alpha_powers: &[Ext],
    beta: Ext,
    cap: Option<usize>,
) -> super::whir_epoch::TableWalk {
    use super::whir_bus::BusShapes;
    assert_eq!(legs.len(), shapes.len(), "one preprocessed leg per table");
    let words = segment_words(shapes, plan, plan, ladder);
    let argue_plan = body_plan(plan, false);
    let ladder_plan = ladder_plan(plan, ladder, cap);
    let buses: Vec<BusShapes<'_>> = shapes
        .iter()
        .map(|s| BusShapes(s.bus, None, None))
        .collect();
    let mut cur = super::kc_adapter::ArenaAt::new(arena, *at);
    let walk = kc_body::argue::emit_walk_segment(
        b,
        &mut cur,
        transcript,
        &mut ArgueHooks { shapes },
        &words,
        &kc_body::argue::SegmentArgue {
            ladders: &ladder_plan,
            plan: &argue_plan,
            tables: shapes,
            beta,
            legs,
        },
        &buses,
        z,
        alpha_powers,
    );
    *at = cur.at;
    table_walk(walk)
}

/// A K / C group's local argue as its body takes it: the group's global and local classes, the
/// local argue's plan, the local LogUp label and the group's tables' digests.
pub(crate) struct KcLocalIn<'a> {
    pub(crate) global: &'a ClassShapes,
    pub(crate) local: &'a ClassShapes,
    pub(crate) plan: kc_body::block::LocalPlan<crate::tables::types::FE>,
    pub(crate) label: &'a [u8],
    pub(crate) digests: &'a [stark::multilinear_block::TableDigest],
}

/// ★ A K / C group's straight path through the value-blind body
/// ([`kc_body::block::emit_kc_body`]): the ladder's `α` powers (`ladder_len` of them), the local
/// argue on a fresh sponge (`local`), the fork's entry (`entry`'s index, then the local argue's
/// state), the walk segment (two classes under `local`, else one), the commit-time point (the
/// local argue's, or the group's own from `entry`'s prefix and domain), then the group's `opening`
/// against its root cells `roots` with its `answers`. The walk and the group's `γ`. Only for a
/// group the caller admitted (`legs` from [`segment_legs`], the opening's from
/// [`super::whir_epoch::opening_in_body`]).
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_kc_body(
    b: &mut LfmBuilder,
    fork: &mut WhirTranscript,
    arena: super::instr::ArenaId,
    at: &mut u32,
    shapes: &[TableShape<'_>],
    plan: &ArguePlan,
    local: Option<KcLocalIn<'_>>,
    ladder: GkrLadder,
    legs: &[kc_body::pre::Leg],
    (z, alpha, beta, ladder_len): (Ext, Ext, Ext, usize),
    cap: Option<usize>,
    entry: (&[u8; 8], &[u8], usize, usize),
    opening: kc_body::stacked::OpeningPlan<crate::tables::types::FE>,
    (roots, answers): (&[super::builder::Cell], &[Ext]),
    rows: Option<&super::whir_block::KcRows>,
    keyed: Option<&super::whir_bus::KeyBuses>,
    stages: &mut impl kc_body::block::BodyProbe<LfmBuilder>,
) -> (super::whir_epoch::TableWalk, Ext) {
    use super::whir_bus::BusShapes;
    let n = shapes.len();
    // Each pooled request as `rows` decides it (none: left to the pool).
    let fixed = |t: usize| rows.map(|r| &r.fixed[t][..]);
    let tables: Vec<super::whir_table::KcTable<'_, '_>> = shapes
        .iter()
        .enumerate()
        .map(|(t, shape)| super::whir_table::KcTable {
            shape,
            rows: fixed(t),
        })
        .collect();
    assert_eq!(legs.len(), n, "one preprocessed leg per table");
    let ladders = local.as_ref().map_or(plan, |l| &l.global.plan);
    let words = segment_words(shapes, plan, ladders, ladder);
    let argue_plan = body_plan(plan, local.is_some());
    let ladder_plan = ladder_plan(ladders, ladder, cap);
    let buses: Vec<BusShapes<'_>>;
    let globals: Vec<Option<(usize, BusShapes<'_>)>>;
    let local_buses: Vec<Option<BusShapes<'_>>>;
    let walk = match local {
        None => {
            buses = shapes
                .iter()
                .enumerate()
                .map(|(t, s)| {
                    BusShapes(
                        s.bus,
                        rows.map(|r| &r.own[t][..]),
                        keyed.map(|k| &k.own[t][..]),
                    )
                })
                .collect();
            kc_body::block::KcWalk::Plain { buses: &buses }
        }
        Some(KcLocalIn {
            global,
            local,
            plan: local_plan,
            label,
            digests,
        }) => {
            assert_eq!(local_plan.tables, n, "a local claim slot per table");
            globals = (0..n)
                .map(|t| {
                    global.member(t).map(|k| {
                        (
                            k,
                            BusShapes(
                                &global.buses[k],
                                rows.map(|r| &r.global[k][..]),
                                keyed.map(|x| &x.global[k][..]),
                            ),
                        )
                    })
                })
                .collect();
            local_buses = (0..n)
                .map(|t| {
                    local.member(t).map(|k| {
                        BusShapes(
                            &local.buses[k],
                            rows.map(|r| &r.local[k][..]),
                            keyed.map(|x| &x.local[k][..]),
                        )
                    })
                })
                .collect();
            kc_body::block::KcWalk::Local(Box::new(kc_body::block::KcLocal {
                plan: local_plan,
                label,
                digests,
                global: &globals,
                buses: &local_buses,
                powers: local
                    .buses
                    .iter()
                    .map(|bus| super::whir_bus::alpha_powers_read(bus))
                    .max()
                    .unwrap_or(1),
            }))
        }
    };
    let (index, prefix, n_stack, log_size) = entry;
    let mut cur = super::kc_adapter::ArenaAt::new(arena, *at);
    let fresh = WhirTranscript::for_builder(b);
    let (walk, gamma) = kc_body::block::emit_kc_body(
        b,
        fork,
        fresh,
        &mut cur,
        (
            &mut ArgueHooks { shapes },
            &mut super::whir_chain::ChainHooks,
            stages,
        ),
        kc_body::block::KcBody {
            entry: kc_body::block::KcEntry {
                alpha,
                ladder_len,
                index,
                prefix,
                n_stack,
                log_size,
            },
            words,
            argue: kc_body::argue::SegmentArgue {
                ladders: &ladder_plan,
                plan: &argue_plan,
                tables: &tables,
                beta,
                legs,
            },
            walk,
            z,
            opening,
            roots,
            answers,
        },
    );
    *at = cur.at;
    (table_walk(walk), gamma)
}

/// The pre-port ladders and their leaves (the port test's oracles).
#[cfg(test)]
pub(crate) mod legacy_ladders {
    use super::super::whir_bus::emit_eq_evals;
    use super::*;

    /// One half's fraction, `(p_lo q_hi + p_hi q_lo, q_lo q_hi)`: three rows.
    fn legacy_emit_fraction(b: &mut LfmBuilder, h: [Ext; 4]) -> (Ext, Ext) {
        let _cs = super::super::builder::census_hook::Scope::new("emit_fraction");
        let [p_lo, p_hi, q_lo, q_hi] = h;
        let cross = b.emul(p_lo, q_hi);
        let numerator = b.emul_add(p_hi, q_lo, cross);
        let denominator = b.emul(q_lo, q_hi);
        (numerator, denominator)
    }

    pub(crate) fn legacy_emit_relation(
        b: &mut LfmBuilder,
        weights: &[Ext],
        relations: &[(usize, Relation)],
        halves: &[[Ext; 4]],
    ) -> Ext {
        let _cs = super::super::builder::census_hook::Scope::new("emit_relation");
        let mut acc: Option<Ext> = None;
        let mut at = 0;
        for (a, &(_, relation)) in relations.iter().enumerate() {
            let (numerator, denominator) = match relation {
                Relation::Single => legacy_emit_fraction(b, halves[at]),
                Relation::Double => {
                    let (n0, d0) = legacy_emit_fraction(b, halves[at]);
                    let (n1, d1) = legacy_emit_fraction(b, halves[at + 1]);
                    let cross = b.emul(n0, d1);
                    let numerator = b.emul_add(n1, d0, cross);
                    let denominator = b.emul(d0, d1);
                    (numerator, denominator)
                }
            };
            at += relation.halves();
            let with_numerator = match acc {
                None => numerator,
                Some(running) => b.emul_add(weights[2 * a], numerator, running),
            };
            acc = Some(b.emul_add(weights[2 * a + 1], denominator, with_numerator));
        }
        acc.expect("a ladder step has an active tree")
    }

    pub(crate) fn legacy_emit_line(b: &mut LfmBuilder, lo: Ext, hi: Ext, c: Ext) -> Ext {
        let _cs = super::super::builder::census_hook::Scope::new("emit_line");
        let spread = b.esub(hi, lo);
        b.emul_add(c, spread, lo)
    }

    pub(crate) fn legacy_emit_combine_chunks(
        b: &mut LfmBuilder,
        chunks: &[(Vec<Ext>, Ext, Ext)],
        combine: &[Ext],
    ) -> (Vec<Ext>, Ext, Ext) {
        let _cs = super::super::builder::census_hook::Scope::new("emit_combine_chunks");
        let weights = emit_eq_evals(b, combine);
        assert!(
            chunks.len() <= weights.len(),
            "the chunks fit the combination"
        );
        // One height in one bin: the ladder left every chunk at the same wires.
        assert!(
            chunks.iter().all(|(at, _, _)| at.len() == chunks[0].0.len()
                && at.iter().zip(&chunks[0].0).all(|(x, y)| x.0 == y.0)),
            "a cut table's chunks end at one point"
        );
        let mut p: Option<Ext> = None;
        let mut q: Option<Ext> = None;
        for ((_, pj, qj), w) in chunks.iter().zip(&weights) {
            p = Some(match p {
                None => b.emul(*w, *pj),
                Some(acc) => b.emul_add(*w, *pj, acc),
            });
            q = Some(match q {
                None => b.emul(*w, *qj),
                Some(acc) => b.emul_add(*w, *qj, acc),
            });
        }
        let p = p.expect("a cut table has chunks");
        let mut q = q.expect("a cut table has chunks");
        for w in &weights[chunks.len()..] {
            q = b.eadd(q, *w);
        }
        let point = combine.iter().chain(&chunks[0].0).copied().collect();
        (point, p, q)
    }

    pub(crate) fn legacy_emit_add_fractions(
        b: &mut LfmBuilder,
        outputs: &[(Ext, Ext)],
    ) -> (Ext, Ext) {
        let _cs = super::super::builder::census_hook::Scope::new("emit_add_fractions");
        let (mut p, mut q) = outputs[0];
        for &(pj, qj) in &outputs[1..] {
            let scaled = b.emul(p, qj);
            p = b.emul_add(pj, q, scaled);
            q = b.emul(q, qj);
        }
        (p, q)
    }

    pub(crate) fn legacy_emit_ladders(
        b: &mut LfmBuilder,
        transcript: &mut WhirTranscript,
        bus_outputs: &[(Ext, Ext)],
        gkr: &[Vec<LadderStepWires>],
        plan: &ArguePlan,
        ladder: GkrLadder,
        cap: Option<usize>,
    ) -> (Vec<ClassClaim>, Vec<(Ext, Ext)>) {
        let _cs = super::super::builder::census_hook::Scope::new("emit_ladders");
        let n = plan.shapes.len();
        assert_eq!(bus_outputs.len(), plan.trees(), "one bus output per tree");
        assert_eq!(gkr.len(), plan.bins.len(), "one ladder per bin");
        let proof = LadderWires { bus_outputs, gkr };

        // ── G: per bin, its trees' outputs, then its ladder, then each cut
        // table's chunks combined ──
        let mut claims: Vec<Option<(Vec<Ext>, Ext, Ext)>> = vec![None; n];
        let mut outputs: Vec<Option<(Ext, Ext)>> = vec![None; n];
        let form = ladder;
        for (bin, ladder) in plan.bins.iter().zip(proof.gkr) {
            let _s = super::super::builder::census_hook::Scope::new("ladder_bin");
            // The bin's trees: each table's chunks, in order, as `(table, tree)`.
            let members: Vec<(usize, usize)> = bin
                .iter()
                .flat_map(|&t| {
                    let first = plan.first_tree(t);
                    (0..plan.chunks[t].count).map(move |j| (t, first + j))
                })
                .collect();
            for &(_, tree) in &members {
                let _s = super::super::builder::census_hook::Scope::new("ladder_tree_absorb");
                transcript.absorb_ext(b, proof.bus_outputs[tree].0);
                transcript.absorb_ext(b, proof.bus_outputs[tree].1);
            }
            let heights: Vec<usize> = members.iter().map(|&(t, _)| plan.tree_vars(t)).collect();
            // Every step's relations, degree and counts: the host's own schedule,
            // from the heights and the format alone.
            let schedule = ladder_steps(&heights, form);
            assert_eq!(
                ladder.len(),
                schedule.len(),
                "the ladder runs to the tallest tree"
            );
            let mut running: Vec<(Ext, Ext)> = members
                .iter()
                .map(|&(_, tree)| proof.bus_outputs[tree])
                .collect();
            let mut leaves: Vec<Option<(Vec<Ext>, Ext, Ext)>> = vec![None; members.len()];
            for a in 0..members.len() {
                if heights[a] == 0 {
                    leaves[a] = Some((Vec::new(), running[a].0, running[a].1));
                }
            }
            let mut point: Vec<Ext> = Vec::new();
            // Route 2: the bin's steps after its first as counted slots, `dead` inert slots past them;
            // the first step stays straight. Every step draws `c₂` (`DoubleC2`), so a closing
            // one-layer step (odd tallest tree) is a slot like any other: one exit cursor.
            let m = schedule.len();
            let counted: Option<usize> = (form.c2_every_step() && m >= 1)
                .then(|| match cap {
                    Some(cap) => {
                        assert!(m <= cap, "the plan admits only bins within the capacity");
                        Some(cap - m)
                    }
                    None => bounded_dead_steps(),
                })
                .flatten();
            assert!(
                counted.is_none() || form.c2_every_step(),
                "the bounded form needs every step to draw c₂"
            );
            for (k, (wires, step)) in ladder.iter().zip(&schedule).enumerate() {
                if counted.is_some() && k >= 1 {
                    continue;
                }
                let _s = super::super::builder::census_hook::Scope::new("ladder_step");
                let i = step.parent;
                assert_eq!(
                    wires.halves.len(),
                    step.halves(),
                    "the step's halves, as its relations send them"
                );
                assert_eq!(wires.sumcheck.len(), i, "a step over layer i has i rounds");
                let mu = transcript.sample_ext(b);
                let mut rounds = Vec::with_capacity(i);
                for evaluations in &wires.sumcheck {
                    let _s = super::super::builder::census_hook::Scope::new("ladder_round");
                    assert_eq!(evaluations.len(), step.degree, "the step's degree");
                    for e in evaluations {
                        transcript.absorb_ext(b, *e);
                    }
                    rounds.push(transcript.sample_ext(b));
                }
                for h in &wires.halves {
                    let _s = super::super::builder::census_hook::Scope::new("ladder_half");
                    for v in h {
                        transcript.absorb_ext(b, *v);
                    }
                }
                // `c₁`, then `c₂` — its own draw, never `c₁` again — when a tree
                // of the step descends two layers: on the diagonal `c₂ = c₁` the
                // plane cannot see `p₀₁ + δ, p₁₀ − δ`. Under `DoubleC2` every step
                // draws `c₂` and uses it only then (the native rule).
                let c1 = transcript.sample_ext(b);
                let used = step.draws_second_challenge();
                let c2 = (used || form.c2_every_step())
                    .then(|| transcript.sample_ext(b))
                    .filter(|_| used);

                let weights = emit_challenge_powers(b, mu, 2 * step.relations.len());
                let mut claimed: Option<Ext> = None;
                for (k, &(a, _)) in step.relations.iter().enumerate() {
                    let _s = super::super::builder::census_hook::Scope::new("ladder_claim");
                    let (p, q) = running[a];
                    let with_p = match claimed {
                        None => p,
                        Some(acc) => b.emul_add(weights[2 * k], p, acc),
                    };
                    claimed = Some(b.emul_add(weights[2 * k + 1], q, with_p));
                }
                let claimed = claimed.expect("a step has an active tree");
                let residual = emit_sumcheck_rounds(b, claimed, &wires.sumcheck, &rounds);
                let eq_at = emit_eq_eval(b, &point, &rounds);
                let relation = legacy_emit_relation(b, &weights, &step.relations, &wires.halves);
                let expected = b.emul(eq_at, relation);
                b.assert_eq_ext(expected, residual);

                let single_point: Vec<Ext> =
                    std::iter::once(c1).chain(rounds.iter().copied()).collect();
                let double_point: Option<Vec<Ext>> =
                    c2.map(|c2| [c1, c2].into_iter().chain(rounds.iter().copied()).collect());
                let mut at = 0;
                for &(a, relation) in &step.relations {
                    let _s = super::super::builder::census_hook::Scope::new("ladder_rel");
                    let reached = match relation {
                        Relation::Single => {
                            let [p_lo, p_hi, q_lo, q_hi] = wires.halves[at];
                            running[a] = (
                                legacy_emit_line(b, p_lo, p_hi, c1),
                                legacy_emit_line(b, q_lo, q_hi, c1),
                            );
                            &single_point
                        }
                        Relation::Double => {
                            let c2 = c2.expect("a two-layer step draws c₂");
                            let [p0_lo, p0_hi, q0_lo, q0_hi] = wires.halves[at];
                            let [p1_lo, p1_hi, q1_lo, q1_hi] = wires.halves[at + 1];
                            let p0 = legacy_emit_line(b, p0_lo, p0_hi, c1);
                            let p1 = legacy_emit_line(b, p1_lo, p1_hi, c1);
                            let p = legacy_emit_line(b, p0, p1, c2);
                            let q0 = legacy_emit_line(b, q0_lo, q0_hi, c1);
                            let q1 = legacy_emit_line(b, q1_lo, q1_hi, c1);
                            let q = legacy_emit_line(b, q0, q1, c2);
                            running[a] = (p, q);
                            double_point.as_ref().expect("a two-layer step's point")
                        }
                    };
                    at += relation.halves();
                    if heights[a] == i + relation.layers() {
                        leaves[a] = Some((reached.clone(), running[a].0, running[a].1));
                    }
                }
                point = double_point.unwrap_or(single_point);
                if k == 0
                    && let Some(dead) = counted
                {
                    legacy_emit_counted_steps(
                        b,
                        transcript,
                        ladder,
                        &schedule,
                        dead,
                        &heights,
                        &mut running,
                        &mut leaves,
                        &point,
                    );
                }
            }
            // Each table's claim and output: its one tree's, or its chunks'
            // combined at `s'`, drawn after the bin's ladder (the host's
            // `table_claim`).
            let mut at_tree = 0;
            for &t in bin {
                let _s = super::super::builder::census_hook::Scope::new("ladder_table");
                let count = plan.chunks[t].count;
                let chunks: Vec<(Vec<Ext>, Ext, Ext)> = leaves[at_tree..at_tree + count]
                    .iter()
                    .map(|c| c.clone().expect("every tree reaches its input layer"))
                    .collect();
                let first = plan.first_tree(t);
                let tree_outputs = &proof.bus_outputs[first..first + count];
                at_tree += count;
                if count == 1 {
                    claims[t] = chunks.into_iter().next();
                    outputs[t] = Some(tree_outputs[0]);
                    continue;
                }
                let combine: Vec<Ext> = (0..plan.chunks[t].combine_vars())
                    .map(|_| transcript.sample_ext(b))
                    .collect();
                claims[t] = Some(legacy_emit_combine_chunks(b, &chunks, &combine));
                outputs[t] = Some(legacy_emit_add_fractions(b, tree_outputs));
            }
        }
        let claims: Vec<(Vec<Ext>, Ext, Ext)> = claims
            .into_iter()
            .map(|c| c.expect("every table's tree reaches its input layer"))
            .collect();
        let outputs: Vec<(Ext, Ext)> = outputs
            .into_iter()
            .map(|o| o.expect("every table has its output"))
            .collect();
        (claims, outputs)
    }

    /// ★ Route 2 (R3, parity option b): a bin's steps `1..m` as the bounded form, under
    /// [`GkrLadder::DoubleC2`] (every step draws `c₂`, so every step exits at one sponge position).
    /// `schedule` is the bin's whole ladder (`m` steps: the two-layer ones, then a closing one-layer
    /// or mixed step when the tallest tree is odd); step 0 has run straight, so the transcript is
    /// post-squeeze at its `c₂` and `point` is step 0's point. The routine runs `m − 1 + dead` slots;
    /// slot `k` is live iff `a_k = [m > k]`, the bits derived from the count `m`, a verifier constant
    /// (the program the verifier derives from the admitted statement). Every slot draws `μ`, `2k`
    /// rounds, absorbs its halves and draws `c₁, c₂` from the carried state; a live slot is the real
    /// step (its relations, degree and halves, the proof's wires; a one-layer tree continues at
    /// `(c₁, ρ)`), a dead slot a nominal one (every tree two layers, zero payloads). The step's
    /// residual check is gated by `a_k`; the sponge state (pending halves and buffer), the running
    /// claims and the zero-padded point are carried through one MUX each. A tree's leaf is read at
    /// the live slot that reaches its input layer.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn legacy_emit_counted_steps(
        b: &mut LfmBuilder,
        transcript: &mut WhirTranscript,
        wires: &[LadderStepWires],
        schedule: &[LadderStep],
        dead: usize,
        heights: &[usize],
        running: &mut [(Ext, Ext)],
        leaves: &mut [Option<(Vec<Ext>, Ext, Ext)>],
        point: &[Ext],
    ) {
        let _cs = super::super::builder::census_hook::Scope::new("emit_counted_steps");
        use super::super::route2_counts::{emit_active_bits, mux_squeezed_state};
        let m = schedule.len();
        let cap = m + dead;
        let bits = usize::BITS as usize - cap.leading_zeros() as usize;
        // The live count is per block: a literal, never an interned value (a count that is a release
        // constant would be read at its absolute address, so the body would depend on the count).
        let count = b.felt_lit(crate::tables::types::FE::from(m as u64));
        let active = emit_active_bits(b, count, cap, bits);
        let zero = b.ext_const(&FEE::zero());
        let mut state = transcript
            .squeezed_state()
            .expect("the first step ends just after a draw");
        let mut padded: Vec<Ext> = point.to_vec();
        padded.resize(2 * cap, zero);
        let nominal = |k: usize| LadderStep {
            parent: 2 * k,
            degree: Relation::Double.degree(),
            relations: (0..heights.len()).map(|a| (a, Relation::Double)).collect(),
        };
        for (k, &a_k) in active.iter().enumerate().skip(1) {
            let _s = super::super::builder::census_hook::Scope::new("counted_slot");
            let live = k < m;
            let step = if live {
                schedule[k].clone()
            } else {
                nominal(k)
            };
            let (sumcheck, halves): (Vec<Vec<Ext>>, Vec<[Ext; 4]>) = if live {
                (wires[k].sumcheck.clone(), wires[k].halves.clone())
            } else {
                (
                    vec![vec![zero; step.degree]; step.parent],
                    vec![[zero; 4]; step.halves()],
                )
            };
            assert_eq!(step.parent, 2 * k, "a double-ladder step over layer 2k");
            let mut t = WhirTranscript::from_squeezed_state(state.clone());
            let mu = t.sample_ext(b);
            let mut rounds = Vec::with_capacity(step.parent);
            for evaluations in &sumcheck {
                let _s = super::super::builder::census_hook::Scope::new("counted_round");
                assert_eq!(evaluations.len(), step.degree, "the step's degree");
                for e in evaluations {
                    t.absorb_ext(b, *e);
                }
                rounds.push(t.sample_ext(b));
            }
            for h in &halves {
                let _s = super::super::builder::census_hook::Scope::new("counted_half");
                for v in h {
                    t.absorb_ext(b, *v);
                }
            }
            // Every slot draws `c₁, c₂` (`DoubleC2`), live or dead, whatever its relations.
            let c1 = t.sample_ext(b);
            let c2 = t.sample_ext(b);
            let weights = emit_challenge_powers(b, mu, 2 * step.relations.len());
            let mut claimed: Option<Ext> = None;
            for (j, &(a, _)) in step.relations.iter().enumerate() {
                let _s = super::super::builder::census_hook::Scope::new("counted_claim");
                let (p, q) = running[a];
                let with_p = match claimed {
                    None => p,
                    Some(acc) => b.emul_add(weights[2 * j], p, acc),
                };
                claimed = Some(b.emul_add(weights[2 * j + 1], q, with_p));
            }
            let claimed = claimed.expect("a step has a tree");
            let residual = emit_sumcheck_rounds(b, claimed, &sumcheck, &rounds);
            let eq_at = emit_eq_eval(b, &padded[..step.parent], &rounds);
            let relation = legacy_emit_relation(b, &weights, &step.relations, &halves);
            let expected = b.emul(eq_at, relation);
            // Gated: a dead slot's residual is the prover's garbage, a live one must vanish.
            let diff = b.esub(expected, residual);
            let gated = b.emul_base(diff, a_k.as_felt());
            b.assert_eq_ext(gated, zero);
            let fresh_point: Vec<Ext> = [c1, c2].into_iter().chain(rounds).collect();
            let mut at = 0;
            for &(a, relation) in &step.relations {
                let _s = super::super::builder::census_hook::Scope::new("counted_rel");
                let (p, q) = match relation {
                    Relation::Single => {
                        let [p_lo, p_hi, q_lo, q_hi] = halves[at];
                        (
                            legacy_emit_line(b, p_lo, p_hi, c1),
                            legacy_emit_line(b, q_lo, q_hi, c1),
                        )
                    }
                    Relation::Double => {
                        let [p0_lo, p0_hi, q0_lo, q0_hi] = halves[at];
                        let [p1_lo, p1_hi, q1_lo, q1_hi] = halves[at + 1];
                        let p0 = legacy_emit_line(b, p0_lo, p0_hi, c1);
                        let p1 = legacy_emit_line(b, p1_lo, p1_hi, c1);
                        let q0 = legacy_emit_line(b, q0_lo, q0_hi, c1);
                        let q1 = legacy_emit_line(b, q1_lo, q1_hi, c1);
                        (
                            legacy_emit_line(b, p0, p1, c2),
                            legacy_emit_line(b, q0, q1, c2),
                        )
                    }
                };
                at += relation.halves();
                let (old_p, old_q) = running[a];
                running[a] = (
                    b.mux(a_k, old_p.as_cell(), p.as_cell()).as_ext(),
                    b.mux(a_k, old_q.as_cell(), q.as_cell()).as_ext(),
                );
                if live && heights[a] == step.parent + relation.layers() {
                    let reached: Vec<Ext> = match relation {
                        Relation::Single => std::iter::once(c1)
                            .chain(fresh_point[2..].iter().copied())
                            .collect(),
                        Relation::Double => fresh_point.clone(),
                    };
                    leaves[a] = Some((reached, running[a].0, running[a].1));
                }
            }
            let fresh = t.squeezed_state().expect("a slot ends just after c₂");
            state = mux_squeezed_state(b, a_k, &state, &fresh);
            for (x, f) in padded.iter_mut().zip(fresh_point) {
                let _s = super::super::builder::census_hook::Scope::new("counted_pad_sel");
                *x = b.mux(a_k, x.as_cell(), f.as_cell()).as_ext();
            }
        }
        *transcript = WhirTranscript::from_squeezed_state(state);
    }
}

/// The pre-port arena hints (the port test's oracles).
#[cfg(test)]
pub(crate) mod legacy_hints {
    use super::*;

    /// One ladder's wires as text (the port test's comparison).
    fn ladders_text(gkr: &[Vec<LadderStepWires>]) -> String {
        gkr.iter()
            .map(|bin| {
                bin.iter()
                    .map(|step| format!("{:?} {:?}", step.sumcheck, step.halves))
                    .collect::<Vec<_>>()
                    .join("; ")
            })
            .collect::<Vec<_>>()
            .join(" | ")
    }

    /// A batched store's wires as text (the port test's comparison).
    pub(crate) fn store_text(s: &BatchedStore) -> String {
        format!(
            "{:?} [{}] {:?} {:?} {:?} {:?}",
            s.bus_outputs,
            ladders_text(&s.gkr),
            s.constraint,
            s.factor_values,
            s.reduce_parts,
            s.stream_tail
        )
    }

    /// A local store's wires as text (the port test's comparison).
    pub(crate) fn local_text(s: &LocalStore) -> String {
        format!("{:?} [{}]", s.bus_outputs, ladders_text(&s.gkr))
    }

    /// The pre-port [`super::hint_batched_classed`].
    pub(crate) fn legacy_hint_batched_classed(
        b: &mut LfmBuilder,
        arena: super::super::instr::ArenaId,
        at: &mut u32,
        shapes: &[TableShape<'_>],
        plan: &ArguePlan,
        ladders: &ArguePlan,
        ladder: GkrLadder,
    ) -> BatchedStore {
        let mut take =
            |b: &mut LfmBuilder, count: usize| -> Vec<Ext> { b.hint_run(arena, at, count) };
        let bus_outputs = (0..ladders.trees())
            .map(|_| {
                let pq = take(b, 2);
                (pq[0], pq[1])
            })
            .collect();
        let gkr = ladders
            .bins
            .iter()
            .map(|bin| {
                ladder_steps(&tree_heights(ladders, bin), ladder)
                    .iter()
                    .map(|step| LadderStepWires {
                        sumcheck: (0..step.parent).map(|_| take(b, step.degree)).collect(),
                        halves: (0..step.halves())
                            .map(|_| {
                                let h = take(b, 4);
                                [h[0], h[1], h[2], h[3]]
                            })
                            .collect(),
                    })
                    .collect()
            })
            .collect();
        let mut store = legacy_hint_batched_after_g_stream(b, arena, at, shapes, plan, None, None);
        store.bus_outputs = bus_outputs;
        store.gkr = gkr;
        store
    }

    /// The pre-port [`super::hint_batched_after_g_stream`].
    pub(crate) fn legacy_hint_batched_after_g_stream(
        b: &mut LfmBuilder,
        arena: super::super::instr::ArenaId,
        at: &mut u32,
        shapes: &[TableShape<'_>],
        plan: &ArguePlan,
        rounds_at: Option<(usize, usize)>,
        stream_cells: Option<usize>,
    ) -> BatchedStore {
        let mut take =
            |b: &mut LfmBuilder, count: usize| -> Vec<Ext> { b.hint_run(arena, at, count) };
        let bus_outputs = Vec::new();
        let gkr = Vec::new();
        let constraint = match rounds_at {
            Some((k, d_cap)) => (0..k).map(|_| take(b, d_cap)).collect(),
            None => (0..plan.num_vars).map(|_| take(b, plan.degree)).collect(),
        };
        let factor_values: Vec<Vec<Ext>> =
            shapes.iter().map(|s| take(b, s.sources().len())).collect();
        let stream_tail = stream_cells.map(|total| {
            let c: usize = factor_values.iter().map(Vec::len).sum();
            take(b, total.saturating_sub(c))
        });
        let reduce_parts = shapes
            .iter()
            .enumerate()
            .map(|(t, shape)| {
                plan.shapes[t].shifted.then(|| {
                    let rounds = (0..shape.num_vars)
                        .map(|_| take(b, REDUCE_DEGREE))
                        .collect();
                    (rounds, take(b, shape.num_columns))
                })
            })
            .collect();
        BatchedStore {
            bus_outputs,
            gkr,
            constraint,
            factor_values,
            reduce_parts,
            stream_tail,
        }
    }

    /// The pre-port [`super::hint_local_shaped`].
    pub(crate) fn legacy_hint_local_shaped(
        b: &mut LfmBuilder,
        arena: super::super::instr::ArenaId,
        at: &mut u32,
        plan: &ArguePlan,
        ladder: GkrLadder,
    ) -> LocalStore {
        let mut take =
            |b: &mut LfmBuilder, count: usize| -> Vec<Ext> { b.hint_run(arena, at, count) };
        let bus_outputs = (0..plan.trees())
            .map(|_| {
                let pq = take(b, 2);
                (pq[0], pq[1])
            })
            .collect();
        let gkr = plan
            .bins
            .iter()
            .map(|bin| {
                ladder_steps(&tree_heights(plan, bin), ladder)
                    .iter()
                    .map(|step| LadderStepWires {
                        sumcheck: (0..step.parent).map(|_| take(b, step.degree)).collect(),
                        halves: (0..step.halves())
                            .map(|_| {
                                let h = take(b, 4);
                                [h[0], h[1], h[2], h[3]]
                            })
                            .collect(),
                    })
                    .collect()
            })
            .collect();
        LocalStore { bus_outputs, gkr }
    }
}

#[cfg(test)]
mod rounds_at_data_tests {
    /// Lane r2e2e-25: the packer's data-shape rounds: each native round's evaluations at its slot
    /// start, zeros to `D_cap`, zero slots past the native rounds; refused past `K` or `D_cap`.
    #[test]
    fn the_rounds_pack_at_the_data_shape() {
        let (a, b2) = ([1u64, 2], [3u64, 4, 5]);
        let rounds: Vec<&[u64]> = vec![&a, &b2];
        let got = super::rounds_at_data(&rounds, 3, 4).expect("fits");
        let flat: Vec<u64> = got.iter().map(|v| v.copied().unwrap_or(0)).collect();
        assert_eq!(flat, vec![1, 2, 0, 0, 3, 4, 5, 0, 0, 0, 0, 0]);
        assert_eq!(got.len(), 12, "K x D_cap whatever the native count");
        assert!(
            super::rounds_at_data(&rounds, 1, 4).is_err(),
            "more rounds than K"
        );
        assert!(
            super::rounds_at_data(&rounds, 3, 2).is_err(),
            "a round wider than D_cap"
        );
    }
}
