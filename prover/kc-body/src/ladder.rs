//! The GKR ladders (the prover's `whir_batch::emit_ladders` and its leaves), over a plan the
//! trees' heights and the format fix.

use alloc::vec;
use alloc::vec::Vec;

use crate::bus::emit_eq_evals;
use crate::hint::LadderStepWires;
use crate::piece::{OutExt, PieceKey, PieceOut, Ports};
use crate::poly::{emit_challenge_powers, emit_eq_eval, emit_sumcheck_round};
use crate::tr::Transcript;
use crate::{Code, KcBuild};

/// How a tree descends in one step: one layer (one half sent) or two (two halves).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Relation {
    Single,
    Double,
}

impl Relation {
    /// The tree layers it descends (and the halves it sends).
    pub const fn layers(self) -> usize {
        match self {
            Self::Single => 1,
            Self::Double => 2,
        }
    }
}

/// One ladder step: its parent layer (its rounds), its degree, and the trees it proves (each by
/// its index among the bin's members) with how each descends.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepPlan {
    pub parent: usize,
    pub degree: usize,
    pub relations: Vec<(usize, Relation)>,
}

impl StepPlan {
    /// The halves the step sends.
    pub fn halves(&self) -> usize {
        self.relations.iter().map(|&(_, r)| r.layers()).sum()
    }

    /// Whether any tree descends two layers (the step then draws `c₂`).
    pub fn draws_second(&self) -> bool {
        self.relations.iter().any(|&(_, r)| r == Relation::Double)
    }
}

/// One bin: its tables in order, its trees `(table, tree)`, each tree's input variables, the
/// step schedule, and (the bounded form) the inert slots after its first step with the live
/// step count as a literal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BinPlan<L> {
    pub tables: Vec<usize>,
    pub members: Vec<(usize, usize)>,
    pub heights: Vec<usize>,
    pub schedule: Vec<StepPlan>,
    pub counted: Option<(usize, L)>,
}

/// A table's trees: how many, the first among the bus outputs, and the combination's variables
/// (a cut table's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TableTrees {
    pub count: usize,
    pub first: usize,
    pub combine_vars: usize,
}

/// The ladders' plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LadderPlan<L> {
    pub bins: Vec<BinPlan<L>>,
    pub tables: Vec<TableTrees>,
    /// Every tree's output, all tables together.
    pub trees: usize,
    /// Every step draws `c₂` (the format's `DoubleC2`).
    pub c2_every_step: bool,
    /// A two-layer step's degree.
    pub double_degree: usize,
}

/// A tree's (or a cut table's combined) claim: its point, `p̃` and `q̃`.
pub type Claim<E> = (Vec<E>, E, E);

/// One half's fraction, `(p_lo q_hi + p_hi q_lo, q_lo q_hi)`.
fn emit_fraction<B: KcBuild>(b: &mut B, h: [B::Ext; 4]) -> (B::Ext, B::Ext) {
    b.enter("emit_fraction");
    let [p_lo, p_hi, q_lo, q_hi] = h;
    let cross = b.emul(p_lo, q_hi);
    let numerator = b.emul_add(p_hi, q_lo, cross);
    let denominator = b.emul(q_lo, q_hi);
    b.leave("emit_fraction");
    (numerator, denominator)
}

/// `Σ_a w_{2a}·N_a + w_{2a+1}·Q_a` over a step's trees, `w_0` the literal one: the host's
/// `step_relation`.
pub fn emit_relation<B: KcBuild>(
    b: &mut B,
    weights: &[B::Ext],
    relations: &[(usize, Relation)],
    halves: &[[B::Ext; 4]],
) -> B::Ext {
    b.enter("emit_relation");
    let mut acc: Option<B::Ext> = None;
    let mut at = 0;
    for (a, &(_, relation)) in relations.iter().enumerate() {
        let (numerator, denominator) = match relation {
            Relation::Single => emit_fraction(b, halves[at]),
            Relation::Double => {
                let (n0, d0) = emit_fraction(b, halves[at]);
                let (n1, d1) = emit_fraction(b, halves[at + 1]);
                let cross = b.emul(n0, d1);
                let numerator = b.emul_add(n1, d0, cross);
                let denominator = b.emul(d0, d1);
                (numerator, denominator)
            }
        };
        at += relation.layers();
        let with_numerator = match acc {
            None => numerator,
            Some(running) => b.emul_add(weights[2 * a], numerator, running),
        };
        acc = Some(b.emul_add(weights[2 * a + 1], denominator, with_numerator));
    }
    let acc = acc.expect("a ladder step has an active tree");
    b.leave("emit_relation");
    acc
}

/// `lo + c·(hi − lo)`.
pub fn emit_line<B: KcBuild>(b: &mut B, lo: B::Ext, hi: B::Ext, c: B::Ext) -> B::Ext {
    b.enter("emit_line");
    let spread = b.esub(hi, lo);
    let out = b.emul_add(c, spread, lo);
    b.leave("emit_line");
    out
}

/// A cut table's chunk claims, all at one point, combined at `s'` (`combine`): `p̃ = Σ_{j<c}
/// eq(s', j)·p̃_j`, `q̃ = Σ_{j<c} eq(s', j)·q̃_j + Σ_{c≤j<2^ℓ} eq(s', j)`, at `s' ‖ P`.
pub fn emit_combine_chunks<B: KcBuild>(
    b: &mut B,
    chunks: &[Claim<B::Ext>],
    combine: &[B::Ext],
) -> Claim<B::Ext> {
    b.enter("emit_combine_chunks");
    let weights = emit_eq_evals(b, combine);
    assert!(
        chunks.len() <= weights.len(),
        "the chunks fit the combination"
    );
    assert!(
        chunks
            .iter()
            .all(|(at, _, _)| at.len() == chunks[0].0.len()),
        "a cut table's chunks end at one height"
    );
    let mut p: Option<B::Ext> = None;
    let mut q: Option<B::Ext> = None;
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
    b.leave("emit_combine_chunks");
    (point, p, q)
}

/// A cut table's chunk outputs as one fraction, `p/q = Σ_j p_j/q_j`.
pub fn emit_add_fractions<B: KcBuild>(b: &mut B, outputs: &[(B::Ext, B::Ext)]) -> (B::Ext, B::Ext) {
    b.enter("emit_add_fractions");
    let (mut p, mut q) = outputs[0];
    for &(pj, qj) in &outputs[1..] {
        let scaled = b.emul(p, qj);
        p = b.emul_add(pj, q, scaled);
        q = b.emul(q, qj);
    }
    b.leave("emit_add_fractions");
    (p, q)
}

/// A group of sumcheck rounds against a running claim; the claim it leaves.
pub fn emit_sumcheck_rounds<B: KcBuild>(
    b: &mut B,
    claim: B::Ext,
    rounds: &[Vec<B::Ext>],
    challenges: &[B::Ext],
) -> B::Ext {
    b.enter("emit_sumcheck_rounds");
    assert_eq!(
        rounds.len(),
        challenges.len(),
        "a sumcheck group draws exactly one challenge per round"
    );
    let mut current = claim;
    for (evaluations, &r) in rounds.iter().zip(challenges) {
        current = emit_sumcheck_round(b, current, evaluations, r);
    }
    b.leave("emit_sumcheck_rounds");
    current
}

/// A live count `m` (a literal) as `cap` activity bits `[k < m]`, the count decomposed and
/// bounded by `cap` (route 2's counted slots).
pub fn emit_active_bits<B: KcBuild>(b: &mut B, m: B::Felt, cap: usize, bits: usize) -> Vec<B::Bit> {
    assert!(cap < (1 << bits), "the capacity fits the counter's bits");
    let low = b.bit_dec(m, bits);
    let mut acc = b.felt_code(Code::Zero);
    for (i, bit) in low.iter().enumerate() {
        let w = b.felt_code(Code::Value(1u64 << i));
        let f = b.bit_felt(*bit);
        acc = b.mul_add(f, w, acc);
    }
    b.assert_eq(acc, m);
    let mut active = Vec::with_capacity(cap);
    for j in 0..=cap {
        let shift = b.felt_code(Code::Value((1u64 << bits) - 1 - j as u64));
        let x = b.add(m, shift);
        let a = b.bit_dec(x, bits + 1)[bits];
        if j < cap {
            active.push(a);
        } else {
            let zero = b.felt_code(Code::Zero);
            let f = b.bit_felt(a);
            b.assert_eq(f, zero);
        }
    }
    active
}

/// The step's claim: `Σ_a w_{2a}·p_a + w_{2a+1}·q_a` over its trees' running claims.
fn step_claim<B: KcBuild>(
    b: &mut B,
    weights: &[B::Ext],
    relations: &[(usize, Relation)],
    running: &[(B::Ext, B::Ext)],
    scope: &'static str,
) -> B::Ext {
    let mut claimed: Option<B::Ext> = None;
    for (k, &(a, _)) in relations.iter().enumerate() {
        b.enter(scope);
        let (p, q) = running[a];
        let with_p = match claimed {
            None => p,
            Some(acc) => b.emul_add(weights[2 * k], p, acc),
        };
        claimed = Some(b.emul_add(weights[2 * k + 1], q, with_p));
        b.leave(scope);
    }
    claimed.expect("a step has an active tree")
}

/// A tree's next claim at `c₁` (one layer) or `c₁, c₂` (two: `p`'s lines, then `q`'s).
fn descend<B: KcBuild>(
    b: &mut B,
    relation: Relation,
    halves: &[[B::Ext; 4]],
    at: usize,
    c1: B::Ext,
    c2: Option<B::Ext>,
) -> (B::Ext, B::Ext) {
    match relation {
        Relation::Single => {
            let [p_lo, p_hi, q_lo, q_hi] = halves[at];
            (emit_line(b, p_lo, p_hi, c1), emit_line(b, q_lo, q_hi, c1))
        }
        Relation::Double => {
            let c2 = c2.expect("a two-layer step draws c₂");
            let [p0_lo, p0_hi, q0_lo, q0_hi] = halves[at];
            let [p1_lo, p1_hi, q1_lo, q1_hi] = halves[at + 1];
            let p0 = emit_line(b, p0_lo, p0_hi, c1);
            let p1 = emit_line(b, p1_lo, p1_hi, c1);
            let p = emit_line(b, p0, p1, c2);
            let q0 = emit_line(b, q0_lo, q0_hi, c1);
            let q1 = emit_line(b, q1_lo, q1_hi, c1);
            let q = emit_line(b, q0, q1, c2);
            (p, q)
        }
    }
}

/// A straight step's `mu` and rounds: each round's evaluations absorbed and its challenge drawn.
fn draw_rounds<B: KcBuild, T: Transcript<B>>(
    b: &mut B,
    t: &mut T,
    degree: usize,
    sumcheck: &[Vec<B::Ext>],
) -> (B::Ext, Vec<B::Ext>) {
    let mu = t.sample_ext(b);
    let mut rounds = Vec::with_capacity(sumcheck.len());
    for evaluations in sumcheck {
        b.enter("ladder_round");
        assert_eq!(evaluations.len(), degree, "the step's degree");
        for e in evaluations {
            t.absorb_ext(b, *e);
        }
        rounds.push(t.sample_ext(b));
        b.leave("ladder_round");
    }
    (mu, rounds)
}

/// A straight step's halves absorbed, then `c₁` and (`second`) `c₂` drawn.
fn draw_head<B: KcBuild, T: Transcript<B>>(
    b: &mut B,
    t: &mut T,
    halves: &[[B::Ext; 4]],
    second: bool,
) -> (B::Ext, Option<B::Ext>) {
    for h in halves {
        b.enter("ladder_half");
        for v in h {
            t.absorb_ext(b, *v);
        }
        b.leave("ladder_half");
    }
    let c1 = t.sample_ext(b);
    let c2 = second.then(|| t.sample_ext(b));
    (c1, c2)
}

/// [`draw_rounds`] as a piece, for a transcript standing just after a draw: its ports are that
/// state and every round's evaluations, its key the degree and the round count; it hands back `mu`,
/// the challenges and the state after the last draw.
fn step_rounds<B: KcBuild, T: Transcript<B>>(
    b: &mut B,
    t: &mut T,
    degree: usize,
    sumcheck: &[Vec<B::Ext>],
) -> (B::Ext, Vec<B::Ext>) {
    let key = PieceKey {
        label: "ladder_rounds",
        words: vec![degree as u64, sumcheck.len() as u64],
        lits: Vec::new(),
        elits: Vec::new(),
    };
    let state = t.squeezed();
    let mut ports = Ports::<B>::new();
    state.put(&mut ports);
    for evaluations in sumcheck {
        ports.ext_run(evaluations);
    }
    type Rounds<E, S> = (OutExt<E>, (Vec<OutExt<E>>, S));
    let (OutExt(mu), (drawn, exit)): Rounds<B::Ext, T::State> = b.piece(&key, &ports, |b, _| {
        let mut t = T::resumed(state);
        let (mu, drawn) = draw_rounds(b, &mut t, degree, sumcheck);
        (
            OutExt(mu),
            (drawn.into_iter().map(OutExt).collect(), t.squeezed()),
        )
    });
    *t = T::resumed(exit);
    (mu, drawn.into_iter().map(|OutExt(r)| r).collect())
}

/// [`draw_head`] with `c₂` as a piece, after [`step_rounds`]: its ports are the state and the
/// halves, its key the halves' count; it hands back `c₁`, `c₂` and the state after them.
fn step_head<B: KcBuild, T: Transcript<B>>(
    b: &mut B,
    t: &mut T,
    halves: &[[B::Ext; 4]],
) -> (B::Ext, B::Ext) {
    let key = PieceKey {
        label: "ladder_head",
        words: vec![halves.len() as u64],
        lits: Vec::new(),
        elits: Vec::new(),
    };
    let state = t.squeezed();
    let mut ports = Ports::<B>::new();
    state.put(&mut ports);
    for h in halves {
        ports.ext_run(h);
    }
    type Head<E, S> = ((OutExt<E>, OutExt<E>), S);
    let ((OutExt(c1), OutExt(c2)), exit): Head<B::Ext, T::State> = b.piece(&key, &ports, |b, _| {
        let mut t = T::resumed(state);
        let (c1, c2) = draw_head(b, &mut t, halves, true);
        let c2 = c2.expect("a head that draws c₂");
        ((OutExt(c1), OutExt(c2)), t.squeezed())
    });
    *t = T::resumed(exit);
    (c1, c2)
}

/// For each bin: absorb its trees' outputs, verify its ladder (the bounded form's steps after the
/// first as counted slots), and combine each cut table's chunk claims at its own `s'`. Each
/// table's claim and output.
#[allow(clippy::type_complexity)]
pub fn emit_ladders<B: KcBuild, T: Transcript<B>>(
    b: &mut B,
    t: &mut T,
    plan: &LadderPlan<B::LitFelt>,
    bus_outputs: &[(B::Ext, B::Ext)],
    gkr: &[Vec<LadderStepWires<B>>],
) -> (Vec<Claim<B::Ext>>, Vec<(B::Ext, B::Ext)>) {
    b.enter("emit_ladders");
    let n = plan.tables.len();
    assert_eq!(bus_outputs.len(), plan.trees, "one bus output per tree");
    assert_eq!(gkr.len(), plan.bins.len(), "one ladder per bin");
    let mut claims: Vec<Option<Claim<B::Ext>>> = vec![None; n];
    let mut outputs: Vec<Option<(B::Ext, B::Ext)>> = vec![None; n];
    for (bin, ladder) in plan.bins.iter().zip(gkr) {
        b.enter("ladder_bin");
        for &(_, tree) in &bin.members {
            b.enter("ladder_tree_absorb");
            t.absorb_ext(b, bus_outputs[tree].0);
            t.absorb_ext(b, bus_outputs[tree].1);
            b.leave("ladder_tree_absorb");
        }
        let heights = &bin.heights;
        let schedule = &bin.schedule;
        assert_eq!(
            ladder.len(),
            schedule.len(),
            "the ladder runs to the tallest tree"
        );
        let mut running: Vec<(B::Ext, B::Ext)> = bin
            .members
            .iter()
            .map(|&(_, tree)| bus_outputs[tree])
            .collect();
        let mut leaves: Vec<Option<Claim<B::Ext>>> = vec![None; bin.members.len()];
        for a in 0..bin.members.len() {
            if heights[a] == 0 {
                leaves[a] = Some((Vec::new(), running[a].0, running[a].1));
            }
        }
        let mut point: Vec<B::Ext> = Vec::new();
        for (k, (wires, step)) in ladder.iter().zip(schedule).enumerate() {
            if bin.counted.is_some() && k >= 1 {
                continue;
            }
            b.enter("ladder_step");
            let i = step.parent;
            assert_eq!(
                wires.halves.len(),
                step.halves(),
                "the step's halves, as its relations send them"
            );
            assert_eq!(wires.sumcheck.len(), i, "a step over layer i has i rounds");
            // Every step but the first stands just after the previous step's draws (`c₂` drawn at
            // every step), so its transcript is two pieces over the carried state.
            let resumes = k >= 1 && plan.c2_every_step;
            let (mu, rounds) = if resumes {
                step_rounds(b, t, step.degree, &wires.sumcheck)
            } else {
                draw_rounds(b, t, step.degree, &wires.sumcheck)
            };
            let (c1, c2) = if resumes {
                let (c1, c2) = step_head(b, t, &wires.halves);
                (c1, Some(c2))
            } else {
                draw_head(
                    b,
                    t,
                    &wires.halves,
                    step.draws_second() || plan.c2_every_step,
                )
            };
            let c2 = c2.filter(|_| step.draws_second());
            let weights = emit_challenge_powers(b, mu, 2 * step.relations.len());
            let claimed = step_claim(b, &weights, &step.relations, &running, "ladder_claim");
            let residual = emit_sumcheck_rounds(b, claimed, &wires.sumcheck, &rounds);
            let eq_at = emit_eq_eval(b, &point, &rounds);
            let relation = emit_relation(b, &weights, &step.relations, &wires.halves);
            let expected = b.emul(eq_at, relation);
            b.assert_eq_ext(expected, residual);

            let single_point: Vec<B::Ext> =
                core::iter::once(c1).chain(rounds.iter().copied()).collect();
            let double_point: Option<Vec<B::Ext>> =
                c2.map(|c2| [c1, c2].into_iter().chain(rounds.iter().copied()).collect());
            let mut at = 0;
            for &(a, relation) in &step.relations {
                b.enter("ladder_rel");
                running[a] = descend(b, relation, &wires.halves, at, c1, c2);
                let reached = match relation {
                    Relation::Single => &single_point,
                    Relation::Double => double_point.as_ref().expect("a two-layer step's point"),
                };
                at += relation.layers();
                if heights[a] == i + relation.layers() {
                    leaves[a] = Some((reached.clone(), running[a].0, running[a].1));
                }
                b.leave("ladder_rel");
            }
            point = double_point.unwrap_or(single_point);
            if k == 0
                && let Some((dead, count)) = bin.counted
            {
                emit_counted_steps(
                    b,
                    t,
                    ladder,
                    schedule,
                    (dead, count),
                    plan.double_degree,
                    heights,
                    &mut running,
                    &mut leaves,
                    &point,
                );
            }
            b.leave("ladder_step");
        }
        let mut at_tree = 0;
        for &table in &bin.tables {
            b.enter("ladder_table");
            let trees = plan.tables[table];
            let chunks: Vec<Claim<B::Ext>> = leaves[at_tree..at_tree + trees.count]
                .iter()
                .map(|c| c.clone().expect("every tree reaches its input layer"))
                .collect();
            let tree_outputs = &bus_outputs[trees.first..trees.first + trees.count];
            at_tree += trees.count;
            if trees.count == 1 {
                claims[table] = chunks.into_iter().next();
                outputs[table] = Some(tree_outputs[0]);
                b.leave("ladder_table");
                continue;
            }
            let combine: Vec<B::Ext> = (0..trees.combine_vars).map(|_| t.sample_ext(b)).collect();
            claims[table] = Some(emit_combine_chunks(b, &chunks, &combine));
            outputs[table] = Some(emit_add_fractions(b, tree_outputs));
            b.leave("ladder_table");
        }
        b.leave("ladder_bin");
    }
    let claims = claims
        .into_iter()
        .map(|c| c.expect("every table's tree reaches its input layer"))
        .collect();
    let outputs = outputs
        .into_iter()
        .map(|o| o.expect("every table has its output"))
        .collect();
    b.leave("emit_ladders");
    (claims, outputs)
}

/// The bounded form (route 2): a bin's steps after its first as `m + dead` counted slots, a slot
/// `k ≥ m` inert (its residual gated off, its claims and point unchanged), each slot's
/// transcript resumed from the previous slot's state and the states selected by the activity bit.
#[allow(clippy::too_many_arguments)]
fn emit_counted_steps<B: KcBuild, T: Transcript<B>>(
    b: &mut B,
    transcript: &mut T,
    wires: &[LadderStepWires<B>],
    schedule: &[StepPlan],
    (dead, count): (usize, B::LitFelt),
    double_degree: usize,
    heights: &[usize],
    running: &mut [(B::Ext, B::Ext)],
    leaves: &mut [Option<Claim<B::Ext>>],
    point: &[B::Ext],
) {
    b.enter("emit_counted_steps");
    let m = schedule.len();
    let cap = m + dead;
    let bits = usize::BITS as usize - cap.leading_zeros() as usize;
    // The live count is per block: a literal, never an interned value.
    let count = b.felt_lit(count);
    let active = emit_active_bits(b, count, cap, bits);
    let zero = b.ext_code(Code::Zero);
    let mut state = transcript.squeezed();
    let mut padded: Vec<B::Ext> = point.to_vec();
    padded.resize(2 * cap, zero);
    for (k, &a_k) in active.iter().enumerate().skip(1) {
        b.enter("counted_slot");
        let live = k < m;
        let step = if live {
            schedule[k].clone()
        } else {
            StepPlan {
                parent: 2 * k,
                degree: double_degree,
                relations: (0..heights.len()).map(|a| (a, Relation::Double)).collect(),
            }
        };
        let (sumcheck, halves) = if live {
            (wires[k].sumcheck.clone(), wires[k].halves.clone())
        } else {
            (
                vec![vec![zero; step.degree]; step.parent],
                vec![[zero; 4]; step.halves()],
            )
        };
        assert_eq!(step.parent, 2 * k, "a double-ladder step over layer 2k");
        let mut rounds = Vec::with_capacity(step.parent);
        // The slot's `mu` and rounds (each round's evaluations absorbed and its challenge drawn):
        // one piece. Its ports are the transcript's state (the previous slot's, selected) and
        // every round's evaluations; it hands back `mu`, the challenges and the state after the
        // last draw.
        let key = PieceKey {
            label: "counted_rounds",
            words: vec![step.degree as u64, sumcheck.len() as u64],
            lits: Vec::new(),
            elits: Vec::new(),
        };
        let mut ports = Ports::<B>::new();
        state.put(&mut ports);
        for evaluations in &sumcheck {
            ports.ext_run(evaluations);
        }
        type Rounds<E, S> = (OutExt<E>, (Vec<OutExt<E>>, S));
        let (OutExt(mu), (drawn, exit)): Rounds<B::Ext, T::State> =
            b.piece(&key, &ports, |b, _| {
                let mut t = T::resumed(state.clone());
                let mu = t.sample_ext(b);
                let mut drawn = Vec::with_capacity(sumcheck.len());
                for evaluations in &sumcheck {
                    b.enter("counted_round");
                    assert_eq!(evaluations.len(), step.degree, "the step's degree");
                    for e in evaluations {
                        t.absorb_ext(b, *e);
                    }
                    drawn.push(OutExt(t.sample_ext(b)));
                    b.leave("counted_round");
                }
                (OutExt(mu), (drawn, t.squeezed()))
            });
        rounds.extend(drawn.into_iter().map(|OutExt(r)| r));
        // The slot's tail as pieces whose keys never carry the slot's index, and where the work
        // repeats, never the step's relation list: the halves absorbed and `c₁, c₂` drawn (key: the
        // halves count); the weights and the claim (key: each relation's running slot); the rounds'
        // residual and eq (their own pieces, one a round and one eq); the relation and the gated
        // check (key: each relation's layers); each relation's lines and running muxes (key: its
        // layers); the transcript state and the padded point selected by the activity bit (key:
        // the two widths). Each piece's ports are every wire it reads.
        let mut trees: Vec<usize> = Vec::new();
        let slot_of: Vec<usize> = step
            .relations
            .iter()
            .map(|&(a, _)| match trees.iter().position(|&x| x == a) {
                Some(i) => i,
                None => {
                    trees.push(a);
                    trees.len() - 1
                }
            })
            .collect();
        let at_slot: Vec<(usize, Relation)> = step
            .relations
            .iter()
            .zip(&slot_of)
            .map(|(&(_, relation), &slot)| (slot, relation))
            .collect();
        let olds: Vec<B::Ext> = trees
            .iter()
            .flat_map(|&a| [running[a].0, running[a].1])
            .collect();
        let tail_key = |label: &'static str, words: Vec<u64>| PieceKey {
            label,
            words,
            lits: Vec::new(),
            elits: Vec::new(),
        };
        // Every slot draws `c₁, c₂`, live or dead, whatever its relations.
        let mut ports = Ports::<B>::new();
        exit.put(&mut ports);
        for h in &halves {
            ports.ext_run(h);
        }
        let key = tail_key("counted_head", vec![halves.len() as u64]);
        type Head<E, S> = ((OutExt<E>, OutExt<E>), S);
        let ((OutExt(c1), OutExt(c2)), fresh): Head<B::Ext, T::State> =
            b.piece(&key, &ports, |b, _| {
                let mut t = T::resumed(exit);
                for h in &halves {
                    b.enter("counted_half");
                    for v in h {
                        t.absorb_ext(b, *v);
                    }
                    b.leave("counted_half");
                }
                let c1 = t.sample_ext(b);
                let c2 = t.sample_ext(b);
                ((OutExt(c1), OutExt(c2)), t.squeezed())
            });
        let mut words = vec![at_slot.len() as u64];
        words.extend(slot_of.iter().map(|&s| s as u64));
        let key = tail_key("counted_claim", words);
        let mut ports = Ports::<B>::new();
        ports.ext_run(&[mu]);
        ports.ext_run(&olds);
        let (weights, OutExt(claimed)): (Vec<OutExt<B::Ext>>, OutExt<B::Ext>) =
            b.piece(&key, &ports, |b, _| {
                let local: Vec<(B::Ext, B::Ext)> =
                    olds.chunks(2).map(|pq| (pq[0], pq[1])).collect();
                let weights = emit_challenge_powers(b, mu, 2 * at_slot.len());
                let claimed = step_claim(b, &weights, &at_slot, &local, "counted_claim");
                (weights.into_iter().map(OutExt).collect(), OutExt(claimed))
            });
        let weights: Vec<B::Ext> = weights.into_iter().map(|OutExt(w)| w).collect();
        let residual = emit_sumcheck_rounds(b, claimed, &sumcheck, &rounds);
        let eq_at = emit_eq_eval(b, &padded[..step.parent], &rounds);
        let mut words = vec![at_slot.len() as u64];
        words.extend(
            at_slot
                .iter()
                .map(|&(_, relation)| relation.layers() as u64),
        );
        let key = tail_key("counted_check", words);
        let mut ports = Ports::<B>::new();
        ports.ext_run(&weights);
        for h in &halves {
            ports.ext_run(h);
        }
        ports.ext_run(&[eq_at, residual, zero]);
        ports.bit_run(&[a_k]);
        let () = b.piece(&key, &ports, |b, _| {
            let relation = emit_relation(b, &weights, &at_slot, &halves);
            let expected = b.emul(eq_at, relation);
            // Gated: a dead slot's residual is the prover's garbage, a live one must vanish.
            let diff = b.esub(expected, residual);
            let gate = b.bit_felt(a_k);
            let gated = b.emul_base(diff, gate);
            b.assert_eq_ext(gated, zero);
        });
        let mut local: Vec<(B::Ext, B::Ext)> = olds.chunks(2).map(|pq| (pq[0], pq[1])).collect();
        let mut news = Vec::with_capacity(at_slot.len());
        let mut at = 0;
        for &(slot, relation) in &at_slot {
            let layers = relation.layers();
            let mine = &halves[at..at + layers];
            let (old_p, old_q) = local[slot];
            let key = tail_key("counted_rel", vec![layers as u64]);
            let mut ports = Ports::<B>::new();
            for h in mine {
                ports.ext_run(h);
            }
            ports.ext_run(&[c1, c2, old_p, old_q]);
            ports.bit_run(&[a_k]);
            let (OutExt(p), OutExt(q)) = b.piece(&key, &ports, |b, _| {
                b.enter("counted_rel");
                // A two-layer tree's four lines at `c₁` first, then `p` and `q` at `c₂`.
                let (p, q) = match relation {
                    Relation::Single => descend(b, relation, mine, 0, c1, None),
                    Relation::Double => {
                        let [p0_lo, p0_hi, q0_lo, q0_hi] = mine[0];
                        let [p1_lo, p1_hi, q1_lo, q1_hi] = mine[1];
                        let p0 = emit_line(b, p0_lo, p0_hi, c1);
                        let p1 = emit_line(b, p1_lo, p1_hi, c1);
                        let q0 = emit_line(b, q0_lo, q0_hi, c1);
                        let q1 = emit_line(b, q1_lo, q1_hi, c1);
                        (emit_line(b, p0, p1, c2), emit_line(b, q0, q1, c2))
                    }
                };
                let (old_p, old_q, p, q) = (
                    b.ext_cell(old_p),
                    b.ext_cell(old_q),
                    b.ext_cell(p),
                    b.ext_cell(q),
                );
                let p = b.mux(a_k, old_p, p);
                let q = b.mux(a_k, old_q, q);
                let out = (OutExt(b.cell_ext(p)), OutExt(b.cell_ext(q)));
                b.leave("counted_rel");
                out
            });
            at += layers;
            local[slot] = (p, q);
            news.push((p, q));
        }
        let fresh_point: Vec<B::Ext> = [c1, c2].into_iter().chain(rounds).collect();
        let key = tail_key(
            "counted_select",
            vec![padded.len() as u64, fresh_point.len() as u64],
        );
        let mut ports = Ports::<B>::new();
        state.put(&mut ports);
        fresh.put(&mut ports);
        ports.ext_run(&padded);
        ports.ext_run(&fresh_point);
        ports.bit_run(&[a_k]);
        let (next, sel): (T::State, Vec<OutExt<B::Ext>>) = b.piece(&key, &ports, |b, _| {
            let next = T::mux_state(b, a_k, &state, &fresh);
            let mut sel = Vec::with_capacity(padded.len());
            for (i, x) in padded.iter().enumerate() {
                match fresh_point.get(i) {
                    Some(&f) => {
                        b.enter("counted_pad_sel");
                        let (xc, fc) = (b.ext_cell(*x), b.ext_cell(f));
                        let s = b.mux(a_k, xc, fc);
                        sel.push(OutExt(b.cell_ext(s)));
                        b.leave("counted_pad_sel");
                    }
                    None => sel.push(OutExt(*x)),
                }
            }
            (next, sel)
        });
        for (k, &(a, relation)) in step.relations.iter().enumerate() {
            running[a] = news[k];
            if live && heights[a] == step.parent + relation.layers() {
                let reached: Vec<B::Ext> = match relation {
                    Relation::Single => core::iter::once(c1)
                        .chain(fresh_point[2..].iter().copied())
                        .collect(),
                    Relation::Double => fresh_point.clone(),
                };
                leaves[a] = Some((reached, running[a].0, running[a].1));
            }
        }
        state = next;
        for (x, OutExt(s)) in padded.iter_mut().zip(sel) {
            *x = s;
        }
        b.leave("counted_slot");
    }
    *transcript = T::resumed(state);
    b.leave("emit_counted_steps");
}
