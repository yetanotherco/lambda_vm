//! Test-only items of the batched WHIR leaf.

use super::*;

/// `Σ_a w_{2a}·N_a + w_{2a+1}·Q_a` over a step's trees with `w_0` the literal
/// one, `(N_a, Q_a)` a one-layer tree's half's fraction (3 rows) or a
/// two-layer tree's `(N₀D₁ + N₁D₀, D₀D₁)` over its two halves (9 rows): the
/// host's `step_relation`. Each tree adds two rows to fold, the first one.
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

/// `lo + c·(hi − lo)`.
pub(crate) fn emit_line(b: &mut LfmBuilder, lo: Ext, hi: Ext, c: Ext) -> Ext {
    kc_body::ladder::emit_line(b, lo, hi, c)
}

/// A cut table's chunk claims, all at one point `P`, combined at `s'` into
/// the claim of its one padded tree at `s' ‖ P` — the host's
/// `combine_chunk_claims`: `p̃ = Σ_{j<c} eq(s', j)·p̃_j` and
/// `q̃ = Σ_{j<c} eq(s', j)·q̃_j + Σ_{c≤j<2^ℓ} eq(s', j)`. `c + 1 + ℓ + 2·(2^ℓ − 1)
/// + c + 2^ℓ − c` rows (the eq table's seed is a constant).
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

thread_local! {
    /// Test only (route 2, R3): on this thread, each bin's two-layer ladder runs its steps after
    /// the first as the bounded counted form ([`kc_body::ladder`]) with this many dead slots.
    pub(crate) static BOUNDED_DEAD_STEPS: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

/// The ladders' messages a class carries: every tree's output and one
/// ladder a bin.
pub(super) struct LadderWires<'a> {
    pub(super) bus_outputs: &'a [(Ext, Ext)],
    pub(super) gkr: &'a [Vec<LadderStepWires>],
}

/// Test only (route-2 T2 slice 1 pricing): one ladder step under the production cost model
/// ([`step_cost`]) from a post-squeeze entry (32 bytes pending, nothing in hand): its operation
/// rows, its absorbed and drawn extension elements (the `Unpack`/`Pack` rows among the operations),
/// its BLAKE3 compressions, and the counted slot's MUX rows ([`slot_mux_rows`]).
pub(crate) fn priced_step(step: &LadderStep, ladder: GkrLadder) -> (usize, usize, usize, usize) {
    use super::super::whir_transcript::{ByteSpongeEntry, CANDIDATES_PER_SQUEEZE};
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
pub(crate) fn priced_table_rest(
    shape: &TableShape<'_>,
    shifted: bool,
    nmax: usize,
) -> (usize, usize, usize) {
    use super::super::whir_transcript::{ByteSpongeEntry, CANDIDATES_PER_SQUEEZE};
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
