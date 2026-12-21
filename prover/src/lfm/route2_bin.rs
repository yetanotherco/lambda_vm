//! Route 2, piece B3 (T2 slice 4): one complete ladder bin from statement-bound heights.
//!
//! The per-statement bounded routine ([`super::whir_batch`]'s counted steps) fixes each step's
//! relations, degree and halves as program constants. A level-1 program shared by a tuple's
//! statements cannot: two statements of one tuple differ in their trees' heights at the same bin.
//! Here the heights are data, the unary cells `u_{i,j} = [h_i ≥ j]` of B1's descriptor, and the bin
//! runs `K` step slots whatever they are (D-ROUTE2-T2-astra, "Cheaper common L1", bullet 1):
//!
//! - **Relations.** At slot `k` tree `i` descends `r = u_{i,2k+1} + u_{i,2k+2}` layers: active
//!   `u_{i,2k+1}`, two layers `u_{i,2k+2}` (so linear in the cells, nothing hinted). The slot is
//!   live iff a tree is active, its degree is five iff a tree descends two layers.
//! - **Sparse weights.** An active tree's claims take `μ^{2·rank}` and `μ^{2·rank+1}`, `rank` its
//!   index among the slot's active trees: a running power multiplied by `μ²` past each active tree.
//! - **Transcript.** `μ`, `2k` rounds of `3 + 2·[degree 5]` values each (B2a's bounded tail),
//!   each tree's first half tuple if active and second if it descends two layers (B2c's
//!   conditional pieces, in tree order), `c₁`, `c₂` (DoubleC2: every slot draws both).
//! - **Checks.** Each round is evaluated at degree three and five and the claim selected by the
//!   degree bit (a degree-3 round's fourth and fifth values are not read); the residual must equal
//!   `eq(P, ρ)·relation` where the slot is live.
//! - **Leaves.** Tree `i` reaches its input layer at the slot where `u_{i,2k+1} − u_{i,2k+3} = 1`:
//!   its point `(c₁, ρ)` or `(c₁, c₂, ρ)` (zero-padded to `2K`) and its claims are selected there; a
//!   zero-height tree's leaf is its output at the empty point.
//! - **Carry.** The sponge state, running claims and the continuing point are carried through dead
//!   slots unchanged (one MUX each by the live bit).
//!
//! Slot 0 must be live (a tree of height at least one): a bin of zero-height trees only would
//! leave the sponge un-squeezed, a different state shape at the join, and is refused here (an open
//! item: a full checkpoint select at that join).
#![allow(
    clippy::needless_range_loop,
    reason = "index loops mirror the spec and walk several arrays"
)]
#![allow(
    clippy::type_complexity,
    reason = "route-2 PoC: tuple shapes kept as written"
)]
#![cfg_attr(not(test), allow(unused_imports))]
use super::builder::{Bit, Ext, Felt, LfmBuilder};
use super::route2_counts::mux_squeezed_state;
use super::route2_sponge::TwoCaseMutation;
#[cfg(test)]
use super::whir_poly::emit_sumcheck_round_3_or_5;
use super::whir_poly::{MixedRoundMutation, emit_eq_eval};
use super::whir_transcript::WhirTranscript;
use crate::tables::types::{FE, FEE};

/// The wires of one step slot: `2k` rounds of five values (a degree-3 round's last two zero) and
/// the proof's half tuples (`[p_lo, p_hi, q_lo, q_hi]`) as a compact stream of `2·trees` pieces:
/// the live ones in the native order (tree by tree, a tree's first if it is active, its second if
/// it descends two layers), then zeros.
#[derive(Clone, Debug)]
#[cfg(test)]
pub(crate) struct BinSlotWires {
    pub rounds: Vec<[Ext; 5]>,
    pub stream: Vec<[Ext; 4]>,
}

/// A tree's input claim: its point zero-padded to `2K`, and `p`, `q`.
#[derive(Clone, Debug)]
#[cfg(test)]
pub(crate) struct BinLeaf {
    pub point: Vec<Ext>,
    pub p: Ext,
    pub q: Ext,
}

/// A test-only deviation (see `route2_sponge::Mutation`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum BinMutation {
    Honest,
    /// Weights by tree index instead of rank among active trees.
    RankAllTrees,
    /// Dead slots advance the carried sponge state.
    NoExitMux,
    /// A tree's second half tuple read at its first one's offset plus one whatever its first's
    /// presence (the prefix offsets count only the first pieces).
    OffsetsFirstOnly,
    /// A tree's leaf point read one row of the challenge table too high.
    LeafRowShift,
    /// Lever B: the quintic inner level (`Δ⁴`, `Δ⁵`) enters a degree-3 round's arithmetic.
    CubicReadsHigh,
    /// Lever B: no canonical-zero rule on a degree-3 round's fourth and fifth values.
    NoDeadZero,
    /// Lever B: `NoDeadZero`, and a degree-3 round's final block reads the round's fourth value
    /// instead of constant zeros.
    ShortReadsTailNoDeadZero,
    /// Lever B: no canonical-zero rule on a dead slot's first three round values.
    NoDeadRoundZero,
    /// Lever B: the round digests selected by the negated degree bit.
    HashUsesWrongDegree,
    /// Lever B: the interpolation's inner level selected by the negated degree bit.
    NewtonUsesWrongDegree,
    /// Lever B: the fourth / fifth-value zero rule gated by the degree bit instead of its negation.
    DeadZeroUsesWrongDegree,
    /// Lever B: the quintic interpolation reads `g(4)` as zero.
    QuinticIgnoresV4,
    /// Lever B: the quintic interpolation reads `g(5)` as zero.
    QuinticIgnoresV5,
}

impl BinMutation {
    /// The round hash's and the interpolation's deviations.
    #[cfg(test)]
    fn round(self) -> (TwoCaseMutation, MixedRoundMutation) {
        let hash = match self {
            Self::ShortReadsTailNoDeadZero => TwoCaseMutation::ShortReadsTailNoDeadZero,
            Self::NoDeadZero => TwoCaseMutation::NoDeadZero,
            Self::HashUsesWrongDegree => TwoCaseMutation::HashUsesWrongDegree,
            Self::DeadZeroUsesWrongDegree => TwoCaseMutation::DeadZeroUsesWrongDegree,
            _ => TwoCaseMutation::Honest,
        };
        let newton = match self {
            Self::CubicReadsHigh => MixedRoundMutation::CubicReadsHigh,
            Self::NewtonUsesWrongDegree => MixedRoundMutation::WrongDegree,
            Self::QuinticIgnoresV4 => MixedRoundMutation::QuinticIgnoresV4,
            Self::QuinticIgnoresV5 => MixedRoundMutation::QuinticIgnoresV5,
            _ => MixedRoundMutation::Honest,
        };
        (hash, newton)
    }
}

#[cfg(test)]
thread_local! {
    /// B7 price: rows by chip per section of [`emit_tuple_bin`] (test builds only).
    pub(crate) static BIN_SECTIONS: core::cell::RefCell<
        std::collections::BTreeMap<&'static str, [usize; super::compiler::NUM_CHIPS]>,
    > = const { core::cell::RefCell::new(std::collections::BTreeMap::new()) };
}

/// Charge the instructions `from..` to `section` (test builds only).
#[allow(unused_variables)]
#[cfg(test)]
fn charge(b: &LfmBuilder, from: &mut usize, section: &'static str) {
    #[cfg(test)]
    BIN_SECTIONS.with(|m| {
        let mut m = m.borrow_mut();
        let r = m.entry(section).or_insert([0; super::compiler::NUM_CHIPS]);
        for i in &b.instrs()[*from..] {
            let (c, n) = super::compiler::chip_rows_of(i);
            r[c] += n;
        }
    });
    *from = b.instrs().len();
}

/// `(p_lo q_hi + p_hi q_lo, q_lo q_hi)`.
#[cfg(test)]
fn fraction(b: &mut LfmBuilder, h: [Ext; 4]) -> (Ext, Ext) {
    let [p_lo, p_hi, q_lo, q_hi] = h;
    let cross = b.emul(p_lo, q_hi);
    let numerator = b.emul_add(p_hi, q_lo, cross);
    let denominator = b.emul(q_lo, q_hi);
    (numerator, denominator)
}

/// `lo + c·(hi − lo)`.
#[cfg(test)]
fn line(b: &mut LfmBuilder, lo: Ext, hi: Ext, c: Ext) -> Ext {
    let spread = b.esub(hi, lo);
    b.emul_add(c, spread, lo)
}

#[cfg(test)]
fn pick(b: &mut LfmBuilder, bit: Felt, if0: Ext, if1: Ext) -> Ext {
    b.select(Bit(bit.addr()), if0.as_cell(), if1.as_cell())
        .0
        .as_ext()
}

/// `1 − Π (1 − x_i)` over booleans: whether any is one.
#[cfg(test)]
fn any(b: &mut LfmBuilder, xs: &[Felt]) -> Felt {
    let one = b.felt_const(FE::one());
    let mut none = one;
    for &x in xs {
        let not_x = b.sub(one, x);
        none = b.mul(none, not_x);
    }
    b.sub(one, none)
}

/// One bin's ladder over heights given as unary cells (`unary[i][j − 1] = [h_i ≥ j]`, held boolean
/// and non-increasing by the caller, `2K` cells a tree), the trees' outputs already absorbed by
/// the caller, `slots` the `K` step slots' wires. Leaves the transcript post-squeeze at the last
/// live slot's `c₂`; returns each tree's input claim.
#[cfg(test)]
pub(crate) fn emit_tuple_bin(
    b: &mut LfmBuilder,
    transcript: &mut WhirTranscript,
    unary: &[Vec<Felt>],
    outputs: &[(Ext, Ext)],
    slots: &[BinSlotWires],
    mutation: BinMutation,
) -> Vec<BinLeaf> {
    let one = b.felt_const(FE::one());
    emit_tuple_bin_gated(b, transcript, unary, outputs, slots, one, mutation)
}

/// [`emit_tuple_bin`] for a bin that may be dead (a routed stream's bin past its last, B4b):
/// slot 0 is live iff `bin_live` (a descriptor bit). A dead bin's routine runs on junk and its
/// result is discarded by the caller (its transcript state muxed back).
#[cfg(test)]
pub(crate) fn emit_tuple_bin_gated(
    b: &mut LfmBuilder,
    transcript: &mut WhirTranscript,
    unary: &[Vec<Felt>],
    outputs: &[(Ext, Ext)],
    slots: &[BinSlotWires],
    bin_live: Felt,
    mutation: BinMutation,
) -> Vec<BinLeaf> {
    let trees = unary.len();
    let cap = slots.len();
    assert!(trees >= 1 && cap >= 1, "a bin has a tree and a slot");
    assert_eq!(outputs.len(), trees, "an output a tree");
    for u in unary {
        assert_eq!(u.len(), 2 * cap, "a tree's unary height covers 2K layers");
    }
    for (k, s) in slots.iter().enumerate() {
        assert_eq!(s.rounds.len(), 2 * k, "slot {k} runs 2k rounds");
        assert_eq!(
            s.stream.len(),
            2 * trees,
            "a stream of two half tuples a tree"
        );
    }
    let zero = b.felt_const(FE::zero());
    let one = b.felt_const(FE::one());
    let zero_e = b.ext_const(&FEE::zero());
    let one_e = b.ext_const(&FEE::one());
    // u_{i,j}: 1 at j = 0, the cell for 1 ≤ j ≤ 2K, 0 past the cap.
    let u = |i: usize, j: usize| -> Felt {
        match j {
            0 => one,
            j if j <= 2 * cap => unary[i][j - 1],
            _ => zero,
        }
    };
    let mut running: Vec<(Ext, Ext)> = outputs.to_vec();
    // A zero-height tree's leaf: its output at the empty point.
    let mut leaves: Vec<BinLeaf> = outputs
        .iter()
        .map(|&(p, q)| BinLeaf {
            point: vec![zero_e; 2 * cap],
            p,
            q,
        })
        .collect();
    let mut state = None;
    let mut padded: Vec<Ext> = vec![zero_e; 2 * cap];
    let four = b.felt_const(FE::from(4u64));
    // One table over every slot's stream (`8·trees` values a slot), then a zero sentinel piece.
    let per_slot = 8 * trees;
    let mut nodes: Vec<super::builder::Cell> = slots
        .iter()
        .flat_map(|s| s.stream.iter().flatten().map(Ext::as_cell))
        .collect();
    nodes.extend(std::iter::repeat_n(zero_e.as_cell(), 4));
    let halves_table = b.cap_table(&nodes);
    let sentinel = b.felt_const(FE::from((per_slot * cap) as u64));
    // The leaf rows (one a height `0..=2K`), filled slot by slot: row 0 the empty point, row
    // `2k + 1` slot k's single-layer point, row `2k + 2` its two-layer point.
    let mut leaf_rows: Vec<Vec<Ext>> = vec![vec![zero_e; 2 * cap]];
    let mut mark = b.instrs().len();
    for (k, slot) in slots.iter().enumerate() {
        charge(b, &mut mark, "other");
        let active: Vec<Felt> = (0..trees).map(|i| u(i, 2 * k + 1)).collect();
        let double: Vec<Felt> = (0..trees).map(|i| u(i, 2 * k + 2)).collect();
        let live = any(b, &active);
        let five = any(b, &double);
        if k == 0 {
            // Slot 0 is live iff the bin is: a live bin has a tree of height at least one.
            b.assert_eq(live, bin_live);
        }
        let mut t = match &state {
            None => transcript.clone(),
            Some(s) => WhirTranscript::from_squeezed_state(Clone::clone(s)),
        };
        charge(b, &mut mark, "live/degree bits");
        let mu = t.sample_ext(b);
        charge(b, &mut mark, "sponge: mu");
        // Lever B: each round hashed at 3 or 5 values by the bound degree bit (shared first block,
        // constant-zero padding a length, digests selected), one draw. Dead data is canonical
        // zeros: a dead slot's (or dead bin's) first three values here, the fourth and fifth of
        // any degree-3 round in the absorb.
        let (round_hash, round_newton) = mutation.round();
        let dead = (!slot.rounds.is_empty() && mutation != BinMutation::NoDeadRoundZero)
            .then(|| b.sub(one, live));
        let mut rho = Vec::with_capacity(2 * k);
        for evals in &slot.rounds {
            if let Some(dead) = dead {
                for &v in &evals[..3] {
                    let gated = b.emul_base(v, dead);
                    let _ = b.ediv(gated, zero_e);
                }
            }
            t.absorb_exts_two_case(b, evals, five, 3, 5, round_hash);
            rho.push(t.sample_ext(b));
        }
        charge(b, &mut mark, "sponge: rounds");
        // The half tuples: the compact stream's first `H = Σ (active + double)` pieces hashed as
        // one bounded segment, and each tree's pieces read back from the table at their prefix
        // offsets (a dead piece reads the sentinel).
        let mut offsets = Vec::with_capacity(trees);
        let mut off = zero;
        for i in 0..trees {
            offsets.push(off);
            off = b.add(off, active[i]);
            if mutation != BinMutation::OffsetsFirstOnly {
                off = b.add(off, double[i]);
            }
        }
        let values: Vec<Ext> = slot.stream.iter().flatten().copied().collect();
        let count = b.mul(off, four);
        let reachable: Vec<usize> = (0..=2 * trees).map(|h| 4 * h).collect();
        t.absorb_exts_bounded(b, &values, count, &reachable);
        let base = b.felt_const(FE::from((per_slot * k) as u64));
        let halves: Vec<[[Ext; 4]; 2]> = (0..trees)
            .map(|i| {
                // Piece index → value index: `base + 4·off (+4)`, or the sentinel where absent.
                let at = b.mul_add(offsets[i], four, base);
                let first = b.sub(at, sentinel);
                let first = b.mul_add(active[i], first, sentinel);
                let at2 = b.add(at, four);
                let second = b.sub(at2, sentinel);
                let second = b.mul_add(double[i], second, sentinel);
                [first, second].map(|start| {
                    core::array::from_fn(|j| {
                        let idx = if j == 0 {
                            start
                        } else {
                            let jc = b.felt_const(FE::from(j as u64));
                            b.add(start, jc)
                        };
                        b.cap_read_at(halves_table, idx).as_ext()
                    })
                })
            })
            .collect();
        let c1 = t.sample_ext(b);
        let c2 = t.sample_ext(b);
        charge(b, &mut mark, "sponge: halves + c1 c2");

        // The claim and the relation, each active tree at its rank's weights.
        let mu2 = b.emul(mu, mu);
        let mut weight = one_e;
        let mut claimed = zero_e;
        let mut relation = zero_e;
        let mut descended: Vec<(Ext, Ext)> = Vec::with_capacity(trees);
        for i in 0..trees {
            let (p, q) = running[i];
            let mq = b.emul(mu, q);
            let pq = b.eadd(p, mq);
            let term = b.emul(weight, pq);
            let term = b.emul_base(term, active[i]);
            claimed = b.eadd(claimed, term);
            let [h0, h1] = halves[i];
            let (n0, d0) = fraction(b, h0);
            let (n1, d1) = fraction(b, h1);
            let cross = b.emul(n0, d1);
            let n_double = b.emul_add(n1, d0, cross);
            let d_double = b.emul(d0, d1);
            let n = pick(b, double[i], n0, n_double);
            let d = pick(b, double[i], d0, d_double);
            let md = b.emul(mu, d);
            let nd = b.eadd(n, md);
            let term = b.emul(weight, nd);
            let term = b.emul_base(term, active[i]);
            relation = b.eadd(relation, term);
            let next = b.emul(weight, mu2);
            weight = match mutation {
                BinMutation::RankAllTrees => next,
                _ => pick(b, active[i], weight, next),
            };
            // The tree's claims one or two layers down.
            let p_single = line(b, h0[0], h0[1], c1);
            let q_single = line(b, h0[2], h0[3], c1);
            let p1 = line(b, h1[0], h1[1], c1);
            let q1 = line(b, h1[2], h1[3], c1);
            let p_double = line(b, p_single, p1, c2);
            let q_double = line(b, q_single, q1, c2);
            descended.push((
                pick(b, double[i], p_single, p_double),
                pick(b, double[i], q_single, q_double),
            ));
        }
        charge(b, &mut mark, "claims/relation/descent");
        let mut residual = claimed;
        for (evals, &r) in slot.rounds.iter().zip(&rho) {
            residual = emit_sumcheck_round_3_or_5(b, residual, evals, r, five, round_newton);
        }
        let eq_at = emit_eq_eval(b, &padded[..2 * k], &rho);
        let expected = b.emul(eq_at, relation);
        let diff = b.esub(expected, residual);
        let gated = b.emul_base(diff, live);
        b.assert_eq_ext(gated, zero_e);

        charge(b, &mut mark, "rounds check");
        // Running claims, leaves.
        let single_point: Vec<Ext> = std::iter::once(c1).chain(rho.iter().copied()).collect();
        let double_point: Vec<Ext> = [c1, c2].into_iter().chain(rho.iter().copied()).collect();
        for point in [&single_point, &double_point] {
            leaf_rows.push(
                (0..2 * cap)
                    .map(|j| point.get(j).copied().unwrap_or(zero_e))
                    .collect(),
            );
        }
        for i in 0..trees {
            let (np, nq) = descended[i];
            let (op, oq) = running[i];
            running[i] = (pick(b, active[i], op, np), pick(b, active[i], oq, nq));
            let reach = b.sub(u(i, 2 * k + 1), u(i, 2 * k + 3));
            let leaf = &leaves[i];
            leaves[i] = BinLeaf {
                point: Vec::new(),
                p: pick(b, reach, leaf.p, np),
                q: pick(b, reach, leaf.q, nq),
            };
        }

        charge(b, &mut mark, "running + leaves");
        // Carry: the sponge state and the continuing point where the slot is live.
        let fresh = t.squeezed_state().expect("a slot ends just after c₂");
        state = Some(match (state, mutation) {
            (None, _) | (Some(_), BinMutation::NoExitMux) => fresh,
            (Some(old), _) => mux_squeezed_state(b, Bit(live.addr()), &old, &fresh),
        });
        for (x, &f) in padded.iter_mut().zip(&double_point) {
            *x = pick(b, live, *x, f);
        }
    }
    charge(b, &mut mark, "carry");
    // Leaf points: tree `i` exits at the slot where its height runs out, so its point is the row
    // of its height `h_i = Σ_j u_{i,j}` (a zero-height tree reads the empty point).
    let width = 2 * cap;
    let leaf_nodes: Vec<super::builder::Cell> =
        leaf_rows.iter().flatten().map(Ext::as_cell).collect();
    let leaf_table = b.cap_table(&leaf_nodes);
    let width_c = b.felt_const(FE::from(width as u64));
    for (i, leaf) in leaves.iter_mut().enumerate() {
        let mut h = unary[i][0];
        for &c in &unary[i][1..] {
            h = b.add(h, c);
        }
        if mutation == BinMutation::LeafRowShift {
            h = b.add(h, one);
        }
        let row = b.mul(h, width_c);
        leaf.point = (0..width)
            .map(|j| {
                let idx = if j == 0 {
                    row
                } else {
                    let jc = b.felt_const(FE::from(j as u64));
                    b.add(row, jc)
                };
                b.cap_read_at(leaf_table, idx).as_ext()
            })
            .collect();
    }
    charge(b, &mut mark, "leaf points");
    *transcript = WhirTranscript::from_squeezed_state(state.expect("a slot"));
    leaves
}

/// B7 price: rows by chip of one tuple bin's routine at `trees` trees and `cap` step slots, as
/// [`emit_tuple_bin`] emits it (no proof). Returns the routine's rows and the reserved wires' hint
/// rows (one a value: the unary cells, `2k` rounds of five values a slot, a stream of two half
/// tuples a tree a slot). Native work is not counted: the outputs' absorbs and the hash under the
/// first draw (`μ` of slot 0, measured on the same setup and one plain draw, then subtracted).
#[cfg(test)]
pub(crate) fn tuple_bin_rows(
    trees: usize,
    cap: usize,
) -> ([usize; super::compiler::NUM_CHIPS], usize) {
    use super::compiler::{NUM_CHIPS, chip_rows_of};
    use super::edsl::WrapHash;
    let len = trees * 2 * cap + 2 * trees + (0..cap).map(|k| 10 * k + 8 * trees).sum::<usize>();
    let measure = |bin: bool| -> [usize; NUM_CHIPS] {
        let mut b = LfmBuilder::new()
            .with_wrap_hash(WrapHash::Blake3)
            .with_b3_lean(true);
        let a = b.declare_arena(len as u32);
        let mut at = 0u32;
        let mut felt = |b: &mut LfmBuilder| {
            at += 1;
            b.hint_felt(a, at - 1)
        };
        let unary: Vec<Vec<Felt>> = (0..trees)
            .map(|_| (0..2 * cap).map(|_| felt(&mut b)).collect())
            .collect();
        let mut ext = |b: &mut LfmBuilder| Ext(felt(b).addr());
        let outputs: Vec<(Ext, Ext)> = (0..trees).map(|_| (ext(&mut b), ext(&mut b))).collect();
        let slots: Vec<BinSlotWires> = (0..cap)
            .map(|k| BinSlotWires {
                rounds: (0..2 * k)
                    .map(|_| core::array::from_fn(|_| ext(&mut b)))
                    .collect(),
                stream: (0..2 * trees)
                    .map(|_| core::array::from_fn(|_| ext(&mut b)))
                    .collect(),
            })
            .collect();
        let mut t = WhirTranscript::for_builder(&mut b);
        t.absorb_const_bytes(b"ladder");
        for &(p, q) in &outputs {
            t.absorb_ext(&mut b, p);
            t.absorb_ext(&mut b, q);
        }
        let mark = b.instrs().len();
        if bin {
            let leaves = emit_tuple_bin(
                &mut b,
                &mut t,
                &unary,
                &outputs,
                &slots,
                BinMutation::Honest,
            );
            for l in &leaves {
                b.public(l.p.as_cell());
            }
        } else {
            let mu = t.sample_ext(&mut b);
            b.public(mu.as_cell());
        }
        let mut rows = [0usize; NUM_CHIPS];
        for i in &b.instrs()[mark..] {
            let (c, n) = chip_rows_of(i);
            rows[c] += n;
        }
        rows[super::compiler::chip::PUBLIC] = 0;
        rows
    };
    let all = measure(true);
    let native = measure(false);
    (
        core::array::from_fn(|i| all[i].saturating_sub(native[i])),
        len - 2 * trees,
    )
}

/// Lever M (like-for-like price): rows by chip of today's straight ladder over ONE bin of trees at
/// `heights` (the production [`super::whir_batch::emit_ladders`], counted to `cap` step slots for
/// F/W/P as the route-2 level 1 runs them), measured as [`tuple_bin_rows`] measures a tuple bin:
/// the outputs' absorbs and the first draw's hash (native work) subtracted. Returns the rows and the
/// compact wires (each step's `parent · degree` round values and four a half).
#[cfg(test)]
pub(crate) fn straight_bin_rows(
    heights: &[usize],
    cap: Option<usize>,
) -> ([usize; super::compiler::NUM_CHIPS], usize) {
    use super::compiler::{NUM_CHIPS, chip_rows_of};
    use super::edsl::WrapHash;
    use super::whir_batch::{LadderStepWires, emit_ladders};
    use multilinear::gkr_lockstep::ladder_steps;
    use multilinear::whir_chain::{GkrLadder, GkrPack};
    use stark::multilinear_table::{ArgueShape, argue_plan_packed};
    let shapes: Vec<ArgueShape> = heights
        .iter()
        .map(|&h| ArgueShape {
            num_vars: h,
            input_vars: h,
            degree: 2,
            shifted: false,
            interactions: 1,
        })
        .collect();
    let plan = argue_plan_packed(&shapes, 60, GkrPack::Off);
    assert_eq!(plan.bins.len(), 1, "one bin");
    let tree_heights: Vec<usize> = plan.bins[0].iter().map(|&t| plan.tree_vars(t)).collect();
    let steps = ladder_steps(&tree_heights, GkrLadder::DoubleC2);
    let wires: usize = steps
        .iter()
        .map(|s| s.parent * s.degree + 4 * s.halves())
        .sum();
    let n = heights.len();
    let measure = |full: bool| -> [usize; NUM_CHIPS] {
        let mut b = LfmBuilder::new()
            .with_wrap_hash(WrapHash::Blake3)
            .with_b3_lean(true);
        let a = b.declare_arena((2 * n + wires) as u32);
        let mut at = 0u32;
        let mut ext = |b: &mut LfmBuilder| {
            at += 1;
            b.hint_word(a, at - 1).as_ext()
        };
        let outputs: Vec<(Ext, Ext)> = (0..n).map(|_| (ext(&mut b), ext(&mut b))).collect();
        let gkr: Vec<LadderStepWires> = steps
            .iter()
            .map(|s| LadderStepWires {
                sumcheck: (0..s.parent)
                    .map(|_| (0..s.degree).map(|_| ext(&mut b)).collect())
                    .collect(),
                halves: (0..s.halves())
                    .map(|_| core::array::from_fn(|_| ext(&mut b)))
                    .collect(),
            })
            .collect();
        let mut t = WhirTranscript::for_builder(&mut b);
        t.absorb_const_bytes(b"ladder");
        let mark = b.instrs().len();
        if full {
            let (claims, _) = emit_ladders(
                &mut b,
                &mut t,
                &outputs,
                &[gkr],
                &plan,
                GkrLadder::DoubleC2,
                cap,
            );
            let _ = claims;
        } else {
            for &(p, q) in &outputs {
                t.absorb_ext(&mut b, p);
                t.absorb_ext(&mut b, q);
            }
            let mu = t.sample_ext(&mut b);
            b.public(mu.as_cell());
        }
        let mut rows = [0usize; NUM_CHIPS];
        for i in &b.instrs()[mark..] {
            let (c, n) = chip_rows_of(i);
            rows[c] += n;
        }
        rows[super::compiler::chip::PUBLIC] = 0;
        rows
    };
    let all = measure(true);
    let native = measure(false);
    (
        core::array::from_fn(|i| all[i].saturating_sub(native[i])),
        wires,
    )
}

#[cfg(all(test, not(feature = "blake2b-320")))]
mod tests {
    use crypto::fiat_shamir::default_transcript::DefaultTranscript;
    use crypto::fiat_shamir::is_transcript::IsTranscript;
    use crypto::fiat_shamir::transcript_hash::Blake3StdTranscriptHash;
    use multilinear::gkr::{FractionLayer, GkrClaim};
    use multilinear::gkr_lockstep::{LockstepProof, prove, verify};
    use multilinear::mle::Mle;
    use multilinear::whir_chain::GkrLadder;

    use super::*;
    use crate::lfm::compiler::{LfmProgram, compile};
    use crate::lfm::edsl::WrapHash;
    use crate::lfm::executor::execute;
    use crate::lfm::mask;
    use crate::lfm::route2_phase_c::ClaimedMutation;
    use crate::lfm::word::{LfmWord, base_word, ext_word, word_as_ext};
    use crate::tables::types::GoldilocksExtension;

    type Host = DefaultTranscript<GoldilocksExtension, Blake3StdTranscriptHash>;

    /// Trees and slots of the fixture bin.
    const TREES: usize = 3;
    const CAP: usize = 3;

    fn ext_from(seed: u64) -> FEE {
        FEE::new([
            FE::from(seed),
            FE::from(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)),
            FE::from(seed.wrapping_add(0x1234_5678_9ABC_DEF0)),
        ])
    }

    fn trees(heights: &[usize]) -> Vec<Vec<FractionLayer<GoldilocksExtension>>> {
        heights
            .iter()
            .enumerate()
            .map(|(t, &k)| {
                let n = 1usize << k;
                let p: Vec<FEE> = (0..n)
                    .map(|i| ext_from(0xB300 + 97 * t as u64 + 3 * i as u64))
                    .collect();
                let q: Vec<FEE> = (0..n)
                    .map(|i| ext_from(0xB3F0 + 89 * t as u64 + 5 * i as u64 + 1))
                    .collect();
                let mut layers =
                    vec![FractionLayer::new(Mle::new(p).unwrap(), Mle::new(q).unwrap()).unwrap()];
                while layers.last().unwrap().num_vars() > 0 {
                    let next = layers.last().unwrap().fold().unwrap();
                    layers.push(next);
                }
                layers.reverse();
                layers
            })
            .collect()
    }

    fn prefix(outputs: &[(FEE, FEE)]) -> Host {
        let mut h = Host::new(&[]);
        h.append_bytes(b"ladder");
        for (p, q) in outputs {
            h.append_field_element(p);
            h.append_field_element(q);
        }
        h
    }

    struct Fixture {
        #[allow(dead_code)]
        heights: Vec<usize>,
        outputs: Vec<(FEE, FEE)>,
        proof: LockstepProof<GoldilocksExtension>,
        claims: Vec<GkrClaim<GoldilocksExtension>>,
        next: FEE,
        state: [u8; 32],
    }

    fn fixture(heights: &[usize]) -> Fixture {
        let trees = trees(heights);
        let outputs: Vec<(FEE, FEE)> = trees
            .iter()
            .map(|t| (t[0].p.evals()[0], t[0].q.evals()[0]))
            .collect();
        let refs: Vec<&[FractionLayer<GoldilocksExtension>]> =
            trees.iter().map(|t| t.as_slice()).collect();
        let mut prover = prefix(&outputs);
        let (proof, _) = prove(&refs, GkrLadder::DoubleC2, &mut prover).expect("prove");
        let mut host = prefix(&outputs);
        let claims =
            verify(&proof, &outputs, heights, GkrLadder::DoubleC2, &mut host).expect("verify");
        let next = host.sample_field_element();
        Fixture {
            heights: heights.to_vec(),
            outputs,
            proof,
            claims,
            next,
            state: host.state(),
        }
    }

    /// Arena: unary heights (`TREES × 2·CAP`), outputs (2 a tree), then per slot `2k` rounds of 5
    /// values and per tree two half tuples of 4.
    fn arena(f: &Fixture, heights: &[usize]) -> Vec<LfmWord> {
        let mut a = Vec::new();
        for &h in heights {
            a.extend((1..=2 * CAP).map(|j| base_word(FE::from(u64::from(h >= j)))));
        }
        for (p, q) in &f.outputs {
            a.push(ext_word(p));
            a.push(ext_word(q));
        }
        let z = FEE::zero();
        for k in 0..CAP {
            let layer = f.proof.layers.get(k);
            for r in 0..2 * k {
                let evals = layer
                    .map(|l| l.sumcheck.rounds[r].evaluations.clone())
                    .unwrap_or_default();
                for j in 0..5 {
                    a.push(ext_word(evals.get(j).unwrap_or(&z)));
                }
            }
            // The proof's halves are compact over the step's active trees in tree order: the
            // stream as it is, then zeros to two a tree.
            push_stream(&mut a, layer, TREES);
        }
        a
    }

    /// A slot's compact stream: the proof's half tuples in their order, zeros to `2·trees`.
    fn push_stream(
        a: &mut Vec<LfmWord>,
        layer: Option<&multilinear::gkr_lockstep::LockstepLayer<GoldilocksExtension>>,
        trees: usize,
    ) {
        let z = FEE::zero();
        let live = layer.map_or(&[][..], |l| l.halves.as_slice());
        assert!(live.len() <= 2 * trees, "at most two halves a tree");
        for th in live {
            for v in [&th.p_lo, &th.p_hi, &th.q_lo, &th.q_hi] {
                a.push(ext_word(v));
            }
        }
        a.extend(std::iter::repeat_n(
            ext_word(&z),
            4 * (2 * trees - live.len()),
        ));
    }

    fn program(mutation: BinMutation) -> LfmProgram {
        let mut b = LfmBuilder::new()
            .with_wrap_hash(WrapHash::Blake3)
            .with_b3_lean(true);
        let len = TREES * 2 * CAP + 2 * TREES + (0..CAP).map(|k| 10 * k + 8 * TREES).sum::<usize>();
        let a = b.declare_arena(len as u32);
        let mut at = 0u32;
        let mut felt = |b: &mut LfmBuilder| {
            at += 1;
            b.hint_felt(a, at - 1)
        };
        let unary: Vec<Vec<Felt>> = (0..TREES)
            .map(|_| {
                let cells: Vec<Felt> = (0..2 * CAP).map(|_| felt(&mut b)).collect();
                match mask::height_cells(&mut b, cells) {
                    mask::Height::Cell(c) => c,
                    mask::Height::Const { .. } => unreachable!(),
                }
            })
            .collect();
        let mut ext = |b: &mut LfmBuilder| {
            let f = felt(b);
            Ext(f.addr())
        };
        let outputs: Vec<(Ext, Ext)> = (0..TREES).map(|_| (ext(&mut b), ext(&mut b))).collect();
        let slots: Vec<BinSlotWires> = (0..CAP)
            .map(|k| BinSlotWires {
                rounds: (0..2 * k)
                    .map(|_| core::array::from_fn(|_| ext(&mut b)))
                    .collect(),
                stream: (0..2 * TREES)
                    .map(|_| core::array::from_fn(|_| ext(&mut b)))
                    .collect(),
            })
            .collect();
        let mut t = WhirTranscript::for_builder(&mut b);
        t.absorb_const_bytes(b"ladder");
        for &(p, q) in &outputs {
            t.absorb_ext(&mut b, p);
            t.absorb_ext(&mut b, q);
        }
        let leaves = emit_tuple_bin(&mut b, &mut t, &unary, &outputs, &slots, mutation);
        let next = t.sample_ext(&mut b);
        for l in &leaves {
            for x in &l.point {
                b.public(x.as_cell());
            }
            b.public(l.p.as_cell());
            b.public(l.q.as_cell());
        }
        b.public(next.as_cell());
        let s = t.state_digest(&mut b);
        for &c in s.cells() {
            b.public(c);
        }
        compile(b.finish())
    }

    fn want(f: &Fixture) -> Vec<FEE> {
        let mut w = Vec::new();
        for c in &f.claims {
            let mut pt = c.point.clone();
            pt.resize(2 * CAP, FEE::zero());
            w.extend(pt);
            w.push(c.p);
            w.push(c.q);
        }
        w.push(f.next);
        w
    }

    fn run(program: &LfmProgram, arena: Vec<LfmWord>) -> Result<(Vec<FEE>, [u8; 32]), String> {
        let exec = execute(program, &[arena]).map_err(|e| format!("{e:?}"))?;
        let w: Vec<LfmWord> = exec.public_words.iter().map(|(_, w)| *w).collect();
        let n = w.len() - 2;
        let mut state = [0u8; 32];
        for (k, word) in w[n..].iter().enumerate() {
            for (h, lane) in word.iter().enumerate() {
                let v = u32::try_from(lane.canonical()).expect("u32");
                state[16 * k + 4 * h..16 * k + 4 * h + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        Ok((
            w[..n]
                .iter()
                .map(|x| word_as_ext(x).expect("ext"))
                .collect(),
            state,
        ))
    }

    /// Height vectors of the gate: even and odd tallest, a mixed close (`[4,3,3]`), all one layer
    /// at the close (`[3,3,3]`), a zero-height tree, every tree at the cap, a one-slot bin and a tree
    /// shorter than the bin's first slot boundary.
    const GATE: [[usize; 3]; 8] = [
        [4, 3, 3],
        [3, 3, 3],
        [6, 1, 0],
        [2, 5, 6],
        [1, 1, 1],
        [6, 6, 6],
        [2, 0, 1],
        [5, 2, 4],
    ];

    /// ★ B3 gate: one program, eight height vectors (the heights are its data): every tree's input
    /// point, p and q, the next draw and the state equal the native DoubleC2 verifier's.
    #[test]
    fn one_bin_program_replays_every_height_vector() {
        let program = program(BinMutation::Honest);
        for heights in GATE {
            let f = fixture(&heights);
            let (got, state) = run(&program, arena(&f, &heights)).expect("honest bin");
            assert_eq!(got, want(&f), "{heights:?}: leaves and next draw");
            assert_eq!(state, f.state, "{heights:?}: state");
        }
        eprintln!("B3 bin program: {} instructions", program.instrs.len());
    }

    /// Arena index of slot `k`'s round `r`, value `j` ([`arena`]'s layout).
    fn round_at(k: usize, r: usize, j: usize) -> usize {
        let mut at = TREES * 2 * CAP + 2 * TREES;
        for s in 0..k {
            at += 10 * s + 8 * TREES;
        }
        at + 5 * r + j
    }

    /// ★ Lever B (the mixed {3, 5} round) through the bin, `[3,3,3]` (slot 1 live at degree 3, slot 2
    /// dead) and `[4,3,3]` (slot 1 at degree 5):
    /// - honest zeros give the native answer; ONE nonzero cell at a time, the rest canonical, has
    ///   no execution: a live degree-3 round's 4th / 5th value, any dead-slot round value, a
    ///   changed live cubic value among the first three, a changed 4th / 5th value of a live
    ///   degree-5 round;
    /// - load-bearing rules: without the 4th / 5th zero rule (`NoDeadZero`) junk there executes with
    ///   the native answer (neither the hash nor the arithmetic reads it); without the dead-round
    ///   rule (`NoDeadRoundZero`) a dead slot's first three values execute with the native answer;
    /// - mutants that leave the native answer (refused or another answer) on the gate vectors:
    ///   `ShortReadsTailNoDeadZero` (with junk), `CubicReadsHigh`, `HashUsesWrongDegree`,
    ///   `NewtonUsesWrongDegree`, `DeadZeroUsesWrongDegree`, `QuinticIgnoresV4`, `QuinticIgnoresV5`.
    ///   The draw-level and arithmetic-level differences are isolated in `route2_leverb_tests`.
    #[test]
    fn a_mixed_round_reads_only_its_degrees_values() {
        let honest = program(BinMutation::Honest);
        let short = fixture(&[3, 3, 3]);
        let zeros = arena(&short, &[3, 3, 3]);
        let (got, state) = run(&honest, zeros.clone()).expect("short rounds, zeros");
        assert_eq!(got, want(&short), "short rounds: leaves and next draw");
        assert_eq!(state, short.state, "short rounds: state");
        let set = |a: &[LfmWord], cells: &[(usize, usize, usize)], seed: u64| {
            let mut a = a.to_vec();
            for (n, &(k, r, j)) in cells.iter().enumerate() {
                a[round_at(k, r, j)] = ext_word(&ext_from(seed + n as u64));
            }
            a
        };
        let live_high: Vec<(usize, usize, usize)> =
            [(1, 0, 3), (1, 0, 4), (1, 1, 3), (1, 1, 4)].into();
        let dead_low: Vec<(usize, usize, usize)> = (0..4)
            .flat_map(|r| (0..3).map(move |j| (2, r, j)))
            .collect();
        let dead_high: Vec<(usize, usize, usize)> = (0..4)
            .flat_map(|r| (3..5).map(move |j| (2, r, j)))
            .collect();
        let live_low: Vec<(usize, usize, usize)> = (0..3).map(|j| (1, 0, j)).collect();
        for &cell in live_high
            .iter()
            .chain(&dead_low)
            .chain(&dead_high)
            .chain(&live_low)
        {
            assert!(
                run(&honest, set(&zeros, &[cell], 90)).is_err(),
                "one nonzero cell {cell:?} executes"
            );
        }
        for (mutation, cells) in [
            (BinMutation::NoDeadZero, &live_high),
            (BinMutation::NoDeadRoundZero, &dead_low),
        ] {
            let m = program(mutation);
            let (got, state) = run(&m, set(&zeros, cells, 90)).expect("rule dropped: executes");
            assert_eq!(got, want(&short), "{mutation:?}: junk unread");
            assert_eq!(state, short.state, "{mutation:?}: state");
        }
        let tail = program(BinMutation::ShortReadsTailNoDeadZero);
        assert_eq!(run(&tail, zeros.clone()).expect("zeros").0, want(&short));
        assert!(
            run(&tail, set(&zeros, &live_high, 90))
                .map(|(g, _)| g != want(&short))
                .unwrap_or(true),
            "the short final block reading the fourth value lets junk steer the round"
        );
        let long = fixture(&[4, 3, 3]);
        let base = arena(&long, &[4, 3, 3]);
        assert_eq!(run(&honest, base.clone()).expect("long").0, want(&long));
        for j in [3, 4] {
            assert!(
                run(&honest, set(&base, &[(1, 1, j)], 99)).is_err(),
                "a changed value {j} of a live degree-5 round"
            );
        }
        for mutation in [
            BinMutation::CubicReadsHigh,
            BinMutation::HashUsesWrongDegree,
            BinMutation::NewtonUsesWrongDegree,
            BinMutation::DeadZeroUsesWrongDegree,
            BinMutation::QuinticIgnoresV4,
            BinMutation::QuinticIgnoresV5,
        ] {
            let m = program(mutation);
            let moved = GATE.iter().filter(|h| {
                let f = fixture(&h[..]);
                run(&m, arena(&f, &h[..]))
                    .map(|(g, _)| g != want(&f))
                    .unwrap_or(true)
            });
            assert!(
                moved.count() > 0,
                "{mutation:?} leaves every gate vector native"
            );
        }
    }

    /// ★ B3 refusals: another height vector stated for a proof (a relation tamper), a changed live
    /// half value and a changed live round value have no execution; the mutants that weight by tree
    /// index (rank) or let dead slots advance the sponge (exit) leave the native answer on the
    /// vectors they touch.
    #[test]
    fn a_bin_refuses_tampers_and_its_rules_are_load_bearing() {
        let honest = program(BinMutation::Honest);
        let f = fixture(&[4, 3, 3]);
        // Relation: the proof of [4,3,3] under the heights [4,3,1] or [4,4,3].
        for lie in [[4, 3, 1], [4, 4, 3], [3, 3, 3]] {
            let a = arena(&f, &lie);
            let outcome = run(&honest, a);
            eprintln!(
                "B3 heights {lie:?} for a [4,3,3] proof: {}",
                match &outcome {
                    Err(_) => "no execution",
                    Ok(_) => "executes, leaves differ",
                }
            );
            assert!(
                outcome.map(|(g, _)| g != want(&f)).unwrap_or(true),
                "heights {lie:?} for a [4,3,3] proof"
            );
        }
        // A bin of zero-height trees only: slot 0 must be live.
        let ones = fixture(&[1, 1, 1]);
        assert!(
            run(&honest, arena(&ones, &[0, 0, 0])).is_err(),
            "a zero-height bin is refused (open item)"
        );
        // Half and round values.
        let base = arena(&f, &[4, 3, 3]);
        let unary = TREES * 2 * CAP + 2 * TREES;
        let mut half = base.clone();
        half[unary + 8 * TREES] = ext_word(&ext_from(77)); // slot 1, first round's value 0
        assert!(run(&honest, half).is_err(), "a changed round value");
        let mut half = base.clone();
        half[unary + 2] = ext_word(&ext_from(78)); // slot 0, tree 0, first half's q_lo
        assert!(run(&honest, half).is_err(), "a changed half value");
        // The compact stream at slot 1 holds H = 4 live pieces (tree 0 both, trees 1 and 2 their
        // first): its segment is 32 + 96·4 = 416 bytes, the final block bytes 384..448. Piece 4
        // starts at byte 416, inside the final block, so it must be zero (the zero tail); piece 5
        // (bytes 512..608) feeds only dead compressions and no read: it is not read.
        let slot1 = unary + 8 * TREES + 10;
        let mut tail = base.clone();
        tail[slot1 + 16] = ext_word(&ext_from(79));
        assert!(
            run(&honest, tail).is_err(),
            "a non-zero piece past H in the final block"
        );
        let mut dead = base.clone();
        dead[slot1 + 20] = ext_word(&ext_from(79));
        let (g, s) = run(&honest, dead).expect("a piece past the final block is not read");
        assert_eq!((g, s), (want(&f), f.state));
        // Two live pieces swapped in the stream (slot 0: tree 0's first and second): the bytes
        // hashed and the values read both follow the stream, so the native relation fails.
        let mut swap = base.clone();
        for j in 0..4 {
            swap.swap(unary + j, unary + 4 + j);
        }
        assert!(
            run(&honest, swap)
                .map(|(g, _)| g != want(&f))
                .unwrap_or(true),
            "two live pieces swapped"
        );
        // Offsets: the second piece's offset must count every earlier piece ([4,3,3] at slot 0:
        // every tree descends two layers, so tree 1's pieces start at 2, not 1).
        let first_only = program(BinMutation::OffsetsFirstOnly);
        assert!(
            run(&first_only, base.clone())
                .map(|(g, _)| g != want(&f))
                .unwrap_or(true),
            "the offsets mutant reads another tree's pieces"
        );
        // Leaf rows: a tree's point is its height's row.
        let shift = program(BinMutation::LeafRowShift);
        assert!(
            run(&shift, base.clone())
                .map(|(g, _)| g != want(&f))
                .unwrap_or(true),
            "the leaf-row mutant"
        );
        // Rank: a bin with an inactive tree before an active one at some slot.
        let rank = program(BinMutation::RankAllTrees);
        let r = fixture(&[2, 5, 6]);
        assert!(
            run(&rank, arena(&r, &[2, 5, 6]))
                .map(|(g, _)| g != want(&r))
                .unwrap_or(true),
            "the rank mutant on [2,5,6]"
        );
        // Exit: a bin that finishes before the last slot.
        let exit = program(BinMutation::NoExitMux);
        let e = fixture(&[3, 3, 3]);
        let (g, _) = run(&exit, arena(&e, &[3, 3, 3])).expect("executes");
        assert_ne!(
            g.last(),
            want(&e).last(),
            "the exit mutant draws another next"
        );
    }

    // ---------------- B4a: two forks, dead trees ----------------

    /// The two groups' fixture: `S_post` (a seed and one draw), then per group `g` its fork
    /// `S_post ‖ g` (eight little-endian bytes), its present trees' outputs, its ladder and one draw.
    /// `None` marks a dead tree slot (absent from the group: its output is not absorbed, it is in no
    /// relation and has no leaf).
    fn s_post() -> Host {
        let mut h = Host::new(b"r2-b4-s-post");
        let _ = h.sample_field_element();
        h
    }

    struct Group {
        slots: Vec<Option<usize>>,
        fx: Fixture,
    }

    fn group(g: u64, slots: &[Option<usize>]) -> Group {
        let heights: Vec<usize> = slots.iter().flatten().copied().collect();
        let trees = trees(&heights);
        let outputs: Vec<(FEE, FEE)> = trees
            .iter()
            .map(|t| (t[0].p.evals()[0], t[0].q.evals()[0]))
            .collect();
        let refs: Vec<&[FractionLayer<GoldilocksExtension>]> =
            trees.iter().map(|t| t.as_slice()).collect();
        let fork = |outputs: &[(FEE, FEE)]| {
            let mut h = s_post();
            h.append_bytes(&g.to_le_bytes());
            for (p, q) in outputs {
                h.append_field_element(p);
                h.append_field_element(q);
            }
            h
        };
        let mut prover = fork(&outputs);
        let (proof, _) = prove(&refs, GkrLadder::DoubleC2, &mut prover).expect("prove");
        let mut host = fork(&outputs);
        let claims =
            verify(&proof, &outputs, &heights, GkrLadder::DoubleC2, &mut host).expect("verify");
        let next = host.sample_field_element();
        Group {
            slots: slots.to_vec(),
            fx: Fixture {
                heights,
                outputs,
                proof,
                claims,
                next,
                state: host.state(),
            },
        }
    }

    /// A group's arena: presence (`TREES`), unary heights, outputs (zero for a dead slot), then the
    /// slots' wires with the proof's compact halves placed at their tree slots.
    fn group_arena(gr: &Group) -> Vec<LfmWord> {
        let z = FEE::zero();
        let mut a: Vec<LfmWord> = gr
            .slots
            .iter()
            .map(|s| base_word(FE::from(u64::from(s.is_some()))))
            .collect();
        for s in &gr.slots {
            let h = s.unwrap_or(0);
            a.extend((1..=2 * CAP).map(|j| base_word(FE::from(u64::from(h >= j)))));
        }
        let mut live = gr.fx.outputs.iter();
        for s in &gr.slots {
            let (p, q) = match s {
                Some(_) => *live.next().expect("an output"),
                None => (z, z),
            };
            a.push(ext_word(&p));
            a.push(ext_word(&q));
        }
        for k in 0..CAP {
            let layer = gr.fx.proof.layers.get(k);
            for r in 0..2 * k {
                let evals = layer
                    .map(|l| l.sumcheck.rounds[r].evaluations.clone())
                    .unwrap_or_default();
                for j in 0..5 {
                    a.push(ext_word(evals.get(j).unwrap_or(&z)));
                }
            }
            push_stream(&mut a, layer, TREES);
        }
        a
    }

    /// Two groups' program: `S_post`, then each group on its fork. `substitute` wires group 1's
    /// ladder to group 0's exit transcript instead of its own fork (the cross-fork mutant).
    fn forks_program(substitute: bool) -> LfmProgram {
        let mut b = LfmBuilder::new()
            .with_wrap_hash(WrapHash::Blake3)
            .with_b3_lean(true);
        let per = TREES
            + TREES * 2 * CAP
            + 2 * TREES
            + (0..CAP).map(|k| 10 * k + 8 * TREES).sum::<usize>();
        let a = b.declare_arena((2 * per) as u32);
        let mut root = WhirTranscript::for_builder(&mut b);
        root.absorb_const_bytes(b"r2-b4-s-post");
        let _ = root.sample_ext(&mut b);
        let one = b.felt_const(FE::one());
        let zero = b.felt_const(FE::zero());
        let mut exit0: Option<WhirTranscript> = None;
        for g in 0..2u64 {
            let mut at = (g as usize * per) as u32;
            let mut felt = |b: &mut LfmBuilder| {
                at += 1;
                b.hint_felt(a, at - 1)
            };
            let presence: Vec<Felt> = (0..TREES)
                .map(|_| {
                    let p = felt(&mut b);
                    let sq = b.mul(p, p);
                    b.assert_eq(sq, p);
                    p
                })
                .collect();
            let unary: Vec<Vec<Felt>> = (0..TREES)
                .map(|i| {
                    let cells: Vec<Felt> = (0..2 * CAP).map(|_| felt(&mut b)).collect();
                    let cells = match mask::height_cells(&mut b, cells) {
                        mask::Height::Cell(c) => c,
                        mask::Height::Const { .. } => unreachable!(),
                    };
                    // A dead tree has no height: (1 − p)·u_1 = 0.
                    let not_p = b.sub(one, presence[i]);
                    let bad = b.mul(not_p, cells[0]);
                    b.assert_eq(bad, zero);
                    cells
                })
                .collect();
            let mut ext = |b: &mut LfmBuilder| Ext(felt(b).addr());
            let outputs: Vec<(Ext, Ext)> = (0..TREES).map(|_| (ext(&mut b), ext(&mut b))).collect();
            let slots: Vec<BinSlotWires> = (0..CAP)
                .map(|k| BinSlotWires {
                    rounds: (0..2 * k)
                        .map(|_| core::array::from_fn(|_| ext(&mut b)))
                        .collect(),
                    stream: (0..2 * TREES)
                        .map(|_| core::array::from_fn(|_| ext(&mut b)))
                        .collect(),
                })
                .collect();
            let mut t = match (&exit0, substitute && g == 1) {
                (Some(e), true) => e.clone(),
                _ => {
                    let mut f = root.clone();
                    f.absorb_const_bytes(&g.to_le_bytes());
                    f
                }
            };
            for i in 0..TREES {
                t.absorb_exts_if(&mut b, presence[i], &[outputs[i].0, outputs[i].1]);
            }
            let leaves = emit_tuple_bin(
                &mut b,
                &mut t,
                &unary,
                &outputs,
                &slots,
                BinMutation::Honest,
            );
            let next = t.sample_ext(&mut b);
            for l in &leaves {
                for x in &l.point {
                    b.public(x.as_cell());
                }
                b.public(l.p.as_cell());
                b.public(l.q.as_cell());
            }
            b.public(next.as_cell());
            let s = t.state_digest(&mut b);
            for &c in s.cells() {
                b.public(c);
            }
            exit0 = Some(t);
        }
        compile(b.finish())
    }

    /// The host's publics for one group: a leaf per tree slot (a dead slot's is the program's
    /// zero-height leaf: its zero output at the empty point), the next draw and the state.
    fn group_want(gr: &Group) -> (Vec<FEE>, [u8; 32]) {
        let mut w = Vec::new();
        let mut claims = gr.fx.claims.iter();
        for s in &gr.slots {
            match s {
                Some(_) => {
                    let c = claims.next().expect("a claim");
                    let mut pt = c.point.clone();
                    pt.resize(2 * CAP, FEE::zero());
                    w.extend(pt);
                    w.push(c.p);
                    w.push(c.q);
                }
                None => w.extend(std::iter::repeat_n(FEE::zero(), 2 * CAP + 2)),
            }
        }
        w.push(gr.fx.next);
        (w, gr.fx.state)
    }

    /// ★ B4a gate: two groups on their forks `S_post ‖ 0` and `S_post ‖ 1` run the same bin code at
    /// the same ordinal with different trees, dead tree slots included (a partial group): each
    /// group's leaves, next draw and state equal its native fork's. The cross-fork mutant (group
    /// 1 continuing group 0's transcript) leaves the native answer.
    #[test]
    fn two_forks_with_dead_trees_replay_their_native_groups() {
        let cases: [[[Option<usize>; 3]; 2]; 3] = [
            [[Some(4), Some(3), Some(3)], [Some(5), None, Some(2)]],
            [[None, Some(6), None], [Some(1), Some(1), None]],
            [[Some(2), None, Some(6)], [Some(6), Some(6), Some(6)]],
        ];
        let honest = forks_program(false);
        let mutant = forks_program(true);
        for case in cases {
            let groups: Vec<Group> = case
                .iter()
                .enumerate()
                .map(|(g, s)| group(g as u64, s))
                .collect();
            let arena: Vec<LfmWord> = groups.iter().flat_map(group_arena).collect();
            let got = run_all(&honest, arena.clone()).expect("honest forks");
            let mut want = Vec::new();
            for gr in &groups {
                let (w, st) = group_want(gr);
                want.push((w, st));
            }
            let n = want[0].0.len();
            assert_eq!(got[0].0[..n], want[0].0[..], "{case:?}: group 0");
            assert_eq!(got[0].1, want[0].1, "{case:?}: group 0 state");
            assert_eq!(got[1].0[..n], want[1].0[..], "{case:?}: group 1");
            assert_eq!(got[1].1, want[1].1, "{case:?}: group 1 state");
            match run_all(&mutant, arena) {
                Err(_) => eprintln!("B4a {case:?}: cross-fork substitution has no execution"),
                Ok(m) => assert_ne!(
                    m[1].0[..n],
                    want[1].0[..],
                    "{case:?}: the mutant moves group 1"
                ),
            }
        }
    }

    /// One group's publics: its leaves and next draw, and its state.
    type GroupSeen = (Vec<FEE>, [u8; 32]);

    /// Two groups' publics.
    fn run_all(program: &LfmProgram, arena: Vec<LfmWord>) -> Result<Vec<GroupSeen>, String> {
        let exec = execute(program, &[arena]).map_err(|e| format!("{e:?}"))?;
        let w: Vec<LfmWord> = exec.public_words.iter().map(|(_, w)| *w).collect();
        let per = w.len() / 2;
        Ok((0..2)
            .map(|g| {
                let part = &w[g * per..(g + 1) * per];
                let n = part.len() - 2;
                let mut state = [0u8; 32];
                for (k, word) in part[n..].iter().enumerate() {
                    for (h, lane) in word.iter().enumerate() {
                        let v = u32::try_from(lane.canonical()).expect("u32");
                        state[16 * k + 4 * h..16 * k + 4 * h + 4].copy_from_slice(&v.to_le_bytes());
                    }
                }
                (
                    part[..n]
                        .iter()
                        .map(|x| word_as_ext(x).expect("ext"))
                        .collect(),
                    state,
                )
            })
            .collect())
    }

    /// B7 probe: one ladder round's transcript rows, bounded ({3, 5} values by a cell) against both
    /// fixed lengths hashed and the draw and state selected by the degree bit.
    #[test]
    fn a_round_bounded_or_both_fixed() {
        use crate::lfm::compiler::{NUM_CHIPS, chip_rows_of};
        let rows = |b: &LfmBuilder, from: usize| {
            let mut r = [0usize; NUM_CHIPS];
            for i in &b.instrs()[from..] {
                let (c, n) = chip_rows_of(i);
                r[c] += n;
            }
            r
        };
        let mut b = LfmBuilder::new()
            .with_wrap_hash(WrapHash::Blake3)
            .with_b3_lean(true);
        let a = b.declare_arena(8);
        let evals: [Ext; 5] = core::array::from_fn(|i| Ext(b.hint_felt(a, i as u32).addr()));
        let five = b.hint_felt(a, 5);
        let mut t = WhirTranscript::for_builder(&mut b);
        t.absorb_const_bytes(b"probe");
        let _ = t.sample_ext(&mut b);
        let state = t.squeezed_state().expect("squeezed");
        let two = b.felt_const(FE::from(2u64));
        let three = b.felt_const(FE::from(3u64));
        let count = b.mul_add(five, two, three);
        let m = b.instrs().len();
        let mut tb = WhirTranscript::from_squeezed_state(state.clone());
        tb.absorb_exts_bounded(&mut b, &evals, count, &[3, 5]);
        let r = tb.sample_ext(&mut b);
        b.public(r.as_cell());
        let bounded = rows(&b, m);
        let m = b.instrs().len();
        let mut t3 = WhirTranscript::from_squeezed_state(state.clone());
        for &e in &evals[..3] {
            t3.absorb_ext(&mut b, e);
        }
        let r3 = t3.sample_ext(&mut b);
        let mut t5 = WhirTranscript::from_squeezed_state(state);
        for &e in &evals {
            t5.absorb_ext(&mut b, e);
        }
        let r5 = t5.sample_ext(&mut b);
        let s = crate::lfm::route2_counts::mux_squeezed_state(
            &mut b,
            Bit(five.addr()),
            &t3.squeezed_state().expect("squeezed"),
            &t5.squeezed_state().expect("squeezed"),
        );
        let r = pick(&mut b, five, r3, r5);
        b.public(r.as_cell());
        let _ = s;
        let both = rows(&b, m);
        eprintln!(
            "B7 ROUND bounded {} {bounded:?} | both fixed + selects {} {both:?}",
            bounded.iter().sum::<usize>() - 1,
            both.iter().sum::<usize>() - 1
        );
    }

    /// B7 price: [`tuple_bin_rows`] at the census's and the pricing envelope's dimensions.
    #[test]
    fn tuple_bin_rows_at_real_dimensions() {
        for (name, trees, cap) in [
            ("P census", 82usize, 12usize),
            ("P envelope", 54, 12),
            ("F census", 22, 14),
            ("F envelope bin 3", 12, 13),
            ("W", 4, 13),
            ("K global", 5, 9),
            ("K local", 1, 13),
            ("C", 3, 12),
        ] {
            super::BIN_SECTIONS.with(|m| m.borrow_mut().clear());
            let (r, h) = super::tuple_bin_rows(trees, cap);
            eprintln!(
                "B7 BIN {name} ({trees} trees, {cap} slots): rows {} {r:?} | reserved wires {h}",
                r.iter().sum::<usize>()
            );
            super::BIN_SECTIONS.with(|m| {
                for (sec, r) in m.borrow().iter() {
                    eprintln!("B7 BIN {name}   {sec}: {} {r:?}", r.iter().sum::<usize>());
                }
            });
        }
    }

    /// D4 (a smaller-caps profile): [`tuple_bin_rows`] over trees 1..=22 at 13 and 14 slots.
    #[test]
    #[ignore = "D4 pricing grid; prints only"]
    fn d4_bin_rows_grid() {
        for cap in [13usize, 14] {
            let row: Vec<usize> = (1..=22usize)
                .map(|t| super::tuple_bin_rows(t, cap).0.iter().sum::<usize>())
                .collect();
            eprintln!("D4 BIN ROWS slots {cap}: {row:?}");
        }
    }

    /// The bin routine's size at the census's real dimensions (instructions by family, no proof):
    /// P (one bin, 82 trees, 12 slots), an F bin (22 trees, 14 slots), a W bin (4 trees, 13 slots),
    /// a K bin (5 trees, 13 slots).
    #[test]
    fn the_bin_routine_at_real_dimensions() {
        use crate::lfm::instr::Instr;
        for (name, trees, cap) in [
            ("P", 82usize, 12usize),
            ("F", 22, 14),
            ("W", 4, 13),
            ("K", 5, 13),
        ] {
            let mut b = LfmBuilder::new()
                .with_wrap_hash(WrapHash::Blake3)
                .with_b3_lean(true);
            let len =
                trees * 2 * cap + 2 * trees + (0..cap).map(|k| 10 * k + 8 * trees).sum::<usize>();
            let a = b.declare_arena(len as u32);
            let mut at = 0u32;
            let mut felt = |b: &mut LfmBuilder| {
                at += 1;
                b.hint_felt(a, at - 1)
            };
            let unary: Vec<Vec<Felt>> = (0..trees)
                .map(|_| (0..2 * cap).map(|_| felt(&mut b)).collect())
                .collect();
            let mut ext = |b: &mut LfmBuilder| Ext(felt(b).addr());
            let outputs: Vec<(Ext, Ext)> = (0..trees).map(|_| (ext(&mut b), ext(&mut b))).collect();
            let slots: Vec<BinSlotWires> = (0..cap)
                .map(|k| BinSlotWires {
                    rounds: (0..2 * k)
                        .map(|_| core::array::from_fn(|_| ext(&mut b)))
                        .collect(),
                    stream: (0..2 * trees)
                        .map(|_| core::array::from_fn(|_| ext(&mut b)))
                        .collect(),
                })
                .collect();
            let mut t = WhirTranscript::for_builder(&mut b);
            t.absorb_const_bytes(b"ladder");
            for &(p, q) in &outputs {
                t.absorb_ext(&mut b, p);
                t.absorb_ext(&mut b, q);
            }
            let leaves = emit_tuple_bin(
                &mut b,
                &mut t,
                &unary,
                &outputs,
                &slots,
                BinMutation::Honest,
            );
            for l in &leaves {
                b.public(l.p.as_cell());
            }
            let program = compile(b.finish());
            let (mut b3l, mut balu, mut ealu, mut sel) = (0usize, 0usize, 0usize, 0usize);
            for i in &program.instrs {
                match i {
                    Instr::B3l(_) => b3l += 1,
                    Instr::BaseAlu { .. } => balu += 1,
                    Instr::ExtAlu { .. } => ealu += 1,
                    Instr::Select { .. } | Instr::Mux { .. } => sel += 1,
                    _ => {}
                }
            }
            eprintln!(
                "B3 price {name} bin ({trees} trees, {cap} slots): {} instrs; b3l {b3l}, base alu {balu}, ext alu {ealu}, selects {sel}",
                program.instrs.len()
            );
        }
    }

    // ---------------- B4b: a routed stream (D2 (i)) ----------------

    const R_UNITS: usize = 5;
    const R_BINS: usize = 3;
    const R_TREES: usize = 3;
    /// Combine caps: draws a bin, coordinates a table, chunks a table.
    const R_DRAWS: usize = 3;
    const R_COORDS: usize = 2;
    const R_CHUNKS: usize = 4;

    /// A routed stream's native run: the seed, then per bin (units in position order) its outputs
    /// absorbed, its ladder, then each multi-chunk table's `ℓ` combine draws in table order; each
    /// table's claim, the next draw and the state.
    struct Routed {
        heights: Vec<Option<usize>>,
        tables: Vec<Vec<usize>>,
        outputs: Vec<(FEE, FEE)>,
        proofs: Vec<LockstepProof<GoldilocksExtension>>,
        claims: Vec<Option<GkrClaim<GoldilocksExtension>>>,
        /// Draws after the last bin, before the next append.
        xis: Vec<FEE>,
        /// Phase C's `λ` (after the claims), when run.
        lambda: Option<FEE>,
        next: FEE,
        state: [u8; 32],
    }

    fn coords(c: usize) -> usize {
        c.next_power_of_two().trailing_zeros() as usize
    }

    fn routed(heights: &[Option<usize>], tables: &[Vec<usize>], route: &[Vec<usize>]) -> Routed {
        routed_xi(heights, tables, route, 0)
    }

    /// [`routed`] then phase C's entry (B5): `nv` draws `ξ` with no append, each table's claim
    /// `(p, q)` in order, then `λ`. Its `xis` are padded with zeros to `HEIGHT_CAP`.
    fn routed_c(
        heights: &[Option<usize>],
        tables: &[Vec<usize>],
        route: &[Vec<usize>],
        nv: usize,
    ) -> Routed {
        routed_tail_with(heights, tables, route, 0, Some(nv))
    }

    /// [`routed`] with `xi` draws after the stream's last bin and before the next append (B5:
    /// phase C's ξ follows phase G directly).
    fn routed_xi(
        heights: &[Option<usize>],
        tables: &[Vec<usize>],
        route: &[Vec<usize>],
        xi: usize,
    ) -> Routed {
        routed_tail_with(heights, tables, route, xi, None)
    }

    fn routed_tail_with(
        heights: &[Option<usize>],
        tables: &[Vec<usize>],
        route: &[Vec<usize>],
        xi: usize,
        phase_c: Option<usize>,
    ) -> Routed {
        let flat: Vec<usize> = heights.iter().map(|h| h.unwrap_or(0)).collect();
        let all = trees(&flat);
        let outputs: Vec<(FEE, FEE)> = all
            .iter()
            .zip(heights)
            .map(|(t, h)| match h {
                Some(_) => (t[0].p.evals()[0], t[0].q.evals()[0]),
                None => (FEE::zero(), FEE::zero()),
            })
            .collect();
        let seed = || {
            let mut h = Host::new(b"r2-b4b-stream");
            let _ = h.sample_field_element();
            h
        };
        let (mut prover, mut host) = (seed(), seed());
        let mut proofs = Vec::new();
        let mut chunk_claims = vec![None; heights.len()];
        let mut claims = vec![None; tables.len()];
        for bin in route {
            let outs: Vec<(FEE, FEE)> = bin.iter().map(|&u| outputs[u]).collect();
            let hs: Vec<usize> = bin.iter().map(|&u| flat[u]).collect();
            for t in [&mut prover, &mut host] {
                for (p, q) in &outs {
                    t.append_field_element(p);
                    t.append_field_element(q);
                }
            }
            let refs: Vec<&[FractionLayer<GoldilocksExtension>]> =
                bin.iter().map(|&u| all[u].as_slice()).collect();
            let (proof, _) = prove(&refs, GkrLadder::DoubleC2, &mut prover).expect("prove");
            let got = verify(&proof, &outs, &hs, GkrLadder::DoubleC2, &mut host).expect("verify");
            for (&u, c) in bin.iter().zip(got) {
                chunk_claims[u] = Some(c);
            }
            proofs.push(proof);
            // The bin's tables in order (a table's chunks adjacent), each combined after the bin.
            for (m, units) in tables.iter().enumerate() {
                if !bin.contains(&units[0]) {
                    continue;
                }
                let cs: Vec<GkrClaim<GoldilocksExtension>> = units
                    .iter()
                    .map(|&u| chunk_claims[u].clone().expect("a chunk claim"))
                    .collect();
                let combine: Vec<FEE> = (0..coords(units.len()))
                    .map(|_| {
                        let _ = prover.sample_field_element();
                        host.sample_field_element()
                    })
                    .collect();
                claims[m] = Some(
                    stark::multilinear_table::batched::combine_chunk_claims(&cs, &combine)
                        .expect("combine"),
                );
            }
        }
        let mut xis: Vec<FEE> = (0..xi).map(|_| host.sample_field_element()).collect();
        let mut lambda = None;
        if let Some(nv) = phase_c {
            xis = (0..nv).map(|_| host.sample_field_element()).collect();
            for c in claims.iter().take(tables.len()) {
                let c = c.as_ref().expect("a table's claim");
                host.append_field_element(&c.p);
                host.append_field_element(&c.q);
            }
            lambda = Some(host.sample_field_element());
            xis.resize(crate::lfm::route2_descriptor::HEIGHT_CAP, FEE::zero());
        }
        host.append_bytes(b"end");
        let next = host.sample_field_element();
        Routed {
            heights: heights.to_vec(),
            tables: tables.to_vec(),
            outputs,
            proofs,
            claims,
            xis,
            lambda,
            next,
            state: host.state(),
        }
    }

    /// The arena in the program's hint order (see [`routed_program`]): per bin its live bit, per
    /// position (live, id, 2K unary cells), its draw count in unary; per table (present, chunks in
    /// unary, leaf starts, draw indices); the outputs; per bin its slots' rounds and streams. `route`
    /// is the map the descriptor states (a forgery may differ from the proof's).
    fn routed_arena(r: &Routed, route: &[Vec<usize>]) -> Vec<LfmWord> {
        let felt = |v: usize| base_word(FE::from(v as u64));
        let width = 2 * CAP + 2;
        let leaf_sentinel = R_BINS * R_TREES * width;
        let draw_sentinel = R_BINS * R_DRAWS;
        let pos_of = |u: usize| {
            route
                .iter()
                .enumerate()
                .find_map(|(beta, x)| x.iter().position(|&y| y == u).map(|pi| (beta, pi)))
        };
        let mut a = Vec::new();
        for beta in 0..R_BINS {
            a.push(felt(usize::from(beta < route.len())));
            for pi in 0..R_TREES {
                match route.get(beta).and_then(|x| x.get(pi)) {
                    Some(&u) => {
                        let h = r.heights.get(u).copied().flatten().unwrap_or(0);
                        a.extend([felt(1), felt(u)]);
                        a.extend((1..=2 * CAP).map(|j| felt(usize::from(h >= j))));
                    }
                    None => a.extend(std::iter::repeat_n(felt(0), 2 + 2 * CAP)),
                }
            }
            let draws: usize = r
                .tables
                .iter()
                .filter(|t| route.get(beta).is_some_and(|x| x.contains(&t[0])))
                .map(|t| coords(t.len()))
                .sum();
            a.extend((0..R_DRAWS).map(|d| felt(usize::from(draws > d))));
        }
        for m in 0..R_UNITS {
            let Some(units) = r.tables.get(m) else {
                a.extend(std::iter::repeat_n(felt(0), 1 + R_CHUNKS));
                a.extend(std::iter::repeat_n(felt(leaf_sentinel), R_CHUNKS));
                a.extend(std::iter::repeat_n(felt(draw_sentinel), R_COORDS));
                continue;
            };
            a.push(felt(1));
            a.extend((0..R_CHUNKS).map(|j| felt(usize::from(j < units.len()))));
            a.extend((0..R_CHUNKS).map(|j| {
                felt(
                    units
                        .get(j)
                        .and_then(|&u| pos_of(u))
                        .map_or(leaf_sentinel, |(beta, pi)| (beta * R_TREES + pi) * width),
                )
            }));
            // The table's draws: after its bin's earlier multi-chunk tables'.
            let (beta, _) = pos_of(units[0]).unwrap_or((0, 0));
            let before: usize = r.tables[..m]
                .iter()
                .filter(|t| pos_of(t[0]).map(|p| p.0) == Some(beta))
                .map(|t| coords(t.len()))
                .sum();
            let l = coords(units.len());
            a.extend((0..R_COORDS).map(|i| {
                felt(if i < R_COORDS - l {
                    draw_sentinel
                } else {
                    beta * R_DRAWS + before + i - (R_COORDS - l)
                })
            }));
        }
        a.extend(routed_tail(r, None));
        a
    }

    /// The routed arena's tail: the outputs (`R_UNITS` pairs), then per bin its slots' rounds and
    /// streams. A dead bin's wires are zeros; with `junk = Some((seed, streams))` its round
    /// values are junk (they must not matter), and its half streams too when `streams` (they are
    /// held to zero: a dead bin's stream is canonical, the bounded segment's zero tail).
    fn routed_tail(r: &Routed, junk: Option<(u64, bool)>) -> Vec<LfmWord> {
        routed_tail_at(r, junk, &[R_TREES; R_BINS])
    }

    /// [`routed_tail`] with bin β's half streams `2·widths[β]` pieces (the entry's staircase).
    fn routed_tail_at(r: &Routed, junk: Option<(u64, bool)>, widths: &[usize]) -> Vec<LfmWord> {
        let z = FEE::zero();
        let mut a = Vec::new();
        for (p, q) in &r.outputs {
            a.push(ext_word(p));
            a.push(ext_word(q));
        }
        a.extend(std::iter::repeat_n(
            ext_word(&z),
            2 * (R_UNITS - r.outputs.len()),
        ));
        for beta in 0..R_BINS {
            let proof = r.proofs.get(beta);
            for k in 0..CAP {
                let layer = proof.and_then(|p| p.layers.get(k));
                let dead = proof.is_none();
                for rr in 0..2 * k {
                    let evals = layer
                        .map(|l| l.sumcheck.rounds[rr].evaluations.clone())
                        .unwrap_or_default();
                    for j in 0..5 {
                        a.push(match junk {
                            Some((seed, _)) if dead => ext_word(&ext_from(seed + a.len() as u64)),
                            _ => ext_word(evals.get(j).unwrap_or(&z)),
                        });
                    }
                }
                let at = a.len();
                push_stream(&mut a, layer, widths[beta]);
                if let (true, Some((seed, true))) = (dead, junk) {
                    for (i, w) in a[at..].iter_mut().enumerate() {
                        *w = ext_word(&ext_from(seed + 7 * (at + i) as u64));
                    }
                }
            }
        }
        a
    }

    fn routed_program(mutation: crate::lfm::route2_routing::RouteMutation) -> LfmProgram {
        routed_program_xi(mutation, 0)
    }

    /// [`routed_program`] with `xi` draws on the [`DualState`] before the next append; they are
    /// published after the claims.
    fn routed_program_xi(
        mutation: crate::lfm::route2_routing::RouteMutation,
        xi: usize,
    ) -> LfmProgram {
        use crate::lfm::route2_routing::{
            RoutedBin, RoutedMember, RoutedPosition, emit_routed_stream,
        };
        let mut b = LfmBuilder::new()
            .with_wrap_hash(WrapHash::Blake3)
            .with_b3_lean(true);
        let len = R_BINS * (1 + R_TREES * (2 + 2 * CAP) + R_DRAWS)
            + R_UNITS * (1 + 2 * R_CHUNKS + R_COORDS)
            + 2 * R_UNITS
            + R_BINS * (0..CAP).map(|k| 10 * k + 8 * R_TREES).sum::<usize>();
        let a = b.declare_arena(len as u32);
        let mut at = 0u32;
        let mut felt = |b: &mut LfmBuilder| {
            at += 1;
            b.hint_felt(a, at - 1)
        };
        let bool_cell = |b: &mut LfmBuilder, x: Felt| {
            let sq = b.mul(x, x);
            b.assert_eq(sq, x);
            x
        };
        let mut heads = Vec::new();
        for _ in 0..R_BINS {
            let live = felt(&mut b);
            let live = bool_cell(&mut b, live);
            let positions: Vec<RoutedPosition> = (0..R_TREES)
                .map(|_| {
                    let l = felt(&mut b);
                    let l = bool_cell(&mut b, l);
                    let id = felt(&mut b);
                    let cells: Vec<Felt> = (0..2 * CAP).map(|_| felt(&mut b)).collect();
                    let unary = match mask::height_cells(&mut b, cells) {
                        mask::Height::Cell(c) => c,
                        mask::Height::Const { .. } => unreachable!(),
                    };
                    RoutedPosition { live: l, id, unary }
                })
                .collect();
            let draws: Vec<Felt> = (0..R_DRAWS)
                .map(|_| {
                    let d = felt(&mut b);
                    bool_cell(&mut b, d)
                })
                .collect();
            heads.push((live, positions, draws));
        }
        let members: Vec<RoutedMember> = (0..R_UNITS)
            .map(|_| {
                let p = felt(&mut b);
                let present = bool_cell(&mut b, p);
                let chunks = (0..R_CHUNKS)
                    .map(|_| {
                        let c = felt(&mut b);
                        bool_cell(&mut b, c)
                    })
                    .collect();
                let leaf_at = (0..R_CHUNKS).map(|_| felt(&mut b)).collect();
                let draw_at = (0..R_COORDS).map(|_| felt(&mut b)).collect();
                RoutedMember {
                    present,
                    slot: present,
                    chunks,
                    leaf_at,
                    draw_at,
                }
            })
            .collect();
        let mut ext = |b: &mut LfmBuilder| Ext(felt(b).addr());
        let outputs: Vec<(Ext, Ext)> = (0..R_UNITS).map(|_| (ext(&mut b), ext(&mut b))).collect();
        let bins: Vec<RoutedBin> = heads
            .into_iter()
            .map(|(live, positions, draws)| RoutedBin {
                live,
                positions,
                slots: (0..CAP)
                    .map(|k| BinSlotWires {
                        rounds: (0..2 * k)
                            .map(|_| core::array::from_fn(|_| ext(&mut b)))
                            .collect(),
                        stream: (0..2 * R_TREES)
                            .map(|_| core::array::from_fn(|_| ext(&mut b)))
                            .collect(),
                    })
                    .collect(),
                draws,
            })
            .collect();
        let mut t = WhirTranscript::for_builder(&mut b);
        t.absorb_const_bytes(b"r2-b4b-stream");
        let _ = t.sample_ext(&mut b);
        let (claims, mut dual) =
            emit_routed_stream(&mut b, &mut t, &outputs, &bins, &members, mutation);
        let xis: Vec<Ext> = (0..xi)
            .map(|_| dual.sample_ext_mutated(&mut b, mutation))
            .collect();
        // The stream's end: an append (the cursor forgotten), then a draw.
        let mut t = dual.collapse(&mut b);
        t.absorb_const_bytes(b"end");
        let next = t.sample_ext(&mut b);
        for c in &claims {
            for x in c.combine.iter().chain(&c.point) {
                b.public(x.as_cell());
            }
            b.public(c.p.as_cell());
            b.public(c.q.as_cell());
        }
        for x in &xis {
            b.public(x.as_cell());
        }
        b.public(next.as_cell());
        let s = t.state_digest(&mut b);
        for &c in s.cells() {
            b.public(c);
        }
        compile(b.finish())
    }

    /// What the native run says the program publishes: each table's claim as (`s'` front-padded
    /// to `L_cap`, its chunks' point zero-padded to `2K`, `p`, `q`); an absent table zeros, `q = 1`;
    /// then the next draw.
    fn routed_want(r: &Routed) -> Vec<FEE> {
        let mut w = Vec::new();
        for m in 0..R_UNITS {
            match r.claims.get(m).cloned().flatten() {
                Some(c) => {
                    let l = coords(r.tables[m].len());
                    w.extend(std::iter::repeat_n(FEE::zero(), R_COORDS - l));
                    w.extend(c.point[..l].iter().cloned());
                    let mut pt = c.point[l..].to_vec();
                    pt.resize(2 * CAP, FEE::zero());
                    w.extend(pt);
                    w.push(c.p);
                    w.push(c.q);
                }
                None => {
                    w.extend(std::iter::repeat_n(FEE::zero(), R_COORDS + 2 * CAP + 1));
                    w.push(FEE::one());
                }
            }
        }
        w.extend(r.xis.iter().cloned());
        w.extend(r.lambda);
        if let Some(lambda) = &r.lambda {
            // Native `claimed`: Σ_t λ^{3t} (λ·p_t + λ²·q_t) over the present tables in order.
            let l2 = lambda * lambda;
            let l3 = &l2 * lambda;
            let mut weight = FEE::one();
            let mut claimed = FEE::zero();
            for c in r.claims.iter().flatten() {
                claimed += &weight * (lambda * &c.p + &l2 * &c.q);
                weight = &weight * &l3;
            }
            w.push(claimed);
        }
        w.push(r.next);
        w
    }

    /// The gate's streams: (heights by unit, tables by member, the planner's route).
    fn routed_cases() -> Vec<(Vec<Option<usize>>, Vec<Vec<usize>>, Vec<Vec<usize>>)> {
        vec![
            // A two-chunk table in bin 0 (one draw), bin 2 dead.
            (
                vec![Some(4), Some(3), Some(3), Some(6), Some(2)],
                vec![vec![0], vec![1, 2], vec![3], vec![4]],
                vec![vec![0, 1, 2], vec![3, 4]],
            ),
            // A later table in an earlier bin: table 1 opens bin 1, table 2 (two chunks) joins bin 0.
            (
                vec![Some(5), Some(6), Some(2), Some(2), Some(4)],
                vec![vec![0], vec![1], vec![2, 3], vec![4]],
                vec![vec![0, 2, 3], vec![1, 4]],
            ),
            // A three-chunk table (ℓ = 2, one padding chunk), an absent table, three live bins.
            (
                vec![Some(3), Some(3), Some(3), Some(6), Some(1)],
                vec![vec![0, 1, 2], vec![3], vec![4]],
                vec![vec![0, 1, 2], vec![3], vec![4]],
            ),
            // The last live bin draws once (odd parity at the stream's end), bin 2 dead.
            (
                vec![Some(3), Some(5), Some(2), Some(2), Some(4)],
                vec![vec![0], vec![1], vec![2, 3], vec![4]],
                vec![vec![0, 1], vec![2, 3, 4]],
            ),
            // Bin 0 draws once, bin 1 twice (a three-chunk table): even, non-zero.
            (
                vec![Some(4), Some(4), Some(3), Some(3), Some(3)],
                vec![vec![0, 1], vec![2, 3, 4]],
                vec![vec![0, 1], vec![2, 3, 4]],
            ),
        ]
    }

    /// ★ B4b gate: ONE program over three routes of a 5-unit stream (bins of 3, 3 bin slots): a
    /// later table in an earlier bin, a dead bin, multi-chunk tables with their combine draws at
    /// the native sites (a padding chunk included), an absent table. Every table's claim, the next
    /// draw and the state equal the native run's. Refusals: a forged map (two units swapped, a unit
    /// repeated, an id past the table) has no execution or another answer. Load-bearing mutants: a
    /// dead bin that advances the transcript, a dead position that reads unit 0 instead of the
    /// sentinel, the state after every draw slot instead of the bin's count, `q` without the
    /// padding chunks' term.
    #[test]
    fn a_routed_stream_replays_its_native_bins_under_any_route() {
        use crate::lfm::route2_routing::RouteMutation;
        let program = routed_program(RouteMutation::Honest);
        let cases = routed_cases();
        for (heights, tables, route) in &cases {
            let r = routed(heights, tables, route);
            let (got, state) =
                run(&program, routed_arena(&r, route)).expect("an honest routed stream");
            assert_eq!(got, routed_want(&r), "{route:?}: claims and next draw");
            assert_eq!(state, r.state, "{route:?}: state");
        }
        eprintln!(
            "B4b routed stream program: {} instructions",
            program.instrs.len()
        );
        let (heights, tables, route) = &cases[0];
        let r = routed(heights, tables, route);
        for forged in [
            vec![vec![0, 2, 1], vec![3, 4]],
            vec![vec![0, 0, 2], vec![3, 4]],
            vec![vec![0, 1, 2], vec![3, 9]],
        ] {
            assert!(
                run(&program, routed_arena(&r, &forged))
                    .map(|(g, _)| g != routed_want(&r))
                    .unwrap_or(true),
                "the forged map {forged:?}"
            );
        }
        let mutant = |m: RouteMutation, case: usize| {
            let (heights, tables, route) = &cases[case];
            let r = routed(heights, tables, route);
            run(&routed_program(m), routed_arena(&r, route))
                .map(|(g, s)| (g, s) != (routed_want(&r), r.state))
                .unwrap_or(true)
        };
        assert!(
            mutant(RouteMutation::DeadBinAdvances, 0),
            "dead bin advances"
        );
        assert!(
            mutant(RouteMutation::NoSentinel, 2),
            "dead position reads unit 0"
        );
        assert!(mutant(RouteMutation::AllDraws, 0), "every draw slot kept");
        assert!(mutant(RouteMutation::NoPaddingTerm, 2), "no padding term");
    }

    /// ★ B5 (first piece): phase C's first draws follow phase G with no append. Over the five
    /// routes (the last live bin drawing 0, 1 or 2 times), `ξ` draws (1, 2 and 3) on the routed stream's
    /// [`DualState`], then an append and a draw, equal the native run's (claims, every ξ, the next
    /// draw, the state). Load-bearing mutant: the draws taken at the even cursor whatever the
    /// parity.
    #[test]
    fn xi_draws_follow_a_routed_stream_with_no_append() {
        use crate::lfm::route2_routing::RouteMutation;
        let cases = routed_cases();
        for xi in 1..=3 {
            let program = routed_program_xi(RouteMutation::Honest, xi);
            for (heights, tables, route) in &cases {
                let r = routed_xi(heights, tables, route, xi);
                let (got, state) = run(&program, routed_arena(&r, route))
                    .unwrap_or_else(|e| panic!("{route:?} ξ×{xi}: {e}"));
                assert_eq!(got, routed_want(&r), "{route:?} ξ×{xi}: claims, ξ, next");
                assert_eq!(state, r.state, "{route:?} ξ×{xi}: state");
            }
        }
        // Case 3's last live bin draws once (odd): the even cursor's ξ is another value.
        let (heights, tables, route) = &cases[3];
        let r = routed_xi(heights, tables, route, 2);
        let blind = routed_program_xi(RouteMutation::XiEvenOnly, 2);
        assert!(
            run(&blind, routed_arena(&r, route))
                .map(|(g, s)| (g, s) != (routed_want(&r), r.state))
                .unwrap_or(true),
            "ξ at the even cursor whatever the parity"
        );
    }

    /// The phase-C test's schedule: `FFP` with group 0's slots 0 and 3 present at heights 6 and 9,
    /// group 1's first slot at 4 (`num_vars_max` 9 and 4).
    fn phase_c_schedule() -> crate::block_whir::slot_plan::SlotSchedule {
        use crate::lfm::route2_routing::group_slots;
        let mut s = absent_schedule(WIRED_CLASSES);
        let g1 = group_slots(WIRED_CLASSES, 1).expect("group 1").start;
        for (slot, h) in [(0usize, 6u8), (3, 9), (g1, 4)] {
            s.records[12 * slot + 1] = 1;
            s.records[12 * slot + 2] = h;
        }
        s
    }

    /// ★ B5 (second piece): phase C's entry after phase G, wired to the descriptor. Per stream:
    /// `ξ` drawn `num_vars_max` times with no append (the count is its group's tallest B1 slot,
    /// derived in the program from the digest-bound slot cells: 9 and 4 here), each table's claim
    /// absorbed in member order (a bounded segment over the present prefix), then `λ`; equal to the
    /// native run (claims, every `ξ`, `λ`, the next draw, the state) over three route pairs.
    /// Refused: a slot height changed (another digest). Load-bearing mutant: the state after every
    /// `ξ` slot instead of the count's.
    #[test]
    fn phase_c_entry_follows_a_routed_stream() {
        use crate::lfm::route2_routing::RouteMutation;
        let cases = routed_cases();
        let schedule = phase_c_schedule();
        let host = |i: usize, g: usize| stream_route(g, &cases[i].0, &cases[i].1, &cases[i].2);
        let native = |i: usize, nv: usize| routed_c(&cases[i].0, &cases[i].1, &cases[i].2, nv);
        let (_, _, desc_len) = wired_arena_with(
            &schedule,
            &WIRED_ID,
            &[(&native(0, 9), host(0, 0)), (&native(1, 4), host(1, 1))],
            None,
        )
        .expect("arena");
        let program = wired_program_with(
            desc_len,
            Some((RouteMutation::Honest, ClaimedMutation::Honest)),
        );
        eprintln!(
            "B5 phase C entry: wired program {} instructions",
            program.instrs.len()
        );
        for (i, j) in [(0usize, 1usize), (3, 4), (2, 3)] {
            let (ri, rj) = (native(i, 9), native(j, 4));
            let (arena, digest, _) = wired_arena_with(
                &schedule,
                &WIRED_ID,
                &[(&ri, host(i, 0)), (&rj, host(j, 1))],
                None,
            )
            .expect("arena");
            let (published, seen) = run_wired(&program, arena.clone(), 2)
                .unwrap_or_else(|e| panic!("({i},{j}): phase C: {e}"));
            assert_eq!(published, digest, "({i},{j}): v2 digest");
            for (k, r) in [&ri, &rj].into_iter().enumerate() {
                assert_eq!(
                    seen[k].0,
                    routed_want(r),
                    "({i},{j}) stream {k}: claims, ξ, λ, next"
                );
                assert_eq!(seen[k].1, r.state, "({i},{j}) stream {k}: state");
            }
            if (i, j) == (0, 1) {
                // Review R-ROUTE2-WALK L4: the first table-less unit of stream 0 marked present
                // with no chunk: refused; executes with the chunk-presence assert dropped.
                {
                    use crate::lfm::route2_routing::{chunk_presence, route_member_word};
                    let caps = small_caps('F').expect("F caps");
                    let u = cases[i].1.len();
                    assert!(u < caps.units, "a table-less unit");
                    let nslots = crate::lfm::route2_descriptor::slots_of(WIRED_CLASSES)
                        .expect("slots")
                        .len();
                    let w = 4
                        + nslots * crate::lfm::route2_descriptor::SLOT_ARENA_WORDS
                        + route_member_word(caps, u);
                    let mut bad = arena.clone();
                    assert_eq!(bad[w], base_word(FE::zero()), "an absent unit's presence");
                    bad[w] = base_word(FE::one());
                    assert!(
                        run_wired(&program, bad.clone(), 2).is_err(),
                        "a present unit without a chunk"
                    );
                    chunk_presence::set(true);
                    let untied = wired_program_with(
                        desc_len,
                        Some((RouteMutation::Honest, ClaimedMutation::Honest)),
                    );
                    chunk_presence::set(false);
                    assert!(
                        run_wired(&untied, bad, 2).is_ok(),
                        "its twin without the assert executes"
                    );
                }
                // A slot's height word and unary cells changed (9 → 8): executes, another digest.
                let at = 4 + 3 * crate::lfm::route2_descriptor::SLOT_ARENA_WORDS;
                let mut forged = arena.clone();
                forged[at + 2] = base_word(FE::from(8u64));
                forged[at + crate::lfm::route2_descriptor::RECORD_WORDS + 8] =
                    base_word(FE::zero());
                assert!(
                    run_wired(&program, forged, 2).map_or(true, |(d, _)| d != digest),
                    "a slot height changed"
                );
                let blind = wired_program_with(
                    desc_len,
                    Some((RouteMutation::XiAllDraws, ClaimedMutation::Honest)),
                );
                assert!(
                    run_wired(&blind, arena.clone(), 2)
                        .map_or(true, |(_, s)| s[0].0 != routed_want(&ri)),
                    "every ξ slot's state kept"
                );
                // B5 claimed sum: an absent member counted, or a local group's stride, moves it.
                for cm in [ClaimedMutation::AbsentCounted, ClaimedMutation::LocalStride] {
                    let p = wired_program_with(desc_len, Some((RouteMutation::Honest, cm)));
                    let (_, s) = run_wired(&p, arena.clone(), 2).expect("claimed mutant executes");
                    assert_ne!(
                        s[0].0,
                        routed_want(&ri),
                        "{cm:?} leaves the native claimed sum"
                    );
                }
            }
        }
    }

    /// The wired test's caps: F routed at the fixture's small caps (5 units, 3 bins of 3, `CAP`
    /// slots); nothing else routed.
    fn small_caps(class: char) -> Option<crate::lfm::route2_routing::RouteCaps> {
        (class == 'F').then_some(crate::lfm::route2_routing::RouteCaps {
            units: R_UNITS,
            bins: R_BINS,
            trees: R_TREES,
            draws: R_DRAWS,
            coords: R_COORDS,
            chunks: R_CHUNKS,
            slots: CAP,
            stair: None,
        })
    }

    /// The wired test's tuple: two global F streams and the page group.
    const WIRED_CLASSES: &str = "FFP";

    /// A synthetic admitted schedule for `classes`: every slot absent (kind and class as the tuple
    /// fixes them).
    fn absent_schedule(classes: &str) -> crate::block_whir::slot_plan::SlotSchedule {
        let slots = crate::lfm::route2_descriptor::slots_of(classes).expect("slots");
        let mut records = Vec::new();
        for (class, kind) in slots {
            records.extend([kind, 0, 0, class as u8]);
            records.extend([0u8; 8]);
        }
        crate::block_whir::slot_plan::SlotSchedule {
            classes: classes.to_string(),
            records,
            digest: [0; 32],
            member_slots: Vec::new(),
        }
    }

    /// The fixture's case as a host route (group `g`): unit ids in member then chunk order, a
    /// member's B1 slot its index.
    fn stream_route(
        g: usize,
        heights: &[Option<usize>],
        tables: &[Vec<usize>],
        route: &[Vec<usize>],
    ) -> crate::lfm::route2_routing::StreamRoute {
        use crate::lfm::route2_routing::{StreamRoute, Unit};
        let mut units = vec![None; heights.len()];
        for (m, t) in tables.iter().enumerate() {
            for (c, &u) in t.iter().enumerate() {
                units[u] = Some(Unit {
                    member: m,
                    slot: m,
                    chunk: c,
                    chunks: t.len(),
                    tree_vars: heights[u].unwrap_or(0),
                    row_vars: 0,
                });
            }
        }
        StreamRoute {
            group: g,
            class: 'F',
            units: units
                .into_iter()
                .map(|u| u.expect("a unit in a table"))
                .collect(),
            bins: route.to_vec(),
            closed: vec![false; route.len()],
        }
    }

    const WIRED_ID: [u8; 32] = [0x5A; 32];

    /// The wired arena: descriptor v2 (statement id, B1 cells, both streams' routing cells), then
    /// each stream's outputs and bin wires (`junk` fills the dead bins' wires).
    fn wired_arena(
        id: &[u8; 32],
        streams: &[(&Routed, crate::lfm::route2_routing::StreamRoute)],
        junk: Option<(u64, bool)>,
    ) -> Result<(Vec<LfmWord>, [u8; 32], usize), String> {
        wired_arena_with(&absent_schedule(WIRED_CLASSES), id, streams, junk)
    }

    fn wired_arena_with(
        schedule: &crate::block_whir::slot_plan::SlotSchedule,
        id: &[u8; 32],
        streams: &[(&Routed, crate::lfm::route2_routing::StreamRoute)],
        junk: Option<(u64, bool)>,
    ) -> Result<(Vec<LfmWord>, [u8; 32], usize), String> {
        wired_arena_caps(schedule, id, streams, junk, small_caps)
    }

    /// [`wired_arena_with`] at the entry caps `caps_of` (F only).
    fn wired_arena_caps(
        schedule: &crate::block_whir::slot_plan::SlotSchedule,
        id: &[u8; 32],
        streams: &[(&Routed, crate::lfm::route2_routing::StreamRoute)],
        junk: Option<(u64, bool)>,
        caps_of: fn(char) -> Option<crate::lfm::route2_routing::RouteCaps>,
    ) -> Result<(Vec<LfmWord>, [u8; 32], usize), String> {
        let routes: Vec<_> = streams.iter().map(|(_, r)| r.clone()).collect();
        let (_, digest, desc) =
            crate::lfm::route2_routing::descriptor_v2_with(id, 0, schedule, &routes, caps_of)?;
        let caps = caps_of('F').expect("F caps");
        let widths: Vec<usize> = (0..caps.bins).map(|beta| caps.trees_at(beta)).collect();
        let mut a: Vec<LfmWord> = desc.iter().map(|&w| base_word(FE::from(w))).collect();
        for (r, _) in streams {
            a.extend(routed_tail_at(r, junk, &widths));
        }
        Ok((a, digest, desc.len()))
    }

    /// ONE program: descriptor v2 at the small caps, and each routed stream's phase G run on the
    /// very cells the descriptor read ([`emit_routed_stream`] fed by [`emit_descriptor_v2_with`]).
    /// Each stream starts from its own seeded transcript; publishes the v2 digest, then per stream
    /// its tables' claims, the next draw and the state.
    fn wired_program(desc_len: usize) -> LfmProgram {
        wired_program_with(desc_len, None)
    }

    /// [`wired_program`]; with `phase_c = Some(mutation)` each stream then runs phase C's entry
    /// (`ξ` counted by its group's tallest B1 slot, the claims, `λ`) and publishes the `HEIGHT_CAP`
    /// draws masked to `ξ` and `λ` after its claims.
    fn wired_program_with(
        desc_len: usize,
        phase_c: Option<(crate::lfm::route2_routing::RouteMutation, ClaimedMutation)>,
    ) -> LfmProgram {
        wired_program_caps(desc_len, phase_c, small_caps)
    }

    /// [`wired_program_with`] at the entry caps `caps_of` (bin β has `trees_at(β)` positions).
    fn wired_program_caps(
        desc_len: usize,
        phase_c: Option<(crate::lfm::route2_routing::RouteMutation, ClaimedMutation)>,
        caps_of: fn(char) -> Option<crate::lfm::route2_routing::RouteCaps>,
    ) -> LfmProgram {
        use crate::lfm::route2_routing::{
            RouteMutation, RoutedBin, emit_descriptor_v2_with, emit_phase_c_entry,
            group_height_unary, group_slots,
        };
        let mut b = LfmBuilder::new()
            .with_wrap_hash(WrapHash::Blake3)
            .with_b3_lean(true);
        let caps = caps_of('F').expect("F caps");
        let tail = 2 * R_UNITS
            + (0..caps.bins)
                .map(|beta| {
                    (0..CAP)
                        .map(|k| 10 * k + 8 * caps.trees_at(beta))
                        .sum::<usize>()
                })
                .sum::<usize>();
        let a = b.declare_arena((desc_len + 2 * tail) as u32);
        let v2 =
            emit_descriptor_v2_with(&mut b, a, 0, WIRED_CLASSES, 0, caps_of).expect("v2 cells");
        assert_eq!(v2.end as usize, desc_len, "the descriptor's arena length");
        let mut at = v2.end;
        for ((heads, members), &(g, _)) in v2.routes.into_iter().zip(&v2.groups) {
            let mut ext = |b: &mut LfmBuilder| {
                at += 1;
                Ext(b.hint_felt(a, at - 1).addr())
            };
            let outputs: Vec<(Ext, Ext)> =
                (0..R_UNITS).map(|_| (ext(&mut b), ext(&mut b))).collect();
            let bins: Vec<RoutedBin> = heads
                .into_iter()
                .map(|(live, positions, draws)| {
                    let trees = positions.len();
                    RoutedBin {
                        live,
                        positions,
                        slots: (0..CAP)
                            .map(|k| BinSlotWires {
                                rounds: (0..2 * k)
                                    .map(|_| core::array::from_fn(|_| ext(&mut b)))
                                    .collect(),
                                stream: (0..2 * trees)
                                    .map(|_| core::array::from_fn(|_| ext(&mut b)))
                                    .collect(),
                            })
                            .collect(),
                        draws,
                    }
                })
                .collect();
            let mut t = WhirTranscript::for_builder(&mut b);
            t.absorb_const_bytes(b"r2-b4b-stream");
            let _ = t.sample_ext(&mut b);
            let (claims, dual) = crate::lfm::route2_routing::emit_routed_stream(
                &mut b,
                &mut t,
                &outputs,
                &bins,
                &members,
                RouteMutation::Honest,
            );
            let mut tail = Vec::new();
            let mut t = match phase_c {
                None => dual.collapse(&mut b),
                Some(m) => {
                    let range = group_slots(WIRED_CLASSES, g).expect("the group's slots");
                    let nv = group_height_unary(&mut b, &v2.slots[range]);
                    let (xis, lambda, t) =
                        emit_phase_c_entry(&mut b, &dual, &nv, &members, &claims, m.0);
                    for (x, &live) in xis.iter().zip(&nv) {
                        tail.push(b.emul_base(*x, live));
                    }
                    tail.push(lambda);
                    // B5: the group's claimed sum (global pairs, stride 3).
                    let present: Vec<Felt> = members.iter().map(|x| x.present).collect();
                    let pairs: Vec<(Ext, Ext)> = claims.iter().map(|c| (c.p, c.q)).collect();
                    tail.push(crate::lfm::route2_phase_c::emit_claimed_sum(
                        &mut b, lambda, &present, &pairs, None, m.1,
                    ));
                    t
                }
            };
            t.absorb_const_bytes(b"end");
            let next = t.sample_ext(&mut b);
            for c in &claims {
                for x in c.combine.iter().chain(&c.point) {
                    b.public(x.as_cell());
                }
                b.public(c.p.as_cell());
                b.public(c.q.as_cell());
            }
            for x in &tail {
                b.public(x.as_cell());
            }
            b.public(next.as_cell());
            let s = t.state_digest(&mut b);
            for &c in s.cells() {
                b.public(c);
            }
        }
        compile(b.finish())
    }

    /// The wired program's publics: the v2 digest, then per stream (claims and next draw, state).
    #[allow(clippy::type_complexity)]
    fn run_wired(
        program: &LfmProgram,
        arena: Vec<LfmWord>,
        streams: usize,
    ) -> Result<([u8; 32], Vec<(Vec<FEE>, [u8; 32])>), String> {
        let exec = execute(program, &[arena]).map_err(|e| format!("{e:?}"))?;
        let w: Vec<LfmWord> = exec.public_words.iter().map(|(_, w)| *w).collect();
        let bytes = |words: &[LfmWord]| {
            let mut out = [0u8; 32];
            for (k, word) in words.iter().enumerate() {
                for (h, lane) in word.iter().enumerate() {
                    let v = u32::try_from(lane.canonical()).expect("u32");
                    out[16 * k + 4 * h..16 * k + 4 * h + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
            out
        };
        let per = (w.len() - 2) / streams;
        let mut out = Vec::new();
        for s in 0..streams {
            let x = &w[2 + s * per..2 + (s + 1) * per];
            let n = per - 2;
            out.push((
                x[..n]
                    .iter()
                    .map(|v| word_as_ext(v).expect("ext"))
                    .collect(),
                bytes(&x[n..]),
            ));
        }
        Ok((bytes(&w[..2]), out))
    }

    /// The wired fixture's F caps as a staircase (D4 / C1: positions a bin are a parameter of the
    /// catalog entry): bins of 3, 2 and 1 positions instead of the rectangle 3 x 3.
    fn stair_caps(class: char) -> Option<crate::lfm::route2_routing::RouteCaps> {
        small_caps(class).map(|c| crate::lfm::route2_routing::RouteCaps {
            stair: Some(&[3, 2, 1]),
            ..c
        })
    }

    /// ★ D4 staircase as entry data (C1): the same builder at per-bin caps [3, 2, 1] instead of the
    /// rectangle 3 x 3. Admission: the routes with at most 3 / 2 / 1 trees in bins 0 / 1 / 2 are
    /// admitted; a route with three trees in bin 1 is a named refusal at the staircase (and admitted
    /// at the rectangle). ONE program at the staircase over three route pairs (a later table in an
    /// earlier bin, a dead bin, a unit in the narrow last bin): the published v2 digest equals the
    /// host's and every claim, next draw and state equals the native run's; the program is smaller
    /// than the rectangle's. Another entry's cells are refused (the rectangle's arena on the
    /// staircase program and the converse; the digests differ). Load-bearing: a LEAF start at the
    /// rectangle's stride (`β·T + π`) instead of the staircase's prefix leaves the native claims.
    #[test]
    fn staircase_caps_are_entry_data() {
        use crate::lfm::route2_routing::route_arena_at;
        let cases = routed_cases();
        let natives: Vec<Routed> = cases.iter().map(|(h, t, r)| routed(h, t, r)).collect();
        let host = |i: usize, g: usize| stream_route(g, &cases[i].0, &cases[i].1, &cases[i].2);
        let schedule = absent_schedule(WIRED_CLASSES);
        let stair = stair_caps('F').expect("caps");
        let rect_caps = small_caps('F').expect("caps");
        for i in 0..3 {
            route_arena_at(&host(i, 0), stair).expect("within the staircase");
        }
        for i in 3..5 {
            let e = route_arena_at(&host(i, 0), stair).expect_err("bin 1 past the staircase");
            assert!(e.contains("past its caps"), "{e}");
            route_arena_at(&host(i, 0), rect_caps).expect("the rectangle admits it");
        }
        let arena_of = |i: usize, j: usize, stair_entry: bool| {
            let streams = [(&natives[i], host(i, 0)), (&natives[j], host(j, 1))];
            if stair_entry {
                wired_arena_caps(&schedule, &WIRED_ID, &streams, None, stair_caps)
            } else {
                wired_arena(&WIRED_ID, &streams, None)
            }
            .expect("arena")
        };
        let (_, _, desc_len) = arena_of(0, 1, true);
        let program = wired_program_caps(desc_len, None, stair_caps);
        let (_, _, rect_len) = arena_of(0, 1, false);
        let rect = wired_program(rect_len);
        eprintln!(
            "D4 staircase wired program: {} instructions (rectangle {}); descriptor words {desc_len} (rectangle {rect_len})",
            program.instrs.len(),
            rect.instrs.len()
        );
        assert!(
            program.instrs.len() < rect.instrs.len(),
            "the staircase emits less"
        );
        let refused = |p: &LfmProgram, a: Vec<LfmWord>, want: [u8; 32]| match run_wired(p, a, 2) {
            Err(_) => true,
            Ok((d, _)) => d != want,
        };
        for &(i, j) in &[(0usize, 1usize), (1, 2), (2, 0)] {
            let (arena, digest, _) = arena_of(i, j, true);
            let (rect_arena, rect_digest, _) = arena_of(i, j, false);
            assert_ne!(
                digest, rect_digest,
                "({i},{j}): the entry's caps shape the digest"
            );
            let (published, seen) = run_wired(&program, arena.clone(), 2)
                .unwrap_or_else(|e| panic!("({i},{j}): an honest staircase pair: {e}"));
            assert_eq!(published, digest, "({i},{j}): v2 digest");
            for (k, n) in [i, j].into_iter().enumerate() {
                assert_eq!(
                    seen[k].0,
                    routed_want(&natives[n]),
                    "({i},{j}) stream {k}: claims and next draw"
                );
                assert_eq!(seen[k].1, natives[n].state, "({i},{j}) stream {k}: state");
            }
            assert!(
                refused(&program, rect_arena, digest),
                "({i},{j}): the rectangle's cells on the staircase entry"
            );
            assert!(
                refused(&rect, arena, rect_digest),
                "({i},{j}): the staircase's cells on the rectangle entry"
            );
        }
        // Case 2's unit 4 sits at (bin 2, position 0): LEAF index 5 under [3, 2, 1], 6 at the
        // rectangle's stride (the sentinel row here). Only that start moved.
        let (arena, _, _) = arena_of(2, 0, true);
        let b1 = crate::lfm::route2_descriptor::slots_of(WIRED_CLASSES)
            .expect("slots")
            .len()
            * crate::lfm::route2_descriptor::SLOT_ARENA_WORDS;
        let members_at =
            4 + b1 + 4 + stair.bins * (1 + stair.draws) + stair.positions() * (3 + 2 * stair.slots);
        let member_words = 3 + 2 * stair.chunks + stair.coords;
        let width = 2 * stair.slots + 2;
        let at = members_at + 2 * member_words + 3 + stair.chunks;
        assert_eq!(
            arena[at],
            base_word(FE::from((stair.position_index(2, 0) * width) as u64)),
            "member 2's first LEAF start"
        );
        let mut f = arena;
        f[at] = base_word(FE::from((2 * stair.trees * width) as u64));
        match run_wired(&program, f, 2) {
            Err(_) => {}
            Ok((_, seen)) => assert_ne!(
                seen[0].0,
                routed_want(&natives[2]),
                "a rectangular-stride LEAF start leaves the native claims"
            ),
        }
    }

    /// ★ B4b remainder (a)+(b): descriptor v2 and the routed streams in ONE program. Over pairs of
    /// the fixture's routes on two F groups (a later table in an earlier bin, a dead bin, a
    /// stream exactly at its caps: 5 units, 3 bins, 3 trees a bin), the published v2 digest equals
    /// the host's and every claim, next draw and state equals the native run's; a dead bin with
    /// canonical (zero) wires is an exact no-op, and junk in its wires has no execution. Refusals (no execution, or a published digest
    /// the verifier's comparison refuses): the group or class header substituted, the two streams'
    /// cells swapped, a units header word changed, the statement identity swapped under identical
    /// routes, a bin's positions in reversed order. Host admission (named errors): a split bundle,
    /// a repeated / dropped / invalid unit, caps + 1 (units, bins, trees a bin, combine draws),
    /// routes that are not the tuple's streams.
    #[test]
    fn descriptor_v2_drives_the_routed_streams_in_one_program() {
        use crate::lfm::route2_routing::{descriptor_v2_with, route_arena_at};
        let cases = routed_cases();
        let natives: Vec<Routed> = cases.iter().map(|(h, t, r)| routed(h, t, r)).collect();
        let host = |i: usize, g: usize| stream_route(g, &cases[i].0, &cases[i].1, &cases[i].2);
        let pairs = [(0usize, 1usize), (1, 2), (2, 0)];
        let (a0, _, desc_len) = wired_arena(
            &WIRED_ID,
            &[(&natives[0], host(0, 0)), (&natives[1], host(1, 1))],
            None,
        )
        .expect("arena");
        let program = wired_program(desc_len);
        eprintln!(
            "B4b wired program (descriptor v2 + 2 routed streams, small caps): {} instructions, {} arena words",
            program.instrs.len(),
            a0.len()
        );
        for &(i, j) in &pairs {
            let (arena, digest, _) = wired_arena(
                &WIRED_ID,
                &[(&natives[i], host(i, 0)), (&natives[j], host(j, 1))],
                None,
            )
            .expect("arena");
            let (published, seen) = run_wired(&program, arena, 2)
                .unwrap_or_else(|e| panic!("({i},{j}): an honest wired pair: {e}"));
            assert_eq!(published, digest, "({i},{j}): v2 digest");
            for (k, n) in [i, j].into_iter().enumerate() {
                assert_eq!(
                    seen[k].0,
                    routed_want(&natives[n]),
                    "({i},{j}) stream {k}: claims and next draw"
                );
                assert_eq!(seen[k].1, natives[n].state, "({i},{j}) stream {k}: state");
            }
        }
        // Refusals through the program. Offsets: the first stream's routing cells start after the
        // statement id and B1's cells.
        let (arena, digest, _) = wired_arena(
            &WIRED_ID,
            &[(&natives[0], host(0, 0)), (&natives[1], host(1, 1))],
            None,
        )
        .expect("arena");
        let b1 = crate::lfm::route2_descriptor::slots_of(WIRED_CLASSES)
            .expect("slots")
            .len()
            * crate::lfm::route2_descriptor::SLOT_ARENA_WORDS;
        let route_at = 4 + b1;
        let caps = small_caps('F').expect("caps");
        let route_len = route_arena_at(&host(0, 0), caps).expect("arena").0.len();
        let refused = |forged: Vec<LfmWord>, what: &str| {
            let ok = match run_wired(&program, forged, 2) {
                Err(_) => true,
                Ok((d, _)) => d != digest,
            };
            assert!(ok, "{what}: accepted");
        };
        let set = |at: usize, v: u64| {
            let mut f = arena.clone();
            f[at] = base_word(FE::from(v));
            f
        };
        refused(set(route_at, 1), "group header substituted");
        refused(
            set(route_at + 1, u64::from(b'W')),
            "class header substituted",
        );
        refused(set(route_at + 2, 4), "units header changed");
        refused(set(0, 0x5A5A_5A5A_5A5A_5A5B), "statement identity swapped");
        // The two streams' routing cells swapped (each keeps its own outputs and wires).
        let mut f = arena.clone();
        let (s0, s1) = (route_at, route_at + route_len);
        let first: Vec<LfmWord> = f[s0..s1].to_vec();
        let second: Vec<LfmWord> = f[s1..s1 + route_len].to_vec();
        f[s0..s1].copy_from_slice(&second);
        f[s1..s1 + route_len].copy_from_slice(&first);
        refused(f, "streams swapped");
        // The same with the group words fixed up: executes, another digest.
        let mut f2 = arena.clone();
        f2[s0..s1].copy_from_slice(&second);
        f2[s1..s1 + route_len].copy_from_slice(&first);
        f2[s0] = base_word(FE::from(0u64));
        f2[s1] = base_word(FE::from(1u64));
        refused(f2, "streams swapped, group words fixed up");
        // Bin 0's three positions reversed (live, id, height and unary cells move together).
        let pos_at = route_at + 4 + caps.bins * (1 + caps.draws);
        let pos_words = 3 + 2 * caps.slots;
        let mut f = arena.clone();
        let p: Vec<Vec<LfmWord>> = (0..caps.trees)
            .map(|k| f[pos_at + k * pos_words..pos_at + (k + 1) * pos_words].to_vec())
            .collect();
        for (k, words) in p.iter().rev().enumerate() {
            f[pos_at + k * pos_words..pos_at + (k + 1) * pos_words].copy_from_slice(words);
        }
        refused(f, "bin 0 in reversed order");
        // A dead bin's wires are canonical zeros (the bounded segments' zero tails at length 0):
        // junk in its round values or its half streams has no execution (pair (0, 1): bin 2 of
        // stream 0 is dead). With zeros it is an exact no-op (the pairs above equal the native
        // runs, which have no such bin).
        for streams in [false, true] {
            let (f, _, _) = wired_arena(
                &WIRED_ID,
                &[(&natives[0], host(0, 0)), (&natives[1], host(1, 1))],
                Some((0xBEEF, streams)),
            )
            .expect("arena");
            assert!(
                run_wired(&program, f, 2).is_err(),
                "junk in a dead bin's wires (streams {streams}) executes"
            );
        }
        // One nonzero cell at a time, the rest canonical (lever B review): every dead-bin round
        // value alone has no execution. The cells are where the junk arena differs from the clean
        // one; with `streams` the half-stream cells are counted too (documented exception: a
        // stream entry in a block past the bounded segment's final block is not read).
        let pair = [(&natives[0], host(0, 0)), (&natives[1], host(1, 1))];
        let (clean, _, _) = wired_arena(&WIRED_ID, &pair, None).expect("arena");
        let (rounds, _, _) = wired_arena(&WIRED_ID, &pair, Some((0xBEEF, false))).expect("arena");
        let (both, _, _) = wired_arena(&WIRED_ID, &pair, Some((0xBEEF, true))).expect("arena");
        let cells: Vec<usize> = (0..clean.len())
            .filter(|&i| rounds[i] != clean[i])
            .collect();
        assert!(!cells.is_empty(), "the fixture has a dead bin with rounds");
        for &i in &cells {
            let mut one = clean.clone();
            one[i] = rounds[i];
            assert!(
                run_wired(&program, one, 2).is_err(),
                "a dead bin's round cell {i} alone executes"
            );
        }
        let stream_cells: Vec<usize> = (0..clean.len())
            .filter(|&i| both[i] != clean[i] && rounds[i] == clean[i])
            .collect();
        let accepted = stream_cells
            .iter()
            .filter(|&&i| {
                let mut one = clean.clone();
                one[i] = both[i];
                run_wired(&program, one, 2).is_ok()
            })
            .count();
        eprintln!(
            "LEVER-B dead bin: {} round cells, each alone refused; {} stream cells, {accepted} \
             accepted alone (past the final block, not read)",
            cells.len(),
            stream_cells.len()
        );
        // Another statement under identical routes: the host's digest differs.
        let (_, other, _) = wired_arena(
            &[0x11; 32],
            &[(&natives[0], host(0, 0)), (&natives[1], host(1, 1))],
            None,
        )
        .expect("arena");
        assert_ne!(other, digest, "another statement, same routes");
        // Host admission: named refusals.
        let named = |r: Result<(Vec<u64>, Vec<u64>), String>, needle: &str| {
            let e = r.expect_err(needle);
            assert!(e.contains(needle), "{e} lacks {needle}");
        };
        let (h, t, _) = &cases[0];
        // A split bundle: table 1's chunks (units 1, 2) in two bins.
        named(
            route_arena_at(&stream_route(0, h, t, &[vec![0, 1], vec![2, 3, 4]]), caps),
            "split bundle",
        );
        named(
            route_arena_at(&stream_route(0, h, t, &[vec![0, 1, 2], vec![3, 3]]), caps),
            "malformed route",
        );
        named(
            route_arena_at(&stream_route(0, h, t, &[vec![0, 1, 2], vec![3]]), caps),
            "not at exactly one position",
        );
        named(
            route_arena_at(&stream_route(0, h, t, &[vec![0, 1, 2], vec![3, 9]]), caps),
            "past the units",
        );
        // Caps + 1: a 6th unit, a 4th bin, a 4th tree in a bin, a 4th combine draw in a bin.
        let six = stream_route(
            0,
            &[Some(1); 6],
            &[vec![0], vec![1], vec![2], vec![3], vec![4], vec![5]],
            &[vec![0, 1], vec![2, 3], vec![4, 5]],
        );
        named(route_arena_at(&six, caps), "past its caps");
        let four_bins = stream_route(
            0,
            &[Some(1); 4],
            &[vec![0], vec![1], vec![2], vec![3]],
            &[vec![0], vec![1], vec![2], vec![3]],
        );
        named(route_arena_at(&four_bins, caps), "past its caps");
        let four_trees = stream_route(
            0,
            &[Some(1); 4],
            &[vec![0], vec![1], vec![2], vec![3]],
            &[vec![0, 1, 2, 3]],
        );
        named(route_arena_at(&four_trees, caps), "past its caps");
        let draws = stream_route(
            0,
            &[Some(1); 5],
            &[vec![0, 1, 2], vec![3, 4]],
            &[vec![0, 1, 2], vec![3, 4]],
        );
        let mut tight = caps;
        tight.draws = 1;
        named(route_arena_at(&draws, tight), "combine caps");
        // At the caps exactly: accepted.
        route_arena_at(&host(2, 0), caps).expect("a stream at its caps");
        // Routes that are not the tuple's routed streams.
        let schedule = absent_schedule(WIRED_CLASSES);
        assert!(
            descriptor_v2_with(&WIRED_ID, 0, &schedule, &[host(0, 0)], small_caps)
                .expect_err("one stream short")
                .contains("not the tuple's")
        );
        assert!(
            descriptor_v2_with(
                &WIRED_ID,
                0,
                &schedule,
                &[host(0, 1), host(1, 0)],
                small_caps
            )
            .expect_err("streams out of order")
            .contains("not the tuple's")
        );
    }
}
