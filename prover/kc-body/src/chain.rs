//! The WHIR chain (the prover's `lfm::whir_chain`): its closed-form pieces (the multilinear
//! evaluation, the index `eq`s, the out-of-domain point, the shift weight, the final check) and
//! the chain itself over a transcript trait ([`crate::tr::Transcript`]): the sumchecks, the successors'
//! out-of-domain claims, the queries' openings and folds, the shift claims and the closing.

use alloc::vec;
use alloc::vec::Vec;

use crate::open::{
    BlockValues, CapCells, CapMode, JointLeaf, QueryOpening, RootLanes, Siblings, TreeAuth, words,
};
use crate::piece::{OutBit, OutExt, OutFelt, PieceKey, PieceOut, Ports};
use crate::tr::Transcript;
use crate::{Code, ConstUse, KcBuild};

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
    // A piece: its ports are the values and the point; its key the variables.
    let key = PieceKey {
        label: "emit_mle_eval",
        words: vec![point.len() as u64],
        lits: Vec::new(),
        elits: Vec::new(),
    };
    let mut ports = Ports::<B>::new();
    ports.ext_run(values);
    ports.ext_run(point);
    let OutExt(out) = b.piece(&key, &ports, |b, _| {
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
        OutExt(current[0])
    });
    b.leave("emit_mle_eval");
    out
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
    // A piece: its ports are the challenges from the first bound on, the weight, `1` and each
    // claim's scale and point; its key the claims' bounds and point lengths.
    let mut words = vec![alphas.len() as u64, first as u64, shift.len() as u64];
    let mut ports = Ports::<B>::new();
    ports.ext_run(&alphas[first..]);
    ports.ext_run(&[weight, one]);
    for (scale, point, bound) in shift {
        assert_eq!(
            point.len(),
            alphas.len() - bound,
            "a shift claim's point has the successor's variables"
        );
        words.extend([*bound as u64, point.len() as u64]);
        ports.ext_run(&[*scale]);
        ports.felt_run(point);
    }
    let key = PieceKey {
        label: "emit_shift_weight",
        words,
        lits: Vec::new(),
        elits: Vec::new(),
    };
    let OutExt(weight) = b.piece(&key, &ports, |b, _| {
        let prepared: Vec<(B::Ext, B::Ext)> = alphas[first..]
            .iter()
            .map(|&alpha| {
                let low = b.esub(one, alpha);
                let slope = b.esub(alpha, low);
                (low, slope)
            })
            .collect();
        for (scale, point, bound) in shift {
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
        OutExt(weight)
    });
    b.leave("emit_shift_weight");
    weight
}

// ============================================================================
// The chain (the prover's `whir_chain::emit_chain` and its queries)
// ============================================================================

/// A check of the emitted chain, in emission order (the caller's test hooks name a refusal by
/// it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// A stacked opening's chain, by its run's first polynomial.
    Chain {
        poly: usize,
    },
    RootCaps,
    Sumcheck {
        round: usize,
    },
    Ood {
        round: usize,
    },
    Opening {
        round: usize,
        query: usize,
        tree: usize,
    },
    Fold {
        round: usize,
        query: usize,
    },
    /// A query's body is done (its fold compared or handed on).
    QueryEnd {
        round: usize,
        query: usize,
    },
    Final,
}

/// The caller's recording hooks, at their places in the chain: each returns nothing and reads the
/// builder only, so the emission is the same with or without them.
pub trait ChainProbe<B: KcBuild> {
    fn step(&mut self, b: &B, step: Step);
    fn ext(&mut self, e: B::Ext);
    fn index(&mut self, bits: &[B::Bit]);
    fn ood_domain(&mut self, log_size: usize);
    fn closing(&mut self, claim: B::Ext, weight: B::Ext);
    fn shift_claims(
        &mut self,
        round: usize,
        queries: usize,
        depth: usize,
        next: usize,
        vars: usize,
    );
    fn shift_weight(&mut self, shift: &[ShiftClaim<B::Ext, B::Felt>], alphas: usize);
}

/// A round's nonce wires (`None`: a slot nothing reads).
pub struct RoundNonces<F> {
    pub folding: Option<F>,
    pub ood: Option<F>,
    pub query: Option<F>,
}

impl<F: Copy> Clone for RoundNonces<F> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<F: Copy> Copy for RoundNonces<F> {}

/// One round of the chain, as wires.
pub struct ChainRoundWires<'a, B: KcBuild> {
    /// The round's sumcheck messages, each its evaluations.
    pub sumcheck: &'a [Vec<B::Ext>],
    /// The successor's root (`None` on a round with no successor).
    pub next_root: Option<B::Digest>,
    /// The successor's value at the out-of-domain point.
    pub ood_value: Option<B::Ext>,
    pub nonces: RoundNonces<B::Felt>,
    /// Per query (a grouped round 0: per query per tree), the current block and its path.
    pub current: &'a [QueryOpening<'a, B>],
    /// Successor blocks: never read under the round form.
    pub next: &'a [QueryOpening<'a, B>],
    /// The current trees' caps, when this round owns them.
    pub current_cap: &'a [B::Digest],
    /// The successor's cap (empty under the round form).
    pub next_cap: &'a [B::Digest],
    /// The final round's sent polynomial (its hypercube values).
    pub final_poly: &'a [B::Ext],
}

/// One round's domain constants, resolved by the caller (program constants of the chain's shape):
/// the fold's point factors `g^(−2^i)` (`i < depth`) and slot strides, the folded domain's
/// `ω^(2^i)` (`i < depth`), and `log2` of the successor's domain.
pub struct RoundConsts<L> {
    pub fold_factors: Vec<ConstUse<L>>,
    pub fold_strides: Vec<ConstUse<L>>,
    pub point_factors: Vec<ConstUse<L>>,
    pub successor_log: usize,
}

/// One round's structure.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RoundPlan {
    /// Variables folded.
    pub k: usize,
    /// Sumcheck messages (`k`, and at round 0 the index variables after them).
    pub messages: usize,
    /// Whether the round opens its current tree at queries.
    pub queried: bool,
    /// The final-polynomial round's remaining variables.
    pub final_vars: Option<usize>,
    /// Whether the round commits a successor.
    pub has_next: bool,
    /// The current tree's depth (the index bits).
    pub depth: usize,
    /// Trees opened at a query position.
    pub trees: usize,
    /// Query count.
    pub queries: usize,
    /// The current tree's cap height.
    pub cap: usize,
    /// Whether the trees are walked at the index's reversed bits (round 0's coset order).
    pub reversed_walk: bool,
}

/// One chain's structure and constants: everything the body reads that is not a wire.
pub struct ChainPlan<L> {
    pub rounds: Vec<RoundPlan>,
    pub consts: Vec<RoundConsts<L>>,
    /// Polynomials the chain opens.
    pub trees: usize,
    /// Index variables round 0 binds after its data ones.
    pub index_vars: usize,
    /// Variables the chain binds in all.
    pub chain_vars: usize,
    /// Grind bits: folding, out-of-domain, query.
    pub grind: (usize, usize, usize),
    /// Coordinates a leaf hashes an extension value as.
    pub ext_degree: usize,
    pub cap_mode: CapMode,
    /// A joint round 0's leaf.
    pub joint: Option<JointLeaf>,
    /// `1`, the point products' scale.
    pub one: ConstUse<L>,
}

/// A spent grind; nothing when the slot spends no bits.
pub fn emit_spent_grind<B: KcBuild, T: Transcript<B>>(
    b: &mut B,
    t: &mut T,
    bits: usize,
    nonce: Option<B::Felt>,
) {
    b.enter("emit_spent_grind");
    if bits != 0 {
        let nonce = match nonce {
            Some(n) => n,
            None => panic!("a grind of nonzero bits has its nonce wire under every layout"),
        };
        t.grind(b, bits as u8, nonce);
    }
    b.leave("emit_spent_grind");
}

/// A tree's authentication: its root lanes uncapped, else its cap bound to them here.
pub fn tree_auth<B: KcBuild>(
    b: &mut B,
    cap_height: usize,
    cap: &[B::Digest],
    root: &RootLanes<B::Felt>,
    mode: CapMode,
) -> TreeAuth<B> {
    if cap_height == 0 {
        assert!(cap.is_empty(), "an uncapped tree carries no cap wires");
        TreeAuth::Root(root.clone())
    } else {
        assert_eq!(cap.len(), 1usize << cap_height, "a cap is 2^c digests");
        TreeAuth::Cap(CapCells::authenticate(b, cap, root, mode))
    }
}

/// A block as extension wires (a base value lifts for free: its leaf pinned its lanes).
pub fn block_ext<B: KcBuild>(b: &mut B, values: BlockValues<'_, B>) -> Vec<B::Ext> {
    match values {
        BlockValues::Base(felts) => felts.iter().map(|f| b.felt_ext(*f)).collect(),
        BlockValues::Ext(cells) => cells.to_vec(),
    }
}

/// `Σ_p eqs[p]·block_p`, value by value, over a grouped round 0's trees' base blocks.
pub fn emit_combine<B: KcBuild>(
    b: &mut B,
    eqs: &[B::Ext],
    blocks: &[QueryOpening<'_, B>],
) -> Vec<B::Ext> {
    b.enter("emit_combine");
    assert_eq!(eqs.len(), blocks.len(), "one eq(ρ, p) a tree's block");
    let felts: Vec<&[B::Felt]> = blocks
        .iter()
        .map(|block| match block.values {
            BlockValues::Base(felts) => felts,
            BlockValues::Ext(_) => panic!("a grouped round 0's blocks are base-field"),
        })
        .collect();
    let width = felts[0].len();
    let out = (0..width)
        .map(|t| {
            let mut acc = b.emul_base(eqs[0], felts[0][t]);
            for (eq, block) in eqs.iter().zip(&felts).skip(1) {
                let v = b.felt_ext(block[t]);
                acc = b.emul_add(*eq, v, acc);
            }
            acc
        })
        .collect();
    b.leave("emit_combine");
    out
}

/// [`emit_combine`] over a joint leaf: block `p` is the leaf's `p`-th run of values.
pub fn emit_combine_joint<B: KcBuild>(
    b: &mut B,
    eqs: &[B::Ext],
    leaf: &QueryOpening<'_, B>,
) -> Vec<B::Ext> {
    b.enter("emit_combine_joint");
    let felts = match leaf.values {
        BlockValues::Base(felts) => felts,
        BlockValues::Ext(_) => panic!("a joint round 0's leaf is base-field"),
    };
    assert_eq!(
        felts.len() % eqs.len(),
        0,
        "a joint leaf is one block a polynomial"
    );
    let width = felts.len() / eqs.len();
    let out = (0..width)
        .map(|t| {
            let mut acc = b.emul_base(eqs[0], felts[t]);
            for (p, eq) in eqs.iter().enumerate().skip(1) {
                let v = b.felt_ext(felts[p * width + t]);
                acc = b.emul_add(*eq, v, acc);
            }
            acc
        })
        .collect();
    b.leave("emit_combine_joint");
    out
}

/// The block a query folds: its one opening's values, or a grouped / joint round 0's blocks
/// combined.
pub fn folded_block<B: KcBuild>(
    b: &mut B,
    blocks: &[QueryOpening<'_, B>],
    eqs: &[B::Ext],
) -> Vec<B::Ext> {
    match blocks {
        [one] if eqs.is_empty() => block_ext(b, one.values),
        [one] => emit_combine_joint(b, eqs, one),
        _ => emit_combine(b, eqs, blocks),
    }
}

/// The monomial coefficients of the multilinear polynomial with hypercube values `values` (`2^n`),
/// coefficient `e` that of `y^e` on the power point.
pub fn emit_power_coefficients<B: KcBuild>(b: &mut B, values: &[B::Ext], n: usize) -> Vec<B::Ext> {
    b.enter("emit_power_coefficients");
    assert_eq!(values.len(), 1usize << n, "2^{n} hypercube values");
    // A piece: its ports are the values; it hands back the coefficients by power.
    let key = PieceKey {
        label: "emit_power_coefficients",
        words: vec![n as u64],
        lits: Vec::new(),
        elits: Vec::new(),
    };
    let mut ports = Ports::<B>::new();
    ports.ext_run(values);
    let by_power: Vec<OutExt<B::Ext>> = b.piece(&key, &ports, |b, _| {
        let mut c: Vec<B::Ext> = values.to_vec();
        for bit in 0..n {
            for i in 0..c.len() {
                if i & (1 << bit) != 0 {
                    c[i] = b.esub(c[i], c[i ^ (1 << bit)]);
                }
            }
        }
        let mut by_power = c.clone();
        for (i, coefficient) in c.into_iter().enumerate() {
            let e = if n == 0 {
                0
            } else {
                i.reverse_bits() >> (usize::BITS as usize - n)
            };
            by_power[e] = coefficient;
        }
        by_power.into_iter().map(OutExt).collect()
    });
    b.leave("emit_power_coefficients");
    by_power.into_iter().map(|OutExt(e)| e).collect()
}

/// `Σ_i coeffs[i]·α^i`, coefficients low to high: one `MulAdd` each (Horner).
pub fn horner_ext<B: KcBuild>(b: &mut B, alpha: B::Ext, coeffs_low_to_high: &[B::Ext]) -> B::Ext {
    let mut iter = coeffs_low_to_high.iter().rev();
    let mut acc = match iter.next() {
        Some(c) => *c,
        None => panic!("at least one coefficient"),
    };
    for c in iter {
        acc = b.emul_add(acc, alpha, *c);
    }
    acc
}

/// A query's fold at the round's prepared `½·α`.
fn fold_at<B: KcBuild>(
    b: &mut B,
    values: &[B::Ext],
    bits: &[B::Bit],
    consts: &RoundConsts<B::LitFelt>,
    one: ConstUse<B::LitFelt>,
    prepared: &(Vec<B::Ext>, B::Felt),
) -> B::Ext {
    crate::fold::emit_fold_coset_lean(
        b,
        values,
        bits,
        consts.fold_factors.iter().copied(),
        one,
        &prepared.0,
        prepared.1,
        consts.fold_strides.iter().copied(),
    )
}

/// Round `r`'s current trees opened at every query (each tree's walk at the walk bits; a joint
/// round 0's one leaf), each query's block folded at the round's challenges: `(bits, fold)` per
/// query, after the `Q` draws.
#[allow(clippy::too_many_arguments)]
fn open_and_fold<B: KcBuild, T: Transcript<B>, P: ChainProbe<B>>(
    b: &mut B,
    t: &mut T,
    probe: &mut P,
    plan: &ChainPlan<B::LitFelt>,
    r: usize,
    round: &ChainRoundWires<'_, B>,
    alphas: &[B::Ext],
    current_trees: &[TreeAuth<B>],
    eqs: &[B::Ext],
    mut each: impl FnMut(&mut B, Vec<B::Bit>, B::Ext),
) {
    let rp = &plan.rounds[r];
    let consts = &plan.consts[r];
    let trees = rp.trees;
    let joint = r == 0 && plan.joint.is_some();
    let queries: Vec<Vec<B::Bit>> = (0..rp.queries)
        .map(|_| t.sample_index(b, rp.depth))
        .collect();
    queries.iter().for_each(|bits| probe.index(bits));
    let walks: Vec<Vec<B::Bit>> = if rp.reversed_walk {
        queries
            .iter()
            .map(|bits| bits.iter().rev().copied().collect())
            .collect()
    } else {
        Vec::new()
    };
    let prepared = crate::fold::prepare_lean_alphas(b, alphas);
    let key = query_body_key(plan, r, joint, eqs.len(), alphas.len());
    let mut ports = Ports::<B>::new();
    for (q, bits) in queries.into_iter().enumerate() {
        let walk: &[B::Bit] = if rp.reversed_walk { &walks[q] } else { &bits };
        let blocks = &round.current[q * trees..(q + 1) * trees];
        // The query body: every tree's opening, the block folded. A piece: its ports are the
        // bits, each tree's block, path and authentication, the eqs and the prepared alphas.
        ports.clear();
        ports.bit_run(&bits);
        for (p, current) in blocks.iter().enumerate() {
            match current.values {
                BlockValues::Base(v) => {
                    ports.tag(0);
                    ports.felt_run(v);
                }
                BlockValues::Ext(v) => {
                    ports.tag(1);
                    ports.ext_run(v);
                }
            }
            let Siblings::Child(sib) = current.siblings;
            ports.digest_run(sib);
            current_trees[p].put_ports(&mut ports);
        }
        ports.ext_run(eqs);
        ports.ext_run(&prepared.0);
        ports.felt_run(&[prepared.1]);
        let OutExt(folded) = b.piece(&key, &ports, |b, _| {
            for (p, current) in blocks.iter().enumerate() {
                probe.step(
                    b,
                    Step::Opening {
                        round: r,
                        query: q,
                        tree: p,
                    },
                );
                match &plan.joint {
                    Some(leaf) if joint => current_trees[p].verify_joint_opening(
                        b,
                        current.values,
                        leaf,
                        walk,
                        current.siblings,
                    ),
                    _ => current_trees[p].verify_opening(
                        b,
                        current.values,
                        walk,
                        current.siblings,
                        plan.ext_degree,
                    ),
                }
            }
            probe.step(b, Step::Fold { round: r, query: q });
            let block = folded_block(b, blocks, eqs);
            OutExt(fold_at(b, &block, &bits, consts, plan.one, &prepared))
        });
        each(b, bits, folded);
        probe.step(b, Step::QueryEnd { round: r, query: q });
    }
}

/// Round `r`'s query-body key: every plan field the body reads (the round's walk, the trees'
/// count and cap, the joint leaf, the leaf hashing, the eq and alpha counts) and its pooled
/// constants (fold factors and strides, `1`).
fn query_body_key<L: Copy, E>(
    plan: &ChainPlan<L>,
    r: usize,
    joint: bool,
    eqs: usize,
    alphas: usize,
) -> PieceKey<L, E> {
    let rp = &plan.rounds[r];
    let consts = &plan.consts[r];
    let mut words = vec![
        r as u64,
        rp.k as u64,
        rp.depth as u64,
        rp.trees as u64,
        rp.cap as u64,
        u64::from(rp.reversed_walk),
        plan.ext_degree as u64,
        plan.cap_mode as u64,
        eqs as u64,
        alphas as u64,
        consts.fold_factors.len() as u64,
        consts.fold_strides.len() as u64,
    ];
    match &plan.joint {
        Some(leaf) if joint => {
            words.extend([1, leaf.blocks as u64, leaf.per_block as u64]);
            match &leaf.prefix {
                // BLAKE2b: the prefix block's halves (no midstate).
                Some(p) => words.extend(p.iter().map(|&w| u64::from(w))),
                None => words.extend(leaf.midstate.iter().map(|&w| u64::from(w))),
            }
        }
        _ => words.push(0),
    }
    let lits = consts
        .fold_factors
        .iter()
        .chain(&consts.fold_strides)
        .copied()
        .chain(core::iter::once(plan.one))
        .collect();
    PieceKey {
        label: "query_body",
        words,
        lits,
        elits: Vec::new(),
    }
}

/// Round `r`'s final-polynomial query key: the query body's (no joint leaf, no eqs) with the
/// coefficient count and the point factors.
fn final_query_key<L: Copy, E>(
    plan: &ChainPlan<L>,
    r: usize,
    alphas: usize,
    coefficients: usize,
) -> PieceKey<L, E> {
    let mut key = query_body_key(plan, r, false, 0, alphas);
    key.label = "final_query";
    let consts = &plan.consts[r];
    key.words
        .extend([coefficients as u64, consts.point_factors.len() as u64]);
    key.lits.extend(consts.point_factors.iter().copied());
    key
}

/// `whir_round::verify`: every query drawn, then every opening checked and folded onto the final
/// value.
#[allow(clippy::too_many_arguments)]
pub fn emit_query_phase<B: KcBuild, T: Transcript<B>, P: ChainProbe<B>>(
    b: &mut B,
    t: &mut T,
    probe: &mut P,
    plan: &ChainPlan<B::LitFelt>,
    r: usize,
    round: &ChainRoundWires<'_, B>,
    alphas: &[B::Ext],
    current_trees: &[TreeAuth<B>],
    eqs: &[B::Ext],
    final_value: B::Ext,
) {
    b.enter("emit_query_phase");
    let rp = &plan.rounds[r];
    assert_eq!(
        current_trees.len(),
        rp.trees,
        "round {r} opens {} trees",
        rp.trees
    );
    debug_assert!(current_trees.iter().all(|tree| tree.cap_height() == rp.cap));
    assert_eq!(round.current.len(), rp.queries * rp.trees);
    assert_eq!(
        eqs.len(),
        if r == 0 && plan.trees >= 2 {
            plan.trees
        } else {
            0
        },
        "one eq(ρ, p) a polynomial of the run"
    );
    open_and_fold(
        b,
        t,
        probe,
        plan,
        r,
        round,
        alphas,
        current_trees,
        eqs,
        |b, _, folded| b.assert_eq_ext(folded, final_value),
    );
    b.leave("emit_query_phase");
}

/// The round form's queries of a round with a successor: each query's `(bits, fold)` for
/// [`emit_shift_claims`]; no successor block is read.
#[allow(clippy::too_many_arguments)]
pub fn emit_claim_queries<B: KcBuild, T: Transcript<B>, P: ChainProbe<B>>(
    b: &mut B,
    t: &mut T,
    probe: &mut P,
    plan: &ChainPlan<B::LitFelt>,
    r: usize,
    round: &ChainRoundWires<'_, B>,
    alphas: &[B::Ext],
    current_trees: &[TreeAuth<B>],
    eqs: &[B::Ext],
) -> Vec<(Vec<B::Bit>, B::Ext)> {
    b.enter("emit_claim_queries");
    let rp = &plan.rounds[r];
    assert_eq!(
        current_trees.len(),
        rp.trees,
        "round {r} opens {} trees",
        rp.trees
    );
    assert_eq!(round.current.len(), rp.queries * rp.trees);
    assert!(
        round.next.is_empty(),
        "round {r} opens no successor block under the round form"
    );
    let mut folds = Vec::with_capacity(rp.queries);
    open_and_fold(
        b,
        t,
        probe,
        plan,
        r,
        round,
        alphas,
        current_trees,
        eqs,
        |_, bits, folded| folds.push((bits, folded)),
    );
    b.leave("emit_claim_queries");
    folds
}

/// The round form's shift claims of round `r`: `γ` drawn after every position, then per query
/// `claim += γ^{j+1}·v_j` and `(γ^{j+1}, pow(y_j), bound)` kept, `y_j = ω^{q_j}` on the folded
/// domain. Returns the claim.
#[allow(clippy::too_many_arguments)]
pub fn emit_shift_claims<B: KcBuild, T: Transcript<B>, P: ChainProbe<B>>(
    b: &mut B,
    t: &mut T,
    probe: &mut P,
    plan: &ChainPlan<B::LitFelt>,
    r: usize,
    folds: &[(Vec<B::Bit>, B::Ext)],
    bound: usize,
    mut claim: B::Ext,
    shift: &mut Vec<ShiftClaim<B::Ext, B::Felt>>,
) -> B::Ext {
    b.enter("emit_shift_claims");
    let depth = plan.rounds[r].depth;
    let consts = &plan.consts[r];
    assert_eq!(
        consts.point_factors.len(),
        depth,
        "one point factor an index bit"
    );
    let n_next = plan.chain_vars - bound;
    assert!(n_next >= 1, "a successor has a variable left");
    probe.shift_claims(r, folds.len(), depth, n_next, plan.chain_vars);
    // A piece, the draw of `γ` with it: its ports are the transcript after the queries' draws (a
    // half-read word's lanes among them, [`Transcript::State`]), the claim, each query's bits and
    // folded value; its key the depth, the successor's variables, the query count and the point
    // factors (with `1`). It hands back the claim, each query's `(γ^{j+1}, point)` and the state
    // after the draw.
    let key = PieceKey {
        label: "emit_shift_claims",
        words: vec![depth as u64, n_next as u64, folds.len() as u64],
        lits: consts
            .point_factors
            .iter()
            .copied()
            .chain(core::iter::once(plan.one))
            .collect(),
        elits: Vec::new(),
    };
    let state = t.squeezed();
    let mut ports = Ports::<B>::new();
    state.put(&mut ports);
    ports.ext_run(&[claim]);
    for (bits, _) in folds {
        ports.bit_run(bits);
    }
    let values: Vec<B::Ext> = folds.iter().map(|(_, v)| *v).collect();
    ports.ext_run(&values);
    type Claims<E, F, S> = ((OutExt<E>, Vec<(OutExt<E>, Vec<OutFelt<F>>)>), S);
    let ((OutExt(out), claims), exit): Claims<B::Ext, B::Felt, T::State> =
        b.piece(&key, &ports, |b, _| {
            let mut t = T::resumed(state);
            let gamma = t.sample_ext(b);
            probe.ext(gamma);
            let mut power = gamma;
            let mut claims = Vec::with_capacity(folds.len());
            for (j, (bits, value)) in folds.iter().enumerate() {
                if j > 0 {
                    power = b.emul(power, gamma);
                }
                let y =
                    crate::b3::pow_bits(b, bits, consts.point_factors.iter().copied(), plan.one);
                let mut point = Vec::with_capacity(n_next);
                point.push(y);
                for i in 1..n_next {
                    let squared = b.mul(point[i - 1], point[i - 1]);
                    point.push(squared);
                }
                claim = b.emul_add(power, *value, claim);
                claims.push((OutExt(power), point.into_iter().map(OutFelt).collect()));
            }
            ((OutExt(claim), claims), t.squeezed())
        });
    *t = T::resumed(exit);
    shift.extend(claims.into_iter().map(|(OutExt(power), point)| {
        (
            power,
            point.into_iter().map(|OutFelt(y)| y).collect(),
            bound,
        )
    }));
    b.leave("emit_shift_claims");
    out
}

/// The head of the final-polynomial round: the sent values absorbed, the query grind, every query's
/// position drawn, then the fold's `½·α` and the polynomial's coefficients.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn emit_final_head<B: KcBuild, T: Transcript<B>>(
    b: &mut B,
    t: &mut T,
    grind: usize,
    nonce: Option<B::Felt>,
    (queries, depth, rem): (usize, usize, usize),
    final_poly: &[B::Ext],
    alphas: &[B::Ext],
) -> (Vec<Vec<B::Bit>>, (Vec<B::Ext>, B::Felt), Vec<B::Ext>) {
    // A piece (the transcript stands just after the round's last challenge): its ports are that
    // state, the nonce, the values and the challenges; its key the counts and the grind's bits. Its
    // body leaves the phase's scope open (a builder that takes the call opens it itself). It hands
    // back the positions' bits, `½·α`, `½`, the coefficients and the state after the draws.
    let key = PieceKey {
        label: "chain_final_head",
        words: vec![grind as u64, queries as u64, depth as u64, rem as u64],
        lits: Vec::new(),
        elits: Vec::new(),
    };
    let state = t.squeezed();
    let mut ports = Ports::<B>::new();
    state.put(&mut ports);
    ports.felt_run(nonce.as_slice());
    ports.ext_run(final_poly);
    ports.ext_run(alphas);
    type Head<E, F, T, S> = (
        (Vec<Vec<OutBit<T>>>, (Vec<OutExt<E>>, OutFelt<F>)),
        (Vec<OutExt<E>>, S),
    );
    let ((bits, (half_alphas, OutFelt(half))), (coefficients, exit)): Head<
        B::Ext,
        B::Felt,
        B::Bit,
        T::State,
    > = b.piece(&key, &ports, |b, _| {
        let mut t = T::resumed(state);
        for value in final_poly {
            t.absorb_ext(b, *value);
        }
        emit_spent_grind(b, &mut t, grind, nonce);
        // The phase's scope starts at the draws; the caller closes it after the queries.
        b.enter("emit_final_poly_phase");
        let bits: Vec<Vec<OutBit<B::Bit>>> = (0..queries)
            .map(|_| t.sample_index(b, depth).into_iter().map(OutBit).collect())
            .collect();
        let (half_alphas, half) = crate::fold::prepare_lean_alphas(b, alphas);
        let coefficients = emit_power_coefficients(b, final_poly, rem);
        (
            (
                bits,
                (half_alphas.into_iter().map(OutExt).collect(), OutFelt(half)),
            ),
            (coefficients.into_iter().map(OutExt).collect(), t.squeezed()),
        )
    });
    *t = T::resumed(exit);
    (
        bits.into_iter()
            .map(|q| q.into_iter().map(|OutBit(x)| x).collect())
            .collect(),
        (half_alphas.into_iter().map(|OutExt(a)| a).collect(), half),
        coefficients.into_iter().map(|OutExt(c)| c).collect(),
    )
}

/// The final-polynomial round after its challenges: the sent values absorbed, the query grind,
/// then per query the current tree's opening and its block's fold, which must equal the sent
/// polynomial's encoding at the folded position.
#[allow(clippy::too_many_arguments)]
pub fn emit_final_poly_phase<B: KcBuild, T: Transcript<B>, P: ChainProbe<B>>(
    b: &mut B,
    t: &mut T,
    probe: &mut P,
    plan: &ChainPlan<B::LitFelt>,
    r: usize,
    round: &ChainRoundWires<'_, B>,
    alphas: &[B::Ext],
    current_trees: &[TreeAuth<B>],
    rem: usize,
) {
    let rp = &plan.rounds[r];
    let consts = &plan.consts[r];
    let depth = rp.depth;
    assert!(r >= 1, "a final round folds an extension codeword");
    assert_eq!(current_trees.len(), 1, "the final round opens one tree");
    assert_eq!(round.current.len(), rp.queries);
    assert!(round.next.is_empty(), "the final round opens no successor");
    assert_eq!(round.final_poly.len(), 1usize << rem, "the sent values");
    assert_eq!(
        consts.point_factors.len(),
        depth,
        "one point factor an index bit"
    );
    let (queries, prepared, coefficients) = emit_final_head(
        b,
        t,
        plan.grind.2,
        round.nonces.query,
        (rp.queries, depth, rem),
        round.final_poly,
        alphas,
    );
    queries.iter().for_each(|bits| probe.index(bits));
    // Each query a piece: its ports are the bits, the tree's block, path and authentication, the
    // prepared alphas and the coefficients; its key the round's walk and constants.
    let key = final_query_key(plan, r, alphas.len(), coefficients.len());
    let mut ports = Ports::<B>::new();
    for (q, bits) in queries.iter().enumerate() {
        let current = &round.current[q];
        ports.clear();
        ports.bit_run(bits);
        match current.values {
            BlockValues::Base(v) => {
                ports.tag(0);
                ports.felt_run(v);
            }
            BlockValues::Ext(v) => {
                ports.tag(1);
                ports.ext_run(v);
            }
        }
        let Siblings::Child(sib) = current.siblings;
        ports.digest_run(sib);
        current_trees[0].put_ports(&mut ports);
        ports.ext_run(&prepared.0);
        ports.felt_run(&[prepared.1]);
        ports.ext_run(&coefficients);
        b.piece(&key, &ports, |b, _| {
            probe.step(
                b,
                Step::Opening {
                    round: r,
                    query: q,
                    tree: 0,
                },
            );
            current_trees[0].verify_opening(
                b,
                current.values,
                bits,
                current.siblings,
                plan.ext_degree,
            );
            probe.step(b, Step::Fold { round: r, query: q });
            let block = block_ext(b, current.values);
            let folded = fold_at(b, &block, bits, consts, plan.one, &prepared);
            let y = crate::b3::pow_bits(b, bits, consts.point_factors.iter().copied(), plan.one);
            let y = b.felt_ext(y);
            let encoding = horner_ext(b, y, &coefficients);
            b.assert_eq_ext(folded, encoding);
        });
        probe.step(b, Step::QueryEnd { round: r, query: q });
    }
    b.leave("emit_final_poly_phase");
}

/// A round's folding grind (none past the round's first message: not even its empty scope) and its
/// sumcheck: per message its evaluations absorbed, its challenge drawn and the claim reduced. The
/// claim it leaves and the challenges.
fn emit_round_sumcheck<B: KcBuild, T: Transcript<B>, P: ChainProbe<B>>(
    b: &mut B,
    t: &mut T,
    probe: &mut P,
    grind: Option<(usize, Option<B::Felt>)>,
    sumcheck: &[Vec<B::Ext>],
    mut claim: B::Ext,
) -> (B::Ext, Vec<B::Ext>) {
    if let Some((bits, nonce)) = grind {
        emit_spent_grind(b, t, bits, nonce);
    }
    let mut point = Vec::with_capacity(sumcheck.len());
    for evaluations in sumcheck {
        assert_eq!(evaluations.len(), crate::chain::SUMCHECK_DEGREE);
        for e in evaluations {
            t.absorb_ext(b, *e);
        }
        let challenge = t.sample_ext(b);
        probe.ext(challenge);
        claim = crate::poly::emit_sumcheck_round(b, claim, evaluations, challenge);
        point.push(challenge);
    }
    (claim, point)
}

/// [`emit_round_sumcheck`] as a piece, for a transcript standing just after a draw: its ports are
/// that state, the claim, the nonce and the messages; its key whether the grind is in it, the grind's
/// bits and the messages' count. It hands back the claim, the challenges and the state after the last draw.
fn round_sumcheck_piece<B: KcBuild, T: Transcript<B>, P: ChainProbe<B>>(
    b: &mut B,
    t: &mut T,
    probe: &mut P,
    grind: Option<(usize, Option<B::Felt>)>,
    sumcheck: &[Vec<B::Ext>],
    claim: B::Ext,
) -> (B::Ext, Vec<B::Ext>) {
    let (bits, nonce) = grind.unwrap_or((0, None));
    let key = PieceKey {
        label: "chain_sumcheck",
        words: vec![
            u64::from(grind.is_some()),
            bits as u64,
            sumcheck.len() as u64,
        ],
        lits: Vec::new(),
        elits: Vec::new(),
    };
    let state = t.squeezed();
    let mut ports = Ports::<B>::new();
    state.put(&mut ports);
    ports.ext_run(&[claim]);
    ports.felt_run(nonce.as_slice());
    for evaluations in sumcheck {
        ports.ext_run(evaluations);
    }
    type Out<E, S> = (OutExt<E>, (Vec<OutExt<E>>, S));
    let (OutExt(claim), (point, exit)): Out<B::Ext, T::State> = b.piece(&key, &ports, |b, _| {
        let mut t = T::resumed(state);
        let (claim, point) = emit_round_sumcheck(b, &mut t, probe, grind, sumcheck, claim);
        (
            OutExt(claim),
            (point.into_iter().map(OutExt).collect(), t.squeezed()),
        )
    });
    *t = T::resumed(exit);
    (claim, point.into_iter().map(|OutExt(x)| x).collect())
}

/// What a round's successor leaves: its root's lanes, `γ`, its out-of-domain point and the claim
/// with `γ·y₀`.
type Successor<B> = (
    RootLanes<<B as KcBuild>::Felt>,
    <B as KcBuild>::Ext,
    Vec<<B as KcBuild>::Ext>,
    <B as KcBuild>::Ext,
);

/// A round's successor: its root absorbed, the out-of-domain point drawn (its power checked off the
/// domain of `2^depth`, `vars` squarings kept), its value absorbed, the out-of-domain grind, `γ`
/// drawn and the claim extended. A piece (the transcript stands just after the round's last
/// challenge): its ports are that state, the root, the value, the nonce and the claim; its key the
/// domain, the variables and the grind's bits.
#[allow(clippy::too_many_arguments)]
fn emit_successor<B: KcBuild, T: Transcript<B>, P: ChainProbe<B>>(
    b: &mut B,
    t: &mut T,
    probe: &mut P,
    (grind, nonce): (usize, Option<B::Felt>),
    (depth, vars): (usize, usize),
    (root, y0): (B::Digest, B::Ext),
    claim: B::Ext,
    one: B::Ext,
) -> Successor<B> {
    let key = PieceKey {
        label: "chain_successor",
        words: vec![grind as u64, depth as u64, vars as u64],
        lits: Vec::new(),
        elits: Vec::new(),
    };
    let state = t.squeezed();
    let mut ports = Ports::<B>::new();
    state.put(&mut ports);
    ports.digest_run(&[root]);
    // The constant 1 too: the body reads it, and a body reads its ports alone.
    ports.ext_run(&[y0, claim, one]);
    ports.felt_run(nonce.as_slice());
    type Out<E, F, S> = (
        (Vec<OutFelt<F>>, (OutExt<E>, Vec<OutExt<E>>)),
        (OutExt<E>, S),
    );
    let ((lanes, (OutExt(gamma), point)), (OutExt(claim), exit)): Out<B::Ext, B::Felt, T::State> =
        b.piece(&key, &ports, |b, _| {
            let mut t = T::resumed(state);
            let w = words::<B>(&root).to_vec();
            let lanes: RootLanes<B::Felt> = w.iter().map(|w| b.unpack(*w)).collect();
            t.absorb_digest_lanes(b, &lanes);
            let z0 = t.sample_ext(b);
            probe.ext(z0);
            probe.ood_domain(depth);
            let point = emit_out_of_domain_point(b, z0, depth, vars, one);
            t.absorb_ext(b, y0);
            emit_spent_grind(b, &mut t, grind, nonce);
            let gamma = t.sample_ext(b);
            probe.ext(gamma);
            let claim = b.emul_add(gamma, y0, claim);
            (
                (
                    lanes.iter().flatten().map(|x| OutFelt(*x)).collect(),
                    (OutExt(gamma), point.into_iter().map(OutExt).collect()),
                ),
                (OutExt(claim), t.squeezed()),
            )
        });
    *t = T::resumed(exit);
    let lanes: Vec<B::Felt> = lanes.into_iter().map(|OutFelt(x)| x).collect();
    let word = |k: usize| core::array::from_fn(|i| lanes[4 * k + i]);
    (
        (0..lanes.len() / 4).map(word).collect(),
        gamma,
        point.into_iter().map(|OutExt(x)| x).collect(),
        claim,
    )
}

/// ★ One WHIR chain over `roots.len()` polynomials: per round the folding grind and the
/// interleaved sumcheck, then (a queried round) the successor's root, out-of-domain point and
/// grinds, the queries and their folds; at the end the accumulated weight and the final check.
#[allow(clippy::too_many_arguments)]
pub fn emit_chain<B: KcBuild, T: Transcript<B>, P: ChainProbe<B>>(
    b: &mut B,
    t: &mut T,
    probe: &mut P,
    plan: &ChainPlan<B::LitFelt>,
    rounds: &[ChainRoundWires<'_, B>],
    roots: &[RootLanes<B::Felt>],
    final_value: B::Ext,
    y: B::Ext,
    weight_at: impl FnOnce(&mut B, &[B::Ext], &[B::Ext]) -> B::Ext,
) {
    b.enter("emit_chain");
    assert_eq!(
        rounds.len(),
        plan.rounds.len(),
        "one set of wires per scheduled round"
    );
    assert_eq!(
        plan.consts.len(),
        plan.rounds.len(),
        "one set of constants a round"
    );
    assert_eq!(
        roots.len(),
        plan.rounds[0].trees,
        "one root per round-0 tree"
    );
    let one = b.ext_code(Code::One);
    let (grind_folding, grind_ood, grind_query) = plan.grind;

    let mut claim = y;
    let mut alphas: Vec<B::Ext> = Vec::with_capacity(plan.chain_vars);
    let cap0 = plan.rounds[0].cap;
    let cap_words = if cap0 == 0 { 0 } else { 1usize << cap0 };
    assert_eq!(
        rounds[0].current_cap.len(),
        plan.rounds[0].trees * cap_words,
        "one cap a round-0 tree"
    );
    probe.step(b, Step::RootCaps);
    let mut current_trees: Vec<TreeAuth<B>> = roots
        .iter()
        .enumerate()
        .map(|(p, lanes)| {
            tree_auth(
                b,
                cap0,
                &rounds[0].current_cap[p * cap_words..(p + 1) * cap_words],
                lanes,
                plan.cap_mode,
            )
        })
        .collect();
    let mut ood: Vec<(B::Ext, Vec<B::Ext>, usize)> = Vec::new();
    let mut eqs: Vec<B::Ext> = Vec::new();
    let mut final_sent: Option<&[B::Ext]> = None;
    let mut tail_alphas: Vec<B::Ext> = Vec::new();
    let mut shift: Vec<ShiftClaim<B::Ext, B::Felt>> = Vec::new();

    for (r, round) in rounds.iter().enumerate() {
        let rp = &plan.rounds[r];
        let k = rp.k;
        let sent = rp.messages;
        assert_eq!(
            round.sumcheck.len(),
            sent,
            "round {r} carries {sent} sumcheck messages"
        );
        assert!(
            sent >= 1,
            "round {r} sends a sumcheck message (its folding grind goes with the first)"
        );

        probe.step(b, Step::Sumcheck { round: r });
        let grind = Some((grind_folding, round.nonces.folding));
        // A piece (each round ends on a draw). Round 0's first message is emitted: its absorb shares
        // a leaf with the cap check before it, and the transcript may come in off a draw.
        let live = if r == 0 { sent.min(1) } else { 0 };
        let (first, rest) = round.sumcheck.split_at(live);
        let mut point = Vec::with_capacity(sent);
        let grind = if first.is_empty() {
            grind
        } else {
            (claim, point) = emit_round_sumcheck(b, t, probe, grind, first, claim);
            None
        };
        if !rest.is_empty() {
            let more;
            (claim, more) = round_sumcheck_piece(b, t, probe, grind, rest, claim);
            point.extend(more);
        }
        let (data, rho) = point.split_at(k);
        if !rho.is_empty() {
            assert_eq!(
                rho.len(),
                plan.index_vars,
                "{} slots bind {} index variables",
                plan.trees,
                rho.len()
            );
            eqs = emit_eq_index(b, rho, plan.trees, one);
        }
        let bound = alphas.len() + sent;

        probe.step(b, Step::Ood { round: r });
        if !rp.queried {
            assert!(
                round.next_root.is_none() && round.current.is_empty() && round.next.is_empty(),
                "round {r} after the final round carries no commitment and no opening"
            );
            tail_alphas.extend(point.iter().copied());
            alphas.extend(point);
            continue;
        }
        if let Some(rem) = rp.final_vars {
            assert!(
                round.next_root.is_none() && round.ood_value.is_none() && round.next_cap.is_empty(),
                "the final round commits no successor"
            );
            assert_eq!(
                round.final_poly.len(),
                1usize << rem,
                "the final round sends 2^{rem} values"
            );
            emit_final_poly_phase(b, t, probe, plan, r, round, data, &current_trees, rem);
            final_sent = Some(round.final_poly);
            alphas.extend(point);
            continue;
        }
        let next_tree = match (round.next_root, round.ood_value, rp.has_next) {
            (Some(next_root), Some(y0), true) => {
                let (lanes, gamma, ood_point, with_ood) = emit_successor(
                    b,
                    t,
                    probe,
                    (grind_ood, round.nonces.ood),
                    (plan.consts[r].successor_log, plan.chain_vars - bound),
                    (next_root, y0),
                    claim,
                    one,
                );
                claim = with_ood;
                ood.push((gamma, ood_point, bound));

                emit_spent_grind(b, t, grind_query, round.nonces.query);
                assert!(
                    round.next_cap.is_empty(),
                    "round {r} opens no successor under the round form"
                );
                let next_cap = rounds[r + 1].current_cap;
                Some(tree_auth(
                    b,
                    plan.rounds[r + 1].cap,
                    next_cap,
                    &lanes,
                    plan.cap_mode,
                ))
            }
            (None, None, false) => {
                assert!(round.next_cap.is_empty(), "the last round has no successor");
                t.absorb_ext(b, final_value);
                emit_spent_grind(b, t, grind_query, round.nonces.query);
                None
            }
            _ => panic!(
                "round {r}: a successor root and an out-of-domain value exist together, and \
                 exactly on the rounds the schedule gives a successor"
            ),
        };

        let round_eqs: &[B::Ext] = if r == 0 { &eqs } else { &[] };
        if next_tree.is_some() {
            let folds =
                emit_claim_queries(b, t, probe, plan, r, round, data, &current_trees, round_eqs);
            claim = emit_shift_claims(b, t, probe, plan, r, &folds, bound, claim, &mut shift);
        } else {
            emit_query_phase(
                b,
                t,
                probe,
                plan,
                r,
                round,
                data,
                &current_trees,
                round_eqs,
                final_value,
            );
        }

        if let Some(tree) = next_tree {
            current_trees = alloc::vec![tree];
        }
        alphas.extend(point);
    }

    probe.step(b, Step::Final);
    let mut weight = weight_at(b, &alphas, &eqs);
    for (gamma, point, bound) in &ood {
        let eq = crate::poly::emit_eq_eval(b, point, &alphas[*bound..]);
        weight = b.emul_add(*gamma, eq, weight);
    }
    probe.shift_weight(&shift, alphas.len());
    weight = emit_shift_weight(b, &shift, &alphas, weight, one);
    probe.closing(claim, weight);

    emit_final_check(b, claim, weight, final_value, one);
    if let Some(sent) = final_sent {
        let value = emit_mle_eval(b, sent, &tail_alphas);
        b.assert_eq_ext(final_value, value);
    }
    b.leave("emit_chain");
}

/// The degree the weight raises the plain `f` term to: each sumcheck message carries this many
/// evaluations.
pub const SUMCHECK_DEGREE: usize = 2;
