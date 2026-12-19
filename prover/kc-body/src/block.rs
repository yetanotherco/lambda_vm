//! A block leaf group's own pieces (the prover's `lfm::whir_block`): a table's bus share, the
//! group's commit-time out-of-domain point, its local transcript's absorbs, its local balance and
//! its fork's index.

use alloc::vec::Vec;

use crate::tr::Transcript;
use crate::{Code, KcBuild};

/// One table's share `p/q` of the bus sum as `p · ediv(1, q)`: `q · inv = 1` has no assignment
/// at `q = 0`, whatever `p` is.
pub fn emit_share<B: KcBuild>(b: &mut B, p: B::Ext, q: B::Ext) -> B::Ext {
    let one = b.ext_code(Code::One);
    let inv = b.ediv(one, q);
    b.emul(p, inv)
}

/// The commit-time out-of-domain point on a fresh sponge `t`: the group's prefix (one constant
/// run), its roots (two words each), one draw `z0` refused inside the group's `2^log_size`
/// domain; the point is `z0^(2^j)`, `j < n_stack`, from one squaring chain.
pub fn emit_commit_ood<B: KcBuild, T: Transcript<B>>(
    b: &mut B,
    t: &mut T,
    prefix: &[B::LitByte],
    roots: &[B::Cell],
    n_stack: usize,
    log_size: usize,
) -> Vec<B::Ext> {
    assert!(n_stack <= log_size, "the stack lies inside its domain");
    t.absorb_const_bytes(b, prefix);
    for root in roots.chunks(2) {
        assert_eq!(root.len(), 2, "a BLAKE3 root is two words");
        let d = b.digest_of([root[0], root[1]]);
        t.absorb_root(b, &d);
    }
    let z0 = t.sample_ext(b);
    let mut powers = Vec::with_capacity(log_size + 1);
    powers.push(z0);
    for j in 0..log_size {
        let squared = b.emul(powers[j], powers[j]);
        powers.push(squared);
    }
    let one = b.ext_code(Code::One);
    crate::chain::emit_require_out_of_domain(b, powers[log_size], one);
    powers.truncate(n_stack);
    powers
}

/// [`emit_commit_ood`] under the prover's `emit_commit_ood_transcript_labelled` scope: the
/// group's commit-time point from its prefix (its label's bytes included) and its roots.
pub fn emit_commit_ood_labelled<B: KcBuild, T: Transcript<B>>(
    b: &mut B,
    t: &mut T,
    prefix: &[B::LitByte],
    roots: &[B::Cell],
    n_stack: usize,
    log_size: usize,
) -> Vec<B::Ext> {
    b.enter("emit_commit_ood_transcript_labelled");
    let point = emit_commit_ood(b, t, prefix, roots, n_stack, log_size);
    b.leave("emit_commit_ood_transcript_labelled");
    point
}

/// A local group's transcript after its commit-time point: its answers, the local LogUp label,
/// then each table's digest (constant runs).
pub fn emit_local_absorbs<B: KcBuild, T: Transcript<B>, D: AsRef<[B::LitByte]>>(
    b: &mut B,
    t: &mut T,
    answers: &[B::Ext],
    label: &[B::LitByte],
    digests: &[D],
) {
    for answer in answers {
        t.absorb_ext(b, *answer);
    }
    t.absorb_const_bytes(b, label);
    for digest in digests {
        t.absorb_const_bytes(b, digest.as_ref());
    }
}

/// The local balance: every local tree's share ([`emit_share`]) summed in order, asserted zero.
pub fn emit_local_balance<B: KcBuild>(b: &mut B, outputs: &[(B::Ext, B::Ext)]) {
    let mut sum: Option<B::Ext> = None;
    for (p, q) in outputs {
        b.enter("local_share");
        let share = emit_share(b, *p, *q);
        sum = Some(match sum {
            None => share,
            Some(running) => b.eadd(running, share),
        });
        b.leave("local_share");
    }
    let Some(sum) = sum else {
        panic!("a local balance over no local tree");
    };
    let zero = b.ext_code(Code::Zero);
    b.assert_eq_ext(sum, zero);
}

/// A group's fork absorbs its native index: eight little-endian bytes.
pub fn absorb_fork_index<B: KcBuild, T: Transcript<B>>(
    b: &mut B,
    fork: &mut T,
    index: &[B::LitByte; 8],
) {
    fork.absorb_const_bytes(b, index);
}

/// A group's fork entry: its native index, then, for a group under local lookups, its local
/// argue's binding state.
pub fn emit_fork_entry<B: KcBuild, T: Transcript<B>>(
    b: &mut B,
    fork: &mut T,
    index: &[B::LitByte; 8],
    local_state: Option<&B::Digest>,
) {
    absorb_fork_index(b, fork, index);
    if let Some(state) = local_state {
        fork.absorb_state(b, state);
    }
}

/// A local group's plan: its stack's variables and domain, its commit-time answers' count, the
/// local argue's trees and ladder layout (the hints), its ladders, and which of the group's
/// tables are the local class's members.
pub struct LocalPlan<L> {
    pub n_stack: usize,
    pub log_size: usize,
    pub answers: usize,
    pub trees: usize,
    pub hints: Vec<Vec<crate::hint::LadderWords>>,
    pub ladders: crate::ladder::LadderPlan<L>,
    pub members: Vec<usize>,
    pub tables: usize,
}

/// A local group's leaf: its commit-time point, its local transcript's binding state (the fork
/// absorbs it), `(z, α)`, and each table's local claim (`None` off the local class).
pub struct LocalLeaf<B: KcBuild> {
    pub point: Vec<B::Ext>,
    pub state: B::Digest,
    pub z: B::Ext,
    pub alpha: B::Ext,
    pub claims: Vec<Option<crate::ladder::Claim<B::Ext>>>,
}

/// A local group's own transcript and argue (the prover's `emit_local_argue`): the commit-time
/// point from the prefix and the group's roots, the answers, the LogUp label and every table's
/// digest absorbed, `z` and `α` drawn; the local argue's words hinted from `at`, its ladders, the
/// local balance, and the transcript's binding state. `own` is fresh.
#[allow(clippy::too_many_arguments)]
pub fn emit_local_argue<B: KcBuild, T: Transcript<B>, D: AsRef<[B::LitByte]>>(
    b: &mut B,
    own: &mut T,
    at: &mut B::Cursor,
    plan: &LocalPlan<B::LitFelt>,
    prefix: &[B::LitByte],
    label: &[B::LitByte],
    digests: &[D],
    roots: &[B::Cell],
    answers: &[B::Ext],
) -> LocalLeaf<B> {
    b.enter("emit_local_argue");
    b.enter("emit_local_challenges");
    let point = emit_commit_ood_labelled(b, own, prefix, roots, plan.n_stack, plan.log_size);
    let answers = &answers[..plan.answers.min(answers.len())];
    emit_local_absorbs(b, own, answers, label, digests);
    let z = own.sample_ext(b);
    let alpha = own.sample_ext(b);
    b.leave("emit_local_challenges");
    let (outputs, gkr) = crate::hint::hint_ladders(b, at, plan.trees, &plan.hints);
    let (member_claims, _) = crate::ladder::emit_ladders(b, own, &plan.ladders, &outputs, &gkr);
    emit_local_balance(b, &outputs);
    let state = own.state_digest_wide(b);
    let mut claims: Vec<Option<crate::ladder::Claim<B::Ext>>> = alloc::vec![None; plan.tables];
    for (&t, claim) in plan.members.iter().zip(member_claims) {
        claims[t] = Some(claim);
    }
    b.leave("emit_local_argue");
    LocalLeaf {
        point,
        state,
        z,
        alpha,
        claims,
    }
}

/// A K / C group's commit-time point: a local group's (its local argue drew it), or the group's
/// own on the fresh sponge `fresh` from its prefix (its label's bytes) and domain.
pub enum CommitPoint<'a, B: KcBuild, T> {
    Local(&'a [B::Ext]),
    Own {
        fresh: T,
        prefix: &'a [B::LitByte],
        n_stack: usize,
        log_size: usize,
    },
}

/// The prover's test marks at the K / C body's stages: after the walk, after the commit-time
/// point. No instruction depends on them.
pub trait BodyProbe<B: KcBuild> {
    fn walked(&mut self, b: &B);
    fn ood_point(&mut self, b: &B);
}

/// A K / C group's walk: its tables on one class (`Plain`: each table's whole bus) or on two
/// (`Classed`: each table's global pair, then its local pair from the group's own ladders).
pub enum KcWalk<'a, B: KcBuild, U> {
    Plain {
        buses: &'a [U],
    },
    Classed {
        global: &'a [Option<(usize, U)>],
        local: crate::argue::SegmentLocal<'a, B, U>,
    },
}

/// A K / C group's body from its fork's entry on: the walk segment's layout and argue, its
/// classes, `z` and `α^p`, then its opening's plan, its root cells and its commit-time answers.
pub struct KcBody<'a, B: KcBuild, I, U> {
    pub words: crate::argue::SegmentWords,
    pub argue: crate::argue::SegmentArgue<'a, B, I>,
    pub walk: KcWalk<'a, B, U>,
    pub z: B::Ext,
    pub alpha_powers: &'a [B::Ext],
    pub opening: crate::stacked::OpeningPlan<B::LitFelt>,
    pub roots: &'a [B::Cell],
    pub answers: &'a [B::Ext],
}

/// ★ A K / C group's straight path from its fork's entry on: the walk segment on the fork, the
/// group's commit-time point, then its opening on the fork. The walk and the group's `γ`.
#[allow(clippy::type_complexity)]
pub fn emit_kc_body<
    B: KcBuild,
    T: Transcript<B>,
    I: crate::argue::TableIn<B::LitExt>,
    U: crate::argue::BusIn<B::LitExt> + Copy,
    P: crate::argue::ArgueProbe<B, U>,
    C: crate::chain::ChainProbe<B>,
    S: BodyProbe<B>,
>(
    b: &mut B,
    fork: &mut T,
    at: &mut B::Cursor,
    probes: (&mut P, &mut C, &mut S),
    body: KcBody<'_, B, I, U>,
    point: CommitPoint<'_, B, T>,
) -> (crate::argue::Walk<B::Ext>, B::Ext) {
    let (argue_probe, chain_probe, stages) = probes;
    let walk = match &body.walk {
        KcWalk::Plain { buses } => crate::argue::emit_walk_segment(
            b,
            at,
            fork,
            argue_probe,
            &body.words,
            &body.argue,
            buses,
            body.z,
            body.alpha_powers,
        ),
        KcWalk::Classed { global, local } => crate::argue::emit_walk_segment_classed(
            b,
            at,
            fork,
            argue_probe,
            &body.words,
            &body.argue,
            global,
            body.z,
            body.alpha_powers,
            local,
        ),
    };
    stages.walked(b);
    let own;
    let point: &[B::Ext] = match point {
        CommitPoint::Local(point) => point,
        CommitPoint::Own {
            mut fresh,
            prefix,
            n_stack,
            log_size,
        } => {
            own = emit_commit_ood_labelled(b, &mut fresh, prefix, body.roots, n_stack, log_size);
            &own
        }
    };
    stages.ood_point(b);
    let gamma = crate::stacked::emit_group_opening(
        b,
        fork,
        at,
        chain_probe,
        body.opening,
        body.roots,
        (point, body.answers),
        &walk.widths,
        &walk.points,
        &walk.values,
    );
    (walk, gamma)
}
