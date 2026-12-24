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
/// run), its roots (a node's words each), one draw `z0` refused inside the group's `2^log_size`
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
    let nw = B::HASH.node_words();
    for root in roots.chunks(nw) {
        assert_eq!(root.len(), nw, "a root is its hash's words");
        let d = b.digest_of(root);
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

/// The prover's test marks at the K / C body's stages: after the ladder powers (where the
/// pre-port sequence took its routing cells), after the local argue, after the walk, after the
/// commit-time point. Each reads the builder only and returns nothing: no instruction depends on
/// them.
pub trait BodyProbe<B: KcBuild> {
    fn routed(&mut self, b: &B);
    fn local_argued(&mut self, b: &B);
    fn walked(&mut self, b: &B);
    fn ood_point(&mut self, b: &B);
}

/// A K / C group's local argue and its walk's two classes: the local argue's plan, the LogUp
/// label and the tables' digests it absorbs; each table's global pair (its class index and bus)
/// and local bus, and the local class's `α` powers.
pub struct KcLocal<'a, B: KcBuild, D, U> {
    pub plan: LocalPlan<B::LitFelt>,
    pub label: &'a [B::LitByte],
    pub digests: &'a [D],
    pub global: &'a [Option<(usize, U)>],
    pub buses: &'a [Option<U>],
    pub powers: usize,
}

/// A K / C group's walk: its tables on one class (`Plain`: each table's whole bus, the group's
/// own commit-time point), or under local lookups (`Local`: the local argue first, on the fresh
/// sponge; its point is the group's; then each table's global pair and its local pair).
pub enum KcWalk<'a, B: KcBuild, D, U> {
    Plain { buses: &'a [U] },
    Local(alloc::boxed::Box<KcLocal<'a, B, D, U>>),
}

/// A K / C group's entry: the ladder's `α` and its powers' count, the fork's native index, and
/// the group's commit prefix (its label's bytes) and domain (the commit-time point's).
pub struct KcEntry<'a, B: KcBuild> {
    pub alpha: B::Ext,
    pub ladder_len: usize,
    pub index: &'a [B::LitByte; 8],
    pub prefix: &'a [B::LitByte],
    pub n_stack: usize,
    pub log_size: usize,
}

/// A K / C group's body: its entry, the walk segment's layout and argue, its walk, `z`, then its
/// opening's plan, its root cells and its commit-time answers.
pub struct KcBody<'a, B: KcBuild, I, D, U> {
    pub entry: KcEntry<'a, B>,
    pub words: crate::argue::SegmentWords,
    pub argue: crate::argue::SegmentArgue<'a, B, I>,
    pub walk: KcWalk<'a, B, D, U>,
    pub z: B::Ext,
    pub opening: crate::stacked::OpeningPlan<B::LitFelt>,
    pub roots: &'a [B::Cell],
    pub answers: &'a [B::Ext],
}

/// ★ A K / C group's straight path: the ladder's `α` powers, the local argue on the fresh sponge
/// `fresh` (a group under local lookups), the fork's entry (its index, then the local argue's
/// state), the walk segment on the fork, the group's commit-time point (the local argue's, or its
/// own on `fresh`), then its opening on the fork. The walk and the group's `γ`.
#[allow(clippy::type_complexity)]
pub fn emit_kc_body<
    B: KcBuild,
    T: Transcript<B>,
    I: crate::argue::TableIn<B::LitExt>,
    D: AsRef<[B::LitByte]>,
    U: crate::argue::BusIn<B::LitExt> + Copy,
    P: crate::argue::ArgueProbe<B, U>,
    C: crate::chain::ChainProbe<B>,
    S: BodyProbe<B>,
>(
    b: &mut B,
    fork: &mut T,
    mut fresh: T,
    at: &mut B::Cursor,
    probes: (&mut P, &mut C, &mut S),
    body: KcBody<'_, B, I, D, U>,
) -> (crate::argue::Walk<B::Ext>, B::Ext) {
    let (argue_probe, chain_probe, stages) = probes;
    let entry = &body.entry;
    let alpha_powers = crate::poly::emit_challenge_powers(b, entry.alpha, entry.ladder_len);
    stages.routed(b);
    let leaf = match &body.walk {
        KcWalk::Plain { .. } => None,
        KcWalk::Local(local) => Some(emit_local_argue(
            b,
            &mut fresh,
            at,
            &local.plan,
            entry.prefix,
            local.label,
            local.digests,
            body.roots,
            body.answers,
        )),
    };
    stages.local_argued(b);
    emit_fork_entry(b, fork, entry.index, leaf.as_ref().map(|l| &l.state));
    let walk = match (&body.walk, &leaf) {
        (KcWalk::Plain { buses }, _) => crate::argue::emit_walk_segment(
            b,
            at,
            fork,
            argue_probe,
            &body.words,
            &body.argue,
            buses,
            body.z,
            &alpha_powers,
        ),
        (KcWalk::Local(local), Some(leaf)) => crate::argue::emit_walk_segment_classed(
            b,
            at,
            fork,
            argue_probe,
            &body.words,
            &body.argue,
            local.global,
            body.z,
            &alpha_powers,
            &crate::argue::SegmentLocal {
                claims: &leaf.claims,
                buses: local.buses,
                z: leaf.z,
                alpha: leaf.alpha,
                powers: local.powers,
            },
        ),
        (KcWalk::Local(_), None) => unreachable!("a local walk runs its local argue first"),
    };
    stages.walked(b);
    let own;
    let point: &[B::Ext] = match &leaf {
        Some(leaf) => &leaf.point,
        None => {
            own = emit_commit_ood_labelled(
                b,
                &mut fresh,
                entry.prefix,
                body.roots,
                entry.n_stack,
                entry.log_size,
            );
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
