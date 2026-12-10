//! PoC closed ranges (branch `zf/poc-closedr-sound`, piece 5 C2): the join of
//! two closed ranges' leaves at level 2, where today's pair join sits
//! (`thoughts/zf/design/D-CLOSEDR-JOIN-fable.md`).
//!
//! Each range is a standard block proof under its own header (`crate::closedr`).
//! Its leaf ([`WhirBlockPlan::closed_range_program`]) verifies it whole, closes
//! its own bus and publishes the top's words, then its EDGE words: per EDGE
//! group its round-0 roots, its commit-time point and its commit-time answers,
//! the cells it opened that group against. The join verifies both leaves
//! ([`cluster_join_leg`]) and asserts their EDGE words equal, word for word:
//! the in-circuit form of `closedr::verify_pair`'s EDGE checks. Every header
//! check of `verify_pair` stays the file verifier's, which derives both leaves
//! from headers it builds itself (design §4.1).
//!
//! A leaf is bound by evaluation to `Keccak256(CLOSEDR_LEAF_BOUND_TAG ‖ id ‖ r)`
//! (its id binds its statement and header, `block_statement_bytes`); the join
//! to `Keccak256(CLOSEDR_JOIN_BOUND_TAG ‖ id₀ ‖ id₁)`.
//!
//! The join publishes `[id₀ (2), id₁ (2), state₀, state₁, output₀, output₁]`,
//! then each leaf's columns digest in range order.

use super::*;
use crate::lfm::per_table_aggregator::{LegCells, assert_words_equal};
use crate::lfm::whir_block::{EdgeWord, LeafChecks};

/// The tag a range leaf's bound statement opens with ([`leaf_bound`]).
pub const CLOSEDR_LEAF_BOUND_TAG: &[u8] = b"LAMBDAVM_CLOSEDR_LEAF_BOUND_V1";
/// The tag the range join's bound statement opens with ([`join_bound`]).
pub const CLOSEDR_JOIN_BOUND_TAG: &[u8] = b"LAMBDAVM_CLOSEDR_JOIN_BOUND_V1";

fn keccak(parts: &[&[u8]]) -> Commitment {
    use crypto::hash::platform_keccak::PlatformKeccak256 as Keccak256;
    use digest::Digest;
    let mut h = Keccak256::new();
    for part in parts {
        h.update(part);
    }
    h.finalize().into()
}

/// Range `r`'s leaf's bound statement: `Keccak256(tag ‖ id ‖ r)`.
pub(crate) fn leaf_bound(plan: &WhirBlockPlan, r: u8) -> Commitment {
    keccak(&[CLOSEDR_LEAF_BOUND_TAG, plan.id(), &[r]])
}

/// The join's bound statement: `Keccak256(tag ‖ id₀ ‖ id₁)`.
pub(crate) fn join_bound(plans: [&WhirBlockPlan; 2]) -> Commitment {
    keccak(&[CLOSEDR_JOIN_BOUND_TAG, plans[0].id(), plans[1].id()])
}

/// What a range's leaf publishes: the top's words, then its EDGE words.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RangeLayout {
    pub(crate) top: BlockLayout,
    pub(crate) edge: Vec<EdgeWord>,
}

impl RangeLayout {
    pub(crate) fn of(plan: &WhirBlockPlan) -> Self {
        Self {
            top: plan.top_layout(),
            edge: plan.edge_words(),
        }
    }

    pub(crate) fn total(&self) -> usize {
        self.top.total() + self.edge.len()
    }

    fn edge_at(&self, i: usize) -> usize {
        self.top.total() + i
    }
}

/// Which EDGE equalities the join asserts. Production asserts all
/// ([`EdgeChecks::ALL`]); the weakened sets are a test's, to show each assert
/// is the one refusing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct EdgeChecks {
    roots: bool,
    points: bool,
    answers: bool,
}

impl EdgeChecks {
    pub(crate) const ALL: Self = Self {
        roots: true,
        points: true,
        answers: true,
    };

    /// [`Self::ALL`] minus the named kind's assert — a mutation, test-only.
    #[cfg(test)]
    pub(crate) fn without(kind: EdgeWord) -> Self {
        let mut c = Self::ALL;
        match kind {
            EdgeWord::Root => c.roots = false,
            EdgeWord::Point => c.points = false,
            EdgeWord::Answer => c.answers = false,
        }
        c
    }

    /// No EDGE assert at all — a mutation, test-only.
    #[cfg(test)]
    pub(crate) const NONE: Self = Self {
        roots: false,
        points: false,
        answers: false,
    };

    fn asserts(&self, kind: EdgeWord) -> bool {
        match kind {
            EdgeWord::Root => self.roots,
            EdgeWord::Point => self.points,
            EdgeWord::Answer => self.answers,
        }
    }
}

/// Range `r`'s leaf program (the join's child) and its arena marks.
pub(crate) fn range_leaf_program(
    plan: &WhirBlockPlan,
    clock: Clock,
    checks: LeafChecks,
) -> Result<(LfmProgram, Vec<u32>), String> {
    plan.closed_range_program(clock, checks)
}

/// The join's child for a range leaf built as `build`.
pub(crate) fn range_child(layout: &RangeLayout, build: &WlfmBuild) -> WlfmChild {
    WlfmChild {
        artifacts: build.artifacts.without_columns(),
        num_public_words: layout.total(),
        cap_mux: Some(CapMux::Packed),
    }
}

/// The join over two range leaves: each verified by [`cluster_join_leg`],
/// their EDGE words asserted equal under `checks`, the publishes. Refused
/// unless both leaves are digested, close their own bus (the top's layout)
/// and publish the same EDGE word kinds in the same order.
pub(crate) fn join_program(
    children: &[WlfmChild; 2],
    layouts: &[RangeLayout; 2],
    checks: EdgeChecks,
) -> Result<LfmProgram, String> {
    finish_program(join_builder(children, layouts, checks)?)
}

fn join_builder(
    children: &[WlfmChild; 2],
    layouts: &[RangeLayout; 2],
    checks: EdgeChecks,
) -> Result<crate::lfm::builder::LfmBuilder, String> {
    for (child, layout) in children.iter().zip(layouts) {
        if layout.top.has_sum || layout.top.state_words != 2 {
            return Err("a range join takes BLAKE3 leaves that close their own bus".into());
        }
        if child.num_public_words != layout.total() {
            return Err("a range leaf's word count disagrees with its layout".into());
        }
    }
    if layouts[0].edge.is_empty() || layouts[0].edge != layouts[1].edge {
        return Err("the two ranges' EDGE words differ in count or kind".into());
    }
    let mut b = wlfm_leg_builder().with_cap_mux(CapMux::Packed);
    let mut legs = Vec::with_capacity(2);
    let mut digests = Vec::with_capacity(2);
    for child in children {
        let arena = b.declare_arena(0);
        let (leg, digest) = cluster_join_leg(&mut b, child, arena)?;
        legs.push(leg);
        digests.push(digest);
    }
    bind_ranges(&mut b, &legs, layouts, checks);
    publish_ranges(&mut b, &legs, layouts);
    for digest in &digests {
        for &cell in digest.cells() {
            b.public(cell);
        }
    }
    Ok(b)
}

/// The EDGE equalities: word `i` of range 0's EDGE words equals word `i` of
/// range 1's. No id, state or output equality (two statements, two
/// transcripts) and no bus sum (each leaf closed its own).
fn bind_ranges(
    b: &mut crate::lfm::builder::LfmBuilder,
    legs: &[LegCells],
    layouts: &[RangeLayout; 2],
    checks: EdgeChecks,
) {
    for (i, &kind) in layouts[0].edge.iter().enumerate() {
        if checks.asserts(kind) {
            assert_words_equal(
                b,
                &legs[0].publics[layouts[0].edge_at(i)],
                &legs[1].publics[layouts[1].edge_at(i)],
            );
        }
    }
}

/// `[id₀, id₁, state₀, state₁, output₀, output₁]`, each word in the form its
/// leaf published it.
fn publish_ranges(
    b: &mut crate::lfm::builder::LfmBuilder,
    legs: &[LegCells],
    layouts: &[RangeLayout; 2],
) {
    let whole = |b: &mut crate::lfm::builder::LfmBuilder, leg: &LegCells, at: usize| {
        let lanes = &leg.publics[at].lanes;
        let word = b.pack_word([lanes[0], lanes[1], lanes[2], lanes[3]]);
        b.public(word);
    };
    for (leg, layout) in legs.iter().zip(layouts) {
        for half in 0..2 {
            whole(b, leg, layout.top.id(half));
        }
    }
    for (leg, layout) in legs.iter().zip(layouts) {
        for w in 0..layout.top.state_words {
            whole(b, leg, layout.top.state(w));
        }
    }
    for (leg, layout) in legs.iter().zip(layouts) {
        for i in 0..layout.top.out_halves {
            b.public(leg.publics[layout.top.out_half(i)].lanes[0].as_cell());
        }
    }
}

/// The join's words before the digests: 4 id words, both states, both
/// outputs.
pub(crate) fn join_block_words(layouts: &[RangeLayout; 2]) -> usize {
    layouts
        .iter()
        .map(|l| 2 + l.top.state_words + l.top.out_halves)
        .sum()
}

/// A range's leaf built and proved over its base proof, bound by evaluation
/// to [`leaf_bound`]: its child, its proof and its layout. `on_host`: the
/// host's build (a test without a card).
pub(crate) fn prove_range_leaf(
    plan: &WhirBlockPlan,
    r: u8,
    base: &crate::block_whir::BlockWhirProof,
    checks: LeafChecks,
    on_host: bool,
    clock: Clock,
) -> Result<(WlfmChild, WlfmProof, RangeLayout), String> {
    let layout = RangeLayout::of(plan);
    let (program, _) = range_leaf_program(plan, clock, checks)?;
    let level = levels::build_level_bound(
        program,
        level_rounds(plan),
        on_host,
        (LevelStop::DEFAULT, 1),
        LastLevel::pinned(),
        Some(leaf_bound(plan, r)),
    )?;
    clock.mark("leaf-build-done");
    let arena = block_leaf_arena(plan, base, 0)?;
    let proof = prove_level_staged(&level, &arena, clock, "leaf")?;
    Ok((range_child(&layout, &level.build), proof, layout))
}

/// The join over two range leaves built at `format`, bound to
/// [`join_bound`].
pub(crate) fn build_range_join(
    plans: [&WhirBlockPlan; 2],
    children: &[WlfmChild; 2],
    layouts: &[RangeLayout; 2],
    format: JoinFormat,
    clock: Clock,
) -> Result<Level, String> {
    check_leaf_stop(
        format.stop,
        children.iter().map(|c| c.artifacts.sizes.len()).sum(),
    )?;
    build_join_program(
        || join_program(children, layouts, EdgeChecks::ALL),
        level_rounds(plans[0]),
        format,
        Some(join_bound(plans)),
        clock,
    )
}

/// The built join proved over the two leaves' proofs: its proof and each
/// leaf's points (the join's digests checked against each leaf's replay,
/// `prove_built_join`).
pub(crate) fn prove_range_join(
    level: &Level,
    children: &[WlfmChild; 2],
    proofs: [WlfmProof; 2],
    format: JoinFormat,
    clock: Clock,
) -> Result<(WlfmProof, LeafPoints, Option<levels::StreamedNext>), String> {
    let (proof, points, streamed) =
        prove_built_join(level, children, proofs.into(), clock, format)?;
    Ok((proof, points, streamed))
}

/// The pair file's version byte (PoC; after `LAST_FILE_MAGIC`).
pub const CLOSEDR_PAIR_FILE_VERSION: u8 = 0x90;

/// The pair's words in the wrap's statement: `[id₀, id₁, state₀, state₁,
/// output₀, output₁]` then the carried digests, and where the two states sit
/// (one run the wire carries; the rest the verifier derives).
pub(crate) fn pair_tight_words(
    plans: [&WhirBlockPlan; 2],
    digests: &[crate::lfm::LfmWord],
) -> (Vec<crate::lfm::LfmWord>, std::ops::Range<usize>) {
    use crate::lfm::whir_block::{id_words, out_halves};
    use crate::lfm::word::base_word;
    let mut words = Vec::new();
    for plan in plans {
        words.extend(id_words(plan.id()));
    }
    let state = words.len()..words.len() + 4;
    words.resize(state.end, base_word(crate::tables::types::FE::zero()));
    for plan in plans {
        words.extend(out_halves(plan.public_output()).into_iter().map(base_word));
    }
    words.extend_from_slice(digests);
    (words, state)
}

/// The wrap's proof in the tight wire under the pair's words, round-tripped
/// as `encode_wrap` does.
fn encode_pair_wrap(
    plans: [&WhirBlockPlan; 2],
    artifacts: &WlfmArtifacts,
    proof: &WlfmProof,
    digests: &[crate::lfm::LfmWord],
) -> Result<Vec<u8>, String> {
    let shape = TightShape::of(artifacts)?;
    let (words, state) = pair_tight_words(plans, digests);
    let wire = crate::lfm::wire::encode_tight(proof, &shape, &words, state.clone())?;
    let decoded = decode_tight(&wire, &shape, words, state)?;
    if crate::lfm::wire::encode(&decoded) != crate::lfm::wire::encode(proof) {
        return Err("the pair's tight proof did not round trip byte-for-byte".into());
    }
    Ok(wire)
}

/// The pair file's head: the magic, the version, the compression and wire
/// codes, both ranges' statements and the cut register file (range 0's exit,
/// range 1's entry).
pub(crate) fn pair_file_head(
    compression: ProofCompression,
    statements: [&crate::block_whir::OwnedBlockStatement; 2],
    cut: &[u32],
) -> Result<Vec<u8>, String> {
    use crate::lfm::wire::{Out, Wire};
    let mut out = Out::new(false);
    out.extend_from_slice(&LAST_FILE_MAGIC);
    out.extend_from_slice(&[
        CLOSEDR_PAIR_FILE_VERSION,
        compression.code(),
        TIGHT_WIRE_CODE,
    ]);
    for statement in statements {
        crate::lfm::levels_file::put_statement(statement, &mut out)?;
    }
    (cut.len() as u64).put(&mut out);
    for &word in cut {
        u64::from(word).put(&mut out);
    }
    Ok(out.into_bytes())
}

/// The levels above the pair's join to the wrap at `compression`, and the
/// pair file ([`pair_file_head`], the point sets, the wrap's tight proof).
#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_pair_wrap(
    plans: [&WhirBlockPlan; 2],
    layouts: &[RangeLayout; 2],
    statements: [&crate::block_whir::OwnedBlockStatement; 2],
    cut: &[u32],
    compression: ProofCompression,
    joined: (Level, WlfmProof, JoinPoints, Option<levels::StreamedNext>),
    clock: Clock,
) -> Result<Vec<u8>, String> {
    let head = pair_file_head(compression, statements, cut)?;
    let (level, proof, points, streamed) = joined;
    prove_wrap(
        WrapTop {
            words: join_block_words(layouts),
            cap_mux: Some(CapMux::Packed),
        },
        compression,
        (level, proof, points, streamed),
        clock,
        || head,
        |artifacts, proof, digests| encode_pair_wrap(plans, artifacts, proof, digests),
    )
    .map(|(file, _)| file)
}

/// The join program executed (not proved) over two proved range leaves under
/// `checks`: its public words, or the execution's refusal. A test's probe.
#[cfg(test)]
pub(crate) fn execute_range_join(
    children: &[WlfmChild; 2],
    layouts: &[RangeLayout; 2],
    proofs: &[WlfmProof; 2],
    checks: EdgeChecks,
) -> Result<Vec<(u32, crate::lfm::LfmWord)>, String> {
    let program = join_program(children, layouts, checks)?;
    let arenas = children
        .iter()
        .zip(proofs)
        .map(|(child, proof)| wlfm_leg_arena(child, proof))
        .collect::<Result<Vec<_>, _>>()?;
    crate::lfm::executor::execute(&program, &arenas)
        .map(|e| e.public_words)
        .map_err(|e| format!("{e:?}"))
}

// ------------------- J3c: the join streamed from the leaves -------------------

/// Range `r`'s leaf proved over its base proof, its leg pieces handed to
/// `sink` as its prove opens its groups (the join's lander takes them), its
/// child to `built` once its build exists, before the prove.
pub(crate) fn prove_range_leaf_in_pieces(
    plan: &WhirBlockPlan,
    r: u8,
    base: &crate::block_whir::BlockWhirProof,
    clock: Clock,
    built: impl FnOnce(&WlfmChild) -> Result<(), String>,
    sink: LeafSink<'_>,
) -> Result<(WlfmChild, WlfmProof, RangeLayout), String> {
    let layout = RangeLayout::of(plan);
    let (program, _) = range_leaf_program(plan, clock, LeafChecks::ALL)?;
    let pre = LeafPrebuild::new(
        program,
        level_rounds(plan),
        LastLevel::pinned(),
        Some(leaf_bound(plan, r)),
        clock,
    )?;
    let arena = LeafArena::Whole(block_leaf_arena(plan, base, 0)?);
    let (child, proof) = pre.prove(usize::from(r), clock, |level| {
        let child = range_child(&layout, &level.build);
        built(&child)?;
        let proof = arena.prove_in_pieces(level, &child, clock, sink)?;
        Ok((child, proof))
    })?;
    Ok((child, proof, layout))
}

/// The join built from both leaves' children before their proofs, its
/// execution streaming over their pieces from `inputs` (`BuiltJoin`: then
/// `prove_filled`, `prove_streamed`).
pub(crate) fn build_streamed_range_join(
    plans: [&WhirBlockPlan; 2],
    children: &[WlfmChild; 2],
    layouts: &[RangeLayout; 2],
    format: JoinFormat,
    clock: Clock,
    inputs: mpsc::Receiver<JoinInput>,
) -> Result<BuiltJoin, String> {
    check_leaf_stop(
        format.stop,
        children.iter().map(|c| c.artifacts.sizes.len()).sum(),
    )?;
    clock.mark("join-compile-start");
    let program =
        crate::lfm::compiler::compile(join_builder(children, layouts, EdgeChecks::ALL)?.finish());
    clock.mark("join-compile-end");
    build_early_join_program(
        children,
        program,
        level_rounds(plans[0]),
        format,
        Some(join_bound(plans)),
        clock,
        inputs,
    )
}

/// The join level a streamed join retained ([`BuiltJoin::prove_streamed`]):
/// its level and its streamed wrap, for [`prove_pair_wrap`].
pub(crate) fn take_retained(
    retained: &mut Option<JoinLevel>,
) -> Result<(Level, Option<levels::StreamedNext>), String> {
    let retained = retained.as_mut().ok_or("missing range join level")?;
    let level = retained
        .level
        .take()
        .ok_or("missing range join artifacts")?;
    Ok((*level, retained.streamed_wrap.take().map(|next| *next)))
}
