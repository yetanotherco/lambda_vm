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

/// Range `r`'s leaf's bound statement ([`crate::closedr::leaf_bound`]).
pub(crate) fn leaf_bound(plan: &WhirBlockPlan, r: u8) -> Commitment {
    crate::closedr::leaf_bound(plan.id(), r)
}

/// The join's bound statement: `Keccak256(tag ‖ id₀ ‖ id₁)`.
pub(crate) fn join_bound(plans: [&WhirBlockPlan; 2]) -> Commitment {
    join_bound_of([plans[0].id(), plans[1].id()])
}

/// [`join_bound`] from the two ranges' ids.
pub(crate) fn join_bound_of(ids: [&[u8; 32]; 2]) -> Commitment {
    keccak(&[CLOSEDR_JOIN_BOUND_TAG, ids[0], ids[1]])
}

/// What the pair's join and file take of a range: its id and its output
/// (piece 6: the coordinator holds the worker's range by these, not by its
/// plan; the file verifier derives both from the statements).
#[derive(Clone, Debug)]
pub(crate) struct RangeIdent {
    pub(crate) id: [u8; 32],
    pub(crate) output: Vec<u8>,
}

impl RangeIdent {
    pub(crate) fn of(plan: &WhirBlockPlan) -> Self {
        Self {
            id: *plan.id(),
            output: plan.public_output().to_vec(),
        }
    }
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

/// Range `r`'s leaf program (the join's child) and its arena marks: every
/// check ([`LeafChecks::ALL`], fixed), compiled for the prover (the
/// verifier's is admitted, [`verify_pair_file`]).
pub(crate) fn range_leaf_program(
    plan: &WhirBlockPlan,
    clock: Clock,
) -> Result<(LfmProgram, Vec<u32>), String> {
    plan.closed_range_program(clock, false)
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
/// host's build (a test without a card). Test only: `checks` may weaken it.
#[cfg(test)]
pub(crate) fn prove_range_leaf(
    plan: &WhirBlockPlan,
    r: u8,
    base: &crate::block_whir::BlockWhirProof,
    checks: LeafChecks,
    on_host: bool,
    clock: Clock,
) -> Result<(WlfmChild, WlfmProof, RangeLayout), String> {
    let layout = RangeLayout::of(plan);
    let (program, _) = plan.closed_range_program_with(clock, checks)?;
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
    pair_tight_words_of(
        [&RangeIdent::of(plans[0]), &RangeIdent::of(plans[1])],
        digests,
    )
}

/// [`pair_tight_words`] from the two ranges' ids and outputs.
pub(crate) fn pair_tight_words_of(
    ranges: [&RangeIdent; 2],
    digests: &[crate::lfm::LfmWord],
) -> (Vec<crate::lfm::LfmWord>, std::ops::Range<usize>) {
    use crate::lfm::whir_block::{id_words, out_halves};
    use crate::lfm::word::base_word;
    let mut words = Vec::new();
    for range in ranges {
        words.extend(id_words(&range.id));
    }
    let state = words.len()..words.len() + 4;
    words.resize(state.end, base_word(crate::tables::types::FE::zero()));
    for range in ranges {
        words.extend(out_halves(&range.output).into_iter().map(base_word));
    }
    words.extend_from_slice(digests);
    (words, state)
}

/// The wrap's proof in the tight wire under the pair's words, round-tripped
/// as `encode_wrap` does.
fn encode_pair_wrap(
    ranges: [&RangeIdent; 2],
    artifacts: &WlfmArtifacts,
    proof: &WlfmProof,
    digests: &[crate::lfm::LfmWord],
) -> Result<Vec<u8>, String> {
    let shape = TightShape::of(artifacts)?;
    let (words, state) = pair_tight_words_of(ranges, digests);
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
    prove_pair_wrap_of(
        [&RangeIdent::of(plans[0]), &RangeIdent::of(plans[1])],
        layouts,
        statements,
        cut,
        compression,
        joined,
        clock,
    )
}

/// [`prove_pair_wrap`] from the two ranges' ids and outputs.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_pair_wrap_of(
    ranges: [&RangeIdent; 2],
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
        |artifacts, proof, digests| encode_pair_wrap(ranges, artifacts, proof, digests),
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
    let (program, _) = range_leaf_program(plan, clock)?;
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
    build_streamed_range_join_of(
        (level_rounds(plans[0]), [plans[0].id(), plans[1].id()]),
        children,
        layouts,
        format,
        clock,
        inputs,
    )
}

/// [`build_streamed_range_join`] from range 0's level rounds and the two
/// ranges' ids.
pub(crate) fn build_streamed_range_join_of(
    (rounds, ids): (Option<u8>, [&[u8; 32]; 2]),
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
        rounds,
        format,
        Some(join_bound_of(ids)),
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

// ---------------------------- J4: the file verifier ----------------------------

/// What a pair file carries: both ranges' statements, the cut register file,
/// the point sets and the wrap's tight proof.
pub(crate) struct PairFile<'a> {
    pub(crate) statements: [crate::block_whir::OwnedBlockStatement; 2],
    pub(crate) cut: Vec<u32>,
    points: crate::lfm::last_level::GroupPointSets,
    wire: &'a [u8],
}

/// The register words a cut file holds at most (the block's register file).
const MAX_CUT_WORDS: usize = crate::tables::register::NUM_REGISTER_ADDRESSES;

/// Reads a pair file under `compression` ([`pair_file_head`]'s layout).
pub(crate) fn read_pair_file(
    file: &[u8],
    compression: ProofCompression,
) -> Result<PairFile<'_>, String> {
    use crate::lfm::wire::Wire;
    let body = compression_file_parts(file, compression, CLOSEDR_PAIR_FILE_VERSION)?;
    let mut r = Reader::new(body);
    let s0 = crate::lfm::levels_file::take_statement(&mut r)?;
    let s1 = crate::lfm::levels_file::take_statement(&mut r)?;
    let n = r.length(MAX_CUT_WORDS)?;
    let cut = (0..n)
        .map(|_| {
            let w = u64::get(&mut r)?;
            u32::try_from(w).map_err(|_| "a cut register word past u32".to_string())
        })
        .collect::<Result<Vec<u32>, String>>()?;
    let (points, wire) = take_group_point_sets(r.rest(), 2, 2 + levels::MAX_LEVELS - 2)?;
    Ok(PairFile {
        statements: [s0, s1],
        cut,
        points,
        wire,
    })
}

/// ★ PoC J4: a pair file verified for `elf_bytes` and `expected_output`
/// (D-CLOSEDR-JOIN-fable §4; the reviews' J4 checklists). Only the two
/// statements, the cut register file, the points and the wrap's proof come
/// from the file. The verifier builds both headers itself and runs every
/// statement check of `verify_pair` ([`crate::closedr::derive_pair_headers`]:
/// output split and caps, page caps before expansion, register files, CPU rows
/// over both, the EDGE groups' tables in order with their codes and layouts);
/// derives each range's plan and its full-check leaf under its own header on
/// this thread (the leaf admitted by the validator, EDGE tail included), each
/// leaf's columns digest at the file's points, the join over both leaves
/// (every EDGE assert), each level above it, and verifies the wrap against
/// words that are all its own: both ids, both outputs, every digest in its
/// slot (the two transcript states from the wire, compared with nothing).
pub(crate) fn verify_pair_file(
    elf_bytes: &[u8],
    expected_output: &[u8],
    file: &[u8],
    compression: ProofCompression,
) -> Result<(), String> {
    let mut lap = crate::lfm::verify_stamps::Lap::start();
    let pair = read_pair_file(file, compression)?;
    lap.stamp("pair decode");
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let options = crate::lfm::proof::block_base_options_under(&format.zf);
    let statements = [pair.statements[0].view(), pair.statements[1].view()];
    // Inside the guard (review L1): a statement on which a frame check
    // panics is refused, never a panic out of the verifier.
    levels::refuse_a_panic(|| {
        let headers = crate::closedr::derive_pair_headers(
            statements,
            &pair.cut,
            elf_bytes,
            expected_output,
            &options,
            &format,
        )
        .map_err(|e| format!("pair headers: {e:?}"))?;
        lap.stamp("pair headers");
        let on_host = true;
        let mut plans = Vec::with_capacity(2);
        let mut children = Vec::with_capacity(2);
        let mut layouts = Vec::with_capacity(2);
        let mut digests = Vec::new();
        for (r, (statement, header)) in statements.iter().zip(&headers).enumerate() {
            let points = &pair.points[r];
            let (plan, build) = crate::closedr::with_header(Some(header), || {
                let plan = levels::level_plan_measured(
                    elf_bytes, &options, &format, *statement, None, false,
                )?;
                let (program, _) = plan.closed_range_program(Clock::default(), true)?;
                let level = levels::build_level_bound(
                    program,
                    level_rounds(&plan),
                    on_host,
                    (LevelStop::DEFAULT, 1),
                    LastLevel::pinned(),
                    Some(leaf_bound(&plan, r as u8)),
                )?;
                Ok::<_, String>((plan, level.build))
            })
            .map_err(|e| format!("range {r}'s leaf: {e}"))?;
            let expanded = expand_group_points(&build.artifacts, points)?;
            digests.extend(derive_digest_words(&build.artifacts, &expanded)?);
            let layout = RangeLayout::of(&plan);
            children.push(range_child(&layout, &build));
            layouts.push(layout);
            plans.push(plan);
            lap.stamp(&format!("pair leaf {r} digest"));
        }
        let children: [WlfmChild; 2] = children.try_into().map_err(|_| "two leaves")?;
        let layouts: [RangeLayout; 2] = layouts.try_into().map_err(|_| "two layouts")?;
        let plans = [&plans[0], &plans[1]];
        let format = JoinFormat::compression(compression);
        check_leaf_stop(
            format.stop,
            children.iter().map(|c| c.artifacts.sizes.len()).sum(),
        )?;
        let mut artifacts = levels::build_level_bound(
            join_program(&children, &layouts, EdgeChecks::ALL)?,
            level_rounds(plans[0]),
            on_host,
            (format.stop, 2),
            format.last,
            Some(join_bound(plans)),
        )?
        .build
        .artifacts;
        lap.stamp("pair derive join");
        let top = WrapTop {
            words: join_block_words(&layouts),
            cap_mux: Some(CapMux::Packed),
        };
        let mut remaining = pair.points[2..].iter();
        for index in 2..=levels::MAX_LEVELS {
            if artifacts.prep != WlfmPrep::Digested {
                if remaining.next().is_some() {
                    return Err("the pair file has extra level points".into());
                }
                let (words, state) = pair_tight_words(plans, &digests);
                let proof = decode_tight(pair.wire, &TightShape::of(&artifacts)?, words, state)?;
                lap.stamp("pair decode final proof");
                verify_wlfm(&artifacts, &proof, &proof.public_words)
                    .map_err(|error| format!("the pair's wrap does not verify: {error}"))?;
                lap.stamp("pair check final proof");
                return Ok(());
            }
            let points = remaining
                .next()
                .ok_or_else(|| format!("the pair file has no points for level {index}"))?;
            let child = wrap_child(top, &artifacts, digests.len() / DIGEST_PUBLIC_WORDS);
            let expanded = expand_group_points(&artifacts, points)?;
            digests.extend(derive_digest_words(&artifacts, &expanded)?);
            drop(artifacts);
            artifacts = levels::build_level_bound(
                levels_leg_program(&child)?,
                child.artifacts.rounds,
                on_host,
                (format.stop, index + 1),
                format.last,
                child.artifacts.bound,
            )?
            .build
            .artifacts;
            lap.stamp(&format!("pair derive level {}", index + 1));
        }
        Err("the pair's chain did not reach a wrap".into())
    })
}

// ------------------ J5: a range's leaf through the levels driver ------------------

/// A closed range proved by the levels driver to its leaf (the prover range
/// set by the caller, `closedr::set_prover_range`): today's DEFAULT format
/// and production options, level 1 run beside the base's openings as
/// `cli prove` runs it, the EDGE words published, bound to the range, and
/// the run ended there. The run, the leaf's child and its layout.
pub(crate) fn prove_range_leaf_levels(
    elf: &[u8],
    input: &[u8],
) -> Result<(levels::LevelsRun, WlfmChild, RangeLayout), String> {
    prove_range_leaf_levels_hooked(elf, input, None)
}

/// [`prove_range_leaf_levels`], the leaf handed out as it proves under
/// `hooks` (piece 6: the resident pair streams it to the join).
pub(crate) fn prove_range_leaf_levels_hooked(
    elf: &[u8],
    input: &[u8],
    hooks: Option<&levels::LeafHooks<'_>>,
) -> Result<(levels::LevelsRun, WlfmChild, RangeLayout), String> {
    if crate::closedr::prover_range().is_none() {
        return Err("a range's leaf needs the prover range".into());
    }
    let format = crate::block_whir::BlockFormat::DEFAULT;
    crate::zf_format::ZfFormat::install(format.zf)?;
    crate::base_only::refuse_recursion()?;
    let run = levels::prove_block_levels_program(
        elf.into(),
        input,
        &crate::lfm::proof::block_base_options_under(&format.zf),
        &format,
        &crate::block_whir::BlockOptions::production(),
        LevelStop::DEFAULT,
        true,
        true,
        false,
        ProofCompression::Four.last(),
        false,
        hooks,
    )?;
    if run.proofs.len() != 1 || run.levels.len() != 1 {
        return Err(format!(
            "a range's run ends at its leaf, not after {} levels",
            run.proofs.len()
        ));
    }
    let layout = RangeLayout::of(&run.plan);
    let child = range_child(&layout, &run.levels[0].build);
    Ok((run, child, layout))
}
