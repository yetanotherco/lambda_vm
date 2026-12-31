//! Range-owned recursion. Each active machine proves its base groups in one
//! level-1 program. Level 2 verifies the leaves and closes the block bus.
//!
//! The verifier derives the leaves and join from the ELF, block statement
//! and canonical leaf map; under design B (`designb-v3`, the cli's default) each leaf's level 1
//! comes from the release ROM of bodies and the levels above from the pinned tier files (see
//! [`super::levels`]). Only the coordinator's shipment check can opt in
//! to committing the levels' prepared stacks on the card. Its only proof
//! check is the last level. The soundness ledger's per-proof convention applies to each proof;
//! the optional union bound over the chain counts M + 2 proofs.

use std::{sync::mpsc, time::Instant};

use super::{
    block_node::{BlockLayout, bind_and_publish},
    compiler::LfmProgram,
    executor::ArenaPiece,
    last_level::{
        BLOCK_WIRE_CODE, CLUSTER_COMPRESSION_FILE_VERSION, CLUSTER_COMPRESSION_FILE_VERSION_W,
        LAST_FILE_MAGIC, LastLevel, ProofCompression, compression_file, compression_file_parts,
        encode_wrap, put_group_point_sets, take_group_point_sets, wrap_stream_setting,
    },
    levels::{self, Level, LevelStop, Refused, is_last_level, level_rounds},
    merkle_cap::CapMux,
    proof::LfmFilled,
    whir_block::{
        BlockPartition, PartsOf, WhirBlockPlan, block_leaf_arena, finish_program,
        tight_public_words, top_claims,
    },
    wire::{Reader, TightShape, decode_tight},
    wlfm::{
        StackPlace, WlfmArtifacts, WlfmBuild, WlfmPrebuild, WlfmPrep, WlfmProof, WlfmProving,
        compress_group_points, derive_digest_words, expand_group_points, verify_wlfm,
    },
    wlfm_leg::{
        DIGEST_PUBLIC_WORDS, WlfmChild, cluster_join_leg, emit_wlfm_leg, levels_leg_program,
        wlfm_leg_arena, wlfm_leg_builder,
    },
};
use crate::{
    ProofOptions,
    block_whir::{
        BlockFormat, BlockOptions, BlockProgram, BlockStatement, OwnedBlockStatement,
        cluster::stages::Clock,
        cluster_tcp::{self, ClusterGuest, Topology},
    },
};
use multilinear::whir_commit::Commitment;

/// Maximum fan-in of the range verifier.
pub const MAX_CLUSTER_LEAVES: usize = 8;

pub(crate) type LeafOwners = (Option<LeafMap>, Vec<usize>);

/// The canonical range map. The byte at each group is that group's leaf,
/// numbered in order of first occurrence, each leaf's groups one run (the
/// bytes never decrease). A single leaf has no map.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeafMap {
    bytes: Vec<u8>,
    partition: BlockPartition,
}

impl LeafMap {
    pub fn decode(bytes: &[u8], groups: usize) -> Result<Self, String> {
        if bytes.len() != groups {
            return Err(format!(
                "leaf map length {}, expected {groups} groups",
                bytes.len()
            ));
        }
        let mut leaves: Vec<Vec<usize>> = Vec::new();
        for (group, &leaf) in bytes.iter().enumerate() {
            let leaf = usize::from(leaf);
            if leaf >= MAX_CLUSTER_LEAVES {
                return Err(format!(
                    "leaf {leaf} is past the cap of {MAX_CLUSTER_LEAVES}"
                ));
            }
            if leaf > leaves.len() {
                return Err(format!(
                    "leaf {leaf} skips leaf {} in first-group order",
                    leaves.len()
                ));
            }
            // ★ Each leaf's groups are one run, the leaves in order: the
            // block takes each owner's groups together, in range order, and
            // an owner knows its groups' labels from that order alone
            // (`whir_block::range_labels`). A map that returns to an earlier
            // leaf is no range prover's.
            if leaf + 1 < leaves.len() {
                return Err(format!(
                    "group {group} returns to leaf {leaf} after leaf {}: each leaf's groups \
                     are one run",
                    leaves.len() - 1
                ));
            }
            if leaf == leaves.len() {
                leaves.push(Vec::new());
            }
            leaves[leaf].push(group);
        }
        if leaves.len() < 2 {
            return Err("one leaf uses an empty leaf map".into());
        }
        Ok(Self {
            bytes: bytes.to_vec(),
            partition: BlockPartition::new(leaves, groups)?,
        })
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// The map's leaves: two to [`MAX_CLUSTER_LEAVES`].
    pub fn num_leaves(&self) -> usize {
        self.partition.num_leaves()
    }

    pub(crate) fn partition(&self, groups: usize) -> Result<BlockPartition, String> {
        if self.partition.num_units() != groups {
            return Err("leaf map length disagrees with the statement".into());
        }
        Ok(self.partition.clone())
    }

    /// Owner indices are private to the runner. The file numbers active owners
    /// by their first group, including when a range closes with no groups.
    pub(crate) fn from_owners(owners: &[usize], machines: usize) -> Result<LeafOwners, String> {
        if machines == 0 || machines > MAX_CLUSTER_LEAVES || owners.is_empty() {
            return Err(format!(
                "cluster needs groups and at most {MAX_CLUSTER_LEAVES} machines"
            ));
        }
        let mut order = Vec::new();
        let mut map = Vec::with_capacity(owners.len());
        for &owner in owners {
            if owner >= machines {
                return Err("group owner is outside the cluster".into());
            }
            let leaf = if let Some(leaf) = order.iter().position(|&id| id == owner) {
                leaf
            } else {
                let leaf = order.len();
                order.push(owner);
                leaf
            };
            map.push(leaf as u8);
        }
        let map = (order.len() > 1)
            .then(|| Self::decode(&map, owners.len()))
            .transpose()?;
        Ok((map, order))
    }
}

fn check_leaf_stop(stop: LevelStop, level_one_groups: usize) -> Result<(), String> {
    if is_last_level(stop, 1, level_one_groups) {
        return Err("a chain with several leaves cannot stop at level 1".into());
    }
    Ok(())
}

/// The tag a range leaf's bound statement opens with ([`cluster_bounds`]).
pub const CLUSTER_LEAF_BOUND_TAG: &[u8] = b"LAMBDAVM_CLUSTER_LEAF_BOUND_V1";
/// The tag the range join's bound statement opens with ([`cluster_bounds`]).
pub const CLUSTER_JOIN_BOUND_TAG: &[u8] = b"LAMBDAVM_CLUSTER_JOIN_BOUND_V1";

/// The statements a range plan's leaves and join are bound to under the
/// evaluation binding: leaf `k`'s is `Keccak256(CLUSTER_LEAF_BOUND_TAG ‖
/// plan id ‖ map length (u32 LE) ‖ map bytes ‖ k (u32 LE))`, the join's
/// `Keccak256(CLUSTER_JOIN_BOUND_TAG ‖ plan id ‖ map length ‖ map bytes)`.
/// A leaf's program is derived from the statement, the map and its index,
/// and its identity holds no column (`WlfmPrep::Digested`), so the identity
/// is bound to all three before its points are drawn: a map chosen after the
/// leaf proof exists, or a leaf's proof filed as another leaf of an equal
/// shape, names another statement.
pub(crate) struct ClusterBounds {
    pub(crate) leaves: Vec<Commitment>,
    pub(crate) join: Commitment,
}

/// [`ClusterBounds`] of `plan`, its map read off its partition (the canonical
/// map: each group's byte its leaf). Refused unless it has two to
/// [`MAX_CLUSTER_LEAVES`] leaves.
pub(crate) fn cluster_bounds(plan: &WhirBlockPlan) -> Result<ClusterBounds, String> {
    let partition = plan.partition();
    let leaves = partition.num_leaves();
    if !(2..=MAX_CLUSTER_LEAVES).contains(&leaves) {
        return Err(format!(
            "range bounds take two to {MAX_CLUSTER_LEAVES} leaves, not {leaves}"
        ));
    }
    let mut map = vec![0u8; partition.num_units()];
    for leaf in 0..leaves {
        for &group in partition.leaf(leaf) {
            map[group] = leaf as u8;
        }
    }
    let len = u32::try_from(map.len()).map_err(|_| "leaf map length overflows u32")?;
    let bound = |tag: &[u8], leaf: Option<u32>| range_bound(tag, plan.id(), len, &map, leaf);
    Ok(ClusterBounds {
        leaves: (0..leaves as u32)
            .map(|leaf| bound(CLUSTER_LEAF_BOUND_TAG, Some(leaf)))
            .collect(),
        join: bound(CLUSTER_JOIN_BOUND_TAG, None),
    })
}

/// One bound of [`cluster_bounds`]: [`crate::b2h::BindHash`] over the tag, the
/// block id `id` (whole: one node), the map's length and bytes, and the leaf
/// (none for the join). One node wide: 40 bytes under `blake2b-320`.
pub(crate) fn range_bound(
    tag: &[u8],
    id: &Commitment,
    len: u32,
    map: &[u8],
    leaf: Option<u32>,
) -> Commitment {
    use digest::Digest;
    let mut h = crate::b2h::BindHash::new();
    h.update(tag);
    h.update(id);
    h.update(len.to_le_bytes());
    h.update(map);
    if let Some(leaf) = leaf {
        h.update(leaf.to_le_bytes());
    }
    crate::b2h::bind_node(h)
}

#[cfg(test)]
pub(crate) fn cluster_plan(
    elf: &[u8],
    options: &ProofOptions,
    format: &BlockFormat,
    statement: BlockStatement<'_>,
    prepared: Option<&[(usize, Vec<Commitment>)]>,
    map: Option<&LeafMap>,
) -> Result<WhirBlockPlan, String> {
    cluster_plan_from(elf.into(), options, format, statement, prepared.into(), map)
}

/// [`cluster_plan`], its prepared roots from `prepared`
/// ([`super::whir_block::PreparedRootsFrom`]).
pub(crate) fn cluster_plan_from(
    program: BlockProgram<'_>,
    options: &ProofOptions,
    format: &BlockFormat,
    statement: BlockStatement<'_>,
    prepared: super::whir_block::PreparedRootsFrom<'_>,
    map: Option<&LeafMap>,
) -> Result<WhirBlockPlan, String> {
    crate::base_only::refuse_recursion()?;
    let regime = match map {
        Some(_) => super::whir_block::LabelRegime::RangeMap,
        None => super::whir_block::LabelRegime::Block,
    };
    let plan = WhirBlockPlan::derive_blake3_regime(
        program,
        options,
        format,
        statement,
        1,
        prepared,
        false,
        Some(CapMux::Packed),
        regime,
    )?;
    match map {
        Some(map) => plan.with_cluster_leaf_map(map),
        None => Ok(plan),
    }
}

pub(crate) fn leaf_child(plan: &WhirBlockPlan, build: &WlfmBuild) -> WlfmChild {
    WlfmChild {
        // The shape, never a digested leaf's columns: the join reads none.
        artifacts: build.artifacts.without_columns(),
        num_public_words: plan.child_layout().total(),
        cap_mux: Some(CapMux::Packed),
    }
}

/// The join: every leaf's whole proof, the leaves bound to one block front
/// and the bus closed over their shares, and each leaf's columns digest
/// published. ⛔ It binds no leaf's program: a leaf's identity is its shape
/// and bound statement, so a leaf proved for any other program of that shape
/// (other group labels, a weakened check) passes it. The single binding of
/// the leaf programs is the host's derivation, leaf by leaf, of each columns
/// digest from the leaf it derives itself, which the final proof's public
/// words carry (`check_range_compression`); anything that accepts this
/// join's proof must bind every leaf so.
fn join_builder(
    children: &[WlfmChild],
    layout: &BlockLayout,
    bind: impl FnOnce(
        &mut super::builder::LfmBuilder,
        &[super::per_table_aggregator::LegCells],
        &BlockLayout,
    ),
) -> Result<super::builder::LfmBuilder, String> {
    if !(2..=MAX_CLUSTER_LEAVES).contains(&children.len())
        || layout.state_words != super::whir_block::STATE_WORDS
        || !layout.has_sum
    {
        return Err("the join requires several BLAKE3 leaves with bus shares".into());
    }
    if children
        .iter()
        .any(|child| child.num_public_words != layout.total())
    {
        return Err("the join's leaf word count disagrees with the child layout".into());
    }
    let digested = joins_digested_leaves(children)?;
    let b = wlfm_leg_builder().with_cap_mux(CapMux::Packed);
    // PoC (review B2 on two cards): the join of statement-bound leaves takes witness
    // multiplicities as every level of today's chain does (`levels::levers_bound`), so it
    // reserves the sink as `wlfm_leg::child_leg_builder` does. Last option: address 0.
    let mut b = if children.iter().all(|c| c.artifacts.bound.is_some())
        && levels::level1_witness_mult_on()
    {
        b.with_witness_mult()
    } else {
        b
    };
    let mut legs = Vec::with_capacity(children.len());
    let mut digests = Vec::new();
    let mut ids = Vec::new();
    for child in children {
        let arena = b.declare_arena(0);
        if digested {
            let (leg, digest, id) = cluster_join_leg(&mut b, child, arena)?;
            legs.push(leg);
            digests.push(digest);
            ids.extend(id);
        } else {
            legs.push(emit_wlfm_leg(&mut b, child, arena)?);
        }
    }
    bind(&mut b, &legs, layout);
    // After the block's words, each leaf's columns digest in leaf order: the
    // words the range file check compares with its own derived leaves'.
    for digest in &digests {
        for &cell in digest.cells() {
            b.public(cell);
        }
    }
    // Design B change U: then each leaf's identity cells in leaf order ([`super::designb_tier`]).
    for id in &ids {
        for &cell in id.cells() {
            b.public(cell);
        }
    }
    Ok(b)
}

fn emit_join(
    children: &[WlfmChild],
    layout: &BlockLayout,
    bind: impl FnOnce(
        &mut super::builder::LfmBuilder,
        &[super::per_table_aggregator::LegCells],
        &BlockLayout,
    ),
) -> Result<LfmProgram, String> {
    finish_program(join_builder(children, layout, bind)?)
}

/// Whether the join's leaves are bound by evaluation (each
/// [`WlfmPrep::Digested`]); a join of leaves bound two ways is refused.
fn joins_digested_leaves(children: &[WlfmChild]) -> Result<bool, String> {
    let digested = children
        .first()
        .is_some_and(|c| c.artifacts.prep == WlfmPrep::Digested);
    if children
        .iter()
        .any(|c| (c.artifacts.prep == WlfmPrep::Digested) != digested)
    {
        return Err("the join's leaves are bound one way: all by evaluation or none".into());
    }
    Ok(digested)
}

/// The join's bound statement: required for leaves bound by evaluation (the
/// join then proves as `WlfmPrep::EvaluatedBound`), refused for stacked ones.
fn join_bound(
    children: &[WlfmChild],
    bound: Option<Commitment>,
) -> Result<Option<Commitment>, String> {
    match (joins_digested_leaves(children)?, bound) {
        (true, None) => {
            Err("a join over leaves bound by evaluation is bound to a statement".into())
        }
        (false, Some(_)) => Err("a join over stacked leaves is bound to no statement".into()),
        (_, bound) => Ok(bound),
    }
}

fn join_program(children: &[WlfmChild], layout: &BlockLayout) -> Result<LfmProgram, String> {
    emit_join(children, layout, |b, legs, layout| {
        bind_and_publish(b, legs, layout, true)
    })
}

/// A group-count stop reads the sum of the leaves' W-LFM group counts at
/// level 1 and the single proof's group count at each higher level.
fn join_level(
    children: &[WlfmChild],
    layout: &BlockLayout,
    stop: LevelStop,
    last: LastLevel,
    rounds: Option<u8>,
    on_host: bool,
    bound: Option<Commitment>,
) -> Result<Level, String> {
    #[cfg(test)]
    JOINS_DERIVED.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    check_leaf_stop(stop, children.iter().map(|c| c.artifacts.sizes.len()).sum())?;
    let bound = join_bound(children, bound)?;
    if on_host {
        // The verifier's join: admitted beside its build. Its emission, compile and build are
        // reported apart (the verifier's census).
        let t = Instant::now();
        let builder = join_builder(children, layout, |b, legs, layout| {
            bind_and_publish(b, legs, layout, true)
        })?;
        let emit_s = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let program = super::whir_block::finish_program_unadmitted(builder);
        let compile_s = t.elapsed().as_secs_f64();
        let instrs = program.instrs.len();
        let rows = super::wlfm::ProgramRows::of(&program).real;
        let t = Instant::now();
        let level = levels::build_level_admitting(program, rounds, (stop, 2), last, bound)?;
        super::verify_stamps::census(|| {
            format!(
                "range join derived: emit {emit_s:.3}s compile {compile_s:.3}s build + admission \
                 {:.3}s · {instrs} instrs · rows by chip {rows:?}",
                t.elapsed().as_secs_f64()
            )
        });
        return Ok(level);
    }
    levels::build_level_bound(
        join_program(children, layout)?,
        rounds,
        on_host,
        (stop, 2),
        last,
        bound,
    )
}

/// Leaf `leaf` of a plan of several leaves, bound by evaluation to its
/// statement ([`cluster_bounds`]).
#[cfg(test)]
fn build_leaf(plan: &WhirBlockPlan, leaf: usize, on_host: bool) -> Result<Level, String> {
    let bound = cluster_bounds(plan)?.leaves[leaf];
    build_leaf_program(
        plan.leaf_program(leaf)?,
        level_rounds(plan),
        on_host,
        Some(bound),
    )
}

#[cfg(test)]
fn build_leaf_program(
    program: LfmProgram,
    rounds: Option<u8>,
    on_host: bool,
    bound: Option<Commitment>,
) -> Result<Level, String> {
    levels::build_level_bound(
        program,
        rounds,
        on_host,
        (LevelStop::DEFAULT, 1),
        LastLevel::pinned(),
        bound,
    )
}

#[cfg(all(test, feature = "test-security"))]
fn prove_level(level: &Level, arena: &[Vec<super::LfmWord>]) -> Result<WlfmProof, String> {
    prove_level_staged(level, arena, Clock::default(), "leaf")
}

fn prove_level_staged(
    level: &Level,
    arena: &[Vec<super::LfmWord>],
    clock: Clock,
    stage: &str,
) -> Result<WlfmProof, String> {
    let filled =
        super::wlfm::execute_and_fill(&level.program, arena, level.build.artifacts.hasher)?;
    mark_filled_level(&filled, clock, stage);
    prove_filled_level(level, filled, clock, stage)
}

fn mark_filled_level(filled: &LfmFilled, clock: Clock, stage: &str) {
    let (execute, fill) = filled.execute_and_fill_secs();
    // The fill's parts, when this thread filled: the chips', the lean part's
    // (its lean tables', its selects' and caps').
    let (chips, lean) = super::proof::take_fill_split().unwrap_or_default();
    let (tables, selects) = super::proof::take_lean_parts().unwrap_or_default();
    clock.mark_with(
        format_args!("{stage}-fill-done"),
        format_args!(
            " execute={execute:.6} fill={fill:.6} chips={chips:.6} lean={lean:.6} tables={tables:.6} selects={selects:.6}"
        ),
    );
}

fn prove_filled_level(
    level: &Level,
    filled: LfmFilled,
    clock: Clock,
    stage: &str,
) -> Result<WlfmProof, String> {
    prove_filled_level_observed(level, filled, clock, stage, &|_| {})
}

fn prove_filled_level_observed(
    level: &Level,
    filled: LfmFilled,
    clock: Clock,
    stage: &str,
    on_group: super::wlfm::WlfmObserver<'_>,
) -> Result<WlfmProof, String> {
    clock.mark(format_args!("{stage}-prove-start"));
    let proof = super::wlfm::prove_wlfm_traces_observed(
        &level.build,
        filled,
        true,
        WlfmProving::Streamed,
        on_group,
    )?;
    if let Some(stamps) = super::wlfm::take_wlfm_stamps() {
        let pool_ready = multilinear::pinned::ready();
        let pool_requested = multilinear::pinned::stats().is_some();
        clock.mark_with(
            format_args!("{stage}-prove-end"),
            format_args!(
                " prep={:.6} phase_a={:.6} phase_b={:.6} prefix_pack={:.6} record_tables={} record_bytes={} host_tables={} host_bytes={} pool_requested={pool_requested} pool_ready={pool_ready}",
                stamps.prep, stamps.phase_a, stamps.phase_b, stamps.records_prefix_pack,
                stamps.records_tables, stamps.records_bytes, stamps.host_tables, stamps.host_bytes,
            ),
        );
    }
    Ok(proof)
}

/// Pack chip prefixes during prebuild, before the leaf or join needs them.
fn hold_prefixes_in_prebuild(pre: &mut WlfmPrebuild) -> Result<(), String> {
    if super::wlfm::chip_records() {
        pre.hold_chip_prefixes()?;
    }
    Ok(())
}

fn peak_rss_kib(clock: Clock) -> Option<u64> {
    clock.sample()?;
    std::fs::read_to_string("/proc/self/status")
        .ok()?
        .lines()
        .find_map(|line| line.strip_prefix("VmHWM:"))?
        .split_whitespace()
        .next()?
        .parse()
        .ok()
}

pub(crate) struct LeafPrebuild {
    program: LfmProgram,
    pre: WlfmPrebuild,
}

impl LeafPrebuild {
    /// Tests' own leaf programs; a range leaf is prepared by [`prepare_range_leaf`].
    #[cfg(test)]
    fn new(
        program: LfmProgram,
        rounds: Option<u8>,
        last: LastLevel,
        bound: Option<Commitment>,
        clock: Clock,
    ) -> Result<Self, String> {
        let mut pre =
            levels::prepare_level_program(&program, rounds, (LevelStop::DEFAULT, 1), last, bound)?;
        hold_prefixes_in_prebuild(&mut pre)?;
        clock.mark("leaf-prebuild-done");
        Ok(Self { program, pre })
    }

    fn prove<T>(
        self,
        leaf: usize,
        clock: Clock,
        prove: impl FnOnce(&Level) -> Result<T, String>,
    ) -> Result<T, String> {
        let ((result, host, stacks), card) = levels::with_range_leaf_memory(leaf, clock, || {
            let build = levels::commit_level_staged(self.pre, 1, clock)?;
            clock.mark("leaf-build-done");
            let mut level = Level {
                program: self.program,
                build,
            };
            let result = prove(&level);
            let (host, stacks) = if clock.sample().is_some() {
                let start = Instant::now();
                level.build.release_prepared_stacks();
                let stacks = start.elapsed().as_secs_f64();
                let start = Instant::now();
                drop(level);
                (start.elapsed().as_secs_f64(), stacks)
            } else {
                drop(level);
                (0.0, 0.0)
            };
            Ok((result, host, stacks))
        })?;
        let rss = peak_rss_kib(clock);
        clock.mark_with(
            "leaf-level-dropped",
            format_args!(" host={host:.6} prepared_stacks={stacks:.6} card_scope={card:.6} peak_rss_kib={rss:?}"),
        );
        result
    }
}

pub(crate) enum LeafArena {
    Whole(Vec<Vec<super::LfmWord>>),
    Streamed(Box<LfmFilled>),
}

impl LeafArena {
    /// Proves the leaf, handing `sink` the join's leg arena over this leaf in
    /// pieces as the prove opens its groups: the front (index 0) once its
    /// roots and answers exist, then group `g`'s words (index `g + 1`). The
    /// same words as the leg arena of the proof ([`wlfm_leg_arena`]), and the
    /// same proof.
    fn prove_in_pieces(
        self,
        level: &Level,
        child: &WlfmChild,
        clock: Clock,
        sink: LeafSink<'_>,
    ) -> Result<WlfmProof, String> {
        let filled = match self {
            Self::Whole(arena) => {
                let filled = super::wlfm::execute_and_fill(
                    &level.program,
                    &arena,
                    level.build.artifacts.hasher,
                )?;
                mark_filled_level(&filled, clock, "leaf");
                filled
            }
            Self::Streamed(filled) => *filled,
        };
        let public = filled.public_words().to_vec();
        let front_sent = std::sync::atomic::AtomicBool::new(false);
        let failed: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
        let observe = |opened: stark::multilinear_block::GroupOpened<'_, _, _>| {
            let pieces = (|| -> Result<Vec<(usize, Vec<super::LfmWord>)>, String> {
                let mut out = Vec::with_capacity(2);
                if !front_sent.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    let front = super::wlfm_leg::wlfm_leg_front(
                        child,
                        &public,
                        opened.roots,
                        opened.commit_ood,
                    )?;
                    out.push((0, front));
                }
                let argue = opened.argue.ok_or("the leaf argues batched")?;
                let words = super::wlfm_leg::wlfm_leg_group(
                    child,
                    opened.group,
                    argue,
                    opened.opening,
                    opened.prepared,
                )?;
                out.push((opened.group + 1, words));
                Ok(out)
            })();
            match pieces {
                Ok(pieces) => {
                    for (index, words) in pieces {
                        sink(index, words);
                    }
                }
                Err(e) => {
                    let mut failed = failed.lock().unwrap_or_else(|e| e.into_inner());
                    failed.get_or_insert(e);
                }
            }
        };
        let proof = prove_filled_level_observed(level, filled, clock, "leaf", &observe)?;
        if let Some(e) = failed.into_inner().unwrap_or_else(|e| e.into_inner()) {
            return Err(format!("the leaf's leg pieces: {e}"));
        }
        Ok(proof)
    }
}

type LeafSink<'a> = &'a (dyn Fn(usize, Vec<super::LfmWord>) + Sync);

fn prepare_admitted<T, B: Send>(
    program: &LfmProgram,
    at: (Option<u8>, usize, JoinFormat, Option<Commitment>),
    clock: Clock,
    finish_build: impl FnOnce(WlfmPrebuild) -> Result<B, String> + Send,
    execute: impl FnOnce() -> Result<T, String>,
) -> Result<(B, T), String> {
    let (rounds, index, format, bound) = at;
    let stage = if index == 1 { "leaf" } else { "join" };
    // The level's canonical tier chosen here, before the fill below reads it on another thread: a
    // refused choice (design B change U: a range join no range-file entry covers) is then this
    // call's error, not a fill left waiting for a choice that never comes.
    levels::publish_canon_tier(program, rounds, (format.stop, index), format.last, bound)?;
    std::thread::scope(|scope| {
        let prebuild = scope.spawn(move || {
            let validator = levels::spawn_validation(scope, program);
            let pre = levels::prepare_level_program(
                program,
                rounds,
                (format.stop, index),
                format.last,
                bound,
            )
            .and_then(|mut pre| {
                hold_prefixes_in_prebuild(&mut pre)?;
                Ok(pre)
            });
            if pre.is_ok() {
                clock.mark(format_args!("{stage}-prebuild-done"));
            }
            levels::joined_validation(validator)?;
            clock.mark(format_args!("{stage}-validate-done"));
            finish_build(pre?)
        });
        let witness = execute();
        let pre = prebuild
            .join()
            .map_err(|_| format!("{stage} prebuild panicked"))??;
        Ok((pre, witness?))
    })
}

#[cfg(not(feature = "blake2b-320"))]
/// PoC (design B piece 5 on two cards, deferred): range leaf `leaf` compiled in emission order
/// under the census, and the census marks of its walk (its page order is derived from them).
fn range_leaf_program_deferred(
    plan: &WhirBlockPlan,
    leaf: usize,
    clock: Clock,
) -> Result<(LfmProgram, Vec<u32>, super::compiler::CensusMarks), String> {
    use super::builder::census_hook as hook;
    use super::whir_block::{DEFER_LEAF_PAGING, LEAF_CENSUS};
    hook::ON.with(|o| o.set(true));
    hook::N.with(|n| n.set(0));
    hook::MARKS.with(|m| m.borrow_mut().clear());
    DEFER_LEAF_PAGING.with(|d| d.set(true));
    LEAF_CENSUS.with(|c| c.borrow_mut().take());
    let made = range_leaf_program(plan, leaf, clock);
    DEFER_LEAF_PAGING.with(|d| d.set(false));
    hook::ON.with(|o| o.set(false));
    hook::MARKS.with(|m| m.borrow_mut().clear());
    let census = LEAF_CENSUS.with(|c| c.borrow_mut().take());
    let (program, marks) = made?;
    let census = census.ok_or("the leaf walk recorded no census")?;
    Ok((program, marks, census))
}

/// Design B release key (test only): range leaf `leaf` in emission order and its census scopes,
/// as the two-card prover and verifier page it ([`range_leaf_program_deferred`]).
#[cfg(all(test, not(feature = "blake2b-320")))]
pub(crate) fn range_leaf_census(
    plan: &WhirBlockPlan,
    leaf: usize,
) -> Result<(LfmProgram, super::compiler::CensusMarks), String> {
    let (program, _, census) = range_leaf_program_deferred(plan, leaf, Clock::default())?;
    Ok((program, census))
}

/// Design B release key (test only): a range file's leaf map, read from its last-level bytes.
#[cfg(test)]
pub(crate) fn range_file_map(
    groups: usize,
    last_level: &[u8],
    compression: ProofCompression,
) -> Result<LeafMap, String> {
    let body = compression_file_parts(last_level, compression, CLUSTER_COMPRESSION_FILE_VERSION)?;
    let mut body = Reader::new(body);
    let size = body.length(groups)?;
    LeafMap::decode(body.take(size)?, groups)
}

#[cfg(not(feature = "blake2b-320"))]
/// PoC: wait for the paged program the prebuild thread derives.
fn wait_paged(
    slot: &std::sync::OnceLock<Result<LfmProgram, String>>,
) -> Result<&LfmProgram, String> {
    loop {
        if let Some(made) = slot.get() {
            return made.as_ref().map_err(|e| e.clone());
        }
        std::thread::sleep(std::time::Duration::from_micros(200));
    }
}

/// What a range leaf's program reads: its arena's pieces as they land (the TCP prover's), or its
/// whole arena (the one-process prover's).
pub(crate) enum LeafInput<I> {
    Pieces(I),
    Whole(Vec<super::LfmWord>),
}

impl<I: Iterator<Item = Result<(usize, Vec<super::LfmWord>), String>>> LeafInput<I> {
    /// The whole arena instead of pieces, when the leaf has more than a streamed execution lands.
    fn whole_over(self, marks: &[u32], clock: Clock) -> Result<Self, String> {
        match self {
            Self::Pieces(pieces) if marks.len() > levels::MAX_STREAM_PIECES => {
                clock.mark_with(
                    "leaf-stream-fallback",
                    format_args!(" pieces={}", marks.len()),
                );
                let mut words = Vec::new();
                for piece in pieces {
                    words.extend(piece?.1);
                }
                Ok(Self::Whole(words))
            }
            input => Ok(input),
        }
    }
}

/// Range leaf `leaf` prepared and filled. PoC (design B piece 5 on two cards): the leaf is
/// compiled in emission order and executed at once; its page order and paged program are made
/// beside the execution, on the prebuild's thread, which then prepares the paged program; the
/// records are gathered by the order and the trace filled from the paged program.
pub(crate) fn prepare_range_leaf(
    plan: &WhirBlockPlan,
    leaf: usize,
    clock: Clock,
    input: LeafInput<impl Iterator<Item = Result<(usize, Vec<super::LfmWord>), String>>>,
) -> Result<(LeafPrebuild, LeafArena), String> {
    // A BLAKE2b-320 build pages no leaf: the earlier preparation, emission order.
    #[cfg(feature = "blake2b-320")]
    return prepare_range_leaf_undeferred(plan, leaf, clock, input);
    // Layout v3: the leaf's cuts made beside its emission and handed to its page order.
    #[cfg(not(feature = "blake2b-320"))]
    std::thread::scope(|scope| {
        let cuts = scope.spawn(move || {
            super::designb_host::v3_range_cuts(plan, leaf, super::designb_host::PagedBy::Prover)
        });
        let cuts = move || {
            cuts.join()
                .map_err(|_| format!("range leaf {leaf}: the cut thread stopped: refused"))?
        };
        prepare_range_leaf_paged(plan, leaf, clock, input, cuts)
    })
}

/// [`prepare_range_leaf`], paged (design B) by the cuts `cuts` waits for (layout v3).
#[cfg(not(feature = "blake2b-320"))]
fn prepare_range_leaf_paged(
    plan: &WhirBlockPlan,
    leaf: usize,
    clock: Clock,
    input: LeafInput<impl Iterator<Item = Result<(usize, Vec<super::LfmWord>), String>>>,
    cuts: impl FnOnce() -> Result<Option<super::designb_host::V3Cuts>, String> + Send,
) -> Result<(LeafPrebuild, LeafArena), String> {
    let (program, marks, census) = range_leaf_program_deferred(plan, leaf, clock)?;
    let rounds = level_rounds(plan);
    let format = JoinFormat::leaf();
    let bound = range_leaf_bound(plan, leaf)?;
    let paged: std::sync::OnceLock<Result<LfmProgram, String>> = std::sync::OnceLock::new();
    let (pre, arena) = std::thread::scope(|scope| -> Result<(WlfmPrebuild, LeafArena), String> {
        let program = &program;
        let paged = &paged;
        let census = &census;
        let prebuild = scope.spawn(move || -> Result<WlfmPrebuild, String> {
            let t = Instant::now();
            let made = cuts()
                .and_then(|cuts| page_range_leaf(program, leaf, census, cuts))
                .and_then(|p| {
                    // The canonical tier published before the fill may read the paged
                    // program's shape (it starts once `paged` is set).
                    levels::publish_canon_tier(&p, rounds, (format.stop, 1), format.last, bound)?;
                    Ok(p)
                });
            let secs = t.elapsed().as_secs_f64();
            let _ = paged.set(made);
            clock.mark("leaf-paged-done");
            eprintln!("PAGED LEAF {leaf}: order + paged copy {secs:.3}s beside the execution");
            let paged_program = wait_paged(paged)?;
            let validator = levels::spawn_validation(scope, paged_program);
            let pre = levels::prepare_level_program(
                paged_program,
                rounds,
                (format.stop, 1),
                format.last,
                bound,
            )
            .and_then(|mut pre| {
                hold_prefixes_in_prebuild(&mut pre)?;
                Ok(pre)
            });
            if pre.is_ok() {
                clock.mark("leaf-prebuild-done");
            }
            levels::joined_validation(validator)?;
            clock.mark("leaf-validate-done");
            pre
        });
        let witness = fill_range_leaf_deferred(program, paged, &marks, clock, input);
        let pre = prebuild
            .join()
            .map_err(|_| "leaf prebuild panicked".to_string())??;
        Ok((pre, witness?))
    })?;
    let program = paged
        .into_inner()
        .ok_or_else(|| "no paged leaf program".to_string())??;
    Ok((LeafPrebuild { program, pre }, arena))
}

/// The earlier (undeferred) range leaf preparation (a BLAKE2b-320 build's).
#[cfg_attr(not(feature = "blake2b-320"), allow(dead_code))]
fn prepare_range_leaf_undeferred(
    plan: &WhirBlockPlan,
    leaf: usize,
    clock: Clock,
    input: LeafInput<impl Iterator<Item = Result<(usize, Vec<super::LfmWord>), String>>>,
) -> Result<(LeafPrebuild, LeafArena), String> {
    let (program, marks) = range_leaf_program_paged(plan, leaf, clock, true)?;
    let (pre, arena) = prepare_admitted(
        &program,
        (
            level_rounds(plan),
            1,
            JoinFormat::leaf(),
            range_leaf_bound(plan, leaf)?,
        ),
        clock,
        Ok,
        || fill_range_leaf(&program, &marks, clock, input),
    )?;
    Ok((LeafPrebuild { program, pre }, arena))
}

/// A range leaf's bound statement: a leaf of several is bound by evaluation
/// to its own ([`cluster_bounds`]); the closed program of a one-owner plan
/// keeps the prepared binding.
fn range_leaf_bound(plan: &WhirBlockPlan, leaf: usize) -> Result<Option<Commitment>, String> {
    if plan.partition().num_leaves() == 1 {
        return Ok(None);
    }
    Ok(Some(cluster_bounds(plan)?.leaves[leaf]))
}

/// PoC (design B piece 5 on two cards): range leaf `leaf`'s program PAGED as the one-card level 1
/// is: its walk records the census scopes, its rows are taken through the page order. `keep`:
/// hold the order for the records gather (the prover).
pub(crate) fn range_leaf_program_paged(
    plan: &WhirBlockPlan,
    leaf: usize,
    clock: Clock,
    keep: bool,
) -> Result<(LfmProgram, Vec<u32>), String> {
    use super::builder::census_hook as hook;
    hook::ON.with(|o| o.set(true));
    hook::N.with(|n| n.set(0));
    hook::MARKS.with(|m| m.borrow_mut().clear());
    let t = Instant::now();
    // The leaf's compile pages it (`whir_block::finish_leaf_program`): the order beside its
    // row pass, its join in page order, the order kept for the records gather.
    let mut made = range_leaf_program(plan, leaf, clock);
    hook::ON.with(|o| o.set(false));
    hook::MARKS.with(|m| m.borrow_mut().clear());
    if !keep && let Ok((program, _)) = &mut made {
        program.page = None;
    }
    eprintln!(
        "PAGED LEAF {leaf}: program (walk + paged compile) {:.3}s (keep {keep})",
        t.elapsed().as_secs_f64()
    );
    made
}

/// Range leaf `leaf`'s program in emission order, paged (design B) by its census scopes and, under
/// layout v3, its cuts: the one page order of a range leaf, the prover's and the verifier's.
#[cfg(not(feature = "blake2b-320"))]
fn page_range_leaf(
    program: &LfmProgram,
    leaf: usize,
    census: &super::compiler::CensusMarks,
    cuts: Option<super::designb_host::V3Cuts>,
) -> Result<LfmProgram, String> {
    super::designb_host::order_fast(&program.instrs, census, program.num_addrs, cuts)
        .map(|order| super::designb_host::paged_copy(program, order))
        .map_err(|e| format!("paged range leaf {leaf}: {e}"))
}

/// Range leaf `leaf`'s level from its whole program, every body emitted, paged as the prover pages it.
#[cfg(not(feature = "blake2b-320"))]
fn paged_leaf_level(plan: &WhirBlockPlan, leaf: usize, bound: Commitment) -> Result<Level, String> {
    let (program, _, census) = range_leaf_program_deferred(plan, leaf, Clock::default())?;
    let cuts =
        super::designb_host::v3_range_cuts(plan, leaf, super::designb_host::PagedBy::Verifier)?;
    let mut program = page_range_leaf(&program, leaf, &census, cuts)?;
    program.page = None;
    super::validator::validate(&program).map_err(|e| format!("not admissible: {e:?}"))?;
    levels::build_level_bound(
        program,
        level_rounds(plan),
        true,
        (LevelStop::DEFAULT, 1),
        LastLevel::pinned(),
        Some(bound),
    )
}

#[cfg(not(feature = "blake2b-320"))]
/// PoC: range leaf `leaf`'s columns digest at `points` from its WHOLE program, paged as the
/// prover pages it ([`range_leaf_program_paged`]).
fn paged_leaf_digest(
    plan: &WhirBlockPlan,
    leaf: usize,
    bound: Commitment,
    points: &[Vec<crate::tables::types::FEE>],
) -> Result<Vec<super::LfmWord>, String> {
    let t = Instant::now();
    let level = paged_leaf_level(plan, leaf, bound)?;
    let words = super::wlfm::derive_digest_words(&level.build.artifacts, points);
    eprintln!(
        "PAGED LEAF {leaf} VERIFY: whole paged leaf derived in {:.3}s",
        t.elapsed().as_secs_f64()
    );
    words
}

/// Design B on two cards: range leaf `leaf`'s columns digest from the release key
/// ([`super::designb_host::verify`]), as level 1's on one card: the leaf's schedule, its memory
/// premises, the key's bodies laid out as the prover pages the leaf, each digested table at its
/// point. `None` when no key is given.
#[cfg(not(feature = "blake2b-320"))]
fn range_leaf_from_keyed(
    plan: &WhirBlockPlan,
    key: &super::designb_host::verify::ReleaseKey,
    leaf: usize,
    keyed: &levels::KeyedShape<'_>,
) -> Result<Vec<super::LfmWord>, String> {
    use super::designb_host::verify;
    let levels::KeyedShape {
        build,
        points,
        tables,
        rows,
        sched,
        sched_s,
    } = keyed;
    let artifacts = &build.artifacts;
    let t = Instant::now();
    verify::check_premises(key, sched)?;
    let (values, st) = verify::level1_values(
        plan,
        key,
        sched,
        artifacts,
        rows,
        plan.closed_block_builder().b3_lean(),
        tables,
        points,
    )?;
    // The gates' full check ([`super::designb_host::full_check`]), as level 1's on one card: the
    // digested columns against the leaf's whole paged program.
    if super::designb_host::full_check() {
        let whole = paged_leaf_level(plan, leaf, cluster_bounds(plan)?.leaves[leaf])?;
        let name = format!("range leaf {leaf}");
        levels::cross_check_tables(&name, &whole.build.artifacts, tables, points, &values)?;
    }
    let words = super::wlfm::digest_of_values(artifacts, tables, points, &values)?;
    eprintln!(
        "DBV LEAF {leaf} VERIFY: range leaf from the release key in {:.3}s (schedule \
         {sched_s:.3}s over {} leaves; runs {:.3}s (checks {:.3}s) layout {:.3}s paged tables \
         {:.3}s B3L {:.3}s fixed {:.3}s)",
        sched_s + t.elapsed().as_secs_f64(),
        sched.leaves,
        st.runs,
        st.checks,
        st.layout,
        st.paged,
        st.b3l,
        st.fixed
    );
    Ok(words)
}

/// Tests: range leaf `leaf`'s instructions as the two-card prover pages them, its address count and
/// its census marks.
#[cfg(test)]
#[cfg(not(feature = "blake2b-320"))]
pub(crate) fn range_leaf_source(
    plan: &WhirBlockPlan,
    leaf: usize,
) -> Result<(Vec<super::instr::Instr>, u64, super::compiler::CensusMarks), String> {
    let (mut program, _, census) = range_leaf_program_deferred(plan, leaf, Clock::default())?;
    let (instrs, num_addrs) = (std::mem::take(&mut program.instrs), program.num_addrs);
    std::thread::spawn(move || drop(program));
    Ok((instrs, num_addrs, census))
}

fn range_leaf_program(
    plan: &WhirBlockPlan,
    leaf: usize,
    clock: Clock,
) -> Result<(LfmProgram, Vec<u32>), String> {
    let (program, marks) = if plan.partition().num_leaves() == 1 {
        plan.closed_block_program_for_leaf(clock, true, false)?
    } else {
        plan.leaf_program_for_prover(leaf, clock, false)?
    };
    #[cfg(test)]
    let program = if cluster_tcp::fault_is("invalid-leaf-program") {
        let mut program = program;
        let count = program
            .instrs
            .iter_mut()
            .find_map(|instr| match instr {
                super::instr::Instr::Const { mult, .. } => Some(mult),
                _ => None,
            })
            .expect("leaf constant");
        *count += 1;
        program
    } else {
        program
    };
    Ok((program, marks))
}

/// How the cluster's leaf and join stream their pieces: as the one-machine
/// driver does ([`levels::fill_parts`], [`levels::waves_in_order`]).
fn stream_opts() -> levels::StreamOpts {
    levels::StreamOpts {
        fill_parts: levels::fill_parts(),
        in_order: levels::waves_in_order(),
        paged: false,
    }
}

fn fill_range_leaf(
    program: &LfmProgram,
    marks: &[u32],
    clock: Clock,
    input: LeafInput<impl Iterator<Item = Result<(usize, Vec<super::LfmWord>), String>>>,
) -> Result<LeafArena, String> {
    let mut pieces = match input.whole_over(marks, clock)? {
        LeafInput::Whole(words) => return Ok(LeafArena::Whole(vec![words])),
        LeafInput::Pieces(pieces) => pieces,
    };
    let (filled, times) = levels::stream_level_over_arenas(
        program,
        levels::arena_pieces_from_marks(marks)?,
        program.hasher(crate::hash_pin::LEVELS_HASH_SOCKET),
        &mut pieces,
        Instant::now(),
        levels::StreamOpts {
            paged: true,
            ..stream_opts()
        },
        |piece| clock.mark(format_args!("leaf-piece-landed-{piece}")),
    )?;
    clock.mark("leaf-stream-filled");
    if let Some(extra) = pieces.next() {
        extra?;
        return Err("extra leaf arena piece".into());
    }
    clock.mark_with(
        "leaf-stream-done",
        format_args!(
            " pieces={} setup={:.6} first={:.6} last={:.6} execute_end={:.6} fill={:.6}",
            times.pieces, times.setup, times.first, times.last, times.executed, times.fill
        ),
    );
    mark_filled_level(&filled, clock, "leaf");
    Ok(LeafArena::Streamed(Box::new(filled)))
}

#[cfg(not(feature = "blake2b-320"))]
/// [`fill_range_leaf`] executing `program` (emission order) and filling from the paged
/// program the prebuild thread makes ([`prepare_range_leaf`]).
fn fill_range_leaf_deferred(
    program: &LfmProgram,
    paged: &std::sync::OnceLock<Result<LfmProgram, String>>,
    marks: &[u32],
    clock: Clock,
    input: LeafInput<impl Iterator<Item = Result<(usize, Vec<super::LfmWord>), String>>>,
) -> Result<LeafArena, String> {
    let mut pieces = match input.whole_over(marks, clock)? {
        LeafInput::Whole(words) => {
            let filled = levels::execute_level_filled_by(
                program,
                || wait_paged(paged),
                &[words],
                program.hasher(crate::hash_pin::LEVELS_HASH_SOCKET),
            )?;
            mark_filled_level(&filled, clock, "leaf");
            return Ok(LeafArena::Streamed(Box::new(filled)));
        }
        LeafInput::Pieces(pieces) => pieces,
    };
    let (filled, times) = levels::stream_level_over_arenas_filled_by(
        program,
        || wait_paged(paged),
        levels::arena_pieces_from_marks(marks)?,
        program.hasher(crate::hash_pin::LEVELS_HASH_SOCKET),
        &mut pieces,
        Instant::now(),
        levels::StreamOpts {
            paged: true,
            ..stream_opts()
        },
        |piece| clock.mark(format_args!("leaf-piece-landed-{piece}")),
    )?;
    clock.mark("leaf-stream-filled");
    if let Some(extra) = pieces.next() {
        extra?;
        return Err("extra leaf arena piece".into());
    }
    clock.mark_with(
        "leaf-stream-done",
        format_args!(
            " pieces={} setup={:.6} first={:.6} last={:.6} execute_end={:.6} fill={:.6}",
            times.pieces, times.setup, times.first, times.last, times.executed, times.fill
        ),
    );
    mark_filled_level(&filled, clock, "leaf");
    Ok(LeafArena::Streamed(Box::new(filled)))
}

#[cfg(all(test, feature = "test-security"))]
pub(crate) fn prove_leaf(
    plan: &WhirBlockPlan,
    leaf: usize,
    arena: &[Vec<super::LfmWord>],
) -> Result<(WlfmChild, WlfmProof), String> {
    prove_leaf_staged(plan, leaf, arena.to_vec(), Clock::default(), &|_, _| {})
}

/// Range leaf `leaf` proved over its whole arena by this process, through the TCP prover's own
/// preparation ([`prepare_range_leaf`]): the verifier takes the paged leaf only. Its leg's pieces
/// go to `sink` as they open.
pub(crate) fn prove_leaf_staged(
    plan: &WhirBlockPlan,
    leaf: usize,
    arena: Vec<Vec<super::LfmWord>>,
    clock: Clock,
    sink: LeafSink<'_>,
) -> Result<(WlfmChild, WlfmProof), String> {
    let [words]: [Vec<super::LfmWord>; 1] = arena
        .try_into()
        .map_err(|_| "a range leaf reads one arena".to_string())?;
    let input: LeafInput<std::iter::Empty<_>> = LeafInput::Whole(words);
    let (pre, arena) = prepare_range_leaf(plan, leaf, clock, input)?;
    prove_leaf_with_artifacts(plan, leaf, pre, arena, clock, |_| Ok(()), sink)
}

#[cfg(all(test, feature = "test-security"))]
pub(crate) fn prove_prebuilt_leaf(
    plan: &WhirBlockPlan,
    leaf: usize,
    pre: LeafPrebuild,
    arena: &[Vec<super::LfmWord>],
    clock: Clock,
) -> Result<(WlfmChild, WlfmProof), String> {
    pre.prove(leaf, clock, |level| {
        Ok((
            leaf_child(plan, &level.build),
            prove_level_staged(level, arena, clock, "leaf")?,
        ))
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_leaf_with_artifacts(
    plan: &WhirBlockPlan,
    leaf: usize,
    pre: LeafPrebuild,
    arena: LeafArena,
    clock: Clock,
    built: impl FnOnce(&WlfmChild) -> Result<(), String>,
    pieces: LeafSink<'_>,
) -> Result<(WlfmChild, WlfmProof), String> {
    let proved = pre.prove(leaf, clock, |level| {
        let child = leaf_child(plan, &level.build);
        built(&child)?;
        let proof = arena.prove_in_pieces(level, &child, clock, pieces)?;
        Ok((child, proof))
    })?;
    // Layout v3: no leaf's proof is done before its program passed the full leaf check.
    #[cfg(not(feature = "blake2b-320"))]
    super::designb_host::join_v3_checks()?;
    Ok(proved)
}

#[cfg(test)]
pub(crate) fn prebuild_weakened_leaf(
    plan: &WhirBlockPlan,
    leaf: usize,
    clock: Clock,
) -> Result<LeafPrebuild, String> {
    use super::whir_block::{LeafChecks, leaf_program_with};
    let program = leaf_program_with(
        plan,
        leaf,
        LeafChecks {
            opening: false,
            ..LeafChecks::ALL
        },
    )?;
    LeafPrebuild::new(
        program,
        level_rounds(plan),
        LastLevel::pinned(),
        Some(cluster_bounds(plan)?.leaves[leaf]),
        clock,
    )
}

/// Each leaf's group points in leaf order: what a range file carries
/// (`last_level::CLUSTER_COMPRESSION_FILE_VERSION`). Empty for stacked leaves.
pub(crate) type LeafPoints = Vec<Vec<Vec<crate::tables::types::FEE>>>;

/// A level's chain stop and last-level format.
#[derive(Clone, Copy)]
pub(crate) struct JoinFormat {
    stop: LevelStop,
    last: LastLevel,
    /// The block's final level (compression 1): its phase B runs serial
    /// ([`super::wlfm::WlfmBuild::serial_phase_b`]).
    final_join: bool,
}

impl JoinFormat {
    /// A range leaf's: every level's stop, the pinned last level.
    pub(crate) fn leaf() -> Self {
        Self {
            stop: LevelStop::DEFAULT,
            last: LastLevel::pinned(),
            final_join: false,
        }
    }

    /// A join's, under the published compression profile.
    pub(crate) fn compression(compression: ProofCompression) -> Self {
        Self {
            stop: compression.stop(),
            last: compression.last(),
            final_join: compression == ProofCompression::One,
        }
    }

    /// Marks a join's build with this format's phase-B rule. Every join
    /// build goes through here: the one-machine join
    /// ([`build_join_program`]) and the cluster coordinator's early join
    /// ([`build_early_join`]), so the pair's compression-1 join proves its
    /// phase B serially as the one-card join does. Moves no byte.
    pub(crate) fn mark_build(self, build: &mut super::wlfm::WlfmBuild, clock: Clock) {
        build.serial_phase_b = self.final_join;
        if self.final_join {
            clock.mark("join-phase-b-serial");
        }
    }
}

/// A range file's plan, its leaf map's bounds and its leaves' point sets,
/// as `check_range_compression` reads them (tests: the leaves in pieces
/// against their whole builds).
#[cfg(all(test, feature = "test-security"))]
fn range_file_leaves(
    elf: &[u8],
    bytes: &[u8],
    level: ProofCompression,
) -> (WhirBlockPlan, ClusterBounds, LeafPoints) {
    use crate::lfm::levels_file::BlockLevelsFile;
    let (level, file) =
        BlockLevelsFile::from_range_published(bytes, Some(level)).expect("read the range file");
    let rest =
        compression_file_parts(&file.last_level, level, CLUSTER_COMPRESSION_FILE_VERSION).unwrap();
    let mut reader = Reader::new(rest);
    let size = reader.length(file.statement.groups.len()).unwrap();
    let map = LeafMap::decode(reader.take(size).unwrap(), file.statement.groups.len()).unwrap();
    let leaves = map.num_leaves();
    let (mut points, _) =
        take_group_point_sets(reader.rest(), leaves, leaves + levels::MAX_LEVELS - 2).unwrap();
    points.truncate(leaves);
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let options = super::proof::block_base_options_under(&format.zf);
    let plan = cluster_plan(
        elf,
        &options,
        &format,
        file.statement.view(),
        None,
        Some(&map),
    )
    .expect("the range plan");
    let bounds = cluster_bounds(&plan).expect("the range bounds");
    (plan, bounds, points)
}

/// A test's edit of a range file's point sets ([`range_file_with_edited_points`]).
#[cfg(test)]
type PointsEdit = Box<dyn Fn(&mut LeafPoints)>;

/// A range file's leaf map, point sets and final body, after checking that it
/// verifies under `level`; then each point set in `sets`, one coordinate
/// changed, verified again: the refusals in order.
#[cfg(test)]
fn range_file_with_a_changed_point(
    elf: &[u8],
    bytes: &[u8],
    level: ProofCompression,
    sets: &[usize],
) -> (usize, usize, Vec<String>) {
    let edits: Vec<PointsEdit> = sets
        .iter()
        .map(|&set| {
            Box::new(move |points: &mut LeafPoints| {
                points[set][0][0] += crate::tables::types::FEE::one();
            }) as PointsEdit
        })
        .collect();
    let (leaves, points, verdicts) = range_file_with_edited_points(elf, bytes, level, &edits);
    let refusals = verdicts
        .into_iter()
        .map(|verdict| verdict.expect_err("a changed point is refused"))
        .collect();
    (leaves, points.len(), refusals)
}

/// A range file's leaf count and point sets, after checking that it verifies
/// under `level`; then the file with each of `edits` applied to its point
/// sets (its map and final body kept), verified again: the verdicts in order.
#[cfg(test)]
fn range_file_with_edited_points(
    elf: &[u8],
    bytes: &[u8],
    level: ProofCompression,
    edits: &[PointsEdit],
) -> (usize, LeafPoints, Vec<Result<(), String>>) {
    use crate::lfm::levels_file::BlockLevelsFile;
    let (level, file) =
        BlockLevelsFile::from_range_published(bytes, Some(level)).expect("read the range file");
    file.verify_range_compression(elf, level)
        .expect("the range file verifies");
    let rest =
        compression_file_parts(&file.last_level, level, CLUSTER_COMPRESSION_FILE_VERSION).unwrap();
    let mut reader = Reader::new(rest);
    let size = reader.length(file.statement.groups.len()).unwrap();
    let map = LeafMap::decode(reader.take(size).unwrap(), file.statement.groups.len()).unwrap();
    let leaves = map.num_leaves();
    // The verifier's bound: one set a leaf, then one a level after the join.
    let (points, wire) =
        take_group_point_sets(reader.rest(), leaves, leaves + levels::MAX_LEVELS - 2).unwrap();
    let verdicts = edits
        .iter()
        .map(|edit| {
            let mut changed = points.clone();
            edit(&mut changed);
            let mut body = range_compression_header(level, &map);
            put_group_point_sets(&mut body, &changed).unwrap();
            body.extend_from_slice(wire);
            verify_range_compression(elf, file.statement.view(), &body, level)
        })
        .collect();
    (leaves, points, verdicts)
}

fn range_compression_header(compression: ProofCompression, map: &LeafMap) -> Vec<u8> {
    use super::wire::{Out, Wire};
    let mut out = Out::new(false);
    out.extend_from_slice(&LAST_FILE_MAGIC);
    out.extend_from_slice(&[
        CLUSTER_COMPRESSION_FILE_VERSION,
        compression.code(),
        BLOCK_WIRE_CODE,
    ]);
    let map = map.as_bytes();
    (map.len() as u64).put(&mut out);
    out.extend_from_slice(map);
    out.into_bytes()
}

/// The whole block's words and the digests already verified by the parent
/// (`words` in all). The next leg republishes them in order and appends this
/// child's digest (and, under design B change U, a digested child's identity).
fn range_wrap_child(plan: &WhirBlockPlan, artifacts: &WlfmArtifacts, words: usize) -> WlfmChild {
    WlfmChild {
        artifacts: artifacts.without_columns(),
        num_public_words: words,
        cap_mux: plan.cap_mux(),
    }
}

/// ★ Design B change U on two cards: the words of range level `index` (2: the join) of a map of
/// `leaves` leaves. The join publishes the block's words, each leaf's columns digest, then each
/// leaf's identity; the first level above it adds the join's columns digest and identity, and
/// every closing level above republishes those words.
fn range_tier_words(plan: &WhirBlockPlan, leaves: usize, index: usize) -> usize {
    plan.top_layout().total()
        + (DIGEST_PUBLIC_WORDS + super::designb_tier::ID_WORDS) * (leaves + usize::from(index > 2))
}

/// ★ The release: the chain above the range join of entry `old`'s tier (a range tier file's, its
/// chunks stated) over `leaves` leaves, held to that entry ([`levels::holds_old_last`]) and built as the range verifier's tier build does it from a
/// published file ([`range_tier_built`]): the levels above the join are a function of its tier and
/// its word count. `plan` (any statement's) gives the round form and the word layout.
#[cfg(not(feature = "blake2b-320"))]
pub(crate) fn range_tier_entry_of_shape(
    plan: &WhirBlockPlan,
    old: super::designb_tier::OldEntry<'_>,
    leaves: usize,
    compression: ProofCompression,
) -> Result<super::designb_tier::TierEntry, String> {
    let (stop, last) = (compression.stop(), compression.last());
    let build = levels::stated_level(plan, &old.entry.l1, (stop, 2), last)?;
    if build.artifacts.prep != WlfmPrep::Digested {
        return Err("the range join is the last level: no tier chain above it".into());
    }
    let child = range_wrap_child(plan, &build.artifacts, range_tier_words(plan, leaves, 2));
    levels::tier_chain_from(plan, child, 2, false, stop, last, Some(old))
}

#[allow(clippy::too_many_arguments)]
fn prove_range_wrap(
    plan: &WhirBlockPlan,
    map: &LeafMap,
    compression: ProofCompression,
    mut level: Level,
    mut proof: WlfmProof,
    mut points: JoinPoints,
    mut streamed: Option<levels::StreamedNext>,
    clock: Clock,
) -> Result<(Vec<u8>, Instant), String> {
    let format = JoinFormat::compression(compression);
    // Design B change U ([`super::designb_tier`]): the levels above the join are closing levels
    // (no point set, no digest), the join's identity a published word after its digest.
    let tier = super::designb_tier::TIER_KEY;
    // Design W ([`w_on`]): the join is level 3 and closing, so every level from it on carries the
    // join's words.
    let w = w_on();
    let first = if w { 3 } else { 2 };
    for index in first..=levels::MAX_LEVELS {
        let top = plan.top_layout().total();
        let words = if w {
            WPlanBits::of(plan).join_words(map.num_leaves())
        } else if tier {
            range_tier_words(plan, map.num_leaves(), index)
        } else {
            top + DIGEST_PUBLIC_WORDS * points.sets.len()
        };
        if proof.public_words.len() != words {
            return Err(format!(
                "range level {index} has the wrong carried digest count"
            ));
        }
        let artifacts = &level.build.artifacts;
        let digested = artifacts.prep == WlfmPrep::Digested;
        if !(digested || (tier && artifacts.prep == WlfmPrep::Closing)) {
            let digests: Vec<_> = proof.public_words[top..]
                .iter()
                .map(|(_, word)| *word)
                .collect();
            let points = points.joined()?;
            clock.mark("leaf-points-joined");
            // The proof is in memory: proving ends here, before the encoding.
            let proved_at = Instant::now();
            clock.mark("file-encode-start");
            let mut file = range_compression_header(compression, map);
            if w {
                // The inner version byte follows the magic.
                file[LAST_FILE_MAGIC.len()] = CLUSTER_COMPRESSION_FILE_VERSION_W;
            }
            let header_and_map = file.len();
            put_group_point_sets(&mut file, &points)?;
            let point_bytes = file.len() - header_and_map;
            super::last_level::check_block_form(artifacts)?;
            let body = encode_wrap(plan, artifacts, &proof, &digests)?;
            let peak = peak_rss_kib(clock);
            let polys: Vec<_> = proof
                .proof
                .columns
                .iter()
                .map(|group| group.polys.len().to_string())
                .collect();
            let program = artifacts
                .program_id
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>();
            clock.mark_with(
                "range-file-parts",
                format_args!(
                    " levels={index} sets={} polys=[{}] header_map_bytes={header_and_map} point_bytes={point_bytes} body_bytes={} peak_rss_kib={peak:?} program={program}",
                    points.len(),
                    polys.join(","),
                    body.len(),
                ),
            );
            file.extend_from_slice(&body);
            return Ok((file, proved_at));
        }
        // Design B change U: the join's tier must be the release's, or the verifier refuses the
        // file (the range tier file, when this process reads one).
        if tier && index == 2 && !w {
            match super::designb_tier::release_range_tiers()? {
                Some(file) => {
                    file.holds_words(range_file_words(false, map.num_leaves()))
                        .map_err(|e| format!("the range tier file: {e}"))?;
                    file.lookup(&super::designb_tier::level1_tier(artifacts))
                        .map_err(|e| format!("the range join (design B change U): {e}"))?;
                }
                None => eprintln!(
                    "DESIGNB RANGE TIERS: LAMBDA_DESIGNB_RANGE_TIERS unset; the join's tier is not \
                     checked against the release's range tier file"
                ),
            }
        }
        // The level's reduced claims, their check against its columns, its
        // points and its digest: nothing the next level's prove reads, so
        // they are made beside it, on threads of their own
        // ([`beside_the_prove`]), and checked before the next level is taken.
        // A closing level (design B change U) has none: its next level republishes its words.
        let derive = || {
            if !digested {
                return Ok::<_, String>(None);
            }
            let claims = super::wlfm::wlfm_reduced_claims(artifacts, &proof)?;
            super::wlfm::check_claims_against_columns(artifacts, &artifacts.evaluated, &claims)?;
            let (table_points, values): (Vec<_>, Vec<_>) = claims.into_iter().unzip();
            let grouped = compress_group_points(artifacts, &table_points)?;
            let mut digest = super::wlfm::digest_of_values(
                artifacts,
                &artifacts.digested_tables(),
                &table_points,
                &values,
            )?;
            // Design B change U: the join's identity after its digest.
            if tier {
                digest.extend(super::designb_tier::id_words(&artifacts.program_id));
            }
            Ok::<_, String>(Some((grouped, digest)))
        };
        let child = range_wrap_child(plan, artifacts, words);
        let (derived, proved) = std::thread::scope(|scope| {
            let derived = scope.spawn(|| beside_the_prove(derive));
            let proved = (|| {
                let (next, filled) = if let Some((program, prebuild, execution)) = streamed.take() {
                    let build = prebuild
                        .ok_or("missing streamed wrap prebuild")?
                        .commit(StackPlace::Card)?;
                    let filled = execution.map(|(filled, times)| {
                        clock.mark_with(
                            "wrap-stream-done",
                            format_args!(
                                " pieces={} execute={:.6} fill={:.6}",
                                times.pieces,
                                times.executed - times.from,
                                times.fill
                            ),
                        );
                        mark_filled_level(&filled, clock, "wrap");
                        filled
                    });
                    (Level { program, build }, filled)
                } else {
                    let level = levels::build_level_bound(
                        // The chain's lean tail, as `levels::next_program` cuts the streamed one.
                        levels_leg_program(&child)?.with_lean_tail(levels::chain_lean_tail(
                            levels::ChainKind::after(&child.artifacts),
                            index + 1,
                        )),
                        child.artifacts.rounds,
                        false,
                        (format.stop, index + 1),
                        format.last,
                        // The child's statement when it is bound; under change U the tier chain.
                        levels::ChainKind::after(&child.artifacts),
                    )?;
                    (level, None)
                };
                let next_proof = if let Some(filled) = filled {
                    prove_filled_level(&next, filled, clock, "wrap")?
                } else {
                    let arena = wlfm_leg_arena(&child, &proof)?;
                    prove_level_staged(&next, &[arena], clock, "wrap")?
                };
                Ok::<_, String>((next, next_proof))
            })();
            let derived = derived
                .join()
                .unwrap_or_else(|_| Err("the level's claims panicked".to_string()));
            (derived, proved)
        });
        // The claims' refusal first, as when they were made before the prove.
        let derived = derived?;
        let (next, next_proof) = proved?;
        let child_words = child.num_public_words;
        let (grouped, digest) = match derived {
            Some((grouped, digest)) => (Some(grouped), digest),
            None => (None, Vec::new()),
        };
        if next_proof.public_words.len() != child_words + digest.len()
            || next_proof.public_words[..child_words] != proof.public_words
            || !next_proof.public_words[child_words..]
                .iter()
                .map(|(_, word)| *word)
                .eq(digest)
        {
            return Err(format!(
                "range level {} does not carry the derived digest",
                index + 1
            ));
        }
        points.sets.extend(grouped);
        level = next;
        proof = next_proof;
    }
    Err("the range chain did not reach a wrap".into())
}

/// `work` on the claims lane: a pool of its own, beside a level's prove,
/// which keeps the prover's pool busy; queued there, the claims would end
/// after the prove. One pool for the process (a pool built per call leaks
/// its registry, rayon-core 1.13). A pool that fails to build is not kept:
/// that call's `work` runs on the calling thread (its own, beside the prove)
/// and the next call builds again.
fn beside_the_prove<T: Send>(work: impl FnOnce() -> Result<T, String> + Send) -> Result<T, String> {
    #[cfg(feature = "parallel")]
    {
        static CLAIMS_LANE: std::sync::OnceLock<rayon::ThreadPool> = std::sync::OnceLock::new();
        let lane = match CLAIMS_LANE.get() {
            Some(lane) => Some(lane),
            None => match rayon::ThreadPoolBuilder::new()
                .num_threads(CLAIMS_LANE_THREADS)
                .thread_name(|_| "range-claims-lane".into())
                .build()
            {
                // A pool built at the same time by another caller is dropped.
                Ok(pool) => {
                    let _ = CLAIMS_LANE.set(pool);
                    CLAIMS_LANE.get()
                }
                Err(why) => {
                    eprintln!(
                        "RANGE CLAIMS LANE not built ({why}): the claims run on their thread"
                    );
                    None
                }
            },
        };
        match lane {
            Some(lane) => lane.install(work),
            None => work(),
        }
    }
    #[cfg(not(feature = "parallel"))]
    work()
}

/// The claims lane's threads ([`beside_the_prove`]).
#[cfg(feature = "parallel")]
const CLAIMS_LANE_THREADS: usize = 4;

/// Test only: the range file of `leaves` under `plan` and `map`, their
/// join proved at `compression`'s format, then its wrap, as the range
/// reference ships it.
#[cfg(all(test, feature = "test-security"))]
pub(crate) fn range_file_of(
    plan: &WhirBlockPlan,
    map: &LeafMap,
    leaves: Vec<(WlfmChild, WlfmProof)>,
    compression: ProofCompression,
) -> Result<Vec<u8>, String> {
    let mut retained = None;
    let (proof, points) = prove_join_staged(
        &plan.child_layout(),
        level_rounds(plan),
        leaves,
        JoinFormat::compression(compression),
        Some(cluster_bounds(plan)?.join),
        Clock::default(),
        &mut retained,
    )?;
    let mut retained = retained.ok_or("missing range join level")?;
    let level = retained
        .level
        .take()
        .ok_or("missing range join artifacts")?;
    prove_range_wrap(
        plan,
        map,
        compression,
        *level,
        proof,
        JoinPoints::ready(points),
        retained.streamed_wrap.take().map(|next| *next),
        Clock::default(),
    )
    .map(|(file, _)| file)
}

/// Test only: [`range_file_of`] with the join's program `program` (a
/// mutant's) in place of the derived join's, bound to `plan`'s join statement.
#[cfg(all(test, feature = "test-security"))]
pub(crate) fn range_file_of_program(
    plan: &WhirBlockPlan,
    map: &LeafMap,
    program: LfmProgram,
    leaves: Vec<(WlfmChild, WlfmProof)>,
    compression: ProofCompression,
) -> Result<(Vec<u8>, WlfmArtifacts, WlfmProof), String> {
    let format = JoinFormat::compression(compression);
    let level = levels::build_level_bound(
        program,
        level_rounds(plan),
        false,
        (format.stop, 2),
        format.last,
        Some(cluster_bounds(plan)?.join),
    )?;
    let artifacts = level.build.artifacts.clone();
    let (children, proofs): (Vec<_>, Vec<_>) = leaves.into_iter().unzip();
    let (proof, points, streamed) =
        prove_built_join(&level, &children, proofs, Clock::default(), format)?;
    let (file, _) = prove_range_wrap(
        plan,
        map,
        compression,
        level,
        proof.clone(),
        JoinPoints::ready(points),
        streamed,
        Clock::default(),
    )?;
    Ok((file, artifacts, proof))
}

/// Verify the tight range file under its checked compression profile.
///
/// Proof only: no chain configuration policy is applied. For the ethrex
/// guest, [`super::levels_file::BlockLevelsFile::verify_range_compression_ethrex`]
/// checks the chain configuration before the proof.
pub(crate) fn verify_range_compression(
    elf: &[u8],
    statement: BlockStatement<'_>,
    file: &[u8],
    compression: ProofCompression,
) -> Result<(), String> {
    check_range_compression(
        elf.into(),
        statement,
        file,
        compression,
        FileCheck::Public,
        super::verifier_key::KeyMode::Host,
    )
}

pub(super) fn verify_range_compression_using(
    elf: &[u8],
    statement: BlockStatement<'_>,
    file: &[u8],
    compression: ProofCompression,
    key: super::verifier_key::KeyMode<'_>,
) -> Result<(), String> {
    // The parse is a part of the derivation: a panic in it is a refusal too.
    let parsed = levels::refuse_a_panic(|| levels::parsed_elf(elf).map_err(|e| e.to_string()))?;
    check_range_compression(
        BlockProgram::loaded(elf, &parsed),
        statement,
        file,
        compression,
        FileCheck::Public,
        key,
    )
}

fn check_range_compression(
    program: BlockProgram<'_>,
    statement: BlockStatement<'_>,
    file: &[u8],
    compression: ProofCompression,
    check: FileCheck<'_>,
    key: super::verifier_key::KeyMode<'_>,
) -> Result<(), String> {
    // Design B change U on two cards: the range tier file is taken only under a verifier key that
    // pins it (a tier build reads none: it writes the entry the file will hold).
    if !matches!(check, FileCheck::TierBuild { .. }) {
        super::designb_tier::check_range_tiers_pin(key.verifier_key())?;
        // Then the list that file names, before a leaf is derived on it ([`check_w_range`] holds the
        // file's whole rule once the plan is there).
        super::release_files::hold_list()?;
    }
    // Design B's release macros are taken only under a verifier key that pins them.
    #[cfg(not(feature = "blake2b-320"))]
    super::designb_host::verify::check_macros_pin(key.verifier_key())?;
    // The level-1 ROM likewise (the digest of the bytes parsed).
    #[cfg(not(feature = "blake2b-320"))]
    super::designb_host::verify::check_rom_pin(key.verifier_key())?;
    // The K / C bundle likewise (a version-7 key; the walk's shadow mode).
    // Its pin travels down to each leaf's walk (`keyed_shape`): review R-KCREPLAY-RO C2.
    #[cfg(not(feature = "blake2b-320"))]
    let took = super::designb_host::verify::ByKey::default();
    #[cfg(not(feature = "blake2b-320"))]
    let kc = Some(super::designb_host::verify::check_kc_pin(
        key.verifier_key(),
        &took,
    )?);
    #[cfg(feature = "blake2b-320")]
    let kc = None;
    super::last_level::refuse_w_last_without_w(compression.last(), w_on())?;
    let mut lap = super::verify_stamps::Lap::start();
    // Design W ([`w_on`]): the range tier file the key pins picks the inner version taken (a
    // verifier-side setting, never read from the file). A W release build reads U or W files of
    // the same blocks: it derives their leaves only and verifies nothing.
    let version = match check {
        FileCheck::TierBuild { .. }
            if w_on()
                && file.get(LAST_FILE_MAGIC.len()) == Some(&CLUSTER_COMPRESSION_FILE_VERSION_W) =>
        {
            CLUSTER_COMPRESSION_FILE_VERSION_W
        }
        FileCheck::TierBuild { .. } => CLUSTER_COMPRESSION_FILE_VERSION,
        _ if w_on() => CLUSTER_COMPRESSION_FILE_VERSION_W,
        _ => CLUSTER_COMPRESSION_FILE_VERSION,
    };
    let body = compression_file_parts(file, compression, version)?;
    let mut body = Reader::new(body);
    let size = body.length(statement.groups.len())?;
    if size == 0 {
        return Err("a published range file needs a nonempty leaf map".into());
    }
    let map = LeafMap::decode(body.take(size)?, statement.groups.len())?;
    if let FileCheck::Shipment { map: expected } = check
        && &map != expected
    {
        return Err("the range file's leaf map disagrees with the coordinator's map".into());
    }
    let mut tier_build = match check {
        FileCheck::TierBuild { out, chain } => Some((out, chain)),
        FileCheck::Public | FileCheck::Shipment { .. } => None,
    };
    // Every program of a check is derived on the host, the coordinator's as
    // the public verifier's: no verifier reaches the card.
    let on_host = true;
    let (points, wire) = take_group_point_sets(
        body.rest(),
        map.num_leaves(),
        map.num_leaves() + levels::MAX_LEVELS - 2,
    )?;
    lap.stamp("range decode leaf map and points");
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let options = super::proof::block_base_options_under(&format.zf);
    lap.stamp("range format check");
    levels::refuse_a_panic(|| {
        #[cfg(test)]
        DERIVATIONS.with(|count| count.set(count.get() + 1));
        // Design B with the release key: the plan's lean parts read the release shape table of
        // the ELF (built once a process), as one card's ([`levels::verify_blake3_block_compression_using`]):
        // the range map gives the partition, so no group cost is derived.
        #[cfg(not(feature = "blake2b-320"))]
        let key_path = super::designb_host::verify::release_key()?.is_some();
        #[cfg(feature = "blake2b-320")]
        let key_path = false;
        let memory = key.verifier_key().map(|key| key.memory());
        let memory = memory.unwrap_or_default();
        let roots = if key_path {
            super::whir_block::PreparedRootsFrom::VerifierLean(
                key,
                super::whir_block::lean_plan::release_table(program.elf)?,
            )
        } else {
            super::whir_block::PreparedRootsFrom::Verifier(key)
        };
        lap.stamp("range release shape table");
        let mut plan = cluster_plan_from(program, &options, &format, statement, roots, Some(&map))?;
        plan.memory = memory;
        let bounds = cluster_bounds(&plan)?;
        lap.stamp("range derive plan");
        let statement = *plan.id();
        // As one card's ([`levels::with_second_pass`]): everything from the leaves' walks on.
        levels::with_second_pass(kc, &statement, |kc| {
            let mut digests = Vec::new();
            let mut children = Vec::with_capacity(map.num_leaves());
            // Each leaf derived in pieces, as level 1 is: never the whole
            // program, never its columns; its shape as the whole build's, its
            // columns' values at the file's points folded piece by piece.
            #[cfg(not(feature = "blake2b-320"))]
            let key = super::designb_host::verify::release_key()?;
            #[cfg(feature = "blake2b-320")]
            let key: Option<std::convert::Infallible> = None;
            // One leaf: its shape, its digest words and its child. With the release key the leaves are
            // derived concurrently, each on a thread of its own (its stamps replayed in leaf order); else
            // one after another.
            let derive_leaf = |leaf: usize,
                               points: &[Vec<crate::tables::types::FEE>],
                               lap: &mut super::verify_stamps::Lap|
             -> Result<(Vec<super::LfmWord>, WlfmChild), String> {
                let mut words = Vec::new();
                let name = format!("range leaf {leaf}");
                let level = levels::PiecesLevel {
                    of: PartsOf::Leaf(leaf),
                    name: &name,
                    at: (LevelStop::DEFAULT, 1),
                    last: LastLevel::pinned(),
                    bound: bounds.leaves[leaf],
                };
                // Design B on two cards: with the release key the leaf's shape comes from the walk's
                // schedule (its rows by chip, as level 1's on one card: [`levels::keyed_shape`], no
                // count pass) and its digest from the key ([`range_leaf_from_keyed`]: the memory
                // premises, the bodies at the file's points); the pieces fold is not run. Else the
                // count pass and the fold run (their checks) and the digest comes from the whole
                // PAGED leaf.
                let build = match key {
                    #[cfg(not(feature = "blake2b-320"))]
                    Some(key) => {
                        let keyed = levels::keyed_shape(&plan, key, level, points, true, lap, kc)
                            .map_err(|error| format!("range leaf {leaf}: {error}"))?;
                        words.extend(
                            range_leaf_from_keyed(&plan, key, leaf, &keyed)
                                .map_err(|error| format!("range leaf {leaf}: {error}"))?,
                        );
                        keyed.build
                    }
                    #[cfg(feature = "blake2b-320")]
                    Some(never) => match never {},
                    None => {
                        let shape = levels::shape_in_pieces(&plan, level, points, true, lap)
                            .map_err(|error| format!("range leaf {leaf}: {error}"))?;
                        let ((build, tables, values), expanded) =
                            levels::fold_in_pieces(&plan, shape, lap)
                                .map_err(|error| format!("range leaf {leaf}: {error}"))?;
                        // The leaf's digest from the whole PAGED leaf; the pieces fold above runs
                        // for its checks and its values are unused.
                        #[cfg(not(feature = "blake2b-320"))]
                        {
                            let _ = (&tables, &values);
                            words.extend(paged_leaf_digest(
                                &plan,
                                leaf,
                                bounds.leaves[leaf],
                                &expanded,
                            )?);
                        }
                        // A BLAKE2b-320 build pages no leaf: the pieces fold's values are the digest's.
                        #[cfg(feature = "blake2b-320")]
                        words.extend(super::wlfm::digest_of_values(
                            &build.artifacts,
                            &tables,
                            &expanded,
                            &values,
                        )?);
                        build
                    }
                };
                let child = leaf_child(&plan, &build);
                drop(build);
                lap.stamp(&format!("range check leaf {leaf} digest"));
                Ok((words, child))
            };
            let leaf_points: Vec<_> = points.iter().take(map.num_leaves()).enumerate().collect();
            let derived: Vec<Result<(Vec<super::LfmWord>, WlfmChild), String>> =
                if key.is_some() && leaf_points.len() > 1 {
                    let armed = super::verify_stamps::armed();
                    let t = Instant::now();
                    let out: Vec<_> = std::thread::scope(|scope| {
                        let handles: Vec<_> = leaf_points
                            .iter()
                            .map(|&(leaf, points)| {
                                let derive_leaf = &derive_leaf;
                                scope.spawn(move || {
                                    let run = || {
                                        let mut lap = super::verify_stamps::Lap::start();
                                        derive_leaf(leaf, points, &mut lap)
                                    };
                                    if armed {
                                        super::verify_stamps::record_with_census(run)
                                    } else {
                                        (run(), Vec::new(), Vec::new())
                                    }
                                })
                            })
                            .collect();
                        handles
                            .into_iter()
                            .map(|h| {
                                h.join().unwrap_or_else(|_| {
                                    (
                                        Err("a range leaf's derivation panicked".to_string()),
                                        Vec::new(),
                                        Vec::new(),
                                    )
                                })
                            })
                            .collect()
                    });
                    let mut results = Vec::with_capacity(out.len());
                    for (verdict, stamps, census) in out {
                        super::verify_stamps::replay(stamps, census);
                        results.push(verdict);
                    }
                    lap.take();
                    super::verify_stamps::stamp_part(
                        "range leaves concurrently (wall)",
                        t.elapsed().as_secs_f64(),
                    );
                    results
                } else {
                    leaf_points
                        .iter()
                        .map(|&(leaf, points)| derive_leaf(leaf, points, &mut lap))
                        .collect()
                };
            for d in derived {
                let (words, child) = d?;
                digests.extend(words);
                children.push(child);
            }
            if w_on() {
                return check_w_range(
                    &mut plan,
                    &children,
                    digests,
                    &points,
                    wire,
                    compression,
                    tier_build.as_mut().map(|(out, chain)| (&mut **out, *chain)),
                    &mut lap,
                );
            }
            let last = compression.last();
            let stop = compression.stop();
            let mut artifacts = join_level(
                &children,
                &plan.child_layout(),
                stop,
                last,
                level_rounds(&plan),
                on_host,
                Some(bounds.join),
            )?
            .build
            .artifacts;
            lap.stamp("range derive join");
            // ★ Design B change U on two cards: the leaves and the join derived as above (the join's
            // identity its own), the levels above the join looked up by the JOIN's tier in the
            // release's range tier file ([`super::designb_tier::TierFile::range_rule`]), the last
            // level rebuilt from its entry.
            if super::designb_tier::TIER_KEY {
                let leaves = map.num_leaves();
                let join_child =
                    range_wrap_child(&plan, &artifacts, range_tier_words(&plan, leaves, 2));
                if let Some((out, chain)) = &mut tier_build {
                    if artifacts.prep != WlfmPrep::Digested {
                        return Err(
                            "the range join is the last level: no tier chain above it".into()
                        );
                    }
                    let tier = super::designb_tier::level1_tier(&artifacts);
                    let entry = if *chain {
                        Some(levels::tier_chain_from(
                            &plan, join_child, 2, false, stop, last, None,
                        )?)
                    } else {
                        None
                    };
                    **out = Some(RangeTierBuilt {
                        tier,
                        leaves,
                        entry,
                        w: None,
                    });
                    return Ok(());
                }
                // The join publishes each leaf's identity after the leaves' digests.
                for child in children.iter() {
                    digests.extend(super::designb_tier::id_words(&child.artifacts.program_id));
                }
                let final_artifacts = if artifacts.prep == WlfmPrep::Digested {
                    if points.len() != leaves + 1 {
                        return Err(format!(
                        "a tier range file carries each leaf's points and the join's, not {} sets",
                        points.len()
                    )
                    .into());
                    }
                    let expanded = expand_group_points(&artifacts, &points[leaves])?;
                    digests.extend(derive_digest_words(&artifacts, &expanded)?);
                    digests.extend(super::designb_tier::id_words(&artifacts.program_id));
                    drop(artifacts);
                    lap.stamp("range check join digest");
                    let file = super::designb_tier::required_range_tiers()?;
                    file.holds_words(range_file_words(false, leaves))
                        .map_err(|e| format!("the range tier file: {e}"))?;
                    let last_artifacts = levels::tier_upper_last(
                        &join_child,
                        levels::TierBase {
                            file,
                            rule: super::designb_tier::TierFile::range_rule(stop, last, leaves),
                        },
                        last,
                    )?;
                    lap.stamp("range tier lookup");
                    last_artifacts
                } else {
                    if points.len() != leaves {
                        return Err("the range file has extra ordinary level points".into());
                    }
                    artifacts
                };
                drop(join_child);
                super::last_level::check_block_form(&final_artifacts)?;
                let (words, state) = tight_public_words(&plan, &digests);
                let proof = decode_tight(wire, &TightShape::of(&final_artifacts)?, words, state)?;
                lap.stamp("range decode final proof");
                verify_wlfm(&final_artifacts, &proof, &proof.public_words)
                    .map_err(range_wrap_refused)?;
                lap.stamp("range check final proof");
                if !top_claims(&plan, &proof.public_words[..plan.top_layout().total()]) {
                    return Err(Refused::at_last_proof(
                        "the range wrap does not claim this block",
                    ));
                }
                lap.stamp("range check claims");
                plan.keep_verified_roots();
                return Ok(());
            }
            if tier_build.is_some() {
                return Err(
                    "a range tier build needs design B change U (feature designb-v3)".into(),
                );
            }
            let mut remaining = points[map.num_leaves()..].iter();
            for index in 2..=levels::MAX_LEVELS {
                if artifacts.prep != WlfmPrep::Digested {
                    if remaining.next().is_some() {
                        return Err("the range file has extra ordinary level points".into());
                    }
                    super::last_level::check_block_form(&artifacts)?;
                    let (words, state) = tight_public_words(&plan, &digests);
                    let proof = decode_tight(wire, &TightShape::of(&artifacts)?, words, state)?;
                    lap.stamp("range decode final proof");
                    verify_wlfm(&artifacts, &proof, &proof.public_words)
                        .map_err(range_wrap_refused)?;
                    lap.stamp("range check final proof");
                    if !top_claims(&plan, &proof.public_words[..plan.top_layout().total()]) {
                        return Err(Refused::at_last_proof(
                            "the range wrap does not claim this block",
                        ));
                    }
                    lap.stamp("range check claims");
                    plan.keep_verified_roots();
                    return Ok(());
                }
                let points = remaining
                    .next()
                    .ok_or_else(|| format!("the range file has no points for level {index}"))?;
                let child =
                    range_wrap_child(&plan, &artifacts, plan.top_layout().total() + digests.len());
                let expanded = expand_group_points(&artifacts, points)?;
                digests.extend(derive_digest_words(&artifacts, &expanded)?);
                drop(artifacts);
                lap.stamp(&format!("range check level {index} digest"));
                artifacts = levels::build_level_bound(
                    // The chain's lean tail, as the prover's `levels::next_program` cuts it.
                    levels_leg_program(&child)?.with_lean_tail(levels::chain_lean_tail(
                        levels::ChainKind::after(&child.artifacts),
                        index + 1,
                    )),
                    child.artifacts.rounds,
                    on_host,
                    (stop, index + 1),
                    last,
                    levels::ChainKind::after(&child.artifacts),
                )?
                .build
                .artifacts;
                lap.stamp(&format!("range derive level {}", index + 1));
            }
            Err("the range chain did not reach a wrap".into())
        })
    })
}

/// A range join's level, held by its shipment until publication when requested.
pub(crate) struct JoinLevel {
    level: Option<Box<Level>>,
    clock: Clock,
    streamed_wrap: Option<Box<levels::StreamedNext>>,
}

impl Drop for JoinLevel {
    fn drop(&mut self) {
        drop_join_level(self.level.take(), self.clock);
    }
}

fn drop_join_level(level: impl Sized, clock: Clock) {
    let start = Instant::now();
    drop(level);
    let seconds = start.elapsed().as_secs_f64();
    let rss = peak_rss_kib(clock);
    clock.mark_with(
        "join-level-dropped",
        format_args!(" seconds={seconds:.6} peak_rss_kib={rss:?}"),
    );
}

/// The join's level, held by the shipment for the range wrap.
fn finish_join_level(
    level: Level,
    clock: Clock,
    retained: &mut Option<JoinLevel>,
    streamed_wrap: Option<levels::StreamedNext>,
) {
    *retained = Some(JoinLevel {
        level: Some(Box::new(level)),
        clock,
        streamed_wrap: streamed_wrap.map(Box::new),
    });
}

pub(crate) fn prove_join_staged(
    layout: &BlockLayout,
    rounds: Option<u8>,
    leaves: Vec<(WlfmChild, WlfmProof)>,
    format: JoinFormat,
    bound: Option<Commitment>,
    clock: Clock,
    retained: &mut Option<JoinLevel>,
) -> Result<(WlfmProof, LeafPoints), String> {
    let (children, proofs): (Vec<_>, Vec<_>) = leaves.into_iter().unzip();
    let level = build_join(&children, layout, rounds, format, bound, clock)?;
    let (proof, points, streamed) = match prove_built_join(&level, &children, proofs, clock, format)
    {
        Ok(proved) => proved,
        Err(error) => {
            drop_join_level(level, clock);
            return Err(error);
        }
    };
    finish_join_level(level, clock, retained, streamed);
    Ok((proof, points))
}

pub(crate) fn build_join(
    children: &[WlfmChild],
    layout: &BlockLayout,
    rounds: Option<u8>,
    format: JoinFormat,
    bound: Option<Commitment>,
    clock: Clock,
) -> Result<Level, String> {
    check_leaf_stop(
        format.stop,
        children.iter().map(|c| c.artifacts.sizes.len()).sum(),
    )?;
    let bound = join_bound(children, bound)?;
    build_join_program(
        || join_program(children, layout),
        rounds,
        format,
        bound,
        clock,
    )
}

fn read_join_proof(
    leaf: usize,
    child: &WlfmChild,
    proof: &WlfmProof,
    after_fill: bool,
    clock: Clock,
) -> Result<Vec<super::LfmWord>, String> {
    let started = Instant::now();
    let words = wlfm_leg_arena(child, proof);
    clock.mark_with(
        format_args!("join-proof-read-{leaf}"),
        format_args!(
            " seconds={:.6} after_fill={after_fill}",
            started.elapsed().as_secs_f64()
        ),
    );
    words
}

fn join_arenas(
    children: &[WlfmChild],
    proofs: &[WlfmProof],
    clock: Clock,
) -> Result<Vec<Vec<super::LfmWord>>, String> {
    if children.len() != proofs.len() {
        return Err("the join requires one proof for each leaf".into());
    }
    children
        .iter()
        .zip(proofs)
        .enumerate()
        .map(|(leaf, (child, proof))| read_join_proof(leaf, child, proof, false, clock))
        .collect()
}

/// The join proved over its leaves' proofs, and each leaf's points. Beside
/// the join's prove, each digested leaf's proof is replayed for its reduced
/// claims ([`super::wlfm::wlfm_reduced_claims`]); once the join is proved,
/// each leaf's claims are digested as the join's leg digests them and held
/// to the words the join published for that leaf ([`leaf_points`]), so a
/// prover whose halves disagree refuses before it writes a file.
type ProvedJoin = (WlfmProof, LeafPoints, Option<levels::StreamedNext>);

fn prove_built_join(
    level: &Level,
    children: &[WlfmChild],
    proofs: Vec<WlfmProof>,
    clock: Clock,
    format: JoinFormat,
) -> Result<ProvedJoin, String> {
    let arenas = join_arenas(children, &proofs, clock)?;
    let digested = joins_digested_leaves(children)?;
    let (proof, claims) = std::thread::scope(|scope| {
        let claims = scope.spawn(|| {
            if !digested {
                return Ok(Vec::new());
            }
            children
                .iter()
                .zip(&proofs)
                .map(|(child, proof)| super::wlfm::wlfm_reduced_claims(&child.artifacts, proof))
                .collect::<Result<Vec<_>, String>>()
        });
        let proof =
            super::wlfm::execute_and_fill(&level.program, &arenas, level.build.artifacts.hasher)
                .and_then(|filled| {
                    mark_filled_level(&filled, clock, "join");
                    prove_filled_join(level, filled, clock, format)
                });
        let claims = claims
            .join()
            .unwrap_or_else(|_| Err("a leaf's replay panicked".into()));
        (proof, claims)
    });
    let (proof, streamed) = proof?;
    let points = leaf_points(children, claims?, &proof.public_words)?;
    clock.mark("join-leaves-checked");
    clock.mark("leaf-points-done");
    Ok((proof, points, streamed))
}

fn prove_filled_join(
    level: &Level,
    filled: LfmFilled,
    clock: Clock,
    format: JoinFormat,
) -> Result<(WlfmProof, Option<levels::StreamedNext>), String> {
    let a = &level.build.artifacts;
    if a.prep != WlfmPrep::Digested || !wrap_stream_setting()? {
        return prove_filled_level(level, filled, clock, "join").map(|proof| (proof, None));
    }
    let public = filled.public_words().to_vec();
    let child = WlfmChild {
        artifacts: a.without_columns(),
        num_public_words: public.len(),
        cap_mux: Some(CapMux::Packed),
    };
    let (tx, rx) = mpsc::channel();
    let pieces = levels::LevelPieces::default();
    let opts = stream_opts();
    let t0 = Instant::now();
    std::thread::scope(|scope| {
        let streamed_child = child.clone();
        let wrap = scope.spawn(move || {
            levels::stream_next_level_beside(
                streamed_child,
                format.stop,
                3,
                format.last,
                rx,
                t0,
                opts,
                None,
                false,
            )
        });
        let proof = prove_filled_level_observed(level, filled, clock, "join", &|opened| {
            pieces.send(&child, &public, &tx, opened);
        });
        drop(tx);
        pieces.finish(3)?;
        let streamed = wrap
            .join()
            .map_err(|_| "the streamed range wrap panicked")??;
        Ok((proof?, Some(streamed)))
    })
}

/// The point sets a join's result carries to its file: each leaf's, then
/// each level's as the wrap adds them. The leaves' sets are known, or are
/// computed beside the wrap ([`BuiltJoin::prove_streamed`]), with the check of
/// each leaf's digest against the join's words, one placeholder set a leaf
/// meanwhile. That thread belongs to this result alone: it is joined where the
/// file is encoded ([`Self::joined`]) or, if the attempt ends first, where the
/// result is dropped, so no other attempt or coordinator reads its points.
pub(crate) struct JoinPoints {
    sets: LeafPoints,
    beside: Option<std::thread::JoinHandle<Result<LeafPoints, String>>>,
}

impl JoinPoints {
    pub(crate) fn ready(sets: LeafPoints) -> Self {
        Self { sets, beside: None }
    }

    /// Every set, the leaves' computed beside in place of their placeholders
    /// (the levels' sets after them stay).
    fn joined(mut self) -> Result<LeafPoints, String> {
        let mut sets = std::mem::take(&mut self.sets);
        if let Some(beside) = self.beside.take() {
            let leaves = beside
                .join()
                .map_err(|_| "the leaf points thread panicked".to_string())??;
            if leaves.len() > sets.len() {
                return Err("more leaf point sets than the wrap counted".into());
            }
            sets.splice(..leaves.len(), leaves);
        }
        Ok(sets)
    }
}

impl Drop for JoinPoints {
    fn drop(&mut self) {
        if let Some(beside) = self.beside.take() {
            let _ = beside.join();
        }
    }
}

/// Each digested leaf's points from its reduced claims, once the claims'
/// columns digest (as the join's leg digests them) is the one the join
/// published for that leaf: the last `2·N` words, leaf `k`'s at `2k`. Under
/// design B change U the join publishes each leaf's identity after the
/// digests: the digests are then before the last `N` identities, and each
/// identity must be its leaf's.
fn leaf_points(
    children: &[WlfmChild],
    claims: Vec<Vec<super::wlfm::ReducedPrefix>>,
    words: &[(u32, super::LfmWord)],
) -> Result<LeafPoints, String> {
    use super::wlfm_leg::DIGEST_PUBLIC_WORDS;
    if claims.is_empty() {
        return Ok(Vec::new());
    }
    let id_words = if super::designb_tier::TIER_KEY {
        super::designb_tier::ID_WORDS
    } else {
        0
    };
    let top = words
        .len()
        .checked_sub((DIGEST_PUBLIC_WORDS + id_words) * children.len())
        .ok_or("the join publishes fewer words than its leaves' digests")?;
    let ids_at = top + DIGEST_PUBLIC_WORDS * children.len();
    children
        .iter()
        .zip(claims)
        .enumerate()
        .map(|(k, (child, claims))| {
            let a = &child.artifacts;
            let tables = a.digested_tables();
            if claims.len() != tables.len() {
                return Err(format!(
                    "leaf {k}'s replay settled {} claims for {} tables",
                    claims.len(),
                    tables.len()
                ));
            }
            // The host's digest rule (`digest_of_values`: the send counts left out under
            // witness multiplicities).
            let (points, values): (Vec<_>, Vec<_>) = claims.iter().cloned().unzip();
            let derived = super::wlfm::digest_of_values(a, &tables, &points, &values)?;
            let at = top + DIGEST_PUBLIC_WORDS * k;
            let published: Vec<super::LfmWord> = words[at..at + DIGEST_PUBLIC_WORDS]
                .iter()
                .map(|(_, w)| *w)
                .collect();
            if derived != published {
                return Err(format!(
                    "the join's columns digest for leaf {k} is not the one its proof gives: the \
                     file would be refused"
                ));
            }
            if id_words > 0 {
                let at = ids_at + id_words * k;
                if !words[at..at + id_words]
                    .iter()
                    .map(|(_, w)| *w)
                    .eq(super::designb_tier::id_words(&a.program_id))
                {
                    return Err(format!(
                        "the join's identity words for leaf {k} are not its leaf's: the file \
                         would be refused"
                    ));
                }
            }
            let points: Vec<_> = claims.into_iter().map(|(point, _)| point).collect();
            compress_group_points(a, &points)
        })
        .collect()
}

/// Test only: the deferred proofs read with the rest, after the fill.
#[cfg(test)]
pub(crate) static DEFERRED_JOIN_PROOFS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
/// Test only: join proofs finished and then dropped, a leaf check after the
/// fill having refused its leaf.
#[cfg(test)]
pub(crate) static DROPPED_JOIN_PROOFS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// A join built from its leaves' artifacts before their proofs, its program
/// executed over each leaf's leg as the proof arrives (`filled`), each
/// digested leaf's reduced claims replayed on arrival (`claims`).
pub(crate) struct BuiltJoin {
    level: Level,
    format: JoinFormat,
    filled: Option<LfmFilled>,
    children: Vec<WlfmChild>,
    claims: Vec<Option<Vec<super::wlfm::ReducedPrefix>>>,
    /// The leaves whose proofs had not arrived when the last piece landed.
    rest: Option<JoinLander>,
    /// The join's proof, proved as soon as its execution was filled.
    proved: Option<WlfmProof>,
    streamed_wrap: Option<levels::StreamedNext>,
    leaves_checked_beside: bool,
}

impl BuiltJoin {
    /// Proves the join now, on this thread, before its leaves' proofs are all
    /// in: the leaves landed in pieces, and their proofs are only read for
    /// their points and checked against their pieces afterwards.
    pub(crate) fn prove_filled(&mut self, clock: Clock) -> Result<(), String> {
        let filled = self
            .filled
            .take()
            .ok_or("missing streamed join execution")?;
        // Read the outstanding leaf proofs beside the join's prove.
        let Some(rest) = self.rest.take() else {
            let (proof, wrap) = prove_filled_join(&self.level, filled, clock, self.format)?;
            self.proved = Some(proof);
            self.streamed_wrap = wrap;
            return Ok(());
        };
        let (level, children, claims) = (&self.level, &self.children, &mut self.claims);
        let (proved, checked) = std::thread::scope(|scope| {
            let checks = scope.spawn(move || {
                rest.finish(children, claims, clock)?;
                clock.mark("join-leaves-checked");
                Ok::<_, String>(())
            });
            let proved = prove_filled_join(level, filled, clock, self.format);
            let checked = checks
                .join()
                .map_err(|_| "the join's leaf checks panicked".to_string())
                .and_then(|checked| checked);
            (proved, checked)
        });
        #[cfg(test)]
        if checked.is_err() && proved.is_ok() {
            DROPPED_JOIN_PROOFS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
        checked?;
        self.leaves_checked_beside = true;
        let (proof, wrap) = proved?;
        self.proved = Some(proof);
        self.streamed_wrap = wrap;
        Ok(())
    }

    pub(crate) fn prove_streamed(
        self,
        clock: Clock,
        retained: &mut Option<JoinLevel>,
    ) -> Result<(WlfmProof, JoinPoints), String> {
        let proof = self.proved.ok_or("missing streamed join proof")?;
        let streamed_wrap = self.streamed_wrap;
        let claims = self.claims;
        let claims = if joins_digested_leaves(&self.children)? {
            claims
                .into_iter()
                .enumerate()
                .map(|(leaf, claims)| claims.ok_or(format!("no replay of leaf {leaf}")))
                .collect::<Result<Vec<_>, String>>()?
        } else {
            Vec::new()
        };
        // The points (and the check of each leaf's digest against the join's
        // words) beside the wrap: the file's encoding joins them.
        let points = if claims.is_empty() {
            JoinPoints::ready(Vec::new())
        } else {
            let children = self.children;
            let leaves = children.len();
            let words = proof.public_words.clone();
            JoinPoints {
                // One (empty) set a leaf until then: the wrap counts them.
                sets: vec![Vec::new(); leaves],
                beside: Some(std::thread::spawn(move || {
                    leaf_points(&children, claims, &words)
                })),
            }
        };
        if !self.leaves_checked_beside {
            clock.mark("join-leaves-checked");
        }
        clock.mark("leaf-points-done");
        finish_join_level(self.level, clock, retained, streamed_wrap);
        Ok((proof, points))
    }
}

/// What reaches the join's streamed execution: a leaf's proof, or a piece of a
/// worker leaf's leg arena (its index in [`super::wlfm_leg::leg_arena_marks`]'s
/// order) sent ahead of that proof.
pub(crate) enum JoinInput {
    Proof(usize, WlfmProof),
    Piece(usize, usize, Vec<super::LfmWord>),
}

/// Lands the leaves' leg arenas in the join's streamed execution: each leaf
/// whole, as its proof arrives, or (`split`) in pieces, the worker's pieces as
/// they arrive and the rest from the proof. Every piece that arrived on its
/// own is checked against the proof's arena once the proof is in: the join's
/// execution ran over those words, and the points come from that proof.
pub(crate) struct JoinLander {
    inputs: mpsc::Receiver<JoinInput>,
    split: bool,
    /// Each leaf's arena marks (one mark a whole leaf), and its first piece's
    /// index in the execution.
    marks: Vec<Vec<u32>>,
    first: Vec<usize>,
    /// Each piece once landed: its own words when it arrived on its own,
    /// kept to be checked against its leaf's proof.
    landed: Vec<Vec<Landed>>,
    proved: Vec<bool>,
    digested: bool,
    queue: std::collections::VecDeque<(usize, Vec<super::LfmWord>)>,
    /// Proofs left unread because their pieces already landed.
    deferred: Vec<JoinInput>,
}

#[derive(Clone)]
enum Landed {
    No,
    Own(Vec<super::LfmWord>),
    FromProof,
}

impl JoinLander {
    fn new(
        inputs: mpsc::Receiver<JoinInput>,
        children: &[WlfmChild],
        lens: &[u32],
    ) -> Result<Self, String> {
        let digested = joins_digested_leaves(children)?;
        let mut marks = Vec::with_capacity(children.len());
        for (leaf, child) in children.iter().enumerate() {
            let leaf_marks = super::wlfm_leg::leg_arena_marks(child)?;
            if leaf_marks.last() != lens.get(leaf) {
                return Err(format!(
                    "leaf {leaf}'s leg arena marks end at {:?}, its arena at {:?}",
                    leaf_marks.last(),
                    lens.get(leaf),
                ));
            }
            marks.push(leaf_marks);
        }
        let split = marks.iter().map(Vec::len).sum::<usize>() <= levels::MAX_STREAM_PIECES;
        if !split {
            marks = lens.iter().map(|&len| vec![len]).collect();
        }
        let mut first = Vec::with_capacity(marks.len());
        let mut at = 0;
        for leaf_marks in &marks {
            first.push(at);
            at += leaf_marks.len();
        }
        Ok(Self {
            inputs,
            split,
            landed: marks.iter().map(|m| vec![Landed::No; m.len()]).collect(),
            proved: vec![false; marks.len()],
            marks,
            first,
            digested,
            queue: std::collections::VecDeque::new(),
            deferred: Vec::new(),
        })
    }

    /// The execution's pieces, in leaf then arena order.
    fn arena_pieces(&self) -> Vec<ArenaPiece> {
        let mut pieces = Vec::new();
        for (leaf, marks) in self.marks.iter().enumerate() {
            let mut start = 0;
            for (k, &end) in marks.iter().enumerate() {
                pieces.push(ArenaPiece {
                    arena: leaf as u32,
                    start,
                    len: end - start,
                    group: self.first[leaf] + k,
                });
                start = end;
            }
        }
        pieces
    }

    fn range(&self, leaf: usize, k: usize) -> std::ops::Range<usize> {
        let start = k.checked_sub(1).map_or(0, |p| self.marks[leaf][p]) as usize;
        start..self.marks[leaf][k] as usize
    }

    /// Takes one input: queues what it lands, checks what it carries.
    fn take(
        &mut self,
        input: JoinInput,
        children: &[WlfmChild],
        claims: &mut [Option<Vec<super::wlfm::ReducedPrefix>>],
        clock: Clock,
        after_fill: bool,
    ) -> Result<(), String> {
        match input {
            JoinInput::Piece(leaf, k, words) => {
                if !self.split {
                    return Ok(());
                }
                let slot = self
                    .landed
                    .get_mut(leaf)
                    .and_then(|l| l.get_mut(k))
                    .ok_or("a leaf piece the join does not have")?;
                if !matches!(slot, Landed::No) || self.proved[leaf] {
                    return Err("a leaf piece landed twice, or after its proof".into());
                }
                let arena_piece = self.first[leaf] + k;
                clock.mark_with(
                    format_args!("join-piece-taken-{leaf}-{k}"),
                    format_args!(" arena_piece={arena_piece}"),
                );
                *slot = Landed::Own(words.clone());
                if k == 0 {
                    clock.mark(format_args!("join-leg-front-{leaf}"));
                }
                self.queue.push_back((arena_piece, words));
            }
            JoinInput::Proof(leaf, proof) => {
                let child = children.get(leaf).ok_or("unknown join leaf")?;
                if std::mem::replace(self.proved.get_mut(leaf).ok_or("unknown join leaf")?, true) {
                    return Err("a leaf proof arrived twice".into());
                }
                clock.mark_with(
                    format_args!("join-proof-taken-{leaf}"),
                    format_args!(" after_fill={after_fill}"),
                );
                let words = read_join_proof(leaf, child, &proof, after_fill, clock)?;
                if self.marks[leaf].last().map(|&len| len as usize) != Some(words.len()) {
                    return Err(format!("leaf {leaf}'s proof is not its leg arena's length"));
                }
                for k in 0..self.marks[leaf].len() {
                    let range = self.range(leaf, k);
                    let part = words
                        .get(range)
                        .ok_or("a leaf proof shorter than its leg")?;
                    match &self.landed[leaf][k] {
                        Landed::Own(own) if own.as_slice() != part => {
                            return Err(format!(
                                "leaf {leaf}'s leg piece {k} disagrees with its proof"
                            ));
                        }
                        Landed::Own(_) | Landed::FromProof => {}
                        Landed::No => {
                            self.landed[leaf][k] = Landed::FromProof;
                            self.queue.push_back((self.first[leaf] + k, part.to_vec()));
                        }
                    }
                }
                if self.digested {
                    claims[leaf] =
                        Some(super::wlfm::wlfm_reduced_claims(&child.artifacts, &proof)?);
                }
                clock.mark(format_args!("join-leg-ready-{leaf}"));
            }
        }
        Ok(())
    }

    /// The next piece to land, from the queue or the next input.
    fn next_piece(
        &mut self,
        children: &[WlfmChild],
        claims: &mut [Option<Vec<super::wlfm::ReducedPrefix>>],
        clock: Clock,
    ) -> Option<Result<(usize, Vec<super::LfmWord>), String>> {
        loop {
            if let Some(piece) = self.queue.pop_front() {
                return Some(Ok(piece));
            }
            let input = self.inputs.recv().ok()?;
            if let JoinInput::Proof(leaf, _) = &input
                && self.landed.get(*leaf).is_some_and(|landed| {
                    landed.iter().all(|piece| matches!(piece, Landed::Own(_)))
                })
            {
                if self
                    .deferred
                    .iter()
                    .any(|pending| matches!(pending, JoinInput::Proof(other, _) if other == leaf))
                {
                    return Some(Err("a leaf proof arrived twice".into()));
                }
                clock.mark(format_args!("join-proof-deferred-{leaf}"));
                self.deferred.push(input);
                continue;
            }
            if let Err(e) = self.take(input, children, claims, clock, false) {
                return Some(Err(e));
            }
        }
    }

    /// Reads the proofs still to come and checks them against their pieces.
    fn finish(
        mut self,
        children: &[WlfmChild],
        claims: &mut [Option<Vec<super::wlfm::ReducedPrefix>>],
        clock: Clock,
    ) -> Result<(), String> {
        for input in std::mem::take(&mut self.deferred) {
            #[cfg(test)]
            DEFERRED_JOIN_PROOFS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.take(input, children, claims, clock, true)?;
        }
        while self.proved.iter().any(|&p| !p) {
            let input = self
                .inputs
                .recv()
                .map_err(|_| "a leaf's proof never reached the join")?;
            if matches!(input, JoinInput::Piece(..)) {
                return Err("a leaf piece after the join's execution".into());
            }
            self.take(input, children, claims, clock, true)?;
        }
        if !self.queue.is_empty() {
            return Err("a leaf proof added pieces after the join's execution".into());
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_early_join(
    children: &[WlfmChild],
    layout: &BlockLayout,
    rounds: Option<u8>,
    format: JoinFormat,
    bound: Option<Commitment>,
    clock: Clock,
    inputs: mpsc::Receiver<JoinInput>,
) -> Result<BuiltJoin, String> {
    check_leaf_stop(
        format.stop,
        children.iter().map(|c| c.artifacts.sizes.len()).sum(),
    )?;
    let bound = join_bound(children, bound)?;
    clock.mark("join-compile-start");
    let builder = join_builder(children, layout, |b, legs, layout| {
        bind_and_publish(b, legs, layout, true)
    })?;
    let program = super::compiler::compile(builder.finish());
    clock.mark("join-compile-end");
    clock.mark("join-build-start");
    let (build, (filled, claims, rest)) = prepare_admitted(
        &program,
        (rounds, 2, format, bound),
        clock,
        |pre| {
            let mut build = pre.commit(StackPlace::Card)?;
            format.mark_build(&mut build, clock);
            clock.mark("join-build-end");
            Ok(build)
        },
        || {
            let mut claims: Vec<Option<Vec<super::wlfm::ReducedPrefix>>> =
                children.iter().map(|_| None).collect();
            let mut lander = JoinLander::new(inputs, children, &program.arena_schema.lens)?;
            clock.mark_with(
                "join-lander-ready",
                format_args!(
                    " pieces={} split={}",
                    lander.landed.iter().map(Vec::len).sum::<usize>(),
                    lander.split
                ),
            );
            let arenas = lander.arena_pieces();
            let pieces = std::iter::from_fn(|| lander.next_piece(children, &mut claims, clock));
            let (filled, times) = levels::stream_level_over_arenas(
                &program,
                arenas,
                program.hasher(crate::hash_pin::LEVELS_HASH_SOCKET),
                pieces,
                Instant::now(),
                stream_opts(),
                |piece| clock.mark(format_args!("join-piece-landed-{piece}")),
            )?;
            clock.mark_with(
                "join-stream-done",
                format_args!(
                    " pieces={} setup={:.6} first={:.6} last={:.6} execute_end={:.6} fill={:.6}",
                    times.pieces, times.setup, times.first, times.last, times.executed, times.fill
                ),
            );
            mark_filled_level(&filled, clock, "join");
            let rest = lander.proved.iter().any(|&p| !p).then_some(lander);
            Ok((Some(filled), claims, rest))
        },
    )?;
    let level = Level { program, build };
    Ok(BuiltJoin {
        level,
        format,
        filled,
        children: children.to_vec(),
        claims,
        rest,
        proved: None,
        streamed_wrap: None,
        leaves_checked_beside: false,
    })
}

fn build_join_program(
    program: impl FnOnce() -> Result<LfmProgram, String>,
    rounds: Option<u8>,
    format: JoinFormat,
    bound: Option<Commitment>,
    clock: Clock,
) -> Result<Level, String> {
    clock.mark("join-compile-start");
    let program = program()?;
    clock.mark("join-compile-end");
    clock.mark("join-build-start");
    let mut level =
        levels::build_level_bound(program, rounds, false, (format.stop, 2), format.last, bound)?;
    format.mark_build(&mut level.build, clock);
    clock.mark("join-build-end");
    Ok(level)
}

enum FileCheck<'a> {
    Public,
    Shipment {
        map: &'a LeafMap,
    },
    /// ★ Design B change U on two cards, the release's range tier build: the file's leaves and
    /// join derived as the verifier derives them, the join's tier and leaf count written here,
    /// and with `chain` the chain above the join built on the host
    /// ([`levels::tier_chain_from`]) and its entry too; no proof is checked.
    TierBuild {
        out: &'a mut Option<RangeTierBuilt>,
        chain: bool,
    },
}

/// What a range tier build ([`FileCheck::TierBuild`]) writes.
pub(crate) struct RangeTierBuilt {
    /// The join's tier: the range tier file's key.
    pub(crate) tier: super::l1_key::LastShape,
    pub(crate) leaves: usize,
    /// The chain above the join, when built.
    pub(crate) entry: Option<super::designb_tier::TierEntry>,
    /// Design W: the plan's bits and the leaves (the release builds the W list and the joins).
    pub(crate) w: Option<(WPlanBits, Vec<WlfmChild>)>,
}

/// ★ Design B change U on two cards: the range tier build of a published range file's body
/// `file` (its leaf map, its points) for `statement` under `compression`, the leaves and the join
/// derived as the verifier derives them under `key` ([`FileCheck::TierBuild`]).
pub(crate) fn range_tier_built(
    elf: &[u8],
    statement: BlockStatement<'_>,
    file: &[u8],
    compression: ProofCompression,
    key: super::verifier_key::KeyMode<'_>,
    chain: bool,
) -> Result<RangeTierBuilt, String> {
    let mut out = None;
    check_range_compression(
        elf.into(),
        statement,
        file,
        compression,
        FileCheck::TierBuild {
            out: &mut out,
            chain,
        },
        key,
    )?;
    out.ok_or_else(|| "the range tier build wrote nothing".to_string())
}

/// ★ Design B change U on two cards, the corpus census ([`range_join_census`]): one block's cut,
/// its leaves' rows and its range join's tier and rows by chip, nothing proved.
pub(crate) struct RangeJoinCensus {
    /// The cut the topology's rule gives (window ids).
    pub(crate) cuts: Vec<usize>,
    pub(crate) cycles: u64,
    /// `None`: one range (the block proves on the one-card path).
    pub(crate) join: Option<RangeJoinShape>,
}

/// The range join of [`RangeJoinCensus`].
pub(crate) struct RangeJoinShape {
    pub(crate) leaves: usize,
    /// Each leaf's level-1 tier rows (committed rows of its canonical tier).
    pub(crate) leaf_tier_rows: Vec<u64>,
    /// The join's tier (the range tier file's key) under the process's range tier file: natural
    /// when `LAMBDA_DESIGNB_RANGE_TIERS` is unset, else the covered one (padded) or a refusal.
    pub(crate) tier: super::l1_key::LastShape,
    /// The join program's rows by chip (a ceiling's input).
    pub(crate) rows: [usize; super::compiler::NUM_CHIPS],
}

/// ★ Design B change U on two cards: the census of one block `input` under the release topology
/// `topology` (its cut rule, window size and machine count) and `compression`: the cut the
/// coordinator takes ([`Topology::resolved_cuts`]), the range statement and leaf map its ranges
/// assemble ([`crate::block_whir::range_statement_program`], no commit), each leaf's program and
/// shape and the join's as the verifier derives them (shape-only builds, the canonical tier rule).
#[cfg(not(feature = "blake2b-320"))]
pub(crate) fn range_join_census(
    elf: &[u8],
    input: &[u8],
    topology: &std::path::Path,
    compression: ProofCompression,
    key: &super::verifier_key::VerifierKey,
) -> Result<RangeJoinCensus, String> {
    let topology = Topology::read(topology).map_err(|e| e.to_string())?;
    let format = crate::block_whir::BlockFormat::DEFAULT;
    crate::zf_format::ZfFormat::install(format.zf)?;
    let opts = super::proof::block_base_options_under(&format.zf);
    let options = BlockOptions::production();
    let program: BlockProgram<'_> = elf.into();
    let cuts = topology.resolved_cuts(program, input, &options)?;
    if cuts.is_empty() {
        return Ok(RangeJoinCensus {
            cuts,
            cycles: 0,
            join: None,
        });
    }
    let (statement, (map, _owners), cycles) =
        crate::block_whir::range_statement_program(program, input, &opts, &format, &options, &cuts)
            .map_err(|e| e.to_string())?;
    let Some(map) = map else {
        return Ok(RangeJoinCensus {
            cuts,
            cycles,
            join: None,
        });
    };
    let plan = cluster_plan_from(
        program,
        &opts,
        &format,
        statement.view(),
        super::whir_block::PreparedRootsFrom::Verifier(key.read_mode()),
        Some(&map),
    )?;
    let bounds = cluster_bounds(&plan)?;
    let rounds = level_rounds(&plan);
    let mut children = Vec::with_capacity(map.num_leaves());
    let mut leaf_tier_rows = Vec::with_capacity(map.num_leaves());
    for leaf in 0..map.num_leaves() {
        let program = plan.leaf_program(leaf)?;
        let rows = super::wlfm::ProgramRows::of(&program);
        drop(program);
        let build = levels::build_level_shape(
            &rows,
            rounds,
            (LevelStop::DEFAULT, 1),
            LastLevel::pinned(),
            Some(bounds.leaves[leaf]),
        )?;
        leaf_tier_rows.push(super::designb_tier::tier_rows(
            &super::designb_tier::level1_tier(&build.artifacts),
        ));
        children.push(leaf_child(&plan, &build));
    }
    let program = join_program(&children, &plan.child_layout())?;
    let rows = super::wlfm::ProgramRows::of(&program);
    drop(program);
    let build = levels::build_level_shape(
        &rows,
        rounds,
        (compression.stop(), 2),
        compression.last(),
        Some(bounds.join),
    )?;
    Ok(RangeJoinCensus {
        cuts,
        cycles,
        join: Some(RangeJoinShape {
            leaves: map.num_leaves(),
            leaf_tier_rows,
            tier: super::designb_tier::level1_tier(&build.artifacts),
            rows: rows.real,
        }),
    })
}

/// ★ Design B change U on two cards, a ceiling of the range tier file: the entry (the chain above
/// the join, built on the host as [`range_tier_built`] builds it) of a join with rows by chip
/// `rows` over `leaves` leaves, its shape on `anchor`'s plan (the census block of
/// [`range_join_census`]; the plan gives the round form, and under change U no upper level reads
/// the join's identity or its bound statement).
#[cfg(not(feature = "blake2b-320"))]
pub(crate) fn range_join_ceiling(
    elf: &[u8],
    anchor: &[u8],
    topology: &std::path::Path,
    compression: ProofCompression,
    rows: [usize; super::compiler::NUM_CHIPS],
    chain: bool,
    key: &super::verifier_key::VerifierKey,
) -> Result<
    (
        super::l1_key::LastShape,
        Option<super::designb_tier::TierEntry>,
    ),
    String,
> {
    let (plan, leaves) = anchor_plan(elf, anchor, topology, key)?;
    let bounds = cluster_bounds(&plan)?;
    let width = super::compiler::emit_rows(&[], 0, 0)
        .into_array()
        .map(|b| b.width);
    let program_rows = super::wlfm::ProgramRows {
        greedy_lean_tail: false,
        lean_tail: levels::level_lean_tail(2),
        real: rows,
        width,
    };
    let (stop, last) = (compression.stop(), compression.last());
    let build = levels::build_level_shape(
        &program_rows,
        level_rounds(&plan),
        (stop, 2),
        last,
        Some(bounds.join),
    )?;
    let tier = super::designb_tier::level1_tier(&build.artifacts);
    if !chain {
        return Ok((tier, None));
    }
    let child = range_wrap_child(&plan, &build.artifacts, range_tier_words(&plan, leaves, 2));
    let entry = levels::tier_chain_from(&plan, child, 2, false, stop, last, None)?;
    if entry.l1 != tier {
        return Err("the ceiling chain's join tier is not the shape's".into());
    }
    Ok((tier, Some(entry)))
}

/// The census plan of block `input` (a block of two or more ranges) and its leaf count.
#[cfg(not(feature = "blake2b-320"))]
fn anchor_plan(
    elf: &[u8],
    input: &[u8],
    topology: &std::path::Path,
    key: &super::verifier_key::VerifierKey,
) -> Result<(WhirBlockPlan, usize), String> {
    let topology = Topology::read(topology).map_err(|e| e.to_string())?;
    let format = crate::block_whir::BlockFormat::DEFAULT;
    crate::zf_format::ZfFormat::install(format.zf)?;
    let opts = super::proof::block_base_options_under(&format.zf);
    let options = BlockOptions::production();
    let program: BlockProgram<'_> = elf.into();
    let cuts = topology.resolved_cuts(program, input, &options)?;
    let (statement, (map, _), _) =
        crate::block_whir::range_statement_program(program, input, &opts, &format, &options, &cuts)
            .map_err(|e| e.to_string())?;
    let map = map.ok_or("the anchor block proves as one range")?;
    let leaves = map.num_leaves();
    Ok((
        cluster_plan_from(
            program,
            &opts,
            &format,
            statement.view(),
            super::whir_block::PreparedRootsFrom::Verifier(key.read_mode()),
            Some(&map),
        )?,
        leaves,
    ))
}

#[cfg(test)]
thread_local! {
    /// Join chains this thread derived for the verifier.
    pub(crate) static DERIVATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Test only: the plan, the leaves and the join a range file of `map` under
/// `compression` derives under `format` (`check_range_compression`'s leaves
/// and join under the range format), the join in the selected placement.
#[cfg(all(test, any(feature = "test-security", feature = "cuda")))]
fn derive_join(
    elf: &[u8],
    format: &BlockFormat,
    statement: BlockStatement<'_>,
    map: &LeafMap,
    compression: ProofCompression,
    on_host: bool,
) -> Result<(WhirBlockPlan, Vec<WlfmChild>, WlfmArtifacts), String> {
    let options = super::proof::block_base_options_under(&format.zf);
    let plan = cluster_plan(elf, &options, format, statement, None, Some(map))?;
    let bounds = cluster_bounds(&plan)?;
    let children = (0..plan.partition().num_leaves())
        .map(|i| Ok(leaf_child(&plan, &build_leaf(&plan, i, true)?.build)))
        .collect::<Result<Vec<_>, String>>()?;
    let join = join_level(
        &children,
        &plan.child_layout(),
        compression.stop(),
        compression.last(),
        level_rounds(&plan),
        on_host,
        Some(bounds.join),
    )?;
    Ok((plan, children, join.build.artifacts))
}

/// The join programs this process made, by a prover, a verifier or a builder of the files.
#[cfg(test)]
pub(crate) static JOINS_DERIVED: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
thread_local! {
    /// Shipments this thread checked with the levels verifier.
    pub(crate) static FILE_CHECKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// The errors this thread's range attempts fell back on, oldest first.
    pub(crate) static FALLBACK_ERRORS: std::cell::RefCell<Vec<String>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// A statement and its verified last-level file, ready for publication.
pub struct VerifiedClusterFile {
    statement: OwnedBlockStatement,
    file: Vec<u8>,
    clock: Clock,
    published: (ProofCompression, u8),
}

impl VerifiedClusterFile {
    #[doc(hidden)]
    pub fn stage_clock(&self) -> Clock {
        self.clock
    }
    pub(crate) fn statement(&self) -> &OwnedBlockStatement {
        &self.statement
    }

    pub fn into_parts(self) -> (OwnedBlockStatement, Vec<u8>) {
        (self.statement, self.file)
    }

    /// The published file accepted by the coordinator's verifier.
    pub fn into_archive_bytes(self) -> Result<Vec<u8>, String> {
        let (compression, version) = self.published;
        super::levels_file::BlockLevelsFile::write_published(
            &self.statement,
            &self.file,
            compression,
            version,
        )
    }
}

/// The encoded proof and statement awaiting the coordinator's check.
/// The crate-private `check_shipment` is the sole constructor of
/// [`VerifiedClusterFile`]. A caller can publish an unchecked shipment:
///
/// ```
/// use lambda_vm_prover::lfm::cluster_levels::{UncheckedClusterFile, VerifiedClusterFile};
///
/// fn publish(file: UncheckedClusterFile<'_>) -> Result<Vec<u8>, String> {
///     file.to_archive_bytes()
/// }
/// fn publish_verified(file: VerifiedClusterFile) -> Result<Vec<u8>, String> {
///     file.into_archive_bytes()
/// }
/// ```
///
/// Converting an unchecked shipment with `Into` fails to compile because
/// the types have no such conversion.
///
/// ```compile_fail
/// use lambda_vm_prover::lfm::cluster_levels::{UncheckedClusterFile, VerifiedClusterFile};
///
/// fn as_verified(file: UncheckedClusterFile<'_>) -> Result<VerifiedClusterFile, String> {
///     Ok(file.into())
/// }
/// ```
pub struct UncheckedClusterFile<'elf> {
    program: BlockProgram<'elf>,
    contents: (OwnedBlockStatement, Vec<u8>),
    check: ShipmentCheck,
    clock: Clock,
    join_level: Option<JoinLevel>,
    pub(crate) cycles: u64,
    /// When the proof was in memory, before its encoding.
    proved_at: Instant,
}

/// The published file a shipment's check reads: a range file under
/// `map`, or with no map (one range) a one-card file.
struct ShipmentCheck {
    map: Option<LeafMap>,
    compression: ProofCompression,
}

impl<'elf> UncheckedClusterFile<'elf> {
    #[doc(hidden)]
    pub fn stage_clock(&self) -> Clock {
        self.clock
    }

    #[doc(hidden)]
    pub fn release_join_level(&mut self) {
        drop(self.join_level.take());
    }

    /// The statement and exact proof bytes to serialize for publication.
    pub fn contents(&self) -> &(OwnedBlockStatement, Vec<u8>) {
        &self.contents
    }

    /// Why this process cannot check the file, if it cannot: its release files are taken only
    /// under a verifier key that pins them, and a check without that pin refuses a good file.
    pub(crate) fn unchecked_without(
        &self,
        key: Option<&super::verifier_key::VerifierKey>,
    ) -> Result<Option<String>, String> {
        super::release_files::unchecked_without(key)
    }

    /// Serialize the exact proof and statement used in the shipment check.
    pub fn to_archive_bytes(&self) -> Result<Vec<u8>, String> {
        let ShipmentCheck { compression, map } = &self.check;
        super::levels_file::BlockLevelsFile::write_published(
            &self.contents.0,
            &self.contents.1,
            *compression,
            if map.is_some() {
                CLUSTER_COMPRESSION_FILE_VERSION
            } else {
                super::last_level::block_file_version(*compression)
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn compressed(
        program: BlockProgram<'elf>,
        statement: OwnedBlockStatement,
        file: Vec<u8>,
        map: Option<LeafMap>,
        compression: ProofCompression,
        clock: Clock,
        cycles: u64,
        proved_at: Instant,
    ) -> Self {
        clock.mark("inner-encode-done");
        Self {
            program,
            contents: (statement, file),
            check: ShipmentCheck { map, compression },
            clock,
            join_level: None,
            cycles,
            proved_at,
        }
    }

    /// Seconds from `start` to the proof in memory, before its encoding: from
    /// the start of the call that proved it, every attempt, retry and
    /// fallback in that call included.
    pub(crate) fn proving_seconds_since(&self, start: Instant) -> f64 {
        self.proved_at
            .saturating_duration_since(start)
            .as_secs_f64()
    }
}

/// Check the shipment's encoded proof using the coordinator's own inputs, under the release's
/// verifier key if one is configured ([`UncheckedClusterFile::unchecked_without`] says when a
/// check needs it). Range checks derive on the host, as the public verifier does.
pub(crate) fn check_shipment(
    mut shipment: UncheckedClusterFile<'_>,
    key: Option<&super::verifier_key::VerifierKey>,
) -> Result<VerifiedClusterFile, String> {
    shipment.release_join_level();
    let UncheckedClusterFile {
        program,
        contents: (statement, file),
        check,
        clock,
        ..
    } = shipment;
    let published = match check {
        ShipmentCheck {
            map: None,
            compression,
        } => {
            levels::verify_blake3_block_compression_using(
                program.elf,
                statement.view(),
                &file,
                compression,
                shipment_key(key),
            )?;
            (
                compression,
                super::last_level::block_file_version(compression),
            )
        }
        ShipmentCheck {
            map: Some(map),
            compression,
        } => {
            check_range_shipment(program, statement.view(), &map, &file, compression, key)?;
            (compression, CLUSTER_COMPRESSION_FILE_VERSION)
        }
    };
    #[cfg(test)]
    FILE_CHECKS.with(|checks| checks.set(checks.get() + 1));
    Ok(VerifiedClusterFile {
        statement,
        file,
        clock,
        published,
    })
}

fn shipment_key(
    key: Option<&super::verifier_key::VerifierKey>,
) -> super::verifier_key::KeyMode<'_> {
    key.map_or(super::verifier_key::KeyMode::Host, |key| key.read_mode())
}

/// The coordinator's check of a range file: the public verifier's
/// derivation on the host, under the coordinator's map, which the file must
/// carry.
pub(crate) fn check_range_shipment(
    program: BlockProgram<'_>,
    statement: BlockStatement<'_>,
    map: &LeafMap,
    file: &[u8],
    compression: ProofCompression,
    key: Option<&super::verifier_key::VerifierKey>,
) -> Result<(), String> {
    let start = Instant::now();
    check_range_compression(
        program,
        statement,
        file,
        compression,
        FileCheck::Shipment { map },
        shipment_key(key),
    )?;
    eprintln!(
        "CLUSTER RANGE FILE VERIFY {:.6}s",
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(all(test, feature = "test-security"))]
fn check_before_return(shipment: UncheckedClusterFile<'_>) -> Result<VerifiedClusterFile, String> {
    let clock = shipment.stage_clock();
    clock.mark("file-check-start");
    let verified = check_shipment(shipment, None)
        .map_err(|e| format!("cluster file verification before publication: {e}"))?;
    clock.mark("file-check-end");
    Ok(verified)
}

/// Prove one level-1 program per active range machine under `compression`
/// and verify the exact file returned by this entry point.
#[cfg(all(test, feature = "test-security"))]
pub(crate) fn prove_cluster_block_compression(
    elf: &[u8],
    input: &[u8],
    options: &BlockOptions,
    topology: &Topology,
    compression: ProofCompression,
) -> Result<VerifiedClusterFile, String> {
    check_before_return(prove_cluster_block_compression_unchecked(
        elf,
        input,
        options,
        topology,
        compression,
        false,
    )?)
}

/// The compression of a cluster's proofs, by their form. A run that names one has it for both; a package
/// has its own for a block proved as one range and its pair file's for one proved as several.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Compressions {
    pub one_range: ProofCompression,
    pub ranges: ProofCompression,
}

impl From<ProofCompression> for Compressions {
    fn from(compression: ProofCompression) -> Self {
        Self {
            one_range: compression,
            ranges: compression,
        }
    }
}

/// Assemble a range shipment under the selected published compression profile. `keyed`: the
/// caller held this process's release files to a verifier key, so a refused worker's block may be
/// proved locally.
pub(crate) fn prove_cluster_block_compression_unchecked<'elf>(
    elf: &'elf [u8],
    input: &[u8],
    options: &BlockOptions,
    topology: &Topology,
    compression: ProofCompression,
    keyed: bool,
) -> Result<UncheckedClusterFile<'elf>, String> {
    prove_cluster_attempt(
        ClusterGuest::OneShot(elf),
        input,
        options,
        topology,
        compression.into(),
        keyed,
    )
}

pub(crate) fn prove_cluster_attempt<'elf>(
    guest: ClusterGuest<'elf>,
    input: &[u8],
    options: &BlockOptions,
    topology: &Topology,
    compression: Compressions,
    keyed: bool,
) -> Result<UncheckedClusterFile<'elf>, String> {
    // Before the attempt: an error inside it may be answered by a local proof.
    super::release_files::refuse_without_bundle()?;
    let format = crate::block_whir::BlockFormat::DEFAULT;
    #[cfg(not(test))]
    crate::zf_format::ZfFormat::install(format.zf)?;
    let opts = super::proof::block_base_options_under(&format.zf);
    let program = guest.program();
    let resident = guest.session().is_some();
    crate::base_only::refuse_recursion()?;
    // Before the retry and the local proof too: an attempt given up leaves its own leaf's checks.
    let forget = || {
        #[cfg(not(feature = "blake2b-320"))]
        super::designb_host::forget_v3_checks();
    };
    let run = || {
        forget();
        cluster_tcp::prove_range_levels(
            topology,
            guest,
            input,
            &opts,
            &format,
            options,
            compression.ranges,
        )
    };
    let (outcome, clock, cycles) = match retry_disconnected(resident, run) {
        Ok(result) => {
            if let Some(session) = guest.session() {
                session.all_back();
            }
            result
        }
        // First: it is no failure of a worker, and `fallback local` would prove the same ranges again.
        Err(error) if one_card_reason(&error).is_some() => {
            forget();
            eprintln!("CLUSTER ONE CARD: {error}; proving the block on this card alone");
            let one = compression.one_range;
            let clock = Clock::default();
            return prove_one_range(program, input, &opts, &format, options, one, clock);
        }
        // The handshake cannot tell which side's files or build are the wrong ones. Only a
        // coordinator held to the release's key knows that its own proof will be taken.
        Err(error @ crate::Error::ClusterRefused(_)) if topology.local_fallback() && !keyed => {
            return Err(format!(
                "{error}; `fallback local` proves a refused worker's block only under \
                     --verifier-key, which holds this coordinator's own files to the release"
            ));
        }
        Err(error) if topology.local_fallback() && (!resident || falls_back(&error)) => {
            if let Some(session) = guest.session() {
                let workers = topology.workers();
                match &error {
                    crate::Error::ClusterStalled(id, _) => session.passed_a_limit(*id, workers),
                    crate::Error::ClusterFailed(id, why) => session.reported(*id, workers, why),
                    _ => {}
                }
            }
            forget();
            let cuts = topology.resolved_cuts(program, input, options)?;
            let count = cluster_tcp::count_local_fallback();
            if let Some(session) = guest.session() {
                session.log_missing_workers();
            }
            eprintln!(
                "CLUSTER TCP: {error}; starting a fresh range reference attempt (fallback {count})"
            );
            #[cfg(test)]
            FALLBACK_ERRORS.with(|errors| errors.borrow_mut().push(error.to_string()));
            return prove_reference_for_program(program, input, options, &cuts, compression);
        }
        Err(error) => return Err(error.to_string()),
    };
    let cluster_tcp::RangeOutcome::Levels(levels) = outcome else {
        let one = compression.one_range;
        return prove_one_range(program, input, &opts, &format, options, one, clock);
    };
    let (statement, map, proof, points, join_level, plan) = *levels;
    compressed_join_shipment(
        program,
        statement,
        plan.as_deref().ok_or("missing range wrap plan")?,
        map,
        compression.ranges,
        proof,
        points,
        join_level,
        clock,
        cycles,
    )
}

/// Why the block of an attempt that ended in `error` is to be proved on one card: the coordinator found that
/// two cannot ([`crate::Error::OneCard`]), or a worker's own range passed a cap of the whole block, which
/// it reports in words. Or the look for the entries said that both leaves have one, and a leaf as it was
/// built, here or on a worker, or the pair of their wraps, has none, or a worker's leaf is above the shape
/// cap the look counted it under: no fault of the block, so it is proved.
/// A worker can so make its coordinator prove the block alone, as it can by leaving.
fn one_card_reason(error: &crate::Error) -> Option<&str> {
    let found_late = |why: &str| {
        let late = [
            levels::NO_ENTRY,
            NO_PAIR_ENTRY,
            cluster_tcp::WORKER_LEAF_CAP,
        ];
        late.iter().any(|no| why.contains(no))
    };
    match error {
        crate::Error::OneCard(why) => Some(why),
        crate::Error::Prover(why) | crate::Error::ClusterFailed(_, why) if found_late(why) => {
            Some(why)
        }
        crate::Error::ClusterFailed(_, why) if why.contains(crate::block_whir::BLOCK_CAP) => {
            Some(why)
        }
        _ => None,
    }
}

/// The errors a resident coordinator with `fallback local` answers with its own proof: the worker
/// is lost, refused, silent or failed, and nothing it sent is used.
fn falls_back(error: &crate::Error) -> bool {
    matches!(
        error,
        crate::Error::ClusterTransport(_)
            | crate::Error::ClusterRefused(_)
            | crate::Error::ClusterStalled(..)
            | crate::Error::ClusterFailed(..)
    )
}

fn retry_disconnected<T>(
    resident: bool,
    mut run: impl FnMut() -> Result<T, crate::Error>,
) -> Result<T, crate::Error> {
    match run() {
        Err(error @ crate::Error::ClusterTransport(_)) if resident => {
            eprintln!("{error}; retrying with a fresh attempt");
            run()
        }
        result => result,
    }
}

#[allow(clippy::too_many_arguments)]
fn compressed_join_shipment<'elf>(
    program: BlockProgram<'elf>,
    statement: OwnedBlockStatement,
    plan: &WhirBlockPlan,
    map: LeafMap,
    compression: ProofCompression,
    proof: WlfmProof,
    points: JoinPoints,
    retained: Option<JoinLevel>,
    clock: Clock,
    cycles: u64,
) -> Result<UncheckedClusterFile<'elf>, String> {
    let mut retained = retained.ok_or("missing range join level")?;
    let level = retained
        .level
        .take()
        .ok_or("missing range join artifacts")?;
    let (file, proved_at) = prove_range_wrap(
        plan,
        &map,
        compression,
        *level,
        proof,
        points,
        retained.streamed_wrap.take().map(|next| *next),
        clock,
    )?;
    Ok(UncheckedClusterFile::compressed(
        program,
        statement,
        file,
        Some(map),
        compression,
        clock,
        cycles,
        proved_at,
    ))
}

/// One-process reference for a range list under `compression`. Its map is
/// formed by numbering the same range owners in first-group order. Use the
/// same fixed trace seed and deterministic grinding on both runs to compare
/// file bytes.
#[cfg(all(test, feature = "test-security"))]
pub(crate) fn prove_range_compression_reference(
    elf: &[u8],
    input: &[u8],
    options: &BlockOptions,
    cuts: &[usize],
    compression: ProofCompression,
) -> Result<VerifiedClusterFile, String> {
    check_before_return(prove_range_compression_reference_unchecked(
        elf,
        input,
        options,
        cuts,
        compression,
    )?)
}

/// The block as one range, proved by this process: the one-leaf file of the
/// range format, its stage clock `clock`.
#[allow(clippy::too_many_arguments)]
fn prove_one_range<'elf>(
    program: BlockProgram<'elf>,
    input: &[u8],
    opts: &ProofOptions,
    format: &BlockFormat,
    options: &BlockOptions,
    compression: ProofCompression,
    clock: Clock,
) -> Result<UncheckedClusterFile<'elf>, String> {
    let run = levels::prove_block_levels_program(
        program,
        input,
        opts,
        format,
        options,
        compression.stop(),
        true,
        true,
        false,
        compression.last(),
        wrap_stream_setting()?,
    )?;
    let proved_at = Instant::now();
    // Layout v3: the full check of this block's level 1, so that a failure is not the next one's.
    #[cfg(not(feature = "blake2b-320"))]
    super::designb_host::join_v3_checks()?;
    clock.mark("file-encode-start");
    let file = compression_file(&run, compression)?;
    Ok(UncheckedClusterFile::compressed(
        program,
        run.base_proof.statement().to_owned(),
        file,
        None,
        compression,
        clock,
        run.base_stamps.executor.cycles,
        proved_at,
    ))
}

/// Build the selected tight format with all range workers in one process,
/// for a caller that checks the shipment itself with [`check_shipment`].
pub(crate) fn prove_range_compression_reference_unchecked<'elf>(
    elf: &'elf [u8],
    input: &[u8],
    options: &BlockOptions,
    cuts: &[usize],
    compression: ProofCompression,
) -> Result<UncheckedClusterFile<'elf>, String> {
    prove_reference_for_program(elf.into(), input, options, cuts, compression.into())
}

fn prove_reference_for_program<'elf>(
    program: BlockProgram<'elf>,
    input: &[u8],
    options: &BlockOptions,
    cuts: &[usize],
    Compressions {
        one_range,
        ranges: compression,
    }: Compressions,
) -> Result<UncheckedClusterFile<'elf>, String> {
    crate::base_only::refuse_recursion()?;
    let format = crate::block_whir::BlockFormat::DEFAULT;
    #[cfg(not(test))]
    crate::zf_format::ZfFormat::install(format.zf)?;
    let opts = super::proof::block_base_options_under(&format.zf);
    if cuts.is_empty() {
        return prove_one_range(
            program,
            input,
            &opts,
            &format,
            options,
            one_range,
            Clock::default(),
        );
    }
    let clock = Clock::reference();
    let one_card = |why: &str| {
        eprintln!("CLUSTER ONE CARD: {why}; proving the block as one range");
        prove_one_range(program, input, &opts, &format, options, one_range, clock)
    };
    let (base, prepared, (map, owners), cycles) =
        match crate::block_whir::prove_range_reference_program(
            program, input, &opts, &format, options, cuts, clock,
        ) {
            Ok(proved) => proved,
            Err(crate::Error::OneCard(why)) => return one_card(&why),
            Err(e) => return Err(e.to_string()),
        };
    let statement = base.statement();
    let Some(map) = map else {
        drop(base);
        drop(prepared);
        return prove_one_range(program, input, &opts, &format, options, one_range, clock);
    };
    let plan = cluster_plan_from(
        program,
        &opts,
        &format,
        statement,
        Some(prepared.as_slice()).into(),
        Some(&map),
    )?;
    clock.mark("leaf-plan-done");
    #[cfg(all(feature = "designb-v3", not(feature = "blake2b-320")))]
    if let Some(why) = no_two_card_entries(&plan, |_, _| None)? {
        drop(plan);
        drop(base);
        drop(prepared);
        return one_card(&why);
    }
    let mut retained = None;
    let bounds = cluster_bounds(&plan)?;
    // Design W: the first leaf's leg pieces, kept for its wrap's streamed execution.
    let w = w_on();
    let (wrap_tx, wrap_rx) = mpsc::channel();
    let leaves = owners
        .into_iter()
        .enumerate()
        .map(|(leaf, owner)| {
            let lane = if owner == cuts.len() {
                clock
            } else {
                clock.for_worker(owner)
            };
            lane.mark("reference-leaf-start");
            let arena = block_leaf_arena(&plan, &base, leaf)?;
            lane.mark("leaf-arena-done");
            let wrap_tx = wrap_tx.clone();
            prove_leaf_staged(&plan, leaf, arena, lane, &move |index, words| {
                if w && leaf == 0 {
                    let _ = wrap_tx.send(JoinInput::Piece(leaf, index, words));
                }
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    if w {
        let bits = WPlanBits::of(&plan);
        let (proof, points, level) =
            w_prove_alone(leaves, bits, compression, clock, (wrap_tx, wrap_rx))?;
        return compressed_join_shipment(
            program,
            statement.to_owned(),
            &plan,
            map,
            compression,
            proof,
            points,
            Some(level),
            clock,
            cycles,
        );
    }
    let (proof, points) = prove_join_staged(
        &plan.child_layout(),
        level_rounds(&plan),
        leaves,
        JoinFormat::compression(compression),
        Some(bounds.join),
        clock,
        &mut retained,
    )?;
    compressed_join_shipment(
        program,
        statement.to_owned(),
        &plan,
        map,
        compression,
        proof,
        JoinPoints::ready(points),
        retained,
        clock,
        cycles,
    )
}

#[cfg(all(test, feature = "cuda"))]
fn assert_card_artifacts_match_host(elf: &[u8], statement: BlockStatement<'_>, map: &LeafMap) {
    let derive = |on_host| {
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let (plan, leaves, join) = derive_join(
            elf,
            &format,
            statement,
            map,
            ProofCompression::DEFAULT,
            on_host,
        )
        .unwrap();
        let base_roots = plan
            .prepared()
            .iter()
            .map(|stack| stack.roots.clone())
            .collect::<Vec<_>>();
        let levels = leaves
            .into_iter()
            .map(|leaf| leaf.artifacts)
            .chain([join])
            .map(|a| (a.program_id, a.derived_roots()))
            .collect::<Vec<_>>();
        (base_roots, levels)
    };
    let (used, _, _, _) = multilinear::gpu::settle_card().expect("CUDA device");
    let card = derive(false);
    let (_, peak, _, _) = multilinear::gpu::settle_card().expect("CUDA device");
    assert!(peak > used, "derivation did not allocate on the card");
    assert!(card.1.len() > 2);
    assert!(
        card.1[..card.1.len() - 1]
            .iter()
            .all(|(_, roots)| !roots.is_empty())
    );
    assert_eq!(derive(true), card);
}

/// Pins that must run under the deterministic settings rerun themselves in a
/// child of the test binary.
///
/// The three pins of a two-leaf range file (`two_leaf_program_ids_are_pinned`, its twin at the
/// production posture and `calls_blocks_statements_programs_and_files_are_pinned`) hold the programs
/// the general build derives for its two leaves and their join. They take their fixture ELF only as
/// clang 18.1.3 assembles it, so no workflow runs them: a change that moves level 1's program or the
/// block's statement must run them by hand with that assembler's ELFs and record the new values.
#[cfg(test)]
pub(crate) mod pin_process {
    const FIXED: [&str; 2] = [
        "LAMBDA_VM_DETERMINISTIC_GRIND",
        "LAMBDA_VM_FIXED_TRACE_HASH",
    ];

    /// The SHA-256 of the fixture ELF (`test_commit_split`) the pins were
    /// recorded with, as clang 18.1.3 assembles it. Another assembler lays the
    /// program out differently, and every pinned digest and id moves with it.
    const PINNED_FIXTURE_ELF: &str =
        "d80356e2357e742b7fb0d367ca53b464e7c2b2d5083af2b6d8f03f07338098fc";

    /// The SHA-256 of `calls_in_two_ranges`, the block with calls the calls
    /// pins were recorded with, as clang 18.1.3 assembles it.
    #[cfg(feature = "test-security")]
    const PINNED_CALLS_ELF: &str =
        "1f8ff3081c4f93e206e26b555beaf3074bf3da8b4c434ad2721ea58e2af96a82";

    /// Refuses a fixture ELF other than the one the pins were recorded with,
    /// by name, before any pinned value is compared.
    pub(crate) fn check_pinned_elf(elf: &[u8]) {
        check_elf(elf, PINNED_FIXTURE_ELF);
    }

    /// [`check_pinned_elf`] for `calls_in_two_ranges`.
    #[cfg(feature = "test-security")]
    pub(crate) fn check_pinned_calls_elf(elf: &[u8]) {
        check_elf(elf, PINNED_CALLS_ELF);
    }

    fn check_elf(elf: &[u8], pinned: &str) {
        use digest::Digest;
        let digest = format!("{:x}", sha2::Sha256::digest(elf));
        assert_eq!(
            digest, pinned,
            "the fixture ELF is not the one the pins were recorded with (another assembler?)"
        );
    }

    /// Whether this process already runs under the deterministic settings.
    pub(crate) fn deterministic() -> bool {
        FIXED
            .iter()
            .all(|key| math::env_word::switch_or(key, false))
    }

    /// Whether a libtest run reports exactly one test, passed.
    pub(crate) fn one_test_passed(stdout: &str) -> bool {
        stdout
            .lines()
            .any(|line| line.starts_with("test result: ok. 1 passed; 0 failed;"))
    }

    /// Runs `test` (ignored or not) alone in a child of this test binary
    /// under the deterministic settings. Panics
    /// unless that one test ran and passed.
    pub(crate) fn run_alone(test: &str) {
        let mut child = std::process::Command::new(std::env::current_exe().unwrap());
        child.args(["--exact", test, "--include-ignored", "--test-threads=1"]);
        for key in FIXED {
            child.env(key, "1");
        }
        let result = child
            .env_remove("LAMBDA_VM_CLUSTER")
            .env_remove("LAMBDA_VM_CLUSTER_WINDOWS")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&result.stdout);
        assert!(
            result.status.success() && one_test_passed(&stdout),
            "{test} in a child:\n{stdout}\n{}",
            String::from_utf8_lossy(&result.stderr)
        );
    }
}

#[cfg(all(test, feature = "test-security"))]
#[path = "cluster_levels_tests.rs"]
mod tests;

#[cfg(all(test, not(feature = "test-security")))]
#[path = "cluster_levels_pin_tests.rs"]
mod production_pin;

// ---------------------------------------------------------------------------------------------
// ★ Design W (D-DESIGNB-TWOCARD-VERIFY-fable, "wrap each leaf on its own card, join the two
// wraps"), under design B change U, on when the range tier file states the W rule ([`w_on`]). Level 2
// is a closing wrap over ONE range leaf, proved on that leaf's card and never the last level;
// level 3 is the join over the two closing wraps (each a plain W-leg, roots constants), the block's
// words bound and the bus closed as the range join does, then each leaf's columns digest and
// identity republished in leaf order (the range join's word order); the levels above are closing
// levels that republish the join's words. The inner range header is version
// [`CLUSTER_COMPRESSION_FILE_VERSION_W`]; the default path (no W rule) is unchanged.
// ---------------------------------------------------------------------------------------------

/// Whether design W is on (design B change U builds only): the release's range tier file (the one
/// the verifier key pins, `LAMBDA_DESIGNB_RANGE_TIERS`) states the W rule ([`is_w_rule`]), or this
/// process builds a W release ([`set_w_release`]). Never an environment word: the prover, the
/// worker and the verifier read the same pinned file.
pub(crate) fn w_on() -> bool {
    static FILE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    #[cfg(test)]
    if W_TEST_LIST.with(|l| l.get().is_some()) {
        return super::designb_tier::TIER_KEY;
    }
    super::designb_tier::TIER_KEY
        && (W_RELEASE.load(std::sync::atomic::Ordering::Relaxed)
            || *FILE.get_or_init(|| {
                super::designb_tier::release_range_tiers()
                    .ok()
                    .flatten()
                    .is_some_and(|f| is_w_rule(&f.rule))
            }))
}

#[cfg(test)]
thread_local! {
    /// Test only: this thread's W list file (W on for this thread, its range leaves covered on
    /// the file), so a unit test reads no environment and leaves other threads untouched.
    pub(crate) static W_TEST_LIST: std::cell::Cell<Option<&'static super::designb_tier::TierFile>> =
        const { std::cell::Cell::new(None) };
}

/// A W release build (the `wrangetier` / `wlisttamper` tools): W is on before any W file exists.
static W_RELEASE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// This process builds a W release ([`w_on`]); release tools only, never a prover or verifier.
pub(crate) fn set_w_release() {
    W_RELEASE.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// The words every W rule holds and no other rule does ([`w_rule`]); the verifier then holds the
/// file to the whole rule of its own W list and plan bits.
const W_RULE_MARK: &[u8] = b" | design W: ";

/// Whether the tier file rule `rule` is a W rule.
pub(crate) fn is_w_rule(rule: &[u8]) -> bool {
    rule.windows(W_RULE_MARK.len()).any(|w| w == W_RULE_MARK)
}

/// The profile every W wrap is built under, on every card and in the release: a wrap is level 2 of
/// a three-level stop, never the last level, and the W list's rule names this profile's last.
pub(crate) const W_WRAP_PROFILE: ProofCompression = ProofCompression::Four;

/// What a W level needs of the block's plan (the join thread holds no plan). Every field enters
/// the wraps' and the join's programs, so the W rule states them ([`WPlanBits::rule_words`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WPlanBits {
    top: usize,
    child_layout: BlockLayout,
    cap_mux: Option<CapMux>,
    greedy_lean_tail: bool,
    rounds: Option<u8>,
}

impl WPlanBits {
    pub(crate) fn of(plan: &WhirBlockPlan) -> Self {
        Self {
            top: plan.top_layout().total(),
            child_layout: plan.child_layout(),
            cap_mux: plan.cap_mux(),
            greedy_lean_tail: plan.greedy_lean_tail,
            rounds: level_rounds(plan),
        }
    }

    /// [`Self::of`] of every plan a verifier of this build derives: all of it is the format's.
    #[cfg_attr(not(feature = "designb-v3"), allow(dead_code))]
    pub(crate) fn of_format() -> Self {
        let state_words = super::whir_block::STATE_WORDS;
        // As `levels::level_rounds` reads it from a plan's chains: the round form is the format's, at
        // every stack height.
        let format = crate::block_whir::BlockFormat::DEFAULT.chain_config(&[]);
        let form = super::whir_chain::ChainShape::for_hash(&format, 27, Default::default());
        Self {
            top: BlockLayout::top(state_words).total(),
            child_layout: BlockLayout::child(state_words),
            cap_mux: Some(CapMux::Packed),
            greedy_lean_tail: false,
            rounds: match form.form {
                multilinear::whir_chain::RoundForm::Unset => None,
                multilinear::whir_chain::RoundForm::Whir(w) => u8::try_from(w.shrink()).ok(),
            },
        }
    }

    /// The plan bits as the W rule states them: a release built under other bits is refused by
    /// the rule's comparison, by name, before any lookup.
    fn rule_words(&self) -> String {
        // The rule's text is a pinned format: it must not move with the struct.
        let l = &self.child_layout;
        format!(
            "plan bits: top {} child layout BlockLayout {{ state_words: {}, \
             has_sum: {} }} cap mux {:?} greedy lean tail {} rounds {:?}",
            self.top, l.state_words, l.has_sum, self.cap_mux, self.greedy_lean_tail, self.rounds
        )
    }

    /// A wrap's words: its leaf's, then the leaf's columns digest and identity.
    fn wrap_words(&self) -> usize {
        self.child_layout.total() + DIGEST_PUBLIC_WORDS + super::designb_tier::ID_WORDS
    }

    /// The join's (and every closing level's above it) words for `leaves` leaves: the block's,
    /// each leaf's columns digest, each leaf's identity, each wrap's identity, then the W list's
    /// catalog root ([`W_ROOT_WORDS`]).
    fn join_words(&self, leaves: usize) -> usize {
        self.leaf_words(leaves) + super::designb_tier::ID_WORDS * leaves + W_ROOT_WORDS
    }

    /// The join's words up to the leaves' (the block's, each leaf's columns digest and identity):
    /// the ones the leaf points are computed from.
    fn leaf_words(&self, leaves: usize) -> usize {
        self.top + (DIGEST_PUBLIC_WORDS + super::designb_tier::ID_WORDS) * leaves
    }
}

/// The public words of the last level of a range tier file's chains over `leaves` leaves (design W's with
/// `w`): the block's, each leaf's and the join's columns digest and identity; under W the join's.
pub(crate) fn range_file_words(w: bool, leaves: usize) -> usize {
    let bits = WPlanBits::of_format();
    match w {
        true => bits.join_words(leaves),
        false => bits.leaf_words(leaves + 1),
    }
}

/// The W list's catalog class tag (its leaves' domain word).
const W_LIST_CLASS_TAG: u64 = 0x5717;

/// The words of the W list's catalog root the join publishes last (a 32-byte digest, as an
/// identity): the root both catalog legs walked to, which the verifier supplies from the pinned
/// list, so the list the verifier reads is the catalog the circuit enforces.
const W_ROOT_WORDS: usize = super::designb_tier::ID_WORDS;

/// A node of the W list as its catalog holds it: 32 bytes. [`WList::from_bytes`] refuses every
/// list of a BLAKE2b-320 build, so no such node is ever converted.
#[cfg(not(feature = "blake2b-320"))]
fn w_digest(node: &Commitment) -> [u8; 32] {
    *node
}
#[cfg(not(feature = "blake2b-320"))]
fn w_commitment(root: [u8; 32]) -> Commitment {
    root
}
#[cfg(feature = "blake2b-320")]
fn w_digest(_: &Commitment) -> [u8; 32] {
    unreachable!("no W list under blake2b-320")
}
#[cfg(feature = "blake2b-320")]
fn w_commitment(_: [u8; 32]) -> Commitment {
    unreachable!("no W list under blake2b-320")
}

/// Design W's leaf list: each covered leaf tier's closing wrap (level 2 over that one leaf: its
/// shape, identity and closing roots), a tier file keyed by the leaf tier (two levels, the wrap's
/// identity its one upper identity), and the catalog its entries make in file order (each entry
/// a leaf of [`super::l1_catalog`] under [`W_LIST_CLASS_TAG`]). The join's catalog legs prove
/// each wrap's identity and closing roots members of the catalog's root, a constant of the join's
/// program; the join publishes each wrap's identity and the verifier compares it with the list's
/// entry of that leaf's tier. The range tier file's rule names the list's digest, so the key's pin
/// of the range tier file pins the list.
pub(crate) struct WList {
    file: super::designb_tier::TierFile,
    digest: [u8; 32],
    catalog: super::l1_catalog::Catalog,
}

impl WList {
    /// The list's rule: the tier rule of a wrap's chain (a three-level stop, so level 2 is never
    /// the last) and the W words.
    pub(crate) fn rule() -> Vec<u8> {
        let mut rule = super::designb_tier::TierFile::base_rule(
            LevelStop::Levels(3),
            ProofCompression::Four.last(),
        );
        rule.extend_from_slice(b" | design W leaf list: each leaf tier's closing wrap at level 2");
        rule
    }

    pub(crate) fn new(entries: Vec<super::designb_tier::TierEntry>) -> Result<Self, String> {
        let file = super::designb_tier::TierFile::new_at(1, Self::rule(), entries)?;
        Self::from_bytes(&file.to_bytes())
    }

    pub(crate) fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if cfg!(feature = "blake2b-320") {
            return Err("design W's list has 32-byte digests: refused under blake2b-320".into());
        }
        let file = super::designb_tier::TierFile::from_bytes(bytes)?;
        if file.first != 1 || file.rule != Self::rule() {
            return Err("the W list is not a W leaf list: refused".into());
        }
        if file.entries.is_empty() || file.entries.iter().any(|e| e.levels != 2) {
            return Err("a W list entry states no single wrap: refused".into());
        }
        file.holds_words(WPlanBits::of_format().wrap_words())
            .map_err(|e| format!("the W list: {e}"))?;
        // One wrap identity, one wrap: entries (of two leaf tiers) that share a wrap identity
        // state the same shape and closing roots.
        let mut by_id: std::collections::BTreeMap<Commitment, &super::designb_tier::TierEntry> =
            Default::default();
        for e in &file.entries {
            if let Some(p) = by_id.insert(e.upper_ids[0], e)
                && (p.last != e.last || p.last_roots != e.last_roots)
            {
                return Err(
                    "two W list entries state one wrap identity with another shape or closing \
                     roots: refused"
                        .into(),
                );
            }
        }
        let leaves: Vec<[u8; 32]> = file
            .entries
            .iter()
            .map(|e| super::l1_catalog::leaf_of(W_LIST_CLASS_TAG, &Self::entry_of(e)))
            .collect();
        Ok(Self {
            digest: super::designb_tier::TierFile::digest(bytes),
            catalog: super::l1_catalog::Catalog::build(&leaves),
            file,
        })
    }

    pub(crate) fn to_bytes(&self) -> Vec<u8> {
        self.file.to_bytes()
    }

    pub(crate) fn entries(&self) -> &[super::designb_tier::TierEntry] {
        &self.file.entries
    }

    pub(crate) fn digest(&self) -> [u8; 32] {
        self.digest
    }

    /// An entry for each distinct wrap shape, the first of the list that has it.
    pub(crate) fn shapes(&self) -> Vec<&super::designb_tier::TierEntry> {
        let mut shapes: Vec<&super::designb_tier::TierEntry> = Vec::new();
        for e in self.entries() {
            if !shapes.iter().any(|s| s.last == e.last) {
                shapes.push(e);
            }
        }
        shapes
    }

    fn entry_of(e: &super::designb_tier::TierEntry) -> super::l1_catalog::Entry {
        super::l1_catalog::Entry {
            id: w_digest(&e.upper_ids[0]),
            roots: e.last_roots.iter().map(w_digest).collect(),
        }
    }

    /// The list entry of the wrap `a` over a leaf of tier `l1`: two levels, the wrap's identity
    /// its one upper identity, its shape and its closing roots.
    pub(crate) fn entry_of_wrap(
        l1: super::l1_key::LastShape,
        a: &WlfmArtifacts,
    ) -> super::designb_tier::TierEntry {
        super::designb_tier::TierEntry {
            l1,
            levels: 2,
            upper_ids: vec![a.program_id],
            last: super::l1_key::LastShape::of(a),
            last_roots: a
                .stacks
                .iter()
                .flat_map(|s| s.roots.iter().copied())
                .collect(),
        }
    }

    /// A list entry the verifier uses: its wrap identity must be the one its stated shape and
    /// closing roots give under this verifier's own levers for the wrap (level 2 of a three-level
    /// stop, never the last), as the last level's is ([`levels::tier_last_artifacts`]).
    pub(crate) fn check_entry(e: &super::designb_tier::TierEntry) -> Result<(), String> {
        let id = e
            .upper_ids
            .first()
            .ok_or("a W list entry states no wrap identity: refused")?;
        let a = levels::tier_closing_artifacts(
            &e.last,
            e.last_roots.clone(),
            ProofCompression::Four.last(),
            2,
        )?;
        if &a.program_id != id {
            return Err(
                "a W list entry's wrap identity is not the one its shape and roots give: refused"
                    .into(),
            );
        }
        Ok(())
    }

    /// The join's catalog legs' catalog: no root constant (the legs' walked root is the join's
    /// last published word, [`w_bind_catalog_root`]), so the join's program depends on the list's
    /// depth alone, never on its contents.
    fn leg_catalog(&self) -> super::wlfm_leg::LegCatalog {
        super::wlfm_leg::LegCatalog {
            class_tag: W_LIST_CLASS_TAG,
            r1: None,
            depth: self.catalog.depth(),
        }
    }

    /// The catalog root's words the verifier supplies as the join's last published word.
    fn root_words(&self) -> Vec<super::LfmWord> {
        super::designb_tier::id_words(&w_commitment(self.catalog.root()))
    }

    /// The entry (and its index) of the leaf `leaf`'s tier, or a refusal by name.
    pub(crate) fn lookup(
        &self,
        leaf: &WlfmArtifacts,
    ) -> Result<(usize, &super::designb_tier::TierEntry), String> {
        let tier = super::designb_tier::level1_tier(leaf);
        let entry = self
            .file
            .lookup(&tier)
            .map_err(|e| format!("the leaf's tier is not in the W list: {e}"))?;
        let index = self
            .file
            .entries
            .iter()
            .position(|e| std::ptr::eq(e, entry))
            .ok_or("the W list entry has no index")?;
        Ok((index, entry))
    }

    /// The entry arena of the catalog leg over the wrap of list entry `index`.
    fn entry_arena(&self, index: usize) -> Vec<super::LfmWord> {
        super::wlfm_leg::leg_catalog_arena(
            &Self::entry_of(&self.file.entries[index]),
            index,
            &self.catalog.path(index),
        )
    }

    /// The range tier file's key for leaves `leaves`: their wraps' shapes (the list's entries of
    /// their tiers), leaf order.
    fn pair_key(&self, leaves: &[WlfmChild]) -> Result<super::l1_key::LastShape, String> {
        let shapes = leaves
            .iter()
            .map(|c| self.lookup(&c.artifacts).map(|(_, e)| e.last.clone()))
            .collect::<Result<Vec<_>, String>>()?;
        Ok(w_pair_key(&shapes))
    }
}

/// The W list the prover and the verifier read (`LAMBDA_DESIGNB_W_LIST`), refused by name.
pub(crate) fn w_list() -> Result<&'static WList, String> {
    static LIST: std::sync::OnceLock<Result<WList, String>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| WList::from_bytes(w_list_bytes()?))
        .as_ref()
        .map_err(Clone::clone)
}

/// The bytes [`w_list`] parses, read once a process.
fn w_list_bytes() -> Result<&'static [u8], String> {
    static BYTES: std::sync::OnceLock<Result<Vec<u8>, String>> = std::sync::OnceLock::new();
    let bytes = BYTES.get_or_init(|| {
        let path = super::bound_files::named("LAMBDA_DESIGNB_W_LIST")
            .ok_or("design W reads the release's W list: set LAMBDA_DESIGNB_W_LIST")?;
        std::fs::read(&path)
            .map_err(|e| format!("the W list {} does not read: {e}", path.display()))
    });
    bytes.as_deref().map_err(Clone::clone)
}

/// The digest of the list's bytes, which are not parsed for it; `None` when none is named.
pub(crate) fn w_list_unparsed_digest() -> Result<Option<[u8; 32]>, String> {
    if !super::bound_files::given("LAMBDA_DESIGNB_W_LIST") {
        return Ok(None);
    }
    Ok(Some(super::designb_tier::TierFile::digest(w_list_bytes()?)))
}

/// The W list's digest (of the bytes parsed); `None` when none is named or this build reads none.
#[cfg(feature = "canon-tiers")]
pub(crate) fn w_list_digest() -> Result<Option<[u8; 32]>, String> {
    if !super::designb_tier::TIER_KEY || !super::bound_files::given("LAMBDA_DESIGNB_W_LIST") {
        return Ok(None);
    }
    Ok(Some(w_list()?.digest()))
}

/// The W list's tier file a range leaf is covered on ([`levels`]' least-cover rule): the list's;
/// none in a W release build that reads no list yet (its leaves on natural tiers); else refused by
/// name.
pub(crate) fn w_list_file() -> Result<Option<&'static super::designb_tier::TierFile>, String> {
    #[cfg(test)]
    if let Some(file) = W_TEST_LIST.with(|l| l.get()) {
        return Ok(Some(file));
    }
    match w_list() {
        Ok(list) => Ok(Some(&list.file)),
        Err(_)
            if W_RELEASE.load(std::sync::atomic::Ordering::Relaxed)
                && !super::bound_files::given("LAMBDA_DESIGNB_W_LIST") =>
        {
            Ok(None)
        }
        Err(e) => Err(e),
    }
}

/// W's level 2 over range leaf `child`: its program and host prebuild, a tier-closing level that
/// is never the last (a three-level stop at level 2).
pub(crate) fn w_wrap_prebuild(
    child: &WlfmChild,
    bits: &WPlanBits,
    compression: ProofCompression,
) -> Result<(LfmProgram, WlfmPrebuild), String> {
    let (program, _) = levels::next_program(child, 2, bits.greedy_lean_tail)?;
    let pre = levels::prepare_level_program(
        &program,
        bits.rounds,
        (LevelStop::Levels(3), 2),
        compression.last(),
        levels::ChainKind::after(&child.artifacts),
    )?;
    Ok((program, pre))
}

fn w_wrap_child(bits: &WPlanBits, wrap: &WlfmArtifacts) -> WlfmChild {
    WlfmChild {
        artifacts: wrap.without_columns(),
        num_public_words: bits.wrap_words(),
        cap_mux: bits.cap_mux,
    }
}

/// The one catalog root every catalog leg of a W join walked to (`roots`, leaf order): each held
/// equal to the first, which the caller publishes.
pub(crate) fn w_bind_catalog_root(
    b: &mut super::builder::LfmBuilder,
    roots: &[super::edsl::WrapDigest],
) -> Result<super::edsl::WrapDigest, String> {
    let (first, rest) = roots
        .split_first()
        .ok_or("a W join walks no catalog root")?;
    for root in rest {
        for (got, want) in root.cells().iter().zip(first.cells()) {
            super::edsl::assert_word_eq(b, *got, *want);
        }
    }
    Ok(*first)
}

/// W's level-3 join over the closing wraps `wraps` (leaf order), each by a catalog leg of
/// `catalog` (its identity and closing roots hinted cells of an entry arena declared right after
/// its leg's arena, walked up its hinted path): the block's words bound and the bus closed, then
/// each leaf's columns digest, each leaf's identity, each wrap's identity (the entry's id cells,
/// the ones its statement absorbed), and the one catalog root every leg walked to (the verifier
/// supplies the pinned list's). Its arenas: each wrap's leg, then its entry
/// ([`WList::entry_arena`]).
fn w_join_program(
    bits: &WPlanBits,
    wraps: &[WlfmChild],
    catalog: &super::wlfm_leg::LegCatalog,
) -> Result<LfmProgram, String> {
    #[cfg(test)]
    JOINS_DERIVED.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let layout = bits.child_layout;
    let n = layout.total();
    if wraps.len() < 2
        || wraps
            .iter()
            .any(|w| w.num_public_words != bits.wrap_words())
    {
        return Err("the W join takes at least two wraps of the wrap word count".into());
    }
    let mut b = wlfm_leg_builder().with_cap_mux(CapMux::Packed);
    let mut legs = Vec::with_capacity(wraps.len());
    let mut carried = Vec::with_capacity(wraps.len());
    let mut ids = Vec::with_capacity(wraps.len());
    let mut roots = Vec::with_capacity(wraps.len());
    for (k, child) in wraps.iter().enumerate() {
        let arena = b.declare_arena(0);
        if arena as usize != 2 * k {
            return Err("the W join's arenas are not each wrap's leg then its entry".into());
        }
        let (mut leg, (id, root)) =
            super::wlfm_leg::emit_wlfm_leg_catalog(&mut b, child, arena, catalog)?;
        carried.push(leg.publics.split_off(n));
        legs.push(leg);
        ids.push(id);
        roots.push(root.ok_or("the W join's catalog states no root: its legs walk one")?);
    }
    bind_and_publish(&mut b, &legs, &layout, true);
    // Each leaf's columns digest in leaf order, then each leaf's identity (the range join's order).
    for range in [
        0..DIGEST_PUBLIC_WORDS,
        DIGEST_PUBLIC_WORDS..DIGEST_PUBLIC_WORDS + super::designb_tier::ID_WORDS,
    ] {
        for words in &carried {
            for w in &words[range.clone()] {
                let packed = b.pack_word([w.lanes[0], w.lanes[1], w.lanes[2], w.lanes[3]]);
                b.public(packed);
            }
        }
    }
    // Each wrap's identity, leaf order: compared with the W list's entry of its leaf's tier. Then
    // the catalog root both legs walked to: compared with the pinned list's.
    let root = w_bind_catalog_root(&mut b, &roots)?;
    for id in ids.iter().chain([&root]) {
        for &cell in id.cells() {
            b.public(cell);
        }
    }
    let program = finish_program(b)?;
    if program.arena_schema.lens.len() != 2 * wraps.len() {
        return Err("the W join's arenas are not each wrap's leg then its entry".into());
    }
    Ok(program)
}

/// The W coordinator: its own wrap prepared and committed on this card beside the leaves (the
/// worker's for its identity only: a PoC cost, the release list states it), the join prepared
/// and committed beside the local wrap's prove, the local wrap proved once the leaf is done, the
/// join over every wrap, and under compression 4 level 4 streamed beside the join's prove (as
/// today's join streams its wrap). `inputs`: each leaf's proof as `Proof(leaf, _)`, a worker's
/// wrap proof as `Proof(W_WRAP_TAG + leaf, _)`; pieces are ignored.
pub(crate) fn w_prove(
    leaves: Vec<WlfmChild>,
    local_leaf: usize,
    bits: WPlanBits,
    compression: ProofCompression,
    clock: Clock,
    inputs: mpsc::Receiver<JoinInput>,
    local_free: mpsc::Receiver<()>,
) -> Result<(WlfmProof, JoinPoints, JoinLevel), String> {
    // The last guard, whatever led here: no proof is made that every verifier refuses. A block without an
    // entry goes to one card before its leaves are proved ([`no_two_card_entries`]).
    if !has_pair_entry(&leaves)? {
        return Err(format!("{NO_PAIR_ENTRY}: no proof is made on two cards"));
    }
    let n = leaves.len();
    let (stop, last) = (compression.stop(), compression.last());
    let format = JoinFormat::compression(compression);
    clock.mark("w-wraps-prebuild-start");
    let leaves = &leaves;
    let bits = &bits;
    let (join_level, join_proof, points, next) = std::thread::scope(|scope| {
        // The router: the local leaf's arena pieces to the local wrap's streamed execution (the
        // stream ends with the local leaf's proof), every proof to this thread.
        let (piece_tx, piece_rx) = mpsc::channel::<(usize, Vec<super::LfmWord>)>();
        let (proof_tx, proof_rx) = mpsc::channel::<JoinInput>();
        scope.spawn(move || {
            let mut piece_tx = Some(piece_tx);
            for input in inputs.iter() {
                match input {
                    JoinInput::Piece(leaf, index, words) if leaf == local_leaf => {
                        if let Some(tx) = piece_tx.as_ref() {
                            let _ = tx.send((index, words));
                        }
                    }
                    JoinInput::Piece(..) => {}
                    JoinInput::Proof(leaf, proof) => {
                        if leaf == local_leaf {
                            piece_tx = None;
                        }
                        if proof_tx.send(JoinInput::Proof(leaf, proof)).is_err() {
                            break;
                        }
                    }
                }
            }
        });
        let (early_tx, early_rx) = mpsc::sync_channel::<WlfmPrebuild>(1);
        let local_child = leaves[local_leaf].clone();
        let mut stream =
            Some(scope.spawn(move || {
                w_stream_wrap(local_child, bits, W_WRAP_PROFILE, piece_rx, early_tx)
            }));
        let others = scope.spawn(move || {
            (0..n)
                .filter(|&leaf| leaf != local_leaf)
                .map(|leaf| {
                    let level = w_wrap_level(&leaves[leaf], bits, W_WRAP_PROFILE)?;
                    Ok::<_, String>((leaf, level.build.artifacts.without_columns()))
                })
                .collect::<Result<Vec<_>, String>>()
        });
        // The local wrap's prebuild committed on this card as soon as it exists (its identity
        // the join's program reads); none when the stream ended first (committed after it).
        let local_build = match early_rx.recv() {
            Ok(pre) => Some(pre.commit(StackPlace::Card)?),
            Err(_) => None,
        };
        clock.mark("w-local-wrap-built");
        let mut wrap_artifacts: Vec<Option<WlfmArtifacts>> = (0..n).map(|_| None).collect();
        let mut stream_out = None;
        let local_build = match local_build {
            Some(build) => {
                wrap_artifacts[local_leaf] = Some(build.artifacts.without_columns());
                Some(build)
            }
            None => {
                // No early prebuild: the stream's own, committed now.
                let mut streamed = stream
                    .take()
                    .ok_or("the W wrap stream was taken")?
                    .join()
                    .unwrap_or_else(|_| Err("the W wrap stream panicked".into()))?;
                let pre = streamed
                    .0
                    .1
                    .take()
                    .ok_or("the W wrap stream has no prebuild")?;
                let build = pre.commit(StackPlace::Card)?;
                wrap_artifacts[local_leaf] = Some(build.artifacts.without_columns());
                stream_out = Some(streamed);
                Some(build)
            }
        };
        for (leaf, a) in others
            .join()
            .unwrap_or_else(|_| Err("W wrap prebuild panicked".into()))?
        {
            wrap_artifacts[leaf] = Some(a);
        }
        clock.mark("w-wraps-prebuild-done");
        let wraps: Vec<WlfmChild> = wrap_artifacts
            .iter()
            .map(|a| a.as_ref().map(|a| w_wrap_child(bits, a)))
            .collect::<Option<Vec<_>>>()
            .ok_or("missing wrap artifacts")?;
        // Each wrap's W list entry (the list's wrap of its leaf's tier: the one this card built)
        // and the catalog the join's legs prove those entries members of.
        let list = w_list()?;
        let catalog = list.leg_catalog();
        let mut entry_words = Vec::with_capacity(n);
        for (leaf, wrap) in wraps.iter().enumerate() {
            let (index, entry) = list.lookup(&leaves[leaf].artifacts)?;
            let roots: Vec<_> = wrap
                .artifacts
                .stacks
                .iter()
                .flat_map(|s| s.roots.iter().copied())
                .collect();
            if entry.upper_ids[0] != wrap.artifacts.program_id || entry.last_roots != roots {
                return Err(format!(
                    "leaf {leaf}'s wrap is not the W list's of its tier"
                ));
            }
            entry_words.push(list.entry_arena(index));
        }
        // The join's program compiled once, at once: handed to its streamed execution, then
        // prepared and committed on this card beside it.
        let (program_tx, program_rx) = mpsc::sync_channel::<std::sync::Arc<LfmProgram>>(1);
        let join_build = {
            let wraps = wraps.clone();
            scope.spawn(move || {
                let program = std::sync::Arc::new(w_join_program(bits, &wraps, &catalog)?);
                clock.mark("w-join-compiled");
                let _ = program_tx.send(program.clone());
                let build = levels::prepare_level_program(
                    &program,
                    bits.rounds,
                    (stop, 3),
                    last,
                    levels::ChainKind::TierClosing,
                )?
                .commit(StackPlace::Card)?;
                clock.mark("w-join-prebuild-done");
                Ok::<_, String>((program, build))
            })
        };
        // The join's execution streamed over the wraps' pieces as they land, on a thread of its
        // own (the local wrap's prove starts as soon as the leaf's card is free): each entry at
        // once, the worker's wrap whole as its proof arrives, the local wrap's leg pieces as its
        // prove opens them (or whole from its proof when the pieces do not stream).
        let (feed_tx, feed_rx) = mpsc::channel::<WFeed>();
        let join_stream = {
            let wraps = wraps.clone();
            scope.spawn(move || {
                // The arenas, arena order (each wrap's leg, then its entry): a leg in its arena
                // marks' pieces (each leg whole when they are more than a streamed execution
                // lands), an entry whole.
                let leg_marks = wraps
                    .iter()
                    .map(super::wlfm_leg::leg_arena_marks)
                    .collect::<Result<Vec<_>, String>>()?;
                let split =
                    leg_marks.iter().map(Vec::len).sum::<usize>() + n <= levels::MAX_STREAM_PIECES;
                let mut marks = Vec::with_capacity(2 * n);
                for (m, e) in leg_marks.iter().zip(&entry_words) {
                    let last = *m.last().ok_or("a wrap leg without marks")?;
                    marks.push(if split { m.clone() } else { vec![last] });
                    marks.push(vec![e.len() as u32]);
                }
                let first: Vec<usize> = marks
                    .iter()
                    .scan(0, |at, m| {
                        let here = *at;
                        *at += m.len();
                        Some(here)
                    })
                    .collect();
                let mut queue: std::collections::VecDeque<(usize, Vec<super::LfmWord>)> =
                    entry_words
                        .into_iter()
                        .enumerate()
                        .map(|(leaf, words)| (first[2 * leaf + 1], words))
                        .collect();
                let program = program_rx
                    .recv()
                    .map_err(|_| "the W join's program never came".to_string())?;
                if marks.len() != program.arena_schema.lens.len() {
                    return Err("the W join's arenas are not each wrap's leg then its entry".into());
                }
                let mut arenas = Vec::new();
                for (arena, m) in marks.iter().enumerate() {
                    if m.last() != program.arena_schema.lens.get(arena) {
                        return Err(format!(
                            "the W join's arena {arena} marks end at {:?}, the arena at {:?}",
                            m.last(),
                            program.arena_schema.lens.get(arena)
                        ));
                    }
                    let mut start = 0;
                    for (k, &end) in m.iter().enumerate() {
                        arenas.push(super::executor::ArenaPiece {
                            arena: arena as u32,
                            start,
                            len: end - start,
                            group: first[arena] + k,
                        });
                        start = end;
                    }
                }
                clock.mark_with(
                    "w-join-stream-ready",
                    format_args!(" pieces={} split={split}", arenas.len()),
                );
                // Whether the local wrap's leg landed in its streamed pieces (its proof, which
                // follows its last piece, is then not landed again).
                let mut local_streamed = false;
                let pieces = std::iter::from_fn(|| {
                    loop {
                        if let Some(piece) = queue.pop_front() {
                            return Some(Ok(piece));
                        }
                        match feed_rx.recv().ok()? {
                            WFeed::Local(k, words) => {
                                if split {
                                    local_streamed = true;
                                    return Some(Ok((first[2 * local_leaf] + k, words)));
                                }
                            }
                            WFeed::Wrap(leaf, proof) => {
                                if leaf == local_leaf && local_streamed {
                                    continue;
                                }
                                let leg = 2 * leaf;
                                let words = match wlfm_leg_arena(&wraps[leaf], &proof) {
                                    Ok(words) => words,
                                    Err(e) => return Some(Err(e)),
                                };
                                if marks[leg].last().map(|&len| len as usize) != Some(words.len())
                                {
                                    return Some(Err(format!(
                                        "wrap {leaf}'s proof is not its leg arena's length"
                                    )));
                                }
                                let mut start = 0;
                                for (k, &end) in marks[leg].iter().enumerate() {
                                    queue.push_back((
                                        first[leg] + k,
                                        words[start..end as usize].to_vec(),
                                    ));
                                    start = end as usize;
                                }
                                clock.mark(format_args!("w-join-wrap-landed-{leaf}"));
                            }
                        }
                    }
                });
                let program = &*program;
                let (filled, times) = levels::stream_level_over_arenas(
                    program,
                    arenas,
                    program.hasher(crate::hash_pin::LEVELS_HASH_SOCKET),
                    pieces,
                    Instant::now(),
                    stream_opts(),
                    |piece| clock.mark(format_args!("w-join-piece-landed-{piece}")),
                )?;
                clock.mark_with(
                    "w-join-stream-done",
                    format_args!(
                        " pieces={} setup={:.6} first={:.6} last={:.6} execute_end={:.6} fill={:.6}",
                        times.pieces,
                        times.setup,
                        times.first,
                        times.last,
                        times.executed,
                        times.fill
                    ),
                );
                Ok::<_, String>(filled)
            })
        };
        let mut leaf_proofs: Vec<Option<WlfmProof>> = (0..n).map(|_| None).collect();
        let mut wraps_in = vec![false; n];
        let recv = |leaf_proofs: &mut Vec<Option<WlfmProof>>,
                    wraps_in: &mut Vec<bool>|
         -> Result<(), String> {
            match proof_rx.recv() {
                Ok(JoinInput::Proof(tag, proof))
                    if tag >= W_WRAP_TAG
                        && tag - W_WRAP_TAG < n
                        && tag - W_WRAP_TAG != local_leaf =>
                {
                    let leaf = tag - W_WRAP_TAG;
                    if std::mem::replace(&mut wraps_in[leaf], true) {
                        return Err("a W wrap proof arrived twice".to_string());
                    }
                    let _ = feed_tx.send(WFeed::Wrap(leaf, proof));
                }
                Ok(JoinInput::Proof(leaf, proof)) if leaf < n => leaf_proofs[leaf] = Some(proof),
                Ok(_) => return Err("a W proof for no leaf".to_string()),
                Err(_) => return Err("the W inputs ended before every proof".to_string()),
            }
            Ok(())
        };
        while leaf_proofs[local_leaf].is_none() {
            recv(&mut leaf_proofs, &mut wraps_in)?;
        }
        local_free
            .recv()
            .map_err(|_| "the coordinator's leaf ended before its prove returned")?;
        clock.mark("w-local-card-free");
        let streamed = match stream_out {
            Some(streamed) => streamed,
            None => stream
                .take()
                .ok_or("the W wrap stream was taken")?
                .join()
                .unwrap_or_else(|_| Err("the W wrap stream panicked".into()))?,
        };
        let local_proof = leaf_proofs[local_leaf]
            .as_ref()
            .ok_or("missing local leaf proof")?;
        // The local wrap's pieces to the join's stream as its prove opens them.
        let local_wrap_proof = {
            let (piece_tx, piece_rx) = mpsc::channel::<(usize, Vec<super::LfmWord>)>();
            let forward_tx = feed_tx.clone();
            let forward = scope.spawn(move || {
                for (k, words) in piece_rx {
                    let _ = forward_tx.send(WFeed::Local(k, words));
                }
            });
            let proved = w_prove_streamed_wrap(
                streamed,
                local_build,
                (&leaves[local_leaf], local_proof),
                clock,
                Some((&wraps[local_leaf], piece_tx)),
            );
            let _ = forward.join();
            let (proof, streamed_pieces) = proved?;
            if !streamed_pieces {
                clock.mark("w-local-wrap-pieces-not-streamed");
            }
            proof
        };
        clock.mark("w-local-wrap-proved");
        // Landed whole unless its pieces streamed (the join's stream then skips it).
        let _ = feed_tx.send(WFeed::Wrap(local_leaf, local_wrap_proof));
        wraps_in[local_leaf] = true;
        while !(leaf_proofs.iter().all(Option::is_some) && wraps_in.iter().all(|&w| w)) {
            recv(&mut leaf_proofs, &mut wraps_in)?;
        }
        drop(feed_tx);
        let leaf_all: Vec<WlfmProof> = leaf_proofs.into_iter().flatten().collect();
        clock.mark("w-wraps-in");
        let filled = join_stream
            .join()
            .unwrap_or_else(|_| Err("the W join's streamed execution panicked".into()))?;
        let (program, build) = join_build
            .join()
            .unwrap_or_else(|_| Err("the W join build panicked".into()))?;
        let program = std::sync::Arc::try_unwrap(program)
            .map_err(|_| "the W join's program is still shared")?;
        let join_level = Level { program, build };
        clock.mark("w-join-ready");
        mark_filled_level(&filled, clock, "join");
        // The leaf points beside the join's prove, from the words its execution published.
        let words = filled.public_words().to_vec();
        if words.len() != bits.join_words(n) {
            return Err("the W join publishes the wrong word count".into());
        }
        let points = {
            let children = leaves.to_vec();
            let words = words.clone();
            // The leaves' digests and identities end where the wraps' identities start.
            let cut = bits.leaf_words(n);
            JoinPoints {
                sets: vec![Vec::new(); n],
                beside: Some(std::thread::spawn(move || {
                    let claims = children
                        .iter()
                        .zip(&leaf_all)
                        .map(|(child, proof)| {
                            super::wlfm::wlfm_reduced_claims(&child.artifacts, proof)
                        })
                        .collect::<Result<Vec<_>, String>>()?;
                    leaf_points(&children, claims, &words[..cut])
                })),
            }
        };
        let (join_proof, next) = if join_level.build.artifacts.prep == WlfmPrep::Closing {
            let (proof, next) =
                w_prove_join_streaming(&join_level, filled, clock, format, n, bits)?;
            (proof, Some(next))
        } else {
            (
                prove_filled_level(&join_level, filled, clock, "join")?,
                None,
            )
        };
        if join_proof.public_words != words {
            return Err("the W join's proof publishes other words than its execution".into());
        }
        clock.mark("w-join-proved");
        Ok::<_, String>((join_level, join_proof, points, next))
    })?;
    let retained = JoinLevel {
        level: Some(Box::new(join_level)),
        clock,
        streamed_wrap: next.map(Box::new),
    };
    Ok((join_proof, points, retained))
}

/// Design W's level 2 and 3 by one process, over every leaf's proof: each later leaf's wrap proved
/// whole on this card, as its worker proves it, then [`w_prove`] as the first leaf's coordinator
/// (its leg pieces, sent as its prove opened them, already in the channel).
fn w_prove_alone(
    leaves: Vec<(WlfmChild, WlfmProof)>,
    bits: WPlanBits,
    compression: ProofCompression,
    clock: Clock,
    (inputs, received): (mpsc::Sender<JoinInput>, mpsc::Receiver<JoinInput>),
) -> Result<(WlfmProof, JoinPoints, JoinLevel), String> {
    let mut children = Vec::with_capacity(leaves.len());
    for (leaf, (child, proof)) in leaves.into_iter().enumerate() {
        let wrap = (leaf != 0)
            .then(|| {
                let level = w_wrap_level(&child, &bits, W_WRAP_PROFILE)?;
                prove_level_staged(&level, &[wlfm_leg_arena(&child, &proof)?], clock, "wrap")
            })
            .transpose()?;
        let wrap = wrap.map(|proof| JoinInput::Proof(W_WRAP_TAG + leaf, proof));
        for input in [Some(JoinInput::Proof(leaf, proof)), wrap]
            .into_iter()
            .flatten()
        {
            inputs
                .send(input)
                .map_err(|_| "the W inputs are closed".to_string())?;
        }
        children.push(child);
    }
    drop(inputs);
    let (free, freed) = mpsc::channel();
    free.send(())
        .map_err(|_| "the W card signal is closed".to_string())?;
    w_prove(children, 0, bits, compression, clock, received, freed)
}

/// W under compression 4: the closing join proved with level 4 streamed beside it, as
/// [`prove_filled_join`] streams today's wrap (level 4's program [`w_level4_program`]'s).
fn w_prove_join_streaming(
    level: &Level,
    filled: LfmFilled,
    clock: Clock,
    format: JoinFormat,
    leaves: usize,
    bits: &WPlanBits,
) -> Result<(WlfmProof, levels::StreamedNext), String> {
    let a = &level.build.artifacts;
    let public = filled.public_words().to_vec();
    let child = WlfmChild {
        artifacts: a.without_columns(),
        num_public_words: bits.join_words(leaves),
        cap_mux: bits.cap_mux,
    };
    if public.len() != child.num_public_words {
        return Err("the W join's words are not the join word count".into());
    }
    let (tx, rx) = mpsc::channel();
    let pieces = levels::LevelPieces::default();
    let opts = stream_opts();
    let t0 = Instant::now();
    std::thread::scope(|scope| {
        let streamed_child = child.clone();
        let next = scope.spawn(move || {
            levels::stream_next_level_beside(
                streamed_child,
                format.stop,
                4,
                format.last,
                rx,
                t0,
                opts,
                None,
                false,
            )
        });
        let proof = prove_filled_level_observed(level, filled, clock, "join", &|opened| {
            pieces.send(&child, &public, &tx, opened);
        });
        drop(tx);
        pieces.finish(4)?;
        let streamed = next.join().map_err(|_| "the streamed level 4 panicked")??;
        Ok((proof?, streamed))
    })
}

/// What reaches the W join's streamed execution: a piece of the local wrap's leg (its index in
/// the leg's arena marks), or a wrap's proof (landed whole; the local wrap's only when its pieces
/// did not stream).
enum WFeed {
    Local(usize, Vec<super::LfmWord>),
    Wrap(usize, WlfmProof),
}

/// The tag a worker's wrap proof takes in [`JoinInput::Proof`] under design W (leaf + tag).
pub(crate) const W_WRAP_TAG: usize = 1 << 20;

/// Design W's worker side: the wrap prepared and committed on this card beside the leaf.
pub(crate) fn w_wrap_level(
    child: &WlfmChild,
    bits: &WPlanBits,
    compression: ProofCompression,
) -> Result<Level, String> {
    let (program, pre) = w_wrap_prebuild(child, bits, compression)?;
    Ok(Level {
        program,
        build: pre.commit(StackPlace::Card)?,
    })
}

/// Design W's range tier file key: the wraps' shapes `shapes` in leaf order, one shape (each list
/// of wrap 0 then a separator then wrap 1's). The key's round form is wrap 0's; each later wrap's
/// round form is the second word of the LFM separator before its chunks (`u32::MAX` for none), so
/// every wrap's whole shape is in the key.
pub(crate) fn w_pair_key(shapes: &[super::l1_key::LastShape]) -> super::l1_key::LastShape {
    let mut key = super::l1_key::LastShape {
        lfm_chunks: Vec::new(),
        b3l: Default::default(),
        rounds: shapes[0].rounds,
    };
    for (k, t) in shapes.iter().enumerate() {
        if k > 0 {
            key.lfm_chunks
                .push(vec![u32::MAX, t.rounds.map_or(u32::MAX, u32::from)]);
        }
        key.lfm_chunks.extend(t.lfm_chunks.iter().cloned());
        for (list, part) in key.b3l.iter_mut().zip(&t.b3l) {
            if k > 0 {
                list.push(u32::MAX);
            }
            list.extend_from_slice(part);
        }
    }
    key
}

/// Design W's range tier file key of the wraps `wraps` (leaf order): their shapes.
pub(crate) fn w_wraps_key(wraps: &[WlfmArtifacts]) -> super::l1_key::LastShape {
    w_pair_key(
        &wraps
            .iter()
            .map(super::l1_key::LastShape::of)
            .collect::<Vec<_>>(),
    )
}

/// Design W's chain rule: the range rule plus the W words (the wrap at level 2, the join of the
/// wraps by catalog legs at 3, keyed by the wraps' shapes, every wrap's round form included), the
/// plan bits every W level is built under (`bits`), and the digest of the W list `list` the join's
/// catalog is made of (the key's pin of the range tier file pins the list).
pub(crate) fn w_rule(
    stop: LevelStop,
    last: LastLevel,
    leaves: usize,
    list: &[u8; 32],
    bits: &WPlanBits,
) -> Vec<u8> {
    let mut rule = super::designb_tier::TierFile::range_rule(stop, last, leaves);
    rule.extend_from_slice(
        format!(
            "{}a closing wrap a leaf at level 2 (never last), the join of the wraps \
             by catalog legs at level 3, keyed by the wraps' shapes (every wrap's round form) | {} \
             | W list {}",
            String::from_utf8_lossy(W_RULE_MARK),
            bits.rule_words(),
            list.iter().map(|b| format!("{b:02x}")).collect::<String>()
        )
        .as_bytes(),
    );
    rule
}

/// W's level above a closing join: its program, as the prover's prepared level 4 ([`w_prove`]).
fn w_level4_program(
    bits: &WPlanBits,
    join: &WlfmArtifacts,
    leaves: usize,
) -> Result<(WlfmChild, LfmProgram), String> {
    let child = WlfmChild {
        artifacts: join.without_columns(),
        num_public_words: bits.join_words(leaves),
        cap_mux: bits.cap_mux,
    };
    // The streamed level 4's program ([`levels::stream_next_level_beside`] at index 4).
    let (program, _) = levels::next_program(&child, 4, false)?;
    Ok((child, program))
}

/// Design W's wrap over leaf `child` built on the host as the prover's: its list entry (keyed
/// by the leaf's tier) and its artifacts.
pub(crate) fn w_release_wrap(
    bits: &WPlanBits,
    child: &WlfmChild,
) -> Result<(super::designb_tier::TierEntry, WlfmArtifacts), String> {
    let (program, _) = levels::next_program(child, 2, bits.greedy_lean_tail)?;
    let level = levels::build_level_admitting(
        program,
        bits.rounds,
        (LevelStop::Levels(3), 2),
        ProofCompression::Four.last(),
        levels::ChainKind::after(&child.artifacts),
    )?;
    let a = level.build.artifacts.without_columns();
    eprintln!("W RELEASE wrap: {}", levels::chain_census(&a)?);
    let entry = WList::entry_of_wrap(super::designb_tier::level1_tier(&child.artifacts), &a);
    Ok((entry, a))
}

/// Design W's release, a range leaf of rows by chip `rows` on the anchor plan `plan`: the
/// shape-only build the verifier derives a leaf with (the canonical tier of those rows, natural
/// in a W release build that reads no list yet), as the child a wrap is built over. The list's
/// leaves of the release census and its ceiling tiers (no block has them yet) are built so.
#[cfg(not(feature = "blake2b-320"))]
pub(crate) fn w_release_leaf_of_rows(
    plan: &WhirBlockPlan,
    rows: [usize; super::compiler::NUM_CHIPS],
) -> Result<WlfmChild, String> {
    let width = super::compiler::emit_rows(&[], 0, 0)
        .into_array()
        .map(|b| b.width);
    let leaf_rows = super::wlfm::ProgramRows {
        greedy_lean_tail: plan.greedy_lean_tail,
        lean_tail: levels::level_lean_tail(1),
        real: rows,
        width,
    };
    let bounds = cluster_bounds(plan)?;
    let build = levels::build_level_shape(
        &leaf_rows,
        level_rounds(plan),
        (LevelStop::DEFAULT, 1),
        LastLevel::pinned(),
        Some(bounds.leaves[0]),
    )?;
    Ok(leaf_child(plan, &build))
}

/// The range leaf of rows by chip `rows` with no block behind it, as the child a wrap is built over: the
/// format's plan bits, and `bound` for the statement a block's leaf is bound to, which no upper level's
/// program reads. On its own tier, whatever list this process reads.
#[cfg(all(feature = "designb-v3", not(feature = "blake2b-320")))]
pub(crate) fn leaf_of_rows(
    bits: &WPlanBits,
    rows: [usize; super::compiler::NUM_CHIPS],
    bound: Commitment,
) -> Result<WlfmChild, String> {
    levels::on_own_tiers(|| leaf_on_the_list(bits, rows, bound))
}

/// The range leaf of rows by chip `rows` bound to `bound`, on the tier a prover and a verifier choose: the
/// list's entry that covers it. Refused with [`levels::NO_ENTRY`] where none does.
#[cfg(all(feature = "designb-v3", not(feature = "blake2b-320")))]
fn leaf_on_the_list(
    bits: &WPlanBits,
    rows: [usize; super::compiler::NUM_CHIPS],
    bound: Commitment,
) -> Result<WlfmChild, String> {
    let rows = super::wlfm::ProgramRows {
        greedy_lean_tail: bits.greedy_lean_tail,
        lean_tail: levels::level_lean_tail(1),
        real: rows,
        width: super::compiler::emit_rows(&[], 0, 0)
            .into_array()
            .map(|b| b.width),
    };
    let build = levels::build_level_shape(
        &rows,
        bits.rounds,
        (LevelStop::DEFAULT, 1),
        LastLevel::pinned(),
        Some(bound),
    )?;
    Ok(WlfmChild {
        artifacts: build.artifacts.without_columns(),
        num_public_words: bits.child_layout.total(),
        cap_mux: bits.cap_mux,
    })
}

/// The pair file's key for two leaves of these rows by chip, under the list this process reads.
#[cfg(all(test, feature = "designb-v3", not(feature = "blake2b-320")))]
pub(crate) fn pair_of_rows(
    leaves: [[usize; super::compiler::NUM_CHIPS]; 2],
) -> Result<super::l1_key::LastShape, String> {
    let bits = WPlanBits::of_format();
    let leaves = leaves.map(|rows| leaf_on_the_list(&bits, rows, [0; 32]));
    let leaves: Result<Vec<_>, _> = leaves.into_iter().collect();
    w_list()?.pair_key(&leaves?)
}

/// Why the files for two cards that this process reads have no entries for the block of `plan`, or `None`
/// where they have: asked before a leaf is proved, from the rows the count pass gives each leaf, by the
/// functions a prover and a verifier choose a leaf's entry and look a pair up with. `too_large`: why leaf
/// `k` of so many tables cannot be taken, if it cannot. An error is a fault of the files, not of the block.
#[cfg(all(feature = "designb-v3", not(feature = "blake2b-320")))]
pub(crate) fn no_two_card_entries(
    plan: &WhirBlockPlan,
    too_large: impl Fn(usize, usize) -> Option<String>,
) -> Result<Option<String>, String> {
    if !w_on() {
        return Ok(None);
    }
    no_entries_for(&WPlanBits::of(plan), &leaf_rows(plan)?, too_large)
}

/// The rows by chip of each leaf of `plan`, and the statement it is bound to.
#[cfg(all(feature = "designb-v3", not(feature = "blake2b-320")))]
fn leaf_rows(plan: &WhirBlockPlan) -> Result<Vec<LeafRows>, String> {
    let bounds = cluster_bounds(plan)?;
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get());
    let workers = workers.div_ceil(bounds.leaves.len());
    let count = |leaf| {
        let counts = plan.count_parts(super::whir_block::PartsOf::Leaf(leaf), workers)?;
        let lean = plan.closed_block_builder().b3_lean();
        Ok::<_, String>(super::pieces::plan_pieces(&counts, lean)?.totals)
    };
    std::thread::scope(|scope| {
        let leaves = bounds.leaves.iter().enumerate();
        let counted: Vec<_> = leaves
            .map(|(leaf, &bound)| scope.spawn(move || Ok((count(leaf)?, bound))))
            .collect();
        let counted = counted.into_iter().map(|leaf| {
            let leaf = leaf.join();
            leaf.unwrap_or_else(|_| Err("a leaf's count panicked".into()))
        });
        counted.collect()
    })
}

#[cfg(all(feature = "designb-v3", not(feature = "blake2b-320")))]
type LeafRows = ([usize; super::compiler::NUM_CHIPS], Commitment);

/// [`no_two_card_entries`] for leaves of these rows by chip, each bound to its statement.
#[cfg(all(feature = "designb-v3", not(feature = "blake2b-320")))]
fn no_entries_for(
    bits: &WPlanBits,
    leaves: &[LeafRows],
    too_large: impl Fn(usize, usize) -> Option<String>,
) -> Result<Option<String>, String> {
    let mut children = Vec::with_capacity(leaves.len());
    for (k, &(rows, bound)) in leaves.iter().enumerate() {
        let child = match leaf_on_the_list(bits, rows, bound) {
            Ok(child) => child,
            Err(e) if e.contains(levels::NO_ENTRY) => return Ok(Some(format!("leaf {k}: {e}"))),
            Err(e) => return Err(e),
        };
        if let Some(why) = too_large(k, child.artifacts.table_num_vars.len()) {
            return Ok(Some(why));
        }
        children.push(child);
    }
    Ok((!has_pair_entry(&children)?).then(|| NO_PAIR_ENTRY.into()))
}

const NO_PAIR_ENTRY: &str = "the pair file has no entry for the wraps of its two leaves";

/// Whether the pair file has the entry a verifier takes the last level over `leaves` from.
fn has_pair_entry(leaves: &[WlfmChild]) -> Result<bool, String> {
    let pair = w_list()?.pair_key(leaves)?;
    let pairs = super::designb_tier::required_range_tiers()?;
    Ok(pairs.lookup(&pair).is_ok())
}

/// The public words of a range leaf.
#[cfg(all(feature = "designb-v3", not(feature = "blake2b-320")))]
pub(crate) fn leaf_words() -> usize {
    WPlanBits::of_format().child_layout.total()
}

/// Design W's release from rows: the plan of block `input` (two or more ranges under
/// `topology`), its leaf count, and its W plan bits (the release holds them equal to its range
/// files').
#[cfg(not(feature = "blake2b-320"))]
pub(crate) fn w_release_anchor(
    elf: &[u8],
    input: &[u8],
    topology: &std::path::Path,
    key: &super::verifier_key::VerifierKey,
) -> Result<(WhirBlockPlan, usize, WPlanBits), String> {
    let (plan, leaves) = anchor_plan(elf, input, topology, key)?;
    let bits = WPlanBits::of(&plan);
    Ok((plan, leaves, bits))
}

/// Design W's range tier file entry over the wraps `wraps` (leaf order; their list `list`): the
/// join of catalog legs and the levels above it built on the host as the prover's, keyed by the
/// wraps' shapes. `None` for a pair whose chain goes on past level 4: no entry states one. With `old`, a
/// rebuild of that entry: its last level is held to it.
pub(crate) fn w_release_join(
    bits: &WPlanBits,
    wraps: &[WlfmArtifacts],
    list: &WList,
    compression: ProofCompression,
    old: Option<super::designb_tier::OldEntry<'_>>,
) -> Result<Option<super::designb_tier::TierEntry>, String> {
    let (stop, last) = (compression.stop(), compression.last());
    let children: Vec<WlfmChild> = wraps.iter().map(|a| w_wrap_child(bits, a)).collect();
    let key = w_wraps_key(wraps);
    let join = levels::build_level_admitting(
        w_join_program(bits, &children, &list.leg_catalog())?,
        bits.rounds,
        (stop, 3),
        last,
        levels::ChainKind::TierClosing,
    )?;
    eprintln!(
        "W RELEASE join: {}",
        levels::chain_census(&join.build.artifacts)?
    );
    let mut upper_ids = vec![join.build.artifacts.program_id];
    let mut top = join.build.artifacts.without_columns();
    let holds_old = |program: &LfmProgram, index, kind| {
        old.map_or(Ok(()), |old| {
            levels::holds_old_last(program, bits.rounds, (stop, index), kind, old)
        })
    };
    if top.prep != WlfmPrep::Closing {
        holds_old(&join.program, 3, levels::ChainKind::TierClosing)?;
    }
    drop(join);
    let mut levels_n = 3u8;
    if top.prep == WlfmPrep::Closing {
        let (child, program) = w_level4_program(bits, &top, wraps.len())?;
        let level = levels::build_level_admitting(
            program,
            bits.rounds,
            (stop, 4),
            last,
            levels::ChainKind::after(&child.artifacts),
        )?;
        eprintln!(
            "W RELEASE level 4: {}",
            levels::chain_census(&level.build.artifacts)?
        );
        if level.build.artifacts.prep == WlfmPrep::Closing {
            return Ok(None);
        }
        let kind = levels::ChainKind::after(&child.artifacts);
        holds_old(&level.program, 4, kind)?;
        upper_ids.push(level.build.artifacts.program_id);
        top = level.build.artifacts.without_columns();
        levels_n = 4;
    }
    if top.prep != WlfmPrep::ClosingHost {
        return Err(format!(
            "the W chain's level {levels_n} is under {:?}, not host-verified on its roots",
            top.prep
        ));
    }
    Ok(Some(super::designb_tier::TierEntry {
        l1: key,
        levels: levels_n,
        upper_ids,
        last: super::l1_key::LastShape::of(&top),
        last_roots: top
            .stacks
            .iter()
            .flat_map(|s| s.roots.iter().copied())
            .collect(),
    }))
}

/// The wraps the list entries `entries` state, each held to its identity: from its shape and closing roots.
pub(crate) fn w_wraps_of(
    entries: &[&super::designb_tier::TierEntry],
) -> Result<Vec<WlfmArtifacts>, String> {
    entries
        .iter()
        .map(|e| {
            WList::check_entry(e)?;
            levels::tier_closing_artifacts(
                &e.last,
                e.last_roots.clone(),
                ProofCompression::Four.last(),
                2,
            )
        })
        .collect()
}

/// ★ The release: design W's range entry `old` rebuilt from its key (a pair of wrap shapes) and the
/// W list `list` alone, and held to it ([`levels::holds_old_last`]): each wrap's artifacts from its list entry's stated shape and closing roots,
/// one wrap standing for its shape, as [`super::lean_plan::w_range_tier_build`] takes them. The
/// join above them is closing, so no shape of it is stated: it is built, and only the last level
/// of the chain is recut.
#[cfg(not(feature = "blake2b-320"))]
pub(crate) fn w_range_entry_of_list(
    bits: &WPlanBits,
    old: super::designb_tier::OldEntry<'_>,
    list: &WList,
    leaves: usize,
    compression: ProofCompression,
) -> Result<super::designb_tier::TierEntry, String> {
    let shapes = list.shapes();
    if leaves != 2 {
        return Err(format!("a W range entry is a pair of wraps, not {leaves}"));
    }
    let (a, b) = shapes
        .iter()
        .flat_map(|a| shapes.iter().map(move |b| (*a, *b)))
        .find(|(a, b)| w_pair_key(&[a.last.clone(), b.last.clone()]) == old.entry.l1)
        .ok_or("no pair of the W list's wraps has the entry's key")?;
    w_release_join(bits, &w_wraps_of(&[a, b])?, list, compression, Some(old))?
        .ok_or_else(|| "the pair's chain goes on past level 4".into())
}

/// Design W's verifier after the leaves: each leaf's identity after the leaves' digests (as the
/// W join publishes them), the last level looked up by the leaves' tier pair in the pinned range
/// tier file (no join program, no join digest derived), the final proof decoded and verified.
#[allow(clippy::too_many_arguments)]
fn check_w_range(
    plan: &mut WhirBlockPlan,
    children: &[WlfmChild],
    mut digests: Vec<super::LfmWord>,
    points: &LeafPoints,
    wire: &[u8],
    compression: ProofCompression,
    tier_build: Option<(&mut Option<RangeTierBuilt>, bool)>,
    lap: &mut super::verify_stamps::Lap,
) -> Result<(), Refused> {
    let leaves = children.len();
    let (stop, last) = (compression.stop(), compression.last());
    if let Some((out, _)) = tier_build {
        // The release builds the W list, then the range tier file, from these leaves
        // ([`super::lean_plan::range_tier_build`]); the key is the wraps' shapes when a W list is
        // set (a tamper's lookup), else the leaves' tiers.
        let tier = match w_list() {
            Ok(list) => list.pair_key(children)?,
            Err(_) => w_pair_key(
                &children
                    .iter()
                    .map(|c| super::designb_tier::level1_tier(&c.artifacts))
                    .collect::<Vec<_>>(),
            ),
        };
        *out = Some(RangeTierBuilt {
            tier,
            leaves,
            entry: None,
            w: Some((WPlanBits::of(plan), children.to_vec())),
        });
        return Ok(());
    }
    super::last_level::refuse_w_before_grind(last)?;
    if points.len() != leaves {
        return Err(format!(
            "a W range file carries each leaf's points only, not {} sets",
            points.len()
        )
        .into());
    }
    for child in children {
        digests.extend(super::designb_tier::id_words(&child.artifacts.program_id));
    }
    // Each wrap's identity: the W list's entry of its leaf's tier (the join publishes the
    // identity its catalog leg proved a member, the words decoded here are the list's).
    let list = w_list()?;
    for child in children {
        let (_, entry) = list.lookup(&child.artifacts)?;
        WList::check_entry(entry)?;
        digests.extend(super::designb_tier::id_words(&entry.upper_ids[0]));
    }
    // The catalog root the join's legs walked to: the pinned list's, computed here from its
    // entries (the list's digest is named by the pinned range file's rule, checked below).
    digests.extend(list.root_words());
    let file = super::designb_tier::required_range_tiers()?;
    if file.first != 2
        || file.rule != w_rule(stop, last, leaves, &list.digest, &WPlanBits::of(plan))
    {
        return Err("the range tier file is not the W chain rule's of this W list: refused".into());
    }
    file.holds_words(range_file_words(true, leaves))
        .map_err(|e| format!("the range tier file: {e}"))?;
    let key = list.pair_key(children)?;
    let entry = file
        .lookup(&key)
        .map_err(|e| format!("the range wraps' shape pair is not in the release's W file: {e}"))?;
    let final_artifacts = levels::tier_last_artifacts(entry, last)?;
    lap.stamp("range W lookup");
    super::last_level::check_block_form(&final_artifacts)?;
    let (words, state) = tight_public_words(plan, &digests);
    let proof = decode_tight(wire, &TightShape::of(&final_artifacts)?, words, state)?;
    lap.stamp("range decode final proof");
    verify_wlfm(&final_artifacts, &proof, &proof.public_words).map_err(range_wrap_refused)?;
    lap.stamp("range check final proof");
    if !top_claims(plan, &proof.public_words[..plan.top_layout().total()]) {
        return Err(Refused::at_last_proof(
            "the range wrap does not claim this block",
        ));
    }
    lap.stamp("range check claims");
    plan.keep_verified_roots();
    Ok(())
}

/// The refusal of a two-card file by its last proof's check.
fn range_wrap_refused(why: String) -> Refused {
    Refused::by_check(&why, format!("the range wrap does not verify: {why}"))
}

/// Design W: a wrap's execution streamed over its leaf's arena pieces beside the leaf's prove,
/// its prebuild handed to `early` as soon as it exists (to be committed on the card at once).
pub(crate) struct WStreamedWrap(levels::StreamedNext);

pub(crate) fn w_stream_wrap(
    child: WlfmChild,
    bits: &WPlanBits,
    compression: ProofCompression,
    pieces: mpsc::Receiver<(usize, Vec<super::LfmWord>)>,
    early: mpsc::SyncSender<WlfmPrebuild>,
) -> Result<WStreamedWrap, String> {
    levels::stream_next_level_beside(
        child,
        LevelStop::Levels(3),
        2,
        compression.last(),
        pieces,
        Instant::now(),
        stream_opts(),
        Some(early),
        bits.greedy_lean_tail,
    )
    .map(WStreamedWrap)
}

/// Where a streamed wrap's leg pieces go (each its index in the leg's arena marks).
pub(crate) type WPieces = mpsc::Sender<(usize, Vec<super::LfmWord>)>;

/// The streamed wrap proved on `build` (its early-committed prebuild): its streamed execution, or,
/// when it did not stream, an execution over the leaf's arena. With `observed` (the wrap as a
/// child, and where its leg's pieces go), a streamed wrap's leg pieces are sent as its prove opens
/// them (the next level's streamed pieces); the flag says they were.
pub(crate) fn w_prove_streamed_wrap(
    streamed: WStreamedWrap,
    build: Option<WlfmBuild>,
    leaf: (&WlfmChild, &WlfmProof),
    clock: Clock,
    observed: Option<(&WlfmChild, WPieces)>,
) -> Result<(WlfmProof, bool), String> {
    let (program, prebuild, execution) = streamed.0;
    let build = match (build, prebuild) {
        (Some(build), _) => build,
        (None, Some(pre)) => pre.commit(StackPlace::Card)?,
        (None, None) => return Err("the W wrap has no build".into()),
    };
    let level = Level { program, build };
    let (proof, sent) = match (execution, observed) {
        (Some((filled, _)), Some((child, tx))) => {
            mark_filled_level(&filled, clock, "wrap");
            let public = filled.public_words().to_vec();
            let pieces = levels::LevelPieces::default();
            let proof = prove_filled_level_observed(&level, filled, clock, "wrap", &|opened| {
                pieces.send(child, &public, &tx, opened);
            })?;
            drop(tx);
            pieces.finish(3)?;
            (proof, true)
        }
        (Some((filled, _)), None) => {
            mark_filled_level(&filled, clock, "wrap");
            (prove_filled_level(&level, filled, clock, "wrap")?, false)
        }
        (None, _) => {
            clock.mark("w-wrap-not-streamed");
            let arena = wlfm_leg_arena(leaf.0, leaf.1)?;
            (prove_level_staged(&level, &[arena], clock, "wrap")?, false)
        }
    };
    clock.mark("w-wrap-proved");
    Ok((proof, sent))
}

#[cfg(test)]
mod w_tests {
    use super::*;

    /// Design W: entries of two leaf tiers may share a wrap (one identity, one shape and roots);
    /// two entries that state one wrap identity with another closing root or shape are refused.
    #[test]
    fn a_w_list_refuses_one_wrap_identity_with_two_wraps() {
        use super::super::designb_tier::TierEntry;
        // Eight groups, the last a wrap's public words: 9, on 16 rows.
        let shape = |x: u32| crate::lfm::l1_key::LastShape {
            lfm_chunks: [vec![vec![x]; 7], vec![vec![16]]].concat(),
            b3l: Default::default(),
            rounds: Some(3),
        };
        let entry = |leaf: u32, id: u8, wrap: u32, root: u8| TierEntry {
            l1: shape(leaf),
            levels: 2,
            upper_ids: vec![[id; 32]],
            last: shape(wrap),
            last_roots: vec![[root; 32]],
        };
        WList::new(vec![
            entry(64, 1, 8, 7),
            entry(128, 1, 8, 7),
            entry(256, 2, 16, 9),
        ])
        .expect("two leaf tiers of one wrap");
        for (other, what) in [
            (entry(128, 1, 8, 6), "root"),
            (entry(128, 1, 16, 7), "shape"),
        ] {
            let e = WList::new(vec![entry(64, 1, 8, 7), other])
                .err()
                .unwrap_or_else(|| panic!("one identity, another {what}: accepted"));
            assert!(e.contains("one wrap identity"), "{e}");
        }
        let mut other = entry(64, 1, 8, 7);
        other.last.lfm_chunks[7] = vec![8];
        let e = WList::new(vec![entry(32, 2, 8, 7), other]).err();
        let e = e.expect("a block's words, not a wrap's");
        assert!(
            e.contains("tier entry 1 has 8 rows for the public words"),
            "{e}"
        );
    }

    /// ★ The words a range file's last level publishes are the ones the range verifier derives: over two
    /// leaves 16, and under design W 18. A file whose entries state another table is refused, a
    /// one-card file's 8 too.
    #[test]
    fn a_range_files_public_words_follow_from_its_leaves() {
        use super::super::designb_tier::{TierEntry, TierFile};
        assert_eq!(
            (range_file_words(false, 2), range_file_words(true, 2)),
            (16, 18)
        );
        let shape = |rows: u32| crate::lfm::l1_key::LastShape {
            lfm_chunks: vec![vec![rows]; 8],
            b3l: Default::default(),
            rounds: Some(3),
        };
        let file = |rows: u32| {
            let entry = TierEntry {
                l1: shape(64),
                levels: 4,
                upper_ids: vec![[1; 32]; 2],
                last: shape(rows),
                last_roots: vec![[2; 32]],
            };
            TierFile::new_at(2, b"rule".to_vec(), vec![entry]).unwrap()
        };
        for (w, rows) in [(false, 16), (true, 32)] {
            let words = range_file_words(w, 2);
            file(rows).holds_words(words).expect("its own table");
            for other in [8, rows / 2, rows * 2] {
                let e = file(other).holds_words(words).unwrap_err();
                assert!(e.contains("rows for the public words"), "{e}");
            }
        }
    }

    /// ★ Design W's ceiling tiers (completeness): a range leaf above every observed list entry is
    /// padded to the least ceiling tier that holds it (one-card U's rule above the observed
    /// leaf's rows), and a leaf above every ceiling is refused by name. The leaves are built from
    /// rows as the release builds its list ([`w_release_leaf_of_rows`]'s shape-only build, the
    /// verifier's derivation of a leaf), on this thread's test list.
    #[cfg(all(feature = "designb-v3", not(feature = "blake2b-320")))]
    #[test]
    fn a_w_leaf_above_the_list_pads_to_a_ceiling_and_above_every_ceiling_is_refused() {
        use super::super::designb_tier::{TierEntry, TierFile, level1_tier, tier_bytes, tier_rows};
        let width = super::super::compiler::emit_rows(&[], 0, 0)
            .into_array()
            .map(|b| b.width);
        let leaf = |rows: [usize; super::super::compiler::NUM_CHIPS]| {
            let r = super::super::wlfm::ProgramRows {
                greedy_lean_tail: false,
                lean_tail: levels::level_lean_tail(1),
                real: rows,
                width,
            };
            levels::build_level_shape(
                &r,
                Some(3),
                (LevelStop::DEFAULT, 1),
                LastLevel::pinned(),
                Some([7u8; 32]),
            )
            .map(|b| level1_tier(&b.artifacts))
        };
        // A census leaf's rows by chip (block 25348477's leaf 0: LFM chips 0-7, then B3L, MUX,
        // CAP, CAP_READ).
        let a = [
            30721, 336211, 1237439, 49640, 240763, 392724, 383346, 53, 106264, 444727, 0, 0, 0,
        ];
        let scaled = |f: f64| a.map(|x| (x as f64 * f).ceil() as usize);
        let observed = leaf(a).expect("the observed leaf");
        // The list: the observed leaf and the ceilings above it (rungs to 4x), one entry a tier.
        let mut entries: std::collections::BTreeMap<Vec<u8>, TierEntry> = Default::default();
        for rows in super::super::whir_block::lean_plan::TierBuilder::ceiling_candidates(&[a], 8, 0)
        {
            let t = leaf(rows).expect("a ceiling leaf");
            entries.entry(tier_bytes(&t)).or_insert_with(|| TierEntry {
                l1: t.clone(),
                levels: 2,
                upper_ids: vec![*blake3::hash(&tier_bytes(&t)).as_bytes()],
                last: t,
                last_roots: Vec::new(),
            });
        }
        assert!(
            entries.contains_key(&tier_bytes(&observed)),
            "rung 0 is the observed leaf"
        );
        assert!(
            entries.len() >= 3,
            "the ceilings add tiers above the observed leaf"
        );
        // (A level's tier choice is cached by its rows: the leaves below are built under the
        // list only, never naturally first.)
        let file: &'static TierFile = Box::leak(Box::new(
            TierFile::new(b"test W list".to_vec(), entries.into_values().collect()).unwrap(),
        ));
        W_TEST_LIST.with(|l| l.set(Some(file)));
        let padded = leaf(scaled(1.3));
        let refused = leaf(scaled(5.0));
        W_TEST_LIST.with(|l| l.set(None));
        let padded = padded.expect("a leaf above the observed one pads to a ceiling");
        assert!(
            file.lookup(&padded).is_ok(),
            "the padded leaf takes a list tier"
        );
        // The observed tier is the list's least: the cover passed it, so it holds no larger leaf.
        assert_ne!(
            padded, observed,
            "the observed tier does not hold the larger leaf"
        );
        assert!(tier_rows(&padded) > tier_rows(&observed));
        let e = refused.expect_err("a leaf above every ceiling");
        assert!(
            e.contains("range leaf") && e.contains("the release needs a ceiling tier above it"),
            "{e}"
        );
    }

    /// The rule an import holds a two-card release to is the format's alone, the same for every program
    /// and output, and its text is pinned: a change of it is a change of the files' format.
    #[cfg(feature = "designb-v3")]
    #[test]
    fn the_w_rule_is_the_formats_text() {
        const TEXT: &str = "design B tier chain v2 | stop Wrap { polys: 2 } | last LastLevel { evaluated: \
            true, first_fold: Some(4), final_poly: Vars(9), rate: Eight, shrink: Some(2), \
            argue_bin: Some(30), grind: Some(27) } | levers WlfmLevers { prep: Evaluated, \
            final_poly: Vars(9), fold: None, first_fold: Some(4), shrink: Some(2), argue_bin: \
            Some(30), grind: Some(27), cuts: ChipCuts {}, witness_mult: false } | canon \
            2616e2d4d421177451b0165c56f8862a975203a41b97a84f32e6e44e6548b151 | lean tail \
            Some(16) / None | last level recut v1: heads and selects one table each, rounds in \
            2^18 chunks and one rounded remainder, where its body is bounded at 300000 bytes \
            or more | range join level 2 | leaves 2 | design W: a closing wrap a leaf at level \
            2 (never last), the join of the wraps by catalog legs at level 3, keyed by the \
            wraps' shapes (every wrap's round form) | plan bits: top 4 child layout \
            BlockLayout { state_words: 2, has_sum: true } cap \
            mux Some(Packed) greedy lean tail false rounds Some(3) | W list \
            82251ccb74df6f1b0a2fc33f79ec0f06c83d199383f116542a7d454054c2b15d";
        let three = ProofCompression::Three;
        let hex = TEXT.rsplit(' ').next().unwrap();
        let list: [u8; 32] =
            std::array::from_fn(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap());
        let bits = WPlanBits::of_format();
        let rule = w_rule(three.stop(), three.last(), 2, &list, &bits);
        assert_eq!(String::from_utf8(rule).unwrap(), TEXT);
    }

    /// Design W: the range tier file's key holds every wrap's whole shape, its round form included
    /// (two wrap pairs that differ only in wrap 1's round form have two keys), and the W rule states
    /// the plan bits every W level is built under (other bits, another rule).
    #[test]
    fn the_w_key_holds_every_wraps_rounds_and_the_rule_its_plan_bits() {
        let shape = |rounds: Option<u8>| crate::lfm::l1_key::LastShape {
            lfm_chunks: vec![vec![64], vec![32, 16]],
            b3l: [vec![8], vec![], vec![], vec![], vec![], vec![], vec![]],
            rounds,
        };
        let a = w_pair_key(&[shape(Some(3)), shape(Some(3))]);
        let b = w_pair_key(&[shape(Some(3)), shape(Some(4))]);
        let c = w_pair_key(&[shape(Some(3)), shape(None)]);
        assert_ne!(a, b, "wrap 1's round form is not in the key");
        assert_ne!(a, c, "wrap 1's absent round form is not in the key");
        assert_ne!(b, c, "two round forms of wrap 1 share a key");
        assert_eq!(
            a,
            w_pair_key(&[shape(Some(3)), shape(Some(3))]),
            "the key is a function"
        );
        let bits = WPlanBits {
            top: 12,
            child_layout: BlockLayout {
                state_words: 2,
                has_sum: true,
            },
            cap_mux: None,
            greedy_lean_tail: false,
            rounds: Some(3),
        };
        let list = [7u8; 32];
        let rule =
            |bits: &WPlanBits| w_rule(LevelStop::Levels(3), LastLevel::pinned(), 2, &list, bits);
        assert_eq!(rule(&bits), rule(&bits), "the rule is a function");
        // The plan bits' words are the release W tier files'.
        assert_eq!(
            bits.rule_words(),
            "plan bits: top 12 child layout BlockLayout { state_words: 2, \
             has_sum: true } cap mux None greedy lean tail false rounds Some(3)"
        );
        for other in [
            WPlanBits {
                rounds: None,
                ..bits
            },
            WPlanBits {
                greedy_lean_tail: true,
                ..bits
            },
            WPlanBits { top: 13, ..bits },
            WPlanBits {
                cap_mux: Some(CapMux::Packed),
                ..bits
            },
        ] {
            assert_ne!(
                rule(&bits),
                rule(&other),
                "the rule does not state {other:?}"
            );
        }
    }

    /// Design W is chosen by the pinned range tier file's rule, never by an environment word: a W rule
    /// is one, a U range rule is not; the W file's inner version is its own, and the retired PoC
    /// version (0x97) is refused at the header by name.
    #[test]
    fn w_is_chosen_by_the_rule_and_the_poc_version_is_refused_by_name() {
        use crate::lfm::last_level::{
            CLUSTER_COMPRESSION_FILE_VERSION_W_POC, earlier_format_refusal,
        };
        let bits = WPlanBits {
            top: 12,
            child_layout: BlockLayout {
                state_words: 2,
                has_sum: true,
            },
            cap_mux: None,
            greedy_lean_tail: false,
            rounds: Some(3),
        };
        let stop = LevelStop::Levels(3);
        let last = LastLevel::pinned();
        assert!(is_w_rule(&w_rule(stop, last, 2, &[1u8; 32], &bits)));
        assert!(!is_w_rule(
            &super::super::designb_tier::TierFile::range_rule(stop, last, 2)
        ));
        assert!(
            !is_w_rule(&WList::rule()),
            "the W list's rule is not a range W rule"
        );
        assert_ne!(
            CLUSTER_COMPRESSION_FILE_VERSION_W,
            CLUSTER_COMPRESSION_FILE_VERSION
        );
        assert_ne!(
            CLUSTER_COMPRESSION_FILE_VERSION_W,
            CLUSTER_COMPRESSION_FILE_VERSION_W_POC
        );
        assert_eq!(CLUSTER_COMPRESSION_FILE_VERSION_W_POC, 0x97);
        assert!(earlier_format_refusal(CLUSTER_COMPRESSION_FILE_VERSION_W).is_none());
        let refusal = earlier_format_refusal(0x97).expect("the PoC version is refused by name");
        assert!(refusal.contains("design W PoC"), "{refusal}");
    }
}

/// The choice of one card for a block that two cards cannot prove, with the VM's own files read as a prover
/// reads a package's.
#[cfg(all(
    test,
    feature = "designb-v3",
    not(feature = "blake2b-320"),
    not(feature = "test-security")
))]
mod one_card_tests {
    use super::super::{bound_files, designb_tier::tier_rows, ladder};
    use super::*;

    const ZERO: Commitment = [0; 32];

    /// Statements of made-up table counts, each `KIND:height:tables`: tables of one kind, of several with a
    /// lookup each, and of calls.
    const STATEMENTS: [&str; 4] = [
        "KECCAK_RND:16:8",
        "CPU:21:8,LT:21:6,SHIFT:21:6,BYTEWISE:21:6,MEMW_R:21:4,BRANCH:21:4",
        "SHA256_ROUND:17:32,SHA256_SCHEDULE:17:32,SHA256:17:4",
        "KECCAK_W:17:6,KECCAK_RND:16:8,COPY_W:20:12",
    ];

    /// Runs the test `name` in a process of its own that reads the VM's two files; `true` in it.
    fn with_the_vms_files(name: &str) -> bool {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/src/lfm/ladder/two-cards-3.");
        let [pairs, list] = ["pairs", "list"].map(|file| format!("{dir}{file}"));
        let name = format!("lfm::cluster_levels::one_card_tests::{name}");
        let vars = [
            ("LAMBDA_DESIGNB_RANGE_TIERS", pairs.as_ref()),
            ("LAMBDA_DESIGNB_W_LIST", list.as_ref()),
        ];
        bound_files::alone(&name, &vars)
    }

    /// ★ One result for each reason, and none where there is none.
    /// - A leaf whose rows are fewer than the largest size's in all, and more in one chip: no entry. It is a
    ///   half of a statement at the format's cap on Keccak rounds.
    /// - The wraps of the two largest sizes: no pair, in either order and of the largest with itself.
    /// - A worker's leaf of too many tables, whose pair has an entry.
    #[test]
    fn a_block_without_entries_is_named_before_a_leaf_is_proved() {
        if !with_the_vms_files("a_block_without_entries_is_named_before_a_leaf_is_proved") {
            return;
        }
        assert!(w_on());
        let bits = WPlanBits::of_format();
        let any = |_, _| None;
        let why = |leaves: [[usize; super::super::compiler::NUM_CHIPS]; 2]| {
            no_entries_for(&bits, &leaves.map(|rows| (rows, ZERO)), any).expect("the files read")
        };
        let sizes = ladder::two_card_sizes();
        // The first ten are for any mix of tables, each twice the groups of the one before.
        let (small, block, a, b) = (sizes[0], sizes[200], sizes[8], sizes[9]);
        for leaves in [
            [small, small],
            [small, block],
            [block, block],
            [b, small],
            [small, b],
            [a, a],
        ] {
            assert_eq!(why(leaves), None);
        }

        let keccak = [
            3353319, 30481384, 113364448, 4070480, 26067329, 39381474, 35015025, 5, 9972344,
            36954690, 0, 0, 0,
        ];
        let rows = |rows| {
            let leaf = leaf_of_rows(&bits, rows, ZERO).unwrap();
            tier_rows(&super::super::designb_tier::level1_tier(&leaf.artifacts))
        };
        assert!(rows(keccak) < rows(b));
        for (leaves, k) in [([keccak, small], 0), ([small, keccak], 1)] {
            let why = why(leaves).expect("no entry");
            assert!(why.starts_with(&format!("leaf {k}: ")), "{why}");
            assert!(why.contains(levels::NO_ENTRY), "{why}");
        }

        for leaves in [[a, b], [b, a], [b, b]] {
            let why = why(leaves).expect("no pair");
            assert!(why.contains("the pair file has no entry"), "{why}");
        }
        // ★ And a prover that was not asked first makes no proof of them.
        let leaf = |rows| leaf_on_the_list(&bits, rows, ZERO).unwrap();
        let (_, inputs) = mpsc::channel();
        let (_, free) = mpsc::channel();
        let (three, clock) = (ProofCompression::Three, Clock::default());
        let made = w_prove(vec![leaf(a), leaf(b)], 0, bits, three, clock, inputs, free);
        let e = made.err().expect("no proof");
        assert!(e.contains("no proof is made on two cards"), "{e}");

        // ★ The look said yes and a leaf then is another one, on no entry, in no pair or above the cap on a
        // worker's: whichever machine finds it, the block goes to one card and is not lost.
        assert_eq!(why([a, a]), None);
        let alone = leaf_on_the_list(&bits, keccak, ZERO).expect_err("no entry");
        let tables = format!("{}: 141 tables", cluster_tcp::WORKER_LEAF_CAP);
        for late in [e, alone, tables] {
            let late = format!("cluster TCP: {late}");
            for error in [
                crate::Error::Prover(late.clone()),
                crate::Error::ClusterFailed(Some(0), late.clone()),
            ] {
                assert_eq!(one_card_reason(&error), Some(late.as_str()));
            }
            let lost = crate::Error::ClusterTransport(late);
            assert!(one_card_reason(&lost).is_none(), "{lost}");
        }

        let worker_is_first =
            |leaf, tables| (leaf == 0 && tables > 140).then(|| "too large".into());
        let of = |leaves: [_; 2]| {
            let leaves = leaves.map(|rows| (rows, ZERO));
            no_entries_for(&bits, &leaves, worker_is_first).unwrap()
        };
        assert_eq!(of([a, small]), Some("too large".into()));
        assert_eq!(of([small, a]), None, "the coordinator's own");
    }

    /// ★ The rows the count gives a statement's two leaves are, chip by chip, the ones of the programs their
    /// prover runs, bound to that statement, and both are on one entry of the list: a count that differed would
    /// find an entry for a leaf that has none, and the block would be lost. And the statement is asked in the
    /// plan's own words.
    #[test]
    fn a_two_card_statement_is_looked_up_by_its_plan() {
        if !with_the_vms_files("a_two_card_statement_is_looked_up_by_its_plan") {
            return;
        }
        use super::super::designb_host::tests as designb;
        let elf: &[u8] = include_bytes!("testdata/basic-program.elf");
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = super::super::proof::block_base_options_under(&format.zf);
        let tier = |leaf: &WlfmArtifacts| super::super::designb_tier::level1_tier(leaf);
        let list = w_list().unwrap();
        let mut own = Vec::new();
        for spec in STATEMENTS {
            let statement = designb::listed_statement(elf, spec).expect("a statement");
            let map = designb::two_card_map(statement.groups.len()).expect("two leaves");
            let view = statement.view();
            let plan = cluster_plan_from(elf.into(), &opts, &format, view, None.into(), Some(&map));
            let plan = plan.expect("a plan");
            let seen = std::cell::RefCell::new(Vec::new());
            let too_large = |leaf, tables| {
                seen.borrow_mut().push((leaf, tables));
                None
            };
            assert_eq!(no_two_card_entries(&plan, too_large), Ok(None), "{spec}");
            let bounds = cluster_bounds(&plan).unwrap();
            let bits = WPlanBits::of(&plan);
            let counted = leaf_rows(&plan).unwrap();
            let seen = seen.into_inner();
            assert_eq!((seen.len(), counted.len()), (2, 2));
            for ((leaf, tables), (rows, bound)) in seen.into_iter().zip(counted) {
                let program = plan.leaf_program(leaf).expect("its program");
                let real = super::super::wlfm::ProgramRows::of(&program);
                assert_eq!(
                    rows, real.real,
                    "{spec}, leaf {leaf}: counted and real rows"
                );
                let made = levels::build_level_shape(
                    &real,
                    level_rounds(&plan),
                    (LevelStop::DEFAULT, 1),
                    LastLevel::pinned(),
                    Some(bounds.leaves[leaf]),
                );
                let made = made.expect("the leaf its prover makes").artifacts;
                assert_eq!(made.table_num_vars.len(), tables);
                let chosen = leaf_on_the_list(&bits, rows, bound).unwrap().artifacts;
                assert!(
                    tier(&made) == tier(&chosen),
                    "{spec}, leaf {leaf}: its tier"
                );
                let entry = |leaf| list.lookup(leaf).expect("an entry").0;
                assert_eq!(entry(&made), entry(&chosen), "{spec}, leaf {leaf}");
                assert_eq!(made.program_id, chosen.program_id);
                own.push(leaf_of_rows(&bits, rows, bound).unwrap());
            }
        }

        // ★ On its own size, as the builder of the files makes one, a leaf finds no entry: a verifier that
        // made it so would refuse every proof and take none.
        for leaf in &own {
            let e = list
                .lookup(&leaf.artifacts)
                .map(|_| ())
                .expect_err("no entry");
            assert!(e.contains("the leaf's tier is not in the W list"), "{e}");
        }
        for pair in own.chunks(2) {
            assert!(has_pair_entry(pair).is_err());
        }
    }

    /// ★ Over the leaves of 856 blocks and runs, two cards are chosen exactly where the files have the entries:
    /// each leaf's own tier or one that covers what it needs, and the pair of the two. The entries are found
    /// here from the files alone, without the choice's own path to them.
    #[test]
    #[ignore = "856 pairs of leaves, some seconds: run after a change of the files or of how an entry is chosen"]
    fn two_cards_are_chosen_where_the_files_have_entries() {
        use super::super::compiler::{NUM_CHIPS, chip};
        if !with_the_vms_files("two_cards_are_chosen_where_the_files_have_entries") {
            return;
        }
        let bits = WPlanBits::of_format();
        let list = &w_list().unwrap().file;
        let pairs = super::super::designb_tier::required_range_tiers().unwrap();
        let entry = |rows| {
            let own = leaf_of_rows(&bits, rows, ZERO).unwrap();
            let own = super::super::designb_tier::level1_tier(&own.artifacts);
            let needs = levels::range_leaf_needs(rows, bits.rounds).unwrap();
            list.lookup(&own).ok().or_else(|| list.cover(&needs))
        };
        let (mut two, mut no_size, mut no_pair) = (0, 0, 0);
        let lines = include_str!("testdata/two-card-leaves.txt").lines();
        for line in lines.filter(|line| !line.starts_with('#')) {
            let mut words = line.rsplitn(3, ' ');
            let mut leaf = || {
                let mut rows = [0; NUM_CHIPS];
                let chips = (0..=chip::MUX).filter(|&c| c != chip::PUBLIC);
                let counts = words.next().expect("a leaf").split(',');
                let counts: Vec<usize> = counts.map(|n| n.parse().expect("rows")).collect();
                assert_eq!(counts.len(), chip::MUX, "{line}");
                chips.zip(counts).for_each(|(c, n)| rows[c] = n);
                rows[chip::PUBLIC] = leaf_words();
                rows
            };
            let second = leaf();
            let leaves = [leaf(), second];
            let why = no_entries_for(&bits, &leaves.map(|rows| (rows, ZERO)), |_, _| None);
            let why = why.expect("the files read");
            let sizes: Option<Vec<_>> = leaves.map(entry).into_iter().collect();
            let wraps = sizes.map(|sizes| sizes.iter().map(|e| e.last.clone()).collect::<Vec<_>>());
            let held = wraps.as_ref().map(|w| pairs.lookup(&w_pair_key(w)).is_ok());
            assert_eq!(why.is_none(), held == Some(true), "{line}: {why:?}");
            match held {
                Some(true) => two += 1,
                Some(false) => no_pair += 1,
                None => no_size += 1,
            }
        }
        assert_eq!(
            (two, no_size, no_pair),
            (837, 10, 9),
            "two cards, no size, no pair"
        );
    }

    /// ★ What sends a block to one card: the coordinator's own finding, and a worker's range that passed a cap
    /// of the whole block. A worker that failed, was refused or left is not that.
    #[test]
    fn only_a_cap_or_a_missing_entry_sends_a_block_to_one_card() {
        use crate::Error;
        let cap = format!("1025 groups — {} 1024", crate::block_whir::BLOCK_CAP);
        let of_worker = Error::ClusterFailed(Some(0), format!("cluster TCP: {cap}"));
        for yes in [Error::OneCard("a reason".into()), of_worker] {
            assert!(one_card_reason(&yes).is_some(), "{yes}");
        }
        for no in [
            Error::ClusterFailed(Some(0), "out of memory".into()),
            Error::ClusterTransport("a block takes at most".into()),
            Error::ClusterRefused("another build".into()),
            Error::ClusterStalled(None, "no receipt".into()),
            Error::Prover("a fault".into()),
        ] {
            assert!(one_card_reason(&no).is_none(), "{no}");
        }
    }
}
