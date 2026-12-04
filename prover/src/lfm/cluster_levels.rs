//! Range-owned recursion. Each active machine proves its base groups in one
//! level-1 program. Level 2 verifies the leaves and closes the block bus.
//!
//! The verifier derives the leaves and join from the ELF, block statement
//! and canonical leaf map. Only the coordinator's shipment check can opt in
//! to committing the levels' prepared stacks on the card. Its only proof
//! check is the last level. The soundness ledger's per-proof convention applies to each proof;
//! the optional union bound over the chain counts M + 2 proofs.

use std::{
    sync::mpsc,
    time::{Duration, Instant},
};

use super::{
    block_node::{BlockLayout, bind_and_publish},
    compiler::LfmProgram,
    executor::ArenaPiece,
    last_level::{
        CLUSTER_COMPRESSION_FILE_VERSION, LAST_FILE_MAGIC, LAST_FILE_VERSION_COMPRESSION,
        LastLevel, ProofCompression, TIGHT_WIRE_CODE, cluster_file_parts, compression_file,
        compression_file_parts, decode_body, encode_file, encode_wrap, last_level_file, last_wire,
        put_group_point_sets, take_group_point_sets, wrap_stream_setting,
    },
    levels::{self, Level, LevelStop, check_process_format, is_last_level, level_rounds},
    merkle_cap::CapMux,
    proof::LfmFilled,
    whir_block::{
        BlockPartition, WhirBlockPlan, block_leaf_arena, finish_program, tight_public_words,
        top_claims,
    },
    wire::{Reader, TightShape, decode_tight},
    wlfm::{
        StackPlace, WlfmArtifacts, WlfmBuild, WlfmPrebuild, WlfmPrep, WlfmProof, WlfmProving,
        compress_group_points, derive_digest_words, expand_group_points, verify_wlfm,
    },
    wlfm_leg::{
        DIGEST_PUBLIC_WORDS, WlfmChild, cluster_join_leg, emit_wlfm_leg, levels_leg_program,
        wlfm_leg_arena, wlfm_leg_builder, wlfm_leg_program,
    },
};
use crate::{
    ProofOptions,
    block_whir::{
        B3Rounds, BlockFormat, BlockOptions, BlockStatement, OwnedBlockStatement,
        cluster::stages::Clock,
        cluster_tcp::{self, Topology},
    },
};
use executor::ethrex_output::{ChainConfigHash, EthrexOutput};
use multilinear::whir_chain::GroupFold;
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
    use crypto::hash::platform_keccak::PlatformKeccak256 as Keccak256;
    use digest::Digest;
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
    let bound = |tag: &[u8], leaf: Option<u32>| -> Commitment {
        let mut h = Keccak256::new();
        h.update(tag);
        h.update(plan.id());
        h.update(len.to_le_bytes());
        h.update(&map);
        if let Some(leaf) = leaf {
            h.update(leaf.to_le_bytes());
        }
        h.finalize().into()
    };
    Ok(ClusterBounds {
        leaves: (0..leaves as u32)
            .map(|leaf| bound(CLUSTER_LEAF_BOUND_TAG, Some(leaf)))
            .collect(),
        join: bound(CLUSTER_JOIN_BOUND_TAG, None),
    })
}

/// The range coordinator, workers and verifier share the default BLAKE3 block format.
pub fn range_block_format() -> Result<BlockFormat, String> {
    levels::check_default_block_words()?;
    levels::check_published_last_level_words()?;
    check_process_format(LastLevel::pinned())?;
    levels::blake3_block_format()
}

/// The replica prover and worker use the replica verifier's compatibility format.
pub fn replica_block_format() -> Result<BlockFormat, String> {
    levels::pin_family(BlockFormat::pinned_with(GroupFold::Indexed), B3Rounds::Fri)
}

pub(crate) fn cluster_plan(
    elf: &[u8],
    options: &ProofOptions,
    format: &BlockFormat,
    statement: BlockStatement<'_>,
    prepared: Option<&[(usize, Vec<Commitment>)]>,
    map: Option<&LeafMap>,
) -> Result<WhirBlockPlan, String> {
    cluster_plan_from(elf, options, format, statement, prepared.into(), map)
}

/// [`cluster_plan`], its prepared roots from `prepared`
/// ([`super::whir_block::PreparedRootsFrom`]).
pub(crate) fn cluster_plan_from(
    elf: &[u8],
    options: &ProofOptions,
    format: &BlockFormat,
    statement: BlockStatement<'_>,
    prepared: super::whir_block::PreparedRootsFrom<'_>,
    map: Option<&LeafMap>,
) -> Result<WhirBlockPlan, String> {
    crate::base_only::refuse_recursion()?;
    let plan = WhirBlockPlan::derive_blake3_with_share_from(
        elf,
        options,
        format,
        statement,
        1,
        prepared,
        false,
        true,
        Some(CapMux::Packed),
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
/// the leaf programs is the host's comparison, leaf by leaf, of each
/// published columns digest with the digest of the leaf it derives itself
/// (`check_cluster_file`); anything that accepts this join's proof must make
/// that comparison for every leaf.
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
        || layout.state_words != 2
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
    let mut b = wlfm_leg_builder().with_cap_mux(CapMux::Packed);
    let mut legs = Vec::with_capacity(children.len());
    let mut digests = Vec::new();
    for child in children {
        let arena = b.declare_arena(0);
        if digested {
            let (leg, digest) = cluster_join_leg(&mut b, child, arena)?;
            legs.push(leg);
            digests.push(digest);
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
    check_leaf_stop(stop, children.iter().map(|c| c.artifacts.sizes.len()).sum())?;
    let bound = join_bound(children, bound)?;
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
fn build_leaf(plan: &WhirBlockPlan, leaf: usize, on_host: bool) -> Result<Level, String> {
    let bound = cluster_bounds(plan)?.leaves[leaf];
    build_leaf_program(
        plan.leaf_program(leaf)?,
        level_rounds(plan),
        on_host,
        Some(bound),
    )
}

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
    let filled = super::wlfm::execute_and_fill_unmerged(
        &level.program,
        arena,
        level.build.artifacts.hasher,
    )?;
    mark_filled_level(&filled, clock, stage);
    prove_filled_level(level, filled, clock, stage)
}

fn mark_filled_level(filled: &LfmFilled, clock: Clock, stage: &str) {
    let (execute, fill) = filled.execute_and_fill_secs();
    clock.mark_with(
        format_args!("{stage}-fill-done"),
        format_args!(" execute={execute:.6} fill={fill:.6}"),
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

/// `LAMBDA_VM_CLUSTER_PREFIXES_PREBUILT=1`: a leaf's and the join's chip
/// prefixes packed in their prebuild, which runs beside the base openings
/// (the leaf) or before the last leaf arrives (the join), as the default
/// driver packs them in its level's build; otherwise the prove packs them
/// itself, on the path. The same prefixes, so the same proof bytes.
///
/// A worker takes the word from the coordinator's forwarded settings, which
/// live on the thread that installed them: [`prefixes_prebuilt`] is read
/// there, before any thread of the prebuild is spawned.
fn prefixes_prebuilt() -> bool {
    cluster_tcp::setting(cluster_tcp::PREFIXES_PREBUILT).as_deref() == Some("1")
        && super::wlfm::chip_records()
}

fn hold_prefixes_in_prebuild(pre: &mut WlfmPrebuild, hold: bool) -> Result<(), String> {
    if hold {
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
    fn new(
        program: LfmProgram,
        rounds: Option<u8>,
        last: LastLevel,
        bound: Option<Commitment>,
        clock: Clock,
    ) -> Result<Self, String> {
        let mut pre =
            levels::prepare_level_program(&program, rounds, (LevelStop::DEFAULT, 1), last, bound)?;
        hold_prefixes_in_prebuild(&mut pre, prefixes_prebuilt())?;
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
    pub(crate) fn prove(self, level: &Level, clock: Clock) -> Result<WlfmProof, String> {
        match self {
            Self::Whole(arena) => prove_level_staged(level, &arena, clock, "leaf"),
            Self::Streamed(filled) => prove_filled_level(level, *filled, clock, "leaf"),
        }
    }

    /// [`Self::prove`], handing `sink` the join's leg arena over this leaf in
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
                let filled = super::wlfm::execute_and_fill_unmerged(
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
                        sink(LeafOut::Piece(index, words));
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

/// What a leaf's prove hands on before it returns ([`prove_leaf_with_artifacts`]):
/// a piece of the join's leg arena over it, then the proof itself, before the
/// level is let go.
pub(crate) enum LeafOut {
    Piece(usize, Vec<super::LfmWord>),
    Proof(Box<WlfmProof>),
}

pub(crate) type LeafSink<'a> = &'a (dyn Fn(LeafOut) + Sync);
pub(crate) type LeafProofSink<'a> = &'a mut dyn FnMut(&WlfmChild, WlfmProof) -> Result<(), String>;

fn prepare_admitted<T, B: Send>(
    program: &LfmProgram,
    at: (Option<u8>, usize, JoinFormat, Option<Commitment>),
    validate_beside: bool,
    clock: Clock,
    finish_build: impl FnOnce(WlfmPrebuild) -> Result<B, String> + Send,
    execute: impl FnOnce() -> Result<T, String>,
) -> Result<(B, T), String> {
    let (rounds, index, format, bound) = at;
    let stage = if index == 1 { "leaf" } else { "join" };
    let hold = prefixes_prebuilt();
    std::thread::scope(|scope| {
        let prebuild = scope.spawn(move || {
            let validator = validate_beside.then(|| levels::spawn_validation(scope, program));
            let pre = levels::prepare_level_program(
                program,
                rounds,
                (format.stop, index),
                format.last,
                bound,
            )
            .and_then(|mut pre| {
                hold_prefixes_in_prebuild(&mut pre, hold)?;
                Ok(pre)
            });
            if pre.is_ok() {
                clock.mark(format_args!("{stage}-prebuild-done"));
            }
            if let Some(validator) = validator {
                levels::joined_validation(validator)?;
                clock.mark(format_args!("{stage}-validate-done"));
            }
            finish_build(pre?)
        });
        let witness = execute();
        let pre = prebuild
            .join()
            .map_err(|_| format!("{stage} prebuild panicked"))??;
        Ok((pre, witness?))
    })
}

pub(crate) fn prepare_range_leaf(
    plan: &WhirBlockPlan,
    leaf: usize,
    stream: bool,
    validate_beside: bool,
    clock: Clock,
    pieces: impl Iterator<Item = Result<(usize, Vec<super::LfmWord>), String>>,
) -> Result<(LeafPrebuild, LeafArena), String> {
    let (program, marks) = range_leaf_program(plan, leaf, stream, validate_beside, clock)?;
    let (pre, arena) = prepare_admitted(
        &program,
        (
            level_rounds(plan),
            1,
            JoinFormat::legacy(LastLevel::pinned()),
            range_leaf_bound(plan, leaf)?,
        ),
        validate_beside,
        clock,
        Ok,
        || fill_range_leaf(&program, &marks, stream, clock, pieces),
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

pub(crate) struct MarkedLeaf {
    prebuild: LeafPrebuild,
    marks: Vec<u32>,
}

impl MarkedLeaf {
    pub(crate) fn fill(
        self,
        stream: bool,
        clock: Clock,
        pieces: impl Iterator<Item = Result<(usize, Vec<super::LfmWord>), String>>,
    ) -> Result<(LeafPrebuild, LeafArena), String> {
        let arena = fill_range_leaf(&self.prebuild.program, &self.marks, stream, clock, pieces)?;
        Ok((self.prebuild, arena))
    }
}

pub(crate) fn prebuild_range_leaf(
    plan: &WhirBlockPlan,
    leaf: usize,
    validate_beside: bool,
    clock: Clock,
) -> Result<MarkedLeaf, String> {
    let (program, marks) = range_leaf_program(plan, leaf, true, validate_beside, clock)?;
    let (pre, ()) = prepare_admitted(
        &program,
        (
            level_rounds(plan),
            1,
            JoinFormat::legacy(LastLevel::pinned()),
            range_leaf_bound(plan, leaf)?,
        ),
        validate_beside,
        clock,
        Ok,
        || Ok(()),
    )?;
    Ok(MarkedLeaf {
        prebuild: LeafPrebuild { program, pre },
        marks,
    })
}

/// A range leaf's program and arena marks, compiled and not yet prebuilt:
/// its streamed fill can start while the prebuild runs on another thread.
/// Both read the one program; [`CompiledLeaf::join`] takes it back once both
/// are done. The same program and the same prebuild as
/// [`prebuild_range_leaf`], so the same proof bytes.
#[derive(Clone)]
pub(crate) struct CompiledLeaf {
    program: std::sync::Arc<LfmProgram>,
    marks: Vec<u32>,
    rounds: Option<u8>,
    bound: Option<Commitment>,
}

/// A [`CompiledLeaf`]'s prebuild, before the program is joined back to it.
pub(crate) struct LeafPrebuilt(WlfmPrebuild);

pub(crate) fn compile_range_leaf(
    plan: &WhirBlockPlan,
    leaf: usize,
    validate_beside: bool,
    clock: Clock,
) -> Result<CompiledLeaf, String> {
    let (program, marks) = range_leaf_program(plan, leaf, true, validate_beside, clock)?;
    Ok(CompiledLeaf {
        program: std::sync::Arc::new(program),
        marks,
        rounds: level_rounds(plan),
        bound: range_leaf_bound(plan, leaf)?,
    })
}

impl CompiledLeaf {
    /// The prebuild (and the program's validation when it runs beside).
    pub(crate) fn prebuild(
        &self,
        validate_beside: bool,
        clock: Clock,
    ) -> Result<LeafPrebuilt, String> {
        let (pre, ()) = prepare_admitted(
            &self.program,
            (
                self.rounds,
                1,
                JoinFormat::legacy(LastLevel::pinned()),
                self.bound,
            ),
            validate_beside,
            clock,
            Ok,
            || Ok(()),
        )?;
        Ok(LeafPrebuilt(pre))
    }

    /// The leaf's arena, streamed into its execution as the pieces arrive.
    pub(crate) fn fill(
        &self,
        stream: bool,
        clock: Clock,
        pieces: impl Iterator<Item = Result<(usize, Vec<super::LfmWord>), String>>,
    ) -> Result<LeafArena, String> {
        fill_range_leaf(&self.program, &self.marks, stream, clock, pieces)
    }

    /// The prebuilt leaf, once every other holder of the program is gone.
    pub(crate) fn join(self, pre: LeafPrebuilt) -> Result<LeafPrebuild, String> {
        let program = std::sync::Arc::try_unwrap(self.program)
            .map_err(|_| "the leaf program is still shared after its prebuild")?;
        Ok(LeafPrebuild {
            program,
            pre: pre.0,
        })
    }
}

fn range_leaf_program(
    plan: &WhirBlockPlan,
    leaf: usize,
    stream: bool,
    validate_beside: bool,
    clock: Clock,
) -> Result<(LfmProgram, Vec<u32>), String> {
    let (program, marks) = if plan.partition().num_leaves() == 1 {
        plan.closed_block_program_for_leaf(clock, stream, !validate_beside)?
    } else {
        plan.leaf_program_for_prover(leaf, clock, !validate_beside)?
    };
    if !validate_beside {
        clock.mark("leaf-validate-done");
    }
    #[cfg(test)]
    let program = if validate_beside && cluster_tcp::fault_is("invalid-leaf-program") {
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
    }
}

fn fill_range_leaf(
    program: &LfmProgram,
    marks: &[u32],
    stream: bool,
    clock: Clock,
    mut pieces: impl Iterator<Item = Result<(usize, Vec<super::LfmWord>), String>>,
) -> Result<LeafArena, String> {
    if !stream || marks.len() > levels::MAX_STREAM_PIECES {
        if stream {
            clock.mark_with(
                "leaf-stream-fallback",
                format_args!(" pieces={}", marks.len()),
            );
        }
        let mut words = Vec::new();
        for piece in pieces {
            words.extend(piece?.1);
        }
        return Ok(LeafArena::Whole(vec![words]));
    }
    let (filled, times) = levels::stream_level_over_arenas(
        program,
        levels::arena_pieces_from_marks(marks)?,
        program.hasher(crate::hash_pin::LEVELS_HASH_SOCKET),
        &mut pieces,
        Instant::now(),
        stream_opts(),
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

pub(crate) fn prebuild_leaf(
    plan: &WhirBlockPlan,
    leaf: usize,
    closed: bool,
    clock: Clock,
) -> Result<LeafPrebuild, String> {
    // The closed program of a one-owner plan keeps the prepared binding (a
    // version-0x81 file); a leaf of several is bound by evaluation.
    let (program, bound) = if closed {
        (plan.closed_block_program_staged(clock)?, None)
    } else {
        (
            plan.leaf_program_marked_staged(leaf, clock)?.0,
            Some(cluster_bounds(plan)?.leaves[leaf]),
        )
    };
    LeafPrebuild::new(
        program,
        level_rounds(plan),
        LastLevel::pinned(),
        bound,
        clock,
    )
}

#[cfg(all(test, feature = "test-security"))]
pub(crate) fn prove_leaf(
    plan: &WhirBlockPlan,
    leaf: usize,
    arena: &[Vec<super::LfmWord>],
) -> Result<(WlfmChild, WlfmProof), String> {
    prove_leaf_staged(plan, leaf, arena, Clock::default())
}

pub(crate) fn prove_leaf_staged(
    plan: &WhirBlockPlan,
    leaf: usize,
    arena: &[Vec<super::LfmWord>],
    clock: Clock,
) -> Result<(WlfmChild, WlfmProof), String> {
    let pre = prebuild_leaf(plan, leaf, false, clock)?;
    prove_prebuilt_leaf(plan, leaf, pre, arena, clock)
}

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
    pieces: Option<LeafSink<'_>>,
    deliver: Option<LeafProofSink<'_>>,
) -> Result<(WlfmChild, Option<WlfmProof>), String> {
    pre.prove(leaf, clock, |level| {
        let child = leaf_child(plan, &level.build);
        built(&child)?;
        let proof = match pieces {
            Some(sink) => arena.prove_in_pieces(level, &child, clock, sink)?,
            None => arena.prove(level, clock)?,
        };
        let proof = match deliver {
            Some(deliver) => {
                deliver(&child, proof)?;
                None
            }
            None => Some(proof),
        };
        Ok((child, proof))
    })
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

pub(crate) fn prove_single_staged(
    plan: &WhirBlockPlan,
    arena: &[Vec<super::LfmWord>],
    last: LastLevel,
    clock: Clock,
) -> Result<WlfmProof, String> {
    let pre = LeafPrebuild::new(
        plan.closed_block_program_staged(clock)?,
        level_rounds(plan),
        last,
        None,
        clock,
    )?;
    prove_prebuilt_single(plan, pre, arena, last, clock)
}

pub(crate) fn prove_prebuilt_single(
    plan: &WhirBlockPlan,
    pre: LeafPrebuild,
    arena: &[Vec<super::LfmWord>],
    last: LastLevel,
    clock: Clock,
) -> Result<WlfmProof, String> {
    prove_closed_leaf(plan, pre, last, clock, |level| {
        prove_level_staged(level, arena, clock, "leaf")
    })
}

pub(crate) fn prove_closed_leaf(
    plan: &WhirBlockPlan,
    pre: LeafPrebuild,
    last: LastLevel,
    clock: Clock,
    prove: impl FnOnce(&Level) -> Result<WlfmProof, String>,
) -> Result<WlfmProof, String> {
    let (child, proof) = pre.prove(0, clock, |level| {
        Ok((levels::child_of(plan, level), prove(level)?))
    })?;
    let arena = wlfm_leg_arena(&child, &proof)?;
    prove_join_program(
        || Ok(wlfm_leg_program(&child)?.with_greedy_lean_tail(plan.greedy_lean_tail)),
        &[arena],
        level_rounds(plan),
        last,
        clock,
    )
}

#[cfg(all(test, feature = "test-security"))]
pub(crate) fn prove_join(
    layout: &BlockLayout,
    rounds: Option<u8>,
    leaves: Vec<(WlfmChild, WlfmProof)>,
    last: LastLevel,
    bound: Option<Commitment>,
) -> Result<(WlfmProof, LeafPoints), String> {
    prove_join_staged(
        layout,
        rounds,
        leaves,
        JoinFormat::legacy(last),
        bound,
        Clock::default(),
        &mut None,
    )
}

/// Each leaf's points in leaf order, one a table with instruction columns:
/// what a range file of several leaves carries
/// (`last_level::CLUSTER_POINTS_FILE_VERSION`). Empty for stacked leaves.
pub(crate) type LeafPoints = Vec<Vec<Vec<crate::tables::types::FEE>>>;

#[derive(Clone, Copy)]
pub(crate) struct JoinFormat {
    stop: LevelStop,
    last: LastLevel,
    grouped: bool,
}

impl JoinFormat {
    pub(crate) fn legacy(last: LastLevel) -> Self {
        Self {
            stop: LevelStop::DEFAULT,
            last,
            grouped: false,
        }
    }

    pub(crate) fn compression(compression: ProofCompression) -> Self {
        Self {
            stop: compression.stop(),
            last: compression.last(),
            grouped: true,
        }
    }
}

/// A 0x83 file's leaf map, point sets and final body, after checking that it
/// verifies under `level`; then each point set in `sets`, one coordinate
/// changed, verified again: the refusals in order.
#[cfg(test)]
fn range_file_with_a_changed_point(
    elf: &[u8],
    bytes: &[u8],
    level: ProofCompression,
    sets: &[usize],
) -> (usize, usize, Vec<String>) {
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
    let refusals = sets
        .iter()
        .map(|&set| {
            let mut changed = points.clone();
            changed[set][0][0] += crate::tables::types::FEE::one();
            let mut body = range_compression_header(level, &map);
            put_group_point_sets(&mut body, &changed).unwrap();
            body.extend_from_slice(wire);
            verify_range_compression(elf, file.statement.view(), &body, level)
                .expect_err("a changed point is refused")
        })
        .collect();
    (leaves, points.len(), refusals)
}

fn range_compression_header(compression: ProofCompression, map: &LeafMap) -> Vec<u8> {
    use super::wire::{Out, Wire};
    let mut out = Out::new(false);
    out.extend_from_slice(&LAST_FILE_MAGIC);
    out.extend_from_slice(&[
        CLUSTER_COMPRESSION_FILE_VERSION,
        compression.code(),
        TIGHT_WIRE_CODE,
    ]);
    let map = map.as_bytes();
    (map.len() as u64).put(&mut out);
    out.extend_from_slice(map);
    out.into_bytes()
}

/// The whole block's words and the digests already verified by the parent.
/// The next leg republishes them in order and appends this child's digest.
fn range_wrap_child(plan: &WhirBlockPlan, artifacts: &WlfmArtifacts, digests: usize) -> WlfmChild {
    WlfmChild {
        artifacts: artifacts.without_columns(),
        num_public_words: plan.top_layout().total() + DIGEST_PUBLIC_WORDS * digests,
        cap_mux: plan.cap_mux(),
    }
}

#[allow(clippy::too_many_arguments)]
fn prove_range_wrap(
    plan: &WhirBlockPlan,
    map: &LeafMap,
    compression: ProofCompression,
    mut level: Level,
    mut proof: WlfmProof,
    mut points: LeafPoints,
    mut streamed: Option<levels::StreamedNext>,
    clock: Clock,
) -> Result<Vec<u8>, String> {
    let format = JoinFormat::compression(compression);
    for index in 2..=levels::MAX_LEVELS {
        let top = plan.top_layout().total();
        if proof.public_words.len() != top + DIGEST_PUBLIC_WORDS * points.len() {
            return Err(format!(
                "range level {index} has the wrong carried digest count"
            ));
        }
        let artifacts = &level.build.artifacts;
        if artifacts.prep != WlfmPrep::Digested {
            clock.mark("file-encode-start");
            let digests: Vec<_> = proof.public_words[top..]
                .iter()
                .map(|(_, word)| *word)
                .collect();
            let mut file = range_compression_header(compression, map);
            let header_and_map = file.len();
            put_group_point_sets(&mut file, &points)?;
            let point_bytes = file.len() - header_and_map;
            let body = encode_wrap(plan, artifacts, &proof, &digests)?;
            let peak = peak_rss_kib(clock);
            let polys: Vec<_> = proof
                .proof
                .columns
                .iter()
                .map(|group| group.polys.len())
                .collect();
            clock.mark_with(
                "range-file-parts",
                format_args!(
                    " levels={index} sets={} polys={polys:?} header_map_bytes={header_and_map} point_bytes={point_bytes} body_bytes={} peak_rss_kib={peak:?} program={:02x?}",
                    points.len(),
                    body.len(),
                    artifacts.program_id,
                ),
            );
            file.extend_from_slice(&body);
            return Ok(file);
        }
        let claims = super::wlfm::wlfm_reduced_claims(artifacts, &proof)?;
        super::wlfm::check_claims_against_columns(artifacts, &artifacts.evaluated, &claims)?;
        let (table_points, values): (Vec<_>, Vec<_>) = claims.into_iter().unzip();
        let grouped = compress_group_points(artifacts, &table_points)?;
        let digest = super::wlfm::digest_of_values(
            artifacts,
            &artifacts.digested_tables(),
            &table_points,
            &values,
        )?;
        let child = range_wrap_child(plan, artifacts, points.len());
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
                levels_leg_program(&child)?,
                child.artifacts.rounds,
                false,
                (format.stop, index + 1),
                format.last,
                child.artifacts.bound,
            )?;
            (level, None)
        };
        let next_proof = if let Some(filled) = filled {
            prove_filled_level(&next, filled, clock, "wrap")?
        } else {
            let arena = wlfm_leg_arena(&child, &proof)?;
            prove_level_staged(&next, &[arena], clock, "wrap")?
        };
        let child_words = child.num_public_words;
        if next_proof.public_words.len() != child_words + DIGEST_PUBLIC_WORDS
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
        points.push(grouped);
        level = next;
        proof = next_proof;
    }
    Err("the range chain did not reach a wrap".into())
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
    check_range_compression(elf, statement, file, compression, FileCheck::Public)
}

fn check_range_compression(
    elf: &[u8],
    statement: BlockStatement<'_>,
    file: &[u8],
    compression: ProofCompression,
    check: FileCheck<'_>,
) -> Result<(), String> {
    let mut lap = super::verify_stamps::Lap::start();
    let body = compression_file_parts(file, compression, CLUSTER_COMPRESSION_FILE_VERSION)?;
    let mut body = Reader::new(body);
    let size = body.length(statement.groups.len())?;
    if size == 0 {
        return Err("a published range file needs a nonempty leaf map".into());
    }
    let map = LeafMap::decode(body.take(size)?, statement.groups.len())?;
    let on_host = match check {
        FileCheck::Public => true,
        FileCheck::Shipment {
            map: expected,
            on_host,
        } => {
            if Some(&map) != expected {
                return Err(
                    "the range file's leaf map disagrees with the coordinator's map".into(),
                );
            }
            on_host
        }
    };
    let (points, wire) = take_group_point_sets(
        body.rest(),
        map.num_leaves(),
        map.num_leaves() + levels::MAX_LEVELS - 2,
    )?;
    lap.stamp("range decode leaf map and points");
    let format = range_block_format()?;
    let options = super::proof::block_base_options_under(&format.zf);
    lap.stamp("range format check");
    levels::refuse_a_panic(|| {
        let plan = cluster_plan(elf, &options, &format, statement, None, Some(&map))?;
        let bounds = cluster_bounds(&plan)?;
        lap.stamp("range derive plan");
        let mut digests = Vec::new();
        let mut children = Vec::with_capacity(map.num_leaves());
        for (leaf, points) in points.iter().take(map.num_leaves()).enumerate() {
            let level = build_leaf(&plan, leaf, true)?;
            lap.stamp(&format!("range derive leaf {leaf}"));
            let artifacts = &level.build.artifacts;
            let expanded = expand_group_points(artifacts, points)
                .map_err(|error| format!("range leaf {leaf}: {error}"))?;
            digests.extend(derive_digest_words(artifacts, &expanded)?);
            children.push(leaf_child(&plan, &level.build));
            drop(level);
            lap.stamp(&format!("range check leaf {leaf} digest"));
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
        let mut remaining = points[map.num_leaves()..].iter();
        for index in 2..=levels::MAX_LEVELS {
            if artifacts.prep != WlfmPrep::Digested {
                if remaining.next().is_some() {
                    return Err("the range file has extra ordinary level points".into());
                }
                let (words, state) = tight_public_words(&plan, &digests);
                let proof = decode_tight(wire, &TightShape::of(&artifacts)?, words, state)?;
                lap.stamp("range decode final proof");
                verify_wlfm(&artifacts, &proof, &proof.public_words)
                    .map_err(|error| format!("the range wrap does not verify: {error}"))?;
                lap.stamp("range check final proof");
                if !top_claims(&plan, &proof.public_words[..plan.top_layout().total()]) {
                    return Err("the range wrap does not claim this block".into());
                }
                lap.stamp("range check claims");
                return Ok(());
            }
            let points = remaining
                .next()
                .ok_or_else(|| format!("the range file has no points for level {index}"))?;
            let child = range_wrap_child(&plan, &artifacts, digests.len() / DIGEST_PUBLIC_WORDS);
            let expanded = expand_group_points(&artifacts, points)?;
            digests.extend(derive_digest_words(&artifacts, &expanded)?);
            drop(artifacts);
            lap.stamp(&format!("range check level {index} digest"));
            artifacts = levels::build_level_bound(
                levels_leg_program(&child)?,
                child.artifacts.rounds,
                on_host,
                (stop, index + 1),
                last,
                child.artifacts.bound,
            )?
            .build
            .artifacts;
            lap.stamp(&format!("range derive level {}", index + 1));
        }
        Err("the range chain did not reach a wrap".into())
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

fn finish_join_level(
    level: Level,
    clock: Clock,
    retained: &mut Option<JoinLevel>,
    format: JoinFormat,
    streamed_wrap: Option<levels::StreamedNext>,
) {
    if format.grouped || cluster_tcp::setting(cluster_tcp::PUBLISH_FIRST).as_deref() == Some("1") {
        *retained = Some(JoinLevel {
            level: Some(Box::new(level)),
            clock,
            streamed_wrap: streamed_wrap.map(Box::new),
        });
    } else {
        drop_join_level(level, clock);
    }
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
    finish_join_level(level, clock, retained, format, streamed);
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
        let proof = super::wlfm::execute_and_fill_unmerged(
            &level.program,
            &arenas,
            level.build.artifacts.hasher,
        )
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
    let points = leaf_points(children, claims?, &proof, format.grouped)?;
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
    if !format.grouped || a.prep != WlfmPrep::Digested || !wrap_stream_setting()? {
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

/// Each digested leaf's points from its reduced claims, once the claims'
/// columns digest (as the join's leg digests them) is the one the join
/// published for that leaf: the last `2·N` words, leaf `k`'s at `2k`.
fn leaf_points(
    children: &[WlfmChild],
    claims: Vec<Vec<super::wlfm::ReducedPrefix>>,
    join: &WlfmProof,
    grouped: bool,
) -> Result<LeafPoints, String> {
    use super::wlfm_leg::DIGEST_PUBLIC_WORDS;
    if claims.is_empty() {
        return Ok(Vec::new());
    }
    let words = &join.public_words;
    let top = words
        .len()
        .checked_sub(DIGEST_PUBLIC_WORDS * children.len())
        .ok_or("the join publishes fewer words than its leaves' digests")?;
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
            let entries: Vec<super::wlfm::DigestedTable<'_>> = tables
                .iter()
                .zip(&claims)
                .map(
                    |(&(table, num_vars, _), (point, values))| super::wlfm::DigestedTable {
                        table,
                        num_vars,
                        point,
                        values,
                    },
                )
                .collect();
            let digest = super::wlfm::digested_columns_digest(&a.program_id, &entries)?;
            let at = top + DIGEST_PUBLIC_WORDS * k;
            let published: Vec<super::LfmWord> = words[at..at + DIGEST_PUBLIC_WORDS]
                .iter()
                .map(|(_, w)| *w)
                .collect();
            if super::wlfm::digest_words(&digest) != published {
                return Err(format!(
                    "the join's columns digest for leaf {k} is not the one its proof gives: the \
                     file would be refused"
                ));
            }
            let points: Vec<_> = claims.into_iter().map(|(point, _)| point).collect();
            if grouped {
                compress_group_points(a, &points)
            } else {
                Ok(points)
            }
        })
        .collect()
}

/// Test only: the join's lander leaves a leaf's proof unread while it fills
/// its execution when every piece of that leaf landed on its own, as if the
/// proof arrived after the execution was filled; it reads it with the rest.
#[cfg(test)]
pub(crate) static DEFER_JOIN_PROOFS: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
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
    pub(crate) fn prove_filled(&mut self, clock: Clock, checks_beside: bool) -> Result<(), String> {
        let filled = self
            .filled
            .take()
            .ok_or("missing streamed join execution")?;
        // The proofs still to come, read beside the prove (`checks_beside`):
        // each checked against its pieces and its claims replayed, all before
        // any point is read.
        let rest = if checks_beside {
            self.rest.take()
        } else {
            None
        };
        let Some(rest) = rest else {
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
    ) -> Result<(WlfmProof, LeafPoints), String> {
        let (proof, streamed_wrap) = match self.proved {
            Some(proof) => (proof, self.streamed_wrap),
            None => {
                let filled = self.filled.ok_or("missing streamed join execution")?;
                prove_filled_join(&self.level, filled, clock, self.format)?
            }
        };
        let mut claims = self.claims;
        if let Some(rest) = self.rest {
            let checked = rest.finish(&self.children, &mut claims, clock);
            #[cfg(test)]
            if checked.is_err() {
                DROPPED_JOIN_PROOFS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            }
            checked?;
        }
        let claims = if joins_digested_leaves(&self.children)? {
            claims
                .into_iter()
                .enumerate()
                .map(|(leaf, claims)| claims.ok_or(format!("no replay of leaf {leaf}")))
                .collect::<Result<Vec<_>, String>>()?
        } else {
            Vec::new()
        };
        let points = leaf_points(&self.children, claims, &proof, self.format.grouped)?;
        if !self.leaves_checked_beside {
            clock.mark("join-leaves-checked");
        }
        clock.mark("leaf-points-done");
        finish_join_level(self.level, clock, retained, self.format, streamed_wrap);
        Ok((proof, points))
    }

    pub(crate) fn prove_whole(
        self,
        children: &[WlfmChild],
        proofs: Vec<WlfmProof>,
        clock: Clock,
        retained: &mut Option<JoinLevel>,
    ) -> Result<(WlfmProof, LeafPoints), String> {
        let (proof, points, streamed) =
            prove_built_join(&self.level, children, proofs, clock, self.format)?;
        finish_join_level(self.level, clock, retained, self.format, streamed);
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
    defer_proofs: bool,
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
        split: bool,
        defer_proofs: bool,
    ) -> Result<Self, String> {
        let digested = joins_digested_leaves(children)?;
        let mut marks = Vec::with_capacity(children.len());
        if split {
            for (leaf, child) in children.iter().enumerate() {
                let leaf_marks = super::wlfm_leg::leg_arena_marks(child)?;
                if leaf_marks.last() != lens.get(leaf) {
                    return Err(format!(
                        "leaf {leaf}'s leg arena marks end at {:?}, its arena at {:?}",
                        leaf_marks.last(),
                        lens.get(leaf)
                    ));
                }
                marks.push(leaf_marks);
            }
        }
        let split = split && marks.iter().map(Vec::len).sum::<usize>() <= 64;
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
            #[cfg(test)]
            defer_proofs: defer_proofs
                || DEFER_JOIN_PROOFS.load(std::sync::atomic::Ordering::SeqCst),
            #[cfg(not(test))]
            defer_proofs,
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
                && self.defer_proofs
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
    validate_beside: bool,
    inputs: Option<(mpsc::Receiver<JoinInput>, bool, bool)>,
) -> Result<BuiltJoin, String> {
    check_leaf_stop(
        format.stop,
        children.iter().map(|c| c.artifacts.sizes.len()).sum(),
    )?;
    let bound = join_bound(children, bound)?;
    clock.mark("join-compile-start");
    let program = if validate_beside {
        let builder = join_builder(children, layout, |b, legs, layout| {
            bind_and_publish(b, legs, layout, true)
        })?;
        super::compiler::compile(builder.finish())
    } else {
        join_program(children, layout)?
    };
    clock.mark("join-compile-end");
    clock.mark("join-build-start");
    let (build, (filled, claims, rest)) = prepare_admitted(
        &program,
        (rounds, 2, format, bound),
        validate_beside,
        clock,
        |pre| {
            let build = pre.commit(StackPlace::Card)?;
            clock.mark("join-build-end");
            Ok(build)
        },
        || {
            let mut claims: Vec<Option<Vec<super::wlfm::ReducedPrefix>>> =
                children.iter().map(|_| None).collect();
            let Some((inputs, split, defer_proofs)) = inputs else {
                return Ok((None, claims, None));
            };
            let mut lander = JoinLander::new(
                inputs,
                children,
                &program.arena_schema.lens,
                split,
                defer_proofs,
            )?;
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

fn prove_join_program(
    program: impl FnOnce() -> Result<LfmProgram, String>,
    arenas: &[Vec<super::LfmWord>],
    rounds: Option<u8>,
    last: LastLevel,
    clock: Clock,
) -> Result<WlfmProof, String> {
    let level = build_join_program(program, rounds, JoinFormat::legacy(last), None, clock)?;
    prove_level_staged(&level, arenas, clock, "join")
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
    let level =
        levels::build_level_bound(program, rounds, false, (format.stop, 2), format.last, bound)?;
    clock.mark("join-build-end");
    Ok(level)
}

/// Verify an ethrex block's range file at the pinned BLAKE3 format (it also
/// reads a one-leaf file). The statement's public output must be the ethrex
/// guest's ([`EthrexOutput`]): a block of a known public network is accepted
/// only under that network's chain configuration hash, and any other chain ID
/// is refused (use [`verify_cluster_block_levels_file_with_chain_config`] with
/// the trusted hash). The configuration check runs before the proof's.
pub fn verify_cluster_block_levels_file(
    elf: &[u8],
    statement: BlockStatement<'_>,
    file: &[u8],
) -> Result<(), String> {
    verify_cluster_block_levels_file_with_chain_config(elf, statement, file, None).map(|_| ())
}

/// [`verify_cluster_block_levels_file`] with the caller's trusted chain
/// configuration hash, which a chain ID outside the public network table
/// requires. Returns the decoded output.
pub fn verify_cluster_block_levels_file_with_chain_config(
    elf: &[u8],
    statement: BlockStatement<'_>,
    file: &[u8],
    chain_config_hash: Option<ChainConfigHash>,
) -> Result<EthrexOutput, String> {
    let output = EthrexOutput::decode(statement.public_output)?;
    output.check_chain_config(chain_config_hash)?;
    verify_cluster_vm_file(elf, statement, file)?;
    Ok(output)
}

/// Verify a range file for any guest at the pinned BLAKE3 format: the
/// proof alone, with no reading of the public output. A consumer of an
/// ethrex block calls [`verify_cluster_block_levels_file`] instead.
pub(crate) fn verify_cluster_vm_file(
    elf: &[u8],
    statement: BlockStatement<'_>,
    file: &[u8],
) -> Result<(), String> {
    verify_cluster_block_levels_file_at(
        elf,
        statement,
        LevelStop::DEFAULT,
        LastLevel::pinned(),
        file,
    )
}

/// Check a range file at the supplied stop and last-level settings. Both must
/// match the range prover's pins. The map is validated and
/// the proof decoded before any program is derived. Every program is then
/// derived from the ELF, statement and typed map, with its prepared stacks on
/// the host.
///
/// Proof only: it does not check the chain configuration an ethrex block was
/// executed under. A consumer of an ethrex block calls
/// [`verify_cluster_block_levels_file`].
pub(crate) fn verify_cluster_block_levels_file_at(
    elf: &[u8],
    statement: BlockStatement<'_>,
    stop: LevelStop,
    last: LastLevel,
    file: &[u8],
) -> Result<(), String> {
    check_cluster_file(elf, statement, stop, last, file, FileCheck::Public).map(|_| ())
}

enum FileCheck<'a> {
    Public,
    Shipment {
        map: Option<&'a LeafMap>,
        on_host: bool,
    },
}

/// Check the exact encoded file and return the time spent deriving programs.
///
/// ★ For a file of several leaves this is the single binding of the leaf
/// programs: the join binds none (`join_builder`), and here every leaf's
/// instruction columns, derived from the ELF, the statement and the map, are
/// evaluated at the file's points for that leaf and compared with the
/// columns digest the join published for it (`check_digested`, in
/// `derive_join`'s callback, which runs for every leaf before the join is
/// derived), before the join's proof is verified. Every public acceptance of
/// a range file comes through here: `verify_cluster_block_levels_file` and
/// `_at`, and `check_shipment`, which alone builds a [`VerifiedClusterFile`]
/// (the provers' checked entries return it).
fn check_cluster_file(
    elf: &[u8],
    statement: BlockStatement<'_>,
    stop: LevelStop,
    last: LastLevel,
    file: &[u8],
    check: FileCheck<'_>,
) -> Result<Duration, String> {
    let (map, points, wire, body) = cluster_file_parts(file, last, statement.groups.len())?;
    let (map, on_host) = match check {
        FileCheck::Public => (map.as_ref(), true),
        FileCheck::Shipment {
            map: expected,
            on_host,
        } => {
            if map.as_ref() != expected {
                return Err("the file's leaf map disagrees with the coordinator's map".into());
            }
            (expected, on_host)
        }
    };
    let format = range_block_format()?;
    if stop != LevelStop::DEFAULT {
        return Err(format!(
            "a range file takes only the default chain stop ({:?}); refused {stop:?}",
            LevelStop::DEFAULT
        ));
    }
    if last != LastLevel::pinned() {
        return Err("a range file requires the pinned last-level format".into());
    }
    let proof = decode_body(wire, body)?;
    let start = Instant::now();
    let Some(map) = map else {
        let plan = levels::verifier_level_plan(elf, &format, statement, CapMux::Packed)?;
        let levels = levels::derive_levels_last(&plan, stop, last, on_host)?;
        let top = levels.last().expect("a level");
        let derivation = start.elapsed();
        levels::verify_derived_level(&plan, last, &proof, &top.build.artifacts)?;
        return Ok(derivation);
    };
    let options = super::proof::block_base_options_under(&format.zf);
    let words = &proof.public_words;
    let published = |plan: &WhirBlockPlan| -> Result<(usize, Vec<super::LfmWord>), String> {
        let top = plan.top_layout().total();
        let digests = super::wlfm_leg::DIGEST_PUBLIC_WORDS * map.num_leaves();
        if words.len() != top + digests {
            return Err(format!(
                "the join publishes {} words; with {} leaves bound by evaluation it publishes \
                 the block's {top} and each leaf's columns digest ({digests})",
                words.len(),
                map.num_leaves()
            ));
        }
        Ok((top, words[top..].iter().map(|(_, w)| *w).collect()))
    };
    let mut top = 0;
    let (plan, _, join) = derive_join(
        elf,
        &options,
        &format,
        statement,
        map,
        last,
        on_host,
        |plan, leaf, artifacts| {
            // ★ Each leaf's instruction columns, derived here from the
            // statement, the map and its index, evaluated at the file's
            // points for that leaf and digested as the join's leg digests
            // them, against the two words the join published for that leaf.
            //
            // ⛔ This comparison is the only check of a leaf's group labels
            // (`whir_block::range_labels`, program constants): the join reads
            // no label, and a leaf proved under other labels has the honest
            // leaf's identity (its shape and bound statement), so it passes
            // the join. Any other consumer of the join's proof must make this
            // comparison. Load-bearing:
            // `a_file_whose_groups_carry_other_labels_is_refused_by_the_host_check`
            // accepts a moved-slot file with it skipped.
            let (at, digests) = published(plan)?;
            top = at;
            let point_set = points
                .get(leaf)
                .ok_or_else(|| format!("the file carries no points for leaf {leaf}"))?;
            let step = super::wlfm_leg::DIGEST_PUBLIC_WORDS;
            #[cfg(test)]
            if SKIP_LEAF_CHECK.with(|skip| skip.get() == Some(leaf)) {
                return Ok(());
            }
            super::wlfm::check_digested(
                artifacts,
                point_set,
                &digests[step * leaf..step * (leaf + 1)],
            )
            .map_err(|e| format!("leaf {leaf}: {e}"))
        },
    )?;
    let derivation = start.elapsed();
    verify_wlfm(&join, &proof, words)
        .map_err(|e| format!("the cluster last level does not verify: {e}"))?;
    if !top_claims(&plan, &words[..top]) {
        return Err("the last level does not claim this block".into());
    }
    Ok(derivation)
}

#[cfg(test)]
thread_local! {
    /// A test's switch: the range file check leaves one leaf's comparison
    /// out, so a test shows a forged leaf is accepted without it.
    pub(crate) static SKIP_LEAF_CHECK: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
thread_local! {
    /// Join chains this thread derived for the verifier.
    pub(crate) static DERIVATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The shared plan and the leaf and join artifacts derived from it. Every
/// leaf is derived on the host bound by evaluation to its statement
/// ([`cluster_bounds`]), its whole artifacts (with its columns) handed to
/// `leaf` before only its shape is kept; the join, bound to the join's
/// statement, in the selected placement. The base plan independently commits
/// its own prepared columns from the ELF, statement and pinned format.
#[allow(clippy::too_many_arguments)]
fn derive_join(
    elf: &[u8],
    options: &ProofOptions,
    format: &BlockFormat,
    statement: BlockStatement<'_>,
    map: &LeafMap,
    last: LastLevel,
    on_host: bool,
    mut leaf: impl FnMut(&WhirBlockPlan, usize, &WlfmArtifacts) -> Result<(), String>,
) -> Result<(WhirBlockPlan, Vec<WlfmChild>, WlfmArtifacts), String> {
    #[cfg(test)]
    DERIVATIONS.with(|count| count.set(count.get() + 1));
    let plan = cluster_plan(elf, options, format, statement, None, Some(map))?;
    let bounds = cluster_bounds(&plan)?;
    let children = (0..plan.partition().num_leaves())
        .map(|i| {
            let level = build_leaf(&plan, i, true)?;
            leaf(&plan, i, &level.build.artifacts)?;
            Ok(leaf_child(&plan, &level.build))
        })
        .collect::<Result<Vec<_>, String>>()?;
    let join = join_level(
        &children,
        &plan.child_layout(),
        LevelStop::DEFAULT,
        last,
        level_rounds(&plan),
        on_host,
        Some(bounds.join),
    )?;
    Ok((plan, children, join.build.artifacts))
}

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
    published: Option<(ProofCompression, u8)>,
}

impl VerifiedClusterFile {
    #[doc(hidden)]
    pub fn stage_clock(&self) -> Clock {
        self.clock
    }
    pub fn into_parts(self) -> (OwnedBlockStatement, Vec<u8>) {
        (self.statement, self.file)
    }

    /// The archive accepted by the coordinator's verifier.
    pub fn into_archive_bytes(self) -> Result<Vec<u8>, String> {
        if let Some((compression, version)) = self.published {
            super::levels_file::BlockLevelsFile::write_published(
                &self.statement,
                &self.file,
                compression,
                version,
            )
        } else {
            legacy_archive_bytes(&(self.statement, self.file))
        }
    }
}

/// The encoded proof and statement awaiting the coordinator's check.
/// Only [`check_shipment`] can promote it to [`VerifiedClusterFile`]:
///
/// ```
/// use lambda_vm_prover::lfm::cluster_levels::{
///     UncheckedClusterFile, VerifiedClusterFile, check_shipment,
/// };
///
/// fn as_verified(file: UncheckedClusterFile<'_>) -> Result<VerifiedClusterFile, String> {
///     check_shipment(file)
/// }
/// ```
///
/// The same function with a conversion in place of the check does not
/// compile (E0277: no `From` or `Into` between the two). The two examples
/// differ only in that line, so the one above shows the imports and the
/// signature are not what fails here.
///
/// ```compile_fail
/// use lambda_vm_prover::lfm::cluster_levels::{
///     UncheckedClusterFile, VerifiedClusterFile, check_shipment,
/// };
///
/// fn as_verified(file: UncheckedClusterFile<'_>) -> Result<VerifiedClusterFile, String> {
///     Ok(file.into())
/// }
/// ```
pub struct UncheckedClusterFile<'elf> {
    elf: &'elf [u8],
    contents: (OwnedBlockStatement, Vec<u8>),
    check: ShipmentCheck,
    clock: Clock,
    join_level: Option<JoinLevel>,
}

enum ShipmentCheck {
    Replica,
    Range(Option<LeafMap>),
    Compressed {
        map: Option<LeafMap>,
        compression: ProofCompression,
    },
}

fn legacy_archive_bytes(archive: &(OwnedBlockStatement, Vec<u8>)) -> Result<Vec<u8>, String> {
    rkyv::to_bytes::<rkyv::rancor::Error>(archive)
        .map(|bytes| bytes.to_vec())
        .map_err(|error| error.to_string())
}

impl<'elf> UncheckedClusterFile<'elf> {
    fn encode(
        elf: &'elf [u8],
        statement: OwnedBlockStatement,
        proof: &WlfmProof,
        check: ShipmentCheck,
        points: &[Vec<Vec<crate::tables::types::FEE>>],
        clock: Clock,
    ) -> Result<Self, String> {
        clock.mark("file-encode-start");
        let wire = last_wire()?;
        let file = match &check {
            ShipmentCheck::Replica => last_level_file(proof, LastLevel::pinned(), wire)?,
            ShipmentCheck::Range(map) => {
                encode_file(proof, LastLevel::pinned(), wire, map.as_ref(), points)?
            }
            ShipmentCheck::Compressed { .. } => return Err("missing tight range proof".into()),
        };
        clock.mark("inner-encode-done");
        Ok(Self {
            elf,
            contents: (statement, file),
            check,
            clock,
            join_level: None,
        })
    }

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

    /// Serialize the exact proof and statement used in the shipment check.
    pub fn to_archive_bytes(&self) -> Result<Vec<u8>, String> {
        match &self.check {
            ShipmentCheck::Compressed { compression, map } => {
                super::levels_file::BlockLevelsFile::write_published(
                    &self.contents.0,
                    &self.contents.1,
                    *compression,
                    if map.is_some() {
                        CLUSTER_COMPRESSION_FILE_VERSION
                    } else {
                        LAST_FILE_VERSION_COMPRESSION
                    },
                )
            }
            _ => legacy_archive_bytes(&self.contents),
        }
    }

    fn compressed(
        elf: &'elf [u8],
        statement: OwnedBlockStatement,
        file: Vec<u8>,
        map: Option<LeafMap>,
        compression: ProofCompression,
        clock: Clock,
    ) -> Self {
        clock.mark("inner-encode-done");
        Self {
            elf,
            contents: (statement, file),
            check: ShipmentCheck::Compressed { map, compression },
            clock,
            join_level: None,
        }
    }
}

/// Check the shipment's encoded proof using the coordinator's own inputs.
/// Range checks derive on the host, as the public verifier does; with
/// [`CHECK_ON_CARD`] a derivation on the card runs first, which can refuse a
/// file but never accept one by itself.
pub(crate) fn check_shipment(
    mut shipment: UncheckedClusterFile<'_>,
) -> Result<VerifiedClusterFile, String> {
    shipment.release_join_level();
    let UncheckedClusterFile {
        elf,
        contents: (statement, file),
        check,
        clock,
        join_level: _,
    } = shipment;
    let published = match check {
        ShipmentCheck::Replica => {
            levels::verify_block_levels_file(elf, statement.view(), &file)?;
            None
        }
        ShipmentCheck::Range(map) => {
            check_shipment_file(elf, statement.view(), map.as_ref(), &file)?;
            None
        }
        ShipmentCheck::Compressed {
            map: None,
            compression,
        } => {
            levels::verify_blake3_block_compression(elf, statement.view(), &file, compression)?;
            Some((compression, LAST_FILE_VERSION_COMPRESSION))
        }
        ShipmentCheck::Compressed {
            map: Some(map),
            compression,
        } => {
            let start = Instant::now();
            let verify = |on_host| {
                check_range_compression(
                    elf,
                    statement.view(),
                    &file,
                    compression,
                    FileCheck::Shipment {
                        map: Some(&map),
                        on_host,
                    },
                )
            };
            if check_on_card() {
                #[cfg(test)]
                let simulated = CARD_CHECK_ACCEPTS_ALL.with(std::cell::Cell::get);
                #[cfg(not(test))]
                let simulated = false;
                if !simulated {
                    verify(false)?;
                }
            }
            verify(true)?;
            eprintln!(
                "CLUSTER RANGE FILE VERIFY {:.6}s",
                start.elapsed().as_secs_f64()
            );
            Some((compression, CLUSTER_COMPRESSION_FILE_VERSION))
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

/// The coordinator's word (`=1`) for its own check of a range file: the
/// file's programs are first derived on its card (`on_host` false), and only
/// if that check accepts, on the host, as the public verifier derives them
/// ([`verify_cluster_block_levels_file`]). The card's derivation can refuse a
/// file, never accept one by itself: a card fault shared by the prover and
/// the check cannot make the coordinator accept a file the public verifier
/// refuses.
pub const CHECK_ON_CARD: &str = "LAMBDA_VM_CLUSTER_CHECK_ON_CARD";

#[cfg(test)]
thread_local! {
    /// A test's switch: [`CHECK_ON_CARD`] on, and the card's check accepting
    /// whatever it is given, the stand-in for a card fault the prover shares.
    pub(crate) static CARD_CHECK_ACCEPTS_ALL: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// [`CHECK_ON_CARD`] in this process.
fn check_on_card() -> bool {
    #[cfg(test)]
    if CARD_CHECK_ACCEPTS_ALL.with(std::cell::Cell::get) {
        return true;
    }
    std::env::var(CHECK_ON_CARD).as_deref() == Ok("1")
}

/// The coordinator's check of a range file: the public verifier's derivation
/// on the host (under the coordinator's map, which the file must carry),
/// after the card's under [`CHECK_ON_CARD`]. Only the host's acceptance
/// checks the file.
fn check_shipment_file(
    elf: &[u8],
    statement: BlockStatement<'_>,
    map: Option<&LeafMap>,
    file: &[u8],
) -> Result<(), String> {
    let check = |on_host: bool| -> Result<(), String> {
        #[cfg(test)]
        if !on_host && CARD_CHECK_ACCEPTS_ALL.with(std::cell::Cell::get) {
            return Ok(());
        }
        let start = Instant::now();
        let derivation = check_cluster_file(
            elf,
            statement,
            LevelStop::DEFAULT,
            LastLevel::pinned(),
            file,
            FileCheck::Shipment { map, on_host },
        )?;
        let verify = start.elapsed() - derivation;
        eprintln!(
            "CLUSTER LEVELS FILE VERIFY{} derivation={:.6}s verify={:.6}s",
            if on_host { "" } else { " ON CARD" },
            derivation.as_secs_f64(),
            verify.as_secs_f64()
        );
        Ok(())
    };
    if check_on_card() {
        check(false).map_err(|e| format!("the check on the card: {e}"))?;
    }
    // ★ The host's derivation decides, with the card's check on or off.
    check(true)
}

#[cfg(all(test, feature = "test-security"))]
fn verify_shipment(
    elf: &[u8],
    statement: OwnedBlockStatement,
    proof: &WlfmProof,
    map: Option<&LeafMap>,
    points: &[Vec<Vec<crate::tables::types::FEE>>],
) -> Result<VerifiedClusterFile, String> {
    check_before_return(UncheckedClusterFile::encode(
        elf,
        statement,
        proof,
        ShipmentCheck::Range(map.cloned()),
        points,
        Clock::default(),
    )?)
}

#[cfg(all(test, feature = "test-security"))]
fn check_before_return(shipment: UncheckedClusterFile<'_>) -> Result<VerifiedClusterFile, String> {
    let clock = shipment.stage_clock();
    clock.mark("file-check-start");
    let verified = check_shipment(shipment)
        .map_err(|e| format!("cluster file verification before publication: {e}"))?;
    clock.mark("file-check-end");
    Ok(verified)
}

/// Prove one level-1 program per active range machine and verify the exact
/// file returned by this entry point.
#[cfg(all(test, feature = "test-security"))]
pub(crate) fn prove_cluster_block_levels(
    elf: &[u8],
    input: &[u8],
    options: &BlockOptions,
    topology: &Topology,
) -> Result<VerifiedClusterFile, String> {
    check_before_return(prove_cluster_block_levels_unchecked(
        elf, input, options, topology,
    )?)
}

/// Assemble a range-owned shipment for publication followed by a check.
pub(crate) fn prove_cluster_block_levels_unchecked<'elf>(
    elf: &'elf [u8],
    input: &[u8],
    options: &BlockOptions,
    topology: &Topology,
) -> Result<UncheckedClusterFile<'elf>, String> {
    prove_cluster_block_levels_as(elf, input, options, topology, None)
}

/// Assemble a range shipment under the selected published compression profile.
pub(crate) fn prove_cluster_block_compression_unchecked<'elf>(
    elf: &'elf [u8],
    input: &[u8],
    options: &BlockOptions,
    topology: &Topology,
    compression: ProofCompression,
) -> Result<UncheckedClusterFile<'elf>, String> {
    prove_cluster_block_levels_as(elf, input, options, topology, Some(compression))
}

fn prove_cluster_block_levels_as<'elf>(
    elf: &'elf [u8],
    input: &[u8],
    options: &BlockOptions,
    topology: &Topology,
    compression: Option<ProofCompression>,
) -> Result<UncheckedClusterFile<'elf>, String> {
    let format = range_block_format()?;
    #[cfg(not(test))]
    crate::zf_format::ZfFormat::install(format.zf)?;
    let opts = super::proof::block_base_options_under(&format.zf);
    crate::base_only::refuse_recursion()?;
    // `LAMBDA_VM_CLUSTER_ALONE`: a small block proved here alone, as one
    // range, from the decision on, on the attempt's clock.
    let alone = |clock: Clock| {
        clock.mark("alone-prove-start");
        prove_one_range(elf, input, &opts, &format, options, compression, clock)
    };
    let ((statement, map, proof, points, join_level, plan), clock) =
        match cluster_tcp::prove_range_levels(
            topology,
            elf,
            input,
            &opts,
            &format,
            options,
            compression,
            alone,
        ) {
            Ok(cluster_tcp::RangeRun::Levels(levels, clock)) => (levels, clock),
            Ok(cluster_tcp::RangeRun::Alone(file)) => return Ok(file),
            Err(error) if topology.local_fallback() => {
                let cuts = topology.resolved_cuts(elf, input, options)?;
                let count = cluster_tcp::count_local_fallback();
                eprintln!(
                    "CLUSTER TCP: {error}; starting a fresh range reference attempt (fallback {count})"
                );
                #[cfg(test)]
                FALLBACK_ERRORS.with(|errors| errors.borrow_mut().push(error.clone()));
                return prove_range_levels_reference_as(elf, input, options, &cuts, compression);
            }
            Err(error) => return Err(error),
        };
    if let Some(compression) = compression {
        let Some(map) = map else {
            return alone(clock);
        };
        return compressed_join_shipment(
            elf,
            statement,
            plan.as_deref().ok_or("missing range wrap plan")?,
            map,
            compression,
            proof,
            points,
            join_level,
            clock,
        );
    }
    let mut shipment = UncheckedClusterFile::encode(
        elf,
        statement,
        &proof,
        ShipmentCheck::Range(map),
        &points,
        clock,
    )?;
    shipment.join_level = join_level;
    Ok(shipment)
}

#[allow(clippy::too_many_arguments)]
fn compressed_join_shipment<'elf>(
    elf: &'elf [u8],
    statement: OwnedBlockStatement,
    plan: &WhirBlockPlan,
    map: LeafMap,
    compression: ProofCompression,
    proof: WlfmProof,
    points: LeafPoints,
    retained: Option<JoinLevel>,
    clock: Clock,
) -> Result<UncheckedClusterFile<'elf>, String> {
    let mut retained = retained.ok_or("missing range join level")?;
    let level = retained
        .level
        .take()
        .ok_or("missing range join artifacts")?;
    let file = prove_range_wrap(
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
        elf,
        statement,
        file,
        Some(map),
        compression,
        clock,
    ))
}

/// Assemble a one-leaf shipment with TCP replica proving or, with no topology,
/// a fresh local run using the same fallback placement.
pub(crate) fn prove_replica_levels_unchecked<'elf>(
    elf: &'elf [u8],
    input: &[u8],
    options: &BlockOptions,
    topology: Option<&Topology>,
) -> Result<UncheckedClusterFile<'elf>, String> {
    let format = replica_block_format()?;
    let opts = super::proof::block_base_options_under(&format.zf);
    let prove = || {
        levels::prove_block_levels(
            elf,
            input,
            &opts,
            &format,
            options,
            LevelStop::DEFAULT,
            true,
            true,
        )
    };
    let run = match topology {
        Some(topology) => cluster_tcp::coordinate(topology, prove)?,
        None => cluster_tcp::locally(prove)?,
    };
    let last = run
        .proofs
        .last()
        .ok_or("the levels produced no final proof")?;
    UncheckedClusterFile::encode(
        elf,
        run.base_proof.statement().to_owned(),
        last,
        ShipmentCheck::Replica,
        &[],
        Clock::default(),
    )
}

/// One-process reference for a range list. Its map is formed by numbering
/// the same range owners in first-group order. Use the same fixed trace seed
/// and deterministic grinding on both runs to compare file bytes.
#[cfg(all(test, feature = "test-security"))]
pub(crate) fn prove_range_levels_reference(
    elf: &[u8],
    input: &[u8],
    options: &BlockOptions,
    cuts: &[usize],
) -> Result<VerifiedClusterFile, String> {
    check_before_return(prove_range_levels_reference_unchecked(
        elf, input, options, cuts,
    )?)
}

/// The block as one range, proved by this process: the one-leaf file of the
/// range format, its stage clock `clock`.
#[allow(clippy::too_many_arguments)]
fn prove_one_range<'elf>(
    elf: &'elf [u8],
    input: &[u8],
    opts: &ProofOptions,
    format: &BlockFormat,
    options: &BlockOptions,
    compression: Option<ProofCompression>,
    clock: Clock,
) -> Result<UncheckedClusterFile<'elf>, String> {
    if let Some(compression) = compression {
        let run = levels::prove_block_levels_format(
            elf,
            input,
            opts,
            format,
            options,
            compression.stop(),
            true,
            true,
            levels::Level1Binding::Evaluated,
            false,
            compression.last(),
            wrap_stream_setting()?,
        )?;
        clock.mark("file-encode-start");
        let file = compression_file(&run, compression)?;
        return Ok(UncheckedClusterFile::compressed(
            elf,
            run.base_proof.statement().to_owned(),
            file,
            None,
            compression,
            clock,
        ));
    }
    let run = levels::prove_block_levels_with(
        elf,
        input,
        opts,
        format,
        options,
        LevelStop::DEFAULT,
        true,
        true,
        levels::Level1Binding::Prepared,
        false,
    )?;
    UncheckedClusterFile::encode(
        elf,
        run.base_proof.statement().to_owned(),
        &run.proofs[1],
        ShipmentCheck::Range(None),
        &[],
        clock,
    )
}

/// [`prove_range_levels_reference`] without its check, for a caller that
/// checks the shipment itself with [`check_shipment`].
pub(crate) fn prove_range_levels_reference_unchecked<'elf>(
    elf: &'elf [u8],
    input: &[u8],
    options: &BlockOptions,
    cuts: &[usize],
) -> Result<UncheckedClusterFile<'elf>, String> {
    prove_range_levels_reference_as(elf, input, options, cuts, None)
}

/// Build the selected tight format with all range workers in one process.
pub(crate) fn prove_range_compression_reference_unchecked<'elf>(
    elf: &'elf [u8],
    input: &[u8],
    options: &BlockOptions,
    cuts: &[usize],
    compression: ProofCompression,
) -> Result<UncheckedClusterFile<'elf>, String> {
    prove_range_levels_reference_as(elf, input, options, cuts, Some(compression))
}

fn prove_range_levels_reference_as<'elf>(
    elf: &'elf [u8],
    input: &[u8],
    options: &BlockOptions,
    cuts: &[usize],
    compression: Option<ProofCompression>,
) -> Result<UncheckedClusterFile<'elf>, String> {
    crate::base_only::refuse_recursion()?;
    let format = range_block_format()?;
    #[cfg(not(test))]
    crate::zf_format::ZfFormat::install(format.zf)?;
    let opts = super::proof::block_base_options_under(&format.zf);
    if cuts.is_empty() {
        return prove_one_range(
            elf,
            input,
            &opts,
            &format,
            options,
            compression,
            Clock::default(),
        );
    }
    let clock = Clock::reference();
    let (base, prepared, (map, owners)) =
        crate::block_whir::prove_range_reference(elf, input, &opts, &format, options, cuts, clock)
            .map_err(|e| e.to_string())?;
    let statement = base.statement();
    if map.is_none() && compression.is_some() {
        drop(base);
        drop(prepared);
        return prove_one_range(elf, input, &opts, &format, options, compression, clock);
    }
    let plan = cluster_plan(
        elf,
        &opts,
        &format,
        statement,
        Some(&prepared),
        map.as_ref(),
    )?;
    clock.mark("leaf-plan-done");
    let join_format = compression.map_or_else(
        || JoinFormat::legacy(LastLevel::pinned()),
        JoinFormat::compression,
    );
    let mut retained = None;
    let (proof, points) = if map.is_some() {
        let bounds = cluster_bounds(&plan)?;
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
                prove_leaf_staged(&plan, leaf, &arena, lane)
            })
            .collect::<Result<Vec<_>, _>>()?;
        prove_join_staged(
            &plan.child_layout(),
            level_rounds(&plan),
            leaves,
            join_format,
            Some(bounds.join),
            clock,
            &mut retained,
        )?
    } else {
        let arena = block_leaf_arena(&plan, &base, 0)?;
        clock.mark("leaf-arena-done");
        (
            prove_single_staged(&plan, &arena, LastLevel::pinned(), clock)?,
            Vec::new(),
        )
    };
    if let (Some(compression), Some(map)) = (compression, map.as_ref()) {
        return compressed_join_shipment(
            elf,
            statement.to_owned(),
            &plan,
            map.clone(),
            compression,
            proof,
            points,
            retained,
            clock,
        );
    }
    UncheckedClusterFile::encode(
        elf,
        statement.to_owned(),
        &proof,
        ShipmentCheck::Range(map),
        &points,
        clock,
    )
}

#[cfg(all(test, feature = "cuda"))]
fn assert_card_artifacts_match_host(elf: &[u8], statement: BlockStatement<'_>, map: &LeafMap) {
    let format = range_block_format().unwrap();
    let last = LastLevel::pinned();
    let opts = crate::lfm::proof::block_base_options_under(&format.zf);
    let derive = |on_host| {
        let (plan, leaves, join) = derive_join(
            elf,
            &opts,
            &format,
            statement,
            map,
            last,
            on_host,
            |_, _, _| Ok(()),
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
            .all(|key| std::env::var(key).as_deref() == Ok("1"))
    }

    /// Whether a libtest run reports exactly one test, passed.
    pub(crate) fn one_test_passed(stdout: &str) -> bool {
        stdout
            .lines()
            .any(|line| line.starts_with("test result: ok. 1 passed; 0 failed;"))
    }

    /// Runs `test` (ignored or not) alone in a child of this test binary
    /// under the deterministic settings and the dedup last-level wire. Panics
    /// unless that one test ran and passed.
    pub(crate) fn run_alone(test: &str) {
        let mut child = std::process::Command::new(std::env::current_exe().unwrap());
        child.args(["--exact", test, "--include-ignored", "--test-threads=1"]);
        for key in FIXED {
            child.env(key, "1");
        }
        let result = child
            .env("LAMBDA_VM_LAST_LEVEL_WIRE", "dedup")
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
