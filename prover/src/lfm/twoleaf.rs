//! Design A7 (PoC, `ZF_A7_TWOLEAF=1`): the Pair's fixed level 1 as TWO fixed leaves by statement
//! place (D-DESIGNA-TWOLEAF): leaf 0 = groups `[0, k)` (the carrier: it subtracts the COMMIT
//! target), leaf 1 = groups `[k, n)`, each its own Closing level-1 program, its own WHIR
//! transcript and its own one-chain closing; level 2 = a fixed join of both leaves
//! ([`bind_fixed_leaf_join`]); level 3 on = today's fixed chain above it (the depth-3 guard, the
//! evaluated final). The cut `k` is a function of the tuple's program (the place rule,
//! [`cuts`]), so the key count stays one per tuple class.

use super::giant_leaf::leaf_child;
use super::*;
use crate::lfm::{
    block_node::bind_fixed_leaf_join,
    whir_block::finish_program,
    wlfm_leg::{emit_wlfm_leg_marked, wlfm_leg_builder},
};

/// The join's level in the chain: the leaves are level 1.
pub(crate) const JOIN_LEVEL: usize = 2;

/// The PoC switch (prover, key build and loader read the same word; it dies after the A/B).
pub(crate) fn on() -> bool {
    std::env::var("ZF_A7_TWOLEAF").is_ok_and(|v| v == "1")
}

/// ★ The place rule: `[0, k, n]` with `k` the cut that best balances the two leaves' estimated
/// costs (the plan's per-group costs, [`WhirBlockPlan::costs`]; ties to the smaller `k`). A
/// function of the plan's program (its tuple), never of the proof. Design A11: the plan's costs,
/// not a count pass over every group's rows, so the coordinator's leaf 1 is walked at once.
pub(crate) fn cuts(plan: &WhirBlockPlan) -> Result<Vec<usize>, String> {
    let n = plan.num_groups();
    if n < 2 {
        return Err("two leaves need at least two groups".into());
    }
    let k = balanced_cut(plan.costs().iter().map(|&c| c as u64).collect());
    eprintln!("A7 CUTS groups={n} k={k} (estimated costs)");
    Ok(vec![0, k, n])
}

/// The cut `k` in `1..n` that best balances `weights[..k]` against `weights[k..]` for leaf 0's
/// target share (ties to the smaller `k`).
fn balanced_cut(weights: Vec<u64>) -> usize {
    let n = weights.len();
    let total: u64 = weights.iter().sum();
    // PoC (`ZF_A7_LEFT_PCT`, default 66): leaf 0's (the worker's) target share of the estimated
    // costs. Read by the prover and the key's derivation alike, so a key parameter. Design A11,
    // Box B, 13 first-visit blocks: 50 / 60 / 66 / 72 / 78 = 1.43 / 1.38 / 1.34 / 1.32 / 1.36x
    // ordinary. Design A13 (parts executed at once): Bulgaria (the live 2x class, 6 blocks, two
    // runs each) 72 / 66 / 60 = 1.21-1.22 / 1.175-1.18 / 1.17-1.18x; Box B 66 = 72 within noise.
    let pct: u64 = std::env::var("ZF_A7_LEFT_PCT")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|p| (1..100).contains(p))
        .unwrap_or(66);
    let mut best = (u64::MAX, 1);
    let mut prefix = 0u64;
    for k in 1..n {
        prefix += weights[k - 1];
        let worst = (prefix * 100 / pct).max((total - prefix) * 100 / (100 - pct));
        if worst < best.0 {
            best = (worst, k);
        }
    }
    best.1
}

/// The fixed join over both leaves, a level-2 program: one W-leg per leaf (each against its own
/// shape and identity), every public word but the share equal, the shares summed to zero, the
/// first leaf's block words republished (the top layout).
pub(crate) fn join_program(
    plan: &WhirBlockPlan,
    children: &[&WlfmChild],
) -> Result<LfmProgram, String> {
    join_program_marked(plan, children).map(|made| made.program)
}

/// [`join_program`] with its legs' arenas and marks.
pub(crate) fn join_program_marked(
    plan: &WhirBlockPlan,
    children: &[&WlfmChild],
) -> Result<JoinMade, String> {
    if children.len() != 2
        || children.iter().any(|child| {
            child.artifacts.prep != WlfmPrep::Closing
                || child.num_public_words != plan.child_layout().total()
        })
    {
        return Err("the two-leaf join requires two Closing leaves".into());
    }
    let mut builder = wlfm_leg_builder();
    if let Some(cap) = plan.cap_mux() {
        builder = builder.with_cap_mux(cap);
    }
    let mut legs = Vec::with_capacity(children.len());
    let mut marks = [Vec::new(), Vec::new()];
    let mut arenas = [0; 2];
    for (k, child) in children.iter().enumerate() {
        let arena = builder.declare_arena(0);
        arenas[k] = arena;
        legs.push(emit_wlfm_leg_marked(
            &mut builder,
            child,
            arena,
            Some(&mut marks[k]),
        )?);
    }
    bind_fixed_leaf_join(&mut builder, &legs, &plan.child_layout());
    let program = finish_program(builder)?
        .with_lean_tail(chain_lean_tail(ChainKind::FixedClosing, JOIN_LEVEL));
    Ok(JoinMade {
        program,
        marks,
        arenas,
    })
}

/// The join's program with each leg's arena and where its parts end (the front, each group,
/// the closing): what its execution streams over.
pub(crate) struct JoinMade {
    pub(crate) program: LfmProgram,
    pub(crate) marks: [Vec<u32>; 2],
    pub(crate) arenas: [crate::lfm::instr::ArenaId; 2],
}

/// The join's arena pieces: leg 0's parts, then leg 1's, numbered in that order.
fn join_pieces(made: &JoinMade) -> Vec<crate::lfm::executor::ArenaPiece> {
    let mut pieces = Vec::new();
    for (arena, marks) in made.arenas.iter().zip(&made.marks) {
        let mut start = 0u32;
        for &end in marks {
            pieces.push(crate::lfm::executor::ArenaPiece {
                arena: *arena,
                start,
                len: end - start,
                group: pieces.len(),
            });
            start = end;
        }
    }
    pieces
}

/// A leaf's host preparation (level 1, a non-last Closing level).
pub(crate) fn prepare_leaf(
    plan: &WhirBlockPlan,
    program: &LfmProgram,
    (stop, last): (LevelStop, LastLevel),
) -> Result<WlfmPrebuild, String> {
    prepare_as_level_bound(stop, 1, last, ChainKind::FixedClosing, |rate, levers| {
        prepare_level_packs_as(program, rate, levers, level_rounds(plan), false, false)
    })
}

/// The join's host preparation (level 2: a fixed level never takes the wrap below level 3).
pub(crate) fn prepare_join(
    plan: &WhirBlockPlan,
    program: &LfmProgram,
    (stop, last): (LevelStop, LastLevel),
) -> Result<WlfmPrebuild, String> {
    prepare_as_level_bound(
        stop,
        JOIN_LEVEL,
        last,
        ChainKind::FixedClosing,
        |rate, levers| {
            prepare_level_packs_as(program, rate, levers, level_rounds(plan), false, false)
        },
    )
}

/// The level above `child` (index `index` from 3): its program and host preparation, the fixed
/// chain's rules (L2-b's tail under its word, the depth-3 guard, the evaluated final).
pub(crate) fn prepare_upper(
    child: &WlfmChild,
    index: usize,
    (stop, last): (LevelStop, LastLevel),
) -> Result<(LfmProgram, WlfmPrebuild), String> {
    let (program, _) = next_program_at(child, index, false, stop, last)?;
    let rounds = child.artifacts.rounds;
    let kind = ChainKind::after(&child.artifacts);
    if kind != ChainKind::FixedClosing {
        return Err(format!(
            "two leaves: level {} is not a closing level",
            index - 1
        ));
    }
    let pre = prepare_as_level_bound(stop, index, last, kind, |rate, levers| {
        prepare_level_packs_as(&program, rate, levers, rounds, false, false)
    })?;
    Ok((program, pre))
}

/// Whether a chain whose `index`-th level built `build` goes on.
pub(crate) fn more(stop: LevelStop, index: usize, build: &WlfmBuild) -> bool {
    level_more(stop, index, build)
}

/// ★ The two-leaf chain's derivation (the key build and the loader): the plan, the place cuts,
/// both leaves' identities, the join, then every level to the evaluated final. Records one entry
/// per PHYSICAL level, so the entry's level count is the chain's depth (the verifier builds the
/// last level at index `level_count` from the stated level below, [`chain_lean_tail`] and the
/// levers by index): level 1 = leaf 0's record (leaf 1's identity is bound as a constant of the
/// join's program, as leaf 0's is), level 2 = the join, then each level above it.
pub(crate) fn derive(
    elf: &[u8],
    format: &crate::block_whir::BlockFormat,
    statement: crate::block_whir::BlockStatement<'_>,
    requested: ProofCompression,
) -> Result<(FixedChain, Vec<usize>), String> {
    let options = crate::lfm::proof::block_base_options_under(&format.zf);
    let plan = level_plan_with(
        elf.into(),
        &options,
        format,
        statement,
        PreparedRootsFrom::KeyBuild,
        None,
        false,
    )?;
    if !plan.has_route2_leaf() {
        return Err("two leaves: route 2 does not govern this statement".into());
    }
    let sl = (requested.stop(), requested.last());
    let cuts = cuts(&plan)?;
    let plan = plan.with_fixed_leaf_cuts(&cuts)?;
    let record = |b: &WlfmBuild| {
        (
            b.artifacts.program_id,
            b.artifacts
                .stacks
                .iter()
                .flat_map(|s| s.roots.iter().copied())
                .collect::<Vec<_>>(),
        )
    };
    let mut levels = Vec::new();
    let mut children = Vec::with_capacity(2);
    for leaf in 0..2 {
        let program = plan.leaf_program(leaf)?;
        fixed_level1_admitted(&program)?;
        let build = prepare_leaf(&plan, &program, sl)?.commit(StackPlace::Host)?;
        if leaf == 0 {
            levels.push(record(&build));
        }
        children.push(leaf_child(&plan, &build));
    }
    let children: Vec<_> = children.iter().collect();
    let program = join_program(&plan, &children)?;
    let mut build = prepare_join(&plan, &program, sl)?.commit(StackPlace::Host)?;
    levels.push(record(&build));
    for index in JOIN_LEVEL + 1..=MAX_LEVELS {
        let child = child_of_build(&plan, &build, index - 1);
        let (_, pre) = prepare_upper(&child, index, sl)?;
        build = pre.commit(StackPlace::Host)?;
        levels.push(record(&build));
        if !more(sl.0, index, &build) {
            return Ok((
                FixedChain {
                    compression: chain_compression(requested, &build.artifacts),
                    plan,
                    levels,
                    last: build.artifacts,
                    prev: Some(child.artifacts),
                },
                cuts,
            ));
        }
    }
    Err(format!("two leaves: no last level in {MAX_LEVELS}"))
}

// ---------------------------------------------------------------------------------------------
// The Pair's prover side (PoC): the cuts and leaf programs per tuple, the worker's leaf hand-off,
// and the coordinator's join and chain above it.
// ---------------------------------------------------------------------------------------------

fn cuts_cache() -> &'static std::sync::Mutex<
    std::collections::HashMap<crate::lfm::program_cache::ProgramKey, Vec<usize>>,
> {
    static CACHE: std::sync::OnceLock<
        std::sync::Mutex<
            std::collections::HashMap<crate::lfm::program_cache::ProgramKey, Vec<usize>>,
        >,
    > = std::sync::OnceLock::new();
    CACHE.get_or_init(Default::default)
}

/// [`cuts`] kept per tuple (the plan's fixed program key): the count pass runs once a tuple.
pub(crate) fn cuts_cached(plan: &WhirBlockPlan) -> Result<Vec<usize>, String> {
    let key = plan.r2_fixed_program_key("a7-twoleaf-cuts-1", &[]);
    if let Some(key) = key
        && let Some(cuts) = cuts_cache()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
            .cloned()
    {
        return Ok(cuts);
    }
    let t = std::time::Instant::now();
    let made = cuts(plan)?;
    eprintln!("A7 CUTS counted in {:.3} s", t.elapsed().as_secs_f64());
    if let Some(key) = key {
        cuts_cache()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, made.clone());
    }
    Ok(made)
}

/// [`cuts_cached`]'s entry for the plan's tuple, if counted.
pub(crate) fn cuts_known(plan: &WhirBlockPlan) -> Option<Vec<usize>> {
    let key = plan.r2_fixed_program_key("a7-twoleaf-cuts-1", &[])?;
    cuts_cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&key)
        .cloned()
}

/// Design A10 (PoC, `ZF_A10_LAZYCUT=1`): a first visit's leaf 0 walked while its cuts are counted
/// on another thread ([`cuts_cached`]): the walk stops at the cut once it is known. Refused (the
/// caller emits again on the cuts) when the walk passed the cut first.
pub(crate) fn leaf0_programmed_lazy(
    plan: &WhirBlockPlan,
) -> Result<(Programmed, Vec<usize>), String> {
    let t = std::time::Instant::now();
    let (tx, rx) = std::sync::mpsc::channel::<Result<Vec<usize>, String>>();
    let made = std::thread::scope(|scope| {
        scope.spawn(move || {
            let _ = tx.send(cuts_cached(plan));
        });
        let got: std::cell::RefCell<Option<Result<Vec<usize>, String>>> = Default::default();
        let made = plan.fixed_cut_leaf_marked_lazy(
            0,
            0,
            &mut || match got.borrow_mut().take() {
                Some(r) => r,
                None => rx
                    .recv()
                    .map_err(|_| "the cuts' thread ended".to_string())?,
            },
            &mut || {
                if got.borrow().is_none()
                    && let Ok(r) = rx.try_recv()
                {
                    *got.borrow_mut() = Some(r);
                }
                match &*got.borrow() {
                    Some(Ok(c)) => Some(c.clone()),
                    _ => None,
                }
            },
        );
        made
    });
    let (program, marks, cuts) = made?;
    let emitted = t.elapsed().as_secs_f64();
    let setup = a12_setup_or(&program, &marks);
    eprintln!(
        "A10 LAZYCUT leaf 0 emitted {} instrs in {emitted:.3} s beside its cuts {cuts:?} (setup {:.3} s)",
        program.instrs.len(),
        t.elapsed().as_secs_f64() - emitted
    );
    Ok(((program, marks, emitted, 0.0, None, Some(setup)), cuts))
}

/// The executor's setup for a leaf's pieces: the one made beside its compile (design A12), else
/// made now.
fn a12_setup_or(program: &LfmProgram, marks: &[u32]) -> crate::lfm::executor::PiecedSetup {
    #[cfg(feature = "parallel")]
    if let Some(setup) = crate::lfm::whir_block::take_a12_setup() {
        if crate::lfm::whir_block::a12_check() {
            let whole = super::super::executor::pieced_setup(
                &program.instrs,
                program.num_addrs,
                level1_arena_pieces(marks),
            );
            eprintln!(
                "A12 SETUPEQ: {}",
                if whole.same_as(&setup) {
                    "EQUAL"
                } else {
                    "DIFFER"
                }
            );
            return whole;
        }
        return setup;
    }
    super::super::executor::pieced_setup(
        &program.instrs,
        program.num_addrs,
        level1_arena_pieces(marks),
    )
}

/// Leaf `k`'s program with its marks and the executor's setup for its pieces (a [`Programmed`]).
pub(crate) fn leaf_programmed(
    plan: &WhirBlockPlan,
    cuts: &[usize],
    k: usize,
) -> Result<Programmed, String> {
    let t = std::time::Instant::now();
    let (program, marks) = plan.fixed_cut_leaf_marked(cuts, k)?;
    let emitted = t.elapsed().as_secs_f64();
    let setup = a12_setup_or(&program, &marks);
    eprintln!(
        "A7 LEAF {k} emitted {} instrs in {emitted:.3} s (setup {:.3} s)",
        program.instrs.len(),
        t.elapsed().as_secs_f64() - emitted
    );
    Ok((program, marks, emitted, 0.0, None, Some(setup)))
}

/// Design A8 (PoC, `--fixed=stamp`): leaf `k` stamped from its bodies cached under `key` (design
/// A's level 1, [`level1_designa_over`]); on a miss emitted, its bodies cut, compared with a stamp
/// (`A2 STAMPEQ`) and checked in when equal.
pub(crate) fn leaf_designa(
    plan: &WhirBlockPlan,
    cuts: &[usize],
    k: usize,
    key: Option<crate::lfm::program_cache::ProgramKey>,
    kept_setup: Option<(Vec<u32>, crate::lfm::executor::PiecedSetup)>,
    recycled: Option<LfmProgram>,
) -> Result<Programmed, String> {
    let t = std::time::Instant::now();
    let made = level1_designa_over(key, kept_setup, recycled, || {
        let made = leaf_programmed(plan, cuts, k)?;
        let ends = crate::lfm::whir_block::take_part_ends().ok_or("design A8: no part ends")?;
        let groups: Vec<usize> = (cuts[k]..cuts[k + 1]).collect();
        Ok((made, ends, plan.l1_part_keys_over(&groups)))
    })?;
    eprintln!(
        "A8 LEAF {k} stamped/emitted {} instrs in {:.3} s",
        made.0.instrs.len(),
        t.elapsed().as_secs_f64()
    );
    Ok(made)
}

/// Design A14 (A/B word `ZF_A14_LEGSTREAM=1`, both processes): the worker streams its leaf's
/// leg-0 pieces to the coordinator as its prove opens each group, so the join's leg 0 executes
/// beside the worker's prove instead of after its leaf lands.
pub(crate) fn legstream_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZF_A14_LEGSTREAM").as_deref() == Ok("1"))
}

/// Design A14: the worker's leaf proved, each of its leg-0 pieces (the words the join's leg 0
/// reads, as [`LevelPieces`] makes them for this end's leaf 1) handed to `send` from a thread of
/// its own as the prove opens its group. The same proof.
pub(crate) fn prove_leaf_streaming(
    plan: &WhirBlockPlan,
    build: &WlfmBuild,
    filled: super::super::proof::LfmFilled,
    send: &(dyn Fn(usize, Vec<LfmWord>) + Sync),
) -> Result<WlfmProof, String> {
    let child = leaf_child(plan, build);
    let public = filled.public_words().to_vec();
    let pieces = LevelPieces::default();
    let (tx, rx) = std::sync::mpsc::channel::<(usize, Vec<LfmWord>)>();
    let proof = std::thread::scope(|scope| {
        let forward = scope.spawn(move || {
            for (i, words) in rx {
                send(i, words);
            }
        });
        let proof = super::super::wlfm::prove_wlfm_traces_observed(
            build,
            filled,
            prefix_check(),
            WlfmProving::Streamed,
            &|opened| pieces.send(&child, &public, &tx, opened),
        );
        drop(tx);
        let _ = forward.join();
        proof
    });
    let proof = proof.map_err(|e| format!("level 1 (leaf 0): {e}"))?;
    pieces.finish(1)?;
    Ok(proof)
}

/// What the worker hands the coordinator: its leaf's proof and the shape its identity is
/// rebuilt from (the coordinator checks the rebuilt identity against the one sent).
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct LeafHandoff {
    proof: WlfmProof,
    program_id: multilinear::whir_commit::Commitment,
    lfm_chunks: Vec<Vec<usize>>,
    b3l: super::super::b3l_tables::B3lShape,
    roots: Vec<multilinear::whir_commit::Commitment>,
}

/// The worker's leaf hand-off bytes.
pub(crate) fn encode_handoff(build: &WlfmBuild, proof: WlfmProof) -> Result<Vec<u8>, String> {
    let a = &build.artifacts;
    let handoff = LeafHandoff {
        proof,
        program_id: a.program_id,
        lfm_chunks: a.lfm_chunks.clone(),
        b3l: a.b3l.clone(),
        roots: a
            .stacks
            .iter()
            .flat_map(|s| s.roots.iter().copied())
            .collect(),
    };
    rkyv::to_bytes::<rkyv::rancor::Error>(&handoff)
        .map(|b| b.to_vec())
        .map_err(|e| e.to_string())
}

/// The coordinator's reading of the worker's hand-off: the leaf's child (its identity rebuilt
/// from its shape under level 1's levers) and its proof.
pub(crate) fn decode_handoff(
    plan: &WhirBlockPlan,
    bytes: &[u8],
) -> Result<(WlfmChild, WlfmProof), String> {
    let mut aligned = rkyv::util::AlignedVec::<16>::with_capacity(bytes.len());
    aligned.extend_from_slice(bytes);
    let h: LeafHandoff =
        rkyv::from_bytes::<_, rkyv::rancor::Error>(&aligned).map_err(|e| e.to_string())?;
    let child = child_from_shape(plan, h.lfm_chunks, h.b3l, h.roots, h.program_id)?;
    Ok((child, h.proof))
}

/// The leaf's child from its stated shape, refused unless its rebuilt identity is the one sent.
fn child_from_shape(
    plan: &WhirBlockPlan,
    lfm_chunks: Vec<Vec<usize>>,
    b3l: super::super::b3l_tables::B3lShape,
    roots: Vec<multilinear::whir_commit::Commitment>,
    program_id: multilinear::whir_commit::Commitment,
) -> Result<WlfmChild, String> {
    let artifacts = super::super::wlfm::closing_artifacts_from_shape(
        lfm_chunks,
        b3l,
        level_rate(),
        levers_bound(DEFAULT_BLOCK_LAST, ChainKind::FixedClosing, 1, false),
        level_rounds(plan),
        roots,
    )?;
    if artifacts.program_id != program_id {
        return Err("the worker's leaf: its shape's identity is not the one it sent".into());
    }
    Ok(WlfmChild {
        artifacts,
        num_public_words: plan.child_layout().total(),
        cap_mux: plan.cap_mux(),
    })
}

/// Design A11: the worker's leaf shape, sent as soon as its leaf's
/// build is committed (before its prove), so the coordinator makes the join's program and host
/// preparation beside both leaves' proves. The leaf's hand-off later carries the same shape; the
/// coordinator refuses a leaf whose identity is not the one announced here.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct LeafShape {
    program_id: multilinear::whir_commit::Commitment,
    lfm_chunks: Vec<Vec<usize>>,
    b3l: super::super::b3l_tables::B3lShape,
    roots: Vec<multilinear::whir_commit::Commitment>,
}

/// The worker's leaf-shape bytes (its committed build's identity and shape).
pub(crate) fn encode_shape(build: &WlfmBuild) -> Result<Vec<u8>, String> {
    let a = &build.artifacts;
    let shape = LeafShape {
        program_id: a.program_id,
        lfm_chunks: a.lfm_chunks.clone(),
        b3l: a.b3l.clone(),
        roots: a
            .stacks
            .iter()
            .flat_map(|s| s.roots.iter().copied())
            .collect(),
    };
    rkyv::to_bytes::<rkyv::rancor::Error>(&shape)
        .map(|b| b.to_vec())
        .map_err(|e| e.to_string())
}

/// The coordinator's reading of the worker's leaf shape: the leaf's child, before its proof.
pub(crate) fn decode_shape(plan: &WhirBlockPlan, bytes: &[u8]) -> Result<WlfmChild, String> {
    let mut aligned = rkyv::util::AlignedVec::<16>::with_capacity(bytes.len());
    aligned.extend_from_slice(bytes);
    let s: LeafShape =
        rkyv::from_bytes::<_, rkyv::rancor::Error>(&aligned).map_err(|e| e.to_string())?;
    child_from_shape(plan, s.lfm_chunks, s.b3l, s.roots, s.program_id)
}

/// Design A11: the join made beside both leaves (its program, host preparation, streamed
/// execution) and when (its start, its program, its end; the levels' clock).
struct EarlyJoin {
    made: JoinMade,
    pre: WlfmPrebuild,
    streamed: Option<(super::super::proof::LfmFilled, NextStream)>,
    at: [f64; 3],
}

/// The join kept per (this machine's leaf identity, the chain's stop and last level): the peer
/// leaf's identity it was made for, the program with its marks and its host preparation.
struct JoinEntry {
    peer_id: multilinear::whir_commit::Commitment,
    made: JoinMade,
    kept: WlfmPrebuild,
}

fn join_cache() -> &'static std::sync::Mutex<std::collections::HashMap<Vec<u8>, JoinEntry>> {
    static CACHE: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<Vec<u8>, JoinEntry>>,
    > = std::sync::OnceLock::new();
    CACHE.get_or_init(Default::default)
}

/// ★ The coordinator's two-leaf levels after its leaf is executed and filled (the Pair, under
/// `ZF_A7_TWOLEAF=1`): its leaf (leaf 1) proved whole on this card, the worker's leaf 0 taken
/// from the exchange, the join at level 2 (its program and host preparation kept per pair of leaf
/// identities, the warm key's analogue), then each level above it to the final, the next level's
/// program prepared beside the current one's execution and prove. Returns every level this
/// machine built (its leaf, the join, the levels above) and their proofs.
#[allow(clippy::too_many_arguments)]
pub(super) fn prove_pair_upper(
    plan: &WhirBlockPlan,
    mut levels: Vec<Level>,
    filled: super::super::proof::LfmFilled,
    fill: f64,
    (execute_from, executed): (f64, f64),
    times: &mut LevelsTimes,
    t0: std::time::Instant,
    l1_cached: Option<L1Cached>,
    exchange: &mut dyn super::super::wlfm::GroupExchange,
    (stop, last): (LevelStop, LastLevel),
    (stream_opts, stream_wrap): (StreamOpts, bool),
) -> Result<(Vec<Level>, Vec<WlfmProof>, Vec<TablePoints>), String> {
    let now = || t0.elapsed().as_secs_f64();
    let a14_in = now();
    // The leaf's program back into the cache, whole.
    if let Some((key, marks, setup, pair_prebuild)) = l1_cached {
        let program = take_whole_program(&mut levels[0].program, &mut times.sizes);
        super::super::program_cache::check_in(
            key,
            super::super::program_cache::CachedProgram {
                program,
                marks,
                setup,
                pair_prebuild,
            },
        );
    }
    let sl = (stop, last);
    let own_child = leaf_child(plan, &levels[0].build);
    // The join this leaf's last proof used (its program is a function of both leaves' identities,
    // and the peer's is the tuple's): when kept, its execution streams beside this leaf's prove,
    // leg 1 (this leaf) piece by piece as the prove opens its groups, leg 0 (the worker's) as its
    // leaf lands.
    let mut key = own_child.artifacts.program_id.to_vec();
    key.extend_from_slice(format!("{stop:?}{last:?}").as_bytes());
    // Design A8: and the tuple (leaf 0's identity is a function of it, not of leaf 1's: two
    // tuples can share leaf 1 and differ in leaf 0, block 26653161 of the fleet).
    if let Some(tuple) = plan.r2_fixed_program_key("a7-twoleaf-cuts-1", &[]) {
        key.extend_from_slice(&tuple.bytes());
    }
    let predicted = {
        let mut joins = join_cache().lock().unwrap_or_else(|e| e.into_inner());
        let hit = joins.remove(&key);
        // Design A12: on a miss the kept join (another tuple's) is freed now, beside, not when
        // this proof's join is kept: one join a process is held either way.
        let old: Vec<JoinEntry> = if hit.is_none() {
            joins.drain().map(|(_, e)| e).collect()
        } else {
            Vec::new()
        };
        drop(joins);
        super::super::program_cache::drop_beside(old);
        hit
    };
    let streaming = predicted.is_some() && stream_wrap;
    // Design A11: on a miss, the join is made beside both leaves' proves from the worker's
    // announced leaf shape, and streams as the hit's does.
    let early = predicted.is_none();
    let streams = streaming || (early && stream_wrap);
    eprintln!("A14 UPPER in {a14_in:.3} prove from {:.3}", now());
    let t = std::time::Instant::now();
    let scoped = std::thread::scope(|scope| -> Result<_, String> {
        let (tx, rx) = std::sync::mpsc::channel::<(usize, Vec<LfmWord>)>();
        let (tx1, rx1) = std::sync::mpsc::channel::<(usize, Vec<LfmWord>)>();
        let (shape_tx, shape_rx) = std::sync::mpsc::channel::<WlfmChild>();
        let (marks_tx, marks_rx) = std::sync::mpsc::channel::<Vec<u32>>();
        let (n0_tx, n0_rx) = std::sync::mpsc::channel::<usize>();
        let mut streamer = None;
        let mut maker = None;
        if streaming && let Some(p) = predicted.as_ref() {
            let pieces = join_pieces(&p.made);
            let program = &p.made.program;
            let hasher = program.hasher(crate::hash_pin::LEVELS_HASH_SOCKET);
            streamer = Some(scope.spawn(move || {
                stream_level_over_arenas(
                    program,
                    pieces,
                    hasher,
                    rx.into_iter().map(Ok),
                    t0,
                    stream_opts,
                    |_| {},
                )
            }));
            let n0 = p.made.marks[0].len();
            let tx = tx.clone();
            scope.spawn(move || {
                for (i, words) in rx1 {
                    if tx.send((n0 + i, words)).is_err() {
                        break;
                    }
                }
            });
        } else if early {
            // The join's maker: the worker's announced shape, then the join's program (its leg
            // marks handed to both legs' senders), then its host preparation beside its
            // streamed execution.
            let own_child = &own_child;
            maker = Some(scope.spawn(move || -> Result<EarlyJoin, String> {
                let shape = shape_rx
                    .recv()
                    .map_err(|_| "the worker's leaf shape never came".to_string())?;
                let from = now();
                let made = join_program_marked(plan, &[&shape, own_child])?;
                let _ = n0_tx.send(made.marks[0].len());
                let _ = marks_tx.send(made.marks[0].clone());
                let programmed = now();
                let (pre, streamed) = std::thread::scope(|inner| -> Result<_, String> {
                    let program = &made.program;
                    let prep = inner.spawn(move || prepare_join(plan, program, sl));
                    let streamed = if stream_wrap {
                        let pieces = join_pieces(&made);
                        let hasher = program.hasher(crate::hash_pin::LEVELS_HASH_SOCKET);
                        Some(stream_level_over_arenas(
                            program,
                            pieces,
                            hasher,
                            rx.into_iter().map(Ok),
                            t0,
                            stream_opts,
                            |_| {},
                        )?)
                    } else {
                        drop(rx);
                        None
                    };
                    let pre = prep
                        .join()
                        .map_err(|_| "the join's preparation panicked".to_string())??;
                    Ok((pre, streamed))
                })?;
                Ok(EarlyJoin {
                    made,
                    pre,
                    streamed,
                    at: [from, programmed, now()],
                })
            }));
            if stream_wrap {
                let tx = tx.clone();
                scope.spawn(move || {
                    let Ok(n0) = n0_rx.recv() else {
                        return;
                    };
                    for (i, words) in rx1 {
                        if tx.send((n0 + i, words)).is_err() {
                            break;
                        }
                    }
                });
            } else {
                drop(rx1);
            }
        } else {
            drop((rx, rx1));
        }
        // The worker's leaf, read beside this leaf's prove: leg 0 lands as soon as it is in.
        let predicted_ref = predicted.as_ref().filter(|_| streaming);
        let tx0 = tx.clone();
        let peer = scope.spawn(
            move || -> Result<(WlfmChild, WlfmProof, usize, f64), String> {
                // The worker announces its leaf's shape on every proof (it does not know whether
                // this end's join is kept): read on a hit too, and only a miss makes from it.
                let announced = {
                    let bytes = exchange.peer_leaf_shape()?;
                    let shape = decode_shape(plan, &bytes)?;
                    let id = shape.artifacts.program_id;
                    eprintln!("A11 JOIN shape in at {:.3}", now());
                    if early {
                        let _ = shape_tx.send(shape);
                    }
                    id
                };
                drop(shape_tx);
                // Design A14: the worker's leg-0 pieces as its prove opens them, then its leaf.
                let leg_streamed = legstream_on();
                let mut leg_pieces = 0usize;
                let bytes = if leg_streamed {
                    loop {
                        match exchange.peer_leg_piece_or_leaf()? {
                            super::super::wlfm::PeerLegOrLeaf::Piece(i, words) => {
                                leg_pieces += 1;
                                let _ = tx0.send((i, words));
                            }
                            super::super::wlfm::PeerLegOrLeaf::Leaf(bytes) => break bytes,
                        }
                    }
                } else {
                    exchange.peer_leaf()?
                };
                if leg_streamed {
                    eprintln!(
                        "A14 LEGSTREAM {leg_pieces} leg-0 pieces streamed; leaf in at {:.3}",
                        now()
                    );
                }
                let n = bytes.len();
                let (peer_child, peer_proof) = decode_handoff(plan, &bytes)?;
                drop(bytes);
                let at = now();
                if let Some(p) = predicted_ref {
                    if p.peer_id != peer_child.artifacts.program_id {
                        return Err(
                            "the worker's leaf is not the one the kept join was made for".into(),
                        );
                    }
                }
                if let Some(p) = predicted_ref.filter(|_| !leg_streamed) {
                    let arena = wlfm_leg_arena(&peer_child, &peer_proof)?;
                    let mut start = 0usize;
                    for (i, &end) in p.made.marks[0].iter().enumerate() {
                        let end = end as usize;
                        let _ = tx0.send((i, arena[start..end].to_vec()));
                        start = end;
                    }
                }
                if announced != peer_child.artifacts.program_id {
                    return Err("the worker's leaf is not the one its shape announced".into());
                }
                if early && stream_wrap && !leg_streamed {
                    let marks = marks_rx
                        .recv()
                        .map_err(|_| "the early join was never made".to_string())?;
                    let arena = wlfm_leg_arena(&peer_child, &peer_proof)?;
                    let mut start = 0usize;
                    for (i, &end) in marks.iter().enumerate() {
                        let end = end as usize;
                        let _ = tx0.send((i, arena[start..end].to_vec()));
                        start = end;
                    }
                }
                drop(tx0);
                Ok((peer_child, peer_proof, n, at))
            },
        );
        drop(tx);
        let public = filled.public_words().to_vec();
        let pieces = LevelPieces::default();
        let own = super::super::wlfm::prove_wlfm_traces_observed(
            &levels[0].build,
            filled,
            prefix_check(),
            WlfmProving::Streamed,
            &|opened| {
                if streams {
                    pieces.send(&own_child, &public, &tx1, opened);
                }
            },
        );
        drop(tx1);
        let own = own.map_err(|e| format!("level 1 (leaf 1): {e}"))?;
        pieces.finish(1)?;
        let leaf_prove = t.elapsed().as_secs_f64();
        let leaf_end = now();
        let (peer_child, peer_proof, n, peer_at) = peer
            .join()
            .map_err(|_| "the worker's leaf reader panicked".to_string())??;
        eprintln!(
            "A7 PAIR leaf 1 proved at {leaf_end:.3}; leaf 0 ({n} B) in at {peer_at:.3} (read beside leaf 1's prove){}",
            if streaming {
                "; the join streams"
            } else if early {
                "; the join is made early"
            } else {
                ""
            }
        );
        let mut streamed = match streamer {
            Some(handle) => Some(
                handle
                    .join()
                    .map_err(|_| "the join's streamed execution panicked".to_string())??,
            ),
            None => None,
        };
        let early_made = match maker {
            Some(handle) => {
                let mut e = handle
                    .join()
                    .map_err(|_| "the early join's maker panicked".to_string())??;
                eprintln!(
                    "A11 JOIN early: made {:.3}-{:.3}, prepared{} by {:.3} (leaf 1 proved {leaf_end:.3}, leaf 0 in {peer_at:.3})",
                    e.at[0],
                    e.at[1],
                    if e.streamed.is_some() {
                        " and streamed"
                    } else {
                        ""
                    },
                    e.at[2]
                );
                streamed = e.streamed.take();
                Some(e)
            }
            None => None,
        };
        Ok((
            own, peer_child, peer_proof, streamed, leaf_prove, leaf_end, early_made,
        ))
    });
    let (own, peer_child, peer_proof, streamed, leaf_prove, leaf_end, early_made) = scoped?;
    let a14_scoped = now();
    times.levels.push(LevelClock {
        execute_from,
        executed,
        fill,
        prove: leaf_prove,
        end: leaf_end,
    });
    levels[0].build.release_prover_half();
    let a14_released = now();
    // The join: the kept one, or made here (the first proof of this leaf).
    let t = std::time::Instant::now();
    let hit = predicted.is_some();
    let made_early = early_made.is_some();
    let (made, pre, kept) = match (predicted, early_made) {
        (None, Some(e)) => {
            let kept = (e.pre.artifacts().prep == WlfmPrep::Closing)
                .then(|| e.pre.copy_closing_prebuild());
            (e.made, e.pre, kept)
        }
        (Some(p), _) => {
            if p.peer_id != peer_child.artifacts.program_id {
                return Err("the worker's leaf is not the one the kept join was made for".into());
            }
            let pre = p.kept.copy_closing_prebuild();
            (p.made, pre, Some(p.kept))
        }
        (None, None) => {
            let made = join_program_marked(plan, &[&peer_child, &own_child])?;
            let pre = prepare_join(plan, &made.program, sl)?;
            let kept =
                (pre.artifacts().prep == WlfmPrep::Closing).then(|| pre.copy_closing_prebuild());
            (made, pre, kept)
        }
    };
    let JoinMade {
        program,
        marks,
        arenas: join_arenas,
    } = made;
    let peer_id = peer_child.artifacts.program_id;
    let mut check_in = kept.map(|kept| (key, peer_id, marks, join_arenas, kept));
    let setup = t.elapsed().as_secs_f64();
    let t = std::time::Instant::now();
    let mut streamed_in: Option<super::super::proof::LfmFilled> = None;
    let mut arenas: Vec<Vec<LfmWord>> = match streamed {
        Some((filled, _)) => {
            streamed_in = Some(filled);
            Vec::new()
        }
        None => vec![
            wlfm_leg_arena(&peer_child, &peer_proof)?,
            wlfm_leg_arena(&own_child, &own)?,
        ],
    };
    drop(peer_proof);
    let build = commit_level(pre, JOIN_LEVEL)?;
    let committed = t.elapsed().as_secs_f64();
    eprintln!(
        "A7 PAIR join cache {} {} setup {setup:.3} s arenas+commit {committed:.3} s",
        if hit {
            "hit"
        } else if made_early {
            "miss (made early)"
        } else {
            "miss"
        },
        if streamed_in.is_some() {
            "streamed beside leaf 1"
        } else {
            "executed after both leaves"
        },
    );
    let mut proofs = vec![own];
    let mut current = Level { program, build };
    let mut index = JOIN_LEVEL;
    loop {
        let level_from = now();
        let goes_on = more(stop, index, &current.build);
        // As today's chain: the level above streams beside this prove (its execution lands piece by
        // piece as this level opens its groups) under the wrap-stream setting; else it is only
        // prepared beside, and executed after.
        let stream = goes_on && stream_wrap;
        let sizes = &mut times.sizes;
        let check_in = &mut check_in;
        let streamed_now = streamed_in.take();
        let was_streamed = streamed_now.is_some();
        let (proof, next, fill_secs, prove_secs) = std::thread::scope(|scope| {
            let t = std::time::Instant::now();
            let filled = match streamed_now {
                Some(filled) => filled,
                None => super::super::wlfm::execute_and_fill(
                    &current.program,
                    &arenas,
                    current.build.artifacts.hasher,
                )?,
            };
            let fill_secs = t.elapsed().as_secs_f64();
            if index == JOIN_LEVEL
                && let Some((key, peer_id, marks, arenas, kept)) = check_in.take()
            {
                let whole = take_whole_program(&mut current.program, sizes);
                let mut joins = join_cache().lock().unwrap_or_else(|e| e.into_inner());
                // Design A11: one kept join a process (the newest tuple's), as the program cache
                // holds one leaf program on this route. Design A12: the old one freed beside.
                let old: Vec<JoinEntry> = joins.drain().map(|(_, e)| e).collect();
                joins.insert(
                    key,
                    JoinEntry {
                        peer_id,
                        made: JoinMade {
                            program: whole,
                            marks,
                            arenas,
                        },
                        kept,
                    },
                );
                drop(joins);
                super::super::program_cache::drop_beside(old);
            }
            let (tx, rx) = std::sync::mpsc::channel::<(usize, Vec<LfmWord>)>();
            let next = goes_on.then(|| {
                let child = child_of_build(plan, &current.build, index);
                if stream {
                    scope.spawn(move || {
                        stream_next_level_beside(
                            child,
                            stop,
                            index + 1,
                            last,
                            rx,
                            t0,
                            stream_opts,
                            None,
                            false,
                            false,
                        )
                    })
                } else {
                    drop(rx);
                    scope.spawn(move || {
                        prepare_upper(&child, index + 1, sl)
                            .map(|(program, pre)| (program, Some(pre), None))
                    })
                }
            });
            let child = child_of_build(plan, &current.build, index);
            let public = filled.public_words().to_vec();
            let pieces = LevelPieces::default();
            if index == JOIN_LEVEL {
                eprintln!(
                    "A14 JOIN scoped {a14_scoped:.3} released {a14_released:.3} level from {level_from:.3} prove from {:.3}",
                    now()
                );
            }
            let t = std::time::Instant::now();
            let budget = LastLevelBudget::raise(current.build.artifacts.prep);
            let proof = super::super::wlfm::prove_wlfm_traces_observed(
                &current.build,
                filled,
                prefix_check(),
                WlfmProving::Streamed,
                &|opened| {
                    if stream {
                        pieces.send(&child, &public, &tx, opened);
                    }
                },
            );
            drop(budget);
            drop(tx);
            let prove_secs = t.elapsed().as_secs_f64();
            let proof = proof.map_err(|e| format!("level {index}: {e}"))?;
            pieces.finish(index)?;
            let next: Option<StreamedNext> = match next {
                Some(handle) => Some(
                    handle
                        .join()
                        .map_err(|_| "the next level's preparation panicked".to_string())??,
                ),
                None => None,
            };
            Ok::<_, String>((proof, next, fill_secs, prove_secs))
        })?;
        let end = now();
        times.levels.push(LevelClock {
            execute_from: level_from,
            executed: level_from + fill_secs,
            fill: fill_secs,
            prove: prove_secs,
            end,
        });
        eprintln!(
            "A7 PAIR level {index} prep {:?} {} {fill_secs:.3} prove {prove_secs:.3} end {end:.3}",
            current.build.artifacts.prep,
            if was_streamed {
                "streamed, fill"
            } else {
                "execute+fill"
            }
        );
        let Some((program, pre, streamed)) = next else {
            proofs.push(proof);
            levels.push(current);
            break;
        };
        let pre = pre.ok_or("the next level's prebuild was handed on")?;
        match streamed {
            Some((filled, _)) => {
                streamed_in = Some(filled);
                arenas = Vec::new();
            }
            None => {
                let child = child_of_build(plan, &current.build, index);
                arenas = vec![wlfm_leg_arena(&child, &proof)?];
            }
        }
        proofs.push(proof);
        current.build.release_prover_half();
        levels.push(current);
        let build = commit_level(pre, index + 1)?;
        current = Level { program, build };
        index += 1;
    }
    Ok((levels, proofs, Vec::new()))
}
