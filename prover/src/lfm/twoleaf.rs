//! Design A7 (PoC, `ZF_A7_TWOLEAF=1`): the Pair's fixed level 1 as TWO fixed leaves by statement
//! place (D-DESIGNA-TWOLEAF): leaf 0 = groups `[0, k)` (the carrier: it subtracts the COMMIT
//! target), leaf 1 = groups `[k, n)`, each its own Closing level-1 program, its own WHIR
//! transcript and its own one-chain closing; level 2 = a fixed join of both leaves
//! ([`bind_fixed_leaf_join`]); level 3 on = today's fixed chain above it (the depth-3 guard, the
//! evaluated final). The cut `k` is a function of the tuple's program (the place rule,
//! [`cuts`]), so the key count stays one per tuple class.

use super::giant_leaf::{check_children, leaf_child};
use super::*;
use crate::lfm::{
    block_node::bind_fixed_leaf_join,
    whir_block::{PartsOf, finish_program},
    wlfm_leg::{emit_wlfm_leg, wlfm_leg_builder},
};

/// The join's level in the chain: the leaves are level 1.
pub(crate) const JOIN_LEVEL: usize = 2;

/// The PoC switch (prover, key build and loader read the same word; it dies after the A/B).
pub(crate) fn on() -> bool {
    std::env::var("ZF_A7_TWOLEAF").is_ok_and(|v| v == "1")
}

/// ★ The place rule: `[0, k, n]` with `k` the cut that best balances the two leaves' counted rows
/// (each group's rows by the count pass, summed over chips; ties to the smaller `k`). A function
/// of the plan's program (its tuple), never of the proof.
pub(crate) fn cuts(plan: &WhirBlockPlan) -> Result<Vec<usize>, String> {
    let n = plan.num_groups();
    if n < 2 {
        return Err("two leaves need at least two groups".into());
    }
    let workers = std::thread::available_parallelism().map_or(1, |p| p.get().min(16));
    let counts = plan.count_parts(PartsOf::Closed, workers)?;
    if counts.groups.len() != n {
        return Err(format!(
            "the count pass has {} groups, the plan {n}",
            counts.groups.len()
        ));
    }
    let rows: Vec<u64> = counts
        .groups
        .iter()
        .map(|g| g.rows.iter().map(|&r| r as u64).sum())
        .collect();
    let total: u64 = rows.iter().sum();
    let mut best = (u64::MAX, 1);
    let mut prefix = 0u64;
    for k in 1..n {
        prefix += rows[k - 1];
        let worst = prefix.max(total - prefix);
        if worst < best.0 {
            best = (worst, k);
        }
    }
    let k = best.1;
    let left: u64 = rows[..k].iter().sum();
    eprintln!(
        "A7 CUTS groups={n} k={k} rows left={left} right={} total={total}",
        total - left
    );
    Ok(vec![0, k, n])
}

/// The fixed join over both leaves, a level-2 program: one W-leg per leaf (each against its own
/// shape and identity), every public word but the share equal, the shares summed to zero, the
/// first leaf's block words republished (the top layout).
pub(crate) fn join_program(
    plan: &WhirBlockPlan,
    children: &[&WlfmChild],
) -> Result<LfmProgram, String> {
    check_children(plan, children)?;
    let mut builder = wlfm_leg_builder();
    if let Some(cap) = plan.cap_mux() {
        builder = builder.with_cap_mux(cap);
    }
    let mut legs = Vec::with_capacity(children.len());
    for child in children {
        let arena = builder.declare_arena(0);
        legs.push(emit_wlfm_leg(&mut builder, child, arena)?);
    }
    bind_fixed_leaf_join(&mut builder, &legs, &plan.child_layout());
    finish_program(builder).map(|program| {
        program.with_lean_tail(chain_lean_tail(ChainKind::FixedClosing, JOIN_LEVEL))
    })
}

/// A leaf's host preparation (level 1, a non-last Closing level).
pub(crate) fn prepare_leaf(
    plan: &WhirBlockPlan,
    program: &LfmProgram,
    requested: ProofCompression,
) -> Result<WlfmPrebuild, String> {
    prepare_as_level_bound(
        requested.stop(),
        1,
        requested.last(),
        ChainKind::FixedClosing,
        |rate, levers| {
            prepare_level_packs_as(program, rate, levers, level_rounds(plan), false, false)
        },
    )
}

/// The join's host preparation (level 2: a fixed level never takes the wrap below level 3).
pub(crate) fn prepare_join(
    plan: &WhirBlockPlan,
    program: &LfmProgram,
    requested: ProofCompression,
) -> Result<WlfmPrebuild, String> {
    prepare_as_level_bound(
        requested.stop(),
        JOIN_LEVEL,
        requested.last(),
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
    requested: ProofCompression,
) -> Result<(LfmProgram, WlfmPrebuild), String> {
    let (stop, last) = (requested.stop(), requested.last());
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
pub(crate) fn more(requested: ProofCompression, index: usize, build: &WlfmBuild) -> bool {
    level_more(requested.stop(), index, build)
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
        let build = prepare_leaf(&plan, &program, requested)?.commit(StackPlace::Host)?;
        if leaf == 0 {
            levels.push(record(&build));
        }
        children.push(leaf_child(&plan, &build));
    }
    let children: Vec<_> = children.iter().collect();
    let program = join_program(&plan, &children)?;
    let mut build = prepare_join(&plan, &program, requested)?.commit(StackPlace::Host)?;
    levels.push(record(&build));
    for index in JOIN_LEVEL + 1..=MAX_LEVELS {
        let child = child_of_build(&plan, &build, index - 1);
        let (_, pre) = prepare_upper(&child, index, requested)?;
        build = pre.commit(StackPlace::Host)?;
        levels.push(record(&build));
        if !more(requested, index, &build) {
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
