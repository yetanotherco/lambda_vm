//! The fixed partition's Closing leaves, their join, and its committed wrapping chain.

use super::*;
use crate::block_whir::BlockFormat;
use crate::lfm::{
    block_node::{BlockLayout, bind_fixed_leaf_join},
    whir_block::finish_program,
    wlfm_leg::{emit_wlfm_leg, wlfm_leg_builder},
};

const CHAIN_KIND: ChainKind = ChainKind::FixedClosingHost;

pub(super) fn leaf_child(plan: &WhirBlockPlan, build: &WlfmBuild) -> WlfmChild {
    WlfmChild {
        artifacts: build.artifacts.without_columns(),
        num_public_words: plan.child_layout().total(),
        cap_mux: plan.cap_mux(),
    }
}

pub(super) fn join_program(
    plan: &WhirBlockPlan,
    children: &[&WlfmChild],
) -> Result<LfmProgram, String> {
    check_children(plan, children)?;
    emit_join(plan.child_layout(), plan.cap_mux(), children)
}

pub(super) fn emit_join(
    layout: BlockLayout,
    cap_mux: Option<CapMux>,
    children: &[&WlfmChild],
) -> Result<LfmProgram, String> {
    let mut builder = wlfm_leg_builder();
    if let Some(cap) = cap_mux {
        builder = builder.with_cap_mux(cap);
    }
    let mut legs = Vec::with_capacity(children.len());
    for child in children {
        let arena = builder.declare_arena(0);
        legs.push(emit_wlfm_leg(&mut builder, child, arena)?);
    }
    bind_fixed_leaf_join(&mut builder, &legs, &layout);
    finish_program(builder).map(|program| program.with_lean_tail(level_lean_tail(1)))
}

pub(super) fn check_children(plan: &WhirBlockPlan, children: &[&WlfmChild]) -> Result<(), String> {
    if children.len() != plan.partition().num_leaves()
        || children.len() < 2
        || children.iter().any(|child| {
            child.artifacts.prep != WlfmPrep::Closing
                || child.num_public_words != plan.child_layout().total()
        })
    {
        return Err("the fixed join requires every enrolled Closing leaf".into());
    }
    Ok(())
}

pub(super) fn prepare(
    plan: &WhirBlockPlan,
    program: &LfmProgram,
    index: usize,
    requested: ProofCompression,
) -> Result<WlfmPrebuild, String> {
    prepare_as_level_bound(
        requested.stop(),
        index,
        requested.last(),
        CHAIN_KIND,
        |rate, levers| {
            prepare_level_packs_as(program, rate, levers, level_rounds(plan), false, false)
        },
    )
}

pub(super) fn prepare_wrap(
    plan: &WhirBlockPlan,
    program: &LfmProgram,
    index: usize,
    requested: ProofCompression,
    genuine_c5: bool,
) -> Result<WlfmPrebuild, String> {
    if genuine_c5 && index == FIXED_WIDE_LEVEL {
        let closing = prepare_as_level_bound(
            LevelStop::Levels(index + 1),
            index,
            requested.last(),
            CHAIN_KIND,
            |rate, levers| {
                prepare_level_packs_as(program, rate, levers, level_rounds(plan), false, false)
            },
        )?;
        let a = closing.artifacts();
        let fits = fits_wrap(a, requested.last().rate, 2)?;
        // A non-final Closing level continues the chain with all its normal
        // constraints. The next program must pass the regular c5 wrap guard.
        if !fits {
            return Ok(closing);
        }
    }
    let pre = prepare(plan, program, index, requested)?;
    if genuine_c5 && index == FIXED_WIDE_LEVEL + 1 {
        let a = pre.artifacts();
        if a.prep != WlfmPrep::ClosingHost {
            return Err(
                "the giant's one extra level did not produce a genuine committed c5 final".into(),
            );
        }
        check_wrap_shape(a, 2)?;
    }
    Ok(pre)
}

pub(in crate::lfm) fn derive(
    elf: &[u8],
    format: &BlockFormat,
    statement: crate::block_whir::BlockStatement<'_>,
    cuts: &[usize],
    requested: ProofCompression,
    narrow_c5: bool,
) -> Result<FixedChain, String> {
    let options = crate::lfm::proof::block_base_options_under(&format.zf);
    let plan = level_plan_with(
        elf.into(),
        &options,
        format,
        statement,
        PreparedRootsFrom::KeyBuild,
        None,
        false,
    )?
    .with_fixed_leaf_cuts(cuts)?;
    let mut children = Vec::with_capacity(cuts.len() - 1);
    for leaf in 0..cuts.len() - 1 {
        let program = plan.leaf_program(leaf)?;
        let build = prepare(&plan, &program, 1, requested)?.commit(StackPlace::Host)?;
        children.push(leaf_child(&plan, &build));
    }
    let children: Vec<_> = children.iter().collect();
    let program = join_program(&plan, &children)?;
    let mut level = prepare(&plan, &program, 1, requested)?.commit(StackPlace::Host)?;
    let record = |level: &WlfmBuild| {
        (
            level.artifacts.program_id,
            level
                .artifacts
                .stacks
                .iter()
                .flat_map(|stack| stack.roots.iter().copied())
                .collect(),
        )
    };
    let mut levels = vec![record(&level)];
    for index in 2..=MAX_LEVELS {
        let child = child_of_build(&plan, &level, index - 1);
        let (program, _) = next_program(&child, index, false)?;
        drop(level);
        level =
            prepare_wrap(&plan, &program, index, requested, narrow_c5)?.commit(StackPlace::Host)?;
        levels.push(record(&level));
        if !level_more(requested.stop(), index, &level) {
            if level.artifacts.prep != WlfmPrep::ClosingHost {
                return Err("the fixed join requires a committed final".into());
            }
            return Ok(FixedChain {
                compression: chain_compression(requested, &level.artifacts),
                plan,
                levels,
                last: level.artifacts,
                prev: Some(child.artifacts),
            });
        }
    }
    Err("the enrolled fixed join has no final wrap".into())
}
