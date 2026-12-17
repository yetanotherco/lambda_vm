//! Fixed two-leaf join and independent CPU enrollment for block 26617684.

use std::path::Path;

use crate::block_whir::{BlockFormat, OwnedBlockStatement};
use crate::lfm::{
    LfmWord,
    block_node::bind_fixed_leaf_join,
    last_level,
    levels_file::BlockLevelsFile,
    route2_fixed::FixedVerifier,
    route2_key_build,
    whir_block::{finish_program, fixed_leaf_partition},
    wlfm_leg::{emit_wlfm_leg, wlfm_leg_builder},
};
use crate::tables::types::FE;

use super::*;

pub(super) const CUTS: [usize; 3] = [0, 21, 34];
const BLOCK: u64 = 26617684;
const VERSION: &[u8] = b"ZF-FIXED-LEAF-JOIN-1";
const REQUESTED: ProofCompression = ProofCompression::Five;

pub(super) fn leaf_child(plan: &WhirBlockPlan, build: &WlfmBuild) -> WlfmChild {
    WlfmChild {
        artifacts: build.artifacts.without_columns(),
        num_public_words: plan.child_layout().total(),
        cap_mux: plan.cap_mux(),
    }
}

fn join_program(plan: &WhirBlockPlan, children: &[&WlfmChild]) -> Result<LfmProgram, String> {
    let layout = plan.child_layout();
    if children.len() != CUTS.len() - 1
        || children.iter().any(|child| {
            child.artifacts.prep != WlfmPrep::Closing || child.num_public_words != layout.total()
        })
    {
        return Err("the fixed join requires the two enrolled Closing leaves".into());
    }
    let mut builder = wlfm_leg_builder();
    if let Some(cap) = plan.cap_mux() {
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

fn build(
    plan: &WhirBlockPlan,
    program: &LfmProgram,
    index: usize,
    on_host: bool,
) -> Result<WlfmBuild, String> {
    let mut pre = prepare_as_level_bound(
        REQUESTED.stop(),
        index,
        REQUESTED.last(),
        ChainKind::FixedClosing,
        |rate, levers| {
            prepare_level_packs_as(program, rate, levers, level_rounds(plan), false, false)
        },
    )?;
    if on_host {
        return pre.commit(StackPlace::Host);
    }
    if wlfm::narrow_commit() {
        pre.hold_narrow_packs();
    }
    commit_level_staged(pre, index, Clock::default())
}

fn execute(
    program: &LfmProgram,
    build: &WlfmBuild,
    arenas: &[Vec<LfmWord>],
) -> Result<WlfmProof, String> {
    let filled = wlfm::execute_and_fill(program, arenas, build.artifacts.hasher)?;
    wlfm::prove_wlfm_traces_as(build, filled, true, WlfmProving::Streamed)
}

fn check_refusals(
    plan: &WhirBlockPlan,
    program: &LfmProgram,
    arenas: &[Vec<LfmWord>],
) -> Result<(), String> {
    let invalid_cuts: [(&str, &[usize]); 3] = [
        ("missing group", &[1, 21, 34]),
        ("duplicate boundary", &[0, 21, 21, 34]),
        ("reordered boundary", &[0, 22, 21, 34]),
    ];
    for (name, cuts) in invalid_cuts {
        if fixed_leaf_partition(cuts, CUTS[2]).is_ok() {
            return Err(format!("the fixed join admitted a partition with {name}"));
        }
        println!("GIANT REFUSED {name} at partition admission");
    }
    let refused =
        |name, wrong: Vec<Vec<LfmWord>>| match crate::lfm::executor::execute(program, &wrong) {
            Ok(_) => Err(format!("the fixed join executed with {name}")),
            Err(why) => {
                println!("GIANT REFUSED {name} at join execution: {why:?}");
                Ok(())
            }
        };
    let mut reordered = arenas.to_vec();
    reordered.swap(0, 1);
    refused("wrong leaf identity", reordered)?;
    let layout = plan.child_layout();
    for (name, index) in [
        ("mismatched descriptor", layout.desc(0)),
        ("mismatched root", layout.total()),
        ("wrong output", layout.out_half(0)),
        ("wrong carrier share", layout.sum()),
    ] {
        let mut wrong = arenas.to_vec();
        wrong[0][index][0] += FE::from(1u64);
        refused(name, wrong)?;
    }
    Ok(())
}

pub(super) fn prove(
    plan: &WhirBlockPlan,
    statement: &OwnedBlockStatement,
    leaves: Vec<(WlfmChild, WlfmProof)>,
    budget: u64,
    out: &Path,
) -> Result<(), String> {
    let started = Instant::now();
    let children: Vec<_> = leaves.iter().map(|(child, _)| child).collect();
    let program = join_program(plan, &children)?;
    let cost = price(&shape(plan, &program, ChainKind::FixedClosing)?, budget)?;
    if cost.rows > ROW_LIMIT || cost.peak > budget {
        return Err("the fixed join exceeds the row or card gate".into());
    }
    let arenas = leaves
        .iter()
        .map(|(child, proof)| wlfm_leg_arena(child, proof))
        .collect::<Result<Vec<_>, _>>()?;
    let mut level = build(plan, &program, 1, false)?;
    let mut proof = execute(&program, &level, &arenas)?;
    println!("GIANT JOIN secs={:.3}", started.elapsed().as_secs_f64());
    check_refusals(plan, &program, &arenas)?;
    drop((leaves, program, arenas));

    // The joined level is the first of the usual one-parent wrapping chain.
    // The two Closing leaf proofs stay beneath it, in the join's private witness.
    for index in 2..=MAX_LEVELS {
        let child = child_of_build(plan, &level, index - 1);
        let (program, _) = next_program(&child, index, false)?;
        let arenas = [wlfm_leg_arena(&child, &proof)?];
        drop(level);
        let _ = crate::alloc_purge::purge_now();
        level = build(plan, &program, index, false)?;
        proof = execute(&program, &level, &arenas)?;
        if !level_more(REQUESTED.stop(), index, &level) {
            let compression = chain_compression(REQUESTED, &level.artifacts);
            let body = last_level::encode_wrap(plan, &level.artifacts, &proof, &[])?;
            let file = BlockLevelsFile {
                statement: statement.clone(),
                last_level: last_level::fixed_file(compression, &body)?,
            };
            let mut bytes = VERSION.to_vec();
            bytes.extend(file.to_fixed_published_bytes(compression)?);
            std::fs::write(out, &bytes).map_err(|e| e.to_string())?;
            println!(
                "GIANT FILE compression={} bytes={} join_and_wrap_secs={:.3} wraps={}",
                compression.word(),
                bytes.len(),
                started.elapsed().as_secs_f64(),
                index - 1
            );
            return Ok(());
        }
    }
    Err("the fixed join has no final wrap".into())
}

fn derive(
    elf: &[u8],
    format: &BlockFormat,
    statement: &OwnedBlockStatement,
    cuts: &[usize],
) -> Result<FixedChain, String> {
    let options = crate::lfm::proof::block_base_options_under(&format.zf);
    let plan = level_plan_with(
        elf.into(),
        &options,
        format,
        statement.view(),
        PreparedRootsFrom::KeyBuild,
        None,
        false,
    )?
    .with_fixed_leaf_cuts(cuts)?;
    let mut children = Vec::new();
    for leaf in 0..cuts.len() - 1 {
        let program = plan.leaf_program(leaf)?;
        let build = build(&plan, &program, 1, true)?;
        children.push(leaf_child(&plan, &build));
    }
    let children: Vec<_> = children.iter().collect();
    let program = join_program(&plan, &children)?;
    let mut level = build(&plan, &program, 1, true)?;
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
        level = build(&plan, &program, index, true)?;
        levels.push(record(&level));
        if !level_more(REQUESTED.stop(), index, &level) {
            return Ok(FixedChain {
                compression: chain_compression(REQUESTED, &level.artifacts),
                plan,
                levels,
                last: level.artifacts,
                prev: Some(child.artifacts),
            });
        }
    }
    Err("the enrolled fixed join has no final wrap".into())
}

pub(super) fn verify(elf: &[u8], path: &Path) -> Result<(), String> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    let body = bytes
        .strip_prefix(VERSION)
        .ok_or("the proof has no fixed-leaf join version")?;
    let (compression, file) = BlockLevelsFile::from_fixed_published(body, None)?;
    let (format, _, _) = default_block_base()?;
    let started = Instant::now();
    let (entry, _) = route2_key_build::build_entry_with_chain(
        elf,
        &format,
        &file.statement,
        compression,
        BLOCK,
        VERSION,
        || derive(elf, &format, &file.statement, &CUTS),
    )?;
    let key = entry.to_bytes();
    println!(
        "GIANT KEY secs={:.3} bytes={}",
        started.elapsed().as_secs_f64(),
        key.len()
    );
    let started = Instant::now();
    let loaded = FixedVerifier::load_as(&key, elf, &format, compression, false)?;
    if !loaded.keyed {
        return Err("the fixed join verifier did not load its enrolled root directly".into());
    }
    println!("GIANT KEY LOAD secs={:.3}", started.elapsed().as_secs_f64());
    let started = Instant::now();
    loaded.verify_file(body)?;
    println!(
        "GIANT KEY VERIFY secs={:.6}",
        started.elapsed().as_secs_f64()
    );
    let mut mismatched = entry;
    mismatched.last_id[0] ^= 1;
    if FixedVerifier::load_as(&mismatched.to_bytes(), elf, &format, compression, false).is_ok() {
        return Err("the keyed loader accepted a mismatched root identity".into());
    }
    println!("GIANT REFUSED wrong root key at keyed load");
    let started = Instant::now();
    let other = derive(elf, &format, &file.statement, &[0, 20, 34])?;
    let other_compression = other.compression;
    let (other, _) = route2_key_build::build_entry_with_chain(
        elf,
        &format,
        &file.statement,
        other_compression,
        BLOCK,
        VERSION,
        || Ok(other),
    )?;
    let wrong_key =
        FixedVerifier::load_as(&other.to_bytes(), elf, &format, other_compression, false)?;
    if !wrong_key.keyed {
        return Err("the alternate enrollment did not load keyed".into());
    }
    let why = wrong_key
        .verify_file(body)
        .expect_err("the proof verified under the other cut");
    println!(
        "GIANT REFUSED alternate key after {:.3}s: {why}",
        started.elapsed().as_secs_f64()
    );
    Ok(())
}
