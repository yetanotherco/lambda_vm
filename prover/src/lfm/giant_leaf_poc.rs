//! Box-only diagnostics for fixed leaves over one globally labelled base proof.

use std::{sync::OnceLock, time::Instant};

use multilinear::{gpu, stacked_eval::commit_card_bytes};
use stark::multilinear_table::global_layout;

use super::*;
use crate::lfm::{
    b3l_tables::B3lAirs,
    whir_block::{Shapes, block_leaf_arena},
    wlfm::{self, ProgramRows, TableSource, WlfmAirs, WlfmProving, WlfmShape},
    wlfm_leg::child_planning,
};

#[path = "giant_leaf_join_poc.rs"]
mod join;

const ROW_LIMIT: usize = 55_000_000;

#[derive(Debug)]
struct LeafCost {
    rows: usize,
    peak: u64,
}

fn shape(plan: &WhirBlockPlan, program: &LfmProgram, kind: ChainKind) -> Result<WlfmShape, String> {
    wlfm::wlfm_shape(
        &ProgramRows::of(program),
        level_rate(),
        &levers_bound(DEFAULT_BLOCK_LAST, kind, 1, false),
        level_rounds(plan),
        wlfm::chunk_log(),
    )
}

fn rows_by_chip(shape: &WlfmShape) -> std::collections::BTreeMap<String, usize> {
    let mut rows = std::collections::BTreeMap::new();
    for table in &shape.tables {
        let name = match table.source {
            TableSource::Chip { chip, .. } => format!("chip{chip}"),
            TableSource::Range { .. } => "LFM_RANGE".into(),
            TableSource::Rounds { .. } => "B3L_ROUND".into(),
            TableSource::B2lRounds { .. } => "B2L_ROUND".into(),
            TableSource::Bytes => "B3L_BYTE".into(),
            TableSource::Spread => "B2L_SPREAD".into(),
        };
        *rows.entry(name).or_default() += table.padded;
    }
    rows
}

fn price(shape: &WlfmShape, budget: u64) -> Result<LeafCost, String> {
    let (_, closing) =
        wlfm::closing_stack_layout(&shape.counts, &shape.table_num_vars, &shape.config)?;
    let prepared: u64 = shape
        .tables
        .iter()
        .map(|table| (table.width as u64) * (table.padded as u64))
        .sum();
    let closing_open = gpu::room_turns_for(&closing, &shape.config, true).open;
    let closing_commit = commit_card_bytes(&closing, &shape.config);
    let airs = WlfmAirs {
        lfm: wlfm::whir_lfm_airs(&wlfm::air_options()),
        lfm_chunks: shape.lfm_chunks.clone(),
        b3l: B3lAirs::new(&shape.b3l, &wlfm::air_options()),
    };
    let airs = airs.air_refs();
    let tables = wlfm::table_shapes(&airs, &shape.table_num_vars);
    let stacked = wlfm::stacked_shapes(WlfmPrep::Closing, &tables, &shape.counts)?;
    let planning = child_planning(&shape.config)?;
    let mut start = 0;
    let mut tree = 0;
    let mut carry = 0;
    let mut widest = closing.n_stack();
    let mut open = 0;
    let mut trace_peak = 0;
    for &size in &shape.sizes {
        let end = start + size;
        let layout = global_layout(&stacked[start..end], shape.config.format.stack)
            .map_err(|e| format!("{e:?}"))?;
        widest = widest.max(layout.n_stack());
        let columns: u64 = tables[start..end]
            .iter()
            .map(|&(w, n)| (8 * w as u64) << n)
            .sum();
        let indices: Vec<_> = (start..end).collect();
        let plan = Shapes::build(&airs, &tables, &indices)?.argue_plan(planning);
        let mut group_tree = 0;
        for bin in &plan.bins {
            let mut carried = 0;
            let mut handed_back = 0;
            for &table in bin {
                let table_shape = &plan.shapes[table];
                if table_shape.interactions == 0 {
                    continue;
                }
                let chunk = &plan.chunks[table];
                let cells = 1usize << plan.tree_vars(table);
                for index in 0..chunk.count {
                    let interactions = chunk.range(index, table_shape.interactions).len();
                    let real = (interactions
                        .max((1usize << chunk.slot_vars) / 2 + 1)
                        .min(1usize << chunk.slot_vars))
                        << table_shape.num_vars;
                    let fraction_bytes = 16 * crate::tables::types::EXT_DEGREE as u64;
                    carried += gpu::carry_bytes(cells);
                    handed_back += fraction_bytes * cells.max(real + cells / 2) as u64;
                }
            }
            carry = carry.max(carried);
            // The prover tries the smaller layout when the bin cannot carry its input layers.
            group_tree = group_tree.max(if columns + carried <= budget {
                carried
            } else {
                handed_back
            });
        }
        let group_open = gpu::room_turns_for(&layout, &shape.config, true).open;
        let commit = commit_card_bytes(&layout, &shape.config);
        tree = tree.max(group_tree);
        open = open.max(group_open);
        // The streamed prover can schedule the commit and opening independently of the argue.
        trace_peak = trace_peak.max(columns + group_tree.max(group_open).max(commit));
        start = end;
    }
    let rows = shape.tables.iter().map(|t| t.padded).sum();
    // A closing stack is retired between its commit and opening. In the
    // opening turn price the staged store alongside the retained round-zero
    // tops and opening scratch. The held commit price is a separate reference.
    let round0_top: u64 =
        (1u64 << (closing.n_stack() + shape.config.log_blowup)) * closing.num_polys() as u64;
    let closing_peak = 8 * prepared + round0_top + closing_open;
    let peak = trace_peak.max(closing_peak).max(closing_commit);
    println!(
        "GIANT PRICE rows={rows} tables={} groups={} widest={widest} stack_vars={} stack_columns={} polys={} prepared={prepared} tree={tree} carry={carry} trace_open={open} trace_peak={trace_peak} closing_open={closing_open} closing_peak={closing_peak} held_commit={closing_commit} peak={peak}",
        shape.tables.len(),
        shape.sizes.len(),
        closing.n_stack(),
        closing.placements().len(),
        closing.num_polys()
    );
    Ok(LeafCost { rows, peak })
}

#[test]
#[ignore = "fixed 160-bit giant block, one 5090"]
fn giant_leaf_poc() -> Result<(), String> {
    assert_eq!(crate::security_posture::name(), "production");
    let _permit = crate::lfm::device_permit::serial_for_test();
    let _ = env_logger::builder().is_test(true).try_init();
    let path = |name: &str| -> Result<Vec<u8>, String> {
        std::fs::read(std::env::var(name).map_err(|e| format!("{name}: {e}"))?)
            .map_err(|e| format!("{name}: {e}"))
    };
    let elf = path("BLOCK_WHIR_ELF")?;
    if let Some(path) = std::env::var_os("GIANT_VERIFY") {
        return join::verify(&elf, path.as_ref());
    }
    let input = path("BLOCK_WHIR_INPUT")?;
    let cuts = std::env::var("GIANT_CUTS")
        .map_err(|e| e.to_string())?
        .split(',')
        .map(str::parse)
        .collect::<Result<Vec<usize>, _>>()
        .map_err(|e| e.to_string())?;
    let selection = std::env::var("GIANT_PROVE")
        .ok()
        .map(|v| v.parse::<usize>())
        .transpose()
        .map_err(|e| e.to_string())?;
    let join_path = std::env::var_os("GIANT_JOIN");
    if join_path.is_some() && (selection.is_some() || cuts != join::CUTS) {
        return Err("the joined run requires both enrolled leaves in order".into());
    }

    let (format, options, block_options) = default_block_base()?;
    let roots = OnceLock::new();
    let base_start = Instant::now();
    let (base, _) = crate::block_whir::prove_block_whir_local_observed_groups(
        &elf,
        &input,
        &options,
        &format,
        &block_options,
        &|_, prepared| assert!(roots.set(prepared.to_vec()).is_ok()),
        &|_| {},
    )
    .map_err(|e| e.to_string())?;
    let roots = roots.into_inner().ok_or("missing base prepared roots")?;
    println!(
        "GIANT BASE secs={:.3} groups={}",
        base_start.elapsed().as_secs_f64(),
        base.groups.len()
    );

    let reading = card_settle("giant leaf after base").ok_or("a CUDA device is required")?;
    let _budget = BudgetRelease;
    let budget = take_levels_budget(Some(reading.total))?;
    let plan = fixed_level_plan(
        elf.as_slice().into(),
        &options,
        &format,
        base.statement(),
        &roots,
        FixedRequest::Require,
    )?;
    let compare = std::env::var_os("GIANT_COMPARE").is_some();
    if compare {
        let fixed = plan.closed_block_program_marked_timed(true)?.0;
        fixed_level1_admitted(&fixed)?;
        let fixed = rows_by_chip(&shape(&plan, &fixed, ChainKind::FixedClosing)?);
        let ordinary = fixed_level_plan(
            elf.as_slice().into(),
            &options,
            &format,
            base.statement(),
            &roots,
            FixedRequest::Off,
        )?;
        let program = ordinary.closed_block_program_marked_timed(true)?.0;
        let ordinary = rows_by_chip(&shape(
            &ordinary,
            &program,
            ChainKind::Bound(*ordinary.id()),
        )?);
        println!("GIANT CHIP ordinary={ordinary:?} fixed={fixed:?}");
    }

    let plan = plan.with_fixed_leaf_cuts(&cuts)?;
    let mut fits = true;
    let mut leaves = Vec::new();
    for (leaf, pair) in cuts.windows(2).enumerate() {
        if selection.is_some_and(|k| k != leaf) {
            continue;
        }
        let emit = Instant::now();
        let program = plan.leaf_program(leaf)?;
        fixed_level1_admitted(&program)?;
        println!(
            "GIANT LEAF {leaf} groups={}..{} emit_validate_secs={:.3}",
            pair[0],
            pair[1],
            emit.elapsed().as_secs_f64()
        );
        let cost = price(&shape(&plan, &program, ChainKind::FixedClosing)?, budget)?;
        let leaf_fits = cost.rows <= ROW_LIMIT && cost.peak <= budget;
        println!("GIANT FIT leaf={leaf} fits={leaf_fits} budget={budget}");
        fits &= leaf_fits;
        if selection == Some(leaf) || join_path.is_some() {
            if !leaf_fits {
                return Err(format!("leaf {leaf} exceeds the row or card gate"));
            }
            leaves.push(prove_partial(&plan, &base, leaf, &program)?);
        }
        drop(program);
        let _ = crate::alloc_purge::purge_now();
    }
    if selection.is_some_and(|k| k >= cuts.len() - 1) {
        return Err("GIANT_PROVE names a missing leaf".into());
    }
    if !fits {
        return Err("a fixed leaf exceeds the row or card gate".into());
    }
    if let Some(path) = join_path {
        join::prove(
            &plan,
            &base.statement().to_owned(),
            leaves,
            budget,
            path.as_ref(),
        )?;
    }
    Ok(())
}

fn prove_partial(
    plan: &WhirBlockPlan,
    base: &crate::block_whir::BlockWhirProof,
    leaf: usize,
    program: &LfmProgram,
) -> Result<(WlfmChild, WlfmProof), String> {
    let start = Instant::now();
    let arena = block_leaf_arena(plan, base, leaf)?;
    let arena_secs = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let mut pre = prepare_as_level_bound(
        LevelStop::DEFAULT,
        1,
        DEFAULT_BLOCK_LAST,
        ChainKind::FixedClosing,
        |rate, levers| {
            prepare_level_packs_as(program, rate, levers, level_rounds(plan), false, false)
        },
    )?;
    if wlfm::narrow_commit() {
        pre.hold_narrow_packs();
    }
    let prep_secs = start.elapsed().as_secs_f64();
    let hosts = gpu::gkr_tree_host_builds();
    let reencodes = gpu::open_host_reencodes().0;
    let commits = gpu::commit_counters().2;
    let commit_errors = gpu::commit_errors();
    let reserved = gpu::ledger_reserved();
    gpu::reset_reserved_window();
    let start = Instant::now();
    let build = commit_level_staged(pre, 1, Clock::default())?;
    let commit_secs = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let filled = wlfm::execute_and_fill(program, &arena, build.artifacts.hasher)?;
    let execute_fill_secs = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let proof = wlfm::prove_wlfm_traces_as(&build, filled, true, WlfmProving::Streamed)?;
    let prove_secs = start.elapsed().as_secs_f64();
    let host_commits = gpu::commit_counters().2 - commits;
    let commit_errors = gpu::commit_errors() - commit_errors;
    let host_trees = gpu::gkr_tree_host_builds() - hosts;
    let host_reencodes = gpu::open_host_reencodes().0 - reencodes;
    println!(
        "GIANT PROOF leaf={leaf} arena={arena_secs:.3} prepare={prep_secs:.3} commit={commit_secs:.3} execute_fill={execute_fill_secs:.3} prove={prove_secs:.3} publics={} host_trees={host_trees} host_reencodes={host_reencodes} host_commits={host_commits} commit_errors={commit_errors} reserved={reserved} peak_reserved={} budget={}",
        proof.public_words.len(),
        gpu::reserved_window_peak(),
        gpu::reserve_budget(),
    );
    if host_trees != 0 || host_reencodes != 0 || host_commits != 0 || commit_errors != 0 {
        return Err("a timed fixed leaf used host fallback".into());
    }
    Ok((join::leaf_child(plan, &build), proof))
}
