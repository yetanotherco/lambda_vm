//! PoC B census (tests only, ignored): the fixed chain's level-2 program over the level 1 of two
//! exact keys, by region: the front, each child group's argue (GKR ladders, batched rounds, each
//! table's term, the claim reduction) and opening, the closing (instruction-column) opening and
//! the tail. Prints `POCB` lines; asserts nothing beyond the derivation succeeding.

use super::*;
use crate::lfm::route2_routing::R2Profile;

/// The guest the shape statements are built over (`POC_B_ELF`, a test-only path override).
fn elf() -> Vec<u8> {
    let path =
        std::env::var("POC_B_ELF").unwrap_or_else(|_| "/root/zf/r125/in/ethrex_gp2.elf".into());
    std::fs::read(&path).unwrap_or_else(|e| panic!("the guest ELF {path}: {e}"))
}

/// One child's level-1 geometry and its level-2 program's regions.
pub(super) struct Census {
    pub tuple: [u8; 6],
    /// Per group: (AIR name, num_vars, main width) per table.
    pub groups: Vec<Vec<(String, u8, usize)>>,
    /// Per group: (n_stack, polys) of its stack.
    pub layouts: Vec<(usize, usize)>,
    /// The closing stack: (n_stack, polys, tables).
    pub closing: (usize, usize, usize),
    /// (label, instructions) in emission order.
    pub regions: Vec<(String, usize)>,
    pub l1_instrs: usize,
    pub l2_instrs: usize,
}

/// The chain's level 1 for `tuple` under the Tight profile at compression 4, as the key build
/// derives it, and its level-2 program, marked.
pub(super) fn census(elf: &[u8], tuple: [u8; 6]) -> Result<Census, String> {
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let statement =
        crate::lfm::route2_shape_key::statement_for_shape(elf, &format, tuple, R2Profile::Tight)?;
    let compression = ProofCompression::Four;
    let options = crate::lfm::proof::block_base_options_under(&format.zf);
    let t = std::time::Instant::now();
    let plan = level_plan_with(
        elf.into(),
        &options,
        &format,
        statement.view(),
        PreparedRootsFrom::KeyBuild,
        None,
        false,
    )?;
    let (program, _, _) = plan.closed_block_program_marked_timed(true)?;
    fixed_level1_admitted(&program)?;
    let l1_instrs = program.instrs.len();
    println!(
        "POCB {tuple:?} level 1 program: {l1_instrs} instructions in {:.1}s",
        t.elapsed().as_secs_f64()
    );
    let (stop, last) = (compression.stop(), compression.last());
    let rounds = level_rounds(&plan);
    let pre = prepare_as_level_bound(stop, 1, last, ChainKind::FixedClosing, |rate, levers| {
        prepare_level_packs_as(&program, rate, levers, rounds, false, false)
    })?;
    drop(program);
    let build = pre.commit(StackPlace::Host)?;
    println!(
        "POCB {tuple:?} level 1 committed at {:.1}s",
        t.elapsed().as_secs_f64()
    );
    let child = child_of_build(&plan, &build, 1);
    drop(build);
    let a = &child.artifacts;
    let airs = a.airs();
    let refs = airs.air_refs();
    let shapes = a.shapes(&airs);
    let groups: Vec<Vec<(String, u8, usize)>> = a
        .groups()
        .iter()
        .map(|tables| {
            tables
                .iter()
                .map(|&t| (refs[t].name().to_string(), a.table_num_vars[t], shapes[t].0))
                .collect()
        })
        .collect();
    let stacked = a.stacked_shapes(&airs)?;
    let (layouts, _) = crate::multilinear_prove::stacks(&stacked, &a.sizes, &a.config)
        .map_err(|e| format!("{e:?}"))?;
    let layouts: Vec<(usize, usize)> = layouts
        .iter()
        .map(|l| (l.n_stack(), l.num_polys()))
        .collect();
    let closing = a
        .stacks
        .first()
        .map(|s| (s.layout.n_stack(), s.layout.num_polys(), s.tables.len()))
        .unwrap_or_default();
    crate::lfm::verify_stamps::poc_marks_arm();
    let (l2, _) = next_program(&child, 2, false)?;
    let marks = crate::lfm::verify_stamps::poc_marks_take();
    let l2_instrs = l2.instrs.len();
    let mut regions = Vec::with_capacity(marks.len() + 1);
    let mut from = 0usize;
    for (label, at) in marks {
        regions.push((label, at - from));
        from = at;
    }
    regions.push(("publish+finish".into(), l2_instrs - from));
    let g = &l2.groups;
    let chips = [
        ("CONST", &g.const_),
        ("BALU", &g.balu),
        ("XALU", &g.xalu),
        ("SELECT", &g.select),
        ("BITDEC", &g.bitdec),
        ("LANES", &g.lanes),
        ("HINT", &g.hint),
        ("PUBLIC", &g.public),
        ("B3L_HEAD", &g.b3l),
        ("LEAN_MUX", &g.mux),
        ("LEAN_CAP", &g.cap),
        ("LEAN_CAP_READ", &g.cap_read),
    ];
    let rows: Vec<String> = chips
        .iter()
        .map(|(n, c)| format!("{n} {}/{}", c.real_rows, c.padded_rows))
        .collect();
    let padded: usize = chips.iter().map(|(_, c)| c.padded_rows).sum();
    println!(
        "POCB {tuple:?} level 2 program: {l2_instrs} instructions, padded rows {padded} ({})",
        rows.join(", ")
    );
    Ok(Census {
        tuple,
        groups,
        layouts,
        closing,
        regions,
        l1_instrs,
        l2_instrs,
    })
}

/// Region totals of one census: front, per group (gkr, rounds, terms, reduce, argue rest, open,
/// group rest), closing, tail.
pub(super) fn print_census(c: &Census) {
    let tag = format!("{:?}", c.tuple);
    println!(
        "POCB {tag} child: {} groups, tables {}, closing stack n_stack {} polys {} tables {}",
        c.groups.len(),
        c.groups.iter().map(Vec::len).sum::<usize>(),
        c.closing.0,
        c.closing.1,
        c.closing.2
    );
    for (g, (tables, layout)) in c.groups.iter().zip(&c.layouts).enumerate() {
        let list: Vec<String> = tables
            .iter()
            .map(|(n, v, w)| format!("{n}:{v}x{w}"))
            .collect();
        println!(
            "POCB {tag} child group {g}: n_stack {} polys {} | {}",
            layout.0,
            layout.1,
            list.join(" ")
        );
    }
    // Fold the per-table labels into per-group sums.
    let mut group = 0usize;
    let mut acc: std::collections::BTreeMap<String, usize> = Default::default();
    let mut lines: Vec<String> = Vec::new();
    for (label, n) in &c.regions {
        let key = if label.starts_with("term") {
            "terms".to_string()
        } else if label.starts_with("rounds") {
            "rounds".to_string()
        } else {
            label.clone()
        };
        if label == "front" || label == "closing" || label == "closure" || label == "publish+finish"
        {
            lines.push(format!("POCB {tag} region {label}: {n}"));
            continue;
        }
        if label.starts_with("term") {
            lines.push(format!("POCB {tag} region g{group}.{label}: {n}"));
        }
        *acc.entry(key).or_default() += n;
        if label == &format!("g{group}.end") {
            let get = |k: &str| acc.get(k).copied().unwrap_or(0);
            let total: usize = acc.values().sum();
            lines.push(format!(
                "POCB {tag} region g{group}: total {total} = gkr {} + rounds {} + terms {} + reduce {} + argue-rest {} + open {} + rest {}",
                get("gkr"),
                get("rounds"),
                get("terms"),
                get("reduce"),
                get(&format!("g{group}.argue")),
                get(&format!("g{group}.open")),
                get(&format!("g{group}.end")),
            ));
            acc.clear();
            group += 1;
        }
    }
    for l in lines {
        println!("{l}");
    }
    println!(
        "POCB {tag} totals: level 1 {} instructions, level 2 {} instructions",
        c.l1_instrs, c.l2_instrs
    );
}

/// The two named blocks' 128 tuples (out-128-fk-port.md): 25475471 and 25481021.
#[test]
#[ignore = "PoC B census: derives two real fixed level-1 programs (box only)"]
fn poc_b_level2_census() {
    let elf = elf();
    let small = census(&elf, [6, 4, 0, 0, 3, 1]).expect("25475471's tuple");
    print_census(&small);
    let large = census(&elf, [12, 8, 2, 0, 5, 1]).expect("25481021's tuple");
    print_census(&large);
}

// ---------------------------------------------------------------------------------------------
// Round-3 step 4: the ORDINARY chain's level-2 and level-3 legs, segmented into bodies with the
// S0 census (`lfm::s0_census`, routine scopes in the emitters), for two blocks.

/// The block statement of a published 128 file (fixed or ordinary), split cleared.
pub(super) fn statement_of(path: &str) -> crate::block_whir::OwnedBlockStatement {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    use crate::lfm::levels_file::BlockLevelsFile as F;
    let (_, f) = F::from_fixed_published(&bytes, None)
        .or_else(|_| F::from_published(&bytes, None))
        .or_else(|_| F::from_range_published(&bytes, None))
        .expect("a block file");
    let mut s = f.statement;
    s.split = None;
    s
}

/// The program `emit` builds on this thread, with the census hook armed: its instructions and
/// the routine marks.
pub(super) fn marked<T>(
    emit: impl FnOnce() -> Result<T, String>,
) -> (T, Vec<(usize, &'static str, bool)>, usize) {
    use crate::lfm::builder::census_hook as hook;
    hook::ON.with(|o| o.set(true));
    hook::N.with(|n| n.set(0));
    hook::MARKS.with(|m| m.borrow_mut().clear());
    // The census keeps the leg's marks (design B's two-card leaf paging would take them).
    crate::lfm::whir_block::CENSUS_KEEPS_MARKS.with(|c| c.set(true));
    let r = emit();
    crate::lfm::whir_block::CENSUS_KEEPS_MARKS.with(|c| c.set(false));
    hook::ON.with(|o| o.set(false));
    let counted = hook::N.with(|n| n.get());
    let marks = hook::MARKS.with(|m| std::mem::take(&mut *m.borrow_mut()));
    (r.expect("the program"), marks, counted)
}

type Shapes = [std::collections::HashMap<u128, (u64, &'static str, u64)>; 2];

/// Per granularity: shape -> instances, from the census's segmentation.
fn instances(
    instrs: &[super::super::instr::Instr],
    marks: &[(usize, &'static str, bool)],
) -> (Shapes, Vec<String>) {
    let c = crate::lfm::s0_census_canon::census_of(instrs, marks);
    let with = |g: usize| {
        c.bodies[g]
            .iter()
            .map(|(h, (n, l))| (*h, (*n, *l, c.counts[g].get(h).copied().unwrap_or(0))))
            .collect()
    };
    (([with(0), with(1)]), c.lines)
}

/// The ordinary chain of one block under compression 4: level 1 (Ladders leaf, digested), then
/// each next level's leg program, censused, until the last level. Returns per level (2, 3, ..)
/// the census bodies.
fn ordinary_legs(elf: &[u8], name: &str, path: &str) -> Vec<(usize, usize, Shapes)> {
    use crate::block_whir::BlockFormat;
    let st = statement_of(path);
    let format = BlockFormat::DEFAULT;
    let presets = crate::lfm::whir_block::verifier_presets(format);
    let opts = presets.base_options.clone();
    let t = std::time::Instant::now();
    let plan = level_plan_with(
        elf.into(),
        &opts,
        &format,
        st.view(),
        PreparedRootsFrom::Commit,
        None,
        false,
    )
    .expect("the plan");
    let compression = ProofCompression::Four;
    let (stop, last) = (compression.stop(), compression.last());
    let program = plan.closed_block_program().expect("level 1");
    println!(
        "POCB4 {name} level 1: {} instructions, {} groups, emitted at {:.1}s",
        program.instrs.len(),
        plan.num_groups(),
        t.elapsed().as_secs_f64()
    );
    let level1 = build_level_bound(
        program,
        level_rounds(&plan),
        true,
        (stop, 1),
        last,
        Some(*plan.id()),
    )
    .expect("level 1's build");
    println!(
        "POCB4 {name} level 1 built (digested {}) at {:.1}s",
        level1.build.artifacts.prep == crate::lfm::wlfm::WlfmPrep::Digested,
        t.elapsed().as_secs_f64()
    );
    let mut build = level1.build;
    drop(level1.program);
    let mut out = Vec::new();
    let mut index = 1usize;
    while level_more(stop, index, &build) {
        let child = child_of_build(&plan, &build, index);
        let a = &child.artifacts;
        {
            let airs = a.airs();
            let refs = airs.air_refs();
            for (g, tables) in a.groups().iter().enumerate() {
                let list: Vec<String> = tables
                    .iter()
                    .map(|&t| format!("{}:{}", refs[t].name(), a.table_num_vars[t]))
                    .collect();
                println!(
                    "POCB4 {name} level {index} child group {g}: {}",
                    list.join(" ")
                );
            }
        }
        index += 1;
        let rounds = child.artifacts.rounds;
        let kind = ChainKind::after(&child.artifacts);
        let (program, marks, counted) = marked(|| levels_leg_program(&child));
        assert_eq!(
            counted,
            program.instrs.len(),
            "the census counted every instruction"
        );
        let (bodies, lines) = instances(&program.instrs, &marks);
        println!(
            "POCB4 {name} level {index} program: {} instructions, {} marks",
            program.instrs.len(),
            marks.len()
        );
        for l in &lines {
            println!("POCB4 {name} level {index} {l}");
        }
        out.push((index, program.instrs.len(), bodies));
        let level = build_level_bound(program, rounds, true, (stop, index), last, kind)
            .expect("the level's build");
        build = level.build;
    }
    println!(
        "POCB4 {name} chain: {index} levels at {:.1}s",
        t.elapsed().as_secs_f64()
    );
    out
}

/// Round-3 step 4: is each ordinary leg (levels 2 and 3) one small body set for both blocks,
/// with the child's heights only as counts? `POC_B_FILES` = `name=path,name=path` (published
/// 128 files; the statement is read from them).
#[test]
#[ignore = "PoC B step 4: derives two real ordinary chains (box only)"]
#[allow(clippy::type_complexity)]
fn poc_b_ordinary_leg_census() {
    let elf = elf();
    let files = std::env::var("POC_B_FILES").expect("POC_B_FILES");
    let mut per: Vec<(String, Vec<(usize, usize, Shapes)>)> = Vec::new();
    for spec in files.split(',') {
        let (name, path) = spec.split_once('=').expect("name=path");
        per.push((name.to_string(), ordinary_legs(&elf, name, path)));
    }
    let levels: std::collections::BTreeSet<usize> = per
        .iter()
        .flat_map(|(_, v)| v.iter().map(|(i, _, _)| *i))
        .collect();
    for level in levels {
        for (g, gran) in ["routine", "group"].iter().enumerate() {
            let mut union: std::collections::HashMap<u128, (u64, &'static str, u64)> =
                Default::default();
            for (_, v) in &per {
                for (i, _, b) in v {
                    if *i == level {
                        union.extend(b[g].iter().map(|(h, x)| (*h, *x)));
                    }
                }
            }
            let rom: u64 = union.values().map(|x| x.0).sum();
            println!(
                "POCB4 UNION level {level} {gran}: bodies {} ROM {rom}",
                union.len()
            );
            for (name, v) in &per {
                let Some((_, n, mine)) = v.iter().find(|(i, _, _)| *i == level) else {
                    println!("POCB4 UNION level {level} {gran} {name}: no such level");
                    continue;
                };
                let others: std::collections::HashSet<u128> = per
                    .iter()
                    .filter(|(o, _)| o != name)
                    .flat_map(|(_, w)| {
                        w.iter()
                            .filter(|(i, _, _)| *i == level)
                            .flat_map(|(_, _, b)| b[g].keys().copied())
                    })
                    .collect();
                let own: Vec<(u128, (u64, &'static str, u64))> = mine[g]
                    .iter()
                    .filter(|(h, _)| !others.contains(h))
                    .map(|(h, x)| (*h, *x))
                    .collect();
                let own_rom: u64 = own.iter().map(|(_, x)| x.0).sum();
                // Instructions (non-const) covered by shared and by block-only shapes.
                let own_cov: u64 = own.iter().map(|(_, x)| x.0 * x.2).sum();
                let all_cov: u64 = mine[g].values().map(|x| x.0 * x.2).sum();
                println!(
                    "POCB4 UNION level {level} {gran} {name}: program {n}, bodies {}, only here {} (ROM {own_rom}); instrs in bodies {all_cov}, in block-only bodies {own_cov} ({:.1} %)",
                    mine[g].len(),
                    own.len(),
                    100.0 * own_cov as f64 / all_cov.max(1) as f64
                );
                let mut by: std::collections::BTreeMap<&'static str, (u64, u64)> =
                    Default::default();
                for (_, (k, l, c)) in &own {
                    let e = by.entry(l).or_default();
                    e.0 += 1;
                    e.1 += k * c;
                }
                let mut by: Vec<_> = by.into_iter().collect();
                by.sort_by(|a, b| b.1.1.cmp(&a.1.1));
                for (l, (c, k)) in by.iter().take(20) {
                    println!(
                        "POCB4 UNION level {level} {gran} {name}   only-here {l}: {c} bodies, {k} instrs covered"
                    );
                }
            }
        }
    }
}
