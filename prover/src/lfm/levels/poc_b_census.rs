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
    let statement = crate::lfm::route2_shape_key::statement_for_shape(
        elf,
        &format,
        tuple,
        R2Profile::Tight,
    )?;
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
