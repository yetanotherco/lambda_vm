//! D-WHIR-P1 S5's laptop census: the Poseidon1 leaf against RPX's at the
//! median block's shape, by emission alone (a WHIR block statement is shape
//! only, so no proof). The statement is I-PADLEAF §7's instrument's (its
//! measurement branch `padleaf/whir-census-pow`, 18d7d6b20).
//!
//! Run alone: `LAMBDA_VM_WHIR_HASH=rpx … --ignored --exact
//! lfm::whir_p1_census_tests::whir_p1_leaf_census --nocapture`. Prints
//! `CENSUS …` lines: each base's plan, and leaves of one to four full groups
//! and the plan's own heaviest leaf, rows by instruction and padded cells by
//! chip.

use std::collections::BTreeMap;

use super::instr::{BaseOp, Instr};
use super::whir_block::{BlockPartition, WhirBlockPlan};
use crate::block_whir::{BlockFormat, BlockStatement, OwnedBlockStatement};
use stark::proof::options::BaseFormat;

/// The median 25475471's tables (ULTRA mc12's BLOCK CENSUS, #1013), AIR order
/// after the fixed tables: `(kind, [(rows, count)])`, and its 198 pages.
const MEDIAN_MIX: &[(&str, &[(usize, usize)])] = &[
    // COMMIT's table then; COPY sits in its place now, and the old guest wrote its
    // 160-byte output through it in one table of this height.
    ("COPY", &[(256, 1)]),
    ("KECCAK", &[(1 << 17, 1)]),
    ("KECCAK_RND", &[(1 << 16, 35), (1 << 15, 1)]),
    ("ECSM", &[(2048, 1)]),
    ("ECDAS", &[(1 << 17, 4)]),
    ("HINT", &[(1024, 1)]),
    ("CPU", &[(1 << 21, 142), (1 << 20, 1)]),
    // LT's tables as the median block makes them with MEMW_A's timestamp order
    // by the step's limbs (no MEMW_A comparison in LT; the guest 938c3699, its
    // 38 tables' heights in AIR order 20 ×3, 17, 15, 18, 19 ×11, 17, 15, 16 ×2,
    // 18, 19 ×12, 18 ×2, 19, 17), the rest of the mix as above.
    (
        "LT",
        &[
            (1 << 20, 3),
            (1 << 19, 24),
            (1 << 18, 4),
            (1 << 17, 3),
            (1 << 16, 2),
            (1 << 15, 2),
        ],
    ),
    ("SHIFT", &[(1 << 21, 10), (1 << 20, 1)]),
    ("MEMW", &[(1 << 21, 5)]),
    ("MEMW_A", &[(1 << 21, 50), (1 << 17, 1)]),
    ("LOAD", &[(1 << 21, 31)]),
    ("MUL", &[(1 << 20, 1), (1 << 17, 1)]),
    ("DVRM", &[(1 << 14, 1)]),
    (
        "BRANCH",
        &[(1 << 19, 11), (1 << 18, 1), (1 << 17, 1), (1 << 14, 2)],
    ),
    ("PAGE", &[]),
    ("MEMW_R", &[(1 << 21, 292), (1 << 19, 1)]),
    (
        "EQ",
        &[(1 << 18, 4), (1 << 17, 1), (1 << 15, 1), (1 << 14, 2)],
    ),
    (
        "BYTEWISE",
        &[(1 << 20, 7), (1 << 19, 1), (1 << 18, 1), (1 << 17, 2)],
    ),
    ("STORE", &[(1 << 21, 23), (1 << 17, 1)]),
    ("CPU32", &[(1 << 20, 1)]),
];
const MEDIAN_PAGES: usize = 198;
/// MEMW_R's slot under the in-row register format (the production one): the
/// residual register table, one table (the median block's 1.24 M rows of
/// word instructions', chips', HALT's accesses and keep-alives), in place of
/// [`MEDIAN_MIX`]'s MEMW_R tables.
const MEDIAN_RESIDUAL: &[(usize, usize)] = &[(1 << 21, 1)];
const RUNTIME_PAGE_BASE: u64 = 0x4000_0000;

/// The statement of [`MEDIAN_MIX`] over `elf_bytes`, its groups packed as the
/// prover packs them ([`stark::multilinear_block::block_groups`]), its tables
/// in `format`'s register form (under the in-row one, MEMW_R's slot is
/// [`MEDIAN_RESIDUAL`] and the CPU, REGISTER and HALT take their in-row AIRs).
pub(crate) fn median_statement(
    elf_bytes: &[u8],
    opts: &crate::ProofOptions,
    format: &BlockFormat,
) -> OwnedBlockStatement {
    let elf = executor::elf::Elf::load(elf_bytes).expect("load the ELF");
    let elf_pages = crate::tables::trace_builder::Traces::page_configs_from_elf(&elf).len();
    let mut counts = crate::TableCounts {
        cpu: 0,
        lt: 0,
        memw: 0,
        memw_aligned: 0,
        load: 0,
        mul: 0,
        dvrm: 0,
        shift: 0,
        branch: 0,
        memw_register: 0,
        eq: 0,
        bytewise: 0,
        store: 0,
        cpu32: 0,
        keccak: 0,
        keccak_rnd: 0,
        ecsm: 0,
        ecdas: 0,
        hint: 0,
        copy: 0,
        blake3: 0,
        is_wh: 0,
        ecrec: 0,
    };
    let in_row = format.registers == crate::tables::register::RegisterFormat::InRow;
    let mut rows: Vec<usize> = vec![32; crate::FIXED_TABLE_COUNT];
    for &(kind, runs) in MEDIAN_MIX {
        let runs = if in_row && kind == "MEMW_R" {
            MEDIAN_RESIDUAL
        } else {
            runs
        };
        if kind == "PAGE" {
            // Every page table is one row a byte of its page (`page::DEFAULT_PAGE_SIZE`).
            rows.extend(std::iter::repeat_n(
                crate::tables::page::DEFAULT_PAGE_SIZE,
                elf_pages,
            ));
            rows.extend(std::iter::repeat_n(1 << 18, MEDIAN_PAGES - elf_pages));
            continue;
        }
        let n: usize = runs.iter().map(|&(_, c)| c).sum();
        rows.extend(runs.iter().flat_map(|&(r, c)| std::iter::repeat_n(r, c)));
        let slot = match kind {
            "COPY" => &mut counts.copy,
            "KECCAK" => &mut counts.keccak,
            "KECCAK_RND" => &mut counts.keccak_rnd,
            "ECSM" => &mut counts.ecsm,
            "ECDAS" => &mut counts.ecdas,
            "HINT" => &mut counts.hint,
            "CPU" => &mut counts.cpu,
            "LT" => &mut counts.lt,
            "SHIFT" => &mut counts.shift,
            "MEMW" => &mut counts.memw,
            "MEMW_A" => &mut counts.memw_aligned,
            "LOAD" => &mut counts.load,
            "MUL" => &mut counts.mul,
            "DVRM" => &mut counts.dvrm,
            "BRANCH" => &mut counts.branch,
            "MEMW_R" => &mut counts.memw_register,
            "EQ" => &mut counts.eq,
            "BYTEWISE" => &mut counts.bytewise,
            "STORE" => &mut counts.store,
            "CPU32" => &mut counts.cpu32,
            other => panic!("{other}"),
        };
        *slot = n;
    }
    let ranges = vec![crate::RuntimePageRange {
        base: RUNTIME_PAGE_BASE,
        count: (MEDIAN_PAGES - elf_pages) as u64,
    }];
    let page_configs = crate::tables::trace_builder::Traces::page_configs_from_elf_and_runtime(
        &elf,
        &ranges,
        0,
        rows.len(),
    )
    .expect("page configs");
    let mut airs = crate::VmAirs::new(
        &elf,
        opts,
        false,
        &page_configs,
        &counts,
        &vec![4; counts.cpu],
        None,
        true,
        None,
        crate::test_utils::halted_register_commitment(opts, &elf, &[]).preprocessed(),
    );
    if in_row {
        let inputs = crate::BlockAirInputs::new(opts, &elf, vec![4; counts.cpu], &[])
            .expect("the block's inputs");
        airs.swap_in_row_registers(opts, &inputs);
    }
    if format.ecdas != crate::tables::ecdas::EcdasForm::Bytes {
        airs.ecdases = (0..airs.ecdases.len())
            .map(|i| {
                crate::test_utils::create_ecdas_air_for(opts, format.ecdas, &format!("ECDAS[{i}]"))
            })
            .collect();
    }
    // The fixed tables at their preprocessed columns' heights, so group 0
    // emits too (HALT, which has none, stays at the placeholder).
    for (i, air) in airs
        .air_refs()
        .iter()
        .enumerate()
        .take(crate::FIXED_TABLE_COUNT)
    {
        if let Some(column) = air.precomputed_columns().first() {
            rows[i] = column.len();
        }
    }
    println!("CENSUS FIXED ROWS: {:?}", &rows[..crate::FIXED_TABLE_COUNT]);
    let shapes: Vec<(usize, usize)> = airs
        .air_refs()
        .iter()
        .zip(&rows)
        .map(|(air, &r)| (air.trace_layout().0, r.trailing_zeros() as usize))
        .collect();
    let config = format.chain_config(&shapes);
    let sizes =
        stark::multilinear_block::block_groups(&shapes, config.format.stack, format.group_polys)
            .expect("groups");
    let mut at = 0u32;
    let groups: Vec<Vec<u32>> = sizes
        .iter()
        .map(|&size| {
            let g = (at..at + size as u32).collect();
            at += size as u32;
            g
        })
        .collect();
    OwnedBlockStatement {
        table_num_vars: rows.iter().map(|r| r.trailing_zeros() as u8).collect(),
        runtime_page_ranges: ranges,
        table_counts: counts,
        public_output: vec![0; 4],
        num_private_input_pages: 0,
        groups,
        fused_memory: [0, 0],
        word_memory: [0; 7],
        call_tables: Vec::new(),
    }
}

fn kind(instr: &Instr) -> &'static str {
    match instr {
        Instr::Const { .. } => "CONST",
        Instr::BaseAlu { op, .. } => match op {
            BaseOp::Add => "BALU.add",
            BaseOp::Sub => "BALU.sub",
            BaseOp::Mul => "BALU.mul",
            BaseOp::Div => "BALU.div",
            BaseOp::MulAdd => "BALU.muladd",
        },
        Instr::ExtAlu { .. } => "XALU",
        Instr::Select { .. } => "SELECT",
        Instr::Mux { .. } => "MUX",
        Instr::CapTable(_) => "CAPTABLE",
        Instr::CapRead { .. } => "CAPREAD",
        Instr::BitDec { .. } => "BITDEC",
        Instr::Hash { .. } => "HASH",
        Instr::Hash16(_) => "HASH16",
        Instr::KeccakF(_) => "KECCAK",
        Instr::Blake3(_) => "BLAKE3",
        Instr::B3l(_) => "B3L",
        Instr::Hint { .. } | Instr::HintOn { .. } => "HINT",
        Instr::Pack { .. } => "LANES.pack",
        Instr::Unpack { .. } => "LANES.unpack",
        Instr::Public { .. } => "PUBLIC",
    }
}

/// One leaf's census line: instruction rows by kind, then padded cells by chip
/// under the program's own hasher.
fn census_leaf(label: &str, program: &super::compiler::LfmProgram) -> u64 {
    let mut rows: BTreeMap<&'static str, usize> = BTreeMap::new();
    for instr in &program.instrs {
        *rows.entry(kind(instr)).or_default() += 1;
    }
    let balu: usize = rows
        .iter()
        .filter(|(k, _)| k.starts_with("BALU"))
        .map(|(_, r)| *r)
        .sum();
    let chips = super::airs::lfm_chip_census_with_hasher(
        program,
        program.hasher(crate::hash_pin::BLOCK_HASHER),
    );
    let cells: u64 = chips.iter().map(|c| c.main_cells() + c.aux_cells()).sum();
    println!(
        "CENSUS {label} ROWS: BALU={balu} {}",
        rows.iter()
            .map(|(k, r)| format!("{k}={r}"))
            .collect::<Vec<_>>()
            .join(" ")
    );
    println!(
        "CENSUS {label} CHIPS: cells {cells} · {}",
        chips
            .iter()
            .filter(|c| c.real_rows > 0)
            .map(|c| format!(
                "{}={}/{}x{}",
                c.name,
                c.real_rows,
                c.rows,
                c.main_cols + c.aux_cols
            ))
            .collect::<Vec<_>>()
            .join(" ")
    );
    cells
}

/// ★ The S5 census (laptop instrument, `--exact`): per base, the median mix's
/// plan, leaves of 1–4 full groups and the plan's heaviest leaf.
#[test]
#[ignore = "laptop instrument: run alone with --exact"]
fn whir_p1_leaf_census() {
    let elf_bytes = crate::test_utils::asm_elf_bytes("poc_rodata_commit");
    let opts = super::proof::block_base_options();
    let mut four: Vec<(String, u64)> = Vec::new();
    // The block admits its proof family's base only (D-P3B P3): the RPX arm is gone.
    for (name, base) in [("P1", BaseFormat::P1_WHIR)] {
        let production = BlockFormat::production();
        // The tree's default memory format, the pinned split one.
        let format = BlockFormat {
            zf: production.zf.with_base(base),
            memory: crate::tables::fused_memory::MemoryFormat::Split,
            ..production
        };
        let owned = median_statement(&elf_bytes, &opts, &format);
        let statement: BlockStatement<'_> = owned.view();
        let plan = WhirBlockPlan::derive_with(
            &elf_bytes,
            &opts,
            &format,
            statement,
            None,
            super::whir_block::BLOCK_FAN_IN,
            None,
        )
        .expect("the plan derives");
        let costs = plan.costs().to_vec();
        println!(
            "CENSUS {name} PLAN: {} tables · {} groups · {} leaves · cap {} · group costs {:?}",
            owned.table_num_vars.len(),
            plan.num_groups(),
            plan.partition().num_leaves(),
            super::whir_block::LEAF_P1_CAP,
            costs
        );
        let heaviest = (0..plan.partition().num_leaves())
            .max_by_key(|&k| {
                plan.partition()
                    .leaf(k)
                    .iter()
                    .map(|&g| costs[g])
                    .sum::<usize>()
            })
            .expect("a leaf");
        let program = plan.leaf_program(heaviest).expect("the leaf emits");
        census_leaf(
            &format!(
                "{name} PLAN LEAF {heaviest} (groups {:?})",
                plan.partition().leaf(heaviest)
            ),
            &program,
        );
        let n = plan.num_groups();
        let mut lists: Vec<Vec<usize>> =
            vec![vec![1], vec![2, 3], vec![4, 5, 6], vec![7, 8, 9, 10]];
        let used: Vec<usize> = lists.iter().flatten().copied().collect();
        lists.push((0..n).filter(|g| !used.contains(g)).collect());
        let plan = plan.with_partition(BlockPartition::new(lists.clone(), n).expect("covers once"));
        for (k, list) in lists.iter().enumerate().take(4) {
            let program = plan.leaf_program(k).expect("the leaf emits");
            let cells = census_leaf(&format!("{name} LEAF {} GROUPS", list.len()), &program);
            if list.len() == 4 {
                four.push((name.to_string(), cells));
            }
        }
    }
    // The Poseidon1 plan at a 2^17 socket-row cap (three full groups a leaf):
    // the hash table one doubling down from D8a's.
    {
        let production = BlockFormat::production();
        // The tree's default memory format, the pinned split one.
        let format = BlockFormat {
            zf: production.zf.with_base(BaseFormat::P1_WHIR),
            memory: crate::tables::fused_memory::MemoryFormat::Split,
            ..production
        };
        let owned = median_statement(&elf_bytes, &opts, &format);
        let plan = WhirBlockPlan::derive_capped(
            &elf_bytes,
            &opts,
            &format,
            owned.view(),
            None,
            super::whir_block::BLOCK_FAN_IN,
            None,
            1 << 17,
        )
        .expect("the plan derives at 2^17");
        let costs = plan.costs().to_vec();
        let heaviest = (0..plan.partition().num_leaves())
            .max_by_key(|&k| {
                plan.partition()
                    .leaf(k)
                    .iter()
                    .map(|&g| costs[g])
                    .sum::<usize>()
            })
            .expect("a leaf");
        println!(
            "CENSUS P1@2^17 PLAN: {} leaves · heaviest leaf {heaviest} groups {:?}",
            plan.partition().num_leaves(),
            plan.partition().leaf(heaviest)
        );
        let program = plan.leaf_program(heaviest).expect("the leaf emits");
        census_leaf(&format!("P1@2^17 PLAN LEAF {heaviest}"), &program);
    }
    if let [(_, rpx), (_, p1)] = four.as_slice() {
        println!(
            "CENSUS 4-GROUP LEAF CELLS: RPX {rpx} · P1 {p1} · P1/RPX {:.4}",
            *p1 as f64 / *rpx as f64
        );
    }
}

/// A leaf's emitted rows against the plan's: every chip but the constants
/// exactly on the carrier, and on any other leaf less one vector — the COMMIT
/// bus target's rows, the same for every such leaf (`target` keeps the first);
/// the constants (interned) at most the plan's.
fn assert_planned(
    label: &str,
    carrier: bool,
    emitted: ChipRows,
    planned: ChipRows,
    target: &mut Option<ChipRows>,
) {
    assert!(
        emitted.consts <= planned.consts,
        "{label}: {} constants against the plan's {}",
        emitted.consts,
        planned.consts
    );
    let (e, p) = (
        ChipRows {
            consts: 0,
            ..emitted
        },
        ChipRows {
            consts: 0,
            ..planned
        },
    );
    if carrier {
        assert_eq!(e, p, "{label}: the carrier's rows are the plan's");
        return;
    }
    assert!(e.under(p), "{label}: {e:?} past the plan's {p:?}");
    let (ea, pa) = (e.to_array(), p.to_array());
    let gap = ChipRows::from_array(core::array::from_fn(|c| pa[c] - ea[c]));
    match target {
        None => *target = Some(gap),
        Some(t) => assert_eq!(*t, gap, "{label}: a leaf less another target"),
    }
}

/// ★ Every group of the median mix as a one-group Poseidon1 leaf, against the
/// plan's rows for it — the lead's acceptance criterion (10-06; every chip
/// since S6b): the rows the partition admits leaves by ARE the emitted ones,
/// for every group shape the mix has, both prepared kinds included (DECODE's
/// stack in group 0, the ELF pages' genesis), with no fallback
/// ([`assert_planned`]). Then every leaf the plan builds, emitted, stays under
/// every padded height.
///
/// Both prepared kinds need a real guest (a small one's pages are not dense
/// enough for a genesis stack): `CENSUS_ELF=<path>` or `BLOCK_WHIR_ELF` (the
/// box's), which then also asserts both kinds are present; else the small one.
/// Prints `CENSUS GROUP …` and `CENSUS PLAN LEAF …` lines.
#[test]
#[ignore = "instrument (laptop with CENSUS_ELF, box with BLOCK_WHIR_ELF): run with --exact"]
fn whir_p1_group_census() {
    let real = std::env::var("CENSUS_ELF")
        .or_else(|_| std::env::var("BLOCK_WHIR_ELF"))
        .ok();
    let elf_bytes = match &real {
        Some(path) => std::fs::read(path).expect("read the guest ELF"),
        None => crate::test_utils::asm_elf_bytes("poc_rodata_commit"),
    };
    let opts = super::proof::block_base_options();
    let format = p1_format();
    let owned = median_statement(&elf_bytes, &opts, &format);
    let derive = || {
        WhirBlockPlan::derive_with(
            &elf_bytes,
            &opts,
            &format,
            owned.view(),
            None,
            super::whir_block::BLOCK_FAN_IN,
            None,
        )
        .expect("the plan derives")
    };
    let started = std::time::Instant::now();
    let plan = derive();
    println!(
        "CENSUS PLAN DERIVED in {:.2} s (every group emitted once)",
        started.elapsed().as_secs_f64()
    );
    let started = std::time::Instant::now();
    let again = super::whir_block::chip_loads_by_emission(&plan).expect("the probe");
    println!(
        "CENSUS PROBE: {} groups measured in {:.2} s",
        plan.num_groups(),
        started.elapsed().as_secs_f64()
    );
    let n = plan.num_groups();
    let prepared: Vec<usize> = plan.prepared().iter().map(|p| p.group).collect();
    let (loads, front) = plan.chip_loads();
    assert_eq!((loads.to_vec(), front), again, "the probe is deterministic");
    let (loads, front) = (loads.to_vec(), front);
    if real.is_some() {
        assert!(
            prepared.contains(&0) && prepared.iter().any(|&g| g != 0),
            "a real guest's mix has both prepared kinds, got groups {prepared:?}"
        );
    }
    let singles = plan.with_partition(
        BlockPartition::new((0..n).map(|g| vec![g]).collect(), n).expect("one group a leaf"),
    );
    let mut target = None;
    let mut max = ChipRows::default();
    for (g, &load) in loads.iter().enumerate() {
        let emitted = ChipRows::of(&singles.leaf_program(g).expect("the leaf emits"));
        assert_planned(
            &format!("group {g} (prepared {})", prepared.contains(&g)),
            g == CARRIER,
            emitted,
            front.plus(load),
            &mut target,
        );
        println!(
            "CENSUS GROUP {g}: tables {} · prepared {} · cost {} · {load:?}",
            owned.groups[g].len(),
            prepared.contains(&g),
            singles.costs()[g],
        );
        let (m, l) = (max.to_array(), load.to_array());
        max = ChipRows::from_array(core::array::from_fn(|c| m[c].max(l[c])));
    }
    println!("CENSUS GROUP MAX: {max:?}");
    println!("CENSUS FRONT: {front:?} · a non-carrier leaf less {target:?}");

    // The plan at the production cap: every leaf, against its chips' heights —
    // the partition's own (doubled when the production leaf scale doubles the
    // median's leaves, as it does at blowup 2).
    let plan = derive();
    let heights = plan.leaf_bound().expect("the rule's partition").heights;
    let mut target = None;
    for k in 0..plan.partition().num_leaves() {
        let leaf = plan.partition().leaf(k);
        let emitted = ChipRows::of(&plan.leaf_program(k).expect("the leaf emits"));
        let planned = leaf.iter().fold(front, |acc, &g| acc.plus(loads[g]));
        assert_planned(
            &format!("leaf {k}"),
            k == CARRIER,
            emitted,
            planned,
            &mut target,
        );
        println!("CENSUS PLAN LEAF {k}: groups {leaf:?} · {emitted:?}");
        assert!(
            emitted.under(heights),
            "leaf {k} is past a chip's height: {emitted:?}"
        );
    }
}

/// ★ D-ONECHAIN B2-7 (REV-B2-JUDGE §4): the median block's census by
/// emission under `GroupFold::Indexed`, beside `PerPoly`, on the Poseidon1
/// base at the production format: one plan each over the same statement (the
/// groups do not depend on the opening's mode), every group emitted
/// ([`super::whir_block::chip_loads_by_emission`]), the partition at
/// [`P1_LEAF_HEIGHTS`], and every leaf's emitted rows under every chip's
/// height — the socket and bit-dec within the LFM bits guard's 2^19 by the
/// heights' own const-assert.
///
/// Prints `ONECHAIN CENSUS …` lines: per mode the leaves, the L0 socket rows
/// (Σ group costs), the group costs' spread, the heaviest group's chips, and
/// each leaf's emitted chips. Pre-registered (D-ONECHAIN §5, B2): Indexed
/// 6–7 leaves (RED at 8, STOP at ≥ 10), every chip under its height.
#[test]
#[ignore = "instrument (box with BLOCK_WHIR_ELF, or CENSUS_ELF): run with --exact"]
fn whir_onechain_census() {
    let real = std::env::var("CENSUS_ELF")
        .or_else(|_| std::env::var("BLOCK_WHIR_ELF"))
        .ok();
    let elf_bytes = match &real {
        Some(path) => std::fs::read(path).expect("read the guest ELF"),
        None => crate::test_utils::asm_elf_bytes("poc_rodata_commit"),
    };
    let opts = super::proof::block_base_options();
    let per_poly = p1_format();
    let indexed = BlockFormat {
        group: multilinear::whir_chain::GroupFold::Indexed,
        ..p1_format()
    };
    let owned = median_statement(&elf_bytes, &opts, &per_poly);
    let mut leaves_of = Vec::new();
    for (label, format) in [("PerPoly", &per_poly), ("Indexed", &indexed)] {
        let started = std::time::Instant::now();
        let plan = WhirBlockPlan::derive_with(
            &elf_bytes,
            &opts,
            format,
            owned.view(),
            None,
            super::whir_block::BLOCK_FAN_IN,
            None,
        )
        .expect("the plan derives");
        let (loads, front) = plan.chip_loads();
        let costs = plan.costs();
        let mut sorted = costs.to_vec();
        sorted.sort_unstable();
        let heaviest = loads.iter().fold(ChipRows::default(), |m, l| {
            let (m, l) = (m.to_array(), l.to_array());
            ChipRows::from_array(core::array::from_fn(|c| m[c].max(l[c])))
        });
        let leaves = plan.partition().num_leaves();
        // The partition's own heights: doubled when the production leaf scale
        // doubles the median's leaves (at blowup 2).
        let heights = plan.leaf_bound().expect("the rule's partition").heights;
        println!(
            "ONECHAIN CENSUS {label}: {} groups, {leaves} leaves, L0 socket {} (derived in {:.1} \
             s); group costs min {} median {} max {}; heaviest group {heaviest:?}; front {front:?}",
            plan.num_groups(),
            costs.iter().sum::<usize>(),
            started.elapsed().as_secs_f64(),
            sorted[0],
            sorted[sorted.len() / 2],
            sorted[sorted.len() - 1],
        );
        let mut target = None;
        for k in 0..leaves {
            let leaf = plan.partition().leaf(k);
            let emitted = ChipRows::of(&plan.leaf_program(k).expect("the leaf emits"));
            let planned = leaf.iter().fold(front, |acc, &g| acc.plus(loads[g]));
            assert_planned(
                &format!("{label} leaf {k}"),
                k == CARRIER,
                emitted,
                planned,
                &mut target,
            );
            println!(
                "ONECHAIN CENSUS {label} LEAF {k}: {} groups · {emitted:?}",
                leaf.len()
            );
            assert!(
                emitted.under(heights),
                "{label} leaf {k} is past a chip's height: {emitted:?}"
            );
        }
        leaves_of.push(leaves);
    }
    println!(
        "ONECHAIN CENSUS LEAVES: PerPoly {} Indexed {}",
        leaves_of[0], leaves_of[1]
    );
}

// ======================== the leaves' chip heights ========================

use super::whir_block::{
    CARRIER, LeafScale, P1_LEAF_HEIGHTS, P1_LEAF_HEIGHTS_2X, leaf_partition_rows,
    scaled_leaf_partition,
};
use super::whir_chain::ChipRows;

fn p1_format() -> BlockFormat {
    let production = BlockFormat::production();
    // The tree's default memory format, the pinned split one.
    BlockFormat {
        zf: production.zf.with_base(BaseFormat::P1_WHIR),
        memory: crate::tables::fused_memory::MemoryFormat::Split,
        ..production
    }
}

/// [`p1_format`] at blowup 2 (the production rate), every other field its own.
fn p1_format_at_blowup_2() -> BlockFormat {
    let mut format = p1_format();
    format.zf.whir_blowup = 2;
    format
}

fn rows(hash: usize, select: usize, balu: usize, hint: usize) -> ChipRows {
    ChipRows {
        hash,
        select,
        balu,
        hint,
        ..ChipRows::default()
    }
}

/// The census's shapes (median mix, an ethrex ELF; `whir_p1_group_census`): a
/// full group, a full one heavy in the extension ALU (KECCAK_RND's tables), a
/// prepared one (the ELF pages' genesis), and the front.
const FULL: ChipRows = ChipRows {
    hash: 35_744,
    select: 139_878,
    balu: 142_236,
    xalu: 193_562,
    lanes: 129_555,
    hint: 135_333,
    bitdec: 2_415,
    consts: 527,
    public: 0,
    accel: 0,
};
const HEAVY: ChipRows = ChipRows {
    hash: 38_358,
    xalu: 321_505,
    lanes: 147_538,
    hint: 140_290,
    consts: 519,
    ..FULL
};
const PREPARED: ChipRows = ChipRows {
    hash: 48_367,
    select: 172_938,
    balu: 180_090,
    xalu: 350_252,
    lanes: 190_294,
    hint: 185_114,
    bitdec: 3_105,
    consts: 706,
    public: 0,
    accel: 0,
};
const FRONT: ChipRows = ChipRows {
    hash: 287,
    select: 0,
    balu: 0,
    xalu: 17,
    lanes: 544,
    hint: 237,
    bitdec: 0,
    consts: 554,
    public: 5,
    accel: 0,
};

fn sums(loads: &[ChipRows], leaf: &[usize], front: ChipRows) -> ChipRows {
    leaf.iter().fold(front, |acc, &g| acc.plus(loads[g]))
}

/// ★ The partition admits no leaf past any chip's height, whichever chip
/// binds: groups light in the socket but heavy in `Select`, base ALU, hints,
/// lanes, bit decompositions or extension ALU are split where a partition
/// blind to that chip would double it silently. Seven full groups share a
/// leaf, an eighth does not (one 2^18 socket table); six heavy ones do, a
/// seventh not. Every group is placed once, over no more leaves than the rows
/// need, and a group no leaf holds is refused.
#[test]
fn the_p1_partition_keeps_every_chip_under_its_height() {
    let front = FRONT;
    let small = ChipRows {
        xalu: 90_000,
        lanes: 50_000,
        ..rows(9_000, 60_000, 40_000, 50_000)
    };
    for loads in [
        vec![PREPARED, FULL, FULL],
        vec![PREPARED, FULL, HEAVY, FULL, HEAVY, FULL, PREPARED, small],
        [
            vec![PREPARED; 2],
            vec![HEAVY; 8],
            vec![FULL; 68],
            vec![small],
        ]
        .concat(),
    ] {
        let partition = leaf_partition_rows(&loads, front, P1_LEAF_HEIGHTS).expect("partitions");
        for leaf in partition.leaves() {
            assert!(
                sums(&loads, leaf, front).under(P1_LEAF_HEIGHTS),
                "leaf {leaf:?} of {} groups is past a height",
                loads.len()
            );
        }
        // No fewer than the socket's sum allows.
        let hashes: usize = loads.iter().map(|l| l.hash).sum();
        assert!(partition.num_leaves() >= hashes.div_ceil(P1_LEAF_HEIGHTS.hash - front.hash));
        // Deterministic.
        assert_eq!(
            partition,
            leaf_partition_rows(&loads, front, P1_LEAF_HEIGHTS).expect("again")
        );
    }
    let leaves = |loads: &[ChipRows]| {
        leaf_partition_rows(loads, front, P1_LEAF_HEIGHTS)
            .expect("fits")
            .num_leaves()
    };
    assert_eq!(leaves(&[FULL; 7]), 1, "seven full groups are one leaf");
    assert_eq!(leaves(&[FULL; 8]), 2, "an eighth is past the socket");
    assert_eq!(leaves(&[HEAVY; 6]), 1, "six heavy groups are one leaf");
    assert_eq!(leaves(&[HEAVY; 7]), 2, "a seventh is past the socket");
    // The 1× block's nine groups close in two leaves; the median's ninety in
    // thirteen, the socket's lower bound — where balancing alone puts the two
    // prepared groups on two leaves of five full ones and takes fourteen,
    // first fit packs them on one with four.
    let nine = [vec![FULL; 7], vec![PREPARED; 2]].concat();
    assert_eq!(leaves(&nine), 2, "the 1× block's nine groups");
    let ninety = [vec![PREPARED; 2], vec![FULL; 88]].concat();
    assert_eq!(leaves(&ninety), 13, "the median's ninety groups");
    // Any one chip binds: groups light in the socket are split.
    for heavy in [
        rows(10_000, 600_000, 10_000, 10_000),
        rows(10_000, 10_000, 600_000, 10_000),
        rows(10_000, 10_000, 10_000, 600_000),
        ChipRows {
            lanes: 600_000,
            ..rows(10_000, 10_000, 10_000, 10_000)
        },
        ChipRows {
            xalu: 1_100_000,
            ..rows(10_000, 10_000, 10_000, 10_000)
        },
        ChipRows {
            bitdec: 17_000,
            ..rows(10_000, 10_000, 10_000, 10_000)
        },
        ChipRows {
            consts: 4_200,
            ..rows(10_000, 10_000, 10_000, 10_000)
        },
    ] {
        let p = leaf_partition_rows(&[heavy, heavy], front, P1_LEAF_HEIGHTS).expect("fits");
        assert_eq!(
            p.num_leaves(),
            2,
            "{heavy:?} twice is past a height: split, not doubled"
        );
    }
    // ★ Four groups that fit every chip S6 bounded (socket, Select, base ALU,
    // words) but not the extension ALU (2.8 M): the partition splits them; with
    // the XALU bound off — S6's partition — they share a leaf whose XALU
    // crosses 2^21 (arm C on RYZEN 062 padded seven groups' to 2^21 unbounded).
    let xaluy = ChipRows {
        xalu: 700_000,
        ..rows(40_000, 150_000, 150_000, 150_000)
    };
    let set = [xaluy; 4];
    let p = leaf_partition_rows(&set, front, P1_LEAF_HEIGHTS).expect("fits");
    assert_eq!(p.num_leaves(), 2, "split by the extension ALU");
    for leaf in p.leaves() {
        assert!(sums(&set, leaf, front).under(P1_LEAF_HEIGHTS));
    }
    let unbounded = ChipRows {
        xalu: usize::MAX / 2,
        ..P1_LEAF_HEIGHTS
    };
    let blind = leaf_partition_rows(&set, front, unbounded).expect("the XALU-blind partition");
    assert!(
        blind
            .leaves()
            .iter()
            .any(|leaf| sums(&set, leaf, front).xalu > P1_LEAF_HEIGHTS.xalu),
        "the XALU bound is what keeps it under 2^21: {:?}",
        blind.leaves()
    );
    // Refusals: a group past a height, an accelerator row (a WHIR leaf has
    // none), a front past a height.
    let huge = rows(1_000, 1_200_000, 0, 0);
    assert!(leaf_partition_rows(&[FULL, huge], front, P1_LEAF_HEIGHTS).is_err());
    let accel = ChipRows { accel: 1, ..FULL };
    assert!(leaf_partition_rows(&[FULL, accel], front, P1_LEAF_HEIGHTS).is_err());
    assert!(leaf_partition_rows(&[FULL], rows(0, 1 << 20, 0, 0), P1_LEAF_HEIGHTS).is_err());
    assert!(
        leaf_partition_rows(
            &[FULL],
            ChipRows {
                xalu: (1 << 21) + 1,
                ..front
            },
            P1_LEAF_HEIGHTS
        )
        .is_err()
    );
}

/// The doubling rule at its threshold, on the census's group shapes: `loads`
/// built of two prepared groups, four heavy ones and as many full ones as
/// take the single heights to `leaves` leaves.
fn loads_at(leaves: usize) -> Vec<ChipRows> {
    (1..1024)
        .map(|full| [vec![PREPARED; 2], vec![HEAVY; 4], vec![FULL; full]].concat())
        .find(|loads| {
            leaf_partition_rows(loads, FRONT, P1_LEAF_HEIGHTS)
                .expect("fits")
                .num_leaves()
                == leaves
        })
        .expect("some count of full groups takes that many leaves")
}

/// ★ [`LeafScale::DoubleFrom`]`(T)` keeps the single partition while the
/// single heights take `T - 1` leaves, and from `T` partitions again under the
/// doubled heights, to fewer leaves (about half). [`LeafScale::Fixed`] never
/// doubles, and a threshold one above the count does not either.
#[test]
fn the_leaves_double_from_their_threshold() {
    let scaled = |loads: &[ChipRows], scale: LeafScale| {
        scaled_leaf_partition(loads, FRONT, scale, P1_LEAF_HEIGHTS, P1_LEAF_HEIGHTS_2X)
            .expect("partitions")
    };
    for t in [10usize, 12, 18] {
        let under = loads_at(t - 1);
        let single = leaf_partition_rows(&under, FRONT, P1_LEAF_HEIGHTS).expect("fits");
        let (partition, bound) = scaled(&under, LeafScale::DoubleFrom(t));
        assert_eq!(
            partition,
            single,
            "{} leaves keep the single partition",
            t - 1
        );
        assert_eq!(
            (bound.single_leaves, bound.heights, bound.doubled),
            (t - 1, P1_LEAF_HEIGHTS, false)
        );

        let at = loads_at(t);
        let single = leaf_partition_rows(&at, FRONT, P1_LEAF_HEIGHTS).expect("fits");
        assert_eq!(single.num_leaves(), t);
        let (partition, bound) = scaled(&at, LeafScale::DoubleFrom(t));
        assert_eq!(
            partition,
            leaf_partition_rows(&at, FRONT, P1_LEAF_HEIGHTS_2X).expect("fits doubled"),
            "{t} leaves partition again under the doubled heights"
        );
        assert_eq!(
            (bound.single_leaves, bound.heights, bound.doubled),
            (t, P1_LEAF_HEIGHTS_2X, true)
        );
        assert!(
            partition.num_leaves() <= t.div_ceil(2) + 1,
            "{t} single leaves double to {}",
            partition.num_leaves()
        );
        assert_eq!(scaled(&at, LeafScale::Fixed).0, single, "fixed at {t}");
        assert_eq!(
            scaled(&at, LeafScale::DoubleFrom(t + 1)).0,
            single,
            "a threshold of {} at {t} leaves",
            t + 1
        );
    }
}

/// ★ Every doubled leaf stays under every doubled height, whichever chip
/// binds, and some are past a single height (the doubling is real). Groups a
/// single leaf holds are refused under either scale when one is past a single
/// height, even if a doubled leaf would hold it; and doubled heights below
/// the single ones are refused.
#[test]
fn every_doubled_leaf_stays_under_the_doubled_heights() {
    let doubled = |loads: &[ChipRows]| {
        let (partition, bound) = scaled_leaf_partition(
            loads,
            FRONT,
            LeafScale::DoubleFrom(1),
            P1_LEAF_HEIGHTS,
            P1_LEAF_HEIGHTS_2X,
        )
        .expect("partitions");
        assert!(bound.doubled);
        partition
    };
    for loads in [
        loads_at(12),
        loads_at(18),
        [vec![PREPARED; 2], vec![HEAVY; 8], vec![FULL; 68]].concat(),
    ] {
        let partition = doubled(&loads);
        for leaf in partition.leaves() {
            assert!(
                sums(&loads, leaf, FRONT).under(P1_LEAF_HEIGHTS_2X),
                "leaf {leaf:?} past a doubled height"
            );
        }
        assert!(
            partition
                .leaves()
                .iter()
                .any(|leaf| !sums(&loads, leaf, FRONT).under(P1_LEAF_HEIGHTS)),
            "some doubled leaf is past a single height"
        );
        let hashes: usize = loads.iter().map(|l| l.hash).sum();
        assert!(partition.num_leaves() >= hashes.div_ceil(P1_LEAF_HEIGHTS_2X.hash - FRONT.hash));
    }
    // Each chip binds a doubled leaf: four groups that fit one doubled leaf
    // in every other chip are split by the one each is heavy in.
    let light = ChipRows {
        xalu: 50_000,
        lanes: 50_000,
        bitdec: 1_000,
        consts: 100,
        ..rows(50_000, 50_000, 50_000, 50_000)
    };
    for heavy in [
        ChipRows {
            hash: 200_000,
            ..light
        },
        ChipRows {
            select: 900_000,
            ..light
        },
        ChipRows {
            balu: 900_000,
            ..light
        },
        ChipRows {
            xalu: 1_900_000,
            ..light
        },
        ChipRows {
            lanes: 900_000,
            ..light
        },
        ChipRows {
            hint: 900_000,
            ..light
        },
        ChipRows {
            bitdec: 30_000,
            ..light
        },
        ChipRows {
            consts: 7_000,
            ..light
        },
    ] {
        let set = [heavy; 4];
        let partition = doubled(&set);
        assert_eq!(partition.num_leaves(), 2, "{heavy:?} four times");
        for leaf in partition.leaves() {
            assert!(
                sums(&set, leaf, FRONT).under(P1_LEAF_HEIGHTS_2X),
                "{heavy:?}"
            );
        }
    }
    // Refusals: a group past a single height, under either scale; doubled
    // heights below the single ones.
    let past = rows(1_000, 1_200_000, 0, 0);
    assert!(past.plus(FRONT).under(P1_LEAF_HEIGHTS_2X));
    for scale in [LeafScale::Fixed, LeafScale::DoubleFrom(1)] {
        assert!(
            scaled_leaf_partition(
                &[FULL, past],
                FRONT,
                scale,
                P1_LEAF_HEIGHTS,
                P1_LEAF_HEIGHTS_2X
            )
            .is_err(),
            "{scale}"
        );
    }
    let lower = ChipRows {
        xalu: P1_LEAF_HEIGHTS.xalu - 1,
        ..P1_LEAF_HEIGHTS_2X
    };
    assert!(
        scaled_leaf_partition(
            &[FULL],
            FRONT,
            LeafScale::DoubleFrom(1),
            P1_LEAF_HEIGHTS,
            lower
        )
        .is_err()
    );
}

/// ★ The plan doubles the median mix's leaves from its threshold and not
/// below it, through [`WhirBlockPlan::derive`]: at [`LeafScale::Fixed`] the
/// single heights take `n` leaves; at `DoubleFrom(n + 1)` the partition is the
/// same one, so every leaf program, every node and the top are too (a leaf's
/// program is a function of the plan's other fields, which the scale does not
/// move, and its groups); at `DoubleFrom(n)` fewer leaves, each under the
/// doubled heights by its planned rows, so another tree — the one a prover
/// cannot make the verifier derive below the threshold.
#[test]
fn the_plan_doubles_the_median_mix_only_from_its_threshold() {
    let elf_bytes = crate::test_utils::asm_elf_bytes("poc_rodata_commit");
    let opts = super::proof::block_base_options();
    let at = |leaf_scale: LeafScale| BlockFormat {
        leaf_scale,
        ..p1_format()
    };
    let owned = median_statement(&elf_bytes, &opts, &at(LeafScale::Fixed));
    let plan = |scale: LeafScale| {
        WhirBlockPlan::derive(&elf_bytes, &opts, &at(scale), owned.view(), None)
            .expect("the plan derives")
    };
    let single = plan(LeafScale::Fixed);
    let n = single.partition().num_leaves();
    assert!(n >= 2, "the median mix takes {n} leaves");
    let bound = single.leaf_bound().expect("the rule's partition");
    assert_eq!(
        (bound.single_leaves, bound.heights, bound.doubled),
        (n, P1_LEAF_HEIGHTS, false)
    );

    let below = plan(LeafScale::DoubleFrom(n + 1));
    assert_eq!(below.partition(), single.partition());
    assert_eq!(below.chip_loads(), single.chip_loads());
    assert_eq!(below.costs(), single.costs());
    assert_eq!(below.id(), single.id());
    assert!(!below.leaf_bound().expect("bounded").doubled);

    let doubled = plan(LeafScale::DoubleFrom(n));
    let bound = doubled.leaf_bound().expect("the rule's partition");
    assert_eq!(
        (bound.single_leaves, bound.heights, bound.doubled),
        (n, P1_LEAF_HEIGHTS_2X, true)
    );
    let m = doubled.partition().num_leaves();
    assert!(m < n, "{n} single leaves double to {m}");
    let (loads, front) = doubled.chip_loads();
    for leaf in doubled.partition().leaves() {
        assert!(
            sums(loads, leaf, front).under(P1_LEAF_HEIGHTS_2X),
            "leaf {leaf:?}"
        );
    }
    assert_ne!(doubled.levels(), single.levels());
    println!(
        "LEAF SCALE MEDIAN MIX: {} groups · {n} single leaves · {m} doubled · node levels {} → {}",
        single.num_groups(),
        single.levels().len(),
        doubled.levels().len()
    );
}

/// ★ Each query check's leaf programs on the median mix at blowup 2 (the
/// production rate), pinned: the leaf count (the leaf scale's own), and the
/// digest of the first and the last leaf (every instruction and the arena schema, as `Debug` prints
/// them) under [`LeafQuery::V1`] and [`LeafQuery::Lean`], each named, at the
/// production GKR packing and at `Off` (one tree a table: the programs before
/// the packing became production's, unchanged); the default's first leaf is
/// the lean one at the production packing. A change of which check is the
/// default moves no pin.
///
/// Every leaf absorbs the ELF (its digest and its pages), and the built
/// `poc_rodata_commit.elf` differs by the assembler that made it, so the
/// pins are taken over a checked-in copy of it: the same bytes on every
/// machine.
///
/// The pins move with any AIR whose constraint leg a leaf emits, with the
/// block's format, with the block statement (every leaf absorbs it) and with
/// the mix: last moved by the statement's tag to V3 and, under the word
/// memory format, its call-table list after the word counts (every leaf and
/// every form below; no AIR moved); before that by ECDAS's relations at 16-bit
/// limb positions as the default (515 columns, 101 constraints, 242
/// interactions; the mix's ECDAS groups now over leaves 0 and 2 of the lean
/// check's 3; the byte form, `BLOCK_WHIR_ECDAS=bytes`, emits the leaves pinned
/// before it, pinned below); before that by the registers checked in the
/// CPU row as the default (the CPU's 42 columns and REG tokens, MEMW_R's slot
/// one residual register table on the mix, REGISTER a register a row: one leaf
/// fewer under either check; the format before it,
/// `BLOCK_WHIR_REGISTERS=tokens32`, emits the leaves pinned before it, pinned
/// below); before that by the mix's LT row, LT's
/// tables as the median block makes them with MEMW_A's limbs (38, from 98);
/// before that by MEMW_A's timestamp order by the step's limbs as the default
/// (21 interactions, no LT lookup; on the mix of then, the form before it,
/// `BLOCK_WHIR_MEMW_A=lt`, emitted the leaves pinned before it digest for
/// digest; that form is pinned below on this mix), after one round-0 tree a
/// group's run as the default (a joint leaf and one path a query; the lean
/// check's median mix one leaf fewer), the block presets' lean KECCAK_RND form
/// (1,011 interactions), the ECREC table and the 23-count statement.
#[cfg(not(feature = "test-security"))]
#[test]
fn the_median_mix_leaves_are_pinned_under_each_query_check() {
    use super::whir_chain::LeafQuery;
    use super::whir_chain_tests::program_digest;
    use multilinear::whir_chain::GkrPack;
    const PINS: [(LeafQuery, GkrPack, usize, &str, &str); 4] = [
        (
            LeafQuery::V1,
            GkrPack::PRODUCTION,
            4,
            "c7b61fdbfa5d74043dd11296fce1e8dacbd9c609e4b6268e08847f2db315ccb8",
            "11f5b4e857f8c82ce8d8cca93a0651cc6809bf65b484a3b605878d4b135ccf61",
        ),
        (
            LeafQuery::Lean,
            GkrPack::PRODUCTION,
            3,
            "4d7d06a4284f58943f31d1447d8b36ed9eaf9a4c082da9851d1601dda2b67d28",
            "d106a56ac9dc61f77ada33467094c3eabf478d069b0328eaf690651f412fbd19",
        ),
        (
            LeafQuery::V1,
            GkrPack::Off,
            4,
            "e9f0cd2ee854795572fdd6e0206c7ee14f5cda6aa0183fa5331749b868f913dc",
            "079697cd80647119e07de011d8d2d7a125f053d53c1bcd3787f1cb37a41862f8",
        ),
        (
            LeafQuery::Lean,
            GkrPack::Off,
            3,
            "31c722df31821e66695c5985e010d284eeadc9ea23181fbdc830b6377f0372db",
            "86143a72282e19affd12640b8737b076da3aec6a4abe7abf33dee5389e00f0f6",
        ),
    ];
    let elf_bytes: &[u8] = include_bytes!("testdata/poc_rodata_commit.elf");
    let opts = super::proof::block_base_options();
    let at = |leaf_query: LeafQuery, pack: GkrPack| {
        let mut format = p1_format();
        format.zf.whir_blowup = 2;
        BlockFormat {
            leaf_query,
            ..format
        }
        .with_pack(pack)
    };
    let owned = median_statement(elf_bytes, &opts, &at(LeafQuery::V1, GkrPack::PRODUCTION));
    // Every value measured and printed before any is compared, so one run shows
    // all of them when the leaves move.
    let measured: Vec<(usize, String, String)> = PINS
        .iter()
        .map(|&(query, pack, ..)| {
            let plan =
                WhirBlockPlan::derive(elf_bytes, &opts, &at(query, pack), owned.view(), None)
                    .expect("the plan derives");
            let n = plan.partition().num_leaves();
            let digest = |k: usize| program_digest(&plan.leaf_program(k).expect("the leaf emits"));
            let (d_first, d_last) = (digest(0), digest(n - 1));
            println!("LEAF PINS {query:?} {pack:?}: {n} leaves · first {d_first} · last {d_last}");
            (n, d_first, d_last)
        })
        .collect();
    for ((query, pack, leaves, first, last), (n, d_first, d_last)) in PINS.iter().zip(&measured) {
        assert_eq!(n, leaves, "{query:?} {pack:?}: leaves");
        assert_eq!(
            d_first, first,
            "{query:?} {pack:?}: the first leaf's program"
        );
        assert_eq!(d_last, last, "{query:?} {pack:?}: the last leaf's program");
    }
    let default = WhirBlockPlan::derive(
        elf_bytes,
        &opts,
        &p1_format_at_blowup_2(),
        owned.view(),
        None,
    )
    .expect("the plan derives");
    assert_eq!(
        program_digest(&default.leaf_program(0).expect("the leaf emits")),
        PINS[1].3,
        "the default's first leaf is the lean check's at the production packing"
    );
    // ECDAS's byte form, the form before the limbs (`BLOCK_WHIR_ECDAS=bytes`),
    // pinned too: over its own statement of the mix, it emitted the leaves the
    // lean check pinned before the flip, until the statement's tag moved (V3).
    let bytes = |format: BlockFormat| format.with_ecdas(crate::tables::ecdas::EcdasForm::Bytes);
    let owned_bytes = median_statement(
        elf_bytes,
        &opts,
        &bytes(at(LeafQuery::V1, GkrPack::PRODUCTION)),
    );
    let before = WhirBlockPlan::derive(
        elf_bytes,
        &opts,
        &bytes(at(LeafQuery::Lean, GkrPack::PRODUCTION)),
        owned_bytes.view(),
        None,
    )
    .expect("the plan derives");
    let n = before.partition().num_leaves();
    let digest = |k: usize| program_digest(&before.leaf_program(k).expect("the leaf emits"));
    let ecdas_bytes = (n, digest(0), digest(n - 1));
    println!("LEAF PINS ECDAS bytes: {ecdas_bytes:?}");
    // The register format before the in-row one (`BLOCK_WHIR_REGISTERS=tokens32`),
    // pinned too: over its own statement of the mix (MEMW_R's tables), it
    // emitted the leaves the lean check pinned before the flip (and ECDAS's
    // byte form, the form of then), until the statement's tag moved (V3).
    let tokens32 = |format: BlockFormat| BlockFormat {
        registers: crate::tables::register::RegisterFormat::Tokens32,
        memory: crate::tables::fused_memory::MemoryFormat::Split,
        ecdas: crate::tables::ecdas::EcdasForm::Bytes,
        ..format
    };
    let owned_tokens32 = median_statement(
        elf_bytes,
        &opts,
        &tokens32(at(LeafQuery::V1, GkrPack::PRODUCTION)),
    );
    let before = WhirBlockPlan::derive(
        elf_bytes,
        &opts,
        &tokens32(at(LeafQuery::Lean, GkrPack::PRODUCTION)),
        owned_tokens32.view(),
        None,
    )
    .expect("the plan derives");
    let n = before.partition().num_leaves();
    let digest = |k: usize| program_digest(&before.leaf_program(k).expect("the leaf emits"));
    let registers_tokens32 = (n, digest(0), digest(n - 1));
    println!("LEAF PINS tokens32: {registers_tokens32:?}");
    // MEMW_A's form before the limbs (`BLOCK_WHIR_MEMW_A=lt`), pinned too, at
    // the register format of then: its leaves are other programs than the
    // limbs'.
    let lt = WhirBlockPlan::derive(
        elf_bytes,
        &opts,
        &tokens32(p1_format_at_blowup_2())
            .with_memw_aligned(crate::tables::memw_aligned::MemwAlignedOrder::Lt),
        owned_tokens32.view(),
        None,
    )
    .expect("the plan derives");
    let n = lt.partition().num_leaves();
    let digest = |k: usize| program_digest(&lt.leaf_program(k).expect("the leaf emits"));
    let memw_a_lt = (n, digest(0), digest(n - 1));
    println!("LEAF PINS MEMW_A lt: {memw_a_lt:?}");
    let pinned = |n: usize, first: &str, last: &str| (n, first.to_string(), last.to_string());
    assert_eq!(
        ecdas_bytes,
        pinned(
            3,
            "6cf65afcadf980ffea56b9900e477abe528821c7316644ef5ae3d8c137ccfda7",
            "38b3de38a156bb706178ee09f8079fd493b9dbf0493a64fb3a861e66a54cb0db"
        ),
        "ECDAS's byte form"
    );
    assert_eq!(
        registers_tokens32,
        pinned(
            4,
            "91e7986a702de2bef9929739a57ed36a4edc9087951e1c6b29be83ab100d206d",
            "f167f31dc8b010085d51dcee35f2d6a5dba1437162218efc0b533a2818b920b5"
        ),
        "the register format before the in-row one"
    );
    assert_eq!(
        memw_a_lt,
        pinned(
            4,
            "5aeb897e8116c4ac2daec96a73e3ed5b29264703b43f87f6cd185fc8a142da18",
            "a690cef194f2afaf72fb78737efe620af99d74ed5eca253f0f19f2e5de27c9ab"
        ),
        "MEMW_A's LT form"
    );
}

/// ★ The leaves that check the median mix's four ECDAS tables emit under
/// each ECDAS form, from each form's own statement, and the two forms' leaves
/// are other programs: a leaf evaluates ECDAS's constraint program and
/// interactions as its verifier's format builds them. The leaf counts are the
/// same. Prints `ECDAS LEAF` lines (the leaves' digests, re-taken when a form's
/// program moves).
#[test]
fn the_ecdas_leaves_emit_under_each_form() {
    use super::whir_chain_tests::program_digest;
    use crate::tables::ecdas::EcdasForm;
    let elf_bytes: &[u8] = include_bytes!("testdata/poc_rodata_commit.elf");
    let opts = super::proof::block_base_options();
    let mut seen = Vec::new();
    for form in [EcdasForm::Bytes, EcdasForm::Halves] {
        let format = p1_format_at_blowup_2().with_ecdas(form);
        let owned = median_statement(elf_bytes, &opts, &format);
        let plan = WhirBlockPlan::derive(elf_bytes, &opts, &format, owned.view(), None)
            .expect("the plan derives");
        let (_, ecdas, _) = crate::block_whir::chunked_table_ranges(&owned.table_counts)
            .into_iter()
            .find(|(name, ..)| *name == "ECDAS")
            .expect("the ECDAS range");
        assert_eq!(ecdas.len(), 4, "the mix's four ECDAS tables");
        let groups: Vec<usize> = owned
            .groups
            .iter()
            .enumerate()
            .filter(|(_, g)| g.iter().any(|&t| ecdas.contains(&(t as usize))))
            .map(|(i, _)| i)
            .collect();
        let partition = plan.partition();
        let leaves: Vec<usize> = (0..partition.num_leaves())
            .filter(|&k| partition.leaf(k).iter().any(|u| groups.contains(u)))
            .collect();
        assert!(!leaves.is_empty(), "{form:?}: a leaf checks ECDAS");
        let digests: Vec<String> = leaves
            .iter()
            .map(|&k| program_digest(&plan.leaf_program(k).expect("the leaf emits")))
            .collect();
        println!(
            "ECDAS LEAF {form:?}: {} leaves, ECDAS in groups {groups:?}, leaves {leaves:?}: {digests:?}",
            partition.num_leaves()
        );
        seen.push((partition.num_leaves(), digests));
    }
    assert_eq!(seen[0].0, seen[1].0, "the same leaf count");
    for d in &seen[1].1 {
        assert!(
            !seen[0].1.contains(d),
            "a limb-form leaf is another program"
        );
    }
}

/// ★ The lean leaf's census on the median mix at blowup 2 (the production
/// rate): each group's emitted chip rows under [`LeafQuery::Lean`] against
/// `V1`, the same statement and partition rule. The tail rounds cut every
/// group's socket, hint and select rows, round 0's packed words its hint rows
/// again, and the leaf's front stays as it is. Prints `LEAN CENSUS` lines: the
/// per-group deltas by chip (min, median, max) — the measured deltas the
/// packing replay takes — and the tail rounds of the production chain at each
/// stack height.
#[test]
fn the_lean_leaf_cuts_every_groups_rows_on_the_median_mix() {
    use super::whir_chain::LeafQuery;
    let elf_bytes = crate::test_utils::asm_elf_bytes("poc_rodata_commit");
    let opts = super::proof::block_base_options();
    let at = |leaf_query: LeafQuery| {
        let mut format = p1_format();
        format.zf.whir_blowup = 2;
        BlockFormat {
            leaf_query,
            ..format
        }
    };
    let owned = median_statement(&elf_bytes, &opts, &at(LeafQuery::V1));
    let plan = |query: LeafQuery| {
        WhirBlockPlan::derive(&elf_bytes, &opts, &at(query), owned.view(), None)
            .expect("the plan derives")
    };
    let (v1, lean) = (plan(LeafQuery::V1), plan(LeafQuery::Lean));
    let ((v1_loads, v1_front), (lean_loads, lean_front)) = (v1.chip_loads(), lean.chip_loads());
    assert_eq!(v1_front, lean_front, "the leaf's front is the same");
    assert_eq!(v1_loads.len(), lean_loads.len());
    let deltas: Vec<[i64; 10]> = v1_loads
        .iter()
        .zip(lean_loads)
        .map(|(a, b)| {
            let (a, b) = (a.to_array(), b.to_array());
            core::array::from_fn(|c| b[c] as i64 - a[c] as i64)
        })
        .collect();
    for (g, d) in deltas.iter().enumerate() {
        assert!(
            d[0] < 0 && d[1] < 0 && d[5] < 0,
            "group {g}: socket {} select {} hint {} — the tail rounds cut all three",
            d[0],
            d[1],
            d[5]
        );
    }
    for (c, name) in ChipRows::NAMES.iter().enumerate() {
        let mut col: Vec<i64> = deltas.iter().map(|d| d[c]).collect();
        col.sort_unstable();
        let v1_median = {
            let mut v: Vec<usize> = v1_loads.iter().map(|l| l.to_array()[c]).collect();
            v.sort_unstable();
            v[v.len() / 2]
        };
        println!(
            "LEAN CENSUS {name}: per group min {} median {} max {} (V1 median {v1_median})",
            col[0],
            col[col.len() / 2],
            col[col.len() - 1]
        );
    }
    println!(
        "LEAN CENSUS LEAVES: V1 {} · lean {} ({} groups)",
        v1.partition().num_leaves(),
        lean.partition().num_leaves(),
        v1.num_groups()
    );
    for n_stack in 16..=24 {
        let shape = lean.chain_shape(n_stack);
        let tails: Vec<(usize, usize)> = (0..shape.rounds())
            .filter(|&r| shape.tail_round(r))
            .map(|r| (r, shape.current_leaves(r)))
            .collect();
        println!(
            "LEAN CENSUS TAILS n_stack {n_stack}: {} queries, (round, leaves) {tails:?}",
            shape.num_queries
        );
    }
}

/// ★ The heights hold on the median mix, as emitted: the plan's rows are the
/// emitted ones ([`assert_planned`]: groups 0 (prepared, the carrier) and 1
/// (heavy) alone, and a leaf of the heavy groups from 2 on, as many as take its
/// planned rows past a height — a leaf the partition never builds, its rows
/// still the sum), and every leaf the plan builds stays under every chip's
/// height. One chain a polynomial reaches a height at seven heavy groups; one
/// chain a run (the production opening) verifies fewer chains a group and
/// takes more. At the single heights ([`LeafScale::Fixed`]): at the default
/// blowup 2 the median mix takes enough leaves that the production scale
/// doubles them, and the doubled partition is the next test's.
#[cfg(not(feature = "test-security"))]
#[test]
fn the_p1_leaves_stay_under_their_heights_on_the_median_mix() {
    let elf_bytes = crate::test_utils::asm_elf_bytes("poc_rodata_commit");
    let opts = super::proof::block_base_options();
    let format = BlockFormat {
        leaf_scale: LeafScale::Fixed,
        ..p1_format()
    };
    let owned = median_statement(&elf_bytes, &opts, &format);
    let plan = WhirBlockPlan::derive_with(
        &elf_bytes,
        &opts,
        &format,
        owned.view(),
        None,
        super::whir_block::BLOCK_FAN_IN,
        None,
    )
    .expect("the plan derives");
    let (loads, front) = plan.chip_loads();
    let (loads, n) = (loads.to_vec(), plan.num_groups());
    assert_eq!(loads.len(), n);
    // Every leaf the plan built, by its rows.
    for leaf in plan.partition().leaves() {
        assert!(
            sums(&loads, leaf, front).under(P1_LEAF_HEIGHTS),
            "leaf {leaf:?}"
        );
    }
    // The rows are the emitted ones. The third leaf: the heavy groups from 2
    // on, up to the first whose planned rows pass a height.
    let past = (3..n)
        .find(|&end| !sums(&loads, &(2..end).collect::<Vec<_>>(), front).under(P1_LEAF_HEIGHTS))
        .expect("the heavy groups from 2 on pass a height before the last group");
    let lists = [
        vec![0usize],
        vec![1],
        (2..past).collect(),
        (past..n).collect(),
    ];
    let probe = plan.with_partition(BlockPartition::new(lists.to_vec(), n).expect("covers once"));
    let mut target = None;
    for (k, list) in lists.iter().enumerate().take(3) {
        let emitted = ChipRows::of(&probe.leaf_program(k).expect("the leaf emits"));
        assert_planned(
            &format!("groups {list:?}"),
            k == CARRIER,
            emitted,
            sums(&loads, list, front),
            &mut target,
        );
        if k == 2 {
            println!(
                "P1 HEAVY GROUPS PAST A HEIGHT: {} groups {emitted:?} against {P1_LEAF_HEIGHTS:?}",
                list.len()
            );
            assert!(
                !emitted.under(P1_LEAF_HEIGHTS),
                "{} heavy groups: {emitted:?}",
                list.len()
            );
        }
    }
}

/// The LFM chip a [`ChipRows`] field counts, by [`ChipRows::NAMES`] order.
const CHIP_NAMES: [&str; 10] = [
    "LFM_HASH",
    "LFM_SELECT",
    "LFM_BALU",
    "LFM_XALU",
    "LFM_LANES",
    "LFM_HINT",
    "LFM_BITDEC",
    "LFM_CONST",
    "LFM_PUBLIC",
    "",
];

/// RYZEN 062's card model of a leaf (I-WHIR-P1 §S6.4): ≈ 0.28 s plus
/// ≈ 0.0122 s a million padded cells outside the socket.
fn card_seconds(non_hash_cells: u64) -> f64 {
    0.28 + 0.0122 * non_hash_cells as f64 / 1e6
}

/// ★ The S6b census (instrument, `--exact`; `CENSUS_ELF` for a real guest):
/// the median mix's leaves under RPX's partition, S6's (178 k socket rows, four
/// groups a leaf) and S6b's (every chip bounded) — every leaf emitted: its
/// padded chip heights, its cells (all, and outside the socket), the tree above
/// it, and 062's card model summed over the leaves (L0 is card-serial). Then
/// the 1× block's shape, nine groups (seven full, both prepared) of the same
/// mix, under S6 and S6b, by the plan's rows and the chips' widths. Prints
/// `S6b …` lines; asserts S6b's leaves under every height.
#[test]
#[ignore = "instrument: run alone with --exact (CENSUS_ELF for a real guest)"]
fn whir_s6b_census() {
    let elf_bytes = match std::env::var("CENSUS_ELF") {
        Ok(path) => std::fs::read(path).expect("read CENSUS_ELF"),
        Err(_) => crate::test_utils::asm_elf_bytes("poc_rodata_commit"),
    };
    let opts = super::proof::block_base_options();
    let production = BlockFormat::production();
    let arms: [(&str, BaseFormat, Option<usize>); 2] = [
        ("P1-S6 (178 k)", BaseFormat::P1_WHIR, Some(178_000)),
        ("P1-S6b", BaseFormat::P1_WHIR, None),
    ];
    // Each chip's columns a row (main + aux), from the leaves' census.
    let mut widths: BTreeMap<&'static str, u64> = BTreeMap::new();
    let mut s6b: Option<(Vec<ChipRows>, ChipRows, Vec<usize>)> = None;
    for (name, base, cap) in arms {
        // The tree's default memory format, the pinned split one.
        let format = BlockFormat {
            zf: production.zf.with_base(base),
            memory: crate::tables::fused_memory::MemoryFormat::Split,
            ..production
        };
        let owned = median_statement(&elf_bytes, &opts, &format);
        let started = std::time::Instant::now();
        let plan = WhirBlockPlan::derive_capped(
            &elf_bytes,
            &opts,
            &format,
            owned.view(),
            None,
            super::whir_block::BLOCK_FAN_IN,
            None,
            cap.unwrap_or(super::whir_block::LEAF_P1_CAP),
        )
        .expect("the plan derives");
        let derived = started.elapsed().as_secs_f64();
        let levels = plan.levels();
        let nodes: usize = levels.iter().map(|l| l.arities.len()).sum();
        let mut max: BTreeMap<&'static str, u64> = BTreeMap::new();
        let (mut cells_sum, mut non_hash_sum, mut card) = (0u64, 0u64, 0f64);
        let mut groups_max = 0usize;
        let started = std::time::Instant::now();
        for k in 0..plan.partition().num_leaves() {
            let program = plan.leaf_program(k).expect("the leaf emits");
            let chips = super::airs::lfm_chip_census_with_hasher(
                &program,
                program.hasher(crate::hash_pin::BLOCK_HASHER),
            );
            let cells: u64 = chips.iter().map(|c| c.main_cells() + c.aux_cells()).sum();
            let hash: u64 = chips
                .iter()
                .filter(|c| c.name == "LFM_HASH")
                .map(|c| c.main_cells() + c.aux_cells())
                .sum();
            for c in &chips {
                let e = max.entry(c.name).or_default();
                *e = (*e).max(c.rows);
                if c.rows > 0 {
                    widths.insert(c.name, (c.main_cols + c.aux_cols) as u64);
                }
            }
            if base == BaseFormat::P1_WHIR && cap.is_none() {
                // The partition's own heights: doubled when the production leaf
                // scale doubles the median's leaves (at blowup 2).
                let heights = plan.leaf_bound().expect("the rule's partition").heights;
                let rows = ChipRows::of(&program);
                assert!(
                    rows.under(heights),
                    "S6b leaf {k} past a bounded height: {rows:?}"
                );
            }
            cells_sum += cells;
            non_hash_sum += cells - hash;
            card += card_seconds(cells - hash);
            groups_max = groups_max.max(plan.partition().leaf(k).len());
        }
        println!(
            "S6b {name}: {} groups · {} leaves (≤ {groups_max} groups) · {nodes} nodes over {} node levels · leaf cells Σ {:.1} M, outside the socket Σ {:.1} M · card model Σ {card:.2} s · plan derived {derived:.2} s, leaves emitted {:.2} s · padded max {}",
            plan.num_groups(),
            plan.partition().num_leaves(),
            levels.len(),
            cells_sum as f64 / 1e6,
            non_hash_sum as f64 / 1e6,
            started.elapsed().as_secs_f64(),
            max.iter()
                .map(|(n, r)| format!("{n}={r}"))
                .collect::<Vec<_>>()
                .join(" ")
        );
        if base == BaseFormat::P1_WHIR && cap.is_none() {
            let (loads, front) = plan.chip_loads();
            let prepared = plan.prepared().iter().map(|p| p.group).collect();
            s6b = Some((loads.to_vec(), front, prepared));
        }
    }
    println!("S6b CHIP WIDTHS: {widths:?}");

    // The 1× shape: nine groups of the mix — both prepared and seven full —
    // under S6's heights and S6b's, by the plan's rows.
    let (loads, front, prepared) = s6b.expect("the S6b arm ran");
    let full: Vec<usize> = (0..loads.len())
        .filter(|g| !prepared.contains(g))
        .take(7)
        .collect();
    let nine: Vec<ChipRows> = prepared.iter().chain(&full).map(|&g| loads[g]).collect();
    let leaf_cells = |r: ChipRows| -> u64 {
        r.to_array()
            .iter()
            .zip(CHIP_NAMES)
            .filter(|&(&rows, name)| rows > 0 && !name.is_empty() && name != "LFM_HASH")
            .map(|(&rows, name)| {
                rows.next_power_of_two() as u64 * widths.get(name).copied().unwrap_or(0)
            })
            .sum::<u64>()
            + 65_536 * widths.get("LFM_RANGE").copied().unwrap_or(0)
    };
    for (name, hash) in [("P1-S6 (178 k)", 178_000), ("P1-S6b", P1_LEAF_HEIGHTS.hash)] {
        let heights = ChipRows {
            hash,
            ..P1_LEAF_HEIGHTS
        };
        let p = leaf_partition_rows(&nine, front, heights).expect("the nine partition");
        let leaves: Vec<ChipRows> = p.leaves().iter().map(|l| sums(&nine, l, front)).collect();
        let card: f64 = leaves.iter().map(|&r| card_seconds(leaf_cells(r))).sum();
        println!(
            "S6b X1-SHAPE {name}: {} leaves {:?} · outside the socket {:?} M · card model Σ {card:.2} s",
            p.num_leaves(),
            p.leaves(),
            leaves
                .iter()
                .map(|&r| format!("{:.1}", leaf_cells(r) as f64 / 1e6))
                .collect::<Vec<_>>(),
        );
    }
}

/// ★ Every leaf's emitted rows are checked against the heights its partition
/// holds it under ([`WhirBlockPlan::leaf_program`]): the median mix's leaves
/// emit under them, and with the bound's `Select` height one below leaf 0's
/// emitted `Select` rows, that leaf is refused by name rather than emitted.
#[test]
fn every_emitted_leaf_is_held_under_its_partitions_heights() {
    let elf_bytes: &[u8] = include_bytes!("testdata/poc_rodata_commit.elf");
    let opts = super::proof::block_base_options();
    let format = p1_format();
    let owned = median_statement(elf_bytes, &opts, &format);
    let plan = WhirBlockPlan::derive(elf_bytes, &opts, &format, owned.view(), None)
        .expect("the plan derives");
    let bound = plan
        .leaf_bound()
        .expect("a derived partition bounds its leaves");
    for k in 0..plan.partition().num_leaves() {
        let rows = ChipRows::of(&plan.leaf_program(k).expect("the leaf emits"));
        assert!(rows.under(bound.heights), "leaf {k}: {rows:?}");
    }
    let rows = ChipRows::of(&plan.leaf_program(0).expect("the leaf emits"));
    let tight = ChipRows {
        select: rows.select - 1,
        ..bound.heights
    };
    let refused = plan
        .with_leaf_heights(tight)
        .leaf_program(0)
        .expect_err("a leaf past its heights is refused");
    assert!(refused.starts_with("leaf 0 emits"), "{refused}");
}

/// ★ The one-top scale ([`LeafScale::DoubledOneTop`]): its knob reads
/// `one-top` and is the default; its partition is the doubled one at any leaf
/// count, where the threshold scale keeps the single one below its threshold;
/// and its
/// tree puts at most [`super::whir_block::ONE_TOP_MAX_LEAVES`] leaves under
/// one top, past that the plan's fan-in, where the threshold scale always
/// builds nodes of the fan-in. On the median mix (forced leaf counts, and the rule's
/// own partition, which doubles it to five leaves and so keeps a node level).
#[test]
fn the_one_top_scale_doubles_and_puts_at_most_three_leaves_under_one_top() {
    use super::whir_block::{ONE_TOP_MAX_LEAVES, leaf_scale_setting, scaled_leaf_partition};
    assert_eq!(
        leaf_scale_setting(Some("one-top")),
        Ok(LeafScale::DoubledOneTop)
    );
    assert_eq!(
        LeafScale::DoubledOneTop.to_string(),
        "doubled, one top over at most 3 leaves"
    );
    // One group, one single leaf: the default keeps it, the one-top scale
    // doubles it.
    let loads = [ChipRows {
        hash: 1_000,
        ..ChipRows::default()
    }];
    let front = ChipRows::default();
    let bound = |scale| {
        scaled_leaf_partition(&loads, front, scale, P1_LEAF_HEIGHTS, P1_LEAF_HEIGHTS_2X)
            .expect("a partition")
            .1
    };
    let threshold = LeafScale::DoubleFrom(super::whir_block::LEAF_DOUBLE_FROM_DEFAULT);
    assert_eq!(LeafScale::DEFAULT, LeafScale::DoubledOneTop);
    assert!(!bound(threshold).doubled);
    assert!(bound(LeafScale::DoubledOneTop).doubled);
    assert_eq!(bound(LeafScale::DoubledOneTop).heights, P1_LEAF_HEIGHTS_2X);

    let elf_bytes: &[u8] = include_bytes!("testdata/poc_rodata_commit.elf");
    let opts = super::proof::block_base_options();
    let at = |scale: LeafScale| BlockFormat {
        leaf_scale: scale,
        ..p1_format()
    };
    let owned = median_statement(elf_bytes, &opts, &at(threshold));
    let levels = |scale: LeafScale, leaves: Option<usize>| -> Vec<Vec<usize>> {
        WhirBlockPlan::derive_with(
            elf_bytes,
            &opts,
            &at(scale),
            owned.view(),
            leaves,
            super::whir_block::BLOCK_FAN_IN,
            None,
        )
        .expect("the plan derives")
        .levels()
        .into_iter()
        .map(|level| level.arities)
        .collect()
    };
    for leaves in 1..=ONE_TOP_MAX_LEAVES {
        assert_eq!(
            levels(LeafScale::DoubledOneTop, Some(leaves)),
            vec![vec![leaves]],
            "{leaves} leaves under one top"
        );
    }
    assert_eq!(levels(threshold, Some(4)), vec![vec![3, 1], vec![2]]);
    assert_eq!(
        levels(LeafScale::DoubledOneTop, Some(4)),
        vec![vec![3, 1], vec![2]]
    );
    assert_eq!(
        levels(LeafScale::DoubledOneTop, Some(5)),
        vec![vec![3, 2], vec![2]]
    );
    // One round-0 tree a group's run left the median mix one leaf fewer than
    // one a polynomial did (four), and the registers checked in the CPU row
    // (the default) one fewer again: three, under one top.
    assert_eq!(levels(LeafScale::DoubledOneTop, None), vec![vec![3]]);
}
