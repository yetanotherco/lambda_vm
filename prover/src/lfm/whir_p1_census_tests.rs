//! A representative block statement for the verifier format tests.

use crate::block_whir::{BlockFormat, OwnedBlockStatement};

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
