//! The block leaf under the word memory format: the
//! one table family it checks differently, PAGE_W, and the checks every route
//! is held to.
//!
//! - The page leg over PAGE_W's columns computes what the host's rebuild of
//!   the table's own preprocessed columns computes, on the three page kinds
//!   (an ELF page with data, a zero page, a private-input page), and refuses
//!   each preprocessed column's value changed.
//! - The page route is PAGE_W's, refused for a table of another family's
//!   name.
//! - Every route checks exactly the columns its table declares, a page
//!   route's at the table's height: each mutant (a private page on an ELF
//!   page's route and the reverse, a prepared opening settling one column fewer) is refused, and with the check taken
//!   out the leg admits a value nobody checks.
//! - A word-format plan derives from a hand-built statement and every leaf
//!   emits; under each route mutant the leaves are refused by the named check.
//!
//! The leaves over real word-format base proofs (forgeries included) are the
//! box tier's (`#[ignore]`): they prove blocks.

use multilinear::mle::Mle;
use stark::proof::options::ProofOptions;

use crate::block_whir::{BlockFormat, OwnedBlockStatement};
use crate::tables::page::PageConfig;
use crate::tables::types::{FE, FEE, GoldilocksExtension};

use super::super::builder::LfmBuilder;
use super::super::compiler::{LfmProgram, compile};
use super::super::executor::execute;
use super::super::validator::validate;
use super::super::whir_epoch::{emit_preprocessed_leg, preprocessed_targets};
use super::super::whir_table::TableVerdictWires;
use super::super::word::ext_word;
use super::route_faults::{self, Fault};
use super::{DECODE_NAME, DynAir, KECCAK_RC_NAME, REGISTER_NAME, Route, Shapes, WhirBlockPlan};
use super::{check_route_columns, page_columns, preprocessed_plan};

/// A fixed-seed xorshift, so a failure names one reproducible value.
fn pseudo(seed: u64, count: usize) -> Vec<FEE> {
    let mut state = seed | 1;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        FE::from(state >> 2)
    };
    (0..count)
        .map(|_| crate::tables::types::fee3([next(), next(), next()]))
        .collect()
}

const BASE: u64 = 0x2000_0000;

/// The three page kinds: an ELF page with data (zeros among it, words with
/// only some halves set), a zero page, a private-input page.
fn page_kinds() -> Vec<(&'static str, PageConfig)> {
    let data: Vec<u8> = (0..5_000u32)
        .map(|i| {
            if i % 7 == 3 || i % 11 == 0 {
                0
            } else {
                (i.wrapping_mul(37) + 11) as u8
            }
        })
        .collect();
    let private: Vec<u8> = (0..700u32).map(|i| (i * 13 + 5) as u8).collect();
    let size = crate::tables::page::DEFAULT_PAGE_SIZE as u64;
    vec![
        ("elf", PageConfig::with_data(BASE, data)),
        ("zero", PageConfig::zero_init(BASE + size)),
        (
            "private",
            PageConfig::with_private_input(BASE + 2 * size, private),
        ),
    ]
}

fn opts() -> ProofOptions {
    ProofOptions::default_test_options()
}

/// The PAGE_W table of `config`, the verifier's own (`VmAirs::with_word_memory`).
fn page_w_air(config: &PageConfig) -> crate::VmAir {
    crate::test_utils::create_page_w_air(&opts(), config).expect("a page-aligned page")
}

/// The leg alone over `air` at `num_vars` under `route`: the point and every
/// committed column's reduced value hinted (the point first), the leg
/// emitted as the leaf emits it ([`preprocessed_plan`]); where each of the
/// table's `declared` preprocessed columns' values sits among the column
/// values; and the number of column values.
fn leg_program(
    air: &DynAir<'_>,
    route: &Route,
    num_vars: usize,
    declared: usize,
) -> (LfmProgram, Vec<usize>, usize) {
    let width = air.trace_layout().0;
    let refs = [air];
    let owned = Shapes::build(&refs, &[(width, num_vars)], &[0]).expect("the page lays out");
    let shapes = owned.table_shapes();
    let shape = &shapes[0];
    let slot_of = owned.layouts[0].slot_of();
    let view = route.view();
    let plan = preprocessed_plan(route, &view, num_vars);
    let columns = shape.num_columns;
    let mut b = LfmBuilder::new().with_wrap_hash(super::super::edsl::WrapHash::Blake3);
    let arena = b.declare_arena((num_vars + columns) as u32);
    let point: Vec<_> = (0..num_vars)
        .map(|i| b.hint_word(arena, i as u32).as_ext())
        .collect();
    let column_values: Vec<_> = (0..columns)
        .map(|i| b.hint_word(arena, (num_vars + i) as u32).as_ext())
        .collect();
    let zero = b.ext_const(&FEE::zero());
    let verdict = TableVerdictWires {
        bus_output: (zero, zero),
        point,
        column_values,
    };
    emit_preprocessed_leg(&mut b, &plan, slot_of, shape, &verdict);
    b.public(verdict.point[0].as_cell());
    let program = compile(b.finish());
    validate(&program).expect("the page leg must be admissible");
    let targets = preprocessed_targets(slot_of, shape.kinds, declared);
    assert!(
        targets.iter().all(|&t| t < columns),
        "{targets:?} of {columns} columns"
    );
    (program, targets, columns)
}

/// Executes the leg at `point` with `values`.
fn run_leg(program: &LfmProgram, point: &[FEE], values: &[FEE]) -> bool {
    let arena: Vec<_> = point.iter().chain(values).map(ext_word).collect();
    execute(program, &[arena]).is_ok()
}

/// The host's values: each of `columns` (the table's own preprocessed
/// columns) folded at `point`, at its target; the other columns `seed`'s.
fn honest_values(
    columns: &[Vec<FE>],
    targets: &[usize],
    width: usize,
    point: &[FEE],
    seed: u64,
) -> Vec<FEE> {
    let mut values = pseudo(seed, width);
    for (column, &target) in columns.iter().zip(targets) {
        values[target] = Mle::new(column.clone())
            .expect("a power-of-two column")
            .evaluate_in::<GoldilocksExtension>(point)
            .expect("the point has the column's variables");
    }
    values
}

/// ★ The leaf's page leg over PAGE_W computes what the host computes.
/// On each page kind the leg, on the route the leaf takes under the word
/// format ([`page_columns`], held by [`check_route_columns`]), executes at the
/// values the host's rebuild of the TABLE'S OWN preprocessed columns gives
/// (`air.precomputed_columns()`, the host verifier's route), at two points;
/// each preprocessed column's value one more is refused; a committed column
/// that is not preprocessed is free (the leg reads its targets alone). The
/// route checks 5 columns of `2^15` rows on an ELF and a zero page, OFFSET
/// alone on a private-input page.
#[test]
fn the_page_w_leg_computes_what_the_hosts_rebuild_computes() {
    let num_vars = crate::tables::page_w::NUM_VARS;
    for (kind, config) in page_kinds() {
        let air = page_w_air(&config);
        let columns = page_columns(&config, air.name()).expect("a route");
        let declared = air.num_precomputed_columns();
        assert_eq!(
            (declared, columns.len()),
            if config.is_private_input {
                (1, 1)
            } else {
                (5, 5)
            },
            "{kind}"
        );
        assert!(columns.iter().all(|c| c.len() == 1 << num_vars), "{kind}");
        let host = air.precomputed_columns();
        assert_eq!(
            host, columns,
            "{kind}: the route's columns are the table's own"
        );
        let route = Route::Page(columns);
        check_route_columns(&route, declared, num_vars, air.name(), 0).expect("held");
        let (program, targets, width) = leg_program(air.as_ref(), &route, num_vars, declared);
        // PAGE_W's preprocessed columns are its leading committed columns: the
        // prefix a prepared opening settles is the columns this leg checks.
        assert_eq!(
            targets,
            (0..declared).collect::<Vec<_>>(),
            "{kind}: PAGE_W's preprocessed columns lead the table"
        );
        for seed in [0x5eed_0001u64, 0x5eed_0002] {
            let point = pseudo(seed, num_vars);
            let values = honest_values(&host, &targets, width, &point, seed ^ 0xA5);
            assert!(run_leg(&program, &point, &values), "{kind}: the honest leg");
            for (c, &t) in targets.iter().enumerate() {
                let mut wrong = values.clone();
                wrong[t] += FEE::one();
                assert!(
                    !run_leg(&program, &point, &wrong),
                    "{kind}: preprocessed column {c} changed is refused"
                );
            }
            let free = (0..width)
                .find(|c| !targets.contains(c))
                .expect("a committed column");
            let mut moved = values.clone();
            moved[free] += FEE::one();
            assert!(
                run_leg(&program, &point, &moved),
                "{kind}: column {free} is no preprocessed column"
            );
        }
        // The anti-vacuity of the INIT halves: on the ELF page every half
        // column has a nonzero entry, so the sparse leg folds something.
        if kind == "elf" {
            for (h, column) in host[1..].iter().enumerate() {
                assert!(
                    column.iter().any(|v| *v != FE::zero()),
                    "INIT half {h} has data"
                );
            }
        }
    }
}

/// ★ The page route is PAGE_W's columns, refused for a page table named
/// another family's (a PAGE_W table renamed `PAGE:`): the name check is what
/// keeps a route on its own family.
#[test]
fn the_page_route_refuses_a_table_not_named_page_w() {
    for (kind, config) in page_kinds() {
        let w_name = page_w_air(&config).name().to_string();
        let p_name = w_name.replacen(crate::tables::page_w::NAME_PREFIX, "PAGE:", 1);
        assert_ne!(p_name, w_name, "{kind}: renamed");
        let words = page_columns(&config, &w_name).expect("words");
        assert!(
            words.iter().all(|c| c.len() == crate::tables::page_w::ROWS),
            "{kind}"
        );
        let refused = page_columns(&config, &p_name).expect_err("a PAGE table");
        assert!(
            refused.contains("its pages are PAGE_W: tables"),
            "{refused}"
        );
    }
}

/// ★ The count check's mutants, at the route. On PAGE_W:
/// - a private-input page on an ELF page's route (5 columns for its 1) and an
///   ELF or zero page on a private page's (1 for 5): refused by the count;
/// - a prepared opening settling 4 of 5: refused by the count.
///
/// Each with its control, the check taken out: the swapped route then passes
/// the route checks.
#[test]
fn every_route_mutant_is_refused_by_its_named_check() {
    let num_vars = crate::tables::page_w::NUM_VARS;
    let route_of = |config: &PageConfig, name: &str| {
        let air = page_w_air(config);
        page_columns(config, name).and_then(|columns| {
            let route = Route::Page(columns);
            check_route_columns(&route, air.num_precomputed_columns(), num_vars, name, 0)
                .map(|()| route.columns_checked())
        })
    };
    for (kind, config) in page_kinds() {
        let name = page_w_air(&config).name().to_string();
        let declared = page_w_air(&config).num_precomputed_columns();
        assert_eq!(route_of(&config, &name), Ok(declared), "{kind}: honest");

        let swapped = route_faults::with(Fault::PrivateRouteSwapped, || route_of(&config, &name));
        let refused = swapped.expect_err("the swapped route");
        assert!(
            refused.contains("preprocessed columns and its route"),
            "{kind}: {refused}"
        );
        let control = route_faults::with(Fault::PrivateRouteSwapped, || {
            route_faults::with(Fault::NoCountCheck, || route_of(&config, &name))
        });
        assert_eq!(
            control,
            Ok(if config.is_private_input { 5 } else { 1 }),
            "{kind}: without the count check the swapped route passes"
        );
    }
    // A fixed table's folded columns and a prepared table's opened ones are
    // held to the stated height too: a REGISTER-like column of 32 rows at a
    // stated 2^2, an opening of 2^7-row columns at a stated 2^2, each refused
    // by the height check, and passed by the route checks without it.
    let register = Route::ConstMle(vec![vec![FE::zero(); 32]]);
    let refused = check_route_columns(&register, 1, 2, "REGISTER", 3).expect_err("32 rows at 2^2");
    assert!(
        refused.contains("states 2^2 rows and its route's columns are 32 rows"),
        "{refused}"
    );
    let decode = Route::Prepared {
        settled: 3,
        num_vars: 7,
    };
    let refused = check_route_columns(&decode, 3, 2, "DECODE", 1).expect_err("2^7 at 2^2");
    assert!(
        refused.contains("states 2^2 rows and its prepared columns are 2^7 rows"),
        "{refused}"
    );
    for route in [&register, &decode] {
        let declared = route.columns_checked();
        assert!(
            route_faults::with(Fault::NoHeightCheck, || {
                check_route_columns(route, declared, 2, "fixed", 0)
            })
            .is_ok()
        );
    }
    let five = Route::Prepared {
        settled: 4,
        num_vars,
    };
    let refused = check_route_columns(&five, 5, num_vars, "PAGE_W:0x0", 0).expect_err("4 of 5");
    assert!(refused.contains("declares 5"), "{refused}");
    assert!(
        route_faults::with(Fault::NoCountCheck, || {
            check_route_columns(&five, 5, num_vars, "PAGE_W:0x0", 0)
        })
        .is_ok()
    );
}

/// ★ The count check is load-bearing in the LEG: an ELF page on a private
/// page's route (OFFSET alone), the count check taken out, admits an INIT
/// half nobody checks; the leaf's own route refuses it (above), and on the
/// leaf's route the same value is refused by the leg.
#[test]
fn an_elf_page_on_the_private_route_leaves_its_init_unchecked() {
    let num_vars = crate::tables::page_w::NUM_VARS;
    let (_, config) = page_kinds().into_iter().next().expect("the ELF page");
    assert!(!config.is_private_input && config.init_values.is_some());
    let air = page_w_air(&config);
    let host = air.precomputed_columns();
    let full = Route::Page(page_columns(&config, air.name()).expect("route"));
    let swapped = route_faults::with(Fault::PrivateRouteSwapped, || {
        page_columns(&config, air.name()).map(Route::Page)
    })
    .expect("the swapped route's columns");
    assert_eq!(swapped.columns_checked(), 1);
    let point = pseudo(0x5eed_0004, num_vars);
    for (route, admitted) in [(full, false), (swapped, true)] {
        let (program, targets, width) = leg_program(air.as_ref(), &route, num_vars, 5);
        let values = honest_values(&host, &targets, width, &point, 9);
        assert!(run_leg(&program, &point, &values), "honest");
        let mut wrong = values.clone();
        wrong[targets[1]] += FEE::one();
        assert_eq!(
            run_leg(&program, &point, &wrong),
            admitted,
            "INIT half 0 changed, {} columns checked",
            route.columns_checked()
        );
    }
}

// =============================================================================
// Word-format plans over hand-built statements (laptop: emission, no proof)
// =============================================================================

/// A table family's tables, `(rows, count)` runs, by the family name the AIR
/// set gives its tables (`CPU`, `MEM_LOAD8`, `COPY_W`, …).
type Mix<'a> = &'a [(&'a str, &'a [(usize, usize)])];

const RUNTIME_PAGE_BASE: u64 = 0x4000_0000;

/// The production format with one table per page, under the WHIR round form.
fn word_test_format() -> BlockFormat {
    BlockFormat {
        page_run_log2: 0,
        group_polys: crate::block_whir::BLOCK_GROUP_POLYS,
        b3_rounds: crate::block_whir::B3Rounds::WHIR3,
        argue: multilinear::whir_chain::ArgueFormat::BATCHED,
        keccak_rnd: crate::tables::keccak_rnd::KeccakRndForm::Lean,
        ..BlockFormat::production()
    }
}

/// A block statement over `elf_bytes` under `format`: `mix`'s tables, each
/// family's in run order; the ELF's pages, then `runtime_pages` zero pages
/// and `private_pages` private-input pages; the fixed tables at their
/// preprocessed columns' heights (HALT, which has none, at 32 rows); its
/// groups packed as the prover packs them
/// ([`stark::multilinear_block::block_groups`]). The AIR set is the frame's
/// (`crate::block_airs`, and under the word format
/// `VmAirs::with_word_memory_at` at the format's page runs, each page table at
/// its own height), so the heights land on the tables the verifier builds. The
/// word families' counts are its `word_memory`.
fn mix_statement(
    elf_bytes: &[u8],
    opts: &ProofOptions,
    format: &BlockFormat,
    mix: Mix<'_>,
    runtime_pages: usize,
    private_pages: usize,
) -> OwnedBlockStatement {
    mix_statement_split(
        elf_bytes,
        opts,
        format,
        mix,
        runtime_pages,
        private_pages,
        None,
        &[],
    )
}

/// [`mix_statement`] with every table of family `alone` (when given) taken
/// out of its packed group into a group of its own, in table order (each
/// group still a run of consecutive tables), before the LOCAL_BYTES tables
/// close the local groups; `calls` the call tables it states
/// ([`crate::call_tables`]), each kind's tables at `mix`'s heights for the
/// kind's name, after the word tables as the frame lays them.
#[allow(clippy::too_many_arguments)]
fn mix_statement_split(
    elf_bytes: &[u8],
    opts: &ProofOptions,
    format: &BlockFormat,
    mix: Mix<'_>,
    runtime_pages: usize,
    private_pages: usize,
    alone: Option<&str>,
    calls: &[(crate::call_tables::CallTable, usize)],
) -> OwnedBlockStatement {
    let ranges = if runtime_pages > 0 {
        vec![crate::RuntimePageRange {
            base: RUNTIME_PAGE_BASE,
            count: runtime_pages as u64,
        }]
    } else {
        Vec::new()
    };
    mix_statement_with_groups(
        elf_bytes,
        opts,
        format,
        mix,
        ranges,
        private_pages,
        calls,
        |airs, shapes| {
            let config = format.chain_config(shapes);
            let sizes = stark::multilinear_block::block_groups(
                shapes,
                config.format.stack,
                format.group_polys,
            )
            .expect("groups");
            let mut at = 0u32;
            let mut groups: Vec<Vec<u32>> = sizes
                .iter()
                .map(|&size| {
                    let g = (at..at + size as u32).collect();
                    at += size as u32;
                    g
                })
                .collect();
            if let Some(alone) = alone {
                let refs = airs.air_refs();
                let of_family = |i: u32| {
                    let name = refs[i as usize].name();
                    name.split('[').next().unwrap_or(name) == alone
                };
                let mut split = Vec::with_capacity(groups.len());
                for group in groups {
                    let mut run: Vec<u32> = Vec::new();
                    for i in group {
                        if of_family(i) {
                            if !run.is_empty() {
                                split.push(std::mem::take(&mut run));
                            }
                            split.push(vec![i]);
                        } else {
                            run.push(i);
                        }
                    }
                    if !run.is_empty() {
                        split.push(run);
                    }
                }
                groups = split;
            }
            groups
        },
    )
}

/// Build the fixture's AIRs and heights before choosing groups. The callback groups
/// the non-LOCAL_BYTES tables, then this helper appends any required local receivers.
#[allow(clippy::too_many_arguments)]
pub(in crate::lfm) fn mix_statement_with_groups(
    elf_bytes: &[u8],
    opts: &ProofOptions,
    format: &BlockFormat,
    mix: Mix<'_>,
    ranges: Vec<crate::RuntimePageRange>,
    private_pages: usize,
    calls: &[(crate::call_tables::CallTable, usize)],
    group_tables: impl FnOnce(&crate::VmAirs, &[(usize, usize)]) -> Vec<Vec<u32>>,
) -> OwnedBlockStatement {
    use crate::tables::word_cpu::WORD_TABLES;
    let elf = executor::elf::Elf::load(elf_bytes).expect("load the ELF");
    let count = |family: &str| -> usize {
        mix.iter()
            .filter(|(f, _)| *f == family)
            .flat_map(|(_, runs)| runs.iter().map(|&(_, c)| c))
            .sum()
    };
    let counts = crate::TableCounts {
        cpu: count("CPU"),
        lt: count("LT"),
        memw: count("MEMW"),
        memw_aligned: count("MEMW_A"),
        load: count("LOAD"),
        mul: count("MUL"),
        dvrm: count("DVRM"),
        shift: count("SHIFT"),
        branch: count("BRANCH"),
        memw_register: count("MEMW_R"),
        eq: count("EQ"),
        bytewise: count("BYTEWISE"),
        store: count("STORE"),
        cpu32: count("CPU32"),
        keccak: count("KECCAK") + count(crate::tables::keccak_w::NAME),
        keccak_rnd: count("KECCAK_RND"),
        ecsm: count("ECSM"),
        ecdas: count("ECDAS"),
        hint: count("HINT"),
        copy: count("COPY") + count(crate::tables::copy_w::NAME),
        blake3: 0,
        is_wh: 0,
        ecrec: count("ECREC") + count(crate::tables::ecrec_w::NAME),
    };
    let words: [usize; 7] = WORD_TABLES.map(count);
    let page_configs = crate::tables::trace_builder::Traces::page_configs_from_elf_and_runtime(
        &elf,
        &ranges,
        private_pages,
        1 << 16,
    )
    .expect("page configs");
    let mut runs: std::collections::HashMap<&str, Vec<usize>> = mix
        .iter()
        .map(|&(family, runs)| {
            (
                family,
                runs.iter()
                    .flat_map(|&(rows, c)| std::iter::repeat_n(rows, c))
                    .rev()
                    .collect(),
            )
        })
        .collect();
    let cpu_heights: Vec<usize> = runs
        .get("CPU")
        .map(|r| r.iter().rev().copied().collect())
        .unwrap_or_default();
    let inputs =
        crate::BlockAirInputs::new(opts, &elf, cpu_heights, &[0; 4]).expect("the block's inputs");
    let mut airs = crate::block_airs(
        &elf,
        opts,
        &counts,
        &inputs,
        format.keccak_rnd,
        format.ecdas,
    );
    airs.with_word_memory_at(opts, words, &page_configs, format.page_run_log2)
        .expect("the word tables");
    airs.with_call_tables(opts, calls).expect("the call tables");
    let page_rows: std::collections::HashMap<String, usize> =
        crate::tables::page_w::page_tables(&page_configs, format.page_run_log2)
            .expect("the page tables")
            .iter()
            .map(|t| (t.name(), t.rows()))
            .collect();
    let rows: Vec<usize> = airs
        .air_refs()
        .iter()
        .enumerate()
        .map(|(i, air)| {
            let name = air.name();
            if i < crate::FIXED_TABLE_COUNT {
                return air.precomputed_columns().first().map_or(32, Vec::len);
            }
            if let Some(&rows) = page_rows.get(name) {
                return rows;
            }
            if name.starts_with(crate::tables::page_w::NAME_PREFIX) {
                return crate::tables::page_w::ROWS;
            }
            let family = name.split('[').next().expect("a name");
            runs.get_mut(family)
                .and_then(Vec::pop)
                .unwrap_or_else(|| panic!("{name}: no height in the mix"))
        })
        .collect();
    assert!(
        runs.values().all(Vec::is_empty),
        "every height of the mix lands on a table"
    );
    let shapes: Vec<(usize, usize)> = airs
        .air_refs()
        .iter()
        .zip(&rows)
        .map(|(air, &r)| (air.trace_layout().0, r.trailing_zeros() as usize))
        .collect();
    let mut groups = group_tables(&airs, &shapes);
    // Under local lookups, one LOCAL_BYTES table of 2^16 rows after every
    // other table, closing each group that holds a local sender, in group
    // order (the frame's `check_local_groups`). Under any other format the
    // statement is unchanged.
    let mut rows = rows;
    if format.local_lookups() {
        let senders: Vec<bool> = airs
            .air_refs()
            .iter()
            .map(|air| crate::tables::local_bytes::sends_local(air.bus_interactions()))
            .collect();
        let base = rows.len();
        let mut j = 0usize;
        for group in &mut groups {
            if group.iter().any(|&i| senders[i as usize]) {
                group.push((base + j) as u32);
                rows.push(crate::tables::local_bytes::NUM_ROWS);
                j += 1;
            }
        }
    }
    OwnedBlockStatement {
        table_num_vars: rows.iter().map(|r| r.trailing_zeros() as u8).collect(),
        runtime_page_ranges: ranges,
        table_counts: counts,
        public_output: vec![0; 4],
        num_private_input_pages: private_pages,
        groups,
        fused_memory: [0, 0],
        word_memory: words.map(|n| n as u64),
        call_tables: crate::call_tables::stated_pairs(calls),
        split: None,
    }
}

/// A small word-format block: every CPU word family, MEMW_W and COPY_W, a
/// few CPU and ALU tables, two zero pages and a private-input page.
const SMALL_WORDS: Mix<'static> = &[
    ("CPU", &[(1 << 12, 2)]),
    ("LT", &[(1 << 10, 1)]),
    ("BRANCH", &[(1 << 9, 1)]),
    ("MEMW_R", &[(1 << 10, 1)]),
    ("COPY_W", &[(1 << 8, 1)]),
    ("MEM_LOAD8", &[(1 << 11, 1), (1 << 9, 1)]),
    ("MEM_STORE8", &[(1 << 10, 1)]),
    ("MEM_LOADW", &[(1 << 9, 1)]),
    ("MEM_STOREW", &[(1 << 8, 1)]),
    ("MEM_LOAD2W", &[(1 << 6, 1)]),
    ("MEM_STORE2W", &[(1 << 6, 1)]),
    ("MEMW_W", &[(1 << 9, 1)]),
];

fn small_words_plan(format: &BlockFormat) -> Result<WhirBlockPlan, String> {
    let elf: &[u8] = include_bytes!("testdata/poc_rodata_commit.elf");
    let opts = super::super::proof::block_base_options();
    let owned = mix_statement(elf, &opts, format, SMALL_WORDS, 2, 1);
    WhirBlockPlan::derive(elf, &opts, format, owned.view(), None)
}

/// ★ A word-format plan derives from a hand-built statement (every word
/// family, PAGE_W tables of each kind) and every leaf emits: the leaf takes
/// the word format's tables.
#[test]
fn a_word_plan_derives_and_every_leaf_emits() {
    let words = word_test_format();
    let plan = small_words_plan(&words).expect("the word plan derives");
    let names: Vec<String> = plan
        .frame
        .airs
        .air_refs()
        .iter()
        .map(|a| a.name().to_string())
        .collect();
    for family in crate::tables::word_cpu::WORD_TABLES {
        assert!(
            names.iter().any(|n| n.starts_with(&format!("{family}["))),
            "{family} in the plan"
        );
    }
    let pages: Vec<&PageConfig> = plan.frame.page_configs.iter().collect();
    assert!(pages.iter().any(|c| c.is_private_input), "a private page");
    assert!(
        pages
            .iter()
            .any(|c| c.init_values.is_some() && !c.is_private_input)
    );
    assert!(pages.iter().any(|c| c.init_values.is_none()));
    assert!(
        names
            .iter()
            .any(|n| n.starts_with(crate::tables::page_w::NAME_PREFIX))
    );
    for k in 0..plan.partition().num_leaves() {
        plan.leaf_program(k).expect("the leaf emits");
    }
    println!(
        "WORD PLAN: {} groups · {} leaves · {} prepared",
        plan.num_groups(),
        plan.partition().num_leaves(),
        plan.prepared().len()
    );
}

/// Every leaf of `plan` emitted, or the first refusal.
fn emit_leaves(plan: &WhirBlockPlan) -> Result<(), String> {
    (0..plan.partition().num_leaves()).try_for_each(|k| plan.leaf_program(k).map(|_| ()))
}

/// ★ The route mutants through a whole plan's leaves (emitted on this
/// thread, as the tree emits each): each refuses the leaves by its named
/// check, and with that check taken out (the control) every leaf emits. The
/// prepared mutant over pages forced onto the prepared opening (every ELF
/// page with data, as the dense rule takes a dense one).
#[test]
fn every_route_mutant_refuses_the_word_leaves() {
    let words = word_test_format();
    let plan = small_words_plan(&words).expect("the honest plan");
    emit_leaves(&plan).expect("the honest leaves");
    let leaves = |faults: &[Fault]| under(faults, || emit_leaves(&plan));
    let swapped = leaves(&[Fault::PrivateRouteSwapped]).expect_err("refused");
    assert!(
        swapped.contains("preprocessed columns and its route checks"),
        "{swapped}"
    );
    leaves(&[Fault::PrivateRouteSwapped, Fault::NoCountCheck]).expect("without the count check");
    // The prepared opening: DECODE and every ELF page with data.
    crate::block_whir::DENSE_PAGES_FORCED.with(|c| c.set(true));
    let checked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let plan = small_words_plan(&words).expect("the honest plan over prepared pages");
        let pages: usize = plan
            .prepared()
            .iter()
            .flat_map(|p| p.tables.iter())
            .filter(|&&(_, _, n)| n == crate::tables::page_w::NUM_PREPROCESSED_COLS)
            .count();
        assert!(pages > 0, "a PAGE_W table on the prepared opening");
        emit_leaves(&plan).expect("the honest leaves over prepared pages");
        let fewer =
            route_faults::with(Fault::SettleOneFewer, || emit_leaves(&plan)).expect_err("refused");
        assert!(
            fewer.contains("preprocessed columns and its route checks"),
            "{fewer}"
        );
        route_faults::with(Fault::SettleOneFewer, || {
            route_faults::with(Fault::NoCountCheck, || emit_leaves(&plan))
        })
        .expect("without the count check");
    }));
    crate::block_whir::DENSE_PAGES_FORCED.with(|c| c.set(false));
    if let Err(panic) = checked {
        std::panic::resume_unwind(panic);
    }
}

// =============================================================================
// The leaf census under the word format
// =============================================================================

/// ★ One statement's bytes under the word memory format absorb `MEMWORDS`
/// and its seven counts (the id is a digest of the bytes). The bytes are the frame's own function, as the
/// plan calls it.
#[test]
fn the_word_statement_absorbs_its_seven_counts() {
    let elf: &[u8] = include_bytes!("testdata/poc_rodata_commit.elf");
    let opts = super::super::proof::block_base_options();
    let words = word_test_format();
    let owned = mix_statement(elf, &opts, &words, SMALL_WORDS, 2, 1);
    let plan = small_words_plan(&words).expect("the word plan derives");
    let tag = crate::block_whir::block_format_tag(&words);
    let digest = crate::statement::elf_digest(elf);
    let all =
        crate::block_whir::block_statement_bytes(owned.view(), &tag, &digest, &plan.frame.config);
    assert_eq!(
        crate::statement::elf_digest(&all),
        *plan.id(),
        "the word plan's id is the digest of the word statement's bytes"
    );
    // The seven counts are in the bytes: each one moved moves them.
    for family in 0..7 {
        let mut moved = owned.clone();
        moved.word_memory[family] += 1;
        assert_ne!(
            crate::block_whir::block_statement_bytes(
                moved.view(),
                &tag,
                &digest,
                &plan.frame.config,
            ),
            all,
            "word count {family}"
        );
    }
}

// =============================================================================
// The leaves over real word-format base proofs (box tier)
// =============================================================================

use crate::block_whir::{BlockWhirProof, Deviations, verify_block_whir};
use crate::tables::MaxRowsConfig;
/// The page tables of the block route tests: zero pages 4..8 from [`BASE`]'s
/// page (one block of four at runs of 4), a page of data after them, two
/// private-input pages (one block of two).
fn block_pages() -> Vec<PageConfig> {
    let size = crate::tables::page::DEFAULT_PAGE_SIZE as u64;
    let mut pages: Vec<PageConfig> = (0..4)
        .map(|i| PageConfig::zero_init(BASE + i * size))
        .collect();
    pages.push(page_kinds()[0].1.clone());
    pages[4].page_base = BASE + 4 * size;
    let input = executor::vm::memory::PRIVATE_INPUT_START_INDEX;
    for i in 0..2 {
        pages.push(PageConfig::with_private_input(
            input + i * size,
            vec![i as u8 + 1; 700],
        ));
    }
    pages
}

/// ★ A page block's route under page runs: `OFFSET` alone at the block's
/// height, the table's own preprocessed column, held by the count and the
/// height checks; a page of data keeps its PAGE_W route. Refused: a block
/// route for a table named another block (another base, page count or
/// class) — control, the name check taken out ([`Fault::OtherPageKind`]),
/// and the route passes the route checks; a block under the split or fused
/// format; a block's column at another stated height.
#[test]
fn a_page_blocks_route_is_its_own_offset_at_its_height() {
    use crate::tables::page_w::{self, PageTable, PageTableKind};
    let pages = block_pages();
    let tables = page_w::page_tables(&pages, 2).expect("cut");
    assert_eq!(
        tables
            .iter()
            .map(|t| (t.kind, t.pages()))
            .collect::<Vec<_>>(),
        [
            (PageTableKind::Zero, 4),
            (PageTableKind::Page, 1),
            (PageTableKind::Private, 2)
        ]
    );
    for table in &tables {
        let air = crate::test_utils::create_page_table_air(&opts(), table, &pages)
            .expect("the verifier's table");
        let columns = super::page_table_columns(table, &pages, air.name()).expect("its route");
        assert_eq!(
            columns,
            air.precomputed_columns(),
            "{}: the route's columns are the table's own",
            air.name()
        );
        let declared = air.num_precomputed_columns();
        let route = Route::Page(columns);
        check_route_columns(&route, declared, table.num_vars(), air.name(), 0).expect("held");
        if table.kind == PageTableKind::Page {
            assert_eq!(
                route.columns_checked(),
                page_columns(&pages[table.first], air.name())
                    .expect("PAGE_W's")
                    .len()
            );
            continue;
        }
        assert_eq!(declared, 1, "{}: OFFSET alone", air.name());
        for wrong in [table.num_vars() - 1, table.num_vars() + 1] {
            assert!(
                check_route_columns(&route, declared, wrong, air.name(), 0).is_err(),
                "{} stated at 2^{wrong}",
                air.name()
            );
        }
        let others = [
            PageTable {
                base: table.base + table.span(),
                ..*table
            },
            PageTable {
                log_pages: table.log_pages - 1,
                ..*table
            },
            PageTable {
                kind: if table.kind == PageTableKind::Zero {
                    PageTableKind::Private
                } else {
                    PageTableKind::Zero
                },
                ..*table
            },
        ];
        for other in others {
            let name = other.name();
            let refused =
                super::page_table_columns(table, &pages, &name).expect_err("another block's name");
            assert!(
                refused.contains("the verifier's page table here"),
                "{refused}"
            );
            let control = route_faults::with(Fault::OtherPageKind, || {
                super::page_table_columns(table, &pages, &name)
            })
            .map(Route::Page)
            .and_then(|route| check_route_columns(&route, declared, table.num_vars(), &name, 0));
            assert!(
                control.is_ok(),
                "{name}: without the name check: {control:?}"
            );
        }
    }
}

/// ★ A page block's leg, on the route the leaf takes, at the block's height
/// (`2^17` rows for four pages, `2^16` for two): it executes at the values the
/// host's rebuild of the table's own `OFFSET` gives, at two points; `OFFSET`'s
/// value one more is refused (the ramp's closed form at the block's height);
/// a committed column is free.
#[test]
fn a_page_blocks_leg_holds_its_offset_at_the_blocks_height() {
    use crate::tables::page_w::{self, PageTableKind};
    let pages = block_pages();
    let tables = page_w::page_tables(&pages, 2).expect("cut");
    for table in tables.iter().filter(|t| t.kind != PageTableKind::Page) {
        let num_vars = table.num_vars();
        let air = crate::test_utils::create_page_table_air(&opts(), table, &pages)
            .expect("the verifier's table");
        let route =
            Route::Page(super::page_table_columns(table, &pages, air.name()).expect("its route"));
        let declared = air.num_precomputed_columns();
        let host = air.precomputed_columns();
        let (program, targets, width) = leg_program(air.as_ref(), &route, num_vars, declared);
        assert_eq!(targets, vec![0], "{}: OFFSET leads the table", air.name());
        for seed in [0x5eed_0011u64, 0x5eed_0012] {
            let point = pseudo(seed, num_vars);
            let values = honest_values(&host, &targets, width, &point, seed ^ 0x3C);
            assert!(run_leg(&program, &point, &values), "{}: honest", air.name());
            let mut wrong = values.clone();
            wrong[targets[0]] += FEE::one();
            assert!(
                !run_leg(&program, &point, &wrong),
                "{}: OFFSET moved is refused",
                air.name()
            );
            let mut free = values.clone();
            free[1] += FEE::one();
            assert!(
                run_leg(&program, &point, &free),
                "{}: column 1 is committed",
                air.name()
            );
        }
    }
}

use crate::test_utils::asm_elf_bytes;

use super::super::word::{LfmWord, word_as_ext};
use super::{LeafChecks, block_leaf_arena, id_words, leaf_program_with, out_halves};

/// The word format the box-tier tests prove and plan under: the Poseidon1
/// base (the tree's), the default leaf scale.
fn words_format() -> BlockFormat {
    word_test_format()
}

fn test_opts() -> ProofOptions {
    ProofOptions::default_test_options()
}

/// The box-tier blocks' options: the small chunks, streamed, KECCAK_RND cut at
/// the block's own height ([`crate::block_whir::BLOCK_KECCAK_RND_ROWS_LOG2`]).
/// Cut at 2^3 rows, a keccak256 run's rounds are some eighty tables, which the
/// production stack puts in one group whose leaf rows no leaf holds
/// ([`a_groups_heavy_tables_are_bounded_by_one_leaf`]).
fn word_block_options() -> crate::block_whir::BlockOptions {
    crate::tests::block_whir_tests::streamed(
        MaxRowsConfig::small(),
        crate::block_whir::BLOCK_KECCAK_RND_ROWS_LOG2,
        9,
    )
}

/// `elf` given `private` input, proved as a streamed block under `format`
/// and verified by the host.
fn prove_words(elf: &[u8], private: &[u8], format: &BlockFormat) -> BlockWhirProof {
    let options = word_block_options();
    let (proof, _) = crate::block_whir::prove_block_whir_with(
        elf,
        private,
        &test_opts(),
        format,
        &options,
        &Deviations::default(),
    )
    .expect("the word block proves");
    assert!(
        verify_block_whir(&proof, elf, &test_opts(), format).expect("verify runs"),
        "the host verifier accepts the word block"
    );
    proof
}

fn plan_over(elf: &[u8], proof: &BlockWhirProof, format: &BlockFormat) -> WhirBlockPlan {
    WhirBlockPlan::derive(elf, &test_opts(), format, proof.statement(), None)
        .expect("the plan derives")
}

/// Leaf `k` executed over the proof's arena: its published words, or why
/// not.
fn run_leaf(
    plan: &WhirBlockPlan,
    proof: &BlockWhirProof,
    k: usize,
    checks: LeafChecks,
) -> Result<Vec<LfmWord>, String> {
    let program = leaf_program_with(plan, k, checks)?;
    let arenas = block_leaf_arena(plan, proof, k)?;
    execute(&program, &arenas)
        .map(|e| e.public_words.iter().map(|(_, w)| *w).collect())
        .map_err(|e| format!("{e:?}"))
}

/// Every leaf over `proof`, or the first that does not execute.
fn run_leaves(
    plan: &WhirBlockPlan,
    proof: &BlockWhirProof,
    checks: LeafChecks,
) -> Result<Vec<Vec<LfmWord>>, String> {
    (0..plan.partition().num_leaves())
        .map(|k| run_leaf(plan, proof, k, checks).map_err(|e| format!("leaf {k}: {e}")))
        .collect()
}

/// The leaves' bus shares, summed: zero exactly when the bus closes.
fn share_sum(plan: &WhirBlockPlan, words: &[Vec<LfmWord>]) -> FEE {
    let layout = plan.child_layout();
    words
        .iter()
        .map(|w| word_as_ext(&w[layout.sum()]).expect("an extension word"))
        .fold(FEE::zero(), |a, b| a + b)
}

/// What every leaf publishes is the block's: the plan's id, one state, the
/// public output; and the shares cancel.
fn assert_leaves_claim_the_block(
    name: &str,
    plan: &WhirBlockPlan,
    proof: &BlockWhirProof,
    words: &[Vec<LfmWord>],
) {
    let layout = plan.child_layout();
    let id = id_words(plan.id());
    let out: Vec<LfmWord> = out_halves(&proof.public_output)
        .into_iter()
        .map(super::super::word::base_word)
        .collect();
    for w in words {
        assert_eq!(w.len(), layout.total(), "{name}");
        let got: [LfmWord; super::super::block_node::ID_WORDS] =
            core::array::from_fn(|h| w[layout.id(h)]);
        assert_eq!(got, id, "{name}: the id");
        assert_eq!(
            w[layout.state(0)],
            words[0][layout.state(0)],
            "{name}: one state"
        );
        for (i, half) in out.iter().enumerate() {
            assert_eq!(w[layout.out_half(i)], *half, "{name}: the output");
        }
    }
    assert_eq!(
        share_sum(plan, words),
        FEE::zero(),
        "{name}: the shares cancel"
    );
}

/// ★ Every leaf of a word-format block executes over its base proof and the
/// leaves close the bus: a chip-free run (every CPU word family), the same
/// with private input (a private-input PAGE_W page), runs that call COPY
/// (COPY_W and MEMW_W), keccak256 (KECCAK_W) and ECREC (ECREC_W), and a run
/// with no load or store. Each plan's pages are PAGE_W tables.
#[test]
#[ignore = "proves small word-format blocks and executes their leaves; box tier"]
fn word_block_leaves_execute_and_close_the_bus() {
    // Runs `test_ecrec`: the ECREC forgery switch stays off meanwhile.
    let _ecrec = crate::tables::trace_builder::ecrec_forge_free();
    let format = words_format();
    let private: Vec<u8> = (0..300u32).map(|i| (i * 7 + 3) as u8).collect();
    let runs: [(&str, &str, &[u8]); 6] = [
        ("chip-free", "fused_mem_cases", &[]),
        ("private input", "fused_mem_cases", &private),
        ("COPY", "test_copy_ecalls", &[]),
        ("keccak256", "test_keccak256", &[]),
        ("ECREC", "test_ecrec", &[]),
        ("no memory", "all_instructions_64", &[]),
    ];
    for (name, program, input) in runs {
        let elf = asm_elf_bytes(program);
        let proof = prove_words(&elf, input, &format);
        let plan = plan_over(&elf, &proof, &format);
        assert!(
            plan.frame
                .airs
                .air_refs()
                .iter()
                .filter(|a| a.name().starts_with(crate::tables::page_w::NAME_PREFIX))
                .count()
                == plan.frame.page_configs.len(),
            "{name}: every page a PAGE_W table"
        );
        assert_eq!(
            plan.frame.page_configs.iter().any(|c| c.is_private_input),
            !input.is_empty(),
            "{name}"
        );
        let words = run_leaves(&plan, &proof, LeafChecks::ALL)
            .unwrap_or_else(|e| panic!("{name}: an honest leaf executes: {e}"));
        assert_leaves_claim_the_block(name, &plan, &proof, &words);
        println!(
            "WORD BLOCK LEAVES {name}: {} groups · {} leaves · word tables {:?} · {} prepared",
            plan.num_groups(),
            plan.partition().num_leaves(),
            proof.word_memory,
            plan.prepared().len()
        );
    }
}

/// `elf`'s run given `private`, built by the windowed builder under `format`
/// (windows of 1000 cycles, the small chunks), REGISTER's files the
/// verifier's: the traces a forger edits.
fn word_build(
    elf: &[u8],
    format: &BlockFormat,
    private: &[u8],
) -> crate::tables::trace_builder::Traces {
    use crate::tables::trace_builder::WindowedTraceBuilder;
    use crate::tables::trace_builder::in_row_forgery_tests::with_verifier_files;
    let program = executor::elf::Elf::load(elf).expect("the ELF loads");
    let logs = executor::vm::execution::Executor::new(&program, private.to_vec())
        .expect("the executor")
        .run()
        .expect("the run")
        .logs;
    let mut builder = WindowedTraceBuilder::new(&program, private, &MaxRowsConfig::small())
        .map(|b| b.keccak_rnd_form(format.keccak_rnd))
        .map(|b| b.ecdas_form(format.ecdas))
        .and_then(|b| b.page_run_log2(format.page_run_log2))
        .expect("the builder");
    let window = 1000;
    let body = logs.len() - 1;
    let cut = body - body % window;
    let mut chunks = Vec::new();
    for w in logs[..cut].chunks(window) {
        chunks.extend(builder.push(w).expect("a window"));
    }
    let mut traces = builder.finish(&logs[cut..]).expect("the last window");
    traces
        .insert_streamed(chunks)
        .expect("every chunk has a placeholder");
    with_verifier_files(&program, &mut traces);
    traces
}

/// `traces` proved by a prover that skips its own check of the preprocessed
/// columns: a forger's, so the verifier answers for them.
fn prove_forged(
    elf: &[u8],
    traces: &mut crate::tables::trace_builder::Traces,
    format: &BlockFormat,
) -> BlockWhirProof {
    let program = executor::elf::Elf::load(elf).expect("the ELF loads");
    let options = word_block_options();
    let mut stamps = crate::block_whir::BlockStamps::default();
    crate::block_whir::prove_traces(
        &program,
        elf,
        traces,
        &test_opts(),
        format,
        &options,
        &Deviations {
            unchecked_preprocessed: true,
            ..Deviations::default()
        },
        true,
        &|_, _| {},
        &mut stamps,
    )
    .expect("the forger proves")
}

/// The last row of PAGE_W table `page` no access touched (final timestamp 0).
fn untouched(traces: &crate::tables::trace_builder::Traces, page: usize) -> usize {
    use crate::tables::page_w::cols as pw;
    let t = &traces.pages[page];
    (1..t.num_rows() - 1)
        .rev()
        .find(|&r| t.get_main(r, pw::TIMESTAMP).canonical_u64() == 0)
        .expect("an untouched word")
}

/// One edit of a PAGE_W row no access touched, whose first and last tokens
/// are one token the row makes and takes, so every bus still balances:
/// `"offset"` one more (the next word's key), `"init"` its initial word one
/// more (and its final with it), `"half"` its initial low half `2^16` more
/// (a private half past 16 bits; its final with it).
fn edit_page(
    traces: &mut crate::tables::trace_builder::Traces,
    page: usize,
    row: usize,
    edit: &str,
) {
    use crate::tables::page_w::cols as pw;
    let t = &mut traces.pages[page];
    let mut bump = |col: usize, by: u64| {
        let v = *t.get_main(row, col);
        t.main_table.set(row, col, v + FE::from(by));
    };
    match edit {
        "offset" => bump(pw::OFFSET, 1),
        "init" => {
            bump(pw::INIT[0], 1);
            bump(pw::FINI_LO, 1);
        }
        _ => {
            bump(pw::INIT[0], 1 << 16);
            bump(pw::FINI_LO, 1 << 16);
        }
    }
}

/// The edited block's proof, refused by the host verifier.
fn forged_page(
    elf: &[u8],
    format: &BlockFormat,
    private: &[u8],
    page: usize,
    edit: &str,
) -> BlockWhirProof {
    let mut forged = word_build(elf, format, private);
    let row = untouched(&forged, page);
    edit_page(&mut forged, page, row, edit);
    let proof = prove_forged(elf, &mut forged, format);
    assert!(
        !matches!(
            verify_block_whir(&proof, elf, &test_opts(), format),
            Ok(true)
        ),
        "page {page} {edit}: the host verifier refuses it"
    );
    proof
}

/// Runs `f` with each of `faults` on.
fn under<R>(faults: &[Fault], f: impl FnOnce() -> R) -> R {
    match faults.split_first() {
        None => f(),
        Some((&first, rest)) => route_faults::with(first, || under(rest, f)),
    }
}

/// ★ On real proofs: a word block whose zero page or ELF page has one
/// untouched row's OFFSET moved (a key minted twice) or initial word changed,
/// or whose private-input page has one untouched row's OFFSET moved, proved
/// by a forger (the host verifier refuses each): a leaf refuses it. The
/// controls, each taking out one check:
/// - the page leg off (the route checks nothing, the count check off): every
///   leaf executes and the shares cancel, so the page leg is what refuses;
/// - an ELF or zero page on a private page's route (OFFSET alone, the count
///   check off): an initial word changed executes, so the count check is
///   what keeps the halves checked.
///
/// A private row's initial half past 16 bits is the bus's: every leaf
/// executes and the shares do not cancel.
#[test]
#[ignore = "proves forged word-format blocks and executes their leaves; box tier"]
fn a_word_block_leaf_refuses_forged_page_columns() {
    let format = words_format();
    let elf = asm_elf_bytes("fused_mem_cases");
    let honest = word_build(&elf, &format, &[]);
    let zero = honest
        .page_configs
        .iter()
        .position(|c| !c.is_private_input && c.init_values.is_none())
        .expect("a zero page");
    let elf_page = honest
        .page_configs
        .iter()
        .position(|c| !c.is_private_input && c.init_values.is_some())
        .expect("an ELF page");
    let mut wrong = Vec::new();
    for (page, kind) in [(zero, "zero"), (elf_page, "ELF")] {
        for edit in ["offset", "init"] {
            let proof = forged_page(&elf, &format, &[], page, edit);
            let plan = plan_over(&elf, &proof, &format);
            let all = run_leaves(&plan, &proof, LeafChecks::ALL);
            let off = under(&[Fault::NoPageLeg, Fault::NoCountCheck], || {
                run_leaves(&plan, &proof, LeafChecks::ALL)
            });
            let closes = off
                .as_ref()
                .is_ok_and(|w| share_sum(&plan, w) == FEE::zero());
            if all.is_ok() || !closes {
                wrong.push(format!(
                    "{kind} {edit}: every check {:?} · page leg off {:?}",
                    all.err(),
                    off.map(|w| share_sum(&plan, &w))
                ));
            }
            if edit == "init" {
                let swapped = under(&[Fault::PrivateRouteSwapped, Fault::NoCountCheck], || {
                    run_leaves(&plan, &proof, LeafChecks::ALL)
                });
                if swapped.is_err() {
                    wrong.push(format!(
                        "{kind} init on the private route: {:?}",
                        swapped.err()
                    ));
                }
            }
        }
    }
    let private: Vec<u8> = (0..300u32).map(|i| (i * 7 + 3) as u8).collect();
    let page = word_build(&elf, &format, &private)
        .page_configs
        .iter()
        .position(|c| c.is_private_input)
        .expect("a private page");
    let proof = forged_page(&elf, &format, &private, page, "offset");
    let plan = plan_over(&elf, &proof, &format);
    if run_leaves(&plan, &proof, LeafChecks::ALL).is_ok() {
        wrong.push("private offset: every leaf executes".to_string());
    }
    let off = under(&[Fault::NoPageLeg, Fault::NoCountCheck], || {
        run_leaves(&plan, &proof, LeafChecks::ALL)
    });
    if !off
        .as_ref()
        .is_ok_and(|w| share_sum(&plan, w) == FEE::zero())
    {
        wrong.push(format!("private offset, page leg off: {:?}", off.err()));
    }
    let proof = forged_page(&elf, &format, &private, page, "half");
    let plan = plan_over(&elf, &proof, &format);
    match run_leaves(&plan, &proof, LeafChecks::ALL) {
        Ok(w) if share_sum(&plan, &w) != FEE::zero() => {}
        other => wrong.push(format!(
            "private half: every leaf executes, the shares do not cancel: {:?}",
            other.map(|w| share_sum(&plan, &w))
        )),
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// ★ On real proofs: with every page that has initial data on the
/// prepared opening on both sides (on this thread), a word block's plan
/// settles a PAGE_W table's five columns by the opening and every leaf
/// executes; an ELF page's initial word changed on an untouched row is
/// refused by a leaf, and executes with the prepared openings left out (the
/// control), so the opening is what refuses it.
#[test]
#[ignore = "proves word-format blocks over the prepared opening; box tier"]
fn a_word_block_leaf_holds_its_prepared_pages() {
    let format = words_format();
    let elf = asm_elf_bytes("fused_mem_cases");
    crate::block_whir::DENSE_PAGES_FORCED.with(|c| c.set(true));
    let checked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut honest = word_build(&elf, &format, &[]);
        let proof = prove_forged(&elf, &mut honest, &format);
        assert!(matches!(
            verify_block_whir(&proof, &elf, &test_opts(), &format),
            Ok(true)
        ));
        let plan = plan_over(&elf, &proof, &format);
        let settled: Vec<usize> = plan
            .prepared()
            .iter()
            .flat_map(|p| p.tables.iter().map(|&(_, _, n)| n))
            .collect();
        assert!(
            settled.contains(&crate::tables::page_w::NUM_PREPROCESSED_COLS),
            "{settled:?}"
        );
        let words = run_leaves(&plan, &proof, LeafChecks::ALL).expect("the honest leaves");
        assert_leaves_claim_the_block("prepared pages", &plan, &proof, &words);
        let page = honest
            .page_configs
            .iter()
            .position(|c| !c.is_private_input && c.init_values.is_some())
            .expect("an ELF page");
        let proof = forged_page(&elf, &format, &[], page, "init");
        let plan = plan_over(&elf, &proof, &format);
        assert!(
            run_leaves(&plan, &proof, LeafChecks::ALL).is_err(),
            "the opening refuses the edited page"
        );
        let skip = LeafChecks {
            prepared: false,
            ..LeafChecks::ALL
        };
        assert!(
            run_leaves(&plan, &proof, skip).is_ok(),
            "with the openings left out it executes"
        );
    }));
    crate::block_whir::DENSE_PAGES_FORCED.with(|c| c.set(false));
    if let Err(panic) = checked {
        std::panic::resume_unwind(panic);
    }
}

/// ★ A word block's leaf front draws the host's challenges: the leaf
/// replays the statement the host verifier absorbs (the word format's word
/// and its seven counts after the table counts) and draws the host's `z`,
/// `α`, `β`, the fork's first draw and a group's point.
#[test]
#[ignore = "executes a word block's leaf front; box tier"]
fn the_word_block_front_draws_the_hosts_challenges() {
    let format = words_format();
    let elf = asm_elf_bytes("fused_mem_cases");
    let proof = prove_words(&elf, &[], &format);
    assert!(proof.word_memory.iter().any(|&n| n > 0));
    super::super::whir_block_tests::front_draws_the_hosts_challenges(&elf, &proof, &format);
}

/// ★ A word count moved from one family to another (the total kept, so
/// the statement still states one height a table) is refused: its plan
/// refuses, or derives another block's identity and no leaf of it executes
/// over the proof.
#[test]
#[ignore = "proves a word-format block and executes its leaves; box tier"]
fn a_moved_word_count_is_another_block() {
    let format = words_format();
    let elf = asm_elf_bytes("fused_mem_cases");
    let proof = prove_words(&elf, &[], &format);
    let honest = plan_over(&elf, &proof, &format);
    let (from, to) = (0usize, 1usize);
    assert!(proof.word_memory[from] > 0, "{:?}", proof.word_memory);
    let mut moved = proof.clone();
    moved.word_memory[from] -= 1;
    moved.word_memory[to] += 1;
    match WhirBlockPlan::derive(&elf, &test_opts(), &format, moved.statement(), None) {
        Err(e) => println!("MOVED WORD COUNT: the plan refuses: {e}"),
        Ok(plan) => {
            assert_ne!(plan.id(), honest.id(), "another statement, another id");
            assert!(
                (0..plan.partition().num_leaves()).all(|k| run_leaf(
                    &plan,
                    &moved,
                    k,
                    LeafChecks::ALL
                )
                .is_err()),
                "no leaf of the moved statement executes"
            );
        }
    }
}

// =============================================================================
// The tree's verifiers under a named memory format
// =============================================================================

/// ★ The leaves replay the WORD statement: the calls a word plan's leaves
/// absorb concatenate to the word statement's bytes, not the split one's, and
/// their digest is the plan's identity (taken from the bytes by another
/// call, so the identity tests alone would not see a leaf replaying another
/// statement).
#[test]
fn the_word_plans_statement_calls_are_the_word_statements() {
    let elf: &[u8] = include_bytes!("testdata/poc_rodata_commit.elf");
    let opts = super::super::proof::block_base_options();
    let words = word_test_format();
    let owned = mix_statement(elf, &opts, &words, SMALL_WORDS, 2, 1);
    let plan = small_words_plan(&words).expect("the word plan derives");
    let tag = crate::block_whir::block_format_tag(&words);
    let digest = crate::statement::elf_digest(elf);
    let bytes =
        crate::block_whir::block_statement_bytes(owned.view(), &tag, &digest, &plan.frame.config);
    let calls: Vec<u8> = plan.statement_calls.concat();
    assert_eq!(calls, bytes, "the word statement");
    assert_eq!(crate::b2h::bind_digest(&calls), *plan.id());
}

/// ★ Each fixed or prepared table stated off its columns' height, one at a
/// time, is refused by the plan's route check naming that table: DECODE (on
/// the prepared opening) by its opened columns' height, KECCAK_RC and
/// REGISTER (folded constants) by their folded columns'. One table moves at a
/// time, so each refusal is the one check's: with that check taken out, the
/// plan's probe of the moved table asserts instead and the plan is refused
/// with another error ("probe never ran"), which this test would not accept.
/// (The checks' controls themselves are the unit test's,
/// [`every_route_mutant_is_refused_by_its_named_check`]: the probes run on
/// threads of their own, which the test faults do not reach.)
#[test]
fn each_fixed_or_prepared_table_off_its_height_is_refused_by_name() {
    let elf: &[u8] = include_bytes!("testdata/poc_rodata_commit.elf");
    let format = word_test_format();
    let opts = super::super::proof::block_base_options_under(&format.zf);
    let honest = mix_statement(elf, &opts, &format, SMALL_WORDS, 2, 1);
    let plan =
        WhirBlockPlan::derive(elf, &opts, &format, honest.view(), None).expect("the honest plan");
    let names: Vec<String> = plan
        .frame
        .airs
        .air_refs()
        .iter()
        .map(|a| a.name().to_string())
        .collect();
    for (name, check) in [
        (DECODE_NAME, "prepared columns are"),
        (KECCAK_RC_NAME, "route's columns are"),
        (REGISTER_NAME, "route's columns are"),
    ] {
        let t = names.iter().position(|n| n == name).expect("a fixed table");
        let mut moved = honest.clone();
        moved.table_num_vars[t] = 2;
        assert_ne!(
            moved.table_num_vars[t], honest.table_num_vars[t],
            "{name} moves"
        );
        let refused = WhirBlockPlan::derive(elf, &opts, &format, moved.view(), None)
            .err()
            .unwrap_or_else(|| panic!("{name} at 2^2 rows is refused"));
        assert!(
            refused.contains(&format!(
                "table {t} ({name}) states 2^2 rows and its {check}"
            )),
            "{name}: {refused}"
        );
    }
}

/// The test functions in one source file that run the `test_ecrec` program
/// without the ECREC forgery lock (`trace_builder::ecrec_forge_free`, or the
/// lock itself), by name and line. A source reading, by item:
/// - an item names the program if its text holds `"test_ecrec"`, or the name
///   of another item of the file that names it: a program list (`const` or
///   `static`) or a helper (a function that is not a test) that does not take
///   the lock itself, followed to a fixed point;
/// - a test function (`#[test]` among the attributes and comments above it)
///   that names the program must take the lock in its own body.
fn tests_running_test_ecrec_unlocked(text: &str) -> Vec<String> {
    const LOCKS: [&str; 2] = ["ecrec_forge_free", "ECREC_FORGE_TEST_LOCK"];
    struct Item<'a> {
        name: &'a str,
        line: usize,
        body: &'a str,
        test: bool,
    }
    fn ident_at(s: &str) -> &str {
        let end = s
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .unwrap_or(s.len());
        &s[..end]
    }
    // The text from `from`'s first `{` to its matching `}`.
    fn braced(text: &str, from: usize) -> Option<&str> {
        let open = from + text[from..].find('{')?;
        let mut depth = 0usize;
        for (i, c) in text[open..].char_indices() {
            match c {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        return Some(&text[open..=open + i]);
                    }
                }
                _ => {}
            }
        }
        None
    }
    fn names(body: &str, name: &str) -> bool {
        if name.starts_with('"') {
            return body.contains(name);
        }
        let word = |c: char| c.is_ascii_alphanumeric() || c == '_';
        body.match_indices(name).any(|(i, _)| {
            !body[..i].chars().next_back().is_some_and(word)
                && !body[i + name.len()..].chars().next().is_some_and(word)
        })
    }
    let lines: Vec<&str> = text.lines().collect();
    let mut starts = Vec::with_capacity(lines.len());
    let mut at = 0;
    for line in &lines {
        starts.push(at);
        at += line.len() + 1;
    }
    let mut items = Vec::new();
    for (n, line) in lines.iter().enumerate() {
        let mut rest = line.trim_start();
        for vis in ["pub(crate) ", "pub(super) ", "pub "] {
            rest = rest.strip_prefix(vis).unwrap_or(rest);
        }
        let (kind, after) = match ["fn ", "const ", "static "]
            .iter()
            .find_map(|k| rest.strip_prefix(k).map(|a| (*k, a)))
        {
            Some(found) => found,
            None => continue,
        };
        let name = ident_at(after);
        if name.is_empty() {
            continue;
        }
        let from = starts[n];
        let body = if kind == "fn " {
            // Its body, or none for a declaration (a trait's): the first `{`
            // or `;` outside the signature's parentheses and brackets.
            let mut depth = 0i32;
            let open = text[from..].chars().find(|&c| {
                match c {
                    '(' | '[' => depth += 1,
                    ')' | ']' => depth -= 1,
                    '{' | ';' => return depth == 0,
                    _ => {}
                }
                false
            });
            match (open, braced(text, from)) {
                (Some('{'), Some(body)) => body,
                _ => continue,
            }
        } else {
            let end = text[from..]
                .find(";\n")
                .map_or(text.len(), |i| from + i + 1);
            &text[from..end]
        };
        let test = lines[..n]
            .iter()
            .rev()
            .map(|l| l.trim())
            .take_while(|l| l.starts_with("#[") || l.starts_with("//"))
            .any(|l| l == "#[test]");
        items.push(Item {
            name,
            line: n + 1,
            body,
            test: test && kind == "fn ",
        });
    }
    let locked = |body: &str| LOCKS.iter().any(|l| body.contains(l));
    let mut naming: Vec<&str> = vec!["\"test_ecrec\""];
    loop {
        let more: Vec<&str> = items
            .iter()
            .filter(|it| !it.test && !naming.contains(&it.name) && !locked(it.body))
            .filter(|it| naming.iter().any(|n| names(it.body, n)))
            .map(|it| it.name)
            .collect();
        if more.is_empty() {
            break;
        }
        naming.extend(more);
    }
    items
        .iter()
        .filter(|it| it.test && !locked(it.body))
        .filter(|it| naming.iter().any(|n| names(it.body, n)))
        .map(|it| format!("{}:{}", it.name, it.line))
        .collect()
}

/// ★ Every test function that runs the `test_ecrec` program takes the ECREC
/// forgery lock in its own body: a test that runs `test_ecrec` beside the
/// forging test without it builds the forged call, and its block does not
/// verify (or its two builds differ). The program is reached by name, through
/// a program list, or through a helper ([`tests_running_test_ecrec_unlocked`]).
/// A source check, so a test added later without the lock fails here rather
/// than now and then in a threaded whole-library run.
#[test]
fn every_test_running_test_ecrec_holds_the_forgery_lock() {
    fn walk(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
        for entry in std::fs::read_dir(dir).expect("a source directory") {
            let path = entry.expect("an entry").path();
            if path.is_dir() {
                walk(&path, out);
            } else if path.extension().is_some_and(|e| e == "rs") {
                out.push(path);
            }
        }
    }
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    walk(&root, &mut files);
    let mut naming = 0;
    let mut unlocked = Vec::new();
    for path in &files {
        let text = std::fs::read_to_string(path).expect("a source file");
        if !text.contains("\"test_ecrec\"") {
            continue;
        }
        naming += 1;
        let shown = path
            .strip_prefix(&root)
            .unwrap_or(path)
            .display()
            .to_string();
        unlocked.extend(
            tests_running_test_ecrec_unlocked(&text)
                .into_iter()
                .map(|t| format!("{shown}: {t}")),
        );
    }
    assert!(naming >= 10, "{naming} files name test_ecrec");
    assert!(
        unlocked.is_empty(),
        "these tests run test_ecrec without the ECREC forgery lock: {unlocked:?}"
    );
}

/// The reading of [`tests_running_test_ecrec_unlocked`] on a made-up file: a
/// test that names the program, one that runs a list holding it, and two that
/// call a helper running it (one with a `;` in its signature), each without
/// the lock, are named; the same
/// with the lock, a test that names neither, a helper taking the lock itself
/// and a trait's declaration are not. Not blind: the lock taken out of one
/// test names that test.
#[test]
fn the_ecrec_lock_reading_names_each_unlocked_test() {
    let file = r#"
const PROGRAMS: [&str; 2] = ["all_instructions_64", ECREC_PROGRAM];
const OTHERS: [&str; 1] = ["test_keccak256"];

trait Runs {
    fn run(name: &str);
}

fn proves(name: &str) {
    let _ = name;
}

fn proves_ecrec() {
    proves(ECREC_PROGRAM);
}

fn listed() -> [&'static str; 1] {
    [ECREC_PROGRAM]
}

fn proves_ecrec_locked() {
    let _ecrec = crate::tables::trace_builder::ecrec_forge_free();
    proves(ECREC_PROGRAM);
}

#[test]
fn by_name_unlocked() {
    proves(ECREC_PROGRAM);
}

/// A list.
#[test]
#[ignore = "a box test"]
fn by_list_unlocked() {
    for name in PROGRAMS {
        proves(name);
    }
}

#[test]
fn by_helper_unlocked() {
    proves_ecrec();
}

#[test]
fn by_a_listing_helper_unlocked() {
    for name in listed() {
        proves(name);
    }
}

#[test]
fn by_name_locked() {
    let _ecrec = crate::tables::trace_builder::ecrec_forge_free();
    proves(ECREC_PROGRAM);
}

#[test]
fn by_list_locked() {
    let _ecrec = ecrec_forge_free();
    for name in PROGRAMS {
        proves(name);
    }
}

#[test]
fn by_a_locking_helper() {
    proves_ecrec_locked();
}

#[test]
fn others() {
    for name in OTHERS {
        proves(name);
    }
}
"#;
    // The program's name spelled apart, so the real check of this file does
    // not read the made-up tests as its own.
    let file = &file.replace("ECREC_PROGRAM", concat!("\"test", "_ecrec\""));
    assert_eq!(
        tests_running_test_ecrec_unlocked(file),
        vec![
            "by_name_unlocked:27".to_string(),
            "by_list_unlocked:34".to_string(),
            "by_helper_unlocked:41".to_string(),
            "by_a_listing_helper_unlocked:46".to_string(),
        ]
    );
    let unlocked = file.replacen(
        "fn by_name_locked() {\n    let _ecrec = crate::tables::trace_builder::ecrec_forge_free();\n",
        "fn by_name_locked() {\n",
        1,
    );
    assert_ne!(&unlocked, file, "the mutant moves the file");
    assert!(
        tests_running_test_ecrec_unlocked(&unlocked).contains(&"by_name_locked:53".to_string()),
        "{:?}",
        tests_running_test_ecrec_unlocked(&unlocked)
    );
}

/// The private input of the page-run leaves: two pages' worth.
fn two_pages_of_input() -> Vec<u8> {
    (0..(crate::tables::page::DEFAULT_PAGE_SIZE as u32 + 300))
        .map(|i| (i * 7 + 3) as u8)
        .collect()
}

/// ★ Every leaf of a word block whose pages are cut into blocks executes over
/// its base proof and the leaves close the bus: `page_runs` (runs of zero
/// pages from pages 64 and 81, two private-input pages) at runs of 2 and 16
/// pages, each plan's page tables the rule's cut with zero and private blocks
/// among them, and the two plans claiming two blocks (their ids differ).
#[test]
#[ignore = "proves word-format blocks with page runs and executes their leaves; box tier"]
fn word_block_leaves_over_page_blocks_execute_and_close_the_bus() {
    use crate::tables::page_w::{self, PageTableKind};
    let elf = asm_elf_bytes("page_runs");
    let input = two_pages_of_input();
    let mut ids = Vec::new();
    for run_log2 in [1u8, 4] {
        let format = words_format().with_page_run(run_log2);
        let proof = prove_words(&elf, &input, &format);
        let plan = plan_over(&elf, &proof, &format);
        assert_eq!(
            plan.frame.page_tables,
            page_w::page_tables(&plan.frame.page_configs, run_log2).expect("cut")
        );
        for kind in [PageTableKind::Zero, PageTableKind::Private] {
            assert!(
                plan.frame
                    .page_tables
                    .iter()
                    .any(|t| t.kind == kind && t.pages() > 1),
                "at 2^{run_log2}: a {kind:?} block"
            );
        }
        let name = format!("page runs 2^{run_log2}");
        let words = run_leaves(&plan, &proof, LeafChecks::ALL)
            .unwrap_or_else(|e| panic!("{name}: an honest leaf executes: {e}"));
        assert_leaves_claim_the_block(&name, &plan, &proof, &words);
        ids.push(*plan.id());
        println!(
            "WORD BLOCK LEAVES {name}: {} groups · {} leaves · {} page tables",
            plan.num_groups(),
            plan.partition().num_leaves(),
            plan.frame.page_tables.len()
        );
    }
    assert_ne!(ids[0], ids[1], "two cuts, two blocks");
}

/// The last row of page table `page` no access touched (final timestamp 0),
/// not its last row: a zero block's timestamp is its fourth column.
fn untouched_row(traces: &crate::tables::trace_builder::Traces, page: usize) -> usize {
    use crate::tables::page_w::{cols as pw, zero_cols as zw};
    let t = &traces.pages[page];
    let ts = if t.main_table.width == zw::NUM_COLUMNS {
        zw::TIMESTAMP
    } else {
        pw::TIMESTAMP
    };
    (1..t.num_rows() - 1)
        .rev()
        .find(|&r| t.get_main(r, ts).canonical_u64() == 0)
        .expect("an untouched word")
}

/// ★ On real proofs at runs of 16 pages: a zero block's and a private
/// block's untouched row's `OFFSET` moved (a key minted twice), proved by a
/// forger (the host verifier refuses each): a leaf refuses it, by the ramp at
/// the block's height. Control: the page leg off (and the count check), every
/// leaf executes and the shares cancel, so the page leg is what refuses.
#[test]
#[ignore = "proves forged word-format blocks with page runs and executes their leaves; box tier"]
fn a_word_block_leaf_refuses_a_forged_block_offset() {
    use crate::tables::page_w::{self, PageTableKind};
    let format = words_format().with_page_run(4);
    let elf = asm_elf_bytes("page_runs");
    let input = two_pages_of_input();
    let honest = word_build(&elf, &format, &input);
    let tables = page_w::page_tables(&honest.page_configs, 4).expect("cut");
    let mut wrong = Vec::new();
    for kind in [PageTableKind::Zero, PageTableKind::Private] {
        let page = tables
            .iter()
            .position(|t| t.kind == kind && t.pages() > 1)
            .expect("a block of the class");
        let mut forged = word_build(&elf, &format, &input);
        let row = untouched_row(&forged, page);
        edit_page(&mut forged, page, row, "offset");
        let proof = prove_forged(&elf, &mut forged, &format);
        assert!(
            !matches!(
                verify_block_whir(&proof, &elf, &test_opts(), &format),
                Ok(true)
            ),
            "{kind:?}: the host verifier refuses it"
        );
        let plan = plan_over(&elf, &proof, &format);
        if run_leaves(&plan, &proof, LeafChecks::ALL).is_ok() {
            wrong.push(format!("{kind:?} offset: every leaf executes"));
        }
        let off = under(&[Fault::NoPageLeg, Fault::NoCountCheck], || {
            run_leaves(&plan, &proof, LeafChecks::ALL)
        });
        if !off
            .as_ref()
            .is_ok_and(|w| share_sum(&plan, w) == FEE::zero())
        {
            wrong.push(format!("{kind:?} offset, page leg off: {:?}", off.err()));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

fn pinned_statement_at(page_run_log2: u8, runtime_pages: usize) -> OwnedBlockStatement {
    let elf: &[u8] = include_bytes!("testdata/poc_rodata_commit.elf");
    let format = BlockFormat::pinned().with_page_run(page_run_log2);
    let opts = crate::lfm::proof::block_base_options_under(&format.zf);
    mix_statement(elf, &opts, &format, SMALL_WORDS, runtime_pages, 2)
}

/// The verifier's plan of `owned` under the pinned named choices, the word
/// memory format and `page_run_log2`.
fn verifier_plan_at(
    owned: &OwnedBlockStatement,
    page_run_log2: u8,
) -> Result<WhirBlockPlan, String> {
    let elf: &[u8] = include_bytes!("testdata/poc_rodata_commit.elf");
    let pinned = BlockFormat::pinned();
    let presets = super::verifier_presets_at(
        pinned.group,
        crate::zf_format::WhirBlowup::Two,
        pinned.zf.whir_leaves,
        pinned.zf.whir_trees,
        pinned.leaf_query,
        multilinear::whir_chain::GkrPack::PRODUCTION,
        page_run_log2,
    )?;
    assert_eq!(
        presets.format.page_run_log2, page_run_log2,
        "the presets' page run"
    );
    super::verifier_plan(elf, owned.view(), &presets)
}

/// ★ Every table of a plan with page blocks takes its route, and every leaf
/// emits: a zero block's and a private block's route checks `OFFSET` alone at
/// the block's height, a page of data's PAGE_W's five columns; the leaves
/// route every table of their groups ([`route_of`] on each).
#[test]
fn every_route_of_a_plan_with_page_blocks_is_held_and_its_leaves_emit() {
    use crate::tables::page_w::PageTableKind;
    let plan = verifier_plan_at(&pinned_statement_at(2, 8), 2).expect("the plan at runs of 4");
    let refs = plan.frame.airs.air_refs();
    let first = crate::block_whir::first_page_index(&plan.frame.airs).expect("the pages");
    for (i, table) in plan.frame.page_tables.iter().enumerate() {
        let t = first + i;
        let route = super::route_of(&plan, refs[t], t, first).expect("its route");
        let Route::Page(columns) = &route else {
            panic!("{}: not a page route", table.name())
        };
        let want = match table.kind {
            PageTableKind::Page => {
                crate::tables::page_w::num_preprocessed_cols(&plan.frame.page_configs[table.first])
            }
            PageTableKind::Zero | PageTableKind::Private => 1,
        };
        assert_eq!(columns.len(), want, "{}", table.name());
        assert!(
            columns.iter().all(|c| c.len() == table.rows()),
            "{}: its columns at its height",
            table.name()
        );
    }
    for (t, air) in refs.iter().enumerate() {
        super::route_of(&plan, *air, t, first)
            .unwrap_or_else(|e| panic!("table {t} ({}): {e}", air.name()));
    }
    emit_leaves(&plan).expect("every leaf emits");
}

/// ★ The derive-time static receiver check is the plan's own — with the frame's AIR set holding a
/// LOCAL_BYTES whose `LocalAreBytes` receiver reads a committed column (its
/// own `MU_AND`), the plan refuses to derive, naming the check; with the
/// check switched off (the leaf's `NoReceiverCheck`) the same statement
/// derives. Pins the CALL in `derive_under`, which the unit test of the
/// function alone does not.
#[test]
fn the_plan_refuses_a_dynamic_local_receiver_in_its_air_set() {
    use super::local_faults::{self, Fault as LocalFault};
    use crate::tables::local_bytes::{self, cols};
    use crate::tables::types::BusId;
    use stark::lookup::{BusInteraction, BusValue, Multiplicity, Packing};
    let elf: &[u8] = include_bytes!("testdata/poc_rodata_commit.elf");
    let format = BlockFormat {
        keccak_rnd: crate::tables::keccak_rnd::KeccakRndForm::LeanLocal,
        ..word_test_format()
    };
    let opts = super::super::proof::block_base_options_under(&format.zf);
    let keccak: &[(usize, usize)] = &[(1 << 8, 1)];
    let rnd: &[(usize, usize)] = &[(1 << 8, 1)];
    let mut mix: Vec<(&str, &[(usize, usize)])> = SMALL_WORDS.to_vec();
    mix.push((crate::tables::keccak_w::NAME, keccak));
    mix.push(("KECCAK_RND", rnd));
    let owned = mix_statement(elf, &opts, &format, &mix, 2, 0);
    let groups = owned.groups.len();
    let direct = |column: usize| BusValue::Packed {
        start_column: column,
        packing: Packing::Direct,
    };
    let mut interactions = local_bytes::bus_interactions();
    interactions[0] = BusInteraction::receiver(
        BusId::LocalAreBytes,
        Multiplicity::Column(cols::MU_ARE_BYTES),
        vec![direct(cols::X), direct(cols::MU_AND)],
    );
    let derive =
        || WhirBlockPlan::derive(elf, &opts, &format, owned.view(), Some(groups)).map(|_| ());
    assert_eq!(derive(), Ok(()), "the honest LOCAL_BYTES derives");
    crate::LOCAL_BYTES_INTERACTIONS_FOR_TEST.with(|c| *c.borrow_mut() = Some(interactions));
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        (
            derive(),
            local_faults::with(LocalFault::NoReceiverCheck, derive),
        )
    }));
    crate::LOCAL_BYTES_INTERACTIONS_FOR_TEST.with(|c| *c.borrow_mut() = None);
    let (refused, control) = outcome.unwrap_or_else(|panic| std::panic::resume_unwind(panic));
    println!("LOCAL DYNAMIC RECEIVER: {refused:?} · control {control:?}");
    assert!(
        refused
            .as_ref()
            .is_err_and(|e| e.contains("LocalReceiverNotFixed")),
        "the plan refuses a dynamic local receiver: {refused:?}"
    );
    assert_eq!(control, Ok(()), "with the check off the plan derives");
}

/// The default verifier's level-1 plan over the pinned program's statement
/// ([`the_default_blocks_level_1_program_with_the_word_chips_is_pinned`]):
/// every word chip, a local group, two zero pages and a private page.
pub(crate) fn default_level_1_fixture_plan() -> WhirBlockPlan {
    let (elf, owned) = default_level_1_fixture_statement();
    let format = crate::block_whir::BlockFormat::DEFAULT;
    super::super::levels::verifier_level_plan(
        elf,
        &format,
        owned.view(),
        super::super::merkle_cap::CapMux::Packed,
    )
    .expect("the default verifier's plan derives from the hand-built statement")
}

/// The default verifier's level-1 plan over a second statement: the small
/// word block's tables alone (no word chip, no local group of the word
/// chips), two zero pages and a private page.
pub(crate) fn small_words_default_plan() -> WhirBlockPlan {
    let (elf, owned) = small_words_default_statement();
    let format = crate::block_whir::BlockFormat::DEFAULT;
    super::super::levels::verifier_level_plan(
        elf,
        &format,
        owned.view(),
        super::super::merkle_cap::CapMux::Packed,
    )
    .expect("the default verifier's plan derives from the small word statement")
}

/// The default verifier's level-1 plan over a block of several groups:
/// the small word block's tables with four CPU tables, each a group of its
/// own.
pub(crate) fn several_groups_default_plan() -> WhirBlockPlan {
    let (elf, owned) = several_groups_default_statement();
    let format = crate::block_whir::BlockFormat::DEFAULT;
    super::super::levels::verifier_level_plan(
        elf,
        &format,
        owned.view(),
        super::super::merkle_cap::CapMux::Packed,
    )
    .expect("the default verifier's plan derives from the several-group statement")
}

/// [`small_words_default_plan`]'s ELF and statement (two CPU tables of one height).
pub(crate) fn small_words_default_statement() -> (&'static [u8], OwnedBlockStatement) {
    let elf: &'static [u8] = include_bytes!("testdata/poc_rodata_commit.elf");
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let opts = super::super::proof::block_base_options_under(&format.zf);
    (elf, mix_statement(elf, &opts, &format, SMALL_WORDS, 2, 1))
}

/// [`several_groups_default_plan`]'s ELF and statement (four CPU tables of one height, each a
/// group of its own).
pub(crate) fn several_groups_default_statement() -> (&'static [u8], OwnedBlockStatement) {
    let elf: &'static [u8] = include_bytes!("testdata/poc_rodata_commit.elf");
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let opts = super::super::proof::block_base_options_under(&format.zf);
    let mut mix: Vec<(&str, &[(usize, usize)])> = SMALL_WORDS.to_vec();
    let cpus: &[(usize, usize)] = &[(1 << 12, 4)];
    mix.retain(|(family, _)| *family != "CPU");
    mix.push(("CPU", cpus));
    // Each CPU table a group of its own.
    (
        elf,
        mix_statement_split(elf, &opts, &format, &mix, 2, 1, Some("CPU"), &[]),
    )
}

/// A small statement route-2 admission takes under the governed DEFAULT verifier: the small word
/// block's tables with `cpus` CPU tables at 2^12, every table that is not a page or fixed table in
/// one F group (heights non-increasing) or, with `cpu_alone`, each CPU table an F group of its own
/// after it, and the page and fixed tables in the one P group, last.
pub(crate) fn route2_small_statement(
    cpus: usize,
    cpu_alone: bool,
) -> (&'static [u8], OwnedBlockStatement) {
    use crate::block_whir::slot_plan::{class_of, kind_of};
    let elf: &'static [u8] = include_bytes!("testdata/poc_rodata_commit.elf");
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let opts = super::super::proof::block_base_options_under(&format.zf);
    let cpu_run = [(1usize << 12, cpus)];
    let mut mix: Vec<(&str, &[(usize, usize)])> = SMALL_WORDS.to_vec();
    mix.retain(|(family, _)| *family != "CPU");
    mix.push(("CPU", &cpu_run[..]));
    let ranges = vec![crate::RuntimePageRange {
        base: RUNTIME_PAGE_BASE,
        count: 2,
    }];
    let st =
        mix_statement_with_groups(elf, &opts, &format, &mix, ranges, 1, &[], |airs, shapes| {
            let refs = airs.air_refs();
            let kind = |i: usize| kind_of(refs[i].name());
            let page = |i: usize| class_of(&[(kind(i), shapes[i].1)], 1) == Some('P');
            let alone = |i: usize| cpu_alone && kind(i) == "CPU";
            let mut rest: Vec<usize> = (0..refs.len()).filter(|&i| !page(i) && !alone(i)).collect();
            rest.sort_by_key(|&i| std::cmp::Reverse(shapes[i].1));
            let mut groups: Vec<Vec<u32>> = vec![rest.iter().map(|&i| i as u32).collect()];
            groups.extend(
                (0..refs.len())
                    .filter(|&i| alone(i))
                    .map(|i| vec![i as u32]),
            );
            let mut pages: Vec<usize> = (0..refs.len()).filter(|&i| page(i)).collect();
            pages.sort_by_key(|&i| std::cmp::Reverse(shapes[i].1));
            groups.push(pages.iter().map(|&i| i as u32).collect());
            groups
        });
    (elf, st)
}

/// [`default_level_1_fixture_plan`]'s ELF and statement.
pub(crate) fn default_level_1_fixture_statement() -> (&'static [u8], OwnedBlockStatement) {
    level_1_fixture_statement_under(&crate::block_whir::BlockFormat::DEFAULT)
}

/// The level-1 fixture's format outside route-2 admission ([`crate::block_whir::slot_plan::route2_governs`]
/// is false at three polynomials a group): the hand-built statement's groups are no slot classes,
/// so a governed verifier refuses it. Level 1 still takes route 2's keyed cuts, split remainders
/// and lean tail ([`super::super::levels::level_cuts`], [`super::super::levels::level_lean_tail`]).
pub(crate) const UNGOVERNED_FIXTURE_FORMAT: crate::block_whir::BlockFormat =
    crate::block_whir::BlockFormat {
        group_polys: 3,
        ..crate::block_whir::BlockFormat::DEFAULT
    };

/// The level-1 fixture's ELF and statement under [`UNGOVERNED_FIXTURE_FORMAT`].
pub(crate) fn level_1_fixture_statement_ungoverned() -> (&'static [u8], OwnedBlockStatement) {
    level_1_fixture_statement_under(&UNGOVERNED_FIXTURE_FORMAT)
}

/// The default verifier's level-1 plan over the level-1 fixture's statement under
/// [`UNGOVERNED_FIXTURE_FORMAT`] (the pieces tests' plan).
pub(crate) fn level_1_fixture_plan_ungoverned() -> WhirBlockPlan {
    let format = UNGOVERNED_FIXTURE_FORMAT;
    assert!(!crate::block_whir::slot_plan::route2_governs(&format));
    let (elf, owned) = level_1_fixture_statement_under(&format);
    super::super::levels::verifier_level_plan(
        elf,
        &format,
        owned.view(),
        super::super::merkle_cap::CapMux::Packed,
    )
    .expect("the verifier's plan derives from the hand-built statement, ungoverned")
}

fn level_1_fixture_statement_under(
    format: &crate::block_whir::BlockFormat,
) -> (&'static [u8], OwnedBlockStatement) {
    let elf: &'static [u8] = include_bytes!("testdata/poc_rodata_commit.elf");
    let format = *format;
    let opts = super::super::proof::block_base_options_under(&format.zf);
    let one: &[(usize, usize)] = &[(1 << 4, 1)];
    let rnd: &[(usize, usize)] = &[(1 << 8, 1)];
    let ecdas: &[(usize, usize)] = &[(1 << 9, 1)];
    let mut mix: Vec<(&str, &[(usize, usize)])> = SMALL_WORDS.to_vec();
    mix.push((crate::tables::keccak_w::NAME, one));
    mix.push(("KECCAK_RND", rnd));
    mix.push((crate::tables::ecrec_w::NAME, one));
    mix.push(("ECDAS", ecdas));
    (elf, mix_statement(elf, &opts, &format, &mix, 2, 1))
}

/// A resident verifier derives the same roots as a fresh host commitment,
/// across several table mixes and with real ELF pages in the opening.
#[test]
fn kept_prepared_roots_are_taken_only_for_the_same_stack() {
    use super::{KEEP_ROOTS_FOR_TEST, KEPT_STACKS_FOR_TEST, kept_roots_for_test};
    use crate::block_whir::{
        DENSE_PAGES_FORCED, commit_groups_on_host, group_stacks, prepared_tables,
    };
    use crate::tables::page_w::OFFSET_COLUMNS_BUILT;

    let format = BlockFormat::DEFAULT;
    let (elf, _) = default_level_1_fixture_statement();
    DENSE_PAGES_FORCED.with(|c| c.set(true));
    KEEP_ROOTS_FOR_TEST.with(|c| c.set(true));
    assert_eq!(kept_roots_for_test(), 0);
    for build in [
        default_level_1_fixture_plan,
        small_words_default_plan,
        several_groups_default_plan,
    ] {
        let kept_before = kept_roots_for_test();
        let mut first = build();
        assert_eq!(
            kept_roots_for_test(),
            kept_before,
            "derived roots stay pending"
        );
        let columns = prepared_tables(&first.frame.airs, &first.frame.page_configs, &format)
            .expect("the prepared columns");
        assert!(
            columns
                .iter()
                .any(|(table, _)| first.frame.airs.air_refs()[*table].name() != "DECODE"),
            "the fixture has dense prepared pages"
        );
        let groups: Vec<Vec<u32>> = first
            .groups
            .iter()
            .map(|group| group.iter().map(|&table| table as u32).collect())
            .collect();
        let stacks = group_stacks(columns, &groups).expect("the prepared stacks");
        let fresh = commit_groups_on_host(stacks, &first.frame.config).expect("fresh roots");
        assert!(!fresh.is_empty() && fresh.len() <= KEPT_STACKS_FOR_TEST);
        let roots = |plan: &WhirBlockPlan| -> Vec<_> {
            plan.prepared
                .iter()
                .map(|p| (p.group, p.roots.clone()))
                .collect()
        };
        let fresh: Vec<_> = fresh.into_iter().map(|p| (p.group, p.roots)).collect();
        assert_eq!(roots(&first), fresh);
        first.keep_verified_roots();
        assert!(kept_roots_for_test() >= fresh.len());
        let offsets = OFFSET_COLUMNS_BUILT.with(std::cell::Cell::get);
        let warm = build();
        assert_eq!(
            OFFSET_COLUMNS_BUILT.with(std::cell::Cell::get),
            offsets,
            "a hit builds no prepared page columns"
        );
        assert_eq!(roots(&warm), fresh);
        assert_eq!(
            warm.recent_roots.len(),
            fresh.len(),
            "all roots were reused"
        );
        assert!(warm.pending_roots.lru.is_empty());
        assert!(super::with_kept_roots(|cache| cache
            .entries
            .lock()
            .unwrap()
            .lru
            .iter()
            .all(|entry| entry.elf.as_ref() == elf)));
    }
    KEEP_ROOTS_FOR_TEST.with(|c| c.set(false));
    DENSE_PAGES_FORCED.with(|c| c.set(false));
}

#[test]
fn kept_prepared_roots_miss_on_each_changed_input() {
    use std::borrow::Cow;
    use std::sync::Arc;

    use super::{KeptRoots, KeptRootsCache, StackInputs};
    use crate::block_whir::TableInput;

    let cache = KeptRootsCache::new(super::KEPT_BYTES);
    let elf: Arc<[u8]> = Arc::from(&b"program"[..]);
    let config = BlockFormat::DEFAULT.chain_config(&[]);
    let prefix = crate::tables::page_w::NUM_PREPROCESSED_COLS;
    let page = PageConfig::with_data(BASE, vec![0, 3, 5]);
    let page_input = |config| TableInput::Page {
        config: Cow::Owned(config),
        prefix,
    };
    let tables = vec![
        TableInput::Decode {
            prefix: crate::tables::decode::NUM_PRECOMPUTED_COLS,
        },
        page_input(page.clone()),
        page_input(PageConfig::with_data(
            BASE + crate::tables::page::DEFAULT_PAGE_SIZE as u64,
            vec![6, 7],
        )),
    ];
    let tag = crate::block_whir::block_format_tag(&BlockFormat::DEFAULT);
    let exact = StackInputs {
        tag: Cow::Borrowed(&tag),
        config,
        tables: tables.clone(),
    };
    let entry = Arc::new(KeptRoots {
        elf: elf.clone(),
        bytes: exact.bytes(&elf),
        inputs: exact.into_owned(),
        roots: vec![[7; 32]],
    });
    assert_eq!(entry.bytes, elf.len() + 5, "the ELF and both pages' bytes");
    cache.keep(&entry);
    let fresh_input = || StackInputs {
        tag: Cow::Borrowed(&tag),
        config,
        tables: tables.clone(),
    };
    let elf_copy = elf.to_vec();
    assert!(Arc::ptr_eq(
        &cache
            .find(&elf_copy, &fresh_input())
            .expect("equal bytes in another copy"),
        &entry,
    ));
    let misses = |name, change: fn(&mut StackInputs<'_>)| {
        let mut input = fresh_input();
        change(&mut input);
        assert!(
            cache.find(&elf, &input).is_none(),
            "changed {name} must miss"
        );
    };
    misses("one page byte", |input| {
        let TableInput::Page { config, .. } = &mut input.tables[1] else {
            unreachable!()
        };
        config.to_mut().init_values.as_mut().unwrap()[0] ^= 1;
    });
    misses("one page base", |input| {
        let TableInput::Page { config, .. } = &mut input.tables[1] else {
            unreachable!()
        };
        config.to_mut().page_base -= crate::tables::page::DEFAULT_PAGE_SIZE as u64;
    });
    misses("page set", |input| {
        input.tables.pop();
    });
    misses("group's table order", |input| input.tables.swap(1, 2));
    misses("format tag", |input| input.tag.to_mut()[0] ^= 1);
    misses("chain config", |input| input.config.num_queries += 1);
    misses("prefix", |input| {
        let TableInput::Decode { prefix } = &mut input.tables[0] else {
            unreachable!()
        };
        *prefix -= 1;
    });
    misses("private page flag", |input| {
        let TableInput::Page { config, .. } = &mut input.tables[1] else {
            unreachable!()
        };
        config.to_mut().is_private_input = true;
    });
    assert!(
        cache.find(b"prograM", &fresh_input()).is_none(),
        "changed ELF byte must miss"
    );
}

#[test]
fn kept_prepared_roots_ignore_an_invalid_proof() {
    use super::super::last_level::{
        LAST_FILE_MAGIC, LAST_FILE_VERSION_COMPRESSION, ProofCompression, TIGHT_WIRE_CODE,
        put_group_point_sets,
    };
    use super::{KEEP_ROOTS_FOR_TEST, kept_roots_for_test};

    let (elf, statement) = default_level_1_fixture_statement();
    let compression = ProofCompression::DEFAULT;
    let mut file = LAST_FILE_MAGIC.to_vec();
    file.extend_from_slice(&[
        LAST_FILE_VERSION_COMPRESSION,
        compression.code(),
        TIGHT_WIRE_CODE,
    ]);
    put_group_point_sets(&mut file, &[Vec::new()]).expect("an empty point set");

    KEEP_ROOTS_FOR_TEST.with(|c| c.set(true));
    let refused = super::super::levels::verify_blake3_block_compression(
        elf,
        statement.view(),
        &file,
        compression,
    )
    .expect_err("the verifier refuses the empty point set after deriving the plan");
    KEEP_ROOTS_FOR_TEST.with(|c| c.set(false));
    assert!(refused.contains("point"), "{refused}");
    assert_eq!(kept_roots_for_test(), 0, "refusal leaves the cache empty");
}

fn kept_entry(value: u8, len: usize) -> std::sync::Arc<super::KeptRoots> {
    let inputs = super::StackInputs {
        tag: std::borrow::Cow::Borrowed(b"tag"),
        config: BlockFormat::DEFAULT.chain_config(&[]),
        tables: vec![crate::block_whir::TableInput::Decode { prefix: 5 }],
    };
    let elf = std::sync::Arc::from(vec![value; len]);
    std::sync::Arc::new(super::KeptRoots {
        bytes: inputs.bytes(&elf),
        inputs,
        elf,
        roots: vec![[value; 32]],
    })
}

#[test]
fn kept_prepared_roots_refresh_a_hot_entry_during_churn() {
    let cache = super::KeptRootsCache::new(2);
    let hot = kept_entry(1, 1);
    let first_cold = kept_entry(2, 1);
    cache.keep(&hot);
    cache.keep(&first_cold);
    let find = |entry: &super::KeptRoots| cache.find(&entry.elf, &entry.inputs);
    for value in 3..10 {
        let hit = find(&hot).expect("the hot entry survived");
        cache.refresh(&hit);
        cache.keep(&kept_entry(value, 1));
    }
    assert!(find(&hot).is_some());
    assert!(find(&first_cold).is_none());
}

#[test]
fn kept_prepared_roots_skip_an_oversized_stack_before_eviction() {
    let cache = super::KeptRootsCache::new(1);
    let resident = kept_entry(1, 1);
    let oversized = kept_entry(2, 2);
    cache.keep(&resident);
    cache.keep(&oversized);
    // A second cold miss can offer an already admitted stack.
    cache.keep(&kept_entry(1, 1));
    let kept = cache.entries.lock().expect("the kept roots");
    assert_eq!(kept.bytes, resident.bytes);
    assert_eq!(kept.lru.len(), 1);
    assert!(std::sync::Arc::ptr_eq(&kept.lru[0], &resident));
}

/// `verify --time`'s census of level 1: the emitter marks its front and
/// each group, in order, inside the program, and the census reports every
/// part.
#[test]
fn the_census_cuts_level_1_at_its_front_and_each_group() {
    use super::super::verify_stamps;
    let plan = default_level_1_fixture_plan();
    let ((program, ends), _, lines) = verify_stamps::record_with_census(|| {
        let _ = verify_stamps::take_part_ends();
        let program = plan.closed_block_program().expect("the level-1 program");
        let ends = verify_stamps::take_part_ends();
        // Marked again for the census itself, which takes the marks.
        for &end in &ends {
            verify_stamps::mark_part_end(end);
        }
        verify_stamps::census_program(1, &program);
        (program, ends)
    });
    assert_eq!(
        ends.len(),
        plan.num_groups() + 1,
        "the front, then each group"
    );
    assert!(
        ends.windows(2).all(|w| w[0] < w[1]) && ends.last() < Some(&program.instrs.len()),
        "the marks run inside the program, in order: {ends:?}"
    );
    let parts = lines
        .iter()
        .find(|l| l.starts_with("level 1 parts:"))
        .expect("a parts line");
    assert!(
        parts.contains(&format!(" {} groups,", plan.num_groups())),
        "{parts}"
    );
    let group_lines = lines
        .iter()
        .filter(|l| l.starts_with("level 1 groups"))
        .count();
    assert_eq!(group_lines, plan.num_groups().div_ceil(8));
    for line in &lines {
        println!("VERIFY CENSUS: {line}");
    }
    // Unarmed, nothing is marked and nothing is kept.
    let _ = plan.closed_block_program().expect("the level-1 program");
    assert!(verify_stamps::take_part_ends().is_empty());
}

/// ★ The default block's level-1 program with the word chips, pinned: the
/// format the CLI's default block names (`levels::blake3_block_format`: the
/// 7-round BLAKE3 base under the round form, word memory, the two-layer
/// ladder, local lookups) over a hand-built word statement holding one
/// KECCAK_W, one KECCAK_RND (its group closed by a LOCAL_BYTES table), one
/// ECREC_W and one ECDAS table beside the word families; the plan the default
/// verifier derives (`levels::verifier_level_plan`, prepared roots on the
/// host, the packed cap check), its closed level-1 program by digest. A change
/// to one of those chips' constraints or bus interactions, or to how the
/// program checks them, moves it. Not blind: every local fault, and the page
/// leg taken out, move it. The digest is the build's posture's (its query
/// counts): one for the production binary, one for the `test-security` one.
#[test]
fn the_default_blocks_level_1_program_with_the_word_chips_is_pinned() {
    use super::local_faults::{self, Fault as LocalFault};
    let elf: &[u8] = include_bytes!("testdata/poc_rodata_commit.elf");
    let format = crate::block_whir::BlockFormat::DEFAULT;
    assert!(format.local_lookups(), "the default argues local lookups");
    let opts = super::super::proof::block_base_options_under(&format.zf);
    let one: &[(usize, usize)] = &[(1 << 4, 1)];
    let rnd: &[(usize, usize)] = &[(1 << 8, 1)];
    let ecdas: &[(usize, usize)] = &[(1 << 9, 1)];
    let mut mix: Vec<(&str, &[(usize, usize)])> = SMALL_WORDS.to_vec();
    mix.push((crate::tables::keccak_w::NAME, one));
    mix.push(("KECCAK_RND", rnd));
    mix.push((crate::tables::ecrec_w::NAME, one));
    mix.push(("ECDAS", ecdas));
    let owned = mix_statement(elf, &opts, &format, &mix, 2, 1);
    let c = &owned.table_counts;
    assert!(
        c.keccak == 1 && c.keccak_rnd == 1 && c.ecrec == 1 && c.ecdas == 1,
        "one table of each word chip: {c:?}"
    );
    let plan = super::super::levels::verifier_level_plan(
        elf,
        &format,
        owned.view(),
        super::super::merkle_cap::CapMux::Packed,
    )
    .expect("the default verifier's plan derives from the hand-built statement");
    assert!(
        (0..plan.num_groups()).any(|g| plan.local_classes(g).is_some()),
        "the plan argues a local group"
    );
    let names: Vec<String> = plan
        .frame
        .airs
        .air_refs()
        .iter()
        .map(|a| a.name().to_string())
        .collect();
    for chip in [
        crate::tables::keccak_w::NAME,
        "KECCAK_RND",
        crate::tables::ecrec_w::NAME,
        "ECDAS",
        "LOCAL_BYTES",
    ] {
        assert!(
            names.iter().any(|n| n.split('[').next() == Some(chip)),
            "the plan's tables hold {chip}: {names:?}"
        );
    }
    let program = || {
        super::super::whir_chain_tests::program_digest(
            &plan
                .closed_block_program()
                .expect("the level-1 program emits"),
        )
    };
    let honest = program();
    println!(
        "DEFAULT LEVEL 1 PIN ({}): {} tables, {} groups, id {:02x?}, digest {honest}",
        crate::security_posture::name(),
        names.len(),
        owned.groups.len(),
        &plan.id()[..8]
    );
    // Re-bless with two builds (production and `test-security`) when the
    // program changes on purpose.
    // Last moved by the CPU's JAL/JALR link binding and its `word_instr·ALU` (constraints 38-40)
    // and CPU32's `(1 − μ)·ALU` (its constraint 32), both builds. Both builds' pins of this and
    // the five statement tests below last moved by route 2's level 1.
    const PIN_PRODUCTION: &str = "a7328d70cf5ff28d12851d97b657817def2e946adec58f2fec1592e6038c8b66";
    const PIN_TEST: &str = "475a36f4c3d4c633de1bdc2a3349996c49d570e4704d5c13e96de5c5bd1d308c";
    let pin = if crate::security_posture::TEST_POSTURE {
        PIN_TEST
    } else {
        PIN_PRODUCTION
    };
    assert_eq!(honest, pin, "the default level-1 program's digest");
    for fault in [
        LocalFault::NoLocalBalance,
        LocalFault::NoLocalBytesRoute,
        LocalFault::NoLocalRoots,
        LocalFault::NoLocalAnswers,
        LocalFault::NoLocalDigests,
        LocalFault::LocalDrawsFirst,
        LocalFault::NoLocalState,
        LocalFault::LocalStateLast,
        LocalFault::TodaysWeights,
        LocalFault::LocalBytesXorAsOr,
    ] {
        assert_ne!(
            local_faults::with(fault, program),
            honest,
            "{fault:?}: the default level-1 program's digest moves"
        );
    }
    let moved = route_faults::with(Fault::NoPageLeg, || {
        route_faults::with(Fault::NoCountCheck, program)
    });
    assert_ne!(moved, honest, "the pin sees the page leg");
}

/// ★ The default block's level-1 program over a statement that states the
/// four SHA-256 call-table kinds, pinned: the default format
/// (`levels::blake3_block_format`) over the small word statement with one
/// SHA256, one SHA256_ROUND, one SHA256_SCHEDULE and the SHA256_K table at
/// one call's heights (`call_tables::sha256_tables(1)`), its plan the default
/// verifier's (`levels::verifier_level_plan`), its closed level-1 program by
/// digest. A change to a SHA-256 table's constraints or bus interactions, or
/// to how the program checks them, moves it (the default pin's statement
/// states no call table and cannot see them). Not blind to the tables: the
/// same statement without them digests otherwise. The digest is the build's
/// posture's: one for the production binary, one for the `test-security`
/// one.
#[test]
fn the_default_blocks_level_1_program_with_the_sha256_tables_is_pinned() {
    use crate::call_tables::{CallTable, sha256_tables};
    let elf: &[u8] = include_bytes!("testdata/poc_rodata_commit.elf");
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let opts = super::super::proof::block_base_options_under(&format.zf);
    let calls = sha256_tables(1);
    assert_eq!(
        calls,
        vec![
            (CallTable::Sha256, 1),
            (CallTable::Sha256Round, 1),
            (CallTable::Sha256Schedule, 1),
            (CallTable::Sha256K, 1),
        ],
        "one call's SHA-256 tables"
    );
    // One call's heights: the core's four rows, the round's 64, the
    // schedule's 48 padded to 64, the constants' 64.
    let core: &[(usize, usize)] = &[(1 << 2, 1)];
    let sixty_four: &[(usize, usize)] = &[(1 << 6, 1)];
    let mut mix: Vec<(&str, &[(usize, usize)])> = SMALL_WORDS.to_vec();
    mix.push((CallTable::Sha256.name(), core));
    mix.push((CallTable::Sha256Round.name(), sixty_four));
    mix.push((CallTable::Sha256Schedule.name(), sixty_four));
    mix.push((CallTable::Sha256K.name(), sixty_four));
    let digest_of = |calls: &[(CallTable, usize)], mix: &[(&str, &[(usize, usize)])]| {
        let owned = mix_statement_split(elf, &opts, &format, mix, 2, 1, None, calls);
        let plan = super::super::levels::verifier_level_plan(
            elf,
            &format,
            owned.view(),
            super::super::merkle_cap::CapMux::Packed,
        )
        .expect("the default verifier's plan derives from the hand-built statement");
        let names: Vec<String> = plan
            .frame
            .airs
            .air_refs()
            .iter()
            .map(|a| a.name().to_string())
            .collect();
        let digest = super::super::whir_chain_tests::program_digest(
            &plan
                .closed_block_program()
                .expect("the level-1 program emits"),
        );
        (owned, names, digest, *plan.id())
    };
    let (owned, names, honest, id) = digest_of(&calls, &mix);
    assert_eq!(
        owned.call_tables,
        vec![[1, 1], [2, 1], [3, 1], [4, 1]],
        "the statement states the four kinds"
    );
    for kind in calls.iter().map(|&(kind, _)| kind) {
        let want = format!("{}[0]", kind.name());
        assert!(
            names.contains(&want),
            "the plan's tables hold {want}: {names:?}"
        );
    }
    println!(
        "SHA-256 LEVEL 1 PIN ({}): {} tables, {} groups, id {:02x?}, digest {honest}",
        crate::security_posture::name(),
        names.len(),
        owned.groups.len(),
        &id[..8]
    );
    // Re-bless with two builds (production and `test-security`) when the
    // program changes on purpose.
    const PIN_PRODUCTION: &str = "97287716dbaba609ae7dce5e39e6950685338ea25c209cc5a95997b325afa298";
    const PIN_TEST: &str = "bfe899139aae35ecffe05e71a958ff12c4123ed0d4bab5d99da315ec1b51588f";
    let pin = if crate::security_posture::TEST_POSTURE {
        PIN_TEST
    } else {
        PIN_PRODUCTION
    };
    assert_eq!(
        honest, pin,
        "the SHA-256 statement's level-1 program's digest"
    );
    let (_, _, without, _) = digest_of(&[], SMALL_WORDS);
    assert_ne!(without, honest, "the pin sees the SHA-256 tables");
    // A SHA-256 constraint taken out (the schedule's `(1 − MU)·AMOUNT`)
    // moves the digest: the pin reads the tables' constraints, not only
    // their presence.
    let (_, _, dropped, _) =
        crate::tables::sha256_schedule::amount_rule_fault::with(|| digest_of(&calls, &mix));
    assert_ne!(
        dropped, honest,
        "the schedule's amount rule taken out moves the level-1 digest"
    );
    assert_eq!(
        digest_of(&calls, &mix).2,
        honest,
        "the switch is off again: the honest digest"
    );
}

/// ★ The default block's level-1 program over a statement that states the
/// three arithmetic call-table kinds (ARITH256, ARITH256_WIDE and
/// ARITH256_DIV, kinds 5, 6 and 13), pinned as
/// [`the_default_blocks_level_1_program_with_the_sha256_tables_is_pinned`]
/// pins SHA-256's: one table of each at four rows over the small word
/// statement, the default verifier's plan, its closed level-1 program by
/// digest, one digest per posture. A change to an arithmetic table's
/// constraints or bus interactions, or to how the program checks them,
/// moves it; the same statement without them digests otherwise.
#[test]
fn the_default_blocks_level_1_program_with_the_arithmetic_tables_is_pinned() {
    use crate::call_tables::CallTable;
    let elf: &[u8] = include_bytes!("testdata/poc_rodata_commit.elf");
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let opts = super::super::proof::block_base_options_under(&format.zf);
    let calls = [
        (CallTable::Arith256, 1),
        (CallTable::Arith256Wide, 1),
        (CallTable::Arith256Div, 1),
    ];
    let four: &[(usize, usize)] = &[(1 << 2, 1)];
    let mut mix: Vec<(&str, &[(usize, usize)])> = SMALL_WORDS.to_vec();
    for (kind, _) in calls {
        mix.push((kind.name(), four));
    }
    let digest_of = |calls: &[(CallTable, usize)], mix: &[(&str, &[(usize, usize)])]| {
        let owned = mix_statement_split(elf, &opts, &format, mix, 2, 1, None, calls);
        let plan = super::super::levels::verifier_level_plan(
            elf,
            &format,
            owned.view(),
            super::super::merkle_cap::CapMux::Packed,
        )
        .expect("the default verifier's plan derives from the hand-built statement");
        let names: Vec<String> = plan
            .frame
            .airs
            .air_refs()
            .iter()
            .map(|a| a.name().to_string())
            .collect();
        let digest = super::super::whir_chain_tests::program_digest(
            &plan
                .closed_block_program()
                .expect("the level-1 program emits"),
        );
        (owned, names, digest, *plan.id())
    };
    let (owned, names, honest, id) = digest_of(&calls, &mix);
    assert_eq!(
        owned.call_tables,
        vec![[5, 1], [6, 1], [13, 1]],
        "the statement states the three kinds"
    );
    for (kind, _) in calls {
        let want = format!("{}[0]", kind.name());
        assert!(
            names.contains(&want),
            "the plan's tables hold {want}: {names:?}"
        );
    }
    println!(
        "ARITHMETIC LEVEL 1 PIN ({}): {} tables, {} groups, id {:02x?}, digest {honest}",
        crate::security_posture::name(),
        names.len(),
        owned.groups.len(),
        &id[..8]
    );
    // Re-bless with two builds (production and `test-security`) when the
    // program changes on purpose.
    const PIN_PRODUCTION: &str = "a2f6ecaace33d5119b1549500bd11c8975e4b8e34a82d21aad257bbf53384d42";
    const PIN_TEST: &str = "e34e30b027610dde19c104f4db408ab36f1bf1e2827f835e18db9096f304e1af";
    let pin = if crate::security_posture::TEST_POSTURE {
        PIN_TEST
    } else {
        PIN_PRODUCTION
    };
    assert_eq!(
        honest, pin,
        "the arithmetic statement's level-1 program's digest"
    );
    let (_, _, without, _) = digest_of(&[], SMALL_WORDS);
    assert_ne!(without, honest, "the pin sees the arithmetic tables");
}

/// ★ The default block's level-1 program over a statement that holds one
/// table of each field-call kind (FP381, FP2_381, FP254, FP2_254, ids 14 to
/// 17): the statement, the default verifier's plan, its closed level-1
/// program by digest, one digest per posture. A change to a field table's
/// constraints or bus interactions, or to how the program checks them,
/// moves it; the same statement without them digests otherwise.
#[test]
fn the_default_blocks_level_1_program_with_the_field_tables_is_pinned() {
    use crate::call_tables::CallTable;
    let elf: &[u8] = include_bytes!("testdata/poc_rodata_commit.elf");
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let opts = super::super::proof::block_base_options_under(&format.zf);
    let calls = [
        (CallTable::Fp381, 1),
        (CallTable::Fp2Bls381, 1),
        (CallTable::Fp254, 1),
        (CallTable::Fp2Bn254, 1),
    ];
    let four: &[(usize, usize)] = &[(1 << 2, 1)];
    let mut mix: Vec<(&str, &[(usize, usize)])> = SMALL_WORDS.to_vec();
    for (kind, _) in calls {
        mix.push((kind.name(), four));
    }
    let digest_of = |calls: &[(CallTable, usize)], mix: &[(&str, &[(usize, usize)])]| {
        let owned = mix_statement_split(elf, &opts, &format, mix, 2, 1, None, calls);
        let plan = super::super::levels::verifier_level_plan(
            elf,
            &format,
            owned.view(),
            super::super::merkle_cap::CapMux::Packed,
        )
        .expect("the default verifier's plan derives from the hand-built statement");
        let names: Vec<String> = plan
            .frame
            .airs
            .air_refs()
            .iter()
            .map(|a| a.name().to_string())
            .collect();
        let digest = super::super::whir_chain_tests::program_digest(
            &plan
                .closed_block_program()
                .expect("the level-1 program emits"),
        );
        (owned, names, digest, *plan.id())
    };
    let (owned, names, honest, id) = digest_of(&calls, &mix);
    assert_eq!(
        owned.call_tables,
        vec![[14, 1], [15, 1], [16, 1], [17, 1]],
        "the statement states the four kinds"
    );
    for (kind, _) in calls {
        let want = format!("{}[0]", kind.name());
        assert!(
            names.contains(&want),
            "the plan's tables hold {want}: {names:?}"
        );
    }
    println!(
        "FIELD LEVEL 1 PIN ({}): {} tables, {} groups, id {:02x?}, digest {honest}",
        crate::security_posture::name(),
        names.len(),
        owned.groups.len(),
        &id[..8]
    );
    // Re-bless with two builds (production and `test-security`) when the
    // program changes on purpose.
    const PIN_PRODUCTION: &str = "d5770ba8fb523a5be7e7f7685c8552a5ff18fd698fbb62cad60c33d42c6a285f";
    const PIN_TEST: &str = "cfdc808cac94c17ea27525c34fe70594cb2f8d1c3d8cac6d700c2597853d5c98";
    let pin = if crate::security_posture::TEST_POSTURE {
        PIN_TEST
    } else {
        PIN_PRODUCTION
    };
    assert_eq!(
        honest, pin,
        "the field statement's level-1 program's digest"
    );
    let (_, _, without, _) = digest_of(&[], SMALL_WORDS);
    assert_ne!(without, honest, "the pin sees the field tables");
}

/// The default block's level-1 program over a statement holding `calls` (one
/// table each, four rows), the small word tables beside them: the statement's
/// call tables, the plan's table names, the closed program's digest, the
/// plan's id ([`the_default_blocks_level_1_program_with_the_field_tables_is_pinned`]'s
/// derivation).
fn level_1_digest_with_calls(
    calls: &[(crate::call_tables::CallTable, usize)],
) -> (Vec<[u64; 2]>, Vec<String>, String, usize) {
    let elf: &[u8] = include_bytes!("testdata/poc_rodata_commit.elf");
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let opts = super::super::proof::block_base_options_under(&format.zf);
    let four: &[(usize, usize)] = &[(1 << 2, 1)];
    let mut mix: Vec<(&str, &[(usize, usize)])> = SMALL_WORDS.to_vec();
    for (kind, _) in calls {
        mix.push((kind.name(), four));
    }
    let owned = mix_statement_split(elf, &opts, &format, &mix, 2, 1, None, calls);
    let plan = super::super::levels::verifier_level_plan(
        elf,
        &format,
        owned.view(),
        super::super::merkle_cap::CapMux::Packed,
    )
    .expect("the default verifier's plan derives from the hand-built statement");
    let names: Vec<String> = plan
        .frame
        .airs
        .air_refs()
        .iter()
        .map(|a| a.name().to_string())
        .collect();
    let digest = super::super::whir_chain_tests::program_digest(
        &plan
            .closed_block_program()
            .expect("the level-1 program emits"),
    );
    (owned.call_tables.clone(), names, digest, owned.groups.len())
}

/// ★ The default block's level-1 program over a statement that holds one
/// table of each bn254 kind (ECDAS_BN254 and BN254, ids 7 and 8): the
/// statement, the default verifier's plan, its closed level-1 program by
/// digest, one digest per posture. A change to either table's constraints or
/// bus interactions, or to how the program checks them, moves it; the same
/// statement without them digests otherwise.
#[test]
fn the_default_blocks_level_1_program_with_the_bn254_tables_is_pinned() {
    use crate::call_tables::CallTable;
    let calls = [(CallTable::Bn254Steps, 1), (CallTable::Bn254, 1)];
    let (stated, names, honest, groups) = level_1_digest_with_calls(&calls);
    assert_eq!(
        stated,
        vec![[7, 1], [8, 1]],
        "the statement states both kinds"
    );
    for want in ["ECDAS_BN254[0]", "BN254[0]"] {
        assert!(
            names.iter().any(|n| n == want),
            "the plan's tables hold {want}: {names:?}"
        );
    }
    println!(
        "BN254 LEVEL 1 PIN ({}): {} tables, {groups} groups, digest {honest}",
        crate::security_posture::name(),
        names.len(),
    );
    // Re-bless with two builds (production and `test-security`) when the
    // program changes on purpose.
    const PIN_PRODUCTION: &str = "fa49579d53aec259ef416759836699070dda30e2083afaf3ddf17439235d84e4";
    const PIN_TEST: &str = "1a04908acefd595f01e32632d6bda7ff6939f677ac24b6dccee3635dd1382dfc";
    let pin = if crate::security_posture::TEST_POSTURE {
        PIN_TEST
    } else {
        PIN_PRODUCTION
    };
    assert_eq!(
        honest, pin,
        "the bn254 statement's level-1 program's digest"
    );
    let (_, _, without, _) = level_1_digest_with_calls(&[]);
    assert_ne!(without, honest, "the pin sees the bn254 tables");
}

/// ★ The same over a statement that holds the bn254 call table alone (a block
/// whose calls all have `k = 1`, which makes no step): one digest per posture,
/// apart from both kinds' and from none.
#[test]
fn the_default_blocks_level_1_program_with_the_bn254_call_table_alone_is_pinned() {
    use crate::call_tables::CallTable;
    let calls = [(CallTable::Bn254, 1)];
    let (stated, names, honest, groups) = level_1_digest_with_calls(&calls);
    assert_eq!(stated, vec![[8, 1]], "the statement states the calls alone");
    assert!(names.iter().any(|n| n == "BN254[0]"), "{names:?}");
    assert!(
        !names.iter().any(|n| n.starts_with("ECDAS_BN254[")),
        "no step table: {names:?}"
    );
    println!(
        "BN254 CALLS LEVEL 1 PIN ({}): {} tables, {groups} groups, digest {honest}",
        crate::security_posture::name(),
        names.len(),
    );
    const PIN_PRODUCTION: &str = "8b5e01f5f63804fdc9537b0879253492d5a4d253a3cc5e351b1c6db2066166c6";
    const PIN_TEST: &str = "82b87b3b434d68fe8ef1ac3c45db324cb25bee6ec90e0b4d8922b3ecbbb451cb";
    let pin = if crate::security_posture::TEST_POSTURE {
        PIN_TEST
    } else {
        PIN_PRODUCTION
    };
    assert_eq!(honest, pin, "the bn254 calls' level-1 program's digest");
    let (_, _, without, _) = level_1_digest_with_calls(&[]);
    assert_ne!(without, honest, "the pin sees the call table");
    let (_, _, both, _) =
        level_1_digest_with_calls(&[(CallTable::Bn254Steps, 1), (CallTable::Bn254, 1)]);
    assert_ne!(
        both, honest,
        "the pin tells the calls alone from both kinds"
    );
}

/// ★ The default block's level-1 program over a statement that holds the
/// JUMPDEST tables (ids 18 and 19: the call table at four rows, its step
/// table at its fixed `2^14`): the default verifier's plan routes the step
/// table's four verifier columns (`Route::JumpdestStep`, their closed form)
/// and the program emits,
/// apart from the call-free one; the same statement with the step table
/// stated at `2^13` rows is refused by name, not emitted.
#[test]
fn the_default_blocks_level_1_program_with_the_jumpdest_tables_emits() {
    use crate::call_tables::CallTable;
    let elf: &[u8] = include_bytes!("testdata/poc_rodata_commit.elf");
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let opts = super::super::proof::block_base_options_under(&format.zf);
    let calls = [(CallTable::Jumpdest, 1), (CallTable::JumpdestStep, 1)];
    let program = |step_vars: usize| {
        let four: &[(usize, usize)] = &[(1 << 2, 1)];
        let step: &[(usize, usize)] = &[(1 << step_vars, 1)];
        let mut mix: Vec<(&str, &[(usize, usize)])> = SMALL_WORDS.to_vec();
        mix.push((CallTable::Jumpdest.name(), four));
        mix.push((CallTable::JumpdestStep.name(), step));
        let owned = mix_statement_split(elf, &opts, &format, &mix, 2, 1, None, &calls);
        assert_eq!(owned.call_tables, vec![[18, 1], [19, 1]]);
        let plan = super::super::levels::verifier_level_plan(
            elf,
            &format,
            owned.view(),
            super::super::merkle_cap::CapMux::Packed,
        )
        .map_err(|e| format!("{e:?}"))?;
        plan.closed_block_program()
            .map(|p| super::super::whir_chain_tests::program_digest(&p))
    };
    let honest = program(14).expect("the level-1 program emits");
    let (_, _, without, _) = level_1_digest_with_calls(&[]);
    assert_ne!(without, honest, "the program sees the JUMPDEST tables");
    let why = program(13).expect_err("a short step table is refused");
    assert!(why.contains("JUMPDEST_STEP"), "{why}");
}

/// ★ THE STAGE-2 GATE: local lookups' precondition on senders over the WHOLE
/// local-format AIR set the frame builds, not one chip's list. The static
/// check holds receivers only, and a local sender of multiplicity −1 is a
/// receiver on committed values; so every
/// local sender is a KECCAK_RND table (whose multiplicities the KECCAK_RND
/// test pins) and every local receiver a LOCAL_BYTES table. With a sender of
/// a free multiplicity added to LOCAL_BYTES (the test hook), this turns red
/// where the KECCAK_RND-only test cannot see it. A new local sender (stage 2)
/// needs its own multiplicity pin before it joins the allowlist.
#[test]
fn every_local_sender_of_a_local_air_set_is_keccak_rnd() {
    use crate::tables::local_bytes::{self, LOCAL_BUSES, cols};
    use crate::tables::types::BusId;
    use stark::lookup::{BusInteraction, BusValue, Multiplicity, Packing};
    let elf: &[u8] = include_bytes!("testdata/poc_rodata_commit.elf");
    let format = BlockFormat {
        keccak_rnd: crate::tables::keccak_rnd::KeccakRndForm::LeanLocal,
        ..word_test_format()
    };
    let opts = super::super::proof::block_base_options_under(&format.zf);
    let keccak: &[(usize, usize)] = &[(1 << 8, 1)];
    let rnd: &[(usize, usize)] = &[(1 << 8, 1)];
    let mut mix: Vec<(&str, &[(usize, usize)])> = SMALL_WORDS.to_vec();
    mix.push((crate::tables::keccak_w::NAME, keccak));
    mix.push(("KECCAK_RND", rnd));
    let owned = mix_statement(elf, &opts, &format, &mix, 2, 0);
    let offenders = || -> Vec<String> {
        let frame =
            crate::block_whir::block_frame(owned.view(), elf, &opts, &format).expect("the frame");
        let mut out = Vec::new();
        for air in frame.airs.air_refs() {
            for i in air
                .bus_interactions()
                .iter()
                .filter(|i| LOCAL_BUSES.contains(&i.bus_id))
            {
                let allowed = if i.is_sender {
                    air.name().starts_with("KECCAK_RND")
                } else {
                    air.name().starts_with("LOCAL_BYTES[")
                };
                if !allowed {
                    out.push(format!(
                        "{} {} on bus {}",
                        air.name(),
                        if i.is_sender { "sends" } else { "receives" },
                        i.bus_id
                    ));
                }
            }
        }
        out
    };
    assert_eq!(offenders(), Vec::<String>::new(), "today's AIR set");
    // A LOCAL_BYTES that also SENDS its committed MU columns with a free
    // multiplicity (a receive of committed values when it is −1).
    let direct = |column: usize| BusValue::Packed {
        start_column: column,
        packing: Packing::Direct,
    };
    let mut interactions = local_bytes::bus_interactions();
    interactions.push(BusInteraction::sender(
        BusId::LocalAreBytes,
        Multiplicity::Column(cols::MU_ARE_BYTES),
        vec![direct(cols::MU_AND), direct(cols::MU_XOR)],
    ));
    crate::LOCAL_BYTES_INTERACTIONS_FOR_TEST.with(|c| *c.borrow_mut() = Some(interactions));
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(offenders));
    crate::LOCAL_BYTES_INTERACTIONS_FOR_TEST.with(|c| *c.borrow_mut() = None);
    let found = outcome.unwrap_or_else(|panic| std::panic::resume_unwind(panic));
    println!("LOCAL SENDERS (free sender added): {found:?}");
    assert!(
        found.iter().any(|f| f.starts_with("LOCAL_BYTES[0] sends")),
        "a local sender outside KECCAK_RND is named: {found:?}"
    );
}

/// What [`the_plans_local_class_splits_are_each_groups_own`] reads of a plan
/// derived under `fault`: each local group's split against a fresh split of
/// its tables, and the sharing rule against the true keys. Returns the
/// mismatches found, the local groups, and how many pairs of local groups
/// have one family list at different heights (the pairs a key without the
/// digests would merge).
fn class_split_findings(fault: super::local_faults::Fault) -> (Vec<String>, Vec<usize>, usize) {
    let elf: &[u8] = include_bytes!("testdata/poc_rodata_commit.elf");
    let format = BlockFormat {
        keccak_rnd: crate::tables::keccak_rnd::KeccakRndForm::LeanLocal,
        ..word_test_format()
    };
    let opts = super::super::proof::block_base_options_under(&format.zf);
    let keccak: &[(usize, usize)] = &[(1 << 8, 1)];
    // KECCAK_RND tables at two heights, two of each, each in a group of its
    // own: groups of one family list (KECCAK_RND, LOCAL_BYTES) whose splits
    // differ by their tables' heights only, and groups of one definition that
    // share a split.
    let rnd: &[(usize, usize)] = &[(1 << 16, 2), (1 << 15, 2)];
    let mut mix: Vec<(&str, &[(usize, usize)])> = SMALL_WORDS.to_vec();
    mix.push((crate::tables::keccak_w::NAME, keccak));
    mix.push(("KECCAK_RND", rnd));
    let owned = mix_statement_split(elf, &opts, &format, &mix, 2, 0, Some("KECCAK_RND"), &[]);
    let groups = owned.groups.len();
    let derived = super::local_faults::with(fault, || {
        WhirBlockPlan::derive(elf, &opts, &format, owned.view(), Some(groups))
    });
    let plan = match derived {
        Ok(plan) => plan,
        Err(e) => return (vec![format!("derive refused: {e}")], Vec::new(), 0),
    };
    let planning = super::batched_cap(&plan.frame.config).expect("batched");
    let local = plan.local.as_ref().expect("a local plan");
    let refs = plan.frame.airs.air_refs();
    let mut found = Vec::new();
    let mut locals = Vec::new();
    let mut keys = Vec::new();
    let mut outline = Vec::new();
    for g in 0..plan.num_groups() {
        let sends = plan.groups[g].iter().any(|&t| {
            refs[t]
                .bus_interactions()
                .iter()
                .any(|i| local.buses.contains(&i.bus_id))
        });
        let Some(classes) = plan.local_classes(g) else {
            if sends {
                found.push(format!("group {g} argues local lookups and has no classes"));
            }
            continue;
        };
        if !sends {
            found.push(format!("group {g} has classes and argues no local lookup"));
        }
        let shapes = Shapes::build(&refs, &plan.frame.shapes, &plan.groups[g]).expect("shapes");
        let fresh = shapes
            .classes(&local.buses, planning)
            .expect("a fresh split");
        for (name, mine, theirs) in [
            ("global", &classes.global, &fresh.global),
            ("local", &classes.local, &fresh.local),
        ] {
            if mine.members != theirs.members {
                found.push(format!("group {g} {name} members"));
            }
            if mine.plan != theirs.plan {
                found.push(format!("group {g} {name} plan"));
            }
            if mine.buses.iter().map(Vec::len).collect::<Vec<_>>()
                != theirs.buses.iter().map(Vec::len).collect::<Vec<_>>()
            {
                found.push(format!("group {g} {name} interactions"));
            }
        }
        let start: usize = plan.groups[..g].iter().map(Vec::len).sum();
        // The true key, outside the fault.
        let key = super::class_key(
            &plan.groups[g],
            &refs,
            &shapes,
            &local.digests[start..start + plan.groups[g].len()],
        );
        let families: Vec<String> = plan.groups[g]
            .iter()
            .map(|&t| refs[t].name().split('[').next().unwrap_or("").to_string())
            .collect();
        let heights: Vec<usize> = plan.groups[g]
            .iter()
            .map(|&t| plan.frame.shapes[t].1)
            .collect();
        outline.push((g, families, heights));
        keys.push((g, key));
        locals.push(g);
    }
    // One split a definition: two groups share their split exactly when
    // their keys are equal.
    for (i, (g, key)) in keys.iter().enumerate() {
        for (h, other) in &keys[i + 1..] {
            let same = std::sync::Arc::ptr_eq(
                plan.local_classes(*g).expect("classes"),
                plan.local_classes(*h).expect("classes"),
            );
            if same != (key == other) {
                found.push(format!(
                    "groups {g} and {h}: share {same}, keys equal {}",
                    key == other
                ));
            }
        }
    }
    println!("LOCAL CLASS SPLITS outline (group, families, heights): {outline:?}");
    let mut two_heights = 0;
    for (i, (_, families, heights)) in outline.iter().enumerate() {
        for (_, f, h) in &outline[i + 1..] {
            two_heights += usize::from(f == families && h != heights);
        }
    }
    (found, locals, two_heights)
}

/// ★ Each local group's class split, taken once at derive and shared by groups
/// of one definition, is the split of its own tables: for every group of a
/// hand-built local statement with KECCAK_RND groups at two heights, the
/// plan's classes equal a fresh `Shapes::classes` over the group (members and
/// plans, and each member's interactions in the class), two groups share a
/// split exactly when their definitions (their class keys) are equal, and a
/// group with no local lookup has none. The statement holds local groups of
/// one family list at different heights, and with the key's digests left out
/// (the test's fault) the plan does not derive (its probe of the shared,
/// wrong split refuses), so the key's digest is what keeps their splits
/// apart.
#[test]
fn the_plans_local_class_splits_are_each_groups_own() {
    use super::local_faults::Fault as LocalFault;
    let (found, locals, two_heights) = class_split_findings(LocalFault::None);
    println!(
        "LOCAL CLASS SPLITS: local groups {locals:?}, {two_heights} pairs of one family list at two heights"
    );
    assert!(found.is_empty(), "the honest plan's splits: {found:?}");
    assert!(
        locals.len() >= 2,
        "the statement holds several local groups: {locals:?}"
    );
    assert!(
        two_heights >= 1,
        "the statement holds two local groups of one family list at different heights"
    );
    let (faulted, _, _) = class_split_findings(LocalFault::KeyWithoutDigest);
    println!("LOCAL CLASS SPLITS (key without digests): {faulted:?}");
    // A split shared across heights: the derive's own probe of the wrong
    // split refuses, or the split differs from the group's fresh one.
    assert!(
        faulted
            .iter()
            .any(|f| f.starts_with("derive refused") || f.ends_with(" plan")),
        "a key without the digests shares a split across heights: {faulted:?}"
    );
}

/// ★ The default block's level-1 program over a statement that states
/// BLAKE2B and BLAKE2B_ROUND (kinds 11 and 12): the default verifier's plan
/// derives, both kinds' tables are in its AIR set, and the closed level-1
/// program emits with no level-program change (neither table has a
/// preprocessed column). Its digest is pinned, one for each posture, as the
/// SHA-256 one is; the same statement without them digests otherwise.
#[test]
fn the_default_blocks_level_1_program_takes_the_blake2b_tables() {
    use crate::call_tables::CallTable;
    let elf: &[u8] = include_bytes!("testdata/poc_rodata_commit.elf");
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let opts = super::super::proof::block_base_options_under(&format.zf);
    let calls = [(CallTable::Blake2b, 1), (CallTable::Blake2bRound, 1)];
    let four: &[(usize, usize)] = &[(1 << 2, 1)];
    let sixty_four: &[(usize, usize)] = &[(1 << 6, 1)];
    let mut mix: Vec<(&str, &[(usize, usize)])> = SMALL_WORDS.to_vec();
    mix.push((CallTable::Blake2b.name(), four));
    mix.push((CallTable::Blake2bRound.name(), sixty_four));
    let digest_of = |calls: &[(CallTable, usize)], mix: &[(&str, &[(usize, usize)])]| {
        let owned = mix_statement_split(elf, &opts, &format, mix, 2, 1, None, calls);
        let plan = super::super::levels::verifier_level_plan(
            elf,
            &format,
            owned.view(),
            super::super::merkle_cap::CapMux::Packed,
        )
        .expect("the default verifier's plan derives from the hand-built statement");
        let names: Vec<String> = plan
            .frame
            .airs
            .air_refs()
            .iter()
            .map(|a| a.name().to_string())
            .collect();
        let digest = super::super::whir_chain_tests::program_digest(
            &plan
                .closed_block_program()
                .expect("the level-1 program emits"),
        );
        (owned, names, digest)
    };
    let (owned, names, honest) = digest_of(&calls, &mix);
    assert_eq!(owned.call_tables, vec![[11, 1], [12, 1]]);
    for want in ["BLAKE2B[0]", "BLAKE2B_ROUND[0]"] {
        assert!(names.iter().any(|n| n == want), "{want}: {names:?}");
    }
    println!(
        "BLAKE2B LEVEL 1 ({}): {} tables, digest {honest}",
        crate::security_posture::name(),
        names.len()
    );
    // Re-bless with two builds (production and `test-security`) when the
    // program changes on purpose.
    const PIN_PRODUCTION: &str = "bbd7734514e63dd95edf3e46639631aa7848719a8c4926fa3a8508a112c5ea27";
    const PIN_TEST: &str = "ea3aaa4a73f9893c65c4e3befe9489832b2e2ee3f30709d8b2e0644250443ccc";
    let pin = if crate::security_posture::TEST_POSTURE {
        PIN_TEST
    } else {
        PIN_PRODUCTION
    };
    assert_eq!(
        honest, pin,
        "the BLAKE2B statement's level-1 program's digest"
    );
    let (_, _, without) = digest_of(&[], SMALL_WORDS);
    assert_ne!(without, honest, "the program sees the BLAKE2b tables");
}

/// T2 (D-ROUTE2-BLAKE2B 4.2): under the default format a statement that
/// states BLAKE2B and BLAKE2B_ROUND (kinds 11 and 12, no slot class lists
/// either) is not governed by route 2, by name: the group holding their
/// tables has no class, so the statement checks refuse it with "no slot class
/// admits it" and it takes today's leaf; the default verifier's plan still
/// derives. Kinds outside the class lists are never governed.
#[cfg(not(feature = "route2-160"))]
#[test]
fn a_blake2b_statement_is_not_governed_by_route_2() {
    use crate::call_tables::CallTable;
    let elf: &[u8] = include_bytes!("testdata/poc_rodata_commit.elf");
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let opts = super::super::proof::block_base_options_under(&format.zf);
    let calls = [(CallTable::Blake2b, 1), (CallTable::Blake2bRound, 1)];
    let four: &[(usize, usize)] = &[(1 << 2, 1)];
    let sixty_four: &[(usize, usize)] = &[(1 << 6, 1)];
    let mut mix: Vec<(&str, &[(usize, usize)])> = SMALL_WORDS.to_vec();
    mix.push((CallTable::Blake2b.name(), four));
    mix.push((CallTable::Blake2bRound.name(), sixty_four));
    let owned = mix_statement_split(elf, &opts, &format, &mix, 2, 1, None, &calls);
    assert_eq!(owned.call_tables, vec![[11, 1], [12, 1]]);
    let plan = super::super::levels::verifier_level_plan(
        elf,
        &format,
        owned.view(),
        super::super::merkle_cap::CapMux::Packed,
    )
    .expect("the default verifier's plan derives");
    let frame = &plan.frame;
    let classes = crate::block_whir::slot_plan::frame_classes(frame);
    let tables = crate::block_whir::slot_plan::frame_group_tables(frame);
    let blake2b: Vec<usize> = (0..tables.len())
        .filter(|&g| tables[g].iter().any(|t| t.0.starts_with("BLAKE2B")))
        .collect();
    assert!(!blake2b.is_empty(), "{tables:?}");
    for &g in &blake2b {
        assert_eq!(
            classes[g], None,
            "group {g} holds a BLAKE2B table: {tables:?}"
        );
    }
    let first = classes
        .iter()
        .position(Option::is_none)
        .expect("a group without a class");
    assert!(
        blake2b.contains(&first),
        "the first group without a class holds BLAKE2B: {classes:?}"
    );
    let err = crate::block_whir::slot_plan::r2_statement_checks(frame, &format)
        .expect_err("not governed");
    assert!(
        err.contains(&format!("group {first}: no slot class admits it")),
        "{err}"
    );
}
