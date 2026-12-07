//! The constraint indices of every production AIR, checked in the build the
//! tests run (release): each AIR's constraint body emits every index of
//! `0..N` exactly once, its own constraints are base-field and come first, the
//! LogUp constraints after them are exactly the ones its bus layout appends,
//! and the captured program has a root of the right field at every index.
//!
//! A body that emits one index twice and another never keeps the count; the
//! captured program then holds the second expression at the repeated index
//! and the constant zero at the missing one, so one constraint is enforced by
//! nothing. The folders' per-row tracker that would notice is
//! `debug_assertions` only.
//!
//! The AIR sets come from the live constructors: the block's set as the word
//! census frames it (one table of every family, the word tables, the chips'
//! and every landed call kind's) under every AIR-shaping format field, the
//! product's own DEFAULT frame (KECCAK_RND LeanLocal with LOCAL_BYTES, page
//! runs with a zero-run page table), the hand-kept `production_airs`, the
//! local-lookup KECCAK_RND and LOCAL_BYTES;
//! and the recursion machine's
//! set: the LFM chips, every merged AIR the merge can build, and the lean
//! BLAKE3 tables.

use std::collections::{BTreeMap, BTreeSet};

use stark::constraint_ir::Dim;
use stark::constraints::builder::{ConstraintMeta, MetaBuilder, RootKind, check_dense_index_set};
use stark::lookup::{
    BusInteraction, BusValue, LinearTerm, LogUpLayout, Multiplicity, emit_logup_constraints,
};
use stark::proof::options::ProofOptions;
use stark::traits::AIR;

use super::page_w::PageTableKind;
use super::types::{BusId, GoldilocksExtension as E, GoldilocksField as F};
use super::word_memory_tests::{
    STACK_BASE, frame_with_chips, landed_calls, words_counts, words_statement_calling,
};
use crate::block_whir;
use crate::lfm::airs::NUM_LFM_CHIPS;
use crate::lfm::b3l_tables::{B3lAirs, B3lShape};
use crate::lfm::merge::{LfmMerge, MERGE_CANDIDATES, MergeChip, MergedTable};
use crate::tables::ecdas::EcdasForm;
use crate::tables::keccak_rnd::KeccakRndForm;

type DynAir<'a> = &'a dyn AIR<Field = F, FieldExtension = E, PublicInputs = ()>;

/// What is wrong with `air`'s constraint indices, if anything.
fn index_faults(air: DynAir<'_>) -> Result<(), String> {
    let meta: &[ConstraintMeta] = air.constraints_meta();
    let n = air.num_transition_constraints();
    let num_base = air.num_base_transition_constraints();
    // Every index of 0..n emitted exactly once.
    check_dense_index_set(meta, n)?;
    // The body's own constraints are base-field and come first.
    for (i, m) in meta.iter().enumerate() {
        if (m.kind == RootKind::Base) != (i < num_base) {
            return Err(format!(
                "entry {i} is {:?} with {num_base} base constraints",
                m.kind
            ));
        }
    }
    // What follows them is exactly the LogUp emission of the AIR's buses.
    let mut mb = MetaBuilder::new();
    let layout = LogUpLayout::from_interactions(air.bus_interactions().to_vec());
    emit_logup_constraints::<F, E, _>(&mut mb, &layout, num_base);
    let logup = mb.into_meta();
    if meta[num_base..] != logup[..] {
        return Err(format!(
            "{} constraints after the base ones, the buses append {}",
            meta.len() - num_base,
            logup.len()
        ));
    }
    // The captured program: a root at every index, none left at the
    // reserved zero node, of the field its kind says.
    let program = air.constraint_program();
    if program.roots.len() != n || program.num_base != num_base {
        return Err(format!(
            "the program has {} roots and {} base, the AIR {n} and {num_base}",
            program.roots.len(),
            program.num_base
        ));
    }
    for (i, &root) in program.roots.iter().enumerate() {
        if root == 0 {
            return Err(format!("constraint {i}'s root is the zero node"));
        }
        let want = if i < num_base { Dim::Base } else { Dim::Ext };
        if program.dims[root as usize] != want {
            return Err(format!(
                "constraint {i}'s root is {:?}",
                program.dims[root as usize]
            ));
        }
    }
    Ok(())
}

/// A table's family: its AIR's name up to the index or the page.
fn family(name: &str) -> String {
    name.split(['[', ':']).next().unwrap_or("").to_string()
}

/// The non-mutant `impl ... ConstraintSet<...> for <Type>` sites in this
/// crate's non-test sources, each named by its module path and type
/// (`tables::sha256_round::Constraints`): the constraint bodies that exist.
fn constraint_set_impls() -> BTreeSet<String> {
    fn walk(src: &std::path::Path, dir: &std::path::Path, names: &mut BTreeSet<String>) {
        for entry in std::fs::read_dir(dir).expect("the source directory") {
            let path = entry.expect("an entry").path();
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if path.is_dir() {
                if name != "tests" {
                    walk(src, &path, names);
                }
            } else if name.ends_with(".rs") && !name.ends_with("_tests.rs") {
                let module: Vec<String> = path
                    .strip_prefix(src)
                    .expect("under src")
                    .with_extension("")
                    .iter()
                    .map(|c| c.to_string_lossy().to_string())
                    .filter(|c| c != "mod" && c != "lib")
                    .collect();
                let text = std::fs::read_to_string(&path).expect("a source file");
                // Inline modules (`mod x {` up to the `}` at its indent) are
                // part of the path.
                let mut inline: Vec<(usize, String)> = Vec::new();
                for raw in text.lines() {
                    let indent = raw.len() - raw.trim_start().len();
                    let line = raw.trim_start();
                    if inline
                        .last()
                        .is_some_and(|(at, _)| *at == indent && line == "}")
                    {
                        inline.pop();
                        continue;
                    }
                    let item = line
                        .strip_prefix("pub(crate) ")
                        .or_else(|| line.strip_prefix("pub "))
                        .unwrap_or(line);
                    if let Some(name) = item.strip_prefix("mod ").and_then(|r| r.strip_suffix(" {"))
                    {
                        inline.push((indent, name.to_string()));
                        continue;
                    }
                    if !(line.starts_with("impl") && line.contains("ConstraintSet<")) {
                        continue;
                    }
                    let ty = line
                        .split(" for ")
                        .nth(1)
                        .and_then(|rest| rest.split([' ', '<', '{']).next())
                        .unwrap_or_else(|| {
                            panic!("{}: an impl without its type: {line}", path.display())
                        });
                    if !ty.contains("Mutant") {
                        let path: Vec<&str> = module
                            .iter()
                            .map(String::as_str)
                            .chain(inline.iter().map(|(_, name)| name.as_str()))
                            .chain([ty])
                            .collect();
                        names.insert(path.join("::"));
                    }
                }
            }
        }
    }
    let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut names = BTreeSet::new();
    walk(&src, &src, &mut names);
    names
}

/// An AIR's constraint body as [`constraint_set_impls`] names it: its type
/// name without this crate's prefix or any generic arguments.
fn body_name(air: DynAir<'_>) -> String {
    let full = air.constraint_set_name();
    let plain = full.split('<').next().unwrap_or(full);
    plain
        .strip_prefix(concat!(env!("CARGO_CRATE_NAME"), "::"))
        .unwrap_or(plain)
        .to_string()
}

/// Which machine an AIR belongs to: bus ids are each machine's own.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Machine {
    Block,
    Recursion,
}

/// Calls `f` on every production AIR, with its machine and the set it came
/// from, building each set from its live constructors: the block's set as the
/// word census frames it (one table of every family, the word tables, the
/// chips' and every landed call kind's) under each ECDAS and KECCAK_RND
/// form; the DEFAULT format's own set (LeanLocal KECCAK_RND and LOCAL_BYTES,
/// page runs with a zero-run table); the hand-kept `production_airs`; the
/// local-lookup
/// KECCAK_RND and LOCAL_BYTES; the recursion machine's chips, every merged AIR
/// the merge can build, and the lean BLAKE3 tables. Returns the AIRs visited.
fn for_every_production_air(f: &mut dyn FnMut(Machine, &str, DynAir<'_>)) -> usize {
    let opts = ProofOptions::default_test_options();
    let mut visited = 0usize;
    let mut visit = |machine: Machine, label: &str, set: &[DynAir<'_>]| {
        for air in set {
            f(machine, label, *air);
        }
        visited += set.len();
    };

    // The block: the census frame under each AIR-shaping format field.
    for ecdas in [EcdasForm::Halves, EcdasForm::Bytes] {
        for keccak_rnd in [KeccakRndForm::Lean, KeccakRndForm::Full] {
            let format = block_whir::BlockFormat {
                ecdas,
                keccak_rnd,
                ..block_whir::BlockFormat::pinned().with_page_run(0)
            };
            let statement =
                words_statement_calling(&format, &words_counts(), [1; 7], &landed_calls());
            let frame = frame_with_chips(&statement, &format)
                .unwrap_or_else(|e| panic!("{ecdas:?}/{keccak_rnd:?}: {e:?}"));
            let label = format!("block {ecdas:?}/{keccak_rnd:?}");
            visit(Machine::Block, &label, &frame.airs.air_refs());
        }
    }
    // The product's own frame: DEFAULT's AIR-shaping fields (KECCAK_RND
    // LeanLocal with LOCAL_BYTES, page runs of 2^BLOCK_PAGE_RUN_LOG2) over a
    // page list with a run of zero pages, so the zero-run page table is in it.
    // Built as the verifier's frame builds its set (`block_frame`).
    {
        let format = block_whir::BlockFormat::DEFAULT;
        assert_eq!(format.keccak_rnd, KeccakRndForm::LeanLocal);
        assert!(format.page_run_log2 > 0, "DEFAULT runs its pages");
        let elf = crate::test_utils::asm_elf_bytes("all_instructions_64");
        let program = executor::elf::Elf::load(&elf).expect("the ELF loads");
        // Two runs' worth of zero pages, aligned to a run: at least one
        // zero-run table.
        let runtime = vec![
            crate::RuntimePageRange {
                base: 0x8000_0000,
                count: 2 << format.page_run_log2,
            },
            crate::RuntimePageRange {
                base: STACK_BASE,
                count: 1,
            },
        ];
        let pages = crate::tables::trace_builder::Traces::page_configs_from_elf_and_runtime(
            &program,
            &runtime,
            1,
            1 << 20,
        )
        .expect("the pages");
        let page_tables = block_whir::block_page_tables(&pages, &format).expect("the cut");
        assert!(
            page_tables
                .iter()
                .any(|t| t.kind == PageTableKind::Zero && t.log_pages == format.page_run_log2),
            "the DEFAULT frame holds a zero-run page table"
        );
        let counts = words_counts();
        let inputs = crate::BlockAirInputs::new(&opts, &program, vec![4; counts.cpu], &[])
            .expect("the inputs");
        let mut airs = crate::block_airs(
            &program,
            &opts,
            &counts,
            &inputs,
            format.keccak_rnd,
            format.ecdas,
        );
        airs.with_word_memory_at(&opts, [1; 7], &pages, format.page_run_log2)
            .expect("the word and page tables");
        airs.with_call_tables(&opts, &landed_calls())
            .expect("the call tables");
        airs.with_local_bytes(&opts, 1);
        visit(Machine::Block, "block DEFAULT", &airs.air_refs());
    }
    // The hand-kept list of table AIRs, which holds a few the word format
    // retires.
    let listed = crate::test_utils::production_airs(&opts);
    let set: Vec<DynAir<'_>> = listed.iter().map(|(_, air)| air.as_ref()).collect();
    visit(Machine::Block, "production_airs", &set);
    // Local lookups: KECCAK_RND sending on the local buses, and LOCAL_BYTES.
    let local_rnd = crate::table_airs::create_keccak_rnd_air_for(&opts, KeccakRndForm::LeanLocal);
    let local_bytes = crate::table_airs::create_local_bytes_air(&opts);
    visit(Machine::Block, "local lookups", &[&local_rnd, &local_bytes]);

    // The recursion machine: the chips, as the W-LFM levels build them.
    let chips = crate::lfm::wlfm::whir_lfm_airs(&opts);
    visit(Machine::Recursion, "lfm chips", &chips.air_refs());
    // Every merged AIR a merge can hold: each set of two or more candidates.
    let heights = [10u8; NUM_LFM_CHIPS];
    for mask in 0u32..(1 << MERGE_CANDIDATES.len()) {
        let parts: Vec<MergeChip> = MERGE_CANDIDATES
            .iter()
            .enumerate()
            .filter(|(i, _)| mask & (1 << i) != 0)
            .map(|(_, &c)| c)
            .collect();
        if parts.len() < 2 {
            continue;
        }
        let merge = LfmMerge {
            tables: vec![MergedTable {
                chips: parts.clone(),
                log_height: 10,
                root: [0u8; 32],
            }],
        };
        let merged = crate::lfm::wlfm::whir_lfm_airs(&opts)
            .with_merge(&merge, &heights, &opts)
            .unwrap_or_else(|e| panic!("merge {parts:?}: {e}"));
        visit(
            Machine::Recursion,
            &format!("lfm merge {parts:?}"),
            &merged.air_refs(),
        );
    }
    // The lean BLAKE3 tables: one chunk of each family.
    let lean = B3lAirs::new(&B3lShape::of_rows(1, 1, 1, 1), &opts);
    let set = lean.refs();
    assert!(set.len() >= 6, "the lean set has {} tables", set.len());
    visit(Machine::Recursion, "lean tables", &set);
    visited
}

/// ★ Every production AIR's constraint indices are dense, emitted once, base
/// first and LogUp after, and its captured program has a root of the right
/// field at each ([`for_every_production_air`]'s sets). Every constraint set
/// the crate defines is reached by name ([`constraint_set_impls`] against
/// each AIR's [`AIR::constraint_set_name`]), not only by count.
/// Each AIR is also one the multilinear layout takes: the layout's own check
/// (`check_captured_constraints`) and its boundary-constraint refusal pass.
#[test]
fn every_production_air_emits_each_constraint_index_once() {
    let mut bodies = BTreeSet::new();
    let mut visited_sets = BTreeSet::new();
    let mut failures = Vec::new();
    let airs_checked = for_every_production_air(&mut |_, label, air| {
        if let Err(e) = index_faults(air) {
            failures.push(format!("{label}: {}: {e}", air.name()));
        }
        if let Err(e) = stark::constraints::builder::check_captured_constraints(
            air.constraint_program(),
            air.constraints_meta(),
        ) {
            failures.push(format!("{label}: {}: the layout's check: {e}", air.name()));
        }
        if let Err(e) = crate::multilinear_prove::refuse_boundary_constraints(air, 2) {
            failures.push(format!("{label}: {}: {e}", air.name()));
        }
        bodies.insert((family(air.name()), air.num_base_transition_constraints()));
        visited_sets.insert(body_name(air));
    });

    let with_body: Vec<&(String, usize)> = bodies.iter().filter(|(_, n)| *n > 0).collect();
    let defined = constraint_set_impls();
    println!(
        "AIR INDEX SWEEP: {airs_checked} AIRs, {} distinct bodies, {} with constraints, {} \
         constraint-set impls in the crate, {} constraint sets reached, {} failures",
        bodies.len(),
        with_body.len(),
        defined.len(),
        visited_sets.len(),
        failures.len()
    );
    for (family, n) in &bodies {
        println!("AIR INDEX SWEEP BODY {family}: {n} base constraints");
    }
    for f in &failures {
        println!("AIR INDEX SWEEP FAIL {f}");
    }
    assert!(
        failures.is_empty(),
        "{} AIRs fail: {failures:#?}",
        failures.len()
    );
    assert!(
        defined.len() >= 41,
        "{} constraint-set impls: the source census lost some",
        defined.len()
    );
    // A set emitted only inside another set's `eval` is reached when that host
    // is: ECREC's recovery constraints run inside ECREC_W's set, the only AIR
    // that holds them since the byte ECREC AIR went.
    const COMPONENTS: &[(&str, &str)] = &[(
        "tables::ecrec::EcrecConstraints",
        "tables::ecrec_w::EcrecWordConstraints",
    )];
    for (component, host) in COMPONENTS {
        assert!(
            visited_sets.contains(*host),
            "{host}, which emits {component}, was not reached: {visited_sets:#?}"
        );
        visited_sets.insert(component.to_string());
    }
    let missed: Vec<&String> = defined.difference(&visited_sets).collect();
    assert!(
        missed.is_empty(),
        "constraint sets the sweep never reached: {missed:#?}\nreached: {visited_sets:#?}"
    );
}

/// The sweep's check refuses a body that emits one index twice and another
/// never and a body with an extension constraint: the sweep is not vacuous.
/// Release only: a debug build's `AirWithBuses::new` asserts on these bodies
/// before the sweep's check can answer.
#[cfg(not(debug_assertions))]
#[test]
fn the_index_sweep_refuses_each_fault() {
    use stark::constraints::builder::{ConstraintBuilder, ConstraintSet};
    use stark::lookup::{AirWithBuses, AuxiliaryTraceBuildData, NullBoundaryConstraintBuilder};

    #[derive(Clone)]
    struct Body(Vec<(usize, bool)>);
    impl ConstraintSet<F, E> for Body {
        fn eval<B: ConstraintBuilder<F, E>>(&self, b: &mut B) {
            for &(idx, ext) in &self.0 {
                if ext {
                    let y = b.challenge(0);
                    b.emit_ext(idx, y);
                } else {
                    let x = b.main(0, 0);
                    let y = b.main(0, 1);
                    b.emit_base(idx, x - y);
                }
            }
        }
    }
    let opts = ProofOptions::default_test_options();
    let air = |body: Vec<(usize, bool)>| {
        AirWithBuses::<F, E, NullBoundaryConstraintBuilder, (), Body>::new(
            2,
            AuxiliaryTraceBuildData {
                interactions: Vec::new(),
            },
            &opts,
            1,
            Body(body),
        )
    };
    let honest = air(vec![(0, false), (1, false), (2, false)]);
    index_faults(&honest).expect("a dense base body passes");
    let twice = air(vec![(0, false), (1, false), (1, false)]);
    let e = index_faults(&twice).expect_err("an index emitted twice");
    assert!(
        e.contains("emitted twice [1]") && e.contains("never emitted [2]"),
        "{e}"
    );
    let ext = air(vec![(0, false), (1, true)]);
    index_faults(&ext).expect_err("an extension constraint in the body");
}

// ---- the bus shapes of every production AIR ----

/// Goldilocks' order, to compare constants as field elements.
const P: i128 = 0xFFFF_FFFF_0000_0001;

/// An interaction's bus elements in order: each the constant it is, reduced
/// into the field, or `None` where it reads a column.
fn elements(bi: &BusInteraction) -> Vec<Option<i128>> {
    let mut out = Vec::new();
    for v in &bi.values {
        match v {
            BusValue::Linear(terms)
                if terms.iter().all(|t| matches!(t, LinearTerm::Constant(_))) =>
            {
                let sum: i128 = terms
                    .iter()
                    .map(|t| match t {
                        LinearTerm::Constant(c) => i128::from(*c),
                        _ => 0,
                    })
                    .sum();
                out.push(Some(sum.rem_euclid(P)));
            }
            other => out.extend(std::iter::repeat_n(None, other.num_bus_elements())),
        }
    }
    out
}

/// The element index at which shapes `a` and `b` hold two different
/// constants, if any: what keeps a tuple of one length from matching one of
/// the other, the fingerprint having no length term.
fn separator(a: &[Option<i128>], b: &[Option<i128>]) -> Option<usize> {
    a.iter()
        .zip(b)
        .position(|(x, y)| matches!((x, y), (Some(x), Some(y)) if x != y))
}

/// One machine's interactions grouped by bus id: per id, each distinct shape
/// (its elements) with the first table that has it.
type Shapes = BTreeMap<u64, BTreeMap<Vec<Option<i128>>, String>>;

/// The ids of `shapes` that carry more than one length, each with the
/// element indices that separate its shapes of different lengths, and a
/// fault for each pair of lengths on an id that no constant separates.
fn length_census(shapes: &Shapes) -> (BTreeMap<u64, BTreeSet<usize>>, BTreeSet<String>) {
    let mut multi = BTreeMap::new();
    let mut faults = BTreeSet::new();
    for (&bus, by_shape) in shapes {
        let lengths: BTreeSet<usize> = by_shape.keys().map(Vec::len).collect();
        if lengths.len() < 2 {
            continue;
        }
        let mut at = BTreeSet::new();
        for (a, name_a) in by_shape {
            for (b, name_b) in by_shape {
                if a.len() >= b.len() {
                    continue;
                }
                match separator(a, b) {
                    Some(k) => {
                        at.insert(k);
                    }
                    None => {
                        faults.insert(format!(
                            "bus {bus}: {name_a}'s {} elements and {name_b}'s {} share no \
                             separating constant",
                            a.len(),
                            b.len()
                        ));
                    }
                }
            }
        }
        multi.insert(bus, at);
    }
    (multi, faults)
}

/// Every production AIR set's interactions, grouped by bus id: each block
/// frame on its own (a block proof is one frame), the local-lookup pair on
/// its own, and the recursion machine's sets together (a level holds its
/// chips, merged or not, and its lean tables). `production_airs` is left
/// out: a hand-kept list, not a set one proof holds (it keeps forms no block
/// holds, such as KECCAK_RND's and ECDAS's byte forms).
fn production_shapes() -> BTreeMap<(Machine, String), Shapes> {
    let mut shapes: BTreeMap<(Machine, String), Shapes> = BTreeMap::new();
    for_every_production_air(&mut |machine, label, air| {
        let group = match machine {
            _ if label == "production_airs" => return,
            Machine::Block => label.to_string(),
            Machine::Recursion => "recursion".to_string(),
        };
        for bi in air.bus_interactions() {
            shapes
                .entry((machine, group.clone()))
                .or_default()
                .entry(bi.bus_id)
                .or_default()
                .entry(elements(bi))
                .or_insert_with(|| air.name().to_string());
        }
    });
    shapes
}

/// The bus ids that carry more than one length, each with the element at
/// which every shape holds a constant that is a function of its length
/// alone, one length to one constant:
/// - `Memw` (14), the byte messages: a 16-element write holds 0 at element 8,
///   a 24-element read 1 (its register flag, after the eight old bytes);
/// - `MemWordMsg` (41), the word messages: their kind first, 1 on the
///   6-element write ([`super::word_memory`]'s `MESSAGE_WRITE`), 0 on the
///   8-element access (`MESSAGE_ACCESS`);
/// - `B3lXor` (43), the lean BLAKE3 tables' byte operations: the operation
///   first, a different one for each length.
const PINNED_TWO_LENGTH_BUSES: [(Machine, BusId, usize); 3] = [
    (Machine::Block, BusId::Memw, 8),
    (Machine::Block, BusId::MemWordMsg, 0),
    (Machine::Recursion, BusId::B3lXor, 0),
];

/// Each length's constant at element `k` of `by_shape`'s shapes, or why
/// element `k` does not separate them: a shape with no constant there, one
/// length with two constants, or two lengths with one.
fn constants_at(
    by_shape: &BTreeMap<Vec<Option<i128>>, String>,
    k: usize,
) -> Result<BTreeMap<usize, i128>, String> {
    let mut of_length = BTreeMap::new();
    for (shape, name) in by_shape {
        let Some(&Some(c)) = shape.get(k) else {
            return Err(format!("{name}: no constant at element {k}"));
        };
        if *of_length.entry(shape.len()).or_insert(c) != c {
            return Err(format!(
                "{name}: {} elements with two constants at {k}",
                shape.len()
            ));
        }
    }
    let distinct: BTreeSet<i128> = of_length.values().copied().collect();
    if distinct.len() != of_length.len() {
        return Err(format!(
            "two lengths share a constant at {k}: {of_length:?}"
        ));
    }
    Ok(of_length)
}

/// ★ One message length per bus id in each production AIR set, but the
/// pinned ones ([`PINNED_TWO_LENGTH_BUSES`]), and on those one element holds a
/// constant that tells the lengths apart. The fingerprint has no length term:
/// `(e_1..e_k)` and `(e_1..e_k, 0..0)` are one polynomial in alpha, so two
/// shapes of different lengths on one id must differ in a constant. Every
/// pair of different lengths is also checked for a separating constant
/// anywhere.
#[test]
fn each_bus_id_carries_one_length_or_a_pinned_separating_constant() {
    let shapes = production_shapes();
    let pinned: BTreeMap<(Machine, u64), usize> = PINNED_TWO_LENGTH_BUSES
        .iter()
        .map(|&(machine, bus, k)| ((machine, bus as u64), k))
        .collect();
    let mut seen = BTreeSet::new();
    let mut faults = Vec::new();
    for ((machine, group), by_bus) in &shapes {
        let (multi, unseparated) = length_census(by_bus);
        faults.extend(unseparated.into_iter().map(|f| format!("{group}: {f}")));
        for bus in multi.keys() {
            let Some(&k) = pinned.get(&(*machine, *bus)) else {
                faults.push(format!("{group}: bus {bus} carries two lengths, unpinned"));
                continue;
            };
            seen.insert((*machine, *bus));
            match constants_at(&by_bus[bus], k) {
                Ok(of_length) => {
                    println!("TWO-LENGTH BUS {group} {bus}: at element {k}, {of_length:?}")
                }
                Err(e) => faults.push(format!("{group}: bus {bus}: {e}")),
            }
        }
    }
    assert!(faults.is_empty(), "{faults:#?}");
    let pinned_ids: BTreeSet<(Machine, u64)> = pinned.keys().copied().collect();
    assert_eq!(seen, pinned_ids, "a pinned bus carries one length now");
    // The word messages' kinds, by name.
    for ((_, group), by_bus) in &shapes {
        if let Some(words) = by_bus.get(&(BusId::MemWordMsg as u64)) {
            let of_length = constants_at(words, 0).expect("the kinds separate");
            assert_eq!(
                of_length,
                BTreeMap::from([
                    (6, i128::from(super::word_memory::MESSAGE_WRITE)),
                    (8, i128::from(super::word_memory::MESSAGE_ACCESS)),
                ]),
                "{group}"
            );
        }
    }
}

/// The census refuses the word messages with their kind dropped from the
/// write (`write_message` without its leading constant): its 5 elements
/// then match the access's first 5 wherever the access's are zero.
#[test]
fn the_length_census_refuses_a_write_without_its_kind() {
    use super::word_memory::{access_message, write_message};
    let col = |c: usize| BusValue::column(c);
    let write = write_message([col(0), col(1)], col(2), [col(3), col(4)]);
    let access = access_message([col(0), col(1)], col(2), [col(3), col(4)], [col(5), col(6)]);
    let shapes_of = |write: Vec<BusValue>| -> Shapes {
        let mut by_shape = BTreeMap::new();
        for (name, values) in [("WRITER", write), ("ACCESSOR", access.clone())] {
            let bi = BusInteraction::new(BusId::MemWordMsg, Multiplicity::One, values, true);
            by_shape.insert(elements(&bi), name.to_string());
        }
        BTreeMap::from([(BusId::MemWordMsg as u64, by_shape)])
    };
    let (honest, faults) = length_census(&shapes_of(write.clone()));
    assert!(faults.is_empty(), "{faults:?}");
    assert_eq!(
        honest,
        BTreeMap::from([(BusId::MemWordMsg as u64, BTreeSet::from([0]))])
    );
    constants_at(&shapes_of(write.clone())[&(BusId::MemWordMsg as u64)], 0)
        .expect("the kinds at element 0");
    let stripped = shapes_of(write[1..].to_vec());
    let (_, faults) = length_census(&stripped);
    assert_eq!(faults.len(), 1, "no kind on the write: {faults:?}");
    constants_at(&stripped[&(BusId::MemWordMsg as u64)], 0)
        .expect_err("no kind at the write's element 0");
    assert!(
        faults
            .iter()
            .all(|f| f.contains("share no separating constant")),
        "{faults:?}"
    );
}

/// What an interaction of `name` reads past its AIR's `width` main columns.
fn width_faults(name: &str, width: usize, interactions: &[BusInteraction]) -> Vec<String> {
    interactions
        .iter()
        .enumerate()
        .filter_map(|(i, bi)| {
            let last = *bi.columns_read().last()?;
            (last >= width)
                .then(|| format!("{name}: interaction {i} reads column {last} of {width}"))
        })
        .collect()
}

/// ★ Every production interaction reads only columns inside its AIR's main
/// width: past it, the multilinear bus would read the column as zero on the
/// prover and the verifier alike, tying nothing to the bus.
#[test]
fn every_production_interaction_reads_inside_its_width() {
    let mut faults = Vec::new();
    let mut interactions = 0usize;
    let airs = for_every_production_air(&mut |_, label, air| {
        interactions += air.bus_interactions().len();
        faults.extend(
            width_faults(air.name(), air.trace_layout().0, air.bus_interactions())
                .into_iter()
                .map(|f| format!("{label}: {f}")),
        );
    });
    println!(
        "IN-WIDTH: {airs} AIRs, {interactions} interactions, {} faults",
        faults.len()
    );
    assert!(faults.is_empty(), "{faults:#?}");
    assert!(interactions > 1000, "{interactions} interactions");
}

/// The width check flags an interaction whose value or multiplicity reads the
/// first column past the width.
#[test]
fn the_width_check_flags_a_column_past_the_width() {
    let inside = vec![BusInteraction::new(
        BusId::Memw,
        Multiplicity::Column(2),
        vec![BusValue::column(0), BusValue::column(1)],
        true,
    )];
    assert!(width_faults("T", 3, &inside).is_empty());
    let value_past = vec![BusInteraction::new(
        BusId::Memw,
        Multiplicity::One,
        vec![BusValue::column(0), BusValue::column(3)],
        true,
    )];
    assert_eq!(
        width_faults("T", 3, &value_past),
        ["T: interaction 0 reads column 3 of 3"]
    );
    let multiplicity_past = vec![BusInteraction::new(
        BusId::Memw,
        Multiplicity::Column(3),
        vec![BusValue::column(0)],
        true,
    )];
    assert_eq!(width_faults("T", 3, &multiplicity_past).len(), 1);
}

/// ★ The multilinear layout refuses an AIR that declares a boundary
/// constraint (the statement never reads one), and takes the same AIR without
/// it: the LogUp accumulator's own start is let through.
#[test]
fn the_layout_refuses_an_air_with_a_boundary_constraint() {
    use math::field::element::FieldElement;
    use stark::constraints::boundary::BoundaryConstraint;
    use stark::constraints::builder::EmptyConstraints;
    use stark::lookup::{AirWithBuses, AuxiliaryTraceBuildData, BoundaryConstraintBuilder};

    struct PinFirstRow;
    impl BoundaryConstraintBuilder<F, E, ()> for PinFirstRow {
        fn boundary_constraints(_: &(), _: &[FieldElement<E>]) -> Vec<BoundaryConstraint<E>> {
            vec![BoundaryConstraint::new_main(
                0,
                0,
                FieldElement::<E>::zero(),
            )]
        }
    }
    let opts = ProofOptions::default_test_options();
    let interactions = || AuxiliaryTraceBuildData {
        interactions: vec![BusInteraction::new(
            BusId::Memw,
            Multiplicity::One,
            vec![BusValue::column(0)],
            true,
        )],
    };
    let honest = AirWithBuses::<F, E, stark::lookup::NullBoundaryConstraintBuilder, (), _>::new(
        2,
        interactions(),
        &opts,
        1,
        EmptyConstraints,
    );
    crate::multilinear_prove::layout_of(&honest, 2, 3).expect("no declared boundary");
    let pinned = AirWithBuses::<F, E, PinFirstRow, (), _>::new(
        2,
        interactions(),
        &opts,
        1,
        EmptyConstraints,
    );
    match crate::multilinear_prove::layout_of(&pinned, 2, 3) {
        Err(multilinear::Error::MalformedConstraints(e)) => {
            assert!(e.contains("1 boundary constraints"), "{e}")
        }
        Err(e) => panic!("refused for another reason: {e:?}"),
        Ok(_) => panic!("a declared boundary constraint laid out"),
    }
}
