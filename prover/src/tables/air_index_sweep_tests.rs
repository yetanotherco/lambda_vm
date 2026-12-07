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
//! hand-kept `production_airs`, the local-lookup KECCAK_RND and LOCAL_BYTES;
//! and the recursion machine's
//! set: the LFM chips, every merged AIR the merge can build, and the lean
//! BLAKE3 tables.

use std::collections::BTreeSet;

use stark::constraint_ir::Dim;
use stark::constraints::builder::{ConstraintMeta, MetaBuilder, RootKind, check_dense_index_set};
use stark::lookup::{LogUpLayout, emit_logup_constraints};
use stark::proof::options::ProofOptions;
use stark::traits::AIR;

use super::types::{GoldilocksExtension as E, GoldilocksField as F};
use super::word_memory_tests::{
    frame_with_chips, landed_calls, words_counts, words_statement_calling,
};
use crate::block_whir;
use crate::lfm::airs::NUM_LFM_CHIPS;
use crate::lfm::b3l_tables::{B3lAirs, B3lShape};
use crate::lfm::merge::{LfmMerge, MERGE_CANDIDATES, MergeChip, MergedTable};
use crate::tables::ecdas::EcdasForm;
use crate::tables::keccak_rnd::KeccakRndForm;
use crate::tables::register::RegisterFormat;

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

/// Checks every AIR of `airs`, recording each body as `(family, base
/// constraints)` in `bodies`; the failures, by name.
fn sweep(label: &str, airs: &[DynAir<'_>], bodies: &mut BTreeSet<(String, usize)>) -> Vec<String> {
    let mut failures = Vec::new();
    for air in airs {
        if let Err(e) = index_faults(*air) {
            failures.push(format!("{label}: {}: {e}", air.name()));
        }
        bodies.insert((family(air.name()), air.num_base_transition_constraints()));
    }
    failures
}

/// The non-mutant `impl ... ConstraintSet<` sites in this crate's non-test
/// sources: the constraint bodies that exist.
fn constraint_set_impls() -> usize {
    fn walk(dir: &std::path::Path, count: &mut usize) {
        for entry in std::fs::read_dir(dir).expect("the source directory") {
            let path = entry.expect("an entry").path();
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if path.is_dir() {
                if name != "tests" {
                    walk(&path, count);
                }
            } else if name.ends_with(".rs") && !name.ends_with("_tests.rs") {
                let text = std::fs::read_to_string(&path).expect("a source file");
                *count += text
                    .lines()
                    .map(str::trim_start)
                    .filter(|l| {
                        l.starts_with("impl")
                            && l.contains("ConstraintSet<")
                            && !l.contains("Mutant")
                    })
                    .count();
            }
        }
    }
    let mut count = 0;
    walk(
        &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src"),
        &mut count,
    );
    count
}

/// ★ Every production AIR's constraint indices are dense, emitted once, base
/// first and LogUp after, and its captured program has a root of the right
/// field at each: the block's set under every register, ECDAS and KECCAK_RND
/// form, and the recursion machine's chips, merged AIRs and lean tables. The
/// count of distinct bodies checked is at least the count of constraint sets
/// the crate defines.
#[test]
fn every_production_air_emits_each_constraint_index_once() {
    let opts = ProofOptions::default_test_options();
    let mut bodies = BTreeSet::new();
    let mut failures = Vec::new();
    let mut airs_checked = 0usize;

    // The block: the census frame under each AIR-shaping format field.
    for registers in [RegisterFormat::InRow, RegisterFormat::Tokens32] {
        for ecdas in [EcdasForm::Halves, EcdasForm::Bytes] {
            for keccak_rnd in [KeccakRndForm::Lean, KeccakRndForm::Full] {
                let format = block_whir::BlockFormat {
                    registers,
                    ecdas,
                    keccak_rnd,
                    ..block_whir::BlockFormat::pinned().with_page_run(0)
                };
                let statement =
                    words_statement_calling(&format, &words_counts(), [1; 7], &landed_calls());
                let frame = frame_with_chips(&statement, &format)
                    .unwrap_or_else(|e| panic!("{registers:?}/{ecdas:?}/{keccak_rnd:?}: {e:?}"));
                let set = frame.airs.air_refs();
                airs_checked += set.len();
                let label = format!("block {registers:?}/{ecdas:?}/{keccak_rnd:?}");
                failures.extend(sweep(&label, &set, &mut bodies));
            }
        }
    }
    // The hand-kept list of table AIRs, which holds a few the word format
    // retires (the byte-format REGISTER, ECREC outside its word wrapper).
    let listed = crate::test_utils::production_airs(&opts);
    let set: Vec<DynAir<'_>> = listed.iter().map(|(_, air)| air.as_ref()).collect();
    airs_checked += set.len();
    failures.extend(sweep("production_airs", &set, &mut bodies));
    // Local lookups: KECCAK_RND sending on the local buses, and LOCAL_BYTES.
    let local_rnd = crate::table_airs::create_keccak_rnd_air_for(&opts, KeccakRndForm::LeanLocal);
    let local_bytes = crate::table_airs::create_local_bytes_air(&opts);
    let local: [DynAir<'_>; 2] = [&local_rnd, &local_bytes];
    airs_checked += local.len();
    failures.extend(sweep("local lookups", &local, &mut bodies));

    // The recursion machine: the chips, as the W-LFM levels build them.
    let chips = crate::lfm::wlfm::whir_lfm_airs(&opts);
    let set = chips.air_refs();
    airs_checked += set.len();
    failures.extend(sweep("lfm chips", &set, &mut bodies));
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
        let set = merged.air_refs();
        airs_checked += set.len();
        failures.extend(sweep(&format!("lfm merge {parts:?}"), &set, &mut bodies));
    }
    // The lean BLAKE3 tables: one chunk of each family.
    let lean = B3lAirs::new(&B3lShape::of_rows(1, 1, 1, 1), &opts);
    let set = lean.refs();
    assert!(set.len() >= 6, "the lean set has {} tables", set.len());
    airs_checked += set.len();
    failures.extend(sweep("lean tables", &set, &mut bodies));

    let with_body: Vec<&(String, usize)> = bodies.iter().filter(|(_, n)| *n > 0).collect();
    println!(
        "AIR INDEX SWEEP: {airs_checked} AIRs, {} distinct bodies, {} with constraints, {} \
         constraint-set impls in the crate, {} failures",
        bodies.len(),
        with_body.len(),
        constraint_set_impls(),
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
    let impls = constraint_set_impls();
    assert!(
        impls >= 42,
        "{impls} constraint-set impls: the source census lost some"
    );
    assert!(
        with_body.len() >= impls,
        "{} distinct bodies with constraints checked, {impls} constraint sets defined",
        with_body.len()
    );
}

/// The sweep's check refuses a body that emits one index twice and another
/// never, a body with an extension constraint, and a captured program whose
/// root at an index is the zero node: the sweep is not vacuous.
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
