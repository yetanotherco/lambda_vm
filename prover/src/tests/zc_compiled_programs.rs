//! The compiled zerocheck's programs (`crypto/math-cuda/zc_programs/`) against
//! the tables they were exported from. A session runs a table's compiled walks
//! only when its live lowered program equals the export word for word; a
//! changed constraint set silently falls back to the interpreter. This test
//! makes that loud: every selected program must still be some table's
//! lowering (and its split parts that table's split).
//!
//! When it fails, regenerate the exports and rebuild:
//!
//! ```text
//! cargo test -p lambda-vm-prover --lib tests::zc_compiled_programs::regenerate -- --ignored --exact
//! ```

use std::collections::HashMap;
use std::path::PathBuf;

use multilinear::fused::Constraints;
use multilinear::gpu_fused::{LoweredFused, lower_fused, lower_fused_grid_split};
use stark::multilinear_air::Uniforms;
use stark::multilinear_table::TableLayout;
use stark::proof::options::ProofOptions;
use stark::traits::AIR;

use super::lean_program_census::vm_airs;
use crate::lfm::b3l_tables::{B3lAirs, B3lShape};
use crate::tables::types::{GoldilocksExtension, GoldilocksField};

type Gl = GoldilocksField;
type Ext3 = GoldilocksExtension;
type DynAir<'a> = &'a dyn AIR<Field = Gl, FieldExtension = Ext3, PublicInputs = ()>;

/// A table's lowering: the whole program and, for a degree-3 one, its split.
struct Lowered {
    label: String,
    full: LoweredFused,
    split: Option<[LoweredFused; 2]>,
}

fn key(l: &LoweredFused) -> u64 {
    math_cuda::argue_fused::compiled::key(&l.nodes, &l.base_consts, l.num_slots)
}

fn lower(air: DynAir<'_>, label: &str) -> Option<Lowered> {
    let layout = TableLayout::<Gl, Ext3>::new(
        air.constraint_program(),
        air.constraints_meta(),
        air.bus_interactions(),
        air.trace_layout().0,
        4,
        Uniforms::default(),
    )
    .ok()?;
    let shape = layout.shape();
    let constraints = Constraints::<Gl>::from_extension(
        &shape.steps_as_ops(),
        shape.root_steps(),
        shape.selector_of_root(),
        shape.degree(),
    )
    .ok()?;
    Some(Lowered {
        label: label.to_string(),
        full: lower_fused(&constraints)?,
        split: lower_fused_grid_split(&constraints),
    })
}

/// Every table the base and the recursion levels argue, lowered.
fn every_table() -> Vec<Lowered> {
    let mut out = Vec::new();
    for (air, label) in vm_airs() {
        out.extend(lower(&*air, label));
    }
    let lfm = crate::lfm::wlfm::whir_lfm_airs(&ProofOptions::default_test_options());
    for (i, air) in lfm.air_refs().into_iter().enumerate() {
        out.extend(lower(air, &format!("LFM#{i}")));
    }
    let opts = ProofOptions::default_test_options();
    let b3l = B3lAirs::new(&B3lShape::of_rows(1, 1, 1, 1), &opts);
    for (i, air) in b3l.refs().into_iter().enumerate() {
        out.extend(lower(air, &format!("B3L#{i}")));
    }
    out
}

fn programs_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../crypto/math-cuda/zc_programs")
}

/// `(key, flags)` of every SELECT line.
fn selected() -> Vec<(String, String)> {
    std::fs::read_to_string(programs_dir().join("SELECT"))
        .expect("zc_programs/SELECT")
        .lines()
        .filter_map(|line| {
            let mut words = line.split('#').next()?.split_ascii_whitespace();
            Some((words.next()?.to_string(), words.next()?.to_string()))
        })
        .collect()
}

/// ★ Every compiled program is still a table's lowering, its split parts
/// that table's split, in order. Host only.
#[test]
fn every_compiled_program_is_a_tables_lowering() {
    let tables = every_table();
    let by_key: HashMap<String, &Lowered> = tables
        .iter()
        .map(|t| (format!("{:016x}", key(&t.full)), t))
        .collect();
    let mut stale = Vec::new();
    for (k, flags) in selected() {
        if flags.contains('t') {
            continue;
        }
        let Some(table) = by_key.get(&k) else {
            stale.push(format!("{k}: no table lowers to it"));
            continue;
        };
        if flags.contains('s') {
            let text = std::fs::read_to_string(programs_dir().join(format!("{k}.split")))
                .expect("a split file");
            let parts: Vec<&str> = text.split_ascii_whitespace().collect();
            let live = table
                .split
                .as_ref()
                .map(|[lo, hi]| vec![format!("{:016x}", key(lo)), format!("{:016x}", key(hi))]);
            if live.as_deref() != Some(&parts.iter().map(|s| s.to_string()).collect::<Vec<_>>()[..])
            {
                stale.push(format!("{k} ({}): its split changed", table.label));
            }
        }
        eprintln!("{k} = {}", table.label);
    }
    assert!(
        stale.is_empty(),
        "compiled zerocheck programs out of date (regenerate, see the module doc): {stale:?}"
    );
}

/// Rewrites every selected program's export from its table's lowering (by
/// the label `every_compiled_program_is_a_tables_lowering` printed, given in
/// SELECT's comment as `# LABEL`). The keys change with the words: update
/// SELECT's keys to the ones this prints, then rebuild.
#[test]
#[ignore = "writes crypto/math-cuda/zc_programs/"]
fn regenerate() {
    use std::fmt::Write as _;
    let tables = every_table();
    let write = |l: &LoweredFused| -> String {
        let k = format!("{:016x}", key(l));
        let mut text = format!("{}\n", l.num_slots);
        for w in &l.nodes {
            write!(text, "{w:x} ").unwrap();
        }
        text.push('\n');
        for w in &l.base_consts {
            write!(text, "{w:x} ").unwrap();
        }
        text.push('\n');
        std::fs::write(programs_dir().join(format!("{k}.zc")), text).unwrap();
        k
    };
    let select = std::fs::read_to_string(programs_dir().join("SELECT")).unwrap();
    for line in select.lines() {
        let Some((_, comment)) = line.split_once('#') else {
            continue;
        };
        let label = comment.split_ascii_whitespace().next().unwrap_or("");
        let Some(table) = tables.iter().find(|t| t.label == label) else {
            continue;
        };
        let k = write(&table.full);
        if let Some([lo, hi]) = &table.split {
            let (lo, hi) = (write(lo), write(hi));
            std::fs::write(
                programs_dir().join(format!("{k}.split")),
                format!("{lo} {hi}\n"),
            )
            .unwrap();
        }
        eprintln!("{label}: {k}");
    }
}
