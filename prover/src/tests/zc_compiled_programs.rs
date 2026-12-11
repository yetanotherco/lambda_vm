//! The compiled zerocheck's programs (`crypto/math-cuda/zc_programs/`) against
//! the tables they were exported from. A session runs a table's compiled walks
//! only when its live lowered program equals the export word for word; a
//! changed constraint set silently falls back to the interpreter. This test
//! makes that loud: every selected program must still be its named table's
//! lowering word for word (and its split parts that table's split).
//!
//! The sampled configuration: layout height parameter 4 and default uniforms;
//! the VM tables of `vm_airs`; the LFM tables at the default test options; the
//! B3L tables of a one-row shape (`B3lShape::of_rows(1, 1, 1, 1)`). A table
//! whose lowering depends on anything else is checked only at these.
//!
//! When it fails, write fresh exports to a scratch directory (nothing in the
//! source tree is touched), copy them over `crypto/math-cuda/zc_programs/`,
//! update SELECT's keys and rebuild:
//!
//! ```text
//! cargo test -p lambda-vm-prover --lib tests::zc_compiled_programs::regenerate -- --ignored --exact
//! ```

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

/// `(key, flags, label)` of every SELECT line (the label is the comment's
/// first word).
fn selected() -> Vec<(String, String, String)> {
    std::fs::read_to_string(programs_dir().join("SELECT"))
        .expect("zc_programs/SELECT")
        .lines()
        .filter_map(|line| {
            let (words, comment) = line.split_once('#').unwrap_or((line, ""));
            let mut words = words.split_ascii_whitespace();
            let label = comment.split_ascii_whitespace().next().unwrap_or("");
            Some((
                words.next()?.to_string(),
                words.next()?.to_string(),
                label.to_string(),
            ))
        })
        .collect()
}

/// An export's words: `(slots, nodes, base constants)`.
fn export(key: &str) -> (usize, Vec<u64>, Vec<u64>) {
    let text = std::fs::read_to_string(programs_dir().join(format!("{key}.zc")))
        .unwrap_or_else(|e| panic!("{key}.zc: {e}"));
    let mut lines = text.lines();
    let slots = lines.next().unwrap().trim().parse().unwrap();
    let mut words = || -> Vec<u64> {
        lines
            .next()
            .unwrap_or("")
            .split_ascii_whitespace()
            .map(|w| u64::from_str_radix(w, 16).unwrap())
            .collect()
    };
    (slots, words(), words())
}

/// Why `live` is not the export `key`, if it is not: its words, its slot
/// count, and every ext3 constant the base one lifted (the walks embed the
/// base word).
fn differs(key: &str, live: &LoweredFused) -> Option<String> {
    let (slots, nodes, consts) = export(key);
    let lifted: Vec<u64> = live.base_consts.iter().flat_map(|&c| [c, 0, 0]).collect();
    if live.ext_consts != lifted {
        return Some(format!(
            "{key}: an ext3 constant is not its base one lifted"
        ));
    }
    (slots != live.num_slots || nodes != live.nodes || consts != live.base_consts)
        .then(|| format!("{key}: the words changed"))
}

/// ★ Every compiled program is its named table's lowering, word for word,
/// its ext3 constants lifted, its split parts that table's split in order.
/// Host only.
#[test]
fn every_compiled_program_is_a_tables_lowering() {
    let tables = every_table();
    let rows = selected();
    assert!(!rows.is_empty(), "zc_programs/SELECT selects nothing");
    let mut stale = Vec::new();
    for (k, flags, label) in rows {
        let named: Vec<&Lowered> = tables.iter().filter(|t| t.label == label).collect();
        let [table] = named[..] else {
            stale.push(format!("{k}: {} tables named {label:?}", named.len()));
            continue;
        };
        if format!("{:016x}", key(&table.full)) != k {
            stale.push(format!(
                "{k} ({label}): the table lowers to {:016x}",
                key(&table.full)
            ));
        }
        stale.extend(differs(&k, &table.full).map(|e| format!("{e} ({label})")));
        if flags.contains('s') {
            let text = std::fs::read_to_string(programs_dir().join(format!("{k}.split")))
                .expect("a split file");
            let parts: Vec<&str> = text.split_ascii_whitespace().collect();
            match (&table.split, &parts[..]) {
                (Some(live), [low, high]) => {
                    for (part, live) in [low, high].into_iter().zip(live) {
                        if format!("{:016x}", key(live)) != *part {
                            stale.push(format!("{k} ({label}): its split changed"));
                        }
                        stale.extend(differs(part, live).map(|e| format!("{e} ({label} split)")));
                    }
                }
                _ => stale.push(format!("{k} ({label}): its split changed")),
            }
        }
        eprintln!("{k} = {label}");
    }
    assert!(
        stale.is_empty(),
        "compiled zerocheck programs out of date (regenerate, see the module doc): {stale:?}"
    );
}

/// Writes every selected program's export from its named table's lowering
/// (SELECT's comment, `# LABEL`) into a scratch directory, never the source
/// tree: the keys change with the words, so copy the files over
/// `zc_programs/`, update SELECT's keys to the ones this prints, then rebuild.
#[test]
#[ignore = "writes fresh exports to a scratch directory"]
fn regenerate() {
    use std::fmt::Write as _;
    let tables = every_table();
    let out = std::env::temp_dir().join(format!("zc_programs-{}", std::process::id()));
    std::fs::create_dir_all(&out).unwrap();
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
        std::fs::write(out.join(format!("{k}.zc")), text).unwrap();
        k
    };
    for (_, _, label) in selected() {
        let Some(table) = tables.iter().find(|t| t.label == label) else {
            continue;
        };
        let k = write(&table.full);
        if let Some([lo, hi]) = &table.split {
            let (lo, hi) = (write(lo), write(hi));
            std::fs::write(out.join(format!("{k}.split")), format!("{lo} {hi}\n")).unwrap();
        }
        eprintln!("{label}: {k}");
    }
    eprintln!("fresh exports in {}", out.display());
}
