//! Differential check of the Lean models in `formal/` against the Rust tables.
//!
//! `formal/export/<table>.json` holds the operations of each Lean row circuit:
//! the constraint polynomials (`assert`) and the bus interactions (`interact`),
//! with variables numbered in Rust column order. For each table with such an
//! export (the `lean_diff_*` tests below) this test evaluates them on random
//! rows next to what the verifier enforces,
//! the captured Rust `ConstraintSet` program and, per interaction of
//! `bus_interactions()`, the multiplicity and LogUp fingerprint expressions of
//! `emit_multiplicity` and `emit_fingerprint` at fixed challenges, and matches
//! them as multisets of functions (Schwartz–Zippel over [`TRIALS`] rows).
//! Direction, multiplicity and fingerprint are matched separately. It also
//! checks that the Lean constraints vanish on honest Rust traces, padding rows
//! included, and that on each honest row the two sides send the same
//! interactions. The random rows are the strong check; the honest rows add
//! readable diagnostics on the cases a test builds by hand. These tables read
//! the current row only; a constraint on another row or an aux column fails in
//! `eval_program_roots`, it is not skipped.
//!
//! `formal/export/bitwise.json` holds the size of the Lean BITWISE table and of
//! each static lookup channel, and a sample of the table: the precomputed
//! columns of sampled rows and the message each channel serves there, checked
//! against `generate_bitwise_row` and the fingerprints of the receivers of
//! `bitwise::bus_interactions()`. Every one of the 2^20 rows is also checked
//! against a transcription of the Lean row function, pinned to the Lean export
//! on the sampled rows.
//!
//! `formal/export/local_bytes.json` is the same check for the LOCAL_BYTES table,
//! against `local_bytes::preprocessed_columns` and the receivers of
//! `local_bytes::bus_interactions()`.
//!
//! `formal/export/keccak_rc.json` holds the whole KECCAK_RC table and
//! `formal/export/decode.json` DECODE's packing samples and three of its table
//! entries, and `formal/export/register_trace.json` a register file with
//! REGISTER's trace on it; their tests say what each is checked against.
//!
//! `formal/export/bus_ids.json` holds the bus ID of each channel in the Lean
//! verifier proofs, checked against `BusId`.
//!
//! Run with `cargo test -p lambda-vm-prover lean_diff -- --nocapture`.

use std::collections::HashMap;

use serde_json::Value;
use stark::constraint_ir::{ConstraintProgram, eval_program_roots};
use stark::constraints::builder::{
    CaptureBuilder, ConstraintBuilder, ConstraintSet, num_base_from_meta,
};
use stark::lookup::{BusInteraction, emit_fingerprint, emit_multiplicity};

use super::test_rng::SplitMix64;
use crate::tables::types::{BusId, FE, FEE, GoldilocksExtension, GoldilocksField};

type Gl = GoldilocksField;
type Gl3 = GoldilocksExtension;

const TRIALS: usize = 64;
/// More alpha powers than any interaction has bus elements. KECCAK_ROUND's two
/// `KECCAK` messages carry 203 each -- the call key's two limbs, the round, and
/// the 200 state bytes -- so 64 is no longer enough.
const MAX_BUS_ELEMENTS: usize = 256;

// =============================================================================
// Lean side: the exported operations
// =============================================================================

enum Expr {
    Var(usize),
    Const(u64),
    Add(Box<Expr>, Box<Expr>),
    Mul(Box<Expr>, Box<Expr>),
}

fn parse_expr(v: &Value) -> Expr {
    match v["type"].as_str().expect("expr type") {
        "var" => Expr::Var(v["index"].as_u64().expect("var index") as usize),
        "const" => Expr::Const(v["value"].as_u64().expect("const value")),
        "add" => Expr::Add(
            Box::new(parse_expr(&v["lhs"])),
            Box::new(parse_expr(&v["rhs"])),
        ),
        "mul" => Expr::Mul(
            Box::new(parse_expr(&v["lhs"])),
            Box::new(parse_expr(&v["rhs"])),
        ),
        other => panic!("unknown expression node {other}"),
    }
}

fn eval(e: &Expr, row: &[FE]) -> FE {
    match e {
        Expr::Var(i) => row[*i],
        Expr::Const(c) => FE::from(*c),
        Expr::Add(a, b) => eval(a, row) + eval(b, row),
        Expr::Mul(a, b) => eval(a, row) * eval(b, row),
    }
}

struct LeanInteract {
    channel: String,
    /// Clean's direction: a pull takes the message from the channel, a push adds it.
    pull: bool,
    mult: Expr,
    msg: Vec<Expr>,
}

struct LeanCircuit {
    columns: usize,
    asserts: Vec<Expr>,
    interacts: Vec<LeanInteract>,
}

fn load_export(name: &str) -> Value {
    let path = format!(
        "{}/../formal/export/{name}.json",
        env!("CARGO_MANIFEST_DIR")
    );
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    serde_json::from_str(&text).expect("json")
}

fn load_lean(name: &str) -> LeanCircuit {
    let json = load_export(name);
    let columns = json["columns"].as_u64().expect("columns") as usize;
    let mut asserts = Vec::new();
    let mut interacts = Vec::new();
    for op in json["operations"].as_array().expect("operations") {
        if let Some(a) = op.get("assert") {
            asserts.push(parse_expr(a));
        } else if let Some(i) = op.get("interact") {
            interacts.push(LeanInteract {
                channel: i["channel"].as_str().expect("channel").to_string(),
                pull: match i["direction"].as_str().expect("direction") {
                    "pull" => true,
                    "push" => false,
                    other => panic!("unknown direction {other}"),
                },
                mult: parse_expr(&i["multiplicity"]),
                msg: i["message"]
                    .as_array()
                    .expect("message")
                    .iter()
                    .map(parse_expr)
                    .collect(),
            });
        } else {
            panic!("unexpected operation {op}");
        }
    }
    LeanCircuit {
        columns,
        asserts,
        interacts,
    }
}

/// Clean channel name → Lambda VM `BusId` (see `tables/types.rs`).
fn bus_id_of(channel: &str) -> u64 {
    let bus = match channel {
        "ARE_BYTES" => BusId::AreBytes,
        "IS_HALF" => BusId::IsHalfword,
        "IS_B20" => BusId::IsB20,
        "MSB8" => BusId::Msb8,
        "MSB16" => BusId::Msb16,
        "ZERO" => BusId::Zero,
        "HWSL" => BusId::Hwsl,
        "BYTE_ALU" => BusId::ByteAlu,
        "ALU" => BusId::Alu,
        "BRANCH" => BusId::Branch,
        "KECCAK_RC" => BusId::KeccakRc,
        "KECCAK" => BusId::Keccak,
        // The local twins of `ARE_BYTES` and `BYTE_ALU`, received by `LOCAL_BYTES`. A chip
        // picks one pair or the other by which bus its group argues on, not by what it asks.
        "LOCAL_ARE_BYTES" => BusId::LocalAreBytes,
        "LOCAL_BYTE_ALU" => BusId::LocalByteAlu,
        // Not a lookup: no table and no output, four chips pushing and pulling. See
        // `formal/LambdaVM/Buses/Reg.lean`.
        "REG" => BusId::Reg,
        // Carries two shapes under one tag -- a read is 24 elements and a write 16 -- which
        // never cancel against each other in logUp: element 8 is `1` on a read and `0` on a
        // write. The model names the read `MEMW_READ`. See `formal/LambdaVM/Buses/Memw.lean`.
        "MEMW" | "MEMW_READ" => BusId::Memw,
        "COMMIT" => BusId::Commit,
        "DECODE" => BusId::Decode,
        "CPU32" => BusId::Cpu32,
        "MEMORY" => BusId::MemoryOp,
        "MEM_WORD" => BusId::MemWord,
        "MEM_WORD_MSG" | "MEM_WORD_ACCESS" => BusId::MemWordMsg,
        "ECALL" => BusId::Ecall,
        other => panic!("unknown channel {other}"),
    };
    bus as u64
}

/// Padding rows are the rows whose multiplicities are all `0`; the honest-row checks cover them
/// only if the trace has some.
fn assert_has_padding(label: &str, honest: &[Vec<FE>], mus: &[usize]) {
    assert!(
        honest
            .iter()
            .any(|r| mus.iter().all(|&mu| r[mu] == FE::zero())),
        "[{label}] the trace has padding rows"
    );
}

// =============================================================================
// Rust side: constraints and interactions as the verifier evaluates them
// =============================================================================

/// The LogUp challenges the fingerprints are taken at: `z` and the powers of `α`.
struct Challenges {
    z: FEE,
    alphas: Vec<FEE>,
}

fn random_fee(rng: &mut SplitMix64) -> FEE {
    FEE::new([
        FE::from(rng.next_u64()),
        FE::from(rng.next_u64()),
        FE::from(rng.next_u64()),
    ])
}

impl Challenges {
    fn random(rng: &mut SplitMix64) -> Self {
        let z = random_fee(rng);
        let alpha = random_fee(rng);
        let alphas = (0..=MAX_BUS_ELEMENTS as u64)
            .map(|k| alpha.pow(k))
            .collect();
        Challenges { z, alphas }
    }

    /// `z − (bus + α·e₀ + α²·e₁ + …)`, the fingerprint `emit_fingerprint` folds.
    fn fingerprint(&self, bus: u64, elements: &[FE]) -> FEE {
        let terms = elements
            .iter()
            .enumerate()
            .fold(FEE::zero(), |acc, (j, e)| {
                acc + e.to_extension::<Gl3>() * self.alphas[j + 1]
            });
        self.z - FEE::from(bus) - terms
    }
}

/// The multiplicity (root 0) and fingerprint (root 1) of a Rust interaction, captured from the
/// expressions the verifier evaluates.
fn capture_interaction(i: &BusInteraction) -> ConstraintProgram<Gl, Gl3> {
    let mut cb = CaptureBuilder::<Gl, Gl3>::new();
    let m = emit_multiplicity::<Gl, Gl3, _>(&cb, &i.multiplicity, 0);
    cb.emit_base(0, m);
    let fp = emit_fingerprint::<Gl, Gl3, _>(&cb, i, 0);
    cb.emit_ext(1, fp);
    cb.finish(1).0
}

/// `(multiplicity, fingerprint)` of a captured interaction on a row.
fn rust_interaction_at(
    prog: &ConstraintProgram<Gl, Gl3>,
    row: &[FE],
    ch: &Challenges,
) -> (FEE, FEE) {
    let v = eval_program_roots(prog, row, std::slice::from_ref(&ch.z), &ch.alphas);
    (v[0], v[1])
}

/// `(multiplicity, fingerprint)` of a Lean interaction on a row, the message folded as
/// `emit_fingerprint` folds the Rust bus elements.
fn lean_interaction_at(i: &LeanInteract, row: &[FE], ch: &Challenges) -> (FEE, FEE) {
    let msg: Vec<FE> = i.msg.iter().map(|e| eval(e, row)).collect();
    (
        eval(&i.mult, row).to_extension::<Gl3>(),
        ch.fingerprint(bus_id_of(&i.channel), &msg),
    )
}

// =============================================================================
// Matching
// =============================================================================

/// FNV-1a of the label: a seed that differs between tables.
fn seed_of(label: &str) -> u64 {
    label.bytes().fold(0xCBF2_9CE4_8422_2325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01B3)
    })
}

fn random_rows(num_cols: usize, rng: &mut SplitMix64) -> Vec<Vec<FE>> {
    (0..TRIALS)
        .map(|_| (0..num_cols).map(|_| FE::from(rng.next_u64())).collect())
        .collect()
}

/// Greedy multiset matching of fingerprints; returns the unmatched indices on each side.
fn unmatched<K: std::hash::Hash + Eq + Clone>(lean: &[K], rust: &[K]) -> (Vec<usize>, Vec<usize>) {
    let mut pool: HashMap<K, Vec<usize>> = HashMap::new();
    for (j, k) in rust.iter().enumerate() {
        pool.entry(k.clone()).or_default().push(j);
    }
    let mut lean_unmatched = Vec::new();
    for (i, k) in lean.iter().enumerate() {
        match pool.get_mut(k).and_then(|v| v.pop()) {
            Some(_) => {}
            None => lean_unmatched.push(i),
        }
    }
    let rust_unmatched: Vec<usize> = pool.into_values().flatten().collect();
    (lean_unmatched, rust_unmatched)
}

/// A field element as a hashable key; a base value is its embedding.
fn fp(x: &FEE) -> [u64; 3] {
    let v = x.value();
    [
        v[0].canonical_u64(),
        v[1].canonical_u64(),
        v[2].canonical_u64(),
    ]
}

fn fp_base(x: &FE) -> [u64; 3] {
    fp(&x.to_extension::<Gl3>())
}

/// An interaction over the random rows: bus, direction (`true` for a Rust sender, Clean's
/// pull), multiplicity per row, LogUp fingerprint per row.
type InteractionKey = (u64, bool, Vec<[u64; 3]>, Vec<[u64; 3]>);

struct Report {
    lean_asserts_unmatched: Vec<usize>,
    rust_constraints_unmatched: Vec<usize>,
    lean_interacts_unmatched: Vec<String>,
    /// Indices into the Rust interactions.
    rust_interacts_unmatched: Vec<usize>,
}

fn compare<CS: ConstraintSet<Gl, Gl3>>(
    label: &str,
    lean: &LeanCircuit,
    set: &CS,
    interactions: &[BusInteraction],
    num_cols: usize,
    honest_rows: &[Vec<FE>],
) -> Report {
    assert_eq!(lean.columns, num_cols, "[{label}] column count");

    // The Rust constraints as the program the verifier evaluates.
    let meta = set.meta();
    let n = meta.len();
    let mut cb = CaptureBuilder::<Gl, Gl3>::new();
    set.eval(&mut cb);
    let (prog, _) = cb.finish(num_base_from_meta(&meta));
    let rust_roots = |row: &[FE]| eval_program_roots(&prog, row, &[], &[]);

    // Fingerprints over random rows.
    let mut rng = SplitMix64(seed_of(label));
    let rows = random_rows(num_cols, &mut rng);
    let ch = Challenges::random(&mut rng);
    let lean_fp: Vec<Vec<[u64; 3]>> = lean
        .asserts
        .iter()
        .map(|e| rows.iter().map(|r| fp_base(&eval(e, r))).collect())
        .collect();
    let rust_by_row: Vec<Vec<FEE>> = rows.iter().map(|r| rust_roots(r)).collect();
    let rust_fp: Vec<Vec<[u64; 3]>> = (0..n)
        .map(|i| rust_by_row.iter().map(|roots| fp(&roots[i])).collect())
        .collect();
    let (lean_asserts_unmatched, rust_constraints_unmatched) = unmatched(&lean_fp, &rust_fp);

    let lean_ifp: Vec<InteractionKey> = lean
        .interacts
        .iter()
        .map(|i| {
            let evals: Vec<_> = rows
                .iter()
                .map(|r| lean_interaction_at(i, r, &ch))
                .collect();
            (
                bus_id_of(&i.channel),
                i.pull,
                evals.iter().map(|e| fp(&e.0)).collect(),
                evals.iter().map(|e| fp(&e.1)).collect(),
            )
        })
        .collect();
    let rust_progs: Vec<_> = interactions.iter().map(capture_interaction).collect();
    let rust_ifp: Vec<InteractionKey> = interactions
        .iter()
        .zip(&rust_progs)
        .map(|(i, prog)| {
            let evals: Vec<_> = rows
                .iter()
                .map(|r| rust_interaction_at(prog, r, &ch))
                .collect();
            (
                i.bus_id,
                i.is_sender,
                evals.iter().map(|e| fp(&e.0)).collect(),
                evals.iter().map(|e| fp(&e.1)).collect(),
            )
        })
        .collect();
    let (li, ri) = unmatched(&lean_ifp, &rust_ifp);
    let lean_interacts_unmatched = li
        .iter()
        .map(|&i| lean.interacts[i].channel.clone())
        .collect();
    let mut rust_interacts_unmatched = ri;
    rust_interacts_unmatched.sort_unstable();

    // On the honest trace every constraint must vanish: each Lean assert, matched or not, and
    // each Rust constraint. The unmatched Lean asserts are checked here on purpose, rather than
    // skipped: each caller asserts that list is empty, so one reaching this loop is a failure
    // either way, and checking it names the row and the constraint instead of only the count.
    for (r, row) in honest_rows.iter().enumerate() {
        for (i, e) in lean.asserts.iter().enumerate() {
            assert_eq!(
                eval(e, row),
                FE::zero(),
                "[{label}] Lean assert {i} on honest row {r}"
            );
        }
        for (i, v) in rust_roots(row).iter().enumerate() {
            assert_eq!(
                *v,
                FEE::zero(),
                "[{label}] Rust constraint {i} on honest row {r}"
            );
        }
    }

    // On the honest trace the two sides also send the same interactions, row by row: each
    // `(bus, direction, multiplicity, fingerprint)` as a multiset. The random rows above already
    // pin the interactions as polynomials, so this finds nothing they would miss; what it adds
    // is that the cases a test builds by hand -- padding, edge values -- are evaluated as
    // interactions too, and a disagreement is reported at the row that shows it.
    for (r, row) in honest_rows.iter().enumerate() {
        let mut lean_row: Vec<(u64, bool, [u64; 3], [u64; 3])> = lean
            .interacts
            .iter()
            .map(|i| {
                let (m, f) = lean_interaction_at(i, row, &ch);
                (bus_id_of(&i.channel), i.pull, fp(&m), fp(&f))
            })
            .collect();
        let mut rust_row: Vec<(u64, bool, [u64; 3], [u64; 3])> = interactions
            .iter()
            .zip(&rust_progs)
            .map(|(i, prog)| {
                let (m, f) = rust_interaction_at(prog, row, &ch);
                (i.bus_id, i.is_sender, fp(&m), fp(&f))
            })
            .collect();
        lean_row.sort_unstable();
        rust_row.sort_unstable();
        assert!(
            lean_row == rust_row,
            "[{label}] the interactions differ on honest row {r}"
        );
    }

    println!(
        "[{label}] Lean: {} asserts, {} interactions | Rust: {} constraints, {} interactions",
        lean.asserts.len(),
        lean.interacts.len(),
        n,
        interactions.len()
    );
    println!(
        "[{label}] unmatched Lean asserts {:?}, unmatched Rust constraints {:?}, unmatched Lean interactions {:?}, unmatched Rust interactions (bus ids) {:?}",
        lean_asserts_unmatched,
        rust_constraints_unmatched,
        lean_interacts_unmatched,
        rust_interacts_unmatched
            .iter()
            .map(|&j| interactions[j].bus_id)
            .collect::<Vec<_>>()
    );
    Report {
        lean_asserts_unmatched,
        rust_constraints_unmatched,
        lean_interacts_unmatched,
        rust_interacts_unmatched,
    }
}

fn rows_of(trace: &stark::trace::TraceTable<Gl, Gl3>, num_cols: usize) -> Vec<Vec<FE>> {
    (0..trace.num_rows())
        .map(|r| trace.main_table.get_row(r)[..num_cols].to_vec())
        .collect()
}

const EDGE: [u64; 8] = [
    0,
    1,
    0xFF,
    0xFFFF,
    0x7FFF_FFFF_FFFF_FFFF,
    0x8000_0000_0000_0000,
    u64::MAX - 1,
    u64::MAX,
];

// =============================================================================
// Tables
// =============================================================================

/// The bus IDs the Lean verifier proofs use (`Verifier.rustBusId`, exported to
/// `formal/export/bus_ids.json`) are the discriminants of `BusId`.
#[test]
fn lean_diff_bus_ids() {
    let json = load_export("bus_ids");
    let ids = json.as_object().expect("bus_ids");
    assert!(!ids.is_empty(), "no bus IDs exported");
    for (channel, id) in ids {
        let lean = id.as_u64().expect("bus id");
        assert_eq!(lean, bus_id_of(channel), "bus ID of {channel}");
    }
}

#[test]
fn lean_diff_lt() {
    use crate::tables::lt::{
        LtConstraints, LtOperation, bus_interactions, cols, generate_lt_trace,
    };
    let mut rng = SplitMix64(0x17);
    let mut ops = Vec::new();
    for &a in &EDGE {
        for &b in &EDGE {
            for signed in [false, true] {
                for invert in [false, true] {
                    ops.push(LtOperation::new_with_invert(a, b, signed, invert));
                }
            }
        }
    }
    for _ in 0..255 {
        ops.push(LtOperation::new_with_invert(
            rng.next_u64(),
            rng.next_u64(),
            rng.next_u64() & 1 == 1,
            rng.next_u64() & 1 == 1,
        ));
    }
    // Repeated operations: deduplicated rows with μ = 3, and one op split into μ = MU_MAX and
    // μ = 2 rows. 514 distinct rows pad to 1024, so padding rows are checked too.
    for _ in 0..3 {
        ops.push(LtOperation::new_with_invert(5, 7, false, false));
    }
    for _ in 0..crate::tables::types::MU_MAX + 2 {
        ops.push(LtOperation::new_with_invert(1, 2, true, true));
    }
    let trace = generate_lt_trace(&ops);
    let lean = load_lean("lt");
    let interactions = bus_interactions();
    let honest = rows_of(&trace, cols::NUM_COLUMNS);
    assert_has_padding("LT", &honest, &[cols::MU]);
    let report = compare(
        "LT",
        &lean,
        &LtConstraints,
        &interactions,
        cols::NUM_COLUMNS,
        &honest,
    );
    // The Lean model bounds `μ` with the `ARE_BYTES[μ, 0]` pull, as the Rust chip does, so the
    // two agree exactly: no constraint and no interaction is left on one side only.
    assert!(
        report.lean_asserts_unmatched.is_empty(),
        "[LT] Lean-only constraints"
    );
    assert!(
        report.rust_constraints_unmatched.is_empty(),
        "[LT] Rust-only constraints"
    );
    assert!(
        report.lean_interacts_unmatched.is_empty(),
        "[LT] Lean-only interactions"
    );
    assert!(
        report.rust_interacts_unmatched.is_empty(),
        "[LT] Rust-only interactions"
    );
    // The fixture has to contain what this model is about: rows that answer several identical
    // queries at once. Without this the test still passes if `generate_lt_trace` stops
    // deduplicating, and the comment above about `μ = 3` becomes quietly false.
    let dedup_rows = honest
        .iter()
        .filter(|r| r[cols::MU].canonical_u64() > 1)
        .count();
    assert!(dedup_rows >= 2, "[LT] the trace has deduplicated rows");
}

#[test]
fn lean_diff_branch() {
    use crate::tables::branch::{
        BranchConstraints, BranchOperation, bus_interactions, cols, generate_branch_trace,
    };
    let mut rng = SplitMix64(0x5B);
    let mut ops = Vec::new();
    for &pc in &EDGE {
        for &offset in &EDGE {
            for jalr in [false, true] {
                // `register` takes the edge value too: with `jalr`, the base is
                // `register`, so passing a random one there would leave the whole
                // grid testing edges of the `pc` branch only.
                ops.push(BranchOperation::new(pc, offset, pc, jalr));
            }
        }
    }
    // The edges the repack and the mask actually turn on: a sum that wraps past 2^64, so
    // `carry_1 = 1`, once per base so that neither branch's high carry goes untested, and
    // an odd unmasked target, so `MASK_254` clears a bit that was set.
    ops.push(BranchOperation::new(u64::MAX, 2, 0, false));
    ops.push(BranchOperation::new(0, 2, u64::MAX, true));
    ops.push(BranchOperation::new(0, 3, 0, false));
    ops.push(BranchOperation::new(7, 0, 0, false));
    for _ in 0..255 {
        ops.push(BranchOperation::new(
            rng.next_u64(),
            rng.next_u64(),
            rng.next_u64(),
            rng.next_u64() & 1 == 1,
        ));
    }
    // Repeated operations: deduplicated rows with μ = 3, and one op split into μ = MU_MAX and
    // μ = 2 rows. The distinct count is not a power of two, so the trace has padding rows.
    for _ in 0..3 {
        ops.push(BranchOperation::new(5, 7, 0, false));
    }
    for _ in 0..crate::tables::types::MU_MAX + 2 {
        ops.push(BranchOperation::new(1, 2, 3, true));
    }
    let trace = generate_branch_trace(&ops);
    let lean = load_lean("branch");
    let interactions = bus_interactions();
    let honest = rows_of(&trace, cols::NUM_COLUMNS);
    assert_has_padding("BRANCH", &honest, &[cols::MU]);
    let report = compare(
        "BRANCH",
        &lean,
        &BranchConstraints,
        &interactions,
        cols::NUM_COLUMNS,
        &honest,
    );
    // The Lean model follows `spec/main`: `μ` is a byte, both `IS_BYTE` checks are
    // unconditional, and they travel as the one `ARE_BYTES[μ, next_pc_low[1]]` message the
    // Rust chip sends. So the two agree exactly, on both sides.
    assert!(
        report.lean_asserts_unmatched.is_empty(),
        "[BRANCH] Lean-only constraints"
    );
    assert!(
        report.rust_constraints_unmatched.is_empty(),
        "[BRANCH] Rust-only constraints"
    );
    assert!(
        report.lean_interacts_unmatched.is_empty(),
        "[BRANCH] Lean-only interactions"
    );
    assert!(
        report.rust_interacts_unmatched.is_empty(),
        "[BRANCH] Rust-only interactions"
    );
    // Same guard as LT: without rows that answer several identical queries the test passes
    // even if `generate_branch_trace` stops deduplicating, and the μ comment above goes stale.
    let dedup_rows = honest
        .iter()
        .filter(|r| r[cols::MU].canonical_u64() > 1)
        .count();
    assert!(dedup_rows >= 2, "[BRANCH] the trace has deduplicated rows");
}

#[test]
fn lean_diff_eq() {
    use crate::tables::eq::{
        EqConstraints, EqOperation, bus_interactions, cols, generate_eq_trace,
    };
    let mut rng = SplitMix64(0xE0);
    let mut ops = Vec::new();
    for &a in &EDGE {
        for &b in &EDGE {
            for invert in [false, true] {
                ops.push(EqOperation::new(a, b, invert));
            }
        }
    }
    for _ in 0..256 {
        let a = rng.next_u64();
        let b = if rng.next_u64() & 1 == 1 {
            a
        } else {
            rng.next_u64()
        };
        ops.push(EqOperation::new(a, b, rng.next_u64() & 1 == 1));
    }
    let trace = generate_eq_trace(&ops);
    let honest = rows_of(&trace, cols::NUM_COLUMNS);
    assert_has_padding("EQ", &honest, &[cols::MU]);
    let report = compare(
        "EQ",
        &load_lean("eq"),
        &EqConstraints,
        &bus_interactions(),
        cols::NUM_COLUMNS,
        &honest,
    );
    assert!(
        report.lean_asserts_unmatched.is_empty() && report.rust_constraints_unmatched.is_empty(),
        "[EQ] constraints differ"
    );
    assert!(
        report.lean_interacts_unmatched.is_empty() && report.rust_interacts_unmatched.is_empty(),
        "[EQ] interactions differ"
    );
}

#[test]
fn lean_diff_shift() {
    use crate::tables::shift::{
        ShiftConstraints, ShiftOperation, bus_interactions, cols, generate_shift_trace,
    };
    let mut rng = SplitMix64(0x5F);
    let mut ops = Vec::new();
    for &v in &EDGE {
        for s in [
            0u64,
            1,
            15,
            16,
            17,
            31,
            32,
            33,
            47,
            48,
            63,
            64,
            65,
            255,
            256,
            u64::MAX,
        ] {
            for direction in [false, true] {
                for signed in [false, true] {
                    for word in [false, true] {
                        ops.push(ShiftOperation::new(v, s, direction, signed, word));
                    }
                }
            }
        }
    }
    for _ in 0..512 {
        ops.push(ShiftOperation::new(
            rng.next_u64(),
            rng.next_u64(),
            rng.next_u64() & 1 == 1,
            rng.next_u64() & 1 == 1,
            rng.next_u64() & 1 == 1,
        ));
    }
    let trace = generate_shift_trace(&ops);
    let honest = rows_of(&trace, cols::NUM_COLUMNS);
    assert_has_padding("SHIFT", &honest, &[cols::MU]);
    let report = compare(
        "SHIFT",
        &load_lean("shift"),
        &ShiftConstraints,
        &bus_interactions(),
        cols::NUM_COLUMNS,
        &honest,
    );
    assert!(
        report.lean_asserts_unmatched.is_empty() && report.rust_constraints_unmatched.is_empty(),
        "[SHIFT] constraints differ"
    );
    assert!(
        report.lean_interacts_unmatched.is_empty() && report.rust_interacts_unmatched.is_empty(),
        "[SHIFT] interactions differ"
    );
}

/// `Bitwise.row i` of `formal/LambdaVM/Tables/Bitwise.lean`, transcribed: `rowOf` on
/// `i % 2^8`, `i / 2^8 % 2^8`, `i / 2^16 % 16`, with the Lean `sll`/`sllc` and their `z = 0` case.
fn lean_bitwise_row(i: usize) -> [u64; 11] {
    let (x, y, z) = (
        (i % (1 << 8)) as u64,
        (i / (1 << 8) % (1 << 8)) as u64,
        (i / (1 << 16) % 16) as u64,
    );
    let h = x + (1 << 8) * y;
    let sll = if z == 0 { h } else { (h << z) % (1 << 16) };
    let sllc = if z == 0 { 0 } else { h >> (16 - z) };
    let zero = u64::from(x == 0 && y == 0 && z == 0);
    [
        x,
        y,
        z,
        x & y,
        x | y,
        x ^ y,
        x / (1 << 7),
        h / (1 << 15),
        zero,
        sll,
        sllc,
    ]
}

#[test]
fn lean_diff_bitwise() {
    use crate::tables::bitwise::{
        NUM_PRECOMPUTED_COLS, NUM_ROWS, bus_interactions, cols, generate_bitwise_row,
    };
    let json = load_export("bitwise");
    let challenges = Challenges::random(&mut SplitMix64(seed_of("BITWISE")));
    let as_u64s = |v: &Value| -> Vec<u64> {
        v.as_array()
            .expect("array")
            .iter()
            .map(|x| x.as_u64().expect("number"))
            .collect()
    };
    let indices: Vec<usize> = as_u64s(&json["indices"])
        .into_iter()
        .map(|i| i as usize)
        .collect();
    let lean_rows = json["rows"].as_array().expect("rows");
    assert_eq!(
        lean_rows.len(),
        indices.len(),
        "[BITWISE] one row per index"
    );
    assert_eq!(
        json["numRows"].as_u64().expect("numRows") as usize,
        NUM_ROWS,
        "[BITWISE] table size"
    );

    // All 2^20 rows: Rust against the transcribed Lean row function, which the sampled
    // rows below pin to the Lean export.
    for i in 0..NUM_ROWS {
        assert_eq!(
            generate_bitwise_row(i),
            lean_bitwise_row(i),
            "[BITWISE] row {i}"
        );
    }

    // The precomputed columns of every sampled row.
    let rust_rows: Vec<Vec<FE>> = indices
        .iter()
        .zip(lean_rows)
        .map(|(&i, lean)| {
            let rust = generate_bitwise_row(i);
            assert_eq!(as_u64s(lean), rust.to_vec(), "[BITWISE] row {i}");
            assert_eq!(
                as_u64s(lean),
                lean_bitwise_row(i).to_vec(),
                "[BITWISE] transcription of the Lean row function, row {i}"
            );
            let mut row = vec![FE::zero(); cols::NUM_COLUMNS];
            for (c, v) in rust.iter().enumerate().take(NUM_PRECOMPUTED_COLS) {
                row[c] = FE::from(*v);
            }
            row
        })
        .collect();

    // Every Lean channel is a bus with BITWISE receivers serving the same messages, and
    // every BITWISE receiver belongs to a Lean channel.
    let interactions = bus_interactions();
    let mut receivers: HashMap<u64, Vec<&BusInteraction>> = HashMap::new();
    for i in &interactions {
        assert!(!i.is_sender, "[BITWISE] only receives");
        receivers.entry(i.bus_id).or_default().push(i);
    }
    let channels = json["channels"].as_array().expect("channels");
    let mut seen: Vec<u64> = Vec::new();
    for ch in channels {
        let name = ch["channel"].as_str().expect("channel");
        let bus = bus_id_of(name);
        assert!(
            !seen.contains(&bus),
            "[BITWISE] channel {name} exported twice"
        );
        seen.push(bus);
        let rust = receivers
            .get(&bus)
            .unwrap_or_else(|| panic!("[BITWISE] no Rust receiver for {name}"));
        // One table entry per row and receiver: BYTE_ALU serves three per row.
        assert_eq!(
            ch["size"].as_u64().expect("size") as usize,
            NUM_ROWS * rust.len(),
            "[BITWISE] size of {name}"
        );
        let messages = ch["messages"].as_array().expect("messages");
        assert_eq!(
            messages.len(),
            indices.len(),
            "[BITWISE] {name}: one message list per sampled row"
        );
        // The messages as the LogUp fingerprints the receivers emit.
        let progs: Vec<_> = rust.iter().map(|&r| capture_interaction(r)).collect();
        for ((&i, row), lean) in indices.iter().zip(&rust_rows).zip(messages) {
            let mut lean: Vec<[u64; 3]> = lean
                .as_array()
                .expect("messages of a row")
                .iter()
                .map(|m| {
                    let elements: Vec<FE> = as_u64s(m).into_iter().map(FE::from).collect();
                    fp(&challenges.fingerprint(bus, &elements))
                })
                .collect();
            let mut rust: Vec<[u64; 3]> = progs
                .iter()
                .map(|p| fp(&rust_interaction_at(p, row, &challenges).1))
                .collect();
            lean.sort_unstable();
            rust.sort_unstable();
            assert_eq!(lean, rust, "[BITWISE] {name} at row {i}");
        }
    }
    let mut rust_buses: Vec<u64> = receivers.keys().copied().collect();
    rust_buses.sort_unstable();
    seen.sort_unstable();
    assert_eq!(
        seen, rust_buses,
        "[BITWISE] Lean channels vs Rust receivers"
    );
    println!(
        "[BITWISE] {NUM_ROWS} rows against the row function, {} sampled rows, {} channels, {} receivers: exact match",
        indices.len(),
        seen.len(),
        interactions.len()
    );
}

#[test]
fn lean_diff_bytewise() {
    use crate::tables::bytewise::{
        BytewiseOperation, bus_interactions, cols, generate_bytewise_trace,
    };
    use crate::tables::types::alu_op;
    use stark::constraints::builder::EmptyConstraints;
    const OPS: [u8; 3] = [alu_op::AND, alu_op::OR, alu_op::XOR];
    let mut rng = SplitMix64(0x2B);
    let mut ops = Vec::new();
    for &a in &EDGE {
        for &b in &EDGE {
            for op in OPS {
                ops.push(BytewiseOperation::new(a, b, op));
            }
        }
    }
    for _ in 0..512 {
        ops.push(BytewiseOperation::new(
            rng.next_u64(),
            rng.next_u64(),
            OPS[(rng.next_u64() % 3) as usize],
        ));
    }
    // Repeats, so `dedup_rows` sums multiplicities and the honest trace holds rows with `μ > 1`;
    // the 300 copies also cross `MU_MAX`, so one operation becomes two rows, `μ = 255` and
    // `μ = 45`. Honest rows only face the constraint check, and this chip has no arithmetic
    // constraints: the interactions, `μ` included, are matched on the random rows of `compare`.
    for _ in 0..300 {
        ops.push(BytewiseOperation::new(
            0xDEAD_BEEF,
            0x0123_4567,
            alu_op::XOR,
        ));
    }
    let trace = generate_bytewise_trace(&ops);
    let honest = rows_of(&trace, cols::NUM_COLUMNS);
    assert_has_padding("BYTEWISE", &honest, &[cols::MU]);
    let report = compare(
        "BYTEWISE",
        &load_lean("bytewise"),
        &EmptyConstraints,
        &bus_interactions(),
        cols::NUM_COLUMNS,
        &honest,
    );
    assert!(
        report.lean_asserts_unmatched.is_empty() && report.rust_constraints_unmatched.is_empty(),
        "[BYTEWISE] constraints differ"
    );
    assert!(
        report.lean_interacts_unmatched.is_empty() && report.rust_interacts_unmatched.is_empty(),
        "[BYTEWISE] interactions differ"
    );
}

#[test]
fn lean_diff_mul() {
    use crate::tables::mul::{
        MulConstraints, MulOperation, bus_interactions, cols, generate_mul_trace,
    };
    let mut rng = SplitMix64(0x3D);
    let mut ops = Vec::new();
    for &a in &EDGE {
        for &b in &EDGE {
            for lhs_signed in [false, true] {
                for rhs_signed in [false, true] {
                    // `wants_hi` picks which half the ALU message asks for, which is what
                    // separates MUL from MULH, MULHU and MULHSU on one row.
                    for wants_hi in [false, true] {
                        ops.push((MulOperation::new(a, lhs_signed, b, rhs_signed), wants_hi));
                    }
                }
            }
        }
    }
    for _ in 0..512 {
        ops.push((
            MulOperation::new(
                rng.next_u64(),
                rng.next_u64() & 1 == 1,
                rng.next_u64(),
                rng.next_u64() & 1 == 1,
            ),
            rng.next_u64() & 1 == 1,
        ));
    }
    // Repeats on one operation, asking for both halves, so the honest trace holds a row with
    // `μ_lo > 1` and `μ_hi > 1` at once. Honest rows only face the constraint check, none of
    // whose constraints reads `μ`: the multiplicities, `μ_lo + μ_hi` on every range check
    // included, are matched on the random rows of `compare`.
    for _ in 0..200 {
        let op = MulOperation::new(0x0123_4567_89AB_CDEF, true, 0xFEDC_BA98_7654_3210, true);
        ops.push((op.clone(), false));
        ops.push((op, true));
    }
    let trace = generate_mul_trace(&ops);
    let honest = rows_of(&trace, cols::NUM_COLUMNS);
    assert_has_padding("MUL", &honest, &[cols::MU_LO, cols::MU_HI]);
    let report = compare(
        "MUL",
        &load_lean("mul"),
        &MulConstraints,
        &bus_interactions(),
        cols::NUM_COLUMNS,
        &honest,
    );
    assert!(
        report.lean_asserts_unmatched.is_empty() && report.rust_constraints_unmatched.is_empty(),
        "[MUL] constraints differ"
    );
    assert!(
        report.lean_interacts_unmatched.is_empty() && report.rust_interacts_unmatched.is_empty(),
        "[MUL] interactions differ"
    );
}

#[test]
fn lean_diff_dvrm() {
    use crate::tables::dvrm::{
        DvrmConstraints, DvrmOperation, bus_interactions, cols, generate_dvrm_trace,
    };
    let mut rng = SplitMix64(0x4F);
    let mut ops = Vec::new();
    for &n in &EDGE {
        for &d in &EDGE {
            for signed in [false, true] {
                // `wants_remainder` is what makes one chip serve DIV and REM, and DIVU and REMU.
                for wants_remainder in [false, true] {
                    ops.push((DvrmOperation::new(n, d, signed), wants_remainder));
                }
            }
        }
    }
    // The two cases the chip special-cases, named rather than left to chance: division by zero,
    // where the quotient is forced to 2^64 - 1, and the signed overflow -2^63 / -1, which wraps.
    for &(n, d, signed) in &[
        (7u64, 0u64, false),
        (7, 0, true),
        (i64::MIN as u64, u64::MAX, true),
        (i64::MIN as u64, 1, true),
    ] {
        for wants_remainder in [false, true] {
            ops.push((DvrmOperation::new(n, d, signed), wants_remainder));
        }
    }
    for _ in 0..512 {
        ops.push((
            DvrmOperation::new(rng.next_u64(), rng.next_u64(), rng.next_u64() & 1 == 1),
            rng.next_u64() & 1 == 1,
        ));
    }
    // As in MUL: repeats on one operation asking for both results, so the honest trace holds a
    // row with `μ_q > 1` and `μ_r > 1`. As there, the multiplicities are matched on the random
    // rows of `compare`, not on these.
    for _ in 0..200 {
        let op = DvrmOperation::new(0x0123_4567_89AB_CDEF, 0x0000_0000_1234_5678, true);
        ops.push((op.clone(), false));
        ops.push((op, true));
    }
    let trace = generate_dvrm_trace(&ops);
    let honest = rows_of(&trace, cols::NUM_COLUMNS);
    assert_has_padding("DVRM", &honest, &[cols::MU_Q, cols::MU_R]);
    let report = compare(
        "DVRM",
        &load_lean("dvrm"),
        &DvrmConstraints,
        &bus_interactions(),
        cols::NUM_COLUMNS,
        &honest,
    );
    assert!(
        report.lean_asserts_unmatched.is_empty() && report.rust_constraints_unmatched.is_empty(),
        "[DVRM] constraints differ"
    );
    assert!(
        report.lean_interacts_unmatched.is_empty() && report.rust_interacts_unmatched.is_empty(),
        "[DVRM] interactions differ"
    );
}

/// MEMW_R, the residual register table. The model's `circuit` proves the row; this pins the
/// six constraints and the six interactions against the Rust on the random rows, including the
/// two shapes `MEMW` carries under one tag, which `formal/LambdaVM/Buses/Memw.lean` explains,
/// and evaluates both on an honest trace with every kind of row: read, write, keep-alive and
/// padding.
#[test]
fn lean_diff_memw_r() {
    use crate::tables::gpack::TraceForm;
    use crate::tables::register_residual::{
        RegRow, ResidualConstraints, bus_interactions, cols, generate_residual_trace_segments_as,
    };

    let mut rng = SplitMix64(0xB1);
    let mut rows: Vec<RegRow> = vec![
        // A read, a write and a keep-alive, so the honest rows hold each kind. Steps vary: 1 is
        // the smallest a row can take, and one step has a non-zero high limb.
        RegRow::residual(2 * 5, 1_000, [7, 0], [3, 0], 999, true),
        RegRow::residual(
            2 * 9,
            5_000_000,
            [0, 1],
            [u32::MAX, 0],
            5_000_000 - (1 << 20),
            false,
        ),
        RegRow::keep_alive(2 * 31, 5_000, [42, 99], 4_999),
        // x0 and the two high registers, whose base addresses are the far ends of the span.
        RegRow::residual(0, 77, [0, 0], [0, 0], 76, true),
        RegRow::residual(2 * 254, 2_000, [1, 2], [3, 4], 1_500, false),
        RegRow::keep_alive(2 * 255, 3_000, [u32::MAX, u32::MAX], 2_999),
    ];
    // Random accesses after the edges: nine, so the fifteen rows pad to sixteen and the
    // trace holds a padding row.
    for _ in 0..9 {
        let reg = (rng.next_u64() % 32) * 2;
        let ts = 10_000_000 + rng.next_u64() % 1_000_000;
        let step = 1 + rng.next_u64() % 1_000_000;
        let is_read = rng.next_u64().is_multiple_of(2);
        rows.push(RegRow::residual(
            reg,
            ts,
            [rng.next_u64() as u32, rng.next_u64() as u32],
            [rng.next_u64() as u32, rng.next_u64() as u32],
            ts - step,
            is_read,
        ));
    }
    let trace = generate_residual_trace_segments_as(&[&rows], TraceForm::Wide);
    let lean = load_lean("memw_r");
    let interactions = bus_interactions();
    assert_eq!(interactions.len(), 6, "[MEMW_R] six interactions");
    let honest = rows_of(&trace, cols::NUM_COLUMNS);
    assert_has_padding(
        "MEMW_R",
        &honest,
        &[cols::MU_READ, cols::MU_WRITE, cols::MU_KEEP],
    );
    let report = compare(
        "MEMW_R",
        &lean,
        &ResidualConstraints,
        &interactions,
        cols::NUM_COLUMNS,
        &honest,
    );
    assert!(
        report.lean_asserts_unmatched.is_empty(),
        "[MEMW_R] Lean-only constraints"
    );
    assert!(
        report.rust_constraints_unmatched.is_empty(),
        "[MEMW_R] Rust-only constraints"
    );
    assert!(
        report.lean_interacts_unmatched.is_empty(),
        "[MEMW_R] Lean-only interactions"
    );
    assert!(
        report.rust_interacts_unmatched.is_empty(),
        "[MEMW_R] Rust-only interactions"
    );
    // Each of the three row kinds really is in the trace, so the honest-row checks cover each.
    for (name, col) in [
        ("read", cols::MU_READ),
        ("write", cols::MU_WRITE),
        ("keep", cols::MU_KEEP),
    ] {
        assert!(
            honest.iter().any(|r| r[col].canonical_u64() == 1),
            "[MEMW_R] no {name} row in the trace"
        );
    }
}

/// LOCAL_BYTES, checked the way BITWISE is: every row of `preprocessed_columns` against a
/// transcription of the Lean row function, the sampled rows of the export against both, and
/// every Lean channel against the fingerprints of the Rust receivers on the same bus.
#[test]
fn lean_diff_local_bytes() {
    use crate::tables::local_bytes::{
        NUM_PRECOMPUTED_COLS, NUM_ROWS, bus_interactions, cols, preprocessed_columns,
    };
    let json = load_export("local_bytes");
    let challenges = Challenges::random(&mut SplitMix64(seed_of("LOCAL_BYTES")));
    let as_u64s = |v: &Value| -> Vec<u64> {
        v.as_array()
            .expect("array")
            .iter()
            .map(|x| x.as_u64().expect("number"))
            .collect()
    };
    // `LocalBytes.row`: `x = i % 2^8`, `y = i / 2^8 % 2^8`, then `x ∧ y` and `x ⊕ y`.
    let lean_row = |i: usize| -> [u64; NUM_PRECOMPUTED_COLS] {
        let (x, y) = ((i % 256) as u64, (i / 256 % 256) as u64);
        [x, y, x & y, x ^ y]
    };
    let indices: Vec<usize> = as_u64s(&json["indices"])
        .into_iter()
        .map(|i| i as usize)
        .collect();
    let lean_rows = json["rows"].as_array().expect("rows");
    assert_eq!(
        lean_rows.len(),
        indices.len(),
        "[LOCAL_BYTES] one row per index"
    );
    assert_eq!(
        json["numRows"].as_u64().expect("numRows") as usize,
        NUM_ROWS,
        "[LOCAL_BYTES] table size"
    );

    // All 2^16 rows: Rust against the transcribed Lean row function.
    let columns = preprocessed_columns();
    let rust_row = |i: usize| -> Vec<FE> { columns.iter().map(|c| c[i]).collect() };
    for i in 0..NUM_ROWS {
        let lean: Vec<FE> = lean_row(i).into_iter().map(FE::from).collect();
        assert_eq!(rust_row(i), lean, "[LOCAL_BYTES] row {i}");
    }

    // The precomputed columns of every sampled row, pinned to the export.
    let rust_rows: Vec<Vec<FE>> = indices
        .iter()
        .zip(lean_rows)
        .map(|(&i, lean)| {
            assert_eq!(
                as_u64s(lean),
                lean_row(i).to_vec(),
                "[LOCAL_BYTES] transcription of the Lean row function, row {i}"
            );
            let mut row = vec![FE::zero(); cols::NUM_COLUMNS];
            row[..NUM_PRECOMPUTED_COLS].copy_from_slice(&rust_row(i));
            row
        })
        .collect();

    // Every Lean channel is a bus with LOCAL_BYTES receivers serving the same messages, and
    // every receiver belongs to a Lean channel.
    let interactions = bus_interactions();
    let mut receivers: HashMap<u64, Vec<&BusInteraction>> = HashMap::new();
    for i in &interactions {
        assert!(!i.is_sender, "[LOCAL_BYTES] only receives");
        receivers.entry(i.bus_id).or_default().push(i);
    }
    let channels = json["channels"].as_array().expect("channels");
    let mut seen: Vec<u64> = Vec::new();
    for ch in channels {
        let name = ch["channel"].as_str().expect("channel");
        let bus = bus_id_of(name);
        assert!(
            !seen.contains(&bus),
            "[LOCAL_BYTES] channel {name} exported twice"
        );
        seen.push(bus);
        let rust = receivers
            .get(&bus)
            .unwrap_or_else(|| panic!("[LOCAL_BYTES] no Rust receiver for {name}"));
        // One table entry per row and receiver: LOCAL_BYTE_ALU serves two per row.
        assert_eq!(
            ch["size"].as_u64().expect("size") as usize,
            NUM_ROWS * rust.len(),
            "[LOCAL_BYTES] size of {name}"
        );
        let messages = ch["messages"].as_array().expect("messages");
        assert_eq!(
            messages.len(),
            indices.len(),
            "[LOCAL_BYTES] {name}: one message list per sampled row"
        );
        let progs: Vec<_> = rust.iter().map(|&r| capture_interaction(r)).collect();
        for ((&i, row), lean) in indices.iter().zip(&rust_rows).zip(messages) {
            let mut lean: Vec<[u64; 3]> = lean
                .as_array()
                .expect("messages of a row")
                .iter()
                .map(|m| {
                    let elements: Vec<FE> = as_u64s(m).into_iter().map(FE::from).collect();
                    fp(&challenges.fingerprint(bus, &elements))
                })
                .collect();
            let mut rust: Vec<[u64; 3]> = progs
                .iter()
                .map(|p| fp(&rust_interaction_at(p, row, &challenges).1))
                .collect();
            lean.sort_unstable();
            rust.sort_unstable();
            assert_eq!(lean, rust, "[LOCAL_BYTES] {name} at row {i}");
        }
    }
    let mut rust_buses: Vec<u64> = receivers.keys().copied().collect();
    rust_buses.sort_unstable();
    seen.sort_unstable();
    assert_eq!(
        seen, rust_buses,
        "[LOCAL_BYTES] Lean channels vs Rust receivers"
    );
}

/// REGISTER has no constraints at all -- `create_register_air` in `prover/src/table_airs.rs`
/// builds it with `EmptyConstraints` -- so what there is to compare is the three `REG`
/// interactions, the column count, and the trace itself. The AIR takes `final_pc_ts` as a
/// constant that changes with every proof, so the two sides have to agree on one value: the
/// model exports at `REGISTER.exportFinalPcTs`, repeated here.
///
/// The trace is `generate_trace` on the register file and `final_ts` map the export carries,
/// and it is compared cell by cell with `REGISTER.traceRow` on the same inputs: that is what
/// ties `padding_cancels` and the `IS_PC` lemmas, which are about `traceRow`, to the Rust. The
/// same rows are then the honest rows of `compare`, so the three interactions are evaluated on
/// the real rows, the PC row and the padding included.
#[test]
fn lean_diff_register() {
    use stark::constraints::builder::EmptyConstraints;

    use crate::tables::register::inrow::{NUM_ROWS, bus_interactions, cols, generate_trace};
    use crate::tables::register::{NUM_REGISTERS, WORDS_PER_REGISTER};

    // `LambdaVM.REGISTER.exportFinalPcTs`. Neither 0 nor 1: `1` is the initial token's
    // timestamp, so a constant equal to it would hide a swap between the two pulls.
    const FINAL_PC_TS: u64 = 1_234_567;

    let json = load_export("register_trace");
    let as_u64s = |v: &Value| -> Vec<u64> {
        v.as_array()
            .expect("array")
            .iter()
            .map(|x| x.as_u64().expect("number"))
            .collect()
    };
    assert_eq!(
        json["numRows"].as_u64(),
        Some(NUM_ROWS as u64),
        "[REGISTER] numRows"
    );
    assert_eq!(
        json["numRegisters"].as_u64(),
        Some(NUM_REGISTERS as u64),
        "[REGISTER] numRegisters"
    );
    let pc_row = json["pcRow"].as_u64().expect("pcRow") as usize;
    let words = NUM_REGISTERS * WORDS_PER_REGISTER;
    let to_u32s = |v: &Value| -> Vec<u32> {
        as_u64s(v)
            .into_iter()
            .map(|x| u32::try_from(x).expect("a word"))
            .collect()
    };
    let init = to_u32s(&json["init"]);
    let fini = to_u32s(&json["fini"]);
    assert_eq!(init.len(), words, "[REGISTER] init words");
    assert_eq!(fini.len(), words, "[REGISTER] fini words");
    let final_ts_map: HashMap<u64, Option<u64>> = json["finalTs"]
        .as_array()
        .expect("finalTs")
        .iter()
        .map(|e| (e[0].as_u64().expect("register"), e[1].as_u64()))
        .collect();
    assert_eq!(
        final_ts_map.len(),
        NUM_REGISTERS,
        "[REGISTER] one final_ts per register"
    );
    assert!(
        final_ts_map.values().any(Option::is_none) && final_ts_map.values().any(Option::is_some),
        "[REGISTER] both branches of the final_ts fallback"
    );
    let final_ts = |reg: u64| -> Option<u64> {
        *final_ts_map
            .get(&reg)
            .unwrap_or_else(|| panic!("[REGISTER] no final_ts for x{reg}"))
    };

    let trace = generate_trace(&init, &fini, &final_ts);
    let honest = rows_of(&trace, cols::NUM_COLUMNS);
    assert_eq!(
        honest.len(),
        NUM_ROWS,
        "[REGISTER] 34 registers padded to 64"
    );

    // Cell by cell against `REGISTER.traceRow`.
    let lean_rows = json["rows"].as_array().expect("rows");
    assert_eq!(lean_rows.len(), NUM_ROWS, "[REGISTER] exported rows");
    for (r, (lean, rust)) in lean_rows.iter().zip(&honest).enumerate() {
        let lean: Vec<FE> = as_u64s(lean).into_iter().map(FE::from).collect();
        assert_eq!(
            &lean, rust,
            "[REGISTER] row {r}: traceRow against generate_trace"
        );
    }
    // What the lemmas about `traceRow` rest on, read off the Rust trace: `IS_PC` is one on the
    // PC's row and nowhere else, and every padding row is all zero but `TS = 1`.
    assert_eq!(pc_row, 33, "[REGISTER] the PC's row");
    for (r, row) in honest.iter().enumerate() {
        let expected = u64::from(r == pc_row);
        assert_eq!(
            row[cols::IS_PC].canonical_u64(),
            expected,
            "[REGISTER] row {r}: IS_PC"
        );
    }
    let padding: Vec<FE> = [0, 0, 0, 0, 0, 0, 1].into_iter().map(FE::from).collect();
    for (r, row) in honest.iter().enumerate().skip(NUM_REGISTERS) {
        assert_eq!(row, &padding, "[REGISTER] padding row {r}");
    }

    let lean = load_lean("register");
    let interactions = bus_interactions(FINAL_PC_TS);
    assert_eq!(interactions.len(), 3, "[REGISTER] three REG interactions");
    let report = compare(
        "REGISTER",
        &lean,
        &EmptyConstraints,
        &interactions,
        cols::NUM_COLUMNS,
        &honest,
    );
    assert!(
        report.lean_asserts_unmatched.is_empty(),
        "[REGISTER] Lean-only constraints"
    );
    assert!(
        report.rust_constraints_unmatched.is_empty(),
        "[REGISTER] Rust-only constraints"
    );
    assert!(
        report.lean_interacts_unmatched.is_empty(),
        "[REGISTER] Lean-only interactions"
    );
    assert!(
        report.rust_interacts_unmatched.is_empty(),
        "[REGISTER] Rust-only interactions"
    );
}

/// KECCAK_ROUND is the largest chip modelled: 1,480 columns, 141 constraints and 1,011
/// interactions, against DVRM's 35. The trace below mixes six operations and pads to 256 rows,
/// so the padding row is checked without being asked for.
#[test]
fn lean_diff_keccak_round() {
    use crate::tables::keccak_rnd::{
        KeccakRndConstraints, KeccakRndForm, KeccakRoundOperation, bus_interactions_for, cols,
        generate_keccak_rnd_trace,
    };
    use executor::vm::instruction::execution::keccak_f1600;

    let mut rng = SplitMix64(0xC5);
    let mut ops = Vec::new();
    // Saturated and empty states: the parity chain, the rotation carries and chi's
    // complement each need an operand that is all ones and one that is all zeros, which a
    // random state reaches on no byte.
    for seed in [0u64, u64::MAX] {
        let input = [seed; 25];
        let mut output = input;
        keccak_f1600(&mut output);
        ops.push(KeccakRoundOperation {
            timestamp: 4,
            input,
            output,
        });
    }
    for _ in 0..4 {
        let input: [u64; 25] = std::array::from_fn(|_| rng.next_u64());
        let mut output = input;
        keccak_f1600(&mut output);
        ops.push(KeccakRoundOperation {
            timestamp: rng.next_u64(),
            input,
            output,
        });
    }
    // Six ops at 24 rows each is 144, which pads to 256: the trace has padding rows without
    // being asked for them.
    let trace = generate_keccak_rnd_trace(&ops);
    let lean = load_lean("keccak_round");
    // The model is `LeanLocal`, the form `BlockFormat::DEFAULT` runs
    // (`block_whir::format::B3_BASE_KECCAK_RND`): the lean list with each `AreBytes` send on
    // `LocalAreBytes` and each `ByteAlu` send on `LocalByteAlu`. `bus_interactions()` is
    // `Full`, whose 1,031 would leave twenty Rust-only interactions here.
    let interactions = bus_interactions_for(KeccakRndForm::LeanLocal);
    let honest = rows_of(&trace, cols::NUM_COLUMNS);
    assert_has_padding("KECCAK_ROUND", &honest, &[cols::MU]);
    assert_eq!(
        interactions.len(),
        1011,
        "[KECCAK_ROUND] the Lean model is `KeccakRndForm::LeanLocal`: the lean list, which \
         drops the twenty `Cxz_left` byte checks, with each byte send moved to a local bus"
    );
    let report = compare(
        "KECCAK_ROUND",
        &lean,
        &KeccakRndConstraints,
        &interactions,
        cols::NUM_COLUMNS,
        &honest,
    );
    assert!(
        report.lean_asserts_unmatched.is_empty(),
        "[KECCAK_ROUND] Lean-only constraints"
    );
    assert!(
        report.rust_constraints_unmatched.is_empty(),
        "[KECCAK_ROUND] Rust-only constraints"
    );
    assert!(
        report.lean_interacts_unmatched.is_empty(),
        "[KECCAK_ROUND] Lean-only interactions"
    );
    assert!(
        report.rust_interacts_unmatched.is_empty(),
        "[KECCAK_ROUND] Rust-only interactions"
    );
}

/// KECCAK_RC is a preprocessed table, not a row circuit, so there is nothing to match as
/// constraint polynomials: the whole content is which messages the channel serves. The Lean
/// export carries all 32 of them, padding included -- the table is small enough to go whole,
/// unlike BITWISE, which is sampled -- and the message is exactly the nine precomputed columns,
/// so comparing against `generate_row` compares the tables themselves. The receiver is then
/// pinned too: its bus, its direction, the order it packs the columns in, and that it answers
/// `MU` times, by evaluating `bus_interactions()` on every row of the trace.
#[test]
fn lean_diff_keccak_rc() {
    use crate::tables::keccak_rc::{
        NUM_PRECOMPUTED_COLS, NUM_REAL_ROWS, NUM_ROWS, bus_interactions, cols,
        generate_keccak_rc_trace, generate_row, update_multiplicities,
    };
    let json = load_export("keccak_rc");
    let challenges = Challenges::random(&mut SplitMix64(seed_of("KECCAK_RC")));
    let as_u64s = |v: &Value| -> Vec<u64> {
        v.as_array()
            .expect("array")
            .iter()
            .map(|x| x.as_u64().expect("number"))
            .collect()
    };

    // The Lean table holds all `NUM_ROWS` rows, padding included: a padding row answers through
    // the same unconstrained `MU` column as a real one, so its message is on the bus.
    assert_eq!(
        json["numRows"].as_u64().expect("numRows") as usize,
        NUM_ROWS,
        "[KECCAK_RC] table size"
    );

    let channels = json["channels"].as_array().expect("channels");
    assert_eq!(channels.len(), 1, "[KECCAK_RC] one channel");
    let channel = &channels[0];
    assert_eq!(
        channel["channel"].as_str().expect("name"),
        "KECCAK_RC",
        "[KECCAK_RC] channel name"
    );
    assert_eq!(
        channel["size"].as_u64().expect("size") as usize,
        NUM_ROWS,
        "[KECCAK_RC] one message per row"
    );

    // Every row, not a sample.
    let messages = channel["messages"].as_array().expect("messages");
    assert_eq!(messages.len(), NUM_ROWS, "[KECCAK_RC] one entry per row");
    for (round, entry) in messages.iter().enumerate() {
        let per_row = entry.as_array().expect("per-row array");
        assert_eq!(per_row.len(), 1, "[KECCAK_RC] one message per row");
        let lean = as_u64s(&per_row[0]);
        assert_eq!(
            lean.len(),
            NUM_PRECOMPUTED_COLS,
            "[KECCAK_RC] round {round}: message is the precomputed columns"
        );
        assert_eq!(
            lean,
            generate_row(round).to_vec(),
            "[KECCAK_RC] round {round}"
        );
    }

    // The padding rows are the table's too, and they hold what `generate_row` writes for them:
    // the row index in ROUND and a zero constant. `update_multiplicities` leaves their `MU` at
    // zero, but that is the honest generator, not a constraint -- which is why the Lean table
    // serves them.
    let mut trace = generate_keccak_rc_trace();
    update_multiplicities(&mut trace, 7);
    let rows = rows_of(&trace, cols::NUM_COLUMNS);
    assert_eq!(rows.len(), NUM_ROWS, "[KECCAK_RC] trace height");
    for (i, row) in rows.iter().enumerate().skip(NUM_REAL_ROWS) {
        assert_eq!(
            row[cols::ROUND],
            FE::from(i as u64),
            "[KECCAK_RC] padding row {i}: ROUND is the row index"
        );
        for b in 0..8 {
            assert_eq!(
                row[cols::RC + b],
                FE::zero(),
                "[KECCAK_RC] padding row {i}, constant byte {b}"
            );
        }
    }
    // The real rows answer as many times as there were keccak ops.
    for (round, row) in rows.iter().enumerate().take(NUM_REAL_ROWS) {
        assert_eq!(
            row[cols::MU],
            FE::from(7u64),
            "[KECCAK_RC] real row {round} carries the lookup count"
        );
    }
    // And every row of the trace, padding included, is the row the Lean table exports.
    for (round, row) in rows.iter().enumerate() {
        let expected = generate_row(round);
        for (col, &value) in expected.iter().enumerate() {
            assert_eq!(
                row[col],
                FE::from(value),
                "[KECCAK_RC] trace row {round}, column {col}"
            );
        }
    }
    // The receiver: one interaction, on the KECCAK_RC bus, receiving. On every row of the
    // trace it answers `MU` times with the message the Lean table exports for that row,
    // compared as the LogUp fingerprint, so the bus and the element order are both pinned.
    let interactions = bus_interactions();
    assert_eq!(interactions.len(), 1, "[KECCAK_RC] one interaction");
    let receiver = &interactions[0];
    assert!(!receiver.is_sender, "[KECCAK_RC] the table receives");
    let bus = bus_id_of("KECCAK_RC");
    assert_eq!(receiver.bus_id, bus, "[KECCAK_RC] bus id");
    let prog = capture_interaction(receiver);
    for (round, (row, entry)) in rows.iter().zip(messages).enumerate() {
        let lean: Vec<FE> = as_u64s(&entry.as_array().expect("per-row array")[0])
            .into_iter()
            .map(FE::from)
            .collect();
        let (mult, rust) = rust_interaction_at(&prog, row, &challenges);
        assert_eq!(
            fp(&rust),
            fp(&challenges.fingerprint(bus, &lean)),
            "[KECCAK_RC] row {round}: the receiver's message"
        );
        assert_eq!(
            fp(&mult),
            fp(&row[cols::MU].to_extension::<Gl3>()),
            "[KECCAK_RC] row {round}: the receiver answers MU times"
        );
    }
}

/// The sixteen fields `DecodeCore.Fields` exports, in its order, as the Rust struct.
fn shrunk_of(v: &[u64], label: &str) -> crate::tables::types::ShrunkDecode {
    // Lean carries the flags as naturals; the Rust struct wants bools, so a flag that is
    // neither 0 nor 1 is a bug in the export rather than a disagreement about packing.
    let flag = |k: usize| -> bool {
        assert!(v[k] < 2, "{label}: flag {k} is {}, not a bit", v[k]);
        v[k] == 1
    };
    let byte = |k: usize| -> u8 {
        assert!(v[k] < 256, "{label}: byte {k} is {}, over 255", v[k]);
        v[k] as u8
    };
    crate::tables::types::ShrunkDecode {
        read_register1: flag(0),
        read_register2: flag(1),
        write_register: flag(2),
        word_instr: flag(3),
        alu: flag(4),
        add: flag(5),
        sub: flag(6),
        memory: flag(7),
        branch: flag(8),
        ecall: flag(9),
        rs1: byte(10),
        rs2: byte(11),
        rd: byte(12),
        half_instruction_length: byte(13),
        alu_flags: byte(14),
        mem_flags: byte(15),
    }
}

/// DECODE's `packed_decode` against `ShrunkDecode::pack`, and its bus message against the
/// chip's receiver.
///
/// The chip has no constraints, its five value columns are preprocessed from the program
/// rather than computed, and its one bus interaction carries them. Two things are left to
/// hold. The packing is the one piece of arithmetic it does, and the one CPU and CPU32 undo
/// with constraints; the samples are the Lean side's: each flag alone, each byte field at its
/// edges, all of them at once, and pseudo-random mixtures. And the message: for a few
/// entries the export takes the message out of `DECODE.table` itself, and the receiver
/// `bus_interactions()` builds must send the same one, so its bus, its direction, the order of
/// its five elements and its multiplicity are pinned. The first entry's elements are pairwise
/// distinct, so a permuted `Msg` shows.
#[test]
fn lean_diff_decode() {
    use crate::tables::decode::{bus_interactions, cols};

    let json = load_export("decode");
    let samples = json["samples"].as_array().expect("samples");
    assert!(
        samples.len() >= 100,
        "[DECODE] expected the full sample set, got {}",
        samples.len()
    );
    let as_u64s = |v: &Value| -> Vec<u64> {
        v.as_array()
            .expect("array")
            .iter()
            .map(|x| x.as_u64().expect("number"))
            .collect()
    };

    for (i, sample) in samples.iter().enumerate() {
        let v = as_u64s(sample);
        assert_eq!(
            v.len(),
            17,
            "[DECODE] sample {i}: sixteen fields and the packed value"
        );
        assert_eq!(
            shrunk_of(&v, &format!("[DECODE] sample {i}")).pack(),
            v[16],
            "[DECODE] sample {i}: ShrunkDecode::pack disagrees with DecodeCore.pack"
        );
    }

    // The receiver.
    let interactions = bus_interactions();
    assert_eq!(interactions.len(), 1, "[DECODE] one interaction");
    let receiver = &interactions[0];
    assert!(!receiver.is_sender, "[DECODE] the table receives");
    let bus = bus_id_of("DECODE");
    assert_eq!(receiver.bus_id, bus, "[DECODE] bus id");
    let prog = capture_interaction(receiver);
    let challenges = Challenges::random(&mut SplitMix64(seed_of("DECODE")));

    let entries = json["entries"].as_array().expect("entries");
    assert!(entries.len() >= 3, "[DECODE] expected the entry samples");
    for (i, entry) in entries.iter().enumerate() {
        let v = as_u64s(&entry["entry"]);
        assert_eq!(
            v.len(),
            20,
            "[DECODE] entry {i}: pc, imm and sixteen fields"
        );
        let channel = &entry["channel"];
        assert_eq!(
            channel["channel"].as_str().expect("name"),
            "DECODE",
            "[DECODE] entry {i}: channel name"
        );
        let lean: Vec<FE> = as_u64s(&channel["messages"][0][0])
            .into_iter()
            .map(FE::from)
            .collect();
        assert_eq!(lean.len(), 5, "[DECODE] entry {i}: five bus elements");

        // A row laid out by hand in `decode.rs`'s columns for this entry, answering three
        // times. It is not taken from `generate_decode_trace`; `lean_diff_decode_program`
        // reads the generator's table through the same columns, but does not compare it
        // with these entries.
        let mut row = vec![FE::zero(); cols::NUM_COLUMNS];
        row[cols::PC_0] = FE::from(v[0]);
        row[cols::PC_1] = FE::from(v[1]);
        row[cols::IMM_0] = FE::from(v[2]);
        row[cols::IMM_1] = FE::from(v[3]);
        row[cols::PACKED_DECODE] =
            FE::from(shrunk_of(&v[4..], &format!("[DECODE] entry {i}")).pack());
        row[cols::MU] = FE::from(3u64);

        let (mult, rust) = rust_interaction_at(&prog, &row, &challenges);
        assert_eq!(
            fp(&rust),
            fp(&challenges.fingerprint(bus, &lean)),
            "[DECODE] entry {i}: the receiver's message"
        );
        assert_eq!(
            fp(&mult),
            fp(&FE::from(3u64).to_extension::<Gl3>()),
            "[DECODE] entry {i}: the receiver answers MU times"
        );
    }
}

/// `DECODE.Program`'s two hypotheses, on the table the prover builds: every limb is a word
/// and every packed value fits 58 bits (`wellFormed`), and two rows at one `pc` are the same
/// row (`pcFunctional`). `same_pc`, `unpack_of_guarantees` and `bounds_of_guarantees` rest on
/// them, and the model cannot check them itself, since the table is the program.
///
/// The map comes from `instructions_from_elf` on an ELF built here, so the test needs no
/// compiled artifact: two executable segments, one with a nonzero high `pc` limb and a trap
/// word, and a data segment that must not be decoded. The rows past the instructions -- the
/// CPU padding entry and the power-of-two padding -- are all `pc = 1`, which is functional
/// only because no instruction sits there; a map that puts one there must fail the check,
/// and does, so the check is not vacuous.
#[test]
fn lean_diff_decode_program() {
    use crate::tables::decode::{cols, generate_decode_trace, instructions_from_elf};
    use crate::tables::types::ShrunkDecode;
    use executor::elf::{Elf, Segment};
    use executor::vm::instruction::decoding::Instruction;

    // A spread of RV64 words: ALU, immediate, word, multiply, load, store, branch, jump,
    // upper immediate, system.
    let words: Vec<u32> = vec![
        0x0000_0013, // addi x0, x0, 0
        0x0050_0093, // addi x1, x0, 5
        0xfff0_0493, // addi x9, x0, -1
        0x0020_81b3, // add x3, x1, x2
        0x4020_8233, // sub x4, x1, x2
        0x0020_833b, // addw x6, x1, x2
        0x0220_8433, // mul x8, x1, x2
        0x0000_a283, // lw x5, 0(x1)
        0x0050_a023, // sw x5, 0(x1)
        0x0020_8463, // beq x1, x2, 8
        0x0080_00ef, // jal x1, 8
        0x8000_03b7, // lui x7, 0x80000
        0x0000_0073, // ecall
    ];
    let elf = Elf {
        entry_point: 0x1000,
        data: vec![
            Segment {
                base_addr: 0x1000,
                values: words.clone(),
                is_executable: true,
            },
            Segment {
                base_addr: 0x2000,
                values: vec![0xdead_beef; 4],
                is_executable: false,
            },
            Segment {
                base_addr: 0x1_0000_0000,
                values: [words.as_slice(), &[0x0010_0073]].concat(), // and an ebreak
                is_executable: true,
            },
        ],
    };
    let instructions = instructions_from_elf(&elf).expect("the words decode");
    assert!(
        instructions.keys().all(|pc| pc % 4 == 0 && *pc != 1),
        "[DECODE] instruction pcs are word aligned"
    );
    assert!(
        instructions.keys().any(|pc| pc >> 32 != 0),
        "[DECODE] a pc with a nonzero high limb"
    );
    assert!(
        !instructions.keys().any(|pc| (0x2000..0x2010).contains(pc)),
        "[DECODE] the data segment is not decoded"
    );
    assert!(
        !instructions.contains_key(&(0x1_0000_0000 + 4 * words.len() as u64)),
        "[DECODE] the trap word has no entry"
    );

    let (trace, _) = generate_decode_trace(&instructions);
    let rows = rows_of(&trace, cols::NUM_COLUMNS);
    let n = instructions.len();
    assert!(
        rows.len() > n + 1,
        "[DECODE] the trace has power-of-two padding"
    );
    assert_eq!(program_holds(&rows), Ok(()), "[DECODE] the prover's table");
    let padding = rows
        .iter()
        .filter(|r| r[cols::PC_0] == FE::from(1u64) && r[cols::PC_1] == FE::zero())
        .count();
    assert_eq!(
        padding,
        rows.len() - n,
        "[DECODE] every row past the instructions is pc = 1"
    );

    // The negative control: an instruction at pc = 1 collides with the padding entry.
    let mut bad = instructions.clone();
    bad.insert(1, Instruction::parse(0x0050_0093).expect("addi"));
    let (trace, _) = generate_decode_trace(&bad);
    assert!(
        program_holds(&rows_of(&trace, cols::NUM_COLUMNS)).is_err(),
        "[DECODE] an instruction at pc = 1 must break pcFunctional"
    );

    /// `wellFormed` and `pcFunctional` of `DECODE.Program`, on the rows of a DECODE trace.
    fn program_holds(rows: &[Vec<FE>]) -> Result<(), String> {
        let mut at: HashMap<(u64, u64), (u64, u64, u64)> = HashMap::new();
        for (i, r) in rows.iter().enumerate() {
            let c = |k: usize| r[k].canonical();
            for k in [cols::PC_0, cols::PC_1, cols::IMM_0, cols::IMM_1] {
                if c(k) >= 1 << 32 {
                    return Err(format!("row {i}: column {k} is not a word"));
                }
            }
            let packed = c(cols::PACKED_DECODE);
            if packed >= 1 << 58 || ShrunkDecode::unpack(packed).pack() != packed {
                return Err(format!(
                    "row {i}: packed_decode {packed:#x} is not well formed"
                ));
            }
            let value = (c(cols::IMM_0), c(cols::IMM_1), packed);
            if let Some(prev) = at.insert((c(cols::PC_0), c(cols::PC_1)), value)
                && prev != value
            {
                return Err(format!("row {i}: a second entry at its pc"));
            }
        }
        Ok(())
    }
}

/// CPU against `formal/export/cpu.json`, taken at `CPU.exportTsBase`: the 41 constraints and
/// the 24 interactions, and the constraints on an honest trace with one row of each
/// instruction class, a word delegate and padding.
#[test]
fn lean_diff_cpu() {
    use crate::constraints::cpu::CpuConstraints;
    use crate::tables::cpu::{
        CPU_PADDING_PC, CpuOperation, bus_interactions, cols, generate_cpu_trace_inrow_segments_as,
        inrow_cols,
    };
    use crate::tables::decode::DecodeTable;
    use crate::tables::gpack::TraceForm;
    use executor::vm::{
        instruction::decoding::{ArithOp, Comparison, Instruction, LoadStoreWidth},
        logs::Log,
        memory::U64HashMap,
    };

    const TS_BASE: u64 = 4 << 21;
    const PC: u64 = 0x1000;
    let arith = |op| Instruction::Arith {
        dst: 3,
        src1: 1,
        src2: 2,
        op,
    };
    // (instruction, src1, src2, dst, next_pc − pc)
    let cases: Vec<(Instruction, u64, u64, u64, u64)> = vec![
        (arith(ArithOp::Add), 10, 20, 30, 4),
        (arith(ArithOp::Add), u64::MAX, 5, 4, 4),
        (arith(ArithOp::Sub), 5, 7, 5u64.wrapping_sub(7), 4),
        (arith(ArithOp::And), 0xF0F0, 0x0FF0, 0x00F0, 4),
        (arith(ArithOp::SetLessThan), u64::MAX, 1, 1, 4),
        (arith(ArithOp::Mul), 1 << 40, 1 << 30, 0, 4),
        (
            Instruction::ArithImm {
                dst: 3,
                src: 1,
                imm: -1,
                op: ArithOp::Add,
            },
            7,
            0,
            6,
            4,
        ),
        (
            Instruction::Branch {
                src1: 1,
                src2: 2,
                cond: Comparison::Equal,
                offset: 64,
            },
            9,
            9,
            0,
            64,
        ),
        (
            Instruction::Branch {
                src1: 1,
                src2: 2,
                cond: Comparison::LessThan,
                offset: 64,
            },
            9,
            3,
            0,
            4,
        ),
        (
            Instruction::JumpAndLink {
                dst: 1,
                offset: 128,
            },
            0,
            0,
            0,
            128,
        ),
        (
            Instruction::JumpAndLinkRegister {
                base: 5,
                dst: 1,
                offset: 4,
            },
            0x2001,
            0,
            0,
            0,
        ),
        (
            Instruction::Load {
                dst: 3,
                offset: 8,
                base: 1,
                width: LoadStoreWidth::DoubleWord,
            },
            0x8000,
            0,
            0xDEAD_BEEF,
            4,
        ),
        (
            Instruction::Store {
                src: 2,
                offset: -8,
                base: 1,
                width: LoadStoreWidth::Word,
            },
            0x8000,
            0x1234,
            0,
            4,
        ),
        (
            Instruction::ArithW {
                dst: 3,
                src1: 1,
                src2: 2,
                op: ArithOp::Add,
            },
            10,
            20,
            30,
            4,
        ),
        (
            Instruction::LoadUpperImm {
                dst: 3,
                imm: 0x12345,
            },
            0,
            0,
            0,
            4,
        ),
        (
            Instruction::AddUpperImmToPc {
                dst: 3,
                imm: 0x12345,
            },
            0,
            0,
            0,
            4,
        ),
        (Instruction::EcallEbreak, 93, 0, 0, 4),
    ];
    let mut instructions = U64HashMap::default();
    for (i, c) in cases.iter().enumerate() {
        instructions.insert(PC + 4 * i as u64, c.0);
    }
    let decode = DecodeTable::from_instructions(&instructions);
    let ops: Vec<CpuOperation> = cases
        .iter()
        .enumerate()
        .map(|(i, &(instr, src1, src2, dst, step))| {
            let pc = PC + 4 * i as u64;
            let row = decode.row(pc).expect("an instruction");
            let entry = decode.entry(row);
            // The link and the upper-immediate results are functions of `pc` and `imm`.
            let (dst, next_pc) = match instr {
                Instruction::JumpAndLink { .. } => (pc + 4, pc + step),
                Instruction::JumpAndLinkRegister { offset, .. } => {
                    (pc + 4, src1.wrapping_add(offset as u64) & !1)
                }
                Instruction::LoadUpperImm { .. } => (entry.imm, pc + step),
                Instruction::AddUpperImmToPc { .. } => (pc.wrapping_add(entry.imm), pc + step),
                _ => (dst, pc + step),
            };
            let log = Log {
                current_pc: pc,
                next_pc,
                src1_val: src1,
                src2_val: src2,
                dst_val: dst,
            };
            CpuOperation::from_log(&log, 4 * (i as u64 + 1), entry, row)
        })
        .collect();
    let sides = vec![Default::default(); ops.len()];
    let trace = generate_cpu_trace_inrow_segments_as(&[&ops], &[&sides], &decode, TraceForm::Wide);
    let honest = rows_of(&trace, inrow_cols::NUM_COLUMNS_INROW);

    let lean = load_lean("cpu");
    let interactions = bus_interactions(TS_BASE);
    assert_eq!(interactions.len(), 24, "[CPU] 24 interactions");
    let report = compare(
        "CPU",
        &lean,
        &CpuConstraints,
        &interactions,
        inrow_cols::NUM_COLUMNS_INROW,
        &honest,
    );
    assert!(
        report.lean_asserts_unmatched.is_empty(),
        "[CPU] Lean-only constraints"
    );
    assert!(
        report.rust_constraints_unmatched.is_empty(),
        "[CPU] Rust-only constraints"
    );
    assert!(
        report.lean_interacts_unmatched.is_empty(),
        "[CPU] Lean-only interactions"
    );
    assert!(
        report.rust_interacts_unmatched.is_empty(),
        "[CPU] Rust-only interactions"
    );

    // The honest rows cover what the constraints branch on.
    let has = |f: &dyn Fn(&Vec<FE>) -> bool, what: &str| {
        assert!(honest.iter().any(f), "[CPU] the trace has {what}");
    };
    let one = FE::one();
    for (col, what) in [
        (cols::ALU, "an ALU row"),
        (cols::ADD, "an ADD row"),
        (cols::SUB, "a SUB row"),
        (cols::MEMORY, "a MEMORY row"),
        (cols::BRANCH, "a BRANCH row"),
        (cols::ECALL, "an ECALL row"),
        (cols::WORD_INSTR, "a word delegate row"),
        (cols::PC_DOUBLE_READ, "a row reading the pc as rs1"),
        (cols::BRANCH_COND, "a taken branch"),
    ] {
        has(&|r| r[col] == one, what);
    }
    has(
        &|r| r[cols::BRANCH] == one && r[cols::BRANCH_COND] == FE::zero(),
        "a branch not taken",
    );
    has(
        &|r| r[cols::BRANCH] == one && r[cols::MEM_FLAGS] == one,
        "a JAL/JALR row",
    );
    has(
        &|r| {
            r[cols::PC_0] == FE::from(CPU_PADDING_PC)
                && r[cols::HALF_INSTRUCTION_LENGTH] == FE::zero()
        },
        "a padding row",
    );
}

/// HALT against `formal/export/halt.json`: no constraints, 34 interactions. The trace is one
/// row, so the honest rows only say the generator fills the four columns.
#[test]
fn lean_diff_halt() {
    use stark::constraints::builder::EmptyConstraints;

    use crate::tables::halt::{bus_interactions, cols, generate_halt_trace};

    let trace = generate_halt_trace(4 * 1000, 0x1_0000_2004);
    let honest = rows_of(&trace, cols::NUM_COLUMNS);
    assert_eq!(honest.len(), 1, "[HALT] one row");
    assert_eq!(honest[0][cols::TIMESTAMP_0], FE::from(4000u64));
    assert_eq!(honest[0][cols::PC_0], FE::from(0x2004u64));
    assert_eq!(honest[0][cols::PC_1], FE::from(1u64));

    let lean = load_lean("halt");
    let interactions = bus_interactions();
    assert_eq!(interactions.len(), 34, "[HALT] 34 interactions");
    let report = compare(
        "HALT",
        &lean,
        &EmptyConstraints,
        &interactions,
        cols::NUM_COLUMNS,
        &honest,
    );
    assert!(
        report.lean_asserts_unmatched.is_empty(),
        "[HALT] Lean-only constraints"
    );
    assert!(
        report.rust_constraints_unmatched.is_empty(),
        "[HALT] Rust-only constraints"
    );
    assert!(
        report.lean_interacts_unmatched.is_empty(),
        "[HALT] Lean-only interactions"
    );
    assert!(
        report.rust_interacts_unmatched.is_empty(),
        "[HALT] Rust-only interactions"
    );
}

fn assert_same(label: &str, report: &Report) {
    assert!(
        report.lean_asserts_unmatched.is_empty(),
        "[{label}] Lean-only constraints"
    );
    assert!(
        report.rust_constraints_unmatched.is_empty(),
        "[{label}] Rust-only constraints"
    );
    assert!(
        report.lean_interacts_unmatched.is_empty(),
        "[{label}] Lean-only interactions"
    );
    assert!(
        report.rust_interacts_unmatched.is_empty(),
        "[{label}] Rust-only interactions"
    );
}

/// Aligned word addresses for the word-memory tests: the ends of a low range, a high word,
/// and random ones.
fn word_addresses(rng: &mut SplitMix64, n: usize) -> Vec<u64> {
    let mut out = vec![0, 8, (1 << 32) - 8, 1 << 32, 0xFFFF_FFFF_FFFF_FFF8];
    while out.len() < n {
        out.push(rng.next_u64() & !7);
    }
    out
}

/// A timestamp and an earlier one: the smallest step, the largest, and random ones.
fn word_steps(rng: &mut SplitMix64, i: usize) -> (u64, u64) {
    let ts = (1 << 33) + rng.next_u64() % (1 << 40);
    let step = match i {
        0 => 1,
        1 => 1 << 32,
        2 => 1 << 16,
        _ => 1 + rng.next_u64() % (1 << 32),
    };
    (ts, ts - step)
}

#[test]
fn lean_diff_mem_load8() {
    use crate::tables::gpack::TraceForm;
    use crate::tables::mem_load8::{
        Load8Row, MemLoad8Constraints, bus_interactions, cols, generate_mem_load8_trace_segments_as,
    };

    let mut rng = SplitMix64(0xC1);
    let rows: Vec<Load8Row> = word_addresses(&mut rng, 13)
        .into_iter()
        .enumerate()
        .map(|(i, address)| {
            let (ts, old_ts) = word_steps(&mut rng, i);
            let word = if i == 0 { 1 << 32 } else { rng.next_u64() };
            Load8Row::new(address, ts, old_ts, word).expect("row")
        })
        .collect();
    let trace = generate_mem_load8_trace_segments_as(&[&rows], TraceForm::Wide);
    let honest = rows_of(&trace, cols::NUM_COLUMNS);
    assert_has_padding("MEM_LOAD8", &honest, &[cols::MU]);
    let interactions = bus_interactions();
    assert_eq!(interactions.len(), 5, "[MEM_LOAD8] five interactions");
    let report = compare(
        "MEM_LOAD8",
        &load_lean("mem_load8"),
        &MemLoad8Constraints,
        &interactions,
        cols::NUM_COLUMNS,
        &honest,
    );
    assert_same("MEM_LOAD8", &report);
}

#[test]
fn lean_diff_mem_store8() {
    use crate::tables::gpack::TraceForm;
    use crate::tables::mem_store8::{
        MemStore8Constraints, Store8Row, bus_interactions, cols,
        generate_mem_store8_trace_segments_as,
    };

    let mut rng = SplitMix64(0xC2);
    let rows: Vec<Store8Row> = word_addresses(&mut rng, 13)
        .into_iter()
        .enumerate()
        .map(|(i, address)| {
            let (ts, old_ts) = word_steps(&mut rng, i);
            let new = if i == 0 {
                0x0004_0003_0002_0001
            } else {
                rng.next_u64()
            };
            Store8Row::new(address, ts, old_ts, rng.next_u64(), new).expect("row")
        })
        .collect();
    let trace = generate_mem_store8_trace_segments_as(&[&rows], TraceForm::Wide);
    let honest = rows_of(&trace, cols::NUM_COLUMNS);
    assert_has_padding("MEM_STORE8", &honest, &[cols::MU]);
    let interactions = bus_interactions();
    assert_eq!(interactions.len(), 9, "[MEM_STORE8] nine interactions");
    let report = compare(
        "MEM_STORE8",
        &load_lean("mem_store8"),
        &MemStore8Constraints,
        &interactions,
        cols::NUM_COLUMNS,
        &honest,
    );
    assert_same("MEM_STORE8", &report);
}

#[test]
fn lean_diff_memw_w() {
    use crate::tables::gpack::TraceForm;
    use crate::tables::memw_w::{
        MemwWordConstraints, MemwWordRow, MessageKind, bus_interactions, cols,
        generate_memw_w_trace_segments_as,
    };

    let mut rng = SplitMix64(0xC3);
    let rows: Vec<MemwWordRow> = word_addresses(&mut rng, 13)
        .into_iter()
        .enumerate()
        .map(|(i, address)| {
            let (ts, old_ts) = word_steps(&mut rng, i);
            let kind = if i % 2 == 0 {
                MessageKind::Write
            } else {
                MessageKind::Access
            };
            MemwWordRow::new(kind, address, ts, old_ts, rng.next_u64(), rng.next_u64())
                .expect("row")
        })
        .collect();
    let trace = generate_memw_w_trace_segments_as(&[&rows], TraceForm::Wide);
    let honest = rows_of(&trace, cols::NUM_COLUMNS);
    assert_has_padding("MEMW_W", &honest, &[cols::MU_WRITE, cols::MU_ACCESS]);
    for (name, col) in [("write", cols::MU_WRITE), ("access", cols::MU_ACCESS)] {
        assert!(
            honest.iter().any(|r| r[col] == FE::one()),
            "[MEMW_W] no {name} row in the trace"
        );
    }
    let interactions = bus_interactions();
    assert_eq!(interactions.len(), 6, "[MEMW_W] six interactions");
    let report = compare(
        "MEMW_W",
        &load_lean("memw_w"),
        &MemwWordConstraints,
        &interactions,
        cols::NUM_COLUMNS,
        &honest,
    );
    assert_same("MEMW_W", &report);
}

#[test]
fn lean_diff_mem_loadw() {
    use crate::tables::gpack::TraceForm;
    use crate::tables::mem_loadw::{
        LoadWRow, MemLoadWConstraints, bus_interactions, cols, generate_mem_loadw_trace_segments_as,
    };

    let mut rng = SplitMix64(0xC4);
    let mut rows: Vec<LoadWRow> = Vec::new();
    // Every width at every offset that keeps it inside the word, signed and not, on a word
    // whose bytes alternate in sign.
    let word = 0x80_7F_FF_01_80_7F_FF_01u64;
    for (i, address) in word_addresses(&mut rng, 5).into_iter().enumerate() {
        for width in [1u8, 2, 4] {
            for offset in 0..=(8 - u64::from(width)) {
                let (ts, old_ts) = word_steps(&mut rng, i + offset as usize);
                let word = if i == 0 { word } else { rng.next_u64() };
                for signed in [false, true] {
                    rows.push(
                        LoadWRow::new(address + offset, ts, old_ts, width, signed, word)
                            .expect("row"),
                    );
                }
            }
        }
    }
    rows.pop();
    let trace = generate_mem_loadw_trace_segments_as(&[&rows], TraceForm::Wide);
    let honest = rows_of(&trace, cols::NUM_COLUMNS);
    assert_has_padding("MEM_LOADW", &honest, &[cols::MU]);
    let interactions = bus_interactions();
    assert_eq!(interactions.len(), 12, "[MEM_LOADW] twelve interactions");
    let report = compare(
        "MEM_LOADW",
        &load_lean("mem_loadw"),
        &MemLoadWConstraints,
        &interactions,
        cols::NUM_COLUMNS,
        &honest,
    );
    assert_same("MEM_LOADW", &report);
}

#[test]
fn lean_diff_mem_storew() {
    use crate::tables::gpack::TraceForm;
    use crate::tables::mem_storew::{
        MemStoreWConstraints, StoreWRow, bus_interactions, cols,
        generate_mem_storew_trace_segments_as,
    };

    let mut rng = SplitMix64(0xC5);
    let mut rows: Vec<StoreWRow> = Vec::new();
    // Every width at every offset that keeps it inside the word.
    for (i, address) in word_addresses(&mut rng, 5).into_iter().enumerate() {
        for width in [1u8, 2, 4] {
            for offset in 0..=(8 - u64::from(width)) {
                let (ts, old_ts) = word_steps(&mut rng, i + offset as usize);
                rows.push(
                    StoreWRow::new(
                        address + offset,
                        ts,
                        old_ts,
                        width,
                        rng.next_u64(),
                        rng.next_u64(),
                    )
                    .expect("row"),
                );
            }
        }
    }
    let trace = generate_mem_storew_trace_segments_as(&[&rows], TraceForm::Wide);
    let honest = rows_of(&trace, cols::NUM_COLUMNS);
    assert_has_padding("MEM_STOREW", &honest, &[cols::MU]);
    let interactions = bus_interactions();
    assert_eq!(interactions.len(), 11, "[MEM_STOREW] eleven interactions");
    let report = compare(
        "MEM_STOREW",
        &load_lean("mem_storew"),
        &MemStoreWConstraints,
        &interactions,
        cols::NUM_COLUMNS,
        &honest,
    );
    assert_same("MEM_STOREW", &report);
}

#[test]
fn lean_diff_mem_load2w() {
    use crate::tables::gpack::TraceForm;
    use crate::tables::mem_load2w::{
        Load2WRow, MemLoad2WConstraints, bus_interactions, cols,
        generate_mem_load2w_trace_segments_as,
    };

    let mut rng = SplitMix64(0xC6);
    let mut rows: Vec<Load2WRow> = Vec::new();
    // Every width at every offset that crosses, signed and not; the address list holds the
    // last word of a low range, where the second key carries.
    let bases = [0u64, 8, (1 << 32) - 8, 1 << 32, 0x7_FFFF_FFF8];
    for (i, base) in bases.into_iter().enumerate() {
        for width in [2u8, 4, 8] {
            for offset in (9 - u64::from(width))..8 {
                let (ts, old_ts) = word_steps(&mut rng, i + offset as usize);
                let old_ts2 = ts - 1 - rng.next_u64() % (1 << 20);
                let words = if i == 0 {
                    [0x80_7F_FF_01_80_7F_FF_01, 0x7F_80_01_FF_7F_80_01_FF]
                } else {
                    [rng.next_u64(), rng.next_u64()]
                };
                for signed in [false, true] {
                    rows.push(
                        Load2WRow::new(base + offset, ts, [old_ts, old_ts2], width, signed, words)
                            .expect("row"),
                    );
                }
            }
        }
    }
    rows.pop();
    let trace = generate_mem_load2w_trace_segments_as(&[&rows], TraceForm::Wide);
    let honest = rows_of(&trace, cols::NUM_COLUMNS);
    assert_has_padding("MEM_LOAD2W", &honest, &[cols::MU]);
    assert!(
        honest.iter().any(|r| r[cols::CARRY] == FE::one()),
        "[MEM_LOAD2W] no carrying row in the trace"
    );
    let interactions = bus_interactions();
    assert_eq!(interactions.len(), 19, "[MEM_LOAD2W] nineteen interactions");
    let report = compare(
        "MEM_LOAD2W",
        &load_lean("mem_load2w"),
        &MemLoad2WConstraints,
        &interactions,
        cols::NUM_COLUMNS,
        &honest,
    );
    assert_same("MEM_LOAD2W", &report);
}

#[test]
fn lean_diff_mem_store2w() {
    use crate::tables::gpack::TraceForm;
    use crate::tables::mem_store2w::{
        MemStore2WConstraints, Store2WRow, bus_interactions, cols,
        generate_mem_store2w_trace_segments_as,
    };

    let mut rng = SplitMix64(0xC7);
    let mut rows: Vec<Store2WRow> = Vec::new();
    // Every width at every offset that crosses; the address list holds the last word of a
    // low range, where the second key carries.
    let bases = [0u64, 8, (1 << 32) - 8, 1 << 32, 0x7_FFFF_FFF8];
    for (i, base) in bases.into_iter().enumerate() {
        for width in [2u8, 4, 8] {
            for offset in (9 - u64::from(width))..8 {
                let (ts, old_ts) = word_steps(&mut rng, i + offset as usize);
                let old_ts2 = ts - 1 - rng.next_u64() % (1 << 20);
                rows.push(
                    Store2WRow::new(
                        base + offset,
                        ts,
                        [old_ts, old_ts2],
                        width,
                        rng.next_u64(),
                        [rng.next_u64(), rng.next_u64()],
                    )
                    .expect("row"),
                );
            }
        }
    }
    let trace = generate_mem_store2w_trace_segments_as(&[&rows], TraceForm::Wide);
    let honest = rows_of(&trace, cols::NUM_COLUMNS);
    assert_has_padding("MEM_STORE2W", &honest, &[cols::MU]);
    assert!(
        honest.iter().any(|r| r[cols::CARRY] == FE::one()),
        "[MEM_STORE2W] no carrying row in the trace"
    );
    let interactions = bus_interactions();
    assert_eq!(
        interactions.len(),
        21,
        "[MEM_STORE2W] twenty-one interactions"
    );
    let report = compare(
        "MEM_STORE2W",
        &load_lean("mem_store2w"),
        &MemStore2WConstraints,
        &interactions,
        cols::NUM_COLUMNS,
        &honest,
    );
    assert_same("MEM_STORE2W", &report);
}

/// The three kinds of page table against `PAGE_W.exportBase` and `PAGE_W.exportBlock`, the
/// bases the model exports at. No constraints and no honest rows: the interactions are the
/// whole chip.
#[test]
fn lean_diff_page_w() {
    use stark::constraints::builder::EmptyConstraints;

    use crate::tables::page::PageConfig;
    use crate::tables::page_w::{
        PageTable, PageTableKind, bus_interactions, cols, page_table_interactions, zero_cols,
    };

    let page_base = (3u64 << 32) + (1 << 32) - (1 << 18);
    let interactions = bus_interactions(page_base, false).expect("page");
    assert_eq!(interactions.len(), 2, "[PAGE_W] two interactions");
    let report = compare(
        "PAGE_W",
        &load_lean("page_w"),
        &EmptyConstraints,
        &interactions,
        cols::NUM_COLUMNS,
        &[],
    );
    assert_same("PAGE_W", &report);

    let block_base = (5u64 << 32) + (1 << 32) - (1 << 19);
    let private = PageTable {
        kind: PageTableKind::Private,
        base: block_base,
        log_pages: 1,
        first: 0,
    };
    let configs: Vec<PageConfig> = (0..2)
        .map(|k| PageConfig {
            page_base: block_base + (k << 18),
            init_values: None,
            is_private_input: true,
        })
        .collect();
    let interactions = page_table_interactions(&private, &configs).expect("private block");
    assert_eq!(interactions.len(), 6, "[PAGE_P] six interactions");
    let report = compare(
        "PAGE_P",
        &load_lean("page_p"),
        &EmptyConstraints,
        &interactions,
        cols::NUM_COLUMNS,
        &[],
    );
    assert_same("PAGE_P", &report);

    let zero = PageTable {
        kind: PageTableKind::Zero,
        ..private
    };
    let configs: Vec<PageConfig> = (0..2)
        .map(|k| PageConfig::zero_init(block_base + (k << 18)))
        .collect();
    let interactions = page_table_interactions(&zero, &configs).expect("zero block");
    assert_eq!(interactions.len(), 2, "[PAGE_Z] two interactions");
    let report = compare(
        "PAGE_Z",
        &load_lean("page_z"),
        &EmptyConstraints,
        &interactions,
        zero_cols::NUM_COLUMNS,
        &[],
    );
    assert_same("PAGE_Z", &report);
}

/// CPU32 has 33 constraints and 23 interactions, the most of any chip compared here. The rows
/// are built as `Cpu32Operation`s and run through the prover's own `compute_aux`, so the
/// derived columns -- the two sign bits, the extended operands, `rvd` -- are the generator's,
/// not the test's. Where a row takes the `ADD` or `SUB` fast path its `res` must be the true
/// sum or difference, because the carry templates check it; an `ALU` row's `res` is whatever
/// the ALU chip answers, which nothing on this chip constrains, so it is random.
#[test]
fn lean_diff_cpu32() {
    use crate::tables::cpu32::{
        Cpu32Constraints, Cpu32Operation, bus_interactions, cols, generate_cpu32_trace,
    };
    use crate::tables::types::alu_op;

    const SIGNED: u8 = 1 << 5;

    // An operation with `res` filled in from the extended operands when the row takes a fast
    // path. `rv1`/`rv2`/`imm` are what the registers and the decoder hold.
    #[allow(clippy::too_many_arguments)]
    fn op(
        rv1: Option<u64>,
        rv2: Option<u64>,
        imm: u64,
        rd: Option<u8>,
        flags: u8,
        path: char,
        alu_res: u64,
        half: u8,
    ) -> Cpu32Operation {
        let mut o = Cpu32Operation {
            timestamp: 4_000 + u64::from(flags) * 3,
            pc: 0x1000 + u64::from(flags) * 4,
            rs1: 5,
            read_register1: rv1.is_some(),
            rv1: rv1.unwrap_or(0),
            rs2: 6,
            read_register2: rv2.is_some(),
            rv2: rv2.unwrap_or(0),
            imm,
            res: 0,
            rd: rd.unwrap_or(0),
            write_register: rd.is_some(),
            alu: path == 'a',
            alu_flags: flags,
            add: path == '+',
            sub: path == '-',
            half_instruction_length: half,
        };
        let aux = o.compute_aux();
        o.res = match path {
            '+' => aux.arg1.wrapping_add(aux.arg2),
            '-' => aux.arg1.wrapping_sub(aux.arg2),
            _ => alu_res,
        };
        o
    }

    let mut rng = SplitMix64(0xC32);
    let mut ops = vec![
        // ADDW and SUBW on negative low words: both operands sign-extend, and so does res.
        op(
            Some(0x1234_5678_8000_0001),
            Some(0xFFFF_FFFF_FFFF_FFFF),
            0,
            Some(7),
            SIGNED,
            '+',
            0,
            2,
        ),
        op(
            Some(0x0000_0000_7FFF_FFFF),
            Some(0x0000_0000_8000_0000),
            0,
            Some(8),
            SIGNED,
            '-',
            0,
            2,
        ),
        // ADDIW: no second register, a negative immediate in its place.
        op(
            Some(0xDEAD_BEEF_0000_0010),
            None,
            0xFFFF_FFFF_FFFF_FFF0,
            Some(9),
            SIGNED,
            '+',
            0,
            2,
        ),
        // A compressed instruction, half length 1, writing nowhere.
        op(Some(3), Some(4), 0, None, SIGNED, '+', 0, 1),
        // SLLW and SRLW through the ALU: signed and unsigned extension of the inputs.
        op(
            Some(0xAAAA_AAAA_F000_000F),
            Some(31),
            0,
            Some(10),
            alu_op::SHIFTW | SIGNED,
            'a',
            0xFFFF_FFFF_8000_0000,
            2,
        ),
        op(
            Some(0x0000_0001_8000_0000),
            Some(4),
            0,
            Some(11),
            alu_op::SHIFTW | (1 << 6),
            'a',
            0x0000_0000_0800_0000,
            2,
        ),
    ];
    // Nine more, so that fifteen rows leave one padding row in a trace of sixteen.
    for _ in 0..9 {
        let path = ['+', '-', 'a'][(rng.next_u64() % 3) as usize];
        let use_imm = rng.next_u64().is_multiple_of(2);
        let signed = if rng.next_u64().is_multiple_of(2) {
            SIGNED
        } else {
            0
        };
        let rv2 = (!use_imm).then(|| rng.next_u64());
        let imm = if use_imm {
            (rng.next_u64() as i32) as i64 as u64
        } else {
            0
        };
        let flags = if path == 'a' {
            alu_op::SHIFTW | signed
        } else {
            signed
        };
        ops.push(op(
            Some(rng.next_u64()),
            rv2,
            imm,
            Some((rng.next_u64() % 32) as u8),
            flags,
            path,
            (rng.next_u64() as u32 as i32) as i64 as u64,
            2,
        ));
    }

    let trace = generate_cpu32_trace(&ops);
    let lean = load_lean("cpu32");
    let interactions = bus_interactions();
    assert_eq!(interactions.len(), 23, "[CPU32] twenty-three interactions");
    let honest = rows_of(&trace, cols::NUM_COLUMNS);
    assert!(
        honest.len() > ops.len(),
        "[CPU32] the trace has padding rows"
    );
    let report = compare(
        "CPU32",
        &lean,
        &Cpu32Constraints,
        &interactions,
        cols::NUM_COLUMNS,
        &honest,
    );
    assert!(
        report.lean_asserts_unmatched.is_empty(),
        "[CPU32] Lean-only constraints"
    );
    assert!(
        report.rust_constraints_unmatched.is_empty(),
        "[CPU32] Rust-only constraints"
    );
    assert!(
        report.lean_interacts_unmatched.is_empty(),
        "[CPU32] Lean-only interactions"
    );
    assert!(
        report.rust_interacts_unmatched.is_empty(),
        "[CPU32] Rust-only interactions"
    );
    // Each path and both extensions really are in the trace, so the honest-row checks -- every
    // constraint vanishes, every interaction agrees -- cover each. A swapped carry template or a
    // sign gated on the wrong flag is caught on the random rows already.
    for (name, col) in [
        ("ADD", cols::ADD),
        ("SUB", cols::SUB),
        ("ALU", cols::ALU),
        ("signed", cols::SIGNED),
        ("rv1 sign", cols::RV1_SIGN),
        ("res sign", cols::RES_SIGN),
    ] {
        assert!(
            honest.iter().any(|r| r[col].canonical_u64() == 1),
            "[CPU32] no {name} row in the trace"
        );
    }
    assert!(
        honest
            .iter()
            .any(|r| r[cols::MU].canonical_u64() == 1 && r[cols::SIGNED].canonical_u64() == 0),
        "[CPU32] no unsigned row in the trace"
    );
}
