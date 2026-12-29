//! The batched argue (D-BATCH B-2) on the repo's multi-table example: round
//! trips across heights and bins, every negative D-BATCH §7 names, and the
//! mutation tests that show each new verifier check is load-bearing.

use super::*;
/// The block's sponge: the transcript `whir_hash`'s trees are proved under.
pub(super) type DefaultTranscript<E> = crypto::fiat_shamir::default_transcript::DefaultTranscript<
    E,
    crypto::fiat_shamir::transcript_hash::Blake3StdTranscriptHash,
>;
use math::field::{
    extensions_goldilocks::Degree3GoldilocksExtensionField as Ext,
    goldilocks::GoldilocksField as Fp,
};
use multilinear::whir_chain::{ChainFormat, GrindBits};

use crate::constraints::builder::{ConstraintBuilder, ConstraintSet, EmptyConstraints, RowDomain};
use crate::examples::multi_table_lookup::{
    new_add_air_with_lookup, new_cpu_air_with_lookup, new_mul_air_with_lookup,
};
use crate::lookup::{AirWithBuses, AuxiliaryTraceBuildData, NullBoundaryConstraintBuilder};
use crate::proof::options::ProofOptions;
use crate::traits::AIR;

type FE = FieldElement<Fp>;
type ExtE = FieldElement<Ext>;
type Air<CS> = AirWithBuses<Fp, Ext, NullBoundaryConstraintBuilder, (), CS>;
type Proof = BatchedMultiProof<Fp, Ext>;

const SEED: &[u8] = b"batched-argue";

mod double;
mod pack;

fn config(argue: ArgueFormat) -> ChainConfig {
    ChainConfig {
        log_blowup: 2,
        log_folding: 2,
        num_queries: 3,
        grind: GrindBits::default(),
        format: ChainFormat {
            argue,
            ..ChainFormat::DEFAULT
        },
    }
    .with_test_round_form(24)
}

fn batched(bin_log_cells: u8) -> ChainConfig {
    config(ArgueFormat::batched(bin_log_cells))
}

/// The ADD table's own constraint: every row really is an addition.
struct AddConstraints;

impl ConstraintSet<Fp, Ext> for AddConstraints {
    fn max_degree(&self) -> usize {
        1
    }

    fn eval<B: ConstraintBuilder<Fp, Ext>>(&self, b: &mut B) {
        let a = b.main(0, 0);
        let addend = b.main(0, 1);
        let sum = b.main(0, 2);
        b.emit_base(0, a + addend - sum);
    }
}

/// The MUL table's, one degree higher.
struct MulConstraints;

impl ConstraintSet<Fp, Ext> for MulConstraints {
    fn max_degree(&self) -> usize {
        2
    }

    fn eval<B: ConstraintBuilder<Fp, Ext>>(&self, b: &mut B) {
        let a = b.main(0, 0);
        let factor = b.main(0, 1);
        let product = b.main(0, 2);
        b.emit_base(0, a * factor - product);
    }
}

/// The MUL table with a transition too — its multiplicity is the same on
/// every row but the last — so a factor reads the NEXT row: a shifted table,
/// which keeps its claim reduction.
struct ShiftedMulConstraints;

impl ConstraintSet<Fp, Ext> for ShiftedMulConstraints {
    fn max_degree(&self) -> usize {
        2
    }

    fn eval<B: ConstraintBuilder<Fp, Ext>>(&self, b: &mut B) {
        let a = b.main(0, 0);
        let factor = b.main(0, 1);
        let product = b.main(0, 2);
        b.emit_base(0, a * factor - product);
        let mult = b.main(0, 3);
        let next = b.main(1, 3);
        b.emit_base_rows(1, RowDomain::except_last(1), next - mult);
    }
}

struct Airs {
    cpu: Air<EmptyConstraints>,
    add: Air<AddConstraints>,
    mul: Air<MulConstraints>,
    shifted: Air<ShiftedMulConstraints>,
}

fn airs() -> Airs {
    let options = ProofOptions::default_test_options();
    let with = |interactions: &[BusInteraction]| AuxiliaryTraceBuildData {
        interactions: interactions.to_vec(),
    };
    let add_bus = new_add_air_with_lookup(&options);
    let mul_bus = new_mul_air_with_lookup(&options);
    Airs {
        cpu: new_cpu_air_with_lookup(&options),
        add: AirWithBuses::new(
            4,
            with(add_bus.bus_interactions()),
            &options,
            1,
            AddConstraints,
        ),
        mul: AirWithBuses::new(
            4,
            with(mul_bus.bus_interactions()),
            &options,
            1,
            MulConstraints,
        ),
        shifted: AirWithBuses::new(
            4,
            with(mul_bus.bus_interactions()),
            &options,
            1,
            ShiftedMulConstraints,
        ),
    }
}

/// CPU `2^(a+1)` rows (half add, half multiply), ADD `2^(a+pad)` (its adds,
/// then zero rows that add up and receive nothing), MUL `2^a`.
fn columns(a: usize, pad: usize) -> [Vec<Vec<FE>>; 3] {
    let count = 1u64 << a;
    let mut cpu = vec![Vec::new(); 5];
    let mut add = vec![Vec::new(); 4];
    let mut mul = vec![Vec::new(); 4];
    let push = |table: &mut Vec<Vec<FE>>, row: &[FE]| {
        for (column, value) in table.iter_mut().zip(row) {
            column.push(*value);
        }
    };
    for i in 0..count {
        let (x, y) = (FE::from(i + 1), FE::from(3 * i + 7));
        push(&mut cpu, &[FE::one(), FE::zero(), x, y, x + y]);
        push(&mut add, &[x, y, x + y, FE::one()]);
    }
    for _ in count..(count << pad) {
        push(&mut add, &[FE::zero(); 4]);
    }
    for i in 0..count {
        let (x, y) = (FE::from(i + 2), FE::from(5 * i + 3));
        push(&mut cpu, &[FE::zero(), FE::one(), x, y, x * y]);
        push(&mut mul, &[x, y, x * y, FE::one()]);
    }
    [cpu, add, mul]
}

fn table<'a, CS: ConstraintSet<Fp, Ext>>(
    air: &'a Air<CS>,
    columns: &[Vec<FE>],
) -> CommittedTable<'a, Fp, Ext> {
    let num_vars = columns[0].len().trailing_zeros() as usize;
    let owned = columns.to_vec();
    CommittedTable::new(
        air.constraint_program(),
        air.constraints_meta(),
        air.bus_interactions(),
        columns.len(),
        num_vars,
        Uniforms::default(),
        |col| owned[col as usize].clone(),
    )
    .expect("a table")
}

/// CPU, ADD and MUL (or the shifted MUL) over `columns(a, pad)`.
fn tables<'a>(
    airs: &'a Airs,
    cols: &[Vec<Vec<FE>>; 3],
    shifted: bool,
) -> Vec<CommittedTable<'a, Fp, Ext>> {
    vec![
        table(&airs.cpu, &cols[0]),
        table(&airs.add, &cols[1]),
        if shifted {
            table(&airs.shifted, &cols[2])
        } else {
            table(&airs.mul, &cols[2])
        },
    ]
}

fn commit<'a>(
    tables: Vec<CommittedTable<'a, Fp, Ext>>,
    cfg: &ChainConfig,
) -> CommittedTables<'a, Fp, Ext> {
    CommittedTables::commit(tables, cfg).expect("committed")
}

#[test]
fn scoped_rules_default_on_only_on_device() {
    for value in [None, Some(""), Some("1"), Some("other")] {
        assert!(scoped_rules_from_env(Where::Device, value));
        assert!(!scoped_rules_from_env(Where::Host, value));
    }
    for value in ["0", " \t0\n"] {
        assert!(!scoped_rules_from_env(Where::Device, Some(value)));
    }
}

#[test]
fn scoped_table_rules_join_every_program() {
    use front_loaded::{RoundStepper, ScopedBatch, TableRounds, TableRules};
    use std::{sync::mpsc, time::Duration};

    let airs = airs();
    let table = table(&airs.add, &columns(2, 0)[1]);
    let statement = table.statement();
    let n = statement.num_vars;
    let global = [Interaction::new(Affine::factor(0), Affine::factor(1))];
    let local = [Interaction::new(Affine::factor(1), Affine::factor(2))];
    let rho = vec![ExtE::from(3); n];
    let sigma = vec![ExtE::from(5); n];
    let pairs = TablePairs {
        global: Some((&global, &rho)),
        local: Some((&local, &sigma)),
    };
    let beta = ExtE::from(7);
    let lambdas = multilinear::challenge_powers(&ExtE::from(11), 5);
    let xi = vec![ExtE::from(13); n];
    let weights = [xi.as_slice(), rho.as_slice(), sigma.as_slice()];
    let claim = ExtE::zero();
    let degree = ArgueShape::of(&statement).degree;
    let factors = table.trace.factors().unwrap();
    let rules = compile_table_rules(&statement, &pairs, &beta).unwrap();
    let mut eager = TableRounds::new::<Fp, _>(
        rules,
        lambdas.clone(),
        &claim,
        &weights,
        n,
        None,
        None,
        None,
        || Ok(factors.clone()),
    )
    .unwrap();
    let expected = eager.round(degree).unwrap();

    std::thread::scope(|scope| {
        let (allow_finish, wait_to_finish) = mpsc::channel();
        let (joining, started_join) = mpsc::channel();
        let (finished, result) = mpsc::channel();
        let worker_lambdas = &lambdas;
        let worker = scope.spawn(move || {
            let programs = combined_table_program(&statement, &pairs, &beta, worker_lambdas);
            wait_to_finish.recv().unwrap();
            programs
        });
        let lambdas = lambdas.clone();
        scope.spawn(move || {
            joining.send(()).unwrap();
            let message = TableRounds::new_with_rules::<Fp, _>(
                TableRules::Scoped(ScopedBatch {
                    degree,
                    program: worker,
                }),
                lambdas,
                &claim,
                &weights,
                n,
                None,
                None,
                None,
                || Ok(factors),
            )
            .and_then(|mut rounds| rounds.round(degree));
            finished.send(message).unwrap();
        });
        started_join.recv().unwrap();
        let early = result.recv_timeout(Duration::from_millis(25));
        allow_finish.send(()).unwrap();
        assert!(matches!(early, Err(mpsc::RecvTimeoutError::Timeout)));
        assert_eq!(result.recv().unwrap().unwrap(), expected);
    });
}

fn prove(
    committed: &CommittedTables<'_, Fp, Ext>,
    cfg: &ChainConfig,
    faults: ProverFaults,
) -> Proof {
    let mut transcript = DefaultTranscript::<Ext>::new(SEED);
    prove_batched_with(committed, cfg, &mut transcript, None, faults).expect("the prover runs")
}

fn verify_under(
    committed: &CommittedTables<'_, Fp, Ext>,
    statements: &[TableStatement<'_, Fp, Ext>],
    proof: &Proof,
    cfg: &ChainConfig,
    checks: VerifierChecks,
) -> Result<(), MlError> {
    let mut transcript = DefaultTranscript::<Ext>::new(SEED);
    verify_batched_with::<_, _, _>(
        proof,
        statements,
        std::slice::from_ref(committed.groups()[0].layout()),
        std::slice::from_ref(committed.groups()[0].domain()),
        committed.sizes(),
        &ExtE::zero(),
        cfg,
        &mut transcript,
        None,
        false,
        checks,
    )
}

fn verify(
    committed: &CommittedTables<'_, Fp, Ext>,
    proof: &Proof,
    cfg: &ChainConfig,
) -> Result<(), MlError> {
    let statements: Vec<_> = committed.tables().iter().map(|t| t.statement()).collect();
    verify_under(committed, &statements, proof, cfg, VerifierChecks::ALL)
}

fn verify_with_checks(
    committed: &CommittedTables<'_, Fp, Ext>,
    proof: &Proof,
    cfg: &ChainConfig,
    checks: VerifierChecks,
) -> Result<(), MlError> {
    let statements: Vec<_> = committed.tables().iter().map(|t| t.statement()).collect();
    verify_under(committed, &statements, proof, cfg, checks)
}

fn shape(num_vars: usize, input_vars: usize) -> ArgueShape {
    ArgueShape {
        num_vars,
        input_vars,
        degree: 2,
        shifted: false,
        interactions: 1 << (input_vars - num_vars),
    }
}

// ─── the plan ─────────────────────────────────────────────────────────────

/// First-fit in table order (route 2's canonical first-fit, piece 4: no size
/// sort); a table at or over the cap alone; bins in the order they open, each
/// in table order.
#[test]
fn the_plan_packs_first_fit_decreasing() {
    let shapes = [
        shape(3, 4),  // 16 cells
        shape(5, 6),  // 64
        shape(1, 2),  // 4
        shape(4, 5),  // 32
        shape(2, 3),  // 8
        shape(8, 10), // over the cap
        shape(3, 5),  // 32
    ];
    let plan = argue_plan(&shapes, 6); // cap 64
    // Table order (piece 4 dropped the size sort; this pin was left stale):
    // 0 (16) opens a bin, 1 (64) one of its own, 2 (4), 3 (32) and 4 (8) join
    // 0's (60 of 64), 5 alone (over the cap), 6 (32) fits no open bin.
    assert_eq!(plan.bins, vec![vec![0, 2, 3, 4], vec![1], vec![5], vec![6]]);
    assert_eq!(plan.num_vars, 8);
    assert_eq!(plan.degree, 2);
    // A roomy cap puts every table in one bin.
    assert_eq!(
        argue_plan(&shapes, 27).bins,
        vec![vec![0, 1, 2, 3, 4, 5, 6]]
    );
    // A cap of one cell: every table alone, in table order (piece 4).
    assert_eq!(
        argue_plan(&shapes, 0).bins,
        (0..7).map(|t| vec![t]).collect::<Vec<_>>()
    );
}

// ─── round trips ─────────────────────────────────────────────────────────

// ─── negatives: tampered proofs ──────────────────────────────────────────

/// The fixture the tamper tests share: `a = 3`, ADD padded once, one bin —
/// CPU `k = 5`, ADD `k = 4`, MUL `k = 3`, so ladder steps 0..3 have three
/// trees.
fn fixture<'a>(airs: &'a Airs) -> (CommittedTables<'a, Fp, Ext>, Proof, ChainConfig) {
    let cfg = batched(27);
    let committed = commit(tables(airs, &columns(3, 1), false), &cfg);
    let proof = prove(&committed, &cfg, ProverFaults::default());
    verify(&committed, &proof, &cfg).expect("the untampered proof verifies");
    (committed, proof, cfg)
}

fn tampered(tamper: impl FnOnce(&mut Proof)) -> Result<(), MlError> {
    let airs = airs();
    let (committed, mut proof, cfg) = fixture(&airs);
    tamper(&mut proof);
    verify(&committed, &proof, &cfg)
}

#[test]
fn a_wrong_bus_output_is_refused() {
    for t in 0..3 {
        assert!(
            tampered(|p| p.argue.bus_outputs[t].0 += ExtE::one()).is_err(),
            "table {t}'s numerator"
        );
        assert!(
            tampered(|p| p.argue.bus_outputs[t].1 += ExtE::one()).is_err(),
            "table {t}'s denominator"
        );
    }
}

#[test]
fn a_missing_bus_output_is_refused() {
    assert_eq!(
        tampered(|p| {
            p.argue.bus_outputs.pop();
        }),
        Err(MlError::ArgueShapeMismatch { part: "tables" })
    );
}

/// One tree's halves wrong at a mid step of the three-tree bin: that step's
/// residual refuses it, and names the step.
#[test]
fn one_trees_halves_wrong_at_a_mid_step_are_refused() {
    for tree in 0..3 {
        assert_eq!(
            tampered(|p| p.argue.gkr[0].layers[2].halves[tree].p_hi += ExtE::one()),
            Err(MlError::LayerRelationMismatch { layer: 2 }),
            "tree {tree}"
        );
    }
    assert_eq!(
        tampered(|p| {
            p.argue.gkr[0].layers[2].halves.pop();
        }),
        Err(MlError::ArgueShapeMismatch {
            part: "ladder step"
        })
    );
}

#[test]
fn a_wrong_round_value_is_refused() {
    assert_eq!(
        tampered(|p| p.argue.gkr[0].layers[3].sumcheck.rounds[1].evaluations[0] += ExtE::one()),
        Err(MlError::LayerRelationMismatch { layer: 3 }),
        "a GKR round"
    );
    assert_eq!(
        tampered(|p| p.argue.constraint.rounds[1].evaluations[2] += ExtE::one()),
        Err(MlError::BatchMismatch),
        "a constraint round"
    );
}

#[test]
fn one_tables_factor_value_wrong_is_refused() {
    for t in 0..3 {
        assert_eq!(
            tampered(|p| p.argue.factor_values[t][1] += ExtE::one()),
            Err(MlError::BatchMismatch),
            "table {t}"
        );
    }
    assert_eq!(
        tampered(|p| {
            p.argue.factor_values[1].pop();
        }),
        Err(MlError::QueryCountMismatch {
            expected: 4,
            got: 3
        }),
        "a factor value short"
    );
}

/// ADD and MUL have the same shape; their messages swapped are refused.
#[test]
fn swapped_tables_are_refused() {
    let airs = airs();
    let cfg = batched(27);
    // Same heights, so the two are interchangeable in shape.
    let committed = commit(tables(&airs, &columns(3, 0), false), &cfg);
    let proof = prove(&committed, &cfg, ProverFaults::default());
    verify(&committed, &proof, &cfg).expect("honest");
    let mut outputs = proof.clone();
    outputs.argue.bus_outputs.swap(1, 2);
    assert!(verify(&committed, &outputs, &cfg).is_err(), "bus outputs");
    let mut values = proof.clone();
    values.argue.factor_values.swap(1, 2);
    assert!(verify(&committed, &values, &cfg).is_err(), "factor values");
    // And a verifier handed the statements in another order.
    let mut statements: Vec<_> = committed.tables().iter().map(|t| t.statement()).collect();
    statements.swap(1, 2);
    assert!(
        verify_under(&committed, &statements, &proof, &cfg, VerifierChecks::ALL).is_err(),
        "statements"
    );
}

/// A reduction present for an unshifted table, or absent for a shifted one.
#[test]
fn a_reduction_where_the_format_has_none_is_refused() {
    let airs = airs();
    let cfg = batched(27);
    let committed = commit(tables(&airs, &columns(3, 1), true), &cfg);
    let proof = prove(&committed, &cfg, ProverFaults::default());
    let reduce = proof.argue.reduces[2].clone().expect("the shifted table's");
    let mut extra = proof.clone();
    extra.argue.reduces[1] = Some(reduce);
    assert_eq!(
        verify(&committed, &extra, &cfg),
        Err(MlError::ArgueShapeMismatch { part: "reduction" })
    );
    let mut missing = proof.clone();
    missing.argue.reduces[2] = None;
    assert_eq!(
        verify(&committed, &missing, &cfg),
        Err(MlError::ArgueShapeMismatch { part: "reduction" })
    );
}

// ─── negatives: provers that break the format ────────────────────────────

fn faulted(faults: ProverFaults) -> Result<(), MlError> {
    let airs = airs();
    let cfg = batched(27);
    let committed = commit(tables(&airs, &columns(3, 1), false), &cfg);
    let proof = prove(&committed, &cfg, faults);
    verify(&committed, &proof, &cfg)
}

/// A prover padding a short table the `2^Δ` way instead of by `Π X_j`.
#[test]
fn a_table_padded_by_scaling_is_refused() {
    // MUL (n = 3) is the one shorter than `n_max = 4`.
    assert_eq!(
        faulted(ProverFaults {
            scaled_padding: Some(2),
            ..Default::default()
        }),
        Err(MlError::BatchMismatch)
    );
}

/// A table's zerocheck weighted by the suffix of `ξ`, not its prefix.
#[test]
fn a_suffix_of_xi_is_refused() {
    assert_eq!(
        faulted(ProverFaults {
            suffix_xi: Some(2),
            ..Default::default()
        }),
        Err(MlError::BatchMismatch)
    );
}

/// A wrong cross-table weight, and a table claim absorbed wrong.
#[test]
fn a_wrong_weight_or_claim_is_refused() {
    for t in 0..3 {
        assert_eq!(
            faulted(ProverFaults {
                wrong_weight: Some(t),
                ..Default::default()
            }),
            Err(MlError::BatchMismatch),
            "weight of table {t}"
        );
        assert_eq!(
            faulted(ProverFaults {
                tamper_claim: Some(t),
                ..Default::default()
            }),
            Err(MlError::BatchMismatch),
            "claim of table {t}"
        );
    }
}

/// A prover that bins under another cap argues a different partition.
#[test]
fn a_different_bin_partition_is_refused() {
    for cap in [4u8, 0] {
        assert!(
            faulted(ProverFaults {
                bin_log_cells: Some(cap),
                ..Default::default()
            })
            .is_err(),
            "cap {cap}"
        );
    }
}

/// A trace breaking one constraint of a small table, its bus still balanced:
/// only the constraint sumcheck's final equation can see it.
#[test]
fn a_violated_constraint_inside_a_bin_is_refused() {
    let airs = airs();
    let cfg = batched(27);
    let mut cols = columns(3, 1);
    // Row 2 of ADD, and the CPU's send of it, both claim a wrong sum (ADD's
    // `c` is column 2, the CPU's column 4; the columns are column-major).
    cols[1][2][2] += FE::one();
    cols[0][4][2] += FE::one();
    let committed = commit(tables(&airs, &cols, false), &cfg);
    let proof = prove(&committed, &cfg, ProverFaults::default());
    assert_eq!(
        verify(&committed, &proof, &cfg),
        Err(MlError::BatchMismatch)
    );
}

/// One multiplicity off: the bus no longer balances.
#[test]
fn one_bus_multiplicity_off_is_refused() {
    let airs = airs();
    let cfg = batched(27);
    let mut cols = columns(3, 1);
    cols[2][3][1] += FE::one();
    let committed = commit(tables(&airs, &cols, false), &cfg);
    let proof = prove(&committed, &cfg, ProverFaults::default());
    assert_eq!(verify(&committed, &proof, &cfg), Err(MlError::BusImbalance));
}

/// A verifier holding a preprocessed column the proof did not commit.
#[test]
fn a_wrong_preprocessed_column_is_refused() {
    let airs = airs();
    let cfg = batched(27);
    let cols = columns(3, 1);
    let committed = commit(tables(&airs, &cols, false), &cfg);
    let proof = prove(&committed, &cfg, ProverFaults::default());
    let right = vec![Mle::new(cols[1][0].clone()).unwrap()];
    let mut bad = cols[1][0].clone();
    bad[5] += FE::one();
    let wrong = vec![Mle::new(bad).unwrap()];
    let with = |pre: &[Mle<Fp>]| -> Result<(), MlError> {
        let tables = committed.tables();
        let statements = vec![
            tables[0].statement(),
            tables[1].layout().statement_with_preprocessed(pre),
            tables[2].statement(),
        ];
        verify_under(&committed, &statements, &proof, &cfg, VerifierChecks::ALL)
    };
    with(&right).expect("the right copy agrees");
    assert_eq!(
        with(&wrong),
        Err(MlError::PreprocessedMismatch { column: 0 })
    );
}

// ─── the format is the verifier's ────────────────────────────────────────

/// Neither format's prover nor verifier takes the other's config.
#[test]
fn a_proof_under_the_other_format_is_refused() {
    let airs = airs();
    let cols = columns(2, 1);
    let per_table = config(ArgueFormat::PerTable);
    let batch = batched(27);

    let committed = commit(tables(&airs, &cols, false), &per_table);
    let mut t = DefaultTranscript::<Ext>::new(SEED);
    assert_eq!(
        multi_prove_batched(&committed, &per_table, &mut t, None).unwrap_err(),
        MlError::ArgueFormatMismatch,
        "the batched prover under a per-table config"
    );
    let mut t = DefaultTranscript::<Ext>::new(SEED);
    assert_eq!(
        multi_prove(&committed, &batch, &mut t, None).unwrap_err(),
        MlError::ArgueFormatMismatch,
        "the per-table prover under a batched config"
    );

    // A per-table proof, under a verifier configured for the batched argue.
    let mut t = DefaultTranscript::<Ext>::new(SEED);
    let today = multi_prove(&committed, &per_table, &mut t, None).unwrap();
    let statements: Vec<_> = committed.tables().iter().map(|t| t.statement()).collect();
    let run_today = |cfg: &ChainConfig| {
        let mut t = DefaultTranscript::<Ext>::new(SEED);
        multi_verify::<_, _, _>(
            &today,
            &statements,
            std::slice::from_ref(committed.groups()[0].layout()),
            std::slice::from_ref(committed.groups()[0].domain()),
            committed.sizes(),
            &ExtE::zero(),
            cfg,
            &mut t,
            None,
        )
    };
    run_today(&per_table).expect("today's proof verifies today");
    assert_eq!(run_today(&batch), Err(MlError::ArgueFormatMismatch));

    // A batched proof, under a verifier configured for today's argue.
    let committed = commit(tables(&airs, &cols, false), &batch);
    let proof = prove(&committed, &batch, ProverFaults::default());
    verify(&committed, &proof, &batch).expect("verifies batched");
    assert_eq!(
        verify(&committed, &proof, &per_table),
        Err(MlError::ArgueFormatMismatch)
    );
}

/// ★ Default-off: today's format is `PerTable`, and the per-table proof of
/// the example is what it was — the batched module moved no byte of it.
#[test]
fn the_default_format_is_per_table() {
    assert_eq!(ChainFormat::DEFAULT.argue, ArgueFormat::PerTable);
    assert!(ChainFormat::DEFAULT.is_default());
    assert!(
        !ChainFormat {
            argue: ArgueFormat::BATCHED,
            ..ChainFormat::DEFAULT
        }
        .is_default()
    );
    assert_eq!(ArgueFormat::default(), ArgueFormat::PerTable);
}

// ─── mutations: each new check made inert lets its negative through ──────

fn inert(checks: VerifierChecks, tamper: impl FnOnce(&mut Proof)) -> Result<(), MlError> {
    let airs = airs();
    let (committed, mut proof, cfg) = fixture(&airs);
    tamper(&mut proof);
    verify_with_checks(&committed, &proof, &cfg, checks)
}

#[test]
fn the_ladder_residual_is_load_bearing() {
    let checks = VerifierChecks {
        residual: false,
        ..VerifierChecks::ALL
    };
    assert_ne!(
        inert(checks, |p| p.argue.gkr[0].layers[2].halves[1].p_hi +=
            ExtE::one()),
        Err(MlError::LayerRelationMismatch { layer: 2 }),
        "made inert, the step no longer refuses its own tamper"
    );
}

#[test]
fn the_constraint_equation_is_load_bearing() {
    let airs = airs();
    let cfg = batched(27);
    let mut cols = columns(3, 1);
    cols[1][2][2] += FE::one();
    cols[0][4][2] += FE::one();
    let committed = commit(tables(&airs, &cols, false), &cfg);
    let proof = prove(&committed, &cfg, ProverFaults::default());
    let checks = VerifierChecks {
        constraint: false,
        ..VerifierChecks::ALL
    };
    assert_eq!(
        verify_with_checks(&committed, &proof, &cfg, checks),
        Ok(()),
        "made inert, a violated constraint is accepted"
    );
}

#[test]
fn the_bus_balance_is_load_bearing() {
    let airs = airs();
    let cfg = batched(27);
    let mut cols = columns(3, 1);
    cols[2][3][1] += FE::one();
    let committed = commit(tables(&airs, &cols, false), &cfg);
    let proof = prove(&committed, &cfg, ProverFaults::default());
    let checks = VerifierChecks {
        balance: false,
        ..VerifierChecks::ALL
    };
    assert_eq!(
        verify_with_checks(&committed, &proof, &cfg, checks),
        Ok(()),
        "made inert, an unbalanced bus is accepted"
    );
}

#[test]
fn the_reduction_shape_is_load_bearing() {
    let airs = airs();
    let cfg = batched(27);
    let committed = commit(tables(&airs, &columns(3, 1), true), &cfg);
    let mut proof = prove(&committed, &cfg, ProverFaults::default());
    proof.argue.reduces[1] = proof.argue.reduces[2].clone();
    let checks = VerifierChecks {
        reduce_shape: false,
        ..VerifierChecks::ALL
    };
    assert_eq!(
        verify_with_checks(&committed, &proof, &cfg, checks),
        Ok(()),
        "made inert, a reduction the format has no place for is accepted"
    );
}

#[test]
fn the_preprocessed_check_is_load_bearing() {
    let airs = airs();
    let cfg = batched(27);
    let cols = columns(3, 1);
    let committed = commit(tables(&airs, &cols, false), &cfg);
    let proof = prove(&committed, &cfg, ProverFaults::default());
    let mut bad = cols[1][0].clone();
    bad[5] += FE::one();
    let wrong = vec![Mle::new(bad).unwrap()];
    let tables = committed.tables();
    let statements = vec![
        tables[0].statement(),
        tables[1].layout().statement_with_preprocessed(&wrong),
        tables[2].statement(),
    ];
    let checks = VerifierChecks {
        preprocessed: false,
        ..VerifierChecks::ALL
    };
    assert_eq!(
        verify_under(&committed, &statements, &proof, &cfg, checks),
        Ok(()),
        "made inert, a wrong preprocessed column is accepted"
    );
}

// ─── B-3: the card proves the host reference's bytes ─────────────────────

/// Whether a device promises any room (the parent module's probe).
fn a_device() -> bool {
    multilinear::gpu::reserve_budget() > 0
}

/// Whether this process holds a card, by math-cuda's own probe — whatever
/// `multilinear` was built with, unlike [`a_device`], which is `false` in a
/// build whose `multilinear` has no `cuda`.
fn a_card() -> bool {
    #[cfg(feature = "cuda")]
    {
        math_cuda::device::backend().is_ok()
    }
    #[cfg(not(feature = "cuda"))]
    {
        false
    }
}

/// A card in the process that the argue's device paths cannot reach — a stark
/// build without `multilinear/cuda` — would pass every card test's byte checks
/// on the host's fallbacks: each card test refuses it here, not a read-out.
fn a_present_card_is_reachable() {
    if a_card() {
        assert!(
            a_device(),
            "a card is present but the batched argue's device paths are not built \
             (stark's `cuda` does not enable `multilinear/cuda`): it would never be used"
        );
    }
}

/// Held by every test here that sets a process-wide argue switch
/// (`force_argue_*`) or asserts on a process-wide device counter, so no two of
/// them overlap: one test's forced switch moves the other's rounds. (The
/// round slot's On arm, run while another test had Gruen's rounds off, put its
/// GKR rounds on the generic layer path — none through a slot — while both
/// tests' launches landed in the one counter.)
fn card_switches() -> std::sync::MutexGuard<'static, ()> {
    static SWITCHES: std::sync::Mutex<()> = std::sync::Mutex::new(());
    SWITCHES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// ★ D-BATCH B-3's gate: the prover on the card ([`Where::Device`]) proves the
/// host reference's canonical bytes — every tree, ladder step, round and value
/// — with the transcript in the same state after, and the proof verifies.
///
/// The tables are tall enough for the card to take them: CPU 2^13 rows (a tree
/// of 2^14 input cells, the device's tree threshold), ADD 2^13, MUL 2^12, all
/// past the fused rounds' 2^7. On a device the fused sessions and the ladder's
/// device rounds are counted, so the comparison is not of the host with
/// itself; without one it is the host reference against the device path's
/// host fallbacks, and says so.
///
/// ```text
/// cargo test --release -p stark --features cuda,multilinear/cuda --lib -- \
///     multilinear_table::batched::tests::the_card_proves_the_host_references_bytes --exact --nocapture
/// ```
#[test]
fn the_card_proves_the_host_references_bytes() {
    use crypto::fiat_shamir::is_transcript::IsTranscript;

    let _switches = card_switches();
    a_present_card_is_reachable();
    let airs = airs();
    for (a, pad, cap) in [(12usize, 1usize, 27u8), (12, 1, 14), (3, 1, 27)] {
        let cfg = batched(cap);
        let cols = columns(a, pad);
        let run = |at: Where| {
            let committed = commit(tables(&airs, &cols, false), &cfg);
            let fused = multilinear::gpu_fused::fused_sessions();
            let rounds = multilinear::gpu::sumcheck_rounds();
            let gruen = multilinear::gkr_gruen::gruen_layers();
            let mut transcript = DefaultTranscript::<Ext>::new(SEED);
            let proof = prove_batched_on(
                &committed,
                &cfg,
                &mut transcript,
                None,
                ProverFaults::default(),
                at,
            )
            .unwrap_or_else(|e| panic!("{at:?}: {e:?}"));
            verify(&committed, &proof, &cfg).unwrap_or_else(|e| panic!("{at:?}: {e:?}"));
            let fused = multilinear::gpu_fused::fused_sessions() - fused;
            let rounds = multilinear::gpu::sumcheck_rounds() - rounds;
            let gruen = multilinear::gkr_gruen::gruen_layers() - gruen;
            (
                bincode::serialize(&proof).expect("bytes"),
                transcript.state(),
                transcript.sample_field_element(),
                fused,
                rounds,
                gruen,
            )
        };
        let host = run(Where::Host);
        let card = run(Where::Device);
        // The ladder on today's generic layer rounds, not Gruen's: the same
        // bytes again. (Its Gruen count is not asserted: the switch and the
        // counter are the process's, and a test beside this one moves both.)
        multilinear::gkr_gruen::force_argue_gkr_gruen(Some(false));
        let generic = run(Where::Device);
        multilinear::gkr_gruen::force_argue_gkr_gruen(None);
        assert!(
            host.0 == generic.0,
            "a={a} cap={cap}: the generic ladder's bytes differ"
        );
        // A refusal on the card is the host's rounds, never another proof: the
        // fused rounds switched off leave the ladder on the card and the
        // constraint rounds here.
        multilinear::gpu_fused::force_argue_fused(Some(false));
        let declined = run(Where::Device);
        multilinear::gpu_fused::force_argue_fused(None);
        assert_eq!(declined.3, 0, "fused rounds off: no fused session");
        assert!(
            host.0 == declined.0,
            "a={a} cap={cap}: the declined card's bytes differ"
        );
        assert_eq!(host.3, 0, "the host reference ran no fused session");
        eprintln!(
            "batched argue B-3 a={a} pad={pad} cap={cap}: device {} fused sessions, {} device rounds, {} \
             Gruen ladder layers; {} bytes",
            card.3,
            card.4,
            card.5,
            card.0.len()
        );
        if a_device() && a >= 7 {
            assert!(card.3 > 0, "a={a}: the card ran fused sessions");
            assert!(card.4 > 0, "a={a}: the card ran rounds");
            assert!(card.5 > 0, "a={a}: the ladder ran Gruen's rounds");
        }
        assert!(
            host.0 == card.0,
            "a={a} cap={cap}: the canonical bytes differ"
        );
        assert_eq!(host.1, card.1, "a={a} cap={cap}: the transcripts parted");
        assert_eq!(host.2, card.2, "a={a} cap={cap}: the next challenge moved");
    }
}

/// ★ The batched argue on the card with the rounds' sums through a slot
/// (`LAMBDA_VM_ARGUE_ROUND_SLOT`: the GKR ladder's rounds, and a bin's trees
/// queued before their outputs are read) proves the host reference's bytes,
/// with the transcript in the same state after; under `check` every round is
/// compared with today's and none differs. Each GKR round through a slot is
/// one second launch fewer than today's on the card; the fused zerocheck's
/// rounds keep theirs.
///
/// ```text
/// cargo test --release -p stark --features cuda,multilinear/cuda --lib -- \
///     multilinear_table::batched::tests::the_round_slot_proves_the_host_references_bytes --exact --nocapture
/// ```
#[test]
fn the_round_slot_proves_the_host_references_bytes() {
    use crypto::fiat_shamir::is_transcript::IsTranscript;
    use multilinear::round_slot::{self as slot, RoundSlotSetting};

    let _switches = card_switches();
    a_present_card_is_reachable();
    let airs = airs();
    let cfg = batched(27);
    let cols = columns(12, 1);
    let run = |at: Where, setting: RoundSlotSetting| {
        slot::force_argue_round_slot(Some(setting));
        let committed = commit(tables(&airs, &cols, false), &cfg);
        let mut transcript = DefaultTranscript::<Ext>::new(SEED);
        let proof = prove_batched_on(
            &committed,
            &cfg,
            &mut transcript,
            None,
            ProverFaults::default(),
            at,
        )
        .unwrap_or_else(|e| panic!("{at:?} {setting:?}: {e:?}"));
        verify(&committed, &proof, &cfg).unwrap_or_else(|e| panic!("{at:?} {setting:?}: {e:?}"));
        (
            bincode::serialize(&proof).expect("bytes"),
            transcript.state(),
            transcript.sample_field_element(),
        )
    };
    let host = run(Where::Host, RoundSlotSetting::Off);
    // Today's on the card: every round's sums by a second launch.
    let before = slot_counts();
    let today = run(Where::Device, RoundSlotSetting::Off);
    let after = slot_counts();
    slot::force_argue_round_slot(None);
    assert!(host.0 == today.0, "Off: the canonical bytes differ");
    assert_eq!(host.1, today.1, "Off: the transcripts parted");
    let today_seconds = after[3] - before[3];
    assert_eq!(after[0], before[0], "off: no round through a slot");
    for setting in [RoundSlotSetting::On, RoundSlotSetting::Check] {
        let before = slot_counts();
        let card = run(Where::Device, setting);
        let after = slot_counts();
        slot::force_argue_round_slot(None);
        assert!(host.0 == card.0, "{setting:?}: the canonical bytes differ");
        assert_eq!(host.1, card.1, "{setting:?}: the transcripts parted");
        assert_eq!(host.2, card.2, "{setting:?}: the next challenge moved");
        let rounds = after[0] - before[0];
        let seconds = after[3] - before[3];
        eprintln!(
            "batched argue, round slot {setting:?}: {rounds} rounds through slots, {seconds} second \
             launches ({today_seconds} today), {} compared, {} differing; {} bytes",
            after[4] - before[4],
            after[5] - before[5],
            card.0.len()
        );
        if a_device() {
            assert!(
                rounds > 0,
                "{setting:?}: the card's rounds went through slots"
            );
            assert_eq!(after[2], before[2], "{setting:?}: no slot declined");
            if setting == RoundSlotSetting::On {
                assert_eq!(
                    seconds + rounds,
                    today_seconds,
                    "on: each GKR round through a slot is one second launch fewer"
                );
                assert!(
                    seconds > 0,
                    "on: the fused zerocheck kept today's second launch"
                );
            } else {
                assert_eq!(
                    seconds, today_seconds,
                    "check: today's second launch beside every round"
                );
                assert_eq!(after[4] - before[4], rounds, "check: every round compared");
                assert_eq!(after[5], before[5], "check: none differed");
            }
        }
    }
}

/// The round slots' counters: rounds, fall-backs, declines, second launches,
/// rounds compared, differing.
fn slot_counts() -> [u64; 6] {
    #[cfg(feature = "cuda")]
    {
        let c = math_cuda::round_slot::counts();
        [
            c.slot_rounds,
            c.fall_backs,
            c.declines,
            c.second_launches,
            c.checked,
            c.mismatches,
        ]
    }
    #[cfg(not(feature = "cuda"))]
    [0; 6]
}

// ─── The ladder residual is load-bearing for a FALSE statement ──

/// An unbalanced bus (one MUL multiplicity off), table 1's output numerator
/// replaced by the value that balances it, its ladder run on the true tree:
/// refused by step 0's residual alone, and accepted with that one check off.
#[test]
fn a_balancing_output_is_refused_by_the_residual_alone() {
    let airs = airs();
    let cfg = batched(27);
    let mut cols = columns(3, 1);
    cols[2][3][1] += FE::one();
    let committed = commit(tables(&airs, &cols, false), &cfg);
    let honest = prove(&committed, &cfg, ProverFaults::default());
    assert_eq!(
        verify(&committed, &honest, &cfg),
        Err(MlError::BusImbalance),
        "premise: the trace's bus does not balance"
    );
    let forged = prove(
        &committed,
        &cfg,
        ProverFaults {
            balance_with: Some(1),
            ..ProverFaults::default()
        },
    );
    assert_eq!(
        verify(&committed, &forged, &cfg),
        Err(MlError::LayerRelationMismatch { layer: 0 }),
        "every check on: refused at step 0"
    );
    let checks = VerifierChecks {
        residual: false,
        ..VerifierChecks::ALL
    };
    assert_eq!(
        verify_with_checks(&committed, &forged, &cfg, checks),
        Ok(()),
        "residual off: an unbalanced bus is accepted"
    );
}

/// The device tail (`multilinear::gpu_fused::zc_device_tail`, forced here on every program
/// down to a cube of 4, the rule's, and of 2, the card's smallest) proves the
/// host reference's bytes: the same proof, the transcript in the same state
/// after. On a device the tables kept on the card past today's crossover are
/// counted, so the comparison is not of the path with itself; without one it
/// is the host fallback against itself, and says so.
///
/// ```text
/// cargo test --release -p stark --features cuda,multilinear/cuda,parallel --lib -- \
///     multilinear_table::batched::tests::the_device_tail_proves_the_host_references_bytes --exact --nocapture
/// ```
#[test]
fn the_device_tail_proves_the_host_references_bytes() {
    use crypto::fiat_shamir::is_transcript::IsTranscript;

    let airs = airs();
    for (a, pad, cap) in [(12usize, 1usize, 27u8), (12, 1, 14), (3, 1, 27)] {
        let cfg = batched(cap);
        let cols = columns(a, pad);
        let run = |at: Where, cube: Option<usize>| {
            multilinear::gpu_fused::force_zc_device_tail(Some(cube));
            let committed = commit(tables(&airs, &cols, false), &cfg);
            let past = multilinear::gpu_fused::device_tail_sessions();
            let mut transcript = DefaultTranscript::<Ext>::new(SEED);
            let proof = prove_batched_on(
                &committed,
                &cfg,
                &mut transcript,
                None,
                ProverFaults::default(),
                at,
            )
            .unwrap_or_else(|e| panic!("{at:?} cube {cube:?}: {e:?}"));
            let past = multilinear::gpu_fused::device_tail_sessions() - past;
            multilinear::gpu_fused::force_zc_device_tail(None);
            verify(&committed, &proof, &cfg)
                .unwrap_or_else(|e| panic!("{at:?} cube {cube:?}: {e:?}"));
            (
                bincode::serialize(&proof).expect("bytes"),
                transcript.state(),
                transcript.sample_field_element(),
                past,
            )
        };
        let host = run(Where::Host, None);
        let today = run(Where::Device, None);
        let rule = run(
            Where::Device,
            Some(multilinear::gpu_fused::DEVICE_TAIL_CUBE),
        );
        let edge = run(Where::Device, Some(2));
        for (name, other) in [
            ("today's crossover", &today),
            ("a cube of 4", &rule),
            ("a cube of 2", &edge),
        ] {
            assert!(
                host.0 == other.0,
                "a={a} cap={cap}: the card handing the host {name}, the bytes differ"
            );
            assert_eq!(host.1, other.1, "a={a} cap={cap}: {name}, transcript state");
            assert_eq!(host.2, other.2, "a={a} cap={cap}: {name}, next challenge");
        }
        assert_eq!(
            host.3, 0,
            "a={a} cap={cap}: the host keeps nothing on a card"
        );
        assert_eq!(
            today.3, 0,
            "a={a} cap={cap}: off keeps no table past the crossover"
        );
        eprintln!(
            "batched argue device tail a={a} pad={pad} cap={cap}: {} tables past the crossover to a cube of 4, \
             {} to 2; {} bytes",
            rule.3,
            edge.3,
            host.0.len()
        );
        if a_device() && a >= 7 {
            assert!(rule.3 > 0, "a={a}: the card kept tables to a cube of 4");
            assert!(edge.3 > 0, "a={a}: the card kept tables to a cube of 2");
        }
    }
}

// ─── today's bytes, pinned ───────────────────────────────────────────────

/// The fixtures the byte pin proves: `(a, pad, cap, shifted)` — one bin, bins
/// of one or two, every table alone, and a shifted table.
const PINNED_FIXTURES: [(usize, usize, u8, bool); 5] = [
    (3, 1, 27, false),
    (3, 1, 3, false),
    (2, 2, 0, true),
    (3, 1, 27, true),
    (4, 0, 4, false),
];

/// sha3-256 of each fixture's proof (bincode) and of the transcript's state
/// after it, under the BLAKE3 trees and sponge (re-pinned when the keccak
/// configuration was deleted, and again under the WHIR round form at a test
/// target; first pinned at `exp/b3-base` 6c1a9faf6, before
/// the GKR slot packing existed).
const PINNED_BYTES: [(&str, &str); 5] = [
    (
        "6ea2b80a201698d4c7fc6c94d65fd2fb0cfb3d1b75b5a3d0c2da3b00eb8ec91a",
        "7259a44c4f706c4d230007db18987ca82dd329bd8126545a6ec04aa85d177743",
    ),
    (
        "2751468e9a5df39f5e8dd4dc7a8989004821a2b193e6f47142145c1e52eb73b1",
        "7105c5a989b3fe9f07d8381daf279a9108220ede32caecaf0cd229e02569aee9",
    ),
    (
        "84ef1f7e490fd2cd6b9065db518f896ee090a02eaa1d3d87338717adb4d34299",
        "f292ca0124bb6e8af05f02090e66e2253cef76bffbd9e27d19ef18c53a78e08b",
    ),
    (
        "6e691dea9d483ca5db1f77dfe87691805e65efb014f0eac1e1862e60871ddc3d",
        "f0d731aae5f7b0583efc912307a5458a045c86980b2d1ffd25f61339455dd58b",
    ),
    (
        "fe5236f518db3568d7cbc196545733f53f16b4ecc85473e9f6873b929947b5dc",
        "07f0ff1993ce1887e446a88a0630d395a563562d5ae0096758946db50a3d05df",
    ),
];

fn sha3_hex(bytes: &[u8]) -> String {
    use sha3::{Digest, Sha3_256};
    Sha3_256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// ★ The default batched argue proves today's bytes: every fixture's proof and
/// the transcript after it hash to the pinned digests (re-pinned under the
/// BLAKE3 trees and sponge when the keccak configuration was deleted; the
/// keccak pins were those from before any format lever of the GKR's slots
/// was written). A lever left at its default must keep this green.
#[test]
fn the_default_batched_argue_proves_todays_bytes() {
    use crypto::fiat_shamir::is_transcript::IsTranscript;

    let airs = airs();
    let mut got = Vec::new();
    for ((a, pad, cap, shifted), (proof_pin, state_pin)) in PINNED_FIXTURES.iter().zip(PINNED_BYTES)
    {
        let cfg = batched(*cap);
        let committed = commit(tables(&airs, &columns(*a, *pad), *shifted), &cfg);
        let mut transcript = DefaultTranscript::<Ext>::new(SEED);
        let proof = prove_batched_with(
            &committed,
            &cfg,
            &mut transcript,
            None,
            ProverFaults::default(),
        )
        .expect("the prover runs");
        verify(&committed, &proof, &cfg).expect("verifies");
        let bytes = bincode::serialize(&proof).expect("bytes");
        let (got_proof, got_state) = (sha3_hex(&bytes), sha3_hex(&transcript.state()));
        eprintln!(
            "BATCHED PIN a={a} pad={pad} cap={cap} shifted={shifted}: proof {got_proof} · state {got_state} · {} bytes",
            bytes.len()
        );
        got.push((
            format!("a={a} pad={pad} cap={cap} shifted={shifted}"),
            (got_proof, proof_pin),
            (got_state, state_pin),
        ));
    }
    for (fixture, (proof, proof_pin), (state, state_pin)) in got {
        assert_eq!(proof, proof_pin, "{fixture}: the proof's bytes");
        assert_eq!(state, state_pin, "{fixture}: the transcript");
    }
}

/// ⛔ The verifier's checks are sealed: no shipped source of the proving
/// crates builds a partial `VerifierChecks` (a struct literal, a struct
/// update from `ALL`, or a field written). Inside `stark` the fields are
/// crate-private, so the compiler alone would let this crate's own code do
/// it; outside, only a test build sees them (the `compile_fail` example on
/// the type). Test files and every `#[cfg(test)]` module are skipped
/// ([`shipped_lines`]); everything else in a file is read, verifier bodies
/// included.
#[test]
fn no_shipped_source_builds_a_partial_verifier_check() {
    fn files(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
        for entry in std::fs::read_dir(dir).expect("read_dir") {
            let path = entry.expect("entry").path();
            if path.is_dir() {
                if path.file_name().is_some_and(|n| n == "tests") {
                    continue;
                }
                files(&path, out);
            } else if path.extension().is_some_and(|e| e == "rs") {
                let name = path.file_name().unwrap().to_string_lossy().to_string();
                if !name.ends_with("_tests.rs") && name != "tests.rs" {
                    out.push(path);
                }
            }
        }
    }
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut sources = Vec::new();
    for dir in ["crypto/stark/src", "prover/src", "bin/cli/src"] {
        files(&root.join(dir), &mut sources);
    }
    assert!(
        sources.len() > 100,
        "{} sources: wrong root?",
        sources.len()
    );
    let mut hits = Vec::new();
    for path in &sources {
        let text = std::fs::read_to_string(path).expect("read");
        for (n, line) in shipped_lines(&text) {
            let code = line.split("//").next().unwrap_or("");
            // The type's own `compile_fail` example is not code.
            if code.trim_start().starts_with("doc = ") {
                continue;
            }
            let literal = code.contains("VerifierChecks {")
                && !code.contains("pub struct VerifierChecks {")
                && !code.contains("impl VerifierChecks {");
            let update = code.contains("..VerifierChecks::ALL") || code.contains("..Self::ALL");
            if literal || update || sealed_field_write(code) || opens_a_check_to_writes(code) {
                hits.push(format!("{}:{n}: {}", path.display(), line.trim()));
            }
        }
    }
    assert!(
        hits.is_empty(),
        "a partial VerifierChecks in shipped code (production passes ALL):\n{}",
        hits.join("\n")
    );
    // The scan reaches the verifiers that take `checks`.
    for (file, body) in [
        ("multilinear_block.rs", "pub fn block_verify_observed<"),
        ("multilinear_table/batched.rs", "fn verify_batched_with<"),
        ("multilinear_table/batched.rs", "fn verify_local<"),
    ] {
        let text = std::fs::read_to_string(root.join("crypto/stark/src").join(file)).expect("read");
        assert!(
            shipped_lines(&text).any(|(_, line)| line.contains(body)),
            "{file}: the census does not read `{body}`"
        );
    }
    // The type's own impl builds `ALL` and nothing else.
    let batched =
        std::fs::read_to_string(root.join("crypto/stark/src/multilinear_table/batched.rs"))
            .expect("read batched.rs");
    let imp = batched
        .split("\nimpl VerifierChecks {")
        .nth(1)
        .and_then(|rest| rest.split("\n}\n").next())
        .expect("VerifierChecks' impl");
    assert_eq!(imp.matches("Self {").count(), 1, "one value, ALL:\n{imp}");
    assert!(!imp.contains("false"), "ALL runs every check:\n{imp}");
}

/// ⛔ One power of the batching challenge per (table, rule) pair: under
/// either stride (3 today, 5 under local lookups) every rule power a table
/// can take is below the stride, so `s·t + j` is distinct over every table
/// `t` and rule `j`, and table `t`'s weight is `λ^{s·t}` by an independent
/// power. Two pairs sharing a power would let one table's constraint sum
/// cancel against a neighbour's bus claim; both sides call the same
/// functions, so a round trip would not notice.
#[test]
fn every_table_rule_pair_gets_its_own_batching_power() {
    let interactions: [Interaction<Ext>; 0] = [];
    let point: [ExtE; 0] = [];
    let pair: BusPair<'_, Ext> = (&interactions, &point);
    let pairs = |global: bool, local: bool| TablePairs::<'_, Ext> {
        global: global.then_some(pair),
        local: local.then_some(pair),
    };
    let powers = |p: &TablePairs<'_, Ext>| p.rule_powers().collect::<Vec<usize>>();
    assert_eq!(powers(&pairs(false, false)), [0]);
    assert_eq!(powers(&pairs(true, false)), [0, 1, 2]);
    assert_eq!(powers(&pairs(false, true)), [0, 3, 4]);
    assert_eq!(powers(&pairs(true, true)), [0, 1, 2, 3, 4]);
    assert_eq!(rule_stride(false), 3);
    assert_eq!(rule_stride(true), 5);
    let lambda = ExtE::from(7) + ExtE::new([FE::zero(), FE::from(3), FE::from(11)]);
    for local in [false, true] {
        let stride = rule_stride(local);
        // The pair shapes a table takes under this format.
        let shapes: Vec<TablePairs<'_, Ext>> =
            [(false, false), (true, false), (false, true), (true, true)]
                .into_iter()
                .filter(|&(_, l)| local || !l)
                .map(|(g, l)| pairs(g, l))
                .collect();
        for tables in [1usize, 2, 3, 7, 16] {
            let weights = table_weights(&lambda, tables, stride);
            assert_eq!(weights.len(), tables);
            for (t, weight) in weights.iter().enumerate() {
                let mut power = ExtE::one();
                for _ in 0..stride as usize * t {
                    power *= lambda;
                }
                assert_eq!(*weight, power, "stride {stride}: table {t}'s weight");
            }
            // Every shape on every table, and the shapes mixed.
            let assignments: Vec<Vec<&TablePairs<'_, Ext>>> = shapes
                .iter()
                .map(|shape| vec![shape; tables])
                .chain(std::iter::once(
                    (0..tables).map(|t| &shapes[t % shapes.len()]).collect(),
                ))
                .collect();
            for assignment in &assignments {
                let mut seen = std::collections::BTreeSet::new();
                for (t, table) in assignment.iter().enumerate() {
                    for j in table.rule_powers() {
                        assert!(j < stride as usize, "stride {stride}: rule power {j}");
                        assert!(
                            seen.insert(stride as usize * t + j),
                            "stride {stride}: table {t} rule {j} shares a power"
                        );
                    }
                }
            }
        }
    }
}

/// ⛔ The other mutation switches are sealed like `VerifierChecks`: each
/// prover answer fault exists only in a test build, the constants-blind
/// digest and the verifier's statement digests (raw `constants`) are
/// crate-private, `LocalBinding`'s fields and `LocalPhaseA`'s
/// binding are public only in a test build, and no shipped source builds a
/// partial `LocalBinding`. (The `compile_fail` examples on `LocalBinding`,
/// `table_digest_with` and `LocalPhaseA::new` show the same from another
/// crate.)
#[test]
fn every_other_mutation_switch_is_sealed_outside_test_builds() {
    const GATE: &str = "#[cfg(any(test, feature = \"test-faults\"))]";
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let read = |file: &str| {
        std::fs::read_to_string(root.join("crypto/stark/src").join(file)).expect("read")
    };
    // The attribute and doc lines right above the line holding `item`.
    fn gated(text: &str, item: &str, gate: &str) -> bool {
        let lines: Vec<&str> = text.lines().collect();
        let at = lines
            .iter()
            .position(|l| l.contains(item))
            .unwrap_or_else(|| panic!("`{item}` not found"));
        lines[..at]
            .iter()
            .rev()
            .map(|l| l.trim())
            .take_while(|l| l.starts_with("#[") || l.starts_with("///"))
            .any(|l| l == gate)
    }
    let block = read("multilinear_block.rs");
    for item in [
        "pub fn fault_commit_ood(",
        "pub fn fault_commit_ood_at(",
        "pub fn fault_narrow_width_map(",
        "pub binding: LocalBinding,",
    ] {
        assert!(gated(&block, item, GATE), "`{item}` is not test-only");
    }
    assert!(
        block.contains("pub(crate) fn table_digest_with<")
            && !block.contains("pub fn table_digest_with<"),
        "the constants-blind digest is crate-private"
    );
    assert!(
        block.contains("pub(crate) fn statement_digests<")
            && !block.contains("pub fn statement_digests<"),
        "the verifier's statement digests take `constants` raw: crate-private"
    );
    let batched = read("multilinear_table/batched.rs");
    assert!(
        gated(&batched, "local_binding!(pub);", GATE),
        "LocalBinding's fields are public only in a test build"
    );
    assert!(
        batched.contains("local_binding!(pub(crate));"),
        "LocalBinding's fields are crate-private outside one"
    );
    // No shipped source builds a partial binding: production names `ALL`.
    let mut hits = Vec::new();
    for file in ["crypto/stark/src", "prover/src", "bin/cli/src"] {
        let mut stack = vec![root.join(file)];
        while let Some(dir) = stack.pop() {
            for entry in std::fs::read_dir(&dir).expect("read_dir") {
                let path = entry.expect("entry").path();
                let name = path.file_name().unwrap().to_string_lossy().to_string();
                if path.is_dir() {
                    if name != "tests" {
                        stack.push(path);
                    }
                    continue;
                }
                if !name.ends_with(".rs") || name.ends_with("_tests.rs") || name == "tests.rs" {
                    continue;
                }
                let text = std::fs::read_to_string(&path).expect("read");
                for (n, line) in shipped_lines(&text) {
                    let code = line.split("//").next().unwrap_or("");
                    if code.trim_start().starts_with("doc = ") {
                        continue;
                    }
                    let literal = code.contains("LocalBinding {")
                        && !code.contains("pub struct LocalBinding {")
                        && !code.contains("impl LocalBinding {");
                    if literal || code.contains("..LocalBinding::ALL") {
                        hits.push(format!("{}:{n}: {}", path.display(), line.trim()));
                    }
                }
            }
        }
    }
    assert!(
        hits.is_empty(),
        "a partial LocalBinding in shipped code (production passes ALL):\n{}",
        hits.join("\n")
    );
}

/// A source file's lines (numbered from 1) without its `#[cfg(test)]`
/// modules: an inline one up to its closing brace at its own indent, a
/// declared one (`mod x;`) as that line. Every other line is kept, other
/// `#[cfg(test)]` items included.
fn shipped_lines(text: &str) -> impl Iterator<Item = (usize, &str)> {
    let lines: Vec<&str> = text.lines().collect();
    let mut keep = vec![true; lines.len()];
    let mut i = 0;
    while i < lines.len() {
        if lines[i].trim() != "#[cfg(test)]" {
            i += 1;
            continue;
        }
        let indent = &lines[i][..lines[i].len() - lines[i].trim_start().len()];
        let mut item = i + 1;
        while lines
            .get(item)
            .is_some_and(|l| l.trim_start().starts_with("#["))
        {
            item += 1;
        }
        let Some(head) = lines.get(item).map(|l| l.trim()) else {
            break;
        };
        let words: Vec<&str> = head.split_whitespace().take(2).collect();
        if !words.contains(&"mod") {
            i += 1;
            continue;
        }
        let mut end = item;
        if head.ends_with('{') {
            let close = format!("{indent}}}");
            while lines.get(end).is_some_and(|l| *l != close) {
                end += 1;
            }
        }
        for k in keep.iter_mut().take(end + 1).skip(i) {
            *k = false;
        }
        i = end + 1;
    }
    lines
        .into_iter()
        .enumerate()
        .filter(move |(n, _)| keep[*n])
        .map(|(n, line)| (n + 1, line))
}

/// The sealed fields, by name.
const SEALED_FIELDS: [&str; 11] = [
    "residual",
    "constraint",
    "balance",
    "reduce_shape",
    "preprocessed",
    "commit_ood",
    "local_balance",
    "local_receivers",
    "local_binding",
    "local_state",
    "prepared_stacks",
];

/// A write to one of the sealed fields on a line that names `checks`: an
/// assignment (`checks.<field> =`, not `==` or a match arm's `=>`), a
/// compound one (`&=`, `|=`, `^=` and the arithmetic forms), either one
/// through a sub-field (`checks.local_binding.x =`), or a mutable borrow
/// (`&mut checks.<field>`).
fn sealed_field_write(code: &str) -> bool {
    const COMPOUND: [&str; 9] = ["&=", "|=", "^=", "+=", "-=", "*=", "/=", "<<=", ">>="];
    let ident = |c: char| c.is_ascii_alphanumeric() || c == '_';
    code.contains("checks")
        && SEALED_FIELDS.iter().any(|f| {
            let dotted = format!(".{f}");
            let assigned = code.split(&dotted).skip(1).any(|rest| {
                // `.residual_x` is another name.
                if rest.starts_with(ident) {
                    return false;
                }
                // Past any sub-field path: `.x.y`.
                let mut rest = rest.trim_start();
                while let Some(tail) = rest.strip_prefix('.') {
                    rest = tail.trim_start_matches(ident).trim_start();
                }
                COMPOUND.iter().any(|op| rest.starts_with(op))
                    || (rest.starts_with('=') && !rest.starts_with("==") && !rest.starts_with("=>"))
            });
            let borrowed = code.split("&mut ").skip(1).any(|rest| {
                let path: String = rest
                    .trim_start()
                    .chars()
                    .take_while(|&c| ident(c) || c == '.')
                    .collect();
                path.split('.').skip(1).any(|segment| segment == *f)
            });
            assigned || borrowed
        })
}

/// A line that lets later code write a check unseen by
/// [`sealed_field_write`]: a mutable `VerifierChecks` binding or parameter
/// (`mut checks: VerifierChecks`, `let mut c = VerifierChecks::ALL`,
/// `&mut VerifierChecks`), or an import of the type under another name.
fn opens_a_check_to_writes(code: &str) -> bool {
    if !code.contains("VerifierChecks") {
        return false;
    }
    let renamed = code.contains("VerifierChecks as ");
    let by_reference = code.contains("&mut VerifierChecks");
    let binding = code.split("mut ").skip(1).any(|rest| {
        let rest = rest.trim_start_matches(|c: char| c.is_ascii_alphanumeric() || c == '_');
        let rest = rest.trim_start();
        let typed = rest
            .strip_prefix(':')
            .is_some_and(|ty| ty.trim_start().starts_with("VerifierChecks"));
        let assigned = rest.strip_prefix('=').is_some_and(|value| {
            !value.starts_with('=') && value.trim_start().starts_with("VerifierChecks")
        });
        typed || assigned
    });
    renamed || by_reference || binding
}

/// ⛔ The census reads every write form, and leaves reads alone.
#[test]
fn the_census_flags_every_write_form() {
    let writes = [
        "checks.residual = false;",
        "checks.residual &= false;",
        "checks.constraint |= x;",
        "checks.balance ^= true;",
        "self.argue_checks.commit_ood &= false;",
        "checks.local_binding.groups = 0;",
        "flip(&mut checks.prepared_stacks);",
        "let r = &mut argue_checks.local_state;",
    ];
    for line in writes {
        assert!(
            sealed_field_write(line) || opens_a_check_to_writes(line),
            "the census misses a write: {line}"
        );
    }
    let openings = [
        "fn verify(mut checks: VerifierChecks) {",
        "    mut argue_checks: VerifierChecks,",
        "let mut c = VerifierChecks::ALL;",
        "fn set(checks: &mut VerifierChecks) {",
        "use stark::multilinear_table::batched::VerifierChecks as Checks;",
        "    batched::{LocalArgue, VerifierChecks as Checks},",
    ];
    for line in openings {
        assert!(
            opens_a_check_to_writes(line),
            "the census misses a way to write: {line}"
        );
    }
    let reads = [
        "if checks.residual == false {",
        "VerifierChecks { residual, .. } => residual,",
        "let ok = !checks.balance || balanced;",
        "    checks: VerifierChecks,",
        "let c = VerifierChecks::ALL;",
        "checks.reduce_shape => run(),",
        "if checks.residual_count >= 2 {",
        "let t = &mut checks_out;",
        "use stark::multilinear_table::batched::VerifierChecks;",
    ];
    for line in reads {
        assert!(
            !sealed_field_write(line) && !opens_a_check_to_writes(line),
            "the census reads a read as a write: {line}"
        );
    }
}

/// ★ A tree the card declined asks before the host builds it, with its rows,
/// its factors and its padded cells; a refusal is the host's memory, never a
/// card's failure. Without a card, or without a plan, nothing asks.
#[test]
fn a_declined_tree_is_charged_before_the_host_builds_it() {
    // A size no other test's tree has, so the ones beside this are admitted.
    const ROWS: usize = 8;
    const FACTORS: usize = 12_345;
    fn only_this(bytes: u64) -> Result<(), &'static str> {
        let this = multilinear::logup::host_tree_bytes(ROWS, FACTORS, ROWS * 4);
        assert_eq!(
            this,
            (ROWS * FACTORS * 32 + ROWS * 4 * 96) as u64,
            "32 B a lifted cell, 96 B a padded one"
        );
        if bytes == this {
            Err("no room")
        } else {
            Ok(())
        }
    }
    let charge = |card| super::charge_host_tree(card, ROWS, FACTORS, 3);
    multilinear::logup::set_host_tree_admission(Some(only_this));
    assert!(charge(0).is_ok(), "no card");
    let refused = charge(1);
    multilinear::logup::set_host_tree_admission(None);
    assert!(
        matches!(refused, Err(MlError::HostMemory { reason: "no room" })),
        "{refused:?}"
    );
    assert!(charge(1).is_ok(), "no plan");
}
