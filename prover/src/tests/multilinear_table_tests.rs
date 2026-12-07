//! The multilinear table argument on **real VM tables**.
//!
//! Everything else exercising it uses fixtures of four or five columns. These
//! are the tables the VM actually proves, at the smallest scale each has:
//!
//! | table | columns | own constraints | shape it covers |
//! |---|---:|---:|---|
//! | EQ | 12 | 4 | compound packing `DWordWL`, a linear bus value with coefficients and constants, a constant element, **deduplicated** multiplicity |
//! | LT | 17 | several | signed comparison, deduplicated multiplicity |
//! | SHIFT | 29 | several | **no** deduplication — one row per operation, `μ = 1` |
//! | BYTEWISE | 26 | none | soundness entirely on the bus, the shape BITWISE/PAGE/REGISTER have |
//!
//! None of their buses balances on its own — they send to BITWISE and receive
//! from the ALU, whose counterparties are other tables — so what is checked is
//! each table's own argument, with the output fraction left to the caller.

/// The block's sponge: the transcript `Blake3Whir`'s trees are proved under.
type DefaultTranscript<E> = crypto::fiat_shamir::default_transcript::DefaultTranscript<
    E,
    crypto::fiat_shamir::transcript_hash::Blake3StdTranscriptHash,
>;
use math::field::element::FieldElement;
use math::field::{
    extensions_goldilocks::Degree3GoldilocksExtensionField as Ext,
    goldilocks::GoldilocksField as Fp,
};
use multilinear::whir_chain::{ChainConfig, GrindBits};
use stark::multilinear_air::Uniforms;
use stark::multilinear_table::{
    self, CommittedTable, CommittedTables, TableLayout, TableStatement,
};
use stark::proof::options::ProofOptions;
use stark::traits::AIR;

use stark::constraints::builder::ConstraintSet;

use crate::tables::bytewise::{BytewiseOperation, generate_bytewise_trace};
use crate::tables::eq::{EqOperation, generate_eq_trace};
use crate::tables::lt::{LtOperation, generate_lt_trace};
use crate::tables::{bytewise, eq, lt};
use crate::test_utils::{ConcreteVmAir, create_bytewise_air, create_eq_air, create_lt_air};
use multilinear::whir_hash::Blake3Whir;

type ExtE = FieldElement<Ext>;

fn config() -> ChainConfig {
    ChainConfig {
        log_blowup: 2,
        log_folding: 2,
        num_queries: 3,
        grind: GrindBits::default(),
        format: multilinear::whir_chain::ChainFormat::DEFAULT,
    }
}

/// Four operations: equal and unequal, inverted and not. Distinct, so the
/// generator's deduplication leaves one row each.
fn eq_operations() -> Vec<EqOperation> {
    vec![
        EqOperation::new(7, 7, false),
        EqOperation::new(7, 9, false),
        EqOperation::new(1 << 40, 1 << 40, true),
        EqOperation::new(0, u64::MAX, true),
    ]
}

/// Signed and unsigned, both orders.
fn lt_operations() -> Vec<LtOperation> {
    vec![
        LtOperation::new(3, 9, false),
        LtOperation::new(9, 3, false),
        LtOperation::new(u64::MAX, 1, true),
        LtOperation::new(1, u64::MAX, true),
    ]
}

fn bytewise_operations() -> Vec<BytewiseOperation> {
    vec![
        BytewiseOperation::new(0x0102_0304_0506_0708, 0x1112_1314_1516_1718, 0),
        BytewiseOperation::new(0, u64::MAX, 0),
        BytewiseOperation::new(7, 7, 1),
        BytewiseOperation::new(u64::MAX, 1, 1),
    ]
}

/// Runs the whole argument over one real table and returns its bus output.
fn argue<CS: ConstraintSet<Fp, Ext>>(
    air: &ConcreteVmAir<CS>,
    num_main_columns: usize,
    columns: Vec<Vec<FieldElement<Fp>>>,
) -> Result<(ExtE, ExtE), multilinear::Error> {
    let num_vars = columns[0].len().trailing_zeros() as usize;
    let layout = || {
        TableLayout::<Fp, Ext>::new(
            air.constraint_program(),
            air.constraints_meta(),
            air.bus_interactions(),
            num_main_columns,
            num_vars,
            Uniforms::default(),
        )
    };
    // The trace goes in as it is: base-field. Only the challenges are not.
    let table = CommittedTable::from_layout(layout()?, |col| columns[col as usize].clone())?;
    let committed = CommittedTables::<_, _, Blake3Whir>::commit(vec![table], &config())?;

    let mut prover = DefaultTranscript::<Ext>::new(b"vm-table");
    let proof = multilinear_table::multi_prove(&committed, &config(), &mut prover, None)?;

    // One commitment for the whole trace, one opening, one pass over the rows.
    assert_eq!(proof.roots.len(), 1);
    assert_eq!(proof.columns.len(), 1);
    assert_eq!(proof.columns[0].polys.len(), 1);
    assert_eq!(proof.tables[0].constraint.sumcheck.rounds.len(), num_vars);

    // The verifier rebuilds the layout from the AIR alone — no trace — and the
    // roots it absorbs come out of the proof.
    let verifier_layout = layout()?;
    let statement = verifier_layout.statement();

    // A single table's bus need not balance on its own, so the share it owes
    // is whatever it produced: what is under test here is the table, not the
    // balance.
    let owed = multilinear_table::contribution(&proof.tables[0].bus_output)
        .ok_or(multilinear::Error::BusImbalance)?;
    let mut verifier = DefaultTranscript::<Ext>::new(b"vm-table");
    multilinear_table::multi_verify::<_, _, _, Blake3Whir>(
        &proof,
        &[statement],
        std::slice::from_ref(committed.groups()[0].layout()),
        std::slice::from_ref(committed.groups()[0].domain()),
        committed.sizes(),
        &owed,
        &config(),
        &mut verifier,
        None,
    )?;
    Ok(proof.tables[0].bus_output)
}

fn argue_eq(columns: Vec<Vec<FieldElement<Fp>>>) -> Result<(ExtE, ExtE), multilinear::Error> {
    let options = ProofOptions::default_test_options();
    argue(&create_eq_air(&options), eq::cols::NUM_COLUMNS, columns)
}

/// BYTEWISE has no constraints of its own: its soundness is entirely its bus,
/// which is the shape BITWISE, PAGE and REGISTER have.
#[test]
fn the_bytewise_table_argues_end_to_end() {
    let options = ProofOptions::default_test_options();
    let trace = generate_bytewise_trace(&bytewise_operations());
    argue(
        &create_bytewise_air(&options),
        bytewise::cols::NUM_COLUMNS,
        trace.columns_main(),
    )
    .unwrap();
}

/// And a trace that breaks one of the table's own constraints is rejected.
#[test]
fn a_broken_eq_row_is_rejected() {
    let trace = generate_eq_trace(&eq_operations());
    let mut columns = trace.columns_main();
    // `res = eq XOR invert` is one of the four; flipping the output breaks it.
    columns[eq::cols::RES][0] += FieldElement::<Fp>::one();

    assert!(argue_eq(columns).is_err());
}

/// The multiplicity column is what the buses weigh by, so perturbing it moves
/// the table's share of the bus — the quantity a multi-table proof sums. EQ
/// does not deduplicate and constrains μ to a bit, so the perturbation that
/// still argues takes a row's μ from 1 to 0; a μ of 2 is refused.
#[test]
fn the_multiplicity_column_moves_the_bus_share() {
    let trace = generate_eq_trace(&eq_operations());
    let honest = argue_eq(trace.columns_main()).unwrap();

    let mut columns = trace.columns_main();
    assert_eq!(columns[eq::cols::MU][1], FieldElement::<Fp>::one());
    columns[eq::cols::MU][1] = FieldElement::<Fp>::zero();
    let tampered = argue_eq(columns).unwrap();

    let share = |(p, q): (ExtE, ExtE)| p * q.inv().unwrap();
    assert_ne!(share(honest), share(tampered));

    let mut columns = trace.columns_main();
    columns[eq::cols::MU][1] += FieldElement::<Fp>::one();
    assert!(argue_eq(columns).is_err(), "a μ of 2 is not a bit");
}

// ---------------------------------------------------------------
// Every live table of a real run.
// ---------------------------------------------------------------

/// The `FIXED_TABLE_COUNT` always-on tables, in `air_trace_pairs` order — the
/// prefix EVERY argued set opens with, whatever the workload runs.
///
/// One copy, shared by the cases below, because it is the half of each census
/// that is machine shape rather than program shape: a workload cannot add to it
/// or take from it. The counted tables that follow are the program's own.
const ALWAYS_ON_TABLES: [&str; 5] = ["BITWISE", "DECODE", "KECCAK_RC", "REGISTER", "HALT"];

/// A proof is only a proof if it can leave the process. Round-trips a real
/// table's proof through both formats the univariate path uses, and verifies
/// the **deserialized** one — a format that loses a field would still verify if
/// we only checked the original.
#[test]
fn a_real_table_proof_survives_serialization() {
    let options = ProofOptions::default_test_options();
    let air = create_eq_air(&options);
    let columns = generate_eq_trace(&eq_operations()).columns_main();
    let num_vars = columns[0].len().trailing_zeros() as usize;
    let layout = || {
        TableLayout::<Fp, Ext>::new(
            air.constraint_program(),
            air.constraints_meta(),
            air.bus_interactions(),
            eq::cols::NUM_COLUMNS,
            num_vars,
            Uniforms::default(),
        )
        .unwrap()
    };

    let table = CommittedTable::from_layout(layout(), |col| columns[col as usize].clone()).unwrap();
    let committed = CommittedTables::<_, _, Blake3Whir>::commit(vec![table], &config()).unwrap();
    let mut prover = DefaultTranscript::<Ext>::new(b"serialized");
    let proof = multilinear_table::multi_prove(&committed, &config(), &mut prover, None).unwrap();

    let json = serde_json::to_vec(&proof).expect("serde round trip");
    let from_json: multilinear_table::MultiProof<Fp, Ext> =
        serde_json::from_slice(&json).expect("serde round trip");

    let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&proof).expect("rkyv round trip");
    let from_rkyv: multilinear_table::MultiProof<Fp, Ext> =
        rkyv::from_bytes::<_, rkyv::rancor::Error>(&bytes).expect("rkyv round trip");

    // The layout the verifier rebuilds, with the trace out of scope.
    let verifier_layout = layout();
    let statement = verifier_layout.statement();
    let owed = multilinear_table::contribution(&proof.tables[0].bus_output).unwrap();

    for (label, round_tripped) in [("serde", &from_json), ("rkyv", &from_rkyv)] {
        // The roots travel in the proof, so a format that dropped them would
        // fail here rather than pass on the original's.
        let mut verifier = DefaultTranscript::<Ext>::new(b"serialized");
        multilinear_table::multi_verify::<_, _, _, Blake3Whir>(
            round_tripped,
            &[statement],
            std::slice::from_ref(committed.groups()[0].layout()),
            std::slice::from_ref(committed.groups()[0].domain()),
            committed.sizes(),
            &owed,
            &config(),
            &mut verifier,
            None,
        )
        .unwrap_or_else(|e| panic!("{label}: {e:?}"));
    }

    assert!(!bytes.is_empty());
}

// =========================================================================
// W1-B step 2: the out-of-band preprocessed opening, prover side
// =========================================================================

/// Builds a table from the EQ trace plus a commitment over two of its columns,
/// standing in for DECODE's five ELF-derived ones at a scale a test can run.
fn eq_table_and_prepared_columns() -> (Vec<Vec<FieldElement<Fp>>>, Vec<multilinear::mle::Mle<Fp>>) {
    let trace = eq::generate_eq_trace(&eq_operations());
    let columns = trace.columns_main();
    let prepared: Vec<multilinear::mle::Mle<Fp>> = columns[..2]
        .iter()
        .map(|c| multilinear::mle::Mle::new(c.clone()).expect("mle"))
        .collect();
    (columns, prepared)
}

/// Proves the EQ table, optionally against a prepared commitment over its first
/// two columns, and hands back the proof.
///
/// ⚠ The TRACE IS AN ARGUMENT, not regenerated here, and that is load-bearing:
/// `generate_eq_trace` orders its rows by `HashMap` iteration, so two calls
/// produce two different row orders, two different commitments and two
/// different roots. Comparing proofs from two independently generated traces
/// would compare that instead of the thing under test — which is exactly what
/// the first draft of this helper did, and what `a850dd29` fixed for DECODE.
fn prove_eq_with_prepared(
    columns: &[Vec<FieldElement<Fp>>],
    prepared_columns: &[multilinear::mle::Mle<Fp>],
    prepared: bool,
    table_index: usize,
) -> Result<multilinear_table::MultiProof<Fp, Ext>, multilinear::Error> {
    let options = ProofOptions::default_test_options();
    let air = create_eq_air(&options);
    let num_vars = columns[0].len().trailing_zeros() as usize;

    let layout = TableLayout::<Fp, Ext>::new(
        air.constraint_program(),
        air.constraints_meta(),
        air.bus_interactions(),
        eq::cols::NUM_COLUMNS,
        num_vars,
        Uniforms::default(),
    )?;
    let table = CommittedTable::from_layout(layout, |col| columns[col as usize].clone())?;
    let committed = CommittedTables::<_, _, Blake3Whir>::commit(vec![table], &config())?;

    let refs: Vec<&multilinear::mle::Mle<Fp>> = prepared_columns.iter().collect();
    let out_of_band = multilinear::stacked_eval::StackedCommitment::<Fp, Blake3Whir>::commit(
        multilinear_table::global_layout(&[(refs.len(), num_vars)], config().format.stack)?,
        &refs,
        None,
        &config(),
    )?;

    // The leading `refs.len()` preprocessed columns of `table_index` — the
    // single-table case of a prepared commitment, which is what this fixture is.
    let prepared_at = multilinear_table::leading_columns(table_index, refs.len());
    let mut prover = DefaultTranscript::<Ext>::new(b"w1b-step2");
    multilinear_table::multi_prove(
        &committed,
        &config(),
        &mut prover,
        prepared.then(|| multilinear_table::Prepared {
            commitment: &out_of_band,
            columns: &refs,
            at: &prepared_at,
        }),
    )
}

/// ★★★ THE PROVER-SIDE WIRING GUARD: the prepared root reaches the sponge.
///
/// Nothing verifies the opening until step 3, so the question this answers is
/// the one that has gone wrong twice on this branch — **is the feature wired at
/// all?** The transcript defaulting to keccak while everything else moved, and
/// the grind dispatching keccak-only with another hash's kernel sitting unused,
/// were both "not wired", not "wired wrongly".
///
/// The absorb lands before `z`, so supplying a prepared commitment must move
/// the whole challenge stream and therefore the proof. If the proofs are equal,
/// the root did not reach the sponge — whatever else the opening contains.
///
/// ⚠ This is why a `preprocessed.is_some()` assertion would not do: the field
/// can be populated by an opening the transcript never saw.
///
/// # ⛔ WHAT IT STILL DOES NOT CATCH, measured not assumed
///
/// Moving the absorb to AFTER the first challenge leaves this test green. Run
/// as a mutation: the proof still differs from the no-prepared case, because
/// `alpha` and `beta` are drawn after the absorb wherever it sits, so the
/// inequality below is satisfied by a root that binds `z` to nothing.
///
/// So the three placements split cleanly by who catches them:
///
/// * **not absorbed at all** — this test;
/// * **aimed at the wrong table** — its sibling below;
/// * **absorbed after the first challenge** — NEITHER, today.
///
/// The last one is the dangerous one and it is currently guarded only by the
/// specification: `the_derived_root_is_absorbed_after_the_carried_ones` proves
/// the orderings are distinguishable, but nothing yet asserts which one the
/// production code uses. A round-trip will not close it either — prover and
/// verifier share the position, so a consistently late absorb verifies.
///
/// Step 3 closes it by comparing the verifier's roots block against an
/// independently built transcript, which is the same shape as every other check
/// on this branch that held: compare against a CONSTRUCTION, not against the
/// other side.
#[test]
fn a_prepared_commitment_moves_the_challenge_stream() {
    // One trace, two proves. See `prove_eq_with_prepared`'s note.
    let (columns, prepared_columns) = eq_table_and_prepared_columns();
    let without =
        prove_eq_with_prepared(&columns, &prepared_columns, false, 0).expect("prove without");
    let with = prove_eq_with_prepared(&columns, &prepared_columns, true, 0).expect("prove with");

    assert!(
        without.preprocessed.is_none(),
        "no prepared commitment was supplied, so nothing should be opened"
    );
    assert!(
        with.preprocessed.is_some(),
        "a prepared commitment was supplied and produced no opening"
    );

    // The roots the proof CARRIES are the same: the derived root is not one of
    // them, which is the other half of the design.
    assert_eq!(
        without.roots, with.roots,
        "the prepared root leaked into `MultiProof::roots`; it is derived by the \
         verifier and must never be carried"
    );

    // …and the challenges moved, which is the absorb having happened.
    let a = rkyv::to_bytes::<rkyv::rancor::Error>(&without.tables).expect("serialize");
    let b = rkyv::to_bytes::<rkyv::rancor::Error>(&with.tables).expect("serialize");
    assert_ne!(
        a.as_ref(),
        b.as_ref(),
        "the table arguments are byte-identical with and without the prepared \
         commitment — its root never reached the transcript, so it binds nothing"
    );
}

/// ★ The table index is checked, not trusted.
///
/// The opening binds the pinned columns to ONE table's reduced point. An index
/// that names no table must be an error rather than silently opening at
/// whatever point happens to be first.
#[test]
fn a_prepared_commitment_aimed_at_no_table_is_rejected() {
    let (columns, prepared_columns) = eq_table_and_prepared_columns();
    let err = prove_eq_with_prepared(&columns, &prepared_columns, true, 7)
        .expect_err("an out-of-range table index must fail");
    assert!(
        matches!(err, multilinear::Error::UnknownPolynomial { .. }),
        "expected the index to be reported as unknown, got {err:?}"
    );
}

/// ★★★ ONE PREPARED STACK, TWO TABLES, TWO POINTS.
///
/// DECODE's prepared commitment covers ONE table's leading preprocessed columns,
/// so every column in it shares that table's single reduced point. The
/// block's genesis opening covers one PAGE_W table PER DENSE PAGE, each with a
/// reduced point of its own — which is why
/// [`multilinear_table::Prepared`] names a LIST of
/// [`multilinear_table::PreparedColumn`] rather than a table and a count.
///
/// This is that shape at two tables: EQ and LT in one proof, a stack over EQ's
/// columns `{0, 1}` and LT's columns `{0, 1}`, settled at the two points those
/// two arguments reduced to.
///
/// ⚠ BOTH OF EACH TABLE'S COLUMNS, because `check_preprocessed` skips a PREFIX.
/// A stack over column 1 alone would be inexpressible as a count, and
/// `prefix_at` refuses it rather than letting the count reinterpret it — which
/// [`a_prepared_stack_that_is_not_a_prefix_is_refused`] is the arm for.
///
/// ⚠ EQ AND LT AND NOT TWO COPIES OF ONE TABLE, deliberately. The swap arm is a
/// no-op — and therefore a test that cannot fail — if the two tables' columns
/// can coincide. Two different tables with different traces cannot, and the
/// assertion below says so before anything is proven.
fn prove_and_verify_two_table_prepared(
    prover_at: &[multilinear_table::PreparedColumn],
    verifier_at: &[multilinear_table::PreparedColumn],
) -> Result<(), multilinear::Error> {
    let options = ProofOptions::default_test_options();
    let eq_air = create_eq_air(&options);
    let lt_air = create_lt_air(&options);
    let eq_columns = generate_eq_trace(&eq_operations()).columns_main();
    let lt_columns = generate_lt_trace(&lt_operations()).columns_main();

    let eq_vars = eq_columns[0].len().trailing_zeros() as usize;
    let lt_vars = lt_columns[0].len().trailing_zeros() as usize;

    // The two preprocessed columns each table presents — the same shape a
    // cross-epoch genesis page has, where they are OFFSET and INIT.
    let preprocessed_of = |columns: &[Vec<FieldElement<Fp>>]| -> Vec<multilinear::mle::Mle<Fp>> {
        columns[..2]
            .iter()
            .map(|c| multilinear::mle::Mle::new(c.clone()).expect("mle"))
            .collect()
    };
    let eq_preprocessed = preprocessed_of(&eq_columns);
    let lt_preprocessed = preprocessed_of(&lt_columns);

    // ⚠ ANTI-VACUITY, asserted before the proof: if the two tables' stacked
    // columns were equal the swap arm would be a no-op and could not fail.
    assert_ne!(
        eq_preprocessed[1].evals(),
        lt_preprocessed[1].evals(),
        "the two tables' stacked columns are identical, so swapping them proves nothing"
    );

    let eq_layout = || {
        TableLayout::<Fp, Ext>::new(
            eq_air.constraint_program(),
            eq_air.constraints_meta(),
            eq_air.bus_interactions(),
            eq::cols::NUM_COLUMNS,
            eq_vars,
            Uniforms::default(),
        )
    };
    let lt_layout = || {
        TableLayout::<Fp, Ext>::new(
            lt_air.constraint_program(),
            lt_air.constraints_meta(),
            lt_air.bus_interactions(),
            lt::cols::NUM_COLUMNS,
            lt_vars,
            Uniforms::default(),
        )
    };

    let tables = vec![
        CommittedTable::from_layout(eq_layout()?, |col| eq_columns[col as usize].clone())?,
        CommittedTable::from_layout(lt_layout()?, |col| lt_columns[col as usize].clone())?,
    ];
    let committed = CommittedTables::<_, _, Blake3Whir>::commit(tables, &config())?;

    // The stack: both of table 0's preprocessed columns, then both of table 1's.
    // The ORDER is the contract — run `k` of the commitment settles table `k`.
    let stack_refs: Vec<&multilinear::mle::Mle<Fp>> = vec![
        &eq_preprocessed[0],
        &eq_preprocessed[1],
        &lt_preprocessed[0],
        &lt_preprocessed[1],
    ];
    let out_of_band = multilinear::stacked_eval::StackedCommitment::<Fp, Blake3Whir>::commit(
        multilinear_table::global_layout(&[(2, eq_vars), (2, lt_vars)], config().format.stack)?,
        &stack_refs,
        None,
        &config(),
    )?;

    let mut prover = DefaultTranscript::<Ext>::new(b"w1i-two-table");
    let proof = multilinear_table::multi_prove(
        &committed,
        &config(),
        &mut prover,
        Some(multilinear_table::Prepared {
            commitment: &out_of_band,
            columns: &stack_refs,
            at: prover_at,
        }),
    )?;

    // The verifier rebuilds both layouts from the AIRs alone and carries each
    // table's preprocessed columns, so the checks the opening replaces are
    // checks that exist to be replaced.
    let eq_verifier = eq_layout()?;
    let lt_verifier = lt_layout()?;
    let statements: Vec<TableStatement<'_, Fp, Ext>> = vec![
        eq_verifier.statement_with_preprocessed(&eq_preprocessed),
        lt_verifier.statement_with_preprocessed(&lt_preprocessed),
    ];

    // Neither table's bus balances alone; what they owe together is what they
    // produced. The balance is not what is under test here.
    let mut owed = ExtE::zero();
    for table in &proof.tables {
        owed += multilinear_table::contribution(&table.bus_output)
            .ok_or(multilinear::Error::BusImbalance)?;
    }

    let roots = out_of_band.roots();
    let mut verifier = DefaultTranscript::<Ext>::new(b"w1i-two-table");
    multilinear_table::multi_verify::<_, _, _, Blake3Whir>(
        &proof,
        &statements,
        std::slice::from_ref(committed.groups()[0].layout()),
        std::slice::from_ref(committed.groups()[0].domain()),
        committed.sizes(),
        &owed,
        &config(),
        &mut verifier,
        Some(multilinear_table::PreparedCheck {
            roots: &roots,
            layout: out_of_band.layout(),
            domain: out_of_band.domain(),
            at: verifier_at,
        }),
    )
}

/// Both preprocessed columns of table 0, then both of table 1 — the stack's own
/// column order.
fn two_table_at() -> Vec<multilinear_table::PreparedColumn> {
    let mut at = multilinear_table::leading_columns(0, 2);
    at.extend(multilinear_table::leading_columns(1, 2));
    at
}

/// ★ THE HONEST CONTROL, and it comes first: a stack spanning two tables, whose
/// columns are settled at two different reduced points, verifies.
///
/// Without this the refusals below would be satisfied by a path that rejects
/// everything.
#[test]
fn a_prepared_stack_settles_two_tables_at_their_own_points() {
    let at = two_table_at();
    prove_and_verify_two_table_prepared(&at, &at)
        .expect("an honest two-table prepared opening must verify");
}

/// ★★ EACH TABLE'S COLUMNS ARE BOUND TO ITS OWN POINT, adversarially.
///
/// The verifier is told the stack holds LT's columns first and EQ's second,
/// while the commitment holds them the other way round. Every root, every table
/// argument and every carried value is the honest one — only the DESTINATION of
/// each run moves. On the cross-epoch path this is one dense page's genesis
/// being settled against another page's claim, which is the forgery the opening
/// exists to stop, and it is why the stack's column order is a contract rather
/// than a convention.
#[test]
fn a_prepared_stack_with_two_tables_swapped_is_refused() {
    let honest = two_table_at();
    let mut swapped = multilinear_table::leading_columns(1, 2);
    swapped.extend(multilinear_table::leading_columns(0, 2));
    let err = prove_and_verify_two_table_prepared(&honest, &swapped)
        .expect_err("a stack settled against the wrong tables' claims must be refused");
    println!("SWAPPED-TABLES REFUSAL: {err:?}");
}

/// ⛔ A STACK THAT IS NOT A PREFIX IS REFUSED RATHER THAN REINTERPRETED.
///
/// `check_preprocessed` skips a table's FIRST `n` preprocessed columns, so a
/// commitment over `{1, 0}` — or over `{1}` alone — cannot be expressed by the
/// count that drives it. `PreparedColumn` CAN describe one, which is exactly why
/// `prefix_at` has to refuse it: reinterpreted as a count it would have the host
/// skip columns the opening never settled, with every value gate still green.
#[test]
fn a_prepared_stack_that_is_not_a_prefix_is_refused() {
    let honest = two_table_at();
    // Table 0's two columns named in the wrong order.
    let mut reversed = vec![honest[1], honest[0]];
    reversed.extend_from_slice(&honest[2..]);
    let err = prove_and_verify_two_table_prepared(&honest, &reversed)
        .expect_err("a non-prefix prepared commitment must be refused");
    println!("NON-PREFIX REFUSAL: {err:?}");
}

/// ⛔ AND SO IS A STACK WHOSE TABLES INTERLEAVE.
///
/// The opening takes each table's claims as the contiguous run
/// `values[start..start + n]`. Entries interleaved with another table's would
/// settle this table's commitment against a slice that is not its own, so
/// contiguity is part of the contract and not a tidiness rule.
#[test]
fn a_prepared_stack_whose_tables_interleave_is_refused() {
    let honest = two_table_at();
    let interleaved = vec![honest[0], honest[2], honest[1], honest[3]];
    let err = prove_and_verify_two_table_prepared(&honest, &interleaved)
        .expect_err("an interleaved prepared commitment must be refused");
    println!("INTERLEAVED REFUSAL: {err:?}");
}

/// [`ALWAYS_ON_TABLES`] is a census OF `FIXED_TABLE_COUNT`, so it must not be
/// able to drift from it silently — the failure the sibling list in
/// `constraint_artifact_tests` actually had, where it named eleven while the
/// constant said five.
#[test]
fn the_always_on_prefix_is_the_constants_own() {
    assert_eq!(
        ALWAYS_ON_TABLES.len(),
        crate::FIXED_TABLE_COUNT,
        "the always-on prefix must name every FIXED_TABLE_COUNT table"
    );
}
