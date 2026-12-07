//! Proves a set of tables with the multilinear table argument and runs its
//! verifier: the harness the AIR negative tests (`*_poc.rs`, `*_bus_tests.rs`,
//! `bitwise_tests.rs`) reject their forgeries through.
//!
//! The verifier side derives everything it checks from the AIRs and the table
//! heights alone, as `verify_block_whir` does: each statement's layout is
//! rebuilt from its AIR, the stack layout from the shapes
//! (`multilinear_table::global_layout`), and the domain from the stack height.
//! Only the roots and the argument come out of the proof. The bus must balance
//! across the tables: the verifier is told they owe nothing.

/// The block's sponge: the transcript `whir_hash`'s trees are proved under.
type Transcript = crypto::fiat_shamir::default_transcript::DefaultTranscript<
    E,
    crypto::fiat_shamir::transcript_hash::Blake3StdTranscriptHash,
>;

use math::field::element::FieldElement;
use multilinear::mle::Mle;
use multilinear::whir_chain::{ChainConfig, ChainFormat, GrindBits};
use stark::multilinear_air::Uniforms;
use stark::multilinear_table::{
    self, CommittedTable, CommittedTables, TableLayout, TableStatement,
};
use stark::trace::TraceTable;
use stark::traits::AIR;

use crate::tables::types::{GoldilocksExtension as E, GoldilocksField as F};

/// A table as the tests hand it in.
pub(crate) type DynAir<'a> = &'a dyn AIR<Field = F, FieldExtension = E, PublicInputs = ()>;

/// One table: the AIR both sides read, the trace the prover commits, and the
/// verifier's own copy of the table's leading preprocessed columns (empty when
/// the verifier fixes none).
pub(crate) struct MlTable<'a> {
    pub air: DynAir<'a>,
    pub trace: &'a TraceTable<F, E>,
    pub preprocessed: &'a [Mle<F>],
}

impl<'a> MlTable<'a> {
    pub(crate) fn new(air: DynAir<'a>, trace: &'a TraceTable<F, E>) -> Self {
        Self {
            air,
            trace,
            preprocessed: &[],
        }
    }
}

/// The tests' WHIR config: today's format, test-scale queries. The forgeries
/// fail the bus balance or a table's zerocheck, neither of which a query count
/// changes.
fn config() -> ChainConfig {
    ChainConfig {
        log_blowup: 2,
        log_folding: 2,
        num_queries: 3,
        grind: GrindBits::default(),
        format: ChainFormat::DEFAULT,
    }
}

fn layout_of<'a>(
    air: DynAir<'a>,
    width: usize,
    num_vars: usize,
) -> Result<TableLayout<'a, F, E>, multilinear::Error> {
    TableLayout::<F, E>::new(
        air.constraint_program(),
        air.constraints_meta(),
        air.bus_interactions(),
        width,
        num_vars,
        Uniforms::default(),
    )
}

/// Proves `tables` in one multilinear proof and returns the verifier's
/// verdict, with every check on and the bus owing nothing.
///
/// The prover runs its normal algorithm on whatever trace it is given, so a
/// forgery is a real proof of a bad witness; its failing to produce one would
/// say nothing about the verifier, so that panics rather than reading as a
/// rejection.
pub(crate) fn prove_and_verify(tables: &[MlTable<'_>]) -> Result<(), multilinear::Error> {
    let config = config();
    let columns: Vec<Vec<Vec<FieldElement<F>>>> =
        tables.iter().map(|t| t.trace.columns_main()).collect();
    let shapes: Vec<(usize, usize)> = columns
        .iter()
        .map(|c| (c.len(), c[0].len().trailing_zeros() as usize))
        .collect();

    // ── prover ──
    let committed_tables = tables
        .iter()
        .zip(&columns)
        .zip(&shapes)
        .map(|((t, cols), &(width, vars))| {
            CommittedTable::from_layout(layout_of(t.air, width, vars)?, |c| {
                cols[c as usize].clone()
            })
        })
        .collect::<Result<Vec<_>, _>>()
        .expect("the prover lays out every table");
    let committed = CommittedTables::<F, E>::commit(committed_tables, &config)
        .expect("the prover commits every table");
    let mut prover = Transcript::new(b"air-negative");
    let proof = multilinear_table::multi_prove(&committed, &config, &mut prover, None)
        .expect("the multilinear prover proves any trace");

    // ── verifier: from the AIRs and the shapes alone ──
    let layouts = tables
        .iter()
        .zip(&shapes)
        .map(|(t, &(width, vars))| layout_of(t.air, width, vars))
        .collect::<Result<Vec<_>, _>>()?;
    let statements: Vec<TableStatement<'_, F, E>> = layouts
        .iter()
        .zip(tables)
        .map(|(l, t)| l.statement_with_preprocessed(t.preprocessed))
        .collect();
    let stack = multilinear_table::global_layout(&shapes, config.format.stack)?;
    let domain = multilinear::whir::Domain::<F>::new(stack.n_stack() + config.log_blowup)?;
    let mut verifier = Transcript::new(b"air-negative");
    multilinear_table::multi_verify::<F, E, _>(
        &proof,
        &statements,
        std::slice::from_ref(&stack),
        std::slice::from_ref(&domain),
        &[tables.len()],
        &FieldElement::<E>::zero(),
        &config,
        &mut verifier,
        None,
    )
}

/// [`prove_and_verify`] as a yes/no, the shape the tests' wrappers return.
pub(crate) fn verifies(tables: &[MlTable<'_>]) -> bool {
    prove_and_verify(tables).is_ok()
}

/// The table's leading `count` main columns as the verifier's preprocessed
/// copies.
pub(crate) fn leading_mles(trace: &TraceTable<F, E>, count: usize) -> Vec<Mle<F>> {
    trace.columns_main()[..count]
        .iter()
        .map(|c| Mle::new(c.clone()).expect("a power-of-two column"))
        .collect()
}
