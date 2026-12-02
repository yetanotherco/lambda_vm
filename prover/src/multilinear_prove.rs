//! The VM proved with the multilinear argument, end to end.
//!
//! Same executor, same traces and the same AIRs as [`crate::prove`]; what
//! changes is how each table is argued. Instead of a composition polynomial
//! committed by FRI, every table's own constraints and every one of its buses
//! are discharged in **one** sumcheck against one WHIR commitment for its whole
//! trace, and the LogUp argument is a fraction tree rather than auxiliary
//! columns.
//!
//! The verifier here never sees a trace. It rebuilds each table's
//! [`TableLayout`] from the AIR and the table's shape, which is the same
//! construction the prover ran, and takes the commitment roots from the proof.
//!
//! # How the preprocessed tables are bound
//!
//! BITWISE, DECODE, KECCAK_RC, REGISTER and the PAGE tables have
//! **preprocessed** columns — columns `0..num_precomputed_columns()`, fully
//! determined by the program and known to both sides. Nothing in the argument
//! itself pins them: a commitment says the prover stayed consistent with what
//! it committed, not that it committed the right thing, and a forged bitwise
//! table would otherwise prove forged lookups.
//!
//! The univariate path pins them with a second Merkle root
//! ([`AIR::precomputed_commitment`]) the verifier recomputes from the ELF. Here
//! there is no second root to compare, so the verifier does it one step later:
//! it rebuilds the columns ([`AIR::precomputed_columns`]) and evaluates its own
//! copy at the point the proof settled on, demanding the value the proof claims
//! for that column. One pass per column, which is what recomputing that root
//! costs anyway. **This is what binds a proof to its program** — DECODE's
//! preprocessed columns *are* the instruction table, and REGISTER's carry the
//! entry point.
//!
//! **The bus balance is not zero.** The COMMIT table sends the program's public
//! output on a bus whose counterparty is the statement rather than another
//! table, so what the tables must sum to is
//! [`compute_commit_bus_offset`](crate::compute_commit_bus_offset) — computed
//! against the very challenges the verifier draws, which means replaying the
//! transcript up to that point.

use crypto::fiat_shamir::default_transcript::DefaultTranscript;
use crypto::fiat_shamir::is_transcript::IsTranscript;
use executor::elf::Elf;
use executor::vm::execution::Executor;
use math::field::element::FieldElement;
use multilinear::mle::Mle;
use multilinear::whir_chain::ChainConfig;
use stark::multilinear_air::Uniforms;
use stark::multilinear_table::{
    self, CommittedTable, CommittedTables, MultiProof, TableLayout, TableStatement,
};
use stark::traits::AIR;

use crate::statement::{self, MULTILINEAR_TAG};
use crate::tables::trace_builder::Traces;
use crate::test_utils::{E, F};
use crate::{Error, FIXED_TABLE_COUNT, MaxRowsConfig, ProofOptions, RuntimePageRange, TableCounts};

/// One table's height and main width — the shape the verifier needs to rebuild
/// its layout, and all it needs.
type Shape = (usize, usize);

/// The multilinear counterpart of [`crate::VmProof`].
///
/// Carries the same statement metadata, plus every table's height. The
/// univariate path reads heights off its FRI domains; here they are stated, and
/// bound into the transcript so restating them changes every challenge.
#[derive(Debug, Clone, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct MultilinearVmProof {
    /// Every table's argument and the one opening that settles all of them,
    /// in [`VmAirs::air_refs`] order.
    pub proof: MultiProof<F, E>,
    /// Each table's height in variables, same order.
    pub table_num_vars: Vec<u8>,
    pub runtime_page_ranges: Vec<RuntimePageRange>,
    pub table_counts: TableCounts,
    pub public_output: Vec<u8>,
    pub num_private_input_pages: usize,
}

/// The blowup, fold factor and grinding the whole VM proof runs at.
///
/// The query count comes from the tallest stacked polynomial in the proof, so
/// one config covers every table: a taller stack means more rounds, and more
/// rounds is what the union bound charges for.
///
/// ★ A PRODUCTION FORMAT SITE: the process's
/// [`ZfFormat`](crate::zf_format::ZfFormat) WHIR fields (`LAMBDA_VM_ZF_WHIR_CAP`,
/// `_WHIR_FOLDS`, `_WHIR_STACK`, `_WHIR_GRIND`, `_WHIR_GRIND_BITS`) are stamped on
/// here. Unset knobs give [`ZfFormat::DEFAULT`](crate::zf_format::ZfFormat::DEFAULT)'s
/// WHIR fields (`whir_cap=auto`, `whir_folds=first6`, `whir_stack=27`,
/// `whir_grind=query`, `whir_grind_bits=18`); the five knobs at their off
/// spellings give the legacy config. The stack reaches every layout
/// through this config ([`stacks`], `CommittedTables::commit_grouped`), on the
/// prover's side and the verifier's alike.
pub fn chain_config(shapes: &[Shape]) -> ChainConfig {
    chain_config_under(crate::zf_format::ZfFormat::global(), shapes)
}

/// [`chain_config`] under an explicit format, so a test can build a knob-on
/// production config without setting the environment.
///
/// The query count is charged the fold schedule's worst round count
/// (`with_security_folds`): the schedule is part of the security accounting,
/// not a label stamped on afterwards.
///
/// ★ AND THE TALLEST STACKED POLYNOMIAL. A chain runs over a stacked
/// polynomial, and a group stacks many tables into one: its height can exceed
/// every table's own `one_stack` (narrow tables filling one polynomial). So the
/// height charged is the larger of the widest table's `one_stack` and the
/// height all the shapes would stack to together under the format's cap, which
/// bounds every group's from above ([`multilinear_table::stack_height`] is
/// monotone). At the default format (first6, blowup 2, 18 query-grind bits) Q
/// is 229 at every height of 23 or more, 228 from 15 to 22, 227 from 8 to 14,
/// 226 at 7 and 224 at 6 (`the_query_count_by_tallest_stack_at_the_default`).
/// On a block the charge does not move Q: BITWISE (21 columns of 2^20 rows)
/// stacks to 25, and the frame holds it to that height
/// (`block_whir::check_bitwise_height`). Q moves only for a statement whose
/// tallest stack is under 23, which only small test programs make.
pub fn chain_config_under(format: &crate::zf_format::ZfFormat, shapes: &[Shape]) -> ChainConfig {
    let tallest = tallest_stack(format, shapes);
    // The grind's bits come from the format with its nonce layout: P2's query
    // grind alone by default, all three under `LAMBDA_VM_ZF_WHIR_GRIND=all`. Q
    // reads the query grind only, so it is the same under both placements; at
    // the default 18 bits it is two above `LAMBDA_VM_ZF_WHIR_GRIND_BITS=20`'s,
    // to buy back the bits.
    // The rate is the format's (`LAMBDA_VM_ZF_WHIR_BLOWUP`, blowup 2 by
    // default), and Q follows from it by the same rule.
    let config = ChainConfig::with_security_folds(
        format.whir_log_blowup(),
        crate::zf_format::PRODUCTION_WHIR_LOG_FOLDING,
        format.whir_folds,
        tallest,
        crate::security_posture::chain_security_bits(),
        format
            .whir_grind
            .bits(crate::security_posture::whir_grind_bits(
                format.whir_grind_bits,
            )),
    );
    format.chain(config)
}

/// The proven-bits target [`chain_config_under`] sizes the query count for.
pub const CHAIN_SECURITY_BITS: u8 = 128;

/// The stacked height [`chain_config_under`] charges `shapes` under `format`:
/// the larger of the widest table's `one_stack` and the height all the shapes
/// would stack to together under the format's cap. A config that derives
/// further counts from the same target (the WHIR round form's later rounds)
/// takes its union bound over the same height.
pub fn tallest_stack(format: &crate::zf_format::ZfFormat, shapes: &[Shape]) -> usize {
    let widest_table = shapes
        .iter()
        .map(|&(width, num_vars)| multilinear::constraint_argument::one_stack(num_vars, width))
        .max()
        .unwrap_or(1);
    widest_table.max(multilinear_table::stack_height(shapes, format.whir_stack))
}

/// Binds the statement into the transcript before any challenge is drawn.
///
/// The univariate encoding, under a tag of its own — a WHIR proof and a FRI
/// proof must never share a transcript prefix — followed by what only this path
/// states: the table heights and the parameters the argument runs at.
///
/// ⚠ Padded like the continuation statements, and for the same reason: the
/// roots absorbed next have to start on a field element boundary, and two
/// variable-length fields (`public_output`, `table_num_vars`) sit between them
/// and the fixed prefix. `runtime_page_ranges` is sixteen bytes an entry and
/// does not move the alignment.
#[allow(clippy::too_many_arguments)]
pub(crate) fn absorb(
    t: &mut impl crypto::fiat_shamir::is_transcript::IsTranscript<E>,
    elf_digest: &[u8; 32],
    public_output: &[u8],
    table_counts: &TableCounts,
    num_private_input_pages: usize,
    runtime_page_ranges: &[RuntimePageRange],
    table_num_vars: &[u8],
    config: &ChainConfig,
) {
    absorb_tagged(
        t,
        MULTILINEAR_TAG,
        "monolithic",
        elf_digest,
        public_output,
        table_counts,
        &[],
        num_private_input_pages,
        runtime_page_ranges,
        table_num_vars,
        config,
    );
}

/// [`absorb`] under `tag` — the block prover's statement is this one under a
/// tag of its own (`crate::block_whir`), so a block proof and a monolithic one
/// never share a transcript prefix. `kind` names it in the padding diagnostic.
/// `more_counts` follow the table counts, each a little-endian `u64` (the
/// block's fused memory tables under that format; none otherwise, which is
/// the statement as it always was).
#[allow(clippy::too_many_arguments)]
pub(crate) fn absorb_tagged(
    t: &mut impl crypto::fiat_shamir::is_transcript::IsTranscript<E>,
    tag: &[u8],
    kind: &str,
    elf_digest: &[u8; 32],
    public_output: &[u8],
    table_counts: &TableCounts,
    more_counts: &[u64],
    num_private_input_pages: usize,
    runtime_page_ranges: &[RuntimePageRange],
    table_num_vars: &[u8],
    config: &ChainConfig,
) {
    let mut len = 0usize;

    t.append_bytes(tag);
    len += tag.len();
    t.append_bytes(elf_digest);
    len += elf_digest.len();

    t.append_bytes(&(public_output.len() as u64).to_le_bytes());
    len += size_of::<u64>();
    t.append_bytes(public_output);
    len += public_output.len();

    len += statement::absorb_table_counts(t, table_counts);
    for count in more_counts {
        t.append_bytes(&count.to_le_bytes());
        len += size_of::<u64>();
    }
    t.append_bytes(&(num_private_input_pages as u64).to_le_bytes());
    len += size_of::<u64>();

    t.append_bytes(&(runtime_page_ranges.len() as u64).to_le_bytes());
    len += size_of::<u64>();
    for r in runtime_page_ranges {
        let &RuntimePageRange { base, count } = r;
        t.append_bytes(&base.to_le_bytes());
        len += size_of_val(&base);
        t.append_bytes(&count.to_le_bytes());
        len += size_of_val(&count);
    }

    // Every table's height. A prover who shrank a table would have to state the
    // smaller height here, which moves every challenge.
    t.append_bytes(&(table_num_vars.len() as u64).to_le_bytes());
    len += size_of::<u64>();
    t.append_bytes(table_num_vars);
    len += table_num_vars.len();

    // The parameters the argument runs at: derived from the heights above, but
    // absorbed rather than assumed, so the two sides agree in the transcript and
    // not only in the code.
    let &ChainConfig {
        log_blowup,
        // ★ Absorbed as `fold_word()`: `log_folding` itself (4u64) at the
        // default fold schedule, a tagged word binding the schedule otherwise.
        log_folding: _,
        num_queries,
        grind,
        // ⚠ Format, NOT absorbed except the fold schedule, through the word
        // above: verifier-side constants (see `lfm::whir_statement::push_config`,
        // the emitter's twin of this). The nonce layout among them; the grind
        // bits it follows from are the trailer below.
        format: _,
    } = config;
    for value in [log_blowup as u64, config.fold_word(), num_queries as u64] {
        t.append_bytes(&value.to_le_bytes());
        len += size_of_val(&value);
    }
    let trailer = [grind.folding, grind.ood, grind.query];
    t.append_bytes(&trailer);
    len += trailer.len();

    statement::absorb_statement_padding(
        t,
        kind,
        len,
        &[
            ("public_output", public_output.len()),
            ("runtime_page_ranges", runtime_page_ranges.len()),
            ("table_num_vars", table_num_vars.len()),
        ],
    );
}

/// Every table's `(main width, height in variables)`, checked to be what the
/// AIR says and a power of two tall.
pub(crate) fn shapes_of(pairs: &[crate::AirTracePair<'_>]) -> Result<Vec<Shape>, Error> {
    pairs
        .iter()
        .map(|(air, trace, _)| {
            // The table's own shape, not its columns: transposing the trace to
            // count it is the whole trace copied for two numbers.
            let width = trace.main_table.width;
            let rows = trace.main_table.height;
            if width == 0 || !rows.is_power_of_two() {
                return Err(Error::Prover(format!(
                    "{}: {width} columns of {rows} rows, which the hypercube cannot hold",
                    air.name(),
                )));
            }
            if width != air.trace_layout().0 {
                return Err(Error::Prover(format!(
                    "{}: trace has {width} main columns, the AIR declares {}",
                    air.name(),
                    air.trace_layout().0,
                )));
            }
            Ok((width, rows.trailing_zeros() as usize))
        })
        .collect()
}

/// Proves an ELF the multilinear way.
pub fn prove_with_options_and_inputs(
    elf_bytes: &[u8],
    private_inputs: &[u8],
    proof_options: &ProofOptions,
    max_rows: &MaxRowsConfig,
) -> Result<MultilinearVmProof, Error> {
    let program = Elf::load(elf_bytes).map_err(|e| Error::ElfLoad(format!("{e}")))?;
    let result = Executor::new(&program, private_inputs.to_vec())
        .map_err(|e| Error::Execution(format!("{e}")))?
        .run()
        .map_err(|e| Error::Execution(format!("{e}")))?;

    let mut traces = Traces::from_elf_and_logs(&program, &result.logs, max_rows, private_inputs)?;
    drop(result);

    let table_counts = traces.table_counts();
    let runtime_page_ranges = traces.runtime_page_ranges();
    let num_private_input_pages = traces
        .page_configs
        .iter()
        .filter(|c| c.is_private_input)
        .count();
    let public_output = traces.public_output_bytes.clone();

    let inputs = crate::BlockAirInputs::new(
        proof_options,
        &program,
        crate::cpu_heights_from_traces(&traces),
        &public_output,
    )?;
    let airs = crate::block_airs(
        &program,
        proof_options,
        &traces.page_configs,
        &table_counts,
        &inputs,
        crate::tables::keccak_rnd::KeccakRndForm::Full,
        crate::tables::memw_aligned::MemwAlignedOrder::Lt,
        crate::tables::register::RegisterFormat::Tokens32,
        crate::tables::ecdas::EcdasForm::Bytes,
    );

    let mut pairs = airs.air_trace_pairs(&mut traces);
    let shapes = shapes_of(&pairs)?;
    let table_num_vars: Vec<u8> = shapes.iter().map(|&(_, n)| n as u8).collect();
    let config = chain_config(&shapes);

    // Commit every table against the layout the verifier will rebuild.
    let mut committed = Vec::with_capacity(pairs.len());
    for ((air, trace, _), &(width, num_vars)) in pairs.iter_mut().zip(&shapes) {
        let layout = layout_of(*air, width, num_vars)
            .map_err(|e| Error::Prover(format!("{}: {e:?}", air.name())))?;
        let mut columns = trace.columns_main();
        // The verifier will rebuild these and demand the proof open to them, so a
        // trace that disagrees produces a proof nobody can verify. Better to say
        // so here than to hand out that proof.
        for (col, expected) in air.precomputed_columns().iter().enumerate() {
            if columns.get(col) != Some(expected) {
                return Err(Error::Prover(format!(
                    "{}: preprocessed column {col} is not what the program implies",
                    air.name(),
                )));
            }
        }
        committed.push(
            // Moved, not cloned: `columns` is this iteration's own transpose
            // of the trace and nothing reads it afterwards.
            CommittedTable::from_layout(layout, |col| core::mem::take(&mut columns[col as usize]))
                .map_err(|e| Error::Prover(format!("{}: {e:?}", air.name())))?,
        );
    }

    // One commitment for every table in the proof: the opening is nearly all of
    // a proof's bytes, and one settles them all.
    let proof = crate::with_whir_hash!(|H| {
        // ★ Inside the dispatch, because the transcript's hash is part of
        // the configuration and `H` does not exist outside this block. The
        // bound on `multi_prove`/`multi_verify` rejects any other spelling.
        let mut transcript =
            DefaultTranscript::<E, <H as multilinear::whir_hash::WhirHash>::Transcript>::new(&[]);
        absorb(
            &mut transcript,
            &statement::elf_digest(elf_bytes),
            &public_output,
            &table_counts,
            num_private_input_pages,
            &runtime_page_ranges,
            &table_num_vars,
            &config,
        );
        let committed = CommittedTables::<_, _, H>::commit(committed, &config)
            .map_err(|e| Error::Prover(format!("{e:?}")))?;
        multilinear_table::multi_prove(&committed, &config, &mut transcript, None)
            .map_err(|e| Error::Prover(format!("{e:?}")))?
    });

    Ok(MultilinearVmProof {
        proof,
        table_num_vars,
        runtime_page_ranges,
        table_counts,
        public_output,
        num_private_input_pages,
    })
}

/// [`prove_with_options_and_inputs`] with no private input.
pub fn prove_with_options(
    elf_bytes: &[u8],
    proof_options: &ProofOptions,
    max_rows: &MaxRowsConfig,
) -> Result<MultilinearVmProof, Error> {
    prove_with_options_and_inputs(elf_bytes, &[], proof_options, max_rows)
}

/// One table's layout, from the AIR and its shape alone. Both sides call this.
pub(crate) fn layout_of<'a>(
    air: &'a dyn AIR<Field = F, FieldExtension = E, PublicInputs = ()>,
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
    .map(|layout| {
        // What a table's digest reads (local lookups): the AIR's count, as
        // the verifier's digests take it.
        layout.with_preprocessed_count(declared_preprocessed_count(air))
    })
}

/// The number of preprocessed columns `air` DECLARES: its
/// `num_precomputed_columns()` when it is preprocessed, none otherwise.
pub(crate) fn declared_preprocessed_count(
    air: &dyn AIR<Field = F, FieldExtension = E, PublicInputs = ()>,
) -> usize {
    if air.is_preprocessed() {
        air.num_precomputed_columns()
    } else {
        0
    }
}

/// A verifier's copy of a table's preprocessed columns: exactly as many as the
/// AIR declares ([`declared_preprocessed_count`]), or a refusal by name.
///
/// ⛔ The statement a verifier builds from these columns checks as many
/// columns as it is handed (`TableLayout::statement_with_preprocessed`), and
/// an AIR that declares fixed columns by count alone has no column builder and
/// hands none. Taken as handed, such a table's "fixed" columns would be bound
/// by nothing and its rows would be the prover's. So the count is the AIR's
/// declaration, and a list of another length is refused before any proof byte
/// is read.
pub(crate) fn verifier_preprocessed_mles(
    air: &dyn AIR<Field = F, FieldExtension = E, PublicInputs = ()>,
) -> Result<Vec<Mle<F>>, Error> {
    let declared = declared_preprocessed_count(air);
    let columns = preprocessed_mles(air)?;
    if columns.len() != declared {
        return Err(Error::InvalidTableCounts(format!(
            "{}: the AIR declares {declared} preprocessed columns and hands {}",
            air.name(),
            columns.len()
        )));
    }
    Ok(columns)
}

/// Each commitment group's stack and the domain it is committed over, rebuilt
/// from the shapes and the split alone — the verifier never takes either from
/// the proof.
pub(crate) fn stacks(
    shapes: &[Shape],
    sizes: &[usize],
    config: &ChainConfig,
) -> Result<
    (
        Vec<multilinear::stacking::StackedLayout>,
        Vec<multilinear::whir::Domain<F>>,
    ),
    Error,
> {
    let layouts = multilinear_table::global_layouts(shapes, sizes, config.format.stack)
        .map_err(|e| Error::Prover(format!("{e:?}")))?;
    let domains = layouts
        .iter()
        .map(|layout| {
            multilinear::whir::Domain::<F>::new(layout.n_stack() + config.log_blowup)
                .map_err(|e| Error::Prover(format!("{e:?}")))
        })
        .collect::<Result<_, _>>()?;
    Ok((layouts, domains))
}

/// A table's preprocessed columns as MLEs, empty for a table that has none.
pub(crate) fn preprocessed_mles(
    air: &dyn AIR<Field = F, FieldExtension = E, PublicInputs = ()>,
) -> Result<Vec<Mle<F>>, Error> {
    air.precomputed_columns()
        .into_iter()
        .map(|values| Mle::new(values).map_err(|e| Error::Prover(format!("{}: {e:?}", air.name()))))
        .collect()
}

/// The tallest table a monolithic proof may state, in variables: an LDE of at
/// least twice its rows (blowup ≥ 2) must fit the field's two-adic subgroup.
pub(crate) const MAX_STATED_TABLE_VARS: u64 =
    <F as math::field::traits::IsFFTField>::TWO_ADICITY - 1;

/// Refuses a stated table height no domain can hold
/// ([`MAX_STATED_TABLE_VARS`]): checked before any shift or stack is computed
/// from the proof's heights.
pub(crate) fn check_stated_heights(table_num_vars: &[u8]) -> Result<(), Error> {
    match table_num_vars
        .iter()
        .enumerate()
        .find(|&(_, &n)| u64::from(n) > MAX_STATED_TABLE_VARS)
    {
        Some((idx, &n)) => Err(Error::InvalidTableCounts(format!(
            "table {idx} states 2^{n} rows; a table takes at most 2^{MAX_STATED_TABLE_VARS}"
        ))),
        None => Ok(()),
    }
}

/// Verifies a proof from [`prove_with_options_and_inputs`].
pub fn verify_with_options(
    proof: &MultilinearVmProof,
    elf_bytes: &[u8],
    proof_options: &ProofOptions,
) -> Result<bool, Error> {
    let program = Elf::load(elf_bytes).map_err(|e| Error::ElfLoad(format!("{e}")))?;

    // A prover choosing the counts chooses the constraint sets, so they are
    // checked before an AIR is built off them.
    proof.table_counts.validate()?;
    let max_pages = crate::tables::page::max_private_input_pages();
    if proof.num_private_input_pages > max_pages {
        return Err(Error::InvalidTableCounts(format!(
            "num_private_input_pages ({}) exceeds max ({max_pages})",
            proof.num_private_input_pages,
        )));
    }

    let page_configs = Traces::page_configs_from_elf_and_runtime(
        &program,
        &proof.runtime_page_ranges,
        proof.num_private_input_pages,
        proof.proof.tables.len(),
    )?;

    // Checked: the counts are prover-supplied and release builds wrap on
    // overflow, so a plain sum would let one astronomically large field still
    // match the sub-proof count and reach `VmAirs::new`, which sizes a `Vec`
    // from that field directly.
    let Some(expected) = proof
        .table_counts
        .total()
        .and_then(|t| t.checked_add(FIXED_TABLE_COUNT))
        .and_then(|t| t.checked_add(page_configs.len()))
    else {
        return Err(Error::InvalidTableCounts(
            "the table counts do not sum to a usize".to_string(),
        ));
    };
    if expected != proof.proof.tables.len() {
        return Err(Error::InvalidTableCounts(format!(
            "table_counts total ({}) + {FIXED_TABLE_COUNT} fixed + {} pages = {expected}, but the proof carries {} tables",
            expected - FIXED_TABLE_COUNT - page_configs.len(),
            page_configs.len(),
            proof.proof.tables.len(),
        )));
    }
    if proof.table_num_vars.len() != proof.proof.tables.len() {
        return Err(Error::InvalidTableCounts(format!(
            "the proof carries {} tables but {} heights",
            proof.proof.tables.len(),
            proof.table_num_vars.len(),
        )));
    }
    // The heights are the proof's: refuse any no domain can hold (an LDE of at
    // least twice the table, inside the field's two-adic subgroup) before a
    // shift or a stack is computed from one.
    check_stated_heights(&proof.table_num_vars)?;

    // The CPU heights the proof states fix the CPU timestamps and the final PC
    // timestamp; REGISTER's FINI is the halted file of the public output.
    let cpu_start = crate::cpu_proof_start(true, &proof.table_counts);
    let cpu_heights: Vec<usize> = cpu_start
        .checked_add(proof.table_counts.cpu)
        .and_then(|end| proof.table_num_vars.get(cpu_start..end))
        .ok_or_else(|| {
            Error::InvalidTableCounts("the proof states fewer heights than CPU tables".into())
        })?
        .iter()
        .map(|&vars| 1usize << vars.min(63))
        .collect();
    let inputs =
        crate::BlockAirInputs::new(proof_options, &program, cpu_heights, &proof.public_output)?;
    let airs = crate::block_airs(
        &program,
        proof_options,
        &page_configs,
        &proof.table_counts,
        &inputs,
        crate::tables::keccak_rnd::KeccakRndForm::Full,
        crate::tables::memw_aligned::MemwAlignedOrder::Lt,
        crate::tables::register::RegisterFormat::Tokens32,
        crate::tables::ecdas::EcdasForm::Bytes,
    );
    // The CPU heights were read at `cpu_proof_start`: the tables must be there.
    airs.check_cpu_position(&proof.table_counts)?;
    let air_refs = airs.air_refs();
    if air_refs.len() != proof.proof.tables.len() {
        return Err(Error::InvalidTableCounts(format!(
            "the layout has {} tables, the proof carries {}",
            air_refs.len(),
            proof.proof.tables.len(),
        )));
    }

    // The width is the AIR's, never the proof's; only the height is stated.
    let shapes: Vec<Shape> = air_refs
        .iter()
        .zip(&proof.table_num_vars)
        .map(|(air, &num_vars)| (air.trace_layout().0, num_vars as usize))
        .collect();
    let config = chain_config(&shapes);

    let layouts: Vec<TableLayout<'_, F, E>> = air_refs
        .iter()
        .zip(&shapes)
        .map(|(air, &(width, num_vars))| {
            layout_of(*air, width, num_vars)
                .map_err(|e| Error::Prover(format!("{}: {e:?}", air.name())))
        })
        .collect::<Result<_, _>>()?;
    // The preprocessed columns, rebuilt from the ELF. Nothing else in the
    // argument says a preprocessed table is the one the program implies: the
    // commitment binds the prover to what it committed, not to the right thing.
    // As many columns as each AIR declares, never as many as it hands.
    let preprocessed: Vec<Vec<Mle<F>>> = air_refs
        .iter()
        .map(|air| verifier_preprocessed_mles(*air))
        .collect::<Result<_, _>>()?;
    let statements: Vec<TableStatement<'_, F, E>> = layouts
        .iter()
        .zip(&preprocessed)
        .map(|(layout, cols)| layout.statement_with_preprocessed(cols))
        .collect();

    // The stack every table's columns share, rebuilt from the shapes alone. A
    // monolithic proof commits them all together, so there is one group.
    let sizes = [shapes.len()];
    let (layouts, domains) = stacks(&shapes, &sizes, &config)?;

    Ok(crate::with_whir_hash!(|H| {
        // ★ Inside the dispatch, because the transcript's hash is part of
        // the configuration and `H` does not exist outside this block. The
        // bound on `multi_prove`/`multi_verify` rejects any other spelling.
        let mut transcript =
            DefaultTranscript::<E, <H as multilinear::whir_hash::WhirHash>::Transcript>::new(&[]);
        absorb(
            &mut transcript,
            &statement::elf_digest(elf_bytes),
            &proof.public_output,
            &proof.table_counts,
            proof.num_private_input_pages,
            &proof.runtime_page_ranges,
            &proof.table_num_vars,
            &config,
        );
        // What the tables owe: the COMMIT bus's counterparty is the statement,
        // and its offset depends on the very challenges `multi_verify` is about
        // to draw — so the transcript is replayed to that point on a fork.
        //
        // ★ Inside the dispatch with the transcript it forks. Those challenges
        // are a function of the configuration's sponge, so computing them
        // against a transcript of a different hash is the same defect one level
        // down, and just as quiet.
        //
        // ★ The block is CALLED, not re-spelled: a replay is a third side of the
        // roots-block agreement, and the epoch path's `owed` broke precisely by
        // being a second spelling that did not grow a list the block had grown.
        // This path opens nothing out of band, so `derived` is empty and not one
        // byte of any transcript moves; what changes is that it cannot drift.
        let mut probe = transcript.clone();
        multilinear_table::absorb_roots::<E, _>(&mut probe, &proof.proof.roots, &[]);
        let z: FieldElement<E> = probe.sample_field_element();
        let alpha: FieldElement<E> = probe.sample_field_element();
        // `start_index` is the carried x254: zero for a monolithic proof.
        let Some(owed) = crate::compute_commit_bus_offset(&proof.public_output, 0, &z, &alpha)
        else {
            return Ok(false);
        };
        multilinear_table::multi_verify::<_, _, _, H>(
            &proof.proof,
            &statements,
            &layouts,
            &domains,
            &sizes,
            &owed,
            &config,
            &mut transcript,
            None,
        )
        .is_ok()
    }))
}
