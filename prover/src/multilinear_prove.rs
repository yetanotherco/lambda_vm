//! Shared layouts, transcript binding and chain parameters for WHIR proofs.

use multilinear::mle::Mle;
use multilinear::whir_chain::ChainConfig;
use stark::multilinear_air::Uniforms;
use stark::multilinear_table::{self, TableLayout};
use stark::traits::AIR;

use crate::statement;
use crate::table_airs::{E, F};
use crate::{Error, RuntimePageRange, TableCounts};

/// One table's height and main width — the shape the verifier needs to rebuild
/// its layout, and all it needs.
type Shape = (usize, usize);

/// The blowup, fold factor and grinding for a WHIR proof.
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
/// prover's side and the verifier's alike. Tests only: production builds
/// name their format ([`chain_config_under`]).
#[cfg(test)]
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
/// monotone). At the default 128-bit target (first6, blowup 2, 18
/// query-grind bits) Q
/// is 229 at every height of 23 or more, 228 from 15 to 22, 227 from 8 to 14,
/// 226 at 7 and 224 at 6 (`the_query_count_by_tallest_stack_at_the_default`).
/// On a block the charge does not move Q: BITWISE (21 columns of 2^20 rows)
/// stacks to 25, and the frame holds it to that height
/// (`block_whir::check_bitwise_height`). Q moves only for a statement whose
/// tallest stack is under 23, which only small test programs make.
pub fn chain_config_under(format: &crate::zf_format::ZfFormat, shapes: &[Shape]) -> ChainConfig {
    chain_config_under_trusted(format, shapes, None)
}

/// [`chain_config_under`] with a query grind the caller takes from a build constant, never from a
/// format word: under `security-160` the format's grind is reset to the production one, except
/// `trusted_query` (the 160-bit last level's own, `lfm::last_level::SEC160_LAST_GRIND`).
pub(crate) fn chain_config_under_trusted(
    format: &crate::zf_format::ZfFormat,
    shapes: &[Shape],
    trusted_query: Option<u8>,
) -> ChainConfig {
    let tallest = tallest_stack(format, shapes);
    // The grind's bits come from the format with its nonce layout: P2's query
    // grind alone by default, all three under `LAMBDA_VM_ZF_WHIR_GRIND=all`. Q
    // reads the query grind only, so it is the same under both placements; at
    // the default 18 bits it is two above `LAMBDA_VM_ZF_WHIR_GRIND_BITS=20`'s,
    // to buy back the bits.
    // The rate is the format's (`LAMBDA_VM_ZF_WHIR_BLOWUP`, blowup 2 by
    // default), and Q follows from it by the same rule.
    let mut grind = format
        .whir_grind
        .bits(crate::security_posture::whir_grind_bits(
            format.whir_grind_bits,
        ));
    if cfg!(feature = "security-160") {
        // The profile fixes the query cost even under a measuring format; a trusted override is a
        // build constant (the 160-bit last level's own grind).
        grind.query = crate::security_posture::whir_grind_bits(
            trusted_query.unwrap_or(crate::zf_format::PRODUCTION_WHIR_GRIND_BITS),
        );
    }
    let config = ChainConfig::with_security_folds(
        format.whir_log_blowup(),
        crate::zf_format::PRODUCTION_WHIR_LOG_FOLDING,
        format.whir_folds,
        tallest,
        crate::security_posture::chain_security_bits(),
        grind,
    );
    format.chain(config)
}

/// The WHIR query target for the default or opt-in `security-160` build.
pub const CHAIN_SECURITY_BITS: u8 = if cfg!(feature = "security-160") {
    160
} else {
    128
};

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

/// Binds a standalone statement in tests of the WHIR transcript and arguments.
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
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn absorb(
    t: &mut impl crypto::fiat_shamir::is_transcript::IsTranscript<E>,
    elf_digest: &multilinear::whir_commit::Commitment,
    public_output: &[u8],
    table_counts: &TableCounts,
    num_private_input_pages: usize,
    runtime_page_ranges: &[RuntimePageRange],
    table_num_vars: &[u8],
    config: &ChainConfig,
) {
    absorb_tagged(
        t,
        crate::statement::MULTILINEAR_TAG,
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

/// Binds the block statement into the WHIR transcript under its domain tag.
/// The padding diagnostic names the statement by `kind`. The little-endian
/// `u64` counts in `more_counts` follow the table counts.
#[allow(clippy::too_many_arguments)]
pub(crate) fn absorb_tagged(
    t: &mut impl crypto::fiat_shamir::is_transcript::IsTranscript<E>,
    tag: &[u8],
    kind: &str,
    elf_digest: &multilinear::whir_commit::Commitment,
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
#[cfg(test)]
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

pub(crate) fn layout_of<'a>(
    air: &'a dyn AIR<Field = F, FieldExtension = E, PublicInputs = ()>,
    width: usize,
    num_vars: usize,
) -> Result<TableLayout<'a, F, E>, multilinear::Error> {
    refuse_boundary_constraints(air, num_vars)?;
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

/// Refuses an AIR that declares a boundary constraint: the multilinear
/// statement is the transition constraints and the bus, and never reads
/// [`AIR::boundary_constraints`], so a declared one would be dropped, on the
/// prover and the verifier alike. The one constraint an `AirWithBuses` adds
/// itself, its LogUp accumulator's start (the last auxiliary column at 0 on
/// the first row), belongs to the auxiliary columns the bus replaces, and is
/// let through.
pub(crate) fn refuse_boundary_constraints(
    air: &dyn AIR<Field = F, FieldExtension = E, PublicInputs = ()>,
    num_vars: usize,
) -> Result<(), multilinear::Error> {
    use math::field::element::FieldElement;
    let challenges = [FieldElement::<E>::zero(), FieldElement::<E>::zero()];
    let aux = air.trace_layout().1;
    let declared = air
        .boundary_constraints(&(), &challenges, None, 1 << num_vars)
        .constraints
        .into_iter()
        .filter(|bc| {
            let accumulator_start = bc.is_aux
                && aux > 0
                && bc.col == aux - 1
                && bc.step == 0
                && bc.value == FieldElement::<E>::zero();
            !accumulator_start
        })
        .count();
    if declared > 0 {
        return Err(multilinear::Error::MalformedConstraints(format!(
            "{}: {declared} boundary constraints, which the multilinear statement does not take",
            air.name()
        )));
    }
    Ok(())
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

/// The tallest table a WHIR proof may state, in variables: an LDE of at
/// least twice its rows (blowup ≥ 2) must fit the field's two-adic subgroup.
pub(crate) const MAX_STATED_TABLE_VARS: u64 =
    <F as math::field::traits::IsFFTField>::TWO_ADICITY - 1;
