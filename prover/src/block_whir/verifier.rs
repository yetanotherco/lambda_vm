//! The block verifier: the frame a verifier derives from the program and a
//! statement before any root, the local-table checks, and the verifying
//! entries.

use super::*;

/// The ELF bytes authenticate the statement. Resident callers also have the
/// matching parsed program for execution and plan derivation.
#[derive(Clone, Copy)]
pub(crate) struct BlockProgram<'a> {
    pub(crate) elf: &'a [u8],
    parsed: Option<&'a Elf>,
}

impl<'a> From<&'a [u8]> for BlockProgram<'a> {
    fn from(elf: &'a [u8]) -> Self {
        Self { elf, parsed: None }
    }
}

impl<'a> BlockProgram<'a> {
    pub(crate) fn loaded(elf: &'a [u8], parsed: &'a Elf) -> Self {
        Self {
            elf,
            parsed: Some(parsed),
        }
    }

    pub(crate) fn parse(self) -> Result<ParsedProgram<'a>, Error> {
        match self.parsed {
            Some(program) => Ok(ParsedProgram::Cached(program)),
            None => Elf::load(self.elf)
                .map(ParsedProgram::Owned)
                .map_err(|e| Error::ElfLoad(e.to_string())),
        }
    }
}

pub(crate) enum ParsedProgram<'a> {
    Cached(&'a Elf),
    Owned(Elf),
}

impl AsRef<Elf> for ParsedProgram<'_> {
    fn as_ref(&self) -> &Elf {
        match self {
            Self::Cached(program) => program,
            Self::Owned(program) => program,
        }
    }
}

/// What a verifier derives from the program and a statement before any root,
/// once the statement's checks pass. The host verifier and the recursion's tree
/// plan both start from it, so they check one statement the same way.
pub(crate) struct BlockFrame {
    pub(crate) tag: Vec<u8>,
    pub(crate) decoded: std::sync::Arc<crate::tables::decode::Decoded>,
    pub(crate) page_configs: Vec<crate::tables::page::PageConfig>,
    /// The page tables cut from [`Self::page_configs`] under the format's page
    /// runs ([`block_page_tables`]), in AIR order.
    pub(crate) page_tables: Vec<crate::tables::page_w::PageTable>,
    pub(crate) airs: VmAirs,
    /// Per table in [`VmAirs::air_refs`] order: the AIR's width and the stated
    /// height in variables.
    pub(crate) shapes: Vec<(usize, usize)>,
    pub(crate) config: multilinear::whir_chain::ChainConfig,
    /// The proof's table order: AIR indices, the groups concatenated.
    pub(crate) order: Vec<usize>,
    /// Tables per group.
    pub(crate) sizes: Vec<usize>,
    /// Each group's stack and domain, from the shapes and the verifier's stack
    /// cap.
    pub(crate) stack_layouts: Vec<multilinear::stacking::StackedLayout>,
    pub(crate) domains: Vec<multilinear::whir::Domain<F>>,
    /// Under local lookups ([`BlockFormat::local_lookups`]): the index of the
    /// first LOCAL_BYTES table, after every other ([`check_local_groups`]):
    /// where the in-guest plan routes their fixed columns.
    pub(crate) local_base: Option<usize>,
}

/// The statement's checks, and what they leave: the counts within bounds, the
/// page layout the ELF and the ranges imply, one height per table the counts
/// imply, each height under its cap, the AIR set, the groups an exact partition within the group maximum
/// and each within the stack budget.
pub(crate) fn block_frame(
    statement: BlockStatement<'_>,
    elf_bytes: &[u8],
    proof_options: &ProofOptions,
    format: &BlockFormat,
) -> Result<BlockFrame, Error> {
    block_frame_laps(statement, elf_bytes.into(), proof_options, format, None)
}

/// [`block_frame`], with the seconds of its parts pushed onto `laps` when
/// given: the ELF, the pages, the AIRs, the statement's checks and config,
/// the groups' stacks.
pub(crate) fn block_frame_laps(
    statement: BlockStatement<'_>,
    program: BlockProgram<'_>,
    proof_options: &ProofOptions,
    format: &BlockFormat,
    laps: Option<&mut Vec<(&'static str, f64)>>,
) -> Result<BlockFrame, Error> {
    // A verification's own context when inside one, else an ordinary
    // block's (no header): never the process's header.
    crate::closedr::within_verifier(|| {
        block_frame_in(statement, program, proof_options, format, laps)
    })
}

fn block_frame_in(
    statement: BlockStatement<'_>,
    program: BlockProgram<'_>,
    proof_options: &ProofOptions,
    format: &BlockFormat,
    mut laps: Option<&mut Vec<(&'static str, f64)>>,
) -> Result<BlockFrame, Error> {
    let mut at = Instant::now();
    let mut lap = |name: &'static str| {
        if let Some(laps) = laps.as_deref_mut() {
            laps.push((name, at.elapsed().as_secs_f64()));
            at = Instant::now();
        }
    };
    check_memory_format(format)?;
    // At most the tables a block states, before anything is built from them.
    check_table_count(statement.table_num_vars.len())?;
    let elf_bytes = program.elf;
    let parsed = program.parse()?;
    let program = parsed.as_ref();
    lap("elf");

    validate_block_counts(statement.table_counts)?;
    let max_pages = crate::tables::page::max_private_input_pages();
    if statement.num_private_input_pages > max_pages && crate::closedr::edge_pages().is_none() {
        return Err(Error::InvalidTableCounts(format!(
            "num_private_input_pages ({}) exceeds max ({max_pages})",
            statement.num_private_input_pages,
        )));
    }
    // The retired fused memory tables: none, any stated pair refused.
    fused_tables(statement.fused_memory)?;
    // None of the tables the word memory format retires (LOAD, STORE, MEMW,
    // MEMW_A), and the word tables' counts.
    retired_tables(statement.table_counts)?;
    let words = stated_word_counts(statement.word_memory)?;
    // No table of a retired chip (IS_WH, BLAKE3, ECSM, HINT).
    chip_tables(statement.table_counts, statement.word_memory)?;
    // The call tables: only kinds this build knows and whose table has
    // landed, in increasing order, each under its cap.
    let calls = crate::call_tables::call_tables_of(statement.call_tables)?;
    let num_tables = statement.table_num_vars.len();
    // Every table but the page tables, from the statement's counts.
    let Some(other_tables) = statement
        .table_counts
        .total()
        .and_then(|t| t.checked_add(FIXED_TABLE_COUNT - usize::from(crate::closedr::drops_halt())))
        .and_then(|t| words.iter().try_fold(t, |t, &n| t.checked_add(n)))
        .and_then(|t| calls.iter().try_fold(t, |t, &(_, n)| t.checked_add(n)))
    else {
        return Err(Error::InvalidTableCounts(
            "the table counts do not sum to a usize".to_string(),
        ));
    };
    // The page tables the statement can hold: its tables less every other one.
    let Some(page_room) = num_tables.checked_sub(other_tables) else {
        return Err(Error::InvalidTableCounts(format!(
            "the statement's counts imply {other_tables} tables besides its pages and it states \
             {num_tables} heights"
        )));
    };
    // PoC closed ranges: range 1's pages are its EDGE pages (private-init)
    // and its runtime pages, from the verifier's header.
    let page_configs = match crate::closedr::edge_pages() {
        Some(edge) => {
            let configs = crate::closedr::verifier_pages(
                &edge,
                statement.runtime_page_ranges,
                max_block_pages(page_room, format),
            )?;
            let private = configs.iter().filter(|c| c.is_private_input).count();
            if private != statement.num_private_input_pages
                || configs.len() > max_block_pages(page_room, format)
            {
                return Err(Error::InvalidTableCounts(
                    "closedr: range 1's private pages are not its EDGE pages".into(),
                ));
            }
            configs
        }
        None => Traces::page_configs_from_elf_and_runtime(
            program,
            statement.runtime_page_ranges,
            statement.num_private_input_pages,
            max_block_pages(page_room, format),
        )?,
    };
    // At most the runtime pages a block holds, before any page table (and so
    // any page's fixed column) is built from them.
    check_runtime_pages(statement.runtime_page_ranges)?;
    // The page tables: cut by the verifier from its own page list, at its own
    // page runs.
    let page_tables = block_page_tables(&page_configs, format)?;
    lap("pages");
    let Some(expected) = other_tables
        .checked_add(page_tables.len())
        .and_then(|t| t.checked_add(crate::closedr::edge_count()))
    else {
        return Err(Error::InvalidTableCounts(
            "the table counts do not sum to a usize".to_string(),
        ));
    };
    // Under local lookups the LOCAL_BYTES tables come after every other: how
    // many is the statement's, held below to one a group with a local
    // sender.
    let local_count = if format.local_lookups() {
        num_tables.checked_sub(expected).ok_or_else(|| {
            Error::InvalidTableCounts(format!(
                "the statement implies {expected} tables and states {num_tables} heights",
            ))
        })?
    } else if expected != num_tables {
        return Err(Error::InvalidTableCounts(format!(
            "the statement implies {expected} tables and states {num_tables} heights",
        )));
    } else {
        0
    };
    check_table_heights(statement.table_num_vars)?;
    check_bitwise_height(statement.table_num_vars)?;
    check_chunked_heights(statement.table_counts, statement.table_num_vars)?;

    let cpu_heights = block_cpu_heights(statement.table_counts, statement.table_num_vars)?;
    let tag = block_format_tag(format);
    let inputs = BlockAirInputs::new(proof_options, program, cpu_heights, statement.public_output)?
        .decoded(program, elf_bytes, &tag)?;
    // The page tables are built straight from the list.
    let mut airs = block_airs(
        program,
        proof_options,
        statement.table_counts,
        &inputs,
        format.keccak_rnd,
        format.ecdas,
    );
    airs.with_word_memory_at(proof_options, words, &page_configs, format.page_run_log2)?;
    airs.with_call_tables(proof_options, &calls)?;
    airs.with_local_bytes(proof_options, local_count);
    lap("airs");
    // The CPU heights were read at `cpu_proof_start`: the tables must be there.
    airs.check_cpu_position(statement.table_counts)?;
    let air_refs = airs.air_refs();
    if air_refs.len() != num_tables {
        return Err(Error::InvalidTableCounts(format!(
            "the layout has {} tables, the statement {num_tables}",
            air_refs.len(),
        )));
    }
    // Every word table at most the block's chunk.
    check_word_heights(
        air_refs
            .iter()
            .zip(statement.table_num_vars)
            .map(|(air, &num_vars)| (air.name(), num_vars)),
    )?;
    // Every call table at most its kind's cap.
    check_call_heights(
        &calls,
        air_refs
            .iter()
            .zip(statement.table_num_vars)
            .map(|(air, &num_vars)| (air.name(), num_vars)),
    )?;
    // Every PAGE_W table at its one height.
    check_page_w_heights(
        air_refs
            .iter()
            .zip(statement.table_num_vars)
            .map(|(air, &num_vars)| (air.name(), num_vars)),
    )?;
    // Every page table at its place, name and height, as the verifier cut
    // them.
    check_page_table_heights(
        &page_tables,
        first_page_index(&airs)?,
        air_refs
            .iter()
            .zip(statement.table_num_vars)
            .map(|(air, &num_vars)| (air.name(), num_vars)),
    )?;
    // MEMW_R's slots hold the residual register tables, their rows capped.
    check_residual_rows(
        air_refs
            .iter()
            .zip(statement.table_num_vars)
            .filter(|(air, _)| air.name().starts_with("MEMW_R["))
            .map(|(_, &num_vars)| num_vars),
    )?;
    // Under local lookups: every receiver of a local bus is a LOCAL_BYTES
    // table, and every LOCAL_BYTES table is 2^16 rows.
    let local_base = format.local_lookups().then_some(expected);
    if let Some(base) = local_base {
        check_local_airs(&air_refs, statement.table_num_vars, base)?;
    }
    // The width is the AIR's, never the proof's; only the height is stated.
    let shapes: Vec<(usize, usize)> = air_refs
        .iter()
        .zip(statement.table_num_vars)
        .map(|(air, &num_vars)| (air.trace_layout().0, num_vars as usize))
        .collect();
    let config = format.chain_config(&shapes);
    drop(air_refs);
    lap("checks");

    // The groups are the statement's; their stacks are built here, from the
    // shapes and the verifier's stack cap.
    check_group_count(statement.groups.len(), format.max_groups)?;
    let order = validate_groups(statement.groups, shapes.len())?;
    if let Some(base) = local_base {
        let senders: Vec<bool> = airs
            .air_refs()
            .iter()
            .map(|air| local_bytes::sends_local(air.bus_interactions()))
            .collect();
        check_local_groups(statement.groups, &senders, base)?;
    }
    let sizes: Vec<usize> = statement.groups.iter().map(Vec::len).collect();
    let group_shapes: Vec<(usize, usize)> = order.iter().map(|&i| shapes[i]).collect();
    let (stack_layouts, domains) = stacks(&group_shapes, &sizes, &config)?;
    // Every group within the stack budget — the verifier's constant, not the
    // prover's packing — except a table that alone needs more: it cannot be
    // split, so it is a group of its own (the packing's rule too). A group's
    // LOCAL_BYTES table, which closes it, is outside the budget.
    for (g, (group, layout)) in statement.groups.iter().zip(&stack_layouts).enumerate() {
        let own: Vec<(usize, usize)> = group
            .iter()
            .map(|&i| i as usize)
            .filter(|&i| local_base.is_none_or(|base| i < base))
            .map(|i| shapes[i])
            .collect();
        let polys = if own.len() == group.len() {
            layout.num_polys()
        } else {
            stark::multilinear_table::global_layout(&own, config.format.stack)
                .map_err(|e| Error::Prover(format!("{e:?}")))?
                .num_polys()
        };
        if polys > format.group_polys && own.len() > 1 {
            return Err(Error::InvalidTableCounts(format!(
                "group {g} stacks into {polys} polynomials — a group takes at most {}",
                format.group_polys
            )));
        }
    }
    lap("stacks");
    Ok(BlockFrame {
        tag,
        decoded: inputs.decoded.expect("the verifier decoded the ELF"),
        page_configs,
        page_tables,
        airs,
        shapes,
        config,
        order,
        sizes,
        stack_layouts,
        domains,
        local_base,
    })
}

/// The frame's static check of local lookups, over the verifier's own AIR
/// set: no table before `base` receives on a local bus, and every table from
/// `base` on is a LOCAL_BYTES table of 2^16 rows. With the multilinear
/// verifier's own check that every local receiver reads fixed columns only,
/// this is what makes each group's local argue a lookup into a table the
/// verifier fixes.
pub(crate) fn check_local_airs(
    air_refs: &[AirRef<'_>],
    table_num_vars: &[u8],
    base: usize,
) -> Result<(), Error> {
    for (i, air) in air_refs.iter().enumerate() {
        let local_receiver = air
            .bus_interactions()
            .iter()
            .any(|b| !b.is_sender && local_bytes::LOCAL_BUSES.contains(&b.bus_id));
        let is_local_bytes = air.name().starts_with("LOCAL_BYTES[");
        if i < base && (local_receiver || is_local_bytes) {
            return Err(Error::InvalidTableCounts(format!(
                "{} (table {i}) receives a local bus: only LOCAL_BYTES does",
                air.name()
            )));
        }
        if i >= base {
            if !is_local_bytes {
                return Err(Error::InvalidTableCounts(format!(
                    "table {i} after the run's tables is {}, not LOCAL_BYTES",
                    air.name()
                )));
            }
            if usize::from(table_num_vars[i]) != local_bytes::LOG_ROWS {
                return Err(Error::InvalidTableCounts(format!(
                    "LOCAL_BYTES (table {i}) states 2^{} rows — it has 2^{}",
                    table_num_vars[i],
                    local_bytes::LOG_ROWS
                )));
            }
        }
    }
    Ok(())
}

/// Where the LOCAL_BYTES tables sit: every group holding a local sender
/// (`senders[i]`, table `i` sends a local lookup) ends with exactly one, the
/// `j`-th such group with table `base + j`; no other group holds one; and
/// there is one a group with a local sender, no more. So each group's local
/// lookups balance against its own fixed table.
pub(crate) fn check_local_groups(
    groups: &[Vec<u32>],
    senders: &[bool],
    base: usize,
) -> Result<(), Error> {
    let mut j = 0usize;
    for (g, group) in groups.iter().enumerate() {
        let locals: Vec<usize> = group
            .iter()
            .map(|&i| i as usize)
            .filter(|&i| i >= base)
            .collect();
        let sends = group
            .iter()
            .any(|&i| senders.get(i as usize).copied().unwrap_or(false));
        match (sends, locals.as_slice()) {
            (false, []) => {}
            (true, &[local]) if group.last().map(|&i| i as usize) == Some(local) => {
                if local != base + j {
                    return Err(Error::InvalidTableCounts(format!(
                        "group {g} ends with LOCAL_BYTES table {local}, not {}",
                        base + j
                    )));
                }
                j += 1;
            }
            (true, _) => {
                return Err(Error::InvalidTableCounts(format!(
                    "group {g} holds a local sender: it ends with exactly one LOCAL_BYTES table"
                )));
            }
            (false, _) => {
                return Err(Error::InvalidTableCounts(format!(
                    "group {g} holds a LOCAL_BYTES table and no local sender"
                )));
            }
        }
    }
    let stated = senders.len().saturating_sub(base);
    if j != stated {
        return Err(Error::InvalidTableCounts(format!(
            "{stated} LOCAL_BYTES tables for {j} groups with a local sender"
        )));
    }
    Ok(())
}

/// Verifies a proof from [`prove_block_whir`] under `format` — the verifier's
/// own constants, never the proof's.
pub fn verify_block_whir(
    proof: &BlockWhirProof,
    elf_bytes: &[u8],
    proof_options: &ProofOptions,
    format: &BlockFormat,
) -> Result<bool, Error> {
    verify_block_whir_with(proof, elf_bytes, proof_options, format, VerifierChecks::ALL)
}

/// [`verify_block_whir`] with the prepared openings, the batched argue's checks
/// and the bus balance switched by `argue_checks` — mutations, for the tests
/// that show each check is what refuses its forgery.
pub(crate) fn verify_block_whir_with(
    proof: &BlockWhirProof,
    elf_bytes: &[u8],
    proof_options: &ProofOptions,
    format: &BlockFormat,
    argue_checks: VerifierChecks,
) -> Result<bool, Error> {
    verify_block_whir_traced(proof, elf_bytes, proof_options, format, argue_checks)
        .map(|verdict| verdict.is_ok())
}

/// Why [`verify_block_whir_traced`] refused a proof whose statement frames: the
/// derived prepared stacks did not commit, the COMMIT bus's target does not
/// exist, or the multilinear proof's own check refused (with its error).
///
/// The error is read by the host-build tests only (a card build compiles none).
#[derive(Debug)]
#[allow(dead_code)]
pub(crate) enum BlockRefusal {
    Prepared,
    Owed,
    Proof(multilinear::Error),
}

/// [`verify_block_whir_with`], a refusal carrying the check that refused: what
/// a negative test asserts, so it cannot pass on another error. An ordinary
/// block: verified in an explicit header-free context, whatever header the
/// process (a closed-range prover) holds.
pub(crate) fn verify_block_whir_traced(
    proof: &BlockWhirProof,
    elf_bytes: &[u8],
    proof_options: &ProofOptions,
    format: &BlockFormat,
    argue_checks: VerifierChecks,
) -> Result<Result<(), BlockRefusal>, Error> {
    crate::closedr::with_header(None, || {
        verify_block_whir_in(proof, elf_bytes, proof_options, format, argue_checks)
    })
}

/// PoC closed ranges: [`verify_block_whir_traced`] of one range under
/// `header`, passed by the caller and read by this verification only (a
/// per-call context on this thread, never the process's header).
pub(crate) fn verify_block_whir_ranged(
    proof: &BlockWhirProof,
    elf_bytes: &[u8],
    proof_options: &ProofOptions,
    format: &BlockFormat,
    argue_checks: VerifierChecks,
    header: &crate::closedr::RangeHeader,
) -> Result<Result<(), BlockRefusal>, Error> {
    crate::closedr::with_header(Some(header), || {
        verify_block_whir_in(proof, elf_bytes, proof_options, format, argue_checks)
    })
}

fn verify_block_whir_in(
    proof: &BlockWhirProof,
    elf_bytes: &[u8],
    proof_options: &ProofOptions,
    format: &BlockFormat,
    argue_checks: VerifierChecks,
) -> Result<Result<(), BlockRefusal>, Error> {
    // Local lookups by the verifier's format: a local argue a group under
    // it, none in today's — the other kind of proof is refused.
    let local_argues = match (format.local_lookups(), proof.local.as_slice()) {
        (true, argues) if argues.len() == proof.groups.len() => Some(argues),
        (false, []) => None,
        (local, argues) => {
            return Err(Error::InvalidTableCounts(format!(
                "the proof carries {} local argues for {} groups; its format {} local lookups",
                argues.len(),
                proof.groups.len(),
                if local { "argues" } else { "has no" },
            )));
        }
    };
    // One argument per table, or one per group, by the verifier's format; the
    // other format's messages absent.
    let (tables, argues) = match format.argue {
        ArgueFormat::PerTable => (proof.table_num_vars.len(), 0),
        ArgueFormat::Batched { .. } => (0, proof.groups.len()),
    };
    if proof.proof.tables.len() != tables || proof.argues.len() != argues {
        return Err(Error::InvalidTableCounts(format!(
            "the proof carries {} table arguments and {} batched argues; its format \
             ({:?}) takes {tables} and {argues}",
            proof.proof.tables.len(),
            proof.argues.len(),
            format.argue,
        )));
    }
    let frame = block_frame(proof.statement(), elf_bytes, proof_options, format)?;
    let BlockFrame {
        airs,
        page_configs,
        shapes,
        config,
        order,
        sizes,
        stack_layouts,
        domains,
        ..
    } = &frame;
    // PoC closed ranges: the EDGE groups (the trailing groups holding the
    // header's EDGE tables) draw their commit-time point under the shared
    // EDGE label, from the verifier's frame and header, never the proof.
    let edge_from =
        crate::closedr::edge_from(
            &proof.groups,
            shapes.len(),
            crate::closedr::edge_count(),
            airs.local_bytes.len(),
        )
            .map_err(|e| Error::InvalidTableCounts(format!("closedr: {e}")))?;
    let argue_checks = argue_checks.with_edge_ood_from(edge_from);
    let air_refs = airs.air_refs();
    let layouts: Vec<TableLayout<'_, F, E>> = air_refs
        .iter()
        .zip(shapes)
        .map(|(air, &(width, num_vars))| {
            layout_of(*air, width, num_vars)
                .map_err(|e| Error::Prover(format!("{}: {e:?}", air.name())))
        })
        .collect::<Result<_, _>>()?;
    // As many columns as each AIR declares, refused by name otherwise: a
    // statement checks the columns it is handed, never the AIR's count.
    let preprocessed: Vec<Vec<Mle<F>>> = air_refs
        .iter()
        .map(|air| verifier_preprocessed_mles(*air))
        .collect::<Result<_, _>>()?;
    let statements: Vec<TableStatement<'_, F, E>> = layouts
        .iter()
        .zip(&preprocessed)
        .map(|(layout, cols)| layout.statement_with_preprocessed(cols))
        .collect();
    // The proof's tables are in group order, so the statements are taken in
    // that order too.
    let statements: Vec<TableStatement<'_, F, E>> = order.iter().map(|&i| statements[i]).collect();
    let prepared_columns = prepared_tables(airs, page_configs, format)?;

    let tag = block_format_tag(format);
    crate::block_whir::checked_base(&format.zf.base)?;
    Ok({
        let mut transcript = multilinear::whir_hash::whir_sponge();
        absorb_block(
            &mut transcript,
            &tag,
            elf_bytes,
            &proof.public_output,
            &proof.table_counts,
            &fused_statement_words(proof.word_memory, &proof.call_tables),
            proof.num_private_input_pages,
            &proof.runtime_page_ranges,
            &proof.table_num_vars,
            config,
            &proof.groups,
        );
        // The prepared commitments, derived here from the program: their roots
        // are the verifier's, never the proof's, and committed on the host, so
        // no card kernel decides what this verifier accepts.
        let prepared: Vec<GroupPrepared> = match group_stacks(prepared_columns, &proof.groups)
            .and_then(|stacks| commit_groups_on_host(stacks, config))
        {
            Ok(prepared) => prepared,
            Err(_) => return Ok(Err(BlockRefusal::Prepared)),
        };
        let checks: Vec<multilinear_block::BlockPreparedCheck<'_, F>> = prepared
            .iter()
            .map(|p| multilinear_block::BlockPreparedCheck {
                group: p.group,
                tables: p.tables.clone(),
                roots: &p.roots,
                layout: p.commitment.layout(),
                domain: p.commitment.domain(),
            })
            .collect();
        let derived: Vec<multilinear::whir_commit::Commitment> = checks
            .iter()
            .flat_map(|c| c.roots.iter().copied())
            .collect();
        // What the tables owe: the COMMIT bus's counterparty, at the block's
        // challenges — replayed on a fork through the roots block itself,
        // answers and all.
        let mut probe = transcript.clone();
        multilinear_block::absorb_roots_and_answers::<E, _>(
            &mut probe,
            &proof.proof.roots,
            &derived,
            &proof.commit_ood,
        );
        let z: FieldElement<E> = probe.sample_field_element();
        let alpha: FieldElement<E> = probe.sample_field_element();
        let Some(owed) = crate::compute_commit_bus_offset(
            &proof.public_output,
            crate::closedr::commit_start(),
            &z,
            &alpha,
        ) else {
            return Ok(Err(BlockRefusal::Owed));
        };
        // Each local group's digests are the block verifier's own, from the
        // statements above (`multilinear_block::statement_digests`).
        let local = local_argues.map(|argues| multilinear_block::BlockLocalCheck {
            buses: &local_bytes::LOCAL_BUSES,
            argues,
        });
        multilinear_block::block_verify_with::<_, _, _>(
            &proof.proof,
            &proof.commit_ood,
            &proof.argues,
            &proof.prepared,
            &checks,
            &statements,
            stack_layouts,
            domains,
            sizes,
            &owed,
            config,
            &mut transcript,
            argue_checks,
            local,
        )
        .map_err(BlockRefusal::Proof)
    })
}
