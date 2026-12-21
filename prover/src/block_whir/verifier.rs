//! The block verifier: the frame a verifier derives from the program and a
//! statement before any root, the local-table checks, and the verifying
//! entries.
#![allow(
    clippy::type_complexity,
    reason = "route-2 PoC: tuple shapes kept as written"
)]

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
    /// The proof options the AIRs were built under (a verifier-side constant): route-2 admission
    /// builds D10's canonical bodies under the same ones (review R-ROUTE2-D10B M1 (a)).
    pub(crate) proof_options: ProofOptions,
    /// The statement's pair split record ([`crate::block_whir::slot_plan::split_labels`]), or
    /// `None` for one machine.
    pub(crate) split: Option<crate::block_whir::slot_plan::Split>,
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

/// The host verifier's statement step: [`block_frame`], then route-2 admission
/// ([`slot_plan::route2_admit`](crate::block_whir::slot_plan::route2_admit)) before anything is
/// built from the groups. Returns the frame and each group's commit-time label, the verifier's own
/// derivation from the admitted statement (class and rank; positional with route 2 off).
pub(crate) fn admit_block_statement(
    statement: BlockStatement<'_>,
    elf_bytes: &[u8],
    proof_options: &ProofOptions,
    format: &BlockFormat,
) -> Result<(BlockFrame, Vec<usize>), Error> {
    let frame = block_frame(statement, elf_bytes, proof_options, format)?;
    let labels = if crate::block_whir::ROUTE2_SLOT_GROUPS {
        crate::block_whir::slot_plan::route2_admit(&frame, format)
            .map_err(Error::InvalidTableCounts)?
    } else if frame.split.is_some() {
        return Err(Error::InvalidTableCounts(
            "a pair's split record without route 2's slot groups".into(),
        ));
    } else {
        (0..frame.sizes.len()).collect()
    };
    Ok((frame, labels))
}

/// [`block_frame`], with the seconds of its parts pushed onto `laps` when
/// given: the ELF, the pages, the AIRs, the statement's checks and config,
/// the groups' stacks.
pub(crate) fn block_frame_laps(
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
    // Steps 1-3 (statement structure, pages, heights): the one function route 2's AIR-free frame
    // runs too.
    let counts = frame_counts(
        statement,
        &mut || Traces::page_configs_from_elf(program),
        format,
        &mut lap,
    )?;
    let num_tables = statement.table_num_vars.len();
    let tag = block_format_tag(format);
    let inputs = BlockAirInputs::new(
        proof_options,
        program,
        counts.cpu_heights.clone(),
        statement.public_output,
    )?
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
    airs.with_word_memory_at(
        proof_options,
        counts.words,
        &counts.page_configs,
        format.page_run_log2,
    )?;
    airs.with_call_tables(proof_options, &counts.calls)?;
    airs.with_local_bytes(proof_options, counts.local_count);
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
    // Every table's name is the family order's (`table_names`): the names the AIR-free frame
    // checks are these.
    let names = crate::table_names(&counts.families(statement.table_counts));
    if names.len() != air_refs.len() || air_refs.iter().zip(&names).any(|(a, n)| a.name() != n) {
        return Err(Error::Prover(
            "the AIR set's names are not the family order's".to_string(),
        ));
    }
    let local_base = counts.local_base(format);
    // Steps 4 and 5 from the AIRs; under the tests also through the AIR-free frame
    // ([`keyed_frame_from`]) with each kind's facts read from these AIRs, which must refuse with
    // the same reason or give the same shapes and stacks (design N3: every frame test is a
    // differential test of the keyed frame).
    let tail = (|| {
        let receivers: Vec<bool> = if local_base.is_some() {
            air_refs
                .iter()
                .map(|air| local_bytes::receives_local(air.bus_interactions()))
                .collect()
        } else {
            Vec::new()
        };
        // Step 4's checks by name (and, under local lookups, by who receives a local bus).
        check_named_tables(&names, &receivers, &counts, statement, format)?;
        // The width is the AIR's, never the proof's; only the height is stated.
        let shapes: Vec<(usize, usize)> = air_refs
            .iter()
            .zip(statement.table_num_vars)
            .map(|(air, &num_vars)| (air.trace_layout().0, num_vars as usize))
            .collect();
        let stacks = frame_stacks(statement, &shapes, local_base, format, || {
            air_refs
                .iter()
                .map(|air| local_bytes::sends_local(air.bus_interactions()))
                .collect()
        })?;
        Ok::<_, Error>((shapes, stacks))
    })();
    #[cfg(test)]
    keyed_frame_differential(&air_refs, &names, &counts, statement, format, &tail);
    let (
        shapes,
        FrameStacks {
            config,
            order,
            sizes,
            stack_layouts,
            domains,
        },
    ) = tail?;
    drop(air_refs);
    lap("stacks");
    Ok(BlockFrame {
        tag,
        decoded: inputs.decoded.expect("the verifier decoded the ELF"),
        page_configs: counts.page_configs,
        page_tables: counts.page_tables,
        airs,
        shapes,
        config,
        order,
        sizes,
        stack_layouts,
        domains,
        local_base,
        proof_options: proof_options.clone(),
        split: statement.split,
    })
}

/// Steps 1-3 of the frame (design D-ROUTE2-FIXED-ADMISSION 1.2): the statement's structure, its
/// pages and its heights, and the CPU heights with the AIR inputs' own refusals
/// ([`crate::check_air_inputs`], audit pin N4-1). ONE function: [`block_frame_laps`] and route 2's
/// AIR-free frame ([`keyed_frame`]) both run it.
#[derive(Clone)]
pub(crate) struct FrameCounts {
    pub(crate) words: [usize; 7],
    pub(crate) calls: Vec<(crate::call_tables::CallTable, usize)>,
    pub(crate) page_configs: Vec<crate::tables::page::PageConfig>,
    pub(crate) page_tables: Vec<crate::tables::page_w::PageTable>,
    /// Every table but the LOCAL_BYTES ones.
    pub(crate) expected: usize,
    pub(crate) local_count: usize,
    pub(crate) cpu_heights: Vec<usize>,
}

impl FrameCounts {
    /// The block's families' counts (HALT included, as `block_airs` builds it).
    pub(crate) fn families<'a>(&'a self, table_counts: &'a TableCounts) -> crate::FamilyCounts<'a> {
        crate::FamilyCounts {
            table_counts,
            include_halt: true,
            words: self.words,
            calls: &self.calls,
            page_tables: &self.page_tables,
            local: self.local_count,
        }
    }

    /// Where the LOCAL_BYTES tables start, under local lookups.
    pub(crate) fn local_base(&self, format: &BlockFormat) -> Option<usize> {
        format.local_lookups().then_some(self.expected)
    }
}

#[cfg(test)]
thread_local! {
    /// Tests only (audit pin N4-1's mutant): [`frame_counts`] leaves out the AIR inputs' rule.
    pub(crate) static SKIP_AIR_INPUT_CHECK_FOR_TEST: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// [`FrameCounts`] of `statement` over the parsed `program`; `lap` is called once the pages are
/// cut.
pub(crate) fn frame_counts(
    statement: BlockStatement<'_>,
    genesis: &mut dyn FnMut() -> Vec<crate::tables::page::PageConfig>,
    format: &BlockFormat,
    lap: &mut dyn FnMut(&'static str),
) -> Result<FrameCounts, Error> {
    validate_block_counts(statement.table_counts)?;
    let max_pages = crate::tables::page::max_private_input_pages();
    if statement.num_private_input_pages > max_pages {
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
        .and_then(|t| t.checked_add(FIXED_TABLE_COUNT))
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
    // At most the runtime pages a block holds, before the ranges are listed
    // page by page (and so before any page table, or any page's fixed
    // column, is built from them).
    check_runtime_pages(statement.runtime_page_ranges)?;
    let page_configs = Traces::page_configs_with_runtime(
        genesis(),
        statement.runtime_page_ranges,
        statement.num_private_input_pages,
        max_block_pages(page_room, format),
    )?;
    // The page tables: cut by the verifier from its own page list, at its own
    // page runs.
    let page_tables = block_page_tables(&page_configs, format)?;
    lap("pages");
    let Some(expected) = other_tables.checked_add(page_tables.len()) else {
        return Err(Error::InvalidTableCounts(
            "the table counts do not sum to a usize".to_string(),
        ));
    };
    // Under local lookups the LOCAL_BYTES tables come after every other: how
    // many is the statement's, held to one a group with a local sender by
    // [`check_local_groups`] in [`frame_stacks`] (step 5).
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
    // At most the groups a block takes, first: the group count bounds the
    // LOCAL_BYTES tables below, so a statement cannot pad its groups to have
    // their AIRs built.
    check_group_count(statement.groups.len(), format.max_groups)?;
    // A group holds at most one LOCAL_BYTES table ([`check_local_groups`],
    // in [`frame_stacks`], holds them to one a group with a local sender): more of them
    // than groups is refused here, before any of their AIRs is built.
    if local_count > statement.groups.len() {
        return Err(Error::InvalidTableCounts(format!(
            "the statement states {local_count} LOCAL_BYTES tables and {} groups: a group holds \
             at most one",
            statement.groups.len(),
        )));
    }
    check_table_heights(statement.table_num_vars)?;
    check_bitwise_height(statement.table_num_vars)?;
    check_chunked_heights(statement.table_counts, statement.table_num_vars)?;
    let cpu_heights = block_cpu_heights(statement.table_counts, statement.table_num_vars)?;
    // The AIR inputs' refusals (CPU heights, the output), with or without the AIRs (N4-1).
    #[cfg(test)]
    let skip = SKIP_AIR_INPUT_CHECK_FOR_TEST.with(std::cell::Cell::get);
    #[cfg(not(test))]
    let skip = false;
    if !skip {
        crate::check_air_inputs(&cpu_heights, statement.public_output)?;
    }
    Ok(FrameCounts {
        words,
        calls,
        page_configs,
        page_tables,
        expected,
        local_count,
        cpu_heights,
    })
}

/// Step 4's checks by table NAME ([`crate::table_names`]: the AIR set's names, or the family
/// order's without it): the word, call, PAGE_W, page-table and residual heights, and under local
/// lookups the local receivers (`receivers[i]`: table `i` receives on a local bus) and the
/// LOCAL_BYTES heights. One function for both frames.
pub(crate) fn check_named_tables(
    names: &[String],
    receivers: &[bool],
    counts: &FrameCounts,
    statement: BlockStatement<'_>,
    format: &BlockFormat,
) -> Result<(), Error> {
    let num_tables = statement.table_num_vars.len();
    if names.len() != num_tables {
        return Err(Error::InvalidTableCounts(format!(
            "the layout has {} tables, the statement {num_tables}",
            names.len(),
        )));
    }
    let named = || {
        names
            .iter()
            .map(String::as_str)
            .zip(statement.table_num_vars)
            .map(|(name, &num_vars)| (name, num_vars))
    };
    // Every word table at most the block's chunk.
    check_word_heights(named())?;
    // Every call table at most its kind's cap.
    check_call_heights(&counts.calls, named())?;
    // Every PAGE_W table at its one height.
    check_page_w_heights(named())?;
    // Every page table at its place, name and height, as the verifier cut
    // them: the page family's start in the one family order (audit pin N4-2).
    let first_page = if counts.page_tables.is_empty() {
        names.len()
    } else {
        let families = counts.families(statement.table_counts);
        crate::family_start(crate::AirFamily::Page, |f| families.count(f))
    };
    check_page_table_heights(&counts.page_tables, first_page, named())?;
    // MEMW_R's slots hold the residual register tables, their rows capped.
    check_residual_rows(
        named()
            .filter(|(name, _)| name.starts_with("MEMW_R["))
            .map(|(_, num_vars)| num_vars),
    )?;
    // Under local lookups: every receiver of a local bus is a LOCAL_BYTES
    // table, and every LOCAL_BYTES table is 2^16 rows.
    if let Some(base) = counts.local_base(format) {
        check_local_tables(names, receivers, statement.table_num_vars, base)?;
    }
    Ok(())
}

/// Step 5 of the frame: the chain config, the groups, their stacks and the polynomial budget.
pub(crate) struct FrameStacks {
    pub(crate) config: multilinear::whir_chain::ChainConfig,
    pub(crate) order: Vec<usize>,
    pub(crate) sizes: Vec<usize>,
    pub(crate) stack_layouts: Vec<multilinear::stacking::StackedLayout>,
    pub(crate) domains: Vec<multilinear::whir::Domain<F>>,
}

/// [`FrameStacks`] from every table's shape; `senders` (read only under local lookups) says which
/// tables send on a local bus. One function for both frames.
pub(crate) fn frame_stacks(
    statement: BlockStatement<'_>,
    shapes: &[(usize, usize)],
    local_base: Option<usize>,
    format: &BlockFormat,
    senders: impl FnOnce() -> Vec<bool>,
) -> Result<FrameStacks, Error> {
    let config = format.chain_config(shapes);
    // The groups are the statement's; their stacks are built here, from the
    // shapes and the verifier's stack cap.
    let order = validate_groups(statement.groups, shapes.len())?;
    if let Some(base) = local_base {
        check_local_groups(statement.groups, &senders(), base)?;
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
    Ok(FrameStacks {
        config,
        order,
        sizes,
        stack_layouts,
        domains,
    })
}

/// What route 2's AIR-free frame reads of a record kind (design N3; in the verifier, from the release shape table's kind records):
/// its width, whether it receives on a local bus and whether it sends on one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct KindFacts {
    pub(crate) width: usize,
    pub(crate) receives_local: bool,
    pub(crate) sends_local: bool,
}

/// Route 2's AIR-free frame (design N3, front end K): steps 1-5 of [`block_frame_laps`] with every
/// AIR read replaced by a kind's facts (`facts`, by `slot_plan::kind_of` of the table's name).
/// Steps 1-3 and the checks of 4 and 5 are the same functions; the table names come from the
/// family order ([`crate::table_names`]).
pub(crate) struct KeyedFrame {
    pub(crate) counts: FrameCounts,
    pub(crate) names: Vec<String>,
    pub(crate) kinds: Vec<String>,
    pub(crate) shapes: Vec<(usize, usize)>,
    pub(crate) stacks: FrameStacks,
    pub(crate) local_base: Option<usize>,
}

/// [`KeyedFrame`] of `statement` over the ELF's pages by kind (`genesis`, [`light_page_configs`]:
/// the key's ELF frame; never the ELF's bytes, which the prepared stack binds).
pub(crate) fn keyed_frame(
    statement: BlockStatement<'_>,
    genesis: &[crate::tables::page::PageConfig],
    format: &BlockFormat,
    facts: &dyn Fn(&str) -> Option<KindFacts>,
) -> Result<KeyedFrame, Error> {
    check_memory_format(format)?;
    check_table_count(statement.table_num_vars.len())?;
    let counts = frame_counts(statement, &mut || genesis.to_vec(), format, &mut |_| {})?;
    keyed_frame_from(counts, statement, format, facts)
}

/// The ELF's page list as the AIR-free frame reads it: each page's base, private flag and kind
/// (`page_w::page_kind`: a page with a nonzero byte is a PAGE_W page, any other a zero page), its
/// bytes left out (one nonzero byte marks a PAGE_W page). The frame cuts the same page tables from
/// it as from the full list; the pages' bytes are not a frame input (the prepared stack binds them).
#[allow(dead_code, reason = "kept for the route-2 pieces that call it next")]
pub(crate) fn light_page_configs(
    configs: &[crate::tables::page::PageConfig],
) -> Vec<crate::tables::page::PageConfig> {
    configs
        .iter()
        .map(|c| crate::tables::page::PageConfig {
            page_base: c.page_base,
            init_values: (crate::tables::page_w::page_kind(c)
                == crate::tables::page_w::PageTableKind::Page)
                .then(|| vec![1u8]),
            is_private_input: c.is_private_input,
        })
        .collect()
}

/// [`keyed_frame`] past steps 1-3.
pub(crate) fn keyed_frame_from(
    counts: FrameCounts,
    statement: BlockStatement<'_>,
    format: &BlockFormat,
    facts: &dyn Fn(&str) -> Option<KindFacts>,
) -> Result<KeyedFrame, Error> {
    let names = crate::table_names(&counts.families(statement.table_counts));
    let num_tables = statement.table_num_vars.len();
    if names.len() != num_tables {
        return Err(Error::InvalidTableCounts(format!(
            "the layout has {} tables, the statement {num_tables}",
            names.len(),
        )));
    }
    let kinds: Vec<String> = names.iter().map(|n| slot_plan::kind_of(n)).collect();
    let table_facts: Vec<KindFacts> = kinds
        .iter()
        .map(|kind| {
            facts(kind).ok_or_else(|| {
                Error::InvalidTableCounts(format!(
                    "kind {kind} has no kind facts (the release shape table's kind records)"
                ))
            })
        })
        .collect::<Result<_, _>>()?;
    let local_base = counts.local_base(format);
    let receivers: Vec<bool> = table_facts.iter().map(|f| f.receives_local).collect();
    check_named_tables(&names, &receivers, &counts, statement, format)?;
    let shapes: Vec<(usize, usize)> = table_facts
        .iter()
        .zip(statement.table_num_vars)
        .map(|(f, &num_vars)| (f.width, num_vars as usize))
        .collect();
    let stacks = frame_stacks(statement, &shapes, local_base, format, || {
        table_facts.iter().map(|f| f.sends_local).collect()
    })?;
    Ok(KeyedFrame {
        counts,
        names,
        kinds,
        shapes,
        stacks,
        local_base,
    })
}

/// Tests only: the keyed frame on the AIR frame's statement, each kind's facts read from the AIR
/// set, against the AIR frame's steps 4-5 (`tail`): the same refusal or the same shapes, order,
/// group sizes and stacks. A kind whose tables disagree on their facts skips the comparison (the
/// key could not hold it; the census test counts such kinds).
#[cfg(test)]
fn keyed_frame_differential(
    air_refs: &[AirRef<'_>],
    names: &[String],
    counts: &FrameCounts,
    statement: BlockStatement<'_>,
    format: &BlockFormat,
    tail: &Result<(Vec<(usize, usize)>, FrameStacks), Error>,
) {
    let mut by_kind: std::collections::HashMap<String, KindFacts> = Default::default();
    for (air, name) in air_refs.iter().zip(names) {
        let f = KindFacts {
            width: air.trace_layout().0,
            receives_local: local_bytes::receives_local(air.bus_interactions()),
            sends_local: local_bytes::sends_local(air.bus_interactions()),
        };
        match by_kind.entry(slot_plan::kind_of(name)) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert(f);
            }
            std::collections::hash_map::Entry::Occupied(o) if *o.get() != f => return,
            std::collections::hash_map::Entry::Occupied(_) => {}
        }
    }
    let keyed = keyed_frame_from(counts.clone(), statement, format, &|k| {
        by_kind.get(k).copied()
    });
    match (tail, &keyed) {
        (Err(a), Err(b)) => assert_eq!(
            format!("{a:?}"),
            format!("{b:?}"),
            "the keyed frame refuses with another reason"
        ),
        (Ok((shapes, st)), Ok(k)) => {
            assert_eq!(*shapes, k.shapes, "the keyed frame's shapes");
            assert_eq!(st.order, k.stacks.order, "the keyed frame's order");
            assert_eq!(st.sizes, k.stacks.sizes, "the keyed frame's group sizes");
            assert_eq!(
                format!("{:?}", st.stack_layouts),
                format!("{:?}", k.stacks.stack_layouts),
                "the keyed frame's stacks"
            );
        }
        (a, b) => panic!(
            "the AIR frame gives {:?}, the keyed frame {:?}",
            a.as_ref().err(),
            b.as_ref().err()
        ),
    }
}

/// The frame's static check of local lookups, over the verifier's own AIR
/// set: no table before `base` receives on a local bus, and every table from
/// `base` on is a LOCAL_BYTES table of 2^16 rows. With the multilinear
/// verifier's own check that every local receiver reads fixed columns only,
/// this is what makes each group's local argue a lookup into a table the
/// verifier fixes.
#[allow(dead_code, reason = "kept for the route-2 pieces that call it next")]
pub(crate) fn check_local_airs(
    air_refs: &[AirRef<'_>],
    table_num_vars: &[u8],
    base: usize,
) -> Result<(), Error> {
    let names: Vec<String> = air_refs.iter().map(|air| air.name().to_string()).collect();
    let receivers: Vec<bool> = air_refs
        .iter()
        .map(|air| local_bytes::receives_local(air.bus_interactions()))
        .collect();
    check_local_tables(&names, &receivers, table_num_vars, base)
}

/// [`check_local_airs`] by table name and local receiver flag (`receivers[i]`: table `i` receives
/// on a local bus): the check both frames run.
pub(crate) fn check_local_tables(
    names: &[String],
    receivers: &[bool],
    table_num_vars: &[u8],
    base: usize,
) -> Result<(), Error> {
    for (i, name) in names.iter().enumerate() {
        let local_receiver = receivers.get(i).copied().unwrap_or(false);
        let is_local_bytes = name.starts_with("LOCAL_BYTES[");
        if i < base && (local_receiver || is_local_bytes) {
            return Err(Error::InvalidTableCounts(format!(
                "{name} (table {i}) receives a local bus: only LOCAL_BYTES does"
            )));
        }
        if i >= base {
            if !is_local_bytes {
                return Err(Error::InvalidTableCounts(format!(
                    "table {i} after the run's tables is {name}, not LOCAL_BYTES"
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
/// a negative test asserts, so it cannot pass on another error.
pub(crate) fn verify_block_whir_traced(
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
    let (frame, labels) =
        admit_block_statement(proof.statement(), elf_bytes, proof_options, format)?;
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
            proof.split.as_ref(),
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
                joint_prefix: false,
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
        let Some(owed) = crate::compute_commit_bus_offset(&proof.public_output, 0, &z, &alpha)
        else {
            return Ok(Err(BlockRefusal::Owed));
        };
        // Each local group's digests are the block verifier's own, from the
        // statements above (`multilinear_block::statement_digests`).
        let local = local_argues.map(|argues| multilinear_block::BlockLocalCheck {
            buses: &local_bytes::LOCAL_BUSES,
            argues,
        });
        multilinear_block::block_verify_labeled::<_, _, _>(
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
            &labels,
        )
        .map_err(BlockRefusal::Proof)
    })
}
