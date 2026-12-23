//! Test-only helpers of the parent module, kept out of its shipped code.

use super::*;

/// How the rest's layout bytes ([`BlockOptions::rest_layout_bytes`]) bound
/// the rest, for the harnesses' `BLOCK REST LAYOUT CONFIG` line: waves of
/// them where the rest is laid out in waves, and the streamed finish's gate
/// where it slides (`slide`: the streamed finish builds each of the rest's
/// tables as soon as the byte gate admits it,
/// [`WindowedTraceBuilder::slide_rest`]), which has no waves.
pub(crate) fn rest_layout_label(options: &BlockOptions, slide: bool) -> String {
    let mib = |b: usize| format!("{} MiB", b >> 20);
    match (options.rest_streams() && slide, options.rest_layout_bytes) {
        (true, Some(b)) => format!("a gate of {}, sliding (no waves)", mib(b)),
        (true, None) => "no gate, sliding (no waves)".to_string(),
        (false, Some(b)) => format!("waves of {}", mib(b)),
        (false, None) => "waves of all at once".to_string(),
    }
}

/// [`block_walkers`] of the knob's value, on this process's threads.
pub(super) fn parse_walkers(value: Option<&str>) -> Result<usize, Error> {
    parse_walkers_on(value, hardware_threads())
}

/// `BLOCK_WHIR_REST_BUILD=<MiB>`: the real-block tests' choice of
/// [`BlockOptions::rest_build_bytes`]; unset leaves production's
/// ([`BLOCK_REST_BUILD_BYTES`]). Anything but a positive MiB count is an
/// error; the gate's own budget is no cap beyond the gate.
pub(super) fn parse_rest_build(value: Option<&str>) -> Result<Option<usize>, String> {
    match value.map(str::trim) {
        None => Ok(None),
        Some(mib) => match mib.parse::<usize>() {
            Ok(mib) if mib > 0 => Ok(Some(mib << 20)),
            _ => Err(format!("BLOCK_WHIR_REST_BUILD={mib}: a positive MiB count")),
        },
    }
}

/// `BLOCK_WHIR_REST_LAYOUT=all|<MiB>` and `BLOCK_WHIR_REST_BUILD=<MiB>`: the
/// real-block tests' choice of [`BlockOptions::rest_layout_bytes`] and
/// [`BlockOptions::rest_build_bytes`]; unset leaves the production ones.
pub(crate) fn rest_layout_from_env(options: &mut BlockOptions) {
    match parse_rest_build(std::env::var("BLOCK_WHIR_REST_BUILD").ok().as_deref()) {
        Ok(Some(bytes)) => options.rest_build_bytes = Some(bytes),
        Ok(None) => {}
        Err(e) => panic!("{e}"),
    }
    match std::env::var("BLOCK_WHIR_REST_LAYOUT")
        .as_deref()
        .map(str::trim)
    {
        Ok("all") => options.rest_layout_bytes = None,
        Ok(mib) => match mib.parse::<usize>() {
            Ok(mib) if mib > 0 => options.rest_layout_bytes = Some(mib << 20),
            _ => panic!("BLOCK_WHIR_REST_LAYOUT={mib}: all or a positive MiB count"),
        },
        Err(_) => {}
    }
}

/// `BLOCK_WHIR_NARROW=wide|card|host`: the real-block tests' choice of
/// [`BlockOptions::narrow`]; `None` leaves the production one.
pub(crate) fn narrow_from_env() -> Option<multilinear_block::Narrowing> {
    use multilinear_block::Narrowing;
    match std::env::var("BLOCK_WHIR_NARROW").as_deref().map(str::trim) {
        Ok("wide") => Some(Narrowing::Wide),
        Ok("card") => Some(Narrowing::CARD),
        Ok("host") => Some(Narrowing::Host),
        Ok(other) => panic!("BLOCK_WHIR_NARROW={other}: wide, card or host"),
        Err(_) => None,
    }
}

/// `BLOCK_WHIR_KECCAK_LOG2=k` (0..=[`BLOCK_KECCAK_MAX_VARS`]) and
/// `BLOCK_WHIR_COPY_LOG2=k` (0..=[`BLOCK_COPY_MAX_VARS`]): the real-block
/// tests' KECCAK and COPY cuts, to force a split on a block whose tables
/// fit one; unset leaves the production ones.
pub(crate) fn chunk_cuts_from_env(options: &mut BlockOptions) {
    for (name, cap, rows_log2) in [
        (
            "BLOCK_WHIR_KECCAK_LOG2",
            BLOCK_KECCAK_MAX_VARS,
            &mut options.keccak_rows_log2,
        ),
        (
            "BLOCK_WHIR_COPY_LOG2",
            BLOCK_COPY_MAX_VARS,
            &mut options.copy_rows_log2,
        ),
    ] {
        if let Ok(v) = std::env::var(name) {
            match v.trim().parse() {
                Ok(k) if k <= cap => *rows_log2 = k,
                _ => panic!("{name}={v}: 0..={cap}"),
            }
        }
    }
}

/// The chunked tables' heights a statement states, for the real-block
/// readouts: `KECCAK 1 × [14] · KECCAK_RND 4 × [16, 16, 16, 16] · …`.
pub(crate) fn chunked_census(counts: &TableCounts, table_num_vars: &[u8]) -> String {
    chunked_table_ranges(counts)
        .into_iter()
        .map(|(name, range, _)| {
            let heights = &table_num_vars[range];
            format!("{name} {} × {heights:?}", heights.len())
        })
        .collect::<Vec<_>>()
        .join(" · ")
}

thread_local! {
    /// Test only: on this thread, the word format takes any chip's table
    /// ([`chip_tables`]' refusal taken out, a control mutant).
    pub(crate) static CHIP_COUNTS_UNCHECKED: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
    /// Test only: on this thread, the word format takes the tables it retires
    /// ([`retired_tables`]' refusal taken out, a control mutant).
    pub(crate) static RETIRED_COUNTS_UNCHECKED: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
    /// Test only: on this thread, every page with initial data is settled by
    /// the prepared opening ([`prepared_tables`]' dense arm), on the prover's
    /// side and the verifier's alike, so a test reaches that arm with a
    /// program far below the density threshold.
    pub(crate) static DENSE_PAGES_FORCED: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// Proves a block in one proof.
pub(crate) fn prove_block_whir(
    elf_bytes: &[u8],
    private_inputs: &[u8],
    proof_options: &ProofOptions,
    format: &BlockFormat,
    options: &BlockOptions,
) -> Result<(BlockWhirProof, BlockStamps), Error> {
    prove_block_whir_with(
        elf_bytes,
        private_inputs,
        proof_options,
        format,
        options,
        &Deviations::default(),
    )
}

pub(crate) fn prove_block_whir_with(
    elf_bytes: &[u8],
    private_inputs: &[u8],
    proof_options: &ProofOptions,
    format: &BlockFormat,
    options: &BlockOptions,
    deviations: &Deviations,
) -> Result<(BlockWhirProof, BlockStamps), Error> {
    prove_block_whir_inner(
        elf_bytes.into(),
        private_inputs,
        proof_options,
        format,
        options,
        deviations,
        &|_, _| {},
        None,
        &|_| {},
    )
    .and_then(todays)
}

/// [`prove_block_whir_local`] with a test's deviations.
pub(crate) fn prove_block_whir_local_with(
    elf_bytes: &[u8],
    private_inputs: &[u8],
    proof_options: &ProofOptions,
    format: &BlockFormat,
    options: &BlockOptions,
    deviations: &Deviations,
) -> Result<(BlockWhirProof, BlockStamps), Error> {
    if !format.local_lookups() {
        return Err(Error::Prover(
            "prove_block_whir_local proves a format with local lookups".to_string(),
        ));
    }
    prove_block_whir_inner(
        elf_bytes.into(),
        private_inputs,
        proof_options,
        format,
        options,
        deviations,
        &|_, _| {},
        None,
        &|_| {},
    )
}

/// The block's trace as the streamed prove builds it, each closed group
/// drained instead of committed ([`Deviations::host_only`]): a box harness's
/// measure of the host's own pace, with no card to wait for. Returns the
/// stamps and the line naming what was drained.
pub(crate) fn trace_block_host_only(
    elf_bytes: &[u8],
    private_inputs: &[u8],
    proof_options: &ProofOptions,
    format: &BlockFormat,
    options: &BlockOptions,
) -> Result<(BlockStamps, String), Error> {
    let window_log2 = options
        .window_log2
        .ok_or_else(|| Error::Prover("a host-only build is a streamed one".into()))?;
    let program = Elf::load(elf_bytes).map_err(|e| Error::ElfLoad(format!("{e}")))?;
    let mut stamps = BlockStamps::default();
    let deviations = Deviations {
        host_only: true,
        ..Default::default()
    };
    match prove_streamed(
        &program,
        elf_bytes,
        private_inputs,
        1usize << window_log2,
        proof_options,
        format,
        options,
        &deviations,
        SlotPacking::Plan,
        None,
        &|_, _| {},
        None,
        &|_| {},
        &mut stamps,
    ) {
        Err(Error::Prover(line)) if line.starts_with(HOST_ONLY) => Ok((stamps, line)),
        Err(e) => Err(e),
        Ok(_) => Err(Error::Prover(
            "a host-only build committed its groups".into(),
        )),
    }
}

/// [`prove_block_whir_observed_groups`] with a test's deviations and no group
/// observer.
pub(crate) fn prove_block_whir_observed_with(
    elf_bytes: &[u8],
    private_inputs: &[u8],
    proof_options: &ProofOptions,
    format: &BlockFormat,
    options: &BlockOptions,
    deviations: &Deviations,
    on_statement: StatementObserver<'_>,
) -> Result<(BlockWhirProof, BlockStamps), Error> {
    prove_block_whir_inner(
        elf_bytes.into(),
        private_inputs,
        proof_options,
        format,
        options,
        deviations,
        on_statement,
        None,
        &|_| {},
    )
    .and_then(todays)
}

/// The block's proof over traces already built (and the chunked tables already
/// split). `release_rows` lets each table's row-major copy go as its columns
/// are taken — what a prove does; a test proving the same traces twice keeps
/// them. Adds `prep`, `phase_a`, `phase_b` and the groups to `stamps`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_traces(
    program: &Elf,
    elf_bytes: &[u8],
    traces: &mut Traces,
    proof_options: &ProofOptions,
    format: &BlockFormat,
    options: &BlockOptions,
    deviations: &Deviations,
    release_rows: bool,
    on_statement: StatementObserver<'_>,
    stamps: &mut BlockStamps,
) -> Result<BlockWhirProof, Error> {
    let inproc = inproc_workers()?;
    let proof = prove_traces_with_cluster(
        program,
        elf_bytes,
        traces,
        proof_options,
        format,
        options,
        deviations,
        inproc,
        release_rows,
        on_statement,
        stamps,
    )?;
    if inproc.is_some() {
        verify_cluster_base(&proof, elf_bytes, proof_options, format)?;
    }
    Ok(proof)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn prove_traces_with_cluster(
    program: &Elf,
    elf_bytes: &[u8],
    traces: &mut Traces,
    proof_options: &ProofOptions,
    format: &BlockFormat,
    options: &BlockOptions,
    deviations: &Deviations,
    inproc: Option<multilinear_block::InprocWorkers>,
    release_rows: bool,
    on_statement: StatementObserver<'_>,
    stamps: &mut BlockStamps,
) -> Result<BlockWhirProof, Error> {
    let t = Instant::now();
    let table_counts = traces.table_counts();
    validate_block_counts(&table_counts)?;
    // The retired fused tables: none, their pair kept in the statement.
    let fused_memory = [0u64; 2];
    let words = traces.word_counts();
    let word_memory = words.map(|n| n as u64);
    let call_tables = traces.call_counts();
    let calls = crate::call_tables::call_tables_of(&call_tables)?;
    let runtime_page_ranges = traces.runtime_page_ranges();
    let num_private_input_pages = traces
        .page_configs
        .iter()
        .filter(|c| c.is_private_input)
        .count();
    let public_output = traces.public_output_bytes.clone();

    let inputs = BlockAirInputs::new(
        proof_options,
        program,
        crate::cpu_heights_from_traces(traces),
        &public_output,
    )?;
    let mut airs = block_airs(
        program,
        proof_options,
        &table_counts,
        &inputs,
        format.keccak_rnd,
        format.ecdas,
    );
    airs.with_word_memory_at(
        proof_options,
        words,
        &traces.page_configs,
        format.page_run_log2,
    )?;
    airs.with_call_tables(proof_options, &calls)?;
    check_page_traces(&airs, traces.pages.len())?;
    check_table_count(airs.air_refs().len())?;

    let prepared_columns = prepared_tables(&airs, &traces.page_configs, format)?;
    let pairs = airs.air_trace_pairs(traces);
    let shapes = crate::multilinear_prove::shapes_of(&pairs)?;
    let table_num_vars: Vec<u8> = shapes.iter().map(|&(_, n)| n as u8).collect();
    let config = format.chain_config(&shapes);
    let sizes = multilinear_block::block_groups(&shapes, config.format.stack, format.group_polys)
        .map_err(|e| Error::Prover(format!("{e:?}")))?;
    check_group_count(sizes.len(), format.max_groups)?;
    // Route 2: each group committed under the label the default verifier
    // derives from the statement (its class and rank, [`slot_plan::frame_labels`]),
    // not under its index; the in-process cluster labels by owner and keeps it.
    let labels = if ROUTE2_SLOT_GROUPS && inproc.is_none() {
        let refs = airs.air_refs();
        let mut at = 0usize;
        let tables: Vec<Vec<(String, usize, usize)>> = sizes
            .iter()
            .map(|&size| {
                let group = (at..at + size)
                    .map(|i| (slot_plan::kind_of(refs[i].name()), shapes[i].0, shapes[i].1))
                    .collect();
                at += size;
                group
            })
            .collect();
        let table = multilinear_block::GroupLabels::default();
        for (index, label) in slot_plan::labels_of_groups(&tables, config.format.stack)
            .map_err(Error::Prover)?
            .into_iter()
            .enumerate()
        {
            table.set(index, label);
        }
        Some(table)
    } else {
        None
    };

    stamps.tables = pairs.len();
    stamps.cells = shapes.iter().map(|&(w, n)| w << n).sum();
    stamps.prep += t.elapsed().as_secs_f64();

    // The pairs, cut into the groups phase A commits: a producer lays each
    // group's tables out (its tables in parallel) while the card commits the
    // group before it.
    let mut groups_of_pairs: Vec<Vec<(crate::AirTracePair<'_>, (usize, usize))>> =
        Vec::with_capacity(sizes.len());
    {
        let mut pairs = pairs.into_iter().zip(shapes.iter().copied());
        for &size in &sizes {
            groups_of_pairs.push(pairs.by_ref().take(size).collect());
        }
    }
    // The groups are contiguous runs in table order here.
    let groups: Vec<Vec<u32>> = {
        let mut at = 0u32;
        sizes
            .iter()
            .map(|&size| {
                let group = (at..at + size as u32).collect();
                at += size as u32;
                group
            })
            .collect()
    };
    let tag = block_format_tag(format);
    crate::block_whir::checked_base(&format.zf.base)?;
    let proof = {
        let mut transcript = multilinear::whir_hash::whir_sponge();
        let statement = BlockStatement {
            table_num_vars: &table_num_vars,
            runtime_page_ranges: &runtime_page_ranges,
            table_counts: &table_counts,
            public_output: &public_output,
            num_private_input_pages,
            groups: &groups,
            fused_memory,
            word_memory,
            call_tables: &call_tables,
            split: None,
        };
        let replay =
            block_phase_b_statement(inproc, &mut transcript, statement, &tag, elf_bytes, &config)?;
        let t = Instant::now();
        let check_preprocessed = !deviations.unchecked_preprocessed;
        let (block, produced) = std::thread::scope(|scope| {
            let (tx, rx) = std::sync::mpsc::sync_channel(1);
            let producer = scope.spawn(move || -> Result<f64, Error> {
                let mut busy = 0.0;
                for (index, group) in groups_of_pairs.into_iter().enumerate() {
                    let t = Instant::now();
                    let tables = group
                        .into_par_iter()
                        .map(|((air, trace, _), shape)| {
                            table_of_checked(air, trace, shape, release_rows, check_preprocessed)
                        })
                        .collect::<Result<Vec<_>, Error>>()?;
                    busy += t.elapsed().as_secs_f64();
                    if tx
                        .send(CommitAssignment {
                            index,
                            tables,
                            witness: Vec::new(),
                        })
                        .is_err()
                    {
                        break;
                    }
                }
                Ok(busy)
            });
            let mut assignments = CommitAssignments::from(&rx);
            let block = match labels {
                None => BlockCommitted::commit_streamed::<multilinear::whir_hash::WhirSponge>(
                    &mut assignments,
                    &sizes,
                    &config,
                    options.drop_levels,
                    options.narrow,
                    options.upload_ahead,
                ),
                Some(labels) => {
                    BlockCommitted::commit_groups_labeled::<multilinear::whir_hash::WhirSponge>(
                        (&mut assignments).take(sizes.len()),
                        &config,
                        options.drop_levels,
                        options.narrow,
                        options.upload_ahead,
                        None,
                        None,
                        multilinear_block::CsProbe::default(),
                        None,
                        Some(labels),
                    )
                    .and_then(|block| {
                        // As `commit_streamed`: a producer that stopped early is refused.
                        if block.sizes() != sizes.as_slice() {
                            return Err(multilinear::Error::QueryCountMismatch {
                                expected: sizes.len(),
                                got: block.sizes().len(),
                            });
                        }
                        Ok(block)
                    })
                }
            };
            let block = assignments.finish(block);
            drop(rx);
            (block, producer.join())
        });
        // The producer's error names the cause; a commit that ran out of
        // groups only says that it did.
        let produced =
            produced.map_err(|_| Error::Prover("the block's table producer panicked".into()))??;
        let mut block = block.map_err(|e| Error::Prover(format!("{e:?}")))?;
        if deviations.narrow_width_map && !narrow_width_fault(&mut block) {
            return Err(Error::Prover("no narrow table to break".into()));
        }
        stamps.prep += produced;
        stamps.phase_a = t.elapsed().as_secs_f64();
        let (prepared, tampered, derive) =
            prover_prepared(prepared_columns, &groups, &config, deviations)?;
        stamps.prepared = (prepared.len(), derive);
        on_statement(statement, &prepared_roots(&prepared));
        let borrowed: Vec<Vec<&Mle<F>>> = prepared
            .iter()
            .map(|p| multilinear::stacking::borrow(&p.columns))
            .collect();
        let openings: Vec<multilinear_block::BlockPrepared<'_, F>> = prepared
            .iter()
            .zip(&borrowed)
            .map(|(p, columns)| multilinear_block::BlockPrepared {
                joint_prefix: false,
                card: 0,
                group: p.group,
                tables: p.tables.clone(),
                commitment: (&p.commitment).into(),
                columns,
                packed: None,
            })
            .collect();
        let t = Instant::now();
        let paths_before = multilinear::whir_commit::top_path_counts();
        let routes_before = multilinear::whir_commit::top_path_routes();
        let widens_before = multilinear::narrow::host_widens();
        let fills_before = multilinear::records::fills();
        let times_before = multilinear::records::upload_times();
        let identity = |g: usize| g;
        let fork_of: &dyn Fn(usize) -> usize = match &deviations.fork_of {
            Some(f) => f,
            None => &identity,
        };
        if probe_first_groups()?.is_some() {
            return Err(Error::Prover(
                "W3_PROBE_FIRST_GROUPS orders a streamed prove's phase B only".into(),
            ));
        }
        stamps.phase_b_overlap = options.phase_b_overlap != multilinear_block::PhaseBOverlap::Off;
        stamps.phase_b_pinned = options.phase_b_overlap == multilinear_block::PhaseBOverlap::Pinned;
        let phase_b_sched = phase_b_sched_from_env();
        stamps.phase_b_sched = phase_b_sched;
        let readbacks_before = multilinear::gpu::background_readbacks();
        if let Some((workers, statement)) = replay {
            let refs = airs.air_refs();
            let fixed = cluster_preprocessed(&groups, |i| refs.get(i).copied())?;
            block.set_inproc(workers, statement, fixed);
        }
        let (proof, argues, prepared_openings, groups, commit_ood, _) =
            multilinear_block::block_prove_on_forks::<_, _, _>(
                block
                    .with_phase_b_overlap(phase_b_overlap(options))
                    .with_overlap_faults(deviations.overlap_faults)
                    .with_sched_stamps(phase_b_sched),
                &config,
                &mut transcript,
                &openings,
                &tampered,
                fork_of,
                &deviations.argue,
            )
            .map_err(|e| Error::Prover(format!("{e:?}")))?;
        stamps.phase_b = t.elapsed().as_secs_f64();
        let readbacks_after = multilinear::gpu::background_readbacks();
        stamps.background_readbacks = (
            readbacks_after.0 - readbacks_before.0,
            readbacks_after.1 - readbacks_before.1,
            readbacks_after.2,
        );
        let paths_after = multilinear::whir_commit::top_path_counts();
        stamps.top_paths = (
            paths_after.0 - paths_before.0,
            paths_after.1 - paths_before.1,
        );
        let routes_after = multilinear::whir_commit::top_path_routes();
        stamps.top_routes = (
            (
                routes_after.0.0 - routes_before.0.0,
                routes_after.0.1 - routes_before.0.1,
            ),
            (
                routes_after.1.0 - routes_before.1.0,
                routes_after.1.1 - routes_before.1.1,
            ),
        );
        stamps.drop_levels = Some(options.drop_levels);
        let widens_after = multilinear::narrow::host_widens();
        stamps.narrow = options.narrow;
        stamps.host_widens = (
            widens_after.0 - widens_before.0,
            widens_after.1 - widens_before.1,
        );
        let fills_after = multilinear::records::fills();
        stamps.records_fills = (
            fills_after.0 - fills_before.0,
            fills_after.1 - fills_before.1,
        );
        let ((widens, widen_s), (fills, fill_s)) = multilinear::records::upload_times();
        stamps.upload_times = (
            (widens - times_before.0.0, widen_s - times_before.0.1),
            (fills - times_before.1.0, fill_s - times_before.1.1),
        );
        stamps.groups = groups;
        (proof, argues, prepared_openings, commit_ood)
    };

    Ok(BlockWhirProof {
        proof: proof.0,
        table_num_vars,
        runtime_page_ranges,
        table_counts,
        public_output,
        num_private_input_pages,
        groups,
        prepared: proof.2,
        argues: proof.1,
        commit_ood: proof.3,
        fused_memory,
        word_memory,
        call_tables,
        local: Vec::new(),
        split: None,
    })
}

std::thread_local! {
    /// A test's [`EarlyFault`] for the proves this thread starts.
    pub(super) static EARLY_FAULT_FOR_TEST: std::cell::Cell<EarlyFault> =
        const { std::cell::Cell::new(EarlyFault::None) };
}

/// Tests only: the early statement's fault for the proves this thread starts
/// ([`EarlyFault::None`]: none).
pub fn set_early_fault_for_test(fault: EarlyFault) {
    EARLY_FAULT_FOR_TEST.with(|c| c.set(fault));
}

/// Local witness path of the range-levels reference. Its only whole-block
/// verification is the file check in the reference entry point.
pub(crate) fn prove_range_reference(
    elf: &[u8],
    input: &[u8],
    opts: &ProofOptions,
    format: &BlockFormat,
    options: &BlockOptions,
    cuts: &[usize],
    clock: cluster::stages::Clock,
) -> Result<
    (
        BlockWhirProof,
        Vec<PreparedRoots>,
        crate::lfm::cluster_levels::LeafOwners,
    ),
    Error,
> {
    prove_range_reference_program(elf.into(), input, opts, format, options, cuts, clock)
        .map(|(proof, roots, owners, _)| (proof, roots, owners))
}

impl RestOrder {
    /// The rest's tables of `widths` columns, due in AIR order, or with the
    /// first (BITWISE) after every other when `bitwise_last`.
    pub(super) fn new(widths: Vec<usize>, bitwise_last: bool) -> Self {
        Self::with_first(widths, &[], bitwise_last)
    }
}
