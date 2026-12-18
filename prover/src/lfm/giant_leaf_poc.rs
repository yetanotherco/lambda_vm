//! Box-only diagnostics for fixed leaves over one globally labelled base proof.

use std::{path::Path, process::Command, sync::OnceLock, time::Instant};

use multilinear::{gpu, stacked_eval::commit_card_bytes, whir_commit::Commitment};
use stark::multilinear_table::global_layout;

use super::{giant_leaf::leaf_child, *};
use crate::lfm::{
    b3l_tables::{B3lAirs, B3lShape},
    program_cache::ProgramKey,
    whir_block::{Shapes, block_leaf_arena},
    wlfm::{self, ProgramRows, TableSource, WlfmAirs, WlfmProving, WlfmShape},
    wlfm_leg::child_planning,
};

#[path = "giant_leaf_join_poc.rs"]
mod join;

#[path = "giant_leaf_session.rs"]
mod session;

#[path = "giant_leaf_stream.rs"]
mod stream;

const ROW_LIMIT: usize = 55_000_000;
const TEST_NAME: &str = "lfm::levels::giant_leaf_poc::giant_leaf_poc";

type BaseSnapshot = (BlockWhirProof, Vec<crate::block_whir::PreparedRoots>);

#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct LeafTransfer {
    proof: WlfmProof,
    program_id: Commitment,
    lfm_chunks: Vec<Vec<usize>>,
    b3l: B3lShape,
    roots: Vec<Commitment>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Fallbacks {
    commits: u64,
    trees: u64,
    reencodes: u64,
    errors: u64,
}

impl Fallbacks {
    fn read() -> Self {
        Self {
            commits: gpu::commit_counters().2,
            trees: gpu::gkr_tree_host_builds(),
            reencodes: gpu::open_host_reencodes().0,
            errors: gpu::commit_errors(),
        }
    }

    fn report(self, stage: &str) -> bool {
        let after = Self::read();
        println!(
            "GIANT FALLBACK {stage} host_commits={} host_trees={} host_reencodes={} commit_errors={}",
            after.commits - self.commits,
            after.trees - self.trees,
            after.reencodes - self.reencodes,
            after.errors - self.errors
        );
        self != after
    }
}

fn chains(
    proof: &stark::multilinear_table::MultiProof<
        crate::tables::types::GoldilocksField,
        crate::tables::types::GoldilocksExtension,
    >,
    prepared: &[multilinear::stacked_eval::StackedProof<
        crate::tables::types::GoldilocksField,
        crate::tables::types::GoldilocksExtension,
    >],
) -> usize {
    proof
        .columns
        .iter()
        .chain(prepared)
        .chain(&proof.preprocessed)
        .map(|opening| opening.polys.len())
        .sum()
}

fn env_path(name: &str) -> Result<std::path::PathBuf, String> {
    std::env::var_os(name)
        .map(Into::into)
        .ok_or_else(|| format!("missing {name}"))
}

fn read(path: &Path) -> Result<Vec<u8>, String> {
    std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))
}

fn write(path: &Path, bytes: &[u8]) -> Result<(), String> {
    std::fs::write(path, bytes).map_err(|e| format!("{}: {e}", path.display()))
}

#[derive(Debug)]
struct LeafCost {
    rows: usize,
    peak: u64,
}

fn shape(plan: &WhirBlockPlan, program: &LfmProgram, kind: ChainKind) -> Result<WlfmShape, String> {
    wlfm::wlfm_shape(
        &ProgramRows::of(program),
        level_rate(),
        &levers_bound(DEFAULT_BLOCK_LAST, kind, 1, false),
        level_rounds(plan),
        wlfm::chunk_log(),
    )
}

fn rows_by_chip(shape: &WlfmShape) -> std::collections::BTreeMap<String, usize> {
    let mut rows = std::collections::BTreeMap::new();
    for table in &shape.tables {
        let name = match table.source {
            TableSource::Chip { chip, .. } => format!("chip{chip}"),
            TableSource::Range { .. } => "LFM_RANGE".into(),
            TableSource::Rounds { .. } => "B3L_ROUND".into(),
            TableSource::B2lRounds { .. } => "B2L_ROUND".into(),
            TableSource::Bytes => "B3L_BYTE".into(),
            TableSource::Spread => "B2L_SPREAD".into(),
        };
        *rows.entry(name).or_default() += table.padded;
    }
    rows
}

fn price(shape: &WlfmShape, budget: u64) -> Result<LeafCost, String> {
    let (_, closing) =
        wlfm::closing_stack_layout(&shape.counts, &shape.table_num_vars, &shape.config)?;
    let prepared: u64 = shape
        .tables
        .iter()
        .map(|table| (table.width as u64) * (table.padded as u64))
        .sum();
    let closing_open = gpu::room_turns_for(&closing, &shape.config, true).open;
    let closing_commit = commit_card_bytes(&closing, &shape.config);
    let airs = WlfmAirs {
        lfm: wlfm::whir_lfm_airs(&wlfm::air_options()),
        lfm_chunks: shape.lfm_chunks.clone(),
        b3l: B3lAirs::new(&shape.b3l, &wlfm::air_options()),
    };
    let airs = airs.air_refs();
    let tables = wlfm::table_shapes(&airs, &shape.table_num_vars);
    let stacked = wlfm::stacked_shapes(WlfmPrep::Closing, &tables, &shape.counts)?;
    let planning = child_planning(&shape.config)?;
    let mut start = 0;
    let mut tree = 0;
    let mut carry = 0;
    let mut widest = closing.n_stack();
    let mut open = 0;
    let mut trace_peak = 0;
    for &size in &shape.sizes {
        let end = start + size;
        let layout = global_layout(&stacked[start..end], shape.config.format.stack)
            .map_err(|e| format!("{e:?}"))?;
        widest = widest.max(layout.n_stack());
        let columns: u64 = tables[start..end]
            .iter()
            .map(|&(w, n)| (8 * w as u64) << n)
            .sum();
        let indices: Vec<_> = (start..end).collect();
        let plan = Shapes::build(&airs, &tables, &indices)?.argue_plan(planning);
        let mut group_tree = 0;
        for bin in &plan.bins {
            let mut carried = 0;
            let mut handed_back = 0;
            for &table in bin {
                let table_shape = &plan.shapes[table];
                if table_shape.interactions == 0 {
                    continue;
                }
                let chunk = &plan.chunks[table];
                let cells = 1usize << plan.tree_vars(table);
                for index in 0..chunk.count {
                    let interactions = chunk.range(index, table_shape.interactions).len();
                    let real = (interactions
                        .max((1usize << chunk.slot_vars) / 2 + 1)
                        .min(1usize << chunk.slot_vars))
                        << table_shape.num_vars;
                    let fraction_bytes = 16 * crate::tables::types::EXT_DEGREE as u64;
                    carried += gpu::carry_bytes(cells);
                    handed_back += fraction_bytes * cells.max(real + cells / 2) as u64;
                }
            }
            carry = carry.max(carried);
            // The prover tries the smaller layout when the bin cannot carry its input layers.
            group_tree = group_tree.max(if columns + carried <= budget {
                carried
            } else {
                handed_back
            });
        }
        let group_open = gpu::room_turns_for(&layout, &shape.config, true).open;
        let commit = commit_card_bytes(&layout, &shape.config);
        tree = tree.max(group_tree);
        open = open.max(group_open);
        // The streamed prover can schedule the commit and opening independently of the argue.
        trace_peak = trace_peak.max(columns + group_tree.max(group_open).max(commit));
        start = end;
    }
    let rows = shape.tables.iter().map(|t| t.padded).sum();
    // A closing stack is retired between its commit and opening. In the
    // opening turn price the staged store alongside the retained round-zero
    // tops and opening scratch. The held commit price is a separate reference.
    let round0_top: u64 =
        (1u64 << (closing.n_stack() + shape.config.log_blowup)) * closing.num_polys() as u64;
    let closing_peak = 8 * prepared + round0_top + closing_open;
    let peak = trace_peak.max(closing_peak).max(closing_commit);
    println!(
        "GIANT PRICE rows={rows} tables={} groups={} widest={widest} stack_vars={} stack_columns={} polys={} prepared={prepared} tree={tree} carry={carry} trace_open={open} trace_peak={trace_peak} closing_open={closing_open} closing_peak={closing_peak} held_commit={closing_commit} peak={peak}",
        shape.tables.len(),
        shape.sizes.len(),
        closing.n_stack(),
        closing.placements().len(),
        closing.num_polys()
    );
    Ok(LeafCost { rows, peak })
}

#[test]
#[ignore = "fixed 160-bit giant block on dedicated 5090s"]
fn giant_leaf_poc() -> Result<(), String> {
    assert_eq!(crate::security_posture::name(), "production");
    let _permit = crate::lfm::device_permit::serial_for_test();
    let _ = env_logger::builder().is_test(true).try_init();
    let elf = read(&env_path("BLOCK_WHIR_ELF")?)?;
    if let Some(path) = std::env::var_os("GIANT_VERIFY") {
        return join::verify(&elf, path.as_ref(), &env_path("GIANT_KEY")?);
    }
    if let Some(path) = std::env::var_os("GIANT_ENROLL") {
        return join::enroll(
            &elf,
            path.as_ref(),
            &env_path("GIANT_KEY")?,
            join::Block::from_env()?,
        );
    }
    let cuts = match std::env::var("GIANT_CUTS") {
        Ok(cuts) => cuts
            .split(',')
            .map(str::parse)
            .collect::<Result<Vec<usize>, _>>()
            .map_err(|e| e.to_string())?,
        Err(std::env::VarError::NotPresent) if super::twoleaf::on() => Vec::new(),
        Err(std::env::VarError::NotPresent) => join::Block::from_env()?.cuts.to_vec(),
        Err(e) => return Err(e.to_string()),
    };
    let selection = std::env::var("GIANT_PROVE")
        .ok()
        .map(|v| v.parse::<usize>())
        .transpose()
        .map_err(|e| e.to_string())?;
    if let Some(socket) = std::env::var_os("GIANT_RESIDENT_PEER") {
        let mut cache = LeafCache::resident(cuts.len() - 1);
        let mut stream = stream::PeerState::default();
        return session::serve(socket.as_ref(), |request| {
            let (leaf, work) = request.split_once('\n').ok_or("malformed leaf request")?;
            let work = Path::new(work);
            let leaf = leaf.parse().map_err(|_| "malformed leaf index")?;
            if work.join("stream-base").is_file() {
                let (child, proof) = stream.prove(&elf, &cuts, work, leaf, &mut cache)?;
                write_leaf_transfer(work, leaf, child, proof)?;
            } else {
                prove_worker(&elf, &cuts, work, leaf, &mut cache)?;
            }
            card_settle("resident leaf handoff");
            Ok(())
        });
    }
    if let Some(work) = std::env::var_os("GIANT_WORKER") {
        let leaf = selection.ok_or("the leaf worker requires its leaf index")?;
        return prove_worker(&elf, &cuts, work.as_ref(), leaf, &mut LeafCache::default());
    }
    if let Some(socket) = std::env::var_os("GIANT_RESIDENT") {
        if std::env::var_os("GIANT_ONE_CARD").is_some() {
            return Err("GIANT_ONE_CARD requires a direct GIANT_JOIN run".into());
        }
        if selection.is_some() || cuts != join::Block::from_env()?.cuts {
            return Err("the resident driver requires the enrolled leaves in order".into());
        }
        let peer = session::Peer::start(socket.as_ref())?;
        let mut cache = LeafCache::resident(cuts.len() - 1);
        let mut join_cache = join::JoinCache::default();
        return session::serve(socket.as_ref(), |path| {
            prove_block(
                &elf,
                &cuts,
                None,
                Some(Path::new(path)),
                &mut cache,
                Some((&peer, &mut join_cache)),
            )
        });
    }
    let join_path = std::env::var_os("GIANT_JOIN");
    prove_block(
        &elf,
        &cuts,
        selection,
        join_path.as_deref().map(Path::new),
        &mut LeafCache::default(),
        None,
    )
}

fn prove_worker(
    elf: &[u8],
    cuts: &[usize],
    work: &Path,
    leaf: usize,
    cache: &mut LeafCache,
) -> Result<(), String> {
    let (format, options, _) = default_block_base()?;
    let (base, roots): BaseSnapshot =
        rkyv::from_bytes::<_, rkyv::rancor::Error>(&read(&work.join("base"))?)
            .map_err(|e| e.to_string())?;
    let plan = fixed_level_plan(
        elf.into(),
        &options,
        &format,
        base.statement(),
        &roots,
        FixedRequest::Require,
    )?
    .with_fixed_leaf_cuts(cuts)?;
    let (_budget, budget) = leaf_budget()?;
    let (child, proof) = timed_leaf(&plan, &base, cuts, leaf, 1, budget, cache)?;
    write_leaf_transfer(work, leaf, child, proof)
}

fn write_leaf_transfer(
    work: &Path,
    leaf: usize,
    child: WlfmChild,
    proof: WlfmProof,
) -> Result<(), String> {
    let a = child.artifacts;
    let transfer = LeafTransfer {
        proof,
        program_id: a.program_id,
        lfm_chunks: a.lfm_chunks,
        b3l: a.b3l,
        roots: a.stacks.into_iter().flat_map(|s| s.roots).collect(),
    };
    let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&transfer).map_err(|e| e.to_string())?;
    write(&work.join(format!("leaf-{leaf}")), &bytes)
}

fn prove_block(
    elf: &[u8],
    cuts: &[usize],
    selection: Option<usize>,
    join_path: Option<&Path>,
    cache: &mut LeafCache,
    mut resident: Option<(&session::Peer, &mut join::JoinCache)>,
) -> Result<(), String> {
    if join_path.is_some()
        && !super::twoleaf::on()
        && (selection.is_some() || cuts != join::Block::from_env()?.cuts)
    {
        return Err("the joined run requires the enrolled leaves in order".into());
    }
    let (format, options, block_options) = default_block_base()?;
    let input = read(&env_path("BLOCK_WHIR_INPUT")?)?;
    let started = Instant::now();
    let roots = OnceLock::new();
    let base_start = Instant::now();
    let base_fallbacks = Fallbacks::read();
    if cache.slots.first().is_some_and(Option::is_some)
        && std::env::var_os("GIANT_COMPARE").is_none()
        && let (Some(path), Some((peer, join_cache))) = (join_path, resident.as_mut())
    {
        let (base, plan, mut inputs) =
            stream::collect(elf, &input, &options, &format, &block_options, cuts)?;
        println!(
            "GIANT BASE secs={:.3} groups={}",
            base_start.elapsed().as_secs_f64(),
            base.groups.len(),
        );
        let (_budget, budget) = after_base(base_fallbacks, true)?;
        let base_chains = chains(&base.proof, &base.prepared);
        drop(base);
        let work = path.with_extension("work");
        std::fs::create_dir(&work).map_err(|e| format!("{}: {e}", work.display()))?;
        let statement = inputs.statement.clone();
        let local = inputs
            .leaves
            .iter_mut()
            .enumerate()
            .map(|(leaf, slot)| if leaf % 2 == 0 { slot.take() } else { None })
            .collect();
        let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&inputs).map_err(|e| e.to_string())?;
        write(&work.join("stream-base"), &bytes)?;
        drop((inputs, bytes));
        let mut schedule = stream::Schedule::new(local);
        let leaves = prove_waves(&plan, cuts, &work, Some(peer), |leaf| {
            schedule.prove(&plan, cuts, leaf, 0, budget, cache)
        })?;
        return join::prove(
            &plan,
            &statement,
            leaves,
            budget,
            path,
            started,
            base_chains,
            Some(join_cache),
        );
    }

    let (base, _) = crate::block_whir::prove_block_whir_local_observed_groups(
        elf,
        &input,
        &options,
        &format,
        &block_options,
        &|_, prepared| assert!(roots.set(prepared.to_vec()).is_ok()),
        &|_| {},
    )
    .map_err(|e| e.to_string())?;
    let roots = roots.into_inner().ok_or("missing base prepared roots")?;
    println!(
        "GIANT BASE secs={:.3} groups={}",
        base_start.elapsed().as_secs_f64(),
        base.groups.len()
    );

    let (_budget, budget) = after_base(base_fallbacks, join_path.is_some())?;
    let plan = fixed_level_plan(
        elf.into(),
        &options,
        &format,
        base.statement(),
        &roots,
        FixedRequest::Require,
    )?;
    let compare = std::env::var_os("GIANT_COMPARE").is_some();
    if compare {
        let fixed = plan.closed_block_program_marked_timed(true)?.0;
        fixed_level1_admitted(&fixed)?;
        let fixed = rows_by_chip(&shape(&plan, &fixed, ChainKind::FixedClosing)?);
        let ordinary = fixed_level_plan(
            elf.into(),
            &options,
            &format,
            base.statement(),
            &roots,
            FixedRequest::Off,
        )?;
        let program = ordinary.closed_block_program_marked_timed(true)?.0;
        let ordinary = rows_by_chip(&shape(
            &ordinary,
            &program,
            ChainKind::Bound(*ordinary.id()),
        )?);
        println!("GIANT CHIP ordinary={ordinary:?} fixed={fixed:?}");
    }

    // Design A7: the place rule's two leaves when no cut is named.
    let auto_cuts;
    let cuts: &[usize] = if super::twoleaf::on() && cuts.is_empty() {
        auto_cuts = super::twoleaf::cuts(&plan)?;
        &auto_cuts
    } else {
        cuts
    };
    let plan = plan.with_fixed_leaf_cuts(cuts)?;
    if let Some(path) = join_path {
        let base_chains = chains(&base.proof, &base.prepared);
        let statement = base.statement().to_owned();
        let leaves = if std::env::var_os("GIANT_ONE_CARD").is_some() {
            let mut leaves = Vec::with_capacity(cuts.len() - 1);
            for leaf in 0..cuts.len() - 1 {
                leaves.push(timed_leaf(&plan, &base, cuts, leaf, 0, budget, cache)?);
                card_settle("giant one-card leaf handoff");
            }
            drop(base);
            leaves
        } else {
            let work = path.with_extension("work");
            std::fs::create_dir(&work).map_err(|e| format!("{}: {e}", work.display()))?;
            let snapshot = (base, roots);
            let bytes =
                rkyv::to_bytes::<rkyv::rancor::Error>(&snapshot).map_err(|e| e.to_string())?;
            write(&work.join("base"), &bytes)?;
            drop(bytes);
            let peer = resident.as_ref().map(|(peer, _)| *peer);
            prove_waves(&plan, cuts, &work, peer, |leaf| {
                timed_leaf(&plan, &snapshot.0, cuts, leaf, 0, budget, cache)
            })?
        };
        if super::twoleaf::on() {
            return join::prove_twoleaf(&plan, &statement, leaves, path, started, base_chains);
        }
        join::prove(
            &plan,
            &statement,
            leaves,
            budget,
            path,
            started,
            base_chains,
            resident.map(|(_, cache)| cache),
        )?;
        return Ok(());
    }

    if let Some(leaf) = selection {
        timed_leaf(&plan, &base, cuts, leaf, 0, budget, cache)?;
    } else {
        for leaf in 0..cuts.len() - 1 {
            screen_leaf(&plan, &plan.leaf_program(leaf)?, leaf, budget)?;
            let _ = crate::alloc_purge::purge_now();
        }
    }
    Ok(())
}

fn after_base(fallbacks: Fallbacks, joined: bool) -> Result<(BudgetRelease, u64), String> {
    fallbacks.report("base");
    if joined && gpu::two_card_split_on() && gpu::two_card_split_ready() {
        // Return the base's idle pages before the card 1 worker opens its context.
        second_card_settle("giant leaf handoff", true);
    }
    leaf_budget()
}

fn leaf_budget() -> Result<(BudgetRelease, u64), String> {
    let reading = card_settle("giant leaf entry").ok_or("a CUDA device is required")?;
    let guard = BudgetRelease;
    Ok((guard, take_levels_budget(Some(reading.total))?))
}

#[derive(Default)]
struct LeafCache {
    slots: Vec<Option<LeafEntry>>,
}

struct LeafEntry {
    key: ProgramKey,
    program: LfmProgram,
    marks: Vec<u32>,
    prebuild: WlfmPrebuild,
}

impl LeafCache {
    fn resident(leaves: usize) -> Self {
        Self {
            slots: (0..leaves).map(|_| None).collect(),
        }
    }
}

fn leaf_key(plan: &WhirBlockPlan, cuts: &[usize], leaf: usize) -> Result<ProgramKey, String> {
    let (format, options, _) = default_block_base()?;
    let labels: Vec<_> = (0..plan.num_groups())
        .map(|g| plan.commit_label(g))
        .collect();
    let format = format!("{format:?}/{options:?}");
    let geometry = format!("{cuts:?}/{leaf}/{labels:?}/{}", leaf == plan.carrier());
    let settings = format!(
        "{:?}/{:?}/{:?}/{:?}/{:?}/{:?}",
        level_rate(),
        levers_bound(DEFAULT_BLOCK_LAST, ChainKind::FixedClosing, 1, false),
        level_rounds(plan),
        wlfm::chunk_log(),
        wlfm::narrow_commit(),
        wlfm::chip_records(),
    );
    // The process pins the executing build. The base key covers the ELF,
    // ordered classes/profile and prepared-stack digest. The exact statement
    // ID conservatively restricts reuse to this enrollment's statement.
    plan.r2_fixed_program_key(
        "giant-leaf-1",
        &[
            crate::lfm::route2_key::KEY_SUITE,
            format.as_bytes(),
            geometry.as_bytes(),
            settings.as_bytes(),
            plan.id(),
        ],
    )
    .ok_or("a resident leaf needs the fixed prepared-stack identity".into())
}

fn screen_leaf(
    plan: &WhirBlockPlan,
    program: &LfmProgram,
    leaf: usize,
    budget: u64,
) -> Result<(), String> {
    let cost = price(&shape(plan, program, ChainKind::FixedClosing)?, budget)?;
    if cost.rows > ROW_LIMIT || cost.peak > budget {
        return Err(format!("leaf {leaf} exceeds the row or card gate"));
    }
    Ok(())
}

fn prepare_leaf(plan: &WhirBlockPlan, program: &LfmProgram) -> Result<WlfmPrebuild, String> {
    prepare_as_level_bound(
        LevelStop::DEFAULT,
        1,
        DEFAULT_BLOCK_LAST,
        ChainKind::FixedClosing,
        |rate, levers| {
            prepare_level_packs_as(program, rate, levers, level_rounds(plan), false, false)
        },
    )
}

fn cached_leaf(
    plan: &WhirBlockPlan,
    base: &BlockWhirProof,
    cuts: &[usize],
    leaf: usize,
    card: usize,
    budget: u64,
    slot: Option<&mut Option<LeafEntry>>,
) -> Result<(WlfmChild, WlfmProof), String> {
    let pair = cuts
        .windows(2)
        .nth(leaf)
        .ok_or("GIANT_PROVE names a missing leaf")?;
    let emit = Instant::now();
    if let Some(slot) = slot {
        let entry = resident_leaf(plan, cuts, leaf, card, budget, slot)?;
        return prove_partial(plan, base, leaf, &entry.program, || {
            Ok(entry.prebuild.copy_closing_prebuild())
        });
    }

    let program = plan.leaf_program(leaf)?;
    fixed_level1_admitted(&program)?;
    println!(
        "GIANT LEAF {leaf} card={card} groups={}..{} emit_validate_secs={:.3}",
        pair[0],
        pair[1],
        emit.elapsed().as_secs_f64()
    );
    screen_leaf(plan, &program, leaf, budget)?;
    prove_partial(plan, base, leaf, &program, || prepare_leaf(plan, &program))
}

fn resident_leaf<'a>(
    plan: &WhirBlockPlan,
    cuts: &[usize],
    leaf: usize,
    card: usize,
    budget: u64,
    slot: &'a mut Option<LeafEntry>,
) -> Result<&'a LeafEntry, String> {
    let key = leaf_key(plan, cuts, leaf)?;
    let hit = slot.as_ref().is_some_and(|entry| entry.key == key);
    println!("GIANT LEAF CACHE leaf={leaf} card={card} hit={hit}");
    if hit {
        let entry = slot.as_ref().expect("the matching leaf entry");
        screen_leaf(plan, &entry.program, leaf, budget)?;
        return Ok(entry);
    }

    let pair = cuts.windows(2).nth(leaf).ok_or("missing resident leaf")?;
    let emit = Instant::now();
    let (program, marks) = plan.leaf_program_marked(leaf)?;
    fixed_level1_admitted(&program)?;
    println!(
        "GIANT LEAF {leaf} card={card} groups={}..{} emit_validate_secs={:.3}",
        pair[0],
        pair[1],
        emit.elapsed().as_secs_f64(),
    );
    screen_leaf(plan, &program, leaf, budget)?;
    let started = Instant::now();
    let prebuild = prepare_leaf(plan, &program)?;
    println!(
        "GIANT LEAF CACHE BUILD leaf={leaf} secs={:.3}",
        started.elapsed().as_secs_f64()
    );
    Ok(slot.insert(LeafEntry {
        key,
        program,
        marks,
        prebuild,
    }))
}

fn timed_leaf(
    plan: &WhirBlockPlan,
    base: &BlockWhirProof,
    cuts: &[usize],
    leaf: usize,
    card: usize,
    budget: u64,
    cache: &mut LeafCache,
) -> Result<(WlfmChild, WlfmProof), String> {
    let epoch = stark::prove_split::epoch_secs();
    let started = Instant::now();
    let fallbacks = Fallbacks::read();
    let result = cached_leaf(
        plan,
        base,
        cuts,
        leaf,
        card,
        budget,
        cache.slots.get_mut(leaf),
    );
    let fell_back = fallbacks.report(&format!("leaf={leaf} card={card}"));
    println!(
        "GIANT LEAF WALL leaf={leaf} card={card} start={epoch:.6} end={:.6} secs={:.3}",
        stark::prove_split::epoch_secs(),
        started.elapsed().as_secs_f64()
    );
    if fell_back {
        return Err("a timed fixed leaf used host fallback".into());
    }
    result
}

fn worker_command() -> Result<Command, String> {
    let mut worker = Command::new(std::env::current_exe().map_err(|e| e.to_string())?);
    worker
        .args(["--exact", TEST_NAME, "--ignored", "--nocapture"])
        .env("CUDA_VISIBLE_DEVICES", "1")
        .env("LAMBDA_VM_TWO_CARD_SPLIT", "0")
        .env_remove("GIANT_JOIN");
    Ok(worker)
}

fn prove_waves(
    plan: &WhirBlockPlan,
    cuts: &[usize],
    work: &Path,
    resident: Option<&session::Peer>,
    mut prove_local: impl FnMut(usize) -> Result<(WlfmChild, WlfmProof), String>,
) -> Result<Vec<(WlfmChild, WlfmProof)>, String> {
    let mut leaves = Vec::with_capacity(cuts.len() - 1);
    for leaf in (0..cuts.len() - 1).step_by(2) {
        let started = Instant::now();
        let peer = leaf + 1;
        let has_peer = peer < cuts.len() - 1;
        // Separate processes keep CUDA affinity, the single-card permit, and
        // process-wide fallback counters local to each Closing proof.
        let pending = if let Some(resident) = resident.filter(|_| has_peer) {
            Some(resident.submit(work, peer)?)
        } else {
            None
        };
        let worker = if has_peer && pending.is_none() {
            let log = std::fs::File::create(work.join(format!("leaf-{peer}.log")))
                .map_err(|e| e.to_string())?;
            let stderr = log.try_clone().map_err(|e| e.to_string())?;
            Some(
                worker_command()?
                    .env(
                        "GIANT_CUTS",
                        cuts.iter()
                            .map(ToString::to_string)
                            .collect::<Vec<_>>()
                            .join(","),
                    )
                    .env("GIANT_WORKER", work)
                    .env("GIANT_PROVE", peer.to_string())
                    .stdout(log)
                    .stderr(stderr)
                    .spawn()
                    .map_err(|e| e.to_string())?,
            )
        } else {
            None
        };
        let local = prove_local(leaf);
        if let Some(pending) = pending {
            session::Peer::finish(pending)?;
        }
        if let Some(mut worker) = worker {
            let status = worker.wait().map_err(|e| e.to_string())?;
            let log = work.join(format!("leaf-{peer}.log"));
            print!("{}", String::from_utf8_lossy(&read(&log)?));
            if !status.success() {
                return Err(format!(
                    "card 1 leaf {peer} failed ({status}); see {}",
                    log.display()
                ));
            }
        }
        leaves.push(local?);
        if has_peer {
            leaves.push(read_peer(work, plan, peer)?);
        }
        println!(
            "GIANT WAVE index={} secs={:.3}",
            leaf / 2,
            started.elapsed().as_secs_f64()
        );
    }
    Ok(leaves)
}

fn read_peer(
    work: &Path,
    plan: &WhirBlockPlan,
    leaf: usize,
) -> Result<(WlfmChild, WlfmProof), String> {
    let transfer: LeafTransfer =
        rkyv::from_bytes::<_, rkyv::rancor::Error>(&read(&work.join(format!("leaf-{leaf}")))?)
            .map_err(|e| e.to_string())?;
    let artifacts = wlfm::closing_artifacts_from_shape(
        transfer.lfm_chunks,
        transfer.b3l,
        level_rate(),
        levers_bound(DEFAULT_BLOCK_LAST, ChainKind::FixedClosing, 1, false),
        level_rounds(plan),
        transfer.roots,
    )?;
    if artifacts.program_id != transfer.program_id {
        return Err(format!(
            "card 1 leaf {leaf} artifacts disagree with its program ID"
        ));
    }
    Ok((
        WlfmChild {
            artifacts,
            num_public_words: plan.child_layout().total(),
            cap_mux: plan.cap_mux(),
        },
        transfer.proof,
    ))
}

fn prove_partial(
    plan: &WhirBlockPlan,
    base: &crate::block_whir::BlockWhirProof,
    leaf: usize,
    program: &LfmProgram,
    prepare: impl FnOnce() -> Result<WlfmPrebuild, String>,
) -> Result<(WlfmChild, WlfmProof), String> {
    let start = Instant::now();
    let arena = block_leaf_arena(plan, base, leaf)?;
    let arena_secs = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let pre = prepare()?;
    let prep_secs = start.elapsed().as_secs_f64();
    let reserved = gpu::ledger_reserved();
    gpu::reset_reserved_window();
    let start = Instant::now();
    let build = commit_level_staged(pre, 1, Clock::default())?;
    let commit_secs = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let filled = wlfm::execute_and_fill(program, &arena, build.artifacts.hasher)?;
    let execute_fill_secs = start.elapsed().as_secs_f64();
    let prove_start = stark::prove_split::epoch_secs();
    let start = Instant::now();
    let proof = wlfm::prove_wlfm_traces_as(&build, filled, true, WlfmProving::Streamed)?;
    let prove_secs = start.elapsed().as_secs_f64();
    println!(
        "GIANT PROOF leaf={leaf} arena={arena_secs:.3} prepare={prep_secs:.3} commit={commit_secs:.3} execute_fill={execute_fill_secs:.3} prove={prove_secs:.3} prove_start={prove_start:.6} prove_end={:.6} publics={} reserved={reserved} peak_reserved={} budget={}",
        stark::prove_split::epoch_secs(),
        proof.public_words.len(),
        gpu::reserved_window_peak(),
        gpu::reserve_budget(),
    );
    Ok((leaf_child(plan, &build), proof))
}
