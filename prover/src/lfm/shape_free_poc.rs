//! Box harness for specification-only enrollment and one-card proving.

use std::{path::Path, time::Instant};

use multilinear::whir_commit::Commitment;

use super::*;
use crate::lfm::{
    b3l_tables::B3lShape,
    builder::{Bit, Felt, LfmBuilder},
    per_table_aggregator::LegCells,
    route2_fixed::LoadedFixedKey,
    route2_key_build::build_entry_with_chain,
    route2_key_catalog::{FixedCatalog, authenticate_entry},
    wlfm::closing_artifacts_from_shape,
    wlfm_leg::emit_wlfm_leg,
};
use crate::tables::types::FE;

const REQUEST: ProofCompression = ProofCompression::Five;
const KIND: ChainKind = ChainKind::FixedClosingHost;
const JOIN_FAMILIES: [&[usize]; 2] = [JOIN5, JOIN7];
const SELECT_LEVEL: usize = 2;

#[derive(Clone, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct ClosingRecord {
    id: Commitment,
    roots: Vec<Commitment>,
    chunks: Vec<Vec<usize>>,
    lean: B3lShape,
}

impl ClosingRecord {
    fn of(artifacts: &WlfmArtifacts) -> Self {
        let entry = leg_entry_of(artifacts);
        Self {
            id: entry.id,
            roots: entry.roots,
            chunks: artifacts.lfm_chunks.clone(),
            lean: artifacts.b3l.clone(),
        }
    }

    fn child(&self, plan: &WhirBlockPlan, index: usize, words: usize) -> Result<WlfmChild, String> {
        let artifacts = closing_artifacts_from_shape(
            self.chunks.clone(),
            self.lean.clone(),
            level_rate(),
            levers_bound(REQUEST.last(), KIND, index, false),
            level_rounds(plan),
            self.roots.clone(),
        )?;
        self.check(&artifacts)?;
        Ok(WlfmChild {
            artifacts,
            num_public_words: words,
            cap_mux: plan.cap_mux(),
        })
    }

    fn check(&self, artifacts: &WlfmArtifacts) -> Result<(), String> {
        let entry = leg_entry_of(artifacts);
        if self.id != entry.id || self.roots != entry.roots {
            return Err("the proving program disagrees with its family enrollment".into());
        }
        Ok(())
    }
}

#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
struct Enrollment {
    leaves: Vec<ClosingRecord>,
    joins: [ClosingRecord; 2],
    shared: Vec<ClosingRecord>,
}

fn prepare_closing(
    plan: &WhirBlockPlan,
    program: &LfmProgram,
    index: usize,
) -> Result<WlfmPrebuild, String> {
    prepare_as_level_bound(
        LevelStop::Levels(MAX_LEVELS),
        index,
        REQUEST.last(),
        KIND,
        |rate, levers| {
            prepare_level_packs_as(program, rate, levers, level_rounds(plan), false, false)
        },
    )
}

/// Select one enrolled join in a shared Closing level, before the ordinary committed wrap.
/// The unused verifier has a zero-filled witness and gated proof checks.
fn selector_program(children: &[WlfmChild; 2]) -> Result<LfmProgram, String> {
    let mut b = wlfm_leg_builder();
    let (first, second) = selector_bit(&mut b);
    let mut legs = Vec::with_capacity(2);
    for (child, active) in children.iter().zip([first, second]) {
        if child.artifacts.prep != WlfmPrep::Closing {
            return Err("the family selector requires Closing joins".into());
        }
        let arena = b.declare_arena(0);
        b.set_gate(Some(active));
        legs.push(emit_wlfm_leg(&mut b, child, arena)?);
        b.set_gate(None);
    }
    publish_selected(&mut b, second, &legs)?;
    finish_program(b).map(|program| program.with_lean_tail(chain_lean_tail(KIND, SELECT_LEVEL)))
}

/// The selector's hinted bit, asserted boolean: `(1 - second, second)`, the two arms' gates.
pub(super) fn selector_bit(b: &mut LfmBuilder) -> (Felt, Felt) {
    let selector = b.declare_arena(1);
    let second = b.hint_felt(selector, 0);
    let square = b.mul(second, second);
    b.assert_eq(square, second);
    let one = b.felt_const(FE::one());
    let first = b.sub(one, second);
    (first, second)
}

/// Publish the active join's words: the first join's at `second = 0`, the second's at 1.
pub(super) fn publish_selected(
    b: &mut LfmBuilder,
    second: Felt,
    legs: &[LegCells],
) -> Result<(), String> {
    if legs.len() != 2 || legs[0].publics.len() != legs[1].publics.len() {
        return Err("the two joins disagree about their public layout".into());
    }
    for (left, right) in legs[0].publics.iter().zip(&legs[1].publics) {
        let left = b.pack_word(left.lanes[..].try_into().map_err(|_| "bad join word")?);
        let right = b.pack_word(right.lanes[..].try_into().map_err(|_| "bad join word")?);
        let (word, _) = b.select(Bit(second.addr()), left, right);
        b.public(word);
    }
    Ok(())
}

fn emit_leaf(plan: &WhirBlockPlan, id: usize) -> Result<(LfmProgram, Vec<u32>), String> {
    let spec = run_spec(id);
    plan.ceiling_run_program(spec.kind, &spec.slots())
}

fn enroll(elf: &[u8], format: &BlockFormat, out: &Path) -> Result<(), String> {
    let begun = Instant::now();
    let statement = template(elf, format)?;
    let mut enrollment = None;
    let (key, chain) = build_entry_with_chain(
        elf,
        format,
        &statement,
        None,
        true,
        true,
        &[],
        0,
        b"E2 SOLO CEILING FAMILY",
        || {
            eprintln!("E2 KEY TEMPLATE passed admission");
            let (chain, records) = enroll_chain(elf, format)?;
            enrollment = Some(records);
            Ok(chain)
        },
    )?;
    let key = key.to_bytes();
    let catalog = FixedCatalog::build(&[key.clone()])?;
    LoadedFixedKey::load_resident_committed(
        authenticate_entry(&catalog.root, &key, &catalog.paths[0])?,
        elf,
    )?;
    std::fs::write(out.join("family.entry"), key).map_err(|e| e.to_string())?;
    std::fs::write(out.join("family.root"), catalog.root).map_err(|e| e.to_string())?;
    std::fs::write(out.join("family.path"), &catalog.paths[0]).map_err(|e| e.to_string())?;
    let enrollment = enrollment.ok_or("missing family commitment records")?;
    let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&enrollment).map_err(|e| e.to_string())?;
    std::fs::write(out.join("family.enrollment"), bytes).map_err(|e| e.to_string())?;
    eprintln!(
        "E2 ENROLLED secs={:.3} compression={} index={}",
        begun.elapsed().as_secs_f64(),
        chain.compression,
        chain.levels.len()
    );
    Ok(())
}

fn enroll_chain(elf: &[u8], format: &BlockFormat) -> Result<(FixedChain, Enrollment), String> {
    let plan = ceiling_plan(elf, format)?;
    let words = plan.child_layout().total() + 1;
    let mut leaves = Vec::with_capacity(FAMILY.len() + 1);
    let mut children = Vec::with_capacity(FAMILY.len() + 1);
    for id in 0..=FAMILY.len() {
        let start = Instant::now();
        let (program, marks) = emit_leaf(&plan, id)?;
        let shape = super::super::giant_leaf_poc::shape(&plan, &program, KIND)?;
        let rows: usize = shape.tables.iter().map(|t| t.padded).sum();
        eprintln!(
            "E2 LEAF SHAPE id={id} {:?} rows={rows} arena={marks:?}",
            run_spec(id)
        );
        let built = prepare_closing(&plan, &program, 1)?.commit(StackPlace::Host)?;
        leaves.push(ClosingRecord::of(&built.artifacts));
        children.push(WlfmChild {
            artifacts: built.artifacts.without_columns(),
            num_public_words: words,
            cap_mux: plan.cap_mux(),
        });
        eprintln!(
            "E2 LEAF ENROLL id={id} secs={:.3} id={:02x?}",
            start.elapsed().as_secs_f64(),
            leaves[id].id
        );
    }
    let catalog = ChildCatalog::new(children);
    eprintln!("E2 CHILD ROOT {:02x?}", catalog.tree.root());
    let mut joins = Vec::with_capacity(JOIN_FAMILIES.len());
    for ids in JOIN_FAMILIES {
        let start = Instant::now();
        let program = catalog.join_program(plan.child_layout(), ids)?;
        let shape = super::super::giant_leaf_poc::shape(&plan, &program, KIND)?;
        let rows: usize = shape.tables.iter().map(|t| t.padded).sum();
        eprintln!("E2 JOIN SHAPE children={} rows={rows}", ids.len());
        let built = prepare_closing(&plan, &program, 1)?.commit(StackPlace::Host)?;
        joins.push(ClosingRecord::of(&built.artifacts));
        eprintln!(
            "E2 JOIN ENROLL children={} secs={:.3}",
            ids.len(),
            start.elapsed().as_secs_f64()
        );
    }
    let joins: [ClosingRecord; 2] = joins.try_into().map_err(|_| "expected two family joins")?;
    let words = plan.top_layout().total();
    let children = [
        joins[0].child(&plan, 1, words)?,
        joins[1].child(&plan, 1, words)?,
    ];
    let program = selector_program(&children)?;
    let mut built = prepare_closing(&plan, &program, SELECT_LEVEL)?.commit(StackPlace::Host)?;
    let mut shared = vec![ClosingRecord::of(&built.artifacts)];
    drop(program);
    for index in SELECT_LEVEL + 1..=MAX_LEVELS {
        let child = child_of_build(&plan, &built, index - 1);
        let (program, _) = next_program(&child, index, false)?;
        drop(built);
        built = giant_leaf::prepare(&plan, &program, index, REQUEST)?.commit(StackPlace::Host)?;
        shared.push(ClosingRecord::of(&built.artifacts));
        if built.artifacts.prep != WlfmPrep::ClosingHost {
            continue;
        }
        let compression = chain_compression(REQUEST, &built.artifacts);
        let levels = std::iter::once(&joins[0])
            .chain(&shared)
            .map(|r| (r.id, r.roots.clone()))
            .collect();
        let chain = FixedChain {
            compression,
            plan,
            levels,
            last: built.artifacts,
            prev: Some(child.artifacts),
        };
        let enrollment = Enrollment {
            leaves,
            joins,
            shared,
        };
        return Ok((chain, enrollment));
    }
    Err("the shared final did not fit the c5 wrap guard".into())
}

#[cfg(feature = "cuda")]
use crate::lfm::wlfm::CompactClosingPrebuild;

#[cfg(feature = "cuda")]
struct CachedClosing {
    program: LfmProgram,
    prebuild: CompactClosingPrebuild,
    shape: crate::lfm::wlfm::WlfmShape,
}

#[cfg(feature = "cuda")]
impl CachedClosing {
    fn new(ceiling: &WhirBlockPlan, program: LfmProgram) -> Result<Self, String> {
        let shape = super::super::giant_leaf_poc::shape(ceiling, &program, KIND)?;
        let prebuild = CompactClosingPrebuild::new(prepare_closing(ceiling, &program, 1)?)?;
        Ok(Self {
            program,
            prebuild,
            shape,
        })
    }

    fn screen(&self, name: &str, budget: u64) -> Result<usize, String> {
        use super::super::giant_leaf_poc::{ROW_LIMIT, price};
        let cost = price(&self.shape, budget)?;
        if cost.rows > ROW_LIMIT || cost.peak > budget {
            return Err(format!(
                "{name} exceeds the row or card gate: {cost:?}, budget {budget}"
            ));
        }
        Ok(cost.rows)
    }
}

#[cfg(feature = "cuda")]
struct FamilyProver {
    ceiling: WhirBlockPlan,
    enrollment: Enrollment,
    catalog: ChildCatalog,
    ids: &'static [usize],
    leaves: Vec<Option<(CachedClosing, Vec<u32>)>>,
    join: CachedClosing,
    upper: Vec<(LfmProgram, CompactClosingPrebuild)>,
}

#[cfg(feature = "cuda")]
impl FamilyProver {
    fn new(elf: &[u8], format: &BlockFormat, work: &Path, branch: usize) -> Result<Self, String> {
        let ids = *JOIN_FAMILIES
            .get(branch)
            .ok_or("unknown family join layout")?;
        let started = Instant::now();
        let bytes = std::fs::read(work.join("family.enrollment")).map_err(|e| e.to_string())?;
        let enrollment = rkyv::from_bytes::<Enrollment, rkyv::rancor::Error>(&bytes)
            .map_err(|e| e.to_string())?;
        if enrollment.leaves.len() != FAMILY.len() + 1 || enrollment.shared.is_empty() {
            return Err("unexpected ceiling family enrollment".into());
        }
        let ceiling = ceiling_plan(elf, format)?;
        let words = ceiling.child_layout().total() + 1;
        let children = enrollment
            .leaves
            .iter()
            .map(|entry| entry.child(&ceiling, 1, words))
            .collect::<Result<Vec<_>, _>>()?;
        let catalog = ChildCatalog::new(children);
        // A worker keeps one complete layout resident. Putting both layouts' wide columns
        // and host packs on one worker would compete with its live base and leaf witnesses.
        let mut leaves: Vec<_> = (0..enrollment.leaves.len()).map(|_| None).collect();
        for &id in ids {
            let (program, marks) = emit_leaf(&ceiling, id)?;
            leaves[id] = Some((CachedClosing::new(&ceiling, program)?, marks));
            let _ = crate::alloc_purge::purge_now();
        }
        let program = catalog.join_program(ceiling.child_layout(), ids)?;
        let join = CachedClosing::new(&ceiling, program)?;
        let words = ceiling.top_layout().total();
        let children = [
            enrollment.joins[0].child(&ceiling, 1, words)?,
            enrollment.joins[1].child(&ceiling, 1, words)?,
        ];
        let program = selector_program(&children)?;
        let pre = prepare_closing(&ceiling, &program, SELECT_LEVEL)?;
        let mut upper = vec![(program, CompactClosingPrebuild::new(pre)?)];
        for (pos, record) in enrollment
            .shared
            .iter()
            .enumerate()
            .take(enrollment.shared.len() - 1)
        {
            let index = SELECT_LEVEL + pos + 1;
            let child = record.child(&ceiling, index - 1, words)?;
            let (program, _) = next_program(&child, index, false)?;
            let pre = giant_leaf::prepare(&ceiling, &program, index, REQUEST)?;
            upper.push((program, CompactClosingPrebuild::new(pre)?));
        }
        let _ = crate::alloc_purge::purge_now();
        let live = crate::alloc_purge::stats().map(|stats| stats.allocated);
        eprintln!(
            "E2 CACHE leaves={} joins=1 upper={} live_bytes={live:?} secs={:.3}",
            ids.len(),
            upper.len(),
            started.elapsed().as_secs_f64()
        );
        Ok(Self {
            ceiling,
            enrollment,
            catalog,
            ids,
            leaves,
            join,
            upper,
        })
    }

    fn leaf(&self, id: usize) -> Result<&(CachedClosing, Vec<u32>), String> {
        self.leaves
            .get(id)
            .and_then(Option::as_ref)
            .ok_or_else(|| format!("leaf {id} is outside the resident join layout"))
    }
}

#[cfg(feature = "cuda")]
fn prove(
    family: &FamilyProver,
    elf: &[u8],
    work: &Path,
    block: &str,
    input: &[u8],
) -> Result<(), String> {
    use super::super::giant_leaf_poc::Fallbacks;
    use crate::lfm::{
        last_level,
        levels_file::BlockLevelsFile,
        route2_ceiling::{absent_words, ceiling_front},
        whir_block::{block_leaf_groups, check_commit_answers},
        wlfm::execute_and_fill,
        word::base_word,
    };
    use multilinear::gpu;
    use std::sync::OnceLock;

    let (format, options, block_options) = default_block_base()?;
    let FamilyProver {
        ceiling,
        enrollment,
        catalog,
        join,
        upper,
        ..
    } = family;
    let started = Instant::now();
    let roots = OnceLock::new();
    let (base, _) = crate::block_whir::prove_block_whir_local_observed_groups(
        elf,
        input,
        &options,
        &format,
        &block_options,
        &|_, prepared| assert!(roots.set(prepared.to_vec()).is_ok()),
        &|_| {},
    )
    .map_err(|e| e.to_string())?;
    let roots = roots.into_inner().ok_or("base prepared roots missing")?;
    let statement = base.statement().to_owned();
    let mut plan = fixed_level_plan(
        elf.into(),
        &options,
        &format,
        base.statement(),
        &roots,
        FixedRequest::Require,
    )?;
    let native = plan
        .r2_classes()
        .ok_or("this statement has no admitted route-2 classes")?;
    let ids = pack(native)?;
    if ids != family.ids {
        return Err("the admitted statement requires another resident join layout".into());
    }
    let branch = usize::from(ids == JOIN7);
    if ceiling.r2_profile() != plan.r2_profile() {
        return Err(format!(
            "family profile {:?} cannot verify {:?}",
            ceiling.r2_profile(),
            plan.r2_profile()
        ));
    }
    check_commit_answers(&plan, &base)?;
    let (host, placement) = plan.ceiling_host(&classes(), None)?;
    let front = ceiling_front(
        ceiling,
        &plan,
        &base.proof.roots,
        &plan.r2_front_answers(&base.commit_ood)?,
        &placement,
        &host.arena,
    )?;
    let all_groups = block_leaf_groups(&plan, &base, 0)?;
    let mut groups: Vec<_> = all_groups.into_iter().map(Some).collect();
    drop(base);
    plan.set_ceiling_descriptor(&classes())?;
    let _ = crate::alloc_purge::purge_now();
    let card = card_settle("shape-free one-card entry").ok_or("a CUDA device is required")?;
    let _budget = BudgetRelease;
    let budget = take_levels_budget(Some(card.total))?;
    eprintln!(
        "E2 BASE block={block} secs={:.3} leaf_count={}",
        started.elapsed().as_secs_f64(),
        ids.len()
    );
    let mut leaves = Vec::with_capacity(ids.len());
    for &id in ids {
        let start = Instant::now();
        let (cached, marks) = family.leaf(id)?;
        let rows = cached.screen(&format!("family leaf {id}"), budget)?;
        let mut arena = front.clone();
        for (i, slot) in run_spec(id).slots().into_iter().enumerate() {
            let words = match placement.group_at[slot] {
                Some(g) => groups[g]
                    .take()
                    .ok_or("a group appeared in two family leaves")?,
                None => absent_words(marks, i),
            };
            if words.len() != (marks[i + 1] - marks[i]) as usize {
                return Err(format!(
                    "family leaf {id} slot {slot} has different group arena geometry"
                ));
            }
            arena.extend(words);
        }
        let fallbacks = Fallbacks::read();
        gpu::reset_reserved_window();
        let built = commit_level_staged(cached.prebuild.for_proof()?, 1, Clock::default())?;
        enrollment.leaves[id].check(&built.artifacts)?;
        let filled = execute_and_fill(&cached.program, &[arena], built.artifacts.hasher)?;
        let proof = prove_wlfm_traces_as(&built, filled, true, WlfmProving::Streamed)?;
        if fallbacks.report(&format!("family leaf {id}")) {
            return Err(format!("family leaf {id} used a host fallback"));
        }
        leaves.push((catalog.children[id].clone(), proof));
        eprintln!(
            "E2 LEAF PROVE block={block} id={id} rows={rows} peak={} secs={:.3}",
            gpu::reserved_window_peak(),
            start.elapsed().as_secs_f64()
        );
        drop(built);
        card_settle("shape-free one-card leaf handoff");
    }
    if groups.iter().any(Option::is_some) {
        return Err("the family packer left base groups unconsumed".into());
    }
    let rows = join.screen("family join", budget)?;
    let arenas = catalog.join_arenas(ids, &leaves)?;
    drop(leaves);
    let mut built = commit_level_staged(join.prebuild.for_proof()?, 1, Clock::default())?;
    enrollment.joins[branch].check(&built.artifacts)?;
    let filled = execute_and_fill(&join.program, &arenas, built.artifacts.hasher)?;
    drop(arenas);
    let mut proof = prove_wlfm_traces_as(&built, filled, true, WlfmProving::Streamed)?;
    eprintln!(
        "E2 JOIN PROVE block={block} rows={rows} elapsed={:.3}",
        started.elapsed().as_secs_f64()
    );
    let active = child_of_build(ceiling, &built, 1);
    let mut active_words = Some(wlfm_leg_arena(&active, &proof)?);
    drop(built);
    let (program, pre) = &upper[0];
    let mut arenas = vec![vec![base_word(FE::from(branch as u64))]];
    for arm in 0..2 {
        arenas.push(if arm == branch {
            active_words
                .take()
                .ok_or("family selector witness missing")?
        } else {
            vec![base_word(FE::zero()); program.arena_schema.lens[arm + 1] as usize]
        });
    }
    built = commit_level_staged(pre.for_proof()?, SELECT_LEVEL, Clock::default())?;
    enrollment.shared[0].check(&built.artifacts)?;
    let filled = execute_and_fill(program, &arenas, built.artifacts.hasher)?;
    drop(arenas);
    proof = prove_wlfm_traces_as(&built, filled, true, WlfmProving::Streamed)?;
    for (pos, record) in enrollment.shared.iter().enumerate().skip(1) {
        let index = SELECT_LEVEL + pos;
        let child = child_of_build(ceiling, &built, index - 1);
        let arenas = [wlfm_leg_arena(&child, &proof)?];
        drop(built);
        let (program, pre) = &upper[pos];
        let pre = pre.for_proof()?;
        built = commit_level_staged(pre, index, Clock::default())?;
        record.check(&built.artifacts)?;
        let last_budget = LastLevelBudget::raise(built.artifacts.prep);
        let filled = execute_and_fill(program, &arenas, built.artifacts.hasher)?;
        proof = prove_wlfm_traces_as(&built, filled, true, WlfmProving::Streamed)?;
        drop(last_budget);
        eprintln!(
            "E2 WRAP block={block} index={index} elapsed={:.3}",
            started.elapsed().as_secs_f64()
        );
    }
    if built.artifacts.prep != WlfmPrep::ClosingHost {
        return Err("the family proof did not reach its committed final".into());
    }
    let compression = chain_compression(REQUEST, &built.artifacts);
    let body = last_level::encode_wrap(&plan, &built.artifacts, &proof, &[])?;
    let file = BlockLevelsFile {
        statement,
        last_level: last_level::fixed_file_with_final(compression, &body, true)?,
    };
    let bytes = file.to_fixed_published_bytes(compression)?;
    std::fs::write(work.join(format!("{block}.proof")), &bytes).map_err(|e| e.to_string())?;
    eprintln!(
        "E2 PROVED block={block} compression={compression} bytes={} secs={:.3}",
        bytes.len(),
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

fn verify(elf: &[u8], work: &Path) -> Result<(), String> {
    let get = |file: &str| std::fs::read(work.join(file)).map_err(|e| format!("{file}: {e}"));
    let key = get("family.entry")?;
    let root = get("family.root")?
        .try_into()
        .map_err(|_| "bad root width")?;
    let path = get("family.path")?;
    let start = Instant::now();
    let verifier =
        LoadedFixedKey::load_resident_committed(authenticate_entry(&root, &key, &path)?, elf)?;
    eprintln!("E2 RESIDENT LOAD secs={:.3}", start.elapsed().as_secs_f64());
    let blocks = ["25481021", "26617684"];
    let proofs = blocks.map(|block| get(&format!("{block}.proof")));
    let [normal, giant] = proofs;
    let proofs = [normal?, giant?];
    for sample in 0..=5 {
        for (block, proof) in blocks.iter().zip(&proofs) {
            let start = Instant::now();
            verifier.verify(proof, None)?;
            eprintln!(
                "E2 VERIFY block={block} sample={sample} bytes={} ms={:.3}",
                proof.len(),
                start.elapsed().as_secs_f64() * 1000.0
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "Oklahoma E2 enrollment and one-card replay"]
fn shape_free_box() -> Result<(), String> {
    let var = |name: &str| std::env::var(name).map_err(|e| format!("{name}: {e}"));
    let elf = std::fs::read(var("SHAPE_FREE_ELF")?).map_err(|e| e.to_string())?;
    let work = var("SHAPE_FREE_WORK")?;
    let work = Path::new(&work);
    let (format, _, _) = default_block_base()?;
    match var("SHAPE_FREE_ACTION")?.as_str() {
        "enroll" => enroll(&elf, &format, work),
        "verify" => verify(&elf, work),
        #[cfg(feature = "cuda")]
        "prove" | "prove-resident" => {
            let repeats = if var("SHAPE_FREE_ACTION")? == "prove" {
                1
            } else {
                2
            };
            let block = var("SHAPE_FREE_BLOCK")?;
            let branch = match block.as_str() {
                "25481021" => 0,
                "26617684" => 1,
                _ => return Err("the E2 run requires one of the two control blocks".into()),
            };
            let input_path = var("SHAPE_FREE_INPUT")?;
            let family = FamilyProver::new(&elf, &format, work, branch)?;
            let _ = crate::alloc_purge::purge_now();
            for sample in 0..repeats {
                let started = Instant::now();
                let input = std::fs::read(&input_path).map_err(|e| e.to_string())?;
                prove(&family, &elf, work, &block, &input)?;
                eprintln!(
                    "E2 REQUEST block={block} sample={sample} wall={:.3}",
                    started.elapsed().as_secs_f64()
                );
            }
            Ok(())
        }
        mode => Err(format!("unknown E2 action {mode}")),
    }
}
