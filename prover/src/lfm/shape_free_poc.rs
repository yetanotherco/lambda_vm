//! Box harness for specification-only enrollment and one-card proving.

use std::{path::Path, time::Instant};

use multilinear::whir_commit::Commitment;

use super::*;
use crate::lfm::{
    b3l_tables::B3lShape,
    builder::Bit,
    route2_fixed::LoadedFixedKey,
    route2_key_build::build_entry_with_chain,
    route2_key_catalog::{FixedCatalog, authenticate_entry},
    wlfm::closing_artifacts_from_shape,
    wlfm_leg::emit_wlfm_leg,
};
use crate::tables::types::FE;

/// The final asked for: compression 5 in the 160-bit build, compression 4 in the 128-bit one.
const REQUEST: ProofCompression = if cfg!(feature = "blake2b-320") {
    ProofCompression::Five
} else {
    ProofCompression::Four
};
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
    let selector = b.declare_arena(1);
    let second = b.hint_felt(selector, 0);
    let square = b.mul(second, second);
    b.assert_eq(square, second);
    let one = b.felt_const(FE::one());
    let first = b.sub(one, second);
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
    if legs[0].publics.len() != legs[1].publics.len() {
        return Err("the two joins disagree about their public layout".into());
    }
    for (left, right) in legs[0].publics.iter().zip(&legs[1].publics) {
        let left = b.pack_word(left.lanes[..].try_into().map_err(|_| "bad join word")?);
        let right = b.pack_word(right.lanes[..].try_into().map_err(|_| "bad join word")?);
        let (word, _) = b.select(Bit(second.addr()), left, right);
        b.public(word);
    }
    finish_program(b).map(|program| program.with_lean_tail(chain_lean_tail(KIND, SELECT_LEVEL)))
}

fn emit_leaf(plan: &WhirBlockPlan, id: usize) -> Result<(LfmProgram, Vec<u32>), String> {
    let spec = run_spec(id);
    plan.ceiling_run_program(spec.kind, &spec.slots())
}

type EnrollChain = fn(&[u8], &BlockFormat) -> Result<(FixedChain, Enrollment), String>;

fn enroll(
    elf: &[u8],
    format: &BlockFormat,
    out: &Path,
    label: &[u8],
    enroll_chain: EnrollChain,
) -> Result<(), String> {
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
        label,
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
    spec: fn(usize) -> RunSpec,
    pack: fn(&str) -> Result<&'static [usize], String>,
    /// Whether the level above the join selects one of two joins.
    selector: bool,
    leaves: Vec<Option<(CachedClosing, Vec<u32>)>>,
    join: CachedClosing,
    upper: Vec<(LfmProgram, CompactClosingPrebuild)>,
    /// Run on the join's children before it proves, when set (an untimed request).
    probe: Option<JoinProbe>,
}

#[cfg(feature = "cuda")]
type JoinProbe =
    fn(&LfmProgram, &ChildCatalog, &[usize], &[(WlfmChild, WlfmProof)]) -> Result<(), String>;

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
            spec: run_spec,
            pack,
            selector: true,
            leaves,
            join,
            upper,
            probe: None,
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
mod stream {
    use std::sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, Ordering},
        mpsc,
    };

    use crate::{
        block_whir::BlockWhirProof,
        lfm::{
            proof::LfmFilled,
            route2_ceiling::{Placement, absent_words, ceiling_front},
            whir_block::{R2V5Host, block_local_argues, check_commit_answers, group_arena_words},
            word::LfmWord,
        },
    };

    use super::*;

    pub(super) enum Words {
        Front(Arc<Vec<LfmWord>>),
        Body(Vec<LfmWord>),
    }

    impl AsRef<[LfmWord]> for Words {
        fn as_ref(&self) -> &[LfmWord] {
            match self {
                Self::Front(words) => words.as_slice(),
                Self::Body(words) => words,
            }
        }
    }

    type Piece = (usize, Words);
    pub(super) type Receiver = mpsc::Receiver<Piece>;

    struct RoutedBase {
        plan: WhirBlockPlan,
        host: R2V5Host,
        placement: Placement,
        ids: &'static [usize],
        destinations: Vec<(usize, usize)>,
        seen: Vec<AtomicBool>,
    }

    impl RoutedBase {
        fn new(
            family: &FamilyProver,
            plan: WhirBlockPlan,
            senders: &[mpsc::Sender<Piece>],
        ) -> Result<Self, String> {
            let native = plan
                .r2_classes()
                .ok_or("this statement has no admitted route-2 classes")?;
            let ids = (family.pack)(native)?;
            if ids != family.ids {
                return Err("the admitted statement requires another resident join layout".into());
            }
            if family.ceiling.r2_profile() != plan.r2_profile() {
                return Err(format!(
                    "family profile {:?} cannot verify {:?}",
                    family.ceiling.r2_profile(),
                    plan.r2_profile()
                ));
            }
            let (host, placement) = plan.ceiling_host(&classes(), None)?;
            let mut destinations = vec![None; plan.num_groups()];
            for &id in ids {
                let (_, marks) = family.leaf(id)?;
                for (piece, slot) in (family.spec)(id).slots().into_iter().enumerate() {
                    let index = piece + 1;
                    if let Some(g) = placement.group_at[slot] {
                        if destinations[g].replace((id, index)).is_some() {
                            return Err("a group appeared in two family leaves".into());
                        }
                    } else {
                        senders[id]
                            .send((index, Words::Body(absent_words(marks, piece))))
                            .map_err(|_| "a leaf stopped taking absent pieces")?;
                    }
                }
            }
            let destinations = destinations
                .into_iter()
                .collect::<Option<Vec<_>>>()
                .ok_or("the family packer left base groups unconsumed")?;
            let seen = (0..destinations.len())
                .map(|_| AtomicBool::new(false))
                .collect();
            Ok(Self {
                plan,
                host,
                placement,
                ids,
                destinations,
                seen,
            })
        }
    }

    pub(super) fn fill(
        family: &FamilyProver,
        id: usize,
        pieces: Receiver,
        started: Instant,
    ) -> Result<LfmFilled, String> {
        let (entry, marks) = family.leaf(id)?;
        let (filled, times) = stream_level_over_arenas(
            &entry.program,
            arena_pieces_from_marks(marks)?,
            entry.prebuild.hasher(),
            pieces.into_iter().map(Ok),
            started,
            StreamOpts {
                fill_parts: fill_parts(),
                in_order: waves_in_order(),
            },
            |_| {},
        )?;
        eprintln!(
            "E2 LEAF FILLED id={id} first={:.3} last={:.3} execute={:.3} fill={:.3}",
            times.first, times.last, times.executed, times.fill
        );
        Ok(filled)
    }

    /// A base another prover made: its proof and its prepared stacks' roots.
    pub(super) struct SavedBase {
        pub(super) proof: BlockWhirProof,
        pub(super) roots: Vec<crate::block_whir::PreparedRoots>,
    }

    impl SavedBase {
        pub(super) fn read(path: &Path) -> Result<BlockWhirProof, String> {
            let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
            rkyv::from_bytes::<BlockWhirProof, rkyv::rancor::Error>(&bytes)
                .map_err(|e| format!("the saved base: {e}"))
        }

        /// The prepared stacks' roots, derived here: its prover holds them and would send them.
        pub(super) fn roots_of(
            proof: &BlockWhirProof,
            elf: &[u8],
        ) -> Result<Vec<crate::block_whir::PreparedRoots>, String> {
            let (format, options, _) = default_block_base()?;
            let plan = level_plan_with(
                elf.into(),
                &options,
                &format,
                proof.statement(),
                PreparedRootsFrom::KeyBuild,
                None,
                false,
            )?;
            Ok(plan.prepared_roots())
        }

        /// Hands the statement and every group on, as the prover that made them would.
        fn replay(
            &self,
            on_statement: crate::block_whir::StatementObserver<'_>,
            on_group: crate::block_whir::GroupObserver<'_>,
        ) -> Result<BlockWhirProof, String> {
            let base = &self.proof;
            let groups = base.groups.len();
            if [
                base.proof.columns.len(),
                base.argues.len(),
                base.local.len(),
            ] != [groups; 3]
                || base.prepared.len() != self.roots.len()
            {
                return Err("the saved base is short of a group's parts".into());
            }
            on_statement(base.statement(), &self.roots);
            let open = |g: usize| {
                on_group(stark::multilinear_block::GroupOpened {
                    group: g,
                    roots: &base.proof.roots,
                    commit_ood: &base.commit_ood,
                    argue: base.argues.get(g),
                    local: base.local.get(g),
                    tables: &[],
                    opening: &base.proof.columns[g],
                    prepared: self
                        .roots
                        .iter()
                        .position(|(group, _)| *group == g)
                        .map(|at| &base.prepared[at]),
                    claim_points: &[],
                    claim_values: &[],
                });
            };
            let next = std::sync::atomic::AtomicUsize::new(0);
            std::thread::scope(|scope| {
                for _ in 0..4 {
                    scope.spawn(|| {
                        loop {
                            let g = next.fetch_add(1, Ordering::Relaxed);
                            if g >= groups {
                                break;
                            }
                            open(g);
                        }
                    });
                }
            });
            Ok(base.clone())
        }
    }

    /// Where the leaves' base comes from: proved here from the block's input, or saved.
    #[derive(Clone, Copy)]
    pub(super) enum BaseFrom<'a> {
        Input(&'a [u8]),
        Saved(&'a SavedBase),
    }

    pub(super) struct StreamedBase {
        pub(super) proof: BlockWhirProof,
        pub(super) plan: WhirBlockPlan,
        pub(super) ids: &'static [usize],
        pub(super) first: LfmFilled,
        pub(super) receivers: Vec<Option<Receiver>>,
    }

    pub(super) fn collect(
        family: &FamilyProver,
        elf: &[u8],
        from: BaseFrom<'_>,
        started: Instant,
    ) -> Result<StreamedBase, String> {
        let (format, options, block_options) = default_block_base()?;
        let (senders, mut receivers): (Vec<_>, Vec<_>) = (0..family.leaves.len())
            .map(|_| {
                let (tx, rx) = mpsc::channel();
                (tx, Some(rx))
            })
            .unzip();
        let routed = OnceLock::<Result<RoutedBase, String>>::new();
        let front = OnceLock::new();
        let failure = OnceLock::new();
        let (base, first, receivers) = std::thread::scope(|scope| -> Result<_, String> {
            let (selected, ready) = mpsc::channel::<usize>();
            let worker = scope.spawn(move || {
                let id = ready
                    .recv()
                    .map_err(|_| "base admission did not select a leaf")?;
                let pieces = receivers[id]
                    .take()
                    .ok_or("the first leaf has no witness queue")?;
                let first = fill(family, id, pieces, started)?;
                Ok::<_, String>((first, receivers))
            });
            let on_statement =
                |statement: crate::block_whir::BlockStatement<'_>,
                 roots: &[crate::block_whir::PreparedRoots]| {
                    let result = fixed_level_plan(
                        elf.into(),
                        &options,
                        &format,
                        statement,
                        roots,
                        FixedRequest::Require,
                    )
                    .and_then(|plan| RoutedBase::new(family, plan, &senders));
                    let first = result.as_ref().ok().map(|route| route.ids[0]);
                    assert!(routed.set(result).is_ok());
                    if let Some(id) = first
                        && selected.send(id).is_err()
                    {
                        let _ =
                            failure.set("the first leaf stopped waiting for admission".to_owned());
                    }
                };
            let on_group = |opened: stark::multilinear_block::GroupOpened<'_, _, _>| {
                let land = || -> Result<(), String> {
                    let route = routed
                        .get()
                        .ok_or("a base group opened before its statement")?
                        .as_ref()
                        .map_err(String::clone)?;
                    front
                        .get_or_init(|| -> Result<(), String> {
                            let words = Arc::new(ceiling_front(
                                &family.ceiling,
                                &route.plan,
                                opened.roots,
                                &route.plan.r2_front_answers(opened.commit_ood)?,
                                &route.placement,
                                &route.host.arena,
                            )?);
                            for &id in route.ids {
                                senders[id]
                                    .send((0, Words::Front(Arc::clone(&words))))
                                    .map_err(|_| "a leaf stopped taking its front")?;
                            }
                            Ok(())
                        })
                        .as_ref()
                        .map_err(String::clone)?;
                    let g = opened.group;
                    let &(leaf, piece) =
                        route.destinations.get(g).ok_or("unexpected base group")?;
                    if route.seen[g].swap(true, Ordering::Relaxed) {
                        return Err("base opened a group twice".into());
                    }
                    let words = group_arena_words(
                        &route.plan,
                        g,
                        opened.argue,
                        opened.local,
                        opened.opening,
                        opened.prepared,
                    )?;
                    senders[leaf]
                        .send((piece, Words::Body(words)))
                        .map_err(|_| "a leaf stopped taking its base groups".into())
                };
                if let Err(error) = land() {
                    let _ = failure.set(error);
                }
            };
            let base = match from {
                BaseFrom::Input(input) => {
                    crate::block_whir::prove_block_whir_local_observed_groups(
                        elf,
                        input,
                        &options,
                        &format,
                        &block_options,
                        &on_statement,
                        &on_group,
                    )
                    .map(|(base, _)| base)
                    .map_err(|e| e.to_string())
                }
                BaseFrom::Saved(saved) => saved.replay(&on_statement, &on_group),
            };
            eprintln!("E2 BASE OPENED secs={:.3}", started.elapsed().as_secs_f64());
            drop((senders, selected));
            let base = base?;
            if let Some(error) = failure.into_inner() {
                return Err(error);
            }
            if let Some(Err(error)) = routed.get() {
                return Err(error.clone());
            }
            let (first, receivers) = worker
                .join()
                .map_err(|_| "the first leaf worder panicked")??;
            Ok((base, first, receivers))
        })?;
        let RoutedBase {
            mut plan,
            host,
            ids,
            seen,
            ..
        } = routed.into_inner().ok_or("base prepared roots missing")??;
        if seen.iter().any(|seen| !seen.load(Ordering::Relaxed)) {
            return Err("the family packer missed a base group".into());
        }
        block_local_argues(&plan, &base)?;
        check_commit_answers(&plan, &base)?;
        plan.install_ceiling_descriptor(host)?;
        Ok(StreamedBase {
            proof: base,
            plan,
            ids,
            first,
            receivers,
        })
    }
}

/// Reads the process's host memory between two steps and, under `SHAPE_FREE_MEMORY_GB`, ends the
/// run with an error when the next step could pass that many GB: what is resident now plus the
/// most any leaf or join so far has added (12 GB before one was seen; `setup` steps do not count).
#[cfg(feature = "cuda")]
fn memory_gate(step: &str, setup: bool) -> Result<(), String> {
    static SEEN: std::sync::Mutex<(f64, f64)> = std::sync::Mutex::new((0.0, 0.0));
    let Ok(status) = std::fs::read_to_string("/proc/self/status") else {
        return Ok(());
    };
    let gb = |name: &str| {
        let line = status.lines().find_map(|line| line.strip_prefix(name))?;
        let kib: f64 = line.split_whitespace().next()?.parse().ok()?;
        Some(kib * 1024.0 / 1e9)
    };
    let (now, peak) = (
        gb("VmRSS:").unwrap_or_default(),
        gb("VmHWM:").unwrap_or_default(),
    );
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let (last, most) = *seen;
    let most = if last > 0.0 && !setup {
        most.max(peak - last)
    } else {
        most
    };
    *seen = (now, most);
    drop(seen);
    let _ = std::fs::write("/proc/self/clear_refs", "5");
    let next = now + if most > 0.0 { most } else { 12.0 };
    eprintln!("B2 MEMORY {step} now={now:.1} peak={peak:.1} next_at_most={next:.1}");
    match std::env::var("SHAPE_FREE_MEMORY_GB") {
        Ok(limit) => {
            let limit: f64 = limit
                .parse()
                .map_err(|e| format!("SHAPE_FREE_MEMORY_GB: {e}"))?;
            (next <= limit).then_some(()).ok_or_else(|| {
                format!("stopped at {step}: the next step could reach {next:.1} GB of {limit} GB")
            })
        }
        Err(_) => Ok(()),
    }
}

#[cfg(feature = "cuda")]
fn prove(
    family: &FamilyProver,
    elf: &[u8],
    work: &Path,
    block: &str,
    from: stream::BaseFrom<'_>,
) -> Result<(), String> {
    use super::super::giant_leaf_poc::Fallbacks;
    use crate::lfm::{
        last_level, levels_file::BlockLevelsFile, wlfm::execute_and_fill, word::base_word,
    };
    use multilinear::gpu;

    let FamilyProver {
        ceiling,
        enrollment,
        catalog,
        join,
        upper,
        ..
    } = family;
    let started = Instant::now();
    let stream::StreamedBase {
        proof: base,
        plan,
        ids,
        first: mut filled,
        mut receivers,
    } = stream::collect(family, elf, from, started)?;
    let statement = base.statement().to_owned();
    drop(base);
    memory_gate("base", true)?;
    let branch = usize::from(family.selector && ids == JOIN7);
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
    for (position, &id) in ids.iter().enumerate() {
        let start = Instant::now();
        let (cached, _) = family.leaf(id)?;
        let rows = cached.screen(&format!("family leaf {id}"), budget)?;
        let next = ids
            .get(position + 1)
            .map(|&next| {
                let pieces = receivers[next]
                    .take()
                    .ok_or("a leaf has no witness queue")?;
                Ok::<_, String>((next, pieces))
            })
            .transpose()?;
        let (proof, next_filled) = std::thread::scope(|scope| {
            let prepare = next.map(|(next, pieces)| {
                scope.spawn(move || stream::fill(family, next, pieces, started))
            });
            let fallbacks = Fallbacks::read();
            gpu::reset_reserved_window();
            let built = commit_level_staged(cached.prebuild.for_proof()?, 1, Clock::default())?;
            enrollment.leaves[id].check(&built.artifacts)?;
            let proof = prove_wlfm_traces_as(&built, filled, true, WlfmProving::Streamed)?;
            if fallbacks.report(&format!("family leaf {id}")) {
                return Err(format!("family leaf {id} used a host fallback"));
            }
            eprintln!(
                "E2 LEAF PROVE block={block} id={id} rows={rows} peak={} secs={:.3}",
                gpu::reserved_window_peak(),
                start.elapsed().as_secs_f64()
            );
            drop(built);
            card_settle("shape-free one-card leaf handoff");
            let wait = Instant::now();
            let next_filled = prepare
                .map(|task| task.join().map_err(|_| "a leaf fill panicked")?)
                .transpose()?;
            eprintln!(
                "E2 LEAF PREFETCH id={id} wait={:.3}",
                wait.elapsed().as_secs_f64()
            );
            Ok((proof, next_filled))
        })?;
        leaves.push((catalog.children[id].clone(), proof));
        memory_gate(&format!("leaf {id}"), false)?;
        match next_filled {
            Some(next) => filled = next,
            None => break,
        }
    }
    let rows = join.screen("family join", budget)?;
    if let Some(probe) = family.probe {
        probe(&join.program, catalog, ids, &leaves)?;
    }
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
    memory_gate("join", false)?;
    if family.selector {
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
    }
    let first_wrap = usize::from(family.selector);
    for (pos, record) in enrollment.shared.iter().enumerate().skip(first_wrap) {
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
        "enroll" => enroll(&elf, &format, work, b"E2 SOLO CEILING FAMILY", enroll_chain),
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
                prove(&family, &elf, work, &block, stream::BaseFrom::Input(&input))?;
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

#[path = "leaf_join_poc.rs"]
mod leaf_join;
