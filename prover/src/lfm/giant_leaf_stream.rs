//! Witness-only group streaming and one-wave host preparation for the giant PoC.

use std::sync::Mutex;

use crate::block_whir::{BlockFormat, BlockOptions, OwnedBlockStatement, PreparedRoots};
use crate::lfm::proof::LfmFilled;
use crate::lfm::whir_block::{check_commit_answers, group_arena_words, leaf_arena_under};

use super::*;

type Pieces = Vec<Vec<LfmWord>>;

#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub(super) struct PeerInput {
    pub(super) statement: OwnedBlockStatement,
    pub(super) roots: Vec<PreparedRoots>,
    pub(super) leaves: Vec<Option<Pieces>>,
}

/// The worders consume owned group shares while the base's cards keep opening.
/// The observer only queues a share. Each worder has an independent queue.
pub(super) fn collect(
    elf: &[u8],
    input: &[u8],
    options: &crate::ProofOptions,
    format: &BlockFormat,
    block_options: &BlockOptions,
    cuts: &[usize],
) -> Result<(BlockWhirProof, WhirBlockPlan, PeerInput), String> {
    let admitted: OnceLock<Result<(WhirBlockPlan, Vec<PreparedRoots>), String>> = OnceLock::new();
    let plan_ref = &admitted;
    let started = Instant::now();
    let arenas: Vec<Vec<OnceLock<Vec<LfmWord>>>> = cuts
        .windows(2)
        .map(|pair| (pair[0]..pair[1]).map(|_| OnceLock::new()).collect())
        .collect();
    let arena_slots = &arenas;
    let base = std::thread::scope(|scope| -> Result<_, String> {
        let (tx0, rx0) = mpsc::channel::<OpenedGroup>();
        let (tx1, rx1) = mpsc::channel::<OpenedGroup>();
        let word = |rx: mpsc::Receiver<OpenedGroup>| -> Result<(), String> {
            for (g, _, _, argue, local, opening, prepared) in rx {
                let (plan, _): &(WhirBlockPlan, Vec<PreparedRoots>) = plan_ref
                    .get()
                    .ok_or("a base group opened before its statement")?
                    .as_ref()
                    .map_err(String::clone)?;
                let end = cuts.partition_point(|&cut| cut <= g);
                let leaf = end
                    .checked_sub(1)
                    .ok_or("base opened an unexpected group")?;
                let slot = arena_slots
                    .get(leaf)
                    .and_then(|slots| slots.get(g - cuts[leaf]))
                    .ok_or("base opened an unexpected group")?;
                let piece = group_arena_words(
                    plan,
                    g,
                    argue.as_ref(),
                    local.as_ref(),
                    &opening,
                    prepared.as_ref(),
                )?;
                slot.set(piece).map_err(|_| "base opened a group twice")?;
            }
            Ok(())
        };
        let worders = [
            scope.spawn(move || word(rx0)),
            scope.spawn(move || word(rx1)),
        ];
        let failure = Mutex::new(None);
        let result = crate::block_whir::prove_block_whir_local_observed_groups(
            elf,
            input,
            options,
            format,
            block_options,
            &|statement, roots| {
                assert!(
                    admitted
                        .set(
                            fixed_level_plan(
                                elf.into(),
                                options,
                                format,
                                statement,
                                roots,
                                FixedRequest::Require,
                            )
                            .and_then(|plan| plan.with_fixed_leaf_cuts(cuts))
                            .map(|plan| (plan, roots.to_vec())),
                        )
                        .is_ok()
                );
            },
            &|opened| {
                let tx = if opened.group % 2 == 0 { &tx0 } else { &tx1 };
                if tx
                    .send((
                        opened.group,
                        Vec::new(),
                        Vec::new(),
                        opened.argue.cloned(),
                        opened.local.cloned(),
                        opened.opening.clone(),
                        opened.prepared.cloned(),
                    ))
                    .is_err()
                {
                    *failure.lock().expect("observer failure lock") =
                        Some("a base worder stopped taking groups");
                }
            },
        );
        let base_secs = started.elapsed().as_secs_f64();
        drop((tx0, tx1));
        for worder in worders {
            worder.join().map_err(|_| "a base worder panicked")??;
        }
        if let Some(error) = failure.into_inner().expect("observer failure lock") {
            return Err(error.into());
        }
        let (base, _) = result.map_err(|e| e.to_string())?;
        println!(
            "GIANT STREAM base_secs={base_secs:.3} worder_tail={:.3} groups={}",
            started.elapsed().as_secs_f64() - base_secs,
            base.groups.len(),
        );
        Ok(base)
    })?;
    let (plan, roots) = admitted
        .into_inner()
        .ok_or("missing base prepared roots")??;
    check_commit_answers(&plan, &base)?;
    let mut front = leaf_arena_under(
        &base.proof.roots,
        &plan.r2_front_answers(&base.commit_ood)?,
        plan.r2_descriptor_words(),
        Vec::new(),
        plan.wrap_hash(),
    );
    let front = front.pop().ok_or("the base has no leaf front")?;
    // The per-leaf front is shared structurally, but all its words are fresh.
    let leaves = arenas
        .into_iter()
        .map(|arena| {
            let mut pieces = vec![front.clone()];
            for group in arena {
                pieces.push(
                    group
                        .into_inner()
                        .ok_or("the worders missed a base group")?,
                );
            }
            Ok(Some(pieces))
        })
        .collect::<Result<_, String>>()?;
    let statement = base.statement().to_owned();
    Ok((
        base,
        plan,
        PeerInput {
            statement,
            roots,
            leaves,
        },
    ))
}

#[derive(Default)]
pub(super) struct PeerState(Option<(std::path::PathBuf, WhirBlockPlan, Schedule)>);

impl PeerState {
    pub(super) fn prove(
        &mut self,
        elf: &[u8],
        cuts: &[usize],
        work: &Path,
        leaf: usize,
        cache: &mut LeafCache,
    ) -> Result<(WlfmChild, WlfmProof), String> {
        if self.0.as_ref().is_none_or(|(path, _, _)| path != work) {
            let inputs: PeerInput =
                rkyv::from_bytes::<_, rkyv::rancor::Error>(&read(&work.join("stream-base"))?)
                    .map_err(|e| e.to_string())?;
            let (format, options, _) = default_block_base()?;
            let plan = fixed_level_plan(
                elf.into(),
                &options,
                &format,
                inputs.statement.view(),
                &inputs.roots,
                FixedRequest::Require,
            )?
            .with_fixed_leaf_cuts(cuts)?;
            self.0 = Some((work.to_owned(), plan, Schedule::new(inputs.leaves)));
        }
        let (_, plan, schedule) = self.0.as_mut().expect("the current streamed request");
        let (_budget, budget) = leaf_budget()?;
        schedule.prove(plan, cuts, leaf, 1, budget, cache)
    }
}

pub(super) struct Schedule {
    pieces: Vec<Option<Pieces>>,
    pending: Option<(usize, WlfmPrebuild, LfmFilled)>,
}

impl Schedule {
    pub(super) fn new(pieces: Vec<Option<Pieces>>) -> Self {
        Self {
            pieces,
            pending: None,
        }
    }

    pub(super) fn prove(
        &mut self,
        plan: &WhirBlockPlan,
        cuts: &[usize],
        leaf: usize,
        card: usize,
        budget: u64,
        cache: &mut LeafCache,
    ) -> Result<(WlfmChild, WlfmProof), String> {
        let begin = Instant::now();
        let epoch = stark::prove_split::epoch_secs();
        let fallbacks = Fallbacks::read();
        let slot = cache
            .slots
            .get_mut(leaf)
            .ok_or("missing resident leaf slot")?;
        let entry = resident_leaf(plan, cuts, leaf, card, budget, slot)?;
        let hit = self
            .pending
            .as_ref()
            .is_some_and(|(index, _, _)| *index == leaf);
        let (pre, filled) = if let Some((index, pre, filled)) = self.pending.take() {
            if index != leaf {
                return Err("a prefetched leaf was consumed out of order".into());
            }
            (pre, filled)
        } else {
            let pieces = take_pieces(&mut self.pieces, leaf)?;
            prepare(entry, pieces, leaf)?
        };
        let next = leaf + 2;
        let queued = cache
            .slots
            .get(next)
            .and_then(Option::as_ref)
            .filter(|_| self.pieces.get(next).is_some_and(Option::is_some));
        let (result, pending) = std::thread::scope(|scope| {
            let pending = queued
                .map(|entry| -> Result<_, String> {
                    if entry.key != leaf_key(plan, cuts, next)? {
                        return Ok(None);
                    }
                    let pieces = take_pieces(&mut self.pieces, next)?;
                    Ok(Some(scope.spawn(move || {
                        prepare(entry, pieces, next).map(|(pre, filled)| (next, pre, filled))
                    })))
                })
                .transpose()?
                .flatten();
            gpu::reset_reserved_window();
            let commit = Instant::now();
            let build = commit_level_staged(pre, 1, Clock::default())?;
            let commit_secs = commit.elapsed().as_secs_f64();
            let prove = Instant::now();
            let proof = wlfm::prove_wlfm_traces_as(&build, filled, true, WlfmProving::Streamed)?;
            println!(
                "GIANT PROOF leaf={leaf} arena=0 prepare=0 commit={commit_secs:.3} execute_fill=0 prove={:.3} publics={} peak_reserved={} budget={budget}",
                prove.elapsed().as_secs_f64(),
                proof.public_words.len(),
                gpu::reserved_window_peak(),
            );
            let child = leaf_child(plan, &build);
            drop(build);
            let waited = Instant::now();
            let prepared = pending
                .map(|task| task.join().map_err(|_| "a leaf prefetch panicked")?)
                .transpose()?;
            println!(
                "GIANT STREAM leaf={leaf} card={card} prefetched={hit} next_prepared={} next_wait={:.3}",
                prepared.is_some(),
                waited.elapsed().as_secs_f64(),
            );
            Ok::<_, String>(((child, proof), prepared))
        })?;
        self.pending = pending;
        let fell_back = fallbacks.report(&format!("leaf={leaf} card={card}"));
        println!(
            "GIANT LEAF WALL leaf={leaf} card={card} start={epoch:.6} end={:.6} secs={:.3}",
            stark::prove_split::epoch_secs(),
            begin.elapsed().as_secs_f64(),
        );
        if fell_back {
            return Err("a streamed fixed leaf used host fallback".into());
        }
        Ok(result)
    }
}

fn take_pieces(pieces: &mut [Option<Pieces>], leaf: usize) -> Result<Pieces, String> {
    pieces
        .get_mut(leaf)
        .and_then(Option::take)
        .ok_or("missing streamed leaf pieces".into())
}

fn prepare(
    entry: &LeafEntry,
    pieces: Pieces,
    leaf: usize,
) -> Result<(WlfmPrebuild, LfmFilled), String> {
    let started = Instant::now();
    let marks = arena_pieces_from_marks(&entry.marks)?;
    let hasher = entry.program.hasher(crate::hash_pin::LEVELS_HASH_SOCKET);
    let (pre, filled) = rayon::join(
        || entry.prebuild.copy_closing_prebuild(),
        || {
            stream_level_over_arenas(
                &entry.program,
                marks,
                hasher,
                pieces.into_iter().enumerate().map(Ok),
                started,
                StreamOpts {
                    fill_parts: fill_parts(),
                    in_order: waves_in_order(),
                    paged: false,
                },
                |_| {},
            )
        },
    );
    let (filled, times) = filled?;
    println!(
        "GIANT STREAM prepared_leaf={leaf} secs={:.3} pieces={} execute={:.3} fill={:.3}",
        started.elapsed().as_secs_f64(),
        times.pieces,
        times.executed - times.from,
        times.fill,
    );
    Ok((pre, filled))
}
