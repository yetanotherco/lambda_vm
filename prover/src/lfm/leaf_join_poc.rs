//! Two common leaf shapes and one catalog join over them: every leaf program is padded to its
//! class's shape, so the join is compiled from the two shapes and takes any enrolled leaf of them.
//! The control block's groups only; run by hand on a box.

use super::*;
use crate::lfm::compiler::NUM_CHIPS;

const LARGE: u64 = 0;
const SMALL: u64 = 1;

/// The control block's leaves in native group order, each with its shape.
const LEAVES: [(RunSpec, u64); 8] = [
    (RunSpec::body('K', 0, 7), LARGE),
    (RunSpec::new('K', 7, 5), LARGE),
    (RunSpec::new('C', 0, 4), SMALL),
    (RunSpec::new('C', 4, 4), SMALL),
    (RunSpec::new('W', 0, 2), SMALL),
    (RunSpec::new('F', 0, 3), LARGE),
    (RunSpec::new('F', 3, 3), LARGE),
    (RunSpec::new('P', 0, 1), SMALL),
];
/// The leaves each control block uses, in native group order. A leaf holds one group up to its
/// capacity: 25475471 (6 K, 4 C, 3 F) leaves four of the two K leaves' positions empty. Each list
/// has its own join and chain, enrolled in its own folder over the same eight leaves.
const LAYOUTS: [(&str, &[usize]); 2] = [
    ("25481021", &[0, 1, 2, 3, 4, 5, 6, 7]),
    ("25475471", &[0, 1, 2, 5, 7]),
];

fn spec(id: usize) -> RunSpec {
    LEAVES[id].0
}

fn tags() -> Vec<u64> {
    LEAVES.iter().map(|&(_, shape)| shape).collect()
}

/// The first leaf of the shape of each of `ids`: all the join's program may depend on.
fn slots(ids: &[usize]) -> Vec<usize> {
    slots_by(ids, |tags, tag| tags.iter().position(|&t| t == tag))
}

fn slots_by(ids: &[usize], pick: impl Fn(&[u64], u64) -> Option<usize>) -> Vec<usize> {
    let tags = tags();
    ids.iter()
        .map(|&id| pick(&tags, tags[id]).expect("a leaf of the shape"))
        .collect()
}

/// The block this run is for (`SHAPE_FREE_BLOCK`) and its leaves.
fn layout() -> Result<(&'static str, &'static [usize]), String> {
    let block = std::env::var("SHAPE_FREE_BLOCK").map_err(|e| format!("SHAPE_FREE_BLOCK: {e}"))?;
    LAYOUTS
        .into_iter()
        .find(|(name, _)| *name == block)
        .ok_or_else(|| format!("no enrolled join for block {block}"))
}

fn pack_leaves(native: &str) -> Result<&'static [usize], String> {
    let active = crate::lfm::route2_ceiling::placement(native, &classes())?;
    let covered: Vec<Vec<usize>> = LEAVES
        .iter()
        .map(|(run, _)| {
            run.slots()
                .into_iter()
                .filter_map(|slot| active.group_at[slot])
                .collect()
        })
        .collect();
    // A leaf with no group is not used: its run would be empty and it refuses that.
    let used: Vec<usize> = (0..LEAVES.len())
        .filter(|&id| !covered[id].is_empty())
        .collect();
    if !covered.iter().flatten().copied().eq(0..native.len()) {
        return Err("the statement does not fit the two-shape leaves".into());
    }
    LAYOUTS
        .into_iter()
        .map(|(_, ids)| ids)
        .find(|ids| *ids == used)
        .ok_or_else(|| format!("no enrolled join takes the leaves {used:?}"))
}

fn emit(plan: &WhirBlockPlan, id: usize) -> Result<(LfmProgram, Vec<u32>), String> {
    let run = spec(id);
    plan.ceiling_run_program(run.kind, &run.slots())
}

fn rows_of(program: &LfmProgram) -> [usize; NUM_CHIPS] {
    crate::lfm::wlfm::ProgramRows::of(program).real
}

/// Each shape's rows: the most any of its leaves has, chip by chip.
fn shapes(plan: &WhirBlockPlan) -> Result<[[usize; NUM_CHIPS]; 2], String> {
    let mut shapes = [[0; NUM_CHIPS]; 2];
    for (id, &(_, shape)) in LEAVES.iter().enumerate() {
        let (program, _) = emit(plan, id)?;
        let rows = rows_of(&program);
        let own = super::super::super::giant_leaf_poc::shape(plan, &program, KIND)?;
        eprintln!(
            "B2 LEAF OWN id={id} {:?} shape={shape} real={} padded={} chips={rows:?}",
            spec(id),
            rows.iter().sum::<usize>(),
            own.tables.iter().map(|t| t.padded).sum::<usize>()
        );
        for (most, rows) in shapes[shape as usize].iter_mut().zip(rows) {
            *most = (*most).max(rows);
        }
    }
    Ok(shapes)
}

fn emit_padded(
    plan: &WhirBlockPlan,
    shapes: &[[usize; NUM_CHIPS]; 2],
    id: usize,
) -> Result<(LfmProgram, Vec<u32>), String> {
    let (program, marks) = emit(plan, id)?;
    Ok((
        program.with_stated_rows(shapes[LEAVES[id].1 as usize])?,
        marks,
    ))
}

fn enroll_leaf_join(elf: &[u8], format: &BlockFormat) -> Result<(FixedChain, Enrollment), String> {
    let (_, ids) = layout()?;
    let plan = ceiling_plan(elf, format)?;
    let shapes = shapes(&plan)?;
    eprintln!("B2 SHAPES {shapes:?}");
    let words = plan.child_layout().total() + 1;
    let mut leaves = Vec::with_capacity(LEAVES.len());
    let mut children = Vec::with_capacity(LEAVES.len());
    for id in 0..LEAVES.len() {
        let start = Instant::now();
        let (program, _) = emit_padded(&plan, &shapes, id)?;
        let shape = super::super::super::giant_leaf_poc::shape(&plan, &program, KIND)?;
        let built = prepare_closing(&plan, &program, 1)?.commit(StackPlace::Host)?;
        leaves.push(ClosingRecord::of(&built.artifacts));
        children.push(WlfmChild {
            artifacts: built.artifacts.without_columns(),
            num_public_words: words,
            cap_mux: plan.cap_mux(),
        });
        eprintln!(
            "B2 LEAF ENROLL id={id} shape={} rows={} secs={:.3}",
            LEAVES[id].1,
            shape.tables.iter().map(|t| t.padded).sum::<usize>(),
            start.elapsed().as_secs_f64()
        );
    }
    let all: Vec<usize> = (0..LEAVES.len()).collect();
    for (id, &slot) in slots(&all).iter().enumerate() {
        if leaves[id].chunks != leaves[slot].chunks || leaves[id].lean != leaves[slot].lean {
            return Err(format!("leaf {id} is not of its shape"));
        }
    }
    let catalog = ChildCatalog::tagged(children, tags());
    let start = Instant::now();
    let program = catalog.join_program(plan.child_layout(), &slots(ids))?;
    let emitted = start.elapsed().as_secs_f64();
    // The same join from another leaf of each shape: no leaf's own facts enter its program.
    let other = slots_by(ids, |tags, tag| tags.iter().rposition(|&t| t == tag));
    let again = catalog.join_program(plan.child_layout(), &other)?;
    let columns = |p: &LfmProgram| {
        p.groups
            .as_array()
            .map(|g| (g.width, g.real_rows, g.data.clone()))
    };
    if slots(ids) == other || columns(&program) != columns(&again) {
        return Err("the join's program depends on which leaf fills a slot".into());
    }
    drop(again);
    eprintln!(
        "B2 JOIN SAME PROGRAM slots={:?} other={other:?}",
        slots(ids)
    );
    let shape = super::super::super::giant_leaf_poc::shape(&plan, &program, KIND)?;
    eprintln!(
        "B2 JOIN SHAPE children={} rows={}",
        ids.len(),
        shape.tables.iter().map(|t| t.padded).sum::<usize>()
    );
    let start = Instant::now();
    let mut built = prepare_closing(&plan, &program, 1)?.commit(StackPlace::Host)?;
    eprintln!(
        "B2 JOIN ENROLL emit={emitted:.3} commit={:.3}",
        start.elapsed().as_secs_f64()
    );
    drop(program);
    let join = ClosingRecord::of(&built.artifacts);
    let mut shared = Vec::new();
    for index in 2..=MAX_LEVELS {
        let child = child_of_build(&plan, &built, index - 1);
        let (program, _) = next_program(&child, index, false)?;
        drop(built);
        built = giant_leaf::prepare(&plan, &program, index, REQUEST)?.commit(StackPlace::Host)?;
        shared.push(ClosingRecord::of(&built.artifacts));
        if built.artifacts.prep != WlfmPrep::ClosingHost {
            continue;
        }
        let compression = chain_compression(REQUEST, &built.artifacts);
        let levels = std::iter::once(&join)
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
            joins: [join.clone(), join],
            shared,
        };
        return Ok((chain, enrollment));
    }
    Err("the join's chain has no final level".into())
}

#[cfg(feature = "cuda")]
fn family(elf: &[u8], format: &BlockFormat, work: &Path) -> Result<FamilyProver, String> {
    let started = Instant::now();
    let (_, ids) = layout()?;
    let bytes = std::fs::read(work.join("family.enrollment")).map_err(|e| e.to_string())?;
    let enrollment =
        rkyv::from_bytes::<Enrollment, rkyv::rancor::Error>(&bytes).map_err(|e| e.to_string())?;
    if enrollment.leaves.len() != LEAVES.len() || enrollment.shared.is_empty() {
        return Err("unexpected two-shape enrollment".into());
    }
    let ceiling = ceiling_plan(elf, format)?;
    let shapes = shapes(&ceiling)?;
    let words = ceiling.child_layout().total() + 1;
    let children = enrollment
        .leaves
        .iter()
        .map(|entry| entry.child(&ceiling, 1, words))
        .collect::<Result<Vec<_>, _>>()?;
    let catalog = ChildCatalog::tagged(children, tags());
    let mut leaves: Vec<_> = (0..LEAVES.len()).map(|_| None).collect();
    for &id in ids {
        let start = Instant::now();
        let (program, marks) = emit_padded(&ceiling, &shapes, id)?;
        let emitted = start.elapsed().as_secs_f64();
        leaves[id] = Some((CachedClosing::new(&ceiling, program)?, marks));
        eprintln!(
            "B2 LEAF HELD id={id} shape={} emit={emitted:.3} build={:.3}",
            LEAVES[id].1,
            start.elapsed().as_secs_f64() - emitted
        );
        let _ = crate::alloc_purge::purge_now();
        memory_gate(&format!("leaf program {id} held"), true)?;
    }
    let _ = crate::alloc_purge::purge_now();
    let live = || crate::alloc_purge::stats().map(|stats| stats.allocated);
    let (before, start) = (live(), Instant::now());
    let program = catalog.join_program(ceiling.child_layout(), &slots(ids))?;
    let emitted = start.elapsed().as_secs_f64();
    let join = CachedClosing::new(&ceiling, program)?;
    eprintln!(
        "B2 JOIN HELD emit={emitted:.3} build={:.3} live_bytes={before:?} to {:?}",
        start.elapsed().as_secs_f64() - emitted,
        live()
    );
    let words = ceiling.top_layout().total();
    let mut upper = Vec::with_capacity(enrollment.shared.len());
    let below = std::iter::once(&enrollment.joins[0]).chain(&enrollment.shared);
    for (pos, record) in below.take(enrollment.shared.len()).enumerate() {
        let index = pos + 2;
        let child = record.child(&ceiling, index - 1, words)?;
        let (program, _) = next_program(&child, index, false)?;
        let pre = giant_leaf::prepare(&ceiling, &program, index, REQUEST)?;
        upper.push((program, CompactClosingPrebuild::new(pre)?));
    }
    let _ = crate::alloc_purge::purge_now();
    eprintln!(
        "B2 CACHE leaves={} upper={} live_bytes={:?} secs={:.3}",
        ids.len(),
        upper.len(),
        crate::alloc_purge::stats().map(|stats| stats.allocated),
        started.elapsed().as_secs_f64()
    );
    Ok(FamilyProver {
        ceiling,
        enrollment,
        catalog,
        ids,
        spec,
        pack: pack_leaves,
        selector: false,
        leaves,
        join,
        upper,
        probe: None,
    })
}

/// The wrong children a join must refuse, on real leaf proofs: the box run's and the small ones
/// of [`the_join_refuses_wrong_children_on_small_proofs`]. Children 0 and 1 have one shape, child 2
/// the other.
fn wrong_cases(
    program: &LfmProgram,
    catalog: &ChildCatalog,
    ids: &[usize],
    leaves: &[(WlfmChild, WlfmProof)],
) -> Result<(), String> {
    use crate::lfm::executor::execute;
    let good = catalog.join_arenas(ids, leaves)?;
    execute(program, &good).map_err(|e| format!("the true children were refused: {e:?}"))?;
    // Slot `to` filled by leaf `from`: its proof and its own catalog entry.
    let refill = |fills: &[(usize, usize)]| {
        let mut arenas = good.clone();
        for &(to, from) in fills {
            arenas[2 * to] = good[2 * from].clone();
            arenas[2 * to + 1] = good[2 * from + 1].clone();
        }
        arenas
    };
    let mut other_shape = good.clone();
    other_shape[2 * 2 + 1] = good[1].clone();
    let mut unlisted = good.clone();
    unlisted[1][0][0] += FE::one();
    // Leaf 0 in both slots, the second copy stating leaf 1's groups; and the reverse.
    let run = catalog.children[0].num_public_words - 1;
    let mut restated_twice = refill(&[(1, 0)]);
    restated_twice[2][run] = good[2][run];
    let mut restated_out = refill(&[(0, 1)]);
    restated_out[0][run] = good[0][run];
    let mut cases = vec![
        ("an entry of the other shape", other_shape),
        ("an identity not in the catalog", unlisted),
        ("child 0's groups twice", refill(&[(1, 0)])),
        ("child 0's groups left out", refill(&[(0, 1)])),
        (
            "child 0's groups twice, stated as child 1's",
            restated_twice,
        ),
        ("child 0's groups left out, stated as there", restated_out),
        ("two leaves exchanged", refill(&[(0, 1), (1, 0)])),
    ];
    // Every public word of one child, changed one at a time.
    let publics = catalog.children[0].num_public_words;
    let words = good[0].len();
    for at in (0..publics).chain([words / 2, words - 1]) {
        let mut arenas = good.clone();
        arenas[0][at][0] += FE::one();
        cases.push(("a changed word of child 0", arenas));
    }
    for (name, arenas) in &cases {
        if execute(program, arenas).is_ok() {
            return Err(format!("the join accepted {name}"));
        }
        eprintln!("B2 REFUSED {name}");
    }
    Ok(())
}

fn verify_block(elf: &[u8], work: &Path) -> Result<(), String> {
    let get = |file: &str| std::fs::read(work.join(file)).map_err(|e| format!("{file}: {e}"));
    let key = get("family.entry")?;
    let root = get("family.root")?
        .try_into()
        .map_err(|_| "bad root width")?;
    let verifier = LoadedFixedKey::load_resident_committed(
        authenticate_entry(&root, &key, &get("family.path")?)?,
        elf,
    )?;
    let proof = get(&format!("{}.proof", layout()?.0))?;
    for sample in 0..=5 {
        let start = Instant::now();
        verifier.verify(&proof, None)?;
        eprintln!(
            "B2 VERIFY sample={sample} bytes={} ms={:.3}",
            proof.len(),
            start.elapsed().as_secs_f64() * 1000.0
        );
    }
    let mut wrong = proof.clone();
    let middle = wrong.len() / 2;
    wrong[middle] ^= 1;
    if verifier.verify(&wrong, None).is_ok() {
        return Err("the verifier accepted a changed proof".into());
    }
    eprintln!("B2 VERIFY REFUSED a changed proof byte");
    Ok(())
}

#[test]
fn the_leaves_cover_the_control_blocks_once() {
    let native = "KKKKKKKKKKKKCCCCCCCCWWFFFFFP";
    assert_eq!(pack_leaves(native).unwrap(), LAYOUTS[0].1);
    // 25475471: fewer groups than its leaves hold.
    assert_eq!(pack_leaves("KKKKKKCCCCFFFP").unwrap(), LAYOUTS[1].1);
    // A block whose groups these leaves do not hold is refused.
    assert!(pack_leaves("KKKKKKKKKKKKCCCCCCCCWWFFFFFFFP").is_err());
    assert!(pack_leaves("KKKKKKKKKKKKCCCCCCCCWWP").is_err());
}

#[test]
#[ignore = "one-card box run of the two-shape leaves and their join"]
fn leaf_join_box() -> Result<(), String> {
    let var = |name: &str| std::env::var(name).map_err(|e| format!("{name}: {e}"));
    let elf = std::fs::read(var("SHAPE_FREE_ELF")?).map_err(|e| e.to_string())?;
    let work = var("SHAPE_FREE_WORK")?;
    let work = Path::new(&work);
    let (format, _, _) = default_block_base()?;
    match var("SHAPE_FREE_ACTION")?.as_str() {
        "enroll" => enroll(
            &elf,
            &format,
            work,
            b"TWO SHAPE LEAF FAMILY",
            enroll_leaf_join,
        ),
        "verify" => verify_block(&elf, work),
        #[cfg(feature = "cuda")]
        "prove" => {
            let input = std::fs::read(var("SHAPE_FREE_INPUT")?).map_err(|e| e.to_string())?;
            let mut family = family(&elf, &format, work)?;
            // Two timed requests, then an untimed one that tries the wrong children.
            for sample in 0..3 {
                family.probe = (sample == 2).then_some(wrong_cases as JoinProbe);
                let started = Instant::now();
                prove(
                    &family,
                    &elf,
                    work,
                    layout()?.0,
                    stream::BaseFrom::Input(&input),
                )?;
                eprintln!(
                    "B2 REQUEST sample={sample} timed={} wall={:.3}",
                    sample < 2,
                    started.elapsed().as_secs_f64()
                );
            }
            Ok(())
        }
        // The leaves, the join and the rest over a base another prover made: the clock is from the
        // read of its file to the written proof.
        #[cfg(feature = "cuda")]
        "prove-saved" => {
            use stream::{BaseFrom, SavedBase};
            let path = var("SHAPE_FREE_BASE")?;
            let path = Path::new(&path);
            let roots = SavedBase::roots_of(&SavedBase::read(path)?, &elf)?;
            // A base prove locks the page-locked pool at its entry; no base is proved here.
            if let Some(pool) = multilinear::pinned::lock_pool() {
                eprintln!("B2 POOL LOCKED {} of {} bytes", pool.locked, pool.bytes);
            }
            memory_gate("before the programs", true)?;
            let mut family = family(&elf, &format, work)?;
            memory_gate("the programs held", true)?;
            for sample in 0..4 {
                family.probe = (sample == 3).then_some(wrong_cases as JoinProbe);
                let started = Instant::now();
                let saved = SavedBase {
                    proof: SavedBase::read(path)?,
                    roots: roots.clone(),
                };
                let read = started.elapsed().as_secs_f64();
                prove(&family, &elf, work, layout()?.0, BaseFrom::Saved(&saved))?;
                eprintln!(
                    "B2 SAVED sample={sample} timed={} read={read:.3} wall={:.3}",
                    sample < 3,
                    started.elapsed().as_secs_f64()
                );
            }
            let mut wrong = SavedBase {
                proof: SavedBase::read(path)?,
                roots,
            };
            wrong.proof.commit_ood[0] += crate::tables::types::FEE::one();
            match prove(&family, &elf, work, "wrong-base", BaseFrom::Saved(&wrong)) {
                Ok(()) => Err("a base with a changed answer was accepted".into()),
                Err(error) => {
                    eprintln!("B2 REFUSED a base with a changed answer: {error}");
                    Ok(())
                }
            }
        }
        mode => Err(format!("unknown action {mode}")),
    }
}

/// A small leaf that publishes a child's words and its run `begin..end` of `total`; `work` sets
/// its rows.
fn small_leaf(
    layout: crate::lfm::block_node::BlockLayout,
    [begin, end, total]: [u64; 3],
    work: u64,
) -> LfmProgram {
    use crate::lfm::{
        builder::{B3Block, B3Cv, Cell},
        word::base_word,
    };
    let mut b = wlfm_leg_builder();
    let mut cv = B3Cv::Iv;
    for i in 0..work {
        let words: [Cell; 4] = core::array::from_fn(|w| {
            let lanes = core::array::from_fn(|k| FE::from(i * 31 + 7 * w as u64 + k as u64));
            b.digest_const(lanes).as_cell()
        });
        cv = B3Cv::Words(b.b3_compress(cv, B3Block::Lanes(words), 64, 0));
        let (x, y) = (b.felt_const(FE::from(i + 2)), b.felt_const(FE::from(i + 3)));
        let product = b.mul(x, y);
        let want = b.felt_const(FE::from((i + 2) * (i + 3)));
        b.assert_eq(product, want);
    }
    let mut words = vec![base_word(FE::zero()); layout.total()];
    words[layout.id(0)] = base_word(FE::from(73u64));
    words.push([u64::from(b'K'), begin, end, total].map(FE::from));
    for word in words {
        let cell = b.digest_const(word).as_cell();
        b.public(cell);
    }
    finish_program(b).expect("the small leaf is admitted")
}

/// Four small leaves of two stated shapes, each proved and verified natively, joined by the
/// catalog join: the true children are accepted, every wrong one is refused, and a proof whose
/// statement the prover forged is refused.
#[test]
fn the_join_refuses_wrong_children_on_small_proofs() {
    use crate::lfm::wlfm::{
        FORGE_PUBLIC_WORD_FOR_TEST, build_wlfm_under, prove_wlfm, test_format, verify_wlfm,
    };
    use crate::lfm::{
        block_node::BlockLayout, executor::execute, whir_block::R2_DESC_PUBLIC_WORDS,
    };
    let _fast = test_format::set(Some(2));
    let layout = BlockLayout::child(3, 2).with_desc(R2_DESC_PUBLIC_WORDS);
    let shape_of: [usize; 4] = [0, 0, 1, 1];
    let programs: Vec<_> = [
        ([0, 7, 14], 300),
        ([7, 9, 14], 170),
        ([9, 13, 14], 40),
        ([13, 14, 14], 9),
    ]
    .into_iter()
    .map(|(run, work)| small_leaf(layout, run, work))
    .collect();
    let mut stated = [[0; NUM_CHIPS]; 2];
    for (program, &shape) in programs.iter().zip(&shape_of) {
        for (most, rows) in stated[shape].iter_mut().zip(rows_of(program)) {
            *most = (*most).max(rows);
        }
    }
    // A program with more rows than the shape holds is refused.
    let large = small_leaf(layout, [0, 7, 14], 300);
    assert!(large.with_stated_rows(stated[1]).is_err());
    let levers = levers_bound(REQUEST.last(), KIND, 1, false);
    let prove = |program: &LfmProgram| {
        let build = build_wlfm_under(
            program,
            crate::lfm::hash::HasherKind::Poseidon1W16,
            level_rate(),
            levers,
            true,
        )
        .expect("the small leaf builds");
        let proof = prove_wlfm(program, &build, &[]).expect("the small leaf proves");
        (build, proof)
    };
    let mut forged = None;
    let leaves: Vec<_> = programs
        .into_iter()
        .zip(&shape_of)
        .enumerate()
        .map(|(id, (program, &shape))| {
            let program = program
                .with_stated_rows(stated[shape])
                .expect("fits its shape");
            let (build, proof) = prove(&program);
            let a = &build.artifacts;
            verify_wlfm(a, &proof, &proof.public_words).expect("a padded leaf verifies");
            let child = WlfmChild {
                artifacts: a.without_columns(),
                num_public_words: layout.total() + 1,
                cap_mux: None,
            };
            if id == 0 {
                // Lane 0 of the run word is the kind, which the join does not compare.
                FORGE_PUBLIC_WORD_FOR_TEST.with(|c| c.set(Some(layout.total())));
                let (_, lie) = prove(&program);
                FORGE_PUBLIC_WORD_FOR_TEST.with(|c| c.set(None));
                assert!(verify_wlfm(a, &lie, &lie.public_words).is_err());
                forged = Some((child.clone(), lie));
            }
            (child, proof)
        })
        .collect();
    let catalog = ChildCatalog::tagged(
        leaves.iter().map(|(child, _)| child.clone()).collect(),
        shape_of.iter().map(|&s| s as u64).collect(),
    );
    let program = catalog
        .join_program(layout, &[0, 0, 2, 2])
        .expect("the join");
    let other = catalog
        .join_program(layout, &[1, 1, 3, 3])
        .expect("the join");
    assert!(
        program.instrs == other.instrs && program.arena_schema.lens == other.arena_schema.lens,
        "the join depends on which leaf fills a slot"
    );
    let ids = [0, 1, 2, 3];
    wrong_cases(&program, &catalog, &ids, &leaves).unwrap();
    let mut lying = leaves;
    lying[0] = forged.expect("leaf 0 was forged");
    let arenas = catalog.join_arenas(&ids, &lying).expect("arenas");
    assert!(
        execute(&program, &arenas).is_err(),
        "the join accepted a forged statement"
    );
}

/// How the front every leaf repeats grows with the ceiling: the rows of its descriptor, of its
/// transcript's roots and answers (one root and four answers a group) and of its CPU and page
/// cells, for ceilings K-C-W-E-F-P, per profile. No statement and no program file enters.
/// The largest ceiling takes the process past 10 GB.
#[test]
#[ignore = "a count, not a check"]
fn front_rows_by_ceiling() {
    use crate::lfm::{
        compiler::chip_rows_of,
        edsl::NODE_WORDS,
        route2_ceiling::classes_of_tuple,
        route2_descriptor::slots_of,
        route2_front::{V5Mutation, emit_descriptor_v5_cells_ceiling},
        route2_phase_c::{emit_cpu_ts_bases, emit_page_base_halves},
        route2_routing::R2Profile,
        whir_block::{R2_FIXED_LEAF_MODE, leaf_geometry},
        whir_transcript::WhirTranscript,
    };
    let stair = leaf_geometry(R2_FIXED_LEAF_MODE) == "stair";
    for profile in [R2Profile::Tight, R2Profile::Overflow] {
        for tuple in [
            [12u8, 8, 2, 0, 22, 1],
            [13, 8, 2, 0, 22, 1],
            [12, 9, 2, 0, 22, 1],
            [12, 8, 3, 0, 22, 1],
            [12, 8, 2, 1, 22, 1],
            [12, 8, 2, 0, 23, 1],
            [16, 16, 5, 1, 22, 1],
            [16, 16, 5, 1, 8, 1],
            [49, 36, 12, 1, 40, 1],
            [96, 48, 12, 1, 180, 1],
        ] {
            let classes = classes_of_tuple(&tuple);
            let mut b = wlfm_leg_builder();
            let arena = b.declare_arena(0);
            let mut at = 0u32;
            let groups = classes.len();
            let roots: Vec<Vec<_>> = (0..groups)
                .map(|_| {
                    (0..NODE_WORDS)
                        .map(|_| {
                            at += 1;
                            b.hint_word(arena, at - 1)
                        })
                        .collect()
                })
                .collect();
            let answers: Vec<_> = (0..4 * groups)
                .map(|_| {
                    at += 1;
                    b.hint_word(arena, at - 1).as_ext()
                })
                .collect();
            let desc = emit_descriptor_v5_cells_ceiling(
                &mut b,
                arena,
                at,
                &classes,
                profile.byte(),
                profile.caps(stair),
                V5Mutation::Honest,
                true,
            )
            .expect("the ceiling's descriptor");
            let rows = |b: &crate::lfm::builder::LfmBuilder| {
                b.instrs().iter().map(|i| chip_rows_of(i).1).sum::<usize>()
            };
            let descriptor = rows(&b);
            let presence = desc.presence.clone().expect("a ceiling's presence");
            let mut transcript = WhirTranscript::seeded(desc.front);
            for (root, &p) in roots.iter().zip(&presence) {
                transcript.absorb_root_if(
                    &mut b,
                    p,
                    crate::lfm::edsl::WrapDigest::from_cells(root),
                );
            }
            for (answers, &p) in answers.chunks(4).zip(&presence) {
                transcript.absorb_exts_if(&mut b, p, answers);
            }
            for _ in 0..3 {
                transcript.sample_ext(&mut b);
            }
            transcript.state_digest_wide(&mut b);
            let sponge = rows(&b) - descriptor;
            let slots = &desc.v4.v3.v2.slots;
            emit_cpu_ts_bases(&mut b, &classes, slots).expect("the CPU cells");
            for (kind, cells) in slots_of(&classes).expect("the slots").iter().zip(slots) {
                let name = crate::block_whir::slot_plan::RECORD_KINDS[kind.1 as usize];
                if name.starts_with("PAGE_") {
                    emit_page_base_halves(&mut b, cells.aux);
                }
            }
            let all = rows(&b);
            eprintln!(
                "B2 FRONT {profile:?} {tuple:?} positions={groups} descriptor={descriptor} \
                 transcript={sponge} rest={} rows={all}",
                all - descriptor - sponge
            );
        }
    }
}
