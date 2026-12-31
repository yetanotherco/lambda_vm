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
const IDS: &[usize] = &[0, 1, 2, 3, 4, 5, 6, 7];
const BLOCK: &str = "25481021";

fn spec(id: usize) -> RunSpec {
    LEAVES[id].0
}

fn tags() -> Vec<u64> {
    LEAVES.iter().map(|&(_, shape)| shape).collect()
}

/// The first leaf of each slot's shape: all the join's program may depend on.
fn slots() -> Vec<usize> {
    slots_by(|tags, tag| tags.iter().position(|&t| t == tag))
}

fn slots_by(pick: impl Fn(&[u64], u64) -> Option<usize>) -> Vec<usize> {
    let tags = tags();
    tags.iter()
        .map(|&tag| pick(&tags, tag).expect("a leaf of the shape"))
        .collect()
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
    if covered.iter().any(Vec::is_empty) || !covered.iter().flatten().copied().eq(0..native.len()) {
        return Err("the statement does not fit the two-shape leaves".into());
    }
    Ok(IDS)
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
    let plan = ceiling_plan(elf, format)?;
    let shapes = shapes(&plan)?;
    eprintln!("B2 SHAPES {shapes:?}");
    let words = plan.child_layout().total() + 1;
    let mut leaves = Vec::with_capacity(LEAVES.len());
    let mut children = Vec::with_capacity(LEAVES.len());
    for id in IDS.iter().copied() {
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
    for (id, &slot) in slots().iter().enumerate() {
        if leaves[id].chunks != leaves[slot].chunks || leaves[id].lean != leaves[slot].lean {
            return Err(format!("leaf {id} is not of its shape"));
        }
    }
    let catalog = ChildCatalog::tagged(children, tags());
    let program = catalog.join_program(plan.child_layout(), &slots())?;
    // The same join from another leaf of each shape: no leaf's own facts enter its program.
    let other = slots_by(|tags, tag| tags.iter().rposition(|&t| t == tag));
    let again = catalog.join_program(plan.child_layout(), &other)?;
    let columns = |p: &LfmProgram| {
        p.groups
            .as_array()
            .map(|g| (g.width, g.real_rows, g.data.clone()))
    };
    if slots() == other || columns(&program) != columns(&again) {
        return Err("the join's program depends on which leaf fills a slot".into());
    }
    drop(again);
    eprintln!("B2 JOIN SAME PROGRAM slots={:?} other={other:?}", slots());
    let shape = super::super::super::giant_leaf_poc::shape(&plan, &program, KIND)?;
    eprintln!(
        "B2 JOIN SHAPE children={} rows={}",
        IDS.len(),
        shape.tables.iter().map(|t| t.padded).sum::<usize>()
    );
    let mut built = prepare_closing(&plan, &program, 1)?.commit(StackPlace::Host)?;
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
    let mut leaves = Vec::with_capacity(LEAVES.len());
    for &id in IDS {
        let (program, marks) = emit_padded(&ceiling, &shapes, id)?;
        leaves.push(Some((CachedClosing::new(&ceiling, program)?, marks)));
        let _ = crate::alloc_purge::purge_now();
    }
    let program = catalog.join_program(ceiling.child_layout(), &slots())?;
    let join = CachedClosing::new(&ceiling, program)?;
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
        leaves.len(),
        upper.len(),
        crate::alloc_purge::stats().map(|stats| stats.allocated),
        started.elapsed().as_secs_f64()
    );
    Ok(FamilyProver {
        ceiling,
        enrollment,
        catalog,
        ids: IDS,
        spec,
        pack: pack_leaves,
        selector: false,
        leaves,
        join,
        upper,
        probe: None,
    })
}

/// The wrong children a join must refuse, on this run's real leaf proofs.
#[cfg(feature = "cuda")]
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
    let mut cases = vec![
        ("an entry of the other shape", other_shape),
        ("an identity not in the catalog", unlisted),
        ("groups 0 to 6 twice", refill(&[(1, 0)])),
        ("groups 0 to 6 left out", refill(&[(0, 1)])),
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
    let proof = get(&format!("{BLOCK}.proof"))?;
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
fn the_leaves_cover_the_control_block_once() {
    let native = "KKKKKKKKKKKKCCCCCCCCWWFFFFFP";
    assert_eq!(pack_leaves(native).unwrap(), IDS);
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
                prove(&family, &elf, work, BLOCK, &input)?;
                eprintln!(
                    "B2 REQUEST sample={sample} timed={} wall={:.3}",
                    sample < 2,
                    started.elapsed().as_secs_f64()
                );
            }
            Ok(())
        }
        mode => Err(format!("unknown action {mode}")),
    }
}
