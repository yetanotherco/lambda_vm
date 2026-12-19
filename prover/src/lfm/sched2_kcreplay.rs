//! kcreplay: design B's K and C groups derived from the plan and the release records (the k4
//! macros) with ZERO calls into the K / C emitter bodies. Test only, `#[ignore]`d, CPU,
//! read-only on the prover: no format, prover or verifier path changes.
//!
//! * Freeze (outside the timer, once per macro key): the macro record's leaves in recipe form
//!   (own / B3L / B2L offsets, imports, values) with each literal lane replaced by its recipe
//!   (a release constant, or a plan function of the group: affine in the commit label, in the
//!   group's walk position, in its plan index, in its ordinal among C groups), compressed with
//!   the descriptor's period search under a kind-exact affinity (a lane never mixes recipe kinds),
//!   then frozen into templates with their base-relative reductions: own / B3L / B2L lanes are an
//!   anchor plus a template constant, values and constant literals template constants, imports
//!   and plan-function literals per-item values.
//! * Replay (timed, 1 thread): per K / C group, its key from the plan, the macro, its declared
//!   arguments, its label, its plan-function literals, its relocated items (the evaluator's
//!   input), its relocated bus outputs; the groups' bases by prefix sums (the F / W / P sizes are
//!   an input: their own derivation's output).
//! * Checks (outside the timer, against the full emission of the same block): structure (bodies
//!   and every non-literal word), literal lanes, ordered outputs, the group's sizes / unread /
//!   front reads (the premises' inputs), and the evaluator on the replayed items EQUAL to the MLE
//!   of the emitted rows.

use super::*;

/// A symbolic word's recipe kind: 0 own, 1 B3L, 2 B2L, 3 carried, 4 answer, 5 front end,
/// 6 value, 7 constant literal, 8 + j the group's j-th plan-function literal.
type Kd = u32;

/// A literal lane's recipe (fitted on training instances, outside the timer).
#[derive(Clone, Copy, Debug, PartialEq)]
enum LitR {
    Const(u64),
    /// `c + s·x`, x by `XOf`, exact in the integers.
    Aff(XOf, i128, i128),
    /// No recipe fits the training instances (or one instance only and they vary later).
    None,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum XOf {
    Label,
    Walk,
    Plan,
    COrd,
}

/// One training instance of a key's literal lanes.
struct TInst {
    slots: Vec<u64>,
    x: [i128; 4],
}

/// A per-item value's source in a frozen template.
#[derive(Clone, Copy)]
enum Src {
    /// Base `k` (0 own, 1 B3L, 2 B2L) + payload.
    Anchor(u8, u64),
    /// An import (3 carried, 4 answer, 5 front end) at payload.
    Imp(u8, u64),
    /// The group's j-th plan-function literal.
    Var(u32),
}

/// One frozen item of a macro: template, repeats, its per-item value sources.
struct FItem {
    tmpl: usize,
    n: u32,
    srcs: Vec<Src>,
    /// Leaves per repeat (for the reference only).
    per: usize,
}

/// A frozen macro: its items, its record (sizes, outputs), its plan-function literal recipes.
struct Frozen {
    items: Vec<FItem>,
    rec: Arc<GroupRec>,
    vars: Vec<LitR>,
    /// Per literal slot: its recipe (for the literal-lane check).
    slot_rec: Vec<LitR>,
    nodes: usize,
}

fn x_of(r: &LitR, x: &[i128; 4]) -> Option<u64> {
    match *r {
        LitR::Const(v) => Some(v),
        LitR::Aff(k, c, s) => {
            let xi = x[k as usize];
            u64::try_from(c + s * xi).ok()
        }
        LitR::None => None,
    }
}

/// Fits one literal position over the training instances.
fn fit(vals: &[(u64, [i128; 4])]) -> LitR {
    let v0 = vals[0].0;
    if vals.iter().all(|v| v.0 == v0) {
        return LitR::Const(v0);
    }
    for k in [XOf::Label, XOf::Walk, XOf::Plan, XOf::COrd] {
        let ki = k as usize;
        let (a, xa) = (vals[0].0 as i128, vals[0].1[ki]);
        let Some(b) = vals.iter().find(|v| v.1[ki] != xa) else {
            continue;
        };
        let (dv, dx) = (b.0 as i128 - a, b.1[ki] - xa);
        if dv % dx != 0 {
            continue;
        }
        let s = dv / dx;
        let c = a - s * xa;
        if vals.iter().all(|v| v.0 as i128 == c + s * v.1[ki]) {
            return LitR::Aff(k, c, s);
        }
    }
    LitR::None
}

/// Freezes one macro: the record's leaves in recipe form, literal lanes by recipe, compressed
/// kind-exactly, then its templates and reductions (appended to `tmpls` / `reds`, deduplicated by
/// `tix`).
fn freeze(
    rec: &Arc<GroupRec>,
    slot_rec: &[LitR],
    romv: &HashMap<u128, Arc<Body>>,
    tmpls: &mut Vec<Tmpl>,
    reds: &mut Vec<Red>,
    tix: &mut HashMap<[u8; 32], usize>,
    pmax: usize,
) -> Result<Frozen, String> {
    // Leaves in recipe form.
    let mut leaves: Vec<(u128, Vec<Kd>, Vec<u64>)> = Vec::with_capacity(rec.leaves());
    let mut slot = 0usize;
    let mut vars: Vec<LitR> = Vec::new();
    for run in &rec.runs {
        for q in 0..run.count as i64 {
            let mut kd = Vec::with_capacity(run.base.len());
            let mut pl = Vec::with_capacity(run.base.len());
            for (r, &d) in run.base.iter().zip(&run.stride) {
                let (k, p) = match rc_moved(r, d.wrapping_mul(q)) {
                    Rc::Own(o) => (0, o),
                    Rc::B3(o) => (1, o),
                    Rc::B2(o) => (2, o),
                    Rc::Carried(i) => (3, i as u64),
                    Rc::Answer(i) => (4, i as u64),
                    Rc::FrontEnd(o) => (5, o),
                    Rc::Val(v) => (6, v),
                    Rc::Aff(..) => return Err("a fitted word in a macro".into()),
                    Rc::Slot(_) => {
                        let lr = slot_rec
                            .get(slot)
                            .copied()
                            .ok_or("fewer literal recipes than slots")?;
                        slot += 1;
                        match lr {
                            LitR::Const(v) => (7, v),
                            other => {
                                vars.push(other);
                                (8 + vars.len() as u32 - 1, 0)
                            }
                        }
                    }
                };
                kd.push(k);
                pl.push(p);
            }
            leaves.push((run.body, kd, pl));
        }
    }
    if slot != slot_rec.len() {
        return Err(format!(
            "{} literal recipes for {slot} slots",
            slot_rec.len()
        ));
    }
    // Kind-exact affine runs: the class is (body, kinds).
    let class_of = |b: u128, kd: &[Kd]| -> u128 {
        let mut h = Fh(0xc1a5, kd.len() as u64);
        h.u(b as u64);
        h.u((b >> 64) as u64);
        for k in kd {
            h.u(*k as u64);
        }
        h.fin()
    };
    let per: Vec<(u128, &[u64])> = leaves
        .iter()
        .map(|(b, kd, pl)| (class_of(*b, kd), pl.as_slice()))
        .collect();
    let ents = affine_runs(&per, |p| p.0, |p| p.1);
    let mut ar = Arena::default();
    let mut tok_kinds: Vec<Vec<Kd>> = Vec::with_capacity(ents.len());
    let seq: Vec<u32> = ents
        .iter()
        .map(|e| {
            let t = ar.tok(e);
            let (b, kd, _) = &leaves[e.first_seg];
            if let Kind::Tok { body, .. } = &mut ar.nodes[t as usize].kind {
                *body = *b;
            }
            tok_kinds.push(kd.clone());
            t
        })
        .collect();
    let (top, offs) = compress(&mut ar, &seq, &[], pmax);
    // Lossless check (recipe form): the expansion equals the recipe leaves.
    {
        let mut ex: Vec<(u128, Vec<u64>)> = Vec::with_capacity(leaves.len());
        for &tn in &top {
            let nl = ar.nodes[tn as usize].nl;
            let lanes = ar.lanes_of(tn).to_vec();
            let mut extra = vec![0i64; nl];
            expand_node(&ar, tn, &lanes, &mut extra, &mut ex);
        }
        if ex.len() != leaves.len()
            || ex
                .iter()
                .zip(&leaves)
                .any(|(a, b)| a.0 != b.0 || a.1 != b.2)
        {
            return Err("the frozen expansion differs from the record".into());
        }
    }
    let mut items = Vec::with_capacity(top.len());
    for (&tn, &o) in top.iter().zip(&offs) {
        let node = &ar.nodes[tn as usize];
        let (kids, n, delta): (Option<Vec<u32>>, u32, Vec<i64>) = match &node.kind {
            Kind::Tok { count, stride, .. } => (None, *count, stride.clone()),
            Kind::Rep { kids, n, delta, .. } => (Some(kids.clone()), *n, delta.clone()),
        };
        let lanes = ar.lanes_of(tn).to_vec();
        let mut pos = Vec::new();
        lane_positions(&ar, tn, o as usize, &mut pos);
        let mut kinds: Vec<Kd> = Vec::with_capacity(lanes.len());
        for t in pos {
            kinds.extend_from_slice(&tok_kinds[t]);
        }
        assert_eq!(kinds.len(), lanes.len());
        let mut t = match &kids {
            None => {
                let Kind::Tok { body, .. } = &node.kind else {
                    unreachable!()
                };
                let nl = node.nl;
                let mut t = Tmpl {
                    bodies: vec![*body],
                    woff: vec![0, nl as u32],
                    lane: (0..nl as u32).collect(),
                    cst_off: vec![0; nl],
                    first: Vec::new(),
                    rows: [0; NUM_CHIPS],
                    nl,
                };
                let r = romv
                    .get(body)
                    .ok_or_else(|| format!("body {body:x} not in the ROM"))?
                    .rows;
                t.first.push([0; NUM_CHIPS]);
                t.first.push(r);
                for c in 0..NUM_CHIPS {
                    t.rows[c] = r[c] as u64;
                }
                t
            }
            Some(k) => tmpl_of(&ar, k, romv),
        };
        // A front-end lane counts down: its in-template offsets and deltas flip sign.
        let mut delta = delta;
        for li in 0..t.lane.len() {
            if kinds[t.lane[li] as usize] == 5 {
                t.cst_off[li] = -t.cst_off[li];
            }
        }
        for (l, d) in delta.iter_mut().enumerate() {
            if kinds[l] == 5 {
                *d = -*d;
            }
        }
        // The reduction, frozen from the kinds: an anchor per base kind (its first lane), every
        // other lane of that kind relative to it; values and constant literals constants;
        // imports and plan-function literals per item.
        let mut map = Vec::with_capacity(lanes.len());
        let mut srcs: Vec<Src> = Vec::new();
        let mut anchor: [Option<(u64, u32)>; 3] = [None; 3];
        for (l, &k) in kinds.iter().enumerate() {
            let p = lanes[l];
            map.push(match k {
                0..=2 => match anchor[k as usize] {
                    None => {
                        anchor[k as usize] = Some((p, srcs.len() as u32));
                        srcs.push(Src::Anchor(k as u8, p));
                        RL::Expl(srcs.len() as u32 - 1)
                    }
                    Some((pa, ra)) => {
                        RL::Rel(ra, diff(pa, p).ok_or("an anchor offset past i64")?)
                    }
                },
                3..=5 => {
                    srcs.push(Src::Imp(k as u8, p));
                    RL::Expl(srcs.len() as u32 - 1)
                }
                6 | 7 => RL::Const(p),
                j => {
                    srcs.push(Src::Var(j - 8));
                    RL::Expl(srcs.len() as u32 - 1)
                }
            });
        }
        // Dedup: the template's leaves, offsets, rows, reduction and deltas.
        let mut v = b"kcreplay frozen template v1".to_vec();
        for b in &t.bodies {
            v.extend_from_slice(&b.to_le_bytes());
        }
        for x in &t.woff {
            v.extend_from_slice(&x.to_le_bytes());
        }
        for x in &t.lane {
            v.extend_from_slice(&x.to_le_bytes());
        }
        for x in &t.cst_off {
            v.extend_from_slice(&x.to_le_bytes());
        }
        for r in &map {
            match r {
                RL::Const(c) => {
                    v.push(0);
                    v.extend_from_slice(&c.to_le_bytes());
                }
                RL::Rel(a, c) => {
                    v.push(1);
                    v.extend_from_slice(&a.to_le_bytes());
                    v.extend_from_slice(&c.to_le_bytes());
                }
                RL::Expl(x) => {
                    v.push(2);
                    v.extend_from_slice(&x.to_le_bytes());
                }
            }
        }
        for d in &delta {
            v.extend_from_slice(&d.to_le_bytes());
        }
        let id = *blake3::hash(&v).as_bytes();
        let per = t.bodies.len();
        let ti = match tix.get(&id) {
            Some(&i) => i,
            None => {
                tmpls.push(t);
                reds.push(Red {
                    map,
                    nred: srcs.len(),
                    dfold: true,
                    delta,
                });
                tix.insert(id, tmpls.len() - 1);
                tmpls.len() - 1
            }
        };
        items.push(FItem {
            tmpl: ti,
            n,
            srcs,
            per,
        });
    }
    Ok(Frozen {
        items,
        rec: rec.clone(),
        vars,
        slot_rec: slot_rec.to_vec(),
        nodes: ar.nodes.len(),
    })
}

/// The expansion of a replayed item (template, reduction, per-item values) as (body, words).
fn expand_item(t: &Tmpl, r: &Red, n: u32, red: &[u64], out: &mut Vec<(u128, Vec<u64>)>) {
    let lane_v = |l: usize| -> u64 {
        match r.map[l] {
            RL::Const(v) => v,
            RL::Rel(a, k) => red[a as usize].wrapping_add(k as u64),
            RL::Expl(x) => red[x as usize],
        }
    };
    for q in 0..n as i64 {
        for (li_leaf, b) in t.bodies.iter().enumerate() {
            let (w0, w1) = (t.woff[li_leaf] as usize, t.woff[li_leaf + 1] as usize);
            let words: Vec<u64> = (w0..w1)
                .map(|li| {
                    let l = t.lane[li] as usize;
                    lane_v(l)
                        .wrapping_add(t.cst_off[li] as u64)
                        .wrapping_add((r.delta[l].wrapping_mul(q)) as u64)
                })
                .collect();
            out.push((*b, words));
        }
    }
}

#[test]
#[ignore]
fn kcreplay() {
    use super::super::super::tests::{load_rom, read_jobs_from, statement_and_map};
    let env_n = |k: &str, d: usize| -> usize {
        std::env::var(k)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(d)
    };
    let jobs = read_jobs_from(&std::env::var("KC_JOBS").expect("KC_JOBS"));
    let workers = env_n("KC_WORKERS", 12);
    let reps = env_n("KC_REPS", 5);
    let ntrain = env_n("KC_TRAIN", 3);
    let pmax = env_n("KC_PMAX", 256);
    let tlog = env_n("KC_TLOG", 22);
    let do_eval = !std::env::var("KC_EVAL").is_ok_and(|v| v == "0");
    let mask = mult_mask();
    let loaded = load_rom(&std::env::var("KC_ROM").expect("KC_ROM")).expect("the ROM");
    let rom: Rom = Mutex::new(loaded);
    let dmap: DMap = Mutex::new(IdMap::default());
    let memo: Memo = Mutex::new(HashMap::new());
    let scratch = Mutex::new(Vec::new());
    let macros = parse_macros(&std::fs::read(std::env::var("KC_MACROS").expect("KC_MACROS")).unwrap())
        .expect("the release macros");
    println!(
        "KC macros: {} records, digest {}",
        macros.recs.len(),
        macros.digest[..6]
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    );
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()
        .unwrap();
    let pool1 = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    // One oracle walk (every group emitted) of a job.
    struct Oracle {
        block: u64,
        plan: WhirBlockPlan,
        table: &'static ShapeTable,
        parts: WalkParts,
        flats: Vec<Flat>,
        keys: Vec<String>,
        classes: Vec<char>,
        groups: Vec<usize>,
    }
    let oracle_of = |block: u64, elf_path: &str, proof: &str| -> Option<Oracle> {
        let elf = std::fs::read(elf_path).expect("elf");
        let table: &'static ShapeTable = Box::leak(Box::new(
            ShapeTable::from_release(&elf).expect("shape table"),
        ));
        let (stm, map) = statement_and_map(std::path::Path::new(proof));
        if map.is_some() {
            println!("KC {block}: a range file, skipped (closed programs only in this build)");
            return None;
        }
        let ctx = Ctx {
            rom: &rom,
            dmap: &dmap,
            memo: &memo,
            mask: &mask,
            table,
            scratch: &scratch,
            learn: false,
            lean: false,
            disk: Disk::None,
            capture: false,
        };
        use super::super::super::super::whir_block::s2::SHAPES;
        SHAPES.with(|s| s.set(Some(table)));
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = super::super::super::super::proof::block_base_options_under(&format.zf);
        let plan = super::super::super::super::levels::level_plan_with(
            elf.as_slice().into(),
            &opts,
            &format,
            stm.view(),
            super::super::super::super::whir_block::PreparedRootsFrom::Commit,
            None,
            false,
        )
        .expect("plan");
        SHAPES.with(|s| s.set(None));
        let classes = plan.leaf_classes_for_test();
        let groups = plan.s2_groups_of(PartsOf::Closed).expect("groups");
        let (parts, flats, keys) = pool.install(|| {
            let mut st = Stats::default();
            let parts = walk_parts(&ctx, &plan, PartsOf::Closed, workers, &mut st).expect("walk");
            let mut st2 = Stats::default();
            let flats = expand_parts(&parts, workers, &mut st2);
            (parts, flats, st.keys)
        });
        Some(Oracle {
            block,
            plan,
            table,
            parts,
            flats,
            keys,
            classes,
            groups,
        })
    };
    let xs_of = |o: &Oracle, i: usize| -> [i128; 4] {
        let cord = o.classes[..i].iter().filter(|c| **c == 'C').count();
        [
            o.plan.commit_label(o.groups[i]) as i128,
            i as i128,
            o.groups[i] as i128,
            cord as i128,
        ]
    };
    // 1. Training: the literal lanes of every K / C instance in the first `ntrain` jobs.
    let mut train: HashMap<String, Vec<TInst>> = HashMap::new();
    for (block, elf, proof) in jobs.iter().take(ntrain) {
        let Some(o) = oracle_of(*block, elf, proof) else {
            continue;
        };
        for (i, g) in o.parts.groups.iter().enumerate() {
            if !matches!(o.classes.get(i), Some('K' | 'C')) {
                continue;
            }
            train.entry(o.keys[i].clone()).or_default().push(TInst {
                slots: g.rec.slots.clone(),
                x: xs_of(&o, i),
            });
        }
        println!("KC train {block}: {} keys so far", train.len());
    }
    // 2. Freeze every K / C macro whose key the training saw (outside the timer).
    let romv: HashMap<u128, Arc<Body>> = rom
        .lock()
        .unwrap()
        .iter()
        .filter_map(|(h, b)| b.as_ref().map(|b| (*h, Arc::clone(b))))
        .collect();
    let t_fr = Instant::now();
    let mut ftmpls: Vec<Tmpl> = Vec::new();
    let mut freds: Vec<Red> = Vec::new();
    let mut tix: HashMap<[u8; 32], usize> = HashMap::new();
    let mut frozen: HashMap<String, Frozen> = HashMap::new();
    let mut recipe_census: HashMap<String, usize> = HashMap::new();
    let mut mkeys: Vec<&String> = macros.recs.keys().collect();
    mkeys.sort();
    for key in mkeys {
        let rec = &macros.recs[key];
        if !matches!(macro_key_class(key), Some('K' | 'C')) {
            continue;
        }
        let nslots = rec.slot_words();
        let slot_rec: Vec<LitR> = match train.get(key) {
            Some(ins) if ins.iter().all(|t| t.slots.len() == nslots) => (0..nslots)
                .map(|j| {
                    let vals: Vec<(u64, [i128; 4])> =
                        ins.iter().map(|t| (t.slots[j], t.x)).collect();
                    fit(&vals)
                })
                .collect(),
            Some(_) => {
                println!("KC freeze {key}: training slot counts differ from the macro's");
                continue;
            }
            None => {
                *recipe_census.entry("macro key not in training".into()).or_default() += 1;
                continue;
            }
        };
        for r in &slot_rec {
            let k = match r {
                LitR::Const(_) => "const".to_string(),
                LitR::Aff(x, _, s) => format!("aff {x:?} slope {s}"),
                LitR::None => "NO RECIPE".into(),
            };
            *recipe_census.entry(k).or_default() += 1;
        }
        let ntrain_inst = train[key].len();
        match freeze(rec, &slot_rec, &romv, &mut ftmpls, &mut freds, &mut tix, pmax) {
            Ok(f) => {
                println!(
                    "KC freeze {}: {} leaves -> {} items ({} nodes), {} plan-function literals, {} training instances",
                    &key[..key.len().min(60)],
                    rec.leaves(),
                    f.items.len(),
                    f.nodes,
                    f.vars.len(),
                    ntrain_inst
                );
                frozen.insert(key.clone(), f);
            }
            Err(e) => println!("KC freeze {key}: REFUSED {e}"),
        }
    }
    let mut rc: Vec<_> = recipe_census.into_iter().collect();
    rc.sort();
    println!(
        "KC frozen {} macros, {} templates in {:.0} ms (outside the timer); literal recipes {rc:?}",
        frozen.len(),
        ftmpls.len(),
        t_fr.elapsed().as_secs_f64() * 1e3
    );
    // 3. Every job: replay (timed) and checks (outside the timer).
    for (ji, (block, elf, proof)) in jobs.iter().enumerate() {
        let Some(o) = oracle_of(*block, elf, proof) else {
            continue;
        };
        let sample = if ji < ntrain { "IN-SAMPLE" } else { "OUT-OF-SAMPLE" };
        use super::super::super::super::whir_block::s2::SHAPES;
        SHAPES.with(|s| s.set(Some(o.table)));
        // The front (outside the timer: the reserve's share), its release hash.
        let t_front = Instant::now();
        let mut bf = o.plan.closed_block_builder();
        let mut at0 = 0u32;
        hook::ON.with(|x| x.set(true));
        hook::N.with(|n| n.set(0));
        hook::MARKS.with(|m| m.borrow_mut().clear());
        let front = o
            .plan
            .s2_emit_front_of(PartsOf::Closed, &mut bf, &mut at0)
            .expect("front");
        hook::ON.with(|x| x.set(false));
        let front_marks = hook::MARKS.with(|m| std::mem::take(&mut *m.borrow_mut()));
        let front_piece = bf.seal();
        let front_end = front_piece.end_addr;
        let release_pos = front_marks
            .iter()
            .find(|m| m.1 == "release_end")
            .map(|m| m.0)
            .expect("release mark");
        let rel = {
            let mut h = Fh(0x7e1, release_pos as u64);
            for ins in &front_piece.instrs[..release_pos] {
                if let Instr::Const { out, value, .. } = ins {
                    h.u(out.0);
                    for v in value {
                        h.u(canon(v));
                    }
                }
            }
            h.fin()
        };
        let (fp3, fp2) = b_prefix(&front_piece.instrs);
        let (front_b3, front_b2) = (*fp3.last().unwrap() as u64, *fp2.last().unwrap() as u64);
        let front_ms = t_front.elapsed().as_secs_f64() * 1e3;
        assert_eq!(front_end, o.parts.front_end, "front end");
        // F / W / P sizes: the input from their own derivation (here the oracle's).
        let sizes_in: Vec<(u64, u64, u64)> = o
            .parts
            .groups
            .iter()
            .map(|g| (g.rec.addrs, g.rec.b3, g.rec.b2))
            .collect();
        let ng = o.groups.len();
        let is_kc: Vec<bool> = (0..ng)
            .map(|i| matches!(o.classes.get(i), Some('K' | 'C')))
            .collect();
        // The replay, 1 thread, best of `reps`.
        struct Out {
            items: Vec<It>,
            /// Per K / C group: its first item, its item count, its bases.
            gitems: Vec<(usize, usize, usize, u64, u64, u64)>,
            outputs: Vec<(u64, u64)>,
            uncovered: Vec<(usize, String)>,
        }
        let mut best = [f64::MAX; 4];
        let mut out: Option<Out> = None;
        for _ in 0..reps {
            let (o2, ph) = pool1.install(|| {
                SHAPES.with(|s| s.set(Some(o.table)));
                let mut ph = [0f64; 4];
                let t0 = Instant::now();
                let mut items: Vec<It> = Vec::with_capacity(70_000);
                let mut gitems = Vec::new();
                let mut outputs: Vec<(u64, u64)> = Vec::new();
                let mut uncovered = Vec::new();
                let (mut f, mut b3, mut b2) = (front_end, front_b3, front_b2);
                let mut vals: Vec<u64> = Vec::new();
                for i in 0..ng {
                    let g = o.groups[i];
                    if !is_kc[i] {
                        let s = sizes_in[i];
                        f += s.0;
                        b3 += s.1;
                        b2 += s.2;
                        continue;
                    }
                    let tk = Instant::now();
                    let key = format!("{}|rel{rel:x}", o.plan.s2_group_key(g).expect("key"));
                    ph[1] += tk.elapsed().as_secs_f64() * 1e3;
                    let Some(fz) = frozen.get(&key) else {
                        uncovered.push((i, key));
                        let s = sizes_in[i];
                        f += s.0;
                        b3 += s.1;
                        b2 += s.2;
                        continue;
                    };
                    let ta = Instant::now();
                    let (carried, answers, _hinted_end) =
                        o.plan.s2_group_args(&front, g).expect("args");
                    ph[2] += ta.elapsed().as_secs_f64() * 1e3;
                    let label = o.plan.commit_label(g) as i128;
                    let cord = o.classes[..i].iter().filter(|c| **c == 'C').count() as i128;
                    let x = [label, i as i128, g as i128, cord];
                    vals.clear();
                    for r in &fz.vars {
                        vals.push(x_of(r, &x).unwrap_or(u64::MAX));
                    }
                    let first = items.len();
                    let base = [f, b3, b2];
                    for fi in &fz.items {
                        let red: Vec<u64> = fi
                            .srcs
                            .iter()
                            .map(|s| match *s {
                                Src::Anchor(k, p) => base[k as usize].wrapping_add(p),
                                Src::Imp(3, p) => carried[p as usize],
                                Src::Imp(4, p) => answers[p as usize],
                                Src::Imp(_, p) => front_end - p,
                                Src::Var(j) => vals[j as usize],
                            })
                            .collect();
                        items.push(It {
                            tmpl: fi.tmpl,
                            n: fi.n,
                            lanes: Vec::new(),
                            delta: Vec::new(),
                            leaf0: 0,
                            per: fi.per,
                            kinds: Vec::new(),
                            red,
                        });
                    }
                    for &(nn, dd) in &fz.rec.outputs {
                        outputs.push((f + nn, f + dd));
                    }
                    gitems.push((i, first, items.len() - first, f, b3, b2));
                    f += fz.rec.addrs;
                    b3 += fz.rec.b3;
                    b2 += fz.rec.b2;
                }
                ph[0] = t0.elapsed().as_secs_f64() * 1e3;
                (
                    Out {
                        items,
                        gitems,
                        outputs,
                        uncovered,
                    },
                    ph,
                )
            });
            if ph[0] < best[0] {
                best = ph;
            }
            out = Some(o2);
        }
        SHAPES.with(|s| s.set(None));
        let mut out = out.unwrap();
        let nkc = is_kc.iter().filter(|x| **x).count();
        let kc_leaves: usize = (0..ng).filter(|&i| is_kc[i]).map(|i| o.flats[i + 1].len()).sum();
        println!(
            "KC {block} {sample}: REPLAY 1 thread best of {reps}: {:.3} ms (keys {:.3}, args {:.3}) | {} K/C groups, {} replayed, {} uncovered | {} items, {} leaves | front {:.1} ms (outside)",
            best[0],
            best[1],
            best[2],
            nkc,
            out.gitems.len(),
            out.uncovered.len(),
            out.items.len(),
            kc_leaves,
            front_ms
        );
        for (i, k) in &out.uncovered {
            println!("KC {block} UNCOVERED group {i} ({}): {}", o.classes[*i], &k[..k.len().min(160)]);
        }
        // Checks, per group.
        let (mut st_eq, mut st_df, mut li_eq, mut li_df) = (0usize, 0usize, 0usize, 0usize);
        let (mut out_eq, mut out_df, mut sz_eq, mut sz_df, mut rec_eq, mut rec_df) =
            (0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
        let mut leaf_at = vec![0usize; ng + 2];
        {
            let mut acc = 0usize;
            for (pi, fl) in o.flats.iter().enumerate() {
                leaf_at[pi] = acc;
                acc += fl.len();
            }
        }
        let mut first_bad: Vec<String> = Vec::new();
        let mut oi = 0usize;
        for &(i, first, cnt, f, b3, b2) in &out.gitems {
            let og = &o.parts.groups[i];
            let fz = &frozen[&o.keys[i]];
            // Bases and sizes (the premises' inputs: one writer an address, the sink, reads below
            // the frontier all follow from the expanded leaves and these).
            let sizes_ok = (f, b3, b2) == (og.f, og.b3, og.b2)
                && (fz.rec.addrs, fz.rec.b3, fz.rec.b2) == (og.rec.addrs, og.rec.b3, og.rec.b2);
            if sizes_ok {
                sz_eq += 1;
            } else {
                sz_df += 1;
                first_bad.push(format!("group {i}: bases or sizes differ"));
            }
            let rec_ok = fz.rec.runs == og.rec.runs
                && fz.rec.unread == og.rec.unread
                && fz.rec.front_reads == og.rec.front_reads;
            if rec_ok {
                rec_eq += 1;
            } else {
                rec_df += 1;
            }
            // Ordered outputs.
            let mine = &out.outputs[oi..oi + fz.rec.outputs.len()];
            oi += fz.rec.outputs.len();
            let want: Vec<(u64, u64)> =
                og.rec.outputs.iter().map(|&(n, d)| (og.f + n, og.f + d)).collect();
            if mine == want.as_slice() {
                out_eq += 1;
            } else {
                out_df += 1;
                first_bad.push(format!("group {i}: outputs differ"));
            }
            // Expanded structure and literal lanes.
            let mut ex: Vec<(u128, Vec<u64>)> = Vec::new();
            for it in &mut out.items[first..first + cnt] {
                let t = &ftmpls[it.tmpl];
                expand_item(t, &freds[it.tmpl], it.n, &it.red, &mut ex);
            }
            let fl = &o.flats[i + 1];
            // The oracle's literal positions (Slot recipes) per word.
            let mut lit_pos: Vec<bool> = Vec::with_capacity(fl.words.len());
            for r in &og.rec.runs {
                for _ in 0..r.count {
                    for x in &r.base {
                        lit_pos.push(matches!(x, Rc::Slot(_)));
                    }
                }
            }
            if ex.len() != fl.len() {
                st_df += 1;
                first_bad.push(format!("group {i}: {} leaves vs {}", ex.len(), fl.len()));
                continue;
            }
            let mut sbad = false;
            let mut lbad = 0usize;
            let mut wi = 0usize;
            for (k, (b, w)) in ex.iter().enumerate() {
                let ow = fl.words_of(k);
                if *b != fl.bodies[k] || w.len() != ow.len() {
                    sbad = true;
                    break;
                }
                for (x, y) in w.iter().zip(ow) {
                    if lit_pos.get(wi).copied().unwrap_or(false) {
                        if x == y {
                            li_eq += 1;
                        } else {
                            li_df += 1;
                            lbad += 1;
                            if first_bad.len() < 30 {
                                first_bad.push(format!(
                                    "group {i} ({}): literal at leaf {k} = {x}, emitted {y}",
                                    o.classes[i]
                                ));
                            }
                        }
                    } else if x != y {
                        sbad = true;
                        if first_bad.len() < 30 {
                            first_bad.push(format!(
                                "group {i} ({}): word at leaf {k} = {x}, emitted {y}",
                                o.classes[i]
                            ));
                        }
                    }
                    wi += 1;
                }
            }
            let _ = lbad;
            if sbad {
                st_df += 1;
            } else {
                st_eq += 1;
            }
            // The reference's leaf map (outside the timer).
            let mut l0 = leaf_at[i + 1];
            for it in &mut out.items[first..first + cnt] {
                it.leaf0 = l0;
                l0 += it.per * it.n as usize;
            }
        }
        println!(
            "KC {block} {sample}: CHECK structure EQUAL {st_eq} / DIFFER {st_df} groups | literal lanes EQUAL {li_eq} / DIFFER {li_df} words | ordered outputs EQUAL {out_eq} / DIFFER {out_df} | bases + sizes EQUAL {sz_eq} / DIFFER {sz_df} | macro record = emitted record (runs, unread, front reads) {rec_eq} / {}",
            rec_eq + rec_df
        );
        for s in first_bad.iter().take(20) {
            println!("KC {block} BAD {s}");
        }
        if !do_eval || out.items.is_empty() {
            continue;
        }
        // The evaluator on the replayed items (K and C together), EQUAL to the reference.
        let mut per_all: Vec<(u128, &[u64])> = Vec::new();
        for fl in &o.flats {
            for k in 0..fl.len() {
                per_all.push((fl.bodies[k], fl.words_of(k)));
            }
        }
        let sub = &out.items;
        let lay_items: Vec<Item> = sub
            .iter()
            .enumerate()
            .map(|(i, it)| Item {
                rows: ftmpls[it.tmpl].rows,
                count: it.n,
                e: i as u32,
            })
            .collect();
        let rows_c: Vec<u64> = (0..NUM_CHIPS)
            .map(|c| {
                sub.iter()
                    .map(|it| ftmpls[it.tmpl].rows[c] * it.n as u64)
                    .sum()
            })
            .collect();
        let tabs_of = |c: usize| -> Vec<(u64, usize)> {
            let r = rows_c[c];
            let mut v = Vec::new();
            let mut from = 0u64;
            while from < r {
                let n = (r - from).min(1u64 << tlog);
                v.push((from, log2_ceil(n as usize)));
                from += 1u64 << tlog;
            }
            v
        };
        let jobs_of = |pages: &[Vec<super::super::super::Page>]| -> Vec<(usize, usize, Vec<super::super::super::Page>)> {
            let mut jobs = Vec::new();
            for c in 0..NUM_CHIPS {
                if pages[c].is_empty() {
                    continue;
                }
                let tabs = tabs_of(c);
                let mut outp: Vec<Vec<super::super::super::Page>> = vec![Vec::new(); tabs.len()];
                let mut stack: Vec<super::super::super::Page> = Vec::new();
                for p in &pages[c] {
                    stack.push(*p);
                    while let Some(mut q) = stack.pop() {
                        let sz = (q.k + q.d) as usize;
                        if sz > tlog {
                            if q.k > 0 {
                                q.k -= 1;
                                let mut q2 = q;
                                q2.q0 += 1 << q.k;
                                q2.offset += 1u64 << (q.k + q.d);
                                stack.push(q2);
                                stack.push(q);
                            } else {
                                q.d -= 1;
                                let mut q2 = q;
                                q2.start += 1 << q.d;
                                q2.offset += 1u64 << q.d;
                                stack.push(q2);
                                stack.push(q);
                            }
                            continue;
                        }
                        let t = (q.offset >> tlog) as usize;
                        q.offset -= tabs[t].0;
                        outp[t].push(q);
                    }
                }
                for (t, ps) in outp.into_iter().enumerate() {
                    jobs.push((c, t, ps));
                }
            }
            jobs
        };
        let point_of = |c: usize, t: usize| -> Vec<FEE> {
            super::super::super::random_point(
                tabs_of(c)[t].1,
                *block ^ ((c as u64) << 40) ^ ((t as u64) << 32) ^ 0xd1,
            )
        };
        let mut best_e = f64::MAX;
        let mut vals_r: Vec<Vec<FEE>> = Vec::new();
        for _ in 0..reps {
            let mut ph = [0f64; 3];
            let (lay_ms, v) = pool1.install(|| {
                let t = Instant::now();
                let pages: Vec<Vec<super::super::super::Page>> = (0..NUM_CHIPS)
                    .map(|c| layout_items_chip(&lay_items, c))
                    .collect();
                let jobs = jobs_of(&pages);
                let lay_ms = t.elapsed().as_secs_f64() * 1e3;
                let mut v = Vec::new();
                for (c, t, ps) in &jobs {
                    let pt = point_of(*c, *t);
                    let (r, _) = eval_rel(
                        *c,
                        sub,
                        &ftmpls,
                        &freds,
                        ps,
                        &romv,
                        &pt,
                        mask[*c].len(),
                        &mut ph,
                    );
                    v.push(r);
                }
                (lay_ms, v)
            });
            let tot = lay_ms + (ph[0] + ph[1] + ph[2]) / 1e6;
            if tot < best_e {
                best_e = tot;
            }
            vals_r = v;
        }
        let pages: Vec<Vec<super::super::super::Page>> = (0..NUM_CHIPS)
            .map(|c| layout_items_chip(&lay_items, c))
            .collect();
        let jobs = jobs_of(&pages);
        let (mut eq, mut df) = (0usize, 0usize);
        pool.install(|| {
            for (ji2, (c, t, ps)) in jobs.iter().enumerate() {
                let want = reference(
                    *c,
                    sub,
                    &ftmpls,
                    ps,
                    &per_all,
                    &romv,
                    &point_of(*c, *t),
                    mask[*c].len(),
                );
                if want == vals_r[ji2] {
                    eq += 1;
                } else {
                    df += 1;
                }
            }
        });
        println!(
            "KC {block} {sample}: EVAL K+C replayed items, 1 thread best of {reps}: {best_e:.2} ms | reference: EQUAL {eq} / DIFFER {df} tables"
        );
    }
}
