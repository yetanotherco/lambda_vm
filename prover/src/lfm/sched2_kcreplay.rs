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

use super::super::super::super::builder::kc_piece::{PieceLib, PieceMode};
use super::super::super::super::kc_shape::{AffId, KcShape};
use super::super::super::super::verifier_key::KeyDigest;
use super::super::super::super::whir_block::kc::KcVerdict;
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
    /// `c + ((label >> 8j) mod 2^(8m)) << 8t` (wrapping): `m` of the label's little-endian bytes
    /// from byte `j`, placed at byte `t` of a word (the commit label absorbed as bytes).
    LabelBytes(u64, u8, u8, u8),
    /// No recipe fits the training instances (or one instance only and they vary later).
    None,
    /// A derived recipe ([`DLit`], by index): no training.
    Derived(u32),
}

/// A literal lane derived from the emitter at release (no training): its value is `k` plus the
/// commit label's little-endian bytes `i` placed at byte `pos` (`lab`), the fork's native index's
/// bytes likewise (`fork`), and the timestamp base of the group's `ts`-th CPU table. The byte
/// places and the table come from emitter runs at release with the absorbed label / fork index /
/// one CPU base moved (`census_hook::OVR_*`); the values at replay from the plan's own functions
/// (`commit_label`, the group index, `cpu::timestamp_bases`).
#[derive(Clone, Debug)]
struct DLit {
    k: u64,
    lab: Vec<(u8, u8)>,
    fork: Vec<(u8, u8)>,
    /// Stage 1: an affine lane (`kc_shape::affine_lanes`, its id an `AffId`), the group's own shape constant that carries a CPU table's
    /// timestamp base (`cpu_start` included: the AIR's own), by its index among the classifier's
    /// lanes and its id (checked at replay). No name lookup, no recomputed base.
    ts: Option<(u32, AffId)>,
}

fn dlit_value(d: &DLit, label: u64, g: u64, lanes: &[(AffId, [u64; 4])]) -> u64 {
    let mut v = d.k;
    for &(pos, i) in &d.lab {
        v = v.wrapping_add(((label >> (8 * i as u32)) & 0xff) << (8 * pos as u32));
    }
    for &(pos, i) in &d.fork {
        v = v.wrapping_add(((g >> (8 * i as u32)) & 0xff) << (8 * pos as u32));
    }
    if let Some((a, id)) = d.ts {
        match lanes.get(a as usize) {
            Some((at, lane)) if *at == id => v = v.wrapping_add(lane[0]),
            _ => return u64::MAX,
        }
    }
    v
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
    /// A per-item constant (a value its template does not share).
    Val(u64),
}

/// One frozen item of a macro: template, repeats, its per-item value sources.
struct FItem {
    tmpl: usize,
    n: u32,
    srcs: Vec<Src>,
    /// Leaves per repeat (for the reference only).
    per: usize,
    /// The item's deltas when its template does not fold them.
    delta: Option<Vec<i64>>,
}

/// A frozen macro: its items, its record (sizes, outputs), its plan-function literal recipes.
struct Frozen {
    items: Vec<FItem>,
    rec: Arc<GroupRec>,
    vars: Vec<LitR>,
    /// Per literal slot: its recipe (for the literal-lane check).
    #[allow(dead_code)]
    slot_rec: Vec<LitR>,
    #[allow(dead_code)]
    nodes: usize,
}

fn x_of(r: &LitR, x: &[i128; 4]) -> Option<u64> {
    match *r {
        LitR::Const(v) => Some(v),
        LitR::Aff(k, c, s) => {
            let xi = x[k as usize];
            u64::try_from(c + s * xi).ok()
        }
        LitR::LabelBytes(c, j, m, t) => Some(label_bytes(c, j, m, t, x[0])),
        LitR::None => None,
        LitR::Derived(_) => None,
    }
}

fn label_bytes(c: u64, j: u8, m: u8, t: u8, label: i128) -> u64 {
    let l = label as u64;
    let mask = if m >= 8 {
        u64::MAX
    } else {
        (1u64 << (8 * m as u32)) - 1
    };
    c.wrapping_add(((l >> (8 * j as u32)) & mask) << (8 * t as u32))
}

/// Fits one literal position over the training instances.
fn fit(vals: &[(u64, [i128; 4])]) -> LitR {
    let v0 = vals[0].0;
    if vals.iter().all(|v| v.0 == v0) {
        return LitR::Const(v0);
    }
    // The label's bytes in a word: the widest window first.
    for m in (1u8..=4).rev() {
        for t in 0..=(4 - m) {
            for j in 0..=(8 - m) {
                let c = v0.wrapping_sub(label_bytes(0, j, m, t, vals[0].1[0]));
                if vals.iter().all(|v| label_bytes(c, j, m, t, v.1[0]) == v.0) {
                    return LitR::LabelBytes(c, j, m, t);
                }
            }
        }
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
    romv: &RomMap,
    pmax: usize,
) -> Result<RawMacro, String> {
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
    let mut raw = Vec::with_capacity(top.len());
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
        raw.push(RawItem {
            t,
            kinds,
            lanes,
            delta,
            n,
        });
    }
    Ok(RawMacro {
        items: raw,
        rec: rec.clone(),
        vars,
        slot_rec: slot_rec.to_vec(),
        nodes: ar.nodes.len(),
    })
}

/// One item of a macro before the release-wide reduction.
struct RawItem {
    t: Tmpl,
    kinds: Vec<Kd>,
    lanes: Vec<u64>,
    delta: Vec<i64>,
    n: u32,
}

struct RawMacro {
    items: Vec<RawItem>,
    rec: Arc<GroupRec>,
    vars: Vec<LitR>,
    slot_rec: Vec<LitR>,
    nodes: usize,
}

/// The release-wide reduction (outside the timer): items of every frozen macro grouped by their
/// template's structure (leaves, offsets, lane kinds with every plan-function literal one kind);
/// per template and lane, over all its items: an own / B3L / B2L lane is its kind's anchor plus a
/// constant when that holds for every item, a value or constant literal a constant when equal in
/// every item, else a per-item value (its source frozen per item); the deltas folded when shared.
fn reduce_frozen(raws: Vec<(String, RawMacro)>) -> (Vec<Tmpl>, Vec<Red>, HashMap<String, Frozen>) {
    let norm = |k: Kd| if k >= 8 { 8 } else { k };
    let sid = |it: &RawItem| -> [u8; 32] {
        let mut v = b"kcreplay template structure v1".to_vec();
        let t = &it.t;
        v.extend_from_slice(&(t.bodies.len() as u64).to_le_bytes());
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
        v.extend_from_slice(&(it.kinds.len() as u64).to_le_bytes());
        for k in &it.kinds {
            v.extend_from_slice(&norm(*k).to_le_bytes());
        }
        *blake3::hash(&v).as_bytes()
    };
    // Group items: (macro index, item index) per structure.
    let mut of: HashMap<[u8; 32], usize> = HashMap::new();
    let mut groups: Vec<Vec<(usize, usize)>> = Vec::new();
    for (mi, (_, m)) in raws.iter().enumerate() {
        for (ii, it) in m.items.iter().enumerate() {
            let id = sid(it);
            let gi = *of.entry(id).or_insert_with(|| {
                groups.push(Vec::new());
                groups.len() - 1
            });
            groups[gi].push((mi, ii));
        }
    }
    let mut tmpls = Vec::with_capacity(groups.len());
    let mut reds = Vec::with_capacity(groups.len());
    // Per (macro, item): (template, sources, delta when not folded).
    let mut placed: Vec<Vec<Option<(usize, Vec<Src>, Option<Vec<i64>>)>>> = raws
        .iter()
        .map(|(_, m)| m.items.iter().map(|_| None).collect())
        .collect();
    for its in &groups {
        let f = &raws[its[0].0].1.items[its[0].1];
        let at = |x: &(usize, usize)| &raws[x.0].1.items[x.1];
        let nl = f.kinds.len();
        let mut map = Vec::with_capacity(nl);
        // Per lane: how each item's source is made (None: no per-item value).
        let mut rule: Vec<Option<u8>> = Vec::with_capacity(nl);
        let mut nred = 0u32;
        let mut anchor: [Option<(usize, u32)>; 3] = [None; 3];
        for l in 0..nl {
            let k = norm(f.kinds[l]);
            let (m, r) = match k {
                0..=2 => match anchor[k as usize] {
                    None => {
                        anchor[k as usize] = Some((l, nred));
                        nred += 1;
                        (RL::Expl(nred - 1), Some(0u8))
                    }
                    Some((a, ra)) => {
                        let c = diff(f.lanes[a], f.lanes[l]);
                        match c {
                            Some(c)
                                if its.iter().all(|x| {
                                    let it = at(x);
                                    diff(it.lanes[a], it.lanes[l]) == Some(c)
                                }) =>
                            {
                                (RL::Rel(ra, c), None)
                            }
                            _ => {
                                nred += 1;
                                (RL::Expl(nred - 1), Some(0))
                            }
                        }
                    }
                },
                3..=5 => {
                    nred += 1;
                    (RL::Expl(nred - 1), Some(1))
                }
                6 | 7 => {
                    if its.iter().all(|x| at(x).lanes[l] == f.lanes[l]) {
                        (RL::Const(f.lanes[l]), None)
                    } else {
                        nred += 1;
                        (RL::Expl(nred - 1), Some(2))
                    }
                }
                _ => {
                    nred += 1;
                    (RL::Expl(nred - 1), Some(3))
                }
            };
            map.push(m);
            rule.push(r);
        }
        let dfold = its.iter().all(|x| at(x).delta == f.delta);
        let ti = tmpls.len();
        for x in its {
            let it = at(x);
            let mut srcs = Vec::with_capacity(nred as usize);
            for l in 0..nl {
                let k = it.kinds[l];
                match rule[l] {
                    None => {}
                    Some(0) => srcs.push(Src::Anchor(k as u8, it.lanes[l])),
                    Some(1) => srcs.push(Src::Imp(k as u8, it.lanes[l])),
                    Some(2) => srcs.push(Src::Val(it.lanes[l])),
                    _ => srcs.push(Src::Var(k - 8)),
                }
            }
            placed[x.0][x.1] = Some((ti, srcs, (!dfold).then(|| it.delta.clone())));
        }
        let t = &f.t;
        tmpls.push(Tmpl {
            bodies: t.bodies.clone(),
            woff: t.woff.clone(),
            lane: t.lane.clone(),
            cst_off: t.cst_off.clone(),
            first: t.first.clone(),
            rows: t.rows,
            nl: t.nl,
        });
        reds.push(Red {
            map,
            nred: nred as usize,
            dfold,
            delta: if dfold { f.delta.clone() } else { vec![0; nl] },
        });
    }
    let mut out = HashMap::new();
    for ((key, m), pl) in raws.into_iter().zip(placed) {
        let items = m
            .items
            .iter()
            .zip(pl)
            .map(|(it, p)| {
                let (tmpl, srcs, delta) = p.expect("placed");
                FItem {
                    tmpl,
                    n: it.n,
                    srcs,
                    per: it.t.bodies.len(),
                    delta,
                }
            })
            .collect();
        out.insert(
            key,
            Frozen {
                items,
                rec: m.rec,
                vars: m.vars,
                slot_rec: m.slot_rec,
                nodes: m.nodes,
            },
        );
    }
    (tmpls, reds, out)
}

/// The expansion of a replayed item (template, reduction, per-item values) as (body, words).
fn expand_item(
    t: &Tmpl,
    r: &Red,
    n: u32,
    red: &[u64],
    item_delta: &[i64],
    out: &mut Vec<(u128, Vec<u64>)>,
) {
    let delta: &[i64] = if r.dfold { &r.delta } else { item_delta };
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
                        .wrapping_add((delta[l].wrapping_mul(q)) as u64)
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
    let macros =
        parse_macros(&std::fs::read(std::env::var("KC_MACROS").expect("KC_MACROS")).unwrap())
            .expect("the release macros");
    println!(
        "KC macros: {} records, digest {}",
        macros.recs.len(),
        macros.digest[..6]
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    );
    // Stage 0's capture arm: today's verifier path (each K / C / E group whose key a release macro
    // holds takes a stripped run of its own emitter, its literal lanes captured, its structural
    // stream digest held to the macro's: `capture_fits`), on a memo holding the macros only.
    let memo_cap: Memo = Mutex::new(
        macros
            .recs
            .iter()
            .map(|(k, r)| (k.clone(), MemoState::Confirmed(Arc::clone(r))))
            .collect(),
    );
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()
        .unwrap();
    let pool1 = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    // One oracle walk (every group emitted) per program of a job: the closed block, or each
    // range leaf of a two-card file.
    struct Oracle {
        #[allow(dead_code)]
        block: u64,
        of: PartsOf,
        plan: Arc<WhirBlockPlan>,
        table: &'static ShapeTable,
        parts: WalkParts,
        flats: Vec<Flat>,
        keys: Vec<String>,
        classes: Vec<char>,
        groups: Vec<usize>,
        /// The capture arm's walk and its leaves (stage 0), its captured / misfit / stream misfit counts.
        cap_parts: WalkParts,
        cap_flats: Vec<Flat>,
        cap_st: [usize; 3],
        /// Stage 1: the release prologue's digest, each group's classifier key (K / C admitted
        /// groups) and the walk's admitted / not-admitted counts.
        prologue: KeyDigest,
        kc: Vec<Option<KcShape>>,
        kc_walk: [usize; 2],
    }
    let relabel_leaf: Option<usize> = std::env::var("KC_RELABEL")
        .ok()
        .and_then(|v| v.parse().ok());
    let train_leaf: Option<usize> = std::env::var("KC_TRAIN_RELABEL")
        .ok()
        .and_then(|v| v.parse().ok());
    let oracle_of =
        |block: u64, elf_path: &str, proof: &str, relabel: Option<usize>| -> Vec<Oracle> {
            let elf = std::fs::read(elf_path).expect("elf");
            let table: &'static ShapeTable = Box::leak(Box::new(
                ShapeTable::from_release(&elf).expect("shape table"),
            ));
            let (stm, map) = statement_and_map(std::path::Path::new(proof));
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
                kc: Default::default(),
            };
            use super::super::super::super::whir_block::s2::SHAPES;
            SHAPES.with(|s| s.set(Some(table)));
            let format = crate::block_whir::BlockFormat::DEFAULT;
            let opts = super::super::super::super::proof::block_base_options_under(&format.zf);
            let (plan, n) = match &map {
                None => (
                    super::super::super::super::levels::level_plan_with(
                        elf.as_slice().into(),
                        &opts,
                        &format,
                        stm.view(),
                        super::super::super::super::whir_block::PreparedRootsFrom::Commit,
                        None,
                        false,
                    )
                    .expect("plan"),
                    1,
                ),
                Some(m) => (
                    super::super::super::super::cluster_levels::cluster_plan_from(
                        elf.as_slice().into(),
                        &opts,
                        &format,
                        stm.view(),
                        super::super::super::super::whir_block::PreparedRootsFrom::Commit,
                        Some(m),
                    )
                    .expect("range plan"),
                    m.num_leaves(),
                ),
            };
            SHAPES.with(|s| s.set(None));
            let mut plan = plan;
            // `KC_RELABEL=<leaf>` (closed test blocks only): every group labelled as range leaf
            // `leaf`'s `local`-th group would be (`group_label(leaf, local)`, local = its walk
            // position), the program emitted under those labels.
            if let (Some(leaf), None) = (relabel, &map) {
                let order = plan.s2_groups_of(PartsOf::Closed).expect("groups");
                let mut labels = vec![0usize; order.len()];
                for (local, &g) in order.iter().enumerate() {
                    labels[g] = stark::multilinear_block::group_label(leaf, local).expect("label");
                }
                plan.kc_relabel(labels);
                println!("KC {block}: RELABELLED as range leaf {leaf}");
            }
            let plan = Arc::new(plan);
            let mut v = Vec::new();
            for k in 0..n {
                let of = if map.is_none() || n == 1 {
                    PartsOf::Closed
                } else {
                    PartsOf::Leaf(k)
                };
                let groups = plan.s2_groups_of(of).expect("groups");
                let (parts, flats, keys) = pool.install(|| {
                    let mut st = Stats::default();
                    let parts = walk_parts(&ctx, &plan, of, workers, &mut st).expect("walk");
                    let mut st2 = Stats::default();
                    let flats = expand_parts(&parts, workers, &mut st2);
                    (parts, flats, st.keys)
                });
                let ctx_cap = Ctx {
                    rom: &rom,
                    dmap: &dmap,
                    memo: &memo_cap,
                    mask: &mask,
                    table,
                    scratch: &scratch,
                    learn: false,
                    lean: false,
                    disk: Disk::None,
                    capture: true,
                    kc: Default::default(),
                };
                let (cap_parts, cap_flats, cap_st, kc_walk) = pool.install(|| {
                    SHAPES.with(|s| s.set(Some(table)));
                    let mut st = Stats::default();
                    let parts =
                        walk_parts(&ctx_cap, &plan, of, workers, &mut st).expect("capture walk");
                    let mut st2 = Stats::default();
                    let flats = expand_parts(&parts, workers, &mut st2);
                    (
                        parts,
                        flats,
                        [st.captured, st.capture_mismatch, st.stream_mismatch],
                        [st.kc_eligible, st.kc_ineligible],
                    )
                });
                // Stage 1: the prologue's digest and every group's classifier verdict, on the builder
                // as a group finds it (after the front, sealed).
                let (prologue, kc) = pool1.install(|| {
                    SHAPES.with(|s| s.set(Some(table)));
                    let mut bf = plan.closed_block_builder();
                    let mut at0 = 0u32;
                    hook::ON.with(|x| x.set(true));
                    hook::N.with(|n| n.set(0));
                    hook::MARKS.with(|m| m.borrow_mut().clear());
                    let front = plan.s2_emit_front_of(of, &mut bf, &mut at0).expect("front");
                    hook::ON.with(|x| x.set(false));
                    let marks = hook::MARKS.with(|m| std::mem::take(&mut *m.borrow_mut()));
                    let piece = bf.seal();
                    let rp = marks
                        .iter()
                        .find(|m| m.1 == "release_end")
                        .map(|m| m.0)
                        .expect("release mark");
                    let prologue = prologue_digest(&piece.instrs[..rp]);
                    let kc: Vec<Option<KcShape>> = groups
                        .iter()
                        .map(|&g| {
                            match plan
                                .kc_classify(&front, g, &bf, &prologue)
                                .expect("classify")
                            {
                                KcVerdict::Eligible(c) => Some(c.shape),
                                KcVerdict::NotEligible(_) => None,
                            }
                        })
                        .collect();
                    SHAPES.with(|s| s.set(None));
                    (prologue, kc)
                });
                // Classes by the key's table families (K: KECCAK_RND / LOCAL_BYTES only, C: CPU only);
                // on a closed block held to the plan's own classes.
                let classes: Vec<char> = keys
                    .iter()
                    .map(|k| {
                        macro_key_class(k)
                            .filter(|c| matches!(c, 'K' | 'C'))
                            .unwrap_or('-')
                    })
                    .collect();
                if of == PartsOf::Closed {
                    let pc = plan.leaf_classes_for_test();
                    let bad = (0..classes.len())
                        .filter(|&i| {
                            matches!(classes[i], 'K' | 'C') != matches!(pc.get(i), Some('K' | 'C'))
                        })
                        .count();
                    println!("KC {block}: K / C classes by key vs the plan's: {bad} differ");
                }
                println!(
                    "KC {block}: program {of:?}, {} groups, labels {:?}",
                    groups.len(),
                    groups
                        .iter()
                        .map(|&g| plan.commit_label(g))
                        .collect::<Vec<_>>()
                );
                v.push(Oracle {
                    block,
                    of,
                    plan: plan.clone(),
                    table,
                    parts,
                    flats,
                    keys,
                    classes,
                    groups,
                    cap_parts,
                    cap_flats,
                    cap_st,
                    prologue,
                    kc,
                    kc_walk,
                });
            }
            v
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
    // Stage 1: each training K / C group's classifier key, mapped to its macro key (release work:
    // a key mapped to two macros is refused).
    let mut kc_map: HashMap<KcShape, String> = HashMap::new();
    for (block, elf, proof) in jobs.iter().take(ntrain) {
        let mut progs = oracle_of(*block, elf, proof, None);
        if train_leaf.is_some() {
            progs.extend(oracle_of(*block, elf, proof, train_leaf));
        }
        for o in progs {
            for i in 0..o.groups.len() {
                if let (Some(k), true) = (&o.kc[i], macros.recs.contains_key(&o.keys[i])) {
                    match kc_map.insert(k.clone(), o.keys[i].clone()) {
                        Some(prev) if prev != o.keys[i] => panic!("one KcShape for two macro keys"),
                        _ => {}
                    }
                }
            }
            for (i, g) in o.parts.groups.iter().enumerate() {
                if !matches!(o.classes.get(i), Some('K' | 'C')) {
                    continue;
                }
                train.entry(o.keys[i].clone()).or_default().push(TInst {
                    slots: g.slots().to_vec(),
                    x: xs_of(&o, i),
                });
            }
        }
        println!("KC train {block}: {} keys so far", train.len());
    }
    // 1b. `KC_DERIVE=1`: each K / C key's literal recipes derived from the emitter, no training:
    // one stripped run per key on the first job holding it (its constants), runs with the absorbed
    // label / fork index set to 0 and to a byte marker (each literal's label / fork bytes and their
    // places), and for C keys one run per CPU table of the group on a plan whose table's base moved
    // (which literals carry which table's base).
    let derive = std::env::var("KC_DERIVE").is_ok_and(|v| v == "1");
    let mut dlits: Vec<DLit> = Vec::new();
    let mut derived_rec: HashMap<String, Vec<LitR>> = HashMap::new();
    let mut lit_sites: HashMap<char, hook::LitSites> = HashMap::new();
    if derive {
        const M: u64 = 0x8877_6655_4433_2211;
        const ADD: u64 = 1 << 12;
        let t_d = Instant::now();
        for (block, elf_path, proof) in jobs.iter().take(ntrain) {
            let progs = oracle_of(*block, elf_path, proof, None);
            for o in &progs {
                for i in 0..o.groups.len() {
                    if !matches!(o.classes.get(i), Some('K' | 'C'))
                        || derived_rec.contains_key(&o.keys[i])
                        || !macros.recs.contains_key(&o.keys[i])
                    {
                        continue;
                    }
                    let g = o.groups[i];
                    let cap_s = |plan: &WhirBlockPlan, ol: Option<u64>, of_: Option<u64>| -> (Vec<u64>, hook::LitSites, Vec<(AffId, [u64; 4])>) {
                        pool1.install(|| {
                            use super::super::super::super::whir_block::s2::SHAPES;
                            SHAPES.with(|s| s.set(Some(o.table)));
                            hook::OVR_LABEL.with(|x| x.set(ol));
                            hook::OVR_FORK.with(|x| x.set(of_));
                            let mut b = plan.closed_block_builder();
                            let mut at = 0u32;
                            let fr = plan.s2_emit_front_of(o.of, &mut b, &mut at).unwrap();
                            let _ = b.seal();
                            let lanes = match plan.kc_classify(&fr, g, &b, &o.prologue).expect("classify") {
                                KcVerdict::Eligible(c) => c.lanes,
                                KcVerdict::NotEligible(why) => panic!("a K / C macro group not admitted: {why}"),
                            };
                            let first = b.next_addr();
                            b.resume_at(first, 0, &[]).unwrap();
                            hook::STRIP.with(|x| x.set(true));
                            hook::CAPTURE.with(|c| *c.borrow_mut() = Some(Vec::new()));
                            // The probe: only the group's own body (the front is not the template's).
                            hook::LIT_SITES.with(|m| *m.borrow_mut() = Some(Default::default()));
                            let mut at2 = 0u32;
                            let r = plan.s2_emit_group(&mut b, &fr, g, &mut at2);
                            hook::STRIP.with(|x| x.set(false));
                            let v = hook::CAPTURE.with(|c| c.borrow_mut().take()).unwrap();
                            hook::OVR_LABEL.with(|x| x.set(None));
                            hook::OVR_FORK.with(|x| x.set(None));
                            r.expect("stripped run");
                            let _ = b.seal();
                            let sites = hook::LIT_SITES.with(|m| m.borrow_mut().take()).unwrap_or_default();
                            (v, sites, lanes)
                        })
                    };
                    let cap = |plan: &WhirBlockPlan, ol: Option<u64>, of_: Option<u64>| {
                        cap_s(plan, ol, of_).0
                    };
                    let (v0, sites0, lanes0) = cap_s(&o.plan, None, None);
                    // The stage-2 probe: the literal call sites this K / C key's body reaches.
                    {
                        let e = lit_sites.entry(o.classes[i]).or_default();
                        for (k, n) in sites0 {
                            *e.entry(k).or_default() += n;
                        }
                    }
                    let n = macros.recs[&o.keys[i]].slot_words();
                    assert_eq!(
                        v0.len(),
                        n,
                        "the stripped run's literal lanes are the macro's"
                    );
                    let (l1, l0) = (cap(&o.plan, Some(M), None), cap(&o.plan, Some(0), None));
                    let (f1, f0) = (cap(&o.plan, None, Some(M)), cap(&o.plan, None, Some(0)));
                    let mut bad = Vec::new();
                    if [l1.len(), l0.len(), f1.len(), f0.len()]
                        .iter()
                        .any(|&x| x != n)
                    {
                        bad.push(
                            "the literal count follows the label or the fork index".to_string(),
                        );
                    }
                    let decode = |d: u64| -> Option<Vec<(u8, u8)>> {
                        let mut m = Vec::new();
                        for pos in 0..8u8 {
                            let byte = (d >> (8 * pos as u32)) & 0xff;
                            if byte == 0 {
                                continue;
                            }
                            let i = (0..8u8).find(|&i| (M >> (8 * i as u32)) & 0xff == byte)?;
                            m.push((pos, i));
                        }
                        Some(m)
                    };
                    let label = o.plan.commit_label(g) as u64;
                    let mut ds: Vec<DLit> = (0..n)
                        .map(|j| {
                            let lab = decode(l1[j].wrapping_sub(l0[j])).unwrap_or_else(|| {
                                bad.push(format!("slot {j}: label bytes not byte-placed"));
                                Vec::new()
                            });
                            let fork = decode(f1[j].wrapping_sub(f0[j])).unwrap_or_else(|| {
                                bad.push(format!("slot {j}: fork bytes not byte-placed"));
                                Vec::new()
                            });
                            let mut d = DLit {
                                k: 0,
                                lab,
                                fork,
                                ts: None,
                            };
                            d.k = v0[j].wrapping_sub(dlit_value(&d, label, g as u64, &lanes0));
                            d
                        })
                        .collect();
                    // The CPU bases: one plan per CPU table of the group, its base moved by ADD.
                    let tsb = o.plan.kc_cpu_ts_bases(g);
                    let mut ts_runs = 0usize;
                    if !tsb.is_empty() {
                        let elf = std::fs::read(elf_path).expect("elf");
                        let (stm, _) = statement_and_map(std::path::Path::new(proof));
                        for (ti, &base) in tsb.iter().enumerate() {
                            let plan2 = pool1.install(|| {
                                use super::super::super::super::whir_block::s2::SHAPES;
                                SHAPES.with(|s| s.set(Some(o.table)));
                                hook::OVR_TS.with(|x| x.set(Some((base, ADD))));
                                let format = crate::block_whir::BlockFormat::DEFAULT;
                                let opts = super::super::super::super::proof::block_base_options_under(&format.zf);
                                let p = super::super::super::super::levels::level_plan_with(
                                    elf.as_slice().into(),
                                    &opts,
                                    &format,
                                    stm.view(),
                                    super::super::super::super::whir_block::PreparedRootsFrom::Commit,
                                    None,
                                    false,
                                )
                                .expect("plan");
                                hook::OVR_TS.with(|x| x.set(None));
                                p
                            });
                            assert_eq!(plan2.kc_cpu_ts_bases(g), tsb, "heights unchanged");
                            let (vt, _, lanes2) = cap_s(&plan2, None, None);
                            ts_runs += 1;
                            if lanes2.len() != lanes0.len()
                                || lanes2.iter().zip(&lanes0).any(|(a, b)| a.0 != b.0)
                            {
                                bad.push(format!(
                                    "CPU table {ti}: the lanes' structure follows its base"
                                ));
                                continue;
                            }
                            if vt.len() != n {
                                // A base of zero skips its offset-0 constants (a lifted decision):
                                // the key holds it, so under this key the base is zero and its lanes
                                // are key constants.
                                println!(
                                    "KC derive {block} group {i}: CPU table {ti}'s base is key structure (zero: its zero constants skipped); its lanes stay key constants"
                                );
                                continue;
                            }
                            for j in 0..n {
                                let d = vt[j].wrapping_sub(v0[j]);
                                if d == ADD {
                                    if ds[j].ts.is_some() {
                                        bad.push(format!("slot {j}: two CPU bases"));
                                    }
                                    // The affine lane: a constant of this table's own shapes that
                                    // moved by ADD with its base, preferring one equal to the lane.
                                    let moved: Vec<usize> = (0..lanes0.len())
                                        .filter(|&a| {
                                            lanes0[a].0.set == 0
                                                && lanes0[a].0.table as usize == ti
                                                && lanes2[a].1[0]
                                                    == lanes0[a].1[0].wrapping_add(ADD)
                                        })
                                        .collect();
                                    let pick = moved
                                        .iter()
                                        .copied()
                                        .find(|&a| lanes0[a].1[0] == v0[j])
                                        .or(moved.first().copied());
                                    match pick {
                                        Some(a) => {
                                            ds[j].ts = Some((a as u32, lanes0[a].0));
                                            ds[j].k = ds[j].k.wrapping_sub(lanes0[a].1[0]);
                                        }
                                        None => bad.push(format!(
                                            "slot {j}: no shape constant of CPU table {ti} carries its base"
                                        )),
                                    }
                                } else if d != 0 {
                                    bad.push(format!(
                                        "slot {j}: moves by {d} with CPU table {ti}'s base"
                                    ));
                                }
                            }
                        }
                    }
                    let recs: Vec<LitR> = ds
                        .into_iter()
                        .enumerate()
                        .map(|(j, d)| {
                            if d.lab.is_empty() && d.fork.is_empty() && d.ts.is_none() {
                                LitR::Const(v0[j])
                            } else {
                                dlits.push(d);
                                LitR::Derived(dlits.len() as u32 - 1)
                            }
                        })
                        .collect();
                    let nd = recs
                        .iter()
                        .filter(|r| matches!(r, LitR::Derived(_)))
                        .count();
                    println!(
                        "KC derive {block} group {i} ({}): {n} literal lanes, {nd} derived ({} CPU-base runs); problems: {}",
                        o.classes[i],
                        ts_runs,
                        if bad.is_empty() {
                            "none".to_string()
                        } else {
                            bad[..bad.len().min(5)].join("; ")
                        }
                    );
                    derived_rec.insert(o.keys[i].clone(), recs);
                }
            }
        }
        // `KC_DLIT_OUT`: the derived table, for measurements.
        if let Ok(path) = std::env::var("KC_DLIT_OUT") {
            use std::fmt::Write as _;
            let mut out = String::new();
            let mut keys: Vec<&String> = derived_rec.keys().collect();
            keys.sort();
            for k in keys {
                let recs = &derived_rec[k];
                let _ = writeln!(out, "K {k}");
                let cs: Vec<String> = recs
                    .iter()
                    .map(|r| match r {
                        LitR::Const(v) => v.to_string(),
                        _ => "0".into(),
                    })
                    .collect();
                let _ = writeln!(out, "C {}", cs.join(" "));
                for (j, r) in recs.iter().enumerate() {
                    if let LitR::Derived(d) = r {
                        let d = &dlits[*d as usize];
                        let pr = |v: &[(u8, u8)]| {
                            v.iter()
                                .map(|(a, b)| format!("{a}:{b}"))
                                .collect::<Vec<_>>()
                                .join(",")
                        };
                        let _ = writeln!(
                            out,
                            "D {j} {} L{} F{} {}",
                            d.k,
                            pr(&d.lab),
                            pr(&d.fork),
                            d.ts.map_or("-".to_string(), |t| format!("{}:{:?}", t.0, t.1))
                        );
                    }
                }
            }
            std::fs::write(&path, out).expect("write the derived table");
            println!("KC derive: table written to {path}");
        }
        // The stage-2 probe's dynamic half: every literal call site a K / C body reached, by file.
        for (c, m) in &lit_sites {
            let mut by_file: std::collections::BTreeMap<&str, (usize, u64)> = Default::default();
            let mut all: Vec<_> = m.iter().collect();
            all.sort();
            for ((f, l, kind), n) in &all {
                let e = by_file.entry(f).or_default();
                e.0 += 1;
                e.1 += **n;
                println!("KC LITSITE {c} {f}:{l} kind {kind} requests {n}");
            }
            let lines: std::collections::BTreeSet<(&str, u32)> =
                m.keys().map(|(f, l, _)| (*f, *l)).collect();
            println!(
                "KC LITSITES {c}: {} distinct call sites (file:line), by file {:?}",
                lines.len(),
                by_file
            );
        }
        println!(
            "KC derive: {} keys, {} derived recipes in {:.0} ms (outside the timer; no training)",
            derived_rec.len(),
            dlits.len(),
            t_d.elapsed().as_secs_f64() * 1e3
        );
    }
    // 2. Freeze every K / C macro whose key the training saw (outside the timer).
    let romv: RomMap = rom
        .lock()
        .unwrap()
        .iter()
        .filter_map(|(h, b)| b.as_ref().map(|b| (*h, Arc::clone(b))))
        .collect();
    let t_fr = Instant::now();
    let mut raws: Vec<(String, RawMacro)> = Vec::new();
    let mut recipe_census: HashMap<String, usize> = HashMap::new();
    let mut mkeys: Vec<&String> = macros.recs.keys().collect();
    mkeys.sort();
    for key in mkeys {
        let rec = &macros.recs[key];
        if !matches!(macro_key_class(key), Some('K' | 'C')) {
            continue;
        }
        let nslots = rec.slot_words();
        let slot_rec: Vec<LitR> = match (derive, derived_rec.get(key), train.get(key)) {
            (true, Some(r), _) => r.clone(),
            (true, None, _) => {
                *recipe_census.entry("macro key not met".into()).or_default() += 1;
                continue;
            }
            (false, _, t) => match t {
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
                    *recipe_census
                        .entry("macro key not in training".into())
                        .or_default() += 1;
                    continue;
                }
            },
        };
        for r in &slot_rec {
            let k = match r {
                LitR::Const(_) => "const".to_string(),
                LitR::Aff(x, _, s) => format!("aff {x:?} slope {s}"),
                LitR::LabelBytes(_, j, m, t) => format!("label bytes {j}..{} at byte {t}", j + m),
                LitR::None => "NO RECIPE".into(),
                LitR::Derived(i) => {
                    let d = &dlits[*i as usize];
                    format!(
                        "derived:{}{}{}",
                        if d.lab.is_empty() { "" } else { " label bytes" },
                        if d.fork.is_empty() { "" } else { " fork bytes" },
                        if d.ts.is_some() { " cpu ts_base" } else { "" }
                    )
                }
            };
            *recipe_census.entry(k).or_default() += 1;
        }
        let ntrain_inst = train.get(key).map_or(0, |v| v.len());
        match freeze(rec, &slot_rec, &romv, pmax) {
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
                raws.push((key.clone(), f));
            }
            Err(e) => println!("KC freeze {key}: REFUSED {e}"),
        }
    }
    #[allow(unused_mut)]
    let (ftmpls, mut freds, mut frozen) = reduce_frozen(raws);
    // `KC_MUTATE`: one frozen datum moved, to show the checks see it. `const`: the first constant
    // lane of the first template holding one, + 1. `var`: every macro's first plan-function
    // literal recipe's constant + 1.
    match std::env::var("KC_MUTATE").as_deref() {
        Ok("const") => {
            'm: for r in freds.iter_mut() {
                for x in r.map.iter_mut() {
                    if let RL::Const(v) = x {
                        *v += 1;
                        break 'm;
                    }
                }
            }
            println!("KC MUTATE: the first constant lane + 1");
        }
        Ok("var") => {
            for f in frozen.values_mut() {
                if let Some(LitR::Aff(_, c, _)) = f.vars.first_mut() {
                    *c += 1;
                }
            }
            println!("KC MUTATE: each macro's first plan-function literal + 1");
        }
        _ => {}
    }
    {
        let nred: usize = frozen
            .values()
            .flat_map(|f| f.items.iter())
            .map(|i| i.srcs.len())
            .sum();
        let unf = frozen
            .values()
            .flat_map(|f| f.items.iter())
            .filter(|i| i.delta.is_some())
            .count();
        let ni: usize = frozen.values().map(|f| f.items.len()).sum();
        println!("KC frozen items {ni}: per-item sources {nred}, items with unfolded deltas {unf}");
    }
    let mut rc: Vec<_> = recipe_census.into_iter().collect();
    rc.sort();
    println!(
        "KC frozen {} macros, {} templates in {:.0} ms (outside the timer); literal recipes {rc:?}",
        frozen.len(),
        ftmpls.len(),
        t_fr.elapsed().as_secs_f64() * 1e3
    );
    println!(
        "KC stage 1: {} classifier keys mapped to macros at release",
        kc_map.len()
    );
    for (k, m) in &kc_map {
        println!(
            "KC stage 1 key {} ({} bytes) -> macro {}",
            k.digest()[..6]
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>(),
            k.as_bytes().len(),
            &m[..m.len().min(60)]
        );
    }
    // Stage 1 census across every job: equal classifier keys must mean equal emitted structure
    // (the oracle's record: runs, unread, front reads, sizes, outputs) and one string key.
    let mut kc_to_s2: HashMap<KcShape, String> = HashMap::new();
    let mut kc_to_rec: HashMap<KcShape, [u8; 32]> = HashMap::new();
    let mut s2_to_kc: HashMap<String, std::collections::HashSet<KcShape>> = HashMap::new();
    // KC_PIECES=2: the piece library the earlier jobs recorded (each later job out of sample).
    let mut piece_carry: Option<Box<PieceLib>> = None;
    // 3. Every job: replay (timed) and checks (outside the timer).
    for (ji, (block, elf, proof)) in jobs.iter().enumerate() {
        for o in oracle_of(
            *block,
            elf,
            proof,
            if ji >= ntrain { relabel_leaf } else { None },
        ) {
            let sample = if ji < ntrain {
                "IN-SAMPLE"
            } else {
                "OUT-OF-SAMPLE"
            };
            // Stage 2's legacy-equality gate: every leaf of the full emission (every group, every
            // word, literals included) and of the capture arm, digested; equal to the pre-port
            // binary's line on the same block.
            {
                let dig = |fls: &[Flat]| {
                    let mut h = blake3::Hasher::new();
                    for fl in fls {
                        h.update(&(fl.len() as u64).to_le_bytes());
                        for k in 0..fl.len() {
                            h.update(&fl.bodies[k].to_le_bytes());
                            let w = fl.words_of(k);
                            h.update(&(w.len() as u64).to_le_bytes());
                            for x in w {
                                h.update(&x.to_le_bytes());
                            }
                        }
                    }
                    h.finalize().as_bytes()[..8]
                        .iter()
                        .map(|b| format!("{b:02x}"))
                        .collect::<String>()
                };
                println!(
                    "KC {block}: FLATS emission {} capture {} ({} programs, {} leaves)",
                    dig(&o.flats),
                    dig(&o.cap_flats),
                    o.flats.len(),
                    o.flats.iter().map(|f| f.len()).sum::<usize>()
                );
            }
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
                .s2_emit_front_of(o.of, &mut bf, &mut at0)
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
            {
                let (mut adm, mut not, mut c_s2, mut c_rec) = (0usize, 0usize, 0usize, 0usize);
                for i in 0..ng {
                    if !is_kc[i] {
                        continue;
                    }
                    let Some(k) = &o.kc[i] else {
                        not += 1;
                        continue;
                    };
                    adm += 1;
                    let r = &o.parts.groups[i].rec;
                    let sig = *blake3::hash(
                        format!(
                            "{:?}|{:?}|{:?}|{}|{}|{}|{:?}",
                            r.runs, r.unread, r.front_reads, r.addrs, r.b3, r.b2, r.outputs
                        )
                        .as_bytes(),
                    )
                    .as_bytes();
                    if kc_to_s2
                        .entry(k.clone())
                        .or_insert_with(|| o.keys[i].clone())
                        != &o.keys[i]
                    {
                        c_s2 += 1;
                    }
                    if *kc_to_rec.entry(k.clone()).or_insert(sig) != sig {
                        c_rec += 1;
                    }
                    s2_to_kc
                        .entry(o.keys[i].clone())
                        .or_default()
                        .insert(k.clone());
                }
                let split = s2_to_kc.values().filter(|v| v.len() > 1).count();
                println!(
                    "KC {block}: CLASSIFIER admitted {adm} / not {not} K/C groups (walk: admitted {}, not {}) | so far: one key, two string keys {c_s2}; one key, two emitted structures {c_rec}; string keys split over several classifier keys {split}; distinct classifier keys {}",
                    o.kc_walk[0],
                    o.kc_walk[1],
                    kc_to_rec.len()
                );
            }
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
            // Stage 1: the replay dispatches on the classifier's key (`kc_classify`: the K / C group's
            // KcShape, mapped to its macro at release) and takes its literal values from the
            // classifier's outputs (label, fork index, the shapes' own constants). Best of `reps`.
            // For comparison, today's string key (`s2_group_key`) alone, best of `reps`.
            let mut s2_keys_ms = f64::MAX;
            for _ in 0..reps {
                let ms = pool1.install(|| {
                    SHAPES.with(|s| s.set(Some(o.table)));
                    let t = Instant::now();
                    for i in 0..ng {
                        if is_kc[i] {
                            let _ = std::hint::black_box(
                                o.plan.s2_group_key(o.groups[i]).expect("key"),
                            );
                        }
                    }
                    t.elapsed().as_secs_f64() * 1e3
                });
                s2_keys_ms = s2_keys_ms.min(ms);
            }
            // The walk's stage-1 admission alone (kc_facts + kc_admit over every K / C group), best of
            // `reps`, 1 thread.
            let mut admit_ms = f64::MAX;
            for _ in 0..reps {
                let ms = pool1.install(|| {
                    let t = Instant::now();
                    for i in 0..ng {
                        if is_kc[i] {
                            let f = o
                                .plan
                                .kc_facts(&front, o.groups[i], &bf, o.classes.get(i).copied())
                                .expect("facts");
                            let _ = std::hint::black_box(
                                super::super::super::super::kc_shape::kc_admit(&f).is_ok(),
                            );
                        }
                    }
                    t.elapsed().as_secs_f64() * 1e3
                });
                admit_ms = admit_ms.min(ms);
            }
            println!(
                "KC {block}: WALK ADMISSION (kc_facts + kc_admit, every K/C group) 1 thread best of {reps}: {admit_ms:.3} ms"
            );
            for _rep in 0..reps {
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
                        let call = match o
                            .plan
                            .kc_classify(&front, g, &bf, &o.prologue)
                            .expect("classify")
                        {
                            KcVerdict::Eligible(c) => Some(c),
                            KcVerdict::NotEligible(_) => None,
                        };
                        let fz = call
                            .as_ref()
                            .and_then(|c| kc_map.get(&c.shape))
                            .and_then(|k| frozen.get(k));
                        ph[1] += tk.elapsed().as_secs_f64() * 1e3;
                        let (Some(call), Some(fz)) = (call, fz) else {
                            uncovered.push((i, o.keys[i].clone()));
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
                        let label = call.label as i128;
                        let cord = o.classes[..i].iter().filter(|c| **c == 'C').count() as i128;
                        let x = [label, i as i128, call.fork as i128, cord];
                        vals.clear();
                        for r in &fz.vars {
                            vals.push(match r {
                                LitR::Derived(d) => dlit_value(
                                    &dlits[*d as usize],
                                    call.label,
                                    call.fork,
                                    &call.lanes,
                                ),
                                r => x_of(r, &x).unwrap_or(u64::MAX),
                            });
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
                                    Src::Val(v) => v,
                                })
                                .collect();
                            items.push(It {
                                tmpl: fi.tmpl,
                                n: fi.n,
                                lanes: Vec::new(),
                                delta: fi.delta.clone().unwrap_or_default(),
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
            println!(
                "KC {block}: REPLAY by the classifier key, best of {reps}: {:.3} ms (classify + lookup {:.3}, args {:.3}) | today's string keys alone {:.3} ms",
                best[0], best[1], best[2], s2_keys_ms
            );
            SHAPES.with(|s| s.set(None));
            let mut out = out.unwrap();
            let nkc = is_kc.iter().filter(|x| **x).count();
            let kc_leaves: usize = (0..ng)
                .filter(|&i| is_kc[i])
                .map(|i| o.flats[i + 1].len())
                .sum();
            println!(
                "KC {block} {sample}: REPLAY (classifier key) 1 thread best of {reps}: {:.3} ms (keys {:.3}, args {:.3}) | {} K/C groups, {} replayed, {} uncovered | {} items, {} leaves | front {:.1} ms (outside)",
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
                println!(
                    "KC {block} UNCOVERED group {i} ({}): {}",
                    o.classes[*i],
                    &k[..k.len().min(160)]
                );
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
            // Stage 0: each replayed group's expanded leaves, for the premises arm.
            let mut replay_leaves: HashMap<usize, Vec<(u128, Vec<u64>)>> = HashMap::new();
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
                let want: Vec<(u64, u64)> = og
                    .rec
                    .outputs
                    .iter()
                    .map(|&(n, d)| (og.f + n, og.f + d))
                    .collect();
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
                    expand_item(t, &freds[it.tmpl], it.n, &it.red, &it.delta, &mut ex);
                }
                let fl = &o.flats[i + 1];
                replay_leaves.insert(i, ex.clone());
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
            // Stage 0, the capture arm (today's verifier path) against the oracle, per K / C group:
            // captured or not, structure (bodies, every non-literal word), literal lanes, ordered
            // outputs, bases and sizes, compared separately.
            {
                let (mut hit, mut miss, mut st_eq, mut st_df, mut li_eq, mut li_df) =
                    (0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
                let (mut out_eq, mut out_df, mut sz_eq, mut sz_df, mut cr_eq, mut cr_df) =
                    (0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
                let mut bad: Vec<String> = Vec::new();
                for i in 0..ng {
                    if !is_kc[i] {
                        continue;
                    }
                    let og = &o.parts.groups[i];
                    let cg = &o.cap_parts.groups[i];
                    if cg.cap.is_some() {
                        hit += 1;
                    } else {
                        miss += 1;
                    }
                    if (cg.f, cg.b3, cg.b2, cg.rec.addrs, cg.rec.b3, cg.rec.b2)
                        == (og.f, og.b3, og.b2, og.rec.addrs, og.rec.b3, og.rec.b2)
                    {
                        sz_eq += 1;
                    } else {
                        sz_df += 1;
                        bad.push(format!("group {i}: capture bases or sizes differ"));
                    }
                    let co: Vec<(u64, u64)> = cg
                        .rec
                        .outputs
                        .iter()
                        .map(|&(n, d)| (cg.f + n, cg.f + d))
                        .collect();
                    let oo: Vec<(u64, u64)> = og
                        .rec
                        .outputs
                        .iter()
                        .map(|&(n, d)| (og.f + n, og.f + d))
                        .collect();
                    if co == oo {
                        out_eq += 1;
                    } else {
                        out_df += 1;
                        bad.push(format!("group {i}: capture outputs differ"));
                    }
                    if cg.rec.runs == og.rec.runs
                        && cg.rec.unread == og.rec.unread
                        && cg.rec.front_reads == og.rec.front_reads
                    {
                        cr_eq += 1;
                    } else {
                        cr_df += 1;
                    }
                    let (cf, fl) = (&o.cap_flats[i + 1], &o.flats[i + 1]);
                    let mut lit_pos: Vec<bool> = Vec::with_capacity(fl.words.len());
                    for r in &og.rec.runs {
                        for _ in 0..r.count {
                            for x in &r.base {
                                lit_pos.push(matches!(x, Rc::Slot(_)));
                            }
                        }
                    }
                    if cf.len() != fl.len() {
                        st_df += 1;
                        bad.push(format!(
                            "group {i}: capture {} leaves vs {}",
                            cf.len(),
                            fl.len()
                        ));
                        continue;
                    }
                    let mut sbad = false;
                    let mut wi = 0usize;
                    'leaf: for k in 0..fl.len() {
                        let (cw, ow) = (cf.words_of(k), fl.words_of(k));
                        if cf.bodies[k] != fl.bodies[k] || cw.len() != ow.len() {
                            sbad = true;
                            break 'leaf;
                        }
                        for (x, y) in cw.iter().zip(ow) {
                            if lit_pos.get(wi).copied().unwrap_or(false) {
                                if x == y {
                                    li_eq += 1;
                                } else {
                                    li_df += 1;
                                    if bad.len() < 10 {
                                        bad.push(format!("group {i}: capture literal at leaf {k} = {x}, emitted {y}"));
                                    }
                                }
                            } else if x != y {
                                sbad = true;
                            }
                            wi += 1;
                        }
                    }
                    if sbad {
                        st_df += 1;
                        bad.push(format!("group {i}: capture structure differs"));
                    } else {
                        st_eq += 1;
                    }
                }
                println!(
                    "KC {block} {sample}: CAPTURE ARM captured {hit} / not {miss} K/C groups (walk: captured {}, misfits {}, stream misfits {}) | structure EQUAL {st_eq} / DIFFER {st_df} | literal lanes EQUAL {li_eq} / DIFFER {li_df} | ordered outputs EQUAL {out_eq} / DIFFER {out_df} | bases + sizes EQUAL {sz_eq} / DIFFER {sz_df} | capture record = emitted record {cr_eq} / {}",
                    o.cap_st[0],
                    o.cap_st[1],
                    o.cap_st[2],
                    cr_eq + cr_df
                );
                for s in bad.iter().take(10) {
                    println!("KC {block} CAPTURE BAD {s}");
                }
            }
            // Stage 0, the premises arm: the leaf-by-leaf memory premises (the sink, one writer an
            // address, every read below a writer) on each arm's whole program, verdicts compared.
            {
                use super::super::super::verify::{
                    Facts, LeafSchedule, ReleaseKey, check_premises_leaves,
                };
                let key = ReleaseKey {
                    rom: romv.clone(),
                    own: Default::default(),
                    facts: romv.iter().map(|(h, b)| (*h, Facts::of(b))).collect(),
                    file_digest: [0; crate::lfm::verifier_key::KEY_DIGEST_BYTES],
                    path: String::new(),
                };
                let all = |fls: &[Flat], sub: Option<&HashMap<usize, Vec<(u128, Vec<u64>)>>>| {
                    let mut per: Vec<(u128, Vec<u64>)> = Vec::new();
                    for (pi, fl) in fls.iter().enumerate() {
                        if pi >= 1
                            && let Some(r) = sub.and_then(|m| m.get(&(pi - 1)))
                        {
                            per.extend(r.iter().cloned());
                            continue;
                        }
                        for k in 0..fl.len() {
                            per.push((fl.bodies[k], fl.words_of(k).to_vec()));
                        }
                    }
                    check_premises_leaves(&key, &LeafSchedule::of(per))
                };
                let v = |r: Result<(), String>| match r {
                    Ok(()) => "OK".to_string(),
                    Err(e) => format!("REFUSED ({})", &e[..e.len().min(120)]),
                };
                // `KC_MUTATE=prem`: the first replayed group's first writing leaf moved to write the
                // sink, to show this arm refuses (a negative control).
                if std::env::var("KC_MUTATE").as_deref() == Ok("prem")
                    && let Some(&(i0, ..)) = out.gitems.first()
                    && let Some(ls) = replay_leaves.get_mut(&i0)
                    && let Some(l) = ls
                        .iter_mut()
                        .find(|(h, _)| key.facts.get(h).is_some_and(|f| f.span > 0))
                {
                    l.1[super::super::super::W_LOCAL as usize] = 0;
                    println!("KC MUTATE: group {i0}'s first writing leaf writes the sink");
                }
                let (po, pc, pr) = (
                    all(&o.flats, None),
                    all(&o.cap_flats, None),
                    all(&o.flats, Some(&replay_leaves)),
                );
                let same = po.is_ok() == pc.is_ok() && po.is_ok() == pr.is_ok();
                println!(
                    "KC {block} {sample}: PREMISES (leaf by leaf, whole program) oracle {} | capture {} | replay {} | {}",
                    v(po),
                    v(pc),
                    v(pr),
                    if same {
                        "SAME VERDICT"
                    } else {
                        "VERDICTS DIFFER"
                    }
                );
            }
            // The fallback an uncovered group takes today (no macro: emitted and recorded), 1 thread,
            // best of 3.
            if !out.uncovered.is_empty() {
                let mut absolute = vec![false; front_end as usize + 1];
                for ins in &front_piece.instrs[..release_pos] {
                    if let Instr::Const { out, .. } = ins {
                        absolute[out.0 as usize] = true;
                    }
                }
                let absolute: Arc<[bool]> = absolute.into();
                let ctx = Ctx {
                    rom: &rom,
                    dmap: &dmap,
                    memo: &memo,
                    mask: &mask,
                    table: o.table,
                    scratch: &scratch,
                    learn: false,
                    lean: false,
                    disk: Disk::None,
                    capture: false,
                    kc: Default::default(),
                };
                for (i, _) in &out.uncovered {
                    let g = o.groups[*i];
                    let mut bestf = f64::MAX;
                    for _ in 0..3 {
                        let ms = pool1.install(|| {
                            SHAPES.with(|s| s.set(Some(o.table)));
                            let mut b = o.plan.closed_block_builder();
                            let mut at = 0u32;
                            let fr = o.plan.s2_emit_front_of(o.of, &mut b, &mut at).unwrap();
                            let _ = b.seal();
                            let (carried, answers, hinted_end) =
                                o.plan.s2_group_args(&fr, g).unwrap();
                            let args = Args {
                                label: o.plan.commit_label(g) as u64,
                                carried,
                                answers,
                                hinted_end,
                            };
                            let mut st = Stats::default();
                            let mut spare = None;
                            let t = Instant::now();
                            let r = record_group(
                                &ctx, &o.plan, &mut b, &fr, g, &args, front_end, &absolute,
                                &mut st, &mut spare, None, false,
                            );
                            let ms = t.elapsed().as_secs_f64() * 1e3;
                            assert!(r.is_ok());
                            ms
                        });
                        bestf = bestf.min(ms);
                    }
                    println!(
                        "KC {block}: FALLBACK uncovered group {i} ({}, {} leaves): emitted and recorded at 1 thread, best of 3: {bestf:.1} ms",
                        o.classes[*i],
                        o.flats[*i + 1].len()
                    );
                }
            }
            // `KC_FWP=1`: what today's emitter costs per F / W / P group at 1 thread (best of 3): the
            // stripped run (instructions counted, literal rows captured) and the full emission with its
            // record (leaves cut, bodies identified, affine runs), by part.
            if std::env::var("KC_FWP").is_ok_and(|v| v == "1") && o.of == PartsOf::Closed {
                let pclass = o.plan.leaf_classes_for_test();
                let mut absolute = vec![false; front_end as usize + 1];
                for ins in &front_piece.instrs[..release_pos] {
                    if let Instr::Const { out, .. } = ins {
                        absolute[out.0 as usize] = true;
                    }
                }
                let absolute: Arc<[bool]> = absolute.into();
                let ctx = Ctx {
                    rom: &rom,
                    dmap: &dmap,
                    memo: &memo,
                    mask: &mask,
                    table: o.table,
                    scratch: &scratch,
                    learn: false,
                    lean: false,
                    disk: Disk::None,
                    capture: false,
                    kc: Default::default(),
                };
                // class -> [groups, leaves, runs, strip ms, full ms, emit ms, post: reads, cut, fused, runs]
                let mut by: std::collections::BTreeMap<char, [f64; 10]> = Default::default();
                // KC_PIECES (a test-only harness switch): "1" records a piece library from this
                // job's F / W / P groups (full runs, read-checked) and times their stripped runs
                // replaying it beside today's; "2" replays what the earlier jobs recorded (this
                // job out of sample), then records this job's groups for the next. Every F / W / P
                // group's replayed stripped run is checked against its recording stripped run
                // (addresses, instructions, capture, outputs, stream digest) and against today's
                // (all but the stream, whose form a library changes).
                let pmode = std::env::var("KC_PIECES").unwrap_or_default();
                let fwp: Vec<usize> = (0..ng)
                    .filter(|&i| matches!(pclass.get(i).copied(), Some('F' | 'W' | 'P')))
                    .collect();
                // A full run of group `g` (census marks on) under `lib` (None: today's): its
                // instructions and marks, and the library back.
                type FRun = (
                    (Vec<Instr>, Vec<u64>, Vec<(u64, u64)>),
                    Vec<(usize, &'static str, bool)>,
                    Option<Box<PieceLib>>,
                );
                let frun = |lib: Option<Box<PieceLib>>, g: usize| -> FRun {
                    SHAPES.with(|s| s.set(Some(o.table)));
                    let mut b = o.plan.closed_block_builder();
                    let mut at = 0u32;
                    let fr = o.plan.s2_emit_front_of(o.of, &mut b, &mut at).unwrap();
                    let _ = b.seal();
                    let first = b.next_addr();
                    b.resume_at(first, 0, &[]).unwrap();
                    b.set_pieces(lib.map(|mut l| {
                        l.mode = PieceMode::Full;
                        l
                    }));
                    hook::ON.with(|x| x.set(true));
                    hook::N.with(|n| n.set(0));
                    hook::MARKS.with(|m| m.borrow_mut().clear());
                    let mut at2 = 0u32;
                    let r = o.plan.s2_emit_group(&mut b, &fr, g, &mut at2);
                    hook::ON.with(|x| x.set(false));
                    assert!(r.is_ok());
                    let marks = hook::MARKS.with(|m| std::mem::take(&mut *m.borrow_mut()));
                    let lib = b.take_pieces();
                    let p = b.seal();
                    ((p.instrs, p.reads, p.outside), marks, lib)
                };
                // Full mode emits today's instructions and marks, instruction for instruction.
                let full_eq = std::sync::Mutex::new((0usize, 0usize));
                let record_into = |lib: Box<PieceLib>, g: usize| -> Box<PieceLib> {
                    let (i0, m0, _) = frun(None, g);
                    let (i1, m1, lib) = frun(Some(lib), g);
                    let mut fe = full_eq.lock().unwrap();
                    fe.0 += 1;
                    fe.1 += usize::from(i0 == i1 && m0 == m1);
                    lib.expect("the library")
                };
                // A stripped run of group `g` under `lib` in `mode` (None: today's): the library
                // back, addresses, instructions, capture, stream digest, outputs, ms.
                type SRun = (
                    Option<Box<PieceLib>>,
                    u64,
                    usize,
                    Vec<u64>,
                    Option<KeyDigest>,
                    Vec<(u64, u64)>,
                    f64,
                );
                let srun =
                    |lib: Option<Box<PieceLib>>, mode: PieceMode, g: usize, stream: bool| -> SRun {
                        SHAPES.with(|s| s.set(Some(o.table)));
                        let mut b = o.plan.closed_block_builder();
                        let mut at = 0u32;
                        let fr = o.plan.s2_emit_front_of(o.of, &mut b, &mut at).unwrap();
                        let _ = b.seal();
                        let (carried, answers, hinted_end) = o.plan.s2_group_args(&fr, g).unwrap();
                        let first = b.next_addr();
                        b.resume_at(first, 0, &[]).unwrap();
                        b.set_pieces(lib.map(|mut l| {
                            l.mode = mode;
                            l
                        }));
                        hook::STRIPPED.with(|n| n.set(0));
                        hook::STRIP.with(|x| x.set(true));
                        hook::CAPTURE.with(|c| *c.borrow_mut() = Some(Vec::new()));
                        if stream {
                            hook::STREAM.with(|s| {
                                *s.borrow_mut() = Some(Box::new(hook::StreamDigest::new(
                                    first,
                                    front_end,
                                    hinted_end,
                                    &carried,
                                    &answers,
                                    absolute.clone(),
                                )))
                            });
                        }
                        let t = Instant::now();
                        let mut at2 = 0u32;
                        let r = o.plan.s2_emit_group(&mut b, &fr, g, &mut at2);
                        let ms = t.elapsed().as_secs_f64() * 1e3;
                        hook::STRIP.with(|x| x.set(false));
                        let cap = hook::CAPTURE
                            .with(|c| c.borrow_mut().take())
                            .unwrap_or_default();
                        let st = hook::STREAM.with(|s| s.borrow_mut().take());
                        let outputs = r.expect("a stripped run");
                        let addrs = b.next_addr() - first;
                        let n = hook::STRIPPED.with(|n| n.get());
                        let outs: Vec<(u64, u64)> = outputs
                            .iter()
                            .map(|(x, d)| (x.addr().0 - first, d.addr().0 - first))
                            .collect();
                        let digest = st.map(|d| d.finish(addrs, &outs));
                        let lib = b.take_pieces();
                        let _ = b.seal();
                        (lib, addrs, n, cap, digest, outs, ms)
                    };
                let mut plib: Option<Box<PieceLib>> = None;
                if pmode == "1" || pmode == "2" {
                    let mut lib = if pmode == "2" {
                        piece_carry.take()
                    } else {
                        None
                    }
                    .unwrap_or_else(|| Box::new(PieceLib::new(PieceMode::Full)));
                    if pmode == "1" {
                        for &i in &fwp {
                            lib = pool1.install(|| record_into(lib, o.groups[i]));
                        }
                    }
                    let (keys, ok) = lib.sizes();
                    let s0 = lib.stats;
                    let mut eq = 0;
                    for &i in &fwp {
                        let g = o.groups[i];
                        let c = pclass[i];
                        let (l, a_addrs, a_n, a_cap, a_dig, a_outs, _) =
                            pool1.install(|| srun(Some(lib), PieceMode::Full, g, true));
                        let (l, b_addrs, b_n, b_cap, b_dig, b_outs, _) =
                            pool1.install(|| srun(l, PieceMode::Replay, g, true));
                        let (_, c_addrs, c_n, c_cap, _, c_outs, _) =
                            pool1.install(|| srun(None, PieceMode::Full, g, false));
                        lib = l.expect("the library");
                        let same = a_addrs == b_addrs
                            && a_n == b_n
                            && a_cap == b_cap
                            && a_outs == b_outs
                            && a_dig == b_dig
                            && b_addrs == c_addrs
                            && b_n == c_n
                            && b_cap == c_cap
                            && b_outs == c_outs;
                        eq += usize::from(same);
                        if !same {
                            println!(
                                "KC {block} PIECE MISMATCH group {i} ({c}): addrs {a_addrs} / {b_addrs} / {c_addrs}, instrs {a_n} / {b_n} / {c_n}, capture {} / {} / {}, outs equal {} / {}, stream equal {}",
                                a_cap.len(),
                                b_cap.len(),
                                c_cap.len(),
                                a_outs == b_outs,
                                b_outs == c_outs,
                                a_dig == b_dig
                            );
                        }
                    }
                    let st = lib.stats;
                    let (fn_, fk) = *full_eq.lock().unwrap();
                    println!(
                        "KC {block} PIECE FULL: {fk} / {fn_} full runs under the library emit today's instructions, read counts, outside reads and marks"
                    );
                    println!(
                        "KC {block} PIECE EQ: {eq} / {} F / W / P groups equal (record vs replay vs today) | library {keys} keys, {ok} replayable | check runs: calls {}, replayed {}, misses {}, agreed {}, refused {}, stale {}, other modes {} | unstable {}",
                        fwp.len(),
                        st.calls - s0.calls,
                        st.replayed - s0.replayed,
                        st.misses - s0.misses,
                        st.agreed - s0.agreed,
                        st.refused - s0.refused,
                        st.stale - s0.stale,
                        st.other_modes - s0.other_modes,
                        lib.unstable.len()
                    );
                    for u in lib.unstable.iter().take(3) {
                        println!("KC {block} PIECE UNSTABLE {}", &u[..u.len().min(400)]);
                    }
                    let mut why: Vec<_> = lib.refusals.iter().collect();
                    why.sort();
                    for ((label, r), n) in why {
                        println!("KC {block} PIECE REFUSED {label}: {r} x {n}");
                    }
                    plib = Some(lib);
                }
                // class -> (stripped ms with pieces replayed, calls, replayed, stripped ms today)
                let mut pby: std::collections::BTreeMap<char, [f64; 11]> = Default::default();
                let mut byq: std::collections::BTreeMap<char, (f64, u64)> = Default::default();
                let (mut pt_t0, mut pt_t1) = (0f64, 0f64);
                let mut pt_ms: Vec<f64> = Vec::new();
                let mut pt_calls: Vec<u64> = Vec::new();
                let mut pt_runs: Vec<u64> = Vec::new();
                for i in 0..ng {
                    let c = pclass.get(i).copied().unwrap_or('?');
                    if !matches!(c, 'F' | 'W' | 'P' | 'K' | 'C') {
                        continue;
                    }
                    let g = o.groups[i];
                    if plib.is_some() && fwp.contains(&i) {
                        let (mut bp, mut bt) = (f64::MAX, f64::MAX);
                        let (mut calls, mut replayed) = (0, 0);
                        for _ in 0..5 {
                            let (.., ms) = pool1.install(|| srun(None, PieceMode::Full, g, false));
                            bt = bt.min(ms);
                            let lib = plib.take();
                            let s0 = lib.as_ref().map(|l| l.stats).unwrap_or_default();
                            let (l, .., ms) =
                                pool1.install(|| srun(lib, PieceMode::Replay, g, false));
                            let st = l.as_ref().map(|l| l.stats).unwrap_or_default();
                            calls = st.calls - s0.calls;
                            replayed = st.replayed - s0.replayed;
                            plib = l;
                            bp = bp.min(ms);
                        }
                        // One more replaying run, its builder-side lookups and replays timed.
                        if let Some(l) = plib.as_mut() {
                            l.timed = true;
                        }
                        let lib = plib.take();
                        let (l, ..) = pool1.install(|| srun(lib, PieceMode::Replay, g, false));
                        plib = l;
                        if let Some(l) = plib.as_mut() {
                            l.timed = false;
                        }
                        // Glue census: the pieces replayed in a full run, so only the glue is
                        // materialized; then today's cut (`cut_raw`) and each leaf's structural
                        // digest (`leaf_shape`) looked up in a set (warm after the first run: no
                        // derive). Best of 3; the parts: emit, cut, identify.
                        let mut bg = (f64::MAX, [0f64; 5], 0usize);
                        let mut seen: std::collections::HashSet<u128> = Default::default();
                        for _ in 0..3 {
                            let lib = plib.take().map(|mut l| {
                                l.mode = PieceMode::Replay;
                                l.glue = true;
                                l
                            });
                            let (l, ms, pp, n) = pool1.install(|| {
                                SHAPES.with(|s| s.set(Some(o.table)));
                                let mut b = o.plan.closed_block_builder();
                                let mut at = 0u32;
                                let fr = o.plan.s2_emit_front_of(o.of, &mut b, &mut at).unwrap();
                                let _ = b.seal();
                                let t = Instant::now();
                                let first = b.next_addr();
                                b.resume_at(first, 0, &[]).unwrap();
                                b.set_pieces(lib);
                                hook::ON.with(|x| x.set(true));
                                hook::N.with(|x| x.set(0));
                                hook::MARKS.with(|m| m.borrow_mut().clear());
                                let mut at2 = 0u32;
                                let r = o.plan.s2_emit_group(&mut b, &fr, g, &mut at2);
                                hook::ON.with(|x| x.set(false));
                                assert!(r.is_ok(), "the glue census emission");
                                let marks =
                                    hook::MARKS.with(|m| std::mem::take(&mut *m.borrow_mut()));
                                let l = b.take_pieces();
                                let piece = b.seal();
                                let emit = t.elapsed().as_secs_f64() * 1e3;
                                let t = Instant::now();
                                let raw = cut_raw(piece.instrs.len(), &marks).expect("cut");
                                let cut = t.elapsed().as_secs_f64() * 1e3;
                                let t = Instant::now();
                                let (p3, p2) = b_prefix(&piece.instrs);
                                let mut rel = Rel::new(&absolute[..]);
                                let mut words: Vec<u64> = Vec::new();
                                let mut hits = 0usize;
                                for &(lo, hi, _, _) in &raw {
                                    if hi <= lo {
                                        continue;
                                    }
                                    words.clear();
                                    let dg = leaf_shape(
                                        &piece.instrs[lo..hi],
                                        &mut rel,
                                        p3[lo] as u64,
                                        p2[lo] as u64,
                                        &mut words,
                                    );
                                    hits += usize::from(!seen.insert(dg));
                                }
                                std::hint::black_box(hits);
                                let ident = t.elapsed().as_secs_f64() * 1e3;
                                (
                                    l,
                                    emit + cut + ident,
                                    [emit, cut, ident, raw.len() as f64, 0.0],
                                    piece.instrs.len(),
                                )
                            });
                            plib = l.map(|mut l| {
                                l.glue = false;
                                l
                            });
                            if ms < bg.0 {
                                bg = (ms, pp, n);
                            }
                        }
                        let e = pby.entry(c).or_default();
                        e[0] += bp;
                        e[1] += calls as f64;
                        e[2] += replayed as f64;
                        e[3] += bt;
                        e[4] += bg.0;
                        for k in 0..5 {
                            e[5 + k] += bg.1[k];
                        }
                        e[10] += bg.2 as f64;
                    }
                    let (mut bs, mut bf) = (f64::MAX, f64::MAX);
                    let mut bq = (0f64, 0u64);
                    let mut bpt: (f64, Vec<f64>, Vec<u64>, Vec<u64>) =
                        (f64::MAX, vec![], vec![], vec![]);
                    let mut parts = [0f64; 6];
                    for _ in 0..3 {
                        let (s_ms, f_ms, pp, q, pt) = pool1.install(|| {
                            SHAPES.with(|s| s.set(Some(o.table)));
                            let mut b = o.plan.closed_block_builder();
                            let mut at = 0u32;
                            let fr = o.plan.s2_emit_front_of(o.of, &mut b, &mut at).unwrap();
                            let _ = b.seal();
                            let (carried, answers, hinted_end) =
                                o.plan.s2_group_args(&fr, g).unwrap();
                            let args = Args {
                                label: o.plan.commit_label(g) as u64,
                                carried,
                                answers,
                                hinted_end,
                            };
                            // Stripped.
                            let _ = crate::lfm::whir_chain::qtime::take();
                            let t = Instant::now();
                            let first = b.next_addr();
                            b.resume_at(first, 0, &[]).unwrap();
                            hook::STRIP.with(|x| x.set(true));
                            hook::CAPTURE.with(|c| *c.borrow_mut() = Some(Vec::new()));
                            let mut at2 = 0u32;
                            let r = o.plan.s2_emit_group(&mut b, &fr, g, &mut at2);
                            hook::STRIP.with(|x| x.set(false));
                            let _ = hook::CAPTURE.with(|c| c.borrow_mut().take());
                            assert!(r.is_ok());
                            let _ = b.seal();
                            let s_ms = t.elapsed().as_secs_f64() * 1e3;
                            let (q_ms, q_n) = crate::lfm::whir_chain::qtime::take();
                            // The same stripped run again under the piece timer.
                            let mut b = o.plan.closed_block_builder();
                            let mut at = 0u32;
                            let fr = o.plan.s2_emit_front_of(o.of, &mut b, &mut at).unwrap();
                            let _ = b.seal();
                            let first = b.next_addr();
                            b.resume_at(first, 0, &[]).unwrap();
                            hook::STRIP.with(|x| x.set(true));
                            hook::CAPTURE.with(|c| *c.borrow_mut() = Some(Vec::new()));
                            hook::ptime::start();
                            let t = Instant::now();
                            let c0 = hook::ptime::now();
                            let mut at2 = 0u32;
                            let r = o.plan.s2_emit_group(&mut b, &fr, g, &mut at2);
                            let c1 = hook::ptime::now();
                            let t1_ms = t.elapsed().as_secs_f64() * 1e3;
                            let pt = hook::ptime::stop();
                            hook::STRIP.with(|x| x.set(false));
                            let _ = hook::CAPTURE.with(|c| c.borrow_mut().take());
                            assert!(r.is_ok());
                            let _ = b.seal();
                            let ms_per_cyc = t1_ms / (c1 - c0).max(1) as f64;
                            let pms: Vec<f64> =
                                pt.0.iter().map(|&c| c as f64 * ms_per_cyc).collect();
                            let ptimed = (t1_ms, pms, pt.1, pt.2);
                            // Full emission and record.
                            let mut b = o.plan.closed_block_builder();
                            let mut at = 0u32;
                            let fr = o.plan.s2_emit_front_of(o.of, &mut b, &mut at).unwrap();
                            let _ = b.seal();
                            let mut st = Stats::default();
                            let mut spare = None;
                            let t = Instant::now();
                            let r = record_group(
                                &ctx, &o.plan, &mut b, &fr, g, &args, front_end, &absolute,
                                &mut st, &mut spare, None, false,
                            );
                            let f_ms = t.elapsed().as_secs_f64() * 1e3;
                            let rec = r.expect("record");
                            (
                                s_ms,
                                f_ms,
                                [
                                    st.emit_ms,
                                    st.post_parts[0],
                                    st.post_parts[1],
                                    st.post_parts[3],
                                    st.post_parts[4],
                                    rec.runs.len() as f64,
                                ],
                                (q_ms, q_n),
                                ptimed,
                            )
                        });
                        if s_ms < bs {
                            bq = q;
                        }
                        if pt.0 < bpt.0 {
                            bpt = pt;
                        }
                        bs = bs.min(s_ms);
                        if f_ms < bf {
                            bf = f_ms;
                            parts = pp;
                        }
                    }
                    let qe = byq.entry(c).or_default();
                    qe.0 += bq.0;
                    qe.1 += bq.1;
                    if matches!(c, 'F' | 'W' | 'P') {
                        let nl = hook::ptime::LABELS.len();
                        if pt_ms.is_empty() {
                            pt_ms = vec![0.0; nl];
                            pt_calls = vec![0; nl];
                            pt_runs = vec![0; nl];
                        }
                        pt_t1 += bpt.0;
                        pt_t0 += bs;
                        for k in 0..nl {
                            pt_ms[k] += bpt.1[k];
                            pt_calls[k] += bpt.2[k];
                            pt_runs[k] += bpt.3[k];
                        }
                    }
                    let e = by.entry(c).or_default();
                    e[0] += 1.0;
                    e[1] += o.flats[i + 1].len() as f64;
                    e[2] += parts[5];
                    e[3] += bs;
                    e[4] += bf;
                    e[5] += parts[0];
                    for k in 0..4 {
                        e[6 + k] += parts[1 + k];
                    }
                }
                if !pt_ms.is_empty() {
                    let sum: f64 = pt_ms.iter().sum();
                    let runs: u64 = pt_runs.iter().sum();
                    let calls: u64 = pt_calls.iter().sum();
                    let floor_hi = pt_t1 - sum;
                    let floor_lo = floor_hi - (pt_t1 - pt_t0).max(0.0);
                    println!(
                        "KC {block} PTIME F+W+P: stripped {pt_t0:.1} ms (no timer, best of 3 per group) | timed run {pt_t1:.1} ms, inside pieces {sum:.1} ms, outside {floor_hi:.1} ms | FLOOR (every piece replayed free) {floor_lo:.1}-{floor_hi:.1} ms | calls {calls}, with hint runs as one {runs} | MODEL at 0.2-0.5 us a call: {:.1}-{:.1} ms",
                        floor_lo + runs as f64 * 0.2e-3,
                        floor_hi + runs as f64 * 0.5e-3
                    );
                    let mut ord: Vec<usize> = (0..pt_ms.len()).collect();
                    ord.sort_by(|a, b| pt_ms[*b].partial_cmp(&pt_ms[*a]).unwrap());
                    for k in ord {
                        if pt_calls[k] == 0 {
                            continue;
                        }
                        println!(
                            "KC {block} PTIME label {:<26} {:>6.2} ms {:>8} calls {:>7} runs",
                            hook::ptime::LABELS[k],
                            pt_ms[k],
                            pt_calls[k],
                            pt_runs[k]
                        );
                    }
                }
                let mut tot = [0f64; 10];
                for (c, q) in &byq {
                    println!(
                        "KC {block} FWP {c}: stripped run's query bodies (tree 0's opening to the query's end, its best run): {:.1} ms over {} bodies",
                        q.0, q.1
                    );
                }
                for (c, e) in &by {
                    for k in 0..10 {
                        tot[k] += e[k];
                    }
                    println!(
                        "KC {block} FWP {c}: {} groups, {} leaves, {} runs | stripped {:.1} ms | emit + record {:.1} ms = emit {:.1} + reads {:.1} + cut {:.1} + bodies {:.1} + runs {:.1}",
                        e[0], e[1], e[2], e[3], e[4], e[5], e[6], e[7], e[8], e[9]
                    );
                }
                println!(
                    "KC {block} FWP ALL: {} groups, {} leaves, {} runs | stripped {:.1} ms | emit + record {:.1} ms = emit {:.1} + reads {:.1} + cut {:.1} + bodies {:.1} + runs {:.1}",
                    tot[0], tot[1], tot[2], tot[3], tot[4], tot[5], tot[6], tot[7], tot[8], tot[9]
                );
                if !pby.is_empty() {
                    let (mut today, mut with) = (0.0, 0.0);
                    for (c, e) in &pby {
                        today += e[3];
                        with += e[0];
                        println!(
                            "KC {block} PIECE FWP {c}: stripped {:.1} ms today, {:.1} ms with pieces (each best of 5, interleaved) | piece calls {}, replayed {}",
                            e[3], e[0], e[1], e[2]
                        );
                    }
                    println!(
                        "KC {block} PIECE FWP F+W+P: stripped {today:.1} ms today, {with:.1} ms with pieces (each best of 5, interleaved)"
                    );
                    let mut gt = [0f64; 8];
                    for e in pby.values() {
                        gt[0] += e[4];
                        for k in 0..5 {
                            gt[1 + k] += e[5 + k];
                        }
                        gt[6] += e[10];
                        gt[7] += e[0];
                    }
                    println!(
                        "KC {block} PIECE GLUE F+W+P (MEASURED): pieces replayed + glue materialized {:.1} ms (emit {:.1} + cut {:.1} + identify {:.1}, each group best of 3) over {} glue instructions in {} leaves | minus the stripped run with pieces {:.1} ms: GLUE COST {:.1} ms (cut + identify alone {:.1} ms)",
                        gt[0],
                        gt[1],
                        gt[2],
                        gt[3],
                        gt[6] as u64,
                        gt[4] as u64,
                        gt[7],
                        gt[0] - gt[7],
                        gt[2] + gt[3]
                    );
                    // The timer pair's own cost, then each label's builder-side replay cost.
                    let pair = pool1.install(|| {
                        let t = Instant::now();
                        let mut x = 0u128;
                        for _ in 0..100_000 {
                            x += Instant::now().elapsed().as_nanos();
                        }
                        std::hint::black_box(x);
                        t.elapsed().as_nanos() as f64 / 100_000.0
                    });
                    if let Some(l) = plib.as_mut() {
                        let mut cost: Vec<_> = l.cost.drain().collect();
                        cost.sort();
                        for (label, (n, ns, ports)) in cost {
                            println!(
                                "KC {block} PIECE COST {label}: {n} replays, {:.0} ns a replay in the builder (lookup + apply + out-wires; timer pair {pair:.0} ns subtracted), {:.0} ports a call",
                                ns as f64 / n as f64 - pair,
                                ports as f64 / n as f64
                            );
                        }
                    }
                }
                if pmode == "2"
                    && let Some(mut lib) = plib.take()
                {
                    // The cross-block gate: this job's full runs re-recorded against every earlier
                    // job's records (a key's two records agree only on equal body digests).
                    let (s0, u0) = (lib.stats, lib.unstable.len());
                    for &i in &fwp {
                        lib = pool1.install(|| record_into(lib, o.groups[i]));
                    }
                    let st = lib.stats;
                    println!(
                        "KC {block} PIECE XREC: {} full calls re-recorded under the earlier jobs' library: {} new keys, {} agreed with an earlier record, {} refused | unstable {} new, {} in all",
                        st.calls - s0.calls,
                        st.recorded - s0.recorded,
                        st.agreed - s0.agreed,
                        st.refused - s0.refused,
                        lib.unstable.len() - u0,
                        lib.unstable.len()
                    );
                    for u in lib.unstable.iter().skip(u0).take(3) {
                        println!("KC {block} PIECE XREC UNSTABLE {}", &u[..u.len().min(400)]);
                    }
                    piece_carry = Some(lib);
                }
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
            // fpwexp E-b: the hybrid layout on the proof's own points and cuts.
            #[cfg(feature = "canon-tiers")]
            if std::env::var("KC_HYBRID").is_ok_and(|v| v == "1") && o.of == PartsOf::Closed {
                let widths: Vec<usize> = (0..NUM_CHIPS).map(|c| mask[c].len()).collect();
                fpwexp::hybrid(
                    *block,
                    elf,
                    proof,
                    &o.plan,
                    o.table,
                    &o.classes,
                    &o.flats,
                    &o.parts,
                    &out.items,
                    &out.gitems,
                    &ftmpls,
                    &freds,
                    &romv,
                    &widths,
                    &pool1,
                    &pool,
                    reps,
                );
            }
        }
    }
}

/// fpwexp: the F / W / P census export and the hybrid layout on real points and cuts (it reads
/// the walk's units, a `canon-tiers` field).
#[cfg(feature = "canon-tiers")]
#[path = "sched2_fpwexp.rs"]
mod fpwexp;
