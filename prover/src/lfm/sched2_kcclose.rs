//! Layout v3 (one-card file version 44, design W's 45; 23 is retired and refused by name): a K / C
//! group's CLOSED items, read from its release macro
//! record (design B M1 step 1). A record's items (leaves per repeat, repeats) are made the first
//! time a group takes it, once a process ([`ClosedLib::get`]), from the record alone, never from a
//! block's values: the top level of desc1t's greedy
//! period search (`sched2_desc.rs` `compress`) over the record's leaves in recipe form, where a
//! leaf's class is its body and its words' recipe kinds, an argument cell (`Carried` /
//! `Answer`), a label-affine value (`Aff`) is in the class by identity, and a literal lane
//! (`Slot`) makes its leaf a class of its own. So only `Own` / `B3` / `B2` / `FrontEnd` / `Val`
//! words move from one repeat to the next, and those move the value by the same amount in every
//! instance: an item is affine in its values whatever the group's bases and arguments.
//!
//! The check at that first use ([`check`]) expands every item in recipe space (its first repeat's recipes
//! moved by `q x delta`, [`rc_moved`]) and refuses the record unless that is the record's own
//! leaves, leaf for leaf, with a delta only on a word that moves its value and no literal lane
//! in a repeated item.
//!
//! The prover and the verifier both find a K / C group's record by its key (the plan's
//! [`WhirBlockPlan::s2_group_key`] and the release prologue's digest, [`super::release_rel`]: the
//! verifier's walk's own key, the prover's from its program) and take its items when the group's
//! leaves fit them ([`super::items::l1_items_v3`]: leaf count, bodies repeating, words affine per
//! item): the same function of the key, the leaves and the pinned release on both sides. The
//! verifier still checks every item against its walk's leaves (`check_expansion`).

use std::sync::OnceLock;

use super::*;

/// The period search's longest unit in tokens (desc1t's and kcreplay's 256).
pub(crate) const PMAX: usize = 256;

/// One closed item of a record: `per` leaves a repeat (`bodies`, each leaf's words at `woff`),
/// `n` repeats; the first repeat's word recipes and each word's recipe delta a repeat.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct CItem {
    pub(crate) per: u32,
    pub(crate) n: u32,
    bodies: Vec<u128>,
    woff: Vec<u32>,
    rc0: Vec<Rc>,
    delta: Vec<i64>,
    /// Each word's value delta a repeat.
    moved: Vec<i64>,
}

impl CItem {
    /// One repeat's leaf bodies.
    pub(crate) fn bodies(&self) -> &[u128] {
        &self.bodies
    }

    /// One repeat's leaf word offsets (from 0; the last is the repeat's word count).
    pub(crate) fn woff(&self) -> &[u32] {
        &self.woff
    }
}

/// A closed item of a group resolved at the group's true bases ([`direct_fit`]): its first
/// repeat's words, their value deltas a repeat and their kinds for the reductions; or
/// ([`direct_red`]) its class's reduced lanes, with the deltas only where the class does not fold
/// them.
#[derive(Default)]
pub(crate) struct DirectItem {
    pub(crate) lanes: Vec<u64>,
    pub(crate) delta: Vec<i64>,
    pub(crate) kinds: Vec<u8>,
    pub(crate) red: Vec<u64>,
    /// Its class there ([`Reduced`]).
    pub(crate) class: Option<usize>,
}

/// ★ A K / C group's closed items over their classes' reductions, those of the records the block uses
/// ([`Reduced`]): per item only the reduced lanes' values at the group's bases. The caller
/// checked that every word of the group stays in `[0, 2^64)` there
/// ([`super::units::Prep::in_range`]), so each word is its reduction's value in the integers.
/// `None` for an argument cell or a literal lane past the group's, or an item of no class.
pub(crate) fn direct_red(
    c: &Arc<KcClosed>,
    reds: &Reduced,
    g: &GroupPart,
    front_end: u64,
) -> Option<Vec<DirectItem>> {
    let slots = g.slots();
    c.items
        .iter()
        .zip(reds.items_of(c)?)
        .map(|(it, (class, red))| {
            let red = red
                .iter()
                .map(|r| match *r {
                    Rc::Slot(i) => slots.get(usize::try_from(i).ok()?).copied(),
                    ref r => rc_value(r, g, front_end, &[], &mut 0),
                })
                .collect::<Option<Vec<_>>>()?;
            let class = *class as usize;
            let folds = reds.red_of(class).dfold;
            Some(DirectItem {
                red,
                class: Some(class),
                delta: if it.n >= 2 && !folds {
                    it.moved.clone()
                } else {
                    Vec::new()
                },
                ..Default::default()
            })
        })
        .collect()
}

/// A word's value delta when its recipe's payload moves by `d`.
fn value_delta(r: &Rc, d: i64) -> Option<i64> {
    match r {
        Rc::FrontEnd(_) => d.checked_neg(),
        _ => Some(d),
    }
}

/// The value of `b` less the value of `a` when it is one number at every interface (both the
/// same base's offsets, or values; else equal recipes).
fn rc_gap(a: &Rc, b: &Rc) -> Option<i64> {
    let gap = |a: u64, b: u64| super::items::diff(a, b);
    match (*a, *b) {
        (Rc::Own(x), Rc::Own(y))
        | (Rc::B3(x), Rc::B3(y))
        | (Rc::B2(x), Rc::B2(y))
        | (Rc::Val(x), Rc::Val(y)) => gap(x, y),
        (Rc::FrontEnd(x), Rc::FrontEnd(y)) => gap(y, x),
        (a, b) => (a == b && !matches!(a, Rc::Slot(_))).then_some(0),
    }
}

/// The reduction of one class from all its items in the records given (each with its literal lanes
/// numbered), and the lane each reduced lane is: a lane is a constant when it is one value in every item, an earlier lane plus a
/// constant when their gap is one number in every item ([`rc_gap`]), else a reduced lane of its own;
/// the deltas folded when every repeated item has the same.
fn class_red(items: &[(&CItem, Vec<Rc>)]) -> Result<(super::items::Red, Vec<usize>), String> {
    use super::items::{RL, Red};
    let nl = items.first().map_or(0, |i| i.1.len());
    if items.iter().any(|i| i.1.len() != nl) {
        return Err("a class with two word counts".into());
    }
    let mut map: Vec<RL> = Vec::with_capacity(nl);
    let mut lead: Vec<usize> = Vec::new();
    // The candidates of a lane: the leads of its signature (kinds, and each item's payload from the
    // first item's); a lead is taken only if its gap is one number in every item.
    let mut by_sig: HashMap<u128, Vec<u32>> = HashMap::new();
    for l in 0..nl {
        let first = items[0].1[l];
        if matches!(first, Rc::Val(_)) && items.iter().all(|i| i.1[l] == first) {
            let Rc::Val(v) = first else { continue };
            map.push(RL::Const(v));
            continue;
        }
        let (_, p0) = rc_payload(&first);
        let mut h = Fh(0x51e6, items.len() as u64);
        for i in items.iter() {
            let (k, p) = rc_payload(&i.1[l]);
            h.u(u64::from(k));
            h.u(if k == 8 || k == 7 {
                l as u64
            } else {
                p.wrapping_sub(p0)
            });
        }
        let same = by_sig.entry(h.fin()).or_default();
        let found = same.iter().find_map(|&x| {
            let a = lead[x as usize];
            let c = rc_gap(&items[0].1[a], &first)?;
            items
                .iter()
                .all(|i| rc_gap(&i.1[a], &i.1[l]) == Some(c))
                .then_some(RL::Rel(x, c))
        });
        map.push(match found {
            Some(r) => r,
            None => {
                let x = lead.len() as u32;
                same.push(x);
                lead.push(l);
                RL::Expl(x)
            }
        });
    }
    let mut rep = items.iter().filter(|i| i.0.n >= 2).map(|i| &i.0.moved);
    let delta = rep.next().cloned().unwrap_or_else(|| vec![0; nl]);
    let dfold = rep.all(|d| *d == delta);
    let red = Red {
        map,
        nred: lead.len(),
        dfold,
        delta,
    };
    Ok((red, lead))
}

/// A recipe's value at a group's true bases, by [`super::expand`]'s rule (wrapping, as a release
/// build adds): a literal lane takes `slots[*cur]` and moves the cursor. `None` for an argument
/// cell or a literal lane past the group's.
fn rc_value(r: &Rc, g: &GroupPart, front_end: u64, slots: &[u64], cur: &mut usize) -> Option<u64> {
    Some(match *r {
        Rc::Own(o) => g.f.wrapping_add(o),
        Rc::B3(o) => g.b3.wrapping_add(o),
        Rc::B2(o) => g.b2.wrapping_add(o),
        Rc::Carried(i) => *g.args.carried.get(i as usize)?,
        Rc::Answer(i) => *g.args.answers.get(i as usize)?,
        Rc::FrontEnd(o) => front_end.wrapping_sub(o),
        Rc::Val(v) => v,
        Rc::Aff(b, sl) => canon(&(FE::from(b) + FE::from(sl) * FE::from(g.args.label))),
        Rc::Slot(_) => {
            let v = *slots.get(*cur)?;
            *cur += 1;
            v
        }
    })
}

/// A word's kind for the reductions (`pcut::word_kinds`, a label-affine value as a value's).
fn kind4(r: &Rc) -> u8 {
    match r {
        Rc::Own(_) => 0,
        Rc::B3(_) => 1,
        Rc::B2(_) => 2,
        Rc::Carried(_) | Rc::Answer(_) | Rc::FrontEnd(_) => 3,
        Rc::Val(_) | Rc::Aff(..) => 4,
        Rc::Slot(_) => 5,
    }
}

/// ★ Layout v3, the verifier's direct build (M1 step 2): group `g`'s closed items `c` resolved
/// from their recipes at the group's true bases, no leaf expanded: per item its first repeat's
/// words, their value deltas (repeat 1 - repeat 0) and kinds. The caller holds `c` as the closed
/// items of `g`'s ADMITTED record (the same `Arc`, checked against it at load, [`check`]), so the
/// items expand in recipe space to the group's leaves; a value is the recipe's by the walk's own
/// rule, so the result is `closed_fit` over the expanded leaves exactly. `None` where that would
/// not take the items (an item's values leave `[0, 2^64)` within its repeats, or a word reads past
/// the group's arguments or literal lanes): the caller then expands the group.
pub(crate) fn direct_fit(c: &KcClosed, g: &GroupPart, front_end: u64) -> Option<Vec<DirectItem>> {
    let slots = g.slots();
    let mut cur = 0usize;
    let mut out = Vec::with_capacity(c.items.len());
    for it in &c.items {
        let mut w0 = Vec::with_capacity(it.rc0.len());
        for r in &it.rc0 {
            w0.push(rc_value(r, g, front_end, slots, &mut cur)?);
        }
        let delta = if it.n >= 2 {
            // A repeated item holds no literal lane (the load check).
            let mut none = 0usize;
            let mut d = Vec::with_capacity(w0.len());
            for ((r, &dd), &x) in it.rc0.iter().zip(&it.delta).zip(&w0) {
                let y = rc_value(&rc_moved(r, dd), g, front_end, &[], &mut none)?;
                let dv = super::items::diff(x, y)?;
                // Values are affine mod 2^64 in the repeat; exact in the integers iff the last
                // repeat's stays a word.
                let last = i128::from(x) + i128::from(it.n - 1) * i128::from(dv);
                if !(0..=i128::from(u64::MAX)).contains(&last) {
                    return None;
                }
                d.push(dv);
            }
            d
        } else {
            vec![0; w0.len()]
        };
        out.push(DirectItem {
            lanes: w0,
            delta,
            kinds: it.rc0.iter().map(kind4).collect(),
            ..Default::default()
        });
    }
    Some(out)
}

/// A record's closed items, in its leaf order, and its leaves' bodies (the items' expansion).
#[derive(Clone)]
pub(crate) struct KcClosed {
    pub(crate) items: Vec<CItem>,
    pub(crate) bodies: Vec<u128>,
    /// The record, when the items are a release macro's ([`ClosedLib::get`]).
    rec: Option<Arc<GroupRec>>,
}

impl KcClosed {
    /// Whether these are the items of this very record (the same `Arc`, not an equal one).
    pub(crate) fn is_of(&self, rec: &Arc<GroupRec>) -> bool {
        self.rec.as_ref().is_some_and(|r| Arc::ptr_eq(r, rec))
    }

    pub(crate) fn leaves(&self) -> usize {
        self.bodies.len()
    }
}

/// A word whose value moves with its payload (`Own` / `B3` / `B2` / `FrontEnd` / `Val`): its kind
/// and payload; `None` for an argument cell, a label-affine value or a literal lane.
fn moving(r: &Rc) -> Option<(u8, u64)> {
    match *r {
        Rc::Own(x) => Some((0, x)),
        Rc::B3(x) => Some((1, x)),
        Rc::B2(x) => Some((2, x)),
        Rc::FrontEnd(x) => Some((5, x)),
        Rc::Val(x) => Some((6, x)),
        _ => None,
    }
}

/// The record's leaves in recipe form (each run's leaf `q`: its base moved by `q x stride`).
pub(super) fn recipe_leaves(rec: &GroupRec) -> Vec<(u128, Vec<Rc>)> {
    let mut out = Vec::with_capacity(rec.leaves());
    for run in &rec.runs {
        for q in 0..i64::from(run.count) {
            out.push((
                run.body,
                run.base
                    .iter()
                    .zip(&run.stride)
                    .map(|(r, &d)| rc_moved(r, d.wrapping_mul(q)))
                    .collect(),
            ));
        }
    }
    out
}

/// Leaf `ord`'s class (body, kinds, fixed words by identity, a literal lane by its leaf) and its
/// moving payloads (0 for a fixed word).
fn leaf_class(ord: usize, body: u128, w: &[Rc]) -> (u128, Vec<u64>) {
    let mut h = Fh(0x6b63_c105, w.len() as u64);
    h.u(body as u64);
    h.u((body >> 64) as u64);
    let mut pl = Vec::with_capacity(w.len());
    for r in w {
        match (moving(r), *r) {
            (Some((k, x)), _) => {
                h.u(u64::from(k));
                pl.push(x);
                continue;
            }
            (None, Rc::Carried(i)) => {
                h.u(3);
                h.u(u64::from(i));
            }
            (None, Rc::Answer(i)) => {
                h.u(4);
                h.u(u64::from(i));
            }
            (None, Rc::Aff(b, s)) => {
                h.u(7);
                h.u(b);
                h.u(s);
            }
            (None, _) => {
                h.u(8);
                h.u(ord as u64);
            }
        }
        pl.push(0);
    }
    (h.fin(), pl)
}

/// A leaf-level affine run of one class: leaves `first..first + count`, payload lanes `base`
/// moving by `stride` a leaf (exact in the integers).
struct Tok {
    sig: u128,
    first: usize,
    count: u32,
    base: Vec<u64>,
}

/// The tokens of a record's classed leaves (greedy: a run's stride is its first two leaves').
fn tokens(cl: &[(u128, Vec<u64>)]) -> Vec<Tok> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < cl.len() {
        let (c, p0) = (&cl[i].0, &cl[i].1);
        let mut count = 1usize;
        let mut stride = vec![0i64; p0.len()];
        if i + 1 < cl.len() && cl[i + 1].0 == *c {
            let d: Option<Vec<i64>> = p0
                .iter()
                .zip(&cl[i + 1].1)
                .map(|(a, b)| super::items::diff(*a, *b))
                .collect();
            if let Some(d) = d {
                stride = d;
                count = 2;
                while i + count < cl.len()
                    && cl[i + count].0 == *c
                    && cl[i + count]
                        .1
                        .iter()
                        .zip(p0)
                        .zip(&stride)
                        .all(|((b, a), d)| *b as i128 - *a as i128 == *d as i128 * count as i128)
                {
                    count += 1;
                }
            }
        }
        let mut h = Fh(0x7a0c, count as u64);
        h.u(*c as u64);
        h.u((*c >> 64) as u64);
        for s in &stride {
            h.u(*s as u64);
        }
        out.push(Tok {
            sig: h.fin(),
            first: i,
            count: count as u32,
            base: p0.clone(),
        });
        i += count;
    }
    out
}

/// The top level of desc1t's greedy period search over `toks` (`compress` with no enclosing
/// repetition): per node (first token, tokens a repeat, repeats).
fn top_nodes(toks: &[Tok], pmax: usize) -> Vec<(usize, usize, usize)> {
    let len = toks.len();
    let mut out = Vec::new();
    let mut i = 0usize;
    let mut dj: Vec<Vec<i64>> = Vec::new();
    while i < len {
        let mut best: (usize, usize, usize) = (1, 0, 1);
        let pm = pmax.min((len - i) / 2);
        for p in 1..=pm {
            if p * ((len - i) / p) <= best.0 {
                continue;
            }
            let mut ok = true;
            dj.clear();
            for j in 0..p {
                let (a, b) = (&toks[i + j], &toks[i + p + j]);
                if a.sig != b.sig {
                    ok = false;
                    break;
                }
                let d: Option<Vec<i64>> = a
                    .base
                    .iter()
                    .zip(&b.base)
                    .map(|(x, y)| super::items::diff(*x, *y))
                    .collect();
                match d {
                    Some(d) => dj.push(d),
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok {
                continue;
            }
            let mut n = 2usize;
            'ext: while i + (n + 1) * p <= len {
                for j in 0..p {
                    let (a, b) = (&toks[i + j], &toks[i + n * p + j]);
                    if a.sig != b.sig {
                        break 'ext;
                    }
                    for ((x, y), d) in a.base.iter().zip(&b.base).zip(&dj[j]) {
                        if *y as i128 - *x as i128 != *d as i128 * n as i128 {
                            break 'ext;
                        }
                    }
                }
                n += 1;
            }
            if n * p > best.0 {
                best = (n * p, p, n);
            }
        }
        if best.2 >= 2 {
            out.push((i, best.1, best.2));
            i += best.1 * best.2;
        } else {
            out.push((i, 1, 1));
            i += 1;
        }
    }
    out
}

/// A word's recipe delta from repeat 0 (`a`) to repeat 1 (`b`): a moving word's payload
/// difference (same kind), 0 for an equal fixed word; `None` otherwise.
fn rc_delta(a: &Rc, b: &Rc) -> Option<i64> {
    match (moving(a), moving(b)) {
        (Some((ka, x)), Some((kb, y))) if ka == kb => super::items::diff(x, y),
        (None, None) if a == b => Some(0),
        _ => None,
    }
}

/// ★ A record's closed items: its recipe leaves' tokens, the period search's top-level nodes, each
/// node one item (a lone token: one leaf, its count the repeats). Checked by [`check`].
pub(crate) fn close(rec: &GroupRec, pmax: usize) -> Result<KcClosed, String> {
    let leaves = recipe_leaves(rec);
    let cl: Vec<(u128, Vec<u64>)> = leaves
        .iter()
        .enumerate()
        .map(|(o, (b, w))| leaf_class(o, *b, w))
        .collect();
    let toks = tokens(&cl);
    let mut items = Vec::new();
    for (t0, p, n) in top_nodes(&toks, pmax) {
        let first = toks[t0].first;
        let (per, n) = if p == 1 && n == 1 {
            (1usize, toks[t0].count as usize)
        } else {
            (toks[t0..t0 + p].iter().map(|t| t.count as usize).sum(), n)
        };
        let mut it = CItem {
            per: per as u32,
            n: n as u32,
            bodies: Vec::with_capacity(per),
            woff: Vec::with_capacity(per + 1),
            rc0: Vec::new(),
            delta: Vec::new(),
            moved: Vec::new(),
        };
        for j in 0..per {
            let (b, w) = &leaves[first + j];
            it.bodies.push(*b);
            it.woff.push(it.rc0.len() as u32);
            it.rc0.extend_from_slice(w);
            if n >= 2 {
                for (x, y) in w.iter().zip(&leaves[first + per + j].1) {
                    it.delta
                        .push(rc_delta(x, y).ok_or("layout v3: a closed item's repeats differ")?);
                }
            } else {
                it.delta.extend(std::iter::repeat_n(0, w.len()));
            }
        }
        it.woff.push(it.rc0.len() as u32);
        items.push(it);
    }
    let mut c = KcClosed {
        items,
        bodies: Vec::new(),
        rec: None,
    };
    for it in &c.items {
        for _ in 0..it.n {
            c.bodies.extend_from_slice(&it.bodies);
        }
    }
    Ok(c)
}

/// Every leaf of the items in recipe form: item repeat `q`'s word = its first repeat's recipe
/// moved by `q x delta`.
#[cfg(test)]
fn expansion(c: &KcClosed) -> Result<Vec<(u128, Vec<Rc>)>, String> {
    let mut out = Vec::new();
    for it in &c.items {
        let per = it.per as usize;
        if per == 0 || it.n == 0 || it.bodies.len() != per || it.woff.len() != per + 1 {
            return Err("layout v3: a closed item of no leaf".into());
        }
        if it.rc0.len() != it.delta.len() || it.woff[per] as usize != it.rc0.len() {
            return Err("layout v3: a closed item's words do not match its deltas".into());
        }
        for q in 0..i64::from(it.n) {
            for j in 0..per {
                let (a, b) = (it.woff[j] as usize, it.woff[j + 1] as usize);
                if a > b {
                    return Err("layout v3: a closed item's word offsets go back".into());
                }
                out.push((
                    it.bodies[j],
                    it.rc0[a..b]
                        .iter()
                        .zip(&it.delta[a..b])
                        .map(|(r, &d)| rc_moved(r, d.wrapping_mul(q)))
                        .collect(),
                ));
            }
        }
    }
    Ok(out)
}

/// ★ The load check: `c`'s items expand in recipe space to `rec`'s leaves, leaf for leaf (body and
/// every word's recipe), a delta sits only on a word that moves its value, and a repeated item
/// holds no literal lane (each repeat would take another one). Refused otherwise.
pub(crate) fn check(rec: &GroupRec, c: &KcClosed) -> Result<(), String> {
    for it in &c.items {
        for (r, &d) in it.rc0.iter().zip(&it.delta) {
            if d != 0 && moving(r).is_none() {
                return Err("layout v3: a closed item moves a word that does not move".into());
            }
            if it.n >= 2 && matches!(r, Rc::Slot(_)) {
                return Err("layout v3: a repeated closed item holds a literal lane".into());
            }
        }
    }
    // The items' leaves beside the record's, leaf for leaf and recipe for recipe, in order, each made
    // in place (no list of either): the same comparison as of their two expansions.
    let total: usize = c.items.iter().map(|i| i.per as usize * i.n as usize).sum();
    if total != rec.leaves() || c.bodies.len() != total {
        return Err(format!(
            "layout v3: the closed items hold {total} leaves, the record {}",
            rec.leaves()
        ));
    }
    let mut runs = rec.runs.iter();
    let mut run: Option<(&Run, u32)> = None;
    let mut k = 0usize;
    for it in &c.items {
        let per = it.per as usize;
        if per == 0 || it.n == 0 || it.bodies.len() != per || it.woff.len() != per + 1 {
            return Err("layout v3: a closed item of no leaf".into());
        }
        if it.rc0.len() != it.delta.len() || it.woff[per] as usize != it.rc0.len() {
            return Err("layout v3: a closed item's words do not match its deltas".into());
        }
        if it.woff.windows(2).any(|w| w[0] > w[1]) {
            return Err("layout v3: a closed item's word offsets go back".into());
        }
        for q in 0..i64::from(it.n) {
            for j in 0..per {
                let (r, at) = match run.filter(|(r, at)| *at < r.count) {
                    Some(x) => x,
                    None => (
                        runs.find(|r| r.count > 0)
                            .ok_or("layout v3: the closed items run past the record")?,
                        0,
                    ),
                };
                run = Some((r, at + 1));
                let (a, b) = (it.woff[j] as usize, it.woff[j + 1] as usize);
                let same = it.bodies[j] == r.body
                    && c.bodies[k] == r.body
                    && b - a == r.base.len()
                    && it.rc0[a..b]
                        .iter()
                        .zip(&it.delta[a..b])
                        .zip(r.base.iter().zip(&r.stride))
                        .all(|((x, &d), (y, &e))| {
                            rc_moved(x, d.wrapping_mul(q))
                                == rc_moved(y, e.wrapping_mul(i64::from(at)))
                        });
                if !same {
                    return Err(format!(
                        "layout v3: closed leaf {k} is not the record's: refused"
                    ));
                }
                k += 1;
            }
        }
    }
    Ok(())
}

/// The closed items of the release macros, each record's made the first time it is asked for
/// ([`Self::get`]): a block uses a few of them.
pub(crate) struct ClosedLib {
    /// The record of a key, the same `Arc` at every call; `None`: the release holds none.
    rec_of: Box<RecOf>,
    by_key: Mutex<HashMap<String, Arc<Slot>>>,
    /// The reductions over the sets of records blocks used, by the records' addresses (they live as
    /// long as the library).
    sets: Mutex<HashMap<Vec<usize>, Arc<Reduced>>>,
    made: Mutex<Made>,
}

/// The sets of records a library keeps the reductions of.
const SETS: usize = 16;

type RecOf = dyn Fn(&str) -> Option<Result<Arc<GroupRec>, String>> + Send + Sync;
type Slot = OnceLock<Result<Arc<KcClosed>, String>>;

/// What a library closed so far: records, items, and the milliseconds of finding the items, of
/// checking them against their records (CPU) and of the classes' reductions (wall).
#[derive(Clone, Copy, Default)]
pub(crate) struct Made {
    pub(crate) records: usize,
    pub(crate) items: usize,
    pub(crate) ms: [f64; 3],
}

impl ClosedLib {
    pub(super) fn new(
        rec_of: impl Fn(&str) -> Option<Result<Arc<GroupRec>, String>> + Send + Sync + 'static,
    ) -> Self {
        ClosedLib {
            rec_of: Box::new(rec_of),
            by_key: Default::default(),
            sets: Default::default(),
            made: Default::default(),
        }
    }

    /// ★ The closed items of the release macro of key `key` (`None`: no such macro), made from its
    /// record and checked against it ([`check`]) by the first caller while any other waits, then the same for all; a record that fails is refused to every caller. The first caller does
    /// all of it on its own thread: work handed to the pool could be a caller waiting on this one.
    pub(crate) fn get(&self, key: &str) -> Result<Option<Arc<KcClosed>>, String> {
        let Some(rec) = (self.rec_of)(key) else {
            return Ok(None);
        };
        let named = |e: String| format!("design B release macros: macro {key}: {e}");
        let rec = rec.map_err(named)?;
        let slot = {
            let mut m = self.by_key.lock().unwrap_or_else(|e| e.into_inner());
            Arc::clone(m.entry(key.to_string()).or_default())
        };
        slot.get_or_init(|| self.close(&rec).map(Arc::new).map_err(named))
            .clone()
            .map(Some)
    }

    fn close(&self, rec: &Arc<GroupRec>) -> Result<KcClosed, String> {
        let t = Instant::now();
        let ms = || t.elapsed().as_secs_f64() * 1e3;
        let mut c = close(rec, PMAX)?;
        let found = ms();
        check(rec, &c)?;
        for it in &mut c.items {
            let moved = it.rc0.iter().zip(&it.delta);
            it.moved = moved
                .map(|(r, &d)| value_delta(r, d))
                .collect::<Option<_>>()
                .ok_or("a delta past an i64")?;
        }
        c.rec = Some(Arc::clone(rec));
        let mut m = self.made.lock().unwrap_or_else(|e| e.into_inner());
        m.records += 1;
        m.items += c.items.len();
        m.ms[0] += found;
        m.ms[1] += ms() - found;
        Ok(c)
    }

    /// The classes and reductions of the records among `closed` ([`Reduced`]), kept for the blocks
    /// that use the same records. The lock is not held while they are made.
    pub(crate) fn reduced(&self, closed: &[Option<Arc<KcClosed>>]) -> Result<Arc<Reduced>, String> {
        let mut recs: Vec<Arc<KcClosed>> = closed.iter().flatten().cloned().collect();
        recs.sort_by_key(|c| Arc::as_ptr(c) as usize);
        recs.dedup_by(|a, b| Arc::ptr_eq(a, b));
        let key: Vec<usize> = recs.iter().map(|c| Arc::as_ptr(c) as usize).collect();
        let sets = || self.sets.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(r) = sets().get(&key) {
            return Ok(Arc::clone(r));
        }
        let t = Instant::now();
        let r = Arc::new(Reduced::of(recs).map_err(|e| format!("design B release macros: {e}"))?);
        let ms = t.elapsed().as_secs_f64() * 1e3;
        self.made.lock().unwrap_or_else(|e| e.into_inner()).ms[2] += ms;
        let mut m = sets();
        if m.len() >= SETS {
            m.clear();
        }
        Ok(Arc::clone(m.entry(key).or_insert(r)))
    }

    /// ★ Closes the record of each of `keys` as a block that uses it would ([`Self::get`]), and makes the
    /// reductions over all of them: the release's own check, since a verify closes only the records
    /// its block uses. Returns how many; a key with no record or a record that fails is refused.
    pub(crate) fn check_every<'k>(
        &self,
        keys: impl Iterator<Item = &'k str>,
    ) -> Result<usize, String> {
        let closed = keys
            .collect::<Vec<_>>()
            .into_par_iter()
            .map(|k| match self.get(k)? {
                Some(c) => Ok(Some(c)),
                None => Err(format!("macro {k}: no record")),
            })
            .collect::<Result<Vec<_>, String>>()?;
        self.reduced(&closed)?;
        Ok(closed.len())
    }

    /// What it closed so far.
    pub(crate) fn made(&self) -> Made {
        *self.made.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// ★ The leaf classes (bodies and word offsets) of the closed items of the records a block uses: one
/// template of layout v3 a class, and its reduction over all its items there ([`class_red`]).
pub(crate) struct Reduced {
    recs: Vec<Arc<KcClosed>>,
    /// Per record, per item: its class, and per reduced lane the recipe it takes (a literal lane by
    /// its place in the group's).
    items: Vec<Vec<(u32, Vec<Rc>)>>,
    reds: Vec<super::items::Red>,
    /// Each class's template once used.
    tmpls: Vec<OnceLock<Arc<super::items::Tmpl>>>,
}

impl Reduced {
    fn of(recs: Vec<Arc<KcClosed>>) -> Result<Self, String> {
        let mut classes: HashMap<(&[u128], &[u32]), u32> = HashMap::new();
        let mut of_class: Vec<Vec<(&CItem, Vec<Rc>)>> = Vec::new();
        let mut at: Vec<Vec<(u32, usize)>> = Vec::with_capacity(recs.len());
        for c in &recs {
            // The literal lanes by their place in the group's, in the items' order.
            let mut slot = 0u64;
            let of_item = |it: &'_ CItem| -> Vec<Rc> {
                let place = |r: &Rc| match r {
                    Rc::Slot(_) => {
                        slot += 1;
                        Rc::Slot(slot - 1)
                    }
                    r => *r,
                };
                it.rc0.iter().map(place).collect()
            };
            let lanes: Vec<Vec<Rc>> = c.items.iter().map(of_item).collect();
            let mut mine = Vec::with_capacity(c.items.len());
            for (it, rc) in c.items.iter().zip(lanes) {
                let n = classes.len() as u32;
                let x = *classes.entry((&it.bodies, &it.woff)).or_insert(n);
                if x == n {
                    of_class.push(Vec::new());
                }
                let its = &mut of_class[x as usize];
                mine.push((x, its.len()));
                its.push((it, rc));
            }
            at.push(mine);
        }
        let made: Vec<(super::items::Red, Vec<usize>)> = of_class
            .par_iter()
            .map(|items| class_red(items))
            .collect::<Result<_, String>>()?;
        let red = |&(x, i): &(u32, usize)| {
            let rc = &of_class[x as usize][i].1;
            (x, made[x as usize].1.iter().map(|&l| rc[l]).collect())
        };
        let items = at.iter().map(|m| m.iter().map(red).collect()).collect();
        let reds: Vec<_> = made.into_iter().map(|m| m.0).collect();
        Ok(Reduced {
            items,
            tmpls: vec![OnceLock::new(); reds.len()],
            reds,
            recs,
        })
    }

    /// Per item of `c` its class and its reduced lanes' recipes; `None`: not one of these records.
    fn items_of(&self, c: &Arc<KcClosed>) -> Option<&[(u32, Vec<Rc>)]> {
        let i = self.recs.iter().position(|r| Arc::ptr_eq(r, c))?;
        Some(&self.items[i])
    }

    /// The reduction of leaf class `x`.
    pub(crate) fn red_of(&self, x: usize) -> &super::items::Red {
        &self.reds[x]
    }

    /// Leaf class `x`'s template, from its item `it`, under the process's one ROM; refused by name for
    /// a leaf the ROM does not hold.
    pub(crate) fn tmpl_of(
        &self,
        x: usize,
        it: &CItem,
        rom: super::items::RowsOf<'_>,
    ) -> Result<Arc<super::items::Tmpl>, String> {
        if let Some(t) = self.tmpls[x].get() {
            return Ok(Arc::clone(t));
        }
        let t = Arc::new(super::items::tmpl_of(&it.bodies, &it.woff, rom)?);
        Ok(Arc::clone(self.tmpls[x].get_or_init(|| t)))
    }
}

/// The release macros' closed items ([`ClosedLib`]); `None` with no release macros.
pub(crate) fn closed_lib() -> Result<Option<&'static ClosedLib>, String> {
    static LIB: OnceLock<Result<Option<ClosedLib>, String>> = OnceLock::new();
    LIB.get_or_init(|| {
        #[cfg(feature = "canon-tiers")]
        if let Some((_, file)) = super::super::verify::release_macros()? {
            return Ok(Some(ClosedLib::new(|k| file.get(k))));
        }
        Ok(None)
    })
    .as_ref()
    .map(Option::as_ref)
    .map_err(Clone::clone)
}

/// Per group of program `of` (plan order): a K or C group's key without the release
/// prologue's digest ([`WhirBlockPlan::s2_group_key`]); `None` for every other group. The prover
/// completes it with its program's prologue digest ([`full_keys`]).
pub(crate) fn kc_keys(plan: &WhirBlockPlan, of: PartsOf) -> Result<Vec<Option<String>>, String> {
    let groups = plan.s2_groups_of(of)?;
    let classes = plan.group_classes_of(&groups);
    groups
        .par_iter()
        .zip(&classes)
        .map(|(&g, c)| {
            if matches!(c, 'K' | 'C') {
                plan.s2_group_key(g).map(Some)
            } else {
                Ok(None)
            }
        })
        .collect()
}

/// ★ Per group: the closed items of its release macro (`keys[g]`, a K / C group's full key), if any:
/// the prover's and the verifier's one way to them. The distinct keys' beside each other.
pub(crate) fn closed_of<K: AsRef<str>>(
    keys: &[Option<K>],
) -> Result<Vec<Option<Arc<KcClosed>>>, String> {
    let Some(lib) = closed_lib()? else {
        return Ok(vec![None; keys.len()]);
    };
    let _own = super::items::full_check().then(full_walk_alone);
    let of = |k: &Option<K>| k.as_ref().map(|k| k.as_ref().to_string());
    let distinct: std::collections::BTreeSet<String> = keys.iter().filter_map(of).collect();
    let made = distinct
        .into_par_iter()
        .map(|k| lib.get(&k).map(|c| (k, c)))
        .collect::<Result<HashMap<_, _>, String>>()?;
    Ok(keys
        .iter()
        .map(|k| of(k).and_then(|k| made.get(&k).cloned().flatten()))
        .collect())
}

/// The full check's second walk shows it closed no record by the library's counter
/// ([`super::full_emission`]); a two-card block's leaves are checked beside each other, so while one
/// walks in full no other closes a record. Held by that walk and, under the full check, by
/// [`closed_of`].
pub(super) fn full_walk_alone() -> std::sync::MutexGuard<'static, ()> {
    static ALONE: Mutex<()> = Mutex::new(());
    ALONE.lock().unwrap_or_else(|e| e.into_inner())
}

/// The full keys of [`kc_keys`] under the release prologue digest `rel` ([`super::release_rel`]).
pub(crate) fn full_keys(keys: &[Option<String>], rel: u128) -> Vec<Option<String>> {
    keys.iter()
        .map(|k| k.as_ref().map(|k| format!("{k}|rel{rel:x}")))
        .collect()
}

/// Per group of program `of`: whether it is a K or C group.
pub(crate) fn kc_groups(plan: &WhirBlockPlan, of: PartsOf) -> Result<Vec<bool>, String> {
    let groups = plan.s2_groups_of(of)?;
    Ok(plan
        .group_classes_of(&groups)
        .iter()
        .map(|c| matches!(c, 'K' | 'C'))
        .collect())
}

/// A record of `reps` repeats of [A(own o), B(own o + 1, carried 2, val 7)] (own moving by 5 a
/// repeat), then one leaf with a literal lane, then 3 more repeats at another start (tests).
#[cfg(test)]
pub(crate) fn test_rec(reps: u32) -> GroupRec {
    let run = |body: u128, count: u32, base: Vec<Rc>, stride: Vec<i64>| Run {
        body,
        count,
        base,
        stride,
    };
    let mut runs = Vec::new();
    for q in 0..u64::from(reps) {
        runs.push(run(0xa, 1, vec![Rc::Own(5 * q)], vec![0]));
        runs.push(run(
            0xb,
            1,
            vec![Rc::Own(5 * q + 1), Rc::Carried(2), Rc::Val(7)],
            vec![0, 0, 0],
        ));
    }
    runs.push(run(0xc, 1, vec![Rc::Slot(0), Rc::Own(9)], vec![0, 0]));
    for q in 0..3u64 {
        runs.push(run(0xa, 1, vec![Rc::Own(100 + 5 * q)], vec![0]));
        runs.push(run(
            0xb,
            1,
            vec![Rc::Own(100 + 5 * q + 1), Rc::Carried(2), Rc::Val(7)],
            vec![0, 0, 0],
        ));
    }
    GroupRec {
        runs,
        slots: vec![42],
        addrs: 200,
        b3: 0,
        b2: 0,
        outputs: Vec::new(),
        unread: Vec::new(),
        front_reads: Vec::new(),
        label: 0,
        label_fixed: false,
        stream: [0; 32],
        slot_words: SlotWords::default(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rec(reps: u32) -> GroupRec {
        test_rec(reps)
    }

    /// ★ A record's closed items are multi-leaf repeated items that pass the load check, and a
    /// mutated closed item (a delta, a repeat count, a word, a literal lane in a repeated item)
    /// is refused at load.
    #[test]
    fn a_mutated_closed_item_is_refused_at_load() {
        let r = rec(10);
        let c = close(&r, PMAX).expect("closed");
        assert_eq!(check(&r, &c), Ok(()));
        assert_eq!(c.leaves(), 2 * 10 + 1 + 2 * 3);
        let shape: Vec<(u32, u32)> = c.items.iter().map(|i| (i.per, i.n)).collect();
        assert_eq!(shape, vec![(2, 10), (1, 1), (2, 3)]);
        // A changed delta.
        let mut m = c.clone();
        m.items[0].delta[0] += 1;
        assert!(check(&r, &m).unwrap_err().contains("not the record's"));
        // One repeat fewer: the items no longer cover the record.
        let mut m = c.clone();
        m.items[0].n -= 1;
        assert!(check(&r, &m).unwrap_err().contains("leaves, the record"));
        // A changed word (the carried cell).
        let mut m = c.clone();
        m.items[2].rc0[2] = Rc::Carried(3);
        assert!(check(&r, &m).unwrap_err().contains("not the record's"));
        // A moved argument cell.
        let mut m = c.clone();
        m.items[0].delta[2] = 1;
        assert!(check(&r, &m).unwrap_err().contains("does not move"));
        // A literal lane in a repeated item.
        let mut m = c.clone();
        m.items[0].rc0[0] = Rc::Slot(0);
        m.items[0].delta[0] = 0;
        assert!(check(&r, &m).unwrap_err().contains("literal lane"));
    }

    /// ★ A record is closed once, whoever asks first: every thread gets the same items, they are those
    /// of that very record, a key the release lacks has none, and a record that fails, as the decoder's
    /// or as its own closing's, is refused to every caller beside a sound one.
    #[test]
    fn a_record_is_closed_once_on_first_use() {
        let good = Arc::new(rec(10));
        // A front-end word moving by i64::MIN: its value's move is no i64, so its class has no reduction.
        let mut far = rec(1);
        far.runs[0] = Run {
            body: 0xe,
            count: 2,
            base: vec![Rc::FrontEnd(1 << 63)],
            stride: vec![i64::MIN],
        };
        let (a, b) = (Arc::clone(&good), Arc::new(far));
        let lib = ClosedLib::new(move |k| match k {
            "good" => Some(Ok(Arc::clone(&a))),
            "far" => Some(Ok(Arc::clone(&b))),
            "other" => Some(Ok(Arc::new(rec(7)))),
            "bad" => Some(Err("a fitted word (Aff)".to_string())),
            _ => None,
        });
        let all: Vec<_> = (0..64).into_par_iter().map(|_| lib.get("good")).collect();
        let first = lib.get("good").expect("closed").expect("held");
        for c in all {
            assert!(Arc::ptr_eq(&c.expect("closed").expect("held"), &first));
        }
        assert_eq!((lib.made().records, lib.made().items), (1, 3));
        assert!(first.is_of(&good) && !first.is_of(&Arc::new(rec(10))));
        // Two records of the same leaf classes share them, whatever the groups' order and number.
        let (g, o) = (Some(Arc::clone(&first)), lib.get("other").expect("closed"));
        let both = lib
            .reduced(&[g.clone(), None, o.clone(), g.clone()])
            .expect("reduced");
        assert!(Arc::ptr_eq(
            &both,
            &lib.reduced(&[o.clone(), g.clone()]).expect("reduced")
        ));
        assert_eq!((both.recs.len(), both.reds.len()), (2, 2));
        let other = both
            .items_of(o.as_ref().expect("held"))
            .expect("one of them");
        let classes = |i: &[(u32, Vec<Rc>)]| i.iter().map(|x| x.0).collect::<Vec<_>>();
        assert_eq!(
            classes(both.items_of(&first).expect("one of them")),
            classes(other)
        );
        let alone = lib.reduced(std::slice::from_ref(&g)).expect("reduced");
        assert!(
            alone.items_of(&first).is_some() && alone.items_of(o.as_ref().expect("held")).is_none()
        );
        assert!(matches!(lib.get("none"), Ok(None)));
        for _ in 0..2 {
            let e = lib.get("bad").err().expect("refused");
            assert!(e.contains("macro bad: a fitted word"), "{e}");
        }
        let far: Vec<_> = (0..8)
            .into_par_iter()
            .map(|_| lib.get("far").err())
            .collect();
        for e in far {
            let e = e.expect("refused");
            assert!(e.contains("macro far: a delta past an i64"), "{e}");
        }
        assert_eq!(lib.made().records, 2);
        // The release's check closes every record, and one that fails fails it by name.
        assert_eq!(lib.check_every(["good", "other"].into_iter()), Ok(2));
        for (k, what) in [
            ("far", "past an i64"),
            ("bad", "fitted"),
            ("none", "no record"),
        ] {
            let e = lib.check_every(["good", k].into_iter()).unwrap_err();
            assert!(e.contains(k) && e.contains(what), "{e}");
        }
    }
}
