//! Layout v3 (one-card file version 44, design W's 45; 23 is retired and refused by name): a K / C
//! group's CLOSED items, read from its release macro
//! record (design B M1 step 1). A record's items (leaves per repeat, repeats) are made the first
//! time a group takes it, once a process for each source of them (the search, or the K / C bundle
//! that ships them: [`ClosedLib::get_from`]), from the record alone, never from a block's values:
//! the top level of desc1t's greedy period search (`sched2_desc.rs` `compress`) over the record's leaves in recipe form, where a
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
#[inline]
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

/// The shipped form of a record's closed items (the K / C bundle's section (e)): the record's
/// distinct leaf bodies (a count, then each id), then per item its leaves a repeat, its repeats,
/// per leaf its body's place in that list and its word count, then per word its recipe (a tag,
/// then its payload) and its recipe delta (zigzag). Every number past the bodies is an LEB128
/// varint. Canonical: [`decode`] refuses another form of the same items (an overlong varint, a
/// body listed twice, out of order or unused, bytes left over), so the bytes are a function of the
/// items.
pub(crate) fn encode(c: &KcClosed) -> Vec<u8> {
    let mut ids: Vec<u128> = c
        .items
        .iter()
        .flat_map(|i| i.bodies.iter().copied())
        .collect();
    ids.sort_unstable();
    ids.dedup();
    let mut out = Vec::new();
    let var = |out: &mut Vec<u8>, mut x: u64| loop {
        let b = (x & 0x7f) as u8;
        x >>= 7;
        if x == 0 {
            out.push(b);
            break;
        }
        out.push(b | 0x80);
    };
    var(&mut out, ids.len() as u64);
    for h in &ids {
        out.extend_from_slice(&h.to_le_bytes());
    }
    var(&mut out, c.items.len() as u64);
    for it in &c.items {
        var(&mut out, u64::from(it.per));
        var(&mut out, u64::from(it.n));
        for (j, b) in it.bodies.iter().enumerate() {
            var(
                &mut out,
                ids.binary_search(b).expect("a listed body") as u64,
            );
            var(&mut out, u64::from(it.woff[j + 1] - it.woff[j]));
        }
        for (r, &d) in it.rc0.iter().zip(&it.delta) {
            let (tag, a, b) = match *r {
                Rc::Own(x) => (0, x, None),
                Rc::B3(x) => (1, x, None),
                Rc::B2(x) => (2, x, None),
                Rc::Carried(x) => (3, u64::from(x), None),
                Rc::Answer(x) => (4, u64::from(x), None),
                Rc::FrontEnd(x) => (5, x, None),
                Rc::Val(x) => (6, x, None),
                Rc::Aff(x, y) => (7, x, Some(y)),
                Rc::Slot(x) => (8, x, None),
            };
            out.push(tag);
            var(&mut out, a);
            if let Some(b) = b {
                var(&mut out, b);
            }
            var(&mut out, ((d << 1) ^ (d >> 63)) as u64);
        }
    }
    out
}

/// [`encode`]'s inverse for a record of `leaves` leaves, strict: refused by name when truncated,
/// with bytes left over, an overlong or out-of-range number, a body list not strictly increasing,
/// an unknown recipe tag, an item of no leaf or no repeat, a count past what the bytes left can
/// hold, or items of another leaf count than `leaves`. The items it returns are NOT yet the
/// record's: [`check`] holds them to it before any use.
pub(crate) fn decode(d: &[u8], leaves: usize) -> Result<KcClosed, String> {
    let bad = |what: &str| format!("shipped closed items: {what}: refused");
    let mut at = 0usize;
    let mut var = |at: &mut usize| -> Result<u64, String> {
        let mut x = 0u64;
        for k in 0..10 {
            let b = *d.get(*at).ok_or_else(|| bad("truncated"))?;
            *at += 1;
            if k == 9 && b > 1 {
                return Err(bad("a number past 64 bits"));
            }
            x |= u64::from(b & 0x7f) << (7 * k);
            if b & 0x80 == 0 {
                if b == 0 && k > 0 {
                    return Err(bad("an overlong number"));
                }
                return Ok(x);
            }
        }
        Err(bad("a number past 64 bits"))
    };
    // A count of things each at least one byte long, held to the bytes left.
    let count = |at: &mut usize, var: &mut dyn FnMut(&mut usize) -> Result<u64, String>| {
        let n = var(at)?;
        usize::try_from(n)
            .ok()
            .filter(|&n| n <= d.len() - *at)
            .ok_or_else(|| bad("a count past the bytes left"))
    };
    let u32_of = |x: u64| u32::try_from(x).map_err(|_| bad("a number past 32 bits"));
    let n_ids = count(&mut at, &mut var)?;
    // Every listed body is some leaf's.
    if n_ids > leaves {
        return Err(bad("more bodies than the record's leaves"));
    }
    let mut ids = Vec::with_capacity(n_ids);
    for _ in 0..n_ids {
        let s = d.get(at..at + 16).ok_or_else(|| bad("truncated"))?;
        at += 16;
        let h = u128::from_le_bytes(s.try_into().expect("16 bytes"));
        if ids.last().is_some_and(|&l| l >= h) {
            return Err(bad("the bodies are not strictly increasing"));
        }
        ids.push(h);
    }
    let mut used = vec![false; ids.len()];
    let n_items = count(&mut at, &mut var)?;
    // Every reservation below is bounded by the record's leaf count (each item holds a leaf at
    // least; the leaves of the items read so far never pass it), not by the entry's length.
    if n_items > leaves {
        return Err(bad("more items than the record's leaves"));
    }
    let mut items = Vec::with_capacity(n_items);
    let mut seen = 0usize;
    for _ in 0..n_items {
        let per = u32_of(var(&mut at)?)?;
        let n = u32_of(var(&mut at)?)?;
        if per == 0 || n == 0 {
            return Err(bad("an item of no leaf or no repeat"));
        }
        seen = (per as usize)
            .checked_mul(n as usize)
            .and_then(|l| seen.checked_add(l))
            .filter(|&s| s <= leaves)
            .ok_or_else(|| bad("items of more leaves than the record's"))?;
        let mut it = CItem {
            per,
            n,
            bodies: Vec::with_capacity(per as usize),
            woff: Vec::with_capacity(per as usize + 1),
            rc0: Vec::new(),
            delta: Vec::new(),
            moved: Vec::new(),
        };
        it.woff.push(0);
        for _ in 0..per {
            let b = usize::try_from(var(&mut at)?).map_err(|_| bad("a body place"))?;
            it.bodies.push(
                *ids.get(b)
                    .ok_or_else(|| bad("a body place past the list"))?,
            );
            used[b] = true;
            let w = u32_of(var(&mut at)?)?;
            let last = *it.woff.last().expect("one offset");
            it.woff.push(
                last.checked_add(w)
                    .ok_or_else(|| bad("a word offset past 32 bits"))?,
            );
        }
        let words = *it.woff.last().expect("one offset") as usize;
        if words > d.len() - at {
            return Err(bad("a count past the bytes left"));
        }
        for _ in 0..words {
            let tag = *d.get(at).ok_or_else(|| bad("truncated"))?;
            at += 1;
            let a = var(&mut at)?;
            let r = match tag {
                0 => Rc::Own(a),
                1 => Rc::B3(a),
                2 => Rc::B2(a),
                3 => Rc::Carried(u32_of(a)?),
                4 => Rc::Answer(u32_of(a)?),
                5 => Rc::FrontEnd(a),
                6 => Rc::Val(a),
                7 => Rc::Aff(a, var(&mut at)?),
                8 => Rc::Slot(a),
                _ => return Err(bad("an unknown recipe tag")),
            };
            let z = var(&mut at)?;
            it.rc0.push(r);
            let delta = ((z >> 1) as i64) ^ -((z & 1) as i64);
            // One form per item: a single repeat has no step.
            if n == 1 && delta != 0 {
                return Err(bad("a step on an item of one repeat"));
            }
            it.delta.push(delta);
        }
        items.push(it);
    }
    if at != d.len() {
        return Err(bad("bytes past the last item"));
    }
    if used.contains(&false) {
        return Err(bad("a listed body no item uses"));
    }
    let mut c = KcClosed {
        items,
        bodies: Vec::new(),
        rec: None,
    };
    // Room for the leaves is made only for the record's own count.
    let total = c.items.iter().try_fold(0usize, |s, i| {
        s.checked_add((i.per as usize).checked_mul(i.n as usize)?)
    });
    if total != Some(leaves) {
        return Err(bad(&format!(
            "items of {total:?} leaves for a record of {leaves}"
        )));
    }
    c.bodies.reserve(leaves);
    for it in &c.items {
        for _ in 0..it.n {
            c.bodies.extend_from_slice(&it.bodies);
        }
    }
    Ok(c)
}

/// ★ Every repeat of every item is exact in the integers: for each item of two repeats or more and
/// each word with a delta, its payload plus `(n - 1) x delta`, computed in i128, stays in
/// `[0, 2^64)` (so every repeat between does). [`check`] compares recipes modulo 2^64
/// ([`rc_moved`] wraps), so without this an item whose delta wraps (leaves `Val(1)` and
/// `Val(2^63 + 10)` as one item of 2 repeats) passes it while the direct path adds the wrapped
/// delta in the field: a level-1 word that is not the record's. Together with [`check`]'s equality
/// at every repeat, each repeat is the record's leaf in the integers. The search ([`close`]) only
/// joins leaves whose steps are exact, so its items always pass; the shipped ones are held to it.
pub(crate) fn exact(c: &KcClosed) -> Result<(), String> {
    for it in c.items.iter().filter(|it| it.n >= 2) {
        let last = i128::from(it.n) - 1;
        for (r, &d) in it.rc0.iter().zip(&it.delta).filter(|(_, d)| **d != 0) {
            let (_, x) =
                moving(r).ok_or("layout v3: a closed item moves a word that does not move")?;
            let end = i128::from(x) + last * i128::from(d);
            if !(0..1i128 << 64).contains(&end) {
                return Err(format!(
                    "layout v3: a closed item's word leaves the integers over its {} repeats \
                     (payload {x}, delta {d}): refused",
                    it.n
                ));
            }
        }
    }
    Ok(())
}

/// Whether two closings are the same items, item for item (the value deltas aside: they follow).
fn same_items(a: &KcClosed, b: &KcClosed) -> bool {
    a.bodies == b.bodies
        && a.items.len() == b.items.len()
        && a.items.iter().zip(&b.items).all(|(x, y)| {
            (x.per, x.n, &x.bodies, &x.woff, &x.rc0, &x.delta)
                == (y.per, y.n, &y.bodies, &y.woff, &y.rc0, &y.delta)
        })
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
    /// A slot per macro key and source of its items: the bundle that ships them (its file digest)
    /// with the full check on or off, or `None`, the search. So no caller gets another source's
    /// items or refusal, nor items the full check skipped once it is on.
    by_key: Mutex<HashMap<(String, Source), Arc<Slot>>>,
    /// The reductions over the sets of records blocks used, by the records' addresses (they live as
    /// long as the library).
    sets: Mutex<HashMap<Vec<usize>, Arc<Reduced>>>,
    made: Mutex<Made>,
}

/// The sets of records a library keeps the reductions of.
const SETS: usize = 16;

type RecOf = dyn Fn(&str) -> Option<Result<Arc<GroupRec>, String>> + Send + Sync;
type Slot = OnceLock<Result<Arc<KcClosed>, String>>;
type Source = Option<(crate::lfm::verifier_key::KeyDigest, bool)>;

/// What a library closed so far: records (one closed from two sources counts twice), items, and
/// the milliseconds of finding the items, of checking them against their records (CPU) and of the classes' reductions (wall).
#[derive(Clone, Copy, Default)]
pub(crate) struct Made {
    pub(crate) records: usize,
    /// Of `records`, those whose items came from the pinned K / C bundle (checked, not searched).
    pub(crate) shipped: usize,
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
    /// record by the search and checked against it ([`check`]) by the first caller while any other
    /// waits, then the same for every caller of the search; a record that fails is refused to each of
    /// them. The first caller does all of it on its own thread: work handed to the pool could be a
    /// caller waiting on this one.
    pub(crate) fn get(&self, key: &str) -> Result<Option<Arc<KcClosed>>, String> {
        self.get_from(key, None)
    }

    /// [`Self::get`], the items taken from `shipped` (the K / C bundle a verifier key pinned)
    /// when it holds this key's: decoded ([`decode`]) and held to the record by the same
    /// [`check`] as a search's, so only the search is skipped. A key the bundle lacks is searched.
    pub(crate) fn get_from(
        &self,
        key: &str,
        shipped: Option<&crate::lfm::kc_bundle::KcBundle>,
    ) -> Result<Option<Arc<KcClosed>>, String> {
        self.get_checked(key, shipped, super::items::full_check())
    }

    /// [`Self::get_from`], under the full check or not (`full`).
    fn get_checked(
        &self,
        key: &str,
        shipped: Option<&crate::lfm::kc_bundle::KcBundle>,
        full: bool,
    ) -> Result<Option<Arc<KcClosed>>, String> {
        let Some(rec) = (self.rec_of)(key) else {
            return Ok(None);
        };
        let named = |e: String| format!("design B release macros: macro {key}: {e}");
        let rec = rec.map_err(named)?;
        let bytes = shipped.and_then(|b| b.closed_items(key));
        let source = bytes.and(shipped).map(|b| (b.file_digest, full));
        let slot = {
            let mut m = self.by_key.lock().unwrap_or_else(|e| e.into_inner());
            Arc::clone(m.entry((key.to_string(), source)).or_default())
        };
        slot.get_or_init(|| self.close(&rec, bytes, full).map(Arc::new).map_err(named))
            .clone()
            .map(Some)
    }

    /// The record's items: decoded from `shipped` if given, else searched ([`close`]); then
    /// checked against the record ([`check`]) either way, and shipped ones against the search's
    /// under the full check (`full`).
    fn close(
        &self,
        rec: &Arc<GroupRec>,
        shipped: Option<&[u8]>,
        full: bool,
    ) -> Result<KcClosed, String> {
        let t = Instant::now();
        let ms = || t.elapsed().as_secs_f64() * 1e3;
        let mut c = match shipped {
            Some(b) => decode(b, rec.leaves())?,
            None => close(rec, PMAX)?,
        };
        let found = ms();
        check(rec, &c)?;
        exact(&c)?;
        // Under the full check (gates, DBV_CROSS), shipped items are also the search's, item for
        // item: a closing is not unique ((2, 10) or (2, 5) + (2, 5)), and another one, sound by
        // `check` + `exact`, only changes the layout (an honest proof refused), which this names.
        if shipped.is_some() && full {
            let own = close(rec, PMAX)?;
            if !same_items(&own, &c) {
                return Err("the shipped closed items are not the search's: refused".into());
            }
        }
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
        m.shipped += usize::from(shipped.is_some());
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

    /// ★ The release's check of the K / C bundle's shipped items (`b`'s section (e)) against
    /// every release macro of `keys`: each record searched afresh here ([`close`]; the check
    /// rests on nothing the process closed before) and checked ([`check`]); the bundle must hold, for exactly these keys, the encoding of those
    /// very items ([`encode`]), and each shipped entry must decode for its record, pass the
    /// checks a verify runs on it ([`check`], [`exact`]) and be the search's items, item for item.
    /// Returns how many.
    pub(crate) fn check_shipped<'k>(
        &self,
        keys: impl Iterator<Item = &'k str>,
        b: &crate::lfm::kc_bundle::KcBundle,
    ) -> Result<usize, String> {
        let keys: Vec<&str> = keys.collect();
        if keys.len() != b.closed.len() {
            return Err(format!(
                "the K / C bundle ships closed items for {} records, the release macros hold {}",
                b.closed.len(),
                keys.len()
            ));
        }
        keys.into_par_iter()
            .map(|k| {
                let named = |e: String| format!("macro {k}: {e}");
                // A fresh search of the record, not the library's items.
                let rec = (self.rec_of)(k)
                    .ok_or_else(|| named("no record".into()))?
                    .map_err(named)?;
                let own = close(&rec, PMAX).map_err(named)?;
                check(&rec, &own).map_err(named)?;
                let bytes = b
                    .closed_items(k)
                    .ok_or_else(|| named("the K / C bundle ships no closed items".into()))?;
                if encode(&own) != bytes {
                    return Err(named(
                        "the K / C bundle's closed items are not the search's".into(),
                    ));
                }
                let shipped = decode(bytes, rec.leaves()).map_err(named)?;
                check(&rec, &shipped).map_err(named)?;
                exact(&shipped).map_err(named)?;
                if !same_items(&own, &shipped) {
                    return Err(named(
                        "the K / C bundle's closed items decode to other items".into(),
                    ));
                }
                Ok(())
            })
            .collect::<Result<Vec<()>, String>>()
            .map(|v| v.len())
    }

    /// The shipped form of every record of `keys` ([`encode`]), each searched and checked
    /// ([`Self::get`]), by the key's digest ([`crate::lfm::kc_bundle::closed_digest`]):
    /// the K / C bundle's section (e) as the release generation writes it.
    pub(crate) fn shipped_section<'k>(
        &self,
        keys: impl Iterator<Item = &'k str>,
    ) -> Result<std::collections::BTreeMap<crate::lfm::verifier_key::KeyDigest, Vec<u8>>, String>
    {
        keys.map(|k| {
            let c = self
                .get(k)?
                .ok_or_else(|| format!("macro {k}: no record"))?;
            Ok((crate::lfm::kc_bundle::closed_digest(k), encode(&c)))
        })
        .collect()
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
    shipped: Option<&crate::lfm::kc_bundle::KcBundle>,
) -> Result<Vec<Option<Arc<KcClosed>>>, String> {
    let Some(lib) = closed_lib()? else {
        return Ok(vec![None; keys.len()]);
    };
    let _own = super::items::full_check().then(full_walk_alone);
    let of = |k: &Option<K>| k.as_ref().map(|k| k.as_ref().to_string());
    let distinct: std::collections::BTreeSet<String> = keys.iter().filter_map(of).collect();
    let made = distinct
        .into_par_iter()
        .map(|k| lib.get_from(&k, shipped).map(|c| (k, c)))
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
        stream: [0; crate::lfm::verifier_key::KEY_DIGEST_BYTES],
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
    /// A K / C bundle (format 4) whose section (e) is `closed` (nothing else in it).
    fn bundle_of(
        closed: &std::collections::BTreeMap<crate::lfm::verifier_key::KeyDigest, Vec<u8>>,
    ) -> crate::lfm::kc_bundle::KcBundle {
        use crate::lfm::kc_bundle::{KC_SOURCE_DIGEST, KcBundle, ReleaseIds, write_bundle_with};
        let ids = ReleaseIds {
            elf: [1; crate::lfm::verifier_key::KEY_DIGEST_BYTES],
            shape_table: [2; 32],
            rom: [3; crate::lfm::verifier_key::KEY_DIGEST_BYTES],
            macros: [4; crate::lfm::verifier_key::KEY_DIGEST_BYTES],
        };
        let none = std::collections::BTreeMap::new();
        let bytes = write_bundle_with(&ids, &KC_SOURCE_DIGEST, &none, &none, &none, &[], closed);
        KcBundle::parse(&bytes).expect("the bundle parses")
    }

    /// ★ Shipped closed items (the K / C bundle's section (e)): the shipped form round-trips to the
    /// search's items, a verify that takes them from the bundle skips the search but not the
    /// check (a shipped item tampered so it still decodes is refused by the check, by name; one cut
    /// short or past its record's leaf count is refused by the decoder), a key the bundle lacks is
    /// searched, and the release's check of the bundle refuses shipped items that are not the
    /// search's, a missing entry and an extra one.
    #[test]
    fn shipped_closed_items_are_checked_like_searched_ones() {
        let r = Arc::new(rec(10));
        let c = close(&r, PMAX).expect("closed");
        let bytes = encode(&c);
        let back = decode(&bytes, r.leaves()).expect("decodes");
        assert_eq!(
            (back.items.clone(), back.bodies.clone()),
            (c.items.clone(), c.bodies.clone())
        );
        assert_eq!(encode(&back), bytes);
        assert!(
            decode(&bytes, r.leaves() + 1)
                .err()
                .expect("refused")
                .contains("for a record of")
        );
        // Room is made only up to the record's leaves: a record of fewer refuses before.
        let e = decode(&bytes, 2).err().expect("refused");
        assert!(e.contains("the record's"), "{e}");
        // One form per item: a step on an item of one repeat (the (1, 1) item's word) is refused.
        let mut one = c.clone();
        let single = one
            .items
            .iter()
            .position(|i| i.n == 1)
            .expect("a (1, 1) item");
        one.items[single].delta[0] = 3;
        let e = decode(&encode(&one), r.leaves()).err().expect("refused");
        assert!(e.contains("a step on an item of one repeat"), "{e}");
        assert!(
            decode(&bytes[..bytes.len() - 1], r.leaves())
                .err()
                .expect("refused")
                .contains("refused")
        );
        let mut long = bytes.clone();
        long.push(0);
        assert!(
            decode(&long, r.leaves())
                .err()
                .expect("refused")
                .contains("bytes past")
        );
        // The last word's delta moved by one (its zigzag varint's byte): it still decodes.
        let mut moved = bytes.clone();
        *moved.last_mut().expect("a byte") ^= 2;
        let m = decode(&moved, r.leaves()).expect("still decodes");
        assert!(check(&r, &m).expect_err("refused").contains("layout v3"));

        let (a, o) = (Arc::clone(&r), Arc::new(rec(7)));
        let o2 = Arc::clone(&o);
        let lib_of = move || {
            let (a, o) = (Arc::clone(&a), Arc::clone(&o2));
            ClosedLib::new(move |k| match k {
                "good" => Some(Ok(Arc::clone(&a))),
                "other" => Some(Ok(Arc::clone(&o))),
                _ => None,
            })
        };
        let digest = crate::lfm::kc_bundle::closed_digest;
        let mut sec = std::collections::BTreeMap::new();
        sec.insert(digest("good"), bytes.clone());
        sec.insert(digest("other"), encode(&close(&o, PMAX).expect("closed")));
        let good = bundle_of(&sec);
        // Taken from the bundle: the same items, the record's, counted as shipped.
        let lib = lib_of();
        let got = lib
            .get_from("good", Some(&good))
            .expect("taken")
            .expect("held");
        assert!(got.is_of(&r) && got.items == lib_of().get("good").unwrap().unwrap().items);
        assert_eq!((lib.made().records, lib.made().shipped), (1, 1));
        // A tampered shipped entry is refused by the verify's check, by name.
        let mut bad = sec.clone();
        bad.insert(digest("good"), moved.clone());
        let e = lib_of()
            .get_from("good", Some(&bundle_of(&bad)))
            .err()
            .expect("refused");
        assert!(e.contains("macro good") && e.contains("layout v3"), "{e}");
        // A key the bundle lacks is searched.
        let mut only = sec.clone();
        only.remove(&digest("other"));
        let lib = lib_of();
        assert!(
            lib.get_from("other", Some(&bundle_of(&only)))
                .unwrap()
                .is_some()
        );
        assert_eq!((lib.made().records, lib.made().shipped), (1, 0));
        // The release's check of section (e).
        let keys = || ["good", "other"].into_iter();
        assert_eq!(lib_of().check_shipped(keys(), &good), Ok(2));
        assert_eq!(lib_of().shipped_section(keys()), Ok(sec.clone()));
        let e = lib_of()
            .check_shipped(keys(), &bundle_of(&bad))
            .expect_err("refused");
        assert!(
            e.contains("macro good") && e.contains("not the search's"),
            "{e}"
        );
        let e = lib_of()
            .check_shipped(keys(), &bundle_of(&only))
            .expect_err("refused");
        assert!(e.contains("ships closed items for 1 records"), "{e}");
        let mut swapped = sec.clone();
        swapped.remove(&digest("other"));
        swapped.insert(digest("another"), Vec::new());
        let e = lib_of()
            .check_shipped(keys(), &bundle_of(&swapped))
            .expect_err("refused");
        assert!(
            e.contains("macro other") && e.contains("ships no closed items"),
            "{e}"
        );
    }
    /// ★ Review condition C1: an item whose delta wraps modulo 2^64 passes today's [`check`] alone
    /// and is refused by [`exact`], on its own and on the shipped path. The record: two one-leaf
    /// runs of one body, words `Val(1)` and `Val(2^63 + 10)` (a step past an i64: the search never
    /// joins them). The shipped item: one leaf, 2 repeats, `Val(1)`, the wrapped delta.
    #[test]
    fn a_shipped_item_whose_delta_wraps_is_refused() {
        let run = |v: u64| Run {
            body: 0xb,
            count: 1,
            base: vec![Rc::Val(v)],
            stride: vec![0],
        };
        let far = (1u64 << 63) + 10;
        let r = Arc::new(GroupRec {
            runs: vec![run(1), run(far)],
            ..test_rec(1)
        });
        let own = close(&r, PMAX).expect("closed");
        assert_eq!(own.items.len(), 2, "the search keeps the two leaves apart");
        assert_eq!((check(&r, &own), exact(&own)), (Ok(()), Ok(())));
        let wrapped = far.wrapping_sub(1) as i64;
        assert!(wrapped < 0, "the delta wraps");
        let it = CItem {
            per: 1,
            n: 2,
            bodies: vec![0xb],
            woff: vec![0, 1],
            rc0: vec![Rc::Val(1)],
            delta: vec![wrapped],
            moved: Vec::new(),
        };
        let bad = KcClosed {
            items: vec![it],
            bodies: vec![0xb, 0xb],
            rec: None,
        };
        // Today's check alone takes it: the new check is the one refusing.
        assert_eq!(check(&r, &bad), Ok(()));
        let e = exact(&bad).expect_err("refused");
        assert!(e.contains("leaves the integers"), "{e}");
        // The shipped path: decoded, checked, refused by name.
        let a = Arc::clone(&r);
        let lib = ClosedLib::new(move |_| Some(Ok(Arc::clone(&a))));
        let mut sec = std::collections::BTreeMap::new();
        sec.insert(crate::lfm::kc_bundle::closed_digest("k"), encode(&bad));
        let e = lib
            .get_from("k", Some(&bundle_of(&sec)))
            .err()
            .expect("refused");
        assert!(
            e.contains("macro k") && e.contains("leaves the integers"),
            "{e}"
        );
    }

    /// Review condition C4(c): the release's check of section (e) searches each record afresh. A
    /// library that already took another closing of the record from the bundle ((2, 5) + (2, 5)
    /// for the search's (2, 10): sound by `check` and `exact`, a different layout) still refuses
    /// that bundle against the search.
    #[test]
    fn the_release_check_compares_with_a_fresh_search() {
        let r = Arc::new(rec(10));
        let own = close(&r, PMAX).expect("closed");
        let alt = split_first(&own);
        assert_eq!((check(&r, &alt), exact(&alt)), (Ok(()), Ok(())));
        let a = Arc::clone(&r);
        let lib = ClosedLib::new(move |_| Some(Ok(Arc::clone(&a))));
        let mut sec = std::collections::BTreeMap::new();
        sec.insert(crate::lfm::kc_bundle::closed_digest("k"), encode(&alt));
        let b = bundle_of(&sec);
        let took = lib.get_checked("k", Some(&b), false);
        assert_eq!(took.expect("taken").expect("held").items.len(), 4);
        let e = lib
            .check_shipped(["k"].into_iter(), &b)
            .expect_err("refused");
        assert!(
            e.contains("macro k") && e.contains("not the search's"),
            "{e}"
        );
    }

    /// `own` with its first item, (2, 10), as (2, 5) + (2, 5): a closing of the same record that is
    /// sound by [`check`] and [`exact`] and not the search's.
    fn split_first(own: &KcClosed) -> KcClosed {
        assert_eq!((own.items[0].per, own.items[0].n), (2, 10));
        let mut alt = own.clone();
        let first = alt.items[0].clone();
        let mut second = first.clone();
        for (x, &d) in second.rc0.iter_mut().zip(&first.delta) {
            *x = rc_moved(x, d * 5);
        }
        alt.items[0].n = 5;
        second.n = 5;
        alt.items.insert(1, second);
        alt
    }

    /// A library over one record, and the bundle that ships `items` for its key, "k".
    fn lib_and_bundle(
        r: &GroupRec,
        items: &KcClosed,
    ) -> (ClosedLib, crate::lfm::kc_bundle::KcBundle) {
        let a = Arc::new(r.clone());
        let sec = [(crate::lfm::kc_bundle::closed_digest("k"), encode(items))];
        let lib = ClosedLib::new(move |_| Some(Ok(Arc::clone(&a))));
        (lib, bundle_of(&sec.into_iter().collect()))
    }

    /// ★ Each source of a record's closed items has its own slot: the search and a bundle that ships
    /// another closing each get their own items, whichever is asked first; the release's section is
    /// the search's encoding after a shipped fill too; and a refused shipped entry leaves the search
    /// working.
    #[test]
    fn each_source_of_closed_items_has_its_own_slot() {
        let r = rec(10);
        let own = close(&r, PMAX).expect("closed");
        let alt = split_first(&own);
        for shipped_first in [false, true] {
            let (lib, b) = lib_and_bundle(&r, &alt);
            for shipped in [shipped_first, !shipped_first, shipped_first] {
                let got = lib.get_checked("k", shipped.then_some(&b), false);
                let want = if shipped { &alt } else { &own };
                assert!(same_items(&got.expect("taken").expect("held"), want));
            }
            assert_eq!((lib.made().records, lib.made().shipped), (2, 1));
        }
        let (lib, b) = lib_and_bundle(&r, &alt);
        lib.get_checked("k", Some(&b), false).expect("taken");
        let sec = lib.shipped_section(["k"].into_iter()).expect("encoded");
        assert_eq!(sec.into_values().collect::<Vec<_>>(), [encode(&own)]);
        let mut bad = own.clone();
        bad.items[0].delta[0] += 1;
        let (lib, b) = lib_and_bundle(&r, &bad);
        for _ in 0..2 {
            let e = lib
                .get_checked("k", Some(&b), false)
                .err()
                .expect("refused");
            assert!(
                e.contains("macro k") && e.contains("not the record's"),
                "{e}"
            );
            let got = lib.get("k").expect("searched").expect("held");
            assert!(same_items(&got, &own));
        }
    }

    /// ★ Shipped items taken with the full check off are compared with the search once it is on.
    #[test]
    fn the_full_check_compares_items_taken_before_it() {
        let r = rec(10);
        let own = close(&r, PMAX).expect("closed");
        let (lib, b) = lib_and_bundle(&r, &split_first(&own));
        lib.get_checked("k", Some(&b), false).expect("taken");
        let e = lib.get_checked("k", Some(&b), true).err().expect("refused");
        assert!(
            e.contains("macro k") && e.contains("not the search's"),
            "{e}"
        );
    }
}
