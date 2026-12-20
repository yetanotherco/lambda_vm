//! Layout v3, one-card file version 23: a K / C group's CLOSED items, read from its release macro
//! record (design B M1 step 1). Each record's items (leaves per repeat, repeats) are made once a
//! process from the record alone, never from a block's values: the top level of desc1t's greedy
//! period search (`sched2_desc.rs` `compress`) over the record's leaves in recipe form, where a
//! leaf's class is its body and its words' recipe kinds, an argument cell (`Carried` /
//! `Answer`), a label-affine value (`Aff`) is in the class by identity, and a literal lane
//! (`Slot`) makes its leaf a class of its own. So only `Own` / `B3` / `B2` / `FrontEnd` / `Val`
//! words move from one repeat to the next, and those move the value by the same amount in every
//! instance: an item is affine in its values whatever the group's bases and arguments.
//!
//! The load check ([`check`]) expands every item in recipe space (its first repeat's recipes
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
}

/// A record's closed items, in its leaf order, and its leaves' bodies (the items' expansion).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct KcClosed {
    pub(crate) items: Vec<CItem>,
    pub(crate) bodies: Vec<u128>,
}

impl KcClosed {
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
fn recipe_leaves(rec: &GroupRec) -> Vec<(u128, Vec<Rc>)> {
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
                        .all(|((b, a), d)| {
                            *b as i128 - *a as i128 == *d as i128 * count as i128
                        })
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
            (
                toks[t0..t0 + p].iter().map(|t| t.count as usize).sum(),
                n,
            )
        };
        let mut it = CItem {
            per: per as u32,
            n: n as u32,
            bodies: Vec::with_capacity(per),
            woff: Vec::with_capacity(per + 1),
            rc0: Vec::new(),
            delta: Vec::new(),
        };
        for j in 0..per {
            let (b, w) = &leaves[first + j];
            it.bodies.push(*b);
            it.woff.push(it.rc0.len() as u32);
            it.rc0.extend_from_slice(w);
            if n >= 2 {
                for (x, y) in w.iter().zip(&leaves[first + per + j].1) {
                    it.delta.push(
                        rc_delta(x, y).ok_or("layout v3: a closed item's repeats differ")?,
                    );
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
    };
    c.bodies = expansion(&c)?.into_iter().map(|l| l.0).collect();
    Ok(c)
}

/// Every leaf of the items in recipe form: item repeat `q`'s word = its first repeat's recipe
/// moved by `q x delta`.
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
    let ex = expansion(c)?;
    let rl = recipe_leaves(rec);
    if ex.len() != rl.len() || c.bodies.len() != rl.len() {
        return Err(format!(
            "layout v3: the closed items hold {} leaves, the record {}",
            ex.len(),
            rl.len()
        ));
    }
    for (k, ((a, b), body)) in ex.iter().zip(&rl).zip(&c.bodies).enumerate() {
        if a != b || *body != b.0 {
            return Err(format!(
                "layout v3: closed leaf {k} is not the record's: refused"
            ));
        }
    }
    Ok(())
}

/// The closed items of every release macro, by its key, and by the record's shape (its leaf count
/// and a hash of its leaves' bodies; for the verifier's count of shapes more than one record
/// fits). Made once a process, each record checked ([`check`]); a record that fails refuses the
/// release.
pub(crate) struct ClosedLib {
    by_key: HashMap<String, Arc<KcClosed>>,
    by_shape: HashMap<(usize, u128), Vec<Arc<KcClosed>>>,
    pub(crate) records: usize,
    pub(crate) items: usize,
    pub(crate) ms: f64,
}

/// A leaf sequence's shape: its length and a hash of its bodies.
pub(crate) fn shape_of(bodies: &[u128]) -> (usize, u128) {
    let mut h = Fh(0x5a4e, bodies.len() as u64);
    for b in bodies {
        h.u(*b as u64);
        h.u((*b >> 64) as u64);
    }
    (bodies.len(), h.fin())
}

impl ClosedLib {
    /// The closed items of the release macro of key `key`.
    pub(crate) fn of_key(&self, key: &str) -> Option<&Arc<KcClosed>> {
        self.by_key.get(key)
    }

    /// The records whose leaves' bodies may be `bodies` (same shape), in key order.
    pub(crate) fn candidates(&self, bodies: &[u128]) -> &[Arc<KcClosed>] {
        self.by_shape
            .get(&shape_of(bodies))
            .map_or(&[], Vec::as_slice)
    }
}

/// The release macros' closed items ([`ClosedLib`]); `None` with no release macros.
pub(crate) fn closed_lib() -> Result<Option<&'static ClosedLib>, String> {
    static LIB: OnceLock<Result<Option<ClosedLib>, String>> = OnceLock::new();
    LIB.get_or_init(|| {
        #[cfg(feature = "canon-tiers")]
        if let Some((_, recs, _)) = super::super::verify::release_macros()? {
            return lib_of(recs.iter().map(|(k, r)| (k.as_str(), r))).map(Some);
        }
        Ok(None)
    })
    .as_ref()
    .map(Option::as_ref)
    .map_err(Clone::clone)
}

fn lib_of<'a>(
    recs: impl Iterator<Item = (&'a str, &'a Arc<GroupRec>)>,
) -> Result<ClosedLib, String> {
    let t = Instant::now();
    let mut list: Vec<(&str, &Arc<GroupRec>)> = recs.collect();
    list.sort_by(|a, b| a.0.cmp(b.0));
    let made: Vec<(String, Arc<KcClosed>)> = list
        .par_iter()
        .map(|(k, r)| {
            let c = close(r, PMAX).map_err(|e| format!("macro {k}: {e}"))?;
            check(r, &c).map_err(|e| format!("macro {k}: {e}"))?;
            Ok((k.to_string(), Arc::new(c)))
        })
        .collect::<Result<_, String>>()
        .map_err(|e| format!("design B release macros: {e}"))?;
    let items = made.iter().map(|m| m.1.items.len()).sum();
    let records = made.len();
    let mut by_shape: HashMap<(usize, u128), Vec<Arc<KcClosed>>> = HashMap::new();
    for (_, c) in &made {
        by_shape
            .entry(shape_of(&c.bodies))
            .or_default()
            .push(Arc::clone(c));
    }
    Ok(ClosedLib {
        by_key: made.into_iter().collect(),
        by_shape,
        records,
        items,
        ms: t.elapsed().as_secs_f64() * 1e3,
    })
}

/// Per group of the closed program (plan order): a K or C group's key without the release
/// prologue's digest ([`WhirBlockPlan::s2_group_key`]); `None` for every other group. The prover
/// completes it with its program's prologue digest ([`full_keys`]).
pub(crate) fn kc_keys(plan: &WhirBlockPlan) -> Result<Vec<Option<String>>, String> {
    let groups = plan.s2_groups_of(PartsOf::Closed)?;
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

/// Per group: the closed items of its release macro (`keys[g]`, a K / C group's full key), if
/// any.
pub(crate) fn closed_of(keys: &[Option<String>]) -> Result<Vec<Option<Arc<KcClosed>>>, String> {
    let Some(lib) = closed_lib()? else {
        return Ok(vec![None; keys.len()]);
    };
    Ok(keys
        .iter()
        .map(|k| k.as_deref().and_then(|k| lib.of_key(k).cloned()))
        .collect())
}

/// The full keys of [`kc_keys`] under the release prologue digest `rel` ([`super::release_rel`]).
pub(crate) fn full_keys(keys: &[Option<String>], rel: u128) -> Vec<Option<String>> {
    keys.iter()
        .map(|k| k.as_ref().map(|k| format!("{k}|rel{rel:x}")))
        .collect()
}

/// Per group of the closed program: whether it is a K or C group.
pub(crate) fn kc_groups(plan: &WhirBlockPlan) -> Result<Vec<bool>, String> {
    let groups = plan.s2_groups_of(PartsOf::Closed)?;
    Ok(plan
        .group_classes_of(&groups)
        .iter()
        .map(|c| matches!(c, 'K' | 'C'))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A record of `reps` repeats of [A(own o), B(own o + 1, carried 2, val 7)] (own moving by 5
    /// a repeat), then one leaf with a literal lane, then 3 more repeats at another start.
    fn rec(reps: u32) -> GroupRec {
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
        }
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
        // The library refuses a record whose closed form fails, by name (here: none fails).
        let arc = Arc::new(r);
        let lib = lib_of([("k|rel1", &arc)].into_iter()).expect("lib");
        assert_eq!((lib.records, lib.items), (1, 3));
        assert!(lib.of_key("k|rel1").is_some() && lib.of_key("k").is_none());
        assert_eq!(lib.candidates(&c.bodies).len(), 1);
        assert!(lib.candidates(&c.bodies[1..]).is_empty());
    }
}
