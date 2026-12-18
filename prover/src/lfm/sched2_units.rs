//! Change L3 (level-1 page order version 2), the verifier's side.
//!
//! Every group of the walk is one unit: one item of the outer layout (its row totals, one
//! repeat), its rows inside in the layout of its record's body runs (maximal runs of one
//! template, words aside: the same on every instance of a release macro). The front's and the
//! tail's leaves are paged as before, their affine runs cut at the unit edges.
//!
//! A unit's columns at a point are LINEAR in its interface (its first address, B3L / B2L rows,
//! the front's end, its label, its carried and answer cells, its literal lanes), because each
//! word of each leaf is one recipe of the record ([`Rc`]) resolved at the interface. So the inner
//! sum of a unit piece is computed once per (record, piece, point) as a constant and one
//! coefficient per (interface word, column) ([`InnerSums`]), and each instance costs one dot
//! product. Exactness: every recipe's integer value lies in `[0, 2^64)` (checked per record and
//! per instance), so the field value of each word is the integer one, as the flat evaluator's.

use super::super::{
    Item, Page, PieceSums, UNIT_BIT, body_runs, fe_i64, layout_items_chip, piece_sums,
};
use super::*;

/// Interface word indices: first address, B3L rows, B2L rows, front end, label; then the
/// carried cells, the answer cells.
const V_F: usize = 0;
const V_B3: usize = 1;
const V_B2: usize = 2;
const V_FRONT: usize = 3;
const V_LABEL: usize = 4;
const V0: usize = 5;

/// One record's inner structure (per process, per record).
pub(crate) struct Prep {
    /// Body runs: (template, leaves, recipe runs `r0..r1`).
    bruns: Vec<(u128, u32, u32, u32)>,
    /// Per recipe run: its first leaf inside its body run, its first literal lane, lanes a leaf.
    rinfo: Vec<(u32, usize, u32)>,
    pub(crate) rows: [u64; NUM_CHIPS],
    /// Per chip: the body runs' pages, offsets inside the unit.
    pages: Vec<Vec<Page>>,
    n_carried: usize,
    n_answers: usize,
    n_slots: usize,
    /// The largest payload of each base-relative recipe (`Own`, `B3`, `B2`, `FrontEnd`).
    max_own: u64,
    max_b3: u64,
    max_b2: u64,
    max_front: u64,
    pub(crate) leaves: usize,
}

/// A recipe's payload range over a run of `count` repeats, or `None` when it leaves `[0, 2^64)`
/// (`rc_moved` would wrap). `(lo, hi)` in the integers.
fn payload_range(x: u64, d: i64, count: u32) -> Option<(u64, u64)> {
    let last = i128::from(count.max(1) - 1);
    let (a, b) = (i128::from(x), i128::from(x) + i128::from(d) * last);
    let (lo, hi) = (a.min(b), a.max(b));
    let word = 0..=i128::from(u64::MAX);
    (word.contains(&lo) && word.contains(&hi)).then_some((lo as u64, hi as u64))
}

impl Prep {
    /// `rec`'s structure under the ROM `rom`: every template held, its word count the run's.
    pub(crate) fn of(rec: &GroupRec, rom: &HashMap<u128, Arc<Body>>) -> Result<Self, String> {
        let br = body_runs(
            rec.runs
                .iter()
                .flat_map(|r| std::iter::repeat_n(r.body, r.count as usize)),
        );
        let mut bruns = Vec::with_capacity(br.len());
        let mut rinfo = Vec::with_capacity(rec.runs.len());
        let mut ri = 0usize;
        let mut slot = 0usize;
        let (mut n_carried, mut n_answers) = (0usize, 0usize);
        let (mut max_own, mut max_b3, mut max_b2, mut max_front) = (0u64, 0u64, 0u64, 0u64);
        let mut rows = [0u64; NUM_CHIPS];
        let mut leaves = 0usize;
        for &(body, n) in &br {
            let b = rom
                .get(&body)
                .ok_or_else(|| format!("a unit's template {body:032x} is not in the ROM"))?;
            let r0 = ri as u32;
            let mut at = 0u32;
            while at < n {
                let run = rec.runs.get(ri).ok_or("a unit's body runs past its runs")?;
                if run.body != body || run.base.len() != b.n_words as usize {
                    return Err(format!(
                        "a unit's run of {body:032x} has {} words; its template {}",
                        run.base.len(),
                        b.n_words
                    ));
                }
                let spl = run.base.iter().filter(|x| matches!(x, Rc::Slot(_))).count() as u32;
                rinfo.push((at, slot, spl));
                slot += spl as usize * run.count as usize;
                for (x, &d) in run.base.iter().zip(&run.stride) {
                    let range = |p: u64| {
                        payload_range(p, d, run.count)
                            .ok_or_else(|| "a unit's recipe leaves [0, 2^64)".to_string())
                    };
                    match *x {
                        Rc::Own(o) => max_own = max_own.max(range(o)?.1),
                        Rc::B3(o) => max_b3 = max_b3.max(range(o)?.1),
                        Rc::B2(o) => max_b2 = max_b2.max(range(o)?.1),
                        Rc::FrontEnd(o) => max_front = max_front.max(range(o)?.1),
                        Rc::Val(v) => {
                            range(v)?;
                        }
                        Rc::Carried(i) | Rc::Answer(i) => {
                            let (_, hi) = range(u64::from(i))?;
                            if hi > u64::from(u32::MAX) {
                                return Err("a unit reads an argument past 2^32".into());
                            }
                            let n = hi as usize + 1;
                            if matches!(x, Rc::Carried(_)) {
                                n_carried = n_carried.max(n);
                            } else {
                                n_answers = n_answers.max(n);
                            }
                        }
                        Rc::Aff(..) | Rc::Slot(_) => {}
                    }
                }
                at += run.count;
                ri += 1;
            }
            if at != n {
                return Err("a unit's runs straddle a body run".into());
            }
            for c in 0..NUM_CHIPS {
                rows[c] += u64::from(b.rows[c]) * u64::from(n);
            }
            leaves += n as usize;
            bruns.push((body, n, r0, ri as u32));
        }
        if ri != rec.runs.len() {
            return Err("a unit's runs past its body runs".into());
        }
        let items: Vec<Item> = bruns
            .iter()
            .enumerate()
            .map(|(i, &(body, n, _, _))| {
                let b = &rom[&body];
                let mut r = [0u64; NUM_CHIPS];
                for c in 0..NUM_CHIPS {
                    r[c] = u64::from(b.rows[c]);
                }
                Item {
                    rows: r,
                    count: n,
                    e: i as u32,
                }
            })
            .collect();
        let pages = (0..NUM_CHIPS)
            .map(|c| layout_items_chip(&items, c))
            .collect();
        Ok(Prep {
            bruns,
            rinfo,
            rows,
            pages,
            n_carried,
            n_answers,
            n_slots: slot,
            max_own,
            max_b3,
            max_b2,
            max_front,
            leaves,
        })
    }
}

/// One instance's interface in the field, checked against its record's structure (every word
/// it resolves lies in `[0, 2^64)`, every argument and literal lane it reads exists).
pub(crate) struct Iface {
    fixed: Vec<FE>,
    slots: Vec<FE>,
}

impl Iface {
    pub(crate) fn of(g: &GroupPart, p: &Prep, front_end: u64) -> Result<Self, String> {
        let fits = |base: u64, max: u64| base.checked_add(max).is_some();
        if !fits(g.f, p.max_own) || !fits(g.b3, p.max_b3) || !fits(g.b2, p.max_b2) {
            return Err("a unit's words leave [0, 2^64)".into());
        }
        if front_end < p.max_front {
            return Err("a unit reads before the front's start".into());
        }
        if g.args.carried.len() < p.n_carried || g.args.answers.len() < p.n_answers {
            return Err("a unit reads an argument cell past its arguments".into());
        }
        let slots = g.slots();
        if slots.len() != p.n_slots {
            return Err(format!(
                "a unit takes {} literal lanes and holds {}",
                p.n_slots,
                slots.len()
            ));
        }
        let mut fixed = vec![
            FE::from(g.f),
            FE::from(g.b3),
            FE::from(g.b2),
            FE::from(front_end),
            FE::from(g.args.label),
        ];
        fixed.extend(g.args.carried[..p.n_carried].iter().map(|&x| FE::from(x)));
        fixed.extend(g.args.answers[..p.n_answers].iter().map(|&x| FE::from(x)));
        Ok(Iface {
            fixed,
            slots: slots.iter().map(|&x| FE::from(x)).collect(),
        })
    }
}

/// A unit piece's columns at a point, linear in the interface: `s0[col]`, the base words'
/// coefficients per (word, column), and groups: one word's per-leaf terms (argument cells,
/// literal lanes) summed once per instance and spread to the word's columns.
pub(crate) struct InnerSums {
    s0: Vec<FEE>,
    fixed: Vec<(u32, u32, FEE)>,
    groups: Vec<Group>,
}

/// One word of one body piece: `Σ iface·k` over its terms, times `s` into each column.
struct Group {
    args: Vec<(u32, FEE)>,
    lanes: Vec<(u32, FEE)>,
    cols: Vec<(u32, FEE)>,
}

impl InnerSums {
    /// The instance's columns times `top`, added to `out`.
    pub(crate) fn add_to(&self, iface: &Iface, top: &FEE, out: &mut [FEE]) {
        let mut v = self.s0.clone();
        for &(w, col, ref k) in &self.fixed {
            v[col as usize] += &iface.fixed[w as usize] * k;
        }
        for g in &self.groups {
            let mut x = FEE::zero();
            for &(a, ref k) in &g.args {
                x += &iface.fixed[a as usize] * k;
            }
            for &(l, ref k) in &g.lanes {
                x += &iface.slots[l as usize] * k;
            }
            for &(col, ref s) in &g.cols {
                v[col as usize] += s * &x;
            }
        }
        for (o, x) in out.iter_mut().zip(v) {
            *o += top * &x;
        }
    }
}

/// `eq(mid, x)`: `mid[0]` the highest bit of `x` (`eq_evals`' order).
fn eq_at(mid: &[FEE], x: u64) -> FEE {
    let k = mid.len();
    let mut e = FEE::one();
    for (i, m) in mid.iter().enumerate() {
        e = if (x >> (k - 1 - i)) & 1 == 1 {
            &e * m
        } else {
            &e * &(&FEE::one() - m)
        };
    }
    e
}

/// `(Σ eq(mid, x), Σ x·eq(mid, x))` over `x` in `[a, b)`, by aligned blocks (a block's free low
/// bits sum to 1, and their `x` part to `Σ 2^j·mid_j`).
fn range_sums(mid: &[FEE], a: u64, b: u64) -> (FEE, FEE) {
    let k = mid.len();
    let (mut e0, mut e1) = (FEE::zero(), FEE::zero());
    let mut x = a;
    while x < b {
        let mut s = if x == 0 {
            k
        } else {
            x.trailing_zeros() as usize
        }
        .min(k);
        while s > 0 && x + (1u64 << s) > b {
            s -= 1;
        }
        let hi = eq_at(&mid[..k - s], x >> s);
        let mut low = FEE::zero();
        for j in 0..s {
            // mid[k - s + j] is bit s - 1 - j of the block's low part.
            low += &FE::from(1u64 << (s - 1 - j)) * &mid[k - s + j];
        }
        e1 += &hi * &(FEE::from(x) + low);
        e0 += hi;
        x += 1u64 << s;
    }
    (e0, e1)
}

/// The inner pages of `p`'s piece `(start, d)` of chip `c`, each with its place in the piece (a
/// piece that is a part of one inner page, a page halved at a table edge, takes that part).
fn subs_of(p: &Prep, c: usize, start: u64, d: usize) -> Result<Vec<(Page, u64)>, String> {
    let pages = &p.pages[c];
    let end = start + (1u64 << d);
    let size = |q: &Page| 1u64 << (q.k + q.d);
    let mut subs: Vec<(Page, u64)> = Vec::new();
    let mut i = pages.partition_point(|q| q.offset + size(q) <= start);
    while i < pages.len() && pages[i].offset < end {
        let mut q = pages[i];
        i += 1;
        if q.offset >= start && q.offset + size(&q) <= end {
            let pos = (q.offset - start) >> (q.k + q.d);
            subs.push((q, pos));
        } else if q.offset <= start && q.offset + size(&q) >= end {
            while size(&q) > end - start {
                let half = size(&q) / 2;
                let upper = start >= q.offset + half;
                if q.k > 0 {
                    q.k -= 1;
                    if upper {
                        q.q0 += 1 << q.k;
                    }
                } else {
                    q.d -= 1;
                    if upper {
                        q.start += 1 << q.d;
                    }
                }
                if upper {
                    q.offset += half;
                }
            }
            if q.offset != start {
                return Err("a unit piece is not aligned to its inner pages".into());
            }
            subs.push((q, 0));
        } else {
            return Err("a unit piece cuts an inner page".into());
        }
    }
    Ok(subs)
}

/// One word's sum over a chunk's leaves, before the piece's `s`: a constant, the base words'
/// coefficients, the argument cells' and literal lanes' terms.
struct Lin {
    c0: FEE,
    base: [FEE; V0],
    args: Vec<(u32, FEE)>,
    lanes: Vec<(u32, FEE)>,
}

/// One chunk's share of a key's [`InnerSums`]: the constant, the base words' coefficients
/// (dense, `var·width + col`), the groups.
struct Part {
    s0: Vec<FEE>,
    base: Vec<FEE>,
    groups: Vec<Group>,
}

/// `eq(mid, x)·scale` for every `x` (`eq_evals`' order).
fn eq_table(mid: &[FEE], scale: &FEE) -> Vec<FEE> {
    let mut t = vec![scale.clone()];
    for m in mid {
        let one_m = &FEE::one() - m;
        t = t.iter().flat_map(|e| [e * &one_m, e * m]).collect();
    }
    t
}

/// The share of the inner sum of a unit piece of size `2^d` that the inner pages `subs` hold,
/// every one of them of the body piece `ps` (its sums at `r`'s last coordinates), at the table
/// point `r` (the piece's low coordinates are `r`'s last `d`). Every leaf's word is summed per
/// WORD with base-field weights; the piece's `s` multiplies once per (word, column) at the end.
fn accumulate(
    rec: &GroupRec,
    p: &Prep,
    subs: &[(Page, u64)],
    ps: &PieceSums,
    r: &[FEE],
    d: usize,
    width: usize,
) -> Part {
    let rl = &r[r.len() - d..];
    // The piece's words, each with its columns' range in `ps.pairs` (sorted by word).
    let mut words: Vec<(usize, usize, usize)> = Vec::new();
    for (i, &(w, _, _)) in ps.pairs.iter().enumerate() {
        match words.last_mut() {
            Some(x) if x.0 == w as usize => x.2 = i + 1,
            _ => words.push((w as usize, i, i + 1)),
        }
    }
    let mut lins: Vec<Lin> = words
        .iter()
        .map(|_| Lin {
            c0: FEE::zero(),
            base: core::array::from_fn(|_| FEE::zero()),
            args: Vec::new(),
            lanes: Vec::new(),
        })
        .collect();
    let mut a_top = FEE::zero();
    for &(q, pos) in subs {
        let (dd, kk) = (q.d as usize, q.k as usize);
        let s_ = dd + kk;
        let topf = if s_ == d {
            FEE::one()
        } else {
            eq_at(&rl[..d - s_], pos)
        };
        a_top += topf.clone();
        let (_, _, r0, r1) = p.bruns[q.e as usize];
        let mid = &rl[d - dd - kk..d - dd];
        // Σ x·eq(mid, x) over the whole block.
        let full1 = {
            let mut low = FEE::zero();
            for (j, m) in mid.iter().enumerate() {
                low += &FE::from(1u64 << (kk - 1 - j)) * m;
            }
            low
        };
        let mut eqt: Option<Vec<FEE>> = None;
        let (b0, b1) = (q.q0, q.q0 + (1u32 << kk));
        let rs = &rec.runs[r0 as usize..r1 as usize];
        let ri = &p.rinfo[r0 as usize..r1 as usize];
        let j0 = ri.partition_point(|x| x.0 <= b0).saturating_sub(1);
        for (run, &(at, slot0, spl)) in rs[j0..].iter().zip(&ri[j0..]) {
            if at >= b1 {
                break;
            }
            let (a, b) = (at.max(b0), (at + run.count).min(b1));
            if a >= b {
                continue;
            }
            let (e0, e1) = if a == b0 && b == b1 {
                (FEE::one(), full1.clone())
            } else {
                range_sums(mid, u64::from(a - b0), u64::from(b - b0))
            };
            // t = x + b0 - at: Σ t·eq = e1 + (b0 - at)·e0.
            let t1 = &e1 + &(&fe_i64(i64::from(b0) - i64::from(at)) * &e0);
            let e0 = &topf * &e0;
            let t1 = &topf * &t1;
            let ranks: Vec<u32> = if spl > 0 {
                let mut rank = 0u32;
                run.base
                    .iter()
                    .map(|x| {
                        let r = rank;
                        if matches!(x, Rc::Slot(_)) {
                            rank += 1;
                        }
                        r
                    })
                    .collect()
            } else {
                Vec::new()
            };
            for (&(w, _, _), l) in words.iter().zip(lins.iter_mut()) {
                let (x, dw) = (run.base[w], run.stride[w]);
                let lin = |p: u64| &(&FE::from(p) * &e0) + &(&fe_i64(dw) * &t1);
                match x {
                    Rc::Own(o) => {
                        l.base[V_F] += e0.clone();
                        l.c0 += lin(o);
                    }
                    Rc::B3(o) => {
                        l.base[V_B3] += e0.clone();
                        l.c0 += lin(o);
                    }
                    Rc::B2(o) => {
                        l.base[V_B2] += e0.clone();
                        l.c0 += lin(o);
                    }
                    Rc::Val(v) => l.c0 += lin(v),
                    Rc::FrontEnd(o) => {
                        l.base[V_FRONT] += e0.clone();
                        l.c0 = &l.c0 - &lin(o);
                    }
                    Rc::Aff(base, slope) => {
                        l.c0 += &FE::from(base) * &e0;
                        l.base[V_LABEL] += &FE::from(slope) * &e0;
                    }
                    Rc::Carried(ix) | Rc::Answer(ix) => {
                        let off = if matches!(x, Rc::Carried(_)) {
                            V0
                        } else {
                            V0 + p.n_carried
                        };
                        if dw == 0 {
                            l.args.push(((off + ix as usize) as u32, e0.clone()));
                        } else {
                            let t = eqt.get_or_insert_with(|| eq_table(mid, &topf));
                            for qq in a..b {
                                let tq = i128::from(qq - at);
                                let idx = (i128::from(ix) + i128::from(dw) * tq) as usize;
                                l.args
                                    .push(((off + idx) as u32, t[(qq - b0) as usize].clone()));
                            }
                        }
                    }
                    Rc::Slot(_) => {
                        let t = eqt.get_or_insert_with(|| eq_table(mid, &topf));
                        for qq in a..b {
                            let lane =
                                slot0 + (qq - at) as usize * spl as usize + ranks[w] as usize;
                            l.lanes.push((lane as u32, t[(qq - b0) as usize].clone()));
                        }
                    }
                }
            }
        }
    }
    // Times the piece's `s`, once per (word, column).
    let zero = FEE::zero();
    let mut part = Part {
        s0: ps.s0.iter().map(|s| s * &a_top).collect(),
        base: vec![FEE::zero(); V0 * width],
        groups: Vec::new(),
    };
    for (&(_, lo, hi), mut l) in words.iter().zip(lins) {
        let pairs = &ps.pairs[lo..hi];
        for &(_, col, ref s) in pairs {
            let col = col as usize;
            if l.c0 != zero {
                part.s0[col] += s * &l.c0;
            }
            for (v, k) in l.base.iter().enumerate() {
                if *k != zero {
                    part.base[v * width + col] += s * k;
                }
            }
        }
        if !l.args.is_empty() || !l.lanes.is_empty() {
            l.args.sort_unstable_by_key(|x| x.0);
            let mut args: Vec<(u32, FEE)> = Vec::with_capacity(l.args.len());
            for (v, k) in l.args {
                match args.last_mut() {
                    Some(x) if x.0 == v => x.1 += k,
                    _ => args.push((v, k)),
                }
            }
            part.groups.push(Group {
                args,
                lanes: l.lanes,
                cols: pairs
                    .iter()
                    .map(|&(_, col, ref s)| (col, s.clone()))
                    .collect(),
            });
        }
    }
    part
}

/// Level 1's schedule in version 2: the front's and the tail's entries (affine runs, leaf
/// indices of the whole program) and the units (the groups), as items in program order.
pub(crate) struct V2 {
    /// Per unit: its record.
    pub(crate) recs: Vec<Arc<GroupRec>>,
    pub(crate) entries: Vec<Entry>,
    pub(crate) items: Vec<Item>,
    /// Per unit: its record's structure (shared by the instances of one record).
    pub(crate) preps: Vec<Arc<Prep>>,
    pub(crate) ifaces: Vec<Iface>,
    pub(crate) leaves: usize,
    /// The walk itself (the premises' entries are made from it, beside the upper levels).
    pub(crate) parts: Option<WalkParts>,
}

impl V2 {
    /// The walk's entries ([`super::entries_of_parts`]: merged per part), for the checks that
    /// still read them (the memory premises, B3L).
    pub(crate) fn walk_entries(&self, workers: usize) -> Result<Vec<Entry>, String> {
        let parts = self.parts.as_ref().ok_or("the units hold no walk")?;
        super::entries_of_parts(parts, workers).map(|x| x.0)
    }

    /// Level 1's rows by chip over the units and the front's and tail's entries (checked).
    pub(crate) fn totals(&self) -> Result<[usize; NUM_CHIPS], String> {
        let mut t = [0usize; NUM_CHIPS];
        for it in &self.items {
            for c in 0..NUM_CHIPS {
                t[c] = usize::try_from(it.rows[c])
                    .ok()
                    .and_then(|r| r.checked_mul(it.count as usize))
                    .and_then(|r| t[c].checked_add(r))
                    .ok_or("design B verify: level 1's rows overflow")?;
            }
        }
        Ok(t)
    }
}

/// The leaves of a walk: the front's, every group's, the tail's.
pub(crate) fn leaves_of(parts: &WalkParts) -> usize {
    parts.front.len() + parts.groups.iter().map(|g| g.rec.leaves()).sum::<usize>() + parts.tail.len()
}

/// Every template a walk uses (each record's once).
pub(crate) fn bodies_of(parts: &WalkParts, mut f: impl FnMut(u128)) {
    for h in parts.front.bodies.iter().chain(&parts.tail.bodies) {
        f(*h);
    }
    let mut seen: std::collections::HashSet<usize> = std::collections::HashSet::new();
    for g in &parts.groups {
        if seen.insert(Arc::as_ptr(&g.rec) as usize) {
            for r in &g.rec.runs {
                f(r.body);
            }
        }
    }
}

/// The front's or the tail's leaves as entries (affine runs), from leaf `first` of the program.
fn flat_entries(f: &Flat, first: usize) -> Vec<Entry> {
    let per: Vec<(u128, &[u64])> = (0..f.len()).map(|k| (f.bodies[k], f.words_of(k))).collect();
    let mut es = super::super::affine_runs(&per, |p| p.0, |p| p.1);
    for e in &mut es {
        e.first_seg += first;
    }
    es
}

/// Each release macro's structure across blocks, by its record's address, the record held
/// beside it (so the address is never another record's while the entry lives).
pub(crate) type PrepCache = Mutex<HashMap<usize, (Arc<GroupRec>, Arc<Prep>)>>;

/// [`V2`] of a walk: no group's leaves expanded. `cache` holds the structure of each record a
/// group took from the release macros (a captured group: its record is the memo's, shared by
/// every instance); an emitted group's record is its own and is not cached.
pub(crate) fn v2_of(
    parts: &WalkParts,
    rom: &HashMap<u128, Arc<Body>>,
    cache: &PrepCache,
) -> Result<V2, String> {
    let preps: Vec<Arc<Prep>> = parts
        .groups
        .par_iter()
        .map(|g| {
            let id = Arc::as_ptr(&g.rec) as usize;
            if g.cap.is_some()
                && let Some((rec, p)) = cache.lock().unwrap().get(&id)
                && Arc::ptr_eq(rec, &g.rec)
            {
                return Ok(Arc::clone(p));
            }
            let p = Arc::new(Prep::of(&g.rec, rom)?);
            Ok(p)
        })
        .collect::<Result<_, String>>()?;
    let ifaces: Vec<Iface> = parts
        .groups
        .par_iter()
        .zip(&preps)
        .map(|(g, p)| Iface::of(g, p, parts.front_end))
        .collect::<Result<_, String>>()?;
    let mut entries = flat_entries(&parts.front, 0);
    let mut items: Vec<Item> = Vec::new();
    let item_of = |e: &Entry, i: usize| {
        let b = &rom[&e.body];
        let mut r = [0u64; NUM_CHIPS];
        for c in 0..NUM_CHIPS {
            r[c] = u64::from(b.rows[c]);
        }
        Item {
            rows: r,
            count: e.count,
            e: i as u32,
        }
    };
    for (i, e) in entries.iter().enumerate() {
        if !rom.contains_key(&e.body) {
            return Err(format!(
                "the front's template {:032x} is not in the ROM",
                e.body
            ));
        }
        items.push(item_of(e, i));
    }
    let mut leaves = parts.front.len();
    for (u, p) in preps.iter().enumerate() {
        items.push(Item {
            rows: p.rows,
            count: 1,
            e: UNIT_BIT | u as u32,
        });
        leaves += p.leaves;
    }
    let tail = flat_entries(&parts.tail, leaves);
    for e in tail {
        if !rom.contains_key(&e.body) {
            return Err(format!(
                "the tail's template {:032x} is not in the ROM",
                e.body
            ));
        }
        items.push(item_of(&e, entries.len()));
        entries.push(e);
    }
    leaves += parts.tail.len();
    {
        let mut c = cache.lock().unwrap();
        for (g, p) in parts.groups.iter().zip(&preps) {
            if g.cap.is_some() {
                c.entry(Arc::as_ptr(&g.rec) as usize)
                    .or_insert_with(|| (Arc::clone(&g.rec), Arc::clone(p)));
            }
        }
    }
    Ok(V2 {
        recs: parts.groups.iter().map(|g| Arc::clone(&g.rec)).collect(),
        entries,
        items,
        preps,
        ifaces,
        leaves,
        parts: None,
    })
}

/// The harness's phase clocks of [`eval_v2`] (ns, summed over chips): the flat entries, the
/// keys and body pieces, the inner sums, the instances.
pub(crate) static PHASE_NS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

fn phase(i: usize, t0: Instant) {
    PHASE_NS[i].fetch_add(
        t0.elapsed().as_nanos() as u64,
        std::sync::atomic::Ordering::Relaxed,
    );
}

/// Chip `c`'s columns at `r` over `pages` (placed in one table of `2^r.len()` rows): the
/// entries' pages by the flat evaluator, the units' by their inner sums (each computed once per
/// record and piece, at this point).
pub(crate) fn eval_v2(
    v: &V2,
    rom: &HashMap<u128, Arc<Body>>,
    c: usize,
    pages: &[Page],
    r: &[FEE],
    width: usize,
) -> Result<Vec<FEE>, String> {
    let n = r.len();
    let (unit_pages, entry_pages): (Vec<Page>, Vec<Page>) =
        pages.iter().partition(|p| p.e & UNIT_BIT != 0);
    let t0 = Instant::now();
    let mut out = super::super::eval_chip(c, &v.entries, &entry_pages, rom, r, width);
    phase(0, t0);
    let t0 = Instant::now();
    // The distinct (record, piece) keys and each one's inner pages.
    let mut keys: HashMap<(usize, u32, u8), usize> = HashMap::new();
    let mut key_list: Vec<(usize, u32, u8, usize)> = Vec::new();
    let mut of_page: Vec<usize> = Vec::with_capacity(unit_pages.len());
    for p in &unit_pages {
        let u = (p.e & !UNIT_BIT) as usize;
        let k = (Arc::as_ptr(&v.preps[u]) as usize, p.start, p.d);
        let next = key_list.len();
        let i = *keys.entry(k).or_insert_with(|| {
            key_list.push((k.0, k.1, k.2, u));
            next
        });
        of_page.push(i);
    }
    // Each key's inner pages, grouped by body piece.
    let subs: Vec<Vec<(Page, u64)>> = key_list
        .par_iter()
        .map(|&(_, start, d, u)| {
            let mut ss = subs_of(&v.preps[u], c, u64::from(start), d as usize)?;
            let br = &v.preps[u].bruns;
            ss.sort_by_key(|(q, _)| (br[q.e as usize].0, q.start, q.d));
            Ok(ss)
        })
        .collect::<Result<_, String>>()?;
    // Every body piece's sums at this point, each distinct piece once.
    let mut pk: Vec<(u128, u32, u8)> = key_list
        .iter()
        .zip(&subs)
        .flat_map(|(&(_, _, _, u), ss)| {
            ss.iter()
                .map(move |(q, _)| (v.preps[u].bruns[q.e as usize].0, q.start, q.d))
        })
        .collect();
    pk.sort_unstable();
    pk.dedup();
    let mut dds: Vec<usize> = pk.iter().map(|k| k.2 as usize).collect();
    dds.sort_unstable();
    dds.dedup();
    let eqd: HashMap<usize, Vec<FEE>> = dds
        .par_iter()
        .map(|&dd| (dd, multilinear::eq::eq_evals(&r[n - dd..])))
        .collect();
    let ps: HashMap<(u128, u32, u8), PieceSums> = pk
        .par_iter()
        .map(|&(body, st, dd)| {
            (
                (body, st, dd),
                piece_sums(
                    &rom[&body],
                    c,
                    st as usize,
                    dd as usize,
                    &eqd[&(dd as usize)],
                ),
            )
        })
        .collect();
    phase(1, t0);
    let t0 = Instant::now();
    // The keys' inner sums: every (key, body piece, chunk of its inner pages) in parallel,
    // then per key.
    let mut work: Vec<(usize, (u128, u32, u8), &[(Page, u64)])> = Vec::new();
    for (i, ss) in subs.iter().enumerate() {
        let br = &v.preps[key_list[i].3].bruns;
        let key_of = |q: &Page| (br[q.e as usize].0, q.start, q.d);
        let mut lo = 0;
        while lo < ss.len() {
            let k = key_of(&ss[lo].0);
            let mut hi = lo + 1;
            while hi < ss.len() && key_of(&ss[hi].0) == k {
                hi += 1;
            }
            for ch in ss[lo..hi].chunks(64) {
                work.push((i, k, ch));
            }
            lo = hi;
        }
    }
    let parts: Vec<(usize, Part)> = work
        .par_iter()
        .map(|&(i, k, ch)| {
            let (_, _, d, u) = key_list[i];
            (
                i,
                accumulate(&v.recs[u], &v.preps[u], ch, &ps[&k], r, d as usize, width),
            )
        })
        .collect();
    let mut per_key: Vec<Part> = (0..key_list.len())
        .map(|_| Part {
            s0: vec![FEE::zero(); width],
            base: vec![FEE::zero(); V0 * width],
            groups: Vec::new(),
        })
        .collect();
    for (i, a) in parts {
        let x = &mut per_key[i];
        for (o, y) in x.s0.iter_mut().zip(a.s0) {
            *o += y;
        }
        for (o, y) in x.base.iter_mut().zip(a.base) {
            *o += y;
        }
        x.groups.extend(a.groups);
    }
    let sums: Vec<InnerSums> = per_key
        .into_iter()
        .map(|a| InnerSums {
            s0: a.s0,
            fixed: a
                .base
                .into_iter()
                .enumerate()
                .filter(|(_, k)| *k != FEE::zero())
                .map(|(i, k)| ((i / width) as u32, (i % width) as u32, k))
                .collect(),
            groups: a.groups,
        })
        .collect();
    phase(2, t0);
    let t0 = Instant::now();
    let part = unit_pages
        .par_iter()
        .zip(&of_page)
        .fold(
            || vec![FEE::zero(); width],
            |mut acc, (p, &i)| {
                let u = (p.e & !UNIT_BIT) as usize;
                let d = p.d as usize;
                let top = eq_at(&r[..n - d], p.offset >> d);
                sums[i].add_to(&v.ifaces[u], &top, &mut acc);
                acc
            },
        )
        .reduce(
            || vec![FEE::zero(); width],
            |mut x, y| {
                for (a, b) in x.iter_mut().zip(y) {
                    *a += b;
                }
                x
            },
        );
    for (o, x) in out.iter_mut().zip(part) {
        *o += x;
    }
    phase(3, t0);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Change L3's verifier half on real statements (box CPU, `#[ignore]`): per one-card job of
    /// `L3_JOBS` (block, ELF, proof), the walk (`L3_ROM`, `L3_MACROS` optional), then per paged
    /// chip at a random point: version 1 (merge, layout, flat evaluation) and version 2 (units,
    /// layout, unit evaluation) timed; version 2 against the reference (every leaf expanded,
    /// placed by the PROVER's order [`page_order_v2`] with units from the full program's census
    /// marks, the MLE summed row by row): EQUAL or DIFFER per chip; the marks' units against
    /// the walk's.
    #[test]
    #[ignore]
    fn l3_eval() {
        use super::super::super::tests::{load_rom, read_jobs_from, statement_and_map};
        use super::super::super::{
            NONE, compiler::chip, layout, leaf_cut, log2_ceil, page_order_v2, random_point,
            unit_ranges,
        };
        let jobs = read_jobs_from(&std::env::var("L3_JOBS").expect("L3_JOBS"));
        let workers: usize = std::env::var("L3_WORKERS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(12);
        let with_ref = !std::env::var("L3_REF").is_ok_and(|v| v == "0");
        let mask = mult_mask();
        let loaded = load_rom(&std::env::var("L3_ROM").expect("L3_ROM")).expect("the ROM");
        let romv: HashMap<u128, Arc<Body>> = loaded
            .iter()
            .filter_map(|(h, b)| b.as_ref().map(|b| (*h, Arc::clone(b))))
            .collect();
        let rom: Rom = Mutex::new(loaded);
        let dmap: DMap = Mutex::new(IdMap::default());
        let mut held = HashMap::new();
        let macros = std::env::var("L3_MACROS").ok().map(|path| {
            let m = parse_macros(&std::fs::read(&path).expect("the macro file")).expect("macros");
            println!("L3 MACROS {} from {path}", m.recs.len());
            m
        });
        if let Some(m) = &macros {
            for (k, r) in &m.recs {
                held.insert(k.clone(), MemoState::Confirmed(r.clone()));
            }
        }
        let memo: Memo = Mutex::new(held);
        let scratch = Mutex::new(Vec::new());
        let cache: PrepCache = Mutex::new(HashMap::new());
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        let (mut eq_n, mut diff_n, mut unit_bad) = (0usize, 0usize, 0usize);
        for (block, elf_path, proof) in &jobs {
            let elf = std::fs::read(elf_path).expect("elf");
            let table: &'static ShapeTable = Box::leak(Box::new(
                ShapeTable::from_release(&elf).expect("shape table"),
            ));
            let (stm, map) = statement_and_map(std::path::Path::new(proof));
            if map.is_some() {
                println!("L3 {block}: a range file, skipped");
                continue;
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
                capture: macros.is_some(),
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
            pool.install(|| {
                let mut st = Stats::default();
                // Twice: the second pass is the warm one (the records' structures cached).
                let mut last = None;
                for pass in 0..2 {
                    let t = Instant::now();
                    let parts =
                        walk_parts(&ctx, &plan, PartsOf::Closed, workers, &mut st).expect("walk");
                    let walk_ms = t.elapsed().as_secs_f64() * 1e3;
                    // Version 1: the merge, the layout, the flat evaluation.
                    let t = Instant::now();
                    let (entries, _, _) = entries_of_parts(&parts, workers).expect("entries");
                    let merge_ms = t.elapsed().as_secs_f64() * 1e3;
                    let t = Instant::now();
                    let pages1 = layout(&entries, &romv);
                    let lay1_ms = t.elapsed().as_secs_f64() * 1e3;
                    // Version 2: units, the layout, the unit evaluation.
                    let t = Instant::now();
                    let v = v2_of(&parts, &romv, &cache).expect("v2");
                    let units_ms = t.elapsed().as_secs_f64() * 1e3;
                    let t = Instant::now();
                    let pages2: Vec<Vec<Page>> = (0..NUM_CHIPS)
                        .into_par_iter()
                        .map(|c| layout_items_chip(&v.items, c))
                        .collect();
                    let lay2_ms = t.elapsed().as_secs_f64() * 1e3;
                    let chips: Vec<usize> = (0..NUM_CHIPS)
                        .filter(|&c| c != chip::B3L && pages2[c].iter().any(|_| true))
                        .collect();
                    let rows: Vec<u64> = (0..NUM_CHIPS)
                        .map(|c| v.items.iter().map(|i| i.rows[c] * u64::from(i.count)).sum())
                        .collect();
                    let points: Vec<Vec<FEE>> = (0..NUM_CHIPS)
                        .map(|c| {
                            random_point(log2_ceil(rows[c] as usize), *block ^ (c as u64) << 40)
                        })
                        .collect();
                    let t = Instant::now();
                    let e1: Vec<Vec<FEE>> = chips
                        .par_iter()
                        .map(|&c| {
                            super::super::super::eval_chip(
                                c,
                                &entries,
                                &pages1[c],
                                &romv,
                                &points[c],
                                mask[c].len(),
                            )
                        })
                        .collect();
                    let ev1_ms = t.elapsed().as_secs_f64() * 1e3;
                    let t = Instant::now();
                    let e2: Vec<Vec<FEE>> = chips
                        .par_iter()
                        .map(|&c| eval_v2(&v, &romv, c, &pages2[c], &points[c], mask[c].len()))
                        .collect::<Result<_, String>>()
                        .expect("eval v2");
                    let ev2_ms = t.elapsed().as_secs_f64() * 1e3;
                    let ph: Vec<f64> = PHASE_NS
                        .iter()
                        .map(|a| a.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e6)
                        .collect();
                    println!(
                        "L3 {block} pass {pass}: eval v2 phases (ms summed over chips): flat {:.1} \
                         pieces {:.1} inner {:.1} instances {:.1}",
                        ph[0], ph[1], ph[2], ph[3]
                    );
                    let n_unit_pages: usize = chips
                        .iter()
                        .map(|&c| pages2[c].iter().filter(|p| p.e & UNIT_BIT != 0).count())
                        .sum();
                    let shared: usize = {
                        let mut ids: Vec<usize> =
                            v.preps.iter().map(|p| Arc::as_ptr(p) as usize).collect();
                        ids.sort_unstable();
                        ids.dedup();
                        ids.len()
                    };
                    println!(
                        "L3 {block} pass {pass}: walk {walk_ms:.0} ms | v1 merge {merge_ms:.1} \
                         layout {lay1_ms:.1} eval {ev1_ms:.1} = {:.1} ms ({} entries, {} pages) | \
                         v2 units {units_ms:.1} layout {lay2_ms:.1} eval {ev2_ms:.1} = {:.1} ms \
                         ({} entries, {} units of {} records, {} unit pages) | {} leaves",
                        merge_ms + lay1_ms + ev1_ms,
                        entries.len(),
                        chips.iter().map(|&c| pages1[c].len()).sum::<usize>(),
                        units_ms + lay2_ms + ev2_ms,
                        v.entries.len(),
                        v.preps.len(),
                        shared,
                        n_unit_pages,
                        v.leaves,
                    );
                    let _ = e1;
                    if pass == 1 {
                        last = Some((parts, v, chips, points, e2));
                    }
                }
                let (parts, v, chips, points, e2) = last.unwrap();
                if !with_ref {
                    return;
                }
                // The reference: every leaf expanded, placed by the prover's order.
                let t = Instant::now();
                let mut st2 = Stats::default();
                let flats = expand_parts(&parts, workers, &mut st2);
                let mut per: Vec<(u128, &[u64])> = Vec::new();
                for f in &flats {
                    for k in 0..f.len() {
                        per.push((f.bodies[k], f.words_of(k)));
                    }
                }
                let seg_rows: Vec<[u32; NUM_CHIPS]> = per.iter().map(|p| romv[&p.0].rows).collect();
                // The units from the full program's census marks (the prover's rule).
                let (instrs, num_addrs, marks) =
                    plan.closed_block_source_marked().expect("the program");
                let (leaves, _) = leaf_cut(&instrs, &marks, num_addrs).expect("leaves");
                let units = unit_ranges(&leaves, &marks).expect("units");
                let mut walk_units = Vec::new();
                let mut at = parts.front.len();
                for p in &v.preps {
                    if p.leaves > 0 {
                        walk_units.push((at, at + p.leaves));
                    }
                    at += p.leaves;
                }
                if units != walk_units || leaves.len() != per.len() {
                    unit_bad += 1;
                    println!(
                        "L3 {block}: UNITS DIFFER: marks {} units over {} leaves, walk {} over {} \
                         (first marks {:?}, walk {:?})",
                        units.len(),
                        leaves.len(),
                        walk_units.len(),
                        per.len(),
                        units.first(),
                        walk_units.first()
                    );
                }
                let order = page_order_v2(&per, |p| p.0, |p| p.1, &seg_rows, &walk_units)
                    .expect("order v2");
                for (ci, &c) in chips.iter().enumerate() {
                    let w = mask[c].len();
                    let mut first: Vec<u32> = Vec::with_capacity(per.len());
                    let mut leaf_of: Vec<u32> = Vec::new();
                    let mut a = 0u32;
                    for (l, r) in seg_rows.iter().enumerate() {
                        first.push(a);
                        a += r[c];
                        leaf_of.extend(std::iter::repeat_n(l as u32, r[c] as usize));
                    }
                    let r = &points[c];
                    let n = r.len();
                    let h = n / 2;
                    let hi = multilinear::eq::eq_evals(&r[..n - h]);
                    let lo = multilinear::eq::eq_evals(&r[n - h..]);
                    let want = order[c]
                        .par_chunks(1 << 12)
                        .enumerate()
                        .fold(
                            || vec![FEE::zero(); w],
                            |mut acc, (ch, rows)| {
                                for (j, &er) in rows.iter().enumerate() {
                                    let i = (ch << 12) + j;
                                    let e = &hi[i >> h] * &lo[i & ((1 << h) - 1)];
                                    let l = leaf_of[er as usize] as usize;
                                    let rr = (er - first[l]) as usize;
                                    let b = &romv[&per[l].0];
                                    let words = per[l].1;
                                    for col in 0..w {
                                        let k = rr * w + col;
                                        let mut x = b.cst[c][k];
                                        if b.word[c][k] != NONE {
                                            x += FE::from(words[b.word[c][k] as usize]);
                                        }
                                        if x != FE::zero() {
                                            acc[col] += &x * &e;
                                        }
                                    }
                                }
                                acc
                            },
                        )
                        .reduce(
                            || vec![FEE::zero(); w],
                            |mut x, y| {
                                for (a, b) in x.iter_mut().zip(y) {
                                    *a += b;
                                }
                                x
                            },
                        );
                    if want == e2[ci] {
                        eq_n += 1;
                    } else {
                        diff_n += 1;
                        let col = want.iter().zip(&e2[ci]).position(|(a, b)| a != b);
                        println!("L3 {block}: chip {c} DIFFER (first column {col:?})");
                    }
                }
                println!(
                    "L3 {block}: reference {} chips checked in {:.1} s",
                    chips.len(),
                    t.elapsed().as_secs_f64()
                );
            });
        }
        println!(
            "L3 VERDICT: {eq_n} chips EQUAL, {diff_n} DIFFER, {unit_bad} blocks with units differing"
        );
        assert_eq!(diff_n + unit_bad, 0);
    }

    fn pt(n: usize, seed: u64) -> Vec<FEE> {
        super::super::super::random_point(n, seed)
    }

    #[test]
    fn eq_at_is_eq_evals_order() {
        let r = pt(5, 3);
        let t = multilinear::eq::eq_evals(&r);
        for x in 0..32u64 {
            assert_eq!(eq_at(&r, x), t[x as usize], "x = {x}");
        }
    }

    #[test]
    fn range_sums_match_the_sums() {
        let r = pt(5, 9);
        let t = multilinear::eq::eq_evals(&r);
        for a in 0..32u64 {
            for b in a..=32u64 {
                let (e0, e1) = range_sums(&r, a, b);
                let mut w0 = FEE::zero();
                let mut w1 = FEE::zero();
                for x in a..b {
                    w0 += t[x as usize].clone();
                    w1 += &FE::from(x) * &t[x as usize];
                }
                assert_eq!(e0, w0, "{a}..{b}");
                assert_eq!(e1, w1, "{a}..{b}");
            }
        }
    }
}
