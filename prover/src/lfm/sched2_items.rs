//! Layout v3 of level 1 (design B): the items (a template, its repeats, the first repeat's lanes
//! and their deltas), their templates, the base-relative reduction and the item evaluator
//! [`eval_rel`]; the piece calls' templates, rule M and a group's assembly. Promoted from the
//! desc1t / fpwexp harnesses (`sched2_desc.rs`, `sched2_fpwexp.rs`) unchanged, so the prover's page
//! order and the verifier's evaluation share one item function.

use std::collections::HashMap;
use std::time::Instant;

use super::super::{NONE, affine_runs, fe_i64};
use super::*;
use crate::lfm::builder::WordMap;

/// `b - a` as an exact i64, if it is one.
#[inline(always)]
pub(crate) fn diff(a: u64, b: u64) -> Option<i64> {
    let d = b as i128 - a as i128;
    i64::try_from(d).ok()
}

/// A template: a unit's leaves in emission order, each word as (lane, constant offset).
#[derive(Clone, PartialEq)]
pub(crate) struct Tmpl {
    pub(crate) bodies: Vec<u128>,
    /// Per leaf: its words' first index in `lane` / `cst_off`.
    pub(crate) woff: Vec<u32>,
    pub(crate) lane: Vec<u32>,
    pub(crate) cst_off: Vec<i64>,
    /// Per chip: each leaf's first local row (prefix), and the total.
    pub(crate) first: Vec<[u32; NUM_CHIPS]>,
    pub(crate) rows: [u64; NUM_CHIPS],
    pub(crate) nl: usize,
}

impl AsRef<Tmpl> for Tmpl {
    fn as_ref(&self) -> &Tmpl {
        self
    }
}

impl Tmpl {
    /// The same leaves with every word a lane of its own.
    pub(super) fn words(&self) -> Self {
        let nl = self.lane.len();
        Tmpl {
            lane: (0..nl as u32).collect(),
            cst_off: vec![0; nl],
            nl,
            ..self.clone()
        }
    }
}

/// One top-level item: a template, its repeats, the first repeat's lanes and their deltas; the
/// oracle's first leaf and leaves per repeat (for the reference).
pub(crate) struct It {
    pub(crate) tmpl: usize,
    pub(crate) n: u32,
    pub(crate) lanes: Vec<u64>,
    pub(crate) delta: Vec<i64>,
    pub(crate) leaf0: usize,
    pub(crate) per: usize,
    pub(crate) kinds: Vec<u8>,
    /// The base-relative reduction's per-item values (anchors, then explicit lanes).
    pub(crate) red: Vec<u64>,
}

/// A lane under the base-relative reduction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum RL {
    /// The same value in every item of the template.
    Const(u64),
    /// An anchor's value (reduced index) plus a template constant.
    Rel(u32, i64),
    /// A per-item value (reduced index).
    Expl(u32),
}

/// A template's base-relative reduction: per lane its rule, the reduced length, and the delta
/// vector when every repeated item shares it (then folded into the template).
#[derive(Clone)]
pub(crate) struct Red {
    pub(crate) map: Vec<RL>,
    pub(crate) nred: usize,
    pub(crate) dfold: bool,
    pub(crate) delta: Vec<i64>,
}

impl Red {
    /// Every lane's value from an item's reduced ones.
    fn lanes(&self, red: &[u64]) -> Vec<u64> {
        self.map
            .iter()
            .map(|r| match *r {
                RL::Const(v) => v,
                RL::Rel(a, c) => red[a as usize].wrapping_add(c as u64),
                RL::Expl(x) => red[x as usize],
            })
            .collect()
    }
}

/// [`reductions`] but for the templates `made` gives with their reduction (their items' reduced
/// lanes held already).
///
/// `free`: nothing reads the items' words again, so each item's vectors that the evaluation
/// ([`eval_rel`]) does not read are freed as soon as its template's reduction is made: its lanes and
/// their kinds, and its deltas where the reduction holds them for every item ([`Red::dfold`]). An
/// evaluation that read one would stop at its bounds, never give another value.
fn reductions_but(
    items: &mut [It],
    tmpls: &[impl AsRef<Tmpl>],
    made: &[(usize, &Red)],
    free: bool,
) -> Vec<Red> {
    let mut held: Vec<Option<&Red>> = vec![None; tmpls.len()];
    for &(ti, r) in made {
        held[ti] = Some(r);
    }
    let mut of: Vec<Vec<usize>> = vec![Vec::new(); tmpls.len()];
    for (i, it) in items.iter().enumerate() {
        if held[it.tmpl].is_none() {
            of[it.tmpl].push(i);
        }
    }
    let mut reds = Vec::with_capacity(tmpls.len());
    for (ti, its) in of.iter().enumerate() {
        if let Some(r) = held[ti] {
            reds.push(r.clone());
            continue;
        }
        let nl = tmpls[ti].as_ref().nl;
        if its.is_empty() {
            reds.push(Red {
                map: vec![RL::Const(0); nl],
                nred: 0,
                dfold: true,
                delta: vec![0; nl],
            });
            continue;
        }
        let f = &items[its[0]];
        // Over every item: each lane's kind its first item's, and its value.
        let mut kind_held = vec![true; nl];
        let mut const_held = vec![true; nl];
        for &i in &its[1..] {
            let it = &items[i];
            if it.kinds[..nl] != f.kinds[..nl] {
                for ((h, a), b) in kind_held.iter_mut().zip(&it.kinds).zip(&f.kinds) {
                    *h &= a == b;
                }
            }
            for ((h, a), b) in const_held.iter_mut().zip(&it.lanes).zip(&f.lanes) {
                *h &= a == b;
            }
        }
        // Each anchored lane with its anchor and its gap from it in the first item; kept while
        // every item has that gap.
        let mut first: [Option<usize>; 3] = [None; 3];
        let mut gaps: Vec<(usize, usize, i64, bool)> = Vec::new();
        for l in (0..nl).filter(|&l| kind_held[l] && f.kinds[l] <= 2) {
            match first[f.kinds[l] as usize] {
                None => first[f.kinds[l] as usize] = Some(l),
                Some(a) => {
                    if let Some(c) = diff(f.lanes[a], f.lanes[l]) {
                        gaps.push((l, a, c, true));
                    }
                }
            }
        }
        for &i in &its[1..] {
            let lanes = &items[i].lanes;
            for (l, a, c, held) in &mut gaps {
                *held &= diff(lanes[*a], lanes[*l]) == Some(*c);
            }
        }
        let mut map = Vec::with_capacity(nl);
        let mut expl: Vec<usize> = Vec::with_capacity(nl);
        let mut at: [u32; 3] = [0; 3];
        let mut gaps = gaps.iter().filter(|g| g.3).peekable();
        for l in 0..nl {
            let k = f.kinds[l];
            let gap = gaps.next_if(|g| g.0 == l);
            map.push(match gap {
                Some(g) => RL::Rel(at[k as usize], g.2),
                None if kind_held[l] && k > 3 && const_held[l] => RL::Const(f.lanes[l]),
                None => {
                    if kind_held[l] && k <= 2 && first[k as usize] == Some(l) {
                        at[k as usize] = expl.len() as u32;
                    }
                    expl.push(l);
                    RL::Expl(expl.len() as u32 - 1)
                }
            });
        }
        let mut delta: Option<Vec<i64>> = None;
        let mut dfold = true;
        for &i in its {
            let it = &mut items[i];
            it.red = expl.iter().map(|&l| it.lanes[l]).collect();
            if it.n >= 2 {
                match &delta {
                    None => delta = Some(it.delta.clone()),
                    Some(d) => dfold &= it.delta == *d,
                }
            }
            if free {
                (it.lanes, it.kinds) = Default::default();
            }
        }
        if free && dfold {
            for &i in its {
                items[i].delta = Vec::new();
            }
        }
        let (nred, delta) = (expl.len(), delta.unwrap_or_else(|| vec![0; nl]));
        reds.push(Red {
            map,
            nred,
            dfold,
            delta,
        });
    }
    if free {
        // The templates given with their reduction.
        for it in items.iter_mut().filter(|it| held[it.tmpl].is_some()) {
            (it.lanes, it.kinds) = Default::default();
            if reds[it.tmpl].dfold {
                it.delta = Vec::new();
            }
        }
    }
    reds
}

/// The sums of a (lane x `w` + column) map, by lane then column.
fn by_lane(m: IdMap<u64, FEE>, w: usize) -> Vec<(u32, u32, FEE)> {
    let mut v: Vec<(u64, FEE)> = m.into_iter().collect();
    v.sort_unstable_by_key(|p| p.0);
    let w = w as u64;
    v.into_iter()
        .map(|(k, x)| ((k / w) as u32, (k % w) as u32, x))
        .collect()
}

/// A template piece's sums under its reduction: the constant and the folded delta per column, one
/// sum per (reduced lane, column) and, when the deltas are not folded, one per (lane, column).
type RedSums = (
    Vec<FEE>,
    Vec<FEE>,
    Vec<(u32, u32, FEE)>,
    Vec<(u32, u32, FEE)>,
);

/// [`red_sums`]' dense sums by reduced lane x width + column, and the places in use.
#[derive(Default)]
struct RedScratch {
    sum: Vec<FEE>,
    used: Vec<bool>,
    list: Vec<u32>,
}

/// [`tmpl_sums`] of template `t`'s piece with the reduction `red` applied cell by cell: a constant
/// lane's value and a relative lane's offset go into the cell's constant, a relative or explicit
/// lane's coefficient onto its reduced lane, a folded delta into the column's.
#[allow(clippy::too_many_arguments)]
fn red_sums(
    t: &Tmpl,
    red: &Red,
    rom: &RomMap,
    c: usize,
    (start, d): (usize, usize),
    eqd: &[FEE],
    w: usize,
    sc: &mut RedScratch,
) -> RedSums {
    let mut s0 = vec![FEE::zero(); w];
    let mut d0 = vec![FEE::zero(); w];
    let mut lanes: IdMap<u64, FEE> = IdMap::default();
    if sc.sum.len() < red.nred * w {
        sc.sum.resize(red.nred * w, FEE::zero());
        sc.used.resize(red.nred * w, false);
    }
    let end = start + (1usize << d);
    // The leaf holding `start`.
    let mut l = t.first.partition_point(|f| (f[c] as usize) <= start) - 1;
    let mut row = start;
    while row < end {
        let b = &rom[&t.bodies[l]];
        let nz = b.cells_of(c);
        let f0 = t.first[l][c] as usize;
        let hi = (f0 + b.rows[c] as usize).min(end);
        let wo = t.woff[l] as usize;
        while row < hi {
            let e = &eqd[row - start];
            let rr = row - f0;
            math::opcount::hit(math::opcount::k::TMPL_ROWS);
            math::opcount::add(
                math::opcount::k::TMPL_CELLS,
                u64::from(nz.at[rr + 1] - nz.at[rr]),
            );
            for &(col, word, v) in &nz.cells[nz.at[rr] as usize..nz.at[rr + 1] as usize] {
                let (mut cst, col) = (v, col as usize);
                if word != NONE {
                    let li = wo + word as usize;
                    let lane = t.lane[li] as usize;
                    if t.cst_off[li] != 0 {
                        cst += fe_i64(t.cst_off[li]);
                    }
                    let x = match red.map[lane] {
                        RL::Const(v) => {
                            cst += FE::from(v);
                            None
                        }
                        RL::Rel(a, k) => {
                            if k != 0 {
                                cst += fe_i64(k);
                            }
                            Some(a)
                        }
                        RL::Expl(x) => Some(x),
                    };
                    if let Some(x) = x {
                        let i = x as usize * w + col;
                        if !sc.used[i] {
                            sc.used[i] = true;
                            sc.list.push(i as u32);
                        }
                        sc.sum[i] += *e;
                    }
                    if !red.dfold {
                        *lanes
                            .entry(lane as u64 * w as u64 + col as u64)
                            .or_insert_with(FEE::zero) += *e;
                    } else if red.delta[lane] != 0 {
                        d0[col] += &fe_i64(red.delta[lane]) * e;
                    }
                }
                if cst != FE::zero() {
                    s0[col] += &cst * e;
                }
            }
            row += 1;
        }
        l += 1;
    }
    sc.list.sort_unstable();
    let mut rp = Vec::with_capacity(sc.list.len());
    for i in sc.list.drain(..) {
        let i = i as usize;
        sc.used[i] = false;
        let x = std::mem::replace(&mut sc.sum[i], FEE::zero());
        rp.push(((i / w) as u32, (i % w) as u32, x));
    }
    (s0, d0, rp, by_lane(lanes, w))
}

/// `eq(r[n - d..], ·)` for every `d` in `0..=max`: each table is the one before it with a
/// variable put on top, so all of them cost what the largest one does.
fn eq_suffixes(r: &[FEE], max: usize) -> Vec<Vec<FEE>> {
    let mut out: Vec<Vec<FEE>> = vec![vec![FEE::one()]];
    for x in r[r.len() - max..].iter().rev() {
        let last = &out[out.len() - 1];
        let half = last.len();
        let mut next = last.clone();
        next.reserve_exact(half);
        for i in 0..half {
            let one = &last[i] * x;
            next[i] = &last[i] - &one;
            next.push(one);
        }
        out.push(next);
    }
    out
}

/// `eq(r[..h], ·)` for every `h` in `0..=r.len()`: each table is the one before it with a
/// variable put at the bottom.
fn eq_prefixes(r: &[FEE]) -> Vec<Vec<FEE>> {
    let mut out: Vec<Vec<FEE>> = vec![vec![FEE::one()]];
    for x in r {
        let last = &out[out.len() - 1];
        let mut next = Vec::with_capacity(2 * last.len());
        for e in last {
            let one = e * x;
            next.push(e - &one);
            next.push(one);
        }
        out.push(next);
    }
    out
}

/// A template piece: the template, its first row and its log size.
type PieceKey = (usize, u32, u8);

/// `pages` by template piece: each piece with the end of its pages in the list of page indices that
/// follows, the pieces in the order their first page comes, a piece's pages in order. A template
/// has few pieces (its rows' binary digits, cut further at table edges), so they are searched in
/// its own list.
fn page_keys(
    items: &[It],
    tmpls: usize,
    pages: &[super::super::Page],
) -> (Vec<(PieceKey, u32)>, Vec<u32>) {
    let mut of: Vec<Vec<(u32, u8, u32)>> = vec![Vec::new(); tmpls];
    let mut keys: Vec<(PieceKey, u32)> = Vec::new();
    let mut key_of: Vec<u32> = Vec::with_capacity(pages.len());
    for p in pages {
        let ti = items[p.e as usize].tmpl;
        let held = of[ti].iter().find(|x| (x.0, x.1) == (p.start, p.d));
        let k = match held {
            Some(x) => x.2,
            None => {
                let k = keys.len() as u32;
                of[ti].push((p.start, p.d, k));
                keys.push(((ti, p.start, p.d), 0));
                k
            }
        };
        keys[k as usize].1 += 1;
        key_of.push(k);
    }
    // The counts as starts, then each page at its piece's next place: the starts end as ends.
    let mut at = 0u32;
    for (_, n) in &mut keys {
        (at, *n) = (at + *n, at);
    }
    let mut order = vec![0u32; pages.len()];
    for (pi, &k) in key_of.iter().enumerate() {
        let next = &mut keys[k as usize].1;
        order[*next as usize] = pi as u32;
        *next += 1;
    }
    (keys, order)
}

/// The stretches of `pairs` (sorted by lane) of one lane: the lane and its end.
fn lane_ends(pairs: &[(u32, u32, FEE)]) -> Vec<(u32, u32)> {
    let mut out: Vec<(u32, u32)> = Vec::new();
    for (i, (l, _, _)) in pairs.iter().enumerate() {
        match out.last_mut() {
            Some((last, end)) if last == l => *end = i as u32 + 1,
            _ => out.push((*l, i as u32 + 1)),
        }
    }
    out
}

/// Adds each lane's `acc` times its pairs' sums to their columns.
fn add_lanes(out: &mut [FEE], pairs: &[(u32, u32, FEE)], ends: &[(u32, u32)], acc: &[FEE]) {
    let mut at = 0usize;
    for ((_, end), v) in ends.iter().zip(acc) {
        for (_, col, s) in &pairs[at..*end as usize] {
            out[*col as usize] += s * v;
        }
        at = *end as usize;
    }
}

/// [`eval_desc`] under the base-relative reduction: per template piece the lanes' sums folded
/// into the constant (constant lanes, the relative lanes' offsets, the folded deltas) and onto the
/// anchors and explicit lanes; per page one product per reduced lane.
pub(crate) fn eval_rel(
    c: usize,
    items: &[It],
    tmpls: &[impl AsRef<Tmpl>],
    reds: &[Red],
    pages: &[super::super::Page],
    rom: &RomMap,
    r: &[FEE],
    w: usize,
    ph: &mut [f64; 3],
) -> (Vec<FEE>, usize) {
    let _phase = math::opcount::phase(math::opcount::p::L1_POINT);
    math::opcount::add(math::opcount::k::PAGES, pages.len() as u64);
    let t0 = Instant::now();
    let n = r.len();
    let (keys, order) = page_keys(items, tmpls.len(), pages);
    let max_d = pages.iter().map(|p| p.d as usize).max().unwrap_or(0);
    let eqs = eq_suffixes(r, max_d);
    let half = n / 2;
    let (high, low) = (eq_prefixes(&r[..half]), eq_prefixes(&r[half..]));
    let top_of = |s: usize, idx: u64| -> FEE {
        let h = n - s;
        if h <= half {
            high[h][idx as usize]
        } else {
            let lo_bits = h - half;
            &high[half][(idx >> lo_bits) as usize]
                * &low[lo_bits][(idx & ((1u64 << lo_bits) - 1)) as usize]
        }
    };
    ph[0] += t0.elapsed().as_nanos() as f64;
    let t1 = Instant::now();
    let _tmpl_phase = math::opcount::phase(math::opcount::p::L1_TEMPLATES);
    math::opcount::add(math::opcount::k::PIECES, keys.len() as u64);
    let mut scratch = RedScratch::default();
    let sums: Vec<RedSums> = keys
        .iter()
        .map(|((ti, start, d), _)| {
            red_sums(
                tmpls[*ti].as_ref(),
                &reds[*ti],
                rom,
                c,
                (*start as usize, *d as usize),
                &eqs[*d as usize],
                w,
                &mut scratch,
            )
        })
        .collect();
    ph[1] += t1.elapsed().as_nanos() as f64;
    let t2 = Instant::now();
    let _page_phase = math::opcount::phase(math::opcount::p::L1_PAGES);
    let mut out = vec![FEE::zero(); w];
    let mut work = 0usize;
    let mut from = 0usize;
    for (ki, ((ti, _, _), end)) in keys.iter().enumerate() {
        let pis = &order[from..*end as usize];
        from = *end as usize;
        let (s0, d0, rp, dp) = &sums[ki];
        let fold = reds[*ti].dfold;
        let mut a = FEE::zero();
        let mut bsum = FEE::zero();
        let (lanes, dlanes) = (lane_ends(rp), lane_ends(dp));
        let mut acc = vec![FEE::zero(); lanes.len()];
        let mut accd = vec![FEE::zero(); dlanes.len()];
        for &pi in pis {
            let p = &pages[pi as usize];
            let (k, d) = (p.k as usize, p.d as usize);
            let h = n - k - d;
            let top = top_of(k + d, p.offset >> (k + d));
            let it = &items[p.e as usize];
            for (slot, (x, _)) in acc.iter_mut().zip(&lanes) {
                *slot += &FE::from(it.red[*x as usize]) * &top;
            }
            work += lanes.len();
            a += top;
            if k == 0 && p.q0 == 0 {
                continue;
            }
            let mid = &r[h..h + k];
            let mut index = FEE::from(p.q0 as u64);
            let mut weight = FE::one();
            for bit in mid.iter().rev() {
                index += &weight * bit;
                weight = &weight + &weight;
            }
            let ti = &top * &index;
            if fold {
                bsum += ti;
            } else {
                for (slot, (l, _)) in accd.iter_mut().zip(&dlanes) {
                    *slot += &fe_i64(it.delta[*l as usize]) * &ti;
                }
                work += dlanes.len();
            }
        }
        for col in 0..w {
            out[col] += &s0[col] * &a;
            out[col] += &d0[col] * &bsum;
        }
        add_lanes(&mut out, rp, &lanes, &acc);
        add_lanes(&mut out, dp, &dlanes, &accd);
        // What a checker with one product a (page, lane, column) would do.
        math::opcount::add(
            math::opcount::k::LANE_COLUMN_PRODUCTS,
            (pis.len() * (rp.len() + dp.len())) as u64,
        );
    }
    math::opcount::add(math::opcount::k::LANE_PRODUCTS, work as u64);
    ph[2] += t2.elapsed().as_nanos() as f64;
    (out, work)
}

/// A leaf template's rows per chip, if held (the verifier: its key's ROM, [`rom_rows`]; the
/// prover: its own leaves').
pub(crate) type RowsOf<'a> = &'a (dyn Fn(u128) -> Option<[u32; NUM_CHIPS]> + Sync);

/// [`RowsOf`] of a ROM.
pub(crate) fn rom_rows(rom: &RomMap) -> impl Fn(u128) -> Option<[u32; NUM_CHIPS]> + Sync + '_ {
    move |b| rom.get(&b).map(|x| x.rows)
}

/// A group's call: a piece call with its template (leaves `lo..hi`), or glue (a miss included).
#[derive(Clone, Default)]
pub(crate) struct GCall {
    pub(crate) lo: usize,
    pub(crate) hi: usize,
    pub(crate) tmpl: Option<usize>,
    /// A hint run (the crate's one call for `hi - lo` hints): its per-hint stride.
    pub(crate) run: Option<Vec<i64>>,
    /// A stamped call: its item's template and lanes (its leaves not in the group's leaf list).
    pub(super) stamp: Option<GStamp>,
    /// The stamped leaves before it: its first leaf in the group is `lo + shift`.
    pub(super) shift: usize,
}

/// A stamped call's item: its template (over the call's bases; `tmpl` of its [`GCall`] is the same
/// leaves' with every word a lane), lanes and kinds.
#[derive(Clone)]
pub(super) struct GStamp {
    tmpl: usize,
    lanes: Vec<u64>,
    kinds: Vec<u8>,
}

/// Every word of one repeat of template `t` at `lanes`.
pub(crate) fn word_lanes(t: &Tmpl, lanes: &[u64]) -> Vec<u64> {
    t.lane
        .iter()
        .zip(&t.cst_off)
        .map(|(&l, &o)| lanes[l as usize].wrapping_add(o as u64))
        .collect()
}

/// Item `it` over the template `ti` of its leaves with every word a lane.
fn word_item(it: &It, t: &Tmpl, ti: usize) -> It {
    let of = |l: &u32| *l as usize;
    It {
        tmpl: ti,
        n: it.n,
        lanes: word_lanes(t, &it.lanes),
        delta: t.lane.iter().map(|l| it.delta[of(l)]).collect(),
        leaf0: it.leaf0,
        per: it.per,
        kinds: t.lane.iter().map(|l| it.kinds[of(l)]).collect(),
        red: Vec::new(),
    }
}

/// A piece template: the call's leaves, every word its own lane (a leaf template the ROM does not
/// hold is refused).
pub(crate) fn piece_tmpl(fl: &Flat, lo: usize, hi: usize, rom: RowsOf<'_>) -> Result<Tmpl, String> {
    let mut t = Tmpl {
        bodies: Vec::new(),
        woff: Vec::new(),
        lane: Vec::new(),
        cst_off: Vec::new(),
        first: Vec::new(),
        rows: [0; NUM_CHIPS],
        nl: 0,
    };
    let mut acc = [0u32; NUM_CHIPS];
    for k in lo..hi {
        t.bodies.push(fl.bodies[k]);
        t.woff.push(t.lane.len() as u32);
        for _ in fl.words_of(k) {
            t.lane.push(t.nl as u32);
            t.cst_off.push(0);
            t.nl += 1;
        }
        t.first.push(acc);
        let r = rom(fl.bodies[k]).ok_or_else(|| {
            format!(
                "layout v3: leaf template {:032x} is not in the key: refused",
                fl.bodies[k]
            )
        })?;
        for c in 0..NUM_CHIPS {
            acc[c] += r[c];
        }
    }
    t.woff.push(t.lane.len() as u32);
    t.first.push(acc);
    for c in 0..NUM_CHIPS {
        t.rows[c] = acc[c] as u64;
    }
    Ok(t)
}

/// A template of one repeat's leaf bodies and word offsets (from 0), every word its own lane
/// ([`piece_tmpl`]'s, from a closed item; a leaf template the ROM does not hold is refused).
pub(crate) fn tmpl_of(bodies: &[u128], woff: &[u32], rom: RowsOf<'_>) -> Result<Tmpl, String> {
    if woff.len() != bodies.len() + 1 || woff.first() != Some(&0) {
        return Err("layout v3: a closed item's word offsets".into());
    }
    let nl = *woff.last().unwrap_or(&0) as usize;
    let mut t = Tmpl {
        bodies: bodies.to_vec(),
        woff: woff.to_vec(),
        lane: (0..nl as u32).collect(),
        cst_off: vec![0; nl],
        first: Vec::with_capacity(bodies.len() + 1),
        rows: [0; NUM_CHIPS],
        nl,
    };
    let mut acc = [0u32; NUM_CHIPS];
    for b in bodies {
        t.first.push(acc);
        let r = rom(*b).ok_or_else(|| {
            format!("layout v3: leaf template {b:032x} is not in the key: refused")
        })?;
        for c in 0..NUM_CHIPS {
            acc[c] += r[c];
        }
    }
    t.first.push(acc);
    for c in 0..NUM_CHIPS {
        t.rows[c] = acc[c] as u64;
    }
    Ok(t)
}

/// Rule M: the call joins the open item iff its lanes are repeat 0's + n x delta, exactly in the
/// integers (the second repeat sets the delta).
pub(crate) fn rule_m(it: &mut It, lanes: &[u64]) -> bool {
    if it.n == 1 {
        let mut d = Vec::with_capacity(lanes.len());
        for (a, b) in it.lanes.iter().zip(lanes) {
            match diff(*a, *b) {
                Some(x) => d.push(x),
                None => return false,
            }
        }
        it.delta = d;
        it.n = 2;
        return true;
    }
    let n = it.n as i128;
    for ((a, b), d) in it.lanes.iter().zip(lanes).zip(&it.delta) {
        if *a as i128 + n * *d as i128 != *b as i128 {
            return false;
        }
    }
    it.n += 1;
    true
}

/// One group's items from its calls: piece calls by rule M, glue by its leaves' affine runs.
pub(crate) fn assemble(
    fl: &Flat,
    kinds4: &[u8],
    calls: Vec<GCall>,
    leaf0: usize,
    body_t: &WordMap<u128, usize>,
    items: &mut Vec<It>,
    mode: u8,
    tmpls: &[impl AsRef<Tmpl>],
) {
    // The open item, and its leaves' template with every word a lane.
    let mut open: Option<(usize, usize)> = None;
    for c in calls {
        let leaf0 = leaf0 + c.shift;
        if (mode == 1 && c.tmpl.is_none()) || (mode == 2 && c.tmpl.is_some()) {
            open = None;
            continue;
        }
        match c.tmpl {
            Some(ti) if c.run.is_some() => {
                open = None;
                let (lanes, kinds) = match c.stamp {
                    Some(g) => (g.lanes, g.kinds),
                    None => {
                        let (a, b) = (fl.off[c.lo] as usize, fl.off[c.lo + 1] as usize);
                        (fl.words[a..b].to_vec(), kinds4[a..b].to_vec())
                    }
                };
                items.push(It {
                    tmpl: ti,
                    n: (c.hi - c.lo) as u32,
                    lanes,
                    delta: c.run.unwrap(),
                    leaf0: leaf0 + c.lo,
                    per: 1,
                    kinds,
                    red: Vec::new(),
                });
            }
            Some(ti) => {
                // Rule M over the words: over a stamped template's bases when both calls are its
                // (every base is a word up to a constant), else over the words themselves.
                if let Some((oi, ot)) = open
                    && ot == ti
                {
                    let it = &mut items[oi];
                    let same = c.stamp.as_ref().map_or(ti, |g| g.tmpl) == it.tmpl;
                    let words;
                    let lanes = match &c.stamp {
                        Some(g) if same => &g.lanes[..],
                        Some(g) => {
                            words = word_lanes(tmpls[g.tmpl].as_ref(), &g.lanes);
                            &words
                        }
                        None => &fl.words[fl.off[c.lo] as usize..fl.off[c.hi] as usize],
                    };
                    if same || it.tmpl == ti {
                        if rule_m(it, lanes) {
                            continue;
                        }
                    } else {
                        let mut w = word_item(it, tmpls[it.tmpl].as_ref(), ti);
                        if rule_m(&mut w, lanes) {
                            *it = w;
                            continue;
                        }
                    }
                }
                if let Some(g) = c.stamp {
                    items.push(It {
                        tmpl: g.tmpl,
                        n: 1,
                        delta: vec![0; g.lanes.len()],
                        lanes: g.lanes,
                        leaf0: leaf0 + c.lo,
                        per: tmpls[g.tmpl].as_ref().bodies.len(),
                        kinds: g.kinds,
                        red: Vec::new(),
                    });
                    open = Some((items.len() - 1, ti));
                    continue;
                }
                let (a, b) = (fl.off[c.lo] as usize, fl.off[c.hi] as usize);
                let lanes = &fl.words[a..b];
                items.push(It {
                    tmpl: ti,
                    n: 1,
                    lanes: lanes.to_vec(),
                    delta: vec![0; lanes.len()],
                    leaf0: leaf0 + c.lo,
                    per: c.hi - c.lo,
                    kinds: kinds4[a..b].to_vec(),
                    red: Vec::new(),
                });
                open = Some((items.len() - 1, ti));
            }
            None => {
                open = None;
                let per: Vec<(u128, &[u64])> = (c.lo..c.hi)
                    .map(|k| (fl.bodies[k], fl.words_of(k)))
                    .collect();
                for e in affine_runs(&per, |p| p.0, |p| p.1) {
                    let l = c.lo + e.first_seg;
                    let a = fl.off[l] as usize;
                    items.push(It {
                        tmpl: body_t[&e.body],
                        n: e.count,
                        lanes: e.base,
                        delta: e.stride,
                        leaf0: leaf0 + l,
                        per: 1,
                        kinds: kinds4[a..fl.off[l + 1] as usize].to_vec(),
                        red: Vec::new(),
                    });
                }
            }
        }
    }
}

/// One call of a group's v3 cut: the group's leaves `lo..hi` (the walk's leaf order), a piece call
/// (its template named by `key`) or a hint call (`hint`: hint calls next to each other join into
/// affine runs of one body).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct V3Call {
    pub(crate) lo: usize,
    pub(crate) hi: usize,
    pub(crate) key: [u8; 32],
    pub(crate) hint: bool,
}

/// Level 1's items in page order version 3, their templates and (verifier) their reductions.
#[derive(Default)]
pub(crate) struct V3 {
    pub(crate) items: Vec<It>,
    pub(crate) tmpls: Vec<Arc<Tmpl>>,
    pub(crate) reds: Vec<Red>,
    /// K / C groups that took their release macro's closed items, and those whose leaves did not fit
    /// them (glue).
    pub(crate) kc: (usize, usize),
    /// K / C groups the verifier built directly from their admitted record (no leaf expanded).
    pub(crate) direct: usize,
    /// The templates of K / C leaf classes whose items hold their class's reduced lanes
    /// ([`super::kcclose::direct_red`]), with the class.
    classes: Vec<(usize, usize)>,
}

impl V3 {
    /// The layout's items: per item its template's rows per chip and its repeats, `e` its index.
    pub(crate) fn layout(&self) -> Vec<super::super::Item> {
        self.items
            .iter()
            .enumerate()
            .map(|(i, it)| super::super::Item {
                rows: self.tmpls[it.tmpl].rows,
                count: it.n,
                e: i as u32,
            })
            .collect()
    }

    /// Rows per chip over every item (checked arithmetic).
    pub(crate) fn totals(&self) -> Result<[u64; NUM_CHIPS], String> {
        let mut t = [0u64; NUM_CHIPS];
        for it in &self.items {
            for c in 0..NUM_CHIPS {
                t[c] = self.tmpls[it.tmpl].rows[c]
                    .checked_mul(u64::from(it.n))
                    .and_then(|r| t[c].checked_add(r))
                    .ok_or("layout v3: rows overflow")?;
            }
        }
        Ok(t)
    }

    /// Lossless: every item expanded (its template's leaves per repeat, each word its lane's
    /// value + repeat x delta + the template's offset, exactly in the integers) is the walk's
    /// leaves, leaf for leaf, in order. Returns the leaves checked.
    pub(crate) fn check_expansion(&self, parts: &[Flat]) -> Result<usize, String> {
        self.check_expansion_held(parts, &[], &[])
    }

    /// [`Self::check_expansion`] where part `pi` may be held (`held[pi]` leaves, its flat empty:
    /// a K / C group the verifier built directly from its admitted record, whose items the load
    /// check ties to that record): the items still tile every part in order (each item inside
    /// one part, the held parts' leaf counts exact), and every leaf of the other parts is
    /// checked. Returns the leaves checked word for word.
    pub(crate) fn check_expansion_held(
        &self,
        parts: &[Flat],
        held: &[usize],
        groups: &[GroupPart],
    ) -> Result<usize, String> {
        let parts: Vec<HeldPart<'_>> = parts
            .iter()
            .enumerate()
            .map(|(pi, fl)| {
                let g = pi.checked_sub(1).and_then(|g| groups.get(g));
                (pi, fl, held.get(pi).copied().unwrap_or(0), g)
            })
            .collect();
        check_tiles(&self.items, &self.tmpls, &parts, 0)
    }
}

/// A part of the walk for [`check_tiles`]: its index, its leaves, how many it holds instead (then its
/// flat is empty), its group.
type HeldPart<'a> = (usize, &'a Flat, usize, Option<&'a GroupPart>);

/// ★ `items` (over the templates `tmpls`) tile `parts`, whose first leaf is `start`, in order and to the
/// last leaf, and expand to them word for word: [`V3::check_expansion_held`]'s rule, over any run of
/// parts. Over one part after the other, each from the leaf the one before it ends at, it is the
/// rule over all of them. Returns the leaves checked word for word.
fn check_tiles(
    items: &[It],
    tmpls: &[impl AsRef<Tmpl>],
    parts: &[HeldPart<'_>],
    start: usize,
) -> Result<usize, String> {
    // Per segment: its part, its first leaf, its leaves, its flat and its first leaf there
    // (none: held).
    type Seg<'f> = (usize, usize, usize, Option<(&'f Flat, usize)>);
    let mut segs: Vec<Seg<'_>> = Vec::with_capacity(parts.len());
    let mut total = start;
    for &(pi, fl, h, group) in parts {
        if h > 0 {
            if fl.len() != 0 {
                return Err(format!("layout v3: held part {pi} has leaves"));
            }
            segs.push((pi, total, h, None));
            total += h;
            continue;
        }
        // A stamped call's leaves are its template's, tied to them at load; the leaves between
        // the calls are checked. Calls next to each other are one held segment.
        let (mut g0, mut shift) = (0usize, 0usize);
        for c in group.map_or(&[][..], |g| &g.calls[..]) {
            let l = c
                .leaf
                .checked_sub(shift)
                .filter(|&l| l >= g0 && l <= fl.len())
                .ok_or_else(|| format!("layout v3: part {pi}: a stamped call's place"))?;
            if l > g0 {
                segs.push((pi, total, l - g0, Some((fl, g0))));
                total += l - g0;
                g0 = l;
            }
            let h = c.leaves();
            match segs.last_mut() {
                Some((_, _, n, None)) if shift > 0 => *n += h,
                _ => segs.push((pi, total, h, None)),
            }
            total += h;
            shift += h;
        }
        if fl.len() > g0 {
            segs.push((pi, total, fl.len() - g0, Some((fl, g0))));
            total += fl.len() - g0;
        }
    }
    let mut at = start;
    let mut si = 0usize;
    let mut checked = 0usize;
    for (ii, it) in items.iter().enumerate() {
        let t = tmpls[it.tmpl].as_ref();
        if it.leaf0 != at {
            return Err(format!(
                "layout v3: item {ii} starts at leaf {}, not {at}",
                it.leaf0
            ));
        }
        let nb = t.bodies.len();
        let span = it.n as usize * nb;
        let (mut k, mut part) = (0usize, None);
        while k < span {
            while segs.get(si).is_some_and(|g| at + k >= g.1 + g.2) {
                si += 1;
            }
            let Some(&(pi, start, len, fl)) = segs.get(si) else {
                return Err(format!("layout v3: item {ii} runs past the leaves"));
            };
            if *part.get_or_insert(pi) != pi {
                return Err(format!("layout v3: item {ii} runs past its part"));
            }
            let m = (span - k).min(start + len - (at + k));
            let Some((fl, g0)) = fl else {
                k += m;
                continue;
            };
            for x in k..k + m {
                let (q, j, l) = (x / nb, x % nb, g0 + at + x - start);
                let (body, words) = (fl.bodies[l], fl.words_of(l));
                let (a, b) = (t.woff[j] as usize, t.woff[j + 1] as usize);
                if body != t.bodies[j] || words.len() != b - a {
                    return Err(format!(
                        "layout v3: item {ii} repeat {q} leaf {j}: another body"
                    ));
                }
                for (w, li) in (a..b).enumerate() {
                    let lane = t.lane[li] as usize;
                    let v = it.lanes[lane] as i128
                        + q as i128 * it.delta[lane] as i128
                        + t.cst_off[li] as i128;
                    if v != words[w] as i128 {
                        return Err(format!(
                            "layout v3: item {ii} repeat {q} leaf {j} word {w}: {v} vs the walk's {}",
                            words[w]
                        ));
                    }
                }
            }
            checked += m;
            k += m;
        }
        at += span;
    }
    if at != total {
        return Err(format!(
            "layout v3: the items hold {at} leaves, the walk {total}"
        ));
    }
    Ok(checked)
}

/// A part's template ([`part_items`]) and where it comes from, which decides how the parts' lists are
/// joined ([`merge_parts`]).
pub(super) enum PartTmpl {
    /// One of the load (a stamped call's, a K / C class's): its lanes are its own (a stamped call's
    /// bases, a class's), not its leaves' words, so it is joined with itself alone, by address.
    Load(Arc<Tmpl>),
    /// Made in the part, every word a lane of its own: a one-leaf one is any other's of its body.
    Own(Arc<Tmpl>),
}

impl AsRef<Tmpl> for PartTmpl {
    fn as_ref(&self) -> &Tmpl {
        match self {
            PartTmpl::Load(t) | PartTmpl::Own(t) => t,
        }
    }
}

/// One part's items: `v` without its templates, which `tmpls` holds with their origins.
#[derive(Default)]
pub(super) struct Part {
    v: V3,
    pub(super) tmpls: Vec<PartTmpl>,
}

/// ★ Shared by the prover's page order and the verifier: level 1's items in page order version 3
/// over `parts` (the front, the groups in plan order, the tail; each part's leaves as the walk cuts
/// them). A group with a cut (`cuts[g]`) takes its piece calls (one template a distinct leaf
/// sequence; consecutive calls of one template join one item by rule M) and its hint calls
/// (affine runs); every other leaf (the front, the tail, a group without a cut, a cut's gaps) is
/// glue: its affine runs, one item each. `kinds` (per part, each word's recipe kind) only steer the
/// verifier's reductions; the items do not depend on them.
pub(crate) fn l1_items_v3(
    parts: &[Flat],
    cuts: &[Option<&[V3Call]>],
    closed: &[Option<Arc<super::kcclose::KcClosed>>],
    direct: Vec<Option<Vec<super::kcclose::DirectItem>>>,
    groups: &[GroupPart],
    reds: Option<&super::kcclose::Reduced>,
    kinds: Option<&[Vec<u8>]>,
    rom: RowsOf<'_>,
) -> Result<V3, String> {
    if parts.len() < 2
        || cuts.len() != parts.len() - 2
        || !(closed.is_empty() || closed.len() == cuts.len())
        || !(direct.is_empty() || direct.len() == cuts.len())
        || !(groups.is_empty() || groups.len() == cuts.len())
    {
        return Err(format!(
            "layout v3: {} cuts and {} closed lists for {} parts",
            cuts.len(),
            closed.len(),
            parts.len()
        ));
    }
    // Each part on its own, its items from its first leaf; then one list, the templates of the load
    // (by address) and the one-leaf ones (by body) taken once.
    let last = parts.len() - 1;
    let mut direct = direct.into_iter();
    let mut jobs = Vec::with_capacity(parts.len());
    let mut at = 0usize;
    for (pi, fl) in parts.iter().enumerate() {
        let inner = pi != 0 && pi != last;
        let d = if inner { direct.next().flatten() } else { None };
        let leaves = match (&d, pi.checked_sub(1).and_then(|g| closed.get(g))) {
            (Some(_), Some(Some(c))) => c.leaves(),
            _ => {
                let g = pi.checked_sub(1).and_then(|g| groups.get(g));
                fl.len() + g.filter(|_| inner).map_or(0, GroupPart::stamped_leaves)
            }
        };
        jobs.push((pi, inner, at, d));
        at += leaves;
    }
    let made: Vec<Part> = jobs
        .into_par_iter()
        .map(|(pi, inner, at, d)| {
            let part = (pi, inner, &parts[pi], at);
            let kinds = kinds.map(|k| &k[pi][..]);
            part_items(part, cuts, closed, d, groups, reds, kinds, rom)
        })
        .collect::<Result<_, String>>()?;
    merge_parts(made)
}

/// The parts' items and templates as one list, in part order: a template of the load once (by
/// address), a one-leaf template made in a part once (by body). Two parts' one-leaf templates of one
/// body that differ are refused, so what was checked of a part's items over its own templates
/// ([`check_tiles`]) holds of the merged ones.
pub(super) fn merge_parts(made: Vec<Part>) -> Result<V3, String> {
    let mut v = V3::default();
    v.items.reserve(made.iter().map(|m| m.v.items.len()).sum());
    let mut by_addr: IdMap<usize, usize> = IdMap::default();
    let mut by_body: IdMap<u128, usize> = IdMap::default();
    for Part { v: m, tmpls } in made {
        let class_of: HashMap<usize, usize> = m.classes.into_iter().collect();
        let mut to = Vec::with_capacity(tmpls.len());
        for (i, t) in tmpls.into_iter().enumerate() {
            let n = v.tmpls.len();
            let (ti, t) = match t {
                PartTmpl::Load(t) => {
                    let at = Arc::as_ptr(&t) as usize;
                    (*by_addr.entry(at).or_insert(n), t)
                }
                PartTmpl::Own(t) if t.bodies.len() == 1 => {
                    let ti = *by_body.entry(t.bodies[0]).or_insert(n);
                    if ti != n && *v.tmpls[ti] != *t {
                        return Err(format!(
                            "layout v3: two parts hold different templates of the leaf {:032x}: refused",
                            t.bodies[0]
                        ));
                    }
                    (ti, t)
                }
                PartTmpl::Own(t) => (n, t),
            };
            if ti == n {
                v.tmpls.push(t);
                if let Some(&x) = class_of.get(&i) {
                    v.classes.push((n, x));
                }
            }
            to.push(ti);
        }
        v.items.extend(m.items.into_iter().map(|mut it| {
            it.tmpl = to[it.tmpl];
            it
        }));
        v.kc.0 += m.kc.0;
        v.kc.1 += m.kc.1;
        v.direct += m.direct;
    }
    Ok(v)
}

/// One part's items ([`l1_items_v3`]): part `pi` (`inner`: a group), its leaves, its first leaf in
/// the program, its own word kinds.
#[allow(clippy::too_many_arguments)]
pub(super) fn part_items(
    (pi, inner, fl, mut leaf_at): (usize, bool, &Flat, usize),
    cuts: &[Option<&[V3Call]>],
    closed: &[Option<Arc<super::kcclose::KcClosed>>],
    direct: Option<Vec<super::kcclose::DirectItem>>,
    groups: &[GroupPart],
    reds: Option<&super::kcclose::Reduced>,
    kinds: Option<&[u8]>,
    rom: RowsOf<'_>,
) -> Result<Part, String> {
    let Part { mut v, mut tmpls } = Part::default();
    let mut piece_t: WordMap<[u8; 32], usize> = WordMap::default();
    let mut same_body: WordMap<(Vec<u128>, Vec<u32>), usize> = WordMap::default();
    let mut body_t: WordMap<u128, usize> = WordMap::default();
    let mut class_t: Vec<Option<usize>> = Vec::new();
    let mut stamp_t: WordMap<[u8; 32], (usize, usize)> = WordMap::default();
    // The group's stamped calls (the verifier): `fl` holds the leaves between them.
    let group = groups.get(pi.wrapping_sub(1)).filter(|_| inner);
    let mut stamped = group.map_or(&[][..], |g| &g.calls[..]).iter().peekable();
    let n = fl.len() + group.map_or(0, GroupPart::stamped_leaves);
    // A K / C group (no cut) whose release macro's closed items fit its leaves takes them, one
    // item each.
    let held = match closed.get(pi.wrapping_sub(1)) {
        Some(Some(c)) if inner && cuts[pi - 1].is_none() => Some(c),
        _ => None,
    };
    // The verifier's direct build: the items resolved from the admitted record's recipes
    // (`kcclose::direct_fit`), the group not expanded (`fl` empty).
    if let Some(c) = held
        && let Some(d) = direct
    {
        if !fl.bodies.is_empty() || d.len() != c.items.len() {
            return Err(format!(
                "layout v3: part {pi}: a direct K / C group with leaves or another item count"
            ));
        }
        for (it, d) in c.items.iter().zip(d) {
            // One template a leaf class, its first item's (its reduction the class's, so it is
            // no other call's template).
            let known = d.class.and_then(|x| class_t.get(x).copied().flatten());
            let ti = match known {
                Some(ti) => ti,
                None => {
                    let own = || tmpl_of(it.bodies(), it.woff(), rom).map(Arc::new);
                    tmpls.push(match (reds, d.class) {
                        (Some(r), Some(x)) => PartTmpl::Load(r.tmpl_of(x, it, rom)?),
                        (None, Some(_)) => PartTmpl::Load(own()?),
                        (_, None) => PartTmpl::Own(own()?),
                    });
                    let ti = tmpls.len() - 1;
                    if let Some(x) = d.class {
                        if class_t.len() <= x {
                            class_t.resize(x + 1, None);
                        }
                        class_t[x] = Some(ti);
                        v.classes.push((ti, x));
                    }
                    ti
                }
            };
            v.items.push(It {
                tmpl: ti,
                n: it.n,
                lanes: d.lanes,
                delta: d.delta,
                leaf0: leaf_at,
                per: it.per as usize,
                kinds: d.kinds,
                red: d.red,
            });
            leaf_at += it.per as usize * it.n as usize;
        }
        v.kc.0 += 1;
        v.direct += 1;
        return Ok(Part { v, tmpls });
    }
    let fit = held.and_then(|c| closed_fit(fl, c).map(|l| (c, l)));
    if let Some((c, lanes)) = fit {
        let k4 = part_kinds(kinds, pi, fl)?;
        let mut at = 0usize;
        for (it, (lanes, delta)) in c.items.iter().zip(lanes) {
            let per = it.per as usize;
            let t = piece_tmpl(fl, at, at + per, rom)?;
            let ti = *same_body
                .entry((t.bodies.clone(), t.woff.clone()))
                .or_insert_with(|| {
                    tmpls.push(PartTmpl::Own(Arc::new(t)));
                    tmpls.len() - 1
                });
            let (a, b) = (fl.off[at] as usize, fl.off[at + per] as usize);
            v.items.push(It {
                tmpl: ti,
                n: it.n,
                lanes,
                delta,
                leaf0: leaf_at + at,
                per,
                kinds: k4[a..b].to_vec(),
                red: Vec::new(),
            });
            at += per * it.n as usize;
        }
        v.kc.0 += 1;
        return Ok(Part { v, tmpls });
    }
    if held.is_some() {
        v.kc.1 += 1;
    }
    let cut = if inner { cuts[pi - 1] } else { None };
    let mut calls: Vec<GCall> = Vec::new();
    // Leaves `lo..hi` of the group, none stamped, `shift` stamped leaves before them.
    let glue = |lo: usize, hi: usize, shift: usize, calls: &mut Vec<GCall>| {
        if hi <= lo {
            return;
        }
        let (lo, hi) = (lo - shift, hi - shift);
        match calls.last_mut() {
            Some(last) if last.tmpl.is_none() && last.shift == shift && last.hi == lo => {
                last.hi = hi
            }
            _ => calls.push(GCall {
                lo,
                hi,
                shift,
                ..Default::default()
            }),
        }
    };
    let mut shift = 0usize;
    let mut at = 0usize;
    let mut hint: Option<(usize, usize)> = None;
    for c in cut.unwrap_or(&[]) {
        if c.lo < at || c.hi <= c.lo || c.hi > n {
            return Err(format!(
                "layout v3: part {pi}: a call {}..{} out of order in {n} leaves",
                c.lo, c.hi
            ));
        }
        if c.hint {
            // A pending hint run ends at `at`; a hint call right after it extends it.
            match hint {
                Some((a, b)) if b == c.lo => hint = Some((a, c.hi)),
                _ => {
                    if let Some(r) = hint.take() {
                        let t = (&mut same_body, &mut tmpls);
                        hint_items(fl, group, r, (&mut stamped, &mut shift), rom, t, &mut calls)?;
                    }
                    glue(at, c.lo, shift, &mut calls);
                    hint = Some((c.lo, c.hi));
                }
            }
            at = c.hi;
            continue;
        }
        if let Some(r) = hint.take() {
            let t = (&mut same_body, &mut tmpls);
            hint_items(fl, group, r, (&mut stamped, &mut shift), rom, t, &mut calls)?;
        }
        glue(at, c.lo, shift, &mut calls);
        if let Some(s) = stamped.next_if(|s| s.leaf == c.lo) {
            let (i, g) = (
                s.info,
                group.ok_or("layout v3: a stamped call of no group")?,
            );
            if c.hi - c.lo != i.prep.leaves || s.n != 1 || i.digest != c.key {
                return Err(format!(
                    "layout v3: part {pi}: the cut's call at leaf {} is not the stamped one",
                    c.lo
                ));
            }
            let (word, own) = match stamp_t.get(&i.digest) {
                Some(&t) => t,
                None => {
                    // The leaves' template with every word a lane names them in the items.
                    let word = *same_body
                        .entry((i.tmpl.bodies.clone(), i.tmpl.woff.clone()))
                        .or_insert_with(|| {
                            tmpls.push(PartTmpl::Load(Arc::clone(&i.words)));
                            tmpls.len() - 1
                        });
                    tmpls.push(PartTmpl::Load(Arc::clone(&i.tmpl)));
                    let t = (word, tmpls.len() - 1);
                    stamp_t.insert(i.digest, t);
                    t
                }
            };
            let ports = g.ports_of(s);
            calls.push(GCall {
                tmpl: Some(word),
                stamp: Some(GStamp {
                    tmpl: own,
                    lanes: i.lanes(g.f + s.a0, g.b3 + s.b3, g.b2 + s.b2, ports),
                    kinds: i.kinds(g.f, ports),
                }),
                shift: c.lo,
                ..Default::default()
            });
            shift += i.prep.leaves;
            at = c.hi;
            continue;
        }
        let (lo, hi) = (c.lo - shift, c.hi - shift);
        if hi > fl.len() {
            return Err(format!("layout v3: part {pi}: a call past its leaves"));
        }
        let ti = match piece_t.get(&c.key) {
            Some(&ti) => {
                if tmpls[ti].as_ref().bodies[..] != fl.bodies[lo..hi] {
                    return Err(format!(
                        "layout v3: part {pi}: two calls of one key hold different leaves"
                    ));
                }
                ti
            }
            None => {
                let t = piece_tmpl(fl, lo, hi, rom)?;
                let ti = *same_body
                    .entry((t.bodies.clone(), t.woff.clone()))
                    .or_insert_with(|| {
                        tmpls.push(PartTmpl::Own(Arc::new(t)));
                        tmpls.len() - 1
                    });
                piece_t.insert(c.key, ti);
                ti
            }
        };
        calls.push(GCall {
            lo,
            hi,
            tmpl: Some(ti),
            shift,
            ..Default::default()
        });
        at = c.hi;
    }
    if let Some(r) = hint.take() {
        let t = (&mut same_body, &mut tmpls);
        hint_items(fl, group, r, (&mut stamped, &mut shift), rom, t, &mut calls)?;
    }
    if stamped.next().is_some() {
        return Err(format!(
            "layout v3: part {pi}: a stamped call the group's cut does not hold"
        ));
    }
    glue(at, n, shift, &mut calls);
    for c in calls.iter().filter(|c| c.tmpl.is_none()) {
        for x in c.lo..c.hi {
            let body = fl.bodies[x];
            if body_t.contains_key(&body) {
                continue;
            }
            let rows = rom(body).ok_or_else(|| {
                format!("layout v3: leaf template {body:032x} is not in the key: refused")
            })?;
            let nl = fl.words_of(x).len();
            let mut t = Tmpl {
                bodies: vec![body],
                woff: vec![0, nl as u32],
                lane: (0..nl as u32).collect(),
                cst_off: vec![0; nl],
                first: vec![[0; NUM_CHIPS], rows],
                rows: [0; NUM_CHIPS],
                nl,
            };
            for c in 0..NUM_CHIPS {
                t.rows[c] = u64::from(rows[c]);
            }
            tmpls.push(PartTmpl::Own(Arc::new(t)));
            body_t.insert(body, tmpls.len() - 1);
        }
    }
    let k4 = part_kinds(kinds, pi, fl)?;
    assemble(fl, &k4, calls, leaf_at, &body_t, &mut v.items, 0, &tmpls);
    Ok(Part { v, tmpls })
}

/// Part `pi`'s word kinds for the reductions (a value word as an answer's; none: every word 3).
fn part_kinds(kinds: Option<&[u8]>, pi: usize, fl: &Flat) -> Result<Vec<u8>, String> {
    let k4: Vec<u8> = match kinds {
        Some(k) => k.iter().map(|&x| if x == 6 { 4 } else { x }).collect(),
        None => vec![3; fl.words.len()],
    };
    if k4.len() != fl.words.len() {
        return Err(format!("layout v3: part {pi}: kinds for another part"));
    }
    Ok(k4)
}

/// A K / C group's closed items over its leaves `fl`: per item its first repeat's words and its
/// deltas (repeat 1 - repeat 0), when the leaves are as many as the record's, every repeat's
/// bodies are its first repeat's and every item's words are affine in its repeats, exactly in
/// the integers; `None` otherwise (the group is then glue). The same on both sides: a function
/// of the leaves and the pinned record (the prover's body ids are not the records', so the
/// bodies are compared within the group only).
#[allow(clippy::type_complexity)]
fn closed_fit(fl: &Flat, c: &super::kcclose::KcClosed) -> Option<Vec<(Vec<u64>, Vec<i64>)>> {
    if fl.len() != c.leaves() {
        return None;
    }
    let mut out = Vec::with_capacity(c.items.len());
    let mut at = 0usize;
    for it in &c.items {
        let (per, n) = (it.per as usize, it.n as usize);
        let (a, b) = (fl.off[at] as usize, fl.off[at + per] as usize);
        let w0 = &fl.words[a..b];
        let delta: Vec<i64> = if n >= 2 {
            let b1 = fl.off[at + 2 * per] as usize;
            if b1 - b != b - a {
                return None;
            }
            w0.iter()
                .zip(&fl.words[b..b1])
                .map(|(x, y)| diff(*x, *y))
                .collect::<Option<_>>()?
        } else {
            vec![0; w0.len()]
        };
        for q in 1..n {
            if fl.bodies[at + q * per..at + (q + 1) * per] != fl.bodies[at..at + per] {
                return None;
            }
        }
        for q in 2..n {
            let s = fl.off[at + q * per] as usize;
            let e = fl.off[at + (q + 1) * per] as usize;
            if e - s != b - a {
                return None;
            }
            let ok = fl.words[s..e]
                .iter()
                .zip(w0)
                .zip(&delta)
                .all(|((y, x), d)| *y as i128 == *x as i128 + q as i128 * *d as i128);
            if !ok {
                return None;
            }
        }
        out.push((w0.to_vec(), delta));
        at += per * n;
    }
    Some(out)
}

/// A run of hint calls (leaves `lo..hi` of the group) as items: one call per affine run of one body
/// (template: the one leaf; its count and stride the run's). `stamped` holds the group's held calls
/// from there on and `shift` the held leaves before them: the run's held hints are taken from it.
fn hint_items<'g>(
    fl: &Flat,
    group: Option<&GroupPart>,
    (lo, hi): (usize, usize),
    (stamped, shift): (
        &mut std::iter::Peekable<std::slice::Iter<'g, super::stamp::CallPart>>,
        &mut usize,
    ),
    rom: RowsOf<'_>,
    (same_body, tmpls): (
        &mut WordMap<(Vec<u128>, Vec<u32>), usize>,
        &mut Vec<PartTmpl>,
    ),
    calls: &mut Vec<GCall>,
) -> Result<(), String> {
    let mut held: Vec<&super::stamp::CallPart> = Vec::new();
    while let Some(c) = stamped.next_if(|c| c.leaf < hi) {
        if c.leaf < lo || c.leaf + c.leaves() > hi || c.info.prep.leaves != 1 {
            return Err("layout v3: a held call across a hint run".into());
        }
        held.push(c);
    }
    let shift0 = *shift;
    *shift += held.iter().map(|c| c.leaves()).sum::<usize>();
    if let Some(g) = group.filter(|_| !held.is_empty()) {
        // Each leaf a piece of the run: the held runs, and the leaves between them one by one.
        let mut per: Vec<(u128, u32, Vec<u64>, Vec<i64>)> = Vec::new();
        let (mut at, mut sh) = (lo, shift0);
        let one = |at: usize, sh: usize| {
            let w = fl.words_of(at - sh).to_vec();
            let z = vec![0; w.len()];
            (fl.bodies[at - sh], 1, w, z)
        };
        for c in &held {
            per.extend((at..c.leaf).map(|k| one(k, sh)));
            let t = &c.info.tmpl;
            let w = c.info.lanes(g.f + c.a0, g.b3 + c.b3, g.b2 + c.b2, &[]);
            let mut d = vec![0; t.lane.len()];
            d[0] = i64::try_from(c.info.rec.addrs).map_err(|_| "a hint's addresses")?;
            let n = u32::try_from(c.n).map_err(|_| "a run past 2^32 hints")?;
            per.push((t.bodies[0], n, word_lanes(t, &w), d));
            at = c.leaf + c.leaves();
            sh += c.leaves();
        }
        per.extend((at..hi).map(|k| one(k, sh)));
        let mut m = Merger::default();
        for (body, n, w, d) in &per {
            m.push(*body, *n, w, d)?;
        }
        for e in m.finish()?.0 {
            let t = tmpl_of(&[e.body], &[0, e.base.len() as u32], rom)?;
            let ti = *same_body
                .entry((t.bodies.clone(), t.woff.clone()))
                .or_insert_with(|| {
                    tmpls.push(PartTmpl::Own(Arc::new(t)));
                    tmpls.len() - 1
                });
            calls.push(GCall {
                lo: 0,
                hi: e.count as usize,
                tmpl: Some(ti),
                run: Some(e.stride),
                stamp: Some(GStamp {
                    tmpl: ti,
                    kinds: (0..e.base.len()).map(|w| w.min(3) as u8).collect(),
                    lanes: e.base,
                }),
                shift: lo + e.first_seg,
            });
        }
        return Ok(());
    }
    let shift = shift0;
    let (lo, hi) = (lo - shift, hi - shift);
    if hi > fl.len() {
        return Err("layout v3: a hint call past its leaves".into());
    }
    let per: Vec<(u128, &[u64])> = (lo..hi).map(|k| (fl.bodies[k], fl.words_of(k))).collect();
    for e in affine_runs(&per, |p| p.0, |p| p.1) {
        let l = lo + e.first_seg;
        let t = piece_tmpl(fl, l, l + 1, rom)?;
        let ti = *same_body
            .entry((t.bodies.clone(), t.woff.clone()))
            .or_insert_with(|| {
                tmpls.push(PartTmpl::Own(Arc::new(t)));
                tmpls.len() - 1
            });
        calls.push(GCall {
            lo: l,
            hi: l + e.count as usize,
            tmpl: Some(ti),
            run: Some(e.stride),
            shift,
            ..Default::default()
        });
    }
    Ok(())
}

pub(crate) use super::super::full_check;

/// The first item where `a` and `b` differ: templates compare by their leaves and each item by its
/// words (a template may take its words from fewer lanes; the kinds only steer the reductions).
pub(crate) fn first_item_difference(a: &V3, b: &V3) -> Option<usize> {
    let mut same: std::collections::HashSet<(usize, usize)> = Default::default();
    for (i, (x, y)) in a.items.iter().zip(&b.items).enumerate() {
        let (s, t) = (&a.tmpls[x.tmpl], &b.tmpls[y.tmpl]);
        if !same.contains(&(x.tmpl, y.tmpl)) {
            if s.bodies != t.bodies || s.woff != t.woff || s.first != t.first || s.rows != t.rows {
                return Some(i);
            }
            same.insert((x.tmpl, y.tmpl));
        }
        let moved = |it: &It, t: &Tmpl| -> Vec<i64> {
            t.lane.iter().map(|&l| it.delta[l as usize]).collect()
        };
        if x.n != y.n
            || x.leaf0 != y.leaf0
            || x.per != y.per
            || word_lanes(s, &x.lanes) != word_lanes(t, &y.lanes)
            || moved(x, s) != moved(y, t)
        {
            return Some(i);
        }
    }
    (a.items.len() != b.items.len()).then_some(a.items.len().min(b.items.len()))
}

/// Part `pi`'s expansion holds the leaves its record counts: the part after it starts there.
fn held_to_record(pi: usize, leaves: usize, rec: &GroupRec) -> Result<(), String> {
    if leaves != rec.leaves() {
        return Err(format!(
            "layout v3: part {pi}'s record does not expand to its leaves: refused"
        ));
    }
    Ok(())
}

/// ★ The verifier's items over its walk, one part at a time on each thread: the part's leaves
/// expanded (a group in `direct` is not), its items made from them ([`part_items`]) and checked to
/// tile them and to expand to them exactly ([`check_tiles`]), then the leaves dropped, so no two
/// groups' leaves are held by one thread. A part starts at the leaf the one before it ends at, by the
/// records' leaf counts, which each expansion is held to: the parts' tilings are the program's.
/// Returns the items ([`l1_items_v3`]'s over every part's leaves) and the leaves checked word for word.
fn items_by_part(
    parts: &WalkParts,
    cuts: &[Option<&[V3Call]>],
    closed: &[Option<Arc<super::kcclose::KcClosed>>],
    direct: Vec<Option<Vec<super::kcclose::DirectItem>>>,
    reds: &super::kcclose::Reduced,
    rom: RowsOf<'_>,
) -> Result<(V3, usize), String> {
    let n = parts.groups.len();
    if [cuts.len(), closed.len(), direct.len()] != [n; 3] {
        return Err(format!(
            "layout v3: {} cuts, {} closed lists and {} direct ones for {n} groups",
            cuts.len(),
            closed.len(),
            direct.len()
        ));
    }
    let mut jobs = Vec::with_capacity(n + 2);
    jobs.push((0, 0, None));
    let mut at = parts.front.len();
    for (gi, (g, d)) in parts.groups.iter().zip(direct).enumerate() {
        jobs.push((gi + 1, at, d));
        at += g.leaves();
    }
    jobs.push((n + 1, at, None));
    let made: Vec<(Part, usize)> = jobs
        .into_par_iter()
        .map(|(pi, from, d)| {
            let group = pi.checked_sub(1).and_then(|g| parts.groups.get(g));
            let mut own = Flat::default();
            // The front's and the tail's words are outside cells; a group built from its record's
            // closed items is held, not expanded.
            let (fl, held, kinds) = match group {
                None if pi == 0 => (&parts.front, 0, vec![3; parts.front.words.len()]),
                None => (&parts.tail, 0, vec![3; parts.tail.words.len()]),
                Some(g) if d.is_some() => {
                    own.off.push(0);
                    (&own, g.rec.leaves(), Vec::new())
                }
                Some(g) => {
                    expand_group(g, parts.front_end, false, &mut own);
                    held_to_record(pi, own.len(), &g.rec)?;
                    (&own, 0, super::pcut::word_kinds(&g.rec))
                }
            };
            if kinds.len() != fl.words.len() {
                return Err("layout v3: a group's recipe kinds do not cover its words".into());
            }
            let part = part_items(
                (pi, group.is_some(), fl, from),
                cuts,
                closed,
                d,
                &parts.groups,
                Some(reds),
                Some(&kinds),
                rom,
            )?;
            let n = check_tiles(&part.v.items, &part.tmpls, &[(pi, fl, held, group)], from)?;
            Ok((part, n))
        })
        .collect::<Result<_, String>>()?;
    let checked = made.iter().map(|m| m.1).sum();
    Ok((
        merge_parts(made.into_iter().map(|m| m.0).collect())?,
        checked,
    ))
}

/// ★ The verifier's layout v3 of level 1 from its walk: each word's recipe kind (the front and the
/// tail: outside cells), the groups' cuts the walk
/// collected from its own F / W / P emissions ([`super::pcut::live_cut`]; a cut whose leaf count
/// is not its group's is refused), the items checked to expand to the walk's
/// leaves exactly (refused otherwise), a group's leaves at a time ([`items_by_part`]), and their
/// reductions. Diagnostic `DBV_CROSS=1`: the
/// prover's cuts ([`super::pcut::closed_cuts_v3`]) recomputed and required equal, call for call.
/// Returns the items and a line of stage timings.
pub(crate) fn verifier_v3(
    plan: &WhirBlockPlan,
    of: PartsOf,
    table: &'static ShapeTable,
    v2: &units::V2,
    rom: &RomMap,
    workers: usize,
    shipped: Option<&'static crate::lfm::kc_bundle::KcBundle>,
) -> Result<(V3, String), String> {
    let parts = v2
        .parts
        .as_ref()
        .ok_or("layout v3: the units hold no walk")?;
    // K / C groups: their release macro's closed items by key (as the prover finds them); one
    // whose ADMITTED record is that macro record (the same `Arc`, the walk's memo) is built
    // directly from it, no leaf expanded ([`super::kcclose::direct_fit`]).
    let t = Instant::now();
    let kc = super::kcclose::kc_groups(plan, of)?;
    if kc.len() != parts.keys.len() || kc.len() != parts.groups.len() {
        return Err("layout v3: the walk's keys are not its groups'".into());
    }
    let keys: Vec<Option<&String>> = parts
        .keys
        .iter()
        .zip(&kc)
        .map(|(k, &is)| is.then_some(k))
        .collect();
    let lib = super::kcclose::closed_lib()?.ok_or(
        "layout v3 pages each K / C group by its release macro's closed items: no release \
         macros given: refused",
    )?;
    let before = lib.made();
    // `shipped`: the K / C bundle the walk's pin put in its context; its items, when it holds a
    // record's, are checked like a search's.
    let closed = super::kcclose::closed_of(&keys, shipped)?;
    let reds = lib.reduced(&closed)?;
    let now = lib.made();
    // The full check also resolves every word of each item, to hold its class's reduction to them.
    let words = full_check();
    let direct: Vec<Option<Vec<super::kcclose::DirectItem>>> = parts
        .groups
        .par_iter()
        .zip(&v2.preps)
        .zip(&closed)
        .map(|((g, p), c)| match c {
            Some(c) if g.cut.is_none() && c.is_of(&g.rec) && p.in_range(g, parts.front_end) => {
                let Some(mut d) = super::kcclose::direct_red(c, &reds, g, parts.front_end) else {
                    return Ok(None);
                };
                if words {
                    let full = super::kcclose::direct_fit(c, g, parts.front_end)
                        .ok_or("layout v3: a K / C group in range whose items do not resolve")?;
                    for ((it, d), w) in c.items.iter().zip(&mut d).zip(full) {
                        let r = reds.red_of(d.class.ok_or("layout v3: an item of no class")?);
                        let moved = if r.dfold { &r.delta } else { &d.delta };
                        if r.lanes(&d.red) != w.lanes || (it.n >= 2 && *moved != w.delta) {
                            return Err(
                                "layout v3: a K / C item's reduction is not its words'".to_string()
                            );
                        }
                        d.lanes = w.lanes;
                        d.delta = w.delta;
                    }
                }
                Ok(Some(d))
            }
            _ => Ok(None),
        })
        .collect::<Result<_, String>>()?;
    let closed_ms = t.elapsed().as_secs_f64() * 1e3;
    // Each group's leaves by its record (a group's expansion is held to them below).
    let leaves: Vec<usize> = parts.groups.iter().map(GroupPart::leaves).collect();
    let raw: Vec<&Option<(usize, Vec<V3Call>)>> = parts.groups.iter().map(|g| &g.cut).collect();
    let cuts = super::pcut::fit_cuts(&raw, &leaves)?;
    let (cut_groups, cut_calls, cut_digest) = (
        cuts.iter().flatten().count(),
        cuts.iter().flatten().map(|c| c.len()).sum::<usize>(),
        super::pcut::cuts_digest(raw.iter().copied()),
    );
    let full_check = full_check();
    let cross = if full_check && let Some(rel) = super::super::super::kc_bundle::release_pieces()? {
        let (prover, ms) = super::pcut::closed_cuts_v3(plan, of, table, rel, workers)?;
        if prover.len() != raw.len() {
            return Err(format!(
                "layout v3: the prover's cuts cover {} groups, the walk's {}: refused",
                prover.len(),
                raw.len()
            ));
        }
        for (u, (p, w)) in prover.iter().zip(&raw).enumerate() {
            if p != *w {
                let at = match (p, w) {
                    (Some(p), Some(w)) => {
                        p.1.iter()
                            .zip(&w.1)
                            .position(|(a, b)| a != b)
                            .unwrap_or(p.1.len().min(w.1.len()))
                    }
                    _ => 0,
                };
                return Err(format!(
                    "layout v3: group {u}'s cut differs between the prover ({:?} leaves, {:?} \
                     calls) and the walk ({:?} leaves, {:?} calls), first at call {at}: refused",
                    p.as_ref().map(|c| c.0),
                    p.as_ref().map(|c| c.1.len()),
                    w.as_ref().map(|c| c.0),
                    w.as_ref().map(|c| c.1.len()),
                ));
            }
        }
        format!(" | DBV CROSS cuts: prover == walk ({ms:.1} ms)")
    } else {
        String::new()
    };
    let t = Instant::now();
    let rows_of = rom_rows(rom);
    let (mut v, checked) = items_by_part(parts, &cuts, &closed, direct, &reds, &rows_of)?;
    let items_ms = t.elapsed().as_secs_f64() * 1e3;
    // The full check (the gates' and tests' arm, [`FULL_CHECK`]; diagnostic `DBV_CROSS=1`): the
    // items built from the walk's own leaves, its records and stamped templates expanded (no direct
    // build), must be these items, template for template, and these items must expand to every leaf.
    // That those are the emitted leaves is the full-emission walk's check
    // ([`super::full_emission`]).
    let full = if full_check {
        let t = Instant::now();
        let all = expand_parts(parts, workers, &mut Stats::default());
        let w = l1_items_v3(&all, &cuts, &closed, Vec::new(), &[], None, None, &rows_of)?;
        if let Some(at) = first_item_difference(&w, &v) {
            return Err(format!(
                "layout v3: the direct items differ from the items of the expanded leaves at \
                 item {at} ({} vs {} items, {} vs {} templates): refused",
                v.items.len(),
                w.items.len(),
                v.tmpls.len(),
                w.tmpls.len()
            ));
        }
        let all_checked = v.check_expansion(&all)?;
        format!(
            " | FULL CHECK: direct items == the items of the records' and templates' own \
             expansion, {all_checked} leaves EQUAL ({:.1} ms)",
            t.elapsed().as_secs_f64() * 1e3
        )
    } else {
        String::new()
    };
    let t = Instant::now();
    let made: Vec<(usize, &Red)> = v
        .classes
        .iter()
        .map(|&(ti, x)| (ti, reds.red_of(x)))
        .collect();
    v.reds = reductions_but(&mut v.items, &v.tmpls, &made, true);
    let red_ms = t.elapsed().as_secs_f64() * 1e3;
    let line = format!(
        "walk cuts ({cut_groups} groups cut, {cut_calls} calls, \
         digest {cut_digest}) | \
         kc records {closed_ms:.1} ms ({} records closed now ({} shipped) in {:.1} CPU ms; {} K / C \
         groups closed, {} of them direct, {} not fitting) | \
         items {items_ms:.1} ms, a group's leaves expanded and checked with it ({} items, {} \
         templates, {checked} leaves EQUAL) | reductions {red_ms:.1} ms{cross}{full}",
        now.records - before.records,
        now.shipped - before.shipped,
        now.ms.iter().sum::<f64>() - before.ms.iter().sum::<f64>(),
        v.kc.0,
        v.direct,
        v.kc.1,
        v.items.len(),
        v.tmpls.len()
    );
    Ok((v, line))
}

/// ★ The prover's layout v3 of level 1 over its own leaves (`per`: each leaf's template, words,
/// rows per chip, program order): the parts the verifier's walk has (the front, each group's
/// unit, the tail; no leaf between two units), the cuts checked against the units ([`super::pcut::fit_cuts`]),
/// the items ([`l1_items_v3`], each template's rows its leaves'). Returns each item as (first
/// leaf, leaves per repeat, rows per repeat, repeats) for [`super::super::page_order_v3`].
#[allow(clippy::type_complexity)]
pub(crate) fn prover_v3_items(
    per: &[(u128, Vec<u64>, [u32; NUM_CHIPS])],
    units: &[(usize, usize)],
    raw: super::pcut::RawCuts,
    keys: &[Option<String>],
    by: super::super::PagedBy,
    body_ids: impl FnOnce(Vec<(u128, usize)>) -> BodyIds,
) -> Result<Vec<(usize, usize, [u64; NUM_CHIPS], u32)>, String> {
    for w in units.windows(2) {
        if w[0].1 != w[1].0 {
            return Err("layout v3: leaves between two groups".into());
        }
    }
    let first = units.first().map_or(per.len(), |u| u.0);
    let last = units.last().map_or(first, |u| u.1);
    let flat_of = |a: usize, b: usize| {
        let mut f = Flat::default();
        f.off.push(0);
        for p in &per[a..b] {
            f.bodies.push(p.0);
            f.words.extend_from_slice(&p.1);
            f.off.push(f.words.len() as u32);
        }
        f
    };
    let mut parts: Vec<Flat> = Vec::with_capacity(units.len() + 2);
    parts.push(flat_of(0, first));
    parts.extend(
        units
            .par_iter()
            .map(|&(a, b)| flat_of(a, b))
            .collect::<Vec<_>>(),
    );
    parts.push(flat_of(last, per.len()));
    let leaves: Vec<usize> = units.iter().map(|u| u.1 - u.0).collect();
    let refs: Vec<&Option<(usize, Vec<V3Call>)>> = raw.iter().collect();
    let cuts = super::pcut::fit_cuts(&refs, &leaves)?;
    let mut rows: HashMap<u128, [u32; NUM_CHIPS]> = HashMap::new();
    let mut firsts: Vec<(u128, usize)> = Vec::new();
    for (k, p) in per.iter().enumerate() {
        let held = *rows.entry(p.0).or_insert_with(|| {
            firsts.push((p.0, k));
            p.2
        });
        if held != p.2 {
            return Err(format!(
                "layout v3: template {:032x} with two row counts",
                p.0
            ));
        }
    }
    let rows_of = |b: u128| rows.get(&b).copied();
    let closed = super::kcclose::closed_of(keys, None)?;
    let v = l1_items_v3(
        &parts,
        &cuts,
        &closed,
        Vec::new(),
        &[],
        None,
        None,
        &rows_of,
    )?;
    eprintln!(
        "PAGED L1 V3 KC: {} K / C groups closed, {} not fitting ({} K / C keys, {} held); {} items",
        v.kc.0,
        v.kc.1,
        keys.iter().flatten().count(),
        closed.iter().flatten().count(),
        v.items.len()
    );
    let out = v
        .items
        .iter()
        .map(|it| {
            let t = &v.tmpls[it.tmpl];
            (it.leaf0, t.bodies.len(), t.rows, it.n)
        })
        .collect();
    if by == super::super::PagedBy::Verifier {
        return Ok(out);
    }
    let rel = super::super::super::kc_bundle::release_pieces()?;
    let ids = body_ids(firsts);
    #[cfg(test)]
    let fails = FAIL_NEXT_CHECK.swap(false, std::sync::atomic::Ordering::SeqCst);
    checks().push(std::thread::spawn(move || {
        #[cfg(test)]
        if fails {
            return Err("failed by a test".into());
        }
        prover_check(&v, &parts, &raw, rel, ids)
    }));
    Ok(out)
}

/// The release's id of each leaf body the prover names by its own digest, made on the check's thread.
pub(crate) type BodyIds = Box<dyn FnOnce() -> HashMap<u128, u128> + Send>;

type Check = std::thread::JoinHandle<Result<String, String>>;

/// The prover's full checks running beside its proofs ([`prover_check`]).
static CHECKS: Mutex<Vec<Check>> = Mutex::new(Vec::new());

fn checks() -> std::sync::MutexGuard<'static, Vec<Check>> {
    CHECKS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// ★ The prover's full check of layout v3, on a thread of its own beside the proof: its items expand
/// to every real leaf of level 1 word for word, and every call the verifier stamps from the pinned
/// release has its template's leaves at one interface ([`super::stamp::Stamp::stands_for`]). The
/// verifier takes both from the release without expanding a leaf. A file with other items is refused by
/// every verifier. One whose template alone differs is refused by a verifier without a second pass
/// (`levels::with_second_pass`), so this prover hands out neither.
fn prover_check(
    v: &V3,
    parts: &[Flat],
    raw: &super::pcut::RawCuts,
    rel: Option<&'static super::super::super::builder::kc_piece::PieceRelease>,
    ids: BodyIds,
) -> Result<String, String> {
    let t = Instant::now();
    let leaves = v.check_expansion(parts)?;
    let items_ms = t.elapsed().as_secs_f64() * 1e3;
    let ids = ids();
    let (mut calls, mut stamped) = (0usize, 0usize);
    for (g, (cut, fl)) in raw.iter().zip(&parts[1..]).enumerate() {
        for c in cut.iter().flat_map(|c| &c.1).filter(|c| !c.hint) {
            calls += 1;
            if let Some(s) = rel.and_then(|r| r.stamp_by_digest(&c.key)) {
                s.stands_for(fl, c.lo, c.hi, &ids).map_err(|e| {
                    format!(
                        "group {g}'s call at leaf {} is not its pinned template {}: {e}",
                        c.lo,
                        super::super::super::kc_bundle::hex(&c.key)
                    )
                })?;
                stamped += 1;
            }
        }
    }
    Ok(format!(
        "{leaves} leaves EQUAL to the items ({items_ms:.1} ms), {stamped} of {calls} piece calls \
         their template's leaves ({:.1} ms in all, on a thread beside the proof)",
        t.elapsed().as_secs_f64() * 1e3
    ))
}

/// Waits for the full checks begun ([`prover_check`]): an error names the first that failed. The
/// prover hands out no proof before it.
pub(crate) fn join_prover_checks() -> Result<(), String> {
    let t = Instant::now();
    let all = std::mem::take(&mut *checks());
    for c in all {
        let line = c
            .join()
            .map_err(|_| "the full check stopped".to_string())
            .and_then(|r| r)
            .map_err(|e| {
                format!("layout v3 (the prover's check beside its proof): {e}: refused")
            })?;
        eprintln!(
            "PAGED L1 V3 CHECK: {line}; waited {:.1} ms",
            t.elapsed().as_secs_f64() * 1e3
        );
    }
    Ok(())
}

/// Forgets the checks of an attempt that was given up: their proof leaves nowhere, and the next
/// proof would join them as its own.
pub(crate) fn forget_prover_checks() {
    drop(std::mem::take(&mut *checks()));
}

#[cfg(test)]
#[path = "sched2_items_testkit.rs"]
mod testkit;
#[cfg(test)]
pub(crate) use testkit::*;

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    use super::units::tests::{Case, Rng};

    /// Two lists of items are one, field for field, over equal templates.
    fn same_items(v: &V3, w: &V3) {
        let of = |i: &It| {
            let words = (i.lanes.clone(), i.delta.clone(), i.kinds.clone());
            ((i.tmpl, i.n, i.leaf0, i.per), words, i.red.clone())
        };
        assert_eq!(v.items.len(), w.items.len());
        assert!(v.items.iter().zip(&w.items).all(|(a, b)| of(a) == of(b)));
        assert!(
            v.tmpls.len() == w.tmpls.len() && v.tmpls.iter().zip(&w.tmpls).all(|(a, b)| a == b)
        );
        assert!(v.classes == w.classes && (v.kc, v.direct) == (w.kc, w.direct));
    }

    /// The case's items as [`verifier_v3`] makes them, each group by one of its four ways: its
    /// record's closed items from the class reductions, the same over its expanded leaves, a cut
    /// (calls of one length, or hint calls), glue; `free` as [`reductions_but`]'s. Returns how many groups
    /// took each.
    pub(crate) fn v3_of_case(k: &Case, g: &mut Rng, free: bool) -> (V3, [usize; 4]) {
        let parts = k.v.parts.as_ref().expect("the walk");
        let mut recs: Vec<Arc<GroupRec>> = Vec::new();
        let mut ways = Vec::new();
        let mut took = [0usize; 4];
        for p in &parts.groups {
            recs.push(Arc::clone(&p.rec));
            let w = [0, 0, 1, 2, 2, 3][g.below(6) as usize];
            took[w] += 1;
            ways.push(w);
        }
        let of = recs.clone();
        let lib = super::kcclose::ClosedLib::new(move |key| {
            // One key a record, so the groups of one record share its closed items.
            Some(Ok(Arc::clone(&of[key.parse::<usize>().ok()?])))
        });
        let closed: Vec<Option<Arc<super::kcclose::KcClosed>>> = (0..recs.len())
            .map(|i| {
                let first = recs.iter().position(|r| Arc::ptr_eq(r, &recs[i])).unwrap();
                (ways[i] <= 1).then(|| lib.get(&first.to_string()).expect("closes").expect("held"))
            })
            .collect();
        let reds = lib.reduced(&closed).expect("reduced");
        let direct_of = || -> Vec<Option<Vec<super::kcclose::DirectItem>>> {
            let of = |i: usize| {
                let p = &parts.groups[i];
                let c = closed[i].as_ref().filter(|_| ways[i] == 0)?;
                assert!(c.is_of(&p.rec) && k.v.preps[i].in_range(p, parts.front_end));
                Some(super::kcclose::direct_red(c, &reds, p, parts.front_end).expect("resolves"))
            };
            (0..recs.len()).map(of).collect()
        };
        let direct = direct_of();
        let is: Vec<bool> = direct.iter().map(Option::is_some).collect();
        let flats = expand_parts_where(parts, 1, &mut Stats::default(), &|i| !is[i], false);
        let n = flats.len();
        let mut held = vec![0usize; n];
        let mut kinds = vec![vec![3u8; flats[0].words.len()]];
        for (i, p) in parts.groups.iter().enumerate() {
            if is[i] {
                held[i + 1] = p.rec.leaves();
                kinds.push(Vec::new());
            } else {
                kinds.push(super::pcut::word_kinds(&p.rec));
            }
        }
        kinds.push(vec![3; flats[n - 1].words.len()]);
        let cuts: Vec<Option<Vec<V3Call>>> = (0..recs.len())
            .map(|i| {
                let (fl, per) = (&flats[i + 1], 1 + g.below(3) as usize);
                (ways[i] == 2).then(|| {
                    let mut out = Vec::new();
                    let mut at = g.below(3) as usize;
                    while at + per <= fl.len() {
                        let mut h = Fh(7, per as u64);
                        for b in &fl.bodies[at..at + per] {
                            h.u(*b as u64);
                        }
                        let mut key = [0u8; 32];
                        key[..16].copy_from_slice(&h.fin().to_le_bytes());
                        out.push(V3Call {
                            lo: at,
                            hi: at + per,
                            key,
                            hint: g.below(5) == 0,
                        });
                        at += per + usize::from(g.below(6) == 0);
                    }
                    out
                })
            })
            .collect();
        let cuts: Vec<Option<&[V3Call]>> = cuts.iter().map(|c| c.as_deref()).collect();
        let rows = rom_rows(&k.rom);
        let mut v = l1_items_v3(
            &flats,
            &cuts,
            &closed,
            direct,
            &parts.groups,
            Some(&reds),
            Some(&kinds),
            &rows,
        )
        .expect("the items");
        let checked = v
            .check_expansion_held(&flats, &held, &parts.groups)
            .expect("the tiling");
        // One part at a time, as the verifier makes and checks them: the same items.
        let (w, n) = items_by_part(parts, &cuts, &closed, direct_of(), &reds, &rows)
            .expect("the items by part");
        assert_eq!(n, checked);
        same_items(&v, &w);
        // Lists of another length than the groups are refused by both.
        if let Some((_, fewer)) = cuts.split_last() {
            let e = items_by_part(parts, fewer, &closed, direct_of(), &reds, &rows).err();
            assert!(e.expect("refused").contains("direct ones for"));
            let (d, gs) = (direct_of(), &parts.groups[..]);
            let e = l1_items_v3(&flats, fewer, &closed, d, gs, Some(&reds), None, &rows).err();
            assert!(e.expect("refused").contains("closed lists for"));
        }
        let made: Vec<(usize, &Red)> = v
            .classes
            .iter()
            .map(|&(ti, x)| (ti, reds.red_of(x)))
            .collect();
        v.reds = reductions_but(&mut v.items, &v.tmpls, &made, free);
        (v, took)
    }

    /// Items over templates whose words share lanes at offsets (as the stamped templates' do), with
    /// any kinds; and their leaves by the definition.
    pub(crate) fn shared_lanes(rom: &RomMap, g: &mut Rng) -> (V3, Vec<(u128, Vec<u64>)>) {
        let mut v = V3::default();
        let rows = rom_rows(rom);
        for _ in 0..1 + g.below(3) {
            let bodies: Vec<u128> = (0..1 + g.below(4))
                .map(|_| 100 + u128::from(g.below(6)))
                .collect();
            let mut woff = vec![0u32];
            for b in &bodies {
                woff.push(woff.last().unwrap() + rom[b].n_words);
            }
            let mut t = tmpl_of(&bodies, &woff, &rows).expect("a template");
            t.nl = 1 + g.below(6) as usize;
            for (l, o) in t.lane.iter_mut().zip(&mut t.cst_off) {
                *l = g.below(t.nl as u64) as u32;
                *o = if g.below(3) == 0 {
                    0
                } else {
                    g.below(1 << 40) as i64 - (1 << 39)
                };
            }
            v.tmpls.push(Arc::new(t));
        }
        // Per template: kinds, and each lane's gap from a shared base (so some lanes are related).
        let shape: Vec<Vec<(u8, u64)>> = v
            .tmpls
            .iter()
            .map(|t| {
                (0..t.nl)
                    .map(|_| (g.below(6) as u8, g.below(1 << 41)))
                    .collect()
            })
            .collect();
        let (mut leaves, mut at) = (Vec::new(), 0usize);
        for _ in 0..1 + g.below(12) {
            let ti = g.below(v.tmpls.len() as u64) as usize;
            let t = Arc::clone(&v.tmpls[ti]);
            let most = [1, 3, 9][g.below(3) as usize];
            let n = 1 + g.below(most) as u32;
            let base = (1u64 << 62) + g.below(1 << 61);
            let (loose, step) = (g.below(3) == 0, g.below(1 << 50) as i64 - (1 << 49));
            let lanes: Vec<u64> = shape[ti]
                .iter()
                .map(|&(_, gap)| {
                    if loose && g.below(3) == 0 {
                        g.below(1 << 61) + (1 << 62)
                    } else {
                        base + gap
                    }
                })
                .collect();
            let delta: Vec<i64> = (0..t.nl)
                .map(|l| match (n, g.below(4)) {
                    (1, _) => 0,
                    (_, 0) if loose => step,
                    _ => 3 - l as i64,
                })
                .collect();
            for q in 0..i128::from(n) {
                for (j, b) in t.bodies.iter().enumerate() {
                    let w = (t.woff[j] as usize..t.woff[j + 1] as usize).map(|i| {
                        let l = t.lane[i] as usize;
                        let x = i128::from(lanes[l]) + q * i128::from(delta[l]);
                        u64::try_from(x + i128::from(t.cst_off[i])).expect("a word")
                    });
                    leaves.push((*b, w.collect()));
                }
            }
            v.items.push(It {
                tmpl: ti,
                n,
                lanes,
                delta,
                leaf0: at,
                per: t.bodies.len(),
                kinds: shape[ti].iter().map(|x| x.0).collect(),
                red: Vec::new(),
            });
            at += t.bodies.len() * n as usize;
        }
        v.reds = reductions(&mut v.items, &v.tmpls);
        (v, leaves)
    }

    /// Two parts' leaves (front and tail; no group): `n` leaves of one body, words affine.
    fn parts(n: usize) -> Vec<Flat> {
        let mut front = Flat::default();
        for k in 0..n as u64 {
            front.push(7, &[100 + 3 * k, 5, 9]);
        }
        let mut tail = Flat::default();
        tail.push(8, &[1]);
        vec![front, tail]
    }

    /// ★ Layout v3's items expand to the walk's leaves exactly, and one word or body changed in
    /// the leaves is refused (the verifier's schedule check, fatal).
    #[test]
    fn a_changed_leaf_is_refused_by_the_expansion_check() {
        let rows = |b: u128| match b {
            7 => Some([1; NUM_CHIPS]),
            8 => Some([2; NUM_CHIPS]),
            _ => None,
        };
        let mut fl = parts(6);
        let v = l1_items_v3(&fl, &[], &[], Vec::new(), &[], None, None, &rows).expect("the items");
        assert_eq!(v.check_expansion(&fl), Ok(7));
        assert_eq!(v.totals().unwrap()[0], 6 + 2);
        fl[0].words[3] += 1;
        let e = v.check_expansion(&fl).unwrap_err();
        assert!(e.contains("vs the walk's"), "{e}");
        fl[0].words[3] -= 1;
        fl[1].bodies[0] = 9;
        let e = v.check_expansion(&fl).unwrap_err();
        assert!(e.contains("another body"), "{e}");
        // A leaf template the rows do not hold is refused, not a panic.
        let e = l1_items_v3(&fl, &[], &[], Vec::new(), &[], None, None, &rows)
            .err()
            .expect("refused");
        assert!(e.contains("is not in the key"), "{e}");
    }

    /// ★ A part's items are checked against its own leaves from its own first leaf: one word, one repeat
    /// more or fewer, or another first leaf is refused with no other part in sight. And what was checked
    /// over a part's own templates holds of the joined list: a one-leaf template that another part made
    /// otherwise is refused, not replaced.
    #[test]
    fn a_changed_part_is_refused_on_its_own() {
        let rows = |b: u128| [7, 8].contains(&b).then_some([1; NUM_CHIPS]);
        let fl = parts(6);
        let made = |pi: usize, fl: &Flat, at: usize| {
            part_items((pi, false, fl, at), &[], &[], None, &[], None, None, &rows).unwrap()
        };
        let check = |p: &Part, pi: usize, at: usize| {
            check_tiles(&p.v.items, &p.tmpls, &[(pi, &fl[pi], 0, None)], at)
        };
        assert_eq!(check(&made(0, &fl[0], 0), 0, 0), Ok(6));
        assert_eq!(check(&made(1, &fl[1], 6), 1, 6), Ok(1));
        let refused = |r: Result<usize, String>, why: &str| {
            let e = r.expect_err(why);
            assert!(e.contains(why), "{e}");
        };
        refused(check(&made(1, &fl[1], 6), 1, 5), "starts at leaf 6, not 5");
        let changed = |edit: &dyn Fn(&mut It)| {
            let mut p = made(0, &fl[0], 0);
            assert_eq!(p.v.items.len(), 1);
            edit(&mut p.v.items[0]);
            check(&p, 0, 0)
        };
        refused(changed(&|i| i.lanes[1] += 1), "vs the walk's");
        refused(changed(&|i| i.n += 1), "runs past the leaves");
        refused(changed(&|i| i.n -= 1), "the items hold 5 leaves");

        let mut short = Flat::default();
        short.push(7, &[100, 5]);
        let joined = |last: &Flat| merge_parts(vec![made(0, &fl[0], 0), made(1, last, 6)]);
        assert_eq!(joined(&fl[1]).unwrap().tmpls.len(), 2);
        assert_eq!(joined(&fl[0]).unwrap().tmpls.len(), 1);
        let e = joined(&short).err().expect("refused");
        assert!(e.contains("different templates of the leaf"), "{e}");
    }

    /// ★ What the checks of one part and of the join refuse, a check over the whole program refuses too:
    /// neither is a new reason to refuse a statement. Two parts' templates of one leaf with other word
    /// counts: the tiling over the joined list. An expansion short of its record's count: the cut's
    /// leaf count where the group has one, and the items' rows, which are held to the shape's.
    #[test]
    fn a_parts_refusals_are_the_whole_programs() {
        let rows = |b: u128| [7, 8].contains(&b).then_some([1; NUM_CHIPS]);
        let made = |pi: usize, fl: &Flat, at: usize| {
            part_items((pi, false, fl, at), &[], &[], None, &[], None, None, &rows).unwrap()
        };
        let mut short = Flat::default();
        short.push(7, &[100, 5]);
        let fl = [parts(6).remove(0), short];
        let ps = || [made(0, &fl[0], 0), made(1, &fl[1], 6)];
        for (pi, p) in ps().iter().enumerate() {
            let own = [(pi, &fl[pi], 0, None)];
            check_tiles(&p.v.items, &p.tmpls, &own, 6 * pi).expect("each part is its own leaves");
        }
        let e = merge_parts(ps().into()).err().expect("refused");
        assert!(e.contains("different templates of the leaf"), "{e}");
        // The list as it was joined: the leaf's one template is the first part's.
        let [a, b] = ps();
        let first = a.tmpls[0].as_ref().clone();
        let whole = V3 {
            items: a.v.items.into_iter().chain(b.v.items).collect(),
            tmpls: vec![Arc::new(first)],
            ..V3::default()
        };
        let e = whole.check_expansion(&fl).unwrap_err();
        assert!(e.contains("another body"), "{e}");

        let rec = super::kcclose::test_rec(3);
        let n = rec.leaves();
        assert_eq!(held_to_record(1, n, &rec), Ok(()));
        for leaves in [n - 1, n + 1] {
            let e = held_to_record(1, leaves, &rec).unwrap_err();
            assert!(e.contains("does not expand to its leaves"), "{e}");
            let e = super::pcut::fit_cuts(&[&Some((n, Vec::new()))], &[leaves]).unwrap_err();
            assert!(e.contains(&format!("cut has {n} leaves")), "{e}");
        }
        let totals = |n: usize| {
            let fl = parts(n);
            let v = l1_items_v3(&fl, &[], &[], Vec::new(), &[], None, None, &rows).unwrap();
            v.totals().unwrap()
        };
        assert_ne!(totals(5), totals(6));
    }

    /// ★ M1 step 2: a held part (a K / C group built directly from its admitted record, its leaves
    /// not expanded) is still tiled by the items: the items pass with the part held, and a changed
    /// item of the held part (one repeat more, another first leaf) or another leaf count of the
    /// held part is refused by the tiling check.
    #[test]
    fn a_changed_item_of_a_held_group_is_refused_by_the_tiling_check() {
        let rows = |b: u128| match b {
            7 | 9 => Some([1; NUM_CHIPS]),
            8 => Some([2; NUM_CHIPS]),
            _ => None,
        };
        let mut fl = parts(6);
        let mut g = Flat::default();
        for k in 0..4u64 {
            g.push(9, &[500 + k, 1]);
        }
        fl.insert(1, g);
        let v =
            l1_items_v3(&fl, &[None], &[], Vec::new(), &[], None, None, &rows).expect("the items");
        assert_eq!(v.check_expansion(&fl), Ok(11));
        let mut held_parts = fl.clone();
        held_parts[1] = Flat::default();
        held_parts[1].off.push(0);
        let held = [0, 4, 0];
        assert_eq!(v.check_expansion_held(&held_parts, &held, &[]), Ok(7));
        let gi = v
            .items
            .iter()
            .position(|it| it.leaf0 == 6)
            .expect("the group's item");
        let mut m = V3 {
            items: v.items.iter().map(clone_it).collect(),
            tmpls: v.tmpls.clone(),
            ..V3::default()
        };
        m.items[gi].n += 1;
        let e = m.check_expansion_held(&held_parts, &held, &[]).unwrap_err();
        assert!(e.contains("runs past its part"), "{e}");
        m.items[gi].n -= 1;
        m.items[gi].leaf0 += 1;
        let e = m.check_expansion_held(&held_parts, &held, &[]).unwrap_err();
        assert!(e.contains("starts at leaf"), "{e}");
        m.items[gi].leaf0 -= 1;
        let e = m
            .check_expansion_held(&held_parts, &[0, 5, 0], &[])
            .unwrap_err();
        assert!(e.contains("the items hold"), "{e}");
        // A held part with leaves of its own is refused.
        assert!(m.check_expansion_held(&fl, &held, &[]).is_err());
    }

    fn clone_it(it: &It) -> It {
        It {
            tmpl: it.tmpl,
            n: it.n,
            lanes: it.lanes.clone(),
            delta: it.delta.clone(),
            leaf0: it.leaf0,
            per: it.per,
            kinds: it.kinds.clone(),
            red: it.red.clone(),
        }
    }

    fn random_point(n: usize, g: &mut Rng) -> Vec<FEE> {
        (0..n)
            .map(|_| FEE::new([FE::from(g.word()), FE::from(g.next()), FE::from(g.word())]))
            .collect()
    }

    /// [`reductions_but`] as it was made before, lane by lane over a template's items: the
    /// reference.
    fn reductions_by_lane(
        items: &mut [It],
        tmpls: &[impl AsRef<Tmpl>],
        made: &[(usize, &Red)],
    ) -> Vec<Red> {
        let mut held: Vec<Option<&Red>> = vec![None; tmpls.len()];
        for &(ti, r) in made {
            held[ti] = Some(r);
        }
        let mut of: Vec<Vec<usize>> = vec![Vec::new(); tmpls.len()];
        for (i, it) in items.iter().enumerate() {
            if held[it.tmpl].is_none() {
                of[it.tmpl].push(i);
            }
        }
        let mut reds = Vec::with_capacity(tmpls.len());
        for (ti, its) in of.iter().enumerate() {
            if let Some(r) = held[ti] {
                reds.push(r.clone());
                continue;
            }
            let nl = tmpls[ti].as_ref().nl;
            if its.is_empty() {
                reds.push(Red {
                    map: vec![RL::Const(0); nl],
                    nred: 0,
                    dfold: true,
                    delta: vec![0; nl],
                });
                continue;
            }
            let f = &items[its[0]];
            let mut map = Vec::with_capacity(nl);
            let mut nred = 0u32;
            let mut anchor: [Option<(usize, u32)>; 3] = [None; 3];
            for l in 0..nl {
                let k = f.kinds[l];
                let same_kind = its.iter().all(|&i| items[i].kinds[l] == k);
                let rule = if !same_kind || k == 3 {
                    None
                } else if k <= 2 {
                    match anchor[k as usize] {
                        None => {
                            anchor[k as usize] = Some((l, nred));
                            None
                        }
                        Some((a, ra)) => {
                            let c = diff(f.lanes[a], f.lanes[l]);
                            match c {
                                Some(c)
                                    if its.iter().all(|&i| {
                                        diff(items[i].lanes[a], items[i].lanes[l]) == Some(c)
                                    }) =>
                                {
                                    Some(RL::Rel(ra, c))
                                }
                                _ => None,
                            }
                        }
                    }
                } else if its.iter().all(|&i| items[i].lanes[l] == f.lanes[l]) {
                    Some(RL::Const(f.lanes[l]))
                } else {
                    None
                };
                map.push(match rule {
                    Some(r) => r,
                    None => {
                        nred += 1;
                        RL::Expl(nred - 1)
                    }
                });
            }
            let rep: Vec<usize> = its.iter().copied().filter(|&i| items[i].n >= 2).collect();
            let delta = rep.first().map_or(vec![0; nl], |&i| items[i].delta.clone());
            let dfold = rep.iter().all(|&i| items[i].delta == delta);
            for &i in its {
                let mut red = vec![0u64; nred as usize];
                for (l, r) in map.iter().enumerate() {
                    if let RL::Expl(x) = r {
                        red[*x as usize] = items[i].lanes[l];
                    }
                }
                items[i].red = red;
            }
            reds.push(Red {
                map,
                nred: nred as usize,
                dfold,
                delta,
            });
        }
        reds
    }

    /// The reductions in two walks over a template's items are the ones made lane by lane: each
    /// lane's rule, the items' reduced lanes, the folded deltas; with templates held already.
    #[test]
    fn the_reductions_are_the_lane_by_lane_ones() {
        use crate::lfm::designb_host::sched2::units::tests::{Case, case};
        let mut rules = [0usize; 3];
        let (mut unfolded, mut held) = (0usize, 0usize);
        for seed in 0..300u64 {
            let g = &mut Rng::new(seed ^ 0x2ED5);
            let k: Case = case(seed);
            for v in [v3_of_case(&k, g, false).0, shared_lanes(&k.rom, g).0] {
                let mut items: Vec<It> = v.items.iter().map(clone_it).collect();
                // Values that meet or miss an anchor's gap or a constant in one item alone.
                for it in &mut items {
                    if g.below(4) == 0 && !it.lanes.is_empty() {
                        let l = g.below(it.lanes.len() as u64) as usize;
                        it.lanes[l] = [0, u64::MAX, it.lanes[l] ^ 1][g.below(3) as usize];
                    }
                    if g.below(6) == 0 && !it.kinds.is_empty() {
                        let l = g.below(it.kinds.len() as u64) as usize;
                        it.kinds[l] = g.below(7) as u8;
                    }
                    it.red.clear();
                }
                // A class's items hold their reduced lanes alone, so its template is always given.
                let made: Vec<(usize, &Red)> = (0..v.tmpls.len())
                    .filter(|&t| v.classes.iter().any(|c| c.0 == t) || g.below(5) == 0)
                    .map(|t| (t, &v.reds[t]))
                    .collect();
                held += made.len();
                let mut theirs: Vec<It> = items.iter().map(clone_it).collect();
                let mut freed: Vec<It> = items.iter().map(clone_it).collect();
                let got = reductions_but(&mut items, &v.tmpls, &made, false);
                // Freed or not, the reductions and the reduced lanes are the same; what is left of an item is
                // what the evaluation reads.
                let same = reductions_but(&mut freed, &v.tmpls, &made, true);
                for (a, b) in got.iter().zip(&same) {
                    let of = |r: &Red| (r.map.clone(), r.nred, r.dfold, r.delta.clone());
                    assert_eq!(of(a), of(b), "seed {seed}");
                }
                for (a, b) in items.iter().zip(&freed) {
                    let left: &[i64] = if got[a.tmpl].dfold { &[] } else { &a.delta };
                    assert_eq!((&a.red, left), (&b.red, &b.delta[..]), "seed {seed}");
                    assert!(b.lanes.is_empty() && b.kinds.is_empty(), "seed {seed}");
                }
                let want = reductions_by_lane(&mut theirs, &v.tmpls, &made);
                assert_eq!(got.len(), want.len(), "seed {seed}");
                for (t, (a, b)) in got.iter().zip(&want).enumerate() {
                    assert_eq!(a.map, b.map, "seed {seed} template {t}");
                    assert_eq!(
                        (a.nred, a.dfold),
                        (b.nred, b.dfold),
                        "seed {seed} template {t}"
                    );
                    assert_eq!(a.delta, b.delta, "seed {seed} template {t}");
                    unfolded += usize::from(!a.dfold);
                    for x in &a.map {
                        rules[match x {
                            RL::Const(_) => 0,
                            RL::Rel(..) => 1,
                            RL::Expl(_) => 2,
                        }] += 1;
                    }
                }
                for (i, (a, b)) in items.iter().zip(&theirs).enumerate() {
                    assert_eq!(a.red, b.red, "seed {seed} item {i}");
                }
            }
        }
        assert!(rules.iter().all(|n| *n > 0) && unfolded > 0 && held > 0);
    }

    /// The pages by template piece: every page once, in its piece's stretch, in order.
    #[test]
    fn the_pages_of_a_template_piece_stand_together() {
        use crate::lfm::designb_host::sched2::units::tests::case;
        let mut shared = 0usize;
        for seed in 0..100u64 {
            let g = &mut Rng::new(seed ^ 0x9A6E);
            let v = shared_lanes(&case(seed).rom, g).0;
            for c in 0..NUM_CHIPS {
                let pages = super::super::super::layout_items_chip(&v.layout(), c);
                let (keys, order) = page_keys(&v.items, v.tmpls.len(), &pages);
                let mut want: HashMap<PieceKey, Vec<u32>> = HashMap::new();
                for (i, p) in pages.iter().enumerate() {
                    let k = (v.items[p.e as usize].tmpl, p.start, p.d);
                    want.entry(k).or_default().push(i as u32);
                }
                assert_eq!(keys.len(), want.len(), "seed {seed} chip {c}");
                let mut from = 0usize;
                for (k, end) in &keys {
                    assert_eq!(order[from..*end as usize], want[k], "seed {seed} chip {c}");
                    shared += usize::from(want[k].len() > 1);
                    from = *end as usize;
                }
                assert_eq!(from, pages.len(), "seed {seed} chip {c}");
            }
        }
        assert!(shared > 0);
    }

    /// The nested point tables are the tables built for each size on its own.
    #[test]
    fn the_nested_point_tables_are_the_single_ones() {
        let g = &mut Rng::new(0xE9);
        for n in 0..=10usize {
            let r = random_point(n, g);
            for (h, t) in eq_prefixes(&r).iter().enumerate() {
                assert_eq!(
                    *t,
                    multilinear::eq::eq_evals(&r[..h]),
                    "{n} variables, first {h}"
                );
            }
            for max in 0..=n {
                let ts = eq_suffixes(&r, max);
                assert_eq!(ts.len(), max + 1);
                for (d, t) in ts.iter().enumerate() {
                    let want = multilinear::eq::eq_evals(&r[n - d..]);
                    assert_eq!(*t, want, "{n} variables, last {d} of {max}");
                }
            }
        }
    }

    /// One product a lane gives the columns that one product a (lane, column) pair gives.
    #[test]
    fn the_lanes_sums_are_the_pairs_sums() {
        let g = &mut Rng::new(0x1A);
        for case in 0..200u64 {
            let (w, nl) = (1 + g.below(12) as usize, 1 + g.below(9) as usize);
            let mut pairs: Vec<(u32, u32, FEE)> = Vec::new();
            for l in 0..nl as u32 {
                for col in 0..w as u32 {
                    if g.below(3) == 0 {
                        pairs.push((l, col, random_point(1, g)[0]));
                    }
                }
            }
            let value: Vec<FEE> = random_point(nl, g);
            let ends = lane_ends(&pairs);
            assert!(ends.windows(2).all(|e| e[0].0 < e[1].0 && e[0].1 < e[1].1));
            assert_eq!(ends.last().map_or(0, |e| e.1 as usize), pairs.len());
            let acc: Vec<FEE> = ends.iter().map(|e| value[e.0 as usize]).collect();
            let mut out = random_point(w, g);
            let mut want = out.clone();
            add_lanes(&mut out, &pairs, &ends, &acc);
            for (l, col, s) in &pairs {
                want[*col as usize] += s * &value[*l as usize];
            }
            assert_eq!(out, want, "case {case}");
        }
    }

    /// ★ M1 step 2: a K / C group's direct items (its closed items resolved from the admitted
    /// record's recipes, [`super::super::kcclose::direct_fit`]) are `closed_fit` over the group's
    /// expanded leaves, lane for lane, at several bases; an item whose values would leave the
    /// word range within its repeats is not taken directly (the caller expands the group).
    #[test]
    fn the_direct_items_are_closed_fit_over_the_expanded_leaves() {
        let rec = Arc::new(super::super::kcclose::test_rec(10));
        let c = super::super::kcclose::close(&rec, super::super::kcclose::PMAX).expect("closed");
        for f in [0u64, 1000, u64::MAX - 10_000] {
            let g = GroupPart {
                rec: Arc::clone(&rec),
                args: Args {
                    label: 3,
                    carried: vec![0, 0, 77],
                    answers: Vec::new(),
                    hinted_end: 0,
                },
                cap: None,
                lanes: None,
                f,
                b3: 0,
                b2: 0,
                cut: None,
                calls: Vec::new(),
                ports: Vec::new(),
            };
            let mut fl = Flat::default();
            expand(&g.rec, g.f, g.b3, g.b2, &g.args, 0, g.slots(), &mut fl);
            let want = closed_fit(&fl, &c);
            let got = super::super::kcclose::direct_fit(&c, &g, 0).map(|d| {
                d.into_iter()
                    .map(|d| (d.lanes, d.delta))
                    .collect::<Vec<_>>()
            });
            assert_eq!(got, want, "bases f = {f}");
            // The class reductions made at load give the same words from fewer lanes.
            let of = Arc::clone(&rec);
            let lib = super::super::kcclose::ClosedLib::new(move |_| Some(Ok(Arc::clone(&of))));
            let held = lib.get("k").expect("a release").expect("the record");
            let reds = lib.reduced(&[Some(Arc::clone(&held))]).expect("reduced");
            let red = super::super::kcclose::direct_red(&held, &reds, &g, 0).expect("in range");
            let mut fewer = false;
            for ((it, d), w) in held.items.iter().zip(&red).zip(want.iter().flatten()) {
                let r = reds.red_of(d.class.expect("a class"));
                assert_eq!(r.lanes(&d.red), w.0, "bases f = {f}");
                if it.n >= 2 {
                    assert_eq!(if r.dfold { &r.delta } else { &d.delta }, &w.1);
                }
                fewer |= d.red.len() < w.0.len();
            }
            assert!(fewer);
        }
        // Own words past the word range within an item's repeats: not taken directly.
        let g = GroupPart {
            rec: Arc::clone(&rec),
            args: Args {
                label: 3,
                carried: vec![0, 0, 77],
                answers: Vec::new(),
                hinted_end: 0,
            },
            cap: None,
            lanes: None,
            f: u64::MAX - 20,
            b3: 0,
            b2: 0,
            cut: None,
            calls: Vec::new(),
            ports: Vec::new(),
        };
        assert!(super::super::kcclose::direct_fit(&c, &g, 0).is_none());
    }
}
