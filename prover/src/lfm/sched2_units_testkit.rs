//! Test-only items of level 1's units: their evaluation.

use super::*;

/// Interface word indices: first address, B3L rows, B2L rows, front end, label; then the
/// carried cells, the answer cells.
pub(super) const V_F: usize = 0;

pub(super) const V_B3: usize = 1;

pub(super) const V_B2: usize = 2;

pub(super) const V_FRONT: usize = 3;

pub(super) const V_LABEL: usize = 4;

pub(super) const V0: usize = 5;

/// A unit piece's columns at a point, linear in the interface: `s0[col]`, the base words'
/// coefficients per (word, column), and groups: one word's per-leaf terms (argument cells,
/// literal lanes) summed once per instance and spread to the word's columns.
pub(crate) struct InnerSums {
    pub(super) s0: Vec<FEE>,
    pub(super) fixed: Vec<(u32, u32, FEE)>,
    pub(super) groups: Vec<Group>,
}

/// One word of one body piece: `Σ iface·k` over its terms, times `s` into each column.
pub(super) struct Group {
    pub(super) args: Vec<(u32, FEE)>,
    pub(super) lanes: Vec<(u32, FEE)>,
    pub(super) cols: Vec<(u32, FEE)>,
}

impl InnerSums {
    #[cfg(test)]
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
pub(super) fn eq_at(mid: &[FEE], x: u64) -> FEE {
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
pub(super) fn range_sums(mid: &[FEE], a: u64, b: u64) -> (FEE, FEE) {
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
/// Refused unless the inner pages fill the piece: a row no inner page holds would count as zero.
pub(super) fn subs_of(
    p: &Prep,
    c: usize,
    start: u64,
    d: usize,
) -> Result<Vec<(Page, u64)>, String> {
    let pages = p.pages_of(c);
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
    let held: u64 = subs.iter().map(|(q, _)| size(q)).sum();
    if held != end - start {
        return Err(format!(
            "a unit piece of {} rows has inner pages for {held}",
            end - start
        ));
    }
    Ok(subs)
}

/// One word's sum over a chunk's leaves, before the piece's `s`: a constant, the base words'
/// coefficients, the argument cells' and literal lanes' terms.
pub(super) struct Lin {
    pub(super) c0: FEE,
    pub(super) base: [FEE; V0],
    pub(super) args: Vec<(u32, FEE)>,
    pub(super) lanes: Vec<(u32, FEE)>,
}

/// One chunk's share of a key's [`InnerSums`]: the constant, the base words' coefficients
/// (dense, `var·width + col`), the groups.
pub(super) struct Part {
    pub(super) s0: Vec<FEE>,
    pub(super) base: Vec<FEE>,
    pub(super) groups: Vec<Group>,
}

/// `eq(mid, x)·scale` for every `x` (`eq_evals`' order).
pub(super) fn eq_table(mid: &[FEE], scale: &FEE) -> Vec<FEE> {
    let mut t = vec![*scale];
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
pub(super) fn accumulate(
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
        a_top += topf;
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
                (FEE::one(), full1)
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
                        l.base[V_F] += e0;
                        l.c0 += lin(o);
                    }
                    Rc::B3(o) => {
                        l.base[V_B3] += e0;
                        l.c0 += lin(o);
                    }
                    Rc::B2(o) => {
                        l.base[V_B2] += e0;
                        l.c0 += lin(o);
                    }
                    Rc::Val(v) => l.c0 += lin(v),
                    Rc::FrontEnd(o) => {
                        l.base[V_FRONT] += e0;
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
                            l.args.push(((off + ix as usize) as u32, e0));
                        } else {
                            let t = eqt.get_or_insert_with(|| eq_table(mid, &topf));
                            for qq in a..b {
                                let tq = i128::from(qq - at);
                                let idx = (i128::from(ix) + i128::from(dw) * tq) as usize;
                                l.args.push(((off + idx) as u32, t[(qq - b0) as usize]));
                            }
                        }
                    }
                    Rc::Slot(_) => {
                        let t = eqt.get_or_insert_with(|| eq_table(mid, &topf));
                        for qq in a..b {
                            let lane =
                                slot0 + (qq - at) as usize * spl as usize + ranks[w] as usize;
                            l.lanes.push((lane as u32, t[(qq - b0) as usize]));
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
                cols: pairs.iter().map(|&(_, col, ref s)| (col, *s)).collect(),
            });
        }
    }
    part
}

/// The harness's phase clocks of [`eval_v2`] (ns, summed over chips): the flat entries, the
/// keys and body pieces, the inner sums, the instances.
pub(crate) static PHASE_NS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

pub(super) fn phase(i: usize, t0: Instant) {
    PHASE_NS[i].fetch_add(
        t0.elapsed().as_nanos() as u64,
        std::sync::atomic::Ordering::Relaxed,
    );
}

/// Chip `c`'s columns at `r` over `pages` (placed in one table of `2^r.len()` rows): the
/// entries' pages by the flat evaluator, the units' by their inner sums (each computed once per
/// record and piece, at this point). Page order version 2's units: the tests' and the gate
/// harness's (the release evaluates layout v3's items).
pub(crate) fn eval_v2(
    v: &V2,
    rom: &RomMap,
    c: usize,
    pages: &[Page],
    r: &[FEE],
    width: usize,
) -> Result<Vec<FEE>, String> {
    let n = r.len();
    let (unit_pages, entry_pages): (Vec<Page>, Vec<Page>) =
        pages.iter().partition(|p| p.e & UNIT_BIT != 0);
    let t0 = Instant::now();
    let mut out = super::super::super::eval_chip(c, &v.entries, &entry_pages, rom, r, width);
    phase(0, t0);
    let t0 = Instant::now();
    // The distinct (record, piece) keys and each one's inner pages.
    let mut keys: WordMap<(usize, u32, u8), usize> = WordMap::default();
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
    let eqd: WordMap<usize, Vec<FEE>> = dds
        .par_iter()
        .map(|&dd| (dd, multilinear::eq::eq_evals(&r[n - dd..])))
        .collect();
    let ps: WordMap<(u128, u32, u8), PieceSums> = pk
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

impl Prep {
    /// Chip `c`'s inner pages.
    pub(super) fn pages_of(&self, c: usize) -> &[Page] {
        &self.pages.get_or_init(|| {
            (0..NUM_CHIPS)
                .map(|c| layout_items_chip(&self.items, c))
                .collect()
        })[c]
    }
}
