//! desc1t: feasibility harness for design B's candidate 4 (a compact descriptor of level 1 and a
//! direct evaluator under a dyadic layout). Test only, `#[ignore]`d, CPU, read-only on the prover:
//! no format, prover or verifier path changes.
//!
//! * Oracle: the walk with no macros (every group emitted), expanded leaf by leaf (body, words).
//! * Tokens: each part's leaf-level affine runs ([`affine_runs`], today's v1 entries, cut at part
//!   edges).
//! * Descriptor: per part, a greedy period search over the tokens: a repetition of a unit of `p`
//!   tokens, `n >= 2` times, every token's structure equal and every word affine in the repeat
//!   (exact in the integers); its unit compressed again, recursively, under the constraint that the
//!   outer progressions are periodic too. Lossless: the expansion is checked leaf for leaf.
//! * Layout v3: each top-level node is one item (rows of one unit per chip, `n` repeats): pieces
//!   (binary digits of the unit's rows) x blocks (binary digits of `n`), largest first, aligned;
//!   inside a unit the rows are in emission order.
//! * Evaluation: per (template, piece) at the low coordinates, a constant per column and one
//!   coefficient per (lane, column); per page the top factor and the lanes' affine values. Checked
//!   EQUAL to the MLE of the oracle's rows placed by the same layout.

use super::super::{Entry, Item, NONE, affine_runs, fe_i64, layout_items_chip, log2_ceil};
use super::*;

/// A node of the descriptor arena.
struct Node {
    sig: u128,
    kind: Kind,
    /// The first instance's lanes (a range of `Arena::lanes`).
    l0: usize,
    nl: usize,
    /// Leaves of one expansion of the node.
    leaves: u64,
}

enum Kind {
    /// A leaf-level affine run: `count` leaves of `body`, word `j` of repeat `t` = lane `j` +
    /// `stride[j]·t`.
    Tok {
        body: u128,
        count: u32,
        stride: Vec<i64>,
    },
    /// `n` repeats of the unit `kids` (each at its token offset `off` in the first repeat); lane
    /// `l` of repeat `q` = lane `l` of the first + `delta[l]·q`.
    Rep {
        kids: Vec<u32>,
        off: Vec<u32>,
        n: u32,
        delta: Vec<i64>,
    },
}

#[derive(Default)]
struct Arena {
    nodes: Vec<Node>,
    lanes: Vec<u64>,
}

impl Arena {
    fn lanes_of(&self, i: u32) -> &[u64] {
        let n = &self.nodes[i as usize];
        &self.lanes[n.l0..n.l0 + n.nl]
    }

    fn tok(&mut self, e: &Entry) -> u32 {
        let mut h = Fh(0xd35c, 1);
        h.u(e.body as u64);
        h.u((e.body >> 64) as u64);
        h.u(e.count as u64);
        h.u(e.base.len() as u64);
        for s in &e.stride {
            h.u(*s as u64);
        }
        let l0 = self.lanes.len();
        self.lanes.extend_from_slice(&e.base);
        self.nodes.push(Node {
            sig: h.fin(),
            kind: Kind::Tok {
                body: e.body,
                count: e.count,
                stride: e.stride.clone(),
            },
            l0,
            nl: e.base.len(),
            leaves: e.count as u64,
        });
        (self.nodes.len() - 1) as u32
    }
}

/// The unit signature of `kids` (the template's identity).
fn unit_sig(ar: &Arena, kids: &[u32], off: &[u32]) -> u128 {
    let mut h = Fh(0x0a17, kids.len() as u64);
    for (k, o) in kids.iter().zip(off) {
        let s = ar.nodes[*k as usize].sig;
        h.u(s as u64);
        h.u((s >> 64) as u64);
        h.u(*o as u64);
    }
    h.fin()
}

/// A node's canonical encoding (the template library's identity, hashed with BLAKE3).
fn node_bytes(ar: &Arena, i: u32, out: &mut Vec<u8>) {
    match &ar.nodes[i as usize].kind {
        Kind::Tok {
            body,
            count,
            stride,
        } => {
            out.push(0);
            out.extend_from_slice(&body.to_le_bytes());
            out.extend_from_slice(&count.to_le_bytes());
            out.extend_from_slice(&(stride.len() as u32).to_le_bytes());
            for s in stride {
                out.extend_from_slice(&s.to_le_bytes());
            }
        }
        Kind::Rep {
            kids,
            off,
            n,
            delta,
        } => {
            out.push(1);
            out.extend_from_slice(&n.to_le_bytes());
            out.extend_from_slice(&(kids.len() as u32).to_le_bytes());
            for (k, o) in kids.iter().zip(off) {
                out.extend_from_slice(&o.to_le_bytes());
                node_bytes(ar, *k, out);
            }
            out.extend_from_slice(&(delta.len() as u32).to_le_bytes());
            for d in delta {
                out.extend_from_slice(&d.to_le_bytes());
            }
        }
    }
}

/// A template's id: BLAKE3 over its unit's canonical encoding (a single-leaf template: its
/// body id), domain separated.
fn tmpl_id(ar: &Arena, kids: Option<&[u32]>, offs: Option<&[u32]>, body: u128) -> [u8; 32] {
    let mut v = b"desc1t template v1".to_vec();
    match (kids, offs) {
        (Some(k), Some(o)) => {
            v.push(1);
            v.extend_from_slice(&(k.len() as u32).to_le_bytes());
            for (k, o) in k.iter().zip(o) {
                v.extend_from_slice(&o.to_le_bytes());
                node_bytes(ar, *k, &mut v);
            }
        }
        _ => {
            v.push(0);
            v.extend_from_slice(&body.to_le_bytes());
        }
    }
    *blake3::hash(&v).as_bytes()
}

/// `b - a` as an exact i64, if it is one.
#[inline(always)]
fn diff(a: u64, b: u64) -> Option<i64> {
    let d = b as i128 - a as i128;
    i64::try_from(d).ok()
}

/// Token positions whose lanes form node `i`'s lanes (node at token position `at`).
fn lane_positions(ar: &Arena, i: u32, at: usize, out: &mut Vec<usize>) {
    match &ar.nodes[i as usize].kind {
        Kind::Tok { .. } => out.push(at),
        Kind::Rep { kids, off, .. } => {
            for (k, o) in kids.iter().zip(off) {
                lane_positions(ar, *k, at + *o as usize, out);
            }
        }
    }
}

/// The greedy period search over `seq` (token nodes). `cons`: per enclosing repetition, each
/// token's delta vector (aligned with `seq`); a candidate must keep them periodic. Returns the
/// nodes and their token offsets.
fn compress(
    ar: &mut Arena,
    seq: &[u32],
    cons: &[Vec<Vec<i64>>],
    pmax: usize,
) -> (Vec<u32>, Vec<u32>) {
    let len = seq.len();
    let mut out = Vec::new();
    let mut offs = Vec::new();
    let mut i = 0usize;
    let mut dj: Vec<Vec<i64>> = Vec::new();
    while i < len {
        let mut best: (usize, usize, usize) = (1, 0, 1); // (cover, p, n)
        let pm = pmax.min((len - i) / 2);
        for p in 1..=pm {
            if p * ((len - i) / p) <= best.0 {
                continue;
            }
            // Repeat 1 fixes the deltas.
            let mut ok = true;
            dj.clear();
            for j in 0..p {
                let (a, b) = (seq[i + j], seq[i + p + j]);
                if ar.nodes[a as usize].sig != ar.nodes[b as usize].sig {
                    ok = false;
                    break;
                }
                if cons.iter().any(|c| c[i + j] != c[i + p + j]) {
                    ok = false;
                    break;
                }
                let (la, lb) = (ar.lanes_of(a), ar.lanes_of(b));
                let mut d = Vec::with_capacity(la.len());
                for (x, y) in la.iter().zip(lb) {
                    match diff(*x, *y) {
                        Some(v) => d.push(v),
                        None => {
                            ok = false;
                            break;
                        }
                    }
                }
                if !ok {
                    break;
                }
                dj.push(d);
            }
            if !ok {
                continue;
            }
            let mut n = 2usize;
            'ext: while i + (n + 1) * p <= len {
                for j in 0..p {
                    let (a, b) = (seq[i + j], seq[i + n * p + j]);
                    if ar.nodes[a as usize].sig != ar.nodes[b as usize].sig
                        || cons.iter().any(|c| c[i + j] != c[i + n * p + j])
                    {
                        break 'ext;
                    }
                    let (la, lb) = (ar.lanes_of(a), ar.lanes_of(b));
                    for ((x, y), d) in la.iter().zip(lb).zip(&dj[j]) {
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
            let (p, n) = (best.1, best.2);
            let unit: Vec<u32> = seq[i..i + p].to_vec();
            let deltas: Vec<Vec<i64>> = (0..p)
                .map(|j| {
                    let (la, lb) = (ar.lanes_of(seq[i + j]), ar.lanes_of(seq[i + p + j]));
                    la.iter()
                        .zip(lb)
                        .map(|(x, y)| diff(*x, *y).unwrap())
                        .collect()
                })
                .collect();
            let mut inner: Vec<Vec<Vec<i64>>> = cons.iter().map(|c| c[i..i + p].to_vec()).collect();
            inner.push(deltas.clone());
            let (kids, off) = if p > 1 {
                compress(ar, &unit, &inner, pmax)
            } else {
                (unit.clone(), vec![0])
            };
            // Lanes and deltas in the kids' lane order.
            let mut pos = Vec::new();
            for (k, o) in kids.iter().zip(&off) {
                lane_positions(ar, *k, *o as usize, &mut pos);
            }
            let l0 = ar.lanes.len();
            let mut delta = Vec::new();
            for &q in &pos {
                let t = unit[q];
                let n0 = &ar.nodes[t as usize];
                let (a, b) = (n0.l0, n0.nl);
                for x in a..a + b {
                    let v = ar.lanes[x];
                    ar.lanes.push(v);
                }
                delta.extend_from_slice(&deltas[q]);
            }
            let nl = ar.lanes.len() - l0;
            let leaves: u64 = kids
                .iter()
                .map(|k| ar.nodes[*k as usize].leaves)
                .sum::<u64>()
                * n as u64;
            let mut h = Fh(0x4e9, n as u64);
            let us = unit_sig(ar, &kids, &off);
            h.u(us as u64);
            h.u((us >> 64) as u64);
            for d in &delta {
                h.u(*d as u64);
            }
            ar.nodes.push(Node {
                sig: h.fin(),
                kind: Kind::Rep {
                    kids,
                    off,
                    n: n as u32,
                    delta,
                },
                l0,
                nl,
                leaves,
            });
            out.push((ar.nodes.len() - 1) as u32);
            offs.push(i as u32);
            i += n * p;
        } else {
            out.push(seq[i]);
            offs.push(i as u32);
            i += 1;
        }
    }
    (out, offs)
}

/// Every leaf of node `i` with lanes `lanes` (+ `extra` per lane), appended to `out` as (body,
/// words).
fn expand_node(
    ar: &Arena,
    i: u32,
    lanes: &[u64],
    extra: &mut [i64],
    out: &mut Vec<(u128, Vec<u64>)>,
) {
    match &ar.nodes[i as usize].kind {
        Kind::Tok {
            body,
            count,
            stride,
        } => {
            for t in 0..*count as i64 {
                out.push((
                    *body,
                    lanes
                        .iter()
                        .zip(extra.iter())
                        .zip(stride)
                        .map(|((l, e), s)| {
                            (*l as i128 + *e as i128 + *s as i128 * t as i128) as u64
                        })
                        .collect(),
                ));
            }
        }
        Kind::Rep { kids, n, delta, .. } => {
            for q in 0..*n as i64 {
                let mut at = 0usize;
                for k in kids {
                    let nl = ar.nodes[*k as usize].nl;
                    for (e, d) in extra[at..at + nl].iter_mut().zip(&delta[at..at + nl]) {
                        *e += d * q;
                    }
                    expand_node(ar, *k, &lanes[at..at + nl], &mut extra[at..at + nl], out);
                    for (e, d) in extra[at..at + nl].iter_mut().zip(&delta[at..at + nl]) {
                        *e -= d * q;
                    }
                    at += nl;
                }
            }
        }
    }
}

/// A template: a unit's leaves in emission order, each word as (lane, constant offset).
struct Tmpl {
    bodies: Vec<u128>,
    /// Per leaf: its words' first index in `lane` / `cst_off`.
    woff: Vec<u32>,
    lane: Vec<u32>,
    cst_off: Vec<i64>,
    /// Per chip: each leaf's first local row (prefix), and the total.
    first: Vec<[u32; NUM_CHIPS]>,
    rows: [u64; NUM_CHIPS],
    nl: usize,
}

fn tmpl_leaves(ar: &Arena, i: u32, lane_at: u32, extra: &mut Vec<i64>, t: &mut Tmpl) {
    match &ar.nodes[i as usize].kind {
        Kind::Tok {
            body,
            count,
            stride,
        } => {
            let nl = stride.len();
            for q in 0..*count as i64 {
                t.bodies.push(*body);
                t.woff.push(t.lane.len() as u32);
                for j in 0..nl {
                    t.lane.push(lane_at + j as u32);
                    t.cst_off.push(extra[lane_at as usize + j] + stride[j] * q);
                }
            }
        }
        Kind::Rep { kids, n, delta, .. } => {
            let nl = ar.nodes[i as usize].nl;
            let a = lane_at as usize;
            for q in 0..*n as i64 {
                for (e, d) in extra[a..a + nl].iter_mut().zip(delta) {
                    *e += d * q;
                }
                let mut at = lane_at;
                for k in kids {
                    tmpl_leaves(ar, *k, at, extra, t);
                    at += ar.nodes[*k as usize].nl as u32;
                }
                for (e, d) in extra[a..a + nl].iter_mut().zip(delta) {
                    *e -= d * q;
                }
            }
        }
    }
}

/// The template of a unit (`kids`), its rows per chip from the ROM.
fn tmpl_of(ar: &Arena, kids: &[u32], rom: &HashMap<u128, Arc<Body>>) -> Tmpl {
    let nl: usize = kids.iter().map(|k| ar.nodes[*k as usize].nl).sum();
    let mut t = Tmpl {
        bodies: Vec::new(),
        woff: Vec::new(),
        lane: Vec::new(),
        cst_off: Vec::new(),
        first: Vec::new(),
        rows: [0; NUM_CHIPS],
        nl,
    };
    let mut extra = vec![0i64; nl];
    let mut at = 0u32;
    for k in kids {
        tmpl_leaves(ar, *k, at, &mut extra, &mut t);
        at += ar.nodes[*k as usize].nl as u32;
    }
    t.woff.push(t.lane.len() as u32);
    let mut acc = [0u32; NUM_CHIPS];
    for b in &t.bodies {
        t.first.push(acc);
        let r = &rom[b].rows;
        for c in 0..NUM_CHIPS {
            acc[c] += r[c];
        }
    }
    t.first.push(acc);
    for c in 0..NUM_CHIPS {
        t.rows[c] = acc[c] as u64;
    }
    t
}

/// One top-level item: a template, its repeats, the first repeat's lanes and their deltas; the
/// oracle's first leaf and leaves per repeat (for the reference).
struct It {
    tmpl: usize,
    n: u32,
    lanes: Vec<u64>,
    delta: Vec<i64>,
    leaf0: usize,
    per: usize,
    kinds: Vec<u8>,
    /// The base-relative reduction's per-item values (anchors, then explicit lanes).
    red: Vec<u64>,
}

/// A lane under the base-relative reduction.
#[derive(Clone, Copy)]
enum RL {
    /// The same value in every item of the template.
    Const(u64),
    /// An anchor's value (reduced index) plus a template constant.
    Rel(u32, i64),
    /// A per-item value (reduced index).
    Expl(u32),
}

/// A template's base-relative reduction: per lane its rule, the reduced length, and the delta
/// vector when every repeated item shares it (then folded into the template).
struct Red {
    map: Vec<RL>,
    nred: usize,
    dfold: bool,
    delta: Vec<i64>,
}

/// The reduction of every template from its items (in this block).
fn reductions(items: &mut [It], tmpls: &[Tmpl]) -> Vec<Red> {
    let mut of: Vec<Vec<usize>> = vec![Vec::new(); tmpls.len()];
    for (i, it) in items.iter().enumerate() {
        of[it.tmpl].push(i);
    }
    let mut reds = Vec::with_capacity(tmpls.len());
    for (ti, its) in of.iter().enumerate() {
        let nl = tmpls[ti].nl;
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

/// A template piece at its low point: the constant per column, one sum per (lane, column).
struct TSums {
    s0: Vec<FEE>,
    pairs: Vec<(u32, u32, FEE)>,
}

/// Template `t`'s piece (`start`, `d`) of chip `c` at `eqd` (the low `d` coordinates' eq table).
fn tmpl_sums(
    t: &Tmpl,
    rom: &HashMap<u128, Arc<Body>>,
    c: usize,
    start: usize,
    d: usize,
    eqd: &[FEE],
    w: usize,
) -> TSums {
    let mut s0 = vec![FEE::zero(); w];
    let mut pairs: HashMap<(u32, u32), FEE> = HashMap::new();
    let end = start + (1usize << d);
    // The leaf holding `start`.
    let mut l = t.first.partition_point(|f| (f[c] as usize) <= start) - 1;
    let mut row = start;
    while row < end {
        let b = &rom[&t.bodies[l]];
        let f0 = t.first[l][c] as usize;
        let r = b.rows[c] as usize;
        let hi = (f0 + r).min(end);
        let wo = t.woff[l] as usize;
        while row < hi {
            let rr = row - f0;
            let e = &eqd[row - start];
            for col in 0..w {
                let k = rr * w + col;
                let v = &b.cst[c][k];
                let wd = b.word[c][k];
                if wd != NONE {
                    let li = wo + wd as usize;
                    *pairs
                        .entry((t.lane[li], col as u32))
                        .or_insert_with(FEE::zero) += *e;
                    let off = t.cst_off[li];
                    if off != 0 {
                        s0[col] += &(v + &fe_i64(off)) * e;
                        continue;
                    }
                }
                if *v != FE::zero() {
                    s0[col] += v * e;
                }
            }
            row += 1;
        }
        l += 1;
    }
    let mut pairs: Vec<(u32, u32, FEE)> = pairs.into_iter().map(|((a, b), v)| (a, b, v)).collect();
    pairs.sort_by_key(|p| (p.0, p.1));
    TSums { s0, pairs }
}

/// The fast evaluation of chip `c` over `items` (laid out by `pages`); phase times (ns) added to
/// `ph` = [setup, template sums, pages].
fn eval_desc(
    c: usize,
    items: &[It],
    tmpls: &[Tmpl],
    pages: &[super::super::Page],
    rom: &HashMap<u128, Arc<Body>>,
    r: &[FEE],
    w: usize,
    ph: &mut [f64; 3],
) -> (Vec<FEE>, usize, usize) {
    let t0 = Instant::now();
    let n = r.len();
    let mut keys: HashMap<(usize, u32, u8), Vec<usize>> = HashMap::new();
    for (pi, p) in pages.iter().enumerate() {
        keys.entry((items[p.e as usize].tmpl, p.start, p.d))
            .or_default()
            .push(pi);
    }
    let keys: Vec<((usize, u32, u8), Vec<usize>)> = keys.into_iter().collect();
    let max_d = pages.iter().map(|p| p.d as usize).max().unwrap_or(0);
    let eqs: Vec<Vec<FEE>> = (0..=max_d)
        .map(|d| multilinear::eq::eq_evals(&r[n - d..]))
        .collect();
    let half = n / 2;
    let hi_tab = multilinear::eq::eq_evals(&r[..half]);
    let tops: Vec<Vec<FEE>> = (0..=n)
        .map(|s| {
            let h = n - s;
            if h == 0 {
                vec![FEE::one()]
            } else if h <= half {
                multilinear::eq::eq_evals(&r[..h])
            } else {
                multilinear::eq::eq_evals(&r[half..h])
            }
        })
        .collect();
    let top_of = |s: usize, idx: u64| -> FEE {
        let h = n - s;
        if h == 0 {
            FEE::one()
        } else if h <= half {
            tops[s][idx as usize]
        } else {
            let lo_bits = h - half;
            &hi_tab[(idx >> lo_bits) as usize] * &tops[s][(idx & ((1u64 << lo_bits) - 1)) as usize]
        }
    };
    ph[0] += t0.elapsed().as_nanos() as f64;
    let t1 = Instant::now();
    let sums: Vec<TSums> = keys
        .iter()
        .map(|((ti, start, d), _)| {
            tmpl_sums(
                &tmpls[*ti],
                rom,
                c,
                *start as usize,
                *d as usize,
                &eqs[*d as usize],
                w,
            )
        })
        .collect();
    let cells: usize = keys.iter().map(|((_, _, d), _)| (1usize << d) * w).sum();
    ph[1] += t1.elapsed().as_nanos() as f64;
    let t2 = Instant::now();
    let mut out = vec![FEE::zero(); w];
    let mut pairs_work = 0usize;
    for (ki, (_, pis)) in keys.iter().enumerate() {
        let ps = &sums[ki];
        let mut a = FEE::zero();
        let mut acc = vec![FEE::zero(); ps.pairs.len()];
        for &pi in pis {
            let p = &pages[pi];
            let (k, d) = (p.k as usize, p.d as usize);
            let h = n - k - d;
            let top = top_of(k + d, p.offset >> (k + d));
            let mid = &r[h..h + k];
            let mut index = FEE::from(p.q0 as u64);
            let mut weight = FE::one();
            for bit in mid.iter().rev() {
                index += &weight * bit;
                weight = &weight + &weight;
            }
            let ti = &top * &index;
            let it = &items[p.e as usize];
            for (slot, (l, _, _)) in acc.iter_mut().zip(&ps.pairs) {
                let l = *l as usize;
                *slot += &FE::from(it.lanes[l]) * &top + &fe_i64(it.delta[l]) * &ti;
            }
            pairs_work += ps.pairs.len();
            a += top;
        }
        for (o, s) in out.iter_mut().zip(&ps.s0) {
            *o += s * &a;
        }
        for ((_, col, s), v) in ps.pairs.iter().zip(&acc) {
            out[*col as usize] += s * v;
        }
    }
    ph[2] += t2.elapsed().as_nanos() as f64;
    (out, cells, pairs_work)
}

/// [`eval_desc`] under the base-relative reduction: per template piece the lanes' sums folded
/// into the constant (constant lanes, the relative lanes' offsets, the folded deltas) and onto the
/// anchors and explicit lanes; per page one product per (reduced lane, column).
fn eval_rel(
    c: usize,
    items: &[It],
    tmpls: &[Tmpl],
    reds: &[Red],
    pages: &[super::super::Page],
    rom: &HashMap<u128, Arc<Body>>,
    r: &[FEE],
    w: usize,
    ph: &mut [f64; 3],
) -> (Vec<FEE>, usize) {
    let t0 = Instant::now();
    let n = r.len();
    let mut keys: HashMap<(usize, u32, u8), Vec<usize>> = HashMap::new();
    for (pi, p) in pages.iter().enumerate() {
        keys.entry((items[p.e as usize].tmpl, p.start, p.d))
            .or_default()
            .push(pi);
    }
    let keys: Vec<((usize, u32, u8), Vec<usize>)> = keys.into_iter().collect();
    let max_d = pages.iter().map(|p| p.d as usize).max().unwrap_or(0);
    let eqs: Vec<Vec<FEE>> = (0..=max_d)
        .map(|d| multilinear::eq::eq_evals(&r[n - d..]))
        .collect();
    let half = n / 2;
    let hi_tab = multilinear::eq::eq_evals(&r[..half]);
    let tops: Vec<Vec<FEE>> = (0..=n)
        .map(|s| {
            let h = n - s;
            if h == 0 {
                vec![FEE::one()]
            } else if h <= half {
                multilinear::eq::eq_evals(&r[..h])
            } else {
                multilinear::eq::eq_evals(&r[half..h])
            }
        })
        .collect();
    let top_of = |s: usize, idx: u64| -> FEE {
        let h = n - s;
        if h == 0 {
            FEE::one()
        } else if h <= half {
            tops[s][idx as usize]
        } else {
            let lo_bits = h - half;
            &hi_tab[(idx >> lo_bits) as usize] * &tops[s][(idx & ((1u64 << lo_bits) - 1)) as usize]
        }
    };
    ph[0] += t0.elapsed().as_nanos() as f64;
    let t1 = Instant::now();
    // (s0, d0, reduced pairs, delta pairs when not folded)
    type RS = (
        Vec<FEE>,
        Vec<FEE>,
        Vec<(u32, u32, FEE)>,
        Vec<(u32, u32, FEE)>,
    );
    let sums: Vec<RS> = keys
        .iter()
        .map(|((ti, start, d), _)| {
            let ts = tmpl_sums(
                &tmpls[*ti],
                rom,
                c,
                *start as usize,
                *d as usize,
                &eqs[*d as usize],
                w,
            );
            let red = &reds[*ti];
            let mut s0 = ts.s0;
            let mut d0 = vec![FEE::zero(); w];
            let mut rp: HashMap<(u32, u32), FEE> = HashMap::new();
            let mut dp = Vec::new();
            for (l, col, coef) in ts.pairs {
                match red.map[l as usize] {
                    RL::Const(v) => s0[col as usize] += &FE::from(v) * &coef,
                    RL::Rel(a, k) => {
                        s0[col as usize] += &fe_i64(k) * &coef;
                        *rp.entry((a, col)).or_insert_with(FEE::zero) += coef;
                    }
                    RL::Expl(x) => *rp.entry((x, col)).or_insert_with(FEE::zero) += coef,
                }
                if red.dfold {
                    d0[col as usize] += &fe_i64(red.delta[l as usize]) * &coef;
                } else {
                    dp.push((l, col, coef));
                }
            }
            let mut rp: Vec<(u32, u32, FEE)> =
                rp.into_iter().map(|((a, b), v)| (a, b, v)).collect();
            rp.sort_by_key(|p| (p.0, p.1));
            (s0, d0, rp, dp)
        })
        .collect();
    ph[1] += t1.elapsed().as_nanos() as f64;
    let t2 = Instant::now();
    let mut out = vec![FEE::zero(); w];
    let mut work = 0usize;
    for (ki, ((ti, _, _), pis)) in keys.iter().enumerate() {
        let (s0, d0, rp, dp) = &sums[ki];
        let fold = reds[*ti].dfold;
        let mut a = FEE::zero();
        let mut bsum = FEE::zero();
        let mut acc = vec![FEE::zero(); rp.len()];
        let mut accd = vec![FEE::zero(); dp.len()];
        for &pi in pis {
            let p = &pages[pi];
            let (k, d) = (p.k as usize, p.d as usize);
            let h = n - k - d;
            let top = top_of(k + d, p.offset >> (k + d));
            let it = &items[p.e as usize];
            for (slot, (x, _, _)) in acc.iter_mut().zip(rp) {
                *slot += &FE::from(it.red[*x as usize]) * &top;
            }
            work += rp.len();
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
                for (slot, (l, _, _)) in accd.iter_mut().zip(dp) {
                    *slot += &fe_i64(it.delta[*l as usize]) * &ti;
                }
                work += dp.len();
            }
        }
        for col in 0..w {
            out[col] += &s0[col] * &a;
            out[col] += &d0[col] * &bsum;
        }
        for ((_, col, s), v) in rp.iter().zip(&acc) {
            out[*col as usize] += s * v;
        }
        for ((_, col, s), v) in dp.iter().zip(&accd) {
            out[*col as usize] += s * v;
        }
    }
    ph[2] += t2.elapsed().as_nanos() as f64;
    (out, work)
}

/// The reference: the oracle's rows of chip `c` placed by `pages`, the MLE at `r` row by row.
fn reference(
    c: usize,
    items: &[It],
    tmpls: &[Tmpl],
    pages: &[super::super::Page],
    per: &[(u128, &[u64])],
    rom: &HashMap<u128, Arc<Body>>,
    r: &[FEE],
    w: usize,
) -> Vec<FEE> {
    let n = r.len();
    let h = n / 2;
    let hi = multilinear::eq::eq_evals(&r[..n - h]);
    let lo = multilinear::eq::eq_evals(&r[n - h..]);
    pages
        .par_iter()
        .fold(
            || vec![FEE::zero(); w],
            |mut acc, p| {
                let it = &items[p.e as usize];
                let _ = &tmpls[it.tmpl];
                let rows_d = 1usize << p.d;
                let (s, e) = (p.start as usize, p.start as usize + rows_d);
                for q in 0..(1usize << p.k) {
                    let inst = p.q0 as usize + q;
                    let l0 = it.leaf0 + inst * it.per;
                    let mut at = 0usize;
                    for l in l0..l0 + it.per {
                        let (body, words) = per[l];
                        let b = &rom[&body];
                        let rr = b.rows[c] as usize;
                        let (lo_r, hi_r) = (at.max(s), (at + rr).min(e));
                        for row in lo_r..hi_r {
                            let i = p.offset as usize + q * rows_d + (row - s);
                            let eqv = &hi[i >> h] * &lo[i & ((1 << h) - 1)];
                            let br = row - at;
                            for col in 0..w {
                                let k = br * w + col;
                                let mut x = b.cst[c][k];
                                if b.word[c][k] != NONE {
                                    x += FE::from(words[b.word[c][k] as usize]);
                                }
                                if x != FE::zero() {
                                    acc[col] += &x * &eqv;
                                }
                            }
                        }
                        at += rr;
                        if at >= e {
                            break;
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
        )
}

fn pop(x: u64) -> u64 {
    x.count_ones() as u64
}

/// Per class counters.
#[derive(Default, Clone)]
struct Cn {
    parts: usize,
    leaves: u64,
    instrs: u64,
    rows: u64,
    rows_b3l: u64,
    slots: u64,
    tokens: u64,
    items: u64,
    nodes: u64,
    reps: u64,
    lanes: u64,
    v1_pages: u64,
    v3_pages: u64,
    /// Instructions in items of n >= 2^k, k = 0..=10.
    cov: [u64; 11],
    /// Instructions in items whose template has >= 2 tokens (a multi-leaf template).
    multi: u64,
    compress_ms: f64,
}

#[test]
#[ignore]
fn desc1t() {
    use super::super::tests::{load_rom, read_jobs_from, statement_and_map};
    let jobs = read_jobs_from(&std::env::var("D1_JOBS").expect("D1_JOBS"));
    let workers: usize = std::env::var("D1_WORKERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(12);
    let pmax: usize = std::env::var("D1_PMAX")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(256);
    let do_eval = !std::env::var("D1_EVAL").is_ok_and(|v| v == "0");
    let do_ref = !std::env::var("D1_REF").is_ok_and(|v| v == "0");
    let tlog: usize = std::env::var("D1_TLOG")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(22);
    let reps: usize = std::env::var("D1_REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3);
    let mask = mult_mask();
    let loaded = load_rom(&std::env::var("D1_ROM").expect("D1_ROM")).expect("the ROM");
    let rom: Rom = Mutex::new(loaded);
    let dmap: DMap = Mutex::new(IdMap::default());
    let memo: Memo = Mutex::new(HashMap::new());
    let scratch = Mutex::new(Vec::new());
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()
        .unwrap();
    // Literal-lane census: per group key, every instance's literal lanes (across the run).
    let mut lit: HashMap<String, Vec<LitInst>> = HashMap::new();
    let mut lit_meta: HashMap<String, Vec<(&'static str, u32, u32)>> = HashMap::new();
    // Template keys seen in earlier blocks of this run (out-of-sample reuse).
    let mut seen_keys: HashMap<[u8; 32], ()> = HashMap::new();
    let pool1 = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    for (block, elf_path, proof) in &jobs {
        let elf = std::fs::read(elf_path).expect("elf");
        let table: &'static ShapeTable = Box::leak(Box::new(
            ShapeTable::from_release(&elf).expect("shape table"),
        ));
        let (stm, map) = statement_and_map(std::path::Path::new(proof));
        if map.is_some() {
            println!("D1 {block}: a range file, skipped");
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
            capture: false,
        };
        use super::super::super::whir_block::s2::SHAPES;
        SHAPES.with(|s| s.set(Some(table)));
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = super::super::super::proof::block_base_options_under(&format.zf);
        let plan = super::super::super::levels::level_plan_with(
            elf.as_slice().into(),
            &opts,
            &format,
            stm.view(),
            super::super::super::whir_block::PreparedRootsFrom::Commit,
            None,
            false,
        )
        .expect("plan");
        SHAPES.with(|s| s.set(None));
        let classes = plan.leaf_classes_for_test();
        let (parts, flats, gkeys) = pool.install(|| {
            let mut st = Stats::default();
            let parts = walk_parts(&ctx, &plan, PartsOf::Closed, workers, &mut st).expect("walk");
            let mut st2 = Stats::default();
            let flats = expand_parts(&parts, workers, &mut st2);
            (parts, flats, st.keys)
        });
        let romv: HashMap<u128, Arc<Body>> = rom
            .lock()
            .unwrap()
            .iter()
            .filter_map(|(h, b)| b.as_ref().map(|b| (*h, Arc::clone(b))))
            .collect();
        // Part classes: front, each group's, tail.
        let mut pclass: Vec<char> = vec!['f'];
        for (i, _) in parts.groups.iter().enumerate() {
            pclass.push(classes.get(i).copied().unwrap_or('?'));
        }
        pclass.push('t');
        assert_eq!(pclass.len(), flats.len());
        let mut slots_of: Vec<u64> = vec![0];
        for g in &parts.groups {
            slots_of.push(g.rec.slot_words() as u64);
        }
        slots_of.push(0);
        // Recipe kinds of the groups' run words (one per run base word: about the lanes'
        // kinds): Own/B3/B2 (relative to the group's bases), imports (Carried/Answer/FrontEnd),
        // constants (Val/Aff), literal lanes (Slot).
        {
            let mut by: HashMap<char, [u64; 4]> = HashMap::new();
            for (i, g) in parts.groups.iter().enumerate() {
                let k = by
                    .entry(classes.get(i).copied().unwrap_or('?'))
                    .or_default();
                for r in &g.rec.runs {
                    for x in &r.base {
                        let j = match x {
                            Rc::Own(_) | Rc::B3(_) | Rc::B2(_) => 0,
                            Rc::Carried(_) | Rc::Answer(_) | Rc::FrontEnd(_) => 1,
                            Rc::Val(_) | Rc::Aff(..) => 2,
                            Rc::Slot(_) => 3,
                        };
                        k[j] += 1;
                    }
                }
            }
            let mut v: Vec<_> = by.into_iter().collect();
            v.sort_by_key(|x| x.0);
            for (c, k) in v {
                let t = (k[0] + k[1] + k[2] + k[3]).max(1) as f64;
                println!(
                    "D1 {block} {c}: run words by recipe: relative {:.1}% imports {:.1}% constants {:.1}% literal lanes {:.1}% (of {})",
                    100.0 * k[0] as f64 / t,
                    100.0 * k[1] as f64 / t,
                    100.0 * k[2] as f64 / t,
                    100.0 * k[3] as f64 / t,
                    t
                );
            }
        }
        for (i, g) in parts.groups.iter().enumerate() {
            let key = gkeys[i].clone();
            if !lit_meta.contains_key(&key) {
                let mut meta = Vec::new();
                for r in &g.rec.runs {
                    let lab = romv[&r.body].label;
                    for q in 0..r.count {
                        for x in &r.base {
                            if matches!(x, Rc::Slot(_)) {
                                meta.push((lab, q, r.count));
                            }
                        }
                    }
                }
                lit_meta.insert(key.clone(), meta);
            }
            lit.entry(key).or_default().push(LitInst {
                block: *block,
                class: classes.get(i).copied().unwrap_or('?'),
                f: g.f,
                b3: g.b3,
                b2: g.b2,
                label: g.args.label,
                gi: i,
                slots: g.rec.slots.clone(),
            });
        }
        // Census + descriptor, one part at a time, 1 thread.
        let order = ['f', 'F', 'W', 'P', 'K', 'C', 'E', 't', '?'];
        let mut cn: HashMap<char, Cn> = HashMap::new();
        let mut ar = Arena::default();
        // Per part: top nodes (with token offsets), tokens (entries), leaves.
        let mut tops: Vec<(Vec<u32>, Vec<u32>, Vec<Entry>)> = Vec::new();
        let mut lossless = true;
        let mut leaf_base = 0usize;
        let mut part_leaf0 = Vec::new();
        // Per part, each word's recipe kind (0 own, 1 B3, 2 B2, 3 import, 4 value, 5 literal
        // lane, 9 front / tail), aligned with the part's words.
        let mut kinds_of: Vec<Vec<u8>> = Vec::new();
        for (pi, f) in flats.iter().enumerate() {
            if pi == 0 || pi == flats.len() - 1 {
                kinds_of.push(vec![9; f.words.len()]);
                continue;
            }
            let g = &parts.groups[pi - 1];
            let mut k = Vec::with_capacity(f.words.len());
            for r in &g.rec.runs {
                for _ in 0..r.count {
                    for x in &r.base {
                        k.push(match x {
                            Rc::Own(_) => 0,
                            Rc::B3(_) => 1,
                            Rc::B2(_) => 2,
                            Rc::Carried(_) | Rc::Answer(_) | Rc::FrontEnd(_) => 3,
                            Rc::Val(_) | Rc::Aff(..) => 4,
                            Rc::Slot(_) => 5,
                        });
                    }
                }
            }
            assert_eq!(k.len(), f.words.len(), "kinds of part {pi}");
            kinds_of.push(k);
        }
        for (pi, f) in flats.iter().enumerate() {
            let per: Vec<(u128, &[u64])> =
                (0..f.len()).map(|k| (f.bodies[k], f.words_of(k))).collect();
            let x = cn.entry(pclass[pi]).or_default();
            x.parts += 1;
            x.leaves += per.len() as u64;
            x.slots += slots_of[pi];
            for (b, _) in &per {
                let body = &romv[b];
                x.instrs += body.n_instrs as u64;
                for c in 0..NUM_CHIPS {
                    if c == compiler::chip::B3L {
                        x.rows_b3l += body.rows[c] as u64;
                    } else {
                        x.rows += body.rows[c] as u64;
                    }
                }
            }
            let t = Instant::now();
            let ents = pool1.install(|| affine_runs(&per, |p| p.0, |p| p.1));
            let seq: Vec<u32> = ents.iter().map(|e| ar.tok(e)).collect();
            let (top, offs) = compress(&mut ar, &seq, &[], pmax);
            x.compress_ms += t.elapsed().as_secs_f64() * 1e3;
            x.tokens += ents.len() as u64;
            // Lossless check: the expansion equals the oracle's leaves.
            let mut ex: Vec<(u128, Vec<u64>)> = Vec::with_capacity(per.len());
            for &tn in &top {
                let nl = ar.nodes[tn as usize].nl;
                let lanes = ar.lanes_of(tn).to_vec();
                let mut extra = vec![0i64; nl];
                expand_node(&ar, tn, &lanes, &mut extra, &mut ex);
            }
            if ex.len() != per.len()
                || ex
                    .iter()
                    .zip(&per)
                    .any(|(a, b)| a.0 != b.0 || a.1.as_slice() != b.1)
            {
                lossless = false;
                let pos = ex
                    .iter()
                    .zip(&per)
                    .position(|(a, b)| a.0 != b.0 || a.1.as_slice() != b.1);
                println!(
                    "D1 {block}: part {pi} ({}) expansion DIFFERS: {} vs {} leaves, first at {:?}",
                    pclass[pi],
                    ex.len(),
                    per.len(),
                    pos
                );
            }
            part_leaf0.push(leaf_base);
            leaf_base += per.len();
            tops.push((top, offs, ents));
        }
        // Nodes count (all levels) per class.
        fn count_nodes(ar: &Arena, i: u32) -> (u64, u64) {
            match &ar.nodes[i as usize].kind {
                Kind::Tok { .. } => (1, 0),
                Kind::Rep { kids, .. } => {
                    let mut t = (1u64, 1u64);
                    for k in kids {
                        let (a, b) = count_nodes(ar, *k);
                        t.0 += a;
                        t.1 += b;
                    }
                    t
                }
            }
        }
        // Items + templates (all parts), per class index lists.
        let mut tmpl_ix: HashMap<[u8; 32], usize> = HashMap::new();
        let mut tmpls: Vec<Tmpl> = Vec::new();
        let mut items: Vec<It> = Vec::new();
        let mut item_class: Vec<char> = Vec::new();
        let mut per_all: Vec<(u128, &[u64])> = Vec::with_capacity(leaf_base);
        for f in &flats {
            for k in 0..f.len() {
                per_all.push((f.bodies[k], f.words_of(k)));
            }
        }
        let mut item_keys: Vec<([u8; 32], u64)> = Vec::new();
        let t_items = Instant::now();
        for (pi, (top, offs, ents)) in tops.iter().enumerate() {
            let x = cn.get_mut(&pclass[pi]).unwrap();
            let mut leaf = part_leaf0[pi];
            for (&tn, &o) in top.iter().zip(offs) {
                let _ = o;
                let (a, b) = count_nodes(&ar, tn);
                x.nodes += a;
                x.reps += b;
                let node = &ar.nodes[tn as usize];
                let (key, kids_tmpl, n, lanes, delta, per_inst): (
                    [u8; 32],
                    Option<Vec<u32>>,
                    u32,
                    Vec<u64>,
                    Vec<i64>,
                    usize,
                ) = match &node.kind {
                    Kind::Tok {
                        body,
                        count,
                        stride,
                    } => (
                        tmpl_id(&ar, None, None, *body),
                        None,
                        *count,
                        ar.lanes_of(tn).to_vec(),
                        stride.clone(),
                        1,
                    ),
                    Kind::Rep {
                        kids,
                        off,
                        n,
                        delta,
                    } => {
                        let per_inst: u64 = kids.iter().map(|k| ar.nodes[*k as usize].leaves).sum();
                        (
                            tmpl_id(&ar, Some(kids), Some(off), 0),
                            Some(kids.clone()),
                            *n,
                            ar.lanes_of(tn).to_vec(),
                            delta.clone(),
                            per_inst as usize,
                        )
                    }
                };
                let ti = match tmpl_ix.get(&key) {
                    Some(&t) => t,
                    None => {
                        let t = match &kids_tmpl {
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
                                let r = romv[body].rows;
                                t.first.push([0; NUM_CHIPS]);
                                t.first.push(r);
                                for c in 0..NUM_CHIPS {
                                    t.rows[c] = r[c] as u64;
                                }
                                t
                            }
                            Some(k) => tmpl_of(&ar, k, &romv),
                        };
                        tmpls.push(t);
                        tmpl_ix.insert(key, tmpls.len() - 1);
                        tmpls.len() - 1
                    }
                };
                let tm = &tmpls[ti];
                let inst: u64 = (0..per_inst)
                    .map(|j| romv[&per_all[leaf + j].0].n_instrs as u64)
                    .sum();
                let instrs_item = inst * n as u64;
                item_keys.push((key, instrs_item));
                for k in 0..=10usize {
                    if (n as u64) >= (1u64 << k) {
                        x.cov[k] += instrs_item;
                    }
                }
                if kids_tmpl.as_ref().is_some_and(|k| {
                    k.len() > 1 || matches!(ar.nodes[k[0] as usize].kind, Kind::Rep { .. })
                }) {
                    x.multi += instrs_item;
                }
                for c in 0..NUM_CHIPS {
                    x.v3_pages += pop(tm.rows[c]) * pop(n as u64);
                }
                x.items += 1;
                x.lanes += lanes.len() as u64;
                let kinds: Vec<u8> = {
                    let mut pos = Vec::new();
                    lane_positions(&ar, tn, o as usize, &mut pos);
                    let f = &flats[pi];
                    let mut k = Vec::with_capacity(lanes.len());
                    for t in pos {
                        let l = ents[t].first_seg;
                        k.extend_from_slice(
                            &kinds_of[pi][f.off[l] as usize..f.off[l + 1] as usize],
                        );
                    }
                    k
                };
                assert_eq!(kinds.len(), lanes.len(), "lane kinds");
                items.push(It {
                    tmpl: ti,
                    n,
                    lanes,
                    delta,
                    leaf0: leaf,
                    per: per_inst,
                    kinds,
                    red: Vec::new(),
                });
                item_class.push(pclass[pi]);
                leaf += per_inst * n as usize;
            }
            for e in ents {
                let b = &romv[&e.body];
                for c in 0..NUM_CHIPS {
                    x.v1_pages += pop(b.rows[c] as u64) * pop(e.count as u64);
                }
            }
        }
        let items_ms = t_items.elapsed().as_secs_f64() * 1e3;
        let reds = reductions(&mut items, &tmpls);
        {
            let mut by: HashMap<char, [u64; 4]> = HashMap::new();
            let mut nper: HashMap<usize, u64> = HashMap::new();
            for it in &items {
                *nper.entry(it.tmpl).or_default() += 1;
            }
            for (it, c) in items.iter().zip(&item_class) {
                let e = by.entry(*c).or_default();
                e[0] += it.lanes.len() as u64;
                e[1] += it.red.len() as u64;
                if nper[&it.tmpl] == 1 {
                    e[2] += 1;
                }
                e[3] += 1;
            }
            let fold = reds.iter().filter(|r| r.dfold).count();
            for k in ['f', 'F', 'W', 'P', 'K', 'C', 'E', 't'] {
                if let Some(e) = by.get(&k) {
                    println!(
                        "D1 {block} {k}: base-relative lanes: {} lanes -> {} per-item values ({:.1} %) | items alone in their template (this block) {} of {}",
                        e[0],
                        e[1],
                        100.0 * e[1] as f64 / e[0].max(1) as f64,
                        e[2],
                        e[3]
                    );
                }
            }
            println!(
                "D1 {block}: templates with deltas folded {fold} of {}",
                reds.len()
            );
        }
        {
            let tot: u64 = item_keys.iter().map(|x| x.1).sum();
            let old: u64 = item_keys
                .iter()
                .filter(|x| seen_keys.contains_key(&x.0))
                .map(|x| x.1)
                .sum();
            let mut mine: HashMap<[u8; 32], ()> = HashMap::new();
            for (k, _) in &item_keys {
                mine.insert(*k, ());
            }
            let new_t = mine.keys().filter(|k| !seen_keys.contains_key(*k)).count();
            println!(
                "D1 {block}: templates seen in an earlier block of this run: {} of {} new; instructions in items of earlier templates {:.1} % ({} blocks before)",
                new_t,
                mine.len(),
                100.0 * old as f64 / tot.max(1) as f64,
                jobs.iter().position(|j| j.0 == *block).unwrap_or(0)
            );
            for k in mine.keys() {
                seen_keys.insert(*k, ());
            }
        }
        println!(
            "D1 {block}: lossless {} | {} parts, {} leaves, {} items, {} templates (built in {items_ms:.0} ms, 1 thread, from the oracle), pmax {pmax}",
            if lossless { "YES" } else { "NO" },
            flats.len(),
            leaf_base,
            items.len(),
            tmpls.len()
        );
        let mut tot = Cn::default();
        for k in order {
            let Some(x) = cn.get(&k) else { continue };
            tot.parts += x.parts;
            tot.leaves += x.leaves;
            tot.instrs += x.instrs;
            tot.rows += x.rows;
            tot.rows_b3l += x.rows_b3l;
            tot.slots += x.slots;
            tot.tokens += x.tokens;
            tot.items += x.items;
            tot.nodes += x.nodes;
            tot.reps += x.reps;
            tot.lanes += x.lanes;
            tot.v1_pages += x.v1_pages;
            tot.v3_pages += x.v3_pages;
            tot.multi += x.multi;
            tot.compress_ms += x.compress_ms;
            for i in 0..11 {
                tot.cov[i] += x.cov[i];
            }
        }
        let line = |k: &str, x: &Cn| {
            let pc = |v: u64| 100.0 * v as f64 / x.instrs.max(1) as f64;
            println!(
                "D1 {block} {k}: parts {} instrs {} rows {} b3l {} leaves {} slots {} | tokens(v1 entries) {} -> items {} (nodes {}, reps {}) lanes {} | pages v1 {} v3 {} | cov n>=2 {:.1}% >=4 {:.1}% >=16 {:.1}% >=64 {:.1}% >=256 {:.1}% >=1024 {:.1}% | multi-leaf templates {:.1}% | compress {:.1} ms",
                x.parts,
                x.instrs,
                x.rows,
                x.rows_b3l,
                x.leaves,
                x.slots,
                x.tokens,
                x.items,
                x.nodes,
                x.reps,
                x.lanes,
                x.v1_pages,
                x.v3_pages,
                pc(x.cov[1]),
                pc(x.cov[2]),
                pc(x.cov[4]),
                pc(x.cov[6]),
                pc(x.cov[8]),
                pc(x.cov[10]),
                pc(x.multi),
                x.compress_ms
            );
        };
        for k in order {
            if let Some(x) = cn.get(&k) {
                line(&k.to_string(), x);
            }
        }
        line("ALL", &tot);
        // Distinct (template, chip, height) per class, and template cells.
        for k in order {
            let mut seen: HashMap<(usize, usize), ()> = HashMap::new();
            let mut dist_t: HashMap<usize, ()> = HashMap::new();
            for (it, ic) in items.iter().zip(&item_class) {
                if *ic != k {
                    continue;
                }
                dist_t.insert(it.tmpl, ());
                for c in 0..NUM_CHIPS {
                    if tmpls[it.tmpl].rows[c] > 0 {
                        seen.insert((it.tmpl, c), ());
                    }
                }
            }
            if dist_t.is_empty() {
                continue;
            }
            let cells: u64 = seen
                .keys()
                .map(|(t, c)| tmpls[*t].rows[*c] * mask[*c].len() as u64)
                .sum();
            println!(
                "D1 {block} {k}: distinct templates {} | distinct (template, chip) {} | template cells {}",
                dist_t.len(),
                seen.len(),
                cells
            );
        }
        if !do_eval {
            continue;
        }
        // Evaluation per class (and all): layout v3 over the class's items per chip, fast eval at
        // 1 thread (best of `reps`), the reference at `workers` threads.
        let mut classes_ev: Vec<char> = order.to_vec();
        classes_ev.push('*');
        for k in classes_ev {
            let idx: Vec<usize> = (0..items.len())
                .filter(|&i| k == '*' || item_class[i] == k)
                .collect();
            if idx.is_empty() {
                continue;
            }
            let sub: Vec<It> = idx
                .iter()
                .map(|&i| {
                    let it = &items[i];
                    It {
                        tmpl: it.tmpl,
                        n: it.n,
                        lanes: it.lanes.clone(),
                        delta: it.delta.clone(),
                        leaf0: it.leaf0,
                        per: it.per,
                        kinds: Vec::new(),
                        red: it.red.clone(),
                    }
                })
                .collect();
            let lay_items: Vec<Item> = sub
                .iter()
                .enumerate()
                .map(|(i, it)| Item {
                    rows: tmpls[it.tmpl].rows,
                    count: it.n,
                    e: i as u32,
                })
                .collect();
            let mut best = [f64::MAX; 5];
            let mut vals: Vec<Vec<FEE>> = Vec::new();
            let mut cells_t = 0usize;
            let mut pairs_t = 0usize;
            let mut npages = 0usize;
            let rows_c: Vec<u64> = (0..NUM_CHIPS)
                .map(|c| {
                    sub.iter()
                        .map(|it| tmpls[it.tmpl].rows[c] * it.n as u64)
                        .sum()
                })
                .collect();
            // Tables: each chip cut in tables of 2^tlog rows (the last padded to a power of two),
            // each with a point of its own (independent coordinates: the worst case; tables
            // that share their low coordinates would share their template sums).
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
            let jobs_of = |pages: &[Vec<super::super::Page>]| -> Vec<(usize, usize, Vec<super::super::Page>)> {
                let mut jobs = Vec::new();
                for c in 0..NUM_CHIPS {
                    if pages[c].is_empty() {
                        continue;
                    }
                    let tabs = tabs_of(c);
                    let mut out: Vec<Vec<super::super::Page>> = vec![Vec::new(); tabs.len()];
                    let mut stack: Vec<super::super::Page> = Vec::new();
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
                            out[t].push(q);
                        }
                    }
                    for (t, ps) in out.into_iter().enumerate() {
                        jobs.push((c, t, ps));
                    }
                }
                jobs
            };
            let point_of = |c: usize, t: usize| -> Vec<FEE> {
                super::super::random_point(
                    tabs_of(c)[t].1,
                    *block ^ ((c as u64) << 40) ^ ((t as u64) << 32) ^ 0xd1,
                )
            };
            let mut ntabs = 0usize;
            for _ in 0..reps {
                let mut ph = [0f64; 3];
                let (lay_ms, v, cells, pw, np, nt) = pool1.install(|| {
                    let t = Instant::now();
                    let pages: Vec<Vec<super::super::Page>> = (0..NUM_CHIPS)
                        .map(|c| layout_items_chip(&lay_items, c))
                        .collect();
                    let jobs = jobs_of(&pages);
                    let lay_ms = t.elapsed().as_secs_f64() * 1e3;
                    let pts: Vec<Vec<FEE>> =
                        jobs.iter().map(|(c, t, _)| point_of(*c, *t)).collect();
                    let mut v = Vec::new();
                    let (mut cells, mut pw, mut np) = (0, 0, 0);
                    for ((c, _, ps), pt) in jobs.iter().zip(&pts) {
                        np += ps.len();
                        let (o, ce, p) =
                            eval_desc(*c, &sub, &tmpls, ps, &romv, pt, mask[*c].len(), &mut ph);
                        cells += ce;
                        pw += p;
                        v.push(o);
                    }
                    (lay_ms, v, cells, pw, np, jobs.len())
                });
                let tot_ms = lay_ms + (ph[0] + ph[1] + ph[2]) / 1e6;
                if tot_ms < best[0] {
                    best = [tot_ms, lay_ms, ph[0] / 1e6, ph[1] / 1e6, ph[2] / 1e6];
                }
                vals = v;
                cells_t = cells;
                pairs_t = pw;
                npages = np;
                ntabs = nt;
            }
            // The base-relative reduction, same layout, same points.
            let mut best_r = [f64::MAX; 5];
            let mut vals_r: Vec<Vec<FEE>> = Vec::new();
            let mut work_r = 0usize;
            for _ in 0..reps {
                let mut ph = [0f64; 3];
                let (lay_ms, v, wk) = pool1.install(|| {
                    let t = Instant::now();
                    let pages: Vec<Vec<super::super::Page>> = (0..NUM_CHIPS)
                        .map(|c| layout_items_chip(&lay_items, c))
                        .collect();
                    let jobs = jobs_of(&pages);
                    let lay_ms = t.elapsed().as_secs_f64() * 1e3;
                    let pts: Vec<Vec<FEE>> =
                        jobs.iter().map(|(c, t, _)| point_of(*c, *t)).collect();
                    let mut v = Vec::new();
                    let mut wk = 0usize;
                    for ((c, _, ps), pt) in jobs.iter().zip(&pts) {
                        let (o, w) = eval_rel(
                            *c,
                            &sub,
                            &tmpls,
                            &reds,
                            ps,
                            &romv,
                            pt,
                            mask[*c].len(),
                            &mut ph,
                        );
                        wk += w;
                        v.push(o);
                    }
                    (lay_ms, v, wk)
                });
                let tot_ms = lay_ms + (ph[0] + ph[1] + ph[2]) / 1e6;
                if tot_ms < best_r[0] {
                    best_r = [tot_ms, lay_ms, ph[0] / 1e6, ph[1] / 1e6, ph[2] / 1e6];
                }
                vals_r = v;
                work_r = wk;
            }
            let b3 = compiler::chip::B3L;
            let mut verdict = String::from("not checked");
            if do_ref {
                let pages: Vec<Vec<super::super::Page>> = (0..NUM_CHIPS)
                    .map(|c| layout_items_chip(&lay_items, c))
                    .collect();
                let jobs = jobs_of(&pages);
                let (mut eq, mut df) = (0usize, 0usize);
                let mut bad = Vec::new();
                pool.install(|| {
                    for (ji, (c, t, ps)) in jobs.iter().enumerate() {
                        let want = reference(
                            *c,
                            &sub,
                            &tmpls,
                            ps,
                            &per_all,
                            &romv,
                            &point_of(*c, *t),
                            mask[*c].len(),
                        );
                        if want == vals[ji] && want == vals_r[ji] {
                            eq += 1;
                        } else {
                            df += 1;
                            bad.push((*c, *t));
                        }
                    }
                });
                verdict = if df == 0 {
                    format!("EQUAL {eq} tables")
                } else {
                    format!("DIFFER {df} tables {bad:?} (equal {eq})")
                };
            }
            println!(
                "D1 {block} EVAL {k}: 1 thread best of {reps}: {:.2} ms = layout {:.2} + setup {:.2} + template sums {:.2} + pages {:.2} | {} items, {} pages in {} tables (2^{tlog}), template cells {}, lane-col products {} | rows by chip {:?} | reference: {verdict}",
                best[0],
                best[1],
                best[2],
                best[3],
                best[4],
                sub.len(),
                npages,
                ntabs,
                cells_t,
                pairs_t,
                rows_c
            );
            println!(
                "D1 {block} EVAL-REL {k}: 1 thread best of {reps}: {:.2} ms = layout {:.2} + setup {:.2} + template sums {:.2} + pages {:.2} | products per page work {} | reference (both evaluators): {verdict}",
                best_r[0], best_r[1], best_r[2], best_r[3], best_r[4], work_r
            );
            let _ = b3;
        }
    }
    lit_report(&lit, &lit_meta);
}

/// One group instance's literal lanes and bases.
struct LitInst {
    block: u64,
    class: char,
    f: u64,
    b3: u64,
    b2: u64,
    label: u64,
    gi: usize,
    slots: Vec<u64>,
}

/// The literal-lane census: per group key with >= 2 instances in the run, each literal position
/// classified across the instances: constant; base-relative (value minus the group's first
/// address / B3L / B2L row constant); affine in the commit label; else varying (by its body's
/// label). Within an instance: positions in a run of n >= 2 whose values are affine in the repeat.
fn lit_report(
    lit: &HashMap<String, Vec<LitInst>>,
    meta: &HashMap<String, Vec<(&'static str, u32, u32)>>,
) {
    // (class, category) -> per block words; category: a const, b base, l label, v varying,
    // s single instance, m mismatched lengths.
    let mut words: HashMap<(char, char), HashMap<u64, u64>> = HashMap::new();
    let mut by_label: HashMap<(char, &'static str), (u64, u64)> = HashMap::new();
    let mut qaff: HashMap<char, (u64, u64)> = HashMap::new();
    let mut samples: Vec<String> = Vec::new();
    let mut keys: Vec<&String> = lit.keys().collect();
    keys.sort();
    for key in keys {
        let inst = &lit[key];
        let class = inst[0].class;
        let n = inst[0].slots.len();
        let add = |words: &mut HashMap<(char, char), HashMap<u64, u64>>, cat: char, w: &[u64]| {
            for (it, &c) in inst.iter().zip(w) {
                *words
                    .entry((class, cat))
                    .or_default()
                    .entry(it.block)
                    .or_default() += c;
            }
        };
        if inst.iter().any(|i| i.slots.len() != n) {
            let w: Vec<u64> = inst.iter().map(|i| i.slots.len() as u64).collect();
            add(&mut words, 'm', &w);
            continue;
        }
        if inst.len() < 2 {
            add(&mut words, 's', &[n as u64]);
            continue;
        }
        let m = &meta[key];
        let mut cnt: HashMap<char, u64> = HashMap::new();
        for j in 0..n {
            let v0 = inst[0].slots[j];
            let all = |f: &dyn Fn(&LitInst) -> i128| {
                let d0 = f(&inst[0]);
                inst.iter().all(|i| f(i) == d0)
            };
            let cat = if inst.iter().all(|i| i.slots[j] == v0) {
                'a'
            } else if all(&|i: &LitInst| i.slots[j] as i128 - i.f as i128)
                || all(&|i: &LitInst| i.slots[j] as i128 - i.b3 as i128)
                || all(&|i: &LitInst| i.slots[j] as i128 - i.b2 as i128)
            {
                'b'
            } else {
                // Affine in the label: one slope over every pair with a different label.
                let l0 = inst[0].label as i128;
                let mut slope: Option<i128> = None;
                let mut ok = true;
                for i in &inst[1..] {
                    let dl = i.label as i128 - l0;
                    let dv = i.slots[j] as i128 - v0 as i128;
                    if dl == 0 {
                        if dv != 0 {
                            ok = false;
                        }
                        continue;
                    }
                    if dv % dl != 0 {
                        ok = false;
                        break;
                    }
                    match slope {
                        None => slope = Some(dv / dl),
                        Some(s) if s == dv / dl => {}
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok && slope.is_some() {
                    'l'
                } else if all(&|i: &LitInst| i.slots[j] as i128 - i.gi as i128) {
                    'g'
                } else {
                    'v'
                }
            };
            *cnt.entry(cat).or_default() += 1;
            if cat == 'v' {
                let e = by_label.entry((class, m[j].0)).or_default();
                e.0 += 1;
                e.1 += inst.len() as u64;
                if samples.len() < 40
                    && samples
                        .iter()
                        .filter(|s| s.starts_with(&format!("{class} {}", m[j].0)))
                        .count()
                        < 3
                {
                    let vals: Vec<String> = inst
                        .iter()
                        .take(6)
                        .map(|i| format!("{}:{}", i.block % 1000, i.slots[j]))
                        .collect();
                    samples.push(format!(
                        "{class} {} pos {j} (q {} of {}): {}",
                        m[j].0,
                        m[j].1,
                        m[j].2,
                        vals.join(" ")
                    ));
                }
            }
            if m[j].2 >= 2 && m[j].1 == 0 {
                // A run's literal position: affine in the repeat in every instance?
                let _ = j;
            }
        }
        for (cat, c) in cnt {
            let w: Vec<u64> = inst.iter().map(|_| c).collect();
            add(&mut words, cat, &w);
        }
        // Within instance: each literal position's run (consecutive slots of one run share
        // (label, count)); affine in q per instance, same stride across instances.
        let mut j = 0usize;
        while j < n {
            let (lab, q, c) = m[j];
            if c >= 2 && q == 0 {
                // Slots per repeat: positions with q == 0 of this run.
                let mut per = 0usize;
                while j + per < n && m[j + per].1 == 0 && m[j + per].0 == lab && m[j + per].2 == c {
                    per += 1;
                }
                let span = per * c as usize;
                if j + span <= n {
                    let mut aff_all = true;
                    for i in inst {
                        for w in 0..per {
                            let a = i.slots[j + w] as i128;
                            let d = i.slots[j + per + w] as i128 - a;
                            for q in 2..c as usize {
                                if i.slots[j + q * per + w] as i128 - a != d * q as i128 {
                                    aff_all = false;
                                }
                            }
                        }
                    }
                    let e = qaff.entry(class).or_default();
                    if aff_all {
                        e.0 += span as u64;
                    }
                    e.1 += span as u64;
                    j += span;
                    continue;
                }
            }
            j += 1;
        }
    }
    let blocks: Vec<u64> = {
        let mut b: Vec<u64> = lit.values().flatten().map(|i| i.block).collect();
        b.sort();
        b.dedup();
        b
    };
    for b in [25481021u64, 26655060] {
        if !blocks.contains(&b) {
            continue;
        }
        for class in ['K', 'C', 'F', 'W', 'P', 'E'] {
            let g = |cat: char| {
                words
                    .get(&(class, cat))
                    .and_then(|m| m.get(&b))
                    .copied()
                    .unwrap_or(0)
            };
            let tot: u64 = ['a', 'b', 'l', 'g', 'v', 's', 'm']
                .iter()
                .map(|c| g(*c))
                .sum();
            if tot == 0 {
                continue;
            }
            println!(
                "D1 LIT {b} {class}: literal words {tot} | const across instances {} | base-relative {} | affine in label {} | group index + constant {} | varying {} | key seen once in the run {} | lengths differ {}",
                g('a'),
                g('b'),
                g('l'),
                g('g'),
                g('v'),
                g('s'),
                g('m')
            );
        }
    }
    for (class, (a, t)) in &qaff {
        println!(
            "D1 LIT {class}: literal positions in runs of n >= 2 affine in the repeat in every instance: {a} of {t}"
        );
    }
    let mut bl: Vec<_> = by_label.into_iter().collect();
    bl.sort_by(|a, b| b.1.0.cmp(&a.1.0));
    for ((class, lab), (pos, iw)) in bl.iter().take(40) {
        println!("D1 LIT VARYING {class} {lab}: {pos} positions ({iw} instance-words)");
    }
    for s in samples {
        println!("D1 LIT SAMPLE {s}");
    }
}

/// Condition A of the idea review, measured on the emitter's own code: per group of the classes
/// in `D1_KCLASS` (default K), at 1 thread, the stripped run (the emitter's control flow with
/// every instruction only counted, literal lanes captured: what the verifier's capture runs
/// today) best of `D1_REPS`; then a timed run (every scope timed, the three value branches and
/// the literal rows counted by the scope on top of the stack). The control flow down to the
/// template calls = stripped minus the innermost scopes' time (the template bodies).
#[test]
#[ignore]
fn desc_kflow() {
    use super::super::super::builder::census_hook::{self as hk, walk};
    use super::super::tests::{read_jobs_from, statement_and_map};
    let jobs = read_jobs_from(&std::env::var("D1_JOBS").expect("D1_JOBS"));
    let reps: usize = std::env::var("D1_REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3);
    let cls: Vec<char> = std::env::var("D1_KCLASS")
        .unwrap_or_else(|_| "K".into())
        .chars()
        .collect();
    let pool1 = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    for (block, elf_path, proof) in &jobs {
        let elf = std::fs::read(elf_path).expect("elf");
        let table: &'static ShapeTable = Box::leak(Box::new(
            ShapeTable::from_release(&elf).expect("shape table"),
        ));
        let (stm, map) = statement_and_map(std::path::Path::new(proof));
        if map.is_some() {
            continue;
        }
        use super::super::super::whir_block::s2::SHAPES;
        SHAPES.with(|s| s.set(Some(table)));
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let opts = super::super::super::proof::block_base_options_under(&format.zf);
        let plan = super::super::super::levels::level_plan_with(
            elf.as_slice().into(),
            &opts,
            &format,
            stm.view(),
            super::super::super::whir_block::PreparedRootsFrom::Commit,
            None,
            false,
        )
        .expect("plan");
        SHAPES.with(|s| s.set(None));
        pool1.install(|| {
            SHAPES.with(|s| s.set(Some(table)));
            let classes = plan.leaf_classes_for_test();
            let groups = plan.s2_groups_of(PartsOf::Closed).expect("groups");
            let t = Instant::now();
            let mut b = plan.closed_block_builder();
            let mut at = 0u32;
            hk::ON.with(|o| o.set(true));
            hk::N.with(|n| n.set(0));
            hk::MARKS.with(|m| m.borrow_mut().clear());
            let front = plan
                .s2_emit_front_of(PartsOf::Closed, &mut b, &mut at)
                .expect("front");
            hk::ON.with(|o| o.set(false));
            let front_marks = hk::MARKS.with(|m| std::mem::take(&mut *m.borrow_mut()));
            let front_piece = b.seal();
            let front_end = front_piece.end_addr;
            let release_pos = front_marks
                .iter()
                .find(|m| m.1 == "release_end")
                .map(|m| m.0)
                .expect("release mark");
            let mut absolute = vec![false; front_end as usize + 1];
            for ins in &front_piece.instrs[..release_pos] {
                if let Instr::Const { out, .. } = ins {
                    absolute[out.0 as usize] = true;
                }
            }
            let absolute: Arc<[bool]> = absolute.into();
            let front_ms = t.elapsed().as_secs_f64() * 1e3;
            // Per class: groups, args ms, stripped ms, timed ms, inner ms, inner calls, literal words.
            let mut sums: HashMap<char, [f64; 7]> = HashMap::new();
            let mut labels: HashMap<&'static str, walk::LabelTime> = HashMap::new();
            // desc1t stage 1 per class: node-run ms, nodes, repeats in nodes, groups EQUAL.
            let mut desc_sums: HashMap<char, [f64; 4]> = HashMap::new();
            let mut digest_bad = 0usize;
            let mut hint_at: HashMap<(&'static str, u32), u64> = HashMap::new();
            // Per class, per cut depth: template calls, instructions inside them, all instructions.
            let mut depth: HashMap<char, Vec<[u64; 3]>> = HashMap::new();
            const SIZES: [usize; 11] = [1, 4, 16, 64, 256, 1024, 4096, 16384, 65536, 1 << 20, usize::MAX];
            let mut bysize: HashMap<char, Vec<[u64; 5]>> = HashMap::new();
            let mut where_calls: HashMap<(char, &'static str, &'static str), u64> = HashMap::new();
            let mut branches: HashMap<(char, &'static str, &'static str, bool), u64> =
                HashMap::new();
            let mut run = |b: &mut LfmBuilder, g: usize| -> (f64, usize) {
                let t = Instant::now();
                let first = b.next_addr();
                b.resume_at(first, 0, &[]).expect("resume");
                hk::STRIP.with(|x| x.set(true));
                hk::CAPTURE.with(|c| *c.borrow_mut() = Some(Vec::new()));
                let mut at = 0u32;
                let r = plan.s2_emit_group(b, &front, g, &mut at);
                hk::STRIP.with(|x| x.set(false));
                let cap = hk::CAPTURE
                    .with(|c| c.borrow_mut().take())
                    .unwrap_or_default();
                r.expect("group");
                let _ = b.seal();
                (t.elapsed().as_secs_f64() * 1e3, cap.len())
            };
            for (i, &g) in groups.iter().enumerate() {
                let c = classes.get(i).copied().unwrap_or('?');
                if !cls.contains(&c) {
                    continue;
                }
                let ta = Instant::now();
                let _args = plan.s2_group_args(&front, g).expect("args");
                let args_ms = ta.elapsed().as_secs_f64() * 1e3;
                let mut best = f64::MAX;
                let mut lits = 0usize;
                for _ in 0..reps {
                    let (ms, l) = run(&mut b, g);
                    best = best.min(ms);
                    lits = l;
                }
                // desc1t stage 1: the same stripped run with the declared repeats as nodes.
                let mut best_d = f64::MAX;
                let mut nodes = (0u64, 0u64);
                for _ in 0..reps {
                    hk::DESC.with(|d| d.set(true));
                    hk::REPEATS.with(|r| r.set((0, 0)));
                    hk::LAST.with(|l| l.set(None));
                    let (ms, _) = run(&mut b, g);
                    hk::DESC.with(|d| d.set(false));
                    nodes = hk::REPEATS.with(|r| r.get());
                    best_d = best_d.min(ms);
                }
                // Exactness: the structural stream digest of the plain stripped run against the
                // node run's (each node's expansion fed to the digest).
                let digest_of = |b: &mut LfmBuilder, desc: bool| -> [u8; 32] {
                    let (carried, answers, hinted_end) = plan.s2_group_args(&front, g).expect("args");
                    let first = b.next_addr();
                    b.resume_at(first, 0, &[]).expect("resume");
                    hk::STRIP.with(|x| x.set(true));
                    hk::DESC.with(|d| d.set(desc));
                    hk::LAST.with(|l| l.set(None));
                    hk::STREAM.with(|s| {
                        *s.borrow_mut() = Some(Box::new(hk::StreamDigest::new(
                            first,
                            front_end,
                            hinted_end,
                            &carried,
                            &answers,
                            absolute.clone(),
                        )))
                    });
                    let mut at = 0u32;
                    let r = plan.s2_emit_group(b, &front, g, &mut at);
                    hk::STRIP.with(|x| x.set(false));
                    hk::DESC.with(|d| d.set(false));
                    let d = hk::STREAM.with(|s| s.borrow_mut().take()).expect("digest");
                    let outputs = r.expect("group");
                    let addrs = b.next_addr() - first;
                    let _ = b.seal();
                    let outs: Vec<(u64, u64)> = outputs
                        .iter()
                        .map(|(n, dd)| (n.addr().0 - first, dd.addr().0 - first))
                        .collect();
                    d.finish(addrs, &outs)
                };
                let same = digest_of(&mut b, false) == digest_of(&mut b, true);
                if !same {
                    digest_bad += 1;
                }
                let e2 = desc_sums.entry(c).or_default();
                e2[0] += best_d;
                e2[1] += nodes.0 as f64;
                e2[2] += nodes.1 as f64;
                e2[3] += u64::from(same) as f64;
                // The timed run.
                let _ = walk::take();
                hk::ON.with(|o| o.set(true));
                hk::N.with(|n| n.set(0));
                hk::MARKS.with(|m| m.borrow_mut().clear());
                hk::TIMED.with(|o| o.set(true));
                hk::BRANCHES.with(|x| *x.borrow_mut() = Some(HashMap::new()));
                hk::HINT_AT.with(|x| *x.borrow_mut() = Some(HashMap::new()));
                let (tms, _) = run(&mut b, g);
                for (k, n) in hk::HINT_AT.with(|x| x.borrow_mut().take()).unwrap_or_default() {
                    *hint_at.entry(k).or_default() += n;
                }
                hk::TIMED.with(|o| o.set(false));
                hk::ON.with(|o| o.set(false));
                let marks = hk::MARKS.with(|m| std::mem::take(&mut *m.borrow_mut()));
                let total = hk::N.with(|n| n.get());
                {
                    // Scopes from the marks: (depth, enter, leave, innermost).
                    let mut stack: Vec<(usize, bool)> = Vec::new();
                    let mut scopes: Vec<(usize, usize, usize, bool)> = Vec::new();
                    let mut slabel: HashMap<(usize, usize, usize), (&'static str, &'static str)> =
                        HashMap::new();
                    let mut lstack: Vec<&'static str> = Vec::new();
                    for &(at, lab, enter) in &marks {
                        if enter {
                            if let Some(t) = stack.last_mut() {
                                t.1 = true;
                            }
                            stack.push((at, false));
                            lstack.push(lab);
                        } else {
                            let (e, kid) = stack.pop().expect("balanced");
                            lstack.pop();
                            let parent = lstack.last().copied().unwrap_or("-");
                            scopes.push((stack.len(), e, at, !kid));
                            slabel.insert((stack.len(), e, at), (lab, parent));
                        }
                    }
                    // Templates = the outermost scopes of at most S instructions (and every
                    // innermost scope); calls and instructions they cover, per S.
                    let mut pre = scopes.clone();
                    pre.sort_by(|a, b| a.1.cmp(&b.1).then(b.2.cmp(&a.2)));
                    let ev = bysize.entry(c).or_insert_with(|| vec![[0u64; 5]; SIZES.len()]);
                    for (si, &smax) in SIZES.iter().enumerate() {
                        let (mut calls, mut cov, mut until) = (0u64, 0u64, 0usize);
                        let mut kinds: HashMap<(usize, usize), ()> = HashMap::new();
                        // Loop calls: consecutive calls of one label and size, one after the
                        // other at one depth, as one call (a repeat scope around the loop).
                        let mut loops = 0u64;
                        let mut last: Option<(usize, usize, &'static str, usize)> = None;
                        for &(sd, a, z, inn) in &pre {
                            if a < until && z <= until {
                                continue;
                            }
                            if z - a <= smax || inn {
                                calls += 1;
                                cov += (z - a) as u64;
                                until = z;
                                kinds.insert((sd, z - a), ());
                                let lab = slabel[&(sd, a, z)].0;
                                let same = last.is_some_and(|(ld, lz, ll, lsz)| {
                                    ld == sd && lz == a && ll == lab && lsz == z - a
                                });
                                if !same {
                                    loops += 1;
                                }
                                last = Some((sd, z, lab, z - a));
                                if si == 8 {
                                    let k = slabel[&(sd, a, z)];
                                    *where_calls.entry((c, k.0, k.1)).or_default() += 1;
                                }
                            }
                        }
                        ev[si][4] += loops;
                        ev[si][0] += calls;
                        ev[si][1] += cov;
                        ev[si][2] += total as u64;
                        ev[si][3] = ev[si][3].max(kinds.len() as u64);
                    }
                    let e = depth.entry(c).or_insert_with(|| vec![[0u64; 3]; 24]);
                    for d in 0..24usize {
                        let (mut calls, mut cov) = (0u64, 0u64);
                        for &(sd, a, z, inn) in &scopes {
                            if sd == d || (inn && sd < d) {
                                calls += 1;
                                cov += (z - a) as u64;
                            }
                        }
                        e[d][0] += calls;
                        e[d][1] += cov;
                        e[d][2] += total as u64;
                    }
                }
                let st = walk::take();
                let br = hk::BRANCHES.with(|x| x.borrow_mut().take()).unwrap_or_default();
                let e = sums.entry(c).or_default();
                e[0] += 1.0;
                e[1] += args_ms;
                e[2] += best;
                e[3] += tms;
                e[4] += st.inner_ns as f64 / 1e6;
                e[5] += st.inner_n as f64;
                e[6] += lits as f64;
                for (l, x) in st.labels {
                    let y = labels.entry(l).or_default();
                    y.n += x.n;
                    y.excl_ns += x.excl_ns;
                    y.inner_n += x.inner_n;
                    y.inner_ns += x.inner_ns;
                }
                for ((k, top, f), n) in br {
                    *branches.entry((c, k, top, f)).or_default() += n;
                }
            }
            println!("D1 KFLOW {block}: front {front_ms:.1} ms (1 thread, once a block)");
            for c in &cls {
                let (Some(e), Some(d)) = (sums.get(c), desc_sums.get(c)) else { continue };
                println!(
                    "D1 STAGE1 {block} {c}: stripped run {:.1} ms -> with hint runs as repeat nodes {:.1} ms | hints {} in {} nodes | innermost calls {} -> {} | structural digest EQUAL {} of {} groups",
                    e[2],
                    d[0],
                    d[2],
                    d[1],
                    e[5],
                    e[5] - d[2] + d[1],
                    d[3],
                    e[0]
                );
            }
            let mut hv: Vec<_> = hint_at.iter().collect();
            hv.sort_by(|a, b| b.1.cmp(a.1));
            for ((f, l), n) in hv.iter().take(12) {
                println!("D1 STAGE1 {block} hints from {f}:{l}: {n}");
            }
            if digest_bad > 0 {
                println!("D1 STAGE1 {block}: {digest_bad} groups DIFFER");
            }
            for c in &cls {
                let Some(e) = sums.get(c) else { continue };
                println!(
                    "D1 KFLOW {block} {c}: {} groups | args {:.2} ms | stripped run best of {reps} {:.1} ms | timed run {:.1} ms, innermost scopes {:.1} ms in {} calls | control flow above the template calls: lo {:.1} ms (stripped - inner), hi {:.1} ms (timed - inner) | + calls x 41-47 ns = {:.1}-{:.1} ms | literal words {}",
                    e[0],
                    e[1],
                    e[2],
                    e[3],
                    e[4],
                    e[5],
                    e[2] - e[4],
                    e[3] - e[4],
                    e[5] * 41e-6,
                    e[5] * 47e-6,
                    e[6]
                );
            }
            for c in &cls {
                let (Some(dv), Some(e)) = (depth.get(c), sums.get(c)) else { continue };
                for (d, x) in dv.iter().enumerate() {
                    if x[0] == 0 {
                        continue;
                    }
                    let gap = 1.0 - x[1] as f64 / x[2].max(1) as f64;
                    println!(
                        "D1 KFLOW {block} {c} cut at depth {d}: template calls {} | instructions outside them {:.1} % | MODEL walk = stripped x outside share {:.1} ms + calls x 45 ns {:.1} ms = {:.1} ms",
                        x[0],
                        100.0 * gap,
                        e[2] * gap,
                        x[0] as f64 * 45e-6,
                        e[2] * gap + x[0] as f64 * 45e-6
                    );
                }
            }
            for c in &cls {
                let (Some(dv), Some(e)) = (bysize.get(c), sums.get(c)) else { continue };
                for (si, x) in dv.iter().enumerate() {
                    let gap = 1.0 - x[1] as f64 / x[2].max(1) as f64;
                    println!(
                        "D1 KFLOW {block} {c} templates = outermost scopes of <= {} instrs: calls {} (distinct (depth, size) in one group <= {}) | instructions outside them {:.1} % | MODEL walk = stripped x outside share {:.1} ms + calls x 45 ns {:.1} ms = {:.1} ms | with loop calls: {} calls, {:.1} ms",
                        if SIZES[si] == usize::MAX { "inf".to_string() } else { SIZES[si].to_string() },
                        x[0],
                        x[3],
                        100.0 * gap,
                        e[2] * gap,
                        x[0] as f64 * 45e-6,
                        e[2] * gap + x[0] as f64 * 45e-6,
                        x[4],
                        e[2] * gap + x[4] as f64 * 45e-6
                    );
                }
            }
            let mut wc: Vec<_> = where_calls.iter().collect();
            wc.sort_by(|a, b| b.1.cmp(a.1));
            for ((c, l, p), n) in wc.iter().take(12) {
                println!("D1 KFLOW {block} {c} calls at <= 65536 instrs: {l} under {p}: {n}");
            }
            // Labels: always innermost (template bodies) or not.
            let innermost = |l: &str| labels.get(l).is_some_and(|x| x.inner_n == x.n);
            let mut lv: Vec<_> = labels.iter().collect();
            lv.sort_by(|a, b| b.1.excl_ns.cmp(&a.1.excl_ns));
            for (l, x) in lv.iter().take(25) {
                println!(
                    "D1 KFLOW {block} scope {l}: entered {} | innermost {} ({:.2} ms) | exclusive {:.2} ms",
                    x.n,
                    x.inner_n,
                    x.inner_ns as f64 / 1e6,
                    x.excl_ns as f64 / 1e6
                );
            }
            // Branches by class, kind, fired, and whether the scope on top is a template body.
            let mut agg: HashMap<(char, &'static str, bool, bool), u64> = HashMap::new();
            let mut where_: HashMap<(char, &'static str, bool), Vec<(&'static str, u64)>> =
                HashMap::new();
            for (&(c, k, top, f), &n) in &branches {
                *agg.entry((c, k, f, innermost(top))).or_default() += n;
                where_.entry((c, k, f)).or_default().push((top, n));
            }
            let mut av: Vec<_> = agg.into_iter().collect();
            av.sort();
            for ((c, k, f, inn), n) in av {
                println!(
                    "D1 KFLOW {block} {c} branch {k} {}: {n} ({})",
                    if f { "FIRED" } else { "not fired" },
                    if inn { "inside a template body" } else { "above the template calls" }
                );
            }
            let mut wv: Vec<_> = where_.into_iter().collect();
            wv.sort_by_key(|x| x.0);
            for (k, mut v) in wv {
                v.sort_by(|a, b| b.1.cmp(&a.1));
                let s: Vec<String> = v.iter().take(6).map(|(l, n)| format!("{l}:{n}")).collect();
                println!("D1 KFLOW {block} {} branch {} {}: by scope {}", k.0, k.1, if k.2 { "FIRED" } else { "not fired" }, s.join(" "));
            }
            SHAPES.with(|s| s.set(None));
        });
    }
}

/// kcreplay: K / C groups from the plan and the release macros, no emitter body call.
#[path = "sched2_kcreplay.rs"]
mod kcreplay;
