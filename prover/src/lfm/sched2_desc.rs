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
    // Template keys seen in earlier blocks of this run (out-of-sample reuse).
    let mut seen_keys: HashMap<u128, ()> = HashMap::new();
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
        let (parts, flats) = pool.install(|| {
            let mut st = Stats::default();
            let parts = walk_parts(&ctx, &plan, PartsOf::Closed, workers, &mut st).expect("walk");
            let mut st2 = Stats::default();
            let flats = expand_parts(&parts, workers, &mut st2);
            (parts, flats)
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
        // Census + descriptor, one part at a time, 1 thread.
        let order = ['f', 'F', 'W', 'P', 'K', 'C', 'E', 't', '?'];
        let mut cn: HashMap<char, Cn> = HashMap::new();
        let mut ar = Arena::default();
        // Per part: top nodes (with token offsets), tokens (entries), leaves.
        let mut tops: Vec<(Vec<u32>, Vec<u32>, Vec<Entry>)> = Vec::new();
        let mut lossless = true;
        let mut leaf_base = 0usize;
        let mut part_leaf0 = Vec::new();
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
        let mut tmpl_ix: HashMap<u128, usize> = HashMap::new();
        let mut tmpls: Vec<Tmpl> = Vec::new();
        let mut items: Vec<It> = Vec::new();
        let mut item_class: Vec<char> = Vec::new();
        let mut per_all: Vec<(u128, &[u64])> = Vec::with_capacity(leaf_base);
        for f in &flats {
            for k in 0..f.len() {
                per_all.push((f.bodies[k], f.words_of(k)));
            }
        }
        let mut item_keys: Vec<(u128, u64)> = Vec::new();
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
                    u128,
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
                    } => {
                        let mut h = Fh(0x1eaf, 1);
                        h.u(*body as u64);
                        h.u((*body >> 64) as u64);
                        (
                            h.fin(),
                            None,
                            *count,
                            ar.lanes_of(tn).to_vec(),
                            stride.clone(),
                            1,
                        )
                    }
                    Kind::Rep {
                        kids,
                        off,
                        n,
                        delta,
                    } => {
                        let per_inst: u64 = kids.iter().map(|k| ar.nodes[*k as usize].leaves).sum();
                        (
                            unit_sig(&ar, kids, off),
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
                items.push(It {
                    tmpl: ti,
                    n,
                    lanes,
                    delta,
                    leaf0: leaf,
                    per: per_inst,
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
        {
            let tot: u64 = item_keys.iter().map(|x| x.1).sum();
            let old: u64 = item_keys
                .iter()
                .filter(|x| seen_keys.contains_key(&x.0))
                .map(|x| x.1)
                .sum();
            let mut mine: HashMap<u128, ()> = HashMap::new();
            for (k, _) in &item_keys {
                mine.insert(*k, ());
            }
            let new_t = mine.keys().filter(|k| !seen_keys.contains_key(k)).count();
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
                        if want == vals[ji] {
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
            let _ = b3;
        }
    }
}
