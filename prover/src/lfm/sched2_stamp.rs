//! A piece template's leaf form (design B M1): what the walk's emission of the piece's body would
//! leave in the group's record, so a hit in the verifier's walk stamps it instead of running the
//! body ([`super::super::super::builder::kc_piece::PieceLib::stamping`]).
//!
//! The form is a small group record over the call: its leaves as affine runs whose recipes are the
//! call's own offsets, B3L / B2L rows from the call's first, port indices (held as
//! [`Rc::Carried`]), release addresses and literal lanes. It is recorded at release from the
//! walk's own leaves of every census call ([`of_call`]); two calls of one key must give one form.
//! What a body's leaves depend on beside the exact key is written down and checked at each stamp
//! ([`Stamp::fits`]): which ports are release constants (a template body holds those by address),
//! and which port pairs of a vector operand are not adjacent (an adjacent pair is one word). A call
//! that does not fit runs its body. Which handed-out select outputs the rest of the group reads is
//! checked at the group's end ([`StampCall::selects_hold`]); a group that differs is emitted in full.
//! The whole form is pinned by the verifier key (section (d) of the K / C bundle).

use super::super::super::instr::{B2lCv, B2lHalf, B3lBlock, B3lCv};
use super::*;

/// A read port that is not a release constant.
const CELL: u64 = u64::MAX;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Stamp {
    /// The call's ports (the exact key's count).
    n_ports: usize,
    /// The call's leaves (ports as `Rc::Carried`), in order.
    runs: Vec<Run>,
    /// The literal lanes of the runs' `Rc::Slot` words, in expansion order.
    lits: Vec<u64>,
    pub(crate) leaves: usize,
    pub(crate) b3: u64,
    pub(crate) b2: u64,
    /// Select outputs (own offsets, ascending) no one reads: `dropped` among them.
    unread: Vec<u64>,
    /// Handed-out select outputs the body does not read and the group must not read.
    dropped: Vec<u64>,
    /// Handed-out select outputs the body does not read and the group must read.
    kept: Vec<u64>,
    /// Ports read outside a pack: (port, its release address, or [`CELL`]).
    reads: Vec<(u32, u64)>,
    /// Port pairs `(i, j)` read one after the other in a vector operand: `j` must not be `i`'s
    /// next address.
    apart: Vec<(u32, u32)>,
}

/// One stamped call of a group.
pub(crate) struct StampCall {
    /// Its placeholder row.
    pub(crate) at: usize,
    pub(crate) what: Stamped,
}

pub(crate) enum Stamped {
    /// A piece call: its template, first address, and its ports in the library's port list.
    Piece {
        stamp: &'static Stamp,
        anchor: u64,
        ports: (usize, usize),
    },
    /// A run of `n` hints: the placeholder is the first.
    Hints { n: usize },
}

/// A stamped group whose reads of a call's select outputs are not the recorded ones.
pub(crate) const SELECTS: &str = "a stamped call's select outputs are read otherwise";

/// Where a stamped call's leaves go in a group's emitted leaves.
pub(crate) struct Splice {
    /// The emitted leaf it comes before (a hint run: its own first leaf).
    pub(crate) leaf: usize,
    /// Its index among the group's stamped calls.
    pub(crate) stamp: usize,
    /// The B3L / B2L rows before it.
    pub(crate) b3: u64,
    pub(crate) b2: u64,
}

/// A group's leaf count and cut with each stamped row taken as its call's leaves.
pub(crate) fn cut_expanded(
    leaves: &[(usize, usize)],
    mut calls: Vec<items::V3Call>,
    stamps: &[StampCall],
) -> Result<(usize, Vec<items::V3Call>), String> {
    let mut at = Vec::with_capacity(leaves.len() + 1);
    let (mut n, mut si) = (0usize, 0usize);
    for &(lo, _) in leaves {
        at.push(n);
        n += match stamps.get(si) {
            Some(c) if c.at == lo => {
                si += 1;
                c.leaves()
            }
            _ => 1,
        };
    }
    at.push(n);
    if si != stamps.len() {
        return Err("layout v3: a stamped call is not a leaf of its group".into());
    }
    for c in &mut calls {
        (c.lo, c.hi) = (at[c.lo], at[c.hi]);
    }
    Ok((n, calls))
}

/// Whether two records of one group are the same program: leaf for leaf in recipe form, their
/// literal lanes, sizes, outputs, unread selects and front reads.
pub(crate) fn same_record(a: &GroupRec, b: &GroupRec) -> Result<(), String> {
    let (x, y) = (kcclose::recipe_leaves(a), kcclose::recipe_leaves(b));
    if let Some(k) = (0..x.len().max(y.len())).find(|&k| x.get(k) != y.get(k)) {
        return Err(format!(
            "leaf {k} of {} / {}: {:?} vs {:?}",
            x.len(),
            y.len(),
            x.get(k),
            y.get(k)
        ));
    }
    let set = |r: &GroupRec| {
        let mut v: Vec<(u8, u64)> = r.front_reads.iter().map(rc_payload).collect();
        v.sort_unstable();
        v.dedup();
        v
    };
    for (ok, what) in [
        (a.slots == b.slots, "literal lanes"),
        ((a.addrs, a.b3, a.b2) == (b.addrs, b.b3, b.b2), "sizes"),
        (a.outputs == b.outputs, "outputs"),
        (a.unread == b.unread, "unread selects"),
        (set(a) == set(b), "front reads"),
    ] {
        if !ok {
            return Err(format!("other {what}"));
        }
    }
    Ok(())
}

impl StampCall {
    pub(crate) fn is_hints(&self) -> bool {
        matches!(self.what, Stamped::Hints { .. })
    }

    /// The call's B3L / B2L rows.
    pub(crate) fn rows(&self) -> (u64, u64) {
        match &self.what {
            Stamped::Piece { stamp, .. } => (stamp.b3, stamp.b2),
            Stamped::Hints { .. } => (0, 0),
        }
    }

    /// Whether the group reads the call's handed-out selects as recorded (`read`: an address the
    /// group reads).
    pub(crate) fn selects_hold(&self, read: &dyn Fn(Addr) -> bool) -> bool {
        match &self.what {
            Stamped::Piece { stamp, anchor, .. } => {
                stamp.kept.iter().all(|&o| read(Addr(anchor + o)))
                    && stamp.dropped.iter().all(|&o| !read(Addr(anchor + o)))
            }
            Stamped::Hints { .. } => true,
        }
    }

    /// The call's unread select outputs, as offsets of the group from `first`.
    pub(crate) fn unread_into(&self, first: u64, out: &mut Vec<u64>) {
        if let Stamped::Piece { stamp, anchor, .. } = &self.what {
            out.extend(stamp.unread.iter().map(|&o| anchor - first + o));
        }
    }

    /// A piece call's leaves appended to the group's runs ([`Stamp::push`]).
    pub(super) fn push(
        &self,
        rb: &mut RunsBuilder,
        first: u64,
        rows: (u64, u64),
        addrs: &[u64],
        rc: &dyn Fn(u64) -> Result<Rc, String>,
        w: &mut Vec<Rc>,
    ) -> Result<(), String> {
        match &self.what {
            Stamped::Piece {
                stamp,
                anchor,
                ports: (lo, hi),
            } => {
                let ports = addrs
                    .get(*lo..*hi)
                    .ok_or("a stamped call without its ports")?;
                let port = |i: u32| rc(ports[i as usize]);
                stamp.push(rb, anchor - first, rows, &port, w)
            }
            Stamped::Hints { .. } => Err("a hint run has no template".into()),
        }
    }

    /// The leaves the call stands for.
    pub(crate) fn leaves(&self) -> usize {
        match &self.what {
            Stamped::Piece { stamp, .. } => stamp.leaves,
            Stamped::Hints { n } => *n,
        }
    }
}

impl Stamp {
    /// Whether a call with these port addresses has this form's leaves (`abs`: a release constant
    /// or the zero cell).
    pub(crate) fn fits(&self, ports: &[u64], abs: impl Fn(u64) -> bool) -> bool {
        ports.len() == self.n_ports
            && self.reads.iter().all(|&(i, a)| {
                let p = ports[i as usize];
                if a == CELL { !abs(p) } else { p == a }
            })
            && self
                .apart
                .iter()
                .all(|&(i, j)| ports[j as usize] != ports[i as usize].wrapping_add(1))
    }

    /// Whether two forms are of calls with the same ports at release constants.
    pub(crate) fn same_reads(&self, other: &Self) -> bool {
        self.reads == other.reads
    }

    /// Appends the call's leaves to a group's runs: the call at own offset `a0` after `b3` / `b2`
    /// rows of the group, each port by `port`.
    fn push(
        &self,
        rb: &mut RunsBuilder,
        a0: u64,
        (b3, b2): (u64, u64),
        port: &dyn Fn(u32) -> Result<Rc, String>,
        w: &mut Vec<Rc>,
    ) -> Result<(), String> {
        let mut lit = 0usize;
        for run in &self.runs {
            let moving = run
                .base
                .iter()
                .zip(&run.stride)
                .any(|(r, &d)| d != 0 && matches!(r, Rc::Carried(_)));
            // Three leaves fix a run's strides whatever the run before it is; the rest only
            // count (a port that moves is resolved leaf by leaf).
            let one = if moving { run.count } else { run.count.min(3) };
            for q in 0..i64::from(one) {
                w.clear();
                for (r, &d) in run.base.iter().zip(&run.stride) {
                    w.push(match rc_moved(r, d.wrapping_mul(q)) {
                        Rc::Own(o) => Rc::Own(a0 + o),
                        Rc::B3(o) => Rc::B3(b3 + o),
                        Rc::B2(o) => Rc::B2(b2 + o),
                        Rc::Carried(i) => port(i)?,
                        Rc::Slot(_) => {
                            lit += 1;
                            Rc::Slot(self.lits[lit - 1])
                        }
                        other => other,
                    });
                }
                rb.push(run.body, w);
            }
            if run.count > one {
                let rest = run.count - one;
                let lanes = run.base.iter().filter(|r| matches!(r, Rc::Slot(_))).count();
                let n = lanes * rest as usize;
                rb.slots.extend_from_slice(&self.lits[lit..lit + n]);
                lit += n;
                rb.runs.last_mut().ok_or("a stamp without its run")?.count += rest;
            }
        }
        Ok(())
    }

    /// The release form: the runs, the literal lanes, then the checks (counts first, numbers as
    /// base-128 varints).
    pub(crate) fn encode(&self, out: &mut Vec<u8>) {
        put(out, self.n_ports as u64);
        put(out, self.runs.len() as u64);
        for r in &self.runs {
            out.extend_from_slice(&r.body.to_le_bytes());
            put(out, u64::from(r.count));
            put(out, r.base.len() as u64);
            for (x, &d) in r.base.iter().zip(&r.stride) {
                let (tag, v) = match *x {
                    Rc::Own(o) => (0u8, o),
                    Rc::B3(o) => (1, o),
                    Rc::B2(o) => (2, o),
                    Rc::Carried(i) => (3, u64::from(i)),
                    Rc::Val(v) => (4, v),
                    Rc::Slot(_) => (5, 0),
                    Rc::Answer(_) | Rc::FrontEnd(_) | Rc::Aff(..) => {
                        unreachable!("a stamp's recipes are its own, ports, values and literals")
                    }
                };
                out.push(tag | u8::from(d != 0) << 3);
                put(out, v);
                if d != 0 {
                    put(out, (d.wrapping_shl(1) ^ (d >> 63)) as u64);
                }
            }
        }
        put(out, self.lits.len() as u64);
        for x in &self.lits {
            out.extend_from_slice(&x.to_le_bytes());
        }
        for x in [self.leaves as u64, self.b3, self.b2] {
            put(out, x);
        }
        for v in [&self.unread, &self.dropped, &self.kept] {
            put(out, v.len() as u64);
            v.iter().for_each(|&x| put(out, x));
        }
        put(out, self.reads.len() as u64);
        for &(i, a) in &self.reads {
            put(out, u64::from(i));
            put(out, a);
        }
        put(out, self.apart.len() as u64);
        for &(i, j) in &self.apart {
            put(out, u64::from(i));
            put(out, u64::from(j));
        }
    }

    /// [`Self::encode`]'s inverse over a template of `n_addrs` addresses; `None` when a field is
    /// out of its range or the totals are not the runs'.
    pub(crate) fn decode(r: &mut &[u8], n_addrs: u64) -> Option<Self> {
        let n_ports = usize::try_from(get(r)?).ok()?;
        let n = count(r)?;
        let mut runs = Vec::with_capacity(n);
        let (mut leaves, mut lanes) = (0usize, 0usize);
        for _ in 0..n {
            let body = u128::from_le_bytes(take(r, 16)?.try_into().ok()?);
            let c = u32::try_from(get(r)?).ok().filter(|&c| c > 0)?;
            let nw = count(r)?;
            let (mut base, mut stride) = (Vec::with_capacity(nw), Vec::with_capacity(nw));
            for _ in 0..nw {
                let tag = take(r, 1)?[0];
                let v = get(r)?;
                let d = if tag & 8 != 0 {
                    let z = get(r)?;
                    (z >> 1) as i64 ^ -((z & 1) as i64)
                } else {
                    0
                };
                let last = i128::from(v) + i128::from(d) * i128::from(c - 1);
                let within = |n: u64| v < n && (0..i128::from(n)).contains(&last);
                base.push(match tag & !8 {
                    0 if within(n_addrs) => Rc::Own(v),
                    1 if last >= 0 => Rc::B3(v),
                    2 if last >= 0 => Rc::B2(v),
                    3 if within(n_ports as u64) => Rc::Carried(v as u32),
                    4 if (0..=i128::from(u64::MAX)).contains(&last) => Rc::Val(v),
                    5 if v == 0 && d == 0 => {
                        lanes = lanes.checked_add(c as usize)?;
                        Rc::Slot(0)
                    }
                    _ => return None,
                });
                stride.push(d);
            }
            leaves = leaves.checked_add(c as usize)?;
            runs.push(Run {
                body,
                count: c,
                base,
                stride,
            });
        }
        let n = count(r)?;
        let lits = take(r, n.checked_mul(8)?)?
            .chunks(8)
            .map(|c| c.try_into().map(u64::from_le_bytes).ok())
            .collect::<Option<Vec<_>>>()?;
        let (nl, b3, b2) = (get(r)?, get(r)?, get(r)?);
        let mut offs: [Vec<u64>; 3] = Default::default();
        for v in &mut offs {
            let n = count(r)?;
            for _ in 0..n {
                let x = get(r)?;
                if x >= n_addrs || v.last().is_some_and(|&l| l >= x) {
                    return None;
                }
                v.push(x);
            }
        }
        let port = |x: u64| u32::try_from(x).ok().filter(|&i| (i as usize) < n_ports);
        let n = count(r)?;
        let mut reads = Vec::with_capacity(n);
        for _ in 0..n {
            reads.push((port(get(r)?)?, get(r)?));
        }
        let n = count(r)?;
        let mut apart = Vec::with_capacity(n);
        for _ in 0..n {
            apart.push((port(get(r)?)?, port(get(r)?)?));
        }
        let [unread, dropped, kept] = offs;
        (leaves as u64 == nl && lanes == lits.len() && leaves > 0).then_some(Stamp {
            n_ports,
            runs,
            lits,
            leaves,
            b3,
            b2,
            unread,
            dropped,
            kept,
            reads,
            apart,
        })
    }
}

/// The next `n` bytes.
fn take<'a>(r: &mut &'a [u8], n: usize) -> Option<&'a [u8]> {
    if n > r.len() {
        return None;
    }
    let (a, b) = r.split_at(n);
    *r = b;
    Some(a)
}

/// A count of items of at least a byte each.
fn count(r: &mut &[u8]) -> Option<usize> {
    let n = usize::try_from(get(r)?).ok()?;
    (n <= r.len()).then_some(n)
}

fn put(out: &mut Vec<u8>, mut x: u64) {
    while x >= 0x80 {
        out.push(x as u8 | 0x80);
        x >>= 7;
    }
    out.push(x as u8);
}

/// A canonical base-128 varint.
fn get(r: &mut &[u8]) -> Option<u64> {
    let mut x = 0u64;
    for k in 0..10 {
        let b = take(r, 1)?[0];
        if k == 9 && b > 1 {
            return None;
        }
        x |= u64::from(b & 0x7f) << (7 * k);
        if b & 0x80 == 0 {
            return (b != 0 || k == 0).then_some(x);
        }
    }
    None
}

/// One census group's emission, for [`of_call`].
pub(super) struct Emission<'a> {
    pub(super) instrs: &'a [Instr],
    /// The emission's first address.
    pub(super) first: u64,
    /// Its leaves (instruction ranges).
    pub(super) leaves: &'a [(usize, usize)],
    /// The walk's record of the group, its leaves in recipe form and each leaf's first literal
    /// lane.
    pub(super) rec: &'a GroupRec,
    pub(super) recipes: &'a [(u128, Vec<Rc>)],
    pub(super) lane0: &'a [usize],
    /// An argument recipe's address.
    pub(super) arg: &'a dyn Fn(&Rc) -> Option<u64>,
    /// A release constant or the zero cell.
    pub(super) abs: &'a dyn Fn(u64) -> bool,
}

/// The form of one census call over instructions `i0..i1` (first address `anchor`, `n_addrs`
/// addresses, ports `ports`, handed-out own offsets `outs`); `Err`: why its template is not
/// stamped.
pub(super) fn of_call(
    e: &Emission<'_>,
    (i0, i1): (usize, usize),
    anchor: u64,
    n_addrs: u64,
    ports: &[u64],
    outs: &dyn Fn(u64) -> bool,
) -> Result<Stamp, &'static str> {
    if i1 <= i0 {
        return Err("no instruction");
    }
    let lo = e.leaves.partition_point(|l| l.0 < i0);
    let hi = e.leaves.partition_point(|l| l.1 <= i1);
    if lo >= hi || e.leaves[lo].0 != i0 || e.leaves[hi - 1].1 != i1 {
        return Err("a leaf over the call's edge");
    }
    let mut first_of: HashMap<u64, u32> = HashMap::new();
    for (i, &p) in ports.iter().enumerate() {
        first_of.entry(p).or_insert(i as u32);
    }
    let a0 = anchor - e.first;
    let rows = |k: usize, w: usize| -> Result<u64, &'static str> {
        match e.recipes.get(k) {
            None => Ok(if w == 1 { e.rec.b3 } else { e.rec.b2 }),
            Some((_, r)) => match (w, r.get(w)) {
                (1, Some(Rc::B3(x))) | (2, Some(Rc::B2(x))) => Ok(*x),
                _ => Err("a leaf without its row bases"),
            },
        }
    };
    let (b3, b2) = (rows(lo, 1)?, rows(lo, 2)?);
    let mut rb = RunsBuilder::default();
    let mut w = Vec::new();
    for k in lo..hi {
        w.clear();
        let mut lane = e.lane0[k];
        for (x, r) in e.recipes[k].1.iter().enumerate() {
            let at = |a: u64| first_of.get(&a).map(|&i| Rc::Carried(i));
            w.push(match *r {
                Rc::B3(o) => Rc::B3(o.checked_sub(b3).ok_or("rows before the call")?),
                Rc::B2(o) => Rc::B2(o.checked_sub(b2).ok_or("rows before the call")?),
                Rc::Own(o) if o >= a0 => Rc::Own(o - a0),
                Rc::Own(o) if x > 2 => at(e.first + o).ok_or("a read that is not a port")?,
                Rc::Carried(_) | Rc::Answer(_) | Rc::FrontEnd(_) if x > 2 => (e.arg)(r)
                    .and_then(at)
                    .ok_or("an argument read that is not a port")?,
                Rc::Val(v) if x > 2 => at(v).unwrap_or(Rc::Val(v)),
                Rc::Val(0) if x == 0 => Rc::Val(0),
                Rc::Slot(_) => {
                    lane += 1;
                    Rc::Slot(*e.rec.slots.get(lane - 1).ok_or("a missing literal lane")?)
                }
                _ => return Err("a recipe of another kind"),
            });
        }
        rb.push(e.recipes[k].0, &w);
    }
    // The body's reads: which own cells it reads, the ports it reads outside a pack.
    let mut read = std::collections::HashSet::new();
    let mut reads: std::collections::BTreeMap<u32, u64> = Default::default();
    let mut apart = std::collections::BTreeSet::new();
    let mut buf: Vec<Addr> = Vec::new();
    for ins in &e.instrs[i0..i1] {
        buf.clear();
        ins.reads_into(&mut buf);
        let pack = matches!(ins, Instr::Pack { .. });
        for a in &buf {
            if a.0 >= anchor {
                read.insert(a.0 - anchor);
            } else if !pack && let Some(&i) = first_of.get(&a.0) {
                reads.insert(i, if (e.abs)(a.0) { a.0 } else { CELL });
            }
        }
        let mut pairs = |v: &[Addr]| -> Result<(), &'static str> {
            for p in v.windows(2) {
                let (a, b) = (p[0].0, p[1].0);
                if a >= anchor || (e.abs)(a) || (b < anchor && (e.abs)(b)) {
                    continue;
                }
                match (first_of.get(&a), first_of.get(&b)) {
                    // The key's port pattern holds the adjacency of consecutive ports.
                    (Some(&i), Some(&j)) if j == i + 1 => {}
                    (Some(_), Some(_)) if b == a + 1 => {
                        return Err("two ports adjacent outside the key's pattern");
                    }
                    (Some(&i), Some(&j)) => {
                        apart.insert((i, j));
                    }
                    (Some(_), None) if b == anchor => {
                        return Err("a port next to the call's first cell");
                    }
                    _ => {}
                }
            }
            Ok(())
        };
        match ins {
            Instr::B3l(k) => {
                if let B3lCv::Words(v) = &k.cv {
                    pairs(&v[..])?;
                }
                match &k.block {
                    B3lBlock::Lanes(v) => pairs(&v[..])?,
                    B3lBlock::Felts(v) => pairs(&v[..])?,
                }
            }
            Instr::B2l(k) => {
                if let B2lCv::Words(v) = &k.cv {
                    pairs(&v[..])?;
                }
                for h in &k.halves {
                    match h {
                        B2lHalf::Lanes(v) => pairs(&v[..])?,
                        B2lHalf::Felts(v) => pairs(&v[..])?,
                    }
                }
            }
            Instr::CapTable(_) => return Err("a cap table"),
            _ => {}
        }
    }
    let (mut unread, mut dropped, mut kept) = (Vec::new(), Vec::new(), Vec::new());
    for ins in &e.instrs[i0..i1] {
        let Instr::Select { out_l, out_r, .. } = ins else {
            continue;
        };
        for o in [out_l, out_r] {
            let off = o.0 - anchor;
            if read.contains(&off) {
                continue;
            }
            if e.rec.unread.binary_search(&(a0 + off)).is_ok() {
                unread.push(off);
                if outs(off) {
                    dropped.push(off);
                }
            } else if outs(off) {
                kept.push(off);
            } else {
                return Err("a select output read but not handed out");
            }
        }
    }
    for v in [&mut unread, &mut dropped, &mut kept] {
        v.sort_unstable();
        v.dedup();
    }
    if unread.iter().chain(&kept).any(|&o| o >= n_addrs) {
        return Err("a select output outside the call");
    }
    Ok(Stamp {
        n_ports: ports.len(),
        leaves: hi - lo,
        runs: rb.runs,
        lits: rb.slots,
        b3: rows(hi, 1)? - b3,
        b2: rows(hi, 2)? - b2,
        unread,
        dropped,
        kept,
        reads: reads.into_iter().collect(),
        apart: apart.into_iter().collect(),
    })
}
