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

use super::super::super::builder::WordMap;
use super::super::super::builder::kc_piece::TemplateReads;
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
        /// The template's place in the release ([`infos`]).
        entry: u32,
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
    for (ok, what) in [
        (a.slots == b.slots, "literal lanes"),
        ((a.addrs, a.b3, a.b2) == (b.addrs, b.b3, b.b2), "sizes"),
        (a.outputs == b.outputs, "outputs"),
    ] {
        if !ok {
            return Err(format!("other {what}"));
        }
    }
    other_reads(a, b).map_or(Ok(()), |what| Err(format!("other {what}")))
}

/// Which of two records' reads differ, if any: the selects they leave unread, or the front's cells they
/// read (as a set).
pub(super) fn other_reads(a: &GroupRec, b: &GroupRec) -> Option<&'static str> {
    let set = |r: &GroupRec| {
        let mut v: Vec<(u8, u64)> = r.front_reads.iter().map(rc_payload).collect();
        v.sort_unstable();
        v.dedup();
        v
    };
    if a.unread != b.unread {
        return Some("unread selects");
    }
    (set(a) != set(b)).then_some("front reads")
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

    /// The call as a part of its group, whose emission starts at `first`.
    pub(super) fn part(
        &self,
        infos: &'static [Option<StampInfo>],
        first: u64,
        run: usize,
        leaf: usize,
        (b3, b2): (u64, u64),
    ) -> Result<CallPart, String> {
        match &self.what {
            Stamped::Piece {
                entry,
                anchor,
                ports,
                ..
            } => Ok(CallPart {
                info: infos
                    .get(*entry as usize)
                    .and_then(Option::as_ref)
                    .ok_or("a stamped call of a template not loaded")?,
                run,
                leaf,
                a0: anchor - first,
                b3,
                b2,
                ports: *ports,
                n: 1,
            }),
            Stamped::Hints { .. } => Err("a hint run has no template".into()),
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
                ..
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
    /// Whether a leaf of the template holds a literal lane.
    #[cfg(all(test, feature = "designb-v3"))]
    pub(super) fn has_lanes(&self) -> bool {
        !self.lits.is_empty()
    }

    /// This form with its first literal lane one off; `None` without one.
    #[cfg(all(test, feature = "designb-v3"))]
    pub(crate) fn with_another_literal(&self) -> Option<Self> {
        let mut s = self.clone();
        let x = s.lits.first_mut()?;
        *x = x.checked_sub(1).unwrap_or(1);
        Some(s)
    }

    /// This form without its last leaf, whose template `rom` holds; `None` for a form of one leaf, or whose
    /// last leaf holds a literal lane.
    #[cfg(all(test, feature = "designb-v3"))]
    pub(crate) fn without_its_last_leaf(&self, rom: &RomMap) -> Option<Self> {
        let mut s = self.clone();
        let last = s.runs.last_mut()?;
        if s.leaves < 2 || last.base.iter().any(|w| matches!(w, Rc::Slot(_))) {
            return None;
        }
        let rows = &rom.get(&last.body)?.rows;
        s.b3 -= u64::from(rows[compiler::chip::B3L]);
        s.b2 -= u64::from(rows[compiler::chip::B2L]);
        s.leaves -= 1;
        last.count -= 1;
        if last.count == 0 {
            s.runs.pop();
        }
        Some(s)
    }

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

    /// Whether leaves `lo..hi` of `fl` (true addresses) are this form's at some interface: the
    /// bodies its runs', every word its recipe at one first address, one pair of row bases and one
    /// address a port, values and literal lanes as held. `ids`: the release's id of each body `fl`
    /// names.
    pub(super) fn stands_for(
        &self,
        fl: &Flat,
        lo: usize,
        hi: usize,
        ids: &HashMap<u128, u128>,
    ) -> Result<(), String> {
        if hi - lo != self.leaves {
            return Err(format!("{} leaves for its {}", hi - lo, self.leaves));
        }
        let mut base: [Option<u64>; 3] = [None; 3];
        let mut ports: Vec<Option<u64>> = vec![None; self.n_ports];
        let mut lits = self.lits.iter();
        let mut k = lo;
        for run in &self.runs {
            for q in 0..i64::from(run.count) {
                let words = fl.words_of(k);
                if ids.get(&fl.bodies[k]) != Some(&run.body) || words.len() != run.base.len() {
                    return Err(format!("leaf {} has another body", k - lo));
                }
                for (w, (r, &d)) in words.iter().zip(run.base.iter().zip(&run.stride)) {
                    let (slot, off) = match rc_moved(r, d.wrapping_mul(q)) {
                        Rc::Own(o) => (&mut base[0], o),
                        Rc::B3(o) => (&mut base[1], o),
                        Rc::B2(o) => (&mut base[2], o),
                        Rc::Carried(i) => (&mut ports[i as usize], 0),
                        Rc::Val(v) if v == *w => continue,
                        Rc::Slot(_) if lits.next() == Some(w) => continue,
                        _ => return Err(format!("leaf {} holds another value", k - lo)),
                    };
                    let at = w
                        .checked_sub(off)
                        .ok_or_else(|| format!("leaf {}: a word below its offset", k - lo))?;
                    if *slot.get_or_insert(at) != at {
                        return Err(format!("leaf {} reads or writes elsewhere", k - lo));
                    }
                }
                k += 1;
            }
        }
        Ok(())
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

/// What a lane of a template's item holds of a call.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Comp {
    Own,
    B3,
    B2,
    Port(u32),
}

/// A pinned template as the verifier reads it at every stamped call, made once at the key's load
/// ([`load`]): its leaves as a record whose carried cells are the call's ports, that record's
/// structure and own memory premises, and its layout v3 template over the call's few bases.
pub(crate) struct StampInfo {
    pub(super) digest: [u8; 32],
    pub(super) rec: Arc<GroupRec>,
    pub(super) prep: units::Prep,
    /// Its leaves, each word a base of the call plus a constant, or a constant.
    pub(super) tmpl: Arc<items::Tmpl>,
    /// The same leaves with every word a lane of its own.
    pub(super) words: Arc<items::Tmpl>,
    comps: Vec<Comp>,
    consts: Vec<u64>,
    /// The ports and the release addresses its leaves read, with the lengths read (each once).
    pub(super) port_reads: Vec<(u32, u64)>,
    pub(super) val_reads: Vec<(u64, u64)>,
}

/// One stamped call of a group of the walk.
#[derive(Clone)]
pub(crate) struct CallPart {
    pub(super) info: &'static StampInfo,
    /// The glue run of the group's record it comes before.
    pub(super) run: usize,
    /// Its first leaf in the group.
    pub(super) leaf: usize,
    /// Its first address and B3L / B2L rows, from the group's.
    pub(super) a0: u64,
    pub(super) b3: u64,
    pub(super) b2: u64,
    /// Its ports in the group's port list ([`GroupPart::ports`]).
    pub(super) ports: (usize, usize),
    /// How many times it stands, each the template's addresses after the one before: 1 for a
    /// piece call, a hint run's hints ([`hint_info`]).
    pub(super) n: usize,
}

impl CallPart {
    /// The leaves it stands for.
    pub(super) fn leaves(&self) -> usize {
        self.n * self.info.prep.leaves
    }

    /// Whether its first leaf in the group is leaf `k` or one before it.
    pub(super) fn starts_by(&self, k: usize) -> bool {
        self.leaf <= k
    }

    /// Its template's key digest.
    pub(super) fn template(&self) -> [u8; 32] {
        self.info.digest
    }
}

/// The template of one hint leaf of body `body` under the key's ROM, made at its first use and kept:
/// a leaf that writes its one cell and reads nothing. `None` when the ROM does not hold the body or
/// it is another leaf: its run is then emitted leaves as any other.
pub(super) fn hint_info(body: u128) -> Option<&'static StampInfo> {
    static HINTS: Mutex<Option<HashMap<u128, Option<&'static StampInfo>>>> = Mutex::new(None);
    let mut held = HINTS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *held
        .get_or_insert_with(HashMap::new)
        .entry(body)
        .or_insert_with(|| {
            let key = super::super::verify::release_key().ok()??;
            Some(Box::leak(Box::new(hint_info_under(body, key)?)))
        })
}

/// [`hint_info`] under `key`. A template of the program's own file is no record's to name, as in
/// [`load`].
fn hint_info_under(body: u128, key: &super::super::verify::ReleaseKey) -> Option<StampInfo> {
    if key.own.contains(&body) {
        return None;
    }
    hint_info_of(body, &key.rom, &key.facts)
}

/// [`hint_info`] under a ROM.
fn hint_info_of(body: u128, rom: &RomMap, facts: &FactsMap) -> Option<StampInfo> {
    let s = Stamp {
        n_ports: 0,
        runs: vec![Run {
            body,
            count: 1,
            base: vec![Rc::Own(0), Rc::B3(0), Rc::B2(0)],
            stride: vec![0; 3],
        }],
        lits: Vec::new(),
        leaves: 1,
        b3: 0,
        b2: 0,
        unread: Vec::new(),
        dropped: Vec::new(),
        kept: Vec::new(),
        reads: Vec::new(),
        apart: Vec::new(),
    };
    let mut h = blake3::Hasher::new();
    h.update(b"design B hint leaf");
    h.update(&body.to_le_bytes());
    let id = (*h.finalize().as_bytes(), 1, TemplateReads::default());
    let i = StampInfo::of(id, &s, rom, facts).ok()?;
    (i.prep.span() == Some((0, 1)) && i.port_reads.is_empty() && i.val_reads.is_empty())
        .then_some(i)
}

impl std::fmt::Debug for CallPart {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let k = super::super::super::kc_bundle::hex(&self.info.digest);
        write!(f, "{k} at leaf {} (+{})", self.leaf, self.a0)
    }
}

/// A port of the group's own cells, as an offset, until the group's first address is known.
const OWN: u64 = 1 << 63;

/// A port address of an emission from `first` in the group's port list.
pub(super) fn port_code(a: u64, first: u64) -> u64 {
    if a >= first { OWN | (a - first) } else { a }
}

/// [`port_code`]'s address with the group at `f`.
pub(super) fn port_addr(x: u64, f: u64) -> u64 {
    if x & OWN != 0 { f + (x & !OWN) } else { x }
}

/// The pinned release's templates ([`StampInfo`]), in its entries' order, once [`load`] made them
/// (`None`: a template without its leaves, or with a leaf the key's ROM does not hold: its calls
/// run their body).
pub(crate) fn infos() -> Option<&'static [Option<StampInfo>]> {
    INFOS.get()?.as_ref().ok()?.as_deref()
}

/// Whether the release's template `ix` is loaded ([`infos`]).
pub(crate) fn loaded(ix: usize) -> bool {
    infos().is_some_and(|v| v.get(ix).is_some_and(Option::is_some))
}

type Infos = Result<Option<Vec<Option<StampInfo>>>, String>;
static INFOS: std::sync::OnceLock<Infos> = std::sync::OnceLock::new();

/// Makes [`infos`] from the pinned bundle's piece library under the key's ROM (once a process). A
/// template whose own memory premises fail, or whose layout v3 template does not give its leaves,
/// refuses the bundle. A template with a leaf among the bound program's own bodies (`own`, which `rom`
/// holds too) is not made: its calls run their body, which derives each leaf.
pub(crate) fn load(
    rom: &RomMap,
    own: &std::collections::HashSet<u128>,
    facts: &FactsMap,
) -> Result<(), String> {
    INFOS
        .get_or_init(|| {
            let Some(rel) = super::super::super::kc_bundle::release_pieces()? else {
                return Ok(None);
            };
            let t = Instant::now();
            let shared = |h: &u128| rom.contains_key(h) && !own.contains(h);
            let all: Vec<_> = rel.stamps().collect();
            let made = all
                .par_iter()
                .map(|&(d, n, reads, s)| match s {
                    Some(s) if s.runs.iter().all(|r| shared(&r.body)) => {
                        StampInfo::of((*d, n, reads), s, rom, facts).map(Some).map_err(|e| {
                            format!(
                                "design B verify: the piece library's template {}: {e}: refused",
                                super::super::super::kc_bundle::hex(d)
                            )
                        })
                    }
                    _ => Ok(None),
                })
                .collect::<Result<Vec<_>, String>>()?;
            eprintln!(
                "DBV PIECES: {} of {} pinned templates with their leaves checked at load in {:.0} ms",
                made.iter().flatten().count(),
                made.len(),
                t.elapsed().as_secs_f64() * 1e3
            );
            Ok(Some(made))
        })
        .as_ref()
        .map(|_| ())
        .map_err(Clone::clone)
}

impl StampInfo {
    /// Template `digest` of `n_addrs` addresses whose body reads `body_reads` outside its own cells.
    fn of(
        (digest, n_addrs, body_reads): ([u8; 32], u64, TemplateReads<'_>),
        s: &Stamp,
        rom: &RomMap,
        facts: &FactsMap,
    ) -> Result<Self, String> {
        let rec = Arc::new(GroupRec {
            runs: s.runs.clone(),
            slots: s.lits.clone(),
            addrs: n_addrs,
            b3: s.b3,
            b2: s.b2,
            outputs: Vec::new(),
            unread: s.unread.clone(),
            front_reads: Vec::new(),
            label: 0,
            label_fixed: true,
            stream: [0; 32],
        });
        let prep = units::Prep::of(&rec, rom, facts)?;
        if prep.rows[compiler::chip::B3L] != s.b3 || prep.rows[compiler::chip::B2L] != s.b2 {
            return Err("its B3L / B2L rows are not its leaves'".into());
        }
        if prep.span().is_some_and(|(_, end)| end > n_addrs) {
            return Err("it writes past its addresses".into());
        }
        let (port_reads, val_reads) = prep.reads()?;
        // Every cell its leaves read outside is one its body reads: a constant the builder's word is
        // checked at, or a port whose read is counted.
        for &(v, len) in &val_reads {
            let end = v.checked_add(len).ok_or("a read past 2^64")?;
            if let Some(a) = (v..end).find(|&a| !body_reads.has_const(a)) {
                return Err(format!(
                    "its leaves read address {a}, which its body does not"
                ));
            }
        }
        let baked = s.reads.iter().map(|&(i, _)| (i, 1));
        for (i, len) in port_reads.iter().copied().chain(baked) {
            let i = u64::from(i);
            let end = i.checked_add(len).ok_or("a port past 2^64")?;
            if let Some(p) = (i..end).find(|&p| !body_reads.has_port(p)) {
                return Err(format!("its leaves read port {p}, which its body does not"));
            }
        }
        let leaves = kcclose::recipe_leaves(&rec);
        // Each base and each constant takes its place at its first use, found again by value.
        let mut comps: Vec<Comp> = Vec::new();
        let mut consts: Vec<u64> = Vec::new();
        let mut comp_at: WordMap<Comp, u32> = WordMap::default();
        let mut const_at: WordMap<u64, u32> = WordMap::default();
        let (mut bodies, mut woff) = (Vec::new(), vec![0u32]);
        // Per word: a base (its index) and an offset, or a constant (its index).
        let mut words: Vec<(bool, u32, i64)> = Vec::new();
        let mut lit = s.lits.iter();
        for (body, w) in &leaves {
            bodies.push(*body);
            for r in w {
                let (c, o) = match *r {
                    Rc::Own(o) => (Ok(Comp::Own), o),
                    Rc::B3(o) => (Ok(Comp::B3), o),
                    Rc::B2(o) => (Ok(Comp::B2), o),
                    Rc::Carried(i) => (Ok(Comp::Port(i)), 0),
                    Rc::Val(v) => (Err(v), 0),
                    Rc::Slot(_) => (Err(*lit.next().ok_or("a missing literal lane")?), 0),
                    _ => return Err("a recipe of another kind".into()),
                };
                let o = i64::try_from(o).map_err(|_| "an offset past 2^63")?;
                words.push(match c {
                    Ok(c) => {
                        let i = *comp_at.entry(c).or_insert(comps.len() as u32);
                        if i as usize == comps.len() {
                            comps.push(c);
                        }
                        (true, i, o)
                    }
                    Err(v) => {
                        let i = *const_at.entry(v).or_insert(consts.len() as u32);
                        if i as usize == consts.len() {
                            consts.push(v);
                        }
                        (false, i, 0)
                    }
                });
            }
            woff.push(words.len() as u32);
        }
        let mut tmpl = items::tmpl_of(&bodies, &woff, &items::rom_rows(rom))?;
        let n = comps.len() as u32;
        tmpl.lane = words
            .iter()
            .map(|&(base, i, _)| if base { i } else { n + i })
            .collect();
        tmpl.cst_off = words.iter().map(|w| w.2).collect();
        tmpl.nl = comps.len() + consts.len();
        let info = StampInfo {
            digest,
            rec,
            prep,
            words: Arc::new(tmpl.words()),
            tmpl: Arc::new(tmpl),
            comps,
            consts,
            port_reads,
            val_reads,
        };
        // The item's words at two interfaces against the record's own expansion (each word is
        // affine in the interface with slope one or zero, so two points tell every base apart).
        let ports = s.n_ports as u64;
        for k in [1u64, 2] {
            let base = |i: u64| k * (1 << 40) + (i * i + 3 * i) * (1 << 20) * k;
            let at: Vec<u64> = (0..ports).map(|i| base(i + 4)).collect();
            let (f, b3, b2) = (base(1), base(2), base(3));
            let mut fl = Flat::default();
            fl.off.push(0);
            expand_runs(
                &info.rec.runs,
                &info.rec.slots,
                &mut 0,
                (f, b3, b2),
                (&at, &[], 0),
                0,
                &mut fl,
            );
            let lanes = info.lanes(f, b3, b2, &at);
            if fl.bodies != info.tmpl.bodies
                || fl.off != info.tmpl.woff
                || items::word_lanes(&info.tmpl, &lanes) != fl.words
            {
                return Err("its item does not give its leaves".into());
            }
        }
        Ok(info)
    }

    /// The item lanes of a call at these bases and ports (true addresses).
    pub(super) fn lanes(&self, f: u64, b3: u64, b2: u64, ports: &[u64]) -> Vec<u64> {
        self.comps
            .iter()
            .map(|c| match *c {
                Comp::Own => f,
                Comp::B3 => b3,
                Comp::B2 => b2,
                Comp::Port(i) => ports[i as usize],
            })
            .chain(self.consts.iter().copied())
            .collect()
    }

    /// The lanes' kinds for the reductions ([`pcut::word_kinds`]): a port in the group's own
    /// cells (at or past `f`) as an own word, any other as a value.
    pub(super) fn kinds(&self, f: u64, ports: &[u64]) -> Vec<u8> {
        self.comps
            .iter()
            .map(|c| match *c {
                Comp::Own => 0,
                Comp::B3 => 1,
                Comp::B2 => 2,
                Comp::Port(i) => {
                    if ports[i as usize] >= f {
                        0
                    } else {
                        4
                    }
                }
            })
            .chain(self.consts.iter().map(|_| 4))
            .collect()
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
    /// The walk's record of the group, the group's literal lanes (its record may be without them:
    /// [`GroupPart::slots`]), its leaves in recipe form and each leaf's first literal lane (the lanes
    /// as many as the leaves take).
    pub(super) rec: &'a GroupRec,
    pub(super) slots: &'a [u64],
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
                    Rc::Slot(e.slots[lane - 1])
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

#[cfg(test)]
mod tests {
    /// ★ A hint leaf's template is made from the shared ROM's body, never from the program's own.
    #[cfg(feature = "designb-v3")]
    #[test]
    fn a_hint_template_is_never_the_programs_own_body() {
        use super::super::super::verify::{self, tests::plan_with_macro_groups};
        let elf = crate::lfm::output_slot::tests::digest_guest();
        let rom = verify::derived_bodies(&plan_with_macro_groups(&elf)).expect("the bodies");
        let facts = rom
            .iter()
            .map(|(h, b)| (*h, verify::Facts::of(b)))
            .collect();
        let mut key = verify::ReleaseKey {
            rom,
            own: Default::default(),
            facts,
            file_digest: [0; 32],
            path: "test".into(),
        };
        let hint = |key: &verify::ReleaseKey, h| super::hint_info_under(h, key).is_some();
        let hints: Vec<u128> = key.rom.keys().copied().filter(|&h| hint(&key, h)).collect();
        assert!(!hints.is_empty(), "level 1 has hint leaves");
        key.own.extend(&hints);
        assert!(hints.iter().all(|&h| !hint(&key, h)));
    }

    use super::super::units::tests::{RB, WB, key2, run, walk};
    use super::items::{
        PartTmpl, V3Call, first_item_difference, l1_items_v3, merge_parts, part_items, rom_rows,
    };
    use super::*;

    const D: [u8; 32] = [5; 32];

    /// A call of one port: WB at +0 (writes [+0, +2)), then RB at +2 reading the port's two cells.
    fn stamp() -> Stamp {
        Stamp {
            n_ports: 1,
            runs: vec![
                run(WB, 1, vec![Rc::Own(0), Rc::B3(0), Rc::B2(0)], vec![0; 3]),
                run(
                    RB,
                    1,
                    vec![Rc::Own(2), Rc::B3(0), Rc::B2(0), Rc::Carried(0)],
                    vec![0; 4],
                ),
            ],
            lits: Vec::new(),
            leaves: 2,
            b3: 0,
            b2: 0,
            unread: Vec::new(),
            dropped: Vec::new(),
            kept: Vec::new(),
            reads: vec![(0, CELL)],
            apart: Vec::new(),
        }
    }

    fn info(s: &Stamp) -> Result<StampInfo, String> {
        info_reading(s, &[], 0b11)
    }

    /// The template `s` of a body that reads the constants `consts` and the ports of `ports`' bits
    /// (RB reads two cells: its port and the one after it).
    fn info_reading(
        s: &Stamp,
        consts: &[(u64, [u64; 4])],
        ports: u64,
    ) -> Result<StampInfo, String> {
        let k = key2();
        let reads = TemplateReads {
            consts,
            ports: &[ports],
        };
        StampInfo::of((D, 3, reads), s, &k.rom, &k.facts)
    }

    /// The front writes [1, 3); the group at 3: one WB leaf at +0, then two stamped calls, the
    /// first at +2 reading the WB leaf's cells, the second at +5 reading the front's.
    fn parts(edit: impl Fn(&mut GroupPart)) -> WalkParts {
        let i: &'static StampInfo = Box::leak(Box::new(info(&stamp()).expect("the template")));
        let mut rb = RunsBuilder::default();
        rb.push(WB, &[Rc::Own(0), Rc::B3(0), Rc::B2(0)]);
        let rec = GroupRec {
            runs: rb.runs,
            addrs: 8,
            ..(*i.rec).clone()
        };
        let mut w = walk(rec, 3, vec![1]);
        let g = &mut w.groups[0];
        let call = |leaf: usize, a0: u64, p: usize| CallPart {
            info: i,
            run: 1,
            leaf,
            a0,
            b3: 0,
            b2: 0,
            ports: (p, p + 1),
            n: 1,
        };
        g.calls = vec![call(1, 2, 0), call(3, 5, 1)];
        g.ports = vec![3, 1];
        let piece = |lo: usize| V3Call {
            lo,
            hi: lo + 2,
            key: D,
            hint: false,
        };
        g.cut = Some((5, vec![piece(1), piece(3)]));
        edit(g);
        w
    }

    /// ★ Groups of one record keep what is their own: a walk's templates hold those of every group's
    /// stamped calls, whichever group came first, and each group with calls has its own structure.
    #[test]
    fn groups_of_one_record_keep_their_own_calls() {
        let k = key2();
        // A template of the WB leaf alone: the other group's calls read RB, which this one lacks.
        let wb = Stamp {
            runs: vec![run(
                WB,
                1,
                vec![Rc::Own(0), Rc::B3(0), Rc::B2(0)],
                vec![0; 3],
            )],
            leaves: 1,
            reads: Vec::new(),
            ..stamp()
        };
        let none = TemplateReads {
            consts: &[],
            ports: &[1],
        };
        let i = StampInfo::of(([6; 32], 3, none), &wb, &k.rom, &k.facts).expect("the template");
        let i: &'static StampInfo = Box::leak(Box::new(i));
        let only_wb = |g: &mut GroupPart| {
            g.calls.truncate(1);
            g.calls[0].info = i;
            g.cut = None;
        };
        for wb_first in [true, false] {
            let (mut w, other) = (parts(|_| {}), parts(only_wb));
            let mut g = other.groups.into_iter().next().expect("a group");
            g.rec = Arc::clone(&w.groups[0].rec);
            g.f = 100;
            w.groups.insert(usize::from(!wb_first), g);
            let mut ids = std::collections::BTreeSet::new();
            units::bodies_of(&w, |h| {
                ids.insert(h);
            });
            assert_eq!(ids, [WB, RB].into(), "wb_first {wb_first}");
            let cache = Mutex::new(HashMap::new());
            let v = units::v2_of(&w, &k.rom, &k.facts, &cache, false).expect("the units");
            let (a, b) = (&v.preps[0], &v.preps[1]);
            assert!(!Arc::ptr_eq(a, b) && a.leaves != b.leaves, "{wb_first}");
            assert_eq!(v.unit_totals().1, a.leaves + b.leaves);
        }
    }

    fn premises(w: WalkParts) -> Result<usize, String> {
        let k = key2();
        let cache = Mutex::new(HashMap::new());
        let mut v = units::v2_of(&w, &k.rom, &k.facts, &cache, false)?;
        v.parts = Some(w);
        units::check_premises_v2(&k, &v)
    }

    /// A group with stamped calls is taken under layout v3 and refused when level 1 is paged by
    /// units, whose inner pages hold only the record's own leaves.
    #[test]
    fn stamped_calls_are_refused_under_unit_paging() {
        let (k, w) = (key2(), parts(|_| {}));
        let cache = Mutex::new(HashMap::new());
        let of = |paged| units::v2_of(&w, &k.rom, &k.facts, &cache, paged).map(drop);
        of(false).expect("layout v3 takes them");
        assert_eq!(
            of(true).unwrap_err(),
            "a group with 2 stamped calls is not paged by units"
        );
    }

    fn items(w: &WalkParts) -> Result<usize, String> {
        let k = key2();
        let rows = rom_rows(&k.rom);
        let cut = w.groups[0].cut.as_ref().map(|c| &c.1[..]);
        let of = |calls: bool| {
            let fl = expand_parts_where(w, 1, &mut Stats::default(), &|_| true, calls);
            let groups = if calls { &[][..] } else { &w.groups };
            let v = l1_items_v3(&fl, &[cut], &[], Vec::new(), groups, None, None, &rows)?;
            let n = v.check_expansion_held(&fl, &[], groups)?;
            Ok::<_, String>((v, n))
        };
        // The items of the calls are the items of their expanded leaves.
        let ((direct, _), (all, n)) = (of(false)?, of(true)?);
        match first_item_difference(&all, &direct) {
            None => Ok(n),
            Some(i) => Err(format!("item {i} differs")),
        }
    }

    /// ★ M1: a template's leaves survive the release form, and a changed template is refused at
    /// load: a leaf of another body, a write over another, a read no leaf of it or port gives, its
    /// rows, a cut form.
    #[test]
    fn a_changed_template_is_refused_at_load() {
        let s = stamp();
        info(&s).expect("the template");
        let mut b = Vec::new();
        s.encode(&mut b);
        let mut r = &b[..];
        assert_eq!(Stamp::decode(&mut r, 3).as_ref(), Some(&s));
        assert!(r.is_empty());
        assert_eq!(Stamp::decode(&mut &b[..b.len() - 1], 3), None);
        // An address past the call's.
        assert_eq!(Stamp::decode(&mut &b[..], 2), None);
        let refused = |edit: &dyn Fn(&mut Stamp)| {
            let mut s = stamp();
            edit(&mut s);
            info(&s).err().expect("refused")
        };
        refused(&|s| s.runs[0].body = RB);
        let e = refused(&|s| s.runs[1].base[0] = Rc::Own(1));
        assert!(e.contains("one writer an address"), "{e}");
        let e = refused(&|s| s.runs[1].base[3] = Rc::Own(1));
        assert!(e.contains("which no leaf before it writes"), "{e}");
        let e = refused(&|s| s.b3 = 1);
        assert!(e.contains("rows"), "{e}");
        let e = refused(&|s| s.runs[1].base[0] = Rc::Own(7));
        assert!(e.contains("past its addresses"), "{e}");
    }

    /// ★ M1: a template whose leaves read a port or a release address its body does not is refused
    /// at load.
    #[test]
    fn a_template_reading_what_its_body_does_not_is_refused() {
        let refused = |r: Result<StampInfo, String>, what: &str| {
            let e = r.err().expect("refused");
            assert!(e.contains(what), "{e}");
        };
        refused(info_reading(&stamp(), &[], 0b01), "its leaves read port 1");
        refused(info_reading(&stamp(), &[], 0b10), "its leaves read port 0");
        let mut s = stamp();
        s.runs[1].base[3] = Rc::Val(1);
        s.reads.clear();
        let w = [1u64, 0, 0, 0];
        info_reading(&s, &[(1, w), (2, w)], 0).expect("both constants named");
        refused(info_reading(&s, &[(1, w)], 0), "its leaves read address 2");
        refused(info_reading(&s, &[(2, w)], 0), "its leaves read address 1");
    }

    /// ★ M1: a stamped word past 2^64 at the call's true bases is refused.
    #[test]
    fn a_stamped_call_whose_words_wrap_is_refused() {
        let at = |edit: &dyn Fn(&mut GroupPart)| premises(parts(edit)).unwrap_err();
        for edit in [
            &(|g: &mut GroupPart| g.f = u64::MAX - 5) as &dyn Fn(&mut GroupPart),
            &|g| (g.b3, g.calls[1].b3) = (1, u64::MAX),
            &|g| (g.b2, g.calls[0].b2) = (1, u64::MAX),
        ] {
            let e = at(edit);
            assert!(e.contains("leave [0, 2^64)"), "{e}");
        }
    }

    /// ★ M1: the prover's check of a stamped call: its real leaves are the template's at one interface;
    /// a word moved, a port read at two addresses or a leaf of another body is refused.
    #[test]
    fn a_call_whose_leaves_are_not_its_templates_is_refused() {
        let w = parts(|_| ());
        let mut fl = expand_parts(&w, 1, &mut Stats::default()).swap_remove(1);
        // The prover's own names of the two bodies.
        let ids = HashMap::from([(WB + 100, WB), (RB + 100, RB)]);
        fl.bodies.iter_mut().for_each(|b| *b += 100);
        let s = stamp();
        assert_eq!(s.stands_for(&fl, 1, 3, &ids), Ok(()));
        assert_eq!(s.stands_for(&fl, 3, 5, &ids), Ok(()));
        assert!(s.stands_for(&fl, 1, 4, &ids).is_err());
        assert!(s.stands_for(&fl, 2, 4, &ids).is_err());
        let mut m = fl.clone();
        m.words[m.off[2] as usize] += 1;
        let e = s.stands_for(&m, 1, 3, &ids).unwrap_err();
        assert!(e.contains("reads or writes elsewhere"), "{e}");
        fl.bodies[2] = WB + 100;
        assert!(s.stands_for(&fl, 1, 3, &ids).is_err());
    }

    /// ★ M1: a stamped group's items and premises are its expanded leaves', and a changed call
    /// record is refused: a port no leaf writes, a call over the leaves before it, a call in another
    /// place or missing, a cut of another template.
    #[test]
    fn a_changed_stamped_call_is_refused() {
        premises(parts(|_| ())).expect("an honest group");
        assert_eq!(items(&parts(|_| ())), Ok(6));
        let e = premises(parts(|g| g.ports[0] = 6)).unwrap_err();
        assert!(e.contains("which no leaf before it writes"), "{e}");
        let e = premises(parts(|g| g.ports[1] = 0)).unwrap_err();
        assert!(e.contains("which no leaf before it writes"), "{e}");
        let e = premises(parts(|g| g.calls[1].a0 = 4)).unwrap_err();
        assert!(e.contains("one writer an address"), "{e}");
        for edit in [
            &(|g: &mut GroupPart| g.calls[1].leaf = 2) as &dyn Fn(&mut GroupPart),
            &|g| {
                g.calls.pop();
            },
            &|g| {
                if let Some((_, c)) = &mut g.cut {
                    c.pop();
                }
            },
            &|g| {
                if let Some((_, c)) = &mut g.cut {
                    c[0].key[0] ^= 1;
                }
            },
        ] {
            assert!(items(&parts(edit)).is_err());
        }
    }

    /// ★ A one-leaf template of the load is not joined with the glue template of its body, whoever
    /// else holds it: its lanes are the call's bases, theirs the leaf's words. The group: a glue
    /// WB leaf, then a stamped call of one WB leaf at +1 of its first address.
    #[test]
    fn a_one_leaf_load_template_is_not_joined_with_glue() {
        let one = Stamp {
            n_ports: 0,
            runs: vec![run(
                WB,
                1,
                vec![Rc::Own(1), Rc::B3(0), Rc::B2(0)],
                vec![0; 3],
            )],
            leaves: 1,
            reads: Vec::new(),
            ..stamp()
        };
        let i: &'static StampInfo = Box::leak(Box::new(info(&one).expect("the template")));
        let w = parts(|g| {
            g.calls.truncate(1);
            g.calls[0].info = i;
            g.calls[0].ports = (0, 0);
            g.ports.clear();
            let (_, c) = g.cut.as_mut().expect("a cut");
            c.truncate(1);
            c[0].hi = 2;
        });
        let k = key2();
        let rows = rom_rows(&k.rom);
        let cut = [w.groups[0].cut.as_ref().map(|c| &c.1[..])];
        let fl = expand_parts_where(&w, 1, &mut Stats::default(), &|_| true, false);
        let full = expand_parts_where(&w, 1, &mut Stats::default(), &|_| true, true);
        let want = l1_items_v3(&full, &cut, &[], Vec::new(), &[], None, None, &rows).unwrap();
        let part = |pi: usize, at: usize| {
            let of = (pi, pi == 1, &fl[pi], at);
            let mut p = part_items(of, &cut, &[], None, &w.groups, None, None, &rows).unwrap();
            // No holder but the part itself.
            for t in &mut p.tmpls {
                if let PartTmpl::Load(t) = t {
                    *t = Arc::new(items::Tmpl::clone(t));
                }
            }
            p
        };
        let v = merge_parts(vec![part(0, 0), part(1, 1), part(2, 3)]).unwrap();
        assert_eq!(v.items.len(), 3);
        assert_eq!(first_item_difference(&want, &v), None);
        assert_ne!(v.items[1].tmpl, v.items[2].tmpl);
        assert_eq!(
            v.items[0].tmpl, v.items[1].tmpl,
            "glue of one body is one template"
        );
    }
}
