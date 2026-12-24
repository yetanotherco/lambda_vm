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

#[cfg(test)]
use super::super::piece_sums;
#[cfg(test)]
use super::super::verify::Facts;
use super::super::verify::{Prog, covers, prog};
use super::super::{Item, Page, PieceSums, UNIT_BIT, body_runs, fe_i64, layout_items_chip};
use super::*;
#[cfg(test)]
use crate::lfm::builder::WordMap;
use crate::lfm::designb_host::RomMap;
use crate::lfm::designb_host::verify::FactsMap;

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
    /// The body runs as layout items, and per chip their pages (offsets inside the unit), made
    /// when a unit is paged (layout v3 pages by its own items).
    items: Vec<Item>,
    pages: std::sync::OnceLock<Vec<Vec<Page>>>,
    n_carried: usize,
    n_answers: usize,
    n_slots: usize,
    /// The largest payload of each base-relative recipe (`Own`, `B3`, `B2`, `FrontEnd`).
    max_own: u64,
    max_b3: u64,
    max_b2: u64,
    max_front: u64,
    pub(crate) leaves: usize,
    /// The record's memory premises: its own structure checked, what each instance checks.
    prem: PremPlan,
    /// The templates of its stamped calls' leaves (each call's template once).
    called: Vec<u128>,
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
    /// `rec`'s structure under the ROM `rom`: every template held, its word count the run's; its
    /// memory premises by `facts` ([`PremPlan::of`]).
    pub(crate) fn of(rec: &GroupRec, rom: &RomMap, facts: &FactsMap) -> Result<Self, String> {
        Self::shape(rec, rom, PremPlan::of(rec, facts)?)
    }

    /// `rec`'s structure under the ROM, its premises `prem`.
    fn shape(rec: &GroupRec, rom: &RomMap, prem: PremPlan) -> Result<Self, String> {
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
        Ok(Prep {
            bruns,
            rinfo,
            rows,
            items,
            pages: std::sync::OnceLock::new(),
            n_carried,
            n_answers,
            n_slots: slot,
            max_own,
            max_b3,
            max_b2,
            max_front,
            leaves,
            prem,
            called: Vec::new(),
        })
    }

    /// A walked group's structure: its record's; with stamped calls, the leaves between them as
    /// such a record's, and each call's rows, leaves and premises from its template.
    fn of_group(g: &GroupPart, rom: &RomMap, facts: &FactsMap) -> Result<Self, String> {
        if g.calls.is_empty() {
            return Self::of(&g.rec, rom, facts);
        }
        let mut p = Self::shape(&g.rec, rom, PremPlan::of_group(g, facts)?)?;
        // The templates by their address (each the release's one).
        let mut seen: IdMap<usize, ()> = IdMap::default();
        for c in &g.calls {
            let t = &c.info.prep;
            for x in 0..NUM_CHIPS {
                p.rows[x] += c.n as u64 * t.rows[x];
            }
            p.leaves += c.leaves();
            // Each word of its leaves is a base of the call plus a constant, or a port, or a
            // constant: the largest of each base stays a word at the group's true bases.
            let top = |base: u64, at: u64, max: u64| {
                base.checked_add(at).and_then(|x| x.checked_add(max))
            };
            let last = (c.n as u64).saturating_sub(1);
            if top(g.f, c.a0, t.max_own)
                .and_then(|x| x.checked_add(last))
                .is_none()
                || top(g.b3, c.b3, t.max_b3).is_none()
                || top(g.b2, c.b2, t.max_b2).is_none()
            {
                return Err(format!(
                    "the words of the stamped call at leaf {} leave [0, 2^64)",
                    c.leaf
                ));
            }
            if seen
                .insert(std::ptr::from_ref(c.info) as usize, ())
                .is_none()
            {
                p.called.extend(t.bruns.iter().map(|b| b.0));
            }
        }
        Ok(p)
    }

    /// Whether every word of the record stays in `[0, 2^64)` at group `g`'s interface, and the group
    /// holds every argument cell and literal lane the record reads.
    pub(super) fn in_range(&self, g: &GroupPart, front_end: u64) -> bool {
        let fits = |base: u64, max: u64| base.checked_add(max).is_some();
        fits(g.f, self.max_own)
            && fits(g.b3, self.max_b3)
            && fits(g.b2, self.max_b2)
            && front_end >= self.max_front
            && g.args.carried.len() >= self.n_carried
            && g.args.answers.len() >= self.n_answers
            && g.slots().len() == self.n_slots
    }

    /// The record's first write and the end of its last ([`PremPlan::span`]).
    pub(super) fn span(&self) -> Option<(u64, u64)> {
        self.prem.span
    }

    /// A template's reads of its ports (its record's carried cells) and of release addresses, each
    /// with its length, once; any other outside read is refused.
    #[allow(clippy::type_complexity)]
    pub(super) fn reads(&self) -> Result<(Vec<(u32, u64)>, Vec<(u64, u64)>), String> {
        let (mut ports, mut vals) = (Vec::new(), Vec::new());
        for &(_, x, d, count, len) in &self.prem.outside {
            for q in 0..if d == 0 { 1 } else { count } {
                match rc_moved(&x, d.wrapping_mul(i64::from(q))) {
                    Rc::Carried(i) => ports.push((i, len)),
                    Rc::Val(v) => vals.push((v, len)),
                    _ => return Err("a read of another kind".into()),
                }
            }
        }
        ports.sort_unstable();
        ports.dedup();
        vals.sort_unstable();
        vals.dedup();
        Ok((ports, vals))
    }

    /// Chip `c`'s inner pages.
    fn pages_of(&self, c: usize) -> &[Page] {
        &self.pages.get_or_init(|| {
            (0..NUM_CHIPS)
                .map(|c| layout_items_chip(&self.items, c))
                .collect()
        })[c]
    }
}

/// ★ A record's memory premises (Fable G3: with send counts as witness, a cell two rows send, a
/// send at the sink, or a read with no writer lets a prover pick the value a read receives),
/// split by what decides them. Every address a leaf writes is `Own` (the group's first address
/// `f` plus an offset), so the record decides, once:
/// * one writer an address INSIDE the group: its leaves' write extents, in leaf order, tile
///   upwards without overlap (relative to `f`);
/// * every `Own` read (an address at or past `f`) lies inside the writes of the record's leaves
///   before it (an address at or past `f` has no other writer: the writes before the group end at
///   or below `f`);
/// * no leaf writes from a base that is not `Own` (`Val(0)` = the sink), no read takes a literal
///   lane.
///
/// Each instance then checks, at its interface ([`check_premises_v2`]): its first write at or
/// past the frontier of the writes before it and not at the sink (`f + first`), and each of its
/// outside reads (`Carried` / `Answer` cells, `FrontEnd`, `Val`, `B3` / `B2`, `Aff` words),
/// resolved: not at the sink, below `f`, inside the writes before the group.
pub(crate) struct PremPlan {
    /// The first write's offset and the end of the last write, relative to `f`; `None`: the
    /// record writes nothing.
    span: Option<(u64, u64)>,
    /// The record's writes, relative to `f`, touching single intervals joined.
    progs: Vec<Prog>,
    /// Reads below the group: (leaf in the record, recipe, stride, repeats, length).
    outside: Vec<(u32, Rc, i64, u32, u64)>,
    /// `Own` reads checked repeat by repeat (a report).
    pub(crate) one_by_one: usize,
}

/// `p` after `progs`, joined to the last one when both are single intervals that touch.
fn push_prog(progs: &mut Vec<Prog>, p: Prog) {
    if let Some(last) = progs.last_mut()
        && last.3 == 1
        && p.3 == 1
        && last.0 + last.1 == p.0
    {
        last.1 += p.1;
        last.2 += p.2;
        return;
    }
    progs.push(p);
}

impl PremPlan {
    /// The record's own premises, refused by name (leaf indices inside the record).
    pub(crate) fn of(rec: &GroupRec, facts: &FactsMap) -> Result<Self, String> {
        let mut w = PremWalk::new(facts);
        for run in &rec.runs {
            w.run(run)?;
        }
        Ok(w.done())
    }

    /// [`Self::of`] for a group at its true bases with its stamped calls in their places.
    fn of_group(g: &GroupPart, facts: &FactsMap) -> Result<Self, String> {
        let mut w = PremWalk::new(facts);
        let mut calls = g.calls.iter().peekable();
        for k in 0..=g.rec.runs.len() {
            while let Some(c) = calls.next_if(|c| c.run == k) {
                w.call(c, g.ports_of(c), g.f)?;
            }
            if let Some(run) = g.rec.runs.get(k) {
                w.run(run)?;
            }
        }
        if calls.next().is_some() {
            return Err("a stamped call past its group's leaves".into());
        }
        Ok(w.done())
    }
}

/// A record's leaves walked in order for its memory premises ([`PremPlan`]).
struct PremWalk<'a> {
    facts: &'a FactsMap,
    progs: Vec<Prog>,
    end: u64,
    first: Option<u64>,
    outside: Vec<(u32, Rc, i64, u32, u64)>,
    one_by_one: usize,
    leaf: u32,
    /// The stamped calls' reads below the group taken already (address, length).
    seen: IdMap<(u64, u64), ()>,
}

impl<'a> PremWalk<'a> {
    fn new(facts: &'a FactsMap) -> Self {
        PremWalk {
            facts,
            progs: Vec::new(),
            end: 0,
            first: None,
            outside: Vec::new(),
            one_by_one: 0,
            leaf: 0,
            seen: Default::default(),
        }
    }

    fn done(self) -> PremPlan {
        PremPlan {
            span: self.first.map(|a| (a, self.end)),
            progs: self.progs,
            outside: self.outside,
            one_by_one: self.one_by_one,
        }
    }

    /// A stamped call's leaves of a group at `f`: its template's own premises were checked at
    /// load ([`StampInfo`](super::stamp::StampInfo)), so what is left is the call's: its writes
    /// start at or past the group's writes before it, and every port its leaves read lies inside
    /// them (a port of the group) or is read below the group, as its release addresses are, where
    /// [`check_premises_v2`] checks it against the writes before the group.
    fn call(&mut self, c: &super::stamp::CallPart, ports: &[u64], f: u64) -> Result<(), String> {
        let (i, leaf) = (c.info, self.leaf);
        for &(p, len) in &i.port_reads {
            let a = ports[p as usize];
            match a.checked_sub(f) {
                Some(o) => {
                    if !o
                        .checked_add(len)
                        .is_some_and(|hi| covers(&self.progs, o, hi))
                    {
                        return Err(format!(
                            "the stamped call at leaf {leaf} reads its group's +{o}..+{len}, which \
                             no leaf before it writes (a read needs its one writer)"
                        ));
                    }
                }
                None => {
                    if self.seen.insert((a, len), ()).is_none() {
                        self.outside.push((leaf, Rc::Val(a), 0, 1, len));
                    }
                }
            }
        }
        for &(v, len) in &i.val_reads {
            if self.seen.insert((v, len), ()).is_none() {
                self.outside.push((leaf, Rc::Val(v), 0, 1, len));
            }
        }
        if let Some((a, e)) = i.prep.prem.span {
            let at = |x: u64| {
                c.a0.checked_add(x)
                    .ok_or("a stamped call's writes overflow")
            };
            let (o, e) = (at(a)?, at(e)?);
            if o < self.end {
                return Err(format!(
                    "the stamped call at leaf {leaf} writes from +{o}, inside the +{} its group's \
                     leaves before it wrote (one writer an address)",
                    self.end
                ));
            }
            self.end = e;
            self.first.get_or_insert(o);
            for &(x, st, sp, n) in &i.prep.prem.progs {
                push_prog(&mut self.progs, (x + c.a0, st, sp, n));
            }
            // A run of hints: each writes the cell after the one before ([`super::stamp::hint_info`]
            // holds a template to that: it writes its first address and reads nothing).
            if c.n > 1 {
                let more = c.n as u64 - 1;
                push_prog(&mut self.progs, prog(self.end, 1, 1, more));
                self.end = self
                    .end
                    .checked_add(more)
                    .ok_or("a stamped call's writes overflow")?;
            }
        }
        self.leaf += c.leaves() as u32;
        Ok(())
    }

    /// One run of the record's leaves.
    fn run(&mut self, run: &Run) -> Result<(), String> {
        let w0 = super::super::W_EXT0 as usize;
        let wl = super::super::W_LOCAL as usize;
        let leaf = self.leaf;
        let progs = &self.progs;
        let f = self.facts.get(&run.body).ok_or_else(|| {
            format!(
                "record leaf {leaf}'s template {:032x} has no facts",
                run.body
            )
        })?;
        if run.base.len() < w0 + f.ext_len.len() || run.stride.len() != run.base.len() {
            return Err(format!("record leaf {leaf} has too few words"));
        }
        let n = u64::from(run.count);
        if n == 0 {
            return Err(format!("record leaf {leaf}: a run of no leaves"));
        }
        // The run's writes: leaf q writes [o + q·d, + span).
        let own: Option<(u64, u64)> = if f.span > 0 {
            match (run.base[wl], run.stride[wl]) {
                (Rc::Own(o), d) => {
                    if n > 1 && (d < 0 || (d as u64) < f.span) {
                        return Err(format!(
                            "record leaf {}: its writes overlap the previous leaf's (one \
                             writer an address)",
                            leaf + 1
                        ));
                    }
                    Some((o, if n > 1 { d as u64 } else { f.span }))
                }
                (Rc::Val(0), _) => {
                    return Err(format!("record leaf {leaf} writes the sink (address 0)"));
                }
                _ => {
                    return Err(format!(
                        "record leaf {leaf}'s write base is not the group's own address"
                    ));
                }
            }
        } else {
            None
        };
        // Repeat q's own writes before it, from the run's base (`own_end`, as the entries'
        // premises): contiguous `[o, o + q·span)`, else q intervals.
        let own_end = |q: u64, lo: u64| -> Option<u64> {
            let (o, d) = own?;
            if q == 0 || lo < o {
                return None;
            }
            if d == f.span {
                let e = o + q * f.span;
                return (lo < e).then_some(e);
            }
            let p = (lo - o) / d;
            let at = o + p * d;
            (p < q && lo < at + f.span).then_some(at + f.span)
        };
        let covered = |q: u64, lo: u64, hi: u64| -> bool {
            match own {
                Some((o, _)) if q > 0 && hi > o => {
                    if lo >= o {
                        own_end(q, lo).is_some_and(|e| hi <= e)
                    } else {
                        covers(progs, lo, o) && own_end(q, o).is_some_and(|e| hi <= e)
                    }
                }
                _ => covers(progs, lo, hi),
            }
        };
        // The reads, before each leaf's own writes.
        for (k, &len) in f.ext_len.iter().enumerate() {
            if len == 0 {
                continue;
            }
            let (x, d) = (run.base[w0 + k], run.stride[w0 + k]);
            match x {
                Rc::Own(o) => {
                    let (lo, top) = payload_range(o, d, run.count)
                        .ok_or_else(|| format!("record leaf {leaf}: a read leaves [0, 2^64)"))?;
                    // Every repeat inside the writes before the run: one check.
                    if top.checked_add(len).is_some_and(|t| covers(progs, lo, t)) {
                        continue;
                    }
                    self.one_by_one += run.count as usize;
                    for q in 0..n {
                        let a = (i128::from(o) + i128::from(d) * i128::from(q)) as u64;
                        if !a.checked_add(len).is_some_and(|hi| covered(q, a, hi)) {
                            return Err(format!(
                                "record leaf {} reads its group's +{a}..+{len}, which no \
                                 leaf before it writes (a read needs its one writer)",
                                leaf as u64 + q
                            ));
                        }
                    }
                }
                Rc::Slot(_) => {
                    return Err(format!("record leaf {leaf} reads at a literal lane"));
                }
                other => self.outside.push((leaf, other, d, run.count, len)),
            }
        }
        if let Some((o, d)) = own {
            if o < self.end {
                return Err(format!(
                    "record leaf {leaf} writes from +{o}, inside the +{} its group's leaves \
                     before it wrote (one writer an address)",
                    self.end
                ));
            }
            self.end = (n - 1)
                .checked_mul(d)
                .and_then(|x| x.checked_add(o))
                .and_then(|x| x.checked_add(f.span))
                .ok_or_else(|| format!("record leaf {leaf}'s writes overflow"))?;
            self.first.get_or_insert(o);
            push_prog(&mut self.progs, prog(o, d, f.span, n));
        }
        self.leaf += run.count;
        Ok(())
    }
}

/// ★ Level 1's memory premises under the units: the front's entries, every unit at its
/// interface (its record's own premises were checked when its structure was made,
/// [`PremPlan`]), the tail's entries, in program order against the writes before each.
/// Returns the reads checked repeat by repeat (entries' and records').
pub(crate) fn check_premises_v2(
    key: &super::super::verify::ReleaseKey,
    v: &V2,
) -> Result<usize, String> {
    let parts = v.parts.as_ref().ok_or("the units hold no walk")?;
    let mut progs: Vec<Prog> = Vec::new();
    let mut end = 0u64;
    let mut one =
        super::super::verify::premises_entries(key, &v.entries[..v.n_front], &mut progs, &mut end)?;
    // The units' writes, in program order (each its record's, moved by its first address).
    let mut before: Vec<usize> = Vec::with_capacity(v.preps.len());
    let mut first_leaf: Vec<usize> = Vec::with_capacity(v.preps.len());
    let mut at = parts.front.len();
    for (g, p) in parts.groups.iter().zip(&v.preps) {
        before.push(progs.len());
        first_leaf.push(at);
        at += p.leaves;
        let Some((first, rel_end)) = p.prem.span else {
            continue;
        };
        let base =
            g.f.checked_add(first)
                .ok_or("design B verify: a unit's writes overflow")?;
        let i = first_leaf.last().copied().unwrap_or(0);
        if base == 0 {
            return Err(format!(
                "design B verify: unit at leaf {i} writes the sink (address 0): refused"
            ));
        }
        if base < end {
            return Err(format!(
                "design B verify: unit at leaf {i} writes from {base}, inside the {end} addresses \
                 the leaves before it wrote (refused: one writer an address)"
            ));
        }
        end =
            g.f.checked_add(rel_end)
                .ok_or("design B verify: a unit's writes overflow")?;
        for &(a, st, sp, c) in &p.prem.progs {
            push_prog(&mut progs, (a + g.f, st, sp, c));
        }
    }
    // The units' outside reads, at their interfaces, every unit in parallel.
    let front_end = parts.front_end;
    let progs_ref: &[Prog] = &progs;
    let reads: usize = parts
        .groups
        .par_iter()
        .zip(&v.preps)
        .zip(before.par_iter().zip(&first_leaf))
        .map(|((g, p), (&k, &i0))| -> Result<usize, String> {
            let pre = &progs_ref[..k];
            let mut n_reads = 0usize;
            for &(leaf, x, d, count, len) in &p.prem.outside {
                let reps = if d == 0 { 1 } else { count };
                n_reads += reps as usize;
                for q in 0..reps {
                    let i = i0 + leaf as usize + q as usize;
                    let a = outside_addr(g, front_end, x, d, q).ok_or_else(|| {
                        format!("design B verify: leaf {i}'s read does not resolve: refused")
                    })?;
                    let ok = a != 0
                        && a.checked_add(len)
                            .is_some_and(|hi| hi <= g.f && covers(pre, a, hi));
                    if !ok {
                        return Err(format!(
                            "design B verify: leaf {i} reads addresses {a}..+{len}, which no leaf \
                             before it writes (refused: a read needs its one writer)"
                        ));
                    }
                }
            }
            Ok(n_reads)
        })
        .try_reduce(|| 0, |a, b| Ok(a + b))?;
    let _ = reads;
    one += v.preps.iter().map(|p| p.prem.one_by_one).sum::<usize>();
    one +=
        super::super::verify::premises_entries(key, &v.entries[v.n_front..], &mut progs, &mut end)?;
    Ok(one)
}

/// The address an outside read word `x` (stride `d`) names at repeat `q` of a group at its
/// interface, exact in `[0, 2^64)`; `None` when it does not resolve.
fn outside_addr(g: &GroupPart, front_end: u64, x: Rc, d: i64, q: u32) -> Option<u64> {
    let step = i128::from(d) * i128::from(q);
    let word = |v: i128| u64::try_from(v).ok();
    let arg = |v: &[u64], i: u32| -> Option<u64> {
        let ix = usize::try_from(i128::from(i) + step).ok()?;
        v.get(ix).copied()
    };
    match x {
        Rc::Carried(i) => arg(&g.args.carried, i),
        Rc::Answer(i) => arg(&g.args.answers, i),
        Rc::FrontEnd(o) => word(i128::from(front_end) - (i128::from(o) + step)),
        Rc::Val(v) => word(i128::from(v) + step),
        Rc::B3(o) => word(i128::from(g.b3) + i128::from(o) + step),
        Rc::B2(o) => word(i128::from(g.b2) + i128::from(o) + step),
        Rc::Aff(b, sl) if d == 0 => Some(canon(
            &(FE::from(b) + FE::from(sl) * FE::from(g.args.label)),
        )),
        _ => None,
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
/// Refused unless the inner pages fill the piece: a row no inner page holds would count as zero.
fn subs_of(p: &Prep, c: usize, start: u64, d: usize) -> Result<Vec<(Page, u64)>, String> {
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

/// Run `ri` of group `g`'s record (its structure `p`) at the group's interface, its first leaf
/// `at`, as entries: one when its recipes all resolve affinely ([`super::resolve_run`]), else leaf
/// by leaf ([`super::leaf_words`], its literal lanes from the run's first lane).
fn run_entry(
    g: &GroupPart,
    p: &Prep,
    ri: usize,
    front_end: u64,
    at: usize,
    out: &mut Vec<Entry>,
    (base, stride): &mut (Vec<u64>, Vec<i64>),
) -> Result<(), String> {
    let run = &g.rec.runs[ri];
    let n = run.base.len();
    // Resolved into the caller's scratch lists: a run taken leaf by leaf allocates nothing here.
    if resolve_run(run, g, front_end, base, stride)? {
        out.push(Entry {
            body: run.body,
            first_seg: at,
            count: run.count,
            seg_stride: 1,
            base: base.clone(),
            stride: stride.clone(),
        });
        return Ok(());
    }
    let (_, slot0, spl) = p.rinfo[ri];
    for q in 0..run.count {
        let mut cur = slot0 + q as usize * spl as usize;
        let mut w = Vec::with_capacity(n);
        let q0 = i64::from(q);
        leaf_words(run, q0, g, front_end, g.slots(), &mut cur, &mut w)?;
        out.push(Entry {
            body: run.body,
            first_seg: at + q as usize,
            count: 1,
            seg_stride: 1,
            stride: vec![0; w.len()],
            base: w,
        });
    }
    Ok(())
}

/// Level 1's schedule in version 2: the front's and the tail's entries (affine runs, leaf
/// indices of the whole program) and the units (the groups), as items in program order.
pub(crate) struct V2 {
    /// Per unit: its record.
    pub(crate) recs: Vec<Arc<GroupRec>>,
    /// The front's entries, then the tail's.
    pub(crate) entries: Vec<Entry>,
    /// How many of `entries` are the front's.
    pub(crate) n_front: usize,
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

    /// The units' rows by chip and leaves, and their records' templates (each record's once).
    pub(crate) fn unit_totals(&self) -> ([u64; NUM_CHIPS], usize, Vec<u128>) {
        let mut t = [0u64; NUM_CHIPS];
        let mut n = 0usize;
        let mut seen: std::collections::HashSet<usize> = std::collections::HashSet::new();
        let mut ids: Vec<u128> = Vec::new();
        for p in &self.preps {
            for c in 0..NUM_CHIPS {
                t[c] = t[c].saturating_add(p.rows[c]);
            }
            n += p.leaves;
            if seen.insert(Arc::as_ptr(p) as usize) {
                ids.extend(p.bruns.iter().map(|b| b.0).chain(p.called.iter().copied()));
            }
        }
        ids.sort_unstable();
        ids.dedup();
        (t, n, ids)
    }

    /// The leaves holding B3L rows, in program order, as entries ([`Self::lean_entries`]).
    pub(crate) fn b3l_entries(&self, rom: &RomMap) -> Result<Vec<Entry>, String> {
        self.lean_entries(rom, compiler::chip::B3L)
    }

    /// The leaves holding rows of chip `b3` (B3L or B2L, the chips kept in emission order), in
    /// program order, as entries: the front's and the tail's as they are; each unit's runs of such
    /// a template at its interface, a run whose recipes all resolve affinely as one entry
    /// ([`super::resolve_run`]), else leaf by leaf ([`super::leaf_words`], its literal lanes from
    /// the run's first lane).
    pub(crate) fn lean_entries(&self, rom: &RomMap, b3: usize) -> Result<Vec<Entry>, String> {
        let parts = self.parts.as_ref().ok_or("the units hold no walk")?;
        let has = |h: &u128| rom.get(h).is_some_and(|b| b.rows[b3] > 0);
        let copy = |e: &Entry| Entry {
            body: e.body,
            first_seg: e.first_seg,
            count: e.count,
            seg_stride: e.seg_stride,
            base: e.base.clone(),
            stride: e.stride.clone(),
        };
        let mut out: Vec<Entry> = self.entries[..self.n_front]
            .iter()
            .filter(|e| has(&e.body))
            .map(copy)
            .collect();
        // Every unit's B3L leaves, units in parallel (each from its first leaf).
        let mut firsts: Vec<usize> = Vec::with_capacity(self.preps.len());
        let mut leaf = parts.front.len();
        for p in &self.preps {
            firsts.push(leaf);
            leaf += p.leaves;
        }
        let per: Vec<Vec<Entry>> = parts
            .groups
            .par_iter()
            .zip(self.preps.par_iter().zip(&firsts))
            .map(|(g, (p, &first))| -> Result<Vec<Entry>, String> {
                let mut out = Vec::new();
                let mut sc = (Vec::new(), Vec::new());
                let mut at = first;
                let mut calls = g.calls.iter().peekable();
                // A stamped call as a group of its own: its template's record at the call's bases,
                // its ports the carried cells.
                let mut own = GroupPart {
                    rec: Arc::clone(&g.rec),
                    args: Args {
                        label: 0,
                        carried: Vec::new(),
                        answers: Vec::new(),
                        hinted_end: 0,
                    },
                    cap: None,
                    f: 0,
                    b3: 0,
                    b2: 0,
                    cut: None,
                    calls: Vec::new(),
                    ports: Vec::new(),
                };
                for ri in 0..=g.rec.runs.len() {
                    while let Some(c) = calls.next_if(|c| c.run == ri) {
                        let t = &c.info.prep;
                        if t.rows[b3] > 0 {
                            own.rec = Arc::clone(&c.info.rec);
                            own.args.carried.clear();
                            own.args.carried.extend_from_slice(g.ports_of(c));
                            (own.f, own.b3, own.b2) = (g.f + c.a0, g.b3 + c.b3, g.b2 + c.b2);
                            let mut l = at;
                            for (k, run) in own.rec.runs.iter().enumerate() {
                                if has(&run.body) {
                                    run_entry(&own, t, k, parts.front_end, l, &mut out, &mut sc)?;
                                }
                                l += run.count as usize;
                            }
                        }
                        at += c.leaves();
                    }
                    let Some(run) = g.rec.runs.get(ri) else {
                        break;
                    };
                    if has(&run.body) {
                        run_entry(g, p, ri, parts.front_end, at, &mut out, &mut sc)?;
                    }
                    at += run.count as usize;
                }
                Ok(out)
            })
            .collect::<Result<_, String>>()?;
        for v in per {
            out.extend(v);
        }
        out.extend(
            self.entries[self.n_front..]
                .iter()
                .filter(|e| has(&e.body))
                .map(copy),
        );
        Ok(out)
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
    parts.front.len() + parts.groups.iter().map(GroupPart::leaves).sum::<usize>() + parts.tail.len()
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
            let mut called = std::collections::HashSet::new();
            for c in &g.calls {
                if called.insert(c.info.digest) {
                    c.info.rec.runs.iter().for_each(|r| f(r.body));
                }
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

/// The structure of each release macro a block used, across blocks, by its record's address, the
/// record held beside it (so the address is never another record's while the entry lives). Made
/// once a record, a refusal kept as one: groups that ask together wait for the same result.
pub(crate) type PrepCache = Mutex<HashMap<usize, (Arc<GroupRec>, Arc<PrepCell>)>>;
type PrepCell = std::sync::OnceLock<Result<Arc<Prep>, String>>;

/// ★ Every record of a release macro file as a verify uses it: decoded and checked
/// ([`MacroFile::get`]), then its structure under the ROM and its memory premises ([`Prep::of`]).
/// A verify does this for the records its block asks for, so a release does it for all of them.
/// Returns the number of records; a bad one is refused by its number.
#[cfg(any(test, feature = "parallel"))]
pub(crate) fn check_macros(
    file: &MacroFile,
    rom: &RomMap,
    facts: &FactsMap,
) -> Result<usize, String> {
    file.recs.par_iter().try_for_each(|(key, m)| {
        let rec = file.get(key).expect("a key of the file")?;
        Prep::of(&rec, rom, facts)
            .map(drop)
            .map_err(|e| format!("macro {}: {e}", m.no))
    })?;
    Ok(file.recs.len())
}

/// [`V2`] of a walk: no group's leaves expanded. `cache` keeps the structure of each record a
/// group took from the release macros (a captured group: its record is the memo's or the macro
/// file's, shared by every instance), made and checked the first time a block uses it; an emitted
/// group's record is its own and is not cached. `paged`: level 1 is paged by the units (order 2),
/// whose evaluation reads each unit's interface; layout v3 reads none. Refused when `paged` and a
/// group holds stamped calls: their rows are in the unit's total and in none of its inner pages.
pub(crate) fn v2_of(
    parts: &WalkParts,
    rom: &RomMap,
    facts: &FactsMap,
    cache: &PrepCache,
    paged: bool,
) -> Result<V2, String> {
    let preps: Vec<Arc<Prep>> = parts
        .groups
        .par_iter()
        .map(|g| {
            if paged && !g.calls.is_empty() {
                return Err(format!(
                    "a group with {} stamped calls is not paged by units",
                    g.calls.len()
                ));
            }
            // Sequential, so it may run under the cell's lock on a pool thread.
            let made = || Prep::of(&g.rec, rom, facts).map(Arc::new);
            // Its own record, or one with stamped calls (a captured group has none).
            if g.cap.is_none() || !g.calls.is_empty() {
                return Prep::of_group(g, rom, facts).map(Arc::new);
            }
            let cell = {
                let mut held = cache.lock().unwrap();
                let (_, cell) = held
                    .entry(Arc::as_ptr(&g.rec) as usize)
                    .or_insert_with(|| (Arc::clone(&g.rec), Default::default()));
                Arc::clone(cell)
            };
            cell.get_or_init(made).clone()
        })
        .collect::<Result<_, String>>()?;
    let ifaces: Vec<Iface> = parts.groups[..if paged { preps.len() } else { 0 }]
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
    let n_front = entries.len();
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
    Ok(V2 {
        recs: parts.groups.iter().map(|g| Arc::clone(&g.rec)).collect(),
        entries,
        n_front,
        items,
        preps,
        ifaces,
        leaves,
        parts: None,
    })
}

/// The harness's phase clocks of [`eval_v2`] (ns, summed over chips): the flat entries, the
/// keys and body pieces, the inner sums, the instances.
#[cfg(test)]
pub(crate) static PHASE_NS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

#[cfg(test)]
fn phase(i: usize, t0: Instant) {
    PHASE_NS[i].fetch_add(
        t0.elapsed().as_nanos() as u64,
        std::sync::atomic::Ordering::Relaxed,
    );
}

/// Chip `c`'s columns at `r` over `pages` (placed in one table of `2^r.len()` rows): the
/// entries' pages by the flat evaluator, the units' by their inner sums (each computed once per
/// record and piece, at this point). Page order version 2's units: the tests' and the gate
/// harness's (the release evaluates layout v3's items).
#[cfg(test)]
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
    let mut out = super::super::eval_chip(c, &v.entries, &entry_pages, rom, r, width);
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

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// The live reads of a stored body, by what its columns hold: (a word's, a constant's other
    /// than 0, the constant 0's). A read's column and its gate are the AIR's own (`mem`, per chip);
    /// a word is an address the schedule's premises check, a constant is what the body fixes.
    #[cfg(feature = "canon-tiers")]
    fn stored_reads(
        b: &super::super::super::Body,
        mem: &[(usize, usize, stark::lookup::Multiplicity)],
    ) -> [usize; 3] {
        use super::super::super::NONE;
        let mut n = [0usize; 3];
        for (c, col, gate) in mem {
            let w = b.width[*c];
            for row in 0..b.rows[*c] as usize {
                let at = |x: usize| (&b.cst[*c][row * w + x], b.word[*c][row * w + x]);
                let on = gate.evaluate_with::<crate::tables::types::GoldilocksField, _>(|x| {
                    let (v, word) = at(x);
                    assert_eq!(word, NONE, "a read's gate is a constant of the body");
                    *v
                });
                if on == FE::zero() {
                    continue;
                }
                let (v, word) = at(*col);
                n[if word != NONE {
                    0
                } else {
                    1 + usize::from(canon(v) == 0)
                }] += 1;
            }
        }
        n
    }

    /// No file of a release holds a read of address 0: no stored body of the ROM
    /// (`LAMBDA_DESIGNB_KEY`) fixes one in its columns, and no macro record
    /// (`LAMBDA_DESIGNB_MACROS`) and no template of the bundle (`LAMBDA_DESIGNB_KC_BUNDLE`, made
    /// by this build) names 0 as an outside read. First the check itself, on a body with one
    /// read moved to 0.
    #[cfg(feature = "canon-tiers")]
    #[test]
    #[ignore = "reads the release files; box only"]
    fn no_release_file_reads_address_0() {
        use super::super::super::verify::{release_key, release_macros};
        use crate::lfm::witness_mult_tests::{addr_column, chip_airs, group_of, is_mem};
        let g = crate::lfm::compiler::emit_rows(&[], 0, 0).take_groups();
        let chips = g.as_array();
        let mut mem = Vec::new();
        for (name, interactions, _) in chip_airs() {
            let Some(x) = group_of(&g, &name) else {
                assert!(!interactions.iter().any(is_mem), "{name}: no program group");
                continue;
            };
            let c = chips.iter().position(|y| std::ptr::eq(*y, x)).unwrap();
            let reads = interactions.iter().filter(|i| is_mem(i) && !i.is_sender);
            mem.extend(reads.map(|i| (c, addr_column(&name, i), i.multiplicity.clone())));
        }
        // The check sees a read of 0 a body fixes: 7 is an outside word, 5 a release constant.
        let ins = Instr::BaseAlu {
            op: crate::lfm::instr::BaseOp::Add,
            out: Addr(10),
            a: Addr(7),
            b: Addr(5),
            c: Addr(0),
            mult: 0,
        };
        let absolute: Vec<bool> = (0..11).map(|a| a == 5).collect();
        let mask = mult_mask();
        let (_, _, mut b) = super::super::super::derive(&[ins], 0, 0, &absolute, &mask, "control");
        assert_eq!(stored_reads(&b, &mem), [1, 1, 0], "one word, one constant");
        let alu = crate::lfm::compiler::chip::BALU;
        let five = b.cst[alu].iter().zip(&b.word[alu]);
        let five = five
            .enumerate()
            .filter(|(_, (v, w))| canon(v) == 5 && **w == super::super::super::NONE);
        let five: Vec<usize> = five.map(|(i, _)| i).collect();
        assert_eq!(five.len(), 1);
        b.cst[alu][five[0]] = FE::zero();
        assert_eq!(stored_reads(&b, &mem), [1, 0, 1], "the moved read is seen");

        let key = release_key().unwrap().expect("LAMBDA_DESIGNB_KEY");
        let mut total = [0usize; 3];
        let mut bad = Vec::new();
        for (h, b) in &key.rom {
            let n = stored_reads(b, &mem);
            (0..3).for_each(|i| total[i] += n[i]);
            if n[2] != 0 {
                bad.push(format!("body {h:032x} ({}): {} reads of 0", b.label, n[2]));
            }
        }
        println!(
            "READ0 ROM: {} bodies, live reads {} by word, {} of a release constant, {} of address 0",
            key.rom.len(),
            total[0],
            total[1],
            total[2]
        );
        // A record's outside reads: a fixed address (`Val`) must not be 0 at any repeat; every
        // other recipe is an argument or a base, resolved and checked per instance.
        let named = |p: &Prep| {
            let (mut fixed, mut zero) = (0usize, 0usize);
            for &(_, x, d, count, _) in &p.prem.outside {
                for q in 0..if d == 0 { 1 } else { count } {
                    if let Rc::Val(v) = rc_moved(&x, d.wrapping_mul(i64::from(q))) {
                        fixed += 1;
                        zero += usize::from(v == 0);
                    }
                }
            }
            (p.prem.outside.len(), fixed, zero)
        };
        let (_, file) = release_macros().unwrap().expect("LAMBDA_DESIGNB_MACROS");
        let mut sum = (0, 0, 0);
        for k in file.keys() {
            let rec = file.get(k).expect("a key of the file").expect("a record");
            let n = named(&Prep::of(&rec, &key.rom, &key.facts).expect("its premises"));
            sum = (sum.0 + n.0, sum.1 + n.1, sum.2 + n.2);
            if n.2 != 0 {
                bad.push(format!("macro record {k}: {} reads of 0", n.2));
            }
        }
        println!(
            "READ0 MACROS: {} records, {} outside reads, {} at a fixed address, {} at address 0",
            file.len(),
            sum.0,
            sum.1,
            sum.2
        );
        let pieces = crate::lfm::kc_bundle::release_pieces()
            .unwrap()
            .expect("LAMBDA_DESIGNB_KC_BUNDLE");
        super::super::stamp::load(&key.rom, &key.facts).expect("the templates load");
        let infos = super::super::stamp::infos().expect("templates");
        let (mut n, mut loaded, mut consts, mut sum) = (0, 0, 0, (0, 0, 0));
        for ((d, _, reads, _), info) in pieces.stamps().zip(infos) {
            n += 1;
            consts += reads.consts.len();
            let mut zero = usize::from(reads.has_const(0));
            if let Some(i) = info {
                loaded += 1;
                let m = named(&i.prep);
                sum = (sum.0 + m.0, sum.1 + m.1, sum.2 + m.2);
                zero += m.2;
            }
            if zero != 0 {
                bad.push(format!(
                    "template {}: {zero} reads of 0",
                    crate::lfm::kc_bundle::hex(d)
                ));
            }
        }
        println!(
            "READ0 TEMPLATES: {n} ({loaded} with their leaves), {consts} release addresses listed, \
             {} outside reads, {} at a fixed address, {} at address 0",
            sum.0, sum.1, sum.2
        );
        assert_eq!(n, infos.len());
        println!(
            "READ0 SUMMARY: {} {}",
            bad.len(),
            if bad.is_empty() { "PASS" } else { "FAIL" }
        );
        assert!(bad.is_empty(), "{}", bad.join("\n"));
    }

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
        let romv: RomMap = loaded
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
        let facts: FactsMap = romv.iter().map(|(h, b)| (*h, Facts::of(b))).collect();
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
                kc: Default::default(),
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
                    let v = v2_of(&parts, &romv, &facts, &cache, true).expect("v2");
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

    /// A one-row body of chip 0 with `cells` (constant, word), `n_words` words, no value slot.
    fn body1(cells: &[(u64, u32)], n_words: u32) -> Body {
        let mut rows = [0u32; NUM_CHIPS];
        let mut width = [0usize; NUM_CHIPS];
        let mut cst: [Vec<FE>; NUM_CHIPS] = Default::default();
        let mut word: [Vec<u32>; NUM_CHIPS] = Default::default();
        rows[0] = 1;
        width[0] = cells.len();
        cst[0] = cells.iter().map(|c| FE::from(c.0)).collect();
        word[0] = cells.iter().map(|c| c.1).collect();
        Body {
            rows,
            width,
            cst,
            word,
            n_words,
            val0: n_words,
            n_instrs: 1,
            label: "test",
            nz: Default::default(),
        }
    }

    pub(crate) const WB: u128 = 11; // writes [base, base + 2)
    pub(crate) const RB: u128 = 12; // reads word 3 for 2 cells, writes [base, base + 1)

    pub(crate) fn key2() -> super::super::super::verify::ReleaseKey {
        let mut rom = RomMap::default();
        rom.insert(WB, Arc::new(body1(&[(0, 0), (1, 0)], 3)));
        rom.insert(RB, Arc::new(body1(&[(0, 3), (1, 3), (0, 0)], 4)));
        let facts = rom.iter().map(|(h, b)| (*h, Facts::of(b))).collect();
        super::super::super::verify::ReleaseKey {
            rom,
            facts,
            file_digest: [0; crate::lfm::verifier_key::KEY_DIGEST_BYTES],
            path: "test".into(),
        }
    }

    pub(in super::super) fn run(body: u128, count: u32, base: Vec<Rc>, stride: Vec<i64>) -> Run {
        Run {
            body,
            count,
            base,
            stride,
        }
    }

    fn rec(runs: Vec<Run>) -> GroupRec {
        GroupRec {
            runs,
            slots: Vec::new(),
            addrs: 0,
            b3: 0,
            b2: 0,
            outputs: Vec::new(),
            unread: Vec::new(),
            front_reads: Vec::new(),
            label: 0,
            label_fixed: true,
            stream: [0; crate::lfm::verifier_key::KEY_DIGEST_BYTES],
            slot_words: SlotWords::default(),
        }
    }

    /// A walk: the front writes [1, 3) (one WB leaf); one group of `rec` at `f` reading the
    /// carried cells `carried`; no tail.
    pub(crate) fn walk(rec: GroupRec, f: u64, carried: Vec<u64>) -> WalkParts {
        let mut front = Flat::default();
        front.push(WB, &[1, 0, 0]);
        WalkParts {
            front,
            groups: vec![GroupPart {
                rec: Arc::new(rec),
                args: Args {
                    label: 0,
                    carried,
                    answers: Vec::new(),
                    hinted_end: 0,
                },
                cap: None,
                f,
                b3: 0,
                b2: 0,
                cut: None,
                calls: Vec::new(),
                ports: Vec::new(),
            }],
            tail: Flat::default(),
            front_end: 3,
            absolute: vec![false; 4].into(),
            keys: vec![String::new()],
        }
    }

    /// ★ The no-wrap gate sees every repeat: the largest word of a run whose words move up is its last
    /// repeat's, of one whose words move down its first's, and the gate holds to that word exactly.
    #[test]
    fn the_word_bound_covers_every_repeat() {
        let k = key2();
        let base = || vec![Rc::Own(0), Rc::B3(40), Rc::B2(7)];
        let mut g = rec(vec![run(WB, 5, base(), vec![2, -10, 3])]);
        g.addrs = 10;
        let p = Prep::of(&g, &k.rom, &k.facts).expect("a record");
        assert_eq!((p.max_own, p.max_b3, p.max_b2), (8, 40, 19));
        let mut w = walk(g, 3, vec![]);
        let g = &mut w.groups[0];
        let mut at = |f: u64, b3: u64, b2: u64| {
            (g.f, g.b3, g.b2) = (f, b3, b2);
            p.in_range(g, 3)
        };
        let m = u64::MAX;
        assert!(at(m - 8, m - 40, m - 19));
        assert!(!at(m - 7, 0, 0) && !at(0, m - 39, 0) && !at(0, 0, m - 18));
        // A repeat below zero is no word of a record.
        let low = rec(vec![run(WB, 6, base(), vec![2, -10, 3])]);
        assert!(Prep::of(&low, &k.rom, &k.facts).is_err());
    }

    fn premises(rec: GroupRec, f: u64, carried: Vec<u64>) -> Result<usize, String> {
        let k = key2();
        let parts = walk(rec, f, carried);
        let cache: PrepCache = Mutex::new(HashMap::new());
        let mut v = v2_of(&parts, &k.rom, &k.facts, &cache, true)?;
        v.parts = Some(parts);
        check_premises_v2(&k, &v)
    }

    /// An honest group: WB x2 at +0 stride 2 (writes [f, f + 4)), then RB reading its own +0..+2
    /// and RB reading the carried cell (the front's [1, 3)).
    fn honest() -> GroupRec {
        rec(vec![
            run(WB, 2, vec![Rc::Own(0), Rc::B3(0), Rc::B2(0)], vec![2, 0, 0]),
            run(
                RB,
                1,
                vec![Rc::Own(4), Rc::B3(0), Rc::B2(0), Rc::Own(0)],
                vec![0; 4],
            ),
            run(
                RB,
                1,
                vec![Rc::Own(5), Rc::B3(0), Rc::B2(0), Rc::Carried(0)],
                vec![0; 4],
            ),
        ])
    }

    /// Change L3, item 5a: the units' premises (a record's own structure once, each instance at
    /// its interface) accept an honest walk and refuse each fault by name.
    /// ★ The release checks the records no block asked for: a file with one bad record opens, and
    /// the check refuses it by its number, for what it holds and for its structure alike. In a
    /// verify, the groups of one record share one structure, and one refusal.
    #[test]
    fn every_release_macro_is_checked_and_its_structure_made_once() {
        const C: &str = "CPU/(42, 21)/None;|Lx|T1";
        const K: &str = "KECCAK_RND/(1480, 16)/None;|Ly|T1";
        let k = key2();
        let sound = || GroupRec {
            stream: [1; crate::lfm::verifier_key::KEY_DIGEST_BYTES],
            slot_words: SlotWords::default(),
            ..honest()
        };
        let check = |recs: &[(String, GroupRec)]| {
            let file = MacroFile::open(super::super::macros_bytes(recs)).expect("the file opens");
            check_macros(&file, &k.rom, &k.facts)
        };
        assert_eq!(check(&[(C.into(), sound()), (K.into(), sound())]), Ok(2));
        // An own read before its writer.
        let mut early = sound();
        early.runs.swap(0, 1);
        let e = check(&[(C.into(), sound()), (K.into(), early.clone())]).unwrap_err();
        assert!(
            e.starts_with("macro 1: ") && e.contains("which no leaf"),
            "{e}"
        );
        let e = check(&[(C.into(), honest()), (K.into(), sound())]).unwrap_err();
        assert_eq!(e, "macro 0: no structural stream digest");

        let cache: PrepCache = Mutex::new(HashMap::new());
        let ask = |rec: &Arc<GroupRec>| {
            let mut parts = walk(honest(), 3, vec![1]);
            parts.groups[0].rec = Arc::clone(rec);
            parts.groups[0].cap = Some(Vec::new());
            v2_of(&parts, &k.rom, &k.facts, &cache, false).map(|v| Arc::clone(&v.preps[0]))
        };
        let (good, bad) = (Arc::new(sound()), Arc::new(early));
        assert!(Arc::ptr_eq(&ask(&good).unwrap(), &ask(&good).unwrap()));
        let first = ask(&bad).err().expect("refused");
        assert_eq!(ask(&bad).err(), Some(first));
        assert_eq!(cache.lock().unwrap().len(), 2);
    }

    #[test]
    fn unit_premises_refuse_each_fault() {
        premises(honest(), 3, vec![1]).expect("an honest walk");
        // Instance: the group's first write inside the front's writes (f = 2 < 3).
        let e = premises(honest(), 2, vec![1]).unwrap_err();
        assert!(e.contains("one writer an address"), "{e}");
        // Instance: at the sink (the front then writes past it: one writer refuses first, so
        // a group with no front writes before it).
        let e = premises(honest(), 0, vec![1]).unwrap_err();
        assert!(e.contains("sink") || e.contains("one writer"), "{e}");
        // Instance: a carried read past what the front wrote ([2, 4): 3 is the group's own).
        let e = premises(honest(), 3, vec![2]).unwrap_err();
        assert!(e.contains("which no leaf before it writes"), "{e}");
        // Instance: a carried read at the sink.
        let e = premises(honest(), 3, vec![0]).unwrap_err();
        assert!(e.contains("which no leaf before it writes"), "{e}");
        // Instance: a carried cell the arguments do not hold.
        let e = premises(honest(), 3, Vec::new()).unwrap_err();
        assert!(
            e.contains("argument") || e.contains("does not resolve"),
            "{e}"
        );
        // Record: an own read before its writer (+4..+6 read first).
        let mut r = honest();
        r.runs.swap(0, 1);
        let e = premises(r, 3, vec![1]).unwrap_err();
        assert!(e.contains("which no leaf before it writes"), "{e}");
        // Record: overlapping writes (stride 1 under a span of 2).
        let mut r = honest();
        r.runs[0].stride[0] = 1;
        let e = premises(r, 3, vec![1]).unwrap_err();
        assert!(e.contains("one writer an address"), "{e}");
        // Record: a write at the sink.
        let mut r = honest();
        r.runs[0].base[0] = Rc::Val(0);
        let e = premises(r, 3, vec![1]).unwrap_err();
        assert!(e.contains("sink"), "{e}");
        // Record: a read at a literal lane.
        let mut r = honest();
        r.runs[2].base[3] = Rc::Slot(0);
        assert!(premises(r, 3, vec![1]).is_err());
    }

    /// A unit piece whose inner pages do not fill it is refused: past the unit's rows the pages
    /// give out, and the missing rows would count as zero.
    #[test]
    fn a_unit_piece_its_inner_pages_do_not_fill_is_refused() {
        let k = key2();
        let p = Prep::of(&honest(), &k.rom, &k.facts).expect("an honest record");
        let mut checked = 0;
        for c in (0..NUM_CHIPS).filter(|&c| p.rows[c] > 0) {
            let held = |d: usize| {
                subs_of(&p, c, 0, d).map(|s| s.iter().map(|(q, _)| 1u64 << (q.k + q.d)).sum())
            };
            // The largest power of two inside the unit's rows, then the next one, past them.
            let d = p.rows[c].ilog2() as usize;
            assert_eq!(held(d), Ok(1u64 << d));
            let e = held(d + 1).unwrap_err();
            assert_eq!(
                e,
                format!(
                    "a unit piece of {} rows has inner pages for {}",
                    2u64 << d,
                    p.rows[c]
                )
            );
            checked += 1;
        }
        assert!(checked > 0);
    }

    /// The units' premises agree with the leaf-by-leaf reference on every small walk of the
    /// honest record moved and faulted (f, the carried cell, one recipe offset).
    #[test]
    fn unit_premises_match_leaf_by_leaf() {
        use super::super::super::verify::{LeafSchedule, check_premises_leaves};
        let k = key2();
        let mut n = 0;
        for f in 0..8u64 {
            for c in 0..6u64 {
                for o in 0..7u64 {
                    let mut r = honest();
                    r.runs[1].base[3] = Rc::Own(o);
                    let parts = walk(r, f, vec![c]);
                    let flats = expand_parts(&parts, 1, &mut Stats::default());
                    let mut per: Vec<(u128, Vec<u64>)> = Vec::new();
                    for fl in &flats {
                        for i in 0..fl.len() {
                            per.push((fl.bodies[i], fl.words_of(i).to_vec()));
                        }
                    }
                    let want = check_premises_leaves(&k, &LeafSchedule::of(per)).is_ok();
                    let cache: PrepCache = Mutex::new(HashMap::new());
                    let got = v2_of(&parts, &k.rom, &k.facts, &cache, true).and_then(|mut v| {
                        v.parts = Some(parts);
                        check_premises_v2(&k, &v)
                    });
                    // Stricter than leaf by leaf only where an outside read reaches the group's
                    // own addresses (c + 2 > f): completeness, never an acceptance it refuses.
                    if got.is_ok() {
                        assert!(want, "f {f} c {c} o {o}: units accept, leaves refuse");
                    } else if c + 2 <= f {
                        assert!(!want, "f {f} c {c} o {o}: units refuse ({:?})", got.err());
                    }
                    n += 1;
                }
            }
        }
        assert_eq!(n, 8 * 6 * 7);
    }

    /// The evaluators' property test: xorshift, so a case is its seed.
    pub(crate) struct Rng(u64);

    impl Rng {
        pub(crate) fn new(seed: u64) -> Self {
            Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x2545_F491_4F6C_DD1D)
        }
        pub(crate) fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        pub(crate) fn below(&mut self, n: u64) -> u64 {
            (self.next() >> 8) % n
        }
        /// A word, often at an edge of the field or of u64.
        pub(crate) fn word(&mut self) -> u64 {
            const P: u64 = 0xFFFF_FFFF_0000_0001;
            match self.below(10) {
                0 => 0,
                1 => P - 1,
                2 => P,
                3 => P + 1 + self.below(1 << 20),
                4 => u64::MAX - self.below(3),
                5..=7 => self.below(1 << 20),
                _ => self.next(),
            }
        }
        /// `(x, d)` with `x + q d` in `[0, hi]` for every `q < n`; `d = 0` for one repeat.
        pub(crate) fn affine(&mut self, n: u32, hi: u64) -> (u64, i64) {
            let last = i128::from(n) - 1;
            let pick = |r: &mut Self| {
                if r.below(3) == 0 {
                    hi - r.below(4).min(hi)
                } else {
                    r.word().min(hi)
                }
            };
            let a = pick(self);
            if last == 0 {
                return (a, 0);
            }
            let d = if self.below(2) == 0 {
                (i128::from(pick(self)) - i128::from(a)) / last
            } else {
                i128::from(self.below(9)) - 4
            };
            let end = i128::from(a) + d * last;
            match i64::try_from(d) {
                Ok(d) if (0..=i128::from(hi)).contains(&end) => (a, d),
                _ => (a, 0),
            }
        }
    }

    pub(crate) const PT_CHIPS: [usize; 2] = [0, 1];
    const B3: usize = compiler::chip::B3L;
    const N_CARRIED: u64 = 6;
    const N_ANSWERS: u64 = 5;

    /// Bodies with 0 to 6 rows in two paged chips and 0 to 2 in B3L; cells constant, word or both.
    pub(crate) fn pt_rom(g: &mut Rng) -> RomMap {
        let mut rom = RomMap::default();
        for id in 0..6u128 {
            let n_words = 3 + g.below(4) as u32;
            let mut b = body1(&[], n_words);
            b.rows = [0; NUM_CHIPS];
            for (c, w, most) in [(0, 3usize, 7), (1, 2, 4), (B3, 4, 3)] {
                let r = if c == B3 && g.below(2) == 0 {
                    0
                } else {
                    g.below(most)
                };
                b.rows[c] = r as u32;
                b.width[c] = w;
                for _ in 0..r as usize * w {
                    b.cst[c].push(FE::from(if g.below(2) == 0 { 0 } else { g.word() }));
                    b.word[c].push(if g.below(3) == 0 {
                        NONE
                    } else {
                        g.below(u64::from(n_words)) as u32
                    });
                }
            }
            rom.insert(100 + id, Arc::new(b));
        }
        rom
    }

    /// One word's recipe and stride over `n` repeats, of any kind.
    fn pt_rc(g: &mut Rng, n: u32) -> (Rc, i64) {
        let cell = |g: &mut Rng, m: u64| {
            let (x, d) = (g.below(m), g.below(4) as i64 - 1);
            let end = x as i64 + d * (i64::from(n) - 1);
            if n > 1 && (0..m as i64).contains(&end) {
                (x as u32, d)
            } else {
                (x as u32, 0)
            }
        };
        const HALF: u64 = (1 << 62) - 1;
        match g.below(10) {
            0 => {
                let (x, d) = g.affine(n, HALF);
                (Rc::Own(x), d)
            }
            1 => {
                let (x, d) = g.affine(n, HALF);
                (Rc::B3(x), d)
            }
            2 => {
                let (x, d) = g.affine(n, HALF);
                (Rc::B2(x), d)
            }
            3 => {
                let (x, d) = cell(g, N_CARRIED);
                (Rc::Carried(x), d)
            }
            4 => {
                let (x, d) = cell(g, N_ANSWERS);
                (Rc::Answer(x), d)
            }
            5 => {
                let (x, d) = g.affine(n, 1 << 20);
                (Rc::FrontEnd(x), d)
            }
            6 | 7 => {
                let (x, d) = g.affine(n, u64::MAX);
                (Rc::Val(x), d)
            }
            8 => (Rc::Aff(g.word(), g.word()), 0),
            _ => (Rc::Slot(0), 0),
        }
    }

    /// A piece of a record: leaves (body, recipes with strides a repeat), repeated; one leaf: one run.
    #[derive(Clone)]
    struct Seg {
        n: u32,
        leaves: Vec<(u128, Vec<(Rc, i64)>)>,
    }

    fn pt_segs(g: &mut Rng, rom: &RomMap) -> Vec<Seg> {
        let mut last = 100u128;
        (0..1 + g.below(7))
            .map(|_| {
                let most = [1, 4, 8, 23][g.below(4) as usize];
                let n = 1 + g.below(most) as u32;
                let per = if g.below(3) == 0 { 2 + g.below(2) } else { 1 };
                let leaves = (0..per)
                    .map(|_| {
                        if g.below(2) == 0 {
                            last = 100 + u128::from(g.below(6));
                        }
                        let w = rom[&last].n_words;
                        (last, (0..w).map(|_| pt_rc(g, n)).collect())
                    })
                    .collect();
                Seg { n, leaves }
            })
            .collect()
    }

    /// The record of `segs`: word 1 the B3L rows before the leaf, as every real record has it.
    fn pt_rec(segs: &[Seg], rom: &RomMap) -> GroupRec {
        let mut runs: Vec<Run> = Vec::new();
        let mut b3 = 0u64;
        for s in segs {
            let one = s.leaves.len() == 1;
            for q in 0..if one { 1 } else { s.n } {
                for (body, w) in &s.leaves {
                    let count = if one { s.n } else { 1 };
                    let rows = u64::from(rom[body].rows[B3]);
                    let mut base: Vec<Rc> = w
                        .iter()
                        .map(|(r, d)| rc_moved(r, d.wrapping_mul(i64::from(q))))
                        .collect();
                    let mut stride: Vec<i64> =
                        w.iter().map(|x| if count > 1 { x.1 } else { 0 }).collect();
                    base[1] = Rc::B3(b3);
                    stride[1] = if count > 1 { rows as i64 } else { 0 };
                    b3 += rows * u64::from(count);
                    runs.push(Run {
                        body: *body,
                        count,
                        base,
                        stride,
                    });
                }
            }
        }
        let mut r = rec(runs);
        r.b3 = b3;
        r
    }

    /// A word by the definition, in the integers (the label's in the field).
    fn pt_word(r: &Rc, d: i64, q: u32, g: &GroupPart, fe: u64, lane: &mut usize) -> u64 {
        let m = i128::from(d) * i128::from(q);
        let x = match *r {
            Rc::Own(o) => i128::from(g.f) + i128::from(o) + m,
            Rc::B3(o) => i128::from(g.b3) + i128::from(o) + m,
            Rc::B2(o) => i128::from(g.b2) + i128::from(o) + m,
            Rc::FrontEnd(o) => i128::from(fe) - i128::from(o) - m,
            Rc::Val(v) => i128::from(v) + m,
            Rc::Carried(i) => i128::from(g.args.carried[(i128::from(i) + m) as usize]),
            Rc::Answer(i) => i128::from(g.args.answers[(i128::from(i) + m) as usize]),
            Rc::Aff(b, s) => {
                const P: u128 = 0xFFFF_FFFF_0000_0001;
                let sl = u128::from(s) % P * (u128::from(g.args.label) % P) % P;
                ((u128::from(b) % P + sl) % P) as i128
            }
            Rc::Slot(_) => {
                *lane += 1;
                i128::from(g.cap.as_ref().unwrap()[*lane - 1])
            }
        };
        u64::try_from(x).expect("a word of the case")
    }

    /// A random level 1: its units (evaluated by [`eval_v2`]), its flat entries, and its leaves
    /// by the definition.
    pub(crate) struct Case {
        pub(crate) rom: RomMap,
        pub(crate) v: V2,
        pub(crate) entries: Vec<Entry>,
        pub(crate) leaves: Vec<(u128, Vec<u64>)>,
        pub(crate) units: Vec<(usize, usize)>,
        /// Runs by feature: strided argument cells, strided front ends, two lanes a leaf, negative
        /// strides, one repeat.
        pub(crate) seen: [usize; 5],
    }

    pub(crate) fn case(seed: u64) -> Case {
        let g = &mut Rng::new(seed);
        let rom = pt_rom(g);
        let mut seen = [0usize; 5];
        // Records of one leaf list with other recipes share leaf classes (the K / C reductions).
        let mut recs: Vec<Arc<GroupRec>> = Vec::new();
        for _ in 0..1 + g.below(2) {
            let mut segs = pt_segs(g, &rom);
            for _ in 0..1 + g.below(3) {
                recs.push(Arc::new(pt_rec(&segs, &rom)));
                for s in &mut segs {
                    for (_, w) in &mut s.leaves {
                        for x in w.iter_mut() {
                            if g.below(4) == 0 {
                                *x = pt_rc(g, s.n);
                            }
                        }
                    }
                }
            }
        }
        for run in recs.iter().flat_map(|r| &r.runs) {
            let z = || run.base.iter().zip(&run.stride);
            seen[0] += usize::from(
                z().any(|(r, d)| *d != 0 && matches!(r, Rc::Carried(_) | Rc::Answer(_))),
            );
            seen[1] += usize::from(z().any(|(r, d)| *d != 0 && matches!(r, Rc::FrontEnd(_))));
            seen[2] += usize::from(z().filter(|(r, _)| matches!(r, Rc::Slot(_))).count() >= 2);
            seen[3] += usize::from(z().any(|(_, d)| *d < 0));
            seen[4] += usize::from(run.count == 1);
        }
        let front_end = if g.below(2) == 0 {
            u64::MAX - g.below(9)
        } else {
            1 << 20
        };
        let mut leaves: Vec<(u128, Vec<u64>)> = Vec::new();
        let mut b3 = 0u64;
        let flat = |g: &mut Rng, b3: &mut u64, leaves: &mut Vec<(u128, Vec<u64>)>| {
            let mut f = Flat::default();
            f.off.push(0);
            for _ in 0..g.below(5) {
                let (body, n) = (100 + u128::from(g.below(6)), 1 + g.below(9) as u32);
                let w: Vec<(u64, i64)> = (0..rom[&body].n_words)
                    .map(|_| g.affine(n, u64::MAX))
                    .collect();
                for q in 0..n {
                    let mut x: Vec<u64> = w
                        .iter()
                        .map(|&(x, d)| (i128::from(x) + i128::from(d) * i128::from(q)) as u64)
                        .collect();
                    x[1] = *b3;
                    *b3 += u64::from(rom[&body].rows[B3]);
                    f.push(body, &x);
                    leaves.push((body, x));
                }
            }
            f
        };
        let front = flat(g, &mut b3, &mut leaves);
        let mut groups: Vec<GroupPart> = Vec::new();
        for _ in 0..1 + g.below(6) {
            let rec = Arc::clone(&recs[g.below(recs.len() as u64) as usize]);
            let lanes: usize = rec
                .runs
                .iter()
                .map(|r| {
                    r.count as usize * r.base.iter().filter(|x| matches!(x, Rc::Slot(_))).count()
                })
                .sum();
            let part = GroupPart {
                args: Args {
                    label: g.word(),
                    carried: (0..N_CARRIED).map(|_| g.word()).collect(),
                    answers: (0..N_ANSWERS).map(|_| g.word()).collect(),
                    hinted_end: 0,
                },
                cap: Some((0..lanes).map(|_| g.word()).collect()),
                f: if g.below(2) == 0 {
                    g.below(1 << 30)
                } else {
                    (1 << 63) + g.below(1 << 62)
                },
                b3,
                b2: g.below(1 << 63),
                cut: None,
                calls: Vec::new(),
                ports: Vec::new(),
                rec,
            };
            b3 += part.rec.b3;
            let mut lane = 0usize;
            for run in &part.rec.runs {
                for q in 0..run.count {
                    let w = run
                        .base
                        .iter()
                        .zip(&run.stride)
                        .map(|(r, &d)| pt_word(r, d, q, &part, front_end, &mut lane))
                        .collect();
                    leaves.push((run.body, w));
                }
            }
            groups.push(part);
        }
        let tail = flat(g, &mut b3, &mut leaves);
        let n = groups.len();
        let parts = WalkParts {
            front,
            groups,
            tail,
            front_end,
            absolute: vec![false; 4].into(),
            keys: vec![String::new(); n],
        };
        // Each record's structure by `Prep::shape`, its premises aside (reviewed apart).
        let facts = FactsMap::default();
        let cache: PrepCache = Mutex::new(HashMap::new());
        for r in &recs {
            let none = PremPlan::of(&rec(Vec::new()), &facts).expect("no premises");
            let cell = PrepCell::new();
            let _ = cell.set(Prep::shape(r, &rom, none).map(Arc::new));
            let k = Arc::as_ptr(r) as usize;
            cache
                .lock()
                .unwrap()
                .insert(k, (Arc::clone(r), Arc::new(cell)));
        }
        let mut v = v2_of(&parts, &rom, &facts, &cache, true).expect("the units");
        let (entries, n, _) = super::super::entries_of_parts(&parts, 1).expect("the entries");
        assert_eq!((n, v.leaves), (leaves.len(), leaves.len()));
        let units = super::super::units_of_parts(&parts);
        v.parts = Some(parts);
        Case {
            rom,
            v,
            entries,
            leaves,
            units,
            seen,
        }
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
                    w0 += t[x as usize];
                    w1 += &FE::from(x) * &t[x as usize];
                }
                assert_eq!(e0, w0, "{a}..{b}");
                assert_eq!(e1, w1, "{a}..{b}");
            }
        }
    }
}
