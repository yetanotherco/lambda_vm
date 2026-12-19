//! Design A10 (PoC): the cross-tuple body store.
//!
//! A level-1 leaf's K and C groups stamped on a FIRST visit of a tuple, never walked. One
//! reference body per class variant (`K0` the plan's first K, `K1` the other K but the last, `C0`
//! the first C, `C1` the others), learned from the first `ZF_A10_TRAIN` leaves (default 3) this
//! process emitted whole. A stamped part is its variant's compiled body with:
//! - its imports named from the tuple's own front: a named cell (`z`, `alpha`, `beta`, `state[i]`,
//!   `carried[i]`, `answers[i]`, `labels[i]`), a front hint, an Unpack lane of a named cell, or a
//!   cell a fixed distance after a named cell's writer; each index fitted as `c + a·x + b·T`
//!   (`x` one of none, `g`, `root_start(g)`, `answer_start(g)`; `T` one of none, the plan's
//!   groups, roots, answers);
//! - its group-index constant patched (`g`) and its class-ordinal constants stepped;
//! - its address, hint and cap-tag bases accumulated from the builder.
//!
//! The builder takes the part as is ([`LfmBuilder::inject_part`]), the walk goes on over the
//! other groups and the tail, then the real compile. `ZF_A10_CHECK=1` emits the leaf whole beside
//! it and compares instruction for instruction (`A10 STAMPEQ`).

use std::cell::{Cell as StdCell, RefCell};
use std::collections::{HashMap, HashSet};
use std::sync::{Mutex, OnceLock};

use math::field::traits::IsPrimeField;
use rayon::prelude::*;

use super::builder::{Ext, LfmBuilder};
use super::instr::{Addr, B2lCv, B2lHalf, B3lBlock, B3lCv, Instr};
use super::l1_stamp::for_each_addr;
use super::whir_block::WhirBlockPlan;
use crate::tables::types::{FE, GoldilocksField};

fn env_on(k: &str) -> bool {
    std::env::var(k).as_deref() == Ok("1")
}

/// Design A10's store for this process (`ZF_A10_XSTORE=1`).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_on("ZF_A10_XSTORE"))
}

/// Every stamped leaf also emitted whole and compared (`ZF_A10_CHECK=1`).
pub(crate) fn check() -> bool {
    static C: OnceLock<bool> = OnceLock::new();
    *C.get_or_init(|| env_on("ZF_A10_CHECK"))
}

fn train_target() -> usize {
    std::env::var("ZF_A10_TRAIN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3)
}

fn classes() -> &'static [char] {
    static C: OnceLock<Vec<char>> = OnceLock::new();
    C.get_or_init(|| {
        std::env::var("ZF_A10_CLASSES")
            .unwrap_or_else(|_| "KC".into())
            .chars()
            .collect()
    })
}

/// Design A12: whether the store stamps groups of `class` (the carrier leaf's walk keeps those in
/// its serial loop and walks the others at once).
pub(crate) fn stamps(class: Option<char>) -> bool {
    on() && class.is_some_and(|c| classes().contains(&c))
}

thread_local! {
    static VALIDATE_BESIDE: StdCell<bool> = const { StdCell::new(false) };
    static SUPPRESS: StdCell<bool> = const { StdCell::new(false) };
    static REC: RefCell<Option<Rec>> = const { RefCell::new(None) };
}

/// Design A10 (PoC, `ZF_A10_VALIDATE=beside`): while set on this thread, a cut leaf's program
/// leaves its admission check to its caller, who runs it beside the leaf's preparation and refuses
/// before the leaf is proved (the two-leaf worker).
pub(crate) fn set_validate_beside(on: bool) {
    VALIDATE_BESIDE.with(|s| s.set(on));
}

pub(crate) fn validate_beside() -> bool {
    VALIDATE_BESIDE.with(StdCell::get)
}

/// The worker's validation word: `ZF_A10_VALIDATE=beside`.
pub(crate) fn beside_on() -> bool {
    std::env::var("ZF_A10_VALIDATE").as_deref() == Ok("beside")
}

/// While set, nothing is stamped on this thread (the check's whole emission).
pub(crate) fn set_suppress(on: bool) {
    SUPPRESS.with(|s| s.set(on));
}

fn canon(v: FE) -> u64 {
    GoldilocksField::canonical(v.value())
}

/// Every address field of `instr`, in [`for_each_addr`]'s order, without a copy.
fn visit_addrs(instr: &Instr, f: &mut impl FnMut(u64)) {
    match instr {
        Instr::Const { out, .. } | Instr::Hint { out, .. } => f(out.0),
        Instr::BaseAlu { out, a, b, c, .. } | Instr::ExtAlu { out, a, b, c, .. } => {
            f(out.0);
            f(a.0);
            f(b.0);
            f(c.0);
        }
        Instr::Select {
            bit,
            out_l,
            out_r,
            in_l,
            in_r,
            ..
        } => {
            f(bit.0);
            f(out_l.0);
            f(out_r.0);
            f(in_l.0);
            f(in_r.0);
        }
        Instr::Mux {
            bit,
            out,
            in_l,
            in_r,
            ..
        } => {
            f(bit.0);
            f(out.0);
            f(in_l.0);
            f(in_r.0);
        }
        Instr::CapTable(t) => {
            t.nodes.iter().for_each(|a| f(a.0));
            f(t.handle.0);
        }
        Instr::CapRead {
            handle, index, out, ..
        } => {
            f(handle.0);
            f(index.0);
            f(out.0);
        }
        Instr::BitDec {
            input,
            bits,
            halves,
        } => {
            f(input.0);
            bits.iter().for_each(|(a, _)| f(a.0));
            if let Some(h) = halves {
                h.iter().for_each(|(a, _)| f(a.0));
            }
        }
        Instr::Pack { lanes, out, .. } => {
            lanes.iter().for_each(|a| f(a.0));
            f(out.0);
        }
        Instr::Unpack { input, outs, .. } => {
            f(input.0);
            outs.iter().for_each(|a| f(a.0));
        }
        Instr::B3l(k) => {
            if let B3lCv::Words(w) = &k.cv {
                w.iter().for_each(|a| f(a.0));
            }
            match &k.block {
                B3lBlock::Lanes(w) => w.iter().for_each(|a| f(a.0)),
                B3lBlock::Felts(w) => w.iter().for_each(|a| f(a.0)),
            }
            k.outs.iter().for_each(|a| f(a.0));
            if let Some(rev) = &k.rev {
                rev.outs.iter().for_each(|a| f(a.0));
            }
        }
        Instr::B2l(k) => {
            if let B2lCv::Words(w) = &k.cv {
                w.iter().for_each(|a| f(a.0));
            }
            for half in &k.halves {
                match half {
                    B2lHalf::Lanes(w) => w.iter().for_each(|a| f(a.0)),
                    B2lHalf::Felts(w) => w.iter().for_each(|a| f(a.0)),
                }
            }
            k.outs.iter().for_each(|a| f(a.0));
            if let Some((a, _)) = &k.tail {
                f(a.0);
            }
            if let Some(rev) = &k.rev {
                rev.outs.iter().for_each(|a| f(a.0));
            }
        }
        Instr::Public { addr, .. } => f(addr.0),
    }
}

fn slot(instr: &Instr, s: usize) -> Option<u64> {
    let mut k = 0usize;
    let mut out = None;
    visit_addrs(instr, &mut |v| {
        if k == s {
            out = Some(v);
        }
        k += 1;
    });
    out
}

/// One group part of the leaf being emitted.
#[derive(Clone)]
struct GroupRec {
    g: usize,
    key: char,
    i: (usize, usize),
    a: (u64, u64),
    at0: u32,
    at1: u32,
    tag0: u32,
    outputs: Vec<(u64, u64)>,
}

/// The leaf being emitted on this thread.
struct Rec {
    classes: Vec<Option<char>>,
    last_k: Option<usize>,
    front_i: (usize, usize),
    front_a: (u64, u64),
    named: Vec<(&'static str, usize, u64)>,
    groups: Vec<GroupRec>,
    view: Option<FrontView>,
    stamped: usize,
    stamp_s: f64,
    fallbacks: Vec<String>,
}

/// The front's names: its named cells, the writers of the anchors (every named cell's writer
/// when `full`), its hints and the Unpack of each cell.
struct FrontView {
    i: (usize, usize),
    named: HashMap<u64, (&'static str, usize)>,
    by_name: HashMap<(&'static str, usize), u64>,
    writer: HashMap<u64, (usize, usize)>,
    anchors: Vec<(usize, (&'static str, usize))>,
    anchor_at: HashMap<(&'static str, usize), usize>,
    hints: HashMap<(u32, u32), u64>,
    unpack_of: HashMap<u64, usize>,
}

fn is_anchor(n: &str) -> bool {
    matches!(n, "z" | "alpha" | "beta" | "state")
}

impl FrontView {
    fn build(
        instrs: &[Instr],
        i: (usize, usize),
        named_list: &[(&'static str, usize, u64)],
        full: bool,
    ) -> Self {
        let named: HashMap<u64, (&'static str, usize)> =
            named_list.iter().map(|&(n, k, a)| (a, (n, k))).collect();
        let by_name: HashMap<(&'static str, usize), u64> =
            named.iter().map(|(a, k)| (*k, *a)).collect();
        let anchor_addrs: HashSet<u64> = named
            .iter()
            .filter(|(_, (n, _))| is_anchor(n))
            .map(|(a, _)| *a)
            .collect();
        let mut writer: HashMap<u64, (usize, usize)> = HashMap::new();
        let mut hints = HashMap::new();
        let mut unpack_of = HashMap::new();
        for (k, ins) in instrs[i.0..i.1].iter().enumerate() {
            let at = i.0 + k;
            match ins {
                Instr::Hint {
                    arena, index, out, ..
                } => {
                    hints.insert((*arena as u32, *index), out.0);
                }
                Instr::Unpack { input, .. } => {
                    unpack_of.entry(input.0).or_insert(at);
                }
                _ => {}
            }
            let mut s = 0usize;
            visit_addrs(ins, &mut |v| {
                if full || anchor_addrs.contains(&v) {
                    writer.entry(v).or_insert((at, s));
                }
                s += 1;
            });
        }
        let mut anchors: Vec<(usize, (&'static str, usize))> = named
            .iter()
            .filter(|(_, (n, _))| is_anchor(n))
            .filter_map(|(a, k)| writer.get(a).map(|&(w, _)| (w, *k)))
            .collect();
        anchors.sort();
        let anchor_at = anchors.iter().map(|&(w, k)| (k, w)).collect();
        Self {
            i,
            named,
            by_name,
            writer,
            anchors,
            anchor_at,
            hints,
            unpack_of,
        }
    }

    /// The name of front cell `v` (training: needs `full`).
    fn name(&self, instrs: &[Instr], v: u64) -> Sym {
        if let Some(&(n, i)) = self.named.get(&v) {
            return Sym::Ix {
                kind: n.to_string(),
                idx: i as i64,
            };
        }
        let Some(&(i, s)) = self.writer.get(&v) else {
            return Sym::Absent;
        };
        if let Instr::Hint { arena, index, .. } = &instrs[i] {
            return Sym::Ix {
                kind: format!("hint{arena}"),
                idx: *index as i64,
            };
        }
        if let Instr::Unpack { input, .. } = &instrs[i]
            && let Some(&(n, k)) = self.named.get(&input.0)
        {
            return Sym::Ix {
                kind: format!("unpack.{n}.{s}"),
                idx: k as i64,
            };
        }
        let k = self.anchors.partition_point(|&(w, _)| w <= i);
        if k > 0 {
            let (w, a) = self.anchors[k - 1];
            return Sym::Anch {
                anchor: a,
                d: i - w,
                slot: s,
            };
        }
        if i - self.i.0 < (self.i.1 - self.i.0) / 2 {
            Sym::Head {
                i: i - self.i.0,
                slot: s,
            }
        } else {
            Sym::Tail {
                d: self.i.1 - i,
                slot: s,
            }
        }
    }

    fn named_kind(n: &str) -> Option<&'static str> {
        Some(match n {
            "z" => "z",
            "alpha" => "alpha",
            "beta" => "beta",
            "state" => "state",
            "carried" => "carried",
            "answers" => "answers",
            "labels" => "labels",
            _ => return None,
        })
    }

    fn resolve(&self, instrs: &[Instr], m: &Model, xs: [i64; 4], tv: [i64; 3]) -> Option<u64> {
        match m {
            Model::Ix {
                kind,
                x,
                a,
                t,
                b,
                c,
            } => {
                let xv = if *x == 0 { 0 } else { xs[*x as usize - 1] };
                let t_ = if *t == 0 { 0 } else { tv[*t as usize - 1] };
                let ix = c + a * xv + b * t_;
                if let Some(arena) = kind.strip_prefix("hint") {
                    self.hints.get(&(arena.parse().ok()?, ix as u32)).copied()
                } else if let Some(rest) = kind.strip_prefix("unpack.") {
                    let (n, s) = rest.rsplit_once('.')?;
                    let cell = *self.by_name.get(&(Self::named_kind(n)?, ix as usize))?;
                    let s: usize = s.parse().ok()?;
                    self.unpack_of.get(&cell).and_then(|&i| slot(&instrs[i], s))
                } else {
                    self.by_name
                        .get(&(Self::named_kind(kind)?, ix as usize))
                        .copied()
                }
            }
            Model::Fixed(Sym::Head { i, slot: s }) => slot(&instrs[self.i.0 + i], *s),
            Model::Fixed(Sym::Tail { d, slot: s }) => slot(&instrs[self.i.1 - d], *s),
            Model::Fixed(Sym::Anch { anchor, d, slot: s }) => {
                let w = *self.anchor_at.get(anchor)?;
                slot(&instrs[w + d], *s)
            }
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
enum Sym {
    Ix {
        kind: String,
        idx: i64,
    },
    Head {
        i: usize,
        slot: usize,
    },
    Tail {
        d: usize,
        slot: usize,
    },
    /// A computed cell `d` instructions after the writer of a named cell (operand `slot`).
    Anch {
        anchor: (&'static str, usize),
        d: usize,
        slot: usize,
    },
    Absent,
}

#[derive(Clone, Debug)]
enum Model {
    Ix {
        kind: String,
        x: u8,
        a: i64,
        t: u8,
        b: i64,
        c: i64,
    },
    Fixed(Sym),
    Unfit(String),
}

/// A training point: the name, the group's `[g, root_start, answer_start, class ordinal]`, the plan's
/// `[groups, roots, answers]` and the training tuple's ordinal.
type Pt = (Sym, [i64; 4], [i64; 3], usize);

/// The probe's fit (`designa_fleet_stampeq`): one name kind, its index `c + a·x + b·T`.
fn fit(pts: &[Pt]) -> Model {
    let s0 = &pts[0].0;
    let Sym::Ix { kind, .. } = s0 else {
        return if pts.iter().all(|p| &p.0 == s0) {
            Model::Fixed(s0.clone())
        } else {
            Model::Unfit(format!(
                "names differ {:?}",
                pts.iter().map(|p| &p.0).take(3).collect::<Vec<_>>()
            ))
        };
    };
    let mut idx = Vec::new();
    for p in pts {
        match &p.0 {
            Sym::Ix { kind: k, idx: i } if k == kind => idx.push(*i),
            other => return Model::Unfit(format!("kinds differ {kind} vs {other:?}")),
        }
    }
    for x in 0..5u8 {
        let xv = |p: &Pt| if x == 0 { 0 } else { p.1[x as usize - 1] };
        let mut a = None;
        'find: for i in 0..pts.len() {
            for j in i + 1..pts.len() {
                if pts[i].3 == pts[j].3 && xv(&pts[i]) != xv(&pts[j]) {
                    let (dl, dx) = (idx[j] - idx[i], xv(&pts[j]) - xv(&pts[i]));
                    if dl % dx == 0 {
                        a = Some(dl / dx);
                    }
                    break 'find;
                }
            }
        }
        if a.is_none()
            && let Some((i, j)) = (0..pts.len())
                .flat_map(|i| (i + 1..pts.len()).map(move |j| (i, j)))
                .find(|&(i, j)| xv(&pts[i]) != xv(&pts[j]))
        {
            let (dl, dx) = (idx[j] - idx[i], xv(&pts[j]) - xv(&pts[i]));
            if dl % dx == 0 {
                a = Some(dl / dx);
            }
        }
        let a = match (x, a) {
            (0, _) => 0,
            (_, Some(a)) => a,
            (_, None) => continue,
        };
        let r: Vec<i64> = (0..pts.len()).map(|j| idx[j] - a * xv(&pts[j])).collect();
        for t in 0..4u8 {
            let tv = |p: &Pt| if t == 0 { 0 } else { p.2[t as usize - 1] };
            let b = match (0..pts.len()).find(|&j| tv(&pts[j]) != tv(&pts[0])) {
                None => 0,
                Some(j) => {
                    let (dr, dt) = (r[j] - r[0], tv(&pts[j]) - tv(&pts[0]));
                    if dr % dt != 0 {
                        continue;
                    }
                    dr / dt
                }
            };
            if t != 0 && b == 0 {
                continue;
            }
            let c = r[0] - b * tv(&pts[0]);
            if (0..pts.len()).all(|j| r[j] == c + b * tv(&pts[j])) {
                return Model::Ix {
                    kind: kind.clone(),
                    x,
                    a,
                    t,
                    b,
                    c,
                };
            }
        }
    }
    Model::Unfit(format!(
        "{kind} idx {:?}",
        idx.iter().take(6).collect::<Vec<_>>()
    ))
}

/// A fitted constant's value at `xs`, `tv`.
fn value_of(m: &Model, xs: [i64; 4], tv: [i64; 3]) -> Option<u64> {
    match m {
        Model::Ix { x, a, t, b, c, .. } => {
            let xv = if *x == 0 { 0 } else { xs[*x as usize - 1] };
            let t_ = if *t == 0 { 0 } else { tv[*t as usize - 1] };
            Some(
                c.wrapping_add(a.wrapping_mul(xv))
                    .wrapping_add(b.wrapping_mul(t_)) as u64,
            )
        }
        _ => None,
    }
}

const OWN: u64 = 1 << 62;
const IMP: u64 = 2 << 62;
const EARLIER: u64 = 3 << 62;
const LOW: u64 = (1 << 62) - 1;

/// One class variant's reference body and what a stamp of it needs.
struct Var {
    ref_g: usize,
    ref_ord: i128,
    norm: Vec<Instr>,
    span: u64,
    hints: Vec<(u32, u32)>,
    tags: u32,
    at_adv: u32,
    /// Per arena: the part's first hint index minus the arena position before it.
    hint_off: Vec<(u32, i64)>,
    tag_off: i64,
    /// The bus fractions, offsets in the part.
    outputs: Vec<(u64, u64)>,
    n_imports: usize,
    points: Vec<Vec<Pt>>,
    models: Vec<Model>,
    /// Every training part's Consts' first lanes (reference order), its x values, the plan's T
    /// values and its tuple.
    cvals: Vec<(Vec<u64>, [i64; 4], [i64; 3], usize)>,
    /// The body positions of the reference's Consts.
    cpos: Vec<usize>,
    /// Per body position of a Const whose first lane moves: its fitted value.
    cmodels: HashMap<usize, Model>,
    /// Reads of the reference's instructions: own cells by offset, imports by ordinal, earlier
    /// parts' cells by (class, offset), raw addresses.
    own_reads: Vec<u64>,
    imp_reads: Vec<u64>,
    earlier_reads: Vec<((char, u64), u64)>,
    raw_reads: Vec<(u64, u64)>,
    seen: usize,
    bad: Option<String>,
}

#[derive(Default)]
struct Store {
    vars: HashMap<String, Var>,
    tuples: usize,
    ready: bool,
}

fn store() -> &'static Mutex<Store> {
    static S: OnceLock<Mutex<Store>> = OnceLock::new();
    S.get_or_init(Default::default)
}

fn key_of(classes: &[Option<char>], last_k: Option<usize>, g: usize) -> Option<char> {
    if Some(g) == last_k {
        Some('k')
    } else {
        classes.get(g).copied().flatten()
    }
}

/// Group `g`'s variant name and its ordinal within its class key.
fn var_of(classes: &[Option<char>], last_k: Option<usize>, g: usize) -> Option<(String, i128)> {
    let key = key_of(classes, last_k, g)?;
    let ord = (0..g)
        .filter(|&i| key_of(classes, last_k, i) == Some(key))
        .count();
    Some((
        format!("{key}{}", if ord == 0 { 0 } else { 1 }),
        ord as i128,
    ))
}

/// Starts the record of a leaf emitted on `b` (design A10 on, the stamping emission).
pub(crate) fn begin(b: &LfmBuilder, classes: Vec<Option<char>>) {
    if !on() {
        return;
    }
    let last_k = crate::block_whir::slot_plan::last_k_of(&classes);
    REC.with(|r| {
        *r.borrow_mut() = Some(Rec {
            classes,
            last_k,
            front_i: (b.emitted(), 0),
            front_a: (b.next_addr(), 0),
            named: Vec::new(),
            groups: Vec::new(),
            view: None,
            stamped: 0,
            stamp_s: 0.0,
            fallbacks: Vec::new(),
        })
    });
}

/// The front is emitted: its end and its named cells.
pub(crate) fn front_done(b: &LfmBuilder, named: Vec<(&'static str, usize, u64)>) {
    REC.with(|r| {
        if let Some(rec) = r.borrow_mut().as_mut() {
            rec.front_i.1 = b.emitted();
            rec.front_a.1 = b.next_addr();
            rec.named = named;
        }
    });
}

/// A walked group's record.
pub(crate) fn group_walked(
    b: &LfmBuilder,
    g: usize,
    start: (usize, u64, u32, u32),
    at1: u32,
    outputs: &[(Ext, Ext)],
) {
    REC.with(|r| {
        if let Some(rec) = r.borrow_mut().as_mut() {
            let key = key_of(&rec.classes, rec.last_k, g).unwrap_or('?');
            rec.groups.push(GroupRec {
                g,
                key,
                i: (start.0, b.emitted()),
                a: (start.1, b.next_addr()),
                at0: start.2,
                at1,
                tag0: start.3,
                outputs: outputs.iter().map(|(n, d)| (n.0.0, d.0.0)).collect(),
            });
        }
    });
}

/// Group `g` stamped from the store into `b` when its variant is ready: its bus fractions.
/// `None`: walk it.
pub(crate) fn try_stamp(
    b: &mut LfmBuilder,
    plan: &WhirBlockPlan,
    g: usize,
    at: &mut u32,
) -> Option<Vec<(Ext, Ext)>> {
    if SUPPRESS.with(StdCell::get) {
        return None;
    }
    REC.with(|r| {
        let mut guard = r.borrow_mut();
        let rec = guard.as_mut()?;
        let (var, ord) = var_of(&rec.classes, rec.last_k, g)?;
        let key = var.chars().next()?;
        if !classes().contains(&key) {
            return None;
        }
        let st = store().lock().ok()?;
        if !st.ready {
            return None;
        }
        let Some(v) = st.vars.get(&var) else {
            rec.fallbacks.push(format!("g{g} {var}: no reference"));
            return None;
        };
        if let Some(why) = &v.bad {
            rec.fallbacks.push(format!("g{g} {var}: {why}"));
            return None;
        }
        let t = std::time::Instant::now();
        let instrs_all = b.instrs();
        if rec.view.is_none() {
            rec.view = Some(FrontView::build(instrs_all, rec.front_i, &rec.named, false));
        }
        let view = rec.view.as_ref()?;
        let n = plan.num_groups();
        let tv = [
            n as i64,
            plan.root_start(n) as i64,
            plan.answer_start(n) as i64,
        ];
        let xs = [
            g as i64,
            plan.root_start(g) as i64,
            plan.answer_start(g) as i64,
            ord as i64,
        ];
        let mut cvals: HashMap<usize, u64> = HashMap::with_capacity(v.cmodels.len());
        for (&j, m) in &v.cmodels {
            match value_of(m, xs, tv) {
                Some(x) => {
                    cvals.insert(j, x);
                }
                None => {
                    rec.fallbacks
                        .push(format!("g{g} {var}: constant @{j} unfit"));
                    return None;
                }
            }
        }
        let mut pred = Vec::with_capacity(v.models.len());
        for (k, m) in v.models.iter().enumerate() {
            match view.resolve(instrs_all, m, xs, tv) {
                Some(a) => pred.push(a),
                None => {
                    rec.fallbacks
                        .push(format!("g{g} {var}: import {k} unresolved {m:?}"));
                    return None;
                }
            }
        }
        // The latest earlier group of each class: its first address.
        let mut earlier: HashMap<char, u64> = HashMap::new();
        for p in &rec.groups {
            earlier.insert(p.key, p.a.0);
        }
        for ((c, _), _) in &v.earlier_reads {
            if !earlier.contains_key(c) {
                rec.fallbacks
                    .push(format!("g{g} {var}: no earlier part of class {c}"));
                return None;
            }
        }
        let a0 = b.next_addr();
        let tag0 = b.cap_tables();
        let at0 = *at;
        let hint_base: HashMap<u32, u32> = v
            .hint_off
            .iter()
            .map(|&(arena, off)| (arena, (at0 as i64 + off) as u32))
            .collect();
        let tag_base = (tag0 as i64 + v.tag_off) as u32;
        let decode = |x: u64| -> u64 {
            match x >> 62 {
                1 => a0 + (x & LOW),
                2 => pred[(x & LOW) as usize],
                3 => {
                    let c = ((x >> 40) & 0xff) as u8 as char;
                    earlier[&c] + (x & ((1 << 40) - 1))
                }
                _ => x,
            }
        };
        let instrs: Vec<Instr> = v
            .norm
            .par_iter()
            .enumerate()
            .map(|(j, ins)| {
                let mut x = ins.clone();
                match &mut x {
                    Instr::Hint { arena, index, .. } => {
                        *index = index.wrapping_add(*hint_base.get(&(*arena as u32)).unwrap_or(&0))
                    }
                    Instr::CapTable(t) => t.tag = t.tag.wrapping_add(tag_base),
                    Instr::Const { value, .. } => {
                        if let Some(&c) = cvals.get(&j) {
                            value[0] = FE::from(c);
                        }
                    }
                    _ => {}
                }
                for_each_addr(&mut x, &mut |a: &mut Addr| a.0 = decode(a.0));
                x
            })
            .collect();
        let mut other: Vec<(u64, u64)> = Vec::new();
        for (k, &n) in v.imp_reads.iter().enumerate() {
            if n != 0 {
                other.push((pred[k], n));
            }
        }
        for &((c, off), n) in &v.earlier_reads {
            other.push((earlier[&c] + off, n));
        }
        other.extend_from_slice(&v.raw_reads);
        let i0 = b.emitted();
        if let Err(e) = b.inject_part(instrs, &v.own_reads, &other, v.tags) {
            panic!("design A10: inject g{g} {var}: {e}");
        }
        *at = at0 + v.at_adv;
        let outputs: Vec<(Ext, Ext)> = v
            .outputs
            .iter()
            .map(|&(n, d)| (Ext(Addr(a0 + n)), Ext(Addr(a0 + d))))
            .collect();
        rec.groups.push(GroupRec {
            g,
            key,
            i: (i0, b.emitted()),
            a: (a0, b.next_addr()),
            at0,
            at1: *at,
            tag0,
            outputs: outputs.iter().map(|(n, d)| (n.0.0, d.0.0)).collect(),
        });
        rec.stamped += 1;
        rec.stamp_s += t.elapsed().as_secs_f64();
        Some(outputs)
    })
}

/// Design A13: one store group of the carrier leaf, its constants and imports resolved from the
/// front, waiting for its place ([`StampSet::place`]).
struct Prep {
    g: usize,
    var: String,
    cvals: HashMap<usize, u64>,
    pred: Vec<u64>,
}

/// ★ Design A13: the carrier leaf's store groups stamped at once. [`try_stamp`] does, group by
/// group in the serial loop: resolve the variant's constants and imports from the front (here all
/// up front, [`stamp_set`]), then patch its body at the builder's place. Here the caller lays the
/// leaf out (a stamped part's size is its variant's), places each part ([`Self::place`]) and
/// patches its body on the way into the builder ([`Self::fix`], in parallel), the same instruction
/// for instruction as [`try_stamp`] at that place. The store stays locked while the set lives.
pub(crate) struct StampSet {
    st: std::sync::MutexGuard<'static, Store>,
    preps: Vec<Prep>,
    classes: Vec<Option<char>>,
    last_k: Option<usize>,
    prep_s: f64,
}

/// Design A13: where a stamped part lands ([`StampSet::place`]): its first address, its hint
/// bases per arena, its cap-tag base, its imports and the first address of the latest earlier
/// group of each class.
pub(crate) struct Place {
    a0: u64,
    hint_base: HashMap<u32, u32>,
    tag_base: u32,
    earlier: HashMap<char, u64>,
}

/// Design A13: the store's stamps of the carrier leaf's groups `stamp` (in order, each a group
/// [`stamps`] covers; `groups` is the leaf's every group, in order), or `None` when the store is
/// not ready or any of them would fall back (the serial loop then stamps what it can and walks
/// the rest, recording why). A group of a variant the store does not stamp (the last K) is left
/// out of the set: the caller walks it.
pub(crate) fn stamp_set(
    b: &LfmBuilder,
    plan: &WhirBlockPlan,
    groups: &[usize],
    stamp: &[usize],
) -> Option<(StampSet, Vec<usize>)> {
    if SUPPRESS.with(StdCell::get) {
        return None;
    }
    let t = std::time::Instant::now();
    REC.with(|r| {
        let mut guard = r.borrow_mut();
        let rec = guard.as_mut()?;
        let st = store().lock().ok()?;
        if !st.ready {
            return None;
        }
        let instrs_all = b.instrs();
        if rec.view.is_none() {
            rec.view = Some(FrontView::build(instrs_all, rec.front_i, &rec.named, false));
        }
        let view = rec.view.as_ref()?;
        let n = plan.num_groups();
        let tv = [
            n as i64,
            plan.root_start(n) as i64,
            plan.answer_start(n) as i64,
        ];
        let mut preps = Vec::with_capacity(stamp.len());
        let mut walk = Vec::new();
        for &g in stamp {
            let (var, ord) = var_of(&rec.classes, rec.last_k, g)?;
            let key = var.chars().next()?;
            if !classes().contains(&key) {
                walk.push(g);
                continue;
            }
            let v = st.vars.get(&var)?;
            if v.bad.is_some() {
                return None;
            }
            let xs = [
                g as i64,
                plan.root_start(g) as i64,
                plan.answer_start(g) as i64,
                ord as i64,
            ];
            let mut cvals: HashMap<usize, u64> = HashMap::with_capacity(v.cmodels.len());
            for (&j, m) in &v.cmodels {
                cvals.insert(j, value_of(m, xs, tv)?);
            }
            let pred = v
                .models
                .iter()
                .map(|m| view.resolve(instrs_all, m, xs, tv))
                .collect::<Option<Vec<u64>>>()?;
            // Every class it reads an earlier part of has a group before it in this leaf.
            let before: HashSet<char> = groups
                .iter()
                .take_while(|&&h| h != g)
                .filter_map(|&h| key_of(&rec.classes, rec.last_k, h))
                .collect();
            if v.earlier_reads.iter().any(|((c, _), _)| !before.contains(c)) {
                return None;
            }
            preps.push(Prep {
                g,
                var,
                cvals,
                pred,
            });
        }
        Some((
            StampSet {
                st,
                preps,
                classes: rec.classes.clone(),
                last_k: rec.last_k,
                prep_s: t.elapsed().as_secs_f64(),
            },
            walk,
        ))
    })
}

impl StampSet {
    fn var(&self, k: usize) -> &Var {
        &self.st.vars[&self.preps[k].var]
    }

    /// The set's part of group `g`, if it stamps it.
    pub(crate) fn index_of(&self, g: usize) -> Option<usize> {
        self.preps.iter().position(|p| p.g == g)
    }

    /// Group `g`'s class key (the last K is `k`), as the record keys it.
    pub(crate) fn key(&self, g: usize) -> char {
        key_of(&self.classes, self.last_k, g).unwrap_or('?')
    }

    /// Part `k`'s body: the variant's instructions, [`Self::fix`]ed on the way in.
    pub(crate) fn body(&self, k: usize) -> &[Instr] {
        &self.var(k).norm
    }

    /// Part `k`'s own cells' reads, cap tables and arena advance.
    pub(crate) fn size(&self, k: usize) -> (&[u64], u32, u32) {
        let v = self.var(k);
        (&v.own_reads, v.tags, v.at_adv)
    }

    /// Part `k` placed at address `a0`, cap tag `tag0` and arena position `at0`, after groups
    /// whose latest per class starts at `earlier`: the place, its reads before it and its bus
    /// fractions ([`try_stamp`]'s, at the same place).
    #[allow(clippy::type_complexity)]
    pub(crate) fn place(
        &self,
        k: usize,
        a0: u64,
        tag0: u32,
        at0: u32,
        earlier: &HashMap<char, u64>,
    ) -> (Place, Vec<(u64, u64)>, Vec<(Ext, Ext)>) {
        let v = self.var(k);
        let pred = &self.preps[k].pred;
        let hint_base: HashMap<u32, u32> = v
            .hint_off
            .iter()
            .map(|&(arena, off)| (arena, (at0 as i64 + off) as u32))
            .collect();
        let tag_base = (tag0 as i64 + v.tag_off) as u32;
        let mut other: Vec<(u64, u64)> = Vec::new();
        for (j, &n) in v.imp_reads.iter().enumerate() {
            if n != 0 {
                other.push((pred[j], n));
            }
        }
        for &((c, off), n) in &v.earlier_reads {
            other.push((earlier[&c] + off, n));
        }
        other.extend_from_slice(&v.raw_reads);
        let outputs = v
            .outputs
            .iter()
            .map(|&(n, d)| (Ext(Addr(a0 + n)), Ext(Addr(a0 + d))))
            .collect();
        let earlier = v
            .earlier_reads
            .iter()
            .map(|((c, _), _)| (*c, earlier[c]))
            .collect();
        (
            Place {
                a0,
                hint_base,
                tag_base,
                earlier,
            },
            other,
            outputs,
        )
    }

    /// Body instruction `j` of part `k` patched for its place ([`try_stamp`]'s patch).
    pub(crate) fn fix(&self, k: usize, place: &Place, j: usize, x: &mut Instr) {
        let pred = &self.preps[k].pred;
        match x {
            Instr::Hint { arena, index, .. } => {
                *index = index.wrapping_add(*place.hint_base.get(&(*arena as u32)).unwrap_or(&0))
            }
            Instr::CapTable(t) => t.tag = t.tag.wrapping_add(place.tag_base),
            Instr::Const { value, .. } => {
                if let Some(&c) = self.preps[k].cvals.get(&j) {
                    value[0] = FE::from(c);
                }
            }
            _ => {}
        }
        for_each_addr(x, &mut |a: &mut Addr| {
            a.0 = match a.0 >> 62 {
                1 => place.a0 + (a.0 & LOW),
                2 => pred[(a.0 & LOW) as usize],
                3 => {
                    let c = ((a.0 >> 40) & 0xff) as u8 as char;
                    place.earlier[&c] + (a.0 & ((1 << 40) - 1))
                }
                _ => a.0,
            }
        });
    }

    /// The seconds the set took to prepare.
    pub(crate) fn prep_secs(&self) -> f64 {
        self.prep_s
    }
}

/// Design A13: a part of the carrier leaf laid out by its caller (stamped from the set, or walked
/// alone and moved), recorded as [`try_stamp`] and [`group_walked`] record theirs.
#[allow(clippy::too_many_arguments)]
pub(crate) fn part_placed(
    g: usize,
    key: char,
    i: (usize, usize),
    a: (u64, u64),
    at0: u32,
    at1: u32,
    tag0: u32,
    outputs: &[(Ext, Ext)],
    stamped: Option<f64>,
) {
    REC.with(|r| {
        if let Some(rec) = r.borrow_mut().as_mut() {
            rec.groups.push(GroupRec {
                g,
                key,
                i,
                a,
                at0,
                at1,
                tag0,
                outputs: outputs.iter().map(|(n, d)| (n.0.0, d.0.0)).collect(),
            });
            if let Some(secs) = stamped {
                rec.stamped += 1;
                rec.stamp_s += secs;
            }
        }
    });
}

/// What a finished leaf's record says: groups stamped, stamp seconds, fallbacks.
pub(crate) struct Done {
    pub(crate) stamped: usize,
    pub(crate) groups: usize,
    pub(crate) stamp_s: f64,
    pub(crate) fallbacks: Vec<String>,
}

/// The leaf's record taken after its compile; a leaf emitted whole trains the store while it
/// is not ready.
pub(crate) fn finish(plan: &WhirBlockPlan, instrs: &[Instr]) -> Option<Done> {
    let rec = REC.with(|r| r.borrow_mut().take())?;
    if SUPPRESS.with(StdCell::get) {
        return None;
    }
    let done = Done {
        stamped: rec.stamped,
        groups: rec.groups.len(),
        stamp_s: rec.stamp_s,
        fallbacks: rec.fallbacks.clone(),
    };
    if rec.stamped == 0 {
        let ready = store().lock().map(|s| s.ready).unwrap_or(true);
        if !ready {
            let t = std::time::Instant::now();
            train(plan, instrs, &rec);
            eprintln!(
                "A10 TRAIN leaf of {} groups in {:.3} s",
                rec.groups.len(),
                t.elapsed().as_secs_f64()
            );
        }
    }
    Some(done)
}

/// A group part normalised: own addresses by offset, front addresses by import ordinal, earlier
/// groups' by class and offset; hint indices from the part's first per arena, cap tags from its
/// first. Also its imports (absolute) and its first hint per arena and first tag.
#[allow(clippy::type_complexity)]
fn norm_part(
    instrs: &[Instr],
    rec: &Rec,
    p: &GroupRec,
    earlier: &[GroupRec],
) -> (
    Vec<Instr>,
    Vec<u64>,
    Vec<(u32, u32)>,
    Option<u32>,
    Vec<(u32, u32)>,
    u32,
) {
    let (fa0, fa1) = rec.front_a;
    let mut imports: Vec<u64> = Vec::new();
    let mut seen: HashMap<u64, u64> = HashMap::new();
    let mut out = Vec::with_capacity(p.i.1 - p.i.0);
    let mut hint_base: HashMap<u32, u32> = HashMap::new();
    let mut hint_order: Vec<(u32, u32)> = Vec::new();
    let mut hint_count: HashMap<u32, u32> = HashMap::new();
    let mut tag_base: Option<u32> = None;
    let mut tags = 0u32;
    for i in &instrs[p.i.0..p.i.1] {
        let mut x = i.clone();
        match &mut x {
            Instr::Hint { arena, index, .. } => {
                let a = *arena as u32;
                let b = *hint_base.entry(a).or_insert_with(|| {
                    hint_order.push((a, *index));
                    *index
                });
                *hint_count.entry(a).or_default() += 1;
                *index = index.wrapping_sub(b);
            }
            Instr::CapTable(t) => {
                let b = *tag_base.get_or_insert(t.tag);
                t.tag = t.tag.wrapping_sub(b);
                tags += 1;
            }
            _ => {}
        }
        for_each_addr(&mut x, &mut |a: &mut Addr| {
            let v = a.0;
            a.0 = if v >= p.a.0 && v < p.a.1 {
                OWN | (v - p.a.0)
            } else if v >= fa0 && v < fa1 {
                let k = *seen.entry(v).or_insert_with(|| {
                    imports.push(v);
                    imports.len() as u64 - 1
                });
                IMP | k
            } else if let Some(q) = earlier.iter().find(|q| v >= q.a.0 && v < q.a.1) {
                EARLIER | ((q.key as u64) << 40) | (v - q.a.0)
            } else {
                v
            };
        });
        out.push(x);
    }
    let mut hc: Vec<(u32, u32)> = hint_count.into_iter().collect();
    hc.sort();
    (out, imports, hint_order, tag_base, hc, tags)
}

fn train(plan: &WhirBlockPlan, instrs: &[Instr], rec: &Rec) {
    let Ok(mut st) = store().lock() else { return };
    let tuple = st.tuples;
    let view = FrontView::build(instrs, rec.front_i, &rec.named, true);
    let n = plan.num_groups();
    let tv = [
        n as i64,
        plan.root_start(n) as i64,
        plan.answer_start(n) as i64,
    ];
    let mut line = Vec::new();
    for (pi, p) in rec.groups.iter().enumerate() {
        if !classes().contains(&p.key) {
            continue;
        }
        let Some((var, ord)) = var_of(&rec.classes, rec.last_k, p.g) else {
            continue;
        };
        let g = p.g;
        let (norm, imports, hint_first, tag_first, hc, tags) =
            norm_part(instrs, rec, p, &rec.groups[..pi]);
        let span = p.a.1 - p.a.0;
        let at_adv = p.at1 - p.at0;
        let hint_off: Vec<(u32, i64)> = hint_first
            .iter()
            .map(|&(a, i)| (a, i as i64 - p.at0 as i64))
            .collect();
        let tag_off = tag_first.map_or(0, |t| t as i64 - p.tag0 as i64);
        let own = |x: u64| -> Option<u64> { (x >= p.a.0 && x < p.a.1).then(|| x - p.a.0) };
        let outputs: Option<Vec<(u64, u64)>> = p
            .outputs
            .iter()
            .map(|&(a, b)| Some((own(a)?, own(b)?)))
            .collect();
        let xs = [
            g as i64,
            plan.root_start(g) as i64,
            plan.answer_start(g) as i64,
            ord as i64,
        ];
        let syms: Vec<Sym> = imports.iter().map(|&a| view.name(instrs, a)).collect();
        let v = st.vars.entry(var.clone()).or_insert_with(|| {
            let mut own_reads = vec![0u64; span as usize];
            let mut imp_reads = vec![0u64; imports.len()];
            let mut er: HashMap<(char, u64), u64> = HashMap::new();
            let mut raw: HashMap<u64, u64> = HashMap::new();
            for ins in &norm {
                for a in ins.reads() {
                    let x = a.0;
                    match x >> 62 {
                        1 => own_reads[(x & LOW) as usize] += 1,
                        2 => imp_reads[(x & LOW) as usize] += 1,
                        3 => {
                            *er.entry((((x >> 40) & 0xff) as u8 as char, x & ((1 << 40) - 1)))
                                .or_default() += 1
                        }
                        _ => *raw.entry(x).or_default() += 1,
                    }
                }
            }
            Var {
                ref_g: g,
                ref_ord: ord,
                norm: norm.clone(),
                span,
                hints: hc.clone(),
                tags,
                at_adv,
                hint_off: hint_off.clone(),
                tag_off,
                outputs: outputs.clone().unwrap_or_default(),
                n_imports: imports.len(),
                points: vec![Vec::new(); imports.len()],
                models: Vec::new(),
                cvals: Vec::new(),
                cpos: norm
                    .iter()
                    .enumerate()
                    .filter(|(_, i)| matches!(i, Instr::Const { .. }))
                    .map(|(j, _)| j)
                    .collect(),
                cmodels: HashMap::new(),
                own_reads,
                imp_reads,
                earlier_reads: er.into_iter().collect(),
                raw_reads: raw.into_iter().collect(),
                seen: 0,
                bad: outputs
                    .is_none()
                    .then(|| "bus fractions outside the part".to_string()),
            }
        });
        v.seen += 1;
        line.push(format!("{var}@{g}"));
        if v.bad.is_some() {
            continue;
        }
        if span != v.span
            || hc != v.hints
            || tags != v.tags
            || at_adv != v.at_adv
            || hint_off != v.hint_off
            || tag_off != v.tag_off
            || imports.len() != v.n_imports
            || outputs.as_ref() != Some(&v.outputs)
        {
            v.bad = Some(format!(
                "shape differs at g{g} of tuple {tuple}: span {span}/{} hints {hc:?}/{:?} tags {tags}/{} \
                 at {at_adv}/{} imports {}/{}",
                v.span,
                v.hints,
                v.tags,
                v.at_adv,
                imports.len(),
                v.n_imports
            ));
            continue;
        }
        if norm.len() != v.norm.len() {
            v.bad = Some(format!("length {} vs {}", norm.len(), v.norm.len()));
            continue;
        }
        // The body against the reference: a Const differing in its first lane only is a moving
        // constant (fitted below); any other difference refuses the variant.
        let ref_g = v.ref_g;
        let r_ord = v.ref_ord;
        let mut other = 0usize;
        let mut shown: Vec<String> = Vec::new();
        for j in 0..norm.len() {
            if norm[j] == v.norm[j] {
                continue;
            }
            if let (
                Instr::Const {
                    out: o1,
                    value: v1,
                    mult: m1,
                },
                Instr::Const {
                    out: o2,
                    value: v2,
                    mult: m2,
                },
            ) = (&norm[j], &v.norm[j])
                && o1 == o2
                && m1 == m2
                && v1[1..] == v2[1..]
            {
                continue;
            }
            other += 1;
            if shown.len() < 3 {
                let short = |i: &Instr| format!("{i:?}").chars().take(220).collect::<String>();
                shown.push(format!(
                    "@{j} {} | ref {}",
                    short(&norm[j]),
                    short(&v.norm[j])
                ));
            }
        }
        if other != 0 {
            eprintln!(
                "A10 TRAIN {var} g{g} (ord {ord}) vs ref g{ref_g} (ord {r_ord}) tuple {tuple}: {other} differ: {}",
                shown.join(" ;; ")
            );
            v.bad = Some(format!(
                "{other} instructions differ from the reference at g{g} of tuple {tuple}"
            ));
            continue;
        }
        if v.points.len() == syms.len() {
            for (k, s) in syms.into_iter().enumerate() {
                v.points[k].push((s, xs, tv, tuple));
            }
        }
        let lanes: Vec<u64> = v
            .cpos
            .iter()
            .map(|&j| match &norm[j] {
                Instr::Const { value, .. } => canon(value[0]),
                _ => u64::MAX,
            })
            .collect();
        v.cvals.push((lanes, xs, tv, tuple));
    }
    st.tuples += 1;
    eprintln!("A10 TRAIN tuple {tuple}: groups {} | {}", n, line.join(" "));
    if st.tuples >= train_target() {
        let mut names: Vec<String> = st.vars.keys().cloned().collect();
        names.sort();
        let mut bytes = 0usize;
        for name in names {
            let v = st.vars.get_mut(&name).unwrap();
            v.models = v.points.iter().map(|p| fit(p)).collect();
            let unfit = v
                .models
                .iter()
                .filter(|m| matches!(m, Model::Unfit(_)))
                .count();
            if unfit != 0 && v.bad.is_none() {
                v.bad = Some(format!("{unfit} imports unfit"));
            }
            // Every Const whose first lane moves over the training parts: its value fitted.
            let mut cunfit = Vec::new();
            for (c, &j) in v.cpos.iter().enumerate() {
                let first = v.cvals.first().map(|p| p.0[c]);
                if v.cvals.iter().all(|p| Some(p.0[c]) == first) {
                    continue;
                }
                let pts: Vec<Pt> = v
                    .cvals
                    .iter()
                    .map(|p| {
                        (
                            Sym::Ix {
                                kind: "const".into(),
                                idx: p.0[c] as i64,
                            },
                            p.1,
                            p.2,
                            p.3,
                        )
                    })
                    .collect();
                let m = fit(&pts);
                if matches!(m, Model::Unfit(_)) {
                    if cunfit.len() < 3 {
                        cunfit.push(format!(
                            "@{j}: {:?}",
                            v.cvals
                                .iter()
                                .map(|p| (p.0[c], p.1))
                                .take(8)
                                .collect::<Vec<_>>()
                        ));
                    }
                } else {
                    v.cmodels.insert(j, m);
                }
            }
            if !cunfit.is_empty() && v.bad.is_none() {
                v.bad = Some(format!("constants unfit {}", cunfit.join(" ;; ")));
            }
            v.cvals.clear();
            let b = v.norm.len() * std::mem::size_of::<Instr>()
                + v.own_reads.len() * 8
                + v.norm
                    .iter()
                    .filter(|i| matches!(i, Instr::B3l(_) | Instr::B2l(_) | Instr::CapTable(_)))
                    .count()
                    * 256;
            bytes += b;
            eprintln!(
                "A10 STORE {name}: ref g{} | instrs {} span {} imports {} | moving constants {} {:?} | seen {} | ~{:.1} MiB | {} | models {:?}",
                v.ref_g,
                v.norm.len(),
                v.span,
                v.n_imports,
                v.cmodels.len(),
                v.cmodels.values().take(3).collect::<Vec<_>>(),
                v.seen,
                b as f64 / (1 << 20) as f64,
                v.bad.as_deref().unwrap_or("READY"),
                v.models
            );
        }
        // The training points are not needed once fitted.
        for v in st.vars.values_mut() {
            v.points.clear();
        }
        st.ready = true;
        eprintln!(
            "A10 STORE ready after {} tuples: {} variants, ~{:.1} MiB",
            st.tuples,
            st.vars.len(),
            bytes as f64 / (1 << 20) as f64
        );
    }
}
