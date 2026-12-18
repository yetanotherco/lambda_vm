//! Design B (128, round 3), the host side: every level-1 instruction column at a point, from a ROM
//! of bodies and a per-block schedule, against the unrolled program's columns (test only, box CPU).
//!
//! * `schedule_of`: today's leaf (Ladders, uniform literals) emitted with the census scopes on, cut
//!   at the innermost scope into segments; each segment becomes (body, context words). A body is the
//!   segment's column template: every prefix cell is a constant or `word + offset`, where the
//!   words are the segment's write base, its B3L / B2L row bases and one word per outside address
//!   it reads (release constants and address 0 are absolute, so they are part of the body).
//!   Consecutive segments of one body whose words are affine in the repeat index are one entry
//!   (body, count, base and stride per word). The ROM is keyed by the template's digest.
//! * Layout (the paged level 1): per chip, each entry's rows are cut by the binary digits of the
//!   body's rows (pieces of `2^d` rows) and of the count (blocks of `2^k` repeats); a page is one
//!   (piece, block), `2^(k+d)` rows, instance-major; pages are placed largest first, so every page
//!   is aligned. No padding inside a chip.
//! * Evaluator: per chip point `r`, each used body piece is evaluated once at the low `d`
//!   coordinates (its constant part and one sum per (word, column)); a page adds `eq(top, page)`
//!   times the piece, and `eq(top, page)·(base + stride·(q0 + index(mid)))` per word pair.
//!   Multiplicity columns are left out (the B1 witness-multiplicity change frees them).
//! * Check: equal to the MLE of the real program's rows placed by the same layout, at a random
//!   point per chip; four faults refused (a body cell, a repeat count, a page base, a context word).

// Test-only measurement tool: lint relaxations for its analysis code.
#![allow(
    dead_code,
    clippy::needless_range_loop,
    clippy::type_complexity,
    clippy::too_many_arguments,
    clippy::needless_lifetimes
)]

use std::collections::HashMap;
use std::sync::{Arc, Mutex, RwLock};
use std::time::Instant;

use rayon::prelude::*;

use super::builder::census_hook as hook;
use super::compiler::{self, NUM_CHIPS};
use super::instr::{Addr, B2lCv, B2lHalf, B3lBlock, B3lCv, Instr};
use crate::tables::types::{FE, FEE, GoldilocksField};
use math::field::traits::IsPrimeField;

const NONE: u32 = u32::MAX;
thread_local! {
    /// The last emitted plan's prepared-columns line (a report).
    static PREP: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
    /// The last emitted plan's table kinds (AIR names without an index suffix).
    static KINDS: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
    /// The last schedule_of's census notes (distinct texts).
    static LAST_NOTES: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
    /// The last emitted plan's prepared roots (per stack, in plan order).
    static PREP_ROOTS: std::cell::RefCell<Vec<Vec<u8>>> = const { std::cell::RefCell::new(Vec::new()) };
    /// The last emitted plan's prepared stacks (a report, [`prep_dump`]).
    static PREP_DUMP: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
    /// Shape fuzzer: keep the last emitted plan on this thread (`LAST_PLAN`) when set.
    static KEEP_PLAN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static LAST_PLAN: std::cell::RefCell<Option<super::whir_block::WhirBlockPlan>> =
        const { std::cell::RefCell::new(None) };
}
const W_LOCAL: u32 = 0;
const W_B3: u32 = 1;
const W_B2: u32 = 2;
const W_EXT0: u32 = 3;
const L0: u64 = 1 << 40;
const X0: u64 = 1 << 42;
const SPAN: u64 = 1 << 24;
/// Rule 1 (value slots): a `Const` row that is not a release constant carries its four value lanes
/// as words. In the relocated copies its lane `j` of slot `k` holds `VB + 4k + j` (copy a) and
/// `VB + 4k + j + VMOVE` (copy b), so its cells move by `VMOVE`.
const VB: u64 = 1 << 50;
const VMOVE: u64 = 16;
/// Rule 1 on (the default); the census turns it off to compare.
static VALUE_SLOTS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
fn value_slots() -> bool {
    VALUE_SLOTS.load(std::sync::atomic::Ordering::Relaxed)
}
/// `b` is repeat `q` of an affine word from `a` by `d`, in the integers and in the field.
fn aff(a: u64, b: u64, d: i64, q: i64) -> bool {
    (b as i64).wrapping_sub(a as i64) == d.wrapping_mul(q)
        && ((a < 1 << 62 && b < 1 << 62) || FE::from(b) == FE::from(a) + fe_i64(d) * fe_i64(q))
}
const CHIP_NAMES: [&str; NUM_CHIPS] = [
    "CONST", "BALU", "XALU", "SELECT", "BITDEC", "LANES", "HINT", "PUBLIC", "B3L", "MUX", "CAP",
    "CAP_READ", "B2L",
];

/// A gap's label: its scope's, then the sibling scope it follows (`^` at the start).
fn gap_label(parent: &'static str, prev: &'static str) -> &'static str {
    static NAMES: Mutex<Option<HashMap<(&'static str, &'static str), &'static str>>> =
        Mutex::new(None);
    let mut g = NAMES.lock().unwrap();
    let map = g.get_or_insert_with(HashMap::new);
    if let Some(&n) = map.get(&(parent, prev)) {
        return n;
    }
    let n: &'static str = Box::leak(format!("{parent}>{prev}").into_boxed_str());
    map.insert((parent, prev), n);
    n
}

/// An instruction kind histogram of `seg` (a diagnostic of new bodies).
fn kinds(seg: &[Instr]) -> String {
    let mut h: std::collections::BTreeMap<&'static str, usize> = Default::default();
    for i in seg {
        let k = match i {
            Instr::Const { .. } => "const",
            Instr::BaseAlu { .. } => "balu",
            Instr::ExtAlu { .. } => "xalu",
            Instr::Select { .. } => "sel",
            Instr::Mux { .. } => "mux",
            Instr::CapTable(_) => "cap",
            Instr::CapRead { .. } => "capr",
            Instr::BitDec { .. } => "bitdec",
            Instr::Hint { .. } => "hint",
            Instr::Pack { .. } => "pack",
            Instr::Unpack { .. } => "unpack",
            Instr::B3l(_) => "b3l",
            Instr::B2l(_) => "b2l",
            Instr::Public { .. } => "pub",
        };
        *h.entry(k).or_default() += 1;
    }
    h.iter()
        .map(|(k, n)| format!("{k}{n}"))
        .collect::<Vec<_>>()
        .join(",")
}

fn canon(x: &FE) -> u64 {
    GoldilocksField::canonical(x.value())
}

/// One body of the ROM: per chip, its rows' template (row-major), a constant per cell and the word
/// the cell adds (`NONE` for a constant cell).
pub(crate) struct Body {
    rows: [u32; NUM_CHIPS],
    width: [usize; NUM_CHIPS],
    cst: [Vec<FE>; NUM_CHIPS],
    word: [Vec<u32>; NUM_CHIPS],
    n_words: u32,
    /// The first value-slot word (rule 1); `n_words` when the body has none.
    val0: u32,
    pub(crate) n_instrs: u32,
    pub(crate) label: &'static str,
}

impl Body {
    pub(crate) fn cells(&self) -> usize {
        self.cst.iter().map(|c| c.len()).sum()
    }

    /// A body's size line (a census report): instructions, words, value slots, rows per chip.
    pub(crate) fn describe(&self) -> String {
        format!(
            "#{} words {} (values from {}) rows {:?}",
            self.n_instrs, self.n_words, self.val0, self.rows
        )
    }
}

/// One schedule entry: `count` repeats of `body`, word `w` of repeat `q` = `base[w] + q·stride[w]`.
#[derive(Clone)]
pub(crate) struct Entry {
    body: u128,
    first_seg: usize,
    count: u32,
    /// Repeat `q` is segment `first_seg + q·seg_stride`.
    seg_stride: u32,
    base: Vec<u64>,
    stride: Vec<i64>,
}

pub(crate) struct Schedule {
    entries: Vec<Entry>,
    /// Rows per chip (the program's).
    rows: [usize; NUM_CHIPS],
    /// Per segment: its body and its first row per chip (for the reference only).
    pub(crate) seg_body: Vec<u128>,
}

pub(crate) type Rom = Mutex<HashMap<u128, Option<Arc<Body>>>>;

/// Key-completeness audit (test builds, `DBH_KEY_AUDIT=1`): for every scope that states a census
/// note (a table term's shape, a shift claim's, a weight column's fill), the scope's composite key
/// (its leaves' bodies in order), aggregated per (label, note) over every statement scheduled in
/// the process. A (label, note) with one composite key everywhere is a scope whose bodies the
/// note alone determines; several mean the note lacks a field.
#[cfg(test)]
pub(crate) mod key_audit {
    use std::collections::HashMap;
    use std::sync::Mutex;

    thread_local! {
        /// The last emission's notes by scope node (node 0 = the root, then one node per enter
        /// mark in order), taken by the next [`record`].
        static NODE_NOTES: std::cell::RefCell<Option<Vec<Option<String>>>> =
            const { std::cell::RefCell::new(None) };
    }

    pub(crate) fn on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("DBH_KEY_AUDIT").is_ok_and(|v| v == "1"))
    }

    /// Per composite key: (instances, the first instance's leaves as (label, body)).
    type Variants = HashMap<u128, (u64, Vec<(&'static str, u128)>)>;
    #[allow(clippy::type_complexity)]
    static AUDIT: Mutex<Option<HashMap<(&'static str, String), Variants>>> = Mutex::new(None);

    /// Ties each census note of the last emission to the innermost scope open when it was stated.
    pub(crate) fn set_node_notes(marks: &[(usize, &'static str, bool)]) {
        let notes = super::hook::NOTE_SCOPES.with(|m| std::mem::take(&mut *m.borrow_mut()));
        if !on() {
            return;
        }
        let enters = marks.iter().filter(|m| m.2).count();
        let mut by_node: Vec<Option<String>> = vec![None; enters + 1];
        let mut put = |node: usize, text: &str| {
            let slot = &mut by_node[node];
            *slot = Some(match slot.take() {
                Some(t) => format!("{t} ; {text}"),
                None => text.to_string(),
            });
        };
        let mut stack = vec![0usize];
        let mut next_id = 1usize;
        let mut k = 0usize;
        for (i, &(_, _, enter)) in marks.iter().enumerate() {
            while k < notes.len() && notes[k].0 == i {
                put(*stack.last().unwrap(), &notes[k].1);
                k += 1;
            }
            if enter {
                stack.push(next_id);
                next_id += 1;
            } else if stack.len() > 1 {
                stack.pop();
            }
        }
        while k < notes.len() {
            put(*stack.last().unwrap(), &notes[k].1);
            k += 1;
        }
        NODE_NOTES.with(|n| *n.borrow_mut() = Some(by_node));
    }

    /// Records the noted scopes of one scheduled program (`labels` and `keyed` per node, `per`
    /// the leaves' bodies).
    pub(crate) fn record(
        labels: &[&'static str],
        keyed: &[(usize, usize, u128)],
        per: &[(u128, Vec<u64>)],
        rom: &super::Rom,
    ) {
        let Some(notes) = NODE_NOTES.with(|n| n.borrow_mut().take()) else {
            return;
        };
        if notes.len() != labels.len() || notes.len() != keyed.len() {
            return;
        }
        let mut local: HashMap<(&'static str, String), HashMap<u128, (u64, usize, usize)>> =
            HashMap::new();
        for (id, note) in notes.iter().enumerate().skip(1) {
            let Some(note) = note else { continue };
            let (a, b, h) = keyed[id];
            local
                .entry((labels[id], note.clone()))
                .or_default()
                .entry(h)
                .or_insert((0, a, b))
                .0 += 1;
        }
        let r = rom.lock().unwrap();
        let mut g = AUDIT.lock().unwrap();
        let g = g.get_or_insert_with(HashMap::new);
        for (k, vs) in local {
            let gv = g.entry(k).or_default();
            for (h, (n, a, b)) in vs {
                gv.entry(h)
                    .or_insert_with(|| {
                        (
                            0,
                            per[a..b]
                                .iter()
                                .map(|p| {
                                    (
                                        r.get(&p.0)
                                            .and_then(|x| x.as_ref())
                                            .map_or("?", |x| x.label),
                                        p.0,
                                    )
                                })
                                .collect(),
                        )
                    })
                    .0 += n;
            }
        }
    }

    /// Prints the audit: per label, the (label, note) keys with one composite key and with several;
    /// then each key with several, its variants and where the first two first differ.
    pub(crate) fn report() {
        let g = AUDIT.lock().unwrap();
        let Some(g) = g.as_ref() else {
            println!("DBH KEY AUDIT: nothing recorded (DBH_KEY_AUDIT=1 not set?)");
            return;
        };
        let mut per_label: std::collections::BTreeMap<&str, (usize, usize)> = Default::default();
        for ((l, _), v) in g {
            let e = per_label.entry(l).or_default();
            if v.len() == 1 {
                e.0 += 1;
            } else {
                e.1 += 1;
            }
        }
        let bad: usize = per_label.values().map(|x| x.1).sum();
        println!(
            "DBH KEY AUDIT: {} (label, note) keys, {} with one body, {bad} with several | per label (one, several): {:?}",
            g.len(),
            g.len() - bad,
            per_label
        );
        let mut keys: Vec<_> = g.iter().filter(|(_, v)| v.len() > 1).collect();
        keys.sort_by(|a, b| (a.0.0, &a.0.1).cmp(&(b.0.0, &b.0.1)));
        for ((label, note), vs) in keys {
            let mut vv: Vec<_> = vs.values().collect();
            vv.sort_by_key(|v| std::cmp::Reverse(v.0));
            let (a, b) = (&vv[0].1, &vv[1].1);
            let first_diff = a
                .iter()
                .zip(b.iter())
                .position(|(x, y)| x.1 != y.1)
                .unwrap_or(a.len().min(b.len()));
            let at = |v: &Vec<(&'static str, u128)>| -> &'static str {
                v.get(first_diff).map_or("(end)", |x| x.0)
            };
            println!(
                "DBH KEY SEVERAL {label} <{note}>: {} variants, instances {:?} | leaves {:?} | first difference at leaf {first_diff}: {} vs {}",
                vv.len(),
                vv.iter().map(|v| v.0).take(8).collect::<Vec<_>>(),
                vv.iter().map(|v| v.1.len()).take(8).collect::<Vec<_>>(),
                at(a),
                at(b)
            );
        }
    }
}

/// Scopes larger than this are always cut (never one body).
const NODE_CAP: usize = 2_000_000;

/// The multiplicity columns per chip (the columns the B1 change takes out of the digest).
pub(crate) fn mult_mask() -> [Vec<bool>; NUM_CHIPS] {
    let g = compiler::emit_rows(&[], 0, 0).take_groups();
    let arr = g.as_array();
    let mut mask: [Vec<bool>; NUM_CHIPS] = arr.map(|c| vec![false; c.width]);
    for (_, grp, cols) in super::validator::mult_columns(&g) {
        let c = arr
            .iter()
            .position(|x| std::ptr::eq(*x, grp))
            .expect("a chip");
        for col in cols {
            mask[c][col] = true;
        }
    }
    mask
}

fn for_each_addr(instr: &mut Instr, f: &mut impl FnMut(&mut Addr)) {
    match instr {
        Instr::Const { out, .. } | Instr::Hint { out, .. } => f(out),
        Instr::BaseAlu { out, a, b, c, .. } | Instr::ExtAlu { out, a, b, c, .. } => {
            f(out);
            f(a);
            f(b);
            f(c);
        }
        Instr::Select {
            bit,
            out_l,
            out_r,
            in_l,
            in_r,
            ..
        } => {
            f(bit);
            f(out_l);
            f(out_r);
            f(in_l);
            f(in_r);
        }
        Instr::Mux {
            bit,
            out,
            in_l,
            in_r,
            ..
        } => {
            f(bit);
            f(out);
            f(in_l);
            f(in_r);
        }
        Instr::CapTable(t) => {
            t.nodes.iter_mut().for_each(&mut *f);
            f(&mut t.handle);
        }
        Instr::CapRead {
            handle, index, out, ..
        } => {
            f(handle);
            f(index);
            f(out);
        }
        Instr::BitDec {
            input,
            bits,
            halves,
        } => {
            f(input);
            bits.iter_mut().for_each(|(a, _)| f(a));
            if let Some(h) = halves {
                h.iter_mut().for_each(|(a, _)| f(a));
            }
        }
        Instr::Pack { lanes, out, .. } => {
            lanes.iter_mut().for_each(&mut *f);
            f(out);
        }
        Instr::Unpack { input, outs, .. } => {
            f(input);
            outs.iter_mut().for_each(&mut *f);
        }
        Instr::B3l(k) => {
            if let B3lCv::Words(w) = &mut k.cv {
                w.iter_mut().for_each(&mut *f);
            }
            match &mut k.block {
                B3lBlock::Lanes(w) => w.iter_mut().for_each(&mut *f),
                B3lBlock::Felts(w) => w.iter_mut().for_each(&mut *f),
            }
            k.outs.iter_mut().for_each(&mut *f);
            if let Some(rev) = &mut k.rev {
                rev.outs.iter_mut().for_each(&mut *f);
            }
        }
        Instr::B2l(k) => {
            if let B2lCv::Words(w) = &mut k.cv {
                w.iter_mut().for_each(&mut *f);
            }
            for half in &mut k.halves {
                match half {
                    B2lHalf::Lanes(w) => w.iter_mut().for_each(&mut *f),
                    B2lHalf::Felts(w) => w.iter_mut().for_each(&mut *f),
                }
            }
            // The data-counter mode's counter word is a read like any other.
            if let Some(c) = &mut k.ctr {
                f(c);
            }
            k.outs.iter_mut().for_each(&mut *f);
            if let Some((a, _)) = &mut k.tail {
                f(a);
            }
            if let Some(rev) = &mut k.rev {
                rev.outs.iter_mut().for_each(&mut *f);
            }
        }
        Instr::Public { addr, .. } => f(addr),
    }
}

/// [`for_each_addr`] with an operand group per address: each scalar operand a group of its own,
/// each vector operand (a lane list, an output list, a bit list) one group.
fn for_each_addr_grouped(instr: &mut Instr, f: &mut impl FnMut(&mut Addr, u32)) {
    let mut g = 0u32;
    let mut one = |x: &mut Addr, f: &mut dyn FnMut(&mut Addr, u32), g: &mut u32| {
        f(x, *g);
        *g += 1;
    };
    match instr {
        Instr::Const { out, .. } | Instr::Hint { out, .. } => one(out, f, &mut g),
        Instr::BaseAlu { out, a, b, c, .. } | Instr::ExtAlu { out, a, b, c, .. } => {
            for x in [out, a, b, c] {
                one(x, f, &mut g);
            }
        }
        Instr::Select {
            bit,
            out_l,
            out_r,
            in_l,
            in_r,
            ..
        } => {
            for x in [bit, out_l, out_r, in_l, in_r] {
                one(x, f, &mut g);
            }
        }
        Instr::Mux {
            bit,
            out,
            in_l,
            in_r,
            ..
        } => {
            for x in [bit, out, in_l, in_r] {
                one(x, f, &mut g);
            }
        }
        Instr::CapTable(t) => {
            t.nodes.iter_mut().for_each(|x| f(x, 0));
            f(&mut t.handle, 1);
        }
        Instr::CapRead {
            handle, index, out, ..
        } => {
            for x in [handle, index, out] {
                one(x, f, &mut g);
            }
        }
        Instr::BitDec {
            input,
            bits,
            halves,
        } => {
            f(input, 0);
            bits.iter_mut().for_each(|(a, _)| f(a, 1));
            if let Some(h) = halves {
                h.iter_mut().for_each(|(a, _)| f(a, 2));
            }
        }
        Instr::Pack { lanes, out, .. } => {
            lanes.iter_mut().for_each(|x| f(x, 0));
            f(out, 1);
        }
        Instr::Unpack { input, outs, .. } => {
            f(input, 0);
            outs.iter_mut().for_each(|x| f(x, 1));
        }
        Instr::B3l(k) => {
            if let B3lCv::Words(w) = &mut k.cv {
                w.iter_mut().for_each(|x| f(x, 0));
            }
            match &mut k.block {
                B3lBlock::Lanes(w) => w.iter_mut().for_each(|x| f(x, 1)),
                B3lBlock::Felts(w) => w.iter_mut().for_each(|x| f(x, 1)),
            }
            k.outs.iter_mut().for_each(|x| f(x, 2));
            if let Some(rev) = &mut k.rev {
                rev.outs.iter_mut().for_each(|x| f(x, 3));
            }
        }
        Instr::B2l(k) => {
            if let B2lCv::Words(w) = &mut k.cv {
                w.iter_mut().for_each(|x| f(x, 0));
            }
            for (i, half) in k.halves.iter_mut().enumerate() {
                let gi = 1 + i as u32;
                match half {
                    B2lHalf::Lanes(w) => w.iter_mut().for_each(|x| f(x, gi)),
                    B2lHalf::Felts(w) => w.iter_mut().for_each(|x| f(x, gi)),
                }
            }
            if let Some(c) = &mut k.ctr {
                f(c, 13);
            }
            k.outs.iter_mut().for_each(|x| f(x, 10));
            if let Some((a, _)) = &mut k.tail {
                f(a, 11);
            }
            if let Some(rev) = &mut k.rev {
                rev.outs.iter_mut().for_each(|x| f(x, 12));
            }
        }
        Instr::Public { addr, .. } => f(addr, 0),
    }
}

/// Rule (a): a contiguous outside run is one word only inside one vector operand of one
/// instruction (`DBH_MERGE=any` restores the old rule: any outside address one past one the
/// segment already read).
fn merge_any() -> bool {
    static M: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *M.get_or_init(|| std::env::var("DBH_MERGE").is_ok_and(|v| v == "any"))
}

struct H2(
    std::collections::hash_map::DefaultHasher,
    std::collections::hash_map::DefaultHasher,
);
impl H2 {
    fn new() -> Self {
        use std::hash::Hash;
        let mut b = std::collections::hash_map::DefaultHasher::new();
        0xd5b0u64.hash(&mut b);
        Self(std::collections::hash_map::DefaultHasher::new(), b)
    }
    fn u(&mut self, v: u64) {
        use std::hash::Hasher;
        self.0.write_u64(v);
        self.1.write_u64(v);
    }
    fn fin(&self) -> u128 {
        use std::hash::Hasher;
        ((self.0.finish() as u128) << 64) | self.1.finish() as u128
    }
}

/// Relocates `seg`'s addresses: own writes to `L0 + dl + (a − a_lo)`, absolute ones kept, the rest
/// to `X0 + dx + slot·SPAN + offset`: an outside address one past an outside address the segment
/// already read joins that address's slot at the next offset (a contiguous run read is one word);
/// any other opens a slot whose word is the address. Slots by first appearance, recorded in `ext`
/// on the first call; the offsets are part of the body.
#[allow(clippy::too_many_arguments)]
/// Keys of the Pack lanes' outside reads in [`relocate`]'s slots (above every address).
const LANE_KEYS: u64 = u64::MAX;

/// Every Pack lane its own word at every read ([`relocate`]); `DBH_LANE_SHARED=1` keeps
/// today's rule (a lane shares the word of a cell read before it; the zero cell and release
/// constants absolute), the A/B arm.
fn lane_words() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("DBH_LANE_SHARED").is_ok_and(|v| v == "1"))
}

fn relocate(
    seg: &[Instr],
    wr: &[u64],
    a_lo: u64,
    absolute: &[bool],
    slots: &mut HashMap<u64, (u64, u64), impl std::hash::BuildHasher>,
    ext: &mut Vec<u64>,
    dl: u64,
    dx: u64,
) -> Vec<Instr> {
    let mut out = seg.to_vec();
    let any = merge_any();
    // A Pack lane read from outside the body is a word at every read: one word a lane, never
    // joined into a run and never shared with another lane that reads the same cell (the zero
    // cell or a release constant included), so a body is the same whichever of its lanes happen
    // to read one cell (a BLAKE3 block's absorbed lanes depend on the data). Each lane's key in
    // `slots` is its ordinal below `LANE_KEYS`, so both passes of [`derive`] give it the same word.
    let mut lanes = 0u64;
    for ins in &mut out {
        // A pack's lanes never join a run: each lane is a word of its own, so a body does not
        // follow where its producers happened to allocate (the BLAKE2b blocks' stream lanes).
        let lone = matches!(*ins, Instr::Pack { .. });
        // Per operand group of this instruction: the previous address it held.
        let mut prev: [u64; 16] = [u64::MAX; 16];
        for_each_addr_grouped(ins, &mut |x: &mut Addr, g: u32| {
            let a = x.0;
            let gi = (g as usize).min(15);
            let before = std::mem::replace(&mut prev[gi], a);
            x.0 = if wr.binary_search(&a).is_ok() {
                L0 + dl + (a - a_lo)
            } else if lone && lane_words() {
                let key = LANE_KEYS - lanes;
                lanes += 1;
                let (k, off) = *slots.entry(key).or_insert_with(|| {
                    ext.push(a);
                    ((ext.len() - 1) as u64, 0)
                });
                assert!(k < (1 << 18), "outside slots");
                X0 + dx + k * SPAN + off
            } else if a == 0 || absolute.get(a as usize).copied().unwrap_or(false) {
                a
            } else {
                let (k, off) = match slots.get(&a) {
                    Some(&ko) => ko,
                    None => {
                        let joinable = |p: u64| !lone && (any || before == p);
                        let ko = match a
                            .checked_sub(1)
                            .filter(|&p| joinable(p))
                            .and_then(|p| slots.get(&p))
                        {
                            Some(&(k, o)) if o + 1 < SPAN => (k, o + 1),
                            _ => {
                                ext.push(a);
                                ((ext.len() - 1) as u64, 0)
                            }
                        };
                        slots.insert(a, ko);
                        ko
                    }
                };
                assert!(k < (1 << 18), "outside slots");
                X0 + dx + k * SPAN + off
            };
        });
    }
    out
}

/// A segment's body template, digest and words.
#[allow(clippy::too_many_arguments)]
fn derive(
    seg: &[Instr],
    b3: usize,
    b2: usize,
    absolute: &[bool],
    mask: &[Vec<bool>; NUM_CHIPS],
    label: &'static str,
) -> (u128, Vec<u64>, Body) {
    let mut wr: Vec<u64> = Vec::new();
    let mut tmp = Vec::new();
    for ins in seg {
        tmp.clear();
        ins.writes_into(&mut tmp);
        wr.extend(tmp.iter().map(|a| a.0));
    }
    wr.sort_unstable();
    wr.dedup();
    let a_lo = wr.first().copied().unwrap_or(0);
    let mut ext_map = HashMap::new();
    let mut ext = Vec::new();
    let mut na = relocate(seg, &wr, a_lo, absolute, &mut ext_map, &mut ext, 0, 0);
    let mut nb = relocate(seg, &wr, a_lo, absolute, &mut ext_map, &mut ext, 1, 2);
    // Rule 1: the value lanes of a constant row that is not a release constant are words.
    let mut vals: Vec<u64> = Vec::new();
    if value_slots() {
        let mut k = 0u64;
        for ((ins, a), b) in seg.iter().zip(&mut na).zip(&mut nb) {
            if let (
                Instr::Const { out, value, .. },
                Instr::Const { value: va, .. },
                Instr::Const { value: vb, .. },
            ) = (ins, a, b)
            {
                if out.0 == 0 || absolute.get(out.0 as usize).copied().unwrap_or(false) {
                    continue;
                }
                for j in 0..4 {
                    vals.push(canon(&value[j]));
                    va[j] = FE::from(VB + 4 * k + j as u64);
                    vb[j] = FE::from(VB + 4 * k + j as u64 + VMOVE);
                }
                k += 1;
            }
        }
    }
    let w_val0 = W_EXT0 + ext.len() as u32;
    let ga = compiler::emit_rows(&na, 0, 0).take_groups();
    let gb = compiler::emit_rows(&nb, 4, 8).take_groups();
    let (aa, ab) = (ga.as_array(), gb.as_array());
    let mut h = H2::new();
    let mut rows = [0u32; NUM_CHIPS];
    let mut width = [0usize; NUM_CHIPS];
    let mut cst: [Vec<FE>; NUM_CHIPS] = Default::default();
    let mut word: [Vec<u32>; NUM_CHIPS] = Default::default();
    for c in 0..NUM_CHIPS {
        let w = aa[c].width;
        let r = aa[c].real_rows;
        rows[c] = r as u32;
        width[c] = w;
        h.u(r as u64);
        let mut cs = Vec::with_capacity(r * w);
        let mut ws = Vec::with_capacity(r * w);
        for i in 0..r * w {
            let col = i % w;
            if mask[c][col] {
                cs.push(FE::zero());
                ws.push(NONE);
                h.u(0);
                h.u(NONE as u64);
                continue;
            }
            let va = canon(&aa[c].data[i]);
            let vb = canon(&ab[c].data[i]);
            let (v, wd) = match vb.wrapping_sub(va) {
                0 => (va, NONE),
                1 => (va - L0, W_LOCAL),
                2 => ((va - X0) % SPAN, W_EXT0 + ((va - X0) / SPAN) as u32),
                4 => (va, W_B3),
                8 => (va, W_B2),
                VMOVE => (0, w_val0 + (va - VB) as u32),
                d => panic!("{label}: chip {c} col {col}: a cell moved by {d}, not a word"),
            };
            h.u(v);
            h.u(wd as u64);
            cs.push(FE::from(v));
            ws.push(wd);
        }
        cst[c] = cs;
        word[c] = ws;
    }
    let mut words = vec![a_lo, b3 as u64, b2 as u64];
    words.extend_from_slice(&ext);
    words.extend_from_slice(&vals);
    let body = Body {
        rows,
        width,
        cst,
        word,
        n_words: words.len() as u32,
        val0: w_val0,
        n_instrs: seg.len() as u32,
        label,
    };
    (h.fin(), words, body)
}

pub(crate) struct Derived {
    pub(crate) sched: Schedule,
    pub(crate) instrs: Vec<Instr>,
    pub(crate) plan_s: f64,
    pub(crate) emit_s: f64,
    pub(crate) tpl_s: f64,
    pub(crate) segs: usize,
    pub(crate) words_total: u64,
    pub(crate) new_bodies: usize,
    pub(crate) new_instrs: u64,
    /// New bodies per scope label: (label, bodies, instructions), largest first.
    pub(crate) new_by: Vec<(&'static str, usize, u64)>,
    /// The largest new bodies: label, instructions, kinds.
    pub(crate) new_detail: Vec<String>,
    /// Every body this block added to the ROM (its digest).
    pub(crate) new_ids: Vec<u128>,
}

#[cfg(test)]
/// Emits today's leaf of `statement` (production finish, multiplicities filled) with the census
/// scopes on.
fn emit(
    elf: &[u8],
    statement: &crate::block_whir::OwnedBlockStatement,
) -> Result<(Vec<Instr>, Vec<(usize, &'static str, bool)>, f64, f64), String> {
    use crate::block_whir::BlockFormat;
    let format = BlockFormat::DEFAULT;
    let presets = super::whir_block::verifier_presets(format);
    let opts = presets.base_options.clone();
    let t = Instant::now();
    let plan = super::levels::level_plan_with(
        elf.into(),
        &opts,
        &format,
        statement.view(),
        super::whir_block::PreparedRootsFrom::Commit,
        None,
        false,
    )?;
    let plan_s = t.elapsed().as_secs_f64();
    PREP_DUMP.with(|d| *d.borrow_mut() = prep_dump(&plan, statement, None));
    // The base proof's prepared (fixed) columns: what binding their roots costs the host.
    let split = super::whir_block::take_plan_split().unwrap_or_default();
    let names = plan.table_names();
    KINDS.with(|k| {
        let mut v: Vec<String> = names
            .iter()
            .map(|n| n.split('[').next().unwrap_or(n).to_string())
            .collect();
        v.sort();
        v.dedup();
        *k.borrow_mut() = v;
    });
    let (mut stacks, mut dec, mut pages, mut cells, mut dec_cells) =
        (0usize, 0usize, 0usize, 0u64, 0u64);
    let mut heights: HashMap<(String, usize, usize), usize> = HashMap::new();
    PREP_ROOTS.with(|r| {
        *r.borrow_mut() = plan
            .prepared()
            .iter()
            .flat_map(|p| p.roots.iter().map(|c| c.to_vec()))
            .collect()
    });
    for p in plan.prepared() {
        stacks += 1;
        for (i, &(_, air, prefix)) in p.tables.iter().enumerate() {
            let c = (1u64 << p.vars[i]) * prefix as u64;
            cells += c;
            let name = names.get(air).cloned().unwrap_or_default();
            if name.contains("DECODE") {
                dec += 1;
                dec_cells += c;
            } else {
                pages += 1;
            }
            *heights.entry((name, p.vars[i], prefix)).or_default() += 1;
        }
    }
    let mut hv: Vec<_> = heights.into_iter().collect();
    hv.sort();
    PREP.with(|x| {
        *x.borrow_mut() = format!(
            "base fixed columns {:.3}s (plan {plan_s:.3}s) | prepared stacks {stacks}, decode tables {dec} \
             ({dec_cells} cells), page tables {pages}, prepared cells {cells} | (air, vars, cols) x n: {}",
            split[2],
            hv.iter()
                .map(|((n, v, c), k)| format!("{n}/{v}/{c}x{k}"))
                .collect::<Vec<_>>()
                .join(" ")
        )
    });
    let t = Instant::now();
    let mut b = plan.closed_block_builder();
    if !b.uniform_literals() {
        return Err("today's leaf without the uniform literals".into());
    }
    hook::ON.with(|o| o.set(true));
    hook::N.with(|n| n.set(0));
    hook::MARKS.with(|m| m.borrow_mut().clear());
    hook::NOTES.with(|m| m.borrow_mut().clear());
    hook::NOTE_SCOPES.with(|m| m.borrow_mut().clear());
    let r = plan.emit_closed_block_parts(&mut b, |_, _| Ok(()));
    hook::ON.with(|o| o.set(false));
    r?;
    let counted = hook::N.with(|n| n.get());
    let marks = hook::MARKS.with(|m| std::mem::take(&mut *m.borrow_mut()));
    key_audit::set_node_notes(&marks);
    if counted != b.emitted() || b.instrs().len() != b.emitted() {
        return Err("census count differs from the emitted program".into());
    }
    // Production finish (the readers' one-output pass as the prover runs it), then the
    // multiplicity backfill exactly as `compiler::compile` does it.
    let source = b.finish();
    let mut instrs = source.instrs;
    let mut counts = source.read_counts;
    let mut written = vec![false; counts.len()];
    {
        let mut take = |addr: Addr| -> u64 {
            let slot = &mut written[addr.0 as usize];
            assert!(!*slot, "address {} written twice", addr.0);
            *slot = true;
            core::mem::take(&mut counts[addr.0 as usize])
        };
        for ins in &mut instrs {
            compiler::backfill(ins, &mut take);
        }
    }
    let emit_s = t.elapsed().as_secs_f64();
    if KEEP_PLAN.with(std::cell::Cell::get) {
        LAST_PLAN.with(|p| *p.borrow_mut() = Some(plan));
    }
    Ok((instrs, marks, plan_s, emit_s))
}

#[cfg(test)]
/// `schedule_of`: the schedule (and the ROM bodies it uses, added to `rom`) of `statement`.
pub(crate) fn schedule_of(
    elf: &[u8],
    statement: &crate::block_whir::OwnedBlockStatement,
    rom: &Rom,
    mask: &[Vec<bool>; NUM_CHIPS],
    hier: bool,
) -> Result<Derived, String> {
    let (instrs, marks, plan_s, emit_s) = emit(elf, statement)?;
    let notes = hook::NOTES.with(|m| std::mem::take(&mut *m.borrow_mut()));
    LAST_NOTES.with(|l| {
        let mut v: Vec<String> = notes.iter().map(|n| n.1.clone()).collect();
        v.sort();
        v.dedup();
        *l.borrow_mut() = v;
    });
    let release_pos = release_mark(&marks)?;
    schedule_of_program_notes(
        instrs,
        &marks,
        release_pos,
        (plan_s, emit_s),
        rom,
        mask,
        hier,
        &notes,
    )
}

#[cfg(test)]
/// Design B release key, two cards: the schedules of a statement's range leaves under the leaf map
/// `map` (the two-card verifier's plan, `cluster_levels::cluster_plan_from`; each leaf in emission
/// order with its census scopes, as `cluster_levels::paged_leaf_digest` pages it), their bodies
/// added to `rom`, the plan's prepared roots in `PREP_ROOTS`, and a dump of its prepared stacks.
pub(crate) fn schedule_range_leaves(
    elf: &[u8],
    statement: &crate::block_whir::OwnedBlockStatement,
    map: &super::cluster_levels::LeafMap,
    rom: &Rom,
    mask: &[Vec<bool>; NUM_CHIPS],
) -> Result<(Vec<Derived>, String), String> {
    use crate::block_whir::BlockFormat;
    let format = BlockFormat::DEFAULT;
    let opts = super::proof::block_base_options_under(&format.zf);
    let plan = super::cluster_levels::cluster_plan_from(
        elf.into(),
        &opts,
        &format,
        statement.view(),
        super::whir_block::PreparedRootsFrom::Commit,
        Some(map),
    )?;
    let roots: Vec<Vec<u8>> = plan
        .prepared()
        .iter()
        .flat_map(|p| p.roots.iter().map(|c| c.to_vec()))
        .collect();
    let dump = prep_dump(&plan, statement, Some(map.as_bytes()));
    PREP_DUMP.with(|d| *d.borrow_mut() = dump.clone());
    let mut out = Vec::new();
    for leaf in 0..map.num_leaves() {
        let (program, census) = super::cluster_levels::range_leaf_census(&plan, leaf)?;
        let release_pos = release_mark(&census)?;
        hook::NOTES.with(|m| m.borrow_mut().clear());
        hook::NOTE_SCOPES.with(|m| m.borrow_mut().clear());
        out.push(schedule_of_program_notes(
            program.instrs,
            &census,
            release_pos,
            (0.0, 0.0),
            rom,
            mask,
            true,
            &[],
        )?);
    }
    PREP_ROOTS.with(|r| *r.borrow_mut() = roots);
    Ok((out, dump))
}

#[cfg(test)]
/// A plan's prepared stacks: per stack its group (and leaf, under a map), its tables (name / vars
/// / prefix) and its roots' first bytes; then the statement's group count and the map.
pub(crate) fn prep_dump(
    plan: &super::whir_block::WhirBlockPlan,
    statement: &crate::block_whir::OwnedBlockStatement,
    map: Option<&[u8]>,
) -> String {
    let names = plan.table_names();
    let stacks: Vec<String> = plan
        .prepared()
        .iter()
        .map(|p| {
            let tabs: Vec<String> = p
                .tables
                .iter()
                .zip(&p.vars)
                .map(|(&(_, air, prefix), v)| {
                    format!(
                        "{}/{v}/{prefix}",
                        names.get(air).map_or("?", |n| n.as_str())
                    )
                })
                .collect();
            let roots: Vec<String> = p
                .roots
                .iter()
                .map(|c| c.iter().take(6).map(|b| format!("{b:02x}")).collect())
                .collect();
            format!(
                "g{}{} [{}] roots {}",
                p.group,
                map.map_or(String::new(), |m| format!("@L{}", m[p.group])),
                tabs.join(" "),
                roots.join(",")
            )
        })
        .collect();
    let leaves: String = map.map_or("-".into(), |m| {
        let mut v = vec![0usize; m.iter().map(|&x| x as usize + 1).max().unwrap_or(0)];
        for &x in m {
            v[x as usize] += 1;
        }
        format!("{v:?}")
    });
    let groups: Vec<String> = statement
        .groups
        .iter()
        .enumerate()
        .map(|(g, tabs)| {
            let t: Vec<String> = tabs
                .iter()
                .map(|&i| {
                    format!(
                        "{}/{}",
                        names.get(i as usize).map_or("?", |n| n.as_str()),
                        statement
                            .table_num_vars
                            .get(i as usize)
                            .copied()
                            .unwrap_or(255)
                    )
                })
                .collect();
            format!(
                "g{g}{}[{}]",
                map.map_or(String::new(), |m| format!("@L{}", m[g])),
                t.join(" ")
            )
        })
        .collect();
    format!(
        "groups {} map leaves {leaves} split {:?} | stacks {}: {} || GROUPS {}",
        statement.groups.len(),
        statement.split,
        stacks.len(),
        stacks.join(" | "),
        groups.join(" ")
    )
}

#[cfg(test)]
/// The last schedule's census notes (distinct texts), for a census that collects the shapes a
/// release grid emits.
pub(crate) fn last_notes() -> Vec<String> {
    LAST_NOTES.with(|l| l.borrow().clone())
}

fn release_mark(marks: &[(usize, &'static str, bool)]) -> Result<usize, String> {
    Ok(marks
        .iter()
        .find(|m| m.1 == "release_end")
        .map(|m| m.0)
        .ok_or("no release mark")?)
}

/// [`schedule_of`] over an emitted level-1 stream and its census marks (the paged prover).
#[allow(clippy::too_many_arguments)]
pub(crate) fn schedule_from(
    instrs: Vec<Instr>,
    marks: Vec<(usize, &'static str, bool)>,
    plan_s: f64,
    emit_s: f64,
    rom: &Rom,
    mask: &[Vec<bool>; NUM_CHIPS],
    hier: bool,
) -> Result<Derived, String> {
    let release_pos = release_mark(&marks)?;
    schedule_of_program_notes(
        instrs,
        &marks,
        release_pos,
        (plan_s, emit_s),
        rom,
        mask,
        hier,
        &[],
    )
}

/// The schedule of an emitted program `instrs` cut by its census `marks`: the constants written
/// before `release_pos` are absolute (part of a body), every other outside read is a word. Level 1
/// passes its release mark; the upper levels (L2 / L3 legs) pass 0.
pub(crate) fn schedule_of_program(
    instrs: Vec<Instr>,
    marks: &[(usize, &'static str, bool)],
    release_pos: usize,
    (plan_s, emit_s): (f64, f64),
    rom: &Rom,
    mask: &[Vec<bool>; NUM_CHIPS],
    hier: bool,
) -> Result<Derived, String> {
    let notes = hook::NOTES.with(|m| std::mem::take(&mut *m.borrow_mut()));
    LAST_NOTES.with(|l| {
        let mut v: Vec<String> = notes.iter().map(|n| n.1.clone()).collect();
        v.sort();
        v.dedup();
        *l.borrow_mut() = v;
    });
    schedule_of_program_notes(
        instrs,
        marks,
        release_pos,
        (plan_s, emit_s),
        rom,
        mask,
        hier,
        &notes,
    )
}

/// [`schedule_of_program`] with the census notes of the emission (a report only).
#[allow(clippy::too_many_arguments)]
fn schedule_of_program_notes(
    instrs: Vec<Instr>,
    marks: &[(usize, &'static str, bool)],
    release_pos: usize,
    (plan_s, emit_s): (f64, f64),
    rom: &Rom,
    mask: &[Vec<bool>; NUM_CHIPS],
    hier: bool,
    notes: &[(usize, String)],
) -> Result<Derived, String> {
    let note_at = |lo: usize| -> String {
        let k = notes.partition_point(|n| n.0 <= lo);
        if k == 0 {
            String::new()
        } else {
            format!(" <{}>", notes[k - 1].1)
        }
    };
    let t = Instant::now();
    let mut n_addr = 0u64;
    let mut tmp = Vec::new();
    for ins in &instrs {
        tmp.clear();
        ins.writes_into(&mut tmp);
        for a in &tmp {
            n_addr = n_addr.max(a.0 + 1);
        }
    }
    let mut absolute = vec![false; n_addr as usize];
    for ins in &instrs[..release_pos] {
        if let Instr::Const { out, .. } = ins {
            absolute[out.0 as usize] = true;
        }
    }
    // B3L / B2L rows before every instruction.
    let mut pre3 = Vec::with_capacity(instrs.len() + 1);
    let mut pre2 = Vec::with_capacity(instrs.len() + 1);
    let (mut b3, mut b2) = (0u32, 0u32);
    for ins in &instrs {
        pre3.push(b3);
        pre2.push(b2);
        match ins {
            Instr::B3l(_) => b3 += 1,
            Instr::B2l(_) => b2 += 1,
            _ => {}
        }
    }
    pre3.push(b3);
    pre2.push(b2);
    // Outside reads: grouping them by producer segment was measured to split bodies (576 -> 49,588
    // on 25481021: the offsets inside a producer vary per instance); a contiguous run is one word.
    // The scope tree.
    struct Node {
        lo: usize,
        hi: usize,
        label: &'static str,
        kids: Vec<usize>,
    }
    let mut nodes = vec![Node {
        lo: 0,
        hi: instrs.len(),
        label: "root",
        kids: Vec::new(),
    }];
    let mut stack = vec![0usize];
    for &(pos, label, enter) in marks {
        if enter {
            let id = nodes.len();
            nodes.push(Node {
                lo: pos,
                hi: pos,
                label,
                kids: Vec::new(),
            });
            let parent = *stack.last().unwrap();
            nodes[parent].kids.push(id);
            stack.push(id);
        } else {
            let id = stack.pop().ok_or("unbalanced scopes")?;
            nodes[id].hi = pos;
        }
    }
    let new = Mutex::new((0usize, 0u64));
    let new_by = Mutex::new(HashMap::<&'static str, (usize, u64)>::new());
    let new_detail = Mutex::new(Vec::<(u32, String)>::new());
    let new_ids = Mutex::new(Vec::<u128>::new());
    let der = |lo: usize, hi: usize, label: &'static str| {
        derive(
            &instrs[lo..hi],
            pre3[lo] as usize,
            pre2[lo] as usize,
            &absolute,
            mask,
            label,
        )
    };
    // A gap's runs of hints are cut one hint a leaf (a hint is a call: it advances the address
    // and the arena cursor by one); the rest of the gap stays one leaf per run.
    let gap = |lo: usize, hi: usize| -> Vec<(usize, usize, bool)> {
        let mut v = Vec::new();
        let mut i = lo;
        while i < hi {
            if matches!(instrs[i], Instr::Hint { .. }) {
                v.push((i, i + 1, true));
                i += 1;
            } else {
                let mut j = i + 1;
                while j < hi && !matches!(instrs[j], Instr::Hint { .. }) {
                    j += 1;
                }
                v.push((i, j, false));
                i = j;
            }
        }
        v
    };
    let leaf = |lo: usize, hi: usize, label: &'static str| -> (usize, u128, Vec<u64>) {
        let (h, words, body) = der(lo, hi, label);
        let mut r = rom.lock().unwrap();
        if !matches!(r.get(&h), Some(Some(_))) {
            let mut n = new.lock().unwrap();
            n.0 += 1;
            n.1 += body.n_instrs as u64;
            let mut nb = new_by.lock().unwrap();
            let e = nb.entry(label).or_default();
            e.0 += 1;
            e.1 += body.n_instrs as u64;
            new_detail.lock().unwrap().push((
                body.n_instrs,
                format!(
                    "{label}#{} [{}] words {} (outside {}, values {}) abs-reads {}{}",
                    body.n_instrs,
                    kinds(&instrs[lo..hi]),
                    body.n_words,
                    body.val0 - W_EXT0,
                    body.n_words - body.val0,
                    {
                        let mut v = Vec::new();
                        let mut n = 0usize;
                        for ins in &instrs[lo..hi] {
                            let mut i2 = ins.clone();
                            for_each_addr(&mut i2, &mut |x: &mut Addr| {
                                if x.0 == 0 || absolute.get(x.0 as usize).copied().unwrap_or(false)
                                {
                                    n += 1;
                                }
                            });
                        }
                        v.push(n);
                        v[0]
                    },
                    note_at(lo)
                ) + &if body.n_instrs <= 6 {
                    format!(" INSTRS {:?}", &instrs[lo..hi])
                } else {
                    String::new()
                },
            ));
            new_ids.lock().unwrap().push(h);
            r.insert(h, Some(Arc::new(body)));
        }
        (lo, h, words)
    };
    // Hierarchical: a scope whose whole template is known (seen before, in this block or an
    // earlier one) is one segment; otherwise it is registered and cut into its scopes and gaps.
    fn visit<'a>(
        id: usize,
        nodes: &[Node],
        hier: bool,
        rom: &Rom,
        der: &(dyn Fn(usize, usize, &'static str) -> (u128, Vec<u64>, Body) + Sync),
        leaf: &(dyn Fn(usize, usize, &'static str) -> (usize, u128, Vec<u64>) + Sync),
        gap: &(dyn Fn(usize, usize) -> Vec<(usize, usize, bool)> + Sync),
        new: &Mutex<(usize, u64)>,
        _p: std::marker::PhantomData<&'a ()>,
    ) -> Vec<(usize, u128, Vec<u64>)> {
        let gap_leaves = |lo: usize, hi: usize, label: &'static str| {
            gap(lo, hi)
                .into_iter()
                .map(|(a, z, h)| leaf(a, z, if h { "hint" } else { label }))
                .collect::<Vec<_>>()
        };
        let n = &nodes[id];
        if n.hi == n.lo {
            return Vec::new();
        }
        if n.kids.is_empty() {
            return vec![leaf(n.lo, n.hi, n.label)];
        }
        if hier && id != 0 && n.hi - n.lo <= NODE_CAP {
            let (h, words, body) = der(n.lo, n.hi, n.label);
            let mut r = rom.lock().unwrap();
            match r.get(&h) {
                Some(Some(_)) => return vec![(n.lo, h, words)],
                Some(None) => {
                    let mut c = new.lock().unwrap();
                    c.0 += 1;
                    c.1 += body.n_instrs as u64;
                    r.insert(h, Some(Arc::new(body)));
                    return vec![(n.lo, h, words)];
                }
                None => {
                    r.insert(h, None);
                }
            }
        }
        let kids: Vec<Vec<(usize, u128, Vec<u64>)>> = n
            .kids
            .par_iter()
            .map(|&k| {
                visit(
                    k,
                    nodes,
                    hier,
                    rom,
                    der,
                    leaf,
                    gap,
                    new,
                    std::marker::PhantomData,
                )
            })
            .collect();
        let mut out = Vec::new();
        let mut at = n.lo;
        let mut prev: &'static str = "^";
        for (&k, ko) in n.kids.iter().zip(kids) {
            let kn = &nodes[k];
            if kn.hi == kn.lo {
                continue;
            }
            if kn.lo > at {
                out.extend(gap_leaves(at, kn.lo, gap_label(n.label, prev)));
            }
            out.extend(ko);
            at = kn.hi;
            prev = kn.label;
        }
        if n.hi > at {
            out.extend(gap_leaves(at, n.hi, gap_label(n.label, prev)));
        }
        out
    }
    // Leaves: the innermost scopes and the gaps between them (no composite bodies: measured, a
    // composite body costs its cells at every point and most repeat only twice).
    let per: Vec<(usize, u128, Vec<u64>)> = visit(
        0,
        &nodes,
        false,
        rom,
        &der,
        &leaf,
        &gap,
        &new,
        std::marker::PhantomData,
    );
    debug_assert!(per.windows(2).all(|w| w[0].0 < w[1].0));
    let seg_lo: Vec<usize> = per.iter().map(|p| p.0).collect();
    let per: Vec<(u128, Vec<u64>)> = per.into_iter().map(|p| (p.1, p.2)).collect();
    let segs_n = per.len();
    // Each scope's leaf range and key (its leaves' bodies in order).
    let range = |lo: usize, hi: usize| {
        (
            seg_lo.partition_point(|&x| x < lo),
            seg_lo.partition_point(|&x| x < hi),
        )
    };
    let keyed: Vec<(usize, usize, u128)> = nodes
        .par_iter()
        .map(|n| {
            let (a, b) = range(n.lo, n.hi);
            let mut h = H2::new();
            for p in &per[a..b] {
                h.u(p.0 as u64);
                h.u((p.0 >> 64) as u64);
            }
            (a, b, h.fin())
        })
        .collect();
    #[cfg(test)]
    key_audit::record(
        &nodes.iter().map(|n| n.label).collect::<Vec<_>>(),
        &keyed,
        &per,
        rom,
    );
    // Entries. Hierarchical (transposed): a run of sibling scopes with one key is laid out position
    // by position, one entry per position over the run (count = run length, segment stride = the
    // scope's leaves); everything else is cut into runs of one body with affine words.
    let mut entries = Vec::new();
    let mut words_total = 0u64;
    let affine_runs = |idx: &[usize], seg_stride: usize, out: &mut Vec<Entry>, wt: &mut u64| {
        let mut i = 0usize;
        while i < idx.len() {
            let (h, w0) = &per[idx[i]];
            let mut count = 1usize;
            let mut stride: Vec<i64> = vec![0; w0.len()];
            if i + 1 < idx.len() && per[idx[i + 1]].0 == *h {
                let d: Vec<i64> = per[idx[i + 1]]
                    .1
                    .iter()
                    .zip(w0)
                    .map(|(b, a)| (*b as i64).wrapping_sub(*a as i64))
                    .collect();
                let fits = |q: usize, ws: &[u64]| {
                    ws.iter()
                        .zip(w0)
                        .zip(&d)
                        .all(|((b, a), d)| aff(*a, *b, *d, q as i64))
                };
                if fits(1, &per[idx[i + 1]].1) {
                    stride = d.clone();
                    count = 2;
                    while i + count < idx.len()
                        && per[idx[i + count]].0 == *h
                        && fits(count, &per[idx[i + count]].1)
                    {
                        count += 1;
                    }
                }
            }
            *wt += w0.len() as u64;
            out.push(Entry {
                body: *h,
                first_seg: idx[i],
                count: count as u32,
                seg_stride: if count > 1 { seg_stride as u32 } else { 1 },
                base: w0.clone(),
                stride,
            });
            i += count;
        }
    };
    if !hier {
        let all: Vec<usize> = (0..per.len()).collect();
        affine_runs(&all, 1, &mut entries, &mut words_total);
    } else {
        // Items of a scope: its child scopes and the leaves between them, in order.
        fn plan(
            id: usize,
            nodes: &[Node],
            keyed: &[(usize, usize, u128)],
            per: &[(u128, Vec<u64>)],
            affine_runs: &dyn Fn(&[usize], usize, &mut Vec<Entry>, &mut u64),
            out: &mut Vec<Entry>,
            wt: &mut u64,
        ) {
            let (a, b, _) = keyed[id];
            // (leaf lo, leaf hi, key, child scope)
            let mut items: Vec<(usize, usize, u128, Option<usize>)> = Vec::new();
            let mut at = a;
            for &k in &nodes[id].kids {
                let (ka, kb, kk) = keyed[k];
                if kb == ka {
                    continue;
                }
                for s in at..ka {
                    items.push((s, s + 1, per[s].0, None));
                }
                items.push((ka, kb, kk, Some(k)));
                at = kb;
            }
            for s in at..b {
                items.push((s, s + 1, per[s].0, None));
            }
            let mut i = 0usize;
            while i < items.len() {
                let (lo, hi, key, kid) = items[i];
                let n = hi - lo;
                let mut j = i + 1;
                while j < items.len() && items[j].2 == key && items[j].1 - items[j].0 == n {
                    j += 1;
                }
                let r = j - i;
                if r >= 2 && n > 1 {
                    for pos in 0..n {
                        let idx: Vec<usize> = (0..r).map(|q| lo + pos + q * n).collect();
                        affine_runs(&idx, n, out, wt);
                    }
                } else if r >= 2 {
                    let idx: Vec<usize> = (lo..lo + r).collect();
                    affine_runs(&idx, 1, out, wt);
                } else if let Some(k) = kid {
                    plan(k, nodes, keyed, per, affine_runs, out, wt);
                } else {
                    affine_runs(&[lo], 1, out, wt);
                }
                i = j;
            }
        }
        plan(
            0,
            &nodes,
            &keyed,
            &per,
            &affine_runs,
            &mut entries,
            &mut words_total,
        );
    }
    // Every segment in exactly one entry instance.
    {
        let mut seen = vec![false; per.len()];
        for e in &entries {
            for q in 0..e.count as usize {
                let s = e.first_seg + q * e.seg_stride as usize;
                if std::mem::replace(&mut seen[s], true) {
                    return Err(format!("segment {s} in two entries"));
                }
            }
        }
        if seen.iter().any(|x| !x) {
            return Err("a segment in no entry".into());
        }
    }
    let tpl_s = t.elapsed().as_secs_f64();
    let r = rom.lock().unwrap();
    let mut rows = [0usize; NUM_CHIPS];
    for e in &entries {
        let b = r[&e.body].as_ref().expect("a used body is held");
        for c in 0..NUM_CHIPS {
            rows[c] += b.rows[c] as usize * e.count as usize;
        }
    }
    drop(r);
    let (new_bodies, new_instrs) = *new.lock().unwrap();
    let mut new_by: Vec<(&'static str, usize, u64)> = new_by
        .into_inner()
        .unwrap()
        .into_iter()
        .map(|(l, (n, i))| (l, n, i))
        .collect();
    new_by.sort_by_key(|x| std::cmp::Reverse(x.2));
    let mut new_detail = new_detail.into_inner().unwrap();
    new_detail.sort_by_key(|x| std::cmp::Reverse(x.0));
    let new_detail: Vec<String> = new_detail.into_iter().take(8).map(|x| x.1).collect();
    Ok(Derived {
        sched: Schedule {
            entries,
            rows,
            seg_body: per.iter().map(|p| p.0).collect(),
        },
        instrs,
        plan_s,
        emit_s,
        tpl_s,
        segs: segs_n,
        words_total,
        new_bodies,
        new_instrs,
        new_by,
        new_detail,
        new_ids: new_ids.into_inner().unwrap(),
    })
}

/// A page of one chip: entry `e`'s piece (`d`, rows from `start`), repeats `q0..q0 + 2^k`.
#[derive(Clone, Copy, Debug)]
struct Page {
    e: u32,
    d: u8,
    k: u8,
    start: u32,
    q0: u32,
    offset: u64,
}

fn bits_desc(r: usize) -> Vec<(usize, usize)> {
    // (start, log size) of r's binary digits, largest first.
    let mut v = Vec::new();
    let mut at = 0usize;
    for bit in (0..usize::BITS as usize).rev() {
        if r & (1 << bit) != 0 {
            v.push((at, bit));
            at += 1 << bit;
        }
    }
    v
}

/// Every chip's pages, largest first (each page aligned to its size).
fn layout(entries: &[Entry], rom: &HashMap<u128, Arc<Body>>) -> Vec<Vec<Page>> {
    let bodies: Vec<&Body> = entries.iter().map(|e| &*rom[&e.body]).collect();
    (0..NUM_CHIPS)
        .into_par_iter()
        .map(|c| {
            // Largest first, stable: a bucket per page size.
            let mut buckets: Vec<Vec<Page>> = vec![Vec::new(); 64];
            for (ei, e) in entries.iter().enumerate() {
                let r = bodies[ei].rows[c] as usize;
                if r == 0 {
                    continue;
                }
                for (start, d) in bits_desc(r) {
                    for (q0, k) in bits_desc(e.count as usize) {
                        buckets[63 - (k + d)].push(Page {
                            e: ei as u32,
                            d: d as u8,
                            k: k as u8,
                            start: start as u32,
                            q0: q0 as u32,
                            offset: 0,
                        });
                    }
                }
            }
            let mut pages = Vec::with_capacity(buckets.iter().map(Vec::len).sum());
            let mut at = 0u64;
            for b in buckets {
                for mut p in b {
                    p.offset = at;
                    at += 1u64 << (p.k + p.d);
                    pages.push(p);
                }
            }
            pages
        })
        .collect()
}

fn log2_ceil(n: usize) -> usize {
    n.max(2).next_power_of_two().trailing_zeros() as usize
}

fn random_point(n: usize, seed: u64) -> Vec<FEE> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        FE::from(x)
    };
    (0..n)
        .map(|_| FEE::new(core::array::from_fn(|_| next())))
        .collect()
}

fn fe_i64(x: i64) -> FE {
    if x >= 0 {
        FE::from(x as u64)
    } else {
        FE::zero() - FE::from(x.unsigned_abs())
    }
}

/// One body piece at its point: the constant part per column and one sum per (word, column).
struct PieceSums {
    s0: Vec<FEE>,
    pairs: Vec<(u32, u32, FEE)>,
}

fn piece_sums(b: &Body, c: usize, start: usize, d: usize, eqd: &[FEE]) -> PieceSums {
    let w = b.width[c];
    let mut s0 = vec![FEE::zero(); w];
    let mut pairs: HashMap<(u32, u32), FEE> = HashMap::new();
    for j in 0..(1usize << d) {
        let row = start + j;
        let e = &eqd[j];
        for col in 0..w {
            let i = row * w + col;
            let v = &b.cst[c][i];
            if *v != FE::zero() {
                s0[col] += v * e;
            }
            let wd = b.word[c][i];
            if wd != NONE {
                *pairs.entry((wd, col as u32)).or_insert_with(FEE::zero) += *e;
            }
        }
    }
    let mut pairs: Vec<(u32, u32, FEE)> = pairs.into_iter().map(|((a, b), v)| (a, b, v)).collect();
    pairs.sort_by_key(|p| (p.0, p.1));
    PieceSums { s0, pairs }
}

/// The host evaluation of one chip: every column at `r` from the ROM and the schedule.
fn eval_chip(
    c: usize,
    entries: &[Entry],
    pages: &[Page],
    rom: &HashMap<u128, Arc<Body>>,
    r: &[FEE],
    width: usize,
) -> Vec<FEE> {
    let n = r.len();
    // Group pages by piece (body, start, d).
    let mut keys: HashMap<(u128, u32, u8), Vec<usize>> = HashMap::new();
    for (pi, p) in pages.iter().enumerate() {
        keys.entry((entries[p.e as usize].body, p.start, p.d))
            .or_default()
            .push(pi);
    }
    let keys: Vec<((u128, u32, u8), Vec<usize>)> = keys.into_iter().collect();
    let max_d = pages.iter().map(|p| p.d as usize).max().unwrap_or(0);
    let eqs: Vec<Vec<FEE>> = (0..=max_d)
        .into_par_iter()
        .map(|d| multilinear::eq::eq_evals(&r[n - d..]))
        .collect();
    // eq(top, page) by two table lookups: the top `half` coordinates once, the rest per page size.
    let half = n / 2;
    let hi_tab = multilinear::eq::eq_evals(&r[..half]);
    let tops: Vec<Vec<FEE>> = (0..=n)
        .into_par_iter()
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
    let sums: Vec<PieceSums> = keys
        .par_iter()
        .map(|((body, start, d), _)| {
            piece_sums(
                &rom[body],
                c,
                *start as usize,
                *d as usize,
                &eqs[*d as usize],
            )
        })
        .collect();
    let work: Vec<(usize, &[usize])> = keys
        .iter()
        .enumerate()
        .flat_map(|(ki, (_, pis))| pis.chunks(1024).map(move |ch| (ki, ch)))
        .collect();
    work.par_iter()
        .map(|&(ki, pis)| {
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
                let e = &entries[p.e as usize];
                for (slot, (wd, _, _)) in acc.iter_mut().zip(&ps.pairs) {
                    let w = *wd as usize;
                    *slot += &FE::from(e.base[w]) * &top + &fe_i64(e.stride[w]) * &ti;
                }
                a += top;
            }
            let mut out = vec![FEE::zero(); width];
            for (o, s) in out.iter_mut().zip(&ps.s0) {
                *o += s * &a;
            }
            for ((_, col, s), v) in ps.pairs.iter().zip(&acc) {
                out[*col as usize] += s * v;
            }
            out
        })
        .reduce(
            || vec![FEE::zero(); width],
            |mut x, y| {
                for (a, b) in x.iter_mut().zip(y) {
                    *a += b;
                }
                x
            },
        )
}

/// The reference: the real program's rows of chip `c`, placed by the true layout, at `r`.
fn reference_chip(
    c: usize,
    real: &compiler::ColumnGroup,
    seg_first: &[usize],
    entries: &[Entry],
    pages: &[Page],
    r: &[FEE],
    mask: &[bool],
) -> Vec<FEE> {
    let eq = multilinear::eq::eq_evals(r);
    let w = real.width;
    pages
        .par_iter()
        .map(|p| {
            let e = &entries[p.e as usize];
            let mut out = vec![FEE::zero(); w];
            let rows_d = 1usize << p.d;
            for q in 0..(1usize << p.k) {
                let seg = e.first_seg + (p.q0 as usize + q) * e.seg_stride as usize;
                let base_row = seg_first[seg] + p.start as usize;
                for j in 0..rows_d {
                    let i = p.offset as usize + q * rows_d + j;
                    let row = base_row + j;
                    for col in 0..w {
                        if mask[col] {
                            continue;
                        }
                        let v = &real.data[row * w + col];
                        if *v != FE::zero() {
                            out[col] += v * &eq[i];
                        }
                    }
                }
            }
            let _ = c;
            out
        })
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

/// Piece 5 (the prover's side of the paged level 1): each chip's row order, `order[c][i]` = the
/// emission-order row the layout places at row `i` (pages instance-major, as `reference_chip` reads
/// them). Real rows only; padding rows stay where they are.
pub(crate) fn page_order(
    entries: &[Entry],
    rom: &HashMap<u128, Arc<Body>>,
    pages: &[Vec<Page>],
    seg_body: &[u128],
) -> Vec<Vec<u32>> {
    let mut seg_first: Vec<Vec<u32>> = (0..NUM_CHIPS)
        .map(|_| Vec::with_capacity(seg_body.len()))
        .collect();
    let mut at = [0u32; NUM_CHIPS];
    let mut last: Option<(u128, &Body)> = None;
    for h in seg_body {
        let b = match last {
            Some((lh, lb)) if lh == *h => lb,
            _ => {
                let b: &Body = &rom[h];
                last = Some((*h, b));
                b
            }
        };
        for c in 0..NUM_CHIPS {
            seg_first[c].push(at[c]);
            at[c] += b.rows[c];
        }
    }
    (0..NUM_CHIPS)
        .into_par_iter()
        .map(|c| {
            let mut order = vec![u32::MAX; at[c] as usize];
            // Pages are placed back to back in offset order: cut the order into one slice a page
            // and fill the pages in parallel.
            let mut slices: Vec<(&Page, &mut [u32])> = Vec::with_capacity(pages[c].len());
            let mut rest: &mut [u32] = &mut order;
            let mut next = 0u64;
            for p in &pages[c] {
                assert_eq!(p.offset, next, "pages back to back");
                let len = 1usize << (p.k + p.d);
                let (s, tail) = rest.split_at_mut(len);
                slices.push((p, s));
                rest = tail;
                next += len as u64;
            }
            slices.into_par_iter().with_min_len(64).for_each(|(p, s)| {
                let e = &entries[p.e as usize];
                let rows_d = 1usize << p.d;
                for q in 0..(1usize << p.k) {
                    let seg = e.first_seg + (p.q0 as usize + q) * e.seg_stride as usize;
                    let base = seg_first[c][seg] + p.start;
                    for (j, o) in s[q * rows_d..(q + 1) * rows_d].iter_mut().enumerate() {
                        *o = base + j as u32;
                    }
                }
            });
            order
        })
        .collect()
}

/// [`page_order`] with each segment's rows per chip given (no body lookups), each chip's segment
/// starts made inside its own task.
pub(crate) fn page_order_rows(
    entries: &[Entry],
    pages: &[Vec<Page>],
    seg_rows: &[[u32; NUM_CHIPS]],
) -> Vec<Vec<u32>> {
    (0..NUM_CHIPS)
        .into_par_iter()
        .map(|c| {
            let mut seg_first: Vec<u32> = Vec::with_capacity(seg_rows.len());
            let mut at = 0u32;
            for r in seg_rows {
                seg_first.push(at);
                at += r[c];
            }
            let mut order = vec![u32::MAX; at as usize];
            let mut slices: Vec<(&Page, &mut [u32])> = Vec::with_capacity(pages[c].len());
            let mut rest: &mut [u32] = &mut order;
            for p in &pages[c] {
                let len = 1usize << (p.k + p.d);
                let (s, tail) = rest.split_at_mut(len);
                slices.push((p, s));
                rest = tail;
            }
            slices.into_par_iter().with_min_len(64).for_each(|(p, s)| {
                let e = &entries[p.e as usize];
                let rows_d = 1usize << p.d;
                for q in 0..(1usize << p.k) {
                    let seg = e.first_seg + (p.q0 as usize + q) * e.seg_stride as usize;
                    let base = seg_first[seg] + p.start;
                    for (j, o) in s[q * rows_d..(q + 1) * rows_d].iter_mut().enumerate() {
                        *o = base + j as u32;
                    }
                }
            });
            order
        })
        .collect()
}

/// Prover's schedule (piece 5, feature 1): the leaves cut as [`schedule_from`] cuts them (the
/// innermost census scopes, the gaps between them, a gap's hints one a leaf), each leaf relocated
/// ONCE (copy a of [`derive`]) and compiled once into unpadded rows, its body id a digest of those
/// rows' non-multiplicity cells and its rows per chip read off them: no second copy, no per-cell
/// classification, no ROM lock. Then the same affine runs, layout and page order. B3L is kept in
/// emission order (its head values come from the lean fill in emission order).
pub(crate) fn order_fast(
    instrs: &[Instr],
    marks: &[(usize, &'static str, bool)],
    num_addrs: u64,
) -> Result<Vec<Vec<u32>>, String> {
    let (order, leaves, seg_rows) = order_fast_full(instrs, marks, num_addrs)?;
    std::thread::spawn(move || drop((leaves, seg_rows)));
    Ok(order)
}

/// The leaves (instruction ranges, a partition of the program in order) and each leaf's rows per
/// chip, beside the page order: what lever (a)'s row pass needs to place each row.
pub(crate) type LeafRows = (Vec<(usize, usize)>, Vec<[u32; NUM_CHIPS]>);

/// [`order_fast`] with the leaves and their rows per chip.
pub(crate) fn order_fast_full(
    instrs: &[Instr],
    marks: &[(usize, &'static str, bool)],
    num_addrs: u64,
) -> Result<(Vec<Vec<u32>>, Vec<(usize, usize)>, Vec<[u32; NUM_CHIPS]>), String> {
    let t0 = Instant::now();
    let mut stamps: Vec<(&'static str, f64)> = Vec::new();
    let lap = |name: &'static str, stamps: &mut Vec<(&'static str, f64)>| {
        stamps.push((name, t0.elapsed().as_secs_f64()));
    };
    let release_pos = marks
        .iter()
        .find(|m| m.1 == "release_end")
        .map(|m| m.0)
        .ok_or("no release mark")?;
    let mut absolute = vec![false; num_addrs as usize + 1];
    for ins in &instrs[..release_pos] {
        if let Instr::Const { out, .. } = ins {
            absolute[out.0 as usize] = true;
        }
    }
    lap("prefix passes", &mut stamps);
    // The scope tree as flat arrays (no allocation a node): first child, last child, next sibling.
    const NIL: u32 = u32::MAX;
    let enters = marks.iter().filter(|m| m.2).count() + 1;
    let mut lo_of: Vec<u32> = Vec::with_capacity(enters);
    let mut hi_of: Vec<u32> = Vec::with_capacity(enters);
    let mut first: Vec<u32> = Vec::with_capacity(enters);
    let mut last: Vec<u32> = Vec::with_capacity(enters);
    let mut next: Vec<u32> = Vec::with_capacity(enters);
    lo_of.push(0);
    hi_of.push(instrs.len() as u32);
    first.push(NIL);
    last.push(NIL);
    next.push(NIL);
    let mut stack: Vec<u32> = vec![0];
    for &(pos, _, enter) in marks {
        if enter {
            let id = lo_of.len() as u32;
            lo_of.push(pos as u32);
            hi_of.push(pos as u32);
            first.push(NIL);
            last.push(NIL);
            next.push(NIL);
            let parent = *stack.last().unwrap() as usize;
            if last[parent] == NIL {
                first[parent] = id;
            } else {
                next[last[parent] as usize] = id;
            }
            last[parent] = id;
            stack.push(id);
        } else {
            let id = stack.pop().ok_or("unbalanced scopes")?;
            hi_of[id as usize] = pos as u32;
        }
    }
    let gap = |lo: usize, hi: usize, out: &mut Vec<(usize, usize)>| {
        let mut i = lo;
        while i < hi {
            if matches!(instrs[i], Instr::Hint { .. }) {
                out.push((i, i + 1));
                i += 1;
            } else {
                let mut j = i + 1;
                while j < hi && !matches!(instrs[j], Instr::Hint { .. }) {
                    j += 1;
                }
                out.push((i, j));
                i = j;
            }
        }
    };
    struct Tree<'t> {
        lo: &'t [u32],
        hi: &'t [u32],
        first: &'t [u32],
        next: &'t [u32],
    }
    fn cut(
        id: usize,
        t: &Tree<'_>,
        gap: &dyn Fn(usize, usize, &mut Vec<(usize, usize)>),
        out: &mut Vec<(usize, usize)>,
    ) {
        const NIL: u32 = u32::MAX;
        let (lo, hi) = (t.lo[id] as usize, t.hi[id] as usize);
        if hi == lo {
            return;
        }
        if t.first[id] == NIL {
            out.push((lo, hi));
            return;
        }
        let mut at = lo;
        let mut k = t.first[id];
        while k != NIL {
            let ku = k as usize;
            let (klo, khi) = (t.lo[ku] as usize, t.hi[ku] as usize);
            if khi != klo {
                if klo > at {
                    gap(at, klo, out);
                }
                cut(ku, t, gap, out);
                at = khi;
            }
            k = t.next[ku];
        }
        if hi > at {
            gap(at, hi, out);
        }
    }
    lap("tree", &mut stamps);
    let tree = Tree {
        lo: &lo_of,
        hi: &hi_of,
        first: &first,
        next: &next,
    };
    // The root's children cut in parallel, stitched in order with the root's gaps.
    let mut kids = Vec::new();
    let mut k = first[0];
    while k != NIL {
        if hi_of[k as usize] != lo_of[k as usize] {
            kids.push(k as usize);
        }
        k = next[k as usize];
    }
    let parts: Vec<Vec<(usize, usize)>> = kids
        .par_iter()
        .map(|&k| {
            let mut out = Vec::new();
            cut(k, &tree, &gap, &mut out);
            out
        })
        .collect();
    let mut leaves = Vec::with_capacity(instrs.len() / 4);
    if first[0] == NIL {
        leaves.push((0, instrs.len()));
    } else {
        let mut at = 0usize;
        for (&k, part) in kids.iter().zip(parts) {
            let klo = lo_of[k] as usize;
            if klo > at {
                gap(at, klo, &mut leaves);
            }
            leaves.extend(part);
            at = hi_of[k] as usize;
        }
        if instrs.len() > at {
            gap(at, instrs.len(), &mut leaves);
        }
    }
    lap("leaf cut", &mut stamps);
    let mask = mult_mask();
    let mut per: Vec<(u128, Vec<u64>, [u32; NUM_CHIPS])> = leaves
        .par_iter()
        .with_min_len(256)
        .map(|&(lo, hi)| derive_fast(&instrs[lo..hi], 0, 0, &absolute, &mask))
        .collect();
    // Each leaf's B3L / B2L row bases: the rows the leaves before it hold.
    let (mut b3, mut b2) = (0u64, 0u64);
    for p in per.iter_mut() {
        p.1[1] = b3;
        p.1[2] = b2;
        b3 += p.2[compiler::chip::B3L] as u64;
        b2 += p.2[compiler::chip::B2L] as u64;
    }
    lap("leaves derived", &mut stamps);
    // Lever (c): the entries cut in parallel. Chunks start where the body changes, so no run
    // crosses a chunk edge: the same entries as one serial pass.
    let n = per.len();
    let mut cuts: Vec<usize> = vec![0];
    let parts = 128usize;
    for k in 1..parts {
        let mut c = (k * n / parts).max(*cuts.last().unwrap());
        while c > 0 && c < n && per[c].0 == per[c - 1].0 {
            c += 1;
        }
        if c < n && c > *cuts.last().unwrap() {
            cuts.push(c);
        }
    }
    cuts.push(n);
    let chunks: Vec<(Vec<Entry>, HashMap<u128, [u32; NUM_CHIPS]>)> = cuts
        .par_windows(2)
        .map(|w| {
            let (lo, hi) = (w[0], w[1]);
            let mut bodies: HashMap<u128, [u32; NUM_CHIPS]> = HashMap::new();
            let mut entries = Vec::new();
            let mut i = lo;
            let mut last_h: Option<u128> = None;
            while i < hi {
                let (h, w0, rows) = &per[i];
                if last_h != Some(*h) {
                    bodies.entry(*h).or_insert(*rows);
                    last_h = Some(*h);
                }
                let mut count = 1usize;
                let mut stride: Vec<i64> = vec![0; w0.len()];
                if i + 1 < hi && per[i + 1].0 == *h {
                    let d: Vec<i64> = per[i + 1]
                        .1
                        .iter()
                        .zip(w0)
                        .map(|(b, a)| (*b as i64).wrapping_sub(*a as i64))
                        .collect();
                    let fits = |q: usize, ws: &[u64]| {
                        ws.iter()
                            .zip(w0)
                            .zip(&d)
                            .all(|((b, a), d)| aff(*a, *b, *d, q as i64))
                    };
                    if fits(1, &per[i + 1].1) {
                        stride = d.clone();
                        count = 2;
                        while i + count < hi
                            && per[i + count].0 == *h
                            && fits(count, &per[i + count].1)
                        {
                            count += 1;
                        }
                    }
                }
                entries.push(Entry {
                    body: *h,
                    first_seg: i,
                    count: count as u32,
                    seg_stride: 1,
                    base: w0.clone(),
                    stride,
                });
                i += count;
            }
            (entries, bodies)
        })
        .collect();
    let mut romv: HashMap<u128, Arc<Body>> = HashMap::new();
    let mut entries = Vec::with_capacity(chunks.iter().map(|c| c.0.len()).sum());
    for (es, bodies) in chunks {
        entries.extend(es);
        for (h, rows) in bodies {
            romv.entry(h).or_insert_with(|| {
                Arc::new(Body {
                    rows,
                    width: [0; NUM_CHIPS],
                    cst: Default::default(),
                    word: Default::default(),
                    n_words: 0,
                    val0: 0,
                    n_instrs: 0,
                    label: "",
                })
            });
        }
    }
    lap("rom + entries", &mut stamps);
    let pages = layout(&entries, &romv);
    lap("layout", &mut stamps);
    let seg_rows: Vec<[u32; NUM_CHIPS]> = per.par_iter().map(|p| p.2).collect();
    let mut order = page_order_rows(&entries, &pages, &seg_rows);
    order[compiler::chip::B3L] = (0..order[compiler::chip::B3L].len() as u32).collect();
    lap("page order", &mut stamps);
    let (n_per, n_bodies, n_entries) = (per.len(), romv.len(), entries.len());
    // Millions of small buffers: freed off the schedule's path.
    std::thread::spawn(move || drop((per, entries, romv, pages)));
    eprintln!(
        "PAGED L1 STAGES: {} leaves {} bodies {} entries | {}",
        n_per,
        n_bodies,
        n_entries,
        stamps
            .iter()
            .map(|(n, t)| format!("{n} @{t:.3}s"))
            .collect::<Vec<_>>()
            .join(", ")
    );
    Ok((order, leaves, seg_rows))
}

/// A folded-multiply hasher for u64 keys (the schedule's address maps; SipHash was the cost).
#[derive(Default)]
pub(crate) struct FoldHash(u64);
impl std::hash::Hasher for FoldHash {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(b as u64);
        }
    }
    fn write_u64(&mut self, v: u64) {
        let x = ((v ^ self.0) as u128).wrapping_mul(0x9e37_79b9_7f4a_7c15_f39c_c060_5ced_c835);
        self.0 = (x >> 64) as u64 ^ x as u64;
    }
}

/// [`derive`]'s copy a only: the leaf relocated once and compiled once (unpadded), digested over
/// its non-multiplicity cells; its words and its rows per chip.
fn derive_fast(
    seg: &[Instr],
    b3: usize,
    b2: usize,
    absolute: &[bool],
    mask: &[Vec<bool>; NUM_CHIPS],
) -> (u128, Vec<u64>, [u32; NUM_CHIPS]) {
    let mut wr: Vec<u64> = Vec::new();
    let mut tmp = Vec::new();
    for ins in seg {
        tmp.clear();
        ins.writes_into(&mut tmp);
        wr.extend(tmp.iter().map(|a| a.0));
    }
    wr.sort_unstable();
    wr.dedup();
    let a_lo = wr.first().copied().unwrap_or(0);
    let mut ext_map: HashMap<u64, (u64, u64), std::hash::BuildHasherDefault<FoldHash>> =
        HashMap::default();
    let mut ext = Vec::new();
    let mut na = relocate(seg, &wr, a_lo, absolute, &mut ext_map, &mut ext, 0, 0);
    let mut vals: Vec<u64> = Vec::new();
    let mut k = 0u64;
    for (ins, a) in seg.iter().zip(&mut na) {
        if let (Instr::Const { out, value, .. }, Instr::Const { value: va, .. }) = (ins, a) {
            if out.0 == 0 || absolute.get(out.0 as usize).copied().unwrap_or(false) {
                continue;
            }
            for j in 0..4 {
                vals.push(canon(&value[j]));
                va[j] = FE::from(VB + 4 * k + j as u64);
            }
            k += 1;
        }
    }
    let ga = compiler::emit_rows(&na, 0, 0).into_array();
    // Two multiply-rotate lanes (128 bits): a cache key over host-derived cells, PoC.
    let (mut h0, mut h1) = (0x9e37_79b9_7f4a_7c15u64, 0xc2b2_ae3d_27d4_eb4fu64);
    let mut mix = |v: u64| {
        h0 = (h0 ^ v).wrapping_mul(0xff51_afd7_ed55_8ccd).rotate_left(31);
        h1 = (h1 ^ v.rotate_left(23))
            .wrapping_mul(0xc4ce_b9fe_1a85_ec53)
            .rotate_left(27);
    };
    let mut rows = [0u32; NUM_CHIPS];
    for (c, g) in ga.iter().enumerate() {
        let (w, r) = (g.width, g.real_rows);
        rows[c] = r as u32;
        mix(r as u64 ^ ((c as u64) << 56));
        for row in 0..r {
            for col in 0..w {
                if !mask[c][col] {
                    mix(canon(&g.data[row * w + col]));
                }
            }
        }
    }
    let h = ((h0 as u128) << 64) | h1 as u128;
    let mut words = vec![a_lo, b3 as u64, b2 as u64];
    words.extend_from_slice(&ext);
    words.extend_from_slice(&vals);
    (h, words, rows)
}

/// PoC (piece 5 on the card): the page order the prover applies to level 1, set by the walk's
/// thread once the program is paged and read by the fill to gather the records the same way.
static PAGED: Mutex<Option<Arc<Vec<Vec<u32>>>>> = Mutex::new(None);
/// PoC A/B arm: derive the order but leave level 1 in emission order (prices the schedule alone).
const SCHEDULE_ONLY: bool = false;

/// PoC: level 1's program paged in place of its emission order, from the census marks its walk
/// recorded: every chip's real rows placed by the host layout, except `B3L` (kept in emission
/// order: its head values come from the lean fill in emission order). The order is kept for
/// [`page_records`]. Returns the seconds of the schedule, layout + order, and the permute.
pub(crate) fn page_program(
    program: &mut compiler::LfmProgram,
    marks: Vec<(usize, &'static str, bool)>,
) -> Result<(f64, f64, f64), String> {
    let t = Instant::now();
    let rom: Rom = Mutex::new(HashMap::new());
    let mask = mult_mask();
    let instrs = std::mem::take(&mut program.instrs);
    let d = schedule_from(instrs, marks, 0.0, 0.0, &rom, &mask, false);
    let d = match d {
        Ok(d) => d,
        Err(e) => return Err(format!("paged level 1: {e}")),
    };
    let Derived { sched, instrs, .. } = d;
    program.instrs = instrs;
    let sched_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let romv: HashMap<u128, Arc<Body>> = rom
        .into_inner()
        .unwrap()
        .into_iter()
        .filter_map(|(k, v)| v.map(|b| (k, b)))
        .collect();
    let pages = layout(&sched.entries, &romv);
    let mut order = page_order(&sched.entries, &romv, &pages, &sched.seg_body);
    order[compiler::chip::B3L] = (0..order[compiler::chip::B3L].len() as u32).collect();
    let order_s = t.elapsed().as_secs_f64();
    if SCHEDULE_ONLY {
        return Ok((sched_s, order_s, 0.0));
    }
    let t = Instant::now();
    let groups = std::mem::replace(
        &mut program.groups,
        compiler::emit_rows(&[], 0, 0).take_groups(),
    );
    let arr = groups.into_array_owned();
    let paged: Vec<compiler::ColumnGroup> = arr
        .into_par_iter()
        .enumerate()
        .map(|(c, g)| {
            if c == compiler::chip::B3L || g.real_rows == 0 {
                g
            } else {
                permute_group(&g, &order[c])
            }
        })
        .collect();
    let paged: [compiler::ColumnGroup; NUM_CHIPS] =
        paged.try_into().unwrap_or_else(|_| panic!("13 groups"));
    program.groups = compiler::LfmColumnGroups::from_array(paged);
    *PAGED.lock().unwrap() = Some(Arc::new(order));
    Ok((sched_s, order_s, t.elapsed().as_secs_f64()))
}

/// PoC (two cards): a compiled level-1 range leaf paged as the closed level 1 is: the order
/// [`order_fast`] derives from the census marks of its walk, every chip's real rows taken through
/// it exactly as `compiler::join_slices_paged` does (a chip whose order does not cover its real
/// rows, or of no width, is kept). `keep`: hold the order for [`page_records`] (the prover; a
/// verifier passes false).
pub(crate) fn page_compiled(
    program: &mut compiler::LfmProgram,
    marks: &[(usize, &'static str, bool)],
    keep: bool,
) -> Result<f64, String> {
    let t = Instant::now();
    let order = order_fast(&program.instrs, marks, program.num_addrs)?;
    let groups = std::mem::replace(
        &mut program.groups,
        compiler::emit_rows(&[], 0, 0).take_groups(),
    );
    let arr = groups.into_array_owned();
    let paged: Vec<compiler::ColumnGroup> = arr
        .into_par_iter()
        .enumerate()
        .map(|(c, g)| {
            if g.width == 0 || order[c].len() != g.real_rows {
                g
            } else {
                permute_group(&g, &order[c])
            }
        })
        .collect();
    let paged: [compiler::ColumnGroup; NUM_CHIPS] =
        paged.try_into().unwrap_or_else(|_| panic!("13 groups"));
    program.groups = compiler::LfmColumnGroups::from_array(paged);
    if keep {
        *PAGED.lock().unwrap() = Some(Arc::new(order));
    }
    Ok(t.elapsed().as_secs_f64())
}

/// PoC (two cards, deferred paging): `program` paged by `order` into a new program: its
/// instructions copied, every chip's real rows taken through the order by
/// `compiler::join_slices_paged`'s rule (a chip the order does not cover, or of no width, kept).
pub(crate) fn paged_copy(
    program: &compiler::LfmProgram,
    order: &[Vec<u32>],
) -> compiler::LfmProgram {
    let arr = program.groups.as_array();
    let paged: Vec<compiler::ColumnGroup> = arr
        .into_par_iter()
        .enumerate()
        .map(|(c, g)| {
            if g.width == 0 || order[c].len() != g.real_rows {
                g.clone()
            } else {
                permute_group(g, &order[c])
            }
        })
        .collect();
    let paged: [compiler::ColumnGroup; NUM_CHIPS] =
        paged.try_into().unwrap_or_else(|_| panic!("13 groups"));
    compiler::LfmProgram {
        instrs: program.instrs.clone(),
        num_addrs: program.num_addrs,
        arena_schema: program.arena_schema.clone(),
        public_len: program.public_len,
        groups: compiler::LfmColumnGroups::from_array(paged),
        greedy_lean_tail: program.greedy_lean_tail,
        lean_tail: program.lean_tail,
    }
}

/// PoC: drop a kept order (a verifier has no records to gather).
pub(crate) fn clear_paged() {
    *PAGED.lock().unwrap() = None;
    *PAGED_INV.write().unwrap() = None;
}

/// PoC: keep `order` for [`page_records`].
pub(crate) fn set_paged(order: Arc<Vec<Vec<u32>>>) {
    *PAGED.lock().unwrap() = Some(order);
}

/// PoC lever (b): level 1's inverse page order (`inv[c][emission row]` = its paged row), keyed by
/// the address of the program's instruction buffer; the executor writes each record at its paged
/// row through it, so no gather follows the execution.
static PAGED_INV: RwLock<Option<(usize, Arc<Vec<Vec<u32>>>)>> = RwLock::new(None);
static INV_USED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// PoC: `order`'s inverse per chip (`order` is a permutation of each chip's real rows).
pub(crate) fn inverse(order: &[Vec<u32>]) -> Vec<Vec<u32>> {
    order
        .par_iter()
        .map(|o| {
            let mut inv = vec![0u32; o.len()];
            let at = inv.as_mut_ptr() as usize;
            o.par_iter()
                .enumerate()
                .with_min_len(1 << 14)
                .for_each(|(i, &e)| {
                    assert!((e as usize) < o.len());
                    // SAFETY: `o` is a permutation of 0..len, so every write is in bounds and the
                    // writes are to distinct cells.
                    unsafe { *(at as *mut u32).add(e as usize) = i as u32 };
                });
            inv
        })
        .collect()
}

/// PoC: keep `inv` for the execution of the program whose instructions start at `key`.
pub(crate) fn set_paged_inv(key: usize, inv: Arc<Vec<Vec<u32>>>) {
    *PAGED_INV.write().unwrap() = Some((key, inv));
}

/// PoC: the inverse page order for `instrs`' program, if it is level 1's paged program.
pub(crate) fn paged_inv(instrs: &[Instr]) -> Option<Arc<Vec<Vec<u32>>>> {
    let g = PAGED_INV.read().unwrap();
    match &*g {
        Some((k, inv)) if *k == instrs.as_ptr() as usize => {
            INV_USED.store(true, std::sync::atomic::Ordering::Relaxed);
            Some(Arc::clone(inv))
        }
        _ => None,
    }
}

/// PoC: the record row `slot` of `instr` moved to its paged row (B3L and PUBLIC stay put).
#[inline]
pub(crate) fn paged_slot(inv: &[Vec<u32>], instr: &Instr, slot: u32) -> u32 {
    use compiler::chip;
    let c = match instr {
        Instr::BaseAlu { .. } => chip::BALU,
        Instr::ExtAlu { .. } => chip::XALU,
        Instr::Select { .. } => chip::SELECT,
        Instr::BitDec { .. } => chip::BITDEC,
        Instr::Mux { .. } => chip::MUX,
        Instr::Hint { .. } => chip::HINT,
        Instr::Pack { .. } | Instr::Unpack { .. } => chip::LANES,
        _ => return slot,
    };
    inv[c][slot as usize]
}

/// PoC: level 1's records gathered by the order [`page_program`] kept (taken: once a prove).
pub(crate) fn page_records(records: &mut super::executor::LfmRecords) -> f64 {
    let Some(order) = PAGED.lock().unwrap().take() else {
        return 0.0;
    };
    let t = Instant::now();
    *PAGED_INV.write().unwrap() = None;
    if INV_USED.swap(false, std::sync::atomic::Ordering::Relaxed) {
        // The executor wrote every paged chip's records at its paged row; PUBLIC (52 rows) only.
        let o = &order[compiler::chip::PUBLIC];
        if !o.is_empty() && records.public.len() == o.len() {
            records.public = o.iter().map(|&i| records.public[i as usize]).collect();
        }
        return t.elapsed().as_secs_f64();
    }
    fn gather<T: Clone + Send + Sync>(v: &mut Vec<T>, o: &[u32]) {
        if !o.is_empty() && v.len() == o.len() {
            let g: Vec<T> = o.par_iter().map(|&i| v[i as usize].clone()).collect();
            *v = g;
        }
    }
    use compiler::chip;
    rayon::scope(|s| {
        s.spawn(|_| gather(&mut records.balu, &order[chip::BALU]));
        s.spawn(|_| gather(&mut records.xalu, &order[chip::XALU]));
        s.spawn(|_| gather(&mut records.select, &order[chip::SELECT]));
        s.spawn(|_| gather(&mut records.lanes, &order[chip::LANES]));
        s.spawn(|_| gather(&mut records.hint, &order[chip::HINT]));
        s.spawn(|_| gather(&mut records.public, &order[chip::PUBLIC]));
        s.spawn(|_| gather(&mut records.mux, &order[chip::MUX]));
    });
    *PAGED_BITDEC.lock().unwrap() = Some(Arc::clone(&order));
    t.elapsed().as_secs_f64()
}

/// PoC: the order `LFM_BITDEC`'s values take once folded to one word a row (one 8-byte gather
/// instead of a 66-cell one), taken by `chip_records::LfmChipValues::take`.
static PAGED_BITDEC: Mutex<Option<Arc<Vec<Vec<u32>>>>> = Mutex::new(None);

/// PoC: `values` (BITDEC's, one word a row) gathered by the kept order, if any.
pub(crate) fn page_bitdec_values(values: Vec<u64>) -> Vec<u64> {
    match PAGED_BITDEC.lock().unwrap().take() {
        Some(order) if order[compiler::chip::BITDEC].len() == values.len() => order
            [compiler::chip::BITDEC]
            .par_iter()
            .map(|&i| values[i as usize])
            .collect(),
        _ => values,
    }
}

/// `group`'s real rows placed by `order` (`order[i]` = the source row of row `i`), padding rows
/// copied as they are.
pub(crate) fn permute_group(group: &compiler::ColumnGroup, order: &[u32]) -> compiler::ColumnGroup {
    let w = group.width;
    let mut data = Vec::with_capacity(group.data.len());
    // SAFETY-free form: fill every cell (the real part by gather, the padding by copy).
    data.resize(group.data.len(), FE::zero());
    let real = order.len() * w;
    data[..real]
        .par_chunks_mut(w.max(1))
        .zip(order.par_iter())
        .for_each(|(out, &o)| {
            let o = o as usize * w;
            out.copy_from_slice(&group.data[o..o + w]);
        });
    data[real..].copy_from_slice(&group.data[real..]);
    compiler::ColumnGroup {
        width: w,
        real_rows: group.real_rows,
        padded_rows: group.padded_rows,
        data,
    }
}

/// `group`'s columns with its real rows taken through `order` (the paged form of
/// `wlfm::group_columns_tiled_par`: tiles of rows, each tile writing its rows of every column),
/// zero padded to `padded_rows`.
pub(crate) fn columns_paged(group: &compiler::ColumnGroup, order: &[u32]) -> Vec<Vec<FE>> {
    const TILE: usize = 1 << 12;
    let (w, real, padded) = (group.width, order.len(), group.padded_rows);
    if w == 0 {
        return Vec::new();
    }
    let mut columns: Vec<Vec<FE>> = (0..w).map(|_| vec![FE::zero(); padded]).collect();
    let mut tiles: Vec<Vec<&mut [FE]>> = (0..real.div_ceil(TILE))
        .map(|_| Vec::with_capacity(w))
        .collect();
    for column in columns.iter_mut() {
        for (t, cells) in column[..real].chunks_mut(TILE).enumerate() {
            tiles[t].push(cells);
        }
    }
    tiles.into_par_iter().enumerate().for_each(|(t, mut outs)| {
        let rows = &order[t * TILE..((t + 1) * TILE).min(real)];
        for (i, &r) in rows.iter().enumerate() {
            let row = &group.data[r as usize * w..(r as usize + 1) * w];
            for (column, out) in outs.iter_mut().enumerate() {
                out[i] = row[column];
            }
        }
    });
    columns
}

#[cfg(test)]
/// The level-1 program as the PROVER builds it (production emission, the parallel compile, the
/// admission validator in emission order), with its walk and compile seconds.
fn prover_program(
    elf: &[u8],
    statement: &crate::block_whir::OwnedBlockStatement,
) -> Result<(compiler::LfmProgram, f64, f64), String> {
    use crate::block_whir::BlockFormat;
    let format = BlockFormat::DEFAULT;
    let presets = super::whir_block::verifier_presets(format);
    let opts = presets.base_options.clone();
    let plan = super::levels::level_plan_with(
        elf.into(),
        &opts,
        &format,
        statement.view(),
        super::whir_block::PreparedRootsFrom::Commit,
        None,
        false,
    )?;
    let (program, _, (walk, compiled)) = plan.closed_block_program_marked_timed(true)?;
    super::validator::validate(&program).map_err(|e| format!("not admissible: {e:?}"))?;
    Ok((program, walk, compiled))
}

fn vm_hwm_kb() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM:"))
                .and_then(|l| l.split_whitespace().nth(1)?.parse().ok())
        })
        .unwrap_or(0)
}

fn pct(v: &mut [f64], q: f64) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if v.is_empty() {
        return 0.0;
    }
    v[((v.len() as f64 - 1.0) * q).round() as usize]
}

/// A level's evaluation, prepared: the bodies it uses, its entries, its pages and one point per
/// chip ([`eval_job`]); [`eval_jobs`] evaluates several levels at once on the caller's pool.
pub(crate) struct EvalJob {
    romv: HashMap<u128, Arc<Body>>,
    entries: Vec<Entry>,
    pages: Vec<Vec<Page>>,
    points: Vec<Vec<FEE>>,
    widths: Vec<usize>,
}

pub(crate) fn eval_job(d: &Derived, rom: &Rom, seed: u64) -> EvalJob {
    let romg = rom.lock().unwrap();
    let romv: HashMap<u128, Arc<Body>> = d
        .sched
        .entries
        .iter()
        .map(|e| (e.body, romg[&e.body].clone().expect("a used body is held")))
        .collect();
    drop(romg);
    let entries = d.sched.entries.clone();
    let pages = layout(&entries, &romv);
    let real = compiler::emit_rows(&d.instrs, 0, 0).take_groups();
    let real = real.as_array();
    EvalJob {
        points: (0..NUM_CHIPS)
            .map(|c| random_point(log2_ceil(real[c].real_rows), seed ^ (c as u64 * 7919)))
            .collect(),
        widths: (0..NUM_CHIPS).map(|c| real[c].width).collect(),
        romv,
        entries,
        pages,
    }
}

/// Every level's layout and columns, all levels' chips as one parallel set: (layout ms, eval ms).
pub(crate) fn eval_jobs(jobs: &[EvalJob]) -> (f64, f64, Vec<Vec<Vec<FEE>>>) {
    let t = Instant::now();
    let _pages: Vec<Vec<Vec<Page>>> = jobs
        .par_iter()
        .map(|j| layout(&j.entries, &j.romv))
        .collect();
    let lay = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    let tasks: Vec<(usize, usize)> = (0..jobs.len())
        .flat_map(|j| (0..NUM_CHIPS).map(move |c| (j, c)))
        .collect();
    let flat: Vec<Vec<FEE>> = tasks
        .par_iter()
        .map(|&(j, c)| {
            let jb = &jobs[j];
            if jb.pages[c].is_empty() {
                vec![FEE::zero(); jb.widths[c]]
            } else {
                eval_chip(
                    c,
                    &jb.entries,
                    &jb.pages[c],
                    &jb.romv,
                    &jb.points[c],
                    jb.widths[c],
                )
            }
        })
        .collect();
    let ev = t.elapsed().as_secs_f64() * 1e3;
    let mut out: Vec<Vec<Vec<FEE>>> = Vec::new();
    for (k, v) in flat.into_iter().enumerate() {
        if k % NUM_CHIPS == 0 {
            out.push(Vec::new());
        }
        out.last_mut().unwrap().push(v);
    }
    (lay, ev, out)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn statement_of(path: &std::path::Path) -> crate::block_whir::OwnedBlockStatement {
        let bytes = std::fs::read(path).expect("proof file");
        use crate::lfm::levels_file::BlockLevelsFile as F;
        let (_, f) = F::from_fixed_published(&bytes, None)
            .or_else(|_| F::from_published(&bytes, None))
            .or_else(|_| F::from_range_published(&bytes, None))
            .expect("a block file");
        let mut s = f.statement;
        s.split = None;
        s
    }

    /// A job file's statement and, for a two-card range file, its leaf map.
    fn statement_and_map(
        path: &std::path::Path,
    ) -> (
        crate::block_whir::OwnedBlockStatement,
        Option<super::super::cluster_levels::LeafMap>,
    ) {
        let bytes = std::fs::read(path).expect("proof file");
        use crate::lfm::levels_file::BlockLevelsFile as F;
        if let Ok((c, f)) = F::from_range_published(&bytes, None) {
            let map = super::super::cluster_levels::range_file_map(
                f.statement.groups.len(),
                &f.last_level,
                c,
            )
            .expect("the range file's leaf map");
            return (f.statement, Some(map));
        }
        (statement_of(path), None)
    }

    /// A job's statement in two-card form: a range file's own statement, or a one-card file's
    /// statement with its DECODE group in the order the two-card files state their terminal
    /// range's page group ([`two_card_groups`]; the table names from the statement's counts, as
    /// the verifier derives them).
    fn two_card_statement(
        elf: &[u8],
        path: &std::path::Path,
    ) -> crate::block_whir::OwnedBlockStatement {
        let (mut st, map) = statement_and_map(path);
        if map.is_some() {
            return st;
        }
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let parsed = executor::elf::Elf::load(elf).expect("elf");
        let counts = crate::block_whir::frame_counts(
            st.view(),
            &mut || crate::tables::trace_builder::Traces::page_configs_from_elf(&parsed),
            &format,
            &mut |_| {},
        )
        .expect("frame counts");
        let names = crate::table_names(&counts.families(&st.table_counts));
        st.groups = two_card_groups(std::mem::take(&mut st.groups), &names);
        st
    }

    /// A job's level-1 programs scheduled against `rom`: a one-card file's closed level 1, or a
    /// two-card range file's range leaves (its own leaf map); and the plan's prepared stacks.
    fn close_job(
        elf: &[u8],
        path: &std::path::Path,
        rom: &Rom,
        mask: &[Vec<bool>; NUM_CHIPS],
    ) -> (Vec<Derived>, String) {
        let (st, map) = statement_and_map(path);
        match map {
            None => (
                vec![schedule_of(elf, &st, rom, mask, true).expect("schedule_of")],
                PREP_DUMP.with(|d| d.borrow().clone()),
            ),
            Some(map) => schedule_range_leaves(elf, &st, &map, rom, mask).expect("range leaves"),
        }
    }

    pub(crate) struct Out {
        pub(crate) block: u64,
        pub(crate) line: String,
        pub(crate) eval12_ms: f64,
        pub(crate) eval1_ms: f64,
        pub(crate) lay_ms: f64,
        pub(crate) ew: u64,
        pub(crate) pages: u64,
        pub(crate) ok: bool,
    }

    /// The whole run of one block: schedule, check, faults, timing.
    fn one_block(
        block: u64,
        elf: &[u8],
        path: &std::path::Path,
        rom: &Rom,
        mask: &[Vec<bool>; NUM_CHIPS],
        gate: &RwLock<()>,
        pools: &(rayon::ThreadPool, rayon::ThreadPool),
        hier: bool,
    ) -> Out {
        let st = statement_of(path);
        let heavy = gate.read().unwrap();
        let d = schedule_of(elf, &st, rom, mask, hier).expect("schedule_of");
        drop(heavy);
        evaluate(&block.to_string(), block, &d, rom, mask, gate, pools)
    }

    /// Evaluates every non-multiplicity column of `d`'s program at one random point per chip from
    /// the bodies and the schedule, against the program's own compiled rows; the four faults; the
    /// timing (12 threads, 1 thread, layout). `tag` names the program in the printed line.
    pub(crate) fn evaluate(
        tag: &str,
        block: u64,
        d: &Derived,
        rom: &Rom,
        mask: &[Vec<bool>; NUM_CHIPS],
        gate: &RwLock<()>,
        pools: &(rayon::ThreadPool, rayon::ThreadPool),
    ) -> Out {
        let heavy = gate.read().unwrap();
        let romg = rom.lock().unwrap();
        let romv: HashMap<u128, Arc<Body>> = d
            .sched
            .entries
            .iter()
            .map(|e| (e.body, romg[&e.body].clone().expect("a used body is held")))
            .collect();
        drop(romg);
        let entries = &d.sched.entries;
        let pages = layout(entries, &romv);
        let real = compiler::emit_rows(&d.instrs, 0, 0).take_groups();
        let real = real.as_array();
        // Per segment, its first row per chip.
        let mut seg_first: Vec<Vec<usize>> =
            (0..NUM_CHIPS).map(|_| Vec::with_capacity(d.segs)).collect();
        let mut at = [0usize; NUM_CHIPS];
        for h in &d.sched.seg_body {
            let b = &romv[h];
            for c in 0..NUM_CHIPS {
                seg_first[c].push(at[c]);
                at[c] += b.rows[c] as usize;
            }
        }
        for c in 0..NUM_CHIPS {
            assert_eq!(at[c], real[c].real_rows, "{block}: chip {c} rows");
            assert_eq!(d.sched.rows[c], real[c].real_rows);
            let paged: u64 = pages[c].iter().map(|p| 1u64 << (p.k + p.d)).sum();
            assert_eq!(paged as usize, real[c].real_rows);
        }
        let points: Vec<Vec<FEE>> = (0..NUM_CHIPS)
            .map(|c| random_point(log2_ceil(real[c].real_rows), block ^ (c as u64 * 7919)))
            .collect();
        let refs: Vec<Vec<FEE>> = (0..NUM_CHIPS)
            .map(|c| {
                reference_chip(
                    c,
                    real[c],
                    &seg_first[c],
                    entries,
                    &pages[c],
                    &points[c],
                    &mask[c],
                )
            })
            .collect();
        let widths: Vec<usize> = (0..NUM_CHIPS).map(|c| real[c].width).collect();
        let eval_all = |pages: &[Vec<Page>], entries: &[Entry], romv: &HashMap<u128, Arc<Body>>| {
            (0..NUM_CHIPS)
                .into_par_iter()
                .map(|c| {
                    if pages[c].is_empty() {
                        vec![FEE::zero(); widths[c]]
                    } else {
                        eval_chip(c, entries, &pages[c], romv, &points[c], widths[c])
                    }
                })
                .collect::<Vec<_>>()
        };
        let diff = |got: &[Vec<FEE>]| -> (usize, usize) {
            let (mut eq, mut n) = (0, 0);
            for c in 0..NUM_CHIPS {
                if real[c].real_rows == 0 {
                    continue;
                }
                for col in 0..widths[c] {
                    if mask[c][col] {
                        continue;
                    }
                    n += 1;
                    if got[c][col] == refs[c][col] {
                        eq += 1;
                    }
                }
            }
            (eq, n)
        };
        let got = eval_all(&pages, entries, &romv);
        let (eq, ncols) = diff(&got);
        let mut bad_chips = Vec::new();
        for c in 0..NUM_CHIPS {
            let b = (0..widths[c])
                .filter(|&col| !mask[c][col] && got[c][col] != refs[c][col])
                .count();
            if b > 0 {
                bad_chips.push(format!("{}:{b}", CHIP_NAMES[c]));
            }
        }
        // Faults.
        let refused = |got: &[Vec<FEE>]| {
            let (e, n) = diff(got);
            format!(
                "{} cols differ -> {}",
                n - e,
                if e < n { "REFUSED" } else { "ACCEPTED" }
            )
        };
        // (1) a body cell: the first non-mult constant cell of the largest entry's body, +1.
        let big = (0..entries.len())
            .max_by_key(|&i| romv[&entries[i].body].cells() * entries[i].count as usize)
            .unwrap();
        let f_cell = {
            let mut rv = romv.clone();
            let b = &romv[&entries[big].body];
            let mut nb = Body {
                rows: b.rows,
                width: b.width,
                cst: b.cst.clone(),
                word: b.word.clone(),
                n_words: b.n_words,
                val0: b.val0,
                n_instrs: b.n_instrs,
                label: b.label,
            };
            let c = (0..NUM_CHIPS).find(|&c| nb.rows[c] > 0).unwrap();
            let col = (0..nb.width[c]).find(|&col| !mask[c][col]).unwrap();
            nb.cst[c][col] += FE::one();
            rv.insert(entries[big].body, Arc::new(nb));
            refused(&eval_all(&pages, entries, &rv))
        };
        // (2) a repeat count: the first entry with count >= 2 loses one repeat.
        let f_count = match entries.iter().position(|e| e.count >= 2) {
            Some(i) => {
                let mut es = entries.clone();
                es[i].count -= 1;
                let p2 = layout(&es, &romv);
                refused(&eval_all(&p2, &es, &romv))
            }
            None => "no entry with 2 repeats".into(),
        };
        // (3) a page base: the largest chip's first two pages of different pieces swap offsets.
        let f_base = {
            let c = (0..NUM_CHIPS).max_by_key(|&c| pages[c].len()).unwrap();
            let mut p2 = pages.clone();
            let pc = &mut p2[c];
            let i = (1..pc.len()).find(|&i| {
                pc[i].k + pc[i].d == pc[0].k + pc[0].d
                    && (entries[pc[i].e as usize].body != entries[pc[0].e as usize].body
                        || pc[i].start != pc[0].start)
            });
            match i {
                Some(i) => {
                    let o = pc[0].offset;
                    pc[0].offset = pc[i].offset;
                    pc[i].offset = o;
                    refused(&eval_all(&p2, entries, &romv))
                }
                None => {
                    pc[0].offset += 1u64 << (pc[0].k + pc[0].d);
                    refused(&eval_all(&p2, entries, &romv))
                }
            }
        };
        // (4) a context word: the first entry with an outside word, its base + 1.
        let f_word = match entries.iter().position(|e| e.base.len() > W_EXT0 as usize) {
            Some(i) => {
                let mut es = entries.clone();
                es[i].base[W_EXT0 as usize] += 1;
                refused(&eval_all(&pages, &es, &romv))
            }
            None => "no outside word".into(),
        };
        // (5) a value slot (rule 1): the first entry whose body has a value word, that word + 1.
        let f_value = match entries
            .iter()
            .position(|e| romv[&e.body].val0 < romv[&e.body].n_words)
        {
            Some(i) => {
                let mut es = entries.clone();
                let w = romv[&es[i].body].val0 as usize;
                es[i].base[w] = es[i].base[w].wrapping_add(1);
                refused(&eval_all(&pages, &es, &romv))
            }
            None => "no value word".into(),
        };
        drop(heavy);
        // Timing: exclusive, 12 threads then 1 thread, three runs each, best.
        let timed = gate.write().unwrap();
        let mut t12 = f64::MAX;
        let mut t1 = f64::MAX;
        for _ in 0..3 {
            let t = Instant::now();
            let g = pools.0.install(|| eval_all(&pages, entries, &romv));
            t12 = t12.min(t.elapsed().as_secs_f64() * 1e3);
            assert_eq!(diff(&g).0, eq);
        }
        for _ in 0..2 {
            let t = Instant::now();
            let g = pools.1.install(|| eval_all(&pages, entries, &romv));
            t1 = t1.min(t.elapsed().as_secs_f64() * 1e3);
            assert_eq!(diff(&g).0, eq);
        }
        // The layout itself (host derives it from the schedule): timed apart.
        let t = Instant::now();
        let _ = pools.0.install(|| layout(entries, &romv));
        let lay_ms = t.elapsed().as_secs_f64() * 1e3;
        drop(timed);
        let npages: u64 = pages.iter().map(|p| p.len() as u64).sum();
        let used_instrs: u64 = romv.values().map(|b| b.n_instrs as u64).sum();
        let used_cells: u64 = romv.values().map(|b| b.cells() as u64).sum();
        let ew = entries.len() as u64 + d.words_total;
        let ok = eq == ncols;
        let line = format!(
            "DBH BLOCK {tag}: instrs {} segs {} | entries {} words {} E+W {ew} pages {npages} | \
             bodies used {} ({used_instrs} instrs, {used_cells} cells) new {} ({} instrs) | \
             cols equal {eq} / {ncols} {} | eval 12thr {t12:.2} ms 1thr {t1:.2} ms layout {lay_ms:.2} ms | \
             derive: plan {:.2}s emit {:.2}s tpl+sched {:.2}s | faults: body-cell {f_cell}; count {f_count}; \
             page-base {f_base}; context-word {f_word}; value-slot {f_value} | bad {}",
            d.instrs.len(),
            d.segs,
            entries.len(),
            d.words_total,
            romv.len(),
            d.new_bodies,
            d.new_instrs,
            if ok { "PASS" } else { "FAIL" },
            d.plan_s,
            d.emit_s,
            d.tpl_s,
            bad_chips.join(",")
        );
        println!("{line}");
        if tag == block.to_string() {
            println!(
                "DBH PREPARED {block}: {}",
                PREP.with(|x| x.borrow().clone())
            );
        }
        Out {
            block,
            line,
            eval12_ms: t12,
            eval1_ms: t1,
            lay_ms,
            ew,
            pages: npages,
            ok,
        }
    }

    /// `DBH_JOBS`: lines `block<TAB>elf<TAB>proof`. `DBH_WORKERS` (default 3).
    #[test]
    #[ignore = "design B host evaluator: needs DBH_JOBS; box CPU only"]
    fn designb_host_eval() {
        let jobs = std::fs::read_to_string(std::env::var("DBH_JOBS").expect("DBH_JOBS")).unwrap();
        let workers: usize = std::env::var("DBH_WORKERS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(3);
        let jobs: Vec<(u64, String, String)> = jobs
            .lines()
            .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
            .map(|l| {
                let f: Vec<&str> = l.split('\t').collect();
                (f[0].parse().unwrap(), f[1].to_string(), f[2].to_string())
            })
            .collect();
        let mask = mult_mask();
        // `DBH_FLAT=1`: the innermost-scope schedule only (no scope is one entry).
        let hier = std::env::var("DBH_FLAT").map_or(true, |v| v != "1");
        let evaluated: Vec<String> = (0..NUM_CHIPS)
            .map(|c| {
                format!(
                    "{} {}/{}",
                    CHIP_NAMES[c],
                    mask[c].iter().filter(|m| !**m).count(),
                    mask[c].len()
                )
            })
            .collect();
        println!(
            "DBH COLUMNS evaluated (non-multiplicity / all): {}",
            evaluated.join(", ")
        );
        let rom: Rom = Mutex::new(HashMap::new());
        let gate = RwLock::new(());
        let pools = (
            rayon::ThreadPoolBuilder::new()
                .num_threads(12)
                .build()
                .unwrap(),
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .unwrap(),
        );
        let elfs: Mutex<HashMap<String, Arc<Vec<u8>>>> = Mutex::new(HashMap::new());
        let next = std::sync::atomic::AtomicUsize::new(0);
        let outs = Mutex::new(Vec::new());
        std::thread::scope(|sc| {
            for _ in 0..workers {
                sc.spawn(|| {
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        if i >= jobs.len() {
                            break;
                        }
                        let (block, elf, proof) = &jobs[i];
                        let elf = {
                            let mut m = elfs.lock().unwrap();
                            m.entry(elf.clone())
                                .or_insert_with(|| Arc::new(std::fs::read(elf).expect("elf")))
                                .clone()
                        };
                        let o = one_block(
                            *block,
                            &elf,
                            std::path::Path::new(proof),
                            &rom,
                            &mask,
                            &gate,
                            &pools,
                            hier,
                        );
                        outs.lock().unwrap().push(o);
                    }
                });
            }
        });
        let outs = outs.into_inner().unwrap();
        let r = rom.lock().unwrap();
        let held: Vec<&Arc<Body>> = r.values().flatten().collect();
        let rom_instrs: u64 = held.iter().map(|b| b.n_instrs as u64).sum();
        let rom_cells: u64 = held.iter().map(|b| b.cells() as u64).sum();
        let mut e12: Vec<f64> = outs.iter().map(|o| o.eval12_ms).collect();
        let mut e1: Vec<f64> = outs.iter().map(|o| o.eval1_ms).collect();
        let mut ew: Vec<f64> = outs.iter().map(|o| o.ew as f64).collect();
        let mut pg: Vec<f64> = outs.iter().map(|o| o.pages as f64).collect();
        let fails: Vec<u64> = outs.iter().filter(|o| !o.ok).map(|o| o.block).collect();
        println!(
            "DBH SUMMARY blocks {} pass {} fail {:?} | eval 12thr ms p50 {:.2} p90 {:.2} max {:.2} | \
             1thr ms p50 {:.2} p90 {:.2} max {:.2} | E+W p50 {:.0} p90 {:.0} max {:.0} | pages p50 {:.0} \
             p90 {:.0} max {:.0} | ROM bodies {} instrs {rom_instrs} cells {rom_cells} ({:.1} MB) | VmHWM {} MB",
            outs.len(),
            outs.len() - fails.len(),
            fails,
            pct(&mut e12, 0.5),
            pct(&mut e12, 0.9),
            pct(&mut e12, 1.0),
            pct(&mut e1, 0.5),
            pct(&mut e1, 0.9),
            pct(&mut e1, 1.0),
            pct(&mut ew, 0.5),
            pct(&mut ew, 0.9),
            pct(&mut ew, 1.0),
            pct(&mut pg, 0.5),
            pct(&mut pg, 0.9),
            pct(&mut pg, 1.0),
            held.len(),
            rom_cells as f64 * 12.0 / 1e6,
            vm_hwm_kb() / 1024,
        );
        assert!(
            fails.is_empty(),
            "blocks whose evaluation differs: {fails:?}"
        );
    }

    /// Piece 5, the binding check on the prover's own rows. Per job: the host schedule and layout,
    /// the PROVER's level-1 program (production walk, parallel compile, validator), its rows checked
    /// equal to the host's emission rows, permuted by the page order, and the host evaluation
    /// compared with the MLE of the prover's paged columns at a random point per chip (every
    /// non-multiplicity column). Two controls: the prover's UNPAGED columns must differ from the
    /// host's evaluation, and the admission validator is run on the paged program (B3L check 10
    /// reads the tag as the row ordinal). Prints the prover-side costs of paging.
    #[test]
    #[ignore = "design B piece 5 (paged level 1): needs DBH_JOBS; box CPU only"]
    fn designb_paged() {
        let jobs = read_jobs();
        let mask = mult_mask();
        let rom: Rom = Mutex::new(HashMap::new());
        let mut fails = Vec::new();
        for (block, elf_path, proof) in &jobs {
            let block = *block;
            let elf = std::fs::read(elf_path).expect("elf");
            let st = statement_of(std::path::Path::new(proof));
            let d = schedule_of(&elf, &st, &rom, &mask, false).expect("schedule_of");
            let romg = rom.lock().unwrap();
            let romv: HashMap<u128, Arc<Body>> = d
                .sched
                .seg_body
                .iter()
                .map(|h| (*h, romg[h].clone().expect("a used body is held")))
                .collect();
            drop(romg);
            let entries = &d.sched.entries;
            let t = Instant::now();
            let pages = layout(entries, &romv);
            let lay_ms = t.elapsed().as_secs_f64() * 1e3;
            let t = Instant::now();
            let order = page_order(entries, &romv, &pages, &d.sched.seg_body);
            let ord_ms = t.elapsed().as_secs_f64() * 1e3;
            let t = Instant::now();
            let (program, walk, compiled) = prover_program(&elf, &st).expect("prover program");
            let prog_s = t.elapsed().as_secs_f64();
            // (1) The prover's rows in emission order equal the host's emission rows.
            let mut host_rows = compiler::emit_rows(&d.instrs, 0, 0);
            let host_rows = host_rows.take_groups();
            let ha = host_rows.as_array();
            let pa = program.groups.as_array();
            let mut same_chips = 0;
            for c in 0..NUM_CHIPS {
                let (h, p) = (ha[c], pa[c]);
                let n = h.real_rows * h.width;
                if h.real_rows == p.real_rows && h.width == p.width && h.data[..n] == p.data[..n] {
                    same_chips += 1;
                }
            }
            // Every order is a permutation of the chip's real rows.
            for c in 0..NUM_CHIPS {
                assert_eq!(order[c].len(), pa[c].real_rows, "{block}: chip {c} order");
                let mut seen = vec![false; order[c].len()];
                for &o in &order[c] {
                    assert!(
                        !std::mem::replace(&mut seen[o as usize], true),
                        "{block}: chip {c} row twice"
                    );
                }
            }
            // (2) The prover's columns paged.
            let t = Instant::now();
            let paged: Vec<compiler::ColumnGroup> = (0..NUM_CHIPS)
                .map(|c| permute_group(pa[c], &order[c]))
                .collect();
            let perm_ms = t.elapsed().as_secs_f64() * 1e3;
            let pad_nonzero: usize = (0..NUM_CHIPS)
                .map(|c| {
                    let g = &paged[c];
                    g.data[g.real_rows * g.width..]
                        .iter()
                        .filter(|v| **v != FE::zero())
                        .count()
                })
                .sum();
            // (3) Host evaluation against the MLE of the prover's paged (and unpaged) columns.
            let points: Vec<Vec<FEE>> = (0..NUM_CHIPS)
                .map(|c| random_point(log2_ceil(pa[c].real_rows), block ^ (c as u64 * 7919) ^ 0x5a))
                .collect();
            let mle = |g: &compiler::ColumnGroup, r: &[FEE]| -> Vec<FEE> {
                let eq = multilinear::eq::eq_evals(r);
                let w = g.width;
                (0..w)
                    .into_par_iter()
                    .map(|col| {
                        let mut acc = FEE::zero();
                        for i in 0..g.real_rows {
                            let v = &g.data[i * w + col];
                            if *v != FE::zero() {
                                acc += v * &eq[i];
                            }
                        }
                        acc
                    })
                    .collect()
            };
            let t = Instant::now();
            let host: Vec<Vec<FEE>> = (0..NUM_CHIPS)
                .into_par_iter()
                .map(|c| {
                    if pages[c].is_empty() {
                        vec![FEE::zero(); pa[c].width]
                    } else {
                        eval_chip(c, entries, &pages[c], &romv, &points[c], pa[c].width)
                    }
                })
                .collect();
            let eval_ms = t.elapsed().as_secs_f64() * 1e3;
            let (mut eq_paged, mut eq_unpaged, mut ncols) = (0usize, 0usize, 0usize);
            let mut bad = Vec::new();
            for c in 0..NUM_CHIPS {
                if pa[c].real_rows == 0 {
                    continue;
                }
                let got_p = mle(&paged[c], &points[c]);
                let got_u = mle(pa[c], &points[c]);
                let mut b = 0;
                for col in 0..pa[c].width {
                    if mask[c][col] {
                        continue;
                    }
                    ncols += 1;
                    if got_p[col] == host[c][col] {
                        eq_paged += 1;
                    } else {
                        b += 1;
                    }
                    if got_u[col] == host[c][col] {
                        eq_unpaged += 1;
                    }
                }
                if b > 0 {
                    bad.push(format!("{}:{b}", CHIP_NAMES[c]));
                }
            }
            // (3b) Fused-gather costs (what a production prover adds if it gathers in passes it
            // already makes): the build's row-major -> column transpose (`group_columns_tiled_par`,
            // the evaluated / packed prefix) in emission order vs through the page order; and a
            // records-sized buffer per chip (value words a row) copied in order vs gathered.
            let timing = std::env::var("DBH_TIME").is_ok_and(|v| v == "1");
            let mut fused = String::new();
            if timing {
                let vals: [usize; NUM_CHIPS] = [0, 4, 12, 17, 1, 4, 1, 1, 16, 4, 0, 0, 0];
                let best = |f: &dyn Fn()| {
                    let mut b = f64::MAX;
                    for _ in 0..3 {
                        let t = Instant::now();
                        f();
                        b = b.min(t.elapsed().as_secs_f64() * 1e3);
                    }
                    b
                };
                let tr_base = best(&|| {
                    for c in 0..NUM_CHIPS {
                        let g = pa[c];
                        std::hint::black_box(super::super::wlfm::group_columns_tiled_par(
                            &g.data,
                            g.width,
                            0..g.real_rows,
                            g.padded_rows,
                        ));
                    }
                });
                let tr_paged = best(&|| {
                    for c in 0..NUM_CHIPS {
                        std::hint::black_box(columns_paged(pa[c], &order[c]));
                    }
                });
                let bufs: Vec<Vec<u64>> = (0..NUM_CHIPS)
                    .map(|c| (0..(pa[c].real_rows * vals[c]) as u64).collect())
                    .collect();
                let rec_copy = best(&|| {
                    for c in 0..NUM_CHIPS {
                        let n = vals[c];
                        let mut out = vec![0u64; bufs[c].len()];
                        if n > 0 {
                            out.par_chunks_mut(n * 4096)
                                .zip(bufs[c].par_chunks(n * 4096))
                                .for_each(|(o, i)| o.copy_from_slice(i));
                        }
                        std::hint::black_box(out);
                    }
                });
                let rec_gather = best(&|| {
                    for c in 0..NUM_CHIPS {
                        let n = vals[c];
                        let mut out = vec![0u64; bufs[c].len()];
                        if n > 0 {
                            out.par_chunks_mut(n)
                                .zip(order[c].par_iter())
                                .for_each(|(o, &r)| {
                                    let r = r as usize * n;
                                    o.copy_from_slice(&bufs[c][r..r + n]);
                                });
                        }
                        std::hint::black_box(out);
                    }
                });
                fused = format!(
                    " | fused: prefix transpose {tr_base:.1} -> {tr_paged:.1} ms (+{:.1}), records copy \
                     {rec_copy:.1} -> gather {rec_gather:.1} ms (+{:.1})",
                    tr_paged - tr_base,
                    rec_gather - rec_copy
                );
            }
            // (4) Admission on the paged program.
            let rows: Vec<usize> = (0..NUM_CHIPS).map(|c| pa[c].real_rows).collect();
            let padded: Vec<usize> = (0..NUM_CHIPS).map(|c| pa[c].padded_rows).collect();
            let mut program = program;
            let arr: [compiler::ColumnGroup; NUM_CHIPS] =
                paged.try_into().unwrap_or_else(|_| panic!("13 groups"));
            program.groups = compiler::LfmColumnGroups::from_array(arr);
            let admitted = match super::super::validator::validate(&program) {
                Ok(()) => "admitted".to_string(),
                Err(e) => format!("refused {e:?}"),
            };
            let npages: usize = pages.iter().map(Vec::len).sum();
            let ok = eq_paged == ncols && same_chips == NUM_CHIPS && eq_unpaged < ncols;
            if !ok {
                fails.push(block);
            }
            println!(
                "PAGED BLOCK {block}: prover rows = host emission rows on {same_chips} / {NUM_CHIPS} chips | \
                 host eval = prover PAGED columns {eq_paged} / {ncols} {} | control: = UNPAGED columns \
                 {eq_unpaged} / {ncols} | bad {} | real rows {rows:?} padded {padded:?} pad nonzero cells \
                 {pad_nonzero} | entries {} pages {npages} | paged admission: {admitted} | costs: schedule \
                 (bridge: plan {:.3}s emit {:.3}s tpl {:.3}s) layout {lay_ms:.1} ms order {ord_ms:.1} ms \
                 permute prefix {perm_ms:.1} ms host eval {eval_ms:.1} ms | prover program {prog_s:.3}s \
                 (walk {walk:.3}s compile {compiled:.3}s){fused}",
                if eq_paged == ncols { "PASS" } else { "FAIL" },
                bad.join(","),
                entries.len(),
                d.plan_s,
                d.emit_s,
                d.tpl_s,
            );
        }
        assert!(
            fails.is_empty(),
            "blocks that fail the paged binding: {fails:?}"
        );
    }

    fn read_jobs() -> Vec<(u64, String, String)> {
        let jobs = std::fs::read_to_string(std::env::var("DBH_JOBS").expect("DBH_JOBS")).unwrap();
        jobs.lines()
            .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
            .map(|l| {
                let f: Vec<&str> = l.split('\t').collect();
                (f[0].parse().unwrap(), f[1].to_string(), f[2].to_string())
            })
            .collect()
    }

    /// Runs `f` on every job, `workers` at a time; results in job order.
    fn run_jobs<T: Send>(
        jobs: &[(u64, String, String)],
        workers: usize,
        f: &(dyn Fn(u64, &[u8], &std::path::Path) -> T + Sync),
    ) -> Vec<T> {
        let elfs: Mutex<HashMap<String, Arc<Vec<u8>>>> = Mutex::new(HashMap::new());
        let next = std::sync::atomic::AtomicUsize::new(0);
        let outs: Mutex<Vec<(usize, T)>> = Mutex::new(Vec::new());
        std::thread::scope(|sc| {
            for _ in 0..workers {
                sc.spawn(|| {
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        if i >= jobs.len() {
                            break;
                        }
                        let (block, elf, proof) = &jobs[i];
                        let elf = {
                            let mut m = elfs.lock().unwrap();
                            m.entry(elf.clone())
                                .or_insert_with(|| Arc::new(std::fs::read(elf).expect("elf")))
                                .clone()
                        };
                        let o = f(*block, &elf, std::path::Path::new(proof));
                        outs.lock().unwrap().push((i, o));
                    }
                });
            }
        });
        let mut v = outs.into_inner().unwrap();
        v.sort_by_key(|x| x.0);
        v.into_iter().map(|x| x.1).collect()
    }

    fn by_label(v: &[(&'static str, usize, u64)], top: usize) -> String {
        v.iter()
            .take(top)
            .map(|(l, n, i)| format!("{l}:{n}/{i}"))
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Held-out closure of the ROM: learn on the first `DBH_LEARN` jobs (default 60), then count
    /// per held-out job the bodies the frozen ROM lacks and their instructions (each new body once
    /// a block). `DBH_VALSLOTS=0` turns rule 1 (value slots) off. `DBH_WORKERS` (default 8).
    #[test]
    #[ignore = "design B ROM closure census: needs DBH_JOBS; box CPU only"]
    fn designb_host_close() {
        let jobs = read_jobs();
        let learn: usize = std::env::var("DBH_LEARN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(60)
            .min(jobs.len());
        let workers: usize = std::env::var("DBH_WORKERS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8);
        let slots = std::env::var("DBH_VALSLOTS").map_or(true, |v| v != "0");
        VALUE_SLOTS.store(slots, std::sync::atomic::Ordering::Relaxed);
        let mask = mult_mask();
        let rom: Rom = Mutex::new(HashMap::new());
        let t0 = Instant::now();
        println!(
            "DBH CLOSE value slots {slots}, learn {learn} of {} jobs",
            jobs.len()
        );
        let seen = Mutex::new(std::collections::BTreeSet::<String>::new());
        run_jobs(&jobs[..learn], workers, &|block, elf, path| {
            let st = statement_of(path);
            let d = schedule_of(elf, &st, &rom, &mask, true).expect("schedule_of");
            KINDS.with(|k| seen.lock().unwrap().extend(k.borrow().iter().cloned()));
            println!(
                "DBH LEARN {block}: instrs {} segs {} entries {} words {} new {} ({} instrs) | {}",
                d.instrs.len(),
                d.segs,
                d.sched.entries.len(),
                d.words_total,
                d.new_bodies,
                d.new_instrs,
                by_label(&d.new_by, 6)
            );
        });
        let frozen: HashMap<u128, Option<Arc<Body>>> = rom.lock().unwrap().clone();
        let held: Vec<&Arc<Body>> = frozen.values().flatten().collect();
        let mut fam: HashMap<&'static str, (usize, u64)> = HashMap::new();
        for b in &held {
            let e = fam.entry(b.label).or_default();
            e.0 += 1;
            e.1 += b.n_instrs as u64;
        }
        let mut fam: Vec<(&'static str, usize, u64)> =
            fam.into_iter().map(|(l, (n, i))| (l, n, i)).collect();
        fam.sort_by_key(|x| std::cmp::Reverse(x.2));
        let rom_instrs: u64 = held.iter().map(|b| b.n_instrs as u64).sum();
        let rom_cells: u64 = held.iter().map(|b| b.cells() as u64).sum();
        println!(
            "DBH ROM after learning: bodies {} instrs {rom_instrs} cells {rom_cells} ({:.1} MB at 12 B) | \
             learn {:.0}s | families {}",
            held.len(),
            rom_cells as f64 * 12.0 / 1e6,
            t0.elapsed().as_secs_f64(),
            by_label(&fam, 20)
        );
        let tested = run_jobs(&jobs[learn..], workers, &|block, elf, path| {
            let st = statement_of(path);
            let local: Rom = Mutex::new(frozen.clone());
            hook::POOL_MISSES.with(|m| m.borrow_mut().clear());
            hook::AFFINE_ZERO.with(|a| a.set((0, 0)));
            let d = schedule_of(elf, &st, &local, &mask, true).expect("schedule_of");
            let misses = hook::POOL_MISSES.with(|m| std::mem::take(&mut *m.borrow_mut()));
            let unseen: Vec<String> = KINDS.with(|k| {
                let s = seen.lock().unwrap();
                k.borrow()
                    .iter()
                    .filter(|x| !s.contains(*x))
                    .cloned()
                    .collect()
            });
            println!("DBH KINDS {block}: unseen in training {:?}", unseen);
            let mut mv: Vec<(String, u64)> = misses.into_iter().collect();
            mv.sort_by_key(|x| std::cmp::Reverse(x.1));
            let total: u64 = mv.iter().map(|x| x.1).sum();
            let (az, anz) = hook::AFFINE_ZERO.with(|a| a.get());
            println!(
                "DBH MISSES {block}: {total} (affines: zero constant skipped {az}, carried {anz}) | {}",
                mv.iter()
                    .take(8)
                    .map(|(k, n)| format!("{k}={n}"))
                    .collect::<Vec<_>>()
                    .join(" ")
            );
            if !d.new_detail.is_empty() {
                println!("DBH NEWBODIES {block}: {}", d.new_detail.join(" | "));
            }
            println!(
                "DBH TEST {block}: instrs {} entries {} words {} E+W {} new {} ({} instrs) | {}{}",
                d.instrs.len(),
                d.sched.entries.len(),
                d.words_total,
                d.sched.entries.len() as u64 + d.words_total,
                d.new_bodies,
                d.new_instrs,
                by_label(&d.new_by, 8),
                if d.new_instrs == 0 { " CLOSED" } else { "" }
            );
            (
                block,
                d.new_instrs,
                d.sched.entries.len() as u64 + d.words_total,
            )
        });
        let n = tested.len();
        let zero = tested.iter().filter(|t| t.1 == 0).count();
        let mut ni: Vec<f64> = tested.iter().map(|t| t.1 as f64).collect();
        let mut ew: Vec<f64> = tested.iter().map(|t| t.2 as f64).collect();
        let maxb = tested.iter().max_by_key(|t| t.1).map(|t| t.0).unwrap_or(0);
        let pass = n > 0 && zero * 100 >= 95 * n && pct(&mut ni.clone(), 1.0) <= 3000.0;
        println!(
            "DBH CLOSE SUMMARY value slots {slots}: tested {n}, closed (0 new) {zero} ({:.1} %) | new instrs p50 \
             {:.0} p90 {:.0} max {:.0} (block {maxb}) | E+W p50 {:.0} max {:.0} | {} | {:.0}s",
            100.0 * zero as f64 / n.max(1) as f64,
            pct(&mut ni, 0.5),
            pct(&mut ni, 0.9),
            pct(&mut ni, 1.0),
            pct(&mut ew, 0.5),
            pct(&mut ew, 1.0),
            if pass { "PASS" } else { "FAIL" },
            t0.elapsed().as_secs_f64()
        );
    }

    // ── Piece 7: the release ROM, enumerated from synthetic statements ──

    use crate::call_tables::{CallTable, KIND_RELATIONS, KindRelation};

    /// The call kinds a statement of this build can name.
    fn landed() -> Vec<CallTable> {
        CallTable::ALL
            .iter()
            .copied()
            .filter(|k| k.caps().is_some())
            .collect()
    }

    /// `kinds` closed under the rules between kinds (a table and what it needs or comes with).
    fn with_partners(kinds: &[CallTable]) -> Vec<CallTable> {
        let mut v = kinds.to_vec();
        loop {
            let n = v.len();
            for r in KIND_RELATIONS {
                let (a, b) = match *r {
                    KindRelation::OneWhenAny { table, of }
                    | KindRelation::SomeWhenAny { table, of } => (table, of),
                    KindRelation::Needs { table, needs } => (table, needs),
                };
                if v.contains(&a) || v.contains(&b) {
                    for k in [a, b] {
                        if !v.contains(&k) {
                            v.push(k);
                        }
                    }
                }
            }
            if v.len() == n {
                break;
            }
        }
        v.sort();
        v
    }

    /// A call table's height (log rows) in a synthetic statement at target `h`: a constant
    /// table's own, else `h` within the kind's cap (at least 1).
    fn call_height(k: CallTable, h: usize) -> usize {
        match k {
            CallTable::Sha256K => crate::tables::sha256_k::NUM_ROWS.trailing_zeros() as usize,
            CallTable::JumpdestStep => {
                crate::tables::jumpdest_step::NUM_ROWS.trailing_zeros() as usize
            }
            _ => h.clamp(1, k.caps().expect("landed").max_vars),
        }
    }

    /// A synthetic 128 statement for the ROM enumeration: a small base mix (`base`: family, log
    /// rows), plus one table of each of `calls` at `call_height(_, h)`. `alone`: every call table
    /// in a group of its own after the packed rest; else all packed as the prover packs.
    fn synth(
        elf: &[u8],
        base: &[(&str, usize)],
        calls: &[CallTable],
        h: usize,
        alone: bool,
    ) -> Result<crate::block_whir::OwnedBlockStatement, String> {
        let rows: Vec<(String, usize, usize)> = base
            .iter()
            .map(|&(f, r)| (f.to_string(), r, 1))
            .chain(
                calls
                    .iter()
                    .map(|&k| (k.name().to_string(), call_height(k, h), 1)),
            )
            .collect();
        let alone_f: Vec<String> = if alone {
            calls.iter().map(|k| k.name().to_string()).collect()
        } else {
            Vec::new()
        };
        synth_rows(elf, &rows, &alone_f)
    }

    /// A synthetic 128 statement of `rows` (family, log rows, count; a call kind's family is its
    /// name), packed as the prover packs (`block_groups` over the tables in AIR order), except
    /// that every table of a family in `alone` is taken out into a group of its own after the
    /// packed rest. No runtime page, no private page, four zero output bytes.
    fn synth_rows(
        elf: &[u8],
        rows: &[(String, usize, usize)],
        alone: &[String],
    ) -> Result<crate::block_whir::OwnedBlockStatement, String> {
        synth_pages(elf, rows, alone, &[], 0)
    }

    /// [`synth_rows`] with runtime page ranges of `runtime` pages each and `private` private
    /// input pages.
    fn synth_pages(
        elf: &[u8],
        rows: &[(String, usize, usize)],
        alone: &[String],
        runtime: &[u64],
        private: usize,
    ) -> Result<crate::block_whir::OwnedBlockStatement, String> {
        synth_full(elf, rows, alone, runtime, private, 0)
    }

    thread_local! {
        /// [`synth_full`] states the two-card form ([`two_card_groups`]).
        static TWO_CARD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    /// Two cards: the group holding DECODE in the order the two-card files state their terminal
    /// range's page group (every file of the fleet): the ELF's PAGE_W pages, then DECODE, then the
    /// rest, each in AIR order. Its prepared stack (PAGE_W..., DECODE) is the two-card root; the
    /// one-card planners put DECODE first.
    fn two_card_groups(mut groups: Vec<Vec<u32>>, names: &[String]) -> Vec<Vec<u32>> {
        if let Some(g) = groups
            .iter_mut()
            .find(|g| g.iter().any(|&i| names[i as usize] == "DECODE"))
        {
            g.sort();
            g.sort_by_key(|&i| {
                let n = &names[i as usize];
                if n.starts_with("PAGE_W") {
                    0
                } else if n == "DECODE" {
                    1
                } else {
                    2
                }
            });
        }
        groups
    }

    /// The default two-card leaf map of `groups` groups: the first half of the groups to leaf 0,
    /// the rest (the page group last) to leaf 1.
    fn two_card_map(groups: usize) -> Result<super::super::cluster_levels::LeafMap, String> {
        let bytes: Vec<u8> = (0..groups).map(|g| u8::from(g >= groups / 2)).collect();
        super::super::cluster_levels::LeafMap::decode(&bytes, groups)
    }

    /// The one level-1 program's schedule of several (a two-card statement's range leaves).
    fn merge_derived(ds: Vec<Derived>) -> Result<Derived, String> {
        let mut d = ds
            .into_iter()
            .reduce(|mut a, b| {
                a.instrs.extend(b.instrs);
                a.new_bodies += b.new_bodies;
                a.new_instrs += b.new_instrs;
                a.new_by.extend(b.new_by);
                a.new_detail.extend(b.new_detail);
                a
            })
            .ok_or("no level-1 program")?;
        d.new_by.sort_by_key(|x| std::cmp::Reverse(x.2));
        Ok(d)
    }

    /// The synthetic statement builder. `gov`: groups the governance's slot classes admit (the
    /// page and fixed tables in one P group, every other table in an F group of its own,
    /// height-descending), instead of the prover's contiguous packing.
    fn synth_full(
        elf: &[u8],
        rows: &[(String, usize, usize)],
        alone: &[String],
        runtime: &[u64],
        private: usize,
        gov: u8,
    ) -> Result<crate::block_whir::OwnedBlockStatement, String> {
        let page_size = crate::tables::page::DEFAULT_PAGE_SIZE as u64;
        let mut ranges = Vec::new();
        // The second range set starts off a release constant (0x4000_0000 is one).
        let mut base = if runtime.len() == 2 {
            0x4810_0000u64
        } else {
            0x4000_0000u64
        };
        for &count in runtime {
            ranges.push(crate::RuntimePageRange { base, count });
            base += (count + 2) * page_size;
        }
        use crate::block_whir::BlockFormat;
        let format = BlockFormat::DEFAULT;
        let opts = super::super::proof::block_base_options_under(&format.zf);
        // One mix entry per family, its runs (rows, count).
        let mut fams: Vec<(String, Vec<(usize, usize)>)> = Vec::new();
        for (f, r, c) in rows {
            match fams.iter_mut().find(|x| &x.0 == f) {
                Some(x) => x.1.push((1usize << r, *c)),
                None => fams.push((f.clone(), vec![(1usize << r, *c)])),
            }
        }
        let mix: Vec<(&str, &[(usize, usize)])> =
            fams.iter().map(|(f, r)| (f.as_str(), &r[..])).collect();
        let call_list: Vec<(CallTable, usize)> = landed()
            .into_iter()
            .filter_map(|k| {
                let n: usize = rows.iter().filter(|r| r.0 == k.name()).map(|r| r.2).sum();
                (n > 0).then_some((k, n))
            })
            .collect();
        let halt = std::cell::Cell::new(None::<usize>);
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            super::super::whir_block::words_tests::mix_statement_with_groups(
                elf,
                &opts,
                &format,
                &mix,
                ranges,
                private,
                &call_list,
                |airs, shapes| {
                    let names: Vec<String> = airs
                        .air_refs()
                        .iter()
                        .map(|a| a.name().to_string())
                        .collect();
                    let groups = (|| -> Vec<Vec<u32>> {
                        let config = format.chain_config(shapes);
                        let refs = airs.air_refs();
                        halt.set(refs.iter().position(|a| a.name() == "HALT"));
                        if gov == 2 {
                            // Route 2's slot planner: full K / C / E groups, packed tail groups, the
                            // page group; groups in the canonical class order.
                            use crate::block_whir::slot_plan::{
                                CAP, CLASS_ORDER, MAXP, Tab, class_of, kind_of, pack_rest, split,
                            };
                            let tabs: Vec<Tab> = (0..shapes.len())
                                .map(|i| Tab {
                                    air: i,
                                    kind: kind_of(refs[i].name()),
                                    width: shapes[i].0,
                                    vars: shapes[i].1,
                                })
                                .collect();
                            let (_, rest, full_groups) = split(&tabs);
                            let (tail, pages) = pack_rest(&rest, CAP, MAXP).expect("the slot plan");
                            let mut gs: Vec<Vec<u32>> = full_groups
                                .iter()
                                .chain(tail.iter())
                                .map(|g| g.iter().map(|t| t.air as u32).collect())
                                .collect();
                            let lb = (
                                "LOCAL_BYTES".to_string(),
                                crate::tables::local_bytes::NUM_ROWS.trailing_zeros() as usize,
                            );
                            gs.sort_by_key(|g| {
                                let mut t: Vec<(String, usize)> = g
                                    .iter()
                                    .map(|&i| {
                                        (kind_of(refs[i as usize].name()), shapes[i as usize].1)
                                    })
                                    .collect();
                                if g.iter().any(|&i| {
                                    crate::tables::local_bytes::sends_local(
                                        refs[i as usize].bus_interactions(),
                                    )
                                }) {
                                    t.push(lb.clone());
                                }
                                let c = class_of(&t, 1).unwrap_or('F');
                                CLASS_ORDER.iter().position(|&k| k == c).unwrap_or(99)
                            });
                            gs.extend(
                                pages
                                    .iter()
                                    .map(|g| g.iter().map(|t| t.air as u32).collect::<Vec<u32>>()),
                            );
                            return gs.into_iter().filter(|g| !g.is_empty()).collect();
                        }
                        if gov == 4 {
                            // Shape fuzzer: production's streaming packer (`SlotStream`), tables in AIR
                            // order, CPU and the walk kinds streamed.
                            use crate::block_whir::slot_plan::{
                                CAP, MAXP, SlotStream, WALK_KINDS, kind_of,
                            };
                            let mut st = SlotStream::new(CAP, MAXP);
                            let mut gs: Vec<Vec<u32>> = Vec::new();
                            for (i, air) in refs.iter().enumerate() {
                                let k = kind_of(air.name());
                                let streamed = k == "CPU" || WALK_KINDS.contains(&k.as_str());
                                for g in st.place(i, &k, shapes[i], streamed) {
                                    gs.push(g.into_iter().map(|x| x as u32).collect());
                                }
                            }
                            for g in st.finish() {
                                gs.push(g.into_iter().map(|x| x as u32).collect());
                            }
                            return gs.into_iter().filter(|g| !g.is_empty()).collect();
                        }
                        if gov == 3 {
                            // Shape fuzzer: the tables in AIR order cut into random runs.
                            let mut x = FUZZ_CUT.with(std::cell::Cell::get) | 1;
                            let mut groups: Vec<Vec<u32>> = Vec::new();
                            let mut run: Vec<u32> = Vec::new();
                            for i in 0..shapes.len() as u32 {
                                run.push(i);
                                x ^= x << 13;
                                x ^= x >> 7;
                                x ^= x << 17;
                                if run.len() > (x % 7) as usize {
                                    groups.push(std::mem::take(&mut run));
                                }
                            }
                            if !run.is_empty() {
                                groups.push(run);
                            }
                            return groups;
                        }
                        if gov == 1 {
                            use crate::block_whir::slot_plan::{is_page_or_fixed, kind_of};
                            let n = shapes.len() as u32;
                            let mut p: Vec<u32> = (0..n)
                                .filter(|&i| is_page_or_fixed(&kind_of(refs[i as usize].name())))
                                .collect();
                            p.sort_by_key(|&i| std::cmp::Reverse(shapes[i as usize].1));
                            // Every other table alone, its group's class as the governance reads it
                            // (a local sender gets LOCAL_BYTES appended after this), groups in the
                            // canonical class order (K, C, W, E, F, P), height-descending in a class.
                            use crate::block_whir::slot_plan::{CLASS_ORDER, class_of};
                            let lb = (
                                "LOCAL_BYTES".to_string(),
                                crate::tables::local_bytes::NUM_ROWS.trailing_zeros() as usize,
                            );
                            let mut rest: Vec<(usize, std::cmp::Reverse<usize>, u32)> = (0..n)
                                .filter(|i| !p.contains(i))
                                .map(|i| {
                                    let air = refs[i as usize];
                                    let mut t = vec![(kind_of(air.name()), shapes[i as usize].1)];
                                    if crate::tables::local_bytes::sends_local(
                                        air.bus_interactions(),
                                    ) {
                                        t.push(lb.clone());
                                    }
                                    let c = class_of(&t, 1).unwrap_or('F');
                                    let rank =
                                        CLASS_ORDER.iter().position(|&k| k == c).unwrap_or(99);
                                    (rank, std::cmp::Reverse(shapes[i as usize].1), i)
                                })
                                .collect();
                            rest.sort();
                            let mut groups: Vec<Vec<u32>> =
                                rest.into_iter().map(|x| vec![x.2]).collect();
                            groups.push(p);
                            return groups;
                        }
                        let is_alone = |i: u32| {
                            let n = refs[i as usize].name();
                            let f = n.split('[').next().unwrap_or(n);
                            alone.iter().any(|a| a == f)
                        };
                        let order: Vec<u32> =
                            (0..shapes.len() as u32).filter(|&i| !is_alone(i)).collect();
                        let ordered: Vec<(usize, usize)> =
                            order.iter().map(|&i| shapes[i as usize]).collect();
                        let sizes = stark::multilinear_block::block_groups(
                            &ordered,
                            config.format.stack,
                            format.group_polys,
                        )
                        .expect("groups");
                        let mut at = 0usize;
                        let mut groups: Vec<Vec<u32>> = sizes
                            .iter()
                            .map(|&n| {
                                let g = order[at..at + n].to_vec();
                                at += n;
                                g
                            })
                            .collect();
                        groups.extend(
                            (0..shapes.len() as u32)
                                .filter(|&i| is_alone(i))
                                .map(|i| vec![i]),
                        );
                        groups
                    })();
                    if TWO_CARD.with(|t| t.get()) {
                        two_card_groups(groups, &names)
                    } else {
                        groups
                    }
                },
            )
        }))
        .map(|mut st| {
            st.public_output = vec![0; FUZZ_OUT.with(std::cell::Cell::get).unwrap_or_else(out_len)];
            // HALT holds one row in a proved block (the mix helper states 32).
            if let Some(i) = halt.get() {
                st.table_num_vars[i] = 0;
            }
            st
        })
        .map_err(|e| {
            e.downcast_ref::<String>()
                .cloned()
                .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_else(|| "panic".into())
        })
    }

    thread_local! {
        /// Shape fuzzer: the seed of `synth_full`'s random runs (`gov` 3).
        static FUZZ_CUT: std::cell::Cell<u64> = const { std::cell::Cell::new(1) };
        /// Shape fuzzer: the public output length, when set (else `out_len()`).
        static FUZZ_OUT: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    }

    /// The synthetic statements' public output length: `DBH_OUT` (default 192, the corpus').
    fn out_len() -> usize {
        std::env::var("DBH_OUT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(192)
    }

    /// Bodies, instructions and cells of a ROM.
    fn rom_size(rom: &HashMap<u128, Option<Arc<Body>>>) -> (usize, u64, u64) {
        let held: Vec<&Arc<Body>> = rom.values().flatten().collect();
        (
            held.len(),
            held.iter().map(|b| b.n_instrs as u64).sum(),
            held.iter().map(|b| b.cells() as u64).sum(),
        )
    }

    fn env_list(name: &str, default: &str) -> Vec<String> {
        std::env::var(name)
            .unwrap_or_else(|_| default.to_string())
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect()
    }

    /// One synthetic statement per (target height, alone) into `rom`; returns (ok, refused) and
    /// the refusals' first lines.
    fn enumerate_into(
        elf: &[u8],
        base: &[(&str, usize)],
        calls: &[CallTable],
        heights: &[usize],
        rom: &Rom,
        mask: &[Vec<bool>; NUM_CHIPS],
        workers: usize,
    ) -> (usize, usize, Vec<String>) {
        let specs: Vec<(usize, bool)> = heights
            .iter()
            .flat_map(|&h| [(h, true), (h, false)])
            .collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let out = Mutex::new((0usize, 0usize, Vec::<String>::new()));
        std::thread::scope(|sc| {
            for _ in 0..workers {
                sc.spawn(|| {
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        if i >= specs.len() {
                            break;
                        }
                        let (h, alone) = specs[i];
                        let r = synth(elf, base, calls, h, alone).and_then(|st| {
                            schedule_of(elf, &st, rom, mask, true).map(|d| d.instrs.len())
                        });
                        let mut o = out.lock().unwrap();
                        match r {
                            Ok(n) => {
                                o.0 += 1;
                                println!("DBH ENUM h {h} alone {alone}: ok, {n} instrs");
                            }
                            Err(e) => {
                                o.1 += 1;
                                let line = e
                                    .lines()
                                    .next()
                                    .unwrap_or("")
                                    .chars()
                                    .take(160)
                                    .collect::<String>();
                                println!("DBH ENUM h {h} alone {alone}: refused: {line}");
                                o.2.push(line);
                            }
                        }
                    }
                });
            }
        });
        out.into_inner().unwrap()
    }

    /// Piece 7, first number: the bodies of the call kinds `DBH_KINDS` (default ARITH256_WIDE,
    /// BLAKE2B), enumerated from synthetic statements at every height, against the bodies the
    /// census found new on the held-out blocks `DBH_TEST` (a ROM learned on `DBH_LEARN` other
    /// jobs, default 60). Prints the match and the closure with the union.
    #[test]
    #[ignore = "design B release ROM, per-kind enumeration: needs DBH_JOBS; box CPU only"]
    fn designb_rom_kinds() {
        let jobs = read_jobs();
        let test: Vec<u64> = env_list("DBH_TEST", "26653225,26653228,26653231,26617684,26653236")
            .iter()
            .map(|s| s.parse().unwrap())
            .collect();
        let learn_n: usize = std::env::var("DBH_LEARN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(60);
        let workers: usize = std::env::var("DBH_WORKERS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8);
        let kind_names = env_list("DBH_KINDS", "ARITH256_WIDE,BLAKE2B");
        let kinds: Vec<CallTable> = kind_names
            .iter()
            .map(|n| {
                *CallTable::ALL
                    .iter()
                    .find(|k| k.name() == n)
                    .expect("a kind name")
            })
            .collect();
        let calls = with_partners(&kinds);
        let mask = mult_mask();
        let t0 = Instant::now();
        let learn: Vec<_> = jobs
            .iter()
            .filter(|j| !test.contains(&j.0))
            .take(learn_n)
            .cloned()
            .collect();
        let held: Vec<_> = jobs
            .iter()
            .filter(|j| test.contains(&j.0))
            .cloned()
            .collect();
        let rom: Rom = Mutex::new(HashMap::new());
        run_jobs(&learn, workers, &|_, elf, path| {
            schedule_of(elf, &statement_of(path), &rom, &mask, true).expect("schedule_of");
        });
        let frozen: HashMap<u128, Option<Arc<Body>>> = rom.lock().unwrap().clone();
        let (nb, ni, nc) = rom_size(&frozen);
        println!(
            "DBH LEARNED {} jobs: bodies {nb} instrs {ni} cells {nc} | {:.0}s",
            learn.len(),
            t0.elapsed().as_secs_f64()
        );
        // The census: each held-out block's new bodies against the learned ROM.
        let census = run_jobs(&held, workers, &|block, elf, path| {
            let local: Rom = Mutex::new(frozen.clone());
            let d =
                schedule_of(elf, &statement_of(path), &local, &mask, true).expect("schedule_of");
            let kinds = KINDS.with(|k| k.borrow().clone());
            let l = local.lock().unwrap();
            let ids: Vec<(u128, &'static str, u32)> = d
                .new_ids
                .iter()
                .map(|h| {
                    let b = l[h].as_ref().unwrap();
                    (*h, b.label, b.n_instrs)
                })
                .collect();
            (block, ids, kinds)
        });
        // The enumeration.
        let elf = std::fs::read(&jobs[0].1).expect("elf");
        let base: Vec<(&str, usize)> = vec![
            ("CPU", 12),
            ("MEMW_R", 10),
            (crate::tables::copy_w::NAME, 6),
            ("MEM_LOAD8", 6),
        ];
        let heights: Vec<usize> = (0..=26).collect();
        let enum_rom: Rom = Mutex::new(HashMap::new());
        let t1 = Instant::now();
        let (ok, refused, _) =
            enumerate_into(&elf, &base, &calls, &heights, &enum_rom, &mask, workers);
        let er: HashMap<u128, Option<Arc<Body>>> = enum_rom.lock().unwrap().clone();
        let (eb, ei, ec) = rom_size(&er);
        println!(
            "DBH ENUMERATED kinds {:?}: statements ok {ok} refused {refused} | bodies {eb} instrs {ei} cells {ec} ({:.1} MB) | {:.1}s",
            calls.iter().map(|k| k.name()).collect::<Vec<_>>(),
            ec as f64 * 12.0 / 1e6,
            t1.elapsed().as_secs_f64()
        );
        // Match and closure with the union.
        let mut union = frozen.clone();
        for (h, b) in &er {
            if b.is_some() {
                union.insert(*h, b.clone());
            }
        }
        for (block, ids, kinds) in &census {
            let n = ids.len();
            let ins: u64 = ids.iter().map(|x| x.2 as u64).sum();
            let hit: Vec<_> = ids
                .iter()
                .filter(|x| matches!(er.get(&x.0), Some(Some(_))))
                .collect();
            let hit_i: u64 = hit.iter().map(|x| x.2 as u64).sum();
            let miss: Vec<String> = ids
                .iter()
                .filter(|x| !matches!(er.get(&x.0), Some(Some(_))))
                .map(|x| format!("{}#{}", x.1, x.2))
                .collect();
            println!(
                "DBH MATCH {block}: census new {n} bodies / {ins} instrs; in the enumerated ROM {} / {hit_i}; \
                 not: {:?} | kinds {:?}",
                hit.len(),
                miss.iter().take(12).collect::<Vec<_>>(),
                kinds
            );
        }
        let closed = run_jobs(&held, workers, &|block, elf, path| {
            let local: Rom = Mutex::new(union.clone());
            let d =
                schedule_of(elf, &statement_of(path), &local, &mask, true).expect("schedule_of");
            println!(
                "DBH UNION {block}: new {} ({} instrs) | {}{}",
                d.new_bodies,
                d.new_instrs,
                by_label(&d.new_by, 8),
                if d.new_instrs == 0 { " CLOSED" } else { "" }
            );
            d.new_instrs
        });
        println!(
            "DBH KINDS SUMMARY: held-out {} closed with the union {} | {:.0}s",
            closed.len(),
            closed.iter().filter(|&&n| n == 0).count(),
            t0.elapsed().as_secs_f64()
        );
    }

    /// The families a synthetic statement states (the frame lays out the rest: fixed, page and
    /// register tables, LOCAL_BYTES): the format's kinds less those.
    fn mix_kinds() -> Vec<&'static str> {
        let format = crate::block_whir::BlockFormat::DEFAULT;
        super::super::route2_key_build::format_kinds(&format)
            .into_iter()
            .filter(|k| {
                !(k.starts_with("PAGE")
                    || *k == "LOCAL_BYTES"
                    || *k == "REGISTER"
                    || *k == "DECODE"
                    || crate::block_whir::slot_plan::is_page_or_fixed(k))
            })
            .collect()
    }

    /// A kind's height at target `h` in a block-like statement: a call kind within its cap, CPU
    /// within the block's, the rest at `h`.
    fn kind_height(kind: &str, h: usize) -> usize {
        use crate::block_whir::{
            BLOCK_COPY_MAX_VARS, BLOCK_CPU_MAX_VARS, BLOCK_ECDAS_MAX_VARS, BLOCK_KECCAK_MAX_VARS,
            BLOCK_KECCAK_RND_MAX_VARS, BLOCK_MAX_TABLE_VARS,
        };
        match landed().into_iter().find(|k| k.name() == kind) {
            Some(k) => call_height(k, h),
            None if kind == "CPU" => h.clamp(2, BLOCK_CPU_MAX_VARS),
            None => h.min(match kind {
                "COPY_W" => BLOCK_COPY_MAX_VARS,
                "KECCAK_W" => BLOCK_KECCAK_MAX_VARS,
                "KECCAK_RND" => BLOCK_KECCAK_RND_MAX_VARS,
                "ECDAS" => BLOCK_ECDAS_MAX_VARS,
                _ => BLOCK_MAX_TABLE_VARS,
            }),
        }
    }

    /// One synthetic statement of the release sweep.
    #[derive(Clone, Debug)]
    enum Spec {
        /// The two-card form of a spec: its page group as the terminal range states it, the
        /// default two-card leaf map, both range leaves emitted.
        Two(Box<Spec>),
        /// `kind` at `h` beside the small base mix; `alone`: in a group of its own.
        Kind {
            kind: &'static str,
            h: usize,
            alone: bool,
        },
        /// Every mixable kind once at `h`; `alone`: each in a group of its own.
        All { h: usize, alone: bool },
        /// [`Spec::All`] grouped as the governance admits ([`synth_full`]'s `gov`).
        Gov { h: usize },
        /// A block-like statement grouped by route 2's slot planner.
        Slot {
            cpu: usize,
            krnd: usize,
            ecdas: usize,
            h: usize,
            runtime: &'static [u64],
            private: usize,
        },
        /// The base mix with runtime page ranges of these counts and `private` private pages.
        Pages {
            runtime: &'static [u64],
            private: usize,
        },
        /// Every mixable kind once at `h`, packed by `gov`, at public output length `out`.
        Out { out: usize, h: usize, gov: u8 },
        /// A block-like statement: `cpu` CPU tables at the C slot height, `krnd` KECCAK_RND at
        /// 2^16, `ecdas` ECDAS at the E slot height, every other kind once at `h`.
        Block {
            cpu: usize,
            krnd: usize,
            ecdas: usize,
            h: usize,
        },
    }

    const BASE: [(&str, usize); 4] = [("CPU", 12), ("MEMW_R", 10), ("COPY_W", 6), ("MEM_LOAD8", 6)];

    /// `rows` with every call kind a stated call kind needs or comes with (the rules between
    /// kinds), at `call_height(_, h)`.
    fn add_partners(rows: &mut Vec<(String, usize, usize)>, h: usize) {
        let present: Vec<CallTable> = landed()
            .into_iter()
            .filter(|k| rows.iter().any(|r| r.0 == k.name()))
            .collect();
        for p in with_partners(&present) {
            if !rows.iter().any(|r| r.0 == p.name()) {
                rows.push((p.name().to_string(), call_height(p, h), 1));
            }
        }
    }

    fn spec_statement(
        elf: &[u8],
        spec: &Spec,
    ) -> Result<crate::block_whir::OwnedBlockStatement, String> {
        use crate::block_whir::slot_plan::{SLOT_CPU_VARS, SLOT_ECDAS_VARS};
        match *spec {
            Spec::Two(ref inner) => {
                TWO_CARD.with(|t| t.set(true));
                let st = spec_statement(elf, inner);
                TWO_CARD.with(|t| t.set(false));
                st
            }
            Spec::Kind { kind, h, alone } => {
                let mut rows: Vec<(String, usize, usize)> =
                    BASE.iter().map(|&(f, r)| (f.to_string(), r, 1)).collect();
                rows.push((kind.to_string(), kind_height(kind, h), 1));
                // A kind's partners (the rules between call kinds) at the same target.
                if let Some(k) = landed().into_iter().find(|k| k.name() == kind) {
                    for p in with_partners(&[k]) {
                        if p != k {
                            rows.push((p.name().to_string(), call_height(p, h), 1));
                        }
                    }
                }
                let alone_f = if alone {
                    vec![kind.to_string()]
                } else {
                    Vec::new()
                };
                synth_rows(elf, &rows, &alone_f)
            }
            Spec::Out { out, h, gov } => {
                let mut rows: Vec<(String, usize, usize)> = mix_kinds()
                    .iter()
                    .map(|k| (k.to_string(), kind_height(k, h), 1))
                    .collect();
                add_partners(&mut rows, h);
                FUZZ_OUT.with(|c| c.set(Some(out)));
                let st = synth_full(elf, &rows, &[], &[], 0, gov);
                FUZZ_OUT.with(|c| c.set(None));
                st
            }
            Spec::Pages { runtime, private } => {
                let rows: Vec<(String, usize, usize)> =
                    BASE.iter().map(|&(f, r)| (f.to_string(), r, 1)).collect();
                synth_pages(elf, &rows, &[], runtime, private)
            }
            Spec::All { h, alone } => {
                let kinds = mix_kinds();
                let mut rows: Vec<(String, usize, usize)> = kinds
                    .iter()
                    .map(|k| (k.to_string(), kind_height(k, h), 1))
                    .collect();
                add_partners(&mut rows, h);
                let alone_f: Vec<String> = if alone {
                    kinds.iter().map(|k| k.to_string()).collect()
                } else {
                    Vec::new()
                };
                synth_rows(elf, &rows, &alone_f)
            }
            Spec::Gov { h } => {
                let mut rows: Vec<(String, usize, usize)> = mix_kinds()
                    .iter()
                    .map(|k| (k.to_string(), kind_height(k, h), 1))
                    .collect();
                add_partners(&mut rows, h);
                synth_full(elf, &rows, &[], &[], 0, 1)
            }
            Spec::Slot {
                cpu,
                krnd,
                ecdas,
                h,
                runtime,
                private,
            } => {
                use crate::block_whir::slot_plan::{SLOT_CPU_VARS, SLOT_ECDAS_VARS};
                let mut rows: Vec<(String, usize, usize)> = Vec::new();
                if cpu > 0 {
                    rows.push(("CPU".into(), SLOT_CPU_VARS, cpu));
                    // The block's last CPU table: partial, at the target height.
                    rows.push(("CPU".into(), h.clamp(2, SLOT_CPU_VARS), 1));
                }
                if krnd > 0 {
                    rows.push(("KECCAK_RND".into(), 16, krnd));
                }
                if ecdas > 0 {
                    rows.push(("ECDAS".into(), SLOT_ECDAS_VARS, ecdas));
                }
                for k in mix_kinds() {
                    if (k == "CPU" && cpu > 0)
                        || (k == "KECCAK_RND" && krnd > 0)
                        || (k == "ECDAS" && ecdas > 0)
                    {
                        continue;
                    }
                    rows.push((k.to_string(), kind_height(k, h), 1));
                }
                add_partners(&mut rows, h);
                synth_full(elf, &rows, &[], runtime, private, 2)
            }
            Spec::Block {
                cpu,
                krnd,
                ecdas,
                h,
            } => {
                let mut rows: Vec<(String, usize, usize)> = Vec::new();
                if cpu > 0 {
                    rows.push(("CPU".into(), SLOT_CPU_VARS, cpu));
                }
                if krnd > 0 {
                    rows.push(("KECCAK_RND".into(), 16, krnd));
                }
                if ecdas > 0 {
                    rows.push(("ECDAS".into(), SLOT_ECDAS_VARS, ecdas));
                }
                for k in mix_kinds() {
                    if (k == "CPU" && cpu > 0)
                        || (k == "KECCAK_RND" && krnd > 0)
                        || (k == "ECDAS" && ecdas > 0)
                    {
                        continue;
                    }
                    rows.push((k.to_string(), kind_height(k, h), 1));
                }
                add_partners(&mut rows, h);
                synth_rows(elf, &rows, &[])
            }
        }
    }

    /// `build_release_rom`: every body the release's synthetic statements emit (the sweep:
    /// every format kind at every height 0..=26, alone and packed; block-like statements over
    /// the rigid groups' counts), into `rom`. No block statement is read. Prints per-spec
    /// refusals; returns (ok, refused) and the prepared roots seen.
    fn build_release_rom(
        elf: &[u8],
        rom: &Rom,
        mask: &[Vec<bool>; NUM_CHIPS],
        workers: usize,
        heights: &[usize],
        blocks: &[Spec],
    ) -> (
        usize,
        usize,
        Vec<Vec<u8>>,
        std::collections::BTreeMap<[u64; 4], String>,
    ) {
        let mut specs: Vec<Spec> = Vec::new();
        let mut seen_h = std::collections::BTreeSet::new();
        for &h in heights {
            let key: Vec<usize> = mix_kinds().iter().map(|k| kind_height(k, h)).collect();
            if seen_h.insert(key) {
                for alone in [false, true] {
                    specs.push(Spec::All { h, alone });
                }
                specs.push(Spec::Gov { h });
            }
        }
        specs.extend_from_slice(blocks);
        // Two cards (`DBH_TWO`, default on): every spec's two-card form too.
        if !std::env::var("DBH_TWO").is_ok_and(|v| v == "0") {
            let one: Vec<Spec> = specs.clone();
            specs.extend(one.into_iter().map(|s| Spec::Two(Box::new(s))));
        }
        let (a, b, c, d, refused) = run_specs(elf, &specs, rom, mask, workers);
        // A refused all-kinds statement: each kind alone beside the base mix at that height.
        let mut again: Vec<Spec> = Vec::new();
        for r in &refused {
            if let Spec::All { h, alone } = *r {
                for k in mix_kinds() {
                    again.push(Spec::Kind { kind: k, h, alone });
                }
            }
        }
        if again.is_empty() {
            return (a, b, c, d);
        }
        println!(
            "DBH RELEASE phase 2: {} per-kind statements for {} refused",
            again.len(),
            refused.len()
        );
        let (a2, b2, c2, d2, _) = run_specs(elf, &again, rom, mask, workers);
        let mut roots = c;
        for r in c2 {
            if !roots.contains(&r) {
                roots.push(r);
            }
        }
        let mut consts = d;
        for (k, v) in d2 {
            consts.entry(k).or_insert(v);
        }
        (a + a2, b + b2, roots, consts)
    }

    /// Runs `specs` into `rom`: (ok, refused count, prepared roots, closed-pool constants, the
    /// refused specs).
    fn run_specs(
        elf: &[u8],
        specs: &[Spec],
        rom: &Rom,
        mask: &[Vec<bool>; NUM_CHIPS],
        workers: usize,
    ) -> (
        usize,
        usize,
        Vec<Vec<u8>>,
        std::collections::BTreeMap<[u64; 4], String>,
        Vec<Spec>,
    ) {
        let refused_specs = Mutex::new(Vec::<Spec>::new());
        let next = std::sync::atomic::AtomicUsize::new(0);
        let out = Mutex::new((0usize, 0usize, Vec::<Vec<u8>>::new()));
        let consts = Mutex::new(std::collections::BTreeMap::<[u64; 4], String>::new());
        let notes = Mutex::new(std::collections::BTreeSet::<String>::new());
        std::thread::scope(|sc| {
            for _ in 0..workers {
                sc.spawn(|| {
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        if i >= specs.len() {
                            break;
                        }
                        let t = Instant::now();
                        let (r, misses) = with_const_log(|| {
                            spec_statement(elf, &specs[i]).and_then(|st| match specs[i] {
                                Spec::Two(_) => {
                                    let map = two_card_map(st.groups.len())?;
                                    let (ds, _) = schedule_range_leaves(elf, &st, &map, rom, mask)?;
                                    merge_derived(ds)
                                }
                                _ => schedule_of(elf, &st, rom, mask, true),
                            })
                        });
                        if r.is_ok() {
                            notes
                                .lock()
                                .unwrap()
                                .extend(LAST_NOTES.with(|l| l.borrow().clone()));
                            let mut c = consts.lock().unwrap();
                            for (k, at) in misses {
                                c.entry(k).or_insert(at);
                            }
                        }
                        let mut o = out.lock().unwrap();
                        match r {
                            Ok(d) => {
                                o.0 += 1;
                                let roots = PREP_ROOTS.with(|r| r.borrow().clone());
                                for root in roots {
                                    if !o.2.contains(&root) {
                                        o.2.push(root);
                                    }
                                }
                                if d.new_instrs > 0 || !matches!(specs[i], Spec::Kind { .. }) {
                                    println!(
                                        "DBH SPEC {:?}: ok, {} instrs, new {} ({} instrs) {:.2}s",
                                        specs[i],
                                        d.instrs.len(),
                                        d.new_bodies,
                                        d.new_instrs,
                                        t.elapsed().as_secs_f64()
                                    );
                                }
                            }
                            Err(e) => {
                                o.1 += 1;
                                refused_specs.lock().unwrap().push(specs[i].clone());
                                let line: String =
                                    e.lines().next().unwrap_or("").chars().take(200).collect();
                                println!("DBH SPEC {:?}: refused: {line}", specs[i]);
                            }
                        }
                    }
                });
            }
        });
        let (a, b, c) = out.into_inner().unwrap();
        let notes = notes.into_inner().unwrap();
        println!(
            "DBH SWEEP NOTES {}: roots0 {:?} | CPU-like (roots41) {:?}",
            notes.len(),
            notes
                .iter()
                .filter(|n| n.contains("roots0 "))
                .collect::<Vec<_>>(),
            notes
                .iter()
                .filter(|n| n.contains("roots41 "))
                .collect::<Vec<_>>()
        );
        (
            a,
            b,
            c,
            consts.into_inner().unwrap(),
            refused_specs.into_inner().unwrap(),
        )
    }

    /// The sweep's prepared roots (`R <hex>`) and closed-pool constants (`C <4 words> <site>`),
    /// one a line, so a closure run can load them beside `DBH_ROM_IN`.
    fn save_key(
        path: &str,
        roots: &[Vec<u8>],
        consts: &std::collections::BTreeMap<[u64; 4], String>,
    ) {
        let mut s = String::new();
        for r in roots {
            s.push_str(&format!("R {}\n", hex(r)));
        }
        for (k, at) in consts {
            s.push_str(&format!("C {} {} {} {} {at}\n", k[0], k[1], k[2], k[3]));
        }
        std::fs::write(path, s).expect("write the key");
    }

    fn load_key(path: &str) -> (Vec<Vec<u8>>, std::collections::BTreeMap<[u64; 4], String>) {
        let text = std::fs::read_to_string(path).expect("the key file");
        let (mut roots, mut consts) = (Vec::new(), std::collections::BTreeMap::new());
        for line in text.lines() {
            let f: Vec<&str> = line.split(' ').collect();
            match f[0] {
                "R" => roots.push(
                    (0..f[1].len() / 2)
                        .map(|i| u8::from_str_radix(&f[1][2 * i..2 * i + 2], 16).unwrap())
                        .collect(),
                ),
                "C" => {
                    let k: [u64; 4] = core::array::from_fn(|i| f[1 + i].parse().unwrap());
                    consts.insert(k, f.get(5).unwrap_or(&"").to_string());
                }
                _ => {}
            }
        }
        (roots, consts)
    }

    /// Pool-read audit (`DBH_POOL_AUDIT=1`): per constant call site, over every statement the
    /// process emits (the sweep and the closure), the pool values it hit (an absolute read in its
    /// body), the values the closed pool lacked (fresh rows), and how many distinct per-statement
    /// value sets it saw. A site whose set varies between statements and that hits the pool reads
    /// a per-statement value through the pool: its body follows the value.
    fn pool_audit_on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("DBH_POOL_AUDIT").is_ok_and(|v| v == "1"))
    }

    #[derive(Default)]
    struct SiteAgg {
        hits: std::collections::BTreeSet<[u64; 4]>,
        misses: std::collections::BTreeSet<[u64; 4]>,
        stmts: u64,
        /// Statements where the site both hit and missed.
        mixed: u64,
        /// Distinct per-statement (value, missed) sets, by fingerprint.
        sets: std::collections::HashSet<u64>,
        /// Distinct per-statement hit sets, by fingerprint.
        hit_sets: std::collections::HashSet<u64>,
    }

    type Site = (&'static str, u32, u32);
    static POOL_AUDIT: Mutex<Option<HashMap<Site, SiteAgg>>> = Mutex::new(None);

    fn pool_audit_add(log: &[super::super::builder::ConstLogEntry]) {
        use std::hash::{Hash, Hasher};
        let mut per: HashMap<Site, std::collections::BTreeSet<([u64; 4], bool)>> = HashMap::new();
        for (at, key, miss) in log {
            per.entry((at.file(), at.line(), at.column()))
                .or_default()
                .insert((*key, *miss));
        }
        let mut g = POOL_AUDIT.lock().unwrap();
        let g = g.get_or_insert_with(HashMap::new);
        for (site, set) in per {
            let a = g.entry(site).or_default();
            a.stmts += 1;
            let mut h = std::collections::hash_map::DefaultHasher::new();
            set.hash(&mut h);
            a.sets.insert(h.finish());
            let mut hh = std::collections::hash_map::DefaultHasher::new();
            let mut any_hit = false;
            let mut any_miss = false;
            for (k, miss) in &set {
                if *miss {
                    any_miss = true;
                    if a.misses.len() < 4096 {
                        a.misses.insert(*k);
                    }
                } else {
                    any_hit = true;
                    k.hash(&mut hh);
                    if a.hits.len() < 4096 {
                        a.hits.insert(*k);
                    }
                }
            }
            a.hit_sets.insert(hh.finish());
            if any_hit && any_miss {
                a.mixed += 1;
            }
        }
    }

    fn pool_word(k: &[u64; 4]) -> String {
        if k[1..] == [0, 0, 0] {
            format!("{}", k[0])
        } else {
            format!("[{:#x},{:#x},{:#x},{:#x}]", k[0], k[1], k[2], k[3])
        }
    }

    /// Prints the pool-read audit: every site that saw more than one value, the sites whose
    /// per-statement hit set varies first.
    fn pool_audit_report() {
        let g = POOL_AUDIT.lock().unwrap();
        let Some(g) = g.as_ref() else {
            println!("DBH POOL AUDIT: nothing recorded (DBH_POOL_AUDIT=1 not set?)");
            return;
        };
        let mut sites: Vec<(&Site, &SiteAgg)> = g
            .iter()
            .filter(|(_, a)| a.hits.len() + a.misses.len() > 1)
            .collect();
        sites.sort_by_key(|(s, a)| (std::cmp::Reverse(a.hit_sets.len()), s.0, s.1, s.2));
        let varying = sites.iter().filter(|(_, a)| a.hit_sets.len() > 1).count();
        let mixed = sites.iter().filter(|(_, a)| a.mixed > 0).count();
        println!(
            "DBH POOL AUDIT: {} call sites, {} saw more than one value, {varying} with a per-statement hit set that varies, \
             {mixed} that both hit and missed in one statement",
            g.len(),
            sites.len()
        );
        if let Ok(path) = std::env::var("DBH_POOL_OUT") {
            let mut text = String::new();
            for (s, a) in &sites {
                let all = |v: &std::collections::BTreeSet<[u64; 4]>| {
                    v.iter().map(pool_word).collect::<Vec<_>>().join(" ")
                };
                text.push_str(&format!(
                    "{}:{}:{}\t{}\t{}\t{}\t{}\t{}\n",
                    s.0.rsplit('/').next().unwrap_or(""),
                    s.1,
                    s.2,
                    a.stmts,
                    a.hit_sets.len(),
                    a.mixed,
                    all(&a.hits),
                    all(&a.misses)
                ));
            }
            std::fs::write(path, text).expect("write the pool audit");
        }
        for (s, a) in sites {
            let hits: Vec<String> = a.hits.iter().take(24).map(pool_word).collect();
            let misses: Vec<String> = a.misses.iter().take(6).map(pool_word).collect();
            println!(
                "DBH POOL SITE {}:{}:{} stmts {} sets {} hit-sets {} mixed {} | hits {} {:?} | misses {} {:?}",
                s.0.rsplit('/').next().unwrap_or(""),
                s.1,
                s.2,
                a.stmts,
                a.sets.len(),
                a.hit_sets.len(),
                a.mixed,
                a.hits.len(),
                hits,
                a.misses.len(),
                misses
            );
        }
    }

    /// Runs `f` with the builder's constant log on; returns its result and every constant the
    /// pool lacked (value, call site).
    fn with_const_log<T>(f: impl FnOnce() -> T) -> (T, Vec<([u64; 4], String)>) {
        use super::super::builder::CONST_LOG;
        CONST_LOG.with(|l| *l.borrow_mut() = Some(Vec::new()));
        let r = f();
        let log = CONST_LOG
            .with(|l| l.borrow_mut().take())
            .unwrap_or_default();
        if pool_audit_on() {
            pool_audit_add(&log);
        }
        let mut seen = std::collections::HashSet::new();
        let misses = log
            .into_iter()
            .filter(|e| e.2 && seen.insert((e.1, e.0.line(), e.0.file())))
            .map(|(at, key, _)| {
                (
                    key,
                    format!(
                        "{}:{}",
                        at.file().rsplit('/').next().unwrap_or(""),
                        at.line()
                    ),
                )
            })
            .collect();
        (r, misses)
    }

    /// Positional ROM: bodies ordered by (label, instructions, cells, template bytes); one blake3
    /// digest over every body in that order (label, rows, widths, constant and word cells).
    fn rom_digest(rom: &HashMap<u128, Option<Arc<Body>>>) -> ([u8; 32], Vec<u128>) {
        let ser = |b: &Body| -> Vec<u8> {
            // No label: a template seen first under two labels keeps the first thread's
            // (a race), so the label is a diagnostic, not ROM content.
            let mut v = Vec::with_capacity(b.cells() * 12 + 64);
            for c in 0..NUM_CHIPS {
                v.extend_from_slice(&b.rows[c].to_le_bytes());
                v.extend_from_slice(&(b.width[c] as u32).to_le_bytes());
                for (x, w) in b.cst[c].iter().zip(&b.word[c]) {
                    v.extend_from_slice(&canon(x).to_le_bytes());
                    v.extend_from_slice(&w.to_le_bytes());
                }
            }
            v.extend_from_slice(&b.n_words.to_le_bytes());
            v.extend_from_slice(&b.val0.to_le_bytes());
            v
        };
        let mut items: Vec<(&'static str, u32, Vec<u8>, u128)> = rom
            .iter()
            .filter_map(|(h, b)| b.as_ref().map(|b| (b.label, b.n_instrs, ser(b), *h)))
            .collect();
        items.sort_by(|a, b| (a.1, &a.2).cmp(&(b.1, &b.2)));
        let mut hs = blake3::Hasher::new();
        hs.update(b"design-b release rom v1");
        hs.update(&(items.len() as u64).to_le_bytes());
        for it in &items {
            hs.update(&(it.2.len() as u64).to_le_bytes());
            hs.update(&it.2);
        }
        (
            *hs.finalize().as_bytes(),
            items.iter().map(|x| x.3).collect(),
        )
    }

    /// Writes `rom` to `path` in positional order (`order`, from [`rom_digest`]): per body its
    /// lookup key (u128), label, instruction count, word counts, then per chip rows, width and
    /// cells (constant as a canonical u64, word as u32). Little endian.
    fn save_rom(path: &str, rom: &HashMap<u128, Option<Arc<Body>>>, order: &[u128]) {
        let mut v: Vec<u8> = Vec::new();
        v.extend_from_slice(b"DBROM001");
        v.extend_from_slice(&(order.len() as u64).to_le_bytes());
        for h in order {
            let b = rom[h].as_ref().expect("a held body");
            v.extend_from_slice(&h.to_le_bytes());
            v.extend_from_slice(&(b.label.len() as u32).to_le_bytes());
            v.extend_from_slice(b.label.as_bytes());
            v.extend_from_slice(&b.n_instrs.to_le_bytes());
            v.extend_from_slice(&b.n_words.to_le_bytes());
            v.extend_from_slice(&b.val0.to_le_bytes());
            for c in 0..NUM_CHIPS {
                v.extend_from_slice(&b.rows[c].to_le_bytes());
                v.extend_from_slice(&(b.width[c] as u32).to_le_bytes());
                v.extend_from_slice(&(b.cst[c].len() as u64).to_le_bytes());
                for (x, w) in b.cst[c].iter().zip(&b.word[c]) {
                    v.extend_from_slice(&canon(x).to_le_bytes());
                    v.extend_from_slice(&w.to_le_bytes());
                }
            }
        }
        std::fs::write(path, v).expect("write the ROM");
    }

    /// Reads a ROM [`save_rom`] wrote.
    fn load_rom(path: &str) -> HashMap<u128, Option<Arc<Body>>> {
        let d = std::fs::read(path).expect("read the ROM");
        assert_eq!(&d[..8], b"DBROM001", "a ROM file");
        let mut cur = std::io::Cursor::new(&d[8..]);
        let mut take = |n: usize| -> Vec<u8> {
            use std::io::Read;
            let mut v = vec![0u8; n];
            cur.read_exact(&mut v).expect("a whole ROM file");
            v
        };
        let u32_ = |s: Vec<u8>| u32::from_le_bytes(s[..].try_into().unwrap());
        let u64_ = |s: Vec<u8>| u64::from_le_bytes(s[..].try_into().unwrap());
        let n = u64_(take(8)) as usize;
        let mut rom = HashMap::with_capacity(n);
        for _ in 0..n {
            let h = u128::from_le_bytes(take(16)[..].try_into().unwrap());
            let ll = u32_(take(4)) as usize;
            let label: &'static str =
                Box::leak(String::from_utf8(take(ll)).unwrap().into_boxed_str());
            let n_instrs = u32_(take(4));
            let n_words = u32_(take(4));
            let val0 = u32_(take(4));
            let mut rows = [0u32; NUM_CHIPS];
            let mut width = [0usize; NUM_CHIPS];
            let mut cst: [Vec<FE>; NUM_CHIPS] = Default::default();
            let mut word: [Vec<u32>; NUM_CHIPS] = Default::default();
            for c in 0..NUM_CHIPS {
                rows[c] = u32_(take(4));
                width[c] = u32_(take(4)) as usize;
                let k = u64_(take(8)) as usize;
                cst[c].reserve(k);
                word[c].reserve(k);
                for _ in 0..k {
                    cst[c].push(FE::from(u64_(take(8))));
                    word[c].push(u32_(take(4)));
                }
            }
            rom.insert(
                h,
                Some(Arc::new(Body {
                    rows,
                    width,
                    cst,
                    word,
                    n_words,
                    val0,
                    n_instrs,
                    label,
                })),
            );
        }
        rom
    }

    fn hex(b: &[u8]) -> String {
        b.iter().map(|x| format!("{x:02x}")).collect()
    }

    /// The group-cap retry ([`crate::block_whir::SlotPacking::Ordinary`]) against the release key:
    /// each block of `DBG_INPUTS` (comma list of private-input files, `BLOCK_WHIR_ELF`) proved by
    /// the production base twice, with the up-front group-cap choice and with it skipped
    /// ([`crate::block_whir::Deviations::skip_group_cap_choice`]: the packer refuses at the cap and
    /// the retry proves); each proof verified (CPU verifier) and its statement's level 1 closed
    /// against the release ROM (`DBH_ROM_IN`; prepared roots and constants from `DBH_KEY_IN`).
    /// Prints `DBG <input> <arm>` lines; the retry's `ROUTE2 SLOT FALLBACK` line goes to stderr.
    #[test]
    #[ignore = "design B group-cap retry: proves SHA-heavy blocks; box only (card)"]
    fn designb_groupcap_retry() {
        let env = |w: &str| std::env::var(w).unwrap_or_else(|_| panic!("{w}"));
        let elf = std::fs::read(env("BLOCK_WHIR_ELF")).expect("elf");
        let rom: HashMap<u128, Option<Arc<Body>>> = load_rom(&env("DBH_ROM_IN"));
        let (roots, consts) = load_key(&env("DBH_KEY_IN"));
        let enumerated: std::collections::BTreeSet<[u64; 4]> =
            super::super::l1_release::release_words()
                .iter()
                .map(|w| core::array::from_fn(|i| canon(&w[i])))
                .chain(consts.keys().copied())
                .collect();
        let (format, opts, options) = super::super::levels::default_block_base().expect("base");
        let mask = mult_mask();
        let arms: Vec<String> = std::env::var("DBG_ARMS")
            .unwrap_or_else(|_| "upfront,retry".into())
            .split(',')
            .map(str::to_string)
            .collect();
        let mut failed = 0usize;
        for path in env("DBG_INPUTS").split(',') {
            let input = std::fs::read(path).expect("input");
            let name = path.rsplit('/').next().unwrap_or(path);
            for arm in &arms {
                let dev = crate::block_whir::Deviations {
                    skip_group_cap_choice: arm == "retry",
                    ..Default::default()
                };
                eprintln!("DBG {name} {arm}: proving");
                let t = Instant::now();
                let prove = if format.local_lookups() {
                    crate::block_whir::prove_block_whir_local_with
                } else {
                    crate::block_whir::prove_block_whir_with
                };
                let (proof, _) =
                    prove(&elf, &input, &opts, &format, &options, &dev).expect("the block proves");
                let prove_s = t.elapsed().as_secs_f64();
                let t = Instant::now();
                let ok = crate::block_whir::verify_block_whir(&proof, &elf, &opts, &format)
                    .expect("the verifier runs");
                let verify_s = t.elapsed().as_secs_f64();
                let mut st = proof.statement().to_owned();
                drop(proof);
                st.split = None;
                let local: Rom = Mutex::new(rom.clone());
                let (d, misses) = with_const_log(|| schedule_of(&elf, &st, &local, &mask, true));
                let d = d.expect("schedule_of");
                let r = PREP_ROOTS.with(|r| r.borrow().clone());
                let roots_in = r.iter().all(|x| roots.contains(x));
                let outside = misses.iter().filter(|m| !enumerated.contains(&m.0)).count();
                let closed = ok && d.new_instrs == 0 && roots_in && outside == 0;
                println!(
                    "DBG {name} {arm}: groups {} | prove {prove_s:.1}s | verify {ok} ({verify_s:.1}s) | L1 instrs {} new {} \
                     ({} instrs) | roots in key {roots_in} ({} stacks) | constants outside {outside} | {}{}",
                    st.groups.len(),
                    d.instrs.len(),
                    d.new_bodies,
                    d.new_instrs,
                    r.len(),
                    by_label(&d.new_by, 8),
                    if closed { " CLOSED" } else { " MISS" }
                );
                if !d.new_detail.is_empty() {
                    println!("DBG RELNEW {name} {arm}: {}", d.new_detail.join(" | "));
                }
                failed += usize::from(!closed);
            }
        }
        println!(
            "DBG SUMMARY: {} {}",
            failed,
            if failed == 0 { "PASS" } else { "FAIL" }
        );
        assert_eq!(failed, 0, "a group-cap statement off the key or refused");
    }

    /// The release sweep's block-like and page statements (r14's list).
    fn release_blocks() -> Vec<Spec> {
        let mut v = Vec::new();
        for (runtime, private) in [
            (&[][..], 1usize),
            (&[][..], 31),
            (&[][..], 48),
            (&[31u64][..], 0),
            (&[16, 3][..], 0),
            (&[1, 2, 4, 8][..], 21),
            (&[64][..], 64),
        ] {
            v.push(Spec::Pages { runtime, private });
        }
        for h in (2..=21).filter(|h| h % 4 != 0) {
            v.push(Spec::Slot {
                cpu: 13,
                krnd: 1,
                ecdas: 3,
                h,
                runtime: &[],
                private: 0,
            });
        }
        // Page-heavy statements: the page group (pages and once-a-block tables) is cut where it
        // passes the stack, so its last part can hold a column that fills its whole stack.
        const R16X8: [u64; 8] = [16; 8];
        const R16X16: [u64; 16] = [16; 16];
        const R16X26: [u64; 26] = [16; 26];
        const R31X5: [u64; 5] = [31; 5];
        const R1X26: [u64; 26] = [1; 26];
        const R2X13: [u64; 13] = [2; 13];
        for (runtime, private) in [
            (&R16X8[..], 0usize),
            (&R16X16[..], 64),
            (&R16X26[..], 144),
            (&R31X5[..], 31),
            (&R1X26[..], 9),
            (&R2X13[..], 0),
            (&[][..], 144),
            (&[][..], 100),
        ] {
            for h in [8, 16] {
                v.push(Spec::Slot {
                    cpu: 13,
                    krnd: 1,
                    ecdas: 3,
                    h,
                    runtime,
                    private,
                });
            }
        }
        // The last CPU table's ts_base is 4·2^21·k; for k a power of two it is a release
        // constant (absolute in the body), else a literal slot: both variants, every height.
        for cpu in [1usize, 2, 4, 8, 16, 32] {
            for h in 2..=20 {
                v.push(Spec::Slot {
                    cpu,
                    krnd: 1,
                    ecdas: 0,
                    h,
                    runtime: &[],
                    private: 0,
                });
            }
        }
        for (cpu, krnd, ecdas) in [(1, 0, 0), (6, 2, 7), (13, 1, 3), (50, 3, 14), (24, 5, 0)] {
            for h in [4, 8, 12, 16, 20] {
                for (runtime, private) in [(&[][..], 0usize), (&[16u64, 3][..], 21)] {
                    v.push(Spec::Slot {
                        cpu,
                        krnd,
                        ecdas,
                        h,
                        runtime,
                        private,
                    });
                }
            }
        }
        for (cpu, krnd, ecdas) in [(1, 0, 0), (6, 2, 7), (13, 1, 3), (50, 3, 14)] {
            for h in [6, 12, 18] {
                v.push(Spec::Block {
                    cpu,
                    krnd,
                    ecdas,
                    h,
                });
            }
        }
        v
    }

    /// Piece 7: the release ROM from synthetic statements only (`build_release_rom`), its key
    /// (one ROM digest by position, the release constant list, the prepared roots, the shape
    /// table digest), and its closure on every job in `DBH_JOBS` (no job is read to build it).
    /// `DBH_HEIGHTS` (default 0..=26), `DBH_BLOCKS` (0 = no block-like statements),
    /// `DBH_TWICE=1` builds a second time with other workers and compares the digest.
    #[test]
    #[ignore = "design B release ROM: needs DBH_JOBS; box CPU only"]
    fn designb_rom_release() {
        let jobs = read_jobs();
        let workers: usize = std::env::var("DBH_WORKERS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8);
        let heights: Vec<usize> = std::env::var("DBH_HEIGHTS")
            .ok()
            .map(|v| v.split(',').map(|x| x.trim().parse().unwrap()).collect())
            .unwrap_or_else(|| (0..=26).collect());
        let blocks: Vec<Spec> = if std::env::var("DBH_BLOCKS").is_ok_and(|v| v == "0") {
            Vec::new()
        } else {
            release_blocks()
        };
        let mask = mult_mask();
        let elf = std::fs::read(&jobs[0].1).expect("elf");
        println!(
            "DBH RELEASE mix kinds {} {:?}",
            mix_kinds().len(),
            mix_kinds()
        );
        let t0 = Instant::now();
        let rom: Rom = Mutex::new(HashMap::new());
        // `DBH_ROM_IN`: a ROM `DBH_ROM_OUT` wrote (closure only; no roots or constants then).
        let (ok, refused, roots, consts) = match std::env::var("DBH_ROM_IN") {
            Ok(path) => {
                *rom.lock().unwrap() = load_rom(&path);
                // `DBH_KEY_IN`: the sweep's prepared roots and constants `DBH_KEY_OUT` wrote.
                match std::env::var("DBH_KEY_IN") {
                    Ok(k) => {
                        let (r, c) = load_key(&k);
                        (0, 0, r, c)
                    }
                    Err(_) => (0, 0, Vec::new(), Default::default()),
                }
            }
            Err(_) => build_release_rom(&elf, &rom, &mask, workers, &heights, &blocks),
        };
        if let Ok(path) = std::env::var("DBH_KEY_OUT") {
            save_key(&path, &roots, &consts);
        }
        // The enumerated release constant list: today's list and every constant the sweep's
        // emissions asked for that the pool lacked (the closed pool's fresh rows).
        let today: std::collections::BTreeSet<[u64; 4]> = super::super::l1_release::release_words()
            .iter()
            .map(|w| core::array::from_fn(|i| canon(&w[i])))
            .collect();
        let mut by_site: HashMap<&str, usize> = HashMap::new();
        for (k, at) in &consts {
            if !today.contains(k) {
                *by_site.entry(at.as_str()).or_default() += 1;
            }
        }
        let mut bs: Vec<_> = by_site.into_iter().collect();
        bs.sort_by_key(|x| std::cmp::Reverse(x.1));
        let enumerated: std::collections::BTreeSet<[u64; 4]> = today
            .iter()
            .copied()
            .chain(consts.keys().copied())
            .collect();
        println!(
            "DBH RELEASE CONSTS: today's list {} words; the sweep asked for {} constants outside it; enumerated list {} \
             words | new by site: {:?}",
            today.len(),
            enumerated.len() - today.len(),
            enumerated.len(),
            bs
        );
        if let Ok(path) = std::env::var("DBH_CONSTS_OUT") {
            let text: String = enumerated
                .iter()
                .map(|w| {
                    format!(
                        "    [{:#x}, {:#x}, {:#x}, {:#x}],\n",
                        w[0], w[1], w[2], w[3]
                    )
                })
                .collect();
            std::fs::write(path, text).expect("write the list");
        }
        let build_s = t0.elapsed().as_secs_f64();
        // `DBH_UNION_LEARN=n`: also learn the LAST `n` jobs into the ROM (learned + enumerated);
        // the closure is then reported on the other jobs (the giant is the first).
        let learn_n: usize = std::env::var("DBH_UNION_LEARN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        if learn_n > 0 {
            let enum_n = rom.lock().unwrap().values().flatten().count();
            let n = learn_n.min(jobs.len());
            run_jobs(&jobs[jobs.len() - n..], workers, &|_, elf, path| {
                schedule_of(elf, &statement_of(path), &rom, &mask, true).expect("schedule_of");
            });
            let all_n = rom.lock().unwrap().values().flatten().count();
            println!(
                "DBH UNION learned {learn_n} jobs: bodies {enum_n} enumerated + {} learned",
                all_n - enum_n
            );
        }
        let jobs: Vec<(u64, String, String)> =
            jobs[..jobs.len() - learn_n.min(jobs.len())].to_vec();
        let frozen: HashMap<u128, Option<Arc<Body>>> = rom.lock().unwrap().clone();
        let (nb, ni, nc) = rom_size(&frozen);
        let (dig, order) = rom_digest(&frozen);
        if let Ok(path) = std::env::var("DBH_ROM_OUT") {
            save_rom(&path, &frozen, &order);
            println!("DBH RELEASE ROM written to {path}");
        }
        let t1 = Instant::now();
        let table = super::super::whir_block::lean_plan::ShapeTable::from_release(&elf)
            .expect("shape table");
        let shape_digest = table.digest();
        let release: Vec<u64> = super::super::l1_release::release_words()
            .iter()
            .flat_map(|w| w.iter().map(canon).collect::<Vec<_>>())
            .collect();
        let mut kh = blake3::Hasher::new();
        kh.update(b"design-b verifier key v1");
        kh.update(&dig);
        kh.update(&(release.len() as u64).to_le_bytes());
        for x in &release {
            kh.update(&x.to_le_bytes());
        }
        kh.update(&(roots.len() as u64).to_le_bytes());
        for r in &roots {
            kh.update(r);
        }
        kh.update(&shape_digest);
        let key = kh.finalize();
        println!(
            "DBH RELEASE ROM: specs ok {ok} refused {refused} | bodies {nb} (positional ids 0..{}) instrs {ni} cells {nc} \
             ({:.1} MB at 12 B) | build {build_s:.1}s on {workers} workers | rom digest {} | release words {} | \
             prepared roots {} | shape table digest {} ({:.2}s) | KEY {}",
            order.len(),
            nc as f64 * 12.0 / 1e6,
            hex(&dig),
            release.len() / 4,
            roots.len(),
            hex(&shape_digest),
            t1.elapsed().as_secs_f64(),
            hex(key.as_bytes())
        );
        let mut fam: HashMap<&'static str, (usize, u64)> = HashMap::new();
        for b in frozen.values().flatten() {
            let e = fam.entry(b.label).or_default();
            e.0 += 1;
            e.1 += b.n_instrs as u64;
        }
        let mut fam: Vec<(&'static str, usize, u64)> =
            fam.into_iter().map(|(l, (n, i))| (l, n, i)).collect();
        fam.sort_by_key(|x| std::cmp::Reverse(x.2));
        println!("DBH RELEASE families: {}", by_label(&fam, 25));
        if std::env::var("DBH_TWICE").is_ok_and(|v| v == "1") {
            let rom2: Rom = Mutex::new(HashMap::new());
            let w2 = (workers / 2).max(1);
            build_release_rom(&elf, &rom2, &mask, w2, &heights, &blocks);
            let (dig2, _) = rom_digest(&rom2.lock().unwrap());
            println!(
                "DBH RELEASE TWICE: digest {} on {w2} workers: {}",
                hex(&dig2),
                if dig2 == dig { "EQUAL" } else { "DIFFERS" }
            );
        }
        // Closure on every job.
        let dump = std::env::var("DBH_DUMP").is_ok_and(|v| v == "1");
        let cuts: Vec<String> = std::env::var("DBH_CUTS")
            .ok()
            .map(|v| {
                v.split(',')
                    .map(|x| x.trim().to_string())
                    .filter(|x| !x.is_empty())
                    .collect()
            })
            .unwrap_or_default();
        let cut_out: Mutex<Vec<(String, bool)>> = Mutex::new(Vec::new());
        let cuts_only = std::env::var("DBH_CUTS_ONLY").is_ok_and(|v| v == "1");
        let tested = run_jobs(&jobs, workers, &|block, elf, path| {
            // `DBH_CUTS_ONLY=1`: the two-card cuts alone (the one-card closure skipped).
            let one = if cuts_only {
                (block, 0, true, 0)
            } else {
                let local: Rom = Mutex::new(frozen.clone());
                let ((ds, prep), misses) = with_const_log(|| close_job(elf, path, &local, &mask));
                if dump {
                    println!("DBH DUMP {block}: {prep}");
                }
                let legs = ds.len();
                let d = merge_derived(ds).expect("a level-1 program");
                let outside: Vec<&([u64; 4], String)> = misses
                    .iter()
                    .filter(|m| !enumerated.contains(&m.0))
                    .collect();
                let mut os: HashMap<&str, usize> = HashMap::new();
                for m in &outside {
                    *os.entry(m.1.as_str()).or_default() += 1;
                }
                println!(
                    "DBH CONSTS {block}: pool misses {} (distinct value, site), outside the enumerated list {} {:?}",
                    misses.len(),
                    outside.len(),
                    os
                );
                let r = PREP_ROOTS.with(|r| r.borrow().clone());
                let roots_in = r.iter().all(|x| roots.contains(x));
                println!(
                    "DBH REL {block}: programs {legs} instrs {} new {} ({} instrs) | roots in key {roots_in} | {}{}",
                    d.instrs.len(),
                    d.new_bodies,
                    d.new_instrs,
                    by_label(&d.new_by, 8),
                    if d.new_instrs == 0 { " CLOSED" } else { "" }
                );
                if !d.new_detail.is_empty() {
                    println!("DBH RELNEW {block}: {}", d.new_detail.join(" | "));
                }
                (block, d.new_instrs, roots_in, outside.len())
            };
            // `DBH_CUTS`: the job's two-card form under each named cut, every range leaf closed
            // against the frozen ROM (a fresh copy per cut).
            for cut in &cuts {
                let st2 = two_card_statement(elf, path);
                let n = st2.groups.len();
                if n < 2 {
                    println!("DBH CUT {block} {cut}: one group, no two-card form");
                    continue;
                }
                let c = match cut.as_str() {
                    "half" => n / 2,
                    "last" => n - 1,
                    x => x.parse::<usize>().expect("a cut").clamp(1, n - 1),
                };
                let bytes: Vec<u8> = (0..n).map(|g| u8::from(g >= c)).collect();
                let map = super::super::cluster_levels::LeafMap::decode(&bytes, n).expect("map");
                let local2: Rom = Mutex::new(frozen.clone());
                let (r, misses2) =
                    with_const_log(|| schedule_range_leaves(elf, &st2, &map, &local2, &mask));
                match r.and_then(|(ds, _)| merge_derived(ds)) {
                    Ok(d2) => {
                        let r2 = PREP_ROOTS.with(|r| r.borrow().clone());
                        let roots_in2 = r2.iter().all(|x| roots.contains(x));
                        let out2 = misses2
                            .iter()
                            .filter(|m| !enumerated.contains(&m.0))
                            .count();
                        let ok = d2.new_instrs == 0 && roots_in2 && out2 == 0;
                        println!(
                            "DBH CUT {block} {cut}@{c}/{n}: new {} ({} instrs) | roots in key {roots_in2} | constants outside {out2} | {}{}",
                            d2.new_bodies,
                            d2.new_instrs,
                            by_label(&d2.new_by, 8),
                            if ok { " CLOSED" } else { " MISS" }
                        );
                        if !d2.new_detail.is_empty() {
                            println!("DBH CUTNEW {block} {cut}: {}", d2.new_detail.join(" | "));
                        }
                        cut_out.lock().unwrap().push((cut.clone(), ok));
                    }
                    Err(e) => {
                        let line: String =
                            e.lines().next().unwrap_or("").chars().take(200).collect();
                        println!("DBH CUT {block} {cut}@{c}/{n}: refused: {line}");
                        cut_out.lock().unwrap().push((cut.clone(), false));
                    }
                }
            }
            one
        });
        for cut in &cuts {
            let v = cut_out.lock().unwrap();
            let all = v.iter().filter(|x| &x.0 == cut).count();
            let ok = v.iter().filter(|x| &x.0 == cut && x.1).count();
            println!(
                "DBH CUT SUMMARY {cut}: {ok} / {all} close (bodies, roots and constants){}",
                if ok == all { " PASS" } else { " FAIL" }
            );
        }
        if pool_audit_on() {
            pool_audit_report();
        }
        if key_audit::on() {
            key_audit::report();
        }
        let n = tested.len();
        let zero = tested.iter().filter(|t| t.1 == 0).count();
        let mut ni: Vec<f64> = tested.iter().map(|t| t.1 as f64).collect();
        println!(
            "DBH RELEASE SUMMARY: tested {n}, closed {zero} ({:.1} %) | new instrs p50 {:.0} p90 {:.0} max {:.0} | \
             roots in key {} / {n} | constants all in the enumerated list {} / {n} | {}",
            100.0 * zero as f64 / n.max(1) as f64,
            pct(&mut ni, 0.5),
            pct(&mut ni, 0.9),
            pct(&mut ni, 1.0),
            tested.iter().filter(|t| t.2).count(),
            tested.iter().filter(|t| t.3 == 0).count(),
            if zero == n { "PASS" } else { "FAIL" }
        );
    }
    /// Shape fuzzer: splitmix64.
    fn sm64(x: &mut u64) -> u64 {
        *x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *x;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// One fuzzed statement's recipe.
    #[derive(Clone, Debug)]
    struct Fz {
        rows: Vec<(String, usize, usize)>,
        alone: Vec<String>,
        runtime: Vec<u64>,
        private: usize,
        gov: u8,
        pack: &'static str,
        out: usize,
        cut: u64,
        style: &'static str,
    }

    /// Shape fuzzer: a random statement recipe from `seed`. Styles: `real` (full tables at the
    /// chunk height, a partial last one), `wild` (every table at an independent random height
    /// 0..=27, clamped to its kind's cap), `sparse` (few kinds, random heights). Rare kinds are
    /// drawn in on purpose; counts up to 9 a kind (past the class lists), CPU up to 512; runtime
    /// pages now and then up to the cap; five packings (prover, governance-like, slot packer,
    /// random runs, every table alone).
    fn fuzz_recipe(seed: u64) -> Fz {
        let mut x = seed;
        let mut r = |n: u64| sm64(&mut x) % n.max(1);
        // `DBF_REACH=1`: production-reachable recipes only (chunked families, the streaming packer,
        // ethrex's 192-byte output, page counts as real blocks have them).
        let reach = std::env::var("DBF_REACH").is_ok_and(|v| v == "1");
        let style = if reach {
            "real"
        } else {
            ["real", "wild", "sparse"][r(3) as usize]
        };
        let kinds = mix_kinds();
        let p_in: u64 = match style {
            "sparse" => 12,
            _ => [25, 50, 90][r(3) as usize],
        };
        let calls = landed();
        let rare: Vec<&str> = kinds
            .iter()
            .copied()
            .filter(|k| {
                calls.iter().any(|c| c.name() == *k)
                    || ["KECCAK_W", "KECCAK_RND", "ECDAS", "ECSM", "ECREC_W"].contains(k)
            })
            .collect();
        let mut chosen: Vec<&str> = kinds
            .iter()
            .copied()
            .filter(|k| *k == "CPU" || r(100) < p_in)
            .collect();
        if r(2) == 0 && !rare.is_empty() {
            for _ in 0..1 + r(4) {
                let k = rare[r(rare.len() as u64) as usize];
                if !chosen.contains(&k) {
                    chosen.push(k);
                }
            }
        }
        // The two tables every block states.
        for k in ["CPU", "MEMW_R"] {
            if !chosen.contains(&k) {
                chosen.push(k);
            }
        }
        let mut rows: Vec<(String, usize, usize)> = Vec::new();
        for &k in &chosen {
            let call = calls.iter().find(|c| c.name() == k).copied();
            let max_t = if k == "CPU" {
                512
            } else if k == "ECREC_W" {
                8
            } else {
                call.and_then(|c| c.caps())
                    .map_or(64, |c| c.max_tables)
                    .clamp(1, 64)
            };
            let n = if reach {
                if k == "CPU" {
                    1 + r(64) as usize
                } else if r(3) == 0 {
                    1 + r(9) as usize
                } else {
                    1
                }
            } else if k == "CPU" {
                match r(20) {
                    0 => 128 + r(385) as usize,
                    1..=3 => 25 + r(103) as usize,
                    4 => 511,
                    _ => [1usize, 1, 2, 3, 5, 6, 7, 8, 13, 24][r(10) as usize],
                }
            } else {
                match r(10) {
                    0 => max_t,
                    1..=4 => 1 + r(max_t.min(9) as u64) as usize,
                    _ => 1,
                }
            }
            .clamp(1, max_t);
            if style == "real" {
                let full = kind_height(k, 21);
                if n > 1 {
                    rows.push((k.to_string(), full, n - 1));
                }
                let last = kind_height(k, r(full as u64 + 1) as usize);
                rows.push((k.to_string(), last, 1));
            } else {
                for _ in 0..n {
                    // Heights 0..=27, extra weight on 22..=27 and on 27.
                    let h = match r(4) {
                        0 => 22 + r(6) as usize,
                        1 => 27,
                        _ => r(28) as usize,
                    };
                    // The word families are refused past 2^21 (a statement rule).
                    // So is MEMW_R past 2^28 rows in all: at most 2^21 a table here.
                    let h = if k == "MEMW_R" || crate::tables::word_cpu::WORD_TABLES.contains(&k) {
                        h.min(crate::block_whir::BLOCK_WORD_MAX_VARS)
                    } else {
                        h
                    };
                    rows.push((k.to_string(), kind_height(k, h), 1));
                }
            }
        }
        let partner_h = r(22) as usize;
        add_partners(&mut rows, partner_h);
        // JUMPDEST_STEP: one to as many tables as JUMPDEST holds.
        let count = |rows: &Vec<(String, usize, usize)>, k: &str| -> usize {
            rows.iter().filter(|x| x.0 == k).map(|x| x.2).sum()
        };
        let jd = count(&rows, "JUMPDEST");
        while jd > 0 && count(&rows, "JUMPDEST_STEP") > jd {
            let i = rows
                .iter()
                .rposition(|x| x.0 == "JUMPDEST_STEP")
                .expect("a step table");
            if rows[i].2 > 1 {
                rows[i].2 -= 1;
            } else {
                rows.remove(i);
            }
        }
        let mut runtime = Vec::new();
        if r(2) == 0 {
            let big = !reach && r(25) == 0;
            let ranges = if r(5) == 0 { 30 } else { 6 };
            for _ in 0..1 + r(ranges) {
                let c = match r(7) {
                    0 => 1,
                    1 => 1 + r(4),
                    2 => 16,
                    3 => 31 + r(40),
                    4 => 64,
                    5 if big => 1 + r(crate::block_whir::BLOCK_MAX_RUNTIME_PAGES),
                    _ => 1 + r(300),
                };
                runtime.push(c);
            }
            let cap = if big {
                crate::block_whir::BLOCK_MAX_RUNTIME_PAGES
            } else {
                600
            };
            let mut total = 0u64;
            runtime.retain(|&c| {
                total += c;
                total <= cap
            });
        }
        let private = match r(8) {
            0 | 1 => 0,
            2 => 1,
            3 => 9 + r(15) as usize,
            4 => 31 + r(40) as usize,
            5 => 100 + r(60) as usize,
            6 if !reach => crate::tables::page::max_private_input_pages().min(300),
            7 if r(2) == 0 => [127usize, 128, 63, 64, 65, 129][r(6) as usize],
            _ => r(64) as usize,
        };
        let (gov, pack) = match if reach { 4 } else { r(6) } {
            0 => (0u8, "prover"),
            1 => (1, "gov"),
            2 => (2, "slot"),
            3 => (3, "runs"),
            4 => (4, "stream"),
            _ => (0, "alone"),
        };
        let out = match if reach { 9 } else { r(10) } {
            0 => 193,
            1 => 4,
            2 => 1024,
            _ => 192,
        };
        let alone: Vec<String> = match pack {
            "alone" => chosen.iter().map(|k| k.to_string()).collect(),
            "prover" if r(3) == 0 => chosen
                .iter()
                .filter(|_| r(3) == 0)
                .map(|k| k.to_string())
                .collect(),
            _ => Vec::new(),
        };
        let cut = sm64(&mut x);
        Fz {
            rows,
            alone,
            runtime,
            private,
            gov,
            pack,
            out,
            cut,
            style,
        }
    }

    fn fz_shape(f: &Fz) -> String {
        let mut by: std::collections::BTreeMap<&str, Vec<String>> = Default::default();
        for (k, h, n) in &f.rows {
            by.entry(k.as_str()).or_default().push(if *n > 1 {
                format!("{h}x{n}")
            } else {
                format!("{h}")
            });
        }
        let rt: u64 = f.runtime.iter().sum();
        format!(
            "style {} pack {} out {} alone {} runtime {}r/{}p private {} | {}",
            f.style,
            f.pack,
            f.out,
            f.alone.len(),
            f.runtime.len(),
            rt,
            f.private,
            by.iter()
                .map(|(k, v)| format!("{k}:{}", v.join(",")))
                .collect::<Vec<_>>()
                .join(" ")
        )
    }

    /// Shape fuzzer: `DBF_N` random statements (seed `DBF_SEED`, indexes from `DBF_START`), each
    /// run through the level-1 closure against the release ROM built here from r14's sweep
    /// (heights 0..=21, written to `DBH_ROM_OUT`; or `DBH_ROM_IN`, then no constants or roots),
    /// plus the closed-pool constants against the sweep's enumerated list, the prepared roots
    /// against the sweep's, the governance decision, and under `DBF_TIERS=1` (feature
    /// `canon-tiers`) the covering rule's tier at every level (every `DBF_TIER_EVERY`-th). A
    /// statement the plan refuses is not a legal statement: counted apart, by refusal class.
    #[test]
    #[ignore = "design B shape fuzzer: needs DBF_ELF; box CPU only"]
    fn designb_shape_fuzz() {
        let elf = std::fs::read(std::env::var("DBF_ELF").expect("DBF_ELF")).expect("elf");
        let env_n = |k: &str, d: u64| -> u64 {
            std::env::var(k)
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(d)
        };
        let workers = env_n("DBH_WORKERS", 8) as usize;
        let n = env_n("DBF_N", 1000);
        let seed = env_n("DBF_SEED", 1);
        let start = env_n("DBF_START", 0);
        let tiers = std::env::var("DBF_TIERS").is_ok_and(|v| v == "1");
        let tier_every = env_n("DBF_TIER_EVERY", 1).max(1);
        let mask = mult_mask();
        let rom: Rom = Mutex::new(HashMap::new());
        let t0 = Instant::now();
        let (roots, consts) = match std::env::var("DBH_ROM_IN") {
            Ok(path) => {
                *rom.lock().unwrap() = load_rom(&path);
                // `<rom>.key`: the sweep's roots and constants, when written beside it.
                match std::fs::read_to_string(format!("{path}.key")) {
                    Ok(text) => {
                        let mut roots = Vec::new();
                        let mut consts = std::collections::BTreeMap::new();
                        for line in text.lines() {
                            let mut it = line.split(' ');
                            match it.next() {
                                Some("R") => roots.push(
                                    it.next()
                                        .unwrap_or("")
                                        .as_bytes()
                                        .chunks(2)
                                        .map(|c| {
                                            u8::from_str_radix(std::str::from_utf8(c).unwrap(), 16)
                                                .unwrap()
                                        })
                                        .collect::<Vec<u8>>(),
                                ),
                                Some("C") => {
                                    let w: Vec<u64> = it.map(|x| x.parse().unwrap()).collect();
                                    consts.insert([w[0], w[1], w[2], w[3]], String::new());
                                }
                                _ => {}
                            }
                        }
                        (Some(roots), Some(consts))
                    }
                    Err(_) => (None, None),
                }
            }
            Err(_) => {
                // `DBF_HEIGHTS=lo..hi` (default r14's 0..21); `DBF_OUTS=a,b`: the sweep's All / Gov
                // statements again at each output length (r15).
                let (lo, hi) = std::env::var("DBF_HEIGHTS")
                    .ok()
                    .and_then(|v| {
                        let (a, b) = v.split_once("..")?;
                        Some((a.parse().ok()?, b.parse().ok()?))
                    })
                    .unwrap_or((0usize, 21usize));
                let heights: Vec<usize> = (lo..=hi).collect();
                let mut blocks = release_blocks();
                for out in env_list("DBF_OUTS", "") {
                    let out: usize = out.parse().expect("an output length");
                    for h in [0usize, 4, 8, 12, 16, 21] {
                        for gov in [0u8, 1, 2] {
                            blocks.push(Spec::Out { out, h, gov });
                        }
                    }
                }
                let (ok, refused, roots, consts) =
                    build_release_rom(&elf, &rom, &mask, workers, &heights, &blocks);
                println!(
                    "DBF ROM built: specs ok {ok} refused {refused}, roots {}, sweep constants {}",
                    roots.len(),
                    consts.len()
                );
                (Some(roots), Some(consts))
            }
        };
        let enumerated: Option<std::collections::BTreeSet<[u64; 4]>> = consts.map(|c| {
            super::super::l1_release::release_words()
                .iter()
                .map(|w| core::array::from_fn(|i| canon(&w[i])))
                .chain(c.keys().copied())
                .collect()
        });
        let frozen: HashMap<u128, Option<Arc<Body>>> = rom.lock().unwrap().clone();
        let (nb, ni, nc) = rom_size(&frozen);
        let (dig, order) = rom_digest(&frozen);
        println!(
            "DBF ROM: bodies {nb} instrs {ni} cells {nc} ({:.1} MB) digest {} in {:.1}s | constants list {:?} | roots {:?}",
            nc as f64 * 12.0 / 1e6,
            hex(&dig),
            t0.elapsed().as_secs_f64(),
            enumerated.as_ref().map(|e| e.len()),
            roots.as_ref().map(|r| r.len())
        );
        if let Ok(path) = std::env::var("DBH_ROM_OUT") {
            save_rom(&path, &frozen, &order);
            let mut key = String::new();
            for r in roots.iter().flatten() {
                key.push_str(&format!("R {}\n", hex(r)));
            }
            for w in enumerated.iter().flatten() {
                key.push_str(&format!("C {} {} {} {}\n", w[0], w[1], w[2], w[3]));
            }
            std::fs::write(format!("{path}.key"), key).expect("the key file");
            println!("DBF ROM written to {path} (+ .key)");
        }
        // `DBF_EVAL_IDS=i,j,..`: the host evaluation of those statements (the same recipes), timed
        // on 12 threads and 1 thread (`evaluate`), one statement at a time; nothing else runs.
        if let Ok(ids) = std::env::var("DBF_EVAL_IDS") {
            let gate = RwLock::new(());
            let pools = (
                rayon::ThreadPoolBuilder::new()
                    .num_threads(12)
                    .build()
                    .unwrap(),
                rayon::ThreadPoolBuilder::new()
                    .num_threads(1)
                    .build()
                    .unwrap(),
            );
            for i in ids.split(',').map(|x| x.trim().parse::<u64>().unwrap()) {
                let f = fuzz_recipe(seed.wrapping_mul(0x0100_0000_01b3) ^ (i + 1));
                FUZZ_CUT.with(|c| c.set(f.cut));
                FUZZ_OUT.with(|c| c.set(Some(f.out)));
                let local: Rom = Mutex::new(frozen.clone());
                let d = synth_full(&elf, &f.rows, &f.alone, &f.runtime, f.private, f.gov)
                    .and_then(|st| schedule_of(&elf, &st, &local, &mask, true))
                    .expect("a legal statement");
                let o = evaluate(&format!("fz{i}"), i, &d, &local, &mask, &gate, &pools);
                println!(
                    "DBF EVAL {i}: ok {} | eval 12 thr {:.2} ms, 1 thr {:.2} ms, layout {:.2} ms | E+W {} pages {} | \
                     segs {} words {} | L1 instrs {}",
                    o.ok,
                    o.eval12_ms,
                    o.eval1_ms,
                    o.lay_ms,
                    o.ew,
                    o.pages,
                    d.segs,
                    d.words_total,
                    d.instrs.len()
                );
            }
            return;
        }
        #[derive(Default)]
        struct Tally {
            closed: usize,
            refused: usize,
            missed: usize,
            tiered: usize,
            forced: usize,
            tier_err: usize,
            governed: usize,
            ungoverned: usize,
            ungov_missed: usize,
            const_out: usize,
            roots_out: usize,
            reach: usize,
            reach_closed: usize,
        }
        let next = std::sync::atomic::AtomicU64::new(start);
        let heavy = Mutex::new(());
        let heavy_at = env_n("DBF_HEAVY_TABLES", 30) as usize;
        // Past this estimate a statement is not run (its emission would pass the box's memory).
        let skip_at = env_n("DBF_SKIP_TABLES", 120) as usize;
        let tally = Mutex::new(Tally::default());
        let miss_fam = Mutex::new(HashMap::<&'static str, (usize, u64)>::new());
        let refusals = Mutex::new(HashMap::<String, usize>::new());
        let ungov = Mutex::new(HashMap::<String, usize>::new());
        let tier_mix = Mutex::new(std::collections::BTreeMap::<String, usize>::new());
        let t1 = Instant::now();
        std::thread::scope(|sc| {
            for _ in 0..workers {
                sc.spawn(|| {
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        if i >= start + n {
                            break;
                        }
                        let t = Instant::now();
                        let f = fuzz_recipe(seed.wrapping_mul(0x0100_0000_01b3) ^ (i + 1));
                        FUZZ_CUT.with(|c| c.set(f.cut));
                        FUZZ_OUT.with(|c| c.set(Some(f.out)));
                        let do_tiers = tiers && i % tier_every == 0;
                        KEEP_PLAN.with(|k| k.set(do_tiers));
                        super::super::whir_block::GOV_SEEN_FOR_TEST.with(|g| g.borrow_mut().take());
                        // Statements of many tables emit tens of millions of instructions: one at a
                        // time (RSS).
                        // The emission grows with the level-1 groups (each opens its own stack):
                        // packings of one table a group (alone, gov, runs) about one a table.
                        let n_tab: usize = f.rows.iter().map(|x| x.2).sum();
                        let pages = f.runtime.iter().sum::<u64>() as usize + f.private;
                        let tables = match f.pack {
                            "alone" | "gov" | "runs" => n_tab,
                            _ => n_tab / 4,
                        } + pages / 16;
                        if tables > skip_at {
                            println!("DBF SKIPPED {i}: about {tables} level-1 groups | {}", fz_shape(&f));
                            continue;
                        }
                        let _heavy = (tables > heavy_at).then(|| heavy.lock().unwrap());
                        let local: Rom = Mutex::new(frozen.clone());
                        let (r, misses) = with_const_log(|| {
                            synth_full(&elf, &f.rows, &f.alone, &f.runtime, f.private, f.gov)
                                .and_then(|st| schedule_of(&elf, &st, &local, &mask, true))
                        });
                        drop(local);
                        KEEP_PLAN.with(|k| k.set(false));
                        let plan = LAST_PLAN.with(|p| p.borrow_mut().take());
                        let gov = super::super::whir_block::GOV_SEEN_FOR_TEST
                            .with(|g| g.borrow_mut().take())
                            .unwrap_or_else(|| "?".into());
                        let shape = fz_shape(&f);
                        // Process peak RSS (GB) since the last reset (one worker: this statement's).
                        let hwm = std::fs::read_to_string("/proc/self/status")
                            .ok()
                            .and_then(|t| {
                                t.lines()
                                    .find(|l| l.starts_with("VmHWM"))
                                    .and_then(|l| l.split_whitespace().nth(1))
                                    .and_then(|v| v.parse::<f64>().ok())
                            })
                            .map_or(0.0, |kb| kb / 1048576.0);
                        if workers == 1 {
                            let _ = std::fs::write("/proc/self/clear_refs", "5");
                        }
                        let shape = format!("hwm {hwm:.1}G | {shape}");
                        let d = match r {
                            Err(e) => {
                                drop(plan);
                                let line: String =
                                    e.lines().next().unwrap_or("").chars().take(160).collect();
                                println!("DBF REFUSED {i}: {line} | {shape}");
                                tally.lock().unwrap().refused += 1;
                                let class: String = line
                                    .chars()
                                    .map(|c| if c.is_ascii_digit() { '#' } else { c })
                                    .take(90)
                                    .collect();
                                *refusals.lock().unwrap().entry(class).or_default() += 1;
                                continue;
                            }
                            Ok(d) => d,
                        };
                        let emit_s = t.elapsed().as_secs_f64();
                        let c_out = enumerated.as_ref().map_or(0, |e| {
                            misses.iter().filter(|m| !e.contains(&m.0)).count()
                        });
                        let r_out = roots.as_ref().map_or(0, |rs| {
                            PREP_ROOTS.with(|p| p.borrow().iter().filter(|x| !rs.contains(x)).count())
                        });
                        let mut tier_txt = String::new();
                        if do_tiers {
                            let tr = plan
                                .as_ref()
                                .ok_or_else(|| "no plan kept".to_string())
                                .and_then(super::super::levels::fuzz_tier_chain);
                            tier_txt = match tr {
                                Ok(v) => {
                                    let forced = v.iter().any(|x| x.2);
                                    let key = v
                                        .iter()
                                        .map(|x| {
                                            format!(
                                                "L{}:{}{}",
                                                x.0,
                                                x.1,
                                                if x.2 { "!FORCED" } else { "" }
                                            )
                                        })
                                        .collect::<Vec<_>>()
                                        .join(" ");
                                    {
                                        let mut tl = tally.lock().unwrap();
                                        tl.tiered += 1;
                                        tl.forced += usize::from(forced);
                                    }
                                    *tier_mix.lock().unwrap().entry(key.clone()).or_default() += 1;
                                    format!(
                                        " | tiers {key} groups {:?} levels {}",
                                        v.iter().map(|x| x.3).collect::<Vec<_>>(),
                                        v.len()
                                    )
                                }
                                Err(e) => {
                                    tally.lock().unwrap().tier_err += 1;
                                    let line: String =
                                        e.lines().next().unwrap_or("").chars().take(160).collect();
                                    format!(" | tiers ERROR {line}")
                                }
                            };
                        }
                        drop(plan);
                        let closed = d.new_instrs == 0;
                        let is_gov = gov == "governed";
                        // Class (i), production-reachable: chunked families (full tables and one
                        // partial last, every height <= 21), the streaming packer, governed, 192 bytes.
                        let reachable = f.style == "real"
                            && f.pack == "stream"
                            && f.out == 192
                            && is_gov
                            && f.rows.iter().all(|x| x.1 <= 21);
                        {
                            let mut tl = tally.lock().unwrap();
                            if reachable {
                                tl.reach += 1;
                                tl.reach_closed += usize::from(closed);
                            }
                        }
                        {
                            let mut tl = tally.lock().unwrap();
                            if closed {
                                tl.closed += 1;
                            } else {
                                tl.missed += 1;
                            }
                            if is_gov {
                                tl.governed += 1;
                            } else {
                                tl.ungoverned += 1;
                                tl.ungov_missed += usize::from(!closed);
                            }
                            tl.const_out += usize::from(c_out > 0);
                            tl.roots_out += usize::from(r_out > 0);
                        }
                        if !is_gov {
                            let class: String = gov
                                .chars()
                                .map(|c| if c.is_ascii_digit() { '#' } else { c })
                                .take(80)
                                .collect();
                            *ungov.lock().unwrap().entry(class).or_default() += 1;
                        }
                        if !closed {
                            let mut mf = miss_fam.lock().unwrap();
                            for &(l, b, ins) in &d.new_by {
                                let e = mf.entry(l).or_default();
                                e.0 += b;
                                e.1 += ins;
                            }
                        }
                        println!(
                            "DBF STMT {i}: {} instrs, new {} ({} instrs){} | {} {} | consts out {c_out} roots out {r_out} | \
                             eval segs {} words {} | {emit_s:.1}s/{:.1}s{tier_txt} | {shape}",
                            d.instrs.len(),
                            d.new_bodies,
                            d.new_instrs,
                            if closed { " CLOSED" } else { " MISS" },
                            if is_gov { "governed" } else { "UNGOVERNED" },
                            if reachable { "CLASS-I" } else { "class-ii" },
                            d.segs,
                            d.words_total,
                            t.elapsed().as_secs_f64()
                        );
                        if !closed {
                            println!(
                                "DBF MISS {i}: {} || {}",
                                by_label(&d.new_by, 8),
                                d.new_detail.join(" | ")
                            );
                        }
                    }
                });
            }
        });
        let tl = tally.into_inner().unwrap();
        let legal = tl.closed + tl.missed;
        let mut mf: Vec<(&'static str, usize, u64)> = miss_fam
            .into_inner()
            .unwrap()
            .into_iter()
            .map(|(l, (b, i))| (l, b, i))
            .collect();
        mf.sort_by_key(|x| std::cmp::Reverse(x.2));
        let mut rf: Vec<(String, usize)> = refusals.into_inner().unwrap().into_iter().collect();
        rf.sort_by_key(|x| std::cmp::Reverse(x.1));
        for (c, k) in &rf {
            println!("DBF REFUSAL CLASS x{k}: {c}");
        }
        let mut ug: Vec<(String, usize)> = ungov.into_inner().unwrap().into_iter().collect();
        ug.sort_by_key(|x| std::cmp::Reverse(x.1));
        for (c, k) in &ug {
            println!("DBF UNGOVERNED CLASS x{k}: {c}");
        }
        for (k, c) in tier_mix.into_inner().unwrap() {
            println!("DBF TIER MIX x{c}: {k}");
        }
        println!(
            "DBF CLASS I (production-reachable): closed {} / {} | CLASS II (format-legal only): closed {} / {}",
            tl.reach_closed,
            tl.reach,
            tl.closed - tl.reach_closed,
            legal - tl.reach
        );
        println!(
            "DBF SUMMARY: fuzzed {n} (seed {seed}, from {start}) | legal {legal}, refused {} | L1 closed {} / {legal} \
             ({:.1} %), missed {} | governed {} ungoverned {} (missed {}) | constants outside the list {} | roots \
             outside {} | miss families {} | tiers run {} forced {} errors {} | {:.1}s on {workers} workers",
            tl.refused,
            tl.closed,
            100.0 * tl.closed as f64 / legal.max(1) as f64,
            tl.missed,
            tl.governed,
            tl.ungoverned,
            tl.ungov_missed,
            tl.const_out,
            tl.roots_out,
            by_label(&mf, 20),
            tl.tiered,
            tl.forced,
            tl.tier_err,
            t1.elapsed().as_secs_f64()
        );
        if pool_audit_on() {
            pool_audit_report();
        }
        if key_audit::on() {
            key_audit::report();
        }
    }
}
