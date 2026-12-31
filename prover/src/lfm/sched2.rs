//! Round 3d piece 3: `schedule_of_v2` (design B, 128): the release verifier's level-1 walk in
//! every `canon-tiers` build, and the tests'.
//!
//! The level-1 schedule (per leaf: body, words) without emitting what is already known:
//!
//! * The front is emitted (it is small). Each group is a MACRO call in closure form, keyed by its
//!   shape projection ([`WhirBlockPlan::s2_group_key`]); its declared arguments are its carried
//!   roots' cells, its commit-time answers' cells and the front's transcript cells after the
//!   hinted ones ([`WhirBlockPlan::s2_group_args`]). A confirmed key is a HIT: nothing is
//!   emitted, the recorded relocation table (per leaf: body, and per word own offset, B3L / B2L
//!   offset, argument index, front-end offset or value) is expanded by base + offset adds and the
//!   counters advance by the recorded sizes. Otherwise the closure runs on a builder of its own
//!   (groups in parallel, at part-relative addresses), the part is cut into leaves as v1 cuts it,
//!   and each leaf's body comes from a structural digest of its relocated instructions (no
//!   compile: `derive` runs only on a digest not seen before). While the walk learns (the
//!   release sweep), a key is confirmed after two recordings agree (template, words and sizes);
//!   one that disagrees never hits. A release verify reads the frozen memo and learns nothing.
//! * The tail is emitted last at the true addresses; the front's one-output selects are decided
//!   with every later part's reads.
//! * Check: the expanded per-leaf list equals v1's leaf for leaf; the columns evaluated from it
//!   equal the real program's at a random point; five faults refused.

#![allow(clippy::type_complexity, clippy::too_many_arguments)]
// Without `canon-tiers` only the tests compile this module, and not the release verifier's path.
#![cfg_attr(not(feature = "canon-tiers"), allow(dead_code))]

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use rayon::prelude::*;

use crate::lfm::designb_host::RomMap;
use crate::lfm::designb_host::verify::FactsMap;

use super::super::builder::{Ext, LfmBuilder, census_hook as hook, one_output_selects};
use super::super::instr::{Addr, Instr};
use super::super::whir_block::lean_plan::ShapeTable;
use super::super::whir_block::{PartsOf, WhirBlockPlan};
use super::*;

/// Change L3: level 1's page order version 2 (every group one unit), the verifier's side.
#[path = "sched2_units.rs"]
pub(crate) mod units;

/// Layout v3: level 1's items, their templates and the item evaluator (shared by the prover's
/// page order and the verifier).
#[path = "sched2_items.rs"]
pub(crate) mod items;

/// The piece cut of a group, each word's recipe kind and a call's structural key (shared by the
/// harnesses and the piece release's recording), and layout v3's cut of a group from its own
/// emission ([`pcut::live_cut`], shared by the prover and the verifier).
#[path = "sched2_pcut.rs"]
pub(crate) mod pcut;

/// A program with more leaves than a walk may hold, derived a batch of groups at a time, twice.
#[path = "sched2_batches.rs"]
pub(crate) mod batches;

/// The piece release's recording at release (the K / C bundle's census).
#[path = "sched2_prec.rs"]
pub(crate) mod prec;

/// A piece template's leaf form: what a stamped call leaves in its group's record.
#[path = "sched2_stamp.rs"]
pub(crate) mod stamp;

/// Layout v3 ([`super::last_level::LAST_FILE_VERSION_DESIGNB_V3`]; 57 for design W): a K / C group's
/// closed items, from its release macro record.
#[path = "sched2_kcclose.rs"]
pub(crate) mod kcclose;

/// desc1t: feasibility harness for a compact level-1 descriptor (test only, `#[ignore]`d).
#[cfg(test)]
#[path = "sched2_desc.rs"]
mod desc;

/// One word's recipe in a group record.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Rc {
    /// The group's first address + offset.
    Own(u64),
    /// The group's first B3L row + offset.
    B3(u64),
    /// The group's first B2L row + offset.
    B2(u64),
    /// The group's carried-root cell `i`.
    Carried(u32),
    /// The group's answer cell `i`.
    Answer(u32),
    /// The front's end − offset (a transcript cell after the hinted ones).
    FrontEnd(u64),
    /// A value.
    Val(u64),
    /// A value affine in the group's commit label: `base + slope·label` (fitted from two
    /// recordings with different labels).
    Aff(u64, u64),
    /// A literal row's lane (a value slot): the recorded value, or under a value capture the
    /// instance's own (the stripped run's literal rows, in order).
    Slot(u64),
}

#[derive(PartialEq, Debug, Clone)]
pub(crate) struct GroupRec {
    /// The leaves as affine runs ([`Run`]), in order.
    runs: Vec<Run>,
    /// The literal lanes (the `Rc::Slot` words), in expansion order; empty when the group holds them:
    /// from the instance's own run (a value capture, [`GroupPart::cap`]), or taken out of a walk's
    /// emitted record so that equal groups share it ([`GroupPart::lanes`]). A walked group's lanes are
    /// read through [`GroupPart::slots`].
    slots: Vec<u64>,
    addrs: u64,
    b3: u64,
    b2: u64,
    /// The group's bus fractions, as own offsets.
    outputs: Vec<(u64, u64)>,
    /// Select outputs the record decided unread (offsets), for the tail's guard.
    unread: Vec<u64>,
    /// Every front cell the group reads (recipes), for the front's one-output selects.
    front_reads: Vec<Rc>,
    /// The group's commit label at recording, in a learning walk; 0 in a record that a walk's equal
    /// groups may share, whose label is each group's own ([`Args::label`]).
    label: u64,
    /// No second recording with another label: a hit needs this label.
    label_fixed: bool,
    /// Change L: the recording's structural stream digest ([`hook::StreamDigest`]; zeros: none,
    /// never captured). A stripped run takes the record only when its own stream has this digest.
    stream: [u8; 32],
}

/// A run of leaves of one body whose words are affine in the repeat: leaf `q`'s word `w` is
/// `base[w]` with its offset or value moved by `q·stride[w]` (an `Rc::Slot` word takes the
/// group's next literal lane instead).
#[derive(PartialEq, Eq, Debug, Clone)]
pub(crate) struct Run {
    body: u128,
    count: u32,
    base: Vec<Rc>,
    stride: Vec<i64>,
}

/// A recipe's payload as one number (its kind aside), for the runs' strides.
fn rc_payload(r: &Rc) -> (u8, u64) {
    match *r {
        Rc::Own(x) => (0, x),
        Rc::B3(x) => (1, x),
        Rc::B2(x) => (2, x),
        Rc::Carried(x) => (3, x as u64),
        Rc::Answer(x) => (4, x as u64),
        Rc::FrontEnd(x) => (5, x),
        Rc::Val(x) => (6, x),
        Rc::Aff(..) => (7, 0),
        Rc::Slot(_) => (8, 0),
    }
}

/// `r` with its payload moved by `d` (an `Aff` or a `Slot` is never moved).
#[inline]
fn rc_moved(r: &Rc, d: i64) -> Rc {
    let m = |x: u64| x.wrapping_add(d as u64);
    match *r {
        Rc::Own(x) => Rc::Own(m(x)),
        Rc::B3(x) => Rc::B3(m(x)),
        Rc::B2(x) => Rc::B2(m(x)),
        Rc::Carried(x) => Rc::Carried(m(x as u64) as u32),
        Rc::Answer(x) => Rc::Answer(m(x as u64) as u32),
        Rc::FrontEnd(x) => Rc::FrontEnd(m(x)),
        Rc::Val(x) => Rc::Val(m(x)),
        other => other,
    }
}

/// The leaves (body, recipes) as runs, and the literal lanes in order, one leaf at a time, a leaf's recipes borrowed: a vector is made only for a run
/// that starts (its recipes with each slot's placeholder, its strides).
#[derive(Default)]
struct RunsBuilder {
    runs: Vec<Run>,
    slots: Vec<u64>,
    /// The next leaf starts a run (a stamped call stands before it).
    cut: bool,
}

impl RunsBuilder {
    /// The leaf just pushed (`w`, its first word its own address, no literal lane) `n` times in
    /// all, each a cell after the one before.
    fn repeat(&mut self, body: u128, w: &mut [Rc], n: usize) -> Result<(), String> {
        // Three leaves fix the run's strides whatever the run before them is.
        for _ in 1..n.min(3) {
            match w.first_mut() {
                Some(Rc::Own(o)) => *o += 1,
                _ => return Err("a repeated leaf without its own address".into()),
            }
            self.push(body, w);
        }
        if n > 3 {
            let rest = u32::try_from(n - 3).map_err(|_| "a run past 2^32 leaves")?;
            self.runs
                .last_mut()
                .ok_or("a repeat without its run")?
                .count += rest;
        }
        Ok(())
    }

    /// A recipe with its slot placeholder: a `Slot`'s value goes to `slots`.
    #[inline(always)]
    fn norm(r: &Rc) -> Rc {
        match r {
            Rc::Slot(_) => Rc::Slot(0),
            other => *other,
        }
    }

    fn push(&mut self, body: u128, w: &[Rc]) {
        for r in w {
            if let Rc::Slot(v) = r {
                self.slots.push(*v);
            }
        }
        if !std::mem::take(&mut self.cut)
            && let Some(last) = self.runs.last_mut()
            && last.body == body
            && last.base.len() == w.len()
        {
            let q = last.count as i64;
            let fits = if last.count == 1 {
                // The second leaf fixes the strides.
                let mut stride = Vec::with_capacity(w.len());
                let mut ok = true;
                for (a, b) in last.base.iter().zip(w) {
                    let b = Self::norm(b);
                    let ((ka, pa), (kb, pb)) = (rc_payload(a), rc_payload(&b));
                    if ka != kb || (matches!(a, Rc::Aff(..)) && *a != b) {
                        ok = false;
                        break;
                    }
                    stride.push(pb.wrapping_sub(pa) as i64);
                }
                if ok {
                    last.stride = stride;
                }
                ok
            } else {
                last.base
                    .iter()
                    .zip(&last.stride)
                    .zip(w)
                    .all(|((a, &d), b)| rc_moved(a, d.wrapping_mul(q)) == Self::norm(b))
            };
            if fits {
                last.count += 1;
                return;
            }
        }
        self.runs.push(Run {
            body,
            count: 1,
            stride: vec![0; w.len()],
            base: w.iter().map(Self::norm).collect(),
        });
    }
}

impl GroupRec {
    /// The leaves the record replays.
    fn leaves(&self) -> usize {
        self.runs.iter().map(|r| r.count as usize).sum()
    }

    /// The literal lanes a replay takes (`Rc::Slot` words), whether stored or captured.
    fn slot_words(&self) -> usize {
        self.runs
            .iter()
            .map(|r| r.count as usize * r.base.iter().filter(|x| matches!(x, Rc::Slot(_))).count())
            .sum()
    }

    /// The record's digest, its label aside (the lean memo's first recording).
    fn digest_wo_label(&self) -> u128 {
        let mut h = Fh(0x5ec0, self.runs.len() as u64);
        let rc = |h: &mut Fh, r: &Rc| {
            let (t, a, b) = match *r {
                Rc::Own(x) => (0u64, x, 0),
                Rc::B3(x) => (1, x, 0),
                Rc::B2(x) => (2, x, 0),
                Rc::Carried(x) => (3, x as u64, 0),
                Rc::Answer(x) => (4, x as u64, 0),
                Rc::FrontEnd(x) => (5, x, 0),
                Rc::Val(x) => (6, x, 0),
                Rc::Aff(x, y) => (7, x, y),
                Rc::Slot(x) => (8, x, 0),
            };
            h.u(t);
            h.u(a);
            h.u(b);
        };
        for r in &self.runs {
            h.u(r.body as u64);
            h.u((r.body >> 64) as u64);
            h.u(r.count as u64);
            h.u(r.base.len() as u64);
            for (x, d) in r.base.iter().zip(&r.stride) {
                rc(&mut h, x);
                h.u(*d as u64);
            }
        }
        h.u(self.slots.len() as u64);
        for x in &self.slots {
            h.u(*x);
        }
        for x in [self.addrs, self.b3, self.b2] {
            h.u(x);
        }
        h.u(self.outputs.len() as u64);
        for (a, b) in &self.outputs {
            h.u(*a);
            h.u(*b);
        }
        h.u(self.unread.len() as u64);
        for x in &self.unread {
            h.u(*x);
        }
        h.u(self.front_reads.len() as u64);
        for r in &self.front_reads {
            rc(&mut h, r);
        }
        for w in self.stream.chunks(8) {
            h.u(u64::from_le_bytes(w.try_into().unwrap()));
        }
        h.fin()
    }
}

/// One recording `norm` of `key`, made under the commit label `label`, in a lean memo: its digest alone at
/// first, the record when a second one agrees, nothing once one differs. A release memo's record
/// ([`Disk::Write`]) is also undone by a later one that differs: a key is written when all its recordings
/// agree, so the order they come in decides nothing.
fn recorded(
    memo: &Memo,
    disk: Disk<'_>,
    key: &str,
    mut norm: GroupRec,
    label: u64,
    instance: bool,
    gst: &mut Stats,
) -> Result<(), String> {
    let d = norm.digest_wo_label();
    let mut m = memo.lock().unwrap();
    match m.remove(key) {
        None => {
            m.insert(key.to_string(), MemoState::Seen(d, label));
            gst.recorded += 1;
        }
        Some(MemoState::Seen(d0, l0)) if d0 == d => {
            norm.label_fixed = !instance && l0 == label;
            match disk {
                #[cfg(test)]
                Disk::Write(store) => {
                    store.append(key, &norm).map_err(|e| e.to_string())?;
                    m.insert(key.to_string(), MemoState::Stored(d));
                }
                _ => {
                    m.insert(key.to_string(), MemoState::Confirmed(Arc::new(norm)));
                }
            }
            gst.confirmed_now += 1;
        }
        #[cfg(test)]
        Some(MemoState::Stored(d0)) => {
            let state = if d0 == d {
                MemoState::Stored(d0)
            } else {
                if let Disk::Write(store) = disk {
                    store.forget(key);
                }
                gst.inconsistent += 1;
                MemoState::Inconsistent
            };
            m.insert(key.to_string(), state);
        }
        Some(MemoState::Confirmed(c)) => {
            let c = if c.label_fixed && c.label != label && c.digest_wo_label() == d {
                let mut n = (*c).clone();
                n.label_fixed = false;
                Arc::new(n)
            } else {
                c
            };
            m.insert(key.to_string(), MemoState::Confirmed(c));
        }
        Some(prev) => {
            #[cfg(test)]
            if let MemoState::Seen(_, l0) = &prev
                && std::env::var("S2_SPLITS").is_ok_and(|v| v == "1")
            {
                println!(
                    "S2M SPLIT {} labels {l0:x} {:x} runs {} addrs {} | {}",
                    macro_key_class(key).unwrap_or('?'),
                    label,
                    norm.runs.len(),
                    norm.addrs,
                    key.split('|').next().unwrap_or("")
                );
            }
            let _ = prev;
            m.insert(key.to_string(), MemoState::Inconsistent);
            gst.inconsistent += 1;
        }
    }
    Ok(())
}

/// The confirmed record of `a` and `b` (one key, two recordings): equal structure and words;
/// for a value-captured group (`slots_free`) the literal lanes may differ and are dropped (the
/// instance's own run gives them). Literal lanes that differ otherwise do not confirm (the label
/// fit of the per-leaf form is gone: a group whose literals follow its label stays unconfirmed).
fn confirm(a: &GroupRec, b: &GroupRec, slots_free: bool) -> Result<GroupRec, &'static str> {
    if a.runs != b.runs {
        return Err("runs");
    }
    if (a.addrs, a.b3, a.b2) != (b.addrs, b.b3, b.b2) || a.outputs != b.outputs {
        return Err("sizes");
    }
    if a.front_reads != b.front_reads {
        return Err("front reads");
    }
    if a.stream != b.stream {
        return Err("stream");
    }
    let differ = a.slots != b.slots;
    if differ && !slots_free {
        return Err("words");
    }
    let mut c = a.clone();
    if slots_free {
        c.slots.clear();
    }
    c.label_fixed = !slots_free && a.label == b.label;
    Ok(c)
}

pub(crate) enum MemoState {
    /// A lean memo's first recording: its digest (label aside) and label, nothing held.
    Seen(u128, u64),
    /// A confirmed record written to the release memo file ([`Disk::Write`]): its digest alone.
    #[cfg(test)]
    Stored(u128),
    One(Arc<GroupRec>),
    Confirmed(Arc<GroupRec>),
    Inconsistent,
}

/// The macro memo: shape projection -> state. Persists across blocks (the release ROM's stand-in).
pub(crate) type Memo = Mutex<HashMap<String, MemoState>>;
/// Structural leaf digest -> the leaves met under it: each one's whole structural stream and its
/// v1 body (id, first value word). A hit needs the stream equal: the digest only finds the bucket.
pub(crate) type DMap = Mutex<Shapes>;
/// A [`DMap`]'s buckets.
pub(crate) type Shapes = IdMap<u128, Vec<ShapeEntry>>;
/// One leaf structure of a [`DMap`] bucket: its stream ([`Sh`]) and its body (id, first value word).
pub(crate) type ShapeEntry = (Arc<[u64]>, (u128, u32));

/// Per-leaf flat output: bodies, word offsets, words.
#[derive(Default, Clone)]
pub(crate) struct Flat {
    pub(crate) bodies: Vec<u128>,
    pub(crate) off: Vec<u32>,
    pub(crate) words: Vec<u64>,
}

impl Flat {
    fn len(&self) -> usize {
        self.bodies.len()
    }
    fn words_of(&self, i: usize) -> &[u64] {
        &self.words[self.off[i] as usize..self.off[i + 1] as usize]
    }
}

/// A leaf's whole stream, and from it its structural digest ([`Sh::digest`]): the digest
/// (non-cryptographic) keys the caches, the stream decides a hit, so a template is never chosen
/// by the digest alone.
struct Sh {
    h: Fh,
    s: Vec<u64>,
}
impl Sh {
    #[inline(always)]
    fn u(&mut self, v: u64) {
        self.s.push(v);
    }

    /// The stream's digest, four words a step on four independent lanes (a word's lane is its
    /// position mod 4), then the length. It keys only this process's leaf caches (the digest
    /// map and a part's local map), never a file: a hit is still a whole-stream compare.
    fn digest(&self) -> u128 {
        const K: [u64; 4] = [
            0x9E37_79B9_7F4A_7C15,
            0xD6E8_FEB8_6659_FD93,
            0xA076_1D64_78BD_642F,
            0xE703_7ED1_A0B4_28DB,
        ];
        let mut l = [
            0x5eed_u64,
            0xf00d,
            0x0123_4567_89ab_cdef,
            0xfedc_ba98_7654_3210,
        ];
        let mut c = self.s.chunks_exact(4);
        for w in &mut c {
            for i in 0..4 {
                l[i] = (l[i] ^ w[i]).wrapping_mul(K[i]);
                l[i] ^= l[i] >> 29;
            }
        }
        for (i, &w) in c.remainder().iter().enumerate() {
            l[i] = (l[i] ^ w).wrapping_mul(K[i]);
            l[i] ^= l[i] >> 29;
        }
        let n = self.s.len() as u64;
        let mut a = Fh(l[0] ^ n, l[1]);
        a.u(l[2]);
        a.u(l[3]);
        a.u(n);
        a.fin()
    }
}

struct Fh(u64, u64);
impl Fh {
    #[inline(always)]
    fn u(&mut self, v: u64) {
        self.0 = (self.0 ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.0 ^= self.0 >> 29;
        self.1 = (self.1.rotate_left(23) ^ v).wrapping_mul(0xD6E8_FEB8_6659_FD93);
        self.1 ^= self.1 >> 31;
    }
    fn fin(&self) -> u128 {
        ((self.0 as u128) << 64) | self.1 as u128
    }
}

/// A hasher for keys that are already hashes (digests) or addresses: one multiply.
#[derive(Default, Clone, Copy)]
pub(crate) struct IdH(u64);
impl std::hash::Hasher for IdH {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, b: &[u8]) {
        for &x in b {
            self.0 = (self.0.rotate_left(8) ^ x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
    }
    fn write_u64(&mut self, v: u64) {
        self.0 = (self.0 ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
    fn write_u128(&mut self, v: u128) {
        self.0 ^= v as u64 ^ (v >> 64) as u64;
    }
}
pub(crate) type IdMap<K, V> = HashMap<K, V, std::hash::BuildHasherDefault<IdH>>;

/// Outside run slots of one leaf, as `relocate` assigns them.
struct Slots {
    v: Vec<(u64, u64, u64)>,
    map: Option<IdMap<u64, (u64, u64)>>,
    ext: Vec<u64>,
}
impl Slots {
    fn new() -> Self {
        Slots {
            v: Vec::new(),
            map: None,
            ext: Vec::new(),
        }
    }
    #[inline]
    fn get(&self, a: u64) -> Option<(u64, u64)> {
        match &self.map {
            Some(m) => m.get(&a).copied(),
            None => self.v.iter().find(|x| x.0 == a).map(|x| (x.1, x.2)),
        }
    }
    fn insert(&mut self, a: u64, ko: (u64, u64)) {
        match &mut self.map {
            Some(m) => {
                m.insert(a, ko);
            }
            None => {
                self.v.push((a, ko.0, ko.1));
                if self.v.len() > 24 {
                    self.map = Some(self.v.drain(..).map(|x| (x.0, (x.1, x.2))).collect());
                }
            }
        }
    }
    /// `relocate`'s outside code of `a`; `before` is the previous address of the same vector
    /// operand (rule (a): a run joins only inside one vector operand; `u64::MAX` for a scalar).
    #[inline]
    fn code(&mut self, a: u64, before: u64) -> u64 {
        let (k, off) = match self.get(a) {
            Some(ko) => ko,
            None => {
                let joinable = |p: u64| before == p;
                let ko = match a
                    .checked_sub(1)
                    .filter(|&p| joinable(p))
                    .and_then(|p| self.get(p))
                {
                    Some((k, o)) if o + 1 < SPAN => (k, o + 1),
                    _ => {
                        self.ext.push(a);
                        ((self.ext.len() - 1) as u64, 0)
                    }
                };
                self.insert(a, ko);
                ko
            }
        };
        X0 + k * SPAN + off
    }
}

/// One leaf's relocation state, reused across leaves.
struct Rel<'a> {
    lo: Option<u64>,
    absolute: &'a [bool],
    sl: Slots,
    h: Sh,
    vals: Vec<u64>,
}

impl<'a> Rel<'a> {
    fn new(absolute: &'a [bool]) -> Self {
        Rel {
            lo: None,
            absolute,
            sl: Slots::new(),
            h: Sh {
                h: Fh(0, 0),
                s: Vec::new(),
            },
            vals: Vec::new(),
        }
    }
    fn reset(&mut self) {
        self.lo = None;
        self.sl.v.clear();
        self.sl.map = None;
        self.sl.ext.clear();
        self.h.h = Fh(0x5eed, 0xf00d);
        self.h.s.clear();
        self.vals.clear();
    }
    #[inline(always)]
    fn abs(&self, x: u64) -> bool {
        x == 0 || self.absolute.get(x as usize).copied().unwrap_or(false)
    }
    /// A read: own (written earlier in this leaf: SSA and contiguous allocation make that
    /// `x >= lo`), else absolute, else an outside run slot.
    #[inline(always)]
    fn r(&mut self, a: Addr) {
        self.rb(a, u64::MAX);
    }
    /// A read inside a vector operand whose previous address was `before` (rule (a)).
    #[inline(always)]
    fn rb(&mut self, a: Addr, before: u64) {
        let x = a.0;
        let c = match self.lo {
            Some(l) if x >= l => L0 + (x - l),
            _ if self.abs(x) => x,
            _ => self.sl.code(x, before),
        };
        self.h.u(c);
    }
    /// The reads of one vector operand, in order (rule (a) joins inside it).
    #[inline(always)]
    fn rv(&mut self, v: &[Addr]) {
        let mut before = u64::MAX;
        for x in v {
            self.rb(*x, before);
            before = x.0;
        }
    }
    /// A Pack lane (`relocate`'s lane rule): own, else a fresh word of its own (never joined,
    /// never shared, the zero cell and release constants included).
    #[inline(always)]
    fn lane(&mut self, a: Addr) {
        let x = a.0;
        let c = match self.lo {
            Some(l) if x >= l => L0 + (x - l),
            _ => {
                self.sl.ext.push(x);
                X0 + (self.sl.ext.len() as u64 - 1) * SPAN
            }
        };
        self.h.u(c);
    }
    /// A write: the leaf's first write sets its write base.
    #[inline(always)]
    fn w(&mut self, a: Addr) {
        let l = *self.lo.get_or_insert(a.0);
        self.h.u(L0 + (a.0 - l));
    }
}

/// A leaf's structural digest, its words appended to `out` (`derive`'s words: write base, B3L
/// base, B2L base, one per outside run, four per value slot), exactly as `derive` relocates it,
/// in one pass and without compiling: the digest covers every field of the relocated
/// instructions but the multiplicities, so one digest is one template.
fn leaf_shape(seg: &[Instr], rel: &mut Rel<'_>, b3: u64, b2: u64, out: &mut Vec<u64>) -> u128 {
    use super::super::instr::{B2lCv, B2lHalf, B3lBlock, B3lCv};
    rel.reset();
    let mut nval = 0u64;
    for ins in seg {
        match ins {
            Instr::Const { out: o, value, .. } => {
                rel.h.u(1);
                rel.w(*o);
                if rel.abs(o.0) {
                    for v in value {
                        rel.h.u(canon(v));
                    }
                } else {
                    for v in value {
                        rel.vals.push(canon(v));
                    }
                    rel.h.u(VB + nval);
                    nval += 1;
                }
            }
            Instr::Hint { arena, out: o, .. } => {
                rel.h.u(2);
                rel.h.u(*arena as u64);
                rel.w(*o);
            }
            Instr::BaseAlu {
                op,
                out: o,
                a,
                b,
                c,
                ..
            } => {
                rel.h.u(3);
                rel.h.u(*op as u64);
                rel.w(*o);
                rel.r(*a);
                rel.r(*b);
                rel.r(*c);
            }
            Instr::ExtAlu {
                op,
                out: o,
                a,
                b,
                c,
                ..
            } => {
                rel.h.u(4);
                rel.h.u(*op as u64);
                rel.w(*o);
                rel.r(*a);
                rel.r(*b);
                rel.r(*c);
            }
            Instr::Select {
                bit,
                out_l,
                out_r,
                in_l,
                in_r,
                ..
            } => {
                rel.h.u(5);
                rel.r(*bit);
                rel.w(*out_l);
                rel.w(*out_r);
                rel.r(*in_l);
                rel.r(*in_r);
            }
            Instr::Mux {
                bit,
                out: o,
                in_l,
                in_r,
                ..
            } => {
                rel.h.u(6);
                rel.r(*bit);
                rel.w(*o);
                rel.r(*in_l);
                rel.r(*in_r);
            }
            Instr::CapTable(t) => {
                rel.h.u(7);
                rel.h.u(t.tag as u64);
                rel.h.u(t.nodes.len() as u64);
                for x in &t.nodes {
                    rel.r(*x);
                }
                rel.w(t.handle);
            }
            Instr::CapRead {
                handle,
                index,
                out: o,
                ..
            } => {
                rel.h.u(8);
                rel.r(*handle);
                rel.r(*index);
                rel.w(*o);
            }
            Instr::BitDec {
                input,
                bits,
                halves,
            } => {
                rel.h.u(9);
                rel.h.u(bits.len() as u64);
                rel.h.u(halves.is_some() as u64);
                rel.r(*input);
                for (a, _) in bits {
                    rel.w(*a);
                }
                if let Some(hv) = halves {
                    for (a, _) in hv {
                        rel.w(*a);
                    }
                }
            }
            Instr::Pack { lanes, out: o, .. } => {
                rel.h.u(10);
                for x in lanes {
                    rel.lane(*x);
                }
                rel.w(*o);
            }
            Instr::Unpack { input, outs, .. } => {
                rel.h.u(11);
                rel.r(*input);
                for x in outs {
                    rel.w(*x);
                }
            }
            Instr::B3l(k) => {
                rel.h.u(12);
                rel.h.u(k.block_len as u64);
                rel.h.u(k.flags as u64);
                if let B3lCv::Words(w) = &k.cv {
                    rel.h.u(1);
                    rel.rv(&w[..]);
                } else {
                    rel.h.u(0);
                }
                match &k.block {
                    B3lBlock::Lanes(w) => {
                        rel.h.u(2);
                        rel.rv(&w[..]);
                    }
                    B3lBlock::Felts(w) => {
                        rel.h.u(3);
                        rel.rv(&w[..]);
                    }
                }
                for x in &k.outs {
                    rel.w(*x);
                }
                rel.h.u(k.rev.is_some() as u64);
                if let Some(rev) = &k.rev {
                    for x in &rev.outs {
                        rel.w(*x);
                    }
                }
            }
            Instr::B2l(k) => {
                rel.h.u(13);
                rel.h.u(k.outlen as u64);
                rel.h.u(k.t);
                rel.h.u(k.last as u64);
                rel.h.u(k.ctr.is_some() as u64);
                if let B2lCv::Words(w) = &k.cv {
                    rel.h.u(1);
                    rel.rv(&w[..]);
                } else {
                    rel.h.u(0);
                }
                for half in &k.halves {
                    match half {
                        B2lHalf::Lanes(w) => {
                            rel.h.u(2);
                            rel.rv(&w[..]);
                        }
                        B2lHalf::Felts(w) => {
                            rel.h.u(3);
                            rel.rv(&w[..]);
                        }
                    }
                }
                // `relocate` visits the data-counter cell after the halves, a read like any other.
                if let Some(c) = k.ctr {
                    rel.r(c);
                }
                for x in &k.outs {
                    rel.w(*x);
                }
                rel.h.u(k.tail.is_some() as u64);
                if let Some((a, _)) = &k.tail {
                    rel.w(*a);
                }
                rel.h.u(k.rev.is_some() as u64);
                if let Some(rev) = &k.rev {
                    for x in &rev.outs {
                        rel.w(*x);
                    }
                }
            }
            Instr::Public { addr, index } => {
                rel.h.u(14);
                rel.h.u(*index as u64);
                rel.r(*addr);
            }
        }
    }
    out.push(rel.lo.unwrap_or(0));
    out.push(b3);
    out.push(b2);
    out.extend_from_slice(&rel.sl.ext);
    out.extend_from_slice(&rel.vals);
    #[cfg(test)]
    if let Some(dg) = FORCE_DIGEST.with(|f| f.get()) {
        return dg;
    }
    rel.h.digest()
}

/// The body of a leaf whose structural digest is `dg` and whose stream is `stream`: from this
/// part's cache, else the process's, else `make` (derive), cached in both. A cached leaf is
/// taken only if its whole stream equals `stream`.
fn leaf_body(
    dmap: &DMap,
    local: &mut IdMap<u128, Vec<ShapeEntry>>,
    dg: u128,
    stream: &[u64],
    new: &mut usize,
    make: impl FnOnce() -> Result<(u128, u32), String>,
) -> Result<(u128, u32), String> {
    let hit = |v: &[ShapeEntry]| v.iter().find(|e| *e.0 == *stream).map(|e| e.1);
    if let Some(b) = local.get(&dg).and_then(|v| hit(v)) {
        return Ok(b);
    }
    let known = dmap.lock().unwrap().get(&dg).and_then(|v| hit(v));
    let st: Arc<[u64]> = Arc::from(stream);
    let b = match known {
        Some(b) => b,
        None => {
            *new += 1;
            let b = make()?;
            dmap.lock()
                .unwrap()
                .entry(dg)
                .or_default()
                .push((st.clone(), b));
            b
        }
    };
    local.entry(dg).or_default().push((st, b));
    Ok(b)
}

/// The leaves of a part, as v1 cuts the whole program: innermost scopes, and the gaps between
/// scopes with a gap's hints one leaf each. `marks` are the part's scope marks (positions in the
/// part's instructions).
fn cut(
    instrs: &[Instr],
    marks: &[(usize, &'static str, bool)],
) -> Result<Vec<(usize, usize, &'static str)>, String> {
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
    if stack.len() != 1 {
        return Err("unclosed scopes".into());
    }
    let mut out = Vec::new();
    let gap =
        |lo: usize, hi: usize, label: &'static str, out: &mut Vec<(usize, usize, &'static str)>| {
            let mut i = lo;
            while i < hi {
                if matches!(instrs[i], Instr::Hint { .. }) {
                    out.push((i, i + 1, "hint"));
                    i += 1;
                } else {
                    let mut j = i + 1;
                    while j < hi && !matches!(instrs[j], Instr::Hint { .. }) {
                        j += 1;
                    }
                    out.push((i, j, label));
                    i = j;
                }
            }
        };
    // (node, next kid, where its own instructions resume)
    let mut st: Vec<(usize, usize, usize)> = vec![(0, 0, 0)];
    while let Some(top) = st.len().checked_sub(1) {
        let (id, i, at) = st[top];
        let n = &nodes[id];
        if n.hi == n.lo {
            st.pop();
            continue;
        }
        if n.kids.is_empty() {
            out.push((n.lo, n.hi, n.label));
            st.pop();
            continue;
        }
        if i < n.kids.len() {
            let k = n.kids[i];
            st[top].1 += 1;
            let kn = &nodes[k];
            if kn.hi == kn.lo {
                continue;
            }
            if kn.lo > at {
                gap(at, kn.lo, n.label, &mut out);
            }
            st[top].2 = kn.hi;
            st.push((k, 0, kn.lo));
        } else {
            if n.hi > at {
                gap(at, n.hi, n.label, &mut out);
            }
            st.pop();
        }
    }
    Ok(out)
}

/// [`cut`] without reading the instructions: innermost scopes, and whole gaps (flagged), split at
/// their hints by the fused pass. One pass over the marks with a stack of the open scopes (no
/// tree): a scope's own run before a child is output when the child's first range is (an empty
/// child cuts nothing), so the ranges come in the tree's order.
fn cut_raw(
    n_instrs: usize,
    marks: &[(usize, &'static str, bool)],
) -> Result<Vec<(usize, usize, &'static str, bool)>, String> {
    // A scope open: its label, start, whether it has a child, where its own instructions
    // resume, and whether its run before its open child is out already.
    struct F {
        label: &'static str,
        lo: usize,
        kid: bool,
        at: usize,
        flushed: bool,
    }
    type Out = Vec<(usize, usize, &'static str, bool)>;
    fn flush(stack: &mut [F], child_lo: usize, out: &mut Out) {
        for k in 0..stack.len() {
            if stack[k].flushed {
                continue;
            }
            let lo = stack.get(k + 1).map_or(child_lo, |c| c.lo);
            if lo > stack[k].at {
                out.push((stack[k].at, lo, stack[k].label, true));
            }
            stack[k].flushed = true;
        }
    }
    fn close(f: &F, hi: usize, out: &mut Out) {
        if !f.kid {
            out.push((f.lo, hi, f.label, false));
        } else if hi > f.at {
            out.push((f.at, hi, f.label, true));
        }
    }
    let mut out = Vec::new();
    let mut stack = vec![F {
        label: "root",
        lo: 0,
        kid: false,
        at: 0,
        flushed: false,
    }];
    for &(pos, label, enter) in marks {
        if enter {
            if let Some(p) = stack.last_mut() {
                p.kid = true;
            }
            stack.push(F {
                label,
                lo: pos,
                kid: false,
                at: pos,
                flushed: false,
            });
        } else {
            if stack.len() == 1 {
                return Err("unbalanced scopes".into());
            }
            let Some(f) = stack.pop() else {
                return Err("unbalanced scopes".into());
            };
            if pos == f.lo {
                continue;
            }
            flush(&mut stack, f.lo, &mut out);
            close(&f, pos, &mut out);
            if let Some(p) = stack.last_mut() {
                p.at = pos;
                p.flushed = false;
            }
        }
    }
    if stack.len() != 1 {
        return Err("unclosed scopes".into());
    }
    if n_instrs > 0 {
        close(&stack[0], n_instrs, &mut out);
    }
    Ok(out)
}

/// Shared state across blocks.
pub(crate) struct Ctx<'a> {
    pub(crate) rom: &'a Rom,
    pub(crate) dmap: &'a DMap,
    pub(crate) memo: &'a Memo,
    pub(crate) mask: &'a [Vec<bool>; NUM_CHIPS],
    pub(crate) table: &'static ShapeTable,
    /// Instruction and read-count buffers kept across groups and blocks (a verifier's pool).
    pub(crate) scratch: &'a Mutex<Vec<(Vec<Instr>, Vec<u64>)>>,
    /// Whether a recorded group enters the memo. Off: the memo is frozen (the release key's, read
    /// lazily through [`Self::disk`]); a group it does not hold is emitted and nothing is learned.
    pub(crate) learn: bool,
    /// A lean memo (the release sweep's): a first recording keeps its digest only, a second
    /// equal one (an instance group's literal lanes aside) is confirmed and kept, so only
    /// confirmed records are held.
    pub(crate) lean: bool,
    /// The release memo on disk: written by the sweep, read lazily by a frozen walk.
    pub(crate) disk: Disk<'a>,
    /// Stored macros (change L): every confirmed record is a K or C group's structure alone
    /// ([`MacroFile`]). A K or C group whose key it holds takes a stripped run of its own
    /// emitter for its literal lanes; a group of any other class, or a capture that does not fit
    /// the record, is emitted as without it. Layout v3 stamps the pinned pieces under it too: a walk
    /// without it runs every body.
    pub(crate) capture: bool,
    /// The K / C replay's pinned bundle for this walk ([`KcWalk`]). Review R-KCREPLAY-RO C2: set
    /// to a bundle only by the verifier's walk (`designb_host::verify::walk_schedule`, after the
    /// verifier key pinned it); every other walk is [`KcWalk::Off`] and never replays.
    pub(crate) kc: KcWalk,
}

/// How a walk treats an admitted K / C group whose key has a record in the pinned bundle.
#[derive(Clone, Copy, Default)]
pub(crate) enum KcWalk {
    /// No bundle: capture (the release macros' stripped run) alone; while the release generation
    /// collects, its shadow pass on the process maps.
    #[default]
    Off,
    /// As [`Self::Off`], and the walk looks up no release file at all, not even whether one is named:
    /// it leaves the process free to be bound to a package later ([`super::super::bound_files`]).
    #[cfg_attr(not(feature = "designb-v3"), allow(dead_code))]
    Apart,
    /// The default under a version-7 key: the record's structure and its recipes' lanes over the
    /// classifier's plan values, nothing emitted; a group without a record takes capture.
    #[cfg(feature = "parallel")]
    Replay(&'static super::super::kc_bundle::KcBundle),
    /// The test arm (the release gate, `kc_release::kc_release_gate`, sets it in code): capture,
    /// and the replay must equal it, else the proof is refused.
    #[cfg(feature = "parallel")]
    Shadow(&'static super::super::kc_bundle::KcBundle),
    /// A verify's second pass ([`walk_emitting_all`]): every group emitted, as under [`Self::Off`]. The bundle
    /// gives the pieces' cuts, and with the release macros it says what the first pass took by key
    /// alone, which each group's own emission is compared with ([`Misfit`]). Nothing here is used from
    /// them in place of an emission.
    #[cfg(feature = "parallel")]
    Emitted(
        &'static super::super::kc_bundle::KcBundle,
        &'static MacroFile,
    ),
}

impl KcWalk {
    /// [`Self::Replay`]'s second pass under the release macros `file`; no other mode has one: what a
    /// walk without a replayed record takes by key alone, no key pins.
    #[cfg(feature = "parallel")]
    pub(crate) fn emitting_all(self, file: Option<&'static MacroFile>) -> Result<Self, String> {
        match (self, file) {
            (Self::Replay(b), Some(file)) => Ok(Self::Emitted(b, file)),
            _ => Err("design B verify: a second pass of a walk that replays nothing".into()),
        }
    }

    /// The verifier walk's mode: a pinned bundle replays, or shadows under the gate's arm.
    #[cfg(feature = "parallel")]
    pub(crate) fn of(
        pinned: Option<&'static super::super::kc_bundle::KcBundle>,
        shadow_arm: bool,
    ) -> Self {
        match pinned {
            Some(b) if shadow_arm => Self::Shadow(b),
            Some(b) => Self::Replay(b),
            None => Self::Off,
        }
    }

    /// The pinned bundle, in either mode.
    #[cfg(feature = "parallel")]
    pub(crate) fn bundle(self) -> Option<&'static super::super::kc_bundle::KcBundle> {
        match self {
            Self::Off | Self::Apart => None,
            Self::Replay(b) | Self::Shadow(b) | Self::Emitted(b, _) => Some(b),
        }
    }
}

#[derive(Default, Debug, Clone)]
pub(crate) struct Stats {
    pub(crate) groups: usize,
    pub(crate) hits: usize,
    pub(crate) recorded: usize,
    pub(crate) confirmed_now: usize,
    pub(crate) inconsistent: usize,
    pub(crate) undeclared: usize,
    pub(crate) leaves_emitted: usize,
    pub(crate) leaves_replayed: usize,
    pub(crate) instrs_emitted: usize,
    pub(crate) new_digests: usize,
    pub(crate) group_ms: Vec<(usize, char, f64)>,
    pub(crate) front_ms: f64,
    pub(crate) groups_ms: f64,
    pub(crate) tail_ms: f64,
    pub(crate) expand_ms: f64,
    pub(crate) total_ms: f64,
    pub(crate) first_diff: Option<String>,
    /// Layout v3: the group's cut (its leaf count and calls, [`pcut::live_cut`]) from its own
    /// emission under the pinned release's cut library (one group's stats; never summed).
    pub(crate) v3_cut: Option<(usize, Vec<items::V3Call>)>,
    /// Layout v3: the cut-library calls the group's emission recorded (hits and misses).
    pub(crate) v3_calls: usize,
    /// Piece calls stamped in place of their bodies and the leaves those and the hint runs stand
    /// for; groups emitted in full after a stamped call's selects were read otherwise; stamped
    /// groups the full check compared with their full emission.
    pub(crate) stamped: usize,
    /// A stamped group's calls and their ports ([`stamp::port_code`]), and under the full check
    /// its whole record.
    calls: Vec<stamp::CallPart>,
    ports: Vec<u64>,
    whole: Option<GroupRec>,
    /// An emitted group's own literal lanes ([`GroupPart::lanes`]).
    lanes: Option<Vec<u64>>,
    /// The groups that what the bundle holds for them does not fit, as far as this walk could tell.
    pub(crate) misfits: Vec<Misfit>,
    /// Emitted groups whose record is an earlier group's of their key ([`one_record`]).
    pub(crate) shared: usize,
    pub(crate) stamped_leaves: usize,
    pub(crate) stamp_fallback: usize,
    /// Piece calls that ran their body (calls, instructions): of a key the release does not hold (or
    /// whose constants are other words here), and of one held that was not stamped.
    pub(crate) ran_missed: (usize, usize),
    pub(crate) ran_held: (usize, usize),
    pub(crate) stamp_checked: usize,
    /// Missed groups: emission ms and post-processing (selects, cut, digests) ms, summed.
    pub(crate) emit_ms: f64,
    pub(crate) post_ms: f64,
    /// Post parts: selects + argument check, cut, B3L/B2L prefix, leaf bodies, recipes.
    pub(crate) post_parts: [f64; 5],
    /// Instance groups replayed with captured values, and captures that did not fit the record.
    pub(crate) captured: usize,
    pub(crate) capture_mismatch: usize,
    /// Change L: captures that fit the record's counts but not its structural stream digest.
    pub(crate) stream_mismatch: usize,
    /// K / C replay stage 1: K and C groups the shared classifier admitted, and those it did not
    /// (they take the full emission).
    pub(crate) kc_eligible: usize,
    pub(crate) kc_ineligible: usize,
    /// kcsound stage 3, shadow mode: captured K / C groups whose decoded-key arm reproduced
    /// capture, and those it could not decode (not admitted, or a digest the bundle lacks).
    pub(crate) kc_shadow_equal: usize,
    pub(crate) kc_shadow_uncovered: usize,
    /// Under [`KcWalk::Replay`]: K / C groups taken from their bundle record (nothing emitted).
    pub(crate) kc_replayed: usize,
    /// The bundle record (by key digest) each replayed, or (shadow) equal, K / C group used.
    pub(crate) kc_hits: Vec<[u8; 32]>,
    /// Test census (`S2_STRIP_ALL=1`): this group's stripped run, ms, without its stream digest
    /// (the second, warm run), with it, with its encoding but no hash, with no instruction
    /// encoded; then the encoding's bytes, the instructions and the scope marks; per group in
    /// `group_ms` order. `strip_total`: all the census runs' ms.
    pub(crate) strip_ms: [f64; 7],
    pub(crate) group_strip: Vec<[f64; 7]>,
    pub(crate) strip_total: f64,
    /// Segment census (`S2_SEGS=1`, test only): per F / W / P group recorded, its segments
    /// (class, cut depth (9: the leaf cut), label, digest, instructions).
    pub(crate) segs: Vec<(char, u8, &'static str, u128, u32)>,
    /// Per group, in `group_ms` order: 0 emitted, 1 replayed whole, 2 captured, 3 a capture that
    /// did not fit (emitted).
    pub(crate) group_how: Vec<u8>,
    /// [`schedule`]'s plan derivation, ms.
    #[cfg(test)]
    pub(crate) plan_ms: f64,
    /// [`schedule_plan`] after the walk: the flat schedule (entries, words) and the page layout, ms.
    pub(crate) flat_ms: f64,
    #[cfg(test)]
    pub(crate) layout_ms: f64,
    /// The memo keys of the groups walked (in order, every program).
    pub(crate) keys: Vec<String>,
    /// [`schedule_entries`]: the runs resolved and merged into entries, ms; the leaves, the
    /// entries, the leaves taken one by one (literal lanes, strided argument cells).
    pub(crate) entries_ms: f64,
    /// Version 2's units as records at their interfaces ([`units::v2_of`]).
    pub(crate) units_ms: f64,
    pub(crate) leaves: usize,
    pub(crate) entries: usize,
    pub(crate) literal_leaves: usize,
    /// [`schedule_entries`]: per group class (and the front, the tail) its groups, leaves, recorded
    /// runs, entries (by their first leaf) and group thread ms, one line per program.
    pub(crate) class_lines: Vec<String>,
    /// `S2_ENTRIES=1` in [`schedule_plan`]: the direct entries against the expanded leaves' runs
    /// (`None`: not compared; `Some(Err)`: the first difference).
    #[cfg(test)]
    pub(crate) entries_cmp: Option<Result<(), String>>,
}

/// A new leaf structure's body: `derive` (which checks the body's memory premises), its words
/// checked against the walk's (`words`), the body added to `rom`. Returns (id, first value word).
#[allow(clippy::too_many_arguments)]
fn derive_leaf(
    rom: &Rom,
    seg: &[Instr],
    b3: u64,
    b2: u64,
    absolute: &[bool],
    mask: &[Vec<bool>; NUM_CHIPS],
    label: &'static str,
    words: &[u64],
) -> Result<(u128, u32), String> {
    let (h, dwords, body) = derive(seg, b3 as usize, b2 as usize, absolute, mask, label);
    if dwords[..] != *words {
        return Err(format!(
            "{label}: the structural words differ from derive's: {words:?} vs {dwords:?}"
        ));
    }
    let val0 = body.val0;
    // A body already held under `h` (the release ROM's on the verifier) is what every later step
    // reads by `h`, and `h` is 128 bits: the held body must be the template derived here, in full,
    // or a body that only shares the id would stand in for the leaf's.
    match rom.lock().unwrap().entry(h) {
        std::collections::hash_map::Entry::Occupied(held) => {
            if let Some(held) = held.get()
                && let Some(d) = super::template_difference(held, &body)
            {
                return Err(format!(
                    "{label} leaf (B3L row {b3}, B2L row {b2}): template {h:032x} is held as \
                     another body than the leaf derives ({d}): refused"
                ));
            }
        }
        std::collections::hash_map::Entry::Vacant(v) => {
            v.insert(Some(Arc::new(body)));
        }
    }
    Ok((h, val0))
}

/// Bodies of `leaves` of `instrs` (true or part-relative addresses): digest, else derive once.
/// Returns the leaves flat (bodies, word offsets, words) and each body's first value word.
fn bodies_of(
    ctx: &Ctx<'_>,
    instrs: &[Instr],
    leaves: &[(usize, usize, &'static str)],
    absolute: &[bool],
    b3_at: &[u32],
    b2_at: &[u32],
    b3_0: u64,
    b2_0: u64,
    new: &mut usize,
) -> Result<(Flat, Vec<u32>), String> {
    let at = (b3_at, b2_at, b3_0, b2_0);
    bodies_in(
        ctx.rom, ctx.dmap, ctx.mask, instrs, leaves, absolute, at, new,
    )
}

/// [`bodies_of`] on its caches: the ROM bodies are added to, the process's digest map, the mask.
#[allow(clippy::too_many_arguments)]
fn bodies_in(
    rom: &Rom,
    dmap: &DMap,
    mask: &[Vec<bool>; NUM_CHIPS],
    instrs: &[Instr],
    leaves: &[(usize, usize, &'static str)],
    absolute: &[bool],
    (b3_at, b2_at, b3_0, b2_0): (&[u32], &[u32], u64, u64),
    new: &mut usize,
) -> Result<(Flat, Vec<u32>), String> {
    let mut rel = Rel::new(absolute);
    let mut out = Flat::default();
    out.bodies.reserve(leaves.len());
    out.off.reserve(leaves.len() + 1);
    out.off.push(0);
    let mut val0s = Vec::with_capacity(leaves.len());
    let mut local: IdMap<u128, Vec<ShapeEntry>> = IdMap::default();
    for &(lo, hi, label) in leaves {
        let seg = &instrs[lo..hi];
        let b3 = b3_0 + b3_at[lo] as u64;
        let b2 = b2_0 + b2_at[lo] as u64;
        let start = out.words.len();
        let dg = leaf_shape(seg, &mut rel, b3, b2, &mut out.words);
        let words = &out.words[start..];
        let body = leaf_body(dmap, &mut local, dg, &rel.h.s, new, || {
            derive_leaf(rom, seg, b3, b2, absolute, mask, label, words)
        })?;
        out.bodies.push(body.0);
        out.off.push(out.words.len() as u32);
        val0s.push(body.1);
    }
    Ok((out, val0s))
}

/// One fused pass over a part's leaves, each while it is in cache: the readers' one-output selects
/// (`unread`), the gap's hints cut one a leaf, B3L / B2L row counts, the structural digest and the
/// body (derive once per new digest). Returns the leaves flat, each body's first value word, the
/// select outputs decided unread (relative to `first`), and the part's B3L / B2L rows.
fn bodies_fused(
    ctx: &Ctx<'_>,
    instrs: &mut [Instr],
    raw: &[(usize, usize, &'static str, bool)],
    stamps: &[stamp::StampCall],
    absolute: &[bool],
    b3_0: u64,
    b2_0: u64,
    unread_of: &dyn Fn(Addr) -> bool,
    first: u64,
    new: &mut usize,
) -> Result<(Flat, Vec<u32>, Vec<u64>, u64, u64, Vec<stamp::Splice>), String> {
    let mut rel = Rel::new(absolute);
    let mut out = Flat::default();
    out.off.push(0);
    let mut val0s = Vec::new();
    let mut unread = Vec::new();
    let mut local: IdMap<u128, Vec<ShapeEntry>> = IdMap::default();
    let (mut n3, mut n2) = (0u64, 0u64);
    let mut leaf = |lo: usize,
                    hi: usize,
                    label: &'static str,
                    instrs: &[Instr],
                    out: &mut Flat,
                    val0s: &mut Vec<u32>,
                    n3: &mut u64,
                    n2: &mut u64|
     -> Result<(), String> {
        let seg = &instrs[lo..hi];
        let (b3, b2) = (b3_0 + *n3, b2_0 + *n2);
        let start = out.words.len();
        let dg = leaf_shape(seg, &mut rel, b3, b2, &mut out.words);
        for ins in seg {
            match ins {
                Instr::B3l(_) => *n3 += 1,
                Instr::B2l(_) => *n2 += 1,
                Instr::CapTable(_) => return Err("schedule v2: a cap table".into()),
                _ => {}
            }
        }
        let words = &out.words[start..];
        let body = leaf_body(ctx.dmap, &mut local, dg, &rel.h.s, new, || {
            derive_leaf(ctx.rom, seg, b3, b2, absolute, ctx.mask, label, words)
        })?;
        out.bodies.push(body.0);
        out.off.push(out.words.len() as u32);
        val0s.push(body.1);
        Ok(())
    };
    let mut splices = Vec::with_capacity(stamps.len());
    let mut si = 0usize;
    for &(lo, hi, label, gap) in raw {
        // A stamped call's row: its leaves are the call's (a hint run's row is its first leaf).
        if stamps.get(si).is_some_and(|c| c.at < hi) {
            let c = &stamps[si];
            if c.at != lo || hi != lo + 1 || gap {
                return Err("a stamped call's row is not a leaf of its own".into());
            }
            splices.push(stamp::Splice {
                leaf: out.len(),
                stamp: si,
                b3: b3_0 + n3,
                b2: b2_0 + n2,
            });
            si += 1;
            let (r3, r2) = c.rows();
            n3 += r3;
            n2 += r2;
            if !c.is_hints() {
                continue;
            }
        }
        let range = &mut instrs[lo..hi];
        for ins in range.iter() {
            if let Instr::Select { out_l, out_r, .. } = ins {
                for o in [out_l, out_r] {
                    if unread_of(*o) {
                        unread.push(o.0.wrapping_sub(first));
                    }
                }
            }
        }
        one_output_selects(range, unread_of);
        if !gap {
            leaf(
                lo, hi, label, instrs, &mut out, &mut val0s, &mut n3, &mut n2,
            )?;
            continue;
        }
        let mut i = lo;
        while i < hi {
            if matches!(instrs[i], Instr::Hint { .. }) {
                leaf(
                    i,
                    i + 1,
                    "hint",
                    instrs,
                    &mut out,
                    &mut val0s,
                    &mut n3,
                    &mut n2,
                )?;
                i += 1;
            } else {
                let mut j = i + 1;
                while j < hi && !matches!(instrs[j], Instr::Hint { .. }) {
                    j += 1;
                }
                leaf(i, j, label, instrs, &mut out, &mut val0s, &mut n3, &mut n2)?;
                i = j;
            }
        }
    }
    if si != stamps.len() {
        return Err("a stamped call without its row".into());
    }
    unread.sort_unstable();
    Ok((out, val0s, unread, n3, n2, splices))
}

/// The leaves [`bodies_fused`] derives from `raw` ([`cut_raw`]'s ranges, a gap split at its hints,
/// each hint one leaf), as instruction ranges.
fn leaf_ranges(
    instrs: &[Instr],
    raw: &[(usize, usize, &'static str, bool)],
) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(raw.len());
    for &(lo, hi, _, gap) in raw {
        if !gap {
            out.push((lo, hi));
            continue;
        }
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
    }
    out
}

fn b_prefix(instrs: &[Instr]) -> (Vec<u32>, Vec<u32>) {
    let mut p3 = Vec::with_capacity(instrs.len() + 1);
    let mut p2 = Vec::with_capacity(instrs.len() + 1);
    let (mut b3, mut b2) = (0u32, 0u32);
    for ins in instrs {
        p3.push(b3);
        p2.push(b2);
        match ins {
            Instr::B3l(_) => b3 += 1,
            Instr::B2l(_) => b2 += 1,
            _ => {}
        }
    }
    p3.push(b3);
    p2.push(b2);
    (p3, p2)
}

/// One group's declared arguments.
struct Args {
    label: u64,
    carried: Vec<u64>,
    answers: Vec<u64>,
    hinted_end: u64,
}

/// Tests only: every run of a group with its pieces stamped fails after its emission.
#[cfg(test)]
pub(crate) static FAIL_STAMPED_RUNS: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
/// Tests only: every run of a group from what is taken by key panics, a stamped one in its emission.
#[cfg(test)]
pub(crate) static PANIC_BY_KEY: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
/// Tests only: the next group that names a misfit fails after its own run.
#[cfg(test)]
pub(crate) static FAIL_A_NAMED_GROUP: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// A missed group, emitted on `b` (just sealed) and recorded.
fn record_group(
    ctx: &Ctx<'_>,
    plan: &WhirBlockPlan,
    b: &mut LfmBuilder,
    front: &super::super::whir_block::LeafFront,
    g: usize,
    args: &Args,
    front_end: u64,
    absolute: &Arc<[bool]>,
    st: &mut Stats,
    spare: &mut Option<(Vec<Instr>, Vec<u64>)>,
    v3: Option<&'static super::super::builder::kc_piece::PieceRelease>,
    stamping: bool,
) -> Result<GroupRec, String> {
    let t_emit = Instant::now();
    let first = b.next_addr();
    if let Some((i, r)) = spare.take() {
        b.s2_recycle(i, r);
    }
    b.resume_at(first, 0, &[])?;
    hook::ON.with(|o| o.set(true));
    hook::N.with(|n| n.set(0));
    hook::MARKS.with(|m| m.borrow_mut().clear());
    // Layout v3: the pinned release's cut library over this emission (its calls recorded;
    // `stamping`: a hit that has its leaves stamped, its body not run).
    if let Some(rel) = v3 {
        b.set_pieces(Some(if stamping {
            rel.stamper()
        } else {
            rel.itemizer()
        }));
    }
    let mut at = 0u32;
    let r = plan.s2_emit_group(b, front, g, &mut at);
    #[cfg(test)]
    assert!(
        !stamping || !PANIC_BY_KEY.load(std::sync::atomic::Ordering::SeqCst),
        "a test's panic"
    );
    hook::ON.with(|o| o.set(false));
    let v3_lib = if v3.is_some() {
        Some(
            b.take_pieces()
                .ok_or("layout v3: the cut library is gone")?,
        )
    } else {
        None
    };
    let marks = hook::MARKS.with(|m| std::mem::take(&mut *m.borrow_mut()));
    // Sealed before an error leaves: a builder resumes only after a seal, and a stamped run that fails is
    // followed by the group's full one.
    let piece = b.seal();
    let outputs = r?;
    #[cfg(test)]
    if stamping && FAIL_STAMPED_RUNS.load(std::sync::atomic::Ordering::SeqCst) {
        return Err("failed by a test".into());
    }
    st.emit_ms += t_emit.elapsed().as_secs_f64() * 1e3;
    let t_post = Instant::now();
    let mut instrs = piece.instrs;
    #[cfg(test)]
    {
        let class = SEG_CLASS.with(|c| c.get());
        if matches!(class, 'F' | 'W' | 'P' | 'E')
            && std::env::var("S2_SEGS").is_ok_and(|v| v == "1")
        {
            st.segs = tests::seg_census(class, &instrs, &marks, absolute);
        }
    }
    // The readers' one-output selects, from the group's own reads (no later part but the tail
    // reads a group's cell; the tail's guard checks it): in the fused pass below.
    let reads = &piece.reads;
    let unread_of = |a: Addr| {
        a.0.checked_sub(first)
            .and_then(|k| reads.get(k as usize))
            .is_none_or(|&n| n == 0)
    };
    // The declared-argument check: every read below the part is a release constant, address 0,
    // a carried root, an answer, or a front cell after the hinted ones.
    let carried: IdMap<u64, u32> = args
        .carried
        .iter()
        .enumerate()
        .map(|(i, a)| (*a, i as u32))
        .collect();
    let answers: IdMap<u64, u32> = args
        .answers
        .iter()
        .enumerate()
        .map(|(i, a)| (*a, i as u32))
        .collect();
    let classify = |a: u64| -> Result<Rc, String> {
        if a >= first {
            Ok(Rc::Own(a - first))
        } else if let Some(&i) = carried.get(&a) {
            Ok(Rc::Carried(i))
        } else if let Some(&i) = answers.get(&a) {
            Ok(Rc::Answer(i))
        } else if a >= args.hinted_end && a < front_end {
            Ok(Rc::FrontEnd(front_end - a))
        } else {
            Err(format!(
                "group {g}: an outside read at {a} is not a declared argument"
            ))
        }
    };
    let mut front_reads = Vec::new();
    for &(a, _) in &piece.outside {
        if a == 0 || absolute.get(a as usize).copied().unwrap_or(false) {
            continue;
        }
        match classify(a) {
            Ok(r) => front_reads.push(r),
            Err(e) => {
                st.undeclared += 1;
                return Err(e);
            }
        }
    }
    let outputs: Vec<(u64, u64)> = outputs
        .iter()
        .map(|(n, d)| (n.addr().0 - first, d.addr().0 - first))
        .collect();
    // Change L: a learning walk (the release sweep) digests the structural stream as emitted (the
    // selects not yet decided), as a block's stripped run meets it.
    let stream = if ctx.learn {
        hook::StreamDigest::new(
            first,
            front_end,
            args.hinted_end,
            &args.carried,
            &args.answers,
            absolute.clone(),
        )
        .of_emission(&instrs, &marks, piece.end_addr - first, &outputs)
    } else {
        [0; 32]
    };
    st.post_parts[0] += t_post.elapsed().as_secs_f64() * 1e3;
    let tp = Instant::now();
    let raw = cut_raw(instrs.len(), &marks)?;
    st.post_parts[1] += tp.elapsed().as_secs_f64() * 1e3;
    let stamps: &[stamp::StampCall] = v3_lib.as_ref().map_or(&[], |l| &l.stamps);
    if let Some(l) = &v3_lib {
        let mut held = stamps.iter().map(|c| c.at).peekable();
        for &(lo, hi, _, id) in &l.calls {
            while held.next_if(|&at| at < lo).is_some() {}
            if held.next_if_eq(&lo).is_none() {
                let hit = l.ids.get(id as usize).is_some_and(|x| x.1);
                let n = if hit {
                    &mut st.ran_held
                } else {
                    &mut st.ran_missed
                };
                n.0 += 1;
                n.1 += hi - lo;
            }
        }
    }
    if !stamps.iter().all(|c| c.selects_hold(&|a| !unread_of(a))) {
        return Err(stamp::SELECTS.into());
    }
    // Layout v3: this group's cut over its own leaves (the raw ranges split at gap hints, as the
    // fused pass below splits them; a stamped call's row its leaves), checked against the fused
    // pass's leaf count.
    let v3_cut = match (v3, &v3_lib) {
        (Some(rel), Some(lib)) => {
            let leaves = leaf_ranges(&instrs, &raw);
            let calls = pcut::live_cut(instrs.len(), &leaves, &marks, lib, rel.hint_key())
                .map_err(|e| format!("group {g}: {e}"))?;
            st.v3_calls += lib.calls.len();
            Some(stamp::cut_expanded(&leaves, calls, stamps)?)
        }
        _ => None,
    };
    let tp = Instant::now();
    let mut new = 0usize;
    let (per, val0s, mut unread, n3, n2, splices) = bodies_fused(
        ctx,
        &mut instrs,
        &raw,
        stamps,
        absolute,
        0,
        0,
        &unread_of,
        first,
        &mut new,
    )?;
    st.post_parts[3] += tp.elapsed().as_secs_f64() * 1e3;
    let stamped: usize = stamps.iter().map(|c| c.leaves()).sum();
    let hinted = stamps.iter().filter(|c| c.is_hints()).count();
    if let Some((n, _)) = &v3_cut
        && *n != per.len() - hinted + stamped
    {
        return Err(format!(
            "layout v3: group {g}'s cut has {n} leaves, its emission {} and {stamped} stamped in \
             {} calls ({hinted} hint runs): refused",
            per.len(),
            stamps.len()
        ));
    }
    for c in stamps {
        c.unread_into(first, &mut unread);
    }
    unread.sort_unstable();
    st.stamped += stamps.len() - hinted;
    st.stamped_leaves += stamped;
    st.v3_cut = v3_cut;
    let tp = Instant::now();
    st.new_digests += new;
    st.leaves_emitted += per.len();
    st.instrs_emitted += instrs.len();
    let mut rec = GroupRec {
        runs: Vec::new(),
        slots: Vec::new(),
        addrs: piece.end_addr - first,
        b3: n3,
        b2: n2,
        outputs,
        unread,
        front_reads,
        label: args.label,
        label_fixed: true,
        stream,
    };
    let mut rb = RunsBuilder::default();
    let mut recipes: Vec<Rc> = Vec::new();
    // A port of a stamped call as its word in a leaf of this group (the lane rule below).
    let port_rc = |a: u64| -> Result<Rc, String> {
        if a == 0 || absolute.get(a as usize).copied().unwrap_or(false) {
            Ok(Rc::Val(a))
        } else {
            classify(a)
        }
    };
    let port_addrs: &[u64] = v3_lib.as_ref().map_or(&[], |l| &l.stamp_ports);
    let mut next = splices.iter().peekable();
    // The stamped calls stay calls ([`stamp::CallPart`]), the record the leaves between them; the
    // full check and a second pass also make the whole record, to compare with the full emission's.
    let infos = stamp::infos().unwrap_or(&[]);
    #[cfg(feature = "parallel")]
    let compared = matches!(ctx.kc, KcWalk::Emitted(..));
    #[cfg(not(feature = "parallel"))]
    let compared = false;
    let mut whole =
        (!stamps.is_empty() && (compared || items::full_check())).then(RunsBuilder::default);
    let mut calls: Vec<stamp::CallPart> = Vec::with_capacity(stamps.len() - hinted);
    let mut leaf = 0usize;
    for k in 0..=per.len() {
        while let Some(s) = next.next_if(|s| s.leaf == k && !stamps[s.stamp].is_hints()) {
            let c = &stamps[s.stamp];
            if let Some(w) = &mut whole {
                c.push(w, first, (s.b3, s.b2), port_addrs, &port_rc, &mut recipes)?;
            }
            calls.push(c.part(infos, first, rb.runs.len(), leaf, (s.b3, s.b2))?);
            leaf += c.leaves();
            rb.cut = true;
        }
        if k == per.len() {
            break;
        }
        let body = per.bodies[k];
        let words = per.words_of(k);
        recipes.clear();
        // [a_lo, b3, b2, ext.., vals..]: the body's value words start at its val0.
        let val0 = val0s[k] as usize;
        for (w, &x) in words.iter().enumerate() {
            let r = match w {
                0 if x == 0 => Rc::Val(0),
                0 => Rc::Own(x - first),
                1 => Rc::B3(x),
                2 => Rc::B2(x),
                _ if w >= val0 => Rc::Slot(x),
                // The lane rule: a Pack lane reading address 0 or a release constant is a word
                // whose value is that fixed address (the release prologue is in the memo key).
                _ if x == 0 || absolute.get(x as usize).copied().unwrap_or(false) => Rc::Val(x),
                _ => classify(x)?,
            };
            recipes.push(r);
        }
        // A hint run's row stands for the run, each hint at the next cell.
        let hints = next.next_if(|s| s.leaf == k);
        let n = hints.map_or(1, |s| stamps[s.stamp].leaves());
        // The run as one call of its leaf's template, joined to the run right before it.
        let held = match (hints, &recipes[..]) {
            (Some(_), &[Rc::Own(a0), Rc::B3(b3), Rc::B2(b2)]) => {
                stamp::hint_info(body).map(|info| stamp::CallPart {
                    info,
                    run: rb.runs.len(),
                    leaf,
                    a0,
                    b3,
                    b2,
                    ports: (0, 0),
                    n,
                })
            }
            _ => None,
        };
        let glue = held.is_none().then_some(&mut rb);
        for b in glue.into_iter().chain(&mut whole) {
            b.push(body, &recipes);
            if n > 1 {
                b.repeat(body, &mut recipes.clone(), n)?;
            }
        }
        if let Some(c) = held {
            match calls.last_mut() {
                Some(p)
                    if std::ptr::eq(p.info, c.info)
                        && (p.run, p.b3, p.b2) == (c.run, c.b3, c.b2)
                        && p.leaf + p.n == c.leaf
                        && p.a0 + p.n as u64 == c.a0 =>
                {
                    p.n += n
                }
                _ => calls.push(c),
            }
            rb.cut = true;
        }
        leaf += n;
    }
    if next.next().is_some() {
        return Err(format!(
            "layout v3: group {g} has a stamped call out of place"
        ));
    }
    (rec.runs, rec.slots) = (rb.runs, rb.slots);
    st.whole = whole.map(|w| GroupRec {
        runs: w.runs,
        slots: w.slots,
        ..rec.clone()
    });
    st.calls = calls;
    st.ports = port_addrs
        .iter()
        .map(|&a| stamp::port_code(a, first))
        .collect();
    st.post_parts[4] += tp.elapsed().as_secs_f64() * 1e3;
    st.post_ms += t_post.elapsed().as_secs_f64() * 1e3;
    let piece_reads = piece.reads;
    *spare = Some((instrs, piece_reads));
    Ok(rec)
}

/// Expands a group at its true bases, its stamped calls' leaves in their places (`calls`) or left
/// out.
fn expand_group(g: &GroupPart, front_end: u64, calls: bool, out: &mut Flat) {
    if g.calls.is_empty() || !calls {
        expand(&g.rec, g.f, g.b3, g.b2, &g.args, front_end, g.slots(), out);
        return;
    }
    out.off.push(0);
    let (mut at, mut cur) = (0usize, 0usize);
    let args = (&g.args.carried[..], &g.args.answers[..], g.args.label);
    let mut glue = |to: usize, out: &mut Flat| {
        let runs = &g.rec.runs[at..to];
        expand_runs(
            runs,
            g.slots(),
            &mut cur,
            (g.f, g.b3, g.b2),
            args,
            front_end,
            out,
        );
        at = to;
    };
    for c in &g.calls {
        glue(c.run, out);
        let i = c.info;
        for q in 0..c.n as u64 {
            expand_runs(
                &i.rec.runs,
                &i.rec.slots,
                &mut 0,
                (g.f + c.a0 + q * i.rec.addrs, g.b3 + c.b3, g.b2 + c.b2),
                (g.ports_of(c), &[], 0),
                front_end,
                out,
            );
        }
    }
    glue(g.rec.runs.len(), out);
}

/// Expands a group record at its true bases.
fn expand(
    rec: &GroupRec,
    f: u64,
    b3: u64,
    b2: u64,
    args: &Args,
    front_end: u64,
    slots: &[u64],
    out: &mut Flat,
) {
    out.bodies.reserve(rec.leaves());
    if out.off.is_empty() {
        out.off.push(0);
    }
    let args = (&args.carried[..], &args.answers[..], args.label);
    expand_runs(&rec.runs, slots, &mut 0, (f, b3, b2), args, front_end, out);
}

/// Runs expanded at true bases (first address, B3L and B2L rows) over argument cells (carried,
/// answers) and a label: an `Rc::Slot` word takes the literal lane `slots[*cur]` and moves the
/// cursor.
fn expand_runs(
    runs: &[Run],
    slots: &[u64],
    cur: &mut usize,
    (f, b3, b2): (u64, u64, u64),
    (carried, answers, label): (&[u64], &[u64], u64),
    front_end: u64,
    out: &mut Flat,
) {
    for run in runs {
        for q in 0..run.count as i64 {
            for (r, &d) in run.base.iter().zip(&run.stride) {
                out.words.push(match rc_moved(r, d.wrapping_mul(q)) {
                    Rc::Own(o) => f + o,
                    Rc::B3(o) => b3 + o,
                    Rc::B2(o) => b2 + o,
                    Rc::Carried(i) => carried[i as usize],
                    Rc::Answer(i) => answers[i as usize],
                    Rc::FrontEnd(o) => front_end - o,
                    Rc::Val(v) => v,
                    Rc::Aff(base, slope) => {
                        canon(&(FE::from(base) + FE::from(slope) * FE::from(label)))
                    }
                    Rc::Slot(_) => {
                        *cur += 1;
                        slots[*cur - 1]
                    }
                });
            }
            out.bodies.push(run.body);
            out.off.push(out.words.len() as u32);
        }
    }
}

/// [`prologue_digest`] over the release constants as `(address, canonical lanes)`, in program
/// order (a closed pool by address: [`super::super::builder::LfmBuilder::closed_prologue`]): the
/// LAYOUT of the prologue. Every constant's address, and the value of each word of the VM's list
/// ([`super::super::l1_release::is_release_word`]); a program's prepared root is stated as a root at
/// its address, without its value. No admitted body reads a root (`kc_shape::kc_admit`), so programs
/// whose prologues are laid out alike share a key.
#[cfg(all(feature = "parallel", any(test, feature = "canon-tiers")))]
pub(crate) fn prologue_digest_of(consts: &[(u64, [u64; 4])]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"KCPROLO2");
    h.update(&(consts.len() as u64).to_le_bytes());
    for (addr, value) in consts {
        h.update(&addr.to_le_bytes());
        if !super::super::l1_release::is_release_word(value) {
            h.update(&0u64.to_le_bytes());
            continue;
        }
        h.update(&(value.len() as u64).to_le_bytes());
        for v in value {
            h.update(&v.to_le_bytes());
        }
    }
    *h.finalize().as_bytes()
}

/// What a group's capture produced: its literal lanes, its structural stream digest, its address
/// count and its bus outputs (own offsets).
type CaptureOut<'a> = (&'a [u64], Option<&'a [u8; 32]>, u64, &'a [(u64, u64)]);

/// ★ kcsound stage 3, shadow mode ([`super::super::kc_bundle`]): a K or C group the release macros
/// captured runs again, stripped, on the decoded-key arm (its key from the shared classifier, the
/// key's bus decisions and fixed rows from `src`: the pinned bundle, or the process maps while the
/// release generation collects). Its literal lanes, structural stream, address count and outputs
/// must be the capture's; capture's output is the one used. `Ok(true)`: equal; `Ok(false)`: not
/// decodable (the classifier did not admit it, or its key names a digest the bundle lacks: the
/// group keeps capture alone); `Err`: a difference, which refuses the proof.
#[cfg(feature = "parallel")]
#[allow(clippy::too_many_arguments)]
fn kc_shadow(
    b: &mut LfmBuilder,
    plan: &WhirBlockPlan,
    front: &super::super::whir_block::LeafFront,
    g: usize,
    args: &Args,
    front_end: u64,
    absolute: &Arc<[bool]>,
    src: super::super::kc_bundle::DecodeFrom,
    (cap, stream, addrs, outs): CaptureOut<'_>,
) -> Result<bool, String> {
    let Some((cap2, stream2, addrs2, outs2, _)) =
        kc_decoded_run(b, plan, front, g, args, front_end, absolute, src)?
    else {
        return Ok(false);
    };
    if addrs2 != addrs {
        return Err(format!(
            "its decoded arm emits {addrs2} addresses, capture {addrs}"
        ));
    }
    if outs2 != outs {
        return Err("its decoded arm's bus outputs differ from capture's".into());
    }
    if stream2.as_ref() != stream {
        return Err("its decoded arm's structural stream differs from capture's".into());
    }
    if cap2 != cap {
        let at = cap2.iter().zip(cap).position(|(a, b)| a != b);
        return Err(format!(
            "its decoded arm's literal lanes differ from capture's ({} vs {} lanes, first \
             difference at {at:?})",
            cap2.len(),
            cap.len()
        ));
    }
    Ok(true)
}

/// A decoded-arm run's literal lanes, structural stream digest, address count, outputs and its
/// stream's count of reads no rule names (review F2).
type DecodedRun = (Vec<u64>, Option<[u8; 32]>, u64, Vec<(u64, u64)>, u64);

/// One stripped run of group `g` on the decoded-key arm ([`kc_shadow`]): `None` when it is not
/// decodable (not admitted, or a digest its source lacks).
#[cfg(feature = "parallel")]
#[allow(clippy::too_many_arguments)]
fn kc_decoded_run(
    b: &mut LfmBuilder,
    plan: &WhirBlockPlan,
    front: &super::super::whir_block::LeafFront,
    g: usize,
    args: &Args,
    front_end: u64,
    absolute: &Arc<[bool]>,
    src: super::super::kc_bundle::DecodeFrom,
) -> Result<Option<DecodedRun>, String> {
    use super::super::kc_bundle::{BUNDLE_MISS, DECODE_FROM, DECODED_TOOK};
    use super::super::whir_block::KC_DECODED;
    let first = b.next_addr();
    b.resume_at(first, 0, &[])?;
    hook::STRIP.with(|x| x.set(true));
    hook::CAPTURE.with(|c| *c.borrow_mut() = Some(Vec::new()));
    hook::STREAM.with(|s| {
        *s.borrow_mut() = Some(Box::new(hook::StreamDigest::new(
            first,
            front_end,
            args.hinted_end,
            &args.carried,
            &args.answers,
            absolute.clone(),
        )))
    });
    KC_DECODED.with(|d| d.set(true));
    DECODE_FROM.with(|d| d.set(Some(src)));
    BUNDLE_MISS.with(|m| m.set(false));
    DECODED_TOOK.with(|t| t.set(false));
    let mut at = 0u32;
    let r = plan.s2_emit_group(b, front, g, &mut at);
    KC_DECODED.with(|d| d.set(false));
    DECODE_FROM.with(|d| d.set(None));
    hook::STRIP.with(|x| x.set(false));
    let cap2 = hook::CAPTURE
        .with(|c| c.borrow_mut().take())
        .unwrap_or_default();
    let stream2 = hook::STREAM.with(|s| s.borrow_mut().take());
    let missed = BUNDLE_MISS.with(|m| m.replace(false));
    let took = DECODED_TOOK.with(|t| t.replace(false));
    let addrs2 = b.next_addr() - first;
    let _ = b.seal();
    let outputs = match r {
        Ok(o) => o,
        Err(_) if missed => return Ok(None),
        Err(e) => return Err(format!("its decoded arm: {e}")),
    };
    if !took {
        return Ok(None);
    }
    let outs2: Vec<(u64, u64)> = outputs
        .iter()
        .map(|(n, d)| (n.addr().0 - first, d.addr().0 - first))
        .collect();
    let undeclared = stream2.as_ref().map_or(0, |d| d.undeclared());
    let stream2 = stream2.map(|d| d.finish(addrs2, &outs2));
    Ok(Some((cap2, stream2, addrs2, outs2, undeclared)))
}

/// ★ kcsound stage 3, the fast replay: group `g`'s record from the pinned bundle by its key's
/// digest (the shared classifier on the builder as the body finds it, `prologue` the release
/// prologue's digest), and its literal lanes from the record's recipes over the classifier's plan
/// values (the commit label, the fork index, the affine lanes). Nothing is emitted. `None`: not
/// replayable (the classifier does not admit the group, or the bundle has no record for its key).
/// Lanes that the record's recipes cannot give are an error of the record's own, apart from the replay's.
#[cfg(feature = "parallel")]
pub(crate) fn kc_replay(
    kc: KcWalk,
    plan: &WhirBlockPlan,
    front: &super::super::whir_block::LeafFront,
    g: usize,
    b: &LfmBuilder,
    prologue: &[u8; 32],
) -> Result<Option<KcReplayed>, String> {
    use super::super::whir_block::kc::KcVerdict;
    // Review R-KCREPLAY-RO F5 / C2: the replay is verifier-only. Its bundle comes from the walk's
    // context ([`Ctx::kc`]), which only the verifier's walk sets (`walk_schedule`; the census test
    // `kc_replay_is_verifier_only`), and it runs only once a verifier key pinned that bundle
    // (`KC_PINNED`, set by `designb_host::verify::check_kc_pin` alone); a prover path never
    // reaches it.
    let Some(bundle) = kc.bundle() else {
        return Err(
            "the K / C replay runs only in the verifier's walk under a pinned bundle".into(),
        );
    };
    if !super::super::kc_bundle::KC_PINNED.load(std::sync::atomic::Ordering::SeqCst) {
        return Err("the K / C replay runs only in a verify under a pinned bundle".into());
    }
    let KcVerdict::Eligible(call) = plan.kc_classify(front, g, b, prologue)? else {
        return Ok(None);
    };
    #[cfg(test)]
    assert!(
        !PANIC_BY_KEY.load(std::sync::atomic::Ordering::SeqCst),
        "a test's panic"
    );
    let d = call.shape.digest();
    let Some(rec) = bundle.records.get(&d) else {
        return Ok(None);
    };
    let lanes = rec.lanes_of(call.label, call.fork, &call.lanes);
    Ok(Some((d, rec, lanes)))
}

/// A replayed K / C group: its key's digest, its record, its literal lanes (or why the record's recipes
/// do not give them).
#[cfg(feature = "parallel")]
pub(crate) type KcReplayed = (
    [u8; 32],
    &'static super::super::kc_bundle::KcRecord,
    Result<Vec<u64>, String>,
);

/// What the verifier's walk takes for a K / C group that has a release macro.
#[cfg(feature = "parallel")]
enum KcTaken {
    /// The bundle record (its key's digest) with these literal lanes, nothing emitted.
    Record([u8; 32], Vec<u64>),
    /// The group's own capture. With the record's key digest and what is wrong, when the bundle holds
    /// a record that does not fit.
    Capture(Option<([u8; 32], String)>),
    /// The capture, which this replay must equal, else the file is refused.
    Held(KcReplayed),
}

/// ★ [`KcTaken`] of a replay `r` over the release macro `rec`. The record is taken when it gives its
/// lanes and states the macro's structure. If not, the group's own capture is taken, the way of a group
/// without a record, and the record is named; under the full check (`full`) it is held to the capture
/// instead, which refuses it.
#[cfg(feature = "parallel")]
fn kc_taken(r: Option<KcReplayed>, rec: &GroupRec, full: bool) -> KcTaken {
    let Some((d, kr, lanes)) = r else {
        return KcTaken::Capture(None);
    };
    let what = match lanes {
        Ok(lanes) if replays(kr, &lanes, rec) => return KcTaken::Record(d, lanes),
        lanes if full => return KcTaken::Held((d, kr, lanes)),
        Ok(_) => "its record states another structure than its release macro".to_string(),
        Err(e) => e,
    };
    KcTaken::Capture(Some((d, what)))
}

/// The capture path's K / C shadow source: the walk's pinned bundle (the replay, which must
/// equal capture), else the process maps while the release generation collects, else none.
#[cfg(feature = "parallel")]
fn walk_kc_source(kc: KcWalk) -> Option<super::super::kc_bundle::DecodeFrom> {
    use super::super::kc_bundle::{DecodeFrom, collecting};
    match kc.bundle() {
        Some(b) => Some(DecodeFrom::Bundle(b)),
        None => collecting().then_some(DecodeFrom::Process),
    }
}

/// Whether a replayed record and its lanes are a capture's: its stream digest, address count,
/// outputs and every literal lane. Returns which part differs.
#[cfg(feature = "parallel")]
fn kc_replay_fits(
    rec: &super::super::kc_bundle::KcRecord,
    lanes: &[u64],
    (cap, stream, addrs, outs): CaptureOut<'_>,
) -> Result<(), String> {
    if stream != Some(&rec.stream) {
        return Err("its record's structural stream differs from capture's".into());
    }
    if rec.addrs != addrs {
        return Err(format!(
            "its record has {} addresses, capture {addrs}",
            rec.addrs
        ));
    }
    if rec.outputs != outs {
        return Err("its record's bus outputs differ from capture's".into());
    }
    if lanes != cap {
        let at = lanes.iter().zip(cap).position(|(a, b)| a != b);
        return Err(format!(
            "its replayed literal lanes differ from capture's ({} vs {} lanes, first difference \
             at {at:?})",
            lanes.len(),
            cap.len()
        ));
    }
    Ok(())
}

/// The release generation (`lean_plan kcbundle`, the process maps as the decoded arm's source):
/// group `g`, whose decoded arm reproduced its capture, adds to its key's record. The key's first
/// group runs the decoded arm six more times: with the absorbed commit label / fork index moved
/// (`census_hook::OVR_LABEL / OVR_FORK`: each literal's label and fork bytes and their places),
/// and with every affine coefficient and constant of its buses at its marker, then at its second
/// marker (`census_hook::OVR_AFF`, `kc_shape::MARK_HI`: each literal's affine source); it derives
/// the record
/// ([`super::super::kc_bundle::GenRec::derive`]). Every later group must give the record's lanes.
#[cfg(feature = "parallel")]
#[allow(clippy::too_many_arguments)]
fn kc_collect_record(
    b: &mut LfmBuilder,
    plan: &WhirBlockPlan,
    front: &super::super::whir_block::LeafFront,
    g: usize,
    args: &Args,
    front_end: u64,
    absolute: &Arc<[bool]>,
    prologue: &[u8; 32],
    (cap, stream, addrs, outs): CaptureOut<'_>,
) -> Result<(), String> {
    use super::super::kc_bundle::{COLLECT, DecodeFrom, FirstGroup, GenRec};
    use super::super::whir_block::kc::KcVerdict;
    use std::collections::BTreeMap;
    let KcVerdict::Eligible(call) = plan.kc_classify(front, g, b, prologue)? else {
        return Ok(());
    };
    let digest = call.shape.digest();
    {
        let mut c = COLLECT
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(c) = c.as_mut() else {
            return Ok(());
        };
        if let Some(rec) = c.records.get_mut(&digest) {
            rec.narrow(
                (stream, addrs, outs),
                cap,
                call.label,
                call.fork,
                &call.lanes,
            );
            return Ok(());
        }
    }
    // The key's first group: the label's and the fork index's byte places, then the affine
    // sources (two independent marker sets, review F3).
    const M: u64 = 0x8877_6655_4433_2211;
    let undeclared = std::cell::Cell::new(0u64);
    let mut moved = |label: Option<u64>, fork: Option<u64>, aff: u8| -> Result<Vec<u64>, String> {
        hook::OVR_LABEL.with(|x| x.set(label));
        hook::OVR_FORK.with(|x| x.set(fork));
        hook::OVR_AFF.with(|x| x.set(aff != 0));
        super::super::kc_shape::MARK_HI.with(|x| x.set(aff == 2));
        let r = kc_decoded_run(
            b,
            plan,
            front,
            g,
            args,
            front_end,
            absolute,
            DecodeFrom::Process,
        );
        hook::OVR_LABEL.with(|x| x.set(None));
        hook::OVR_FORK.with(|x| x.set(None));
        hook::OVR_AFF.with(|x| x.set(false));
        super::super::kc_shape::MARK_HI.with(|x| x.set(false));
        match r? {
            Some((v, s, a, o, u)) if s.as_ref() == stream && a == addrs && o == outs => {
                undeclared.set(undeclared.get().max(u));
                Ok(v)
            }
            Some(_) => {
                Err("a moved label, fork index or affine source changes its structure".into())
            }
            None => Err("not decodable with a moved label, fork index or affine source".into()),
        }
    };
    let mut all_runs = || -> Result<_, String> {
        Ok((
            moved(Some(M), None, 0)?,
            moved(Some(0), None, 0)?,
            moved(None, Some(M), 0)?,
            moved(None, Some(0), 0)?,
            moved(None, None, 1)?,
            moved(None, None, 2)?,
        ))
    };
    let runs = all_runs();
    let decode = |d: u64| -> Option<Vec<(u8, u8)>> {
        let mut m = Vec::new();
        for pos in 0..8u8 {
            let byte = (d >> (8 * pos as u32)) & 0xff;
            if byte == 0 {
                continue;
            }
            let i = (0..8u8).find(|&i| (M >> (8 * i as u32)) & 0xff == byte)?;
            m.push((pos, i));
        }
        Some(m)
    };
    let derived = runs.and_then(|(l1, l0, f1, f0, marked, marked_hi)| {
        if [l1.len(), l0.len(), f1.len(), f0.len()]
            .iter()
            .any(|&n| n != cap.len())
        {
            return Err("the literal count follows the label or the fork index".to_string());
        }
        let mut places = BTreeMap::new();
        for j in 0..cap.len() {
            let (Some(lab), Some(fork)) = (
                decode(l1[j].wrapping_sub(l0[j])),
                decode(f1[j].wrapping_sub(f0[j])),
            ) else {
                return Err(format!(
                    "literal lane {j}: label or fork bytes not byte-placed"
                ));
            };
            if !lab.is_empty() || !fork.is_empty() {
                places.insert(j as u32, (lab, fork));
            }
        }
        let Some(stream) = stream else {
            return Err("no stream digest".to_string());
        };
        Ok(GenRec::derive(FirstGroup {
            stream: *stream,
            addrs,
            outputs: outs,
            cap,
            label: call.label,
            fork: call.fork,
            lanes: &call.lanes,
            places,
            marked: &marked,
            marked_hi: &marked_hi,
            undeclared: undeclared.get(),
        }))
    });
    let rec = derived.unwrap_or_else(|why| GenRec {
        rec: Err(why),
        groups: 1,
        stored: None,
    });
    let mut c = COLLECT
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(c) = c.as_mut() {
        match c.records.get_mut(&digest) {
            Some(prev) => prev.narrow(
                (stream, addrs, outs),
                cap,
                call.label,
                call.fork,
                &call.lanes,
            ),
            None => {
                c.records.insert(digest, rec);
            }
        }
    }
    Ok(())
}

/// ★ Change L: whether a stripped run of a group fits the record it would take: the record has a
/// structural stream digest, and the run's address count, bus outputs (own offsets), literal lane
/// count and structural stream digest ([`hook::StreamDigest`]) are the record's. The counts alone
/// do not exclude an emitter branch on a literal value (or a literal the constant pool interns)
/// that keeps them: the stream digest does, so the record is the run's own up to its literal
/// lanes. Returns which part differs.
fn capture_fits(
    rec: &GroupRec,
    addrs: u64,
    outputs: &[(u64, u64)],
    lanes: usize,
    stream: Option<&[u8; 32]>,
) -> Result<(), &'static str> {
    if rec.stream == [0; 32] {
        return Err("no stream digest");
    }
    if addrs != rec.addrs {
        return Err("addresses");
    }
    if outputs != &rec.outputs[..] {
        return Err("bus outputs");
    }
    if lanes != rec.slot_words() {
        return Err("literal lanes");
    }
    if stream != Some(&rec.stream) {
        return Err("structure");
    }
    Ok(())
}

/// `rec`, or the first record this walk made for `key` when the two are equal in every field: equal
/// groups hold one record. An emitted group's literal lanes and its label are taken out first; both
/// stay the group's. A key's later groups are compared with its first alone, so a statement costs one
/// comparison a group whatever it holds; a record that differs stays the group's own. Whether it is an
/// earlier group's.
fn one_record<'k>(
    firsts: &Mutex<HashMap<&'k str, Arc<GroupRec>>>,
    key: &'k str,
    rec: GroupRec,
) -> (Arc<GroupRec>, bool) {
    let rec = Arc::new(rec);
    let first = {
        let mut held = firsts.lock().unwrap();
        Arc::clone(held.entry(key).or_insert_with(|| Arc::clone(&rec)))
    };
    if Arc::ptr_eq(&first, &rec) || *first != *rec {
        return (rec, false);
    }
    (first, true)
}

enum GroupOut {
    /// The record, its arguments, whether it was a hit, the captured literal lanes.
    Rec(Arc<GroupRec>, Args, bool, Option<Vec<u64>>),
}

/// The release prologue's digest (its constants in address order, the instructions before the
/// `release_end` mark at `release_pos`), the `|rel..` suffix of every group key: a record's reads of
/// release constants are fixed addresses, valid only under the same layout of the prologue. As
/// [`prologue_digest_of`], it holds every constant's address and the VM's words' values, and a
/// program's root by its address alone: a record names a root by address, never by value, and every
/// use of a record is held to the group's own structural stream. Shared by the walk and the prover's layout v3 (which finds a K / C group's release macro by the same key).
pub(crate) fn release_rel(instrs: &[Instr], release_pos: usize) -> u128 {
    let mut h = Fh(0x7e1, release_pos as u64);
    for ins in &instrs[..release_pos] {
        if let Instr::Const { out, value, .. } = ins {
            h.u(out.0);
            let word: [u64; 4] = core::array::from_fn(|i| canon(&value[i]));
            let vm = super::super::l1_release::is_release_word(&word);
            h.u(u64::from(vm));
            if vm {
                word.iter().for_each(|&x| h.u(x));
            }
        }
    }
    h.fin()
}

/// One group of a walk at its true bases: its record, its declared arguments, its captured
/// literal lanes (an instance group replayed), its first address and B3L / B2L rows.
pub(crate) struct GroupPart {
    rec: Arc<GroupRec>,
    args: Args,
    cap: Option<Vec<u64>>,
    /// The literal lanes of a group this walk emitted, whose record is without them, so that equal
    /// groups hold one ([`one_record`]). Apart from `cap`, which says that the record came from a
    /// file: such a record's templates are never taken from the walk ([`local_bodies`]).
    lanes: Option<Vec<u64>>,
    f: u64,
    b3: u64,
    b2: u64,
    /// Layout v3: the group's cut from its own emission (an F / W / P group of the closed
    /// program under the pinned release), else `None`.
    pub(crate) cut: Option<(usize, Vec<items::V3Call>)>,
    /// Layout v3: the group's stamped calls, in order, their leaves not in `rec` (whose runs then
    /// are the leaves between them), and the calls' ports (true addresses).
    calls: Vec<stamp::CallPart>,
    ports: Vec<u64>,
}

impl GroupPart {
    /// The group's leaves, its stamped calls' among them.
    fn leaves(&self) -> usize {
        self.rec.leaves() + self.stamped_leaves()
    }

    /// Its stamped calls' leaves.
    fn stamped_leaves(&self) -> usize {
        self.calls.iter().map(stamp::CallPart::leaves).sum()
    }

    /// A stamped call's ports.
    fn ports_of(&self, c: &stamp::CallPart) -> &[u64] {
        &self.ports[c.ports.0..c.ports.1]
    }

    /// The literal lanes its `Slot` words take, in expansion order.
    fn slots(&self) -> &[u64] {
        let own = self.cap.as_deref().or(self.lanes.as_deref());
        own.unwrap_or(&self.rec.slots)
    }
}

/// A walk of one program before expansion: the front's and the tail's leaves, every group's
/// record at its true bases ([`walk_parts`]).
pub(crate) struct WalkParts {
    front: Flat,
    groups: Vec<GroupPart>,
    tail: Flat,
    front_end: u64,
    /// Per address of the front: whether a release constant's row writes it.
    absolute: Arc<[bool]>,
    /// Each group's key (its shape projection and the release prologue's digest).
    pub(crate) keys: Vec<String>,
    /// Where the part after these groups starts.
    end: Bases,
    /// The addresses the tail reads below itself.
    tail_reads: Vec<u64>,
}

/// Every leaf of the parts, expanded (base + offset adds), groups in parallel.
fn expand_parts(parts: &WalkParts, workers: usize, st: &mut Stats) -> Vec<Flat> {
    expand_parts_where(parts, workers, st, &|_| true, true)
}

/// [`expand_parts`] with only the groups `keep` names expanded (every other group an empty
/// part: layout v3's direct build takes it from its record), a stamped call's leaves only with
/// `calls`.
fn expand_parts_where(
    parts: &WalkParts,
    workers: usize,
    st: &mut Stats,
    keep: &(dyn Fn(usize) -> bool + Sync),
    calls: bool,
) -> Vec<Flat> {
    let t = Instant::now();
    let mut flats: Vec<Flat> = Vec::with_capacity(parts.groups.len() + 2);
    flats.push(Flat {
        bodies: parts.front.bodies.clone(),
        off: parts.front.off.clone(),
        words: parts.front.words.clone(),
    });
    let next = AtomicUsize::new(0);
    let gflats: Mutex<Vec<Option<Flat>>> =
        Mutex::new((0..parts.groups.len()).map(|_| None).collect());
    std::thread::scope(|sc| {
        for _ in 0..workers.min(parts.groups.len()).max(1) {
            sc.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::SeqCst);
                    if i >= parts.groups.len() {
                        break;
                    }
                    let g = &parts.groups[i];
                    let mut out = Flat::default();
                    if !keep(i) {
                        out.off.push(0);
                        gflats.lock().unwrap()[i] = Some(out);
                        continue;
                    }
                    expand_group(g, parts.front_end, calls, &mut out);
                    gflats.lock().unwrap()[i] = Some(out);
                }
            });
        }
    });
    flats.extend(gflats.into_inner().unwrap().into_iter().map(|x| x.unwrap()));
    flats.push(Flat {
        bodies: parts.tail.bodies.clone(),
        off: parts.tail.off.clone(),
        words: parts.tail.words.clone(),
    });
    st.expand_ms = t.elapsed().as_secs_f64() * 1e3;
    flats
}

/// Where a part of the program starts: its first address, its first B3L and B2L rows.
type Bases = (u64, u64, u64);

/// The parts of the program one walk makes ([`walk_parts`]).
#[derive(Clone, Copy)]
enum Span<'a> {
    /// All of them; refused with [`PAST_MOST`] when the groups have more than `most` leaves, with no
    /// more groups walked than were begun when they passed it.
    Whole { most: usize },
    /// Consecutive groups from the `from`th on, the first at `at` (`None`: the front's end), and
    /// nothing else: up to the `to`th, or, with no `to`, until they have about `leaves` leaves (at
    /// least one group, `most` at the most).
    Groups {
        from: usize,
        to: Option<usize>,
        most: usize,
        leaves: usize,
        at: Option<Bases>,
    },
    /// The front and the tail, once every group was walked: where the tail starts, the groups' bus
    /// outputs in order, the front's cells they read.
    Ends {
        at: Bases,
        outputs: &'a [(u64, u64)],
        reads: &'a std::collections::HashSet<u64>,
    },
}

impl Span<'_> {
    /// The whole program, whatever its size.
    const ALL: Self = Span::Whole { most: usize::MAX };
}

/// [`Span::Whole`]'s refusal of a program with more leaves than it may hold.
pub(crate) const PAST_MOST: &str = "the walk's groups have more leaves than it may hold";

/// Refuses a tail that reads (`outside`: its reads below itself) a select output that group `i`, whose
/// record is `rec` and whose first address is `f`, decided unread.
fn tail_reads_no_unread(
    outside: impl IntoIterator<Item = u64>,
    i: usize,
    f: u64,
    rec: &GroupRec,
) -> Result<(), String> {
    for a in outside {
        if a >= f && a < f + rec.addrs && rec.unread.binary_search(&(a - f)).is_ok() {
            return Err(format!(
                "the tail reads group {i}'s select output decided unread"
            ));
        }
    }
    Ok(())
}

/// The front's cells that a group of record `rec` and arguments `args` reads.
fn front_reads_of<'a>(
    rec: &'a GroupRec,
    args: &'a Args,
    front_end: u64,
) -> impl Iterator<Item = u64> + 'a {
    rec.front_reads.iter().filter_map(move |r| match *r {
        Rc::Carried(i) => Some(args.carried[i as usize]),
        Rc::Answer(i) => Some(args.answers[i as usize]),
        Rc::FrontEnd(o) => Some(front_end - o),
        _ => None,
    })
}

/// The walk ([`schedule_of_v2_of`] up to the expansion): the front, every group (a record, at
/// its true bases), the tail, or what `span` says of them.
fn walk_parts(
    ctx: &Ctx<'_>,
    plan: &WhirBlockPlan,
    of: PartsOf,
    workers: usize,
    st: &mut Stats,
    span: Span<'_>,
) -> Result<WalkParts, String> {
    use super::super::whir_block::s2::SHAPES;
    SHAPES.with(|s| s.set(Some(ctx.table)));
    // The front, census on.
    let t = Instant::now();
    let mut b0 = plan.closed_block_builder();
    hook::ON.with(|o| o.set(true));
    hook::N.with(|n| n.set(0));
    hook::MARKS.with(|m| m.borrow_mut().clear());
    let mut at0 = 0u32;
    let r = plan.s2_emit_front_of(of, &mut b0, &mut at0);
    hook::ON.with(|o| o.set(false));
    let front0 = r?;
    let front_marks = hook::MARKS.with(|m| std::mem::take(&mut *m.borrow_mut()));
    let front_piece = b0.seal();
    let front_end = front_piece.end_addr;
    let release_pos = front_marks
        .iter()
        .find(|m| m.1 == "release_end")
        .map(|m| m.0)
        .ok_or("no release mark")?;
    let mut absolute = vec![false; front_end as usize + 1];
    for ins in &front_piece.instrs[..release_pos] {
        if let Instr::Const { out, .. } = ins {
            absolute[out.0 as usize] = true;
        }
    }
    let absolute: Arc<[bool]> = absolute.into();
    let (fp3, fp2) = b_prefix(&front_piece.instrs);
    let front_b3 = *fp3.last().unwrap() as u64;
    let front_b2 = *fp2.last().unwrap() as u64;
    st.front_ms = t.elapsed().as_secs_f64() * 1e3;
    // The groups, in parallel.
    let t = Instant::now();
    let mut groups = plan.s2_groups_of(of)?;
    match span {
        Span::Whole { .. } => {}
        Span::Groups { from, to, most, .. } => {
            groups.truncate(to.unwrap_or(from.saturating_add(most)));
            groups.drain(..from.min(groups.len()));
        }
        Span::Ends { .. } => groups.clear(),
    }
    // The release prologue (its constants in address order) is part of every key: a record's
    // reads of release constants are fixed addresses, valid only under the same prologue.
    let rel = release_rel(&front_piece.instrs, release_pos);
    let keys: Vec<String> = groups
        .iter()
        .map(|&g| {
            let k = plan.s2_group_key(g)?;
            if items::full_check() && k != plan.s2_group_key_by(g, false)? {
                return Err(format!("group {g}'s key is not its plan's: refused"));
            }
            Ok(format!("{k}|rel{rel:x}"))
        })
        .collect::<Result<_, String>>()?;
    // Each walked group's class, by its own index (a range leaf's groups are not leaf 0's).
    let classes_of = plan.group_classes_of(&groups);
    let classes_of = &classes_of;
    // Layout v3: each F / W / P group's cut is collected from its own full
    // emission under the pinned release's cut library ([`pcut::live_cut`]); such a group always
    // takes the full emission below. None: no release pinned, or order 2.
    let v3_lib = if super::L1_ORDER_VERSION == 3 && !matches!(ctx.kc, KcWalk::Apart) {
        super::super::kc_bundle::release_pieces()?
    } else {
        None
    };
    let results: Mutex<Vec<Option<Walked<GroupOut>>>> =
        Mutex::new((0..groups.len()).map(|_| None).collect());
    let absolute_ref = &absolute;
    // Each key's first emitted record ([`one_record`]).
    let firsts: Mutex<HashMap<&str, Arc<GroupRec>>> = Default::default();
    let sizes = groups.iter().map(|&g| plan.tables_of_group(g));
    let taking = Taking::new(span, sizes.map(|n| n * LEAVES_A_TABLE).collect());
    let taking = &taking;
    std::thread::scope(|sc| {
        for _ in 0..workers.min(groups.len()).max(1) {
            sc.spawn(|| {
                SHAPES.with(|s| s.set(Some(ctx.table)));
                let begin = || {
                    let mut b = plan.closed_block_builder();
                    let front = plan.s2_emit_front_of(of, &mut b, &mut 0u32)?;
                    let _ = b.seal();
                    Ok((b, front))
                };
                let (mut b, mut front) = match begin() {
                    Ok(begun) => begun,
                    Err(e) => {
                        results.lock().unwrap()[0] = Some((Err(e), Stats::default(), 0.0));
                        return;
                    }
                };
                let mut spare = ctx.scratch.lock().unwrap().pop();
                // The release prologue's digest (the K / C classifier's), once a worker.
                #[cfg(feature = "parallel")]
                let mut kc_prologue: Option<[u8; 32]> = None;
                loop {
                    let Some(mut begun) = taking.next() else {
                        if let Some(sp) = spare.take() {
                            ctx.scratch.lock().unwrap().push(sp);
                        }
                        break;
                    };
                    let i = begun.group;
                    let g = groups[i];
                    let tg = Instant::now();
                    let mut gst = Stats::default();
                    // Whether a comparison's panic left the builder in the middle of a run.
                    let mut unwound = false;
                    let r = (|| -> Result<GroupOut, String> {
                        let (carried, answers, hinted_end) = plan.s2_group_args(&front, g)?;
                        let args = Args {
                            label: plan.commit_label(g) as u64,
                            carried,
                            answers,
                            hinted_end,
                        };
                        // Test census (`S2_STRIP_ALL=1`): the group's stripped run, timed without
                        // its stream digest (twice: the second, warm, is kept), with it, with its
                        // encoding but no hash, and with no instruction encoded (the capture's floor
                        // by class and the digest's cost by part), before the walk proper (whose ms
                        // leave these out).
                        #[cfg(test)]
                        if std::env::var("S2_STRIP_ALL").is_ok_and(|v| v == "1") {
                            for mode in [0u8, 0, 1, 2, 3] {
                                let digest = mode > 0;
                                let t = Instant::now();
                                let first = b.next_addr();
                                if let Some((i, r)) = spare.take() {
                                    b.s2_recycle(i, r);
                                }
                                b.resume_at(first, 0, &[])?;
                                hook::STRIP.with(|x| x.set(true));
                                hook::CAPTURE.with(|c| *c.borrow_mut() = Some(Vec::new()));
                                if digest {
                                    hook::STREAM.with(|s| {
                                        let mut d = hook::StreamDigest::new(
                                            first,
                                            front_end,
                                            args.hinted_end,
                                            &args.carried,
                                            &args.answers,
                                            absolute_ref.clone(),
                                        );
                                        d.prof = mode - 1;
                                        *s.borrow_mut() = Some(Box::new(d))
                                    });
                                }
                                let mut at = 0u32;
                                let r = plan.s2_emit_group(&mut b, &front, g, &mut at);
                                hook::STRIP.with(|x| x.set(false));
                                let _ = hook::CAPTURE.with(|c| c.borrow_mut().take());
                                let d = hook::STREAM.with(|s| s.borrow_mut().take());
                                let outputs = r?;
                                let addrs = b.next_addr() - first;
                                let _ = b.seal();
                                if let Some(d) = d {
                                    let outs: Vec<(u64, u64)> = outputs
                                        .iter()
                                        .map(|(n, dd)| (n.addr().0 - first, dd.addr().0 - first))
                                        .collect();
                                    if mode == 1 {
                                        gst.strip_ms[4] += d.encoded() as f64;
                                        gst.strip_ms[5] += d.count() as f64;
                                        gst.strip_ms[6] += d.marks as f64;
                                    }
                                    let _ = d.finish(addrs, &outs);
                                }
                                let ms = t.elapsed().as_secs_f64() * 1e3;
                                match mode {
                                    0 => gst.strip_ms[0] = ms,
                                    1 => gst.strip_ms[1] += ms,
                                    2 => gst.strip_ms[2] += ms,
                                    3 => gst.strip_ms[3] += ms,
                                    _ => {}
                                }
                                gst.strip_total += ms;
                            }
                        }
                        let key = &keys[i];
                        // A group holding an instance kind (CPU, REGISTER, PAGE_*) carries per-table
                        // values (a C group's 13 vs 7, MEASURED): its confirmed record gives the
                        // structure only; the values come from a stripped run of its own emitter
                        // (literal rows captured in order, nothing stored). Any size or count
                        // mismatch records it again.
                        // Stored macros (`ctx.capture`): a K, C or E group takes the same stripped
                        // run, its record giving the structure only.
                        let macro_class =
                            ctx.capture
                                && matches!(classes_of.get(i).copied(), Some('K' | 'C' | 'E'));
                        let instance = macro_class
                            || key.split('|').next().unwrap_or("").split(';').any(|t| {
                                matches!(
                                    t.split('/').next(),
                                    Some("CPU" | "REGISTER" | "PAGE_W" | "PAGE_Z" | "PAGE_P")
                                )
                            });
                        // K / C replay stage 1: a K or C group takes its macro only when the shared
                        // classifier's admission accepts it ([`kc_shape::kc_admit`], no shape
                        // built); any other takes the full emission below.
                        let v3_collect = v3_lib
                            .filter(|_| matches!(classes_of.get(i).copied(), Some('F' | 'W' | 'P')));
                        let kc_admitted = match classes_of.get(i).copied() {
                            Some(c @ ('K' | 'C')) if macro_class => {
                                let facts = plan.kc_facts(&front, g, &b, Some(c))?;
                                if super::super::kc_shape::kc_admit(&facts).is_ok() {
                                    gst.kc_eligible += 1;
                                    true
                                } else {
                                    gst.kc_ineligible += 1;
                                    false
                                }
                            }
                            _ => true,
                        };
                        let mut confirmed = match ctx.memo.lock().unwrap().get(key) {
                            Some(MemoState::Confirmed(rec)) => Some(rec.clone()),
                            _ => None,
                        };
                        #[cfg(test)]
                        if confirmed.is_none()
                            && let Disk::Read(ix) = ctx.disk
                            && let Some(r) = ix.read(key)
                        {
                            let rec = Arc::new(r?);
                            ctx.memo
                                .lock()
                                .unwrap()
                                .insert(key.clone(), MemoState::Confirmed(rec.clone()));
                            confirmed = Some(rec);
                        }
                        // A release macro is for a capturing walk only: it holds no literal lanes.
                        if confirmed.is_none()
                            && ctx.capture
                            && let Disk::Macros(file) = ctx.disk
                        {
                            confirmed = file.get(key).transpose()?;
                        }
                        // ★ The K / C replay (the default under a pinned bundle, review
                        // R-KCREPLAY-RO): an admitted K / C group whose key has a record takes
                        // the record's lanes over its own plan values, nothing emitted, when the
                        // record's structure is the release macro's; else it takes capture below,
                        // its record named ([`kc_taken`]).
                        #[cfg(feature = "parallel")]
                        let mut replayed = None;
                        #[cfg(feature = "parallel")]
                        if let KcWalk::Replay(_) = ctx.kc
                            && instance
                            && kc_admitted
                            && matches!(classes_of.get(i).copied(), Some('K' | 'C'))
                            && let Some(rec) = confirmed.clone()
                        {
                            let prologue = match kc_prologue {
                                Some(p) => p,
                                None => {
                                    let p = prologue_digest_of(
                                        &b.closed_prologue().ok_or("an open pool")?,
                                    );
                                    kc_prologue = Some(p);
                                    p
                                }
                            };
                            let r = kc_replay(ctx.kc, plan, &front, g, &b, &prologue)
                                .map_err(|e| {
                                    format!(
                                        "design B verify: K / C replay: group {g} (class {}, key \
                                         {}): {e}: refused",
                                        classes_of[i],
                                        &blake3::hash(key.as_bytes()).to_hex()[..16]
                                    )
                                })?;
                            replayed = Some(match kc_taken(r, &rec, items::full_check()) {
                                KcTaken::Record(d, lanes) => {
                                    gst.captured += 1;
                                    gst.kc_replayed += 1;
                                    gst.kc_hits.push(d);
                                    return Ok(GroupOut::Rec(rec, args, true, Some(lanes)));
                                }
                                KcTaken::Held(r) => Some(r),
                                KcTaken::Capture(wrong) => {
                                    gst.misfits.extend(wrong.map(|(d, what)| Misfit {
                                        group: g,
                                        class: classes_of[i],
                                        key: *blake3::hash(key.as_bytes()).as_bytes(),
                                        record: Some(d),
                                        what,
                                    }));
                                    None
                                }
                            });
                        }
                        if instance
                            && kc_admitted
                            && v3_collect.is_none()
                            && let Some(rec) = confirmed.clone()
                        {
                            let first = b.next_addr();
                            if let Some((i, r)) = spare.take() {
                                b.s2_recycle(i, r);
                            }
                            b.resume_at(first, 0, &[])?;
                            hook::STRIP.with(|x| x.set(true));
                            hook::CAPTURE.with(|c| *c.borrow_mut() = Some(Vec::new()));
                            // Change L: the run's structural stream, digested as it is emitted.
                            hook::STREAM.with(|s| {
                                *s.borrow_mut() = Some(Box::new(hook::StreamDigest::new(
                                    first,
                                    front_end,
                                    args.hinted_end,
                                    &args.carried,
                                    &args.answers,
                                    absolute_ref.clone(),
                                )))
                            });
                            let mut at = 0u32;
                            let r = plan.s2_emit_group(&mut b, &front, g, &mut at);
                            hook::STRIP.with(|x| x.set(false));
                            let cap = hook::CAPTURE
                                .with(|c| c.borrow_mut().take())
                                .unwrap_or_default();
                            let stream = hook::STREAM.with(|s| s.borrow_mut().take());
                            let outputs = r?;
                            let addrs = b.next_addr() - first;
                            let _ = b.seal();
                            let outs: Vec<(u64, u64)> = outputs
                                .iter()
                                .map(|(n, d)| (n.addr().0 - first, d.addr().0 - first))
                                .collect();
                            let stream = stream.map(|d| d.finish(addrs, &outs));
                            match capture_fits(&rec, addrs, &outs, cap.len(), stream.as_ref()) {
                                Ok(()) => {
                                    gst.captured += 1;
                                    // kcsound stage 3: under the shadow arm or the full check the
                                    // pinned bundle's replay must reproduce capture when the key
                                    // has a record, else the proof is refused (a verify's own walk
                                    // named such a record above and has none here); while the
                                    // release generation collects, the decoded arm, then the
                                    // record.
                                    #[cfg(feature = "parallel")]
                                    if let Some(src) = walk_kc_source(ctx.kc)
                                        && matches!(classes_of.get(i).copied(), Some('K' | 'C'))
                                    {
                                        use super::super::kc_bundle::DecodeFrom;
                                        let refuse = |e: String| {
                                            format!(
                                                "design B verify: K / C shadow: group {g} (class \
                                                 {}, key {}): {e}: refused",
                                                classes_of[i],
                                                &blake3::hash(key.as_bytes()).to_hex()[..16]
                                            )
                                        };
                                        let prologue = match kc_prologue {
                                            Some(p) => p,
                                            None => {
                                                let p = prologue_digest_of(
                                                    &b.closed_prologue().ok_or_else(|| {
                                                        refuse("an open pool".into())
                                                    })?,
                                                );
                                                kc_prologue = Some(p);
                                                p
                                            }
                                        };
                                        let captured = (&cap[..], stream.as_ref(), addrs, &outs[..]);
                                        let equal = match src {
                                            DecodeFrom::Bundle(_) => {
                                                let r = match replayed.take() {
                                                    Some(r) => r,
                                                    None => kc_replay(
                                                        ctx.kc, plan, &front, g, &b, &prologue,
                                                    )
                                                    .map_err(refuse)?,
                                                };
                                                match r {
                                                    Some((d, r, lanes)) => {
                                                        let lanes = lanes.map_err(refuse)?;
                                                        kc_replay_fits(r, &lanes, captured)
                                                            .map_err(refuse)?;
                                                        gst.kc_hits.push(d);
                                                        true
                                                    }
                                                    None => false,
                                                }
                                            }
                                            DecodeFrom::Process => {
                                                let equal = kc_shadow(
                                                    &mut b,
                                                    plan,
                                                    &front,
                                                    g,
                                                    &args,
                                                    front_end,
                                                    absolute_ref,
                                                    src,
                                                    captured,
                                                )
                                                .map_err(refuse)?;
                                                if equal {
                                                    kc_collect_record(
                                                        &mut b,
                                                        plan,
                                                        &front,
                                                        g,
                                                        &args,
                                                        front_end,
                                                        absolute_ref,
                                                        &prologue,
                                                        captured,
                                                    )
                                                    .map_err(refuse)?;
                                                }
                                                equal
                                            }
                                        };
                                        if equal {
                                            gst.kc_shadow_equal += 1;
                                        } else {
                                            gst.kc_shadow_uncovered += 1;
                                        }
                                    }
                                    return Ok(GroupOut::Rec(rec, args, true, Some(cap)));
                                }
                                Err(why) => {
                                    // The release generation makes no bundle from a group that
                                    // has a release macro and doesn't fit it: its record would
                                    // be missing, and every such group of a block would be
                                    // emitted in full, with the proof still accepted.
                                    #[cfg(feature = "parallel")]
                                    if super::super::kc_bundle::collecting() {
                                        return Err(format!(
                                            "kcbundle: group {g} is not its release macro's \
                                             ({why} differs), so the bundle would lose its \
                                             record: refused"
                                        ));
                                    }
                                    if why == "structure" {
                                        gst.stream_mismatch += 1;
                                    }
                                }
                            }
                            gst.capture_mismatch += 1;
                        }
                        if !instance
                            && !ctx.capture
                            && v3_collect.is_none()
                            && let Some(rec) = confirmed
                            && (!rec.label_fixed || rec.label == args.label)
                        {
                            return Ok(GroupOut::Rec(rec, args, true, None));
                        }
                        #[cfg(test)]
                        SEG_CLASS.with(|c| c.set(classes_of.get(i).copied().unwrap_or('?')));
                        let mut run = |stamping: bool, gst: &mut Stats| {
                            record_group(
                                ctx,
                                plan,
                                &mut b,
                                &front,
                                g,
                                &args,
                                front_end,
                                absolute_ref,
                                gst,
                                &mut spare,
                                v3_collect,
                                stamping,
                            )
                        };
                        // A group whose reads of a stamped call's selects are not the recorded
                        // ones is emitted in full. So is one whose stamped run fails in another
                        // way: a fault that is the group's own fails its emission too. Such a group
                        // is named; under the full check it is refused.
                        let stamping =
                            v3_collect.is_some() && !ctx.learn && ctx.capture && stamp::infos().is_some();
                        let mut rec = match run(stamping, &mut gst) {
                            Err(e) if e == stamp::SELECTS => {
                                gst.stamp_fallback += 1;
                                run(false, &mut gst)?
                            }
                            Err(e) if stamping && !items::full_check() => {
                                // Nothing the failed run counted is this group's.
                                gst = Stats {
                                    stamp_fallback: 1,
                                    ..Stats::default()
                                };
                                let rec = run(false, &mut gst)?;
                                gst.misfits.push(Misfit {
                                    group: g,
                                    class: classes_of.get(i).copied().unwrap_or('?'),
                                    key: *blake3::hash(key.as_bytes()).as_bytes(),
                                    record: None,
                                    what: format!("its run with the pieces stamped fails: {e}"),
                                });
                                rec
                            }
                            r => r?,
                        };
                        // A second pass: the group is its emission above; what the first pass took
                        // for it by key alone is made again and compared, never used.
                        #[cfg(feature = "parallel")]
                        let mut misfit = None;
                        #[cfg(feature = "parallel")]
                        if matches!(ctx.kc, KcWalk::Emitted(..))
                            && v3_collect.is_some()
                            && stamp::infos().is_some()
                        {
                            let compared = super::super::levels::caught(|| {
                                let mut other = Stats::default();
                                // One that fails: the first pass emitted this group in full too, and
                                // named it.
                                run(true, &mut other).ok()?;
                                stamped_misfit(&other, &gst.v3_cut, &rec, &args, front_end)
                            });
                            unwound = compared.is_err();
                            misfit = compared.unwrap_or_else(|e| {
                                Some((None, format!("its run with the pieces stamped panics: {e}")))
                            });
                        }
                        // The full check (tests, gates, `DBV_CROSS=1`): the group emitted in full
                        // gives the stamped record and cut.
                        if let Some(whole) = gst.whole.take() {
                            let cut = gst.v3_cut.take();
                            let mut all = Stats::default();
                            let full = run(false, &mut all)?;
                            stamp::same_record(&whole, &full)
                                .and_then(|()| {
                                    (cut == all.v3_cut).then_some(()).ok_or("another cut".into())
                                })
                                .map_err(|e| {
                                    format!(
                                        "layout v3: group {g} stamped differs from its full \
                                         emission: {e}: refused"
                                    )
                                })?;
                            gst.v3_cut = cut;
                            gst.stamp_checked += 1;
                        }
                        #[cfg(feature = "parallel")]
                        if let KcWalk::Emitted(_, file) = ctx.kc {
                            let class = classes_of.get(i).copied().unwrap_or('?');
                            if matches!(class, 'K' | 'C') {
                                misfit = replay_misfit(
                                    (ctx.kc, file, key.as_str()),
                                    plan,
                                    &front,
                                    (g, class),
                                    &b,
                                    &mut kc_prologue,
                                    &rec,
                                    &args,
                                    front_end,
                                );
                            }
                            gst.misfits.extend(misfit.map(|(record, what)| Misfit {
                                group: g,
                                class,
                                key: *blake3::hash(key.as_bytes()).as_bytes(),
                                record,
                                what,
                            }));
                        }
                        if !ctx.learn {
                            gst.lanes = Some(std::mem::take(&mut rec.slots));
                            rec.label = 0;
                            let (rec, again) = one_record(&firsts, key, rec);
                            gst.shared = usize::from(again);
                            return Ok(GroupOut::Rec(rec, args, false, None));
                        }
                        let rec = Arc::new(rec);
                        if ctx.lean {
                            let mut norm = (*rec).clone();
                            // A K, C or E group's stored macro is its structure only (its literal
                            // lanes are dropped, `sched2_macros_out`; the verifier takes them from
                            // its own stripped run): two recordings agree on the structure.
                            if instance
                                || matches!(classes_of.get(i).copied(), Some('K' | 'C' | 'E'))
                            {
                                norm.slots.clear();
                            }
                            let label = rec.label;
                            recorded(ctx.memo, ctx.disk, key, norm, label, instance, &mut gst)?;
                            return Ok(GroupOut::Rec(rec, args, false, None));
                        }
                        let mut m = ctx.memo.lock().unwrap();
                        match m.remove(key) {
                            None => {
                                m.insert(key.clone(), MemoState::One(rec.clone()));
                                gst.recorded += 1;
                            }
                            Some(MemoState::One(first)) => match confirm(&first, &rec, instance) {
                                Ok(c) => {
                                    m.insert(key.clone(), MemoState::Confirmed(Arc::new(c)));
                                    gst.confirmed_now += 1;
                                }
                                Err(d) => {
                                    let pos = first
                                        .runs
                                        .iter()
                                        .zip(&rec.runs)
                                        .position(|(x, y)| x != y);
                                    gst.first_diff = Some(format!(
                                        "group {g} ({}): two recordings differ in {d}{} (labels {} {})",
                                        classes_of.get(i).copied().unwrap_or('?'),
                                        pos.map_or(String::new(), |p| format!(" at run {p}")),
                                        first.label,
                                        rec.label
                                    ));
                                    m.insert(key.clone(), MemoState::Inconsistent);
                                    gst.inconsistent += 1;
                                }
                            },
                            Some(MemoState::Inconsistent) | Some(MemoState::Seen(..)) => {
                                m.insert(key.clone(), MemoState::Inconsistent);
                                gst.inconsistent += 1;
                            }
                            #[cfg(test)]
                            Some(MemoState::Stored(d)) => {
                                m.insert(key.clone(), MemoState::Stored(d));
                            }
                            Some(MemoState::Confirmed(c)) => {
                                // A label-fixed record met another label: fit from the two.
                                let c = match confirm(&c, &rec, instance) {
                                    Ok(n) if c.label_fixed && c.label != rec.label => {
                                        gst.confirmed_now += 1;
                                        Arc::new(n)
                                    }
                                    _ => c,
                                };
                                m.insert(key.clone(), MemoState::Confirmed(c));
                            }
                        }
                        Ok(GroupOut::Rec(rec, args, false, None))
                    })();
                    // The next group is emitted on a builder as this worker first had it.
                    let r = if unwound {
                        hook::ON.with(|o| o.set(false));
                        begin().and_then(|begun| {
                            (b, front) = begun;
                            r
                        })
                    } else {
                        r
                    };
                    #[cfg(test)]
                    let r = r.and_then(|o| {
                        let fails = !gst.misfits.is_empty()
                            && FAIL_A_NAMED_GROUP.swap(false, Ordering::SeqCst);
                        (!fails).then_some(o).ok_or("failed by a test".into())
                    });
                    let ms = tg.elapsed().as_secs_f64() * 1e3 - gst.strip_total;
                    begun.leaves = r.as_ref().map_or(0, |GroupOut::Rec(rec, ..)| {
                        rec.leaves() + gst.calls.iter().map(stamp::CallPart::leaves).sum::<usize>()
                    });
                    results.lock().unwrap()[i] = Some((r, gst, ms));
                }
            });
        }
    });
    let mut results = results.into_inner().unwrap();
    // The groups are taken in order, so those a walk left for the next one are the last.
    drop(firsts);
    let mut keys = keys;
    if let Span::Groups { to: None, .. } = span {
        let n = results.iter().take_while(|r| r.is_some()).count();
        results.truncate(n);
        groups.truncate(n);
        keys.truncate(n);
    }
    // Given up: what these groups took is counted by the walk that follows. A group's own refusal goes
    // before, with what was taken.
    if taking.past_most() {
        results.retain(Option::is_some);
        if results.iter().flatten().all(|(r, ..)| r.is_ok()) {
            return Err(PAST_MOST.into());
        }
    }
    let results = groups_walked(results, st)?;
    st.groups += groups.len();
    st.keys.extend(keys.iter().cloned());
    st.groups_ms += t.elapsed().as_secs_f64() * 1e3;
    let classes = classes_of;
    // True bases.
    let (mut f, mut b3, mut b2) = match span {
        Span::Groups { at: Some(at), .. } | Span::Ends { at, .. } => at,
        _ => (front_end, front_b3, front_b2),
    };
    let mut bases = Vec::with_capacity(results.len());
    let mut outputs: Vec<(Ext, Ext)> = match span {
        Span::Ends { outputs, .. } => outputs
            .iter()
            .map(|&(n, d)| (Ext(Addr(n)), Ext(Addr(d))))
            .collect(),
        _ => Vec::new(),
    };
    for (i, (GroupOut::Rec(rec, _, hit, _), gst, ms)) in results.iter().enumerate() {
        bases.push((f, b3, b2));
        for &(n, d) in &rec.outputs {
            outputs.push((Ext(Addr(f + n)), Ext(Addr(f + d))));
        }
        f += rec.addrs;
        b3 += rec.b3;
        b2 += rec.b2;
        if *hit {
            st.hits += 1;
            st.leaves_replayed += rec.leaves();
        }
        st.recorded += gst.recorded;
        st.confirmed_now += gst.confirmed_now;
        st.inconsistent += gst.inconsistent;
        st.undeclared += gst.undeclared;
        st.leaves_emitted += gst.leaves_emitted;
        st.instrs_emitted += gst.instrs_emitted;
        st.new_digests += gst.new_digests;
        st.emit_ms += gst.emit_ms;
        st.post_ms += gst.post_ms;
        st.captured += gst.captured;
        st.capture_mismatch += gst.capture_mismatch;
        st.stream_mismatch += gst.stream_mismatch;
        st.kc_eligible += gst.kc_eligible;
        st.kc_ineligible += gst.kc_ineligible;
        st.kc_shadow_equal += gst.kc_shadow_equal;
        st.kc_shadow_uncovered += gst.kc_shadow_uncovered;
        st.kc_hits.extend(gst.kc_hits.iter().copied());
        st.shared += gst.shared;
        st.v3_calls += gst.v3_calls;
        st.stamp_fallback += gst.stamp_fallback;
        for (a, b) in [
            (&mut st.ran_missed, gst.ran_missed),
            (&mut st.ran_held, gst.ran_held),
        ] {
            a.0 += b.0;
            a.1 += b.1;
        }
        st.stamp_checked += gst.stamp_checked;
        st.group_strip.push(gst.strip_ms);
        st.segs.extend(gst.segs.iter().copied());
        for k in 0..5 {
            st.post_parts[k] += gst.post_parts[k];
        }
        if st.first_diff.is_none() {
            st.first_diff = gst.first_diff.clone();
        }
        st.group_ms
            .push((groups[i], classes.get(i).copied().unwrap_or('?'), *ms));
        let GroupOut::Rec(_, _, _, cap) = &results[i].0;
        st.group_how
            .push(match (*hit, cap.is_some(), gst.capture_mismatch > 0) {
                (true, true, _) => 2,
                (true, false, _) => 1,
                (false, _, true) => 3,
                _ => 0,
            });
    }
    if let Span::Groups { .. } = span {
        SHAPES.with(|s| s.set(None));
        return Ok(WalkParts {
            front: Flat::default(),
            groups: group_parts(results, bases),
            tail: Flat::default(),
            front_end,
            absolute,
            keys,
            end: (f, b3, b2),
            tail_reads: Vec::new(),
        });
    }
    // The tail, at its true addresses.
    let t = Instant::now();
    let mut bt = plan.closed_block_builder();
    let mut at = 0u32;
    let front_t = plan.s2_emit_front_of(of, &mut bt, &mut at)?;
    let _ = bt.seal();
    bt.resume_at(f, 0, &[])?;
    hook::ON.with(|o| o.set(true));
    hook::N.with(|n| n.set(0));
    hook::MARKS.with(|m| m.borrow_mut().clear());
    let r = plan.s2_emit_tail_of(of, &mut bt, &front_t, &outputs, 0);
    hook::ON.with(|o| o.set(false));
    r?;
    let tail_marks = hook::MARKS.with(|m| std::mem::take(&mut *m.borrow_mut()));
    let tail = bt.seal();
    let mut tail_instrs = tail.instrs;
    {
        let reads = &tail.reads;
        one_output_selects(&mut tail_instrs, |a| {
            a.0.checked_sub(f)
                .and_then(|k| reads.get(k as usize))
                .is_none_or(|&n| n == 0)
        });
    }
    // Guard: the tail reads no select output a group decided unread.
    for (i, (GroupOut::Rec(rec, _, _, _), _, _)) in results.iter().enumerate() {
        tail_reads_no_unread(tail.outside.iter().map(|x| x.0), i, bases[i].0, rec)?;
    }
    let tail_leaves = cut(&tail_instrs, &tail_marks)?;
    let (tp3, tp2) = b_prefix(&tail_instrs);
    let mut new = 0;
    let tail_per = bodies_of(
        ctx,
        &tail_instrs,
        &tail_leaves,
        &absolute,
        &tp3,
        &tp2,
        b3,
        b2,
        &mut new,
    )?;
    st.new_digests += new;
    st.tail_ms = t.elapsed().as_secs_f64() * 1e3;
    // The front: one-output selects with every later part's reads.
    let mut later: std::collections::HashSet<u64> = tail
        .outside
        .iter()
        .map(|x| x.0)
        .filter(|&a| a < front_end)
        .collect();
    for (GroupOut::Rec(rec, args, _, _), _, _) in &results {
        later.extend(front_reads_of(rec, args, front_end));
    }
    if let Span::Ends { reads, .. } = span {
        later.extend(reads);
    }
    let mut front_instrs = front_piece.instrs;
    {
        let reads = &front_piece.reads;
        one_output_selects(&mut front_instrs, |a| {
            reads.get(a.0 as usize).is_none_or(|&n| n == 0) && !later.contains(&a.0)
        });
    }
    let front_leaves = cut(&front_instrs, &front_marks)?;
    let mut new = 0;
    let front_per = bodies_of(
        ctx,
        &front_instrs,
        &front_leaves,
        &absolute,
        &fp3,
        &fp2,
        0,
        0,
        &mut new,
    )?;
    st.new_digests += new;
    SHAPES.with(|s| s.set(None));
    let _ = front0;
    Ok(WalkParts {
        front: front_per.0,
        groups: group_parts(results, bases),
        tail: tail_per.0,
        front_end,
        absolute,
        keys,
        end: (f, b3, b2),
        tail_reads: tail.outside.iter().map(|x| x.0).collect(),
    })
}

/// The groups' parts at their bases.
fn group_parts(results: Vec<(GroupOut, Stats, f64)>, bases: Vec<Bases>) -> Vec<GroupPart> {
    results
        .into_iter()
        .zip(bases)
        .map(
            |((GroupOut::Rec(rec, args, _, cap), gst, _), (f, b3, b2))| GroupPart {
                rec,
                args,
                cap,
                lanes: gst.lanes,
                f,
                b3,
                b2,
                cut: gst.v3_cut,
                calls: gst.calls,
                ports: gst
                    .ports
                    .into_iter()
                    .map(|x| stamp::port_addr(x, f))
                    .collect(),
            },
        )
        .collect()
}

/// The most leaves in the groups that a walk's threads have begun and not finished, by the estimates of
/// [`Taking`]: a group's emission takes several times its record.
const MOST_BEGUN: usize = 7_000_000;

/// A table's leaves in its group, about: a statement of 52,282 small tables has 2,850 a table. It only
/// paces the threads.
const LEAVES_A_TABLE: usize = 3_000;

/// Which group a walk's thread takes next: the next one in order, until the span's leaves are made
/// ([`Span`]), and never more than [`MOST_BEGUN`] at once.
struct Taking<'a> {
    span: Span<'a>,
    /// Each group's tables' leaves, about.
    sizes: Vec<usize>,
    at: Mutex<Taken>,
    finished: std::sync::Condvar,
}

/// The groups taken so far.
#[derive(Default)]
struct Taken {
    next: usize,
    /// The leaves of those finished, and the most of one.
    leaves: usize,
    largest: usize,
    /// Those begun and not finished, and their leaves, about.
    begun: usize,
    begun_leaves: usize,
}

/// A group taken ([`Taking::next`]); dropped, it is finished, its thread's panic included.
struct Begun<'t, 'a> {
    taking: &'t Taking<'a>,
    group: usize,
    about: usize,
    leaves: usize,
}

impl<'a> Taking<'a> {
    fn new(span: Span<'a>, sizes: Vec<usize>) -> Self {
        Self {
            span,
            sizes,
            at: Default::default(),
            finished: Default::default(),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Taken> {
        self.at
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// The next group; `None` when this walk has none left.
    fn next(&self) -> Option<Begun<'_, 'a>> {
        let mut at = self.lock();
        loop {
            let enough = match self.span {
                Span::Whole { most } => at.leaves > most,
                Span::Groups {
                    to: None, leaves, ..
                } => at.leaves.saturating_add(at.begun_leaves) >= leaves,
                _ => false,
            };
            let group = at.next;
            if enough || group >= self.sizes.len() {
                return None;
            }
            let about = self.sizes[group].max(at.largest);
            if at.begun == 0 || at.begun_leaves.saturating_add(about) <= MOST_BEGUN {
                at.next += 1;
                at.begun += 1;
                at.begun_leaves = at.begun_leaves.saturating_add(about);
                return Some(Begun {
                    taking: self,
                    group,
                    about,
                    leaves: 0,
                });
            }
            at = self
                .finished
                .wait(at)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }

    /// Whether the groups finished have more leaves than a whole walk may hold.
    fn past_most(&self) -> bool {
        matches!(self.span, Span::Whole { most } if self.lock().leaves > most)
    }
}

impl Drop for Begun<'_, '_> {
    fn drop(&mut self) {
        let mut at = self.taking.lock();
        at.begun -= 1;
        at.begun_leaves = at.begun_leaves.saturating_sub(self.about);
        at.leaves = at.leaves.saturating_add(self.leaves);
        at.largest = at.largest.max(self.leaves);
        drop(at);
        self.taking.finished.notify_all();
    }
}

/// Leaves of one template in program order as affine pieces: piece `p` is `count[p]` leaves,
/// word `w` of leaf `q` = `base[w] + q·stride[w]` EXACTLY in the integers (every word of every
/// leaf in `[0, 2^64)`, each stride an `i64`). A piece of one leaf has zero strides.
#[derive(Default)]
struct Pieces {
    body: Vec<u128>,
    count: Vec<u32>,
    /// Piece `p`'s words are `base[off[p]..off[p + 1]]` (its strides the same range of `stride`).
    off: Vec<u32>,
    base: Vec<u64>,
    stride: Vec<i64>,
}

impl Pieces {
    fn push(&mut self, body: u128, count: u32, base: &[u64], stride: &[i64]) {
        if self.off.is_empty() {
            self.off.push(0);
        }
        self.body.push(body);
        self.count.push(count);
        self.base.extend_from_slice(base);
        self.stride.extend_from_slice(stride);
        self.off.push(self.base.len() as u32);
    }

    fn len(&self) -> usize {
        self.body.len()
    }

    fn at(&self, p: usize) -> (u128, u32, &[u64], &[i64]) {
        let (lo, hi) = (self.off[p] as usize, self.off[p + 1] as usize);
        (
            self.body[p],
            self.count[p],
            &self.base[lo..hi],
            &self.stride[lo..hi],
        )
    }

    /// Every leaf of a flat part, one piece each.
    fn of_flat(f: &Flat) -> Self {
        let mut p = Pieces::default();
        let widest = (0..f.len()).map(|k| f.words_of(k).len()).max().unwrap_or(0);
        let zeros: Vec<i64> = vec![0; widest];
        for k in 0..f.len() {
            let w = f.words_of(k);
            p.push(f.bodies[k], 1, w, &zeros[..w.len()]);
        }
        p
    }
}

/// Run `run`'s words resolved at the group's true bases as one affine piece (`base`, `stride`),
/// when every recipe resolves affinely and exactly: `Own` / `B3` / `B2` / `Val` / `FrontEnd`
/// with their strides, `Carried` / `Answer` / `Aff` with stride 0. `false` (nothing pushed)
/// otherwise: a literal lane, a strided argument cell, or a word outside `[0, 2^64)`; the run's
/// leaves are then taken one by one ([`leaf_words`]).
fn resolve_run(
    run: &Run,
    g: &GroupPart,
    front_end: u64,
    base: &mut Vec<u64>,
    stride: &mut Vec<i64>,
) -> Result<bool, String> {
    base.clear();
    stride.clear();
    let last = i128::from(run.count.max(1) - 1);
    let arg = |v: &[u64], i: u32| -> Result<i128, String> {
        v.get(i as usize)
            .map(|&x| i128::from(x))
            .ok_or_else(|| format!("a record reads argument cell {i} of {}", v.len()))
    };
    for (r, &d) in run.base.iter().zip(&run.stride) {
        let d = i128::from(d);
        let (w0, dw) = match *r {
            Rc::Own(o) => (i128::from(g.f) + i128::from(o), d),
            Rc::B3(o) => (i128::from(g.b3) + i128::from(o), d),
            Rc::B2(o) => (i128::from(g.b2) + i128::from(o), d),
            Rc::Val(v) => (i128::from(v), d),
            Rc::FrontEnd(o) => (i128::from(front_end) - i128::from(o), -d),
            Rc::Carried(i) if d == 0 => (arg(&g.args.carried, i)?, 0),
            Rc::Answer(i) if d == 0 => (arg(&g.args.answers, i)?, 0),
            Rc::Aff(b, s) if d == 0 => (
                i128::from(canon(&(FE::from(b) + FE::from(s) * FE::from(g.args.label)))),
                0,
            ),
            _ => return Ok(false),
        };
        let wl = w0 + dw * last;
        let word = 0..=i128::from(u64::MAX);
        if !word.contains(&w0) || !word.contains(&wl) || i64::try_from(dw).is_err() {
            return Ok(false);
        }
        base.push(w0 as u64);
        stride.push(dw as i64);
    }
    Ok(true)
}

/// Leaf `q` of `run` at the group's true bases, pushed to `out` ([`expand`]'s rule, wrapping): a
/// `Slot` word takes the literal lane `slots[*cur]` and moves the cursor.
fn leaf_words(
    run: &Run,
    q: i64,
    g: &GroupPart,
    front_end: u64,
    slots: &[u64],
    cur: &mut usize,
    out: &mut Vec<u64>,
) -> Result<(), String> {
    for (r, &d) in run.base.iter().zip(&run.stride) {
        out.push(match rc_moved(r, d.wrapping_mul(q)) {
            Rc::Own(o) => g.f.wrapping_add(o),
            Rc::B3(o) => g.b3.wrapping_add(o),
            Rc::B2(o) => g.b2.wrapping_add(o),
            Rc::Carried(i) => *g
                .args
                .carried
                .get(i as usize)
                .ok_or("a record reads a carried cell past its arguments")?,
            Rc::Answer(i) => *g
                .args
                .answers
                .get(i as usize)
                .ok_or("a record reads an answer cell past its arguments")?,
            Rc::FrontEnd(o) => front_end.wrapping_sub(o),
            Rc::Val(v) => v,
            Rc::Aff(base, slope) => {
                canon(&(FE::from(base) + FE::from(slope) * FE::from(g.args.label)))
            }
            Rc::Slot(_) => {
                let v = *slots
                    .get(*cur)
                    .ok_or("a record takes more literal lanes than it holds")?;
                *cur += 1;
                v
            }
        });
    }
    Ok(())
}

/// One group's leaves as pieces: each run resolved at the group's true bases into one piece
/// ([`resolve_run`]), or, where it holds literal lanes or strided argument cells, leaf by leaf.
/// Returns the leaves taken one by one.
fn group_pieces(g: &GroupPart, front_end: u64, out: &mut Pieces) -> Result<usize, String> {
    if !g.calls.is_empty() {
        return Err("a group with stamped calls has no entries (layout v3 reads its items)".into());
    }
    let slots = g.slots();
    let mut cur = 0usize;
    let mut literal = 0usize;
    let (mut base, mut stride) = (Vec::new(), Vec::new());
    let mut zeros: Vec<i64> = Vec::new();
    for run in &g.rec.runs {
        if resolve_run(run, g, front_end, &mut base, &mut stride)? {
            out.push(run.body, run.count, &base, &stride);
            continue;
        }
        if zeros.len() < run.base.len() {
            zeros.resize(run.base.len(), 0);
        }
        for q in 0..run.count {
            base.clear();
            leaf_words(run, i64::from(q), g, front_end, slots, &mut cur, &mut base)?;
            out.push(run.body, 1, &base, &zeros[..base.len()]);
        }
        literal += run.count as usize;
    }
    // The literal lanes a slot-free run skips are none: the cursor is the slot words taken.
    let taken: usize = g
        .rec
        .runs
        .iter()
        .map(|r| r.count as usize * r.base.iter().filter(|x| matches!(x, Rc::Slot(_))).count())
        .sum();
    if cur != taken || taken != slots.len() {
        return Err(format!(
            "a group record takes {taken} literal lanes and holds {}",
            slots.len()
        ));
    }
    Ok(literal)
}

/// The maximal affine runs of a sequence of leaves fed as pieces: EXACTLY
/// [`super::affine_runs`]'s entries over the same leaves one by one (its greedy cut: a run's
/// stride is its first two leaves' difference, exact in `i64`; a leaf joins while it is the
/// run's next repeat, exact in the integers; a change of template ends a run), with no leaf
/// materialized: a piece joins a run whole when its stride is the run's.
#[derive(Default)]
struct Merger {
    out: Vec<Entry>,
    cur: Option<Open>,
    /// The next leaf's index in program order.
    seg: usize,
}

struct Open {
    body: u128,
    first_seg: usize,
    count: u64,
    base: Vec<u64>,
    /// Set once the run holds two leaves.
    stride: Option<Vec<i64>>,
}

impl Merger {
    fn close(&mut self) -> Result<(), String> {
        if let Some(c) = self.cur.take() {
            let count = u32::try_from(c.count).map_err(|_| "a run of 2^32 leaves")?;
            let stride = match c.stride {
                Some(s) if count > 1 => s,
                _ => vec![0; c.base.len()],
            };
            self.out.push(Entry {
                body: c.body,
                first_seg: c.first_seg,
                count,
                seg_stride: 1,
                base: c.base,
                stride,
            });
        }
        Ok(())
    }

    /// `count` leaves of `body`: leaf `j`'s word `w` = `base[w] + j·stride[w]` (an exact piece).
    fn push(&mut self, body: u128, count: u32, base: &[u64], stride: &[i64]) -> Result<(), String> {
        let n = base.len();
        let count = u64::from(count);
        let leaf = |j: u64, w: usize| -> u64 {
            (i128::from(base[w]) + i128::from(j) * i128::from(stride[w])) as u64
        };
        let mut j = 0u64;
        while j < count {
            let Some(c) = self.cur.as_mut() else {
                let rest = count - j - 1;
                self.cur = Some(Open {
                    body,
                    first_seg: self.seg,
                    count: 1 + rest,
                    base: (0..n).map(|w| leaf(j, w)).collect(),
                    stride: (rest > 0).then(|| stride.to_vec()),
                });
                self.seg += (1 + rest) as usize;
                break;
            };
            if c.body != body {
                self.close()?;
                continue;
            }
            if c.base.len() != n {
                return Err(format!(
                    "template {body:032x} has leaves of {} and {n} words",
                    c.base.len()
                ));
            }
            let fits = match &c.stride {
                None => {
                    let mut d = Vec::with_capacity(n);
                    for w in 0..n {
                        match i64::try_from(i128::from(leaf(j, w)) - i128::from(c.base[w])) {
                            Ok(x) => d.push(x),
                            Err(_) => break,
                        }
                    }
                    let ok = d.len() == n;
                    if ok {
                        c.stride = Some(d);
                    }
                    ok
                }
                Some(d) => {
                    let k = i128::from(c.count);
                    (0..n).all(|w| {
                        i128::from(leaf(j, w)) - i128::from(c.base[w]) == i128::from(d[w]) * k
                    })
                }
            };
            if !fits {
                self.close()?;
                continue;
            }
            c.count += 1;
            self.seg += 1;
            j += 1;
            if j < count {
                if c.stride.as_deref() == Some(stride) {
                    c.count += count - j;
                    self.seg += (count - j) as usize;
                    break;
                }
                self.close()?;
            }
        }
        Ok(())
    }

    fn finish(mut self) -> Result<(Vec<Entry>, usize), String> {
        self.close()?;
        Ok((self.out, self.seg))
    }
}

/// ★ The walk's level-1 schedule as entries, from the group records with no leaf expanded:
/// every run resolved at its group's true bases into a piece, literal lanes and strided
/// argument cells leaf by leaf, then a merge per part (the front, each group, the tail: page
/// order version 2 cuts the runs at every unit edge) that gives EXACTLY [`super::affine_runs`]'s
/// entries over each part's expanded leaves ([`Merger`]). Returns (entries, leaves, leaves taken
/// one by one).
fn entries_of_parts(
    parts: &WalkParts,
    workers: usize,
) -> Result<(Vec<Entry>, usize, usize), String> {
    let next = AtomicUsize::new(0);
    let made: Mutex<Vec<Option<Result<(Pieces, usize), String>>>> =
        Mutex::new((0..parts.groups.len()).map(|_| None).collect());
    std::thread::scope(|sc| {
        for _ in 0..workers.min(parts.groups.len()).max(1) {
            sc.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::SeqCst);
                    if i >= parts.groups.len() {
                        break;
                    }
                    let mut p = Pieces::default();
                    let r = group_pieces(&parts.groups[i], parts.front_end, &mut p).map(|n| (p, n));
                    made.lock().unwrap()[i] = Some(r);
                }
            });
        }
    });
    let mut all: Vec<Pieces> = Vec::with_capacity(parts.groups.len() + 2);
    all.push(Pieces::of_flat(&parts.front));
    let mut literal = 0usize;
    for r in made.into_inner().unwrap() {
        let (p, n) = r.unwrap_or_else(|| Err("a group without pieces".into()))?;
        literal += n;
        all.push(p);
    }
    all.push(Pieces::of_flat(&parts.tail));
    // Every piece in program order, and the leaves before it.
    let n: usize = all.iter().map(Pieces::len).sum();
    let mut at: Vec<(u32, u32)> = Vec::with_capacity(n);
    let mut leaf_before: Vec<usize> = Vec::with_capacity(n);
    let mut leaves = 0usize;
    // Every part's first piece: a merge never crosses it (version 2's unit edges).
    let mut part_cuts: Vec<usize> = Vec::with_capacity(all.len());
    for (pi, p) in all.iter().enumerate() {
        part_cuts.push(at.len());
        for k in 0..p.len() {
            at.push((pi as u32, k as u32));
            leaf_before.push(leaves);
            leaves += p.count[k] as usize;
        }
    }
    let body = |x: usize| all[at[x].0 as usize].body[at[x].1 as usize];
    // Merged in parallel chunks cut where the template changes: a run never crosses a change of
    // template, so the chunks give the entries of one pass ([`super::affine_runs`]'s cut).
    let chunks = 4 * workers.max(1);
    let mut cuts: Vec<usize> = vec![0];
    for c in 1..chunks {
        let mut c = (c * n / chunks).max(*cuts.last().unwrap());
        while c > 0 && c < n && body(c) == body(c - 1) {
            c += 1;
        }
        if c < n && c > *cuts.last().unwrap() {
            cuts.push(c);
        }
    }
    cuts.push(n);
    cuts.extend(part_cuts);
    cuts.sort_unstable();
    cuts.dedup();
    let merged: Vec<Result<Vec<Entry>, String>> = cuts
        .par_windows(2)
        .map(|w| {
            let mut m = Merger {
                seg: leaf_before.get(w[0]).copied().unwrap_or(leaves),
                ..Default::default()
            };
            for &(pi, k) in &at[w[0]..w[1]] {
                let (b, c, base, stride) = all[pi as usize].at(k as usize);
                m.push(b, c, base, stride)?;
            }
            m.finish().map(|(e, _)| e)
        })
        .collect();
    let mut entries =
        Vec::with_capacity(merged.iter().map(|m| m.as_ref().map_or(0, Vec::len)).sum());
    for m in merged {
        entries.extend(m?);
    }
    Ok((entries, leaves, literal))
}

/// A report: per group class (the plan's frame class of each group; the front and the tail apart)
/// the groups, their leaves, their records' runs, the entries that start in them and the groups'
/// thread ms (this program's groups: the last ones of `st.group_ms`).
fn class_line(parts: &WalkParts, entries: &[Entry], st: &Stats) -> String {
    let n = parts.groups.len();
    let gm = &st.group_ms[st.group_ms.len().saturating_sub(n)..];
    // (groups, leaves, runs, entries, ms) by class, in first-seen order.
    let mut by: Vec<(String, [f64; 5])> = Vec::new();
    let mut add = |k: String, v: [f64; 5]| match by.iter_mut().find(|x| x.0 == k) {
        Some(x) => (0..5).for_each(|i| x.1[i] += v[i]),
        None => by.push((k, v)),
    };
    // Leaf starts of the parts: front, each group, tail.
    let mut starts = vec![0usize];
    let mut at = parts.front.len();
    let mut keys = vec!["front".to_string()];
    add("front".into(), [0.0, at as f64, 0.0, 0.0, st.front_ms]);
    for (i, g) in parts.groups.iter().enumerate() {
        starts.push(at);
        let c = gm.get(i).map_or('?', |x| x.1).to_string();
        let ms = gm.get(i).map_or(0.0, |x| x.2);
        let l = g.leaves();
        add(c.clone(), [1.0, l as f64, g.rec.runs.len() as f64, 0.0, ms]);
        keys.push(c);
        at += l;
    }
    starts.push(at);
    keys.push("tail".into());
    add(
        "tail".into(),
        [0.0, parts.tail.len() as f64, 0.0, 0.0, st.tail_ms],
    );
    for e in entries {
        let p = starts.partition_point(|&s| s <= e.first_seg) - 1;
        add(keys[p].clone(), [0.0, 0.0, 0.0, 1.0, 0.0]);
    }
    let tot: [f64; 5] = by.iter().fold([0.0; 5], |mut t, x| {
        (0..5).for_each(|i| t[i] += x.1[i]);
        t
    });
    let pct = |x: f64, t: f64| 100.0 * x / t.max(1.0);
    by.iter()
        .map(|(k, v)| {
            format!(
                "{k}: {} groups, leaves {} ({:.1} %), runs {}, entries {} ({:.1} %), {:.0} ms ({:.1} %)",
                v[0],
                v[1],
                pct(v[1], tot[1]),
                v[2],
                v[3],
                pct(v[3], tot[3]),
                v[4],
                pct(v[4], tot[4])
            )
        })
        .collect::<Vec<_>>()
        .join(" | ")
}

/// The walk's level-1 schedule of one program as entries ([`entries_of_parts`]).
pub(crate) struct EntryWalk {
    pub(crate) entries: Vec<Entry>,
    pub(crate) leaves: usize,
    /// Template ids neither the release ROM holds nor this walk may take from its own derivation
    /// ([`local_bodies`]), distinct, in id order.
    pub(crate) missing: Vec<u128>,
    /// The files' bodies with the ones this walk emitted that neither holds ([`local_bodies`]); `None`
    /// when they hold every one.
    pub(crate) local: Option<(RomMap, FactsMap)>,
    /// The units of page order version 2: each group's leaves (the non-empty ones).
    pub(crate) units: Vec<(usize, usize)>,
    /// The units as records at their interfaces ([`units::v2_of`]), when asked and no template
    /// is missing.
    pub(crate) v2: Option<units::V2>,
}

/// ★ The templates `lacking` in the shared ROM that this walk emitted: what neither file holds is taken
/// from the walk. `rom` and `facts` are the shared ROM's bodies with those of the program's own file.
///
/// The walk derived a body for each template it emitted ([`derive_leaf`]): one that a file holds was
/// compared with it in full, and one that no file holds is that derived body itself, which is what a
/// file's copy stands for. So a block whose leaves have a form no file met is verified like any other.
/// An id that a macro record or a piece template NAMES was not emitted there: it is never taken from the
/// walk nor from the program's own file, whatever else derived it. It stays missing, and refused.
///
/// The ROM and the facts with the bodies taken (`None`: none was needed), and the ids still missing.
/// The release gate counts the bodies taken and fails on one: a release's ROM is to hold them all.
fn local_bodies(
    held: &Rom,
    parts: &WalkParts,
    lacking: Vec<u128>,
    (rom, facts): (&RomMap, &FactsMap),
) -> (Option<(RomMap, FactsMap)>, Vec<u128>) {
    if lacking.is_empty() {
        return (None, lacking);
    }
    let mut named: IdMap<u128, ()> = IdMap::default();
    for g in &parts.groups {
        if g.cap.is_some() {
            named.extend(g.rec.runs.iter().map(|r| (r.body, ())));
        }
        for c in &g.calls {
            named.extend(c.info.rec.runs.iter().map(|r| (r.body, ())));
        }
    }
    let held = held.lock().unwrap();
    let mut with: Option<(RomMap, FactsMap)> = None;
    let mut missing = Vec::new();
    for h in lacking {
        if named.contains_key(&h) {
            missing.push(h);
        } else if !rom.contains_key(&h) {
            let Some(Some(body)) = held.get(&h) else {
                missing.push(h);
                continue;
            };
            let (rom, facts) = with.get_or_insert_with(|| (rom.clone(), facts.clone()));
            facts.insert(h, super::verify::Facts::of(body));
            rom.insert(h, Arc::clone(body));
        }
    }
    (with, missing)
}

/// The units of page order version 2 of a walk: each group's leaves, the non-empty ones.
fn units_of_parts(parts: &WalkParts) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(parts.groups.len());
    let mut at = parts.front.len();
    for g in &parts.groups {
        let l = g.leaves();
        if l > 0 {
            out.push((at, at + l));
        }
        at += l;
    }
    out
}

/// ★ The full-emission walk of the full check: every group's body run, with nothing of the release
/// but its ROM and its shape table. No macro record, no K / C replay, no stamped piece call and no
/// closed item. The first five counters of [`nothing_taken`] are the walk's own. The last is the
/// process's: it shows that no record was closed for the first time meanwhile, not that none closed
/// earlier was read; the walk never calls the closed library ([`kcclose::closed_lib`]).
fn full_emission(
    ctx: &Ctx<'_>,
    plan: &WhirBlockPlan,
    of: PartsOf,
    workers: usize,
) -> Result<(WalkParts, String), String> {
    let closed = || kcclose::closed_lib().map(|l| l.map_or(0, |l| l.made().records));
    let _alone = kcclose::full_walk_alone();
    let before = closed()?;
    let mut st = Stats::default();
    let parts = walk_emitting_all(ctx, KcWalk::Off, plan, of, workers, &mut st, Span::ALL)?;
    let calls = parts.groups.iter().map(|g| g.calls.len()).sum();
    let taken = nothing_taken(&st, calls, closed()? - before)?;
    Ok((parts, taken))
}

/// `span` of a verifier's walk, in one pass or in batches: a verify's second pass emits every group of it
/// ([`walk_emitting_all`]).
fn walk_of_pass(
    ctx: &Ctx<'_>,
    plan: &WhirBlockPlan,
    of: PartsOf,
    workers: usize,
    st: &mut Stats,
    span: Span<'_>,
) -> Result<WalkParts, String> {
    match ctx.kc {
        #[cfg(feature = "parallel")]
        KcWalk::Emitted(..) => walk_emitting_all(ctx, ctx.kc, plan, of, workers, st, span),
        _ => walk_parts(ctx, plan, of, workers, st, span),
    }
}

/// ★ The walk with every group's body run: of [`full_emission`] (`kc` off), and of a verify's second
/// pass ([`KcWalk::Emitted`], which adds a comparison that only reports). It is refused if it took a
/// macro record, a replay or a stamped piece call. The release gives it its ROM, which every emitted
/// leaf's own derivation is compared with, its shape table and its pieces' cuts.
fn walk_emitting_all(
    ctx: &Ctx<'_>,
    kc: KcWalk,
    plan: &WhirBlockPlan,
    of: PartsOf,
    workers: usize,
    st: &mut Stats,
    span: Span<'_>,
) -> Result<WalkParts, String> {
    let memo: Memo = Mutex::new(HashMap::new());
    let full = Ctx {
        memo: &memo,
        disk: Disk::None,
        capture: false,
        kc,
        ..*ctx
    };
    let parts = walk_parts(&full, plan, of, workers, st, span)?;
    let calls = parts.groups.iter().map(|g| g.calls.len()).sum();
    nothing_taken(st, calls, 0)?;
    Ok(parts)
}

/// A group for which the pinned bundle's K / C record or its stamped piece templates are not what the group
/// emits. Found by a second pass, which uses the emission, or by the first pass itself where it can tell
/// ([`kc_taken`], a stamped run that fails); the group's own run is used then too.
#[derive(Clone, Debug)]
pub(crate) struct Misfit {
    group: usize,
    class: char,
    /// The digest of the group's macro key.
    key: [u8; 32],
    /// The key digest of the K / C record, or of the piece template that differs, when one is named.
    record: Option<[u8; 32]>,
    what: String,
}

impl std::fmt::Display for Misfit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let hex = |d: &[u8; 32]| super::super::kc_bundle::hex(d)[..16].to_string();
        write!(
            f,
            "group {} (class {}, macro key {}, {} key {}): {}",
            self.group,
            self.class,
            hex(&self.key),
            if matches!(self.class, 'K' | 'C') {
                "record"
            } else {
                "piece template"
            },
            self.record.as_ref().map_or("not named".into(), hex),
            self.what
        )
    }
}

/// Where what a first pass took for a group (`taken`, its literal lanes `slots`) is not the group's
/// emission `own`: the first leaf that differs, if one does, and what differs. Both are read at the same
/// bases. What the release gate compares is compared here ([`stamp::same_record`]): the leaves with their
/// literal words, the addresses and hash rows, the bus outputs, the selects left unread and the front's
/// cells read, which decide the front's one-output selects.
#[cfg(any(test, feature = "parallel"))]
fn emission_difference(
    taken: &GroupRec,
    slots: &[u64],
    own: &GroupRec,
    args: &Args,
    front_end: u64,
) -> Option<(Option<usize>, String)> {
    // Lanes short of the record's literal words cannot be expanded.
    if slots.len() != taken.slot_words() {
        let (n, m) = (slots.len(), taken.slot_words());
        return Some((None, format!("{n} literal lanes for {m} literal words")));
    }
    let (mut x, mut y) = (Flat::default(), Flat::default());
    // The same runs over the same lanes are the same leaves; other runs can be too.
    if taken.runs != own.runs || slots != own.slots {
        expand(taken, front_end, 0, 0, args, front_end, slots, &mut x);
        expand(own, front_end, 0, 0, args, front_end, &own.slots, &mut y);
    }
    let n = x.len().min(y.len());
    if let Some(k) = (0..n).find(|&k| x.bodies[k] != y.bodies[k] || x.words_of(k) != y.words_of(k))
    {
        let (a, b) = (x.words_of(k), y.words_of(k));
        let what = match a.iter().zip(b).position(|(a, b)| a != b) {
            _ if x.bodies[k] != y.bodies[k] => {
                format!(
                    "template {:032x}, emitted {:032x}",
                    x.bodies[k], y.bodies[k]
                )
            }
            Some(w) => format!("word {w} is {}, emitted {}", a[w], b[w]),
            None => format!("{} words, emitted {}", a.len(), b.len()),
        };
        return Some((Some(k), format!("leaf {k} of {}: {what}", y.len())));
    }
    if x.len() != y.len() {
        return Some((None, format!("{} leaves, emitted {}", x.len(), y.len())));
    }
    let sizes = |r: &GroupRec| (r.addrs, r.b3, r.b2);
    if sizes(taken) != sizes(own) {
        let (a, b) = (sizes(taken), sizes(own));
        return Some((
            None,
            format!("addresses and hash rows {a:?}, emitted {b:?}"),
        ));
    }
    if taken.outputs != own.outputs {
        return Some((None, "other bus outputs".into()));
    }
    stamp::other_reads(taken, own).map(|what| (None, format!("other {what}")))
}

/// [`Misfit`]'s record and text for K / C group `g` of class `class`, emitted as `own`: `None` when the
/// first pass did not take its record (it named one that does not fit its macro itself), or the replay is
/// the emission. An error of the replay, or a panic, is reported as a difference, never as a refusal; the
/// builder is only read. `prologue`: the builder's, once made.
#[cfg(feature = "parallel")]
#[allow(clippy::too_many_arguments)]
fn replay_misfit(
    (kc, file, key): (KcWalk, &MacroFile, &str),
    plan: &WhirBlockPlan,
    front: &super::super::whir_block::LeafFront,
    (g, class): (usize, char),
    b: &LfmBuilder,
    prologue: &mut Option<[u8; 32]>,
    own: &GroupRec,
    args: &Args,
    front_end: u64,
) -> Option<(Option<[u8; 32]>, String)> {
    let mut replayed = || -> Result<Option<_>, String> {
        let facts = plan.kc_facts(front, g, b, Some(class))?;
        if super::super::kc_shape::kc_admit(&facts).is_err() {
            return Ok(None);
        }
        let Some(rec) = file.get(key).transpose()? else {
            return Ok(None);
        };
        let made = match *prologue {
            Some(p) => p,
            None => prologue_digest_of(&b.closed_prologue().ok_or("an open pool")?),
        };
        *prologue = Some(made);
        let r = kc_replay(kc, plan, front, g, b, &made)?;
        Ok(match kc_taken(r, &rec, false) {
            KcTaken::Record(d, lanes) => Some((d, rec, lanes)),
            KcTaken::Capture(_) | KcTaken::Held(_) => None,
        })
    };
    super::super::levels::caught(|| match replayed() {
        Err(e) => Some((None, e)),
        Ok(None) => None,
        Ok(Some((d, rec, lanes))) => {
            emission_difference(&rec, &lanes, own, args, front_end).map(|(_, what)| (Some(d), what))
        }
    })
    .unwrap_or_else(|e| Some((None, format!("the replay of its record panics: {e}"))))
}

/// Whether a K / C group whose bundle record is `kr` and whose lanes from it are `lanes` takes them over
/// its release macro `rec`: the two records state one structure.
#[cfg(feature = "parallel")]
fn replays(kr: &super::super::kc_bundle::KcRecord, lanes: &[u64], rec: &GroupRec) -> bool {
    kr.stream == rec.stream
        && kr.addrs == rec.addrs
        && kr.outputs == rec.outputs
        && lanes.len() == rec.slot_words()
}

/// [`Misfit`]'s record and text for an F / W / P group emitted as `own` with cut `cut`: `stamped` is its
/// run with every held piece stamped. The template named is the call's that holds the first leaf that
/// differs, or the last one before it.
#[cfg(feature = "parallel")]
fn stamped_misfit(
    stamped: &Stats,
    cut: &Option<(usize, Vec<items::V3Call>)>,
    own: &GroupRec,
    args: &Args,
    front_end: u64,
) -> Option<(Option<[u8; 32]>, String)> {
    // No stamped call: nothing by key alone.
    let whole = stamped.whole.as_ref()?;
    let (leaf, what) = emission_difference(whole, &whole.slots, own, args, front_end)
        .or_else(|| (stamped.v3_cut != *cut).then(|| (None, "another cut".into())))?;
    let of = leaf.and_then(|k| stamped.calls.iter().rev().find(|c| c.starts_by(k)));
    Some((of.map(stamp::CallPart::template), what))
}

/// One group's walk: its result, its counts and its ms.
type Walked<T> = (Result<T, String>, Stats, f64);

/// The walked groups in their order, or the first one's error. What each took by key alone and the misfits
/// it named are added to `st` in either case, a failed group's own too: the refusal is announced with them
/// ([`super::verify`]'s `ByKey`).
fn groups_walked<T>(
    results: Vec<Option<Walked<T>>>,
    st: &mut Stats,
) -> Result<Vec<(T, Stats, f64)>, String> {
    for (_, gst, _) in results.iter().flatten() {
        st.kc_replayed += gst.kc_replayed;
        st.stamped += gst.stamped;
        st.stamped_leaves += gst.stamped_leaves;
        st.misfits.extend(gst.misfits.iter().cloned());
    }
    results
        .into_iter()
        .map(|r| {
            let (out, gst, ms) = r.ok_or("a group without a result")?;
            Ok((out?, gst, ms))
        })
        .collect()
}

/// Refuses a walk that took anything from the release: `calls` stamped calls in its groups, `closed`
/// macro records the process closed for the first time while it ran. The counters, named.
fn nothing_taken(st: &Stats, calls: usize, closed: usize) -> Result<String, String> {
    let taken = [
        ("macro records", st.hits),
        ("captured groups", st.captured),
        ("K / C replays", st.kc_replayed),
        ("stamped piece calls", st.stamped.max(st.stamped_leaves)),
        ("stamped calls", calls),
        ("records first closed meanwhile", closed),
    ];
    if let Some((what, n)) = taken.iter().find(|t| t.1 != 0) {
        return Err(format!(
            "design B verify: the walk with every group emitted took {n} {what}: refused"
        ));
    }
    Ok(taken.map(|(what, n)| format!("{n} {what}")).join(", "))
}

/// The leaves of two walks, part for part: every body, word offset and word. Their count.
fn same_leaves(a: &[Flat], b: &[Flat]) -> Result<usize, String> {
    if a.len() != b.len() {
        return Err(format!("{} parts against {}", a.len(), b.len()));
    }
    let mut n = 0usize;
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        if x.bodies != y.bodies || x.off != y.off || x.words != y.words {
            let at = (0..x.len().min(y.len()))
                .find(|&k| x.bodies[k] != y.bodies[k] || x.words_of(k) != y.words_of(k))
                .unwrap_or(x.len().min(y.len()));
            return Err(format!(
                "part {i}, leaf {at} of {} against {}",
                x.len(),
                y.len()
            ));
        }
        n += x.len();
    }
    Ok(n)
}

/// ★ [`schedule_plan`] for a verifier: the walk's entries with no leaf expanded. Under the full
/// check ([`items::full_check`]: tests, gates, `DBV_CROSS=1`) its leaves are held to the
/// full-emission walk's ([`full_emission`]). Refused with [`PAST_MOST`] when the groups have more
/// than `most` leaves.
#[allow(clippy::too_many_arguments)]
pub(crate) fn schedule_entries(
    ctx: &Ctx<'_>,
    plan: &WhirBlockPlan,
    of: PartsOf,
    release: &std::collections::HashSet<u128>,
    workers: usize,
    st: &mut Stats,
    units_with: Option<(&RomMap, &FactsMap, &units::PrepCache)>,
    most: usize,
) -> Result<EntryWalk, String> {
    let t_all = Instant::now();
    let parts = walk_of_pass(ctx, plan, of, workers, st, Span::Whole { most })?;
    // Under the units (page order v2 evaluated from the records) the entries are not on the
    // schedule's path: the shape takes its rows from the units, the premises make the entries
    // beside the upper levels ([`units::V2::walk_entries`]).
    let t = Instant::now();
    let (entries, leaves, literal) = if units_with.is_none() {
        entries_of_parts(&parts, workers)?
    } else {
        (Vec::new(), units::leaves_of(&parts), 0)
    };
    st.entries_ms += t.elapsed().as_secs_f64() * 1e3;
    st.literal_leaves += literal;
    st.leaves += leaves;
    st.entries += entries.len();
    let line = class_line(&parts, &entries, st);
    st.class_lines.push(line);
    let t = Instant::now();
    let mut distinct: IdMap<u128, ()> = IdMap::default();
    if entries.is_empty() {
        units::bodies_of(&parts, |h| {
            distinct.insert(h, ());
        });
    }
    for e in &entries {
        distinct.insert(e.body, ());
    }
    let mut missing: Vec<u128> = distinct
        .into_keys()
        .filter(|b| !release.contains(b))
        .collect();
    missing.sort_unstable();
    st.flat_ms += t.elapsed().as_secs_f64() * 1e3;
    super::super::kc_bundle::gate_walk(|w| {
        w.misfits[0] += st.capture_mismatch;
        w.misfits[1] += st.stream_mismatch;
    });
    // With the release macros: also against the walk with every group emitted.
    if ctx.capture && items::full_check() {
        let (fparts, taken) = full_emission(ctx, plan, of, workers)?;
        let mine = expand_parts(&parts, workers, &mut Stats::default());
        let full = expand_parts(&fparts, workers, &mut Stats::default());
        let r = same_leaves(&mine, &full);
        eprintln!(
            "DBV FULL WALK: {} groups emitted in full (it took {taken}) against the walk ({} groups \
             captured by the release macros, {} piece calls stamped): {}",
            fparts.groups.len(),
            st.captured,
            st.stamped,
            match &r {
                Ok(n) => format!("{n} leaves EQUAL"),
                Err(e) => format!("DIFFER ({e})"),
            }
        );
        r.map_err(|e| {
            format!("design B verify: the walk's leaves differ from its full emission's: {e}")
        })?;
        super::super::kc_bundle::gate_walk(|w| {
            for c in parts.groups.iter().flat_map(|g| &g.calls) {
                *w.stamped.entry(c.info.digest).or_default() += 1;
            }
        });
    }
    let units = units_of_parts(&parts);
    let t = Instant::now();
    let (local, missing) = match units_with {
        Some((rom, facts, _)) => local_bodies(ctx.rom, &parts, missing, (rom, facts)),
        None => (None, missing),
    };
    if let (Some((with, _)), Some((held, ..))) = (&local, units_with) {
        super::super::kc_bundle::gate_walk(|w| {
            w.local
                .extend(with.keys().filter(|h| !held.contains_key(h)).copied());
        });
    }
    let v2 = match units_with {
        Some((rom, facts, cache)) if missing.is_empty() => {
            let (rom, facts) = local.as_ref().map_or((rom, facts), |(r, f)| (r, f));
            let paged = super::L1_ORDER_VERSION != 3;
            let mut v = units::v2_of(&parts, rom, facts, cache, paged)?;
            v.parts = Some(parts);
            Some(v)
        }
        _ => {
            std::thread::spawn(move || drop(parts));
            None
        }
    };
    st.units_ms += t.elapsed().as_secs_f64() * 1e3;
    st.total_ms = t_all.elapsed().as_secs_f64() * 1e3;
    Ok(EntryWalk {
        entries,
        leaves,
        missing,
        local,
        units,
        v2,
    })
}

/// The class of a stored macro's key ([`WhirBlockPlan::s2_group_key`]) by its table families: `K`
/// (KECCAK_RND and LOCAL_BYTES tables only), `C` (CPU tables only) or `E` (ECDAS tables only);
/// `None` otherwise.
fn macro_key_class(key: &str) -> Option<char> {
    let fams: Vec<&str> = key
        .split('|')
        .next()
        .unwrap_or("")
        .split(';')
        .filter(|t| !t.is_empty())
        .map(|t| t.split('/').next().unwrap_or(""))
        .collect();
    if fams.is_empty() {
        None
    } else if fams.iter().all(|f| *f == "CPU") {
        Some('C')
    } else if fams
        .iter()
        .all(|f| matches!(*f, "KECCAK_RND" | "LOCAL_BYTES"))
    {
        Some('K')
    } else if fams.iter().all(|f| *f == "ECDAS") {
        Some('E')
    } else {
        None
    }
}

/// The magic of a release macro file ([`macros_bytes`], [`MacroFile`]).
const MACROS_MAGIC: &[u8; 8] = b"DBMAC006";

/// The width in bytes of the suite's macro digests (the header's and each record's). A file
/// states its width (the byte after the magic); a file of another width is refused by name.
pub(crate) const MACRO_DIGEST: usize = 32;

/// A macro digest of the suite.
pub(crate) type MacroDigest = [u8; MACRO_DIGEST];

/// The bytes before a macro file's header: the magic, the digest width, the header's digest and
/// the header's length.
const MACROS_TOP: usize = 8 + 1 + MACRO_DIGEST + 8;

/// What a macro digest is of: each part hashes in its own domain.
#[derive(Clone, Copy)]
enum MacroPart {
    Header,
    Record,
}

/// The suite's digest of `pieces` (concatenated) as `part`: the one place a macro file's hash is
/// chosen (BLAKE3 in its derive-key mode, a context per part).
fn macro_hash(part: MacroPart, pieces: &[&[u8]]) -> MacroDigest {
    let mut h = blake3::Hasher::new_derive_key(match part {
        MacroPart::Header => "lambda-vm DBMAC006 header",
        MacroPart::Record => "lambda-vm DBMAC006 record",
    });
    for p in pieces {
        h.update(p);
    }
    *h.finalize().as_bytes()
}

/// A header's digest: of the magic, the digest width, the header's length and the header.
fn macro_header_digest(head: &[u8]) -> MacroDigest {
    let hl = (head.len() as u64).to_le_bytes();
    macro_hash(
        MacroPart::Header,
        &[MACROS_MAGIC, &[MACRO_DIGEST as u8], &hl, head],
    )
}

/// A macro file of records already encoded ([`record4_bytes`]), in the order given: a program
/// package's empty one, and the tests' files.
#[cfg(any(test, feature = "designb-v3"))]
pub(crate) fn macros_file_of(recs: &[(&str, Vec<u8>)]) -> Vec<u8> {
    let mut head = Vec::new();
    head.extend_from_slice(&(recs.len() as u64).to_le_bytes());
    for (k, b) in recs {
        head.extend_from_slice(&(k.len() as u64).to_le_bytes());
        head.extend_from_slice(k.as_bytes());
        head.extend_from_slice(&(b.len() as u64).to_le_bytes());
        head.extend_from_slice(&macro_hash(MacroPart::Record, &[b]));
    }
    macros_file(&head, recs.iter().map(|(_, b)| b.as_slice()))
}

/// A macro file of a header and its records, the header's digest computed here.
#[cfg(any(test, feature = "designb-v3"))]
fn macros_file<'a>(head: &[u8], recs: impl Iterator<Item = &'a [u8]>) -> Vec<u8> {
    let mut v = MACROS_MAGIC.to_vec();
    v.push(MACRO_DIGEST as u8);
    v.extend_from_slice(&macro_header_digest(head));
    v.extend_from_slice(&(head.len() as u64).to_le_bytes());
    v.extend_from_slice(head);
    recs.for_each(|b| v.extend_from_slice(b));
    v
}

/// Reads one record [`record4_bytes`] wrote. Refuses a truncated record, bytes after it, a LEB128
/// word over 64 bits, an unknown recipe tag, a carried or answer number over 32 bits, a body
/// number past the record's bodies, a run count over 32 bits, a flag that is not 0 or 1, and an
/// odd number of output words.
fn record4_of(d: &[u8]) -> Result<GroupRec, String> {
    struct Cur<'d> {
        d: &'d [u8],
        at: usize,
    }
    impl Cur<'_> {
        fn take(&mut self, n: usize) -> Result<&[u8], String> {
            let s = self
                .at
                .checked_add(n)
                .and_then(|e| self.d.get(self.at..e))
                .ok_or("a truncated memo record")?;
            self.at += n;
            Ok(s)
        }
        fn var(&mut self) -> Result<u64, String> {
            let mut x = 0u64;
            for i in 0..10 {
                let b = self.take(1)?[0];
                if i == 9 && b > 1 {
                    return Err("a memo record word over 64 bits".into());
                }
                x |= ((b & 0x7f) as u64) << (7 * i);
                if b < 0x80 {
                    // The writer ([`put_var`]) never ends a number on a zero byte past its first.
                    if i > 0 && b == 0 {
                        return Err("an overlong number in a memo record".into());
                    }
                    return Ok(x);
                }
            }
            Err("a memo record word over 64 bits".into())
        }
        fn len(&mut self) -> Result<usize, String> {
            let n = self.var()?;
            // Every element takes at least one byte: a count past the bytes left is truncated.
            if n > (self.d.len() - self.at) as u64 {
                return Err("a truncated memo record".into());
            }
            Ok(n as usize)
        }
        fn zig(&mut self) -> Result<i64, String> {
            let u = self.var()?;
            Ok((u >> 1) as i64 ^ -((u & 1) as i64))
        }
        fn u32(&mut self) -> Result<u32, String> {
            u32::try_from(self.var()?).map_err(|_| "a memo record number over 32 bits".into())
        }
        fn flag(&mut self) -> Result<bool, String> {
            match self.take(1)?[0] {
                0 => Ok(false),
                1 => Ok(true),
                _ => Err("a memo record flag that is not 0 or 1".into()),
            }
        }
        fn rc(&mut self) -> Result<Rc, String> {
            let t = self.take(1)?[0];
            let a = self.var()?;
            let small = |a: u64| u32::try_from(a).map_err(|_| "a memo recipe over 32 bits");
            Ok(match t {
                0 => Rc::Own(a),
                1 => Rc::B3(a),
                2 => Rc::B2(a),
                3 => Rc::Carried(small(a)?),
                4 => Rc::Answer(small(a)?),
                5 => Rc::FrontEnd(a),
                6 => Rc::Val(a),
                7 => Rc::Aff(a, self.var()?),
                8 => Rc::Slot(a),
                _ => return Err("a memo recipe tag".into()),
            })
        }
        fn vars(&mut self) -> Result<Vec<u64>, String> {
            let n = self.len()?;
            (0..n).map(|_| self.var()).collect()
        }
    }
    let mut c = Cur { d, at: 0 };
    let nb = c.len()?;
    let bodies = (0..nb)
        .map(|_| Ok(u128::from_le_bytes(c.take(16)?.try_into().unwrap())))
        .collect::<Result<Vec<u128>, String>>()?;
    let nr = c.len()?;
    let mut runs = Vec::with_capacity(nr);
    for _ in 0..nr {
        let body = *usize::try_from(c.var()?)
            .ok()
            .and_then(|i| bodies.get(i))
            .ok_or("a memo record body number")?;
        let count = c.u32()?;
        let n = c.len()?;
        let strided = c.flag()?;
        let base = (0..n).map(|_| c.rc()).collect::<Result<Vec<_>, _>>()?;
        let stride = if strided {
            (0..n).map(|_| c.zig()).collect::<Result<Vec<_>, _>>()?
        } else {
            vec![0; n]
        };
        runs.push(Run {
            body,
            count,
            base,
            stride,
        });
    }
    let slots = c.vars()?;
    let (addrs, b3, b2) = (c.var()?, c.var()?, c.var()?);
    let flat = c.vars()?;
    if flat.len() % 2 != 0 {
        return Err("a memo record's outputs are not pairs".into());
    }
    let outputs: Vec<(u64, u64)> = flat.chunks(2).map(|p| (p[0], p[1])).collect();
    let nu = c.len()?;
    let mut prev = 0u64;
    let mut unread = Vec::with_capacity(nu);
    for _ in 0..nu {
        prev = prev.wrapping_add(c.zig()? as u64);
        unread.push(prev);
    }
    let nf = c.len()?;
    let front_reads = (0..nf).map(|_| c.rc()).collect::<Result<Vec<_>, _>>()?;
    let label = c.var()?;
    let label_fixed = c.flag()?;
    let stream: [u8; 32] = c.take(32)?.try_into().unwrap();
    if c.at != d.len() {
        return Err("bytes after a memo record".into());
    }
    Ok(GroupRec {
        runs,
        slots,
        addrs,
        b3,
        b2,
        outputs,
        unread,
        front_reads,
        label,
        label_fixed,
        stream,
    })
}

/// Where a [`MacroFile`]'s bytes are read from.
enum MacroSrc {
    /// The whole file, in memory: a package that is being made.
    #[cfg(any(test, feature = "designb-v3"))]
    Bytes(Vec<u8>),
    /// The file, through the handle opened at its first read: a file replaced by a rename never
    /// reaches a running verifier, and one overwritten in place is caught by each record's
    /// digest. On unix a read is a positioned read (no lock, no shared cursor); elsewhere a seek
    /// and a read under a lock.
    File(MacroFd),
}

#[cfg(unix)]
type MacroFd = std::fs::File;
#[cfg(not(unix))]
type MacroFd = Mutex<std::fs::File>;

impl MacroSrc {
    /// `n` bytes at `at`, or why not (the system's error, or the end of the bytes).
    fn read(&self, at: u64, n: usize) -> Result<Vec<u8>, String> {
        let mut b = vec![0u8; n];
        match self {
            #[cfg(any(test, feature = "designb-v3"))]
            MacroSrc::Bytes(d) => {
                let s = usize::try_from(at)
                    .ok()
                    .and_then(|s| d.get(s..s.checked_add(n)?))
                    .ok_or("past the end of the file")?;
                b.copy_from_slice(s);
            }
            #[cfg(unix)]
            MacroSrc::File(f) => {
                use std::os::unix::fs::FileExt as _;
                f.read_exact_at(&mut b, at).map_err(|e| e.to_string())?;
            }
            #[cfg(not(unix))]
            MacroSrc::File(f) => {
                use std::io::{Read as _, Seek as _};
                let mut f = f.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                f.seek(std::io::SeekFrom::Start(at))
                    .and_then(|_| f.read_exact(&mut b))
                    .map_err(|e| e.to_string())?;
            }
        }
        Ok(b)
    }
}

/// A release macro file read up to the end of its header, the header checked against the digest
/// the file states and nothing parsed: a verifier compares [`Self::digest`] with its key's pin
/// before [`MacroFile::of_top`] parses the header.
pub(crate) struct MacroTop {
    /// The header's digest ([`macro_header_digest`]) of the bytes read, the one the file states.
    pub(crate) digest: MacroDigest,
    head: Vec<u8>,
    len: usize,
    src: MacroSrc,
}

impl MacroTop {
    /// The top of a macro file held in memory ([`Self::read`]).
    #[cfg(any(test, feature = "designb-v3"))]
    pub(crate) fn of_bytes(bytes: Vec<u8>) -> Result<Self, String> {
        let len = bytes.len();
        Self::read(MacroSrc::Bytes(bytes), len)
    }

    /// The top of the macro file at `path` ([`Self::read`]); its records stay on disk.
    pub(crate) fn of_path(path: &std::path::Path) -> Result<Self, String> {
        let f = std::fs::File::open(path).map_err(|e| e.to_string())?;
        let len = usize::try_from(f.metadata().map_err(|e| e.to_string())?.len())
            .map_err(|_| "a macro file too large for this platform")?;
        #[cfg(not(unix))]
        let f = Mutex::new(f);
        Self::read(MacroSrc::File(f), len)
    }

    /// ★ A `DBMAC006` file (little endian) starts with the magic, the width of its digests (one
    /// byte, the suite's [`MACRO_DIGEST`]), the header's digest ([`macro_header_digest`]) and the
    /// header's length; then the header ([`MacroFile::of_top`]) and the records. Reads the header
    /// and checks it against the stated digest. Refuses a `DBMAC003`, `DBMAC004` or `DBMAC005` file by name, a file of
    /// another digest width by name, a truncated top or header, a header digest that differs and
    /// a read the system refuses (its error named).
    fn read(src: MacroSrc, len: usize) -> Result<Self, String> {
        let top = src
            .read(0, MACROS_TOP.min(len))
            .map_err(|e| format!("reading its first bytes: {e}"))?;
        for old in ["DBMAC003", "DBMAC004", "DBMAC005"] {
            if top.starts_with(old.as_bytes()) {
                return Err(format!("a {old} file: this verifier reads DBMAC006 only"));
            }
        }
        if top.len() < 9 || &top[..8] != MACROS_MAGIC {
            return Err("not a DBMAC006 file".into());
        }
        if top[8] as usize != MACRO_DIGEST {
            return Err(format!(
                "a DBMAC006 file of {}-byte digests: this verifier's suite takes {MACRO_DIGEST}",
                top[8]
            ));
        }
        if top.len() < MACROS_TOP {
            return Err("truncated at byte 9".into());
        }
        let want: MacroDigest = top[9..9 + MACRO_DIGEST].try_into().expect("a digest");
        let hl = u64::from_le_bytes(top[MACROS_TOP - 8..].try_into().expect("8 bytes"));
        let hl = usize::try_from(hl)
            .ok()
            .filter(|&n| n <= len - MACROS_TOP)
            .ok_or_else(|| format!("truncated at byte {}", MACROS_TOP - 8))?;
        let head = src
            .read(MACROS_TOP as u64, hl)
            .map_err(|e| format!("reading its header: {e}"))?;
        let digest = macro_header_digest(&head);
        if digest != want {
            return Err("the macro digest differs from its header".into());
        }
        Ok(Self {
            digest,
            head,
            len,
            src,
        })
    }
}

/// A release macro file (`DBMAC006`). [`MacroTop`] reads and checks its header against the
/// header's digest (the digest a verifier key pins); [`Self::of_top`] parses it and indexes every
/// key. A record is read, checked against its digest in the header, decoded and checked the first
/// time it is asked for ([`Self::get`]), and kept: a verify reads, hashes and decodes only the few
/// records its block asks for.
pub(crate) struct MacroFile {
    src: MacroSrc,
    recs: HashMap<String, MacroAt>,
    /// The digest of the file's header ([`macro_header_digest`]), as checked against the file:
    /// the digest a verifier key pins.
    pub(crate) digest: MacroDigest,
}

/// One record of a [`MacroFile`]: its number, its bytes' place in the file, its digest, and the
/// record once decoded.
struct MacroAt {
    no: usize,
    at: std::ops::Range<u64>,
    digest: MacroDigest,
    rec: std::sync::OnceLock<Result<Arc<GroupRec>, String>>,
}

impl MacroFile {
    /// ★ Parses a top's header: the record count, then per record its key (length, bytes), its
    /// record's length and the record's digest; the records ([`record4_bytes`]) follow the header
    /// in its order, back to back. Refuses a key that is not a K, C or E group's
    /// ([`macro_key_class`]), a key twice, a truncated header or file, bytes after the header's
    /// last entry or after the last record and a length this platform's word cannot hold. What a
    /// record holds is checked by [`Self::get`].
    pub(crate) fn of_top(top: MacroTop) -> Result<Self, String> {
        let (d, len) = (top.head.as_slice(), top.len);
        let mut at = 0usize;
        let mut take = |n: usize| -> Result<std::ops::Range<usize>, String> {
            let end = at
                .checked_add(n)
                .filter(|&e| e <= d.len())
                .ok_or_else(|| format!("truncated at byte {}", MACROS_TOP + at))?;
            Ok(std::mem::replace(&mut at, end)..end)
        };
        let u64_ =
            |r: std::ops::Range<usize>| u64::from_le_bytes(d[r].try_into().expect("8 bytes"));
        let n = u64_(take(8)?);
        let mut recs = HashMap::with_capacity(n.min(1 << 16) as usize);
        let mut pos = (MACROS_TOP + d.len()) as u64;
        for no in 0..n {
            let kl = usize::try_from(u64_(take(8)?))
                .map_err(|_| format!("macro {no}: a key length over this platform's word"))?;
            let key = std::str::from_utf8(&d[take(kl)?])
                .map_err(|_| format!("macro {no}: a key that is not UTF-8"))?
                .to_string();
            let rl = u64_(take(8)?);
            let digest: MacroDigest = d[take(MACRO_DIGEST)?].try_into().expect("a digest");
            let end = pos
                .checked_add(rl)
                .filter(|&e| e <= len as u64)
                .ok_or_else(|| format!("macro {no}: truncated at byte {pos}"))?;
            let at = std::mem::replace(&mut pos, end)..end;
            if macro_key_class(&key).is_none() {
                return Err(format!("macro {no}: not a K, C or E group's key"));
            }
            let no = no as usize;
            let rec = Default::default();
            if recs
                .insert(
                    key,
                    MacroAt {
                        no,
                        at,
                        digest,
                        rec,
                    },
                )
                .is_some()
            {
                return Err(format!("macro {no}: a key twice"));
            }
        }
        if at != d.len() {
            return Err(format!("{} header bytes past the last macro", d.len() - at));
        }
        if pos != len as u64 {
            return Err(format!("{} bytes past the last macro", len as u64 - pos));
        }
        Ok(Self {
            src: top.src,
            recs,
            digest: top.digest,
        })
    }

    /// The keys of its records.
    pub(crate) fn keys(&self) -> impl Iterator<Item = &str> {
        self.recs.keys().map(String::as_str)
    }

    /// The templates the file's records name.
    #[cfg(all(test, feature = "designb-v3"))]
    pub(crate) fn named_templates(&self) -> Result<std::collections::HashSet<u128>, String> {
        let mut out = std::collections::HashSet::new();
        for key in self.keys() {
            let rec = self.get(key).ok_or("a key of the file")??;
            out.extend(rec.runs.iter().map(|r| r.body));
        }
        Ok(out)
    }

    /// How many records the file holds.
    pub(crate) fn len(&self) -> usize {
        self.recs.len()
    }

    /// Refuses a file with a record that is not its digest's in the header.
    #[cfg_attr(not(feature = "designb-v3"), allow(dead_code))]
    pub(crate) fn check_records(&self) -> Result<(), String> {
        for m in self.recs.values() {
            let bytes = self.record_bytes_at(&m.at)?;
            if macro_hash(MacroPart::Record, &[&bytes]) != m.digest {
                return Err(format!(
                    "macro {} differs from its digest in the header",
                    m.no
                ));
            }
        }
        Ok(())
    }

    /// A record's bytes, as the file holds them.
    fn record_bytes_at(&self, at: &std::ops::Range<u64>) -> Result<Vec<u8>, String> {
        let n =
            usize::try_from(at.end - at.start).map_err(|_| "a length over this platform's word")?;
        self.src
            .read(at.start, n)
            .map_err(|e| format!("reading it: {e}"))
    }

    /// ★ `key`'s record, read, checked against its digest in the header, decoded and checked the
    /// first time it is asked for; `None` when the file holds none. Every word of a macro is
    /// derived per block: its recipes resolve at the group's own bases and arguments, and its
    /// literal lanes come from the group's own stripped emission. So it refuses a record whose
    /// bytes differ from its digest, a record holding a fitted word (`Rc::Aff`, in a run or a
    /// front read) or stored literal lanes, a record without its structural stream digest (a
    /// block's stripped run takes a macro only when its own stream has that digest:
    /// [`capture_fits`]) and a malformed record.
    pub(crate) fn get(&self, key: &str) -> Option<Result<Arc<GroupRec>, String>> {
        let m = self.recs.get(key)?;
        let named = |e: String| format!("macro {}: {e}", m.no);
        if let Some(r) = m.rec.get() {
            return Some(r.clone());
        }
        // A read that fails is not kept: the next use reads again. What the bytes read are (their
        // digest, their decode) is kept.
        let bytes = match self.record_bytes_at(&m.at) {
            Ok(b) => b,
            Err(e) => return Some(Err(named(e))),
        };
        let checked = || {
            if macro_hash(MacroPart::Record, &[&bytes]) != m.digest {
                return Err("the record differs from its digest in the header".to_string());
            }
            let rec = record4_of(&bytes)?;
            let fitted = |r: &Rc| matches!(r, Rc::Aff(..));
            if rec.runs.iter().any(|r| r.base.iter().any(fitted))
                || rec.front_reads.iter().any(fitted)
            {
                return Err("a fitted word (Aff)".to_string());
            }
            if !rec.slots.is_empty() {
                return Err("stored literal lanes".into());
            }
            if rec.stream == [0; 32] {
                return Err("no structural stream digest".into());
            }
            Ok(Arc::new(rec))
        };
        Some(m.rec.get_or_init(|| checked().map_err(named)).clone())
    }
}

/// Where the memo's records live besides memory.
#[derive(Clone, Copy, Default)]
pub(crate) enum Disk<'a> {
    #[default]
    None,
    /// The release sweep: confirmed records are appended here, only a marker kept.
    #[cfg(test)]
    Write(&'a MemoStore),
    /// The release memo, frozen: a key it holds is read on first use.
    #[cfg(test)]
    Read(&'a MemoIndex),
    /// The release macro file: a record is decoded and checked on first use.
    Macros(&'a MacroFile),
}

#[cfg(test)]
#[path = "sched2_testkit.rs"]
mod testkit;
#[cfg(test)]
pub(crate) use testkit::*;

#[cfg(all(test, feature = "designb-v3"))]
pub(crate) use tests::macros_of;

#[cfg(test)]
mod tests {

    /// Segment census: one line's worth per distinct segment (count, instructions summed).
    #[allow(clippy::type_complexity)]
    pub(crate) fn seg_agg(
        segs: &[(char, u8, &'static str, u128, u32)],
    ) -> Vec<((char, u8, &'static str, u128), (u64, u64))> {
        let mut m: HashMap<(char, u8, &'static str, u128), (u64, u64)> = HashMap::new();
        for &(c, d, l, h, n) in segs {
            let e = m.entry((c, d, l, h)).or_default();
            e.0 += 1;
            e.1 += n as u64;
        }
        let mut v: Vec<_> = m.into_iter().collect();
        v.sort_by_key(|x| (x.0.1, x.0.3));
        v
    }

    /// Segment census (change L step 2, measurement only): a recorded group's stream cut at
    /// scope marks of depth 1, 2 and 3 under the group's scope (each child's whole span, and the
    /// gaps between children) and at the record's leaf cut (depth 9). Each segment is named by
    /// a segment-relative stream digest: own offsets from its lowest written address, every other
    /// outside read (front cell or an earlier segment's) an import by first-seen index with the
    /// adjacency bit, release constants by address, hint indices from the segment's first per
    /// arena, deeper scope marks at their relative positions; label and gap flag in front.
    pub(crate) fn seg_census(
        class: char,
        instrs: &[Instr],
        marks: &[(usize, &'static str, bool)],
        absolute: &Arc<[bool]>,
    ) -> Vec<(char, u8, &'static str, u128, u32)> {
        let mut out = Vec::new();
        let digest = |lo: usize,
                      hi: usize,
                      inner: &[(usize, &'static str, bool)],
                      label: &'static str,
                      gap: bool|
         -> u128 {
            let mut seg: Vec<Instr> = instrs[lo..hi].to_vec();
            let mut w = Vec::new();
            let mut first = u64::MAX;
            let mut last = 0u64;
            let mut bases: HashMap<u64, u32> = HashMap::new();
            for ins in seg.iter_mut() {
                w.clear();
                ins.writes_into(&mut w);
                for a in &w {
                    first = first.min(a.0);
                    last = last.max(a.0);
                }
                if let Instr::Hint { arena, index, .. } = ins {
                    let base = *bases.entry(*arena as u64).or_insert(*index);
                    *index -= base;
                }
            }
            let addrs = if first == u64::MAX {
                0
            } else {
                last + 1 - first
            };
            let rel: Vec<(usize, &'static str, bool)> =
                inner.iter().map(|&(p, l, e)| (p - lo, l, e)).collect();
            let mut d = hook::StreamDigest::new(first, 0, 0, &[], &[], absolute.clone());
            d.imports = Some(HashMap::new());
            let body = d.of_emission(&seg, &rel, addrs, &[]);
            let mut h = blake3::Hasher::new();
            h.update(b"DBSEGCENSUS");
            h.update(label.as_bytes());
            h.update(&[gap as u8]);
            h.update(&body);
            u128::from_le_bytes(h.finalize().as_bytes()[..16].try_into().unwrap())
        };
        for depth in [1usize, 2, 3] {
            let mut stack: Vec<&'static str> = Vec::new();
            let mut start = 0usize;
            let mut label = "top";
            let mut gap = true;
            let mut inner: Vec<(usize, &'static str, bool)> = Vec::new();
            for &(pos, l, enter) in marks {
                let k = if enter {
                    stack.len()
                } else {
                    stack.len().saturating_sub(1)
                };
                if k <= depth {
                    if pos > start {
                        let h = digest(start, pos, &inner, label, gap);
                        out.push((class, depth as u8, label, h, (pos - start) as u32));
                    }
                    inner.clear();
                    start = pos;
                } else {
                    inner.push((pos, l, enter));
                }
                if enter {
                    stack.push(l);
                } else {
                    stack.pop();
                }
                if k <= depth {
                    label = stack.last().copied().unwrap_or("top");
                    gap = !enter;
                }
            }
            if instrs.len() > start {
                let h = digest(start, instrs.len(), &inner, label, gap);
                out.push((class, depth as u8, label, h, (instrs.len() - start) as u32));
            }
        }
        if let Ok(raw) = cut_raw(instrs.len(), marks) {
            for (lo, hi, label, gap) in raw {
                let h = digest(lo, hi, &[], label, gap);
                out.push((class, 9, label, h, (hi - lo) as u32));
            }
        }
        out
    }
    use super::*;

    /// ★ A template that neither file holds is taken from the walk's own bodies when a group the walk
    /// emitted has it and no record names it, under the empty ROM and any other alike; else it stays
    /// missing, and the proof is refused. The program's own file serves emitted templates alone.
    #[test]
    fn only_an_emitted_template_is_taken_from_the_walk() {
        let body = |n: u64| {
            let mut b = super::super::Body {
                rows: [0; NUM_CHIPS],
                width: [0; NUM_CHIPS],
                cst: Default::default(),
                word: Default::default(),
                n_words: 3,
                val0: 3,
                n_instrs: 1,
                label: "leaf",
                nz: Default::default(),
            };
            (b.rows[0], b.width[0]) = (1, 1);
            b.cst[0].push(crate::tables::types::FE::from(n));
            b.word[0].push(super::super::NONE);
            Some(Arc::new(b))
        };
        let held: Rom = Mutex::new([(0xa, body(1)), (0xb, body(2)), (0xc, body(3))].into());
        let group = |captured: bool| GroupPart {
            rec: Arc::new(kcclose::test_rec(1)),
            args: Args {
                label: 0,
                carried: Vec::new(),
                answers: Vec::new(),
                hinted_end: 0,
            },
            cap: captured.then(Vec::new),
            lanes: None,
            f: 1,
            b3: 0,
            b2: 0,
            cut: None,
            calls: Vec::new(),
            ports: Vec::new(),
        };
        let parts = |groups: Vec<GroupPart>| WalkParts {
            front: Flat::default(),
            groups,
            tail: Flat::default(),
            front_end: 1,
            end: (0, 0, 0),
            tail_reads: Vec::new(),
            absolute: Arc::from(Vec::new()),
            keys: Vec::new(),
        };
        let (rom, facts) = (RomMap::default(), FactsMap::default());
        let ids = || vec![0xa, 0xb, 0xc];
        let take = |held: &Rom, p: &WalkParts| {
            let (local, missing) = local_bodies(held, p, ids(), (&rom, &facts));
            let (r, f) = local.unwrap_or_default();
            assert_eq!(r.len(), f.len());
            (r.len(), missing)
        };
        assert_eq!(take(&held, &parts(vec![group(false)])), (3, vec![]));
        assert_eq!(take(&held, &parts(vec![group(true)])), (0, ids()));
        // The same templates emitted beside: the record's stay refused.
        let both = parts(vec![group(false), group(true)]);
        assert_eq!(take(&held, &both), (0, ids()));
        // One this walk never derived.
        held.lock().unwrap().remove(&0xb);
        assert_eq!(take(&held, &parts(vec![group(false)])), (2, vec![0xb]));
        let (none, missing) = local_bodies(&held, &both, Vec::new(), (&rom, &facts));
        assert!(
            none.is_none() && missing.is_empty(),
            "a full ROM is read as before"
        );
        // What a walk takes under a ROM that holds bodies, and what stays missing.
        held.lock().unwrap().insert(0xb, body(2));
        let under = |rom: &[u128], captured: bool, lacking: Vec<u128>| {
            let rom: RomMap = rom.iter().map(|h| (*h, body(1).unwrap())).collect();
            let facts: FactsMap = rom
                .iter()
                .map(|(h, b)| (*h, super::super::verify::Facts::of(b)))
                .collect();
            let parts = parts(vec![group(false), group(captured)]);
            let (with, missing) = local_bodies(&held, &parts, lacking, (&rom, &facts));
            let mut taken: Vec<u128> = with.map_or_else(Vec::new, |(r, f)| {
                assert!(rom.keys().all(|h| r.contains_key(h) && f.contains_key(h)));
                assert_eq!(r.len(), f.len());
                r.keys().filter(|h| !rom.contains_key(h)).copied().collect()
            });
            taken.sort_unstable();
            (taken, missing)
        };
        // A ROM of one: the emitted templates it lacks are taken; a record's are refused.
        assert_eq!(under(&[0xa], false, vec![0xc]), (vec![0xc], vec![]));
        assert_eq!(
            under(&[0xa], false, vec![0xb, 0xc]),
            (vec![0xb, 0xc], vec![])
        );
        assert_eq!(under(&[0xa], true, vec![0xc]), (vec![], vec![0xc]));
        // A template the walk never derived is refused under it too.
        assert_eq!(under(&[0xa], false, vec![0xc, 0xd]), (vec![0xc], vec![0xd]));
        // The program's own (`rom` holds it, and it counts as lacking in the shared one): it stands for
        // the emitted template, never for one that a record names.
        assert_eq!(under(&[0xa, 0xc], false, vec![0xc]), (vec![], vec![]));
        assert_eq!(under(&[0xa, 0xc], true, vec![0xc]), (vec![], vec![0xc]));
        assert_eq!(
            under(&[0xa, 0xc], false, vec![0xb, 0xc]),
            (vec![0xb], vec![])
        );
    }

    /// ★ The release memo holds a key's record when it was recorded twice or more and all agree, whatever
    /// the order: one that differs drops it, also after two that agreed.
    #[test]
    fn a_memo_record_needs_all_its_recordings_to_agree() {
        let path = std::env::temp_dir().join(format!("memo-rule-{}", std::process::id()));
        let path = path.to_str().unwrap();
        let store = MemoStore::create(path, None).expect("the memo file");
        let memo: Memo = Mutex::new(HashMap::new());
        let mut gst = Stats::default();
        let cases: [(&str, &[u32], bool); 7] = [
            ("one", &[1], false),
            ("two", &[1, 1], true),
            ("three", &[1, 1, 1], true),
            ("last differs", &[1, 1, 2], false),
            ("second differs", &[1, 2, 1], false),
            ("first differs", &[2, 1, 1], false),
            ("agree again after", &[1, 1, 2, 1, 1], false),
        ];
        for (key, recordings, _) in &cases {
            for (n, reps) in recordings.iter().enumerate() {
                let (rec, disk) = (kcclose::test_rec(*reps), Disk::Write(&store));
                recorded(&memo, disk, key, rec, n as u64, false, &mut gst).expect("recorded");
            }
        }
        let held = cases.iter().filter(|c| c.2).count();
        assert_eq!(store.finish().unwrap().0, held);
        assert_eq!(store.counted().0, held);
        let back = MemoIndex::open(path).expect("the index");
        for (key, _, written) in &cases {
            assert_eq!(back.has(key), *written, "{key}");
        }
        let read = back.read("two").expect("held").expect("reads");
        assert_eq!(read.runs, kcclose::test_rec(1).runs);
        for end in ["", ".idx"] {
            std::fs::remove_file(format!("{path}{end}")).unwrap();
        }
    }

    /// The one-pass cut equals the tree's on random scope nests: empty scopes, scopes holding
    /// only empty scopes, runs before, between and after children, the root's own run.
    #[test]
    fn cut_raw_streams_as_the_tree() {
        let labels = ["a", "b", "c", "d"];
        let mut seed = 0x1234_5678_9abc_def0_u64;
        let mut next = |m: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % m
        };
        for _ in 0..3000 {
            let mut marks = Vec::new();
            let mut pos = 0usize;
            let mut depth = 0usize;
            let steps = next(40) as usize;
            for _ in 0..steps {
                match next(4) {
                    0 => pos += next(3) as usize,
                    1 if depth < 5 => {
                        marks.push((pos, labels[next(4) as usize], true));
                        depth += 1;
                    }
                    _ if depth > 0 => {
                        marks.push((pos, "x", false));
                        depth -= 1;
                    }
                    _ => pos += 1,
                }
            }
            while depth > 0 {
                pos += next(2) as usize;
                marks.push((pos, "x", false));
                depth -= 1;
            }
            let n = pos + next(3) as usize;
            assert_eq!(
                cut_raw(n, &marks),
                cut_raw_tree(n, &marks),
                "marks {marks:?} n {n}"
            );
        }
        assert!(cut_raw(1, &[(0, "a", false)]).is_err());
        assert!(cut_raw(1, &[(0, "a", true)]).is_err());
    }

    /// A small record for the macro file's tests.
    fn macro_rec() -> GroupRec {
        GroupRec {
            runs: vec![Run {
                body: 7,
                count: 3,
                base: vec![
                    Rc::Own(4),
                    Rc::B3(0),
                    Rc::B2(0),
                    Rc::Carried(1),
                    Rc::Slot(0),
                ],
                stride: vec![2, 1, 0, 0, 0],
            }],
            slots: Vec::new(),
            addrs: 12,
            b3: 3,
            b2: 0,
            outputs: vec![(9, 10)],
            unread: vec![11],
            front_reads: vec![Rc::Carried(1), Rc::FrontEnd(3)],
            label: 5,
            label_fixed: false,
            stream: [7; 32],
        }
    }

    const C_KEY: &str = "CPU/(42, 21)/None;CPU/(42, 21)/None;|Lx|T1|A4";
    const K_KEY: &str = "KECCAK_RND/(1480, 16)/None;LOCAL_BYTES/(7, 16)/None;|Ly|T1";
    const E_KEY: &str = "ECDAS/(611, 18)/None;ECDAS/(611, 18)/None;|Lz|T1";

    /// The macro file reads back what it holds, and refuses each malformed or non-derived form
    /// (change L: every word of a macro is derived per block, nothing fitted or stored).
    #[test]
    fn macro_file_round_trip_and_refusals() {
        let rec = macro_rec();
        let good = macros_bytes(&[
            (C_KEY.into(), rec.clone()),
            (K_KEY.into(), rec.clone()),
            (E_KEY.into(), rec.clone()),
        ]);
        let m = parse_macros(&good).expect("a good file");
        assert_eq!(m.recs.len(), 3);
        assert_eq!(*m.recs[C_KEY], rec);
        assert_eq!(*m.recs[K_KEY], rec);
        assert_eq!(*m.recs[E_KEY], rec);
        let refused = |d: &[u8]| parse_macros(d).err().expect("refused");
        // A fitted word in a run, then in a front read.
        let mut aff = rec.clone();
        aff.runs[0].base[3] = Rc::Aff(1, 2);
        assert!(refused(&macros_bytes(&[(C_KEY.into(), aff)])).contains("fitted"));
        let mut aff = rec.clone();
        aff.front_reads[0] = Rc::Aff(1, 2);
        assert!(refused(&macros_bytes(&[(C_KEY.into(), aff)])).contains("fitted"));
        // Stored literal lanes.
        let mut lit = rec.clone();
        lit.slots = vec![1, 2, 3];
        assert!(refused(&macros_bytes(&[(K_KEY.into(), lit)])).contains("literal lanes"));
        // No structural stream digest.
        let mut nos = rec.clone();
        nos.stream = [0; 32];
        assert!(refused(&macros_bytes(&[(K_KEY.into(), nos.clone())])).contains("stream digest"));
        // A key of another class (a page group, a mixed group).
        for k in [
            "PAGE_W/(8, 12)/Some(3);|L",
            "CPU/(42, 21)/None;KECCAK_RND/(1480, 16)/None;|L",
            "|L",
        ] {
            assert!(refused(&macros_bytes(&[(k.into(), rec.clone())])).contains("K, C or E"));
        }
        // A key twice.
        let twice = macros_bytes(&[(C_KEY.into(), rec.clone()), (C_KEY.into(), rec.clone())]);
        assert!(refused(&twice).contains("twice"));
        // The header digest, a header byte, the header's length, the magic (bound to the header's
        // digest too), the digest width, the older format, a truncated file, bytes after the last
        // record or the header's last entry.
        let differs = "the macro digest differs from its header";
        let mut d = good.clone();
        d[9] ^= 1;
        assert!(refused(&d).contains(differs));
        let mut d = good.clone();
        d[MACROS_TOP + 8 + 8] ^= 1;
        assert!(refused(&d).contains(differs));
        let mut d = good.clone();
        d[MACROS_TOP - 8] ^= 1;
        assert!(refused(&d).contains(differs));
        let mut d = good.clone();
        d[8] = 40;
        assert!(refused(&d).contains("a DBMAC006 file of 40-byte digests"));
        // The header's digest is of its own domain: the same bytes hashed as a record (or with
        // plain BLAKE3) are not it.
        let hl = u64::from_le_bytes(good[MACROS_TOP - 8..MACROS_TOP].try_into().unwrap()) as usize;
        let head = &good[MACROS_TOP..MACROS_TOP + hl];
        let header = macro_header_digest(head);
        assert_eq!(good[9..9 + MACRO_DIGEST], header);
        assert_ne!(macro_hash(MacroPart::Record, &[head]), header);
        assert_ne!(*blake3::hash(head).as_bytes(), header);
        let mut d = good.clone();
        d[0] = b'X';
        assert!(refused(&d).contains("not a DBMAC006 file"));
        let mut d = good.clone();
        for old in ["DBMAC003", "DBMAC004", "DBMAC005"] {
            d[..8].copy_from_slice(old.as_bytes());
            assert!(refused(&d).contains(&format!("a {old} file")));
        }
        assert!(refused(&good[..good.len() - 3]).contains("truncated"));
        let mut long = good.clone();
        long.push(0);
        assert!(refused(&long).contains("past the last"));
        let mut long_head = head.to_vec();
        long_head.push(0);
        let d = macros_file(&long_head, std::iter::once(&good[MACROS_TOP + hl..]));
        assert!(refused(&d).contains("header bytes past"));
        // A record's bytes are checked against the header when it is used, not at the open: a
        // changed byte in the last record leaves the others in use and refuses that one.
        let mut d = good.clone();
        let last = d.len() - 1;
        d[last] ^= 1;
        let f = MacroFile::open(d).expect("the header holds");
        assert_eq!(*f.get(C_KEY).expect("held").expect("untouched"), rec);
        let e = f.get(E_KEY).expect("held").expect_err("refused");
        assert_eq!(
            e,
            "macro 2: the record differs from its digest in the header"
        );
        // A record with an unknown recipe tag (the first run's first recipe; the record's
        // digest is the header's).
        let mut bad = record4_bytes(&rec);
        bad[1 + 16 + 1 + 1 + 1 + 1 + 1] = 9;
        assert!(refused(&macros_file_of(&[(C_KEY, bad)])).contains("macro 0: a memo recipe tag"));
        // The record codec refuses a word over 64 bits, a flag that is not 0 or 1, a body number
        // past its bodies and bytes after the record.
        let good4 = record4_bytes(&rec);
        let mut bad = good4.clone();
        bad[1 + 16 + 1 + 1 + 1 + 1] = 2;
        assert!(record4_of(&bad).unwrap_err().contains("not 0 or 1"));
        let mut bad = good4.clone();
        bad[1 + 16 + 1] = 1;
        assert!(record4_of(&bad).unwrap_err().contains("body number"));
        let mut bad = good4.clone();
        bad.push(0);
        assert!(record4_of(&bad).unwrap_err().contains("bytes after"));
        assert!(
            record4_of(&[0xff; 11])
                .unwrap_err()
                .contains("over 64 bits")
        );
        // An overlong number (0 as two bytes) is refused; the writer's numbers end on a non-zero
        // byte past their first (every length from 1 to 10 bytes).
        assert!(record4_of(&[0x80, 0x00]).unwrap_err().contains("overlong"));
        for x in [0, 1, 127, 128, 16383, 16384, u64::MAX >> 1, u64::MAX] {
            let mut v = Vec::new();
            put_var(&mut v, x);
            assert!(v.len() == 1 || *v.last().unwrap() != 0, "{x}");
        }
        // Every recipe kind, a stride below zero, an unread list out of order round trip.
        let mut all = rec.clone();
        all.runs[0].base = vec![
            Rc::Own(u64::MAX),
            Rc::B3(1),
            Rc::B2(2),
            Rc::Carried(u32::MAX),
            Rc::Answer(4),
            Rc::FrontEnd(5),
            Rc::Val(6),
            Rc::Aff(7, u64::MAX),
            Rc::Slot(0),
        ];
        all.runs[0].stride = vec![i64::MIN, -1, 0, 1, i64::MAX, 0, 0, 0, 0];
        all.runs.push(Run {
            body: u128::MAX,
            count: 1,
            base: vec![Rc::Own(0)],
            stride: vec![0],
        });
        // A run of the first run's body: the body table holds it once.
        all.runs.push(Run {
            body: 7,
            count: 2,
            base: vec![Rc::B3(9), Rc::Val(1)],
            stride: vec![0, 3],
        });
        all.unread = vec![5, 3, u64::MAX, 0];
        all.slots = vec![1, u64::MAX];
        all.label = u64::MAX;
        all.label_fixed = true;
        let bytes = record4_bytes(&all);
        assert_eq!(bytes[0], 2, "two bodies for three runs");
        assert_eq!(record4_of(&bytes).expect("round trip"), all);
        // A record is checked when it is asked for: the open takes a file with a bad record, its
        // use is refused by name each time, the sound one beside it is one record for every use.
        let mut aff = rec.clone();
        aff.runs[0].base[3] = Rc::Aff(1, 2);
        let f = MacroFile::open(macros_bytes(&[(C_KEY.into(), rec), (K_KEY.into(), aff)]))
            .expect("the file opens");
        for _ in 0..2 {
            let e = f.get(K_KEY).expect("held").expect_err("refused");
            assert_eq!(e, "macro 1: a fitted word (Aff)");
        }
        let c = || f.get(C_KEY).expect("held").expect("a sound record");
        assert!(Arc::ptr_eq(&c(), &c()));
        // Two threads asking for one bad record at once, its first use: both are refused.
        let bytes = macros_bytes(&[(K_KEY.into(), nos)]);
        for _ in 0..200 {
            let f = MacroFile::open(bytes.clone()).expect("the file opens");
            let start = std::sync::Barrier::new(2);
            let ask = || {
                start.wait();
                f.get(K_KEY).expect("held").err()
            };
            let (a, b) = std::thread::scope(|s| {
                let (a, b) = (s.spawn(ask), s.spawn(ask));
                (a.join().unwrap(), b.join().unwrap())
            });
            assert_eq!(a.as_deref(), Some("macro 0: no structural stream digest"));
            assert_eq!(a, b);
        }
        assert!(f.get("CPU/(1, 1)/None;|L").is_none());
    }

    /// ★ A file's top is read and its header checked against its stated digest without parsing
    /// the header: a header that does not parse still yields the digest a verifier compares with
    /// its key's pin, and only the parse refuses it.
    #[test]
    fn a_macro_top_is_read_without_parsing_its_header() {
        let bad = macros_bytes(&[("|L".into(), macro_rec())]);
        let top = MacroTop::of_bytes(bad).expect("the top reads");
        let want = top.digest;
        let e = MacroFile::of_top(top)
            .err()
            .expect("the header does not parse");
        assert!(e.contains("not a K, C or E"), "{e}");
        let good = macros_bytes(&[(C_KEY.into(), macro_rec())]);
        assert_ne!(MacroTop::of_bytes(good).unwrap().digest, want);
    }

    /// The release reader reads the header from the file and a record from its place on first use,
    /// the same records as the file held in memory; a failed read is not kept.
    #[test]
    fn a_macro_file_read_from_disk_reads_its_records() {
        let rec = macro_rec();
        let mut other = rec.clone();
        other.label = 99;
        let bytes = macros_bytes(&[(C_KEY.into(), rec.clone()), (K_KEY.into(), other.clone())]);
        let path = std::env::temp_dir().join(format!("dbmac004-{}.bin", std::process::id()));
        std::fs::write(&path, &bytes).unwrap();
        let f = MacroFile::open_path(path.to_str().unwrap()).expect("the file opens");
        assert_eq!(f.digest, MacroFile::open(bytes.clone()).unwrap().digest);
        // A read that fails (the file cut short under the process) is refused and not kept: once
        // the file is whole again, the record reads.
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(bytes.len() as u64 - 1)
            .unwrap();
        let e = f.get(K_KEY).expect("held").expect_err("a short read");
        assert!(e.starts_with("macro 1: reading it"), "{e}");
        std::fs::write(&path, &bytes).unwrap();
        assert_eq!(*f.get(K_KEY).expect("held").expect("sound"), other);
        assert_eq!(*f.get(C_KEY).expect("held").expect("sound"), rec);
        std::fs::remove_file(&path).unwrap();
    }

    /// ★ The full-emission walk is refused when any one of its counters says it took something of the
    /// release, and leaves that differ in a body, a word, their place or their number are named.
    #[test]
    fn a_full_walk_that_takes_from_the_release_is_refused() {
        let none = nothing_taken(&Stats::default(), 0, 0).expect("nothing");
        assert_eq!(none.matches("0 ").count(), 6, "{none}");
        let with = |edit: &dyn Fn(&mut Stats), what: &str| {
            let mut st = Stats::default();
            edit(&mut st);
            let e = nothing_taken(&st, 0, 0).unwrap_err();
            assert!(e.contains(what), "{e}");
        };
        with(&|s| s.hits = 1, "1 macro records");
        with(&|s| s.captured = 2, "2 captured groups");
        with(&|s| s.kc_replayed = 1, "1 K / C replays");
        with(&|s| s.stamped = 3, "3 stamped piece calls");
        with(&|s| s.stamped_leaves = 4, "4 stamped piece calls");
        assert!(nothing_taken(&Stats::default(), 1, 0).is_err());
        assert!(nothing_taken(&Stats::default(), 0, 1).is_err());
        let mut f = Flat::default();
        f.push(7, &[1, 2]);
        f.push(8, &[3]);
        let a = [f.clone(), f.clone()];
        assert_eq!(same_leaves(&a, &a), Ok(4));
        let differ = |edit: &dyn Fn(&mut Flat)| {
            let mut b = a.clone();
            edit(&mut b[1]);
            same_leaves(&a, &b).unwrap_err()
        };
        assert!(differ(&|f| f.bodies[1] = 9).contains("part 1, leaf 1"));
        assert!(differ(&|f| f.words[0] = 9).contains("part 1, leaf 0"));
        assert!(differ(&|f| f.push(8, &[3])).contains("leaf 2 of 2 against 3"));
        assert!(same_leaves(&a, &a[..1]).is_err());
    }

    /// A walk that one group's error ends keeps what the others took by key alone and every misfit named, the
    /// failed group's own too, and returns that error; a walk with no error adds the same counts.
    #[test]
    fn a_groups_error_keeps_what_the_walk_took_by_key() {
        let misfit = |group| Misfit {
            group,
            class: 'K',
            key: [0; 32],
            record: None,
            what: "it is another".into(),
        };
        let walked = |last: Result<u8, String>, st: &mut Stats| {
            let of = |kc_replayed, stamped, misfits| Stats {
                kc_replayed,
                stamped,
                stamped_leaves: 7 * stamped,
                misfits,
                ..Stats::default()
            };
            let groups = vec![
                Some((Ok(0), of(1, 0, vec![]), 0.0)),
                Some((Ok(1), of(0, 0, vec![misfit(1)]), 0.0)),
                Some((Ok(2), of(0, 3, vec![]), 0.0)),
                Some((last, of(0, 0, vec![misfit(3)]), 0.0)),
            ];
            groups_walked(groups, st).map(|g| g.into_iter().map(|g| g.0).collect::<Vec<_>>())
        };
        for (last, want) in [
            (Ok(3), Ok(vec![0, 1, 2, 3])),
            (Err("its own".to_string()), Err("its own".to_string())),
        ] {
            let mut st = Stats::default();
            assert_eq!(walked(last, &mut st), want);
            assert_eq!([st.kc_replayed, st.stamped, st.stamped_leaves], [1, 3, 21]);
            let named: Vec<usize> = st.misfits.iter().map(|m| m.group).collect();
            assert_eq!(named, [1, 3]);
        }
        let none = groups_walked::<u8>(vec![None], &mut Stats::default());
        assert!(none.is_err_and(|e| e.contains("without a result")));
    }

    /// A toy group part on a uniform-literal builder after a one-constant release prologue (the
    /// constant at address 0): a literal row of `v`, then `x + x` when `v` is even and `x · x`
    /// when odd (a branch on the value that keeps the address count, the bus output and the
    /// literal lane count), in one scope. `strip`: a stripped run with its literal lanes captured
    /// and its stream digested as it is emitted (the walk's capture); else the full emission and
    /// [`hook::StreamDigest::of_emission`] of it (the release sweep's recording). Returns the
    /// address count, the bus output (own offsets), the literal lanes and the stream digest.
    fn toy_part(v: u64, strip: bool) -> (u64, Vec<(u64, u64)>, Vec<u64>, [u8; 32]) {
        use super::super::super::word::base_word;
        let mut b = LfmBuilder::new().with_uniform_literals(true);
        b.intern_release(&[base_word(FE::from(7u64))]);
        b.close_pool();
        let _ = b.seal();
        let first = b.next_addr();
        b.resume_at(first, 0, &[]).unwrap();
        let absolute: Arc<[bool]> = (0..=first).map(|a| a == 0).collect::<Vec<_>>().into();
        let digest = || hook::StreamDigest::new(first, first, first, &[], &[], absolute.clone());
        let emit = |b: &mut LfmBuilder| {
            let _s = hook::Scope::new("toy");
            let x = b.felt_lit(FE::from(v));
            if v.is_multiple_of(2) {
                b.add(x, x)
            } else {
                b.mul(x, x)
            }
        };
        if strip {
            hook::STRIP.with(|x| x.set(true));
            hook::CAPTURE.with(|c| *c.borrow_mut() = Some(Vec::new()));
            hook::STREAM.with(|s| *s.borrow_mut() = Some(Box::new(digest())));
            let y = emit(&mut b);
            hook::STRIP.with(|x| x.set(false));
            let cap = hook::CAPTURE.with(|c| c.borrow_mut().take()).unwrap();
            let d = hook::STREAM.with(|s| s.borrow_mut().take()).unwrap();
            let addrs = b.next_addr() - first;
            let outs = vec![(y.0.0 - first, y.0.0 - first)];
            let stream = d.finish(addrs, &outs);
            (addrs, outs, cap, stream)
        } else {
            hook::ON.with(|o| o.set(true));
            hook::N.with(|n| n.set(0));
            hook::MARKS.with(|m| m.borrow_mut().clear());
            let y = emit(&mut b);
            hook::ON.with(|o| o.set(false));
            let marks = hook::MARKS.with(|m| std::mem::take(&mut *m.borrow_mut()));
            let piece = b.seal();
            let addrs = piece.end_addr - first;
            let outs = vec![(y.0.0 - first, y.0.0 - first)];
            let lanes: Vec<u64> = piece
                .instrs
                .iter()
                .filter_map(|i| match i {
                    Instr::Const { value, .. } => Some(value.iter().map(canon).collect::<Vec<_>>()),
                    _ => None,
                })
                .flatten()
                .collect();
            let stream = digest().of_emission(&piece.instrs, &marks, addrs, &outs);
            (addrs, outs, lanes, stream)
        }
    }

    /// Change L, the soundness gap the counts leave: a group whose emitter branches on a literal
    /// value while keeping the address count, the bus outputs and the literal lane count fits a
    /// macro by those counts alone, but not by its structural stream digest, so the walk emits
    /// it. The release side's digest (of the full emission) and the walk's (of the stripped run)
    /// agree on one structure, whatever its values; a record without a digest is never taken.
    #[test]
    fn a_value_dependent_branch_is_refused_by_the_stream_digest() {
        // The release recording: the even branch.
        let (addrs, outputs, lanes, stream) = toy_part(2, false);
        assert_eq!(lanes.len(), 4);
        let rec = GroupRec {
            runs: vec![Run {
                body: 1,
                count: 1,
                base: vec![Rc::Slot(0); 4],
                stride: vec![0; 4],
            }],
            slots: Vec::new(),
            addrs,
            b3: 0,
            b2: 0,
            outputs: outputs.clone(),
            unread: Vec::new(),
            front_reads: Vec::new(),
            label: 0,
            label_fixed: false,
            stream,
        };
        // The walk's stripped run of the same structure digests the same, whatever the value.
        for v in [2, 4, 1 << 40] {
            let (a, o, cap, s) = toy_part(v, true);
            assert_eq!(
                s, stream,
                "v = {v}: the stripped run's digest is the emission's"
            );
            assert_eq!(cap, vec![v, 0, 0, 0]);
            assert_eq!(capture_fits(&rec, a, &o, cap.len(), Some(&s)), Ok(()));
        }
        // The odd branch: every count the record checks is equal (the counts alone accept it) ...
        let (a, o, cap, s) = toy_part(3, true);
        assert_eq!(
            (a, &o, cap.len()),
            (rec.addrs, &rec.outputs, rec.slot_words())
        );
        // ... its structure is not the record's: refused, so the group is emitted.
        assert_ne!(s, stream);
        assert_eq!(
            capture_fits(&rec, a, &o, cap.len(), Some(&s)),
            Err("structure")
        );
        assert_eq!(
            toy_part(3, false).3,
            s,
            "the odd branch's emission digests as its run"
        );
        // No digest from the run, or none in the record: never taken.
        assert_eq!(
            capture_fits(&rec, addrs, &outputs, 4, None),
            Err("structure")
        );
        let mut nos = rec.clone();
        nos.stream = [0; 32];
        assert_eq!(
            capture_fits(&nos, addrs, &outputs, 4, Some(&[0; 32])),
            Err("no stream digest")
        );
    }

    /// Change L: the stream digest names an outside read by its argument index and also records
    /// whether a vector operand's read follows the previous one (the leaf's outside runs join
    /// adjacent cells): two blocks whose carried roots are the same indices but laid out
    /// adjacent in one and apart in the other differ.
    #[test]
    fn the_stream_digest_sees_adjacent_outside_reads() {
        use super::super::super::instr::{B3lBlock, B3lCv, B3lOperands};
        let first = 1000u64;
        let absolute: Arc<[bool]> = vec![true; 1].into();
        let digest = |carried: &[u64]| {
            let mut d = hook::StreamDigest::new(first, 500, 400, carried, &[], absolute.clone());
            d.instr(&Instr::B3l(Box::new(B3lOperands {
                cv: B3lCv::Words([Addr(carried[0]), Addr(carried[1])]),
                block: B3lBlock::Felts([Addr(first), Addr(first + 1)]),
                block_len: 64,
                flags: 0,
                outs: [Addr(first + 2), Addr(first + 3)],
                mults: [0; 2],
                rev: None,
            })));
            d.finish(4, &[])
        };
        assert_eq!(digest(&[100, 101]), digest(&[300, 301]));
        assert_ne!(digest(&[100, 101]), digest(&[100, 205]));
    }

    /// Two different leaf structures forced to one structural digest get their own templates:
    /// the walk's cache takes a cached leaf only when its whole stream is equal, never by the
    /// (non-cryptographic) digest alone. A third leaf of the first one's structure is a hit.
    #[test]
    fn a_digest_collision_gets_each_leaf_its_own_template() {
        use super::super::super::instr::BaseOp;
        let alu = |op, out: u64, x: u64, y: u64| Instr::BaseAlu {
            op,
            out: Addr(out),
            a: Addr(x),
            b: Addr(y),
            c: Addr(0),
            mult: 0,
        };
        let instrs = vec![
            alu(BaseOp::Add, 10, 7, 8),
            alu(BaseOp::Mul, 11, 7, 8),
            alu(BaseOp::Add, 12, 7, 8),
        ];
        let leaves = [(0, 1, "add"), (1, 2, "mul"), (2, 3, "add")];
        let absolute = vec![false; 16];
        let mask = mult_mask();
        let zeros = [0u32; 3];
        // Each leaf's template id as derive makes it, alone.
        let own: Vec<u128> = leaves
            .iter()
            .map(|&(lo, hi, label)| derive(&instrs[lo..hi], 0, 0, &absolute, &mask, label).0)
            .collect();
        assert_ne!(own[0], own[1], "two structures, two templates");
        assert_eq!(own[0], own[2], "one structure, one template");
        for forced in [None, Some(0xc011_1de5_u128)] {
            FORCE_DIGEST.with(|f| f.set(forced));
            let rom: Rom = Mutex::new(HashMap::new());
            let dmap: DMap = Mutex::new(IdMap::default());
            let mut new = 0;
            let got = bodies_in(
                &rom,
                &dmap,
                &mask,
                &instrs,
                &leaves,
                &absolute,
                (&zeros, &zeros, 0, 0),
                &mut new,
            );
            FORCE_DIGEST.with(|f| f.set(None));
            let (flat, _) = got.expect("the leaves' bodies");
            assert_eq!(flat.bodies, own, "forced digest {forced:?}");
            assert_eq!(new, 2, "derived once per structure (forced {forced:?})");
            if forced.is_some() {
                let d = dmap.lock().unwrap();
                assert_eq!(d.len(), 1, "one bucket");
                assert_eq!(d.values().next().unwrap().len(), 2, "two structures in it");
            }
        }
    }

    /// ★ A template held with another first value word or word count than the leaf derives (a
    /// substituted ROM body under an honest id) is refused at the leaf; the honest body passes.
    #[test]
    fn a_held_body_with_another_val0_or_word_count_is_refused() {
        use super::super::super::instr::BaseOp;
        let instrs = vec![Instr::BaseAlu {
            op: BaseOp::Add,
            out: Addr(10),
            a: Addr(7),
            b: Addr(8),
            c: Addr(0),
            mult: 0,
        }];
        let leaves = [(0, 1, "add")];
        let absolute = vec![false; 16];
        let mask = mult_mask();
        let zeros = [0u32; 1];
        let h = derive(&instrs, 0, 0, &absolute, &mask, "add").0;
        let fresh = || derive(&instrs, 0, 0, &absolute, &mask, "add").2;
        let run = |held: Body| {
            let rom: Rom = Mutex::new(HashMap::from([(h, Some(Arc::new(held)))]));
            let dmap: DMap = Mutex::new(IdMap::default());
            let mut new = 0;
            bodies_in(
                &rom,
                &dmap,
                &mask,
                &instrs,
                &leaves,
                &absolute,
                (&zeros, &zeros, 0, 0),
                &mut new,
            )
            .map(|(flat, _)| flat.bodies)
        };
        assert_eq!(run(fresh()).expect("the honest body"), vec![h]);
        let mut val0 = fresh();
        val0.val0 += 1;
        let e = run(val0).unwrap_err();
        assert!(e.contains("first value word"), "{e}");
        let mut words = fresh();
        words.n_words += 1;
        let e = run(words).unwrap_err();
        assert!(e.contains("first value word"), "{e}");
    }

    /// ★ A held body is selected by the leaf's 128-bit template id; a body held under that id that
    /// is not the derived template (another instruction's, with the same first value word and word
    /// count; one constant, word, row count or width changed) is refused at the leaf, naming the
    /// leaf and the id.
    #[test]
    fn a_held_body_of_another_template_under_the_leafs_id_is_refused() {
        use super::super::super::instr::{BaseOp, ExtOp};
        let alu = |op| Instr::BaseAlu {
            op,
            out: Addr(10),
            a: Addr(7),
            b: Addr(8),
            c: Addr(0),
            mult: 0,
        };
        // A second instruction, of another chip.
        let ext = Instr::ExtAlu {
            op: ExtOp::Add,
            out: Addr(11),
            a: Addr(7),
            b: Addr(8),
            c: Addr(0),
            mult: 0,
        };
        let instrs = vec![alu(BaseOp::Add), ext.clone()];
        let leaves = [(0, 2, "add")];
        let absolute = vec![false; 16];
        let mask = mult_mask();
        let zeros = [0u32; 2];
        let h = derive(&instrs, 0, 0, &absolute, &mask, "add").0;
        let fresh = || derive(&instrs, 0, 0, &absolute, &mask, "add").2;
        let run = |held: Body| {
            let rom: Rom = Mutex::new(HashMap::from([(h, Some(Arc::new(held)))]));
            let dmap: DMap = Mutex::new(IdMap::default());
            let mut new = 0;
            bodies_in(
                &rom,
                &dmap,
                &mask,
                &instrs,
                &leaves,
                &absolute,
                (&zeros, &zeros, 0, 0),
                &mut new,
            )
            .map(|(flat, _)| flat.bodies)
        };
        assert_eq!(run(fresh()).expect("the honest body"), vec![h]);
        let refused = |held: Body, why: &str| {
            let e = run(held).expect_err(why);
            let id = format!("template {h:032x}");
            assert!(e.contains("add leaf") && e.contains(&id), "{why}: {e}");
            assert!(
                e.contains("another body than the leaf derives"),
                "{why}: {e}"
            );
        };
        // One instruction differs: the template of `mul` at the same addresses, held under `add`'s
        // id. Its first value word and word count are the same, so only the full comparison sees it.
        let (hm, _, mul) = derive(&[alu(BaseOp::Mul), ext], 0, 0, &absolute, &mask, "add");
        let add = fresh();
        assert_ne!(hm, h, "two instructions, two templates");
        assert_eq!((mul.val0, mul.n_words), (add.val0, add.n_words));
        refused(mul, "another instruction's template");
        // One cell's constant, then one cell's word.
        let mut cst = fresh();
        let (c, i) = (0..NUM_CHIPS)
            .find_map(|c| (!cst.cst[c].is_empty()).then_some((c, 0)))
            .expect("a cell");
        cst.cst[c][i] += FE::one();
        refused(cst, "one constant changed");
        let mut word = fresh();
        word.word[c][i] ^= 1;
        refused(word, "one word changed");
        // The same past the chip's first cell, and in a later chip.
        let mut past = fresh();
        let end = past.word[c].len() - 1;
        assert!(end > i, "a cell past the first");
        past.word[c][end] ^= 1;
        refused(past, "a word past the first cell changed");
        let mut later = fresh();
        let l = (c + 1..NUM_CHIPS)
            .find(|&l| !later.cst[l].is_empty())
            .expect("a later chip with cells");
        later.cst[l][0] += FE::one();
        refused(later, "a constant of a later chip changed");
        let mut rows = fresh();
        rows.rows[c] += 1;
        refused(rows, "another row count");
        // ★ The id covers what a template states beside its cells: three bodies of the same cells
        // that differ in one such field each have three ids, none of them the honest one's.
        let id = |change: fn(&mut Body, usize)| {
            let mut b = fresh();
            change(&mut b, c);
            super::super::body_id(&b)
        };
        let ids = [
            h,
            id(|b, c| b.width[c] += 1),
            id(|b, _| b.val0 += 1),
            id(|b, _| b.n_words += 1),
        ];
        let distinct: std::collections::BTreeSet<u128> = ids.into_iter().collect();
        assert_eq!(distinct.len(), ids.len(), "{ids:032x?}");
        let mut wide = fresh();
        wide.width[c] += 1;
        refused(wide, "another width");
    }

    /// The merge of pieces gives [`super::super::affine_runs`]'s entries over the same leaves
    /// one by one, whether the leaves come as pieces or one by one: random pieces of two
    /// templates whose strides continue or break a run, words near 0 and 2^64, differences past
    /// i64.
    #[test]
    fn merged_pieces_are_the_leaves_affine_runs() {
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut rnd = move |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % n
        };
        let in_range = |v: i128| (0..=i128::from(u64::MAX)).contains(&v);
        let (mut multi, mut entries) = (0usize, 0usize);
        for _ in 0..20_000 {
            let mut pieces: Vec<(u128, u32, Vec<u64>, Vec<i64>)> = Vec::new();
            for _ in 0..1 + rnd(8) {
                let body = 1 + u128::from(rnd(2) as u8);
                let n = body as usize + 1;
                let count = 1 + rnd(5) as u32;
                let fresh: Vec<i64> = (0..n).map(|_| rnd(5) as i64 - 2).collect();
                let cont = pieces
                    .last()
                    .filter(|p| p.0 == body && rnd(2) == 0)
                    .map(|p| {
                        let last: Vec<i128> =
                            p.2.iter()
                                .zip(&p.3)
                                .map(|(&b, &d)| i128::from(b) + i128::from(d) * i128::from(p.1))
                                .collect();
                        let d = if rnd(2) == 0 {
                            p.3.clone()
                        } else {
                            fresh.clone()
                        };
                        (last, d)
                    });
                let (base, stride): (Vec<i128>, Vec<i64>) = match cont {
                    Some((b, d)) if b.iter().all(|&v| in_range(v)) => (b, d),
                    _ => (
                        (0..n)
                            .map(|_| match rnd(6) {
                                0 => i128::from(u64::MAX - rnd(3)),
                                1 => i128::from((1u64 << 63) + rnd(3)),
                                2 => i128::from(rnd(3)),
                                _ => i128::from(10 + rnd(4)),
                            })
                            .collect(),
                        fresh,
                    ),
                };
                let exact = base
                    .iter()
                    .zip(&stride)
                    .all(|(&b, &d)| in_range(b + i128::from(d) * i128::from(count - 1)));
                let (count, stride) = if exact {
                    (count, stride)
                } else {
                    (1, vec![0; n])
                };
                pieces.push((
                    body,
                    count,
                    base.iter().map(|&v| v as u64).collect(),
                    stride,
                ));
            }
            let leaves: Vec<(u128, Vec<u64>)> = pieces
                .iter()
                .flat_map(|(h, c, b, d)| {
                    (0..*c).map(move |q| {
                        let w = b
                            .iter()
                            .zip(d)
                            .map(|(&b, &d)| (i128::from(b) + i128::from(d) * i128::from(q)) as u64)
                            .collect();
                        (*h, w)
                    })
                })
                .collect();
            let want = super::super::affine_runs(&leaves, |p| p.0, |p| p.1.as_slice());
            let mut m = Merger::default();
            for (h, c, b, d) in &pieces {
                m.push(*h, *c, b, d).expect("one word count a template");
            }
            let (got, n) = m.finish().expect("runs under 2^32");
            assert_eq!(n, leaves.len());
            if let Err(e) = entries_equal(&got, &want) {
                panic!("pieces {pieces:?}: {e}");
            }
            let mut m = Merger::default();
            for (h, w) in &leaves {
                m.push(*h, 1, w, &vec![0; w.len()])
                    .expect("one word count a template");
            }
            let (got, _) = m.finish().expect("runs under 2^32");
            if let Err(e) = entries_equal(&got, &want) {
                panic!("leaves {leaves:?}: {e}");
            }
            multi += want.iter().filter(|e| e.count > 1).count();
            entries += want.len();
        }
        assert!(
            multi > 10_000 && entries > multi,
            "runs met: {multi} of {entries}"
        );
    }

    fn statement_of(path: &std::path::Path) -> crate::block_whir::OwnedBlockStatement {
        let bytes = std::fs::read(path).expect("proof file");
        use crate::lfm::levels_file::BlockLevelsFile as F;
        let mut s = F::from_published(&bytes, None)
            .or_else(|_| F::from_range_published(&bytes, None))
            .map(|(_, f)| f.statement)
            .or_else(|_| crate::lfm::levels_file::statement_of_any_version(&bytes))
            .expect("a block file");
        s.split = None;
        s
    }

    fn plan_of(
        elf: &[u8],
        st: &crate::block_whir::OwnedBlockStatement,
    ) -> Result<WhirBlockPlan, String> {
        let format = crate::block_whir::BlockFormat::DEFAULT;
        let presets = super::super::super::whir_block::verifier_presets(format);
        let opts = presets.base_options.clone();
        super::super::super::levels::level_plan_with(
            elf.into(),
            &opts,
            &format,
            st.view(),
            super::super::super::whir_block::PreparedRootsFrom::Commit,
            None,
            false,
        )
    }

    /// v2's leaves against v1's: (equal leaves, total, first difference).
    fn compare(v2: &[Flat], v1: &[(u128, Vec<u64>)]) -> (usize, usize, Option<String>) {
        let mut i = 0usize;
        let mut eq = 0usize;
        let mut first = None;
        let n2: usize = v2.iter().map(|f| f.len()).sum();
        for (p, fl) in v2.iter().enumerate() {
            for k in 0..fl.len() {
                if let Some((b, w)) = v1.get(i) {
                    if *b == fl.bodies[k] && w.as_slice() == fl.words_of(k) {
                        eq += 1;
                    } else if first.is_none() {
                        first = Some(format!(
                            "leaf {i} (part {p}, #{k}): v1 {:x} {:?} | v2 {:x} {:?}",
                            b,
                            &w[..w.len().min(8)],
                            fl.bodies[k],
                            &fl.words_of(k)[..fl.words_of(k).len().min(8)]
                        ));
                    }
                }
                i += 1;
            }
        }
        if n2 != v1.len() && first.is_none() {
            first = Some(format!("leaf counts v2 {n2} v1 {}", v1.len()));
        }
        (eq, v1.len().max(n2), first)
    }

    /// Columns from v2's entries against the real program's rows placed by the same layout; the
    /// five faults. Returns (equal, total, faults line).
    fn columns(
        block: u64,
        instrs: &[Instr],
        v2: &[Flat],
        rom: &Rom,
        mask: &[Vec<bool>; NUM_CHIPS],
    ) -> (usize, usize, String) {
        let (entries, seg_body, _) = entries_of(v2);
        let romg = rom.lock().unwrap();
        let romv: RomMap = entries
            .iter()
            .map(|e| (e.body, romg[&e.body].clone().expect("a used body is held")))
            .collect();
        drop(romg);
        let pages = layout(&entries, &romv);
        let real = compiler::emit_rows(instrs, 0, 0).take_groups();
        let real = real.as_array();
        let mut seg_first: Vec<Vec<usize>> = (0..NUM_CHIPS)
            .map(|_| Vec::with_capacity(seg_body.len()))
            .collect();
        let mut at = [0usize; NUM_CHIPS];
        for h in &seg_body {
            let b = &romv[h];
            for c in 0..NUM_CHIPS {
                seg_first[c].push(at[c]);
                at[c] += b.rows[c] as usize;
            }
        }
        for c in 0..NUM_CHIPS {
            assert_eq!(at[c], real[c].real_rows, "{block}: chip {c} rows");
        }
        let points: Vec<Vec<FEE>> = (0..NUM_CHIPS)
            .map(|c| {
                random_point(
                    log2_ceil(real[c].real_rows),
                    block ^ (c as u64 * 7919) ^ 0x5c2,
                )
            })
            .collect();
        let refs: Vec<Vec<FEE>> = (0..NUM_CHIPS)
            .map(|c| {
                reference_chip(
                    c,
                    real[c],
                    &seg_first[c],
                    &entries,
                    &pages[c],
                    &points[c],
                    &mask[c],
                )
            })
            .collect();
        let widths: Vec<usize> = (0..NUM_CHIPS).map(|c| real[c].width).collect();
        let eval_all = |pages: &[Vec<Page>], entries: &[Entry], romv: &RomMap| {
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
        let got = eval_all(&pages, &entries, &romv);
        let (eq, n) = diff(&got);
        let refused = |got: &[Vec<FEE>]| {
            let (e, n) = diff(got);
            if e < n { "REFUSED" } else { "ACCEPTED" }
        };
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
                nz: Default::default(),
            };
            let c = (0..NUM_CHIPS).find(|&c| nb.rows[c] > 0).unwrap();
            let col = (0..nb.width[c]).find(|&col| !mask[c][col]).unwrap();
            nb.cst[c][col] += FE::one();
            rv.insert(entries[big].body, Arc::new(nb));
            refused(&eval_all(&pages, &entries, &rv))
        };
        let f_count = match entries.iter().position(|e| e.count >= 2) {
            Some(i) => {
                let mut es = entries.clone();
                es[i].count -= 1;
                let p2 = layout(&es, &romv);
                refused(&eval_all(&p2, &es, &romv))
            }
            None => "n/a",
        };
        let f_word = match entries.iter().position(|e| e.base.len() > W_EXT0 as usize) {
            Some(i) => {
                let mut es = entries.clone();
                es[i].base[W_EXT0 as usize] += 1;
                refused(&eval_all(&pages, &es, &romv))
            }
            None => "n/a",
        };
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
            None => "n/a",
        };
        // A replayed (macro) leaf's own word +1: the expansion is load-bearing.
        let f_base = {
            let mut es = entries.clone();
            let i = es.len() / 2;
            es[i].base[W_LOCAL as usize] = es[i].base[W_LOCAL as usize].wrapping_add(1);
            refused(&eval_all(&pages, &es, &romv))
        };
        (
            eq,
            n,
            format!(
                "faults: body-cell {f_cell}; count {f_count}; context-word {f_word}; value-slot {f_value}; mid-entry write base {f_base}"
            ),
        )
    }

    fn pct(v: &mut [f64], q: f64) -> f64 {
        super::super::pct(v, q)
    }

    /// `S2_JOBS`: lines `block<TAB>elf<TAB>proof`. `S2_TRAIN`: how many jobs (from the top) record
    /// the memo before the timed pass. `S2_REPS`: timed repeats per block (best).
    #[test]
    #[ignore = "schedule v2: needs S2_JOBS; box CPU only"]
    fn sched2_eval() {
        let jobs: Vec<(u64, String, String)> =
            std::fs::read_to_string(std::env::var("S2_JOBS").expect("S2_JOBS"))
                .unwrap()
                .lines()
                .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
                .map(|l| {
                    let f: Vec<&str> = l.split('\t').collect();
                    (f[0].parse().unwrap(), f[1].to_string(), f[2].to_string())
                })
                .collect();
        let train: usize = std::env::var("S2_TRAIN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let reps: usize = std::env::var("S2_REPS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(3);
        let check: bool = std::env::var("S2_CHECK").map_or(true, |v| v != "0");
        let mask = mult_mask();
        let rom: Rom = Mutex::new(HashMap::new());
        let dmap: DMap = Mutex::new(IdMap::default());
        let memo: Memo = Mutex::new(HashMap::new());
        let scratch = Mutex::new(Vec::new());
        let mut tables: HashMap<String, &'static ShapeTable> = HashMap::new();
        let mut t12s = Vec::new();
        let mut t1s = Vec::new();
        let mut fails = Vec::new();
        for (j, (block, elf_path, proof)) in jobs.iter().enumerate() {
            let elf = std::fs::read(elf_path).expect("elf");
            // The map holds `&'static`: `*` copies it out with its own lifetime.
            #[allow(clippy::explicit_auto_deref)]
            let table: &'static ShapeTable = *tables.entry(elf_path.clone()).or_insert_with(|| {
                Box::leak(Box::new(
                    ShapeTable::from_release(&elf).expect("shape table"),
                ))
            });
            let st = statement_of(std::path::Path::new(proof));
            let plan = plan_of(&elf, &st).expect("plan");
            let ctx = Ctx {
                rom: &rom,
                dmap: &dmap,
                memo: &memo,
                mask: &mask,
                table,
                scratch: &scratch,
                learn: true,
                lean: false,
                disk: Disk::None,
                capture: false,
                kc: Default::default(),
            };
            let misses0 =
                super::super::super::whir_block::lean_plan::S2_SHAPE_MISSES.load(Ordering::Relaxed);
            // Held out: the first run on this block, the memo from earlier blocks only.
            let first = (j >= train).then(|| {
                let mut s = Stats::default();
                let r = schedule_of_v2(&ctx, &plan, 12, &mut s);
                (r.is_ok(), s)
            });
            if let Some((ok, s)) = &first {
                println!(
                    "S2 FIRST {block}: ok {ok} 12thr {:.2} ms (front {:.2} groups {:.2} tail {:.2} expand {:.2}) hits {}/{} (captured {} mismatch {}) recorded {} confirmed {} inconsistent {} | leaves replayed {} emitted {} | instrs emitted {} new digests {}{}",
                    s.total_ms,
                    s.front_ms,
                    s.groups_ms,
                    s.tail_ms,
                    s.expand_ms,
                    s.hits,
                    s.groups,
                    s.captured,
                    s.capture_mismatch,
                    s.recorded,
                    s.confirmed_now,
                    s.inconsistent,
                    s.leaves_replayed,
                    s.leaves_emitted,
                    s.instrs_emitted,
                    s.new_digests,
                    s.first_diff
                        .as_ref()
                        .map_or(String::new(), |d| format!(" | {d}")),
                );
            }
            // Record / check pass.
            let mut st0 = Stats::default();
            let v2 = match schedule_of_v2(&ctx, &plan, 12, &mut st0) {
                Ok(v) => v,
                Err(e) => {
                    println!("S2 BLOCK {block} ERROR {e}");
                    fails.push(*block);
                    continue;
                }
            };
            let mut line = format!(
                "S2 BLOCK {block} pass0: groups {} hits {} recorded {} confirmed {} inconsistent {} | leaves emitted {} replayed {} | instrs emitted {} | new digests {} | {:.1} ms{}",
                st0.groups,
                st0.hits,
                st0.recorded,
                st0.confirmed_now,
                st0.inconsistent,
                st0.leaves_emitted,
                st0.leaves_replayed,
                st0.instrs_emitted,
                st0.new_digests,
                st0.total_ms,
                st0.first_diff
                    .as_ref()
                    .map_or(String::new(), |d| format!(" | {d}")),
            );
            if check {
                let d = schedule_of(&elf, &st, &rom, &mask, false).expect("v1");
                let (eq, n, first) = compare(&v2, &d.per);
                let ok = eq == n;
                line.push_str(&format!(
                    " | v1 leaves EQUAL {eq} / {n} {}{}",
                    if ok { "PASS" } else { "FAIL" },
                    first.map_or(String::new(), |f| format!(" first diff: {f}"))
                ));
                let (ceq, cn, faults) = columns(*block, &d.instrs, &v2, &rom, &mask);
                line.push_str(&format!(
                    " | cols {ceq} / {cn} {} | {faults}",
                    if ceq == cn { "PASS" } else { "FAIL" }
                ));
                if !ok || ceq != cn {
                    fails.push(*block);
                }
            }
            println!("{line}");
            if j < train {
                continue;
            }
            // Scaling: the warm run at several worker counts (missed groups' emission and post ms summed).
            if let Ok(ws) = std::env::var("S2_W") {
                for w in ws.split(',').filter_map(|x| x.parse::<usize>().ok()) {
                    let mut best = (f64::MAX, Stats::default());
                    for _ in 0..reps {
                        let mut s = Stats::default();
                        schedule_of_v2(&ctx, &plan, w, &mut s).expect("v2");
                        if s.total_ms < best.0 {
                            best = (s.total_ms, s);
                        }
                    }
                    let s = &best.1;
                    println!(
                        "S2 SCALE {block} workers {w}: total {:.2} ms groups {:.2} | missed groups: emit sum {:.1} ms post sum {:.1} ms (selects+args / cut / prefix / bodies / recipes {:.1?}) (instrs {})",
                        s.total_ms,
                        s.groups_ms,
                        s.emit_ms,
                        s.post_ms,
                        s.post_parts,
                        s.instrs_emitted
                    );
                }
            }
            // Timed: 12 workers, then 1.
            let mut best12 = (f64::MAX, Stats::default());
            for _ in 0..reps {
                let mut s = Stats::default();
                schedule_of_v2(&ctx, &plan, 12, &mut s).expect("v2");
                if s.total_ms < best12.0 {
                    best12 = (s.total_ms, s);
                }
            }
            let mut best1 = (f64::MAX, Stats::default());
            for _ in 0..reps.min(2) {
                let mut s = Stats::default();
                schedule_of_v2(&ctx, &plan, 1, &mut s).expect("v2");
                if s.total_ms < best1.0 {
                    best1 = (s.total_ms, s);
                }
            }
            let s = &best12.1;
            let mut gm: Vec<String> = s
                .group_ms
                .iter()
                .map(|(g, c, ms)| format!("{g}{c}:{ms:.1}"))
                .collect();
            gm.truncate(40);
            let misses = super::super::super::whir_block::lean_plan::S2_SHAPE_MISSES
                .load(Ordering::Relaxed)
                - misses0;
            println!(
                "S2 TIME {block}: 12thr {:.2} ms (front {:.2} groups {:.2} tail {:.2} expand {:.2}) hits {}/{} (captured {} mismatch {}) leaves replayed {} emitted {} instrs emitted {} | 1thr {:.2} ms (groups {:.2}) | shape-table misses {misses} | groups ms {}",
                s.total_ms,
                s.front_ms,
                s.groups_ms,
                s.tail_ms,
                s.expand_ms,
                s.hits,
                s.groups,
                s.captured,
                s.capture_mismatch,
                s.leaves_replayed,
                s.leaves_emitted,
                s.instrs_emitted,
                best1.1.total_ms,
                best1.1.groups_ms,
                gm.join(" ")
            );
            t12s.push(s.total_ms);
            t1s.push(best1.1.total_ms);
        }
        let m = memo.lock().unwrap();
        let (mut one, mut conf, mut inc) = (0, 0, 0);
        for v in m.values() {
            match v {
                MemoState::One(_) | MemoState::Seen(..) => one += 1,
                MemoState::Confirmed(_) | MemoState::Stored(_) => conf += 1,
                MemoState::Inconsistent => inc += 1,
            }
        }
        println!(
            "S2 SUMMARY blocks {} fails {:?} | timed {} | 12thr ms p50 {:.2} max {:.2} | 1thr ms p50 {:.2} max {:.2} | memo keys: one {one} confirmed {conf} inconsistent {inc} | digests {} | ROM bodies {}",
            jobs.len(),
            fails,
            t12s.len(),
            pct(&mut t12s, 0.5),
            pct(&mut t12s, 1.0),
            pct(&mut t1s, 0.5),
            pct(&mut t1s, 1.0),
            dmap.lock().unwrap().len(),
            rom.lock().unwrap().len(),
        );
        assert!(fails.is_empty(), "blocks that differ: {fails:?}");
    }

    /// Closure mode: is every body a block's level 1 needs in the release ROM? The ROM is
    /// `S2_ROM` (a `DBH_ROM_OUT` file); the walk ([`schedule`]) runs on `S2_WORKERS` threads
    /// (default 12) over `S2_JOBS` in order, the group memo and digest map carried from the
    /// earlier blocks (a verifier process). A one-card file is its closed block; a two-card range
    /// file is its range leaves under its own leaf map. A miss is a template id outside the release
    /// ROM, named by its routine (the scope label). `S2_V1=1`: also the slow v1 schedule of the
    /// same programs, leaf for leaf. `S2_DROP=<label>`: drop every release body of that label
    /// first (a negative control) and, with `S2_ROM_OUT`, write that ROM for the slow harness.
    #[test]
    #[ignore = "design B closure by the schedule walk: needs S2_JOBS and S2_ROM; box CPU only"]
    fn sched2_close() {
        let tests =
            super::super::tests::read_jobs_from(&std::env::var("S2_JOBS").expect("S2_JOBS"));
        let workers: usize = std::env::var("S2_WORKERS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(12);
        let with_v1 = std::env::var("S2_V1").is_ok_and(|v| v == "1");
        let mask = mult_mask();
        let t = Instant::now();
        let mut loaded = super::super::tests::load_rom(&std::env::var("S2_ROM").expect("S2_ROM"))
            .expect("a release ROM");
        let load_ms = t.elapsed().as_secs_f64() * 1e3;
        if let Ok(drop) = std::env::var("S2_DROP") {
            // A label, or one body's id in hex (32 digits).
            let before = loaded.len();
            loaded.retain(|h, b| {
                format!("{h:032x}") != drop && b.as_ref().is_none_or(|b| b.label != drop)
            });
            println!(
                "S2C DROP {drop}: {} release bodies dropped",
                before - loaded.len()
            );
            if let Ok(out) = std::env::var("S2_ROM_OUT") {
                let (_, order) = super::super::tests::rom_digest(&loaded);
                super::super::tests::save_rom(&out, &loaded, &order);
                println!("S2C ROM written to {out}");
            }
        }
        let release: std::collections::HashSet<u128> = loaded.keys().copied().collect();
        println!("S2C ROM {} bodies loaded in {load_ms:.0} ms", release.len());
        let rom: Rom = Mutex::new(loaded);
        let dmap: DMap = Mutex::new(IdMap::default());
        // `S2_MEMO`: the release key's group records, frozen (nothing learned from the blocks).
        // `S2_MEMO=none`: no memo at all and nothing learned (every group emitted).
        let no_memo = std::env::var("S2_MEMO").is_ok_and(|v| v == "none");
        let index = std::env::var("S2_MEMO")
            .ok()
            .filter(|v| v != "none")
            .map(|path| {
                let ix = MemoIndex::open(&path).expect("the release memo");
                println!(
                    "S2C MEMO {} records in {path} (frozen, read on use)",
                    ix.len()
                );
                ix
            });
        // `S2_MACROS`: the release macros of K and C groups (a `DBMAC006` file), the verifier's
        // walk with them: frozen, K and C groups captured on a hit.
        let macros = std::env::var("S2_MACROS").ok().map(|path| {
            let m = parse_macros(&std::fs::read(&path).expect("the macro file"))
                .expect("the release macros");
            println!("S2C MACROS {} K / C / E macros from {path}", m.recs.len());
            m
        });
        let mut held = HashMap::new();
        if let Some(m) = &macros {
            for (k, r) in &m.recs {
                held.insert(k.clone(), MemoState::Confirmed(r.clone()));
            }
        }
        let memo: Memo = Mutex::new(held);
        let (learn, disk) = match &index {
            Some(ix) => (false, Disk::Read(ix)),
            None => (!no_memo && macros.is_none(), Disk::None),
        };
        let scratch = Mutex::new(Vec::new());
        // `S2_KEY=1`: the prepared roots from the release key (the first job's ELF's canonical
        // stacks, by their inputs; a stack it lacks is refused), not committed.
        let key = std::env::var("S2_KEY").ok().map(|v| {
            use super::super::super::verifier_key::VerifierKey;
            let k = if v == "1" {
                VerifierKey::from_elf(&std::fs::read(&tests[0].1).expect("elf"))
            } else {
                VerifierKey::from_bytes(&std::fs::read(&v).expect("the key file"))
            }
            .expect("the release key");
            println!("S2C KEY {} prepared stacks ({v})", k.stack_count());
            k
        });
        let mut tables: HashMap<String, &'static ShapeTable> = HashMap::new();
        let mut elfs: HashMap<String, Vec<u8>> = HashMap::new();
        let (mut closed, mut open, mut errors, mut range, mut v1_fail) = (0, 0, 0, 0, 0);
        // `S2_ENTRIES=1`: the direct entries against the expanded leaves' runs, per statement.
        let (mut ent_eq, mut ent_diff) = (0usize, 0usize);
        let (mut g_all, mut g_emitted) = (0usize, 0usize);
        let mut walk_ms: Vec<f64> = Vec::new();
        // Per release body, the blocks that use it (`S2_USAGE=1` prints the selective ones).
        let mut usage: HashMap<u128, usize> = HashMap::new();
        let mut plan_ms: Vec<f64> = Vec::new();
        let mut ms: Vec<f64> = Vec::new();
        for (block, elf_path, proof) in &tests {
            let elf = elfs
                .entry(elf_path.clone())
                .or_insert_with(|| std::fs::read(elf_path).expect("elf"));
            // The map holds `&'static`: `*` copies it out with its own lifetime.
            #[allow(clippy::explicit_auto_deref)]
            let table: &'static ShapeTable = *tables.entry(elf_path.clone()).or_insert_with(|| {
                Box::leak(Box::new(
                    ShapeTable::from_release(elf).expect("shape table"),
                ))
            });
            let (st, map) = super::super::tests::statement_and_map(std::path::Path::new(proof));
            if map.is_some() {
                range += 1;
            }
            let ctx = Ctx {
                rom: &rom,
                dmap: &dmap,
                memo: &memo,
                mask: &mask,
                table,
                scratch: &scratch,
                learn,
                lean: false,
                disk,
                capture: macros.is_some(),
                kc: Default::default(),
            };
            let mut s = Stats::default();
            let t = Instant::now();
            let made = match &key {
                Some(k) => {
                    schedule_keyed(&ctx, elf, &st, map.as_ref(), k, &release, workers, &mut s)
                }
                None => schedule(&ctx, elf, &st, map.as_ref(), &release, workers, &mut s),
            };
            let sch = match made {
                Ok(v) => v,
                Err(e) => {
                    errors += 1;
                    println!("S2C BLOCK {block}: ERROR {e}");
                    continue;
                }
            };
            let all_ms = t.elapsed().as_secs_f64() * 1e3;
            plan_ms.push(s.plan_ms);
            let leaves: usize = sch.iter().map(|w| w.seg_body.len()).sum();
            {
                let mut used: Vec<u128> = sch
                    .iter()
                    .flat_map(|w| w.seg_body.iter().copied())
                    .collect();
                used.sort_unstable();
                used.dedup();
                for b in used {
                    *usage.entry(b).or_default() += 1;
                }
            }
            let mut miss: Vec<u128> = sch.iter().flat_map(|w| w.missing.iter().copied()).collect();
            miss.sort_unstable();
            miss.dedup();
            let mut by: HashMap<&'static str, (usize, u64)> = HashMap::new();
            {
                let r = rom.lock().unwrap();
                for b in &miss {
                    let body = r[b].as_ref().expect("a derived body is held");
                    let e = by.entry(body.label).or_default();
                    e.0 += 1;
                    e.1 += body.n_instrs as u64;
                }
            }
            let mut by: Vec<(&'static str, usize, u64)> =
                by.into_iter().map(|(l, (n, i))| (l, n, i)).collect();
            by.sort_by_key(|x| std::cmp::Reverse(x.2));
            let new_instrs: u64 = by.iter().map(|x| x.2).sum();
            if miss.is_empty() {
                closed += 1;
            } else {
                open += 1;
            }
            ms.push(all_ms);
            match &s.entries_cmp {
                None => {}
                Some(Ok(())) => {
                    ent_eq += 1;
                    println!(
                        "S2C ENTRIES {block}: EQUAL {} entries over {} leaves ({} leaves taken one \
                         by one; resolve + merge {:.1} ms)",
                        s.entries, s.leaves, s.literal_leaves, s.entries_ms
                    );
                }
                Some(Err(e)) => {
                    ent_diff += 1;
                    println!("S2C ENTRIES {block}: DIFFER {e}");
                }
            }
            {
                // Per class: groups, emitted, replayed whole, captured, capture misfits, CPU ms
                // (emitted groups' ms apart from the others').
                let mut by: Vec<(char, [f64; 14])> = Vec::new();
                for (k, &(_, c, gms)) in s.group_ms.iter().enumerate() {
                    let how = s.group_how.get(k).copied().unwrap_or(0) as usize;
                    let e = match by.iter_mut().position(|x| x.0 == c) {
                        Some(p) => &mut by[p].1,
                        None => {
                            by.push((c, [0.0; 14]));
                            &mut by.last_mut().unwrap().1
                        }
                    };
                    let sm = s.group_strip.get(k).copied().unwrap_or([0.0; 7]);
                    for (j, x) in sm.iter().enumerate() {
                        e[7 + j] += x;
                    }
                    e[0] += 1.0;
                    e[1 + how] += 1.0;
                    if how == 0 || how == 3 {
                        e[5] += gms;
                    } else {
                        e[6] += gms;
                    }
                }
                for ((c, d, label, h), (k, n)) in seg_agg(&s.segs) {
                    println!("S2SEGA {block} {c} {d} {label} {h:032x} {k} {n}");
                }
                println!(
                    "S2C CLASSES {block}: {}",
                    by.iter()
                        .map(|(c, v)| format!(
                            "{c}: {} groups, emitted {} replayed {} captured {} misfit {} | ms emitted {:.1} hit {:.1} | stripped {:.1} with digest {:.1} | encoded no hash {:.1} nothing encoded {:.1} | {:.1} MB encoded, {:.0} instructions, {:.0} marks",
                            v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11] / 1e6, v[12], v[13]
                        ))
                        .collect::<Vec<_>>()
                        .join(" | ")
                );
            }
            if std::env::var("S2_KEYS").is_ok_and(|v| v == "1") {
                // Change L, m1: per group its key's segments (name prefix: hash), and the whole
                // key's hash, for the key census.
                let n = s.group_ms.len();
                let keys = &s.keys[s.keys.len().saturating_sub(n)..];
                for (k, (&(g, c, _), key)) in s.group_ms.iter().zip(keys).enumerate() {
                    let fh = |t: &str| {
                        let mut h = Fh(0x4b, t.len() as u64);
                        for b in t.bytes() {
                            h.u(b as u64);
                        }
                        h.fin() as u64
                    };
                    let segs: Vec<String> = key
                        .split('|')
                        .map(|t| format!("{}:{:08x}", &t[..t.len().min(4)], fh(t) as u32))
                        .collect();
                    println!(
                        "S2C KEY {block} {k} {g} {c} {:016x} {} | {}",
                        fh(key),
                        segs.join(" "),
                        key.split('|').next().unwrap_or("")
                    );
                    // The key census of a K / C group no macro holds: the held key of its class
                    // nearest by equal segments, and each segment where the two differ.
                    let Some(m) = macros.as_ref() else { continue };
                    if !(c == 'K' || c == 'C') || m.recs.contains_key(key) {
                        continue;
                    }
                    let mine: Vec<&str> = key.split('|').collect();
                    let near = m
                        .recs
                        .keys()
                        .filter(|h| macro_key_class(h) == Some(c))
                        .map(|h| {
                            let theirs: Vec<&str> = h.split('|').collect();
                            let eq = mine.iter().zip(&theirs).filter(|(a, b)| a == b).count();
                            (eq, theirs)
                        })
                        .max_by_key(|x| x.0);
                    let Some((eq, theirs)) = near else {
                        println!("S2C MISS {block} {g} {c}: no held key of the class");
                        continue;
                    };
                    println!(
                        "S2C MISS {block} {g} {c}: {} segments, nearest held key {eq} equal ({} segments)",
                        mine.len(),
                        theirs.len()
                    );
                    let cut = |t: &str| t.chars().take(600).collect::<String>();
                    for i in 0..mine.len().max(theirs.len()) {
                        let (a, b) = (mine.get(i).copied(), theirs.get(i).copied());
                        if a != b {
                            println!(
                                "S2C MISS {block} {g} seg {i}: mine {:?} | held {:?}",
                                a.map(cut),
                                b.map(cut)
                            );
                        }
                    }
                }
            }
            walk_ms.push(s.total_ms);
            g_all += s.groups;
            g_emitted += s.groups - s.hits;
            println!(
                "S2C BLOCK {block}: programs {} leaves {leaves} | missing bodies {} ({new_instrs} instrs) {} | plan + walk + pages {all_ms:.1} ms (walk {:.1}: front {:.1} groups {:.1} tail {:.1} expand {:.1}) on {workers} thr | groups emitted {} of {} (captured {}) new digests {}{}",
                sch.len(),
                miss.len(),
                by.iter()
                    .map(|(l, n, i)| format!("{l}:{n}/{i}"))
                    .collect::<Vec<_>>()
                    .join(" "),
                s.total_ms,
                s.front_ms,
                s.groups_ms,
                s.tail_ms,
                s.expand_ms,
                s.groups - s.hits,
                s.groups,
                s.captured,
                s.new_digests,
                if miss.is_empty() { " CLOSED" } else { " OPEN" }
            );
            if with_v1 {
                let t = Instant::now();
                let v1: Vec<(u128, Vec<u64>)> = match &map {
                    None => schedule_of(elf, &st, &rom, &mask, false).expect("v1").per,
                    Some(m) => schedule_range_leaves(elf, &st, m, &rom, &mask)
                        .expect("v1 range leaves")
                        .0
                        .into_iter()
                        .flat_map(|d| d.per)
                        .collect(),
                };
                let v1_ms = t.elapsed().as_secs_f64() * 1e3;
                let mut eq = 0usize;
                let mut first = None;
                let mut i = 0usize;
                for w in &sch {
                    for k in 0..w.seg_body.len() {
                        let words = &w.words[w.word_off[k] as usize..w.word_off[k + 1] as usize];
                        match v1.get(i) {
                            Some((b, v)) if *b == w.seg_body[k] && v.as_slice() == words => eq += 1,
                            other => {
                                if first.is_none() {
                                    first = Some(format!(
                                        "leaf {i}: v1 {:x?} | walk {:x} {:?}",
                                        other.map(|o| (o.0, &o.1[..o.1.len().min(6)])),
                                        w.seg_body[k],
                                        &words[..words.len().min(6)]
                                    ));
                                }
                            }
                        }
                        i += 1;
                    }
                }
                let n = v1.len().max(i);
                if eq != n {
                    v1_fail += 1;
                }
                println!(
                    "S2C V1 {block}: leaves EQUAL {eq} / {n} {} (v1 {v1_ms:.0} ms){}",
                    if eq == n { "PASS" } else { "FAIL" },
                    first.map_or(String::new(), |f| format!(" first diff: {f}"))
                );
            }
        }
        if std::env::var("S2_USAGE").is_ok_and(|v| v == "1") {
            let n = closed + open;
            let r = rom.lock().unwrap();
            let mut sel: Vec<(u128, usize)> = usage
                .iter()
                .filter(|&(_, &k)| k * 20 >= n && k * 2 <= n)
                .map(|(&b, &k)| (b, k))
                .collect();
            sel.sort_by_key(|x| (x.1, x.0));
            for (b, k) in sel.iter().take(40) {
                let l = r.get(b).and_then(|x| x.as_ref()).map_or("?", |x| x.label);
                println!("S2C USAGE {b:032x} {l} used by {k} of {n} blocks");
            }
        }
        println!(
            "S2C SUMMARY jobs {} | closed {closed} open {open} errors {errors} range {range} v1 fails {v1_fail} | entries equal {ent_eq} differ {ent_diff} | groups emitted {g_emitted} of {g_all} ({:.1} %) | plan ms p50 {:.1} p90 {:.1} max {:.1} | walk ms on {workers} thr p50 {:.1} p90 {:.1} max {:.1} | plan + walk + pages ms p50 {:.1} p90 {:.1} max {:.1} | digests {} ROM held {}",
            tests.len(),
            100.0 * g_emitted as f64 / g_all.max(1) as f64,
            pct(&mut plan_ms.clone(), 0.5),
            pct(&mut plan_ms.clone(), 0.9),
            pct(&mut plan_ms, 1.0),
            pct(&mut walk_ms.clone(), 0.5),
            pct(&mut walk_ms.clone(), 0.9),
            pct(&mut walk_ms, 1.0),
            pct(&mut ms.clone(), 0.5),
            pct(&mut ms.clone(), 0.9),
            pct(&mut ms, 1.0),
            dmap.lock().unwrap().len(),
            rom.lock().unwrap().len(),
        );
    }

    /// A release macro of a group's confirmed record: its structure alone. `None` for a record that holds a
    /// fitted word.
    fn macro_of(mut r: GroupRec) -> Option<GroupRec> {
        let fitted = |x: &Rc| matches!(x, Rc::Aff(..));
        if r.runs.iter().any(|run| run.base.iter().any(fitted)) || r.front_reads.iter().any(fitted)
        {
            return None;
        }
        r.slots.clear();
        // The commit label of whichever group the sweep recorded, and whether it met another: no
        // walk that captures reads them, and the file is to be one whatever the sweep's order. A
        // walk that does not capture takes the record for no other label.
        (r.label, r.label_fixed) = (0, true);
        Some(r)
    }

    /// A macro library of `plan`'s own K, C and E groups, each recorded by two walks that agree, and the
    /// templates its records name.
    #[cfg(feature = "designb-v3")]
    pub(crate) fn macros_of(plan: &WhirBlockPlan) -> (Vec<u8>, std::collections::BTreeSet<u128>) {
        let (rom, dmap, memo, scratch) = Default::default();
        let mask = mult_mask();
        let ctx = Ctx {
            rom: &rom,
            dmap: &dmap,
            memo: &memo,
            mask: &mask,
            table: super::super::super::whir_block::lean_plan::release_table(plan.elf_bytes())
                .expect("a shape table"),
            scratch: &scratch,
            learn: true,
            lean: true,
            disk: Disk::None,
            capture: false,
            kc: KcWalk::Apart,
        };
        for _ in 0..2 {
            let mut st = Stats::default();
            let of = PartsOf::Closed;
            schedule_entries(
                &ctx,
                plan,
                of,
                &Default::default(),
                4,
                &mut st,
                None,
                usize::MAX,
            )
            .expect("a walk");
        }
        let mut recs: Vec<(String, GroupRec)> = Vec::new();
        for (key, state) in memo.into_inner().unwrap() {
            if let (Some(_), MemoState::Confirmed(rec)) = (macro_key_class(&key), state)
                && let Some(rec) = macro_of((*rec).clone())
            {
                recs.push((key, rec));
            }
        }
        recs.sort_by(|a, b| a.0.cmp(&b.0));
        assert!(!recs.is_empty(), "no K, C or E group");
        let runs = recs.iter().flat_map(|(_, r)| &r.runs);
        let named = runs.map(|r| r.body).collect();
        (macros_bytes(&recs), named)
    }

    /// The groups that `threads` threads take of `sizes` leaves each, in the order taken, under `span`; the
    /// thread that takes group `fails` panics. With the most leaves begun at once.
    fn taken(
        span: Span<'_>,
        sizes: &[usize],
        threads: usize,
        fails: Option<usize>,
    ) -> (Vec<usize>, usize) {
        let taking = Taking::new(span, sizes.to_vec());
        let (order, most) = (Mutex::new(Vec::new()), AtomicUsize::new(0));
        std::thread::scope(|s| {
            let work = || {
                while let Some(mut g) = taking.next() {
                    order.lock().unwrap().push(g.group);
                    most.fetch_max(taking.lock().begun_leaves, Ordering::SeqCst);
                    std::thread::yield_now();
                    assert!(Some(g.group) != fails, "failed by a test");
                    g.leaves = sizes[g.group];
                }
            };
            let all: Vec<_> = (0..threads).map(|_| s.spawn(work)).collect();
            let failed = all.into_iter().filter_map(|t| t.join().err()).count();
            assert_eq!(failed, usize::from(fails.is_some()));
        });
        let mut order = order.into_inner().unwrap();
        order.sort_unstable();
        (order, most.into_inner())
    }

    /// ★ A walk's threads take consecutive groups until the span has its leaves, one group at least and
    /// each once; no more leaves are begun at once than [`MOST_BEGUN`], but for a group larger than that
    /// alone; and a thread that panics keeps no other waiting.
    #[test]
    fn groups_are_taken_in_order_and_paced() {
        let some = |leaves| Span::Groups {
            from: 0,
            to: None,
            most: usize::MAX,
            leaves,
            at: None,
        };
        let sizes = vec![10; 40];
        for threads in [1, 8] {
            for (span, n) in [(some(1), 1), (some(100), 10), (some(usize::MAX), 40)] {
                let (order, _) = taken(span, &sizes, threads, None);
                assert_eq!(order, (0..n).collect::<Vec<_>>(), "{threads} threads");
            }
            let most = |most| taken(Span::Whole { most }, &sizes, threads, None).0.len();
            assert_eq!(most(400), 40);
            assert!((11..=10 + threads).contains(&most(100)), "{}", most(100));
        }
        let large = vec![
            MOST_BEGUN / 2,
            MOST_BEGUN * 2,
            MOST_BEGUN / 2,
            MOST_BEGUN / 2,
        ];
        for fails in [None, Some(1)] {
            let (order, most) = taken(Span::ALL, &large, 4, fails);
            assert_eq!(order, [0, 1, 2, 3]);
            assert_eq!(most, MOST_BEGUN * 2, "the large one alone");
        }
    }

    /// A K / C group's bundle record is taken only when it gives its lanes and states its macro's
    /// structure. Any other is named and the group's own capture is taken; under the full check it is held
    /// to the capture instead.
    #[cfg(feature = "parallel")]
    #[test]
    fn a_kc_record_that_does_not_fit_its_macro_leaves_the_capture() {
        let rec = kcclose::test_rec(10);
        let fits = super::super::super::kc_bundle::KcRecord {
            stream: rec.stream,
            addrs: rec.addrs,
            outputs: rec.outputs.clone(),
            consts: rec.slots.clone(),
            derived: Vec::new(),
        };
        let edits: [fn(&mut super::super::super::kc_bundle::KcRecord); 4] = [
            |r| r.stream[0] ^= 1,
            |r| r.addrs += 1,
            |r| r.outputs.push((1, 2)),
            |r| r.consts.push(0),
        ];
        let taken =
            |kr: super::super::super::kc_bundle::KcRecord, lanes: Result<(), String>, full| {
                let kr: &'static _ = Box::leak(Box::new(kr));
                kc_taken(
                    Some(([7; 32], kr, lanes.map(|()| kr.consts.clone()))),
                    &rec,
                    full,
                )
            };
        for full in [false, true] {
            assert!(matches!(kc_taken(None, &rec, full), KcTaken::Capture(None)));
            assert!(matches!(
                taken(fits.clone(), Ok(()), full),
                KcTaken::Record(d, lanes) if d == [7; 32] && lanes == rec.slots
            ));
        }
        for edit in edits {
            let mut kr = fits.clone();
            edit(&mut kr);
            assert!(matches!(
                taken(kr.clone(), Ok(()), false),
                KcTaken::Capture(Some((d, what))) if d == [7; 32] && what.contains("another structure")
            ));
            assert!(matches!(taken(kr, Ok(()), true), KcTaken::Held(_)));
        }
        let no_lanes = || Err("no lanes".to_string());
        assert!(matches!(
            taken(fits.clone(), no_lanes(), false),
            KcTaken::Capture(Some((_, what))) if what == "no lanes"
        ));
        assert!(matches!(taken(fits, no_lanes(), true), KcTaken::Held(_)));
    }

    /// What a first pass took for a group is its emission only when every leaf, size, bus output and read is:
    /// a second pass names the first leaf that is not, and the word.
    #[test]
    fn a_record_that_is_not_the_emission_is_named() {
        let own = kcclose::test_rec(10);
        let args = Args {
            label: 3,
            carried: vec![11, 12, 13],
            answers: Vec::new(),
            hinted_end: 0,
        };
        let differs =
            |taken: &GroupRec, slots: &[u64]| emission_difference(taken, slots, &own, &args, 1000);
        assert_eq!(differs(&own, &own.slots), None);
        // The literal lane: the group's one leaf of body 0xc, after ten repeats of two leaves.
        let (leaf, what) = differs(&own, &[43]).expect("another literal");
        assert_eq!(
            (leaf, what.as_str()),
            (Some(20), "leaf 20 of 27: word 0 is 43, emitted 42")
        );
        let (leaf, what) = differs(&own, &[]).expect("no literal");
        assert_eq!(
            (leaf, what.as_str()),
            (None, "0 literal lanes for 1 literal words")
        );
        let edits: [(fn(&mut GroupRec), Option<usize>, &str); 9] = [
            (|r| r.runs[0].body = 0xd, Some(0), "template"),
            (
                |r| r.runs[1].base[1] = Rc::Carried(1),
                Some(1),
                "word 1 is 12, emitted 13",
            ),
            (
                |r| r.runs[1].base[2] = Rc::Val(8),
                Some(1),
                "word 2 is 8, emitted 7",
            ),
            (|r| drop(r.runs.pop()), None, "26 leaves, emitted 27"),
            (|r| r.addrs += 1, None, "addresses"),
            (|r| r.b3 += 1, None, "hash rows"),
            (|r| r.outputs.push((1, 2)), None, "bus outputs"),
            (|r| r.unread.push(3), None, "unread selects"),
            (|r| r.front_reads.push(Rc::Answer(0)), None, "front reads"),
        ];
        for (edit, leaf, what) in edits {
            let mut taken = own.clone();
            edit(&mut taken);
            let (at, why) = differs(&taken, &own.slots).expect(what);
            assert!(at == leaf && why.contains(what), "{what}: {at:?} {why}");
        }
    }

    /// ★ A record is shared only when it is the first of its key in every field: one that differs
    /// anywhere stays its group's own, and the first stays the first.
    #[test]
    fn only_an_equal_record_is_shared() {
        let firsts = Mutex::new(HashMap::new());
        let of = |key: &'static str, edit: &dyn Fn(&mut GroupRec)| {
            let mut r = kcclose::test_rec(3);
            edit(&mut r);
            one_record(&firsts, key, r)
        };
        let (first, again) = of("a", &|_| {});
        assert!(!again);
        let edits: [&dyn Fn(&mut GroupRec); 13] = [
            &|r| r.runs[0].body ^= 1,
            &|r| r.runs[0].count += 1,
            &|r| r.runs[0].stride[0] ^= 1,
            &|r| r.runs[0].base[0] = Rc::Val(1 << 40),
            &|r| r.runs.truncate(1),
            &|r| r.addrs += 1,
            &|r| r.b3 += 1,
            &|r| r.b2 += 1,
            &|r| r.label_fixed ^= true,
            &|r| r.outputs.push((1, 2)),
            &|r| r.unread.push(u64::MAX),
            &|r| r.front_reads.push(Rc::Answer(9)),
            &|r| r.stream[31] ^= 1,
        ];
        for (i, edit) in edits.iter().enumerate() {
            let (r, again) = of("a", edit);
            assert!(!again && !Arc::ptr_eq(&r, &first), "edit {i}");
        }
        let (r, again) = of("a", &|_| {});
        assert!(again && Arc::ptr_eq(&r, &first));
        assert!(!of("another key", &|_| {}).1);
    }

    /// ★ Equal groups of a verifier's walk hold one record and one structure, each group its own literal
    /// lanes, and the walk's leaves are those of a walk whose groups hold a record each. With no body
    /// in any file every template is still taken from the walk: a shared record is an emitted one.
    #[cfg(feature = "designb-v3")]
    #[test]
    fn equal_groups_hold_one_record() {
        use super::super::tests::Spec;
        let elf = crate::lfm::output_slot::tests::digest_guest();
        let spec = Spec::Slot {
            cpu: 24,
            krnd: 0,
            ecdas: 0,
            h: 0,
            runtime: &[],
            private: 0,
        };
        let plan = super::super::verify::tests::plan_of_spec(&elf, &spec);
        let (rom, dmap, mask) = (Rom::default(), DMap::default(), mult_mask());
        let table = super::super::super::whir_block::lean_plan::release_table(plan.elf_bytes())
            .expect("a shape table");
        // `learn`: each group keeps the record it made.
        let walk = |learn: bool| {
            let (memo, scratch) = Default::default();
            let ctx = Ctx {
                rom: &rom,
                dmap: &dmap,
                memo: &memo,
                mask: &mask,
                table,
                scratch: &scratch,
                learn,
                lean: false,
                disk: Disk::None,
                capture: false,
                kc: KcWalk::Apart,
            };
            let mut st = Stats::default();
            let (held, facts, preps) = Default::default();
            let with = Some((&held, &facts, &preps));
            let of = PartsOf::Closed;
            let w = schedule_entries(
                &ctx,
                &plan,
                of,
                &Default::default(),
                4,
                &mut st,
                with,
                usize::MAX,
            )
            .expect("a walk");
            assert!(
                preps.lock().unwrap().is_empty(),
                "nothing kept for a later walk"
            );
            assert!(
                w.missing.is_empty() && w.local.is_some(),
                "every body is taken"
            );
            (w.v2.expect("the units"), st)
        };
        let ((one, st), (apart, own)) = (walk(false), walk(true));
        assert!(own.shared == 0 && own.hits == 0, "a record a group");
        let (parts, theirs) = (one.parts.as_ref().unwrap(), apart.parts.as_ref().unwrap());
        let by_rec: std::collections::HashSet<_> =
            parts.groups.iter().map(|g| Arc::as_ptr(&g.rec)).collect();
        assert_eq!(by_rec.len() + st.shared, parts.groups.len());
        assert!(st.shared >= 2, "three equal groups of CPU tables");
        let mut lanes_differ = false;
        for (i, a) in parts.groups.iter().enumerate() {
            assert!(a.cap.is_none() && a.rec.slots.is_empty());
            assert_eq!(a.slots(), theirs.groups[i].slots());
            for (j, b) in parts.groups.iter().enumerate().skip(i + 1) {
                if Arc::ptr_eq(&a.rec, &b.rec) {
                    assert!(Arc::ptr_eq(&one.preps[i], &one.preps[j]));
                    lanes_differ |= a.slots() != b.slots();
                }
            }
        }
        assert!(lanes_differ, "groups of one record with lanes of their own");
        let leaves = |p: &WalkParts| expand_parts(p, 4, &mut Stats::default());
        let n = same_leaves(&leaves(parts), &leaves(theirs)).expect("the same leaves");
        assert!(n > 0 && one.totals() == apart.totals());
    }

    /// Change L: the release macros of K and C groups from a release memo (`S2_MEMO`, the release
    /// sweep's confirmed records, [`sched2_memo_release`]): every record of a key of the classes
    /// `S2_MACRO_CLASSES` (default `C`; `KC` for both), its literal lanes dropped, written to
    /// `S2_MACRO_OUT` ([`macros_bytes`]) and read back ([`parse_macros`]). A record holding a fitted
    /// word is left out (named). `S2_MACRO_MUTATE` (`1-all`, `1-K`, `stream-all`, ..): a mutant for
    /// the refusal runs.
    #[test]
    #[ignore = "design B release macros: needs S2_MEMO and S2_MACRO_OUT; box CPU only"]
    fn sched2_macros_out() {
        let path = std::env::var("S2_MEMO").expect("S2_MEMO");
        let out = std::env::var("S2_MACRO_OUT").expect("S2_MACRO_OUT");
        let classes = std::env::var("S2_MACRO_CLASSES").unwrap_or_else(|_| "C".into());
        let ix = MemoIndex::open(&path).expect("the release memo");
        let mut keys: Vec<&String> = ix.idx.keys().collect();
        keys.sort();
        let mut recs: Vec<(String, GroupRec)> = Vec::new();
        for k in keys {
            let Some(c) = macro_key_class(k) else {
                continue;
            };
            if !classes.contains(c) {
                continue;
            }
            let r = ix.read(k).expect("a held key").expect("a record");
            let lanes = r.slots.len();
            let Some(r) = macro_of(r) else {
                println!(
                    "S2X LEFT OUT {c} (a fitted word): {}",
                    &k[..k.len().min(120)]
                );
                continue;
            };
            println!(
                "S2X MACRO {c}: {} runs, {} leaves, {} literal lanes dropped, {} addrs | {}..{}",
                r.runs.len(),
                r.leaves(),
                lanes,
                r.addrs,
                &k[..k.len().min(60)],
                &k[k.len().saturating_sub(48)..]
            );
            recs.push((k.clone(), r));
        }
        // `S2_MACRO_MUTATE`: mutants for the refusal runs. `1-all` / `1-<classes>`: every record's
        // (every record's of the named classes, e.g. `1-K`) first Own recipe + 1 (the premises
        // refuse two writers of one address, in the block that uses the record and in the
        // release's check of every record). `stream-all` / `stream-<classes>`: the same records'
        // structural stream digest, one bit flipped (no block's run fits it: every group of its
        // key is emitted). The records are always named: a verify reads only the ones its block
        // uses, so a run whose block VERIFIES under a `1-` mutant used none of them, tested
        // nothing and fails the gate.
        let mutate = std::env::var("S2_MACRO_MUTATE").unwrap_or_default();
        assert!(
            mutate.is_empty() || mutate.contains('-'),
            "S2_MACRO_MUTATE={mutate}: name the records, -all or -<classes>"
        );
        let (kind, scope) = mutate.split_once('-').unwrap_or((mutate.as_str(), ""));
        let picked: Vec<bool> = recs
            .iter()
            .map(|(k, _)| match scope {
                "" => false,
                "all" => true,
                classes => macro_key_class(k).is_some_and(|c| classes.contains(c)),
            })
            .collect();
        assert!(
            mutate.is_empty() || picked.contains(&true),
            "S2_MACRO_MUTATE={mutate}: no record"
        );
        for ((k, r), _) in recs.iter_mut().zip(&picked).filter(|(_, p)| **p) {
            match kind {
                "1" => {
                    let w = r.runs[0]
                        .base
                        .iter_mut()
                        .find(|x| matches!(x, Rc::Own(_)))
                        .expect("an Own recipe");
                    if let Rc::Own(o) = w {
                        *o += 1;
                    }
                    println!(
                        "S2X MUTANT: {}'s first Own recipe + 1",
                        &k[..k.len().min(60)]
                    );
                }
                "stream" => {
                    r.stream[0] ^= 1;
                    println!(
                        "S2X MUTANT: {}'s stream digest, one bit",
                        &k[..k.len().min(60)]
                    );
                }
                _ => {}
            }
        }
        let bytes = macros_bytes(&recs);
        std::fs::write(&out, &bytes).expect("write the macros");
        let m = parse_macros(&bytes).expect("the macros read back");
        assert_eq!(m.recs.len(), recs.len());
        println!(
            "S2X WROTE {} macros ({} bytes) to {out}, digest {}",
            recs.len(),
            bytes.len(),
            m.digest
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>()
        );
        // `S2_KEY_IN` + `S2_KEY_OUT`: the verifier key pinning these macros (a version-3 key).
        if let (Ok(kin), Ok(kout)) = (std::env::var("S2_KEY_IN"), std::env::var("S2_KEY_OUT")) {
            use super::super::super::verifier_key::VerifierKey;
            let k = VerifierKey::from_bytes(&std::fs::read(&kin).expect("the key file"))
                .expect("the verifier key")
                .with_designb_macros(m.digest);
            std::fs::write(&kout, k.to_bytes()).expect("write the pinned key");
            println!("S2X KEY {kin} pinned to these macros -> {kout}");
        }
    }

    /// The release key's group memo: the walk over the release sweep's synthetic statements
    /// (`release_specs`: every height `DBH_HEIGHTS`, default 0..=21, the block-like specs, their
    /// two-card forms; per refused all-kinds spec each kind alone) against the release ROM
    /// `S2_ROM`, with the ELF `S2_ELF`; `S2_SPEC_WORKERS` statements at once (default 8), each
    /// walked on `S2_WORKERS` threads (default 2). The confirmed records are written to
    /// `S2_MEMO_OUT` and read back (equal record for record).
    #[test]
    #[ignore = "design B release memo: needs S2_ROM, S2_ELF, S2_MEMO_OUT; box CPU only"]
    fn sched2_memo_release() {
        use super::super::tests::{Spec, mix_kinds, release_blocks, release_specs, spec_statement};
        let elf = std::fs::read(std::env::var("S2_ELF").expect("S2_ELF")).expect("elf");
        let out = std::env::var("S2_MEMO_OUT").expect("S2_MEMO_OUT");
        let env_n = |k: &str, d: usize| {
            std::env::var(k)
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(d)
        };
        let (spec_workers, walk_workers) = (env_n("S2_SPEC_WORKERS", 8), env_n("S2_WORKERS", 2));
        let heights: Vec<usize> = std::env::var("DBH_HEIGHTS")
            .ok()
            .map(|v| v.split(',').map(|x| x.trim().parse().unwrap()).collect())
            .unwrap_or_else(|| (0..=21).collect());
        let mask = mult_mask();
        let loaded = super::super::tests::load_rom(&std::env::var("S2_ROM").expect("S2_ROM"))
            .expect("a release ROM");
        let release: std::collections::HashSet<u128> = loaded.keys().copied().collect();
        let rom: Rom = Mutex::new(loaded);
        let dmap: DMap = Mutex::new(IdMap::default());
        let memo: Memo = Mutex::new(HashMap::new());
        // `S2_FILTER_JOBS`: write only the records these jobs' groups would use (their keys
        // from a walk of each); every confirmed record is still counted.
        let only = std::env::var("S2_FILTER_JOBS").ok().map(|f| {
            let jobs = super::super::tests::read_jobs_from(&f);
            let fm: Memo = Mutex::new(HashMap::new());
            let fd: DMap = Mutex::new(IdMap::default());
            let fs = Mutex::new(Vec::new());
            let ft: &'static ShapeTable = Box::leak(Box::new(
                ShapeTable::from_release(&elf).expect("shape table"),
            ));
            let ctx = Ctx {
                rom: &rom,
                dmap: &fd,
                memo: &fm,
                mask: &mask,
                table: ft,
                scratch: &fs,
                learn: false,
                lean: false,
                disk: Disk::None,
                capture: false,
                kc: Default::default(),
            };
            let mut keys = std::collections::HashSet::new();
            for (_, _, proof) in &jobs {
                let (st, map) = super::super::tests::statement_and_map(std::path::Path::new(proof));
                let mut s = Stats::default();
                let _ = schedule(&ctx, &elf, &st, map.as_ref(), &release, 12, &mut s);
                keys.extend(s.keys);
            }
            println!(
                "S2M FILTER {} jobs: {} distinct group keys",
                jobs.len(),
                keys.len()
            );
            keys
        });
        // `S2_MEMO_CLASSES=KC`: write only K and C groups' records (the release macros' source).
        let store = MemoStore::create(&out, only)
            .expect("the memo file")
            .with_classes(std::env::var("S2_MEMO_CLASSES").ok());
        let scratch = Mutex::new(Vec::new());
        let table: &'static ShapeTable = Box::leak(Box::new(
            ShapeTable::from_release(&elf).expect("shape table"),
        ));
        // The release key's prepared roots: the ELF's canonical stacks, then every stack the
        // sweep's statements state (the two-card page-group orders), by their inputs.
        let key = Mutex::new(
            super::super::super::verifier_key::VerifierKey::from_elf(&elf).expect("the key"),
        );
        let t0 = Instant::now();
        let run = |specs: &[Spec]| -> (usize, Vec<Spec>, usize, usize, Vec<u128>) {
            let next = AtomicUsize::new(0);
            let acc = Mutex::new((
                0usize,
                Vec::<Spec>::new(),
                0usize,
                0usize,
                Vec::<u128>::new(),
            ));
            std::thread::scope(|sc| {
                for _ in 0..spec_workers {
                    sc.spawn(|| {
                        let ctx = Ctx {
                            rom: &rom,
                            dmap: &dmap,
                            memo: &memo,
                            mask: &mask,
                            table,
                            scratch: &scratch,
                            learn: true,
                            lean: true,
                            disk: Disk::Write(&store),
                            capture: false,
                            kc: Default::default(),
                        };
                        loop {
                            let i = next.fetch_add(1, Ordering::SeqCst);
                            if i >= specs.len() {
                                break;
                            }
                            let spec = &specs[i];
                            let mut s = Stats::default();
                            let r = spec_statement(&elf, spec).and_then(|st| {
                                let map = match spec {
                                    Spec::Two(_) => {
                                        Some(super::super::tests::two_card_map(st.groups.len())?)
                                    }
                                    _ => None,
                                };
                                schedule_from(
                                    &ctx,
                                    &elf,
                                    &st,
                                    map.as_ref(),
                                    super::super::super::whir_block::PreparedRootsFrom::Verifier(
                                        super::super::super::verifier_key::KeyMode::CaptureInputs(
                                            &key,
                                        ),
                                    ),
                                    &release,
                                    walk_workers,
                                    &mut s,
                                )
                            });
                            let mut a = acc.lock().unwrap();
                            match r {
                                Ok(ws) => {
                                    for ((c, d, label, h), (k, n)) in seg_agg(&s.segs) {
                                        println!(
                                            "S2SEGA sweep{i} {c} {d} {label} {h:032x} {k} {n}"
                                        );
                                    }
                                    a.0 += 1;
                                    a.2 += s.groups;
                                    a.3 += s.hits;
                                    for w in ws {
                                        a.4.extend(w.missing);
                                    }
                                }
                                Err(e) => {
                                    println!(
                                        "S2M REFUSED {spec:?}: {}",
                                        e.chars().take(200).collect::<String>()
                                    );
                                    a.1.push(spec.clone());
                                }
                            }
                        }
                    });
                }
            });
            acc.into_inner().unwrap()
        };
        let specs = release_specs(&heights, &release_blocks());
        let (ok, refused, groups, hits, mut missing) = run(&specs);
        let mut again: Vec<Spec> = Vec::new();
        for r in &refused {
            if let Spec::All { h, alone } = *r {
                for k in mix_kinds() {
                    again.push(Spec::Kind { kind: k, h, alone });
                }
            }
        }
        let (ok2, refused2, groups2, hits2, missing2) = run(&again);
        missing.extend(missing2);
        missing.sort_unstable();
        missing.dedup();
        let m = memo.lock().unwrap();
        let (mut one, mut conf, mut inc) = (0, 0, 0);
        for v in m.values() {
            match v {
                MemoState::One(_) | MemoState::Seen(..) => one += 1,
                MemoState::Confirmed(_) | MemoState::Stored(_) => conf += 1,
                MemoState::Inconsistent => inc += 1,
            }
        }
        let key = key.into_inner().unwrap();
        let key_out = format!("{out}.key");
        std::fs::write(&key_out, key.to_bytes()).expect("write the key");
        println!(
            "S2M KEY {} prepared stacks written to {key_out}",
            key.stack_count()
        );
        let (saved, bytes) = store.finish().expect("write the memo index");
        let (all_records, all_bytes) = store.counted();
        println!(
            "S2M MEMO every confirmed record: {all_records}, {:.1} MB (written {saved}, {:.1} MB)",
            all_bytes as f64 / 1e6,
            bytes as f64 / 1e6
        );
        // Read back: every stored key is in the index, and its first record parses.
        let back = MemoIndex::open(&out).expect("read the memo index back");
        let stored = m
            .iter()
            .filter(|(_, v)| matches!(v, MemoState::Stored(_)))
            .count();
        let first = m
            .iter()
            .find(|(_, v)| matches!(v, MemoState::Stored(_)))
            .map(|(k, _)| k.clone());
        let same = back.len() == saved
            && stored == all_records
            && m.iter()
                .filter(|(_, v)| matches!(v, MemoState::Stored(_)))
                .filter(|(k, _)| store.writes(k))
                .all(|(k, _)| back.has(k))
            && first
                .filter(|k| back.has(k))
                .is_none_or(|k| back.read(&k).is_some_and(|r| r.is_ok()));
        println!(
            "S2M SUMMARY specs {} ok {ok} refused {} | phase 2 {} ok {ok2} refused {} | groups {} hits {} | ROM misses {} | memo keys: one {one} confirmed {conf} inconsistent {inc} | written {saved} records {:.1} MB, read back {} | {:.0} s on {spec_workers} x {walk_workers}",
            specs.len(),
            refused.len(),
            again.len(),
            refused2.len(),
            groups + groups2,
            hits + hits2,
            missing.len(),
            bytes as f64 / 1e6,
            if same { "EQUAL" } else { "DIFFERS" },
            t0.elapsed().as_secs_f64(),
        );
        assert!(same, "the memo file does not read back");
    }

    /// What a gate of shared macros counts a walked group as.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum GateGroup {
        /// Its record captured it.
        Captured,
        /// Of a class that takes records, and the library holds none for it.
        NoRecord,
        /// Its record stands beside a K or C group that the admission leaves to the full emission.
        NotAdmitted,
        /// Its record was tried and does not fit it.
        Misfit,
        /// Its record was not tried, and nothing says why.
        Emitted,
        /// Of a class that takes no record, whether the library holds one or not.
        OtherClass,
    }

    impl GateGroup {
        const ALL: [Self; 6] = [
            Self::Captured,
            Self::NoRecord,
            Self::NotAdmitted,
            Self::Misfit,
            Self::Emitted,
            Self::OtherClass,
        ];

        fn name(self) -> &'static str {
            match self {
                Self::Captured => "captured",
                Self::NoRecord => "without a record",
                Self::NotAdmitted => "not admitted",
                Self::Misfit => "misfits",
                Self::Emitted => "emitted beside their record",
                Self::OtherClass => "of a class that takes none",
            }
        }

        /// The group of key `key` and class `class`, by what its own walk did with it
        /// ([`Stats::group_how`]). A group takes records when it is of a macro's class, or holds a kind
        /// whose values are the table's own (the walk's rule for an instance group; the gate has no
        /// piece library, which would take the F, W and P groups).
        fn of(key: &str, class: char, has_record: bool, how: u8) -> Self {
            let own_values = || {
                let kinds = key.split('|').next().unwrap_or("").split(';');
                kinds
                    .map(|t| t.split('/').next())
                    .any(|k| matches!(k, Some("CPU" | "REGISTER" | "PAGE_W" | "PAGE_Z" | "PAGE_P")))
            };
            match (has_record, how) {
                (true, 2) => Self::Captured,
                (true, 3) => Self::Misfit,
                _ if !(matches!(class, 'K' | 'C' | 'E') || own_values()) => Self::OtherClass,
                (false, _) => Self::NoRecord,
                (true, _) if matches!(class, 'K' | 'C') => Self::NotAdmitted,
                (true, _) => Self::Emitted,
            }
        }
    }

    /// ★ A guest is counted as a user of a record only where the record captured one of its groups: not
    /// for a group the admission leaves out, nor for one that does not fit.
    #[test]
    fn a_macro_gate_counts_a_guest_by_its_captures_alone() {
        use GateGroup::*;
        for (key, class, has_record, how, want) in [
            ("KECCAK_RND/1|x", 'K', true, 2, Captured),
            ("KECCAK_RND/1|x", 'K', true, 0, NotAdmitted),
            ("KECCAK_RND/1|x", 'K', true, 3, Misfit),
            ("KECCAK_RND/1|x", 'K', false, 0, NoRecord),
            ("ECDAS/1|x", 'E', true, 0, Emitted),
            ("LT/1;CPU/2|x", 'F', true, 0, Emitted),
            ("LT/1;CPU/2|x", 'F', true, 2, Captured),
            ("LT/1|CPU/2", 'F', true, 0, OtherClass),
            ("LT/1|x", 'W', false, 0, OtherClass),
        ] {
            let got = GateGroup::of(key, class, has_record, how);
            assert_eq!(got, want, "{key} {class} {has_record} {how}");
        }
    }

    /// ★ The gate of a macro library shared by programs. The synthetic statements of the release sweep
    /// (`DBH_HEIGHTS`, `DBH_BLOCKS`, `DBH_TWO`, as [`sched2_memo_release`]) under each guest of
    /// `S2_ELFS` (paths, `:` between them; two at least, which must differ) are walked as a verify
    /// walks them, the groups captured by the macros `S2_MACROS` over the ROM `S2_ROM`, and every
    /// walk's leaves are held to its full emission's. A guest uses a record only where the record
    /// captured one of its groups in a walk that equalled its full emission ([`GateGroup`]). Fails on a
    /// difference, on a group that has a record and does not fit it, and unless two guests use every
    /// record. `S2_MACROS_OUT`: where to write the library when the gate passes; nothing is written
    /// there on any failure. `S2_MACROS_KEEP`: where to write the records that two guests use when the
    /// others are all that failed, for a gate of their own.
    #[test]
    #[ignore = "the shared macros' gate: needs S2_ROM, S2_MACROS and S2_ELFS; box CPU only"]
    fn a_shared_macro_library_serves_two_programs() {
        use super::super::tests::{release_blocks, release_specs, spec_statement, two_card_map};
        use std::collections::{BTreeMap, BTreeSet};
        let env = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("{k}"));
        let count = |k: &str, d| std::env::var(k).map_or(d, |v| v.parse().expect(k));
        let (spec_workers, walk_workers) = (count("S2_SPEC_WORKERS", 4), count("S2_WORKERS", 3));
        let heights: Vec<usize> = std::env::var("DBH_HEIGHTS").map_or_else(
            |_| (0..=21).collect(),
            |v| v.split(',').map(|x| x.trim().parse().unwrap()).collect(),
        );
        let [out, keep] = ["S2_MACROS_OUT", "S2_MACROS_KEEP"].map(|k| std::env::var(k).ok());
        let at = |p: &Option<String>| p.as_ref().map(|p| std::path::absolute(p).expect("a path"));
        assert!(
            out.is_none() || at(&out) != at(&keep),
            "S2_MACROS_OUT and S2_MACROS_KEEP name one file"
        );
        let loaded = super::super::tests::load_rom(&env("S2_ROM")).expect("a release ROM");
        let release: std::collections::HashSet<u128> = loaded.keys().copied().collect();
        let rom: Rom = Mutex::new(loaded);
        let file = MacroFile::open_path(&env("S2_MACROS")).expect("macros");
        file.check_records().expect("the records' digests");
        let guests: Vec<Vec<u8>> = env("S2_ELFS")
            .split(':')
            .map(|p| std::fs::read(p).expect("a guest"))
            .collect();
        let distinct: BTreeSet<&[u8]> = guests.iter().map(|g| &g[..]).collect();
        assert!(
            distinct.len() == guests.len() && guests.len() >= 2,
            "two guests"
        );
        super::super::FULL_CHECK.store(true, Ordering::SeqCst);
        // Each record's guests, with the groups of each that it captured.
        let met: Mutex<BTreeMap<String, BTreeMap<usize, usize>>> = Default::default();
        let mut failed: Vec<String> = Vec::new();
        let specs = release_specs(&heights, &release_blocks());
        for (g, elf) in guests.iter().enumerate() {
            let table: &'static ShapeTable = Box::leak(Box::new(
                ShapeTable::from_release(elf).expect("shape table"),
            ));
            let key = Mutex::new(
                super::super::super::verifier_key::VerifierKey::from_elf(elf).expect("the key"),
            );
            let (dmap, memo, scratch) = Default::default();
            let mask = mult_mask();
            let next = AtomicUsize::new(0);
            let totals = Mutex::new([0usize; 8]);
            let wrong = Mutex::new(Vec::new());
            // The layouts of level 1's constants met: each one's groups and its first statement.
            let layouts: Mutex<BTreeMap<String, (usize, String)>> = Default::default();
            std::thread::scope(|sc| {
                for _ in 0..spec_workers {
                    sc.spawn(|| {
                        let ctx = Ctx {
                            rom: &rom,
                            dmap: &dmap,
                            memo: &memo,
                            mask: &mask,
                            table,
                            scratch: &scratch,
                            learn: false,
                            lean: false,
                            disk: Disk::Macros(&file),
                            capture: true,
                            kc: Default::default(),
                        };
                        while let Some(spec) = specs.get(next.fetch_add(1, Ordering::SeqCst)) {
                            let mut st = Stats::default();
                            let walked = spec_statement(elf, spec).and_then(|statement| {
                                use super::super::super::levels::level_plan_with;
                                use super::super::super::verifier_key::KeyMode;
                                use super::super::super::whir_block::PreparedRootsFrom;
                                use super::super::super::whir_block::s2::SHAPES;
                                let format = crate::block_whir::BlockFormat::DEFAULT;
                                let opts = super::super::super::proof::block_base_options_under(
                                    &format.zf,
                                );
                                let two = matches!(spec, super::super::tests::Spec::Two(_));
                                let map = two
                                    .then(|| two_card_map(statement.groups.len()))
                                    .transpose()?;
                                let from =
                                    PreparedRootsFrom::Verifier(KeyMode::CaptureInputs(&key));
                                SHAPES.with(|s| s.set(Some(table)));
                                let (elf, view) = (elf.as_slice().into(), statement.view());
                                let plan = match &map {
                                    None => level_plan_with(
                                        elf, &opts, &format, view, from, None, false,
                                    ),
                                    Some(m) => {
                                        super::super::super::cluster_levels::cluster_plan_from(
                                            elf,
                                            &opts,
                                            &format,
                                            view,
                                            from,
                                            Some(m),
                                        )
                                    }
                                };
                                SHAPES.with(|s| s.set(None));
                                let plan = plan?;
                                let leaves = map.as_ref().map_or(1, |m| m.num_leaves());
                                let mut classes = Vec::new();
                                for k in 0..leaves {
                                    let of = match leaves {
                                        1 => PartsOf::Closed,
                                        _ => PartsOf::Leaf(k),
                                    };
                                    let groups = plan.s2_groups_of(of)?;
                                    classes.extend(plan.group_classes_of(&groups));
                                    schedule_entries(
                                        &ctx,
                                        &plan,
                                        of,
                                        &release,
                                        walk_workers,
                                        &mut st,
                                        None,
                                        usize::MAX,
                                    )?;
                                }
                                Ok(classes)
                            });
                            let classes = match walked {
                                Ok(classes) => classes,
                                Err(e) => {
                                    let e: String = e.chars().take(300).collect();
                                    wrong.lock().unwrap().push(format!("{spec:?}: {e}"));
                                    continue;
                                }
                            };
                            assert_eq!(st.keys.len(), classes.len());
                            assert_eq!(st.keys.len(), st.group_how.len());
                            let groups: Vec<(&String, GateGroup)> = st
                                .keys
                                .iter()
                                .zip(&classes)
                                .zip(&st.group_how)
                                .map(|((k, &c), &how)| {
                                    (k, GateGroup::of(k, c, file.recs.contains_key(k), how))
                                })
                                .collect();
                            let n = |x| groups.iter().filter(|g| g.1 == x).count();
                            // The walk's own counters say the same.
                            let captured = n(GateGroup::Captured) == st.captured;
                            let admitted = n(GateGroup::NotAdmitted) <= st.kc_ineligible;
                            if !captured
                                || !admitted
                                || n(GateGroup::Misfit) + st.capture_mismatch > 0
                                || n(GateGroup::Emitted) > 0
                            {
                                wrong.lock().unwrap().push(format!(
                                    "{spec:?}: {} groups captured (the walk's count {}), {} not \
                                     admitted (of {}), {} misfits ({}), {} emitted beside their record",
                                    n(GateGroup::Captured),
                                    st.captured,
                                    n(GateGroup::NotAdmitted),
                                    st.kc_ineligible,
                                    n(GateGroup::Misfit),
                                    st.capture_mismatch,
                                    n(GateGroup::Emitted),
                                ));
                                continue;
                            }
                            for k in &st.keys {
                                let layout = k.rsplit('|').next().unwrap_or("").to_string();
                                let mut l = layouts.lock().unwrap();
                                l.entry(layout)
                                    .or_insert_with(|| (0, format!("{spec:?}")))
                                    .0 += 1;
                            }
                            let mut t = totals.lock().unwrap();
                            t[0] += 1;
                            // Of every leaf: the walk's own count is the last leaf's.
                            t[1] += groups.len();
                            for (at, x) in GateGroup::ALL.into_iter().enumerate() {
                                t[2 + at] += n(x);
                            }
                            let mut met = met.lock().unwrap();
                            for (k, _) in groups.iter().filter(|g| g.1 == GateGroup::Captured) {
                                let guests = met.entry((*k).clone()).or_default();
                                *guests.entry(g).or_default() += 1;
                            }
                        }
                    });
                }
            });
            let [walks, groups, rest @ ..] = totals.into_inner().unwrap();
            println!(
                "S2G guest {g}: {walks} statements equal to their full emission, {groups} groups: {}",
                (GateGroup::ALL.iter().zip(rest))
                    .map(|(x, n)| format!("{n} {}", x.name()))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            for (layout, (n, first)) in layouts.into_inner().unwrap() {
                println!("S2G guest {g}: layout {layout}: {n} groups, first in {first}");
            }
            failed.extend(
                wrong
                    .into_inner()
                    .unwrap()
                    .into_iter()
                    .map(|w| format!("guest {g}: {w}")),
            );
        }
        let met = met.into_inner().unwrap();
        let by = |n: usize| {
            file.keys()
                .filter(|k| met.get(*k).map_or(0, BTreeMap::len) == n)
                .collect::<Vec<_>>()
        };
        for n in 0..2 {
            for k in by(n) {
                println!(
                    "S2G used by {n} guests (guest: groups {:?}): {}..{}",
                    met.get(k).unwrap_or(&BTreeMap::new()),
                    &k[..40],
                    &k[k.len() - 40..]
                );
            }
        }
        for g in 0..guests.len() {
            let alone = |m: &&BTreeMap<usize, usize>| m.len() == 1;
            let lost: usize = met.values().filter(alone).filter_map(|m| m.get(&g)).sum();
            println!("S2G guest {g}: {lost} groups captured by a record no other guest uses");
        }
        for f in &failed {
            println!("S2G WRONG {f}");
        }
        let short = by(0).len() + by(1).len();
        // `S2_MACROS_OUT`: the library itself, once the gate passes on it. `S2_MACROS_KEEP`: the records
        // two guests used, for a gate of their own, of a library that failed for no other reason. So a
        // shortfall of coverage writes it and still fails, on purpose: it is not a library that passed.
        let pass = short == 0 && failed.is_empty();
        if let (Some(out), false) = (&out, pass) {
            println!("S2G NOT WRITTEN {out}: the gate fails");
        }
        let keep = keep.filter(|_| failed.is_empty());
        for out in keep.into_iter().chain(out.filter(|_| pass)) {
            let mut kept: Vec<(String, GroupRec)> = (2..=guests.len())
                .flat_map(by)
                .map(|k| {
                    let rec = file.get(k).expect("held").expect("a record");
                    (k.to_string(), (*rec).clone())
                })
                .collect();
            kept.sort_by(|a, b| a.0.cmp(&b.0));
            std::fs::write(&out, macros_bytes(&kept)).expect("write the kept records");
            println!("S2G WROTE {} records to {out}", kept.len());
        }
        println!(
            "S2G SUMMARY records {} used by two guests or more {} | wrong {} | {}",
            file.len(),
            file.len() - short,
            failed.len(),
            if short == 0 && failed.is_empty() {
                "PASS"
            } else {
                "FAIL"
            }
        );
        assert!(short == 0 && failed.is_empty());
    }

    /// The plan's parts (`take_plan_split`: frame, local lookups, prepared stacks, group costs,
    /// local receivers, probes) with the prepared roots committed, then given (as a key holds
    /// them), and the walk; the RSS split (`VmRSS` after the ROM, after each block; the memo's
    /// and the digest map's heap bytes). `S2_JOBS`, `S2_ROM`, `S2_WORKERS` (12), `S2_REPS` (3).
    #[test]
    #[ignore = "design B plan parts: needs S2_JOBS and S2_ROM; box CPU only"]
    fn sched2_plan_parts() {
        fn rss_mb() -> f64 {
            std::fs::read_to_string("/proc/self/status")
                .ok()
                .and_then(|s| {
                    s.lines()
                        .find(|l| l.starts_with("VmRSS:"))
                        .and_then(|l| l.split_whitespace().nth(1)?.parse::<f64>().ok())
                })
                .unwrap_or(0.0)
                / 1024.0
        }
        let tests =
            super::super::tests::read_jobs_from(&std::env::var("S2_JOBS").expect("S2_JOBS"));
        let env_n = |k: &str, d: usize| {
            std::env::var(k)
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(d)
        };
        let (workers, reps) = (env_n("S2_WORKERS", 12), env_n("S2_REPS", 3));
        let mask = mult_mask();
        let r0 = rss_mb();
        let loaded = super::super::tests::load_rom(&std::env::var("S2_ROM").expect("S2_ROM"))
            .expect("a release ROM");
        let release: std::collections::HashSet<u128> = loaded.keys().copied().collect();
        let rom: Rom = Mutex::new(loaded);
        println!("S2P RSS start {r0:.0} MB, after the ROM {:.0} MB", rss_mb());
        let dmap: DMap = Mutex::new(IdMap::default());
        let memo: Memo = Mutex::new(HashMap::new());
        let scratch = Mutex::new(Vec::new());
        // The release key's prepared roots (the ELF's canonical stacks, by their inputs).
        let t = Instant::now();
        let key = super::super::super::verifier_key::VerifierKey::from_elf(
            &std::fs::read(&tests[0].1).expect("elf"),
        )
        .expect("the release key");
        println!(
            "S2P KEY {} prepared stacks committed from the ELF in {:.0} ms ({} bytes)",
            key.stack_count(),
            t.elapsed().as_secs_f64() * 1e3,
            key.to_bytes().len()
        );
        let split_line = |sp: Option<[f64; 6]>| {
            sp.map_or("-".to_string(), |v| {
                format!(
                    "frame {:.0} local {:.0} prepared {:.0} costs {:.0} receivers {:.0} probes {:.0}",
                    v[0] * 1e3,
                    v[1] * 1e3,
                    v[2] * 1e3,
                    v[3] * 1e3,
                    v[4] * 1e3,
                    v[5] * 1e3
                )
            })
        };
        for (block, elf_path, proof) in &tests {
            let elf = std::fs::read(elf_path).expect("elf");
            let table: &'static ShapeTable = Box::leak(Box::new(
                ShapeTable::from_release(&elf).expect("shape table"),
            ));
            let (st, map) = super::super::tests::statement_and_map(std::path::Path::new(proof));
            let ctx = Ctx {
                rom: &rom,
                dmap: &dmap,
                memo: &memo,
                mask: &mask,
                table,
                scratch: &scratch,
                learn: true,
                lean: false,
                disk: Disk::None,
                capture: false,
                kc: Default::default(),
            };
            // Roots committed (today's verifier), best of `reps`.
            let mut commit = (f64::MAX, None);
            let mut roots: Vec<(usize, Vec<multilinear::whir_commit::Commitment>)> = Vec::new();
            let mut costs: Vec<usize> = Vec::new();
            for _ in 0..reps {
                let t = Instant::now();
                let plan = plan_of(&elf, &st).expect("plan");
                let ms = t.elapsed().as_secs_f64() * 1e3;
                let sp = super::super::super::whir_block::take_plan_split();
                if ms < commit.0 {
                    commit = (ms, sp);
                }
                roots = plan
                    .prepared()
                    .iter()
                    .map(|p| (p.group, p.roots.clone()))
                    .collect();
                costs = plan.costs().to_vec();
            }
            // Roots given (a key lookup), best of `reps`; then the walk on that plan.
            let mut given = (f64::MAX, None);
            let mut walk = f64::MAX;
            for _ in 0..reps {
                let mut s = Stats::default();
                let t = Instant::now();
                let r = schedule_with_roots(
                    &ctx,
                    &elf,
                    &st,
                    map.as_ref(),
                    Some(&roots),
                    &release,
                    workers,
                    &mut s,
                );
                let all = t.elapsed().as_secs_f64() * 1e3;
                let sp = super::super::super::whir_block::take_plan_split();
                let n = r.map(|w| w.len()).unwrap_or(0);
                if s.plan_ms < given.0 {
                    given = (s.plan_ms, sp);
                }
                walk = walk.min(all - s.plan_ms);
                let _ = n;
            }
            // Roots read from the key by inputs (strict: a miss is refused), best of `reps`.
            let mut keyed = (f64::MAX, None);
            let mut costs_split = None;
            let mut key_line = String::new();
            for _ in 0..reps {
                let mut s = Stats::default();
                let r = schedule_keyed(
                    &ctx,
                    &elf,
                    &st,
                    map.as_ref(),
                    &key,
                    &release,
                    workers,
                    &mut s,
                );
                let sp = super::super::super::whir_block::take_plan_split();
                let cs = super::super::super::whir_block::take_costs_split();
                match r {
                    Ok(_) => {
                        if s.plan_ms < keyed.0 {
                            keyed = (s.plan_ms, sp);
                            costs_split = cs;
                        }
                    }
                    Err(e) => {
                        key_line = format!(
                            " | KEY REFUSED: {}",
                            e.chars().take(300).collect::<String>()
                        );
                        break;
                    }
                }
            }
            // The key's roots against the committed ones.
            let key_roots = if key_line.is_empty() {
                let from = super::super::super::whir_block::PreparedRootsFrom::Verifier(
                    super::super::super::verifier_key::KeyMode::Strict(&key),
                );
                let format = crate::block_whir::BlockFormat::DEFAULT;
                let opts = super::super::super::proof::block_base_options_under(&format.zf);
                super::super::super::whir_block::s2::SHAPES.with(|s| s.set(Some(table)));
                let plan = super::super::super::levels::level_plan_with(
                    elf.as_slice().into(),
                    &opts,
                    &format,
                    st.view(),
                    from,
                    None,
                    false,
                )
                .expect("the keyed plan");
                super::super::super::whir_block::s2::SHAPES.with(|s| s.set(None));
                let kr: Vec<(usize, Vec<multilinear::whir_commit::Commitment>)> = plan
                    .prepared()
                    .iter()
                    .map(|p| (p.group, p.roots.clone()))
                    .collect();
                match (kr == roots, plan.costs() == costs.as_slice()) {
                    (true, true) => "EQUAL, group costs (order) EQUAL",
                    (true, false) => "EQUAL, group costs DIFFER",
                    (false, _) => "DIFFER",
                }
            } else {
                "-"
            };
            let (mn, mb) = memo_bytes(&memo.lock().unwrap());
            let dn = dmap.lock().unwrap().len();
            println!(
                "S2P BLOCK {block}: plan COMMIT {:.1} ms ({}) | plan GIVEN {:.1} ms ({}) | plan KEY {:.1} ms ({}; costs = shapes + class keys {:.0}, class splits {:.0}, cost sums {:.0}) roots vs committed {key_roots}{key_line} | walk + pages {walk:.1} ms on {workers} thr | prepared stacks {} | RSS {:.0} MB: memo {mn} records {:.0} MB, digest map {dn} ({:.1} MB)",
                commit.0,
                split_line(commit.1),
                given.0,
                split_line(given.1),
                keyed.0,
                split_line(keyed.1),
                costs_split.map_or(0.0, |c| c[0] * 1e3),
                costs_split.map_or(0.0, |c| c[1] * 1e3),
                costs_split.map_or(0.0, |c| c[2] * 1e3),
                roots.len(),
                rss_mb(),
                mb as f64 / 1e6,
                dn as f64 * 48.0 / 1e6,
            );
        }
    }
}
