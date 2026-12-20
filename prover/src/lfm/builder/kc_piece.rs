//! The builder side of the body crate's pieces ([`kc_body::piece`]): a pinned body run and
//! recorded as a template, or (in a stripped run) replayed from one.
//!
//! A builder takes pieces only once a release library is set on it ([`LfmBuilder::set_pieces`]);
//! without one every piece runs its body as before and nothing of this module is reached, so the
//! default emission, its stream digest and every pin are unchanged.
//!
//! The lookup key of a call is exact (no hash decides a hit): the piece's label, plan words and
//! pooled constants by value, its ports' structure words and per-kind counts, the pattern of its
//! port addresses (which port repeats an earlier one, which follows its predecessor), and the
//! builder's pool mode. A template holds what a stripped run of the body does to the builder: its
//! address and instruction counts, its cap tables, and its out-wires as own offsets, ports or
//! release constants. A template is replayed only when a full (not stripped) run recorded it and
//! checked it: no literal, hint or public row, no fresh or interned constant, no seal inside, and
//! every read below its own rows a port, the zero cell or a release constant. Two records of one
//! key must agree; a key whose records differ is never replayed.
//!
//! Under a library the structural stream digest takes a piece as one item (its key and its ports
//! named as operands) in place of its body's instructions and marks, on the recording run as on
//! the replay: a format change of the digest that only a builder with a library makes.

use std::collections::HashMap;

use kc_body::ConstUse;
use kc_body::piece::{PieceKey, PieceOut, Ports, Wires};
use math::field::traits::IsPrimeField;

use super::super::word::ext_word;
use super::{Addr, Bit, Cell, Ext, Felt, Instr, LfmBuilder, census_hook};
use crate::tables::types::{FE, FEE, GoldilocksField};

/// How a builder takes its pieces: the release library's choice, never an environment word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PieceMode {
    /// Run every body and record its template (checked against an earlier record of its key).
    Full,
    /// A stripped run takes a recorded, checked template; a miss runs the body (unrecorded). A
    /// full run records, as [`PieceMode::Full`].
    Replay,
    /// Run every body; each call is one item (no template).
    Itemize,
}

/// An out-wire of a template.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Out {
    /// The body's own row at this offset from its first address.
    Own(u64),
    /// A port, by its index in the flattened port list.
    Port(u32),
    /// A release constant or the zero cell, by address.
    Abs(u64),
}

/// What one call of a key did to the builder.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Template {
    n_addrs: u64,
    n_instrs: u64,
    cap_tables: u32,
    /// Out-wires by kind: base, extension, boolean, word.
    outs: [Vec<Out>; 4],
    out_shape: Vec<u64>,
    /// Release constants (and the zero cell) the body reads, ascending (a checked record only).
    abs_reads: Vec<u64>,
    /// Ports the body reads, one bit a port (a checked record only).
    port_reads: Vec<u64>,
    /// The body's fresh literal rows (a closed pool's constants it lacks), in emission order: each
    /// its offset from the first address and its word's canonical lanes. The key holds every
    /// literal by value, so a key's fresh rows are its own; a replay notes them as the body would
    /// (the builder's fresh rows, the value capture).
    fresh: Vec<(u64, [u64; 4])>,
    /// Why the template may not be replayed (`None`: it may, once checked).
    refuse: Option<&'static str>,
    /// Recorded by a full run, with the read check.
    checked: bool,
}

/// Counts of what a library did.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PieceStats {
    pub(crate) calls: u64,
    pub(crate) replayed: u64,
    pub(crate) recorded: u64,
    pub(crate) agreed: u64,
    pub(crate) misses: u64,
    pub(crate) refused: u64,
    pub(crate) items: u64,
}

/// The templates of one bucket, each with its exact key.
type Bucket = Vec<(Box<[u64]>, Template)>;

/// A release library of piece templates, and the builder's scratch for its lookups.
pub(crate) struct PieceLib {
    pub(crate) mode: PieceMode,
    /// Level 1's page order v3 (the item layer's choice, never an environment word): a piece
    /// whose label is in [`BOUNDARY`] runs inside a boundary scope, so the walk cuts its leaves
    /// at the call's edges. Off: today's v2 walk, marks and digests.
    pub(crate) marks: bool,
    map: HashMap<u64, Bucket>,
    key: Vec<u64>,
    ports: Vec<u64>,
    /// Open addressing over the port addresses of one call: (address, first index, stamp).
    slots: Vec<(u64, u32, u32)>,
    stamp: u32,
    /// Whether `slots` holds this call's ports.
    table: bool,
    /// This call's runs of adjacent ports (first, last address).
    runs: Vec<(u64, u64)>,
    reads: Vec<Addr>,
    /// A replay's out-wires (buffers kept between calls).
    outs: Wires<LfmBuilder>,
    pub(crate) stats: PieceStats,
    /// Keys whose two records differ (their label and the first difference).
    pub(crate) unstable: Vec<String>,
    /// Refusal reasons by label (count).
    pub(crate) refusals: HashMap<(&'static str, &'static str), u64>,
    /// [`PieceMode::Itemize`], a full run: each call as one item, in call order: its instruction
    /// range in the builder (first, end), its label and its exact key's id ([`Self::key_ids`]).
    pub(crate) calls: Vec<(usize, usize, &'static str, u32)>,
    /// The exact keys the itemized calls took, each its id (first-seen order).
    pub(crate) key_ids: HashMap<Box<[u64]>, u32>,
    /// Test census: while `timed`, per label, replayed calls and the nanoseconds their lookup and
    /// replay took in the builder (the timer pair included).
    #[cfg(test)]
    pub(crate) timed: bool,
    #[cfg(test)]
    pub(crate) cost: HashMap<&'static str, (u64, u64, u64)>,
    /// Test census: replay in a full (not stripped) run too, so only the glue between the
    /// replayed calls is materialized (its cut and identification timed by the caller).
    #[cfg(test)]
    pub(crate) glue: bool,
}

impl PieceLib {
    pub(crate) fn new(mode: PieceMode) -> Self {
        PieceLib {
            mode,
            marks: false,
            map: HashMap::new(),
            key: Vec::new(),
            ports: Vec::new(),
            slots: Vec::new(),
            stamp: 0,
            table: false,
            runs: Vec::new(),
            reads: Vec::new(),
            outs: Wires::new(),
            stats: PieceStats::default(),
            unstable: Vec::new(),
            refusals: HashMap::new(),
            calls: Vec::new(),
            key_ids: HashMap::new(),
            #[cfg(test)]
            timed: false,
            #[cfg(test)]
            cost: HashMap::new(),
            #[cfg(test)]
            glue: false,
        }
    }

    /// Distinct keys held, and how many of them may be replayed.
    pub(crate) fn sizes(&self) -> (usize, usize) {
        let all = self.map.values().map(Vec::len).sum();
        let ok = self
            .map
            .values()
            .flatten()
            .filter(|(_, t)| t.refuse.is_none() && t.checked)
            .count();
        (all, ok)
    }

    /// The first index of each port address (`u32::MAX` for a first occurrence), by open
    /// addressing over this call's ports.
    fn first_of(&mut self, i: usize) -> u32 {
        let a = self.ports[i];
        let mask = self.slots.len() - 1;
        let mut h = (a.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize & mask;
        loop {
            let s = &mut self.slots[h];
            if s.2 != self.stamp {
                *s = (a, i as u32, self.stamp);
                return u32::MAX;
            }
            if s.0 == a {
                return s.1;
            }
            h = (h + 1) & mask;
        }
    }

    /// The port index of an address among this call's ports (after [`Self::lookup_key`]).
    fn port_of(&self, a: u64) -> Option<u32> {
        let mask = self.slots.len() - 1;
        let mut h = (a.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize & mask;
        loop {
            let s = &self.slots[h];
            if s.2 != self.stamp {
                return None;
            }
            if s.0 == a {
                return Some(s.1);
            }
            h = (h + 1) & mask;
        }
    }

    /// Fill `key` (the exact lookup key) and `ports` (the flattened port addresses) for one call;
    /// returns the key's bucket hash.
    fn lookup_key(
        &mut self,
        key: &PieceKey<FE, FEE>,
        ports: &Ports<LfmBuilder>,
        pool_closed: bool,
        uniform: bool,
    ) -> u64 {
        self.ports.clear();
        self.ports.extend(ports.felts.iter().map(|x| x.0.0));
        self.ports.extend(ports.exts.iter().map(|x| x.0.0));
        self.ports.extend(ports.bits.iter().map(|x| x.0.0));
        self.ports.extend(ports.cells.iter().map(|x| x.0.0));
        self.ports.extend(ports.caps.iter().map(|x| x.cell.0.0));
        let k = &mut self.key;
        k.clear();
        let label = key.label.as_bytes();
        k.push(label.len() as u64);
        k.extend(label.chunks(8).map(|c| {
            let mut w = [0u8; 8];
            w[..c.len()].copy_from_slice(c);
            u64::from_le_bytes(w)
        }));
        k.push(key.words.len() as u64);
        k.extend_from_slice(&key.words);
        k.push(key.lits.len() as u64);
        for c in &key.lits {
            match *c {
                ConstUse::Release(addr, v) => k.extend([1, addr, canon(v)]),
                ConstUse::Fresh(v) => k.extend([2, canon(v)]),
                ConstUse::Pool(v) => k.extend([3, canon(v)]),
            }
        }
        k.push(key.elits.len() as u64);
        for c in &key.elits {
            let (tag, addr, v) = match *c {
                ConstUse::Release(addr, v) => (1, addr, v),
                ConstUse::Fresh(v) => (2, 0, v),
                ConstUse::Pool(v) => (3, 0, v),
            };
            k.extend([tag, addr]);
            k.extend(ext_word(&v).iter().map(|x| canon(*x)));
        }
        k.push(ports.shape.len() as u64);
        k.extend_from_slice(&ports.shape);
        k.extend([
            ports.felts.len() as u64,
            ports.exts.len() as u64,
            ports.bits.len() as u64,
            ports.cells.len() as u64,
            ports.caps.len() as u64,
        ]);
        k.extend(ports.caps.iter().map(|c| c.nodes as u64));
        k.push(u64::from(pool_closed) | u64::from(uniform) << 1);
        // The bucket: the key's first words and its length so far (the rest is compared exactly).
        let mut h = 0xCBF2_9CE4_8422_2325u64 ^ self.key.len() as u64;
        for &w in &self.key[..self.key.len().min(32)] {
            h = (h ^ w).wrapping_mul(0x0000_0100_0000_01B3).rotate_left(29);
        }
        // The port pattern. The ports as maximal runs of adjacent addresses (each one past its
        // predecessor); when no two runs overlap no address repeats, and the run lengths are the
        // whole pattern (word 0). Else (word 1) each port: the earlier port it repeats, or
        // whether it follows its predecessor.
        self.table = false;
        self.runs.clear();
        let n = self.ports.len();
        let mut start = 0;
        for i in 1..=n {
            if i == n || self.ports[i] != self.ports[i - 1].wrapping_add(1) {
                self.runs.push((self.ports[start], self.ports[i - 1]));
                start = i;
            }
        }
        let lens: usize = self.key.len();
        self.key.push(0);
        self.key.push(self.runs.len() as u64);
        let mut lo = 0;
        for &(a, b) in &self.runs {
            let len = b.wrapping_sub(a) + 1;
            self.key.push(len);
            lo += len as usize;
        }
        debug_assert_eq!(lo, n);
        self.runs.sort_unstable();
        let overlap =
            self.runs.windows(2).any(|w| w[1].0 <= w[0].1) || self.runs.iter().any(|&(a, b)| b < a);
        if overlap {
            self.key.truncate(lens);
            self.key.push(1);
            self.fill_table();
            for i in 0..n {
                let first = self.first_of(i);
                let w = if first != u32::MAX {
                    2 | u64::from(first) << 2
                } else {
                    u64::from(i > 0 && self.ports[i] == self.ports[i - 1].wrapping_add(1))
                };
                self.key.push(w);
            }
        }
        h
    }

    /// A fresh open-addressing table for this call's ports (filled by [`Self::first_of`]).
    fn fill_table(&mut self) {
        let cap = (2 * self.ports.len()).next_power_of_two().max(16);
        if self.slots.len() < cap {
            self.slots = vec![(0, 0, 0); cap];
            self.stamp = 0;
        }
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.slots.iter_mut().for_each(|s| s.2 = 0);
            self.stamp = 1;
        }
        self.table = true;
    }

    /// The port table for [`Self::port_of`] (a record's classification), filled once a call.
    fn ensure_table(&mut self) {
        if !self.table {
            self.fill_table();
            for i in 0..self.ports.len() {
                self.first_of(i);
            }
        }
    }

    /// The current key's template in bucket `h`, by its index there, when it may be replayed.
    fn find(&self, h: u64) -> Option<usize> {
        self.map
            .get(&h)?
            .iter()
            .position(|(k, t)| **k == *self.key && t.refuse.is_none() && t.checked)
    }

    /// Store `t` under the current key, or check it against the record already there.
    fn store(&mut self, h: u64, label: &'static str, t: Template) {
        if let Some(r) = t.refuse {
            *self.refusals.entry((label, r)).or_insert(0) += 1;
            self.stats.refused += 1;
        }
        let bucket = self.map.entry(h).or_default();
        match bucket.iter_mut().find(|(k, _)| **k == *self.key) {
            None => {
                self.stats.recorded += 1;
                bucket.push((self.key.clone().into_boxed_slice(), t));
            }
            Some((_, old)) => {
                let same = old.n_addrs == t.n_addrs
                    && old.n_instrs == t.n_instrs
                    && old.cap_tables == t.cap_tables
                    && old.outs == t.outs
                    && old.out_shape == t.out_shape
                    && old.refuse == t.refuse
                    && (!old.checked
                        || !t.checked
                        || (old.abs_reads == t.abs_reads && old.port_reads == t.port_reads));
                if same {
                    self.stats.agreed += 1;
                    if t.checked && !old.checked {
                        *old = t;
                    }
                } else {
                    self.unstable.push(format!(
                        "{label}: two records of one key differ: {old:?} vs {t:?}"
                    ));
                    old.refuse = Some("two records of one key differ");
                }
            }
        }
    }
}

fn canon(v: FE) -> u64 {
    GoldilocksField::canonical(v.value())
}

/// The pieces a v3 walk cuts at ([`PieceLib::marks`]): the shift claims, whose call starts after
/// the group's `γ` draw inside one scope's own instructions (a v2 leaf straddles its edge).
pub(crate) const BOUNDARY: &[&str] = &["emit_shift_claims"];

/// The boundary scope's label.
pub(crate) const BOUNDARY_LABEL: &str = "piece_boundary";

impl LfmBuilder {
    /// Whether a call of `label` runs inside a boundary scope (a v3 library, an ungated builder).
    pub(crate) fn piece_boundary(&self, label: &str) -> bool {
        self.gate.is_none()
            && self
                .pieces
                .as_ref()
                .is_some_and(|l| l.marks && BOUNDARY.contains(&label))
    }

    /// Take pieces under `lib` from here on (the release library chooses the mode).
    pub(crate) fn set_pieces(&mut self, lib: Option<Box<PieceLib>>) {
        self.pieces = lib;
    }

    /// The library, handed back (with its templates and counts).
    pub(crate) fn take_pieces(&mut self) -> Option<Box<PieceLib>> {
        self.pieces.take()
    }

    /// [`kc_body::KcBuild::piece`] on a builder with a library: replay (a stripped run in
    /// [`PieceMode::Replay`] with a checked template of this key), else run the body and record.
    pub(crate) fn kc_piece<O: PieceOut<LfmBuilder>>(
        &mut self,
        key: &PieceKey<FE, FEE>,
        ports: &Ports<LfmBuilder>,
        body: impl FnOnce(&mut LfmBuilder, &Ports<LfmBuilder>) -> O,
    ) -> O {
        // A gated builder (whole-group masks) emits its divisions under the presence cell, read
        // by every body: no template stands for it.
        if self.gate.is_some() || self.pieces.is_none() {
            return body(self, ports);
        }
        let Some(mut lib) = self.pieces.take() else {
            return body(self, ports);
        };
        #[cfg(test)]
        let (t0, label) = (lib.timed.then(std::time::Instant::now), key.label);
        lib.stats.calls += 1;
        let strip = census_hook::strip();
        // A replay takes the place of a stripped run's body (or, in the glue census, a full one).
        #[cfg(test)]
        let take = strip || lib.glue;
        #[cfg(not(test))]
        let take = strip;
        let h = lib.lookup_key(key, ports, self.pool_closed, self.uniform);
        if take
            && lib.mode == PieceMode::Replay
            && let Some(ix) = lib.find(h)
        {
            let PieceLib {
                map,
                key,
                ports,
                outs,
                stats,
                ..
            } = &mut *lib;
            let t = &map[&h][ix].1;
            let anchor = self.next_addr;
            self.next_addr += t.n_addrs;
            self.cap_tables += t.cap_tables;
            // The glue census replays in a full run: its read counts span the address space.
            #[cfg(test)]
            if !strip {
                let n = self.read_counts.len() + t.n_addrs as usize;
                self.read_counts.resize(n, 0);
            }
            let n = t.n_instrs as usize;
            census_hook::STRIPPED.with(|c| c.set(c.get() + n));
            for &(off, w) in &t.fresh {
                let a = anchor + off;
                self.fresh.push(a);
                if !self.uniform {
                    self.const_addrs.insert(a);
                }
                if strip {
                    census_hook::CAPTURE.with(|c| {
                        if let Some(v) = c.borrow_mut().as_mut() {
                            v.extend_from_slice(&w);
                        }
                    });
                }
            }
            census_hook::STREAM.with(|s| {
                if let Some(d) = s.borrow_mut().as_mut() {
                    d.piece(key, ports);
                }
            });
            let at = |o: &Out| {
                Addr(match *o {
                    Out::Own(k) => anchor + k,
                    Out::Port(i) => ports[i as usize],
                    Out::Abs(a) => a,
                })
            };
            outs.clear();
            outs.felts.extend(t.outs[0].iter().map(|o| Felt(at(o))));
            outs.exts.extend(t.outs[1].iter().map(|o| Ext(at(o))));
            outs.bits.extend(t.outs[2].iter().map(|o| Bit(at(o))));
            outs.cells.extend(t.outs[3].iter().map(|o| Cell(at(o))));
            outs.shape.extend_from_slice(&t.out_shape);
            let out = O::take(outs);
            stats.replayed += 1;
            #[cfg(test)]
            if let Some(t0) = t0 {
                let ns = t0.elapsed().as_nanos() as u64;
                let n = lib.ports.len() as u64;
                let e = lib.cost.entry(label).or_default();
                e.0 += 1;
                e.1 += ns;
                e.2 += n;
            }
            self.pieces = Some(lib);
            return out;
        }
        // A stripped miss runs the body unrecorded (a stripped record is unchecked: never
        // replayed).
        let miss = take && lib.mode == PieceMode::Replay;
        if miss {
            lib.stats.misses += 1;
        }
        // Run the body: the stream digest takes the piece as one item, not its instructions.
        if !miss {
            lib.ensure_table();
        }
        let anchor = self.next_addr;
        let i0 = self.instrs.len();
        let s0 = census_hook::STRIPPED.with(|c| c.get());
        let (cap0, fresh0, pool0, pub0, sealed0) = (
            self.cap_tables,
            self.fresh.len(),
            self.const_pool.len(),
            self.public_len,
            self.sealed,
        );
        let stream = census_hook::STREAM.with(|s| s.borrow_mut().take());
        let out = body(self, ports);
        census_hook::STREAM.with(|s| {
            let mut s = s.borrow_mut();
            *s = stream;
            if let Some(d) = s.as_mut() {
                d.piece(&lib.key, &lib.ports);
            }
        });
        if lib.mode == PieceMode::Itemize || miss {
            if !miss {
                lib.stats.items += 1;
                // A full run's call: its instruction range and its exact key, by id.
                if !strip {
                    let next = lib.key_ids.len() as u32;
                    let id = match lib.key_ids.get(lib.key.as_slice()) {
                        Some(&id) => id,
                        None => {
                            lib.key_ids.insert(lib.key.clone().into_boxed_slice(), next);
                            next
                        }
                    };
                    lib.calls.push((i0, self.instrs.len(), key.label, id));
                }
            }
            self.pieces = Some(lib);
            return out;
        }
        let mut refuse = None;
        if self.sealed != sealed0 {
            refuse = Some("a seal inside the body");
        } else if self.const_pool.len() != pool0 {
            refuse = Some("an interned constant");
        } else if self.public_len != pub0 {
            refuse = Some("a public output");
        }
        let n_instrs = if strip {
            census_hook::STRIPPED.with(|c| c.get()) - s0
        } else {
            self.instrs.len() - i0
        };
        let mut wires = Wires::<LfmBuilder>::new();
        out.put(&mut wires);
        let base = self.base;
        let release = |b: &LfmBuilder, a: u64| a == 0 || (a < base && b.const_addrs.contains(&a));
        let classify = |a: Addr, refuse: &mut Option<&'static str>| {
            if a.0 >= anchor {
                Out::Own(a.0 - anchor)
            } else if let Some(i) = lib.port_of(a.0) {
                Out::Port(i)
            } else {
                if !release(self, a.0) {
                    *refuse = Some("an out-wire that is not its own, a port or a release constant");
                }
                Out::Abs(a.0)
            }
        };
        let outs = [
            wires
                .felts
                .iter()
                .map(|x| classify(x.0, &mut refuse))
                .collect(),
            wires
                .exts
                .iter()
                .map(|x| classify(x.0, &mut refuse))
                .collect(),
            wires
                .bits
                .iter()
                .map(|x| classify(x.0, &mut refuse))
                .collect(),
            wires
                .cells
                .iter()
                .map(|x| classify(x.0, &mut refuse))
                .collect(),
        ];
        // The read check, on a full run: every read below the body's rows a port, the zero cell
        // or a release constant; no literal, hint or public row.
        let mut abs_reads = Vec::new();
        let mut port_reads = vec![0u64; lib.ports.len().div_ceil(64)];
        let mut fresh = Vec::new();
        let checked = !strip && refuse.is_none();
        if checked {
            let mut reads = std::mem::take(&mut lib.reads);
            let mut rows = self.fresh[fresh0..].iter();
            for ins in &self.instrs[i0..] {
                match ins {
                    // A literal row only as the body's own fresh row, in order.
                    Instr::Const { out, value, .. } => {
                        if rows.next() == Some(&out.0) && out.0 >= anchor {
                            let w = core::array::from_fn(|i| {
                                GoldilocksField::canonical(value[i].value())
                            });
                            fresh.push((out.0 - anchor, w));
                        } else {
                            refuse = Some("a literal row that is not the body's fresh row");
                        }
                    }
                    Instr::Hint { .. } => refuse = Some("a hint row"),
                    Instr::Public { .. } => refuse = Some("a public row"),
                    _ => {}
                }
                reads.clear();
                ins.reads_into(&mut reads);
                for a in &reads {
                    if a.0 >= anchor {
                        continue;
                    }
                    if let Some(i) = lib.port_of(a.0) {
                        port_reads[i as usize / 64] |= 1 << (i % 64);
                    } else if release(self, a.0) {
                        abs_reads.push(a.0);
                    } else {
                        refuse = Some("a read that is not its own, a port or a release constant");
                    }
                }
            }
            if rows.next().is_some() {
                refuse = Some("a fresh row without its literal");
            }
            lib.reads = reads;
            abs_reads.sort_unstable();
            abs_reads.dedup();
        }
        let t = Template {
            n_addrs: self.next_addr - anchor,
            n_instrs: n_instrs as u64,
            cap_tables: self.cap_tables - cap0,
            outs,
            out_shape: wires.shape,
            abs_reads,
            port_reads,
            fresh,
            refuse,
            checked,
        };
        lib.store(h, key.label, t);
        self.pieces = Some(lib);
        out
    }
}

#[cfg(test)]
mod tests {
    use kc_body::KcBuild;
    use kc_body::piece::{OutExt, PieceKey, Ports};

    use super::super::{Ext, LfmBuilder, census_hook};
    use super::{PieceLib, PieceMode};
    use crate::lfm::word::ext_word;
    use crate::tables::types::{FE, FEE, GoldilocksField};
    use kc_body::ConstUse;
    use math::field::traits::IsPrimeField;

    fn key() -> PieceKey<FE, FEE> {
        PieceKey {
            label: "piece_test",
            words: vec![7],
            lits: Vec::new(),
            elits: Vec::new(),
        }
    }

    /// `x·y + x` (and `+ c` when `extra` reads a wire that is not a port), as a piece over `x, y`.
    fn call(b: &mut LfmBuilder, x: Ext, y: Ext, extra: Option<Ext>, longer: bool) -> Ext {
        let mut p = Ports::<LfmBuilder>::new();
        p.ext_run(&[x, y]);
        let OutExt(e) = b.piece(&key(), &p, |b, _| {
            let mut m = b.emul(x, y);
            if let Some(c) = extra {
                m = b.eadd(m, c);
            }
            if longer {
                m = b.emul(m, m);
            }
            OutExt(b.eadd(m, x))
        });
        e
    }

    fn setup() -> (LfmBuilder, Ext, Ext, Ext) {
        let mut b = LfmBuilder::new();
        let x = KcBuild::felt_lit(&mut b, FE::from(3u64));
        let y = KcBuild::felt_lit(&mut b, FE::from(5u64));
        let c = KcBuild::felt_lit(&mut b, FE::from(9u64));
        let (x, y, c) = (
            KcBuild::felt_ext(&mut b, x),
            KcBuild::felt_ext(&mut b, y),
            KcBuild::felt_ext(&mut b, c),
        );
        (b, x, y, c)
    }

    fn stripped<R>(f: impl FnOnce() -> R) -> (R, usize) {
        census_hook::STRIPPED.with(|n| n.set(0));
        census_hook::STRIP.with(|s| s.set(true));
        let r = f();
        census_hook::STRIP.with(|s| s.set(false));
        (r, census_hook::STRIPPED.with(|n| n.get()))
    }

    /// A stripped replay advances the builder as the body would and returns the body's out-wire.
    #[test]
    fn a_replayed_piece_matches_its_body() {
        let (mut b, x, y, _) = setup();
        b.set_pieces(Some(Box::new(PieceLib::new(PieceMode::Full))));
        let n0 = b.next_addr();
        let e = call(&mut b, x, y, None, false);
        let (rows, instrs) = (b.next_addr() - n0, b.instrs().len());
        let off = e.0.0 - n0;
        let mut lib = b.take_pieces().unwrap();
        assert_eq!(lib.sizes(), (1, 1));
        // Today's stripped body, then the replay.
        let n1 = b.next_addr();
        let (e_live, live) = stripped(|| call(&mut b, x, y, None, false));
        lib.mode = PieceMode::Replay;
        b.set_pieces(Some(lib));
        let n2 = b.next_addr();
        let (e_rep, rep) = stripped(|| call(&mut b, x, y, None, false));
        let lib = b.take_pieces().unwrap();
        assert_eq!(lib.stats.replayed, 1);
        assert_eq!((live, rep), (instrs - 3, instrs - 3), "{instrs}");
        assert_eq!(b.next_addr() - n2, rows);
        assert_eq!((e_live.0.0 - n1, e_rep.0.0 - n2), (off, off));
    }

    /// `v·x` with `v` a bare extension literal (a fresh row on a uniform builder), keyed by `v`.
    fn lit_call(b: &mut LfmBuilder, x: Ext, v: FEE) -> Ext {
        let mut p = Ports::<LfmBuilder>::new();
        p.ext_run(&[x]);
        let k = PieceKey {
            label: "piece_lit",
            words: vec![2],
            lits: Vec::new(),
            elits: vec![ConstUse::Pool(v)],
        };
        let OutExt(e) = b.piece(&k, &p, |b, _| {
            let c = KcBuild::ext_lit(b, v);
            OutExt(b.emul(c, x))
        });
        e
    }

    /// A fresh literal row inside a piece: the template keeps its offset and value, and a stripped
    /// replay notes the row (the builder's fresh rows, the value capture) exactly as the body
    /// does. The literal is key: a call with another value is another key (a miss, never this
    /// template's replay).
    #[test]
    fn a_fresh_literal_row_replays_with_its_value() {
        let mut b = LfmBuilder::new().with_uniform_literals(true);
        let x = KcBuild::felt_lit(&mut b, FE::from(3u64));
        let x = KcBuild::felt_ext(&mut b, x);
        let (v1, v2) = (FEE::from(11u64), FEE::from(12u64));
        b.set_pieces(Some(Box::new(PieceLib::new(PieceMode::Full))));
        lit_call(&mut b, x, v1);
        let mut lib = b.take_pieces().unwrap();
        assert_eq!(lib.sizes(), (1, 1), "{:?}", lib.refusals);
        let capture = |b: &mut LfmBuilder, v: FEE| {
            census_hook::CAPTURE.with(|c| *c.borrow_mut() = Some(Vec::new()));
            let n = b.next_addr();
            let f = b.fresh_addrs().len();
            let (e, rows) = stripped(|| lit_call(b, x, v));
            let cap = census_hook::CAPTURE.with(|c| c.borrow_mut().take().unwrap());
            let fresh: Vec<u64> = b.fresh_addrs()[f..].iter().map(|a| a - n).collect();
            (e.0.0 - n, rows, cap, fresh)
        };
        let live = capture(&mut b, v1);
        let want: Vec<u64> = ext_word(&v1)
            .iter()
            .map(|x| GoldilocksField::canonical(x.value()))
            .collect();
        assert_eq!(live.2, want);
        lib.mode = PieceMode::Replay;
        b.set_pieces(Some(lib));
        let rep = capture(&mut b, v1);
        assert_eq!(rep, live);
        let other = capture(&mut b, v2);
        let lib = b.take_pieces().unwrap();
        assert_eq!((lib.stats.replayed, lib.stats.misses), (1, 1));
        assert_ne!(other.2, live.2);
    }

    /// The read check is load-bearing: a body reading a wire it did not declare as a port is
    /// refused and never replayed.
    #[test]
    fn a_piece_reading_an_undeclared_wire_is_refused() {
        let (mut b, x, y, c) = setup();
        b.set_pieces(Some(Box::new(PieceLib::new(PieceMode::Full))));
        call(&mut b, x, y, Some(c), false);
        let mut lib = b.take_pieces().unwrap();
        assert_eq!(lib.sizes(), (1, 0));
        assert!(
            lib.refusals
                .keys()
                .any(|(l, r)| *l == "piece_test" && r.starts_with("a read that is not")),
            "{:?}",
            lib.refusals
        );
        lib.mode = PieceMode::Replay;
        b.set_pieces(Some(lib));
        stripped(|| call(&mut b, x, y, Some(c), false));
        let lib = b.take_pieces().unwrap();
        assert_eq!((lib.stats.replayed, lib.stats.misses), (0, 1));
    }

    /// Two records of one key must agree: a body that emits differently under the same key (the
    /// key does not determine it) marks the key unstable and refuses it.
    #[test]
    fn two_records_of_one_key_must_agree() {
        let (mut b, x, y, _) = setup();
        b.set_pieces(Some(Box::new(PieceLib::new(PieceMode::Full))));
        call(&mut b, x, y, None, false);
        call(&mut b, x, y, None, true);
        let mut lib = b.take_pieces().unwrap();
        assert_eq!(lib.unstable.len(), 1, "{:?}", lib.unstable);
        assert_eq!(lib.sizes(), (1, 0));
        lib.mode = PieceMode::Replay;
        b.set_pieces(Some(lib));
        stripped(|| call(&mut b, x, y, None, false));
        assert_eq!(b.take_pieces().unwrap().stats.replayed, 0);
    }

    /// A boundary piece runs inside a boundary scope only under a v3 library (`marks`): today's
    /// libraries, and other labels, add no mark.
    #[test]
    fn a_boundary_scope_only_under_a_v3_library() {
        let marks_of = |marks: bool, label: &'static str| {
            let (mut b, x, y, _) = setup();
            let mut lib = PieceLib::new(PieceMode::Full);
            lib.marks = marks;
            b.set_pieces(Some(Box::new(lib)));
            census_hook::ON.with(|o| o.set(true));
            census_hook::MARKS.with(|m| m.borrow_mut().clear());
            let mut p = Ports::<LfmBuilder>::new();
            p.ext_run(&[x, y]);
            let k = PieceKey {
                label,
                words: vec![1],
                lits: Vec::new(),
                elits: Vec::new(),
            };
            let _ = b.piece(&k, &p, |b, _| OutExt(b.emul(x, y)));
            census_hook::ON.with(|o| o.set(false));
            census_hook::MARKS.with(|m| {
                m.borrow()
                    .iter()
                    .map(|&(_, l, e)| (l, e))
                    .collect::<Vec<_>>()
            })
        };
        let boundary = super::BOUNDARY[0];
        assert_eq!(
            marks_of(true, boundary),
            vec![
                (super::BOUNDARY_LABEL, true),
                (super::BOUNDARY_LABEL, false)
            ]
        );
        assert!(marks_of(false, boundary).is_empty());
        assert!(marks_of(true, "piece_test").is_empty());
    }

    /// Without a library a piece is its body: the same instructions as the body alone.
    #[test]
    fn without_a_library_a_piece_is_its_body() {
        let (mut b, x, y, _) = setup();
        let n = b.instrs().len();
        call(&mut b, x, y, None, false);
        let with: Vec<_> = b.instrs()[n..].to_vec();
        let (mut b2, x2, y2, _) = setup();
        let m = b2.emul(x2, y2);
        b2.eadd(m, x2);
        assert_eq!(with, b2.instrs()[n..].to_vec());
    }
}
