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
//! Agreement is structural (piece review F1): a checked record carries the digest of its body's
//! instructions ([`body_digest`]: every op and field, each operand named as an own offset, a port
//! index or a release address, literal lanes by value), and two records of one key agree only when
//! these digests, their fresh rows and their release reads (address and word) are equal. A
//! template is recorded only over a closed pool and names a constant only below the pool's
//! release end; a replay checks each named constant's word at its address (F2). The builder modes
//! that change what a body emits are the library's (F3, [`PieceModes`]): a call under other modes,
//! or inside an admitted K / C body (code rows set), runs its body.
//!
//! Under a library the structural stream digest takes a piece as one item (its key and its ports
//! named as operands) in place of its body's instructions and marks, on the recording run as on
//! the replay: a format change of the digest that only a builder with a library makes.

use std::collections::HashMap;

use kc_body::ConstUse;
use kc_body::piece::{PieceKey, PieceOut, Ports, Wires};
use math::field::traits::IsPrimeField;

use super::super::word::ext_word;
use super::{Addr, Bit, Cell, Ext, Felt, Instr, LfmBuilder, NO_WORD, census_hook};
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
    /// Release constants (and the zero cell) the body reads or hands out, ascending, each with its
    /// canonical word ([`NO_WORD`] for the zero cell outside the pool); a checked record only. A
    /// replay checks each word at its address.
    abs_reads: Vec<(u64, [u64; 4])>,
    /// Ports the body reads, one bit a port (a checked record only).
    port_reads: Vec<u64>,
    /// The body's fresh literal rows (a closed pool's constants it lacks), in emission order: each
    /// its offset from the first address and its word's canonical lanes. The key holds every
    /// literal by value, so a key's fresh rows are its own; a replay notes them as the body would
    /// (the builder's fresh rows, the value capture).
    fresh: Vec<(u64, [u64; 4])>,
    /// [`body_digest`] of the body's instructions (a checked record only; zero otherwise).
    body: [u8; 32],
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
    /// Calls run as their body because the builder's modes are not the library's (F3).
    pub(crate) other_modes: u64,
    /// Replays declined because a named constant's word is not at its address (F2).
    pub(crate) stale: u64,
}

/// The builder modes that change what a body emits (piece review F3): the wrap hash, the lean
/// tables, the cap check and the witness multiplicities' sink. A library is recorded under one
/// setting and taken only under it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PieceModes {
    pub(crate) wrap_hash: u8,
    pub(crate) b3_lean: bool,
    pub(crate) cap_mux: u8,
    pub(crate) witness_mult: bool,
}

impl PieceModes {
    /// `b`'s modes.
    pub(crate) fn of(b: &LfmBuilder) -> Self {
        use super::super::edsl::WrapHash;
        use super::super::merkle_cap::CapMux;
        PieceModes {
            wrap_hash: match b.wrap_hash {
                WrapHash::Blake3 => 0,
            },
            b3_lean: b.b3_lean,
            cap_mux: match b.cap_mux {
                None => 0,
                Some(CapMux::Plain) => 1,
                Some(CapMux::Packed) => 2,
                Some(CapMux::Indexed) => 3,
            },
            witness_mult: b.witness_mult,
        }
    }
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
    /// The modes the templates were recorded under (the first call's, or the release header's).
    pub(crate) modes: Option<PieceModes>,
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
            modes: None,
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

    /// The key digests ([`key_digest`]) of the replayable templates: the ones
    /// [`Self::release_bytes`] writes.
    pub(crate) fn replayable_digests(&self) -> std::collections::HashSet<[u8; 32]> {
        self.map
            .values()
            .flatten()
            .filter(|(_, t)| t.refuse.is_none() && t.checked)
            .filter_map(|(k, _)| Some(key_digest(&key_label(k)?, k)))
            .collect()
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
        bucket(&self.key)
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
                        || (old.abs_reads == t.abs_reads
                            && old.port_reads == t.port_reads
                            && old.fresh == t.fresh
                            && old.body == t.body));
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

/// A key's bucket: its first words and its length (the rest is compared exactly).
fn bucket(key: &[u64]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64 ^ key.len() as u64;
    for &w in &key[..key.len().min(32)] {
        h = (h ^ w).wrapping_mul(0x0000_0100_0000_01B3).rotate_left(29);
    }
    h
}

/// The structural encoding of a body's instructions (F1): per instruction its kind byte, every
/// non-address field as a u64 (ops, tags, lengths, flags, literal lanes, multiplicities) and every
/// address operand as its name (a rule byte and a u64), in the field order of [`Instr`].
/// Fixed-width words, so the encoding is injective per kind; BLAKE3 over it.
pub(crate) struct BodyEnc {
    h: blake3::Hasher,
    buf: Vec<u8>,
    /// An operand that is none of own, port, release (the record is refused).
    pub(crate) other: bool,
}

impl BodyEnc {
    pub(crate) const OWN: u8 = 1;
    pub(crate) const PORT: u8 = 2;
    pub(crate) const ABS: u8 = 3;
    pub(crate) const OTHER: u8 = 4;

    pub(crate) fn new() -> Self {
        let mut h = blake3::Hasher::new();
        h.update(b"LVPIECEBODY1");
        BodyEnc {
            h,
            buf: Vec::with_capacity(1 << 12),
            other: false,
        }
    }

    fn w(&mut self, x: u64) {
        self.buf.extend_from_slice(&x.to_le_bytes());
    }

    fn a(&mut self, name: &mut impl FnMut(Addr) -> (u8, u64), a: Addr) {
        let (rule, p) = name(a);
        self.other |= rule == Self::OTHER;
        self.buf.push(rule);
        self.w(p);
    }

    fn run(&mut self, name: &mut impl FnMut(Addr) -> (u8, u64), xs: &[Addr]) {
        for x in xs {
            self.a(name, *x);
        }
    }

    /// One instruction, operands named by `name`.
    pub(crate) fn instr(&mut self, ins: &Instr, mut name: impl FnMut(Addr) -> (u8, u64)) {
        use super::super::instr::{B2lCv, B2lHalf, B3lBlock, B3lCv};
        let n = &mut name;
        match ins {
            Instr::Const { out, value, mult } => {
                self.buf.push(1);
                self.a(n, *out);
                for x in value {
                    self.w(canon(*x));
                }
                self.w(*mult);
            }
            Instr::BaseAlu {
                op,
                out,
                a,
                b,
                c,
                mult,
            } => {
                self.buf.push(2);
                self.w(*op as u64);
                self.run(n, &[*out, *a, *b, *c]);
                self.w(*mult);
            }
            Instr::ExtAlu {
                op,
                out,
                a,
                b,
                c,
                mult,
            } => {
                self.buf.push(3);
                self.w(*op as u64);
                self.run(n, &[*out, *a, *b, *c]);
                self.w(*mult);
            }
            Instr::Select {
                bit,
                out_l,
                out_r,
                in_l,
                in_r,
                mult_l,
                mult_r,
            } => {
                self.buf.push(4);
                self.run(n, &[*bit, *out_l, *out_r, *in_l, *in_r]);
                self.w(*mult_l);
                self.w(*mult_r);
            }
            Instr::Mux {
                bit,
                out,
                in_l,
                in_r,
                mult,
            } => {
                self.buf.push(5);
                self.run(n, &[*bit, *out, *in_l, *in_r]);
                self.w(*mult);
            }
            Instr::CapTable(t) => {
                self.buf.push(6);
                self.w(u64::from(t.tag));
                self.w(t.nodes.len() as u64);
                self.run(n, &t.nodes);
                self.a(n, t.handle);
                self.w(t.handle_mult);
            }
            Instr::CapRead {
                handle,
                index,
                out,
                mult,
            } => {
                self.buf.push(7);
                self.run(n, &[*handle, *index, *out]);
                self.w(*mult);
            }
            Instr::BitDec {
                input,
                bits,
                halves,
            } => {
                self.buf.push(8);
                self.a(n, *input);
                self.w(bits.len() as u64);
                for (x, m) in bits {
                    self.a(n, *x);
                    self.w(*m);
                }
                self.w(u64::from(halves.is_some()));
                for (x, m) in halves.iter().flatten() {
                    self.a(n, *x);
                    self.w(*m);
                }
            }
            Instr::Hint {
                arena,
                index,
                out,
                mult,
            } => {
                self.buf.push(9);
                self.w(u64::from(*arena));
                self.w(u64::from(*index));
                self.a(n, *out);
                self.w(*mult);
            }
            Instr::Pack { lanes, out, mult } => {
                self.buf.push(10);
                self.run(n, lanes);
                self.a(n, *out);
                self.w(*mult);
            }
            Instr::Unpack { input, outs, mults } => {
                self.buf.push(11);
                self.a(n, *input);
                self.run(n, outs);
                for m in mults {
                    self.w(*m);
                }
            }
            Instr::B3l(k) => {
                self.buf.push(12);
                self.w(u64::from(k.block_len));
                self.w(u64::from(k.flags));
                match &k.cv {
                    B3lCv::Iv => self.w(0),
                    B3lCv::Words(ws) => {
                        self.w(1);
                        self.run(n, ws);
                    }
                }
                match &k.block {
                    B3lBlock::Lanes(ws) => {
                        self.w(2);
                        self.run(n, ws);
                    }
                    B3lBlock::Felts(ws) => {
                        self.w(3);
                        self.run(n, ws);
                    }
                }
                self.run(n, &k.outs);
                for m in &k.mults {
                    self.w(*m);
                }
                self.w(u64::from(k.rev.is_some()));
                if let Some(rev) = &k.rev {
                    self.run(n, &rev.outs);
                    for m in &rev.mults {
                        self.w(*m);
                    }
                }
            }
            Instr::B2l(k) => {
                self.buf.push(13);
                self.w(u64::from(k.outlen));
                self.w(k.t);
                self.w(u64::from(k.last));
                match &k.cv {
                    B2lCv::Iv => self.w(0),
                    B2lCv::Words(ws) => {
                        self.w(1);
                        self.run(n, ws);
                    }
                }
                for half in &k.halves {
                    match half {
                        B2lHalf::Lanes(ws) => {
                            self.w(2);
                            self.run(n, ws);
                        }
                        B2lHalf::Felts(ws) => {
                            self.w(3);
                            self.run(n, ws);
                        }
                    }
                }
                self.w(u64::from(k.ctr.is_some()));
                if let Some(c) = k.ctr {
                    self.a(n, c);
                }
                self.run(n, &k.outs);
                for m in &k.mults {
                    self.w(*m);
                }
                self.w(u64::from(k.tail.is_some()));
                if let Some((x, m)) = k.tail {
                    self.a(n, x);
                    self.w(m);
                }
                self.w(u64::from(k.rev.is_some()));
                if let Some(rev) = &k.rev {
                    self.run(n, &rev.outs);
                    for m in &rev.mults {
                        self.w(*m);
                    }
                }
            }
            Instr::Public { addr, index } => {
                self.buf.push(14);
                self.a(n, *addr);
                self.w(u64::from(*index));
            }
        }
        if self.buf.len() >= 1 << 12 {
            self.h.update(&self.buf);
            self.buf.clear();
        }
    }

    /// The digest of everything encoded.
    pub(crate) fn finish(mut self) -> [u8; 32] {
        self.h.update(&self.buf);
        *self.h.finalize().as_bytes()
    }
}

/// The pieces a v3 walk cuts at ([`PieceLib::marks`]): the shift claims, whose call starts after
/// the group's `γ` draw inside one scope's own instructions (a v2 leaf straddles its edge).
pub(crate) const BOUNDARY: &[&str] = &["emit_shift_claims"];

/// The boundary scope's label.
pub(crate) const BOUNDARY_LABEL: &str = "piece_boundary";

impl LfmBuilder {
    /// The canonical word of the pool's constant at `a` ([`NO_WORD`] when none: the zero cell
    /// outside the pool).
    fn word_at(&self, a: u64) -> [u64; 4] {
        if let Some(i) = a.checked_sub(self.closed_lo)
            && let Some(&w) = self.closed_words.get(i as usize)
            && w != NO_WORD
        {
            return w;
        }
        self.const_pool
            .iter()
            .find(|(_, x)| x.0 == a)
            .map_or(NO_WORD, |(w, _)| *w)
    }

    /// Whether each recorded `(address, word)` holds here: the word is the closed pool's
    /// constant at that address, below the release end (the zero cell outside the pool: address
    /// 0 with no word there).
    fn release_words_hold(&self, abs: &[(u64, [u64; 4])]) -> bool {
        self.pool_closed
            && abs.iter().all(|&(a, w)| {
                if w == NO_WORD {
                    a == 0 && self.word_at(0) == NO_WORD
                } else {
                    a < self.release_end && self.const_pool.get(&w) == Some(&Addr(a))
                }
            })
    }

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
        // by every body: no template stands for it. Inside an admitted K / C body (code rows set)
        // a code request reads the body's code rows, not the pool: the body runs (F3).
        if self.gate.is_some() || self.kc_codes.is_some() || self.pieces.is_none() {
            return body(self, ports);
        }
        let Some(mut lib) = self.pieces.take() else {
            return body(self, ports);
        };
        // The library's modes (F3): the first call's when it has none yet; other modes run the
        // body (unrecorded, never replayed).
        let modes = PieceModes::of(self);
        if *lib.modes.get_or_insert(modes) != modes {
            lib.stats.other_modes += 1;
            self.pieces = Some(lib);
            return body(self, ports);
        }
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
        let mut hit = if take && lib.mode == PieceMode::Replay {
            lib.find(h)
        } else {
            None
        };
        // Every constant the template names must hold its recorded word here (F2): one pool
        // lookup a constant; else the call is a miss (its body runs).
        if let Some(ix) = hit
            && !self.release_words_hold(&lib.map[&h][ix].1.abs_reads)
        {
            lib.stats.stale += 1;
            hit = None;
        }
        if let Some(ix) = hit {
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
        if !self.pool_closed {
            // An open pool interns a code constant at first use, at an address earlier parts
            // decide: no template names it (F2).
            refuse = Some("an open pool");
        } else if self.sealed != sealed0 {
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
        // A release constant: the zero cell, or an interned constant below the closed pool's
        // release end (F2).
        let release = |b: &LfmBuilder, a: u64| {
            a == 0 || (b.pool_closed && a < base && a < b.release_end && b.const_addrs.contains(&a))
        };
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
        let outs: [Vec<Out>; 4] = [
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
        let mut body_d = [0u8; 32];
        let checked = !strip && refuse.is_none();
        if checked {
            let mut reads = std::mem::take(&mut lib.reads);
            let mut rows = self.fresh[fresh0..].iter();
            // The body's structure (F1): every instruction, operands named.
            let mut enc = BodyEnc::new();
            for ins in &self.instrs[i0..] {
                enc.instr(ins, |a| {
                    if a.0 >= anchor {
                        (BodyEnc::OWN, a.0 - anchor)
                    } else if let Some(i) = lib.port_of(a.0) {
                        (BodyEnc::PORT, u64::from(i))
                    } else if release(self, a.0) {
                        (BodyEnc::ABS, a.0)
                    } else {
                        (BodyEnc::OTHER, a.0)
                    }
                });
            }
            if enc.other {
                refuse = Some("an operand that is not its own, a port or a release constant");
            }
            body_d = enc.finish();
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
            // The constants the body hands out are named by address too.
            for o in outs.iter().flatten() {
                if let Out::Abs(a) = *o {
                    abs_reads.push(a);
                }
            }
            abs_reads.sort_unstable();
            abs_reads.dedup();
        }
        let abs_reads: Vec<(u64, [u64; 4])> = abs_reads
            .into_iter()
            .map(|a| (a, self.word_at(a)))
            .collect();
        let t = Template {
            n_addrs: self.next_addr - anchor,
            n_instrs: n_instrs as u64,
            cap_tables: self.cap_tables - cap0,
            outs,
            out_shape: wires.shape,
            abs_reads,
            port_reads,
            fresh,
            body: body_d,
            refuse,
            checked: checked && refuse.is_none(),
        };
        lib.store(h, key.label, t);
        self.pieces = Some(lib);
        out
    }
}

// ---- the release library: section (d) of the K / C bundle ([`super::super::kc_bundle`]) ----

/// The release form's version byte.
const PIECE_RELEASE_VERSION: u8 = 2;

/// The Goldilocks modulus: a canonical lane is below it.
const P: u64 = 0xFFFF_FFFF_0000_0001;

/// What a frozen call names: a piece template (by [`key_digest`]) or a hint call (the harness's
/// hint key).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KeyRef {
    Piece([u8; 32]),
    Hint([u8; 32]),
}

/// One call of a group's frozen cut: leaves `lo..hi` of the group's leaf list, and its key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CutCall {
    pub(crate) lo: u32,
    pub(crate) hi: u32,
    pub(crate) key: KeyRef,
}

/// The pinned piece library (section (d)): the modes it was recorded under, level 1's page order
/// (2, or 3 with the boundary marks), the replayable templates by key digest, the hint keys and
/// each F / W / P group's frozen call cut (by the group's key). A key it lacks runs its body.
pub(crate) struct PieceRelease {
    pub(crate) modes: PieceModes,
    pub(crate) order: u8,
    templates: HashMap<[u8; 32], (Box<[u64]>, Template)>,
    hints: Vec<[u8; 32]>,
    cuts: HashMap<String, Vec<CutCall>>,
}

/// A template's key digest: BLAKE3 over its label's bytes and its exact key's words (little
/// endian), as the harness's piece cut names a live call.
pub(crate) fn key_digest(label: &[u8], words: &[u64]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(label);
    for w in words {
        h.update(&w.to_le_bytes());
    }
    *h.finalize().as_bytes()
}

/// The label an exact key starts with (its length, then its bytes in 8-byte words, zero padded);
/// `None` when the words are not that.
fn key_label(words: &[u64]) -> Option<Vec<u8>> {
    let n = usize::try_from(*words.first()?).ok()?;
    let chunks = words.get(1..1 + n.div_ceil(8))?;
    let mut out: Vec<u8> = chunks.iter().flat_map(|w| w.to_le_bytes()).collect();
    if out[n..].iter().any(|&b| b != 0) {
        return None;
    }
    out.truncate(n);
    std::str::from_utf8(&out).ok()?;
    Some(out)
}

/// A strict little-endian reader over one section (every read checked).
struct Cur<'a>(&'a [u8]);

impl<'a> Cur<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        if self.0.len() < n {
            return None;
        }
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Some(a)
    }
    fn u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }
    fn d32(&mut self) -> Option<[u8; 32]> {
        self.take(32)?.try_into().ok()
    }
    /// A count, bounded by the bytes left (each item at least `min` bytes).
    fn count(&mut self, min: usize) -> Option<usize> {
        let n = self.u32()? as usize;
        (n.checked_mul(min)? <= self.0.len()).then_some(n)
    }
    /// A minimal LEB128 varint of at most 64 bits (no trailing zero byte, nothing past bit 63).
    fn var(&mut self) -> Option<u64> {
        let mut x = 0u64;
        for i in 0..10 {
            let b = self.u8()?;
            if i == 9 && b > 1 {
                return None;
            }
            x |= u64::from(b & 0x7f) << (7 * i);
            if b & 0x80 == 0 {
                return (b != 0 || i == 0).then_some(x);
            }
        }
        None
    }
    fn word(&mut self) -> Option<[u64; 4]> {
        Some([self.u64()?, self.u64()?, self.u64()?, self.u64()?])
    }
}

/// `x` as a LEB128 varint (7 bits a byte, low first).
fn put_var(out: &mut Vec<u8>, mut x: u64) {
    while x >= 0x80 {
        out.push((x as u8) | 0x80);
        x >>= 7;
    }
    out.push(x as u8);
}

fn put_u32(out: &mut Vec<u8>, n: usize) {
    out.extend_from_slice(&u32::try_from(n).expect("a count fits").to_le_bytes());
}

fn put_word(out: &mut Vec<u8>, w: &[u64; 4]) {
    for x in w {
        out.extend_from_slice(&x.to_le_bytes());
    }
}

impl Template {
    /// The release form of a replayable template (self-delimiting).
    fn encode(&self, out: &mut Vec<u8>) {
        debug_assert!(self.refuse.is_none() && self.checked);
        out.extend_from_slice(&self.n_addrs.to_le_bytes());
        out.extend_from_slice(&self.n_instrs.to_le_bytes());
        out.extend_from_slice(&self.cap_tables.to_le_bytes());
        for kind in &self.outs {
            put_u32(out, kind.len());
            for o in kind {
                let (tag, x) = match *o {
                    Out::Own(k) => (1u8, k),
                    Out::Port(i) => (2, u64::from(i)),
                    Out::Abs(a) => (3, a),
                };
                out.push(tag);
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        put_u32(out, self.out_shape.len());
        for x in &self.out_shape {
            out.extend_from_slice(&x.to_le_bytes());
        }
        put_u32(out, self.abs_reads.len());
        for (a, w) in &self.abs_reads {
            out.extend_from_slice(&a.to_le_bytes());
            put_word(out, w);
        }
        put_u32(out, self.port_reads.len());
        for x in &self.port_reads {
            out.extend_from_slice(&x.to_le_bytes());
        }
        put_u32(out, self.fresh.len());
        for (o, w) in &self.fresh {
            out.extend_from_slice(&o.to_le_bytes());
            put_word(out, w);
        }
        out.extend_from_slice(&self.body);
    }

    /// [`Self::encode`]'s inverse; `None` on any non-canonical field (an out-wire tag, a port
    /// index past u32, release reads or fresh rows out of order, a lane not canonical).
    fn decode(r: &mut Cur<'_>) -> Option<Self> {
        let n_addrs = r.u64()?;
        let n_instrs = r.u64()?;
        let cap_tables = r.u32()?;
        let mut outs: [Vec<Out>; 4] = Default::default();
        for kind in &mut outs {
            let n = r.count(9)?;
            for _ in 0..n {
                let tag = r.u8()?;
                let x = r.u64()?;
                kind.push(match tag {
                    1 if x < n_addrs => Out::Own(x),
                    2 => Out::Port(u32::try_from(x).ok()?),
                    3 => Out::Abs(x),
                    _ => return None,
                });
            }
        }
        let n = r.count(8)?;
        let out_shape = (0..n).map(|_| r.u64()).collect::<Option<Vec<_>>>()?;
        let canon_word = |w: &[u64; 4]| w.iter().all(|&x| x < P) || *w == NO_WORD;
        let n = r.count(40)?;
        let mut abs_reads = Vec::with_capacity(n);
        for _ in 0..n {
            let (a, w) = (r.u64()?, r.word()?);
            if abs_reads.last().is_some_and(|&(b, _)| b >= a) || !canon_word(&w) {
                return None;
            }
            if w == NO_WORD && a != 0 {
                return None;
            }
            abs_reads.push((a, w));
        }
        let n = r.count(8)?;
        let port_reads = (0..n).map(|_| r.u64()).collect::<Option<Vec<_>>>()?;
        let n = r.count(40)?;
        let mut fresh: Vec<(u64, [u64; 4])> = Vec::with_capacity(n);
        for _ in 0..n {
            let (o, w) = (r.u64()?, r.word()?);
            if fresh.last().is_some_and(|&(b, _)| b >= o)
                || o >= n_addrs
                || !w.iter().all(|&x| x < P)
            {
                return None;
            }
            fresh.push((o, w));
        }
        let body = r.d32()?;
        Some(Template {
            n_addrs,
            n_instrs,
            cap_tables,
            outs,
            out_shape,
            abs_reads,
            port_reads,
            fresh,
            body,
            refuse: None,
            checked: true,
        })
    }
}

impl PieceModes {
    fn encode(&self, order: u8, out: &mut Vec<u8>) {
        out.extend_from_slice(&[
            self.wrap_hash,
            u8::from(self.b3_lean),
            self.cap_mux,
            u8::from(self.witness_mult),
            order,
        ]);
    }
}

impl PieceLib {
    /// The release form (section (d)) of this library's replayable templates, with `order`, the
    /// hint keys and the frozen cuts (by group key). The modes are the library's (none recorded:
    /// a fresh builder's).
    pub(crate) fn release_bytes(
        &self,
        order: u8,
        hints: &[[u8; 32]],
        cuts: &std::collections::BTreeMap<String, Vec<CutCall>>,
    ) -> Vec<u8> {
        let mut out = vec![PIECE_RELEASE_VERSION];
        let modes = self
            .modes
            .unwrap_or_else(|| PieceModes::of(&LfmBuilder::new()));
        modes.encode(order, &mut out);
        let mut entries: Vec<([u8; 32], &[u64], &Template)> = self
            .map
            .values()
            .flatten()
            .filter(|(_, t)| t.refuse.is_none() && t.checked)
            .map(|(k, t)| {
                let label = key_label(k).expect("an exact key starts with its label");
                (key_digest(&label, k), &k[..], t)
            })
            .collect();
        entries.sort_unstable_by_key(|e| e.0);
        // A cut call names its key by index: templates in digest order, then hint keys.
        let tix: HashMap<[u8; 32], u64> = entries
            .iter()
            .enumerate()
            .map(|(i, e)| (e.0, i as u64))
            .collect();
        put_u32(&mut out, entries.len());
        for (d, k, t) in entries {
            out.extend_from_slice(&d);
            put_u32(&mut out, k.len());
            for w in k {
                out.extend_from_slice(&w.to_le_bytes());
            }
            t.encode(&mut out);
        }
        let mut hs = hints.to_vec();
        hs.sort_unstable();
        hs.dedup();
        put_u32(&mut out, hs.len());
        for h in &hs {
            out.extend_from_slice(h);
        }
        put_u32(&mut out, cuts.len());
        for (g, calls) in cuts {
            put_u32(&mut out, g.len());
            out.extend_from_slice(g.as_bytes());
            put_u32(&mut out, calls.len());
            // Each call: its first leaf, its leaf count and its key (2 x index, + 1 for a hint
            // key), each a minimal LEB128 varint; a key the tables lack is written past them (the
            // parser refuses it).
            for c in calls {
                put_var(&mut out, u64::from(c.lo));
                put_var(&mut out, u64::from(c.hi.saturating_sub(c.lo)));
                let k = match c.key {
                    KeyRef::Piece(d) => 2 * tix.get(&d).copied().unwrap_or(tix.len() as u64),
                    KeyRef::Hint(d) => 2 * hs.binary_search(&d).map_or(hs.len(), |i| i) as u64 + 1,
                };
                put_var(&mut out, k);
            }
        }
        out
    }
}

impl PieceRelease {
    /// Parses section (d), strictly: another version, a mode out of range, a template whose
    /// digest is not its key's or whose key does not start with a label, entries out of order or
    /// repeated, a non-canonical field, a cut naming a key the section lacks or calls that
    /// overlap, trailing bytes: each refused by name.
    pub(crate) fn parse(bytes: &[u8]) -> Result<Self, String> {
        let bad = |what: &str| format!("the piece library: {what}");
        let mut r = Cur(bytes);
        if r.u8() != Some(PIECE_RELEASE_VERSION) {
            return Err(bad("another version"));
        }
        let m = r.take(5).ok_or_else(|| bad("truncated modes"))?;
        if m[0] != 0 || m[1] > 1 || m[2] > 3 || m[3] > 1 || !matches!(m[4], 2 | 3) {
            return Err(bad("a mode out of range"));
        }
        let modes = PieceModes {
            wrap_hash: m[0],
            b3_lean: m[1] == 1,
            cap_mux: m[2],
            witness_mult: m[3] == 1,
        };
        let n = r.count(36).ok_or_else(|| bad("truncated templates"))?;
        let mut templates = HashMap::with_capacity(n);
        let mut order: Vec<[u8; 32]> = Vec::with_capacity(n);
        for _ in 0..n {
            let d = r.d32().ok_or_else(|| bad("truncated template"))?;
            if order.last().is_some_and(|l| *l >= d) {
                return Err(bad("templates out of order or repeated"));
            }
            order.push(d);
            let nw = r.count(8).ok_or_else(|| bad("truncated key"))?;
            let words: Box<[u64]> = (0..nw)
                .map(|_| r.u64())
                .collect::<Option<_>>()
                .ok_or_else(|| bad("truncated key"))?;
            let label = key_label(&words).ok_or_else(|| bad("a key without its label"))?;
            if key_digest(&label, &words) != d {
                return Err(bad("a template whose digest is not its key's"));
            }
            let t = Template::decode(&mut r).ok_or_else(|| bad("a template does not decode"))?;
            templates.insert(d, (words, t));
        }
        let n = r.count(32).ok_or_else(|| bad("truncated hint keys"))?;
        let mut hints: Vec<[u8; 32]> = Vec::with_capacity(n);
        for _ in 0..n {
            let h = r.d32().ok_or_else(|| bad("truncated hint key"))?;
            if hints.last().is_some_and(|l| *l >= h) {
                return Err(bad("hint keys out of order or repeated"));
            }
            hints.push(h);
        }
        let n = r.count(8).ok_or_else(|| bad("truncated cuts"))?;
        let mut cuts = HashMap::with_capacity(n);
        let mut last_g: Option<String> = None;
        for _ in 0..n {
            let gl = r.count(1).ok_or_else(|| bad("truncated cut"))?;
            let g = std::str::from_utf8(r.take(gl).ok_or_else(|| bad("truncated cut"))?)
                .map_err(|_| bad("a group key that is not UTF-8"))?
                .to_string();
            if last_g.as_ref().is_some_and(|l| *l >= g) {
                return Err(bad("cuts out of order or repeated"));
            }
            let nc = r.count(3).ok_or_else(|| bad("truncated cut"))?;
            let mut calls: Vec<CutCall> = Vec::with_capacity(nc);
            for _ in 0..nc {
                let (lo, len, k) = (|| Some((r.var()?, r.var()?, r.var()?)))()
                    .ok_or_else(|| bad("a cut call truncated or not a minimal varint"))?;
                let lo = u32::try_from(lo).map_err(|_| bad("a cut call past u32"))?;
                let hi = u32::try_from(len)
                    .ok()
                    .and_then(|n| lo.checked_add(n))
                    .ok_or_else(|| bad("a cut call past u32"))?;
                if hi <= lo || calls.last().is_some_and(|c| c.hi > lo) {
                    return Err(bad("cut calls empty, out of order or overlapping"));
                }
                let i = usize::try_from(k >> 1).unwrap_or(usize::MAX);
                let key = match (k & 1, order.get(i), hints.get(i)) {
                    (0, Some(d), _) => KeyRef::Piece(*d),
                    (1, _, Some(d)) => KeyRef::Hint(*d),
                    _ => return Err(bad("a cut call naming a key the library lacks")),
                };
                calls.push(CutCall { lo, hi, key });
            }
            last_g = Some(g.clone());
            cuts.insert(g, calls);
        }
        if !r.0.is_empty() {
            return Err(bad("trailing bytes"));
        }
        Ok(PieceRelease {
            modes,
            order: m[4],
            templates,
            hints,
            cuts,
        })
    }

    /// Templates, hint keys and frozen cuts held.
    pub(crate) fn sizes(&self) -> (usize, usize, usize) {
        (self.templates.len(), self.hints.len(), self.cuts.len())
    }

    /// A replay library over the pinned templates for one builder (level 1's order 3: the
    /// boundary marks). Refused when `b`'s modes are not the release's.
    #[cfg_attr(not(test), allow(dead_code))] // the verifier's item path (lane I2) takes it
    pub(crate) fn library_for(&self, b: &LfmBuilder) -> Result<Box<PieceLib>, String> {
        let modes = PieceModes::of(b);
        if modes != self.modes {
            return Err(format!(
                "the piece library was recorded under {:?}, the builder runs {modes:?}",
                self.modes
            ));
        }
        let mut lib = PieceLib::new(PieceMode::Replay);
        lib.marks = self.order == 3;
        lib.modes = Some(self.modes);
        for (words, t) in self.templates.values() {
            lib.map
                .entry(bucket(words))
                .or_default()
                .push((words.clone(), t.clone()));
        }
        Ok(Box::new(lib))
    }

    /// The pinned template of one exact key, if any.
    #[cfg_attr(not(test), allow(dead_code))] // the verifier's item path (lane I2) takes it
    pub(crate) fn template(&self, key: &[u64]) -> Option<&Template> {
        let label = key_label(key)?;
        self.template_by_digest(&key_digest(&label, key))
    }

    /// The pinned template of a key digest ([`key_digest`]), if any.
    pub(crate) fn template_by_digest(&self, d: &[u8; 32]) -> Option<&Template> {
        self.templates.get(d).map(|(_, t)| t)
    }

    /// Whether a hint key is pinned.
    #[cfg_attr(not(test), allow(dead_code))] // the verifier's item path (lane I2) takes it
    pub(crate) fn has_hint(&self, key: &[u8; 32]) -> bool {
        self.hints.binary_search(key).is_ok()
    }

    /// A group's frozen call cut (by its key, as the release macros key theirs); `None`: none
    /// (every leaf is glue).
    pub(crate) fn cut_for(&self, group_key: &str) -> Option<&[CutCall]> {
        self.cuts.get(group_key).map(Vec::as_slice)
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

    /// A builder with a closed (empty) pool: the only kind a template is recorded on.
    fn closed() -> LfmBuilder {
        let mut b = LfmBuilder::new().with_uniform_literals(true);
        b.close_pool();
        b
    }

    fn setup() -> (LfmBuilder, Ext, Ext, Ext) {
        let mut b = closed();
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
        let mut b = closed();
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

    /// Piece review F1 (its exploit, inverted): a body whose literal is not in its key (a value
    /// the closure captures). Two records of the key with literals 11 and 12 differ in their
    /// body digest and fresh rows: the key is unstable, refused, and a stripped call at 12 runs
    /// its body (captures 12's lanes), never a replay of 11's.
    #[test]
    fn a_key_without_its_literal_is_refused() {
        let mut b = closed();
        let x = KcBuild::felt_lit(&mut b, FE::from(3u64));
        let x = KcBuild::felt_ext(&mut b, x);
        let k = PieceKey {
            label: "review_stale",
            words: vec![1],
            lits: Vec::new(),
            elits: Vec::new(),
        };
        let call = |b: &mut LfmBuilder, v: FEE| -> Ext {
            let mut p = Ports::<LfmBuilder>::new();
            p.ext_run(&[x]);
            let OutExt(e) = b.piece(&k, &p, |b, _| {
                let c = KcBuild::ext_lit(b, v);
                OutExt(b.emul(c, x))
            });
            e
        };
        let (v1, v2) = (FEE::from(11u64), FEE::from(12u64));
        b.set_pieces(Some(Box::new(PieceLib::new(PieceMode::Full))));
        call(&mut b, v1);
        call(&mut b, v2);
        let mut lib = b.take_pieces().unwrap();
        assert_eq!(lib.unstable.len(), 1, "{:?}", lib.unstable);
        assert_eq!(lib.sizes(), (1, 0));
        let capture = |b: &mut LfmBuilder, v: FEE| {
            census_hook::CAPTURE.with(|c| *c.borrow_mut() = Some(Vec::new()));
            let _ = stripped(|| call(b, v));
            census_hook::CAPTURE.with(|c| c.borrow_mut().take().unwrap())
        };
        lib.mode = PieceMode::Replay;
        b.set_pieces(Some(lib));
        let rep = capture(&mut b, v2);
        let lib = b.take_pieces().unwrap();
        assert_eq!((lib.stats.replayed, lib.stats.misses), (0, 1));
        let lanes: Vec<u64> = ext_word(&v2)
            .iter()
            .map(|x| GoldilocksField::canonical(x.value()))
            .collect();
        assert_eq!(rep, lanes);
    }

    /// Piece review F1, second half: two bodies under one key that differ only in an
    /// instruction's kind (`emul` against `eadd`; equal counts and out-wires) do not agree.
    #[test]
    fn two_bodies_of_one_shape_under_one_key_are_refused() {
        let (mut b, x, y, _) = setup();
        b.set_pieces(Some(Box::new(PieceLib::new(PieceMode::Full))));
        for mul in [true, false] {
            let mut p = Ports::<LfmBuilder>::new();
            p.ext_run(&[x, y]);
            let _ = b.piece(&key(), &p, |b, _| {
                OutExt(if mul { b.emul(x, y) } else { b.eadd(x, y) })
            });
        }
        let lib = b.take_pieces().unwrap();
        assert_eq!(lib.unstable.len(), 1, "{:?}", lib.unstable);
        assert_eq!((lib.sizes(), lib.stats.agreed), ((1, 0), 0));
    }

    /// Piece review F2: a template is never recorded over an open pool (its code constants sit
    /// where earlier parts put them), and a replay declines a template whose release constant
    /// no longer holds its recorded word at its address (the call runs its body).
    #[test]
    fn release_constants_are_checked_by_word() {
        // An open pool: refused.
        let mut b = LfmBuilder::new();
        let x = KcBuild::felt_lit(&mut b, FE::from(3u64));
        let x = KcBuild::felt_ext(&mut b, x);
        b.set_pieces(Some(Box::new(PieceLib::new(PieceMode::Full))));
        let mut p = Ports::<LfmBuilder>::new();
        p.ext_run(&[x]);
        let _ = b.piece(&key(), &p, |b, _| OutExt(b.emul(x, x)));
        let lib = b.take_pieces().unwrap();
        assert_eq!(lib.sizes(), (1, 0));
        assert!(
            lib.refusals.keys().any(|(_, r)| *r == "an open pool"),
            "{:?}",
            lib.refusals
        );
        // A closed pool with release constant 7 at address 1 (after zero), read by the body.
        let rel = |v: u64| {
            let mut b = LfmBuilder::new().with_uniform_literals(true);
            let z = FE::from(0u64);
            b.intern_release(&[[z; 4], [FE::from(v), z, z, z]]);
            b.close_pool();
            let _ = b.seal();
            let x = KcBuild::felt_lit(&mut b, FE::from(3u64));
            let x = KcBuild::felt_ext(&mut b, x);
            (b, x)
        };
        let body = |b: &mut LfmBuilder, x: Ext| -> Ext {
            let mut p = Ports::<LfmBuilder>::new();
            p.ext_run(&[x]);
            let OutExt(e) = b.piece(&key(), &p, |b, _| {
                let c = KcBuild::ext_const_use(b, ConstUse::Pool(FEE::from(7u64)));
                OutExt(b.emul(c, x))
            });
            e
        };
        let (mut b, x) = rel(7);
        b.set_pieces(Some(Box::new(PieceLib::new(PieceMode::Full))));
        body(&mut b, x);
        let mut lib = b.take_pieces().unwrap();
        assert_eq!(lib.sizes(), (1, 1), "{:?}", lib.refusals);
        lib.mode = PieceMode::Replay;
        // The same release: replayed.
        b.set_pieces(Some(lib));
        stripped(|| body(&mut b, x));
        let mut lib = b.take_pieces().unwrap();
        assert_eq!((lib.stats.replayed, lib.stats.stale), (1, 0));
        // Another release word at that address: declined, the body runs.
        let (mut b2, x2) = rel(8);
        lib.stats = Default::default();
        b2.set_pieces(Some(lib));
        stripped(|| body(&mut b2, x2));
        let lib = b2.take_pieces().unwrap();
        assert_eq!(
            (lib.stats.replayed, lib.stats.stale, lib.stats.misses),
            (0, 1, 1)
        );
    }

    /// Piece review F3: a library is taken only under the modes it was recorded under (another
    /// builder mode runs the body), and a call inside an admitted K / C body (code rows set) runs
    /// its body.
    #[test]
    fn pieces_run_their_body_under_other_modes_and_code_rows() {
        let (mut b, x, y, _) = setup();
        b.set_pieces(Some(Box::new(PieceLib::new(PieceMode::Full))));
        call(&mut b, x, y, None, false);
        let mut lib = b.take_pieces().unwrap();
        assert_eq!(lib.sizes(), (1, 1));
        lib.mode = PieceMode::Replay;
        // A lean builder: other modes.
        let mut b2 = LfmBuilder::new()
            .with_b3_lean(true)
            .with_uniform_literals(true);
        b2.close_pool();
        let x2 = KcBuild::felt_lit(&mut b2, FE::from(3u64));
        let y2 = KcBuild::felt_lit(&mut b2, FE::from(5u64));
        let (x2, y2) = (
            KcBuild::felt_ext(&mut b2, x2),
            KcBuild::felt_ext(&mut b2, y2),
        );
        b2.set_pieces(Some(lib));
        stripped(|| call(&mut b2, x2, y2, None, false));
        let mut lib = b2.take_pieces().unwrap();
        assert_eq!((lib.stats.replayed, lib.stats.other_modes), (0, 1));
        // Code rows set: the body runs, the library is not consulted.
        b.set_kc_codes(Some(&[]));
        lib.stats = Default::default();
        b.set_pieces(Some(lib));
        stripped(|| call(&mut b, x, y, None, false));
        b.set_kc_codes(None);
        let lib = b.take_pieces().unwrap();
        assert_eq!((lib.stats.calls, lib.stats.replayed), (0, 0));
    }

    /// Piece review F4: the release form round-trips (a replay from the parsed library matches
    /// the recording), its parser is strict (each corruption refused by name), and a builder
    /// under other modes is refused the library.
    #[test]
    fn the_release_library_round_trips_and_parses_strictly() {
        use super::{CutCall, KeyRef, PieceRelease, key_digest};
        let (mut b, x, y, _) = setup();
        b.set_pieces(Some(Box::new(PieceLib::new(PieceMode::Full))));
        let n0 = b.next_addr();
        let e = call(&mut b, x, y, None, false);
        let off = e.0.0 - n0;
        let lib = b.take_pieces().unwrap();
        let (words, _) = lib.map.values().flatten().next().unwrap();
        let d = key_digest(b"piece_test", words);
        let hint = [7u8; 32];
        let mut cuts = std::collections::BTreeMap::new();
        cuts.insert(
            "g".to_string(),
            vec![
                CutCall {
                    lo: 0,
                    hi: 2,
                    key: KeyRef::Piece(d),
                },
                CutCall {
                    lo: 3,
                    hi: 4,
                    key: KeyRef::Hint(hint),
                },
            ],
        );
        let bytes = lib.release_bytes(3, &[hint], &cuts);
        let rel = PieceRelease::parse(&bytes).unwrap();
        assert_eq!(rel.sizes(), (1, 1, 1));
        assert!(rel.template(words).is_some() && rel.has_hint(&hint));
        assert_eq!(rel.cut_for("g").unwrap(), &cuts["g"][..]);
        assert!(rel.cut_for("h").is_none());
        // A replay from the parsed library.
        let lib2 = rel.library_for(&b).unwrap();
        assert!(lib2.marks);
        b.set_pieces(Some(lib2));
        let n2 = b.next_addr();
        let (e2, _) = stripped(|| call(&mut b, x, y, None, false));
        assert_eq!(b.take_pieces().unwrap().stats.replayed, 1);
        assert_eq!(e2.0.0 - n2, off);
        // Strict: version, trailing bytes, a template byte, a cut naming a missing key.
        let refused = |t: &[u8], what: &str| {
            let e = PieceRelease::parse(t).err().expect("refused");
            assert!(e.contains(what), "{e}");
        };
        let mut t = bytes.clone();
        t[0] = 1; // the earlier release form (41-byte cut calls)
        refused(&t, "another version");
        let mut t = bytes.clone();
        t.push(0);
        refused(&t, "trailing bytes");
        let mut t = bytes.clone();
        t[1] = 1;
        refused(&t, "a mode out of range");
        // The template's digest (after version, modes and the count).
        let mut t = bytes.clone();
        t[10] ^= 1;
        refused(&t, "digest");
        let mut bad = cuts.clone();
        bad.get_mut("g").unwrap()[0].key = KeyRef::Piece([1; 32]);
        refused(&lib.release_bytes(3, &[hint], &bad), "lacks");
        let mut bad = cuts.clone();
        bad.get_mut("g").unwrap()[1].lo = 1;
        refused(&lib.release_bytes(3, &[hint], &bad), "overlapping");
        // Another builder mode: refused.
        let lean = {
            let mut b = LfmBuilder::new()
                .with_b3_lean(true)
                .with_uniform_literals(true);
            b.close_pool();
            b
        };
        assert!(rel.library_for(&lean).is_err());
    }
}
