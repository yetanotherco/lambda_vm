//! Test-only items of the level-1 walk: the memo and macro file writers, the flat schedule.

use super::*;

/// The memo's heap bytes: (records, their bytes); a record held in two states counts once each.
pub(crate) fn memo_bytes(memo: &HashMap<String, MemoState>) -> (usize, usize) {
    let mut n = 0usize;
    let mut b = 0usize;
    for (k, v) in memo {
        b += k.len();
        if let MemoState::One(r) | MemoState::Confirmed(r) = v {
            n += 1;
            b += r.heap_bytes();
        }
    }
    (n, b)
}

thread_local! {
    /// Tests: every leaf's structural digest forced to this value (a forced collision).
    pub(super) static FORCE_DIGEST: std::cell::Cell<Option<u128>> = const { std::cell::Cell::new(None) };
}

/// [`cut_raw`] as a tree of the scopes (the form it had; tests compare the two).
pub(super) fn cut_raw_tree(
    n_instrs: usize,
    marks: &[(usize, &'static str, bool)],
) -> Result<Vec<(usize, usize, &'static str, bool)>, String> {
    struct Node {
        lo: usize,
        hi: usize,
        label: &'static str,
        kids: Vec<usize>,
    }
    let mut nodes = vec![Node {
        lo: 0,
        hi: n_instrs,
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
    let gap = |lo: usize,
               hi: usize,
               label: &'static str,
               out: &mut Vec<(usize, usize, &'static str, bool)>| {
        out.push((lo, hi, label, true));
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
            out.push((n.lo, n.hi, n.label, false));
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

thread_local! {
    /// Segment census: the class of the group `record_group` records next.
    pub(super) static SEG_CLASS: std::cell::Cell<char> = const { std::cell::Cell::new('?') };
}

/// The release prologue's digest: BLAKE3 over a domain tag, the constant count, then each
/// release constant's address and canonical lanes, in program order (the K / C key's pin of the
/// prologue every pooled request resolves against).
pub(crate) fn prologue_digest(instrs: &[Instr]) -> [u8; 32] {
    let consts: Vec<(u64, [u64; 4])> = instrs
        .iter()
        .filter_map(|ins| match ins {
            Instr::Const { out, value, .. } => {
                Some((out.0, core::array::from_fn(|i| canon(&value[i]))))
            }
            _ => None,
        })
        .collect();
    prologue_digest_of(&consts)
}

/// `schedule_of_v2`: the per-leaf schedule of `plan`'s closed block, front, groups, tail.
pub(crate) fn schedule_of_v2(
    ctx: &Ctx<'_>,
    plan: &WhirBlockPlan,
    workers: usize,
    st: &mut Stats,
) -> Result<Vec<Flat>, String> {
    schedule_of_v2_of(ctx, plan, PartsOf::Closed, workers, st)
}

/// [`schedule_of_v2`] for the program `of` names: the closed block, or a two-card range leaf
/// (its front, its groups, its tail: [`super::super::super::whir_block`]'s `emit_leaf_over`).
pub(crate) fn schedule_of_v2_of(
    ctx: &Ctx<'_>,
    plan: &WhirBlockPlan,
    of: PartsOf,
    workers: usize,
    st: &mut Stats,
) -> Result<Vec<Flat>, String> {
    let t_all = Instant::now();
    let parts = walk_parts(ctx, plan, of, workers, st)?;
    let flats = expand_parts(&parts, workers, st);
    st.total_ms = t_all.elapsed().as_secs_f64() * 1e3;
    Ok(flats)
}

/// What the verifier cut before: every leaf expanded, then [`super::super::affine_runs`] of each part
/// (the front, each group, the tail: version 2's unit edges). Returns the entries and the leaves.
pub(super) fn leaf_runs(flats: &[Flat]) -> (Vec<Entry>, usize) {
    let mut out = Vec::new();
    let mut leaves = 0usize;
    for f in flats {
        let per: Vec<(u128, &[u64])> = (0..f.len()).map(|k| (f.bodies[k], f.words_of(k))).collect();
        let mut es = super::super::affine_runs(&per, |p| p.0, |p| p.1);
        for e in &mut es {
            e.first_seg += leaves;
        }
        out.extend(es);
        leaves += per.len();
    }
    (out, leaves)
}

/// `a` and `b` entry for entry, or the first difference.
pub(super) fn entries_equal(a: &[Entry], b: &[Entry]) -> Result<(), String> {
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        if (x.body, x.first_seg, x.count, x.seg_stride)
            != (y.body, y.first_seg, y.count, y.seg_stride)
            || x.base != y.base
            || x.stride != y.stride
        {
            return Err(format!(
                "entry {i}: {:x} leaf {} x{} base {:?} stride {:?} | {:x} leaf {} x{} base {:?} \
                 stride {:?}",
                x.body,
                x.first_seg,
                x.count,
                &x.base[..x.base.len().min(6)],
                &x.stride[..x.stride.len().min(6)],
                y.body,
                y.first_seg,
                y.count,
                &y.base[..y.base.len().min(6)],
                &y.stride[..y.stride.len().min(6)]
            ));
        }
    }
    if a.len() != b.len() {
        return Err(format!("{} entries against {}", a.len(), b.len()));
    }
    Ok(())
}

/// Flat entries (affine runs of one body) from v2's leaves, as v1's flat schedule builds them.
pub(crate) fn entries_of(v2: &[Flat]) -> (Vec<Entry>, Vec<u128>, u64) {
    let per: Vec<(u128, &[u64])> = v2
        .iter()
        .flat_map(|f| (0..f.len()).map(move |k| (f.bodies[k], f.words_of(k))))
        .collect();
    let mut out = Vec::new();
    let mut wt = 0u64;
    let mut i = 0usize;
    while i < per.len() {
        let (h, w0) = per[i];
        let mut count = 1usize;
        let mut stride: Vec<i64> = vec![0; w0.len()];
        if i + 1 < per.len() && per[i + 1].0 == h {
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
            if fits(1, per[i + 1].1) {
                stride = d.clone();
                count = 2;
                while i + count < per.len()
                    && per[i + count].0 == h
                    && fits(count, per[i + count].1)
                {
                    count += 1;
                }
            }
        }
        wt += w0.len() as u64;
        out.push(Entry {
            body: h,
            first_seg: i,
            count: count as u32,
            seg_stride: 1,
            base: w0.to_vec(),
            stride,
        });
        i += count;
    }
    (out, per.iter().map(|p| p.0).collect(), wt)
}

pub(super) fn rc_bytes(v: &mut Vec<u8>, r: &Rc) {
    let (t, a, b) = match *r {
        Rc::Own(x) => (0u8, x, 0),
        Rc::B3(x) => (1, x, 0),
        Rc::B2(x) => (2, x, 0),
        Rc::Carried(x) => (3, x as u64, 0),
        Rc::Answer(x) => (4, x as u64, 0),
        Rc::FrontEnd(x) => (5, x, 0),
        Rc::Val(x) => (6, x, 0),
        Rc::Aff(x, y) => (7, x, y),
        Rc::Slot(x) => (8, x, 0),
    };
    v.push(t);
    v.extend_from_slice(&a.to_le_bytes());
    v.extend_from_slice(&b.to_le_bytes());
}

/// One record's bytes (little endian): its fields in order.
pub(super) fn record_bytes(r: &GroupRec) -> Vec<u8> {
    let mut v = Vec::new();
    let u64s = |v: &mut Vec<u8>, xs: &[u64]| {
        v.extend_from_slice(&(xs.len() as u64).to_le_bytes());
        for x in xs {
            v.extend_from_slice(&x.to_le_bytes());
        }
    };
    v.extend_from_slice(&(r.runs.len() as u64).to_le_bytes());
    for run in &r.runs {
        v.extend_from_slice(&run.body.to_le_bytes());
        v.extend_from_slice(&run.count.to_le_bytes());
        v.extend_from_slice(&(run.base.len() as u32).to_le_bytes());
        for (x, d) in run.base.iter().zip(&run.stride) {
            rc_bytes(&mut v, x);
            v.extend_from_slice(&d.to_le_bytes());
        }
    }
    u64s(&mut v, &r.slots);
    for x in [r.addrs, r.b3, r.b2] {
        v.extend_from_slice(&x.to_le_bytes());
    }
    u64s(
        &mut v,
        &r.outputs
            .iter()
            .flat_map(|&(a, b)| [a, b])
            .collect::<Vec<_>>(),
    );
    u64s(&mut v, &r.unread);
    v.extend_from_slice(&(r.front_reads.len() as u64).to_le_bytes());
    for x in &r.front_reads {
        rc_bytes(&mut v, x);
    }
    v.extend_from_slice(&r.label.to_le_bytes());
    v.push(r.label_fixed as u8);
    v.extend_from_slice(&r.stream);
    v
}

/// Reads one record [`record_bytes`] wrote.
pub(super) fn record_of(d: &[u8]) -> Result<GroupRec, String> {
    struct Cur<'d> {
        d: &'d [u8],
        at: usize,
    }
    impl Cur<'_> {
        fn take(&mut self, n: usize) -> Result<&[u8], String> {
            let s = self
                .d
                .get(self.at..self.at + n)
                .ok_or("a truncated memo record")?;
            self.at += n;
            Ok(s)
        }
        fn u64(&mut self) -> Result<u64, String> {
            Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
        }
        fn rc(&mut self) -> Result<Rc, String> {
            let t = self.take(1)?[0];
            let (a, b) = (self.u64()?, self.u64()?);
            Ok(match t {
                0 => Rc::Own(a),
                1 => Rc::B3(a),
                2 => Rc::B2(a),
                3 => Rc::Carried(a as u32),
                4 => Rc::Answer(a as u32),
                5 => Rc::FrontEnd(a),
                6 => Rc::Val(a),
                7 => Rc::Aff(a, b),
                8 => Rc::Slot(a),
                _ => return Err("a memo recipe tag".into()),
            })
        }
        fn u64s(&mut self) -> Result<Vec<u64>, String> {
            let n = self.u64()? as usize;
            (0..n).map(|_| self.u64()).collect()
        }
        fn rcs(&mut self) -> Result<Vec<Rc>, String> {
            let n = self.u64()? as usize;
            (0..n).map(|_| self.rc()).collect()
        }
    }
    let mut c = Cur { d, at: 0 };
    let nr = c.u64()? as usize;
    let mut runs = Vec::with_capacity(nr.min(1 << 16));
    for _ in 0..nr {
        let body = u128::from_le_bytes(c.take(16)?.try_into().unwrap());
        let count = u32::from_le_bytes(c.take(4)?.try_into().unwrap());
        let n = u32::from_le_bytes(c.take(4)?.try_into().unwrap()) as usize;
        let mut base = Vec::with_capacity(n.min(1 << 10));
        let mut stride = Vec::with_capacity(n.min(1 << 10));
        for _ in 0..n {
            base.push(c.rc()?);
            stride.push(c.u64()? as i64);
        }
        runs.push(Run {
            body,
            count,
            base,
            stride,
        });
    }
    let slots = c.u64s()?;
    let (addrs, b3, b2) = (c.u64()?, c.u64()?, c.u64()?);
    let flat = c.u64s()?;
    if flat.len() % 2 != 0 {
        return Err("a memo record's outputs are not pairs".into());
    }
    let outputs: Vec<(u64, u64)> = flat.chunks(2).map(|p| (p[0], p[1])).collect();
    let unread = c.u64s()?;
    let front_reads = c.rcs()?;
    let label = c.u64()?;
    let label_fixed = c.take(1)?[0] != 0;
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

/// The release memo being written: confirmed records appended to `path` as they are confirmed
/// (nothing held), the index (key, offset, length) written beside it at `path.idx` by
/// [`MemoStore::finish`].
pub(crate) struct MemoStore {
    pub(super) path: String,
    pub(super) inner: Mutex<(std::fs::File, u64, Vec<(String, u64, u64)>)>,
    /// When set, only these keys' records are written; the others are counted
    /// ([`MemoStore::counted`]: records, bytes).
    pub(super) only: Option<std::collections::HashSet<String>>,
    /// When set, only the keys of these macro classes ([`macro_key_class`]: `K`, `C`) are written.
    pub(super) classes: Option<String>,
    pub(super) counted: Mutex<(usize, u64)>,
}

impl MemoStore {
    #[cfg(test)]
    pub(crate) fn create(
        path: &str,
        only: Option<std::collections::HashSet<String>>,
    ) -> std::io::Result<Self> {
        Ok(Self {
            path: path.to_string(),
            inner: Mutex::new((std::fs::File::create(path)?, 0, Vec::new())),
            only,
            classes: None,
            counted: Mutex::new((0, 0)),
        })
    }
    #[cfg(test)]
    /// Writes only the keys of the macro classes `classes` (`K`, `C`).
    pub(crate) fn with_classes(mut self, classes: Option<String>) -> Self {
        self.classes = classes;
        self
    }
    #[cfg(test)]
    /// Every confirmed record, written or not: (records, bytes).
    pub(crate) fn counted(&self) -> (usize, u64) {
        *self.counted.lock().unwrap()
    }
    pub(super) fn append(&self, key: &str, rec: &GroupRec) -> std::io::Result<()> {
        use std::io::Write as _;
        let b = record_bytes(rec);
        {
            let mut c = self.counted.lock().unwrap();
            c.0 += 1;
            c.1 += (key.len() + b.len()) as u64;
        }
        if self.only.as_ref().is_some_and(|o| !o.contains(key)) {
            return Ok(());
        }
        if self
            .classes
            .as_ref()
            .is_some_and(|c| !macro_key_class(key).is_some_and(|k| c.contains(k)))
        {
            return Ok(());
        }
        let mut g = self.inner.lock().unwrap();
        let at = g.1;
        g.0.write_all(&b)?;
        g.1 += b.len() as u64;
        g.2.push((key.to_string(), at, b.len() as u64));
        Ok(())
    }
    #[cfg(test)]
    /// Writes the index; returns (records, bytes).
    pub(crate) fn finish(&self) -> std::io::Result<(usize, u64)> {
        let g = self.inner.lock().unwrap();
        let mut v: Vec<u8> = b"S2MIDX04".to_vec();
        v.extend_from_slice(&(g.2.len() as u64).to_le_bytes());
        for (k, at, len) in &g.2 {
            v.extend_from_slice(&(k.len() as u64).to_le_bytes());
            v.extend_from_slice(k.as_bytes());
            v.extend_from_slice(&at.to_le_bytes());
            v.extend_from_slice(&len.to_le_bytes());
        }
        std::fs::write(format!("{}.idx", self.path), &v)?;
        Ok((g.2.len(), g.1))
    }
}

/// A release memo read lazily: its index in memory, a record read from the file the first
/// time its key is asked for.
pub(crate) struct MemoIndex {
    pub(super) file: Mutex<std::fs::File>,
    pub(super) idx: HashMap<String, (u64, u64)>,
}

impl MemoIndex {
    #[cfg(test)]
    pub(crate) fn open(path: &str) -> Result<Self, String> {
        let d = std::fs::read(format!("{path}.idx")).map_err(|e| format!("{path}.idx: {e}"))?;
        if d.len() < 16 || &d[..8] != b"S2MIDX04" {
            return Err(format!("{path}.idx: not a memo index"));
        }
        let u = |d: &[u8], at: usize| -> Result<u64, String> {
            Ok(u64::from_le_bytes(
                d.get(at..at + 8)
                    .ok_or("a truncated memo index")?
                    .try_into()
                    .unwrap(),
            ))
        };
        let n = u(&d, 8)? as usize;
        let mut at = 16usize;
        let mut idx = HashMap::with_capacity(n);
        for _ in 0..n {
            let kl = u(&d, at)? as usize;
            at += 8;
            let key = String::from_utf8(d.get(at..at + kl).ok_or("a memo key")?.to_vec())
                .map_err(|_| "a memo key")?;
            at += kl;
            let (o, l) = (u(&d, at)?, u(&d, at + 8)?);
            at += 16;
            idx.insert(key, (o, l));
        }
        Ok(Self {
            file: Mutex::new(std::fs::File::open(path).map_err(|e| format!("{path}: {e}"))?),
            idx,
        })
    }
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.idx.len()
    }
    #[cfg(test)]
    pub(crate) fn has(&self, key: &str) -> bool {
        self.idx.contains_key(key)
    }
    /// The record of `key`, read from the file; `None` when the memo has no such key.
    pub(super) fn read(&self, key: &str) -> Option<Result<GroupRec, String>> {
        use std::io::{Read as _, Seek as _};
        let &(at, len) = self.idx.get(key)?;
        let mut b = vec![0u8; len as usize];
        let r = (|| {
            let mut f = self.file.lock().unwrap();
            f.seek(std::io::SeekFrom::Start(at))
                .map_err(|e| e.to_string())?;
            f.read_exact(&mut b).map_err(|e| e.to_string())?;
            drop(f);
            record_of(&b)
        })();
        Some(r)
    }
}

/// The release macros of K and C groups (change L, stored macros): per structural key, a
/// group's record without its literal lanes.
pub(crate) struct Macros {
    pub(crate) recs: HashMap<String, Arc<GroupRec>>,
    /// The file's header digest ([`MacroFile::digest`]).
    pub(crate) digest: MacroDigest,
}

/// LEB128 of `x` (at most 10 bytes).
pub(super) fn put_var(v: &mut Vec<u8>, mut x: u64) {
    while x >= 0x80 {
        v.push(x as u8 | 0x80);
        x >>= 7;
    }
    v.push(x as u8);
}

/// One recipe, compact: its tag, its first payload as LEB128, and the second only for `Rc::Aff`
/// (every other kind has none).
pub(super) fn rc4_bytes(v: &mut Vec<u8>, r: &Rc) {
    let (t, a) = match *r {
        Rc::Own(x) => (0u8, x),
        Rc::B3(x) => (1, x),
        Rc::B2(x) => (2, x),
        Rc::Carried(x) => (3, x as u64),
        Rc::Answer(x) => (4, x as u64),
        Rc::FrontEnd(x) => (5, x),
        Rc::Val(x) => (6, x),
        Rc::Aff(x, _) => (7, x),
        Rc::Slot(x) => (8, x),
    };
    v.push(t);
    put_var(v, a);
    if let Rc::Aff(_, y) = *r {
        put_var(v, y);
    }
}

/// One record of a `DBMAC004` file (little endian, LEB128 counts and words): the record's bodies
/// once each (16 bytes each, in first use), then per run its body's number, its count and width,
/// a flag for a stride that is not all zero (then the strides, zigzag), and its recipes
/// ([`rc4_bytes`]); then the literal lanes, the three bases, the outputs, the `unread` offsets
/// (zigzag deltas), the front reads, the label, `label_fixed` (0 or 1) and the stream digest.
pub(super) fn record4_bytes(r: &GroupRec) -> Vec<u8> {
    let mut v = Vec::new();
    let zig = |x: i64| ((x << 1) ^ (x >> 63)) as u64;
    let mut bodies: Vec<u128> = Vec::new();
    let mut body_no: HashMap<u128, u64> = HashMap::new();
    let nos: Vec<u64> = r
        .runs
        .iter()
        .map(|run| {
            *body_no.entry(run.body).or_insert_with(|| {
                bodies.push(run.body);
                bodies.len() as u64 - 1
            })
        })
        .collect();
    put_var(&mut v, bodies.len() as u64);
    for b in &bodies {
        v.extend_from_slice(&b.to_le_bytes());
    }
    put_var(&mut v, r.runs.len() as u64);
    for (run, no) in r.runs.iter().zip(nos) {
        assert_eq!(
            run.stride.len(),
            run.base.len(),
            "a run's strides and recipes differ in number"
        );
        put_var(&mut v, no);
        put_var(&mut v, run.count as u64);
        put_var(&mut v, run.base.len() as u64);
        let strided = run.stride.iter().any(|&d| d != 0);
        v.push(strided as u8);
        for x in &run.base {
            rc4_bytes(&mut v, x);
        }
        if strided {
            for &d in &run.stride {
                put_var(&mut v, zig(d));
            }
        }
    }
    let vars = |v: &mut Vec<u8>, xs: &mut dyn ExactSizeIterator<Item = u64>| {
        put_var(v, xs.len() as u64);
        xs.for_each(|x| put_var(v, x));
    };
    vars(&mut v, &mut r.slots.iter().copied());
    for x in [r.addrs, r.b3, r.b2] {
        put_var(&mut v, x);
    }
    vars(
        &mut v,
        &mut r
            .outputs
            .iter()
            .flat_map(|&(a, b)| [a, b])
            .collect::<Vec<_>>()
            .into_iter(),
    );
    let mut prev = 0u64;
    let deltas: Vec<u64> = r
        .unread
        .iter()
        .map(|&x| zig(x.wrapping_sub(std::mem::replace(&mut prev, x)) as i64))
        .collect();
    vars(&mut v, &mut deltas.into_iter());
    put_var(&mut v, r.front_reads.len() as u64);
    for x in &r.front_reads {
        rc4_bytes(&mut v, x);
    }
    put_var(&mut v, r.label);
    v.push(r.label_fixed as u8);
    v.extend_from_slice(&r.stream);
    v
}

/// A macro file ([`MacroFile`]) of `recs`, in the order given.
pub(crate) fn macros_bytes(recs: &[(String, GroupRec)]) -> Vec<u8> {
    let bodies: Vec<(&str, Vec<u8>)> = recs
        .iter()
        .map(|(k, r)| (k.as_str(), record4_bytes(r)))
        .collect();
    macros_file_of(&bodies)
}

/// A macro file of records already encoded ([`record4_bytes`]), in the order given.
pub(super) fn macros_file_of(recs: &[(&str, Vec<u8>)]) -> Vec<u8> {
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
pub(super) fn macros_file<'a>(head: &[u8], recs: impl Iterator<Item = &'a [u8]>) -> Vec<u8> {
    let mut v = MACROS_MAGIC.to_vec();
    v.push(MACRO_DIGEST as u8);
    v.extend_from_slice(&macro_header_digest(head));
    v.extend_from_slice(&(head.len() as u64).to_le_bytes());
    v.extend_from_slice(head);
    recs.for_each(|b| v.extend_from_slice(b));
    v
}

/// The records of a `DBMAC003` file (the format before [`MacroFile`]'s), in its order, each
/// decoded with the record codec of that format ([`record_of`]); its digest is checked. The
/// release tool's converter and the decode-equal check use it; no verifier reads that format.
pub(crate) fn macros_v3_records(d: &[u8]) -> Result<Vec<(String, GroupRec)>, String> {
    if d.len() < 48 || &d[..8] != b"DBMAC003" {
        return Err("not a DBMAC003 file".into());
    }
    if d[8..40] != *blake3::hash(&d[40..]).as_bytes() {
        return Err("the DBMAC003 digest differs from its header".into());
    }
    let mut at = 40usize;
    let mut take = |n: usize| -> Result<&[u8], String> {
        let end = at
            .checked_add(n)
            .filter(|&e| e <= d.len())
            .ok_or_else(|| format!("truncated at byte {at}"))?;
        Ok(&d[std::mem::replace(&mut at, end)..end])
    };
    let u64_ = |s: &[u8]| u64::from_le_bytes(s.try_into().expect("8 bytes")) as usize;
    let n = u64_(take(8)?);
    let mut out = Vec::with_capacity(n.min(1 << 16));
    for no in 0..n {
        let kl = u64_(take(8)?);
        let key = std::str::from_utf8(take(kl)?)
            .map_err(|_| format!("macro {no}: a key that is not UTF-8"))?
            .to_string();
        let rl = u64_(take(8)?);
        let rec = record_of(take(rl)?).map_err(|e| format!("macro {no}: {e}"))?;
        out.push((key, rec));
    }
    if at != d.len() {
        return Err(format!("{} bytes past the last macro", d.len() - at));
    }
    Ok(out)
}

/// Every record of a macro file at once ([`MacroFile`]), for the tests that walk them all.
pub(crate) fn parse_macros(d: &[u8]) -> Result<Macros, String> {
    let f = MacroFile::open(d.to_vec())?;
    let recs = f.recs.keys().map(|k| {
        let rec = f.get(k).expect("a key of the file")?;
        Ok((k.clone(), rec))
    });
    Ok(Macros {
        recs: recs.collect::<Result<_, String>>()?,
        digest: f.digest,
    })
}

/// The walk's level-1 schedule of one program (the closed block, or one two-card range leaf):
/// what a key-reading verifier evaluates, with no whole-program emission (only the front, the
/// tail and the groups the memo does not hold are emitted, each on a builder of its own).
pub(crate) struct WalkSchedule {
    /// Per leaf, in program order: its template id (the release ROM's key).
    pub(crate) seg_body: Vec<u128>,
    /// Per leaf: its words, `words[word_off[i]..word_off[i + 1]]`: write base, B3L row base,
    /// B2L row base, one word per outside run, then (from its body's `val0`) its literal lanes.
    pub(crate) words: Vec<u64>,
    pub(crate) word_off: Vec<u32>,
    /// The leaves as entries (affine runs of one template), as the prover's paged order cuts them.
    #[allow(dead_code)] // made for its time ([`Stats::layout_ms`])
    pub(crate) entries: Vec<Entry>,
    /// Each chip's pages ([`layout`], B3L included; the prover keeps B3L in emission order).
    #[allow(dead_code)]
    pub(crate) pages: Vec<Vec<Page>>,
    /// Template ids the release ROM lacks (closure misses), distinct, in id order.
    pub(crate) missing: Vec<u128>,
}

/// [`WalkSchedule`] of program `of` of `plan`. `release`: the release ROM's ids (a miss is an id
/// outside it); the bodies themselves are read from `ctx.rom`, where a miss's derived body is held.
/// `with_pages`: also the entries and the page layout (a verifier lays out its own pages and asks
/// for none; they are left empty then).
#[allow(clippy::too_many_arguments)]
pub(crate) fn schedule_plan(
    ctx: &Ctx<'_>,
    plan: &WhirBlockPlan,
    of: PartsOf,
    release: &std::collections::HashSet<u128>,
    workers: usize,
    with_pages: bool,
    st: &mut Stats,
) -> Result<WalkSchedule, String> {
    let t_all = Instant::now();
    let parts = walk_parts(ctx, plan, of, workers, st)?;
    let flats = expand_parts(&parts, workers, st);
    st.total_ms = t_all.elapsed().as_secs_f64() * 1e3;
    // `S2_ENTRIES=1`: the verifier's direct entries ([`entries_of_parts`]) against the affine runs
    // of the expanded leaves, entry for entry (the gate of the hierarchical schedule).
    if with_pages && std::env::var("S2_ENTRIES").is_ok_and(|v| v == "1") {
        let t = Instant::now();
        let r = entries_of_parts(&parts, workers);
        st.entries_ms += t.elapsed().as_secs_f64() * 1e3;
        let (want, n) = leaf_runs(&flats);
        let r = r.and_then(|(mine, leaves, literal)| {
            st.leaves += leaves;
            st.entries += mine.len();
            st.literal_leaves += literal;
            entries_equal(&mine, &want)?;
            (leaves == n)
                .then_some(())
                .ok_or_else(|| format!("{leaves} leaves against {n}"))
        });
        // Two-card: one comparison a range leaf; the first difference is kept.
        st.entries_cmp = Some(match st.entries_cmp.take() {
            Some(Err(e)) => Err(e),
            _ => r,
        });
    }
    let t = Instant::now();
    let n: usize = flats.iter().map(|f| f.len()).sum();
    let mut seg_body = Vec::with_capacity(n);
    let mut words = Vec::with_capacity(flats.iter().map(|f| f.words.len()).sum());
    let mut word_off = Vec::with_capacity(n + 1);
    word_off.push(0u32);
    for f in &flats {
        if f.off.first().is_some_and(|&o| o != 0)
            || f.off.last().is_some_and(|&o| o as usize != f.words.len())
            || f.off.len().saturating_sub(1) != f.bodies.len()
        {
            return Err("schedule v2: a part's leaves do not cover its words".into());
        }
        let base = words.len() as u32;
        seg_body.extend_from_slice(&f.bodies);
        words.extend_from_slice(&f.words);
        word_off.extend(f.off.iter().skip(1).map(|o| o + base));
    }
    // The distinct ids (a run of one template repeats its id), then those the release ROM lacks.
    let mut distinct: IdMap<u128, ()> = IdMap::default();
    let mut last = None;
    for b in &seg_body {
        if last != Some(*b) {
            distinct.insert(*b, ());
            last = Some(*b);
        }
    }
    let mut missing: Vec<u128> = distinct
        .into_keys()
        .filter(|b| !release.contains(b))
        .collect();
    missing.sort_unstable();
    st.flat_ms += t.elapsed().as_secs_f64() * 1e3;
    let (entries, pages) = if with_pages {
        let t = Instant::now();
        let (entries, _, _) = entries_of(&flats);
        let romv: RomMap = {
            let r = ctx.rom.lock().unwrap();
            let mut m = RomMap::default();
            for e in &entries {
                if let std::collections::hash_map::Entry::Vacant(v) = m.entry(e.body) {
                    v.insert(r[&e.body].clone().ok_or("a used body is not held")?);
                }
            }
            m
        };
        let pages = layout(&entries, &romv);
        st.layout_ms += t.elapsed().as_secs_f64() * 1e3;
        (entries, pages)
    } else {
        (Vec::new(), Vec::new())
    };
    Ok(WalkSchedule {
        seg_body,
        words,
        word_off,
        entries,
        pages,
        missing,
    })
}

/// [`schedule_plan`] of a statement: its level-1 plan (one card), or under a two-card range
/// file's leaf map `map` its cluster plan and one schedule per range leaf.
pub(crate) fn schedule(
    ctx: &Ctx<'_>,
    elf: &[u8],
    statement: &crate::block_whir::OwnedBlockStatement,
    map: Option<&super::super::super::cluster_levels::LeafMap>,
    release: &std::collections::HashSet<u128>,
    workers: usize,
    st: &mut Stats,
) -> Result<Vec<WalkSchedule>, String> {
    schedule_with_roots(ctx, elf, statement, map, None, release, workers, st)
}

/// [`schedule`] with the plan's prepared roots given (`roots`: per prepared stack its group and
/// roots) instead of committed: the plan commits nothing (a measurement of a perfect lookup).
pub(crate) fn schedule_with_roots(
    ctx: &Ctx<'_>,
    elf: &[u8],
    statement: &crate::block_whir::OwnedBlockStatement,
    map: Option<&super::super::super::cluster_levels::LeafMap>,
    roots: Option<&[(usize, Vec<multilinear::whir_commit::Commitment>)]>,
    release: &std::collections::HashSet<u128>,
    workers: usize,
    st: &mut Stats,
) -> Result<Vec<WalkSchedule>, String> {
    let from = match roots {
        Some(r) => super::super::super::whir_block::PreparedRootsFrom::Given(r),
        None => super::super::super::whir_block::PreparedRootsFrom::Commit,
    };
    schedule_from(ctx, elf, statement, map, from, release, workers, st)
}

/// [`schedule`] with the prepared roots read from the release key by each stack's inputs (no
/// column built, nothing committed); a stack the key lacks is refused by name.
pub(crate) fn schedule_keyed(
    ctx: &Ctx<'_>,
    elf: &[u8],
    statement: &crate::block_whir::OwnedBlockStatement,
    map: Option<&super::super::super::cluster_levels::LeafMap>,
    key: &super::super::super::verifier_key::VerifierKey,
    release: &std::collections::HashSet<u128>,
    workers: usize,
    st: &mut Stats,
) -> Result<Vec<WalkSchedule>, String> {
    let from = super::super::super::whir_block::PreparedRootsFrom::Verifier(
        super::super::super::verifier_key::KeyMode::Strict(key),
    );
    schedule_from(ctx, elf, statement, map, from, release, workers, st)
}

/// [`schedule`] with the plan's prepared roots from `from`.
pub(crate) fn schedule_from(
    ctx: &Ctx<'_>,
    elf: &[u8],
    statement: &crate::block_whir::OwnedBlockStatement,
    map: Option<&super::super::super::cluster_levels::LeafMap>,
    from: super::super::super::whir_block::PreparedRootsFrom<'_>,
    release: &std::collections::HashSet<u128>,
    workers: usize,
    st: &mut Stats,
) -> Result<Vec<WalkSchedule>, String> {
    let t_plan = Instant::now();
    // The plan's group shapes from the release shape table, as the walk takes them.
    use super::super::super::whir_block::s2::SHAPES;
    SHAPES.with(|s| s.set(Some(ctx.table)));
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let made: Result<(WhirBlockPlan, usize), String> = match map {
        None => {
            let opts = super::super::super::proof::block_base_options_under(&format.zf);
            let plan = super::super::super::levels::level_plan_with(
                elf.into(),
                &opts,
                &format,
                statement.view(),
                from,
                None,
                false,
            );
            plan.map(|p| (p, 1))
        }
        Some(m) => {
            let opts = super::super::super::proof::block_base_options_under(&format.zf);
            let plan = super::super::super::cluster_levels::cluster_plan_from(
                elf.into(),
                &opts,
                &format,
                statement.view(),
                from,
                Some(m),
            );
            plan.map(|p| (p, m.num_leaves()))
        }
    };
    SHAPES.with(|s| s.set(None));
    let (plan, n) = made?;
    st.plan_ms += t_plan.elapsed().as_secs_f64() * 1e3;
    (0..n)
        .map(|k| {
            let of = if map.is_none() || n == 1 {
                PartsOf::Closed
            } else {
                PartsOf::Leaf(k)
            };
            schedule_plan(ctx, &plan, of, release, workers, true, st)
        })
        .collect()
}

impl GroupRec {
    /// The record's heap bytes (its vectors' lengths).
    pub(crate) fn heap_bytes(&self) -> usize {
        self.runs
            .iter()
            .map(|r| 24 + r.base.len() * (std::mem::size_of::<Rc>() + 8))
            .sum::<usize>()
            + self.slots.len() * 8
            + self.front_reads.len() * std::mem::size_of::<Rc>()
            + (self.outputs.len() * 2 + self.unread.len()) * 8
    }
}

impl Flat {
    pub(super) fn push(&mut self, body: u128, words: &[u64]) {
        if self.off.is_empty() {
            self.off.push(0);
        }
        self.bodies.push(body);
        self.words.extend_from_slice(words);
        self.off.push(self.words.len() as u32);
    }
}

impl MacroTop {
    /// The top of a macro file held in memory ([`Self::read`]).
    pub(crate) fn of_bytes(bytes: Vec<u8>) -> Result<Self, String> {
        let len = bytes.len();
        Self::read(MacroSrc::Bytes(bytes), len)
    }
}

impl MacroFile {
    /// ★ Opens a release macro file held in memory: [`MacroTop::of_bytes`], then [`Self::of_top`].
    pub(crate) fn open(bytes: Vec<u8>) -> Result<Self, String> {
        Self::of_top(MacroTop::of_bytes(bytes)?)
    }

    /// ★ Opens the release macro file at `path`, reading its header only: [`MacroTop::of_path`],
    /// then [`Self::of_top`]. A verifier with a key compares the top's digest with the key's pin
    /// first (`designb_host::verify::check_macros_pin`); a release tool opens here.
    pub(crate) fn open_path(path: &str) -> Result<Self, String> {
        Self::of_top(MacroTop::of_path(path)?)
    }
}
