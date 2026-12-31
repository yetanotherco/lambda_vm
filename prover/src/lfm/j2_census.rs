//! J-2 (experiment, never a format): the routine census. A program (instructions plus the emission's
//! scope marks) is cut at a choice of scopes into calls; each call's template names every operand
//! relative to its frame, an import by first use, a release constant by address. Std only: also built
//! alone, on dumps.
use std::collections::HashMap;
use std::io::{Read, Write};

pub const KINDS: [&str; 13] = [
    "CONST", "BALU", "XALU", "SELECT", "BITDEC", "LANES", "HINT", "PUBLIC", "B3L", "MUX", "CAP", "CAP_READ", "B2L",
];

/// One program. `ops[i]`: kind in the low byte, sub-operation above. `imm[i]`: a digest of the static
/// immediates. `val[i]`: a digest of a constant's value (else 0). `lines[i]`: table lines (a cap table has one a node).
#[derive(Default)]
pub struct Prog {
    pub ops: Vec<u32>,
    pub imm: Vec<u64>,
    pub val: Vec<u64>,
    pub lines: Vec<u32>,
    pub r_at: Vec<u32>,
    pub reads: Vec<u32>,
    pub w_at: Vec<u32>,
    pub writes: Vec<u32>,
    pub release: u32,
    /// (position, label, enter)
    pub marks: Vec<(u32, u32, u32)>,
    pub labels: Vec<String>,
}

fn put32(o: &mut impl Write, v: &[u32]) {
    o.write_all(&(v.len() as u64).to_le_bytes()).unwrap();
    let mut b = Vec::with_capacity(v.len() * 4);
    v.iter().for_each(|x| b.extend(x.to_le_bytes()));
    o.write_all(&b).unwrap();
}
fn get32(i: &mut impl Read) -> Vec<u32> {
    let mut n = [0u8; 8];
    i.read_exact(&mut n).unwrap();
    let mut b = vec![0u8; u64::from_le_bytes(n) as usize * 4];
    i.read_exact(&mut b).unwrap();
    b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}
fn split64(v: &[u64]) -> Vec<u32> {
    v.iter().flat_map(|x| [*x as u32, (*x >> 32) as u32]).collect()
}
fn join64(v: Vec<u32>) -> Vec<u64> {
    v.chunks_exact(2).map(|c| c[0] as u64 | (c[1] as u64) << 32).collect()
}

impl Prog {
    pub fn len(&self) -> usize {
        self.ops.len()
    }
    pub fn save(&self, path: &str) {
        let mut o = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
        put32(&mut o, &self.ops);
        put32(&mut o, &split64(&self.imm));
        put32(&mut o, &split64(&self.val));
        put32(&mut o, &self.lines);
        put32(&mut o, &self.r_at);
        put32(&mut o, &self.reads);
        put32(&mut o, &self.w_at);
        put32(&mut o, &self.writes);
        put32(&mut o, &[self.release]);
        put32(&mut o, &self.marks.iter().flat_map(|m| [m.0, m.1, m.2]).collect::<Vec<_>>());
        let l = self.labels.join("\n");
        put32(&mut o, &l.bytes().map(u32::from).collect::<Vec<_>>());
    }
    pub fn load(path: &str) -> Self {
        let mut i = std::io::BufReader::new(std::fs::File::open(path).unwrap());
        let i = &mut i;
        let ops = get32(i);
        let imm = join64(get32(i));
        let val = join64(get32(i));
        let lines = get32(i);
        let r_at = get32(i);
        let reads = get32(i);
        let w_at = get32(i);
        let writes = get32(i);
        let release = get32(i)[0];
        let marks = get32(i).chunks_exact(3).map(|c| (c[0], c[1], c[2])).collect();
        let l: String = get32(i).iter().map(|x| *x as u8 as char).collect();
        let labels = l.split('\n').map(String::from).collect();
        Self { ops, imm, val, lines, r_at, reads, w_at, writes, release, marks, labels }
    }
    fn r(&self, i: usize) -> &[u32] {
        &self.reads[self.r_at[i] as usize..self.r_at[i + 1] as usize]
    }
    fn w(&self, i: usize) -> &[u32] {
        &self.writes[self.w_at[i] as usize..self.w_at[i + 1] as usize]
    }
}

pub fn mix(h: u64, v: u64) -> u64 {
    let m = ((h ^ v) as u128).wrapping_mul(0x9E37_79B9_7F4A_7C15_F39C_C060_5CED_C835u128);
    ((m >> 64) as u64) ^ (m as u64) ^ h.rotate_left(23)
}
/// Two independent 64-bit lanes.
#[derive(Clone, Copy)]
struct H(u64, u64);
impl H {
    fn u(&mut self, v: u64) {
        self.0 = mix(self.0, v);
        self.1 = mix(self.1.wrapping_add(0xD6E8_FEB8_6659_FD93), v ^ 0xA5A5_A5A5_5A5A_5A5A);
    }
    fn fin(self) -> u128 {
        (self.0 as u128) << 64 | self.1 as u128
    }
}

#[derive(Clone)]
pub struct Node {
    pub lo: u32,
    pub hi: u32,
    pub label: u32,
    pub parent: u32,
    pub kids: Vec<u32>,
}

/// The scope tree. A scope left out of order is closed where its enclosing one is and opened again after.
pub fn tree(p: &Prog) -> Vec<Node> {
    let mut nodes = vec![Node { lo: 0, hi: p.len() as u32, label: u32::MAX, parent: u32::MAX, kids: vec![] }];
    let mut st = vec![0u32];
    fn open(nodes: &mut Vec<Node>, st: &mut Vec<u32>, at: u32, label: u32) {
        let id = nodes.len() as u32;
        let parent = *st.last().unwrap();
        nodes.push(Node { lo: at, hi: at, label, parent, kids: vec![] });
        nodes[parent as usize].kids.push(id);
        st.push(id);
    }
    for &(at, label, enter) in &p.marks {
        if enter == 1 {
            open(&mut nodes, &mut st, at, label);
        } else {
            let k = st.iter().rposition(|&n| nodes[n as usize].label == label).expect("a scope left that is open");
            let over: Vec<u32> = st[k + 1..].iter().map(|&n| nodes[n as usize].label).collect();
            while st.len() > k {
                let n = st.pop().unwrap();
                nodes[n as usize].hi = at;
            }
            for l in over {
                open(&mut nodes, &mut st, at, l);
            }
        }
    }
    assert_eq!(st.len(), 1, "a scope left open");
    nodes
}

/// A template of the list.
#[derive(Clone, Default)]
pub struct Tpl {
    pub label: String,
    /// Its own lines by kind; with everything beneath it inlined.
    pub own: [u32; 13],
    pub span: u32,
    /// Call sites in its body, and the arguments they pass.
    pub sites: u32,
    pub args: u32,
    /// The same with a run of equal calls whose arguments step evenly as one site.
    pub rsites: u32,
    pub rargs: u32,
    pub imports: u32,
    pub direct: u32,
    pub calls: u64,
    /// Constants in its own lines that differ between calls.
    pub vals: Vec<u64>,
    pub varies: Vec<bool>,
}
impl Tpl {
    pub fn lines(&self) -> u64 {
        self.own.iter().map(|x| *x as u64).sum()
    }
}

#[derive(Default, Clone, Debug)]
pub struct Tot {
    pub instrs: u64,
    pub calls: u64,
    pub imports: u64,
    pub direct: u64,
    pub returns: u64,
    /// Calls and imports of the calls outside the root's own.
    pub new: u64,
    pub new_lines: u64,
}

pub type List = HashMap<u128, Tpl>;

/// The calls the program is cut at.
pub enum Cut<'a> {
    /// These labels.
    Labels(&'a dyn Fn(&str) -> bool),
    /// A chosen set of nodes.
    Nodes(&'a [bool]),
}

pub struct Out {
    pub tot: Tot,
    /// Per node: its template (0 when dissolved), imports, returns.
    pub id: Vec<u128>,
    pub imports: Vec<u32>,
    pub returns: Vec<u32>,
}

/// Cuts `p` and adds its templates to `list`.
pub fn census(p: &Prog, nodes: &[Node], cut: Cut<'_>, list: &mut List) -> Out {
    let n = p.len();
    let on: Vec<bool> = (0..nodes.len())
        .map(|i| {
            i == 0
                || nodes[i].hi > nodes[i].lo
                    && match &cut {
                        Cut::Labels(f) => f(&p.labels[nodes[i].label as usize]),
                        Cut::Nodes(v) => v[i],
                    }
        })
        .collect();
    let n_addr = p.writes.iter().copied().max().unwrap_or(0) as usize + 1;
    const NONE: u32 = u32::MAX;
    let mut prod = vec![NONE; n_addr];
    for i in 0..n {
        for &a in p.w(i) {
            prod[a as usize] = i as u32;
        }
    }
    let absolute = |a: u32| -> bool {
        a == 0 || {
            let q = prod[a as usize];
            q < p.release && p.ops[q as usize] & 0xff == 0
        }
    };
    // Kids after dissolving, in order; nodes are in pre-order, so post-order is the reverse.
    let mut kids: Vec<Vec<u32>> = vec![vec![]; nodes.len()];
    let mut up = vec![0u32; nodes.len()];
    for i in 1..nodes.len() {
        let mut q = nodes[i].parent as usize;
        while !on[q] {
            q = nodes[q].parent as usize;
        }
        up[i] = q as u32;
        if on[i] {
            kids[q].push(i as u32);
        }
    }
    // Returns: a cell read outside the call that wrote it, once per enclosing call.
    let mut owner = vec![0u32; n];
    for (i, k) in nodes.iter().enumerate() {
        if on[i] {
            owner[k.lo as usize..k.hi as usize].fill(i as u32);
        }
    }
    let mut returns = vec![0u32; nodes.len()];
    // Per cell, the outermost call already counted for it (its lo; smaller is outer).
    let mut ret_to = vec![NONE; n_addr];
    for i in 0..n {
        for &a in p.r(i) {
            if absolute(a) {
                continue;
            }
            let q = prod[a as usize];
            let mut c = owner[q as usize];
            // Skip what an earlier reader already returned through.
            let done = ret_to[a as usize];
            while c != 0 && !(nodes[c as usize].lo <= i as u32 && (i as u32) < nodes[c as usize].hi) {
                if done == NONE || c < done {
                    returns[c as usize] += 1;
                    ret_to[a as usize] = c;
                }
                c = up[c as usize];
            }
        }
    }
    let mut id = vec![0u128; nodes.len()];
    let mut imports: Vec<Vec<u32>> = vec![vec![]; nodes.len()];
    let mut n_imports = vec![0u32; nodes.len()];
    let mut seen = vec![(NONE, 0u32); n_addr];
    let mut tot = Tot { instrs: p.lines.iter().map(|x| *x as u64).sum(), ..Tot::default() };
    for x in (0..nodes.len()).rev() {
        if !on[x] {
            continue;
        }
        let (lo, hi) = (nodes[x].lo, nodes[x].hi);
        let mut h = H(0x1234_5678_9abc_def0, 0x0fed_cba9_8765_4321);
        let mut t = Tpl { calls: 1, ..Tpl::default() };
        t.label = if x == 0 { "root".into() } else { p.labels[nodes[x].label as usize].clone() };
        let mut imp: Vec<u32> = vec![];
        let name = |a: u32, imp: &mut Vec<u32>, seen: &mut Vec<(u32, u32)>| -> u64 {
            if a != 0 && prod[a as usize] >= lo && prod[a as usize] < hi {
                let q = prod[a as usize];
                let s = p.w(q as usize).iter().position(|w| *w == a).unwrap();
                return 1 << 60 | (q - lo) as u64 * 128 + s as u64;
            }
            if absolute(a) {
                return 2 << 60 | a as u64;
            }
            let e = &mut seen[a as usize];
            if e.0 != x as u32 {
                *e = (x as u32, imp.len() as u32);
                imp.push(a);
            }
            3 << 60 | e.1 as u64
        };
        let mut i = lo;
        let mut direct = 0u32;
        let mut own_seen: std::collections::HashSet<u32> = Default::default();
        let mut last: Option<(u128, Vec<u64>, Option<Vec<i64>>, u32)> = None;
        let ks = &kids[x];
        let mut k = 0;
        while i < hi || k < ks.len() {
            if k < ks.len() && nodes[ks[k] as usize].lo == i {
                let c = ks[k] as usize;
                k += 1;
                h.u(4 << 60);
                h.u(id[c] as u64);
                h.u((id[c] >> 64) as u64);
                let args: Vec<u64> = imports[c].iter().map(|&a| name(a, &mut imp, &mut seen)).collect();
                args.iter().for_each(|a| h.u(*a));
                t.sites += 1;
                t.args += args.len() as u32;
                // A run: the same template, each argument stepping by its own constant.
                let mut run = false;
                if let Some((lid, la, ld, at)) = &mut last
                    && *lid == id[c]
                    && *at == i
                {
                    let d: Vec<i64> = args.iter().zip(la.iter()).map(|(a, b)| *a as i64 - *b as i64).collect();
                    if ld.as_ref().is_none_or(|l| *l == d) {
                        run = true;
                        *ld = Some(d);
                    }
                }
                if run {
                    let l = last.as_mut().unwrap();
                    l.1 = args;
                    l.3 = nodes[c].hi;
                } else {
                    t.rsites += 1;
                    t.rargs += args.len() as u32;
                    last = Some((id[c], args, None, nodes[c].hi));
                }
                i = nodes[c].hi;
                imports[c] = vec![];
                continue;
            }
            let u = i as usize;
            h.u(p.ops[u] as u64);
            h.u(p.imm[u]);
            for &a in p.r(u) {
                let nm = name(a, &mut imp, &mut seen);
                h.u(nm);
                if nm >> 60 == 3 && own_seen.insert(a) {
                    direct += 1;
                }
            }
            let kind = (p.ops[u] & 0xff) as usize;
            if kind == 0 {
                if x == 0 {
                    h.u(p.val[u]);
                }
                t.vals.push(p.val[u]);
            }
            t.own[kind] += p.lines[u];
            i += 1;
        }
        t.span = p.lines[lo as usize..hi as usize].iter().sum();
        t.imports = imp.len() as u32;
        t.direct = direct;
        id[x] = h.fin();
        n_imports[x] = imp.len() as u32;
        imports[x] = imp;
        if x != 0 {
            tot.calls += 1;
            tot.imports += t.imports as u64;
            tot.direct += direct as u64;
            tot.returns += returns[x] as u64;
        }
        match list.get_mut(&id[x]) {
            Some(e) => {
                e.calls += 1;
                if e.varies.is_empty() {
                    e.varies = vec![false; e.vals.len()];
                }
                for (j, v) in t.vals.iter().enumerate() {
                    e.varies[j] |= *v != e.vals[j];
                }
            }
            None => {
                if x != 0 {
                    tot.new += 1;
                    tot.new_lines += t.lines() + (t.rsites + t.rargs) as u64;
                }
                list.insert(id[x], t);
            }
        }
    }
    Out { tot, id, imports: n_imports, returns }
}

/// The table of a list: routines, lines by kind, sites and arguments (plain, and with runs), constants that vary.
pub fn table(list: &List) -> String {
    let mut by = [0u64; 13];
    let (mut n, mut s, mut a, mut rs, mut ra, mut v) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    for t in list.values().filter(|t| t.label != "root") {
        n += 1;
        (0..13).for_each(|k| by[k] += t.own[k] as u64);
        s += t.sites as u64;
        a += t.args as u64;
        rs += t.rsites as u64;
        ra += t.rargs as u64;
        v += t.varies.iter().filter(|x| **x).count() as u64 * t.calls;
    }
    let l: u64 = by.iter().sum();
    let kinds: Vec<String> = KINDS.iter().zip(by).filter(|x| x.1 > 0).map(|(k, n)| format!("{k} {n}")).collect();
    format!(
        "routines {n} | lines {l} + calls {s} args {a} = {} (runs: {rs} + {ra} = {}) | varying constants {v} | {}",
        l + s + a,
        l + rs + ra,
        kinds.join(" ")
    )
}

pub fn by_label(list: &List, top: usize) -> String {
    let mut m: HashMap<&str, [u64; 7]> = HashMap::new();
    for t in list.values() {
        let e = m.entry(&t.label).or_default();
        e[0] += 1;
        e[1] += t.lines();
        e[2] += (t.rsites + t.rargs) as u64;
        e[3] += t.span as u64;
        e[4] += t.calls;
        e[5] += t.calls * t.imports as u64;
        e[6] += t.calls * t.span as u64;
    }
    let mut v: Vec<_> = m.into_iter().collect();
    v.sort_by_key(|x| std::cmp::Reverse(x.1[1] + x.1[2]));
    let mut o = format!(
        "{:<36}{:>8}{:>10}{:>10}{:>11}{:>10}{:>11}{:>12}{:>8}\n",
        "label", "routines", "own lines", "run ctl", "inlined", "calls", "imports", "rows under", "ovh %"
    );
    for (l, e) in v.into_iter().take(top) {
        o += &format!(
            "{l:<36}{:>8}{:>10}{:>10}{:>11}{:>10}{:>11}{:>12}{:>8.2}\n",
            e[0], e[1], e[2], e[3], e[4], e[5], e[6], 100.0 * (e[4] + e[5]) as f64 / e[6].max(1) as f64
        );
    }
    o
}

/// `p` with every instruction of the kinds in `kinds` (bits) written inside the deepest scope that holds all
/// its readers, just before the first: an order of the same rows (the tape's order too). What only the
/// outermost scope holds stays.
pub fn sink(p: &Prog, kinds: u32) -> Prog {
    let nodes = tree(p);
    let n = p.len();
    let mut owner = vec![0u32; n];
    let mut depth = vec![0u32; nodes.len()];
    for (i, k) in nodes.iter().enumerate() {
        if i > 0 {
            depth[i] = depth[k.parent as usize] + 1;
        }
        owner[k.lo as usize..k.hi as usize].fill(i as u32);
    }
    let up = |mut a: u32, mut b: u32| -> u32 {
        while a != b {
            if depth[a as usize] >= depth[b as usize] {
                a = nodes[a as usize].parent;
            } else {
                b = nodes[b as usize].parent;
            }
        }
        a
    };
    let n_addr = p.writes.iter().copied().max().unwrap_or(0) as usize + 1;
    let mut prod = vec![u32::MAX; n_addr];
    for i in 0..n {
        p.w(i).iter().for_each(|&a| prod[a as usize] = i as u32);
    }
    // Per movable instruction: the scope, the first reader. Readers before what they read.
    let mut at = vec![(u32::MAX, 0u32); n];
    for i in (0..n).rev() {
        // One with inputs that lies in the very scope it would be put before stays: its inputs are made there.
        let before_own = |x: u32, e: u32| {
            let mut c = owner[e as usize];
            if c == x {
                return false;
            }
            while nodes[c as usize].parent != x {
                c = nodes[c as usize].parent;
            }
            nodes[c as usize].lo as usize <= i && i < nodes[c as usize].hi as usize
        };
        let own = i as u32 >= p.release
            && kinds >> (p.ops[i] & 0xff) & 1 == 1
            && at[i].0 != u32::MAX
            && at[i].0 != 0
            && (p.r(i).is_empty() || !before_own(at[i].0, at[i].1));
        if !own {
            at[i] = (u32::MAX, 0);
        }
        let (x, e) = if own { at[i] } else { (owner[i], i as u32) };
        for &a in p.r(i) {
            let h = prod[a as usize];
            if h != u32::MAX && kinds >> (p.ops[h as usize] & 0xff) & 1 == 1 {
                let t = &mut at[h as usize];
                *t = if t.0 == u32::MAX { (x, e) } else { (up(t.0, x), t.1.min(e)) };
            }
        }
    }
    // (scope, position in it) -> hints. The position: the instruction, or the child scope that holds it.
    let mut put: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
    let mut moved = vec![false; n];
    for h in 0..n {
        let (x, i) = at[h];
        if x == u32::MAX {
            continue;
        }
        let mut c = owner[i as usize];
        let pos = if c == x {
            i
        } else {
            while nodes[c as usize].parent != x {
                c = nodes[c as usize].parent;
            }
            1 << 31 | c
        };
        put.entry((x, pos)).or_default().push(h as u32);
        moved[h] = true;
    }
    let mut q = Prog { release: p.release, labels: p.labels.clone(), ..Prog::default() };
    fn push(p: &Prog, q: &mut Prog, i: usize) {
        q.ops.push(p.ops[i]);
        q.imm.push(p.imm[i]);
        q.val.push(p.val[i]);
        q.lines.push(p.lines[i]);
        q.r_at.push(q.reads.len() as u32);
        q.w_at.push(q.writes.len() as u32);
        q.reads.extend_from_slice(p.r(i));
        q.writes.extend_from_slice(p.w(i));
    }
    fn go(p: &Prog, nodes: &[Node], put: &HashMap<(u32, u32), Vec<u32>>, moved: &[bool], q: &mut Prog, x: u32) {
        let k = &nodes[x as usize];
        let mut i = k.lo;
        let mut c = 0;
        while i < k.hi || c < k.kids.len() {
            if c < k.kids.len() && nodes[k.kids[c] as usize].lo == i {
                let id = k.kids[c];
                put.get(&(x, 1 << 31 | id)).into_iter().flatten().for_each(|&h| push(p, q, h as usize));
                let l = nodes[id as usize].label;
                q.marks.push((q.len() as u32, l, 1));
                go(p, nodes, put, moved, q, id);
                q.marks.push((q.len() as u32, l, 0));
                i = nodes[id as usize].hi;
                c += 1;
                continue;
            }
            put.get(&(x, i)).into_iter().flatten().for_each(|&h| push(p, q, h as usize));
            if !moved[i as usize] {
                push(p, q, i as usize);
            }
            i += 1;
        }
    }
    go(p, &nodes, &put, &moved, &mut q, 0);
    q.r_at.push(q.reads.len() as u32);
    q.w_at.push(q.writes.len() as u32);
    assert_eq!(q.len(), n);
    assert_eq!(late(&q), late(p), "a move puts a read before its write");
    q
}

/// Reads that come before their write.
pub fn late(p: &Prog) -> usize {
    let prod = producers(p);
    (0..p.len()).map(|i| p.r(i).iter().filter(|&&a| a != 0 && prod[a as usize] != u32::MAX && prod[a as usize] as usize >= i).count()).sum()
}

/// The scopes worth a call: at least `min` rows, and call plus imports at most `ratio` of them.
pub fn auto(p: &Prog, nodes: &[Node], all: &Out, min: u32, ratio: f64) -> Vec<bool> {
    let mut at = vec![0u64; p.len() + 1];
    (0..p.len()).for_each(|i| at[i + 1] = at[i] + p.lines[i] as u64);
    (0..nodes.len())
        .map(|i| {
            let span = at[nodes[i].hi as usize] - at[nodes[i].lo as usize];
            i > 0 && span >= min as u64 && (1 + all.imports[i]) as f64 <= ratio * span as f64
        })
        .collect()
}

/// Imports by the label that reads and the kind and label that wrote, own reads only.
pub fn sources(p: &Prog, nodes: &[Node], on: &dyn Fn(usize) -> bool, top: usize) -> String {
    let mut owner = vec![0u32; p.len()];
    for (i, k) in nodes.iter().enumerate() {
        if on(i) {
            owner[k.lo as usize..k.hi as usize].fill(i as u32);
        }
    }
    let n_addr = p.writes.iter().copied().max().unwrap_or(0) as usize + 1;
    let mut prod = vec![0u32; n_addr];
    for i in 0..p.len() {
        p.w(i).iter().for_each(|&a| prod[a as usize] = i as u32);
    }
    let l = |x: u32| if x == 0 { "root" } else { &p.labels[nodes[x as usize].label as usize] };
    let mut m: HashMap<(&str, &str, &str), u64> = HashMap::new();
    let mut seen = std::collections::HashSet::new();
    for i in 0..p.len() {
        let x = owner[i];
        for &a in p.r(i) {
            let q = prod[a as usize];
            if x == 0 || a == 0 || q < p.release || nodes[x as usize].lo <= q && q < nodes[x as usize].hi {
                continue;
            }
            if seen.insert((x, a)) {
                *m.entry((l(x), KINDS[(p.ops[q as usize] & 0xff) as usize], l(owner[q as usize]))).or_default() += 1;
            }
        }
    }
    let mut v: Vec<_> = m.into_iter().collect();
    v.sort_by_key(|x| std::cmp::Reverse(x.1));
    v.iter().take(top).map(|((a, b, c), n)| format!("  {n:>9} {a} <- {b} of {c}\n")).collect()
}

// ---------------------------------------------------------------------------------------------------------
// Bodies with loops: a run of equal stretches of a body, every operand stepping by its own constant, is one
// stretch and a count. The count is data: it is in no template.

/// A stretch of a body: one instruction, one call, or a loop over a body.
#[derive(Clone)]
enum It {
    One { key: u64, pos: u32, len: u32, lines: u32, coords: Vec<i64>, call: u32 },
    Loop { body: Vec<It>, n: u32, step: u32, key: u64, coords: Vec<i64>, pos: u32, lines: u32 },
}
impl It {
    fn key(&self) -> u64 {
        match self {
            It::One { key, .. } | It::Loop { key, .. } => *key,
        }
    }
    fn coords(&self) -> &[i64] {
        match self {
            It::One { coords, .. } | It::Loop { coords, .. } => coords,
        }
    }
    fn pos(&self) -> u32 {
        match self {
            It::One { pos, .. } | It::Loop { pos, .. } => *pos,
        }
    }
    /// Rows run by one pass over it.
    fn rows(&self) -> u32 {
        match self {
            It::One { lines, .. } => *lines,
            It::Loop { lines, .. } => *lines,
        }
    }
}

/// Folds the loops of `v` whose body runs at least `min` rows, inner ones first.
fn fold(mut v: Vec<It>, min: u32) -> Vec<It> {
    loop {
        let (w, any) = fold_once(v, min);
        v = w;
        if !any {
            return v;
        }
    }
}

fn fold_once(v: Vec<It>, min: u32) -> (Vec<It>, bool) {
    const M: u64 = (1 << 61) - 1;
    let mul = |a: u64, b: u64| ((a as u128 * b as u128) % M as u128) as u64;
    let n = v.len();
    let (mut h, mut pw) = (vec![0u64; n + 1], vec![1u64; n + 1]);
    let mut rows = vec![0u64; n + 1];
    for i in 0..n {
        h[i + 1] = (mul(h[i], 0x1f3_5a7b_9d31) + v[i].key() % M) % M;
        pw[i + 1] = mul(pw[i], 0x1f3_5a7b_9d31);
        rows[i + 1] = rows[i] + v[i].rows() as u64;
    }
    let win = |a: usize, l: usize| (h[a + l] + M - mul(h[a], pw[l])) % M;
    // The next position of the same key.
    let mut next = vec![usize::MAX; n];
    let mut last: HashMap<u64, usize> = HashMap::new();
    for i in (0..n).rev() {
        if let Some(j) = last.insert(v[i].key(), i) {
            next[i] = j;
        }
    }
    let mut out = Vec::with_capacity(n);
    let mut any = false;
    let mut i = 0;
    let mut v: Vec<Option<It>> = v.into_iter().map(Some).collect();
    while i < n {
        let mut j = next[i];
        let mut tries = 0;
        let mut hit = None;
        while j != usize::MAX && tries < 400 {
            tries += 1;
            let p = j - i;
            if i + 2 * p > n {
                break;
            }
            if rows[j] - rows[i] >= min as u64 && win(i, p) == win(j, p) {
                let at = |k: usize| v[k].as_ref().unwrap();
                let step = at(j).pos() - at(i).pos();
                // Stretch t steps from stretch t - 1 as that one did from t - 2 (t = 1: every step is 0 or one stretch).
                let good = |t: usize| -> bool {
                    if i + (t + 1) * p > n || t > 1 && win(i, p) != win(i + t * p, p) {
                        return false;
                    }
                    (0..p).all(|k| {
                        let (a, b) = (at(i + (t - 1) * p + k), at(i + t * p + k));
                        a.pos() + step == b.pos()
                            && if t == 1 {
                                a.coords().iter().zip(b.coords()).all(|(x, y)| *y == *x || y - x == step as i64 * 128)
                            } else {
                                let z = at(i + (t - 2) * p + k).coords();
                                z.iter().zip(a.coords()).zip(b.coords()).all(|((z, x), y)| y - x == x - z)
                            }
                    })
                };
                let mut t = if good(2) { 3 } else { 1 + good(1) as usize };
                while t >= 3 && good(t) {
                    t += 1;
                }
                let plain = true;
                if t >= 3 || t == 2 && plain {
                    hit = Some((p, t, step));
                    break;
                }
            }
            j = next[j];
        }
        if let Some((p, t, step)) = hit {
            let body: Vec<It> = (i..i + p).map(|k| v[k].take().unwrap()).collect();
            let second: Vec<Vec<i64>> = (i + p..i + 2 * p).map(|k| v[k].as_ref().unwrap().coords().to_vec()).collect();
            let mut key = 0x10_0f;
            let mut coords = vec![t as i64];
            for (b, s) in body.iter().zip(&second) {
                key = mix(key, b.key());
                coords.extend(b.coords());
                coords.extend(b.coords().iter().zip(s).map(|(x, y)| y - x));
            }
            let lines = (rows[i + p] - rows[i]) as u32 * t as u32;
            out.push(It::Loop { pos: body[0].pos(), body, n: t as u32, step, key, coords, lines });
            any = true;
            i += t * p;
        } else {
            out.push(v[i].take().unwrap());
            i += 1;
        }
    }
    (out, any)
}

/// Where each position of a body is once its loops are folded: the folded place, then (loop, pass) pairs.
type Place = (u32, Vec<(u32, u32, u32)>);

#[derive(Default, Clone)]
pub struct LTot {
    /// Per template: its calls, and its import cells' classes (cells that keep their distance over its calls).
    pub classes: Vec<(u128, u64, Vec<u32>)>,
    pub instrs: u64,
    pub calls: u64,
    pub imports: u64,
    /// Passes over loop bodies (a control row each), and cells of the enclosing frame they read (each pass, distinct).
    pub passes: u64,
    pub outer: u64,
    pub new: u64,
    pub new_lines: u64,
    /// Imports left when a call hands over 1, 2, 3 or 4 further address bases: the cells that move together over a
    /// template's calls are one base's.
    pub left: [u64; 4],
    pub left_by: HashMap<String, [u64; 6]>,
}

#[derive(Clone, Default)]
pub struct LTpl {
    pub label: String,
    pub own: [u32; 13],
    pub span: u64,
    pub sites: u32,
    pub args: u32,
    pub loops: u32,
    pub imports: u32,
    pub calls: u64,
    pub example: String,
}
impl LTpl {
    pub fn lines(&self) -> u64 {
        self.own.iter().map(|x| *x as u64).sum::<u64>() + (self.sites + self.args + self.loops) as u64
    }
}
pub type LList = HashMap<u128, LTpl>;
/// Per template, the import addresses of its first call anywhere: the classes of every file are against it.
pub type Firsts = std::sync::Mutex<HashMap<u128, std::sync::Arc<Vec<u32>>>>;
thread_local! { pub static FIRSTS: std::cell::RefCell<Option<std::sync::Arc<Firsts>>> = const { std::cell::RefCell::new(None) }; }

/// The common refinement of two partitions.
pub fn refine(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut m: HashMap<(u32, u32), u32> = HashMap::new();
    a.iter().zip(b).map(|(x, y)| { let n = m.len() as u32; *m.entry((*x, *y)).or_insert(n) }).collect()
}
/// Cells outside the `r` largest classes.
pub fn left_of(c: &[u32], r: usize) -> u64 {
    let mut m: HashMap<u32, u64> = HashMap::new();
    c.iter().for_each(|x| *m.entry(*x).or_default() += 1);
    let mut v: Vec<u64> = m.into_values().collect();
    v.sort_unstable_by(|a, b| b.cmp(a));
    v.iter().skip(r).sum()
}

/// [`census`] with loops folded in every body (`min`: the least rows of a loop's body).
pub fn lcensus(p: &Prog, nodes: &[Node], on: &[bool], min: u32, tag: &str, list: &mut LList) -> (LTot, Vec<u128>) {
    let o = lcensus_with(p, nodes, on, &Mode { min, ..Mode::default() }, tag, list);
    (o.0, o.1)
}

/// How bodies fold and which scopes are holes.
#[derive(Default)]
pub struct Mode<'a> {
    pub min: u32,
    /// Only a run of calls folds: no instruction outside a callee reads by a stepping address.
    pub calls_only: bool,
    /// Scopes the body around leaves to its caller: nothing of them is in its template.
    pub hole: Option<&'a dyn Fn(usize) -> bool>,
    /// Scopes whose folded body is asked for, not a template of the list.
    pub glue: Option<&'a dyn Fn(usize) -> bool>,
}
/// A stretch of a glue body: (first, last + 1, passes: 0 for straight rows).
pub type Stretch = (u32, u32, u32);

pub fn lcensus_with(p: &Prog, nodes: &[Node], on: &[bool], mode: &Mode<'_>, tag: &str, list: &mut LList) -> (LTot, Vec<u128>, Vec<Stretch>) {
    let min = mode.min;
    let hole = |x: usize| mode.hole.is_some_and(|f| f(x));
    let mut glue: Vec<Stretch> = vec![];
    let n = p.len();
    let n_addr = p.writes.iter().copied().max().unwrap_or(0) as usize + 1;
    let mut prod = vec![u32::MAX; n_addr];
    for i in 0..n {
        p.w(i).iter().for_each(|&a| prod[a as usize] = i as u32);
    }
    let absolute = |a: u32| a == 0 || prod[a as usize] < p.release && p.ops[prod[a as usize] as usize] & 0xff == 0;
    let mut kids: Vec<Vec<u32>> = vec![vec![]; nodes.len()];
    let mut up = vec![0usize; nodes.len()];
    for i in 1..nodes.len() {
        let par = nodes[i].parent as usize;
        up[i] = if par == 0 || on[par] { par } else { up[par] };
        if on[i] {
            kids[up[i]].push(i as u32);
        }
    }
    let mut id = vec![0u128; nodes.len()];
    let mut imports: Vec<Vec<u32>> = vec![vec![]; nodes.len()];
    let mut seen = vec![(u32::MAX, 0u32); n_addr];
    let mut slots: HashMap<u128, (Vec<u32>, Vec<u64>, u64)> = HashMap::new();
    let mut tot = LTot { instrs: p.lines.iter().map(|x| *x as u64).sum(), ..LTot::default() };
    for x in (0..nodes.len()).rev() {
        if x > 0 && !on[x] {
            continue;
        }
        let (lo, hi) = (nodes[x].lo, nodes[x].hi);
        let mut imp: Vec<u32> = vec![];
        // An operand's coordinate: where it is written (its slot below), an own or an outside place alike;
        // a release constant by its address.
        let slot = |a: u32| -> i64 {
            let q = prod[a as usize];
            q as i64 * 128 + p.w(q as usize).iter().position(|w| *w == a).unwrap() as i64
        };
        let class = |a: u32| if absolute(a) { 2u64 } else if prod[a as usize] >= lo && prod[a as usize] < hi { 1 } else { 3 };
        let mut items = vec![];
        let (mut i, mut k) = (lo, 0);
        let mut put = |a: u32, key: &mut u64, coords: &mut Vec<i64>| {
            let c = class(a);
            *key = mix(*key, c);
            if c == 2 {
                *key = mix(*key, a as u64);
                return;
            }
            coords.push(slot(a));
            if c == 3 {
                let e = &mut seen[a as usize];
                if e.0 != x as u32 {
                    *e = (x as u32, imp.len() as u32);
                    imp.push(a);
                }
            }
        };
        while i < hi || k < kids[x].len() {
            if k < kids[x].len() && nodes[kids[x][k] as usize].lo == i {
                let c = kids[x][k] as usize;
                k += 1;
                let mut key = mix(if hole(c) { 5 } else { id[c] as u64 }, 77);
                let mut coords = vec![];
                imports[c].iter().for_each(|&a| put(a, &mut key, &mut coords));
                items.push(It::One { key, pos: i, len: nodes[c].hi - i, lines: 0, coords, call: if hole(c) { u32::MAX } else { imports[c].len() as u32 + 1 } });
                i = nodes[c].hi;
                continue;
            }
            let u = i as usize;
            let mut key = mix(mix(9, p.ops[u] as u64), p.imm[u]);
            let mut coords = vec![];
            p.r(u).iter().for_each(|&a| put(a, &mut key, &mut coords));
            if mode.calls_only {
                key = mix(key, i as u64);
            }
            items.push(It::One { key, pos: i, len: 1, lines: p.lines[u], coords, call: 0 });
            i += 1;
        }
        // A call's rows count toward a loop body's size: the callee's own.
        for it in &mut items {
            if let It::One { lines, call, pos, len, .. } = it
                && *call > 0
            {
                *lines = p.lines[*pos as usize..(*pos + *len) as usize].iter().sum();
            }
        }
        let body = fold(items, min);
        LOOPS.with(|l| {
            if let Some(l) = l.borrow_mut().as_mut() {
                loops_of(&body, 0, l);
            }
        });
        if mode.glue.is_some_and(|f| f(x)) {
            // Straight rows and loops with no call in them; a loop around calls is its passes, one by one.
            fn calls(v: &[It]) -> bool {
                v.iter().any(|i| match i {
                    It::One { call, .. } => *call > 0,
                    It::Loop { body, .. } => calls(body),
                })
            }
            fn cut(v: &[It], shift: u32, lo: u32, glue: &mut Vec<Stretch>) {
                for it in v {
                    match it {
                        It::One { call: 0, pos, .. } => {
                            let at = pos + shift;
                            match glue.last_mut() {
                                Some(g) if g.1 == at && g.2 == 0 && g.0 >= lo => g.1 = at + 1,
                                _ => glue.push((at, at + 1, 0)),
                            }
                        }
                        It::One { .. } => {}
                        It::Loop { n, step, body, .. } if calls(body) => {
                            (0..*n).for_each(|t| cut(body, shift + t * step, lo, glue));
                        }
                        It::Loop { pos, n, step, .. } => glue.push((pos + shift, pos + shift + n * step, *n)),
                    }
                }
            }
            cut(&body, 0, lo, &mut glue);
        }
        // Places: only of this call's own span.
        let mut place: Vec<(u32, u32)> = vec![(0, 0); (hi - lo) as usize];
        let mut paths: Vec<Vec<(u32, u32, u32)>> = vec![vec![]];
        let mut loops = 0u32;
        let mut at = 0u32;
        fn walk(v: &[It], shift: u32, lo: u32, at: &mut u32, loops: &mut u32, path: &[(u32, u32, u32)], place: &mut [(u32, u32)], paths: &mut Vec<Vec<(u32, u32, u32)>>) {
            let me = paths.len() as u32;
            paths.push(path.to_vec());
            for it in v {
                match it {
                    It::One { pos, len, call, .. } => {
                        let hole = *call == u32::MAX;
                        for d in 0..*len {
                            place[(pos + shift + d - lo) as usize] = (*at + if hole { 0 } else { d }, me);
                        }
                        *at += if hole { 1 } else { *len };
                    }
                    It::Loop { body, n, step, .. } => {
                        let l = *loops;
                        *loops += 1;
                        let (at0, loops0) = (*at, *loops);
                        for t in 0..*n {
                            (*at, *loops) = (at0, loops0);
                            let mut q = path.to_vec();
                            q.push((l, t, *n));
                            walk(body, shift + t * step, lo, at, loops, &q, place, paths);
                        }
                    }
                }
            }
        }
        walk(&body, 0, lo, &mut at, &mut loops, &[], &mut place, &mut paths);
        // The template: every folded instruction's operands named by place, on the first pass and the second.
        let mut hh = H(0x77, 0x99);
        let mut t = LTpl { calls: 1, loops, ..LTpl::default() };
        t.label = if x == 0 { "root".into() } else { p.labels[nodes[x].label as usize].clone() };
        let mut iname: HashMap<u32, u64> = HashMap::new();
        let mut name = |a: u32, from: u32, hh: &mut H| {
            match class(a) {
                2 => {
                    hh.u(2);
                    hh.u(a as u64)
                }
                3 => {
                    let l = iname.len() as u64;
                    hh.u(3);
                    hh.u(*iname.entry(a).or_insert(l));
                }
                _ => {
                    let q = prod[a as usize];
                    let s = p.w(q as usize).iter().position(|w| *w == a).unwrap() as u64;
                    let (c, path) = place[(q - lo) as usize];
                    hh.u(1);
                    hh.u(c as u64);
                    hh.u(s);
                    let mine = &paths[place[(from - lo) as usize].1 as usize];
                    for (l, pass, n) in &paths[path as usize] {
                        if let Some(m) = mine.iter().find(|m| m.0 == *l) {
                            hh.u(5);
                            hh.u((m.1 as i64 - *pass as i64) as u64);
                        } else if pass + 1 == *n {
                            hh.u(6);
                        } else {
                            hh.u(7);
                            hh.u(*pass as u64);
                        }
                    }
                }
            }
        };
        let mut done = vec![false; at as usize];
        let mut second: std::collections::HashSet<(u32, u32)> = Default::default();
        let (mut i, mut k) = (lo, 0);
        let ks = &kids[x];
        while i < hi || k < ks.len() {
            let is_call = k < ks.len() && nodes[ks[k] as usize].lo == i;
            let (c, path) = place[(i - lo) as usize];
            let ps = &paths[path as usize];
            // First pass of every loop, or the second of exactly one.
            let first = ps.iter().all(|q| q.1 == 0);
            let snd = !first && ps.iter().map(|q| q.1).sum::<u32>() == 1;
            let take = first || snd && second.insert((c, ps.iter().find(|q| q.1 == 1).unwrap().0));
            let step = if is_call { nodes[ks[k] as usize].hi - i } else { 1 };
            if take {
                hh.u(if first { 10 } else { 11 });
                hh.u(c as u64);
                ps.iter().for_each(|q| hh.u(q.0 as u64));
                if is_call {
                    let kid = ks[k] as usize;
                    let kid_id = if hole(kid) { 5 } else { id[kid] };
                    hh.u(kid_id as u64);
                    hh.u((kid_id >> 64) as u64);
                    let ims = &imports[kid];
                    ims.iter().for_each(|&a| name(a, i, &mut hh));
                    if first {
                        t.sites += 1;
                        t.args += ims.len() as u32;
                    }
                } else {
                    let u = i as usize;
                    hh.u(p.ops[u] as u64);
                    hh.u(p.imm[u]);
                    p.r(u).iter().for_each(|&a| name(a, i, &mut hh));
                    if first {
                        t.own[(p.ops[u] & 0xff) as usize] += p.lines[u];
                    }
                }
                done[c as usize] = true;
            }
            if is_call {
                k += 1;
            }
            i += step;
        }
        // Passes and what they read of the frame around them, run by run.
        let _ = &done;
        fn passes(v: &[It], tot: &mut LTot, times: u64, d: &mut u64) {
            for it in v {
                if let It::Loop { body, n, coords: _, .. } = it {
                    tot.passes += times * *n as u64;
                    *d += 1;
                    passes(body, tot, times * *n as u64, d);
                }
            }
        }
        let mut d = 0;
        passes(&body, &mut tot, 1, &mut d);
        fn outer(v: &[It], shift: u32, tot: &mut LTot) {
            fn cells(v: &[It], out: &mut Vec<i64>) {
                for it in v {
                    match it {
                        It::One { coords, .. } => out.extend(coords),
                        It::Loop { body, .. } => cells(body, out),
                    }
                }
            }
            let _ = shift;
            for it in v {
                if let It::Loop { body, n, step, .. } = it {
                    let mut c = vec![];
                    cells(body, &mut c);
                    let (a, b) = (body[0].pos() as i64 * 128, (body[0].pos() + step) as i64 * 128);
                    c.retain(|x| *x < a || *x >= b);
                    c.sort_unstable();
                    c.dedup();
                    tot.outer += c.len() as u64 * *n as u64;
                    outer(body, 0, tot);
                }
            }
        }
        outer(&body, 0, &mut tot);
        t.span = p.lines[lo as usize..hi as usize].iter().map(|x| *x as u64).sum();
        t.imports = imp.len() as u32;
        t.example = tag.into();
        id[x] = hh.fin();
        if x != 0 {
            tot.calls += 1;
            tot.imports += imp.len() as u64;
        }
        if x != 0 && !hole(x) {
            let e = slots.entry(id[x]).or_insert_with(|| {
                let first = FIRSTS.with(|f| {
                    f.borrow().as_ref().map(|f| {
                        f.lock().unwrap().entry(id[x]).or_insert_with(|| std::sync::Arc::new(imp.clone())).to_vec()
                    })
                });
                { let f = first.unwrap_or_else(|| imp.clone()); let n = f.len(); (f, vec![0; n], 0) }
            });
            e.2 += 1;
            if e.0.len() == imp.len() {
                for j in 0..imp.len() {
                    e.1[j] = mix(e.1[j], (imp[j] as i64 - e.0[j] as i64) as u64);
                }
            }
        }
        if hole(x) {
            // Its caller names nothing of it: what it reads there is the glue's.
            imp.clear();
        }
        kids[x].iter().for_each(|&c| imports[c as usize] = vec![]);
        imports[x] = imp;
        match list.get_mut(&id[x]) {
            Some(e) => e.calls += 1,
            None => {
                if x != 0 {
                    tot.new += 1;
                    tot.new_lines += t.lines();
                }
                list.insert(id[x], t);
            }
        }
    }
    for (id, (_, sig, calls)) in &slots {
        let mut names: HashMap<u64, u32> = HashMap::new();
        let class = sig.iter().map(|s| { let n = names.len() as u32; *names.entry(*s).or_insert(n) }).collect();
        tot.classes.push((*id, *calls, class));
        let mut m: HashMap<u64, u64> = HashMap::new();
        sig.iter().for_each(|s| *m.entry(*s).or_default() += 1);
        let mut v: Vec<u64> = m.into_values().collect();
        v.sort_unstable_by(|a, b| b.cmp(a));
        let e = tot.left_by.entry(list[id].label.clone()).or_default();
        e[0] += calls;
        e[1] += calls * sig.len() as u64;
        for r in 0..4 {
            let left = calls * v.iter().skip(r + 1).sum::<u64>();
            tot.left[r] += left;
            e[r + 2] += left;
        }
    }
    (tot, id, glue)
}

/// The tree of `keep` (scopes: first, last + 1, label) and of the rows outside them cut into units: each
/// straight stretch, and each loop's passes by as many as hold about `size` rows (the rest by powers of two).
/// Returns the tree and the labels it adds after `p`'s.
pub fn with_units(p: &Prog, keep: &[(u32, u32, u32)], glue: &[Stretch], size: u32) -> (Vec<Node>, [&'static str; 2]) {
    let l = p.labels.len() as u32;
    let mut cuts = keep.to_vec();
    for &(a, b, n) in glue {
        if n == 0 {
            cuts.push((a, b, l));
            continue;
        }
        let step = (b - a) / n;
        let u = size.div_ceil(step).next_power_of_two();
        let (mut at, mut left) = (a, n);
        while left > 0 {
            let mut t = u;
            while t > left {
                t /= 2;
            }
            cuts.push((at, at + t * step, l + 1));
            at += t * step;
            left -= t;
        }
    }
    // Outer scopes first: a unit never crosses one.
    cuts.sort_by_key(|c| (c.0, std::cmp::Reverse(c.1)));
    let mut nodes = vec![Node { lo: 0, hi: p.len() as u32, label: u32::MAX, parent: u32::MAX, kids: vec![] }];
    let mut st = vec![0u32];
    for (lo, hi, label) in cuts {
        while nodes[*st.last().unwrap() as usize].hi <= lo {
            st.pop();
        }
        let parent = *st.last().unwrap();
        assert!(hi <= nodes[parent as usize].hi, "a unit crosses a scope");
        let id = nodes.len() as u32;
        nodes.push(Node { lo, hi, label, parent, kids: vec![] });
        nodes[parent as usize].kids.push(id);
        st.push(id);
    }
    (nodes, ["g:straight", "g:loop"])
}

/// A design: its routines, the scopes left to the caller, whether loops fold inside a routine.
pub struct Design {
    pub name: String,
    pub routine: Vec<String>,
    pub hole: Vec<String>,
    /// Composite scopes whose glue is cut apart (their rows belong to no routine).
    pub glue: Vec<String>,
    pub unit: u32,
    /// Loops inside routines from this many rows a pass (a second address base); `None`: only runs of calls.
    pub fold: Option<u32>,
}

/// One program under a design.
pub fn design(p: &mut Prog, nodes: &[Node], d: &Design, tag: &str, list: &mut LList) -> (LTot, Vec<(u128, u32)>) {
    let own = p.labels.len();
    let tree = design_tree(p, nodes, d, tag);
    let holes: Vec<bool> = tree.iter().map(|n| n.label != u32::MAX && d.hole.contains(&p.labels[n.label as usize])).collect();
    let on: Vec<bool> = tree.iter().enumerate().map(|(i, _)| i > 0).collect();
    let mode = Mode { min: d.fold.unwrap_or(1), calls_only: d.fold.is_none(), hole: Some(&|x| holes[x]), glue: None };
    let (t, id, _) = lcensus_with(p, &tree, &on, &mode, tag, list);
    p.labels.truncate(own);
    // The outer calls: what the control program runs.
    let mut runs: HashMap<u128, u32> = HashMap::new();
    (1..tree.len()).filter(|&x| !holes[x]).for_each(|x| *runs.entry(id[x]).or_default() += 1);
    (t, runs.into_iter().collect())
}

/// The calls of a design: its routines, its holes and the units of the rest. Adds the units' labels to `p`.
pub fn design_tree(p: &mut Prog, nodes: &[Node], d: &Design, tag: &str) -> Vec<Node> {
    let is = |v: &[String], x: usize| x > 0 && nodes[x].hi > nodes[x].lo && v.iter().any(|l| *l == p.labels[nodes[x].label as usize]);
    let every = d.routine.iter().any(|r| r == "*");
    let kind: Vec<u8> = (0..nodes.len())
        .map(|x| if every && x > 0 && nodes[x].hi > nodes[x].lo || is(&d.routine, x) { 1 } else if is(&d.hole, x) { 2 } else if is(&d.glue, x) { 3 } else { 0 })
        .collect();
    // Inside a routine (up to a hole) nothing is glue.
    let mut inside = vec![false; nodes.len()];
    let mut on = vec![false; nodes.len()];
    for x in 1..nodes.len() {
        inside[x] = kind[x] == 1 || kind[x] != 2 && inside[nodes[x].parent as usize];
        on[x] = kind[x] == 1 || kind[x] == 2 || kind[x] == 3 && !inside[x];
    }
    let first = Mode { min: 2, hole: Some(&|x| kind[x] == 2), glue: Some(&|x| x == 0 || on[x] && kind[x] >= 2), ..Mode::default() };
    let (_, _, glue) = lcensus_with(p, nodes, &on, &first, tag, &mut LList::new());
    let keep: Vec<(u32, u32, u32)> =
        (1..nodes.len()).filter(|&x| kind[x] == 1 || kind[x] == 2).map(|x| (nodes[x].lo, nodes[x].hi, nodes[x].label)).collect();
    let (tree, names) = with_units(p, &keep, &glue, d.unit);
    p.labels.extend(names.map(String::from));
    tree
}

pub fn ltable(list: &LList) -> String {
    let mut by = [0u64; 13];
    let mut s = [0u64; 5];
    for t in list.values().filter(|t| t.label != "root" && t.label != "emit_weight_at") {
        (0..13).for_each(|k| by[k] += t.own[k] as u64);
        [1, t.sites as u64, t.args as u64, t.loops as u64, t.lines()].iter().zip(&mut s).for_each(|(a, b)| *b += a);
    }
    let kinds: Vec<String> = KINDS.iter().zip(by).filter(|x| x.1 > 0).map(|(k, n)| format!("{k} {n}")).collect();
    format!(
        "routines {} | instruction lines {} + sites {} args {} loops {} = {} | {}",
        s[0], by.iter().sum::<u64>(), s[1], s[2], s[3], s[4], kinds.join(" ")
    )
}
pub fn lby_label(list: &LList, top: usize) -> String {
    let mut m: HashMap<&str, [u64; 6]> = HashMap::new();
    for t in list.values() {
        let e = m.entry(&t.label).or_default();
        let own: u64 = t.own.iter().map(|x| *x as u64).sum();
        [1, own, t.lines() - own, t.calls, t.calls * t.imports as u64, t.loops as u64].iter().zip(e).for_each(|(a, b)| *b += a);
    }
    let mut v: Vec<_> = m.into_iter().collect();
    v.sort_by_key(|x| std::cmp::Reverse(x.1[1] + x.1[2]));
    let mut o = format!("{:<34}{:>9}{:>10}{:>10}{:>10}{:>11}{:>7}\n", "label", "routines", "instr", "control", "calls", "imports", "loops");
    for (l, e) in v.into_iter().take(top) {
        o += &format!("{l:<34}{:>9}{:>10}{:>10}{:>10}{:>11}{:>7}\n", e[0], e[1], e[2], e[3], e[4], e[5]);
    }
    o
}

// ---------------------------------------------------------------------------------------------------------
// The machine designs' counts.

const NONE: u32 = u32::MAX;
fn producers(p: &Prog) -> Vec<u32> {
    let mut prod = vec![NONE; p.reads.iter().chain(&p.writes).copied().max().unwrap_or(0) as usize + 1];
    (0..p.len()).for_each(|i| p.w(i).iter().for_each(|&a| prod[a as usize] = i as u32));
    prod
}

/// Memory cells: (written, read at least once) for the release constants, other constants, hints, computed ones.
pub fn cells(p: &Prog) -> [[u64; 2]; 4] {
    let mut o = [[0u64; 2]; 4];
    let mut read = vec![false; p.reads.iter().chain(&p.writes).copied().max().unwrap_or(0) as usize + 1];
    p.reads.iter().for_each(|&a| read[a as usize] = true);
    for i in 0..p.len() {
        let k = match p.ops[i] & 0xff {
            0 if (i as u32) < p.release => 0,
            0 => 1,
            6 => 2,
            _ => 3,
        };
        for &a in p.w(i) {
            o[k][0] += 1;
            o[k][1] += read[a as usize] as u64;
        }
    }
    o
}

/// What a pass over a loop body reads outside itself, distinct cells a pass, summed over every pass of every nest:
/// the same cell every pass; the pass before's; a cell outside the loop that moves with the pass; the first pass's
/// starting values; an older pass's. Then the passes, and the rows inside the outermost loops.
pub type Split = [u64; 7];
/// `inside`: only the loops within one scope below the outermost, not the outermost's own loops of calls.
pub fn split_outside(p: &Prog, nodes: &[Node], on: &[bool], min: u32, inside: bool) -> Split {
    let prod = producers(p);
    let mut got: Vec<(u32, u32, u32)> = vec![];
    LOOPS.with(|l| *l.borrow_mut() = Some(vec![]));
    lcensus_with(p, nodes, on, &Mode { min, ..Mode::default() }, "", &mut LList::new());
    LOOPS.with(|l| got = l.borrow_mut().take().unwrap());
    if inside {
        let k = &nodes[0].kids;
        got.retain(|g| {
            let i = k.partition_point(|&c| nodes[c as usize].hi <= g.0);
            i < k.len() && nodes[k[i] as usize].lo <= g.0 && g.0 + g.1 * g.2 <= nodes[k[i] as usize].hi
        });
    }
    let mut o = [0u64; 7];
    let mut seen = vec![0u32; prod.len()];
    let mut stamp = 0;
    let mut cover = 0;
    got.sort_unstable_by_key(|g| (g.0, NONE - g.1 * g.2));
    for (at, n, step) in got {
        let end = at + n * step;
        if end > cover {
            o[6] += (at.max(cover)..end).map(|i| p.lines[i as usize] as u64).sum::<u64>();
            cover = end;
        }
        for t in 0..n {
            o[5] += 1;
            stamp += 1;
            let (lo, hi) = (at + t * step, at + (t + 1) * step);
            let (a, b) = (p.r_at[lo as usize] as usize, p.r_at[hi as usize] as usize);
            let other = if t > 0 { p.r_at[(lo - step) as usize] } else { p.r_at[hi as usize] } as usize;
            for k in 0..b - a {
                let x = p.reads[a + k];
                let q = prod[x as usize];
                if x == 0 || q >= lo && q < hi || q < p.release && p.ops[q as usize] & 0xff == 0 || seen[x as usize] == stamp {
                    continue;
                }
                seen[x as usize] = stamp;
                let y = p.reads[other + k];
                let c = if q >= at && q < end {
                    if q + step >= lo { 1 } else { 4 }
                } else if x == y {
                    0
                } else if t == 0 && prod[y as usize] >= lo && prod[y as usize] < hi {
                    3
                } else {
                    2
                };
                o[c] += 1;
            }
        }
    }
    o
}
thread_local! { static LOOPS: std::cell::RefCell<Option<Vec<(u32, u32, u32)>>> = const { std::cell::RefCell::new(None) }; }
fn loops_of(v: &[It], shift: u32, out: &mut Vec<(u32, u32, u32)>) {
    for it in v {
        if let It::Loop { body, n, step, pos, .. } = it {
            out.push((pos + shift, *n, *step));
            (0..*n).for_each(|t| loops_of(body, shift + t * step, out));
        }
    }
}

/// The two calling rules and the pointer slot, on a design's tree.
#[derive(Default, Debug, Clone)]
pub struct Rules {
    pub rows: u64,
    pub runs: u64,
    /// Outside cells a run's own rows read, distinct a run (no passing through).
    pub cells: u64,
    /// Release constants a run's own rows read, distinct a run.
    pub consts: u64,
    /// Fixed offsets around the callee: written in place by the caller for its first reader; a value handed to
    /// a further call; the caller reading a result; the same routine's run before; the composite's own rows;
    /// a routine's result handed to another routine; another composite's.
    pub fable: [u64; 7],
    /// Previous frame free: read from the span before; from an older one.
    pub astra: [u64; 2],
    pub spans: u64,
    /// Rows by outside operands: none, one, two, three, four or more.
    pub by_n: [u64; 5],
    /// Rows served by the slot; copies left; (run, source) pairs, each source a run / the glue of one composite one source.
    pub slot: u64,
    pub copies: u64,
    pub ptrs: [u64; 2],
    /// Most pointers a run needs, and the runs that need 0, 1, 2, 3, 4, more (the second way).
    pub most: u32,
    pub need: [u64; 6],
    /// Rows on the chips with a slot.
    pub slot_chip_rows: u64,
    pub copies_by: [u64; 13],
}
/// `nodes`: the program's own scopes; `tree`: the design's ([`design_tree`]); `d.glue` scopes are the composites.
pub fn rules(p: &Prog, nodes: &[Node], tree: &[Node], d: &Design) -> Rules {
    let prod = producers(p);
    let n = p.len();
    let lab = |x: u32| if x == NONE { "" } else { p.labels[x as usize].as_str() };
    // The composite each row belongs to.
    let mut comp = vec![0u32; n];
    for (i, k) in nodes.iter().enumerate().skip(1) {
        if d.glue.iter().any(|g| g == lab(k.label)) {
            comp[k.lo as usize..k.hi as usize].fill(i as u32);
        }
    }
    let hole: Vec<bool> = tree.iter().map(|k| d.hole.iter().any(|g| g == lab(k.label))).collect();
    let glue: Vec<bool> = tree.iter().map(|k| lab(k.label).starts_with("g:")).collect();
    let mut own = vec![0u32; n];
    for (i, k) in tree.iter().enumerate().skip(1) {
        if !hole[i] {
            own[k.lo as usize..k.hi as usize].fill(i as u32);
        }
    }
    let mut o = Rules { rows: p.lines.iter().map(|x| *x as u64).sum(), ..Rules::default() };
    o.runs = (1..tree.len()).filter(|&x| !hole[x]).count() as u64;
    // The run before, of the same routine, under the same parent.
    let mut before = vec![NONE; tree.len()];
    for k in tree {
        for w in k.kids.windows(2) {
            if tree[w[0] as usize].label == tree[w[1] as usize].label && !glue[w[1] as usize] {
                before[w[1] as usize] = w[0];
            }
        }
    }
    // Spans in order of execution.
    let mut span = vec![0u32; n];
    for i in 1..n {
        span[i] = span[i - 1] + (own[i] != own[i - 1]) as u32;
    }
    o.spans = span[n - 1] as u64 + 1;
    let absolute = |a: u32| a == 0 || prod[a as usize] < p.release && p.ops[prod[a as usize] as usize] & 0xff == 0;
    let mut seen: std::collections::HashSet<(u32, u32)> = Default::default();
    let mut cseen: std::collections::HashSet<(u32, u32)> = Default::default();
    let mut sseen: std::collections::HashSet<(u32, u32)> = Default::default();
    let mut placed: std::collections::HashSet<u32> = Default::default();
    let mut copied: std::collections::HashSet<(u32, u32)> = Default::default();
    // Position of an operand the slot can take.
    let slotted = |i: usize, at: usize| -> bool {
        match (p.ops[i] & 0xff, p.ops[i] >> 8) {
            (2, 0 | 1 | 2) => at < 2,
            (2, 4) => at < 2,
            (2, 3 | 5) => at == 0,
            (3 | 9, _) => at == 0,
            (5, 1) => true,
            _ => false,
        }
    };
    let mut lanes_ok = vec![false; n];
    for pass in 0..2 {
        for i in 0..n {
            let x = own[i];
            let kind = (p.ops[i] & 0xff) as usize;
            if pass == 0 && matches!(kind, 2 | 3 | 5 | 9) {
                o.slot_chip_rows += 1;
            }
            let out = |a: u32| -> bool {
                let q = prod[a as usize];
                !absolute(a) && !(q >= tree[x as usize].lo && q < tree[x as usize].hi && x > 0)
            };
            let far: Vec<usize> = (0..p.r(i).len()).filter(|&k| out(p.r(i)[k])).collect();
            if pass == 1 {
                if lanes_ok[i] {
                    o.slot += 1;
                    let y = own[prod[p.r(i)[far[0]] as usize] as usize];
                    sseen.insert((x, y));
                    continue;
                }
                let left: Vec<u32> = far.iter().map(|&k| p.r(i)[k]).filter(|a| !copied.contains(&(x, *a))).collect();
                if let Some((&a, rest)) = left.split_first() {
                    o.slot += 1;
                    sseen.insert((x, own[prod[a as usize] as usize]));
                    for &b in rest {
                        if copied.insert((x, b)) {
                            o.copies_by[kind] += 1;
                        }
                    }
                }
                continue;
            }
            o.by_n[far.len().min(4)] += 1;
            for &a in p.r(i) {
                if a != 0 && absolute(a) && cseen.insert((x, a)) {
                    o.consts += 1;
                }
                // Astra's rule goes by spans: a run cut by a call reads its own older rows too.
                let q = prod[a as usize];
                if !absolute(a) && span[q as usize] != span[i] && seen.insert((span[i] | 1 << 31, a)) {
                    o.astra[(span[q as usize] + 1 != span[i]) as usize] += 1;
                }
            }
            for &k in &far {
                let a = p.r(i)[k];
                if !seen.insert((x, a)) {
                    continue;
                }
                o.cells += 1;
                let q = prod[a as usize] as usize;
                let y = own[q];
                let mut up = tree[x as usize].parent;
                while hole[up as usize] {
                    up = tree[up as usize].parent;
                }
                let same = comp[q] == comp[i];
                let c = if glue[x as usize] {
                    if !same { 6 } else if glue[y as usize] { 4 } else { 2 }
                } else if y == before[x as usize] {
                    3
                } else if up != 0 && y == up || up == 0 && same && glue[y as usize] {
                    if placed.insert(a) { 0 } else { 1 }
                } else if same {
                    5
                } else {
                    6
                };
                o.fable[c] += 1;
            }
            // Copies no slot can avoid.
            if kind == 5 && p.ops[i] >> 8 == 0 && !far.is_empty() {
                let y = own[prod[p.r(i)[far[0]] as usize] as usize];
                lanes_ok[i] = (0..4).all(|k| p.r(i)[k] == 0 || far.contains(&k) && own[prod[p.r(i)[k] as usize] as usize] == y);
            }
            if !lanes_ok[i] {
                for &k in &far {
                    if !slotted(i, k) && copied.insert((x, p.r(i)[k])) {
                        o.copies_by[kind] += 1;
                    }
                }
            }
        }
    }
    o.copies = copied.len() as u64;
    // Sources: the copies' too (a copy reads through a pointer).
    for &(x, a) in &copied {
        sseen.insert((x, own[prod[a as usize] as usize]));
    }
    o.ptrs[0] = sseen.len() as u64;
    let merged: std::collections::HashSet<(u32, u32)> = sseen
        .iter()
        .map(|&(x, y)| (x, if glue[y as usize] { 1 << 31 | comp[tree[y as usize].lo as usize] } else { y }))
        .collect();
    o.ptrs[1] = merged.len() as u64;
    let mut per: HashMap<u32, u32> = HashMap::new();
    merged.iter().for_each(|m| *per.entry(m.0).or_default() += 1);
    per.values().for_each(|v| {
        o.most = o.most.max(*v);
        o.need[(*v).min(5) as usize] += 1;
    });
    o.need[0] = o.runs - per.len() as u64;
    o
}

// ---------------------------------------------------------------------------------------------------------
// The rows between routines as code: loops whose count, list and addresses are data.

/// What the cut knows before it reads a program: per scope label the contents seen (a content: its rows' operations,
/// no wiring), and the loop bodies seen. Learned from some programs, then used on others.
#[derive(Default, Clone)]
pub struct Known {
    pub content: HashMap<String, std::collections::BTreeMap<u64, u32>>,
    pub looping: std::collections::HashSet<String>,
    pub bodies: HashMap<String, std::collections::BTreeSet<Vec<u64>>>,
}
/// The most rows learned of one content.
const INLINE: u32 = 256;
/// What is written out in full: a scope's content that is known, of at most `rows` rows, in a scope with at most
/// `variants` of them. Any other goes through the general code: its loops.
#[derive(Clone, Copy)]
pub struct Full {
    pub variants: usize,
    pub rows: u32,
}
#[derive(Clone)]
enum Tok {
    Row(u32, u64),
    Kid(u32, u64),
    Rep(Vec<Vec<Tok>>, Vec<u64>),
}
impl Tok {
    fn key(&self) -> u64 {
        match self {
            Tok::Row(_, k) | Tok::Kid(_, k) => *k,
            Tok::Rep(_, k) => k.iter().fold(0x4c00, |h, x| mix(h, *x)),
        }
    }
}
/// Runs of equal stretches by key alone, the shortest first; a known body met once is a run of one.
fn runs(mut v: Vec<Tok>, known: Option<&std::collections::BTreeSet<Vec<u64>>>) -> Vec<Tok> {
    for size in 1..=48usize {
        let mut again = true;
        while again {
            again = false;
            if v.len() < size {
                break;
            }
            let k: Vec<u64> = v.iter().map(Tok::key).collect();
            let mut out: Vec<Tok> = Vec::with_capacity(v.len());
            let mut i = 0;
            let mut it: Vec<Option<Tok>> = v.into_iter().map(Some).collect();
            while i < it.len() {
                let mut n = 1;
                while i + (n + 1) * size <= it.len() && k[i..i + size] == k[i + n * size..i + (n + 1) * size] {
                    n += 1;
                }
                let lone = size == 1 && matches!(it[i], Some(Tok::Rep(..)));
                let once = n == 1 && !lone && i + size <= it.len() && known.is_some_and(|b| b.contains(&k[i..i + size]));
                if n > 1 && !(size == 1 && lone && false) || once {
                    let passes = (0..n).map(|t| (0..size).map(|j| it[i + t * size + j].take().unwrap()).collect()).collect();
                    out.push(Tok::Rep(passes, k[i..i + size].to_vec()));
                    i += n * size;
                    // Longer bodies are made of what this left: once more over the same size is not needed.
                } else {
                    out.push(it[i].take().unwrap());
                    i += 1;
                }
            }
            v = out;
        }
    }
    v
}

/// `nodes` with a scope for each tree of a ladder step's relation (one half or two, then its weights).
pub fn with_trees(p: &mut Prog, nodes: &[Node]) -> Vec<Node> {
    let find = |p: &Prog, l: &str| p.labels.iter().position(|x| x == l).map(|x| x as u32);
    let (Some(rel), Some(frac)) = (find(p, "emit_relation"), find(p, "emit_fraction")) else { return nodes.to_vec() };
    let label = p.labels.len() as u32;
    p.labels.push("rel_tree".into());
    let mut v: Vec<(u32, u32, u32, u32)> = vec![];
    for (i, k) in nodes.iter().enumerate().skip(1) {
        if k.hi > k.lo {
            v.push((k.lo, k.hi, i as u32 * 2 + 1, k.label));
        }
        if k.label != rel {
            continue;
        }
        let f: Vec<&Node> = k.kids.iter().map(|&c| &nodes[c as usize]).filter(|c| c.label == frac).collect();
        let mut j = 0;
        while j < f.len() {
            let two = j + 1 < f.len() && f[j + 1].lo == f[j].hi;
            let n = j + 1 + two as usize;
            v.push((f[j].lo, f.get(n).map_or(k.hi, |x| x.lo), i as u32 * 2 + 2, label));
            j = n;
        }
    }
    v.sort_by_key(|c| (c.0, std::cmp::Reverse(c.1), c.2));
    let mut out = vec![Node { lo: 0, hi: p.len() as u32, label: NONE, parent: NONE, kids: vec![] }];
    let mut st = vec![0u32];
    for (lo, hi, _, label) in v {
        while out[*st.last().unwrap() as usize].hi <= lo {
            st.pop();
        }
        let parent = *st.last().unwrap();
        assert!(hi <= out[parent as usize].hi, "scopes nest");
        let id = out.len() as u32;
        out.push(Node { lo, hi, label, parent, kids: vec![] });
        out[parent as usize].kids.push(id);
        st.push(id);
    }
    out
}

/// The cut's result: units (first, last + 1, how: 0 straight, 1 a loop's passes, 2 a switched pass), the passes over
/// loops that hold calls or loops, the scopes entered, and what is learned.
#[derive(Default)]
pub struct Code {
    pub units: Vec<(u32, u32, u8)>,
    pub passes: u64,
    pub loops: u64,
    pub entered: u64,
    /// The control text: per composite scope its order of parts, every count erased.
    pub text: HashMap<String, HashMap<u64, u64>>,
    /// The parts those orders are made of, order and count erased.
    pub parts: HashMap<String, std::collections::BTreeSet<u64>>,
}
/// `routine`: a scope that is a call of its own. `inside[x]`: within a routine, not the glue's.
pub fn code_cut(p: &Prog, nodes: &[Node], routine: &[bool], skip: &[bool], known: &Known, learn: Option<&mut Known>, size: u32, full: Full) -> Code {
    let prod = producers(p);
    let absolute = |a: u32| a == 0 || prod[a as usize] < p.release && p.ops[prod[a as usize] as usize] & 0xff == 0;
    let lab = |x: u32| if x == 0 { "root" } else { p.labels[nodes[x as usize].label as usize].as_str() };
    let word = |l: &str| l.bytes().fold(0x77, |h, b| mix(h, b as u64));
    let row = |i: u32, x: u32| -> u64 {
        let k = &nodes[x as usize];
        let u = i as usize;
        p.r(u).iter().fold(mix(mix(5, p.ops[u] as u64), p.imm[u]), |h, &a| {
            let c = if absolute(a) { 2 } else if prod[a as usize] >= k.lo && prod[a as usize] < k.hi { 1 } else { 3 };
            mix(h, c)
        })
    };
    struct W<'a> {
        p: &'a Prog,
        nodes: &'a [Node],
        routine: &'a [bool],
        skip: &'a [bool],
        known: &'a Known,
        learn: Option<&'a mut Known>,
        size: u32,
        full: Full,
        /// Per scope: 0 the general code, 1 written out, 2 written out behind a switch.
        form: Vec<u8>,
        o: Code,
        buf: Option<(u32, u32, u8)>,
    }
    impl W<'_> {
        fn flush(&mut self) {
            if let Some(b) = self.buf.take() {
                self.o.units.push(b);
            }
        }
        fn add(&mut self, lo: u32, hi: u32) {
            match &mut self.buf {
                Some(b) if b.1 == lo => b.1 = hi,
                _ => {
                    self.flush();
                    self.buf = Some((lo, hi, 0));
                }
            }
        }
    }
    fn span(nodes: &[Node], t: &Tok) -> (u32, u32) {
        match t {
            Tok::Row(i, _) => (*i, i + 1),
            Tok::Kid(k, _) => (nodes[*k as usize].lo, nodes[*k as usize].hi),
            Tok::Rep(b, _) => (span(nodes, &b[0][0]).0, span(nodes, b.last().unwrap().last().unwrap()).1),
        }
    }
    fn flat(w: &W, t: &Tok) -> bool {
        match t {
            Tok::Row(..) => true,
            Tok::Kid(k, _) => !w.routine[*k as usize] && w.form[*k as usize] > 0,
            Tok::Rep(..) => false,
        }
    }
    fn emit(w: &mut W, v: &[Tok], lab: &dyn Fn(u32) -> String, row: &dyn Fn(u32, u32) -> u64) {
        for t in v {
            let (lo, hi) = span(w.nodes, t);
            match t {
                Tok::Row(..) => {
                    // Lane packs are a unit of their own: how many stand before a hash block is data.
                    let pack = |i: u32| w.p.ops[i as usize] & 0xff == 5;
                    if w.buf.is_some_and(|b| b.1 == lo && pack(b.1 - 1) != pack(lo)) {
                        w.flush();
                    }
                    w.add(lo, hi)
                }
                Tok::Kid(k, _) if w.routine[*k as usize] => {
                    w.flush();
                    // What it leaves to its caller.
                    holes(w, *k, lab, row);
                }
                Tok::Kid(k, _) if flat(w, t) => {
                    if w.form[*k as usize] == 2 {
                        w.flush();
                        w.o.units.push((lo, hi, 2));
                    } else {
                        w.add(lo, hi);
                    }
                }
                Tok::Kid(k, _) => {
                    w.flush();
                    w.o.entered += 1;
                    visit(w, *k, lab, row);
                    w.flush();
                }
                Tok::Rep(passes, _) => {
                    w.flush();
                    w.o.loops += 1;
                    let all = passes[0].iter().all(|t| flat(w, t));
                    if all {
                        // Members of one kind in a row, as many a unit as hold about `size` rows; the rest by powers of two.
                        // A list whose members differ in kind picks the kind again where it changes.
                        let kind = |b: &Vec<Tok>| -> (u64, u32) {
                            let (lo, hi) = (span(w.nodes, &b[0]).0, span(w.nodes, b.last().unwrap()).1);
                            ((lo..hi).fold(1, |h, i| mix(mix(h, w.p.ops[i as usize] as u64), w.p.imm[i as usize])), hi - lo)
                        };
                        let kinds: Vec<(u64, u32)> = passes.iter().map(kind).collect();
                        let mixed = kinds.iter().any(|k| *k != kinds[0]);
                        let mut at = 0;
                        while at < passes.len() {
                            let mut left = kinds[at..].iter().take_while(|k| **k == kinds[at]).count();
                            let u = w.size.div_ceil(kinds[at].1).next_power_of_two() as usize;
                            let mut first = mixed;
                            while left > 0 {
                                let mut t = u;
                                while t > left {
                                    t /= 2;
                                }
                                let last = span(w.nodes, passes[at + t - 1].last().unwrap()).1;
                                w.o.units.push((span(w.nodes, &passes[at][0]).0, last, 1 + first as u8));
                                first = false;
                                at += t;
                                left -= t;
                            }
                        }
                    } else {
                        for b in passes {
                            w.o.passes += 1;
                            emit(w, b, lab, row);
                            w.flush();
                        }
                    }
                }
            }
        }
    }
    fn holes(w: &mut W, x: u32, lab: &dyn Fn(u32) -> String, row: &dyn Fn(u32, u32) -> u64) {
        for c in w.nodes[x as usize].kids.clone() {
            if w.skip[c as usize] {
                visit(w, c, lab, row);
                w.flush();
            } else {
                holes(w, c, lab, row);
            }
        }
    }
    fn visit(w: &mut W, x: u32, lab: &dyn Fn(u32) -> String, row: &dyn Fn(u32, u32) -> u64) {
        let k = &w.nodes[x as usize];
        let mut v = vec![];
        let (mut i, mut c) = (k.lo, 0);
        while i < k.hi {
            if c < k.kids.len() && w.nodes[k.kids[c] as usize].lo == i {
                let id = k.kids[c];
                c += 1;
                if w.nodes[id as usize].hi > i {
                    v.push(Tok::Kid(id, lab(id).bytes().fold(0x77, |h, b| mix(h, b as u64))));
                    i = w.nodes[id as usize].hi;
                }
                continue;
            }
            v.push(Tok::Row(i, row(i, x)));
            i += 1;
        }
        let l = lab(x);
        let v = runs(v, w.known.bodies.get(&l));
        let text = v.iter().fold(3, |h, t| mix(h, t.key()));
        *w.o.text.entry(l.clone()).or_default().entry(text).or_default() += 1;
        fn parts(v: &[Tok], o: &mut std::collections::BTreeSet<u64>) {
            for t in v {
                match t {
                    Tok::Rep(b, _) => b.iter().for_each(|b| parts(b, o)),
                    _ => {
                        o.insert(t.key());
                    }
                }
            }
        }
        parts(&v, w.o.parts.entry(l.clone()).or_default());
        if let Some(n) = &mut w.learn {
            // A loop of rows alone, or of anything: this scope is not of one size.
            fn note(v: &[Tok], n: &mut Known, l: &str) {
                for t in v {
                    if let Tok::Rep(b, k) = t {
                        n.looping.insert(l.into());
                        n.bodies.entry(l.into()).or_default().insert(k.clone());
                        b.iter().for_each(|b| note(b, n, l));
                    }
                }
            }
            note(&v, n, &l);
        }
        emit(w, &v, lab, row);
        w.flush();
    }
    let _ = word;
    let name = |x: u32| lab(x).to_string();
    let mut w = W { p, nodes, routine, skip, known, learn, size, full, form: vec![0; nodes.len()], o: Code::default(), buf: None };
    // Contents first: every scope's rows, wiring left out. One that holds a routine has none.
    let mut calls = w.routine.to_vec();
    for x in (1..nodes.len()).rev() {
        if calls[x] {
            calls[nodes[x].parent as usize] = true;
        }
    }
    for (x, k) in w.nodes.iter().enumerate().skip(1) {
        if k.hi == k.lo || k.hi - k.lo > INLINE || calls[x] {
            continue;
        }
        let h = (k.lo..k.hi).fold(1, |h, i| mix(mix(h, w.p.ops[i as usize] as u64), w.p.imm[i as usize]));
        if let Some(c) = w.known.content.get(lab(x as u32))
            && c.len() <= w.full.variants
            && k.hi - k.lo <= w.full.rows
            && c.contains_key(&h)
        {
            w.form[x] = 1 + (c.len() > 1) as u8;
        }
        if let Some(n) = &mut w.learn {
            n.content.entry(name(x as u32)).or_default().insert(h, k.hi - k.lo);
        }
    }
    visit(&mut w, 0, &name, &row);
    w.o
}

/// The design's tree with the glue as [`code_cut`]'s units. `known` is learned from these programs beforehand.
pub fn code_tree(p: &mut Prog, nodes: &[Node], d: &Design, known: &Known, learn: Option<&mut Known>, full: Full) -> (Vec<Node>, Code) {
    let is = |v: &[String], x: usize| x > 0 && nodes[x].hi > nodes[x].lo && v.iter().any(|l| *l == p.labels[nodes[x].label as usize]);
    let routine: Vec<bool> = (0..nodes.len()).map(|x| is(&d.routine, x)).collect();
    // Within a routine only its holes and its nested routines count.
    let skip: Vec<bool> = (0..nodes.len()).map(|x| is(&d.hole, x)).collect();
    let code = code_cut(p, nodes, &routine, &skip, known, learn, d.unit, full);
    let l = p.labels.len() as u32;
    let mut cuts: Vec<(u32, u32, u32)> =
        (1..nodes.len()).filter(|&x| routine[x] || skip[x]).map(|x| (nodes[x].lo, nodes[x].hi, nodes[x].label)).collect();
    cuts.extend(code.units.iter().map(|u| (u.0, u.1, l + u.2 as u32)));
    p.labels.extend(["g:straight", "g:loop", "g:switch"].map(String::from));
    cuts.sort_by_key(|c| (c.0, std::cmp::Reverse(c.1), c.2 >= l));
    let mut out = vec![Node { lo: 0, hi: p.len() as u32, label: NONE, parent: NONE, kids: vec![] }];
    let mut st = vec![0u32];
    for (lo, hi, label) in cuts {
        while out[*st.last().unwrap() as usize].hi <= lo {
            st.pop();
        }
        let parent = *st.last().unwrap();
        assert!(hi <= out[parent as usize].hi, "a unit crosses a scope");
        let id = out.len() as u32;
        out.push(Node { lo, hi, label, parent, kids: vec![] });
        out[parent as usize].kids.push(id);
        st.push(id);
    }
    (out, code)
}
