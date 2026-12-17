//! S0 step 1 census (scratch, test only): does the ordinary level-1 program split into a small
//! fixed set of straight-line bodies? Emits the ordinary (Ladders) closed level-1 program from a
//! saved statement, segments it at the emitter's routine scopes (`builder::census_hook`), hashes
//! each segment with segment-local addressing (writes by local ordinal, constants as literal
//! slots, other reads as external slots by first appearance, hints by arena slot and relative
//! index), and reports bodies, ROM size, schedule entries, pages, page-terms and per-instance
//! literals at two granularities: routine (innermost scope) and group (front / group / tail).

use super::builder::census_hook as hook;
use math::field::traits::IsPrimeField;
use super::instr::Instr;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::hash::{Hash, Hasher};

const N_CHIPS: usize = 13;
const CHIP_NAMES: [&str; N_CHIPS] = [
    "const", "balu", "xalu", "select", "mux", "cap", "cap_read", "bitdec", "b3l", "b3l_round",
    "lanes", "hint", "public",
];
const CHIP_COLS: [u64; N_CHIPS] = [6, 10, 11, 8, 6, 6, 5, 134, 21, 3, 12, 2, 3];

fn chip_rows(i: &Instr, rows: &mut [u64; N_CHIPS]) {
    match i {
        Instr::Const { .. } => rows[0] += 1,
        Instr::BaseAlu { .. } => rows[1] += 1,
        Instr::ExtAlu { .. } => rows[2] += 1,
        Instr::Select { .. } => rows[3] += 1,
        Instr::Mux { .. } => rows[4] += 1,
        Instr::CapTable(t) => rows[5] += t.nodes.len() as u64,
        Instr::CapRead { .. } => rows[6] += 1,
        Instr::BitDec { .. } => rows[7] += 1,
        Instr::B3l(_) | Instr::B2l(_) => {
            rows[8] += 1;
            rows[9] += 7;
        }
        Instr::Pack { .. } | Instr::Unpack { .. } => rows[10] += 1,
        Instr::Hint { .. } => rows[11] += 1,
        Instr::Public { .. } => rows[12] += 1,
    }
}

/// The Debug skeleton of a boxed instruction with every `Addr(n)` replaced by `A`.
fn scrub(i: &Instr) -> String {
    let s = format!("{i:?}");
    let mut out = String::with_capacity(s.len());
    let mut rest = s.as_str();
    while let Some(p) = rest.find("Addr(") {
        out.push_str(&rest[..p]);
        out.push('A');
        let q = rest[p..].find(')').unwrap();
        rest = &rest[p + q + 1..];
    }
    out.push_str(rest);
    out
}

#[derive(Clone, Default)]
struct SegOut {
    shape: u128,
    full: u128,
    lits: Vec<[u64; 4]>,
    ext: Vec<u64>,
    ext_prod_label: Vec<&'static str>,
    hints: Vec<(u32, u32)>,
    fresh: u32,
    first_write: u64,
    n: u64,
    rows: [u64; N_CHIPS],
    label: &'static str,
    top: usize,
    folded: u128,
    folded_n: u64,
}

struct H2(std::collections::hash_map::DefaultHasher, std::collections::hash_map::DefaultHasher);
impl H2 {
    fn new() -> Self {
        let mut b = std::collections::hash_map::DefaultHasher::new();
        0xb0d1u64.hash(&mut b);
        Self(std::collections::hash_map::DefaultHasher::new(), b)
    }
    fn u(&mut self, v: u64) {
        v.hash(&mut self.0);
        v.hash(&mut self.1);
    }
    fn s(&mut self, v: &str) {
        v.hash(&mut self.0);
        v.hash(&mut self.1);
    }
    fn fin(&self) -> u128 {
        ((self.0.finish() as u128) << 64) | self.1.finish() as u128
    }
}

/// Greedy loop folding: a maximal run (>= 2 repeats) of a period-p block of tokens (p <= 48)
/// becomes one LOOP token over the block's hash, its count dropped (a schedule count). Two passes,
/// for one level of nesting. Returns the folded hash and the folded length (each loop body once).
fn fold(toks: &[u64]) -> (u128, u64) {
    fn pass(t: &[(u64, u64)]) -> Vec<(u64, u64)> {
        let mut out = Vec::with_capacity(t.len());
        let mut i = 0;
        while i < t.len() {
            let (mut bp, mut br) = (1usize, 1usize);
            for p in 1..=48usize {
                if i + 2 * p > t.len() {
                    break;
                }
                if t[i + p].0 != t[i].0 {
                    continue;
                }
                let mut reps = 1;
                while i + (reps + 1) * p <= t.len()
                    && t[i + reps * p..i + (reps + 1) * p]
                        .iter()
                        .zip(&t[i..i + p])
                        .all(|(a, b)| a.0 == b.0)
                {
                    reps += 1;
                }
                if reps >= 2 && reps * p > br * bp {
                    bp = p;
                    br = reps;
                }
            }
            if br >= 2 {
                let mut h = std::collections::hash_map::DefaultHasher::new();
                0x100Fu64.hash(&mut h);
                let mut len = 0;
                for x in &t[i..i + bp] {
                    x.0.hash(&mut h);
                    len += x.1;
                }
                out.push((h.finish(), len));
                i += bp * br;
            } else {
                out.push(t[i]);
                i += 1;
            }
        }
        out
    }
    let t: Vec<(u64, u64)> = toks.iter().map(|&x| (x, 1)).collect();
    let t = pass(&pass(&t));
    let mut h = H2::new();
    let mut n = 0;
    for x in &t {
        h.u(x.0);
        n += x.1;
    }
    (h.fin(), n)
}

pub(crate) struct Census {
    pub(crate) lines: Vec<String>,
    /// Shape hash -> (instrs, label).
    pub(crate) bodies: HashMap<u128, (u64, &'static str)>,
    pub(crate) folded: HashMap<u128, (u64, &'static str)>,
}

/// Labels whose zero reads land on a zero block laid out like the wires (run 2: dead slots).
const ZERO_BLOCK: [&str; 1] = ["emit_counted_steps"];

type Seg = (usize, usize, &'static str, bool);

/// Segments `(lo, hi, label, zero_block)`: maximal runs of instructions of one innermost scope
/// instance; `zero_block` when an enclosing scope is in [`ZERO_BLOCK`].
fn segments(n: usize, marks: &[(usize, &'static str, bool)]) -> Vec<Seg> {
    let mut stack: Vec<&'static str> = Vec::new();
    let mut segs = Vec::new();
    let mut cur: &'static str = "root";
    let mut at = 0usize;
    let mut zb = 0usize;
    let push = |segs: &mut Vec<Seg>, lo: usize, hi: usize, l: &'static str, z: bool| {
        if hi > lo {
            segs.push((lo, hi, l, z));
        }
    };
    for &(pos, label, enter) in marks {
        push(&mut segs, at, pos, cur, zb > 0);
        at = pos;
        if enter {
            if ZERO_BLOCK.contains(&label) {
                zb += 1;
            }
            stack.push(cur);
            cur = label;
        } else {
            if ZERO_BLOCK.contains(&label) {
                zb -= 1;
            }
            cur = stack.pop().unwrap_or("root");
        }
    }
    push(&mut segs, at, n, cur, zb > 0);
    segs
}

fn analyse(
    instrs: &[Instr],
    n_addr: u64,
    mult: &[u64],
    segs: &[Seg],
    marks: &[(usize, &'static str, bool)],
    lines: &mut Vec<String>,
) -> (HashMap<u128, (u64, &'static str)>, HashMap<u128, (u64, &'static str)>) {
    let gran = "routine";
    // Producer segment and local ordinal of every non-constant address; constants are frame cells
    // (no producer body): every constant read is an outside read.
    let mut prod: Vec<u32> = vec![u32::MAX; n_addr as usize];
    let mut local: Vec<u32> = vec![0; n_addr as usize];
    let mut is_const: Vec<bool> = vec![false; n_addr as usize];
    let mut is_zero: Vec<bool> = vec![false; n_addr as usize];
    let mut w = Vec::new();
    for (si, &(lo, hi, _, _)) in segs.iter().enumerate() {
        let mut k = 0u32;
        for ins in &instrs[lo..hi] {
            if let Instr::Const { out, value, .. } = ins {
                is_const[out.0 as usize] = true;
                is_zero[out.0 as usize] = value
                    .iter()
                    .all(|x| crate::tables::types::GoldilocksField::canonical(x.value()) == 0);
                continue;
            }
            w.clear();
            ins.writes_into(&mut w);
            for a in &w {
                prod[a.0 as usize] = si as u32;
                local[a.0 as usize] = k;
                k += 1;
            }
        }
    }
    let mut outside_reads: Vec<u32> = vec![0; n_addr as usize];
    let mut all_reads: Vec<u32> = vec![0; n_addr as usize];
    let mut outs = Vec::with_capacity(segs.len());
    let mut r = Vec::new();
    let mut edges_distinct: u64 = 0;
    let mut mult_hash: HashMap<u128, HashSet<u128>> = HashMap::new();
    let mut fresh_zero_reads: u64 = 0;
    for (si, &(lo, hi, label, zb)) in segs.iter().enumerate() {
        let mut so = SegOut {
            label,
            first_write: u64::MAX,
            ..Default::default()
        };
        let mut hs = H2::new();
        let mut hm = H2::new();
        let mut ext_slot: HashMap<u64, u32> = HashMap::new();
        let mut arena_slot: HashMap<u32, (u32, u32)> = HashMap::new();
        let mut toks: Vec<u64> = Vec::with_capacity(hi - lo);
        let mut kloc: u64 = 0;
        for ins in &instrs[lo..hi] {
            if matches!(ins, Instr::Const { .. }) {
                continue;
            }
            so.n += 1;
            chip_rows(ins, &mut so.rows);
            let mut ht = std::collections::hash_map::DefaultHasher::new();
            let opk: u64 = match ins {
                Instr::Const { .. } => 0,
                Instr::BaseAlu { op, .. } => 100 + *op as u64,
                Instr::ExtAlu { op, .. } => 200 + *op as u64,
                Instr::Select { .. } => 3,
                Instr::Mux { .. } => 4,
                Instr::CapTable(t) => 5000 + t.nodes.len() as u64,
                Instr::CapRead { .. } => 6,
                Instr::BitDec { bits, halves, .. } => {
                    7000 + 2 * bits.len() as u64 + halves.is_some() as u64
                }
                Instr::Hint { .. } => 8,
                Instr::Pack { .. } => 9,
                Instr::Unpack { .. } => 10,
                Instr::B3l(_) | Instr::B2l(_) => 11,
                Instr::Public { .. } => 12,
            };
            hs.u(opk);
            opk.hash(&mut ht);
            if matches!(ins, Instr::B3l(_) | Instr::B2l(_) | Instr::CapTable(_)) {
                let sk = scrub(ins);
                hs.s(&sk);
                sk.hash(&mut ht);
            }
            if let Instr::Hint { arena, index, .. } = ins {
                let n = arena_slot.len() as u32;
                let e = arena_slot.entry(*arena).or_insert_with(|| {
                    so.hints.push((*arena, *index));
                    (n, *index)
                });
                hs.u(e.0 as u64);
                hs.u(index.wrapping_sub(e.1) as u64);
                (90u64, e.0).hash(&mut ht);
            }
            if let Instr::Public { index, .. } = ins {
                hs.u(*index as u64);
            }
            w.clear();
            ins.writes_into(&mut w);
            for a in &w {
                so.first_write = so.first_write.min(a.0);
                hs.u(1);
                hs.u(local[a.0 as usize] as u64);
                hm.u(mult[a.0 as usize]);
            }
            if let Some(a) = w.first() {
                kloc = local[a.0 as usize] as u64;
            }
            r.clear();
            ins.reads_into(&mut r);
            for a in &r {
                let a = a.0;
                all_reads[a as usize] += 1;
                if !is_const[a as usize] && prod[a as usize] == si as u32 {
                    hs.u(1);
                    hs.u(local[a as usize] as u64);
                    let d = kloc.saturating_sub(local[a as usize] as u64);
                    (92u64, if d <= 64 { d } else { 1 << 40 }).hash(&mut ht);
                } else {
                    outside_reads[a as usize] += 1;
                    93u64.hash(&mut ht);
                    let fresh = zb && is_zero[a as usize];
                    let n = ext_slot.len() as u32 + so.fresh;
                    let e = if fresh {
                        fresh_zero_reads += 1;
                        so.fresh += 1;
                        so.ext.push(a);
                        so.ext_prod_label.push("zero_block");
                        edges_distinct += 1;
                        n
                    } else {
                        *ext_slot.entry(a).or_insert_with(|| {
                            so.ext.push(a);
                            let p = prod[a as usize];
                            so.ext_prod_label.push(if is_const[a as usize] {
                                "const"
                            } else if p == u32::MAX {
                                "none"
                            } else {
                                segs[p as usize].2
                            });
                            edges_distinct += 1;
                            n
                        })
                    };
                    hs.u(3);
                    hs.u(e as u64);
                }
            }
            toks.push(ht.finish());
        }
        so.shape = hs.fin();
        hm.u(so.shape as u64);
        hm.u((so.shape >> 64) as u64);
        let mh = hm.fin();
        if so.n > 0 {
            mult_hash.entry(so.shape).or_default().insert(mh);
        }
        let (fh, fnn) = fold(&toks);
        so.folded = fh;
        so.folded_n = fnn;
        outs.push(so);
    }
    // (1) Multiplicity: compiler multiplicity against reads seen per instruction; outside reads.
    let mut mismatch = 0u64;
    let mut cells_out_const = 0u64;
    let mut cells_out_cell = 0u64;
    let mut edges_out_const = 0u64;
    let mut edges_out_cell = 0u64;
    let mut cells_written = 0u64;
    let mut out_by_prod: BTreeMap<&'static str, (u64, u64)> = BTreeMap::new();
    for a in 0..n_addr as usize {
        if all_reads[a] as u64 != mult[a] {
            mismatch += 1;
        }
        if is_const[a] {
            if outside_reads[a] > 0 {
                cells_out_const += 1;
                edges_out_const += outside_reads[a] as u64;
            }
        } else if prod[a] != u32::MAX {
            cells_written += 1;
            if outside_reads[a] > 0 {
                cells_out_cell += 1;
                edges_out_cell += outside_reads[a] as u64;
                let e = out_by_prod.entry(segs[prod[a] as usize].2).or_default();
                e.0 += 1;
                e.1 += outside_reads[a] as u64;
            }
        }
    }
    let shapes_split_by_mult = mult_hash.values().filter(|v| v.len() > 1).count();
    let bodies_plus_mult: usize = mult_hash.values().map(|v| v.len()).sum();
    lines.push(format!(
        "S0 {gran} MULT compiler-vs-reads mismatched cells {mismatch}; written cells {cells_written}; \
         cells read from outside their body: {cells_out_cell} cells + {cells_out_const} constants; \
         outside-read edges (operand reads) {} (cells {edges_out_cell}, constants {edges_out_const}); \
         distinct (segment, cell) edges {edges_distinct} (fresh zero-block reads {fresh_zero_reads}); \
         bodies(shape) {} bodies(shape+mult) {bodies_plus_mult} shapes split by mult {shapes_split_by_mult}",
        edges_out_cell + edges_out_const,
        mult_hash.len(),
    ));
    let mut v: Vec<_> = out_by_prod.into_iter().collect();
    v.sort_by(|a, b| b.1.0.cmp(&a.1.0));
    for (l, (c, e)) in v.iter().take(12) {
        lines.push(format!("S0 {gran}   MULT outside-read cells produced in {l}: {c} cells, {e} edges"));
    }
    // Bodies (ROM) at shape granularity.
    let mut bodies: HashMap<u128, (u64, &'static str)> = HashMap::new();
    for so in &outs {
        if so.n > 0 {
            bodies.entry(so.shape).or_insert((so.n, so.label));
        }
    }
    let rom: u64 = bodies.values().map(|b| b.0).sum();
    let total: u64 = outs.iter().map(|s| s.n).sum();
    let consts_n = instrs.iter().filter(|i| matches!(i, Instr::Const { .. })).count();
    let nseg = outs.iter().filter(|s| s.n > 0).count();
    lines.push(format!(
        "S0 {gran} instrs {} (non-const {total}, const {consts_n}) segments {nseg} bodies(shape) {} ROM(shape) {rom}",
        instrs.len(),
        bodies.len(),
    ));
    // Family share of instructions (innermost-scope attribution).
    let mut share: BTreeMap<&'static str, (u64, u64)> = BTreeMap::new();
    for so in &outs {
        if so.n > 0 {
            let e = share.entry(so.label).or_default();
            e.0 += so.n;
            e.1 += 1;
        }
    }
    let mut v: Vec<_> = share.into_iter().collect();
    v.sort_by(|a, b| b.1.0.cmp(&a.1.0));
    for (l, (n, segsn)) in v.iter().take(40) {
        lines.push(format!(
            "S0 {gran}   SHARE {l}: {n} instrs ({:.2} %), {segsn} segments, {} bodies",
            100.0 * *n as f64 / total as f64,
            bodies.values().filter(|b| b.1 == *l).count()
        ));
    }
    // Schedule: greedy period-1..6 run detection over the segment shape sequence.
    let seq: Vec<u128> = outs.iter().filter(|s| s.n > 0).map(|s| s.shape).collect();
    let idx: Vec<usize> = (0..outs.len()).filter(|&i| outs[i].n > 0).collect();
    let mut i = 0;
    let mut entries = 0u64;
    let mut pages: [u64; N_CHIPS] = [0; N_CHIPS];
    let mut page_terms: u64 = 0;
    let mut ctx_affine: u64 = 0;
    let mut ctx_nonaffine: u64 = 0;
    let mut nonaffine: BTreeMap<String, u64> = BTreeMap::new();
    let mut ctx_by_label: BTreeMap<&'static str, u64> = BTreeMap::new();
    let mut entries_by_label: BTreeMap<&'static str, u64> = BTreeMap::new();
    while i < seq.len() {
        let (mut bp, mut br) = (1usize, 1usize);
        for p in 1..=6usize {
            if i + p > seq.len() {
                break;
            }
            let mut reps = 1;
            while i + (reps + 1) * p <= seq.len()
                && seq[i + reps * p..i + (reps + 1) * p] == seq[i..i + p]
            {
                reps += 1;
            }
            if reps >= 2 && reps * p > br * bp {
                bp = p;
                br = reps;
            }
        }
        entries += 1;
        let pc = (br as u64).count_ones() as u64;
        let mut rows = [0u64; N_CHIPS];
        for j in 0..bp {
            let so = &outs[idx[i + j]];
            for c in 0..N_CHIPS {
                rows[c] += so.rows[c];
            }
            *entries_by_label.entry(so.label).or_default() += 1;
            // Context words: one base per external slot per entry when the slot is affine in
            // the repeat index; one word per repeat otherwise.
            for k in 0..so.ext.len() {
                let affine = br < 2 || {
                    let reps: Vec<&SegOut> =
                        (0..br).map(|r| &outs[idx[i + r * bp + j]]).collect();
                    let a0 = reps[0].ext[k] as i128;
                    let d = reps[1].ext[k] as i128 - a0;
                    (2..br).all(|r| reps[r].ext[k] as i128 - a0 == d * r as i128)
                };
                if affine {
                    ctx_affine += 1;
                    *ctx_by_label.entry(so.label).or_default() += 1;
                } else {
                    ctx_nonaffine += br as u64;
                    *ctx_by_label.entry(so.label).or_default() += br as u64;
                    *nonaffine
                        .entry(format!("{} <- {}", so.label, so.ext_prod_label[k]))
                        .or_default() += br as u64;
                }
            }
        }
        for c in 0..N_CHIPS {
            if rows[c] > 0 {
                pages[c] += pc;
                page_terms += pc * CHIP_COLS[c];
            }
        }
        i += bp * br;
    }
    let tp: u64 = pages.iter().sum();
    lines.push(format!(
        "S0 {gran} schedule_entries {entries} pages_total {tp} page_terms {page_terms} \
         context_words {} (affine bases {ctx_affine}, non-affine per-repeat {ctx_nonaffine}) \
         = outside-read edges after run compression",
        ctx_affine + ctx_nonaffine
    ));
    lines.push(format!(
        "S0 {gran} pages_by_chip {}",
        (0..N_CHIPS)
            .map(|c| format!("{}={}", CHIP_NAMES[c], pages[c]))
            .collect::<Vec<_>>()
            .join(" ")
    ));
    let mut v: Vec<_> = ctx_by_label.into_iter().collect();
    v.sort_by(|a, b| b.1.cmp(&a.1));
    for (k, c) in v.iter().take(12) {
        lines.push(format!(
            "S0 {gran}   ctx {k}: {c} words, {} entry members",
            entries_by_label.get(k).copied().unwrap_or(0)
        ));
    }
    let mut v: Vec<_> = nonaffine.into_iter().collect();
    v.sort_by(|a, b| b.1.cmp(&a.1));
    for (k, c) in v.iter().take(12) {
        lines.push(format!("S0 {gran}   nonaffine {k}: {c}"));
    }
    // Families with the most distinct shapes, plus the counted-steps ones: two members' mix.
    let mut fam: BTreeMap<&'static str, Vec<usize>> = BTreeMap::new();
    {
        let mut seen = HashSet::new();
        for (k, so) in outs.iter().enumerate() {
            if so.n > 0 && seen.insert(so.shape) {
                fam.entry(so.label).or_default().push(k);
            }
        }
    }
    let mut v: Vec<_> = fam.into_iter().collect();
    v.sort_by(|a, b| b.1.len().cmp(&a.1.len()));
    let mix = |so: &SegOut| {
        let rows: Vec<String> = (0..N_CHIPS)
            .filter(|&c| so.rows[c] > 0)
            .map(|c| format!("{}:{}", CHIP_NAMES[c], so.rows[c]))
            .collect();
        format!(
            "n {} ext {} hints {} [{}]",
            so.n,
            so.ext.len(),
            so.hints.len(),
            rows.join(" ")
        )
    };
    for (rank, (l, ks)) in v.iter().enumerate() {
        if rank >= 12 && !l.starts_with("counted") && *l != "emit_counted_steps" {
            continue;
        }
        let sizes: HashSet<u64> = ks.iter().map(|&k| outs[k].n).collect();
        let mut by_n: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
        for &k in ks {
            by_n.entry(outs[k].n).or_default().push(k);
        }
        let pair = by_n
            .values()
            .rev()
            .find(|v| v.len() >= 2)
            .map(|v| (v[0], v[1]))
            .unwrap_or_else(|| {
                let mut it = by_n.values().flatten();
                let a = *it.next().unwrap();
                (a, *it.next().unwrap_or(&a))
            });
        lines.push(format!(
            "S0 {gran} FAMILY {l}: {} shapes, {} distinct sizes; A: {}; B: {}",
            ks.len(),
            sizes.len(),
            mix(&outs[pair.0]),
            mix(&outs[pair.1])
        ));
    }
    // (4) Inclusive chip mix of emit_counted_steps instances (children included).
    {
        let mut stack: Vec<(usize, &'static str)> = Vec::new();
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        for &(pos, label, enter) in marks {
            if enter {
                stack.push((pos, label));
            } else if let Some((p0, l)) = stack.pop()
                && l == "emit_counted_steps"
            {
                ranges.push((p0, pos));
            }
        }
        let mut by_len: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
        for r in &ranges {
            by_len.entry(r.1 - r.0).or_default().push(*r);
        }
        let mut picks: Vec<(usize, usize)> = by_len
            .values()
            .rev()
            .find(|v| v.len() >= 2)
            .map(|v| vec![v[0], v[1]])
            .unwrap_or_default();
        if let Some(v) = by_len.values().next() {
            picks.push(v[0]);
        }
        for (lo, hi) in picks {
            let mut rows = [0u64; N_CHIPS];
            let mut ops: BTreeMap<String, u64> = BTreeMap::new();
            for ins in &instrs[lo..hi] {
                if matches!(ins, Instr::Const { .. }) {
                    continue;
                }
                chip_rows(ins, &mut rows);
                let k = match ins {
                    Instr::ExtAlu { op, .. } => format!("x{op:?}"),
                    Instr::BaseAlu { op, .. } => format!("b{op:?}"),
                    _ => continue,
                };
                *ops.entry(k).or_default() += 1;
            }
            let child: BTreeMap<&'static str, u64> = {
                let mut m = BTreeMap::new();
                for so in segs.iter().filter(|s| s.0 >= lo && s.1 <= hi) {
                    *m.entry(so.2).or_default() += (so.1 - so.0) as u64;
                }
                m
            };
            lines.push(format!(
                "S0 {gran} COUNTED_STEPS instance [{lo}, {hi}) {} instrs: [{}] ops {:?} by scope {:?} ({} instances total)",
                hi - lo,
                (0..N_CHIPS)
                    .filter(|&c| rows[c] > 0)
                    .map(|c| format!("{}:{}", CHIP_NAMES[c], rows[c]))
                    .collect::<Vec<_>>()
                    .join(" "),
                ops,
                child,
                ranges.len()
            ));
        }
    }
    let mut folded: HashMap<u128, (u64, &'static str)> = HashMap::new();
    for so in &outs {
        if so.n > 0 {
            folded.entry(so.folded).or_insert((so.folded_n, so.label));
        }
    }
    lines.push(format!(
        "S0 {gran} FOLDED bodies {} ROM {}",
        folded.len(),
        folded.values().map(|b| b.0).sum::<u64>()
    ));
    let mut by_label: BTreeMap<&'static str, (u64, u64)> = BTreeMap::new();
    for (_, (n, l)) in bodies.iter() {
        let e = by_label.entry(l).or_default();
        e.0 += 1;
        e.1 += n;
    }
    let mut v: Vec<_> = by_label.into_iter().collect();
    v.sort_by(|a, b| b.1.0.cmp(&a.1.0));
    for (l, (c, n)) in v.iter().take(30) {
        lines.push(format!(
            "S0 {gran}   bodies {l}: {c} distinct, ROM {n}, instances {}",
            outs.iter().filter(|s| s.label == *l && s.n > 0).count()
        ));
    }
    (bodies, folded)
}

pub(crate) fn census_of(
    instrs: &[Instr],
    mult: &[u64],
    marks: &[(usize, &'static str, bool)],
) -> Census {
    let n_addr = mult.len() as u64;
    let mut lines = Vec::new();
    let routine = segments(instrs.len(), marks);
    let (bodies, folded) = analyse(instrs, n_addr, mult, &routine, marks, &mut lines);
    Census {
        lines,
        bodies,
        folded,
    }
}

/// Emits the ordinary level-1 closed program of `statement` with the census on.
pub(crate) fn emit_with_marks(
    elf: &[u8],
    statement: &crate::block_whir::OwnedBlockStatement,
) -> Result<(Vec<Instr>, Vec<u64>, Vec<(usize, &'static str, bool)>, usize), String> {
    use crate::block_whir::BlockFormat;
    let format = BlockFormat::DEFAULT;
    let presets = super::whir_block::verifier_presets(format);
    let opts = presets.base_options.clone();
    let t = std::time::Instant::now();
    let plan = super::levels::level_plan_with(
        elf.into(),
        &opts,
        &format,
        statement.view(),
        super::whir_block::PreparedRootsFrom::Commit,
        None,
        false,
    )?;
    eprintln!(
        "S0 plan derived in {:.2}s; groups {}; tables {:?}",
        t.elapsed().as_secs_f64(),
        plan.num_groups(),
        plan.table_names().len()
    );
    let mut b = plan.closed_block_builder();
    hook::ON.with(|o| o.set(true));
    hook::N.with(|n| n.set(0));
    hook::MARKS.with(|m| m.borrow_mut().clear());
    let t = std::time::Instant::now();
    let r = plan.emit_closed_block_parts(&mut b, |_, _| Ok(()));
    hook::ON.with(|o| o.set(false));
    r?;
    let counted = hook::N.with(|n| n.get());
    let marks = hook::MARKS.with(|m| std::mem::take(&mut *m.borrow_mut()));
    eprintln!(
        "S0 emitted {} instrs ({} counted) in {:.2}s, {} marks",
        b.emitted(),
        counted,
        t.elapsed().as_secs_f64(),
        marks.len()
    );
    if counted != b.emitted() || b.instrs().len() != b.emitted() {
        return Err(format!(
            "census count {counted} != emitted {} (held {})",
            b.emitted(),
            b.instrs().len()
        ));
    }
    let groups = plan.num_groups();
    // Run 2: the compiler's pass 1 (the builder's finish, then the multiplicity backfill exactly as
    // `compiler::compile` does it), so every instruction carries its filled multiplicity.
    let t = std::time::Instant::now();
    let source = b.finish();
    let mut instrs = source.instrs;
    let mut counts = source.read_counts;
    if counts.len() as u64 != source.num_addrs {
        return Err(format!("read counts {} != addresses {}", counts.len(), source.num_addrs));
    }
    let mult = counts.clone();
    let mut written = vec![false; counts.len()];
    {
        let mut take = |addr: super::instr::Addr| -> u64 {
            let slot = &mut written[addr.0 as usize];
            assert!(!*slot, "address {} written twice", addr.0);
            *slot = true;
            core::mem::take(&mut counts[addr.0 as usize])
        };
        for ins in &mut instrs {
            super::compiler::backfill(ins, &mut take);
        }
    }
    if counts.iter().any(|&c| c != 0) {
        return Err("read counts not drained: a read of a never-written address".into());
    }
    let muxes = instrs.iter().filter(|i| matches!(i, Instr::Mux { .. })).count();
    eprintln!(
        "S0 finish + multiplicity backfill in {:.2}s; {} addresses; {} one-output muxes",
        t.elapsed().as_secs_f64(),
        mult.len(),
        muxes
    );
    Ok((instrs, mult, marks, groups))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn statement_of(path: &str) -> crate::block_whir::OwnedBlockStatement {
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

    /// `S0_ELF`, `S0_FILES` (comma-separated `name=path` of published files, in time order): per
    /// block census lines, then each later block's new bodies by family against the earlier ones.
    #[test]
    #[ignore = "S0 census: needs S0_ELF and S0_FILES"]
    fn s0_census() {
        let elf = std::fs::read(std::env::var("S0_ELF").expect("S0_ELF")).expect("elf");
        let files = std::env::var("S0_FILES").expect("S0_FILES");
        let mut per: Vec<(String, Census)> = Vec::new();
        for spec in files.split(',') {
            let (name, path) = spec.split_once('=').expect("name=path");
            let st = statement_of(path);
            let (instrs, mult, marks, groups) = emit_with_marks(&elf, &st).expect("emit");
            println!("S0 BLOCK {name} groups {groups} instrs {}", instrs.len());
            let c = census_of(&instrs, &mult, &marks);
            drop((instrs, mult, marks));
            for l in &c.lines {
                println!("S0 BLOCK {name} {l}");
            }
            per.push((name.to_string(), c));
        }
        for folded in [false, true] {
            let tag = if folded { "FOLDED" } else { "RAW" };
            let mut seen: HashMap<u128, (u64, &'static str)> = HashMap::new();
            for (name, c) in &per {
                let set = if folded { &c.folded } else { &c.bodies };
                let mut new_by: BTreeMap<&'static str, (u64, u64)> = BTreeMap::new();
                for (h, v) in set {
                    if !seen.contains_key(h) {
                        let e = new_by.entry(v.1).or_default();
                        e.0 += 1;
                        e.1 += v.0;
                    }
                }
                let n_new: u64 = new_by.values().map(|x| x.0).sum();
                let rom_new: u64 = new_by.values().map(|x| x.1).sum();
                println!(
                    "S0 UNION {tag} {name}: bodies {} new vs earlier {n_new} (ROM {rom_new}); by family {:?}",
                    set.len(),
                    new_by
                );
                for (h, v) in set {
                    seen.entry(*h).or_insert(*v);
                }
            }
            let rom: u64 = seen.values().map(|b| b.0).sum();
            println!("S0 UNION {tag} total bodies {} ROM {rom}", seen.len());
        }
    }
}
