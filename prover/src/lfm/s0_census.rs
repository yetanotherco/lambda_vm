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
    /// Per granularity: shape hash -> (instrs, label).
    pub(crate) bodies: [HashMap<u128, (u64, &'static str)>; 2],
    pub(crate) folded: [HashMap<u128, (u64, &'static str)>; 2],
}

/// `seg_of[i]` = segment index of instruction `i`; segments are `(lo, hi, label, top)`.
fn segments(
    n: usize,
    marks: &[(usize, &'static str, bool)],
    keep: impl Fn(&str) -> bool,
) -> Vec<(usize, usize, &'static str, usize)> {
    // Instance stack; each kept enter opens an instance. Runs of instructions of one innermost
    // instance form a segment. `top` = the index of the enclosing group-level instance.
    let mut stack: Vec<(usize, &'static str)> = Vec::new();
    let mut segs = Vec::new();
    let mut inst = 0usize;
    let mut cur = (0usize, "root");
    let mut at = 0usize;
    let mut top = 0usize;
    let mut tops = 0usize;
    let push = |segs: &mut Vec<_>, lo: usize, hi: usize, l: &'static str, top: usize| {
        if hi > lo {
            segs.push((lo, hi, l, top));
        }
    };
    for &(pos, label, enter) in marks {
        if !keep(label) {
            continue;
        }
        push(&mut segs, at, pos, cur.1, top);
        at = pos;
        if enter {
            if matches!(label, "emit_leaf_front" | "emit_leaf_group" | "emit_leaf_tail") {
                tops += 1;
                top = tops;
            }
            stack.push(cur);
            inst += 1;
            cur = (inst, label);
        } else {
            if matches!(label, "emit_leaf_front" | "emit_leaf_group" | "emit_leaf_tail") {
                top = 0;
            }
            cur = stack.pop().unwrap_or((0, "root"));
        }
    }
    push(&mut segs, at, n, cur.1, top);
    let _ = inst;
    segs
}

fn analyse(
    instrs: &[Instr],
    n_addr: u64,
    segs: &[(usize, usize, &'static str, usize)],
    gran: &str,
    lines: &mut Vec<String>,
) -> (HashMap<u128, (u64, &'static str)>, HashMap<u128, (u64, &'static str)>) {
    // Producer segment and local ordinal of every address; constants by address.
    let mut prod: Vec<u32> = vec![u32::MAX; n_addr as usize];
    let mut local: Vec<u32> = vec![0; n_addr as usize];
    let mut consts: HashMap<u64, [u64; 4]> = HashMap::new();
    let mut w = Vec::new();
    for (si, &(lo, hi, _, _)) in segs.iter().enumerate() {
        let mut k = 0u32;
        for ins in &instrs[lo..hi] {
            w.clear();
            ins.writes_into(&mut w);
            if let Instr::Const { out, value, .. } = ins {
                consts.insert(
                    out.0,
                    core::array::from_fn(|i| {
                        crate::tables::types::GoldilocksField::canonical(value[i].value())
                    }),
                );
                prod[out.0 as usize] = si as u32;
                continue;
            }
            for a in &w {
                prod[a.0 as usize] = si as u32;
                local[a.0 as usize] = k;
                k += 1;
            }
        }
    }
    // Reads from outside the producing segment, per producer cell (fan-out multiplicities).
    let mut outs = Vec::with_capacity(segs.len());
    let mut r = Vec::new();
    let mut fan_cells: u64 = 0;
    let mut fan_seen: HashSet<u64> = HashSet::new();
    for (si, &(lo, hi, label, top)) in segs.iter().enumerate() {
        let mut so = SegOut {
            label,
            top,
            first_write: u64::MAX,
            ..Default::default()
        };
        let mut hs = H2::new();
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
            }
            if let Some(a) = w.first() {
                kloc = local[a.0 as usize] as u64;
            }
            r.clear();
            ins.reads_into(&mut r);
            for a in &r {
                let a = a.0;
                if let Some(v) = consts.get(&a) {
                    91u64.hash(&mut ht);
                    hs.u(2);
                    hs.u(so.lits.len() as u64);
                    so.lits.push(*v);
                } else if prod[a as usize] == si as u32 {
                    hs.u(1);
                    hs.u(local[a as usize] as u64);
                    let d = kloc.saturating_sub(local[a as usize] as u64);
                    (92u64, if d <= 64 { d } else { 1 << 40 }).hash(&mut ht);
                } else {
                    93u64.hash(&mut ht);
                    if fan_seen.insert(a) {
                        fan_cells += 1;
                    }
                    let n = ext_slot.len() as u32;
                    let e = *ext_slot.entry(a).or_insert_with(|| {
                        so.ext.push(a);
                        let p = prod[a as usize];
                        so.ext_prod_label
                            .push(if p == u32::MAX { "none" } else { segs[p as usize].2 });
                        n
                    });
                    hs.u(3);
                    hs.u(e as u64);
                }
            }
            toks.push(ht.finish());
        }
        so.shape = hs.fin();
        let (fh, fnn) = fold(&toks);
        so.folded = fh;
        so.folded_n = fnn;
        let mut hf = H2::new();
        hf.u(so.shape as u64);
        hf.u((so.shape >> 64) as u64);
        for l in &so.lits {
            for x in l {
                hf.u(*x);
            }
        }
        so.full = hf.fin();
        outs.push(so);
    }
    // Bodies (ROM) at shape granularity, literal values as slots; and with literal values.
    let mut bodies: HashMap<u128, (u64, &'static str)> = HashMap::new();
    let mut full: HashSet<u128> = HashSet::new();
    let mut lit_sets: HashMap<u128, Vec<Vec<[u64; 4]>>> = HashMap::new();
    let mut inst_count: HashMap<u128, u64> = HashMap::new();
    for so in &outs {
        if so.n == 0 {
            continue;
        }
        bodies.entry(so.shape).or_insert((so.n, so.label));
        full.insert(so.full);
        *inst_count.entry(so.shape).or_default() += 1;
        let v = lit_sets.entry(so.shape).or_default();
        if v.len() < 64 && !v.iter().any(|x| x == &so.lits) {
            v.push(so.lits.clone());
        }
    }
    let rom: u64 = bodies.values().map(|b| b.0).sum();
    let rom_full: u64 = {
        let mut seen = HashSet::new();
        outs.iter()
            .filter(|s| s.n > 0 && seen.insert(s.full))
            .map(|s| s.n)
            .sum()
    };
    let total: u64 = outs.iter().map(|s| s.n).sum();
    let consts_n = instrs.iter().filter(|i| matches!(i, Instr::Const { .. })).count();
    lines.push(format!(
        "S0 {gran} instrs {} (non-const {total}, const {consts_n}) segments {} bodies(shape) {} \
         ROM(shape) {rom} bodies(+literals) {} ROM(+literals) {rom_full} fanout_cells {fan_cells}",
        instrs.len(),
        outs.iter().filter(|s| s.n > 0).count(),
        bodies.len(),
        full.len(),
    ));
    // Per-instance literals: for each shape, the literal slots whose value differs between its
    // instances; cells = instances x varying slots.
    let mut per_inst_cells: u64 = 0;
    let mut per_inst_by_label: BTreeMap<&'static str, (u64, u64)> = BTreeMap::new();
    for so in &outs {
        if so.n == 0 {
            continue;
        }
        let sets = &lit_sets[&so.shape];
        if sets.len() < 2 {
            continue;
        }
        let first = &sets[0];
        let varying = (0..so.lits.len())
            .filter(|&k| sets.iter().any(|s| s[k] != first[k]))
            .count() as u64;
        per_inst_cells += varying;
        let e = per_inst_by_label.entry(so.label).or_default();
        e.0 += varying;
        e.1 += 1;
    }
    lines.push(format!(
        "S0 {gran} per_instance_literal_cells {per_inst_cells} (shapes with >1 literal vector: {})",
        lit_sets.values().filter(|v| v.len() > 1).count()
    ));
    let mut v: Vec<_> = per_inst_by_label.into_iter().collect();
    v.sort_by(|a, b| b.1.0.cmp(&a.1.0));
    for (l, (c, i)) in v.iter().take(12) {
        lines.push(format!("S0 {gran}   per_inst_lits {l}: cells {c} over {i} instances"));
    }
    // Schedule: greedy period-1..6 run detection over the segment shape sequence.
    let seq: Vec<u128> = outs.iter().filter(|s| s.n > 0).map(|s| s.shape).collect();
    let idx: Vec<usize> = (0..outs.len()).filter(|&i| outs[i].n > 0).collect();
    let mut i = 0;
    let mut entries = 0u64;
    let mut pages: [u64; N_CHIPS] = [0; N_CHIPS];
    let mut page_terms: u64 = 0;
    let mut ctx_words: u64 = 0;
    let mut nonaffine: BTreeMap<String, u64> = BTreeMap::new();
    let mut nonaffine_lit: BTreeMap<&'static str, u64> = BTreeMap::new();
    let mut by_entry_label: BTreeMap<&'static str, u64> = BTreeMap::new();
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
            *by_entry_label.entry(so.label).or_default() += 1;
            // Context words: one base per external slot per entry; literal slots varying within
            // the run are per-repeat (must be affine in the repeat index or carried as data).
            ctx_words += so.ext.len() as u64;
            if br >= 2 {
                let reps: Vec<&SegOut> = (0..br).map(|r| &outs[idx[i + r * bp + j]]).collect();
                for k in 0..so.ext.len() {
                    let a0 = reps[0].ext[k] as i128;
                    let d = reps[1].ext[k] as i128 - a0;
                    if (2..br).any(|r| reps[r].ext[k] as i128 - a0 != d * r as i128) {
                        *nonaffine
                            .entry(format!("{} <- {}", so.label, so.ext_prod_label[k]))
                            .or_default() += br as u64;
                    }
                }
                for k in 0..so.lits.len() {
                    if (1..br).any(|r| reps[r].lits[k] != reps[0].lits[k]) {
                        let f = |r: usize| reps[r].lits[k][0] as i128;
                        let d = f(1) - f(0);
                        if (2..br).any(|r| f(r) - f(0) != d * r as i128) {
                            *nonaffine_lit.entry(so.label).or_default() += br as u64;
                        }
                    }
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
         context_words {ctx_words}"
    ));
    lines.push(format!(
        "S0 {gran} pages_by_chip {}",
        (0..N_CHIPS)
            .map(|c| format!("{}={}", CHIP_NAMES[c], pages[c]))
            .collect::<Vec<_>>()
            .join(" ")
    ));
    let na: u64 = nonaffine.values().sum();
    lines.push(format!("S0 {gran} nonaffine_ext_read_cells {na}"));
    let mut v: Vec<_> = nonaffine.into_iter().collect();
    v.sort_by(|a, b| b.1.cmp(&a.1));
    for (k, c) in v.iter().take(15) {
        lines.push(format!("S0 {gran}   nonaffine {k}: {c}"));
    }
    let nl: u64 = nonaffine_lit.values().sum();
    lines.push(format!("S0 {gran} nonaffine_literal_cells {nl}"));
    let mut v: Vec<_> = nonaffine_lit.into_iter().collect();
    v.sort_by(|a, b| b.1.cmp(&a.1));
    for (k, c) in v.iter().take(10) {
        lines.push(format!("S0 {gran}   nonaffine_lit {k}: {c}"));
    }
    // (c) Families with the most distinct shapes: how many distinct sizes, and two members.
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
    for (l, ks) in v.iter().take(10) {
        let sizes: HashSet<u64> = ks.iter().map(|&k| outs[k].n).collect();
        let mix = |k: usize| {
            let so = &outs[k];
            let rows: Vec<String> = (0..N_CHIPS)
                .filter(|&c| so.rows[c] > 0)
                .map(|c| format!("{}:{}", CHIP_NAMES[c], so.rows[c]))
                .collect();
            format!(
                "n {} lits {} ext {} hints {} [{}]",
                so.n,
                so.lits.len(),
                so.ext.len(),
                so.hints.len(),
                rows.join(" ")
            )
        };
        // Two members of equal size if any, else the two smallest.
        let mut by_n: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
        for &k in ks {
            by_n.entry(outs[k].n).or_default().push(k);
        }
        let pair = by_n
            .values()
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
            mix(pair.0),
            mix(pair.1)
        ));
    }
    let mut folded: HashMap<u128, (u64, &'static str)> = HashMap::new();
    for so in &outs {
        if so.n > 0 {
            folded.entry(so.folded).or_insert((so.folded_n, so.label));
        }
    }
    let mut fl: BTreeMap<&'static str, (u64, u64)> = BTreeMap::new();
    for (_, (n, l)) in folded.iter() {
        let e = fl.entry(l).or_default();
        e.0 += 1;
        e.1 += n;
    }
    lines.push(format!(
        "S0 {gran} FOLDED bodies {} ROM {}",
        folded.len(),
        folded.values().map(|b| b.0).sum::<u64>()
    ));
    let mut v: Vec<_> = fl.into_iter().collect();
    v.sort_by(|a, b| b.1.0.cmp(&a.1.0));
    for (l, (c, n)) in v.iter().take(12) {
        lines.push(format!("S0 {gran}   folded {l}: {c} distinct, ROM {n}"));
    }
    // Bodies by label: count and ROM instructions.
    let mut by_label: BTreeMap<&'static str, (u64, u64)> = BTreeMap::new();
    for (_, (n, l)) in bodies.iter() {
        let e = by_label.entry(l).or_default();
        e.0 += 1;
        e.1 += n;
    }
    let mut v: Vec<_> = by_label.into_iter().collect();
    v.sort_by(|a, b| b.1.1.cmp(&a.1.1));
    for (l, (c, n)) in v.iter().take(25) {
        lines.push(format!(
            "S0 {gran}   bodies {l}: {c} distinct, ROM {n}, instances {}",
            outs.iter().filter(|s| s.label == *l && s.n > 0).count()
        ));
    }
    (bodies, folded)
}

pub(crate) fn census_of(instrs: &[Instr], marks: &[(usize, &'static str, bool)]) -> Census {
    let n_addr = {
        let mut w = Vec::new();
        let mut m = 0u64;
        for i in instrs {
            w.clear();
            i.writes_into(&mut w);
            for a in &w {
                m = m.max(a.0 + 1);
            }
        }
        m
    };
    let mut lines = Vec::new();
    let routine = segments(instrs.len(), marks, |_| true);
    let (b0, f0) = analyse(instrs, n_addr, &routine, "routine", &mut lines);
    let group = segments(instrs.len(), marks, |l| {
        matches!(l, "emit_leaf_front" | "emit_leaf_group" | "emit_leaf_tail")
    });
    let (b1, f1) = analyse(instrs, n_addr, &group, "group", &mut lines);
    Census {
        lines,
        bodies: [b0, b1],
        folded: [f0, f1],
    }
}

/// Emits the ordinary level-1 closed program of `statement` with the census on.
pub(crate) fn emit_with_marks(
    elf: &[u8],
    statement: &crate::block_whir::OwnedBlockStatement,
) -> Result<(Vec<Instr>, Vec<(usize, &'static str, bool)>, usize), String> {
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
    Ok((b.instrs().to_vec(), marks, groups))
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

    /// `S0_ELF`, `S0_FILES` (comma-separated `name=path` of published files): per block census
    /// lines, then the union across blocks.
    #[test]
    #[ignore = "S0 census: needs S0_ELF and S0_FILES"]
    fn s0_census() {
        let elf = std::fs::read(std::env::var("S0_ELF").expect("S0_ELF")).expect("elf");
        let files = std::env::var("S0_FILES").expect("S0_FILES");
        let mut union: [HashMap<u128, (u64, &'static str)>; 2] = Default::default();
        let mut per_block: Vec<(String, [HashSet<u128>; 2])> = Vec::new();
        let mut funion: [HashMap<u128, (u64, &'static str)>; 2] = Default::default();
        let mut fper: Vec<(String, [HashSet<u128>; 2])> = Vec::new();
        for spec in files.split(',') {
            let (name, path) = spec.split_once('=').expect("name=path");
            let st = statement_of(path);
            let (instrs, marks, groups) = emit_with_marks(&elf, &st).expect("emit");
            println!("S0 BLOCK {name} groups {groups} instrs {}", instrs.len());
            let c = census_of(&instrs, &marks);
            for l in &c.lines {
                println!("S0 BLOCK {name} {l}");
            }
            let mut sets: [HashSet<u128>; 2] = Default::default();
            let mut fsets: [HashSet<u128>; 2] = Default::default();
            for g in 0..2 {
                for (h, v) in &c.folded[g] {
                    funion[g].insert(*h, *v);
                    fsets[g].insert(*h);
                }
            }
            fper.push((name.to_string(), fsets));
            for g in 0..2 {
                for (h, v) in &c.bodies[g] {
                    union[g].insert(*h, *v);
                    sets[g].insert(*h);
                }
            }
            per_block.push((name.to_string(), sets));
        }
        for (g, gran) in ["routine", "group"].iter().enumerate() {
            let rom: u64 = funion[g].values().map(|b| b.0).sum();
            println!("S0 UNION FOLDED {gran} bodies {} ROM {rom}", funion[g].len());
            for (i, (name, sets)) in fper.iter().enumerate() {
                let earlier: HashSet<u128> = fper[..i]
                    .iter()
                    .flat_map(|(_, s)| s[g].iter().copied())
                    .collect();
                let others: HashSet<u128> = fper
                    .iter()
                    .filter(|(n, _)| n != name)
                    .flat_map(|(_, s)| s[g].iter().copied())
                    .collect();
                let new_vs_earlier = sets[g].iter().filter(|h| !earlier.contains(h)).count();
                let own = sets[g].iter().filter(|h| !others.contains(h)).count();
                let own_rom: u64 = sets[g]
                    .iter()
                    .filter(|h| !others.contains(h))
                    .map(|h| funion[g][h].0)
                    .sum();
                println!(
                    "S0 UNION FOLDED {gran} {name}: bodies {} new vs earlier blocks {new_vs_earlier}, only here {own} (ROM {own_rom})",
                    sets[g].len()
                );
            }
            let rom: u64 = union[g].values().map(|b| b.0).sum();
            println!(
                "S0 UNION {gran} bodies {} ROM {rom} instrs",
                union[g].len()
            );
            for (name, sets) in &per_block {
                let others: HashSet<u128> = per_block
                    .iter()
                    .filter(|(n, _)| n != name)
                    .flat_map(|(_, s)| s[g].iter().copied())
                    .collect();
                let own = sets[g].iter().filter(|h| !others.contains(h)).count();
                let own_rom: u64 = sets[g]
                    .iter()
                    .filter(|h| !others.contains(h))
                    .map(|h| union[g][h].0)
                    .sum();
                println!(
                    "S0 UNION {gran} {name}: bodies {} of which only in this block {own} (ROM {own_rom})",
                    sets[g].len()
                );
            }
        }
    }
}
