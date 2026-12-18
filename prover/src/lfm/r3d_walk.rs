//! Round 3d piece 1: the walk census (test only, box CPU).
//!
//! Per block: (1) today's level-1 emission with the census scopes on, cut into leaves (the
//! innermost scopes and the gaps between them, as `designb_host::schedule_of` cuts it); per leaf
//! its label, its instructions and its *handles* (distinct outside addresses it reads: not
//! written inside it, not a release constant, not address 0) and *runs* (handles merged when one
//! is one past a handle already read). (2) The same emission with a stripped builder: every push,
//! read count and read-count slot is a counter bump, the emitter's walk, host computation and
//! the plan unchanged; timed per part (front, each group, tail). (3) The stripped emission again
//! with every scope timed: time inside innermost scopes (what a summary call skips) and the
//! exclusive time per label (the walk's hotspots); `Shapes::build`'s time. (4) A stand-in summary
//! call per leaf (key the handles' adjacency, look the body up, advance four counters, write the
//! words) timed on one thread.
//!
//! Projection: summary walk = time outside innermost scopes + calls x (stand-in call cost), per
//! part; 1 thread = the sum, 12 threads = front + groups placed longest first on 12 + tail.

#![allow(
    dead_code,
    clippy::needless_range_loop,
    clippy::type_complexity,
    clippy::too_many_arguments
)]

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::time::Instant;

use super::builder::census_hook as hook;
use super::instr::{Addr, Instr};
use super::whir_block::WhirBlockPlan;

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

fn plan_of(
    elf: &[u8],
    st: &crate::block_whir::OwnedBlockStatement,
) -> Result<(WhirBlockPlan, f64), String> {
    let format = crate::block_whir::BlockFormat::DEFAULT;
    let presets = super::whir_block::verifier_presets(format);
    let opts = presets.base_options.clone();
    let t = Instant::now();
    let plan = super::levels::level_plan_with(
        elf.into(),
        &opts,
        &format,
        st.view(),
        super::whir_block::PreparedRootsFrom::Commit,
        None,
        false,
    )?;
    Ok((plan, t.elapsed().as_secs_f64()))
}

/// One leaf of the cut.
struct Leaf {
    lo: usize,
    hi: usize,
    label: &'static str,
    gap: bool,
    part: usize,
    handles: u32,
    runs: u32,
    h0: usize,
    h1: usize,
}

#[derive(Default, Clone)]
struct LabelAgg {
    leaves: u64,
    instrs: u64,
    handles: u64,
    handles_max: u64,
    runs: u64,
    runs_max: u64,
    kc_leaves: u64,
    other_leaves: u64,
}

struct Full {
    leaves: Vec<Leaf>,
    /// Outside handle addresses of every leaf, flat (`Leaf::h0..h1`).
    handle_addrs: Vec<u64>,
    /// Instruction index at each part's end.
    part_end: Vec<usize>,
    n_instrs: usize,
    emit_s: f64,
    inner_instrs: u64,
}

/// (1) the full emission and its leaves.
fn full(plan: &WhirBlockPlan) -> Result<Full, String> {
    let mut b = plan.closed_block_builder();
    if !b.uniform_literals() {
        return Err("today's leaf without the uniform literals".into());
    }
    hook::ON.with(|o| o.set(true));
    hook::N.with(|n| n.set(0));
    hook::MARKS.with(|m| m.borrow_mut().clear());
    let mut part_end = Vec::new();
    let t = Instant::now();
    let r = plan.emit_closed_block_parts(&mut b, |b, _| {
        part_end.push(b.emitted());
        Ok(())
    });
    let emit_s = t.elapsed().as_secs_f64();
    hook::ON.with(|o| o.set(false));
    r?;
    let marks = hook::MARKS.with(|m| std::mem::take(&mut *m.borrow_mut()));
    let instrs: &[Instr] = b.instrs();
    if instrs.len() != b.emitted() {
        return Err("a sealed builder".into());
    }
    let release_pos = marks
        .iter()
        .find(|m| m.1 == "release_end")
        .map(|m| m.0)
        .ok_or("no release mark")?;
    let mut n_addr = 0u64;
    let mut tmp = Vec::new();
    for ins in instrs {
        tmp.clear();
        ins.writes_into(&mut tmp);
        for a in &tmp {
            n_addr = n_addr.max(a.0 + 1);
        }
    }
    let mut absolute = vec![false; n_addr as usize + 1];
    for ins in &instrs[..release_pos] {
        if let Instr::Const { out, .. } = ins {
            absolute[out.0 as usize] = true;
        }
    }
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
    for &(pos, label, enter) in &marks {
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
    // Leaves in order: (lo, hi, label, gap): the innermost scopes and the gaps between scopes.
    let mut cut: Vec<(usize, usize, &'static str, bool)> = Vec::new();
    // (node, next kid, where the node's own instructions resume).
    let mut st: Vec<(usize, usize, usize)> = vec![(0, 0, nodes[0].lo)];
    while let Some(top) = st.len().checked_sub(1) {
        let (id, i, at) = st[top];
        let n = &nodes[id];
        if n.kids.is_empty() {
            if n.hi > n.lo {
                cut.push((n.lo, n.hi, n.label, false));
            }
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
                cut.push((at, kn.lo, n.label, true));
            }
            st[top].2 = kn.hi;
            st.push((k, 0, kn.lo));
        } else {
            if n.hi > at {
                cut.push((at, n.hi, n.label, true));
            }
            st.pop();
        }
    }
    debug_assert!(cut.windows(2).all(|w| w[0].1 <= w[1].0));
    let covered: usize = cut.iter().map(|c| c.1 - c.0).sum();
    if covered != instrs.len() {
        return Err(format!(
            "the cut covers {covered} of {} instructions",
            instrs.len()
        ));
    }
    let inner_instrs: u64 = cut
        .iter()
        .filter(|c| !c.3)
        .map(|c| (c.1 - c.0) as u64)
        .sum();
    // Handles per leaf.
    let mut leaves = Vec::with_capacity(cut.len());
    let mut handle_addrs = Vec::new();
    let mut wr: Vec<u64> = Vec::new();
    let mut seen: HashMap<u64, ()> = HashMap::new();
    let mut rd = Vec::new();
    for &(lo, hi, label, gap) in &cut {
        wr.clear();
        for ins in &instrs[lo..hi] {
            tmp.clear();
            ins.writes_into(&mut tmp);
            wr.extend(tmp.iter().map(|a| a.0));
        }
        wr.sort_unstable();
        wr.dedup();
        seen.clear();
        let h0 = handle_addrs.len();
        let mut runs = 0u32;
        for ins in &instrs[lo..hi] {
            rd.clear();
            ins.reads_into(&mut rd);
            for &Addr(a) in &rd {
                if a == 0
                    || absolute.get(a as usize).copied().unwrap_or(false)
                    || wr.binary_search(&a).is_ok()
                    || seen.contains_key(&a)
                {
                    continue;
                }
                if !a.checked_sub(1).is_some_and(|p| seen.contains_key(&p)) {
                    runs += 1;
                }
                seen.insert(a, ());
                handle_addrs.push(a);
            }
        }
        let part = part_end.partition_point(|&e| e <= lo);
        leaves.push(Leaf {
            lo,
            hi,
            label,
            gap,
            part,
            handles: (handle_addrs.len() - h0) as u32,
            runs,
            h0,
            h1: handle_addrs.len(),
        });
    }
    Ok(Full {
        leaves,
        handle_addrs,
        part_end,
        n_instrs: instrs.len(),
        emit_s,
        inner_instrs,
    })
}

/// (2)/(3) a stripped emission: per part seconds, `Shapes::build` seconds, stripped pushes, and
/// (timed) per part innermost seconds and the per-label times.
struct Stripped {
    part_s: Vec<f64>,
    part_inner_s: Vec<f64>,
    part_shapes_s: Vec<f64>,
    shapes_s: f64,
    shapes_n: u64,
    pushes: usize,
    total_s: f64,
    labels: HashMap<&'static str, hook::walk::LabelTime>,
}

fn stripped(plan: &WhirBlockPlan, timed: bool) -> Result<Stripped, String> {
    let mut b = plan.closed_block_builder();
    hook::STRIPPED.with(|n| n.set(0));
    hook::SHAPES_NS.with(|n| n.set(0));
    hook::SHAPES_N.with(|n| n.set(0));
    let _ = hook::walk::take();
    hook::STRIP.with(|s| s.set(true));
    hook::TIMED.with(|s| s.set(timed));
    let mut part_s = Vec::new();
    let mut part_inner_s = Vec::new();
    let mut part_shapes_s = Vec::new();
    let t = Instant::now();
    let mut tp = Instant::now();
    let mut inner_prev = 0u64;
    let mut shapes_prev = 0u64;
    let r = plan.emit_closed_block_parts(&mut b, |_, _| {
        part_s.push(tp.elapsed().as_secs_f64());
        let inner = hook::walk::STATE.with(|s| s.borrow().inner_ns);
        part_inner_s.push((inner - inner_prev) as f64 * 1e-9);
        inner_prev = inner;
        let sh = hook::SHAPES_NS.with(|n| n.get());
        part_shapes_s.push((sh - shapes_prev) as f64 * 1e-9);
        shapes_prev = sh;
        tp = Instant::now();
        Ok(())
    });
    let total_s = t.elapsed().as_secs_f64();
    hook::STRIP.with(|s| s.set(false));
    hook::TIMED.with(|s| s.set(false));
    r?;
    drop(b);
    let st = hook::walk::take();
    Ok(Stripped {
        part_s,
        part_inner_s,
        part_shapes_s,
        shapes_s: hook::SHAPES_NS.with(|n| n.get()) as f64 * 1e-9,
        shapes_n: hook::SHAPES_N.with(|n| n.get()),
        pushes: hook::STRIPPED.with(|n| n.get()),
        total_s,
        labels: st.labels,
    })
}

/// (4) a stand-in summary call per leaf: key = (label, instructions, adjacency of the handles),
/// one lookup in a table of the block's distinct keys, four counters advanced by the body's
/// stored sizes, one entry with a word per run. Returns ns per call (one thread, best of 3).
fn call_cost(f: &Full) -> (f64, usize) {
    let key_of = |l: &Leaf| {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (l.label.as_ptr() as usize).hash(&mut h);
        (l.hi - l.lo).hash(&mut h);
        let hs = &f.handle_addrs[l.h0..l.h1];
        let mut prev = u64::MAX;
        for &a in hs {
            (a == prev.wrapping_add(1)).hash(&mut h);
            prev = a;
        }
        h.finish()
    };
    let mut rom: HashMap<u64, (u32, [u32; 4])> = HashMap::new();
    for l in &f.leaves {
        let k = key_of(l);
        let n = rom.len() as u32;
        rom.entry(k)
            .or_insert((n, [(l.hi - l.lo) as u32, l.handles, 1, 1]));
    }
    let mut best = f64::MAX;
    for _ in 0..3 {
        let mut words: Vec<u64> = Vec::with_capacity(f.handle_addrs.len() + 4 * f.leaves.len());
        let mut entries: Vec<(u32, u64, u32)> = Vec::with_capacity(f.leaves.len());
        let mut ctr = [0u64; 4];
        let t = Instant::now();
        for l in &f.leaves {
            let k = key_of(l);
            let (id, sz) = rom[&k];
            let base = ctr[0];
            for c in 0..4 {
                ctr[c] += sz[c] as u64;
            }
            let w0 = words.len() as u32;
            let hs = &f.handle_addrs[l.h0..l.h1];
            let mut prev = u64::MAX;
            for &a in hs {
                if a != prev.wrapping_add(1) {
                    words.push(a);
                }
                prev = a;
            }
            entries.push((id, base, w0));
        }
        let ns = t.elapsed().as_nanos() as f64 / f.leaves.len().max(1) as f64;
        std::hint::black_box((&words, &entries, ctr));
        best = best.min(ns);
    }
    (best, rom.len())
}

/// Makespan of `jobs` placed longest first on `w` workers.
fn lpt(jobs: &[f64], w: usize) -> f64 {
    let mut j = jobs.to_vec();
    j.sort_by(|a, b| b.partial_cmp(a).unwrap());
    let mut bins = vec![0.0f64; w];
    for x in j {
        let i = (0..w)
            .min_by(|&a, &b| bins[a].partial_cmp(&bins[b]).unwrap())
            .unwrap();
        bins[i] += x;
    }
    bins.into_iter().fold(0.0, f64::max)
}

/// front + groups on `w` + tail.
fn wall(part: &[f64], w: usize) -> f64 {
    let n = part.len();
    part[0] + lpt(&part[1..n - 1], w) + part[n - 1]
}

fn pct(v: &mut [f64], q: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() as f64 - 1.0) * q).round() as usize]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `R3D_JOBS`: lines `block<TAB>elf<TAB>proof`. Blocks run one after another.
    #[test]
    #[ignore = "walk census: needs R3D_JOBS; box CPU only"]
    fn r3d_walk_census() {
        let jobs = std::fs::read_to_string(std::env::var("R3D_JOBS").expect("R3D_JOBS")).unwrap();
        let jobs: Vec<(u64, String, String)> = jobs
            .lines()
            .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
            .map(|l| {
                let f: Vec<&str> = l.split('\t').collect();
                (f[0].parse().unwrap(), f[1].to_string(), f[2].to_string())
            })
            .collect();
        let reps: usize = std::env::var("R3D_REPS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(3);
        let mut elfs: HashMap<String, Vec<u8>> = HashMap::new();
        let mut all_labels: HashMap<(&'static str, bool), LabelAgg> = HashMap::new();
        let mut all_excl: HashMap<&'static str, (u64, f64)> = HashMap::new();
        let mut sums: Vec<[f64; 16]> = Vec::new();
        for (block, elf, proof) in &jobs {
            let elf = elfs
                .entry(elf.clone())
                .or_insert_with(|| std::fs::read(elf).expect("elf"))
                .clone();
            let st = statement_of(std::path::Path::new(proof));
            let (plan, plan_s) = plan_of(&elf, &st).expect("plan");
            let classes = plan.leaf_classes_for_test();
            let f = full(&plan).expect("full emission");
            let n_parts = f.part_end.len();
            assert_eq!(n_parts, classes.len() + 2, "{block}: parts");
            let class_of = |p: usize| -> char {
                if p == 0 {
                    'f'
                } else if p == n_parts - 1 {
                    't'
                } else {
                    classes[p - 1]
                }
            };
            // Per label.
            let mut labels: HashMap<(&'static str, bool), LabelAgg> = HashMap::new();
            let mut calls_part = vec![0u64; n_parts];
            let mut hs: Vec<f64> = Vec::with_capacity(f.leaves.len());
            let mut rs: Vec<f64> = Vec::with_capacity(f.leaves.len());
            let (mut kc_leaves, mut kc_instrs, mut o_instrs) = (0u64, 0u64, 0u64);
            for l in &f.leaves {
                let kc = matches!(class_of(l.part), 'K' | 'C');
                let a = labels.entry((l.label, l.gap)).or_default();
                a.leaves += 1;
                a.instrs += (l.hi - l.lo) as u64;
                a.handles += l.handles as u64;
                a.handles_max = a.handles_max.max(l.handles as u64);
                a.runs += l.runs as u64;
                a.runs_max = a.runs_max.max(l.runs as u64);
                if kc {
                    a.kc_leaves += 1;
                    kc_leaves += 1;
                    kc_instrs += (l.hi - l.lo) as u64;
                } else {
                    a.other_leaves += 1;
                    o_instrs += (l.hi - l.lo) as u64;
                }
                calls_part[l.part] += 1;
                hs.push(l.handles as f64);
                rs.push(l.runs as f64);
            }
            for (k, v) in &labels {
                let a = all_labels.entry(*k).or_default();
                a.leaves += v.leaves;
                a.instrs += v.instrs;
                a.handles += v.handles;
                a.handles_max = a.handles_max.max(v.handles_max);
                a.runs += v.runs;
                a.runs_max = a.runs_max.max(v.runs_max);
                a.kc_leaves += v.kc_leaves;
                a.other_leaves += v.other_leaves;
            }
            let (call_ns, keys) = call_cost(&f);
            // Stripped, clean, best of `reps` by total.
            let mut clean: Option<Stripped> = None;
            for _ in 0..reps {
                let s = stripped(&plan, false).expect("stripped");
                assert_eq!(s.pushes, f.n_instrs, "{block}: stripped pushes");
                if clean.as_ref().is_none_or(|c| s.total_s < c.total_s) {
                    clean = Some(s);
                }
            }
            let clean = clean.unwrap();
            let timed = stripped(&plan, true).expect("timed");
            // Per part projections.
            let inner: Vec<f64> = timed.part_inner_s.clone();
            let out_hi: Vec<f64> = (0..n_parts)
                .map(|p| (timed.part_s[p] - inner[p]).max(0.0))
                .collect();
            let out_lo: Vec<f64> = (0..n_parts)
                .map(|p| (clean.part_s[p] - inner[p]).max(0.0))
                .collect();
            let walk_hi: Vec<f64> = (0..n_parts)
                .map(|p| out_hi[p] + calls_part[p] as f64 * call_ns * 1e-9)
                .collect();
            let walk_lo: Vec<f64> = (0..n_parts)
                .map(|p| out_lo[p] + calls_part[p] as f64 * call_ns * 1e-9)
                .collect();
            let strip1 = clean.total_s;
            let strip12 = wall(&clean.part_s, 12);
            let w1_hi: f64 = walk_hi.iter().sum();
            let w1_lo: f64 = walk_lo.iter().sum();
            let w12_hi = wall(&walk_hi, 12);
            let w12_lo = wall(&walk_lo, 12);
            let inner_s: f64 = inner.iter().sum();
            // Without `Shapes::build` (a per-kind table), and with K and C one macro call each.
            let walk_ns: Vec<f64> = (0..n_parts)
                .map(|p| (walk_hi[p] - timed.part_shapes_s[p]).max(0.0))
                .collect();
            let walk_kc: Vec<f64> = (0..n_parts)
                .map(|p| {
                    if matches!(class_of(p), 'K' | 'C') {
                        0.0
                    } else {
                        walk_ns[p]
                    }
                })
                .collect();
            let wns1: f64 = walk_ns.iter().sum();
            let wns12 = wall(&walk_ns, 12);
            let wkc1: f64 = walk_kc.iter().sum();
            let wkc12 = wall(&walk_kc, 12);
            let max_part = clean.part_s.iter().cloned().fold(0.0, f64::max);
            // K/C vs other: stripped seconds and walk.
            let (mut kc_s, mut o_s, mut kc_w, mut o_w) = (0.0, 0.0, 0.0, 0.0);
            let mut parts_desc = Vec::new();
            for p in 0..n_parts {
                let c = class_of(p);
                if matches!(c, 'K' | 'C') {
                    kc_s += clean.part_s[p];
                    kc_w += walk_hi[p];
                } else {
                    o_s += clean.part_s[p];
                    o_w += walk_hi[p];
                }
                parts_desc.push(format!(
                    "{c}:{:.1}/{:.1}/{}/{:.2}/{:.2}/{:.2}",
                    clean.part_s[p] * 1e3,
                    walk_hi[p] * 1e3,
                    calls_part[p],
                    timed.part_shapes_s[p] * 1e3,
                    walk_lo[p] * 1e3,
                    inner[p] * 1e3
                ));
            }
            let pct_h = pct(&mut hs.clone(), 0.5);
            let p90_h = pct(&mut hs.clone(), 0.9);
            let max_h = pct(&mut hs, 1.0);
            let p50_r = pct(&mut rs.clone(), 0.5);
            let p90_r = pct(&mut rs.clone(), 0.9);
            let max_r = pct(&mut rs, 1.0);
            println!(
                "R3D BLOCK {block} | plan {plan_s:.3}s | instrs {} (inner scopes {:.1} %) | leaves {} (K/C {kc_leaves}, \
                 other {}) | instrs K/C {kc_instrs} other {o_instrs} | handles/call p50 {pct_h} p90 {p90_h} max {max_h} | \
                 runs/call p50 {p50_r} p90 {p90_r} max {max_r} | full emit {:.3}s | STRIPPED 1thr {:.3}s 12thr {:.4}s \
                 (K/C {:.3}s other {:.3}s) | Shapes::build {:.3}s ({} calls) | timed strip {:.3}s, inner {:.3}s | \
                 call stand-in {call_ns:.1} ns ({keys} keys) | WALK 1thr {:.4}-{:.4}s 12thr {:.4}-{:.4}s (K/C {:.4}s \
                 other {:.4}s)",
                f.n_instrs,
                100.0 * f.inner_instrs as f64 / f.n_instrs as f64,
                f.leaves.len(),
                f.leaves.len() as u64 - kc_leaves,
                f.emit_s,
                strip1,
                strip12,
                kc_s,
                o_s,
                clean.shapes_s,
                clean.shapes_n,
                timed.total_s,
                inner_s,
                w1_lo,
                w1_hi,
                w12_lo,
                w12_hi,
                kc_w,
                o_w,
            );
            println!(
                "R3D WALK2 {block} | no Shapes::build: 1thr {:.4}s 12thr {:.4}s | + K/C as macros: 1thr {:.4}s \
                 12thr {:.4}s | largest stripped part {:.4}s",
                wns1, wns12, wkc1, wkc12, max_part
            );
            // The leaves with the most handles and the most instructions.
            let mut by_h: Vec<&Leaf> = f.leaves.iter().collect();
            by_h.sort_by(|a, b| b.handles.cmp(&a.handles));
            println!(
                "R3D BIG-HANDLES {block} (label[gap] class instrs handles runs) {}",
                by_h.iter()
                    .take(8)
                    .map(|l| format!(
                        "{}{} {} {} {} {}",
                        l.label,
                        if l.gap { "[gap]" } else { "" },
                        class_of(l.part),
                        l.hi - l.lo,
                        l.handles,
                        l.runs
                    ))
                    .collect::<Vec<_>>()
                    .join(" ; ")
            );
            let mut li: Vec<_> = labels.iter().collect();
            li.sort_by(|a, b| b.1.instrs.cmp(&a.1.instrs));
            println!(
                "R3D INSTR-TOP {block} (label[gap] instrs share leaves) {}",
                li.iter()
                    .take(15)
                    .map(|((l, g), a)| format!(
                        "{l}{} {} {:.1}% {}",
                        if *g { "[gap]" } else { "" },
                        a.instrs,
                        100.0 * a.instrs as f64 / f.n_instrs as f64,
                        a.leaves
                    ))
                    .collect::<Vec<_>>()
                    .join(" ; ")
            );
            println!(
                "R3D PARTS {block} (class:stripped ms/walk-hi ms/calls/Shapes::build ms/walk-lo ms/inner ms) {}",
                parts_desc.join(" ")
            );
            let mut lv: Vec<_> = labels.iter().collect();
            lv.sort_by(|a, b| b.1.leaves.cmp(&a.1.leaves));
            println!(
                "R3D LABELS {block} (label[gap] leaves K/C/other instrs handles-mean/max runs-mean/max) {}",
                lv.iter()
                    .take(25)
                    .map(|((l, g), a)| format!(
                        "{l}{} {} {}/{} {} {:.1}/{} {:.1}/{}",
                        if *g { "[gap]" } else { "" },
                        a.leaves,
                        a.kc_leaves,
                        a.other_leaves,
                        a.instrs,
                        a.handles as f64 / a.leaves as f64,
                        a.handles_max,
                        a.runs as f64 / a.leaves as f64,
                        a.runs_max
                    ))
                    .collect::<Vec<_>>()
                    .join(" ; ")
            );
            let mut ex: Vec<_> = timed.labels.iter().collect();
            ex.sort_by(|a, b| b.1.excl_ns.cmp(&a.1.excl_ns));
            println!(
                "R3D HOT {block} (label exclusive ms, entries, innermost ms) {}",
                ex.iter()
                    .take(15)
                    .map(|(l, t)| format!(
                        "{l} {:.1} {} {:.1}",
                        t.excl_ns as f64 * 1e-6,
                        t.n,
                        t.inner_ns as f64 * 1e-6
                    ))
                    .collect::<Vec<_>>()
                    .join(" ; ")
            );
            for (l, t) in &timed.labels {
                let e = all_excl.entry(*l).or_default();
                e.0 += t.n;
                e.1 += t.excl_ns as f64 * 1e-9;
            }
            sums.push([
                plan_s,
                strip1,
                strip12,
                w1_lo,
                w1_hi,
                w12_lo,
                w12_hi,
                clean.shapes_s,
                f.leaves.len() as f64,
                call_ns,
                f.emit_s,
                inner_s,
                wns1,
                wns12,
                wkc1,
                wkc12,
            ]);
        }
        let col = |i: usize| -> Vec<f64> { sums.iter().map(|s| s[i]).collect() };
        let line = |name: &str, i: usize, scale: f64| {
            let mut v = col(i);
            format!(
                "{name} p50 {:.2} max {:.2} min {:.2}",
                pct(&mut v.clone(), 0.5) * scale,
                pct(&mut v.clone(), 1.0) * scale,
                pct(&mut v, 0.0) * scale
            )
        };
        println!(
            "R3D SUMMARY blocks {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {}",
            sums.len(),
            line("plan s", 0, 1.0),
            line("full emit s", 10, 1.0),
            line("STRIPPED 1thr thread-s", 1, 1.0),
            line("STRIPPED 12thr ms", 2, 1e3),
            line("inner-scope s", 11, 1.0),
            line("Shapes::build s", 7, 1.0),
            line("leaves", 8, 1.0),
            line("call ns", 9, 1.0),
            line("WALK 1thr ms (lo)", 3, 1e3),
            line("WALK 1thr ms (hi)", 4, 1e3),
            line("WALK 12thr ms (lo)", 5, 1e3),
            line("WALK 12thr ms (hi)", 6, 1e3),
            line("WALK no-Shapes 1thr ms", 12, 1e3),
            line("WALK no-Shapes 12thr ms", 13, 1e3),
            line("WALK no-Shapes + K/C macros 1thr ms", 14, 1e3),
            line("WALK no-Shapes + K/C macros 12thr ms", 15, 1e3),
        );
        let mut lv: Vec<_> = all_labels.iter().collect();
        lv.sort_by(|a, b| b.1.leaves.cmp(&a.1.leaves));
        for ((l, g), a) in lv.iter().take(40) {
            println!(
                "R3D LABEL-ALL {l}{} leaves {} (K/C {} other {}) instrs {} handles mean {:.2} max {} runs mean {:.2} max {}",
                if *g { "[gap]" } else { "" },
                a.leaves,
                a.kc_leaves,
                a.other_leaves,
                a.instrs,
                a.handles as f64 / a.leaves as f64,
                a.handles_max,
                a.runs as f64 / a.leaves as f64,
                a.runs_max
            );
        }
        let mut ex: Vec<_> = all_excl.iter().collect();
        ex.sort_by(|a, b| b.1.1.partial_cmp(&a.1.1).unwrap());
        for (l, (n, s)) in ex.iter().take(25) {
            println!("R3D HOT-ALL {l} exclusive {s:.3}s over all blocks, entries {n}");
        }
    }
}
