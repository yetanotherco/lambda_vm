//! The piece cut of a design B group (promoted from the fpwexp harness, unchanged): the group
//! emitted after the front with its scope marks (and, live, the builder's itemized piece calls),
//! cut into its leaves as the walk cuts it, each leaf given to its outermost piece span; each
//! word's recipe kind ([`word_kinds`]) and the structural key of a call ([`piece_key`]). Shared
//! by the harnesses, layout v3's stand-in cut provider and the piece release's recording.

use std::collections::HashMap;
use std::time::Instant;

use super::super::super::instr::Instr;
use super::super::super::whir_block::lean_plan::ShapeTable;
use super::super::super::whir_block::{PartsOf, WhirBlockPlan};
use super::{Flat, GroupRec, Rc, cut, hook};

/// The piece labels (outermost wins; the query body comes from the chain probes).
pub(crate) const PIECE_LABELS: &[&str] = &[
    "hint",
    "emit_shift_claims",
    "emit_shift_weight",
    "emit_sumcheck_round",
    "counted_round",
    "counted_half",
    "counted_rel",
    "counted_pad_sel",
    "emit_table_term_at_with",
    "gamma_value_absorb",
    "xi_factor_absorb",
    "power_step",
    "emit_eq_eval",
    "weight_pair",
    "weight_column",
    "claimed_term",
    "emit_power_coefficients",
    "xi_round",
    "emit_combine",
    "emit_fraction",
    "emit_line",
    "emit_newton_step",
    "emit_verify_opening_at",
    "merkle_walk",
    "emit_fold_coset_lean",
    "emit_joint_block_leaf",
    "emit_block_leaf",
    "wrap_block",
];

/// One group's piece cut: its leaves (instruction range, innermost label), per leaf the
/// outermost piece span holding its first instruction (or none: glue), the spans.
pub(crate) struct PCut {
    pub(crate) leaves: Vec<(usize, usize, &'static str)>,
    pub(crate) of: Vec<Option<u32>>,
    pub(crate) spans: Vec<(usize, usize, &'static str)>,
    /// Per span its live key (the builder's exact lookup key, digested), or none (a scope span).
    pub(crate) keys: Vec<Option<[u8; 32]>>,
    /// Leaves straddling a live call's edge (given to glue).
    pub(crate) partial: usize,
    pub(crate) instrs: usize,
    pub(crate) straddle: usize,
    pub(crate) emit_ms: f64,
    pub(crate) cut_ms: f64,
    /// Per span the builder state a replay must reproduce: instructions, constants, reads of
    /// earlier constants (pool hits or constant ports), constants read after the span, front
    /// reads, other port reads, out-wires (writes read after), selects with an output not read
    /// inside the span (their unread decision lies outside), hints.
    pub(crate) stats: Vec<[u64; 9]>,
}

/// Group `g` emitted after the front with its scope marks and the chain probes' steps, cut into
/// leaves as the walk cuts it, each leaf given to its outermost piece span. `live`: the spans are
/// the builder's itemized piece calls (each its exact key) and the hint calls; else (the oracle
/// cut, test builds only: it needs the chain probes' steps) every scope instance of a piece label
/// and the query bodies. `marks`: the builder marks layout v3's boundary calls.
pub(crate) fn piece_cut(
    plan: &WhirBlockPlan,
    table: &'static ShapeTable,
    g: usize,
    labels: &[&str],
    live: bool,
    marks: bool,
) -> Result<PCut, String> {
    use crate::lfm::builder::kc_piece::{PieceLib, PieceMode};
    use crate::lfm::whir_block::s2::SHAPES;
    if !live && !cfg!(test) {
        return Err("the oracle piece cut needs the chain probes (test builds only)".into());
    }
    SHAPES.with(|s| s.set(Some(table)));
    let mut b = plan.closed_block_builder();
    let mut at = 0u32;
    let fr = plan.s2_emit_front_of(PartsOf::Closed, &mut b, &mut at)?;
    let _ = b.seal();
    let first = b.next_addr();
    b.resume_at(first, 0, &[])?;
    let t = Instant::now();
    hook::ON.with(|o| o.set(true));
    hook::N.with(|n| n.set(0));
    hook::MARKS.with(|m| m.borrow_mut().clear());
    let mut at2 = 0u32;
    if live {
        let mut lib = PieceLib::new(PieceMode::Itemize);
        lib.marks = marks;
        b.set_pieces(Some(Box::new(lib)));
    }
    #[cfg(test)]
    let (r, steps) = crate::lfm::whir_chain::onechain_steps::record(|| {
        plan.s2_emit_group(&mut b, &fr, g, &mut at2)
    });
    #[cfg(not(test))]
    let r = plan.s2_emit_group(&mut b, &fr, g, &mut at2);
    hook::ON.with(|o| o.set(false));
    SHAPES.with(|s| s.set(None));
    r?;
    let lib = b.take_pieces();
    let marks = hook::MARKS.with(|m| std::mem::take(&mut *m.borrow_mut()));
    let piece = b.seal();
    let emit_ms = t.elapsed().as_secs_f64() * 1e3;
    let n = piece.instrs.len();
    let t = Instant::now();
    let leaves = cut(&piece.instrs, &marks)?;
    let cut_ms = t.elapsed().as_secs_f64() * 1e3;
    let mut inst: Vec<(usize, usize, &'static str)> = Vec::new();
    let mut stack: Vec<(usize, &'static str)> = Vec::new();
    for &(pos, l, enter) in &marks {
        if enter {
            stack.push((pos, l));
        } else if let Some((s, lab)) = stack.pop() {
            inst.push((s, pos, lab));
        }
    }
    // Live: the builder's itemized calls (each its exact key) and the hint calls; else every
    // scope instance of a piece label and the query bodies below.
    let mut live_key: HashMap<(usize, usize), [u8; 32]> = HashMap::new();
    let mut spans: Vec<(usize, usize, &'static str)> = if let Some(lib) = &lib {
        let mut words: Vec<&[u64]> = vec![&[]; lib.key_ids.len()];
        for (k, &id) in &lib.key_ids {
            words[id as usize] = k;
        }
        let mut v: Vec<(usize, usize, &'static str)> = inst
            .iter()
            .copied()
            .filter(|s| s.1 > s.0 && s.2 == "hint")
            .collect();
        for &(lo, hi, label, id) in &lib.calls {
            if hi > lo {
                let mut h = blake3::Hasher::new();
                h.update(label.as_bytes());
                for w in words[id as usize] {
                    h.update(&w.to_le_bytes());
                }
                live_key.insert((lo, hi), *h.finalize().as_bytes());
                v.push((lo, hi, label));
            }
        }
        v
    } else {
        inst.iter()
            .copied()
            .filter(|s| s.1 > s.0 && labels.contains(&s.2))
            .collect()
    };
    #[cfg(test)]
    {
        // Query bodies: tree 0's opening of query q to the next query's; the last to the end of the
        // innermost scope holding its start.
        let opens: Vec<(usize, usize, usize)> = steps
            .iter()
            .filter_map(|(s, p)| match s {
                crate::lfm::whir_chain::onechain_steps::Step::Opening {
                    round,
                    query,
                    tree: 0,
                } => Some((*round, *query, *p)),
                _ => None,
            })
            .collect();
        for (i, &(r, q, p)) in opens.iter().enumerate().filter(|_| !live) {
            let end = match opens.get(i + 1) {
                Some(&(r2, q2, p2)) if r2 == r && q2 == q + 1 => p2,
                _ => inst
                    .iter()
                    .filter(|s| s.0 < p && p < s.1)
                    .map(|s| s.1)
                    .min()
                    .unwrap_or(n),
            };
            if end > p {
                spans.push((p, end, "query_body"));
            }
        }
    }
    spans.sort_by_key(|s| (s.0, std::cmp::Reverse(s.1)));
    let mut kept: Vec<(usize, usize, &'static str)> = Vec::new();
    let mut straddle = 0usize;
    for s in spans {
        match kept.last() {
            Some(k) if s.0 < k.1 => {
                if s.1 > k.1 {
                    straddle += 1;
                }
            }
            _ => kept.push(s),
        }
    }
    let end = piece.end_addr;
    let na = end.saturating_sub(first) as usize;
    let mut first_read = vec![u32::MAX; na];
    let mut last_read = vec![0u32; na];
    let mut wpos = vec![u32::MAX; na];
    let mut wconst = vec![false; na];
    let (mut rv, mut wv) = (Vec::new(), Vec::new());
    for (i, ins) in piece.instrs.iter().enumerate() {
        rv.clear();
        ins.reads_into(&mut rv);
        for a in &rv {
            if a.0 >= first && a.0 < end {
                let k = (a.0 - first) as usize;
                if first_read[k] == u32::MAX {
                    first_read[k] = i as u32;
                }
                last_read[k] = i as u32;
            }
        }
        wv.clear();
        ins.writes_into(&mut wv);
        for a in &wv {
            if a.0 >= first && a.0 < end {
                let k = (a.0 - first) as usize;
                wpos[k] = i as u32;
                wconst[k] = matches!(ins, Instr::Const { .. });
            }
        }
    }
    let mut stats = Vec::with_capacity(kept.len());
    for &(lo, hi, _) in &kept {
        let mut st = [0u64; 9];
        let read_after = |k: usize| first_read[k] != u32::MAX && last_read[k] as usize >= hi;
        let unread_in = |k: usize| first_read[k] == u32::MAX || first_read[k] as usize >= hi;
        for ins in &piece.instrs[lo..hi] {
            st[0] += 1;
            rv.clear();
            ins.reads_into(&mut rv);
            for a in &rv {
                if a.0 < first {
                    st[4] += 1;
                } else if a.0 < end {
                    let k = (a.0 - first) as usize;
                    if (wpos[k] as usize) < lo {
                        if wconst[k] {
                            st[2] += 1;
                        } else {
                            st[5] += 1;
                        }
                    }
                }
            }
            wv.clear();
            ins.writes_into(&mut wv);
            let ks: Vec<usize> = wv
                .iter()
                .filter(|a| a.0 >= first && a.0 < end)
                .map(|a| (a.0 - first) as usize)
                .collect();
            match ins {
                Instr::Const { .. } => {
                    st[1] += 1;
                    st[3] += ks.iter().filter(|&&k| read_after(k)).count() as u64;
                }
                Instr::Select { .. } => {
                    st[7] += ks.iter().any(|&k| unread_in(k)) as u64;
                }
                Instr::Hint { .. } => st[8] += 1,
                _ => {}
            }
            st[6] += ks.iter().filter(|&&k| read_after(k)).count() as u64;
        }
        stats.push(st);
    }
    // A leaf goes to the outermost span holding its first instruction; a live call takes only
    // the leaves wholly inside it (a leaf over its edge is glue).
    let mut of = Vec::with_capacity(leaves.len());
    let mut partial = 0usize;
    let mut j = 0usize;
    for &(lo, hi, _) in &leaves {
        while j < kept.len() && kept[j].1 <= lo {
            j += 1;
        }
        let inside = j < kept.len() && kept[j].0 <= lo;
        let whole = inside && (!live_key.contains_key(&(kept[j].0, kept[j].1)) || hi <= kept[j].1);
        // A leaf over a live call's edge, from inside it or from before it.
        let enters_live = live
            && !inside
            && j < kept.len()
            && kept[j].0 < hi
            && live_key.contains_key(&(kept[j].0, kept[j].1));
        if (inside && !whole) || enters_live {
            partial += 1;
        }
        of.push(whole.then_some(j as u32));
    }
    let keys = kept
        .iter()
        .map(|s| live_key.get(&(s.0, s.1)).copied())
        .collect();
    Ok(PCut {
        leaves,
        of,
        keys,
        partial,
        spans: kept,
        instrs: n,
        straddle,
        emit_ms,
        cut_ms,
        stats,
    })
}

/// Per word of a group's leaves its recipe kind: 0 own, 1 B3, 2 B2, 3 outside cell (carried,
/// answer, front), 4 value, 5 literal lane, 6 label-affine value.
pub(crate) fn word_kinds(rec: &GroupRec) -> Vec<u8> {
    let mut k = Vec::new();
    for r in &rec.runs {
        for _ in 0..r.count {
            for x in &r.base {
                k.push(match x {
                    Rc::Own(_) => 0,
                    Rc::B3(_) => 1,
                    Rc::B2(_) => 2,
                    Rc::Carried(_) | Rc::Answer(_) | Rc::FrontEnd(_) => 3,
                    Rc::Val(_) => 4,
                    Rc::Slot(_) => 5,
                    Rc::Aff(..) => 6,
                });
            }
        }
    }
    k
}

/// A piece call's key: its label, its leaves' bodies, every word's structure (own and B3 / B2
/// words relative to the piece's anchors, values by value, literal lanes not at all) and the
/// port pattern (outside reads by first-seen rank, and which distinct ports are adjacent).
pub(crate) fn piece_key(label: &str, fl: &Flat, kinds: &[u8], lo: usize, hi: usize) -> [u8; 32] {
    let mut v: Vec<u8> = Vec::with_capacity(64 + 40 * (hi - lo));
    v.extend_from_slice(b"piece key v1");
    v.extend_from_slice(label.as_bytes());
    v.push(0);
    v.extend_from_slice(&((hi - lo) as u32).to_le_bytes());
    let anchor = (lo..hi)
        .find(|&k| kinds[fl.off[k] as usize] == 0)
        .map(|k| fl.words_of(k)[0])
        .unwrap_or(u64::MAX);
    let w0 = fl.words_of(lo);
    let (b3a, b2a) = (w0[1], w0[2]);
    let mut ports: Vec<u64> = Vec::new();
    let mut rank: HashMap<u64, u32> = HashMap::new();
    for k in lo..hi {
        v.extend_from_slice(&fl.bodies[k].to_le_bytes());
        let o = fl.off[k] as usize;
        for (j, &x) in fl.words_of(k).iter().enumerate() {
            let kd = kinds[o + j];
            let (c, p): (u8, i128) = match kd {
                5 | 6 => (kd, 0),
                4 => (4, x as i128),
                1 => (1, x as i128 - b3a as i128),
                2 => (2, x as i128 - b2a as i128),
                0 if x >= anchor => (0, x as i128 - anchor as i128),
                _ => {
                    let nr = rank.len() as u32;
                    let r = *rank.entry(x).or_insert_with(|| {
                        ports.push(x);
                        nr
                    });
                    (3, r as i128)
                }
            };
            v.push(c);
            v.extend_from_slice(&(p as i64).to_le_bytes());
        }
    }
    for w in ports.windows(2) {
        v.push((w[1] == w[0].wrapping_add(1)) as u8);
    }
    *blake3::hash(&v).as_bytes()
}

/// Layout v3's stand-in piece library (M1a, until the pinned piece release's frozen cuts replace
/// it): the census's live piece keys (`"<hex key> <label> <calls>"` a line, the harness's
/// `KC_PIECE_LIB` form) from the file this names, a release artifact like the key's ROM. Unset:
/// no group has a cut (every leaf glue).
pub(crate) const PIECE_LIB_ENV: &str = "LAMBDA_DESIGNB_PIECE_LIB";

/// The stand-in library: its live piece keys and whether it holds a hint key.
#[derive(Default)]
pub(crate) struct StandinLib {
    pub(crate) keys: std::collections::HashSet<[u8; 32]>,
    pub(crate) hint: Option<[u8; 32]>,
    /// BLAKE3 over the bytes parsed.
    pub(crate) digest: [u8; 32],
}

/// Parses a key list ([`PIECE_LIB_ENV`]'s form); a malformed line is refused.
pub(crate) fn parse_standin_lib(text: &str) -> Result<StandinLib, String> {
    let mut lib = StandinLib {
        digest: *blake3::hash(text.as_bytes()).as_bytes(),
        ..Default::default()
    };
    for (i, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let mut w = line.split(' ');
        let (Some(hex), Some(label)) = (w.next(), w.next()) else {
            return Err(format!(
                "piece library line {}: not '<key> <label> <n>'",
                i + 1
            ));
        };
        if hex.len() != 64 {
            return Err(format!(
                "piece library line {}: a key of {} hex digits",
                i + 1,
                hex.len()
            ));
        }
        let mut key = [0u8; 32];
        for (j, b) in key.iter_mut().enumerate() {
            *b = u8::from_str_radix(&hex[2 * j..2 * j + 2], 16)
                .map_err(|e| format!("piece library line {}: {e}", i + 1))?;
        }
        if label == "hint" {
            lib.hint = Some(key);
        } else {
            lib.keys.insert(key);
        }
    }
    Ok(lib)
}

/// The process's stand-in library ([`PIECE_LIB_ENV`]), read once; `None` when unset.
pub(crate) fn standin_lib() -> Result<Option<&'static StandinLib>, String> {
    static LIB: std::sync::OnceLock<Result<Option<StandinLib>, String>> =
        std::sync::OnceLock::new();
    LIB.get_or_init(|| {
        let Ok(path) = std::env::var(PIECE_LIB_ENV) else {
            return Ok(None);
        };
        let text =
            std::fs::read_to_string(&path).map_err(|e| format!("piece library {path}: {e}"))?;
        let lib = parse_standin_lib(&text)?;
        eprintln!(
            "DB PIECE LIB: {path}: {} piece keys{}, digest {}",
            lib.keys.len(),
            if lib.hint.is_some() {
                " + the hint key"
            } else {
                ""
            },
            lib.digest[..8]
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>()
        );
        Ok(Some(lib))
    })
    .as_ref()
    .map(Option::as_ref)
    .map_err(Clone::clone)
}

/// One group's layout v3 cut from its live piece cut, as the hybrid harness converts it: each
/// run of leaves with one owner span is a piece call when the span is a live call whose exact key
/// the library holds, a hint call when the span is a hint and the library holds the hint key
/// (stand-in: the harness checks each hint's structural key, which needs the walk's recipe kinds;
/// the census holds one hint key), else glue (no call).
pub(crate) fn v3_calls(pc: &PCut, lib: &StandinLib) -> Vec<super::items::V3Call> {
    let mut out = Vec::new();
    let n = pc.of.len();
    let mut k = 0usize;
    while k < n {
        let mut e = k + 1;
        while e < n && pc.of[e] == pc.of[k] {
            e += 1;
        }
        if let Some(si) = pc.of[k] {
            let si = si as usize;
            match (pc.keys[si], lib.hint) {
                (Some(key), _) if lib.keys.contains(&key) => out.push(super::items::V3Call {
                    lo: k,
                    hi: e,
                    key,
                    hint: false,
                }),
                (None, Some(h)) if pc.spans[si].2 == "hint" => out.push(super::items::V3Call {
                    lo: k,
                    hi: e,
                    key: h,
                    hint: true,
                }),
                _ => {}
            }
        }
        k = e;
    }
    out
}

/// The stand-in cut's counts: groups cut, skipped (the cut failed), calls, and the stage's wall ms.
#[derive(Default, Debug)]
pub(crate) struct StandinStats {
    pub(crate) cut: usize,
    pub(crate) skipped: usize,
    pub(crate) calls: usize,
    pub(crate) ms: f64,
}

/// Per group (plan order) its stand-in cut: its leaf count and its v3 calls, or none.
pub(crate) type RawCuts = Vec<Option<(usize, Vec<super::items::V3Call>)>>;

/// ★ Layout v3's stand-in cut provider, shared by the prover and the verifier: per group of the
/// closed program (plan order) its leaf count and v3 cut, for the F / W / P groups (as the hybrid
/// harness) by [`piece_cut`] (live, no boundary marks: today's leaf cut) and [`v3_calls`]; `None`
/// for every other group and for a group whose cut fails. [`fit_cuts`] then keeps a cut only when
/// its leaves are the group's. Groups on `workers` threads of their own (the cut's census hooks
/// are thread-local).
pub(crate) fn standin_cuts(
    plan: &WhirBlockPlan,
    table: &'static ShapeTable,
    lib: &StandinLib,
    workers: usize,
) -> Result<(RawCuts, StandinStats), String> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let t = Instant::now();
    let groups = plan.s2_groups_of(PartsOf::Closed)?;
    let classes = plan.group_classes_of(&groups);
    let next = AtomicUsize::new(0);
    let out: std::sync::Mutex<RawCuts> = std::sync::Mutex::new(vec![None; groups.len()]);
    let skipped = AtomicUsize::new(0);
    std::thread::scope(|sc| {
        for _ in 0..workers.min(groups.len()).max(1) {
            sc.spawn(|| {
                loop {
                    let u = next.fetch_add(1, Ordering::SeqCst);
                    if u >= groups.len() {
                        break;
                    }
                    if !matches!(classes[u], 'F' | 'W' | 'P') {
                        continue;
                    }
                    match piece_cut(plan, table, groups[u], PIECE_LABELS, true, false) {
                        Ok(pc) => {
                            out.lock().unwrap()[u] = Some((pc.leaves.len(), v3_calls(&pc, lib)));
                        }
                        Err(_) => {
                            skipped.fetch_add(1, Ordering::SeqCst);
                        }
                    }
                }
            });
        }
    });
    let cuts = out.into_inner().unwrap();
    let st = StandinStats {
        cut: cuts.iter().filter(|c| c.is_some()).count(),
        skipped: skipped.into_inner(),
        calls: cuts.iter().flatten().map(|c| c.1.len()).sum(),
        ms: t.elapsed().as_secs_f64() * 1e3,
    };
    Ok((cuts, st))
}

/// The cuts whose leaves are the groups' (`leaves[g]`: the walk's, the prover's unit); every other
/// group glue. Returns them and how many cuts were dropped.
pub(crate) fn fit_cuts(
    raw: &RawCuts,
    leaves: &[usize],
) -> Result<(Vec<Option<Vec<super::items::V3Call>>>, usize), String> {
    if raw.len() != leaves.len() {
        return Err(format!(
            "layout v3: {} groups' cuts for {} groups",
            raw.len(),
            leaves.len()
        ));
    }
    let mut dropped = 0usize;
    let cuts = raw
        .iter()
        .zip(leaves)
        .map(|(c, &n)| match c {
            Some((m, calls)) if *m == n => Some(calls.clone()),
            Some(_) => {
                dropped += 1;
                None
            }
            None => None,
        })
        .collect();
    Ok((cuts, dropped))
}
