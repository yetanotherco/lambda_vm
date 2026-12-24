//! The piece cut of a design B group (promoted from the fpwexp harness, unchanged): the group
//! emitted after the front with its scope marks (and, live, the builder's itemized piece calls),
//! cut into its leaves as the walk cuts it, each leaf given to its outermost piece span; each
//! word's recipe kind ([`word_kinds`]) and the structural key of a call ([`piece_key`]). Shared
//! by the harnesses, layout v3's stand-in cut provider and the piece release's recording.

use std::collections::HashMap;
use std::time::Instant;

use super::super::super::builder::kc_piece::{PieceLib, PieceRelease};
#[cfg(test)]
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
    /// The harness's measures of the cut.
    #[cfg(test)]
    pub(crate) measures: CutMeasures,
}

/// What the harness reads of a piece cut besides the cut.
#[cfg(test)]
pub(crate) struct CutMeasures {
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

/// Group `g` of program `of` emitted after the front with its scope marks and the chain probes' steps, cut into
/// leaves as the walk cuts it, each leaf given to its outermost piece span. `live`: the spans are
/// the builder's itemized piece calls (each its exact key) and the hint calls; else (the oracle
/// cut, test builds only: it needs the chain probes' steps) every scope instance of a piece label
/// and the query bodies. `marks`: the builder marks layout v3's boundary calls.
pub(crate) fn piece_cut(
    plan: &WhirBlockPlan,
    of: PartsOf,
    table: &'static ShapeTable,
    g: usize,
    labels: &[&str],
    live: bool,
    marks: bool,
) -> Result<PCut, String> {
    use crate::lfm::builder::kc_piece::PieceMode;
    use crate::lfm::whir_block::s2::SHAPES;
    if !live && !cfg!(test) {
        return Err("the oracle piece cut needs the chain probes (test builds only)".into());
    }
    SHAPES.with(|s| s.set(Some(table)));
    let mut b = plan.closed_block_builder();
    let mut at = 0u32;
    let fr = plan.s2_emit_front_of(of, &mut b, &mut at)?;
    let _ = b.seal();
    let first = b.next_addr();
    b.resume_at(first, 0, &[])?;
    #[cfg(test)]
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
    #[cfg(test)]
    let emit_ms = t.elapsed().as_secs_f64() * 1e3;
    #[cfg(test)]
    let n = piece.instrs.len();
    #[cfg(test)]
    let t = Instant::now();
    let leaves = cut(&piece.instrs, &marks)?;
    #[cfg(test)]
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
    #[cfg(test)]
    let mut straddle = 0usize;
    for s in spans {
        match kept.last() {
            Some(k) if s.0 < k.1 =>
            {
                #[cfg(test)]
                if s.1 > k.1 {
                    straddle += 1;
                }
            }
            _ => kept.push(s),
        }
    }
    #[cfg(test)]
    let stats = span_stats(&piece, first, &kept);
    // A leaf goes to the outermost span holding its first instruction; a live call takes only
    // the leaves wholly inside it (a leaf over its edge is glue).
    let mut of = Vec::with_capacity(leaves.len());
    #[cfg(test)]
    let mut partial = 0usize;
    let mut j = 0usize;
    for &(lo, hi, _) in &leaves {
        while j < kept.len() && kept[j].1 <= lo {
            j += 1;
        }
        let inside = j < kept.len() && kept[j].0 <= lo;
        let whole = inside && (!live_key.contains_key(&(kept[j].0, kept[j].1)) || hi <= kept[j].1);
        // A leaf over a live call's edge, from inside it or from before it.
        #[cfg(test)]
        let straddles = live
            && !inside
            && j < kept.len()
            && kept[j].0 < hi
            && live_key.contains_key(&(kept[j].0, kept[j].1));
        #[cfg(test)]
        if (inside && !whole) || straddles {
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
        spans: kept,
        #[cfg(test)]
        measures: CutMeasures {
            partial,
            instrs: n,
            straddle,
            emit_ms,
            cut_ms,
            stats,
        },
    })
}

/// [`CutMeasures::stats`] of the `spans` of `piece`, whose addresses start at `first`.
#[cfg(test)]
fn span_stats(
    piece: &crate::lfm::pieces::SealedPiece,
    first: u64,
    spans: &[(usize, usize, &'static str)],
) -> Vec<[u64; 9]> {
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
    let mut stats = Vec::with_capacity(spans.len());
    for &(lo, hi, _) in spans {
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
    stats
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

/// Per group (plan order) its leaf count and its layout v3 calls; `None`: no cut (every leaf
/// glue).
pub(crate) type RawCuts = Vec<Option<(usize, Vec<super::items::V3Call>)>>;

/// ★ Layout v3's cut of one group, the same function on the prover and the verifier: the
/// group's leaves (`leaves`: instruction ranges, a partition of its `n` instructions in order), its
/// scope marks (the hint spans) and the calls the pinned release's cut library recorded in the
/// same emission ([`PieceRelease::itemizer`]: each outermost call's range and key id, per id its
/// digest and hit). Each leaf goes to the outermost span holding its first instruction (a call
/// takes only the leaves wholly inside it: a leaf over its edge is glue); each run of leaves of
/// one span is a call when the span is a hit (its key's digest), a hint call when it is a hint
/// span and the release holds a hint key (`hint`), else glue. A leaf list that is not a
/// partition, a call out of the group's range, a key id without its hit or a piece call under
/// builder modes other than the release's is refused (fatal).
pub(crate) fn live_cut(
    n: usize,
    leaves: &[(usize, usize)],
    marks: &[(usize, &'static str, bool)],
    lib: &PieceLib,
    hint: Option<[u8; 32]>,
) -> Result<Vec<super::items::V3Call>, String> {
    let mut at = 0usize;
    for &(lo, hi) in leaves {
        if lo != at || hi <= lo {
            return Err(format!(
                "layout v3 cut: leaf {lo}..{hi} after {at}: not a partition"
            ));
        }
        at = hi;
    }
    if at != n {
        return Err(format!(
            "layout v3 cut: the leaves end at {at}, the group at {n}"
        ));
    }
    // A builder under modes other than the release's runs every piece call as its body,
    // unrecorded: the whole group would fall to glue on this side alone. Refused by name.
    if lib.stats.other_modes != 0 {
        return Err(format!(
            "layout v3 cut: {} piece calls ran under builder modes other than the pinned \
             release's {:?}: refused",
            lib.stats.other_modes, lib.modes
        ));
    }
    if lib.pinned.is_none() && lib.ids.len() != lib.key_ids.len() {
        return Err(format!(
            "layout v3 cut: {} key ids, {} hits decided",
            lib.key_ids.len(),
            lib.ids.len()
        ));
    }
    // Spans: the hint scopes, then the calls (a call: its key id).
    let mut spans: Vec<(usize, usize, Option<u32>)> = Vec::new();
    let mut stack: Vec<(usize, &'static str)> = Vec::new();
    for &(pos, l, enter) in marks {
        if enter {
            stack.push((pos, l));
        } else if let Some((s, lab)) = stack.pop()
            && lab == "hint"
            && pos > s
        {
            spans.push((s, pos, None));
        }
    }
    for &(lo, hi, _, id) in &lib.calls {
        if lo > hi || hi > n || id as usize >= lib.ids.len() {
            return Err(format!(
                "layout v3 cut: a call {lo}..{hi} (key id {id}) outside the group's {n} \
                 instructions or its ids"
            ));
        }
        if hi > lo {
            spans.push((lo, hi, Some(id)));
        }
    }
    spans.sort_by_key(|s| (s.0, std::cmp::Reverse(s.1)));
    let mut kept: Vec<(usize, usize, Option<u32>)> = Vec::new();
    for s in spans {
        match kept.last() {
            Some(k) if s.0 < k.1 => {}
            _ => kept.push(s),
        }
    }
    // A leaf goes to the outermost span holding its first instruction; a call takes only the
    // leaves wholly inside it.
    let mut of: Vec<Option<u32>> = Vec::with_capacity(leaves.len());
    let mut j = 0usize;
    for &(lo, hi) in leaves {
        while j < kept.len() && kept[j].1 <= lo {
            j += 1;
        }
        let inside = j < kept.len() && kept[j].0 <= lo;
        let whole = inside && (kept[j].2.is_none() || hi <= kept[j].1);
        of.push(whole.then_some(j as u32));
    }
    let mut out: Vec<super::items::V3Call> = Vec::new();
    let mut k = 0usize;
    while k < of.len() {
        let mut e = k + 1;
        while e < of.len() && of[e] == of[k] {
            e += 1;
        }
        if let Some(si) = of[k] {
            match (kept[si as usize].2, hint) {
                (Some(id), _) => {
                    let (key, hit) = lib.ids[id as usize];
                    if hit {
                        out.push(super::items::V3Call {
                            lo: k,
                            hi: e,
                            key,
                            hint: false,
                        });
                    }
                }
                // Hint calls next to each other are one (the items join them too).
                (None, Some(h)) => match out.last_mut() {
                    Some(p) if p.hint && p.hi == k => p.hi = e,
                    _ => out.push(super::items::V3Call {
                        lo: k,
                        hi: e,
                        key: h,
                        hint: true,
                    }),
                },
                (None, None) => {}
            }
        }
        k = e;
    }
    Ok(out)
}

/// The digest of a layout v3 cut list (per group: none, or its leaf count and each call's
/// leaves, key and hint flag), printed by the prover beside its cuts and by the verifier beside
/// the walk's, so two processes' cuts compare by one word.
pub(crate) fn cuts_digest<'a>(
    raw: impl IntoIterator<Item = &'a Option<(usize, Vec<super::items::V3Call>)>>,
) -> String {
    let mut h = blake3::Hasher::new();
    h.update(b"V3CUTS01");
    for g in raw {
        match g {
            None => {
                h.update(&[0]);
            }
            Some((n, calls)) => {
                h.update(&[1]);
                h.update(&(*n as u64).to_le_bytes());
                h.update(&(calls.len() as u64).to_le_bytes());
                for c in calls {
                    h.update(&(c.lo as u64).to_le_bytes());
                    h.update(&(c.hi as u64).to_le_bytes());
                    h.update(&c.key);
                    h.update(&[c.hint as u8]);
                }
            }
        }
    }
    h.finalize().to_hex()[..16].to_string()
}

/// The prover's layout v3 cuts (made beside level 1's emission): per F / W / P group of the
/// program `of`, emitted on its own builder after the front as the verifier's walk emits it,
/// under the pinned release's cut library, its leaf count and [`live_cut`]; `None` for every
/// other group. Groups on `workers` threads of their own (the census hooks are thread-local). Any
/// group's failure is fatal. Returns the cuts and the stage's wall ms.
pub(crate) fn closed_cuts_v3(
    plan: &WhirBlockPlan,
    of: PartsOf,
    table: &'static ShapeTable,
    rel: &'static PieceRelease,
    workers: usize,
) -> Result<(RawCuts, f64), String> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let t = Instant::now();
    let groups = plan.s2_groups_of(of)?;
    let classes = plan.group_classes_of(&groups);
    let next = AtomicUsize::new(0);
    let out: std::sync::Mutex<Vec<Result<Option<(usize, Vec<super::items::V3Call>)>, String>>> =
        std::sync::Mutex::new((0..groups.len()).map(|_| Ok(None)).collect());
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
                    let r = group_cut_v3(plan, of, table, groups[u], rel).map(Some);
                    out.lock().unwrap()[u] = r;
                }
            });
        }
    });
    let cuts = out
        .into_inner()
        .unwrap()
        .into_iter()
        .collect::<Result<RawCuts, String>>()?;
    Ok((cuts, t.elapsed().as_secs_f64() * 1e3))
}

/// One group's [`closed_cuts_v3`] entry: its leaf count and calls.
fn group_cut_v3(
    plan: &WhirBlockPlan,
    of: PartsOf,
    table: &'static ShapeTable,
    g: usize,
    rel: &'static PieceRelease,
) -> Result<(usize, Vec<super::items::V3Call>), String> {
    use crate::lfm::whir_block::s2::SHAPES;
    SHAPES.with(|s| s.set(Some(table)));
    let run = || -> Result<(usize, Vec<super::items::V3Call>), String> {
        let mut b = plan.closed_block_builder();
        let mut at = 0u32;
        let fr = plan.s2_emit_front_of(of, &mut b, &mut at)?;
        let _ = b.seal();
        let first = b.next_addr();
        b.resume_at(first, 0, &[])?;
        hook::ON.with(|o| o.set(true));
        hook::N.with(|n| n.set(0));
        hook::MARKS.with(|m| m.borrow_mut().clear());
        b.set_pieces(Some(rel.itemizer()));
        let mut at2 = 0u32;
        let r = plan.s2_emit_group(&mut b, &fr, g, &mut at2);
        hook::ON.with(|o| o.set(false));
        let lib = b
            .take_pieces()
            .ok_or("layout v3 cut: the library is gone")?;
        r?;
        let marks = hook::MARKS.with(|m| std::mem::take(&mut *m.borrow_mut()));
        let piece = b.seal();
        let leaves: Vec<(usize, usize)> = cut(&piece.instrs, &marks)?
            .into_iter()
            .map(|(lo, hi, _)| (lo, hi))
            .collect();
        let calls = live_cut(piece.instrs.len(), &leaves, &marks, &lib, rel.hint_key())
            .map_err(|e| format!("group {g}: {e}"))?;
        Ok((leaves.len(), calls))
    };
    let r = run();
    SHAPES.with(|s| s.set(None));
    r
}

/// The cuts against the groups' leaf counts (`leaves[g]`: the walk's, the prover's unit): a cut
/// whose leaf count is not its group's is refused (fatal, never dropped to glue).
pub(crate) fn fit_cuts<'a>(
    raw: &[&'a Option<(usize, Vec<super::items::V3Call>)>],
    leaves: &[usize],
) -> Result<Vec<Option<&'a [super::items::V3Call]>>, String> {
    if raw.len() != leaves.len() {
        return Err(format!(
            "layout v3: {} groups' cuts for {} groups",
            raw.len(),
            leaves.len()
        ));
    }
    raw.iter()
        .zip(leaves)
        .enumerate()
        .map(|(u, (c, &n))| match c {
            Some((m, calls)) if *m == n => Ok(Some(calls.as_slice())),
            Some((m, _)) => Err(format!(
                "layout v3: group {u}'s cut has {m} leaves, the group {n}: refused"
            )),
            None => Ok(None),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::super::items::V3Call;
    use super::{fit_cuts, live_cut};
    use crate::lfm::builder::kc_piece::{PieceLib, PieceMode};

    /// ★ Layout v3's cut from a group's own emission: a hit call takes the leaves wholly inside
    /// it (a leaf over its edge is glue), a miss is glue, a hint span is a hint call, an outer
    /// span owns what it holds; a leaf list that is not a partition, a call out of range or a key
    /// id without its hit is refused, and a cut whose leaf count is not its group's is refused
    /// (never dropped to glue).
    #[test]
    fn the_cut_is_the_runs_of_one_span_and_disagreements_are_fatal() {
        let (hit, miss, h) = ([1u8; 32], [2u8; 32], [9u8; 32]);
        let mut lib = PieceLib::new(PieceMode::Itemize);
        lib.key_ids.insert(vec![1].into_boxed_slice(), 0);
        lib.key_ids.insert(vec![2].into_boxed_slice(), 1);
        lib.ids = vec![(hit, true), (miss, false)];
        // Instructions 0..12; leaves of 2 (0..2, 2..4, .., 10..12) except 4..5, 5..6.
        let leaves = [(0, 2), (2, 4), (4, 5), (5, 6), (6, 8), (8, 10), (10, 12)];
        // A hit over 2..6 (three whole leaves), a miss over 6..8, a hit over 9..12 (leaf 8..10
        // straddles its edge: glue; 10..12 its), a hint span 0..2 holding a nested hit.
        lib.calls = vec![
            (2, 6, "emit_line", 0),
            (6, 8, "emit_line", 1),
            (9, 12, "emit_line", 0),
            (0, 1, "emit_line", 0),
        ];
        let marks = [(0, "hint", true), (2, "hint", false)];
        let call = |lo, hi, key, hint| V3Call { lo, hi, key, hint };
        let want = vec![
            call(0, 1, h, true),
            call(1, 4, hit, false),
            call(6, 7, hit, false),
        ];
        assert_eq!(live_cut(12, &leaves, &marks, &lib, Some(h)), Ok(want));
        // Without a hint key a hint span is glue.
        assert_eq!(live_cut(12, &leaves, &marks, &lib, None).unwrap().len(), 2);
        let refused = |r: Result<Vec<V3Call>, String>, what: &str| {
            let e = r.expect_err("refused");
            assert!(e.contains(what), "{e}");
        };
        refused(
            live_cut(13, &leaves, &marks, &lib, Some(h)),
            "the leaves end",
        );
        let gap = [(0, 2), (3, 12)];
        refused(live_cut(12, &gap, &marks, &lib, Some(h)), "not a partition");
        let mut far = PieceLib::new(PieceMode::Itemize);
        far.key_ids = lib.key_ids.clone();
        far.ids = lib.ids.clone();
        far.calls = vec![(10, 13, "emit_line", 0)];
        refused(live_cut(12, &leaves, &[], &far, None), "outside");
        far.calls.clear();
        far.ids.pop();
        refused(live_cut(12, &leaves, &[], &far, None), "hits decided");
        // The cut against the group's leaves: equal counts pass, another count is refused.
        let raw = Some((7usize, vec![call(1, 4, hit, false)]));
        assert_eq!(
            fit_cuts(&[&raw, &None], &[7, 3]).unwrap(),
            vec![Some(&[call(1, 4, hit, false)][..]), None]
        );
        refused(
            fit_cuts(&[&raw, &None], &[8, 3]).map(|_| Vec::new()),
            "refused",
        );
    }
}
