//! Design B's verifier for level 1: the digested instruction columns at the proof's own points,
//! from the release key's ROM of bodies and a per-block schedule, with no level-1 program
//! compiled, laid out or built.
//!
//! * The key ([`ReleaseKey`]): every level-1 body (a column template: per chip, each cell a
//!   constant or a word plus an offset) by its template id. Read once per process from the file
//!   [`KEY_ENV`] names. A leaf whose template the key does not hold is refused by name.
//! * The schedule ([`level1_schedule`]): per leaf of level 1, its template id and its words
//!   (write base, B3L base, B2L base, outside words, value slots). ONE function, so the walk
//!   (`sched2`) replaces the stand-in in one line; the stand-in today emits the program and cuts
//!   it with the prover's own leaf cut ([`super::leaf_cut`]).
//! * The layout is the prover's: the same affine runs ([`super::affine_runs`]) and pages
//!   ([`super::layout`]) as [`super::order_fast_full`], B3L in emission order
//!   ([`super::B3L_PAGED`]).
//! * The values: each paged chip table's columns at its point as page sums
//!   ([`super::eval_chip`] on the pages inside the table, cut where a page straddles two
//!   tables); the B3L chip's tables from its rows in emission order, made from the bodies; the
//!   fixed tables as the pieces fold makes them ([`super::super::pieces::fixed_sums`]).

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use rayon::prelude::*;

use super::super::pieces::{LevelFrame, fixed_sums};
use super::super::wlfm::{ProgramRows, TableRows, TableSource, WlfmArtifacts};
use super::{Body, Entry, NONE, NUM_CHIPS, Page, compiler};
use crate::tables::types::{FE, FEE};

/// The environment variable that names the release key's level-1 ROM file (`DBROM002`).
pub(crate) const KEY_ENV: &str = "LAMBDA_DESIGNB_KEY";

/// The release key's level-1 part: every body by its template id.
pub(crate) struct ReleaseKey {
    pub(crate) rom: HashMap<u128, Arc<Body>>,
    /// Each body's address facts ([`Facts`]), for the schedule's memory premises.
    pub(crate) facts: HashMap<u128, Facts>,
    /// BLAKE3 of the file as read (a report; the release digest check is the key's, G6).
    pub(crate) file_digest: [u8; 32],
    pub(crate) path: String,
}

/// The key [`KEY_ENV`] names, read once per process; `None` when the variable is unset.
pub(crate) fn release_key() -> Result<Option<&'static ReleaseKey>, String> {
    static KEY: OnceLock<Result<Option<ReleaseKey>, String>> = OnceLock::new();
    KEY.get_or_init(|| match std::env::var(KEY_ENV) {
        Ok(path) => {
            let t = std::time::Instant::now();
            let bytes = std::fs::read(&path)
                .map_err(|e| format!("the design B release key {path}: {e}"))?;
            let rom =
                parse_rom(&bytes).map_err(|e| format!("the design B release key {path}: {e}"))?;
            let facts = rom.par_iter().map(|(h, b)| (*h, Facts::of(b))).collect();
            eprintln!(
                "DBV KEY: the release key read in {:.0} ms ({} bodies; ids, order and digest \
                 checked; made once a process)",
                t.elapsed().as_secs_f64() * 1e3,
                rom.len()
            );
            Ok(Some(ReleaseKey {
                rom,
                facts,
                file_digest: *blake3::hash(&bytes).as_bytes(),
                path,
            }))
        }
        Err(_) => Ok(None),
    })
    .as_ref()
    .map(Option::as_ref)
    .map_err(Clone::clone)
}

/// A ROM file as the release build writes it (`DBROM002`, little endian): its ROM digest (32
/// bytes), the body count, then per body its template id (u128), label, instruction count, word
/// count, first value word, and per chip its rows, width and cells (a canonical u64 constant and
/// a u32 word each). Refuses a truncated or overlong file, a repeated id, a chip whose cells are
/// not rows times width, a cell whose word is past the body's words, a body stored under an id
/// that is not its template's ([`super::body_id`]), bodies out of positional order and a digest
/// that differs from the one recomputed ([`super::rom_digest_of`]).
pub(crate) fn parse_rom(d: &[u8]) -> Result<HashMap<u128, Arc<Body>>, String> {
    let mut at = 0usize;
    let mut take = |n: usize| -> Result<&[u8], String> {
        let s = d
            .get(at..at + n)
            .ok_or_else(|| format!("truncated at byte {at}"))?;
        at += n;
        Ok(s)
    };
    if take(8)? != b"DBROM002" {
        return Err("not a DBROM002 file".into());
    }
    let want: [u8; 32] = take(32)?.try_into().expect("32 bytes");
    let u32_ = |s: &[u8]| u32::from_le_bytes(s.try_into().expect("4 bytes"));
    let u64_ = |s: &[u8]| u64::from_le_bytes(s.try_into().expect("8 bytes"));
    let n = u64_(take(8)?) as usize;
    let mut rom = HashMap::with_capacity(n.min(1 << 20));
    let mut order = Vec::with_capacity(n.min(1 << 20));
    for b in 0..n {
        let h = u128::from_le_bytes(take(16)?.try_into().expect("16 bytes"));
        let ll = u32_(take(4)?) as usize;
        let label: &'static str = Box::leak(
            String::from_utf8_lossy(take(ll)?)
                .into_owned()
                .into_boxed_str(),
        );
        let n_instrs = u32_(take(4)?);
        let n_words = u32_(take(4)?);
        let val0 = u32_(take(4)?);
        let mut rows = [0u32; NUM_CHIPS];
        let mut width = [0usize; NUM_CHIPS];
        let mut cst: [Vec<FE>; NUM_CHIPS] = Default::default();
        let mut word: [Vec<u32>; NUM_CHIPS] = Default::default();
        for c in 0..NUM_CHIPS {
            rows[c] = u32_(take(4)?);
            width[c] = u32_(take(4)?) as usize;
            let k = u64_(take(8)?) as usize;
            if k != rows[c] as usize * width[c] {
                return Err(format!(
                    "body {b} ({h:032x}) chip {c}: {k} cells for {} rows of {}",
                    rows[c], width[c]
                ));
            }
            let cells = take(k * 12)?;
            cst[c].reserve(k);
            word[c].reserve(k);
            for cell in cells.chunks_exact(12) {
                let w = u32_(&cell[8..]);
                if w != NONE && w >= n_words {
                    return Err(format!(
                        "body {b} ({h:032x}) chip {c}: a cell of word {w} of {n_words}"
                    ));
                }
                cst[c].push(FE::from(u64_(&cell[..8])));
                word[c].push(w);
            }
        }
        let body = Body {
            rows,
            width,
            cst,
            word,
            n_words,
            val0,
            n_instrs,
            label,
        };
        if super::body_id(&body) != h {
            return Err(format!(
                "body {b} is stored under {h:032x}, which is not its template's id"
            ));
        }
        if rom.insert(h, Arc::new(body)).is_some() {
            return Err(format!("template id {h:032x} twice"));
        }
        order.push(h);
    }
    if at != d.len() {
        return Err(format!("{} bytes past the last body", d.len() - at));
    }
    let (digest, positional) = super::rom_digest_of(rom.iter().map(|(h, b)| (*h, &**b)));
    if positional != order {
        return Err("the bodies are not in positional order".into());
    }
    if digest != want {
        return Err("the ROM digest differs from its header".into());
    }
    Ok(rom)
}

/// What the memory premises read of a body: the extent of its own writes and of each outside
/// run it reads. A body's own cells are its writes' addresses ([`super::relocate`]: an address is
/// relocated to the write base only if the leaf writes it), so they lie in
/// `[base, base + span)`; outside word `k`'s cells read `[word, word + ext_len[k])`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Facts {
    pub(crate) span: u64,
    pub(crate) ext_len: Vec<u64>,
}

impl Facts {
    pub(crate) fn of(b: &Body) -> Self {
        let ext = (b.val0.saturating_sub(super::W_EXT0)) as usize;
        let mut f = Facts {
            span: 0,
            ext_len: vec![0; ext],
        };
        for c in 0..NUM_CHIPS {
            for (cst, &w) in b.cst[c].iter().zip(&b.word[c]) {
                if w == super::W_LOCAL {
                    f.span = f.span.max(super::canon(cst) + 1);
                } else if w != NONE && w >= super::W_EXT0 && w < b.val0 {
                    let k = (w - super::W_EXT0) as usize;
                    f.ext_len[k] = f.ext_len[k].max(super::canon(cst) + 1);
                }
            }
        }
        f
    }
}

/// ★ The memory argument's premises on the schedule (Fable G3, the schedule's half; the bodies'
/// half is checked when the ROM is built): with send counts as witness at every level, a cell
/// two rows send, or a send at the sink, lets a prover pick the value a read receives.
/// * the sink: no leaf writes address 0 (every writing leaf's base is at least 1);
/// * one writer per address: the leaves' write extents, in program order, tile upwards without
///   overlap (each starts at or past the previous one's end);
/// * reads have writers: every outside run a leaf reads lies inside the extents of the leaves
///   before it (so never at the sink, never past what is written, never in a gap).
pub(crate) fn check_premises(key: &ReleaseKey, sched: &LeafSchedule) -> Result<(), String> {
    use super::W_LOCAL;
    let w0 = super::W_EXT0 as usize;
    // The written extents so far, in address order: (start, end) merged where they touch.
    let mut written: Vec<(u64, u64)> = Vec::new();
    let mut end = 0u64;
    // A run of one template repeats its id: the previous leaf's facts are reused then.
    let mut last: Option<(u128, &Facts)> = None;
    for (i, h) in sched.ids.iter().enumerate() {
        let words = sched.words(i);
        let f = match last {
            Some((lh, f)) if lh == *h => f,
            _ => {
                let f = key.facts.get(h).ok_or_else(|| {
                    format!("design B verify: leaf {i}'s template {h:032x} has no facts")
                })?;
                last = Some((*h, f));
                f
            }
        };
        if words.len() < w0 + f.ext_len.len() {
            return Err(format!("design B verify: leaf {i} has too few words"));
        }
        for (k, &len) in f.ext_len.iter().enumerate() {
            if len == 0 {
                continue;
            }
            let (lo, hi) = (words[w0 + k], words[w0 + k].checked_add(len));
            let covered = hi.is_some_and(|hi| {
                let j = written.partition_point(|x| x.0 <= lo);
                j > 0 && written[j - 1].1 >= hi
            });
            if lo == 0 || !covered {
                return Err(format!(
                    "design B verify: leaf {i} reads addresses {lo}..+{len}, which no leaf \
                     before it writes (refused: a read needs its one writer)"
                ));
            }
        }
        if f.span == 0 {
            continue;
        }
        let base = words[W_LOCAL as usize];
        if base == 0 {
            return Err(format!(
                "design B verify: leaf {i} writes the sink (address 0): refused"
            ));
        }
        if base < end {
            return Err(format!(
                "design B verify: leaf {i} writes from {base}, inside the {end} addresses the \
                 leaves before it wrote (refused: one writer an address)"
            ));
        }
        let hi = base
            .checked_add(f.span)
            .ok_or_else(|| format!("design B verify: leaf {i}'s writes overflow"))?;
        match written.last_mut() {
            Some(last) if last.1 == base => last.1 = hi,
            _ => written.push((base, hi)),
        }
        end = hi;
    }
    Ok(())
}

/// Level 1's schedule: per leaf, in program order, its template id (the ROM key) and its words.
pub(crate) struct LeafSchedule {
    pub(crate) ids: Vec<u128>,
    /// Leaf `i`'s words are `words[off[i]..off[i + 1]]`.
    pub(crate) words: Vec<u64>,
    pub(crate) off: Vec<u32>,
}

impl LeafSchedule {
    pub(crate) fn words(&self, i: usize) -> &[u64] {
        &self.words[self.off[i] as usize..self.off[i + 1] as usize]
    }

    /// Level 1's rows by chip: every leaf's body's (the key's), summed. Design B's level-1 shape
    /// is built from these (`levels::keyed_shape`), the schedule being the verifier's own
    /// derivation of the program; a leaf whose template the key lacks is refused by name. Each
    /// run of one template is looked up once.
    pub(crate) fn totals(&self, key: &ReleaseKey) -> Result<[usize; NUM_CHIPS], String> {
        const CHUNK: usize = 1 << 16;
        let part = |(k, ids): (usize, &[u128])| -> Result<[usize; NUM_CHIPS], String> {
            let mut totals = [0usize; NUM_CHIPS];
            let mut i = 0;
            while i < ids.len() {
                let h = ids[i];
                let run = ids[i..].iter().take_while(|&&x| x == h).count();
                let body = key.rom.get(&h).ok_or_else(|| {
                    format!(
                        "design B verify: level 1 leaf {} has template {h:032x}, which the \
                         release key {} does not hold: refused",
                        k * CHUNK + i,
                        key.path
                    )
                })?;
                for (total, &rows) in totals.iter_mut().zip(&body.rows) {
                    *total = (rows as usize)
                        .checked_mul(run)
                        .and_then(|r| total.checked_add(r))
                        .ok_or("design B verify: level 1's rows overflow")?;
                }
                i += run;
            }
            Ok(totals)
        };
        let parts: Vec<Result<[usize; NUM_CHIPS], String>> =
            self.ids.par_chunks(CHUNK).enumerate().map(part).collect();
        let mut totals = [0usize; NUM_CHIPS];
        for p in parts {
            for (total, n) in totals.iter_mut().zip(p?) {
                *total = total
                    .checked_add(n)
                    .ok_or("design B verify: level 1's rows overflow")?;
            }
        }
        Ok(totals)
    }

    /// One leaf a `(template id, words)`, in program order.
    pub(crate) fn of(per: Vec<(u128, Vec<u64>)>) -> Self {
        let mut s = LeafSchedule {
            ids: Vec::with_capacity(per.len()),
            words: Vec::new(),
            off: vec![0],
        };
        for (h, w) in per {
            s.ids.push(h);
            s.words.extend_from_slice(&w);
            s.off.push(s.words.len() as u32);
        }
        s
    }
}

/// ★ THE schedule source of the verifier: program `of` of `plan` (the closed block, or a
/// two-card range leaf) by the walk ([`walk_schedule`]: under `canon-tiers`, where the walk is
/// built), else by the stand-in (the program emitted and cut by the prover's own leaf cut, each
/// leaf's template derived). A template the key lacks is refused by name either way.
pub(crate) fn level1_schedule(
    plan: &super::super::whir_block::WhirBlockPlan,
    of: super::super::whir_block::PartsOf,
    key: &ReleaseKey,
) -> Result<LeafSchedule, String> {
    #[cfg(feature = "canon-tiers")]
    {
        walk_schedule(plan, of, key)
    }
    #[cfg(not(feature = "canon-tiers"))]
    {
        use super::super::whir_block::PartsOf;
        match of {
            PartsOf::Closed => standin_schedule(plan, key),
            PartsOf::Leaf(leaf) => {
                let (instrs, num_addrs, marks) =
                    super::super::cluster_levels::range_leaf_source(plan, leaf)?;
                schedule_of_instrs(instrs, num_addrs, &marks, key)
            }
        }
    }
}

/// The walk's state in a verifier, made once a process from the key: the key's bodies as its
/// ROM, no memo (every group is emitted on a builder of its own and cut into its leaves; nothing
/// is learned), the release shape table of the plan's ELF.
#[cfg(feature = "canon-tiers")]
struct WalkState {
    rom: super::Rom,
    dmap: super::sched2::DMap,
    memo: super::sched2::Memo,
    mask: [Vec<bool>; NUM_CHIPS],
    scratch: std::sync::Mutex<Vec<(Vec<super::Instr>, Vec<u64>)>>,
    release: std::collections::HashSet<u128>,
}

/// [`level1_schedule`] by the walk ([`super::sched2::schedule_plan`]).
#[cfg(feature = "canon-tiers")]
fn walk_schedule(
    plan: &super::super::whir_block::WhirBlockPlan,
    of: super::super::whir_block::PartsOf,
    key: &ReleaseKey,
) -> Result<LeafSchedule, String> {
    use super::sched2;
    static STATE: OnceLock<Result<WalkState, String>> = OnceLock::new();
    let t_state = std::time::Instant::now();
    let state = STATE
        .get_or_init(|| {
            Ok(WalkState {
                rom: std::sync::Mutex::new(
                    key.rom
                        .iter()
                        .map(|(h, b)| (*h, Some(Arc::clone(b))))
                        .collect(),
                ),
                dmap: Default::default(),
                memo: Default::default(),
                mask: super::mult_mask(),
                scratch: Default::default(),
                release: key.rom.keys().copied().collect(),
            })
        })
        .as_ref()
        .map_err(Clone::clone)?;
    // The release shape table of the plan's ELF, the plan's own (kept a process, by ELF).
    let table = super::super::whir_block::lean_plan::release_table(plan.elf_bytes())?;
    let ctx = sched2::Ctx {
        rom: &state.rom,
        dmap: &state.dmap,
        memo: &state.memo,
        mask: &state.mask,
        table,
        scratch: &state.scratch,
        learn: false,
        lean: false,
        disk: sched2::Disk::None,
    };
    let state_ms = t_state.elapsed().as_secs_f64() * 1e3;
    let mut st = sched2::Stats::default();
    let workers = rayon::current_num_threads();
    let t_walk = std::time::Instant::now();
    // No page layout from the walk: the evaluation lays out its own pages (`level1_values`).
    let ws = sched2::schedule_plan(&ctx, plan, of, &state.release, workers, false, &mut st)?;
    let walk_ms = t_walk.elapsed().as_secs_f64() * 1e3;
    // The walk's split (wall ms: front, groups, tail, expand, then the flat schedule and the page
    // layout; CPU ms summed over the group threads: emission of the groups, their post-processing).
    let pp = st.post_parts;
    // Per group (wall ms on its thread): the largest three and the sum (the critical path is at
    // least the largest; the sum over the threads the ideal).
    let mut gm: Vec<(f64, usize, char)> =
        st.group_ms.iter().map(|&(g, c, ms)| (ms, g, c)).collect();
    gm.sort_by(|a, b| b.0.total_cmp(&a.0));
    eprintln!(
        "DBV WALK GROUPS: {} groups, sum {:.0} ms on {workers} threads (ideal {:.0} ms), largest {}",
        gm.len(),
        gm.iter().map(|g| g.0).sum::<f64>(),
        gm.iter().map(|g| g.0).sum::<f64>() / workers.max(1) as f64,
        gm.iter()
            .take(4)
            .map(|g| format!("{:.0} ms (group {} {})", g.0, g.1, g.2))
            .collect::<Vec<_>>()
            .join(", ")
    );
    eprintln!(
        "DBV WALK: state {state_ms:.0} ms (made once a process) | walk {walk_ms:.0} ms = front \
         {:.0} + groups {:.0} + tail {:.0} + expand {:.0} + flat {:.0} + layout {:.0} | {} groups \
         emitted (no memo), {} leaves, {} instrs, {} new shapes | CPU ms: emit {:.0} post {:.0} \
         (selects {:.0} cut {:.0} prefix {:.0} bodies {:.0} recipes {:.0})",
        st.front_ms,
        st.groups_ms,
        st.tail_ms,
        st.expand_ms,
        st.flat_ms,
        st.layout_ms,
        st.groups,
        st.leaves_emitted,
        st.instrs_emitted,
        st.new_digests,
        st.emit_ms,
        st.post_ms,
        pp[0],
        pp[1],
        pp[2],
        pp[3],
        pp[4]
    );
    if let Some(h) = ws.missing.first() {
        return Err(format!(
            "design B verify: level 1 has {} templates the release key {} does not hold \
             (first {h:032x}): refused",
            ws.missing.len(),
            key.path
        ));
    }
    Ok(LeafSchedule {
        ids: ws.seg_body,
        words: ws.words,
        off: ws.word_off,
    })
}

#[cfg_attr(feature = "canon-tiers", allow(dead_code))]
fn standin_schedule(
    plan: &super::super::whir_block::WhirBlockPlan,
    key: &ReleaseKey,
) -> Result<LeafSchedule, String> {
    let (instrs, num_addrs, marks) = plan.closed_block_source_marked()?;
    schedule_of_instrs(instrs, num_addrs, &marks, key)
}

/// The stand-in's second half, also a two-card range leaf's: `instrs` (with their census marks)
/// cut by the prover's leaf cut, each leaf's template derived and looked up in the key.
#[cfg_attr(feature = "canon-tiers", allow(dead_code))]
pub(crate) fn schedule_of_instrs(
    instrs: Vec<super::Instr>,
    num_addrs: u64,
    marks: &[(usize, &'static str, bool)],
    key: &ReleaseKey,
) -> Result<LeafSchedule, String> {
    let (leaves, absolute) = super::leaf_cut(&instrs, marks, num_addrs)?;
    let mask = super::mult_mask();
    let mut per: Vec<(u128, Vec<u64>)> = leaves
        .par_iter()
        .with_min_len(64)
        .map(|&(lo, hi)| {
            let (h, words, _) = super::derive(&instrs[lo..hi], 0, 0, &absolute, &mask, "leaf");
            (h, words)
        })
        .collect();
    // Each leaf's B3L / B2L row bases: the rows the leaves before it hold, by the key's bodies.
    let (mut b3, mut b2) = (0u64, 0u64);
    for (i, (h, words)) in per.iter_mut().enumerate() {
        let body = key.rom.get(h).ok_or_else(|| {
            let (lo, hi) = leaves[i];
            format!(
                "design B verify: level 1 leaf {i} (instructions {lo}..{hi}: {}) has template \
                 {h:032x}, which the release key {} does not hold: refused",
                super::kinds(&instrs[lo..hi]),
                key.path
            )
        })?;
        words[1] = b3;
        words[2] = b2;
        b3 += u64::from(body.rows[compiler::chip::B3L]);
        b2 += u64::from(body.rows[compiler::chip::B2L]);
    }
    std::thread::spawn(move || drop((instrs, leaves, absolute)));
    Ok(LeafSchedule::of(per))
}

/// Places `p` (chip coordinates) in the tables `tabs` (`(from, padded)` in row order), cut in
/// halves until each part lies inside one table at an offset its size divides.
fn place(p: Page, tabs: &[(u64, u64)], out: &mut [Vec<Page>]) -> Result<(), String> {
    let size = 1u64 << (p.k + p.d);
    let i = tabs.partition_point(|t| t.0 <= p.offset);
    if i == 0 {
        return Err(format!(
            "a page at row {} before the chip's tables",
            p.offset
        ));
    }
    let (from, padded) = tabs[i - 1];
    let local = p.offset - from;
    if p.offset + size <= from + padded && local.is_multiple_of(size) {
        out[i - 1].push(Page { offset: local, ..p });
        return Ok(());
    }
    if size == 1 {
        return Err(format!("row {} lies past the chip's tables", p.offset));
    }
    let half = size / 2;
    let (a, b) = if p.k > 0 {
        (
            Page { k: p.k - 1, ..p },
            Page {
                k: p.k - 1,
                q0: p.q0 + (1 << (p.k - 1)),
                offset: p.offset + half,
                ..p
            },
        )
    } else {
        (
            Page { d: p.d - 1, ..p },
            Page {
                d: p.d - 1,
                start: p.start + (1 << (p.d - 1)),
                offset: p.offset + half,
                ..p
            },
        )
    };
    place(a, tabs, out)?;
    place(b, tabs, out)
}

/// Seconds of each stage of [`level1_values`] (a report).
#[derive(Default, Debug, Clone, Copy)]
pub(crate) struct Stamps {
    /// The per-leaf checks (body, words, chip totals); `runs` includes them.
    pub(crate) checks: f64,
    pub(crate) runs: f64,
    pub(crate) layout: f64,
    pub(crate) paged: f64,
    pub(crate) b3l: f64,
    pub(crate) fixed: f64,
}

/// [`level1_values`]'s per-leaf checks on the leaves `first..first + ids.len()`: each leaf's body
/// (a run of one template repeats its id, so the previous leaf's body is reused then: one map
/// lookup a change of template), its words against its template, and the chips' row totals.
fn check_leaves<'k>(
    key: &'k ReleaseKey,
    sched: &LeafSchedule,
    first: usize,
    ids: &[u128],
) -> Result<(Vec<&'k Body>, [usize; NUM_CHIPS]), String> {
    let mut out: Vec<&Body> = Vec::with_capacity(ids.len());
    let mut totals = [0usize; NUM_CHIPS];
    let mut last: Option<(u128, &Body)> = None;
    for (j, h) in ids.iter().enumerate() {
        let i = first + j;
        let body = match last {
            Some((lh, b)) if lh == *h => b,
            _ => {
                let b: &Body = key.rom.get(h).ok_or_else(|| {
                    format!(
                        "design B verify: level 1 leaf {i} has template {h:032x}, which the \
                         release key {} does not hold: refused",
                        key.path
                    )
                })?;
                last = Some((*h, b));
                b
            }
        };
        if sched.words(i).len() != body.n_words as usize {
            return Err(format!(
                "design B verify: level 1 leaf {i} has {} words; its template {h:032x} has {}",
                sched.words(i).len(),
                body.n_words
            ));
        }
        for c in 0..NUM_CHIPS {
            totals[c] += body.rows[c] as usize;
        }
        out.push(body);
    }
    Ok((out, totals))
}

/// ★ Level 1's digested values from the key and `sched`: for each table of `tables` (the
/// level's tables with instruction columns, `(table, height, count)` in table order), its
/// columns at its point (`points`, in the same order). `a` and `rows` are the level's shape
/// (the count pass's); `b3_lean` the builder's lean select pass. Multiplicity columns are zero
/// (the bodies leave them out; the digest drops them under witness multiplicities).
#[allow(clippy::too_many_arguments)]
pub(crate) fn level1_values(
    key: &ReleaseKey,
    sched: &LeafSchedule,
    a: &WlfmArtifacts,
    rows: &ProgramRows,
    b3_lean: bool,
    tables: &[(usize, u8, usize)],
    points: &[Vec<FEE>],
) -> Result<(Vec<Vec<FEE>>, Stamps), String> {
    use compiler::chip;
    let mut stamps = Stamps::default();
    let t = std::time::Instant::now();
    let n = sched.ids.len();
    if sched.off.len() != n + 1 || sched.off.last().map(|&o| o as usize) != Some(sched.words.len())
    {
        return Err("the schedule's words are not one a leaf".into());
    }
    // Every leaf's body, its words against its template, and the chips' totals against the shape:
    // in parallel chunks; a run of one template repeats its id, so the previous leaf's body is
    // reused then (one map lookup a change of template).
    const CHUNK: usize = 1 << 14;
    let parts: Vec<(Vec<&Body>, [usize; NUM_CHIPS])> = sched
        .ids
        .par_chunks(CHUNK)
        .enumerate()
        .map(|(ci, ids)| check_leaves(key, sched, ci * CHUNK, ids))
        .collect::<Result<_, String>>()?;
    let mut bodies: Vec<&Body> = Vec::with_capacity(n);
    let mut totals = [0usize; NUM_CHIPS];
    for (b, t) in parts {
        bodies.extend(b);
        for c in 0..NUM_CHIPS {
            totals[c] += t[c];
        }
    }
    for c in 0..NUM_CHIPS {
        if totals[c] != rows.real[c] {
            return Err(format!(
                "design B verify: the schedule's bodies hold {} rows of chip {c}; level 1's shape \
                 {}",
                totals[c], rows.real[c]
            ));
        }
        if let Some(b) = bodies.iter().find(|b| b.width[c] != rows.width[c]) {
            return Err(format!(
                "design B verify: a body of chip {c} is {} wide; level 1's chip {}",
                b.width[c], rows.width[c]
            ));
        }
    }
    stamps.checks = t.elapsed().as_secs_f64();
    let per: Vec<(u128, &[u64])> = (0..n)
        .into_par_iter()
        .with_min_len(1 << 12)
        .map(|i| (sched.ids[i], sched.words(i)))
        .collect();
    let entries: Vec<Entry> = super::affine_runs(&per, |p| p.0, |p| p.1);
    stamps.runs = t.elapsed().as_secs_f64();
    if std::env::var("DBV_TOP").is_ok_and(|v| v == "1") {
        // Diagnostic: the bodies this block uses most (the refusal runs mutate one of them).
        let mut uses: HashMap<u128, u64> = HashMap::new();
        for e in &entries {
            *uses.entry(e.body).or_default() += u64::from(e.count);
        }
        let mut uses: Vec<(u128, u64)> = uses.into_iter().collect();
        uses.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        for (h, n) in uses.iter().take(8) {
            eprintln!("DBV TOP: {h:032x} x{n} rows {:?}", key.rom[h].rows);
        }
        let b3l = uses
            .iter()
            .find(|(h, _)| key.rom[h].rows[compiler::chip::B3L] > 0);
        if let Some((h, n)) = b3l {
            eprintln!("DBV TOP B3L: {h:032x} x{n} rows {:?}", key.rom[h].rows);
        }
    }
    let t = std::time::Instant::now();
    let pages = super::layout(&entries, &key.rom);
    stamps.layout = t.elapsed().as_secs_f64();

    // The level's tables, and a point for each one with instruction columns.
    let (trows, _, _) =
        super::super::wlfm::table_rows(rows, super::super::wlfm::wlfm_chunk_log(), &a.cuts);
    if trows.len() != a.counts.len() {
        return Err(format!(
            "design B verify: {} tables for {} column counts",
            trows.len(),
            a.counts.len()
        ));
    }
    let mut point_of: Vec<Option<usize>> = vec![None; trows.len()];
    for (k, &(t, nv, count)) in tables.iter().enumerate() {
        if t >= trows.len() || count != a.counts[t] || points[k].len() != nv as usize {
            return Err(format!(
                "design B verify: digested table {t} does not fit the shape"
            ));
        }
        point_of[t] = Some(k);
    }
    let mut values: Vec<Option<Vec<FEE>>> = vec![None; tables.len()];

    // Paged chips: the pages placed in their tables, each table summed at its point.
    let t = std::time::Instant::now();
    let chips: Vec<usize> = (0..NUM_CHIPS)
        .filter(|&c| c != chip::B3L || super::B3L_PAGED)
        .collect();
    let mut jobs: Vec<(usize, usize, Vec<Page>)> = Vec::new();
    for &c in &chips {
        let mine: Vec<(usize, &TableRows)> = trows
            .iter()
            .enumerate()
            .filter(|(_, tr)| matches!(tr.source, TableSource::Chip { chip, .. } if chip == c))
            .collect();
        if mine.is_empty() {
            if !pages[c].is_empty() {
                return Err(format!("design B verify: chip {c} has rows and no table"));
            }
            continue;
        }
        let tabs: Vec<(u64, u64)> = mine
            .iter()
            .map(|(_, tr)| match tr.source {
                TableSource::Chip { from, .. } => (from as u64, tr.padded as u64),
                _ => unreachable!(),
            })
            .collect();
        let mut out: Vec<Vec<Page>> = vec![Vec::new(); mine.len()];
        for p in &pages[c] {
            place(*p, &tabs, &mut out)?;
        }
        for ((t, _), ps) in mine.iter().zip(out) {
            if point_of[*t].is_some() {
                jobs.push((c, *t, ps));
            }
        }
    }
    let paged: Vec<(usize, Vec<FEE>)> = jobs
        .par_iter()
        .map(|(c, t, ps)| {
            let k = point_of[*t].expect("a digested table");
            let width = rows.width[*c];
            (
                *t,
                super::eval_chip(*c, &entries, ps, &key.rom, &points[k], width),
            )
        })
        .collect();
    for (t, v) in paged {
        values[point_of[t].expect("a digested table")] = Some(v);
    }
    stamps.paged = t.elapsed().as_secs_f64();

    // The frame's weights: the B3L chip's tables (emission order) and the fixed tables.
    let frame = LevelFrame::new(trows.clone(), &a.counts, points, rows.real, b3_lean)
        .map_err(|r| r.text())?;
    let t = std::time::Instant::now();
    if !super::B3L_PAGED && rows.real[chip::B3L] > 0 {
        let c = chip::B3L;
        let w = rows.width[c];
        let mut data = vec![FE::zero(); rows.real[c] * w];
        // Each leaf's B3L rows at its B3L base word (the rows of the leaves before it).
        let mut slices: Vec<(usize, &mut [FE])> = Vec::new();
        let mut rest: &mut [FE] = &mut data;
        let mut at = 0u64;
        for (i, body) in bodies.iter().enumerate() {
            let r = body.rows[c] as usize;
            if r == 0 {
                continue;
            }
            if sched.words(i)[super::W_B3 as usize] != at {
                return Err(format!(
                    "design B verify: leaf {i}'s B3L base {} is not the {at} rows before it",
                    sched.words(i)[super::W_B3 as usize]
                ));
            }
            let (s, tail) = rest.split_at_mut(r * w);
            slices.push((i, s));
            rest = tail;
            at += r as u64;
        }
        slices.into_par_iter().with_min_len(64).for_each(|(i, s)| {
            let body = bodies[i];
            let words = sched.words(i);
            for ((out, cst), wd) in s.iter_mut().zip(&body.cst[c]).zip(&body.word[c]) {
                *out = if *wd == NONE {
                    *cst
                } else {
                    *cst + FE::from(words[*wd as usize])
                };
            }
        });
        let b3l: Vec<(usize, Vec<FEE>)> = trows
            .iter()
            .enumerate()
            .filter_map(|(t, tr)| match tr.source {
                TableSource::Chip { chip, from, real } if chip == c => {
                    point_of[t].map(|_| (t, from, real))
                }
                _ => None,
            })
            .collect::<Vec<_>>()
            .into_par_iter()
            .map(|(t, from, real)| {
                let weights = frame.weights[t]
                    .as_ref()
                    .expect("a digested table's weights");
                let mut sum = vec![FEE::zero(); w];
                if real == 0 {
                    // A table past the chip's last real row (the tier's padding table).
                    return Ok((t, sum));
                }
                let rows = data.get(from * w..(from + real) * w).ok_or_else(|| {
                    format!("design B verify: B3L table {t} past the chip's rows")
                })?;
                weights
                    .fold_rows(0, rows, w, &mut sum)
                    .map_err(|e| format!("design B verify: B3L table {t}: {e:?}"))?;
                Ok((t, sum))
            })
            .collect::<Result<_, String>>()?;
        for (t, v) in b3l {
            values[point_of[t].expect("a digested table")] = Some(v);
        }
    }
    stamps.b3l = t.elapsed().as_secs_f64();
    let t = std::time::Instant::now();
    for (t, v) in fixed_sums(&frame).map_err(|r| r.text())? {
        if let Some(k) = point_of[t] {
            values[k] = Some(v);
        }
    }
    stamps.fixed = t.elapsed().as_secs_f64();
    let values = values
        .into_iter()
        .zip(tables)
        .map(|(v, &(t, _, count))| match v {
            Some(v) if v.len() == count => Ok(v),
            Some(v) => Err(format!(
                "design B verify: table {t} evaluated {} columns of {count}",
                v.len()
            )),
            None => Err(format!("design B verify: table {t} has no evaluation")),
        })
        .collect::<Result<_, _>>()?;
    Ok((values, stamps))
}

#[cfg(test)]
mod tests {
    use super::super::{body_id, rom_digest_of};
    use super::*;

    /// A one-chip body (chip CONST) of one row: `cells` as (constant, word), `n_words` words.
    fn body(cells: &[(u64, u32)], n_words: u32) -> Body {
        let mut rows = [0u32; NUM_CHIPS];
        let mut width = [0usize; NUM_CHIPS];
        let mut cst: [Vec<FE>; NUM_CHIPS] = Default::default();
        let mut word: [Vec<u32>; NUM_CHIPS] = Default::default();
        rows[0] = 1;
        width[0] = cells.len();
        cst[0] = cells.iter().map(|c| FE::from(c.0)).collect();
        word[0] = cells.iter().map(|c| c.1).collect();
        Body {
            rows,
            width,
            cst,
            word,
            n_words,
            val0: n_words,
            n_instrs: 1,
            label: "test",
        }
    }

    const W: u128 = 1; // writes base + 0, base + 1
    const R: u128 = 2; // reads word 3 + 0, word 3 + 1; writes base + 0

    fn key() -> ReleaseKey {
        let mut rom = HashMap::new();
        rom.insert(W, Arc::new(body(&[(0, 0), (1, 0), (7, NONE)], 3)));
        rom.insert(R, Arc::new(body(&[(0, 3), (1, 3), (0, 0)], 4)));
        let facts = rom.iter().map(|(h, b)| (*h, Facts::of(b))).collect();
        ReleaseKey {
            rom,
            facts,
            file_digest: [0; 32],
            path: "test".into(),
        }
    }

    fn sched(leaves: &[(u128, &[u64])]) -> LeafSchedule {
        LeafSchedule::of(leaves.iter().map(|l| (l.0, l.1.to_vec())).collect())
    }

    #[test]
    fn facts_read_the_extents() {
        let k = key();
        assert_eq!(
            k.facts[&W],
            Facts {
                span: 2,
                ext_len: vec![]
            }
        );
        assert_eq!(
            k.facts[&R],
            Facts {
                span: 1,
                ext_len: vec![2]
            }
        );
    }

    /// Level 1's rows by chip from the schedule (its shape's on the key path): each leaf's body's
    /// rows, a run of one template counted once a leaf; a template the key lacks is refused.
    #[test]
    fn schedule_totals_sum_each_leafs_body_and_refuse_an_unknown_template() {
        let mut k = key();
        let mut wide = body(&[(0, 0)], 1);
        wide.rows[0] = 3;
        wide.rows[2] = 5;
        k.rom.insert(9, Arc::new(wide));
        let s = sched(&[
            (W, &[1, 0, 0]),
            (W, &[4, 0, 0]),
            (9, &[0]),
            (R, &[3, 0, 0, 1]),
            (9, &[0]),
        ]);
        let mut want = [0usize; NUM_CHIPS];
        want[0] = 1 + 1 + 3 + 1 + 3;
        want[2] = 5 + 5;
        assert_eq!(s.totals(&k).expect("known templates"), want);
        let e = sched(&[(W, &[1, 0, 0]), (77, &[0])])
            .totals(&k)
            .unwrap_err();
        assert!(e.contains("does not hold"), "{e}");
    }

    /// The honest schedule passes; each premise's mutant is refused by that premise.
    #[test]
    fn premises_refuse_each_mutant() {
        let k = key();
        let ok = sched(&[(W, &[1, 0, 0]), (R, &[3, 0, 0, 1])]);
        check_premises(&k, &ok).expect("an honest schedule");
        // A write at the sink.
        let e = check_premises(&k, &sched(&[(W, &[0, 0, 0]), (R, &[3, 0, 0, 1])])).unwrap_err();
        assert!(e.contains("writes the sink"), "{e}");
        // Two writers at one address: the reader's base inside the writer's extent.
        let e = check_premises(&k, &sched(&[(W, &[1, 0, 0]), (R, &[2, 0, 0, 1])])).unwrap_err();
        assert!(e.contains("one writer an address"), "{e}");
        // A read of the sink.
        let e = check_premises(&k, &sched(&[(W, &[1, 0, 0]), (R, &[3, 0, 0, 0])])).unwrap_err();
        assert!(e.contains("needs its one writer"), "{e}");
        // A read past what the leaves before it wrote (its own write, then a later one).
        let e = check_premises(&k, &sched(&[(W, &[1, 0, 0]), (R, &[3, 0, 0, 2])])).unwrap_err();
        assert!(e.contains("needs its one writer"), "{e}");
        // A read in a gap no leaf writes (addresses 3 and 4 between two writers).
        let gap = sched(&[(W, &[1, 0, 0]), (W, &[5, 0, 0]), (R, &[7, 0, 0, 3])]);
        let e = check_premises(&k, &gap).unwrap_err();
        assert!(e.contains("needs its one writer"), "{e}");
        // The same reads inside written extents pass (two writers that touch merge).
        let touch = sched(&[(W, &[1, 0, 0]), (W, &[3, 0, 0]), (R, &[5, 0, 0, 2])]);
        check_premises(&k, &touch).expect("reads across two touching extents");
    }

    /// A `DBROM002` file holding `bodies` under the ids given, in the order given, with `digest`.
    fn rom_file(bodies: &[(u128, &Body)], digest: [u8; 32]) -> Vec<u8> {
        let mut v = b"DBROM002".to_vec();
        v.extend_from_slice(&digest);
        v.extend_from_slice(&(bodies.len() as u64).to_le_bytes());
        for (h, b) in bodies {
            v.extend_from_slice(&h.to_le_bytes());
            v.extend_from_slice(&(b.label.len() as u32).to_le_bytes());
            v.extend_from_slice(b.label.as_bytes());
            v.extend_from_slice(&b.n_instrs.to_le_bytes());
            v.extend_from_slice(&b.n_words.to_le_bytes());
            v.extend_from_slice(&b.val0.to_le_bytes());
            for c in 0..NUM_CHIPS {
                v.extend_from_slice(&b.rows[c].to_le_bytes());
                v.extend_from_slice(&(b.width[c] as u32).to_le_bytes());
                v.extend_from_slice(&(b.cst[c].len() as u64).to_le_bytes());
                for (x, w) in b.cst[c].iter().zip(&b.word[c]) {
                    v.extend_from_slice(&super::super::canon(x).to_le_bytes());
                    v.extend_from_slice(&w.to_le_bytes());
                }
            }
        }
        v
    }

    /// The honest file of `bodies`: each under its own id, in positional order, with its digest.
    fn rom_bytes(bodies: &[&Body]) -> Vec<u8> {
        let ided: Vec<(u128, &Body)> = bodies.iter().map(|b| (body_id(b), *b)).collect();
        let (digest, order) = rom_digest_of(ided.iter().copied());
        let by_id: HashMap<u128, &Body> = ided.into_iter().collect();
        let placed: Vec<(u128, &Body)> = order.iter().map(|h| (*h, by_id[h])).collect();
        rom_file(&placed, digest)
    }

    fn refused(d: &[u8]) -> String {
        match parse_rom(d) {
            Ok(_) => panic!("a malformed key read"),
            Err(e) => e,
        }
    }

    /// The key reader takes a well-formed file and refuses each malformed one: its shape, a
    /// body under an id that is not its template's, bodies out of positional order, a digest
    /// that differs.
    #[test]
    fn rom_reader_refuses_malformed_keys() {
        let (a, b) = (body(&[(0, 0), (1, 0)], 3), body(&[(0, 3), (5, NONE)], 4));
        let (ia, ib) = (body_id(&a), body_id(&b));
        assert_ne!(ia, ib);
        let good = rom_bytes(&[&a, &b]);
        let rom = parse_rom(&good).expect("a well-formed key");
        assert_eq!(rom.len(), 2);
        assert_eq!(Facts::of(&rom[&ib]), Facts::of(&b));
        assert!(refused(&good[..good.len() - 1]).contains("truncated"));
        let mut long = good.clone();
        long.push(0);
        assert!(refused(&long).contains("past the last body"));
        let (digest, order) = rom_digest_of([(ia, &a), (ib, &b)].into_iter());
        let first_a = order[0] == ia;
        let (first, second) = if first_a { (&a, &b) } else { (&b, &a) };
        let (h1, h2) = (body_id(first), body_id(second));
        assert!(refused(&rom_file(&[(h1, first), (h1, first)], digest)).contains("twice"));
        let wide = body(&[(0, 9)], 3);
        assert!(refused(&rom_file(&[(body_id(&wide), &wide)], digest)).contains("word 9"));
        let mut magic = good.clone();
        magic[7] = b'1';
        assert!(refused(&magic).contains("DBROM002"));
        // Each body under the other's id.
        assert!(
            refused(&rom_file(&[(h2, first), (h1, second)], digest))
                .contains("not its template's id")
        );
        // Honest ids and digest, the bodies swapped out of positional order.
        assert!(
            refused(&rom_file(&[(h2, second), (h1, first)], digest)).contains("positional order")
        );
        // One digest byte changed.
        let mut dig = good.clone();
        dig[8] ^= 1;
        assert!(refused(&dig).contains("digest differs"));
        // A changed cell constant under the honest body's id.
        let a2 = body(&[(0, 0), (2, 0)], 3);
        assert!(refused(&rom_file(&[(ia, &a2)], digest)).contains("not its template's id"));
    }

    /// A page that straddles two tables is cut into parts that each sit inside one table at an
    /// offset their size divides, covering the same rows in the same order.
    #[test]
    fn pages_are_cut_at_table_edges() {
        // Tables of 4 and 8 rows; a 2-repeat x 4-row page at offset 0 straddles the first edge.
        let tabs = [(0u64, 4u64), (4, 8)];
        let p = Page {
            e: 0,
            d: 2,
            k: 1,
            start: 0,
            q0: 0,
            offset: 0,
        };
        let mut out = vec![Vec::new(); 2];
        place(p, &tabs, &mut out).expect("placed");
        let rows = |t: usize, p: &Page| -> Vec<(u64, u32, u32)> {
            let from = tabs[t].0;
            (0..1u64 << (p.k + p.d))
                .map(|i| {
                    let (q, j) = (i >> p.d, i & ((1 << p.d) - 1));
                    (from + p.offset + i, p.q0 + q as u32, p.start + j as u32)
                })
                .collect()
        };
        let mut got: Vec<(u64, u32, u32)> = Vec::new();
        for (t, ps) in out.iter().enumerate() {
            for p in ps {
                assert!(p.offset + (1 << (p.k + p.d)) <= tabs[t].1);
                assert_eq!(p.offset % (1 << (p.k + p.d)), 0);
                got.extend(rows(t, p));
            }
        }
        got.sort();
        let want: Vec<(u64, u32, u32)> = (0..8u64)
            .map(|i| (i, (i >> 2) as u32, (i & 3) as u32))
            .collect();
        assert_eq!(got, want);
        // A page past the last table is refused.
        let far = Page { offset: 12, ..p };
        assert!(place(far, &tabs, &mut out).is_err());
    }
}
