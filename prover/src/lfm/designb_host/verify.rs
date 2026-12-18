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

/// The environment variable that names the release key's level-1 ROM file (`DBROM001`).
pub(crate) const KEY_ENV: &str = "LAMBDA_DESIGNB_KEY";

/// The release key's level-1 part: every body by its template id.
pub(crate) struct ReleaseKey {
    pub(crate) rom: HashMap<u128, Arc<Body>>,
    /// BLAKE3 of the file as read (a report; the release digest check is the key's, G6).
    pub(crate) file_digest: [u8; 32],
    pub(crate) path: String,
}

/// The key [`KEY_ENV`] names, read once per process; `None` when the variable is unset.
pub(crate) fn release_key() -> Result<Option<&'static ReleaseKey>, String> {
    static KEY: OnceLock<Result<Option<ReleaseKey>, String>> = OnceLock::new();
    KEY.get_or_init(|| match std::env::var(KEY_ENV) {
        Ok(path) => {
            let bytes = std::fs::read(&path)
                .map_err(|e| format!("the design B release key {path}: {e}"))?;
            let rom =
                parse_rom(&bytes).map_err(|e| format!("the design B release key {path}: {e}"))?;
            Ok(Some(ReleaseKey {
                rom,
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

/// A ROM file as the release build writes it (`DBROM001`, little endian): the body count, then
/// per body its template id (u128), label, instruction count, word count, first value word, and
/// per chip its rows, width and cells (a canonical u64 constant and a u32 word each). Refuses a
/// truncated or overlong file, a repeated id, a chip whose cells are not rows times width, and a
/// cell whose word is past the body's words.
pub(crate) fn parse_rom(d: &[u8]) -> Result<HashMap<u128, Arc<Body>>, String> {
    let mut at = 0usize;
    let mut take = |n: usize| -> Result<&[u8], String> {
        let s = d
            .get(at..at + n)
            .ok_or_else(|| format!("truncated at byte {at}"))?;
        at += n;
        Ok(s)
    };
    if take(8)? != b"DBROM001" {
        return Err("not a DBROM001 file".into());
    }
    let u32_ = |s: &[u8]| u32::from_le_bytes(s.try_into().expect("4 bytes"));
    let u64_ = |s: &[u8]| u64::from_le_bytes(s.try_into().expect("8 bytes"));
    let n = u64_(take(8)?) as usize;
    let mut rom = HashMap::with_capacity(n);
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
        if rom.insert(h, Arc::new(body)).is_some() {
            return Err(format!("template id {h:032x} twice"));
        }
    }
    if at != d.len() {
        return Err(format!("{} bytes past the last body", d.len() - at));
    }
    Ok(rom)
}

/// Level 1's schedule: per leaf, in program order, its template id (the ROM key) and its words.
pub(crate) struct LeafSchedule {
    pub(crate) ids: Vec<u128>,
    pub(crate) words: Vec<Vec<u64>>,
}

/// ★ THE schedule source of the verifier: the one line the walk (`sched2::schedule`) replaces.
/// Stand-in today: the closed block's instructions emitted (not compiled) and cut by the
/// prover's own leaf cut, each leaf's template derived ([`super::derive`]).
pub(crate) fn level1_schedule(
    plan: &super::super::whir_block::WhirBlockPlan,
    key: &ReleaseKey,
) -> Result<LeafSchedule, String> {
    standin_schedule(plan, key)
}

fn standin_schedule(
    plan: &super::super::whir_block::WhirBlockPlan,
    key: &ReleaseKey,
) -> Result<LeafSchedule, String> {
    let (instrs, num_addrs, marks) = plan.closed_block_source_marked()?;
    let (leaves, absolute) = super::leaf_cut(&instrs, &marks, num_addrs)?;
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
    let (ids, words) = per.into_iter().unzip();
    Ok(LeafSchedule { ids, words })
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
    pub(crate) runs: f64,
    pub(crate) layout: f64,
    pub(crate) paged: f64,
    pub(crate) b3l: f64,
    pub(crate) fixed: f64,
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
    if sched.words.len() != n {
        return Err("the schedule's words are not one a leaf".into());
    }
    // Every leaf's body, its words against its template, and the chips' totals against the shape.
    let mut bodies: Vec<&Body> = Vec::with_capacity(n);
    let mut totals = [0usize; NUM_CHIPS];
    for (i, h) in sched.ids.iter().enumerate() {
        let body = key.rom.get(h).ok_or_else(|| {
            format!(
                "design B verify: level 1 leaf {i} has template {h:032x}, which the release key \
                 {} does not hold: refused",
                key.path
            )
        })?;
        if sched.words[i].len() != body.n_words as usize {
            return Err(format!(
                "design B verify: level 1 leaf {i} has {} words; its template {h:032x} has {}",
                sched.words[i].len(),
                body.n_words
            ));
        }
        for c in 0..NUM_CHIPS {
            totals[c] += body.rows[c] as usize;
        }
        bodies.push(body);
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
    let per: Vec<(u128, &[u64])> = sched
        .ids
        .iter()
        .zip(&sched.words)
        .map(|(h, w)| (*h, w.as_slice()))
        .collect();
    let entries: Vec<Entry> = super::affine_runs(&per, |p| p.0, |p| p.1);
    stamps.runs = t.elapsed().as_secs_f64();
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
            if sched.words[i][super::W_B3 as usize] != at {
                return Err(format!(
                    "design B verify: leaf {i}'s B3L base {} is not the {at} rows before it",
                    sched.words[i][super::W_B3 as usize]
                ));
            }
            let (s, tail) = rest.split_at_mut(r * w);
            slices.push((i, s));
            rest = tail;
            at += r as u64;
        }
        slices.into_par_iter().with_min_len(64).for_each(|(i, s)| {
            let body = bodies[i];
            let words = &sched.words[i];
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
