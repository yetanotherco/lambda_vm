//! Test-only items of the design B verifier.

use super::*;

/// One body's bytes as [`parse_body`] reads them, its label and its instruction count kept.
pub(crate) fn body_bytes(b: &Body) -> Vec<u8> {
    named_body_bytes(b, (b.label, b.n_instrs))
}

/// The `DBROM005` file of `bodies`, their labels and instruction counts kept.
pub(crate) fn rom_file<'a>(bodies: impl Iterator<Item = (u128, &'a Body)>) -> Vec<u8> {
    rom_file_of_bodies(bodies.map(|(h, b)| (h, body_bytes(b))).collect())
}

/// The premises leaf by leaf ([`check_premises`]'s reference, for its tests): with send counts as witness at every level, a cell
/// two rows send, or a send at the sink, lets a prover pick the value a read receives.
/// * the sink: no leaf writes address 0 (every writing leaf's base is at least 1);
/// * one writer per address: the leaves' write extents, in program order, tile upwards without
///   overlap (each starts at or past the previous one's end);
/// * reads have writers: every outside run a leaf reads lies inside the extents of the leaves
///   before it (so never at the sink, never past what is written, never in a gap).
pub(crate) fn check_premises_leaves(key: &ReleaseKey, sched: &LeafSchedule) -> Result<(), String> {
    use super::super::W_LOCAL;
    let w0 = super::super::W_EXT0 as usize;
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

/// fpwexp (test only): the last [`level1_values`] call's tables, its digested tables and their
/// points (the proof's own), for the hybrid layout harness.
#[allow(clippy::type_complexity)]
pub(crate) static L1_SEEN: std::sync::Mutex<
    Option<(Vec<TableRows>, Vec<(usize, u8, usize)>, Vec<Vec<FEE>>)>,
> = std::sync::Mutex::new(None);

/// The B3L chip's tables from all of a level's leaves, whose rows are held to the chip's `real`.
pub(super) fn b3l_values(
    entries: &[Entry],
    bodies: &[&Body],
    w: usize,
    real: usize,
    tables: &[(usize, usize, usize)],
    frame: &LevelFrame,
) -> Result<Vec<(usize, Vec<FEE>)>, String> {
    let (chunks, total) = b3l_chunks(entries, bodies, w, 0)?;
    b3l_rows_fit(total, real)?;
    b3l_sums((entries, bodies, &chunks), w, real, tables, frame)
}

/// [`b3l_values`] as it was made before: every B3L row filled into a matrix of the chip's width,
/// each table folded from its rows. The reference.
pub(super) fn b3l_values_by_rows(
    entries: &[Entry],
    bodies: &[&Body],
    w: usize,
    real: usize,
    tables: &[(usize, usize, usize)],
    frame: &LevelFrame,
) -> Result<Vec<(usize, Vec<FEE>)>, String> {
    let c = compiler::chip::B3L;
    let (chunks, _) = b3l_chunks(entries, bodies, w, 0)?;
    let mut data = vec![FE::zero(); real * w];
    for (ei, q0, q1, row0) in chunks {
        let (e, body) = (&entries[ei], bodies[ei]);
        let cells = body.cst[c].len();
        let out = &mut data[row0 * w..row0 * w + (q1 - q0) as usize * cells];
        for (q, out) in (q0..q1).zip(out.chunks_exact_mut(cells)) {
            for ((o, cst), wd) in out.iter_mut().zip(&body.cst[c]).zip(&body.word[c]) {
                *o = if *wd == NONE {
                    *cst
                } else {
                    *cst + FE::from(word_at(e, *wd as usize, q))
                };
            }
        }
    }
    tables
        .iter()
        .map(|&(t, from, n)| {
            let weights = frame.weights[t]
                .as_ref()
                .expect("a digested table's weights");
            let mut sum = vec![FEE::zero(); w];
            if n == 0 {
                return Ok((t, sum));
            }
            let rows = data
                .get(from * w..(from + n) * w)
                .ok_or_else(|| format!("design B verify: B3L table {t} past the chip's rows"))?;
            weights
                .fold_rows(0, rows, w, &mut sum)
                .map_err(|e| format!("design B verify: B3L table {t}: {e:?}"))?;
            Ok((t, sum))
        })
        .collect()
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

impl EntrySchedule {
    /// A leaf-by-leaf schedule's entries: every leaf's word count against its template's, then
    /// the affine runs of each stretch and each unit (`units`, leaf ranges).
    pub(crate) fn of_leaves(
        key: &ReleaseKey,
        s: &LeafSchedule,
        units: Vec<(usize, usize)>,
    ) -> Result<Self, String> {
        let mut last: Option<(u128, u32)> = None;
        for (i, h) in s.ids.iter().enumerate() {
            let n = match last {
                Some((lh, n)) if lh == *h => n,
                _ => {
                    let n = key.rom.get(h).map(|b| b.n_words).ok_or_else(|| {
                        format!(
                            "design B verify: level 1 leaf {i} has template {h:032x}, which the \
                             release key {} does not hold: refused",
                            key.path
                        )
                    })?;
                    last = Some((*h, n));
                    n
                }
            };
            if s.words(i).len() != n as usize {
                return Err(format!(
                    "design B verify: level 1 leaf {i} has {} words; its template {h:032x} has {n}",
                    s.words(i).len()
                ));
            }
        }
        let per: Vec<(u128, &[u64])> = (0..s.ids.len())
            .into_par_iter()
            .with_min_len(1 << 12)
            .map(|i| (s.ids[i], s.words(i)))
            .collect();
        Ok(EntrySchedule {
            entries: super::super::affine_runs_v2(&per, |p| p.0, |p| p.1, &units)?,
            leaves: s.ids.len(),
            units,
            #[cfg(feature = "canon-tiers")]
            v2: None,
            #[cfg(feature = "canon-tiers")]
            v3: None,
            #[cfg(feature = "canon-tiers")]
            batches: None,
            #[cfg(feature = "canon-tiers")]
            shipped: None,
            #[cfg(feature = "canon-tiers")]
            lazy: OnceLock::new(),
            local: None,
        })
    }
}
