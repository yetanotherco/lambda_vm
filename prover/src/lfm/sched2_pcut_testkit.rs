//! Test-only measures of the piece cut.

use super::*;

/// What the harness reads of a piece cut besides the cut.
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

/// [`CutMeasures::stats`] of the `spans` of `piece`, whose addresses start at `first`.
pub(super) fn span_stats(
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
