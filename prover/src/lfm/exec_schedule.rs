//! Compute parallel levels in one forward pass because instruction order is topological. A level
//! records the longest chain of dependent hash ([`Instr::B3l`]) instructions. Two hashes at the same
//! depth cannot depend on each other, and a hash increments the depth of every input path.
//!
//! A non-hash instruction may read work at its own depth. Run those instructions in program order
//! after the level's hashes:
//!
//! ```text
//! for d in 0..=D:  { all hashes at depth d, in any order }  then
//!                  { all non-hash instructions at depth d, in program order }
//! ```
//!
//! Constants read nothing and run at depth zero.

use std::sync::Arc;

use super::compiler::LfmProgram;
use super::instr::{Addr, Instr};

/// Group instruction indices and hash record slots by level, in ascending order within each level.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LevelSchedule {
    /// Record row numbers of the hash instructions, grouped by level. Ascending
    /// within a level, which is program order, which is the order the serial
    /// executor appends them in.
    hash_rows: Vec<u32>,
    /// `hash_starts[d] .. hash_starts[d + 1]` is level `d`'s slice of
    /// [`Self::hash_rows`].
    hash_starts: Vec<u32>,
    /// Program index of the hash instruction that owns each record row, indexed
    /// BY ROW. `hash_instr[r]` is the `r`-th hash in program order.
    hash_instr: Vec<u32>,
    /// Program indices of the non-hash instructions, grouped by level and
    /// ascending (= program order) within one.
    other: Vec<u32>,
    /// `other_starts[d] .. other_starts[d + 1]` is level `d`'s slice of
    /// [`Self::other`].
    other_starts: Vec<u32>,
    /// Record slots are in per-chip program order. A level-scheduled executor must write its
    /// assigned slot so trace fill reads the right witness.
    record_row: Vec<u32>,
}

impl LevelSchedule {
    /// Levels in the schedule. Equal to the longest dependent hash chain plus
    /// one for the depth-0 level that holds the constants.
    pub fn levels(&self) -> usize {
        self.hash_starts.len() - 1
    }

    /// Record rows of the hashes at level `d` — mutually independent by the
    /// property in this module's header.
    pub fn hashes_at(&self, d: usize) -> &[u32] {
        let (a, b) = (
            self.hash_starts[d] as usize,
            self.hash_starts[d + 1] as usize,
        );
        &self.hash_rows[a..b]
    }

    /// Program indices of the non-hash instructions at level `d`, in program
    /// order. They may depend on each other and on the hashes at `d`.
    pub fn others_at(&self, d: usize) -> &[u32] {
        let (a, b) = (
            self.other_starts[d] as usize,
            self.other_starts[d + 1] as usize,
        );
        &self.other[a..b]
    }

    /// The program index of the hash instruction that fills record row `row`.
    #[inline]
    pub fn instr_of_row(&self, row: u32) -> usize {
        self.hash_instr[row as usize] as usize
    }

    /// Instruction `i`'s row in its own chip's record vector.
    #[inline]
    pub fn record_row(&self, i: usize) -> u32 {
        self.record_row[i]
    }

    /// Bytes this schedule holds while the program executes — the figure the
    /// design note quotes, computed rather than estimated.
    pub fn resident_bytes(&self) -> usize {
        size_of::<u32>()
            * (self.hash_rows.len()
                + self.hash_starts.len()
                + self.hash_instr.len()
                + self.other.len()
                + self.other_starts.len()
                + self.record_row.len())
    }
}

/// Use `merge = 1` in production. Merged levels exist for a rejection test because they can put a
/// hash and its dependency into one batch.
pub fn build_with_merge(program: &LfmProgram, merge: u32) -> LevelSchedule {
    build_on(&program.instrs, program.num_addrs, merge).finish(program)
}

/// A schedule built from a program's instructions before its columns are compiled (they read only
/// each instruction's reads, writes and kind, and the address count): [`Self::finish`] checks its
/// chip rows against the compiled program's census, as [`build_with_merge`] does.
#[derive(Clone)]
pub(crate) struct ScheduleBeside(Arc<LevelSchedule>, ChipRows);

impl ScheduleBeside {
    /// The schedule, its chip rows checked against `program`'s census.
    pub(crate) fn finish(self, program: &LfmProgram) -> LevelSchedule {
        Arc::unwrap_or_clone(self.finish_shared(program))
    }

    /// Run the census check before passing the cached schedule to a proof.
    pub(crate) fn finish_shared(self, program: &LfmProgram) -> Arc<LevelSchedule> {
        self.1.assert_matches_census(program);
        self.0
    }
}

/// [`build_with_merge`] over `instrs` and `num_addrs`, its census check left to
/// [`ScheduleBeside::finish`].
pub(crate) fn build_on(instrs: &[Instr], num_addrs: u64, merge: u32) -> ScheduleBeside {
    assert!(merge >= 1, "a level merge factor is at least 1");
    let n = instrs.len();
    assert!(
        u32::try_from(n).is_ok(),
        "the schedule indexes instructions in a u32; this program has {n}"
    );

    // Store depth directly per address. An unwritten operand still reaches the executor's read
    // check.
    let mut addr_depth = vec![0u32; num_addrs as usize];
    let mut depth = vec![0u32; n];
    let (mut hash_counts, mut other_counts) = (vec![0u32; 1], vec![0u32; 1]);
    let mut scratch: Vec<Addr> = Vec::with_capacity(32);

    for (i, instr) in instrs.iter().enumerate() {
        scratch.clear();
        instr.reads_into(&mut scratch);
        let mut d = 0u32;
        for r in &scratch {
            // Use a checked address lookup so the executor can report an out-of-range operand
            // instead of the schedule panicking.
            d = d.max(addr_depth.get(r.0 as usize).copied().unwrap_or(0));
        }
        // A lean BLAKE3 compression is the levels' hash: a recursion level is
        // mostly them, in long independent chains.
        let is_hash = matches!(instr, Instr::B3l(_));
        if is_hash {
            d += 1;
        }
        scratch.clear();
        instr.writes_into(&mut scratch);
        for w in &scratch {
            // Same rule: nothing to record for an address the machine has no
            // cell for, and the executor still errors when it reaches it.
            if let Some(slot) = addr_depth.get_mut(w.0 as usize) {
                *slot = d;
            }
        }

        // Round up when merging test levels so depth zero remains separate. This lets the test
        // exercise a missing dependent hash, rather than a missing constant.
        let level = (d.div_ceil(merge)) as usize;
        depth[i] = level as u32;
        let counts = if is_hash {
            &mut hash_counts
        } else {
            &mut other_counts
        };
        if counts.len() <= level {
            counts.resize(level + 1, 0);
        }
        counts[level] += 1;
    }
    drop(addr_depth);

    let num_levels = hash_counts.len().max(other_counts.len());
    hash_counts.resize(num_levels, 0);
    other_counts.resize(num_levels, 0);

    // Prefix sums, then a stable scatter: `counts` becomes the cursor array and
    // ends up one level shifted, which is exactly the starts array with a
    // leading zero prepended.
    let starts = |counts: &[u32]| -> Vec<u32> {
        let mut s = Vec::with_capacity(counts.len() + 1);
        let mut acc = 0u32;
        s.push(0);
        for &c in counts {
            acc += c;
            s.push(acc);
        }
        s
    };
    let hash_starts = starts(&hash_counts);
    let other_starts = starts(&other_counts);

    let hash_total = *hash_starts.last().expect("starts is never empty") as usize;
    let other_total = *other_starts.last().expect("starts is never empty") as usize;
    let mut hash_rows = vec![0u32; hash_total];
    let mut hash_instr = vec![0u32; hash_total];
    let mut other = vec![0u32; other_total];
    let mut hash_cursor = hash_starts.clone();
    let mut other_cursor = other_starts.clone();

    // Program order, so every bucket ends up ascending: the hash rows of a level
    // come out in the order the serial executor would have pushed them, and the
    // non-hash instructions of a level come out in program order, which is the
    // topological order they need.
    let mut row = 0u32;
    let mut record_row = vec![0u32; n];
    let mut chip_rows = ChipRows::default();
    for (i, instr) in instrs.iter().enumerate() {
        let level = depth[i] as usize;
        record_row[i] = chip_rows.take(instr);
        if matches!(instr, Instr::B3l(_)) {
            hash_instr[row as usize] = i as u32;
            let at = &mut hash_cursor[level];
            hash_rows[*at as usize] = row;
            *at += 1;
            row += 1;
        } else {
            let at = &mut other_cursor[level];
            other[*at as usize] = i as u32;
            *at += 1;
        }
    }
    ScheduleBeside(
        Arc::new(LevelSchedule {
            hash_rows,
            hash_starts,
            hash_instr,
            other,
            other_starts,
            record_row,
        }),
        chip_rows,
    )
}

/// Count each chip's assigned record slots and compare with the compiler census. Vector lengths
/// cannot check slot coverage after publishing spare capacity.
#[derive(Clone, Default)]
struct ChipRows {
    const_: u32,
    balu: u32,
    xalu: u32,
    select: u32,
    bitdec: u32,
    lanes: u32,
    hint: u32,
    public: u32,
    b3l: u32,
    mux: u32,
    cap: u32,
    cap_read: u32,
    b2l: u32,
}

impl ChipRows {
    /// The next row for `instr`'s chip, post-incrementing that chip's counter.
    /// Every arm of the executor pushes exactly one record, so every
    /// instruction takes exactly one row — but a cap table, which pushes one
    /// a node and takes that many rows from its first.
    #[inline]
    fn take(&mut self, instr: &Instr) -> u32 {
        if let Instr::CapTable(t) = instr {
            let row = self.cap;
            self.cap += t.nodes.len() as u32;
            return row;
        }
        let c = match instr {
            Instr::Const { .. } => &mut self.const_,
            Instr::BaseAlu { .. } => &mut self.balu,
            Instr::ExtAlu { .. } => &mut self.xalu,
            Instr::Select { .. } => &mut self.select,
            Instr::BitDec { .. } => &mut self.bitdec,
            // Pack and Unpack are one chip: both open an `LFM_LANES` row.
            Instr::Pack { .. } | Instr::Unpack { .. } => &mut self.lanes,
            Instr::Hint { .. } => &mut self.hint,
            Instr::Public { .. } => &mut self.public,
            Instr::B3l(_) => &mut self.b3l,
            Instr::B2l(_) => &mut self.b2l,
            Instr::Mux { .. } => &mut self.mux,
            Instr::CapRead { .. } => &mut self.cap_read,
            Instr::CapTable(_) => unreachable!("taken above"),
        };
        let row = *c;
        *c += 1;
        row
    }

    fn assert_matches_census(&self, program: &LfmProgram) {
        let g = &program.groups;
        let mine = [
            self.const_,
            self.balu,
            self.xalu,
            self.select,
            self.bitdec,
            self.lanes,
            self.hint,
            self.public,
            self.b3l,
            self.mux,
            self.cap,
            self.cap_read,
        ];
        let census = [
            g.const_.real_rows,
            g.balu.real_rows,
            g.xalu.real_rows,
            g.select.real_rows,
            g.bitdec.real_rows,
            g.lanes.real_rows,
            g.hint.real_rows,
            g.public.real_rows,
            g.b3l.real_rows,
            g.mux.real_rows,
            g.cap.real_rows,
            g.cap_read.real_rows,
        ];
        assert_eq!(
            mine.map(|v| v as usize),
            census,
            "the schedule handed out a different number of record rows than the \
             compiler emitted column-group rows (order: const, balu, xalu, \
             select, bitdec, lanes, hint, public, b3l, mux, cap, \
             cap_read)"
        );
    }
}

/// The schedule a program executes under.
pub fn build(program: &LfmProgram) -> LevelSchedule {
    build_with_merge(program, 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lfm::builder::LfmBuilder;
    use crate::lfm::compiler::compile;
    use crate::lfm::word::LfmWord;
    use crate::tables::types::FE;

    fn word(v: u64) -> LfmWord {
        core::array::from_fn(|i| FE::from(v + i as u64))
    }

    /// ★ The gate: a program whose parallel structure is known by construction,
    /// and the schedule must report exactly it.
    ///
    /// Four independent chains of three lean compressions, each over its own
    /// block of constants. The right answer is a depth-0 level holding the
    /// constants and no hashes, then three levels of four hashes each.
    fn four_chains_of_three() -> crate::lfm::compiler::LfmProgram {
        use crate::lfm::builder::{B3Block, B3Cv};
        let mut b = LfmBuilder::new();
        for chain in 0..4u64 {
            let w: Vec<_> = (0..4u64)
                .map(|k| b.digest_const(word(100 * chain + k)).as_cell())
                .collect();
            let mut cv = B3Cv::Iv;
            for _ in 0..3 {
                let d = b.b3_compress(cv, B3Block::Lanes([w[0], w[1], w[2], w[3]]), 64, 0);
                cv = B3Cv::Words(d);
            }
        }
        compile(b.finish())
    }

    #[test]
    fn the_schedule_reports_a_known_chain_structure() {
        let s = build(&four_chains_of_three());
        assert_eq!(s.levels(), 4, "one const level and three hash levels");
        assert!(
            s.hashes_at(0).is_empty(),
            "a hash is at least depth 1, so level 0 holds no hashes"
        );
        for d in 1..4 {
            assert_eq!(
                s.hashes_at(d).len(),
                4,
                "four independent compressions at depth {d}"
            );
        }
        // Row numbers partition 0..12 exactly once: the record vector is filled
        // by slot, so a repeated or missing row is a silently wrong witness.
        let mut seen: Vec<u32> = (0..4).flat_map(|d| s.hashes_at(d).to_vec()).collect();
        seen.sort_unstable();
        assert_eq!(seen, (0..12).collect::<Vec<_>>(), "every row exactly once");
        // Ascending within a level, which is what lets the apply step walk a
        // level's rows in the order the serial executor pushed them.
        for d in 0..4 {
            let rows = s.hashes_at(d);
            assert!(rows.windows(2).all(|w| w[0] < w[1]), "level {d} ascends");
        }
    }

    /// The mutation the gate in `exec_identity_tests` rides on, checked here at
    /// the structural level: merging adjacent depths really does put a hash and
    /// one of its inputs in one level, so there is something for the executor to
    /// fail on.
    #[test]
    fn merging_levels_puts_a_hash_in_the_same_level_as_its_input() {
        let program = four_chains_of_three();
        let merged = build_with_merge(&program, 2);
        assert!(
            merged.levels() < build(&program).levels(),
            "the merge must actually collapse levels"
        );
        // Depths 1 and 2 — two HASH depths, one feeding the other — now share
        // level 1, while depth 0 (the constants) keeps its own level.
        assert_eq!(
            merged.hashes_at(0).len(),
            0,
            "depth 0 must stay a hash-free level, or the mutation would break at \
             the constants and prove nothing about hash ordering"
        );
        assert_eq!(
            merged.hashes_at(1).len(),
            8,
            "depths 1 and 2 hold four hashes each and must now share a level"
        );
    }
}

impl ChipRows {
    /// Field by field, `self + o` (a later part's rows start where the earlier parts' end).
    fn plus(&self, o: &ChipRows) -> ChipRows {
        ChipRows {
            const_: self.const_ + o.const_,
            balu: self.balu + o.balu,
            xalu: self.xalu + o.xalu,
            select: self.select + o.select,
            bitdec: self.bitdec + o.bitdec,
            lanes: self.lanes + o.lanes,
            hint: self.hint + o.hint,
            public: self.public + o.public,
            b3l: self.b3l + o.b3l,
            mux: self.mux + o.mux,
            cap: self.cap + o.cap,
            cap_read: self.cap_read + o.cap_read,
            b2l: self.b2l + o.b2l,
        }
    }
}

impl ScheduleBeside {
    /// Design A: whether two schedules are the same (the census rows and the levels).
    pub(crate) fn same_as(&self, o: &ScheduleBeside) -> bool {
        *self.0 == *o.0
            && [
                self.1.const_,
                self.1.balu,
                self.1.xalu,
                self.1.select,
                self.1.bitdec,
                self.1.lanes,
                self.1.hint,
                self.1.public,
                self.1.b3l,
                self.1.mux,
                self.1.cap,
                self.1.cap_read,
                self.1.b2l,
            ] == [
                o.1.const_,
                o.1.balu,
                o.1.xalu,
                o.1.select,
                o.1.bitdec,
                o.1.lanes,
                o.1.hint,
                o.1.public,
                o.1.b3l,
                o.1.mux,
                o.1.cap,
                o.1.cap_read,
                o.1.b2l,
            ]
    }
}

/// A part's instruction range and address range.
pub(crate) type PartRange = ((usize, usize), (u64, u64));

/// Design A: the instruction and address ranges of a closed program's parts (front, groups,
/// tail) from their `(instruction end, address end)`, when every group reads only the front's
/// addresses and its own and writes only its own, the front writes only its own and the tail only
/// its own: then the groups' dataflow passes run in parallel.
pub(crate) fn independent_parts(
    instrs: &[Instr],
    parts: &[(usize, u64)],
) -> Option<Vec<PartRange>> {
    use rayon::prelude::*;
    if parts.len() < 3 || parts.last()?.0 != instrs.len() {
        return None;
    }
    let ranges: Vec<PartRange> = parts
        .iter()
        .enumerate()
        .map(|(p, &(e, c))| {
            let (s, b) = if p == 0 { (0, 0) } else { parts[p - 1] };
            ((s, e), (b, c))
        })
        .collect();
    let front_end = ranges[0].1.1;
    let last = ranges.len() - 1;
    let ok = ranges.par_iter().enumerate().all(|(p, &((s, e), (b, c)))| {
        instrs[s..e].par_chunks(1 << 14).all(|chunk| {
            let mut scratch: Vec<Addr> = Vec::with_capacity(32);
            chunk.iter().all(|instr| {
                scratch.clear();
                instr.writes_into(&mut scratch);
                if !scratch.iter().all(|w| w.0 >= b && w.0 < c) {
                    return false;
                }
                if p == 0 || p == last {
                    return true;
                }
                scratch.clear();
                instr.reads_into(&mut scratch);
                scratch
                    .iter()
                    .all(|r| r.0 < front_end || (r.0 >= b && r.0 < c))
            })
        })
    });
    ok.then_some(ranges)
}

/// A raw pointer the parallel scatter writes through at disjoint positions.
#[derive(Clone, Copy)]
struct Scatter(*mut u32);
unsafe impl Send for Scatter {}
unsafe impl Sync for Scatter {}

/// Design A: [`build_on`] (merge 1) with the groups' depth pass and every part's scatter in
/// parallel, over `ranges` from [`independent_parts`]: the same schedule.
pub(crate) fn build_on_parts(
    instrs: &[Instr],
    num_addrs: u64,
    ranges: &[PartRange],
) -> ScheduleBeside {
    use rayon::prelude::*;
    let n = instrs.len();
    assert!(
        u32::try_from(n).is_ok(),
        "the schedule indexes instructions in a u32"
    );
    let mut addr_depth = vec![0u32; num_addrs as usize];
    let mut depth = vec![0u32; n];
    let step = |instr: &Instr, read: &dyn Fn(u64) -> u32, scratch: &mut Vec<Addr>| -> u32 {
        scratch.clear();
        instr.reads_into(scratch);
        let mut d = 0u32;
        for r in scratch.iter() {
            d = d.max(read(r.0));
        }
        if matches!(instr, Instr::B3l(_)) {
            d += 1;
        }
        d
    };
    let serial = |range: (usize, usize), addr_depth: &mut Vec<u32>, depth: &mut [u32]| {
        let mut scratch: Vec<Addr> = Vec::with_capacity(32);
        for i in range.0..range.1 {
            let instr = &instrs[i];
            let d = {
                let ad = &*addr_depth;
                step(
                    instr,
                    &|a| ad.get(a as usize).copied().unwrap_or(0),
                    &mut scratch,
                )
            };
            scratch.clear();
            instr.writes_into(&mut scratch);
            for w in &scratch {
                if let Some(slot) = addr_depth.get_mut(w.0 as usize) {
                    *slot = d;
                }
            }
            depth[i] = d;
        }
    };
    let last = ranges.len() - 1;
    serial(ranges[0].0, &mut addr_depth, &mut depth);
    {
        let front_end = ranges[0].1.1 as usize;
        let (front, mut rest) = addr_depth.split_at_mut(front_end);
        let front = &*front;
        let (_, mut drest) = depth.split_at_mut(ranges[0].0.1);
        let mut jobs = Vec::with_capacity(last - 1);
        for &((s, e), (b, c)) in &ranges[1..last] {
            let (own, r) = rest.split_at_mut((c - b) as usize);
            rest = r;
            let (dd, r) = drest.split_at_mut(e - s);
            drest = r;
            jobs.push((s, b, own, dd));
        }
        jobs.into_par_iter().for_each(|(s, b, own, dd)| {
            let mut scratch: Vec<Addr> = Vec::with_capacity(32);
            for (k, slot) in dd.iter_mut().enumerate() {
                let instr = &instrs[s + k];
                let d = {
                    let own = &*own;
                    step(
                        instr,
                        &|a| {
                            if (a as usize) < front.len() {
                                front[a as usize]
                            } else {
                                own[(a - b) as usize]
                            }
                        },
                        &mut scratch,
                    )
                };
                scratch.clear();
                instr.writes_into(&mut scratch);
                for w in &scratch {
                    own[(w.0 - b) as usize] = d;
                }
                *slot = d;
            }
        });
    }
    serial(ranges[last].0, &mut addr_depth, &mut depth);
    drop(addr_depth);

    // Per part: level counts (hash, other), hash count and chip rows.
    struct PartCounts {
        hash: Vec<u32>,
        other: Vec<u32>,
        hashes: u32,
        rows: ChipRows,
    }
    let counts: Vec<PartCounts> = ranges
        .par_iter()
        .map(|&((s, e), _)| {
            let mut pc = PartCounts {
                hash: Vec::new(),
                other: Vec::new(),
                hashes: 0,
                rows: ChipRows::default(),
            };
            for i in s..e {
                let level = depth[i] as usize;
                let is_hash = matches!(instrs[i], Instr::B3l(_));
                let v = if is_hash {
                    pc.hashes += 1;
                    &mut pc.hash
                } else {
                    &mut pc.other
                };
                if v.len() <= level {
                    v.resize(level + 1, 0);
                }
                v[level] += 1;
                pc.rows.take(&instrs[i]);
            }
            pc
        })
        .collect();
    let num_levels = counts
        .iter()
        .map(|c| c.hash.len().max(c.other.len()))
        .max()
        .unwrap_or(0)
        .max(1);
    let total = |f: &dyn Fn(&PartCounts) -> &Vec<u32>| -> Vec<u32> {
        let mut t = vec![0u32; num_levels];
        for c in &counts {
            for (l, x) in f(c).iter().enumerate() {
                t[l] += x;
            }
        }
        t
    };
    let starts = |counts: &[u32]| -> Vec<u32> {
        let mut s = Vec::with_capacity(counts.len() + 1);
        let mut acc = 0u32;
        s.push(0);
        for &c in counts {
            acc += c;
            s.push(acc);
        }
        s
    };
    let hash_starts = starts(&total(&|c| &c.hash));
    let other_starts = starts(&total(&|c| &c.other));
    // Each part's cursor per level, its first hash row and its first chip rows.
    let mut cursors: Vec<(Vec<u32>, Vec<u32>, u32, ChipRows)> = Vec::with_capacity(counts.len());
    {
        let mut hc = hash_starts[..num_levels].to_vec();
        let mut oc = other_starts[..num_levels].to_vec();
        let mut row = 0u32;
        let mut rows = ChipRows::default();
        for c in &counts {
            cursors.push((hc.clone(), oc.clone(), row, rows.clone()));
            for (l, x) in c.hash.iter().enumerate() {
                hc[l] += x;
            }
            for (l, x) in c.other.iter().enumerate() {
                oc[l] += x;
            }
            row += c.hashes;
            rows = rows.plus(&c.rows);
        }
        cursors.push((hc, oc, row, rows));
    }
    let hash_total = *hash_starts.last().expect("starts is never empty") as usize;
    let other_total = *other_starts.last().expect("starts is never empty") as usize;
    let mut hash_rows = vec![0u32; hash_total];
    let mut hash_instr = vec![0u32; hash_total];
    let mut other = vec![0u32; other_total];
    let mut record_row = vec![0u32; n];
    let (hr, hi, ot, rr) = (
        Scatter(hash_rows.as_mut_ptr()),
        Scatter(hash_instr.as_mut_ptr()),
        Scatter(other.as_mut_ptr()),
        Scatter(record_row.as_mut_ptr()),
    );
    ranges
        .par_iter()
        .zip(cursors[..ranges.len()].par_iter())
        .for_each(|(&((s, e), _), (hc, oc, row0, rows0))| {
            let (mut hc, mut oc, mut row, mut rows) =
                (hc.clone(), oc.clone(), *row0, rows0.clone());
            let (hr, hi, ot, rr) = (hr, hi, ot, rr);
            for i in s..e {
                let level = depth[i] as usize;
                // SAFETY: every position written here is this part's alone: its instructions'
                // record slots, its hash rows, and its cursors' slots within each level (the
                // levels' slots split among the parts in program order).
                unsafe {
                    *rr.0.add(i) = rows.take(&instrs[i]);
                    if matches!(instrs[i], Instr::B3l(_)) {
                        *hi.0.add(row as usize) = i as u32;
                        *hr.0.add(hc[level] as usize) = row;
                        hc[level] += 1;
                        row += 1;
                    } else {
                        *ot.0.add(oc[level] as usize) = i as u32;
                        oc[level] += 1;
                    }
                }
            }
        });
    let chip_rows = cursors
        .last()
        .expect("a cursor past the last part")
        .3
        .clone();
    ScheduleBeside(
        Arc::new(LevelSchedule {
            hash_rows,
            hash_starts,
            hash_instr,
            other,
            other_starts,
            record_row,
        }),
        chip_rows,
    )
}
