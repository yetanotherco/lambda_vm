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
    pub(super) fn resident_bytes(&self) -> usize {
        self.0.resident_bytes()
    }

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
