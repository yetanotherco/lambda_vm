//! Test only: how much of a level program sits inside its per-query loops,
//! and how many distinct loop bodies it has.
//!
//! A program's chains mark where each check begins
//! ([`super::whir_chain::onechain_steps`]); its emitters mark where each part
//! (the front, each group) ends ([`super::verify_stamps::mark_part_end`]).
//! A *loop range* runs from an `Opening`, `Successor` or `Fold` mark to the
//! next mark or part end. Its *body* is the sequence of its instructions,
//! constants left out, each as its kind and each operand as its distance from
//! the range's first written address (a cell written before the range is
//! "outside", a constant is named by its address). Two ranges with the same
//! body differ only in where they sit and in what they read from outside.
//! Counting only: nothing is emitted.

use std::collections::HashSet;
use std::hash::{DefaultHasher, Hash, Hasher};

use super::compiler::LfmProgram;
use super::instr::{Addr, Instr};
use super::whir_chain::onechain_steps::Step;

/// The chips an instruction takes rows in, in the compiler's order.
pub(crate) const CHIPS: [&str; 15] = [
    "CONST",
    "BALU",
    "XALU",
    "SELECT",
    "BITDEC",
    "HASH",
    "KECCAK",
    "BLAKE3",
    "LANES",
    "HINT",
    "PUBLIC",
    "B3L_HEAD",
    "LEAN_MUX",
    "LEAN_CAP",
    "LEAN_CAP_READ",
];

/// `instr`'s chip ([`CHIPS`]) and the rows it takes there.
pub(crate) fn chip_rows(instr: &Instr) -> (usize, usize) {
    match instr {
        Instr::Const { .. } => (0, 1),
        Instr::BaseAlu { .. } => (1, 1),
        Instr::ExtAlu { .. } => (2, 1),
        Instr::Select { .. } => (3, 1),
        Instr::BitDec { .. } => (4, 1),
        Instr::Hash { .. } | Instr::Hash16(_) => (5, 1),
        Instr::KeccakF(_) => (6, 1),
        Instr::Blake3(_) => (7, 1),
        Instr::Pack { .. } | Instr::Unpack { .. } => (8, 1),
        Instr::Hint { .. } | Instr::HintOn { .. } => (9, 1),
        Instr::Public { .. } => (10, 1),
        Instr::B3l(_) => (11, 1),
        Instr::Mux { .. } => (12, 1),
        Instr::CapTable(t) => (13, t.nodes.len()),
        Instr::CapRead { .. } => (14, 1),
    }
}

/// What a level program's loops hold.
#[derive(Debug, Default)]
pub(crate) struct LoopCensus {
    pub instrs: usize,
    pub rows: usize,
    /// Rows inside loop ranges, in all and by chip.
    pub loop_rows: usize,
    pub loop_rows_by_chip: [usize; 15],
    pub rows_by_chip: [usize; 15],
    /// Rows by the mark that opens their range: `Opening`, `Successor`,
    /// `Fold`, then the rest (`Chain`, `Sumcheck`, `Ood`, `Final`), then the
    /// rows under no mark.
    pub by_step: [usize; 5],
    pub ranges: usize,
    /// Distinct bodies and their summed lengths (constants left out).
    pub bodies: usize,
    pub body_instrs: usize,
    /// The same with each written cell's multiplicity in its body.
    pub bodies_with_mults: usize,
    pub body_instrs_with_mults: usize,
}

impl LoopCensus {
    /// One line of the census, for `level`.
    pub(crate) fn line(&self, level: &str) -> String {
        let pct = |n: usize, of: usize| 100.0 * n as f64 / of.max(1) as f64;
        let chips: Vec<String> = CHIPS
            .iter()
            .zip(self.loop_rows_by_chip.iter().zip(&self.rows_by_chip))
            .filter(|(_, (_, all))| **all > 0)
            .map(|(name, (inside, all))| format!("{name} {:.1}% of {all}", pct(*inside, *all)))
            .collect();
        format!(
            "LOOP CENSUS {level}: {} instructions, {} rows · in loops {} rows = {:.2}% · \
             by step opening {} successor {} fold {} other marks {} unmarked {} · {} ranges · \
             distinct bodies {} of {} instructions = {:.3}% of the rows · with multiplicities {} \
             of {} = {:.3}% · by chip: {}",
            self.instrs,
            self.rows,
            self.loop_rows,
            pct(self.loop_rows, self.rows),
            self.by_step[0],
            self.by_step[1],
            self.by_step[2],
            self.by_step[3],
            self.by_step[4],
            self.ranges,
            self.bodies,
            self.body_instrs,
            pct(self.body_instrs, self.rows),
            self.bodies_with_mults,
            self.body_instrs_with_mults,
            pct(self.body_instrs_with_mults, self.rows),
            chips.join(" · "),
        )
    }
}

/// The census of `program`, under the chain marks `marks` and the part ends
/// `part_ends` its emission left.
pub(crate) fn loop_census(
    program: &LfmProgram,
    marks: &[(Step, usize)],
    part_ends: &[usize],
) -> LoopCensus {
    let instrs = &program.instrs;
    let n = instrs.len();
    let mut is_const = vec![false; program.num_addrs as usize];
    // Each cell's multiplicity is its read count.
    let mut read_count = vec![0u64; program.num_addrs as usize];
    let mut reads = Vec::new();
    for i in instrs {
        if let Instr::Const { out, .. } = i {
            is_const[out.0 as usize] = true;
        }
        reads.clear();
        i.reads_into(&mut reads);
        for a in &reads {
            read_count[a.0 as usize] += 1;
        }
    }
    let mut census = LoopCensus {
        instrs: n,
        ..LoopCensus::default()
    };
    for i in instrs {
        let (chip, rows) = chip_rows(i);
        census.rows_by_chip[chip] += rows;
        census.rows += rows;
    }
    // Every boundary: each mark and each part end, in order.
    let mut cuts: Vec<(usize, Option<Step>)> = marks.iter().map(|&(s, at)| (at, Some(s))).collect();
    cuts.extend(part_ends.iter().map(|&at| (at, None)));
    cuts.push((n, None));
    cuts.sort_by_key(|&(at, step)| (at, step.is_some()));
    let kind = |step: Option<Step>| match step {
        Some(Step::Opening { .. }) => 0,
        Some(Step::Successor { .. }) => 1,
        Some(Step::Fold { .. }) => 2,
        Some(_) => 3,
        None => 4,
    };
    let mut bodies: HashSet<(u64, usize)> = HashSet::new();
    let mut bodies_mults: HashSet<(u64, usize)> = HashSet::new();
    let mut writes = Vec::new();
    let mut from = 0usize;
    let mut open: Option<Step> = None;
    for &(at, step) in &cuts {
        let to = at.min(n);
        if to > from {
            let range = &instrs[from..to];
            let rows: usize = range.iter().map(|i| chip_rows(i).1).sum();
            census.by_step[kind(open)] += rows;
            if kind(open) <= 2 {
                census.loop_rows += rows;
                census.ranges += 1;
                for i in range {
                    let (chip, r) = chip_rows(i);
                    census.loop_rows_by_chip[chip] += r;
                }
                let base = range
                    .iter()
                    .find_map(|i| {
                        writes.clear();
                        i.writes_into(&mut writes);
                        writes.first().copied()
                    })
                    .map_or(0, |a: Addr| a.0);
                let operand = |a: Addr| -> u64 {
                    if is_const[a.0 as usize] {
                        (1 << 63) | a.0
                    } else if a.0 >= base {
                        a.0 - base
                    } else {
                        u64::MAX
                    }
                };
                let (mut h, mut hm) = (DefaultHasher::new(), DefaultHasher::new());
                let mut len = 0usize;
                for i in range {
                    if matches!(i, Instr::Const { .. }) {
                        continue;
                    }
                    len += 1;
                    let tag = kind_tag(i);
                    tag.hash(&mut h);
                    tag.hash(&mut hm);
                    writes.clear();
                    i.writes_into(&mut writes);
                    reads.clear();
                    i.schedule_reads_into(&mut reads);
                    for a in writes.iter().chain(reads.iter()) {
                        operand(*a).hash(&mut h);
                        operand(*a).hash(&mut hm);
                    }
                    for a in &writes {
                        read_count[a.0 as usize].hash(&mut hm);
                    }
                }
                if bodies.insert((h.finish(), len)) {
                    census.bodies += 1;
                    census.body_instrs += len;
                }
                if bodies_mults.insert((hm.finish(), len)) {
                    census.bodies_with_mults += 1;
                    census.body_instrs_with_mults += len;
                }
            }
        }
        from = from.max(to);
        open = step;
    }
    census
}

/// An instruction's kind and the fields its row carries besides addresses
/// and multiplicities.
fn kind_tag(i: &Instr) -> u64 {
    let mut h = DefaultHasher::new();
    std::mem::discriminant(i).hash(&mut h);
    match i {
        Instr::BaseAlu { op, .. } => (*op as u8).hash(&mut h),
        Instr::ExtAlu { op, .. } => (*op as u8).hash(&mut h),
        Instr::Hash { mode, .. } => (*mode as u8).hash(&mut h),
        Instr::B3l(k) => {
            (k.block_len, k.flags).hash(&mut h);
            std::mem::discriminant(&k.cv).hash(&mut h);
            std::mem::discriminant(&k.block).hash(&mut h);
            k.rev.is_some().hash(&mut h);
        }
        Instr::BitDec { bits, halves, .. } => (bits.len(), halves.is_some()).hash(&mut h),
        Instr::CapTable(t) => t.nodes.len().hash(&mut h),
        Instr::Hint { arena, .. } | Instr::HintOn { arena, .. } => arena.hash(&mut h),
        _ => {}
    }
    h.finish()
}

/// A program with the chain marks and the part ends its emission left.
type Marked = (LfmProgram, Vec<(Step, usize)>, Vec<usize>);

/// `f`'s program with the chain marks and the part ends its emission left.
fn marked(f: impl FnOnce() -> Result<LfmProgram, String>) -> Result<Marked, String> {
    use super::verify_stamps;
    use super::whir_chain::onechain_steps;
    let ((out, ends), _, _) = verify_stamps::record_with_census(|| {
        let _ = verify_stamps::take_part_ends();
        let (out, marks) = onechain_steps::record(f);
        (out.map(|p| (p, marks)), verify_stamps::take_part_ends())
    });
    let (program, marks) = out?;
    Ok((program, marks, ends))
}

/// The loop census of the default verifier's two levels over `plan`: level 1
/// emitted, built on the host as the verifier builds it, then level 2 over
/// its shape.
pub(crate) fn census_levels(
    plan: &super::whir_block::WhirBlockPlan,
) -> Result<Vec<(&'static str, LoopCensus)>, String> {
    use super::levels::{DEFAULT_BLOCK_LAST, LevelStop, build_level_bound, child_of, level_rounds};
    use super::wlfm::WlfmFamily;
    let (program, marks, ends) = marked(|| plan.closed_block_program())?;
    let one = loop_census(&program, &marks, &ends);
    drop(marks);
    let level1 = build_level_bound(
        program,
        WlfmFamily::B3,
        level_rounds(plan),
        true,
        (LevelStop::DEFAULT, 1),
        DEFAULT_BLOCK_LAST,
        Some(*plan.id()),
    )?;
    let child = child_of(plan, &level1);
    drop(level1);
    let (program, marks, ends) = marked(|| super::wlfm_leg::levels_leg_program(&child))?;
    let two = loop_census(&program, &marks, &ends);
    Ok(vec![("level 1", one), ("level 2", two)])
}
