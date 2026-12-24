//! The admission validator — release-mode, always on.
//!
//! The AIR checks per-op algebra and bus balance; this validator vouches for
//! the structural well-formedness below (`SOUNDNESS.md` §2; the reference
//! machine checks less, and only in dev builds).
//! Together: uniqueness + acyclicity + bounded multiplicities + balance ⇒
//! every read observes the unique written value.
//!
//! "Bounded multiplicities" is load-bearing and easy to lose: balance is a
//! *field* identity, so a send gated by `p − 1` subtracts a token, and a
//! subtract-then-re-add pair over one address keeps the count while changing
//! the value. Every check below that reads `program.instrs` is therefore
//! backed by one that reads the committed `program.groups` directly — the
//! groups are what the AIR sees, and the two are joined by nothing but the
//! emitter.
//!
//! The compiler's invariant panics are tripwires; this validator is the gate.
//! There is no off-switch, and there must never be one.

use std::collections::{HashMap, HashSet};

use math::field::traits::IsPrimeField;

use crate::tables::types::{FE, GoldilocksField};

use super::compiler::{ColumnGroup, LfmColumnGroups, LfmProgram};
use super::instr::{Addr, ExtOp, Instr};
use super::layout;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LfmViolation {
    /// Check 1 — write-once uniqueness.
    DoubleWrite { addr: u64 },
    /// Check 2 — every read has a writer.
    ReadOfUnwritten { addr: u64 },
    /// Check 2 (range) — an address outside the allocated space.
    AddressOutOfRange { addr: u64 },
    /// Check 3 — acyclicity: an operand not strictly below its destination.
    CyclicRead { instr: usize, addr: u64 },
    /// Check 4 — a write's `mult` differs from the emitted read count.
    MultMismatch {
        addr: u64,
        expected: u64,
        found: u64,
    },
    /// Check 5 — opcode selectors not one-hot / flags not boolean on a real row.
    NonOneHotSelector { chip: &'static str, row: usize },
    /// Check 6 — nonzero data beyond the program length.
    DirtyPadding { chip: &'static str, row: usize },
    /// Check 7 — a `Hint` outside the declared arena schema.
    ArenaOutOfBounds { arena: u32, index: u32 },
    /// Check 9 — a multiplicity column outside the legal range.
    ///
    /// A multiplicity is a static read count: a small non-negative integer.
    /// The field is not ordered, so nothing about `Multiplicity::Column` stops
    /// a preprocessed mult from holding `p − 1`, which the bus reads as `−1` —
    /// a **negative** send. That is the one shape the LogUp count argument
    /// cannot see: a negative ghost send cancels an honest write and a
    /// positive one replaces it at the same address, leaving the token count
    /// exactly balanced while the cell's value is prover-chosen. Surplus
    /// *positive* sends are already denied by the count (they have no matching
    /// receive); this check is what denies the negative half.
    MultOutOfRange {
        chip: &'static str,
        row: usize,
        col: usize,
        mult: u64,
        bound: u64,
    },
    /// Cross-check — group shape does not match the instruction partition.
    GroupShapeMismatch { chip: &'static str },
    /// Check 10 — a `B3L_HEAD` instruction row whose tag is not its ordinal + 1,
    /// whose IV flag is not a bit, whose `block_len` exceeds 64 or `flags` a
    /// byte, or whose mode leaves a placeholder nonzero.
    MalformedB3lRow { row: usize },
    /// Check 11 — a `LEAN_CAP` instruction row out of shape: tables not
    /// tagged `0, 1, …` in order, a table's indices not `0, 1, …`, or a
    /// handle write off a table's first row. `(tag, index)` is what a read
    /// looks a word up by, so two rows sharing it would let a prover answer
    /// a read from either.
    MalformedCapRow { row: usize },
    /// Check 11 — cap tables or reads in a program with no lean compression:
    /// only the lean tables prove them, and a program without compressions
    /// has none.
    CapWithoutLeanTables,
    /// Check 10 — an `Instr::B2l` naming a digest length other than the
    /// build's: `B2L_HEAD`'s IV constraint enforces the build's alone and the
    /// compiled rows carry no length, so the instruction and the proof would
    /// name different hashes.
    B2lOffSuiteLength { outlen: u8 },
    /// Check 12 — an extension `Div` whose quotient is read while its
    /// numerator is not a nonzero constant. XALU constrains `b · out = a`, so
    /// at `a = b = 0` every `out` satisfies the row: the quotient is the
    /// prover's choice. A divisor that can be 0 takes `a · ediv(1, b)`
    /// (`whir_block::emit_share`), where `b = 0` has no assignment, and an
    /// assertion (`assert_eq_ext`) never reads its quotient.
    FreeQuotientRead { instr: usize },
    /// Witness multiplicities (`check_witness_mult`): an instruction writes
    /// the sink, address 0.
    SinkWritten,
    /// Witness multiplicities (`check_witness_mult`): a nonzero address in two
    /// send slots that can carry a count.
    DoubleSendSlot {
        chip: &'static str,
        row: usize,
        addr: u64,
    },
}

pub fn validate(program: &LfmProgram) -> Result<(), LfmViolation> {
    check_writes_and_reads(program)?;
    check_multiplicities(program)?;
    check_arenas(program)?;
    check_groups(program)?;
    check_quotients(program)?;
    Ok(())
}

/// [`validate`]'s five checks at once, each on a thread of its own: the same
/// checks over the same program, so the same verdict. Of several failures,
/// the one [`validate`] reports, the earliest check's in its order, is the
/// answer (every check runs to its end; none is skipped).
pub fn validate_at_once(program: &LfmProgram) -> Result<(), LfmViolation> {
    type Check = fn(&LfmProgram) -> Result<(), LfmViolation>;
    const CHECKS: [Check; 5] = [
        check_writes_and_reads,
        check_multiplicities,
        check_arenas,
        check_groups,
        check_quotients,
    ];
    let verdicts: Vec<Result<(), LfmViolation>> = std::thread::scope(|scope| {
        let others: Vec<_> = CHECKS[1..]
            .iter()
            .map(|&check| scope.spawn(move || check(program)))
            .collect();
        let mut out = vec![CHECKS[0](program)];
        for handle in others {
            // A check's panic is the panic it would be in series.
            out.push(
                handle
                    .join()
                    .unwrap_or_else(|e| std::panic::resume_unwind(e)),
            );
        }
        out
    });
    verdicts.into_iter().collect()
}

/// Checks 1–3: uniqueness, read-has-writer, acyclicity.
fn check_writes_and_reads(program: &LfmProgram) -> Result<(), LfmViolation> {
    let n = program.num_addrs as usize;
    let mut written = vec![false; n];
    let mut writes = Vec::new();
    for instr in &program.instrs {
        writes.clear();
        instr.writes_into(&mut writes);
        for &Addr(w) in &writes {
            let slot = written
                .get_mut(w as usize)
                .ok_or(LfmViolation::AddressOutOfRange { addr: w })?;
            if *slot {
                return Err(LfmViolation::DoubleWrite { addr: w });
            }
            *slot = true;
        }
    }
    let mut reads = Vec::new();
    for (idx, instr) in program.instrs.iter().enumerate() {
        writes.clear();
        instr.writes_into(&mut writes);
        let min_write = writes.iter().map(|a| a.0).min();
        reads.clear();
        instr.reads_into(&mut reads);
        for &Addr(r) in &reads {
            if !*written
                .get(r as usize)
                .ok_or(LfmViolation::AddressOutOfRange { addr: r })?
            {
                return Err(LfmViolation::ReadOfUnwritten { addr: r });
            }
            if let Some(w) = min_write
                && r >= w
            {
                return Err(LfmViolation::CyclicRead {
                    instr: idx,
                    addr: r,
                });
            }
        }
    }
    Ok(())
}

/// Check 4's independent recount of every address's reads.
///
/// A prove recounts in a table indexed by address (`Dense`); the hash map
/// (`Map`) stays as the tests' oracle. The same counts, so the same verdict
/// and the same first violation; only the time differs. The map was ≈ 0.8 s
/// of a 1.2 s node emission (laptop instrument `node_emit_timing_tests`), and
/// on the box the dense recount took the median block's recursion down 0.27 s
/// and the tree verify from 7.96 to 3.77 s.
///
/// `Dense` holds one count per allocated address. Check 1 runs first and
/// refuses any read or write outside `0..num_addrs`, so every read it counts is
/// in range; a read past the table would be a program check 1 already refused,
/// and a write past it reads zero, as the map's missing entry does.
enum ReadCounts {
    Map(HashMap<Addr, u64>),
    Dense(Vec<u64>),
}

impl ReadCounts {
    fn of(program: &LfmProgram, dense: bool) -> Self {
        if dense {
            let mut counts = vec![0u64; program.num_addrs as usize];
            let mut reads = Vec::new();
            for instr in &program.instrs {
                reads.clear();
                instr.reads_into(&mut reads);
                for Addr(r) in &reads {
                    if let Some(c) = counts.get_mut(*r as usize) {
                        *c += 1;
                    }
                }
            }
            Self::Dense(counts)
        } else {
            let mut counts: HashMap<Addr, u64> = HashMap::new();
            for instr in &program.instrs {
                for r in instr.reads() {
                    *counts.entry(r).or_insert(0) += 1;
                }
            }
            Self::Map(counts)
        }
    }

    fn get(&self, addr: Addr) -> u64 {
        match self {
            Self::Map(m) => m.get(&addr).copied().unwrap_or(0),
            Self::Dense(v) => v.get(addr.0 as usize).copied().unwrap_or(0),
        }
    }
}

/// Check 4: every write's `mult` equals an independent recount of its reads.
fn check_multiplicities(program: &LfmProgram) -> Result<(), LfmViolation> {
    check_multiplicities_with(program, true)
}

/// [`check_multiplicities`] with the recount's form named.
fn check_multiplicities_with(program: &LfmProgram, dense: bool) -> Result<(), LfmViolation> {
    let counts = ReadCounts::of(program, dense);
    let check = |addr: Addr, found: u64| -> Result<(), LfmViolation> {
        let expected = counts.get(addr);
        if expected != found {
            return Err(LfmViolation::MultMismatch {
                addr: addr.0,
                expected,
                found,
            });
        }
        Ok(())
    };
    let mut check = check;
    for instr in &program.instrs {
        check_instr_multiplicities(instr, &mut check)?;
    }
    Ok(())
}

/// Check 4 on one instruction: `check` on each written cell and its
/// multiplicity.
pub(crate) fn check_instr_multiplicities(
    instr: &Instr,
    check: &mut impl FnMut(Addr, u64) -> Result<(), LfmViolation>,
) -> Result<(), LfmViolation> {
    match instr {
        Instr::Const { out, mult, .. }
        | Instr::BaseAlu { out, mult, .. }
        | Instr::ExtAlu { out, mult, .. }
        | Instr::Hint { out, mult, .. }
        | Instr::Pack { out, mult, .. } => check(*out, *mult)?,
        Instr::Unpack { outs, mults, .. } => {
            for i in 0..4 {
                check(outs[i], mults[i])?;
            }
        }
        Instr::Select {
            out_l,
            out_r,
            mult_l,
            mult_r,
            ..
        } => {
            check(*out_l, *mult_l)?;
            check(*out_r, *mult_r)?;
        }
        Instr::Mux { out, mult, .. } | Instr::CapRead { out, mult, .. } => check(*out, *mult)?,
        Instr::CapTable(t) => check(t.handle, t.handle_mult)?,
        Instr::BitDec { bits, halves, .. } => {
            for (addr, mult) in bits {
                check(*addr, *mult)?;
            }
            for (addr, mult) in halves.iter().flatten() {
                check(*addr, *mult)?;
            }
        }
        Instr::B3l(k) => {
            for i in 0..layout::b3l::DIGEST_WORDS {
                check(k.outs[i], k.mults[i])?;
            }
            if let Some(rev) = &k.rev {
                for i in 0..layout::b3l::DIGEST_WORDS {
                    check(rev.outs[i], rev.mults[i])?;
                }
            }
        }
        Instr::B2l(k) => {
            for i in 0..4 {
                check(k.outs[i], k.mults[i])?;
            }
            if let Some((a, m)) = k.tail {
                check(a, m)?;
            }
            if let Some(rev) = &k.rev {
                for i in 0..2 {
                    check(rev.outs[i], rev.mults[i])?;
                }
            }
        }
        Instr::Public { .. } => {}
    }
    Ok(())
}

/// Check 7: arena discipline.
fn check_arenas(program: &LfmProgram) -> Result<(), LfmViolation> {
    let lens = &program.arena_schema.lens;
    for instr in &program.instrs {
        let Instr::Hint { arena, index, .. } = instr else {
            continue;
        };
        let ok = lens.get(*arena as usize).is_some_and(|&len| *index < len);
        if !ok {
            return Err(LfmViolation::ArenaOutOfBounds {
                arena: *arena,
                index: *index,
            });
        }
    }
    Ok(())
}

/// Check 12: no extension quotient that 0/0 leaves free is read
/// ([`LfmViolation::FreeQuotientRead`]). A `Div` passes when nothing reads
/// its output (`mult` 0, held to the read count by check 4) or when its
/// numerator is a nonzero constant, where `b · out = a ≠ 0` forces `b ≠ 0`
/// and so `out = a / b`.
fn check_quotients(program: &LfmProgram) -> Result<(), LfmViolation> {
    let nonzero: HashSet<u64> = program
        .instrs
        .iter()
        .filter_map(|instr| match instr {
            Instr::Const { out, value, .. } if value.iter().any(|v| *v != FE::zero()) => {
                Some(out.0)
            }
            _ => None,
        })
        .collect();
    for (idx, instr) in program.instrs.iter().enumerate() {
        if let Instr::ExtAlu {
            op: ExtOp::Div,
            a,
            mult,
            ..
        } = instr
            && *mult != 0
            && !nonzero.contains(&a.0)
        {
            return Err(LfmViolation::FreeQuotientRead { instr: idx });
        }
    }
    Ok(())
}

fn is_bool(v: &FE) -> bool {
    *v == FE::zero() || *v == FE::one()
}

/// Checks 5–6 on the emitted column groups: selector one-hot-ness on real
/// rows, all-zero padding beyond the program length — plus the shape
/// cross-check against the instruction partition.
fn check_groups(program: &LfmProgram) -> Result<(), LfmViolation> {
    for i in &program.instrs {
        if let Instr::B2l(k) = i
            && usize::from(k.outlen) != super::b3l_tables::b2l_outlen()
        {
            return Err(LfmViolation::B2lOffSuiteLength { outlen: k.outlen });
        }
    }
    let g = &program.groups;
    check_group_shapes(g, &program.instrs)?;
    check_rows(
        g,
        RowStarts::WHOLE,
        g.b3l.real_rows > 0 || g.b2l.real_rows > 0,
    )?;

    // Padding: everything beyond the real rows is zero.
    for (chip, group) in [
        ("LFM_CONST", &g.const_),
        ("LFM_BALU", &g.balu),
        ("LFM_XALU", &g.xalu),
        ("LFM_SELECT", &g.select),
        ("LFM_BITDEC", &g.bitdec),
        ("LFM_LANES", &g.lanes),
        ("LFM_HINT", &g.hint),
        ("LFM_PUBLIC", &g.public),
        ("B3L_HEAD", &g.b3l),
        ("LEAN_MUX", &g.mux),
        ("LEAN_CAP", &g.cap),
        ("LEAN_CAP_READ", &g.cap_read),
        ("B2L_HEAD", &g.b2l),
    ] {
        for row in group.real_rows..group.padded_rows {
            for col in 0..group.width {
                if *group.at(row, col) != FE::zero() {
                    return Err(LfmViolation::DirtyPadding { chip, row });
                }
            }
        }
    }

    check_mult_ranges(g)?;
    Ok(())
}

/// The cross-check of `g`'s real rows against the instruction partition of
/// `instrs`, the instructions they were emitted from.
pub(crate) fn check_group_shapes(
    g: &LfmColumnGroups,
    instrs: &[Instr],
) -> Result<(), LfmViolation> {
    let chip_real = |chip: &'static str, group: &ColumnGroup, count: usize| {
        if group.real_rows == count {
            Ok(())
        } else {
            Err(LfmViolation::GroupShapeMismatch { chip })
        }
    };
    let counts = partition_counts(instrs);
    chip_real("LFM_CONST", &g.const_, counts.const_)?;
    chip_real("LFM_BALU", &g.balu, counts.balu)?;
    chip_real("LFM_XALU", &g.xalu, counts.xalu)?;
    chip_real("LFM_SELECT", &g.select, counts.select)?;
    chip_real("LFM_BITDEC", &g.bitdec, counts.bitdec)?;
    chip_real("LFM_LANES", &g.lanes, counts.lanes)?;
    chip_real("LFM_HINT", &g.hint, counts.hint)?;
    chip_real("LFM_PUBLIC", &g.public, counts.public)?;
    chip_real("B3L_HEAD", &g.b3l, counts.b3l)?;
    chip_real("LEAN_MUX", &g.mux, counts.mux)?;
    chip_real("LEAN_CAP", &g.cap, counts.cap)?;
    chip_real("LEAN_CAP_READ", &g.cap_read, counts.cap_read)?;
    chip_real("B2L_HEAD", &g.b2l, counts.b2l)?;
    Ok(())
}

/// Where a part of a program's rows start in the whole program's: the
/// ordinal of its first `B3L_HEAD` row, and of its first `LEAN_CAP` row and
/// the tag its first cap table takes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RowStarts {
    pub(crate) b3l: usize,
    /// The ordinal of the part's first `B2L_HEAD` row.
    pub(crate) b2l: usize,
    pub(crate) cap_row: usize,
    pub(crate) cap_tag: u64,
}

impl RowStarts {
    /// A whole program's: every row from the first.
    pub(crate) const WHOLE: Self = Self {
        b3l: 0,
        b2l: 0,
        cap_row: 0,
        cap_tag: 0,
    };
}

/// Check 5 (selectors one-hot, real flags 1) and checks 10 and 11 on the
/// real rows of `g`, a whole program's or a part's whose rows start at
/// `starts`, in a program that has lean compressions when `lean_tables`.
pub(crate) fn check_rows(
    g: &LfmColumnGroups,
    starts: RowStarts,
    lean_tables: bool,
) -> Result<(), LfmViolation> {
    // Selector one-hot / is_real flags on real rows.
    one_hot(
        &g.balu,
        "LFM_BALU",
        layout::balu::SEL_ADD,
        layout::balu::NUM_SELECTORS,
    )?;
    one_hot(
        &g.xalu,
        "LFM_XALU",
        layout::xalu::SEL_ADD,
        layout::xalu::NUM_SELECTORS,
    )?;
    one_hot(&g.lanes, "LFM_LANES", layout::lanes::MODE_PACK, 2)?;
    flag_is_one(&g.select, "LFM_SELECT", layout::select::IS_REAL)?;
    flag_is_one(&g.bitdec, "LFM_BITDEC", layout::bitdec::IS_REAL)?;
    flag_is_one(&g.public, "LFM_PUBLIC", layout::public::IS_REAL)?;
    flag_is_one(&g.mux, "LEAN_MUX", layout::mux::IS_REAL)?;
    flag_is_one(&g.cap, "LEAN_CAP", layout::cap::IS_REAL)?;
    flag_is_one(&g.cap_read, "LEAN_CAP_READ", layout::cap_read::IS_REAL)?;
    check_b3l_rows(&g.b3l, starts.b3l)?;
    check_b2l_rows(&g.b2l, starts.b2l)?;
    check_cap_rows(g, starts, lean_tables)?;
    Ok(())
}

/// The hard ceiling on any multiplicity, independent of the per-chip
/// accounting below and of how that accounting might drift: `2^32`. Under it no
/// multiplicity can reach the half of the field the bus reads as negative, and
/// no sum of them over a program of any buildable size can wrap the modulus —
/// which is what the LogUp argument needs in order to mean what it says.
const MULT_HARD_CAP: u64 = 1 << 32;

/// The largest value a multiplicity may legally take.
///
/// A multiplicity is the number of times its cell is read, so it cannot exceed
/// the number of reads the *whole program* emits — which is bounded by the
/// committed row counts times the per-chip count of `LfmMem` receivers. Those
/// counts mirror `chips::*::bus_interactions`; over-counting only widens an
/// upper bound (safe), under-counting would reject honest programs, so where
/// two receivers are mutually exclusive the count rounds up.
fn mult_bound(g: &LfmColumnGroups) -> u64 {
    mult_bound_of_rows(&g.as_array().map(|group| group.real_rows))
}

/// [`mult_bound`] from each chip's real rows alone, in
/// [`LfmColumnGroups::as_array`]'s order: all it reads.
pub(crate) fn mult_bound_of_rows(rows: &[usize; super::compiler::NUM_CHIPS]) -> u64 {
    use super::compiler::chip;
    let receives_per_row: [(usize, u64); super::compiler::NUM_CHIPS] = [
        (chip::CONST, 0),  // reads nothing
        (chip::BALU, 3),   // A, B, C
        (chip::XALU, 3),   // A, B, C
        (chip::SELECT, 3), // BIT, IN_L, IN_R
        (chip::BITDEC, 1), // IN
        (chip::LANES, 5),  // the word (Unpack) or the four lanes (Pack)
        (chip::HINT, 0),   // reads nothing
        (chip::PUBLIC, 1), // the published cell
        (
            chip::B3L,
            (layout::b3l::DIGEST_WORDS + layout::b3l::LANE_WORDS) as u64,
        ), // h | the block
        (chip::MUX, 3),    // BIT, IN_L, IN_R
        (chip::CAP, 1),    // the node
        (chip::CAP_READ, 2), // the handle, the index
        (chip::B2L, 13),   // h (4) | the block (8) | the data-counter word
    ];
    let reads = receives_per_row.iter().fold(0u64, |acc, &(c, per_row)| {
        acc.saturating_add((rows[c] as u64).saturating_mul(per_row))
    });
    reads.min(MULT_HARD_CAP - 1)
}

/// Every preprocessed column that gates an `LfmMem` **send** — i.e. every
/// write multiplicity — per chip, mirroring `chips::*::bus_interactions`.
///
/// `LFM_PUBLIC` contributes none: it only receives, gated by `IS_REAL`, which
/// check 5 pins to 1. Every other receive gate is likewise a selector already
/// pinned to `{0,1}` on real rows by check 5 and to 0 on padding rows by
/// check 6 — the send gates listed here are the only unbounded ones.
pub(crate) fn mult_columns(g: &LfmColumnGroups) -> Vec<(&'static str, &ColumnGroup, Vec<usize>)> {
    use layout::{balu, bitdec, const_, hint, lanes, select, xalu};
    vec![
        ("LFM_CONST", &g.const_, vec![const_::MULT]),
        ("LFM_BALU", &g.balu, vec![balu::MULT]),
        ("LFM_XALU", &g.xalu, vec![xalu::MULT]),
        (
            "LFM_SELECT",
            &g.select,
            vec![select::MULT_L, select::MULT_R],
        ),
        ("LEAN_MUX", &g.mux, vec![layout::mux::MULT]),
        ("LEAN_CAP", &g.cap, vec![layout::cap::H_MULT]),
        ("LEAN_CAP_READ", &g.cap_read, vec![layout::cap_read::MULT]),
        (
            "LFM_BITDEC",
            &g.bitdec,
            (0..bitdec::NUM_BITS)
                .map(bitdec::bit_mult)
                .chain([bitdec::HALF0_MULT, bitdec::HALF1_MULT])
                .collect(),
        ),
        (
            "LFM_LANES",
            &g.lanes,
            (0..4)
                .map(|i| lanes::LANE_MULT0 + i)
                .chain([lanes::WORD_MULT])
                .collect(),
        ),
        ("LFM_HINT", &g.hint, vec![hint::MULT]),
        (
            "B3L_HEAD",
            &g.b3l,
            (0..layout::b3l::DIGEST_WORDS)
                .map(layout::b3l::ocnt)
                .chain((0..layout::b3l::DIGEST_WORDS).map(layout::b3l::rcnt))
                .collect(),
        ),
        ("B2L_HEAD", &g.b2l, {
            use super::blake2b_lean::head as h;
            (0..4)
                .map(|j| h::OCNT + j)
                .chain([h::TCNT, h::RCNT, h::RCNT + 1])
                .collect()
        }),
    ]
}

/// Check 10 for `B2L_HEAD`'s instruction rows: real, tagged by ordinal (the
/// tag binds a head row to its twelve round rows), exactly one block mode per
/// 64-byte half (the memory reads that bind the block are gated by those
/// flags: a half with no mode would hash bytes no read binds), boolean `IVF`
/// and `FINAL`, no chaining-value words under the IV, no third or fourth
/// word under a felt half, and a boolean data-counter flag `CTR` whose row
/// has a zero `V12` and a transition `DT < 2^32` (the head adds `V12` to the
/// data-counter's `v12` bytes, and its carry analysis needs `DT < 2^32`), or,
/// off it, a zero counter address and transition. `group` holds the rows from
/// the program's row `first` on.
fn check_b2l_rows(group: &ColumnGroup, first: usize) -> Result<(), LfmViolation> {
    use super::blake2b_lean::head as h;
    const CHIP: &str = "B2L_HEAD";
    let at = |row: usize, col: usize| GoldilocksField::canonical(group.at(row, col).value());
    flag_is_one(group, CHIP, h::MU)?;
    for local in 0..group.real_rows {
        let row = first + local;
        let bad = || LfmViolation::MalformedB3lRow { row };
        if at(local, h::TAG) != layout::b3l::tag_for_row(row) {
            return Err(bad());
        }
        let iv = at(local, h::IVF);
        if iv > 1 || at(local, h::FINAL) > 1 {
            return Err(bad());
        }
        if iv == 1 && (0..4).any(|w| at(local, h::HADDR + w) != 0) {
            return Err(bad());
        }
        for k in 0..2 {
            let (lanes, felts) = (at(local, h::LANES + k), at(local, h::FELTS + k));
            if lanes > 1 || felts > 1 || lanes + felts != 1 {
                return Err(bad());
            }
            if felts == 1 && (2..4).any(|w| at(local, h::MADDR + 4 * k + w) != 0) {
                return Err(bad());
            }
        }
        let ctr_ok = match at(local, h::CTR) {
            0 => at(local, h::CADDR) == 0 && at(local, h::DT) == 0,
            1 => at(local, h::V12) == 0 && at(local, h::V12 + 1) == 0 && at(local, h::DT) < 1 << 32,
            _ => false,
        };
        if !ctr_ok {
            return Err(bad());
        }
    }
    Ok(())
}

/// Check 10 — `B3L_HEAD`'s instruction rows: real, tagged by ordinal, one
/// block mode, a boolean IV flag, a `block_len` of at most 64 and a one-byte
/// `flags`, and the placeholders a mode leaves at zero (no chaining-value
/// words under the IV, no third or fourth block word under a felt block).
///
/// The tag is what binds a head row to its seven round rows on the round
/// chain: two equal tags would let a prover swap two compressions' round
/// rows. It is the row
/// ordinal + 1 by construction ([`layout::b3l::tag_for_row`]); this is what
/// makes that a checked property of the program. `group` holds the rows
/// from the program's row `first` on.
fn check_b3l_rows(group: &ColumnGroup, first: usize) -> Result<(), LfmViolation> {
    use layout::b3l as l;
    const CHIP: &str = "B3L_HEAD";
    let at = |row: usize, col: usize| GoldilocksField::canonical(group.at(row, col).value());
    flag_is_one(group, CHIP, l::MU)?;
    one_hot(group, CHIP, l::MLANES, 2)?;
    for local in 0..group.real_rows {
        let row = first + local;
        let bad = || LfmViolation::MalformedB3lRow { row };
        let at = |_: usize, col: usize| at(local, col);
        if at(row, l::TAG) != l::tag_for_row(row) {
            return Err(bad());
        }
        let iv = at(row, l::IVF);
        if iv > 1 || at(row, l::BLEN) > crypto::hash::blake3::chain::BLOCK_LEN as u64 {
            return Err(bad());
        }
        if at(row, l::FLAGS) > 0xFF {
            return Err(bad());
        }
        if iv == 1 && (0..l::DIGEST_WORDS).any(|w| at(row, l::haddr(w)) != 0) {
            return Err(bad());
        }
        if at(row, l::MFELTS) == 1
            && (l::FELT_WORDS..l::LANE_WORDS).any(|w| at(row, l::maddr(w)) != 0)
        {
            return Err(bad());
        }
    }
    Ok(())
}

/// Check 11 — `LEAN_CAP`'s instruction rows, read from the committed columns
/// (whatever the instruction list says): tables tagged `0, 1, …` in row order,
/// each table's rows indexed `0, 1, …`, at most `2^32` nodes a table, the
/// handle's write on a table's index-0 row only. So `(tag, index)` is unique
/// to a row. And cap rows only beside lean compressions (`lean_tables`: the
/// program has them). `g` holds the rows from `starts` on.
fn check_cap_rows(
    g: &LfmColumnGroups,
    starts: RowStarts,
    lean_tables: bool,
) -> Result<(), LfmViolation> {
    use layout::cap as l;
    if (g.cap.real_rows > 0 || g.cap_read.real_rows > 0) && !lean_tables {
        return Err(LfmViolation::CapWithoutLeanTables);
    }
    let at = |row: usize, col: usize| GoldilocksField::canonical(g.cap.at(row, col).value());
    // A part's rows open on a table's first row, tagged by the tables before.
    let (mut tag, mut index) = (starts.cap_tag, 0u64);
    for local in 0..g.cap.real_rows {
        let row = starts.cap_row + local;
        let bad = || LfmViolation::MalformedCapRow { row };
        let at = |_: usize, col: usize| at(local, col);
        let (t, i) = (at(row, l::TAG), at(row, l::INDEX));
        if local > 0 && i == 0 {
            // A new table: the next tag.
            tag += 1;
            index = 0;
        }
        if t != tag || i != index || i >= 1 << 32 {
            return Err(bad());
        }
        if i != 0 && (at(row, l::H_ADDR) != 0 || at(row, l::H_MULT) != 0) {
            return Err(bad());
        }
        index += 1;
    }
    Ok(())
}

/// Check 9: every multiplicity column of every group holds a canonically
/// small non-negative integer.
///
/// This is the one check on this list that is deliberately
/// **instrs-independent**. Checks 1–4 reach the committed columns only through
/// `program.instrs`, so any slot the `Instr` accessors do not expose is
/// invisible to them while still being emitted onto the bus, and the two
/// objects are joined by nothing but the emitter. Reading the committed
/// columns directly is what makes this hold whatever the instruction list
/// claims — and a field-negative multiplicity, the shape the LogUp count
/// argument cannot see (see [`LfmViolation::MultOutOfRange`]), is a canonical
/// value near `p` and dies here.
///
/// Padding rows are skipped: check 6 already pins them to all-zero.
fn check_mult_ranges(g: &LfmColumnGroups) -> Result<(), LfmViolation> {
    check_mult_ranges_under(g, mult_bound(g))
}

/// [`check_mult_ranges`] under the bound `bound`, the whole program's
/// ([`mult_bound`]), on `g`, the program's rows or a part's.
pub(crate) fn check_mult_ranges_under(g: &LfmColumnGroups, bound: u64) -> Result<(), LfmViolation> {
    for (chip, group, cols) in mult_columns(g) {
        for row in 0..group.real_rows {
            for &col in &cols {
                let mult = GoldilocksField::canonical(group.at(row, col).value());
                if mult > bound {
                    return Err(LfmViolation::MultOutOfRange {
                        chip,
                        row,
                        col,
                        mult,
                        bound,
                    });
                }
            }
        }
    }
    Ok(())
}

fn one_hot(
    group: &ColumnGroup,
    chip: &'static str,
    first_sel: usize,
    num_sels: usize,
) -> Result<(), LfmViolation> {
    for row in 0..group.real_rows {
        let mut ones = 0usize;
        for s in 0..num_sels {
            let v = group.at(row, first_sel + s);
            if !is_bool(v) {
                return Err(LfmViolation::NonOneHotSelector { chip, row });
            }
            if *v == FE::one() {
                ones += 1;
            }
        }
        if ones != 1 {
            return Err(LfmViolation::NonOneHotSelector { chip, row });
        }
    }
    Ok(())
}

fn flag_is_one(group: &ColumnGroup, chip: &'static str, col: usize) -> Result<(), LfmViolation> {
    for row in 0..group.real_rows {
        if *group.at(row, col) != FE::one() {
            return Err(LfmViolation::NonOneHotSelector { chip, row });
        }
    }
    Ok(())
}

pub(crate) struct PartitionCounts {
    const_: usize,
    balu: usize,
    xalu: usize,
    select: usize,
    bitdec: usize,
    lanes: usize,
    hint: usize,
    public: usize,
    b3l: usize,
    mux: usize,
    /// `LEAN_CAP` rows: one a node of every cap table.
    cap: usize,
    cap_read: usize,
    b2l: usize,
}

fn partition_counts(instrs: &[Instr]) -> PartitionCounts {
    let mut c = PartitionCounts {
        const_: 0,
        balu: 0,
        xalu: 0,
        select: 0,
        bitdec: 0,
        lanes: 0,
        hint: 0,
        public: 0,
        b3l: 0,
        mux: 0,
        cap: 0,
        cap_read: 0,
        b2l: 0,
    };
    for i in instrs {
        match i {
            Instr::Const { .. } => c.const_ += 1,
            Instr::BaseAlu { .. } => c.balu += 1,
            Instr::ExtAlu { .. } => c.xalu += 1,
            Instr::Select { .. } => c.select += 1,
            Instr::BitDec { .. } => c.bitdec += 1,
            Instr::B3l(_) => c.b3l += 1,
            Instr::B2l(_) => c.b2l += 1,
            Instr::Mux { .. } => c.mux += 1,
            Instr::CapTable(t) => c.cap += t.nodes.len(),
            Instr::CapRead { .. } => c.cap_read += 1,
            Instr::Pack { .. } | Instr::Unpack { .. } => c.lanes += 1,
            Instr::Hint { .. } => c.hint += 1,
            Instr::Public { .. } => c.public += 1,
        }
    }
    c
}

/// ★ The premises witness multiplicities add ([`super::wlfm::WlfmLevers::witness_mult`],
/// `SOUNDNESS.md` §8). With the send counts the prover's, a send SLOT (a row's
/// send address column, the address preprocessed) can carry any count, so:
///
/// - **(Z) the sink**: no instruction writes address 0 (the builder reserves it,
///   [`super::builder::LfmBuilder::with_witness_mult`]); check 2 then refuses
///   every read of it. Padding rows and absent slots (a compression with no
///   reversed digest, a decomposition with no halves, a cap table's rows after
///   its first) all carry address 0, so whatever they send lands where no one
///   reads.
/// - **(U′) one send slot an address**: over EVERY row of every group, padding
///   included, each nonzero address sits in at most one send slot that can
///   carry a count. `LFM_LANES`' word slot counts on Pack rows only and its lane
///   slots on Unpack rows only: its gates ([`super::chips::lanes::LanesConstraints`])
///   zero the counts elsewhere, where the same columns are receive addresses.
///
/// Then a forged read of `a` (value `v ≠ W(a)`) is a receive token
/// `(a, v)` that no send can match: the one slot at `a` sends `W(a)`, and its
/// count is the number of reads of `(a, W(a))`. At the sink only each token's
/// total count is forced to zero (two padding slots sending one token with +1
/// and −1 balance): no instruction reads it, so nothing more is needed.
/// `B2L_HEAD` (the 160-bit suite's) is counted as `B3L_HEAD` is.
pub fn check_witness_mult(program: &LfmProgram) -> Result<(), LfmViolation> {
    let mut writes = Vec::new();
    for instr in &program.instrs {
        writes.clear();
        instr.writes_into(&mut writes);
        if writes.contains(&Addr(0)) {
            return Err(LfmViolation::SinkWritten);
        }
    }
    let g = &program.groups;
    let n = program.num_addrs as usize;
    let mut seen = vec![false; n];
    for (chip, group, slots) in send_slots(g) {
        for row in 0..group.padded_rows {
            for &(addr_col, gate_col) in &slots {
                if let Some(gate) = gate_col
                    && *group.at(row, gate) != FE::one()
                {
                    continue;
                }
                let a = GoldilocksField::canonical(group.at(row, addr_col).value());
                if a == 0 {
                    continue;
                }
                let slot = seen
                    .get_mut(a as usize)
                    .ok_or(LfmViolation::AddressOutOfRange { addr: a })?;
                if *slot {
                    return Err(LfmViolation::DoubleSendSlot { chip, row, addr: a });
                }
                *slot = true;
            }
        }
    }
    Ok(())
}

/// A chip's name, its column group and its send slots: each `(address column, gate column)`.
pub(crate) type SendSlots<'a> = (&'static str, &'a ColumnGroup, Vec<(usize, Option<usize>)>);

/// Every chip's send-address columns, each with the column that must be 1 on a
/// row for the slot to carry a count there (`None`: every row), mirroring
/// `chips::*::bus_interactions` (the address columns of [`mult_columns`]).
pub(crate) fn send_slots(g: &LfmColumnGroups) -> Vec<SendSlots<'_>> {
    use layout::{balu, bitdec, cap, cap_read, const_, hint, lanes, mux, select, xalu};
    let all = |cols: &[usize]| cols.iter().map(|&c| (c, None)).collect::<Vec<_>>();
    vec![
        ("LFM_CONST", &g.const_, all(&[const_::ADDR])),
        ("LFM_BALU", &g.balu, all(&[balu::OUT_ADDR])),
        ("LFM_XALU", &g.xalu, all(&[xalu::OUT_ADDR])),
        (
            "LFM_SELECT",
            &g.select,
            all(&[select::OUTL_ADDR, select::OUTR_ADDR]),
        ),
        ("LEAN_MUX", &g.mux, all(&[mux::OUT_ADDR])),
        ("LEAN_CAP", &g.cap, all(&[cap::H_ADDR])),
        ("LEAN_CAP_READ", &g.cap_read, all(&[cap_read::OUT_ADDR])),
        (
            "LFM_BITDEC",
            &g.bitdec,
            all(&(0..bitdec::NUM_BITS)
                .map(bitdec::bit_addr)
                .chain([bitdec::HALF0_ADDR, bitdec::HALF1_ADDR])
                .collect::<Vec<_>>()),
        ),
        (
            "LFM_LANES",
            &g.lanes,
            std::iter::once((lanes::WORD_ADDR, Some(lanes::MODE_PACK)))
                .chain((0..4).map(|i| (lanes::LANE_ADDR0 + i, Some(lanes::MODE_UNPACK))))
                .collect(),
        ),
        ("LFM_HINT", &g.hint, all(&[hint::OUT_ADDR])),
        (
            "B3L_HEAD",
            &g.b3l,
            all(&(0..layout::b3l::DIGEST_WORDS)
                .map(layout::b3l::oaddr)
                .chain((0..layout::b3l::DIGEST_WORDS).map(layout::b3l::raddr))
                .collect::<Vec<_>>()),
        ),
        // The four output words, the tail word and the two reversed words: no column of these is
        // a receive address (the chip reads at HADDR, MADDR, CADDR), and an absent tail or
        // reversed digest keeps address 0.
        ("B2L_HEAD", &g.b2l, {
            use super::blake2b_lean::head as h;
            all(&(0..4)
                .map(|j| h::OADDR + j)
                .chain([h::TADDR, h::RADDR, h::RADDR + 1])
                .collect::<Vec<_>>())
        }),
    ]
}
