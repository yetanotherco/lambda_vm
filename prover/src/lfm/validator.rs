//! The registry-admission validator — release-mode, always on.
//!
//! A program digest enters the `LFM_REGISTRY` only after this passes. The
//! AIR checks per-op algebra and bus balance; the *registrar* vouches for the
//! structural well-formedness below, and this validator is what makes that
//! vouching real (the reference machine checks less, and only in dev builds).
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
//! The compiler's invariant panics are tripwires; this validator is the gate;
//! the registry is the record. There is no off-switch, and there must never
//! be one.

use std::collections::{HashMap, HashSet};

use math::field::traits::IsPrimeField;

use crate::tables::types::{FE, GoldilocksField};

use super::compiler::{ColumnGroup, LfmColumnGroups, LfmProgram};
use super::instr::{Addr, Instr};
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
    /// Check 4 — a `Compress` row whose spare output slots are not the
    /// documented placeholders.
    ///
    /// `Instr::writes()` reports only `outs[0]` for `Compress` (`instr.rs`),
    /// so checks 1 and 4 never see slots 1–2 — but `emit_column_groups` copies
    /// them into the committed group unconditionally and `chips::hash` sends
    /// all three slots. `instr.rs`'s field conventions call them "`Addr(0)`
    /// placeholders with `mults` fixed to 0"; this is what makes that a rule
    /// rather than a comment.
    CompressSlotNotPlaceholder { instr: usize },
    /// A program with both twelve-felt (`Hash`) and width-16 (`Hash16`)
    /// `LFM_HASH` rows: one chip proves one of the two, so the other half could
    /// never be proved. `instr` is the first row of the minority width met.
    MixedHashWidths { instr: usize },
    /// Check 5 — opcode selectors not one-hot / flags not boolean on a real row.
    NonOneHotSelector { chip: &'static str, row: usize },
    /// Check 6 — nonzero data beyond the program length.
    DirtyPadding { chip: &'static str, row: usize },
    /// Check 7 — a `Hint` outside the declared arena schema.
    ArenaOutOfBounds { arena: u32, index: u32 },
    /// Check 8 — two `LFM_KECCAK` rows carry the same tag.
    ///
    /// The tag is the only thing binding a permutation's request token to its
    /// reply token: with a duplicate, a prover can swap the two rows' output
    /// states and the `Keccak` bus still balances. This is not theoretical —
    /// `keccak_probe::duplicate_tag_output_swap_accepts_demonstrating_hazard`
    /// exhibits the forgery against the raw family. Tags are preprocessed
    /// program data, so this check is what makes them trustworthy.
    DuplicateKeccakTag { tag: (u64, u64) },
    /// Check 8 — a tag half at or above `2^32`, so it cannot equal the
    /// `DWordWL` timestamp any `KECCAK_RND` row carries.
    MalformedKeccakTag { row: usize },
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
}

pub fn validate(program: &LfmProgram) -> Result<(), LfmViolation> {
    check_writes_and_reads(program)?;
    check_multiplicities(program)?;
    check_arenas(program)?;
    check_groups(program)?;
    check_keccak_tags(&program.groups.keccak)?;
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
        |p: &LfmProgram| check_keccak_tags(&p.groups.keccak),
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

/// [`validate`]'s checks one by one, each with its seconds — an instrument
/// (`node_emit_timing_tests`), test-only.
#[cfg(test)]
pub(crate) fn validate_split(program: &LfmProgram) -> Vec<(&'static str, f64)> {
    let mut out = Vec::new();
    let mut time = |name: &'static str, f: &dyn Fn() -> Result<(), LfmViolation>| {
        let t = std::time::Instant::now();
        f().expect("the program is admissible");
        out.push((name, t.elapsed().as_secs_f64()));
    };
    time("writes_and_reads", &|| check_writes_and_reads(program));
    time("multiplicities (map)", &|| {
        check_multiplicities_with(program, false)
    });
    time("multiplicities (dense)", &|| {
        check_multiplicities_with(program, true)
    });
    time("arenas", &|| check_arenas(program));
    time("groups", &|| check_groups(program));
    time("keccak_tags", &|| check_keccak_tags(&program.groups.keccak));
    out
}

/// Check 8: `LFM_KECCAK` tags are well-formed and pairwise distinct.
///
/// Padding rows are skipped: their `IS_REAL` is zero, so they emit no bus
/// tokens and their all-zero tag binds nothing.
pub(crate) fn check_keccak_tags(group: &ColumnGroup) -> Result<(), LfmViolation> {
    let mut seen = HashSet::new();
    for row in 0..group.real_rows {
        let lo = GoldilocksField::canonical(group.at(row, layout::keccak::TAG_LO).value());
        let hi = GoldilocksField::canonical(group.at(row, layout::keccak::TAG_HI).value());
        if lo >= 1u64 << 32 || hi >= 1u64 << 32 {
            return Err(LfmViolation::MalformedKeccakTag { row });
        }
        if !seen.insert((lo, hi)) {
            return Err(LfmViolation::DuplicateKeccakTag { tag: (lo, hi) });
        }
    }
    Ok(())
}

/// Checks 1–3: uniqueness, read-has-writer, acyclicity.
fn check_writes_and_reads(program: &LfmProgram) -> Result<(), LfmViolation> {
    let n = program.num_addrs as usize;
    let mut written = vec![false; n];
    for instr in &program.instrs {
        for Addr(w) in instr.writes() {
            let slot = written
                .get_mut(w as usize)
                .ok_or(LfmViolation::AddressOutOfRange { addr: w })?;
            if *slot {
                return Err(LfmViolation::DoubleWrite { addr: w });
            }
            *slot = true;
        }
    }
    for (idx, instr) in program.instrs.iter().enumerate() {
        let min_write = instr.writes().iter().map(|a| a.0).min();
        // A `HintOn`'s bit is held to the same order as a read, though it is
        // not one (`Instr::schedule_reads_into`).
        for Addr(r) in instr.schedule_reads() {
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
    for (idx, instr) in program.instrs.iter().enumerate() {
        check_instr_multiplicities(idx, instr, program.hash16(), &mut check)?;
    }
    Ok(())
}

/// Check 4 on one instruction (`instrs[idx]` of a program whose hash rows
/// are width-16 when `hash16`): `check` on each written cell and its
/// multiplicity, and a one-output hash row's spare slots and the hash widths.
pub(crate) fn check_instr_multiplicities(
    idx: usize,
    instr: &Instr,
    hash16: bool,
    check: &mut impl FnMut(Addr, u64) -> Result<(), LfmViolation>,
) -> Result<(), LfmViolation> {
    match instr {
        Instr::Const { out, mult, .. }
        | Instr::BaseAlu { out, mult, .. }
        | Instr::ExtAlu { out, mult, .. }
        | Instr::Hint { out, mult, .. }
        | Instr::HintOn { out, mult, .. }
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
        Instr::Hash {
            mode,
            ins,
            outs,
            mults,
        } => {
            let num_outs = mode.num_output_cells();
            for i in 0..num_outs {
                check(outs[i], mults[i])?;
            }
            // A one-output row's spare slots are outside `writes()` and so
            // outside checks 1 and 4 — but they are inside the committed
            // group and inside the bus. Pin them to the placeholders
            // `instr.rs` documents, so "slot 0 only" is a checked property
            // of the program and not a convention the emitter happens to
            // follow.
            if mode.num_output_cells() == 1
                && (mults[1] != 0 || mults[2] != 0 || outs[1] != Addr(0) || outs[2] != Addr(0))
            {
                return Err(LfmViolation::CompressSlotNotPlaceholder { instr: idx });
            }
            // The same for the INPUT slots a mode does not read. A leaf row
            // reads one cell, so its second and third slots reach the bus as
            // addresses nothing receives; pinning them keeps "reads exactly
            // `num_input_cells`" a checked property too.
            if ins[mode.num_input_cells()..].iter().any(|a| *a != Addr(0)) {
                return Err(LfmViolation::CompressSlotNotPlaceholder { instr: idx });
            }
            if hash16 {
                return Err(LfmViolation::MixedHashWidths { instr: idx });
            }
        }
        Instr::Hash16(h) => {
            for i in 0..4 {
                check(h.outs[i], h.mults[i])?;
            }
            if !hash16 {
                return Err(LfmViolation::MixedHashWidths { instr: idx });
            }
        }
        Instr::KeccakF(k) => {
            for i in 0..layout::keccak::NUM_WORDS {
                check(k.outs[i], k.mults[i])?;
            }
            if let Some(rev) = &k.rev {
                for i in 0..layout::keccak::DIGEST_WORDS {
                    check(rev.outs[i], rev.mults[i])?;
                }
            }
        }
        Instr::Blake3(k) => {
            for i in 0..layout::blake3::OUT_WORDS {
                check(k.outs[i], k.mults[i])?;
            }
            if let Some(rev) = &k.rev {
                for i in 0..layout::blake3::DIGEST_WORDS {
                    check(rev.outs[i], rev.mults[i])?;
                }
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
        Instr::Public { .. } => {}
    }
    Ok(())
}

/// Check 7: arena discipline.
fn check_arenas(program: &LfmProgram) -> Result<(), LfmViolation> {
    let lens = &program.arena_schema.lens;
    for instr in &program.instrs {
        let (arena, indices) = match instr {
            Instr::Hint { arena, index, .. } => (arena, [Some(index), None]),
            Instr::HintOn {
                arena, index, alt, ..
            } => (arena, [Some(index), Some(alt)]),
            _ => continue,
        };
        for index in indices.into_iter().flatten() {
            let ok = lens.get(*arena as usize).is_some_and(|&len| *index < len);
            if !ok {
                return Err(LfmViolation::ArenaOutOfBounds {
                    arena: *arena,
                    index: *index,
                });
            }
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
    let g = &program.groups;
    check_group_shapes(g, &program.instrs)?;
    check_rows(g, program.hash16(), RowStarts::WHOLE, g.b3l.real_rows > 0)?;

    // Padding: everything beyond the real rows is zero.
    for (chip, group) in [
        ("LFM_CONST", &g.const_),
        ("LFM_BALU", &g.balu),
        ("LFM_XALU", &g.xalu),
        ("LFM_SELECT", &g.select),
        ("LFM_BITDEC", &g.bitdec),
        ("LFM_HASH", &g.hash),
        ("LFM_KECCAK", &g.keccak),
        ("LFM_BLAKE3", &g.blake3),
        ("LFM_LANES", &g.lanes),
        ("LFM_HINT", &g.hint),
        ("LFM_PUBLIC", &g.public),
        ("B3L_HEAD", &g.b3l),
        ("LEAN_MUX", &g.mux),
        ("LEAN_CAP", &g.cap),
        ("LEAN_CAP_READ", &g.cap_read),
    ] {
        for row in group.real_rows..group.padded_rows {
            for col in 0..group.width {
                if *group.at(row, col) != FE::zero() {
                    return Err(LfmViolation::DirtyPadding { chip, row });
                }
            }
        }
    }

    check_mult_ranges(g, program.hash16())?;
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
    chip_real("LFM_HASH", &g.hash, counts.hash)?;
    chip_real("LFM_KECCAK", &g.keccak, counts.keccak)?;
    chip_real("LFM_BLAKE3", &g.blake3, counts.blake3)?;
    chip_real("LFM_LANES", &g.lanes, counts.lanes)?;
    chip_real("LFM_HINT", &g.hint, counts.hint)?;
    chip_real("LFM_PUBLIC", &g.public, counts.public)?;
    chip_real("B3L_HEAD", &g.b3l, counts.b3l)?;
    chip_real("LEAN_MUX", &g.mux, counts.mux)?;
    chip_real("LEAN_CAP", &g.cap, counts.cap)?;
    chip_real("LEAN_CAP_READ", &g.cap_read, counts.cap_read)?;
    Ok(())
}

/// Where a part of a program's rows start in the whole program's: the
/// ordinal of its first `B3L_HEAD` row, and of its first `LEAN_CAP` row and
/// the tag its first cap table takes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RowStarts {
    pub(crate) b3l: usize,
    pub(crate) cap_row: usize,
    pub(crate) cap_tag: u64,
}

impl RowStarts {
    /// A whole program's: every row from the first.
    pub(crate) const WHOLE: Self = Self {
        b3l: 0,
        cap_row: 0,
        cap_tag: 0,
    };
}

/// Check 5 (selectors one-hot, real flags 1) and checks 10 and 11 on the
/// real rows of `g`, a whole program's or a part's whose rows start at
/// `starts`, in a program whose hash rows are width-16 when `hash16` and
/// that has lean compressions when `lean_tables`.
pub(crate) fn check_rows(
    g: &LfmColumnGroups,
    hash16: bool,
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
    if hash16 {
        // The width-16 socket has ONE mode, so its is-real flag is a flag.
        flag_is_one(&g.hash, "LFM_HASH", super::p1w16_socket::cols::IS_REAL)?;
    } else {
        one_hot(
            &g.hash,
            "LFM_HASH",
            layout::hash::MODE_C,
            layout::hash::NUM_SELECTORS,
        )?;
    }
    one_hot(&g.lanes, "LFM_LANES", layout::lanes::MODE_PACK, 2)?;
    one_hot(&g.keccak, "LFM_KECCAK", layout::keccak::MODE_PERM, 2)?;
    // `LFM_BLAKE3` has ONE mode, so its is-real flag is a flag rather than a
    // one-hot run — the same shape `LFM_SELECT` and `LFM_BITDEC` have. The AIR
    // keeps its own ungated `IS_BIT(MU)` belt-over-suspenders; this is what
    // makes MU = 1 on every real row a checked property of the program.
    flag_is_one(&g.blake3, "LFM_BLAKE3", layout::blake3::MU)?;
    flag_is_one(&g.select, "LFM_SELECT", layout::select::IS_REAL)?;
    flag_is_one(&g.bitdec, "LFM_BITDEC", layout::bitdec::IS_REAL)?;
    flag_is_one(&g.public, "LFM_PUBLIC", layout::public::IS_REAL)?;
    flag_is_one(&g.mux, "LEAN_MUX", layout::mux::IS_REAL)?;
    flag_is_one(&g.cap, "LEAN_CAP", layout::cap::IS_REAL)?;
    flag_is_one(&g.cap_read, "LEAN_CAP_READ", layout::cap_read::IS_REAL)?;
    check_b3l_rows(&g.b3l, starts.b3l)?;
    check_cap_rows(g, starts, lean_tables)?;
    Ok(())
}

/// The hard ceiling on any multiplicity, independent of the per-chip
/// accounting below and of how that accounting might drift: `2^32`, the same
/// canonical-range shape check 8 uses on the keccak tags. Under it no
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
fn mult_bound(g: &LfmColumnGroups, hash16: bool) -> u64 {
    mult_bound_of_rows(&g.as_array().map(|group| group.real_rows), hash16)
}

/// [`mult_bound`] from each chip's real rows alone, in
/// [`LfmColumnGroups::as_array`]'s order: all it reads.
pub(crate) fn mult_bound_of_rows(rows: &[usize; super::compiler::NUM_CHIPS], hash16: bool) -> u64 {
    use super::compiler::chip;
    let receives_per_row: [(usize, u64); 15] = [
        (chip::CONST, 0),                         // reads nothing
        (chip::BALU, 3),                          // A, B, C
        (chip::XALU, 3),                          // A, B, C
        (chip::SELECT, 3),                        // BIT, IN_L, IN_R
        (chip::BITDEC, 1),                        // IN
        (chip::HASH, if hash16 { 4 } else { 3 }), // IN0..IN2, or the socket's four cells
        (
            chip::KECCAK,
            (layout::keccak::NUM_WORDS + layout::keccak::BLOCK_WORDS) as u64,
        ), // state + rate block
        (chip::BLAKE3, layout::blake3::IN_WORDS as u64), // h | m | params
        (chip::LANES, 5),                         // the word (Unpack) or the four lanes (Pack)
        (chip::HINT, 0),                          // reads nothing
        (chip::PUBLIC, 1),                        // the published cell
        (
            chip::B3L,
            (layout::b3l::DIGEST_WORDS + layout::b3l::LANE_WORDS) as u64,
        ), // h | the block
        (chip::MUX, 3),                           // BIT, IN_L, IN_R
        (chip::CAP, 1),                           // the node
        (chip::CAP_READ, 2),                      // the handle, the index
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
pub(crate) fn mult_columns(
    g: &LfmColumnGroups,
    hash16: bool,
) -> Vec<(&'static str, &ColumnGroup, Vec<usize>)> {
    use layout::{balu, bitdec, blake3, const_, hash, hint, keccak, lanes, select, xalu};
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
            "LFM_HASH",
            &g.hash,
            if hash16 {
                (0..4)
                    .map(|k| super::p1w16_socket::cols::MULT0 + k)
                    .collect()
            } else {
                vec![hash::MULT0, hash::MULT1, hash::MULT2]
            },
        ),
        (
            "LFM_KECCAK",
            &g.keccak,
            (0..keccak::NUM_WORDS)
                .map(keccak::mult)
                .chain((0..keccak::DIGEST_WORDS).map(keccak::rev_mult))
                .collect(),
        ),
        (
            "LFM_BLAKE3",
            &g.blake3,
            (0..blake3::OUT_WORDS)
                .map(blake3::mult)
                .chain((0..blake3::DIGEST_WORDS).map(blake3::rev_mult))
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
    ]
}

/// Check 10 — `B3L_HEAD`'s instruction rows: real, tagged by ordinal, one
/// block mode, a boolean IV flag, a `block_len` of at most 64 and a one-byte
/// `flags`, and the placeholders a mode leaves at zero (no chaining-value
/// words under the IV, no third or fourth block word under a felt block).
///
/// The tag is what binds a head row to its seven round rows on the round
/// chain, as `LFM_KECCAK`'s tag binds a request to its reply: two equal tags
/// would let a prover swap two compressions' round rows. It is the row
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
fn check_mult_ranges(g: &LfmColumnGroups, hash16: bool) -> Result<(), LfmViolation> {
    check_mult_ranges_under(g, hash16, mult_bound(g, hash16))
}

/// [`check_mult_ranges`] under the bound `bound`, the whole program's
/// ([`mult_bound`]), on `g`, the program's rows or a part's.
pub(crate) fn check_mult_ranges_under(
    g: &LfmColumnGroups,
    hash16: bool,
    bound: u64,
) -> Result<(), LfmViolation> {
    for (chip, group, cols) in mult_columns(g, hash16) {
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
    hash: usize,
    keccak: usize,
    blake3: usize,
    lanes: usize,
    hint: usize,
    public: usize,
    b3l: usize,
    mux: usize,
    /// `LEAN_CAP` rows: one a node of every cap table.
    cap: usize,
    cap_read: usize,
}

fn partition_counts(instrs: &[Instr]) -> PartitionCounts {
    let mut c = PartitionCounts {
        const_: 0,
        balu: 0,
        xalu: 0,
        select: 0,
        bitdec: 0,
        hash: 0,
        keccak: 0,
        blake3: 0,
        lanes: 0,
        hint: 0,
        public: 0,
        b3l: 0,
        mux: 0,
        cap: 0,
        cap_read: 0,
    };
    for i in instrs {
        match i {
            Instr::Const { .. } => c.const_ += 1,
            Instr::BaseAlu { .. } => c.balu += 1,
            Instr::ExtAlu { .. } => c.xalu += 1,
            Instr::Select { .. } => c.select += 1,
            Instr::BitDec { .. } => c.bitdec += 1,
            Instr::Hash { .. } | Instr::Hash16(_) => c.hash += 1,
            Instr::KeccakF(_) => c.keccak += 1,
            Instr::Blake3(_) => c.blake3 += 1,
            Instr::B3l(_) => c.b3l += 1,
            Instr::Mux { .. } => c.mux += 1,
            Instr::CapTable(t) => c.cap += t.nodes.len(),
            Instr::CapRead { .. } => c.cap_read += 1,
            Instr::Pack { .. } | Instr::Unpack { .. } => c.lanes += 1,
            Instr::Hint { .. } | Instr::HintOn { .. } => c.hint += 1,
            Instr::Public { .. } => c.public += 1,
        }
    }
    c
}

/// [`validate`] with check 4's recount named (a prove uses the dense one),
/// test-only.
#[cfg(test)]
fn validate_with(program: &LfmProgram, dense: bool) -> Result<(), LfmViolation> {
    check_writes_and_reads(program)?;
    check_multiplicities_with(program, dense)?;
    check_arenas(program)?;
    check_groups(program)?;
    check_keccak_tags(&program.groups.keccak)?;
    Ok(())
}

#[cfg(test)]
mod dense_count_tests {
    use super::*;
    use crate::hash_pin::{LegacyFamily, ProofFamily};

    /// A block node over two trivial children: every instruction kind a node
    /// emits (hashes, unpacks, selects, bit-decs), at a laptop's size.
    fn small_node() -> LfmProgram {
        let opts = crate::lfm::proof::aggregation_wrap_options();
        let child = crate::lfm::programs::trivial_program();
        let artifacts =
            crate::lfm::registry::census_artifacts(&child, crate::hash_pin::LEVELS_HASH_SOCKET);
        let layout = crate::lfm::block_node::BlockLayout::child(1, 2);
        let derived = crate::lfm::per_table_aggregator::DerivedChild::from_artifacts_under::<
            LegacyFamily,
        >(&artifacts, &opts, layout.total())
        .expect("the child derives");
        let shapes = [derived.shape(), derived.shape()];
        let mut b = crate::lfm::builder::LfmBuilder::new()
            .with_wrap_hash(<LegacyFamily as ProofFamily>::WRAP);
        let arenas = shapes
            .each_ref()
            .map(|shape| crate::lfm::per_table_aggregator::declare_leg_arenas(&mut b, shape));
        let legs = shapes
            .iter()
            .zip(&arenas)
            .map(|(shape, arena)| crate::lfm::per_table_aggregator::emit_leg(&mut b, shape, arena))
            .collect::<Vec<_>>();
        crate::lfm::block_node::bind_and_publish(&mut b, &legs, &layout, false);
        crate::lfm::compiler::compile(b.finish())
    }

    fn programs() -> Vec<LfmProgram> {
        vec![crate::lfm::programs::trivial_program(), small_node()]
    }

    /// Both recounts hold the same count at every address of a valid program,
    /// and both admit it.
    #[test]
    fn dense_and_map_recounts_agree() {
        for program in programs() {
            let map = ReadCounts::of(&program, false);
            let dense = ReadCounts::of(&program, true);
            for a in 0..program.num_addrs + 2 {
                assert_eq!(map.get(Addr(a)), dense.get(Addr(a)), "address {a}");
            }
            assert_eq!(validate_with(&program, false), Ok(()));
            assert_eq!(validate_with(&program, true), Ok(()));
        }
    }

    /// The dense recount refuses what the map refuses, with the same first
    /// violation: a write's count raised, a count lowered, and a read moved to
    /// another cell (one count up, one down).
    #[test]
    fn dense_and_map_refuse_alike() {
        let mut tampered: Vec<LfmProgram> = Vec::new();
        let mut raised = small_node();
        for i in &mut raised.instrs {
            if let Instr::Const { mult, .. } = i {
                *mult += 1;
                break;
            }
        }
        tampered.push(raised);
        let mut lowered = small_node();
        let count = lowered
            .instrs
            .iter_mut()
            .rev()
            .find_map(|instr| match instr {
                Instr::Hash { mults, .. } => mults.iter_mut().find(|mult| **mult > 0),
                _ => None,
            });
        *count.expect("the RPX leg reads a hash output") -= 1;
        tampered.push(lowered);
        let mut moved = small_node();
        let last = moved.instrs.len() - 1;
        for i in moved.instrs[..last].iter_mut().rev() {
            if let Instr::BaseAlu { a, b, .. } = i
                && a != b
            {
                *a = *b;
                break;
            }
        }
        tampered.push(moved);
        for (k, bad) in tampered.iter().enumerate() {
            let map = validate_with(bad, false);
            assert!(
                matches!(map, Err(LfmViolation::MultMismatch { .. })),
                "tamper {k}: {map:?}"
            );
            assert_eq!(validate_with(bad, true), map, "tamper {k}");
        }
    }

    /// The checks at once give [`validate`]'s verdict: each valid program
    /// admitted; each tampered one refused with the same first violation, also
    /// when an earlier check and a later one both fail (the earlier answers).
    #[test]
    fn the_checks_at_once_give_the_verdict_in_series() {
        for program in programs() {
            assert_eq!(validate_at_once(&program), Ok(()));
        }
        // A constant's count raised: the multiplicity check fails.
        let raise = |p: &mut LfmProgram| {
            for i in &mut p.instrs {
                if let Instr::Const { mult, .. } = i {
                    *mult += 1;
                    break;
                }
            }
        };
        // A read moved past the last address: the first check fails.
        let read_past = |p: &mut LfmProgram| {
            let past = Addr(p.num_addrs + 7);
            for i in p.instrs.iter_mut().rev() {
                if let Instr::BaseAlu { a, .. } = i {
                    *a = past;
                    break;
                }
            }
        };
        let mut only_mult = small_node();
        raise(&mut only_mult);
        let mut only_read = small_node();
        read_past(&mut only_read);
        let mut both = small_node();
        raise(&mut both);
        read_past(&mut both);
        assert!(matches!(
            validate(&only_mult),
            Err(LfmViolation::MultMismatch { .. })
        ));
        assert!(
            !matches!(validate(&only_read), Err(LfmViolation::MultMismatch { .. })),
            "the out-of-range read is the first check's"
        );
        for (k, bad) in [only_mult, only_read, both].iter().enumerate() {
            let series = validate(bad);
            assert!(series.is_err(), "tamper {k} admitted");
            assert_eq!(validate_at_once(bad), series, "tamper {k}");
        }
    }
}
