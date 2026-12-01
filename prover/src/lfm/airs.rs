//! `LfmAirs` — the machine's fixed 15-chip AIR set, a sibling of `VmAirs`.
//!
//! The chip set never varies; only heights do (per program). Programs are
//! supplied preprocessed roots (resolved from `LFM_REGISTRY` at verify time),
//! so constructing the verify-side AIR set costs nothing — there is no keygen
//! in this framework. Proved and verified by the same generic
//! `multi_prove` / `multi_verify_views` machinery as the RV64 VM; **zero
//! `VmAirs` edits** — the sibling-AIR-set property, preserved deliberately.

use stark::config::Commitment;
use stark::constraints::builder::{ConstraintSet, EmptyConstraints};
use stark::lookup::{
    AirWithBuses, AuxiliaryTraceBuildData, BusInteraction, NullBoundaryConstraintBuilder,
};
use stark::proof::options::ProofOptions;
use stark::trace::TraceTable;
use stark::traits::AIR;

use crate::tables::types::{GoldilocksExtension, GoldilocksField};

use crate::tables::{bitwise, keccak_rc, keccak_rnd};

use super::blake3_chip;
use super::chips::{balu, bitdec, const_, hash, hint, keccak, lanes, public, range, select, xalu};
use super::hash::HasherKind;
use super::layout;
use super::merge::{LfmMerge, MergePlan, MergedConstraints, MergedLayout, SlotRole};
use super::trace::LfmTraces;

type F = GoldilocksField;
type E = GoldilocksExtension;

pub type LfmAir<CS> = AirWithBuses<F, E, NullBoundaryConstraintBuilder, (), CS>;
pub type DynLfmAir<'a> = &'a dyn AIR<Field = F, FieldExtension = E, PublicInputs = ()>;

/// The frozen chip order — everywhere: roots, digests, traces, proofs.
///
/// Slots 12–14 are the production keccak family, hosted unchanged. They belong
/// to the *fixed* machine, so **every** LFM proof carries them — including the
/// 2^20-row BITWISE table, which costs a few seconds of prove time even for a
/// program containing no keccak at all. That is the deliberate price of the
/// fixed-machine principle: the chip set never varies with the program, only
/// heights do, so a program stays nothing but a vector of preprocessed roots
/// plus a registry entry. Making the set program-dependent would move shape
/// negotiation onto the verify path, which this design refuses.
///
/// This is the count of chip *classes*, and the width of the roots and
/// log-heights arrays. `KECCAK_RND` (slot 12) and `LFM_BLAKE3` (slot 11) may
/// each be instantiated more than once — see [`num_lfm_airs`] — but their chunk
/// counts are program shape read from the registry, not shape negotiated on the
/// verify path, so the principle above holds.
pub const NUM_LFM_CHIPS: usize = 15;
pub const LFM_CHIP_NAMES: [&str; NUM_LFM_CHIPS] = [
    "LFM_CONST",
    "LFM_BALU",
    "LFM_XALU",
    "LFM_SELECT",
    "LFM_BITDEC",
    "LFM_HASH",
    "LFM_KECCAK",
    "LFM_LANES",
    "LFM_HINT",
    "LFM_PUBLIC",
    "LFM_RANGE",
    "LFM_BLAKE3",
    "KECCAK_RND",
    "KECCAK_RC",
    "BITWISE",
];

/// Slot of `KECCAK_RND`, the one AIR in the set with **no** preprocessed
/// columns — it has no root to supply, pin, or bind into the program digest.
/// It is also the one slot that expands into several AIR instances; the
/// chunks sit contiguously at 12.., so `KECCAK_RC` and `BITWISE` follow them
/// in the AIR list while keeping chip-class indices 13 and 14 in the roots
/// and log-heights arrays.
///
/// `LFM_BLAKE3` was placed at 11 — last of the LFM chips, before the hosted
/// family — rather than appended at 14, so this constant stays the boundary
/// between "chips this machine owns" and "tables it hosts". Appending would
/// have left the count arithmetic below untouched at the cost of putting a
/// program-dependent group after two fixed tables, which is the shape every
/// index expression here is written against.
pub const KECCAK_RND_SLOT: usize = 12;

/// The hash-family slots [`ChipSet`] gates. `BITWISE` (14) is deliberately not
/// among them: both families send to its `ByteAlu`/`AreBytes` buses, so it is
/// shared infrastructure rather than either family's chip.
///
/// `BLAKE3_SLOT` is the machine's SECOND splittable slot
/// ([`super::chunking::Blake3Chunking`]): its chunks sit contiguously at 11..,
/// before `KECCAK_RND`'s at 12+chunks... , so the frozen order is the class
/// order with each splittable class expanded in place. Unlike `KECCAK_RND`, the
/// chip has preprocessed columns, so chunk 0's root is the roots array's slot-11
/// entry and the rest ride
/// [`LfmArtifacts`](super::registry::LfmArtifacts::blake3_chunk_roots).
/// Slot of `LFM_HASH`, the class the hash split may divide in two
/// ([`super::chunking::HashChunking`]): chunk 0 is this slot's AIR, root and
/// height, and chunk 1 follows it in the AIR order.
pub const HASH_SLOT: usize = 5;
pub const KECCAK_SLOT: usize = 6;
pub const BLAKE3_SLOT: usize = 11;
pub const KECCAK_RC_SLOT: usize = 13;
/// Slot of `BITWISE`, the one class [`ChipSet::bitwise`] gates.
pub const BITWISE_SLOT: usize = 14;

/// AIR instances (and sub-proofs) in a proof whose `KECCAK_RND` is split into
/// `keccak_rnd_chunks` instances and whose `LFM_BLAKE3` is split into
/// `blake3_chunks`.
pub const fn num_lfm_airs(keccak_rnd_chunks: usize, blake3_chunks: usize) -> usize {
    ChipSet::FULL.num_airs(keccak_rnd_chunks, blake3_chunks)
}

/// ★ Which hash-family chip groups a program instantiates.
///
/// The machine hosts two hash families, and a program uses at most one of them.
/// Carrying the other is a whole AIR per chip — commitment, Merkle tree,
/// opening, FRI — for zero rows. On a real block that bill was measured: the
/// always-on BLAKE3 RV64 table cost the recursion wrap +31.2% of its trace
/// cells and +44% of its peak memory while carrying 0.035% of the epoch's own
/// cells (`thoughts/shared/block-compression/WRAP-GROWTH-BISECT.md`). Whichever
/// hash is not in use should not be paying for a chip group — in **both**
/// directions, which is why this is one mask and not two special cases.
///
/// ## Scope: the hash families only
///
/// Deliberately NOT "drop any chip with no rows". Most programs leave several
/// chips at the four-row floor (`TrivialV0` leaves eight), and dropping those
/// would dissolve the fixed-machine property for every program instead of
/// retiring two mutually-exclusive families. `BITWISE` is excluded for a
/// second reason: both families send to its `ByteAlu`/`AreBytes` buses, so it
/// is shared infrastructure, not part of either family.
///
/// ## Why this does not negotiate shape on the verify path
///
/// `airs.rs`' header refuses a program-dependent chip set *negotiated from the
/// proof*, and names the exception: shape "read from the registry, not
/// negotiated on the verify path" is legitimate, which is how `KECCAK_RND`'s
/// chunk count already works. This is that. The mask is computed from the
/// compiled program at bless time, stored in the registry entry, and folded
/// into `program_id` via [`Self::as_tag`] — so a verifier takes it from the
/// entry it resolved, never from the prover. There is no prover assertion here
/// to attack, which makes this a strictly stronger position than the RV64
/// side's conditional BLAKE3 table.
///
/// ## What decides it
///
/// A program's own compiled groups. `WrapHash::production()` is the upstream
/// cause — it is what makes an authenticating program's keccak group empty
/// once the commitment hash is BLAKE3 — but it is not the predicate: programs
/// that are ABOUT a hash (`KeccakChainV0`, `KeccakSpongeV0`) name keccak
/// directly and keep the keccak family no matter what the production hash is.
/// Keying off the global would have silently broken exactly those.
///
/// ## `BITWISE`
///
/// [`Self::bitwise`] is the third bit, and it is NOT a family: it is on exactly
/// when some chip this mask instantiates has an interaction on a bus `BITWISE`
/// receives ([`Self::bitwise_required`]), or for every program under
/// [`KEEP_BITWISE_ENV`]. Derived from the chips' own interaction lists rather
/// than from the two family bits, because the hash chip is a `BITWISE` sender
/// under one hasher (`HasherKind::Blake3`) and not under the others.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChipSet {
    /// `LFM_KECCAK`, every `KECCAK_RND` chunk, and `KECCAK_RC`.
    pub keccak: bool,
    /// `LFM_BLAKE3`.
    pub blake3: bool,
    /// `BITWISE`, the fixed `2^20`-row byte-lookup table. Off for a program
    /// whose chips send it nothing, unless [`KEEP_BITWISE_ENV`] keeps it.
    pub bitwise: bool,
}

/// ★ `LAMBDA_VM_LFM_KEEP_BITWISE=1` keeps `BITWISE` in every program this
/// process builds: the machine as it was before the table became conditional,
/// every tag, AIR list, trace and `program_id` byte for byte — the A/B arm and
/// the rollback switch.
///
/// By default a program carries `BITWISE` only when one of its instantiated
/// chips sends it a lookup ([`ChipSet::bitwise_required`]). Every recursion
/// program of the WHIR pipeline sends none, and so do the nodes, the global
/// parent and the root of the STARK pipeline (its wraps keep the table: their
/// `program_id` fold is a keccak permutation). Each of those proves one
/// sub-proof fewer and its parent re-verifies one fewer — a `2^20`-row table,
/// 26.2 M census cells a proof. Measured on block 25368371 (one RTX 5090,
/// ABBA): WHIR −4.70 s, STARK −5.30 s.
///
/// Read ONCE per process, at program-emission time, like the chunking
/// policies: the mask is stored in the artifacts and folded into `program_id`,
/// and every verifier takes it from there, never from a proof. Registry rows
/// carry the mask they were blessed with (the default), whatever this process
/// reads. Proving does not depend on the setting either: a trace set whose
/// builder dropped the table gets it back, all zero, when the artifacts keep
/// it ([`LfmAirs::air_trace_pairs`]).
///
/// Why dropping is sound: `BITWISE` only RECEIVES, with prover-chosen
/// multiplicity columns. With no sender in the proof, the honest multiplicities
/// are all zero and the table contributes nothing to the LogUp sum, so its
/// presence constrains nothing its absence leaves open. What must never happen
/// is the other direction — a sender left without its receiver — and
/// [`ChipSet::bitwise_required`] is the predicate that keeps it unreachable: it
/// reads every instantiated chip's interactions, and the verifier re-checks it
/// against the mask it was handed (`proof::verify_against_chunked_with`).
pub const KEEP_BITWISE_ENV: &str = "LAMBDA_VM_LFM_KEEP_BITWISE";

/// [`KEEP_BITWISE_ENV`]'s reading of a raw value: unset keeps the default
/// (drop the table where nothing sends to it).
pub fn keep_bitwise_setting(raw: Option<&str>) -> bool {
    env_switch(KEEP_BITWISE_ENV, raw).unwrap_or(false)
}

/// Whether this process keeps `BITWISE` in every program it builds
/// ([`KEEP_BITWISE_ENV`]). Read once; prints the setting either way — to stderr,
/// so a generator's stdout stays its output — and a log states which programs
/// it proved.
pub fn keep_bitwise() -> bool {
    static KEEP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *KEEP.get_or_init(|| {
        let keep = keep_bitwise_setting(std::env::var(KEEP_BITWISE_ENV).ok().as_deref());
        announce(&if keep {
            format!("LFM BITWISE: kept in every program ({KEEP_BITWISE_ENV}=1)")
        } else {
            "LFM BITWISE: only where a chip sends it a lookup (the default)".to_string()
        });
        keep
    })
}

/// Writes a setting's one-line banner to stderr in ONE write.
///
/// `eprintln!` writes each piece of its format separately to the unbuffered
/// stderr, so in a log that merges stdout and stderr a whole stdout line can
/// land between two pieces and gain the banner's first half as a prefix. A log
/// reader that finds a census line by its start would miss it. One write of the
/// finished line cannot be split.
pub fn announce(line: &str) {
    use std::io::Write;
    let _ = std::io::stderr().write_all(format!("{line}\n").as_bytes());
}

/// A `LAMBDA_VM_*` on/off switch's value: unset or empty is `None` (the
/// switch's default), `0` is off, `1` is on, and anything else stops the run —
/// a typo read as the default would prove one arm under the other's name.
pub fn env_switch(name: &str, raw: Option<&str>) -> Option<bool> {
    match raw.map(str::trim) {
        None | Some("") => None,
        Some("0") => Some(false),
        Some("1") => Some(true),
        Some(other) => panic!("{name} must be 0 or 1, got {other:?}"),
    }
}

impl ChipSet {
    /// Both families — the shape every program had before this was conditional.
    pub const FULL: Self = Self {
        keccak: true,
        blake3: true,
        bitwise: true,
    };

    /// The families a compiled program actually uses, for a program proved
    /// under the default hasher. See [`Self::for_program_with_hasher`].
    pub fn for_program(program: &super::compiler::LfmProgram) -> Self {
        Self::for_program_with_hasher(program, HasherKind::default())
    }

    /// The mask a compiled program proved under `hasher` gets: the families it
    /// uses and whether it keeps `BITWISE` (see [`KEEP_BITWISE_ENV`]).
    pub fn for_program_with_hasher(
        program: &super::compiler::LfmProgram,
        hasher: HasherKind,
    ) -> Self {
        Self::for_program_under(program, hasher, !keep_bitwise())
    }

    /// [`Self::for_program_with_hasher`] with the `BITWISE` setting supplied
    /// rather than read from the environment, so a test can build both masks in
    /// one process.
    pub fn for_program_under(
        program: &super::compiler::LfmProgram,
        hasher: HasherKind,
        drop_unused_bitwise: bool,
    ) -> Self {
        Self::for_rows_under(
            program.groups.keccak.real_rows > 0,
            program.groups.blake3.real_rows > 0,
            hasher,
            drop_unused_bitwise,
        )
    }

    /// [`Self::for_program_under`] from whether the program has keccak rows
    /// and BLAKE3 rows, the only two of its facts the mask reads.
    pub fn for_rows_under(
        keccak: bool,
        blake3: bool,
        hasher: HasherKind,
        drop_unused_bitwise: bool,
    ) -> Self {
        let families = Self {
            keccak,
            blake3,
            bitwise: true,
        };
        Self {
            bitwise: !drop_unused_bitwise || families.bitwise_required(hasher),
            ..families
        }
    }

    /// Whether a chip this mask instantiates, other than `BITWISE` itself, has
    /// an interaction on a bus `BITWISE` receives — i.e. whether a proof
    /// without `BITWISE` would leave a lookup with no receiver.
    ///
    /// Read off the interaction lists, not off the family bits: a chip that
    /// gains a byte lookup tomorrow makes this true without anyone editing it.
    pub fn bitwise_required(self, hasher: HasherKind) -> bool {
        let received: Vec<u64> = bitwise::bus_interactions()
            .iter()
            .map(|i| i.bus_id)
            .collect();
        self.instantiated_interactions(hasher)
            .iter()
            .any(|i| received.contains(&i.bus_id))
    }

    /// Every interaction of every chip class this mask instantiates, `BITWISE`
    /// excluded. One `KECCAK_RND` instance stands for all its chunks: they are
    /// the identical AIR.
    fn instantiated_interactions(self, hasher: HasherKind) -> Vec<BusInteraction> {
        let mut all = Vec::new();
        all.extend(const_::bus_interactions());
        all.extend(balu::bus_interactions());
        all.extend(xalu::bus_interactions());
        all.extend(select::bus_interactions());
        all.extend(bitdec::bus_interactions());
        all.extend(hash::bus_interactions(hasher));
        all.extend(lanes::bus_interactions());
        all.extend(hint::bus_interactions());
        all.extend(public::bus_interactions());
        all.extend(range::bus_interactions());
        if self.keccak {
            all.extend(keccak::bus_interactions());
            all.extend(keccak_rnd::bus_interactions());
            all.extend(keccak_rc::bus_interactions());
        }
        if self.blake3 {
            all.extend(blake3_chip::bus_interactions());
        }
        all
    }

    /// Sub-proofs a proof under this mask carries.
    pub const fn num_airs(self, keccak_rnd_chunks: usize, blake3_chunks: usize) -> usize {
        // The classes no family owns: all 15 less KECCAK_RND (counted per
        // chunk below), less LFM_KECCAK and KECCAK_RC (keccak's), less
        // LFM_BLAKE3 (blake3's, counted per chunk below). BITWISE is among
        // them and leaves when no instantiated chip sends it a lookup.
        let mut n = NUM_LFM_CHIPS - 4;
        if self.keccak {
            n += 2 + keccak_rnd_chunks;
        }
        if self.blake3 {
            n += blake3_chunks;
        }
        if !self.bitwise {
            n -= 1;
        }
        n
    }

    /// `KECCAK_RND` instances under this mask. Zero when the family is absent —
    /// the chunking policy's own floor of one exists to keep an unused chip
    /// present, which is the decision this reverses.
    pub fn keccak_rnd_chunks(self, policy_chunks: usize) -> usize {
        if self.keccak { policy_chunks } else { 0 }
    }

    /// `LFM_BLAKE3` instances under this mask, on exactly the same terms.
    pub fn blake3_chunks(self, policy_chunks: usize) -> usize {
        if self.blake3 { policy_chunks } else { 0 }
    }

    /// One byte, folded into `program_id`. The mask is program shape, so a
    /// build under a different mask is a different program identity by name —
    /// not merely by a root that happens to differ.
    ///
    /// `BITWISE` rides bit 2 INVERTED — set when the table is dropped — so every
    /// mask that keeps it has the tag it had before the table became
    /// conditional: a program that sends `BITWISE` lookups, and every program
    /// under [`KEEP_BITWISE_ENV`], keeps its digest.
    pub const fn as_tag(self) -> u8 {
        (self.keccak as u8) | ((self.blake3 as u8) << 1) | ((!self.bitwise as u8) << 2)
    }
}

/// Permutations in each `KECCAK_RND` chunk, in chunk order.
pub fn keccak_rnd_chunk_permutations(program: &super::compiler::LfmProgram) -> Vec<usize> {
    let total = program.groups.keccak.real_rows;
    let per = program.chunking.permutations_per_chunk();
    (0..program.chunking.chunk_count(total))
        .map(|i| total.saturating_sub(i * per).min(per))
        .collect()
}

/// Each `KECCAK_RND` chunk's trace height: 24 rows per permutation, padded —
/// the same `.next_power_of_two().max(4)` rule `generate_keccak_rnd_trace`
/// applies, now once per chunk.
pub fn keccak_rnd_chunk_rows(program: &super::compiler::LfmProgram) -> Vec<usize> {
    keccak_rnd_chunk_permutations(program)
        .into_iter()
        .map(|perms| {
            (perms * super::chunking::KECCAK_RND_ROWS_PER_PERMUTATION)
                .next_power_of_two()
                .max(4)
        })
        .collect()
}

/// Each `LFM_BLAKE3` chunk's trace height: one row per compression, padded to
/// the `padded_rows` rule the compiler applies to every group — now once per
/// chunk, which is exactly what
/// [`LfmProgram::blake3_chunk_group`](super::compiler::LfmProgram::blake3_chunk_group)
/// materializes. Arithmetic rather than a walk of the groups, so a census costs
/// nothing on a program whose chunks are millions of rows;
/// `the_blake3_chunk_arithmetic_is_the_group_split` pins the agreement.
pub fn blake3_chunk_rows(program: &super::compiler::LfmProgram) -> Vec<usize> {
    program
        .blake3_chunk_real_rows()
        .into_iter()
        .map(super::layout::padded_rows)
        .collect()
}

/// What sets a chip's trace height, and therefore whether the padding below its
/// next power-of-two step is a margin the workload can consume.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeightRule {
    /// `rows` is `real_rows.next_power_of_two()` and `real_rows` moves with the
    /// workload. The only rule under which headroom is a cliff warning: this
    /// chip's whole contribution doubles the moment the mix outgrows the gap.
    Workload,
    /// A lookup table at a compile-time constant height. Every row of it is
    /// real, so it reports zero headroom — because it is full, not because it
    /// is about to double. It cannot move with the workload at all.
    Fixed,
    /// One chunk of a split table. The chunking policy caps a chunk at or just
    /// under a power of two (`KECCAK_RND`: 21,845 permutations = 524,280 of
    /// 524,288 rows; `LFM_BLAKE3` at a `2^k` row cap: exactly full), so a full
    /// chunk permanently reads ~0% headroom and yet can never cross one — the
    /// policy emits another chunk instead. Watching these would be watching a
    /// false alarm that is always on.
    Chunked,
}

/// One chip instance's trace geometry, as the cell instrument sees it.
///
/// The per-chip decomposition of [`lfm_cell_counts`] — that function sums
/// exactly these rows, so a census and a total can never disagree. `name` is not
/// unique: every `KECCAK_RND` chunk reports under the same chip name, which is
/// the point (they are the same AIR at different heights).
#[derive(Clone, Copy, Debug)]
pub struct LfmChipCells {
    pub name: &'static str,
    /// Padded trace rows — the height the prover commits.
    pub rows: u64,
    /// Rows the workload actually occupies, before padding to `rows`. Only the
    /// gap between the two is available to grow into; see
    /// [`LfmChipCells::headroom`].
    pub real_rows: u64,
    /// What sets this chip's height, and so whether its headroom is a margin
    /// worth watching. See [`HeightRule`].
    pub height_rule: HeightRule,
    /// Value columns: the AIR's width less its preprocessed prefix.
    pub main_cols: usize,
    /// Aux (LogUp) columns, one per pair of bus interactions.
    pub aux_cols: usize,
}

impl LfmChipCells {
    pub fn main_cells(&self) -> u64 {
        self.rows * self.main_cols as u64
    }

    pub fn aux_cells(&self) -> u64 {
        self.rows * self.aux_cols as u64
    }

    /// Fraction of the committed height that is padding, i.e. how far this chip
    /// is below the next power-of-two step.
    ///
    /// A chip's cells are a STEP function of its workload: `rows` is
    /// `real_rows.next_power_of_two()`, so a chip sitting at 1% headroom doubles
    /// its whole contribution the moment the workload grows 1%, while one at 45%
    /// absorbs a near-doubling for free. That asymmetry is invisible in the row
    /// count alone, and it is what made #903's four near-empty BLAKE3 rows cost
    /// the wrap five simultaneous chip doublings — the campaign was standing
    /// 1.2% under a step on `LFM_LANES` and nobody could see it
    /// (`thoughts/shared/block-compression/WRAP-GROWTH-BISECT.md`).
    ///
    /// Only a cliff warning under [`HeightRule::Workload`]; see [`Self::at_risk`].
    pub fn headroom(&self) -> f64 {
        if self.rows == 0 {
            return 0.0;
        }
        (self.rows - self.real_rows) as f64 / self.rows as f64
    }

    /// Whether this chip's [`Self::headroom`] is a margin the workload can
    /// actually consume, rather than a constant of the machine.
    pub fn at_risk(&self) -> bool {
        self.height_rule == HeightRule::Workload
    }

    /// Base-field equivalents this chip would ADD by crossing its next step —
    /// its height doubles, so it adds exactly what it already contributes.
    /// An extension element is three base felts, matching the census total.
    pub fn cliff_cost(&self) -> u64 {
        self.main_cells() + 3 * self.aux_cells()
    }
}

/// Per-chip trace geometry for a compiled program, in the frozen AIR order
/// (`KECCAK_RND`'s chunks expanded, so the vector has one entry per sub-proof).
///
/// Extracted from [`lfm_cell_counts`] rather than written beside it: a second
/// copy of this table is how a census would come to describe a different machine
/// than the one the totals describe.
pub fn lfm_chip_census(program: &super::compiler::LfmProgram) -> Vec<LfmChipCells> {
    lfm_chip_census_with_hasher(program, HasherKind::default())
}

/// One entry of [`lfm_chip_census_with_hasher`]'s per-chip table: a chip class's
/// two heights plus its width decomposition.
///
/// Named rather than a positional tuple because `real_rows` and `padded_rows`
/// are interchangeable at a glance, and swapping them would invert every
/// headroom the panel prints while leaving the cell totals — the numbers under
/// test — correct.
struct ChipShape {
    real_rows: u64,
    padded_rows: u64,
    height_rule: HeightRule,
    num_cols: usize,
    prep: usize,
    interactions: usize,
}

/// [`lfm_chip_census`] for a program proved under `hasher`.
///
/// Only `LFM_HASH`'s width moves with the hasher; every other chip is
/// hash-independent, and the preprocessed prefix is the hasher-independent
/// instruction group, so the row counts and the roots do not move either.
pub fn lfm_chip_census_with_hasher(
    program: &super::compiler::LfmProgram,
    hasher: HasherKind,
) -> Vec<LfmChipCells> {
    lfm_chip_census_masked(
        program,
        hasher,
        ChipSet::for_program_with_hasher(program, hasher),
    )
}

/// [`lfm_chip_census_with_hasher`] under a supplied mask rather than the one
/// the process derives, so a test can take the census of both masks at once.
pub fn lfm_chip_census_masked(
    program: &super::compiler::LfmProgram,
    hasher: HasherKind,
    chip_set: ChipSet,
) -> Vec<LfmChipCells> {
    let g = &program.groups;
    // A workload-sized chip: the compiler already computed both heights, and
    // `padded_rows` is `real_rows.next_power_of_two()`, so the gap between them
    // is this chip's distance to its next doubling.
    let sized = |group: &super::compiler::ColumnGroup,
                 num_cols: usize,
                 prep: usize,
                 interactions: usize| ChipShape {
        real_rows: group.real_rows as u64,
        padded_rows: group.padded_rows as u64,
        height_rule: HeightRule::Workload,
        num_cols,
        prep,
        interactions,
    };
    // A lookup table: its height is a compile-time constant and every row of it
    // is real, so it reports no headroom and is flagged as unable to move.
    let lookup = |rows: u64, num_cols: usize, prep: usize, interactions: usize| ChipShape {
        real_rows: rows,
        padded_rows: rows,
        height_rule: HeightRule::Fixed,
        num_cols,
        prep,
        interactions,
    };
    // Every chip class except `KECCAK_RND`, which is counted per chunk below.
    let per_chip: [ChipShape; NUM_LFM_CHIPS - 1] = [
        sized(
            &g.const_,
            const_::cols::NUM_COLUMNS,
            layout::const_::PREP_WIDTH,
            const_::bus_interactions().len(),
        ),
        sized(
            &g.balu,
            balu::cols::NUM_COLUMNS,
            layout::balu::PREP_WIDTH,
            balu::bus_interactions().len(),
        ),
        sized(
            &g.xalu,
            xalu::cols::NUM_COLUMNS,
            layout::xalu::PREP_WIDTH,
            xalu::bus_interactions().len(),
        ),
        sized(
            &g.select,
            select::cols::NUM_COLUMNS,
            layout::select::PREP_WIDTH,
            select::bus_interactions().len(),
        ),
        sized(
            &g.bitdec,
            bitdec::cols::NUM_COLUMNS,
            layout::bitdec::PREP_WIDTH,
            bitdec::bus_interactions().len(),
        ),
        sized(
            &g.hash,
            hash::num_columns(hasher),
            layout::hash::PREP_WIDTH,
            hash::bus_interactions(hasher).len(),
        ),
        sized(
            &g.keccak,
            keccak::cols::NUM_COLUMNS,
            layout::keccak::PREP_WIDTH,
            keccak::bus_interactions().len(),
        ),
        sized(
            &g.lanes,
            lanes::cols::NUM_COLUMNS,
            layout::lanes::PREP_WIDTH,
            lanes::bus_interactions().len(),
        ),
        sized(
            &g.hint,
            hint::cols::NUM_COLUMNS,
            layout::hint::PREP_WIDTH,
            hint::bus_interactions().len(),
        ),
        sized(
            &g.public,
            public::cols::NUM_COLUMNS,
            layout::public::PREP_WIDTH,
            public::bus_interactions().len(),
        ),
        lookup(
            layout::range::NUM_ROWS as u64,
            range::cols::NUM_COLUMNS,
            layout::range::PREP_WIDTH,
            range::bus_interactions().len(),
        ),
        sized(
            &g.blake3,
            blake3_chip::cols::NUM_COLUMNS,
            layout::blake3::PREP_WIDTH,
            blake3_chip::bus_interactions().len(),
        ),
        // The keccak family's two fixed tables. `KECCAK_RND`'s chunks follow.
        lookup(
            keccak_rc::NUM_ROWS as u64,
            keccak_rc::cols::NUM_COLUMNS,
            keccak_rc::NUM_PRECOMPUTED_COLS,
            keccak_rc::bus_interactions().len(),
        ),
        lookup(
            bitwise::NUM_ROWS as u64,
            bitwise::cols::NUM_COLUMNS,
            bitwise::NUM_PRECOMPUTED_COLS,
            bitwise::bus_interactions().len(),
        ),
    ];
    // The frozen AIR order is `air_refs`': chip classes 0..=11 (`LFM_BLAKE3` is
    // the last of them), then every `KECCAK_RND` chunk, then `KECCAK_RC` and
    // `BITWISE`. `per_chip` above lists the classes with the last two at the
    // end, so the chunks are spliced in before them rather than appended.
    let rnd_interactions = keccak_rnd::bus_interactions().len();
    // The census reports the chips the machine actually instantiates, so it
    // gates on the same mask `air_refs` does — a census that counted an absent
    // family would describe a different machine than the one being proved,
    // which is precisely what this function's doc promises it cannot.
    let mut census = Vec::with_capacity(
        per_chip.len()
            + program.chunking.chunk_count(g.keccak.real_rows)
            + program.blake3_chunk_count(),
    );
    for (slot, shape) in per_chip.into_iter().enumerate() {
        if slot == KECCAK_RND_SLOT && chip_set.keccak {
            for (perms, rows) in keccak_rnd_chunk_permutations(program)
                .into_iter()
                .zip(keccak_rnd_chunk_rows(program))
            {
                census.push(LfmChipCells {
                    name: LFM_CHIP_NAMES[KECCAK_RND_SLOT],
                    rows: rows as u64,
                    // `keccak_rnd_chunk_rows` pads exactly this product, so the
                    // pair is the chunk's real-vs-committed height.
                    real_rows: (perms * super::chunking::KECCAK_RND_ROWS_PER_PERMUTATION) as u64,
                    height_rule: HeightRule::Chunked,
                    main_cols: keccak_rnd::cols::NUM_COLUMNS,
                    aux_cols: rnd_interactions.div_ceil(2),
                });
            }
        }
        // `per_chip`'s last two entries are chip classes 13 and 14, which sit
        // at indices 12 and 13 of that array — hence the shift past the
        // `KECCAK_RND` slot rather than a plain index.
        let class = if slot >= KECCAK_RND_SLOT {
            slot + 1
        } else {
            slot
        };
        let present = match class {
            KECCAK_SLOT | KECCAK_RC_SLOT => chip_set.keccak,
            BLAKE3_SLOT => chip_set.blake3,
            BITWISE_SLOT => chip_set.bitwise,
            _ => true,
        };
        if !present {
            continue;
        }
        let ChipShape {
            real_rows,
            padded_rows,
            height_rule,
            num_cols,
            prep,
            interactions,
        } = shape;
        // `LFM_BLAKE3` expands in place, like `KECCAK_RND` above but at its own
        // slot: the class is one entry per chunk, at the chunk's own height.
        // A single-chunk program keeps the `Workload` rule — it IS the
        // workload-sized table, and its headroom is a real cliff — while a split
        // one reads `Chunked` for the reason [`HeightRule::Chunked`] gives.
        if class == BLAKE3_SLOT {
            let chunk_rows = program.blake3_chunk_real_rows();
            let rule = if chunk_rows.len() > 1 {
                HeightRule::Chunked
            } else {
                height_rule
            };
            for real in chunk_rows {
                census.push(LfmChipCells {
                    name: LFM_CHIP_NAMES[BLAKE3_SLOT],
                    rows: super::layout::padded_rows(real) as u64,
                    real_rows: real as u64,
                    height_rule: rule,
                    main_cols: num_cols - prep,
                    aux_cols: interactions.div_ceil(2),
                });
            }
            continue;
        }
        // A split `LFM_HASH` is two entries, each at its own height. An
        // unsplit one is the single workload-sized entry below, unchanged.
        // Chunk 0 is exactly full by construction (`Chunked`); chunk 1 holds the
        // remainder and its headroom is a real cliff (`Workload`).
        if class == HASH_SLOT && program.hash_chunk_count() > 1 {
            for (i, real) in program.hash_chunk_real_rows().into_iter().enumerate() {
                census.push(LfmChipCells {
                    name: LFM_CHIP_NAMES[HASH_SLOT],
                    rows: super::layout::padded_rows(real) as u64,
                    real_rows: real as u64,
                    height_rule: if i == 0 {
                        HeightRule::Chunked
                    } else {
                        HeightRule::Workload
                    },
                    main_cols: num_cols - prep,
                    aux_cols: interactions.div_ceil(2),
                });
            }
            continue;
        }
        census.push(LfmChipCells {
            name: LFM_CHIP_NAMES[class],
            rows: padded_rows,
            real_rows,
            height_rule,
            main_cols: num_cols - prep,
            aux_cols: interactions.div_ceil(2),
        });
    }
    census
}

/// Trace-cell counts for a compiled program, the LFM analogue of the VM's
/// `total_field_elements` / `total_auxiliary_field_elements` (same
/// semantics: main counts base-field value cells excluding preprocessed
/// columns; aux counts extension-field elements, one per aux column per
/// row). This is the kill-risk-3 instrument: machine cells per verification
/// vs the verified proof's own cells.
pub fn lfm_cell_counts(program: &super::compiler::LfmProgram) -> (u64, u64) {
    lfm_cell_counts_with_hasher(program, HasherKind::default())
}

/// [`lfm_cell_counts`] for a program proved under `hasher` — the hash matrix's
/// instrument.
pub fn lfm_cell_counts_with_hasher(
    program: &super::compiler::LfmProgram,
    hasher: HasherKind,
) -> (u64, u64) {
    lfm_chip_census_with_hasher(program, hasher)
        .iter()
        .fold((0u64, 0u64), |(main, aux), c| {
            (main + c.main_cells(), aux + c.aux_cells())
        })
}

/// `LFM_BALU`'s constraint set: today's, or a test's mutant
/// (`balu::test_mutant`).
fn balu_constraints() -> balu::BaluConstraints {
    #[cfg(test)]
    if let Some(c) = balu::test_mutant::get() {
        return c;
    }
    balu::BaluConstraints::default()
}

pub struct LfmAirs {
    const_: LfmAir<EmptyConstraints>,
    balu: LfmAir<balu::BaluConstraints>,
    xalu: LfmAir<xalu::XaluConstraints>,
    select: LfmAir<select::SelectConstraints>,
    bitdec: LfmAir<bitdec::BitDecConstraints>,
    hash: LfmAir<hash::HashConstraints>,
    /// `LFM_HASH` chunks 1.., each with its own preprocessed root — empty
    /// for an unsplit program. Placed right after [`Self::hash`] in the frozen
    /// order, as the `LFM_BLAKE3` chunks are expanded in place.
    hash_tail: Vec<LfmAir<hash::HashConstraints>>,
    keccak: LfmAir<keccak::KeccakAdapterConstraints>,
    lanes: LfmAir<EmptyConstraints>,
    hint: LfmAir<EmptyConstraints>,
    public: LfmAir<EmptyConstraints>,
    range: LfmAir<EmptyConstraints>,
    /// The BLAKE3 compression chip — a real constrained chip, unlike
    /// `LFM_KECCAK`, which is an adapter that delegates its permutation to the
    /// hosted family. Its AIR and its trace filler live in
    /// [`super::blake3_chip`] rather than in `chips.rs` for that reason: there
    /// is nothing here to adapt, only a chip to name.
    ///
    /// One instance per chunk (see [`super::chunking::Blake3Chunking`]). Unlike
    /// `KECCAK_RND`'s vector below, the instances are NOT identical: each carries
    /// its own chunk's preprocessed root, so they are built from the supplied
    /// root slice rather than in a loop over one argument set.
    blake3: Vec<LfmAir<blake3_chip::Blake3LfmConstraints>>,
    /// One instance per `KECCAK_RND` chunk. Every instance is the identical
    /// AIR — chunking changes only how many rows each one carries — so they
    /// are built in a loop rather than named individually.
    keccak_rnd: Vec<LfmAir<keccak_rnd::KeccakRndConstraints>>,
    keccak_rc: LfmAir<EmptyConstraints>,
    bitwise: LfmAir<EmptyConstraints>,
    /// Which hash families this set instantiates. An unused family's AIRs may
    /// still be BUILT (construction is free — there is no keygen here) but are
    /// not offered to the prover or the verifier, so a proof never carries them.
    chip_set: ChipSet,
    /// The merged AIRs (`LAMBDA_VM_ZF_LFM_MERGE`), one per group of
    /// [`Self::merge_plan`], in its order. Empty until [`Self::with_merge`]
    /// adds them: one AIR a chip.
    merged: Vec<LfmAir<MergedConstraints>>,
    /// Which chips each merged AIR holds. A merged chip's own AIR is still
    /// built, like an absent family's, and never offered: the merged AIR stands
    /// at its first chip's place in the frozen order and the rest leave it.
    merge_plan: MergePlan,
}

/// Builds an AIR with **no** preprocessed columns — `KECCAK_RND` only.
fn build_air_no_prep<CS: ConstraintSet<F, E> + 'static>(
    num_columns: usize,
    interactions: Vec<BusInteraction>,
    options: &ProofOptions,
    constraint_set: CS,
    name: &'static str,
) -> LfmAir<CS> {
    AirWithBuses::new(
        num_columns,
        AuxiliaryTraceBuildData { interactions },
        options,
        1,
        constraint_set,
    )
    .with_name(name)
}

/// [`build_air`] for a table outside the fixed chip set (the lean BLAKE3
/// tables, `b3l_tables`): the same AIR shape, named and with its preprocessed
/// count, under the root given.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_lfm_air<CS: ConstraintSet<F, E> + 'static>(
    num_columns: usize,
    interactions: Vec<BusInteraction>,
    options: &ProofOptions,
    constraint_set: CS,
    name: &'static str,
    root: Commitment,
    num_prep: usize,
) -> LfmAir<CS> {
    build_air(
        num_columns,
        interactions,
        options,
        constraint_set,
        name,
        root,
        num_prep,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_air<CS: ConstraintSet<F, E> + 'static>(
    num_columns: usize,
    interactions: Vec<BusInteraction>,
    options: &ProofOptions,
    constraint_set: CS,
    name: &'static str,
    root: Commitment,
    num_prep: usize,
) -> LfmAir<CS> {
    AirWithBuses::new(
        num_columns,
        AuxiliaryTraceBuildData { interactions },
        options,
        1,
        constraint_set,
    )
    .with_name(name)
    .with_preprocessed(root, num_prep)
}

impl LfmAirs {
    /// Builds the chip set against the supplied (registry-resolved or
    /// freshly built) instruction-column-group roots, in the frozen order,
    /// with `KECCAK_RND` instantiated `keccak_rnd_chunks` times and `LFM_BLAKE3`
    /// once.
    ///
    /// A zero chunk count builds no `KECCAK_RND` at all; callers on the verify
    /// path must reject that shape before getting here rather than relying on
    /// the resulting AIR-count mismatch (`verify_against` does).
    pub fn new(
        roots: &[Commitment; NUM_LFM_CHIPS],
        options: &ProofOptions,
        keccak_rnd_chunks: usize,
        chip_set: ChipSet,
    ) -> Self {
        Self::new_with_hasher(
            roots,
            options,
            keccak_rnd_chunks,
            HasherKind::default(),
            chip_set,
        )
    }

    /// [`LfmAirs::new`] with the `LFM_HASH` permutation chosen explicitly.
    ///
    /// The hasher is a construction-time property of the AIR set because the
    /// chip bakes its round constants into its constraints: the same `hasher`
    /// must reach execution and trace generation, which is what
    /// `proof::lfm_prove_with_hasher` guarantees. Nothing else in the set moves
    /// — the preprocessed prefix is the instruction column group, which no
    /// hasher changes, so the preprocessed roots and the program digest are
    /// hasher-independent.
    pub fn new_with_hasher(
        roots: &[Commitment; NUM_LFM_CHIPS],
        options: &ProofOptions,
        keccak_rnd_chunks: usize,
        hasher: HasherKind,
        chip_set: ChipSet,
    ) -> Self {
        // The unchunked `LFM_BLAKE3`: slot 11's root IS chunk 0's root, so a
        // one-element window over the array is the whole of what a single-table
        // program supplies. See [`Self::new_chunked`].
        Self::new_chunked(
            roots,
            &roots[BLAKE3_SLOT..=BLAKE3_SLOT],
            options,
            keccak_rnd_chunks,
            hasher,
            chip_set,
        )
    }

    /// [`LfmAirs::new_with_hasher`] with `LFM_BLAKE3` instantiated once per
    /// supplied chunk root.
    ///
    /// The general constructor. `blake3_roots` is a slice rather than a count
    /// because the chunks are not interchangeable: each commits its own slice of
    /// the instruction column group, so each AIR needs its own preprocessed
    /// root. `blake3_roots[0]` must be `roots[BLAKE3_SLOT]` — the digest binds
    /// chunk 0 through the roots array and the rest through
    /// [`LfmArtifacts::blake3_chunk_roots`](super::registry::LfmArtifacts::blake3_chunk_roots)
    /// — and an empty slice builds no instance at all, which is the shape an
    /// absent BLAKE3 family has.
    #[allow(clippy::too_many_arguments)]
    pub fn new_chunked(
        roots: &[Commitment; NUM_LFM_CHIPS],
        blake3_roots: &[Commitment],
        options: &ProofOptions,
        keccak_rnd_chunks: usize,
        hasher: HasherKind,
        chip_set: ChipSet,
    ) -> Self {
        debug_assert!(
            blake3_roots
                .first()
                .is_none_or(|first| *first == roots[BLAKE3_SLOT]),
            "LFM_BLAKE3 chunk 0's root must be the roots array's slot-11 entry — \
             the digest binds chunk 0 there and the rest as a tail, so a pair that \
             disagrees describes two different programs"
        );
        LfmAirs {
            const_: build_air(
                const_::cols::NUM_COLUMNS,
                const_::bus_interactions(),
                options,
                EmptyConstraints,
                LFM_CHIP_NAMES[0],
                roots[0],
                layout::const_::PREP_WIDTH,
            ),
            balu: build_air(
                balu::cols::NUM_COLUMNS,
                balu::bus_interactions(),
                options,
                balu_constraints(),
                LFM_CHIP_NAMES[1],
                roots[1],
                layout::balu::PREP_WIDTH,
            ),
            xalu: build_air(
                xalu::cols::NUM_COLUMNS,
                xalu::bus_interactions(),
                options,
                xalu::XaluConstraints,
                LFM_CHIP_NAMES[2],
                roots[2],
                layout::xalu::PREP_WIDTH,
            ),
            select: build_air(
                select::cols::NUM_COLUMNS,
                select::bus_interactions(),
                options,
                select::SelectConstraints,
                LFM_CHIP_NAMES[3],
                roots[3],
                layout::select::PREP_WIDTH,
            ),
            bitdec: build_air(
                bitdec::cols::NUM_COLUMNS,
                bitdec::bus_interactions(),
                options,
                bitdec::BitDecConstraints,
                LFM_CHIP_NAMES[4],
                roots[4],
                layout::bitdec::PREP_WIDTH,
            ),
            hash: build_air(
                hash::num_columns(hasher),
                hash::bus_interactions(hasher),
                options,
                hash::HashConstraints { kind: hasher },
                LFM_CHIP_NAMES[5],
                roots[5],
                layout::hash::PREP_WIDTH,
            ),
            hash_tail: Vec::new(),
            keccak: build_air(
                keccak::cols::NUM_COLUMNS,
                keccak::bus_interactions(),
                options,
                keccak::KeccakAdapterConstraints,
                LFM_CHIP_NAMES[6],
                roots[6],
                layout::keccak::PREP_WIDTH,
            ),
            lanes: build_air(
                lanes::cols::NUM_COLUMNS,
                lanes::bus_interactions(),
                options,
                EmptyConstraints,
                LFM_CHIP_NAMES[7],
                roots[7],
                layout::lanes::PREP_WIDTH,
            ),
            hint: build_air(
                hint::cols::NUM_COLUMNS,
                hint::bus_interactions(),
                options,
                EmptyConstraints,
                LFM_CHIP_NAMES[8],
                roots[8],
                layout::hint::PREP_WIDTH,
            ),
            public: build_air(
                public::cols::NUM_COLUMNS,
                public::bus_interactions(),
                options,
                EmptyConstraints,
                LFM_CHIP_NAMES[9],
                roots[9],
                layout::public::PREP_WIDTH,
            ),
            range: build_air(
                range::cols::NUM_COLUMNS,
                range::bus_interactions(),
                options,
                EmptyConstraints,
                LFM_CHIP_NAMES[10],
                roots[10],
                layout::range::PREP_WIDTH,
            ),
            blake3: blake3_roots
                .iter()
                .map(|root| {
                    build_air(
                        blake3_chip::cols::NUM_COLUMNS,
                        blake3_chip::bus_interactions(),
                        options,
                        blake3_chip::Blake3LfmConstraints,
                        LFM_CHIP_NAMES[BLAKE3_SLOT],
                        *root,
                        layout::blake3::PREP_WIDTH,
                    )
                })
                .collect(),
            // KECCAK_RND has no preprocessed columns: `roots[KECCAK_RND_SLOT]`
            // is the all-zero sentinel and is never consulted. Its correctness
            // is entirely its own constraints plus bus balance, both
            // program-independent, so there is nothing for a root to pin —
            // and nothing that differs between chunks either, which is why
            // every instance is built from the same arguments.
            keccak_rnd: (0..keccak_rnd_chunks)
                .map(|_| {
                    build_air_no_prep(
                        keccak_rnd::cols::NUM_COLUMNS,
                        keccak_rnd::bus_interactions(),
                        options,
                        keccak_rnd::KeccakRndConstraints,
                        LFM_CHIP_NAMES[KECCAK_RND_SLOT],
                    )
                })
                .collect(),
            keccak_rc: build_air(
                keccak_rc::cols::NUM_COLUMNS,
                keccak_rc::bus_interactions(),
                options,
                EmptyConstraints,
                LFM_CHIP_NAMES[13],
                roots[13],
                keccak_rc::NUM_PRECOMPUTED_COLS,
            ),
            bitwise: build_air(
                bitwise::cols::NUM_COLUMNS,
                bitwise::bus_interactions(),
                options,
                EmptyConstraints,
                LFM_CHIP_NAMES[14],
                roots[14],
                bitwise::NUM_PRECOMPUTED_COLS,
            ),
            chip_set,
            merged: Vec::new(),
            merge_plan: Vec::new(),
        }
    }

    /// This set with the merged AIRs `merge` describes: each group's chips
    /// side by side ([`super::merge`]), against the group's own preprocessed
    /// root. An empty `merge` leaves the set as it is.
    ///
    /// ★ The ONE door every merged AIR set goes through — the prover, the host
    /// verifier, the leg's derivation (`DerivedChild`) and the harvest — so the
    /// checks live here: the merge must be well formed against the program's
    /// per-slot `log_heights` ([`LfmMerge::check`]: two or more chips, slot
    /// order, no chip twice, every chip at the merged height), every part body
    /// must be one the remap translates ([`super::merge::audit_body`]) and every
    /// bus packing must stay contiguous ([`super::merge::remap_interaction`]).
    /// `Err` otherwise; nothing is built.
    ///
    /// A merged AIR has no one-row root: the format refuses the merge beside
    /// one-row openings (`ZfFormat::check_lfm_merge`).
    pub fn with_merge(
        mut self,
        merge: &LfmMerge,
        log_heights: &[u8; NUM_LFM_CHIPS],
        options: &ProofOptions,
    ) -> Result<Self, String> {
        merge.check(log_heights)?;
        let mut merged = Vec::with_capacity(merge.tables.len());
        for t in &merge.tables {
            let layout = MergedLayout::of(&t.chips);
            let name = super::merge::merged_name(&t.chips);
            merged.push(
                AirWithBuses::new(
                    layout.num_columns,
                    AuxiliaryTraceBuildData {
                        interactions: super::merge::merged_interactions(&layout)?,
                    },
                    options,
                    1,
                    MergedConstraints::new(&layout)?,
                )
                .with_name(&name)
                .with_preprocessed(t.root, layout.num_prep),
            );
        }
        self.merged = merged;
        self.merge_plan = merge.plan();
        Ok(self)
    }

    /// The chips each merged AIR holds, in AIR order.
    pub fn merge_plan(&self) -> &MergePlan {
        &self.merge_plan
    }

    /// Where chip slot `slot` stands under this set's merge.
    fn role(&self, slot: usize) -> SlotRole {
        super::merge::role(&self.merge_plan, slot)
    }

    /// Pushes chip `slot`'s AIR in the frozen order: its own, its merged AIR
    /// (at the merged AIR's first chip), or nothing (a later merged chip).
    fn push_ref<'a>(&'a self, refs: &mut Vec<DynLfmAir<'a>>, slot: usize, own: DynLfmAir<'a>) {
        match self.role(slot) {
            SlotRole::Own => refs.push(own),
            SlotRole::First(g) => refs.push(&self.merged[g]),
            SlotRole::Member => {}
        }
    }

    /// This set with every preprocessed chip's ONE-ROW (S2) root attached:
    /// what `precomputed_commitment_for(Row)` returns when the STARK prover or
    /// verifier resolves that chip to one row. Without it a one-row chip is a
    /// hard miss, never a recompute. `KECCAK_RND` has no preprocessed columns.
    pub fn with_one_row_roots(mut self, one_row: &super::registry::LfmOneRowRoots) -> Self {
        let r = &one_row.roots;
        self.const_ = self.const_.with_one_row_commitment(r[0]);
        self.balu = self.balu.with_one_row_commitment(r[1]);
        self.xalu = self.xalu.with_one_row_commitment(r[2]);
        self.select = self.select.with_one_row_commitment(r[3]);
        self.bitdec = self.bitdec.with_one_row_commitment(r[4]);
        self.hash = self.hash.with_one_row_commitment(r[5]);
        self.hash_tail = std::mem::take(&mut self.hash_tail)
            .into_iter()
            .enumerate()
            .map(|(i, air)| {
                air.with_one_row_commitment(one_row.hash_chunk_roots.get(i + 1).copied())
            })
            .collect();
        self.keccak = self.keccak.with_one_row_commitment(r[6]);
        self.lanes = self.lanes.with_one_row_commitment(r[7]);
        self.hint = self.hint.with_one_row_commitment(r[8]);
        self.public = self.public.with_one_row_commitment(r[9]);
        self.range = self.range.with_one_row_commitment(r[10]);
        self.blake3 = std::mem::take(&mut self.blake3)
            .into_iter()
            .enumerate()
            .map(|(i, air)| air.with_one_row_commitment(one_row.blake3_chunk_roots.get(i).copied()))
            .collect();
        self.keccak_rc = self.keccak_rc.with_one_row_commitment(r[13]);
        self.bitwise = self.bitwise.with_one_row_commitment(r[14]);
        self
    }

    /// Number of `KECCAK_RND` instances this set was built with.
    pub fn keccak_rnd_chunks(&self) -> usize {
        self.keccak_rnd.len()
    }

    /// Number of `LFM_BLAKE3` instances this set was built with.
    pub fn blake3_chunks(&self) -> usize {
        self.blake3.len()
    }

    /// This set with `LFM_HASH` split over `hash_roots`: chunk 0 stays
    /// the slot-5 AIR, and chunks 1.. are built from `hash_roots[1..]` under the
    /// same hasher. A one-element slice adds nothing.
    ///
    /// Call before [`Self::with_one_row_roots`], which attaches each chunk's
    /// one-row root to the instances present.
    pub fn with_hash_tail(
        mut self,
        hash_roots: &[Commitment],
        options: &ProofOptions,
        hasher: HasherKind,
    ) -> Self {
        self.hash_tail = hash_roots
            .iter()
            .skip(1)
            .map(|root| {
                build_air(
                    hash::num_columns(hasher),
                    hash::bus_interactions(hasher),
                    options,
                    hash::HashConstraints { kind: hasher },
                    LFM_CHIP_NAMES[HASH_SLOT],
                    *root,
                    layout::hash::PREP_WIDTH,
                )
            })
            .collect();
        self
    }

    /// The AIR set a program's artifacts describe: roots, `KECCAK_RND` and
    /// `LFM_BLAKE3` chunks, the `LFM_HASH` chunks, the hasher, the mask, the
    /// one-row roots and the merged AIRs — every piece from the artifacts, none
    /// from a proof. The same set `proof::verify_against_artifacts` builds piece
    /// by piece; a caller holding artifacts (the node's child harvest) builds it
    /// here. `Err` when the artifacts' merge is refused ([`Self::with_merge`]).
    pub fn for_artifacts(
        artifacts: &super::registry::LfmArtifacts,
        options: &ProofOptions,
    ) -> Result<Self, String> {
        let mut airs = Self::new_chunked(
            &artifacts.roots,
            &artifacts.blake3_chunk_roots,
            options,
            artifacts.keccak_rnd_chunks,
            artifacts.hasher,
            artifacts.chip_set,
        )
        .with_hash_tail(&artifacts.hash_chunk_roots, options, artifacts.hasher);
        if let Some(one_row) = &artifacts.one_row_roots {
            airs = airs.with_one_row_roots(one_row);
        }
        airs.with_merge(&artifacts.merge, &artifacts.log_heights, options)
    }

    /// Number of `LFM_HASH` instances this set was built with — one unless the
    /// hash split divided the table.
    pub fn hash_chunks(&self) -> usize {
        1 + self.hash_tail.len()
    }

    /// Verify-side projection, frozen order (must match `air_trace_pairs`).
    pub fn air_refs(&self) -> Vec<DynLfmAir<'_>> {
        let mut refs: Vec<DynLfmAir<'_>> = vec![&self.const_];
        // A merged chip gives its place to its merged AIR, or leaves the
        // order; with no merge every chip pushes its own AIR, as always.
        self.push_ref(&mut refs, 1, &self.balu);
        refs.push(&self.xalu);
        self.push_ref(&mut refs, 3, &self.select);
        refs.push(&self.bitdec);
        refs.push(&self.hash);
        refs.extend(self.hash_tail.iter().map(|a| a as DynLfmAir<'_>));
        // The frozen order is unchanged; an absent family leaves a hole in it
        // rather than moving anything after it.
        if self.chip_set.keccak {
            refs.push(&self.keccak);
        }
        self.push_ref(&mut refs, 7, &self.lanes);
        self.push_ref(&mut refs, 8, &self.hint);
        refs.push(&self.public);
        refs.push(&self.range);
        if self.chip_set.blake3 {
            refs.extend(self.blake3.iter().map(|a| a as DynLfmAir<'_>));
        }
        if self.chip_set.keccak {
            refs.extend(self.keccak_rnd.iter().map(|a| a as DynLfmAir<'_>));
            refs.push(&self.keccak_rc);
        }
        if self.chip_set.bitwise {
            refs.push(&self.bitwise);
        }
        refs
    }

    /// Each sub-proof's trace log-height, in [`Self::air_refs`]' frozen order,
    /// from `artifacts` alone — what a parent's emitter needs to derive its
    /// child's shapes without the child's proof. `None` when the keccak family
    /// is present: `KECCAK_RND`'s chunk heights are its workload's, which the
    /// artifacts do not carry.
    pub fn log_heights_in_air_order(artifacts: &super::registry::LfmArtifacts) -> Option<Vec<u8>> {
        let set = artifacts.chip_set;
        if set.keccak {
            return None;
        }
        let h = &artifacts.log_heights;
        // A merged AIR stands at its first chip and shares its chips' height;
        // its later chips leave the order (`air_refs`).
        let plan = artifacts.merge.plan();
        let in_order = |slots: std::ops::Range<usize>| -> Vec<u8> {
            slots
                .filter(|&s| super::merge::role(&plan, s) != SlotRole::Member)
                .map(|s| h[s])
                .collect()
        };
        let mut out: Vec<u8> = in_order(0..HASH_SLOT);
        out.extend(artifacts.hash_chunk_log_heights.iter().copied());
        out.extend(in_order(KECCAK_SLOT + 1..BLAKE3_SLOT));
        if set.blake3 {
            out.extend(artifacts.blake3_chunk_log_heights.iter().copied());
        }
        if set.bitwise {
            out.push(h[BITWISE_SLOT]);
        }
        Some(out)
    }

    /// Prove-side projection, frozen order (must match `air_refs`).
    ///
    /// When the keccak family is present, `traces.keccak_rnd` must have exactly
    /// one trace per chunk; a mismatch would silently shorten the pair list
    /// under `zip`, so it is asserted. When the family is ABSENT the counts
    /// legitimately differ: trace building is mask-blind (the chunk split
    /// always yields at least one, empty, trace), and the mask simply never
    /// pairs it — so the assert is gated, or every keccak-less program would
    /// panic any debug-profile prove while release proved fine.
    ///
    /// `traces.blake3` is asserted the same way and gated for the same reason:
    /// slot 11's group is committed for every program, so the split always
    /// yields at least one trace, and a BLAKE3-less program simply never pairs
    /// it.
    #[allow(clippy::type_complexity)]
    pub fn air_trace_pairs<'a>(
        &'a self,
        traces: &'a mut LfmTraces,
    ) -> Vec<(DynLfmAir<'a>, &'a mut TraceTable<F, E>, &'a ())> {
        debug_assert!(
            !self.chip_set.keccak || self.keccak_rnd.len() == traces.keccak_rnd.len(),
            "KECCAK_RND chunk count differs between the AIR set and the traces \
             — artifacts and traces were built from different chunking policies"
        );
        debug_assert!(
            !self.chip_set.blake3 || self.blake3.len() == traces.blake3.len(),
            "LFM_BLAKE3 chunk count differs between the AIR set and the traces \
             — artifacts and traces were built from different chunking policies"
        );
        // The trace builder skips BITWISE's `2^20`-row fill when the mask IT
        // derives drops the table, and it drops the table only for a program
        // whose chips send it nothing — so every multiplicity would be zero. A
        // set whose artifacts keep BITWISE for such a program (built under
        // `KEEP_BITWISE_ENV`, or under a different setting than this process)
        // gets exactly that all-zero table here: which programs keep BITWISE is
        // the artifacts' decision, and no proof depends on the process setting.
        if self.chip_set.bitwise && traces.bitwise.num_rows() == 0 {
            traces.bitwise = crate::tables::bitwise::generate_bitwise_trace();
        }
        // The merged tables, one per merged AIR, in its order: a trace set
        // filled under another merge is the caller's to refuse
        // (`proof::prove_traces_under`), so only a debug build checks here.
        debug_assert_eq!(
            traces.merge_plan, self.merge_plan,
            "the traces were filled under another merge than the AIR set's"
        );
        let mut merged: Vec<Option<&'a mut TraceTable<F, E>>> =
            traces.merged.iter_mut().map(Some).collect();
        let mut pairs: Vec<(DynLfmAir<'a>, &'a mut TraceTable<F, E>, &'a ())> =
            vec![(&self.const_, &mut traces.const_, &())];
        // A merged chip gives its place to its merged AIR and table, or leaves
        // the order — `air_refs`' rule, pair by pair.
        let mut push = |pairs: &mut Vec<(DynLfmAir<'a>, &'a mut TraceTable<F, E>, &'a ())>,
                        slot: usize,
                        air: DynLfmAir<'a>,
                        trace: &'a mut TraceTable<F, E>| {
            match self.role(slot) {
                SlotRole::Own => pairs.push((air, trace, &())),
                SlotRole::First(g) => {
                    if let Some(t) = merged.get_mut(g).and_then(Option::take) {
                        pairs.push((&self.merged[g], t, &()));
                    }
                }
                SlotRole::Member => {}
            }
        };
        push(&mut pairs, 1, &self.balu, &mut traces.balu);
        pairs.push((&self.xalu, &mut traces.xalu, &()));
        push(&mut pairs, 3, &self.select, &mut traces.select);
        pairs.push((&self.bitdec, &mut traces.bitdec, &()));
        pairs.push((&self.hash, &mut traces.hash, &()));
        assert_eq!(
            self.hash_tail.len(),
            traces.hash_tail.len(),
            "LFM_HASH chunk count differs between the AIR set and the traces \
             — artifacts and traces were built from different hash-split policies"
        );
        pairs.extend(
            self.hash_tail
                .iter()
                .zip(traces.hash_tail.iter_mut())
                .map(|(air, trace)| (air as DynLfmAir<'a>, trace, &())),
        );
        // Same gating as `air_refs`, in the same order — these two ARE the
        // proof's layout and must move together.
        if self.chip_set.keccak {
            pairs.push((&self.keccak, &mut traces.keccak, &()));
        }
        push(&mut pairs, 7, &self.lanes, &mut traces.lanes);
        push(&mut pairs, 8, &self.hint, &mut traces.hint);
        pairs.push((&self.public, &mut traces.public, &()));
        pairs.push((&self.range, &mut traces.range, &()));
        if self.chip_set.blake3 {
            pairs.extend(
                self.blake3
                    .iter()
                    .zip(traces.blake3.iter_mut())
                    .map(|(air, trace)| (air as DynLfmAir<'a>, trace, &())),
            );
        }
        if self.chip_set.keccak {
            pairs.extend(
                self.keccak_rnd
                    .iter()
                    .zip(traces.keccak_rnd.iter_mut())
                    .map(|(air, trace)| (air as DynLfmAir<'a>, trace, &())),
            );
            pairs.push((&self.keccak_rc, &mut traces.keccak_rc, &()));
        }
        if self.chip_set.bitwise {
            pairs.push((&self.bitwise, &mut traces.bitwise, &()));
        }
        pairs
    }
}
