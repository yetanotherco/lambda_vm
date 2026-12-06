//! `LfmAirs` — the machine's fixed chip AIR set, a sibling of `VmAirs`.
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

use crate::tables::bitwise;

use super::blake3_chip;
use super::chips::{balu, bitdec, const_, hash, hint, lanes, public, range, select, xalu};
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
/// This is the count of chip *classes*, and the width of the roots and
/// log-heights arrays. `LFM_BLAKE3` (slot 10) and `LFM_HASH` (slot 5) may each
/// be instantiated more than once — see [`ChipSet::num_airs`] — but their chunk
/// counts are program shape, not shape negotiated on the verify path.
pub const NUM_LFM_CHIPS: usize = 12;
pub const LFM_CHIP_NAMES: [&str; NUM_LFM_CHIPS] = [
    "LFM_CONST",
    "LFM_BALU",
    "LFM_XALU",
    "LFM_SELECT",
    "LFM_BITDEC",
    "LFM_HASH",
    "LFM_LANES",
    "LFM_HINT",
    "LFM_PUBLIC",
    "LFM_RANGE",
    "LFM_BLAKE3",
    "BITWISE",
];

/// Slot of `LFM_HASH`, the class the hash split may divide in two
/// ([`super::chunking::HashChunking`]): chunk 0 is this slot's AIR, root and
/// height, and chunk 1 follows it in the AIR order.
pub const HASH_SLOT: usize = 5;
/// Slot of `LFM_BLAKE3`, the machine's second splittable class
/// ([`super::chunking::Blake3Chunking`]): its chunks sit contiguously at 10..,
/// so the frozen order is the class order with each splittable class expanded
/// in place.
pub const BLAKE3_SLOT: usize = 10;
/// Slot of `BITWISE`, the one class [`ChipSet::bitwise`] gates. Not a family
/// chip: `LFM_BLAKE3` and the BLAKE3 hash socket send to it.
pub const BITWISE_SLOT: usize = 11;
/// The slots of the four chips the merge may take (`super::merge`).
pub const BALU_SLOT: usize = 1;
pub const SELECT_SLOT: usize = 3;
pub const LANES_SLOT: usize = 6;
pub const HINT_SLOT: usize = 7;

/// AIR instances (and sub-proofs) in a proof whose `LFM_BLAKE3` is split into
/// `blake3_chunks`.
pub const fn num_lfm_airs(blake3_chunks: usize) -> usize {
    ChipSet::FULL.num_airs(blake3_chunks)
}

/// ★ Which optional chip groups a program instantiates.
///
/// A chip group a program does not use is a whole AIR per chip — commitment,
/// Merkle tree, opening — for zero rows, so it is dropped.
///
/// ## Scope: the optional chips only
///
/// Deliberately NOT "drop any chip with no rows". Most programs leave several
/// chips at the four-row floor (`TrivialV0` leaves eight), and dropping those
/// would dissolve the fixed-machine property for every program.
///
/// ## Why this does not negotiate shape on the verify path
///
/// `airs.rs`' header refuses a program-dependent chip set *negotiated from the
/// proof*, and names the exception: shape "read from the registry, not
/// negotiated on the verify path" is legitimate. The mask is computed from the
/// compiled program at bless time, stored in the registry entry, and folded
/// into `program_id` via [`Self::as_tag`] — so a verifier takes it from the
/// entry it resolved, never from the prover. There is no prover assertion here
/// to attack, which makes this a strictly stronger position than the RV64
/// side's conditional BLAKE3 table.
///
/// ## What decides it
///
/// A program's own compiled groups.
///
/// ## `BITWISE`
///
/// [`Self::bitwise`] is on exactly when some chip this mask instantiates has an
/// interaction on a bus `BITWISE` receives ([`Self::bitwise_required`]), or for
/// every program under [`KEEP_BITWISE_ENV`]. Derived from the chips' own
/// interaction lists rather than from the `LFM_BLAKE3` bit, because the hash
/// chip is a `BITWISE` sender under one hasher (`HasherKind::Blake3`) and not
/// under the others.
///
/// ## `LFM_HASH`
///
/// [`Self::hash`] is on exactly
/// when the program has a hash row. A program with none has an all-padding
/// `LFM_HASH` group (validator check 6), and every interaction of the chip has
/// a preprocessed multiplicity, so the table adds an exact zero to the
/// `LfmMem` balance and touches no other bus: dropping it removes a term that
/// is zero for every witness. A W-LFM program never has a hash row (the
/// levels' socket admits none): `wlfm::check_chip_set` refuses the bit, so
/// every W-LFM program drops the table, and `wlfm::wlfm_shape` derives the
/// mask from the program's rows, never from a proof.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChipSet {
    /// `LFM_BLAKE3`.
    pub blake3: bool,
    /// `BITWISE`, the fixed `2^20`-row byte-lookup table. Off for a program
    /// whose chips send it nothing, unless [`KEEP_BITWISE_ENV`] keeps it.
    pub bitwise: bool,
    /// `LFM_HASH` and its chunks. Off for a program with no hash row.
    pub hash: bool,
}

/// ★ `LAMBDA_VM_LFM_KEEP_BITWISE=1` keeps `BITWISE` in every program this
/// process builds: the machine as it was before the table became conditional,
/// every tag, AIR list, trace and `program_id` byte for byte — the A/B arm and
/// the rollback switch.
///
/// By default a program carries `BITWISE` only when one of its instantiated
/// chips sends it a lookup ([`ChipSet::bitwise_required`]). Every recursion
/// program of the WHIR pipeline sends none. Each of those proves one
/// sub-proof fewer and its parent re-verifies one fewer — a `2^20`-row table,
/// 26.2 M census cells a proof.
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

/// Whether this process keeps `BITWISE` in every program it builds
/// ([`KEEP_BITWISE_ENV`]). Read once; prints the setting either way — to stderr,
/// so a generator's stdout stays its output — and a log states which programs
/// it proved.
pub fn keep_bitwise() -> bool {
    static KEEP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *KEEP.get_or_init(|| {
        // Unset keeps the default: drop the table where nothing sends to it.
        let keep = math::env_word::switch_or(KEEP_BITWISE_ENV, false);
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

impl ChipSet {
    /// Every optional chip.
    pub const FULL: Self = Self {
        blake3: true,
        bitwise: true,
        hash: true,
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
            program.groups.blake3.real_rows > 0,
            program.groups.hash.real_rows > 0,
            hasher,
            drop_unused_bitwise,
        )
    }

    /// [`Self::for_program_under`] from whether the program has BLAKE3 rows
    /// and hash rows, the only two of its facts the mask reads.
    pub fn for_rows_under(
        blake3: bool,
        hash: bool,
        hasher: HasherKind,
        drop_unused_bitwise: bool,
    ) -> Self {
        let families = Self {
            blake3,
            bitwise: true,
            hash,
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
    /// excluded. One `LFM_BLAKE3` instance stands for all its chunks: they are
    /// the identical AIR up to their roots.
    fn instantiated_interactions(self, hasher: HasherKind) -> Vec<BusInteraction> {
        let mut all = Vec::new();
        all.extend(const_::bus_interactions());
        all.extend(balu::bus_interactions());
        all.extend(xalu::bus_interactions());
        all.extend(select::bus_interactions());
        all.extend(bitdec::bus_interactions());
        if self.hash {
            all.extend(hash::bus_interactions(hasher));
        }
        all.extend(lanes::bus_interactions());
        all.extend(hint::bus_interactions());
        all.extend(public::bus_interactions());
        all.extend(range::bus_interactions());
        if self.blake3 {
            all.extend(blake3_chip::bus_interactions());
        }
        all
    }

    /// Sub-proofs a proof under this mask carries.
    pub const fn num_airs(self, blake3_chunks: usize) -> usize {
        // Every class less LFM_BLAKE3 (counted per chunk below). BITWISE is
        // among them and leaves when no instantiated chip sends it a lookup,
        // and LFM_HASH (one instance here) leaves with the program's hash rows.
        let mut n = NUM_LFM_CHIPS - 1;
        if self.blake3 {
            n += blake3_chunks;
        }
        if !self.bitwise {
            n -= 1;
        }
        if !self.hash {
            n -= 1;
        }
        n
    }

    /// `LFM_BLAKE3` instances under this mask. Zero when the chip is absent —
    /// the chunking policy's own floor of one exists to keep an unused chip
    /// present, which is the decision this reverses.
    pub fn blake3_chunks(self, policy_chunks: usize) -> usize {
        if self.blake3 { policy_chunks } else { 0 }
    }

    /// One byte, folded into `program_id`. The mask is program shape, so a
    /// build under a different mask is a different program identity by name —
    /// not merely by a root that happens to differ.
    ///
    /// The bit layout is frozen: bit 0 belonged to the retired keccak family
    /// and is always zero. `BITWISE` rides bit 2 INVERTED — set when the table
    /// is dropped — so every mask that keeps it has the tag it had before the
    /// table became conditional. `LFM_HASH` rides bit 3, inverted for the same
    /// reason: a mask that keeps the table keeps its byte, and the W-LFM mask
    /// (no `LFM_BLAKE3`, no `BITWISE`, no `LFM_HASH`) is `0b1100`.
    pub const fn as_tag(self) -> u8 {
        ((self.blake3 as u8) << 1) | ((!self.bitwise as u8) << 2) | ((!self.hash as u8) << 3)
    }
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
    /// under a power of two (`LFM_BLAKE3` at a `2^k` row cap: exactly full), so a full
    /// chunk permanently reads ~0% headroom and yet can never cross one — the
    /// policy emits another chunk instead. Watching these would be watching a
    /// false alarm that is always on.
    Chunked,
}

/// One chip instance's trace geometry, as the cell instrument sees it.
///
/// The per-chip decomposition of [`lfm_cell_counts`] — that function sums
/// exactly these rows, so a census and a total can never disagree. `name` is not
/// unique: every `LFM_BLAKE3` chunk reports under the same chip name, which is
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
/// (the split chips' chunks expanded, so the vector has one entry per sub-proof).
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
    // Every chip class, in slot order.
    let per_chip: [ChipShape; NUM_LFM_CHIPS] = [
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
        lookup(
            bitwise::NUM_ROWS as u64,
            bitwise::cols::NUM_COLUMNS,
            bitwise::NUM_PRECOMPUTED_COLS,
            bitwise::bus_interactions().len(),
        ),
    ];
    // The census reports the chips the machine actually instantiates, so it
    // gates on the same mask `air_refs` does — a census that counted an absent
    // chip would describe a different machine than the one being proved,
    // which is precisely what this function's doc promises it cannot.
    let mut census = Vec::with_capacity(per_chip.len() + program.blake3_chunk_count());
    for (class, shape) in per_chip.into_iter().enumerate() {
        let present = match class {
            HASH_SLOT => chip_set.hash,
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
        // `LFM_BLAKE3` expands in place: the class is one entry per chunk, at
        // the chunk's own height.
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
    lanes: LfmAir<EmptyConstraints>,
    hint: LfmAir<EmptyConstraints>,
    public: LfmAir<EmptyConstraints>,
    range: LfmAir<EmptyConstraints>,
    /// The BLAKE3 compression chip. Its AIR and its trace filler live in
    /// [`super::blake3_chip`].
    ///
    /// One instance per chunk (see [`super::chunking::Blake3Chunking`]). The
    /// instances are NOT identical: each carries its own chunk's preprocessed
    /// root, so they are built from the supplied root slice.
    blake3: Vec<LfmAir<blake3_chip::Blake3LfmConstraints>>,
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
    /// Builds the chip set against the supplied instruction-column-group roots,
    /// in the frozen order, with `LFM_BLAKE3` once, under the `LFM_HASH`
    /// permutation `hasher`.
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
        hasher: HasherKind,
        chip_set: ChipSet,
    ) -> Self {
        // The unchunked `LFM_BLAKE3`: its slot's root IS chunk 0's root, so a
        // one-element window over the array is the whole of what a single-table
        // program supplies. See [`Self::new_chunked`].
        Self::new_chunked(
            roots,
            &roots[BLAKE3_SLOT..=BLAKE3_SLOT],
            options,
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
        hasher: HasherKind,
        chip_set: ChipSet,
    ) -> Self {
        debug_assert!(
            blake3_roots
                .first()
                .is_none_or(|first| *first == roots[BLAKE3_SLOT]),
            "LFM_BLAKE3 chunk 0's root must be the roots array's BLAKE3_SLOT entry — \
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
            lanes: build_air(
                lanes::cols::NUM_COLUMNS,
                lanes::bus_interactions(),
                options,
                EmptyConstraints,
                LFM_CHIP_NAMES[6],
                roots[6],
                layout::lanes::PREP_WIDTH,
            ),
            hint: build_air(
                hint::cols::NUM_COLUMNS,
                hint::bus_interactions(),
                options,
                EmptyConstraints,
                LFM_CHIP_NAMES[7],
                roots[7],
                layout::hint::PREP_WIDTH,
            ),
            public: build_air(
                public::cols::NUM_COLUMNS,
                public::bus_interactions(),
                options,
                EmptyConstraints,
                LFM_CHIP_NAMES[8],
                roots[8],
                layout::public::PREP_WIDTH,
            ),
            range: build_air(
                range::cols::NUM_COLUMNS,
                range::bus_interactions(),
                options,
                EmptyConstraints,
                LFM_CHIP_NAMES[9],
                roots[9],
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
            bitwise: build_air(
                bitwise::cols::NUM_COLUMNS,
                bitwise::bus_interactions(),
                options,
                EmptyConstraints,
                LFM_CHIP_NAMES[BITWISE_SLOT],
                roots[BITWISE_SLOT],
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
        self.push_ref(&mut refs, BALU_SLOT, &self.balu);
        refs.push(&self.xalu);
        self.push_ref(&mut refs, SELECT_SLOT, &self.select);
        refs.push(&self.bitdec);
        // The frozen order is unchanged; an absent optional chip leaves a hole
        // in it rather than moving anything after it.
        if self.chip_set.hash {
            refs.push(&self.hash);
            refs.extend(self.hash_tail.iter().map(|a| a as DynLfmAir<'_>));
        }
        self.push_ref(&mut refs, LANES_SLOT, &self.lanes);
        self.push_ref(&mut refs, HINT_SLOT, &self.hint);
        refs.push(&self.public);
        refs.push(&self.range);
        if self.chip_set.blake3 {
            refs.extend(self.blake3.iter().map(|a| a as DynLfmAir<'_>));
        }
        if self.chip_set.bitwise {
            refs.push(&self.bitwise);
        }
        refs
    }

    /// Prove-side projection, frozen order (must match `air_refs`).
    ///
    /// When `LFM_BLAKE3` is present, `traces.blake3` must have exactly one
    /// trace per chunk; a mismatch would silently shorten the pair list under
    /// `zip`, so it is asserted. When the chip is ABSENT the counts
    /// legitimately differ: its group is committed for every program, so the
    /// split always yields at least one trace, and a BLAKE3-less program simply
    /// never pairs it — so the assert is gated.
    #[allow(clippy::type_complexity)]
    pub fn air_trace_pairs<'a>(
        &'a self,
        traces: &'a mut LfmTraces,
    ) -> Vec<(DynLfmAir<'a>, &'a mut TraceTable<F, E>, &'a ())> {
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
        push(&mut pairs, BALU_SLOT, &self.balu, &mut traces.balu);
        pairs.push((&self.xalu, &mut traces.xalu, &()));
        push(&mut pairs, SELECT_SLOT, &self.select, &mut traces.select);
        pairs.push((&self.bitdec, &mut traces.bitdec, &()));
        // The trace builder fills `LFM_HASH` (its four padding rows, for a
        // program with no hash row) whatever the mask; a set without the
        // table never pairs it, as with an absent family.
        if self.chip_set.hash {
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
        }
        // Same gating as `air_refs`, in the same order — these two ARE the
        // proof's layout and must move together.
        push(&mut pairs, LANES_SLOT, &self.lanes, &mut traces.lanes);
        push(&mut pairs, HINT_SLOT, &self.hint, &mut traces.hint);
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
        if self.chip_set.bitwise {
            pairs.push((&self.bitwise, &mut traces.bitwise, &()));
        }
        pairs
    }
}
