//! `LfmAirs` — the machine's fixed chip AIR set, a sibling of `VmAirs`.
//!
//! The chip set never varies; only heights do (per program). A program's
//! preprocessed columns are the verifier's own, derived from the program
//! (`SOUNDNESS.md` §1), so constructing the verify-side AIR set costs nothing:
//! there is no keygen in this framework. Proved and verified as a small block
//! (`wlfm.rs`); **zero `VmAirs` edits** — the sibling-AIR-set property,
//! preserved deliberately.

use stark::config::Commitment;
use stark::constraints::builder::{ConstraintSet, EmptyConstraints};
use stark::lookup::{
    AirWithBuses, AuxiliaryTraceBuildData, BusInteraction, NullBoundaryConstraintBuilder,
};
use stark::proof::options::ProofOptions;
use stark::trace::TraceTable;
use stark::traits::AIR;

use crate::tables::types::{GoldilocksExtension, GoldilocksField};

use super::chips::{balu, bitdec, const_, hint, lanes, public, range, select, xalu};
use super::layout;
use super::trace::LfmTraces;

type F = GoldilocksField;
type E = GoldilocksExtension;

pub type LfmAir<CS> = AirWithBuses<F, E, NullBoundaryConstraintBuilder, (), CS>;
pub type DynLfmAir<'a> = &'a dyn AIR<Field = F, FieldExtension = E, PublicInputs = ()>;

/// The frozen chip order — everywhere: roots, digests, traces, proofs.
///
/// This is the count of chip classes, and the width of the roots and
/// log-heights arrays.
pub const NUM_LFM_CHIPS: usize = 9;
pub const LFM_CHIP_NAMES: [&str; NUM_LFM_CHIPS] = [
    "LFM_CONST",
    "LFM_BALU",
    "LFM_XALU",
    "LFM_SELECT",
    "LFM_BITDEC",
    "LFM_LANES",
    "LFM_HINT",
    "LFM_PUBLIC",
    "LFM_RANGE",
];

/// ★ The byte every W-LFM program's identity folds for its chip set.
///
/// The machine once had optional chip groups (the keccak family, the wide
/// `LFM_BLAKE3` chip, the hosted `BITWISE` table, `LFM_HASH`), each a bit of a
/// mask folded into `program_id`. Every BLAKE3 compression is now a lean
/// table's ([`super::b3l_tables`]), so the set has no optional chip left. The
/// byte keeps the mask's frozen bit layout, so no level identity moves: bit 0
/// (the keccak family) and bit 1 (`LFM_BLAKE3`) are zero; bit 2 (`BITWISE`,
/// inverted: set when the table is dropped) and bit 3 (`LFM_HASH`, inverted)
/// are one.
pub const WLFM_CHIP_TAG: u8 = 0b1100;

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
}

/// One chip instance's trace geometry, as the cell instrument sees it.
///
/// The per-chip decomposition of [`lfm_cell_counts`] — that function sums
/// exactly these rows, so a census and a total can never disagree.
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

/// One entry of [`lfm_chip_census`]'s per-chip table: a chip class's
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

/// Per-chip trace geometry for a compiled program, in the frozen AIR order (one
/// entry per sub-proof).
///
/// Extracted from [`lfm_cell_counts`] rather than written beside it: a second
/// copy of this table is how a census would come to describe a different machine
/// than the one the totals describe.
pub fn lfm_chip_census(program: &super::compiler::LfmProgram) -> Vec<LfmChipCells> {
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
    ];
    per_chip
        .into_iter()
        .enumerate()
        .map(|(class, shape)| LfmChipCells {
            name: LFM_CHIP_NAMES[class],
            rows: shape.padded_rows,
            real_rows: shape.real_rows,
            height_rule: shape.height_rule,
            main_cols: shape.num_cols - shape.prep,
            aux_cols: shape.interactions.div_ceil(2),
        })
        .collect()
}

/// Trace-cell counts for a compiled program, the LFM analogue of the VM's
/// `total_field_elements` / `total_auxiliary_field_elements` (same
/// semantics: main counts base-field value cells excluding preprocessed
/// columns; aux counts extension-field elements, one per aux column per
/// row). This is the kill-risk-3 instrument: machine cells per verification
/// vs the verified proof's own cells.
pub fn lfm_cell_counts(program: &super::compiler::LfmProgram) -> (u64, u64) {
    lfm_chip_census(program)
        .iter()
        .fold((0u64, 0u64), |(main, aux), c| {
            (main + c.main_cells(), aux + c.aux_cells())
        })
}

/// `LFM_BALU`'s constraint set: today's, or a test's mutant
/// (`balu::test_mutant`).
fn balu_constraints() -> balu::BaluConstraints {
    balu::BaluConstraints::default()
}

#[derive(Clone)]
pub struct LfmAirs {
    const_: LfmAir<EmptyConstraints>,
    balu: LfmAir<balu::BaluConstraints>,
    xalu: LfmAir<xalu::XaluConstraints>,
    select: LfmAir<select::SelectConstraints>,
    bitdec: LfmAir<bitdec::BitDecConstraints>,
    lanes: LfmAir<lanes::LanesConstraints>,
    hint: LfmAir<EmptyConstraints>,
    public: LfmAir<EmptyConstraints>,
    range: LfmAir<EmptyConstraints>,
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

/// `_root` is not read: only the removed univariate verifier compared a
/// preprocessed root against the proof.
#[allow(clippy::too_many_arguments)]
fn build_air<CS: ConstraintSet<F, E> + 'static>(
    num_columns: usize,
    interactions: Vec<BusInteraction>,
    options: &ProofOptions,
    constraint_set: CS,
    name: &'static str,
    _root: Commitment,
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
    .with_preprocessed(num_prep)
}

impl LfmAirs {
    /// Builds the chip set against the supplied instruction-column-group roots,
    /// in the frozen order.
    pub fn new(roots: &[Commitment; NUM_LFM_CHIPS], options: &ProofOptions) -> Self {
        Self::new_with(roots, options, false)
    }

    /// [`Self::new`] with `LFM_LANES`' witness-multiplicity gates on when
    /// `witness_mult` ([`lanes::LanesConstraints`]): the set a level under the
    /// `witness_mult` lever proves and is verified against. Off is today's set.
    pub fn new_with(
        roots: &[Commitment; NUM_LFM_CHIPS],
        options: &ProofOptions,
        witness_mult: bool,
    ) -> Self {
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
            lanes: build_air(
                lanes::cols::NUM_COLUMNS,
                lanes::bus_interactions(),
                options,
                lanes::constraints(witness_mult),
                LFM_CHIP_NAMES[5],
                roots[5],
                layout::lanes::PREP_WIDTH,
            ),
            hint: build_air(
                hint::cols::NUM_COLUMNS,
                hint::bus_interactions(),
                options,
                EmptyConstraints,
                LFM_CHIP_NAMES[6],
                roots[6],
                layout::hint::PREP_WIDTH,
            ),
            public: build_air(
                public::cols::NUM_COLUMNS,
                public::bus_interactions(),
                options,
                EmptyConstraints,
                LFM_CHIP_NAMES[7],
                roots[7],
                layout::public::PREP_WIDTH,
            ),
            range: build_air(
                range::cols::NUM_COLUMNS,
                range::bus_interactions(),
                options,
                EmptyConstraints,
                LFM_CHIP_NAMES[8],
                roots[8],
                layout::range::PREP_WIDTH,
            ),
        }
    }

    /// Verify-side projection, frozen order (must match `air_trace_pairs`).
    pub fn air_refs(&self) -> Vec<DynLfmAir<'_>> {
        vec![
            &self.const_,
            &self.balu,
            &self.xalu,
            &self.select,
            &self.bitdec,
            &self.lanes,
            &self.hint,
            &self.public,
            &self.range,
        ]
    }

    /// Prove-side projection, frozen order (must match `air_refs`: these two
    /// ARE the proof's layout and must move together).
    #[allow(clippy::type_complexity)]
    pub fn air_trace_pairs<'a>(
        &'a self,
        traces: &'a mut LfmTraces,
    ) -> Vec<(DynLfmAir<'a>, &'a mut TraceTable<F, E>, &'a ())> {
        vec![
            (&self.const_, &mut traces.const_, &()),
            (&self.balu, &mut traces.balu, &()),
            (&self.xalu, &mut traces.xalu, &()),
            (&self.select, &mut traces.select, &()),
            (&self.bitdec, &mut traces.bitdec, &()),
            (&self.lanes, &mut traces.lanes, &()),
            (&self.hint, &mut traces.hint, &()),
            (&self.public, &mut traces.public, &()),
            (&self.range, &mut traces.range, &()),
        ]
    }
}
