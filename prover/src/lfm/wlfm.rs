//! BLAKE3 WHIR proofs of LFM recursion programs.
//!
//! An LFM program's chips go through [`stark::multilinear_block`] as a small
//! block: its tables in `LfmAirs::air_refs` order, cut into groups by
//! [`stark::multilinear_block::block_groups`] at [`WLFM_GROUP_POLYS`] stacked
//! polynomials a group, each group's preprocessed prefixes in a prepared stack,
//! the batched argue, and one chain per run. A
//! proof here answers WHIR's commitment-time out-of-domain point on every
//! carried polynomial before `(z, α, β)` exactly as the block does
//! (`BlockCommitted::commit`, `absorb_roots_answers_and_challenge`): the block
//! prover has no format without those answers.
//!
//! What this module adds is the glue around it:
//!
//! - the **artifacts** ([`WlfmArtifacts`]): heights, groups and every prepared
//!   stack's roots, derived from the program — the verifier's, never a proof's;
//! - the **statement** ([`absorb_wlfm_statement`]), bound before any root;
//! - the **identity** ([`wlfm_program_id`]), which folds every prepared root and
//!   the chain format, so a parent that holds it as a constant pins the program
//!   and the format it was proved under (under the digested and bound
//!   bindings below it names a statement and a shape instead).
//!
//! A proof whose verifier is the host may bind the instruction columns by
//! EVALUATION instead ([`WlfmPrep::Evaluated`]): the verifier holds the columns
//! it derived and checks each prefix at its table's reduced point against the
//! main opening, so no prepared stack is committed or opened. The prefix count
//! is still the AIR's ([`check_evaluated`]). Under [`WlfmPrep::Digested`] the
//! proof's verifier is a parent level in-guest: it digests each table's point
//! and claimed prefix values and publishes the digest, and the host compares
//! it with its own columns at the points ([`check_digested`]). Either way the
//! instruction columns are still committed and opened, as the leading columns
//! of each table's trace; only the second, prepared commitment is gone.
//!
//! # ⛔ The preprocessed count comes from the AIR
//!
//! The LFM AIRs declare their preprocessed columns by COUNT only
//! (`with_preprocessed`), so `precomputed_columns()` is empty. A statement
//! built from that list would count none, and nothing would bind the program's
//! columns. Every statement here takes the AIR's count
//! ([`TableLayout::statement_with_prepared_prefix`]), and [`check_coverage`] —
//! run by the build, the verifier and the in-guest leg — refuses any plan in
//! which a table's prefix is not settled exactly, by one prepared stack of its
//! own group.
//!
//! # The format is a constant
//!
//! [`wlfm_config`] derives the chain config from [`ZfFormat::DEFAULT`] and a
//! [`WlfmRate`], never from the process's environment: both sides of a proof
//! name the rate, and the identity folds the config it gives.
#![allow(
    clippy::type_complexity,
    reason = "route-2 PoC: tuple shapes kept as written"
)]

use crypto::fiat_shamir::is_transcript::IsTranscript;
use digest::Digest;
use math::field::element::FieldElement;
use math::field::traits::IsPrimeField;
use multilinear::mle::Mle;
use multilinear::stacked_eval::StackedProof;
use multilinear::stacking::StackedLayout;
use multilinear::whir::Domain;
use multilinear::whir_chain::{ArgueFormat, ChainConfig, FinalPoly, PathForm};
use multilinear::whir_commit::Commitment;
use stark::lookup::{BusInteraction, Multiplicity};
use stark::multilinear_block::{
    self, BlockCommitted, BlockPrepared, BlockPreparedCheck, Narrowing, PreparedCommitment,
};
use stark::multilinear_table::batched::VerifierChecks;
use stark::multilinear_table::{
    BatchedArgue, CommittedTable, MultiProof, TableLayout, TableStatement,
};
use stark::proof::options::{GoldilocksCubicProofOptions, ProofOptions};

use crate::block_whir::{
    GroupPrepared, GroupStack, PreparedColumns, commit_groups_on_host, group_stacks,
};
use crate::multilinear_prove::{layout_of, stacks};
use crate::tables::types::{GoldilocksExtension, GoldilocksField};
use crate::zf_format::ZfFormat;

use super::airs::{DynLfmAir, NUM_LFM_CHIPS};
use super::airs::{LfmAirs, WLFM_CHIP_TAG};
use super::b3l_tables::{B3lAirs, B3lShape, B3lTraces, b3l_prep_groups};
use super::compiler::ColumnGroup;
use super::compiler::LfmProgram;
use super::hash::HasherKind;
use super::proof::LfmFilled;
use super::statement::LFM_MACHINE_VERSION;
use super::trace::range_group;
use super::word::LfmWord;
use std::borrow::Cow;

type F = GoldilocksField;
type E = GoldilocksExtension;

/// The W-LFM transcript: the block's BLAKE3 sponge.
pub type WlfmTranscript = multilinear::whir_hash::WhirSponge;

/// Stacked polynomials a W-LFM group may take: four, so a doubled leaf (four
/// polynomials of 2^27) is one group, one chain and one prepared stack. The
/// base's groups take three (`block_whir::BLOCK_GROUP_POLYS`).
pub const WLFM_GROUP_POLYS: usize = 4;

/// [`WLFM_GROUP_POLYS`], or a test's own on this thread
/// (`test_format::set_group_polys`), so a small fixture spans several groups.
pub(super) fn wlfm_group_polys() -> usize {
    #[cfg(test)]
    if let Some(n) = test_format::group_polys() {
        return n;
    }
    WLFM_GROUP_POLYS
}

/// Queries a chain runs at [`WlfmRate::Four`]: the fewest that keep the unique-
/// decoding figure at the base's 113.04 bits, `141 · log2(8/5) + 18 = 113.61`
/// (140 would give 112.93). At blowup 2 the count is the base's own derivation.
pub const WLFM_B4_QUERIES: usize = 141;

/// The W-LFM statement's domain tag, bound into BLAKE3 proofs.
pub const WLFM_B3_STATEMENT_TAG: &[u8] = b"LAMBDAVM_LFM_WHIR_BLOCK_STATEMENT_V1/B3W";

/// The identity's domain tag.
const WLFM_PROGRAM_TAG: &[u8] = b"LAMBDAVM_LFM_WHIR_BLOCK_PROGRAM_V1";

/// The code rate a W-LFM proof runs at: a verifier constant, named by both
/// sides and folded into the identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WlfmRate {
    /// Blowup 2, the base's format (`ZfFormat::DEFAULT`): Q 229 at production
    /// heights, 113.04 bits under unique decoding.
    Two,
    /// Blowup 4 at [`WLFM_B4_QUERIES`]: fewer queries for every parent, a
    /// twice-larger codeword for the prover.
    Four,
    /// Blowup 8 at the calculator's query count, for host verification.
    Eight,
    /// Blowup 16 at the production query rule (128-bit target, with the
    /// format's query grind), under a 2^[`WLFM_B16_STACK`] stack: the
    /// compression step's rate, where a query buys the most bytes.
    Sixteen,
    /// Blowup 64 at the production query rule, under a 2^[`WLFM_B64_STACK`]
    /// stack: the second compression step's rate (a proof whose verifier is
    /// the host), where a query buys ≈ 2.96 Johnson bits.
    SixtyFour,
}

impl WlfmRate {
    /// The code's inverse rate.
    pub const fn factor(self) -> usize {
        match self {
            WlfmRate::Two => 2,
            WlfmRate::Four => 4,
            WlfmRate::Eight => 8,
            WlfmRate::Sixteen => 16,
            WlfmRate::SixtyFour => 64,
        }
    }
}

/// How a W-LFM proof binds its program's instruction columns (the tables'
/// preprocessed prefixes): a verifier constant, named by both sides and folded
/// into the identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WlfmPrep {
    /// One prepared stack a group, committed from the program and opened at
    /// each table's reduced point: what a parent that verifies the proof
    /// in-guest needs, since it cannot hold the columns. Today's format.
    Stacked,
    /// The verifier holds the columns (it derived the program) and evaluates
    /// each prefix at its table's reduced point itself against the values the
    /// main opening gives: no prepared commit, no prepared opening. Only for a
    /// proof whose verifier is the host (the last proof of the pipeline).
    Evaluated,
    /// No prepared commit, no prepared opening, and the identity holds no
    /// column: the parent that verifies the proof in-guest publishes a digest
    /// of each table's reduced point and its prefix's claimed values there
    /// ([`DIGESTED_COLUMNS_TAG`]), and the host, which derived the program,
    /// evaluates the columns at those points and compares
    /// ([`check_digested`]). Natively the proof is verified as
    /// [`Self::Evaluated`]. The identity is bound to the statement the
    /// program was derived from instead ([`WlfmArtifacts::bound`]).
    Digested,
    /// [`Self::Evaluated`], its identity holding no column digest but the
    /// statement the program was derived from ([`WlfmArtifacts::bound`]):
    /// the host evaluates every column at its table's point itself, so the
    /// identity need not hash them. Only for a proof whose verifier is the
    /// host: the last level of a chain whose level 1 is digested.
    EvaluatedBound,
    /// PoC (G2, never merged): ONE prepared stack for the whole level, every
    /// table's prefix in table order, opened ONCE after the last group on a
    /// closing fork of the post-roots transcript (fork index = the group
    /// count, which no group takes) that first absorbs every table's head,
    /// reduced point and claimed prefix values ([`closing_absorb`]). The
    /// binding is [`Self::Stacked`]'s: the roots are derived from the program,
    /// folded into the identity and held by a parent as constants.
    Closing,
    /// The host terminal. Its audited prefix stack retains its native root and
    /// shares the main stack's opening chain. Host-only levers allowed.
    ClosingHost,
}

impl WlfmPrep {
    /// Whether the verifier holds the columns and checks them at the tables'
    /// points ([`Self::Evaluated`], [`Self::Digested`]): no prepared stack.
    pub const fn is_evaluated(self) -> bool {
        matches!(
            self,
            Self::Evaluated | Self::Digested | Self::EvaluatedBound
        )
    }

    /// Whether the identity is bound to a statement in place of the columns
    /// ([`Self::Digested`], [`Self::EvaluatedBound`]).
    pub const fn is_bound(self) -> bool {
        matches!(self, Self::Digested | Self::EvaluatedBound)
    }

    /// Whether the prefix is on one closing stack opened once on the closing fork
    /// ([`Self::Closing`], [`Self::ClosingHost`]).
    pub const fn is_closing(self) -> bool {
        matches!(self, Self::Closing | Self::ClosingHost)
    }

    /// Whether a level of this binding is verified by the host alone, as the last of its chain, so
    /// that its proof's shape may move with the positions ([`WlfmArtifacts::with_frontier`]).
    fn may_send_frontiers(self) -> bool {
        matches!(self, Self::ClosingHost | Self::EvaluatedBound)
    }
}

/// The format levers of a W-LFM proof beyond its rate: verifier constants,
/// named by both sides and folded into the identity. [`WlfmLevers::DEFAULT`]
/// is today's format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WlfmLevers {
    /// How the instruction columns are bound.
    pub prep: WlfmPrep,
    /// Where the chains stop committing.
    pub final_poly: FinalPoly,
    /// The fold width of every chain round after the first; `None` is
    /// today's (`log_folding` of the pinned chain).
    pub fold: Option<u8>,
    /// The fold width of every chain's FIRST round; `None` is today's (the
    /// pinned chain's first fold, 6). Unlike [`fold`](Self::fold) it is not
    /// stamped on a sized config: the schedule it gives is the one the query
    /// count is sized over ([`wlfm_config_levers`]). A width equal to the
    /// later rounds' is the uniform schedule. Only for a proof whose verifier
    /// is the host: a W-leg refuses a child with one.
    pub first_fold: Option<u8>,
    /// The round form's domain shrink, for a host-verified proof only.
    pub shrink: Option<u8>,
    /// The host-verified proof's batched GKR bin width.
    pub argue_bin: Option<u8>,
    /// The query grind's bits; `None` is the format's
    /// ([`crate::zf_format::PRODUCTION_WHIR_GRIND_BITS`]). The query count
    /// follows from it by the production rule, so more bits run fewer queries.
    pub grind: Option<u8>,
    /// Each LFM chip's table cut when not the format's ([`ChipCuts`]): route 2's
    /// keyed per-family cuts, level by level ([`super::levels::levers_bound`]).
    pub cuts: ChipCuts,
    /// ★ Witness multiplicities (design B, off in today's format): every
    /// `LfmMem` send count is the prover's committed column, settled by the
    /// bus balance alone and never checked against the program
    /// ([`witness_mult_columns`]). Only under [`WlfmPrep::Digested`], whose
    /// prefix is committed with the main trace: the parent's columns digest
    /// and the host's leave the send counts out. ⛔ Sound only with the
    /// program's sink (address 0 never written, so never read:
    /// `validator::check_witness_mult`) and `LFM_LANES`' gates
    /// ([`super::chips::lanes::LanesConstraints`]); `SOUNDNESS.md` §8.
    pub witness_mult: bool,
}

/// ★ Each LFM chip's own table cut: chip `c`'s tables at most `2^cuts[c]` rows
/// ([`chip_chunk_rows`]), `None` the build's cut ([`WLFM_CHUNK_LOG`]). A format value
/// both sides name (route 2's keyed per-family cuts, [`ChipCuts::route2_level`]),
/// never a proof's; the identity folds the shape it gives (each chip's table count
/// and every table's height). The shape builder ([`table_rows`]), the prepared
/// columns ([`prepare_wlfm_built`]), the pieces' frame and every parent read it
/// from the levers, so one value cuts every side alike.
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct ChipCuts(
    pub(crate) [Option<u8>; super::compiler::NUM_CHIPS],
    /// Split each LFM chip's remainder in two power-of-two tables where that saves at least
    /// 2^[`SPLIT_MIN_SAVING_LOG`] padded rows ([`chip_chunk_rows_split`]).
    pub(crate) bool,
);

/// The keyed chips only, `chip: log` (`ChipCuts {}` for none).
impl std::fmt::Debug for ChipCuts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ChipCuts ")?;
        f.debug_map()
            .entries(
                self.0
                    .iter()
                    .enumerate()
                    .filter_map(|(c, log)| log.map(|log| (c, log))),
            )
            .finish()?;
        if self.1 {
            f.write_str(" + split remainders")?;
        }
        Ok(())
    }
}

impl ChipCuts {
    /// Every chip at the build's cut.
    pub const NONE: Self = Self([None; super::compiler::NUM_CHIPS], false);

    /// Route 2's keyed cuts at chain level `index` (from 1): level 1's base and
    /// extension ALUs and its lanes at 2^20 rows with split remainders, level 2's
    /// extension ALU at 2^19 (the normal profile's fixed key: P1 and R3b, level 1's
    /// XALU from T2 slice 1, its LANES and split remainders from the kinds pricing in
    /// ROUTE2-PROTO-log); every other level and chip at the build's cut. Per-block cuts
    /// belong to the per-tuple profiles, not built.
    pub const fn route2_level(index: usize) -> Self {
        use super::compiler::chip;
        let mut cuts = [None; super::compiler::NUM_CHIPS];
        let mut split = false;
        match index {
            1 => {
                cuts[chip::BALU] = Some(20);
                cuts[chip::XALU] = Some(20);
                cuts[chip::LANES] = Some(20);
                split = true;
            }
            2 => cuts[chip::XALU] = Some(19),
            _ => {}
        }
        Self(cuts, split)
    }

    /// Chip `chip`'s cut (`None`: the fixed range group), else `default`. Never taller
    /// than `default`: a keyed cut only cuts smaller.
    pub(crate) fn log_for(&self, chip: Option<usize>, default: u32) -> u32 {
        chip.and_then(|c| self.0.get(c).copied().flatten())
            .map_or(default, |log| u32::from(log).min(default))
    }
}

impl WlfmLevers {
    /// Today's format: the stacked binding, no final polynomial.
    pub const DEFAULT: Self = Self {
        prep: WlfmPrep::Stacked,
        final_poly: FinalPoly::Off,
        fold: None,
        first_fold: None,
        shrink: None,
        argue_bin: None,
        grind: None,
        cuts: ChipCuts::NONE,
        witness_mult: false,
    };

    /// Today's format with the instruction columns bound per `prep`.
    pub const fn with_prep(prep: WlfmPrep) -> Self {
        Self {
            prep,
            final_poly: FinalPoly::Off,
            fold: None,
            first_fold: None,
            shrink: None,
            argue_bin: None,
            grind: None,
            cuts: ChipCuts::NONE,
            witness_mult: false,
        }
    }
}

/// The rows an LFM chip's table may hold in a W-LFM proof: 2^22. A chip
/// whose padded height is above it (a recursion level's extension ALU, say)
/// is cut into tables of 2^22 rows and a last one padded to its own power of
/// two ([`chip_chunk_rows`]), each a table of the block, so no table outgrows a
/// group and the padding is at most one chunk's. A format constant: the
/// identity folds the cut, and no program today reaches it.
pub const WLFM_CHUNK_LOG: u32 = 22;

/// Whether each stated table height is within the cut the format builds that
/// kind of table with: an LFM chip's tables at most 2^[`WLFM_CHUNK_LOG`] rows
/// ([`chip_chunk_rows`]), the lean round and head chunks at most
/// 2^[`super::b3l_tables::CHUNK_LOG`], the mux, cap and cap-read chunks at
/// most 2^[`super::b3l_tables::MUX_CHUNK_LOG`] ([`B3lShape::of_program`]).
/// A build can only cut smaller (a test's override), never taller.
pub(crate) fn stated_heights_within_format(lfm_chunks: &[Vec<usize>], b3l: &B3lShape) -> bool {
    let within = |rows: &[usize], log: u32| rows.iter().all(|&n| n <= 1 << log);
    lfm_chunks
        .iter()
        .all(|chunks| within(chunks, WLFM_CHUNK_LOG))
        && within(&b3l.rounds, super::b3l_tables::CHUNK_LOG)
        && within(&b3l.heads, super::b3l_tables::CHUNK_LOG)
        && within(&b3l.muxes, super::b3l_tables::MUX_CHUNK_LOG)
        && within(&b3l.caps, super::b3l_tables::MUX_CHUNK_LOG)
        && within(&b3l.cap_reads, super::b3l_tables::MUX_CHUNK_LOG)
        && within(b3l.b2l_rounds(), super::b3l_tables::B2L_ROUND_CHUNK_LOG)
        && within(b3l.b2l_heads(), super::b3l_tables::CHUNK_LOG)
}

#[cfg(test)]
mod format_height_tests;

/// Design B PoC: the canonical tier rule (feature `canon-tiers`).
pub(crate) mod canon_tiers;

/// The padded rows of each table an LFM chip of `real_rows` rows (padded to
/// `padded_rows` as one table) takes under a `2^chunk_log` cap: the one table
/// as it is when it fits, else full chunks and the remainder's own power of
/// two. Every LFM chip's constraints read one row and its bus tokens are one
/// row's, so which table a row sits in is invisible to the proof's claims.
pub fn chip_chunk_rows(real_rows: usize, padded_rows: usize, chunk_log: u32) -> Vec<usize> {
    let cap = 1usize << chunk_log;
    if padded_rows <= cap {
        return vec![padded_rows];
    }
    let mut out = vec![cap; real_rows / cap];
    let rem = real_rows % cap;
    if rem > 0 {
        out.push(super::layout::padded_rows(rem));
    }
    out
}

/// The least padded rows a split remainder must save ([`chip_chunk_rows_split`]): 2^17 rows
/// cost more at level 1 (about 7 ms at its measured slope) than the extra table (about 6 ms).
pub const SPLIT_MIN_SAVING_LOG: u32 = 17;

/// [`chip_chunk_rows`], then, under `split`, a remainder of `r` rows that is not a power of two
/// cut as `2^⌊log r⌋` and the rest padded to its own power of two, when that saves at least
/// 2^[`SPLIT_MIN_SAVING_LOG`] padded rows. Both sides derive it from the same rows and lever.
pub fn chip_chunk_rows_split(
    real_rows: usize,
    padded_rows: usize,
    chunk_log: u32,
    split: bool,
) -> Vec<usize> {
    let mut out = chip_chunk_rows(real_rows, padded_rows, chunk_log);
    if !split {
        return out;
    }
    let full = real_rows >> chunk_log;
    let rem = real_rows - (full << chunk_log);
    if rem == 0 || rem.is_power_of_two() || out.len() != full + 1 {
        return out;
    }
    let head = 1usize << (usize::BITS - 1 - rem.leading_zeros());
    let rest = super::layout::padded_rows(rem - head);
    let last = *out.last().expect("a remainder table");
    let min_saving = 1usize << SPLIT_MIN_SAVING_LOG;
    #[cfg(test)]
    let min_saving = test_format::split_min_saving().unwrap_or(min_saving);
    if head + rest + min_saving.max(1) <= last {
        out.pop();
        out.extend([head, rest]);
    }
    out
}

/// Whether chip `chip`'s remainder splits under `cuts` (never the fixed range group), or a
/// test's override.
fn chip_split(chip: Option<usize>, cuts: &ChipCuts) -> bool {
    #[cfg(test)]
    if let Some(split) = test_format::split_remainders() {
        return chip.is_some() && split;
    }
    chip.is_some() && cuts.1
}

/// The chunk cap a W-LFM build cuts its chips at: [`WLFM_CHUNK_LOG`], or a
/// test's override.
pub(crate) fn chunk_log() -> u32 {
    #[cfg(test)]
    if let Some(log) = test_format::chunk_log() {
        return log;
    }
    WLFM_CHUNK_LOG
}

/// Chip `chip`'s cut (`None`: the fixed range group) under `cut` and the levers'
/// `cuts` ([`ChipCuts::log_for`]), or a test's per-chip override (route-2 pricing).
fn chip_cut(chip: Option<usize>, cut: u32, cuts: &ChipCuts) -> u32 {
    #[cfg(test)]
    if let Some(log) = chip.and_then(test_format::chip_cut) {
        return log;
    }
    cuts.log_for(chip, cut)
}

// The narrow-chips knob is a prover's choice read from the environment, so it
// lives outside the format's functions, which read no environment
// (`the_wlfm_format_reads_no_environment`). This module does read prover-side
// scheduling knobs (`narrow_store` and the others near the end of the file).
pub use super::wlfm_knobs::{
    CHIP_RECORDS_ENV, LEAN_BESIDE_ENV, NARROW_CHIPS_ENV, chip_records, lean_beside, narrow_chips,
};

/// The bytes a word needs: 1, 2, 4 or 8 (`NarrowColumns`' rule).
fn narrow_width(max: u64) -> u8 {
    match max {
        0..=0xff => 1,
        0x100..=0xffff => 2,
        0x1_0000..=0xffff_ffff => 4,
        _ => 8,
    }
}

/// Writes `words` into `out` at `w` bytes each, little-endian.
fn put_narrow(out: &mut [u8], w: usize, words: impl Iterator<Item = u64>) {
    match w {
        1 => out.iter_mut().zip(words).for_each(|(o, v)| *o = v as u8),
        2 => out
            .chunks_exact_mut(2)
            .zip(words)
            .for_each(|(o, v)| o.copy_from_slice(&(v as u16).to_le_bytes())),
        4 => out
            .chunks_exact_mut(4)
            .zip(words)
            .for_each(|(o, v)| o.copy_from_slice(&(v as u32).to_le_bytes())),
        _ => out
            .chunks_exact_mut(8)
            .zip(words)
            .for_each(|(o, v)| o.copy_from_slice(&v.to_le_bytes())),
    }
}

/// A `width`-wide row-major trace's first `data.len() / width` rows as `rows`
/// rows of narrow columns (the rows past the data zero): each column at the
/// bytes its largest canonical word needs, row blocks in parallel, each block
/// reading its rows once and writing its share of every column.
pub(crate) fn pack_rows_narrow(
    data: &[FieldElement<F>],
    width: usize,
    rows: usize,
) -> Result<multilinear::narrow::NarrowColumns, String> {
    use rayon::prelude::*;
    const BLOCK: usize = 1 << 12;
    if width == 0 || !data.len().is_multiple_of(width) || data.len() / width > rows {
        return Err(format!(
            "{} cells are not whole rows of {width} within {rows}",
            data.len()
        ));
    }
    let word = |f: &FieldElement<F>| GoldilocksField::canonical(f.value());
    let max = data
        .par_chunks(BLOCK * width)
        .map(|block| {
            let mut m = vec![0u64; width];
            for row in block.chunks_exact(width) {
                for (m, f) in m.iter_mut().zip(row) {
                    *m = (*m).max(word(f));
                }
            }
            m
        })
        .reduce(
            || vec![0u64; width],
            |mut a, b| {
                a.iter_mut().zip(b).for_each(|(x, y)| *x = (*x).max(y));
                a
            },
        );
    let widths: Vec<u8> = max.into_iter().map(narrow_width).collect();
    let total: usize = widths.iter().map(|&w| rows * w as usize).sum();
    let mut bytes = multilinear::pinned::with_pinned(total, || vec![0u8; total]);
    let mut by_block: Vec<Vec<&mut [u8]>> = (0..rows.div_ceil(BLOCK))
        .map(|_| Vec::with_capacity(width))
        .collect();
    let mut rest = bytes.as_mut_slice();
    for &w in &widths {
        let (column, tail) = rest.split_at_mut(rows * w as usize);
        rest = tail;
        for (b, part) in column.chunks_mut(BLOCK * w as usize).enumerate() {
            by_block[b].push(part);
        }
    }
    let real = data.len() / width;
    by_block.into_par_iter().enumerate().for_each(|(b, parts)| {
        let first = (b * BLOCK).min(real);
        let block = &data[first * width..((b + 1) * BLOCK).min(real) * width];
        for (c, (out, &w)) in parts.into_iter().zip(&widths).enumerate() {
            put_narrow(
                out,
                w as usize,
                block.iter().skip(c).step_by(width).map(word),
            );
        }
    });
    multilinear::narrow::NarrowColumns::from_parts(rows, widths, bytes)
        .ok_or_else(|| "the narrow parts do not fit".to_string())
}

/// The stack cap at [`WlfmRate::Sixteen`]: a grouped chain lives on
/// `H_{n + m + lb}`, and Goldilocks' two-adicity (32) leaves `32 − 4 − 2 = 26`
/// stacked variables at blowup 16 and the widest index; the default 27 would
/// need 33.
pub const WLFM_B16_STACK: usize = 26;

/// The stack cap at [`WlfmRate::SixtyFour`]: `32 − 6 − 2 = 24` stacked
/// variables at blowup 64 and the widest index.
pub const WLFM_B64_STACK: usize = 24;

/// ★ The chain config a W-LFM program proves under, over its table shapes:
/// the pinned block format's chain
/// ([`crate::block_whir::BlockFormat::chain_config`]: its argue, group fold,
/// round-0 leaf order and trees) at [`ZfFormat::DEFAULT`] with `rate`'s blowup
/// (and, at blowup 16, the [`WLFM_B16_STACK`] stack). The ONE call the build,
/// the prover and the verifier make.
pub fn wlfm_config(rate: WlfmRate, shapes: &[(usize, usize)]) -> ChainConfig {
    wlfm_config_under(rate, FinalPoly::Off, None, None, shapes)
}

/// [`wlfm_config`] with the chains' [`FinalPoly`] and, when `fold` is set,
/// the fold width of every round after the first: a proof whose verifier is
/// the host may stop committing at a final polynomial and fold on a
/// byte-minimising schedule (the in-guest chain verifier has neither, so a
/// proof a parent verifies keeps both at today's). The query count stays the
/// one today's schedule derives: a wider fold has no more rounds, so the
/// count only over-covers its union bound. `grind`, when set, is the query
/// grind's bits, and the query count is the production rule's at those bits.
pub fn wlfm_config_under(
    rate: WlfmRate,
    final_poly: FinalPoly,
    fold: Option<u8>,
    grind: Option<u8>,
    shapes: &[(usize, usize)],
) -> ChainConfig {
    wlfm_config_first(
        rate,
        final_poly,
        None,
        fold,
        grind,
        shapes,
        rate == WlfmRate::Four,
    )
}

/// The schedule a [`WlfmLevers::first_fold`] of `k` gives: the uniform walk
/// when `k` is the later rounds' width ([`PRODUCTION_WHIR_LOG_FOLDING`]: one
/// schedule, one statement word, as the format's own parser has it), else
/// `k` and then that walk. Refused outside `1..=MAX_FOLD`.
///
/// [`PRODUCTION_WHIR_LOG_FOLDING`]: crate::zf_format::PRODUCTION_WHIR_LOG_FOLDING
pub fn first_fold_schedule(k: u8) -> Result<multilinear::whir_chain::WhirFolds, String> {
    use multilinear::whir_chain::{FirstFold, WhirFolds};
    if usize::from(k) == crate::zf_format::PRODUCTION_WHIR_LOG_FOLDING {
        return Ok(WhirFolds::Uniform);
    }
    FirstFold::new(usize::from(k))
        .map(WhirFolds::First)
        .ok_or_else(|| {
            format!(
                "a first fold of {k} is outside 1..={}",
                multilinear::whir_chain::MAX_FOLD
            )
        })
}

/// [`wlfm_config_under`] with the chains' first fold under `first` when set
/// ([`first_fold_schedule`]): put in the format BEFORE the query count is
/// sized, so the count is the production rule's over that schedule's round
/// count (`ChainConfig::with_security_folds`), not a stamp on today's.
fn wlfm_config_first(
    rate: WlfmRate,
    final_poly: FinalPoly,
    first: Option<multilinear::whir_chain::WhirFolds>,
    fold: Option<u8>,
    grind: Option<u8>,
    shapes: &[(usize, usize)],
    pinned_count: bool,
) -> ChainConfig {
    let mut zf = ZfFormat {
        whir_blowup: rate.factor() as u8,
        ..ZfFormat::DEFAULT
    };
    if let Some(folds) = first {
        zf.whir_folds = folds;
    }
    match rate {
        WlfmRate::Sixteen => {
            zf.whir_stack = multilinear::whir_chain::StackVars::new(WLFM_B16_STACK)
                .expect("the blowup-16 stack is in range");
        }
        WlfmRate::SixtyFour => {
            zf.whir_stack = multilinear::whir_chain::StackVars::new(WLFM_B64_STACK)
                .expect("the blowup-64 stack is in range");
        }
        WlfmRate::Two | WlfmRate::Four | WlfmRate::Eight => {}
    }
    // The card test's cap: under the test posture's round-form counts each
    // level of its block stacks under 2^26 cells (one group at that cap, so
    // nothing for a second driver); at 2^22 level 1 is 5 groups and level 2
    // is 6.
    #[cfg(all(test, feature = "cuda", feature = "test-security"))]
    if test_format::small_card_stack() {
        zf.whir_stack = multilinear::whir_chain::StackVars::new(22)
            .expect("the card test's stack cap is in range");
    }
    if let Some(bits) = grind {
        zf.whir_grind_bits = bits;
    }
    // The levels' chains: the WHIR format's, one batched argue a group on
    // the one-layer ladder, one chain a run of a group's polynomials, the
    // format's round-0 leaf order and trees.
    // The 160-bit last level's own query grind is a build constant: honoured where the format's
    // grind is reset to the production one.
    let trusted = grind.filter(|&b| Some(b) == super::last_level::SEC160_LAST_GRIND);
    let mut config = crate::multilinear_prove::chain_config_under_trusted(&zf, shapes, trusted);
    config.format.argue = multilinear::whir_chain::ArgueFormat::BATCHED;
    config.format.group = multilinear::whir_chain::GroupFold::Indexed;
    config.format.leaves = zf.whir_leaves;
    config.format.round0 = zf.whir_trees;
    #[cfg(test)]
    {
        config = test_format::apply_driver_options(config);
    }
    if pinned_count {
        config.num_queries = crate::security_posture::wlfm_b4_queries(config.num_queries);
    }
    config.format.final_poly = final_poly;
    if let Some(k) = fold {
        config.log_folding = usize::from(k);
    }
    #[cfg(test)]
    let config = test_format::apply(config);
    config
}

/// [`wlfm_config_under`] with its chains under the WHIR round form at
/// `shrink` when `rounds` is `Some(shrink)` (the later rounds' counts derived
/// for the target and union bound round 0's count was sized for, each tree's
/// cap held to its own openings, as the BLAKE3 base's chains); `None` is
/// [`wlfm_config_under`]'s config, today's. A verifier constant of the level
/// that builds it, never read from a proof. Uses the ordinary level's
/// binding and no first fold.
pub fn wlfm_config_rounds(
    rate: WlfmRate,
    final_poly: FinalPoly,
    fold: Option<u8>,
    grind: Option<u8>,
    rounds: Option<u8>,
    shapes: &[(usize, usize)],
) -> Result<ChainConfig, String> {
    let levers = WlfmLevers {
        final_poly,
        fold,
        grind,
        ..WlfmLevers::DEFAULT
    };
    wlfm_config_levers(rate, &levers, rounds, shapes)
}

/// ★ The chain config of a W-LFM proof under `levers` (their chain levers:
/// final polynomial, first fold, later fold, shrink, grind) at `rate`,
/// its chains under the round form at
/// `rounds` when set: the ONE call the build and the verifier's frame make.
///
/// Under the round form:
/// - a stamped later [`fold`](WlfmLevers::fold) is refused: the query count
///   was sized over the schedule before the stamp, and the union bound below
///   would read the stamped one;
/// - a [`first_fold`](WlfmLevers::first_fold) is taken: it is put in the
///   format before the count is sized ([`wlfm_config_first`]), so the count
///   and the union bound read one schedule;
/// - a [`FinalPoly`] is taken: it moves no round count (a chain's rounds are
///   its schedule's, `ChainConfig::rounds`, with or without it; the rounds
///   after the final one open nothing, so the union over-covers them).
///
/// Either way the host's own checks ([`check_round_form_config`]) hold round
/// 0's count to the rule's at the union the config states, so a config whose
/// count and bound disagree is refused here rather than built.
pub fn wlfm_config_levers(
    rate: WlfmRate,
    levers: &WlfmLevers,
    rounds: Option<u8>,
    shapes: &[(usize, usize)],
) -> Result<ChainConfig, String> {
    let WlfmLevers {
        prep,
        final_poly,
        fold,
        first_fold,
        shrink,
        argue_bin,
        grind,
        ..
    } = *levers;
    let host_only = matches!(
        prep,
        WlfmPrep::Evaluated | WlfmPrep::EvaluatedBound | WlfmPrep::ClosingHost
    );
    if !host_only && (shrink.is_some() || rate == WlfmRate::Eight || argue_bin.is_some()) {
        return Err("an explicit shrink or blowup 8 requires a host-verified level".into());
    }
    if shrink.is_some() && rounds.is_none() {
        return Err("an explicit shrink requires the WHIR round form".into());
    }
    let pinned_count = rate == WlfmRate::Four && !(host_only && rounds.is_some());
    // The blowup-4 count is pinned apart (`WLFM_B4_QUERIES`), not sized over
    // a schedule, so a first fold there would not re-size it.
    if first_fold.is_some() && pinned_count {
        return Err(format!(
            "a first fold {first_fold:?} at blowup 4, whose count is pinned, not sized"
        ));
    }
    let first = first_fold.map(first_fold_schedule).transpose()?;
    if first.is_some() && fold.is_some() {
        return Err(format!(
            "a first fold {first_fold:?} and a later fold {fold:?} together: one schedule lever at a time"
        ));
    }
    let mut config = wlfm_config_first(rate, final_poly, first, fold, grind, shapes, pinned_count);
    if let Some(bin) = argue_bin {
        let ArgueFormat::Batched { bin_log_cells, .. } = &mut config.format.argue else {
            return Err("a GKR bin override requires batched argue".into());
        };
        if bin != 30 {
            return Err(format!("unsupported final GKR bin {bin}"));
        }
        *bin_log_cells = bin;
    }
    let Some(shrink) = shrink.or(rounds) else {
        return Ok(config);
    };
    if rate != WlfmRate::Two
        && !(host_only && matches!(rate, WlfmRate::Four | WlfmRate::Eight | WlfmRate::Sixteen))
    {
        return Err(format!(
            "the round form is taken at blowup 2, not {}",
            rate.factor()
        ));
    }
    // The query count was sized over the schedule before a hand-set later
    // fold was stamped on; the union bound below would read the stamped
    // schedule, and the two need not agree. A W-leg refuses the stamp too.
    if fold.is_some() {
        return Err(format!(
            "the round form is taken over the sized schedule, not a stamped fold {fold:?}"
        ));
    }
    let zf = ZfFormat {
        whir_stack: config.format.stack,
        ..ZfFormat::DEFAULT
    };
    let tallest = crate::multilinear_prove::tallest_stack(&zf, shapes);
    let config = config
        .with_whir_rounds(
            usize::from(shrink),
            crate::security_posture::chain_security_bits(),
            tallest,
        )
        .and_then(ChainConfig::with_caps_by_queries)
        .ok_or_else(|| format!("shrink {shrink} is no round form"))?;
    check_round_form_config(&config, tallest)?;
    Ok(config)
}

/// The host's own round-form checks on a level's config: round 0's count is
/// the one the target and the union bound give
/// ([`multilinear::whir_chain::check_round_form`]), and a chain of `num_vars`
/// variables takes no more rounds than the union bound charged
/// ([`multilinear::whir_chain::check_round_form_union`]). Nothing under
/// today's form.
fn check_round_form_config(config: &ChainConfig, num_vars: usize) -> Result<(), String> {
    multilinear::whir_chain::check_round_form(config)
        .and_then(|()| multilinear::whir_chain::check_round_form_union(config, num_vars))
        .map_err(|e| format!("the level's round form at {num_vars} variables: {e:?}"))
}

/// ★ Every chain a W-LFM program's artifacts open passes the host's
/// round-form checks: each group's stack (`layouts`) and each prepared stack,
/// against the artifacts' config. Called by the verifier's frame and by a
/// W-leg before it emits a child's chains, so no chain is verified or emitted
/// under a round form the host would refuse. Nothing under today's form.
pub fn check_wlfm_round_form(
    artifacts: &WlfmArtifacts,
    layouts: &[StackedLayout],
) -> Result<(), String> {
    let config = &artifacts.config;
    if matches!(
        config.format.rounds,
        multilinear::whir_chain::RoundForm::Unset
    ) {
        return Ok(());
    }
    for n in layouts
        .iter()
        .map(StackedLayout::n_stack)
        .chain(artifacts.stacks.iter().map(|s| s.layout.n_stack()))
    {
        check_round_form_config(config, n)?;
    }
    Ok(())
}

/// The AIR set's options: inert on the multilinear path (they reach only each
/// AIR's STARK context), fixed so no caller's options move a layout.
pub(crate) fn air_options() -> ProofOptions {
    GoldilocksCubicProofOptions::with_blowup(2).expect("blowup 2 is valid")
}

/// One group's prepared stack, as the build derived it.
#[derive(Clone, Debug)]
pub struct WlfmStack {
    pub group: usize,
    /// `(table, prefix length)` in stack order; a table is its position in
    /// `LfmAirs::air_refs` order, which is the proof's table order.
    pub tables: Vec<(usize, usize)>,
    /// Derived from the program, never read from a proof.
    pub roots: Vec<Commitment>,
    pub layout: StackedLayout,
    pub domain: Domain<F>,
}

/// ★ Everything a verifier of a W-LFM program needs, derived from the program.
#[derive(Clone, Debug)]
pub struct WlfmArtifacts {
    pub rate: WlfmRate,
    /// The hash socket the program was derived under: its tag enters the id.
    pub hasher: HasherKind,
    /// Each table's height in variables: the program's padded rows.
    pub table_num_vars: Vec<u8>,
    /// Each table's preprocessed count, from its AIR.
    pub counts: Vec<usize>,
    /// Tables per group ([`stark::multilinear_block::block_groups`]).
    pub sizes: Vec<usize>,
    pub config: ChainConfig,
    /// How the instruction columns are bound.
    pub prep: WlfmPrep,
    /// Where the chains stop committing and how wide they fold after round 0
    /// (folded into `config`; held here so the verifier re-derives the config
    /// from the levers, never the reverse).
    pub final_poly: FinalPoly,
    pub fold: Option<u8>,
    /// The first round's fold when not today's ([`WlfmLevers::first_fold`],
    /// folded into `config`).
    pub first_fold: Option<u8>,
    /// The host-verified level's explicit shrink lever.
    pub shrink: Option<u8>,
    /// The host-verified proof's batched GKR bin width.
    pub argue_bin: Option<u8>,
    /// The query grind's bits when not the format's (folded into `config`).
    pub grind: Option<u8>,
    /// Each LFM chip's table cut when not the build's ([`WlfmLevers::cuts`]; the
    /// identity folds the shape it gives, `lfm_chunks`).
    pub cuts: ChipCuts,
    /// Witness multiplicities ([`WlfmLevers::witness_mult`]; the identity
    /// folds it when on).
    pub witness_mult: bool,

    /// The chains' round form: `Some(shrink)` under the WHIR round form
    /// ([`wlfm_config_rounds`], folded into `config`), `None` today's. Held
    /// here so the verifier re-derives the config from it.
    pub rounds: Option<u8>,
    /// The padded rows of each table every LFM chip takes, in
    /// `LfmAirs::air_refs` order ([`chip_chunk_rows`]): one entry a chip
    /// unless it is cut.
    pub lfm_chunks: Vec<Vec<usize>>,
    /// The lean BLAKE3 tables' chunks ([`super::b3l_tables`]), after the LFM
    /// chips' tables: empty for a program with no `B3l` row, which then has
    /// none of them.
    pub b3l: B3lShape,
    /// Under [`WlfmPrep::Stacked`]: the prepared stacks. Empty otherwise.
    pub stacks: Vec<WlfmStack>,
    /// Under [`WlfmPrep::Evaluated`] and [`WlfmPrep::Digested`]: each table's
    /// preprocessed prefix, as the verifier evaluates it (empty for a table
    /// with none). Empty otherwise, and empty in a child's shape-only copy
    /// ([`Self::without_columns`]).
    pub evaluated: Vec<Vec<Mle<F>>>,
    /// Under [`WlfmPrep::Digested`] and [`WlfmPrep::EvaluatedBound`]: the
    /// identity of the statement the program was derived from (a block's id),
    /// which the program's identity folds in place of its columns
    /// ([`WlfmPrebuild::bind`]). `None` otherwise.
    pub bound: Option<Commitment>,
    /// The identity a parent holds and every transcript of this level absorbs
    /// first ([`wlfm_program_id`]): the program's under the stacked and
    /// evaluated bindings, a statement's and a shape's under the digested and
    /// bound ones.
    pub program_id: Commitment,
}

/// Worker-produced inputs to the prover's join compiler. The public file
/// verifier independently derives its own artifacts from the programs.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub(crate) struct LeafArtifacts {
    program_id: Commitment,
    hash_chunks: usize,
    chips: [bool; 3],
    lfm_chunks: Vec<Vec<usize>>,
    b3l: B3lShape,
    prepared: Vec<Vec<Commitment>>,
}

impl LeafArtifacts {
    pub(crate) fn from_build(a: &WlfmArtifacts) -> Self {
        Self {
            program_id: a.program_id,
            hash_chunks: 1,
            chips: [false; 3],
            lfm_chunks: a.lfm_chunks.clone(),
            b3l: a.b3l.clone(),
            prepared: a.stacks.iter().map(|s| s.roots.clone()).collect(),
        }
    }

    /// Whether every stated table is within the format's own cut for its
    /// kind ([`stated_heights_within_format`]): no honest leaf can state a
    /// taller one.
    pub(crate) fn within_format_heights(&self) -> bool {
        stated_heights_within_format(&self.lfm_chunks, &self.b3l)
    }

    /// The artifacts these stated shapes give. `bound`: the statement the
    /// coordinator derived for this leaf ([`super::cluster_levels::cluster_bounds`]),
    /// for a leaf bound by evaluation ([`WlfmPrep::Digested`], no prepared
    /// stack, the identity bound to it), or `None` for a stacked leaf. Never
    /// read from the worker.
    pub(crate) fn into_artifacts(
        mut self,
        rounds: Option<u8>,
        bound: Option<Commitment>,
    ) -> Result<WlfmArtifacts, String> {
        let mut prepared = std::mem::take(&mut self.prepared).into_iter();
        let artifacts = self.shaped(rounds, bound, |count| {
            let roots = prepared
                .next()
                .ok_or("worker leaf is missing a prepared stack")?;
            if roots.len() != count {
                return Err("worker leaf has the wrong prepared root count".into());
            }
            Ok(roots)
        })?;
        if prepared.next().is_some() {
            return Err("worker leaf has an extra prepared stack".into());
        }
        if artifacts.program_id != wlfm_program_id(&artifacts) {
            return Err("worker leaf artifacts disagree with its program id".into());
        }
        Ok(artifacts)
    }

    /// Worker artifacts that pass [`Self::into_artifacts`] for any shapes it
    /// admits: `reshape` edits the hash chunks, the chips, the LFM chunks and
    /// the lean tables; the prepared roots are placeholders of the derived
    /// counts and the id is the one those artifacts hash to.
    #[cfg(all(test, feature = "test-security"))]
    pub(crate) fn self_consistent(
        mut self,
        rounds: Option<u8>,
        bound: Option<Commitment>,
        reshape: impl FnOnce(&mut usize, &mut [bool; 3], &mut Vec<Vec<usize>>, &mut B3lShape),
    ) -> Result<Self, String> {
        reshape(
            &mut self.hash_chunks,
            &mut self.chips,
            &mut self.lfm_chunks,
            &mut self.b3l,
        );
        let mut prepared = Vec::new();
        let artifacts = Self {
            program_id: self.program_id,
            hash_chunks: self.hash_chunks,
            chips: self.chips,
            lfm_chunks: self.lfm_chunks.clone(),
            b3l: self.b3l.clone(),
            prepared: Vec::new(),
        }
        .shaped(rounds, bound, |count| {
            let roots = (0..count)
                .map(|i| [i as u8; multilinear::whir_hash::WHIR_DIGEST_BYTES])
                .collect::<Vec<_>>();
            prepared.push(roots.clone());
            Ok(roots)
        })?;
        self.prepared = prepared;
        self.program_id = wlfm_program_id(&artifacts);
        Ok(self)
    }

    /// The artifacts these shapes give, each prepared stack's roots taken
    /// from `stack_roots` with the count the layout asks for. The id is
    /// copied, not checked.
    fn shaped(
        self,
        rounds: Option<u8>,
        bound: Option<Commitment>,
        mut stack_roots: impl FnMut(usize) -> Result<Vec<Commitment>, String>,
    ) -> Result<WlfmArtifacts, String> {
        // The frame's three bits are the retired optional chips' (the keccak
        // family, `LFM_BLAKE3`, `BITWISE`): no W-LFM program has one, so a set
        // bit is refused by name.
        if self.chips.iter().any(|&on| on) {
            return Err(format!(
                "worker leaf states the optional chips {:?}; a W-LFM program has none (the \
                 keccak family, LFM_BLAKE3 and BITWISE are retired)",
                self.chips
            ));
        }
        let hasher = crate::hash_pin::LEVELS_HASH_SOCKET;
        // The frame's `LFM_HASH` instance count is the retired table's: no
        // W-LFM program has one, and the id folds the one value it states.
        if self.hash_chunks != 1 {
            return Err(format!(
                "worker leaf states {} LFM_HASH instances; a W-LFM program has no LFM_HASH \
                 table, stated as 1",
                self.hash_chunks
            ));
        }
        // A leaf bound by evaluation is a statement-bound chain's digested level 1, never its
        // last: under witness multiplicities as the worker built it (`levels::levers_bound`).
        let witness_mult = bound.is_some() && super::levels::level1_witness_mult_on();
        let lfm = whir_lfm_airs_with(&air_options(), witness_mult);
        let lean_rows = self
            .b3l
            .rounds
            .iter()
            .chain(&self.b3l.heads)
            .chain(&self.b3l.muxes)
            .chain(&self.b3l.caps)
            .chain(&self.b3l.cap_reads)
            .chain(self.b3l.b2l_rounds())
            .chain(self.b3l.b2l_heads());
        let rows = self.lfm_chunks.iter().flatten().chain(lean_rows);
        if self.lfm_chunks.len() != lfm.air_refs().len()
            || self.lfm_chunks.iter().any(Vec::is_empty)
            || self.b3l.is_empty()
            // Each compression family's heads come with its rounds: a frame of BLAKE2b
            // compressions alone has no BLAKE3 rounds.
            || self.b3l.heads.is_empty() != self.b3l.rounds.is_empty()
            || self.b3l.b2l_heads().is_empty() != self.b3l.b2l_rounds().is_empty()
            || rows.clone().count() > 4096
            || rows.into_iter().any(|&n| {
                !n.is_power_of_two()
                    || n.ilog2() as u64 > crate::multilinear_prove::MAX_STATED_TABLE_VARS
            })
        {
            return Err("invalid worker leaf table shapes".into());
        }
        let airs = WlfmAirs {
            lfm,
            lfm_chunks: self.lfm_chunks.clone(),
            b3l: B3lAirs::new(&self.b3l, &air_options()),
        };
        let refs = airs.air_refs();
        let table_num_vars: Vec<_> = self
            .lfm_chunks
            .iter()
            .flatten()
            .map(|n| n.trailing_zeros() as u8)
            .chain(self.b3l.table_num_vars())
            .collect();
        if refs.len() != table_num_vars.len() {
            return Err("worker leaf AIRs disagree with table shapes".into());
        }
        let counts: Vec<_> = refs.iter().map(|a| a.num_precomputed_columns()).collect();
        let shapes = table_shapes(&refs, &table_num_vars);
        let rate = super::levels::LEVEL_RATE;
        let mut levers = super::levels::level_levers();
        if bound.is_some() {
            // A leaf bound by evaluation: its columns digested by the join,
            // no prepared stack ([`super::levels::levers_bound`]'s level 1).
            levers.prep = WlfmPrep::Digested;
            levers.cuts = super::levels::level_cuts(1);
            levers.witness_mult = witness_mult;
        }
        let config = wlfm_config_levers(rate, &levers, rounds, &shapes)?;
        let sizes = group_sizes(levers.prep, &shapes, &counts, config.format.stack)
            .map_err(|e| format!("worker leaf groups: {e}"))?;
        let mut start = 0;
        let mut stacks = Vec::new();
        for (group, &size) in sizes.iter().enumerate() {
            let tables: Vec<_> = (start..start + size)
                .filter_map(|t| (counts[t] != 0).then_some((t, counts[t])))
                .collect();
            start += size;
            if tables.is_empty() || levers.prep == WlfmPrep::Digested {
                continue;
            }
            let shapes: Vec<_> = tables
                .iter()
                .map(|&(t, n)| (n, table_num_vars[t] as usize))
                .collect();
            let layout = stark::multilinear_table::global_layout(&shapes, config.format.stack)
                .map_err(|e| format!("worker leaf prepared layout: {e:?}"))?;
            let domain = Domain::new(layout.n_stack() + config.log_blowup)
                .map_err(|e| format!("worker leaf prepared domain: {e:?}"))?;
            let roots = stack_roots(
                multilinear::stacked_eval::round0_trees(layout.num_polys(), &config).len(),
            )?;
            stacks.push(WlfmStack {
                group,
                tables,
                roots,
                layout,
                domain,
            });
        }
        Ok(WlfmArtifacts {
            rate,
            hasher,
            table_num_vars,
            counts,
            sizes,
            config,
            prep: levers.prep,
            final_poly: levers.final_poly,
            fold: levers.fold,
            first_fold: levers.first_fold,
            shrink: levers.shrink,
            argue_bin: levers.argue_bin,
            grind: levers.grind,
            cuts: levers.cuts,
            witness_mult: levers.witness_mult,

            rounds,
            lfm_chunks: self.lfm_chunks,
            b3l: self.b3l,
            stacks,
            evaluated: Vec::new(),
            bound,
            program_id: self.program_id,
        })
    }
}

/// Lane 125: a closing level's one stack from its shape alone: `(table, prefix)` for every table
/// with instruction columns, in table order, and their layout under the level's cap.
pub(crate) fn closing_stack_layout(
    counts: &[usize],
    table_num_vars: &[u8],
    config: &ChainConfig,
) -> Result<(Vec<(usize, usize)>, StackedLayout), String> {
    let tables: Vec<(usize, usize)> = counts
        .iter()
        .enumerate()
        .filter_map(|(t, &n)| (n != 0).then_some((t, n)))
        .collect();
    let prefix: Vec<_> = tables
        .iter()
        .map(|&(t, n)| (n, table_num_vars[t] as usize))
        .collect();
    let layout = stark::multilinear_table::global_layout(&prefix, config.format.stack)
        .map_err(|e| format!("the closing stack's layout: {e:?}"))?;
    Ok((tables, layout))
}

/// ★ Lane 125: a closing level's ([`WlfmPrep::Closing`]) shape-only artifacts from its STATED
/// shape (each LFM chip's chunks and the lean tables' shape, from a fixed key) under the verifier's
/// own `rate`, `levers` and round form, and the closing stack's `roots` (a key constant): what a
/// parent's program is emitted over. Every derived quantity (heights, counts, config, groups, the
/// closing stack's tables, layout and domain) is computed here, never read; the identity folds
/// the shape and the roots ([`wlfm_program_id`]), and the caller compares it with the key's record.
pub(crate) fn closing_artifacts_from_shape(
    lfm_chunks: Vec<Vec<usize>>,
    b3l: B3lShape,
    rate: WlfmRate,
    levers: WlfmLevers,
    rounds: Option<u8>,
    roots: Vec<Commitment>,
) -> Result<WlfmArtifacts, String> {
    if !levers.prep.is_closing() {
        return Err("a stated level shape is a closing level's".into());
    }
    if !stated_heights_within_format(&lfm_chunks, &b3l) {
        return Err("a stated table is taller than the format's cut".into());
    }
    // Review R-160-KEYLOAD F3 / F4: a bounded table count, and every lean chunk a nonzero power of
    // two (the LFM chunks are checked below), so the stated shape is the canonical one.
    let lean = [
        &b3l.rounds,
        &b3l.heads,
        &b3l.muxes,
        &b3l.caps,
        &b3l.cap_reads,
    ];
    let lean_rows = lean
        .iter()
        .flat_map(|l| l.iter())
        .chain(b3l.b2l_rounds())
        .chain(b3l.b2l_heads());
    if lean_rows.clone().any(|&n| !n.is_power_of_two()) {
        return Err("a stated lean chunk is not a power of two".into());
    }
    let tables = lfm_chunks.iter().map(Vec::len).sum::<usize>() + lean_rows.count();
    if tables > super::route2_key::MAX_STATED_TABLES {
        return Err(format!("the stated level has {tables} tables"));
    }
    let lfm = whir_lfm_airs(&air_options());
    if lfm_chunks.len() != lfm.air_refs().len() || lfm_chunks.iter().any(Vec::is_empty) {
        return Err("the stated level's chip chunks are not one list a chip".into());
    }
    let airs = WlfmAirs {
        lfm,
        lfm_chunks: lfm_chunks.clone(),
        b3l: B3lAirs::new(&b3l, &air_options()),
    };
    let refs = airs.air_refs();
    let table_num_vars: Vec<u8> = lfm_chunks
        .iter()
        .flatten()
        .map(|&n| {
            if n.is_power_of_two() {
                Ok(n.trailing_zeros() as u8)
            } else {
                Err(format!("a stated chunk of {n} rows"))
            }
        })
        .chain(b3l.table_num_vars().into_iter().map(Ok))
        .collect::<Result<_, String>>()?;
    if refs.len() != table_num_vars.len() {
        return Err("the stated level's AIRs disagree with its table shapes".into());
    }
    let counts: Vec<_> = refs.iter().map(|a| a.num_precomputed_columns()).collect();
    let shapes = table_shapes(&refs, &table_num_vars);
    let config = wlfm_config_levers(rate, &levers, rounds, &shapes)?;
    let sizes = group_sizes(levers.prep, &shapes, &counts, config.format.stack)?;
    let (tables, layout) = closing_stack_layout(&counts, &table_num_vars, &config)?;
    let domain = Domain::new(layout.n_stack() + config.log_blowup)
        .map_err(|e| format!("the closing stack's domain: {e:?}"))?;
    let want = multilinear::stacked_eval::round0_trees(layout.num_polys(), &config).len();
    if roots.len() != want {
        return Err(format!(
            "the key states {} closing roots; the closing stack has {want}",
            roots.len()
        ));
    }
    let mut a = WlfmArtifacts {
        rate,
        hasher: crate::hash_pin::LEVELS_HASH_SOCKET,
        table_num_vars,
        counts,
        sizes: sizes.clone(),
        config,
        prep: levers.prep,
        final_poly: levers.final_poly,
        fold: levers.fold,
        first_fold: levers.first_fold,
        shrink: levers.shrink,
        argue_bin: levers.argue_bin,
        grind: levers.grind,
        cuts: levers.cuts,
        witness_mult: levers.witness_mult,
        rounds,
        lfm_chunks,
        b3l,
        stacks: vec![WlfmStack {
            group: sizes.len(),
            tables,
            roots,
            layout,
            domain,
        }],
        evaluated: Vec::new(),
        bound: None,
        program_id: crate::b2h::from32([0u8; 32]),
    };
    a.program_id = wlfm_program_id(&a);
    Ok(a)
}

impl WlfmArtifacts {
    /// ★ These artifacts with their chain's openings authenticated by each tree's canonical
    /// frontier ([`PathForm::Frontier`]): a last level of design B's release, whose proof is the
    /// published file's ([`super::levels::last_path_form`]). Both sides stamp it where they build
    /// that level's artifacts ([`super::levels::prepare_as_level_bound`],
    /// [`super::levels::tier_last_artifacts`]); it is never read from a proof. The identity does
    /// not move: the roots, the positions and every transcript call are the same, so the
    /// statement is.
    pub(crate) fn with_frontier(mut self) -> Result<Self, String> {
        if !self.prep.may_send_frontiers() {
            return Err("only a host-verified last level sends its trees' frontiers".into());
        }
        self.config.format.paths = PathForm::Frontier;
        Ok(self)
    }

    /// The levers these artifacts were built under, as the verifier re-derives
    /// the config from them ([`wlfm_config_levers`]).
    pub fn levers(&self) -> WlfmLevers {
        WlfmLevers {
            prep: self.prep,
            final_poly: self.final_poly,
            fold: self.fold,
            first_fold: self.first_fold,
            shrink: self.shrink,
            argue_bin: self.argue_bin,
            grind: self.grind,
            cuts: self.cuts,
            witness_mult: self.witness_mult,
        }
    }

    /// The program's AIR set, with no STARK roots ([`whir_lfm_airs`]), and
    /// its lean BLAKE3 tables after them.
    pub fn airs(&self) -> WlfmAirs {
        WlfmAirs {
            lfm: level_lfm_airs(self.witness_mult),
            lfm_chunks: self.lfm_chunks.clone(),
            b3l: B3lAirs::of_level(&self.b3l),
        }
    }

    /// `(main width, height)` per table.
    pub fn shapes(&self, airs: &WlfmAirs) -> Vec<(usize, usize)> {
        table_shapes(&airs.air_refs(), &self.table_num_vars)
    }

    /// `(columns its group's stack holds, height)` per table
    /// ([`stacked_shapes`]): what the cut and every group layout read.
    pub fn stacked_shapes(&self, airs: &WlfmAirs) -> Result<Vec<(usize, usize)>, String> {
        stacked_shapes(self.prep, &self.shapes(airs), &self.counts)
    }

    /// Per table, the leading columns in no group's stack ([`outside_counts`]).
    pub fn outside(&self) -> Vec<usize> {
        outside_counts(self.prep, &self.counts)
    }

    /// Each group's tables, as positions.
    pub fn groups(&self) -> Vec<Vec<usize>> {
        let mut at = 0usize;
        self.sizes
            .iter()
            .map(|&size| {
                let group = (at..at + size).collect();
                at += size;
                group
            })
            .collect()
    }

    /// Where group `g`'s first table sits.
    pub fn group_start(&self, g: usize) -> usize {
        self.sizes[..g].iter().sum()
    }

    /// The prepared roots in absorb order.
    pub fn derived_roots(&self) -> Vec<Commitment> {
        // An inner closing level binds this root in its identity and opens on
        // its closing fork. The host terminal also absorbs it with the main root.
        if self.prep == WlfmPrep::Closing {
            return Vec::new();
        }
        self.stacks
            .iter()
            .flat_map(|s| s.roots.iter().copied())
            .collect()
    }

    /// These artifacts without the evaluated columns: what a parent's
    /// emitter reads (shapes, format, identity), never the columns.
    pub fn without_columns(&self) -> Self {
        let WlfmArtifacts {
            rate,
            hasher,
            table_num_vars,
            counts,
            sizes,
            config,
            prep,
            final_poly,
            fold,
            first_fold,
            shrink,
            argue_bin,
            grind,
            cuts,
            witness_mult,

            rounds,
            lfm_chunks,
            b3l,
            stacks,
            evaluated: _,
            bound,
            program_id,
        } = self;
        WlfmArtifacts {
            rate: *rate,
            hasher: *hasher,
            table_num_vars: table_num_vars.clone(),
            counts: counts.clone(),
            sizes: sizes.clone(),
            config: *config,
            prep: *prep,
            final_poly: *final_poly,
            fold: *fold,
            first_fold: *first_fold,
            shrink: *shrink,
            argue_bin: *argue_bin,
            grind: *grind,
            cuts: *cuts,
            witness_mult: *witness_mult,

            rounds: *rounds,
            lfm_chunks: lfm_chunks.clone(),
            b3l: b3l.clone(),
            stacks: stacks.clone(),
            evaluated: Vec::new(),
            bound: *bound,
            program_id: *program_id,
        }
    }

    /// The tables with instruction columns, in table order: the ones a
    /// [`WlfmPrep::Digested`] binding covers, each `(table, height, count)`.
    pub fn digested_tables(&self) -> Vec<(usize, u8, usize)> {
        self.counts
            .iter()
            .zip(&self.table_num_vars)
            .enumerate()
            .filter(|(_, (count, _))| **count > 0)
            .map(|(t, (&count, &num_vars))| (t, num_vars, count))
            .collect()
    }
}

/// A W-LFM program's AIR set: the LFM chips' ([`whir_lfm_airs`]), then the
/// lean BLAKE3 tables' ([`B3lAirs`]) — the proof's table order.
pub struct WlfmAirs {
    pub lfm: LfmAirs,
    /// Each LFM chip's tables' padded rows ([`WlfmArtifacts::lfm_chunks`]).
    pub lfm_chunks: Vec<Vec<usize>>,
    pub b3l: B3lAirs,
}

impl WlfmAirs {
    /// Every AIR in table order: an LFM chip's once a table it takes, then the
    /// lean tables'.
    pub fn air_refs(&self) -> Vec<DynLfmAir<'_>> {
        let mut refs: Vec<DynLfmAir<'_>> = Vec::new();
        for (i, air) in self.lfm.air_refs().into_iter().enumerate() {
            let n = self.lfm_chunks.get(i).map_or(1, Vec::len);
            refs.extend(std::iter::repeat_n(air, n));
        }
        refs.extend(self.b3l.refs());
        refs
    }

    /// Every AIR with its trace, in table order. `b3l` is the program's lean
    /// tables: present exactly when the AIR set has them. `chips` is the
    /// chips the fill held as their records (their traces empty): each of
    /// their tables becomes [`TableIn::Records`], its prefix `prefix(t)` (`t`
    /// the table's position).
    pub(crate) fn air_trace_pairs<'a>(
        &'a self,
        traces: &'a mut super::trace::LfmTraces,
        b3l: Option<&'a mut B3lTraces>,
        chips: Option<&super::chip_records::LfmChipValues>,
        prefix: &mut dyn FnMut(usize) -> Result<std::sync::Arc<NarrowPrefix>, String>,
    ) -> Result<Vec<(DynLfmAir<'a>, TableIn<'a>)>, String> {
        let mut pairs: Vec<(DynLfmAir<'a>, TableIn<'a>)> = Vec::new();
        let narrow = narrow_chips();
        for (i, (air, trace, _)) in self.lfm.air_trace_pairs(traces).into_iter().enumerate() {
            let held = chips.zip(super::chip_records::ChipKind::of_air(air.name()));
            if let Some((chips, kind)) = held {
                if trace.main_table.height != 0 {
                    return Err(format!(
                        "{}: a chip held as records with a filled trace",
                        air.name()
                    ));
                }
                let chunks = self
                    .lfm_chunks
                    .get(i)
                    .ok_or_else(|| format!("{}: no table heights", air.name()))?;
                let mut start = 0usize;
                for &rows in chunks {
                    let t = pairs.len();
                    let records = chips
                        .table(kind, prefix(t)?, start, rows)
                        .ok_or_else(|| format!("{}: no records held", air.name()))??;
                    pairs.push((
                        air,
                        TableIn::Records(multilinear::records::Records(std::sync::Arc::new(
                            records,
                        ))),
                    ));
                    start += rows;
                }
                continue;
            }
            match self.lfm_chunks.get(i) {
                // Packed narrow by the prove, straight from the rows.
                Some(chunks) if chunks.len() > 1 && narrow => {
                    let trace: &'a stark::trace::TraceTable<F, E> = trace;
                    let (width, height) = (trace.main_table.width, trace.main_table.height);
                    let data = trace.main_table.row_major_data();
                    let mut start = 0usize;
                    for &rows in chunks {
                        let end = (start + rows).min(height).max(start.min(height));
                        let cells = &data[start.min(height) * width..end * width];
                        pairs.push((air, TableIn::Rows { cells, width, rows }));
                        start += rows;
                    }
                }
                Some(chunks) if chunks.len() > 1 => {
                    // A cut chip: each chunk its own table, transposed straight
                    // out of the row-major trace into its columns (one pass:
                    // no row-major copy to transpose again).
                    let width = trace.main_table.width;
                    let height = trace.main_table.height;
                    let data = trace.main_table.row_major_data();
                    let mut start = 0usize;
                    for &rows in chunks {
                        pairs.push((
                            air,
                            TableIn::Columns(chunk_columns(data, width, height, start, rows)),
                        ));
                        start += rows;
                    }
                }
                _ => pairs.push((air, TableIn::Wide(trace))),
            }
        }
        let lean = self.b3l.refs().len();
        match b3l {
            Some(t) => pairs.extend(
                self.b3l
                    .pairs(t)?
                    .into_iter()
                    .map(|(air, held)| (air, TableIn::Held(held))),
            ),
            None if lean == 0 => {}
            None => return Err("the AIR set has lean BLAKE3 tables and the fill none".into()),
        }
        Ok(pairs)
    }
}

/// Rows `[start, start + rows)` of a `width`-wide row-major trace of `height`
/// rows as columns, the rows past `height` zero: row blocks in parallel, each
/// reading its rows once and writing its share of every column.
fn chunk_columns(
    data: &[FieldElement<F>],
    width: usize,
    height: usize,
    start: usize,
    rows: usize,
) -> Vec<Vec<FieldElement<F>>> {
    use rayon::prelude::*;
    const BLOCK: usize = 1 << 12;
    let mut cols: Vec<Vec<FieldElement<F>>> = (0..width)
        .map(|_| crate::tables::types::zeroed_fe_vec(rows))
        .collect();
    let real = height.saturating_sub(start).min(rows);
    let mut by_block: Vec<Vec<&mut [FieldElement<F>]>> = (0..real.div_ceil(BLOCK))
        .map(|_| Vec::with_capacity(width))
        .collect();
    for col in cols.iter_mut() {
        for (b, segment) in col[..real].chunks_mut(BLOCK).enumerate() {
            by_block[b].push(segment);
        }
    }
    by_block
        .into_par_iter()
        .enumerate()
        .for_each(|(b, mut segments)| {
            let first = start + b * BLOCK;
            let len = segments.first().map_or(0, |s| s.len());
            for (i, row) in data[first * width..(first + len) * width]
                .chunks_exact(width)
                .enumerate()
            {
                for (segment, v) in segments.iter_mut().zip(row) {
                    segment[i] = *v;
                }
            }
        });
    cols
}

/// A table's preprocessed prefix, packed narrow.
pub(crate) type NarrowPrefix = multilinear::narrow::NarrowColumns;

/// One table's columns as the W-LFM prover takes them: an LFM chip's trace, or
/// a lean table as its fill held it (wide or narrow).
pub enum TableIn<'a> {
    Wide(&'a mut stark::trace::TraceTable<F, E>),
    /// Under [`chip_records`], an LFM chip's table held as its records
    /// ([`super::chip_records::LfmChipRecords`]): the card fills its columns.
    Records(multilinear::records::Records),
    /// A chunk of a cut chip's trace, its columns.
    Columns(Vec<Vec<FieldElement<F>>>),
    Held(&'a mut super::b3l_tables::HeldTable),
    /// Under [`narrow_chips`]: a chunk of a cut chip, its first
    /// `cells.len() / width` rows of `rows` (the rest zero), packed narrow by
    /// the prove.
    Rows {
        cells: &'a [FieldElement<F>],
        width: usize,
        rows: usize,
    },
}

impl TableIn<'_> {
    /// Whether the table is held as its records (the card fills its columns).
    fn is_records(&self) -> bool {
        matches!(self, TableIn::Records(_)) || matches!(self, TableIn::Held(h) if h.is_records())
    }

    fn shape(&self) -> (usize, usize) {
        match self {
            TableIn::Wide(t) => (t.main_table.width, t.main_table.height),
            TableIn::Columns(cols) => (cols.len(), cols.first().map_or(0, Vec::len)),
            TableIn::Held(h) => (h.cols(), h.rows()),
            TableIn::Rows { width, rows, .. } => (*width, *rows),
            TableIn::Records(r) => (r.cols(), r.rows()),
        }
    }

    /// The cell at `(r, c)`, read where it lies.
    fn get(&self, r: usize, c: usize) -> FieldElement<F> {
        match self {
            TableIn::Wide(t) => *t.main_table.get(r, c),
            TableIn::Columns(cols) => cols[c][r],
            TableIn::Held(h) => h.get(r, c),
            TableIn::Rows { cells, width, .. } => cells
                .get(r * width + c)
                .copied()
                .unwrap_or_else(FieldElement::zero),
            // The host's fill of the whole table for one cell: a reader's
            // last resort (the prove's checks skip a table held as records).
            TableIn::Records(records) => records
                .host_fill()
                .map_or_else(FieldElement::zero, |p| FieldElement::from(p.get(r, c))),
        }
    }

    /// Whether the table's first `pinned.len()` columns are `pinned`, cell
    /// for cell: rows in parallel, each row's cells read where they lie (no
    /// column gathered, none widened).
    fn prefix_is(&self, pinned: &[&[FieldElement<F>]]) -> bool {
        use rayon::prelude::*;
        let rows = self.shape().1;
        if pinned.iter().any(|col| col.len() != rows) {
            return false;
        }
        (0..rows).into_par_iter().with_min_len(1 << 14).all(|r| {
            pinned
                .iter()
                .enumerate()
                .all(|(c, col)| self.get(r, c) == col[r])
        })
    }
}

/// How the W-LFM prover holds and streams a proof's tables: a prover's
/// choice, never the proof's (the same bytes either way).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WlfmProving {
    /// Every table up wide, every tree kept, the groups proved on their forks
    /// in order: today's, for the small programs C1 and C2 are.
    Held,
    /// The base's production streaming: the block options' tree drop, card
    /// narrowing and upload ahead, narrow lean tables as their fill held them,
    /// and phase B in group order under the pinned overlap. For a program of
    /// many groups (a recursion level).
    Streamed,
}

/// A program's artifacts and the prover's half of its prepared stacks.
pub struct WlfmBuild {
    pub artifacts: WlfmArtifacts,
    /// Phase B serial (each group's openings after its argue, none beside
    /// the next group's argue): the compression-1 final join, where an
    /// opening beside the next argue slows that argue more than it saves
    /// (one 5090, 3 blocks: phase B -0.08 to -0.45 s serial). The same proof
    /// either way.
    pub(crate) serial_phase_b: bool,
    prove_layouts: Option<Vec<TableLayout<'static, F, E>>>,
    stacks: WlfmStacks,
    /// Under the levels' split, each group's card for the level's phase-A
    /// commit lanes and its phase B (`None`: the first free lane takes the
    /// next group). Only a level without a prepared stack carries one.
    commit_cards: Option<Vec<u8>>,
    /// Where the prepared stacks were committed, and the build's seconds: the
    /// host's part (the stacks' columns) and the commits'.
    place: StackPlace,
    secs: (f64, f64),
    /// The host part's seconds by part ([`WlfmPrebuild::prepare_split`]).
    prepare_split: [f64; 3],
    /// [`Self::release_prover_half`] ran.
    released: bool,
    /// Under [`chip_records`], each chip table's preprocessed prefix packed
    /// narrow once ([`Self::hold_chip_prefixes`]), by table position: the
    /// prefix its records carry. Empty until then (a prove packs what it
    /// needs from the stacks).
    chip_prefixes: Vec<Option<std::sync::Arc<multilinear::narrow::NarrowColumns>>>,
    /// The seconds [`Self::hold_chip_prefixes`] took.
    chip_prefix_secs: f64,
    /// Each prepared stack's narrow commit ([`NARROW_COMMIT_ENV`]), in group
    /// order, kept apart from the stacks so it outlives
    /// [`Self::release_prover_half`].
    narrow_commit: Vec<NarrowCommitStamp>,
}

type WlfmStacks = Vec<WlfmPrepared>;

/// Where a prover's build commits its prepared stacks. The roots are the same
/// in every place, so the proofs are too.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StackPlace {
    /// Encoded and hashed on the host, the codewords held there: a
    /// verifier's build, or a prover with no card room.
    Host,
    /// Committed on the card and held there through the prove.
    Card,
    /// Committed on the card one stack at a time and let go at once, its
    /// roots and tree tops kept on the host; each stack is revived from its
    /// columns at its group's opening and let go after it
    /// ([`PreparedCommitment::Retired`]). The card holds no stack between
    /// the build and the prove, so a level's group commits keep their room.
    CardRetired,
}

/// One group's prepared stack as the prover holds it: its columns, and its
/// commitment held or retired ([`StackPlace`]).
struct WlfmPrepared {
    /// The stack's backend, if assigned to a card.
    card: Option<usize>,
    group: usize,
    tables: Vec<(usize, usize)>,
    columns: std::sync::Arc<Vec<Mle<F>>>,
    roots: Vec<Commitment>,
    hold: PreparedHold,
    /// Under [`NARROW_COMMIT_ENV`], the stack's commit sent narrow
    /// ([`NarrowCommitStamp`]), and for a retired stack its packed columns,
    /// kept for its opening's store.
    narrow: Option<NarrowCommitStamp>,
    packed: Option<multilinear::gpu::PackedStore>,
}

/// One prepared stack's narrow commit ([`NARROW_COMMIT_ENV`]): whether its
/// store went up (`sent`), its words' and packed bytes, and the pack's and
/// upload's seconds.
#[derive(Clone, Copy, Debug, Default)]
pub struct NarrowCommitStamp {
    /// The bytes were packed in the level's host part, off the commit's path
    /// ([`WlfmPrebuild::hold_narrow_packs`]).
    pub packed_ahead: bool,
    pub sent: bool,
    pub words: u64,
    pub packed_bytes: u64,
    pub pack_secs: f64,
    pub upload_secs: f64,
}

/// A commit's packed columns split into their stamp and the bytes.
fn narrow_parts(
    n: Option<crate::block_whir::NarrowCommit>,
) -> (
    Option<NarrowCommitStamp>,
    Option<multilinear::gpu::PackedStore>,
) {
    match n {
        None => (None, None),
        Some(n) => (
            Some(NarrowCommitStamp {
                packed_ahead: n.packed_ahead,
                sent: n.sent,
                words: n.words,
                packed_bytes: n.store.packed_bytes(),
                pack_secs: n.store.pack_secs(),
                upload_secs: n.upload_secs,
            }),
            Some(n.store),
        ),
    }
}

fn prepared_device_failed(card: Option<usize>, error: &multilinear::Error) -> String {
    if let Some(card) = card
        && matches!(error, multilinear::Error::DeviceFailed { .. })
    {
        multilinear::gpu::mark_indexed_card_failed(card, "its prepared stack failed");
        return format!("prepared stack on card {card}: ");
    }
    String::new()
}

enum PreparedHold {
    Held(multilinear::stacked_eval::StackedCommitment<F>),
    Retired(std::sync::Arc<multilinear::stacked_eval::RetiredStack<F>>),
}

impl WlfmPrepared {
    fn held(p: GroupPrepared) -> Self {
        WlfmPrepared {
            group: p.group,
            tables: p.tables,
            columns: std::sync::Arc::new(p.columns),
            roots: p.roots,
            hold: PreparedHold::Held(p.commitment),
            narrow: None,
            packed: None,
            card: None,
        }
    }

    fn layout(&self) -> &StackedLayout {
        match &self.hold {
            PreparedHold::Held(c) => c.layout(),
            PreparedHold::Retired(r) => r.layout(),
        }
    }

    fn domain(&self) -> &Domain<F> {
        match &self.hold {
            PreparedHold::Held(c) => c.domain(),
            PreparedHold::Retired(r) => r.domain(),
        }
    }

    fn commitment(&self) -> PreparedCommitment<'_, F> {
        match &self.hold {
            PreparedHold::Held(c) => PreparedCommitment::Held(c),
            PreparedHold::Retired(r) => PreparedCommitment::Retired(r),
        }
    }
}

/// Every group's prepared commitment, where `place` says (the host for a
/// verifier's build), in group order.
fn commit_under(
    stacks: Vec<GroupStack>,
    artifacts: &WlfmArtifacts,
    place: StackPlace,
) -> Result<Vec<WlfmPrepared>, String> {
    let config = &artifacts.config;
    if place == StackPlace::Host {
        return Ok(commit_groups_on_host(stacks, config)
            .map_err(|e| format!("{e:?}"))?
            .into_iter()
            .map(WlfmPrepared::held)
            .collect());
    }
    // ⛔ THE CARD, as `program_census::build_artifacts_counted` holds it for a
    // STARK build: the prepared commits run on the device, so concurrent
    // siblings serialize them. Inert unless a driver armed it. Taken once,
    // here, for every stack's commit.
    let _card = super::device_permit::hold_labeled("build_artifacts");
    if let Some(cards) = multilinear::gpu::indexed_cards()? {
        let assignment = indexed_level_assignment(artifacts, &[], &cards)?;
        let _leases = multilinear::gpu::indexed_recursion_leases(&cards);
        let stack_lanes: Vec<usize> = stacks.iter().map(|stack| assignment[stack.group]).collect();
        return stark::phase_b_split::commit_indexed(
            stacks,
            &cards,
            &stack_lanes,
            |card, _, mut stack| commit_one(&mut stack, config, place, Some(card)),
            |card| {
                multilinear::gpu::mark_indexed_card_failed(
                    card,
                    "its prepared stack committer panicked",
                );
                format!("prepared stack committer on card {card} panicked")
            },
        );
    }
    // One stack at a time: committed, then held or let go before the next.
    stacks
        .into_iter()
        .map(|mut stack| commit_one(&mut stack, config, place, None))
        .collect()
}

/// Commits one stack on this thread's card. Its columns move to the prepared
/// result only once the commit and any retirement have succeeded.
fn commit_one(
    stack: &mut GroupStack,
    config: &ChainConfig,
    place: StackPlace,
    card: Option<usize>,
) -> Result<WlfmPrepared, String> {
    let group = stack.group;
    if place == StackPlace::CardRetired
        && let Some(retired) = stack.retired.as_ref().and_then(|slot| slot.get())
    {
        eprintln!("L1 PREBUILD retired stack hit for group {group}");
        return Ok(WlfmPrepared {
            group,
            tables: stack.table_prefixes(),
            columns: std::mem::take(&mut stack.columns),
            roots: retired.roots(),
            hold: PreparedHold::Retired(retired.clone()),
            narrow: None,
            packed: stack.packed.take().filter(|_| narrow_store()),
            card: Some(card.unwrap_or(0)),
        });
    }
    let (commitment, packed) = stack
        .commit(config, false, narrow_commit().then(narrow_commit_staged))
        .map_err(|e| {
            let backend = prepared_device_failed(card, &e.source);
            let e = crate::Error::from(e);
            format!("{backend}{e:?}")
        })?;
    let roots = commitment.roots();
    let hold = if place == StackPlace::CardRetired {
        let drop = crate::block_whir::tree_drop_for_chain(config);
        let retired = commitment.retire(drop, config).map_err(|e| {
            let backend = prepared_device_failed(card, &e);
            format!("{backend}group {group}: retiring its prepared stack: {e:?}")
        })?;
        if retired.roots() != roots {
            return Err(format!(
                "group {group}: a retired prepared stack's roots moved"
            ));
        }
        let retired = std::sync::Arc::new(retired);
        if let Some(slot) = &stack.retired {
            let _ = slot.set(retired.clone());
        }
        PreparedHold::Retired(retired)
    } else {
        PreparedHold::Held(commitment)
    };
    let (narrow, packed) = narrow_parts(packed);
    Ok(WlfmPrepared {
        group,
        tables: stack.table_prefixes(),
        columns: std::mem::take(&mut stack.columns),
        roots,
        hold,
        narrow,
        packed: packed.filter(|_| place == StackPlace::CardRetired && narrow_store()),
        card: Some(card.unwrap_or(0)),
    })
}

pub(crate) fn level_group_prices(artifacts: &WlfmArtifacts) -> Vec<u64> {
    let shapes = artifacts.shapes(&artifacts.airs());
    artifacts
        .groups()
        .iter()
        .map(|group| {
            let cells = group
                .iter()
                .map(|&table| {
                    let (width, num_vars) = shapes[table];
                    (width as u64) << num_vars
                })
                .sum();
            stark::phase_b_split::split_price(cells, group.len())
        })
        .collect()
}

fn indexed_level_assignment(
    artifacts: &WlfmArtifacts,
    pipeline: &[WlfmPrepared],
    cards: &[usize],
) -> Result<Vec<usize>, String> {
    // Both closing preps: a host-verified last level (`ClosingHost`, design B change U's tier
    // chain on the range path) carries the same closing stack after its groups.
    if artifacts.prep.is_closing() {
        if cards.len() != 1 {
            return Err("a closing level (PoC) is one card's, not indexed cards'".into());
        }
        // The closing fork has its own slot after all trace groups.
        return Ok(vec![0; artifacts.sizes.len() + 1]);
    }
    let prices = level_group_prices(artifacts);
    let mut pins = vec![None; artifacts.sizes.len()];
    for stack in pipeline {
        let Some(owner) = stack.card else { continue };
        let lane = cards.iter().position(|&card| card == owner);
        if lane.is_none() && matches!(&stack.hold, PreparedHold::Held(_)) {
            return Err(format!("prepared stack owner {owner} unavailable"));
        }
        pins[stack.group] = lane;
    }
    stark::phase_b_split::assign_indexed(&prices, &pins, cards.len())
        .ok_or_else(|| "cannot place level commitments".to_string())
}

#[cfg(all(test, feature = "parallel"))]
#[test]
fn fixed_pair_closing_group_is_pinned_to_the_coordinator_card() {
    let _natural = crate::lfm::wlfm::canon_tiers::natural_here();
    let _settings = super::level_split_tests::settings();
    let (_, build) = super::level_split_tests::closing_fixture();
    let artifacts = &build.artifacts;
    let closing_group = artifacts.stacks[0].group;
    assert_eq!(closing_group, artifacts.sizes.len());
    // LAMBDA_VM_CARDS=0 yields one logical card. Supply that topology
    // directly so the plan can be tested without initializing CUDA.
    let cards = [0];
    let assignment = indexed_level_assignment(artifacts, &[], &cards).unwrap();
    assert_eq!(
        assignment.get(closing_group).map(|&lane| cards[lane]),
        Some(0),
        "the closing fork must have a coordinator card"
    );
}

/// What a build keeps of each prepared commitment, under any hash.
fn stack_of(p: &WlfmPrepared) -> WlfmStack {
    WlfmStack {
        group: p.group,
        tables: p.tables.clone(),
        roots: p.roots.clone(),
        layout: p.layout().clone(),
        domain: p.domain().clone(),
    }
}

#[cfg(test)]
impl WlfmBuild {
    /// The prefixes [`Self::hold_chip_prefixes`] packed, by table position.
    pub(crate) fn chip_prefixes(
        &self,
    ) -> &[Option<std::sync::Arc<multilinear::narrow::NarrowColumns>>] {
        &self.chip_prefixes
    }
}

impl WlfmBuild {
    /// The prover's half of a build for a prove that holds its chips as
    /// records ([`chip_records`]): every such chip table's preprocessed
    /// prefix packed narrow, once, from the columns its prepared stack commits
    /// (or, under [`WlfmPrep::Evaluated`], the ones the verifier evaluates):
    /// the prefix those tables' records carry, so the prepared opening binds
    /// exactly what the card writes. A builder's work, off the prove; a prove
    /// on a build without it packs the prefixes it needs itself.
    pub fn hold_chip_prefixes(&mut self) -> Result<(), String> {
        let t = std::time::Instant::now();
        let airs = self.artifacts.airs();
        let refs = airs.air_refs();
        let mut prefixes = vec![None; refs.len()];
        for (table, air) in refs.iter().enumerate() {
            if super::chip_records::ChipKind::of_air(air.name()).is_none() {
                continue;
            }
            let packed = table_prefix(&self.artifacts, &self.stacks, table)
                .ok_or_else(|| format!("{}: no prefix columns for table {table}", air.name()))
                .and_then(|columns| {
                    super::chip_records::pack_prefix(&columns)
                        .ok_or_else(|| format!("{}: a prefix not one height", air.name()))
                })?;
            prefixes[table] = Some(std::sync::Arc::new(packed));
        }
        drop(refs);
        self.chip_prefixes = prefixes;
        self.chip_prefix_secs = t.elapsed().as_secs_f64();
        Ok(())
    }

    /// The seconds [`Self::hold_chip_prefixes`] took (0 before it ran).
    pub fn chip_prefix_secs(&self) -> f64 {
        self.chip_prefix_secs
    }

    /// Each prepared stack's narrow commit ([`NARROW_COMMIT_ENV`]), in group
    /// order; empty when no stack was committed so. Kept past
    /// [`Self::release_prover_half`], which the levels' driver calls before
    /// its readout.
    pub fn narrow_commit_stamps(&self) -> Vec<NarrowCommitStamp> {
        self.narrow_commit.clone()
    }

    /// Release the prepared commitments and the columns or packed stores
    /// they hold. This part of teardown may release both host and card memory.
    pub(super) fn release_prepared_stacks(&mut self) {
        self.stacks = Vec::new();
    }

    /// The prover's half let go: the prepared stacks (their columns and
    /// commitments), the held chip prefixes and the proof's table layouts.
    /// The artifacts stay, for the level above and the verifier (a digested
    /// level's without its columns).
    pub fn release_prover_half(&mut self) {
        self.release_prepared_stacks();
        self.chip_prefixes = Vec::new();
        self.prove_layouts = None;
        // A digested level's columns are its prover's alone: the level above
        // reads its shape, and the host derives its own.
        if self.artifacts.prep == WlfmPrep::Digested {
            self.artifacts.evaluated = Vec::new();
        }
        self.released = true;
    }

    /// Where the prepared stacks were committed.
    pub fn place(&self) -> StackPlace {
        self.place
    }

    /// The build's seconds: its host part ([`prepare_wlfm`]) and its
    /// commits ([`WlfmPrebuild::commit`]).
    pub fn secs(&self) -> (f64, f64) {
        self.secs
    }

    /// The host part's seconds by part, as its prebuild measured them
    /// ([`WlfmPrebuild::prepare_split`]).
    pub fn prepare_split(&self) -> [f64; 3] {
        self.prepare_split
    }
}

/// Table `t`'s preprocessed prefix's columns as the prover's build holds them:
/// its prepared stack's (or, under [`WlfmPrep::Evaluated`], the evaluated
/// ones). `None` for a table with none.
fn table_prefix<'a>(
    artifacts: &'a WlfmArtifacts,
    stacks: &'a [WlfmPrepared],
    t: usize,
) -> Option<Vec<&'a [FieldElement<F>]>> {
    if artifacts.prep.is_evaluated() {
        let columns = artifacts.evaluated.get(t)?;
        return (!columns.is_empty()).then(|| columns.iter().map(|c| c.evals()).collect());
    }
    for stack in stacks {
        let mut at = 0usize;
        for &(table, n) in &stack.tables {
            if table == t {
                return Some(
                    stack.columns[at..at + n]
                        .iter()
                        .map(|c| c.evals())
                        .collect(),
                );
            }
            at += n;
        }
    }
    None
}

/// A W-LFM proof and the words its execution published.
#[derive(Clone, Debug, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize)]
pub struct WlfmProof {
    pub proof: MultiProof<F, E>,
    /// One batched argue per group.
    pub argues: Vec<BatchedArgue<E>>,
    /// One opening per prepared stack, in stack order.
    pub prepared: Vec<StackedProof<F, E>>,
    /// Every carried polynomial's commit-time answer, in root order.
    pub commit_ood: Vec<FieldElement<E>>,
    /// The public output, in emission order — indices `0..n`.
    pub public_words: Vec<(u32, LfmWord)>,
}

/// ⛔ THE COVERAGE RULE: every table whose AIR declares preprocessed columns
/// is settled by exactly one prepared stack — of its own group, over exactly
/// its `count` leading columns — and no other table appears in any stack.
///
/// `stacks` is `(group, (table, prefix) list)` per stack. One rule for the
/// build, the host verifier and the in-guest leg: a plan that fails it describes
/// a proof whose program columns something does not bind.
pub fn check_coverage(
    counts: &[usize],
    sizes: &[usize],
    stacks: &[(usize, &[(usize, usize)])],
) -> Result<(), String> {
    let mut group_of = Vec::with_capacity(counts.len());
    for (g, &size) in sizes.iter().enumerate() {
        group_of.extend(std::iter::repeat_n(g, size));
    }
    if group_of.len() != counts.len() {
        return Err(format!(
            "{} groups' tables for {} tables",
            group_of.len(),
            counts.len()
        ));
    }
    let mut settled: Vec<Option<usize>> = vec![None; counts.len()];
    for &(group, tables) in stacks {
        for &(table, n) in tables {
            let Some(&home) = group_of.get(table) else {
                return Err(format!(
                    "a prepared stack settles table {table}, which no group holds"
                ));
            };
            if home != group {
                return Err(format!(
                    "table {table} is in group {home} and a stack of group {group} settles it"
                ));
            }
            if settled[table].replace(n).is_some() {
                return Err(format!("table {table} is settled twice"));
            }
        }
    }
    for (table, (&count, settled)) in counts.iter().zip(&settled).enumerate() {
        match (count, settled) {
            (0, None) => {}
            (0, Some(n)) => {
                return Err(format!(
                    "table {table} has no preprocessed columns and a stack settles {n}"
                ));
            }
            (count, Some(n)) if *n == count => {}
            (count, Some(n)) => {
                return Err(format!(
                    "table {table} has {count} preprocessed columns and its stack settles {n}"
                ));
            }
            (count, None) => {
                return Err(format!(
                    "table {table} has {count} preprocessed columns and no stack settles them"
                ));
            }
        }
    }
    Ok(())
}

/// [`check_coverage`] under `prep`: under [`WlfmPrep::Closing`] the one
/// closing stack ([`check_closing_coverage`]), else the per-group rule.
pub fn check_coverage_for(
    prep: WlfmPrep,
    counts: &[usize],
    sizes: &[usize],
    stacks: &[(usize, &[(usize, usize)])],
) -> Result<(), String> {
    if prep.is_closing() {
        check_closing_coverage(counts, sizes, stacks)
    } else {
        check_coverage(counts, sizes, stacks)
    }
}

/// ⛔ THE CLOSING COVERAGE RULE ([`WlfmPrep::Closing`]): exactly one stack,
/// on the closing fork (its group is the group count, which no group takes),
/// settling every table with preprocessed columns exactly once, over exactly
/// its AIR's count, in increasing table order, and no other table.
pub fn check_closing_coverage(
    counts: &[usize],
    sizes: &[usize],
    stacks: &[(usize, &[(usize, usize)])],
) -> Result<(), String> {
    if sizes.iter().sum::<usize>() != counts.len() {
        return Err(format!(
            "{} groups' tables for {} tables",
            sizes.iter().sum::<usize>(),
            counts.len()
        ));
    }
    let [(group, tables)] = stacks else {
        return Err(format!(
            "a closing level has one prepared stack, not {}",
            stacks.len()
        ));
    };
    if *group != sizes.len() {
        return Err(format!(
            "the closing stack sits at fork {group}; the closing fork is {}",
            sizes.len()
        ));
    }
    let want: Vec<(usize, usize)> = counts
        .iter()
        .enumerate()
        .filter(|&(_, &c)| c > 0)
        .map(|(t, &c)| (t, c))
        .collect();
    if *tables != want.as_slice() {
        return Err(format!(
            "the closing stack settles {tables:?}; the tables' prefixes are {want:?}"
        ));
    }
    Ok(())
}

/// The closing fork's tag ([`WlfmPrep::Closing`]): 32 bytes, so the head
/// (tag and table count, 40 bytes) ends on a 4-byte boundary. V2: the
/// closing stack is the only commitment of the instruction prefix (no group's
/// stack holds it, [`stacked_shapes`]).
pub const CLOSING_PREFIXES_TAG: &[u8] = b"LAMBDAVM_LFM_CLOSING_PREFIX_V2/B";

/// The closing fork's head: the tag and the number of tables (u64 LE).
pub fn closing_head(tables: usize) -> Vec<u8> {
    let mut head = Vec::with_capacity(CLOSING_PREFIXES_TAG.len() + 8);
    head.extend_from_slice(CLOSING_PREFIXES_TAG);
    head.extend_from_slice(&(tables as u64).to_le_bytes());
    head
}

/// ★ The closing fork ([`WlfmPrep::Closing`]), as both sides and the
/// in-guest leg make it: the post-roots transcript forked at index
/// `num_groups` (no group's), then the head ([`closing_head`]) and, per
/// table with instruction columns in table order, its head
/// ([`digested_table_head`]), its reduced point's coordinates and its
/// prefix's claimed values. Every claim the closing opening checks is
/// absorbed before its first draw.
pub fn closing_absorb(
    post: &WlfmTranscript,
    num_groups: usize,
    tables: &[DigestedTable<'_>],
) -> WlfmTranscript {
    let mut fork = post.clone();
    fork.append_bytes(&(num_groups as u64).to_le_bytes());
    fork.append_bytes(&closing_head(tables.len()));
    for table in tables {
        fork.append_bytes(&digested_table_head(
            table.table,
            table.num_vars,
            table.values.len(),
        ));
        for coordinate in table.point {
            fork.append_field_element(coordinate);
        }
        for value in table.values {
            fork.append_field_element(value);
        }
    }
    fork
}

/// ★ Builds a program's artifacts and the prover's prepared stacks at `rate`,
/// the prepared commits on the card where there is one: the PROVER's build.
///
/// ONE derivation for both sides: the prover and every verifier of this program
/// take the groups, the stacks' roots, layouts and domains from here; a
/// verifier commits on the host ([`build_wlfm_on_host`]).
pub fn build_wlfm(
    program: &LfmProgram,
    hasher: HasherKind,
    rate: WlfmRate,
) -> Result<WlfmBuild, String> {
    build_wlfm_under(program, hasher, rate, WlfmLevers::DEFAULT, false)
}

/// [`build_wlfm`] with every prepared commit on the host: the VERIFIER's
/// build, so no card kernel is on its acceptance path (the block verifier's
/// rule since the joint round-0 trees, `block_whir::commit_groups_on_host`).
pub fn build_wlfm_on_host(
    program: &LfmProgram,
    hasher: HasherKind,
    rate: WlfmRate,
) -> Result<WlfmBuild, String> {
    build_wlfm_under(program, hasher, rate, WlfmLevers::DEFAULT, true)
}

/// [`build_wlfm`] at `rate` under `levers` (the instruction columns' binding
/// and the chains' final polynomial), the prepared commits (under
/// [`WlfmPrep::Stacked`]) on the host when `on_host` (a verifier's build).
pub fn build_wlfm_under(
    program: &LfmProgram,
    hasher: HasherKind,
    rate: WlfmRate,
    levers: WlfmLevers,
    on_host: bool,
) -> Result<WlfmBuild, String> {
    let place = if on_host {
        StackPlace::Host
    } else {
        StackPlace::Card
    };
    build_wlfm_placed(program, hasher, rate, levers, place)
}

/// [`build_wlfm_under`] with the prepared stacks committed where `place`
/// says: [`prepare_wlfm`], then [`WlfmPrebuild::commit`].
pub fn build_wlfm_placed(
    program: &LfmProgram,
    hasher: HasherKind,
    rate: WlfmRate,
    levers: WlfmLevers,
    place: StackPlace,
) -> Result<WlfmBuild, String> {
    prepare_wlfm(program, hasher, rate, levers)?.commit(place)
}

/// A prebuild's chip prefixes by table position and the seconds they took
/// ([`WlfmPrebuild::chip_prefixes_made`]).
pub type ChipPrefixes = (
    Vec<Option<std::sync::Arc<multilinear::narrow::NarrowColumns>>>,
    f64,
);

/// A build's host part: the artifacts but the prepared roots, and the
/// prepared stacks' columns, uncommitted ([`prepare_wlfm`]).
pub struct WlfmPrebuild {
    /// Every field but `stacks` and, under [`WlfmPrep::Stacked`],
    /// `program_id`, which the commit settles; under
    /// [`WlfmPrep::Evaluated`] the identity is settled here (no prepared root
    /// moves it).
    artifacts: WlfmArtifacts,
    /// The proof's table layouts, in table order, when parallel preparation is on.
    prove_layouts: Option<Vec<TableLayout<'static, F, E>>>,
    /// Under [`WlfmPrep::Stacked`], the stacks to commit; `None` otherwise.
    stacks: Option<Vec<GroupStack>>,
    secs: f64,
    /// [`prepare_wlfm`]'s seconds by part: the tables' row-major groups, their
    /// columns, the stacks (under [`WlfmPrep::Evaluated`], the identity).
    split: [f64; 3],
    /// [`Self::hold_chip_prefixes`]'s prefixes and seconds, handed to the
    /// build (empty until then).
    chip_prefixes: Vec<Option<std::sync::Arc<multilinear::narrow::NarrowColumns>>>,
    chip_prefix_secs: f64,
}

impl WlfmPrebuild {
    /// This prebuild under [`WlfmArtifacts::with_frontier`].
    pub(crate) fn with_frontier(mut self) -> Result<Self, String> {
        self.artifacts = self.artifacts.with_frontier()?;
        Ok(self)
    }

    /// Share the resident columns, packs and retired tree tops between proofs.
    /// Device allocation and revival still use the current card budget.
    pub(super) fn copy_closing_prebuild(&self) -> Self {
        assert_eq!(self.artifacts.prep, WlfmPrep::Closing);
        Self {
            artifacts: self.artifacts.clone(),
            prove_layouts: self.prove_layouts.clone(),
            stacks: self.stacks.clone(),
            secs: 0.0,
            split: [0.0; 3],
            chip_prefixes: self.chip_prefixes.clone(),
            chip_prefix_secs: 0.0,
        }
    }

    /// Let copies of this host preparation reuse roots and tree tops after a
    /// successful retired commit. Each opening still revives on its own card.
    pub(super) fn share_retired_closing_stacks(&mut self) {
        for stack in self.stacks.iter_mut().flatten() {
            stack.retired = Some(std::sync::Arc::default());
        }
    }

    /// The artifacts as prepared: every field but the prepared stacks' views
    /// and, under [`WlfmPrep::Stacked`], the identity, which the commit
    /// settles (under [`WlfmPrep::Evaluated`] it is final here).
    pub fn artifacts(&self) -> &WlfmArtifacts {
        &self.artifacts
    }

    /// A [`WlfmPrep::Digested`] prebuild bound to the statement it was
    /// derived from: `statement` (a block's id) is folded into the identity
    /// in place of the columns, which the commit then settles. Refused for
    /// any other binding, and for a prebuild bound already.
    pub fn bind(&mut self, statement: Commitment) -> Result<(), String> {
        if !self.artifacts.prep.is_bound() {
            return Err(format!(
                "only a level whose identity holds no column is bound to a statement, not one \
                 under {:?}",
                self.artifacts.prep
            ));
        }
        if self.artifacts.bound.is_some() {
            return Err("the prebuild is bound to a statement already".into());
        }
        self.artifacts.bound = Some(statement);
        Ok(())
    }

    /// [`prepare_wlfm`]'s seconds by part: `[groups, columns, stacks]` (under
    /// [`WlfmPrep::Evaluated`], `[groups, columns, identity]`).
    pub fn prepare_split(&self) -> [f64; 3] {
        self.split
    }

    /// Each group's phase-B price for the two cards
    /// ([`stark::phase_b_split::split_price`] of its tables' cells and their
    /// count), in group order: what [`Self::commit_on`]'s cards are assigned
    /// by.
    pub fn group_prices(&self) -> Vec<u64> {
        let shapes = self.artifacts.shapes(&self.artifacts.airs());
        self.artifacts
            .groups()
            .iter()
            .map(|tables| {
                let cells: u64 = tables
                    .iter()
                    .filter_map(|&t| shapes.get(t))
                    .map(|&(width, height)| (width as u64).saturating_mul(height as u64))
                    .sum();
                stark::phase_b_split::split_price(cells, tables.len())
            })
            .collect()
    }

    /// The prepared cells the commit takes: every stack's columns at their
    /// heights.
    pub fn prepared_cells(&self) -> u64 {
        self.stacks
            .iter()
            .flatten()
            .map(|s| s.columns.iter().map(|c| c.len() as u64).sum::<u64>())
            .sum()
    }

    /// Price a group's resident columns together with its largest working turn.
    /// The GKR price covers one carried tree. Bin admission and opening overlap
    /// price additional concurrent work at their own turns.
    pub(super) fn group_card_room(&self) -> Result<u64, String> {
        use multilinear::{gpu, stacked_eval::commit_card_bytes};
        use stark::multilinear_table::global_layout;

        let artifacts = &self.artifacts;
        let airs = artifacts.airs();
        let airs = airs.air_refs();
        let shapes = table_shapes(&airs, &artifacts.table_num_vars);
        let config = &artifacts.config;
        let mut start = 0;
        let mut peak = 0;
        for &len in &artifacts.sizes {
            let end = start + len;
            let shapes = &shapes[start..end];
            let layout =
                global_layout(shapes, config.format.stack).map_err(|e| format!("{e:?}"))?;
            let columns: u64 = shapes.iter().map(|&(w, n)| (8 * w as u64) << n).sum();
            let tree = shapes
                .iter()
                .zip(&airs[start..end])
                .filter(|(_, air)| !air.bus_interactions().is_empty())
                .map(|(&(_, n), air)| {
                    gpu::carry_bytes(air.bus_interactions().len().next_power_of_two() << n)
                })
                .max()
                .unwrap_or(0);
            let open = gpu::room_turns_for(&layout, config, true).open;
            let commit = commit_card_bytes(&layout, config);
            peak = peak.max(columns + commit.max(open).max(tree));
            start = end;
        }
        Ok(peak)
    }

    /// The seconds [`prepare_wlfm`] took.
    pub fn secs(&self) -> f64 {
        self.secs
    }

    /// Under [`NARROW_COMMIT_ENV`], each prepared stack's columns packed
    /// narrow now, in the level's host part (beside the base's phase B, on the
    /// pool the caller installs), so the commit sends them without packing on
    /// its path ([`crate::block_whir::GroupStack::pack_narrow`]). The same
    /// words; nothing for a build with no stacks.
    pub fn hold_narrow_packs(&mut self) {
        if let Some(stacks) = self.stacks.as_mut() {
            stacks.iter_mut().for_each(GroupStack::pack_narrow);
        }
    }

    /// [`Self::hold_narrow_packs`]' packs made without installing them: each
    /// stack's columns packed narrow ([`GroupStack::pack_narrow`]'s words), by
    /// stack; `None` for a build with no stacks. For a caller that makes them
    /// beside [`Self::chip_prefixes_made`] and installs both
    /// ([`Self::install_narrow_packs`]).
    pub fn narrow_packs_made(&self) -> Option<Vec<Option<multilinear::gpu::PackedStore>>> {
        self.stacks.as_ref().map(|stacks| {
            stacks
                .iter()
                .map(|stack| {
                    multilinear::gpu::pack_store(&multilinear::stacking::borrow(&stack.columns))
                })
                .collect()
        })
    }

    /// [`Self::narrow_packs_made`]' packs installed, each on its stack: what
    /// [`Self::hold_narrow_packs`] leaves.
    pub fn install_narrow_packs(
        &mut self,
        packs: Option<Vec<Option<multilinear::gpu::PackedStore>>>,
    ) {
        if let (Some(stacks), Some(packs)) = (self.stacks.as_mut(), packs) {
            for (stack, packed) in stacks.iter_mut().zip(packs) {
                stack.packed = packed;
            }
        }
    }

    /// [`WlfmBuild::hold_chip_prefixes`] before the commit, from the columns
    /// the stacks will commit (the same words, so the same prefixes): a
    /// host's work that need not wait for the card.
    pub fn hold_chip_prefixes(&mut self) -> Result<(), String> {
        let made = self.chip_prefixes_made()?;
        self.install_chip_prefixes(made);
        Ok(())
    }

    /// [`Self::chip_prefixes_made`]' prefixes and seconds installed: what
    /// [`Self::hold_chip_prefixes`] leaves.
    pub fn install_chip_prefixes(&mut self, made: ChipPrefixes) {
        (self.chip_prefixes, self.chip_prefix_secs) = made;
    }

    /// [`Self::hold_chip_prefixes`]' prefixes made without installing them,
    /// with their seconds: from `&self`, so beside
    /// [`Self::narrow_packs_made`].
    pub fn chip_prefixes_made(&self) -> Result<ChipPrefixes, String> {
        let t = std::time::Instant::now();
        let airs = self.artifacts.airs();
        let refs = airs.air_refs();
        let mut prefixes = vec![None; refs.len()];
        // Each chip table's prefix columns, then every table packed at once (independent tables).
        let mut todo: Vec<(usize, &str, Option<Vec<&[FieldElement<F>]>>)> = Vec::new();
        for (table, air) in refs.iter().enumerate() {
            if super::chip_records::ChipKind::of_air(air.name()).is_none() {
                continue;
            }
            let columns: Option<Vec<&[FieldElement<F>]>> = match &self.stacks {
                None => self
                    .artifacts
                    .evaluated
                    .get(table)
                    .filter(|c| !c.is_empty())
                    .map(|c| c.iter().map(|c| c.evals()).collect()),
                Some(stacks) => stacks.iter().find_map(|stack| {
                    let mut at = 0usize;
                    for &(position, _, n) in &stack.tables {
                        if position == table {
                            return Some(
                                stack.columns[at..at + n].iter().map(Mle::evals).collect(),
                            );
                        }
                        at += n;
                    }
                    None
                }),
            };
            todo.push((table, air.name(), columns));
        }
        let pack = |(table, name, columns): (usize, &str, Option<Vec<&[FieldElement<F>]>>)| {
            columns
                .ok_or_else(|| format!("{name}: no prefix columns for table {table}"))
                .and_then(|columns| {
                    super::chip_records::pack_prefix(&columns)
                        .ok_or_else(|| format!("{name}: a prefix not one height"))
                })
                .map(|packed| (table, packed))
        };
        #[cfg(feature = "parallel")]
        let packed: Vec<Result<(usize, _), String>> = {
            use rayon::prelude::*;
            todo.into_par_iter().map(pack).collect()
        };
        #[cfg(not(feature = "parallel"))]
        let packed: Vec<Result<(usize, _), String>> = todo.into_iter().map(pack).collect();
        for r in packed {
            let (table, packed) = r?;
            prefixes[table] = Some(std::sync::Arc::new(packed));
        }
        drop(refs);
        Ok((prefixes, t.elapsed().as_secs_f64()))
    }

    /// Each stack's columns, for a test that compares two prebuilds.
    #[cfg(test)]
    pub(crate) fn stack_columns_for_test(&self) -> Option<Vec<&[Mle<F>]>> {
        self.stacks
            .as_ref()
            .map(|stacks| stacks.iter().map(|s| s.columns.as_slice()).collect())
    }

    /// The installed chip prefixes, for a test that compares two prebuilds.
    #[cfg(test)]
    pub(crate) fn chip_prefixes_for_test(
        &self,
    ) -> &[Option<std::sync::Arc<multilinear::narrow::NarrowColumns>>] {
        &self.chip_prefixes
    }

    /// Each stack's narrow pack, as its packed bytes and its words (its
    /// debug form less its own seconds), for a test that compares two
    /// prebuilds; `None` where a stack holds none.
    #[cfg(test)]
    pub(crate) fn narrow_packs_for_test(&self) -> Vec<Option<(u64, String)>> {
        self.stacks
            .iter()
            .flatten()
            .map(|s| {
                s.packed.as_ref().map(|p| {
                    let debug = format!("{p:?}");
                    let words = debug
                        .split(", pack_secs:")
                        .next()
                        .unwrap_or_default()
                        .to_string();
                    (p.packed_bytes(), words)
                })
            })
            .collect()
    }

    /// The build: every prepared stack committed where `place` says, the
    /// coverage rule checked, and under [`WlfmPrep::Stacked`] the program's
    /// identity over the roots (under [`WlfmPrep::Evaluated`] the preparation
    /// settled it).
    pub fn commit(self, place: StackPlace) -> Result<WlfmBuild, String> {
        self.commit_on(place, None)
    }

    /// [`Self::commit`], with `commit_cards` (by group) the card each group's
    /// phase-A commit and phase B take under the levels' split. Kept only
    /// for a level with no prepared stack and some group on card 1: a stack
    /// is committed on this thread's card and pins its group there.
    pub fn commit_on(
        self,
        place: StackPlace,
        commit_cards: Option<Vec<u8>>,
    ) -> Result<WlfmBuild, String> {
        let t = std::time::Instant::now();
        let WlfmPrebuild {
            mut artifacts,
            prove_layouts,
            stacks,
            secs,
            split,
            chip_prefixes,
            chip_prefix_secs,
        } = self;

        let committed = match stacks {
            None => Vec::new(),
            Some(stacks) => {
                let committed = commit_under(stacks, &artifacts, place)?;
                let views: Vec<WlfmStack> = committed.iter().map(stack_of).collect();
                let plan: Vec<(usize, &[(usize, usize)])> = views
                    .iter()
                    .map(|s| (s.group, s.tables.as_slice()))
                    .collect();
                check_coverage_for(artifacts.prep, &artifacts.counts, &artifacts.sizes, &plan)?;
                artifacts.stacks = views;
                committed
            }
        };
        check_bound(&artifacts)?;
        if artifacts.prep == WlfmPrep::Evaluated && artifacts.stacks.is_empty() {
            // Settled by the preparation (no prepared root moves it).
            debug_assert_eq!(artifacts.program_id, wlfm_program_id(&artifacts));
        } else {
            artifacts.program_id = wlfm_program_id(&artifacts);
        }
        let narrow_commit = committed.iter().filter_map(|p| p.narrow).collect();
        let commit_cards = commit_cards.filter(|cards| committed.is_empty() && cards.contains(&1));
        Ok(WlfmBuild {
            artifacts,
            serial_phase_b: false,
            prove_layouts,
            stacks: committed,
            commit_cards,
            place,
            secs: (secs, t.elapsed().as_secs_f64()),
            prepare_split: split,
            released: false,
            chip_prefixes,
            chip_prefix_secs,
            narrow_commit,
        })
    }
}

/// The host's part of [`build_wlfm_under`]: the program's instruction
/// columns cut, transposed and stacked, every artifact but the prepared
/// roots derived. Touches no card.
pub fn prepare_wlfm(
    program: &LfmProgram,
    hasher: HasherKind,
    rate: WlfmRate,
    levers: WlfmLevers,
) -> Result<WlfmPrebuild, String> {
    prepare_wlfm_rounds(program, hasher, rate, levers, None)
}

/// How a W-LFM build's host part makes its instruction columns: by tiles of
/// rows, its chips' chunks read in place (`tiled`, [`COLUMNS_TILED_ENV`]),
/// every table at once on the pool (`par`, [`PREPARE_PAR_ENV`], untiled
/// only), and with its tables' prove layouts made beside (`layouts`,
/// [`PREPARE_PARALLEL_ENV`]). Scheduling only: every choice gives the same
/// columns, so the same prebuild and identity
/// (`level_chain_tests::every_column_build_is_the_verifiers`). A prover takes
/// its process's words ([`ColumnBuild::process`]); a verifier's derivation
/// passes [`ColumnBuild::VERIFIER`] and reads none.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColumnBuild {
    pub tiled: bool,
    pub par: bool,
    pub layouts: bool,
}

impl ColumnBuild {
    /// A verifier's column build: by tiles on one thread, as an unset
    /// process builds, and no prove layouts, since it proves nothing.
    pub const VERIFIER: Self = Self {
        tiled: true,
        par: false,
        layouts: false,
    };

    /// This process's column build: its words (or a test's overrides).
    pub fn process() -> Self {
        Self {
            tiled: columns_tiled(),
            par: prepare_par(),
            layouts: prepare_parallel(),
        }
    }
}

/// [`prepare_wlfm`] with the chains under the round form `rounds`
/// ([`wlfm_config_rounds`]; `None` is [`prepare_wlfm`]), its columns built as
/// the process's words say ([`ColumnBuild::process`]).
pub fn prepare_wlfm_rounds(
    program: &LfmProgram,
    hasher: HasherKind,
    rate: WlfmRate,
    levers: WlfmLevers,
    rounds: Option<u8>,
) -> Result<WlfmPrebuild, String> {
    prepare_wlfm_built(
        program,
        hasher,
        rate,
        levers,
        rounds,
        ColumnBuild::process(),
    )
}

/// [`prepare_wlfm_rounds`] with its columns made by tiles, its chips' chunks
/// read in place, when `tiled`, the rest of the build the process's. The
/// same prebuild.
#[cfg(test)]
pub(crate) fn prepare_wlfm_tiled(
    program: &LfmProgram,
    hasher: HasherKind,
    rate: WlfmRate,
    levers: WlfmLevers,
    rounds: Option<u8>,
    tiled: bool,
) -> Result<WlfmPrebuild, String> {
    let build = ColumnBuild {
        tiled,
        ..ColumnBuild::process()
    };
    prepare_wlfm_built(program, hasher, rate, levers, rounds, build)
}

/// What a W-LFM program's shape is a function of: each chip's real rows and
/// its instruction group's width, in [`super::compiler::LfmColumnGroups`]'
/// order ([`super::compiler::chip`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ProgramRows {
    pub(crate) real: [usize; super::compiler::NUM_CHIPS],
    pub(crate) width: [usize; super::compiler::NUM_CHIPS],
    pub(crate) greedy_lean_tail: bool,
    /// The program's lean tail log ([`LfmProgram::lean_tail`]).
    pub(crate) lean_tail: Option<u32>,
}

impl ProgramRows {
    /// A compiled program's.
    pub(crate) fn of(program: &LfmProgram) -> Self {
        let groups = program.groups.as_array();
        Self {
            real: groups.map(|g| g.real_rows),
            width: groups.map(|g| g.width),
            greedy_lean_tail: program.greedy_lean_tail,
            lean_tail: program.lean_tail,
        }
    }

    /// The hash socket the program is derived under, as
    /// [`LfmProgram::hasher`] names it: `default`.
    pub(crate) fn hasher(&self, default: HasherKind) -> HasherKind {
        default
    }
}

/// One table of a W-LFM program as its shape lays it out: where its rows
/// come from, its width and its padded height.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TableRows {
    pub(crate) source: TableSource,
    pub(crate) width: usize,
    pub(crate) padded: usize,
}

/// Where a table's rows come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TableSource {
    /// Rows `[from, from + real)` of chip `chip`'s instruction rows, in the
    /// chip's own numbering over the whole program; the rest padding.
    Chip {
        chip: usize,
        from: usize,
        real: usize,
    },
    /// Rows `[from, from + real)` of `LFM_RANGE`'s fixed group
    /// ([`super::trace::range_group`]); the rest padding.
    Range { from: usize, real: usize },
    /// The lean round rows `[from, from + padded)` of a program of
    /// `compressions` compressions (each row a function of the two).
    Rounds { from: usize, compressions: usize },
    /// The `B2L_ROUND` rows `[from, from + padded)` of a program of
    /// `compressions` BLAKE2b compressions (each row a function of the two).
    B2lRounds { from: usize, compressions: usize },
    /// The lean byte table's fixed columns.
    Bytes,
    /// `B2L_SPREAD`'s fixed columns.
    Spread,
}

/// [`program_prep_groups`] and [`b3l_prep_groups`]' tables from a program's
/// rows alone, each LFM chip's cut at `2^cut` rows ([`chip_chunk_rows`]):
/// the tables in table order, each LFM chip's chunks, and the lean shape. Refused when a family's
/// chunks hold fewer rows than the program has (a stated shape that does not cover it): the rows
/// past the last chunk would be in no table.
#[allow(clippy::type_complexity)]
pub(crate) fn table_rows(
    rows: &ProgramRows,
    cut: u32,
    cuts: &ChipCuts,
) -> Result<(Vec<TableRows>, Vec<Vec<usize>>, B3lShape), String> {
    use super::compiler::chip;
    let padded = super::layout::padded_rows;
    // The LFM chips' groups as `program_prep_groups` lists them: `(chip, first
    // row)` (`None` for the fixed range group), real rows, width, padded.
    type Group = (Option<(usize, usize)>, usize, usize, usize);
    let mut lfm: Vec<Group> = Vec::new();
    for c in [
        chip::CONST,
        chip::BALU,
        chip::XALU,
        chip::SELECT,
        chip::BITDEC,
    ] {
        lfm.push((
            Some((c, 0)),
            rows.real[c],
            rows.width[c],
            padded(rows.real[c]),
        ));
    }
    for c in [chip::LANES, chip::HINT, chip::PUBLIC] {
        lfm.push((
            Some((c, 0)),
            rows.real[c],
            rows.width[c],
            padded(rows.real[c]),
        ));
    }
    let range = super::trace::range_group();
    lfm.push((None, range.real_rows, range.width, range.padded_rows));
    #[cfg(test)]
    let canon = test_format::canon_for(&rows.real);
    let canon_lists = canon_tiers::lfm_lists(rows, cut, cuts);
    let mut tables = Vec::new();
    let mut lfm_chunks = Vec::with_capacity(lfm.len());
    for (_k, (source, real, width, padded_rows)) in lfm.into_iter().enumerate() {
        let chip = source.map(|(chip, _)| chip);
        let chunks = chip_chunk_rows_split(
            real,
            padded_rows,
            chip_cut(chip, cut, cuts),
            chip_split(chip, cuts),
        );
        let chunks = canon_lists
            .as_ref()
            .and_then(|l| l[_k].clone())
            .unwrap_or(chunks);
        #[cfg(test)]
        let chunks = canon
            .as_ref()
            .and_then(|p| p.lfm.get(_k).cloned().flatten())
            .unwrap_or(chunks);
        holds_rows("LFM group", _k, &chunks, real)?;
        let mut start = 0usize;
        for &rows in &chunks {
            let end = (start + rows).min(real.max(start));
            tables.push(TableRows {
                source: match source {
                    Some((chip, first)) => TableSource::Chip {
                        chip,
                        from: first + start,
                        real: end - start,
                    },
                    None => TableSource::Range {
                        from: start,
                        real: end - start,
                    },
                },
                width,
                padded: rows,
            });
            start += rows;
        }
        lfm_chunks.push(chunks);
    }
    let mut b3l = B3lShape::of_rows_with_tail(
        rows.real[chip::B3L],
        rows.real[chip::B2L],
        rows.real[chip::MUX],
        rows.real[chip::CAP],
        rows.real[chip::CAP_READ],
        rows.greedy_lean_tail,
        rows.lean_tail,
    );
    canon_tiers::apply_lean(rows, &mut b3l);
    #[cfg(test)]
    let b3l = {
        let mut b3l = b3l;
        if let Some(p) = &canon {
            let set = |field: &mut Vec<usize>, with: &Option<Vec<usize>>| {
                if let Some(v) = with {
                    *field = v.clone();
                }
            };
            set(&mut b3l.rounds, &p.rounds);
            set(&mut b3l.heads, &p.heads);
            set(&mut b3l.muxes, &p.muxes);
            set(&mut b3l.caps, &p.caps);
            set(&mut b3l.cap_reads, &p.cap_reads);
            #[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
            {
                set(&mut b3l.b2l_rounds, &p.b2l_rounds);
                set(&mut b3l.b2l_heads, &p.b2l_heads);
            }
        }
        b3l
    };
    let compressions = rows.real[chip::B3L];
    let b2l_compressions = rows.real[chip::B2L];
    for (k, (chunks, real)) in [
        (&b3l.rounds[..], compressions * super::blake3_lean::ROUNDS),
        (&b3l.heads, compressions),
        (&b3l.muxes, rows.real[chip::MUX]),
        (&b3l.caps, rows.real[chip::CAP]),
        (&b3l.cap_reads, rows.real[chip::CAP_READ]),
        (
            b3l.b2l_rounds(),
            b2l_compressions * super::blake2b_lean::ROUNDS,
        ),
        (b3l.b2l_heads(), b2l_compressions),
    ]
    .into_iter()
    .enumerate()
    {
        holds_rows("lean family", k, chunks, real)?;
    }
    if !b3l.is_empty() {
        let mut start = 0usize;
        for &padded_rows in &b3l.rounds {
            tables.push(TableRows {
                source: TableSource::Rounds {
                    from: start,
                    compressions,
                },
                width: super::blake3_lean::round::PREP_WIDTH,
                padded: padded_rows,
            });
            start += padded_rows;
        }
        let chunked = |c: usize, chunks: &[usize], tables: &mut Vec<TableRows>| {
            let mut start = 0usize;
            for &padded_rows in chunks {
                let end = (start + padded_rows).min(rows.real[c].max(start));
                tables.push(TableRows {
                    source: TableSource::Chip {
                        chip: c,
                        from: start,
                        real: end - start,
                    },
                    width: rows.width[c],
                    padded: padded_rows,
                });
                start += padded_rows;
            }
        };
        chunked(chip::B3L, &b3l.heads, &mut tables);
        let mut start = 0usize;
        for &padded_rows in b3l.b2l_rounds() {
            tables.push(TableRows {
                source: TableSource::B2lRounds {
                    from: start,
                    compressions: b2l_compressions,
                },
                width: super::blake2b_lean::round::PREP_WIDTH,
                padded: padded_rows,
            });
            start += padded_rows;
        }
        chunked(chip::B2L, b3l.b2l_heads(), &mut tables);
        tables.push(TableRows {
            source: TableSource::Bytes,
            width: super::blake3_lean::table::PREP_WIDTH,
            padded: super::blake3_lean::table::ROWS,
        });
        if b3l.has_spread() {
            tables.push(TableRows {
                source: TableSource::Spread,
                width: super::blake2b_lean::spread::PREP_WIDTH,
                padded: super::blake2b_lean::spread::ROWS,
            });
        }
        chunked(chip::MUX, &b3l.muxes, &mut tables);
        chunked(chip::CAP, &b3l.caps, &mut tables);
        chunked(chip::CAP_READ, &b3l.cap_reads, &mut tables);
    }
    Ok((tables, lfm_chunks, b3l))
}

/// Refused when family `k`'s `chunks` hold fewer rows than its `real` ones ([`table_rows`]).
fn holds_rows(what: &str, k: usize, chunks: &[usize], real: usize) -> Result<(), String> {
    let held: usize = chunks.iter().sum();
    if held < real {
        return Err(format!(
            "{what} {k}: its tables hold {held} rows and the program has {real}: refused"
        ));
    }
    Ok(())
}

/// A table's AIR kind: its source's variant, and the chip of a chip table. Every table of one
/// kind is checked under one AIR, so its trace width is the kind's.
fn table_kind(t: &TableRows) -> (u8, usize) {
    match t.source {
        TableSource::Chip { chip, .. } => (0, chip),
        TableSource::Range { .. } => (1, 0),
        TableSource::Rounds { .. } => (2, 0),
        TableSource::B2lRounds { .. } => (3, 0),
        TableSource::Bytes => (4, 0),
        TableSource::Spread => (5, 0),
    }
}

/// Each AIR kind's trace width, filled from one AIR set ([`wlfm_shape_facts`]).
static KIND_WIDTHS: std::sync::Mutex<std::collections::BTreeMap<(u8, usize), usize>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// What the canon-tiers choice reads of a level's shape: the full table shapes, the
/// preprocessed counts, the groups and the config.
pub(crate) struct ShapeFacts {
    pub(crate) shapes: Vec<(usize, usize)>,
    pub(crate) counts: Vec<usize>,
    pub(crate) sizes: Vec<usize>,
    pub(crate) config: ChainConfig,
}

/// Design B change U: `rows`' chunk lists (every LFM group's, in [`table_rows`]' order) and lean
/// shape under the canonical-tier mode `m` and `cuts`: a level's tier as [`table_rows`] cuts it.
pub(crate) fn chunks_under(
    m: canon_tiers::Mode,
    rows: &ProgramRows,
    cuts: &ChipCuts,
) -> Result<(Vec<Vec<usize>>, B3lShape), String> {
    canon_tiers::trial(m, || {
        let (_, lfm, b3l) = table_rows(rows, chunk_log(), cuts)?;
        Ok((lfm, b3l))
    })
}

/// [`wlfm_shape`]'s table shapes, counts, config and groups, without building a table's AIR:
/// each table's trace width is its kind's ([`table_kind`]), learned once per process from an
/// AIR set over one-row tables of the same kinds. The same arithmetic on the same rows as
/// [`wlfm_shape`] (whose AIR check makes a table's width its AIR's preprocessed count), in a
/// fraction of a millisecond for a level of hundreds of tables: the canon-tiers choice's.
pub(crate) fn wlfm_shape_facts(
    rows: &ProgramRows,
    rate: WlfmRate,
    levers: &WlfmLevers,
    rounds: Option<u8>,
) -> Result<ShapeFacts, String> {
    let cut = chunk_log();
    let (tables, _, _) = table_rows(rows, cut, &levers.cuts)?;
    let missing = {
        let w = KIND_WIDTHS.lock().expect("kind widths");
        tables.iter().any(|t| !w.contains_key(&table_kind(t)))
    };
    if missing {
        // One AIR set over the same families at one row each: every kind of these tables.
        let mut tiny = *rows;
        for r in tiny.real.iter_mut() {
            *r = (*r).min(1);
        }
        let sh = wlfm_shape(&tiny, rate, levers, rounds, cut)?;
        let lfm = whir_lfm_airs(&air_options());
        let airs = WlfmAirs {
            lfm,
            lfm_chunks: sh.lfm_chunks.clone(),
            b3l: B3lAirs::new(&sh.b3l, &air_options()),
        };
        let refs = airs.air_refs();
        let mut w = KIND_WIDTHS.lock().expect("kind widths");
        for (air, t) in refs.iter().zip(&sh.tables) {
            w.insert(table_kind(t), air.trace_layout().0);
        }
    }
    let w = KIND_WIDTHS.lock().expect("kind widths");
    let mut shapes = Vec::with_capacity(tables.len());
    let mut counts = Vec::with_capacity(tables.len());
    for t in &tables {
        let width = *w
            .get(&table_kind(t))
            .ok_or_else(|| format!("no AIR kind {:?} learned", table_kind(t)))?;
        if !t.padded.is_power_of_two() {
            return Err(format!(
                "{} rows, which the hypercube cannot hold",
                t.padded
            ));
        }
        shapes.push((width, t.padded.trailing_zeros() as usize));
        counts.push(t.width);
    }
    drop(w);
    let config = wlfm_config_levers(rate, levers, rounds, &shapes)?;
    let sizes = group_sizes(levers.prep, &shapes, &counts, config.format.stack)?;
    Ok(ShapeFacts {
        shapes,
        counts,
        sizes,
        config,
    })
}

/// A W-LFM program's shape: everything [`WlfmArtifacts`] holds that is not a
/// column, a stack or an identity, with its tables' rows.
pub(crate) struct WlfmShape {
    pub(crate) b3l: B3lShape,
    pub(crate) lfm_chunks: Vec<Vec<usize>>,
    pub(crate) tables: Vec<TableRows>,
    pub(crate) table_num_vars: Vec<u8>,
    pub(crate) counts: Vec<usize>,
    pub(crate) sizes: Vec<usize>,
    pub(crate) config: ChainConfig,
    pub(crate) group_lists: Vec<Vec<u32>>,
}

/// ★ A W-LFM program's shape from its rows alone ([`ProgramRows`]), under
/// `rate`, `levers` and the round form `rounds`, its LFM chips cut
/// at `2^cut` rows: what [`prepare_wlfm_built`] derives before it reads a
/// column, with the same refusals in the same order (the AIR
/// set against the tables, each table's width against its AIR's count and
/// its height a power of two, the config, the groups).
pub(crate) fn wlfm_shape(
    rows: &ProgramRows,
    rate: WlfmRate,
    levers: &WlfmLevers,
    rounds: Option<u8>,
    cut: u32,
) -> Result<WlfmShape, String> {
    let (tables, lfm_chunks, b3l) = table_rows(rows, cut, &levers.cuts)?;
    let lfm = whir_lfm_airs_with(&air_options(), levers.witness_mult);
    let chip_count = lfm.air_refs().len();
    if chip_count != lfm_chunks.len() {
        return Err(format!(
            "the AIR set has {chip_count} LFM tables and the program commits {} instruction \
             groups",
            lfm_chunks.len()
        ));
    }
    let airs = WlfmAirs {
        lfm,
        lfm_chunks: lfm_chunks.clone(),
        b3l: B3lAirs::new(&b3l, &air_options()),
    };
    let refs = airs.air_refs();
    if refs.len() != tables.len() {
        return Err(format!(
            "the AIR set has {} tables and the program commits {} instruction groups",
            refs.len(),
            tables.len()
        ));
    }
    let mut table_num_vars = Vec::with_capacity(refs.len());
    let mut counts = Vec::with_capacity(refs.len());
    for (air, table) in refs.iter().zip(&tables) {
        let count = air.num_precomputed_columns();
        if table.width != count {
            return Err(format!(
                "{}: the program commits {} preprocessed columns and the AIR declares {count}",
                air.name(),
                table.width
            ));
        }
        if !table.padded.is_power_of_two() {
            return Err(format!(
                "{}: {} rows, which the hypercube cannot hold",
                air.name(),
                table.padded
            ));
        }
        table_num_vars.push(table.padded.trailing_zeros() as u8);
        counts.push(count);
    }
    let shapes = table_shapes(&refs, &table_num_vars);
    // The config over the full shapes; the cut over what the groups stack.
    let config = wlfm_config_levers(rate, levers, rounds, &shapes)?;
    let sizes = group_sizes(levers.prep, &shapes, &counts, config.format.stack)?;
    let group_lists: Vec<Vec<u32>> = {
        let mut at = 0u32;
        sizes
            .iter()
            .map(|&size| {
                let group = (at..at + size as u32).collect();
                at += size as u32;
                group
            })
            .collect()
    };
    Ok(WlfmShape {
        b3l,
        lfm_chunks,
        tables,
        table_num_vars,
        counts,
        sizes,
        config,
        group_lists,
    })
}

/// ★ A bound level's prebuild from its program's rows alone
/// ([`wlfm_shape`]): the artifacts [`prepare_wlfm_built`] derives, without
/// columns (as [`WlfmArtifacts::without_columns`] holds them) and with no
/// prepared stack. Only under a binding whose identity holds no column
/// ([`WlfmPrep::is_bound`]): any other identity needs the columns.
pub(crate) fn prepare_wlfm_shape(
    rows: &ProgramRows,
    hasher: HasherKind,
    rate: WlfmRate,
    levers: WlfmLevers,
    rounds: Option<u8>,
) -> Result<WlfmPrebuild, String> {
    let t = std::time::Instant::now();
    let WlfmLevers {
        prep,
        final_poly,
        fold,
        first_fold,
        shrink,
        argue_bin,
        grind,
        cuts,
        witness_mult,
    } = levers;
    if !prep.is_bound() {
        return Err(format!(
            "a level's shape alone is a bound level's, not one under {prep:?}"
        ));
    }
    let WlfmShape {
        b3l,
        lfm_chunks,
        tables: _,
        table_num_vars,
        counts,
        sizes,
        config,
        group_lists: _,
    } = wlfm_shape(rows, rate, &levers, rounds, chunk_log())?;
    let artifacts = WlfmArtifacts {
        rate,
        hasher,
        table_num_vars,
        counts,
        sizes,
        config,
        prep,
        final_poly,
        fold,
        first_fold,
        shrink,
        argue_bin,
        grind,
        cuts,
        witness_mult,

        rounds,
        lfm_chunks,
        b3l,
        stacks: Vec::new(),
        evaluated: Vec::new(),
        bound: None,
        program_id: crate::b2h::from32([0u8; 32]),
    };
    let secs = t.elapsed().as_secs_f64();
    Ok(WlfmPrebuild {
        artifacts,
        prove_layouts: None,
        stacks: None,
        secs,
        split: [secs, 0.0, 0.0],
        chip_prefixes: Vec::new(),
        chip_prefix_secs: 0.0,
    })
}

/// The chunk cap a W-LFM build cuts its chips at ([`WLFM_CHUNK_LOG`], or a
/// test's override), for a caller that lays a level's tables out from its
/// rows ([`table_rows`]).
pub(crate) fn wlfm_chunk_log() -> u32 {
    chunk_log()
}

/// [`prepare_wlfm_rounds`] with its columns built as `build` says, read from
/// no environment. The same prebuild under every `build`.
pub(crate) fn prepare_wlfm_built(
    program: &LfmProgram,
    hasher: HasherKind,
    rate: WlfmRate,
    levers: WlfmLevers,
    rounds: Option<u8>,
    build: ColumnBuild,
) -> Result<WlfmPrebuild, String> {
    let ColumnBuild {
        tiled,
        par,
        layouts,
    } = build;
    let t = std::time::Instant::now();
    let WlfmLevers {
        prep,
        final_poly,
        fold,
        first_fold,
        shrink,
        argue_bin,
        grind,
        cuts,
        witness_mult,
    } = levers;
    // Witness multiplicities ride an evaluated binding's prefix, which the
    // prover commits with its main trace; a stack would settle them.
    if witness_mult && !prep.is_evaluated() {
        return Err(format!(
            "witness multiplicities need an evaluated binding, not {prep:?}"
        ));
    }
    // ⛔ The sink and one send slot an address (`SOUNDNESS.md` §8), on the
    // program both sides derive: without them a free count forges a read.
    if witness_mult {
        super::validator::check_witness_mult(program)
            .map_err(|e| format!("not admissible under witness multiplicities: {e:?}"))?;
    }
    // The shape from the program's rows alone ([`wlfm_shape`]): the tables,
    // their heights and counts, the config and the groups.
    let cut = chunk_log();
    let WlfmShape {
        b3l,
        lfm_chunks,
        tables,
        table_num_vars,
        counts,
        sizes,
        config,
        group_lists,
    } = wlfm_shape(&ProgramRows::of(program), rate, &levers, rounds, cut)?;
    let chip_groups = program_prep_groups(program);
    let origins = prep_group_origins();
    // Each chip cut at the chunk cap: its groups' rows sliced as its tables'
    // (copied out, or under `tiled` read in place by their row ranges); and
    // each table's rows as the build slices them: where its group's rows
    // start in its chip (`None`: the fixed range group), its first row in
    // the group, its real rows.
    let mut groups: Vec<PrepTable<'_>> = Vec::with_capacity(tables.len());
    let mut sliced: Vec<(Option<usize>, usize, usize, usize)> = Vec::with_capacity(tables.len());
    if canon_tiers::CANON_TIERS {
        assert_eq!(
            chip_groups.len(),
            lfm_chunks.len(),
            "one LFM group a chunk list"
        );
    }
    for (k, (group, &(chip, first))) in chip_groups.into_iter().zip(&origins).enumerate() {
        let chunks = if canon_tiers::CANON_TIERS {
            lfm_chunks[k].clone()
        } else {
            chip_chunk_rows_split(
                group.real_rows,
                group.padded_rows,
                chip_cut(chip, cut, &cuts),
                chip_split(chip, &cuts),
            )
        };
        if chunks.len() == 1 && chunks[0] == group.padded_rows {
            sliced.push((chip, first, 0, group.real_rows));
            groups.push(PrepTable::whole(group));
        } else {
            let group = std::sync::Arc::new(group);
            let mut start = 0usize;
            for &rows in &chunks {
                let end = (start + rows).min(group.real_rows.max(start));
                sliced.push((chip, first, start, end - start));
                if tiled {
                    groups.push(PrepTable {
                        group: std::sync::Arc::clone(&group),
                        rows: start.min(group.real_rows)..end.min(group.real_rows),
                        padded_rows: rows,
                    });
                } else {
                    let from = start.min(group.real_rows);
                    let to = end.min(group.real_rows).max(from);
                    let mut data = group.data[from * group.width..to * group.width].to_vec();
                    data.resize(rows * group.width, FieldElement::zero());
                    groups.push(PrepTable::whole(Cow::Owned(ColumnGroup {
                        width: group.width,
                        real_rows: end - start,
                        padded_rows: rows,
                        data,
                    })));
                }
                start += rows;
            }
        }
    }
    groups.extend(
        b3l_prep_groups(program)
            .into_iter()
            .map(|g| PrepTable::whole(Cow::Owned(g))),
    );
    // The groups are the shape's tables, one for one: each one's width, its
    // height, and its rows (an LFM chip's table the chip's rows the shape
    // says, the range group's the range rows it says; a lean table its real
    // rows).
    let lfm_tables = sliced.len();
    let same_rows = |k: usize, g: &PrepTable<'_>, t: &TableRows| -> bool {
        match (sliced.get(k), t.source) {
            (
                Some(&(Some(chip), first, start, real)),
                TableSource::Chip {
                    chip: c,
                    from,
                    real: r,
                },
            ) => chip == c && first + start == from && real == r,
            (Some(&(None, _, start, real)), TableSource::Range { from, real: r }) => {
                start == from && real == r
            }
            (Some(_), _) => false,
            (None, TableSource::Chip { real, .. }) => k >= lfm_tables && g.group.real_rows == real,
            (
                None,
                TableSource::Rounds { .. }
                | TableSource::B2lRounds { .. }
                | TableSource::Bytes
                | TableSource::Spread,
            ) => k >= lfm_tables,
            (None, TableSource::Range { .. }) => false,
        }
    };
    if groups.len() != tables.len()
        || groups.iter().zip(&tables).enumerate().any(|(k, (g, t))| {
            g.width() != t.width || g.padded_rows != t.padded || !same_rows(k, g, t)
        })
    {
        return Err(format!(
            "the program's {} instruction groups are not the {} tables its rows shape",
            groups.len(),
            tables.len()
        ));
    }
    let groups_secs = t.elapsed().as_secs_f64();
    let airs = WlfmAirs {
        lfm: whir_lfm_airs_with(&air_options(), witness_mult),
        lfm_chunks: lfm_chunks.clone(),
        b3l: B3lAirs::new(&b3l, &air_options()),
    };
    let refs = airs.air_refs();
    let shapes = table_shapes(&refs, &table_num_vars);
    let prove_layouts = if layouts {
        Some(
            refs.iter()
                .zip(&shapes)
                .map(|(&air, &(width, num_vars))| {
                    layout_of(air, width, num_vars).map(TableLayout::into_owned)
                })
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| format!("{e:?}"))?,
        )
    } else {
        None
    };
    let columns_from = std::time::Instant::now();
    let columns: Vec<PreparedColumns> = if par && !tiled {
        use rayon::prelude::*;
        groups
            .par_iter()
            .zip(&counts)
            .enumerate()
            .filter(|&(_, (_, &count))| count > 0)
            .map(|(table, (group, _))| (table, group_columns_par(&group.group)))
            .collect()
    } else if base_watched() {
        // Under `LAMBDA_VM_LEVELS_BUILDER_WHOLE_POOL`: one table at a time on
        // this thread while the base proves, then, once the flag is raised,
        // each remaining table's columns on the whole pool. The same columns.
        let todo: Vec<(usize, &PrepTable<'_>)> = groups
            .iter()
            .zip(&counts)
            .enumerate()
            .filter(|&(_, (_, &count))| count > 0)
            .map(|(table, (group, _))| (table, group))
            .collect();
        let mut out: Vec<PreparedColumns> = Vec::with_capacity(todo.len());
        let mut seen_at = None;
        let mut tables_before = 0usize;
        for &(table, group) in &todo {
            if seen_at.is_none() && base_returned_seen() {
                seen_at = Some(columns_from.elapsed().as_secs_f64());
            }
            let columns = match seen_at {
                Some(_) => group.columns_on_pool(tiled),
                None => {
                    tables_before += 1;
                    group.columns(tiled)
                }
            };
            out.push((table, columns));
        }
        WHOLE_POOL_NOTE.with(|n| {
            n.set(Some(WholePoolNote {
                tables_before,
                tables: todo.len(),
                seen_at,
                packs_whole: false,
            }))
        });
        out
    } else {
        // Table-parallel on the caller's pool (level 1's program pool): each
        // table's columns made as on one thread, the tables in their order.
        // The same columns, cell for cell.
        use rayon::prelude::*;
        groups
            .par_iter()
            .zip(&counts)
            .enumerate()
            .filter(|&(_, (_, &count))| count > 0)
            .map(|(table, (group, _))| (table, group.columns(tiled)))
            .collect()
    };
    let columns_secs = columns_from.elapsed().as_secs_f64();
    if prep.is_evaluated() {
        let mut evaluated: Vec<Vec<Mle<F>>> = vec![Vec::new(); counts.len()];
        for (table, cols) in columns {
            evaluated[table] = cols
                .into_iter()
                .map(|c| Mle::new(c).map_err(|e| format!("a preprocessed column: {e:?}")))
                .collect::<Result<_, _>>()?;
        }
        check_evaluated(&counts, &table_num_vars, &evaluated)?;
        let mut artifacts = WlfmArtifacts {
            rate,
            hasher,
            table_num_vars,
            counts,
            sizes,
            config,
            prep,
            final_poly,
            fold,
            first_fold,
            shrink,
            argue_bin,
            grind,
            cuts,
            witness_mult,

            rounds,
            lfm_chunks,
            b3l,
            stacks: Vec::new(),
            evaluated,
            bound: None,
            program_id: crate::b2h::from32([0u8; 32]),
        };
        // ★ The identity here, not at the commit: with no prepared stack
        // every input to it is known now, and its column digests (a hash of
        // every instruction value, ≈ 1.2 GB on a large block's last level)
        // are host work the levels' driver runs beside the level below's
        // prove, where the commit is on the level's own critical path. A
        // digested level's identity holds no column: its commit settles it
        // once the prebuild is bound ([`WlfmPrebuild::bind`]).
        let identity_from = std::time::Instant::now();
        if prep == WlfmPrep::Evaluated {
            artifacts.program_id = wlfm_program_id(&artifacts);
        }
        let identity_secs = identity_from.elapsed().as_secs_f64();
        return Ok(WlfmPrebuild {
            artifacts,
            prove_layouts,
            stacks: None,
            secs: t.elapsed().as_secs_f64(),
            split: [groups_secs, columns_secs, identity_secs],
            chip_prefixes: Vec::new(),
            chip_prefix_secs: 0.0,
        });
    }
    let stacks_from = std::time::Instant::now();
    let stacks = if prep.is_closing() {
        // One stack over every table, in table order, laid under the level's
        // cap; it belongs to the closing fork (index = the group count).
        let all: Vec<u32> = group_lists.concat();
        let mut stacks = group_stacks(columns, &[all]).map_err(|e| format!("{e:?}"))?;
        for stack in &mut stacks {
            stack.group = group_lists.len();
        }
        stacks
    } else {
        group_stacks(columns, &group_lists).map_err(|e| format!("{e:?}"))?
    };
    let stacks_secs = stacks_from.elapsed().as_secs_f64();
    eprintln!(
        "R2T PREP {prep:?} groups={groups_secs:.4} columns={columns_secs:.4} stacks={stacks_secs:.4} tables={}",
        table_num_vars.len()
    );
    let artifacts = WlfmArtifacts {
        rate,
        hasher,
        table_num_vars,
        counts,
        sizes,
        config,
        prep,
        final_poly,
        fold,
        first_fold,
        shrink,
        argue_bin,
        grind,
        cuts,
        witness_mult,

        rounds,
        lfm_chunks,
        b3l,
        stacks: Vec::new(),
        evaluated: Vec::new(),
        bound: None,
        program_id: crate::b2h::from32([0u8; 32]),
    };
    Ok(WlfmPrebuild {
        artifacts,
        prove_layouts,
        stacks: Some(stacks),
        secs: t.elapsed().as_secs_f64(),
        split: [groups_secs, columns_secs, stacks_secs],
        chip_prefixes: Vec::new(),
        chip_prefix_secs: 0.0,
    })
}

/// ⛔ THE EVALUATED RULE ([`WlfmPrep::Evaluated`]): every table holds exactly
/// its AIR's count of preprocessed columns, each over the table's height. One
/// rule for the build and the verifier: a table whose prefix the verifier does
/// not evaluate in full is a table whose program columns nothing binds.
pub fn check_evaluated(
    counts: &[usize],
    table_num_vars: &[u8],
    evaluated: &[Vec<Mle<F>>],
) -> Result<(), String> {
    if evaluated.len() != counts.len() || table_num_vars.len() != counts.len() {
        return Err(format!(
            "{} evaluated prefixes and {} heights for {} tables",
            evaluated.len(),
            table_num_vars.len(),
            counts.len()
        ));
    }
    for (table, ((&count, &num_vars), cols)) in
        counts.iter().zip(table_num_vars).zip(evaluated).enumerate()
    {
        if cols.len() != count {
            return Err(format!(
                "table {table} has {count} preprocessed columns and the verifier evaluates {}",
                cols.len()
            ));
        }
        if let Some(c) = cols.iter().find(|c| c.num_vars() != num_vars as usize) {
            return Err(format!(
                "table {table} is 2^{num_vars} rows and a preprocessed column 2^{}",
                c.num_vars()
            ));
        }
    }
    Ok(())
}

/// ⛔ THE BOUND RULE: a [`WlfmPrep::Digested`] or [`WlfmPrep::EvaluatedBound`]
/// program's identity holds no column and no root, so it must be bound to the
/// statement it was derived from ([`WlfmArtifacts::bound`]) and carry no
/// prepared stack; no other binding carries a statement. One rule for the
/// commit and the verifier.
pub fn check_bound(a: &WlfmArtifacts) -> Result<(), String> {
    match (a.prep, a.bound.is_some()) {
        (WlfmPrep::Digested, false) => {
            Err("a level whose columns its parent digests is bound to no statement".into())
        }
        (WlfmPrep::EvaluatedBound, false) => {
            Err("a level whose identity holds no column is bound to no statement".into())
        }
        (prep, true) if prep.is_bound() && !a.stacks.is_empty() => {
            Err("a level whose identity holds no column carries prepared stacks".into())
        }
        (prep, true) if prep.is_bound() => Ok(()),
        (prep, true) => Err(format!(
            "a level under {prep:?} is bound to a statement: only a bound level is"
        )),
        (_, false) => Ok(()),
    }
}

/// The tag a [`WlfmPrep::Digested`] child's columns digest opens with: the
/// parent's in-guest leg absorbs it first ([`super::wlfm_leg`]), the host's
/// check too ([`digested_columns_digest`]).
pub const DIGESTED_COLUMNS_TAG: &[u8] = b"LAMBDAVM_LFM_DIGESTED_COLUMNS_V1/B3W";

/// One table's entry in a digested child's columns digest: its index, its
/// height, its reduced point and its prefix's values there, in preprocessed
/// column order.
pub struct DigestedTable<'a> {
    pub table: usize,
    pub num_vars: u8,
    pub point: &'a [FieldElement<E>],
    pub values: &'a [FieldElement<E>],
}

/// The columns digest's head, as the host and the in-guest leg absorb it: the
/// tag ([`DIGESTED_COLUMNS_TAG`]), the child's identity and the number of
/// tables (u64 LE). 76 bytes, a multiple of four, so the first table's head
/// ends on a 4-byte boundary too ([`digested_table_head`]).
pub fn digested_columns_head(program_id: &Commitment, tables: usize) -> Vec<u8> {
    let mut head = Vec::with_capacity(DIGESTED_COLUMNS_TAG.len() + 32 + 8);
    head.extend_from_slice(DIGESTED_COLUMNS_TAG);
    head.extend_from_slice(program_id);
    head.extend_from_slice(&(tables as u64).to_le_bytes());
    head
}

/// The bytes of one table's head in the columns digest
/// ([`digested_table_head`]).
pub const DIGESTED_TABLE_HEAD: usize = 20;

/// One table's head in the columns digest, as both sides absorb it: its index
/// (u64 LE), its height (u32 LE) and its column count (u64 LE). 20 bytes, a
/// multiple of four: every coordinate and value after it (24 bytes each)
/// starts on a 4-byte boundary, where the in-guest absorb takes its halves as
/// they stand and splices none of them byte by byte.
pub fn digested_table_head(table: usize, num_vars: u8, count: usize) -> [u8; DIGESTED_TABLE_HEAD] {
    let mut head = [0u8; DIGESTED_TABLE_HEAD];
    head[..8].copy_from_slice(&(table as u64).to_le_bytes());
    head[8..12].copy_from_slice(&u32::from(num_vars).to_le_bytes());
    head[12..].copy_from_slice(&(count as u64).to_le_bytes());
    head
}

/// ★ A [`WlfmPrep::Digested`] child's columns digest, as its parent publishes
/// it: on a fresh transcript of the family's hash, the head
/// ([`digested_columns_head`]: the tag, the child's identity, the number of
/// tables), then each table's head ([`digested_table_head`]: its index,
/// height and column count), its point's coordinates and its columns' values
/// (each an extension element as the transcript absorbs it); the digest is
/// the transcript's state. Every table with instruction columns appears once,
/// in table order ([`WlfmArtifacts::digested_tables`]), and the in-guest leg
/// absorbs the same bytes in the same order. The BLAKE3 family's alone.
///
/// ⛔ The whole node-width state (`whir_hash::sponge_state`: 256 bits, 320
/// under `blake2b-320`): the prover influences both sides of the comparison
/// (the points in the file, and level 1's proof, hence the values the leg
/// digests), so a wrong column is accepted only through a collision, and the
/// digest is twice the security target.
pub fn digested_columns_digest(
    program_id: &Commitment,
    tables: &[DigestedTable<'_>],
) -> Result<Commitment, String> {
    let mut t = multilinear::whir_hash::whir_sponge();
    t.append_bytes(&digested_columns_head(program_id, tables.len()));
    for table in tables {
        t.append_bytes(&digested_table_head(
            table.table,
            table.num_vars,
            table.values.len(),
        ));
        for coordinate in table.point {
            t.append_field_element(coordinate);
        }
        for value in table.values {
            t.append_field_element(value);
        }
    }
    Ok(multilinear::whir_hash::sponge_state(&t))
}

/// The words a parent publishes a columns digest as: words of `u32` lanes at
/// the node width ([`super::proof_arena::commitment_words_for`]), two for 32
/// bytes and three for `blake2b-320`'s 40.
pub fn digest_words(digest: &Commitment) -> Vec<LfmWord> {
    super::proof_arena::commitment_words_for(digest, super::edsl::WrapHash::Blake3)
}

/// Each column's multilinear extension at `point`, `point[0]` its top
/// variable ([`Mle::evaluate_in_on_host`]'s order), on the host, every column
/// at once and in parallel ([`Mle::evaluate_all_on_host`]). Refuses a column
/// of another height than the point's.
pub fn evaluate_columns_at(
    columns: &[Mle<F>],
    point: &[FieldElement<E>],
) -> Result<Vec<FieldElement<E>>, String> {
    Mle::evaluate_all_on_host(columns, point).map_err(|e| format!("a column at a point: {e:?}"))
}

/// ★ THE DIGESTED CHECK, the host's half of a [`WlfmPrep::Digested`]
/// binding: the child's derived artifacts (with their columns), the points
/// the file carries (one a table with instruction columns, in table order),
/// and the two words its parent published. Each point must have its table's
/// height; each column is evaluated at its table's point
/// ([`evaluate_columns_at`]), the digest computed as the parent computes it
/// ([`digested_columns_digest`]) and compared with the words. Every
/// refusal is an error: the points are untrusted.
pub fn check_digested(
    a: &WlfmArtifacts,
    points: &[Vec<FieldElement<E>>],
    published: &[LfmWord],
) -> Result<(), String> {
    compare_digest_words(&derive_digest_words(a, points)?, published)
}

pub(crate) fn derive_digest_words(
    a: &WlfmArtifacts,
    points: &[Vec<FieldElement<E>>],
) -> Result<Vec<LfmWord>, String> {
    check_digested_binding(a)?;
    check_evaluated(&a.counts, &a.table_num_vars, &a.evaluated)?;
    let tables = check_digested_point_shapes(a, points)?;
    let values: Vec<Vec<FieldElement<E>>> = points
        .iter()
        .zip(&tables)
        .map(|(point, &(table, _, _))| evaluate_columns_at(&a.evaluated[table], point))
        .collect::<Result<_, _>>()?;
    digest_of_values(a, &tables, points, &values)
}

/// Heights of the digested tables in each group. A shifted factor would
/// require its own reduced point and cannot use the group-point encoding.
fn group_point_shape(a: &WlfmArtifacts) -> Result<Vec<Vec<usize>>, String> {
    check_digested_binding(a)?;
    let airs = a.airs();
    let shapes = a.shapes(&airs);
    let refs = airs.air_refs();
    let mut groups = Vec::with_capacity(a.sizes.len());
    for group in a.groups() {
        let mut widths = Vec::new();
        for table in group {
            if a.counts[table] == 0 {
                continue;
            }
            let (columns, height) = shapes[table];
            let layout = layout_of(refs[table], columns, height)
                .map_err(|error| format!("table {table}'s layout: {error:?}"))?;
            if layout
                .kinds()
                .iter()
                .filter_map(|kind| kind.source())
                .any(|s| s.offset != 0)
            {
                return Err(format!("digested table {table} has a shifted factor"));
            }
            widths.push(height);
        }
        groups.push(widths);
    }
    Ok(groups)
}

pub(crate) fn compress_group_points(
    a: &WlfmArtifacts,
    points: &[Vec<FieldElement<E>>],
) -> Result<Vec<Vec<FieldElement<E>>>, String> {
    check_digested_points(a, points)?;
    let mut from = 0;
    group_point_shape(a)?
        .into_iter()
        .map(|widths| {
            let group = &points[from..from + widths.len()];
            from += widths.len();
            let longest = group.iter().max_by_key(|point| point.len());
            let point = longest.map_or(&[][..], Vec::as_slice);
            if group.iter().any(|prefix| !point.starts_with(prefix)) {
                return Err("the digested tables' points do not share their group prefix".into());
            }
            Ok(point.to_vec())
        })
        .collect()
}

pub(crate) fn expand_group_points(
    a: &WlfmArtifacts,
    points: &[Vec<FieldElement<E>>],
) -> Result<Vec<Vec<FieldElement<E>>>, String> {
    let groups = group_point_shape(a)?;
    if points.len() != groups.len() {
        return Err(format!(
            "the digest file carries {} group points, expected {}",
            points.len(),
            groups.len()
        ));
    }
    let mut tables = Vec::new();
    for (group, (point, widths)) in points.iter().zip(groups).enumerate() {
        let expected = widths.iter().copied().max().unwrap_or_default();
        if point.len() != expected {
            return Err(format!(
                "group point {group} has {} coordinates, expected {expected}",
                point.len()
            ));
        }
        tables.extend(widths.into_iter().map(|height| point[..height].to_vec()));
    }
    Ok(tables)
}

/// [`check_digested`]'s refusals that read no column: the binding, then the
/// points' count and each point's height. Returns the tables with
/// instruction columns, `(table, height, count)` in table order, one a point.
/// Run before anything is derived from the points.
pub(crate) fn check_digested_points(
    a: &WlfmArtifacts,
    points: &[Vec<FieldElement<E>>],
) -> Result<Vec<(usize, u8, usize)>, String> {
    check_digested_binding(a)?;
    check_digested_point_shapes(a, points)
}

/// A digested level, bound to a statement ([`check_bound`]).
fn check_digested_binding(a: &WlfmArtifacts) -> Result<(), String> {
    if a.prep != WlfmPrep::Digested {
        return Err(format!(
            "the digested check is a digested level's, not one under {:?}",
            a.prep
        ));
    }
    check_bound(a)
}

/// One point a table with instruction columns, each of its table's height.
fn check_digested_point_shapes(
    a: &WlfmArtifacts,
    points: &[Vec<FieldElement<E>>],
) -> Result<Vec<(usize, u8, usize)>, String> {
    let tables = a.digested_tables();
    if points.len() != tables.len() {
        return Err(format!(
            "the file carries {} points for level 1's {} tables with instruction columns",
            points.len(),
            tables.len()
        ));
    }
    for (point, &(table, num_vars, _)) in points.iter().zip(&tables) {
        if point.len() != num_vars as usize {
            return Err(format!(
                "the file's point for table {table} has {} coordinates; the table is 2^{num_vars} \
                 rows",
                point.len()
            ));
        }
    }
    Ok(tables)
}

/// [`check_digested`]'s comparison: each table's `values` at its point (in
/// `tables`' order, as [`check_digested_points`] returns them), digested as
/// the parent digests them ([`digested_columns_digest`]) and compared with
/// the two words its parent published. Refuses a value count other than the
/// table's column count. Tests only: the published file's verifier feeds the
/// derived digest to the last proof instead ([`digest_of_values`]).
#[cfg(test)]
pub(crate) fn compare_digested(
    a: &WlfmArtifacts,
    tables: &[(usize, u8, usize)],
    points: &[Vec<FieldElement<E>>],
    values: &[Vec<FieldElement<E>>],
    published: &[LfmWord],
) -> Result<(), String> {
    compare_digest_words(&digest_of_values(a, tables, points, values)?, published)
}

pub(crate) fn digest_of_values(
    a: &WlfmArtifacts,
    tables: &[(usize, u8, usize)],
    points: &[Vec<FieldElement<E>>],
    values: &[Vec<FieldElement<E>>],
) -> Result<Vec<LfmWord>, String> {
    if values.len() != tables.len()
        || values
            .iter()
            .zip(tables)
            .any(|(v, &(_, _, count))| v.len() != count)
    {
        return Err(format!(
            "{} tables' values for level 1's {} tables with instruction columns",
            values.len(),
            tables.len()
        ));
    }
    // Under witness multiplicities each table's send counts leave the digest
    // (the parent's leg leaves them out by the same rule, `digested_columns`).
    let kept: Vec<Vec<FieldElement<E>>> = if a.witness_mult {
        let airs = a.airs();
        let refs = airs.air_refs();
        tables
            .iter()
            .zip(values)
            .map(|(&(table, _, count), values)| {
                let air = refs
                    .get(table)
                    .ok_or_else(|| format!("digested table {table} has no AIR"))?;
                let keep = digested_columns(true, air.bus_interactions(), count)?;
                Ok(keep.iter().map(|&c| values[c]).collect())
            })
            .collect::<Result<_, String>>()?
    } else {
        Vec::new()
    };
    let entries: Vec<DigestedTable<'_>> = tables
        .iter()
        .zip(points)
        .zip(values)
        .enumerate()
        .map(
            |(k, ((&(table, num_vars, _), point), values))| DigestedTable {
                table,
                num_vars,
                point,
                values: if a.witness_mult { &kept[k] } else { values },
            },
        )
        .collect();
    let digest = digested_columns_digest(&a.program_id, &entries)?;
    Ok(digest_words(&digest))
}

fn compare_digest_words(derived: &[LfmWord], published: &[LfmWord]) -> Result<(), String> {
    if derived != published {
        return Err(
            "the published columns digest differs from the host's: level 1's instruction \
             columns at the file's points, as this verifier derives them from the file's \
             statement, are not the ones the last level verified (a level 1 other than the \
             statement's program, or a statement other than the proved one: level 1's identity \
             holds the statement's id, and this check runs before the last proof's)"
                .into(),
        );
    }
    Ok(())
}

/// A program id is one node wide ([`crate::b2h::BindHash`]: 40 bytes under
/// `blake2b-320`). Every byte of the statement a bound level is bound to, the
/// tail included, moves it, as does every column digest's; the host refuses a
/// stated id that is not the one its artifacts derive (`LeafArtifacts::into_artifacts`
/// compares the whole id).
#[cfg(test)]
mod program_id_width_tests {
    use super::*;
    use multilinear::whir_hash::WHIR_DIGEST_BYTES;

    fn artifacts(prep: WlfmPrep, bound: Commitment) -> WlfmArtifacts {
        let rate = WlfmRate::Two;
        WlfmArtifacts {
            rate,
            hasher: HasherKind::default(),
            table_num_vars: vec![4],
            counts: vec![1],
            sizes: vec![1],
            config: wlfm_config(rate, &[(4, 1)]),
            prep,
            final_poly: FinalPoly::Off,
            fold: None,
            first_fold: None,
            shrink: None,
            argue_bin: None,
            grind: None,
            rounds: None,
            lfm_chunks: Vec::new(),
            b3l: B3lShape::default(),
            stacks: Vec::new(),
            evaluated: Vec::new(),
            bound: Some(bound),
            program_id: [0u8; WHIR_DIGEST_BYTES],
            cuts: ChipCuts::NONE,
            witness_mult: false,
        }
    }

    #[test]
    fn a_program_id_binds_every_byte_of_its_statement() {
        let bound: Commitment = core::array::from_fn(|i| i as u8 + 1);
        for prep in [WlfmPrep::Digested, WlfmPrep::EvaluatedBound] {
            let id = wlfm_program_id(&artifacts(prep, bound));
            #[cfg(feature = "blake2b-320")]
            assert_ne!(id[32..], [0u8; 8], "{prep:?}: the id's tail is hash output");
            for k in 0..WHIR_DIGEST_BYTES {
                let mut other = bound;
                other[k] ^= 1;
                let moved = wlfm_program_id(&artifacts(prep, other));
                assert_ne!(moved, id, "{prep:?}: bound byte {k} moves the id");
                #[cfg(feature = "blake2b-320")]
                assert_ne!(
                    moved[32..],
                    id[32..],
                    "{prep:?}: bound byte {k}, the id's tail"
                );
            }
        }
    }

    #[test]
    fn a_column_digest_is_one_node_of_hash_output() {
        let col = |v: u64| Mle::new(vec![FieldElement::<F>::from(v); 4]).expect("an MLE");
        let one = column_digests(&[col(3)]);
        let two = column_digests(&[col(4)]);
        assert_eq!(one[0].len(), WHIR_DIGEST_BYTES);
        assert_ne!(one[0], two[0]);
        #[cfg(feature = "blake2b-320")]
        {
            assert_ne!(
                one[0][32..],
                [0u8; 8],
                "a column digest's tail is hash output"
            );
            assert_ne!(one[0][32..], two[0][32..]);
        }
    }
}

#[cfg(test)]
mod columns_digest_width_tests {
    use super::*;

    /// A columns digest is published whole at the node width
    /// ([`super::super::wlfm_leg::DIGEST_PUBLIC_WORDS`] words: three, all 40
    /// bytes, under `blake2b-320`), and a change in its last byte, in the
    /// BLAKE2b-320 tail, is refused by the host's comparison.
    #[test]
    fn a_columns_digest_binds_its_last_byte() {
        let program_id: Commitment = core::array::from_fn(|i| i as u8 + 3);
        let digest = digested_columns_digest(&program_id, &[]).expect("digests");
        let words = digest_words(&digest);
        assert_eq!(words.len(), super::super::wlfm_leg::DIGEST_PUBLIC_WORDS);
        assert!(compare_digest_words(&words, &words).is_ok());
        let mut tampered = digest;
        *tampered.last_mut().expect("a digest has bytes") ^= 1;
        assert!(
            compare_digest_words(&words, &digest_words(&tampered)).is_err(),
            "a digest's last byte is bound"
        );
    }
}

/// ★ The prover's own check of a digested level's proof against its program:
/// each table's reduced claim ([`wlfm_reduced_claims`], in table order)
/// against the prover's own instruction columns (`columns[t]`, derived from
/// its program on the host, as the verifier derives its own) evaluated at the
/// claim's point. The replay checks the proof against the level's shape and
/// the digest self-check the replay against the leg; this one checks the
/// prefix the proof committed (written from the records, on the card for some
/// tables) against the program's, so a prover whose trace prefix is not its
/// program's (a card fill fault, a prover bug) refuses before it writes a file
/// every verifier refuses ([`check_digested`]).
pub fn check_claims_against_columns(
    a: &WlfmArtifacts,
    columns: &[Vec<Mle<F>>],
    claims: &[ReducedPrefix],
) -> Result<(), String> {
    let tables = a.digested_tables();
    if claims.len() != tables.len() {
        return Err(format!(
            "{} reduced claims for {} tables with instruction columns",
            claims.len(),
            tables.len()
        ));
    }
    for (&(table, _, count), (point, values)) in tables.iter().zip(claims) {
        let own = columns
            .get(table)
            .filter(|cols| cols.len() == count && values.len() == count)
            .ok_or_else(|| {
                format!(
                    "table {table}: {count} instruction columns, the prover holds {} and the \
                     proof claims {}",
                    columns.get(table).map_or(0, Vec::len),
                    values.len()
                )
            })?;
        let at = evaluate_columns_at(own, point)?;
        if let Some(c) = (0..count).find(|&c| at[c] != values[c]) {
            return Err(format!(
                "level 1's proof claims table {table}'s instruction column {c} at its point as \
                 another value than its program's column there: the proof's trace is not its \
                 program's, and the file would be refused"
            ));
        }
    }
    Ok(())
}

/// A Merkle cap policy as two bytes: a variant tag and its height.
/// The chain format's retired 4-ary cap as every W-LFM config set it while
/// the format had the field. The commitments were binary, so nothing read it
/// but the identity, which keeps its bytes ([`wlfm_program_id`]) and its text
/// ([`format_identity_text`]) so no program's identity moves.
pub(crate) const RETIRED_ARITY4_CAP: crypto::merkle_tree::cap::CapPolicy =
    crypto::merkle_tree::cap::CapPolicy::Fixed(2);

fn cap_bytes(cap: crypto::merkle_tree::cap::CapPolicy) -> [u8; 2] {
    use crypto::merkle_tree::cap::CapPolicy;
    match cap {
        CapPolicy::Off => [0, 0],
        CapPolicy::Auto => [1, 0],
        CapPolicy::Fixed(h) => [2, h],
    }
}

/// The chain format's text a W-LFM program's identity hashes: its `Debug`
/// form with the round form left out, which [`wlfm_program_id`] hashes on its
/// own (and not at all under today's form), and with a batched argue's
/// one-layer GKR ladder left out (a two-layer ladder stays in the text). So
/// the identity of every program under today's form is the one it had before
/// the round form and the ladder existed, byte for byte: the text is today's
/// format as its `Debug` printed it then, the retired 4-ary cap
/// ([`RETIRED_ARITY4_CAP`]) back in its place after the argue.
///
/// ★ THE ONE LEVER THAT MOVES NO IDENTITY: the path form ([`PathForm`]). It says how a verifier is
/// handed the nodes that authenticate the openings, never what is committed, sampled or absorbed:
/// the roots, the positions and every transcript call are the same under both forms. The identity
/// is the first thing a transcript absorbs, so folding the form in would give one statement two
/// transcripts. Each side still holds the form as its own constant ([`WlfmArtifacts::with_frontier`]).
pub(crate) fn format_identity_text(format: &multilinear::whir_chain::ChainFormat) -> String {
    let today = multilinear::whir_chain::ChainFormat {
        rounds: multilinear::whir_chain::RoundForm::Unset,
        paths: PathForm::Capped,
        ..*format
    };
    let text = format!("{today:?}");
    // The form's own bytes are hashed apart; the text names none.
    let field = ", rounds: Unset";
    debug_assert_eq!(
        text.matches(field).count(),
        1,
        "the chain format's Debug names its round form once"
    );
    let ladder = ", ladder: Single";
    debug_assert!(
        text.matches(ladder).count() <= 1,
        "the chain format's Debug names its GKR ladder at most once"
    );
    let group = ", group: ";
    debug_assert_eq!(
        text.matches(group).count(),
        1,
        "the chain format's Debug names its group fold once"
    );
    text.replacen(field, "", 1)
        .replacen(ladder, "", 1)
        .replacen(
            group,
            &format!(", arity4_cap: {RETIRED_ARITY4_CAP:?}{group}"),
            1,
        )
}

/// ★ The identity a parent holds for a W-LFM child: [`crate::b2h::BindHash`]
/// (Keccak-256; BLAKE2b-320 under `blake2b-320`, one node wide) over the tag, the
/// machine version, the hasher and the chip set, the WHIR hash's name, the
/// rate, every table's height and preprocessed count, the groups, every
/// prepared stack (its group, its tables and its roots), the chain config's
/// every word, and the binding's tail. Nothing a proof states. What it names
/// depends on how the instruction columns are bound:
/// - [`WlfmPrep::Stacked`]: the PROGRAM under this format: the prepared roots
///   commit to its instruction columns.
/// - [`WlfmPrep::Evaluated`]: the program's shape and format and a keccak of
///   every instruction column, so the program too.
/// - [`WlfmPrep::Digested`] and [`WlfmPrep::EvaluatedBound`]: a STATEMENT and
///   a SHAPE, not a program: the shape and format, then the binding's tag and
///   the statement it is bound to ([`WlfmArtifacts::bound`], a block's id),
///   and no column. Two programs of one shape bound to one statement share it;
///   what binds the columns is the host evaluating its own (the digested check
///   for a digested level, the last proof's check for a bound one). Under a
///   statement a verifier derives both programs from, the statement names the
///   programs for that verifier.
pub fn wlfm_program_id(a: &WlfmArtifacts) -> Commitment {
    let mut h = crate::b2h::BindHash::new();
    h.update(WLFM_PROGRAM_TAG);
    h.update(LFM_MACHINE_VERSION.to_le_bytes());
    h.update([a.hasher.as_tag(), WLFM_CHIP_TAG]);
    h.update(multilinear::whir_hash::WHIR_HASH_NAME.as_bytes());
    h.update((a.rate.factor() as u64).to_le_bytes());
    // The retired `LFM_HASH` table's instance count: one, for every program.
    h.update(1u64.to_le_bytes());
    h.update((a.table_num_vars.len() as u64).to_le_bytes());
    for (&num_vars, &count) in a.table_num_vars.iter().zip(&a.counts) {
        h.update([num_vars]);
        h.update((count as u64).to_le_bytes());
    }
    h.update((a.sizes.len() as u64).to_le_bytes());
    for &size in &a.sizes {
        h.update((size as u64).to_le_bytes());
    }
    h.update((a.stacks.len() as u64).to_le_bytes());
    for stack in &a.stacks {
        h.update((stack.group as u64).to_le_bytes());
        h.update((stack.tables.len() as u64).to_le_bytes());
        for &(table, n) in &stack.tables {
            h.update((table as u64).to_le_bytes());
            h.update((n as u64).to_le_bytes());
        }
        h.update((stack.roots.len() as u64).to_le_bytes());
        for root in &stack.roots {
            h.update(root);
        }
    }
    let c = &a.config;
    for word in [
        c.log_blowup as u64,
        c.log_folding as u64,
        c.num_queries as u64,
        c.fold_word(),
        c.format.stack.get() as u64,
    ] {
        h.update(word.to_le_bytes());
    }
    h.update([c.grind.folding, c.grind.ood, c.grind.query]);
    h.update(cap_bytes(c.format.cap));
    h.update(cap_bytes(RETIRED_ARITY4_CAP));
    match c.format.argue {
        ArgueFormat::PerTable => h.update([0u8, 0]),
        ArgueFormat::Batched { bin_log_cells, .. } => h.update([1u8, bin_log_cells]),
    }
    // The rest of the format, whole: a lever added later moves the identity.
    h.update(format_identity_text(&c.format).as_bytes());
    match c.format.rounds {
        multilinear::whir_chain::RoundForm::Unset => {}
        multilinear::whir_chain::RoundForm::Whir(rounds) => {
            h.update(b"ROUND FORM");
            h.update(rounds.identity_bytes());
        }
    }
    // The chips' cut, when any chip is cut: each chip's table count (their
    // heights are in the table list above). A program with no cut chip folds
    // nothing here.
    if a.lfm_chunks.iter().any(|c| c.len() > 1) {
        h.update(b"CHUNKS");
        for chunks in &a.lfm_chunks {
            h.update((chunks.len() as u64).to_le_bytes());
        }
    }
    // The lean BLAKE3 tables, when the program has any: their round count and
    // their chunks (their heights are in the table list above). A program
    // with none folds nothing here, so its identity is unchanged.
    if !a.b3l.is_empty() {
        h.update(b"B3L");
        h.update((super::b3l::ROUNDS as u64).to_le_bytes());
        h.update((a.b3l.rounds.len() as u64).to_le_bytes());
        h.update((a.b3l.heads.len() as u64).to_le_bytes());
        // The one-output selects' chunks, only when a program has them.
        if !a.b3l.muxes.is_empty() {
            h.update(b"MUX");
            h.update((a.b3l.muxes.len() as u64).to_le_bytes());
        }
        // The cap tables' and reads' chunks, only when a program has them.
        if !a.b3l.caps.is_empty() || !a.b3l.cap_reads.is_empty() {
            h.update(b"CAP");
            h.update((a.b3l.caps.len() as u64).to_le_bytes());
            h.update((a.b3l.cap_reads.len() as u64).to_le_bytes());
        }
    }
    // Witness multiplicities: the send counts are the prover's and LFM_LANES
    // takes its gates. Off folds nothing, so today's identities are unchanged.
    if a.witness_mult {
        h.update(b"WITNESS MULT");
    }
    // Under the evaluated binding there are no roots to fold: the columns
    // themselves, every value, one digest a column. (The stacked binding's
    // identity is unchanged.)
    if a.prep == WlfmPrep::Evaluated {
        h.update(b"EVALUATED");
        for cols in &a.evaluated {
            h.update((cols.len() as u64).to_le_bytes());
            for digest in column_digests(cols) {
                h.update(digest);
            }
        }
    }
    // Under the digested binding neither: the parent digests the columns at
    // their points and the host compares ([`check_digested`]), so the
    // identity folds the statement the program was derived from instead
    // ([`check_bound`] refuses a digested level bound to none).
    if a.prep == WlfmPrep::Digested {
        h.update(b"DIGESTED BOUND");
        h.update(
            a.bound
                .unwrap_or([0u8; multilinear::whir_hash::WHIR_DIGEST_BYTES]),
        );
    }
    // A last level the host evaluates whose level 1 is digested: no column
    // digest either (the host evaluates every column at its point), the
    // statement instead.
    if a.prep == WlfmPrep::EvaluatedBound {
        h.update(b"EVALUATED BOUND");
        h.update(
            a.bound
                .unwrap_or([0u8; multilinear::whir_hash::WHIR_DIGEST_BYTES]),
        );
    }
    // PoC (G2): the one closing stack, opened on the closing fork. "PREFIX
    // ONCE": the closing stack is the prefix's only commitment, no group's
    // stack holds it ([`stacked_shapes`]), so a layout from before cannot
    // share an identity with this one even where the cut is unchanged.
    if a.prep.is_closing() {
        h.update(b"CLOSING PREFIX ONCE");
    }
    // Lane 125: a closing level the host verifies (route 2's fixed last level) never shares an
    // identity with a closing level a parent verifies in-guest.
    if a.prep == WlfmPrep::ClosingHost {
        h.update(b"CLOSING HOST JOINT OPENING V1");
    }
    crate::b2h::bind_node(h)
}

/// Each column's [`crate::b2h::BindHash`] over its length and its values, eight
/// little-endian canonical bytes each: the evaluated identity's leaves.
fn column_digests(cols: &[Mle<F>]) -> Vec<Commitment> {
    let digest = |col: &Mle<F>| -> Commitment {
        let evals = col.evals();
        let mut bytes = Vec::with_capacity(8 * (evals.len() + 1));
        bytes.extend_from_slice(&(evals.len() as u64).to_le_bytes());
        for v in evals {
            bytes.extend_from_slice(&F::canonical(v.value()).to_le_bytes());
        }
        crate::b2h::bind_digest(&bytes)
    };
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        cols.par_iter().map(digest).collect()
    }
    #[cfg(not(feature = "parallel"))]
    {
        cols.iter().map(digest).collect()
    }
}

/// A word's four lanes, each its canonical value as eight big-endian bytes:
/// under Poseidon1 one 32-byte `append_bytes` is its length and these four
/// felts, which the in-guest leg absorbs as the word's unpacked lanes.
pub fn word_bytes(word: &LfmWord) -> [u8; 32] {
    let mut bytes = [0u8; 32];
    for (lane, out) in word.iter().zip(bytes.chunks_mut(8)) {
        out.copy_from_slice(&F::canonical(lane.value()).to_be_bytes());
    }
    bytes
}

/// The statement's constant calls, before the words: the tag, the program id,
/// and the machine version with the word count. The in-guest leg absorbs these
/// as program constants, call for call.
pub fn statement_head(program_id: &Commitment, num_words: usize) -> [Vec<u8>; 3] {
    statement_head_for(program_id, num_words)
}

/// [`statement_head`] under `family`: its tag first.
pub fn statement_head_for(program_id: &Commitment, num_words: usize) -> [Vec<u8>; 3] {
    let mut counts = Vec::with_capacity(16);
    counts.extend_from_slice(&u64::from(LFM_MACHINE_VERSION).to_le_bytes());
    counts.extend_from_slice(&(num_words as u64).to_le_bytes());
    [WLFM_B3_STATEMENT_TAG.to_vec(), program_id.to_vec(), counts]
}

/// ★ Binds a W-LFM statement before any root: [`statement_head`]'s calls, then
/// each public word as one 32-byte call ([`word_bytes`]). The word indices are
/// not absorbed: they are `0..n` by construction, and the verifier refuses any
/// other claim.
pub fn absorb_wlfm_statement(
    transcript: &mut impl IsTranscript<E>,
    program_id: &Commitment,
    public_words: &[(u32, LfmWord)],
) {
    absorb_wlfm_statement_for(transcript, program_id, public_words)
}

/// [`absorb_wlfm_statement`] under `family`'s tag.
pub fn absorb_wlfm_statement_for(
    transcript: &mut impl IsTranscript<E>,
    program_id: &Commitment,
    public_words: &[(u32, LfmWord)],
) {
    for call in statement_head_for(program_id, public_words.len()) {
        transcript.append_bytes(&call);
    }
    for (_, word) in public_words {
        transcript.append_bytes(&word_bytes(word));
    }
}

/// ★ Proves a filled program against its build. The traces must have been
/// filled for the build's hasher.
#[cfg(test)]
pub(crate) fn prove_wlfm_filled(build: &WlfmBuild, filled: LfmFilled) -> Result<WlfmProof, String> {
    prove_wlfm_traces(build, filled, true)
}

/// [`prove_wlfm_filled`] with the prover's prefix check `check_prefix`ed or not:
/// only a test turns it off, to show the VERIFIER refuses a forged program.
#[cfg(test)]
pub(crate) fn prove_wlfm_traces(
    build: &WlfmBuild,
    filled: LfmFilled,
    check_prefix: bool,
) -> Result<WlfmProof, String> {
    prove_wlfm_traces_as(build, filled, check_prefix, WlfmProving::Held)
}

/// [`prove_wlfm_traces`] held and streamed as `proving` says.
pub(crate) fn prove_wlfm_traces_as(
    build: &WlfmBuild,
    filled: LfmFilled,
    check_prefix: bool,
    proving: WlfmProving,
) -> Result<WlfmProof, String> {
    prove_wlfm_traces_observed(build, filled, check_prefix, proving, &|_| {})
}

/// What a W-LFM prove hands an observer as each group is opened: the group's
/// share of the proof, every root and every commit-time answer
/// ([`multilinear_block::GroupOpened`]).
pub(crate) type WlfmObserver<'a> = &'a (dyn Fn(multilinear_block::GroupOpened<'_, F, E>) + Sync);

/// [`prove_wlfm_traces_as`], calling `on_group` as each group is opened: what
/// a caller that streams the next level's execution over this proof reads.
/// The observer reads; the proof is the same with any observer.
pub(crate) fn prove_wlfm_traces_observed(
    build: &WlfmBuild,
    filled: LfmFilled,
    check_prefix: bool,
    proving: WlfmProving,
    on_group: WlfmObserver<'_>,
) -> Result<WlfmProof, String> {
    if build.released {
        return Err("a build whose prover half was let go proves no more".into());
    }
    let stacks = &build.stacks;
    prove_traces_under(build, stacks, filled, check_prefix, proving, on_group, None)?
        .map(|(proof, _)| proof)
        .ok_or_else(|| "a whole W-LFM prove returned no proof".into())
}

/// The assembler's split prove: the proof, and whether the observer saw an
/// assembled proof that the check then refused (the check runs beside the
/// observer's consumers, speculatively). Under `restream` the proof returned
/// is the repaired one (the peer's groups opened here), the pieces the
/// observer saw are not it, and the caller must discard what it built from
/// them (or fail the attempt) before anything is written.
pub(crate) struct SplitProved {
    pub proof: WlfmProof,
    pub restream: bool,
}

/// [`prove_wlfm_traces_observed`] with the level's groups split between this
/// process and its peer ([`GroupExchange`]): `None` when this process only
/// contributes its groups and the peer assembles the proof. The assembled
/// proof is the one-process prove's byte for byte, and `on_group` sees the
/// same groups in the same order (a closing level's closing opening last),
/// once every group is in.
pub(crate) fn prove_wlfm_traces_split(
    build: &WlfmBuild,
    filled: LfmFilled,
    exchange: &mut dyn GroupExchange,
    on_group: WlfmObserver<'_>,
) -> Result<Option<SplitProved>, String> {
    if build.released {
        return Err("a build whose prover half was let go proves no more".into());
    }
    let stacks = &build.stacks;
    Ok(prove_traces_under(
        build,
        stacks,
        filled,
        true,
        WlfmProving::Streamed,
        on_group,
        Some(exchange),
    )?
    .map(|(proof, restream)| SplitProved { proof, restream }))
}

/// One process's side of a W-LFM level whose groups two processes prove
/// (route 2's pair, stage 2: level 1 on both cards; the 160-bit branch's
/// final join split, D-160-JOIN-SPLIT, is the same machinery). Each process
/// fills the whole level, then commits and opens only its own groups under
/// their canonical labels ([`BlockCommitted::commit_replica_groups`],
/// [`BlockCommitted::open_replica_groups`]); the exchange carries each
/// group's receipt (its roots and commit-time answers) and the opened parts
/// with their per-column claims. Every group's fork is drawn from the whole
/// front and its own label, so the assembled proof is the one-process
/// prove's byte for byte. On a closing level ([`WlfmPrep::Closing`]) no group
/// holds a prepared stack; the assembler opens the one closing stack after
/// every group is placed, from the groups' claims, as the one-process prove
/// does. The exchange only transports: [`prove_split`] places what it
/// returns, each group once, and checks its own groups' receipts in the
/// front.
pub(crate) trait GroupExchange: Send {
    /// This process's groups of the level's `groups`, ascending, each once.
    fn own(&self, groups: usize) -> Vec<usize>;
    /// The worker's groups, when an end learns them from the level both
    /// processes built ([`split_worker_groups`]) rather than holding its own.
    fn assign(&mut self, _worker: &[usize]) {}
    /// The coordinator's decision, at its level's prove, to split it with
    /// `worker` (empty: the level does not split): true only when the peer is
    /// ready now; otherwise the coordinator proves the level alone, at once.
    fn go(&mut self, worker: &[usize]) -> bool {
        !worker.is_empty()
    }
    /// Whether this process assembles the proof (the coordinator); the other
    /// process sends its opened groups and proves nothing more.
    fn assembles(&self) -> bool;
    /// Hands over this process's receipts and returns the peer's: together
    /// every group's, each once.
    fn receipts(
        &mut self,
        own: &[(usize, Committed<E>)],
    ) -> Result<Vec<(usize, Committed<E>)>, String>;
    /// The contributor's opened groups, sent to the assembler under the
    /// front's seal ([`SealedPlan::digest`]).
    fn send_parts(&mut self, seal: &Commitment, own: OpenedGroups) -> Result<(), String>;
    /// The assembler's wait for the peer's opened groups under the front's
    /// seal. An error (late, refused or malformed) makes the assembler open
    /// the peer's groups itself ([`prove_split`]).
    fn peer_parts(&mut self, seal: &Commitment) -> Result<OpenedGroups, String>;
    /// A closing level: the contributor's claims of its groups, sent once
    /// every one is argued, before its openings end, so that the assembler
    /// opens the closing stack beside them. Called from a thread of the
    /// prove's own while the openings run. The default sends none (the parts
    /// carry the claims too).
    fn send_claims(
        &mut self,
        _seal: &Commitment,
        _claims: Vec<(usize, ColumnClaims)>,
    ) -> Result<(), String> {
        Ok(())
    }
    /// A closing level: the assembler's wait for the contributor's early
    /// claims, once its own groups are opened. An error (none, late or
    /// malformed) leaves the closing opening for after the parts.
    fn peer_claims(&mut self, _seal: &Commitment) -> Result<Vec<(usize, ColumnClaims)>, String> {
        Err("no early claims".into())
    }
}

pub(crate) use stark::multilinear_block::replica::{Committed, GroupParts, SealedPlan};

/// Price the trace groups in microseconds using Box B's warm RTX 5090 samples.
/// Commit used 86 µs per million stacked cells and 5.57 ms per table.
/// Opening used 788 µs per million full-width cells and 59 ms per group.
/// The coordinator's closing fork runs after the trace group assignment.
fn pair_group_prices(artifacts: &WlfmArtifacts) -> Vec<u64> {
    let shapes = artifacts.shapes(&artifacts.airs());
    let Ok(stacked) = stacked_shapes(artifacts.prep, &shapes, &artifacts.counts) else {
        return level_group_prices(artifacts);
    };
    artifacts
        .groups()
        .iter()
        .map(|group| {
            let cells = |shapes: &[(usize, usize)]| -> u64 {
                group
                    .iter()
                    .map(|&table| {
                        let (width, num_vars) = shapes[table];
                        (width as u64) << num_vars
                    })
                    .sum()
            };
            let commit = 86 * cells(&stacked) / 1_000_000 + 5_570 * group.len() as u64;
            let open = 788 * cells(&shapes) / 1_000_000 + 59_000;
            commit + open
        })
        .collect()
}

/// Both processes derive the worker's groups by assigning the groups with
/// the highest estimated commit and open costs first. An empty side leaves
/// the whole level with the coordinator.
pub(crate) fn split_worker_groups(artifacts: &WlfmArtifacts) -> Vec<usize> {
    let prices = pair_group_prices(artifacts);
    let worker: Vec<usize> = stark::phase_b_split::assign_cards(&prices, &[])
        .iter()
        .enumerate()
        .filter(|&(_, &card)| card == 1)
        .map(|(g, _)| g)
        .collect();
    if worker.is_empty() || worker.len() == prices.len() {
        return Vec::new();
    }
    worker
}

/// One opened group as the exchange carries it: its canonical index, its
/// parts and its per-column claims (what a closing level's closing opening
/// reads; empty on other levels). The claims are prover data, never proof
/// bytes: a wrong claim gives a wrong closing opening, which the assembler's
/// check refuses before any observer sees the proof.
pub(crate) type OpenedGroup = (usize, GroupParts<F, E>, ColumnClaims);

/// Opened groups by canonical index.
pub(crate) type OpenedGroups = Vec<OpenedGroup>;

/// Committed groups by canonical index, held by their owner until opened.
type CommittedGroups<'t> = Vec<(usize, BlockCommitted<'t, F, E>)>;

/// One process's opened groups with their stamps, before the exchange.
type OpenedHere = Vec<(
    usize,
    GroupParts<F, E>,
    multilinear_block::GroupStamps,
    ColumnClaims,
)>;

/// An assembled split level: the proof, each group's claims and each
/// group's range of the proof's tables.
type Assembled = (WlfmProof, Vec<ColumnClaims>, Vec<std::ops::Range<usize>>);

/// `own` and `peer` placed by group: every group of `n` exactly once.
fn place_groups<T>(
    n: usize,
    own: Vec<(usize, T)>,
    peer: Vec<(usize, T)>,
    what: &str,
) -> Result<Vec<T>, String> {
    let mut slots: Vec<Option<T>> = (0..n).map(|_| None).collect();
    for (g, item) in own.into_iter().chain(peer) {
        let slot = slots
            .get_mut(g)
            .ok_or_else(|| format!("{what} for group {g} of {n}"))?;
        if slot.replace(item).is_some() {
            return Err(format!("two {what} for group {g}"));
        }
    }
    slots
        .into_iter()
        .enumerate()
        .map(|(g, slot)| slot.ok_or_else(|| format!("no {what} for group {g}")))
        .collect()
}

/// The split prove's stamps: phase A, phase B and each group's (this
/// process's groups; the peer's are left default).
struct SplitStamps {
    phase_a: f64,
    phase_b: f64,
    groups: Vec<multilinear_block::GroupStamps>,
    /// The observer saw an assembled proof the check refused ([`SplitProved`]).
    restream: bool,
}

/// What [`prove_split`] needs of the level beyond its committed tables.
struct SplitLevel<'s> {
    artifacts: &'s WlfmArtifacts,
    /// The level's prepared stacks (a closing level's one closing stack).
    stacks: &'s [WlfmPrepared],
    /// Each table's shape as [`prove_closing`] reads it.
    shapes: &'s [(usize, usize)],
    statement: Vec<Vec<u8>>,
    /// The transcript after the statement, before any root.
    transcript: &'s multilinear::whir_hash::WhirSponge,
    public_words: &'s [(u32, LfmWord)],
    /// The level's phase-B overlap ([`phase_b_overlap`] of its build).
    overlap: multilinear_block::PhaseBOverlap,
}

/// [`GroupExchange`]'s prove of a level over its committed `tables`: this
/// process's groups committed, the front exchanged and drawn, its groups
/// opened, and (assembler) the proof assembled in group order, a closing
/// level's closing stack opened from every group's claims, the whole proof
/// checked, and `on_group` called on it group by group (the closing opening
/// last), as the one-process prove calls it. A level with group-held prepared
/// stacks, local lookups or per-table argues is refused.
///
/// The assembler never returns a proof with a peer's group it has not
/// checked: when any group came from the peer, the assembled proof goes
/// through `check` (the level's verifier) before any observer sees it, and a
/// refused proof has the peer's groups opened here instead, from the tables
/// this process kept. The same happens when the peer's receipts or parts do
/// not arrive. A peer's receipt that is not this host's commit of that group
/// (a front that drew other challenges) cannot be repaired under this front:
/// the prove fails and the caller's fallback proves the level again.
fn prove_split<'a>(
    tables: Vec<CommittedTable<'a, F, E>>,
    level: SplitLevel<'_>,
    exchange: &mut dyn GroupExchange,
    check: &dyn Fn(&WlfmProof) -> Result<(), String>,
    on_group: WlfmObserver<'_>,
) -> Result<(Option<WlfmProof>, SplitStamps), String> {
    type T = multilinear::whir_hash::WhirSponge;
    let SplitLevel {
        artifacts,
        stacks,
        shapes,
        statement,
        transcript,
        public_words,
        overlap,
    } = level;
    let sizes = &artifacts.sizes;
    let config = &artifacts.config;
    let closing = artifacts.prep == WlfmPrep::Closing;
    if !closing && !stacks.is_empty() {
        return Err("a split level holds no group's prepared stack".into());
    }
    let n = sizes.len();
    let own: Vec<usize> = exchange.own(n);
    if own.is_empty() || own.windows(2).any(|w| w[0] >= w[1]) || own.iter().any(|&g| g >= n) {
        return Err(format!(
            "this process's groups {own:?} are not ascending groups of {n}"
        ));
    }
    if config.format.argue == ArgueFormat::PerTable {
        return Err("a split level argues batched".into());
    }
    let assembles = exchange.assembles();
    let theirs: Vec<usize> = (0..n).filter(|g| own.binary_search(g).is_err()).collect();
    let mut by_group: Vec<Option<Vec<CommittedTable<'a, F, E>>>> = Vec::with_capacity(n);
    let mut rest = tables.into_iter();
    for (g, &size) in sizes.iter().enumerate() {
        let group: Vec<_> = rest.by_ref().take(size).collect();
        // The contributor lets the peer's tables go; the assembler keeps them
        // to open the peer's groups itself if the peer's parts fail.
        let keep = assembles || own.binary_search(&g).is_ok();
        by_group.push(keep.then_some(group));
    }
    fn commit<'t>(
        groups: Vec<(usize, Vec<CommittedTable<'t, F, E>>)>,
        config: &ChainConfig,
    ) -> Result<CommittedGroups<'t>, String> {
        let _card = super::device_permit::hold_labeled("multi_prove");
        BlockCommitted::commit_replica_groups::<T>(
            groups.into_iter(),
            config,
            crate::block_whir::tree_drop_for_chain(config),
            crate::block_whir::BlockOptions::production().narrow,
            None,
        )
        .map_err(|e| format!("{e:?}"))
    }
    let t_a = std::time::Instant::now();
    let mine = own
        .iter()
        .map(|&g| (g, by_group[g].take().expect("own group's tables")))
        .collect();
    // The peer's groups' tables, taken once: to commit them here.
    let mut take_theirs = || -> Result<Vec<(usize, Vec<CommittedTable<'a, F, E>>)>, String> {
        theirs
            .iter()
            .map(|&g| {
                by_group[g]
                    .take()
                    .map(|t| (g, t))
                    .ok_or_else(|| "a peer group's tables were let go".to_string())
            })
            .collect()
    };
    let mut committed = commit(mine, config)?;
    let receipts: Vec<(usize, Committed<E>)> = committed
        .iter()
        .map(|(g, block)| (*g, block.replica_receipt(Vec::new())))
        .collect();
    let phase_a = t_a.elapsed().as_secs_f64();
    let mut peer_present = true;
    let t_receipts = std::time::Instant::now();
    let received = exchange.receipts(&receipts);
    eprintln!(
        "LEVEL SPLIT: own commit {phase_a:.3} s, the peer's receipts waited {:.3} s ({})",
        t_receipts.elapsed().as_secs_f64(),
        if received.is_ok() { "in" } else { "none" }
    );
    let peer = match received {
        Ok(peer) => peer,
        Err(error) if assembles => {
            // No peer: every group is committed here, as one process would.
            eprintln!(
                "LEVEL SPLIT: no receipts from the peer; its groups {theirs:?} are proved here ({error})"
            );
            peer_present = false;
            let local = commit(take_theirs()?, config)?;
            let peer = local
                .iter()
                .map(|(g, block)| (*g, block.replica_receipt(Vec::new())))
                .collect();
            committed.extend(local);
            committed.sort_by_key(|(g, _)| *g);
            peer
        }
        Err(error) => return Err(error),
    };
    for (g, receipt) in &peer {
        if !receipt.prepared_roots.is_empty() || !receipt.local_digests.is_empty() {
            return Err(format!(
                "the peer's receipt for group {g} carries prepared or local parts"
            ));
        }
    }
    let plan = SealedPlan {
        statement,
        groups: place_groups(n, receipts, peer, "receipts")?,
        derived: Vec::new(),
    };
    let seal = plan.digest();
    let (roots, answers) = plan.front();
    let mut post = transcript.clone();
    let challenges = multilinear_block::absorb_roots_answers_and_challenge::<E, T>(
        &mut post,
        &roots,
        &[],
        &answers,
    );
    // Each opened group's per-column claims, kept as the replica opens it
    // (the one-process prove's observer keeps the same).
    let open = |groups: CommittedGroups<'a>,
                hook: Option<multilinear_block::ArguedHook<E>>|
     -> Result<OpenedHere, String> {
        let groups: CommittedGroups<'a> = match hook {
            Some(hook) => groups
                .into_iter()
                .map(|(g, block)| (g, block.with_argued_hook(hook.clone())))
                .collect(),
            None => groups,
        };
        let _card = super::device_permit::hold_labeled("multi_prove");
        let claims_of: std::sync::Mutex<Vec<(usize, ColumnClaims)>> =
            std::sync::Mutex::new(Vec::new());
        let keep = |opened: multilinear_block::GroupOpened<'_, F, E>| {
            claims_of.lock().unwrap_or_else(|e| e.into_inner()).push((
                opened.group,
                (opened.claim_points.to_vec(), opened.claim_values.to_vec()),
            ));
        };
        let opened = BlockCommitted::open_replica_groups::<T>(
            groups,
            config,
            &post,
            challenges,
            &[],
            None,
            &keep,
            None,
            // Each group's openings beside the next group's argue, as the
            // one-process prove of a closing level runs them (no prepared
            // stack in the pipeline); the same bytes either way.
            overlap,
        )
        .map_err(|e| format!("{e:?}"))?;
        let mut claims = claims_of.into_inner().unwrap_or_else(|e| e.into_inner());
        opened
            .into_iter()
            .map(|(g, p, s)| {
                let at = claims
                    .iter()
                    .position(|(c, _)| *c == g)
                    .ok_or_else(|| format!("group {g} was opened with no claims"))?;
                Ok((g, p, s, claims.swap_remove(at).1))
            })
            .collect()
    };
    let t_b = std::time::Instant::now();
    let opened = if closing && !assembles {
        // The contributor's claims leave as its last group is argued, from a
        // thread of their own, while its openings run here.
        let (tx, rx) = std::sync::mpsc::channel::<(usize, ColumnClaims)>();
        let tx = std::sync::Mutex::new(tx);
        let hook: multilinear_block::ArguedHook<E> =
            std::sync::Arc::new(move |g, points: &[_], values: &[_]| {
                let _ = tx
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .send((g, (points.to_vec(), values.to_vec())));
            });
        let want = own.len();
        let exchange_ref = &mut *exchange;
        std::thread::scope(|scope| {
            let sender = scope.spawn(move || -> Result<(), String> {
                let mut claims = Vec::with_capacity(want);
                while claims.len() < want {
                    let claim = rx
                        .recv()
                        .map_err(|_| "the openings ended before every claim")?;
                    claims.push(claim);
                }
                claims.sort_by_key(|(g, _)| *g);
                exchange_ref.send_claims(&seal, claims)
            });
            let opened = open(committed, Some(hook));
            match sender.join() {
                Ok(Ok(())) => {}
                Ok(Err(error)) => {
                    eprintln!("LEVEL SPLIT: the early claims were not sent ({error})")
                }
                Err(_) => eprintln!("LEVEL SPLIT: the early claims' thread panicked"),
            }
            opened
        })?
    } else {
        open(committed, None)?
    };
    let mut stamps = vec![multilinear_block::GroupStamps::default(); n];
    let mut parts: OpenedGroups = Vec::with_capacity(opened.len());
    for (g, p, s, c) in opened {
        eprintln!(
            "LEVEL SPLIT GROUP {g}: tables {} polys {} cells {} stacked {} commit {:.6} open {:.6}",
            s.tables,
            s.polys,
            s.cells,
            s.stacked_cells,
            s.upload_paid + s.commit + s.retire,
            s.upload_b + s.argue + s.encode + s.open,
        );
        stamps[g] = s;
        parts.push((g, p, c));
    }
    if !assembles {
        exchange.send_parts(&seal, parts)?;
        let phase_b = t_b.elapsed().as_secs_f64();
        return Ok((
            None,
            SplitStamps {
                phase_a,
                phase_b,
                groups: stamps,
                restream: false,
            },
        ));
    }
    // A closing level: the closing stack opened as soon as every group's
    // claims are here (the contributor's early claims, sent beside its
    // openings), so that on two cards it runs beside the peer's openings. A
    // wrong early claim gives an opening the assembled claims do not match:
    // it is opened again from those ([`close`]).
    let early: Option<(
        Vec<ColumnClaims>,
        multilinear::stacked_eval::StackedProof<F, E>,
    )> = if closing && peer_present {
        let t = std::time::Instant::now();
        let made = exchange.peer_claims(&seal).and_then(|peer| {
                let groups: Vec<usize> = peer.iter().map(|(g, _)| *g).collect();
                if groups != theirs {
                    return Err(format!("early claims for groups {groups:?}, not {theirs:?}"));
                }
                let mine: Vec<(usize, ColumnClaims)> =
                    parts.iter().map(|(g, _, c)| (*g, c.clone())).collect();
                let waited = t.elapsed().as_secs_f64();
                let all = place_groups(n, mine, peer, "claims")?;
                let held: Vec<Option<ColumnClaims>> = all.iter().cloned().map(Some).collect();
                let t = std::time::Instant::now();
                let _card = super::device_permit::hold_labeled("multi_prove");
                let opened = prove_closing(artifacts, stacks, shapes, &held, &post, None)?;
                eprintln!(
                    "LEVEL SPLIT: early claims waited {waited:.6} s, the closing opened early in {:.6} s",
                    t.elapsed().as_secs_f64()
                );
                Ok((all, opened))
            });
        made.map_err(|e| eprintln!("LEVEL SPLIT: no early closing ({e})"))
            .ok()
    } else {
        None
    };
    // The peer's groups opened here: committed again from the tables this
    // process kept, each receipt held to the front's (a front that differs
    // drew other challenges: no group of it is kept).
    let mut open_theirs = || -> Result<OpenedGroups, String> {
        let committed = commit(take_theirs()?, config)?;
        for (g, block) in &committed {
            if !block.replica_receipt(Vec::new()).matches(&plan.groups[*g]) {
                return Err(format!(
                    "the peer's receipt for group {g} is not this host's commit of it"
                ));
            }
        }
        Ok(open(committed, None)?
            .into_iter()
            .map(|(g, p, _, c)| (g, p, c))
            .collect())
    };
    // The parts in group order into one proof (a closing level's closing
    // opening comes after, [`close`]).
    let assemble = |parts: OpenedGroups| -> Result<Assembled, String> {
        let placed = place_groups(
            n,
            parts.into_iter().map(|(g, p, c)| (g, (p, c))).collect(),
            Vec::new(),
            "opened parts",
        )?;
        let mut proof_tables = Vec::new();
        let mut ranges = Vec::with_capacity(n);
        let mut columns = Vec::with_capacity(n);
        let mut argues = Vec::with_capacity(n);
        let mut claims = Vec::with_capacity(n);
        for (g, (p, c)) in placed.into_iter().enumerate() {
            if p.local.is_some() || p.prepared.is_some() {
                return Err(format!(
                    "group {g}'s parts carry a local argue ({}) or a prepared opening ({})",
                    p.local.is_some(),
                    p.prepared.is_some()
                ));
            }
            // A batched argue carries no per-table proofs: each group's
            // range is what its parts hold.
            let start = proof_tables.len();
            proof_tables.extend(p.tables);
            ranges.push(start..proof_tables.len());
            columns.push(p.opening);
            argues.push(
                p.argue
                    .ok_or_else(|| format!("group {g} has no batched argue"))?,
            );
            claims.push(c);
        }
        let proof = WlfmProof {
            proof: MultiProof {
                roots: roots.clone(),
                tables: proof_tables,
                columns,
                preprocessed: None,
            },
            argues,
            prepared: Vec::new(),
            commit_ood: answers.clone(),
            public_words: public_words.to_vec(),
        };
        Ok((proof, claims, ranges))
    };
    // A closing level's closing stack opened from every group's claims, on
    // the post-roots transcript, as the one-process prove opens it.
    let close = |proof: &mut WlfmProof, claims: &[ColumnClaims]| -> Result<(), String> {
        if !closing {
            return Ok(());
        }
        if let Some((early_claims, opened)) = &early
            && early_claims.as_slice() == claims
        {
            proof.prepared = vec![opened.clone()];
            return Ok(());
        }
        let held: Vec<Option<ColumnClaims>> = claims.iter().cloned().map(Some).collect();
        let _card = super::device_permit::hold_labeled("multi_prove");
        proof.prepared = vec![prove_closing(
            artifacts, stacks, shapes, &held, &post, None,
        )?];
        Ok(())
    };
    // The proof to the observer, group by group, then a closing level's
    // closing opening, as the one-process prove calls it.
    let emit = |(proof, claims, ranges): &Assembled| -> Result<(), String> {
        for (g, range) in ranges.iter().enumerate() {
            on_group(multilinear_block::GroupOpened {
                group: g,
                roots: &proof.proof.roots,
                commit_ood: &proof.commit_ood,
                argue: Some(&proof.argues[g]),
                local: None,
                tables: &proof.proof.tables[range.clone()],
                opening: &proof.proof.columns[g],
                prepared: None,
                claim_points: &claims[g].0,
                claim_values: &claims[g].1,
            });
        }
        if closing {
            let [opened] = proof.prepared.as_slice() else {
                return Err("a closing level's proof has one closing opening".into());
            };
            on_group(closing_view(
                artifacts,
                &proof.proof,
                &proof.commit_ood,
                opened,
            ));
        }
        Ok(())
    };
    // A proof back into this process's own opened groups (a refused
    // assembly keeps them and opens only the peer's here).
    let own_of = |(proof, claims, ranges): Assembled| -> OpenedGroups {
        let WlfmProof {
            proof: MultiProof {
                tables, columns, ..
            },
            argues,
            ..
        } = proof;
        let mut tables = tables.into_iter();
        let mut out = Vec::new();
        for (g, ((opening, argue), c)) in columns.into_iter().zip(argues).zip(claims).enumerate() {
            let group: Vec<_> = tables.by_ref().take(ranges[g].len()).collect();
            if own.binary_search(&g).is_ok() {
                out.push((
                    g,
                    GroupParts {
                        tables: group,
                        argue: Some(argue),
                        local: None,
                        opening,
                        prepared: None,
                    },
                    c,
                ));
            }
        }
        out
    };
    // The peer's parts are placed only when they are exactly its groups,
    // each well formed; the assembled proof is then checked whole.
    let well_formed = |peer: &OpenedGroups| -> Result<(), String> {
        let groups: Vec<usize> = peer.iter().map(|(g, _, _)| *g).collect();
        if groups != theirs {
            return Err(format!("the peer sent groups {groups:?}, not {theirs:?}"));
        }
        if peer
            .iter()
            .any(|(_, p, _)| p.argue.is_none() || p.local.is_some() || p.prepared.is_some())
        {
            return Err("the peer's parts are not a split level's".into());
        }
        Ok(())
    };
    // Only parts from the peer need the check. It runs SPECULATIVELY: the
    // observer sees the assembled proof first and the check runs beside its
    // consumers (level 2's streamed execution); a refusal repairs the proof
    // here (the peer's groups opened from the tables kept) and reports
    // `restream`: the caller discards what it built from the refused pieces.
    let mut restream = false;
    let assembled = if peer_present {
        let peer = exchange
            .peer_parts(&seal)
            .and_then(|peer| well_formed(&peer).map(|()| peer));
        match peer {
            Ok(peer) => {
                let mut all = parts;
                all.extend(peer);
                // Placing is structural (the peer's groups were checked to be
                // exactly its own); the closing opening and the check are
                // where a wrong part shows.
                let (mut proof, claims, ranges) = assemble(all)?;
                let t = std::time::Instant::now();
                let closed = close(&mut proof, &claims);
                let close_secs = t.elapsed().as_secs_f64();
                let assembled = (proof, claims, ranges);
                let t = std::time::Instant::now();
                let mut emitted = false;
                let checked = closed.and_then(|()| {
                    emitted = true;
                    emit(&assembled)?;
                    check(&assembled.0)
                });
                eprintln!(
                    "LEVEL SPLIT: the assembled proof (closing {closing}) closed in {close_secs:.6} s, emitted and checked in {:.6} s: {}",
                    t.elapsed().as_secs_f64(),
                    if checked.is_ok() { "ok" } else { "refused" }
                );
                match checked {
                    Ok(()) => {
                        let phase_b = t_b.elapsed().as_secs_f64();
                        return Ok((
                            Some(assembled.0),
                            SplitStamps {
                                phase_a,
                                phase_b,
                                groups: stamps,
                                restream: false,
                            },
                        ));
                    }
                    Err(error) => {
                        eprintln!(
                            "LEVEL SPLIT: the peer's groups {theirs:?} are opened here ({error})"
                        );
                        // Emitted unless the closing itself failed.
                        restream = emitted;
                        let mut all = own_of(assembled);
                        all.extend(open_theirs()?);
                        let (mut proof, claims, ranges) = assemble(all)?;
                        close(&mut proof, &claims)?;
                        (proof, claims, ranges)
                    }
                }
            }
            Err(error) => {
                eprintln!("LEVEL SPLIT: the peer's groups {theirs:?} are opened here ({error})");
                let mut all = parts;
                all.extend(open_theirs()?);
                let (mut proof, claims, ranges) = assemble(all)?;
                close(&mut proof, &claims)?;
                (proof, claims, ranges)
            }
        }
    } else {
        let (mut proof, claims, ranges) = assemble(parts)?;
        close(&mut proof, &claims)?;
        (proof, claims, ranges)
    };
    let phase_b = t_b.elapsed().as_secs_f64();
    // A proof made here alone: emitted now, unless the observer already saw
    // a refused one (the caller restreams from the proof returned).
    if !restream {
        emit(&assembled)?;
    }
    Ok((
        Some(assembled.0),
        SplitStamps {
            phase_a,
            phase_b,
            groups: stamps,
            restream,
        },
    ))
}

/// Phase B's overlap for a prove over `stacks`: each group's openings beside
/// the next group's argue, unless a prepared stack is retired. A retired
/// stack is revived inside its group's openings, and the ledger plans an
/// opening beside an argue without it: at a real median's first group the
/// argue and the opening held 23.9 of 25.09 GiB and the revive's encode was
/// refused. Alone, a group's openings have the argue's room too. The same
/// proof either way (the overlap moves no byte).
fn phase_b_overlap(build: &WlfmBuild, stacks: &[WlfmPrepared]) -> multilinear_block::PhaseBOverlap {
    if build.serial_phase_b || any_retired(stacks) {
        multilinear_block::PhaseBOverlap::Off
    } else {
        multilinear_block::PhaseBOverlap::On
    }
}

/// Whether the next group's columns go up beside a group's commit and its
/// argue in a prove over `stacks`: not when a prepared stack is retired. Such
/// a level's stacks did not fit beside its commits, and its widest group has
/// no room to share: on a real large block a one-table group of 6.25 GiB of
/// columns was refused an encode in its commit (the previous group's columns
/// still held for their packing and the next group's beside it) and a GKR
/// tree in its argue (0.63 GiB short, the next group's 2.76 GiB uploading
/// beside it), each then done on the host (19.6 s and 11.4 s). Each group's
/// upload is then paid at its own turn. The same proof either way.
fn uploads_beside(stacks: &[WlfmPrepared]) -> bool {
    !any_retired(stacks)
}

fn any_retired(stacks: &[WlfmPrepared]) -> bool {
    stacks
        .iter()
        .any(|p| matches!(p.hold, PreparedHold::Retired(_)))
}

/// What one W-LFM prove spent, by phase and by group: the host's table
/// preparation, phase A (every group committed) and phase B (argued and
/// opened), each group's stamps, and the card ledger's budget and its promise
/// when the prove took the card.
#[derive(Clone, Debug, Default)]
pub struct WlfmStamps {
    pub prep: f64,
    pub prep_parallel: bool,
    /// `prep` by part: taking the traces apart, the AIR set and its shapes, the
    /// trace pairs, the prefix check, the layouts, the committed tables.
    /// The last three are summed across tables when prepared in parallel.
    pub prep_parts: [f64; 6],
    /// Under [`narrow_chips`], the chips packed narrow before the prove takes
    /// them: seconds, tables, cells, packed bytes. Left out of serial `prep`
    /// and included in parallel `prep` wall time, where packs can overlap.
    pub narrow_pack: f64,
    pub narrow_tables: usize,
    pub narrow_cells: usize,
    pub narrow_bytes: usize,
    /// Under [`chip_records`], the chip tables held as their records: tables,
    /// cells, the records' bytes (prefix and values), and the seconds the
    /// prove packed prefixes its build did not hold (left out of `prep`).
    pub records_tables: usize,
    pub records_cells: usize,
    pub records_bytes: usize,
    pub records_prefix_pack: f64,
    pub host_tables: usize,
    /// Bytes of fully materialized tables, wide or packed, counted once.
    pub host_bytes: usize,
    pub phase_a: f64,
    pub phase_b: f64,
    pub groups: Vec<multilinear_block::GroupStamps>,
    pub card_budget: u64,
    pub card_reserved_at_start: u64,
}

thread_local! {
    static LAST_WLFM_STAMPS: std::cell::RefCell<Option<WlfmStamps>> =
        const { std::cell::RefCell::new(None) };
}

/// Take the most recent W-LFM prove's stamps ON THIS THREAD, clearing them;
/// `None` when nothing proved here since the last take.
pub fn take_wlfm_stamps() -> Option<WlfmStamps> {
    LAST_WLFM_STAMPS.with(|c| c.borrow_mut().take())
}

fn prove_traces_under(
    build: &WlfmBuild,
    stacks: &[WlfmPrepared],
    filled: LfmFilled,
    check_prefix: bool,
    proving: WlfmProving,
    on_group: WlfmObserver<'_>,
    split: Option<&mut dyn GroupExchange>,
) -> Result<Option<(WlfmProof, bool)>, String> {
    let artifacts = &build.artifacts;
    // PoC (G2): a closing level's one stack is opened after the last group,
    // so the group pipeline runs as with no prepared stack at all.
    let closing = artifacts.prep == WlfmPrep::Closing;
    let joint = artifacts.prep == WlfmPrep::ClosingHost;
    let pipeline: &[WlfmPrepared] = if closing || joint { &[] } else { stacks };
    let mut filled = filled;
    let t_prep = std::time::Instant::now();
    let mut parts = [0f64; 6];
    let mut b3l = filled.take_b3l();
    let chips = filled.take_chips();
    let (mut traces, public_words, hasher, execute_secs, fill_secs, exec_split) =
        filled.into_parts();
    parts[0] = t_prep.elapsed().as_secs_f64();
    if hasher != artifacts.hasher {
        return Err(format!(
            "the traces were filled for {hasher:?} and the artifacts built for {:?}",
            artifacts.hasher
        ));
    }
    let t = std::time::Instant::now();
    let airs = artifacts.airs();
    let shapes = artifacts.shapes(&airs);
    parts[1] = t.elapsed().as_secs_f64();
    let t = std::time::Instant::now();
    // A chip table held as records carries its prefix: the build's, or
    // packed here from the stacks when the build holds none.
    let mut prefix_pack = 0f64;
    let mut prefix = |table: usize| -> Result<std::sync::Arc<NarrowPrefix>, String> {
        if let Some(Some(p)) = build.chip_prefixes.get(table) {
            return Ok(std::sync::Arc::clone(p));
        }
        let t = std::time::Instant::now();
        let packed = table_prefix(artifacts, stacks, table)
            .and_then(|columns| super::chip_records::pack_prefix(&columns))
            .ok_or_else(|| format!("table {table}: no prefix to hold its records"))?;
        prefix_pack += t.elapsed().as_secs_f64();
        Ok(std::sync::Arc::new(packed))
    };
    let pairs = airs.air_trace_pairs(&mut traces, b3l.as_mut(), chips.as_ref(), &mut prefix)?;
    drop(chips);
    parts[2] = t.elapsed().as_secs_f64() - prefix_pack;
    if pairs.len() != shapes.len() {
        return Err(format!(
            "{} traces for {} tables",
            pairs.len(),
            shapes.len()
        ));
    }
    // Where each table's prefix sits among the prover's stacks' columns.
    let mut prefix_of: Vec<Option<(usize, usize, usize)>> = vec![None; shapes.len()];
    for (s, stack) in stacks.iter().enumerate() {
        let mut at = 0usize;
        for &(table, n) in &stack.tables {
            prefix_of[table] = Some((s, at, n));
            at += n;
        }
    }
    // Sample the caller's setting before Rayon can move a table to another
    // thread. Tests can override narrow packing on the caller's thread.
    let pack_chips_narrow = narrow_chips();
    let prepare_table = |(t, ((air, table), &(width, num_vars)))| {
        let t: usize = t;
        let name = stark::traits::AIR::name(air);
        let (cols, rows) = TableIn::shape(&table);
        if cols != width || rows != 1usize << num_vars {
            return Err(format!(
                "{name}: the trace is {cols} columns of {rows} rows, the program's {width} of \
                 2^{num_vars}"
            ));
        }
        // A table held as its records writes its prefix from them (a lean
        // round chunk's MU, TAG, RND, from each record's tag and the row): the
        // check would fill it on the host, which the records exist to avoid.
        // The verifier binds it (the prepared opening, or under the digested
        // binding its host comparison at the table's point), and under the
        // digested binding the levels' prover checks the proof's claimed
        // values against its own columns after the prove
        // ([`check_claims_against_columns`]). (The host-against-card fill test
        // and the proofs' byte equality check the fill.)
        let t_check = std::time::Instant::now();
        if check_prefix
            && !table.is_records()
            && let Some((s, at, n)) = prefix_of[t]
        {
            let pinned: Vec<&[FieldElement<F>]> = stacks[s].columns[at..at + n]
                .iter()
                .map(|col| col.evals())
                .collect();
            if !table.prefix_is(&pinned) {
                return Err(format!(
                    "{name}: a preprocessed column is not the program's"
                ));
            }
        }
        if check_prefix && artifacts.prep.is_evaluated() && !table.is_records() {
            let pinned: Vec<&[FieldElement<F>]> = artifacts.evaluated[t]
                .iter()
                .map(|col| col.evals())
                .collect();
            if !table.prefix_is(&pinned) {
                return Err(format!(
                    "{name}: a preprocessed column is not the program's"
                ));
            }
        }
        let check_secs = t_check.elapsed().as_secs_f64();
        let t_layout = std::time::Instant::now();
        let layout = match &build.prove_layouts {
            Some(layouts) => layouts[t].clone(),
            None => layout_of(air, width, num_vars).map_err(|e| format!("{e:?}"))?,
        };
        let layout_secs = t_layout.elapsed().as_secs_f64();
        let t_table = std::time::Instant::now();
        // The chips packed narrow: seconds, tables, cells, packed bytes.
        let mut narrow = (0f64, 0usize, 0usize, 0usize);
        // The chips held as records: tables, cells, records bytes.
        let mut pack_narrow = |cells: &[FieldElement<F>], width: usize, rows: usize| {
            let t = std::time::Instant::now();
            let packed = pack_rows_narrow(cells, width, rows);
            narrow.0 += t.elapsed().as_secs_f64();
            if let Ok(p) = &packed {
                narrow.1 += 1;
                narrow.2 += p.rows() * p.cols();
                narrow.3 += p.data().len();
            }
            packed.map_err(|e| format!("{name}: {e}"))
        };
        // Only the chips' records count as records held ([`chip_records`]);
        // another table held as records (level 1's lean tables) counts in
        // neither stamp.
        let chip_records = matches!(table, TableIn::Records(_));
        let committed = match table {
            TableIn::Wide(trace) if pack_chips_narrow => CommittedTable::from_narrow(
                layout,
                pack_narrow(
                    trace.main_table.row_major_data(),
                    trace.main_table.width,
                    trace.main_table.height,
                )?,
            ),
            TableIn::Rows { cells, width, rows } => {
                CommittedTable::from_narrow(layout, pack_narrow(cells, width, rows)?)
            }
            // The row-major traces transposed by tiles (`columns_blocked`):
            // each row's cache lines read once, not once a column.
            TableIn::Wide(trace) => {
                let mut columns = trace.main_table.columns_blocked();
                CommittedTable::from_layout(layout, |col| {
                    core::mem::take(&mut columns[col as usize])
                })
            }
            TableIn::Columns(mut columns) => CommittedTable::from_layout(layout, |col| {
                core::mem::take(&mut columns[col as usize])
            }),
            TableIn::Records(records) => CommittedTable::from_records(layout, records),
            TableIn::Held(held) => match held.take() {
                super::b3l_tables::HeldTable::Wide(trace) => {
                    let mut columns = trace.main_table.columns_blocked();
                    CommittedTable::from_layout(layout, |col| {
                        core::mem::take(&mut columns[col as usize])
                    })
                }
                super::b3l_tables::HeldTable::Narrow(packed) => {
                    CommittedTable::from_narrow(layout, packed)
                }
                super::b3l_tables::HeldTable::Records(records) => {
                    CommittedTable::from_records(layout, records)
                }
            },
        };
        let committed = committed.map_err(|e| format!("{name}: {e:?}"))?;
        let held = match committed.records() {
            Some(records) => (chip_records.then(|| (rows * cols, records.bytes())), None),
            None => (
                None,
                Some(
                    committed
                        .compact_bytes()
                        .unwrap_or(rows * cols * size_of::<FieldElement<F>>()),
                ),
            ),
        };
        Ok((
            committed,
            [check_secs, layout_secs, t_table.elapsed().as_secs_f64()],
            narrow,
            held,
        ))
    };
    let prep_parallel = build.prove_layouts.is_some();
    let prepared = if prep_parallel {
        use rayon::prelude::*;
        pairs
            .into_par_iter()
            .zip(&shapes)
            .enumerate()
            .map(prepare_table)
            .collect::<Vec<_>>()
            .into_iter()
            .collect::<Result<Vec<_>, _>>()?
    } else {
        pairs
            .into_iter()
            .zip(&shapes)
            .enumerate()
            .map(prepare_table)
            .collect::<Result<Vec<_>, _>>()?
    };
    let mut tables = Vec::with_capacity(prepared.len());
    let mut narrow = (0f64, 0usize, 0usize, 0usize);
    let mut records_held = (0usize, 0usize, 0usize);
    let mut host = (0usize, 0usize);
    for (table, table_parts, packed, (records, host_bytes)) in prepared {
        tables.push(table);
        for (part, secs) in parts[3..].iter_mut().zip(table_parts) {
            *part += secs;
        }
        narrow.0 += packed.0;
        narrow.1 += packed.1;
        narrow.2 += packed.2;
        narrow.3 += packed.3;
        if let Some((cells, bytes)) = records {
            records_held.0 += 1;
            records_held.1 += cells;
            records_held.2 += bytes;
        }
        if let Some(bytes) = host_bytes {
            host.0 += 1;
            host.1 += bytes;
        }
    }
    // A closing level: each table's instruction prefix is in no group's
    // stack ([`stacked_shapes`], the verifier's rule too); the closing stack
    // holds it once. Nowhere else does a table leave a column out.
    let outside = artifacts.outside();
    if !outside.is_empty() {
        if outside.len() != tables.len() {
            return Err(format!(
                "{} tables and {} closing prefixes",
                tables.len(),
                outside.len()
            ));
        }
        tables = tables
            .into_iter()
            .zip(&outside)
            .enumerate()
            .map(|(t, (table, &count))| {
                table
                    .with_outside_prefix(count)
                    .map_err(|e| format!("table {t}: {e:?}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
    }
    parts[5] -= narrow.0;
    let prep_secs =
        t_prep.elapsed().as_secs_f64() - prefix_pack - if prep_parallel { 0.0 } else { narrow.0 };
    if let Some(exchange) = split {
        if joint {
            return Err("a terminal joint opening runs on its local prover".into());
        }
        let mut transcript = multilinear::whir_hash::whir_sponge();
        absorb_wlfm_statement_for(&mut transcript, &artifacts.program_id, &public_words);
        let mut statement: Vec<Vec<u8>> =
            statement_head_for(&artifacts.program_id, public_words.len()).into();
        statement.extend(public_words.iter().map(|(_, w)| word_bytes(w).to_vec()));
        let check = |proof: &WlfmProof| {
            #[cfg(test)]
            if SPLIT_CHECK_SKIPPED_FOR_TEST.with(std::cell::Cell::get) {
                return Ok(());
            }
            verify_wlfm(artifacts, proof, &proof.public_words)
        };
        let (proved, split) = prove_split(
            tables,
            SplitLevel {
                artifacts,
                stacks,
                shapes: &shapes,
                statement,
                transcript: &transcript,
                public_words: &public_words,
                overlap: phase_b_overlap(build, &[]),
            },
            exchange,
            &check,
            on_group,
        )?;
        eprintln!(
            "LEVEL SPLIT PROVE prep {:?} groups {} phase_a {:.3} phase_b {:.3} assembled {} restream {}",
            artifacts.prep,
            artifacts.sizes.len(),
            split.phase_a,
            split.phase_b,
            proved.is_some(),
            split.restream
        );
        LAST_WLFM_STAMPS.with(|c| {
            *c.borrow_mut() = Some(WlfmStamps {
                prep: prep_secs,
                prep_parallel,
                prep_parts: parts,
                narrow_pack: narrow.0,
                narrow_tables: narrow.1,
                narrow_cells: narrow.2,
                narrow_bytes: narrow.3,
                records_tables: records_held.0,
                records_cells: records_held.1,
                records_bytes: records_held.2,
                records_prefix_pack: prefix_pack,
                host_tables: host.0,
                host_bytes: host.1,
                phase_a: split.phase_a,
                phase_b: split.phase_b,
                groups: split.groups,
                card_budget: 0,
                card_reserved_at_start: 0,
            })
        });
        return Ok(proved.map(|proof| (proof, split.restream)));
    }
    let waited_before = super::device_permit::waited_secs();
    let t_held = std::time::Instant::now();
    // ⛔ THE CARD, for the prove's device phases: the permit the STARK prover
    // holds around `multi_prove`. Taken after the host prep above.
    let _card = super::device_permit::hold_labeled("multi_prove");
    let card_budget = multilinear::gpu::reserve_budget();
    let card_reserved_at_start = multilinear::gpu::ledger_reserved();
    let t_a = std::time::Instant::now();
    let config = &artifacts.config;
    let mut transcript = multilinear::whir_hash::whir_sponge();
    // Closing chain piece 3 (test only): a FORGED statement, the claimed word `k` one more than
    // the cell the trace published, absorbed and claimed as if honest (a prover lying about its
    // words; only the bus closure against the words' public balance refuses it).
    #[cfg(test)]
    let public_words = {
        let mut words = public_words;
        if let Some(k) = FORGE_PUBLIC_WORD_FOR_TEST.with(std::cell::Cell::get) {
            words[k].1[0] += FieldElement::<GoldilocksField>::one();
        }
        words
    };
    absorb_wlfm_statement_for(&mut transcript, &artifacts.program_id, &public_words);
    let indexed = multilinear::gpu::indexed_cards()?;
    let _leases = indexed
        .as_deref()
        .map(multilinear::gpu::indexed_recursion_leases);
    let (lanes, shared_cards) = match (indexed.is_some(), proving) {
        (true, _) | (_, WlfmProving::Held) => (None, false),
        (false, WlfmProving::Streamed) => {
            use stark::multilinear_block::{LanePolicy, TwoCardKnob};
            let mut lanes = super::levels::phase_a_lanes()?;
            // The level's price assignment is the lanes' default plan; a
            // test's own fixed plan wins.
            let cards = build.commit_cards.as_ref().filter(|_| {
                lanes.policy == LanePolicy::NextFree
                    && lanes.knob == Some(TwoCardKnob::Levels)
                    && multilinear::gpu::two_card_levels_on()
                    && multilinear::gpu::two_card_split_ready()
            });
            if let Some(cards) = cards {
                lanes.policy = LanePolicy::Fixed(cards.clone());
            }
            (Some(lanes), cards.is_some())
        }
    };
    let (tree_drop, commit_narrow, upload_ahead) = match proving {
        WlfmProving::Held => (
            multilinear::whir_commit::TreeDrop::uniform(0),
            Narrowing::Wide,
            false,
        ),
        WlfmProving::Streamed => {
            let options = crate::block_whir::BlockOptions::production();
            (
                crate::block_whir::tree_drop_for_chain(config),
                options.narrow,
                options.upload_ahead && uploads_beside(pipeline),
            )
        }
    };
    let mut owners = None;
    let block = if joint {
        let [stack] = stacks else {
            return Err("a terminal joint opening needs a fixed stack".into());
        };
        let [fixed] = stack.roots.as_slice() else {
            return Err("a terminal joint opening needs one fixed root".into());
        };
        if artifacts.sizes.len() != 1 {
            return Err("a terminal joint opening needs one carried group".into());
        }
        let commit = || {
            BlockCommitted::commit_joint_terminal::<WlfmTranscript>(
                tables,
                fixed,
                config,
                tree_drop,
                commit_narrow,
            )
        };
        if let Some(cards) = &indexed {
            let card = stack
                .card
                .filter(|card| cards.contains(card))
                .unwrap_or(cards[0]);
            owners = Some(vec![card]);
            multilinear::gpu::in_indexed_card(card, commit)
        } else {
            commit()
        }
    } else if let Some(cards) = &indexed {
        let assignment = indexed_level_assignment(artifacts, pipeline, cards)?;
        owners = Some(
            assignment
                .iter()
                .map(|&lane| cards[lane])
                .collect::<Vec<_>>(),
        );
        BlockCommitted::commit_level_indexed::<multilinear::whir_hash::WhirSponge>(
            tables,
            &artifacts.sizes,
            config,
            tree_drop,
            commit_narrow,
            cards,
            &assignment[..artifacts.sizes.len()],
        )
    } else if let Some(lanes) = &lanes {
        // Legacy levels use the same phase-A lanes as their prepared stacks
        // when the levels split is on and the second card is ready.
        BlockCommitted::commit_on_lanes::<multilinear::whir_hash::WhirSponge>(
            tables,
            &artifacts.sizes,
            config,
            tree_drop,
            commit_narrow,
            upload_ahead,
            lanes,
        )
        .map(|b| b.with_phase_b_commit_cards(shared_cards))
    } else {
        BlockCommitted::commit::<multilinear::whir_hash::WhirSponge>(
            tables,
            &artifacts.sizes,
            config,
            tree_drop,
            commit_narrow,
            upload_ahead,
        )
    }
    .map_err(|e| format!("{e:?}"))?;
    let mut block = block;
    if matches!(proving, WlfmProving::Streamed) {
        if indexed.is_some() {
            block = block
                .with_phase_b_overlap(phase_b_overlap(build, pipeline))
                .with_phase_b_upload_beside(uploads_beside(pipeline));
        }
        block = block
            .with_phase_b_overlap_planned(overlap_planned())
            .with_prepared_upload_once(upload_once())
            .with_overlap_priced_resident(overlap_resident())
            .with_prepared_store_narrow(narrow_store())
            .with_overlap_next_columns_priced(overlap_next_columns())
            .with_overlap_faults(overlap_faults_for_test());
        if levels_split_on_host_for_test() && indexed.is_none() {
            block = block.with_two_card_levels(vec![false; artifacts.sizes.len()]);
            block.set_two_card_split(Some(vec![false; artifacts.sizes.len()]), true);
        } else if indexed.is_none() && multilinear::gpu::two_card_levels_on() {
            block = block.with_two_card_levels(vec![false; artifacts.sizes.len()]);
        }
    }
    if indexed.is_some() {
        block = block.with_two_card_levels(vec![false; artifacts.sizes.len()]);
    }
    let phase_a = t_a.elapsed().as_secs_f64();
    let t_b = std::time::Instant::now();
    let block = if lanes.is_some() {
        block
            .with_phase_b_overlap(phase_b_overlap(build, pipeline))
            .with_phase_b_upload_beside(uploads_beside(pipeline))
    } else {
        block
    };
    let open_stacks = if joint { stacks } else { pipeline };
    let borrowed: Vec<Vec<&multilinear::mle::Mle<F>>> = open_stacks
        .iter()
        .map(|p| multilinear::stacking::borrow(&p.columns))
        .collect();
    let openings: Vec<BlockPrepared<'_, F>> = open_stacks
        .iter()
        .zip(&borrowed)
        .map(|(p, columns)| {
            let commitment = p.commitment();
            let group = if joint { 0 } else { p.group };
            let card = owners
                .as_ref()
                .map_or_else(|| p.card.unwrap_or(0), |cards| cards[group]);
            BlockPrepared {
                joint_prefix: joint,
                group,
                tables: p.tables.clone(),
                commitment,
                columns,
                packed: p.packed.as_ref(),
                card,
            }
        })
        .collect();
    let order: Vec<usize> = (0..artifacts.sizes.len()).collect();
    // A closing level keeps each group's per-column claims as it is opened.
    let claims_of: std::sync::Mutex<Vec<Option<ColumnClaims>>> =
        std::sync::Mutex::new(vec![None; artifacts.sizes.len()]);
    let observe = |opened: multilinear_block::GroupOpened<'_, F, E>| {
        if closing {
            let mut held = claims_of.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(slot) = held.get_mut(opened.group) {
                *slot = Some((opened.claim_points.to_vec(), opened.claim_values.to_vec()));
            }
        }
        on_group(opened)
    };
    let on_group: WlfmObserver<'_> = &observe;
    let (proof, argues, prepared, group_stamps, commit_ood, _) = match proving {
        WlfmProving::Held => multilinear_block::block_prove_on_forks_observed::<
            F,
            E,
            multilinear::whir_hash::WhirSponge,
        >(
            block,
            config,
            &mut transcript,
            &openings,
            &[],
            &|g| g,
            &multilinear_block::ArgueDeviation::default(),
            on_group,
        ),
        WlfmProving::Streamed => {
            multilinear_block::block_prove_in_order::<F, E, multilinear::whir_hash::WhirSponge>(
                block,
                config,
                &mut transcript,
                &openings,
                &[],
                &|g| g,
                &multilinear_block::ArgueDeviation::default(),
                on_group,
                &order,
                None,
            )
        }
    }
    .map_err(|e| format!("{e:?}"))?;
    let prepared = if closing {
        let claims = std::mem::take(&mut *claims_of.lock().unwrap_or_else(|e| e.into_inner()));
        let card = owners
            .as_ref()
            .and_then(|cards| cards.get(artifacts.sizes.len()).copied());
        let opened = prove_closing(artifacts, stacks, &shapes, &claims, &transcript, card)?;
        // The closing opening reaches a streamed parent as one more piece.
        on_group(closing_view(artifacts, &proof, &commit_ood, &opened));
        vec![opened]
    } else {
        prepared
    };
    let phase_b = t_b.elapsed().as_secs_f64();
    // PoC (G2): each group's phase-B seconds, to split a level's cost.
    for (g, st) in group_stamps.iter().enumerate() {
        eprintln!(
            "G2 GROUP prep {:?} groups {} g {g}: tables {} polys {} cells {} stacked {} argue {:.3} encode {:.3} open {:.3} revive {:.3} b {:.3}..{:.3}",
            artifacts.prep,
            artifacts.sizes.len(),
            st.tables,
            st.polys,
            st.cells,
            st.stacked_cells,
            st.argue,
            st.encode,
            st.open,
            st.prepared_revive,
            st.start_b,
            st.end_b,
        );
    }
    eprintln!(
        "G2 PROVE prep {:?} groups {} phase_a {phase_a:.3} phase_b {phase_b:.3}",
        artifacts.prep,
        artifacts.sizes.len()
    );
    LAST_WLFM_STAMPS.with(|c| {
        *c.borrow_mut() = Some(WlfmStamps {
            prep: prep_secs,
            prep_parallel,
            prep_parts: parts,
            narrow_pack: narrow.0,
            narrow_tables: narrow.1,
            narrow_cells: narrow.2,
            narrow_bytes: narrow.3,
            records_tables: records_held.0,
            records_cells: records_held.1,
            records_bytes: records_held.2,
            records_prefix_pack: prefix_pack,
            host_tables: host.0,
            host_bytes: host.1,
            phase_a,
            phase_b,
            groups: group_stamps,
            card_budget,
            card_reserved_at_start,
        })
    });
    let permit_wait = (super::device_permit::waited_secs() - waited_before).max(0.0);
    let held = (t_held.elapsed().as_secs_f64() - permit_wait).max(0.0);
    super::proof::record_prove_split(super::proof::ProveSplit {
        execute: execute_secs,
        fill: fill_secs + prep_secs,
        multi_prove: held,
        permit_wait,
        exec: exec_split,
    });
    Ok(Some((
        WlfmProof {
            proof,
            argues,
            prepared,
            commit_ood,
            public_words,
        },
        false,
    )))
}

/// One group's per-column claims as its argue settled them: each committed
/// column's point and value, in the group's column order.
pub(crate) type ColumnClaims = (Vec<Vec<FieldElement<E>>>, Vec<FieldElement<E>>);

/// The prover's half of [`WlfmPrep::Closing`]: the one closing stack opened
/// at every table's reduced point on the closing fork of `post` (the
/// transcript after the roots block), every claim absorbed first
/// ([`closing_absorb`]). A retired stack is revived here, once, when no group
/// is on the card.
fn prove_closing(
    artifacts: &WlfmArtifacts,
    stacks: &[WlfmPrepared],
    shapes: &[(usize, usize)],
    claims: &[Option<ColumnClaims>],
    post: &WlfmTranscript,
    card: Option<usize>,
) -> Result<multilinear::stacked_eval::StackedProof<F, E>, String> {
    let [stack] = stacks else {
        return Err(format!(
            "a closing level has one prepared stack, not {}",
            stacks.len()
        ));
    };
    let open = || prove_closing_stack(artifacts, stack, shapes, claims, post);
    // On the split path the prepared commitment already carries its card.
    let card = card.or_else(|| stack.card.filter(|_| multilinear::gpu::has_indexed_cards()));
    match card {
        Some(card) => multilinear::gpu::in_indexed_card(card, open),
        None => open(),
    }
}

fn prove_closing_stack(
    artifacts: &WlfmArtifacts,
    stack: &WlfmPrepared,
    shapes: &[(usize, usize)],
    claims: &[Option<ColumnClaims>],
    post: &WlfmTranscript,
) -> Result<multilinear::stacked_eval::StackedProof<F, E>, String> {
    let t = std::time::Instant::now();
    let mut per_table: Vec<Option<(&[FieldElement<E>], &[FieldElement<E>])>> =
        vec![None; artifacts.counts.len()];
    for (g, group) in artifacts.groups().iter().enumerate() {
        let (points, values) = claims
            .get(g)
            .and_then(Option::as_ref)
            .ok_or_else(|| format!("group {g} was never opened"))?;
        if points.len() != values.len() {
            return Err(format!(
                "group {g}: {} points for {} values",
                points.len(),
                values.len()
            ));
        }
        let mut first = 0usize;
        for &table in group {
            let width = shapes[table].0;
            if width == 0 || first + width > values.len() {
                return Err(format!(
                    "group {g}: table {table}'s {width} columns past the claims"
                ));
            }
            per_table[table] = Some((points[first].as_slice(), &values[first..first + width]));
            first += width;
        }
        if first != values.len() {
            return Err(format!(
                "group {g}: its tables' {first} columns for {} claims",
                values.len()
            ));
        }
    }
    let tables = closing_claims(artifacts, |t| per_table.get(t).copied().flatten())?;
    let absorbed = t.elapsed().as_secs_f64();
    let mut fork = closing_absorb(post, artifacts.sizes.len(), &tables);
    let (points, values) = closing_columns(&tables);
    let columns = multilinear::stacking::borrow(&stack.columns);
    let config = &artifacts.config;
    let t_revive = std::time::Instant::now();
    // A retired stack's columns go up once, narrow (its packed bytes when the
    // commit kept them), for its revive and its opening both.
    let store = match &stack.hold {
        PreparedHold::Retired(_) if closing_store() > 0 => match &stack.packed {
            Some(p) if p.fits(&columns) => multilinear::gpu::upload_packed_store(p),
            _ => multilinear::gpu::upload_store_columns_narrow(&columns),
        }
        .map(|(store, _)| store),
        PreparedHold::Held(_) if closing_store() > 1 => match &stack.packed {
            Some(p) if p.fits(&columns) => multilinear::gpu::upload_packed_store(p),
            _ => multilinear::gpu::upload_store_columns_narrow(&columns),
        }
        .map(|(store, _)| store),
        _ => None,
    };
    let stored = store.is_some();
    let revived;
    let commitment = match &stack.hold {
        PreparedHold::Held(c) => c,
        PreparedHold::Retired(r) => {
            revived = r
                .as_ref()
                .clone()
                .revive(
                    &columns,
                    store
                        .as_ref()
                        .map(|s| (s, multilinear::stacked_eval::ColumnsAt::From(0))),
                    config,
                )
                .map_err(|e| format!("the closing stack's revive: {e:?}"))?;
            &revived
        }
    };
    let revive = t_revive.elapsed().as_secs_f64();
    let t_open = std::time::Instant::now();
    let proof = multilinear::stacked_eval::prove::<F, E, WlfmTranscript, _>(
        commitment,
        &columns,
        store.as_ref().map(|s| (s, 0)),
        &multilinear::stacked_eval::Claimed::PerColumn(&points),
        &values,
        config,
        &mut fork,
    )
    .map_err(|e| format!("the closing opening: {e:?}"))?;
    eprintln!(
        "G2 CLOSING: tables {} columns {} polys {} held {} store {stored} claims {:.3} revive {:.3} open {:.3} total {:.3}",
        tables.len(),
        columns.len(),
        stack.layout().num_polys(),
        matches!(stack.hold, PreparedHold::Held(_)),
        absorbed,
        revive,
        t_open.elapsed().as_secs_f64(),
        t.elapsed().as_secs_f64(),
    );
    Ok(proof)
}

/// PoC (G2): whether a retired closing stack goes up once as a narrow store
/// for its revive and opening (`ZF_POC_CLOSING_STORE=0` keeps the host's
/// columns, the first G2 run's form).
/// `ZF_POC_CLOSING_STORE=all` puts a held stack's columns up as a store for
/// its opening too.
fn closing_store() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("ZF_POC_CLOSING_STORE").as_deref() {
        Ok("0") => 0,
        Ok("all") => 2,
        _ => 1,
    })
}

/// The closing opening as one more observed piece ([`WlfmPrep::Closing`]):
/// group index = the group count, its opening the closing one.
fn closing_view<'a>(
    artifacts: &WlfmArtifacts,
    proof: &'a MultiProof<F, E>,
    commit_ood: &'a [FieldElement<E>],
    opened: &'a multilinear::stacked_eval::StackedProof<F, E>,
) -> multilinear_block::GroupOpened<'a, F, E> {
    multilinear_block::GroupOpened {
        group: artifacts.sizes.len(),
        roots: &proof.roots,
        commit_ood,
        argue: None,
        local: None,
        tables: &[],
        opening: opened,
        prepared: Some(opened),
        claim_points: &[],
        claim_values: &[],
    }
}

/// `program` executed over `arenas` and its traces filled for `hasher` with
/// every chip in its own table, the chips held
/// as their records under [`chip_records`].
pub(crate) fn execute_and_fill(
    program: &LfmProgram,
    arenas: &[Vec<LfmWord>],
    hasher: HasherKind,
) -> Result<LfmFilled, String> {
    let t = std::time::Instant::now();
    let execution = super::executor::execute(program, arenas)
        .map_err(|e| format!("the program does not execute: {e:?}"))?;
    Ok(super::proof::lfm_fill_executed_holding(
        program,
        execution,
        hasher,
        t.elapsed().as_secs_f64(),
        chip_records(),
    ))
}

/// ★ Executes `program` over `arenas`, fills its traces and proves them.
#[cfg(test)]
pub(crate) fn prove_wlfm(
    program: &LfmProgram,
    build: &WlfmBuild,
    arenas: &[Vec<LfmWord>],
) -> Result<WlfmProof, String> {
    let filled = execute_and_fill(program, arenas, build.artifacts.hasher)?;
    prove_wlfm_filled(build, filled)
}

/// The tables' shapes, and the groups' stacked layouts and domains.
type VerifierFrame = (Vec<(usize, usize)>, Vec<StackedLayout>, Vec<Domain<F>>);

/// Each table's statement at its AIR's preprocessed count, the stacks' checks'
/// inputs, and the groups' layouts and domains: what the verifier derives from
/// the artifacts. Refuses artifacts that do not describe their own program's
/// AIRs and format.
fn verifier_frame(artifacts: &WlfmArtifacts, airs: &WlfmAirs) -> Result<VerifierFrame, String> {
    verifier_frame_as(artifacts, airs, true)
}

/// [`verifier_frame`], with the binding's own rule (the stacks' coverage, or
/// the evaluated columns' counts) checked only when `columns`: a shape-only
/// copy of a digested level's artifacts ([`WlfmArtifacts::without_columns`])
/// has no columns to count, and its reader ([`wlfm_reduced_claims`]) checks
/// none.
fn verifier_frame_as(
    artifacts: &WlfmArtifacts,
    airs: &WlfmAirs,
    columns: bool,
) -> Result<VerifierFrame, String> {
    let refs = airs.air_refs();
    if refs.len() != artifacts.table_num_vars.len() || refs.len() != artifacts.counts.len() {
        return Err(format!(
            "the AIR set has {} tables and the artifacts state {} heights",
            refs.len(),
            artifacts.table_num_vars.len()
        ));
    }
    for (air, &count) in refs.iter().zip(&artifacts.counts) {
        if air.num_precomputed_columns() != count {
            return Err(format!(
                "{}: the artifacts count {count} preprocessed columns and the AIR {}",
                air.name(),
                air.num_precomputed_columns()
            ));
        }
    }
    let shapes = artifacts.shapes(airs);
    let mut config = wlfm_config_levers(
        artifacts.rate,
        &artifacts.levers(),
        artifacts.rounds,
        &shapes,
    )?;
    // The one word of the config that is no lever's: the caller's stamp on a last level
    // ([`WlfmArtifacts::with_frontier`]).
    if artifacts.prep.may_send_frontiers() {
        config.format.paths = artifacts.config.format.paths;
    }
    if config != artifacts.config {
        return Err("the artifacts' config is not their rate's over their shapes".into());
    }
    // The cut and the groups' layouts over what each group stacks; the
    // config above and the frame's returned shapes are the full ones.
    let sizes = group_sizes(
        artifacts.prep,
        &shapes,
        &artifacts.counts,
        artifacts.config.format.stack,
    )?;
    if sizes != artifacts.sizes {
        return Err("the artifacts' groups are not their shapes'".into());
    }
    let plan: Vec<(usize, &[(usize, usize)])> = artifacts
        .stacks
        .iter()
        .map(|s| (s.group, s.tables.as_slice()))
        .collect();
    check_bound(artifacts)?;
    match artifacts.prep {
        WlfmPrep::Stacked => {
            if !artifacts.evaluated.is_empty() {
                return Err("stacked artifacts carry evaluated columns".into());
            }
            check_coverage(&artifacts.counts, &artifacts.sizes, &plan)?;
        }
        WlfmPrep::Closing | WlfmPrep::ClosingHost => {
            if !artifacts.evaluated.is_empty() {
                return Err("closing artifacts carry evaluated columns".into());
            }
            check_closing_coverage(&artifacts.counts, &artifacts.sizes, &plan)?;
        }
        WlfmPrep::Evaluated | WlfmPrep::Digested | WlfmPrep::EvaluatedBound => {
            if !artifacts.stacks.is_empty() {
                return Err("evaluated artifacts carry prepared stacks".into());
            }
            if columns {
                check_evaluated(
                    &artifacts.counts,
                    &artifacts.table_num_vars,
                    &artifacts.evaluated,
                )?;
            }
        }
    }
    let stacked = stacked_shapes(artifacts.prep, &shapes, &artifacts.counts)?;
    let (layouts, domains) =
        stacks(&stacked, &artifacts.sizes, &artifacts.config).map_err(|e| format!("{e:?}"))?;
    check_wlfm_round_form(artifacts, &layouts)?;
    Ok((shapes, layouts, domains))
}

/// Tests only (F4): the verifier frame's refusals of `artifacts` (its counts, config, cut,
/// coverage and layouts), with no proof.
#[cfg(test)]
pub(crate) fn check_verifier_frame(artifacts: &WlfmArtifacts) -> Result<(), String> {
    verifier_frame_as(artifacts, &artifacts.airs(), false).map(|_| ())
}

/// ★ Verifies a W-LFM proof against the program's artifacts and the CLAIMED
/// public words: `Ok` exactly when the proof is accepted.
///
/// The statement over the claimed words; the roots block replayed on a fork for
/// `(z, α)`; the `LfmPublic` balance the tables must reach, from the claimed
/// words; then `block_verify_with` with every statement at its AIR's
/// preprocessed count and the prepared checks built from the artifacts.
pub(crate) fn verify_wlfm(
    artifacts: &WlfmArtifacts,
    proof: &WlfmProof,
    claimed: &[(u32, LfmWord)],
) -> Result<(), String> {
    verify_wlfm_with(artifacts, proof, claimed, VerifierChecks::ALL)
}

/// [`verify_wlfm`] with the prepared openings skipped or the batched argue's
/// checks weakened by `checks` — a mutation: a test shows each check is what
/// refuses its forgery. Production passes [`VerifierChecks::ALL`].
pub(crate) fn verify_wlfm_with(
    artifacts: &WlfmArtifacts,
    proof: &WlfmProof,
    claimed: &[(u32, LfmWord)],
    checks: VerifierChecks,
) -> Result<(), String> {
    for (position, (index, _)) in claimed.iter().enumerate() {
        if *index as usize != position {
            return Err(format!(
                "public word {position} claims index {index}; a W-LFM statement binds words by \
                 position"
            ));
        }
    }
    let airs = artifacts.airs();
    let (shapes, layouts, domains) = verifier_frame(artifacts, &airs)?;
    let refs = airs.air_refs();
    let table_layouts = refs
        .iter()
        .zip(&shapes)
        .map(|(air, &(width, num_vars))| layout_of(*air, width, num_vars))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| format!("{e:?}"))?;
    // Under witness multiplicities each table's send counts are the
    // argument's: the native check leaves them free, as the digest does
    // ([`digested_columns`]).
    let free: Vec<Vec<usize>> = if artifacts.witness_mult {
        table_layouts
            .iter()
            .zip(&artifacts.counts)
            .map(|(layout, &count)| witness_mult_columns(layout.interactions(), count))
            .collect::<Result<_, _>>()?
    } else {
        vec![Vec::new(); table_layouts.len()]
    };
    let statements: Vec<TableStatement<'_, F, E>> = table_layouts
        .iter()
        .zip(&artifacts.counts)
        .enumerate()
        .map(|(t, (layout, &count))| match artifacts.prep {
            WlfmPrep::Stacked => layout.statement_with_prepared_prefix(count),
            // The closing opening settles the prefix after the groups: the
            // argue fixes no column, and each table's claim is kept.
            WlfmPrep::Closing | WlfmPrep::ClosingHost => layout.statement(),
            // The verifier's own columns: their count is the AIR's
            // (`check_evaluated`), and each is checked at the table's point.
            WlfmPrep::Evaluated | WlfmPrep::Digested | WlfmPrep::EvaluatedBound => {
                layout.statement_with_preprocessed_free(&artifacts.evaluated[t], &free[t])
            }
        })
        .collect();
    let joint = artifacts.prep == WlfmPrep::ClosingHost;
    let checks_of: Vec<BlockPreparedCheck<'_, F>> = artifacts
        .stacks
        .iter()
        .map(|s| BlockPreparedCheck {
            joint_prefix: joint,
            group: if joint { 0 } else { s.group },
            tables: s.tables.clone(),
            roots: &s.roots,
            layout: &s.layout,
            domain: &s.domain,
        })
        .collect();
    let derived = artifacts.derived_roots();
    if artifacts.prep.is_closing() {
        // Review R-G2 L1: every closing table's prefix is its first `count` columns.
        for (t, _, count) in artifacts.digested_tables() {
            check_closing_prefix(t, &table_layouts[t], count)?;
        }
        if joint {
            if !proof.prepared.is_empty() || checks_of.len() != 1 {
                return Err("a joint terminal must open its prefix inside the main chain".into());
            }
            return verify_block_under(
                artifacts,
                proof,
                claimed,
                &derived,
                &checks_of,
                &statements,
                &layouts,
                &domains,
                checks,
                &mut |_, _| {},
                closing_follows_here(),
            )
            .map(|_| ());
        }
        let checks_of: Vec<BlockPreparedCheck<'_, F>> = Vec::new();
        let mut seen: Vec<Option<multilinear::claim_reduce::ReducedClaim<E>>> =
            vec![None; statements.len()];
        let post = verify_block_under(
            artifacts,
            proof,
            claimed,
            &derived,
            &checks_of,
            &statements,
            &layouts,
            &domains,
            checks,
            &mut |t, reduced| {
                if let Some(slot) = seen.get_mut(t) {
                    *slot = Some(reduced.clone());
                }
            },
            closing_follows_here(),
        )?;
        return verify_closing(artifacts, proof, &post, &seen);
    }
    verify_block_under(
        artifacts,
        proof,
        claimed,
        &derived,
        &checks_of,
        &statements,
        &layouts,
        &domains,
        checks,
        &mut |_, _| {},
        false,
    )
    .map(|_| ())
}

/// The closing branch of [`verify_wlfm_with`] runs the closing check after the block check:
/// `true`; tests only, a caller that would skip it ([`CLOSING_CHECK_SKIPPED_FOR_TEST`]).
fn closing_follows_here() -> bool {
    #[cfg(test)]
    if CLOSING_CHECK_SKIPPED_FOR_TEST.with(std::cell::Cell::get) {
        return false;
    }
    true
}

#[cfg(test)]
thread_local! {
    /// Review R-G2 L2's refusal test: on this thread the closing branch tells the block check that
    /// no closing check follows (as a future caller that skipped it would).
    pub(crate) static CLOSING_CHECK_SKIPPED_FOR_TEST: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// Tests only (review R-G2 L4: no test switch in the production check): probes of the closing
/// check, which claimed prefix value a verify changes ([`poc_closing_probe`]).
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClosingTamper {
    None,
    /// The first table's first prefix value, changed before the closing
    /// absorb: absorbed and checked changed (a prefix column the program
    /// does not have).
    BeforeAbsorb,
    /// The same value changed after the absorb: the transcript holds the
    /// settled value, the opening is checked against another.
    AfterAbsorb,
    /// The first table's first reduced-point coordinate changed on the
    /// verifier's copy before the absorb: absorbed and checked changed.
    PointBeforeAbsorb,
    /// The same coordinate changed in the absorb only; the opening is checked
    /// at the settled point. Refused only because the closing absorb binds the
    /// points (`stacked_eval::verify` absorbs values, not points).
    PointInAbsorbOnly,
}

#[cfg(test)]
thread_local! {
    static CLOSING_TAMPER: std::cell::Cell<ClosingTamper> =
        const { std::cell::Cell::new(ClosingTamper::None) };
}

/// Tests only: `proof` verified natively against `artifacts` with the closing
/// check's claims changed per `tamper`; `Ok` is acceptance.
#[cfg(test)]
pub fn poc_closing_probe(
    artifacts: &WlfmArtifacts,
    proof: &WlfmProof,
    tamper: ClosingTamper,
) -> Result<(), String> {
    CLOSING_TAMPER.with(|c| c.set(tamper));
    let out = verify_wlfm(artifacts, proof, &proof.public_words);
    CLOSING_TAMPER.with(|c| c.set(ClosingTamper::None));
    out
}

/// The closing opening's claims ([`WlfmPrep::Closing`]): per table with
/// instruction columns, in table order, its point and its first `count`
/// committed columns' values, from each table's `(point, column values)`.
fn closing_claims<'a>(
    artifacts: &WlfmArtifacts,
    claim_of: impl Fn(usize) -> Option<(&'a [FieldElement<E>], &'a [FieldElement<E>])>,
) -> Result<Vec<DigestedTable<'a>>, String> {
    artifacts
        .digested_tables()
        .into_iter()
        .map(|(t, num_vars, count)| {
            let (point, values) =
                claim_of(t).ok_or_else(|| format!("no reduced claim for table {t}"))?;
            if point.len() != num_vars as usize || values.len() < count {
                return Err(format!(
                    "table {t}: a claim of {} coordinates and {} values for 2^{num_vars} rows \
                     and {count} prefix columns",
                    point.len(),
                    values.len()
                ));
            }
            Ok(DigestedTable {
                table: t,
                num_vars,
                point,
                values: &values[..count],
            })
        })
        .collect()
}

/// The closing stack's per-column claims: each prefix column at its table's
/// point, in stack order.
fn closing_columns(
    tables: &[DigestedTable<'_>],
) -> (Vec<Vec<FieldElement<E>>>, Vec<FieldElement<E>>) {
    let mut points = Vec::new();
    let mut values = Vec::new();
    for table in tables {
        for value in table.values {
            points.push(table.point.to_vec());
            values.push(*value);
        }
    }
    (points, values)
}

/// ★ THE CLOSING CHECK ([`WlfmPrep::Closing`]): the one closing opening
/// against the derived roots, on the closing fork of `post` (the transcript
/// after the roots block), every table's claim absorbed first.
fn verify_closing(
    artifacts: &WlfmArtifacts,
    proof: &WlfmProof,
    post: &WlfmTranscript,
    seen: &[Option<multilinear::claim_reduce::ReducedClaim<E>>],
) -> Result<(), String> {
    let [stack] = artifacts.stacks.as_slice() else {
        return Err("a closing level has one prepared stack".into());
    };
    let [opening] = proof.prepared.as_slice() else {
        return Err(format!(
            "a closing proof carries one prepared opening, not {}",
            proof.prepared.len()
        ));
    };
    let tables = closing_claims(artifacts, |t| {
        seen.get(t)
            .and_then(Option::as_ref)
            .map(|r| (r.point.as_slice(), r.column_values.as_slice()))
    })?;
    // Tests only ([`poc_closing_probe`]): one prefix value changed before
    // the absorb (absorbed and checked) or after it (checked only); one point
    // coordinate changed before the absorb, or in the absorb only.
    #[cfg(test)]
    let tamper = CLOSING_TAMPER.with(std::cell::Cell::get);
    #[cfg(test)]
    let honest_columns =
        (tamper == ClosingTamper::PointInAbsorbOnly).then(|| closing_columns(&tables));
    #[cfg(not(test))]
    let honest_columns: Option<(Vec<Vec<FieldElement<E>>>, Vec<FieldElement<E>>)> = None;
    #[cfg(test)]
    let tampered: Vec<FieldElement<E>>;
    #[cfg(test)]
    let mut tables = tables;
    #[cfg(test)]
    match tamper {
        ClosingTamper::BeforeAbsorb => {
            let mut t = tables[0].values.to_vec();
            t[0] = &t[0] + FieldElement::<E>::one();
            tampered = t;
            tables[0].values = &tampered;
        }
        ClosingTamper::PointBeforeAbsorb | ClosingTamper::PointInAbsorbOnly => {
            let mut t = tables[0].point.to_vec();
            t[0] = &t[0] + FieldElement::<E>::one();
            tampered = t;
            tables[0].point = &tampered;
        }
        ClosingTamper::None | ClosingTamper::AfterAbsorb => {}
    }
    let mut fork = closing_absorb(post, artifacts.sizes.len(), &tables);
    #[cfg_attr(not(test), allow(unused_mut))]
    #[cfg_attr(
        not(test),
        allow(clippy::unnecessary_literal_unwrap, reason = "None off test builds")
    )]
    let (points, mut values) = honest_columns.unwrap_or_else(|| closing_columns(&tables));
    #[cfg(test)]
    if tamper == ClosingTamper::AfterAbsorb {
        values[0] = &values[0] + FieldElement::<E>::one();
    }
    multilinear::stacked_eval::verify::<F, E, WlfmTranscript>(
        opening,
        &stack.layout,
        &stack.roots,
        &multilinear::stacked_eval::Claimed::PerColumn(&points),
        &values,
        &stack.domain,
        &artifacts.config,
        &mut fork,
    )
    .map_err(|e| format!("the closing opening: {e:?}"))
}

/// One table's reduced claim: its point and its prefix's claimed values.
pub type ReducedPrefix = (Vec<FieldElement<E>>, Vec<FieldElement<E>>);

/// ★ Each table's reduced claim in `proof`, for every table with
/// instruction columns, in table order ([`WlfmArtifacts::digested_tables`]):
/// its point, and its prefix's claimed values in preprocessed column order,
/// each read through the table's slot indirection (the cell the host's
/// evaluated check reads). The proof is replayed against `artifacts` (a
/// shape-only copy will do, [`WlfmArtifacts::without_columns`]) with no
/// column fixed and every other check run, so `Err` when it does not verify.
/// What a digested level's prover puts in its file: the points a host
/// evaluates the columns at ([`check_digested`]). Not a verifier: it fixes
/// no column.
pub fn wlfm_reduced_claims(
    artifacts: &WlfmArtifacts,
    proof: &WlfmProof,
) -> Result<Vec<ReducedPrefix>, String> {
    let claimed = &proof.public_words;
    for (position, (index, _)) in claimed.iter().enumerate() {
        if *index as usize != position {
            return Err(format!("public word {position} claims index {index}"));
        }
    }
    let airs = artifacts.airs();
    let (shapes, layouts, domains) = verifier_frame_as(artifacts, &airs, false)?;
    if !artifacts.stacks.is_empty() {
        return Err("a level with prepared stacks binds its columns there".into());
    }
    let refs = airs.air_refs();
    let table_layouts = refs
        .iter()
        .zip(&shapes)
        .map(|(air, &(width, num_vars))| layout_of(*air, width, num_vars))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| format!("{e:?}"))?;
    let statements: Vec<TableStatement<'_, F, E>> =
        table_layouts.iter().map(TableLayout::statement).collect();
    let mut seen: Vec<Option<multilinear::claim_reduce::ReducedClaim<E>>> =
        vec![None; statements.len()];
    verify_block_under(
        artifacts,
        proof,
        claimed,
        &[],
        &[],
        &statements,
        &layouts,
        &domains,
        VerifierChecks::ALL,
        &mut |t, reduced| {
            if let Some(slot) = seen.get_mut(t) {
                *slot = Some(reduced.clone());
            }
        },
        false,
    )
    .map(|_| ())?;
    artifacts
        .digested_tables()
        .into_iter()
        .map(|(t, _, count)| {
            let reduced = seen[t]
                .take()
                .ok_or_else(|| format!("the replay settled no claim for table {t}"))?;
            let values = prefix_targets(&table_layouts[t], count)?
                .into_iter()
                .map(|column| {
                    reduced.column_values.get(column).cloned().ok_or_else(|| {
                        format!("table {t}'s claim has no value for its column {column}")
                    })
                })
                .collect::<Result<Vec<_>, String>>()?;
            Ok((reduced.point, values))
        })
        .collect()
}

/// Where each of a table's `count` preprocessed columns is read among its
/// committed columns: column `c`'s factor slot, that factor's unshifted
/// source, as the host's evaluated check reads it
/// (`multilinear_table::check_preprocessed`). Refused for a layout in which a
/// preprocessed column has no slot or rides a shifted factor.
pub fn prefix_targets(layout: &TableLayout<'_, F, E>, count: usize) -> Result<Vec<usize>, String> {
    (0..count)
        .map(|c| {
            let factor = *layout
                .slot_of()
                .get(c)
                .ok_or_else(|| format!("preprocessed column {c} has no factor slot"))?;
            layout
                .kinds()
                .get(factor)
                .and_then(multilinear::constraint_argument::FactorKind::source)
                .filter(|source| source.offset == 0)
                .map(|source| source.column)
                .ok_or_else(|| {
                    format!(
                        "preprocessed column {c} rides factor {factor}, not an unshifted column"
                    )
                })
        })
        .collect()
}

/// ★ The prefix columns of a table that are WITNESS send counts under
/// [`WlfmLevers::witness_mult`]: each prefix column (`< count`) that is the
/// whole multiplicity of an `LfmMem` send (`Multiplicity::Column`), in column
/// order. ⛔ A column that any other interaction reads (a receive's gate, a
/// token's value, another bus) is refused: freeing it would free more than a
/// send count.
pub fn witness_mult_columns(
    interactions: &[BusInteraction],
    count: usize,
) -> Result<Vec<usize>, String> {
    let mem = u64::from(crate::tables::types::BusId::LfmMem);
    let is_count = |i: &BusInteraction| {
        i.bus_id == mem
            && i.is_sender
            && matches!(i.multiplicity, Multiplicity::Column(c) if c < count)
    };
    let mut free: Vec<usize> = interactions
        .iter()
        .filter(|i| is_count(i))
        .filter_map(|i| match i.multiplicity {
            Multiplicity::Column(c) => Some(c),
            _ => None,
        })
        .collect();
    free.sort_unstable();
    free.dedup();
    for i in interactions {
        // A count's own send reads its count as its multiplicity alone.
        let reads: Vec<usize> = if is_count(i) {
            BusInteraction {
                multiplicity: Multiplicity::One,
                ..i.clone()
            }
            .columns_read()
        } else {
            i.columns_read()
        };
        if let Some(c) = reads.iter().find(|c| free.contains(c)) {
            return Err(format!(
                "prefix column {c} is a send count and is read elsewhere on the bus"
            ));
        }
    }
    Ok(free)
}

/// The prefix columns a digested table's columns digest takes, in column
/// order: all `count` of them, or under [`WlfmLevers::witness_mult`] all but
/// its send counts ([`witness_mult_columns`]). One rule for the host's
/// digest ([`digest_of_values`]) and the parent's in-guest absorb
/// (`wlfm_leg`).
pub fn digested_columns(
    witness_mult: bool,
    interactions: &[BusInteraction],
    count: usize,
) -> Result<Vec<usize>, String> {
    if !witness_mult {
        return Ok((0..count).collect());
    }
    let free = witness_mult_columns(interactions, count)?;
    Ok((0..count).filter(|c| !free.contains(c)).collect())
}

/// Review R-G2 L1: a closing table's claim takes its first `count` committed columns as its
/// prefix ([`closing_claims`], the leg's closing entries), which is right only when each
/// preprocessed column `c` is read at column `c` ([`prefix_targets`] = `0..count`); refused by
/// name otherwise (a layout that stopped committing the preprocessed columns first).
pub fn check_closing_prefix(
    table: usize,
    layout: &TableLayout<'_, F, E>,
    count: usize,
) -> Result<(), String> {
    let targets = prefix_targets(layout, count)?;
    if targets.iter().copied().eq(0..count) {
        Ok(())
    } else {
        Err(format!(
            "table {table}: a closing prefix read at columns {targets:?}, not the first {count}"
        ))
    }
}

/// [`verify_wlfm_with`]'s block check: the
/// statement under its tag, the balance the claimed words owe, then the block
/// verifier.
#[allow(clippy::too_many_arguments)]
fn verify_block_under(
    artifacts: &WlfmArtifacts,
    proof: &WlfmProof,
    claimed: &[(u32, LfmWord)],
    derived: &[Commitment],
    checks_of: &[BlockPreparedCheck<'_, F>],
    statements: &[TableStatement<'_, F, E>],
    layouts: &[StackedLayout],
    domains: &[Domain<F>],
    checks: VerifierChecks,
    observe: &mut dyn FnMut(usize, &multilinear::claim_reduce::ReducedClaim<E>),
    closing_follows: bool,
) -> Result<WlfmTranscript, String> {
    // Review R-G2 L2: a closing level's statements fix no prefix column (`layout.statement()`);
    // its prefix is checked only by the closing opening after this ([`verify_closing`]). A caller
    // that does not run it is refused here, by name.
    if artifacts.prep.is_closing() && !closing_follows {
        return Err(
            "a closing level reached the block check without its closing check: refused".into(),
        );
    }
    if artifacts.prep == WlfmPrep::ClosingHost
        && !matches!(checks_of, [prefix] if prefix.joint_prefix)
    {
        return Err("the terminal block check needs its fixed-prefix opening".into());
    }
    let mut transcript = multilinear::whir_hash::whir_sponge();
    absorb_wlfm_statement_for(&mut transcript, &artifacts.program_id, claimed);
    // What the tables owe: the `LfmPublic` balance of the claimed words, at the
    // challenges `block_verify_with` is about to draw — the roots block replayed
    // on a fork by the same function, answers and all.
    let mut probe = transcript.clone();
    multilinear_block::absorb_roots_and_answers::<E, _>(
        &mut probe,
        &proof.proof.roots,
        derived,
        &proof.commit_ood,
    );
    let z: FieldElement<E> = probe.sample_field_element();
    let alpha: FieldElement<E> = probe.sample_field_element();
    let expected = super::proof::expected_public_balance(claimed, &z, &alpha)
        .ok_or("a public word's fingerprint is zero")?;
    let closing = artifacts.prep == WlfmPrep::Closing;
    multilinear_block::block_verify_observed::<F, E, multilinear::whir_hash::WhirSponge>(
        &proof.proof,
        &proof.commit_ood,
        &proof.argues,
        if closing { &[] } else { &proof.prepared },
        checks_of,
        statements,
        layouts,
        domains,
        &artifacts.sizes,
        &expected,
        &artifacts.config,
        &mut transcript,
        checks,
        None,
        None,
        // The closing level's prefix counts, the verifier's own (its AIRs'),
        // behind the `closing_follows` refusal above: none elsewhere.
        &artifacts.outside(),
        observe,
    )
    .map_err(|e| format!("{e:?}"))?;
    Ok(transcript)
}

// ============================ the AIR set helpers ===========================

/// The W-LFM AIR set: the program's chips, each its own AIR, with NO STARK
/// preprocessed roots.
///
/// ★ The roots are all zero, and that is sound because the multilinear path
/// never reads them: `TableLayout` takes the constraint program, the metadata
/// and the bus interactions, and the preprocessed prefix is bound otherwise:
/// by the prepared stack ([`WlfmPrep::Stacked`]), by the host's evaluation of
/// its own columns ([`WlfmPrep::Evaluated`], [`WlfmPrep::EvaluatedBound`]), or
/// by the host's comparison of its own columns with the parent's digest
/// ([`WlfmPrep::Digested`], [`check_digested`]). ⚠ So this set must never reach a STARK prover or
/// verifier, which is why it is built here and nowhere else. `options` is inert
/// on this path (it only reaches the STARK context of each AIR).
pub fn whir_lfm_airs(options: &ProofOptions) -> LfmAirs {
    LfmAirs::new(&[[0u8; 32]; NUM_LFM_CHIPS], options)
}

/// [`whir_lfm_airs`] with `LFM_LANES`' witness-multiplicity gates on when
/// `witness_mult` ([`WlfmLevers::witness_mult`]).
pub fn whir_lfm_airs_with(options: &ProofOptions, witness_mult: bool) -> LfmAirs {
    LfmAirs::new_with(&[[0u8; 32]; NUM_LFM_CHIPS], options, witness_mult)
}

/// [`whir_lfm_airs_with`] under [`air_options`]: both are constants of the build, so the set is
/// made once a process for each `witness_mult`, its constraint programs captured, and cloned
/// (the clones share them).
pub(crate) fn level_lfm_airs(witness_mult: bool) -> LfmAirs {
    static MADE: [std::sync::OnceLock<LfmAirs>; 2] = [const { std::sync::OnceLock::new() }; 2];
    // A test's dropped gates are its thread's alone, so never the process's.
    #[cfg(test)]
    if super::chips::lanes::test_gate::dropped() {
        return whir_lfm_airs_with(&air_options(), witness_mult);
    }
    MADE[usize::from(witness_mult)]
        .get_or_init(|| {
            let airs = whir_lfm_airs_with(&air_options(), witness_mult);
            for air in airs.air_refs() {
                let _ = air.constraint_program();
            }
            airs
        })
        .clone()
}

/// Each table's preprocessed prefix as the program commits it, in
/// `LfmAirs::air_refs` order for the WHIR recursion chip set: the five ALU
/// groups, `LANES`, `HINT`, `PUBLIC` and the fixed `RANGE` group.
///
/// These are the SAME groups the trace builder copies into each chip's leading
/// columns, so the prepared stack and the trace's prefix are one object; the
/// build checks each group's width against its AIR's count.
pub(crate) fn program_prep_groups(program: &LfmProgram) -> Vec<Cow<'_, ColumnGroup>> {
    let g = &program.groups;
    let mut out: Vec<Cow<'_, ColumnGroup>> = vec![
        Cow::Borrowed(&g.const_),
        Cow::Borrowed(&g.balu),
        Cow::Borrowed(&g.xalu),
        Cow::Borrowed(&g.select),
        Cow::Borrowed(&g.bitdec),
    ];
    out.push(Cow::Borrowed(&g.lanes));
    out.push(Cow::Borrowed(&g.hint));
    out.push(Cow::Borrowed(&g.public));
    out.push(Cow::Owned(range_group()));
    out
}

/// Where each of [`program_prep_groups`]' groups starts in its chip's rows,
/// in their order: `(chip, first row)`, `None` for the fixed range group
/// (every other group starts at its chip's first row).
pub(crate) fn prep_group_origins() -> Vec<(Option<usize>, usize)> {
    use super::compiler::chip;
    let mut out: Vec<(Option<usize>, usize)> = [
        chip::CONST,
        chip::BALU,
        chip::XALU,
        chip::SELECT,
        chip::BITDEC,
    ]
    .map(|c| (Some(c), 0))
    .to_vec();
    out.extend([chip::LANES, chip::HINT, chip::PUBLIC].map(|c| (Some(c), 0)));
    out.push((None, 0));
    out
}

thread_local! {
    /// A test's [`overlap_planned`] on this thread.
    static OVERLAP_PLANNED_FOR_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// A test's phase-B faults on this thread's streamed proves.
    static OVERLAP_FAULTS_FOR_TEST: std::cell::Cell<multilinear_block::OverlapFaults> =
        std::cell::Cell::new(multilinear_block::OverlapFaults::default());
}

/// Tests only: [`overlap_planned`] forced on this thread (`None` restores the
/// default).
#[doc(hidden)]
pub fn set_overlap_planned_for_test(on: Option<bool>) {
    OVERLAP_PLANNED_FOR_TEST.with(|c| c.set(on));
}

/// Whether a W-LFM prove whose prepared stacks are retired (phase B's overlap
/// otherwise off, [`phase_b_overlap`]) opens each group beside the next
/// group's argue where the plan says the card holds both
/// ([`multilinear_block::BlockCommitted::with_phase_b_overlap_planned`]), and
/// alone where it does not. The overlap moves no byte. Always, outside a test
/// that forces it off on its thread.
pub fn overlap_planned() -> bool {
    OVERLAP_PLANNED_FOR_TEST
        .with(std::cell::Cell::get)
        .unwrap_or(true)
}

/// Tests only: this thread's streamed W-LFM proves take `faults` in phase B
/// (the default, none, restores them).
#[doc(hidden)]
pub fn set_overlap_faults_for_test(faults: multilinear_block::OverlapFaults) {
    OVERLAP_FAULTS_FOR_TEST.with(|c| c.set(faults));
}

/// This thread's test faults: none outside a test that set them.
fn overlap_faults_for_test() -> multilinear_block::OverlapFaults {
    OVERLAP_FAULTS_FOR_TEST.with(std::cell::Cell::get)
}

std::thread_local! {
    /// A test's: this thread's streamed W-LFM proves split phase B over two
    /// drivers on the host ([`set_levels_split_on_host_for_test`]).
    static LEVELS_SPLIT_ON_HOST_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Tests only: this thread's streamed W-LFM proves split their phase B over
/// two drivers on the host, as the levels' two-card split
/// (`LAMBDA_VM_TWO_CARD_LEVELS`) does over two cards: the split's schedule,
/// forks and assembly without a second card (`false` restores today's).
#[doc(hidden)]
pub fn set_levels_split_on_host_for_test(on: bool) {
    LEVELS_SPLIT_ON_HOST_FOR_TEST.with(|c| c.set(on));
}

/// This thread's test setting: off outside a test that set it.
fn levels_split_on_host_for_test() -> bool {
    LEVELS_SPLIT_ON_HOST_FOR_TEST.with(std::cell::Cell::get)
}

thread_local! {
    /// A test's [`upload_once`] on this thread.
    static UPLOAD_ONCE_FOR_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Tests only: [`upload_once`] forced on this thread (`None` restores the
/// default).
#[doc(hidden)]
pub fn set_upload_once_for_test(on: Option<bool>) {
    UPLOAD_ONCE_FOR_TEST.with(|c| c.set(on));
}

/// Whether a W-LFM prove whose prepared stacks are retired puts each one's
/// columns on the card once, at its revive, and both the revive and the
/// prepared opening read them there
/// ([`multilinear_block::BlockCommitted::with_prepared_upload_once`]), where
/// the revive otherwise copies them in for its encode and the opening copies
/// them in again for its message. Planned per group against the card's
/// ledger, two copies where the plan or the card says no. The same proof.
/// Only the W-LFM prover (the levels') reads it; the base's block prover never
/// sets it. Always, outside a test that forces it off on its thread.
pub fn upload_once() -> bool {
    UPLOAD_ONCE_FOR_TEST
        .with(std::cell::Cell::get)
        .unwrap_or(true)
}

thread_local! {
    /// A test's [`overlap_resident`] on this thread.
    static OVERLAP_RESIDENT_FOR_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Tests only: [`overlap_resident`] forced on this thread (`None` restores
/// the default).
#[doc(hidden)]
pub fn set_overlap_resident_for_test(on: Option<bool>) {
    OVERLAP_RESIDENT_FOR_TEST.with(|c| c.set(on));
}

/// Whether, under [`upload_once`], phase B's planned overlap prices a retired
/// prepared stack's revive as the upload once makes it (its store and a revive
/// over resident columns, no codeword on coset leaves) rather than as a revive
/// that copies and encodes whole codewords
/// ([`multilinear_block::BlockCommitted::with_overlap_priced_resident`]), and
/// when it admits a group's openings beside the next argue on that price it
/// takes the store's promise then, so the store goes up into it and the
/// ledger cannot refuse it later (a refused promise opens the group alone).
/// Only the plan and the store's promise move. Nothing without the upload
/// once. The same proof. Always (together with [`overlap_next_columns`]),
/// outside a test that forces it off on its thread.
pub fn overlap_resident() -> bool {
    OVERLAP_RESIDENT_FOR_TEST
        .with(std::cell::Cell::get)
        .unwrap_or(true)
}

/// `LAMBDA_VM_LEVELS_NARROW_STORE` (on unless `0`): under [`upload_once`],
/// each retired prepared stack's store crosses the bus at the bytes its words
/// need, packed on the host a run of one height at a time and widened into the
/// same words at the same places on the card
/// ([`multilinear_block::BlockCommitted::with_prepared_store_narrow`]), where
/// the wide upload crosses at 8 bytes a cell. The same proof. Only the W-LFM
/// prover reads it, once a process.
pub const NARROW_STORE_ENV: &str = "LAMBDA_VM_LEVELS_NARROW_STORE";

thread_local! {
    /// A test's [`narrow_store`] on this thread.
    static NARROW_STORE_FOR_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Tests only: [`narrow_store`] forced on this thread (`None` restores the
/// knob).
#[doc(hidden)]
pub fn set_narrow_store_for_test(on: Option<bool>) {
    NARROW_STORE_FOR_TEST.with(|c| c.set(on));
}

/// Whether [`NARROW_STORE_ENV`] is on (or this thread's test override).
pub fn narrow_store() -> bool {
    if let Some(on) = NARROW_STORE_FOR_TEST.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| math::env_word::switch_or(NARROW_STORE_ENV, true))
}

/// `LAMBDA_VM_LEVELS_NARROW_COMMIT=1`: a W-LFM build commits each prepared
/// stack on the card from its columns sent narrow: packed in the level's host
/// part (beside the base's phase B; at the commit for a build made without
/// it), widened on the card into a store, the commit reading the store
/// ([`GroupStack::commit`]), where today the commit copies
/// the wide columns in. `2` is the same with each packed run copied through
/// the card's pinned staging ([`narrow_commit_staged`]). A retired stack keeps
/// its packed bytes on the host, and under [`NARROW_STORE_ENV`] its opening's
/// store sends them without packing again. The same roots, so the same proof.
/// Only the W-LFM prover reads it. On by default in the form
/// [`NARROW_COMMIT_DEFAULT`] (any word but `0`, `1` or `2` reads as the
/// default); `0` turns it off. Read once a process.
pub const NARROW_COMMIT_ENV: &str = "LAMBDA_VM_LEVELS_NARROW_COMMIT";

/// [`NARROW_COMMIT_ENV`]'s form when it is unset (or any word but `0`, `1`
/// or `2`).
pub const NARROW_COMMIT_DEFAULT: u8 = 1;

/// [`NARROW_COMMIT_ENV`]'s word: off only for `0` (spaces around it
/// ignored), on for anything else.
pub fn narrow_commit_word(word: Option<&str>) -> bool {
    narrow_commit_mode_word(word) > 0
}

/// [`NARROW_COMMIT_ENV`]'s form: `1` sends each run's packed bytes with one
/// pageable copy, `2` through the card's double-buffered pinned staging
/// ([`narrow_commit_staged`]); `0` is off, anything else
/// [`NARROW_COMMIT_DEFAULT`]. The same store either way.
pub fn narrow_commit_mode_word(word: Option<&str>) -> u8 {
    match word.map(str::trim) {
        Some("0") => 0,
        Some("1") => 1,
        Some("2") => 2,
        _ => NARROW_COMMIT_DEFAULT,
    }
}

/// Whether the narrow commit copies its runs through the pinned staging
/// ([`NARROW_COMMIT_ENV`] `2`, or this thread's test override of
/// [`set_narrow_commit_staged_for_test`]). Read once a process.
pub fn narrow_commit_staged() -> bool {
    if let Some(on) = NARROW_COMMIT_STAGED_FOR_TEST.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        narrow_commit_mode_word(math::env_word::read(NARROW_COMMIT_ENV).as_deref()) == 2
    })
}

thread_local! {
    /// A test's [`narrow_commit_staged`] on this thread.
    static NARROW_COMMIT_STAGED_FOR_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Tests only: [`narrow_commit_staged`] forced on this thread (`None`
/// restores the knob).
#[doc(hidden)]
pub fn set_narrow_commit_staged_for_test(on: Option<bool>) {
    NARROW_COMMIT_STAGED_FOR_TEST.with(|c| c.set(on));
}

thread_local! {
    /// A test's [`narrow_commit`] on this thread.
    static NARROW_COMMIT_FOR_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Tests only: [`narrow_commit`] forced on this thread (`None` restores the
/// knob).
#[doc(hidden)]
pub fn set_narrow_commit_for_test(on: Option<bool>) {
    NARROW_COMMIT_FOR_TEST.with(|c| c.set(on));
}

/// Whether [`NARROW_COMMIT_ENV`] is on (or this thread's test override).
pub fn narrow_commit() -> bool {
    if let Some(on) = NARROW_COMMIT_FOR_TEST.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| narrow_commit_word(math::env_word::read(NARROW_COMMIT_ENV).as_deref()))
}

thread_local! {
    /// A test's [`overlap_next_columns`] on this thread.
    static OVERLAP_NEXT_COLUMNS_FOR_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Tests only: [`overlap_next_columns`] forced on this thread (`None`
/// restores the default).
#[doc(hidden)]
pub fn set_overlap_next_columns_for_test(on: Option<bool>) {
    OVERLAP_NEXT_COLUMNS_FOR_TEST.with(|c| c.set(on));
}

/// Whether phase B's planned overlap adds the next group's columns to a
/// transition's need when they are not on the card yet
/// ([`multilinear_block::BlockCommitted::with_overlap_next_columns_priced`]).
/// Over retired stacks they go up at that group's own turn, after the plan and
/// before the openings start beside its argue, so neither the ledger nor the
/// commit's growth the plan reads holds them. Only the plan moves: a group
/// whose openings no longer fit beside them opens alone. The same proof.
/// Always, outside a test that forces it off on its thread.
pub fn overlap_next_columns() -> bool {
    OVERLAP_NEXT_COLUMNS_FOR_TEST
        .with(std::cell::Cell::get)
        .unwrap_or(true)
}

/// `LAMBDA_VM_LEVELS_PREPARE_PAR=1`: a W-LFM build's host part turns its
/// tables' row-major groups into columns on the prover's pool
/// ([`group_columns_par`]), every table at once, where it otherwise does one
/// table, one column, at a time. The same columns. Off by default (and for any
/// word but `1`); read once a process.
pub const PREPARE_PAR_ENV: &str = "LAMBDA_VM_LEVELS_PREPARE_PAR";

/// Whether [`PREPARE_PAR_ENV`] is on.
pub fn prepare_par() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| math::env_word::switch_or(PREPARE_PAR_ENV, false))
}

/// Prepare a filled level's proof tables in parallel, using layouts made at build time.
/// Set `LAMBDA_VM_LEVELS_PREPARE_PARALLEL=0` to prepare them serially.
/// Read once a process, with surrounding spaces ignored.
pub const PREPARE_PARALLEL_ENV: &str = "LAMBDA_VM_LEVELS_PREPARE_PARALLEL";

#[cfg(test)]
static PREPARE_PARALLEL_FOR_TEST: std::sync::Mutex<Option<bool>> = std::sync::Mutex::new(None);

/// Override preparation across the driver and its worker threads. Run the test alone.
#[cfg(test)]
pub(super) fn set_prepare_parallel_for_test(on: Option<bool>) {
    *PREPARE_PARALLEL_FOR_TEST.lock().unwrap() = on;
}

fn prepare_parallel() -> bool {
    #[cfg(test)]
    if let Some(on) = *PREPARE_PARALLEL_FOR_TEST.lock().unwrap() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| math::env_word::switch_or(PREPARE_PARALLEL_ENV, true))
}

/// `LAMBDA_VM_LEVELS_COLUMNS_TILED=1`: a W-LFM build's host part turns its
/// tables' row-major groups into columns a tile of rows at a time
/// ([`group_columns_tiled`]), each tile read from memory once for all its
/// columns, where it otherwise reads the whole table once a column; and a chip
/// cut at the chunk cap is read in place, by its chunks' row ranges, where it
/// is otherwise copied chunk by chunk first. One thread, as today. The same
/// columns, cell for cell. `0` off; unset (or any other word), on. The word
/// is read once a process, by a prover's column build alone
/// ([`ColumnBuild::process`]); a verifier's derivation reads it nowhere.
pub const COLUMNS_TILED_ENV: &str = "LAMBDA_VM_LEVELS_COLUMNS_TILED";

/// A test's [`columns_tiled`], process wide (0 the knob, 1 off, 2 on).
#[cfg(test)]
static COLUMNS_TILED_FOR_TEST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Tests only: [`columns_tiled`] forced for the whole process (`None`
/// restores the knob): a level's prepare runs on threads of the driver's own.
/// A test that sets it runs alone.
#[cfg(test)]
pub(crate) fn set_columns_tiled_for_test(on: Option<bool>) {
    let v = match on {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    COLUMNS_TILED_FOR_TEST.store(v, std::sync::atomic::Ordering::Relaxed);
}

/// Whether [`COLUMNS_TILED_ENV`] is on (or a test's override).
pub fn columns_tiled() -> bool {
    #[cfg(test)]
    match COLUMNS_TILED_FOR_TEST.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static WORD: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    WORD.get_or_init(|| math::env_word::switch(COLUMNS_TILED_ENV))
        .unwrap_or(true)
}

/// `LAMBDA_VM_LEVELS_BUILDER_WHOLE_POOL=1`: level 1's builder, which makes
/// its stacks' columns on one thread beside the base's phase B (where a
/// pooled pass cost phase B about one for one), moves to the whole pool once
/// the base has returned: every table's columns not yet made are made on the
/// pool ([`group_columns_tiled_par`], [`group_columns_par`]) and the narrow
/// packs on the caller's pool instead of their two threads. The same columns,
/// cell for cell, and the same packs. Off by default (and for any word but
/// `1`); read once a process.
pub const BUILDER_WHOLE_POOL_ENV: &str = "LAMBDA_VM_LEVELS_BUILDER_WHOLE_POOL";

/// A test's [`builder_whole_pool`], process wide (0 the knob, 1 off, 2 on).
static BUILDER_WHOLE_POOL_FOR_TEST: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(0);

/// Tests only: [`builder_whole_pool`] forced for the whole process (`None`
/// restores the knob).
#[doc(hidden)]
pub fn set_builder_whole_pool_for_test(on: Option<bool>) {
    let v = match on {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    BUILDER_WHOLE_POOL_FOR_TEST.store(v, std::sync::atomic::Ordering::Relaxed);
}

/// Whether [`BUILDER_WHOLE_POOL_ENV`] is on (or a test's override).
pub fn builder_whole_pool() -> bool {
    match BUILDER_WHOLE_POOL_FOR_TEST.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| math::env_word::switch_or(BUILDER_WHOLE_POOL_ENV, false))
}

thread_local! {
    /// The flag a build's host part on this thread watches ([`watch_base`]):
    /// raised, the rest of its columns and its packs go to the whole pool.
    static BASE_WATCH: std::cell::RefCell<Option<std::sync::Arc<std::sync::atomic::AtomicBool>>> =
        const { std::cell::RefCell::new(None) };
    /// What the last watched build on this thread did ([`take_whole_pool_note`]).
    static WHOLE_POOL_NOTE: std::cell::Cell<Option<WholePoolNote>> =
        const { std::cell::Cell::new(None) };
}

/// What a watched build's host part did ([`BUILDER_WHOLE_POOL_ENV`]): of its
/// tables with columns, how many were made before the flag was seen and how
/// many in all; the seconds into its columns when it was seen (`None`: never,
/// every table on one thread); and whether its packs went to the whole pool.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WholePoolNote {
    pub tables_before: usize,
    pub tables: usize,
    pub seen_at: Option<f64>,
    pub packs_whole: bool,
}

/// Until the guard drops, a build's host part on this thread watches `flag`
/// ([`BUILDER_WHOLE_POOL_ENV`]); the guard puts back what was watched before.
pub(crate) fn watch_base(flag: std::sync::Arc<std::sync::atomic::AtomicBool>) -> BaseWatch {
    BaseWatch(BASE_WATCH.with(|w| w.replace(Some(flag))))
}

/// [`watch_base`]'s guard.
pub(crate) struct BaseWatch(Option<std::sync::Arc<std::sync::atomic::AtomicBool>>);

impl Drop for BaseWatch {
    fn drop(&mut self) {
        let before = self.0.take();
        BASE_WATCH.with(|w| *w.borrow_mut() = before);
    }
}

/// Whether this thread watches a flag ([`watch_base`]).
pub(crate) fn base_watched() -> bool {
    BASE_WATCH.with(|w| w.borrow().is_some())
}

/// Whether the flag this thread watches is raised (`false` unwatched).
pub(crate) fn base_returned_seen() -> bool {
    BASE_WATCH.with(|w| {
        w.borrow()
            .as_ref()
            .is_some_and(|f| f.load(std::sync::atomic::Ordering::Acquire))
    })
}

/// Notes on this thread whether a watched build's packs went to the whole
/// pool (the build's columns are noted by the build itself).
pub(crate) fn note_whole_pool_packs(whole: bool) {
    WHOLE_POOL_NOTE.with(|n| {
        let mut note = n.get().unwrap_or_default();
        note.packs_whole = whole;
        n.set(Some(note));
    });
}

/// What the last watched build on this thread did, taken (`None`: none).
pub fn take_whole_pool_note() -> Option<WholePoolNote> {
    WHOLE_POOL_NOTE.with(|n| n.take())
}

/// [`group_columns_tiled`] on the pool: the tiles of rows split over the
/// pool's threads, each tile writing its rows of every column (disjoint
/// slices). The same columns, cell for cell.
pub(crate) fn group_columns_tiled_par(
    data: &[FieldElement<F>],
    width: usize,
    rows: std::ops::Range<usize>,
    padded: usize,
) -> Vec<Vec<FieldElement<F>>> {
    use rayon::prelude::*;
    assert!(
        rows.start <= rows.end && rows.end - rows.start <= padded,
        "rows {rows:?} past {padded} padded rows"
    );
    if width == 0 {
        return Vec::new();
    }
    let real = rows.end - rows.start;
    let mut columns: Vec<Vec<FieldElement<F>>> = (0..width)
        .map(|_| vec![FieldElement::zero(); padded])
        .collect();
    let mut tiles: Vec<Vec<&mut [FieldElement<F>]>> = (0..real.div_ceil(TILE_ROWS))
        .map(|_| Vec::with_capacity(width))
        .collect();
    for column in columns.iter_mut() {
        for (t, cells) in column[..real].chunks_mut(TILE_ROWS).enumerate() {
            tiles[t].push(cells);
        }
    }
    tiles.into_par_iter().enumerate().for_each(|(t, mut outs)| {
        let at = rows.start + t * TILE_ROWS;
        let end = (at + TILE_ROWS).min(rows.end);
        let tile = &data[at * width..end * width];
        for (column, out) in outs.iter_mut().enumerate() {
            for (cell, value) in out.iter_mut().zip(tile.iter().skip(column).step_by(width)) {
                *cell = *value;
            }
        }
    });
    columns
}

/// Rows a tile of [`group_columns_tiled`] holds: `2^12` rows of a table a few
/// tens of words wide stay in a core's cache while every column takes its
/// cells from them.
pub(crate) const TILE_ROWS: usize = 1 << 12;

/// Rows `rows` of a row-major table `width` words wide (`data`, row `r` at
/// `data[r * width..]`) as its columns, each padded with zeros to `padded`
/// cells: for each tile of [`TILE_ROWS`] rows, every column takes that
/// tile's cells, so each cache line of the table is read once. [`group_columns`]
/// of the rows copied out and padded, cell for cell.
pub(crate) fn group_columns_tiled(
    data: &[FieldElement<F>],
    width: usize,
    rows: std::ops::Range<usize>,
    padded: usize,
) -> Vec<Vec<FieldElement<F>>> {
    assert!(
        rows.start <= rows.end && rows.end - rows.start <= padded,
        "rows {rows:?} past {padded} padded rows"
    );
    if width == 0 {
        return Vec::new();
    }
    let mut columns: Vec<Vec<FieldElement<F>>> =
        (0..width).map(|_| Vec::with_capacity(padded)).collect();
    let mut at = rows.start;
    while at < rows.end {
        let end = (at + TILE_ROWS).min(rows.end);
        let tile = &data[at * width..end * width];
        for (column, out) in columns.iter_mut().enumerate() {
            out.extend(tile.iter().skip(column).step_by(width).copied());
        }
        at = end;
    }
    for out in &mut columns {
        out.resize(padded, FieldElement::zero());
    }
    columns
}

/// One table's rows as a build's host part takes them: a group of the
/// program's (borrowed, or made for the build), the rows of it the table
/// holds and the height it is padded to. Today's path copies a chip's
/// chunks into groups of their own (`rows` all of it); the tiled path
/// ([`columns_tiled`]) reads them in place.
struct PrepTable<'a> {
    group: std::sync::Arc<Cow<'a, ColumnGroup>>,
    rows: std::ops::Range<usize>,
    padded_rows: usize,
}

impl<'a> PrepTable<'a> {
    fn whole(group: Cow<'a, ColumnGroup>) -> Self {
        let padded_rows = group.padded_rows;
        PrepTable {
            group: std::sync::Arc::new(group),
            rows: 0..padded_rows,
            padded_rows,
        }
    }

    fn width(&self) -> usize {
        self.group.width
    }

    /// The table's columns: [`group_columns_tiled`] under `tiled`, today's
    /// [`group_columns`] (on a group that is the whole table) otherwise.
    fn columns(&self, tiled: bool) -> Vec<Vec<FieldElement<F>>> {
        if tiled {
            group_columns_tiled(
                &self.group.data,
                self.group.width,
                self.rows.clone(),
                self.padded_rows,
            )
        } else {
            debug_assert!(self.rows == (0..self.group.padded_rows));
            group_columns(&self.group)
        }
    }

    /// [`Self::columns`] on the whole pool ([`BUILDER_WHOLE_POOL_ENV`]): the
    /// same columns, cell for cell.
    fn columns_on_pool(&self, tiled: bool) -> Vec<Vec<FieldElement<F>>> {
        if tiled {
            group_columns_tiled_par(
                &self.group.data,
                self.group.width,
                self.rows.clone(),
                self.padded_rows,
            )
        } else {
            debug_assert!(self.rows == (0..self.group.padded_rows));
            group_columns_par(&self.group)
        }
    }
}

/// Rows a [`group_columns_par`] task gathers of one column.
const COLUMN_BLOCK_ROWS: usize = 1 << 16;

/// [`group_columns`] on the pool: each column, and each block of
/// [`COLUMN_BLOCK_ROWS`] rows of it, gathered by a task of its own, so a group
/// of a few columns over many rows is as parallel as a wide one. The same
/// columns.
pub(crate) fn group_columns_par(group: &ColumnGroup) -> Vec<Vec<FieldElement<F>>> {
    use rayon::prelude::*;
    let (width, rows) = (group.width, group.padded_rows);
    let mut columns: Vec<Vec<FieldElement<F>>> = (0..width)
        .map(|_| vec![FieldElement::zero(); rows])
        .collect();
    columns
        .par_iter_mut()
        .enumerate()
        .for_each(|(column, out)| {
            out.par_chunks_mut(COLUMN_BLOCK_ROWS)
                .enumerate()
                .for_each(|(block, cells)| {
                    let first = block * COLUMN_BLOCK_ROWS;
                    for (i, cell) in cells.iter_mut().enumerate() {
                        *cell = group.data[(first + i) * width + column];
                    }
                });
        });
    columns
}

/// A row-major group as its columns.
pub(crate) fn group_columns(group: &ColumnGroup) -> Vec<Vec<FieldElement<F>>> {
    (0..group.width)
        .map(|column| {
            (0..group.padded_rows)
                .map(|row| group.data[row * group.width + column])
                .collect()
        })
        .collect()
}

/// Every table's `(main width, height in variables)`, in table order: the width
/// is the AIR's, the height the artifacts'.
pub fn table_shapes(airs: &[DynLfmAir<'_>], table_num_vars: &[u8]) -> Vec<(usize, usize)> {
    airs.iter()
        .zip(table_num_vars)
        .map(|(air, &num_vars)| (air.trace_layout().0, num_vars as usize))
        .collect()
}

/// ★ THE ONE RULE for what a group's stack holds of each table: every
/// table's `(columns its group's stack holds, height in variables)`.
///
/// On a closing level ([`WlfmPrep::Closing`]) a table's instruction prefix,
/// its AIR's leading `count` columns, is in no group's stack: the closing
/// stack holds it once, and the closing opening settles it at the argue's
/// point. Its group's stack holds columns `count..width`, so the shape is
/// `(width - count, height)`. Everywhere else it is the full shape.
///
/// The group cut, every group's layout (prover, verifier frame, the leg's
/// child frame) and the plan print read these; the level's config (rate,
/// queries, round form, stack cap) stays sized over the FULL shapes, and the
/// argue reads every column. Refuses a length mismatch and, on a closing
/// level, a table whose prefix is its whole width: it must keep a column in
/// its group.
pub fn stacked_shapes(
    prep: WlfmPrep,
    shapes: &[(usize, usize)],
    counts: &[usize],
) -> Result<Vec<(usize, usize)>, String> {
    if !prep.is_closing() {
        return Ok(shapes.to_vec());
    }
    if shapes.len() != counts.len() {
        return Err(format!(
            "{} table shapes and {} closing prefixes",
            shapes.len(),
            counts.len()
        ));
    }
    shapes
        .iter()
        .zip(counts)
        .enumerate()
        .map(|(t, (&(width, num_vars), &count))| {
            if count >= width {
                Err(format!(
                    "table {t}: its closing prefix of {count} columns is its whole width \
                     {width}: refused (a table keeps a column in its group)"
                ))
            } else {
                Ok((width - count, num_vars))
            }
        })
        .collect()
}

/// ★ Under the 160-bit suite (`blake2b-320`), a closing level's groups are cut on BOTH shapes
/// (PoC, lane 121): a group closes when its stacked shapes pass [`wlfm_group_polys`] polynomials
/// (today's rule) or its FULL shapes pass that plus [`CLOSING_FULL_SLACK_POLYS`]. A closing group
/// stacks only its columns past the instruction prefix, but its argue holds every column on the
/// card: cut on the stacked shapes alone, the 160 leaf's group 0 held twice its stacked cells
/// (1.03 G of 0.50 G) and the B2L rounds' GKR trees beside it were refused and built on the host
/// (26427147: level 1 in 117 s against 4.6 s). Cut on the full shapes alone, every upper closing
/// level split too (26427147's level 3: two groups, level 4 at 368 M cells). Elsewhere (and in the
/// default build) the cut is [`stacked_shapes`]' alone. Every layout still reads
/// [`stacked_shapes`]; only the cut moves.
pub const CLOSING_CUT_FULL: bool = cfg!(feature = "blake2b-320");

/// The full shapes' slack over [`wlfm_group_polys`] in a 160 closing cut ([`CLOSING_CUT_FULL`]).
pub const CLOSING_FULL_SLACK_POLYS: usize = 1;

/// A level's group sizes ([`CLOSING_CUT_FULL`]): the prover's build, the worker leaf, the
/// artifacts' check and so the verifier's frame all cut here.
pub fn group_sizes(
    prep: WlfmPrep,
    shapes: &[(usize, usize)],
    counts: &[usize],
    cap: multilinear::whir_chain::StackVars,
) -> Result<Vec<usize>, String> {
    let stacked = stacked_shapes(prep, shapes, counts)?;
    let max = wlfm_group_polys();
    #[cfg(test)]
    if let Some(sizes) = test_format::canon_sizes(&stacked) {
        return Ok(sizes);
    }
    if !(CLOSING_CUT_FULL && prep.is_closing()) {
        return multilinear_block::block_groups(&stacked, cap, max).map_err(|e| format!("{e:?}"));
    }
    let polys = |s: &[(usize, usize)]| -> Result<usize, String> {
        stark::multilinear_table::global_layout(s, cap)
            .map(|l| l.num_polys())
            .map_err(|e| format!("{e:?}"))
    };
    let mut sizes = Vec::new();
    let mut start = 0usize;
    for end in 1..=shapes.len() {
        let over = polys(&stacked[start..end])? > max
            || polys(&shapes[start..end])? > max + CLOSING_FULL_SLACK_POLYS;
        if over && end - start > 1 {
            sizes.push(end - 1 - start);
            start = end - 1;
        }
    }
    if start < shapes.len() {
        sizes.push(shapes.len() - start);
    }
    Ok(sizes)
}

/// Per table, the leading columns in no group's stack (the block path's
/// `outside` counts): the AIRs' preprocessed counts on a closing level, none
/// (empty) elsewhere. The complement of [`stacked_shapes`]' kept range.
pub fn outside_counts(prep: WlfmPrep, counts: &[usize]) -> Vec<usize> {
    if prep.is_closing() {
        counts.to_vec()
    } else {
        Vec::new()
    }
}

/// A TEST-ONLY override of every W-LFM config on this thread: grinding off
/// (a laptop CPU's grind is most of a small proof's time) and, where asked, a
/// smaller query count (so a parent over a child is small enough to prove on a
/// laptop). Applied inside [`wlfm_config`], so the build, the prover, the
/// verifier and the emitter of one test all see the same config, and no
/// production build can reach it.
#[cfg(test)]
pub(crate) mod test_format;

#[cfg(test)]
thread_local! {
    /// Route 2 pair stage 2 (mutant): on this thread a split level's
    /// assembler skips its check of the assembled proof, so a peer's wrong
    /// part or claim reaches the bytes (the check's load-bearing test).
    pub(crate) static SPLIT_CHECK_SKIPPED_FOR_TEST: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

#[cfg(test)]
thread_local! {
    /// Closing chain piece 3: on this thread the prover claims and absorbs public word `k` one
    /// more than its trace published (a forged statement).
    pub(crate) static FORGE_PUBLIC_WORD_FOR_TEST: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}
