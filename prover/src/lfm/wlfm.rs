//! ★ The block tree's LFM programs proved by the block's own WHIR prover.
//!
//! An LFM program's chips go through [`stark::multilinear_block`] as a small
//! block: its tables in `LfmAirs::air_refs` order, cut into groups by
//! [`stark::multilinear_block::block_groups`] at [`WLFM_GROUP_POLYS`] stacked
//! polynomials a group, each group's preprocessed prefixes in a prepared stack,
//! the batched argue, one chain per run, Poseidon1 at the block's cap. So a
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

use crypto::fiat_shamir::is_transcript::IsTranscript;
use crypto::hash::platform_keccak::PlatformKeccak256 as Keccak256;
use digest::Digest;
use math::field::element::FieldElement;
use math::field::traits::IsPrimeField;
use multilinear::mle::Mle;
use multilinear::stacked_eval::StackedProof;
use multilinear::stacking::StackedLayout;
use multilinear::whir::Domain;
use multilinear::whir_chain::{ArgueFormat, ChainConfig, FinalPoly};
use multilinear::whir_commit::Commitment;
use multilinear::whir_hash::WhirHash;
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

use super::airs::{ChipSet, LfmAirs};
use super::airs::{DynLfmAir, NUM_LFM_CHIPS};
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

/// The hash every W-LFM proof commits, transcripts and grinds with: the block
/// family's ([`crate::hash_pin::BlockWhirHash`], Poseidon1 at width 16), so a
/// parent verifies a child with the socket its own hash rows run on.
pub type WlfmHash = crate::hash_pin::BlockWhirHash;

/// The transcript of a W-LFM proof: [`WlfmHash`]'s sponge.
pub type WlfmTranscript = <WlfmHash as WhirHash>::Sponge;

/// The hash a [`WlfmFamily::B3`] proof commits, transcripts and grinds with:
/// standard 7-round BLAKE3 ([`multilinear::whir_hash::Blake3Whir`]), the
/// BLAKE3 base's, so a BLAKE3 base's recursion is one hash end to end.
pub type WlfmB3Hash = multilinear::whir_hash::Blake3Whir;

/// The hash family of a W-LFM proof: a verifier constant, named by both sides
/// and folded into the identity and the statement's tag, never read from a
/// proof.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WlfmFamily {
    /// [`WlfmHash`]: Poseidon1 at width 16, the block family's. Today's.
    #[default]
    P1,
    /// [`WlfmB3Hash`]: standard 7-round BLAKE3.
    B3,
}

impl WlfmFamily {
    /// The statement's domain tag under this family.
    pub const fn statement_tag(self) -> &'static [u8] {
        match self {
            WlfmFamily::P1 => WLFM_STATEMENT_TAG,
            WlfmFamily::B3 => WLFM_B3_STATEMENT_TAG,
        }
    }

    /// The commitment hash's name, as the identity folds it.
    pub fn hash_name(self) -> &'static str {
        match self {
            WlfmFamily::P1 => <WlfmHash as WhirHash>::NAME,
            WlfmFamily::B3 => <WlfmB3Hash as WhirHash>::NAME,
        }
    }
}

/// `$body` with `$h` the commitment hash of `$family`.
macro_rules! with_wlfm_hash {
    ($family:expr, |$h:ident| $body:expr) => {
        match $family {
            WlfmFamily::P1 => {
                #[allow(non_camel_case_types)]
                type $h = WlfmHash;
                $body
            }
            WlfmFamily::B3 => {
                #[allow(non_camel_case_types)]
                type $h = WlfmB3Hash;
                $body
            }
        }
    };
}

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

/// The statement's domain tag.
pub const WLFM_STATEMENT_TAG: &[u8] = b"LAMBDAVM_LFM_WHIR_BLOCK_STATEMENT_V1/P1W16";

/// The statement's domain tag under [`WlfmFamily::B3`].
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
    /// Blowup 4 at the round-form calculator count for a digested middle level.
    FourRound,
    /// Blowup 8 at the calculator's query count, for host verification.
    Eight,
    /// Blowup 16 at the production query rule (128 conjectured bits, the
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
            WlfmRate::Four | WlfmRate::FourRound => 4,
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
    /// The hash family.
    pub family: WlfmFamily,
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
        family: WlfmFamily::P1,
    };

    /// Today's format with the instruction columns bound per `prep`.
    pub const fn with_prep(prep: WlfmPrep) -> Self {
        Self {
            prep,
            ..Self::DEFAULT
        }
    }

    /// Today's format under `family`.
    pub const fn with_family(family: WlfmFamily) -> Self {
        Self {
            family,
            ..Self::DEFAULT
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
}

#[cfg(test)]
mod format_height_tests {
    use super::*;

    #[test]
    fn stated_heights_stop_at_the_format_chunk_caps() {
        use crate::lfm::b3l_tables::{CHUNK_LOG, MUX_CHUNK_LOG};
        assert_eq!((WLFM_CHUNK_LOG, CHUNK_LOG, MUX_CHUNK_LOG), (22, 19, 22));
        let base = || {
            (
                vec![vec![8], vec![16, 4]],
                B3lShape {
                    rounds: vec![8],
                    heads: vec![8],
                    muxes: vec![8],
                    caps: vec![8],
                    cap_reads: vec![8],
                },
            )
        };
        let (chunks, lean) = base();
        assert!(stated_heights_within_format(&chunks, &lean));
        // Each kind at its cap is admitted, one variable more is refused.
        type Edit = fn(&mut Vec<Vec<usize>>, &mut B3lShape, usize);
        let kinds: [(&str, u32, Edit); 6] = [
            ("chip", WLFM_CHUNK_LOG, |c, _, n| c[1][0] = n),
            ("round", CHUNK_LOG, |_, l, n| l.rounds[0] = n),
            ("head", CHUNK_LOG, |_, l, n| l.heads[0] = n),
            ("mux", MUX_CHUNK_LOG, |_, l, n| l.muxes[0] = n),
            ("cap", MUX_CHUNK_LOG, |_, l, n| l.caps[0] = n),
            ("cap read", MUX_CHUNK_LOG, |_, l, n| l.cap_reads[0] = n),
        ];
        for (name, log, edit) in kinds {
            for (rows, admitted) in [(1usize << log, true), (1 << (log + 1), false)] {
                let (mut chunks, mut lean) = base();
                edit(&mut chunks, &mut lean, rows);
                assert_eq!(
                    stated_heights_within_format(&chunks, &lean),
                    admitted,
                    "{name} at {rows} rows"
                );
            }
        }
    }
}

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

/// The chunk cap a W-LFM build cuts its chips at: [`WLFM_CHUNK_LOG`], or a
/// test's override.
fn chunk_log() -> u32 {
    #[cfg(test)]
    if let Some(log) = test_format::chunk_log() {
        return log;
    }
    WLFM_CHUNK_LOG
}

// The narrow-chips knob is a prover's choice read from the environment, so it
// lives outside this module, which holds the format and reads no environment
// (`the_wlfm_format_reads_no_environment`).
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
        WlfmRate::Two | WlfmRate::Four | WlfmRate::FourRound | WlfmRate::Eight => {}
    }
    #[cfg(all(test, feature = "cuda", feature = "test-security"))]
    if test_format::small_card_stack() {
        zf.whir_stack = multilinear::whir_chain::StackVars::new(26)
            .expect("the card test's stack cap is in range");
    }
    if let Some(bits) = grind {
        zf.whir_grind_bits = bits;
    }
    let format = crate::block_whir::BlockFormat {
        zf,
        ..crate::block_whir::BlockFormat::pinned()
    };
    let mut config = format.chain_config(shapes);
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
    let host_only = matches!(prep, WlfmPrep::Evaluated | WlfmPrep::EvaluatedBound);
    let middle = rate == WlfmRate::FourRound && prep == WlfmPrep::Digested && rounds.is_some();
    if rate == WlfmRate::FourRound && !middle {
        return Err("round-form blowup 4 at the middle level requires digested binding".into());
    }
    if !host_only && (shrink.is_some() && !middle || rate == WlfmRate::Eight || argue_bin.is_some())
    {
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
        && !middle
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
        multilinear::whir_chain::RoundForm::Fri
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
fn air_options() -> ProofOptions {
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
    /// The `LFM_HASH` permutation the program runs.
    pub hasher: HasherKind,
    /// The WHIR recursion chip set ([`check_chip_set`]).
    pub chip_set: ChipSet,
    /// `LFM_HASH` instances.
    pub hash_chunks: usize,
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
    /// The hash family the proof commits, transcripts and grinds with.
    pub family: WlfmFamily,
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
            hash_chunks: a.hash_chunks,
            chips: [a.chip_set.keccak, a.chip_set.blake3, a.chip_set.bitwise],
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
            let roots = (0..count).map(|i| [i as u8; 32]).collect::<Vec<_>>();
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
        let [keccak, blake3, bitwise] = self.chips;
        let chip_set = ChipSet {
            keccak,
            blake3,
            bitwise,
        };
        check_chip_set(chip_set)?;
        let hasher = <crate::hash_pin::BlockFamily as crate::hash_pin::ProofFamily>::SOCKET;
        let lfm = whir_lfm_airs(
            hasher,
            chip_set,
            self.hash_chunks.clamp(1, 2),
            &air_options(),
        );
        let lean_rows = self
            .b3l
            .rounds
            .iter()
            .chain(&self.b3l.heads)
            .chain(&self.b3l.muxes)
            .chain(&self.b3l.caps)
            .chain(&self.b3l.cap_reads);
        let rows = self.lfm_chunks.iter().flatten().chain(lean_rows);
        if !(1..=2).contains(&self.hash_chunks)
            || self.lfm_chunks.len() != lfm.air_refs().len()
            || self.lfm_chunks.iter().any(Vec::is_empty)
            || self.b3l.is_empty()
            || self.b3l.rounds.is_empty()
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
        let mut levers = super::levels::level_levers(WlfmFamily::B3);
        if bound.is_some() {
            // A leaf bound by evaluation: its columns digested by the join,
            // no prepared stack ([`super::levels::levers_bound`]'s level 1).
            levers.prep = WlfmPrep::Digested;
        }
        let config = wlfm_config_levers(rate, &levers, rounds, &shapes)?;
        let sizes =
            multilinear_block::block_groups(&shapes, config.format.stack, wlfm_group_polys())
                .map_err(|e| format!("worker leaf groups: {e:?}"))?;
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
            chip_set,
            hash_chunks: self.hash_chunks,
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
            family: levers.family,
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

impl WlfmArtifacts {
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
            family: self.family,
        }
    }

    /// The program's AIR set, with no STARK roots ([`whir_lfm_airs`]), and
    /// its lean BLAKE3 tables after them.
    pub fn airs(&self) -> WlfmAirs {
        WlfmAirs {
            lfm: whir_lfm_airs(self.hasher, self.chip_set, self.hash_chunks, &air_options()),
            lfm_chunks: self.lfm_chunks.clone(),
            b3l: B3lAirs::new(&self.b3l, &air_options()),
        }
    }

    /// `(main width, height)` per table.
    pub fn shapes(&self, airs: &WlfmAirs) -> Vec<(usize, usize)> {
        table_shapes(&airs.air_refs(), &self.table_num_vars)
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
            chip_set,
            hash_chunks,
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
            family,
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
            chip_set: *chip_set,
            hash_chunks: *hash_chunks,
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
            family: *family,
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
    prove_layouts: Option<Vec<TableLayout<'static, F, E>>>,
    stacks: WlfmStacks,
    /// The planned stack placement by group, also used by the level's phase-A lanes.
    stack_cards: Option<Vec<u8>>,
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

/// The prover's prepared stacks, under the build's family.
enum WlfmStacks {
    P1(Vec<WlfmPrepared<WlfmHash>>),
    B3(Vec<WlfmPrepared<WlfmB3Hash>>),
}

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
struct WlfmPrepared<H: WhirHash> {
    /// The stack's backend, if assigned to a card.
    card: Option<usize>,
    group: usize,
    tables: Vec<(usize, usize)>,
    columns: Vec<Mle<F>>,
    roots: Vec<Commitment>,
    hold: PreparedHold<H>,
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

enum PreparedHold<H: WhirHash> {
    Held(multilinear::stacked_eval::StackedCommitment<F, H>),
    Retired(multilinear::stacked_eval::RetiredStack<F>),
}

impl<H: WhirHash> WlfmPrepared<H> {
    fn held(p: GroupPrepared<H>) -> Self {
        WlfmPrepared {
            group: p.group,
            tables: p.tables,
            columns: p.columns,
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

    fn commitment(&self) -> PreparedCommitment<'_, F, H> {
        match &self.hold {
            PreparedHold::Held(c) => PreparedCommitment::Held(c),
            PreparedHold::Retired(r) => PreparedCommitment::Retired(r),
        }
    }
}

impl WlfmStacks {
    fn empty(family: WlfmFamily) -> Self {
        match family {
            WlfmFamily::P1 => WlfmStacks::P1(Vec::new()),
            WlfmFamily::B3 => WlfmStacks::B3(Vec::new()),
        }
    }

    #[cfg(test)]
    fn clear(&mut self) {
        match self {
            WlfmStacks::P1(s) => s.clear(),
            WlfmStacks::B3(s) => s.clear(),
        }
    }
}

/// Every group's prepared commitment under `H`, where `place` says (the
/// host for a verifier's build). With `cards` (each group's card, by group)
/// naming card 1 for some group, those stacks are committed on the second
/// card beside card 0's ([`commit_by_card`]); the result is in group order
/// either way.
fn commit_under<H: WhirHash>(
    stacks: Vec<GroupStack>,
    artifacts: &WlfmArtifacts,
    place: StackPlace,
    cards: Option<&[u8]>,
) -> Result<Vec<WlfmPrepared<H>>, String> {
    let config = &artifacts.config;
    let cards = cards.filter(|c| c.contains(&1));
    let card_of = |g: usize| cards.and_then(|c| c.get(g).copied()).unwrap_or(0).min(1);
    if place == StackPlace::Host {
        // On the host every stack is the host's; its card only says where
        // phase B opens it (a test's two drivers on the host).
        return Ok(commit_groups_on_host::<H>(stacks, config)
            .map_err(|e| format!("{e:?}"))?
            .into_iter()
            .map(|p| {
                let card = cards.map(|_| usize::from(card_of(p.group)));
                WlfmPrepared {
                    card,
                    ..WlfmPrepared::held(p)
                }
            })
            .collect());
    }
    // ⛔ THE CARD, as `program_census::build_artifacts_counted` holds it for a
    // STARK build: the prepared commits run on the device, so concurrent
    // siblings serialize them. Inert unless a driver armed it. Taken once,
    // here, for both cards' commits.
    let _card = super::device_permit::hold_labeled("build_artifacts");
    if let Some(cards) = multilinear::gpu::indexed_cards()? {
        let _leases = multilinear::gpu::indexed_recursion_leases(&cards);
        let prices = level_group_prices(artifacts);
        let assignment =
            stark::phase_b_split::assign_indexed(&prices, &vec![None; prices.len()], cards.len())
                .ok_or_else(|| "cannot place prepared level stacks".to_string())?;
        let stack_lanes: Vec<_> = stacks.iter().map(|stack| assignment[stack.group]).collect();
        return stark::phase_b_split::commit_indexed(
            stacks,
            &cards,
            &stack_lanes,
            |card, _, mut stack| commit_one::<H>(&mut stack, config, place, Some(card)),
            |card| {
                multilinear::gpu::mark_indexed_card_failed(
                    card,
                    "its prepared stack committer panicked",
                );
                format!("prepared stack committer on card {card} panicked")
            },
        );
    }
    match cards {
        // One stack at a time: committed, then held or let go before the next.
        None => stacks
            .into_iter()
            .map(|mut stack| commit_one::<H>(&mut stack, config, place, None))
            .collect(),
        Some(cards) => commit_by_card::<H>(stacks, config, place, cards),
    }
}

/// Commits one stack on this thread's card. Its columns move to the prepared
/// result only once the commit and any retirement have succeeded.
fn commit_one<H: WhirHash>(
    stack: &mut GroupStack,
    config: &ChainConfig,
    place: StackPlace,
    card: Option<usize>,
) -> Result<WlfmPrepared<H>, String> {
    let group = stack.group;
    let (commitment, packed) = stack
        .commit::<H>(config, false, narrow_commit().then(narrow_commit_staged))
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

/// ★ `LAMBDA_VM_LEVELS_STACKS_BY_CARD`: the stacks of groups `cards` puts on
/// card 1 committed in the second card's role and pool, on a scoped thread,
/// while this thread commits card 0's, each list one stack at a time as
/// [`commit_under`] commits them all. The results go back in the level's
/// order (the program's identity hashes them in it). The same columns under
/// the same config: the same roots wherever they are committed. If the second
/// card fails, it is marked failed and every stack of its list is committed
/// here on card 0. The failed stack still has its columns, and successful
/// stacks hand their columns back before their card commitments are dropped.
fn commit_by_card<H: WhirHash>(
    stacks: Vec<GroupStack>,
    config: &ChainConfig,
    place: StackPlace,
    cards: &[u8],
) -> Result<Vec<WlfmPrepared<H>>, String> {
    let card_of = |g: usize| cards.get(g).copied().unwrap_or(0).min(1);
    let (mut first, mut second) = (Vec::new(), Vec::new());
    for (k, stack) in stacks.into_iter().enumerate() {
        match card_of(stack.group) {
            1 => second.push((k, stack)),
            _ => first.push((k, stack)),
        }
    }
    #[cfg(test)]
    let fault = SECOND_STACK_FAULT_FOR_TEST.with(std::cell::Cell::get);
    let (on0, on1) = std::thread::scope(|scope| {
        let second = &mut second;
        let worker = scope.spawn(move || {
            multilinear::gpu::on_second_card(move || {
                let mut done = Vec::with_capacity(second.len());
                for (_, stack) in second {
                    #[cfg(test)]
                    let result = SecondStackFault::run_at(fault, done.len(), || {
                        commit_one::<H>(stack, config, place, None)
                    });
                    #[cfg(not(test))]
                    let result = commit_one::<H>(stack, config, place, None);
                    match result {
                        Ok(p) => done.push(WlfmPrepared { card: Some(1), ..p }),
                        Err(e) => return (done, Some(e)),
                    }
                }
                (done, None)
            })
        });
        let on0: Result<Vec<(usize, WlfmPrepared<H>)>, String> = first
            .into_iter()
            .map(|(k, mut stack)| commit_one::<H>(&mut stack, config, place, None).map(|p| (k, p)))
            .collect();
        (on0, worker.join())
    });
    let (done, error) = on1.map_err(|_| {
        multilinear::gpu::mark_second_failed("a level's stack commit panicked");
        "the second card's stack commits panicked".to_string()
    })?;
    if error.is_some() {
        multilinear::gpu::mark_second_failed("a level's stack commit");
    }
    let mut out = on0?;
    if let Some(e) = error {
        for ((_, stack), p) in second.iter_mut().zip(done) {
            stack.columns = p.columns;
            stack.packed = p.packed.or_else(|| stack.packed.take());
        }
        let again = second.len();
        for (k, mut stack) in second {
            let p = commit_one::<H>(&mut stack, config, place, None).map_err(|retry| {
                format!("second card failed ({e}); card 0 retry failed ({retry})")
            })?;
            out.push((k, p));
        }
        eprintln!(
            "LEVELS STACKS: the second card failed ({e}); its {again} stack(s) committed on card 0"
        );
    } else {
        out.extend(second.into_iter().map(|(k, _)| k).zip(done));
    }
    out.sort_by_key(|(k, _)| *k);
    Ok(out.into_iter().map(|(_, p)| p).collect())
}

#[cfg(test)]
std::thread_local! {
    static SECOND_STACK_FAULT_FOR_TEST: std::cell::Cell<Option<(usize, SecondStackFault)>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
#[derive(Clone, Copy)]
pub(super) enum SecondStackFault {
    BeforeCommit,
    #[cfg(feature = "test-cuda-faults")]
    Device(multilinear::whir_commit::DeviceStackFault),
}

#[cfg(test)]
impl SecondStackFault {
    fn run_at<T>(
        fault: Option<(usize, Self)>,
        index: usize,
        commit: impl FnOnce() -> Result<T, String>,
    ) -> Result<T, String> {
        match fault.filter(|&(at, _)| at == index) {
            Some((_, Self::BeforeCommit)) => Err("a test's second-card fault".into()),
            #[cfg(feature = "test-cuda-faults")]
            Some((_, Self::Device(fault))) => fault.inject(commit),
            None => commit(),
        }
    }
}

#[cfg(test)]
pub(super) fn set_second_stack_fault_for_test(fault: Option<(usize, SecondStackFault)>) {
    SECOND_STACK_FAULT_FOR_TEST.with(|c| c.set(fault));
}

fn level_group_prices(artifacts: &WlfmArtifacts) -> Vec<u64> {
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

/// What a build keeps of each prepared commitment, under any hash.
fn stack_of<H: WhirHash>(p: &WlfmPrepared<H>) -> WlfmStack {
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
    /// The build with every prepared stack dropped, artifacts and prover alike:
    /// the shape a verifier that counted no preprocessed columns would accept.
    pub(crate) fn without_stacks(mut self) -> Self {
        self.artifacts.stacks.clear();
        self.stacks.clear();
        self.chip_prefixes.clear();
        self
    }

    /// The prefixes [`Self::hold_chip_prefixes`] packed, by table position.
    pub(crate) fn chip_prefixes(
        &self,
    ) -> &[Option<std::sync::Arc<multilinear::narrow::NarrowColumns>>] {
        &self.chip_prefixes
    }

    /// The build with its first prepared stack's first column changed at
    /// row 0 AFTER its commit: a prover whose stack's columns are not the
    /// committed ones. Returns whether there was one.
    pub(crate) fn with_prepared_column_moved(mut self) -> (Self, bool) {
        fn moved<H: WhirHash>(stacks: &mut [WlfmPrepared<H>]) -> bool {
            let Some(column) = stacks.first_mut().and_then(|s| s.columns.first_mut()) else {
                return false;
            };
            let mut evals =
                core::mem::replace(column, Mle::constant(FieldElement::zero())).into_evals();
            evals[0] += FieldElement::<F>::one();
            *column = Mle::new(evals).expect("the same length");
            true
        }
        let done = match &mut self.stacks {
            WlfmStacks::P1(s) => moved(s),
            WlfmStacks::B3(s) => moved(s),
        };
        (self, done)
    }

    /// Phase B's overlap a streamed prove of this build takes.
    pub(crate) fn phase_b_overlap(&self) -> multilinear_block::PhaseBOverlap {
        match &self.stacks {
            WlfmStacks::P1(s) => phase_b_overlap(s),
            WlfmStacks::B3(s) => phase_b_overlap(s),
        }
    }

    /// Whether a streamed prove of this build puts the next group's columns
    /// on the card beside a group's commit (phase A) and its argue (phase B).
    pub(crate) fn uploads_beside(&self) -> bool {
        match &self.stacks {
            WlfmStacks::P1(s) => uploads_beside(s),
            WlfmStacks::B3(s) => uploads_beside(s),
        }
    }

    /// The build with table `t`'s held prefix replaced: a test's forgery.
    pub(crate) fn with_chip_prefix(
        mut self,
        t: usize,
        prefix: multilinear::narrow::NarrowColumns,
    ) -> Self {
        self.chip_prefixes[t] = Some(std::sync::Arc::new(prefix));
        self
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
            let packed = match &self.stacks {
                WlfmStacks::P1(stacks) => table_prefix(&self.artifacts, stacks, table),
                WlfmStacks::B3(stacks) => table_prefix(&self.artifacts, stacks, table),
            }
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
        self.stacks = WlfmStacks::empty(self.artifacts.family);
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
fn table_prefix<'a, H: WhirHash>(
    artifacts: &'a WlfmArtifacts,
    stacks: &'a [WlfmPrepared<H>],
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

    /// Each group's prepared cells (its stack's columns at their heights),
    /// by group; a group without a stack 0.
    pub fn prepared_cells_by_group(&self) -> Vec<u64> {
        let mut cells = vec![0u64; self.artifacts.sizes.len()];
        for s in self.stacks.iter().flatten() {
            if let Some(c) = cells.get_mut(s.group) {
                *c += s.columns.iter().map(|c| c.len() as u64).sum::<u64>();
            }
        }
        cells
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
            let packed = columns
                .ok_or_else(|| format!("{}: no prefix columns for table {table}", air.name()))
                .and_then(|columns| {
                    super::chip_records::pack_prefix(&columns)
                        .ok_or_else(|| format!("{}: a prefix not one height", air.name()))
                })?;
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

    /// [`Self::commit`], each group's stack committed on the card `cards`
    /// names (by group; `None`, or no group on card 1: every stack on this
    /// thread's card, as [`Self::commit`]). A held stack's group is then
    /// argued and opened on that card. The same roots, so the same build.
    pub fn commit_on(self, place: StackPlace, cards: Option<Vec<u8>>) -> Result<WlfmBuild, String> {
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
        let family = artifacts.family;
        let committed = match stacks {
            None => WlfmStacks::empty(family),
            Some(stacks) => {
                let committed = match family {
                    WlfmFamily::P1 => WlfmStacks::P1(commit_under::<WlfmHash>(
                        stacks,
                        &artifacts,
                        place,
                        cards.as_deref(),
                    )?),
                    WlfmFamily::B3 => WlfmStacks::B3(commit_under::<WlfmB3Hash>(
                        stacks,
                        &artifacts,
                        place,
                        cards.as_deref(),
                    )?),
                };
                let views: Vec<WlfmStack> = match &committed {
                    WlfmStacks::P1(c) => c.iter().map(stack_of).collect(),
                    WlfmStacks::B3(c) => c.iter().map(stack_of).collect(),
                };
                let plan: Vec<(usize, &[(usize, usize)])> = views
                    .iter()
                    .map(|s| (s.group, s.tables.as_slice()))
                    .collect();
                check_coverage(&artifacts.counts, &artifacts.sizes, &plan)?;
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
        let narrow_commit = match &committed {
            WlfmStacks::P1(s) => s.iter().filter_map(|p| p.narrow).collect(),
            WlfmStacks::B3(s) => s.iter().filter_map(|p| p.narrow).collect(),
        };
        Ok(WlfmBuild {
            artifacts,
            prove_layouts,
            stacks: committed,
            stack_cards: cards.filter(|cards| cards.contains(&1)),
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
/// order ([`super::compiler::chip`]), and its `LFM_HASH` split.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ProgramRows {
    pub(crate) real: [usize; super::compiler::NUM_CHIPS],
    pub(crate) width: [usize; super::compiler::NUM_CHIPS],
    pub(crate) hash_chunking: super::chunking::HashChunking,
    pub(crate) greedy_lean_tail: bool,
    /// Whether the program's `LFM_HASH` rows are width-16 ([`LfmProgram::hash16`]).
    pub(crate) hash16: bool,
}

impl ProgramRows {
    /// A compiled program's.
    pub(crate) fn of(program: &LfmProgram) -> Self {
        let groups = program.groups.as_array();
        Self {
            real: groups.map(|g| g.real_rows),
            width: groups.map(|g| g.width),
            hash_chunking: program.hash_chunking,
            greedy_lean_tail: program.greedy_lean_tail,
            hash16: program.hash16(),
        }
    }

    /// The `LFM_HASH` permutation the program proves under, as
    /// [`LfmProgram::hasher`] names it.
    pub(crate) fn hasher(&self, default: HasherKind) -> HasherKind {
        if self.hash16 {
            HasherKind::Poseidon1W16
        } else {
            default
        }
    }

    /// `LFM_HASH` instances, as [`LfmProgram::hash_chunk_count`] counts them.
    fn hash_chunk_count(&self) -> usize {
        self.hash_chunking
            .chunk_count(self.real[super::compiler::chip::HASH])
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
    /// The lean byte table's fixed columns.
    Bytes,
}

/// [`program_prep_groups`] and [`b3l_prep_groups`]' tables from a program's
/// rows alone, each LFM chip's cut at `2^cut` rows ([`chip_chunk_rows`]):
/// the tables in table order, each LFM chip's chunks, and the lean shape.
pub(crate) fn table_rows(
    rows: &ProgramRows,
    cut: u32,
) -> (Vec<TableRows>, Vec<Vec<usize>>, B3lShape) {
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
    let hash = rows.real[chip::HASH];
    let hash_chunks = rows.hash_chunk_count();
    if hash_chunks > 1 {
        for c in 0..hash_chunks {
            let range = rows.hash_chunking.chunk_range(hash, c);
            lfm.push((
                Some((chip::HASH, range.start)),
                range.len(),
                rows.width[chip::HASH],
                padded(range.len()),
            ));
        }
    } else {
        lfm.push((
            Some((chip::HASH, 0)),
            hash,
            rows.width[chip::HASH],
            padded(hash),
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
    let mut tables = Vec::new();
    let mut lfm_chunks = Vec::with_capacity(lfm.len());
    for (source, real, width, padded_rows) in lfm {
        let chunks = chip_chunk_rows(real, padded_rows, cut);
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
    let b3l = B3lShape::of_rows_with_tail(
        rows.real[chip::B3L],
        rows.real[chip::MUX],
        rows.real[chip::CAP],
        rows.real[chip::CAP_READ],
        rows.greedy_lean_tail,
    );
    if !b3l.is_empty() {
        let compressions = rows.real[chip::B3L];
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
        tables.push(TableRows {
            source: TableSource::Bytes,
            width: super::blake3_lean::table::PREP_WIDTH,
            padded: super::blake3_lean::table::ROWS,
        });
        chunked(chip::MUX, &b3l.muxes, &mut tables);
        chunked(chip::CAP, &b3l.caps, &mut tables);
        chunked(chip::CAP_READ, &b3l.cap_reads, &mut tables);
    }
    (tables, lfm_chunks, b3l)
}

/// A W-LFM program's shape: everything [`WlfmArtifacts`] holds that is not a
/// column, a stack or an identity, with its tables' rows.
pub(crate) struct WlfmShape {
    pub(crate) chip_set: ChipSet,
    pub(crate) hash_chunks: usize,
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
/// `hasher`, `rate`, `levers` and the round form `rounds`, its LFM chips cut
/// at `2^cut` rows: what [`prepare_wlfm_built`] derives before it reads a
/// column, with the same refusals in the same order (the chip set, the AIR
/// set against the tables, each table's width against its AIR's count and
/// its height a power of two, the config, the groups).
pub(crate) fn wlfm_shape(
    rows: &ProgramRows,
    hasher: HasherKind,
    rate: WlfmRate,
    levers: &WlfmLevers,
    rounds: Option<u8>,
    cut: u32,
) -> Result<WlfmShape, String> {
    use super::compiler::chip;
    // The mask with `BITWISE` dropped where nothing sends it: the default, as a
    // constant (`for_program_with_hasher` reads it from the environment).
    let chip_set = ChipSet::for_rows_under(
        rows.real[chip::KECCAK] > 0,
        rows.real[chip::BLAKE3] > 0,
        hasher,
        true,
    );
    check_chip_set(chip_set)?;
    let hash_chunks = rows.hash_chunk_count();
    let (tables, lfm_chunks, b3l) = table_rows(rows, cut);
    let lfm = whir_lfm_airs(hasher, chip_set, hash_chunks, &air_options());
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
    let config = wlfm_config_levers(rate, levers, rounds, &shapes)?;
    let sizes = multilinear_block::block_groups(&shapes, config.format.stack, wlfm_group_polys())
        .map_err(|e| format!("{e:?}"))?;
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
        chip_set,
        hash_chunks,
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
        family,
    } = levers;
    if !prep.is_bound() {
        return Err(format!(
            "a level's shape alone is a bound level's, not one under {prep:?}"
        ));
    }
    let WlfmShape {
        chip_set,
        hash_chunks,
        b3l,
        lfm_chunks,
        tables: _,
        table_num_vars,
        counts,
        sizes,
        config,
        group_lists: _,
    } = wlfm_shape(rows, hasher, rate, &levers, rounds, chunk_log())?;
    let artifacts = WlfmArtifacts {
        rate,
        hasher,
        chip_set,
        hash_chunks,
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
        family,
        rounds,
        lfm_chunks,
        b3l,
        stacks: Vec::new(),
        evaluated: Vec::new(),
        bound: None,
        program_id: [0u8; 32],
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
        family,
    } = levers;
    // The shape from the program's rows alone ([`wlfm_shape`]): the tables,
    // their heights and counts, the config and the groups.
    let cut = chunk_log();
    let WlfmShape {
        chip_set,
        hash_chunks,
        b3l,
        lfm_chunks,
        tables,
        table_num_vars,
        counts,
        sizes,
        config,
        group_lists,
    } = wlfm_shape(
        &ProgramRows::of(program),
        hasher,
        rate,
        &levers,
        rounds,
        cut,
    )?;
    let chip_groups = program_prep_groups(program);
    let origins = prep_group_origins(program);
    // Each chip cut at the chunk cap: its groups' rows sliced as its tables'
    // (copied out, or under `tiled` read in place by their row ranges); and
    // each table's rows as the build slices them: where its group's rows
    // start in its chip (`None`: the fixed range group), its first row in
    // the group, its real rows.
    let mut groups: Vec<PrepTable<'_>> = Vec::with_capacity(tables.len());
    let mut sliced: Vec<(Option<usize>, usize, usize, usize)> = Vec::with_capacity(tables.len());
    for (group, &(chip, first)) in chip_groups.into_iter().zip(&origins) {
        let chunks = chip_chunk_rows(group.real_rows, group.padded_rows, cut);
        if chunks.len() == 1 {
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
                        rows: start..end,
                        padded_rows: rows,
                    });
                } else {
                    let mut data = group.data[start * group.width..end * group.width].to_vec();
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
            (None, TableSource::Rounds { .. } | TableSource::Bytes) => k >= lfm_tables,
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
        lfm: whir_lfm_airs(hasher, chip_set, hash_chunks, &air_options()),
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
        groups
            .iter()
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
            chip_set,
            hash_chunks,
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
            family,
            rounds,
            lfm_chunks,
            b3l,
            stacks: Vec::new(),
            evaluated,
            bound: None,
            program_id: [0u8; 32],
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
    let stacks = group_stacks(columns, &group_lists).map_err(|e| format!("{e:?}"))?;
    let stacks_secs = stacks_from.elapsed().as_secs_f64();
    let artifacts = WlfmArtifacts {
        rate,
        hasher,
        chip_set,
        hash_chunks,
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
        family,
        rounds,
        lfm_chunks,
        b3l,
        stacks: Vec::new(),
        evaluated: Vec::new(),
        bound: None,
        program_id: [0u8; 32],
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
/// ⛔ 256 bits, the whole state: the prover influences both sides of the
/// comparison (the points in the file, and level 1's proof, hence the values
/// the leg digests), so a wrong column is accepted only through a collision,
/// and the digest is twice the 128-bit target.
pub fn digested_columns_digest(
    family: WlfmFamily,
    program_id: &Commitment,
    tables: &[DigestedTable<'_>],
) -> Result<Commitment, String> {
    if family != WlfmFamily::B3 {
        return Err(format!(
            "a digested level's columns digest is the BLAKE3 levels' alone, not {family:?}'s"
        ));
    }
    let mut t = <WlfmB3Hash as WhirHash>::sponge();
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
    Ok(t.state())
}

/// The words a parent publishes a 32-byte digest as: two words of `u32`
/// lanes under BLAKE3 ([`super::proof_arena::commitment_words_for`]).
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
/// table's column count.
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
    let entries: Vec<DigestedTable<'_>> = tables
        .iter()
        .zip(points)
        .zip(values)
        .map(|((&(table, num_vars, _), point), values)| DigestedTable {
            table,
            num_vars,
            point,
            values,
        })
        .collect();
    let digest = digested_columns_digest(a.family, &a.program_id, &entries)?;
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
/// format as its `Debug` printed it then.
pub(crate) fn format_identity_text(format: &multilinear::whir_chain::ChainFormat) -> String {
    let today = multilinear::whir_chain::ChainFormat {
        rounds: multilinear::whir_chain::RoundForm::Fri,
        ..*format
    };
    let text = format!("{today:?}");
    let field = ", rounds: Fri";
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
    text.replacen(field, "", 1).replacen(ladder, "", 1)
}

/// ★ The identity a parent holds for a W-LFM child: keccak over the tag, the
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
    let mut h = Keccak256::new();
    h.update(WLFM_PROGRAM_TAG);
    h.update(LFM_MACHINE_VERSION.to_le_bytes());
    h.update([a.hasher.as_tag(), a.chip_set.as_tag()]);
    h.update(a.family.hash_name().as_bytes());
    h.update((a.rate.factor() as u64).to_le_bytes());
    h.update((a.hash_chunks as u64).to_le_bytes());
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
    h.update(cap_bytes(c.format.arity4_cap));
    match c.format.argue {
        ArgueFormat::PerTable => h.update([0u8, 0]),
        ArgueFormat::Batched { bin_log_cells, .. } => h.update([1u8, bin_log_cells]),
    }
    // The rest of the format, whole: a lever added later moves the identity.
    h.update(format_identity_text(&c.format).as_bytes());
    // The WHIR round form, when a chain takes it, explicitly: its shrink,
    // target, union bound and cap rule. Today's form adds nothing here.
    if let multilinear::whir_chain::RoundForm::Whir(w) = c.format.rounds {
        h.update(b"ROUND FORM");
        h.update([
            w.shrink() as u8,
            w.security_bits(),
            w.union_rounds() as u8,
            u8::from(w.caps_by_queries()),
        ]);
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
        h.update(a.bound.unwrap_or_default());
    }
    // A last level the host evaluates whose level 1 is digested: no column
    // digest either (the host evaluates every column at its point), the
    // statement instead.
    if a.prep == WlfmPrep::EvaluatedBound {
        h.update(b"EVALUATED BOUND");
        h.update(a.bound.unwrap_or_default());
    }
    h.finalize().into()
}

/// Each column's Keccak-256 over its length and its values, eight
/// little-endian canonical bytes each: the evaluated identity's leaves.
fn column_digests(cols: &[Mle<F>]) -> Vec<Commitment> {
    let digest = |col: &Mle<F>| -> Commitment {
        let evals = col.evals();
        let mut bytes = Vec::with_capacity(8 * (evals.len() + 1));
        bytes.extend_from_slice(&(evals.len() as u64).to_le_bytes());
        for v in evals {
            bytes.extend_from_slice(&F::canonical(v.value()).to_le_bytes());
        }
        let mut h = Keccak256::new();
        h.update(&bytes);
        h.finalize().into()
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
    statement_head_for(WlfmFamily::P1, program_id, num_words)
}

/// [`statement_head`] under `family`: its tag first.
pub fn statement_head_for(
    family: WlfmFamily,
    program_id: &Commitment,
    num_words: usize,
) -> [Vec<u8>; 3] {
    let mut counts = Vec::with_capacity(16);
    counts.extend_from_slice(&u64::from(LFM_MACHINE_VERSION).to_le_bytes());
    counts.extend_from_slice(&(num_words as u64).to_le_bytes());
    [family.statement_tag().to_vec(), program_id.to_vec(), counts]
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
    absorb_wlfm_statement_for(WlfmFamily::P1, transcript, program_id, public_words)
}

/// [`absorb_wlfm_statement`] under `family`'s tag.
pub fn absorb_wlfm_statement_for(
    family: WlfmFamily,
    transcript: &mut impl IsTranscript<E>,
    program_id: &Commitment,
    public_words: &[(u32, LfmWord)],
) {
    for call in statement_head_for(family, program_id, public_words.len()) {
        transcript.append_bytes(&call);
    }
    for (_, word) in public_words {
        transcript.append_bytes(&word_bytes(word));
    }
}

/// ★ Proves a filled program against its build. The traces must have been
/// filled for the build's hasher.
pub(crate) fn prove_wlfm_filled(build: &WlfmBuild, filled: LfmFilled) -> Result<WlfmProof, String> {
    prove_wlfm_traces(build, filled, true)
}

/// [`prove_wlfm_filled`] with the prover's prefix check `check_prefix`ed or not:
/// only a test turns it off, to show the VERIFIER refuses a forged program.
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
    match &build.stacks {
        WlfmStacks::P1(stacks) => {
            prove_traces_under::<WlfmHash>(build, stacks, filled, check_prefix, proving, on_group)
        }
        WlfmStacks::B3(stacks) => {
            prove_traces_under::<WlfmB3Hash>(build, stacks, filled, check_prefix, proving, on_group)
        }
    }
}

/// Phase B's overlap for a prove over `stacks`: each group's openings beside
/// the next group's argue, unless a prepared stack is retired. A retired
/// stack is revived inside its group's openings, and the ledger plans an
/// opening beside an argue without it: at a real median's first group the
/// argue and the opening held 23.9 of 25.09 GiB and the revive's encode was
/// refused. Alone, a group's openings have the argue's room too. The same
/// proof either way (the overlap moves no byte).
fn phase_b_overlap<H: WhirHash>(stacks: &[WlfmPrepared<H>]) -> multilinear_block::PhaseBOverlap {
    if any_retired(stacks) {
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
fn uploads_beside<H: WhirHash>(stacks: &[WlfmPrepared<H>]) -> bool {
    !any_retired(stacks)
}

fn any_retired<H: WhirHash>(stacks: &[WlfmPrepared<H>]) -> bool {
    stacks
        .iter()
        .any(|p| matches!(p.hold, PreparedHold::Retired(_)))
}

/// [`prove_wlfm_traces_as`] under the build's hash `H`.
/// What one W-LFM prove spent, by phase and by group: the host's table
/// preparation, phase A (every group committed) and phase B (argued and
/// opened), each group's stamps, and the card ledger's budget and its promise
/// when the prove took the card.
#[derive(Clone, Debug, Default)]
pub struct WlfmStamps {
    pub prep: f64,
    pub prep_parallel: bool,
    /// `prep` by part: the merge split back, the AIR set and its shapes, the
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

fn prove_traces_under<H: WhirHash>(
    build: &WlfmBuild,
    stacks: &[WlfmPrepared<H>],
    filled: LfmFilled,
    check_prefix: bool,
    proving: WlfmProving,
    on_group: WlfmObserver<'_>,
) -> Result<WlfmProof, String> {
    let artifacts = &build.artifacts;
    if artifacts.family.hash_name() != H::NAME {
        return Err(format!(
            "a {:?} build's stacks under {}",
            artifacts.family,
            H::NAME
        ));
    }
    let mut filled = filled;
    let t_prep = std::time::Instant::now();
    let mut parts = [0f64; 6];
    let mut b3l = filled.take_b3l();
    let chips = filled.take_chips();
    let (mut traces, public_words, hasher, execute_secs, fill_secs, exec_split) =
        filled.into_parts();
    // Every chip its own table: a set filled under the process's merge is
    // split back (a copy; [`execute_and_fill_unmerged`] fills it so).
    traces.merge_to(&Vec::new())?;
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
            Some(records) => (Some((rows * cols, records.bytes())), 0),
            None => (
                None,
                committed
                    .compact_bytes()
                    .unwrap_or(rows * cols * size_of::<FieldElement<F>>()),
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
        } else {
            host.0 += 1;
            host.1 += host_bytes;
        }
    }
    parts[5] -= narrow.0;
    let prep_secs =
        t_prep.elapsed().as_secs_f64() - prefix_pack - if prep_parallel { 0.0 } else { narrow.0 };
    let waited_before = super::device_permit::waited_secs();
    let t_held = std::time::Instant::now();
    // ⛔ THE CARD, for the prove's device phases: the permit the STARK prover
    // holds around `multi_prove`. Taken after the host prep above.
    let _card = super::device_permit::hold_labeled("multi_prove");
    let card_budget = multilinear::gpu::reserve_budget();
    let card_reserved_at_start = multilinear::gpu::ledger_reserved();
    let t_a = std::time::Instant::now();
    let config = &artifacts.config;
    let mut transcript = H::sponge();
    absorb_wlfm_statement_for(
        artifacts.family,
        &mut transcript,
        &artifacts.program_id,
        &public_words,
    );
    let indexed = multilinear::gpu::indexed_cards()?;
    let _leases = indexed
        .as_deref()
        .map(multilinear::gpu::indexed_recursion_leases);
    let (lanes, shared_cards) = match (indexed.is_some(), proving) {
        (true, _) | (_, WlfmProving::Held) => (None, false),
        (false, WlfmProving::Streamed) => {
            use stark::multilinear_block::{LanePolicy, TwoCardKnob};
            let mut lanes = super::levels::phase_a_lanes()?;
            let cards = build.stack_cards.as_ref().filter(|_| {
                lanes.knob == Some(TwoCardKnob::Levels)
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
                options.upload_ahead && uploads_beside(stacks),
            )
        }
    };
    let mut owners = None;
    let block = if let Some(cards) = &indexed {
        let prices = level_group_prices(artifacts);
        let mut pins = vec![None; artifacts.sizes.len()];
        for stack in stacks {
            let Some(owner) = stack.card else { continue };
            let lane = cards.iter().position(|&card| card == owner);
            if lane.is_none() && matches!(&stack.hold, PreparedHold::Held(_)) {
                return Err(format!("prepared stack owner {owner} unavailable"));
            }
            pins[stack.group] = lane;
        }
        let assignment = stark::phase_b_split::assign_indexed(&prices, &pins, cards.len())
            .ok_or_else(|| "cannot place level commitments".to_string())?;
        owners = Some(
            assignment
                .iter()
                .map(|&lane| cards[lane])
                .collect::<Vec<_>>(),
        );
        BlockCommitted::commit_level_indexed::<H, H::Sponge>(
            tables,
            &artifacts.sizes,
            config,
            tree_drop,
            commit_narrow,
            cards,
            &assignment,
        )
    } else if let Some(lanes) = &lanes {
        // Legacy levels use the same phase-A lanes as their prepared stacks
        // when the levels split is on and the second card is ready.
        BlockCommitted::commit_on_lanes::<H, H::Sponge>(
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
        BlockCommitted::commit::<H, H::Sponge>(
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
                .with_phase_b_overlap(phase_b_overlap(stacks))
                .with_phase_b_upload_beside(uploads_beside(stacks));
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
    // Phase A may have replayed the second lane on card 0 and disabled its
    // backend. Recover its held prepared stacks only when that lane was
    // ready to take them at the start of phase A.
    let recover = shared_cards
        && stacks
            .iter()
            .any(|p| p.card == Some(1) && matches!(p.hold, PreparedHold::Held(_)))
        && !multilinear::gpu::two_card_split_ready();
    let block = if lanes.is_some() && !recover {
        block
            .with_phase_b_overlap(phase_b_overlap(stacks))
            .with_phase_b_upload_beside(uploads_beside(stacks))
    } else {
        block
    };
    let borrowed: Vec<Vec<&multilinear::mle::Mle<F>>> = stacks
        .iter()
        .map(|p| multilinear::stacking::borrow(&p.columns))
        .collect();
    // Retire each recovered stack as soon as it is committed to leave room
    // for phase B. The program ID already binds its original roots.
    let mut recovered = std::collections::BTreeMap::new();
    if recover {
        let drop = crate::block_whir::tree_drop_for_chain(config);
        for (p, columns) in stacks.iter().zip(&borrowed) {
            if p.card != Some(1) || !matches!(p.hold, PreparedHold::Held(_)) {
                continue;
            }
            let retired = multilinear::stacked_eval::StackedCommitment::<F, H>::commit_to_retire(
                p.layout().clone(),
                columns,
                None,
                config,
                &|| {},
            )
            .and_then(|commitment| commitment.retire(drop, config))
            .map_err(|e| {
                format!(
                    "group {}: recovering its prepared stack on card 0: {e:?}",
                    p.group
                )
            })?;
            if retired.roots() != p.roots {
                return Err(format!("group {}: recovered prepared roots moved", p.group));
            }
            recovered.insert(p.group, retired);
        }
        eprintln!(
            "LEVELS STACKS: recovered {} held stack(s) on card 0",
            recovered.len()
        );
    }
    let openings: Vec<BlockPrepared<'_, F, H>> = stacks
        .iter()
        .zip(&borrowed)
        .map(|(p, columns)| {
            let (commitment, card) = match recovered.get(&p.group) {
                Some(stack) => (PreparedCommitment::Retired(stack), 0),
                None => (
                    p.commitment(),
                    owners
                        .as_ref()
                        .map_or_else(|| p.card.unwrap_or(0), |cards| cards[p.group]),
                ),
            };
            BlockPrepared {
                group: p.group,
                tables: p.tables.clone(),
                commitment,
                columns,
                packed: p.packed.as_ref(),
                card,
            }
        })
        .collect();
    let order: Vec<usize> = (0..artifacts.sizes.len()).collect();
    let (proof, argues, prepared, group_stamps, commit_ood, _) = match proving {
        WlfmProving::Held => {
            multilinear_block::block_prove_on_forks_observed::<F, E, H::Sponge, H>(
                block,
                config,
                &mut transcript,
                &openings,
                &[],
                &|g| g,
                &multilinear_block::ArgueDeviation::default(),
                on_group,
            )
        }
        WlfmProving::Streamed => multilinear_block::block_prove_in_order::<F, E, H::Sponge, H>(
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
        ),
    }
    .map_err(|e| format!("{e:?}"))?;
    let phase_b = t_b.elapsed().as_secs_f64();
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
    Ok(WlfmProof {
        proof,
        argues,
        prepared,
        commit_ood,
        public_words,
    })
}

/// `program` executed over `arenas` and its traces filled for `hasher` with
/// every chip in its own table (the W-LFM AIR set is unmerged), the chips held
/// as their records under [`chip_records`].
pub(crate) fn execute_and_fill_unmerged(
    program: &LfmProgram,
    arenas: &[Vec<LfmWord>],
    hasher: HasherKind,
) -> Result<LfmFilled, String> {
    let t = std::time::Instant::now();
    let execution = super::executor::execute(program, arenas, &hasher)
        .map_err(|e| format!("the program does not execute: {e:?}"))?;
    Ok(super::proof::lfm_fill_executed_holding(
        program,
        execution,
        hasher,
        t.elapsed().as_secs_f64(),
        &Vec::new(),
        chip_records(),
    ))
}

/// ★ Executes `program` over `arenas`, fills its traces and proves them.
pub fn prove_wlfm(
    program: &LfmProgram,
    build: &WlfmBuild,
    arenas: &[Vec<LfmWord>],
) -> Result<WlfmProof, String> {
    let filled = execute_and_fill_unmerged(program, arenas, build.artifacts.hasher)?;
    prove_wlfm_filled(build, filled)
}

/// [`prove_wlfm`] held and streamed as `proving` says.
pub fn prove_wlfm_as(
    program: &LfmProgram,
    build: &WlfmBuild,
    arenas: &[Vec<LfmWord>],
    proving: WlfmProving,
) -> Result<WlfmProof, String> {
    let filled = execute_and_fill_unmerged(program, arenas, build.artifacts.hasher)?;
    prove_wlfm_traces_as(build, filled, true, proving)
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
    if wlfm_config_levers(
        artifacts.rate,
        &artifacts.levers(),
        artifacts.rounds,
        &shapes,
    )? != artifacts.config
    {
        return Err("the artifacts' config is not their rate's over their shapes".into());
    }
    let sizes =
        multilinear_block::block_groups(&shapes, artifacts.config.format.stack, wlfm_group_polys())
            .map_err(|e| format!("{e:?}"))?;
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
    let (layouts, domains) =
        stacks(&shapes, &artifacts.sizes, &artifacts.config).map_err(|e| format!("{e:?}"))?;
    check_wlfm_round_form(artifacts, &layouts)?;
    Ok((shapes, layouts, domains))
}

/// ★ Verifies a W-LFM proof against the program's artifacts and the CLAIMED
/// public words: `Ok` exactly when the proof is accepted.
///
/// The statement over the claimed words; the roots block replayed on a fork for
/// `(z, α)`; the `LfmPublic` balance the tables must reach, from the claimed
/// words; then `block_verify_with` with every statement at its AIR's
/// preprocessed count and the prepared checks built from the artifacts.
pub fn verify_wlfm(
    artifacts: &WlfmArtifacts,
    proof: &WlfmProof,
    claimed: &[(u32, LfmWord)],
) -> Result<(), String> {
    verify_wlfm_with(artifacts, proof, claimed, false, VerifierChecks::ALL)
}

/// [`verify_wlfm`] with the prepared openings skipped or the batched argue's
/// checks weakened — a mutation: a test shows each check is what refuses its
/// forgery. Production passes `false` and [`VerifierChecks::ALL`].
pub(crate) fn verify_wlfm_with(
    artifacts: &WlfmArtifacts,
    proof: &WlfmProof,
    claimed: &[(u32, LfmWord)],
    skip_prepared: bool,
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
    let statements: Vec<TableStatement<'_, F, E>> = table_layouts
        .iter()
        .zip(&artifacts.counts)
        .enumerate()
        .map(|(t, (layout, &count))| match artifacts.prep {
            WlfmPrep::Stacked => layout.statement_with_prepared_prefix(count),
            // The verifier's own columns: their count is the AIR's
            // (`check_evaluated`), and each is checked at the table's point.
            WlfmPrep::Evaluated | WlfmPrep::Digested | WlfmPrep::EvaluatedBound => {
                layout.statement_with_preprocessed(&artifacts.evaluated[t])
            }
        })
        .collect();
    let checks_of: Vec<BlockPreparedCheck<'_, F>> = artifacts
        .stacks
        .iter()
        .map(|s| BlockPreparedCheck {
            group: s.group,
            tables: s.tables.clone(),
            roots: &s.roots,
            layout: &s.layout,
            domain: &s.domain,
        })
        .collect();
    let derived = artifacts.derived_roots();
    with_wlfm_hash!(artifacts.family, |H| verify_block_under::<H>(
        artifacts,
        proof,
        claimed,
        &derived,
        &checks_of,
        &statements,
        &layouts,
        &domains,
        skip_prepared,
        checks,
        &mut |_, _| {},
    ))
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
    with_wlfm_hash!(artifacts.family, |H| verify_block_under::<H>(
        artifacts,
        proof,
        claimed,
        &[],
        &[],
        &statements,
        &layouts,
        &domains,
        false,
        VerifierChecks::ALL,
        &mut |t, reduced| {
            if let Some(slot) = seen.get_mut(t) {
                *slot = Some(reduced.clone());
            }
        },
    ))?;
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

/// [`verify_wlfm_with`]'s block check under the family's hash `H`: the
/// statement under its tag, the balance the claimed words owe, then the block
/// verifier.
#[allow(clippy::too_many_arguments)]
fn verify_block_under<H: WhirHash>(
    artifacts: &WlfmArtifacts,
    proof: &WlfmProof,
    claimed: &[(u32, LfmWord)],
    derived: &[Commitment],
    checks_of: &[BlockPreparedCheck<'_, F>],
    statements: &[TableStatement<'_, F, E>],
    layouts: &[StackedLayout],
    domains: &[Domain<F>],
    skip_prepared: bool,
    checks: VerifierChecks,
    observe: &mut dyn FnMut(usize, &multilinear::claim_reduce::ReducedClaim<E>),
) -> Result<(), String> {
    let mut transcript = H::sponge();
    absorb_wlfm_statement_for(
        artifacts.family,
        &mut transcript,
        &artifacts.program_id,
        claimed,
    );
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
    multilinear_block::block_verify_observed::<F, E, H::Sponge, H>(
        &proof.proof,
        &proof.commit_ood,
        &proof.argues,
        &proof.prepared,
        checks_of,
        statements,
        layouts,
        domains,
        &artifacts.sizes,
        &expected,
        &artifacts.config,
        &mut transcript,
        skip_prepared,
        checks,
        None,
        observe,
    )
    .map_err(|e| format!("{e:?}"))
}

// ============================ the AIR set helpers ===========================

/// ⛔ The chip sets a W-LFM program may carry: the WHIR recursion programs'
/// chips with no keccak family, no BLAKE3 family and no `BITWISE`.
///
/// The families carry FIXED preprocessed tables (`KECCAK_RC`, `BITWISE`) and a
/// chip with none at all (`KECCAK_RND`); none of that has a route through the
/// prepared stack here, so a program that instantiates them is refused rather
/// than proved with columns nothing binds.
pub fn check_chip_set(chip_set: ChipSet) -> Result<(), String> {
    if chip_set.keccak || chip_set.blake3 || chip_set.bitwise {
        return Err(format!(
            "a W-LFM program carries the WHIR recursion chip set (no keccak, no BLAKE3, no \
             BITWISE), and this one is {chip_set:?}"
        ));
    }
    Ok(())
}

/// The W-LFM AIR set: the program's chips, unmerged, with NO STARK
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
pub fn whir_lfm_airs(
    hasher: HasherKind,
    chip_set: ChipSet,
    hash_chunks: usize,
    options: &ProofOptions,
) -> LfmAirs {
    let zero = [[0u8; 32]; NUM_LFM_CHIPS];
    LfmAirs::new_chunked(&zero, &[], options, 0, hasher, chip_set).with_hash_tail(
        &vec![[0u8; 32]; hash_chunks.max(1)],
        options,
        hasher,
    )
}

/// Each table's preprocessed prefix as the program commits it, in
/// `LfmAirs::air_refs` order for the WHIR recursion chip set: the five ALU
/// groups, `LFM_HASH` (one group, or one per chunk), `LANES`, `HINT`,
/// `PUBLIC` and the fixed `RANGE` group.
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
    if program.hash_chunk_count() > 1 {
        out.extend(
            (0..program.hash_chunk_count()).map(|c| Cow::Owned(program.hash_chunk_group(c))),
        );
    } else {
        out.push(Cow::Borrowed(&g.hash));
    }
    out.push(Cow::Borrowed(&g.lanes));
    out.push(Cow::Borrowed(&g.hint));
    out.push(Cow::Borrowed(&g.public));
    out.push(Cow::Owned(range_group()));
    out
}

/// Where each of [`program_prep_groups`]' groups starts in its chip's rows,
/// in their order: `(chip, first row)`, `None` for the fixed range group
/// (an `LFM_HASH` chunk starts where its split puts it, every other group
/// at its chip's first row).
fn prep_group_origins(program: &LfmProgram) -> Vec<(Option<usize>, usize)> {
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
    let count = program.hash_chunk_count();
    if count > 1 {
        let rows = program.groups.hash.real_rows;
        out.extend((0..count).map(|c| {
            (
                Some(chip::HASH),
                program.hash_chunking.chunk_range(rows, c).start,
            )
        }));
    } else {
        out.push((Some(chip::HASH), 0));
    }
    out.extend([chip::LANES, chip::HINT, chip::PUBLIC].map(|c| (Some(c), 0)));
    out.push((None, 0));
    out
}

/// `LAMBDA_VM_LEVELS_OVERLAP_PLANNED`: a W-LFM prove whose prepared stacks are
/// retired (phase B's overlap otherwise off, [`phase_b_overlap`]) opens each
/// group beside the next group's argue where the plan says the card holds both
/// ([`multilinear_block::BlockCommitted::with_phase_b_overlap_planned`]), and
/// alone where it does not. The overlap moves no byte. Only the W-LFM prover
/// (the levels') reads it; the base's block prover never sets it. On by
/// default; only `0` turns it off. Read once a process.
pub const OVERLAP_PLANNED_ENV: &str = "LAMBDA_VM_LEVELS_OVERLAP_PLANNED";

thread_local! {
    /// A test's [`overlap_planned`] on this thread.
    static OVERLAP_PLANNED_FOR_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// A test's phase-B faults on this thread's streamed proves.
    static OVERLAP_FAULTS_FOR_TEST: std::cell::Cell<multilinear_block::OverlapFaults> =
        std::cell::Cell::new(multilinear_block::OverlapFaults::default());
}

/// Tests only: [`overlap_planned`] forced on this thread (`None` restores the
/// knob).
#[doc(hidden)]
pub fn set_overlap_planned_for_test(on: Option<bool>) {
    OVERLAP_PLANNED_FOR_TEST.with(|c| c.set(on));
}

/// Whether [`OVERLAP_PLANNED_ENV`] is on (or this thread's test override).
pub fn overlap_planned() -> bool {
    if let Some(on) = OVERLAP_PLANNED_FOR_TEST.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !super::wlfm_knobs::knob_word_off(
            super::wlfm_knobs::env_word(OVERLAP_PLANNED_ENV).as_deref(),
        )
    })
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

/// `LAMBDA_VM_LEVELS_UPLOAD_ONCE` (on unless `0`): a W-LFM prove whose prepared stacks are
/// retired puts each one's columns on the card once, at its revive, and both
/// the revive and the prepared opening read them there
/// ([`multilinear_block::BlockCommitted::with_prepared_upload_once`]), where
/// today the revive copies them in for its encode and the opening copies them
/// in again for its message. Planned per group against the card's ledger, two
/// copies where the plan or the card says no. The same proof. Only the W-LFM
/// prover (the levels') reads it; the base's block prover never sets it. On by
/// default; only `0` turns it off. Read once a process.
/// [`UPLOAD_ONCE_ENV`]'s word: on unless it is `0`.
pub fn upload_once_word(word: Option<&str>) -> bool {
    !super::wlfm_knobs::knob_word_off(word)
}

/// [`OVERLAP_RESIDENT_ENV`]'s word: on unless it is `0`.
pub fn overlap_resident_word(word: Option<&str>) -> bool {
    !super::wlfm_knobs::knob_word_off(word)
}

pub const UPLOAD_ONCE_ENV: &str = "LAMBDA_VM_LEVELS_UPLOAD_ONCE";

thread_local! {
    /// A test's [`upload_once`] on this thread.
    static UPLOAD_ONCE_FOR_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Tests only: [`upload_once`] forced on this thread (`None` restores the
/// knob).
#[doc(hidden)]
pub fn set_upload_once_for_test(on: Option<bool>) {
    UPLOAD_ONCE_FOR_TEST.with(|c| c.set(on));
}

/// Whether [`UPLOAD_ONCE_ENV`] is on, as it is unless `0` (or this thread's
/// test override).
pub fn upload_once() -> bool {
    if let Some(on) = UPLOAD_ONCE_FOR_TEST.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| upload_once_word(super::wlfm_knobs::env_word(UPLOAD_ONCE_ENV).as_deref()))
}

/// `LAMBDA_VM_LEVELS_OVERLAP_RESIDENT` (on unless `0`): under
/// [`UPLOAD_ONCE_ENV`], phase B's planned overlap prices a retired prepared
/// stack's revive as the upload once makes it (its store and a revive over
/// resident columns, no codeword on coset leaves) rather than as a revive that
/// copies and encodes whole codewords
/// ([`multilinear_block::BlockCommitted::with_overlap_priced_resident`]), and
/// when it admits a group's openings beside the next argue on that price it
/// takes the store's promise then, so the store goes up into it and the
/// ledger cannot refuse it later (a refused promise opens the group alone).
/// Only the plan and the store's promise move. Nothing without the upload
/// once. The same proof. Only the W-LFM prover reads it. On by default,
/// together with [`OVERLAP_NEXT_COLUMNS_ENV`]: that term alone makes the
/// plan honest at the cost of an overlap this price wins back. Only `0` turns
/// it off. Read once a process.
pub const OVERLAP_RESIDENT_ENV: &str = "LAMBDA_VM_LEVELS_OVERLAP_RESIDENT";

thread_local! {
    /// A test's [`overlap_resident`] on this thread.
    static OVERLAP_RESIDENT_FOR_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Tests only: [`overlap_resident`] forced on this thread (`None` restores
/// the knob).
#[doc(hidden)]
pub fn set_overlap_resident_for_test(on: Option<bool>) {
    OVERLAP_RESIDENT_FOR_TEST.with(|c| c.set(on));
}

/// Whether [`OVERLAP_RESIDENT_ENV`] is on (or this thread's test override).
pub fn overlap_resident() -> bool {
    if let Some(on) = OVERLAP_RESIDENT_FOR_TEST.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        overlap_resident_word(super::wlfm_knobs::env_word(OVERLAP_RESIDENT_ENV).as_deref())
    })
}

/// `LAMBDA_VM_LEVELS_NARROW_STORE` (on unless `0`): under [`UPLOAD_ONCE_ENV`],
/// each retired prepared stack's store crosses the bus at the bytes its words
/// need, packed on the host a run of one height at a time and widened into the
/// same words at the same places on the card
/// ([`multilinear_block::BlockCommitted::with_prepared_store_narrow`]), where
/// the wide upload crosses at 8 bytes a cell. The same proof. Only the W-LFM
/// prover reads it, once a process.
pub const NARROW_STORE_ENV: &str = "LAMBDA_VM_LEVELS_NARROW_STORE";

/// [`NARROW_STORE_ENV`]'s word: on unless it is `0` after trimming.
pub fn narrow_store_word(word: Option<&str>) -> bool {
    !super::wlfm_knobs::knob_word_off(word)
}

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
    *ON.get_or_init(|| narrow_store_word(super::wlfm_knobs::env_word(NARROW_STORE_ENV).as_deref()))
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
        narrow_commit_mode_word(super::wlfm_knobs::env_word(NARROW_COMMIT_ENV).as_deref()) == 2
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
    *ON.get_or_init(|| {
        narrow_commit_word(super::wlfm_knobs::env_word(NARROW_COMMIT_ENV).as_deref())
    })
}

/// `LAMBDA_VM_LEVELS_OVERLAP_NEXT_COLUMNS` (on unless `0`): phase B's planned
/// overlap adds the next group's columns to a transition's need when they are
/// not on the card yet
/// ([`multilinear_block::BlockCommitted::with_overlap_next_columns_priced`]).
/// Over retired stacks they go up at that group's own turn, after the plan and
/// before the openings start beside its argue, so neither the ledger nor the
/// commit's growth the plan reads holds them. Only the plan moves: a group
/// whose openings no longer fit beside them opens alone. The same proof. Only
/// the W-LFM prover reads it. On by default; only `0` turns it off (today's
/// plan, which covers them with its slack). Read once a process.
pub const OVERLAP_NEXT_COLUMNS_ENV: &str = "LAMBDA_VM_LEVELS_OVERLAP_NEXT_COLUMNS";

/// [`OVERLAP_NEXT_COLUMNS_ENV`]'s word: on unless it is `0`.
pub fn overlap_next_columns_word(word: Option<&str>) -> bool {
    !super::wlfm_knobs::knob_word_off(word)
}

thread_local! {
    /// A test's [`overlap_next_columns`] on this thread.
    static OVERLAP_NEXT_COLUMNS_FOR_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Tests only: [`overlap_next_columns`] forced on this thread (`None`
/// restores the knob).
#[doc(hidden)]
pub fn set_overlap_next_columns_for_test(on: Option<bool>) {
    OVERLAP_NEXT_COLUMNS_FOR_TEST.with(|c| c.set(on));
}

/// Whether [`OVERLAP_NEXT_COLUMNS_ENV`] is on, as it is unless `0` (or this
/// thread's test override).
pub fn overlap_next_columns() -> bool {
    if let Some(on) = OVERLAP_NEXT_COLUMNS_FOR_TEST.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        overlap_next_columns_word(super::wlfm_knobs::env_word(OVERLAP_NEXT_COLUMNS_ENV).as_deref())
    })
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
    *ON.get_or_init(|| {
        super::wlfm_knobs::knob_word_on(super::wlfm_knobs::env_word(PREPARE_PAR_ENV).as_deref())
    })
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
    *ON.get_or_init(|| {
        !super::wlfm_knobs::knob_word_off(
            super::wlfm_knobs::env_word(PREPARE_PARALLEL_ENV).as_deref(),
        )
    })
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
    WORD.get_or_init(|| {
        super::wlfm_knobs::knob_word_two_card(
            super::wlfm_knobs::env_word(COLUMNS_TILED_ENV).as_deref(),
        )
    })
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
    *ON.get_or_init(|| {
        super::wlfm_knobs::knob_word_on(
            super::wlfm_knobs::env_word(BUILDER_WHOLE_POOL_ENV).as_deref(),
        )
    })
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

/// A TEST-ONLY override of every W-LFM config on this thread: grinding off
/// (a laptop CPU's grind is most of a small proof's time) and, where asked, a
/// smaller query count (so a parent over a child is small enough to prove on a
/// laptop). Applied inside [`wlfm_config`], so the build, the prover, the
/// verifier and the emitter of one test all see the same config, and no
/// production build can reach it.
#[cfg(test)]
pub(crate) mod test_format {
    use std::cell::Cell;
    use std::sync::atomic::{AtomicBool, Ordering};

    use multilinear::whir_chain::{ChainConfig, GrindBits};

    // The ignored card identity runs alone. Its builders run on their own
    // threads, so the stack cap must be visible to the whole test process.
    #[cfg(all(feature = "cuda", feature = "test-security"))]
    static SMALL_CARD_STACK: AtomicBool = AtomicBool::new(false);

    #[cfg(all(feature = "cuda", feature = "test-security"))]
    pub(crate) struct SmallCardStack(bool);

    #[cfg(all(feature = "cuda", feature = "test-security"))]
    impl Drop for SmallCardStack {
        fn drop(&mut self) {
            SMALL_CARD_STACK.store(self.0, Ordering::Relaxed);
        }
    }

    #[cfg(all(feature = "cuda", feature = "test-security"))]
    pub(crate) fn use_small_card_stack() -> SmallCardStack {
        SmallCardStack(SMALL_CARD_STACK.swap(true, Ordering::Relaxed))
    }

    #[cfg(all(feature = "cuda", feature = "test-security"))]
    pub(super) fn small_card_stack() -> bool {
        SMALL_CARD_STACK.load(Ordering::Relaxed)
    }

    thread_local! {
        static UNGROUND: Cell<bool> = const { Cell::new(false) };
        static QUERIES: Cell<Option<usize>> = const { Cell::new(None) };
        static CHUNK_LOG: Cell<Option<u32>> = const { Cell::new(None) };
        static NARROW_CHIPS: Cell<Option<bool>> = const { Cell::new(None) };
        static CHIP_RECORDS: Cell<Option<bool>> = const { Cell::new(None) };
        static LEAN_BESIDE: Cell<Option<bool>> = const { Cell::new(None) };
        static GROUP_POLYS: Cell<Option<usize>> = const { Cell::new(None) };
        static STACK_LOG: Cell<Option<usize>> = const { Cell::new(None) };
    }

    /// The levels driver builds on scoped threads. Tests that use these
    /// options run alone, so the base, those threads and the verifier agree.
    static DRIVER_OPTIONS: AtomicBool = AtomicBool::new(false);

    pub(crate) struct DriverOptions(bool);

    impl Drop for DriverOptions {
        fn drop(&mut self) {
            DRIVER_OPTIONS.store(self.0, Ordering::Relaxed);
        }
    }

    pub(crate) fn set_driver_options() -> DriverOptions {
        DriverOptions(DRIVER_OPTIONS.swap(true, Ordering::Relaxed))
    }

    pub(crate) fn apply_driver_options(mut config: ChainConfig) -> ChainConfig {
        if DRIVER_OPTIONS.load(Ordering::Relaxed) {
            let options = super::ProofOptions::default_test_options();
            config.num_queries = options.fri_number_of_queries;
            config.grind.folding = config.grind.folding.min(options.grinding_factor);
            config.grind.ood = config.grind.ood.min(options.grinding_factor);
            config.grind.query = config.grind.query.min(options.grinding_factor);
        }
        config
    }

    pub(crate) struct StackLog(Option<usize>);

    impl Drop for StackLog {
        fn drop(&mut self) {
            STACK_LOG.with(|c| c.set(self.0));
        }
    }

    /// Every W-LFM build and verify on this thread stacks its columns under a
    /// cap of `2^log` cells until the guard drops.
    pub(crate) fn set_stack_log(log: usize) -> StackLog {
        StackLog(STACK_LOG.with(|c| c.replace(Some(log))))
    }

    /// Every W-LFM build and verify on this thread groups `polys` stacked
    /// polynomials a group until the guard drops.
    pub(crate) struct GroupPolysOverride(Option<usize>);

    impl Drop for GroupPolysOverride {
        fn drop(&mut self) {
            GROUP_POLYS.with(|c| c.set(self.0));
        }
    }

    pub(crate) fn set_group_polys(polys: usize) -> GroupPolysOverride {
        GroupPolysOverride(GROUP_POLYS.with(|c| c.replace(Some(polys))))
    }

    pub(crate) fn group_polys() -> Option<usize> {
        GROUP_POLYS.with(Cell::get)
    }

    /// Every W-LFM build on this thread cuts its chips at `2^log` rows until
    /// the guard drops.
    pub(crate) struct ChunkOverride(Option<u32>);

    impl Drop for ChunkOverride {
        fn drop(&mut self) {
            CHUNK_LOG.with(|c| c.set(self.0));
        }
    }

    pub(crate) fn set_chunk_log(log: u32) -> ChunkOverride {
        ChunkOverride(CHUNK_LOG.with(|c| c.replace(Some(log))))
    }

    pub(super) fn chunk_log() -> Option<u32> {
        CHUNK_LOG.with(Cell::get)
    }

    /// Every W-LFM prove on this thread packs its chips narrow (`Some(true)`)
    /// or not until the guard drops.
    pub(crate) struct NarrowOverride(Option<bool>);

    impl Drop for NarrowOverride {
        fn drop(&mut self) {
            NARROW_CHIPS.with(|c| c.set(self.0));
        }
    }

    pub(crate) fn set_narrow_chips(on: bool) -> NarrowOverride {
        NarrowOverride(NARROW_CHIPS.with(|c| c.replace(Some(on))))
    }

    pub(crate) fn narrow_chips() -> Option<bool> {
        NARROW_CHIPS.with(Cell::get)
    }

    /// Every W-LFM fill on this thread holds its chips as records
    /// (`Some(true)`) or not until the guard drops.
    pub(crate) struct ChipRecordsOverride(Option<bool>);

    impl Drop for ChipRecordsOverride {
        fn drop(&mut self) {
            CHIP_RECORDS.with(|c| c.set(self.0));
        }
    }

    pub(crate) fn set_chip_records(on: bool) -> ChipRecordsOverride {
        ChipRecordsOverride(CHIP_RECORDS.with(|c| c.replace(Some(on))))
    }

    pub(crate) fn chip_records() -> Option<bool> {
        CHIP_RECORDS.with(Cell::get)
    }

    /// Every level run started on this thread fills level 1's lean round
    /// tables beside its execution (`Some(true)`) or not until the guard
    /// drops.
    pub(crate) struct LeanBesideOverride(Option<bool>);

    impl Drop for LeanBesideOverride {
        fn drop(&mut self) {
            LEAN_BESIDE.with(|c| c.set(self.0));
        }
    }

    pub(crate) fn set_lean_beside(on: bool) -> LeanBesideOverride {
        LeanBesideOverride(LEAN_BESIDE.with(|c| c.replace(Some(on))))
    }

    pub(crate) fn lean_beside() -> Option<bool> {
        LEAN_BESIDE.with(Cell::get)
    }

    /// The override, restored when dropped.
    pub(crate) struct Override {
        unground: bool,
        queries: Option<usize>,
    }

    impl Drop for Override {
        fn drop(&mut self) {
            UNGROUND.with(|c| c.set(self.unground));
            QUERIES.with(|c| c.set(self.queries));
        }
    }

    /// Every W-LFM config on this thread ungrinded, and at `queries` queries
    /// when given, until the guard drops.
    pub(crate) fn set(queries: Option<usize>) -> Override {
        Override {
            unground: UNGROUND.with(|c| c.replace(true)),
            queries: QUERIES.with(|c| c.replace(queries)),
        }
    }

    pub(super) fn apply(config: ChainConfig) -> ChainConfig {
        let mut config = apply_driver_options(config);
        let stack_log = STACK_LOG
            .with(Cell::get)
            .or_else(|| DRIVER_OPTIONS.load(Ordering::Relaxed).then_some(15));
        if let Some(log) = stack_log {
            config.format.stack =
                multilinear::whir_chain::StackVars::new(log).expect("test stack cap");
        }
        if UNGROUND.with(Cell::get) {
            config.grind = GrindBits::uniform(0);
        }
        if let Some(q) = QUERIES.with(Cell::get) {
            config.num_queries = q;
        }
        config
    }
}
