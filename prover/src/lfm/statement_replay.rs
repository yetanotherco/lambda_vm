//! Replay the continuation statement and Phase A before the per-table forks. Match
//! `crate::statement` for the domain tag, epoch label and field encoding. Then absorb each AIR's
//! optional preprocessed root and main root before drawing `z` and `α`.
//!
//! Table counts and page ranges fix which commitments the program absorbs. The private-page count
//! fixes the AIR layout. Keep these fields in program text so an arena cannot select a different
//! shape.
//!
//! On the byte path the 30-byte tag leaves the ELF digest unaligned. The whole statement takes
//! `264 + public_output_len + 16·page_ranges` bytes, so the output length determines whether Phase
//! A roots need splicing.

use crate::statement::CONTINUATION_EPOCH_TAG;

use crate::tables::types::FE;

use super::builder::{Ext, Felt, LfmBuilder};
use super::keccak_host::BYTES_PER_HALF;
use super::transcript_replay::TranscriptReplay;

/// Number of counts absorbed by `statement::absorb_statement_with_digest`. Keep it in sync with
/// `statement::NUM_TABLE_KINDS` or subsequent challenges diverge. The host/machine transcript
/// differential and its fixed-size fixture check this.
pub const NUM_TABLE_COUNTS: usize = 23;

/// The shape-static half of the statement — emitted as program constants.
#[derive(Debug, Clone)]
pub struct EpochStatementShape {
    /// Length of the public output in bytes. Shape-static: it fixes how many
    /// arena halves the program reads.
    pub public_output_len: usize,
    /// The absorbed counts, in `TableCounts` declaration order: the fourteen
    /// split-table chunk counts, then BLAKE3's 0-or-1.
    pub table_counts: [u64; NUM_TABLE_COUNTS],
    pub num_private_input_pages: u64,
    pub fri_final_poly_log_degree: u8,
    /// `(base, count)` per runtime page range.
    pub page_ranges: Vec<(u64, u64)>,
    /// Whether this is the run's final epoch. Shape-static for the same reason
    /// the counts are: it decides whether HALT is in the epoch's AIR set, so it
    /// fixes how many sub-proofs Phase A absorbs. The host appends it as the
    /// statement's LAST byte.
    pub is_final: bool,
}

impl EpochStatementShape {
    /// Total bytes the statement absorbs — the emitter's own accounting, so a
    /// test can pin the resulting misalignment instead of trusting prose.
    pub fn byte_len(&self) -> usize {
        CONTINUATION_EPOCH_TAG.len()
            + 32
            + 8
            + self.public_output_len
            + 8 * NUM_TABLE_COUNTS
            + 8
            + 1
            + 8
            + 16 * self.page_ranges.len()
            + 8
            + 1
    }
}

/// The per-proof half of the statement — arena halves, four bytes each,
/// little-endian, in absorb order.
pub struct EpochStatementVars<'a> {
    /// The 32-byte ELF digest: 8 halves.
    pub elf_digest: &'a [Felt],
    /// Arena halves holding the public output, rounded up to a full half.
    pub public_output: &'a [Felt],
    /// The `u64` epoch label, little-endian: `[low32, high32]`.
    pub epoch_label: &'a [Felt],
}

/// Match `statement::absorb_statement_with_digest` byte for byte and call for call. The algebraic
/// transcript prefixes each call with its length. Statement scalars use little-endian bytes, so
/// their stored halves need only cursor alignment.
pub fn absorb_epoch_statement(
    t: &mut TranscriptReplay,
    shape: &EpochStatementShape,
    vars: &EpochStatementVars,
) {
    assert_eq!(
        vars.public_output.len(),
        shape.public_output_len.div_ceil(BYTES_PER_HALF),
        "public_output halves must match the declared length"
    );
    assert_eq!(vars.elf_digest.len(), 8, "the ELF digest is 32 bytes");
    assert_eq!(vars.epoch_label.len(), 2, "the epoch label is one u64");

    t.append_const_bytes(CONTINUATION_EPOCH_TAG);
    t.append_halves_misaligned(vars.elf_digest);
    t.append_const_bytes(&(shape.public_output_len as u64).to_le_bytes());
    // Byte-granular on purpose. `public_output` is collected one byte per COMMIT
    // operation (`trace_builder`), so an epoch's length is whatever the workload
    // produced — nothing aligns it, and the trailing half must be masked rather
    // than absorbed whole.
    t.append_bytes_misaligned(vars.public_output, shape.public_output_len);

    // Keep one append per host call. The algebraic transcript prefixes each call with its own
    // length, so coalescing constants changes every downstream challenge.
    for count in shape.table_counts {
        t.append_const_bytes(&count.to_le_bytes());
    }
    t.append_const_bytes(&shape.num_private_input_pages.to_le_bytes());
    // A single byte, no endianness concern — and its own call.
    t.append_const_bytes(&[shape.fri_final_poly_log_degree]);
    t.append_const_bytes(&(shape.page_ranges.len() as u64).to_le_bytes());
    for (base, count) in &shape.page_ranges {
        t.append_const_bytes(&base.to_le_bytes());
        t.append_const_bytes(&count.to_le_bytes());
    }

    // Continuation epochs bind their position, then their role (replay
    // protection). One call each, matching the host's two `append_bytes`.
    t.append_halves_misaligned(vars.epoch_label);
    t.append_const_bytes(&[u8::from(shape.is_final)]);
}

/// Production takes the root from the AIR. Embed roots fixed by proof options and supply per-proof
/// roots as cells whose derivation or binding the caller verifies.
pub enum PhaseAPreprocessed<'a> {
    /// Program text — 32 literal bytes, absorbed with no arithmetic at all.
    Constant(&'a [u8; 32]),
    /// Cells: eight `u32` halves, derived in-machine or read from the arena.
    Cells(&'a [Felt]),
}

/// One sub-proof's Phase-A commitments, as arena halves (8 per 32-byte root).
pub struct PhaseATable<'a> {
    /// Present exactly when the air is preprocessed — the verifier absorbs the
    /// precomputed commitment only then.
    pub preprocessed_root: Option<PhaseAPreprocessed<'a>>,
    pub main_root: &'a [Felt],
}

/// Absorb the configured root representation. Byte halves enter the byte stream directly; the four
/// algebraic felts pack into one digest cell.
fn absorb_root_felts(b: &mut LfmBuilder, t: &mut TranscriptReplay, felts: &[Felt]) {
    // Four felts per digest cell: two `u32` halves each on a byte hash, the four
    // Goldilocks felts themselves on an algebraic one.
    let words = super::edsl::digest_words(b);
    assert_eq!(
        felts.len(),
        4 * words as usize,
        "a commitment is one root's felts"
    );
    if words == 1 {
        let cell = b.pack_word([felts[0], felts[1], felts[2], felts[3]]);
        t.append_root_cells(b, &[cell]);
    } else {
        t.append_halves_misaligned(felts);
    }
}

/// Match `crate::replay_transcript_phase_a_view`. Absorb each AIR's optional preprocessed root,
/// then its main root, and finally draw `z` followed by `α`. The statement's byte cursor determines
/// whether a root needs splicing.
pub fn replay_phase_a(
    t: &mut TranscriptReplay,
    b: &mut LfmBuilder,
    tables: &[PhaseATable],
) -> (Ext, Ext) {
    for table in tables {
        match &table.preprocessed_root {
            Some(PhaseAPreprocessed::Constant(bytes)) => t.append_const_bytes(&bytes[..]),
            Some(PhaseAPreprocessed::Cells(prep)) => absorb_root_felts(b, t, prep),
            None => {}
        }
        absorb_root_felts(b, t, table.main_root);
    }
    let z = t.sample_ext(b);
    let alpha = t.sample_ext(b);
    (z, alpha)
}

/// The domain the commitment-time point `z0` must avoid, as the leg's shape:
/// the largest trace domain (`log2`) and the largest LDE coset over a bound
/// proof's sub-proofs, and their one coset offset
/// (`stark::commit_ood::point_domain`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CommitOodDomain {
    pub log2_trace_length: u32,
    pub log2_lde_length: u32,
    pub coset_offset: FE,
}

impl CommitOodDomain {
    /// From each sub-proof's `(log2 trace length, log2 blowup, coset offset)`.
    /// Panics on sub-proofs with different offsets, which the host verifier
    /// refuses (emit-time shape, never proof data).
    pub fn over(tables: impl IntoIterator<Item = (u32, u32, FE)>) -> Self {
        let mut out: Option<Self> = None;
        for (log2_trace_length, log2_blowup, coset_offset) in tables {
            let log2_lde_length = log2_trace_length + log2_blowup;
            out = Some(match out {
                None => Self {
                    log2_trace_length,
                    log2_lde_length,
                    coset_offset,
                },
                Some(d) => {
                    assert_eq!(
                        d.coset_offset, coset_offset,
                        "a bound proof's sub-proofs share one coset offset"
                    );
                    Self {
                        log2_trace_length: d.log2_trace_length.max(log2_trace_length),
                        log2_lde_length: d.log2_lde_length.max(log2_lde_length),
                        coset_offset,
                    }
                }
            });
        }
        out.expect("a bound proof has a sub-proof")
    }
}

/// [`replay_phase_a`] for a bound proof (`stark::commit_ood`): the roots, then
/// `z0` (asserted outside `domain`), then every answer, then `z` and `α`.
/// Returns `(z, α, z0)`. `answers` are the cells the per-table legs then
/// fold, so the walk cannot read a value Phase A did not absorb.
pub fn replay_phase_a_answered(
    t: &mut TranscriptReplay,
    b: &mut LfmBuilder,
    tables: &[PhaseATable],
    answers: &[Ext],
    domain: CommitOodDomain,
) -> (Ext, Ext, Ext) {
    for table in tables {
        match &table.preprocessed_root {
            Some(PhaseAPreprocessed::Constant(bytes)) => t.append_const_bytes(&bytes[..]),
            Some(PhaseAPreprocessed::Cells(prep)) => absorb_root_felts(b, t, prep),
            None => {}
        }
        absorb_root_felts(b, t, table.main_root);
    }
    let z0 = t.sample_ext(b);
    super::epoch::assert_z_outside_domains_raw(
        b,
        z0,
        domain.log2_trace_length,
        domain.log2_lde_length - domain.log2_trace_length,
        domain.coset_offset,
    );
    for answer in answers {
        super::epoch::append_ext_cell(b, t, *answer);
    }
    let z = t.sample_ext(b);
    let alpha = t.sample_ext(b);
    (z, alpha, z0)
}
