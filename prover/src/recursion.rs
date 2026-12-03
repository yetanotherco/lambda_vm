//! Program identity helpers and proof parameter fixtures.

use crypto::hash::platform_keccak::PlatformKeccak256 as Keccak256;
use digest::Digest;
use executor::elf::Elf;

use crate::statement::elf_digest;
use crate::tables::trace_builder::Traces;
use crate::{Commitment, Error, ProofOptions};

/// Proof options for the small LFM fixture (blowup 2, one query).
pub const MIN_PROOF_OPTIONS: ProofOptions = ProofOptions {
    blowup_factor: 2,
    fri_number_of_queries: 1,
    coset_offset: 3,
    grinding_factor: 1,
    fri_final_poly_log_degree: 7,
    // Keep the fixture's original layout.
    format: stark::proof::options::ProofFormat::LEGACY,
};

/// Parameter fixtures shared by the format and wrap tests.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Preset {
    /// Blowup=2, 1 query ([`MIN_PROOF_OPTIONS`]) — insecure, diagnostics only.
    Min,
    /// Blowup=2, 219 queries — 128-bit, realistic base-layer shape (low
    /// blowup, high query count; final wrap uses high blowup instead).
    Blowup2,
    /// Blowup=4, 110 queries — the other realistic base-layer point.
    Blowup4,
    /// Blowup=8, 73 queries — 128-bit, final-wrap-style parameters.
    Blowup8,
}

#[cfg(test)]
impl Preset {
    /// Every preset, for name→preset lookups (e.g. the blob-dump test's
    /// `RECURSION_DUMP_PRESET`). Keep in sync with the enum.
    pub const ALL: [Preset; 4] = [
        Preset::Min,
        Preset::Blowup2,
        Preset::Blowup4,
        Preset::Blowup8,
    ];

    /// The fixed `ProofOptions` this preset's guest verifies with.
    ///
    /// ★ Always the LEGACY proof format ([`ProofFormat::LEGACY`](stark::proof::options::ProofFormat::LEGACY)),
    /// stamped explicitly: the RV64 guest's archived verifier is
    /// not threaded with the ZF format levers, so its presets name the format
    /// it was built for instead of inheriting the process's production format
    /// ([`crate::zf_format::ZfFormat::DEFAULT`]).
    pub fn options(&self) -> ProofOptions {
        let mut options = match self {
            Preset::Min => MIN_PROOF_OPTIONS,
            Preset::Blowup2 => crate::GoldilocksCubicProofOptions::with_blowup(2)
                .expect("blowup=2 is always valid"),
            Preset::Blowup4 => crate::GoldilocksCubicProofOptions::with_blowup(4)
                .expect("blowup=4 is always valid"),
            Preset::Blowup8 => crate::GoldilocksCubicProofOptions::with_blowup(8)
                .expect("blowup=8 is always valid"),
        };
        options.format = stark::proof::options::ProofFormat::LEGACY;
        options
    }
}

/// Precompute the DECODE and ELF-data-page preprocessed roots for `elf_bytes`
/// under `opts` — the values the guest receives via private input instead of
/// recomputing in-VM, and the values [`expected_program_id`] recomputes
/// natively. Selection matches the verifier's page construction: every ELF
/// data page (`init_values.is_some()`), keyed by `page_base`; zero-init pages
/// use a compile-time constant and are never listed.
pub fn precomputed_commitments(
    elf_bytes: &[u8],
    opts: &ProofOptions,
) -> Result<(Commitment, Vec<(u64, Commitment)>), Error> {
    let elf = Elf::load(elf_bytes).map_err(|e| Error::ElfLoad(format!("{e}")))?;
    let decode_commitment = crate::tables::decode::commitment_from_elf(&elf, opts)
        .map_err(|e| Error::Recursion(format!("DECODE commitment from ELF: {e}")))?;
    let page_commitments: Vec<(u64, Commitment)> = Traces::page_configs_from_elf(&elf)
        .iter()
        .filter(|c| c.init_values.is_some())
        .map(|c| {
            (
                c.page_base,
                crate::tables::page::compute_precomputed_commitment(c, opts),
            )
        })
        .collect();
    Ok((decode_commitment, page_commitments))
}

/// Domain tag for [`program_id`].
/// Domain tag for the attestation's program id.
///
/// `pub(crate)` so the LFM emitter binds the same literal instead of
/// duplicating it — the precedent `CONTINUATION_EPOCH_TAG` set in R1e. 22 bytes,
/// so it is `≡ 2 (mod 4)` and every machine value folded after it is spliced.
pub(crate) const PROGRAM_ID_TAG: &[u8] = b"LAMBDAVM_PROGRAM_ID_V1";

/// [`program_id`] from a precomputed ELF digest and entry point — the guest
/// path, sharing one full-ELF Keccak pass with the verify-side statement
/// absorb (see [`verify_and_attest_blob`]).
pub fn program_id_from_digest(
    elf_digest: &[u8; 32],
    pc_start: u64,
    decode_commitment: &Commitment,
    page_commitments: &[(u64, Commitment)],
) -> [u8; 32] {
    let mut pages = page_commitments.to_vec();
    pages.sort_by_key(|(base, _)| *base);

    let mut h = Keccak256::new();
    h.update(PROGRAM_ID_TAG);
    h.update(elf_digest);
    h.update(pc_start.to_le_bytes());
    h.update(decode_commitment);
    h.update((pages.len() as u64).to_le_bytes());
    for (base, c) in &pages {
        h.update(base.to_le_bytes());
        h.update(c);
    }
    h.finalize().into()
}

/// Canonical program identity: a fold of the full ELF digest, entry point, and
/// the supplied DECODE / ELF-data-page roots (folded in ascending `page_base`
/// order). Folding the roots in makes a supplied-root substitution yield a
/// different ID than an honest native recomputation.
///
/// `decode_commitment` needs no length prefix: [`Commitment`] is a fixed-size
/// `[u8; COMMITMENT_SIZE]`, so its boundary in the hash input is unambiguous.
/// Pages are self-delimiting too (count-prefixed, each entry a fixed
/// `u64` base + fixed-size `Commitment`).
pub fn program_id(
    elf_bytes: &[u8],
    pc_start: u64,
    decode_commitment: &Commitment,
    page_commitments: &[(u64, Commitment)],
) -> [u8; 32] {
    program_id_from_digest(
        &elf_digest(elf_bytes),
        pc_start,
        decode_commitment,
        page_commitments,
    )
}

/// [`program_id`] with `pc_start` taken from `elf_bytes`' entry point.
pub fn program_id_from_elf(
    elf_bytes: &[u8],
    decode_commitment: &Commitment,
    page_commitments: &[(u64, Commitment)],
) -> Result<[u8; 32], Error> {
    let elf = Elf::load(elf_bytes).map_err(|e| Error::ElfLoad(format!("{e}")))?;
    Ok(program_id(
        elf_bytes,
        elf.entry_point,
        decode_commitment,
        page_commitments,
    ))
}
