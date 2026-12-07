//! Proof parameter fixtures.

use crate::ProofOptions;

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

