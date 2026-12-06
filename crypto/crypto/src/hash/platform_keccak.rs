//! Keccak-256 for the Merkle tree backends and the Fiat-Shamir transcript:
//! software `sha3::Keccak256`, with a finalize counter under the
//! `hash-metrics` feature.

// Host, `hash-metrics` feature ON: `sha3::Keccak256` plus a finalize counter for
// [`crate::hash_metrics`]. The counter is a PURE SIDE EFFECT — every method
// forwards to the inner hasher (byte-identical digest) and is `#[inline(always)]`,
// so no cross-crate call is added over the bare alias.
#[cfg(feature = "hash-metrics")]
mod imp {
    use digest::{
        FixedOutput, FixedOutputReset, HashMarker, Output, OutputSizeUser, Reset, Update,
    };

    /// The `usize` accumulates bytes absorbed for the CURRENT hash, so
    /// `finalize` can report the permutation count (`bytes / 136 + 1`). It resets
    /// to zero on `reset` / `finalize_into_reset`, and `finalize_into` consumes
    /// `self`.
    #[derive(Clone, Default)]
    pub struct PlatformKeccak256(sha3::Keccak256, usize);

    impl HashMarker for PlatformKeccak256 {}

    impl OutputSizeUser for PlatformKeccak256 {
        type OutputSize = digest::typenum::U32;
    }

    impl Update for PlatformKeccak256 {
        #[inline(always)]
        fn update(&mut self, data: &[u8]) {
            // Absorption — the guest's dominant keccak cost (many small
            // `stream_bytes` absorbs), which no finalize counter would see. The
            // running byte total is what lets `finalize` report a permutation
            // count as well.
            self.1 += data.len();
            crate::hash_metrics::count_absorb(data.len());
            Update::update(&mut self.0, data);
        }
    }

    impl FixedOutput for PlatformKeccak256 {
        #[inline(always)]
        fn finalize_into(self, out: &mut Output<Self>) {
            crate::hash_metrics::count_finalize(self.1);
            FixedOutput::finalize_into(self.0, out);
        }
    }

    impl Reset for PlatformKeccak256 {
        #[inline(always)]
        fn reset(&mut self) {
            self.1 = 0;
            Reset::reset(&mut self.0);
        }
    }

    impl FixedOutputReset for PlatformKeccak256 {
        #[inline(always)]
        fn finalize_into_reset(&mut self, out: &mut Output<Self>) {
            crate::hash_metrics::count_finalize(self.1);
            self.1 = 0;
            FixedOutputReset::finalize_into_reset(&mut self.0, out);
        }
    }
}

// Default host build (no `hash-metrics` feature): the plain alias, provably
// unchanged from upstream.
#[cfg(not(feature = "hash-metrics"))]
mod imp {
    pub type PlatformKeccak256 = sha3::Keccak256;
}

pub use imp::PlatformKeccak256;
