use crate::fiat_shamir::is_transcript::{IsStarkTranscript, IsTranscript};
use crate::fiat_shamir::transcript_hash::{
    Blake3TranscriptHash, KeccakTranscriptHash, TranscriptHash,
};

use core::marker::PhantomData;
use digest::Digest;
use math::{
    field::{
        element::FieldElement,
        traits::{HasDefaultTranscript, IsField, IsSubFieldOf},
    },
    traits::AsBytes,
};

/// Bytes produced by one Keccak squeeze; the duplex output buffer holds this
/// many bytes and hands them out `8` at a time (`SQUEEZE_LEN / 8` u64 candidates
/// per squeeze).
const SQUEEZE_LEN: usize = 32;

/// Bytes in a field element, for the window alignment the counter reports.
#[cfg(feature = "hash-metrics")]
const FELT_BYTES: usize = 8;

/// Fiat–Shamir transcript over the hash named by `T`, defaulting to
/// [`KeccakTranscriptHash`]. Buffer squeeze output so one digest supplies
/// several 64-bit rejection-sampling candidates.
pub struct DefaultTranscript<F: HasDefaultTranscript, T: TranscriptHash = KeccakTranscriptHash> {
    hasher: T::Digest,
    /// Duplex output buffer: bytes squeezed from the sponge, consumed 8 at a
    /// time by field/`u64` sampling. Positions `[out_pos, SQUEEZE_LEN)` are the
    /// bytes not yet handed out; `out_pos == SQUEEZE_LEN` means "empty, squeeze
    /// to refill". Absorbing new data invalidates it (see `append_bytes`) so a
    /// squeeze can never reflect input appended after it was produced.
    out_buf: [u8; SQUEEZE_LEN],
    out_pos: usize,
    /// Byte offset in the squeeze window. The in-guest verifier reads eight-byte
    /// felts, so an unaligned absorb can straddle two. Count such absorbs after
    /// the statement, where its padding promises alignment.
    ///
    /// A squeeze resets the window and reabsorbs `SQUEEZE_LEN` bytes. `state()`
    /// finalizes a clone and leaves the offset alone. Keep the offset behind the
    /// metrics feature so normal absorbs do no counting work.
    #[cfg(feature = "hash-metrics")]
    window: usize,
    /// Whether `mark_statement_end` has enabled alignment counting.
    /// Statement fields may be unaligned. Counting only later absorbs measures
    /// whether the challenge schedule stays aligned after the statement.
    /// Transcripts that never mark have no post-statement counts.
    #[cfg(feature = "hash-metrics")]
    counting: bool,
    phantom: PhantomData<(F, T)>,
}

impl<F: HasDefaultTranscript, T: TranscriptHash> Clone for DefaultTranscript<F, T> {
    fn clone(&self) -> Self {
        Self {
            hasher: self.hasher.clone(),
            out_buf: self.out_buf,
            out_pos: self.out_pos,
            // The window travels with the clone: a fork replays the same stream
            // from the same offset, so its absorbs are aligned exactly when the
            // original's are.
            #[cfg(feature = "hash-metrics")]
            window: self.window,
            // …and so does the mark. A replay of a stream that is past its
            // statement is past it too — the `owed` fork is exactly that.
            #[cfg(feature = "hash-metrics")]
            counting: self.counting,
            phantom: PhantomData,
        }
    }
}

impl<F, T> DefaultTranscript<F, T>
where
    F: HasDefaultTranscript,
    T: TranscriptHash,
    FieldElement<F>: AsBytes,
{
    pub fn new(data: &[u8]) -> Self {
        let mut res = Self {
            hasher: T::Digest::new(),
            out_buf: [0u8; SQUEEZE_LEN],
            // Empty: the first sample forces a squeeze.
            out_pos: SQUEEZE_LEN,
            #[cfg(feature = "hash-metrics")]
            window: 0,
            #[cfg(feature = "hash-metrics")]
            counting: false,
            phantom: PhantomData,
        };
        // The seed goes through `append_bytes`, so a non-empty one advances the
        // window like any other absorb — which is why the WHIR byte gate's own
        // first window, 13 seed bytes then a root, is NOT aligned.
        res.append_bytes(data);
        res
    }

    /// A transcript whose sponge is `hasher` as it stands, output buffer empty:
    /// the state `new` reaches after absorbing the bytes `hasher` holds. The
    /// caller vouches for `hasher`'s state (a test resuming from a prefix it
    /// hashed itself): it is never to be built from proof data.
    pub fn from_hasher(hasher: T::Digest) -> Self {
        Self {
            hasher,
            out_buf: [0u8; SQUEEZE_LEN],
            out_pos: SQUEEZE_LEN,
            #[cfg(feature = "hash-metrics")]
            window: 0,
            #[cfg(feature = "hash-metrics")]
            counting: false,
            phantom: PhantomData,
        }
    }

    /// Finalize and advance the hash chain by reabsorbing the returned bytes in
    /// the same order, selected by [`TranscriptHash::REVERSES_SQUEEZE`].
    /// Invalidate the buffer so a later buffered draw cannot reuse bytes from
    /// before this squeeze.
    pub fn sample(&mut self) -> [u8; 32] {
        let _sponge = math::opcount::sponge();
        math::opcount::hit(math::opcount::k::SQUEEZES);
        // ★ Hash-agnostic, and deliberately here rather than inside a digest:
        // a counter that lives in keccak reads ZERO for an algebraic
        // transcript, which is indistinguishable from "no transcript ran".
        crate::hash_metrics::count_transcript_squeeze::<T::Digest>();
        let mut result_hash: [u8; 32] = self.hasher.finalize_reset().into();
        if T::REVERSES_SQUEEZE {
            result_hash.reverse();
        }
        self.hasher.update(result_hash);
        self.out_pos = SQUEEZE_LEN;
        // A new window, holding the 32 bytes just re-absorbed.
        #[cfg(feature = "hash-metrics")]
        {
            self.window = SQUEEZE_LEN;
        }
        result_hash
    }

    /// Read one big-endian 64-bit candidate, refilling when the buffer is empty.
    /// A 32-byte squeeze is divisible into whole eight-byte reads. For a hash
    /// emitting canonical felts in sampler order this makes one candidate enough.
    /// Absorbing invalidates the entire buffer, preserving group boundaries.
    fn next_sample_u64(&mut self) -> u64 {
        if self.out_pos + 8 > SQUEEZE_LEN {
            self.out_buf = self.sample();
            self.out_pos = 0;
        }
        let mut bytes = [0u8; 8];
        bytes.copy_from_slice(&self.out_buf[self.out_pos..self.out_pos + 8]);
        self.out_pos += 8;
        u64::from_be_bytes(bytes)
    }

    /// Draw `n` candidates and use the first accepted by `F`. Consume all `n`
    /// even after a hit so replay can use a fixed batch size. If every candidate
    /// misses, return the last and let `F` retry the batch. Rejection preserves
    /// uniformity without reducing out-of-range values.
    fn next_candidate_fixed(&mut self, n: usize) -> u64 {
        candidate_under_fixed_schedule::<F>(n, || self.next_sample_u64())
    }
}

/// Sample a batch using the supplied candidate source. A counting test can
/// check consumption independently of the selected value.
pub(crate) fn candidate_under_fixed_schedule<F: HasDefaultTranscript>(
    n: usize,
    mut next: impl FnMut() -> u64,
) -> u64 {
    let mut chosen: Option<u64> = None;
    let mut last = 0u64;
    for _ in 0..n {
        let candidate = next();
        last = candidate;
        if chosen.is_none() && F::candidate_in_range(candidate) {
            chosen = Some(candidate);
        }
    }
    chosen.unwrap_or(last)
}

/// The BLAKE3 Fiat-Shamir transcript: `Blake3Chain` in the sponge, and rider
/// 1's constant-consumption sampling.
pub type Blake3Transcript<F> = DefaultTranscript<F, Blake3TranscriptHash>;

impl<F, T> crate::fiat_shamir::transcript_hash::HasTranscriptHash for DefaultTranscript<F, T>
where
    F: HasDefaultTranscript,
    T: TranscriptHash,
{
    type Hash = T;
}

impl<F, T> Default for DefaultTranscript<F, T>
where
    F: HasDefaultTranscript,
    T: TranscriptHash,
    FieldElement<F>: AsBytes,
{
    fn default() -> Self {
        Self::new(&[])
    }
}

impl<F, T> IsTranscript<F> for DefaultTranscript<F, T>
where
    F: HasDefaultTranscript,
    T: TranscriptHash,
    FieldElement<F>: AsBytes,
{
    fn append_bytes(&mut self, new_bytes: &[u8]) {
        let _sponge = math::opcount::sponge();
        math::opcount::add(math::opcount::k::ABSORBED, new_bytes.len() as u64);
        // Absorbing new input invalidates any buffered squeeze output: a
        // subsequent challenge must depend on this input, so drop the bytes
        // squeezed before it.
        self.out_pos = SQUEEZE_LEN;
        crate::hash_metrics::count_transcript_absorb::<T::Digest>();
        #[cfg(feature = "hash-metrics")]
        {
            if self.counting && !self.window.is_multiple_of(FELT_BYTES) {
                crate::hash_metrics::count_transcript_misaligned_absorb();
            }
            self.window += new_bytes.len();
        }
        self.hasher.update(new_bytes);
    }

    fn append_field_element(&mut self, element: &FieldElement<F>) {
        let _sponge = math::opcount::sponge();
        // Stream bytes into the sponge with the same invalidation as `append_bytes`.
        // Count each sponge update: a serializer may write one element in several pieces.
        self.out_pos = SQUEEZE_LEN;
        // ⚠ Per `update`, the unit the absorb counter already uses and the one
        // `WindowRecorder` mirrors: an element streamed in pieces is several
        // absorbs in both instruments or in neither.
        #[cfg(feature = "hash-metrics")]
        let window = &mut self.window;
        #[cfg(feature = "hash-metrics")]
        let counting = self.counting;
        let hasher = &mut self.hasher;
        element.stream_bytes(&mut |b| {
            crate::hash_metrics::count_transcript_absorb::<T::Digest>();
            #[cfg(feature = "hash-metrics")]
            {
                if counting && !window.is_multiple_of(FELT_BYTES) {
                    crate::hash_metrics::count_transcript_misaligned_absorb();
                }
                *window += b.len();
            }
            math::opcount::add(math::opcount::k::ABSORBED, b.len() as u64);
            hasher.update(b);
        });
    }

    fn mark_statement_end(&mut self) {
        // The window is DELIBERATELY untouched: see the trait's documentation.
        // If the statement ended off a boundary the next absorb is counted, and
        // that is the whole point of the mark existing at all.
        #[cfg(feature = "hash-metrics")]
        {
            self.counting = true;
        }
    }

    fn state(&self) -> [u8; 32] {
        let _sponge = math::opcount::sponge();
        // Count clone finalization separately from squeezing. It neither resets nor
        // advances the chain, so a counter on `sample` would miss it.
        crate::hash_metrics::count_transcript_state::<T::Digest>();
        self.hasher.clone().finalize().into()
    }

    fn binding_state(&self) -> alloc::vec::Vec<u8> {
        let _sponge = math::opcount::sponge();
        crate::hash_metrics::count_transcript_state::<T::Digest>();
        T::binding_state(&self.hasher)
    }

    fn sample_field_element(&mut self) -> FieldElement<F> {
        match T::CANDIDATES_PER_COORDINATE {
            None => F::sample_field_element_from(|| self.next_sample_u64()),
            Some(n) => F::sample_field_element_from(|| self.next_candidate_fixed(n.get())),
        }
    }

    /// FRI queries use a power-of-two bound, making this rejection threshold zero.
    /// Other bounds can retry.
    fn sample_u64(&mut self, upper_bound: u64) -> u64 {
        assert!(upper_bound > 0, "upper_bound must be greater than 0");
        let threshold = upper_bound.wrapping_neg() % upper_bound;
        loop {
            let candidate = self.next_sample_u64();
            if candidate >= threshold {
                return candidate % upper_bound;
            }
        }
    }
}

impl<F, T, S> IsStarkTranscript<F, S> for DefaultTranscript<F, T>
where
    F: HasDefaultTranscript,
    T: TranscriptHash,
    FieldElement<F>: AsBytes,
    S: IsField + IsSubFieldOf<F>,
{
    // nothing to implement: sample_z_ood uses the default body
}

#[cfg(all(test, any(feature = "blake2b-256", feature = "blake2b-320")))]
mod blake2b_tests {
    use super::*;
    use crate::fiat_shamir::transcript_hash::{Blake2b256TranscriptHash, Blake2b320TranscriptHash};
    use alloc::format;
    use math::field::goldilocks::GoldilocksField;

    fn check_squeezes<T: TranscriptHash>(expected: [&str; 3]) {
        let mut transcript = DefaultTranscript::<GoldilocksField, T>::new(b"whir transcript KAT");
        for (i, want) in expected.into_iter().enumerate() {
            let squeeze: digest::Output<T::Digest> = transcript.sample().into();
            assert_eq!(
                format!("{squeeze:x}"),
                want,
                "{} squeeze {}",
                T::NAME,
                i + 1
            );
        }
    }

    // Starting from b"whir transcript KAT", Python hashlib.blake2b hashes
    // each input. Reabsorb digest[32:] + digest[:32][::-1] for the next one.
    #[test]
    fn blake2b_transcript_squeezes_match_hashlib() {
        check_squeezes::<Blake2b256TranscriptHash>([
            "daf8b3e86f18c5cd7168781a4c7112defb1acae0dee56582d6931df28b53ee69",
            "55bed4a78361576b99d776dcc7334343756e6f8a96485e39df5d0eefbeac92c8",
            "e5eebfe13137cdd54a2e6b8504d0f8363d18a23781df79febac2d0b617ba9c95",
        ]);
        check_squeezes::<Blake2b320TranscriptHash>([
            "e268191a4a8eae88343d3e68dd7404d11f43fdcdaba0de157746da99bc60288b",
            "31e1312eb9ad1361991e51aa5ee35960410a22a391d7910084b08f622c0c1f60",
            "1f890705641bab8a2b067a023fe92a34319b278b287c78a7b4a41e6df298fad4",
        ]);
    }
}
