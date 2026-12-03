//! Hash and byte conventions a verifier must replay.
//! [`DefaultTranscript`](super::default_transcript::DefaultTranscript) reads
//! 64-bit candidates directly from each squeeze. A fixed one-candidate field
//! draw relies on canonical felts in sampler order. Reversing an algebraic
//! squeeze would break that property.

use core::num::NonZeroUsize;
use digest::{Digest, FixedOutputReset, OutputSizeUser, typenum::U32};

use crate::hash::blake3::chain::{Blake3Chain, Blake3Std};
use crate::hash::platform_keccak::PlatformKeccak256;
use crate::hash::rpx::Rpx256Digest;

/// Name a transcript's [`TranscriptHash`] at the type level. WHIR entry points
/// constrain it to their hash configuration so an accidental default Keccak
/// transcript cannot compile with a different Merkle hash and grinding digest.
pub trait HasTranscriptHash {
    /// The configuration this transcript's sponge runs on.
    type Hash: TranscriptHash;
}

/// One Fiat-Shamir configuration: the digest the sponge runs on.
pub trait TranscriptHash: 'static {
    /// The sponge hash also seeds grinding with its 32-byte digest. It must
    /// clone for state snapshots and reset on squeeze. `GrindDigest` makes each
    /// configuration declare its device search arm so it cannot silently fall back.
    type Digest: Digest
        + FixedOutputReset
        + OutputSizeUser<OutputSize = U32>
        + Clone
        + crate::grinding::GrindDigest
        + 'static;

    /// Name for KATs, banners and diagnostics.
    const NAME: &'static str;

    /// Whether [`DefaultTranscript::sample`] reverses the 32-byte squeeze for both
    /// output and chain feedback. Keccak proof compatibility requires reversal.
    /// For algebraic hashes it would destroy candidate canonicity. See
    /// [`CANDIDATES_PER_COORDINATE`](Self::CANDIDATES_PER_COORDINATE).
    const REVERSES_SQUEEZE: bool;

    /// Candidate batch size for a base-field coordinate. `None` permits an
    /// unbounded rejection loop. `Some(n)` consumes groups of `n` candidates for
    /// verifier replay. An algebraic squeeze can use `Some(1)` if every sampled
    /// word is already canonical. A byte hash can reject all candidates in a batch.
    ///
    /// Query indices use a different rejection threshold in `sample_u64`.
    /// A power-of-two query bound makes that threshold zero independently of
    /// this field-coordinate schedule. The batch size must be nonzero.
    const CANDIDATES_PER_COORDINATE: Option<NonZeroUsize>;
}

/// The Keccak-256 configuration used by a default `DefaultTranscript`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KeccakTranscriptHash;

impl TranscriptHash for KeccakTranscriptHash {
    type Digest = PlatformKeccak256;

    const NAME: &'static str = "keccak256";

    /// The convention every keccak proof on this branch was produced under.
    const REVERSES_SQUEEZE: bool = true;

    /// Unbounded, and it has to be: a keccak squeeze is 32 uniform bytes, so a
    /// candidate lands in `[p, 2^64)` with probability about `2^-32` per draw
    /// and the number of draws has no ceiling. Small is not fixed.
    const CANDIDATES_PER_COORDINATE: Option<NonZeroUsize> = None;
}

/// RPX256 emits four canonical big-endian felts. Preserve their order so
/// each eight-byte candidate is in range. Reversal would force a field-native
/// verifier to undo the encoding and invalidate the one-candidate schedule.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RpxTranscriptHash;

impl TranscriptHash for RpxTranscriptHash {
    type Digest = Rpx256Digest;

    const NAME: &'static str = "rpx256";

    const REVERSES_SQUEEZE: bool = false;

    /// Structural, not probabilistic: see the type's documentation.
    const CANDIDATES_PER_COORDINATE: Option<NonZeroUsize> = NonZeroUsize::new(1);
}

/// The BLAKE3 configuration — `Blake3Chain` over the same sponge, with rider
/// 1's constant-consumption sampling adopted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Blake3TranscriptHash;

impl TranscriptHash for Blake3TranscriptHash {
    type Digest = Blake3Chain;

    const NAME: &'static str = "blake3-chain";

    /// Preserve full-squeeze reversal for the BLAKE3 STARK proof transcript.
    /// Changing it changes the sampled challenges and chain feedback.
    const REVERSES_SQUEEZE: bool = true;

    /// Two candidates per coordinate make the probability of both missing about
    /// `2^-64`. Unlike canonical RPX output, a BLAKE3 squeeze can miss the range,
    /// so the general sampler retains its retry path.
    const CANDIDATES_PER_COORDINATE: Option<NonZeroUsize> = NonZeroUsize::new(2);
}

/// WHIR's BLAKE3 transcript uses [`Blake3Std`] to pin seven rounds even when
/// [`Blake3TranscriptHash`] uses the build-selected [`Blake3Chain`].
/// Both reverse squeezes and sample two candidates per coordinate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Blake3StdTranscriptHash;

impl TranscriptHash for Blake3StdTranscriptHash {
    type Digest = Blake3Std;

    const NAME: &'static str = "blake3-std";

    /// [`Blake3TranscriptHash`]'s convention, so the two differ by the round
    /// count alone.
    const REVERSES_SQUEEZE: bool = true;

    /// [`Blake3TranscriptHash`]'s schedule, for the same reason.
    const CANDIDATES_PER_COORDINATE: Option<NonZeroUsize> = NonZeroUsize::new(2);
}
