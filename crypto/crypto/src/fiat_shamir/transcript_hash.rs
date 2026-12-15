//! Hash and byte conventions a verifier must replay.
//! [`DefaultTranscript`](super::default_transcript::DefaultTranscript) reads
//! 64-bit candidates directly from each squeeze. A fixed one-candidate field
//! draw relies on canonical felts in sampler order. Reversing an algebraic
//! squeeze would break that property.

use core::num::NonZeroUsize;
use digest::{Digest, FixedOutputReset, OutputSizeUser, typenum::U32};

use crate::hash::blake3::chain::{Blake3Chain, Blake3Std};
use crate::hash::platform_keccak::PlatformKeccak256;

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

    /// The whole digest of what `digest` has absorbed, without advancing it:
    /// the binding state ([`crate::fiat_shamir::is_transcript::IsTranscript::binding_state`]).
    /// The 32-byte finalization for every 32-byte hash.
    fn binding_state(digest: &Self::Digest) -> alloc::vec::Vec<u8> {
        digest.clone().finalize().to_vec()
    }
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
    /// `2^-64`. Unlike a canonical felt squeeze, a BLAKE3 squeeze can miss the range,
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

/// PoC: the BLAKE2b-256 Fiat-Shamir configuration, with BLAKE3's sampling
/// conventions (reversed squeeze, two candidates a coordinate) so the two
/// differ by the hash alone.
#[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Blake2b256TranscriptHash;

#[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
impl TranscriptHash for Blake2b256TranscriptHash {
    type Digest = crate::hash::blake2b::Blake2b256;
    const NAME: &'static str = "blake2b-256";
    const REVERSES_SQUEEZE: bool = true;
    const CANDIDATES_PER_COORDINATE: Option<NonZeroUsize> = NonZeroUsize::new(2);
}

/// PoC: the BLAKE2b-320 Fiat-Shamir configuration: a 32-byte squeeze over a
/// 40-byte chain ([`crate::hash::blake2b::Blake2b320Sponge`]).
#[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Blake2b320TranscriptHash;

#[cfg(any(feature = "blake2b-256", feature = "blake2b-320"))]
impl TranscriptHash for Blake2b320TranscriptHash {
    type Digest = crate::hash::blake2b::Blake2b320Sponge;
    const NAME: &'static str = "blake2b-320";
    const REVERSES_SQUEEZE: bool = true;
    const CANDIDATES_PER_COORDINATE: Option<NonZeroUsize> = NonZeroUsize::new(2);

    /// All 40 bytes: the squeeze is 32, but a binding state is the whole digest.
    fn binding_state(digest: &Self::Digest) -> alloc::vec::Vec<u8> {
        digest.state40().to_vec()
    }
}
