//! Merkle commitment backends for an ALGEBRAIC hash — item A.
//!
//! One implementation, generic over the permutation: a permutation is a **type
//! tag**, not a code path, so another candidate costs a permutation plus a
//! const. RPX is the one tag today.
//!
//! # What made this small
//!
//! ✓ VERIFIED, and each of these was checked rather than assumed:
//!
//! - `IsMerkleTreeBackend::Node` is bound only to
//!   `PartialEq + Eq + Clone + Sync + Send` — **the trait never became
//!   byte-only**, and the algebraic backends that shipped in January 2026
//!   (`BatchPoseidonTree`, `TreePoseidon`) are still in-tree as proof.
//! - `StarkHash` pins `Node = Commitment` (32 bytes) and **a four-felt
//!   Goldilocks digest is exactly 32 canonical bytes**, so the node type does
//!   not fight us.
//! - `IsStreamingLeafBackend::Data` is already `Vec<FieldElement<F>>` — felts,
//!   not bytes.
//!
//! **BLAKE3's path is untouched.** These are sibling types beside
//! `FieldElementVectorBackend`, not a reparameterisation of it, which is what
//! keeps the measured BLAKE3 record safe from this work.
//!
//! # The conventions, and what pins them
//!
//! **Felt↔byte is canonical BIG-endian**, one rule shared with
//! [`super::algebraic_transcript`] and with `ByteConversion::write_bytes_be`.
//!
//! **A parent is `compress(left, right)`** — one permutation of
//! `[left ‖ right ‖ capacity]` with the compress domain, which is zero, so a
//! parent is literally `Rpo256::merge` and externally checkable.
//!
//! **A leaf is the rate-8 OVERWRITE DUPLEX** (RPO spec §2.6), the convention
//! this lane priced and adopted: capacity lane 0 carries the padding flag
//! `len mod 8`, capacity lane 1 the LEAF domain tag, and each block overwrites
//! the eight rate lanes with no field arithmetic at all. It absorbs eight fresh
//! felts per permutation where the socket's as-built leaf chain absorbs four,
//! which is worth 25% of the aggregation program.
//!
//! ⚠ **`hash_bytes` must equal `hash_data` on the elements those bytes
//! encode** — that is the `IsStreamingLeafBackend` contract, and it is the one
//! place an algebraic backend could silently disagree with itself, because the
//! byte route has to rebuild the felts the felt route was handed.
//! [`tests::hash_bytes_agrees_with_hash_data`] is the gate.
//!
//! # A1 — the incremental leaf hasher buffers
//!
//! `IsStreamingLeafBackend` requires an incremental `LeafHasher`, but **every
//! capacity-flag padding rule needs the total length before the first
//! permutation**. So [`AlgebraicLeafHasher`] buffers the leaf's felts and
//! sponges at `finalize`. The buffer is bounded by the leaf's row width — no
//! worse than the `hash_data(Vec)` route that already exists — and the
//! alternative would be inventing a padding rule, which is not this lane's to
//! invent.

use core::marker::PhantomData;
use core::num::NonZeroUsize;

use math::field::element::FieldElement;
use math::field::traits::{IsField, IsPrimeField};
use math::traits::AsBytes;

use crypto::fiat_shamir::transcript_hash::TranscriptHash;
use crypto::merkle_tree::traits::{IsLeafHasher, IsMerkleTreeBackend, IsStreamingLeafBackend};
use stark::config::{Commitment, CommitmentHash, DeviceTreeBackend, StarkHash};

use super::hash::{HASH_STATE_FELTS, HasherKind, LfmHasher};
use super::rpo::{DOMAIN_LEAF, RATE_FELTS, domain_iv};
use super::word::LfmWord;
use crate::tables::types::{FE, GoldilocksField};

/// Bytes one Goldilocks felt serialises to — `ByteConversion::BYTE_LEN`.
pub const BYTES_PER_FELT: usize = 8;
/// Felts in a digest, hence `Commitment`'s 32 bytes.
pub const DIGEST_FELTS: usize = 4;

/// A type-level name for one algebraic permutation.
///
/// The whole reason the backends below are one implementation: a candidate
/// joins by adding a unit struct, a `KIND` and a `COMMITMENT_HASH`, and
/// nothing else here moves.
pub trait AlgebraicHasher: Clone + Copy + Default + Send + Sync + 'static {
    /// The permutation the `LFM_HASH` socket proves for this commitment.
    const KIND: HasherKind;
    /// The name a root built by this permutation goes by — what both Merkle
    /// families report as their device dispatch key and what the `StarkHash`
    /// built on them reports as its `COMMITMENT_HASH`, stated once here so the
    /// three cannot disagree.
    const COMMITMENT_HASH: CommitmentHash;
}

/// Rescue-Prime eXtended (XHash12).
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct RpxCommit;
impl AlgebraicHasher for RpxCommit {
    const KIND: HasherKind = HasherKind::Rpx;
    const COMMITMENT_HASH: CommitmentHash = CommitmentHash::Rpx256;
}

/// Four felts as a 32-byte `Commitment`, canonical big-endian.
pub fn digest_to_commitment(d: &LfmWord) -> Commitment {
    let mut out = [0u8; 32];
    for (i, f) in d.iter().enumerate() {
        let v = GoldilocksField::canonical(f.value());
        out[i * BYTES_PER_FELT..(i + 1) * BYTES_PER_FELT].copy_from_slice(&v.to_be_bytes());
    }
    out
}

/// A 32-byte `Commitment` back to four felts.
pub fn commitment_to_digest(c: &Commitment) -> LfmWord {
    core::array::from_fn(|i| {
        let mut b = [0u8; BYTES_PER_FELT];
        b.copy_from_slice(&c[i * BYTES_PER_FELT..(i + 1) * BYTES_PER_FELT]);
        FE::from(u64::from_be_bytes(b))
    })
}

/// ★ The rate-8 overwrite duplex over a felt stream — the leaf construction.
///
/// Capacity lane 0 is the padding flag `len mod 8`, lane 1 the LEAF domain.
/// Each block OVERWRITES the eight rate lanes (spec §2.6), so absorption costs
/// no field arithmetic outside the permutation; the tail block is zero-padded.
/// ★ **THE LEAF CAPACITY RULE, stated once.** Lane 0 is the padding flag
/// `len mod 8` — zero when the length divides the rate, which is why no
/// trailing block is spent on an exact multiple — and lane 1 the LEAF domain.
///
/// ⚠ Exported so the MACHINE side derives it rather than restating it. Under
/// `MODE_P` the capacity is program data, so an emitter must supply exactly
/// this word; a second definition of it is a root nobody can reproduce.
pub fn leaf_capacity(num_felts: usize) -> LfmWord {
    let iv = domain_iv(DOMAIN_LEAF);
    let mut cap: LfmWord = core::array::from_fn(|k| FE::from(iv[k]));
    cap[0] = FE::from((num_felts % RATE_FELTS) as u64);
    cap
}

/// ★ **The three `MODE_P` input cells for a SINGLE-BLOCK leaf sponge** — the
/// rule, exported for the same reason [`leaf_capacity`] is.
///
/// Two rate cells carrying up to eight felts zero-padded, then the capacity.
/// This is the shape grinding takes (`state ‖ nonce` is 40 bytes, five felts,
/// one block), and the shape the duplex emitter's first block takes.
pub fn single_block_leaf_cells(felts: &[FE]) -> [LfmWord; 3] {
    debug_assert!(
        felts.len() <= RATE_FELTS,
        "a single block carries at most the rate ({RATE_FELTS} felts), got {}",
        felts.len()
    );
    let lane = |i: usize| felts.get(i).copied().unwrap_or_else(FE::zero);
    [
        [lane(0), lane(1), lane(2), lane(3)],
        [lane(4), lane(5), lane(6), lane(7)],
        leaf_capacity(felts.len()),
    ]
}

pub fn sponge_leaf(kind: HasherKind, felts: &[FE]) -> LfmWord {
    let mut state = [FE::zero(); HASH_STATE_FELTS];
    let cap = leaf_capacity(felts.len());
    state[RATE_FELTS..].copy_from_slice(&cap);

    if felts.is_empty() {
        return [state[0], state[1], state[2], state[3]];
    }
    for block in felts.chunks(RATE_FELTS) {
        for (lane, slot) in state.iter_mut().take(RATE_FELTS).enumerate() {
            *slot = block.get(lane).copied().unwrap_or_else(FE::zero);
        }
        state = kind.permute(state);
    }
    [state[0], state[1], state[2], state[3]]
}

/// `sponge_leaf(kind, &felts_from_bytes(bytes))`, without materialising the
/// felts.
///
/// The leaf construction over a byte string is what every [`AlgebraicDigest`]
/// finalize performs, and the intermediate `Vec<FE>` it built was pure
/// allocation: the sponge consumes the felts one rate block at a time and never
/// looks back, and the felt count the capacity needs — `ceil(len / 8)` — is
/// known from the length alone. Under the algebraic pin that `Vec` was one of
/// the two heap allocations every proof-of-work grinding trial paid.
///
/// ⚠ Equivalent to the two-step form BY TEST (`sponge_leaf_bytes_matches_the_felt_form`),
/// not by construction: the trailing partial group is zero-extended on the LOW
/// side here, which is what `felts_from_bytes` does and is easy to get backwards.
pub fn sponge_leaf_bytes(kind: HasherKind, bytes: &[u8]) -> LfmWord {
    let num_felts = bytes.len().div_ceil(BYTES_PER_FELT);
    let mut state = [FE::zero(); HASH_STATE_FELTS];
    let cap = leaf_capacity(num_felts);
    state[RATE_FELTS..].copy_from_slice(&cap);

    if bytes.is_empty() {
        return [state[0], state[1], state[2], state[3]];
    }
    // One rate block is eight felts, i.e. 64 bytes.
    for block in bytes.chunks(RATE_FELTS * BYTES_PER_FELT) {
        for (lane, slot) in state.iter_mut().take(RATE_FELTS).enumerate() {
            let start = lane * BYTES_PER_FELT;
            *slot = if start >= block.len() {
                FE::zero()
            } else {
                let end = (start + BYTES_PER_FELT).min(block.len());
                let mut b = [0u8; BYTES_PER_FELT];
                b[..end - start].copy_from_slice(&block[start..end]);
                FE::from(u64::from_be_bytes(b))
            };
        }
        state = kind.permute(state);
    }
    [state[0], state[1], state[2], state[3]]
}

/// Every 8-byte big-endian group of `bytes` as a felt.
///
/// The inverse of the serialisation `ByteConversion::write_bytes_be` performs,
/// which is how leaves reach a backend. A trailing partial group is
/// zero-extended on the LOW side, matching how a short write would land.
pub fn felts_from_bytes(bytes: &[u8]) -> Vec<FE> {
    bytes
        .chunks(BYTES_PER_FELT)
        .map(|c| {
            let mut b = [0u8; BYTES_PER_FELT];
            b[..c.len()].copy_from_slice(c);
            FE::from(u64::from_be_bytes(b))
        })
        .collect()
}

/// Decompose a field element — base or extension — into its base felts, by the
/// same serialisation the STARK uses.
///
/// ★ Through `AsBytes::stream_bytes` rather than `ByteConversion::write_bytes_be`,
/// and the two are the SAME bytes: ✓ VERIFIED both Goldilocks impls —
/// `FieldElement<GoldilocksField>` streams `canonical_u64().to_be_bytes()` and
/// its `as_bytes` IS `to_bytes_be`, while `FieldElement<Degree3Goldilocks...>`
/// streams by calling `write_bytes_be` into a stack buffer.
///
/// ⚠ The reason for going through `AsBytes` is not style: `StarkHash`'s
/// associated types carry the bound `FieldElement<F>: AsBytes + Sync + Send` and
/// nothing more, so a backend that additionally required `ByteConversion` could
/// not BE a `StarkHash::Batched` — and the algebraic configurations could not be
/// expressed at all. Taking the identical bytes through the weaker bound is what
/// makes them expressible without widening a trait the whole workspace shares.
pub(crate) fn element_felts<F>(e: &FieldElement<F>, out: &mut Vec<FE>)
where
    F: IsField,
    FieldElement<F>: AsBytes,
{
    let mut buf = [0u8; 64];
    let mut len = 0usize;
    e.stream_bytes(&mut |bytes| {
        debug_assert!(
            len + bytes.len() <= buf.len(),
            "a field element must fit the scratch"
        );
        buf[len..len + bytes.len()].copy_from_slice(bytes);
        len += bytes.len();
    });
    out.extend(felts_from_bytes(&buf[..len]));
}

/// The batched leaf backend — one leaf per row group.
#[derive(Clone, Debug, Default)]
pub struct AlgebraicBatchBackend<F, H> {
    _marker: PhantomData<fn() -> (F, H)>,
}

/// The FRI-layer backend — one leaf per fixed pair, no `Vec` per leaf.
#[derive(Clone, Debug, Default)]
pub struct AlgebraicPairBackend<F, H> {
    _marker: PhantomData<fn() -> (F, H)>,
}

/// A parent: `compress(left, right)`, one permutation, the compress domain.
fn parent<H: AlgebraicHasher>(left: &Commitment, right: &Commitment) -> Commitment {
    let l = commitment_to_digest(left);
    let r = commitment_to_digest(right);
    digest_to_commitment(&H::KIND.compress(&l, &r))
}

impl<F, H> IsMerkleTreeBackend for AlgebraicBatchBackend<F, H>
where
    F: IsField + 'static,
    H: AlgebraicHasher,
    FieldElement<F>: AsBytes + Sync + Send,
    Vec<FieldElement<F>>: Sync + Send,
{
    type Node = Commitment;
    type Data = Vec<FieldElement<F>>;

    fn hash_data(input: &Vec<FieldElement<F>>) -> Commitment {
        <Self as IsStreamingLeafBackend<F>>::hash_data_from_slices(input, &[])
    }

    fn hash_new_parent(left: &Commitment, right: &Commitment) -> Commitment {
        parent::<H>(left, right)
    }
}

impl<F, H> IsStreamingLeafBackend<F> for AlgebraicBatchBackend<F, H>
where
    F: IsField + 'static,
    H: AlgebraicHasher,
    FieldElement<F>: AsBytes + Sync + Send,
    Vec<FieldElement<F>>: Sync + Send,
{
    /// ⚠ Must equal [`IsMerkleTreeBackend::hash_data`] on the elements `data`
    /// encodes — the trait's contract, and the gate is
    /// `tests::hash_bytes_agrees_with_hash_data`.
    fn hash_bytes(data: &[u8]) -> Commitment {
        digest_to_commitment(&sponge_leaf(H::KIND, &felts_from_bytes(data)))
    }

    fn hash_data_from_slices(a: &[FieldElement<F>], b: &[FieldElement<F>]) -> Commitment {
        let mut felts = Vec::with_capacity((a.len() + b.len()) * DIGEST_FELTS);
        for e in a.iter().chain(b.iter()) {
            element_felts(e, &mut felts);
        }
        digest_to_commitment(&sponge_leaf(H::KIND, &felts))
    }

    type LeafHasher = AlgebraicLeafHasher<F, H>;

    fn leaf_hasher() -> Self::LeafHasher {
        AlgebraicLeafHasher {
            felts: Vec::new(),
            _marker: PhantomData,
        }
    }
}

impl<F, H> IsMerkleTreeBackend for AlgebraicPairBackend<F, H>
where
    F: IsField + 'static,
    H: AlgebraicHasher,
    FieldElement<F>: AsBytes + Sync + Send,
{
    type Node = Commitment;
    type Data = [FieldElement<F>; 2];

    fn hash_data(input: &[FieldElement<F>; 2]) -> Commitment {
        let mut felts = Vec::with_capacity(2 * DIGEST_FELTS);
        element_felts(&input[0], &mut felts);
        element_felts(&input[1], &mut felts);
        digest_to_commitment(&sponge_leaf(H::KIND, &felts))
    }

    fn hash_new_parent(left: &Commitment, right: &Commitment) -> Commitment {
        parent::<H>(left, right)
    }
}

/// ★ The device marker — what makes an algebraic configuration expressible
/// under `cuda`.
///
/// `StarkHash`'s cuda bounds require both families to be [`DeviceTreeBackend`]s,
/// and the constant is the dispatch key `gpu_lde` hands to `math-cuda`. No
/// device kernels exist for these permutations yet, so every `math-cuda`
/// dispatch site aborts with `unimplemented!` naming the hash the moment a
/// device commit is attempted under one of them — never a byte-hash kernel in
/// its place. That is the discipline HASH-PINNING.md demands: a build under an
/// algebraic pin exists and lints on both feature arms, and it still cannot
/// prove under a hash it is not named for.
impl<F, H> DeviceTreeBackend for AlgebraicBatchBackend<F, H>
where
    Self: IsMerkleTreeBackend<Node = Commitment>,
    H: AlgebraicHasher,
{
    const COMMITMENT_HASH: CommitmentHash = H::COMMITMENT_HASH;
}
impl<F, H> DeviceTreeBackend for AlgebraicPairBackend<F, H>
where
    Self: IsMerkleTreeBackend<Node = Commitment>,
    H: AlgebraicHasher,
{
    const COMMITMENT_HASH: CommitmentHash = H::COMMITMENT_HASH;
}

/// ★ A1 — the incremental leaf hasher, which BUFFERS.
///
/// The padding flag is `len mod 8` and the sponge needs it in the capacity
/// before the first permutation, so an incremental sponge cannot start until
/// the length is known. Buffering the leaf's felts is bounded by the row width
/// and is no worse than the `hash_data(Vec)` route; inventing a length-free
/// padding rule instead would be a cryptographic decision this lane does not
/// get to make.
pub struct AlgebraicLeafHasher<F, H> {
    felts: Vec<FE>,
    /// `fn() -> T` rather than `T`, so the marker is unconditionally `Send` and
    /// `Sync` without an `unsafe impl`. The trait requires `Send` because there
    /// is one hasher per leaf and a real epoch's base layer has millions of
    /// them, absorbed in parallel.
    _marker: PhantomData<fn() -> (F, H)>,
}

impl<F, H> IsLeafHasher<F> for AlgebraicLeafHasher<F, H>
where
    F: IsField,
    H: AlgebraicHasher,
    FieldElement<F>: AsBytes,
{
    type Node = Commitment;

    fn update(&mut self, data: &[FieldElement<F>]) {
        for e in data {
            element_felts(e, &mut self.felts);
        }
    }

    fn finalize(self) -> Commitment {
        digest_to_commitment(&sponge_leaf(H::KIND, &self.felts))
    }
}

// =========================================================================
// The GRINDING hash — `StarkHash::Transcript`
// =========================================================================

/// A `digest::Digest` over an algebraic permutation, for the ONE thing a
/// configuration's `Transcript` associated type still decides: **grinding**.
///
/// # Why this exists at all
///
/// The CHALLENGE stream does not flow through here.
/// [`super::algebraic_transcript::AlgebraicTranscript`] carries that, because
/// `prove`/`verify` take the transcript as a parameter. What
/// `StarkHash::Transcript` forces is what the prover and verifier derive
/// *internally from the configuration* — grinding, whose seed is
/// `transcript.state()` and whose proof-of-work is `H(seed ‖ nonce)`.
///
/// ⚠ **And grinding is verified IN-VM** (`transcript_replay.rs` carries it; the
/// verifier absorbs `nonce_value.to_be_bytes()`). So whatever hash grinds, the
/// machine must be able to compute it. Leaving BLAKE3 here would keep the
/// 3,056-column slot-11 chip in an algebraic branch's AIR set — which would
/// make the four-branch comparison measure something other than the hash it
/// names. That is why this type exists rather than a `Blake3TranscriptHash`
/// alias.
///
/// # The construction is the LEAF one, deliberately
///
/// Grinding hashes a byte string — `state ‖ nonce`, 40 bytes, five felts — which
/// is DATA, exactly what a leaf is. It therefore reuses [`sponge_leaf`] and the
/// LEAF domain rather than inventing a fourth one.
///
/// ⚖ That is not only simplicity. The socket pins per-mode capacities for
/// `MODE_C`/`MODE_T`/`MODE_L`, so **a grinding-specific domain is not something
/// the in-VM verifier could emit with an existing mode.** Using the leaf
/// construction is what keeps the machine side expressible. The domain reuse is
/// not exploitable: the grinding check tests leading zeros of a hash whose
/// preimage is transcript-bound, so colliding it with some leaf digest buys an
/// adversary nothing.
///
/// # Buffering, for the third time and the same reason
///
/// `sponge_leaf`'s padding flag is `len mod 8`, needed in the capacity before
/// the first permutation, so this accumulates bytes and sponges at finalize —
/// the same resolution A1 and the transcript reached.
pub struct AlgebraicDigest<H> {
    buf: Vec<u8>,
    _marker: PhantomData<fn() -> H>,
}

impl<H> Default for AlgebraicDigest<H> {
    fn default() -> Self {
        Self {
            buf: Vec::new(),
            _marker: PhantomData,
        }
    }
}

impl<H> Clone for AlgebraicDigest<H> {
    fn clone(&self) -> Self {
        Self {
            buf: self.buf.clone(),
            _marker: PhantomData,
        }
    }
}

impl<H: AlgebraicHasher> AlgebraicDigest<H> {
    /// The digest of everything absorbed so far — the leaf construction over
    /// the buffered bytes.
    pub fn finalize_digest(&self) -> Commitment {
        digest_to_commitment(&sponge_leaf_bytes(H::KIND, &self.buf))
    }
}

/// ★ The device grind arm, derived from the name the configuration already
/// declares — so the two cannot disagree and there is nothing extra to forget.
///
/// This impl is why the seam is an associated constant rather than a list in
/// `crypto`: `AlgebraicDigest` lives here, `crypto` depends on nothing in this
/// crate, and a `TypeId` list down there could never name it. Before this,
/// every RPX grind on the block path fell to the host rayon search — ~2^20 RPX
/// permutations per table per epoch — with valid proofs and no failure.
impl<H: AlgebraicHasher> stark::grinding::GrindDigest for AlgebraicDigest<H> {
    const DEVICE_GRIND: Option<stark::grinding::DeviceGrindKey> = match H::COMMITMENT_HASH {
        CommitmentHash::Rpx256 => Some(stark::grinding::DeviceGrindKey::Rpx256),
        _ => None,
    };
}

impl<H> digest::HashMarker for AlgebraicDigest<H> {}

impl<H> digest::OutputSizeUser for AlgebraicDigest<H> {
    type OutputSize = digest::typenum::U32;
}

impl<H: AlgebraicHasher> digest::Update for AlgebraicDigest<H> {
    fn update(&mut self, data: &[u8]) {
        self.buf.extend_from_slice(data);
    }
}

impl<H: AlgebraicHasher> digest::FixedOutput for AlgebraicDigest<H> {
    fn finalize_into(self, out: &mut digest::Output<Self>) {
        out.copy_from_slice(&self.finalize_digest());
    }
}

impl<H: AlgebraicHasher> digest::Reset for AlgebraicDigest<H> {
    fn reset(&mut self) {
        self.buf.clear();
    }
}

impl<H: AlgebraicHasher> digest::FixedOutputReset for AlgebraicDigest<H> {
    fn finalize_into_reset(&mut self, out: &mut digest::Output<Self>) {
        out.copy_from_slice(&self.finalize_digest());
        self.buf.clear();
    }
}

/// The Fiat–Shamir configuration for an algebraic hash.
///
/// `CANDIDATES_PER_COORDINATE` is **`Some(1)`, and guaranteed rather than
/// probabilistic** — the strongest schedule any configuration here has.
/// A squeeze yields four felts that are canonical BY CONSTRUCTION, so the
/// `u64`s carved out of their 32 canonical bytes are *always* in the field's
/// range. BLAKE3 needs two candidates because its bytes are arbitrary and a
/// single miss has nowhere to go; an algebraic squeeze cannot miss.
macro_rules! algebraic_transcript_hash {
    ($name:ident, $tag:ty, $label:literal, $doc:literal) => {
        #[doc = $doc]
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub struct $name;

        impl TranscriptHash for $name {
            type Digest = AlgebraicDigest<$tag>;
            /// ⚠ **`true`, and it is load-bearing rather than inherited.** The
            /// reversal became a per-configuration choice so the WHIR RPX
            /// transcript could drop it, on the argument that an unreversed
            /// squeeze hands out canonical felts. That argument applies to
            /// these sponges too — but every proof this pipeline has produced
            /// came from a `sample()` that reversed, so dropping it here would
            /// move the challenges of the STARK pipeline, its wraps and its
            /// block root. The saving is real and it is a separate change with
            /// its own re-baseline, not a consequence of the WHIR one.
            const REVERSES_SQUEEZE: bool = true;
            const CANDIDATES_PER_COORDINATE: Option<NonZeroUsize> = NonZeroUsize::new(1);
            const NAME: &'static str = $label;
        }
    };
}

algebraic_transcript_hash!(
    AlgebraicRpxTranscriptHash,
    RpxCommit,
    "rpx256",
    "The RPX256 (XHash12) Fiat–Shamir configuration."
);

/// ★★ **THE COMMITMENT CONFIGURATIONS** — the piece that makes an algebraic hash
/// nameable by the prover, rather than merely implemented.
///
/// One `StarkHash` per member: the two Merkle families, the Fiat–Shamir
/// configuration they are paired with, and the [`CommitmentHash`] all of them
/// are. `IsStarkProver` and `IsStarkVerifier` are generic over this parameter
/// already, so naming one of these at a call site is the whole flip — there is
/// no global to re-point and nothing in `crypto/stark` moves.
///
/// ★ **They live HERE and not in `crypto/stark/src/config.rs`, and that is not a
/// compromise.** `crypto/stark` does not depend on `prover`, so a configuration
/// built from these backends cannot be written there; `impl StarkHash for
/// RpoStarkHash` is legal here because the type is local. The alternative —
/// moving the backends and the three permutations down into `crypto` so the
/// workspace-wide `DefaultStarkHash` alias could name them — would re-point a
/// default the whole workspace shares in order to reach three branches, and
/// would put every blessed BLAKE3 artifact's enforcement (`config.rs`'s
/// `COMMITMENT_HASH` assertion) in the blast radius of a comparison experiment.
/// The pin belongs at the layer the block path lives in.
///
/// ⚠ **`Batched` and `Pair` are the same hash by construction**, not by
/// convention: both are the generic algebraic backends at the same `H`, so a
/// configuration mixing two permutations is not something to assert against —
/// it is unspellable.
/// ★ **Expressible under `cuda`, and still unable to prove under the wrong
/// hash.** `StarkHash`'s cuda bounds require both families to be
/// [`DeviceTreeBackend`]s; the algebraic backends are, carrying the tag's own
/// [`CommitmentHash`] as the device dispatch key. `math-cuda` has no kernels for
/// these permutations yet, so a device commit under one of them aborts at the
/// first launch with `unimplemented!` naming the hash. The algebraic path is
/// CPU-only in fact, and a GPU run under it fails loudly rather than producing
/// byte-hash trees *labelled* RPO — the property HASH-PINNING.md demands, held
/// by the dispatch key rather than by forking the build.
macro_rules! algebraic_stark_hash {
    ($name:ident, $tag:ty, $transcript:ty, $doc:literal) => {
        #[doc = $doc]
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub struct $name;

        impl StarkHash for $name {
            type Batched<F>
                = AlgebraicBatchBackend<F, $tag>
            where
                F: IsField + 'static,
                FieldElement<F>: AsBytes + Sync + Send;

            type Pair<F>
                = AlgebraicPairBackend<F, $tag>
            where
                F: IsField + 'static,
                FieldElement<F>: AsBytes + Sync + Send;

            type Transcript = $transcript;

            // Read from the tag rather than restated: it is the same constant
            // the two families report as their device dispatch key, so the
            // configuration's name and its kernels' name cannot be edited
            // apart.
            const COMMITMENT_HASH: CommitmentHash = <$tag as AlgebraicHasher>::COMMITMENT_HASH;
        }
    };
}

algebraic_stark_hash!(
    RpxStarkHash,
    RpxCommit,
    AlgebraicRpxTranscriptHash,
    "The RPX256 (XHash12) commitment configuration."
);

/// ✓ The configuration is INHABITED at the fields the prover actually
/// commits over — the base field for main traces, the cubic extension for aux,
/// composition and FRI, within one proof.
///
/// A `StarkHash` impl that type-checks in isolation can still be unusable: the
/// associated types are generic over `F`, and the bound that matters is the one
/// the prover instantiates them at. This is that instantiation, as a compile-time
/// check rather than as a comment claiming it holds.
const _: fn() = || {
    fn assert_usable<H: StarkHash>()
    where
        H::Batched<GoldilocksField>: IsMerkleTreeBackend<Node = Commitment>,
        H::Pair<GoldilocksField>: IsMerkleTreeBackend<Node = Commitment>,
        H::Batched<crate::tables::types::GoldilocksExtension>:
            IsMerkleTreeBackend<Node = Commitment>,
        H::Pair<crate::tables::types::GoldilocksExtension>: IsMerkleTreeBackend<Node = Commitment>,
    {
    }

    assert_usable::<RpxStarkHash>();
};

/// ✓ Each configuration's members carry the configuration's own hash as their
/// device dispatch key — the tie that makes the [`DeviceTreeBackend`] impls
/// above true statements: `gpu_lde` dispatches kernels on that constant, so a
/// mismatch here would be a GPU run hashing under a name the roots do not
/// deserve. The same check `crypto/stark/src/config.rs` runs for the byte
/// configurations; discriminants are compared because `PartialEq` is not
/// `const`.
const _: () = {
    const fn assert_device_hash<B: DeviceTreeBackend>(expect: CommitmentHash) {
        assert!(
            B::COMMITMENT_HASH as u8 == expect as u8,
            "a configuration's member must name the configuration's own hash as its device key"
        );
    }

    assert_device_hash::<<RpxStarkHash as StarkHash>::Batched<GoldilocksField>>(
        CommitmentHash::Rpx256,
    );
    assert_device_hash::<<RpxStarkHash as StarkHash>::Pair<GoldilocksField>>(
        CommitmentHash::Rpx256,
    );
};
