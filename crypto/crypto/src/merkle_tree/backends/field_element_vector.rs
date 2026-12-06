use core::marker::PhantomData;

use crate::hash::poseidon::Poseidon;
use crate::merkle_tree::traits::{IsLeafHasher, IsMerkleTreeBackend, IsStreamingLeafBackend};
use alloc::vec::Vec;
use digest::{Digest, Output};
use math::{
    field::{element::FieldElement, traits::IsField},
    traits::AsBytes,
};

/// Absorb `feed`'s byte stream into a fresh `D` and return the digest as a
/// fixed `[u8; NUM_BYTES]`.
#[inline]
fn hash_streamed<D: Digest + 'static, const NUM_BYTES: usize>(
    feed: impl Fn(&mut dyn FnMut(&[u8])),
) -> [u8; NUM_BYTES] {
    // Metric: a Merkle finalize (leaf or node). Counts only when `D` is the
    // platform keccak (so `merkle ⊆ total`); no-op without the feature.
    crate::hash_metrics::count_merkle::<D>();
    let mut hasher = D::new();
    feed(&mut |bytes| hasher.update(bytes));
    let mut result_hash = [0_u8; NUM_BYTES];
    result_hash.copy_from_slice(&hasher.finalize());
    result_hash
}

/// Hash a Merkle parent — always exactly two concatenated 32-byte nodes.
#[inline]
fn hash_new_parent_bytes<D: Digest + 'static, const NUM_BYTES: usize>(
    left: &[u8; NUM_BYTES],
    right: &[u8; NUM_BYTES],
) -> [u8; NUM_BYTES] {
    // Metric: a Merkle parent (auth-path) compression. On the host this also
    // flows through `hash_streamed` (one `count_merkle`), so merkle − nodes =
    // leaves. Keccak-only guard; no-op without the feature.
    crate::hash_metrics::count_merkle_node::<D>();
    hash_streamed::<D, NUM_BYTES>(|sink| {
        sink(left);
        sink(right);
    })
}

/// A backend for Merkle trees that uses fixed-size pairs of field elements.
/// This is more efficient than `FieldElementVectorBackend` when the batch size is always 2,
/// as it avoids Vec allocation overhead.
#[derive(Clone)]
pub struct FieldElementPairBackend<F, D: Digest, const NUM_BYTES: usize> {
    phantom1: PhantomData<F>,
    phantom2: PhantomData<D>,
}

impl<F, D: Digest, const NUM_BYTES: usize> Default for FieldElementPairBackend<F, D, NUM_BYTES> {
    fn default() -> Self {
        Self {
            phantom1: PhantomData,
            phantom2: PhantomData,
        }
    }
}

impl<F, D: Digest + 'static, const NUM_BYTES: usize> IsMerkleTreeBackend
    for FieldElementPairBackend<F, D, NUM_BYTES>
where
    F: IsField,
    FieldElement<F>: AsBytes,
    [u8; NUM_BYTES]: From<Output<D>>,
{
    type Node = [u8; NUM_BYTES];
    type Data = [FieldElement<F>; 2];

    fn hash_data(input: &[FieldElement<F>; 2]) -> [u8; NUM_BYTES] {
        hash_streamed::<D, NUM_BYTES>(|sink| {
            input[0].stream_bytes(sink);
            input[1].stream_bytes(sink);
        })
    }

    fn hash_new_parent(left: &[u8; NUM_BYTES], right: &[u8; NUM_BYTES]) -> [u8; NUM_BYTES] {
        hash_new_parent_bytes::<D, NUM_BYTES>(left, right)
    }
}

#[derive(Clone)]
pub struct FieldElementVectorBackend<F, D: Digest, const NUM_BYTES: usize> {
    phantom1: PhantomData<F>,
    phantom2: PhantomData<D>,
}

impl<F, D: Digest, const NUM_BYTES: usize> Default for FieldElementVectorBackend<F, D, NUM_BYTES> {
    fn default() -> Self {
        Self {
            phantom1: PhantomData,
            phantom2: PhantomData,
        }
    }
}

impl<F, D: Digest + 'static, const NUM_BYTES: usize> FieldElementVectorBackend<F, D, NUM_BYTES>
where
    [u8; NUM_BYTES]: From<Output<D>>,
{
    /// Hash raw bytes using the same digest (`D`) as this backend's leaf hashing.
    /// Enables callers to pre-serialize field elements into a byte buffer and hash
    /// once, avoiding per-element allocations while staying consistent with the
    /// backend's hash function.
    pub fn hash_bytes(data: &[u8]) -> [u8; NUM_BYTES] {
        hash_streamed::<D, NUM_BYTES>(|sink| sink(data))
    }
}

impl<F, D: Digest + 'static, const NUM_BYTES: usize> FieldElementVectorBackend<F, D, NUM_BYTES>
where
    F: IsField,
    FieldElement<F>: AsBytes,
    [u8; NUM_BYTES]: From<Output<D>>,
{
    /// Leaf-hash the concatenation of two field-element slices `a ‖ b` without
    /// materializing it. Streams every element of `a` then every element of `b`
    /// into the digest, so the result is byte-identical to
    /// `hash_data(&[a, b].concat())`: the sponge absorbs the same element bytes
    /// in the same order, just without the intermediate `Vec`.
    pub fn hash_data_from_slices(a: &[FieldElement<F>], b: &[FieldElement<F>]) -> [u8; NUM_BYTES] {
        hash_streamed::<D, NUM_BYTES>(|sink| {
            for element in a.iter().chain(b.iter()) {
                element.stream_bytes(sink);
            }
        })
    }
}

impl<F, D: Digest + 'static, const NUM_BYTES: usize> IsMerkleTreeBackend
    for FieldElementVectorBackend<F, D, NUM_BYTES>
where
    F: IsField,
    FieldElement<F>: AsBytes,
    [u8; NUM_BYTES]: From<Output<D>>,
    Vec<FieldElement<F>>: Sync + Send,
{
    type Node = [u8; NUM_BYTES];
    type Data = Vec<FieldElement<F>>;

    fn hash_data(input: &Vec<FieldElement<F>>) -> [u8; NUM_BYTES] {
        // Delegate to the two-slice hash so the leaf-hash byte layout has a
        // single source of truth: a plain leaf is the concatenation with an
        // empty second slice.
        Self::hash_data_from_slices(input, &[])
    }

    fn hash_new_parent(left: &[u8; NUM_BYTES], right: &[u8; NUM_BYTES]) -> [u8; NUM_BYTES] {
        hash_new_parent_bytes::<D, NUM_BYTES>(left, right)
    }
}

/// Exposes the streaming leaf routes to callers that reach this backend through
/// a commitment configuration rather than by name. Both bodies go through
/// [`hash_streamed`], which is where the absorbed byte layout is defined, so
/// they agree with `hash_data` by construction.
impl<F, D: Digest + Send + 'static, const NUM_BYTES: usize> IsStreamingLeafBackend<F>
    for FieldElementVectorBackend<F, D, NUM_BYTES>
where
    F: IsField,
    FieldElement<F>: AsBytes,
    [u8; NUM_BYTES]: From<Output<D>>,
    Vec<FieldElement<F>>: Sync + Send,
{
    fn hash_bytes(data: &[u8]) -> [u8; NUM_BYTES] {
        hash_streamed::<D, NUM_BYTES>(|sink| sink(data))
    }

    fn hash_data_from_slices(a: &[FieldElement<F>], b: &[FieldElement<F>]) -> [u8; NUM_BYTES] {
        // A size threshold below which this streams straight through was tried
        // and MEASURED NEUTRAL-TO-WORSE (963.56M vs 963.28M cycles on a blowup8
        // verify, with `verify_fri` unmoved to the cycle). The 6.9M `verify_fri`
        // rise that this change costs is NOT the staging buffer — gating the
        // buffer away does not recover it — so it is not worth a branch here.
        // Do not re-add one without a measurement.
        hash_streamed::<D, NUM_BYTES>(|sink| {
            let mut stage = LeafStage::new();
            for element in a.iter().chain(b.iter()) {
                element.stream_bytes(&mut |bytes| stage.push(bytes, sink));
            }
            stage.flush(sink);
        })
    }

    type LeafHasher = DigestLeafHasher<F, D, NUM_BYTES>;

    fn leaf_hasher() -> Self::LeafHasher {
        DigestLeafHasher {
            hasher: D::new(),
            phantom: PhantomData,
        }
    }
}

/// [`IsLeafHasher`] over the same digest the one-shot routes use.
///
/// The split-invariance the trait demands is inherited rather than argued:
/// `hash_streamed` opens a fresh `D`, feeds it every element's `stream_bytes`
/// and finalizes, with no length prefix, padding or framing of its own — so
/// absorbing the same elements across several `update` calls presents `D` with
/// the identical byte stream. There is no place for a split to show.
///
/// This is a PROVER-side construct: the guest verifier authenticates leaves it
/// receives whole, through `hash_data_from_slices`. That is why this does not
/// carry `hash_streamed`'s riscv64 syscall-sponge fast path — it would be dead
/// code on the only target that has it.
pub struct DigestLeafHasher<F, D: Digest, const NUM_BYTES: usize> {
    hasher: D,
    /// `fn() -> F` rather than `F`: the field is a type-level label here, never a
    /// value, and the function-pointer form is unconditionally `Send`/`Sync`. The
    /// bare `PhantomData<F>` would make every leaf hasher's thread-safety hinge on
    /// a marker type nobody ever moves.
    phantom: PhantomData<fn() -> F>,
}

impl<F, D: Digest, const NUM_BYTES: usize> IsLeafHasher<F> for DigestLeafHasher<F, D, NUM_BYTES>
where
    F: IsField,
    FieldElement<F>: AsBytes,
    [u8; NUM_BYTES]: From<Output<D>>,
{
    type Node = [u8; NUM_BYTES];

    fn update(&mut self, data: &[FieldElement<F>]) {
        for element in data {
            element.stream_bytes(&mut |bytes| self.hasher.update(bytes));
        }
    }

    fn finalize(self) -> [u8; NUM_BYTES] {
        let mut result = [0u8; NUM_BYTES];
        result.copy_from_slice(&self.hasher.finalize());
        result
    }
}

/// Bytes of the leaf staging buffer. A multiple of the BLAKE3 block so a full
/// flush is a whole number of blocks, and large enough that the run reaching the
/// hasher is worth batching — 16 blocks.
const LEAF_STAGE_BYTES: usize = 1024;

/// Coalesces a leaf's field elements into large aligned runs before they reach
/// the hasher.
///
/// ★ Why this exists. A leaf arrives one field element at a time — eight bytes
/// per `stream_bytes` call — so the hasher only ever saw eight bytes at a time,
/// and `Blake3Chain`'s bulk-absorb path (which needs more than one block in hand
/// to batch anything) could never engage. The leaf therefore paid one ecall and
/// one 112-byte marshal per 64 bytes, which is the cost the absorb ecall exists
/// to remove and, measured, the dominant term in a real in-guest verify.
///
/// The staging buffer is `align(8)` because the accelerator reads the message as
/// doublewords and declines an unaligned slice — an unaligned buffer here would
/// silently give back the per-block path with no diagnostic.
///
/// **This cannot change any digest.** The same bytes reach the hasher in the
/// same order; only the call boundaries move, and `Blake3Chain::update` is
/// split-invariant by construction (`streaming_splits_agree_with_one_shot`
/// checks every split of every length through two blocks). It is also hash-
/// agnostic: keccak's sponge is equally split-invariant and simply sees fewer,
/// larger `update` calls.
#[repr(align(8))]
struct LeafStage {
    buf: [u8; LEAF_STAGE_BYTES],
    len: usize,
}

impl LeafStage {
    #[inline]
    fn new() -> Self {
        Self {
            buf: [0u8; LEAF_STAGE_BYTES],
            len: 0,
        }
    }

    #[inline]
    fn push(&mut self, mut bytes: &[u8], sink: &mut dyn FnMut(&[u8])) {
        while !bytes.is_empty() {
            if self.len == LEAF_STAGE_BYTES {
                sink(&self.buf[..LEAF_STAGE_BYTES]);
                self.len = 0;
            }
            let take = (LEAF_STAGE_BYTES - self.len).min(bytes.len());
            self.buf[self.len..self.len + take].copy_from_slice(&bytes[..take]);
            self.len += take;
            bytes = &bytes[take..];
        }
    }

    #[inline]
    fn flush(&mut self, sink: &mut dyn FnMut(&[u8])) {
        if self.len > 0 {
            sink(&self.buf[..self.len]);
            self.len = 0;
        }
    }
}

#[derive(Clone, Default)]
pub struct BatchPoseidonTree<P: Poseidon + Default> {
    _poseidon: PhantomData<P>,
}

impl<P> IsMerkleTreeBackend for BatchPoseidonTree<P>
where
    P: Poseidon + Default,
    Vec<FieldElement<P::F>>: Sync + Send,
    FieldElement<P::F>: Sync + Send,
{
    type Node = FieldElement<P::F>;
    type Data = Vec<FieldElement<P::F>>;

    fn hash_data(input: &Vec<FieldElement<P::F>>) -> FieldElement<P::F> {
        P::hash_many(input)
    }

    fn hash_new_parent(
        left: &FieldElement<P::F>,
        right: &FieldElement<P::F>,
    ) -> FieldElement<P::F> {
        P::hash(left, right)
    }
}
